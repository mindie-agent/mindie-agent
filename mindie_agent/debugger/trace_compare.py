# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded <=50 MiB single-read numerical trace comparator (`debug compare-traces` & `debug watch`).

[Role] Compare baseline and target numerical trace JSON artifacts in pure stdlib using
`core.io.safe_read_bounded(..., max_bytes=50 MiB)` to eliminate TOCTOU races and classify
divergences in strict priority order:
`target_nan` > `target_inf` > `target_zero_norm` > `nonfinite_mismatch` > `value_diverged`.
[Invariants]
- Strictly zero `torch` / `torch_npu` / `numpy` imports.
- Bounded reads capped at 50 MiB combined for comparison (`MAX_TRACE_BYTES = 50 * 1024 * 1024`).
- Raises `TraceSizeLimitExceededError` when the input exceeds the cap.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure bounded in-memory analysis; zero locks.
[Side-Effect Policy] Strictly read-only (optional caller-requested report write is atomic).
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.io import safe_read_bounded
from mindie_agent.debugger.api import NumericIssueKind

__all__ = (
    "MAX_TRACE_BYTES",
    "TraceCompareReport",
    "TraceEntryDiff",
    "TraceSizeLimitExceededError",
    "WatchSummaryReport",
    "compare_traces_json",
    "summarize_watch_json",
)

MAX_TRACE_BYTES: int = 50 * 1024 * 1024


class TraceSizeLimitExceededError(ValueError):
    """Raised when the combined trace input or watch JSON exceeds the bounded-read cap."""


@dataclass(frozen=True, slots=True)
class TraceEntryDiff:
    """Per-layer / per-record numerical divergence summary."""

    name: str
    ordinal: int
    status: Literal["ok", "diverged", "missing_in_baseline", "missing_in_target"]
    numeric_issue: NumericIssueKind
    max_delta: float
    median_delta: float
    rel_l2_err: float
    cosine_sim: float | None
    nonfinite_mismatch_count: int


@dataclass(frozen=True, slots=True)
class TraceCompareReport:
    """Frozen report emitted by `compare_traces_json`."""

    schema: Literal["mindie-trace-compare/1"]
    status: Literal["ok", "diverged"]
    baseline_path: str
    target_path: str
    baseline_bytes: int
    target_bytes: int
    total_compared: int
    diverged_count: int
    first_divergent_name: str | None
    first_divergent_issue: NumericIssueKind
    max_delta: float
    median_delta: float
    missing_in_baseline: tuple[str, ...]
    missing_in_target: tuple[str, ...]
    diffs: tuple[TraceEntryDiff, ...]


@dataclass(frozen=True, slots=True)
class WatchSummaryReport:
    """Frozen summary emitted by `summarize_watch_json` (`debug watch`)."""

    schema: Literal["mindie-watch-summary/1"]
    source_path: str
    bytes_read: int
    total_records: int
    nonfinite_records: int
    first_bad_name: str | None
    first_bad_step: int | None
    first_bad_issue: NumericIssueKind
    latched: bool


def _read_bounded_json(
    path: Path | str,
    *,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
    bytes_already_read: int = 0,
) -> tuple[Any, int]:
    file_path = Path(path)
    allowed_root = Path(root) if root is not None else file_path.resolve().parent
    res = safe_read_bounded(file_path, root=allowed_root, max_bytes=max_bytes - bytes_already_read)
    if res.truncated:
        raise TraceSizeLimitExceededError(
            f"Trace input exceeds {max_bytes} byte limit with {file_path} "
            f"({bytes_already_read + res.total_bytes} bytes total). Trim the input before comparing."
        )
    try:
        parsed = json.loads(res.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON trace file {file_path}: {exc}") from exc
    return parsed, len(res.data)


def _flatten_numbers(obj: Any) -> list[float] | None:
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, list):
        out: list[float] = []
        stack: list[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, list):
                for item in reversed(cur):
                    stack.append(item)
            elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
                out.append(float(cur))
            elif isinstance(cur, str) and cur.strip().lower() in {"nan", "inf", "+inf", "-inf"}:
                out.append(float(cur.strip()))
            else:
                return None
        return out
    return None


def _normalize_trace_records(payload: Any) -> Iterator[tuple[str, int, Mapping[str, Any]]]:
    raw_items: Sequence[Any]
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping):
        for key in ("records", "layers", "traces", "events"):
            if isinstance(payload.get(key), list):
                raw_items = payload[key]
                break
        else:
            for k, v in payload.items():
                yield str(k), 0, v if isinstance(v, Mapping) else {"values": v}
            return
    else:
        raise ValueError("Trace JSON root must be a JSON object or array of records.")

    ordinals: dict[str, int] = {}
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Trace record at index {idx} must be a JSON object.")
        name = (
            entry.get("canonical_path")
            or entry.get("name")
            or entry.get("module")
            or entry.get("layer")
            or entry.get("op")
            or f"record_{idx}"
        )
        name_str = str(name)
        explicit_ord = entry.get("ordinal")
        if explicit_ord is None:
            explicit_ord = entry.get("invocation_ordinal")
        if isinstance(explicit_ord, int) and not isinstance(explicit_ord, bool):
            ordinal = explicit_ord
        else:
            ordinal = ordinals.get(name_str, 0)
            ordinals[name_str] = ordinal + 1
        yield name_str, ordinal, entry


_VALUE_FIELDS = ("values", "tensor", "output", "data")
_SUMMARY_METRICS = ("l2_norm", "max_abs", "mean", "std")


def _extract_values(record: Mapping[str, Any]) -> list[float] | None:
    fields = [key for key in _VALUE_FIELDS if key in record]
    if len(fields) != 1:
        return None
    return _flatten_numbers(record[fields[0]])


def _trace_values(record: Mapping[str, Any], label: str) -> list[float] | None:
    representation = record.get("representation", "vector")
    if representation == "summary":
        if any(key in record for key in _VALUE_FIELDS):
            raise ValueError(f"{label} declares a summary but supplies vector fields.")
        if not any(type(record.get(key)) in (int, float) for key in _SUMMARY_METRICS):
            raise ValueError(f"{label} has no numerical summary metrics.")
        return None
    if representation != "vector":
        raise ValueError(f"{label} has an unknown trace representation.")
    values = _extract_values(record)
    if values is None:
        raise ValueError(f"{label} requires a valid value vector or representation='summary'.")
    return values


def _compare_vector_records(
    name: str,
    ordinal: int,
    base_vals: list[float],
    tgt_vals: list[float],
    *,
    atol: float,
    rtol: float,
) -> TraceEntryDiff:
    tgt_has_nan = any(math.isnan(v) for v in tgt_vals)
    tgt_has_inf = any(math.isinf(v) for v in tgt_vals)

    if len(base_vals) != len(tgt_vals):
        issue: NumericIssueKind = (
            "target_nan"
            if tgt_has_nan
            else ("target_inf" if tgt_has_inf else "shape_or_dtype_mismatch")
        )
        return TraceEntryDiff(
            name=name,
            ordinal=ordinal,
            status="diverged",
            numeric_issue=issue,
            max_delta=math.inf,
            median_delta=math.inf,
            rel_l2_err=math.inf,
            cosine_sim=None,
            nonfinite_mismatch_count=0,
        )

    deltas: list[float] = []
    nonfinite_mismatch = 0
    dot = 0.0
    base_sq = 0.0
    tgt_sq = 0.0
    diff_sq = 0.0
    all_finite = True

    for b, t in zip(base_vals, tgt_vals, strict=True):
        b_fin = math.isfinite(b)
        t_fin = math.isfinite(t)
        if not (b_fin and t_fin):
            all_finite = False
            if (math.isnan(b) != math.isnan(t)) or (
                math.isinf(b) and (not math.isinf(t) or math.copysign(1.0, b) != math.copysign(1.0, t))
            ) or (math.isinf(t) and not math.isinf(b)):
                nonfinite_mismatch += 1
            continue
        d = abs(t - b)
        deltas.append(d)
        dot += b * t
        base_sq += b * b
        tgt_sq += t * t
        diff_sq += d * d

    if deltas:
        deltas.sort()
        middle = len(deltas) // 2
        max_delta = deltas[-1]
        median_delta = (
            deltas[middle] if len(deltas) % 2 else (deltas[middle - 1] + deltas[middle]) / 2
        )
    else:
        max_delta = median_delta = 0.0 if all_finite else math.inf
    base_norm = math.sqrt(base_sq)
    tgt_norm = math.sqrt(tgt_sq)
    diff_norm = math.sqrt(diff_sq)
    rel_l2 = (diff_norm / base_norm) if base_norm > 0.0 else diff_norm
    cosine = (dot / (base_norm * tgt_norm)) if (all_finite and base_norm > 0.0 and tgt_norm > 0.0) else None

    if tgt_has_nan:
        issue = "target_nan"
    elif tgt_has_inf:
        issue = "target_inf"
    elif base_norm > atol and tgt_norm == 0.0:
        issue = "target_zero_norm"
    elif nonfinite_mismatch > 0:
        issue = "nonfinite_mismatch"
    elif max_delta > atol and rel_l2 > rtol:
        issue = "value_diverged"
    else:
        issue = "none"

    return TraceEntryDiff(
        name=name,
        ordinal=ordinal,
        status="ok" if issue == "none" else "diverged",
        numeric_issue=issue,
        max_delta=max_delta,
        median_delta=median_delta,
        rel_l2_err=rel_l2,
        cosine_sim=cosine,
        nonfinite_mismatch_count=nonfinite_mismatch,
    )


def _compare_summary_records(
    name: str,
    ordinal: int,
    base_rec: Mapping[str, Any],
    tgt_rec: Mapping[str, Any],
    *,
    atol: float,
    rtol: float,
) -> TraceEntryDiff:
    tgt_nan = bool(tgt_rec.get("has_nan", False)) or (
        isinstance(tgt_rec.get("l2_norm"), float) and math.isnan(tgt_rec["l2_norm"])
    )
    tgt_inf = bool(tgt_rec.get("has_inf", False)) or (
        isinstance(tgt_rec.get("l2_norm"), float) and math.isinf(tgt_rec["l2_norm"])
    )
    base_nan = bool(base_rec.get("has_nan", False))
    base_inf = bool(base_rec.get("has_inf", False))

    deltas: list[float] = []
    base_norm_val = base_rec.get("l2_norm")
    tgt_norm_val = tgt_rec.get("l2_norm")

    for mk in _SUMMARY_METRICS:
        bv = base_rec.get(mk)
        tv = tgt_rec.get(mk)
        if (
            isinstance(bv, (int, float))
            and not isinstance(bv, bool)
            and isinstance(tv, (int, float))
            and not isinstance(tv, bool)
            and math.isfinite(float(bv))
            and math.isfinite(float(tv))
        ):
            deltas.append(abs(float(tv) - float(bv)))

    max_delta = max(deltas) if deltas else 0.0
    median_delta = float(statistics.median(deltas)) if deltas else 0.0
    rel_l2 = 0.0
    if (
        isinstance(base_norm_val, (int, float))
        and isinstance(tgt_norm_val, (int, float))
        and math.isfinite(float(base_norm_val))
        and math.isfinite(float(tgt_norm_val))
    ):
        bn = abs(float(base_norm_val))
        tn = abs(float(tgt_norm_val))
        rel_l2 = abs(tn - bn) / bn if bn > 0.0 else abs(tn - bn)
    else:
        rel_l2 = max_delta

    nonfinite_mm = int((base_nan != tgt_nan) or (base_inf != tgt_inf))
    zero_norm = (
        isinstance(base_norm_val, (int, float))
        and isinstance(tgt_norm_val, (int, float))
        and float(base_norm_val) > atol
        and float(tgt_norm_val) == 0.0
    )

    if tgt_nan:
        issue: NumericIssueKind = "target_nan"
    elif tgt_inf:
        issue = "target_inf"
    elif zero_norm:
        issue = "target_zero_norm"
    elif nonfinite_mm > 0:
        issue = "nonfinite_mismatch"
    elif not deltas:
        issue = "shape_or_dtype_mismatch"
    elif max_delta > atol and rel_l2 > rtol:
        issue = "value_diverged"
    else:
        issue = "none"

    return TraceEntryDiff(
        name=name,
        ordinal=ordinal,
        status="ok" if issue == "none" else "diverged",
        numeric_issue=issue,
        max_delta=max_delta,
        median_delta=median_delta,
        rel_l2_err=rel_l2,
        cosine_sim=None,
        nonfinite_mismatch_count=nonfinite_mm,
    )


def _compare_records(
    name: str,
    ordinal: int,
    baseline: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    atol: float,
    rtol: float,
) -> TraceEntryDiff:
    label = f"Trace record {name!r} ordinal {ordinal}"
    b_vals = _trace_values(baseline, f"Baseline {label}")
    t_vals = _trace_values(target, f"Target {label}")
    if (b_vals is None) != (t_vals is None):
        raise ValueError(f"{label} has mismatched baseline and target representations.")

    for key in ("shape", "dtype"):
        base_meta, tgt_meta = baseline.get(key), target.get(key)
        if base_meta is not None and tgt_meta is not None and base_meta != tgt_meta:
            return TraceEntryDiff(
                name=name,
                ordinal=ordinal,
                status="diverged",
                numeric_issue="shape_or_dtype_mismatch",
                max_delta=math.inf,
                median_delta=math.inf,
                rel_l2_err=math.inf,
                cosine_sim=None,
                nonfinite_mismatch_count=0,
            )

    if b_vals is not None and t_vals is not None:
        return _compare_vector_records(name, ordinal, b_vals, t_vals, atol=atol, rtol=rtol)
    return _compare_summary_records(name, ordinal, baseline, target, atol=atol, rtol=rtol)


def compare_traces_json(
    baseline_path: Path | str,
    target_path: Path | str,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
) -> TraceCompareReport:
    """Compare trace pairs within a shared 50 MiB read cap.

    A vector record provides a values field. A summary record declares
    `representation="summary"` and provides numerical metrics.
    """
    base_raw, base_bytes = _read_bounded_json(baseline_path, root=root, max_bytes=max_bytes)
    tgt_raw, tgt_bytes = _read_bounded_json(
        target_path, root=root, max_bytes=max_bytes, bytes_already_read=base_bytes,
    )
    base_map = {(name, ordinal): rec for name, ordinal, rec in _normalize_trace_records(base_raw)}
    tgt_map = {(name, ordinal): rec for name, ordinal, rec in _normalize_trace_records(tgt_raw)}
    del base_raw, tgt_raw

    ordered_keys = list(base_map)
    ordered_keys.extend(key for key in tgt_map if key not in base_map)
    if not ordered_keys:
        raise ValueError("Cannot compare empty traces. Capture trace records with values or numerical summaries.")

    diffs: list[TraceEntryDiff] = []
    missing_in_baseline: list[str] = []
    missing_in_target: list[str] = []
    finite_max_deltas: list[float] = []

    for name, ordinal in ordered_keys:
        b_rec = base_map.pop((name, ordinal), None)
        t_rec = tgt_map.pop((name, ordinal), None)
        if t_rec is None:
            missing_in_target.append(name)
            diffs.append(
                TraceEntryDiff(
                    name=name,
                    ordinal=ordinal,
                    status="missing_in_target",
                    numeric_issue="none",
                    max_delta=0.0,
                    median_delta=0.0,
                    rel_l2_err=0.0,
                    cosine_sim=None,
                    nonfinite_mismatch_count=0,
                )
            )
            continue
        if b_rec is None:
            missing_in_baseline.append(name)
            diffs.append(
                TraceEntryDiff(
                    name=name,
                    ordinal=ordinal,
                    status="missing_in_baseline",
                    numeric_issue="none",
                    max_delta=0.0,
                    median_delta=0.0,
                    rel_l2_err=0.0,
                    cosine_sim=None,
                    nonfinite_mismatch_count=0,
                )
            )
            continue

        entry_diff = _compare_records(name, ordinal, b_rec, t_rec, atol=atol, rtol=rtol)
        diffs.append(entry_diff)
        if math.isfinite(entry_diff.max_delta):
            finite_max_deltas.append(entry_diff.max_delta)

    diverged_entries = [d for d in diffs if d.status != "ok"]
    first_div = diverged_entries[0] if diverged_entries else None
    overall_max = (
        max(d.max_delta for d in diffs)
        if diffs
        else 0.0
    )
    overall_median = float(statistics.median(finite_max_deltas)) if finite_max_deltas else 0.0

    return TraceCompareReport(
        schema="mindie-trace-compare/1",
        status="diverged" if diverged_entries else "ok",
        baseline_path=str(baseline_path),
        target_path=str(target_path),
        baseline_bytes=base_bytes,
        target_bytes=tgt_bytes,
        total_compared=len(diffs),
        diverged_count=len(diverged_entries),
        first_divergent_name=first_div.name if first_div is not None else None,
        first_divergent_issue=first_div.numeric_issue if first_div is not None else "none",
        max_delta=overall_max,
        median_delta=overall_median,
        missing_in_baseline=tuple(missing_in_baseline),
        missing_in_target=tuple(missing_in_target),
        diffs=tuple(diffs),
    )


def summarize_watch_json(
    records_path: Path | str,
    *,
    latch: bool = False,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
) -> WatchSummaryReport:
    """Summarize watch-ring JSON records with a strict <=50 MiB single-read cap."""
    raw, nbytes = _read_bounded_json(records_path, root=root, max_bytes=max_bytes)
    records = list(_normalize_trace_records(raw))
    if not records:
        raise ValueError("Watch input contains no observation records.")

    nonfinite_count = 0
    first_bad_name: str | None = None
    first_bad_step: int | None = None
    first_bad_issue: NumericIssueKind = "none"

    for name, ordinal, rec in records:
        vals = _extract_values(rec)
        nan_flag, inf_flag = rec.get("has_nan"), rec.get("has_inf")
        if not vals and (type(nan_flag) is not bool or type(inf_flag) is not bool):
            raise ValueError(
                f"Invalid watch record {name!r} ordinal {ordinal}: "
                "expected boolean has_nan and has_inf flags or a valid value vector."
            )
        has_nan = nan_flag is True or (vals is not None and any(math.isnan(v) for v in vals))
        has_inf = inf_flag is True or (vals is not None and any(math.isinf(v) for v in vals))
        if latch and first_bad_name is not None:
            continue
        issue: NumericIssueKind = (
            "target_nan" if has_nan else ("target_inf" if has_inf else "none")
        )
        if issue != "none":
            nonfinite_count += 1
            if first_bad_name is None:
                first_bad_name = name
                step_val = rec.get("step")
                first_bad_step = (
                    step_val
                    if isinstance(step_val, int) and not isinstance(step_val, bool)
                    else ordinal
                )
                first_bad_issue = issue

    return WatchSummaryReport(
        schema="mindie-watch-summary/1",
        source_path=str(records_path),
        bytes_read=nbytes,
        total_records=len(records),
        nonfinite_records=nonfinite_count,
        first_bad_name=first_bad_name,
        first_bad_step=first_bad_step,
        first_bad_issue=first_bad_issue,
        latched=latch and first_bad_name is not None,
    )
