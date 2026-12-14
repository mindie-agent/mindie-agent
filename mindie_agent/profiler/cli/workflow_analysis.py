# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Summarize profiler analysis in place for the profile-capture workflow."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from io import StringIO
from typing import Any, Literal, TypedDict

from mindie_agent.contracts.trace_structure import ProfileWindow
from mindie_agent.core.cli_kit import emit_raw_json
from mindie_agent.core.redact import redact_text_local

from ..analyze.classify import MODEL_BLOCKS
from ..sources.events import ProfilerUsageError

MAX_ANALYSIS_RETURN_BYTES = 4 * 1024
MAX_FORWARD_PREVIEW = 16
_PERCENT = 100.0
_UNCOVERED_WARN_PCT = 20.0
_UNCOVERED_HIGH_PCT = 35.0
ROLLUP_PREVIEWS = ("top_kernels", "anomalies", "degraded_reasons", "root_cause")


def bounded_analysis_json(
    payload: dict[str, Any], max_bytes: int, *, preview_fields: Sequence[str],
) -> str:
    """Encode a complete JSON receipt, trimming its previews to fit the wire budget."""
    def encode() -> str:
        with StringIO() as stream:
            emit_raw_json(dict(sorted(payload.items())), stdout=stream)
            return stream.getvalue()

    text = encode()
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    for minimum in (1, 0):
        for field in preview_fields:
            if field == "root_cause":
                continue
            rows = payload.get(field, [])
            if len(rows) <= minimum:
                continue
            low, high = minimum, len(rows)
            payload[field] = rows[:low]
            text = encode()
            if len(text.encode("utf-8")) > max_bytes:
                continue
            # Keep the longest ranked prefix that fits, including multibyte names.
            # Halving until the first fit can omit the next independent lead.
            while high - low > 1:
                mid = (low + high) // 2
                payload[field] = rows[:mid]
                candidate = encode()
                if len(candidate.encode("utf-8")) <= max_bytes:
                    low, text = mid, candidate
                else:
                    high = mid
            payload[field] = rows[:low]
            return text
    if "root_cause" in preview_fields:
        rows = payload.get("root_cause", [])
        while rows:
            rows.pop()
            text = encode()
            if len(text.encode("utf-8")) <= max_bytes:
                return text
    raise ProfilerUsageError(f"Analysis receipt metadata exceeds the {max_bytes}-byte return budget")


def _extract_window_rows(doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    wa = doc.get("window_accounting")
    if isinstance(wa, Mapping):
        return [wa]
    if isinstance(wa, list):
        return [row for row in wa if isinstance(row, Mapping)]
    return []


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


class _AdvisorPreview(TypedDict):
    code: str
    impact_ms: float
    mutation_hint: str


def advisor_preview(report: Mapping[str, Any]) -> list[_AdvisorPreview]:
    advisor = (report.get("advisor_rules") or {}).get("findings") or report.get("findings") or ()
    actionable: list[_AdvisorPreview] = []
    for row in advisor:
        if not isinstance(row, Mapping) or not row.get("mutation_hint"):
            continue
        impact = _finite_float_or_none(row.get("impact_ms"))
        if impact is not None and impact > 0:
            actionable.append({
                "code": str(row.get("finding_type") or "advisor")[:80],
                "impact_ms": impact,
                "mutation_hint": str(row["mutation_hint"])[:144],
            })
    return sorted(actionable, key=lambda row: row["impact_ms"], reverse=True)[:3]


def summarize_profiler_report_to_rollup(
    report: Mapping[str, Any],
    *,
    trace_dir: str,
    host: str,
    location: Literal["local", "remote"],
    top_n: int,
    extra_degraded: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Project C7 `mindie-profile-summary/1` report into compact `<= 4 KiB` anomaly rollup."""
    wa_rows = _extract_window_rows(report)
    step_ms_vals: list[float] = []
    compute_ms_vals: list[float] = []
    hccl_ms_vals: list[float] = []
    aicpu_ms_vals: list[float] = []
    bubble_ms_vals: list[float] = []
    bubble_pct_vals: list[float] = []
    aicpu_pct_vals: list[float] = []
    step_ms_by_rank: dict[str, list[float]] = defaultdict(list)

    for row in wa_rows:
        step_ms = (
            _finite_float_or_none(row.get("observed_event_span_ms"))
            or _finite_float_or_none(row.get("window_duration_ms"))
            or _finite_float_or_none(row.get("total_window_ms"))
            or _finite_float_or_none(row.get("wall_ms"))
        )
        if step_ms is None:
            ns_val = _finite_float_or_none(row.get("window_duration_ns"))
            if ns_val is not None:
                step_ms = ns_val / 1_000_000.0
        if step_ms is not None and step_ms > 0.0:
            step_ms_vals.append(step_ms)
            rank_id = row.get("rank_id")
            if rank_id is not None:
                step_ms_by_rank[rank_id].append(step_ms)

        busy_ms = _finite_float_or_none(row.get("device_busy_union_ms")) or _finite_float_or_none(
            row.get("compute_ms")
        )
        comm_ms = _finite_float_or_none(row.get("exposed_comm_ms"))
        if comm_ms is None:
            comm_ms = _finite_float_or_none(row.get("comm_ms"))
        aicpu_ms = _finite_float_or_none(row.get("exposed_aicpu_ms"))
        bubble_ms = _finite_float_or_none(row.get("device_uncovered_ms"))
        if bubble_ms is None:
            bubble_ms = _finite_float_or_none(row.get("bubble_ms")) or _finite_float_or_none(
                row.get("idle_ms")
            )

        if busy_ms is not None:
            compute_ms_vals.append(max(0.0, busy_ms - (comm_ms or 0.0)))
        if comm_ms is not None:
            hccl_ms_vals.append(comm_ms)
        if aicpu_ms is not None:
            aicpu_ms_vals.append(aicpu_ms)
        if bubble_ms is not None:
            bubble_ms_vals.append(bubble_ms)

        underfeed_ratio = _finite_float_or_none(row.get("underfeed_bubble_ratio"))
        if underfeed_ratio is not None:
            bubble_pct_vals.append(round(underfeed_ratio * 100.0, 3))
        elif step_ms and bubble_ms is not None:
            bubble_pct_vals.append(round((bubble_ms / step_ms) * 100.0, 3))

        aicpu_ratio = _finite_float_or_none(row.get("aicpu_exposed_ratio"))
        if aicpu_ratio is not None:
            aicpu_pct_vals.append(round(aicpu_ratio * 100.0, 3))
        elif step_ms and aicpu_ms is not None:
            aicpu_pct_vals.append(round((aicpu_ms / step_ms) * 100.0, 3))

    decode = report.get("decode")

    def _mean(vals: list[float]) -> float | None:
        if decode:
            # Sections can contain different numbers of primary-to-primary intervals.
            return round(sum(vals) / decode["interval_count"], 4) if len(vals) == len(wa_rows) else None
        return round(sum(vals) / len(vals), 4) if vals else None

    def _share(ratios: list[float], times: list[float]) -> float | None:
        if not decode:
            return _mean(ratios)
        observed = sum(step_ms_vals)
        if not observed or len(times) != len(wa_rows) or len(step_ms_vals) != len(wa_rows):
            return None
        return round(sum(times) * _PERCENT / observed, 3)

    step_ms_avg = _mean(step_ms_vals)
    compute_ms_avg = _mean(compute_ms_vals)
    hccl_ms_avg = _mean(hccl_ms_vals)
    aicpu_ms_avg = _mean(aicpu_ms_vals)
    bubble_ms_avg = _mean(bubble_ms_vals)
    bubble_pct = _share(bubble_pct_vals, bubble_ms_vals)
    aicpu_pct = _share(aicpu_pct_vals, aicpu_ms_vals)
    hccl_pct = (
        round((hccl_ms_avg / step_ms_avg) * 100.0, 3)
        if (hccl_ms_avg is not None and step_ms_avg and step_ms_avg > 0.0)
        else None
    )

    anomalies: list[dict[str, Any]] = []
    if bubble_pct is not None and bubble_pct > _UNCOVERED_WARN_PCT:
        anomalies.append(
            {
                "code": "high_device_uncovered" if decode else "high_host_bubble",
                "severity": "high" if bubble_pct > _UNCOVERED_HIGH_PCT else "medium",
                "value_pct": bubble_pct,
                "detail": f"Uncovered device time is {bubble_pct:.1f}% of the observed span (> {_UNCOVERED_WARN_PCT:g}%).",
            }
        )
    if (aicpu_pct is not None and aicpu_pct > 2.0) or (aicpu_ms_avg is not None and aicpu_ms_avg > 0.0):
        anomalies.append(
            {
                "code": "aicpu_fallback",
                "severity": "high" if (aicpu_pct or 0.0) > 5.0 else "medium",
                "value_pct": aicpu_pct,
                "value_ms": aicpu_ms_avg,
                "detail": "Exposed AICPU fallback kernels observed in capture window.",
            }
        )
    cross_rank = (report.get("step_accounting") or {}).get("cross_rank") or {}
    attribution = cross_rank.get("straggler_and_link_attribution") or {}
    distinct_ranks = len(step_ms_by_rank)
    if distinct_ranks > 1 and attribution.get("status") == "detected":
        rank_spans = [sum(values) / len(values) for values in step_ms_by_rank.values()]
        skew_ratio = max(rank_spans) / min(rank_spans)
        if skew_ratio >= 1.25:
            anomalies.append(
                {
                    "code": "hccl_rank_skew",
                    "severity": "medium",
                    "skew_ratio": round(skew_ratio, 3),
                    "detail": f"Cross-rank step span skew ratio is {skew_ratio:.2f}x (>= 1.25x).",
                }
            )
    for finding in (report.get("findings") or ()):
        if len(anomalies) >= 5:
            break
        if isinstance(finding, Mapping) and not finding.get("limitation_code") and not finding.get("mutation_hint"):
            anomalies.append(
                {
                    "code": str(finding.get("finding_type") or "profiler_finding")[:128],
                    "severity": str(finding.get("severity") or "info"),
                    "detail": str(finding.get("summary") or "")[:240],
                }
            )

    degraded_reasons = []
    reasons = report.get("degradation_reasons") or report.get("degraded_reasons") or ()
    seen_reasons = set()
    for row in (*extra_degraded, *reasons):
        if isinstance(row, Mapping):
            code = str(row.get("code") or "degraded")[:96]
            if code not in seen_reasons:
                seen_reasons.add(code)
                degraded_reasons.append({"code": code,
                                         "detail": str(row.get("detail") or row.get("original_error") or "")[:128]})
    root_cause = advisor_preview(report)

    structure = report.get("model_structure") or {}
    blocks = structure.get("blocks") or {}
    layers = structure.get("per_layer_breakdown") or ()
    summary_only = any(
        row.get("code") == "step_trace_summary_only" for row in report.get("limitations", ())
    )
    return {
        "schema": "mindie-profile-analysis-rollup/1",
        "ok": True,
        "zero_raw_pull": True,
        "location": location,
        "host": host[:96],
        "trace_dir": redact_text_local(trace_dir)[:256],
        "raw_report_schema": str(report.get("schema_version") or "mindie-profile-summary/1"),
        **({"decode": report["decode"]} if "decode" in report else {}),
        **simulation_lineage(report),
        "window_count": len(wa_rows),
        "hotspot_count": len(report.get("top_hotspot_kernels") or ()),
        "window": asdict(ProfileWindow.from_summary(report)) if "step_source" in report else None,
        "aggregate_only": bool(report.get("aggregate_only")),
        "limitations_count": len(report.get("limitations") or ()),
        "classified_pct": _finite_float_or_none(report.get("classified_pct")),
        "layer_count": report.get("layer_count", structure.get("layer_count")),
        "components": report.get("components", []),
        "step_count": report.get("step_count"),
        "step_source": report.get("step_source", "none"),
        "complete_forward_count": report.get("complete_forward_count"),
        "unsliceable_reason": report.get("unsliceable_reason"),
        "structure_diagnostics": [{"code": "step_trace_summary_only"}] if summary_only else [],
        "model_structure": {
            "classified_pct": _finite_float_or_none(structure.get("classified_pct")),
            "layer_count": structure.get("layer_count"),
            "layer_period_ms": _finite_float_or_none(structure.get("layer_period_ms")),
            "blocks": {block: _finite_float_or_none(blocks[block]) for block in MODEL_BLOCKS if block in blocks},
            "per_layer_breakdown": list(layers[:2]),
            "per_layer_breakdown_truncated": len(layers) > 2,
        },
        "root_cause": root_cause,
        "decomposition": {
            "step_ms": None if decode else step_ms_avg,
            **({"interval_ms": round(decode["span_ms"] / decode["interval_count"], 6)} if decode else {}),
            "compute_ms": compute_ms_avg,
            "hccl_ms": hccl_ms_avg,
            "aicpu_ms": aicpu_ms_avg,
            "bubble_ms": bubble_ms_avg,
            "bubble_pct": bubble_pct,
            "hccl_pct": hccl_pct,
            "aicpu_pct": aicpu_pct,
        },
        "anomalies": anomalies,
        "top_kernels": hotspot_preview(report, top_n),
        "degraded": bool(report.get("degraded")) or bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
    }


class _ForwardPreview(TypedDict):
    start_ns: int
    end_ns: int
    lm_head_rows: int | None
    draft_lm_head_rows: list[int | None]


def primary_forward_preview(report: Mapping[str, Any]) -> list[_ForwardPreview]:
    """Single-clock primary forwards with subsequent draft projections. Rows may include padding."""
    if len(report["step_accounting"]["rank_scope"]) != 1:
        return []
    primary = next((row for row in report["components"] if row["is_primary"]), None)
    if primary is None:
        return []
    bounds: list[_ForwardPreview] = []
    for row in report["model_structure"]["forwards"]:
        if not row["complete"]:
            continue
        if row["component"] == primary["component"] and row["layer_count"] == primary["layer_count"]:
            if len(bounds) == MAX_FORWARD_PREVIEW:
                break
            bounds.append({
                "start_ns": row["start_ns"], "end_ns": row["end_ns"],
                "lm_head_rows": row["lm_head_rows"], "draft_lm_head_rows": [],
            })
        elif bounds and row["component"] == "draft":
            bounds[-1]["draft_lm_head_rows"].append(row["lm_head_rows"])
    return bounds


def hotspot_preview(report: Mapping[str, Any], top_n: int) -> list[dict[str, Any]]:
    rows = []
    timing_field = "simulated_device_ms_total" if report.get("simulated") is True else "measured_device_ms_total"
    for item in (report.get("top_hotspot_kernels") or ())[:top_n]:
        name = str(item.get("kernel_name") or item.get("name") or "<missing>")
        total = _finite_float_or_none(item.get(timing_field, item.get("total_ms")))
        share = _finite_float_or_none(item.get("share_pct", item.get("pct", item.get("share_of_busy_pct"))))
        if total is not None:
            rows.append({"name": name, "kernel_name": name, "total_ms": total,
                         timing_field: total, "share_pct": share, "pct": share})
            if "call_count" in item:
                rows[-1]["call_count"] = item["call_count"]
            if "decode_sections" in item:
                rows[-1]["section_ms_per_interval"] = [
                    section["ms_per_interval"] for section in item["decode_sections"]
                ]
                if variants := item.get("variant_inputs"):
                    # Grouped shapes are ordered lexically in C7. Keep one measured input
                    # with its original index so a worker can locate the remaining cases.
                    index, leading = max(enumerate(variants), key=lambda pair: pair[1]["measured_device_ms_total"])
                    rows[-1]["variant_count"] = len(variants)
                    rows[-1]["leading_variant"] = {
                        "index": index,
                        **{key: leading[key] for key in (
                            "input_shapes", "input_dtypes", "input_formats", "call_count", "measured_device_ms_total",
                        )},
                    }
            if item.get("input_shapes"):
                for key in ("input_shapes", "input_dtypes", "input_formats"):
                    rows[-1][key] = item.get(key)
    return rows


def simulation_lineage(report: Mapping[str, Any]) -> dict[str, Any]:
    if report.get("simulated") is True:
        return {"simulated": True, "qualification": report["qualification"], "evidence": report["evidence"]}
    return {}
