# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Metrics computed exclusively from request commit events.

[Role] Aggregate latency, throughput and request-level SLO outcomes.
[Invariants] Queue time is part of TTFT. Tokens credited by speculative batches
  share a commit time. Unserved requests remain in SLO denominators.
[Timeouts & Locks] O(requests) storage, no token history, I/O or locks.
[Side-Effect Policy] Does not change request progress or model parameters.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from mindie_agent.sim.feature_mechanisms import (
    DEFAULT_WATERFALL_CONTEXT,
    DEFAULT_WATERFALL_SEQUENCES,
    MONOTONIC_TOLERANCE_MS,
    MS_PRECISION_DIGITS,
    WATERFALL_SCHEMA,
    _build_waterfall_payload,
    _compare_pr_ablations,
    _ms_to_ns,
)
from mindie_agent.sim.schema.scenario import (
    evaluate_macro_wall_trigger as evaluate_macro_wall_trigger,
)

_P90_QUANTILE = 0.9
_P99_QUANTILE = 0.99
_GIB_BYTES = 1024 * 1024 * 1024






def distribution(values: Sequence[float]) -> dict:
    ordered = sorted(values)

    def percentile(fraction: float):
        if not ordered:
            return None
        index = fraction * (len(ordered) - 1)
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return {
        "count": len(ordered), "mean": sum(ordered) / len(ordered) if ordered else None,
        "min": ordered[0] if ordered else None,
        "p50": percentile(0.5), "p90": percentile(_P90_QUANTILE), "p99": percentile(_P99_QUANTILE),
        "max": ordered[-1] if ordered else None,
    }


def summarize(rows: Sequence[Mapping], slo, *, now_ms=None) -> dict:
    served = [row for row in rows if row["status"] == "served"]
    start = min((row["arrival_ms"] for row in rows), default=0)
    finish = max((row.get("last_token_abs_ms") or row.get("finish_ms") or start for row in rows), default=start)
    finish = max(finish, now_ms if now_ms is not None else finish)
    seconds = (finish - start) / 1000
    tokens = sum(row["generated_tokens"] for row in rows)
    configured = {key: value for key, value in slo.to_dict().items() if value is not None}
    passing, failures = [], {}
    for row in rows:
        reasons = [] if row["status"] == "served" else ["unserved"]
        for key, limit in configured.items():
            value = row["itl"]["max_ms"] if key == "itl_ms" else row[key]
            # A one-token response has no inter-token interval.
            if value is None and key in {"itl_ms", "tpot_ms"} and row["output_tokens"] == 1:
                continue
            if value is None or value > limit:
                reasons.append(key)
        if not reasons:
            passing.append(row)
        else:
            failures[row["request_id"]] = reasons
    return {
        **{key: distribution([row[key] for row in rows if row[key] is not None])
           for key in ("ttft_ms", "tpot_ms", "e2e_ms")},
        "makespan_ms": finish - start, "window_start_ms": start, "window_end_ms": finish,
        "total_requests": len(rows), "served_requests": len(served),
        "unserved_requests": len(rows) - len(served),
        "output_tokens": tokens, "output_tps": tokens / seconds if seconds > 0 else None,
        "request_tps": len(served) / seconds if seconds > 0 else None,
        "slo": {
            "limits": configured, "passing_requests": len(passing) if configured else None,
            "passing_fraction": len(passing) / len(rows) if configured and rows else None,
            "goodput_tps": (sum(row["generated_tokens"] for row in passing) / seconds
                            if configured and seconds > 0 else None),
            "failures": failures if configured else {},
        },
    }


def serving_boundaries(states, slo, *, host_results=False, client_delivery=False):
    """Keep output event windows separate from the legacy scheduler window."""
    rows = [state.to_dict() for state in states]
    metrics = {"device_token_commit": summarize(rows, slo)}
    fields = ("generated_tokens", "first_token_abs_ms", "last_token_abs_ms", "finish_ms",
              "ttft_ms", "tpot_ms", "e2e_ms", "status", "itl")
    for enabled, boundary, delivered in (
        (host_results, "host_result_ready", (state.host_result.row(state) for state in states)),
        (client_delivery, "client_delivery", (state.client_delivery.row(state) for state in states)),
    ):
        if not enabled:
            continue
        delivered = list(delivered)
        metrics[boundary] = summarize(delivered, slo)
        for row, output in zip(rows, delivered, strict=True):
            row.setdefault("boundaries", {})[boundary] = {key: output[key] for key in fields}
    return rows, metrics


def _pinned_track_options(
    ship_case: Mapping[str, Any], compose_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Reuse shipping precision and cache options across comparison tracks."""
    pinned_kwargs = dict(compose_kwargs)
    if "quant" not in pinned_kwargs:
        ss_ship = ((ship_case.get("runtime") or {}).get("metadata") or {}).get("single_spine") or {}
        if ss_ship.get("checkpoint_origin") == "verified_checkpoint_descriptor" and ss_ship.get("checkpoint_id"):
            pinned_kwargs["quant"] = "auto"
        elif ship_case.get("model", {}).get("quant") is not None:
            pinned_kwargs["quant"] = dict(ship_case["model"]["quant"])
        else:
            pinned_kwargs["quant"] = "bf16"
    ship_req = (
        (((ship_case.get("runtime") or {}).get("metadata") or {}).get("single_spine") or {})
        .get("contract_inputs", {})
        .get("requested_options", {})
    )
    if isinstance(ship_req, Mapping):
        for cache_key in ("kv_cache_dtype", "indexer_kv_dtype"):
            if cache_key not in pinned_kwargs and ship_req.get(cache_key):
                pinned_kwargs[cache_key] = ship_req[cache_key]
    return pinned_kwargs


def compare_feature_tracks(
    model: str | Mapping[str, Any],
    hardware: str | Mapping[str, Any] = "a3",
    *,
    runtime_stack: str | Mapping[str, Any] | None = None,
    phase: str = "decode",
    tokens: int = 1,
    context: int = DEFAULT_WATERFALL_CONTEXT,
    sequences: int = DEFAULT_WATERFALL_SEQUENCES,
    scope: str = "model",
    ablate_prs: bool = True,
    **compose_kwargs: Any,
) -> dict[str, Any]:
    """Compute canonical 4-track comparison (eager -> shipping -> proposed -> target) with integer-ns deltas."""
    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.prediction.network.analysis import analyze_network_efficiency

    cases: dict[str, dict[str, Any]] = {}
    analyses: dict[str, dict[str, Any]] = {}
    step_ns: dict[str, int] = {}
    base_kwargs = dict(compose_kwargs)
    ship_case = compose_case(
        model,
        hardware=hardware,
        runtime_stack=runtime_stack,
        feature_track="shipping",
        _stack_phase=phase,
        **base_kwargs,
    )
    pinned_kwargs = _pinned_track_options(ship_case, base_kwargs)
    for track_name in ("eager", "shipping", "proposed", "target"):
        case_dict = (
            ship_case
            if track_name == "shipping"
            else compose_case(
                model,
                hardware=hardware,
                runtime_stack=runtime_stack,
                feature_track=track_name,
                _stack_phase=phase,
                **pinned_kwargs,
            )
        )
        eff = analyze_network_efficiency(
            case_dict,
            phase=phase,
            tokens=tokens,
            context=context,
            sequences=sequences,
            scope=scope,
        )
        cases[track_name] = case_dict
        analyses[track_name] = eff
        step_ns[track_name] = _ms_to_ns(float(eff["graph_duration_ms"]))

    eager_ns, ship_ns = step_ns["eager"], step_ns["shipping"]
    prop_ns, targ_ns = step_ns["proposed"], step_ns["target"]
    target_eff = analyses["target"]
    roof_1p0_ms = max(
        float(target_eff.get("critical_path_roofline_ms") or 0.0),
        float(target_eff.get("physical_resource_cut_ms") or 0.0),
    ) or float(target_eff.get("total_roofline_ideal_ms") or 0.0)
    roof_ns = _ms_to_ns(roof_1p0_ms)

    reports = {
        t: (cases[t]["runtime"].get("metadata") or {}).get("feature_track_report") or {}
        for t in ("eager", "shipping", "proposed", "target")
    }
    pr_ablations: list[dict[str, Any]] = []
    loo_ablations: list[dict[str, Any]] = []
    if ablate_prs and reports["proposed"].get("unmerged_pr_mechanisms"):
        def measure(**track_options: Any) -> int:
            case = compose_case(
                model, hardware=hardware, runtime_stack=runtime_stack,
                _stack_phase=phase, **track_options, **pinned_kwargs,
            )
            analysis = analyze_network_efficiency(
                case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
            )
            return _ms_to_ns(float(analysis["graph_duration_ms"]))

        pr_ablations, loo_ablations = _compare_pr_ablations(
            reports["proposed"], ship_ns, prop_ns, measure=measure,
        )

    tol_ns = _ms_to_ns(MONOTONIC_TOLERANCE_MS)
    eager_monotonic = eager_ns + tol_ns >= ship_ns
    monotonic = (
        eager_monotonic
        and ship_ns + tol_ns >= prop_ns
        and prop_ns + tol_ns >= targ_ns
        and targ_ns + tol_ns >= roof_ns
    )
    return {
        "schema": WATERFALL_SCHEMA,
        "model": cases["shipping"]["model"]["name"],
        "hardware_sku": cases["shipping"]["machine"]["sku"],
        "runtime_stack": reports["shipping"].get("stack", "vllm-ascend"),
        "repository": reports["shipping"].get("repository", ""),
        "geometry": {
            "phase": phase, "tokens": int(tokens), "context": int(context),
            "sequences": int(sequences), "scope": scope,
        },
        "monotonic_verified": bool(monotonic),
        "eager_vs_shipping_monotonic": bool(eager_monotonic),
        "waterfall": _build_waterfall_payload(
            analyses=analyses, reports=reports, step_ns=step_ns,
            roof_ns=roof_ns, roof_1p0_ms=roof_1p0_ms,
            pr_ablations=pr_ablations, loo_ablations=loo_ablations,
        ),
        "efficiency_reference": {
            "physical_ideal_ms": round(roof_1p0_ms, MS_PRECISION_DIGITS),
            "basis": "physical_1p0x_critical_path_roofline",
        },
    }
