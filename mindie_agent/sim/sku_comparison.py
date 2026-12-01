# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-SKU same-config causal performance, efficiency and SLA comparison.

[Role]
  Evaluate two or more hardware SKUs under an identical model, parallelism,
  prompt/context geometry and SLA budget, producing exact latency, 4D
  utilization, VRAM capacity, SLA throughput and operator-family deltas.
[Invariants]
  Zero cross-call result caching: every SKU executes through the real causal
  ``Engine`` in its own fresh ``EvaluationContext``, and the compiled C11
  ``_engine_accel`` library is warmed once in the parent before any worker
  starts.  Each SKU composes its own case (``quant=None`` unless the caller
  overrides it) so a capability-dependent implementation is lowered honestly.
  Work is flattened over ``(sku, scenario)`` into exactly one bounded pool.
[Timeouts & Locks]
  One ``ProcessPoolExecutor`` sized by ``runtime_advisor.resolve_jobs``; a single
  worker runs the direct sequential path.  ``except TimeoutError: raise``
  precedes every ``except OSError:``.
[Side-Effect Policy]
  Pure in-memory evaluation; emits at most one stderr advisory before a heavy
  degraded run.  Public output carries only the compiler basename.
"""
from __future__ import annotations

import multiprocessing
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from inspect import signature
from typing import Any

from . import runtime_advisor
from .compose import compose_case
from .prediction.network.analysis import analyze_network_efficiency
from .prediction.network.attribution import apply_sla_baseline_gains
from .prediction.network.sla import (
    DEFAULT_MAX_SEQUENCES,
    DEFAULT_SLA_MS,
    DEFAULT_SLA_SCENARIOS,
    SLA_SENSITIVITY_BASELINE,
    solve_sla_sizing,
)
from .prediction.structure import parse_case
from .schema.common import ModelingError

MIN_SKU_COUNT = 2
MS_PER_SECOND = 1000.0
DEFAULT_SCOPE = "body"
DEFAULT_PHASE = "decode"
MICROSECONDS_PER_MS = 1000
DEFAULT_QUERY_TOKENS = 1
PER_WORKER_RAM_GIB = 1.5
RATIO_PRECISION_DIGITS = 6
FAMILY_KEYS = (
    "attention", "moe_routed", "moe_dispatch_combine", "dense_gemm",
    "collective", "norm_activation",
)
#: Compose options other than the model, hardware and quantization inputs supplied by compare_skus.
_COMPOSE_OPTION_NAMES = frozenset(signature(compose_case).parameters) - {"model", "hardware", "quant"}
#: Parallel overrides applied onto ``case["runtime"]["parallel"]`` after ``compose_case``.
_POST_PARALLEL_KEYS = frozenset({"cp_plan", "enable_dsa_cp", "expert_tp", "expert_dp"})
_PARALLEL_ALIAS_KEYS = frozenset({"cp", "etp"})
_ACCEPTED_COMPARE_KEYS = _COMPOSE_OPTION_NAMES | _POST_PARALLEL_KEYS | _PARALLEL_ALIAS_KEYS
#: Hardware-profile fields kept on inline hardware dicts rather than popped as compose kwargs.
_INLINE_HARDWARE_ONLY_KEYS = frozenset({
    "hardware_derivation", "aic_count", "aiv_count", "memory_bytes",
    "hbm_peak_bytes_per_s", "hbm_efficiency", "mte2_ceiling_bytes_per_s", "mte2_efficiency",
})
#: Per-SKU mapping keys routed as compose/parallel overrides rather than raw hardware fields.
_SKU_COMPOSE_OVERRIDE_KEYS = (_ACCEPTED_COMPARE_KEYS - _INLINE_HARDWARE_ONLY_KEYS) | frozenset({"quant"})
#: Flat parallel axis keys that a nested ``parallel`` mapping or ``parallel="auto"`` supersedes.
_FLAT_PARALLEL_AXIS_KEYS = frozenset({"tp", "dp", "ep", "pp", "pcp", "dcp"})


def _resolve_sku_label(spec: str | Mapping[str, Any]) -> str:
    if isinstance(spec, str):
        return spec
    return str(spec.get("name") or spec.get("sku") or "custom_sku")


def _unpack_parallel_mapping(
    raw_parallel: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a nested ``parallel`` dict into compose axes and post-parallel overrides."""
    allowed = _FLAT_PARALLEL_AXIS_KEYS | _POST_PARALLEL_KEYS | _PARALLEL_ALIAS_KEYS
    unknown = sorted(str(k) for k in raw_parallel if str(k) not in allowed)
    if unknown:
        raise ModelingError(f"unknown_parallel_axis:{','.join(unknown)}")
    compose_axes: dict[str, Any] = {}
    post_axes: dict[str, Any] = {}
    dcp_val = raw_parallel.get("dcp")
    cp_val = raw_parallel.get("cp")
    if dcp_val is not None and cp_val is not None and int(dcp_val) != int(cp_val):
        raise ModelingError(f"cp_dcp_conflict:{cp_val}!={dcp_val}")
    if dcp_val is not None or cp_val is not None:
        compose_axes["dcp"] = int(dcp_val if dcp_val is not None else cp_val)
    etp_val = raw_parallel.get("etp")
    expert_tp_val = raw_parallel.get("expert_tp")
    if etp_val is not None and expert_tp_val is not None and int(etp_val) != int(expert_tp_val):
        raise ModelingError(f"expert_tp_conflict:{etp_val}!={expert_tp_val}")
    if expert_tp_val is not None or etp_val is not None:
        post_axes["expert_tp"] = int(expert_tp_val if expert_tp_val is not None else etp_val)
    for key in _FLAT_PARALLEL_AXIS_KEYS:
        if key != "dcp" and raw_parallel.get(key) is not None:
            compose_axes[key] = int(raw_parallel[key])
    for key in _POST_PARALLEL_KEYS:
        if key != "expert_tp" and raw_parallel.get(key) is not None:
            post_axes[key] = raw_parallel[key]
    return compose_axes, post_axes


def _extract_compose_and_parallel(
    options: Mapping[str, Any], *, strict: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split canonical compose kwargs and post-compose ParallelSpec overrides."""
    if strict:
        unknown = sorted(key for key in options if key not in _ACCEPTED_COMPARE_KEYS)
        if unknown:
            raise ModelingError(f"sku_comparison_unknown_options:{','.join(unknown)}")
    kwargs: dict[str, Any] = {}
    post_parallel: dict[str, Any] = {}
    raw_parallel = options.get("parallel")
    if isinstance(raw_parallel, Mapping):
        p_compose, p_post = _unpack_parallel_mapping(raw_parallel)
        kwargs.update(p_compose)
        post_parallel.update(p_post)
    elif raw_parallel is not None:
        kwargs["parallel"] = raw_parallel
    dcp_val = options.get("dcp")
    cp_val = options.get("cp")
    if dcp_val is not None and cp_val is not None and int(dcp_val) != int(cp_val):
        raise ModelingError(f"cp_dcp_conflict:{cp_val}!={dcp_val}")
    resolved_dcp = dcp_val if dcp_val is not None else cp_val
    if resolved_dcp is not None:
        kwargs["dcp"] = int(resolved_dcp)
    etp_val = options.get("etp")
    expert_tp_val = options.get("expert_tp")
    if etp_val is not None and expert_tp_val is not None and int(etp_val) != int(expert_tp_val):
        raise ModelingError(f"expert_tp_conflict:{etp_val}!={expert_tp_val}")
    resolved_etp = expert_tp_val if expert_tp_val is not None else etp_val
    if resolved_etp is not None:
        post_parallel["expert_tp"] = int(resolved_etp)
    for key in _COMPOSE_OPTION_NAMES:
        if key in {"dcp", "parallel"}:
            continue
        if options.get(key) is not None:
            kwargs[key] = options[key]
    for key in _POST_PARALLEL_KEYS:
        if key == "expert_tp":
            continue
        if options.get(key) is not None:
            post_parallel[key] = options[key]
    return kwargs, post_parallel


def _apply_post_parallel(
    composed: dict[str, Any], post_parallel: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply canonical ParallelSpec-only overrides and revalidate the composed case."""
    if not post_parallel:
        return composed
    runtime = dict(composed.get("runtime") or {})
    parallel = dict(runtime.get("parallel") or {})
    parallel.update(post_parallel)
    if post_parallel.get("cp_plan") == "dsa_cp":
        parallel["enable_dsa_cp"] = True
    runtime["parallel"] = parallel
    updated = {**composed, "runtime": runtime}
    parsed = parse_case(updated)
    updated["runtime"] = {**runtime, "parallel": parsed.runtime.parallel.to_dict()}
    return updated


def _workload_geometry(parsed, *, context: int | None,
                       query_tokens: int | None,
                       phase: str = DEFAULT_PHASE) -> dict[str, int]:
    """Explicit workload geometry derived from the composed case.

    ``analyze_network_efficiency`` defaults to context zero and one sequence;
    every comparison entry therefore states the geometry it actually priced.
    For ``phase="prefill"``, an uncached prompt runs as query tokens on top of
    its declared cached prefix; for ``phase="decode"``, the prompt forms the
    existing context and the default step decodes one token per sequence.
    """
    parallel = parsed.runtime.parallel
    requests = tuple(parsed.workload.requests)
    prompts = [int(request.prompt_tokens) for request in requests]
    dp_replicas = max(1, int(parallel.dp))
    per_dp_requests = (
        (len(prompts) + dp_replicas - 1) // dp_replicas
        if prompts else int(parsed.runtime.max_num_seqs)
    )
    is_prefill = str(phase or DEFAULT_PHASE).strip().lower() == "prefill"
    if is_prefill:
        if requests:
            rep = max(
                requests,
                key=lambda req: (
                    max(0, int(req.prompt_tokens) - int(getattr(req, "prefix_tokens", 0) or 0)),
                    int(req.prompt_tokens),
                ),
            )
            rep_prompt = int(rep.prompt_tokens)
            max_cached_prefix = max(0, rep_prompt - DEFAULT_QUERY_TOKENS)
            rep_prefix = min(max_cached_prefix, max(0, int(getattr(rep, "prefix_tokens", 0) or 0)))
            default_context = rep_prefix
            default_query = max(DEFAULT_QUERY_TOKENS, rep_prompt - rep_prefix)
        else:
            default_context = 0
            default_query = DEFAULT_QUERY_TOKENS
        resolved_context = int(context) if context is not None else default_context
        resolved_query = int(query_tokens) if query_tokens is not None else default_query
    else:
        resolved_context = (int(context) if context is not None
                            else max(prompts or [0]))
        resolved_query = (int(query_tokens) if query_tokens is not None
                          else DEFAULT_QUERY_TOKENS)
    return {
        "context": resolved_context,
        "query_tokens_per_sequence": resolved_query,
        "sequences_per_dp": max(1, min(int(parsed.runtime.max_num_seqs), per_dp_requests)),
    }


def _step_geometry(parsed, geometry: Mapping[str, int], *, phase: str) -> tuple[int, int]:
    """Scheduled per-step ``(tokens_per_seq, sequences)`` honoring chunked-prefill budgets."""
    q_tokens = int(geometry["query_tokens_per_sequence"])
    seqs = int(geometry["sequences_per_dp"])
    if str(phase or DEFAULT_PHASE).strip().lower() == "prefill" and bool(
        getattr(parsed.runtime, "enable_chunked_prefill", False)
    ):
        budget = max(1, int(parsed.runtime.max_num_batched_tokens))
        max_input = int(getattr(parsed.runtime, "max_num_input_tokens", 0) or 0)
        if max_input > 0:
            budget = min(budget, max_input)
        if q_tokens > budget:
            return budget, 1
        if seqs * q_tokens > budget:
            return q_tokens, max(1, budget // q_tokens)
    return q_tokens, seqs


def _summary_metrics(effective: Mapping[str, Any]) -> dict[str, Any]:
    families: dict[str, float] = {}
    for row in effective.get("breakdown_by_family", ()) or ():
        if not isinstance(row, Mapping):
            continue
        family = str(row.get("family", ""))
        families[family] = families.get(family, 0.0) + float(
            row.get("total_ms", 0.0))
    return {
        "step_ms": float(effective["graph_duration_ms"]),
        "operator_sum_ms": float(effective.get("operator_sum_ms") or 0.0),
        "bottleneck": effective.get("dominant_bottleneck"),
        "mbu": effective.get("network_mbu"),
        "cube_mfu": effective.get("network_cube_mfu"),
        "vec_mfu": effective.get("network_vec_mfu"),
        "link_util": effective.get("network_link_util"),
        "roofline_efficiency": effective.get("network_roofline_efficiency"),
        "family_breakdown": families,
    }


def _runtime_profile(case_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Declared quantization / kernel profile of this SKU's own composition."""
    runtime = case_dict.get("runtime") or {}
    model = case_dict.get("model") or {}
    quant = model.get("quant") if isinstance(model.get("quant"), Mapping) else None
    metadata = runtime.get("metadata") or {}
    profile = metadata.get("va_profile") if isinstance(metadata, Mapping) else None
    return {
        "quantization": quant.get("name") if quant else None,
        "weight_format": quant.get("weight_format") if quant else None,
        "expert_weight_format": quant.get("expert_weight_format") if quant else None,
        "kv_dtype": quant.get("kv_dtype") if quant else None,
        "hardware_sku": (profile or {}).get("sku") if isinstance(profile, Mapping) else None,
        "graph_capture_mode": runtime.get("graph_capture_mode"),
        "quantization_basis": ((profile or {}).get("quantization_basis")
                               if isinstance(profile, Mapping) else None),
    }


def _evaluate_sku(payload: Mapping[str, Any]) -> dict[str, Any]:
    """One SKU's efficiency point plus its first SLA scenario (picklable)."""
    started = time.perf_counter()
    case_dict = payload["case"]
    parsed = parse_case(case_dict)
    num_dies = max(1, len(parsed.machine.dies))
    geometry = payload["geometry"]
    from .prediction.evaluation import EvaluationContext
    eval_ctx = EvaluationContext.create(parsed)
    step_tokens, step_seqs = _step_geometry(parsed, geometry, phase=payload["phase"])
    effective = analyze_network_efficiency(
        parsed, phase=payload["phase"],
        tokens=step_tokens,
        context=geometry["context"],
        sequences=step_seqs,
        scope=payload["scope"],
        evaluation_context=eval_ctx,
    )
    sla = solve_sla_sizing(
        parsed, sla_ms=payload["sla_ms"], context=geometry["context"],
        tokens_per_seq=geometry["query_tokens_per_sequence"],
        max_sequences_per_dp=payload["max_batch"], phase=payload["phase"],
        scope=payload["scope"], scenarios=[payload["scenario"]],
        sensitivity=payload["sensitivity"], jobs=1, base_b_hint=1,
        evaluation_context=eval_ctx,
    )
    return {
        "sku": payload["sku"],
        "num_devices": num_dies,
        "parallel": parsed.runtime.parallel.to_dict(),
        "geometry": dict(geometry),
        "elapsed_ms": round((time.perf_counter() - started) * MS_PER_SECOND, 2),
        "metrics": _summary_metrics(effective),
        "runtime_profile": _runtime_profile(case_dict),
        "sla_scenario": sla["scenarios"][0],
        "base_b_hint": int(sla["scenarios"][0].get("base_b_hint") or 1),
        "async_scheduling_memory": sla.get("async_scheduling_memory"),
        "solver": sla.get("solver"),
        "sla_header": {
            **{
                key: sla.get(key) for key in
                ("schema", "sla_ms", "context", "phase", "scope", "tokens_per_seq",
                 "emitted_tokens_per_seq", "dp", "max_sequences_per_dp")
            },
            "num_devices": num_dies,
        },
        "accel_status": effective.get("accel_status"),
        "engine_backend": effective.get("engine_backend"),
    }


def _evaluate_scenario(payload: Mapping[str, Any]) -> dict[str, Any]:
    """One ``(sku, scenario)`` counterfactual in its own worker."""
    parsed = parse_case(payload["case"])
    sla = solve_sla_sizing(
        parsed, sla_ms=payload["sla_ms"], context=payload["context"],
        tokens_per_seq=payload["query_tokens_per_sequence"],
        max_sequences_per_dp=payload["max_batch"], phase=payload["phase"],
        scope=payload["scope"], scenarios=[payload["scenario"]],
        sensitivity=payload["sensitivity"], jobs=1,
        base_b_hint=payload["base_b_hint"],
    )
    return {
        "sku": payload["sku"],
        "sku_index": int(payload["sku_index"]),
        "sla_scenario": sla["scenarios"][0],
        "accel_status": None, "engine_backend": None,
    }


def _run_tasks(tasks, workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [fn(payload) for fn, payload in tasks]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(fn, payload) for fn, payload in tasks]
        return [future.result() for future in futures]


def _compose_with_post_parallel(
    model: str, hardware_target: Any,
    sku_kwargs: Mapping[str, Any], sku_post: Mapping[str, Any],
) -> dict[str, Any]:
    """Compose a SKU case, deferring ``ep`` validation when ``expert_tp`` alters EP divisibility."""
    call_kwargs = dict(sku_kwargs)
    effective_post = dict(sku_post)
    etp_val = effective_post.get("expert_tp")
    ep_val = call_kwargs.get("ep")
    if etp_val is not None and int(etp_val) > 1 and ep_val is not None and int(ep_val) > 1:
        tp_v = max(1, int(call_kwargs.get("tp") or 1))
        dp_v = max(1, int(call_kwargs.get("dp") or 1))
        pcp_v = max(1, int(call_kwargs.get("pcp") or 1))
        ep_v, etp_v = int(ep_val), int(etp_val)
        if tp_v % ep_v != 0 and ep_v % tp_v != 0:
            world_dp = dp_v * tp_v * pcp_v
            ep_proxy = ep_v * etp_v if (world_dp % (ep_v * etp_v) == 0) else world_dp
            call_kwargs["ep"] = ep_proxy
            effective_post["ep"] = ep_v
    composed = compose_case(model=model, hardware=hardware_target, **call_kwargs)
    return _apply_post_parallel(composed, effective_post)


def _resolve_sku_case(
    model: str,
    spec: str | Mapping[str, Any],
    base_kwargs: Mapping[str, Any],
    base_post_parallel: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Compose and validate one SKU entry, honoring per-SKU compose/parallel overrides."""
    label = _resolve_sku_label(spec)
    sku_kwargs = dict(base_kwargs)
    sku_post = dict(base_post_parallel)
    if isinstance(spec, str):
        hardware_target: Any = spec
    elif isinstance(spec, Mapping):
        per_sku_raw = {k: v for k, v in spec.items() if k in _SKU_COMPOSE_OVERRIDE_KEYS}
        hw_only = {k: v for k, v in spec.items() if k not in _SKU_COMPOSE_OVERRIDE_KEYS}
        if "quant" in per_sku_raw and per_sku_raw["quant"] is not None:
            sku_kwargs["quant"] = per_sku_raw.pop("quant")
        per_compose, per_post = _extract_compose_and_parallel(per_sku_raw, strict=False)
        if isinstance(per_compose.get("parallel"), str):
            for axis in _FLAT_PARALLEL_AXIS_KEYS:
                sku_kwargs.pop(axis, None)
        elif any(axis in per_compose for axis in _FLAT_PARALLEL_AXIS_KEYS):
            sku_kwargs.pop("parallel", None)
        sku_kwargs.update(per_compose)
        sku_post.update(per_post)
        base_hw = hw_only.get("base_hardware")
        has_inline_hw = (
            ("device" in hw_only and "links" in hw_only)
            or any(k in hw_only for k in (
                "archetype", "hbm_gb", "hbm_bw_gbps", "cube_fp16_tflops",
            ))
        )
        if base_hw:
            extras = {
                k: v for k, v in hw_only.items()
                if k not in {"name", "base_hardware"}
            }
            if extras:
                hardware_target = {**extras, "sku": str(hw_only.get("sku") or base_hw)}
            else:
                hardware_target = str(base_hw)
        elif hw_only.get("sku") or has_inline_hw:
            hardware_target = dict(hw_only)
            if not hardware_target.get("sku"):
                hardware_target["sku"] = str(hw_only.get("name") or "CUSTOM_INLINE_SKU")
        else:
            raise ModelingError(f"sku_comparison_hardware_spec_missing:{label}")
    else:
        raise ModelingError(f"sku_comparison_invalid_spec:{spec!r}")
    return label, _compose_with_post_parallel(model, hardware_target, sku_kwargs, sku_post)


def compare_skus(
    model: str,
    skus: Sequence[str | Mapping[str, Any]],
    *,
    sla_ms: float | None = DEFAULT_SLA_MS,
    max_batch: int = DEFAULT_MAX_SEQUENCES,
    sensitivity: str = SLA_SENSITIVITY_BASELINE,
    scope: str = DEFAULT_SCOPE,
    phase: str = DEFAULT_PHASE,
    context: int | None = None,
    query_tokens_per_sequence: int | None = None,
    quant: str | Mapping[str, Any] | None = None,
    jobs: int | str = "auto",
    emit_advisory: bool = True,
    **compose_options: Any,
) -> dict[str, Any]:
    """Compare ``>= 2`` SKUs under identical model and deployment geometry."""
    if len(skus) < MIN_SKU_COUNT:
        raise ValueError("compare_skus requires at least two SKUs")
    wall_start = time.perf_counter()
    # Prebuild/warm the compiled kernel once in the parent: workers then map the
    # immutable library instead of compiling in a stampede.
    runtime_advisor.probe_host_environment(ensure_accel=True)
    base_kwargs, base_post_parallel = _extract_compose_and_parallel(
        compose_options, strict=True,
    )
    if quant is not None:
        base_kwargs["quant"] = quant
    resolved: list[tuple[str, dict[str, Any], dict[str, int]]] = []
    for spec in skus:
        label, composed = _resolve_sku_case(
            model, spec, base_kwargs, base_post_parallel,
        )
        sku_geometry = _workload_geometry(
            parse_case(composed), context=context,
            query_tokens=query_tokens_per_sequence,
            phase=phase,
        )
        resolved.append((label, composed, sku_geometry))
    geometry = resolved[0][2]
    scenarios = ([DEFAULT_SLA_SCENARIOS[0]]
                 if str(sensitivity).strip().lower() == SLA_SENSITIVITY_BASELINE
                 else list(DEFAULT_SLA_SCENARIOS))
    has_sla = sla_ms is not None and float(sla_ms) > 0.0
    per_sku_tasks = len(resolved) if has_sla else 0
    work_units = max(1, per_sku_tasks * max(1, len(scenarios)) + len(resolved))
    workers = runtime_advisor.resolve_jobs(
        jobs, task_count=work_units,
        per_worker_ram_gib=PER_WORKER_RAM_GIB)
    if emit_advisory:
        runtime_advisor.emit_heavy_run_notice(
            "compare-skus", workers=workers, work_units=work_units)
    baseline_tasks = [
        (_evaluate_sku if has_sla else _efficiency_only,
         {"sku": label, "sku_index": idx, "case": case_dict, "geometry": sku_geom,
          "phase": phase, "scope": scope, "sla_ms": sla_ms or 0.0,
          "max_batch": max_batch, "scenario": scenarios[0],
          "sensitivity": sensitivity})
        for idx, (label, case_dict, sku_geom) in enumerate(resolved)
    ]
    reports = _run_tasks(baseline_tasks, workers)
    hints = {idx: int(row.get("base_b_hint") or 1) for idx, row in enumerate(reports)}
    follow_tasks = []
    if has_sla:
        for idx, (label, case_dict, sku_geom) in enumerate(resolved):
            for scenario in scenarios[1:]:
                follow_tasks.append((_evaluate_scenario, {
                    "sku": label, "sku_index": idx, "case": case_dict,
                    "sla_ms": sla_ms,
                    "context": sku_geom["context"],
                    "query_tokens_per_sequence": sku_geom["query_tokens_per_sequence"],
                    "max_batch": max_batch, "phase": phase, "scope": scope,
                    "scenario": scenario, "sensitivity": sensitivity,
                    "base_b_hint": hints.get(idx, 1)}))
    extra = _run_tasks(follow_tasks, workers) if follow_tasks else []
    for row in extra:
        target = reports[int(row["sku_index"])]
        target.setdefault("sla_scenarios", []).append(row["sla_scenario"])
        if row.get("accel_status") is not None:
            target.setdefault("accel_statuses", []).append(row["accel_status"])
    for row in reports:
        # ``sla_ms=None`` comparisons publish efficiency only: there is no
        # baseline scenario to order or to express gains against.
        if "sla_scenario" not in row:
            row.setdefault("sla_scenarios", [])
            continue
        ordered = [row.pop("sla_scenario"), *row.get("sla_scenarios", [])]
        row["sla_scenarios"] = ordered
        apply_sla_baseline_gains(ordered, ordered[0])
        num_dies = max(1, int(row.get("num_devices") or 1))
        for item in ordered:
            item_tps = float(item.get("tps_feasible") or 0.0)
            item["tps_per_die"] = item_tps / float(num_dies)
        base_tps = float(ordered[0].get("tps_feasible") or 0.0)
        row["tps_feasible"] = base_tps
        row["tps_per_die"] = base_tps / float(num_dies)
    reference = reports[0]
    comparisons = [_compare_pair(reference, candidate) for candidate in reports[1:]]
    wall_ms = round((time.perf_counter() - wall_start) * MS_PER_SECOND, 2)
    statuses = [row.get("accel_status") for row in reports if row.get("accel_status")]
    coverage = _coverage(statuses)
    env, advisory = runtime_advisor.build_runtime_environment(
        workers_used=workers, estimated_work_units=work_units)
    env["wall_ms"] = wall_ms
    env["workers_used"] = workers
    env["execution_backend"] = coverage["execution_backend"]
    env["native_steps"] = coverage["native_steps"]
    env["python_steps"] = coverage["python_steps"]
    return {
        "schema": "mindie-sim.sku-comparison/1",
        "model": model,
        "scope": scope,
        "phase": phase,
        "quant": quant,
        "geometry": geometry,
        "sla_ms": sla_ms,
        "sensitivity": sensitivity,
        "scenarios_evaluated": [scenario.get("id") for scenario in scenarios],
        "skus": reports,
        "comparisons": comparisons,
        "execution_coverage": coverage,
        "runtime_environment": env,
        "agent_advisory": advisory,
    }


def _efficiency_only(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Efficiency point only, for ``sla_ms=None`` comparisons."""
    started = time.perf_counter()
    parsed = parse_case(payload["case"])
    num_dies = max(1, len(parsed.machine.dies))
    geometry = payload["geometry"]
    step_tokens, step_seqs = _step_geometry(parsed, geometry, phase=payload["phase"])
    effective = analyze_network_efficiency(
        parsed, phase=payload["phase"],
        tokens=step_tokens,
        context=geometry["context"],
        sequences=step_seqs, scope=payload["scope"])
    return {
        "sku": payload["sku"],
        "num_devices": num_dies,
        "parallel": parsed.runtime.parallel.to_dict(),
        "geometry": dict(geometry),
        "elapsed_ms": round((time.perf_counter() - started) * MS_PER_SECOND, 2),
        "metrics": _summary_metrics(effective),
        "runtime_profile": _runtime_profile(payload["case"]),
        "sla_scenarios": [],
        "accel_status": effective.get("accel_status"),
        "engine_backend": effective.get("engine_backend"),
    }


def _coverage(statuses) -> dict[str, Any]:
    rows = [status for status in statuses if isinstance(status, Mapping)]
    native = sum(int(row.get("native_steps") or 0) for row in rows)
    python = sum(int(row.get("python_steps") or 0) for row in rows)
    if native and python:
        backend = runtime_advisor.BACKEND_MIXED
    elif native:
        backend = runtime_advisor.BACKEND_C11
    else:
        backend = runtime_advisor.BACKEND_PYTHON
    return {"execution_backend": backend, "native_steps": native,
            "python_steps": python, "engines_reported": len(rows)}


def _family_totals(row: Mapping[str, Any]) -> dict[str, float]:
    return dict(row.get("metrics", {}).get("family_breakdown") or {})


def _compare_pair(reference: Mapping[str, Any],
                  candidate: Mapping[str, Any]) -> dict[str, Any]:
    ref_step = max(float(reference["metrics"]["step_ms"]), 1e-12)
    cand_step = max(float(candidate["metrics"]["step_ms"]), 1e-12)
    ref_rows = reference.get("sla_scenarios") or []
    cand_rows = candidate.get("sla_scenarios") or []
    ref_base = ref_rows[0] if ref_rows else {}
    cand_base = cand_rows[0] if cand_rows else {}
    ref_tps = float(ref_base.get("tps_feasible") or 0.0)
    cand_tps = float(cand_base.get("tps_feasible") or 0.0)
    ref_families = _family_totals(reference)
    cand_families = _family_totals(candidate)
    family_delta = {
        key: round(cand_families.get(key, 0.0) - ref_families.get(key, 0.0), RATIO_PRECISION_DIGITS)
        for key in sorted(set(ref_families) | set(cand_families))
    }
    dies_ref = max(1, int(reference.get("num_devices")
                          or reference.get("sla_header", {}).get("num_devices")
                          or reference.get("sla_header", {}).get("dp") or 1))
    dies_cand = max(1, int(candidate.get("num_devices")
                           or candidate.get("sla_header", {}).get("num_devices")
                           or candidate.get("sla_header", {}).get("dp") or 1))
    return {
        "reference_sku": reference["sku"],
        "candidate_sku": candidate["sku"],
        "step_ms_delta": round(cand_step - ref_step, RATIO_PRECISION_DIGITS),
        "step_speedup_x": round(ref_step / cand_step, RATIO_PRECISION_DIGITS),
        "tps_feasible_gain_x": (round(cand_tps / ref_tps, RATIO_PRECISION_DIGITS)
                                if ref_tps > 0.0 else None),
        "tps_per_die_gain_x": (
            round((cand_tps / float(dies_cand)) / (ref_tps / float(dies_ref)), RATIO_PRECISION_DIGITS)
            if ref_tps > 0.0 and cand_tps > 0.0 else None),
        "b_feasible_delta": (int(cand_base.get("b_feasible") or 0)
                            - int(ref_base.get("b_feasible") or 0)),
        "b_vram_max_delta": (int(cand_base.get("b_vram_max") or 0)
                            - int(ref_base.get("b_vram_max") or 0)),
        "family_exposed_ms_delta": family_delta,
    }
