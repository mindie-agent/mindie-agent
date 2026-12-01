# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Screen candidate geometry using the canonical origin receipt."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt, StepSummaryMetrics
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

from .calibration_bundle import (
    _apply_calibration_overlay_to_case,
    load_bound_primitives,
    load_calibration_bundle,
)
from .values import _unwrap_model_input
from .workflow_catalog import BYTES_PER_GIB, require_hardware

SCREEN_CANDIDATE_SCHEMA = "mindie-sim.screen-candidate/1"


def _extract_knob_dict(raw_knobs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(raw_knobs, Mapping):
        for k, v in raw_knobs.items():
            out[str(k)] = v
    elif isinstance(raw_knobs, Sequence) and not isinstance(raw_knobs, (str, bytes)):
        for pair in raw_knobs:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out[str(pair[0])] = pair[1]
    return out


def _select_direction_metric(
    metric_name: str,
    direction: str,
    *,
    deployment_mode: str,
    ttft_ms: float | None,
    tpot_ms: float | None,
    throughput_tok_s: float | None,
    total_dies: int,
) -> float | None:
    norm = metric_name.strip().lower()
    if norm in {"ttft_ms", "prefill_ms", "ttft"}:
        return ttft_ms
    if norm in {"tpot_ms", "itl_ms", "decode_ms", "tpot"}:
        return tpot_ms
    if norm in {"step_ms", "latency_ms", "span_ms"}:
        return ttft_ms if deployment_mode == "pd_prefill" else tpot_ms
    if norm in {"tps_per_die", "goodput_tps_per_die", "throughput_per_die"}:
        return (throughput_tok_s / max(1, total_dies)) if throughput_tok_s is not None else None
    if norm in {"throughput_tok_s", "tps", "goodput_tps", "tok_s", "throughput"}:
        return throughput_tok_s
    if direction == "minimize":
        return ttft_ms if deployment_mode == "pd_prefill" else tpot_ms
    return throughput_tok_s


def screen_candidate_public(
    candidate: Mapping[str, Any], *,
    metric_name: str = "ttft_ms", direction: str = "minimize",
    calibration_profile: Mapping[str, Any] | Path | str | None = None,
) -> dict[str, Any]:
    """Project step timing, accepted-token goodput and HBM from the same replay."""
    if direction not in {"maximize", "minimize"}:
        raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
    if "model" not in candidate or "sku" not in candidate:
        raise ValueError("candidate requires 'model' and 'sku'")
    mode = candidate.get("deployment_mode") or "colocated"
    hw = require_hardware(candidate["sku"], "screen_candidate_public")
    input_len = int(candidate.get("input_len") or 1024)
    batch = int(candidate.get("batch_size") or 1)
    phase = "prefill" if mode == "pd_prefill" or (
        mode != "pd_decode" and metric_name.strip().lower() in {"ttft_ms", "prefill_ms", "ttft"}
    ) else "decode"
    opts = {
        "_stack_phase": phase, "prompt_tokens": input_len, "concurrency": batch,
        "output_tokens": int(candidate.get("output_len") or 256),
        "topology_preset": hw["topology_preset"], "deployment_mode": mode,
        **{key: value for key, value in candidate.items()
           if key not in {"model", "sku", "candidate_id", "input_len", "output_len", "batch_size", "extra_knobs"}
           and value is not None},
        **_extract_knob_dict(candidate.get("extra_knobs")),
    }
    case = compose_case(_unwrap_model_input(candidate["model"]), hw["sku"], **opts)
    case, primitives, provenance = _calibrate(case, calibration_profile, hw["sku"])
    spine = CanonicalOriginSpine(case, primitive_table=primitives)
    parallel = spine.case.runtime.parallel
    request = StepRequest(
        phase=phase, scope="model",
        tokens=int(opts["prompt_tokens"]) if phase == "prefill" else 1 + resolve_speculative_proposals(spine.case.runtime, phase=phase),
        context=0 if phase == "prefill" else int(opts["prompt_tokens"]),
        sequences=math.ceil(int(opts["concurrency"]) / parallel.dp),
    )
    if memory := _check_resident_weights(spine.case, request.phase):
        return _screen_report(candidate, hw, mode, metric_name, direction, parallel.world_size,
                              memory, None, "sim-builtin-baseline")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    receipt = spine.evaluate(spine.compile_physical_plan(graph, env.hardware), request.scope)
    return _screen_report(candidate, hw, mode, metric_name, direction, parallel.world_size,
                          receipt.memory, receipt.summary, provenance)


def _check_resident_weights(case, phase) -> MemoryCapacityReceipt | None:
    """Reject a guaranteed OOM before compiling or replaying an infeasible candidate."""
    memory = Memory(case, workspace_tokens=1)
    resident = memory.resident_memory_receipt(
        sequence_tokens=0, batch_per_dp=0, query_tokens=0, phase=phase,
    )
    die = max(resident.dies, key=lambda row: row.checkpoint_weight_bytes - row.usable_hbm_bytes)
    weights = die.checkpoint_weight_bytes
    budget = die.usable_hbm_bytes
    if weights > budget:
        return MemoryCapacityReceipt(case.machine.dies[die.die_id].memory_bytes, budget, weights, 0, 0, 0,
                                     weights, budget - weights, False, load_peak_hbm_bytes=weights)
    return None


def _calibrate(case, profile, sku):
    if profile is None:
        return case, None, "sim-builtin-baseline"
    bundle = load_calibration_bundle(profile, target_sku=sku)
    case, applied, _ = _apply_calibration_overlay_to_case(case, bundle)
    primitives = load_bound_primitives(bundle)
    return case, primitives, bundle["provenance"] if applied or primitives else "sim-builtin-baseline"


def _screen_report(candidate, hw, mode, metric, direction, dies,
                   memory: MemoryCapacityReceipt, summary: StepSummaryMetrics | None, provenance):
    span = summary.step_span_us / 1000 if summary is not None else None
    per_die = (
        summary.goodput_prefill_tps_per_die if summary.ttft_ms is not None
        else summary.goodput_decode_tps_per_die
    ) if summary is not None else None
    tps = per_die * dies if per_die is not None else None
    ttft = summary.ttft_ms if summary is not None else None
    tpot = summary.tpot_ms if summary is not None else None
    predicted = None
    if memory.fits_hbm:
        predicted = _select_direction_metric(
            metric, direction, deployment_mode=mode, ttft_ms=ttft,
            tpot_ms=tpot, throughput_tok_s=tps, total_dies=dies,
        )
        if metric.strip().lower() in {"step_ms", "latency_ms", "span_ms"}:
            predicted = span
        if predicted is None or not math.isfinite(predicted) or predicted <= 0:
            raise ModelingError(f"screen_candidate_invalid_metric:{metric}={predicted!r}")
    backend = "canonical_origin" if memory.fits_hbm else "capacity_ledger"
    return {
        "schema": SCREEN_CANDIDATE_SCHEMA, "candidate_id": candidate.get("candidate_id"),
        "hbm_feasible": memory.fits_hbm,
        "hbm_used_gib": round(memory.total_used_bytes / BYTES_PER_GIB, 4),
        "hbm_budget_gib": round(memory.usable_hbm_budget_bytes / BYTES_PER_GIB, 4),
        "hbm_headroom_gib": round(memory.headroom_bytes / BYTES_PER_GIB, 4),
        "hbm_load_peak_gib": round(memory.load_peak_hbm_bytes / BYTES_PER_GIB, 4),
        "world_size": dies,
        "metric_name": metric, "direction": direction,
        "predicted_metric": round(predicted, 6) if predicted is not None else None,
        "metrics": {
            "ttft_ms": _round_metric(ttft, memory.fits_hbm),
            "tpot_ms": _round_metric(tpot, memory.fits_hbm),
            "step_ms": _round_metric(span, memory.fits_hbm),
            "throughput_tok_s": _round_metric(tps, memory.fits_hbm, 4),
            "goodput_prefill_tps_per_die": None if summary is None else summary.goodput_prefill_tps_per_die,
            "goodput_decode_tps_per_die": None if summary is None else summary.goodput_decode_tps_per_die,
            "mfu": None if summary is None else summary.mfu,
            "mbu": None if summary is None else summary.mbu,
            "link_util": None if summary is None else summary.link_util,
        },
        "reject_reason": None if memory.fits_hbm else "hbm_oom",
        "execution_backend": backend,
        "degraded": False, "degraded_reasons": [],
        "sim_provenance": {
            "source": provenance, "sku": hw["sku"], "arch": hw["arch"],
            "topology_preset": hw["topology_preset"], "execution_backend": backend,
            "calibration_applied": provenance != "sim-builtin-baseline",
            "capacity_basis": "canonical_origin_receipt" if summary is not None else "checkpoint_weight_lower_bound",
        },
    }


def _round_metric(value: float | None, feasible: bool, digits: int = 6) -> float | None:
    return round(value, digits) if feasible and value is not None else None
