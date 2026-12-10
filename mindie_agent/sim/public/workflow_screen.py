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

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, TypeGuard

from mindie_agent.contracts.sim_screen import (
    MetricDirection,
    ScreenStatus,
    SimScreenEntry,
    SimScreenResult,
    metric_unit,
)
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    emit_error_result,
    emit_raw_json,
    load_json_input_file,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import MindieCoreError
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.bindings import _CaseValue
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt, StepSummaryMetrics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import json_payload, normalize_json_object
from mindie_agent.sim.schema.memory import DieResidentReceipt
from mindie_agent.sim.schema.step import Phase, StepRequest

from .calibration_bundle import (
    _apply_calibration_overlay_to_case,
    load_bound_primitives,
    load_calibration_bundle,
)
from .values import _unwrap_model_input
from .workflow_catalog import BYTES_PER_GIB, _SupportedHardware, require_hardware

SCREEN_CANDIDATE_SCHEMA = "mindie-sim.screen-candidate/1"

_CaseDocument: TypeAlias = dict[str, _CaseValue]
_CalibrationProfile: TypeAlias = Mapping[str, _CaseValue] | Path | str
_CandidateValue: TypeAlias = _CaseValue | Path
_Candidate: TypeAlias = Mapping[str, _CandidateValue]


class _ScreenProvenance(TypedDict):
    source: str
    sku: _CaseValue
    arch: _CaseValue
    topology_preset: _CaseValue
    execution_backend: str
    calibration_applied: bool
    capacity_basis: str


class _ScreenReport(TypedDict):
    schema: str
    candidate_id: _CandidateValue
    hbm_feasible: bool
    hbm_used_gib: float
    hbm_budget_gib: float
    hbm_headroom_gib: float
    hbm_load_peak_gib: float
    world_size: int
    metric_name: str
    direction: str
    predicted_metric: float | None
    metrics: dict[str, float | None]
    reject_reason: str | None
    status: ScreenStatus
    infra_error_reason: str | None
    unit: str
    execution_backend: str
    degraded: bool
    degraded_reasons: list[str]
    sim_provenance: _ScreenProvenance


class _ScreenIdentity(TypedDict):
    candidate_id: str
    source_digest: _CandidateValue
    config_key: _CandidateValue
    target_knobs: tuple[tuple[str, str], ...]
    sim_headroom_ratio: _CandidateValue


def _is_knob_pair(value: _CaseValue) -> TypeGuard[Sequence[_CaseValue]]:
    return isinstance(value, (list, tuple)) and len(value) == 2


def _extract_knob_dict(raw_knobs: _CandidateValue) -> _CaseDocument:
    out: _CaseDocument = {}
    if isinstance(raw_knobs, Mapping):
        for k, v in raw_knobs.items():
            out[str(k)] = v
    elif isinstance(raw_knobs, Sequence) and not isinstance(raw_knobs, (str, bytes)):
        for pair in raw_knobs:
            if _is_knob_pair(pair):
                out[str(pair[0])] = pair[1]
    return out


def _candidate_int(value: _CandidateValue) -> int:
    if isinstance(value, (int, float, str, bytes, bytearray)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _require_candidate_sku(value: _CandidateValue) -> str:
    if not isinstance(value, str):
        raise TypeError(f"screen_candidate_sku_invalid:{value!r}")
    return value


def _select_direction_metric(
    metric_name: str,
    *,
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
    if norm in {"tps_per_die", "goodput_tps_per_die", "throughput_per_die"}:
        return (throughput_tok_s / max(1, total_dies)) if throughput_tok_s is not None else None
    if norm in {"throughput_tok_s", "tps", "goodput_tps", "tok_s", "throughput"}:
        return throughput_tok_s
    return None


def screen_candidate_public(
    candidate: _Candidate, *,
    metric_name: str = "ttft_ms", direction: str = "minimize",
    calibration_profile: _CalibrationProfile | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _ScreenReport:
    """Project step timing, accepted-token goodput and HBM from the same replay."""
    if direction not in {"maximize", "minimize"}:
        raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
    if "model" not in candidate or "sku" not in candidate:
        raise ValueError("candidate requires 'model' and 'sku'")
    mode = candidate.get("deployment_mode") or "colocated"
    hw = require_hardware(_require_candidate_sku(candidate["sku"]), "screen_candidate_public")
    sku = _require_candidate_sku(hw["sku"])
    input_len = _candidate_int(candidate.get("input_len") or 1024)
    batch = _candidate_int(candidate.get("batch_size") or 1)
    phase: Literal["prefill", "decode"] = "prefill" if mode == "pd_prefill" or (
        mode != "pd_decode" and metric_name.strip().lower() in {"ttft_ms", "prefill_ms", "ttft"}
    ) else "decode"
    opts: dict[str, _CandidateValue] = {
        "prompt_tokens": input_len, "concurrency": batch,
        "output_tokens": _candidate_int(candidate.get("output_len") or 256),
        "topology_preset": hw["topology_preset"], "deployment_mode": mode,
        **{key: value for key, value in candidate.items()
           if key not in {"model", "sku", "candidate_id", "input_len", "output_len", "batch_size",
                          "extra_knobs", "source_digest", "config_key", "target_knobs", "sim_headroom_ratio"}
           and value is not None},
        **_extract_knob_dict(candidate.get("extra_knobs")),
        "admission_mode": admission_mode,
    }
    requested_phase = opts.pop("phase", opts.get("_stack_phase", phase))
    if requested_phase != "prefill" and requested_phase != "decode":
        raise ModelingError(f"screen_candidate_unsupported_phase:{requested_phase!r}:expected prefill or decode")
    phase = "prefill" if requested_phase == "prefill" else "decode"
    opts["_stack_phase"] = phase
    # Candidate and extra-knob keys are forwarded to the composer unchanged.
    model: _CandidateValue = _unwrap_model_input(candidate["model"])
    compose: partial[_CaseDocument] = partial(compose_case)
    case = compose(model, sku, **opts)
    case, primitives, provenance = _calibrate(case, calibration_profile, sku)
    spine = CanonicalOriginSpine(
        parse_case(case),
        primitive_table=primitives,
    )
    parallel = spine.case.runtime.parallel
    request = StepRequest(
        phase=phase, scope="model",
        tokens=_candidate_int(opts["prompt_tokens"]) if phase == "prefill" else 1 + resolve_speculative_proposals(spine.case.runtime, phase=phase),
        context=0 if phase == "prefill" else _candidate_int(opts["prompt_tokens"]),
        sequences=math.ceil(_candidate_int(opts["concurrency"]) / parallel.dp),
        admission_mode=admission_mode,
    )
    if memory := check_resident_weights(spine.case, request.phase):
        return _screen_report(candidate, hw, metric_name, direction, parallel.world_size,
                              memory, EMPTY_SLOT, "sim-builtin-baseline")
    env = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=env)
    receipt = spine.evaluate(spine.compile_physical_plan(invocation.program, invocation), request.scope)
    return _screen_report(candidate, hw, metric_name, direction, parallel.world_size,
                          receipt.memory, Slot.of(receipt.summary), provenance)


def _resident_overage(row: DieResidentReceipt) -> int:
    return row.checkpoint_weight_bytes - row.usable_hbm_bytes


def check_resident_weights(case: Case, phase: Phase) -> MemoryCapacityReceipt | None:
    """Reject a guaranteed OOM before compiling or replaying an infeasible candidate."""
    memory = Memory(case, workspace_tokens=1)
    resident = memory.resident_memory_receipt(
        sequence_tokens=0, batch_per_dp=0, query_tokens=0, phase=phase,
    )
    die = max(resident.dies, key=_resident_overage)
    weights = die.checkpoint_weight_bytes
    budget = die.usable_hbm_bytes
    if weights > budget:
        return MemoryCapacityReceipt(case.machine.dies[die.die_id].memory_bytes, budget, weights, 0, 0, 0,
                                     weights, budget - weights, False, load_peak_hbm_bytes=weights)
    return None


def _calibrate(
    case: _CaseDocument, profile: _CalibrationProfile | None, sku: str,
) -> tuple[_CaseDocument, Slot[PrimitiveTable], str]:
    if profile is None:
        return case, EMPTY_SLOT, "sim-builtin-baseline"
    bundle = load_calibration_bundle(profile, target_sku=sku)
    overlaid, applied, _ = _apply_calibration_overlay_to_case(normalize_json_object(case), bundle)
    primitives = load_bound_primitives(bundle)
    provenance = bundle["provenance"]
    if not isinstance(provenance, str):
        raise ModelingError("screen_candidate_calibration_provenance_invalid")
    return (
        {**overlaid}, Slot.of(primitives) if primitives is not None else EMPTY_SLOT,
        provenance if applied or primitives else "sim-builtin-baseline",
    )


def _screen_report(
    candidate: _Candidate, hw: _SupportedHardware, metric: str, direction: str, dies: int,
    memory: MemoryCapacityReceipt, step_summary: Slot[StepSummaryMetrics], provenance: str,
) -> _ScreenReport:
    summary = step_summary.value if step_summary.present else None
    span = summary.step_span_us / 1000 if summary is not None else None
    per_die = (
        summary.goodput_prefill_tps_per_die if summary.ttft_ms.status == "present"
        else summary.goodput_decode_tps_per_die
    ) if summary is not None else None
    tps = per_die * dies if per_die is not None else None
    ttft = summary.ttft_ms.value if summary is not None and summary.ttft_ms.status == "present" else None
    tpot = summary.tpot_ms.value if summary is not None and summary.tpot_ms.status == "present" else None
    predicted = None
    unsupported_reason = None
    if memory.fits_hbm:
        predicted = _select_direction_metric(
            metric, ttft_ms=ttft,
            tpot_ms=tpot, throughput_tok_s=tps, total_dies=dies,
        )
        if metric.strip().lower() in {"step_ms", "latency_ms", "span_ms"}:
            predicted = span
        if predicted is None:
            unsupported_reason = f"unsupported_metric:{metric}"
        elif not math.isfinite(predicted) or predicted <= 0:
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
        "status": "screened_out" if not memory.fits_hbm else "pending" if unsupported_reason else "pass",
        "infra_error_reason": unsupported_reason,
        "unit": metric_unit(metric),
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


def screen_batch(
    candidates: Sequence[_Candidate], *, metric_name: str = "throughput_tok_s",
    direction: MetricDirection = "maximize", unit: str | None = None,
    calibration_profile: Path | str | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> SimScreenResult:
    """Screen a batch, retaining each candidate's declared source and configuration identity."""
    resolved_unit = unit if unit is not None else metric_unit(metric_name)
    batch = SimScreenResult(metric_name=metric_name, direction=direction, unit=resolved_unit)
    # Pass caller identity fields through to the shared contract's validation.
    screen_entry: partial[SimScreenEntry] = partial(SimScreenEntry)
    rows = []
    for candidate in candidates:
        candidate_id = candidate.get("candidate_id")
        if type(candidate_id) is not str or not candidate_id.strip():
            raise ValueError("Every screening candidate requires a nonempty candidate_id")
        knobs = candidate.get("target_knobs", {})
        if not isinstance(knobs, Mapping):
            raise ValueError("A screening candidate's target_knobs must be an object")
        identity: _ScreenIdentity = {
            "candidate_id": candidate_id, "source_digest": candidate.get("source_digest"),
            "config_key": candidate.get("config_key", candidate_id),
            "target_knobs": tuple(sorted((str(k), str(v)) for k, v in knobs.items())),
            "sim_headroom_ratio": candidate.get("sim_headroom_ratio"),
        }
        try:
            result = screen_candidate_public(
                candidate, metric_name=metric_name, direction=direction, calibration_profile=calibration_profile,
                admission_mode=admission_mode,
            )
        except TimeoutError as exc:
            record_degraded("sim_screen_timeout", str(exc), component=candidate_id)
            rows.append(screen_entry(**identity, status="pending", hbm_feasible=None,
                                       predicted_metric=None, infra_error_reason=f"screen_timeout:{exc}"))
            continue
        except (ModelingError, MindieCoreError, OSError, ValueError) as exc:
            rows.append(screen_entry(**identity, status="pending", hbm_feasible=None,
                                       predicted_metric=None, infra_error_reason=f"screen_failed:{exc}"))
            continue
        rows.append(screen_entry(
            **identity, status=result["status"], hbm_feasible=result["hbm_feasible"],
            predicted_metric=result["predicted_metric"], hbm_used_gib=result["hbm_used_gib"],
            hbm_budget_gib=result["hbm_budget_gib"], reject_reason=result["reject_reason"],
            infra_error_reason=result["infra_error_reason"],
        ))
    return replace(batch, candidates=tuple(rows))


def add_screen_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the simulator screening command."""
    parser.add_argument("--admission-mode", type=SimulationAdmissionMode,
                        choices=(SimulationAdmissionMode.CERTIFIED_SHIPPING, SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE),
                        default=SimulationAdmissionMode.CERTIFIED_SHIPPING)
    parser.add_argument("--input-file", required=True, help="JSON candidate array or '-' for stdin")
    parser.add_argument("--metric-name", default="throughput_tok_s")
    parser.add_argument("--direction", choices=("maximize", "minimize"), default="maximize")
    parser.add_argument("--unit")
    parser.add_argument("--calibration-profile", type=Path)
    parser.add_argument("--json", action="store_true")


def run_screen(args: argparse.Namespace) -> SimScreenResult:
    """Run the registered screening command and return its shared wire contract."""
    input_file: str = args.input_file
    raw: _CaseValue = load_json_input_file(input_file)
    if not _is_candidate_array(raw):
        raise ValueError("Screen input must be an array of candidate objects")
    metric_name: str = args.metric_name
    direction: MetricDirection = args.direction
    unit: str | None = args.unit
    calibration_profile: Path | str | None = args.calibration_profile
    admission_mode: SimulationAdmissionMode = args.admission_mode
    return screen_batch(
        raw, metric_name=metric_name, direction=direction, unit=unit,
        calibration_profile=calibration_profile, admission_mode=admission_mode,
    )


def _is_candidate_array(value: _CaseValue) -> TypeGuard[Sequence[_Candidate]]:
    return isinstance(value, list) and all(isinstance(row, Mapping) for row in value)


def screen_main(argv: Sequence[str] | None = None) -> int:
    parser = AgentArgumentParser(prog="mindie sim screen", description="Screen candidate configurations")
    add_screen_arguments(parser)
    args = parser.parse_args(argv)
    as_json: bool = args.json
    try:
        result = run_screen(args)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json)
    except (OSError, ValueError, MindieCoreError) as exc:
        return emit_error_result(exc, as_json=as_json)
    emit_raw_json(json_payload(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(screen_main())
