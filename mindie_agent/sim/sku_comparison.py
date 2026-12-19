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
  Every SKU executes through ``CanonicalOriginSpine``. Each SKU composes
  its own case (``quant=None`` unless the caller
  overrides it) so a capability-dependent implementation is lowered honestly.
  Work is flattened over ``(sku, scenario)`` into exactly one bounded pool.
[Timeouts & Locks]
  One bounded pool shares a monotonic deadline across baseline and sensitivity
  candidates. A single worker runs inline with cooperative deadline checks.
[Side-Effect Policy]
  Pure in-memory evaluation; emits at most one stderr advisory before a heavy
  degraded run.  Public output carries only the compiler basename.
"""
from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import NotRequired, TypeAlias, TypedDict, TypeVar

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.hardware_derivation import EfficiencyCurve
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
)

from . import runtime_advisor
from .hub.spine import CanonicalOriginSpine
from .prediction.memory_traffic import seal_model_traffic
from .prediction.network.capacity_window import apply_sla_baseline_gains
from .prediction.network.peaks import DEFAULT_OUTPUT_BUDGET
from .prediction.network.sla import (
    DEFAULT_MAX_SEQUENCES,
    DEFAULT_SLA_MS,
    DEFAULT_SLA_SCENARIOS,
    SLA_SENSITIVITY_BASELINE,
    SlaReportValue,
    SlaSizingReport,
)
from .prediction.runtime.exposed_observer import (
    NS_PER_US,
    ObservedInterval,
    attribute_stream0_intervals,
)
from .resolve import resolve_scenario
from .resolve.deployment import resolve_deployment
from .schema.common import ModelingError, SimulationDeadlineExceeded
from .schema.datapath import datapath_for_die
from .schema.model import RequestSpec
from .schema.parallel import GlobalRank
from .schema.runtime_contracts import Case
from .schema.step import NS_PER_SECOND, Phase, Scope, StepRequest
from .spec import HardwareTarget, SimulationSpec
from .spec.override_codec import apply_spec_overrides, parse_bool_token, parse_int_token
from .sweep.mapreduce import (
    SMALL_RAM_HOST_GIB,
    BoundedMapPool,
    probe_host_memory_telemetry,
    resolve_jobs,
)

MIN_SKU_COUNT = 2
MS_PER_SECOND = 1000.0
DEFAULT_SCOPE = "body"
DEFAULT_PHASE = "decode"
MICROSECONDS_PER_MS = 1000
DEFAULT_QUERY_TOKENS = 1
DEFAULT_COMPARE_BUDGET_S = 900.0
DEFAULT_SLOW_COMPARE_BUDGET_S = 180.0
RATIO_PRECISION_DIGITS = 6
PERCENT = 100
FAMILY_KEYS = (
    "attention", "moe_routed", "moe_dispatch_combine", "dense_gemm",
    "collective", "norm_activation",
)
# Public comparison spellings map to the same decoder as SimulationSpec overrides.
_SPEC_FIELDS = {
    **{name: f"parallel.{name}" for name in ("tp", "dp", "ep", "pp", "pcp", "dcp", "sp")},
    **{name: f"workload.{name}" for name in (
        "prompt_tokens", "output_tokens", "concurrency", "ttft_slo_ms", "tpot_slo_ms",
        "max_num_seqs", "max_num_batched_tokens", "role",
    )},
    **{name: f"opt.{name}" for name in (
        "quant", "feature_track", "kv_cache_dtype", "indexer_kv_dtype", "engram_cpu_offload",
    )},
    "layers": "expert.layers", "topology_preset": "hardware.topology_preset",
    "ranks_per_node": "hardware.ranks_per_node", "runtime_stack": "env.stack",
    "graph_capture_mode": "opt.graph_capture", "mtp_proposal_tokens": "speculation.proposal_tokens",
    "mtp_acceptance_length": "speculation.acceptance_length",
}
_BOOLEAN_OPTIMIZATIONS = frozenset({
    "torch_compile", "npugraph_ex", "enable_super_kernel", "flashcomm1", "prefill_mc2", "force_eplb",
    "mlapo", "multistream_shared_expert", "mix_placement", "sfa_dcp_sharded_indexer",
    "engram_cpu_offload", "sparse_kv_offload",
})
_COMPOSE_OPTION_NAMES = frozenset(_SPEC_FIELDS) | {
    "num_devices", "parallel", "optimizations", "exclude_optimizations", "admission_mode",
}
# These constraints describe a resolved layout. They must never patch a sealed case.
_POST_PARALLEL_KEYS = frozenset({"cp_plan", "enable_dsa_cp", "expert_tp", "expert_dp"})
_PARALLEL_ALIAS_KEYS = frozenset({"cp", "etp"})
_ACCEPTED_COMPARE_KEYS = _COMPOSE_OPTION_NAMES | _POST_PARALLEL_KEYS | _PARALLEL_ALIAS_KEYS
_FLAT_PARALLEL_AXIS_KEYS = frozenset({"tp", "dp", "ep", "pp", "pcp", "dcp"})


_ComposeValue: TypeAlias = (
    JsonTree | Path | LinearShardingPlan | EfficiencyCurve | Mapping[str, JsonTree | EfficiencyCurve]
)
_SlaScenario: TypeAlias = Mapping[str, JsonTree]
_SlaRow: TypeAlias = dict[str, SlaReportValue]


def _record(value: JsonTree) -> Mapping[str, JsonTree]:
    return value if isinstance(value, Mapping) else {}


def _axis_value(value: _ComposeValue, name: str) -> int:
    if isinstance(value, (int, str)) and not isinstance(value, bool):
        return parse_int_token(value, name)
    raise ModelingError(f"invalid_parallel_axis:{name}:{value!r}")


def _number(value: JsonTree, name: str) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"sku_comparison_invalid_number:{name}:{value!r}")


def _resolve_sku_label(spec: str | Mapping[str, JsonTree]) -> str:
    if isinstance(spec, str):
        return spec
    return str(spec.get("name") or spec.get("sku") or spec.get("base_hardware") or "custom_sku")


def _unpack_parallel_mapping(
    raw_parallel: Mapping[str, JsonTree],
) -> tuple[dict[str, JsonTree], dict[str, JsonTree]]:
    """Separate editable axes from constraints on the resolved layout."""
    allowed = _FLAT_PARALLEL_AXIS_KEYS | _POST_PARALLEL_KEYS | _PARALLEL_ALIAS_KEYS
    unknown = sorted(str(k) for k in raw_parallel if str(k) not in allowed)
    if unknown:
        raise ModelingError(f"unknown_parallel_axis:{','.join(unknown)}")
    compose_axes: dict[str, JsonTree] = {}
    post_axes: dict[str, JsonTree] = {}
    dcp_val = raw_parallel.get("dcp")
    cp_val = raw_parallel.get("cp")
    if dcp_val is not None and cp_val is not None and _axis_value(dcp_val, "dcp") != _axis_value(cp_val, "cp"):
        raise ModelingError(f"cp_dcp_conflict:{cp_val}!={dcp_val}")
    if dcp_val is not None or cp_val is not None:
        compose_axes["dcp"] = _axis_value(dcp_val if dcp_val is not None else cp_val, "dcp")
    etp_val = raw_parallel.get("etp")
    expert_tp_val = raw_parallel.get("expert_tp")
    if etp_val is not None and expert_tp_val is not None and _axis_value(etp_val, "etp") != _axis_value(expert_tp_val, "expert_tp"):
        raise ModelingError(f"expert_tp_conflict:{etp_val}!={expert_tp_val}")
    if expert_tp_val is not None or etp_val is not None:
        post_axes["expert_tp"] = _axis_value(expert_tp_val if expert_tp_val is not None else etp_val, "expert_tp")
    for key in _FLAT_PARALLEL_AXIS_KEYS:
        if key != "dcp" and raw_parallel.get(key) is not None:
            compose_axes[key] = _axis_value(raw_parallel[key], key)
    for key in _POST_PARALLEL_KEYS:
        if key != "expert_tp" and raw_parallel.get(key) is not None:
            post_axes[key] = raw_parallel[key]
    return compose_axes, post_axes


def _extract_compose_and_parallel(
    options: Mapping[str, _ComposeValue], *, strict: bool = True,
) -> tuple[dict[str, _ComposeValue], dict[str, JsonTree]]:
    """Split comparison arguments into spec overrides and topology constraints."""
    if strict:
        unknown = sorted(key for key in options if key not in _ACCEPTED_COMPARE_KEYS)
        if unknown:
            raise ModelingError(f"sku_comparison_unknown_options:{','.join(unknown)}")
    kwargs: dict[str, _ComposeValue] = {}
    post_parallel: dict[str, JsonTree] = {}
    raw_parallel = options.get("parallel")
    if isinstance(raw_parallel, Mapping):
        p_compose, p_post = _unpack_parallel_mapping(normalize_json_object(raw_parallel))
        flat = {k for k, v in options.items() if v is not None}
        if "cp" in flat:
            flat.add("dcp")
        if "etp" in flat:
            flat.add("expert_tp")
        duplicate = flat & (p_compose.keys() | p_post.keys())
        if duplicate:
            raise ModelingError(f"sku_comparison_duplicate_parallel_axes:{','.join(sorted(duplicate))}")
        kwargs.update(p_compose)
        post_parallel.update(p_post)
    elif raw_parallel is not None:
        raise ModelingError("sku_comparison_requires_explicit_parallel_axes")
    dcp_val = options.get("dcp")
    cp_val = options.get("cp")
    if dcp_val is not None and cp_val is not None and _axis_value(dcp_val, "dcp") != _axis_value(cp_val, "cp"):
        raise ModelingError(f"cp_dcp_conflict:{cp_val}!={dcp_val}")
    resolved_dcp = dcp_val if dcp_val is not None else cp_val
    if resolved_dcp is not None:
        kwargs["dcp"] = _axis_value(resolved_dcp, "dcp")
    etp_val = options.get("etp")
    expert_tp_val = options.get("expert_tp")
    if etp_val is not None and expert_tp_val is not None and _axis_value(etp_val, "etp") != _axis_value(expert_tp_val, "expert_tp"):
        raise ModelingError(f"expert_tp_conflict:{etp_val}!={expert_tp_val}")
    resolved_etp = expert_tp_val if expert_tp_val is not None else etp_val
    if resolved_etp is not None:
        post_parallel["expert_tp"] = _axis_value(resolved_etp, "expert_tp")
    for key in _COMPOSE_OPTION_NAMES:
        if key in {"dcp", "parallel"}:
            continue
        if options.get(key) is not None:
            kwargs[key] = options[key]
    for key in _POST_PARALLEL_KEYS:
        if key == "expert_tp":
            continue
        if options.get(key) is not None:
            post_parallel[key] = normalize_json_object({key: options[key]})[key]
    return kwargs, post_parallel


def _workload_geometry(parsed: Case, *, context: int | None,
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
            def uncached_prompt(req: RequestSpec) -> tuple[int, int]:
                return max(0, req.prompt_tokens - req.prefix_tokens), req.prompt_tokens

            rep = max(requests, key=uncached_prompt)
            rep_prompt = int(rep.prompt_tokens)
            max_cached_prefix = max(0, rep_prompt - DEFAULT_QUERY_TOKENS)
            rep_prefix = min(max_cached_prefix, max(0, rep.prefix_tokens))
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


def _step_geometry(parsed: Case, geometry: Mapping[str, int], *, phase: str) -> tuple[int, int]:
    """Scheduled per-step ``(tokens_per_seq, sequences)`` honoring chunked-prefill budgets."""
    q_tokens = int(geometry["query_tokens_per_sequence"])
    seqs = int(geometry["sequences_per_dp"])
    if str(phase or DEFAULT_PHASE).strip().lower() == "prefill" and parsed.runtime.enable_chunked_prefill:
        budget = max(1, int(parsed.runtime.max_num_batched_tokens))
        max_input = int(parsed.runtime.max_num_input_tokens.value_or(0))
        if max_input > 0:
            budget = min(budget, max_input)
        if q_tokens > budget:
            return budget, 1
        if seqs * q_tokens > budget:
            return q_tokens, max(1, budget // q_tokens)
    return q_tokens, seqs


def _summary_metrics(origin: EvaluatedOriginReceipt) -> dict[str, JsonTree]:
    summary = origin.summary
    families: dict[str, float] = defaultdict(float)
    representatives: dict[tuple[int, str], EvaluatedKernelReceipt] = {}
    lead_replica = min((kernel.occurrence_key[0] for kernel in origin.kernels), default=0)
    for kernel in origin.kernels:
        replica, stage, _, op_id = kernel.occurrence_key
        if replica == lead_replica:
            representatives.setdefault((stage, op_id), kernel)
    kernels = tuple(representatives.values())
    intervals = [
        ObservedInterval(str(index), str(kernel.stream_id), kernel.stream_id, kernel.start_ns, kernel.end_ns, index)
        for index, kernel in enumerate(kernels) if kernel.end_ns > kernel.start_ns
    ]
    exposure = attribute_stream0_intervals(
        intervals, start_ns=0,
        terminal_ns=max(summary.step_span_ns, max((interval.end_ns for interval in intervals), default=0)),
    ).exposed_ns_by_op
    for index, kernel in enumerate(kernels):
        exposed_ns = exposure.get(str(index))
        exposed_us = (exposed_ns / NS_PER_US if exposed_ns is not None
                      else kernel.exposed_us or kernel.exposed_ns / NS_PER_US or kernel.duration_us)
        families[kernel.family] += exposed_us / MICROSECONDS_PER_MS
    bounds = {
        "aic": summary.exposed_cube_us, "aiv": summary.exposed_vector_us, "hbm": summary.exposed_hbm_us,
        "link": summary.exposed_comm_us, "launch": summary.exposed_host_bubble_us, "aicpu": summary.exposed_aicpu_us,
    }
    bottleneck = max(bounds, key=bounds.__getitem__)
    return {
        "step_ms": summary.step_span_us / MICROSECONDS_PER_MS,
        "operator_sum_ms": sum(kernel.duration_us for kernel in kernels) / MICROSECONDS_PER_MS,
        "bottleneck": bottleneck if bounds[bottleneck] > 0 else None,
        "mbu": summary.mbu,
        "cube_mfu": summary.mfu,
        "vec_mfu": summary.vec_mfu,
        "link_util": summary.link_util,
        "roofline_efficiency": max(summary.mfu, summary.vec_mfu, summary.mbu, summary.link_util),
        "family_breakdown": dict(families),
    }


def _model_mbu_pct(
    case: Case,
    logical_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    origin: EvaluatedOriginReceipt,
) -> float | None:
    nodes_by_site = {(replica, node.op_id): node for replica, nodes in logical_nodes for node in nodes}
    traffic = seal_model_traffic(
        (rank, nodes_by_site[replica, op_id], 1)
        for replica, _, rank, op_id in (kernel.occurrence_key for kernel in origin.kernels)
        if (replica, op_id) in nodes_by_site
    )
    placement = case.machine.validate_placement(case.runtime.parallel)
    peak = sum(datapath_for_die(placement.die_for_rank(GlobalRank(rank))).require_hbm_read_bytes_per_s()
               for rank in traffic.ranks)
    span = origin.summary.step_span_ns
    return traffic.total_bytes * NS_PER_SECOND * PERCENT / (peak * span) if peak and span else None


def _runtime_profile(case: Case) -> dict[str, JsonTree]:
    """Report resolved formats from the same typed case evaluated by the Engine."""
    quant = case.model.quant
    contract = case.runtime.spine_contract
    return {
        "quantization": quant.value.name if quant.present else case.model.quantization,
        "weight_format": quant.value.weight_format if quant.present else None,
        "expert_weight_format": quant.value.expert_weight_format if quant.present else None,
        "kv_dtype": quant.value.kv_dtype if quant.present else None,
        "hardware_sku": case.machine.sku,
        "graph_capture_mode": case.runtime.graph_capture_mode,
        "quantization_basis": contract.value.quant_provenance if contract.present else None,
    }


@dataclass(frozen=True, slots=True)
class _SkuWork:
    sku: str
    sku_index: int
    case: Case
    geometry: Mapping[str, int]
    phase: Phase
    scope: Scope
    sla_ms: float | None
    max_batch: int
    output_budget: int
    scenario: _SlaScenario | None
    sensitivity: str
    admission_mode: SimulationAdmissionMode
    base_b_hint: int = 1


class _SkuRow(TypedDict):
    sku: str
    sku_index: NotRequired[int]
    num_devices: int
    parallel: Mapping[str, PlainJsonValue]
    geometry: Mapping[str, int]
    metrics: Mapping[str, JsonTree]
    origin_sha256: str
    fits_hbm: bool
    runtime_profile: Mapping[str, JsonTree]
    accel_status: dict[str, int]
    engine_backend: str
    elapsed_ms: float
    sla_scenario: NotRequired[_SlaRow]
    base_b_hint: NotRequired[int]
    async_scheduling_memory: NotRequired[SlaReportValue]
    solver: NotRequired[Mapping[str, SlaReportValue]]
    sla_header: NotRequired[Mapping[str, SlaReportValue]]
    sla_scenarios: NotRequired[list[_SlaRow]]
    tps_feasible: NotRequired[float]
    tps_per_die: NotRequired[float]


@dataclass(frozen=True, slots=True)
class _ScenarioResult:
    sku_index: int
    sla_scenario: _SlaRow


def _evaluate_sku(payload: _SkuWork) -> _SkuRow:
    """Evaluate one SKU's efficiency point and, when requested, its baseline SLA."""
    started = time.perf_counter()
    parsed = payload.case
    num_dies = max(1, len(parsed.machine.dies))
    geometry = payload.geometry
    step_tokens, step_seqs = _step_geometry(parsed, geometry, phase=payload.phase)
    request = StepRequest(
        phase=payload.phase, tokens=step_tokens, context=geometry["context"],
        sequences=step_seqs, scope=payload.scope, admission_mode=payload.admission_mode,
    )
    spine = CanonicalOriginSpine(parsed)
    invocation = spine.resolve_invocation(request)
    compiled = spine.compile_invocation(invocation.program, invocation)
    status: JsonObject = {}
    origin = spine.evaluate(compiled.physical_plan, request.scope, accel_observer=Slot.of(status.update))
    counts = runtime_advisor.ReplayStepCounts.from_status(status)
    accel_status = {"native_steps": counts.native_steps, "python_steps": counts.python_steps}
    row: _SkuRow = {
        "sku": payload.sku,
        "sku_index": payload.sku_index,
        "num_devices": num_dies,
        "parallel": plain_json_object(parsed.runtime.parallel.to_dict()),
        "geometry": dict(geometry),
        "metrics": {**_summary_metrics(origin), "model_mbu_pct": _model_mbu_pct(compiled.case, compiled.logical_nodes, origin)},
        "origin_sha256": origin.receipt_sha256,
        "fits_hbm": origin.memory.fits_hbm,
        "runtime_profile": _runtime_profile(parsed),
        "accel_status": accel_status,
        "engine_backend": counts.backend,
        "elapsed_ms": 0.0,
    }
    if payload.sla_ms is not None:
        sla = _size_sla(parsed, payload, payload.sla_ms)
        baseline = sla["scenarios"][0]
        row.update({
            "sla_scenario": baseline,
            "base_b_hint": _axis_value(baseline.get("base_b_hint") or 1, "base_b_hint"),
            "async_scheduling_memory": sla["async_scheduling_memory"],
            "solver": sla["solver"],
            "sla_header": {
                "schema": sla["schema"], "sla_ms": sla["sla_ms"], "context": sla["context"],
                "phase": sla["phase"], "scope": sla["scope"], "tokens_per_seq": sla["tokens_per_seq"],
                "emitted_tokens_per_seq": sla["emitted_tokens_per_seq"], "dp": sla["dp"],
                "max_sequences_per_dp": sla["max_sequences_per_dp"],
                "num_devices": num_dies, "output_budget": payload.output_budget,
            },
        })
    row["elapsed_ms"] = round((time.perf_counter() - started) * MS_PER_SECOND, 2)
    return row


def _size_sla(parsed: Case, payload: _SkuWork, sla_ms: float) -> SlaSizingReport:
    geometry = payload.geometry
    if payload.scenario is None:
        raise ModelingError("sku_comparison_missing_sla_scenario")
    return CanonicalOriginSpine.solve_sla_sizing(
        parsed, sla_ms=sla_ms, context=geometry["context"],
        tokens_per_seq=geometry["query_tokens_per_sequence"],
        max_sequences_per_dp=payload.max_batch, phase=payload.phase,
        output_budget=payload.output_budget, scope=payload.scope, scenarios=[payload.scenario],
        sensitivity=payload.sensitivity, jobs=1, base_b_hint=payload.base_b_hint, admission_mode=payload.admission_mode,
    )


def _evaluate_scenario(payload: _SkuWork) -> _ScenarioResult:
    """One ``(sku, scenario)`` counterfactual in its own worker."""
    if payload.sla_ms is None:
        raise ModelingError("sku_comparison_missing_sla")
    sla = _size_sla(payload.case, payload, payload.sla_ms)
    return _ScenarioResult(payload.sku_index, sla["scenarios"][0])


_WorkResult = TypeVar("_WorkResult", _SkuRow, _ScenarioResult)


def _run_task(task: tuple[Callable[[_SkuWork], _WorkResult], _SkuWork, Deadline]) -> _WorkResult | None:
    evaluator, payload, deadline = task
    active = ACTIVE_DEADLINE_MONO
    token = active.set(Slot.of(deadline.deadline_monotonic))
    try:
        result = evaluator(payload)
        return None if deadline.is_expired() else result
    except SimulationDeadlineExceeded:
        if not deadline.is_expired():
            raise
        return None
    finally:
        active.reset(token)


def _comparison_scenarios(sla_ms: float | None, sensitivity: str) -> tuple[Mapping[str, JsonTree], ...]:
    if sla_ms is None or float(sla_ms) <= 0.0:
        return ()
    if str(sensitivity).strip().lower() == SLA_SENSITIVITY_BASELINE:
        return (DEFAULT_SLA_SCENARIOS[0],)
    return tuple(DEFAULT_SLA_SCENARIOS)


def comparison_candidate_count(sku_count: int, sla_ms: float | None, sensitivity: str) -> int:
    return sku_count * max(1, len(_comparison_scenarios(sla_ms, sensitivity)))


def _resolved_sku_case(
    model: str, hardware_target: str | Mapping[str, JsonTree],
    sku_kwargs: Mapping[str, _ComposeValue], constraints: Mapping[str, JsonTree],
) -> Case:
    """Resolve once, before dispatch. Never mutate a sealed rank layout in a worker."""
    if isinstance(hardware_target, str):
        sku = hardware_target
    else:
        extra = sorted(key for key in hardware_target if key not in {"sku", "name", "hardware_derivation"})
        if extra:
            raise ModelingError(f"sku_comparison_unsupported_hardware_fields:{','.join(extra)}")
        sku = str(hardware_target["sku"])
    mode = SimulationAdmissionMode(str(sku_kwargs["admission_mode"]))
    certified = mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
    world = 1
    for axis in ("tp", "dp", "pp", "pcp"):
        if axis in sku_kwargs:
            world *= _axis_value(sku_kwargs[axis], axis)
    devices = _axis_value(sku_kwargs["num_devices"], "num_devices") if "num_devices" in sku_kwargs else world
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=devices),
        admission_tier="certified_shipping" if certified else "structural_probe",
    )
    overrides = {_SPEC_FIELDS[key]: value for key, value in sku_kwargs.items() if key in _SPEC_FIELDS}
    if not isinstance(hardware_target, str) and "hardware_derivation" in hardware_target:
        overrides["expert.hardware_derivation"] = hardware_target["hardware_derivation"]
    fields = normalize_json_object(overrides)
    for option, enabled in (("optimizations", True), ("exclude_optimizations", False)):
        if option not in sku_kwargs:
            continue
        flags = sku_kwargs[option]
        if not isinstance(flags, (list, tuple)):
            raise ModelingError(f"sku_comparison_expected_optimization_names:{option}")
        for flag in flags:
            if not isinstance(flag, str) or flag not in _BOOLEAN_OPTIMIZATIONS:
                raise ModelingError(f"sku_comparison_expected_boolean_optimization:{flag}")
            path = f"opt.{flag}"
            if path in fields and parse_bool_token(fields[path], path) != enabled:
                raise ModelingError(f"sku_comparison_conflicting_optimization:{flag}")
            fields[path] = enabled
    spec = apply_spec_overrides(spec, fields, [])
    case = resolve_deployment(resolve_scenario(spec, enforce_production_admission=certified)).as_case()
    if constraints:
        parallel = case.runtime.parallel
        effective = {
            "cp_plan": parallel.cp_plan, "enable_dsa_cp": parallel.enable_dsa_cp, "expert_tp": parallel.etp,
            "expert_dp": parallel.expert_dp.value_or(parallel.ep_domain // (parallel.ep * parallel.etp)),
        }
        for name, requested in constraints.items():
            if requested != effective[name]:
                raise ModelingError(f"sku_parallel_constraint_mismatch:{name}:{requested}!={effective[name]}")
    return case


def _resolve_sku_case(
    model: str,
    spec: str | Mapping[str, JsonTree],
    base_kwargs: Mapping[str, _ComposeValue],
    base_post_parallel: Mapping[str, JsonTree],
) -> tuple[str, Case]:
    """Compose and validate one SKU entry, honoring per-SKU compose/parallel overrides."""
    label = _resolve_sku_label(spec)
    sku_kwargs = dict(base_kwargs)
    sku_post = dict(base_post_parallel)
    hardware_target: str | Mapping[str, JsonTree]
    if isinstance(spec, str):
        hardware_target = spec
    else:
        per_sku_raw = {k: v for k, v in spec.items() if k in _ACCEPTED_COMPARE_KEYS}
        hw_only = {k: v for k, v in spec.items() if k not in _ACCEPTED_COMPARE_KEYS}
        per_compose, per_post = _extract_compose_and_parallel(per_sku_raw, strict=False)
        sku_kwargs.update(per_compose)
        sku_post.update(per_post)
        base_hw = hw_only.pop("base_hardware", None)
        if base_hw and hw_only.get("sku") and base_hw != hw_only["sku"]:
            raise ModelingError(f"sku_comparison_conflicting_hardware:{base_hw}!={hw_only['sku']}")
        sku = hw_only.get("sku") or base_hw
        if not isinstance(sku, str) or not sku:
            raise ModelingError(f"sku_comparison_hardware_spec_missing:{label}")
        hardware_target = {**hw_only, "sku": sku}
    return label, _resolved_sku_case(model, hardware_target, sku_kwargs, sku_post)


def compare_skus(
    model: str,
    skus: Sequence[str | Mapping[str, JsonTree]],
    *,
    sla_ms: float | None = DEFAULT_SLA_MS,
    max_batch: int = DEFAULT_MAX_SEQUENCES,
    output_budget: int = DEFAULT_OUTPUT_BUDGET,
    sensitivity: str = SLA_SENSITIVITY_BASELINE,
    scenarios: Sequence[Mapping[str, JsonTree]] | None = None,
    scope: str = DEFAULT_SCOPE,
    phase: str = DEFAULT_PHASE,
    context: int | None = None,
    query_tokens_per_sequence: int | None = None,
    quant: str | Mapping[str, JsonTree] | None = None,
    jobs: int | str = "auto",
    emit_advisory: bool = True,
    budget_s: float | None = None,
    deadline: Deadline | None = None,
    c11_active: bool | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    **compose_options: _ComposeValue,
) -> dict[str, PlainJsonValue]:
    """Compare ``>= 2`` SKUs under identical model and deployment geometry."""
    match phase:
        case "prefill" | "decode" | "denoise_step" | "text_encode" | "vae_decode" | "vision_encode" as step_phase:
            pass
        case _:
            raise ModelingError(f"efficiency_invalid_phase_or_scope:{phase}:{scope}")
    match scope:
        case "body" | "model" as step_scope:
            pass
        case _:
            raise ModelingError(f"efficiency_invalid_phase_or_scope:{phase}:{scope}")
    if len(skus) < MIN_SKU_COUNT:
        raise ValueError("compare_skus requires at least two SKUs")
    if scenarios is not None and not scenarios:
        raise ValueError("sla_scenarios_must_be_nonempty")
    if type(output_budget) is not int or output_budget < 0:
        raise ValueError(f"output_budget_must_be_nonnegative_int:{output_budget}")
    scenarios = _comparison_scenarios(sla_ms, sensitivity) if scenarios is None else tuple(scenarios)
    if scenarios and sla_ms is None:
        raise ValueError("compare_skus_scenarios_require_sla_ms")
    wall_start = time.monotonic()
    if budget_s is not None and (not isfinite(budget_s) or budget_s <= 0.0):
        raise ValueError("compare-skus budget must be positive and finite")
    if c11_active is None:
        c11_active = runtime_advisor.probe_preflight_c11()
    work_units = len(skus) * max(1, len(scenarios))
    workers = resolve_jobs(jobs, task_count=work_units, c11_active=c11_active)
    if deadline is None and budget_s is None:
        host = probe_host_memory_telemetry()
        constrained = workers == 1 and (
            host.total_gib <= SMALL_RAM_HOST_GIB or host.pressure_level != "ok"
        )
        budget_s = DEFAULT_COMPARE_BUDGET_S if c11_active and not constrained else DEFAULT_SLOW_COMPARE_BUDGET_S
    if budget_s is not None:
        configured_deadline = Deadline(deadline_monotonic=wall_start + budget_s)
        deadline = configured_deadline if deadline is None else deadline.tighter(configured_deadline)
    assert deadline is not None
    budget_s = deadline.remaining_s(now=wall_start)
    base_kwargs, base_post_parallel = _extract_compose_and_parallel(
        compose_options, strict=True,
    )
    base_kwargs["admission_mode"] = admission_mode
    if quant is not None:
        base_kwargs["quant"] = quant
    resolved: list[tuple[str, Case, dict[str, int]]] = []
    for spec in skus:
        if deadline.is_expired():
            break
        label, composed = _resolve_sku_case(
            model, spec, base_kwargs, base_post_parallel,
        )
        sku_geometry = _workload_geometry(
            composed, context=context,
            query_tokens=query_tokens_per_sequence,
            phase=phase,
        )
        sku_geometry["output_budget"] = output_budget
        resolved.append((label, composed, sku_geometry))
    geometry = resolved[0][2] if resolved else None
    if emit_advisory and not deadline.is_expired():
        runtime_advisor.emit_heavy_run_notice(
            "compare-skus", workers=workers, work_units=work_units)
    tasks = [
        (_evaluate_sku, _SkuWork(
            label, idx, case, sku_geom, step_phase, step_scope, sla_ms if scenarios else None,
            max_batch, output_budget, scenarios[0] if scenarios else None, sensitivity, admission_mode,
        ), deadline)
        for idx, (label, case, sku_geom) in enumerate(resolved)
    ]
    completed = 0

    def record_result(_index: int, row: _SkuRow | _ScenarioResult | None) -> None:
        nonlocal completed
        completed += int(row is not None)

    def report_progress(_completed: int, _total: int, active_workers: int) -> None:
        if progress_cb is not None:
            progress_cb(completed, work_units, active_workers)

    reports_by_index: dict[int, _SkuRow] = {}
    extra: tuple[_ScenarioResult | None, ...] = ()
    if tasks:
        with BoundedMapPool(
            granted_workers=workers, max_tasks=work_units, deadline=deadline, progress_cb=report_progress,
        ) as pool:
            workers = pool.effective_workers
            baseline = pool.map_ordered(
                _run_task, tasks, deadline=deadline, allow_partial_on_deadline=True, on_item_complete=record_result,
            )
            reports_by_index = {row.pop("sku_index"): row for row in baseline.items if row is not None}
            follow_tasks = [
                (_evaluate_scenario, _SkuWork(
                    label, idx, case, sku_geom, step_phase, step_scope, sla_ms,
                    max_batch, output_budget, scenario, sensitivity, admission_mode, reports_by_index[idx]["base_b_hint"],
                ), deadline)
                for idx, (label, case, sku_geom) in enumerate(resolved)
                if idx in reports_by_index
                for scenario in scenarios[1:]
            ]
            if follow_tasks and not deadline.is_expired():
                follow = pool.map_ordered(
                    _run_task, follow_tasks, deadline=deadline, allow_partial_on_deadline=True,
                    on_item_complete=record_result,
                )
                extra = follow.items
    report_progress(completed, work_units, 0)
    for counterfactual in extra:
        if counterfactual is None:
            continue
        target = reports_by_index[counterfactual.sku_index]
        target.setdefault("sla_scenarios", []).append(counterfactual.sla_scenario)
    reports = list(reports_by_index.values())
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
            item_tps = _number(item.get("tps_feasible") or 0.0, "invalid_tps_feasible")
            item["tps_per_die"] = item_tps / float(num_dies)
        base_tps = _number(ordered[0].get("tps_feasible") or 0.0, "invalid_tps_feasible")
        row["tps_feasible"] = base_tps
        row["tps_per_die"] = base_tps / float(num_dies)
    reference = reports_by_index.get(0)
    comparisons = [_compare_pair(reference, candidate) for candidate in reports[1:]] if reference else []
    elapsed_s = time.monotonic() - wall_start
    wall_ms = round(elapsed_s * MS_PER_SECOND, 2)
    telemetry = runtime_advisor.aggregate_execution_telemetry(
        {**row["accel_status"], "accel_backend": row["engine_backend"]} for row in reports
    )
    coverage = {
        "execution_backend": telemetry["execution_backend"], "engines_reported": len(reports),
        "native_steps": telemetry["native_steps"], "python_steps": telemetry["python_steps"],
    }
    env, advisory = runtime_advisor.build_runtime_environment(
        workers_used=workers, estimated_work_units=work_units, telemetry=telemetry,
    )
    environment = {**env, "wall_ms": wall_ms}
    evaluated = {item["scenario_id"] for row in reports for item in row["sla_scenarios"]}
    result = {
        "schema": "mindie-sim.sku-comparison/1",
        "model": model,
        "scope": scope,
        "phase": phase,
        "quant": quant,
        "geometry": geometry,
        "sla_ms": sla_ms,
        "output_budget": output_budget,
        "sensitivity": sensitivity,
        "scenarios_evaluated": [scenario["id"] for scenario in scenarios if scenario["id"] in evaluated],
        "skus": reports,
        "comparisons": comparisons,
        "execution_coverage": coverage,
        "runtime_environment": environment,
        "agent_advisory": advisory,
    }
    if completed < work_units:
        feasible = (row for row in reports if row["fits_hbm"] and (not scenarios or row["tps_feasible"] > 0.0))
        def ranking(row: _SkuRow) -> tuple[float, float]:
            return -row.get("tps_feasible", 0.0), _number(row["metrics"]["step_ms"], "step_ms")

        best = min(feasible, key=ranking, default=None)
        result.update(
            status="partial_budget_exceeded", budget_exceeded=True,
            completed_candidates=completed, total_candidates=work_units, budget_s=budget_s,
            elapsed_s=elapsed_s, c11_active=telemetry["native_steps"] > 0,
            remediation="Increase --budget-s, compare fewer SKUs/scenarios, or use --target auto.",
        )
        result["best_feasible_so_far"] = plain_json_object(normalize_json_object(best)) if best is not None else None
    return plain_json_object(normalize_json_object(result))


def _family_totals(row: _SkuRow) -> dict[str, float]:
    return {
        family: _number(duration, "invalid_family_exposure")
        for family, duration in _record(row["metrics"].get("family_breakdown")).items()
    }


def _compare_pair(reference: _SkuRow, candidate: _SkuRow) -> dict[str, JsonTree]:
    ref_step = max(_number(reference["metrics"]["step_ms"], "invalid_step_ms"), 1e-12)
    cand_step = max(_number(candidate["metrics"]["step_ms"], "invalid_step_ms"), 1e-12)
    ref_rows = reference.get("sla_scenarios") or []
    cand_rows = candidate.get("sla_scenarios") or []
    ref_base = ref_rows[0] if ref_rows else {}
    cand_base = cand_rows[0] if cand_rows else {}
    ref_tps = _number(ref_base.get("tps_feasible") or 0.0, "invalid_tps_feasible")
    cand_tps = _number(cand_base.get("tps_feasible") or 0.0, "invalid_tps_feasible")
    ref_families = _family_totals(reference)
    cand_families = _family_totals(candidate)
    family_delta = {
        key: round(cand_families.get(key, 0.0) - ref_families.get(key, 0.0), RATIO_PRECISION_DIGITS)
        for key in sorted(set(ref_families) | set(cand_families))
    }
    dies_ref = max(1, reference["num_devices"])
    dies_cand = max(1, candidate["num_devices"])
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
        "b_feasible_delta": (_axis_value(cand_base.get("b_feasible") or 0, "invalid_b_feasible")
                            - _axis_value(ref_base.get("b_feasible") or 0, "invalid_b_feasible")),
        "b_vram_max_delta": (_axis_value(cand_base.get("b_vram_max") or 0, "invalid_b_vram_max")
                            - _axis_value(ref_base.get("b_vram_max") or 0, "invalid_b_vram_max")),
        "family_exposed_ms_delta": family_delta,
    }
