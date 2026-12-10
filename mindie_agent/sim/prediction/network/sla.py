# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SLA sizing under hardware counterfactuals.

[Role] Evaluate graph latency and capacity to size concurrency and throughput
  across hardware rate and capacity scenarios.
[Invariants] Every feasible candidate passes latency and lifecycle capacity
  checks on the same evaluated geometry.
[Timeouts & Locks] Finite concurrency probes honor the active evaluation
  deadline. The solver acquires no additional locks.
[Side-Effect Policy] Cases are read-only and the solver owns its probe caches.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, TypeGuard

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt
from mindie_agent.sim.ir.sla_ramp import (
    SlaCertificationReceipt,
    SlaIntervalBounds,
    SlaRampObservation,
    SlaVerdict,
    certify_monotone_sla_ramp,
    certify_non_monotone_sla_ramp,
    sla_ramp_probe_budget,
)
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    LookupResult,
    Metric,
    Slot,
    scalar_present,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError, SimulationDeadlineExceeded
from mindie_agent.sim.schema.hardware import Device, Link
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec
from mindie_agent.sim.schema.json_wire import JsonTree, project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import GlobalRank, ParallelSpec, RankTable
from mindie_agent.sim.schema.workload import RequestView

from ..capacity import Memory
from ..evaluation import (
    ACTIVE_DEADLINE_MONO,
    ACTIVE_PRIMITIVE_TABLE,
    ExecutionBindings,
    check_active_deadline,
    select_execution_programs,
)
from ..graph_analysis import analysis_view
from ..structure import parse_case
from .capacity_window import (
    CapacityTotals,
    _prefill_step_token_budget,
    _vram_max_sequences_per_dp,
    _workspace_tokens_for_window,
    apply_sla_baseline_gains,
    capacity_window,
)
from .peaks import (
    _SCALE_KEYS,
    DEFAULT_OUTPUT_BUDGET,
    _check_pos_float,
    _integer,
    _number,
    _record,
    _resolve_speculative_tokens,
    _validate_geometry,
    decode_sla_work_floor,
    scale_case_hardware,
)

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.sla_ramp import SlaMetric
    from mindie_agent.sim.prediction.evaluation import EvaluationContext, ExecutionProgramSelection
    from mindie_agent.sim.schema.step import StepRequest

    from ..collectives.topology import Topology


class SlaSizingOptions(TypedDict, total=False):
    sla_ms: float
    context: int
    tokens_per_seq: int | None
    emitted_tokens_per_seq: float | None
    max_sequences_per_dp: int
    phase: str
    scope: str
    output_budget: int
    scenarios: Sequence[Mapping[str, JsonTree]] | None
    b1_analysis: Mapping[str, JsonTree] | None
    evaluation_context: EvaluationContext | None
    deadline_monotonic: float | None
    sensitivity: str
    jobs: int | str
    fast_span_probes: bool
    base_b_hint: int
    admission_mode: SimulationAdmissionMode


SlaReportValue: TypeAlias = JsonTree
_SlaPhase: TypeAlias = Literal["decode", "prefill", "denoise_step"]
_SlaScope: TypeAlias = Literal["body", "model"]
_SlaScales: TypeAlias = tuple[float, ...]
_SearchCaps: TypeAlias = tuple[int | None, int | None, int | None]
_CapacityWindows: TypeAlias = Callable[[int], tuple[CapacityTotals, CapacityTotals]]
_CohortHop: TypeAlias = tuple[Hashable, ...]
_BandFloorInfo: TypeAlias = "tuple[dict[str, float], ExecutionProgramSelection | None, Topology | None]"
_HardwareFloorCaps: TypeAlias = tuple[
    float, float, dict[str, float], float, float, float, float, dict[str, float],
    tuple[Link, ...], _BandFloorInfo,
]


@dataclass(frozen=True, slots=True)
class _StepSample:
    step_ms: float
    step_basis: str
    fits_hbm: bool
    unresolved_tail: bool
    operator_sum_ms: float
    network_mbu: float | None
    network_cube_mfu: float | None
    network_vec_mfu: float | None
    network_link_util: float | None
    network_roofline_efficiency: float | None
    bottleneck_shares: dict[str, float]
    memory: Slot[MemoryCapacityReceipt] = EMPTY_SLOT
    step_is_lower_bound: bool = False


class SlaSizingReport(TypedDict):
    schema: str
    sla_ms: float
    context: int
    phase: str
    scope: str
    timing_boundary: str
    included_components: SlaReportValue
    tokens_per_seq: int
    emitted_tokens_per_seq: float
    prefill_tokens_per_seq: int | None
    decode_emitted_tokens_per_seq: float | None
    dp: int
    max_sequences_per_dp: int
    sla_metric: str
    solver: dict[str, SlaReportValue]
    async_scheduling_memory: SlaReportValue
    scenarios: list[dict[str, SlaReportValue]]


DEFAULT_SLA_MS = 30.0
DEFAULT_SLA_CONTEXT = 126000
DEFAULT_MAX_SEQUENCES = 256
#: Counterfactual-set selectors for :func:`solve_sla_sizing`.
SLA_SENSITIVITY_BASELINE = "baseline"
SLA_SENSITIVITY_FULL = "full"
_MIN_ROW_LEADING_DIMS = 2
_US_PER_MS = 1000.0
_MS_PER_SECOND = 1000.0
_DUPLEX_HALF_DIVISOR = 2.0
_MIN_COLL_GROUP_SIZE = 2
_MIN_COLL_PAIR_GROUP = (0, 1)
_BAND_FLOOR_COLLECTIVES = ("allgather", "reduce_scatter", "allreduce")
_BAND_RING_ALGOS = frozenset({"ring", "pairwise"})
_SLA_METRICS: dict[str, SlaMetric] = {
    "decode": "tpot_ms", "prefill": "ttft_ms", "denoise_step": "step_latency_ms",
}

DEFAULT_SLA_SCENARIOS: tuple[dict[str, str | float], ...] = (
    {"id": "baseline", "label": "1x HBM, 1x Compute", "hbm_bw_scale": 1.0, "cube_flops_scale": 1.0, "vector_ops_scale": 1.0, "link_bw_scale": 1.0},
    {"id": "2x_hbm", "label": "2x HBM, 1x Compute", "hbm_bw_scale": 2.0, "cube_flops_scale": 1.0, "vector_ops_scale": 1.0, "link_bw_scale": 1.0},
    {"id": "2x_compute", "label": "1x HBM, 2x Cube + 2x Vector", "hbm_bw_scale": 1.0, "cube_flops_scale": 2.0, "vector_ops_scale": 2.0, "link_bw_scale": 1.0},
    {"id": "2x_cube_only", "label": "1x HBM, 2x Cube, 1x Vector", "hbm_bw_scale": 1.0, "cube_flops_scale": 2.0, "vector_ops_scale": 1.0, "link_bw_scale": 1.0},
    {"id": "2x_hbm_2x_compute", "label": "2x HBM, 2x Cube + 2x Vector", "hbm_bw_scale": 2.0, "cube_flops_scale": 2.0, "vector_ops_scale": 2.0, "link_bw_scale": 1.0},
)


def _is_sla_phase(phase: str) -> TypeGuard[_SlaPhase]:
    return phase in _SLA_METRICS


def _is_sla_scope(scope: str) -> TypeGuard[_SlaScope]:
    return scope in ("body", "model")


def solve_sla_sizing(
    case: CaseSpec | Mapping[str, JsonTree], *, sla_ms: float = DEFAULT_SLA_MS,
    context: int = DEFAULT_SLA_CONTEXT, tokens_per_seq: int | None = None,
    emitted_tokens_per_seq: float | None = None,
    max_sequences_per_dp: int = DEFAULT_MAX_SEQUENCES, phase: str = "decode",
    scope: str = "model", output_budget: int = DEFAULT_OUTPUT_BUDGET,
    scenarios: Sequence[Mapping[str, JsonTree]] | None = None, b1_analysis: Mapping[str, JsonTree] | None = None,
    evaluation_context: EvaluationContext | None = None,
    deadline_monotonic: float | None = None,
    sensitivity: str = SLA_SENSITIVITY_FULL,
    jobs: int | str = 1,
    fast_span_probes: bool = True,
    base_b_hint: int = 1,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    arrival_rps: float | None = None,
    evaluate_step: Callable[[CaseSpec, StepRequest], EvaluatedOriginReceipt] | None = None,
) -> SlaSizingReport:
    """Solve SLA and capacity across hardware scenarios.

    For decode, context is the input length before generated tokens. Throughput
    uses the midpoint context and the SLA uses the end-of-output context.
    """
    from ..network.unmodeled_gate import assert_timing_supported
    check_active_deadline()
    _check_pos_float("sla_ms", sla_ms)
    if isinstance(max_sequences_per_dp, bool) or not isinstance(max_sequences_per_dp, int) or max_sequences_per_dp < 1:
        raise ValueError(f"max_sequences_per_dp_must_be_positive_int:{max_sequences_per_dp}")
    if isinstance(output_budget, bool) or not isinstance(output_budget, int) or output_budget < 0:
        raise ValueError(f"output_budget_must_be_nonnegative_int:{output_budget}")
    if arrival_rps is not None:
        _check_pos_float("arrival_rps", arrival_rps)
        if phase != "decode":
            raise ValueError("sla_finite_arrival_requires_decode")

    # ``sensitivity`` only selects the counterfactual *set*; an explicit
    # ``scenarios`` list stays authoritative.  One scenario per call keeps the
    # caller's flat worker pool the only pool (no nested pools).
    if scenarios is not None:
        scenario_source = list(scenarios)
    elif str(sensitivity).strip().lower() == SLA_SENSITIVITY_BASELINE:
        scenario_source = [DEFAULT_SLA_SCENARIOS[0]]
    else:
        scenario_source = list(DEFAULT_SLA_SCENARIOS)
    if not scenario_source:
        raise ModelingError("sla_requires_nonempty_scenarios")
    scenario_list = [dict(scenario) for scenario in scenario_source]
    for scenario in scenario_list:
        if "target_mbu" in scenario:
            raise ValueError("target_efficiency_scaling_retired:use_optimize_ladder")
        for key in _SCALE_KEYS:
            _check_pos_float(f"scenario_scale_{key}", scenario.get(key, 1.0))

    parsed = parse_case(case)
    assert_timing_supported(parsed, entry="solve_sla_sizing")
    q_tokens, emit_tokens = _resolve_speculative_tokens(
        parsed, output_budget=output_budget, tokens_per_seq=tokens_per_seq,
        emitted_tokens_per_seq=(None if phase == "prefill" else emitted_tokens_per_seq),
        phase=phase, require_acceptance=True)
    # A prefill step processes its query; the following decode step commits its
    # own accepted tokens.  Keep both quantities: the lifecycle capacity must
    # use the decode commit, never the prompt-processing volume.
    if phase == "prefill":
        decode_q_tokens, decode_emit_tokens = _resolve_speculative_tokens(
            parsed, output_budget=output_budget, tokens_per_seq=None,
            emitted_tokens_per_seq=emitted_tokens_per_seq, phase="decode", require_acceptance=True)
    else:
        decode_q_tokens, decode_emit_tokens = q_tokens, emit_tokens
    _validate_geometry(phase, q_tokens, context, 1, scope, allow_denoise=True)
    assert _is_sla_phase(phase) and _is_sla_scope(scope)
    if emit_tokens is None or decode_emit_tokens is None:
        raise ModelingError("sla_requires_speculative_acceptance")
    batch_budget = (
        _prefill_step_token_budget(parsed)
        if phase == "prefill"
        else max(1, int(parsed.runtime.max_num_batched_tokens))
    )
    chunkable = phase == "prefill" and bool(parsed.runtime.enable_chunked_prefill)
    unchunkable = (not chunkable and q_tokens > batch_budget)
    rt_max_b = (
        int(parsed.runtime.max_num_seqs)
        if chunkable
        else min(int(parsed.runtime.max_num_seqs), batch_budget // q_tokens)
    )
    b_max = min(int(max_sequences_per_dp), rt_max_b)
    dp = int(parsed.runtime.parallel.dp)
    fleet_dp = dp * max(1, int(parsed.runtime.parallel.external_dp or 1))
    if evaluate_step is None:
        raise ModelingError("sla_requires_canonical_step_evaluator")
    table = evaluation_context.bindings.primitive_table if evaluation_context is not None else None

    deadline_slot = ACTIVE_DEADLINE_MONO.get()
    active_deadline = deadline_slot.value if deadline_slot.present else None
    if active_deadline is not None:
        deadline_monotonic = active_deadline if deadline_monotonic is None else min(active_deadline, deadline_monotonic)

    def bound_evaluator(case: CaseSpec, request: StepRequest) -> EvaluatedOriginReceipt:
        deadline_token = ACTIVE_DEADLINE_MONO.set(Slot.of(deadline_monotonic) if deadline_monotonic is not None else EMPTY_SLOT)
        table_token = ACTIVE_PRIMITIVE_TABLE.set(table if table is not None else ACTIVE_PRIMITIVE_TABLE.get())
        try:
            return evaluate_step(case, replace(request, admission_mode=admission_mode))
        finally:
            ACTIVE_PRIMITIVE_TABLE.reset(table_token)
            ACTIVE_DEADLINE_MONO.reset(deadline_token)

    run = _SLASizingRun(
        parsed, sla_ms=sla_ms, context=context,
        phase=phase, scope=scope,
        output_budget=output_budget, q_tokens=q_tokens, emit_tokens=emit_tokens,
        decode_q_tokens=decode_q_tokens, decode_emit_tokens=decode_emit_tokens,
        b_max=b_max, dp=fleet_dp, unchunkable=unchunkable, base_b_hint=base_b_hint,
        fast_span_probes=fast_span_probes,
        arrival_rps=arrival_rps, evaluate_step=bound_evaluator,
        deadline_monotonic=deadline_monotonic,
        primitive_table=table if table is not None else ACTIVE_PRIMITIVE_TABLE.get())

    results = [run.solve_one(scen) for scen in scenario_list]
    if arrival_rps is not None:
        for result in results:
            result["finite_arrival"] = run.solve_arrival(result, arrival_rps)
    base_r = next((row for row in results if row["scenario_id"] == "baseline"), None)
    if base_r is None:
        base_r = next((row for row in results if tuple(_record(row["scales"]).values()) == run.baseline_scales), None)
    if base_r is None:
        base_r = run.solve_one(DEFAULT_SLA_SCENARIOS[0])
    apply_sla_baseline_gains(results, base_r)
    async_mem_summary = (
        _sla_async_memory(parsed, base_r, phase, context, q_tokens, emit_tokens,
                          decode_q_tokens, decode_emit_tokens, output_budget)
        if phase != "denoise_step" else None
    )
    prefill = phase == "prefill"
    from ..frontend.body_spec import describe_included_components
    return {"schema": "mindie-sim.hardware-sla/1", "sla_ms": sla_ms, "context": context, "phase": phase, "scope": scope, "timing_boundary": "target_body_only" if scope == "body" else "full_model_step", "included_components": describe_included_components(parsed, scope=scope), "tokens_per_seq": q_tokens, "emitted_tokens_per_seq": emit_tokens, "prefill_tokens_per_seq": q_tokens if prefill else None, "decode_emitted_tokens_per_seq": decode_emit_tokens if phase != "denoise_step" else None, "dp": dp, "max_sequences_per_dp": b_max,
            "sla_metric": _SLA_METRICS[phase],
            "solver": {"monotonicity_assumed": run.monotone_ramp,
                       "b_sla_is_proven_max": all(row["b_sla_is_proven_max"] for row in results),
                       "objective": "certify_sla_capacity_and_goodput",
                       "certified_dual_bound_search": all(_record(row["search"])["certified_optimal"] for row in results),
                       "bounded_non_monotonic_dispatch_probe": not run.monotone_ramp,
                       "status_interpretation": "feasible_candidate_found_or_explicit_sla_capacity_domain_infeasibility"},
            "async_scheduling_memory": async_mem_summary, "scenarios": results}


def _sla_async_memory(
    parsed: CaseSpec, base_r: Mapping[str, SlaReportValue], phase: str, context: int,
    q_tokens: int, emit_tokens: float, decode_q_tokens: int, decode_emit_tokens: float,
    output_budget: int,
) -> dict[str, SlaReportValue]:
    ws_b1 = _workspace_tokens_for_window(parsed, phase=phase, q_tokens=q_tokens, sequences=1)
    mem_async_b1 = Memory(replace(parsed, runtime=replace(parsed.runtime, async_scheduling=True)), workspace_tokens=ws_b1)
    prefill = phase == "prefill"
    lifecycle_query = decode_q_tokens if prefill else q_tokens
    lifecycle_emit = decode_emit_tokens if prefill else emit_tokens
    seq_sync_len = max(1, (context + q_tokens) if prefill else (context + max(q_tokens, output_budget)))
    seq_lifecycle_len = max(1, (context + q_tokens + max(lifecycle_query, output_budget)) if prefill else seq_sync_len)
    seq_async_len = max(1, seq_lifecycle_len + mem_async_b1.async_in_flight_lookahead_steps * lifecycle_query)
    b_vram_sync = _integer(base_r["b_vram_max_sync"])
    b_vram_async = _integer(base_r["b_vram_max_async"])
    if prefill:
        life_ctx = context + q_tokens
        life_sync = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=lifecycle_query,
                                                output_budget=output_budget, emitted_tokens_per_seq=lifecycle_emit,
                                                async_scheduling=False, phase="decode")
        life_async = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=lifecycle_query,
                                                 output_budget=output_budget, emitted_tokens_per_seq=lifecycle_emit,
                                                 async_scheduling=True, phase="decode")
    else:
        life_ctx = context
        life_sync, life_async = b_vram_sync, b_vram_async
    capacity_window_b1 = capacity_window(
        parsed, phase=phase, context=context, tokens_per_seq=q_tokens, sequences=1,
        output_budget=output_budget, emitted_tokens_per_seq=emit_tokens)
    lifecycle_capacity_window_b1 = capacity_window(
        parsed, phase="decode", context=life_ctx, tokens_per_seq=lifecycle_query, sequences=1,
        output_budget=output_budget, emitted_tokens_per_seq=lifecycle_emit)

    return {
        "configured_async_scheduling": bool(parsed.runtime.async_scheduling),
        "capacity_window": "prefill_prompt_only" if prefill else "decode_step",
        "lifecycle_window": "prefix_query_plus_output_budget" if prefill else "decode_step",
        "prefill_tokens_per_seq": q_tokens if prefill else None,
        "decode_emitted_tokens_per_seq": lifecycle_emit,
        "b_vram_max_sync": base_r["b_vram_max_sync"],
        "b_vram_max_async": base_r["b_vram_max_async"],
        "b_vram_max_lifecycle_sync": int(life_sync),
        "b_vram_max_lifecycle_async": int(life_async),
        "b_vram_max_joint_sync": int(min(b_vram_sync, life_sync)),
        "b_vram_max_joint_async": int(min(b_vram_async, life_async)),
        "delta_b_vram_from_disabling_async": base_r["delta_b_vram_from_disabling_async"],
        "delayed_release_steps_async": mem_async_b1.async_delayed_release_steps,
        "in_flight_lookahead_tokens_async": mem_async_b1.async_in_flight_lookahead_steps * lifecycle_query,
        "kv_bytes_per_seq_sync_per_stage": [float(value) for value in mem_async_b1.cache_bytes(seq_sync_len, padded=True)],
        "kv_bytes_per_seq_lifecycle_per_stage": [float(value) for value in mem_async_b1.cache_bytes(seq_lifecycle_len, padded=True)],
        "kv_bytes_per_seq_async_per_stage": [float(value) for value in mem_async_b1.cache_bytes(seq_async_len, padded=True)],
        "async_workspace_overhead_bytes_at_b1_per_stage": [float(value) for value in mem_async_b1.async_workspace],
        "capacity_window_b1": project_json(capacity_window_b1),
        "lifecycle_capacity_window_b1": project_json(lifecycle_capacity_window_b1),
        "joint_capacity_b1": {
            "supply_bytes": min(capacity_window_b1["supply_bytes"], lifecycle_capacity_window_b1["supply_bytes"]),
            "active_kv_bytes": capacity_window_b1["active_kv_bytes"],
            "retiring_kv_bytes": lifecycle_capacity_window_b1["retiring_kv_bytes"],
            "workspace_bytes": max(capacity_window_b1["workspace_bytes"], lifecycle_capacity_window_b1["workspace_bytes"]),
            "peak_bytes": max(capacity_window_b1["peak_bytes"], lifecycle_capacity_window_b1["peak_bytes"]),
            "headroom_bytes": min(capacity_window_b1["headroom_bytes"], lifecycle_capacity_window_b1["headroom_bytes"]),
            "fits": bool(capacity_window_b1["fits"] and lifecycle_capacity_window_b1["fits"]),
        },
        "hbm_bound_at_baseline": _integer(base_r["b_vram_max"]) < _integer(base_r["b_sla"]),
        "disabling_async_unlocks_concurrency": b_vram_sync > b_vram_async and b_vram_async < _integer(base_r["b_sla"]),
    }


def _cohort_die_ranks(case: CaseSpec, group: tuple[int, ...]) -> tuple[int, ...]:
    placement = case.machine.validate_placement(case.runtime.parallel)
    return tuple(int(rk) for rk in placement.physical_ranks_for_cohort(group))


def _cohort_hw_signature(case: CaseSpec, group: tuple[int, ...]) -> tuple[Hashable, ...]:
    """Canonical die, placement-partition, and routed link-supply signature for one cohort."""
    from ..collectives.topology import Topology
    placement = case.machine.validate_placement(case.runtime.parallel)
    ranks = placement.physical_ranks_for_cohort(group)
    local_idx = {int(rk): idx for idx, rk in enumerate(ranks)}
    die_sigs = tuple(placement.die_for_rank(rk).resource_signature for rk in ranks)
    topo = Topology(case.machine, case.runtime.parallel)
    node_ids: dict[int, int] = {}
    pkg_ids: dict[tuple[int, int], int] = {}
    placement_part = tuple(
        (
            node_ids.setdefault(topo._node_of(rk), len(node_ids)),
            pkg_ids.setdefault(topo._package_key(rk), len(pkg_ids)),
        )
        for rk in ranks
    )
    link_alias: dict[str, int] = {}
    hop_cache: dict[tuple[str, int, int], _CohortHop] = {}

    def _shared_external(lk: Link) -> int:
        if (lk.semantics == "shared"
                or lk.switch_capacity_bytes_per_ms.present
                or bool(lk.root_complex_id)):
            return sum(1 for member in lk.members if int(member) not in local_idx)
        return 0

    def _hop_sig(name: str, src: int, dst: int) -> _CohortHop:
        key = (name, src, dst)
        cached = hop_cache.get(key)
        if cached is not None:
            return cached
        lk = topo.links[name]
        sig = (
            link_alias.setdefault(name, len(link_alias)),
            str(lk.channel), str(lk.protocol), str(lk.semantics),
            str(lk.scope.value if lk.scope.present else None), repr(topo.link_rail(name)),
            float(lk.capacity_at(src)), float(lk.capacity_at(dst)),
            float(lk.capacity_bytes_per_ms), lk.peak_capacity_bytes_per_ms,
            float(lk.bw_utilization), float(lk.propagation_us),
            lk.switch_capacity_bytes_per_ms, lk.transaction_bytes,
            int(lk.alignment_bytes), int(lk.protocol_overhead_bytes),
            lk.protocol_bands, _shared_external(lk),
        )
        hop_cache[key] = sig
        return sig

    distinct_rails = topo.distinct_rails
    rail_selectors: tuple[int | str | None, ...] = (
        (None, *distinct_rails) if len(distinct_rails) > 1 else (None,)
    )
    route_sigs: list[tuple[int, int, str, tuple[_CohortHop, ...]]] = []
    for i, src in enumerate(ranks):
        for j, dst in enumerate(ranks):
            if i == j:
                continue
            for rail_id in rail_selectors:
                try:
                    route = topo._try_route(src, dst, rail_id=rail_id)
                    hops = (tuple(_hop_sig(name, h_src, h_dst) for name, h_src, h_dst in route)
                            if route is not None else (("missing",),))
                except ValueError:
                    hops = (("missing",),)
                route_sigs.append((i, j, repr(rail_id), hops))

    host_sigs = tuple(sorted(
        (
            str(lk.channel), str(lk.protocol), str(lk.semantics), str(lk.scope.value if lk.scope.present else None),
            float(lk.capacity_bytes_per_ms), float(lk.propagation_us),
            tuple(sorted(
                (local_idx[int(m)], float(lk.capacity_at(int(m))))
                for m in lk.members if int(m) in local_idx
            )),
            _shared_external(lk),
        )
        for lk in case.machine.links
        if any(int(member) in local_idx for member in lk.members)
        and (
            len(lk.members) == 1
            or lk.scope.value_or("") in {"host", "h2d", "d2h", "cpu", "pcie"}
            or any(tag in str(lk.channel).lower() for tag in ("host", "h2d", "d2h", "pcie", "dma"))
        )
    ))
    return (die_sigs, placement_part, tuple(route_sigs), host_sigs)


def _external_worker_transit_ranks(
    case: CaseSpec, worker_ranks: tuple[GlobalRank, ...],
) -> tuple[GlobalRank, ...]:
    """Collect any intermediate transit ranks required to route between ``worker_ranks``."""
    if len(worker_ranks) <= 1 or not case.machine.links:
        return ()
    from ..collectives.topology import Topology
    topo = Topology(case.machine, case.runtime.parallel)
    distinct_rails = topo.distinct_rails
    rail_selectors: tuple[int | str | None, ...] = (
        (None, *distinct_rails) if len(distinct_rails) > 1 else (None,)
    )
    seen: set[int] = {int(rk) for rk in worker_ranks}
    transit: list[GlobalRank] = []
    pairs = tuple(
        (int(src), int(dst))
        for src in worker_ranks
        for dst in worker_ranks
        if src != dst
    )
    for src, dst in pairs:
        for rail_id in rail_selectors:
            hops = topo._try_route(src, dst, rail_id=rail_id)
            if hops is None:
                continue
            for _link_name, hop_src, hop_dst in hops:
                for endpoint in (int(hop_src), int(hop_dst)):
                    if endpoint not in seen:
                        seen.add(endpoint)
                        transit.append(GlobalRank(endpoint))
    return tuple(transit)


def _external_worker_case(case: CaseSpec, ext_idx: int) -> CaseSpec:
    """Project one external DP worker slice ``ext_idx`` onto a single-worker ``Case``."""
    p = case.runtime.parallel
    ext_dp = max(1, int(p.external_dp or 1))
    if ext_dp <= 1:
        return case
    dp_inner = max(1, int(p.dp))
    worker_replicas = tuple(range(ext_idx * dp_inner, (ext_idx + 1) * dp_inner))
    placement = case.machine.validate_placement(p)
    worker_ranks = placement.physical_ranks_for_cohort(worker_replicas)
    worker_rank_set = frozenset(worker_ranks)
    transit_ranks = _external_worker_transit_ranks(case, worker_ranks)
    worker_dies = tuple(placement.die_for_rank(rk) for rk in worker_ranks) + tuple(
        placement.die_for_rank(rk) for rk in transit_ranks
    )
    worker_links = case.machine.induced_links_for(worker_rank_set | frozenset(transit_ranks))
    worker_rank_table: Slot[RankTable] = EMPTY_SLOT
    if p.rank_table.present:
        groups = tuple(group for group in p.rank_table.value if all(int(r) in worker_rank_set for r in group))
        if groups:
            worker_rank_table = Slot.of(groups)
    worker_parallel = ParallelSpec(
        dp=p.dp, tp=p.tp, ep=p.ep, pp=p.pp, cp=Slot.of(p.cp), pcp=p.pcp, cp_plan=p.cp_plan,
        expert_tp=p.expert_tp, expert_dp=p.expert_dp, pcp_lane_policy=p.pcp_lane_policy,
        rank_table=worker_rank_table, enable_dsa_cp=p.enable_dsa_cp,
        redundant_experts_per_rank=p.redundant_experts_per_rank, external_dp=1,
        linear_sharding=p.linear_sharding,
    )
    worker_machine = replace(case.machine, dies=worker_dies, links=worker_links)
    return replace(
        case,
        machine=worker_machine,
        runtime=replace(case.runtime, parallel=worker_parallel),
    )


def _distinct_eval_cohorts(case: CaseSpec) -> tuple[tuple[int, ...], ...]:
    """Return one representative cohort per distinct die+link hardware class across all external_dp*dp replicas."""
    from ..execution.dispatch import cohorts
    p = case.runtime.parallel
    dp_inner = max(1, int(p.dp))
    ext_dp = max(1, int(p.external_dp or 1))
    if ext_dp > 1:
        raw_groups: list[tuple[int, ...]] = []
        for ext_idx in range(ext_dp):
            worker = _external_worker_case(case, ext_idx)
            for group in cohorts(worker.runtime.parallel, worker.machine):
                raw_groups.append(tuple(ext_idx * dp_inner + int(r) for r in group))
        groups = tuple(raw_groups)
    else:
        groups = tuple(tuple(int(r) for r in group) for group in cohorts(p, case.machine))
    if not groups:
        return ()
    if len(groups) == 1:
        return (groups[0],)
    seen: set[tuple[Hashable, ...]] = set()
    distinct: list[tuple[int, ...]] = []
    for group in groups:
        sig = _cohort_hw_signature(case, group)
        if sig not in seen:
            seen.add(sig)
            distinct.append(group)
    return tuple(distinct)


def _prefill_chunk_schedule(parsed: CaseSpec, *, phase: str, context: int, q_tokens: int) -> tuple[tuple[int, int], ...]:
    """Split a chunked prefill prompt exceeding the step token budget into ordered chunks."""
    budget = _prefill_step_token_budget(parsed)
    if phase != "prefill" or not parsed.runtime.enable_chunked_prefill or q_tokens <= budget:
        return ((int(context), int(q_tokens)),)
    chunks: list[tuple[int, int]] = []
    cur_ctx = int(context)
    remaining = int(q_tokens)
    while remaining > 0:
        width = min(remaining, budget)
        chunks.append((cur_ctx, width))
        cur_ctx += width
        remaining -= width
    return tuple(chunks)


def _prefill_batch_chunk_schedule(
    parsed: CaseSpec, *, phase: str, context: int, q_tokens: int, sequences: int,
) -> tuple[tuple[int, int, int], ...]:
    """Split ``sequences`` chunked prefill prompts into ordered ``(ctx, tok, seqs)`` steps within budget."""
    b = max(1, int(sequences))
    budget = _prefill_step_token_budget(parsed)
    if phase != "prefill" or not parsed.runtime.enable_chunked_prefill or (b * q_tokens) <= budget:
        return ((int(context), int(q_tokens), b),)
    if b == 1:
        return tuple((ctx, tok, 1) for ctx, tok in _prefill_chunk_schedule(
            parsed, phase=phase, context=context, q_tokens=q_tokens))
    chunks: list[tuple[int, int, int]] = []
    rem_seqs = b
    while rem_seqs > 0:
        wave_seqs = min(rem_seqs, budget)
        per_seq = max(1, budget // wave_seqs)
        cur_ctx = int(context)
        remaining = int(q_tokens)
        while remaining > 0:
            width = min(remaining, per_seq)
            chunks.append((cur_ctx, width, wave_seqs))
            cur_ctx += width
            remaining -= width
        rem_seqs -= wave_seqs
    return tuple(chunks)


class _SLASizingRun:
    """Own graph and memory reuse, plus the search domain shared by the scenarios."""

    def __init__(
        self, parsed: CaseSpec, *, sla_ms: float, context: int, phase: _SlaPhase, scope: _SlaScope, output_budget: int,
        q_tokens: int, emit_tokens: float, decode_q_tokens: int, decode_emit_tokens: float,
        b_max: int, dp: int, unchunkable: bool, base_b_hint: int, fast_span_probes: bool,
        arrival_rps: float | None,
        evaluate_step: Callable[[CaseSpec, StepRequest], EvaluatedOriginReceipt] | None,
        primitive_table: PrimitiveTable | None, deadline_monotonic: float | None,
    ) -> None:
        self.deadline_monotonic = deadline_monotonic
        self.parsed = parsed
        self.sla_ms = sla_ms
        self.context = context
        self.mean_context = context + output_budget // 2 if phase == "decode" else context
        self.tail_context = context + output_budget if phase == "decode" else context
        self.phase = phase
        self.scope = scope
        self.output_budget = output_budget
        self.q_tokens = q_tokens
        self.emit_tokens = emit_tokens
        self.decode_q_tokens = decode_q_tokens
        self.decode_emit_tokens = decode_emit_tokens
        self.b_max = b_max
        self.dp = dp
        self.offered_output_tps = arrival_rps * output_budget if arrival_rps is not None else math.inf
        self.unchunkable = unchunkable
        self.evaluate_step = evaluate_step
        self.primitive_table = primitive_table
        self.monotone_ramp = (
            fast_span_probes and phase == "decode" and scope == "model" and len(parsed.machine.dies) == 1
            and q_tokens == 1 and not parsed.runtime.memory
            and all(not request.prefix_tokens for request in parsed.workload.requests)
            and all(layer.attention == "gqa" and layer.ffn == "dense" for layer in parsed.model.layer_plans)
        )
        self.eval_cohorts = _distinct_eval_cohorts(parsed)
        self._chunks_by_b: dict[int, tuple[tuple[int, int, int], ...]] = {}
        self.scaled_cases: dict[tuple[float, ...], CaseSpec] = {}
        self.vram_by_cap: dict[float, tuple[int, int, int]] = {}
        self.analysis_cache: dict[tuple[tuple[float, ...], int, int, int], _StepSample] = {}
        self.baseline_scales = tuple(1.0 for _ in _SCALE_KEYS)
        self.base_b_hint = max(1, int(base_b_hint))
        self.domain_cap = b_max
        self.domain_reason = ("prompt_exceeds_batch_budget_without_chunking"
                         if unchunkable else None)
        self.memory_cache: dict[tuple[int, bool | None, float], Memory] = {}

    def _check_deadline(self) -> None:
        check_active_deadline()
        if self.deadline_monotonic is not None and monotonic() >= self.deadline_monotonic:
            raise SimulationDeadlineExceeded("simulation_deadline_exceeded")

    def get_scaled(self, s_key: tuple[float, ...]) -> CaseSpec:
        if s_key not in self.scaled_cases:
            hbm_bw, cube_flops, vector_ops, link_bw, hbm_capacity = s_key
            self.scaled_cases[s_key] = scale_case_hardware(
                self.parsed, hbm_bw_scale=hbm_bw, cube_flops_scale=cube_flops,
                vector_ops_scale=vector_ops, link_bw_scale=link_bw, hbm_capacity_scale=hbm_capacity,
            )
        return self.scaled_cases[s_key]

    def _chunks_for(self, b: int, context: int) -> tuple[tuple[int, int, int], ...]:
        if self.phase != "prefill":
            return ((context, self.q_tokens, b),)
        b_int = max(1, int(b))
        if b_int not in self._chunks_by_b:
            self._chunks_by_b[b_int] = _prefill_batch_chunk_schedule(
                self.parsed, phase=self.phase, context=context,
                q_tokens=self.q_tokens, sequences=b_int,
            )
        return self._chunks_by_b[b_int]

    def _geometry_receipts(
        self, s_key: _SlaScales, b: int, *, remaining: int, context: int,
    ) -> Iterator[tuple[EvaluatedOriginReceipt, MemoryCapacityReceipt, bool]]:
        from mindie_agent.sim.schema.step import StepRequest

        from ..execution.dispatch import cohorts

        evaluator = self.evaluate_step
        if evaluator is None:
            raise ModelingError("sla_requires_canonical_step_evaluator")
        case = self.get_scaled(s_key)
        p = case.runtime.parallel
        def span(receipt: EvaluatedOriginReceipt) -> float:
            return receipt.summary.step_span_us

        def capacity_rank(memory: MemoryCapacityReceipt) -> tuple[bool, int]:
            return (
                memory.fits_hbm,
                min(memory.headroom_bytes, memory.usable_hbm_budget_bytes - memory.load_peak_hbm_bytes),
            )

        for chunk_ctx, chunk_tok, chunk_seqs in self._chunks_for(b, context):
            receipts: list[EvaluatedOriginReceipt] = []
            for group in self.eval_cohorts:
                worker = _external_worker_case(case, group[0] // p.dp)
                local_group = tuple(replica % p.dp for replica in group)
                if local_group != cohorts(worker.runtime.parallel, worker.machine)[0]:
                    raise ModelingError(f"canonical_sla_cohort_selection_unavailable:{group}")
                views: tuple[RequestView, ...] = ()
                if self.phase == "decode" and self.scope == "model":
                    templates = worker.workload.requests
                    views = tuple(
                        analysis_view(
                            worker, f"sla:{i}", chunk_tok, chunk_ctx, self.scope, self.phase,
                            index=i, remaining_output_tokens=remaining,
                            prefix_tokens=min(chunk_ctx, templates[i % len(templates)].prefix_tokens) if templates else 0,
                            prefix_cache_key=templates[i % len(templates)].prefix_cache_key if templates else "",
                        ) for i in range(chunk_seqs)
                    )
                request = StepRequest(self.phase, chunk_tok, chunk_ctx, chunk_seqs, self.scope, requests=views)
                receipts.append(evaluator(worker, request))
            if not receipts:
                raise ModelingError("canonical_sla_requires_active_cohort")
            yield (
                max(receipts, key=span),
                min((receipt.memory for receipt in receipts), key=capacity_rank),
                any(receipt.summary.tail_status == "unresolved_tail" for receipt in receipts),
            )

    @staticmethod
    def _rejected_step(basis: str) -> _StepSample:
        return _StepSample(
            step_ms=0.0, step_basis=basis, fits_hbm=False, unresolved_tail=False,
            operator_sum_ms=0.0, network_mbu=None, network_cube_mfu=None, network_vec_mfu=None,
            network_link_util=None, network_roofline_efficiency=None, bottleneck_shares={},
        )

    def _analysis_key(
        self, s_key: tuple[float, ...], b: int, remaining: int | None, context: int | None,
    ) -> tuple[tuple[float, ...], int, int, int]:
        return (s_key, b, max(1, self.output_budget) if remaining is None else remaining,
                self.mean_context if context is None else context)

    def eval_at(
        self, s_key: tuple[float, ...], b: int, *, remaining: int | None = None, context: int | None = None,
    ) -> _StepSample:
        if self.unchunkable:
            return self._rejected_step("geometry_rejected")
        self._check_deadline()
        key = self._analysis_key(s_key, b, remaining, context)
        result = self.analysis_cache.get(key)
        if result is not None:
            return result
        _, _, remaining, context = key
        chunks = tuple(self._geometry_receipts(s_key, b, remaining=remaining, context=context))
        receipts = tuple(receipt for receipt, _, _ in chunks)
        span_us = sum(receipt.summary.step_span_us for receipt in receipts)
        times_by_bound: dict[str, float] = {}
        for receipt in receipts:
            for kernel in receipt.kernels:
                times_by_bound[kernel.bound_type] = times_by_bound.get(kernel.bound_type, 0.0) + kernel.duration_us
        total_us = sum(times_by_bound.values())

        def weighted(values: Iterable[float]) -> float:
            return (sum(value * receipt.summary.step_span_us
                        for value, receipt in zip(values, receipts, strict=True)) / span_us if span_us else 0.0)

        result = _StepSample(
            step_ms=span_us / _US_PER_MS, step_basis="canonical_origin_receipt",
            fits_hbm=all(memory.fits_hbm for _, memory, _ in chunks),
            unresolved_tail=any(unresolved for _, _, unresolved in chunks),
            memory=Slot.of(chunks[0][1]),
            operator_sum_ms=total_us / _US_PER_MS,
            network_mbu=weighted(receipt.summary.mbu for receipt in receipts), network_cube_mfu=weighted(receipt.summary.mfu for receipt in receipts),
            network_vec_mfu=weighted(receipt.summary.vec_mfu for receipt in receipts), network_link_util=weighted(receipt.summary.link_util for receipt in receipts),
            network_roofline_efficiency=weighted(receipt.summary.overlap_efficiency for receipt in receipts),
            bottleneck_shares={bound: time / total_us for bound, time in times_by_bound.items()} if total_us else {},
        )
        self.analysis_cache[key] = result
        return result

    def _step_sla_ms(self, step_ms: float) -> float:
        return step_ms / self.emit_tokens if self.phase == "decode" else step_ms

    def sla_metrics(
        self, s_key: _SlaScales, b: int, *, remaining: int | None = None,
    ) -> tuple[SlaVerdict, dict[str, float | None]]:
        tail = self.eval_at(s_key, b, remaining=remaining, context=self.tail_context)
        decode = self.phase == "decode"
        observed = self._step_sla_ms(tail.step_ms)
        fails = self.unchunkable or observed > self.sla_ms
        mean = (self.analysis_cache.get(self._analysis_key(s_key, b, remaining, None))
                if fails else self.eval_at(s_key, b, remaining=remaining))
        metrics = {
            "tpot_mean_ctx_ms": self._step_sla_ms(mean.step_ms) if decode and mean is not None else None,
            "tpot_tail_ctx_ms": observed if decode else None,
            "step_latency_ms": observed if self.phase == "denoise_step" else None,
        }
        if fails:
            return "FAIL", metrics
        if mean is None or mean.unresolved_tail or tail.unresolved_tail:
            return "UNRESOLVED", metrics
        return "PASS", metrics

    def throughput(self, b: int, step_ms: float) -> float:
        return b * self.dp * self.emit_tokens * _MS_PER_SECOND / step_ms if step_ms > 0.0 else 0.0

    def memory_for(self, tokens: int, async_scheduling: bool | None, scale: float) -> Memory:
        parsed, memory_cache = self.parsed, self.memory_cache
        key = (int(tokens), async_scheduling, float(scale))
        if key not in memory_cache:
            base_case = (scale_case_hardware(parsed, hbm_capacity_scale=scale)
                         if scale != 1.0 else parsed)
            if async_scheduling is not None:
                base_case = replace(base_case, runtime=replace(
                    base_case.runtime, async_scheduling=bool(async_scheduling)))
            memory_cache[key] = Memory(base_case, workspace_tokens=int(tokens))
        return memory_cache[key]

    def _scenario_capacity(
        self, hbm_capacity_scale: float,
    ) -> tuple[tuple[int, int, int], tuple[int, int, int], int, int, _CapacityWindows]:
        parsed, phase, context = self.parsed, self.phase, self.context
        q_tokens, emit_tokens = self.q_tokens, self.emit_tokens
        decode_q_tokens, decode_emit_tokens = self.decode_q_tokens, self.decode_emit_tokens
        output_budget, unchunkable = self.output_budget, self.unchunkable
        vram_by_cap, memory_for = self.vram_by_cap, self.memory_for
        if hbm_capacity_scale not in vram_by_cap and unchunkable:
            vram_by_cap[hbm_capacity_scale] = (0, 0, 0)
        if hbm_capacity_scale not in vram_by_cap:
            ws_b1 = _workspace_tokens_for_window(parsed, phase=phase, q_tokens=q_tokens, sequences=1)
            b_sync = _vram_max_sequences_per_dp(parsed, context=context, tokens_per_seq=q_tokens, output_budget=output_budget, hbm_capacity_scale=hbm_capacity_scale, emitted_tokens_per_seq=emit_tokens, async_scheduling=False, phase=phase, memory=memory_for(ws_b1, False, hbm_capacity_scale))
            b_async = _vram_max_sequences_per_dp(parsed, context=context, tokens_per_seq=q_tokens, output_budget=output_budget, hbm_capacity_scale=hbm_capacity_scale, emitted_tokens_per_seq=emit_tokens, async_scheduling=True, phase=phase, memory=memory_for(ws_b1, True, hbm_capacity_scale))
            b_cfg = b_async if parsed.runtime.async_scheduling else b_sync
            if parsed.runtime.memory:
                b_cfg = _vram_max_sequences_per_dp(parsed, context=context, tokens_per_seq=q_tokens, output_budget=output_budget, hbm_capacity_scale=hbm_capacity_scale, emitted_tokens_per_seq=emit_tokens, phase=phase, memory=memory_for(ws_b1, None, hbm_capacity_scale))
            vram_by_cap[hbm_capacity_scale] = (b_cfg, b_sync, b_async)
        (b_vram, b_vram_sync, b_vram_async) = vram_by_cap[hbm_capacity_scale]
        if phase == "prefill":
            life_ctx = context + q_tokens
            verify_tokens = decode_q_tokens
            b_life_sync = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=verify_tokens,
                                                      output_budget=output_budget, hbm_capacity_scale=hbm_capacity_scale,
                                                      emitted_tokens_per_seq=decode_emit_tokens, async_scheduling=False, phase="decode",
                                                      memory=memory_for(verify_tokens, False, hbm_capacity_scale))
            b_life_async = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=verify_tokens,
                                                       output_budget=output_budget, hbm_capacity_scale=hbm_capacity_scale,
                                                       emitted_tokens_per_seq=decode_emit_tokens, async_scheduling=True, phase="decode",
                                                       memory=memory_for(verify_tokens, True, hbm_capacity_scale))
            b_lifecycle = b_life_async if parsed.runtime.async_scheduling else b_life_sync
        else:
            life_ctx = context
            verify_tokens = q_tokens
            b_life_sync, b_life_async, b_lifecycle = b_vram_sync, b_vram_async, b_vram
        window_cache: dict[int, tuple[CapacityTotals, CapacityTotals]] = {}

        def rejected_window() -> CapacityTotals:
            return {
                "supply_bytes": 0.0, "active_kv_bytes": 0.0,
                "retiring_kv_bytes": 0.0, "workspace_bytes": 0.0,
                "peak_bytes": 0.0, "headroom_bytes": 0.0, "fits": False,
            }

        def candidate_windows(b: int) -> tuple[CapacityTotals, CapacityTotals]:
            if b in window_cache:
                return window_cache[b]
            if unchunkable:
                window_cache[b] = (rejected_window(), rejected_window())
                return window_cache[b]
            current_window = capacity_window(
                parsed, phase=phase, context=context, tokens_per_seq=q_tokens,
                sequences=b, output_budget=output_budget,
                emitted_tokens_per_seq=emit_tokens, hbm_capacity_scale=hbm_capacity_scale)
            if phase != "prefill":
                lifecycle_window = current_window
            else:
                lifecycle_window = capacity_window(
                    parsed, phase="decode", context=life_ctx, tokens_per_seq=verify_tokens,
                    sequences=b, output_budget=output_budget,
                    emitted_tokens_per_seq=decode_emit_tokens,
                    hbm_capacity_scale=hbm_capacity_scale)
            window_cache[b] = (current_window, lifecycle_window)
            return current_window, lifecycle_window
        return (
            (b_vram, b_vram_sync, b_vram_async),
            (b_lifecycle, b_life_sync, b_life_async),
            life_ctx, verify_tokens, candidate_windows,
        )

    def solve_one(self, scen: Mapping[str, SlaReportValue]) -> dict[str, SlaReportValue]:
        self._check_deadline()
        s_key = tuple(_number(scen.get(k, 1.0)) for k in _SCALE_KEYS)
        diffusion = self.phase == "denoise_step"
        current_caps: _SearchCaps
        lifecycle_caps: _SearchCaps
        life_ctx: int | None
        verify_tokens: int | None
        candidate_windows: _CapacityWindows
        if diffusion:
            current_caps = lifecycle_caps = (None, None, None)
            life_ctx = verify_tokens = None
            capacity_upper = self.b_max
            denoise_windows: dict[int, tuple[CapacityTotals, CapacityTotals]] = {}

            def candidate_windows(b: int) -> tuple[CapacityTotals, CapacityTotals]:
                if b not in denoise_windows:
                    denoise_windows[b] = self._denoise_windows(s_key, b)
                return denoise_windows[b]
        else:
            current, lifecycle, life_ctx, verify_tokens, candidate_windows = self._scenario_capacity(s_key[-1])
            current_caps, lifecycle_caps = current, lifecycle
            capacity_upper = min(current[0], lifecycle[0])

        allocated_dies = len(self.parsed.machine.dies)
        offered_per_die = self.offered_output_tps / allocated_dies
        latency_b = 0
        physical_floor = (decode_sla_work_floor(
            self.get_scaled(s_key), context=self.context, primitive_table=self.primitive_table,
        ) if self.phase == "decode" else None)

        def evaluate(b: int) -> SlaRampObservation:
            nonlocal latency_b
            if not all(window["fits"] for window in candidate_windows(b)):
                return SlaRampObservation("UNCONSTRAINED", Metric.present(False))
            tail = self.eval_at(s_key, b, context=self.tail_context)
            if self._step_sla_ms(tail.step_ms) > self.sla_ms:
                # The mean-context plan can have different workspace requirements.
                reference_fits = tail.fits_hbm if self.mean_context == self.tail_context or not tail.fits_hbm else None
                return SlaRampObservation("FAIL", Metric.present(reference_fits) if reference_fits is not None else Metric.unobserved())
            if not tail.fits_hbm:
                return SlaRampObservation("UNCONSTRAINED", Metric.present(False))
            verdict, _ = self.sla_metrics(s_key, b)
            evaluation = self.eval_at(s_key, b)
            fits = evaluation.fits_hbm
            if verdict == "PASS":
                latency_b = max(latency_b, b)
            goodput = min(offered_per_die, self.throughput(b, evaluation.step_ms) / allocated_dies)
            return SlaRampObservation(verdict, Metric.present(fits), scalar_present(goodput) if verdict == "PASS" and fits else Metric.unobserved())

        def evaluate_capacity(b: int) -> bool:
            return (all(window["fits"] for window in candidate_windows(b))
                    and self.eval_at(s_key, b, context=self.tail_context).fits_hbm
                    and self.eval_at(s_key, b).fits_hbm)

        def interval_bounds(lo: int, _hi: int) -> SlaIntervalBounds:
            lower_ms = self._step_sla_ms(physical_floor.step_ms(lo)) if physical_floor else None
            return SlaIntervalBounds(
                sla_lower_bound_ms=Metric.present(lower_ms) if lower_ms is not None else Metric.unobserved(),
                all_oom=lo > capacity_upper,
                goodput_upper_bound_tps_per_allocated_die=Metric.present(offered_per_die),
            )

        if self.monotone_ramp:
            capacity_upper = min(self.b_max, capacity_upper)
            resident = self.memory_for(1, None, s_key[-1]).resident_memory_receipt
            free = resident().dies[0].free_hbm_headroom_bytes
            per_seq = max(free - resident(sequence_tokens=ctx + 1, batch_per_dp=1).dies[0].free_hbm_headroom_bytes
                          for ctx in (self.tail_context, self.mean_context))
            hint = min(capacity_upper, free // per_seq) if per_seq > 0 else capacity_upper
            if hint > 0 and evaluate_capacity(hint) and (hint == capacity_upper or not evaluate_capacity(hint + 1)):
                capacity_upper = hint

            latency_samples: dict[int, float] = {}

            def evaluate_latency(b: int) -> SlaRampObservation:
                if not all(window["fits"] for window in candidate_windows(b)):
                    return SlaRampObservation("UNCONSTRAINED", Metric.present(False))
                if physical_floor is not None and self._step_sla_ms(physical_floor.step_ms(b)) > self.sla_ms:
                    return SlaRampObservation("FAIL", Metric.present(True))
                tail = self.eval_at(s_key, b, context=self.tail_context)
                latency_samples[b] = self._step_sla_ms(tail.step_ms)
                verdict: SlaVerdict = "PASS"
                if latency_samples[b] > self.sla_ms:
                    verdict = "FAIL"
                elif tail.unresolved_tail:
                    verdict = "UNRESOLVED"
                return SlaRampObservation(verdict, Metric.present(tail.fits_hbm))

            def bracket_hint(lo: int, hi: int) -> LookupResult[int]:
                low, high = latency_samples.get(lo), latency_samples.get(hi)
                if low is None or high is None or not low <= self.sla_ms < high:
                    return LookupResult.miss()
                estimate = math.ceil(lo + (hi - lo) * (self.sla_ms - low) / (high - low))
                return LookupResult.hit(min(hi - 1, max(lo + 1, estimate)))

            certification = certify_monotone_sla_ramp(
                self.b_max, evaluate_latency, capacity_upper=Slot.of(capacity_upper),
                evaluate_capacity=evaluate_capacity,
                bracket_hint=Slot.of(bracket_hint),
                deadline_monotonic=Slot.of(self.deadline_monotonic) if self.deadline_monotonic is not None else Slot(),
            )
            latency_b = certification.b_sla_max
            if latency_b:
                verdict, _ = self.sla_metrics(s_key, latency_b)
                mean = self.eval_at(s_key, latency_b)
                if verdict == "UNRESOLVED" or not mean.fits_hbm:
                    certification = replace(certification, sla_verdict="UNRESOLVED", tail_status="unresolved_tail")
                else:
                    score = min(offered_per_die, self.throughput(latency_b, mean.step_ms) / allocated_dies)
                    certification = replace(certification, goodput_tps_per_allocated_die=scalar_present(score))
        else:
            certification = certify_non_monotone_sla_ramp(
                self.b_max, evaluate, sla_target_ms=self.sla_ms, interval_bounds=Slot.of(interval_bounds),
                initial_batch_per_dp=Slot.of(min(self.base_b_hint, capacity_upper)),
                evaluate_capacity=Slot.of(evaluate_capacity), capacity_upper=Slot.of(capacity_upper),
                max_evaluations=Slot.of(sla_ramp_probe_budget(self.b_max)), deadline_monotonic=Slot.of(self.deadline_monotonic) if self.deadline_monotonic is not None else Slot(),
            )
        next_b = certification.b_vram_max + 1
        if (self.phase == "decode" and self.scope == "model"
                and certification.b_sla_max and certification.b_sla_max + 1 == next_b <= self.b_max
                and not evaluate_capacity(next_b) and self.sla_metrics(s_key, next_b)[0] == "PASS"):
            latency_b = max(latency_b, next_b)
        if scen.get("id") == "baseline" and certification.b_sla_max:
            self.base_b_hint = certification.b_sla_max
        if diffusion:
            current_caps = lifecycle_caps = (certification.b_vram_max, None, None)
        return self._scenario_result(
            scen, s_key, current_caps, lifecycle_caps, life_ctx, verify_tokens,
            candidate_windows, certification, latency_b,
        )

    def _denoise_windows(self, s_key: _SlaScales, b: int) -> tuple[CapacityTotals, CapacityTotals]:
        window: CapacityTotals
        if self.unchunkable:
            window = {
                "supply_bytes": 0, "active_kv_bytes": 0, "retiring_kv_bytes": 0,
                "workspace_bytes": 0, "peak_bytes": 0, "headroom_bytes": 0, "fits": False,
            }
        else:
            memory = self.eval_at(s_key, b).memory.value
            peak = max(memory.total_used_bytes, memory.load_peak_hbm_bytes)
            window = {
                "supply_bytes": memory.usable_hbm_budget_bytes,
                "active_kv_bytes": memory.kv_cache_bytes,
                "retiring_kv_bytes": 0,
                "workspace_bytes": memory.workspace_bytes,
                "peak_bytes": peak,
                "headroom_bytes": memory.usable_hbm_budget_bytes - peak,
                "fits": memory.fits_hbm,
            }
        return window, window

    def solve_arrival(
        self, scenario: Mapping[str, SlaReportValue], arrival_rps: float,
    ) -> dict[str, SlaReportValue]:
        """Find the first feasible integer batch satisfying Little's Law."""
        remaining = max(0, self.output_budget - 1)
        if not remaining:
            return {"arrival_rps": arrival_rps, "feasible": True, "b": 0, "mean_resident_sequences": 0.0}
        verify_steps = remaining / self.emit_tokens
        s_key = tuple(map(_number, _record(scenario["scales"]).values()))
        windows = self._scenario_capacity(s_key[-1])[-1]
        limit = _integer(scenario["b_vram_max_joint"])
        for b in range(1, limit + 1):
            self._check_deadline()
            if not all(window["fits"] for window in windows(b)):
                continue
            evaluated = self.eval_at(s_key, b, remaining=remaining)
            if not evaluated.fits_hbm:
                continue
            step_ms = evaluated.step_ms
            residence_s = verify_steps * step_ms / _MS_PER_SECOND
            mean = arrival_rps * residence_s
            tail = self.eval_at(s_key, b, remaining=remaining, context=self.tail_context)
            verdict, _ = self.sla_metrics(s_key, b, remaining=remaining)
            if verdict == "PASS" and tail.fits_hbm and mean < b * self.dp:
                return {
                    "arrival_rps": arrival_rps, "feasible": True, "b": b, "step_ms": step_ms,
                    "mean_resident_sequences": mean, "mean_iteration_wait_ms": step_ms / 2,
                    "service_capacity_rps": b * self.dp / residence_s if residence_s else None,
                }
        return {"arrival_rps": arrival_rps, "feasible": False, "b": None, "max_batch_per_dp": limit}

    @staticmethod
    def _collective_band_floor_info(
        eff_case: CaseSpec, eval_ctx: EvaluationContext | ExecutionBindings | None, links: Sequence[Link],
    ) -> _BandFloorInfo:
        """Return collective floors, program selection and topology for all ``b' >= b``."""
        bindings = eval_ctx if isinstance(eval_ctx, ExecutionBindings) or eval_ctx is None else eval_ctx.bindings
        topo = bindings.topology if bindings is not None else None
        if topo is None or not topo._has_primitive_table:
            return {}, None, None
        kernels = eff_case.runtime.kernels
        pos_links = [
            lk for lk in links
            if float(lk.capacity_bytes_per_ms) > 0.0
            and len(lk.members or ()) >= _MIN_COLL_GROUP_SIZE
        ]
        if not pos_links:
            return {}, None, None
        all_bands: list[CollectiveBandSpec] = []
        protocol_bands: Callable[[str], Sequence[CollectiveBandSpec]] = topo.link_protocol_bands
        for lk in pos_links:
            bands = tuple(protocol_bands(lk.name))
            if not bands:
                return {}, None, None
            all_bands.extend(bands)
        if not all_bands:
            return {}, None, None
        p18_col = topo._p18_measured_collective.strip().lower()
        p18_cands_us: list[float] = []
        for val in (topo.p18_startup_us, topo.p18_eager_startup_us):
            if val > 0.0:
                p18_cands_us.append(val)
        p19_cands_us: list[float] = []
        uncoalesced = bool(topo._p19_uncoalesced_duplex)
        host_sub_us = float(topo._p15_host_submit_us or 0.0)
        p19_blk = float(topo._p19_duplex_blocked_us or 0.0)
        if p19_blk > 0.0:
            p19_cands_us.append(p19_blk / _DUPLEX_HALF_DIVISOR if uncoalesced else p19_blk)
        p19_egr = float(topo._p19_duplex_eager_us or 0.0)
        if p19_egr > 0.0:
            egr_floor = (
                p19_egr / _DUPLEX_HALF_DIVISOR
                if uncoalesced
                else max(0.0, p19_egr - host_sub_us)
            )
            if egr_floor > 0.0:
                p19_cands_us.append(egr_floor)
        oneshot_us = float(topo._oneshot_startup_ms()) * _US_PER_MS
        floors_ms: dict[str, float] = {}
        for fam in _BAND_FLOOR_COLLECTIVES:
            min_ds_us = min(
                float(topo.collective_device_step_us(
                    fam, _MIN_COLL_PAIR_GROUP,
                    alpha_us=float(band.startup_us or 0.0),
                    stack="graph", phase_count=1, total_rounds=1,
                    startup_scope=str(band.startup_scope or "step"),
                ))
                for band in all_bands
            )
            if min_ds_us <= 0.0:
                continue
            cands = [min_ds_us, *p19_cands_us]
            if p18_cands_us and (not p18_col or p18_col == fam):
                cands.extend(p18_cands_us)
            if fam == "allreduce" and oneshot_us > 0.0:
                cands.append(oneshot_us)
            floor_us = min(cands)
            if floor_us > 0.0:
                floors_ms[fam] = floor_us / _US_PER_MS
        if not floors_ms:
            return {}, None, None
        return floors_ms, select_execution_programs(kernels), topo

    @staticmethod
    def _hardware_floor_caps(
        eff_case: CaseSpec, eval_ctx: EvaluationContext | ExecutionBindings | None = None, *,
        dies: Sequence[Device] | None = None,
    ) -> _HardwareFloorCaps:
        from mindie_agent.sim.primitives.loader import resolve_sim_rate_overlay
        from mindie_agent.sim.schema.datapath import datapath_for_devices

        dies = tuple(dies) if dies is not None else eff_case.machine.dies
        bindings = eval_ctx if isinstance(eval_ctx, ExecutionBindings) or eval_ctx is None else eval_ctx.bindings
        pt = bindings.primitive_table if bindings is not None else None
        max_hbm_ms = 0.0
        max_vec_ms = 0.0
        max_l2_bytes = 0.0
        cube_peaks_ms: dict[str, float] = {}
        custom_inv = bool((eff_case.runtime.kernels).get("invocations"))
        invs_per_die: list[dict[str, float]] = []
        links = eff_case.machine.links
        tchannels = eff_case.machine.transfer_channels
        for die in dies:
            rates = dict(die.rates)
            peaks = dict(die.compute_peaks)
            hbm_s = float(rates.get("hbm", 0.0) or 0.0)
            vec_s = float(rates.get("vector", 0.0) or 0.0)
            hbm_r = die.hbm_read_bytes_per_s.value_or(0.0)
            hbm_w = die.hbm_write_bytes_per_s.value_or(0.0)
            if pt is not None:
                _, dp_eff = datapath_for_devices((die,), links=links, transfer_channels=tchannels)
                ov = resolve_sim_rate_overlay(pt, dp_eff, sku=die.sku)
                ov_rates = dict(ov.rates)
                if "hbm" in ov_rates:
                    hbm_s = min(float(ov_rates["hbm"]), hbm_s) if hbm_s > 0.0 else float(ov_rates["hbm"])
                if "vector" in ov_rates:
                    vec_s = min(float(ov_rates["vector"]), vec_s) if vec_s > 0.0 else float(ov_rates["vector"])
                if ov.hbm_read_bytes_per_s.present:
                    raw_h = float(rates.get("hbm", 0.0) or 0.0)
                    hbm_r = min(float(ov.hbm_read_bytes_per_s.value), raw_h) if raw_h > 0.0 else float(ov.hbm_read_bytes_per_s.value)
                if ov.hbm_write_bytes_per_s.present:
                    raw_h = float(rates.get("hbm", 0.0) or 0.0)
                    hbm_w = min(float(ov.hbm_write_bytes_per_s.value), raw_h) if raw_h > 0.0 else float(ov.hbm_write_bytes_per_s.value)
                peaks.update(dict(ov.compute_peaks))
            for fmt, val in peaks.items():
                f_ms = float(val or 0.0) / 1000.0
                if f_ms > cube_peaks_ms.get(str(fmt).lower(), 0.0):
                    cube_peaks_ms[str(fmt).lower()] = f_ms
            max_vec_ms = max(max_vec_ms, vec_s / 1000.0)
            max_hbm_ms = max(max_hbm_ms, max(hbm_s, hbm_r, hbm_w) / 1000.0)
            l2_bytes = next((size for kind, size in die.buffers if kind == "l2"), 0)
            max_l2_bytes = max(max_l2_bytes, float(l2_bytes))
            if not custom_inv:
                invs_per_die.append({
                    str(k): float(v.minimum_ms or 0.0)
                    for k, v in dict(die.kernel_invocations).items()
                })
        min_inv_by_class: dict[str, float] = {}
        if not custom_inv and invs_per_die and len(invs_per_die) == len(dies):
            shared_classes = set.intersection(*(set(m) for m in invs_per_die))
            for cls in shared_classes:
                min_inv_by_class[cls] = min(m[cls] for m in invs_per_die)
        per_rank_egress: dict[int, float] = {}
        min_link_lat_ms = math.inf
        has_pos_cap = any(float(item.capacity_bytes_per_ms) > 0.0 for item in links)
        for lk in links:
            cap = float(lk.capacity_bytes_per_ms)
            lat_us = float(lk.latency_us)
            if cap > 0.0 or not has_pos_cap:
                min_link_lat_ms = min(min_link_lat_ms, max(0.0, lat_us) / 1000.0)
            members = tuple(lk.members or ())
            sem = str(lk.semantics or "").lower()
            mult = max(1, len(members) - 1) if (sem == "per_pair" or not sem) and len(members) > 1 else 1
            for r in (members or (0,)):
                per_rank_egress[int(r)] = per_rank_egress.get(int(r), 0.0) + cap * float(mult)
        max_link_ms = max(per_rank_egress.values(), default=0.0)
        hop_lat_ms = 0.0 if not math.isfinite(min_link_lat_ms) else min_link_lat_ms
        coll_floor_info = _SLASizingRun._collective_band_floor_info(eff_case, eval_ctx, links)
        return (
            max_hbm_ms, max_vec_ms, cube_peaks_ms, max(cube_peaks_ms.values(), default=0.0),
            max_link_ms, hop_lat_ms, max_l2_bytes, min_inv_by_class, links, coll_floor_info,
        )

    @staticmethod
    def _op_floor_contribution(
        op: OpSpec,
        *,
        b: int,
        inv_b: float,
        q_tokens: int,
        graph_sp_padded_rows: int,
        phase: str,
        context: int,
        runtime_shared_prefix: bool,
        caps: _HardwareFloorCaps,
        attn_fams: frozenset[str],
        non_kernel_fams: frozenset[str],
        stage_wb: dict[int, float],
        stage_gg: dict[int, float],
        stage_kv: dict[int, float],
        stage_cube: dict[int, float],
        stage_vec: dict[int, float],
        stage_link: dict[int, float],
    ) -> tuple[float, float, bool]:
        """[Cohesive-Pipeline] Accumulate one op's stage work floors and return ``(a_op, c_op, used_gg)``."""
        (
            max_hbm_ms, max_vec_ms, cube_peaks_ms, max_cube_ms,
            max_link_ms, hop_lat_ms, _max_l2_bytes, min_inv_by_class, _links, coll_floor_info,
        ) = caps
        coll_band_floor_ms, floor_recipes, floor_topo = coll_floor_info
        min_cube_inv = min_inv_by_class.get("cube", 0.0)
        min_vec_inv = min_inv_by_class.get("vector", 0.0)
        st = op.stage
        sem = op.semantic_shape
        loc = op.local_shape
        sem_scale = (
            min(1.0, float(sem[0]) / float(loc[0]))
            if (sem and loc and float(loc[0]) > 0.0 and float(sem[0]) > 0.0)
            else 1.0
        )
        fam = op.family
        execution = op.execution
        active_rows = execution.attention.query_rows.value_or(int(b) * max(1, int(q_tokens)))
        physical_query_rows = op.capture_replay.graph_physical_query_rows.value_or(0)
        phys_rows = max(physical_query_rows, int(graph_sp_padded_rows))
        if active_rows > 0 and phys_rows > active_rows:
            # Unpadded multi-dim ops (attention, logits) keep leading dim <= active_rows
            # and tokens_global <= active_rows; captured and SP-padded ops carry padded rows.
            op_unpadded = (
                physical_query_rows <= active_rows
                if fam == "grouped_gemm"
                else (
                    len(sem) >= _MIN_ROW_LEADING_DIMS
                    and float(sem[0]) <= float(active_rows)
                    and (not loc or float(loc[0]) <= float(active_rows))
                )
            )
            if not op_unpadded:
                sem_scale = min(sem_scale, float(active_rows) / float(phys_rows))
        if (active_rows > 0 and fam != "grouped_gemm"
                and len(sem) >= _MIN_ROW_LEADING_DIMS and float(sem[0]) > float(active_rows)):
            sem_scale = min(sem_scale, float(active_rows) / float(sem[0]))
        op_hbm = op.hbm_bytes
        wb = float(op.quant.packed_weight_bytes.value_or(0))
        if not wb and execution.operands.present:
            wb = execution.operands.value.weight_bytes.value_or(0.0)
        a_op, c_op, used_gg = 0.0, 0.0, False
        if op_hbm > 0.0 and wb > 0.0:
            w_eff = min(wb, op_hbm)
            if fam == "grouped_gemm" or execution.moe.expected_active_experts.present:
                w_eff *= sem_scale
            stage_wb[st] = stage_wb.get(st, 0.0) + w_eff
            if max_hbm_ms > 0.0:
                a_op = w_eff / max_hbm_ms
        elif op_hbm > 0.0 and wb <= 0.0 and fam == "grouped_gemm":
            gg_eff = op_hbm * sem_scale
            stage_gg[st] = stage_gg.get(st, 0.0) + gg_eff
            if max_hbm_ms > 0.0:
                a_op = gg_eff / max_hbm_ms
                used_gg = True
        elif (op_hbm > 0.0 and wb <= 0.0 and phase == "decode"
              and context > 0 and fam in attn_fams):
            attention = execution.attention
            kv_b = min(attention.cert_kv_hbm_read_bytes.value_or(op_hbm), op_hbm) * sem_scale
            op_shared_prefix = runtime_shared_prefix or (
                attention.attention_contract.present and attention.attention_contract.value.shared_prefix
            )
            if op_shared_prefix:
                stage_wb[st] = stage_wb.get(st, 0.0) + kv_b
                if max_hbm_ms > 0.0:
                    a_op = kv_b / max_hbm_ms
            else:
                stage_kv[st] = stage_kv.get(st, 0.0) + kv_b
                if max_hbm_ms > 0.0:
                    c_op = (kv_b / max_hbm_ms) * inv_b
        mflops = op.matrix_flops
        c_ms = 0.0
        if mflops and max_cube_ms > 0.0:
            c_ms = sum(
                float(fl or 0.0) * sem_scale / cube_peaks_ms.get(str(fmt).lower(), max_cube_ms)
                for fmt, fl in mflops
                if float(fl or 0.0) > 0.0
            )
        else:
            fl = op.flops
            if fl > 0.0 and max_cube_ms > 0.0:
                fmt = (op.quant.compute_format.text_or() or op.dtype).lower()
                c_ms = fl * sem_scale / cube_peaks_ms.get(fmt, max_cube_ms)
        if c_ms > 0.0:
            stage_cube[st] = stage_cube.get(st, 0.0) + c_ms
            if c_ms > a_op + c_op * float(b):
                a_op, c_op = 0.0, c_ms * inv_b
        vops = op.vector_ops
        if vops > 0.0 and max_vec_ms > 0.0:
            stage_vec[st] = stage_vec.get(st, 0.0) + (vops * sem_scale / max_vec_ms)
        lbytes = op.link_bytes
        if lbytes > 0.0 and max_link_ms > 0.0:
            # Full-duplex compulsory send volume across all incident peer links of a die.
            compulsory_link_ms = (0.5 * lbytes * sem_scale) / max_link_ms
            stage_link[st] = stage_link.get(st, 0.0) + compulsory_link_ms
            coll_fixed_ms = hop_lat_ms
            band_ms = coll_band_floor_ms.get(fam, 0.0)
            if (band_ms > coll_fixed_ms and floor_recipes is not None and floor_topo is not None
                    and not execution.moe.megamoe_geometry.present):
                from mindie_agent.sim.prediction.collectives import ring_pairwise

                from ..execution.context import _AlgorithmRecipe, _MeshCapableRecipe

                rec = floor_recipes.select(op)
                exp_algo = rec.algorithm if isinstance(rec, _AlgorithmRecipe) else None
                mesh_capable = isinstance(rec, _MeshCapableRecipe) and rec.mesh_capable
                is_band_rec = (
                    exp_algo in _BAND_RING_ALGOS
                    or (exp_algo is None and mesh_capable
                        and not floor_topo.declares_direct_mesh(op, 0))
                )
                if is_band_rec and not ring_pairwise.plan_options(rec, op):
                    coll_fixed_ms = band_ms
            if coll_fixed_ms + compulsory_link_ms > a_op + c_op * float(b):
                a_op, c_op = coll_fixed_ms, compulsory_link_ms * inv_b
        if (lbytes <= 0.0 and fam not in non_kernel_fams
                and op.coverage != "pool_release"
                and execution.lowering.timing_boundary.value_or("device_kernel") == "device_kernel"):
            pe = execution.lowering.program_execution
            exp_cls = execution.lowering.invocation_class.text_or() or (
                pe.value.execution_class.value if pe.present and pe.value.execution_class.present else ""
            )
            if exp_cls and (c_ms > 0.0 or vops > 0.0 or op_hbm > 0.0 or op.source_boundary == "kernel"):
                inv_min = min_inv_by_class.get(str(exp_cls), 0.0)
            elif not exp_cls:
                inv_min = max(min_cube_inv if c_ms > 0.0 else 0.0, min_vec_inv if vops > 0.0 else 0.0)
            else:
                inv_min = 0.0
            if inv_min > a_op + c_op * float(b):
                a_op, c_op = inv_min, 0.0
        return a_op, c_op, used_gg

    def _candidate_record(
        self, b: int, evaluation: _StepSample, *, scen: Mapping[str, SlaReportValue],
        s_key: _SlaScales, b_joint: int, b_vram: int | None, b_lifecycle: int | None,
        life_ctx: int | None, verify_tokens: int | None, candidate_windows: _CapacityWindows,
    ) -> dict[str, SlaReportValue]:
        phase, context, scope = self.phase, self.context, self.scope
        q_tokens, emit_tokens = self.q_tokens, self.emit_tokens
        output_budget, decode_emit_tokens = self.output_budget, self.decode_emit_tokens
        sla_ms, unchunkable = self.sla_ms, self.unchunkable
        verdict, metrics = self.sla_metrics(s_key, b)
        sla_pass = verdict == "PASS"
        current_window, lifecycle_window = candidate_windows(int(b))
        capacity_pass = bool(
            b <= b_joint and current_window["fits"] and evaluation.fits_hbm
            and self.eval_at(s_key, b, context=self.tail_context).fits_hbm
            and lifecycle_window["fits"] and not unchunkable)
        return {
            "b": int(b), "step_ms": float(evaluation.step_ms),
            "step_basis": evaluation.step_basis,
            "input_boundary": {"phase": phase, "tokens": q_tokens, "context": context,
                               "sequences": int(b), "scope": scope,
                               "output_budget": output_budget,
                               "emitted_tokens_per_seq": emit_tokens,
                               "prefill_tokens_per_seq": q_tokens if phase == "prefill" else None,
                               "decode_context_tokens": life_ctx,
                               "decode_query_tokens": verify_tokens,
                               "decode_emitted_tokens_per_seq": (
                                   decode_emit_tokens if phase == "prefill" else emit_tokens)},
            "hardware": {"scenario_id": scen.get("id", "custom"),
                         "scales": dict(zip(_SCALE_KEYS, s_key, strict=True))},
            "plan": {"kind": "physical_kernel_plan", "selection": "canonical_origin"},
            "sla": {"metric": _SLA_METRICS[phase], "limit_ms": float(sla_ms), "pass": sla_pass,
                    "verdict": verdict},
            **metrics,
            "capacity": {"b_vram_max": int(b_joint), "b_vram_current": int(b_vram if b_vram is not None else b_joint),
                         "b_vram_lifecycle": int(b_lifecycle if b_lifecycle is not None else b_joint), "pass": bool(capacity_pass),
                         "supply_bytes": current_window["supply_bytes"],
                         "active_kv_bytes": current_window["active_kv_bytes"],
                         "retiring_kv_bytes": current_window["retiring_kv_bytes"],
                         "workspace_bytes": current_window["workspace_bytes"],
                         "peak_bytes": current_window["peak_bytes"],
                         "headroom_bytes": current_window["headroom_bytes"],
                         "lifecycle_headroom_bytes": lifecycle_window["headroom_bytes"]},
            "service_lifecycle": {
                "phase": "decode", "context_tokens": life_ctx,
                "query_tokens_per_sequence": verify_tokens,
                "emitted_tokens_per_sequence": (
                    decode_emit_tokens if phase == "prefill" else emit_tokens),
                "capacity": {
                    "supply_bytes": lifecycle_window["supply_bytes"],
                    "active_kv_bytes": lifecycle_window["active_kv_bytes"],
                    "retiring_kv_bytes": lifecycle_window["retiring_kv_bytes"],
                    "workspace_bytes": lifecycle_window["workspace_bytes"],
                    "peak_bytes": lifecycle_window["peak_bytes"],
                    "headroom_bytes": lifecycle_window["headroom_bytes"],
                    "fits": lifecycle_window["fits"],
                },
            },
            "feasible": bool(sla_pass and capacity_pass),
            "source": "canonical_origin_receipt",
            "network_mbu": evaluation.network_mbu, "network_cube_mfu": evaluation.network_cube_mfu,
            "network_vec_mfu": evaluation.network_vec_mfu, "network_link_util": evaluation.network_link_util,
            "network_roofline_efficiency": evaluation.network_roofline_efficiency,
            "bottleneck_shares": dict(evaluation.bottleneck_shares),
        }

    def _scenario_result(
        self, scen: Mapping[str, SlaReportValue], s_key: _SlaScales,
        current_caps: _SearchCaps, lifecycle_caps: _SearchCaps,
        life_ctx: int | None, verify_tokens: int | None, candidate_windows: _CapacityWindows,
        certification: SlaCertificationReceipt, latency_b: int,
    ) -> dict[str, SlaReportValue]:
        b_vram, b_vram_sync, b_vram_async = current_caps
        b_lifecycle, b_life_sync, b_life_async = lifecycle_caps
        b_joint = certification.b_vram_max
        b_sla, b_feas = certification.b_sla_max, certification.b_goodput_opt
        dp, phase = self.dp, self.phase
        q_tokens, emit_tokens = self.q_tokens, self.emit_tokens
        decode_emit_tokens = self.decode_emit_tokens
        def eval_at(b: int, *, context: int | None = None) -> _StepSample:
            return self.eval_at(s_key, b, context=context)

        def candidate_record(b: int, evaluation: _StepSample) -> dict[str, SlaReportValue]:
            return self._candidate_record(
                b, evaluation, scen=scen, s_key=s_key, b_joint=b_joint, b_vram=b_vram,
                b_lifecycle=b_lifecycle, life_ctx=life_ctx, verify_tokens=verify_tokens,
                candidate_windows=candidate_windows,
            )
        b1_fits = all(window["fits"] for window in candidate_windows(1))
        b1_verdict: SlaVerdict = "UNCONSTRAINED"
        b1_metrics: dict[str, float | None] = {
            "tpot_mean_ctx_ms": None, "tpot_tail_ctx_ms": None, "step_latency_ms": None,
        }
        b1_mean = None
        if b1_fits:
            b1_verdict, b1_metrics = self.sla_metrics(s_key, 1)
            b1_mean = self.analysis_cache.get(self._analysis_key(s_key, 1, None, None))
            b1_ref = b1_mean if b1_mean is not None else eval_at(1, context=self.tail_context)
        else:
            b1_ref = self._rejected_step("geometry_rejected" if self.unchunkable else "capacity_rejected")
        b1_ms = b1_ref.step_ms
        eval_sla = eval_at(b_sla) if b_sla else b1_ref
        feasible_ev = eval_at(b_feas) if b_feas else None
        feasible_candidate = candidate_record(b_feas, feasible_ev) if feasible_ev is not None else None
        if b1_verdict == "PASS":
            latency_b = max(1, latency_b)
        latency_candidate = candidate_record(latency_b, eval_at(latency_b)) if latency_b else None
        jointly_feasible = b_sla > 0
        if self.domain_cap < 1:
            feasibility_status = "domain_infeasible"
        elif certification.sla_verdict == "UNRESOLVED":
            feasibility_status = "unresolved"
        elif not b_joint:
            feasibility_status = "capacity_infeasible"
        elif jointly_feasible:
            feasibility_status = "feasible" if b_sla >= latency_b else "feasible_capacity_limited"
        elif latency_b:
            feasibility_status = "no_jointly_feasible_candidate_in_evaluated_domain"
        else:
            feasibility_status = "sla_infeasible_within_evaluated_domain"
        tps_sla = self.throughput(b_sla, eval_sla.step_ms)
        tps_feas = self.throughput(b_feas, feasible_ev.step_ms) if feasible_ev is not None else 0.0
        step_basis = eval_sla.step_basis
        if not b_sla and b1_fits:
            step_basis = ("canonical_origin_receipt_at_b1_reference" if b1_mean is not None
                          else "canonical_origin_receipt_at_b1_tail_reference")
        output_network = feasible_ev if feasible_ev is not None else eval_sla
        output_network_source = "feasible_candidate" if b_feas else "latency_candidate_not_feasible"
        selected_b = b_feas or b_sla or 1
        selected_current_window, selected_lifecycle_window = candidate_windows(selected_b)
        metrics = self.sla_metrics(s_key, selected_b)[1] if selected_b != 1 else b1_metrics
        search_complete = all(result.certified_exhaustive for result in certification.dimension_results)
        delta_vram = max(0, b_vram_sync - b_vram_async) if b_vram_sync is not None and b_vram_async is not None else None
        score = certification.goodput_tps_per_allocated_die
        return {
            "scenario_id": scen.get("id", "custom"), "label": scen.get("label", scen.get("id", "custom")), "scales": dict(zip(_SCALE_KEYS, s_key, strict=True)),
            "b_sla": b_sla, "b_vram_max": b_vram, "b_vram_max_joint": b_joint,
            "b_sla_max": b_sla, "b_prefix_max": certification.b_prefix_max,
            "b_goodput_opt": b_feas, "b_sla_certified_global": certification.b_sla_certified_global,
            "sla_metric": _SLA_METRICS[phase], "sla_verdict": certification.sla_verdict,
            "tail_status": certification.tail_status, "unresolved_intervals": certification.unresolved_intervals,
            "goodput_tps_per_allocated_die": score.value if score.status == "present" else None,
            **metrics,
            "b_vram_max_lifecycle_sync": b_life_sync, "b_vram_max_lifecycle_async": b_life_async,
            "b_vram_max_sync": b_vram_sync, "b_vram_max_async": b_vram_async,
            "prefill_tokens_per_seq": q_tokens if phase == "prefill" else None,
            "decode_emitted_tokens_per_seq": decode_emit_tokens if phase != "denoise_step" else None,
            "emitted_tokens_per_seq": emit_tokens,
            "capacity_window": project_json(selected_current_window),
            "lifecycle_capacity_window": project_json(selected_lifecycle_window),
            "joint_capacity": {
                "sequences": selected_b,
                "current_supply_bytes": selected_current_window["supply_bytes"],
                "current_active_kv_bytes": selected_current_window["active_kv_bytes"],
                "current_retiring_kv_bytes": selected_current_window["retiring_kv_bytes"],
                "current_workspace_bytes": selected_current_window["workspace_bytes"],
                "current_peak_bytes": selected_current_window["peak_bytes"],
                "current_headroom_bytes": selected_current_window["headroom_bytes"],
                "lifecycle_supply_bytes": selected_lifecycle_window["supply_bytes"],
                "lifecycle_active_kv_bytes": selected_lifecycle_window["active_kv_bytes"],
                "lifecycle_retiring_kv_bytes": selected_lifecycle_window["retiring_kv_bytes"],
                "lifecycle_workspace_bytes": selected_lifecycle_window["workspace_bytes"],
                "lifecycle_peak_bytes": selected_lifecycle_window["peak_bytes"],
                "lifecycle_headroom_bytes": selected_lifecycle_window["headroom_bytes"],
                "fits": bool(selected_b <= b_joint and selected_current_window["fits"]
                             and selected_lifecycle_window["fits"] and output_network.fits_hbm),
            },
            "delta_b_vram_from_disabling_async": delta_vram, "hbm_bound": bool(b_joint < latency_b),
            "b_feasible": b_feas, "domain_max_b": self.domain_cap, "domain_limit_reason": self.domain_reason,
            "sla_feasible": jointly_feasible, "latency_sla_feasible": bool(latency_b),
            "capacity_feasible": bool(b_joint), "jointly_feasible": jointly_feasible, "feasible": jointly_feasible,
            "feasibility_status": feasibility_status,
            "b_sla_lower_bound": b_sla, "b_sla_is_proven_max": certification.b_sla_certified_global,
            "latency_candidate": latency_candidate, "feasible_candidate": feasible_candidate,
            "search": {"method": "gallop_and_bisect" if self.monotone_ramp else "non_monotone_branch_and_bound",
                       "objective": "certify_sla_capacity_and_goodput",
                       "secant_warmup_probe": None,
                       "monotonicity_assumed": self.monotone_ramp,
                       "certified_optimal": search_complete,
                       "certified_upper_cutoff_b": self.domain_cap,
                       "non_monotonic_dispatch_detected": bool(b_sla > 1 and b1_verdict == "FAIL"),
                       "non_monotonic_dispatch_check": None if self.monotone_ramp else "non_monotone_branch_and_bound",
                       "bounded_dispatch_probes": [b for b in certification.evaluated_batches if b > 1],
                       "bounded_search_exhaustive": len(certification.evaluated_batches) == self.domain_cap,
                       "evaluated_candidates": sorted(certification.evaluated_batches),
                       "b_sla_is_proven_max": certification.b_sla_certified_global,
                       "dimension_results": [{
                           "objective": result.objective, "incumbent_b": result.incumbent_b,
                           "certified_exhaustive": result.certified_exhaustive, "proof_domain": result.proof_domain,
                           "unresolved_intervals": result.unresolved_intervals,
                       } for result in certification.dimension_results],
                       "candidate_step_source": "canonical_origin_receipt" if jointly_feasible else "none",
                       "lower_bound_can_prove_feasibility": False},
            "total_concurrency": b_sla * dp, "total_feasible_concurrency": b_feas * dp,
            "step_basis": step_basis, "step_is_lower_bound": False,
            "step_ms_at_b1": b1_ms,
            "tps_at_b1": self.throughput(1, b1_ms),
            "step_ms_at_sla": eval_sla.step_ms, "tps_at_sla": tps_sla,
            "target_step_tps_at_sla": tps_sla * q_tokens / emit_tokens,
            "step_ms_feasible": feasible_candidate["step_ms"] if jointly_feasible and feasible_candidate is not None else None,
            "tps_feasible": tps_feas,
            "feasible_network_mbu": feasible_candidate["network_mbu"] if jointly_feasible and feasible_candidate is not None else None,
            "feasible_network_cube_mfu": feasible_candidate["network_cube_mfu"] if jointly_feasible and feasible_candidate is not None else None,
            "feasible_network_vec_mfu": feasible_candidate["network_vec_mfu"] if jointly_feasible and feasible_candidate is not None else None,
            "feasible_network_link_util": feasible_candidate["network_link_util"] if jointly_feasible and feasible_candidate is not None else None,
            "feasible_network_roofline_efficiency": feasible_candidate["network_roofline_efficiency"] if jointly_feasible and feasible_candidate is not None else None,
            "feasible_bottleneck_shares": feasible_candidate["bottleneck_shares"] if jointly_feasible and feasible_candidate is not None else None,
            "network_source": output_network_source,
            "network_mbu": output_network.network_mbu, "network_mbu_at_sla": eval_sla.network_mbu,
            "network_cube_mfu": output_network.network_cube_mfu, "network_cube_mfu_at_sla": eval_sla.network_cube_mfu,
            "network_vec_mfu": output_network.network_vec_mfu, "network_vec_mfu_at_sla": eval_sla.network_vec_mfu,
            "network_link_util": output_network.network_link_util, "network_roofline_efficiency": output_network.network_roofline_efficiency,
            "bottleneck_shares": output_network.bottleneck_shares,
        }


solve_hardware_sla_throughput = solve_sla_sizing
