# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PD sweep geometry and finite-arrival regressions."""
from dataclasses import replace

import pytest
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec as ResolvedParallel
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    UNSET,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.sim.sweep.pd import (
    _ComposeSpec,
    _decode_ramp_selection,
    _deployment_admission_mode,
    _evaluate_case_step_via_frontend,
    _PDReplayTask,
    _prefill_prefix_split,
    _prefill_workspace_tokens,
    _prepare_pd_replay,
    _resolve_solve_candidate,
    _solve_candidate_optimization,
    _step_probe_cache_key,
    _vram_solve_cache_key,
    solve_optimal_deployment,
    sweep_pd_disaggregation_ratios,
)


def _compose_pd_case(
    model: str,
    sku: str,
    *,
    layers: int = 1,
    tp: int = 2,
    prompt_tokens: int = 32,
    output_tokens: int = 2,
    quant: str = "bf16",
    kv_cache_dtype: str = "bf16",
    role: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
):
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=tp),
        parallel=ParallelSpec(tp=tp, dp=1, ep=1, pp=1),
        opt=OptimizationSpec(quant=quant, kv_cache_dtype=kv_cache_dtype),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            concurrency=1,
            role=role,
            ttft_slo_ms=ttft_slo_ms if ttft_slo_ms is not None else UNSET,
            tpot_slo_ms=tpot_slo_ms if tpot_slo_ms is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )
    case = resolve_deployment(resolve_scenario(spec)).as_case()
    return case


@pytest.fixture(scope="module")
def pd_cases():
    return (
        _compose_pd_case("qwen3-32b", "Ascend910_9362", role="pd_prefill", ttft_slo_ms=100.0),
        _compose_pd_case("qwen3-32b", "Ascend910_9362", role="pd_decode", tpot_slo_ms=100.0),
    )


def test_prefill_uses_prefix_suffix_and_input_token_cap(pd_cases):
    prefill, _ = pd_cases
    request = replace(prefill.workload.requests[0], prefix_tokens=32)
    prefill = replace(prefill, workload=replace(prefill.workload, requests=(request,)))
    assert _prefill_prefix_split(prefill, 32) == (1, 31)
    runtime = replace(prefill.runtime, enable_chunked_prefill=True,
                      max_num_batched_tokens=32, max_num_input_tokens=Slot.of(8))
    assert _prefill_workspace_tokens(replace(prefill, runtime=runtime), 24) == 8


@pytest.mark.parametrize("hardware", [{}, {"sku": ""}, {"sku": 0}, {"name": "  "}])
def test_solver_requires_a_declared_hardware_identity(hardware):
    with pytest.raises(ModelingError, match="solve_hardware_sku_required"):
        solve_optimal_deployment(
            "qwen3-8b", hardware, deployment="colocated", num_devices=1, prompt_tokens=64,
            output_tokens=8, ttft_sla_ms=1000, tpot_sla_ms=100,
        )


@pytest.mark.parametrize(("options", "reason"), [
    ({"graph_capture_mode": "invalid_mode"}, "Unknown graph capture mode"),
    ({"feature_track": "invalid_track"}, "Unknown feature_track"),
    ({"quant": {"weight_format": "int8"}}, "Structured QuantSpec requires"),
    ({"quant": {"name": "w8a8", "typo": "int8"}}, "Unknown QuantSpec fields"),
])
def test_solver_rejects_unrecognized_optimization_declarations(options, reason):
    with pytest.raises(SimDiagnosticError, match=reason):
        _solve_candidate_optimization(**options)


def test_solver_keeps_structured_quantization_and_declared_capture_mode():
    recipe: dict[str, str | int] = {
        "name": "w8a8", "weight_format": "int8", "activation_format": "int8",
        "scale_format": "fp16", "scale_bytes": 2,
    }
    options = _solve_candidate_optimization(
        graph_capture_mode="decode_only_graph_capture", feature_track="proposed", quant=recipe,
    )
    assert options.graph_capture == "full_decode_only"
    assert options.feature_track == "proposed"
    assert options.quant is UNSET
    assert options.quant_spec is not UNSET
    assert options.quant_spec.name == "w8a8"
    assert options.quant_spec.scale_format == "fp16"
    assert (options.quant_spec.weight_format, options.quant_spec.activation_format) == ("int8", "int8")
    case = _compose_pd_case("qwen3-8b", "Ascend950DT_9582", tp=1)

    def candidate(quant):
        intent = SimulationSpec(
            model=case.model.name, hardware=HardwareTarget(sku=case.machine.sku),
            opt=_solve_candidate_optimization(quant=quant),
            workload=WorkloadSpec(prompt_tokens=64, output_tokens=2, max_num_seqs=1),
            admission_tier="structural_probe",
        )
        result = _resolve_solve_candidate(_ComposeSpec(case.model, intent), ResolvedParallel(), 0, "colocated")
        assert result.model.quantization == "w8a8"
        return result.model.quant.value

    bound = candidate(recipe)
    assert (bound.weight_format, bound.activation_format) == ("int8", "int8")
    assert (bound.scale_format, bound.scale_bytes) == ("fp16", 2)
    assert candidate({"name": "w8a8"}) == candidate("w8a8")
    assert case.model.quant.value.weight_format == "bf16"


@pytest.mark.parametrize("options", [
    {"multistream_overlap_shared_expert": 1}, {"engram_cpu_offload": "false"},
    {"va_recommended": "true"}, {"raw_eager": 0},
])
def test_solver_requires_typed_switches(options):
    with pytest.raises(ModelingError, match="solve_expected_boolean"):
        _solve_candidate_optimization(**options)


@pytest.mark.parametrize("width", [2, 4])
def test_pd_replication_preserves_fleet_width_and_transfer_channels(width):
    prefill, decode = (
        _compose_pd_case("qwen3-32b", "Ascend950DT_9582", tp=1, role=role)
        for role in ("pd_prefill", "pd_decode")
    )
    task = _prepare_pd_replay(_PDReplayTask(
        prefill, decode, 4, 3, 1, "direct_blocking_d2d", "prefill_commit", None,
        prefill.workload.requests, 100, 20, fleet_ranks_per_node=width,
    ))
    expected = tuple((rank, rank // width) for rank in range(4))
    assert task.placement.rank_nodes == expected
    assert tuple(rank_node for binding in task.bindings for rank_node in binding.rank_nodes) == expected
    assert task.prefill.machine.ranks_per_node == min(width, 3)
    assert task.placement.link.channel == ("d2d_inter_node" if width == 2 else "d2d_intra_node")
    assert task.placement.link.capacity_bytes_per_ms > 0


def test_probe_cache_keys_distinguish_bound_runtime_and_zero_capacity(pd_cases):
    prefill, _ = pd_cases
    step = StepRequest("prefill", 32, 0, scope="model", admission_mode=_deployment_admission_mode(prefill))
    # The public case encoder intentionally omits the provenance of the block size.
    runtime = prefill.runtime
    explicit = replace(prefill, runtime=replace(runtime, kv_block_size_defaulted=not runtime.kv_block_size_defaulted))
    key = _step_probe_cache_key(prefill, step)
    assert key == _step_probe_cache_key(replace(prefill), replace(step))
    assert key != _step_probe_cache_key(explicit, step)
    assert key != _step_probe_cache_key(prefill, replace(step, chunk_id=1))
    assert _vram_solve_cache_key(prefill, base_ws=32, decode_q=1, seq_len=34, cap_bound=None) != (
        _vram_solve_cache_key(prefill, base_ws=32, decode_q=1, seq_len=34, cap_bound=0)
    )


def test_single_pool_ramp_requires_one_typed_scenario(pd_cases):
    _, decode = pd_cases
    report = CanonicalOriginSpine.solve_sla_sizing(
        decode, sla_ms=100, context=32, output_budget=2, max_sequences_per_dp=1,
        scenarios=CanonicalOriginSpine.DEFAULT_SLA_SCENARIOS[:1], admission_mode=_deployment_admission_mode(decode),
        evaluate_step=_evaluate_case_step_via_frontend,
    )
    scenario, = report["scenarios"]
    selected = _decode_ramp_selection(report["scenarios"])
    assert selected.b_feasible == 1
    assert selected.step_ms.value == scenario["step_ms_feasible"]
    for invalid in ([], [scenario, scenario]):
        with pytest.raises(ModelingError, match="invalid_pd_sla_sizing_scenario_count"):
            _decode_ramp_selection(invalid)
    for invalid_row in (dict(scenario, b_feasible=True), dict(scenario, b_sla_certified_global=0)):
        with pytest.raises(ModelingError, match="invalid_pd_sla_sizing_scenario$"):
            _decode_ramp_selection([invalid_row])
    with pytest.raises(ModelingError, match="pd_feasible_ramp_without_step"):
        _decode_ramp_selection([dict(scenario, step_ms_feasible=None)])


@pytest.mark.case_timeout(150)
def test_pd_sweep_finite_arrivals_raise_latency_and_fail_tpot_sla(pd_cases):
    # Two decode steps per request distinguish first ITL from mean TPOT.
    options = dict(total_dies=4, prompt_tokens=32, output_tokens=3, max_sequences_per_dp=1,
                   ttft_sla_ms=100, tpot_sla_ms=20, kv_transfer_bw_gbps=25, arrival_scv=0)
    low, = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=20)["ratios"]
    assert "replay_request_count" in low, low.get("infeasible_reason")
    assert low["replay_max_queue_wait_ms"] == 0
    # Offer two requests per service interval of the faster stage. A fixed
    # RPS can be below capacity as the modeled operator mix changes.
    service_ms = min(low["effective_ttft_ms"], low["effective_tpot_ms"] * (options["output_tokens"] - 1))
    offered_rps = 2 * 1000 / service_ms
    high, = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=offered_rps)["ratios"]
    assert "replay_request_count" in high, high.get("infeasible_reason")
    assert high["replay_request_count"] == low["replay_request_count"] > 1
    assert high["replay_completed_requests"] == low["replay_completed_requests"] == low["replay_request_count"]
    assert high["observed_request_rps"] < offered_rps
    assert high["replay_max_queue_wait_ms"] > 0
    assert high["effective_ttft_ms"] > low["effective_ttft_ms"]
    assert high["first_decode_itl_ms"] > low["first_decode_itl_ms"]
    assert low["effective_tpot_ms"] < options["tpot_sla_ms"] < high["effective_tpot_ms"]
    assert low["sla_verdict"] == "PASS"
    assert high["sla_verdict"] == "FAIL"
    assert low["goodput_cluster_tps"] > 0
    assert high["goodput_cluster_tps"] == 0


def test_kv_handoff_transfers_valid_rows_and_reserves_physical_tail_pages():
    case = _compose_pd_case("deepseek-v3.2", "Ascend950DT_9582", layers=1, tp=1, kv_cache_dtype="bf16")
    page_tokens = case.runtime.kv_block_size
    tokens = 6 * page_tokens + 1
    memory = Memory(case)
    plan = compute_pd_handoff_plan(case, case, tokens=tokens, prefill_memory=memory, decode_memory=memory)
    mla, = (transfer for transfer in plan["transfers"] if transfer.component == "mla_kv")
    assert mla.destination_token_span == (0, tokens)
    assert mla.transport_bytes == mla.payload_bytes == tokens * 1152
    allocation, = memory.cache_allocation(tokens)["components"]
    assert allocation["valid"]["mla_kv"]["total"] == mla.payload_bytes
    assert allocation["allocated"]["mla_kv"]["total"] == 7 * page_tokens * 1152
