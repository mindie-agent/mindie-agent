# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Behavioral coverage for the typed network prediction boundaries."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _support.memory_cases import budget_memory, case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.network.capacity_window import (
    _vram_max_sequences_per_dp,
    capacity_window,
)
from mindie_agent.sim.prediction.network.metrics import serving_boundaries, summarize
from mindie_agent.sim.prediction.network.peaks import (
    DirectedTransportService,
    analyze_operator_row,
    extract_hardware_peaks,
    occurrence_transport_bound_ms,
    required_speculative_tokens,
    scale_case_hardware,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.sla import (
    DEFAULT_SLA_SCENARIOS,
    _cohort_hw_signature,
    _distinct_eval_cohorts,
)
from mindie_agent.sim.prediction.network.unmodeled_gate import (
    ONBOARDING_SCHEMA,
    assert_report_supported,
    assert_timing_supported,
    collect_blockers,
)
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.model import RequestSpec, SloSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import (
    OperatorSequenceRow,
    OpOccurrence,
    StepEvaluation,
    StepRequest,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def test_capacity_search_agrees_with_rank_window_admission() -> None:
    memory = budget_memory(2200)
    sizing = {"context": 4, "tokens_per_seq": 1, "output_budget": 3, "async_scheduling": False}
    windows = [
        capacity_window(memory.case, sequences=batch, **sizing)
        for batch in range(1, memory.case.runtime.max_num_batched_tokens + 1)
    ]
    expected = max(window["sequences"] for window in windows if window["fits"])
    assert 0 < expected < len(windows)
    assert _vram_max_sequences_per_dp(memory.case, **sizing) == expected
    for window in windows:
        rank, = window["stage_rank"]
        assert rank["peak_kv_bytes"] == window["peak_bytes"]
        assert rank["headroom_bytes"] == pytest.approx(rank["supply_bytes"] - rank["peak_kv_bytes"])
        assert window["fits"] == (rank["headroom_bytes"] >= 0)


def test_hardware_scales_and_serialized_operator_work() -> None:
    parsed = parse_case(case(tp=2))
    base = extract_hardware_peaks(parsed)
    scaled_case = scale_case_hardware(parsed, hbm_bw_scale=2.0, vector_ops_scale=3.0, link_bw_scale=2.0)
    scaled = extract_hardware_peaks(scaled_case)
    assert scaled["hbm_peak_bytes_per_s"] == 2 * base["hbm_peak_bytes_per_s"]
    assert scaled["vector_peak_ops_per_s"] == 3 * base["vector_peak_ops_per_s"]
    assert scaled["link_peak_bytes_per_s"] == 2 * base["link_peak_bytes_per_s"]
    assert scaled["compute_peaks"] == base["compute_peaks"]

    shape = (4,)
    op = OpSpec("v", "vector", "decode", 0, 0, (), shape, shape, shape, shape,
                vector_ops=3_000_000.0, dtype="bf16")
    row = analyze_operator_row({"operator": op.to_dict(), "duration_ms": 2.0}, scaled_case, peaks=scaled)
    assert row["op_id"] == op.op_id
    assert row["local_shape"] == shape
    assert row["t_vec_ideal_ms"] == pytest.approx(1.0)
    assert row["vec_mfu"] == pytest.approx(0.5)
    assert DirectedTransportService(EMPTY_SLOT).bound_ms(op, 0) == EMPTY_SLOT
    assert required_speculative_tokens(parsed, tokens_per_seq=None, emitted_tokens_per_seq=None) == (1, 1.0)


def test_transport_receipt_deduplicates_shared_source_views() -> None:
    link = "port:fabric:tx:0"
    receipt = {
        "invocation_id": "collective-1",
        "total_wire_bytes": 1000.0,
        "resources": {link: {"wire_bytes": 1000.0, "physical_capacity_bytes_per_ms": 500.0}},
        "source_resource_demands": [
            {"source_rank": 0, "resource": link, "wire_bytes": 1000.0,
             "physical_capacity_bytes_per_ms": 500.0},
        ],
    }
    assert occurrence_transport_bound_ms({"receipt": receipt}) == (2.0, 1000.0, link, {link: 2.0})

    first = OpOccurrence.from_rank_key((0, 0, 0, "allreduce"))
    second = OpOccurrence.from_rank_key((0, 0, 1, "allreduce"))
    event = Metric.unobserved()
    head = OperatorSequenceRow(
        first, 0, "allreduce", "", (), "main", (4,), "bf16", (), event, event, event,
        transport_obligations=Slot.of(receipt),
    )
    tail = replace(head, occurrence=second, ordinal=1, predecessors=(first,))
    step = StepEvaluation(
        "transport", StepRequest("decode", 1, 4, 1, "body", admission_mode=_PROBE), "mainline", 4.0, (head, tail), (),
    )
    bound = step_transport_bound_ms(step)
    assert bound["occurrence_bounds_ms"] == {first: 2.0, second: 2.0}
    assert bound["resource_service_ms"] == {link: 2.0}
    assert bound["bound_ms"] == bound["dep_path_ms"] == 4.0


def test_sla_report_preserves_capacity_and_baseline_metrics() -> None:
    from mindie_agent.sim import api

    parsed = api.compose_case("qwen3-32b", "a3", options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 1, "prompt_tokens": 16, "output_tokens": 2,
    })
    assert _distinct_eval_cohorts(parsed) == ((0,),)
    scaled = scale_case_hardware(parsed, hbm_bw_scale=2.0)
    assert _cohort_hw_signature(parsed, (0,)) != _cohort_hw_signature(scaled, (0,))
    report = CanonicalOriginSpine.solve_sla_sizing(
        parsed, admission_mode=_PROBE, sla_ms=100.0, context=16, max_sequences_per_dp=1, output_budget=2,
        scenarios=DEFAULT_SLA_SCENARIOS[:1], fast_span_probes=False,
    )
    baseline, = report["scenarios"]
    assert baseline["scenario_id"] == "baseline"
    assert baseline["b_sla"] == baseline["b_feasible"] == 1
    assert baseline["tps_gain_vs_baseline"] == 1.0
    assert baseline["capacity_window"]["fits"] is True
    assert baseline["search"]["certified_optimal"] is True


def test_serving_boundary_metrics_exempt_missing_one_token_intervals() -> None:
    single = Progress(
        RequestSpec("single", 0.0, 4, 1), generated=1,
        first_token_ms=2.0, last_token_ms=2.0, finish_ms=2.0,
    )
    unserved = Progress(RequestSpec("unserved", 1.0, 4, 2))
    single.host_result.record(1, 3.0)
    single.client_delivery.record(1, 5.0)

    slo = SloSpec(ttft_ms=Slot.of(4.0), tpot_ms=Slot.of(1.0), itl_ms=Slot.of(1.0))
    rows, reports = serving_boundaries([single, unserved], slo, host_results=True, client_delivery=True)
    assert reports["device_token_commit"]["slo"]["passing_fraction"] == 0.5
    assert reports["host_result_ready"]["slo"]["passing_requests"] == 1
    assert reports["client_delivery"]["slo"]["failures"]["single"] == ["ttft_ms"]
    assert rows[0]["boundaries"]["host_result_ready"]["ttft_ms"] == 3.0
    assert summarize(rows, slo, now_ms=10.0)["output_tps"] == 100.0


def test_unmodeled_report_and_declaration_publish_same_onboarding_schema() -> None:
    declaration = {"layer_plans": [{"index": 2, "architecture": "example_core", "attention": "projection_only"}]}
    op = {
        "op_id": "attention:2", "layer": 2, "family": "attention", "recipe": "unmodeled_attention_core",
        "metadata": [("architecture", "example_core"), ("attention_kind", "projection_only")],
    }
    blocker, = collect_blockers(declaration, (op,))
    assert blocker["op_ids"] == ("attention:2",)
    assert blocker["recipes"] == ("unmodeled_attention_core",)
    with pytest.raises(UnmodeledCapabilityError) as declared:
        assert_timing_supported(declaration, (op,), entry="solve_sla_sizing")
    with pytest.raises(UnmodeledCapabilityError) as reported:
        assert_report_supported({"timeline": [{"operator": op}]}, entry="operator_costs")

    hint = declared.value.onboarding_hint
    assert hint == reported.value.onboarding_hint
    assert hint["schema"] == ONBOARDING_SCHEMA
    assert hint["observed_abi_summary"]["op_ids"] == ["attention:2"]
    assert_timing_supported({"layer_plans": [{"index": 0, "attention": "gqa"}]}, entry="predict")
