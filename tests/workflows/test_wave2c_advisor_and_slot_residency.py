# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise Track A workflow efficiency and MTP acceptance through real Sim cases."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import CodeType, FrameType

import pytest
from mindie_agent.integrations.sim_adapter import (
    analyze_sim_efficiency_4d,
    rank_sim_advisor_strategies,
)
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
from mindie_agent.sim.public.workflow_efficiency import (
    analyze_efficiency_4d,
    project_origin_efficiency_4d,
)
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest
from mindie_agent.workflows.model_advisor import _compact_sim_causal_ranking

pytestmark = pytest.mark.tier1
_A5 = "Ascend950DT_9582"


@contextmanager
def _record_calls(*codes: CodeType) -> Iterator[list[str]]:
    calls: list[str] = []
    watched = set(codes)

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code in watched:
            calls.append(frame.f_code.co_name)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize(("mode", "phase"), [("pd_prefill", "prefill"), ("pd_decode", "decode")])
def test_advisor_projects_efficiency_from_the_winning_step(mode: str, phase: str) -> None:
    with _record_calls(
        CanonicalOriginSpine.analyze_network_efficiency.__code__,
        analyze_efficiency_4d.__code__,
        project_origin_efficiency_4d.__code__,
    ) as calls:
        result = rank_sim_advisor_strategies(
            "qwen3-8b", sku=_A5, deployment_mode=mode, layers=1, num_devices=1,
            max_sequences_per_dp=1, prompt_tokens=64, output_tokens=8,
            tpot_slo_ms=50, ttft_slo_ms=100, jobs=1, render_launch=False,
            efficiency_options={"phase": phase},
        )

    assert calls == ["project_origin_efficiency_4d"]
    solve = result["solve"]
    assert solve["domain_outcome"] == "ok"
    winner = solve["bottleneck_roofline"]
    report = solve["efficiency_4d"]
    assert report["phase"] == phase
    assert report["roofline"]["realized_ms"] == pytest.approx(winner["step_ms"], abs=1e-6)
    assert report["efficiency_4d"]["compute_eff"] == pytest.approx(winner["roofline"]["cube_mfu"], abs=1e-6)
    assert report["accelerator_use"]["backend"] == report["engine_backend"]
    compact = _compact_sim_causal_ranking(
        result, deployment_mode=mode, solve_mode=solve["mode"], provenance=result["provenance"],
    )["efficiency_4d"]
    assert compact["step_ms"] == round(report["roofline"]["realized_ms"], 4)
    assert compact["roofline_efficiency"] == round(report["roofline"]["roofline_efficiency"], 4)
    assert compact["top_families"][0]["family"] == report["breakdown_by_family"][0]["family"]


def test_standalone_efficiency_projects_a_track_a_evaluation() -> None:
    case = parse_case(compose_case("qwen3-8b", _A5, layers=1))
    request = StepRequest("decode", context=64, scope="body")
    spine, _, _, plan = compile_origin_step(case, request)
    origin = evaluate_origin_step(spine, plan, request, ReplayOptions())

    with _record_calls(
        CanonicalOriginSpine.analyze_network_efficiency.__code__,
        compile_origin_step.__code__,
        evaluate_origin_step.__code__,
        project_origin_efficiency_4d.__code__,
    ) as calls:
        report = analyze_sim_efficiency_4d(case, phase="decode", context=64)

    assert calls == ["compile_origin_step", "evaluate_origin_step", "project_origin_efficiency_4d"]
    assert report == project_origin_efficiency_4d(origin, request)
    assert report["schema"] == "mindie-sim.efficiency-4d/1"
    assert report["roofline"]["realized_ms"] == pytest.approx(origin.summary.step_span_us / 1000, abs=1e-6)
    assert report["breakdown_by_bound"]["memory_bound"]["duration_ms"] == pytest.approx(
        origin.summary.exposed_hbm_us / 1000, abs=1e-6,
    )
    top = report["top_bottleneck_families"]
    assert len(top) == 3
    assert top[0]["exposed_ms"] == max(row["exposed_ms"] for row in report["breakdown_by_family"])


def test_advisor_efficiency_geometry_override_stays_on_track_a() -> None:
    with _record_calls(
        CanonicalOriginSpine.analyze_network_efficiency.__code__,
        analyze_efficiency_4d.__code__,
        evaluate_origin_step.__code__,
        project_origin_efficiency_4d.__code__,
    ) as calls:
        result = rank_sim_advisor_strategies(
            "qwen3-8b", sku=_A5, deployment_mode="pd_decode", layers=1, num_devices=1,
            max_sequences_per_dp=1, prompt_tokens=64, output_tokens=8, tpot_slo_ms=50,
            jobs=1, render_launch=False, efficiency_options={"phase": "decode", "context": 128},
        )

    assert calls == ["analyze_efficiency_4d", "evaluate_origin_step", "project_origin_efficiency_4d"]
    assert result["solve"]["domain_outcome"] == "ok"
    assert result["solve"]["efficiency_4d"]["phase"] == "decode"


def test_residency_resolves_catalog_mtp_acceptance_for_workspace() -> None:
    case = parse_case(compose_case(
        "deepseek-v3", "Ascend910_9392", layers=1, prompt_tokens=1, output_tokens=8,
        max_num_seqs=1, max_num_batched_tokens=8,
    ))
    unknown = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=EMPTY_SLOT))
    accepted = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=Slot.of(1.5)))

    assert Memory(unknown).workspace_tokens == 1
    assert Memory(accepted).workspace_tokens == 2


def test_decode_tpot_separates_verify_width_and_accepted_tokens() -> None:
    case = parse_case(compose_case(
        "deepseek-v3", "Ascend910_9392", layers=1, mtp_proposal_tokens=1, mtp_acceptance_length=1.5,
    ))
    unknown = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=EMPTY_SLOT))
    assert _resolve_speculative_tokens(
        case, output_budget=8, tokens_per_seq=2, emitted_tokens_per_seq=None,
    ) == (2, 1.5)
    assert _resolve_speculative_tokens(
        unknown, output_budget=8, tokens_per_seq=2, emitted_tokens_per_seq=None,
    ) == (2, None)
