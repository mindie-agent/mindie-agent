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
from mindie_agent.sim.agent import predict
from mindie_agent.sim.frontend import admit_and_compile_step, evaluate_compiled_step
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier1
_A5 = "Ascend950DT_9582"


def _compose_case(
    model: str,
    sku: str,
    *,
    layers: int | None = None,
    prompt_tokens: int = 128,
    output_tokens: int = 8,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    mtp_proposal_tokens: int | None = None,
    mtp_acceptance_length: float | None = None,
) -> Case:
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=1),
        speculation=SpeculationSpec(
            method="mtp" if mtp_proposal_tokens else UNSET,
            proposal_tokens=mtp_proposal_tokens if mtp_proposal_tokens is not None else UNSET,
            acceptance_length=mtp_acceptance_length if mtp_acceptance_length is not None else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
            max_num_batched_tokens=(
                max_num_batched_tokens if max_num_batched_tokens is not None else UNSET
            ),
        ),
        expert=ExpertOverrides(layers=layers if layers is not None else UNSET),
        admission_tier="counterfactual_hypothesis" if layers is not None else "structural_probe",
    )
    case, *_ = bridge_scenario_to_contracts(resolve_scenario(spec, enforce_production_admission=False))
    return case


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
        admit_and_compile_step.__code__,
        evaluate_compiled_step.__code__,
    ) as calls:
        result = rank_sim_advisor_strategies(
            "qwen3-8b", sku=_A5, deployment_mode=mode, layers=1, num_devices=1,
            max_sequences_per_dp=1, prompt_tokens=64, output_tokens=8,
            tpot_slo_ms=50, ttft_slo_ms=100, jobs=1, render_launch=False,
            efficiency_options={"phase": phase},
        )

    assert "admit_and_compile_step" in calls
    assert "evaluate_compiled_step" in calls
    solve = result["solve"]
    assert solve["feasible"] is True
    winner = solve["recommended_deployment"]
    report = solve["efficiency_4d"]
    assert report["schema"] == "mindie-sim.efficiency-4d/2"
    assert report["phase"] == phase
    assert report["span_ms"] > 0
    assert report["dominant_bottleneck"] == winner["dominant_bottleneck"]
    assert report["fits_hbm"] is True
    assert report["bottleneck_shares_pct"]


def test_standalone_efficiency_projects_a_track_a_evaluation() -> None:
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku=_A5, num_devices=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    resolved_step = resolve_step(resolve_scenario(spec), DecodeRequest(bs=1, ctx=64))
    pred = predict(resolved_step, mode="step")

    with _record_calls(
        admit_and_compile_step.__code__,
        evaluate_compiled_step.__code__,
    ) as calls:
        report = analyze_sim_efficiency_4d(spec, phase="decode", context=64)

    assert calls[0] == "admit_and_compile_step"
    assert "evaluate_compiled_step" in calls
    assert report["schema"] == "mindie-sim.efficiency-4d/2"
    assert report["phase"] == "decode"
    assert report["span_ms"] == pytest.approx(round(pred.span_ms, 6), abs=1e-6)
    assert report["dominant_bottleneck"] == pred.dominant_bottleneck.value
    assert report["spec_digest"] == pred.spec_digest
    assert report["resolved_digest"] == pred.resolved_digest
    assert report["realized_execution_sha256"] == pred.realized_execution_sha256
    assert report["fits_hbm"] is pred.memory.fits_hbm


def test_advisor_efficiency_geometry_override_stays_on_track_a() -> None:
    with _record_calls(
        admit_and_compile_step.__code__,
        evaluate_compiled_step.__code__,
    ) as calls:
        result = rank_sim_advisor_strategies(
            "qwen3-8b", sku=_A5, deployment_mode="pd_decode", layers=1, num_devices=1,
            max_sequences_per_dp=1, prompt_tokens=64, output_tokens=8, tpot_slo_ms=50,
            jobs=1, render_launch=False, efficiency_options={"phase": "decode", "context": 128},
        )

    assert "admit_and_compile_step" in calls
    assert "evaluate_compiled_step" in calls
    assert result["solve"]["feasible"] is True
    assert result["solve"]["efficiency_4d"]["phase"] == "decode"
    assert result["solve"]["efficiency_4d"]["span_ms"] > 0


def test_residency_resolves_catalog_mtp_acceptance_for_workspace() -> None:
    case = _compose_case(
        "deepseek-v3", "Ascend910_9392", layers=1, prompt_tokens=1, output_tokens=8,
        max_num_seqs=1, max_num_batched_tokens=8,
    )
    unknown = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=EMPTY_SLOT))
    accepted = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=Slot.of(1.5)))

    assert Memory(unknown).workspace_tokens == 1
    assert Memory(accepted).workspace_tokens == 2


def test_decode_tpot_separates_verify_width_and_accepted_tokens() -> None:
    case = _compose_case(
        "deepseek-v3", "Ascend910_9392", layers=1, mtp_proposal_tokens=1, mtp_acceptance_length=1.5,
    )
    case = replace(
        case,
        runtime=replace(
            case.runtime,
            speculative_input=replace(case.runtime.speculative_input, draft_accept_tokens=EMPTY_SLOT),
        ),
    )
    unknown = replace(case, runtime=replace(case.runtime, mtp_acceptance_length=EMPTY_SLOT))
    assert _resolve_speculative_tokens(
        case, output_budget=8, tokens_per_seq=2, emitted_tokens_per_seq=None,
    ) == (2, 1.5)
    assert _resolve_speculative_tokens(
        unknown, output_budget=8, tokens_per_seq=2, emitted_tokens_per_seq=None,
    ) == (2, None)
