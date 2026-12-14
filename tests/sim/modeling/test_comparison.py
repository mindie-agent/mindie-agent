# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Exercise the public decision surface against independent physical replays."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim import compare_modeling
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.comparison import WorkClass
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest

pytestmark = pytest.mark.tier0
_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


def _case(batch: int, *, mode: int = 0, capture: str = "full") -> Case:
    return compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _MODE, "layers": 1, "tp": 1, "dp": 2, "ep": 2, "quant": "w8a8_mxfp8",
        "concurrency": 2 * batch, "prompt_tokens": 4096, "output_tokens": 128,
        "runtime_stack": "vllm_ascend", "moe_comm_mode": "dynamic",
        "installed_providers": ["cann_ops_transformer"], "enable_fused_mc2": mode,
        "multistream_overlap_shared_expert": False, "graph_capture_mode": capture,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })


def _request(batch: int) -> StepRequest:
    return StepRequest("decode", tokens=1, sequences=(batch, batch), context=4096, scope="model", admission_mode=_MODE)


@pytest.mark.case_timeout(60)  # Six independent full graph replays including the two reference arms.
@pytest.mark.parametrize("batch", [1, 16])
def test_replay_increments_are_direct_differences_of_identical_local_controls(batch: int) -> None:
    case, mega = _case(batch), _case(batch, mode=2)
    request = _request(batch)
    result = compare_modeling(
        case, request, alternatives=(("mega", mega),), target_reduction_pct=10, local_trials=True,
    )
    ref = result.baseline
    trials = {row.step.name: row for row in result.trials}
    native, local, both = trials["mega"], trials["baseline+retile_mn"], trials["mega+retile_mn"]
    for arm, summary in ((case, ref), (mega, native.step)):
        direct = evaluate_step(arm, request)
        assert summary.span_ns == direct.evaluated_origin.summary.step_span_ns
        assert summary.physical_plan_sha256 == direct.physical_plan.physical_plan_sha256
        assert summary.table_sku == _A5 and (summary.calibrated, summary.primitives) == (20, 20)
        sealed = load_primitives(_A5)
        assert summary.table_sha256 == sealed.envelope_sha256
        assert summary.effective_table_sha256 == sealed.canonical_envelope_sha256()
        assert sum(n for _, n in summary.by_resource_ns) == summary.span_ns
        assert sum(h.critical_ns for h in summary.hotspots) + summary.unattributed_ns == summary.span_ns
    # Each of two ranks issues separate dispatch and combine at level 0.
    # Level 2 replaces the pair with one dispatch/FFN/combine per rank.
    assert ref.mc2_modes == ((0, 4),) and native.step.mc2_modes == ((2, 2),)
    assert native.step.changed_occurrences > 0
    assert any(h.work_class == WorkClass.TRANSPORT for h in ref.hotspots)
    assert all(h.hccl_bytes == 0 for h in ref.hotspots if h.work_class == WorkClass.VECTOR)
    assert local.step.physical_plan_sha256 != ref.physical_plan_sha256
    assert local.local.value.substitution_sha256 == both.local.value.substitution_sha256
    increment = both.incremental_after_local.value
    assert increment.gain_ns == local.step.span_ns - both.step.span_ns
    if local.step.resident.present and both.step.resident.present:
        left, right = local.step.resident.value, both.step.resident.value
        assert left.pairs == right.pairs
        assert increment.gain_with_residency_ns.value == left.after_ns - right.after_ns
    assert result.target_ns == ref.span_ns * 9 // 10
    assert all(item.screen_only and not item.net_gain_ns.present for item in result.screens)
    for row in result.trials:
        assert row.decision.net_gain_ns.value == ref.span_ns - row.step.span_ns
        assert row.decision.hard_lower_ns.value_or(0) <= row.step.span_ns
        assert row.decision.fixed_environment_lower_ns.value_or(0) <= row.step.span_ns
        if row.step.span_ns <= result.target_ns:
            assert not row.decision.prunable and not row.decision.conditionally_prunable
    wrong = replace(both, local=Slot.of(replace(both.local.value, substitution_sha256="f" * 64)))
    with pytest.raises(ModelingError, match="unmatched_local_intervention"):
        replace(result, trials=tuple(wrong if t is both else t for t in result.trials))


def test_zero_change_and_slowdown_survive_screening() -> None:
    ref = _case(1)
    result = compare_modeling(
        ref, _request(1), alternatives=(("control", ref), ("eager", _case(1, capture="none"))),
        local_fusion=False, target_reduction_pct=20,
    )
    same, alternate = result.trials
    assert same.step.changed_occurrences == 0 and same.decision.net_gain_ns.value == 0
    assert not result.baseline.resident.present and not same.incremental_after_residency_ns.present
    assert alternate.step.captures != result.baseline.captures and alternate.step.changed_occurrences
    assert alternate.decision.net_gain_ns.value < 0
    assert alternate.decision.target_margin_ns.value == result.target_ns - alternate.step.span_ns
    assert alternate.decision.break_even_ns.value < 0


def test_comparison_rejects_changed_requests_duplicate_names_and_partial_replay() -> None:
    ref, request = _case(1), _request(1)
    with pytest.raises(ModelingError, match="changed_workload_or_stack"):
        compare_modeling(ref, request, alternatives=(("different", _case(16)),), target_reduction_pct=10)
    with pytest.raises(ModelingError, match="ambiguous_trial"):
        compare_modeling(ref, request, alternatives=(("baseline", ref),), target_reduction_pct=10)
    with pytest.raises(ModelingError, match="complete_step"):
        compare_modeling(ref, request, target_reduction_pct=10, replay=ReplayOptions(event_limit=10))
    for target in (0, 100, True):
        with pytest.raises(ModelingError, match="invalid_target_reduction"):
            compare_modeling(ref, request, target_reduction_pct=target)
