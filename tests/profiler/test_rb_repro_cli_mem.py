# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regression coverage for RB-7 profiler evidence and selectors."""

from __future__ import annotations

import pytest
from mindie_agent.profiler.compare.compare import compare_profiles


def _summary(*, rank="rank0", aggregate=False, duration=3.0):
    return {
        "schema_version": "mindie-profile-summary/1",
        "scene": {"scene_source": "provided", "framework": "vllm", "phase": "decode",
                  "runtime": "CANN 8.2", "device": "Ascend A3", "model": "org/model-r1",
                  "shape": [1, 256], "dtype": "bf16", "input_signature": {"prompt_hash": "prompt-a"}},
        "aggregate_only": aggregate,
        "step_accounting": {"steady_steps": [] if aggregate else [7], "rank_scope": [rank],
                            "observed_event_span_ms_p50": None if aggregate else duration},
        "window_accounting": [{"rank_id": rank, "step": None if aggregate else 7,
                               "observed_event_span_ms": duration}],
    }


def test_whole_capture_uses_measured_rows_without_synthetic_steps_or_medians():
    baseline = _summary(rank="dev0_pid42_gen1", aggregate=True, duration=3)
    candidate = _summary(rank="dev0_pid53_gen1", aggregate=True, duration=4)
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["comparable"]
    assert result["applicability"]["scope"] == "whole_capture"
    assert result["applicability"]["compared_steps"] == []
    assert result["step_accounting"] is None
    assert result["whole_capture"]["by_rank"]["dev0"]["observed_event_span_ms"]["delta"] == 1
    assert baseline["window_accounting"][0]["step"] is None
    assert baseline["step_accounting"]["steady_steps"] == []
    candidate["window_accounting"].append(dict(candidate["window_accounting"][0]))
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["reasons"][0]["code"] == "whole_capture_rows_invalid"


def test_step_comparison_uses_real_step_coordinates_and_measured_distributions():
    baseline, candidate = _summary(), _summary()
    candidate["window_accounting"][0]["step"] = None
    assert not compare_profiles(baseline, candidate)["comparable"]
    candidate["window_accounting"][0]["step"] = 7
    del candidate["window_accounting"][0]["observed_event_span_ms"]
    assert not compare_profiles(baseline, candidate)["comparable"]
    mixed = compare_profiles(baseline, _summary(aggregate=True))
    assert mixed["reasons"][0]["code"] == "capture_scope_mismatch"


@pytest.mark.parametrize("generic", [None, "ascend_observed", "transformer_24L", "generic"])
@pytest.mark.parametrize("scope", [None, "ranks=1_steps=1", {"ranks": 1, "steps": 1}])
def test_auto_scene_requires_workload_identity(generic, scope):
    baseline, candidate = _summary(), _summary()
    for report in (baseline, candidate):
        report["scene"].pop("input_signature")
        report["scene"]["model"] = generic
        report["scene"]["shape"] = scope
        report["model_structure"] = {"layer_count": 24}
    result = compare_profiles(baseline, candidate, auto_scene=True)
    reasons = {item["code"] for item in result["reasons"]}
    assert {"auto_scene_model_missing", "auto_scene_shape_missing"} <= reasons
    assert result["matching"]["input"]["status"] == "unavailable"


def test_auto_scene_accepts_declared_model_and_workload_shape_with_binding():
    baseline, candidate = _summary(), _summary()
    for report in (baseline, candidate):
        report["scene"].pop("input_signature")
    result = compare_profiles(baseline, candidate, auto_scene=True)
    assert result["comparable"]
    assert result["matching"]["input"]["status"] == "model_shape_match"


def test_comparison_defaults_to_strict_identity_and_binding():
    baseline, candidate = _summary(), _summary()
    candidate["scene"].pop("input_signature")
    candidate["scene"].pop("runtime")
    strict = compare_profiles(baseline, candidate)
    assert not strict["comparable"]
    assert {"input_identity_incomplete", "run_binding_field_unavailable"} <= {
        item["code"] for item in strict["reasons"]
    }
    diagnostic = compare_profiles(baseline, candidate, require_input_identity=False, require_binding=False)
    assert diagnostic["status"] == "diagnostic_only"
    assert not diagnostic["comparable"]
    assert diagnostic["step_accounting"]["metrics"]["observed_event_span_ms_p50"]["status"] == "compared"


def test_c7_historical_host_gap_maps_to_one_canonical_metric():
    baseline, candidate = _summary(), _summary()
    baseline["step_accounting"]["host_gap_ms_p50"] = 1.0
    baseline["window_accounting"][0]["host_gap_ms"] = 1.0
    candidate["step_accounting"].update(device_uncovered_ms_p50=2.0, host_gap_ms_p50=99.0)
    candidate["window_accounting"][0].update(device_uncovered_ms=2.0, host_gap_ms=99.0)
    result = compare_profiles(baseline, candidate)
    metrics = result["step_accounting"]["metrics"]
    assert "host_gap_ms_p50" not in metrics
    assert metrics["device_uncovered_ms_p50"]["delta"] == 1.0
    assert "host_gap_ms_p50" in baseline["step_accounting"]
