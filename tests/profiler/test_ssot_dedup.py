# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression checks for canonical profiler helpers."""

import cProfile

import pytest
from mindie_agent.profiler.abi import hardware_presets, token_budget, token_budget_formula
from mindie_agent.profiler.analyze import accounting, anomaly_discovery
from mindie_agent.profiler.bench import profiles
from mindie_agent.profiler.sim_export import sim_bridge_catalog
from mindie_agent.profiler.sources import assets


def test_bench_profile_exports_share_the_canonical_loader():
    assert profiles.PROFILES_SCHEMA == assets.PROFILES_SCHEMA
    assert profiles.load_bench_profiles is assets.load_bench_profiles
    assert profiles.profile_section is assets.profile_section
    assert profiles.profile_section("units") is assets.load_bench_profiles()["units"]


def test_mcp_envelope_helpers_have_distinct_names_and_contracts():
    assert "fit_sample_rows_envelope" in token_budget_formula.__all__
    assert not hasattr(token_budget_formula, "bounded_mcp_envelope")
    payload = {"ok": 1, "id": "run-1", "optional": "x" * 100}
    assert token_budget.bounded_mcp_envelope(payload, limit=40, required=("id",)) == {
        "ok": 1,
        "id": "run-1",
    }

    samples = [{"value": 1}, {"value": "x" * 300}]
    result = token_budget_formula.fit_sample_rows_envelope({"ok": 1}, samples, total_rows=3)
    assert result["sample_rows"] == samples[:1]
    assert result["sample_rows_returned"] == 1
    assert result["rows_omitted"] == 2


def test_anomaly_interval_merge_validates_and_delegates():
    intervals = [[4, 5], [1.25, 2.5], [2.5, 3.75], [7, 7]]
    canonical = accounting.merge_intervals([(4.0, 5.0), (1.25, 2.5), (2.5, 3.75), (7.0, 7.0)])
    profiler = cProfile.Profile()
    assert profiler.runcall(anomaly_discovery.merge_intervals, intervals) == canonical == [(1.25, 3.75), (4.0, 5.0)]
    for invalid in ([1], [3, 2], [1, float("inf")]):
        with pytest.raises(ValueError):
            profiler.runcall(anomaly_discovery.merge_intervals, [invalid])
    (merge_stats,) = (entry for entry in profiler.getstats() if entry.code is accounting.merge_intervals.__code__)
    assert merge_stats.callcount == 1
    assert intervals == [[4, 5], [1.25, 2.5], [2.5, 3.75], [7, 7]]


def test_sim_catalog_delegates_to_hardware_presets():
    profiler = cProfile.Profile()
    skus = profiler.runcall(sim_bridge_catalog.supported_hardware_skus)
    assert skus == hardware_presets.supported_hardware_skus()
    assert skus
    (catalog_stats,) = (
        entry for entry in profiler.getstats() if entry.code is hardware_presets.supported_hardware_skus.__code__
    )
    assert catalog_stats.callcount == 1
