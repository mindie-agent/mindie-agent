# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent wall-time accounting, classification and evidence checks on Ascend CSVs."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import cast

import pytest
from mindie_agent.feature_design.alignment import project
from mindie_agent.feature_design.api import calibration_workorders, solve_envelope
from mindie_agent.feature_design.reconciliation import timeline
from mindie_agent.integrations.api import TraceWindow, reconcile_feature_trace, verify_feature_trace
from mindie_agent.profiler.reconcile.ingest import read_kernel_details

from .cases import FIXTURES, Record, dense_case, number, obj, records
from .trace_cases import CASES, capture


def _report(name: str) -> Record:
    return dict(reconcile_feature_trace(*capture(name)))


@pytest.mark.parametrize("name", CASES)
def test_fixture_intervals_and_category_partition(name: str) -> None:
    path, request, win = capture(name)
    report = reconcile_feature_trace(path, request, win)
    source = obj(report["source"])
    assert source["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    raw = read_kernel_details(path, rank_csvs=())
    events = records(report["events"])
    charges = records(report["charges"])
    categories = records(report["categories"])
    assert source["normalized_device_rows"] == len(events) > 0
    assert source["selected_rows"] == win.stop - win.start
    assert sorted(i for c in charges for i in cast(list[int], c["events"])) == list(
        range(len(events))
    )
    assert sorted(i for c in categories for i in cast(list[int], c["charges"])) == list(
        range(len(charges))
    )
    for event in events:
        row = raw[number(event["source_row"])]
        assert event["raw_interval_ns"] == list(row.interval_ns)
        assert (
            event["name"] == row.name
            and event["observed_ns"] == row.interval_ns[1] - row.interval_ns[0]
        )
    total = obj(report["end_to_end"])
    endpoints = sorted({number(row[k]) for row in events for k in ("start_ns", "end_ns")})
    union = sum(
        b - a
        for a, b in zip(endpoints[:-1], endpoints[1:], strict=True)
        if any(number(row["start_ns"]) <= a < b <= number(row["end_ns"]) for row in events)
    )
    assert total["busy_ns"] == sum(number(row["exposed_ns"]) for row in events) == union
    assert total["wall_ns"] == endpoints[-1] - endpoints[0]
    assert union + number(total["overlap_ns"]) == sum(number(row["observed_ns"]) for row in events)
    for key in (
        "implementation_fusion_tax_ns",
        "uncalibrated_hardware_degradation_ns",
        "remaining_busy_ns",
        "premise_deficit_ns",
    ):
        assert sum(number(c[key]) for c in categories) == total[key]
    assert union == sum(
        number(total[k])
        for k in (
            "implementation_fusion_tax_ns",
            "uncalibrated_hardware_degradation_ns",
            "remaining_busy_ns",
        )
    )
    assert total["wall_ns"] == union + number(total["host_launch_bubble_ns"]) + number(
        total["unobserved_ns"]
    )
    if win.scope == "excerpt":
        assert total["host_launch_bubble_ns"] == 0 and not report["window_alerts"]
    assert report["calibration"] == calibration_workorders([report, report])


def test_same_mla_row_falsifies_expansion_but_requires_gather_calibration_if_absorbed() -> None:
    a, b = _report("kimi_expand"), _report("kimi")
    assert a["source"] == b["source"] and a["events"] == b["events"]
    (x,) = records(a["charges"])
    (y,) = records(b["charges"])
    assert x["observed_ns"] == y["observed_ns"] == 23872
    assert obj(x["theory"])["optimistic_ns"] == 55058
    assert x["premise_falsification_alert"] and x["premise_deficit_ns"] == 31186
    assert "mla_weights_absorbed" in cast(list[str], x["hypotheses"])
    assert records(a["alerts"])[0]["priority"] == "high"
    assert not obj(a["calibration"])["workorders"]
    assert obj(y["theory"])["conservative_ns"] == 5203
    assert y["uncalibrated_hardware_degradation_ns"] == 18669
    (order,) = records(obj(b["calibration"])["workorders"])
    assert order["proposed_primitive_id"] == "P21_strided_sparse_gather_hbm"
    assert records(order["evidence"])[0]["source_row"] == 1


def test_fused_experts_charge_only_dispatch_routed_combine_and_preserve_24_groups() -> None:
    r = _report("fused_moe")
    (item,) = records(r["charges"])
    assert item["category"] == "fused_moe" and item["observed_ns"] == 9710666
    reference = cast(list[list[int]], obj(item["theory"])["jobs"])
    jobs = records(obj(obj(r["design"])["ledger"])["jobs"])
    assert [jobs[k]["op"] for k in reference[0]] == ["dispatch", "routed", "combine"]
    assert item["uncalibrated_hardware_degradation_ns"] == 9710666 - 4404062
    (p24,) = [o for o in records(obj(r["calibration"])["workorders"]) if o["priority"] == 0]
    assert p24["proposed_primitive_id"] == "P24_grouped_matmul_ragged_dispatch"
    grid = obj(p24["proposed_grid"])
    assert 24 in cast(list[int], grid["experts_per_rank"]) and [64, 5120] in cast(
        list[list[int]], grid["input_shapes"]
    )
    unsealed = _report("fused_unsealed")
    (missing,) = records(unsealed["charges"])
    assert missing["reason"] == "uncalibrated_lane"
    assert obj(missing["theory"])["uncalibrated_lanes"] == ["startup_ns"]
    assert missing["uncalibrated_hardware_degradation_ns"] == 0
    assert not any(o["priority"] == 0 for o in records(obj(unsealed["calibration"])["workorders"]))


def test_consecutive_layer_host_gaps_and_collective_wrapper_deduplication() -> None:
    report = _report("layer")
    total = obj(report["end_to_end"])
    assert total["wall_ns"] == 1632084 and total["host_launch_bubble_ns"] == 4893
    assert total["implementation_fusion_tax_ns"] == 86891 and total["unobserved_ns"] == 0
    assert len(records(report["events"])) == 30
    assert obj(report["source"])["selected_rows"] == 32
    charges = records(report["charges"])
    assert {x["category"] for x in charges} >= {
        "all_reduce",
        "linear",
        "projection",
        "output",
        "attention",
        "extra_copy",
        "vector",
    }
    all_reduce = [x for x in charges if x["category"] == "all_reduce"]
    assert [x["observed_ns"] for x in all_reduce] == [1278720, 39713]
    assert [x["uncalibrated_hardware_degradation_ns"] for x in all_reduce] == [1133201, 0]
    for item in charges:
        if item["reason"] == "unresolved_group_excess":
            assert item["uncalibrated_hardware_degradation_ns"] == 0
    orders = records(obj(report["calibration"])["workorders"])
    assert {str(x["proposed_primitive_id"])[:3] for x in orders} == {"P22", "P23"}
    (message,) = [o for o in orders if str(o["proposed_primitive_id"]).startswith("P23")]
    assert obj(message["proposed_grid"])["message_bytes"]
    assert number(records(message["evidence"])[0]["theoretical_fabric_bytes"]) > 0


def test_real_concurrent_records_share_busy_time_once() -> None:
    # Inspect the raw device union before profiler wrapper removal. No synthetic intervals.
    raw = read_kernel_details(
        FIXTURES / "kernel_inventory" / "a3_kernel_details.csv", rank_csvs=()
    )[30:32]
    assert len(raw) == 2 and raw[0].stream_id != raw[1].stream_id
    design = solve_envelope(dense_case())
    projection = project(design, records(design["plans"])[0], "prefill", 0, 1, 1)
    start, stop = raw[0].start_ns, raw[1].interval_ns[1]
    events = timeline(raw, projection, (start, stop))
    assert sum(s.exposed for s in events) == stop - start
    assert sum(s.end - s.start - s.exposed for s in events) == 69158
    assert all(s.gap == 0 for s in events)


def test_time_window_clip_is_not_a_physical_falsification() -> None:
    path, request, win = capture("kimi_expand")
    original = read_kernel_details(path, rank_csvs=())[win.start]
    start, stop = original.interval_ns
    clip = replace(win, unit="time_ns", start=start + 1, stop=stop - 2)
    result = reconcile_feature_trace(path, request, clip)
    (c,) = records(result["charges"])
    assert c["observed_ns"] == stop - start - 3 and c["reason"] == "clipped"
    assert not result["alerts"]
    assert obj(result["end_to_end"])["uncalibrated_hardware_degradation_ns"] == 0


def test_explicit_windows_reject_partial_step_and_out_of_bounds_claims() -> None:
    path, q, win = capture("layer")
    with pytest.raises(ValueError, match="exceeds"):
        reconcile_feature_trace(path, q, replace(win, stop=33))
    with pytest.raises(ValueError, match="no profiler"):
        reconcile_feature_trace(path, q, replace(win, unit="steps"))
    with pytest.raises(ValueError, match="device|no profiler"):
        reconcile_feature_trace(path, q, replace(win, device_id=1000))
    with pytest.raises(ValueError, match="layer"):
        TraceWindow("prefill", "rows", 0, 1, "layers")
    with pytest.raises(ValueError, match="half-open"):
        replace(win, stop=0)
    with pytest.raises(ValueError, match="plan"):
        reconcile_feature_trace(path, q, win, plan_id=4)


def test_capture_replay_checks_the_raw_source_prior_to_lean() -> None:
    path, q, win = capture("layer")
    r = reconcile_feature_trace(path, q, win)
    obj(r["source"])["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs"):
        verify_feature_trace(path, q, win, r)
