# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check measured and explicitly missing services against real SKU tables and plans."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import ceil, floor
from pathlib import Path
from typing import cast

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design.api import (
    calibration_workorders,
    envelope,
    primitive_metrics,
    quantile_envelope,
    solve,
    solve_envelope,
    solve_summary,
    workorders_markdown,
)
from mindie_agent.feature_design.tails import TIERS
from mindie_agent.feature_design.uncertainty import parse_scenarios

from .cases import (
    A3,
    A3B,
    A5,
    PR,
    SKUS,
    Record,
    cast_case,
    dense_case,
    mixed_case,
    number,
    obj,
    records,
    timing,
)


@pytest.mark.parametrize("sku", SKUS)
def test_all_modes_and_all_primitive_metrics_survive_the_adapter(sku: str) -> None:
    data = primitive_metrics(sku)
    assert {x.primitive[:3] for x in data} == {f"P{i:02}" for i in range(1, 21)}
    assert len(data) == len({x.key for x in data})
    hard = envelope(sku)
    table = quantile_envelope(sku)
    assert table.sku == hard.sku and table.sha256 == hard.sha256
    assert {x.source.metric for x in table.lanes if x.name.startswith("cube.")} == {
        lane.mode for lane in hard.lanes
    }
    for b in table.lanes:
        source = b.source
        assert source in data
        if not source.complete:
            assert b.conservative is b.median is None and b.name in table.uncalibrated_lanes
            continue
        assert source.status == "calibrated" and source.cv_pct is not None and source.n_samples > 0
        q = dict(source.quantiles)
        assert 0 <= q["p05"] <= q["p50"] <= q["p95"] <= q["p99"]
        if source.latency:
            assert (b.optimistic, b.median, b.conservative) == (
                floor(source.capacity),
                ceil(q["p50"]),
                ceil(q["p95"]),
            )
        else:
            assert (b.optimistic, b.median, b.conservative) == (
                round(source.capacity * b.scale),
                floor(q["p50"] * b.scale),
                floor(q["p05"] * b.scale),
            )


def test_physical_9362_and_separate_fixed_delays() -> None:
    lanes = {b.name: b for b in quantile_envelope(A3, overlay="base").lanes}
    assert lanes["hbm"].optimistic == 1_600_000_000_000
    assert lanes["hbm"].conservative == 1_474_717_260_307
    assert lanes["fabric"].optimistic == 196_000_000_000
    assert dict(lanes["fabric"].source.quantiles)["p05"] == Fraction("109961990839.16306")
    assert lanes["cast"].optimistic == 40 * 633_600_000_000
    assert dict(lanes["cast"].source.quantiles)["p05"] == Fraction("387328583783.5466")
    assert lanes["startup_ns"].source.status == "high_cv_unsealed"
    assert lanes["startup_ns"].median is None and lanes["eager_d2h_sync_ns"].conservative is None
    measured = {b.name: b for b in quantile_envelope(A3B, "p50", "p99").lanes}
    assert measured["fabric"].median == measured["fabric"].conservative
    assert measured["startup_ns"].conservative == 125983
    assert measured["eager_d2h_sync_ns"].conservative == 23058
    assert dict(measured["ingress"].source.quantiles).keys() == {"p50"}
    assert measured["ingress"].median is None


@pytest.mark.parametrize("sku", [PR, SKUS[-1]])
def test_unmeasured_lanes_are_open_without_imputed_times(sku: str) -> None:
    request = dense_case(sku)
    raw = solve_envelope(request)
    assert all(not m.complete for m in primitive_metrics(sku))
    (p,) = records(raw["plans"])
    assert p["can"] == "open" and "hbm" in cast(list[str], p["uncalibrated_lanes"])
    for tier in TIERS[1:]:
        point = obj(obj(p["points"])[tier])
        assert point["timing"] is None
        assert obj(point["conditional_at_missing_floors"])["fits"]
    (reject,) = records(solve_envelope(request | {"slo": dict(ttft_ns=1, tpot_ns=1)})["plans"])
    assert reject["can"] == "excluded"
    assert reject["physical_violation_probability"] == [1, 1]


def test_floor_median_and_tail_have_exact_acceptance_boundaries() -> None:
    request = dense_case()
    before = solve(request)
    assert before["schema"] == "feature-design/2"
    priced = solve_envelope(request)
    (row,) = records(priced["plans"])
    assert not row["uncalibrated_lanes"]
    durations = [timing(row, level)["prefill_ns"] for level in TIERS]
    assert durations == [20972, 22616, 22756]
    assert obj(records(before["plans"])[0]["prefill"])["time_ns"] == durations[0]
    for limit, status in [
        (20971, "excluded"),
        (20972, "quantile_sensitive"),
        (22755, "quantile_sensitive"),
        (22756, "robust_witness"),
    ]:
        (x,) = records(solve_envelope(request | {"slo": dict(ttft_ns=limit, tpot_ns=1)})["plans"])
        assert x["can"] == status
        assert (x["physical_violation_probability"] == [1, 1]) == (status == "excluded")


def test_worth_and_must_separate_the_optimistic_and_robust_choices() -> None:
    report = solve(cast_case())
    decision = obj(report["joint"])
    plans = records(report["plans"])
    assert [p["can"] for p in plans] == ["robust_witness", "quantile_sensitive", "open", "open"]
    assert obj(decision["worth"]) == {"pareto": [0], "optimistic_pareto": [3]}
    must = obj(decision["must"])
    assert "quantization" not in obj(must["forced_mechanisms"])
    assert obj(obj(must["for_robust"])["forced_mechanisms"])["quantization"] == "W8A8_DYNAMIC"
    assert [timing(plans[1], tier)["decode_ns"] for tier in TIERS] == [4340319, 6697298, 6731948]
    thresholds = obj(plans[1]["thresholds"])
    (lane,) = records(thresholds["single_lane"])
    assert lane["lane"] == "cast" and lane["threshold"] == 1461811971770
    assert lane["percent_of_peak"] == [146181197177, 1900800000]
    assert thresholds["joint_recovery_per_mille"] == 397
    assert plans[2]["uncalibrated_lanes"] == ["startup_ns"]
    (latency,) = records(obj(plans[2]["thresholds"])["single_lane"])
    assert latency["direction"] == "at_most_ns" and latency["threshold"] == 21102
    complete = solve(cast_case(active=40))
    assert obj(obj(complete["joint"])["worth"])["pareto"] == [1]


@pytest.mark.parametrize("request_name", ["cast", "routing", "excluded"])
def test_summary_reduction_preserves_the_proof_domain_and_selected_point(request_name: str) -> None:
    q = {
        "cast": cast_case(),
        "routing": mixed_case(),
        "excluded": cast_case() | dict(slo=dict(ttft_ns=1, tpot_ns=1)),
    }[request_name]
    full = solve(q)
    with ThreadPoolExecutor(max_workers=2) as pool:
        summary = solve_summary(q, executor=pool)
    assert summary == solve_summary(q)
    assert summary["schema"] == "feature-design/summary/3"
    assert all(summary[k] == value for k, value in obj(full["joint"]).items())
    picked = obj(summary["selected"])
    if request_name == "excluded":
        assert not picked
    else:
        before = records(full["plans"])[number(picked["plan"])]
        (after,) = records(obj(picked["report"])["plans"])
        assert after["can"] == before["can"] and after["features"] == before["features"]
        assert all(timing(before, tier) == timing(after, tier) for tier in TIERS)


def test_risk_split_uses_exact_fractions_and_exposes_mtp_gain_thresholds() -> None:
    q = mixed_case()
    s = parse_scenarios(q | dict(envelope=dict(tail_risk="1e-3")))
    assert s.acceptance and s.routing and s.acceptance.risk == s.routing.risk == Fraction(1, 2000)
    assert s.risk == parse_scenarios(q | dict(envelope=dict(tail_risk_per_mille=1))).risk
    assert s.risk == parse_scenarios(q | dict(envelope=dict(tail_risk=0.001))).risk
    r = solve(q)
    assert obj(r["distribution"])["reusable_prefix_tokens"] == [5734, 3276, 819]
    tails = records(obj(r["ledger"])["rank_tails"])
    assert tails and all(obj(t["bound"])["risk"] == [1, 200 * number(t["events"])] for t in tails)
    (p,) = records(r["plans"])
    assert p["can"] == "quantile_sensitive" and p["missing"] == []
    mtp = records(obj(p["thresholds"])["mtp"])
    assert [x["minimum_per_mille"] for x in mtp] == [141, 64, 354]
    assert [x["minimum_slo_per_mille"] for x in mtp] == [0, 1001, 1001]


def test_chunked_prefix_bounds_include_interior_integer_points() -> None:
    q = mixed_case()
    q["features"] = dict(reuse=[True], chunk=[512])
    work = dict(batch=4, input_tokens=4103, output_tokens=3, query_tile=64)
    q["workload"] = work | dict(prefix_hit_per_mille=[742, 757], sparse_union_per_mille=[0, 1000])
    (plan,) = records(solve(q)["plans"])
    lo = number(timing(plan, "optimistic")["prefill_ns"])
    hi = number(timing(plan, "conservative")["prefill_ns"])
    for hit in range(742, 758):
        for union in (0, 1000):
            fixed = work | dict(prefix_hit_per_mille=hit, sparse_union_per_mille=union)
            (point,) = records(solve_envelope(q | {"workload": fixed})["plans"])
            assert all(lo <= number(timing(point, tier)["prefill_ns"]) <= hi for tier in TIERS)


@pytest.mark.parametrize(
    "config",
    [
        {"tail_risk": "1/0"},
        {"tail_risk_per_mille": True},
        {"tail_risk_per_mille": 1000},
        {"tail_risk": "1/100", "tail_risk_per_mille": 1},
        {"rate_quantile": "p95"},
        {"latency_quantile": "p05"},
        {"active_cast_aivs": 0},
        {"active_cast_aivs": 41},
        {"active_cast_aivs": True},
        {"other": 1},
    ],
)
def test_invalid_service_or_risk_does_not_silently_downgrade(config: Record) -> None:
    with pytest.raises(ValueError):
        solve(dense_case() | {"envelope": config})


@pytest.mark.parametrize(
    "patch",
    [
        {"prefix_hit_per_mille": [0, 1001]},
        {"sparse_union_per_mille": [20, 10]},
        {"accepted_per_mille": [False, 900]},
        {"acceptance_per_mille": [100, 900]},
        {"routing": {"model": "hotspot"}},
        {"routing": {"model": "uniform", "hot_per_mille": 1}},
        {"hot_jobs": 1},
        {"reusable_prefix": 1},
        {"routing": {"model": "unknown"}},
    ],
)
def test_inconsistent_laws_are_rejected(patch: Record) -> None:
    q = mixed_case()
    with pytest.raises(ValueError):
        solve(q | {"workload": obj(q["workload"]) | patch})


def test_custom_peak_cannot_borrow_a_distribution() -> None:
    q = dense_case()
    with pytest.raises(ValueError, match="peak"):
        solve_envelope(q | dict(hardware=dict(sku=A3, devices=1, hbm_bytes_per_s=1000)))
    with pytest.raises(ValueError, match="budget"):
        solve_envelope(q | dict(hardware=dict(sku=A3, devices=1, hbm_bytes=10**15)))


def test_deduplication_and_decision_links_preserve_per_unit_boundary() -> None:
    r = solve(cast_case())
    first = calibration_workorders([r], inventory_skus=SKUS)
    second = calibration_workorders([r, r], inventory_skus=reversed(SKUS))
    assert first == second
    orders = records(first["workorders"])
    assert len(orders) == len({x["workorder_id"] for x in orders})
    assert first["schema"] == "mindie-calibration-workorder/1"
    (cast_order,) = [
        o
        for o in orders
        if o["target_sku"] == A3 and o["target_metric"] == "cast_bytes_per_s_per_aiv"
    ]
    (evidence,) = records(cast_order["evidence"])
    assert evidence["per_unit_boundary"] == [1461811971770, 3]
    assert cast_order["decision_ids"] == [records(r["plans"])[1]["decision_id"]]
    for task in orders:
        assert set(cast(list[str], task["decision_ids"])) <= obj(first["decisions"]).keys()
        assert all(
            k in cast(list[str], task["target_statistics"])
            for k in ("certified_upper_capacity", "p05", "p50", "p95", "p99")
        )
        assert obj(task["proposed_grid"])["concurrent_pipes"]
    assert str(cast_order["workorder_id"]) in workorders_markdown(first)


def test_envelope_cli_exports_replayable_orders(tmp_path: Path) -> None:
    target = tmp_path / "orders.json"
    summary = tmp_path / "orders.md"
    certificate = tmp_path / "replay.lean"
    result = run_owned(
        ProcessSpec(
            (
                sys.executable,
                "-m",
                "mindie_agent.feature_design",
                "--envelope",
                "--workorders",
                str(target),
                "--workorders-md",
                str(summary),
                "--certificate",
                str(certificate),
            ),
            Deadline.from_timeout(12),
            stdin_bytes=json.dumps(dense_case(A5)).encode(),
        )
    )
    assert result.exit_code == 0 and not result.timed_out
    assert json.loads(result.stdout) == solve_envelope(dense_case(A5))
    assert summary.read_text() == workorders_markdown(obj(json.loads(target.read_text())))
    assert "interval_envelope" in certificate.read_text()


def test_link_modes_preserve_partial_distributions_and_unit_scaling() -> None:
    node = quantile_envelope(A3B, fabric_scope="d2d_intra_node")
    package = quantile_envelope(A3B, fabric_scope="d2d_intra_package")
    local = {b.name: b for b in package.lanes}
    remote = {b.name: b for b in node.lanes}
    assert local["fabric"].conservative == 106205688101
    assert remote["fabric"].conservative == 96151200000
    assert local["startup_ns"].conservative == 125057
    assert remote["startup_ns"].median is None and remote["startup_ns"].optimistic == 0
    assert "startup_ns" in node.uncalibrated_lanes
    with pytest.raises(ValueError, match="mode"):
        quantile_envelope(PR, fabric_scope="d2d_intra_node")
    inventory = {x.key: x for x in primitive_metrics(A3)}
    assert inventory["P04.indexed_update_bytes_per_s"].complete
    assert inventory["P10.sort32_mrgsort4.sort_elems_per_s_per_aiv"].complete
    assert dict(inventory["P15.async.issue_interval_ns"].quantiles) == {
        "p05": Fraction("1033.874956"),
        "p50": Fraction("1045.937475"),
        "p95": Fraction("1065.781264"),
        "p99": Fraction("1069.656266"),
    }
    assert inventory["P19.hccl_duplex_4k_ns"].status == "high_cv_unsealed"


def test_joint_only_decisions_emit_conjunctive_targets() -> None:
    design = solve(mixed_case())
    (plan,) = records(design["plans"])
    thresholds = obj(plan["thresholds"])
    assert thresholds["single_lane"] == []
    cohort = records(thresholds["joint_lanes"])
    names = sorted(str(x["lane"]) for x in cohort)
    assert len(names) > 1
    orders = records(calibration_workorders([design])["workorders"])
    assert len(orders) == len(names)
    for order in orders:
        assert order["triggers"] == ["joint_threshold"]
        (evidence,) = records(order["evidence"])
        assert evidence["required_together"] == names
        assert evidence["decision_id"] == plan["decision_id"]
        assert evidence["joint_recovery_per_mille"] == 838
