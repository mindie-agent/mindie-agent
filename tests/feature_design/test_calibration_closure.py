# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end calibration, finite domain contraction and real device trace replay."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design.api import (
    calibration_workorders,
    catalog,
    discover_calibration_overlays,
    emit_lean_certificate,
    load_calibration_overlay,
    parse_calibration_overlay,
    primitive_metrics,
    quantile_envelope,
    solve_envelope,
    verify_with_lean,
)
from mindie_agent.feature_design.calibration import CONTENTION, GATHER, RAGGED, SEGMENTS
from mindie_agent.integrations.api import reconcile_feature_trace, verify_feature_trace

from .cases import A3, A5, FIXTURES, Record, cast_case, number, obj, records, timing
from .test_certificates import _kernel
from .trace_cases import capture
from .trace_matrix import STEP_SUMMARY, Case, matrix

P18 = "P18_hccl_collective_band"


def overlay_data(sku: str = A3) -> Record:
    """Input-contract examples only. No fixture is installed as a measured SKU."""
    return dict(
        schema="mindie-calibration-overlay/1",
        sku=sku,
        captured_utc="2026-12-16T07:30:00Z",
        provenance=dict(
            host_alias="host.example",
            container="calibration",
            cann_version="9.3.0",
            torch_npu_version="2.6.0",
            device_count_leased=4,
            lease_receipt_sha256="a" * 64,
            raw_samples_sha256="b" * 64,
        ),
        supplemental_metrics={
            P18: dict(
                startup_ns=dict(
                    bound_kind="latency_lower",
                    unit="ns",
                    n_samples=32,
                    p05=4200.0,
                    p50=4800.1,
                    p95=5600.0,
                    p99=6100.2,
                    trimmed_mean=4850.0,
                    cv_pct=6.2,
                    notes="example for schema tests",
                )
            )
        },
        coupled_primitives={
            GATHER: dict(
                unit="bytes_per_s",
                baseline_contiguous_p50=1480000000000.0,
                regimes=[
                    dict(
                        row_bytes=128,
                        selected_rows=2048,
                        pool_rows=32768,
                        n_samples=32,
                        p05=420000000000.0,
                        p50=465000000000.0,
                        p95=490000000000.0,
                        p99=498000000000.0,
                        retention_per_mille_p05=283,
                        retention_per_mille_p50=314,
                        cv_pct=3.1,
                    )
                ],
            ),
            CONTENTION: dict(
                unit="slowdown_per_mille",
                regimes=[
                    dict(
                        concurrent_pipes=["cube", "cube"],
                        shape_tag="parallel_matmul",
                        n_samples=32,
                        solo_max_ns_p50=22000.0,
                        solo_sum_ns_p50=31000.0,
                        concurrent_wall_ns_p05=24500.0,
                        concurrent_wall_ns_p50=25300.0,
                        concurrent_wall_ns_p95=26800.0,
                        slowdown_vs_max_per_mille_p50=1150,
                        slowdown_vs_max_per_mille_p95=1218,
                        cv_pct=2.4,
                    )
                ],
            ),
            SEGMENTS: dict(
                unit="ns_and_bytes_per_s",
                regimes=[
                    dict(
                        collective="all_to_all",
                        ranks=4,
                        message_bytes=1048576,
                        n_samples=32,
                        bytes_per_s_p05=40000000000,
                        bytes_per_s_p50=60000000000,
                        startup_ns_p50=16000,
                        startup_ns_p95=18000,
                        cv_pct=5,
                    )
                ],
            ),
            RAGGED: dict(
                unit="ns",
                regimes=[
                    dict(
                        groups=2,
                        total_tokens=8192,
                        n_samples=32,
                        extra_ns_p50=100.5,
                        extra_ns_p95=300.4,
                        cv_pct=7,
                    )
                ],
            ),
        },
    )


def _regime(data: Record, key: str) -> Record:
    return records(obj(obj(data["coupled_primitives"])[key])["regimes"])[0]


def _startup(data: Record) -> Record:
    return obj(obj(obj(data["supplemental_metrics"])[P18])["startup_ns"])


def _save(path: Path, data: Record) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def coupled_request(path: Path) -> Record:
    return dict(
        model=dict(
            hidden=128,
            layers=[
                dict(
                    experts=8,
                    routed=2,
                    matrices=[dict(role=role, rows=256, cols=128) for role in ("expert", "shared")],
                    edges=[dict(kind="kv", owner=0, width=64, limit=128, mac=4)],
                )
            ],
        ),
        hardware=dict(devices=4, sku=A3),
        quant_recipes=["BF16"],
        workload=dict(batch=7, input_tokens=1024, output_tokens=2, hot_per_mille=250),
        features=dict(overlap=[True]),
        assume=["independent_shared"],
        search=dict(mesh=dict(tp=[1], pp=[1], dp=[4], ep=[4])),
        slo=dict(ttft_ns=100000000, tpot_ns=5000000),
        envelope=dict(calibration_overlay=str(path)),
    )


def _jobs(report: Record) -> list[Record]:
    return records(obj(report["ledger"])["jobs"])


def _coupling(report: Record, op: str) -> Record:
    return obj(next(j for j in _jobs(report) if j["op"] == op and "coupling" in j)["coupling"])


def test_all_control_fields_match_the_uncompressed_stage_three_inventory() -> None:
    rows = catalog()
    encoded = json.dumps(
        [asdict(r) for r in rows], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    assert len(rows) == 5750
    assert (
        hashlib.sha256(encoded).hexdigest()
        == "d5c0fafc8c6e89e27fc487b70049e3e62d4496ed0626ff990896a367d73f4d0e"
    )
    path = Path(__file__).resolve().parents[2] / "mindie_agent/feature_design/_data/controls.json"
    assert path.stat().st_size <= 520 * 1024


def test_overlay_discovery_evidence_and_partial_blocks(tmp_path: Path) -> None:
    assert discover_calibration_overlays(tmp_path) == {}
    doc = overlay_data()
    del doc["coupled_primitives"]
    a = _save(tmp_path / "capture.json", doc)
    b = overlay_data(A5)
    del b["supplemental_metrics"]
    b["coupled_primitives"] = {SEGMENTS: dict(unit="ns_and_bytes_per_s", regimes=[])}
    _save(tmp_path / "other.json", b)
    found = discover_calibration_overlays(tmp_path)
    assert set(found) == {A3, A5}
    assert (
        found[A3].raw == a.read_bytes()
        and found[A3].sha256 == hashlib.sha256(a.read_bytes()).hexdigest()
    )
    assert not found[A5].supplements and not found[A5].segments
    with pytest.raises(ValueError, match="SKU"):
        quantile_envelope(A5, overlay=a)
    _save(tmp_path / "repeat.json", doc)
    with pytest.raises(ValueError, match="duplicate"):
        discover_calibration_overlays(tmp_path)
    assert not discover_calibration_overlays(tmp_path / "missing")


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("root", "schema", "other"),
        ("root", "sku", "Ascend950DT"),
        ("root", "captured_utc", "2026-12-16"),
        ("root", "optimistic", 0),
        ("root", "supplemental_metrics", {"P18": {}}),
        ("root", "coupled_primitives", {"P25_bogus": {}}),
        ("provenance", "lease_receipt_sha256", "no"),
        ("provenance", "raw_samples_sha256", None),
        ("provenance", "device_count_leased", True),
        ("metric", "unit", "bytes_per_s"),
        ("metric", "bound_kind", "rate_upper"),
        ("metric", "p05", -1),
        ("metric", "p50", 6000),
        ("metric", "p95", float("nan")),
        ("metric", "p99", float("inf")),
        ("metric", "n_samples", 0),
        ("metric", "trimmed_mean", False),
        ("metric", "cv_pct", -1),
        ("metric", "certified_upper_capacity", 1),
        (GATHER, "selected_rows", 65536),
        (GATHER, "retention_per_mille_p50", 1001),
        (GATHER, "retention_per_mille_p05", 0),
        (GATHER, "p99", 1),
        (CONTENTION, "concurrent_pipes", ["cube"]),
        (CONTENTION, "slowdown_vs_max_per_mille_p50", 999),
        (CONTENTION, "slowdown_vs_max_per_mille_p95", 1000),
        (SEGMENTS, "ranks", 0),
        (SEGMENTS, "bytes_per_s_p05", 0),
        (RAGGED, "extra_ns_p50", -1),
        (RAGGED, "extra_ns_p95", 20),
    ],
)
def test_strict_overlay_rejection(block: str, key: str, value: object) -> None:
    data = overlay_data()
    item = {"root": data, "metric": _startup(data), "provenance": obj(data["provenance"])}.get(
        block
    )
    if item is None:
        item = _regime(data, block)
    item[key] = value
    with pytest.raises(ValueError):
        parse_calibration_overlay(json.dumps(data).encode())


def test_duplicate_keys_regimes_and_forged_capacity_are_rejected(tmp_path: Path) -> None:
    data = overlay_data()
    with pytest.raises(ValueError, match="duplicate"):
        parse_calibration_overlay(b'{"sku":"x","sku":"y"}')
    o = load_calibration_overlay(_save(tmp_path / "real.json", data))
    altered = replace(o, supplements=(replace(o.supplements[0], capacity=Fraction(1)),))
    with pytest.raises(ValueError, match="evidence"):
        quantile_envelope(A3, overlay=altered)
    row = _regime(data, CONTENTION)
    obj(obj(data["coupled_primitives"])[CONTENTION])["regimes"] = [row, row]
    with pytest.raises(ValueError, match="duplicate"):
        parse_calibration_overlay(json.dumps(data).encode())


def test_supplement_only_fills_absent_bands_and_discharges_inventory(tmp_path: Path) -> None:
    data = overlay_data()
    obj(data["supplemental_metrics"])["P01_datacopy"] = dict(
        hbm_read_bytes_per_s=_startup(data) | dict(bound_kind="rate_upper", unit="bytes_per_s")
    )
    path = _save(tmp_path / "input.json", data)
    before = quantile_envelope(A3, overlay="base")
    after = quantile_envelope(A3, overlay=path)
    for a, b in zip(before.lanes, after.lanes, strict=True):
        assert a.optimistic == b.optimistic
        if a.name == "startup_ns":
            assert a.median is None and (b.median, b.conservative) == (4801, 5600)
            assert b.source in primitive_metrics(A3, overlay=path)
        else:
            assert a == b
    assert (
        "startup_ns"
        in quantile_envelope(A3, overlay=path, fabric_scope="d2d_intra_node").uncalibrated_lanes
    )
    assert (
        next(
            b.conservative
            for b in quantile_envelope(A3, latency_quantile="p99", overlay=path).lanes
            if b.name == "startup_ns"
        )
        == 6101
    )
    tasks = calibration_workorders([], inventory_skus=[A3], overlay=path)
    remaining = {str(t["target_metric"]) for t in records(tasks["workorders"])}
    assert "startup_ns" not in remaining and "eager_d2h_sync_ns" in remaining
    assert "d2d_intra_node.startup_ns" in remaining


@pytest.mark.case_timeout(180)
def test_all_four_couplings_preserve_physics_and_close_the_last_gap(tmp_path: Path) -> None:
    q = coupled_request(_save(tmp_path / "input.json", overlay_data()))
    raw = solve_envelope(q | dict(envelope=dict(calibration_overlay="base")))
    priced = solve_envelope(q)
    assert obj(raw["closure"])["open_after"] == 1
    c = obj(priced["closure"])
    assert c["open_before"] == 1 and c["open_after"] == 0 and c["resolved"] == [0]
    assert records(priced["plans"])[0]["can"] == "robust_witness"
    assert _coupling(priced, "parallel")["slowdown_vs_max_per_mille_p50"] == 1150
    assert _coupling(priced, "routed")["dispatch_ns"] == [101, 301]
    assert _coupling(priced, "attention")["reads"] == [[1922 * 128, 314, 283]]
    assert _coupling(priced, "dispatch")["network_bytes_per_s"] == [60000000000, 40000000000]
    for x, y in zip(_jobs(raw), _jobs(priced), strict=True):
        assert x["scenario_ns"] == y["before_ns"]
        lo, mid, hi = cast(list[int], y["scenario_ns"])
        assert lo == cast(list[int], x["scenario_ns"])[0] <= mid <= hi
        if "coupling" in y:
            assert hi > cast(list[int], y["before_ns"])[2]
    assert "axiom audits" in verify_with_lean(
        json.loads(json.dumps(priced)), lean=_kernel(), timeout=155
    )


@pytest.mark.parametrize("limit", [1, 20000, 10000000])
def test_calibration_never_changes_the_excluded_domain(limit: int, tmp_path: Path) -> None:
    q = coupled_request(_save(tmp_path / "samples.json", overlay_data())) | dict(
        slo=dict(ttft_ns=limit, tpot_ns=limit)
    )
    before = solve_envelope(q | dict(envelope=dict(calibration_overlay="base")))
    after = solve_envelope(q)

    def excluded(r: Record) -> list[object]:
        return [obj(g["can"])["excluded"] for g in [obj(r["joint"]), *records(r["fixed"])]]

    assert excluded(before) == excluded(after)
    assert timing(records(after["plans"])[0], "optimistic") == timing(
        records(before["plans"])[0], "optimistic"
    )
    assert (
        records(after["plans"])[0]["can"]
        == {1: "excluded", 20000: "quantile_sensitive", 10000000: "robust_witness"}[limit]
    )


@pytest.mark.case_timeout(180)
def test_inventory_and_multi_plan_status_contraction(tmp_path: Path) -> None:
    q = cast_case()
    obj(q["envelope"])["calibration_overlay"] = str(
        _save(tmp_path / "samples.json", overlay_data())
    )
    result = solve_envelope(q)
    assert obj(result["closure"])["resolved"] == [2, 3]
    assert "P18.startup_ns" not in cast(list[str], obj(result["closure"])["pending_after"])
    queue = calibration_workorders([result], inventory_skus=[A3], overlay="base")
    assert all(x["target_metric"] != "startup_ns" for x in records(queue["workorders"]))
    assert "axiom audits" in verify_with_lean(result, lean=_kernel(), timeout=155)


@pytest.mark.case_timeout(180)
@pytest.mark.parametrize(
    "field", ["slowdown", "optimistic", "closure", "inventory", "before", "dispatch"]
)
def test_kernel_rejects_altered_calibration(tmp_path: Path, field: str) -> None:
    q = coupled_request(_save(tmp_path / "input.json", overlay_data()))
    r = solve_envelope(q)
    if field == "slowdown":
        _coupling(r, "parallel")["slowdown_vs_max_per_mille_p50"] = 999
    elif field == "optimistic":
        lane = records(obj(r["hardware"])["lanes"])[0]
        lane["optimistic"] = number(lane["optimistic"]) + 1
    elif field == "closure":
        obj(r["closure"])["open_after"] = 1
    elif field == "inventory":
        obj(r["closure"])["pending_after"] = obj(r["closure"])["pending_before"]
    elif field == "before":
        cast(list[int], _jobs(r)[0]["before_ns"])[0] += 1
    else:
        _coupling(r, "routed")["dispatch_ns"] = [99, 301]
    proof = emit_lean_certificate(r)
    outcome = run_owned(
        ProcessSpec(
            (_kernel(), "-s131072", "--stdin"),
            Deadline.from_timeout(155),
            stdin_bytes=proof.encode(),
        )
    )
    assert not outcome.timed_out and outcome.exit_code != 0
    assert b"decide" in outcome.stdout + outcome.stderr
    assert (
        b"false" in outcome.stdout + outcome.stderr
        or b"proposition" in outcome.stdout + outcome.stderr
    )


@pytest.mark.case_timeout(180)
def test_measured_collective_contracts_real_excess_without_hiding_busy_time(tmp_path: Path) -> None:
    path, q, w = capture("layer")
    data = overlay_data(A5)
    _regime(data, SEGMENTS).update(
        collective="all_reduce", ranks=2, bytes_per_s_p05=1000000000, bytes_per_s_p50=2000000000
    )
    q["envelope"] = dict(calibration_overlay=str(_save(tmp_path / "link.json", data)))
    r = reconcile_feature_trace(path, q, w)
    end = obj(r["end_to_end"])
    assert number(end["unexplained_before_ns"]) > number(end["unexplained_ns"]) > 0
    assert end["wall_ns"] == 1632084 and number(end["resolved_ns"]) > 0
    assert all(
        t["proposed_primitive_id"] != SEGMENTS for t in records(obj(r["calibration"])["workorders"])
    )
    assert "axiom audits" in verify_feature_trace(path, q, w, r, lean=_kernel(), timeout=155)


def test_filling_services_does_not_discharge_a_structural_assumption(tmp_path: Path) -> None:
    q = coupled_request(_save(tmp_path / "measurements.json", overlay_data()))
    del q["assume"]
    plan = records(solve_envelope(q)["plans"])[0]
    assert plan["can"] == "open" and plan["missing"] == ["assume.independent_shared"]
    assert plan["uncalibrated_lanes"] == []


def test_every_capture_row_is_selected_exactly_once_and_sidecar_digests_match() -> None:
    cases = matrix()
    assert len({c.key for c in cases}) == len(cases)
    assert {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*.csv")} == {
        STEP_SUMMARY,
        *(c.relative for c in cases),
    }
    with (FIXTURES / STEP_SUMMARY).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames and {"Computing", "Stage", "Free"} <= set(rows.fieldnames)
        assert "Duration(us)" not in rows.fieldnames and len(list(rows)) == 1
    for path in {c.path for c in cases}:
        spans = sorted((c.window.start, c.window.stop) for c in cases if c.path == path)
        with path.open(encoding="utf-8-sig", newline="") as f:
            total = sum(1 for _ in csv.DictReader(f))
        assert [i for a, b in spans for i in range(a, b)] == list(range(total)), path
    sealed: dict[Path, object] = {}
    for sidecar in (
        p for folder in {c.path.parent for c in cases} for p in folder.glob("*provenance.json")
    ):
        doc = obj(json.loads(sidecar.read_bytes()))
        if "fixture_sha256" in doc:
            sealed[sidecar.with_suffix("").with_suffix(".csv")] = doc["fixture_sha256"]
        if "fixture_csv_sha256" in doc:
            sealed[sidecar.with_name("kernel_details.csv")] = doc["fixture_csv_sha256"]
        for row in records(doc.get("sources", [])):
            if "fixture_sha256" in row:
                sealed[sidecar.with_name(str(row["fixture"]))] = row["fixture_sha256"]
            if sidecar.parent.name == "graph_execution":
                sealed[sidecar.with_name(str(row["fixture"]))] = row["sha256"]
    assert len(sealed) >= 13
    for path, digest in sealed.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


@pytest.mark.parametrize("case", matrix(), ids=lambda c: c.key)
@pytest.mark.case_timeout(360)
def test_cross_family_device_trace_and_calibration_kernel_replay(case: Case) -> None:
    _kernel()
    w = case.window
    q = case.projection.request()
    result = reconcile_feature_trace(case.path, q, w)
    source = result["source"]
    events, charges = result["events"], result["charges"]
    assert source["sha256"] == hashlib.sha256(case.path.read_bytes()).hexdigest()
    assert source["selected_rows"] == w.stop - w.start
    assert source["normalized_device_rows"] == len(events) > 0
    assert all(w.start <= number(e["source_row"]) < w.stop for e in events)
    assert sorted(i for c in charges for i in cast(list[int], c["events"])) == list(
        range(len(events))
    )
    end = result["end_to_end"]
    assert end["wall_ns"] == sum(
        number(end[k])
        for k in (
            "host_launch_bubble_ns",
            "unobserved_ns",
            "implementation_fusion_tax_ns",
            "uncalibrated_hardware_degradation_ns",
            "remaining_busy_ns",
        )
    )
    if w.scope == "excerpt":
        assert end["host_launch_bubble_ns"] == 0
    assert end["busy_ns"] == sum(number(c["exposed_ns"]) for c in charges)
    assert end["activity_ns"] == sum(number(c["observed_ns"]) for c in charges)
    for c in charges:
        assert obj(c["baseline_theory"])["optimistic_ns"] == obj(c["theory"])["optimistic_ns"]
        assert (
            0
            <= number(c["unexplained_ns"])
            <= number(c["unexplained_before_ns"])
            <= number(c["exposed_ns"])
        )
    assert end["resolved_ns"] == sum(number(c["resolved_ns"]) for c in charges)
    assert (
        number(end["unexplained_before_ns"]) - number(end["unexplained_ns"]) == end["resolved_ns"]
    )
    assert "axiom audits" in verify_feature_trace(case.path, q, w, result, timeout=310)


@pytest.mark.parametrize("primitive", [GATHER, SEGMENTS, RAGGED])
@pytest.mark.case_timeout(180)
def test_measured_middle_bin_is_a_lower_bound_on_tail_even_outside_support(
    primitive: str, tmp_path: Path
) -> None:
    data = overlay_data()
    z = _regime(data, primitive)
    if primitive == GATHER:
        z.update(
            selected_rows=1500,
            retention_per_mille_p05=1,
            retention_per_mille_p50=1,
            p05=1480000000,
            p50=1480000000,
        )
    elif primitive == RAGGED:
        z.update(total_tokens=3300, extra_ns_p50=100000, extra_ns_p95=100001)
    else:
        z.update(message_bytes=600000, startup_ns_p50=200000, startup_ns_p95=220000)
    q = coupled_request(_save(tmp_path / "bin.json", data))
    obj(q["workload"])["prefix_hit_per_mille"] = [100, 700]
    obj(q["features"])["reuse"] = [True]
    result = solve_envelope(q)
    plan = records(result["plans"])[0]
    points = obj(plan["points"])
    mid, tail = obj(points["median"]), obj(points["conservative"])
    assert tail["envelope_roots"] == mid["roots"]

    def cost(point: Record, tier: int) -> int:
        root = cast(list[int], point["roots"])[0]
        return cast(list[int], _jobs(result)[root]["scenario_ns"])[tier]

    assert cost(tail, 2) < cost(mid, 1) <= cost(mid, 2)
    assert obj(tail["timing"])["prefill_ns"] == cost(mid, 2)
    assert "axiom audits" in verify_with_lean(result, lean=_kernel(), timeout=155)
