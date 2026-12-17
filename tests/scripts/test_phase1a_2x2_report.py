# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the four-file CLI against invented, hand-computable TS cohorts."""

import gzip
import json
import sys
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import NotRequired, TypedDict

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from scripts.ci.sim.build_phase1a_2x2_report import CELLS, Clock, build_report, main, markdown


class _Entry(TypedDict):
    pool_entry_id: str
    tier: str
    status: str
    case_id: NotRequired[str]
    hw_sku: NotRequired[str]
    model_key: NotRequired[str]
    timing: NotRequired[dict[str, object]]
    stack_pin: NotRequired[str]
    decode_context: NotRequired[int]
    options: NotRequired[dict[str, object]]
    comparison: NotRequired[dict[str, object]]
    hccl_op_expansion_mode: NotRequired[str]
    passed: NotRequired[bool]
    effective_bs_per_dp: NotRequired[int]
    mechanism_comparable: NotRequired[bool]


class _Case(StrEnum):
    FIRST = "a"
    TARGET = "x"
    SECOND = "y"
    FORWARD = "z"


class _Finding(StrEnum):
    FUSED = "options.enable_fused_mc2"
    HCCL = "mechanism.hccl_op_expansion_mode"
    ORDER = "order_mismatch"
    STEP = "step_coverage_changed"
    ACCEPTED = "NGP/NGP_ACCEPTED"
    ERROR = "old_new=TS/ERROR"
    MISSING = "new_new=missing"
    CLOCK = "primary_clock_changed"
    NO_CLOCK = "missing_primary_clock"
    TOPOLOGY = "workload.tp"
    BATCH = "identity.effective_bs_per_dp"
    SPAN = "timing.obs_target_span_ms"
    WALL = "timing.obs_step_wall_ms"
    POLICY = "explicitly_incomparable"
    LAUNCHES = "params_changed_launches.old.predicted_launches"
    SILICON = "comparison.observed_launches"
    STREAM = "stream_topology_mismatch"
    UNVERIFIED = "observation_unverified"
    EXTENSION = "options.optimizer_hint"


class _Heading(StrEnum):
    PAIRED = "同集 2×2"
    INTERACTION = "interaction"
    OLD_PARAMETERS = "旧参数"


def _entry(
    key: str, signed: float, *, clock: Clock = Clock.TARGET, hw: str = "sku-a",
    quant: str = "q0", model: str = "m0", tp: int = 1,
) -> _Entry:
    timing: dict[str, object] = {
        "quant_group": quant, "obs_target_span_ms": 10.0 if clock is Clock.TARGET else None,
        "obs_fwd_ms": 10.0, "obs_step_wall_ms": 12.0, "sim_fwd_ms": 10 * (1 + signed / 100),
        f"{clock}_ape_pct": abs(signed), f"{clock}_signed_pct": signed,
        "step_ape_pct": abs(signed + 1), "step_signed_pct": signed + 1,
    }
    return {
        "pool_entry_id": key, "tier": "TS", "status": "PASS", "case_id": key, "hw_sku": hw,
        "model_key": model, "timing": timing, "stack_pin": "stack", "decode_context": 16,
        "options": {"tp": tp, "pp": 1, "dp": 1, "ep": False, "graph_capture_mode": "full"},
        "comparison": {"exact_ordered_match": True, "observed_launches": 3, "predicted_launches": 3,
                       "absolute_work_error_us": abs(signed), "observed_work_us": 100},
    }


def _cohorts() -> list[list[_Entry]]:
    result = []
    for i, (x, y, z) in enumerate(((10, -20, 60), (5, -19, 50), (15, -21, 40), (25, 1, 35))):
        rows: list[_Entry] = [
            _entry("x", x), _entry("y", y),
            _entry("z", z, clock=Clock.FORWARD, hw="sku-b", quant="q1", model="m1", tp=2),
            {"pool_entry_id": "negative", "tier": "NGP", "status": "NGP_EXPECTED_REJECTION"},
            {"pool_entry_id": "structural", "tier": "STR", "status": "PASS"},
        ]
        result.append(rows[i:] + rows[:i])
    return result


def _write(root: Path, groups: Sequence[Sequence[_Entry]]) -> list[Path]:
    paths = []
    for i, rows in enumerate(groups):
        path = root / (f"cells-{i}.json.gz" if i == 2 else f"cells-{i}.json")
        data = json.dumps({"entries": rows}).encode()
        path.write_bytes(gzip.compress(data, mtime=0) if i == 2 else data)
        paths.append(path)
    return paths


def _args(paths: Sequence[Path]) -> list[str]:
    return [arg for name, path in zip(CELLS, paths, strict=True) for arg in ("--" + name.replace("_", "-"), str(path))]


def _find(rows: Sequence[_Entry], key: str) -> _Entry:
    return next(r for r in rows if r["pool_entry_id"] == key)


def test_real_cli_paired_effects_interaction_and_four_dimensions(tmp_path: Path) -> None:
    paths = _write(tmp_path, _cohorts())
    out, md = tmp_path / "result.json", tmp_path / "tables.md"
    script = Path(__file__).resolve().parents[2] / "scripts/ci/sim/build_phase1a_2x2_report.py"
    result = run_owned(ProcessSpec(
        (sys.executable, str(script), *_args(paths), "--strict", "--json-out", str(out), "--md-out", str(md)),
        Deadline.from_timeout(10),
    ))
    assert result.exit_code == 0, result.stderr
    doc = json.loads(out.read_bytes())
    assert doc["union"] == 5 and doc["common_ts_pass"] == 3
    assert doc["controlled"] == doc["matrix"]
    assert doc["primary_clocks"] == {Clock.TARGET: 2, Clock.FORWARD: 1}
    assert doc["work_rows"] == 3 and doc["work_l1_pct"]["old_old"] == 30
    assert [doc["by_clock"][k]["n"] for k in ("target", "fwd", "step")] == [2, 1, 3]
    cells = doc["matrix"]["cells"]
    assert cells["old_old"] == dict(med=20, p90=52, p95=56, signed_med=10)
    assert cells["new_old"]["med"] == 19
    assert cells["old_new"]["med"] == 21
    assert cells["new_new"]["med"] == 25
    changes = doc["matrix"]["deltas_pp"]
    assert {k: v["med"] for k, v in changes.items()} == dict(
        structure_at_old_params=-1, structure_at_new_params=4, params_at_old_structure=1,
        params_at_new_structure=6, net=5, interaction=5,
    )
    assert doc["matrix"]["paired"]["net"]["med_pp"] == -19
    assert doc["matrix"]["paired"]["net"]["worse"] == 1
    assert doc["matrix"]["paired"]["net"]["better"] == 2
    for dim in ("hw_sku", "quant_group", "model_key", "topology"):
        assert sorted(v["n"] for v in doc["by_bucket"][dim].values()) == [1, 2]
    assert doc["by_bucket"]["quant_group"]["q1"]["deltas_pp"]["net"]["med"] == -25
    worst, = doc["top_regressions"]["net"]
    assert (worst["pool_entry_id"], worst["delta_pp"]) == (_Case.TARGET, 15)
    rendered = md.read_text()
    assert _Heading.PAIRED in rendered and _Heading.INTERACTION in rendered and _Heading.OLD_PARAMETERS in rendered
    assert rendered == markdown(build_report(paths, 20))


def test_mechanism_changes_and_lost_parity_are_explicit_without_selecting_winners(tmp_path: Path) -> None:
    groups = _cohorts()
    _find(groups[1], "x")["options"]["enable_fused_mc2"] = True
    _find(groups[2], "y")["hccl_op_expansion_mode"] = "AIV"
    z = _find(groups[3], "z")
    z["comparison"].update(exact_ordered_match=False, first_divergence={"sil_op": "a", "sim_op": "b"})
    z["passed"] = False
    z["timing"].update(step_ape_pct=None, step_signed_pct=None)
    paths = _write(tmp_path, groups)
    report = build_report(paths, 1)
    assert report.matrix.n == 3 and report.controlled.n == 0
    assert report.flags["x"] == (_Finding.FUSED,)
    assert report.flags["y"] == (_Finding.HCCL,)
    assert report.flags["z"] == (_Finding.ORDER, _Finding.STEP)
    assert report.by_clock["step"].n == 2
    assert report.lost_order == {_Case.FORWARD: [CELLS[3]]}
    assert report.first_divergences["new_new"] == {f"{_Case.FIRST} → b": 1}
    assert main([*_args(paths), "--strict", "--md-out", str(tmp_path / "review.md")]) == 1


def test_union_failure_ledger_and_per_case_clock_and_truth_identity(tmp_path: Path) -> None:
    groups = _cohorts()
    for rows in groups:
        rows.extend(_entry(key, 0) for key in ("drift", "clock", "gone", "partial", "batch", "wall", "unmeasured"))
    _find(groups[2], "x")["status"] = "ERROR"
    _find(groups[3], "drift")["timing"]["obs_target_span_ms"] = 11
    _find(groups[1], "clock")["timing"].update(
        target_signed_pct=None, target_ape_pct=None, fwd_signed_pct=0, fwd_ape_pct=0,
    )
    groups[3].remove(_find(groups[3], "gone"))
    _find(groups[1], "partial")["options"]["tp"] = 2
    _find(groups[0], "batch")["effective_bs_per_dp"] = 4
    _find(groups[1], "wall")["timing"]["obs_step_wall_ms"] = 13
    del _find(groups[0], "unmeasured")["timing"]
    _find(groups[2], "negative")["status"] = "NGP_ACCEPTED"
    report = build_report(_write(tmp_path, groups), 2)
    assert report.union == 12 and report.common_ts_pass == 8
    assert report.matrix.n == 2
    assert report.coverage["new_new"]["missing"] == 1
    assert report.status_changes["negative"]["old_new"] == _Finding.ACCEPTED
    assert report.exclusions["x"] == [_Finding.ERROR]
    assert report.exclusions["gone"] == [_Finding.MISSING]
    assert report.exclusions["clock"] == [_Finding.CLOCK]
    assert _Finding.NO_CLOCK in report.exclusions["unmeasured"]
    assert _Finding.TOPOLOGY in report.exclusions["partial"]
    assert _Finding.BATCH in report.exclusions["batch"]
    assert _Finding.SPAN in report.exclusions["drift"]
    assert _Finding.WALL in report.exclusions["wall"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "10", -1, 42, None])
def test_reject_malformed_or_inconsistent_ape(tmp_path: Path, bad: object) -> None:
    groups = _cohorts()
    _find(groups[0], "x")["timing"]["target_ape_pct"] = bad
    with pytest.raises(ValueError, match="invalid number|APE disagrees"):
        build_report(_write(tmp_path, groups), 2)


def test_empty_cohort_duplicate_and_output_collision_are_not_silent(tmp_path: Path) -> None:
    groups = [[_entry("a", 1)] for _ in CELLS]
    groups[1][0]["status"] = "ERROR"
    paths = _write(tmp_path, groups)
    out = tmp_path / "out.json"
    assert main([*_args(paths), "--json-out", str(out)]) == 1
    assert json.loads(out.read_bytes())["matrix"]["cells"] == {}
    before = paths[2].read_bytes()
    assert main([*_args(paths), "--md-out", str(paths[2])]) == 2
    assert paths[2].read_bytes() == before
    groups[0].append(_entry("a", 2))
    with pytest.raises(ValueError, match="duplicate pool_entry_id"):
        build_report(_write(tmp_path, groups), 1)


def test_missing_work_not_imputed_and_positive_ties_sorted_by_id(tmp_path: Path) -> None:
    groups = [[_entry("b", s), _entry("a", s)] for s in (1, 1, 1, 11)]
    _find(groups[2], "b")["comparison"].update(observed_work_us=None, absolute_work_error_us=None)
    _find(groups[1], "a")["mechanism_comparable"] = False
    report = build_report(_write(tmp_path, groups), 1)
    assert report.matrix.n == 2 and report.work_rows == 1
    assert report.cases[1].samples[2].work is None
    assert report.work_l1_pct["new_new"] == 11
    assert report.top_regressions["net"][0]["pool_entry_id"] == _Case.FIRST
    assert _Finding.POLICY in report.flags["a"]


def test_parameter_only_launch_drift_is_flagged_and_silicon_drift_is_excluded(tmp_path: Path) -> None:
    groups = _cohorts()
    _find(groups[2], "x")["comparison"].update(exact_ordered_match=False, predicted_launches=4)
    _find(groups[3], "y")["comparison"].update(observed_launches=4, predicted_launches=4)
    _find(groups[0], "z")["comparison"]["stream_topology_matches"] = False
    report = build_report(_write(tmp_path, groups), 2)
    assert report.matrix.n == 2 and report.controlled.n == 0
    assert _Finding.LAUNCHES in report.flags["x"]
    assert report.exclusions["y"] == [_Finding.SILICON]
    assert report.flags["z"] == (_Finding.STREAM,)


def test_filtered_clock_and_mixed_availability_never_impute_wall_time(tmp_path: Path) -> None:
    groups = _cohorts()
    for rows in groups:
        y = _find(rows, "y")["timing"]
        y.update(target_ape_pct=None, target_signed_pct=None)
        del _find(rows, "z")["timing"]["obs_fwd_ms"]
    report = build_report(_write(tmp_path, groups), 3)
    assert report.exclusions == {_Case.SECOND: [_Finding.NO_CLOCK]}
    assert report.flags == {_Case.FORWARD: (_Finding.UNVERIFIED,)}
    assert report.controlled.n == 1
    assert report.primary_clocks == {Clock.TARGET: 1, Clock.FORWARD: 1}


def test_invalid_order_and_invalid_work_are_input_errors(tmp_path: Path) -> None:
    for change in ({"predicted_launches": 10}, {"observed_work_us": 0}):
        groups = _cohorts()
        _find(groups[0], "x")["comparison"].update(change)
        with pytest.raises(ValueError, match="exact launch counts|invalid operator work"):
            build_report(_write(tmp_path, groups), 1)


def test_nested_option_order_and_unrecognised_extensions(tmp_path: Path) -> None:
    groups = _cohorts()
    for rows in groups:
        _find(rows, "x")["options"]["optimizer_hint"] = {"enabled": True, "axes": [2, 4]}
    _find(groups[2], "x")["options"]["optimizer_hint"] = {"axes": [2, 4], "enabled": True}
    assert build_report(_write(tmp_path, groups), 1).controlled.n == 3
    _find(groups[3], "x")["options"]["optimizer_hint"] = {"axes": [4, 2], "enabled": True}
    report = build_report(_write(tmp_path, groups), 1)
    assert report.controlled.n == 2
    assert report.flags["x"] == (_Finding.EXTENSION,)


def test_reject_non_object_timing_and_unknown_tier(tmp_path: Path) -> None:
    groups = _cohorts()
    paths = _write(tmp_path, groups)
    paths[0].write_text(json.dumps({"entries": [dict(_entry("x", 1), timing=[])]}))
    with pytest.raises(ValueError, match="requires an object"):
        build_report(paths, 1)
    _find(groups[0], "x")["tier"] = "not_a_tier"
    with pytest.raises(ValueError, match="unknown tier"):
        build_report(_write(tmp_path, groups), 1)
