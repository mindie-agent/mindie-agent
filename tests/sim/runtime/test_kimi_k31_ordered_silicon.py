# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise strict occurrence parity with recorded profiler rows and the real CLI."""

import json
import sys
from pathlib import Path

import pytest
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.schema.step import OriginStepEvaluation, OriginStepRow, StepRequest
from scripts.dev.audit_stage_e_launch_parity import (
    Launch,
    compare_launches,
    plan_launches,
    read_device_types,
)
from scripts.dev.kimi_k31_ordered_oracle import _ORACLE, _positive_input, load_oracle

_ROOT = Path(__file__).resolve().parents[3]
_CAPTURE = (
    _ROOT / "tests/profiler/fixtures/trace_structure/cann/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
)


@pytest.fixture
def captured_launches() -> tuple[Launch, ...]:
    rows = read_device_types(_CAPTURE)
    for index in range(len(rows) - 2):
        window = rows[index:index + 3]
        if tuple(row.symbol for row in window) == ("Cast", "Slice", "Cast"):
            return window
    raise AssertionError("recorded Cast, Slice, Cast window is missing")


def test_per_operator_error_cannot_cancel(captured_launches: tuple[Launch, ...]) -> None:
    first, middle, last = captured_launches
    assert first.duration_us and middle.duration_us and last.duration_us
    delta = middle.duration_us / 2
    predicted = (
        first._replace(duration_us=first.duration_us + delta),
        middle._replace(duration_us=middle.duration_us - delta),
        last,
    )
    comparison = compare_launches(predicted, captured_launches)
    assert comparison["passed"]
    total = first.duration_us + middle.duration_us + last.duration_us
    assert comparison["observed_work_us"] == pytest.approx(total)
    assert comparison["absolute_work_error_us"] == pytest.approx(2 * delta)
    assert comparison["operator_l1_pct"] == pytest.approx(200 * delta / total)


def test_abi_expansion_charges_one_parent_once(captured_launches: tuple[Launch, ...]) -> None:
    first, middle, last = captured_launches
    assert first.duration_us and middle.duration_us and last.duration_us
    service = first.duration_us + middle.duration_us
    parent = tuple(row._replace(duration_us=service, parent=0) for row in (first, middle))
    assert compare_launches((*parent, last), captured_launches)["operator_l1_pct"] == 0
    assert compare_launches(parent, captured_launches)["absolute_work_error_us"] == last.duration_us
    assert compare_launches((*parent, last), (first, middle))["absolute_work_error_us"] == last.duration_us
    assert compare_launches((first._replace(duration_us=None),), (first,))["operator_l1_pct"] is None


def test_adjacent_cast_slice_swap_fails(captured_launches: tuple[Launch, ...]) -> None:
    cast_first, slice_op, cast_last = captured_launches
    assert compare_launches(captured_launches, captured_launches)["passed"]
    comparison = compare_launches((slice_op, cast_first, cast_last), captured_launches)
    assert not comparison["passed"]
    assert not comparison["exact_ordered_match"]
    assert comparison["lcs_length"] == 2
    first = comparison["first_divergence"]
    assert first is not None
    assert (first["idx"], first["sil_op"], first["sim_op"]) == (0, "Cast", "Slice")


def test_repeated_cast_dtype_change_fails(captured_launches: tuple[Launch, ...]) -> None:
    changed = captured_launches[-1]._replace(output_dtypes=("fp16",))
    comparison = compare_launches((*captured_launches[:-1], changed), captured_launches)
    assert not comparison["passed"]
    assert comparison["lcs_length"] == 2
    first = comparison["first_divergence"]
    assert first is not None
    assert (first["idx"], first["sil_op"], first["sim_op"]) == (2, "Cast", "Cast")
    assert first["differing_fields"] == ["output_dtypes"]


def test_dropped_tail_launch_fails(captured_launches: tuple[Launch, ...]) -> None:
    comparison = compare_launches(captured_launches[:-1], captured_launches)
    assert not comparison["passed"]
    assert comparison["lcs_length"] == 2
    assert comparison["missing"] == {"Cast": 1}
    assert comparison["missing_duration_us"] == captured_launches[-1].duration_us
    first = comparison["first_divergence"]
    assert first is not None
    assert (first["idx"], first["sil_op"], first["sim_op"]) == (2, "Cast", None)


def test_opaque_stream_handles_do_not_change_signature_parity(captured_launches: tuple[Launch, ...]) -> None:
    mapping = {stream: str(index + 45) for index, stream in enumerate(dict.fromkeys(
        row.stream for row in captured_launches
    ))}
    renamed = tuple(row._replace(stream=mapping[row.stream]) for row in captured_launches)
    comparison = compare_launches(renamed, captured_launches)
    assert comparison["exact_ordered_match"]
    assert comparison["stream_topology_matches"]
    assert comparison["stream_pairs_compared"] == len(captured_launches)
    changed = (*renamed[:-1], renamed[-1]._replace(stream="177"))
    comparison = compare_launches(changed, captured_launches)
    assert comparison["exact_ordered_match"]
    assert not comparison["stream_topology_matches"]


@pytest.mark.parametrize("override", ("predicted_launches", "predicted_sequence"))
def test_cli_rejects_caller_prediction(tmp_path: Path, override: str) -> None:
    manifest = tmp_path / "gate.json"
    manifest.write_text(json.dumps({"cases": [{
        "case_id": "injected", "family": "Kimi", "model": "kimi-k3.1", "hardware": "Ascend910_9382",
        "options": {}, "step": {"phase": "decode", "context": 4096, "scope": "model"},
        "captures": {"0": str(_CAPTURE)}, override: 123,
    }]}), encoding="utf-8")
    result = run_owned(ProcessSpec(
        argv=(sys.executable, str(_ROOT / "scripts/dev/audit_stage_e_launch_parity.py"), str(manifest)),
        deadline=Deadline.from_timeout(10),
    ))
    assert result.exit_code == 2
    assert f"caller-supplied prediction is forbidden: {override}".encode() in result.stderr


def test_device_expansion_comes_from_native_plan() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_case("qwen3-0.6b", "Ascend910_9382", options={"layers": 1, "admission_mode": mode})
    step = StepRequest(phase="decode", tokens=1, context=64, sequences=1, scope="model", admission_mode=mode)
    result = evaluate_step(case, step)
    assert isinstance(result, OriginStepEvaluation)
    launches = plan_launches(result.physical_plan, result.evaluated_origin, 0)
    assert launches
    graph_order = tuple(
        symbol for row in result.operators if isinstance(row, OriginStepRow) and row.occurrence.rank.value == 0
        for symbol in row.physical_kernel.abi_binding.device_kernel_expansion
    )
    assert tuple(row.symbol for row in launches) == graph_order
    assert any(row.input_dtypes and row.output_shapes for row in launches)


@pytest.mark.skipif(not _ORACLE.is_file(), reason="requires the sealed U133 archive")
def test_sealed_variable_batches_use_silicon_evidence() -> None:
    entries = load_oracle(_ORACLE)
    variable = [entry for entry in entries if entry["effective_bs_alert"] is not None]
    assert len(variable) == 12
    for entry in variable:
        meta, alert = entry["capture_meta"], entry["effective_bs_alert"]
        assert meta is not None and alert is not None
        options, request = _positive_input(entry, meta, {})
        assert request.sequences == alert["effective_bs_per_dp_verified"]
        assert request.sequences != alert["bs_per_dp_declared"]
        assert options["concurrency"] == alert["concurrency_declared"]


def test_truth_pool_separates_scopes_and_prevents_coverage_loss(
    captured_launches: tuple[Launch, ...], tmp_path: Path,
) -> None:
    import gzip

    from scripts.dev.audit_sim_truth_pool import audit, read_pool

    # Real device events, with the intermediate Slice deliberately omitted.
    first, middle, last = captured_launches
    assert first.duration_us and middle.duration_us and last.duration_us
    total = first.duration_us + middle.duration_us + last.duration_us
    observed = compare_launches((first, last), captured_launches)
    gap = -100.0 * middle.duration_us / total
    ts = {
        "tier": "TS", "status": "PASS", "passed": False, "model_key": "kimi-k3.1",
        "pool_entry_id": "launch-window", "hw_sku": "Ascend910_9362", "comparison": observed,
        "timing": {"target_ape_pct": -gap, "target_signed_pct": gap,
                   "fwd_ape_pct": 0, "fwd_signed_pct": 0},
    }
    rows = [
        ts,
        dict(ts, tier="STR", pool_entry_id="structure"),
        dict(ts, status="SKIPPED_TRACE_NOT_OK", pool_entry_id="no-trace"),
        dict(ts, tier="NGP", status="NGP_EXPECTED_REJECTION", pool_entry_id="expected"),
        dict(ts, pool_entry_id="forward-only", timing={"fwd_ape_pct": 0, "fwd_signed_pct": 0},
             comparison=compare_launches(captured_launches, captured_launches)),
    ]
    source = tmp_path / "pool.json.gz"
    with gzip.open(source, "wt", encoding="utf-8") as fh:
        json.dump({"entries": rows}, fh)
    pool = read_pool(source)
    blind = audit(pool)
    assert blind["ts"] == 2 and blind["exact_ordered"] == 1
    assert blind["first_divergences"] == [{"observed": "Slice", "predicted": "Cast", "count": 1}]
    assert not {"timing", "operator_work", "step", "clocks"} & blind.keys()
    report = audit(pool, timing=True)
    assert report["clocks"] == {"fwd": 1, "target": 1}
    assert report["step"] == {"count": 0}
    assert report["operator_work"] == {"measured": 2, "unavailable": 0, "l1_pct": pytest.approx(-gap / 2)}
    assert "incomplete full-pool or successful TS coverage" in audit(
        pool, baseline=pool, require_full=True, timing=True,
    )["issues"]
    with pytest.raises(ValueError, match="ID mismatch"):
        audit({"structure": pool["structure"]}, baseline=pool)
    dropped = {**pool, "launch-window": dict(ts, status="ERROR")}
    assert audit(dropped, baseline=pool)["issues"] == ["lost execution launch-window"]
    changed = {**pool, "launch-window": dict(ts, timing={"fwd_ape_pct": 0, "fwd_signed_pct": 0})}
    with pytest.raises(ValueError, match="clock changed"):
        audit(changed, baseline=pool)
    for bad in (True, float("nan"), float("inf"), -1.0):
        malformed = {**pool, "launch-window": dict(ts, timing={"target_ape_pct": bad, "target_signed_pct": gap})}
        with pytest.raises(ValueError):
            audit(malformed, timing=True)
    with gzip.open(source, "wt", encoding="utf-8") as fh:
        json.dump({"entries": [ts, ts]}, fh)
    with pytest.raises(ValueError, match="duplicate"):
        read_pool(source)
