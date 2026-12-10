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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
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
