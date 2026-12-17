# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real CLI, terminal and worker wire paths for partial simulation grids."""

from __future__ import annotations

import os
from contextlib import redirect_stderr
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as root_cli_main
from mindie_agent.contracts.sim_outcome import SimDomainError
from mindie_agent.core.dfx_progress import SIM_HEARTBEAT_SCHEMA
from mindie_agent.core.outcome import ExitCode
from mindie_agent.integrations.api import PlainJsonValue
from mindie_agent.integrations.sim_adapter import DomainOutcome, _decode_domain_receipt, run_cli
from mindie_agent.sim.cli.ceiling import _CoverageStatus
from mindie_agent.sim.cli.commands import _build_sweep_candidates, _SweepEstimate, _SweepProgress
from mindie_agent.sim.cli.inputs import build_spec_and_receipt
from mindie_agent.sim.cli.parser import SimCommand, SweepMode, parse_cli_args
from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission
from mindie_agent.sim.schema.json_wire import decode_json_object, wire_array, wire_mapping

pytestmark = pytest.mark.tier1

_SWEEP = (
    "sweep", "--model", "qwen3-30b-a3b", "--hardware", "Ascend910B4", "--mode", "service",
    "--concurrency", "8,16,32", "--prompt-len", "128000", "--prefix-len", "121600", "--output-len", "1024",
    "--tp", "1,2,4", "--dp=1,2,4", "--ep", "1,2,4", "--sp", "auto", "--jobs", "1",
    "--admission-tier", "structural_probe", "--budget-s", "0.000001", "--allow-slow-local",
)


def test_service_axes_and_lengths_reach_all_candidates() -> None:
    args = parse_cli_args(_SWEEP)
    base, _ = build_spec_and_receipt(args)
    candidates = _build_sweep_candidates(args, base)
    assert args.mode is SweepMode.SERVICE
    assert len(candidates) == 81
    assert len({label for label, _ in candidates}) == len(candidates)
    assert {spec.workload.concurrency for _, spec in candidates} == {8, 16, 32}
    for _, spec in candidates:
        assert spec.workload.prompt_tokens == 128000
        assert spec.workload.prefix_tokens == 121600
        assert spec.workload.output_tokens == 1024
    with pytest.raises(SystemExit):
        parse_cli_args((*_SWEEP, "--tp-grid", "2,4"))


@pytest.mark.parametrize("stdout_only", [False, True])
def test_budget_exit_preserves_result_and_initial_eta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stdout_only: bool,
) -> None:
    destination = tmp_path / "sweep.json"
    rc = run_cli((*_SWEEP, "--out", str(destination), "--json", *(("--stdout-only",) if stdout_only else ())))
    output = capsys.readouterr()
    assert rc == ExitCode.DOMAIN_GATE_3, output
    envelope = decode_json_object(output.out)
    document = wire_mapping(envelope["payload"], "partial")
    assert document["domain_outcome"] == DomainOutcome.PARTIAL
    assert document["error_code"] == envelope["error_code"] == SimDomainError.BUDGET_EXHAUSTED
    receipt = wire_mapping(document["coverage_receipt"], "coverage")
    assert receipt["total_candidates"] == 81
    assert receipt["completed_candidates"] == document["candidate_count"] == len(wire_array(document["points"], "points"))
    assert "pareto_labels" in document and "recommended" in document
    assert receipt["eta_exceeds_budget"] is True
    assert destination.exists() is not stdout_only
    if not stdout_only:
        assert decode_json_object(destination.read_text(encoding="utf-8")) == document
    heartbeats = [decode_json_object(line) for line in output.err.splitlines()]
    assert all(item["schema"] == SIM_HEARTBEAT_SCHEMA for item in heartbeats)
    first = heartbeats[0]
    assert first["completed"] == 0 and first["total"] == 81
    expected = evaluate_preflight_admission(
        SimCommand.SWEEP, candidate_count=2 * 81, safe_workers=1, c11_active=first["c11_active"] is True,
        budget_s=1e-6,
    )
    assert first["eta_s"] == expected.estimated_local_eta_s == receipt["estimated_local_eta_s"]


def test_partial_receipt_preserves_completed_predictions_and_frontier() -> None:
    document: dict[str, PlainJsonValue] = {
        "domain_outcome": DomainOutcome.PARTIAL.value, "error_code": "SIM_BUDGET_EXHAUSTED",
        "candidate_count": 1, "points": [{"label": "tp=1", "span_ns": 1234}],
        "pareto_labels": ["tp=1"], "recommended": "tp=1", "table_sha256": "a" * 64,
        "coverage_receipt": {"status": "partial_budget_exceeded", "total_candidates": 3, "completed_candidates": 1},
    }
    receipt = _decode_domain_receipt(document)
    assert receipt is not None and receipt.outcome is DomainOutcome.PARTIAL
    assert receipt.payload == document


@pytest.mark.parametrize(("budget_s", "stdout_only"), [(1e-12, False), (0.05, False), (1e-12, True)])
def test_ceiling_budget_exit_preserves_coverage_and_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], budget_s: float, stdout_only: bool,
) -> None:
    destination = tmp_path / "ceiling.json"
    rc = root_cli_main([
        "sim", "ceiling", "--model", "qwen3-8b", "--hardware", "a5", "--devices-grid", "1",
        "--contexts", "128:16,256:16,512:16,1024:16", "--layers", "1", "--max-num-seqs", "2",
        "--deployment-mode", "colocated", "--no-auto-calibration", "--budget-s", str(budget_s),
        "--out", str(destination), "--json", *(("--stdout-only",) if stdout_only else ()),
    ])
    output = capsys.readouterr()
    assert rc == ExitCode.DOMAIN_GATE_3, output
    envelope = decode_json_object(output.out)
    assert envelope["exit_code"] == rc and envelope["is_error"] is True
    document = wire_mapping(envelope["payload"], "ceiling")
    assert document["domain_outcome"] == DomainOutcome.PARTIAL
    assert document["error_code"] == envelope["error_code"] == SimDomainError.BUDGET_EXHAUSTED
    coverage = wire_mapping(document["coverage_receipt"], "coverage")
    assert coverage["status"] == _CoverageStatus.PARTIAL_BUDGET_EXCEEDED
    assert coverage["budget_exceeded"] is document["budget_exceeded"] is True
    assert coverage["budget_s"] == budget_s
    assert coverage["total_cells"] == document["total_cells"] == 4
    assert wire_mapping(document["agent_brief"], "brief")["total_cells"] == document["total_cells"]
    points = wire_array(document["points"], "points")
    assert coverage["completed_cells"] == document["completed_cells"] == len(points)
    # A sub-tick deadline can expire before the first solve. With time to
    # enter the solver, preserve its returned point even on partial coverage.
    if budget_s > 1e-12:
        assert 0 < len(points) < 4
        assert wire_mapping(points[0], "point")["context"] == {"prompt_tokens": 128, "output_tokens": 16}
    assert destination.exists() is not stdout_only
    if not stdout_only:
        assert decode_json_object(destination.read_text(encoding="utf-8")) == document


@pytest.mark.skipif(os.name != "posix", reason="Requires a POSIX pseudo-terminal")
@pytest.mark.parametrize("as_json", [False, True])
def test_tty_sweep_heartbeat_obeys_json_switch(as_json: bool) -> None:
    import pty
    import select

    reader, writer = pty.openpty()
    try:
        with (
            os.fdopen(writer, "w", encoding="utf-8") as err,
            redirect_stderr(err),
            _SweepProgress(_SweepEstimate(40.0, 15.0), total=81, workers=16, c11_active=True, as_json=as_json),
        ):
            assert select.select([reader], [], [], 1)[0]
            line = os.read(reader, 4096).decode().strip()
    finally:
        os.close(reader)
    if as_json:
        first = decode_json_object(line)
        assert first["schema"] == SIM_HEARTBEAT_SCHEMA and first["completed"] == 0
        assert first["eta_s"] == 40.0
    else:
        assert "Sweep 0/81" in line and "ETA 40.0s" in line
        assert "budget 15s" in line and "partial results likely" in line
