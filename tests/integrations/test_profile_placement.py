# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Public CLI placement, including an opt-in CPU-only test on a configured remote host."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.outcome import MindieCoreError
from mindie_agent.integrations.profile_analysis import _analysis_receipt
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import execute_offloaded, require_success_json
from mindie_agent.offload.router import route_workload
from mindie_agent.profiler.cli.compare import _parser as compare_parser


def test_worker_failure_after_diagnostics_retains_the_cause(tmp_path: Path) -> None:
    policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain="profiler", command_name="inventory")
    command = (
        "from mindie_agent.profiler.sources import _dfx_trace\n"
        "import pathlib, sys\n"
        "try:\n"
        "    pathlib.Path(sys.argv[1]).read_bytes()\n"
        "finally:\n"
        "    _dfx_trace.emit_sentinel(command='inventory', exit_code=1)\n"
    )
    receipt = execute_offloaded(
        policy, route_workload(policy), (sys.executable, "-B", "-c", command, str(tmp_path / "missing.json")),
        env_overrides=(("MINDIE_DFX_TRACE", "1"),),
    )
    assert receipt.exit_code != 0 and receipt.child_trace_json
    with pytest.raises(MindieCoreError, match="FileNotFoundError") as error:
        require_success_json(receipt)
    assert "__MINDIE_DFX_TRACE__" not in str(error.value)


def test_worker_usage_is_distinct_from_a_damaged_receipt() -> None:
    policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain="profiler", command_name="compare")
    receipt = execute_offloaded(
        policy, route_workload(policy),
        (sys.executable, "-B", "-m", "mindie_agent.profiler", "compare", "a", "b",
         "--request-kind", "mixed", "--guard-reference", "labels"),
        env_overrides=(("MINDIE_DFX_TRACE", "1"),),
    )
    assert receipt.exit_code == 2
    with pytest.raises(MindieCoreError, match="--guard-kind") as error:
        require_success_json(receipt)
    assert error.value.error_code == "OFFLOAD_WORKER_USAGE_ERROR"


@pytest.mark.parametrize("same_prompt", [True, False])
def test_compare_client_worker_returns_drift_or_rejects_load(tmp_path: Path, same_prompt: bool) -> None:
    baseline, candidate = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    row = {
        "kind": "decode", "group": 0, "key": "private", "response_id": "private-response",
        "prompt_tokens": 8, "prompt_sha256": "a" * 64, "finish_reason": "length",
        "start_ns": 0, "first_ns": 1, "last_ns": 3, "end_ns": 4,
        "chunks": [[1, 1], [3, 1]], "token_ids": [8, 9],
    }
    baseline.write_text(json.dumps(row))
    candidate.write_text(json.dumps({
        **row, "token_ids": [8, 10], "prompt_sha256": row["prompt_sha256"] if same_prompt else "b" * 64,
    }))
    options = [str(baseline), str(candidate), "--request-kind", "decode", "--output", str(tmp_path / "pair.json")]
    policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain="profiler", command_name="compare")
    receipt = execute_offloaded(
        policy, route_workload(policy), (sys.executable, "-B", "-m", "mindie_agent.profiler", "compare", *options),
    )
    result = _analysis_receipt("compare", compare_parser().parse_args(options), receipt)
    assert receipt.exit_code == (0 if same_prompt else 3)
    assert result["matched_load"] is same_prompt
    assert result["observed_ratio"] == (1.0 if same_prompt else None)
    assert result["output_mismatches"] == int(same_prompt)
    assert result["baseline_metrics"] == result["candidate_metrics"] == {
        "common_tok_s": 500_000_000, "e2e_tok_s": 500_000_000, "p95_ttft_ms": 1e-6, "p95_tpot_ms": 2e-6,
    }
    assert "baseline" not in result and "private" not in json.dumps(result)


@pytest.mark.parametrize("command", ["inventory", "analyze", "advisor", "kernels", "compare", "correlate", "sql", "export-raw"])
def test_profile_data_target_is_discoverable_locally(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiler", command, "--target", "data-host", "--schema", "--json"]) == 0
    schema = json.loads(capsys.readouterr().out)
    option, = [row for row in schema["options"] if "--target" in row["flags"]]
    assert option["default"] == "local"


@pytest.mark.parametrize(("args", "reason"), [
    (["analyze", "--root", "/trace", "--full-report"], "--output"),
    (["analyze", "--root", "/trace", "--output", "local.json"], "absolute"),
    (["analyze", "--root", "/trace", "--module-trace", "/ok", "--module-trace", "relative"], "absolute"),
    (["analyze", "--root", "/trace", "--sparse-geometry", "relative"], "absolute"),
    (["analyze", "--root", "/trace", "--decode-requests", "relative"], "absolute"),
    (["inventory", "--root", "relative"], "absolute"),
    (["export-raw", "--root", "relative", "--db-only", "--cpu-only"], "absolute"),
    (["inventory", "--phases", "--root", "/trace", "--decode-requests", "relative"], "absolute"),
    (["inventory", "--root", "/trace", "--write-index"], "indexing"),
    (["advisor", "--root", "/trace"], "--output"),
    (["compare", "/a", "/b"], "--output"),
    (["compare", "/a", "/b", "--output", "/diff", "--baseline-structure-file", "relative"], "absolute"),
    (["compare", "/a", "/b", "--output", "/diff", "--request-kind", "load", "--guard-kind", "qa",
      "--guard-reference", "relative"], "absolute"),
    (["compare", "/a", "/b", "--output", "/diff", "--request-kind", "load", "--guard-kind", "qa",
      "--guard-logs", "relative", "/cand"], "absolute"),
    (["compare", "/a", "/b", "--output", "/diff", "--request-kind", "load", "--guard-kind", "qa",
      "--guard-logs", "/base", "relative"], "absolute"),
    (["kernels", "--root", "/trace", "--output-dir", "local"], "absolute"),
    (["correlate", "--root", "/trace"], "--output"),
    (["correlate", "--root", "/trace", "--steps-file", "local", "--output", "/calls"], "absolute"),
    (["sql", "--db", "/trace.db", "--query", "SELECT 1"], "--output"),
    (["sql", "--db", "/trace.db", "--query-file", "local", "--output", "/stats"], "absolute"),
])
def test_invalid_placement_stops_before_dispatch(args: list[str], reason: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiler", *args, "--target", "data-host", "--json"]) == 2
    assert reason in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.parametrize("option", [[], ["--target", "auto"], ["--target", "data-host"]])
def test_bound_task_checks_remote_paths_before_local_io(
    option: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINDIE_TASK_TARGET", "qa-host")
    assert main(["profiler", "inventory", "--root", "relative", *option, "--json"]) == 2
    assert "absolute" in json.loads(capsys.readouterr().out)["message"]


def test_bound_task_refuses_local_analysis(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINDIE_TASK_TARGET", "qa-host")
    assert main(["profiler", "inventory", "--root", "relative", "--target=local", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "TASK_TARGET_LOCAL_FORBIDDEN"


@pytest.mark.live_host
@pytest.mark.skipif(
    not os.environ.get("MINDIE_LIVE_PROFILE_HOST"),
    reason="Set MINDIE_LIVE_PROFILE_HOST to a configured Linux data host",
)
def test_remote_c7_to_local_board(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage a sanitized speculative trace. No installed package or NPU on the worker is required."""
    host = os.environ["MINDIE_LIVE_PROFILE_HOST"]
    if home := os.environ.get("MINDIE_LIVE_PROFILE_CONFIG_HOME"):
        monkeypatch.setenv("MINDIE_CONFIG_HOME", home)
    if ssh := os.environ.get("MINDIE_LIVE_PROFILE_SSH_CONFIG"):
        monkeypatch.setenv("SSH_CONFIG_FILE", ssh)
    assert host not in {"local", "auto"}
    trace = Path(__file__).parents[1] / "profiler/fixtures/trace_structure/speculative/kernel_details.csv"
    work = "/tmp/mindie-profile-" + uuid.uuid4().hex
    raw = work + "/kernel_details.csv"
    report = work + "/c7.json"
    ledger = str(tmp_path / "ledger.sqlite3")

    def run(*args: str) -> dict:
        code = main([*args, "--json"])
        captured = capsys.readouterr()
        assert code == 0, (captured.err[-500:], captured.out[:500])
        return json.loads(captured.out)

    run("remote", "write", "--target", host, "--path", raw, "--content-file", str(trace),
        "--create-dirs", "--mode", "create_only")
    try:
        inventory = run("profiler", "inventory", "--target", host, "--root", work)["payload"]
        assert inventory["location"] == "remote" and inventory["rank_count"] == 1
        summary = run("profiler", "analyze", "--target", host, "--root", work, "--auto-step", "--hash",
                      "--group-by", "kernel", "--output", report)
        assert summary["location"] == "remote" and summary["zero_raw_pull"] is True
        assert summary["window"]["selection_basis"] == "measured_forward"
        assert summary["output"] == report and "window_accounting" not in summary
        assert [c["forward_count"] for c in summary["components"]] == [2, 2]
        assert len(summary["primary_forward_preview"]) == 2
        assert summary["hotspot_count"] >= len(summary["top_kernels"]) > 0
        catalogue = run("profiler", "kernels", "--target", host, "--root", work, "--output-dir", work + "/shapes")
        assert catalogue["calls"] == 24 and catalogue["variants"] > 0
        advice = run("profiler", "advisor", "--target", host, "--root", work,
                     "--auto-step", "--output", work + "/advice.json")
        assert advice["findings_count"] >= len(advice["suggestions"])
        code = main(["profiler", "compare", "--target", host, report, report, "--diff-mode", "strict",
                     "--output", work + "/comparison.json", "--json"])
        comparison = json.loads(capsys.readouterr().out)
        assert code == 3 and comparison["status"] == "not_comparable"
        assert comparison["first_reason"]["code"] == "scene_not_provided"
        plan = ("exp", "task", "plan", "--target", host, "--profile", report, "--ledger", ledger,
                "--baseline", "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "--config-key", "fixed-speculation", "--top", "1")
        preview = run(*plan)["payload"]
        assert preview["profile_sha256"] == summary["profile_sha256"]
        assert host in preview["points"][0]["brief"] and report in preview["points"][0]["brief"]
        receipt = tmp_path / "analysis.json"
        receipt.write_text(json.dumps(summary))
        pinned = (*plan[:5], "--from-analysis", str(receipt), *plan[7:])
        assert run(*pinned)["payload"] == preview
        assert not Path(ledger).exists()
        assert preview["window"] == summary["window"]
        assert hashlib.sha256(trace.read_bytes()).hexdigest() in preview["points"][0]["brief"]
        run("exp", "init", "--ledger", ledger, "--campaign", "offload", "--goal", "decode",
            "--max-runs", "2", "--max-card-seconds", "60")
        assert run(*plan, "--campaign", "offload", "--enqueue")["payload"] == preview
        claim = run("exp", "task", "next", "--ledger", ledger, "--campaign", "offload",
                    "--plan", preview["plan_id"], "--owner", "one")["payload"]
        assert claim["state"] == "claimed" and claim["task"]["brief"] == preview["points"][0]["brief"]
        db = Path(__file__).parents[1] / "profiler/fixtures/structure_module/capture.db"
        db_root = work + "/rank_0_ascend_pt"
        remote_db = db_root + "/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db"
        run("remote", "artifact", "push", "--target", host, "--local-path", str(db),
            "--remote-path", remote_db, "--no-overwrite")
        exported = run("profiler", "export-raw", "--target", host, "--root", db_root, "--db-only", "--cpu-only")
        assert exported["location"] == "remote" and exported["offline_exported_dirs"] == []
        assert exported["db_dir_count"] == 1 and exported["csv_dir_count"] == 0
        phases = run("profiler", "inventory", "--target", host, "--root", remote_db, "--phases")["payload"]
        assert phases["mode"] == "phases" and phases["zero_raw_pull"] is True
        assert phases["ranks"][0]["intervals"] == [] and phases["limitations"]
        counts = run("profiler", "sql", "--target", host, "--db", remote_db,
                     "--query", "SELECT 1 FROM TASK", "--output", work + "/rows.json")
        assert counts["row_count"] == 6 and "rows" not in counts and "query" not in counts
        calls = run("profiler", "correlate", "--target", host, "--root", remote_db,
                    "--full-range", "--output", work + "/calls.json")
        assert calls["selected_task_count"] == 6 and "correlated_calls" not in calls
        assert calls["matched_task_count"] == 0 and calls["unmatched_ratio"] == 1.0
        assert counts["zero_raw_pull"] is calls["zero_raw_pull"] is True
    finally:
        # Profiler also writes its diagnostic metadata beneath this unique test root.
        cleanup = run("remote", "bash", "--target", host, "--command", f"rm -r -- {work}")["payload"]
        assert cleanup["exit_code"] == 0, cleanup["stderr"]
