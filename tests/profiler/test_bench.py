# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
import symtable
import sys

import pytest
from mindie_agent.contracts.matrix import verify_bench_plan_wire
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench import campaign_runner
from mindie_agent.profiler.bench.campaign_store import seal_payload
from mindie_agent.profiler.bench.l0_presets import build_l0_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError


def _process(*argv):
    return run_owned(ProcessSpec(argv=(sys.executable, *argv), deadline=Deadline.from_timeout(15)))


def test_matrix_ingress_verifies_required_seal_before_reconstruction():
    raw = build_l0_plan(domains=[1])
    clean = campaign_runner.normalize_plan(raw)
    assert clean["plan_sha256"] == verify_bench_plan_wire(raw)
    assert clean["reverse_index"] == raw["reverse_index"]
    for original, reconstructed in zip(raw["cases"], clean["cases"], strict=True):
        assert reconstructed["case_id"] == original["case_id"]
        assert reconstructed["capture_mode"] == original["canonical_key"]["capture_mode"]
    with pytest.raises(ProfilerUsageError, match="sha256_missing"):
        campaign_runner.normalize_plan({key: value for key, value in raw.items() if key != "plan_sha256"})
    raw["cases"][0]["work_bytes"] = 42
    with pytest.raises(ProfilerUsageError, match="sha256_mismatch"):
        campaign_runner.normalize_plan(raw)
    with pytest.raises(ProfilerUsageError, match="expected JSON object"):
        campaign_runner.normalize_plan([])


def test_two_rank_probe_module_and_script_deliver_same_plan(tmp_path):
    script = tmp_path / "probe.py"
    plan = tmp_path / "fabric.json"
    bench_plan = tmp_path / "matrix.json"
    campaign = tmp_path / "campaign"
    proc = _process("-m", "mindie_agent.profiler.bench.fabric_probe", "--world-size", "2",
                    "--ranks-per-node", "2", "--dies-per-package", "2", "--dry-run",
                    "--script", str(script), "--plan", str(plan), "--emit-bench-plan", str(bench_plan),
                    "--campaign-dir", str(campaign))
    assert proc.exit_code == 0, proc.stderr.decode()
    script_rc = _process(str(script), "--dry-run", "--campaign-dir", str(campaign))
    assert script_rc.exit_code == 0, script_rc.stderr.decode()
    receipt = json.loads(script_rc.stdout)
    emitted_plan = json.loads(plan.read_text())
    matrix = json.loads(bench_plan.read_text())
    assert receipt["plan_id"] == emitted_plan["plan_id"] == matrix["plan_id"]
    assert receipt["case_count"] == emitted_plan["case_count"] == len(matrix["cases"]) == 36
    assert verify_bench_plan_wire(matrix)
    emitted_source = script.read_text(encoding="utf-8")
    symbols = symtable.symtable(emitted_source, script.name, "exec")
    assert symbols.lookup("_LOGGER").is_assigned()
    cleanup = next(scope for scope in symbols.get_children() if scope.get_name() == "_retry_cleanup")
    assert cleanup.lookup("_LOGGER").is_global()
    assert not campaign.exists()


def test_a5_sku_alias_and_positive_limit(tmp_path, capsys):
    campaign = tmp_path / "campaign"
    args = ["--sku", "a5", "--campaign-dir", str(campaign), "--dry-run"]
    assert campaign_runner.main_sku([*args, "--limit", "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["sku"] == "Ascend950DT_9582"
    assert receipt["case_count"] == 1
    with pytest.raises(ProfilerUsageError, match="bench_limit_invalid"):
        campaign_runner.main_sku([*args, "--limit", "0"])
    assert not campaign.exists()




def test_non_writer_dry_run_emits_rank_receipt_without_shared_output(tmp_path, capsys, monkeypatch):
    plan_path = tmp_path / "plan.json"
    campaign = tmp_path / "campaign"
    output = tmp_path / "shared.json"
    raw = build_l0_plan(domains=[1], capture_modes=("eager", "aclgraph"))
    plan_path.write_text(json.dumps(seal_payload({**raw, "world_size": 2}, "plan_sha256")))
    monkeypatch.setenv("RANK", "1")
    assert campaign_runner.main(["--plan", str(plan_path), "--campaign-dir", str(campaign),
                                 "--out", str(output), "--execution-mode", "eager", "--dry-run"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["rank"] == 1
    assert receipt["world_size"] == 2
    expected_case_ids = [case["case_id"] for case in raw["cases"] if case["capture_mode"] == "eager"]
    assert receipt["case_count"] == len(expected_case_ids)
    assert [(case["case_id"], case["capture_mode"]) for case in receipt["cases"]] == [
        (case_id, "eager") for case_id in expected_case_ids
    ]
    assert not output.exists()
    assert not campaign.exists()


def test_cpu_smoke_names_backend_and_measured_operation(tmp_path, capsys):
    assert campaign_runner.main_sku(["a5", "--limit", "1", "--allow-cpu-smoke",
                                     "--campaign-dir", str(tmp_path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["backend"] == "cpu"
    assert receipt["measured_operation"] == "host_memory_copy"
    assert receipt["host_elapsed_ns"] > 0
    assert receipt["qualified"] is False
