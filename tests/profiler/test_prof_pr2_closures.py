# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU regressions for the profiler benchmark, repro, and ABI audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.abi.token_budget import estimate_tokens
from mindie_agent.profiler.bench.campaign_store import seal_payload
from mindie_agent.profiler.bench.l0_presets import _l0_case
from mindie_agent.profiler.cli.main import main, run_cli

pytestmark = pytest.mark.tier1
_REPO = Path(__file__).resolve().parents[2]


def _run(*argv: str, cwd: Path = _REPO, env: tuple[tuple[str, str], ...] = ()) -> str:
    result = run_owned(ProcessSpec(argv=argv, cwd=cwd, deadline=Deadline.from_timeout(15),
                                   env_overrides=env))
    assert result.exit_code == 0, result.stderr.decode()
    return result.stdout.decode()


def _run_profiler(capsys, *argv: str) -> dict:
    assert main(list(argv)) == 0
    return json.loads(capsys.readouterr().out)


def test_fabric_single_rank_baseline_and_a2_mesh(capsys, tmp_path):
    flags = ("fabric-probe", "--world-size", "1", "--ranks-per-node", "1", "--nodes", "1")
    plan = _run_profiler(capsys, *flags, "--dry-run")
    assert (plan["status"], plan["world_size"], plan["ops"]) == ("admitted", 1, ["tensor_copy"])
    assert all(item["tier"] == "local_memory" for item in plan["admitted"])
    receipt = _run_profiler(capsys, *flags, "--target", "local", "--allow-cpu-smoke")
    assert receipt["status"] == "cpu_smoke"
    assert (receipt["rank"], receipt["input_bytes"], receipt["qualified"]) == (0, 4096, False)

    script = tmp_path / "probe.py"
    a2 = _run_profiler(capsys, "fabric-probe", "--world-size", "8", "--ranks-per-node", "8",
                       "--nodes", "1", "--sku", "ascend910b4", "--dry-run")
    assert a2["placement"] == "a2_hccs_8p_mesh"
    mesh = {tier["tier"]: tier for tier in a2["tiers"]}["a2_hccs_mesh_8p"]
    assert (mesh["ranks"], mesh["rails"]) == (list(range(8)), 7)
    assert a2["physical_verification"] is False
    emitted = _run_profiler(capsys, *flags, "--script", str(script), "--dry-run")
    worker = json.loads(_run(sys.executable, "-I", str(script), "--dry-run", cwd=tmp_path))
    assert worker["world_size"] == 1
    assert emitted["syntax_ok"] is True
    assert worker["plan_id"] == plan["plan_id"]


def test_fabric_heldout_mape_uses_actual_latency(tmp_path):
    rows = [
        {"tier": "intra_node_hccs", "op": "all_reduce", "bytes": size, "latency_us": latency, "split": "train"}
        for size, latency in ((4096, 9), (8192, 13), (16384, 21), (65536, 69), (131072, 133), (262144, 261))
    ]
    rows.append({**rows[0], "bytes": 32768, "latency_us": 74, "split": "heldout"})
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps(rows), encoding="utf-8")
    output = tmp_path / "fit.json"
    assert main(["fabric-probe", "--samples", str(samples), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["tiers"]["intra_node_hccs"]["operations"]["all_reduce"]["holdout_mape_pct"] == 50.0


def test_bench_matmul_uses_sealed_dimensions(capsys, tmp_path):
    sku = "Ascend950DT_9582"
    case = _l0_case(1, sku, "DAV_3510", "aclgraph", (
        2, "matmul", "aclnnMatmul", "bf16", {"m": 2, "k": 6144, "n": 6144}, "KN",
        "train", {"work_flops": 62_914_560},
    ))
    plan = seal_payload({"schema": "mindie-bench-plan/2", "sku": sku, "soc_arch": "DAV_3510",
                         "stage": "s0_local", "world_size": 1, "cases": [case]}, "plan_sha256")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    receipt = _run_profiler(capsys, "bench", "run-plan", "--plan", str(path),
                            "--campaign-dir", str(tmp_path / "campaign"), "--dry-run")
    assert receipt["plan_sha256"] == plan["plan_sha256"]
    assert receipt["cases"][0]["work_flops"] == 150_994_944


def test_abi_receipts_measure_lists_and_cards_against_250_tokens(capsys):
    def inspect(*flags: str) -> dict:
        assert run_cli(["inspect-op-abi", *flags, "--json"]) == 0
        return json.loads(capsys.readouterr().out)["payload"]

    default = inspect("--list")
    oversized = inspect("--list", "--page", "1", "--page-size", "5")
    card = inspect("aclnnMatmul")
    assert default["items"][0]["op"] == oversized["items"][0]["op"]
    assert default["receipt"]["token_estimate"] == estimate_tokens(default) <= 250
    assert default["receipt"]["within_budget"] is True
    assert oversized["receipt"]["token_estimate"] == estimate_tokens(oversized) > 250
    assert oversized["receipt"]["within_budget"] is False
    assert card["receipt"]["token_limit"] == 250
    assert card["receipt"]["token_estimate"] == estimate_tokens(card) <= 250
    assert card["receipt"]["within_budget"] is True


def test_aclgraph_redacts_account_qualified_source_error(capsys):
    path = "/home/testuser/private-capture"
    assert main(["aclgraph", "diagnose", "--root", path, "--source", "trace"]) == 2
    stderr = capsys.readouterr().err
    assert "[path]" in stderr
    assert path not in stderr
    assert "testuser" not in stderr
