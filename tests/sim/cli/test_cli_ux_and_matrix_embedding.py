# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 regressions for public Sim CLI copy and matrix embedding replay."""

import json

import pytest
from mindie_agent.cli import main

pytestmark = pytest.mark.tier0

EXTRA_ROUTES = (
    ("extensions",),
    ("extensions", "list"),
    ("extensions", "inspect"),
    ("predict", "service"),
    ("predict", "step"),
    ("predict", "tiers"),
    ("predict", "call"),
    ("inspect", "case"),
    ("inspect", "structure"),
    ("compare", "skus"),
    ("compare", "study"),
    ("compare", "cohorts"),
    ("obs", "inventory"),
    ("obs", "index"),
    ("obs", "find"),
    ("obs", "rows"),
    ("obs", "validate"),
    ("obs", "accuracy"),
    ("obs", "compare-calls"),
    ("obs", "scoreboard"),
    ("obs", "subgraph-parity"),
    ("obs", "bench-packets"),
    ("obs", "diff-campaigns"),
    ("calibrate", "record"),
    ("calibrate", "bind-profiler"),
    ("doctor", "remote"),
)
STALE_COPY = ("7337", "T03", "mindie-sim ", "remote-dev", "3-step")


def test_doctor_no_compile_emits_readiness_json(capsys):
    rc = main(["sim", "doctor", "--no-compile", "--json"])
    captured = capsys.readouterr()
    assert rc == 0, captured
    result = json.loads(captured.out)
    assert result["schema"] == "mindie.result/1"
    assert result["exit_code"] == 0
    assert result["payload"]["command"] == "doctor"
    assert "runtime_environment" in result["payload"]
    assert "mindie-sim" not in captured.out + captured.err


@pytest.mark.case_timeout(90)
def test_matrix_llama_embedding_replays_for_both_concurrencies(capsys):
    rc = main([
        "sim", "matrix", "--models", "llama-3.1-8b", "--layers", "2",
        "--phases", "decode", "--seq-range", "2048", "--concurrencies", "1,8",
        "--parallel-arms", "tp1", "--stages", "after", "--no-fabric", "--stdout-only",
        "--allow-slow-local", "--admission-mode", "uncertified_structural_probe",
    ])
    captured = capsys.readouterr()
    assert "MATRIX_OPERATOR_MICROARCH_REQUIRED:embedding" not in captured.out + captured.err
    assert rc == 0, captured
    result = json.loads(captured.out)
    assert result["exit_code"] == 0
    assert result["payload"]["status"] == "ok"
    assert result["payload"]["step_count"] == 2
    assert result["payload"]["row_count"] > 0


def test_sim_help_and_schemas_have_no_stale_copy(capsys):
    assert main(["sim", "--schema"]) == 0
    root = json.loads(capsys.readouterr().out)
    routes = ((), *((name,) for name in root["subcommands"]), *EXTRA_ROUTES)
    for route in routes:
        for flag in ("--help", "--schema"):
            argv = ["sim", *route, flag]
            rc = main(argv)
            captured = capsys.readouterr()
            assert rc == 0, (argv, captured)
            assert captured.out and not captured.err, (argv, captured)
            assert all(token not in captured.out for token in STALE_COPY), (argv, captured.out)
            if flag == "--schema":
                assert json.loads(captured.out)["schema"] == "mindie-cli-schema/1", argv
