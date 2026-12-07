# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Exercise profiler command registration through the product entry point."""

import json
import sys

import pytest
from mindie_agent.cli import main
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench.fabric_probe import fabric_plan_to_bench_plan_v2


@pytest.fixture
def capture(tmp_path):
    csv = tmp_path / "kernel_details_rank0.csv"
    csv.write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "0,hcom_allReduce_group,hcom_allReduce,COMMUNICATION,10,10\n"
        "0,MatMul,MatMul,AI_CORE,18,2\n",
        encoding="utf-8",
    )
    return csv


@pytest.mark.tier0
@pytest.mark.parametrize(("leaf", "option"), [
    (("comm",), "--rank-map"),
    (("advisor",), "--root"),
    (("fabric-probe",), "--master-port"),
    (("capture", "summarize"), "--top"),
    (("capture", "http"), "--endpoint"),
    (("capture", "http", "reconcile"), "--receipt"),
    (("bench", "sku"), "--sku"),
])
def test_schema_comes_from_the_executing_profiler_leaf(capsys, leaf, option):
    assert main(["profiler", *leaf, "--schema"]) == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    leaf_schema = json.loads(streams.out)
    assert leaf_schema["command"] == "mindie profiler " + " ".join(leaf)
    assert option in {flag for row in leaf_schema["options"] for flag in row["flags"]}


@pytest.mark.tier0
@pytest.mark.parametrize("path", [
    ("capture", "summarise"), ("capture", "http", "reconclie"), ("bench", "dff"),
    ("aclgraph", "diagose"),
])
def test_nested_schema_rejects_misspelled_commands(capsys, path):
    assert main(["profiler", *path, "--schema", "--json"]) == 2
    streams = capsys.readouterr()
    assert streams.err == ""
    assert json.loads(streams.out)["error_code"] == "INVALID_ARGUMENTS"


@pytest.mark.tier0
def test_public_comm_and_advisor_execute(capsys, capture, tmp_path):
    output = tmp_path / "comm.json"
    assert main(["profiler", "comm", "--root", str(capture), "--full-range", "-o", str(output)]) == 0
    comm = json.loads(output.read_text(encoding="utf-8"))
    assert comm["ranks"]["rank_0"]["collective_counts"] == {"allreduce": 1}
    capsys.readouterr()
    assert main(["profiler", "advisor", "--root", str(capture), "--full-range", "--json"]) == 0
    advice = json.loads(capsys.readouterr().out)
    assert advice["schema_version"] == "mindie-profile-advisor/1"
    assert isinstance(advice["findings"], list)


@pytest.mark.tier0
def test_public_fabric_dry_run_matches_module_and_writes_output(capsys, tmp_path):
    output = tmp_path / "fabric.json"
    flags = ("--world-size", "2", "--dry-run")
    assert main(["profiler", "fabric-probe", *flags]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(fabric_plan_to_bench_plan_v2(plan, sku="declared")["cases"]) == 36
    assert main(["profiler", "fabric-probe", *flags, "--output", str(output)]) == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["plan_id"] == plan["plan_id"]
    for name in ("mindie_agent.profiler", "mindie_agent.profiler.cli", "mindie_agent.profiler.bench.fabric_probe"):
        module = run_owned(ProcessSpec(
            (sys.executable, "-m", name, *(() if name.endswith("fabric_probe") else ("fabric-probe",)), *flags),
            Deadline.from_timeout(20),
        ))
        assert module.exit_code == 0, module.stderr
        assert module.stderr == b""
        assert json.loads(module.stdout)["plan_id"] == plan["plan_id"]
