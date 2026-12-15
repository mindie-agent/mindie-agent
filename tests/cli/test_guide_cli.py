# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-write CLI & progressive loading tests for `mindie-agent guide`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.cli.guide import GUIDE_TOPICS
from mindie_agent.cli.main import main


@pytest.mark.tier0
def test_guide_list_and_show_json_contract(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["guide", "list", "--json"])
    out = capsys.readouterr()
    assert rc == 0 and out.err == ""
    env = json.loads(out.out)
    assert env["schema"] == "mindie.result/1"
    assert env["outcome"] == "succeeded"
    topics = [item["topic"] for item in env["payload"]["topics"]]
    assert topics == [name for name, _ in GUIDE_TOPICS]

    for topic, _ in GUIDE_TOPICS:
        rc = main(["guide", "show", topic, "--json"])
        out = capsys.readouterr()
        assert rc == 0 and out.err == ""
        item = json.loads(out.out)
        assert item["schema"] == "mindie.result/1"
        assert item["payload"]["topic"] == topic
        assert item["payload"]["content"].startswith("# ")


@pytest.mark.tier0
def test_guide_unknown_topic_returns_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["guide", "show", "does-not-exist", "--json"])
    out = capsys.readouterr()
    assert rc == 2 and out.err == ""
    env = json.loads(out.out)
    assert env["schema"] == "mindie.result/1"
    assert env["error_code"] == "UNKNOWN_GUIDE_TOPIC"


@pytest.mark.tier0
def test_guide_schema_and_zero_disk_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    iso = tmp_path / "iso"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(iso / "data"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(iso / "diag"))

    assert main(["guide", "--schema"]) == 0
    schema_obj = json.loads(capsys.readouterr().out)
    assert schema_obj["schema"] == "mindie-cli-schema/1"
    assert schema_obj["command"] == "mindie-agent guide"

    assert main(["guide", "show", "profile"]) == 0
    text = capsys.readouterr().out
    assert "mindie-agent profiler inventory" in text
    assert main(["guide", "show", "bootstrap"]) == 0
    boot_text = capsys.readouterr().out
    assert "work/BOTTLENECKS.md" in boot_text
    assert "acc_holdout" in boot_text
    assert main(["guide", "show", "stack"]) == 0
    stack_text = capsys.readouterr().out
    assert "https://gitcode.com/cann/ops-transformer.git" in stack_text
    assert "https://gitcode.com/cann/hccl.git" in stack_text
    assert "https://gitcode.com/Ascend/AscendNPU-IR.git" in stack_text
    assert "https://github.com/deepseek-ai/DeepGEMM-Ascend.git" in stack_text
    assert "https://github.com/deepseek-ai/DeepEP-Ascend.git" in stack_text
    assert "https://github.com/deepseek-ai/TileKernels.git" in stack_text
    assert "MindIE-LLM" not in stack_text and "MindIE-Motor" not in stack_text
    assert "ASCEND_CUSTOM_OPP_PATH" in stack_text
    assert not iso.exists()
