# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict comparison of explicit step windows through the profiler CLI."""

import json

import pytest
from mindie_agent.cli import main
from tests.profiler.test_profiler_compare import FULL_SCENE
from tests.profiler.test_profiler_core import RANK0_ID, STEP4, build_db, rank0_events


@pytest.mark.parametrize("input_kind", ["roots", "summaries"])
def test_strict_cli_rejects_shifted_windows_on_same_unhashed_source(tmp_path, capsys, input_kind):
    shift = 272_000
    events = rank0_events()
    shifted_events = [{**event, "start": event["start"] + shift, "end": event["end"] + shift} for event in events]
    root = tmp_path / "trace"
    build_db(root / RANK0_ID / "ASCEND_PROFILER_OUTPUT" / "ascend_pytorch_profiler_0.db", events + shifted_events)
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(FULL_SCENE), encoding="utf-8")

    inputs = []
    for side, offset in (("baseline", 0), ("candidate", shift)):
        steps = tmp_path / f"{side}-steps.json"
        steps.write_text(json.dumps({"time_unit": "ns", "steps": [
            {"step": STEP4.step, "start": STEP4.start_ns + offset, "end": STEP4.end_ns + offset},
        ]}), encoding="utf-8")
        if input_kind == "roots":
            inputs.extend([f"--{side}-root", str(root), f"--{side}-steps-file", str(steps),
                           f"--{side}-scene-file", str(scene)])
        else:
            summary = tmp_path / f"{side}.json"
            assert main(["profiler", "analyze", "--root", str(root), "--steps-file", str(steps),
                         "--scene-file", str(scene), "--output", str(summary)]) == 0
            capsys.readouterr()
            source = json.loads(summary.read_text(encoding="utf-8"))["source_identity"]
            assert source["source_fingerprints"][RANK0_ID]["sha256"] is None
            assert source["db_files_sha256"][RANK0_ID] is None
            inputs.append(str(summary))

    assert main(["profiler", "compare", *inputs, "--diff-mode", "strict"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["comparable"] is False
    assert [reason["code"] for reason in result["reasons"]] == ["explicit_window_bounds_mismatch"]
    assert result["reasons"][0]["details"] == {
        "step": STEP4.step, "rank_id": RANK0_ID,
        "baseline": [STEP4.start_ns, STEP4.end_ns],
        "candidate": [STEP4.start_ns + shift, STEP4.end_ns + shift],
    }
