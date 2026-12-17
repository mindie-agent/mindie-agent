# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capture a warmed-up BF16 projection and residual on one assigned Ascend die."""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import cast

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design.api import emit_lean_certificate, envelope
from mindie_agent.integrations.api import TraceWindow, reconcile_feature_trace
from mindie_agent.profiler.capture.collector_evidence import make_text_profiler, text_profile_output
from mindie_agent.profiler.reconcile.ingest import read_kernel_details

M = 32
WIDTH = 4096


def _capture(root: Path) -> None:
    # Only the worker process imports the target NPU runtime.
    torch = import_module("torch")
    ascend = import_module("torch_npu")
    ascend.npu.set_device(0)
    sku = ascend.npu.get_device_name(0)
    (root / "sku.txt").write_text(sku, encoding="utf-8")
    x = torch.ones((M, WIDTH), device="npu", dtype=torch.bfloat16)
    w = torch.ones((WIDTH, WIDTH), device="npu", dtype=torch.bfloat16)
    for _ in range(5):
        y = torch.mm(x, w) + x
    ascend.npu.synchronize()
    with make_text_profiler(
        ascend, root / "capture", aic_metrics="PipeUtilization", data_simplification=True
    ):
        y = torch.mm(x, w) + x
        ascend.npu.synchronize()
    assert tuple(y.shape) == (M, WIDTH)
    assert "mindie_agent.sim" not in sys.modules


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1", reason="needs an assigned Ascend device"
)
def test_fresh_ascend_profile_reconciles_with_the_projected_layer(tmp_path: Path) -> None:
    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert visible and all(x.isdecimal() for x in visible)
    run = run_owned(
        ProcessSpec(
            (sys.executable, str(Path(__file__).resolve()), str(tmp_path)),
            Deadline.from_timeout(75),
            cwd=tmp_path,
            env_overrides=(
                ("TMPDIR", str(tmp_path)),
                (
                    "PYTHONPATH",
                    os.pathsep.join(
                        (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", ""))
                    ),
                ),
            ),
        )
    )
    assert not run.timed_out and run.exit_code == 0, (run.stdout + run.stderr).decode(
        errors="replace"
    )
    sku = envelope((tmp_path / "sku.txt").read_text(encoding="utf-8")).sku
    path = text_profile_output(tmp_path / "capture") / "kernel_details.csv"
    rows = read_kernel_details(path, rank_csvs=())
    assert any(r.family == "matrix" for r in rows)
    assert any(r.family == "elementwise" for r in rows)
    request: dict[str, object] = {
        "model": {
            "hidden": WIDTH,
            "layers": [{"matrices": [{"role": "linear", "rows": WIDTH, "cols": WIDTH}]}],
        },
        "workload": {"batch": 1, "input_tokens": M, "output_tokens": 1},
        "hardware": {"sku": sku, "devices": 1},
        "features": {},
        "quant_recipes": ["BF16"],
        "slo": {"ttft_ns": 10000000, "tpot_ns": 10000000},
    }
    window = TraceWindow("prefill", "rows", 0, len(rows), "layers", 0, 1)
    result = reconcile_feature_trace(path, request, window)
    totals = cast(dict[str, int], result["end_to_end"])
    assert totals["wall_ns"] == totals["busy_ns"] + totals["host_launch_bubble_ns"]
    assert totals["implementation_fusion_tax_ns"] > 0
    groups = result["charges"]
    (matrix,) = [x for x in groups if x["category"] == "linear"]
    assert matrix["alignment"] == "occurrence"
    assert cast(dict[str, int], matrix["theory"])["optimistic_ns"] > 0
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    (tmp_path / "report.json").write_text(json.dumps(result), encoding="utf-8")
    (tmp_path / "Replay.lean").write_text(emit_lean_certificate(result), encoding="utf-8")


if __name__ == "__main__":
    _capture(Path(sys.argv[1]))
