# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P-RT streaming memory ceiling verification (<= 512 MiB RSS)."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

import pytest
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.segment import iter_chrome_rows
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import export_sim_case


def _rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


@pytest.mark.tier1
def test_large_csv_trace_and_sim_export_stay_within_512mib_rss(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csv_run" / "rank_0" / "ASCEND_PROFILER_OUTPUT"
    csv_dir.mkdir(parents=True)
    csv_path = csv_dir / "kernel_details.csv"
    with csv_path.open("w", encoding="utf-8") as fp:
        fp.write("Name,Type,Accelerator Core,Start Time(us),Duration(us),Step Id\n")
        t_us = 1000.0
        for idx in range(50_000):
            op = "FlashAttentionScore" if idx % 3 == 0 else "MatMulV2"
            fp.write(f"{op},{op},AI_CORE,{t_us:.3f},25.0,{idx // 10_000}\n")
            t_us += 30.0

    report = analyze_profile(tmp_path / "csv_run", source="csv", full_range=True)
    assert report["top_hotspot_kernels"]
    with use_sim_export_services(_sim_export_services()):
        sim_case = export_sim_case(
            tmp_path / "csv_run", chip="Ascend910B4", model="qwen3-8b",
            tp=1, dp=1, ep=1, pp=1, cp=1, pcp=1, batch_size=1, seq_len=128,
            decode_steps=8, prefix_len=0, phase="decode", graph_mode="eager",
            runtime_overrides={"max_model_len": 256, "max_num_seqs": 4, "max_num_batched_tokens": 256,
                               "kv_block_size": 128, "enable_chunked_prefill": True},
        )
    assert sim_case["machine"]["sku"] == "Ascend910B4"
    assert sim_case["model"]["name"] == "qwen3-8b"
    assert sim_case["workload"]["requests"][0]["prompt_tokens"] == 128

    trace_path = tmp_path / "large_trace.json"
    with trace_path.open("w", encoding="utf-8") as fp:
        fp.write('{"traceEvents":[\n')
        for idx in range(30_000):
            comma = "," if idx + 1 < 30_000 else ""
            fp.write(
                json.dumps({"ph": "X", "cat": "kernel", "name": f"MatMulV2_{idx % 8}", "ts": idx * 50, "dur": 20})
                + comma
                + "\n"
            )
        fp.write("]}\n")

    seen = sum(1 for _ in iter_chrome_rows(trace_path, max_rows=50_000, timeout_s=10.0))
    assert seen == 30_000
    assert _rss_mib() <= 512.0
