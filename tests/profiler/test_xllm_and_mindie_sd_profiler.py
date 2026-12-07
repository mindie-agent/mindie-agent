# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for xLLM and MindIE-SD profiler window detection and memory log parsing."""
from __future__ import annotations

from mindie_agent.profiler.capture.collect import (
    check_profile_window,
    profile_window_from_serve_args,
)


def test_mindie_sd_command_detection_and_default_profiler_env_injection():
    env: dict[str, str] = {}
    inj = profile_window_from_serve_args(
        ["python3", "mindie_bench.py", "--model", "Wan2.2-T2V-14B"],
        endpoint="http://127.0.0.1:9999",
        execution_id="exec-sd",
        environ=env,
    )
    assert inj.enabled is True
    assert inj.framework == "mindie-sd"
    assert env["MINDIE_SD_PROFILER_ENABLE"] == "1"
    assert env["MINDIE_SD_PROFILER_WARMUP_STEPS"] == "2"
    assert check_profile_window(inj)["ok"] is True

    # Explicit --framework mindie-sd and xpu-perf-plugin are also recognized
    inj_plugin = profile_window_from_serve_args(
        ["xpu-perf-plugin", "--framework", "mindie-sd", "--profile_dir", "/tmp/sd_prof"],
        endpoint="http://127.0.0.1:9999",
        execution_id="exec-sd-plugin",
        environ={},
    )
    assert inj_plugin.framework == "mindie-sd"
    assert inj_plugin.profile_dir == "/tmp/sd_prof"

    # Regression [P0-1]: xllm with --profile_dir must NOT be misclassified as mindie-sd
    inj_xllm = profile_window_from_serve_args(
        ["xllm", "--model", "/models/qwen3", "--profile_dir", "/tmp/xllm_prof"],
        endpoint="http://127.0.0.1:9999",
        execution_id="exec-xllm-prof",
        environ={},
    )
    assert inj_xllm.framework == "xllm"
    assert inj_xllm.profile_dir == "/tmp/xllm_prof"
