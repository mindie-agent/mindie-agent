# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline unit tests for the first-party `scripts/ci/run_live_npu_pytest.py` runner."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
from mindie_agent.remote import ContainerMode

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "scripts" / "ci" / "run_live_npu_pytest.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_live_npu_pytest_mod", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_npu_runner_exports_mindie_live_npu_and_stages_inside_container() -> None:
    runner = _load_runner()
    default_pytest_args = [
        "tests/workflows/test_profile_capture_live_npu.py",
        "tests/profiler",
        "tests/sim/test_stage_e_foundation_live_npu.py",
        "tests/sim/runtime/test_math_constraints_live_npu.py",
        "tests/scripts/test_stage_e_closure_clis_live_npu.py",
        "-ra",
    ]

    docker_cmd = runner._build_remote_execution_command(
        dies_csv="12",
        remote_tar="/tmp/run123.tar.gz",
        remote_dir="/tmp/run123",
        timeout_s=180.0,
        marker="live_npu",
        pytest_args=default_pytest_args,
        container_mode=ContainerMode.NONE,
        container="mindie-off-nightly-a3",
    )
    assert "MINDIE_LIVE_NPU=1" in docker_cmd
    assert "-e MINDIE_LIVE_NPU=1" in docker_cmd
    assert "ASCEND_RT_VISIBLE_DEVICES=12" in docker_cmd
    assert "docker exec -i mindie-off-nightly-a3" in docker_cmd
    assert "tar -xzf - -C /tmp/run123" in docker_cmd
    assert " ".join(default_pytest_args) in docker_cmd

    direct_cmd = runner._build_remote_execution_command(
        dies_csv="12,13",
        remote_tar="/tmp/run456.tar.gz",
        remote_dir="/tmp/run456",
        timeout_s=120.0,
        marker="live_npu",
        pytest_args=["tests/profiler/test_bench_device_abi.py"],
        container_mode=ContainerMode.DOCKER_EXEC,
        container="bound-container",
    )
    assert "MINDIE_LIVE_NPU=1" in direct_cmd
    assert "ASCEND_RT_VISIBLE_DEVICES=12,13" in direct_cmd
    assert "tar -xzf /tmp/run456.tar.gz -C /tmp/run456" in direct_cmd

    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    defaults = [
        node.value for node in ast.walk(ast.parse(runner_src))
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List)
        and any(isinstance(target, ast.Name) and target.id == "pytest_args" for target in node.targets)
    ]
    assert [ast.literal_eval(value) for value in defaults] == [default_pytest_args]
    assert "2>/dev/null || true" not in runner_src
