# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit and integration tests for `mindie_agent.debugger` control plane."""


import json
import sys
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned


def run_remote_script(script: str, payload: dict[str, Any]) -> ProcessOutcome:
    """Send source on stdin as the remote worker does, including on Windows."""
    bootstrap = """
import io, json, sys
request = json.load(sys.stdin)
sys.stdin = io.StringIO(json.dumps(request["payload"]))
exec(compile(request["source"], "<remote debugger>", "exec"), {"__name__": "__main__"})
"""
    return run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-S", "-c", bootstrap),
        stdin_bytes=json.dumps({"source": script, "payload": payload}).encode("utf-8"),
        deadline=Deadline.from_timeout(20),
    ))


def import_cpu_torch(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    return pytest.importorskip("torch")
