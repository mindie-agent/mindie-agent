# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for a process reaped during a Linux stat read."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from mindie_agent.core import process
from mindie_agent.core.outcome import PreconditionError


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs process signatures")
def test_pid_is_alive_when_stat_read_loses_process() -> None:
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
        try:
            signature = process.process_start_signature(child.pid)
            assert signature is not None
            assert process.pid_is_alive(child.pid, expected_signature=signature)

            def reap_then_read_stat(path: Path) -> str:
                child.terminate()
                child.wait(timeout=5)
                return path.read_text(encoding="utf-8")

            # Reap the real child at the probe's stat-read boundary.
            assert process._linux_signature(child.pid, stat_reader=reap_then_read_stat) == (None, False)
            assert not process.pid_is_alive(child.pid)
            assert not process.pid_is_alive(child.pid, expected_signature=signature)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs and pidfd process probes")
def test_pid_probe_reports_unavailable_when_live_child_stat_is_missing(tmp_path: Path) -> None:
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
        try:
            assert process.pid_is_alive(child.pid)
            # An incomplete procfs view cannot prove that the kernel PID is gone.
            with pytest.raises(PreconditionError, match="still exists") as failure:
                process._linux_signature(child.pid, proc_root=tmp_path)
            assert failure.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
            assert isinstance(failure.value.__cause__, FileNotFoundError)
            assert child.poll() is None
        finally:
            child.terminate()
            child.wait(timeout=5)
