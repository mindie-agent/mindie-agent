# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import ast
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from mindie_agent.coord import host_queue_client
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned


@pytest.mark.tier0
def test_host_queue_payload_compaction(tmp_path: Path) -> None:
    payload = host_queue_client.load_host_queue_payload()
    assert payload.size_bytes < 85_000
    assert host_queue_client.load_host_queue_payload() is payload
    rebuilt = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", (
            "import sys\n"
            "from mindie_agent.coord.host_queue_client import load_host_queue_payload\n"
            "sys.stdout.buffer.write(load_host_queue_payload().source_bytes)\n"
        )),
        cwd=Path(__file__).resolve().parents[2],
        max_capture_bytes=85_000,
        deadline=Deadline.from_timeout(10),
    ))
    assert rebuilt.exit_code == 0, rebuilt.stderr.decode()
    assert rebuilt.stdout == payload.source_bytes
    with zipfile.ZipFile(io.BytesIO(payload.source_bytes)) as archive:
        for name in archive.namelist():
            if name.endswith(".py"):
                source = archive.read(name)
                ast.parse(source, filename=name, feature_version=(3, 8))
                compile(source, name, "exec")

    script = tmp_path / "host-queue.pyz"
    script.write_bytes(payload.source_bytes)
    help_result = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", str(script), "--help"),
        stdin_bytes=b"",
        deadline=Deadline.from_timeout(10),
    ))
    assert help_result.exit_code == 0, help_result.stderr.decode()
    assert b"JSON request from stdin" in help_result.stdout

    state_dir = tmp_path / "state"
    status = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", str(script)),
        stdin_bytes=json.dumps({
            "action": "status",
            "protocol_version": 2,
            "host_state_dir": str(state_dir),
        }).encode(),
        deadline=Deadline.from_timeout(10),
    ))
    assert status.exit_code == 0, status.stderr.decode()
    assert json.loads(status.stdout)["initialized"] is False
    assert not state_dir.exists()


@pytest.mark.tier0
def test_host_queue_compaction_preserves_strings_and_empty_suites() -> None:
    raw = '''# coding: latin-1
"module doc"; from __future__ import annotations

class Café:
    """class doc"""

    async def empty(self):
        ("async " "doc")

    def value(self): "method doc"; return "# kept"

    def expression(self):
        "doc"
        "kept expression"
        return """line

# kept inside literal"""
'''.encode("latin-1")
    compact = host_queue_client._compact_python_source(raw)
    assert compact == '''# coding: latin-1
from __future__ import annotations
class Café:
    async def empty(self):
        pass
    def value(self): pass; return "# kept"
    def expression(self):
        pass
        "kept expression"
        return """line

# kept inside literal"""
'''.encode("latin-1")
    compile(compact, "<compact>", "exec")
