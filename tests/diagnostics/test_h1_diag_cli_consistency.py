# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for diagnostics/cli.py trace & slow JSON output consistency."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mindie_agent.core.dfx_trace import DfxTraceEvent
from mindie_agent.diagnostics import ring
from mindie_agent.diagnostics.cli import run_diag_cli


@pytest.mark.tier1
def test_h1_diag_trace_and_slow_leading_json_env_format_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """diag trace/slow accept leading --json and MINDIE_OUTPUT_FORMAT=json with consistent JSON envelopes."""
    diag_root = tmp_path / "diag"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag_root))
    ring.close_all_recorders()

    ev = DfxTraceEvent(
        op_id="op_h1_diag_0001",
        ts_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        surface="mcp",
        command_or_tool="remote_read",
        outcome="failed",
        total_ms=6500.0,
        slow_threshold_ms=5000.0,
        phase_timings_ms=(("remote_exec_ms", 6400.0), ("total_ms", 6500.0)),
        bottleneck_phase="remote_exec_ms",
        error_code="remote_timeout",
    )
    assert ring.record_trace_event(ev, diagnostics_root=diag_root)

    # 1. Leading --json before `trace` and `slow`
    out_t = io.StringIO()
    err_t = io.StringIO()
    assert run_diag_cli(["--json", "trace", "last"], stdout=out_t, stderr=err_t) == 0
    assert err_t.getvalue() == ""
    t_doc = json.loads(out_t.getvalue())
    assert t_doc["schema"] == "mindie-diag-trace-view/1"
    assert t_doc["op_id"] == "op_h1_diag_0001"
    assert t_doc["outcome"] == "failed"

    out_s = io.StringIO()
    err_s = io.StringIO()
    assert run_diag_cli(["--json", "slow", "--threshold-ms", "1000"], stdout=out_s, stderr=err_s) == 0
    assert err_s.getvalue() == ""
    s_doc = json.loads(out_s.getvalue())
    assert s_doc["schema"] == "mindie-diag-slow-view/1"
    assert s_doc["matched_count"] == 1

    # 2. MINDIE_OUTPUT_FORMAT=json honored consistently
    monkeypatch.setenv("MINDIE_OUTPUT_FORMAT", "json")
    out_env = io.StringIO()
    err_env = io.StringIO()
    assert run_diag_cli(["slow"], stdout=out_env, stderr=err_env) == 0
    assert err_env.getvalue() == ""
    assert json.loads(out_env.getvalue())["schema"] == "mindie-diag-slow-view/1"

    # 3. Invalid --limit 0 emits clean mindie.result/1 usage error envelope (exit 2, 0 stderr)
    out_bad = io.StringIO()
    err_bad = io.StringIO()
    rc_bad = run_diag_cli(["slow", "--limit", "0", "--json"], stdout=out_bad, stderr=err_bad)
    assert rc_bad == 2
    assert err_bad.getvalue() == ""
    bad_doc = json.loads(out_bad.getvalue())
    assert bad_doc["schema"] == "mindie.result/1"
    assert bad_doc["is_error"] is True
    assert bad_doc["exit_code"] == 2
