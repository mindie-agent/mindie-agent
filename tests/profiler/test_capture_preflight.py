# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
import os
import sys
from datetime import UTC, datetime, timedelta

import pytest
from mindie_agent.core.outcome import Deadline, TimeoutBudgetError
from mindie_agent.profiler.capture import lease_receipt
from mindie_agent.profiler.cli.capture import build_capture_command, main
from mindie_agent.profiler.sources.events import ProfilerUsageError
from test_cann9_native_capture import _create_synthetic_cann_tree, _write_tool


@pytest.mark.parametrize("gear,seconds", [("fast", 190), ("deep", 280)])
def test_capture_plan_uses_selected_budget_and_leaves_no_state(tmp_path, gear, seconds):
    trace_dir = tmp_path / "traces"
    output = tmp_path / "plan.json"
    assert main(["--dry-run", "--gear", gear, "--output-dir", str(trace_dir),
                 "--output", str(output), "--", sys.executable]) == 0
    assert json.loads(output.read_text())["timeouts"]["outer_timeout_s"] == seconds
    assert not trace_dir.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plan.json"]


@pytest.mark.parametrize(("flags", "message"), [
    (["--expected-workers", "0"], "1..32"),
    (["--expected-workers", "33"], "1..32"),
    (["--steps", "0"], "positive"),
    (["--max-cv-pct", "nan"], "finite"),
    (["--lock-timeout-s", "inf"], "finite"),
    (["--gear", "deep", "--outer-timeout-s", "279"], "280.0s"),
    (["--attach", "bad/path"], "session_id"),
])
def test_invalid_capture_arguments_fail_plan_and_execution(flags, message):
    command = [] if "--attach" in flags else ["--", sys.executable]
    for mode in ([], ["--dry-run"]):
        with pytest.raises(ProfilerUsageError, match=message):
            main([*mode, *flags, *command])


def test_capture_rejects_missing_executable_and_file_destination(tmp_path):
    file = tmp_path / "not-a-directory"
    file.write_text("keep")
    for mode in ([], ["--dry-run"]):
        with pytest.raises(ProfilerUsageError, match="not a directory"):
            main([*mode, "--output-dir", str(file), "--", sys.executable])
        with pytest.raises(ProfilerUsageError, match="executable"):
            main([*mode, "--", str(tmp_path / "missing")])
        with pytest.raises(ProfilerUsageError, match="combined"):
            main([*mode, "--attach", "standby", "--", sys.executable])
    assert file.read_text() == "keep"


def test_workflow_plan_reuses_native_budget_and_rejects_bad_options(tmp_path):
    kwargs = {"output_dir": tmp_path / "traces", "command": [sys.executable], "local": True}
    assert build_capture_command("mspti", **kwargs)["outer_timeout_s"] == 190
    assert build_capture_command("aclprof", **kwargs,
                                 timeouts={"outer_timeout_s": 375})["outer_timeout_s"] == 375
    with pytest.raises(TimeoutBudgetError, match="280.0s"):
        build_capture_command("aclprof", **kwargs, timeouts={"outer_timeout_s": 279})
    with pytest.raises(ProfilerUsageError, match="unknown capture options"):
        build_capture_command("mspti", **kwargs, native_cann9_options={"unexpected": 1})
    with pytest.raises(ProfilerUsageError, match="must be a boolean"):
        build_capture_command("msprof", **{**kwargs, "local": False}, msprof_options={"hccl": "false"})


def test_empty_inherited_mask_defers_admission_but_rejects_live_and_explicit_empty(monkeypatch, tmp_path):
    field = "ASCEND_RT_VISIBLE_DEVICES"
    monkeypatch.setenv(field, "")
    kwargs = {"output_dir": tmp_path, "command": [sys.executable], "local": True}
    for devices in ((), []):
        plan = build_capture_command("mspti", **kwargs, devices=devices,
                                     timeouts={"prep_s": 10, "analyze_s": 10})
        assert field not in plan["env"]
    assert build_capture_command("mspti", **kwargs, devices=[4])["env"][field] == "4"
    with pytest.raises(ProfilerUsageError, match="non-empty"):
        build_capture_command("mspti", **kwargs, devices="")
    with pytest.raises(ProfilerUsageError, match="non-empty"):
        lease_receipt.validate_capture_mask({field: ""}, 1, planning=True)
    with pytest.raises(ProfilerUsageError, match="worker count"):
        lease_receipt.validate_capture_mask({}, 1)
    with pytest.raises(ProfilerUsageError, match="inherited device mask"):
        lease_receipt.validate_capture_mask({field: "4"}, 1)


def test_capture_lease_checks_owner_expiry_and_mapping(monkeypatch):
    monkeypatch.setenv("MINDIE_LEASE_OWNER", "operator")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    env = {"ASCEND_RT_VISIBLE_DEVICES": "4"}
    overlay = {
        "state": "active", "owner": "operator", "resources_released": False,
        "receipt_unconfirmed": False, "expires_at": (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
        "allowed_phy_ids": [4],
    }
    assert lease_receipt.validate_capture_lease(overlay, env, 1) == (4,)
    with pytest.raises(ProfilerUsageError, match="owner"):
        lease_receipt.validate_capture_lease({**overlay, "owner": "different"}, env, 1)
    with pytest.raises(ProfilerUsageError, match="expired"):
        lease_receipt.validate_capture_lease({**overlay, "expires_at": "2000-01-01T00:00:00Z"}, env, 1)
    with pytest.raises(ProfilerUsageError, match="mask differs"):
        lease_receipt.validate_capture_lease(overlay, {"ASCEND_RT_VISIBLE_DEVICES": "5"}, 1)


@pytest.mark.parametrize(("health", "utilization", "required", "message"), [
    ("OK", 0, 1000, None), ("Alarm", 0, 0, "health"),
    ("OK", 80, 0, "active"), ("OK", 0, 100000, "HBM"),
])
@pytest.mark.skipif(os.name == "nt", reason="Executable npu-smi fixture uses a shebang")
def test_physical_admission_uses_smi_mapping(tmp_path, monkeypatch, health, utilization, required, message):
    info = f"""| NPU ID | Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |
| | | Bus-Id | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
+======================+
| 0 | Ascend950DT | {health} | 400.0 47 0 / 0 |
| | | NA | {utilization} 0 / 0 4901 / 98304 |
+======================+
| No running processes found in NPU 0 |"""
    calls = tmp_path / "smi.jsonl"
    tool = _write_tool(tmp_path / "bin" / "npu-smi", f"""import json
import sys
from pathlib import Path
with Path({str(calls)!r}).open("a") as log:
    log.write(json.dumps(sys.argv) + "\\n")
if sys.argv[1:] == ["info"]:
    print({info!r})
elif sys.argv[1:] == ["info", "-m"]:
    print("NPU ID Chip ID Chip Logic ID Chip Phy-ID")
    print("0 0 0 4")
else:
    sys.exit("unsupported npu-smi arguments")
""")
    monkeypatch.setenv("PATH", str(tool.parent), prepend=os.pathsep)
    deadline = Deadline.from_timeout(5)
    if message is None:
        lease_receipt.observe_capture_dies((4,), deadline, required_hbm_mib=required)
    else:
        with pytest.raises(ProfilerUsageError, match=message):
            lease_receipt.observe_capture_dies((4,), deadline, required_hbm_mib=required)
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [
        [str(tool), "info"], [str(tool), "info", "-m"],
    ]


def test_failed_capture_summary_preserves_diagnostics(tmp_path, capsys):
    (tmp_path / "status.json").write_text(json.dumps({
        "status": "failed", "failure_class": "target_crashed", "notes": ["worker failed"],
    }))
    assert main(["summarize", "--root", str(tmp_path)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["failure_class"] == "target_crashed"
    assert receipt["notes"] == ["worker failed"]


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN discovery requires Linux")
def test_planned_msprof_fallback_uses_export_budget(tmp_path, capsys):
    root = _create_synthetic_cann_tree(tmp_path / "cann", version="8.5.0")
    args = [
        "--dry-run", "--cann-root", str(root), "--output-dir", str(tmp_path / "target"),
        "--", sys.executable,
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["timeouts"]["outer_timeout_s"] == 280
    with pytest.raises(ProfilerUsageError, match="280.0s"):
        main(["--outer-timeout-s", "279", *args])
