# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock boundary tests enforcing Plan §1 #2: dbg triage sanitized ID handoff & diag raw-dump refusal."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.diagnostics.bundle_doctor import build_bundle
from mindie_agent.diagnostics.ring import close_all_recorders, record_triage_event


@pytest.mark.tier0
def test_dbg_triage_writes_only_sanitized_id_and_bounded_redacted_summary(tmp_path: Path) -> None:
    """`record_triage_event` strips raw device dump lines, bounds summary size, and sets reportable=False."""
    diag_root = tmp_path / "diag"
    close_all_recorders()

    raw_dump_summary = (
        "Begin to dump callback exception: sc error info: 0xdeadbeef "
        "The extend info: errcode:(0, 325, 0) AICORE_ERR_OCCUR_OST"
    )
    inc_id, warn = record_triage_event(
        status="diagnosed",
        root_cause_category="aicore_exception",
        root_cause_code="507015",
        top_event_summary=raw_dump_summary,
        next_action="A" * 512,
        diagnostics_root=diag_root,
    )
    assert warn is None
    assert isinstance(inc_id, str) and len(inc_id) == 32

    receipt, bundle_text = build_bundle(logs_root=diag_root / "logs", mode="public")
    assert receipt.events_included == 1
    assert "0xdeadbeef" not in bundle_text
    assert "AICORE_ERR_OCCUR_OST" not in bundle_text
    assert "Begin to dump callback exception" not in bundle_text

    doc = json.loads(bundle_text)
    event = doc["events"][0]
    assert event["incident_id"] == inc_id
    assert event["classification"]["reportable"] is False
    assert event["evidence"] is None
    attrs = dict(event["attributes"])
    assert attrs["top_event_summary"] == "[REDACTED:RAW_DEVICE_DUMP]"
    assert len(attrs["next_action"]) <= 256


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("device_kernel.elf", b"\x7fELF\x02\x01\x01" + b"\x00" * 64),
        ("profile.npu-rep", b"NPUREP-ARCHIVE-DATA"),
        ("exception_info.0.txt", b"normal looking text inside exception_info filename\n"),
        ("aicore_dump_0.log", b"plain text inside aicore_dump filename\n"),
        ("raw_register_dump.log", b"[ERROR] Begin to dump callback exception\nsc error info: 0x10\n"),
        ("stars_reg_dump.log", b"ifu error info: 0x4\naicore_error_code=0x800000\n"),
        ("ost_dump.log", b"AICORE_ERR_OCCUR_OST pc_start=0x1000 current_pc=0x1040\n"),
        ("npu_check_raw.log", b"========= NPU-CHECK\n===== npu_check summary =====\ntool=memcheck errors=1\n"),
        ("binary_blob.log", b"header\x00\x01\x02\x03raw binary device dump"),
        (
            "weights.safetensors",
            len(b'{"w":{"dtype":"F16"}}').to_bytes(8, "little") + b'{"w":{"dtype":"F16"}}',
        ),
    ],
)
def test_mindie_diag_bundle_refuses_raw_business_and_device_dumps(
    tmp_path: Path,
    filename: str,
    payload: bytes,
) -> None:
    """`mindie diag bundle` MUST fail closed when given raw device/business dump files."""
    logs_root = tmp_path / "empty_logs"
    dump_file = tmp_path / filename
    dump_file.write_bytes(payload)

    with pytest.raises(ValueError, match="mindie diag refuses"):
        build_bundle(logs_root=logs_root, mode="public", include_files=[dump_file])


@pytest.mark.tier0
def test_mindie_diag_from_triage_refuses_raw_device_dump_file(tmp_path: Path) -> None:
    """`--from-triage` rejects raw device dumps via file, inline JSON, or real CLI stdin pipe."""
    import os
    import subprocess
    import sys

    logs_root = tmp_path / "empty_logs"
    raw_dump = tmp_path / "exception_info.0.json"
    raw_dump.write_text('{"raw": "Begin to dump callback exception"}', encoding="utf-8")

    with pytest.raises(ValueError, match="mindie diag refuses"):
        build_bundle(logs_root=logs_root, mode="public", from_triage=raw_dump)

    inline_raw = '{"schema": "mindie-triage/2", "summary": "ifu error info: 0x4 aicore_error_code=0x800000"}'
    with pytest.raises(ValueError, match="mindie diag refuses"):
        build_bundle(logs_root=logs_root, mode="public", from_triage=inline_raw)

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "mindie_agent", "diag", "bundle", "--from-triage", "-", "--json"],
        input='{"schema": "mindie-triage/2", "note": "AICORE_ERR_OCCUR_OST"}',
        capture_output=True,
        text=True,
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert "mindie diag refuses" in combined
