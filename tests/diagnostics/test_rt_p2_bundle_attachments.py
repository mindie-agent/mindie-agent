# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for RT-P2-013 diagnostics ring triage recording and bundle attachments."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from mindie_agent.diagnostics.bundle_doctor import build_bundle
from mindie_agent.diagnostics.ring import close_all_recorders, record_triage_event


@pytest.mark.tier1
def test_record_triage_event_redacts_and_fails_softly_when_unwritable(tmp_path: Path) -> None:
    """`record_triage_event` writes redacted mindie.diag.event/2 records and returns warning on write failure."""
    lan_ip = "192.168." + "1.99"
    bearer_token = "sk-" + "verysecret1234567890"

    diag_root = tmp_path / "diag"
    close_all_recorders()

    sample_home = "/home/" + "alice"
    inc_id, warn = record_triage_event(
        status="diagnosed",
        root_cause_category="aicore_exception",
        root_cause_code="507015",
        root_cause_rank=0,
        domain="aicore_compute_or_memory_fault",
        files_scanned=2,
        bytes_scanned=4096,
        top_events_count=2,
        top_event_summary=f"507015 on {lan_ip} Authorization: Bearer {bearer_token}",
        next_action=f"Inspect {sample_home}/plog.log for 507015",
        diagnostics_root=diag_root,
    )
    assert warn is None
    assert isinstance(inc_id, str) and len(inc_id) == 32

    receipt, bundle_text = build_bundle(logs_root=diag_root / "logs", mode="public")
    assert receipt.events_included == 1
    assert receipt.events_dropped_redaction == 0
    assert bearer_token not in bundle_text
    assert lan_ip not in bundle_text
    assert sample_home not in bundle_text
    doc = json.loads(bundle_text)
    attrs = dict(doc["events"][0]["attributes"])
    assert attrs["root_cause_code"] == "507015"
    assert attrs["root_cause_category"] == "aicore_exception"

    # Unwritable root (file blocking directory creation) returns (None, warning) without raising.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    bad_id, bad_warn = record_triage_event(
        status="diagnosed",
        root_cause_category="aicore_exception",
        root_cause_code="507015",
        diagnostics_root=blocker,
    )
    assert bad_id is None
    assert isinstance(bad_warn, str) and bad_warn


@pytest.mark.tier1
def test_build_bundle_attachments_from_triage_output_file_vs_dir_and_issue_mode(
    tmp_path: Path,
) -> None:
    """`build_bundle` redacts attachments & triage JSON, honors issue mode, and handles file vs dir output."""
    raw_log_ip = "10." + "0.0.8"
    triage_ip = "10." + "9.8.7"
    github_pat = "ghp_" + "abcdef1234567890abcdef1234567890abcd"

    logs_root = tmp_path / "empty_logs"
    att_file = tmp_path / "worker.log"
    att_file.write_text(
        f"ERROR 507015 host={raw_log_ip} token={github_pat}\n",
        encoding="utf-8",
    )
    triage_file = tmp_path / "triage_env.json"
    sample_home = "/home/" + "bob"
    triage_file.write_text(
        json.dumps(
            {
                "schema": "mindie.result/1",
                "payload": {
                    "schema": "mindie-triage/2",
                    "status": "diagnosed",
                    "root_cause_category": "aicore_exception",
                    "root_cause_code": "507015",
                    "root_cause_timestamp": "2026-04-01T12:00:00",
                    "proc_audit": {"pid": 4321, "ascend_env": []},
                    "top_events": [
                        {
                            "category": "aicore_exception",
                            "error_code": "507015",
                            "timestamp": "2026-04-01T12:00:00",
                            "source_file": f"{sample_home}/logs/plog-0.log",
                            "summary": f"507015 host={triage_ip}",
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. File output path in issue mode strips host timestamps, proc_audit, and full source_path
    out_file = tmp_path / "nested" / "my-bundle.json"
    rec_issue, text_issue = build_bundle(
        logs_root=logs_root,
        mode="issue",
        include_files=[att_file],
        from_triage=triage_file,
        output_path=out_file,
    )
    assert rec_issue.output_path == str(out_file)
    assert out_file.is_file()
    assert rec_issue.attachments_included == 1
    assert rec_issue.triage_included is True
    assert github_pat not in text_issue
    assert raw_log_ip not in text_issue
    assert triage_ip not in text_issue
    assert sample_home not in text_issue
    parsed_issue = json.loads(text_issue)
    assert "source_path" not in parsed_issue["attachments"][0]
    assert "ERROR 507015" in parsed_issue["attachments"][0]["content"]
    t_rep = parsed_issue["triage_reports"][0]["report"]
    assert t_rep["root_cause_code"] == "507015"
    assert "root_cause_timestamp" not in t_rep
    assert "proc_audit" not in t_rep
    assert "timestamp" not in t_rep["top_events"][0]
    assert t_rep["top_events"][0]["source_file"] == "plog-0.log"

    # 2. Trailing-slash directory path creates dir and writes deterministic named JSON bundle inside
    dir_target = f"{tmp_path / 'auto_dir'}{os.sep}"
    rec_dir, _ = build_bundle(
        logs_root=logs_root,
        mode="public",
        include_files=[att_file],
        output_path=dir_target,
    )
    assert rec_dir.output_path is not None
    written_in_dir = Path(rec_dir.output_path)
    assert written_in_dir.is_file()
    assert written_in_dir.parent == tmp_path / "auto_dir"
    assert written_in_dir.name.startswith("mindie-diag-bundle-")

    # 3. Symlink attachment is rejected fail-closed
    if os.name != "nt":
        link_path = tmp_path / "bad_link.log"
        link_path.symlink_to(att_file)
        with pytest.raises(ValueError, match="symlink"):
            build_bundle(logs_root=logs_root, include_files=[link_path])
