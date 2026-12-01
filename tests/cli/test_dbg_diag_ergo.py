# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI integration tests for RT-P2-013 (Triage->Bundle pipeline) and RT-P2-023 (real error code)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mindie_agent.cli.main import main as cli_main
from mindie_agent.diagnostics import ring


@pytest.mark.tier1
def test_dbg_triage_surfaces_real_507015_in_text_and_json_and_records_redacted_ring_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`dbg triage` surfaces code=507015 across multiline plogs and records a redacted ring event."""
    private_ip = "10." + "20.30.40"
    bearer_token = "sk-" + "secret1234567890abcdef"

    diag_root = tmp_path / "diag"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag_root))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    ring.close_all_recorders()

    multiline_plog = (
        "[ERROR] RUNTIME(1234,python):2026-04-01-12:00:00.000 [engine.cc:123] "
        "ReportExceptProc:Task exception! device_id=0, [aicore exception] "
        f"host={private_ip} Authorization: Bearer {bearer_token}\n"
        "[ERROR] ASCENDCL(1234,python):2026-04-01-12:00:00.001 "
        "EH9999: Inner Error! rtStreamSynchronize failed, retCode=507015\n"
    )
    plog_file = tmp_path / "plog-rank0.log"
    plog_file.write_text(multiline_plog, encoding="utf-8")

    # 1. Text summary MUST print real code=507015 (never code=None)
    rc_txt = cli_main(["dbg", "triage", "--file", str(plog_file)])
    out_txt = capsys.readouterr()
    assert rc_txt == 0, out_txt.err
    assert "code=507015" in out_txt.out
    assert "code=None" not in out_txt.out
    assert bearer_token not in out_txt.out

    # 2. JSON output MUST expose root_cause_code == "507015" + diagnostics_incident_id
    rc_json = cli_main(["dbg", "triage", "--file", str(plog_file), "--json"])
    out_json = capsys.readouterr()
    assert rc_json == 0, out_json.err
    assert out_json.err == ""
    env_doc = json.loads(out_json.out)
    assert env_doc["schema"] == "mindie.result/1"
    assert env_doc["is_error"] is False
    assert env_doc["receipt_unconfirmed"] is False
    payload = env_doc["payload"]
    assert payload["root_cause_category"] == "aicore_exception"
    assert payload["root_cause_code"] == "507015"
    inc_id = payload.get("diagnostics_incident_id")
    assert isinstance(inc_id, str) and len(inc_id) == 32

    # 3. Ring buffer slot-0.jsonl MUST contain redacted mindie.diag.event/2 record
    slot_file = diag_root / "logs" / "debugger" / "slot-0.jsonl"
    assert slot_file.is_file()
    raw_ring = slot_file.read_text(encoding="utf-8")
    assert bearer_token not in raw_ring
    assert private_ip not in raw_ring
    ring_lines = [json.loads(ln) for ln in raw_ring.splitlines() if ln.strip()]
    assert any(
        rec.get("schema") == "mindie.diag.event/2"
        and rec.get("component") == "debugger"
        and rec.get("operation") == "dbg.triage"
        and rec.get("incident_id") == inc_id
        and rec.get("classification", {}).get("reason_code") == "507015"
        and rec.get("classification", {}).get("reportable") is False
        for rec in ring_lines
    )

    # 4. Seamless pipeline: `mindie diag bundle` immediately picks up the recorded triage event!
    rc_b = cli_main(["diag", "bundle", "--incident-id", inc_id])
    out_b = capsys.readouterr()
    assert rc_b == 0, out_b.err
    bundle_doc = json.loads(out_b.out)
    assert bundle_doc["schema"] == "mindie-diag-bundle/2"
    assert len(bundle_doc["events"]) == 1
    assert bundle_doc["events"][0]["incident_id"] == inc_id
    assert ["root_cause_code", "507015"] in bundle_doc["events"][0]["attributes"]


@pytest.mark.tier1
def test_dbg_triage_survives_readonly_diagnostics_dir_with_receipt_honesty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`dbg triage` NEVER fails when diagnostics dir is unwritable; reports receipt_unconfirmed."""
    # Point MINDIE_DIAGNOSTICS_ROOT at a regular file so mkdir fails reliably even under root.
    blocked_root = tmp_path / "unwritable-diag-file"
    blocked_root.write_text("readonly-marker\n", encoding="utf-8")
    if os.name != "nt":
        blocked_root.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(blocked_root))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    ring.close_all_recorders()

    rc = cli_main(
        [
            "dbg",
            "triage",
            "--text",
            "2026-04-01 12:00:00 [ERROR] [aicore exception]\n2026-04-01 12:00:01 [ERROR] retCode=507015\n",
            "--json",
        ]
    )
    cap = capsys.readouterr()
    assert rc == 0
    assert cap.err == ""
    doc = json.loads(cap.out)
    assert doc["is_error"] is False
    assert doc["outcome"] == "succeeded"
    assert doc["payload"]["root_cause_code"] == "507015"
    assert doc["receipt_unconfirmed"] is True
    assert isinstance(doc["receipt_warning"], str) and doc["receipt_warning"]


@pytest.mark.tier1
def test_diag_bundle_cli_files_from_triage_output_dir_and_schema_help_docs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`diag bundle` supports --file/--include-file/--from-triage, dir --output, and documents them in --help & --schema."""
    triage_ip = "10." + "1.2.3"
    github_pat = "ghp_" + "1234567890abcdef1234567890abcdef1234"

    diag_root = tmp_path / "diag"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag_root))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    ring.close_all_recorders()

    # 1. Verify --help explicitly documents --output (file vs directory), --file/--include-file, and --from-triage
    rc_h = cli_main(["diag", "bundle", "--help"])
    help_text = capsys.readouterr().out
    assert rc_h == 0
    assert "--output" in help_text
    assert "directory" in help_text.lower()
    assert "--file" in help_text and "--include-file" in help_text
    assert "--from-triage" in help_text

    # 2. Verify --schema exposes the same flags and documentation
    rc_s = cli_main(["diag", "bundle", "--schema"])
    schema_doc = json.loads(capsys.readouterr().out)
    assert rc_s == 0
    assert schema_doc["schema"] == "mindie-cli-schema/1"
    opt_by_flag: dict[str, dict[str, object]] = {}
    for opt in schema_doc["options"]:
        for fl in opt.get("flags", ()):
            opt_by_flag[str(fl)] = opt
    assert "--output" in opt_by_flag
    assert "directory" in str(opt_by_flag["--output"].get("help", "")).lower()
    assert "--file" in opt_by_flag and "--include-file" in opt_by_flag
    assert "--from-triage" in opt_by_flag

    # 3. Generate a real triage JSON file containing secrets, plus two raw log files
    log_a = tmp_path / "rank0.log"
    log_a.write_text(
        f"2026-04-01 12:00:00 [ERROR] 507015 AICORE_ERROR host={triage_ip} token={github_pat}\n",
        encoding="utf-8",
    )
    log_b = tmp_path / "extra.log"
    log_b.write_text(
        "password=topsecret999\n-----BEGIN RSA PRIVATE KEY-----\nMIIESecretLine\n-----END RSA PRIVATE KEY-----\n",
        encoding="utf-8",
    )
    rc_t = cli_main(["dbg", "triage", "--file", str(log_a), "--json"])
    triage_json_path = tmp_path / "triage.json"
    triage_json_path.write_text(capsys.readouterr().out, encoding="utf-8")
    assert rc_t == 0

    # 4. Run `diag bundle` writing to an EXISTING directory path with --file, --include-file, and --from-triage
    out_dir = tmp_path / "bundle_dir"
    out_dir.mkdir()
    rc_b = cli_main(
        [
            "diag",
            "bundle",
            "--file",
            str(log_a),
            "--include-file",
            str(log_b),
            "--from-triage",
            str(triage_json_path),
            "--output",
            str(out_dir),
            "--json",
        ]
    )
    cap_b = capsys.readouterr()
    assert rc_b == 0, cap_b.err
    assert cap_b.err == ""
    receipt = json.loads(cap_b.out)
    assert receipt["schema"] == "mindie-diag-bundle/2"
    assert receipt["attachments_included"] == 2
    assert receipt["triage_included"] is True
    written_path = Path(receipt["output_path"])
    assert written_path.parent == out_dir
    assert written_path.is_file()

    bundle_raw = written_path.read_text(encoding="utf-8")
    assert github_pat not in bundle_raw
    assert "topsecret999" not in bundle_raw
    assert "MIIESecretLine" not in bundle_raw
    assert triage_ip not in bundle_raw
    bundle_obj = json.loads(bundle_raw)
    assert len(bundle_obj["attachments"]) == 2
    assert "507015" in bundle_obj["attachments"][0]["content"]
    assert "[REDACTED:PEM_KEY]" in bundle_obj["attachments"][1]["content"]
    assert len(bundle_obj["triage_reports"]) == 1
    assert bundle_obj["triage_reports"][0]["report"]["root_cause_code"] == "507015"
