# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regressions for the diagnostics and preflight usability fixes."""

import io
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from mindie_agent.check import env_check
from mindie_agent.check.checkpoint import check_checkpoint
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.dfx_trace import DfxTraceEvent
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.diagnostics import reporter, ring
from mindie_agent.diagnostics.bundle_doctor import build_bundle
from mindie_agent.diagnostics.cli import run_diag_cli
from mindie_agent.diagnostics.outbox import MAX_INCIDENT_IDS, PENDING_TTL_SECONDS, Outbox
from mindie_agent.diagnostics.trace_query import query_trace

from .test_diagnostics import serve_issue_api

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize("directory_exists", [False, True])
def test_remote_checkpoint_requires_safetensors(tmp_path: Path, directory_exists: bool) -> None:
    model_dir = tmp_path / "model"
    if directory_exists:
        model_dir.mkdir()

    def remote_runner(target: str, script: str, payload: dict[str, object]) -> dict[str, object]:
        # The generated worker can exceed the Win32 command-line limit.
        worker = tmp_path / "checkpoint_worker.py"
        worker.write_text(script, encoding="utf-8")
        result = run_owned(
            ProcessSpec(
                argv=(sys.executable, "-I", "-S", str(worker)),
                deadline=Deadline.from_timeout(10),
                stdin_bytes=json.dumps({**payload, "model_dir": str(model_dir)}).encode(),
            )
        )
        assert result.exit_code == 0, result.stderr
        return json.loads(result.stdout)

    report = check_checkpoint("npu:/models/model", remote_runner=remote_runner)
    assert report.executed_remotely
    assert Path(report.model_dir) == model_dir
    assert not report.valid
    assert report.shard_count == 0
    assert [(issue.code, issue.severity) for issue in report.issues] == [("missing_shard", "error")]


def test_truncated_process_environment_blocks_local_and_remote(tmp_path: Path) -> None:
    pid_dir = tmp_path / "123"
    pid_dir.mkdir()
    (pid_dir / "environ").write_bytes(b"KEY=" + b"x" * env_check.MAX_PROC_ENVIRON_BYTES)
    local = env_check.check_env(pid=123, proc_root=tmp_path)

    def run_collector(target: str, script: str, payload: dict[str, object]) -> dict[str, object]:
        assert target == "npu"
        # Run the remote collector against the same oversized proc fixture.
        proc_pattern = "'/proc/{:d}/environ'.format(pid)"
        assert proc_pattern in script
        collector = tmp_path / "collect_env.py"
        collector.write_text(
            script.replace(proc_pattern, f"os.path.join({str(tmp_path)!r}, str(pid), 'environ')"),
            encoding="utf-8",
        )
        result = run_owned(ProcessSpec(
            argv=(sys.executable, "-I", "-S", str(collector)),
            deadline=Deadline.from_timeout(10),
            stdin_bytes=json.dumps(payload).encode(),
        ))
        assert result.exit_code == 0, result.stderr
        observations = json.loads(result.stdout)
        assert observations["env_truncated"] is True
        return observations

    remote = env_check.check_env(
        target="npu",
        pid=123,
        shm_dir=tmp_path,
        remote_runner=run_collector,
    )
    assert remote.executed_remotely
    for report in (local, remote):
        assert not report.valid
        assert "env_scan_incomplete" in {issue.code for issue in report.conflicts}


@pytest.mark.parametrize("matched_issue", [False, True])
def test_consent_change_during_reconciliation_releases_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matched_issue: bool,
) -> None:
    cfg = tmp_path / "cfg"
    diag = tmp_path / "diag"
    consent = write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg)
    for index in range(2):
        ring.record_failure(
            "diagnostics",
            f"failure_{index}",
            RuntimeError("bug"),
            config_home=cfg,
            diagnostics_root=diag,
        )

    def change_consent(method: str, target: str) -> tuple[int, object]:
        if method != "GET":
            return 405, {"message": "unexpected issue write"}
        query = parse_qs(urlsplit(target).query)
        if "q" in query:
            return 200, [{"number": 12, "body": query["q"][0]}] if matched_issue else []
        tier = ConsentTier.DIAG_ONLY if matched_issue else ConsentTier.LOCAL_ONLY
        write_consent(tier=tier, updated_by="test", config_home=cfg)
        return 200, []

    with serve_issue_api(monkeypatch, change_consent) as (transport, requests):
        receipt = reporter.run_report_drain(
            diagnostics_root=diag, config_home=cfg, transport=transport, enable_gitleaks=False
        )
    assert receipt.status == "skipped_consent"
    assert receipt.attempted_count == 0
    assert [method for method, _, _ in requests] == ["GET", "GET"]
    search, follow_up = [urlsplit(target) for _, target, _ in requests]
    assert "q" in parse_qs(search.query)
    if matched_issue:
        assert follow_up.path.endswith("/issues/12/comments")
    else:
        assert "since" in parse_qs(follow_up.query)

    with Outbox.open_writable(diag / "state" / "reporter.sqlite3") as outbox:
        claimed = outbox.claim_batch(
            2,
            lease_token="regression-check",
            expected_consent_revision=consent.choice_revision,
        )
        assert len(claimed) == 2
        assert all(entry.state == "pending" and entry.attempts == 0 for entry in claimed)


def test_github_transport_respects_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "gh-spawned"
    if sys.platform == "win32":
        gh = tmp_path / "gh.cmd"
        gh.write_text(f'@echo spawned > "{marker}"\n@exit /b 97\n', encoding="utf-8")
    else:
        gh = tmp_path / "gh"
        gh.write_text(f'#!/bin/sh\nprintf spawned > "{marker}"\nexit 97\n', encoding="utf-8")
        gh.chmod(0o755)
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    with pytest.raises(reporter.TransportError) as caught:
        reporter.GhIssueTransport(cli_path=gh).create_issue(title="diagnostic", body="details")
    assert caught.value.error_code == "INCOMPLETE_AIRGAP_BUNDLE"
    assert not marker.exists()


def test_expired_row_ignores_old_capture_outside_incident_id_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tmp_path / "cfg"
    diag = tmp_path / "diag"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg)
    ring.record_failure(
        "diagnostics",
        "reporting_error",
        RuntimeError("bug"),
        config_home=cfg,
        diagnostics_root=diag,
    )
    slot = diag / "logs" / "diagnostics" / "reportable-0.jsonl"
    event = json.loads(slot.read_text(encoding="utf-8"))
    captured_at = datetime.fromisoformat(event["timestamp_utc"]).timestamp()
    slot.write_text(
        json.dumps(event)
        + "\n"
        + "".join(
            json.dumps({**event, "incident_id": f"{index:032x}"}) + "\n"
            for index in range(1, MAX_INCIDENT_IDS + 1)
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("GITCODE_TOKEN", raising=False)
    drain = {
        "diagnostics_root": diag,
        "config_home": cfg,
        "enable_gitleaks": False,
    }
    first = reporter.run_report_drain(**drain, now=captured_at)
    assert first.ingested_count == MAX_INCIDENT_IDS + 1
    assert first.receipt_warning == "gitcode_unauthenticated"
    db = diag / "state" / "reporter.sqlite3"
    [row] = Outbox.read_entries_readonly(db)
    assert event["incident_id"] not in row.incident_ids

    slot.write_text(json.dumps(event) + "\n", encoding="utf-8")
    expires = captured_at + PENDING_TTL_SECONDS + 1
    expired = reporter.run_report_drain(**drain, now=expires)
    assert expired.expired_pending_count == 1
    assert expired.ingested_count == 0
    assert Outbox.read_entries_readonly(db)[0].state == "expired"

    fresh = {
        **event,
        "incident_id": "f" * 32,
        "timestamp_utc": datetime.fromtimestamp(expires, UTC).isoformat(),
    }
    slot.write_text(json.dumps(fresh) + "\n", encoding="utf-8")
    preview = reporter.run_report_drain(**drain, dry_run=True, now=expires)
    assert preview.ingested_count == 1
    assert Outbox.read_entries_readonly(db)[0].state == "expired"
    live = reporter.run_report_drain(**drain, now=expires)
    assert live.ingested_count == 1
    assert Outbox.read_entries_readonly(db)[0].state == "pending"


@pytest.mark.parametrize("reason", ["gitleaks_missing", "gitleaks_version_too_old"])
def test_unavailable_scanner_keeps_payload_and_prints_remediation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    cfg = tmp_path / "cfg"
    diag = tmp_path / "diag"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg)
    incident = ring.record_failure(
        "diagnostics",
        "scan_retry",
        RuntimeError("bug"),
        config_home=cfg,
        diagnostics_root=diag,
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "gh-spawned"
    if sys.platform == "win32":
        monkeypatch.setenv("PATHEXT", ".CMD")
        gh = bin_dir / "gh.cmd"
        gh.write_text(
            f'@echo spawned > "{marker}"\n@exit /b 97\n', encoding="utf-8", newline="\n"
        )
        scanner = tmp_path / "scanner-stub.cmd"
        version_script = '@echo v8.29.0\n'
    else:
        gh = bin_dir / "gh"
        gh.write_text(
            f'#!/bin/sh\nprintf spawned > "{marker}"\nexit 97\n',
            encoding="utf-8",
            newline="\n",
        )
        gh.chmod(0o755)
        scanner = tmp_path / "scanner-stub"
        version_script = '#!/bin/sh\nprintf "v8.29.0\\n"\n'
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("MINDIE_OFFLINE", "0")
    monkeypatch.setenv("MINDIE_GITLEAKS_BIN", str(scanner))
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag))
    if reason == "gitleaks_version_too_old":
        scanner.write_text(version_script, encoding="utf-8", newline="\n")
        scanner.chmod(0o755)

    output, errors = io.StringIO(), io.StringIO()
    assert run_diag_cli(["report", "--provider", "github"], stdout=output, stderr=errors) == 0, (
        errors.getvalue()
    )
    assert reason in output.getvalue()
    assert "gitleaks >= 8.30.1" in output.getvalue()
    assert "rerun diag report" in output.getvalue()
    [entry] = Outbox.read_entries_readonly(diag / "state" / "reporter.sqlite3")
    assert entry.state == "pending" and entry.attempts == 0
    payload = json.loads(entry.payload_json)
    assert payload["schema"] == "mindie.diag.event/2"
    assert (payload["component"], payload["operation"]) == ("diagnostics", "scan_retry")
    assert "incident_id" not in payload
    assert entry.incident_ids == (incident,)
    assert not marker.exists()


def test_bundle_requires_full_triage_payload(tmp_path: Path) -> None:
    triage_path = tmp_path / "triage.json"
    preview = {"schema": "mindie-triage/2", "status": "diagnosed", "top_events": []}
    envelope = {
        "schema": "mindie.result/1",
        "payload": preview,
        "spill": {"path": str(triage_path)},
    }
    input_path = tmp_path / "envelope.json"
    input_path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match=r"spill\.path") as caught:
        build_bundle(logs_root=tmp_path / "logs", from_triage=input_path)
    assert str(triage_path) not in str(caught.value)

    triage_path.write_text(json.dumps({**preview, "schema": "other/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="mindie-triage/2"):
        build_bundle(logs_root=tmp_path / "logs", from_triage=triage_path)

    triage_path.write_text(json.dumps(preview), encoding="utf-8")
    receipt, _ = build_bundle(logs_root=tmp_path / "logs", from_triage=triage_path)
    assert receipt.triage_included


def _trace_event() -> DfxTraceEvent:
    return DfxTraceEvent(
        op_id="a" * 32,
        ts_utc="2026-01-01T00:00:00Z",
        surface="cli",
        command_or_tool="check env",
        outcome="succeeded",
        total_ms=12,
        slow_threshold_ms=100,
    )


@pytest.mark.parametrize("count", [100, 600])
def test_trace_children_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    parent = _trace_event()
    assert ring.record_trace_event(parent, diagnostics_root=tmp_path)
    for index in range(count):
        child = replace(
            parent,
            op_id=f"{index:032x}",
            parent_op_id=parent.op_id,
            original_error="x" * 500,
        )
        assert ring.record_trace_event(child, diagnostics_root=tmp_path)

    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path))
    output = io.StringIO()
    assert run_diag_cli(["trace", parent.op_id, "--include-children", "--json"], stdout=output) == 0
    text = output.getvalue()
    assert len(text.encode("utf-8")) < 20 * 1024
    view = json.loads(text)
    assert view["children_total"] == count
    assert view["children_truncated"] is True
    assert len(view["children"]) == 10
    assert [child["op_id"] for child in view["children"]] == [
        f"{index:032x}" for index in range(count - 1, count - 11, -1)
    ]
    ids = view["child_op_ids"]
    assert ids == [f"{index:032x}" for index in range(count - 11, count - 11 - len(ids), -1)]
    if count == 100:
        assert len(ids) == 90
    else:
        assert 0 < len(ids) < count - 10


@pytest.mark.skipif(sys.platform == "win32", reason="Partial writes use the POSIX file-size limit")
def test_partial_ring_write_preserves_existing_and_next_records(tmp_path: Path) -> None:
    first = _trace_event()
    next_event = replace(first, op_id="b" * 32)
    assert ring.record_trace_event(first, diagnostics_root=tmp_path)

    slot = tmp_path / "logs" / "trace" / "trace-0.jsonl"
    original = slot.read_bytes()
    script = """
import resource
import signal
import sys
from pathlib import Path

from mindie_agent.core.dfx_trace import DfxTraceEvent
from mindie_agent.diagnostics import ring

root = Path(sys.argv[1])
limit = (root / "logs" / "trace" / "trace-0.jsonl").stat().st_size + 20
_, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard_limit))
event = DfxTraceEvent(
    op_id=sys.argv[2], ts_utc="2026-01-01T00:00:00Z", surface="cli",
    command_or_tool="check env", outcome="succeeded", total_ms=12, slow_threshold_ms=100,
)
assert not ring.record_trace_event(event, diagnostics_root=root)
"""
    failed = run_owned(ProcessSpec(
        argv=(sys.executable, "-E", "-B", "-c", script, str(tmp_path), next_event.op_id),
        deadline=Deadline.from_timeout(10),
    ))
    assert failed.exit_code == 0, failed.stderr
    assert b"failed to append trace-0.jsonl slot" in failed.stderr
    assert slot.read_bytes() == original
    assert ring.record_trace_event(next_event, diagnostics_root=tmp_path)
    assert query_trace(first.op_id, diagnostics_root=tmp_path)["found"]
    view = query_trace("last", diagnostics_root=tmp_path)
    assert view["op_id"] == next_event.op_id
    assert view["skipped_corrupt_lines"] == 0
    assert view["children_total"] == 0
    assert view["children_truncated"] is False
    assert view["child_op_ids"] == []


@pytest.mark.parametrize("contents", [b"", b"damaged queue"])
def test_report_dry_run_refuses_existing_corrupt_outbox(tmp_path, contents):
    from mindie_agent.core.platform import resolve_reporter_db_path
    from mindie_agent.diagnostics.outbox import OutboxCorruptedError

    diag = tmp_path / "diag"
    cfg = tmp_path / "config"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg)
    params = {"diagnostics_root": diag, "config_home": cfg, "dry_run": True, "enable_gitleaks": False}
    db = resolve_reporter_db_path(diag)
    assert reporter.run_report_drain(**params).status == "dry_run"
    assert not db.exists()

    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_bytes(contents)
    with pytest.raises(OutboxCorruptedError) as exc:
        reporter.run_report_drain(**params)
    assert exc.value.error_code == "OUTBOX_CORRUPTED"
    assert db.read_bytes() == contents


@pytest.mark.parametrize("raw_ids", ["[", "{}", '["bad"]', '["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1]'])
def test_outbox_corrupt_associations_do_not_disappear(tmp_path, raw_ids):
    from mindie_agent.core.api import open_database
    from mindie_agent.diagnostics.outbox import OutboxCorruptedError

    path = tmp_path / "outbox.sqlite3"
    fingerprint = "fixture-row"
    incident = "a" * 32
    with Outbox.open_writable(path) as outbox:
        assert outbox.enqueue(
            fingerprint=fingerprint, build_fingerprint="fixture-build", fault_signature="fixture-fault",
            incident_id=incident, component="check", operation="checkpoint", repository="example/project",
            provider="gitcode", consent_revision=1, consent_json="{}", payload_json="{}",
        )
    assert Outbox.read_entries_readonly(path)[0].incident_ids == (incident,)
    conn = open_database(path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        conn.execute("UPDATE outbox SET incident_ids_json = ? WHERE fingerprint = ?", (raw_ids, fingerprint))
    finally:
        conn.close()
    with pytest.raises(OutboxCorruptedError, match=fingerprint):
        Outbox.read_entries_readonly(path)


def test_report_transport_rejects_invalid_explicit_ca(tmp_path):
    from mindie_agent.core.net import EnterpriseNetworkError

    rejected = tmp_path / "invalid-ca.pem"
    rejected.write_text("certificate file without a PEM block", encoding="utf-8")
    with pytest.raises(EnterpriseNetworkError) as exc:
        reporter.build_transport_env({"SSL_CERT_FILE": str(rejected)})
    assert exc.value.structured.error_code == "CA_BUNDLE_INVALID"
    assert "SSL_CERT_FILE" in str(exc.value)


@pytest.mark.tier1
def test_outbox_clean_wal_readonly_in_chmod_0555_dir_creates_zero_sidecars(
    tmp_path: Path,
) -> None:
    import os

    from mindie_agent.diagnostics.outbox import Outbox

    state_dir = tmp_path / "outbox_ro"
    state_dir.mkdir()
    db = state_dir / "reporter.sqlite3"
    with Outbox.open_writable(db) as outbox:
        assert outbox.enqueue(
        fingerprint="fp-ro-1",
        build_fingerprint="bf-1",
        fault_signature="sig-1",
        incident_id="a" * 32,
        component="check",
        operation="checkpoint",
        repository="example/project",
        provider="gitcode",
        consent_revision=1,
            consent_json="{}",
            payload_json="{}",
        )
    assert not (state_dir / "reporter.sqlite3-wal").exists()
    assert not (state_dir / "reporter.sqlite3-shm").exists()
    before_ro = set(state_dir.iterdir())
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        os.chmod(state_dir, 0o555)
    try:
        summary = Outbox.read_summary(db)
        assert summary.initialized is True
        assert dict(summary.counts).get("pending") == 1
        entries = Outbox.read_entries_readonly(db)
        assert [e.fingerprint for e in entries] == ["fp-ro-1"]
        assert set(state_dir.iterdir()) == before_ro
    finally:
        os.chmod(state_dir, 0o755)
