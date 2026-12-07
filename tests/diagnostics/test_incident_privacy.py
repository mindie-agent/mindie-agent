# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Incident persistence, offline delivery, trace queries, and outbox expiry."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tarfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pytest
from mindie_agent.cli.main import main
from mindie_agent.coord.host_queue_client import load_host_queue_payload
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.observability import (
    record_subprocess_exec,
    set_trace_outcome,
    trace_operation,
)
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.platform import resolve_reporter_db_path
from mindie_agent.core.redact import scan_source_files
from mindie_agent.diagnostics import bundle_doctor, ring
from mindie_agent.diagnostics.api import FaultClassification
from mindie_agent.diagnostics.outbox import PENDING_TTL_SECONDS, Outbox
from mindie_agent.diagnostics.reporter import run_report_drain

pytestmark = pytest.mark.tier1


@pytest.fixture(autouse=True)
def _isolated_ring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))
    yield
    ring.uninstall_observability_sink()
    ring.close_all_recorders()


def _write_events(path: Path, events: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


def _event(number: int, timestamp: datetime, operation: str) -> dict[str, object]:
    return {
        "schema": "mindie.diag.event/2",
        "incident_id": f"{number:032x}",
        "component": "profiler",
        "operation": operation,
        "status": "error",
        "timestamp_utc": timestamp.isoformat(),
        "classification": {"category": "internal", "reason_code": "207001", "reportable": True},
    }


def _enqueue(outbox: Outbox, fingerprint: str, seen_at: float) -> None:
    outbox.enqueue(
        fingerprint=fingerprint,
        build_fingerprint=fingerprint,
        fault_signature=fingerprint,
        incident_id=hashlib.sha256(fingerprint.encode()).hexdigest()[:32],
        component="profiler",
        operation="analyze",
        repository="Ascend/MindIE-Agent",
        provider="gitcode",
        consent_revision=1,
        consent_json="{}",
        payload_json="{}",
        seen_at=seen_at,
    )


def _read_bundle_archive(path: Path) -> dict:
    with tarfile.open(path, "r:gz") as archive:
        assert archive.getnames() == ["bundle.json"]
        return json.load(archive.extractfile(archive.getmember("bundle.json")))


@pytest.mark.parametrize("flags", [(), ("--mode", "issue")])
def test_archive_masks_ipv4_punctuation_and_spaced_path_basenames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...],
) -> None:
    paths = [
        "/home/" "audit/Private Folder/Plan SilverCedar_Deployment.safetensors",
        r"C:\Private Folder\Plan SecretVertex_Inventory.xlsx",
        r"\\private-share\Team Folder\Plan CobaltHarbor_Cost.csv",
        "/srv/private/deploy/config.json",
        "/opt/[REDACTED:DATASET]/Private Folder/Plan TestSnapshot.json",
    ]
    excerpts = [f"open {path}" for path in paths]
    for _ in range(3):
        paths = [quote(path, safe="") for path in paths]
        excerpts.extend(f"open {path}" for path in paths)
    colon_paths = (
        ("/srv/Private Folder/Plan SilverCedar_Deployment.safetensors", ": permission denied"),
        ("/srv/Private Folder/Plan SilverCedar_Deployment.safetensors", ":42"),
        (r"C:\Private Folder\Plan SecretVertex_Inventory.xlsx", ": locked"),
        (r"\\private-share\Team Folder\Plan CobaltHarbor_Cost.csv", ": denied"),
    )
    attachment = tmp_path / "Plan SilverCedar_Deployment.safetensors"
    attachment.write_text("\n".join([
        "Could not contact 10." "23.45.67.", "Relay was 192.168." "71.23...",
        "Use 172." "16.42.9, please.", "Peer worker-17." "internal timed out.", *excerpts,
        *(f"open {path}{suffix}" for path, suffix in colon_paths),
    ]), encoding="utf-8")
    destination = tmp_path / "privacy.tar.gz"
    assert main(["diag", "bundle", *flags, "--file", str(attachment), "-o", str(destination), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["attachments_included"] == 1
    [attached] = _read_bundle_archive(destination)["attachments"]
    mask = ring.DIAGNOSTIC_MASK
    assert attached["name"] == mask
    assert attached["content"].splitlines() == [
        f"Could not contact {mask}.", f"Relay was {mask}...", f"Use {mask}, please.",
        f"Peer {mask} timed out.", *([f"open {mask}"] * len(excerpts)),
        *(f"open {mask}{suffix}" for _, suffix in colon_paths),
    ]


@pytest.mark.parametrize("flags", [(), ("--issue",)])
def test_archive_masks_punctuated_and_extensionless_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...],
) -> None:
    private_path = "/home/" "audit/Private Folder/Model Quartz Vault"
    paths = {
        "bracketed": "/home/" "alice/[private-tenant-a]/model.bin",
        "parenthesized": "/home/" "alice/project(private-tenant-b)/model.bin",
        "comma": "/home/" "alice/run,private-tenant-c/checkpoint.bin",
        "root_bracketed": "/[private-tenant-d]",
    }
    model = "/srv/team-a/model"
    lines = [
        f"open {private_path}", f'open "{private_path}"', f"open {private_path}.log",
        *(f"open {path}" for path in paths.values()),
        f"[ERROR] failed loading {model}: ACL error 507015", f"open {model}:42",
        f"open ({model}.bin)", "open /a.bin, /b.bin",
    ]
    source = tmp_path / "paths.log"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    triage = {"schema": "mindie-triage/2", "metadata": paths}
    archive = tmp_path / "bundle.tar.gz"
    assert main([
        "diag", "bundle", *flags, "--file", str(source), "--from-triage", json.dumps(triage),
        "-o", str(archive), "--json",
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert (receipt["attachments_included"], receipt["triage_included"], receipt["events_dropped_redaction"]) == (1, 1, 0)
    bundle = _read_bundle_archive(archive)
    assert not ring.has_diagnostic_leaks(bundle)
    [attachment] = bundle["attachments"]
    [triage_entry] = bundle["triage_reports"]
    mask = ring.DIAGNOSTIC_MASK
    assert triage_entry["report"]["metadata"] == dict.fromkeys(paths, mask)
    assert attachment["content"].splitlines() == [
        f"open {mask}", f'open "{mask}"', f"open {mask}",
        *([f"open {mask}"] * len(paths)),
        f"[ERROR] failed loading {mask}: ACL error 507015", f"open {mask}:42",
        f"open ({mask})", f"open {mask}, {mask}",
    ]


@pytest.mark.parametrize("flags", [(), ("--issue",)])
def test_issue_archive_masks_syslog_timestamp_pid_and_clock_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...],
) -> None:
    private_host = "worker-17." "internal"
    original = (
        "Dec  3 02:49:16 worker[9422]: checkpoint loaded\n"
        "Dec  3 02:49:16 node01 worker[9422]: checkpoint loaded\n"
        f"Dec  3 02:49:16 {private_host} worker[9422]: checkpoint loaded\n"
        "2026-12-03T02:49:16Z worker[9422]: checkpoint loaded\n"
        "time=02:49:17.432 process_id=9423 worker finished\n"
    )
    source = tmp_path / "syslog.log"
    source.write_text(original, encoding="utf-8", newline="\r\n")
    archive = tmp_path / "bundle.tar.gz"
    assert main(["diag", "bundle", *flags, "--file", str(source), "-o", str(archive), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["attachments_included"] == 1
    [attachment] = _read_bundle_archive(archive)["attachments"]
    mask = "[REDACTED:LOCAL_CONTEXT]"
    expected = (
        f"{mask} worker[{mask}]: checkpoint loaded\n"
        f"{mask} node01 worker[{mask}]: checkpoint loaded\n"
        f"{mask} {ring.DIAGNOSTIC_MASK} worker[{mask}]: checkpoint loaded\n"
        f"{mask} worker[{mask}]: checkpoint loaded\n"
        f"time={mask} {mask} worker finished\n"
    )
    assert attachment["content"] == (expected if flags else original.replace(private_host, ring.DIAGNOSTIC_MASK))


@pytest.mark.parametrize("separator", ["?", "#"])
def test_diagnostic_url_parameters_are_projected_and_checked(separator: str) -> None:
    base = "https://example.org/status"
    parameters = (
        "x=10." "23.45.67.",
        "y=worker-17." "internal",
        "p=/srv/private/deploy/config.json",
        "/opt/private/config.json",
        "p=%2Fhome%2FPrivate%20Folder%2FPlan%20TestSnapshot.json",
    )
    for query in (*parameters, "&".join(parameters[:3])):
        raw = {"message": f"Request failed at {base}{separator}{query}"}
        assert ring.has_diagnostic_leaks(raw)
        projected = ring.redact_diagnostic_text(raw["message"])
        assert projected == f"Request failed at {ring.DIAGNOSTIC_MASK}"
        assert not ring.has_diagnostic_leaks(projected)

    public_url = f"{base}{separator}format=json"
    assert ring.redact_diagnostic_text(public_url) == public_url
    assert not ring.has_diagnostic_leaks(public_url)


@pytest.mark.parametrize("mode", ["public", "issue"])
def test_triage_with_redacted_path_exports_attachment_and_ring_incident(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str,
) -> None:
    assert main([
        "dbg", "triage", "--text",
        "[ERROR] 2026-12-03 02:49:00 device=0 pid=9421 ACL error 507015 "
        "at /home/" "diag-audit/Privacy Sample/Model SilverCedar_Deployment.safetensors",
        "--json",
    ]) == 0
    triage = capsys.readouterr().out
    report = json.loads(triage)["payload"]
    incident = report["diagnostics_incident_id"]
    assert report["root_cause_code"] == "507015"
    assert "/home/[REDACTED:USER]/" in triage
    path = tmp_path / "triage-path.json"
    path.write_text(triage, encoding="utf-8")
    result = tmp_path / "triage-path.tar.gz"
    assert main([
        "diag", "bundle", "--mode", mode, "--from-triage", str(path),
        "--incident-id", incident, "-o", str(result), "--json",
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert (receipt["events_included"], receipt["events_dropped_redaction"], receipt["triage_included"]) == (1, 0, 1)
    bundle = _read_bundle_archive(result)
    [entry] = bundle["triage_reports"]
    [event] = bundle["events"]
    assert entry["report"]["root_cause_code"] == "507015"
    exported = json.dumps(bundle)
    assert "/home/" not in exported
    assert "SilverCedar_Deployment.safetensors" not in exported
    if mode == "issue":
        assert all(marker not in exported for marker in (incident, "2026-12-03", "pid=9421"))
        assert "incident_id" not in event
    else:
        assert event["incident_id"] == entry["report"]["diagnostics_incident_id"] == incident
        assert entry["report"]["root_cause_timestamp"] == "2026-12-03T02:49:00"


def test_issue_bundle_scrubs_nested_fields_and_retained_log_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    timestamp = "2026-12-03T02:49:15"
    incident = "e94217d7027a4ed3bdf64e991852705a"
    summary = f"[ERROR] RUNTIME(9421,python):{timestamp} incident-{incident} pid=9421 ACL error 507015"
    triage = {
        "schema": "mindie-triage/2",
        "metadata": {"timestamp": timestamp, "incident_id": incident, "processId": 9421},
        "top_events": [{
            "timestamp": timestamp, "summary": summary,
            "source_file": "/srv/private/Plan SilverCedar_Deployment.safetensors",
        }],
    }
    log = tmp_path / "control.log"
    log.write_text(summary.replace(f"incident-{incident}", f"incident_id={incident}"), encoding="utf-8")
    result = tmp_path / "issue.tar.gz"
    assert main([
        "diag", "bundle", "--issue", "--file", str(log), "--from-triage", json.dumps(triage),
        "-o", str(result), "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "issue"
    bundle = _read_bundle_archive(result)
    [entry] = bundle["triage_reports"]
    assert entry["report"]["metadata"] == {}
    [event] = entry["report"]["top_events"]
    assert event == {"source_file": ring.DIAGNOSTIC_MASK, "summary": (
        "[ERROR] RUNTIME([REDACTED:LOCAL_CONTEXT],python):[REDACTED:LOCAL_CONTEXT] "
        "incident-[REDACTED:LOCAL_CONTEXT] [REDACTED:LOCAL_CONTEXT] ACL error 507015"
    )}
    exported = json.dumps(bundle)
    assert all(marker not in exported for marker in (timestamp, incident, "9421", "SilverCedar_Deployment.safetensors"))


@pytest.mark.parametrize("flags", [
    ("--issue", "--mode", "public"),
    ("--mode", "public", "--issue"),
    ("--issue", "--mode", "issue"),
    ("--mode", "issue", "--issue"),
])
def test_bundle_rejects_conflicting_modes(flags: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["diag", "bundle", *flags, "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    error = json.loads(captured.out)
    assert (error["exit_code"], error["error_code"]) == (2, "INVALID_ARGUMENTS")


def test_outbox_cli_is_read_only_for_absent_and_initialized_database(
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = resolve_reporter_db_path()
    assert main(["diag", "--help"]) == 0
    assert "outbox" in capsys.readouterr().out
    assert main(["diag", "outbox", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "initialized": False, "counts": [], "corrupted": False, "error": None,
    }
    assert not db_path.parent.exists()
    with Outbox.open_writable(db_path) as outbox:
        _enqueue(outbox, "fingerprint", time.time())
    before = {path.name: path.read_bytes() for path in db_path.parent.iterdir()}
    assert main(["diag", "--json", "outbox"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "initialized": True, "counts": [["pending", 1]], "corrupted": False, "error": None,
    }
    assert {path.name: path.read_bytes() for path in db_path.parent.iterdir()} == before


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_outbound_report_requires_consent_with_precondition_envelope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...],
) -> None:
    assert main(["diag", "report", *flags, "--project-path", str(tmp_path), "--json"]) == 10
    captured = capsys.readouterr()
    assert captured.err == ""
    envelope = json.loads(captured.out)
    assert (envelope["schema"], envelope["exit_code"], envelope["error_code"]) == (
        "mindie.result/1", 10, "SHARING_SCOPE_REQUIRED",
    )
    assert (envelope["outcome"], envelope["submission"], envelope["is_error"]) == ("failed", "not_sent", True)
    receipt = envelope["payload"]
    assert (receipt["status"], receipt["attempted_count"], receipt["ingested_count"]) == ("skipped_consent", 0, 0)
    assert not resolve_reporter_db_path().exists()


@pytest.mark.parametrize("mode", ["public", "issue"])
@pytest.mark.parametrize("bundle_format", ["tar.gz", "json"])
def test_cli_delivers_projected_incident_bundle(
    mode: str, bundle_format: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    config_home = tmp_path / "config"
    write_consent(tier=ConsentTier.DIAG_ONLY, config_home=config_home, updated_by="test")
    logs = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]) / "logs"

    posix = "/srv/Private Workspace/Fixture Capture/capture.log"
    windows = r"C:\Work Fixtures\private_worker\trace.json"
    encoded = "%252FUsers%252Falice%252Fsecret%252Frepo"
    unc = r"\\fixture-share\team\capture"
    temp = "/tmp/" + "fixture-private.trace"
    endpoint = "private-compute-cell"
    contact = "fixture.owner" + "@mail.invalid"
    access = "FixtureOnlyCredential"
    digest = "9ae1" * 16
    failure_text = (
        f"could not read {posix} while opening the worker\r\n"
        f"could not read {windows} while opening the worker\r\n"
        f"could not read {encoded} while opening the worker"
    )
    mask = "[REDACTED:DIAGNOSTIC]"
    safe_failure_text = "\n".join([f"could not read {mask} while opening the worker"] * 3)
    ring.record_failure(
        "profiler",
        f"aclnnMatmul failed at {posix} during setup",
        RuntimeError(failure_text),
        classification=FaultClassification("internal", "207001", True, diagnostic_path=posix),
        config_home=config_home,
        attributes=((unc, f'load "{windows}"'), ("hostname", endpoint), ("sha256", digest)),
    )
    for filename in ("slot-0.jsonl", "reportable-0.jsonl"):
        raw = (logs / "profiler" / filename).read_text(encoding="utf-8")
        assert all(private not in raw for private in ("Private Workspace", "private_worker", "fixture-share", endpoint))
        assert f"aclnnMatmul failed at {mask} during setup" in raw
        assert "aclnnMatmul" in raw and "207001" in raw and digest in raw

    legacy_event = _event(23, datetime.now(UTC), f"legacy analyze {temp}")
    legacy_event["evidence"] = {"exception_chain": [str(RuntimeError(failure_text)), f"read failed for {contact}"]}
    legacy_event["attributes"] = [["remote_endpoint", endpoint], [posix, f"password={access}"]]
    _write_events(logs / "legacy" / "slot-0.jsonl", [legacy_event])

    attachments_dir = tmp_path / "Offline Attachments" / "Private Attachment Folder"
    attachments_dir.mkdir(parents=True)
    attachment = attachments_dir / contact
    attachment_text = (
        f'{failure_text}\r\nread "{windows}" and {unc}\r\n'
        f"source_path={posix} during setup\r\ncode 207001\r\n"
    )
    attachment.write_bytes(attachment_text.encode())
    triage = attachments_dir / "triage report.json"
    triage.write_text(json.dumps({
        "schema": "mindie-triage/2",
        "details": {
            "contact": contact, "accessToken": access, "nested": [{"endpoint": endpoint}],
            "source_path": "Private Source Folder/raw.log",
            "file_path": "Private File Folder/raw.log",
            "local_path": "Private Local Folder/raw.log",
        },
        "top_events": [
            {"source_id": "runtime/plog/207001", "source_file": posix, "summary": failure_text},
            {"source_id": "runtime/plog/207002", "source_file": windows},
        ],
    }), encoding="utf-8")
    destination = tmp_path / f"incident.{bundle_format}"
    assert main([
        "diag", "bundle", "--mode", mode, "--format", bundle_format, "--output", str(destination),
        "--file", str(attachment), "--from-triage", str(triage), "--json",
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    delivered = destination.read_bytes()
    assert 0 < len(delivered) == receipt["output_bytes"] <= 1024**2
    assert receipt["content_sha256"] == hashlib.sha256(delivered).hexdigest()
    assert receipt["format"] == bundle_format
    if os.name != "nt":
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600

    if bundle_format == "tar.gz":
        assert delivered.startswith(b"\x1f\x8b")
        with tarfile.open(destination, "r:gz") as archive:
            [info] = archive.getmembers()
            assert info.isreg() and info.name == "bundle.json" and info.size <= 1024**2
            assert (info.uid, info.gid, info.uname, info.gname, info.mtime) == (0, 0, "", "", 0)
            member = archive.extractfile(info)
            assert member is not None
            with member:
                payload = member.read()
    else:
        payload = delivered
    bundle = json.loads(payload)
    assert bundle["mode"] == mode
    assert receipt["events_included"] == 2
    assert bundle["events_dropped_redaction"] == 0
    [triage_entry] = bundle["triage_reports"]
    [posix_event, windows_event] = triage_entry["report"]["top_events"]
    assert posix_event["source_id"] == "runtime/plog/207001"
    assert posix_event["summary"] == safe_failure_text
    assert posix_event["source_file"] == ("capture.log" if mode == "issue" else mask)
    assert windows_event["source_file"] == ("trace.json" if mode == "issue" else mask)
    assert all(triage_entry["report"]["details"][field] == mask for field in ("source_path", "file_path", "local_path"))
    legacy = next(event for event in bundle["events"] if event["operation"] == f"legacy analyze {mask}")
    assert legacy["evidence"]["exception_chain"][0] == safe_failure_text
    assert len(payload) <= 1024**2
    [attached] = bundle["attachments"]
    assert attached["name"] != attachment.name
    assert attached["content"].startswith(safe_failure_text + "\n")
    assert f"source_path={mask} during setup" in attached["content"]
    if mode == "public":
        assert attached["source_path"] == mask
        assert legacy["incident_id"] == legacy_event["incident_id"]
    else:
        assert "source_path" not in attached
        assert all("incident_id" not in event for event in bundle["events"])
    exported = json.dumps(bundle, ensure_ascii=False)
    assert all(private not in exported for private in (
        "Private Workspace", "Fixture Capture", "Work Fixtures", "private_worker", "fixture-share",
        "%252F", "%2FUsers", "alice", "Private Attachment Folder", temp, endpoint, contact, access,
    ))
    assert all(public in exported for public in ("aclnnMatmul", "207001", digest))


@pytest.mark.parametrize("mode", ["public", "issue"])
@pytest.mark.parametrize("residual", [
    "%2525252FUsers%2525252Falice%2525252Fsecret%2525252Frepo",
    "[REDACTED:DIAGNOSTIC] Private Fixtures/capture.log",
    r"[REDACTED:DIAGNOSTIC] Private Fixtures\capture.log",
])
def test_bundle_verification_rejects_residual_path_before_replace(
    mode: str, residual: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # Exercise the delivery scan with encoded paths and fragments after a redaction marker.
    attachment = tmp_path / "attachment.log"
    attachment.write_text(f"worker emitted {residual}\n", encoding="utf-8")
    destination = tmp_path / "incident.tar.gz"
    original = b"existing archive placeholder"
    destination.write_bytes(original)
    assert main([
        "diag", "bundle", "--mode", mode, "--file", str(attachment),
        "--output", str(destination), "--json",
    ]) != 0
    captured = capsys.readouterr()
    error = json.loads(captured.out)
    assert error["error_code"] == "BUNDLE_REDACTION_BLOCKED"
    assert all(fragment not in captured.out + captured.err for fragment in ("alice", "Private Fixtures"))
    assert destination.read_bytes() == original


def test_issue_bundle_masks_correlation_fields_and_tokens_in_attached_logs(tmp_path: Path) -> None:
    attachment_path = tmp_path / "attachment.log"
    identifiers = ("a" * 32, "span-audit", "op-audit", "session audit", "incident-audit", "b" * 32)
    attachment_path.write_text(
        'trace_id: {}\nspan_id={}\nop_id: {}\nsession_id="{}"\nincident_id={}\n'
        "free token {} and 192.0.2.10\n".format(*identifiers),
        encoding="utf-8",
    )
    _, text = bundle_doctor.build_bundle(mode="issue", include_files=[attachment_path])
    [attachment] = json.loads(text)["attachments"]
    assert "192.0.2.10" in attachment["content"]
    assert all(value not in attachment["content"] for value in identifiers)
    assert attachment["redactions_applied"] > 0


def test_bundle_rejects_conflicting_format_and_bounds_unpacked_attachment(tmp_path: Path) -> None:
    destination = tmp_path / "bundle.json"
    with pytest.raises(ValueError, match="extension"):
        bundle_doctor.build_bundle(output_path=destination, bundle_format="tar.gz")
    assert not destination.exists()
    log = tmp_path / "burst.log"
    log.write_text('"' * 149000 + "\n" + "more\n" * 30000, encoding="utf-8")
    _, text = bundle_doctor.build_bundle(include_files=[log], output_path=destination)
    [attachment] = json.loads(text)["attachments"]
    assert attachment["truncated"] is True
    assert len(json.dumps(attachment, separators=(",", ":")).encode()) <= 256 * 1024


def test_status_ranks_records_across_slots_and_reports_partial_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "diag"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(root))
    now = datetime.now(UTC)
    older = root / "logs" / "backend" / "slot-0.jsonl"
    newer = root / "logs" / "profiler" / "slot-1.jsonl"
    _write_events(older, [_event(i, now - timedelta(seconds=70-i), f"analyze_{i}") for i in range(8)])
    _write_events(newer, [
        {**_event(i + 20, now + timedelta(seconds=i), f"inspect_{i}"), "attributes": [["note", "x" * 7000]]}
        for i in range(7)
    ])
    # File update time disagrees with incident time.
    os.utime(newer, (now.timestamp() - 120, now.timestamp() - 120))
    before = sorted(root.rglob("*"))
    assert main(["diag", "status", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert [item["operation"] for item in status["recent_failures"]] == [f"inspect_{i}" for i in range(6, 1, -1)]
    assert status["recent_failures_coverage_complete"] is True
    assert sorted(root.rglob("*")) == before

    invalid = _event(100, now + timedelta(minutes=1), "invalid")
    del invalid["classification"]
    valid_records = newer.read_bytes()
    with newer.open("a", encoding="utf-8") as slot:
        slot.write(json.dumps(invalid) + "\n")
    assert main(["diag", "status", "--json"]) == 0
    with_corruption = json.loads(capsys.readouterr().out)
    assert with_corruption["recent_failures"] == status["recent_failures"]
    assert with_corruption["recent_failures_coverage_complete"] is False

    newer.write_bytes(valid_records)
    # Fill the total read budget with complete lines, each slot within the per-file limit.
    line = b" " * (ring.ENTRY_MAX_BYTES - 1) + b"\n"
    slot_bytes = line * (bundle_doctor.SNAPSHOT_TAIL_BYTES // len(line))
    for index in range(bundle_doctor.SNAPSHOT_MAX_READ_BYTES // len(slot_bytes)):
        padding = older.parent / f"slot-{index + 1}.jsonl"
        padding.write_bytes(slot_bytes)
        os.utime(padding, (now.timestamp() + 10, now.timestamp() + 10))
    before = sorted(root.rglob("*"))
    assert main(["diag", "status", "--json"]) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["recent_failures_coverage_complete"] is False
    assert partial["recent_failures"] == []
    assert sorted(root.rglob("*")) == before


def test_cli_slow_finds_real_prune_without_mutating_read_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "diag"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(root))
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test")
    assert main(["diag", "slow", "--surface", "cli", "--threshold-ms", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == []
    assert main(["diag", "report", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"
    assert not root.exists()
    assert main(["diag", "prune", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["expired_count"] == 0
    before = sorted(root.rglob("*"))
    assert main(["diag", "slow", "--surface", "cli", "--threshold-ms", "0", "--json"]) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    assert item["command_or_tool"] == "diag prune"
    assert item["surface"] == "cli" and item["outcome"] == "succeeded"
    # A quick prune can begin and end on the same monotonic clock tick.
    assert item["total_ms"] >= 0 and item["slow_threshold_ms"] > 0
    assert sorted(root.rglob("*")) == before
    assert not resolve_reporter_db_path().exists() and not (root / "state").exists()


def test_subprocess_and_exception_trace_is_private_before_write() -> None:
    ring.configure()
    private_file = "/opt/" + "fixture-private/driver.json"
    exception = RuntimeError(r"read C:\Private Workspace\fixture-private\driver.json during setup")
    raw_token = "FixtureOnlySubprocessToken"
    safe_id = "a9" * 16
    with trace_operation(f"aclnnMatmul at {private_file}", surface="cli", op_id=safe_id):
        record_subprocess_exec(
            ("npu-smi", "--token", raw_token, "--host", "private-compute-cell", private_file),
            exit_code=1,
            duration_ms=42,
            stderr_tail=f"read failed at {private_file}",
        )
        set_trace_outcome(OutcomeState.FAILED, error_code="207008", original_error=str(exception))
    slot = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]) / "logs" / "trace" / "trace-0.jsonl"
    text = slot.read_text(encoding="utf-8")
    event = json.loads(text)
    assert event["op_id"] == safe_id and event["error_code"] == "207008"
    assert event["command_or_tool"].startswith("aclnnMatmul")
    assert event["original_error"] == "read [REDACTED:DIAGNOSTIC] during setup"
    assert event["subprocess_summary"]["argv_head"][0] == "npu-smi"
    assert all(private not in text for private in (private_file, raw_token, "private-compute-cell"))


def test_outbox_preview_prune_and_opportunistic_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db = resolve_reporter_db_path()
    config = tmp_path / "config"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=config)
    now = time.time()
    with Outbox.open_writable(db) as outbox:
        _enqueue(outbox, "leased", now - PENDING_TTL_SECONDS - 3)
        [leased] = outbox.claim_batch(1, lease_token="lease", now=now)
        assert leased.fingerprint == "leased"
        _enqueue(outbox, "boundary", now - PENDING_TTL_SECONDS)
        _enqueue(outbox, "recent", now)
    preview = run_report_drain(dry_run=True, config_home=config, enable_gitleaks=False, now=now)
    assert preview.would_expire_count == 1 and preview.expired_pending_count == 0
    assert {entry.state for entry in Outbox.read_entries_readonly(db)} == {"pending"}

    assert main(["diag", "prune", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["expired_count"] == 1
    state = {entry.fingerprint: entry.state for entry in Outbox.read_entries_readonly(db)}
    assert state == {"boundary": "expired", "leased": "pending", "recent": "pending"}

    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    with Outbox.open_writable(db) as outbox:
        _enqueue(outbox, "opportunistic", now - PENDING_TTL_SECONDS - 4)
    assert main(["diag", "bundle", "-o", str(tmp_path / "bundle.json")]) == 0
    state = {entry.fingerprint: entry.state for entry in Outbox.read_entries_readonly(db)}
    assert state["opportunistic"] == "expired" and state["leased"] == "pending"


def test_incident_text_projection_preserves_python_source_rules(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    snippet = 'token = "q7"\nresult = op / divisor\n'
    source.write_text(snippet, encoding="utf-8")
    assert scan_source_files([source], repo_root=tmp_path) == ()
    projected = ring.redact_diagnostic_text(snippet)
    assert "q7" not in projected and "op / divisor" in projected


def test_host_queue_zipapp_stays_within_remote_script_budget() -> None:
    assert len(load_host_queue_payload()) <= 98_304


def test_issue_bundle_strips_colon_separated_correlation_values(tmp_path):
    """Colon-separated correlation tokens (e.g. op_id=op:2026:abc123) must not leak suffixes."""
    from mindie_agent.diagnostics.bundle_doctor import _strip_issue_correlations

    cleaned = _strip_issue_correlations("op_id=op:2026:abc123 trace_id=tr:99:deadbeef")
    assert "2026" not in cleaned
    assert "abc123" not in cleaned
    assert "deadbeef" not in cleaned
    assert cleaned == "op_id=[REDACTED:LOCAL_CONTEXT] trace_id=[REDACTED:LOCAL_CONTEXT]"
    # Idempotency check
    assert _strip_issue_correlations(cleaned) == cleaned
