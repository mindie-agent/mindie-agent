# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive tests for mindie_agent.diagnostics (ring, context, classifier,
evidence, outbox, reporter, bundle_doctor, and diag/doctor CLI).
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import linecache
import os
import sqlite3
import ssl
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier

import pytest
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.locks import try_singleflight_lock
from mindie_agent.core.observability import emit_event, start_span
from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError, ExitCode, MindieCoreError
from mindie_agent.core.process import ProcessSpec, process_start_signature, run_owned
from mindie_agent.diagnostics import (
    MAX_DRAIN_BATCH,
    NEVER_REPORTABLE_CATEGORIES,
    PROXY_TRANSPORT_ENV_ALLOWLIST,
    BudgetExhaustedError,
    ExceptionEvidence,
    Outbox,
    QueueFullError,
    Recorder,
    StackFrameEvidence,
    TransportError,
    active_consent_scope_key,
    bind_self_log_root,
    build_bundle,
    build_transport_env,
    child_env_with_context,
    close_all_recorders,
    compute_build_fingerprint,
    compute_fault_signature,
    configure,
    current_correlation,
    drain_receipt_to_tool_result,
    exception_evidence,
    export_issue_event,
    export_public_event,
    get_recorder,
    local_snapshot,
    merge_subprocess_evidence,
    operation_context,
    parse_context_env,
    prune_diagnostics,
    public_os_attributes,
    record_failure,
    render_triage_card,
    run_diag_cli,
    run_doctor,
    run_report_drain,
    serialize_context_env,
    strip_context_for_public_issue,
    update_failure_policy,
    validate_evidence,
)
from mindie_agent.diagnostics.api import FaultClassification
from mindie_agent.diagnostics.cli import main as diag_cli_main
from mindie_agent.diagnostics.context import (
    ENV_CONTEXT_KEY,
    ENV_INVOCATION_TOKEN_KEY,
    MAX_CONTEXT_ENV_BYTES,
    new_hex32,
)
from mindie_agent.diagnostics.reporter import build_source_permalink
from mindie_agent.diagnostics.ring import (
    DIAG_EVENT_SCHEMA,
    ENTRY_MAX_BYTES,
    MAX_RECORDER_CACHE,
    SLOT_COUNT,
    SLOT_MAX_BYTES,
)

if sys.platform != "win32":
    import fcntl


@pytest.fixture(autouse=True)
def _clean_recorders() -> None:
    close_all_recorders()
    configure()
    yield
    close_all_recorders()


# ---------------------------------------------------------------------------
# 1. ring.py tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_ring_redacts_string_attributes_before_persisting_either_slot(tmp_path: Path) -> None:
    cfg_home = tmp_path / "cfg"
    diag_root = tmp_path / "diag"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    pat = "ghp_" + "1234567890abcdefghijklmnopqrstuvwx"
    prefix = "x" * 491 + " "
    incident_id = record_failure(
        "coord",
        "attribute_redaction",
        config_home=cfg_home,
        diagnostics_root=diag_root,
        attributes={
            "detail": f"lookup failed for {pat}",
            "boundary": prefix + pat,
            "long_message": "x" * 600,
            "attempt": 3,
            "retryable": False,
            "optional": None,
            "password": "dropped-sensitive-value",
        },
    )

    comp_dir = diag_root / "logs" / "coord"
    for slot in ("slot-0.jsonl", "reportable-0.jsonl"):
        raw = (comp_dir / slot).read_bytes()
        assert b"ghp_" not in raw
        assert b"dropped-sensitive-value" not in raw
        record = json.loads(raw)
        assert record["incident_id"] == incident_id
        assert dict(record["attributes"]) == {
            "detail": "lookup failed for [REDACTED:GITHUB_TOKEN]",
            "boundary": prefix + "[REDACTED:GITHUB_TOKEN]"[:20],
            "long_message": "x" * 512,
            "attempt": 3,
            "retryable": False,
            "optional": None,
        }


def _wait_for_rotation_writers(*paths: Path) -> None:
    deadline = Deadline.from_timeout(15)
    while not all(path.is_file() for path in paths):
        if deadline.is_expired():
            raise TimeoutError(f"Timed out waiting for ring writer signals: {paths}")
        time.sleep(0.01)


def _write_rotation_batch(root: Path, writer: int, count: int) -> list[str]:
    _wait_for_rotation_writers(root / "start")
    attributes = tuple((f"detail_{field:02d}", "x" * 500) for field in range(29))
    classification = FaultClassification(
        category="internal", reason_code="rotation_test", reportable=False,
    )
    deadline = Deadline.from_timeout(12)
    incident_ids = []
    for index in range(count):
        if index == count // 2:
            (root / f"halfway-{writer}").touch()
            _wait_for_rotation_writers(root / "continue")
        incident_id = f"{writer * count + index + 1:032x}"
        while True:
            try:
                recorded_id = record_failure(
                    "rotation",
                    f"writer_{writer:02d}_{index:02d}",
                    incident_id=incident_id,
                    classification=classification,
                    attributes=attributes,
                    diagnostics_root=root,
                    component_version="test",
                    git_commit="a" * 40,
                )
            except MindieCoreError as exc:
                if (
                    exc.error_code != "DIAG_INCIDENT_RECORDING_FAILED"
                    or exc.__cause__ is not None
                    or deadline.is_expired()
                ):
                    raise
                time.sleep(0.001)
            else:
                assert recorded_id == incident_id
                incident_ids.append(recorded_id)
                break
    return incident_ids


@pytest.mark.tier1
def test_ring_rotates_real_1mib_slots_with_eight_threads_and_two_processes(tmp_path: Path) -> None:
    count = 48
    test_file = Path(__file__).resolve()
    thread_ready = Barrier(9, timeout=15)
    comp_dir = tmp_path / "logs" / "rotation"
    archived_paths = [comp_dir / f"slot-{idx}.jsonl" for idx in range(1, SLOT_COUNT)]

    def thread_writer(writer: int) -> list[str]:
        thread_ready.wait()
        return _write_rotation_batch(tmp_path, writer, count)

    def process_writer(writer: int) -> list[str]:
        script = (
            "import json, runpy, sys\n"
            "from pathlib import Path\n"
            "write = runpy.run_path(sys.argv[1])['_write_rotation_batch']\n"
            "root = Path(sys.argv[2])\n"
            "(root / f'ready-{sys.argv[3]}').touch()\n"
            "print(json.dumps(write(root, int(sys.argv[3]), int(sys.argv[4]))))\n"
        )
        result = run_owned(
            ProcessSpec(
                argv=(
                    sys.executable, "-E", "-B", "-c", script, str(test_file), str(tmp_path),
                    str(writer), str(count),
                ),
                cwd=test_file.parents[2],
                deadline=Deadline.from_timeout(25),
            )
        )
        assert result.exit_code == 0 and not result.timed_out, result.stderr
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=10) as workers:
        processes = [workers.submit(process_writer, writer) for writer in range(8, 10)]
        threads = [workers.submit(thread_writer, writer) for writer in range(8)]
        thread_ready.wait()
        _wait_for_rotation_writers(tmp_path / "ready-8", tmp_path / "ready-9")
        (tmp_path / "start").touch()
        _wait_for_rotation_writers(*(tmp_path / f"halfway-{writer}" for writer in range(10)))
        archived_before = {path.read_bytes().split(b"\n", 1)[0] for path in archived_paths}
        assert len(archived_before) == 3
        (tmp_path / "continue").touch()
        completed = [incident_id for task in threads + processes for incident_id in task.result()]

    assert len(completed) == len(set(completed)) == 10 * count
    assert SLOT_MAX_BYTES == 1024 * 1024
    archived_after = {path.read_bytes().split(b"\n", 1)[0] for path in archived_paths}
    assert len(archived_after) == 3
    assert archived_before.isdisjoint(archived_after)
    slots = sorted(comp_dir.glob("slot-*.jsonl"))
    assert [path.name for path in slots] == [f"slot-{idx}.jsonl" for idx in range(SLOT_COUNT)]
    retained = set()
    for idx, slot in enumerate(slots):
        contents = slot.read_bytes()
        assert 0 < len(contents) <= SLOT_MAX_BYTES
        if idx:
            assert len(contents) > SLOT_MAX_BYTES - ENTRY_MAX_BYTES
        for line in contents.splitlines(keepends=True):
            assert line.endswith(b"\n") and b"\r" not in line and len(line) <= ENTRY_MAX_BYTES
            record = json.loads(line)
            assert record["schema"] == DIAG_EVENT_SCHEMA
            assert record["truncated"] is False
            assert len(record["attributes"]) == 29
            incident_id = record["incident_id"]
            assert incident_id not in retained
            retained.add(incident_id)
            writer, index = divmod(int(incident_id, 16) - 1, count)
            assert record["operation"] == f"writer_{writer:02d}_{index:02d}"
    assert retained < set(completed)


@pytest.mark.tier1
def test_ring_rotation_slot_caps_entry_truncation_and_fd_closure(tmp_path: Path) -> None:
    diag_root = tmp_path / "diag"
    comp_dir = diag_root / "logs" / "sim"

    # Use small slot_max_bytes to deterministically trigger >4 rotations
    rec_ids: list[str] = []
    for idx in range(18):
        rid = record_failure(
            "sim",
            f"step_{idx}",
            RuntimeError("boom"),
            diagnostics_root=diag_root,
            attributes=(
                ("step", idx),
                ("password", "super-secret-value"),
                ("api_key", "ghp_" + "123456789012345678901234567890"),
                ("note", "x" * 400),
            ),
            slot_max_bytes=1024,
        )
        rec_ids.append(rid)

    slot_files = sorted(p.name for p in comp_dir.glob("slot-*.jsonl"))
    assert len(slot_files) <= SLOT_COUNT
    assert "slot-0.jsonl" in slot_files
    assert "slot-3.jsonl" in slot_files
    assert "slot-4.jsonl" not in slot_files

    # Verify 0600 permissions on POSIX and sensitive key stripping
    all_lines: list[dict[str, object]] = []
    for p in comp_dir.glob("slot-*.jsonl"):
        if os.name != "nt":
            assert stat.S_IMODE(p.stat().st_mode) == 0o600
        for raw_line in p.read_bytes().splitlines():
            assert len(raw_line) + 1 <= ENTRY_MAX_BYTES
            text = raw_line.decode("ascii")
            assert "super-secret-value" not in text
            assert ("ghp_" + "1234567890") not in text
            all_lines.append(json.loads(text))
    assert all_lines

    # Verify <=16 KiB cap with huge attributes/evidence forces structured truncation
    big_frames = tuple(
        StackFrameEvidence(module="mindie_agent.diagnostics.ring", function=f"fn_{i}", line=i + 1)
        for i in range(24)
    )
    big_ev = ExceptionEvidence(
        component="sim",
        stack_frames=big_frames,
        exception_chain=("RuntimeError",),
        reason_code="huge_payload",
    )
    big_attrs = tuple((f"k_{i}", "v" * 512) for i in range(32))
    big_id = record_failure(
        "sim",
        "huge_op",
        evidence=big_ev,
        attributes=big_attrs,
        diagnostics_root=diag_root,
    )
    slot0_lines = (comp_dir / "slot-0.jsonl").read_bytes().splitlines()
    matched = [ln for ln in slot0_lines if big_id.encode("ascii") in ln]
    assert matched
    assert len(matched[-1]) + 1 <= ENTRY_MAX_BYTES
    parsed_big = json.loads(matched[-1].decode("ascii"))
    assert parsed_big["truncated"] is True

    # Verify data segment FD is closed immediately (no open FD pointing to slot-0.jsonl)
    if sys.platform != "win32":
        slot0_path = comp_dir / "slot-0.jsonl"
        slot0_ino = slot0_path.stat().st_ino
        fd_dir = Path("/dev/fd") if Path("/dev/fd").exists() else Path("/proc/self/fd")
        open_slot_inodes: list[int] = []
        for entry in fd_dir.iterdir():
            try:
                st = os.fstat(int(entry.name))
                if st.st_ino == slot0_ino:
                    open_slot_inodes.append(st.st_ino)
            except TimeoutError:
                raise
            except OSError:
                continue
        assert not open_slot_inodes, "Data segment FD must be closed immediately after write!"


@pytest.mark.tier1
def test_ring_idempotency_lock_contention_lru_and_self_log_isolation(tmp_path: Path) -> None:
    diag_root = tmp_path / "diag"
    fixed_id = new_hex32()

    # Idempotent incident_id pass-through & dedup
    r1 = record_failure("coord", "op_a", RuntimeError("x"), incident_id=fixed_id, diagnostics_root=diag_root)
    r2 = record_failure("coord", "op_a", RuntimeError("x"), incident_id=fixed_id, diagnostics_root=diag_root)
    assert r1 == fixed_id and r2 == fixed_id
    lines = (diag_root / "logs" / "coord" / "slot-0.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    # Non-blocking contention reports unconfirmed persistence immediately
    lock_path = diag_root / "logs" / "coord" / ".ring.lock"
    held = try_singleflight_lock(lock_path)
    assert held and held.lock_path == lock_path and lock_path.is_file()
    try:
        recorder = get_recorder("coord", diagnostics_root=diag_root)
        t0 = time.perf_counter()
        with pytest.raises(MindieCoreError) as exc:
            record_failure("coord", "op_b", RuntimeError("y"), diagnostics_root=diag_root)
        assert exc.value.error_code == "DIAG_INCIDENT_RECORDING_FAILED"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0
        assert recorder.dropped_records >= 1
        assert recorder.logging_failed is True
    finally:
        held.close()

    # Isolated diagnostics-self root forces reportable=False and never writes reportable-0.jsonl
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test")
    self_root = diag_root / "diagnostics-self"
    with bind_self_log_root(self_root):
        record_failure("reporter", "self_err", RuntimeError("boom"), diagnostics_root=diag_root)
    self_slot = self_root / "reporter" / "slot-0.jsonl"
    assert self_slot.exists()
    assert not (self_root / "reporter" / "reportable-0.jsonl").exists()
    assert not (diag_root / "logs" / "reporter").exists()
    rec_self = json.loads(self_slot.read_text(encoding="utf-8").splitlines()[0])
    assert rec_self["classification"]["reportable"] is False

    # Consent ALLOWED writes reportable-0.jsonl in normal mode
    record_failure("debugger", "normal_err", RuntimeError("bug"), diagnostics_root=diag_root)
    assert (diag_root / "logs" / "debugger" / "reportable-0.jsonl").exists()

    # LRU cache bounded to 32
    for i in range(MAX_RECORDER_CACHE + 5):
        get_recorder(f"comp_{i}", diagnostics_root=diag_root)
    from mindie_agent.diagnostics import ring as ring_mod

    assert len(ring_mod._FAILURE_RECORDERS) <= MAX_RECORDER_CACHE


@pytest.mark.tier1
def test_observability_sink_wired_and_zero_write_on_success(tmp_path: Path) -> None:
    diag_root = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"])
    assert not diag_root.exists()

    # Normal succeeded span writes ZERO files
    with start_span("healthy_op"):
        emit_event("custom.info", "op_1", (("k", "v"),))
    assert not diag_root.exists()

    # Failed span triggers non-blocking fault ring capture
    with pytest.raises(RuntimeError), start_span("failing_op"):
        raise RuntimeError("boom")
    assert (diag_root / "logs" / "core" / "slot-0.jsonl").exists()


# ---------------------------------------------------------------------------
# 2. context.py tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_context_vars_env_cap_and_public_issue_stripping() -> None:
    assert current_correlation() is None
    rec = Recorder("sim")
    with rec.operation("outer_op") as outer:
        assert outer.context.parent_operation_id is None
        assert outer.context.active_phases == ("outer_op",)
        with outer.phase("stage_1") as p1:
            assert p1.trace_id == outer.context.trace_id
            assert p1.operation_id == outer.context.operation_id
            assert len(p1.phase_id or "") == 32
            assert p1.active_phases == ("outer_op", "stage_1")
            env_child = child_env_with_context({})
            raw_ctx = env_child[ENV_CONTEXT_KEY]
            assert len(raw_ctx.encode("utf-8")) <= MAX_CONTEXT_ENV_BYTES
            parsed = parse_context_env(raw_ctx)
            assert parsed == p1

        with operation_context("inner_op") as inner:
            assert inner.context.trace_id == outer.context.trace_id
            assert inner.context.parent_operation_id == outer.context.operation_id

    assert current_correlation() is None

    # Oversized (>2048 B) and malformed env silently return None with zero exceptions
    assert parse_context_env("x" * (MAX_CONTEXT_ENV_BYTES + 1)) is None
    assert parse_context_env("{not-json") is None
    assert parse_context_env(json.dumps({"trace_id": "bad", "operation_id": new_hex32()})) is None

    # Long active_phases truncated to stay <=2048 B
    with operation_context("p0") as scope:
        for i in range(25):
            with scope.phase(f"phase_{i}_" + "a" * 80):
                encoded = serialize_context_env()
                assert len(encoded.encode("utf-8")) <= MAX_CONTEXT_ENV_BYTES

    # Public issue stripping removes all correlation/PID/timestamp/tokens/consent_scope_key
    raw_record: dict[str, object] = {
        "schema": "mindie.diag.event/2",
        "incident_id": new_hex32(),
        "component": "sim",
        "operation": "run",
        "status": "error",
        "timestamp_utc": "2026-11-29T00:00:00Z",
        "pid": 12345,
        "consent_scope_key": "global:r1:diag-only",
        "correlation": {
            "trace_id": new_hex32(),
            "operation_id": new_hex32(),
            "parent_operation_id": new_hex32(),
            "phase_id": new_hex32(),
            "active_phases": ["a", "b"],
        },
        ENV_CONTEXT_KEY: '{"trace_id":"abc"}',
        ENV_INVOCATION_TOKEN_KEY: "secret-inv-token",
        "attributes": [
            ["safe_key", "safe_val"],
            ["trace_id", new_hex32()],
            [ENV_CONTEXT_KEY, "should_strip"],
            [ENV_INVOCATION_TOKEN_KEY, "should_strip"],
        ],
    }
    stripped = strip_context_for_public_issue(raw_record)
    for forbidden in (
        "timestamp_utc",
        "correlation",
        "pid",
        "consent_scope_key",
        ENV_CONTEXT_KEY,
        ENV_INVOCATION_TOKEN_KEY,
    ):
        assert forbidden not in stripped
    assert stripped["attributes"] == [["safe_key", "safe_val"]]


# ---------------------------------------------------------------------------
# 3. classifier.py tests (P1.8)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_classifier_zero_str_exc_reading_and_all_8_never_reportable() -> None:
    assert len(NEVER_REPORTABLE_CATEGORIES) == 8

    class PoisonedError(Exception):
        def __str__(self) -> str:
            raise AssertionError("Classifier MUST NEVER call str(exc)!")

        def __repr__(self) -> str:
            raise AssertionError("Classifier MUST NEVER call repr(exc)!")

    # Poisoned internal error classifies cleanly without touching __str__ or __repr__
    res = update_failure_policy(PoisonedError("secret payload should never be read"))
    assert res.category == "internal"
    assert res.reportable is True
    assert res.nodes_inspected == 1

    # Poisoned never-reportable category
    for cat in NEVER_REPORTABLE_CATEGORIES:
        exc = PoisonedError("sensitive")
        exc.category = cat  # type: ignore[attr-defined]
        cls = update_failure_policy(exc)
        assert cls.category == cat
        assert cls.reportable is False

    # Specific built-in / stdlib / core exceptions
    assert update_failure_policy(KeyboardInterrupt()).category == "cancelled"
    assert update_failure_policy(asyncio.CancelledError()).category == "cancelled"
    assert update_failure_policy(ssl.SSLCertVerificationError("x")).category == "credentials"
    assert update_failure_policy(ConnectionResetError()).category == "connectivity"
    assert update_failure_policy(PermissionError(errno.EACCES, "denied")).category == "permission"
    assert update_failure_policy(OSError(errno.ENOSPC, "no space")).category == "prerequisite"
    assert update_failure_policy(DrvFSUnsupportedError(Path("/mnt/c/x"), "drvfs")).category == "prerequisite"

    # Owned ImportError is reportable internal dependency failure
    imp_err = ModuleNotFoundError("missing", name="mindie_agent.core")
    cls_imp = update_failure_policy(imp_err)
    assert cls_imp.category == "internal"
    assert cls_imp.reason_code == "runtime_dependency_missing"
    assert cls_imp.reportable is True


@pytest.mark.tier0
def test_classifier_32_node_bfs_and_timeout_vs_oserror() -> None:
    # TimeoutError MUST classify as connectivity (NOT generic OSError) and extract no errno/path
    to_err = TimeoutError(errno.ETIMEDOUT, "timed out")
    to_err.diagnostic_path = "outbox_db"  # type: ignore[attr-defined]
    cls_to = update_failure_policy(to_err)
    assert cls_to.category == "connectivity"
    assert cls_to.reportable is False
    assert cls_to.errno is None
    assert cls_to.diagnostic_path is None
    assert public_os_attributes(to_err) == (None, None)

    # Regular OSError extracts allowlisted logical label ONLY (rejects real filesystem paths)
    os_ok = OSError(errno.EACCES, "denied")
    os_ok.diagnostic_path = "privacy_file"  # type: ignore[attr-defined]
    assert public_os_attributes(os_ok) == (errno.EACCES, "privacy_file")

    os_bad_path = OSError(errno.EACCES, "denied")
    os_bad_path.diagnostic_path = "/Users/" + "alice/.mindie/privacy.json"  # type: ignore[attr-defined]
    assert public_os_attributes(os_bad_path) == (errno.EACCES, None)

    # Build 40-node exception chain -> bounded at 32 nodes with chain_truncated=True
    tail = RuntimeError("node_39")
    cur: BaseException = tail
    for i in range(38, -1, -1):
        nxt = RuntimeError(f"node_{i}")
        nxt.__cause__ = cur
        cur = nxt
    cls_long = update_failure_policy(cur)
    assert cls_long.nodes_inspected == 32
    assert cls_long.chain_truncated is True

    # ExceptionGroup wrapping PermissionError inside RuntimeError -> priority selects permission
    grp = ExceptionGroup("eg", [RuntimeError("a"), PermissionError(errno.EPERM, "b")])
    cls_grp = update_failure_policy(grp)
    assert cls_grp.category == "permission"
    assert cls_grp.reportable is False


# ---------------------------------------------------------------------------
# 4. evidence.py tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_evidence_pure_in_memory_zero_linecache_lexical_source_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_linecache(*args: object, **kwargs: object) -> str:
        raise AssertionError("evidence.py MUST NEVER call linecache!")

    # Build genuine CPython traceback spanning 28 owned frames inside source_root + 2 external frames
    src_root = "/opt/repo"
    chain_specs: list[tuple[str, str, str]] = [
        ("/etc/outside/evil.py", "mindie_agent.fake", "leak"),
        ("/opt/repo/../escape/bad.py", "mindie_agent.fake", "escape"),
        *(
            (
                f"/opt/repo/mindie_agent/diagnostics/mod_{i}.py",
                f"mindie_agent.diagnostics.mod_{i}",
                f"fn_{i}",
            )
            for i in range(1, 29)
        ),
    ]

    def _compile_step(filename: str, mod_name: str, fn_name: str, nxt: object) -> object:
        body = (
            f"def {fn_name}():\n"
            + ("    _nxt()\n" if nxt is not None else "    raise ValueError('leaf')\n")
        )
        ns: dict[str, object] = {"__name__": mod_name, "_nxt": nxt}
        exec(compile(body, filename, "exec"), ns)
        return ns[fn_name]

    entry_fn: object = None
    for filename, mod_name, fn_name in reversed(chain_specs):
        entry_fn = _compile_step(filename, mod_name, fn_name, entry_fn)

    with pytest.raises(ValueError, match="^leaf$") as caught:
        entry_fn()  # type: ignore[operator]
    root_exc = caught.value
    assert root_exc.__traceback__.tb_frame.f_code.co_filename == __file__

    # Wrap in 10-layer causal chain (within 64-layer cap, exceeds 8-name cap)
    cur: BaseException = root_exc
    for i in range(10):
        nxt_exc = RuntimeError(f"wrap_{i}")
        nxt_exc.__cause__ = cur
        cur = nxt_exc

    # Also build a 70-layer chain to verify strict 64-layer walk bound
    deep: BaseException = ValueError("beyond_64")
    deep.__traceback__ = root_exc.__traceback__
    for i in range(69):
        nxt_deep = RuntimeError(f"deep_{i}")
        nxt_deep.__cause__ = deep
        deep = nxt_deep

    # Strictly forbid linecache during evidence collection & validation
    with monkeypatch.context() as mp:
        mp.setattr(linecache, "getline", _forbid_linecache)
        mp.setattr(linecache, "getlines", _forbid_linecache)
        mp.setattr(linecache, "checkcache", _forbid_linecache)
        ev = exception_evidence("diagnostics", cur, source_root=src_root)
        ev_deep = exception_evidence("diagnostics", deep, source_root=src_root)

        # validate_evidence MUST recompute forged stack_fingerprint and reject tainted strings
        forged = ExceptionEvidence(
            component="diagnostics",
            stack_frames=(
                StackFrameEvidence(module="mindie_agent.diagnostics.ring", function="write", line=42),
            ),
            stack_fingerprint="0" * 64,
            reason_code="ghp_" + "12345678901234567890123456",
            soc_generation="a3",
        )
        validated = validate_evidence(forged)

        # merge_subprocess_evidence overrides wrapper with validated child root cause
        parent_ev = ExceptionEvidence(
            component="coord",
            stack_frames=(
                StackFrameEvidence(module="mindie_agent.coord.runner", function="wait", line=10),
            ),
            exception_chain=("RuntimeError",),
        )
        merged = merge_subprocess_evidence(
            parent_ev,
            {
                "component": "debugger",
                "stack_frames": [
                    {
                        "module": "mindie_agent.debugger.triage",
                        "function": "scan",
                        "line": 77,
                        "init": False,
                    }
                ],
                "stack_fingerprint": "f" * 64,
                "exception_chain": ["KeyError"],
                "reason_code": "root_bug",
            },
        )

    assert len(ev.stack_frames) == 24
    assert ev.stack_truncated is True
    assert len(ev.exception_chain) == 8
    assert ev.exception_chain[-1] == "ValueError"
    assert all(f.module.startswith("mindie_agent.diagnostics.mod_") for f in ev.stack_frames)
    assert all(f.function not in ("leak", "escape") for f in ev.stack_frames)
    assert ev.stack_fingerprint is not None and len(ev.stack_fingerprint) == 64

    # 70-layer chain strictly stops at 64 layers (does not walk to layer 69 ValueError)
    assert len(ev_deep.exception_chain) == 8
    assert "ValueError" not in ev_deep.exception_chain
    assert ev_deep.stack_frames == ()

    assert validated.stack_fingerprint != "0" * 64
    assert validated.reason_code is None
    assert validated.soc_generation == "a3"

    assert merged.component == "debugger"
    assert merged.stack_frames[0].module == "mindie_agent.debugger.triage"
    assert merged.stack_fingerprint != "f" * 64
    assert merged.reason_code == "root_bug"


# ---------------------------------------------------------------------------
# 5. outbox.py tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_outbox_two_table_without_rowid_ddl_lazy_init_and_7d_ttl(tmp_path: Path) -> None:
    db_path = tmp_path / "state" / "reporter.sqlite3"

    # Lazy read_summary on absent DB creates ZERO files/dirs
    summary0 = Outbox.read_summary(db_path)
    assert summary0.initialized is False
    assert summary0.corrupted is False
    assert not db_path.exists()
    assert not db_path.parent.exists()

    t0 = 1_700_000_000.0
    with Outbox.open_writable(db_path) as obx:
        # Verify strictly 2 tables (`meta` + `outbox`), both WITHOUT ROWID, zero cursors/publications
        rows = obx._conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        table_names = [str(r[0]) for r in rows]
        assert table_names == ["meta", "outbox"]
        assert "cursors" not in table_names
        assert "publications" not in table_names
        for _, sql in rows:
            assert "WITHOUT ROWID" in str(sql).upper()

        base_kwargs = {
            "build_fingerprint": "bfp_1",
            "fault_signature": "fsig_1",
            "component": "sim",
            "operation": "solve",
            "repository": "Ascend/MindIE-Agent",
            "provider": "github",
            "consent_revision": 1,
            "consent_json": '{"tier":"diag-only"}',
            "payload_json": '{"schema":"mindie.diag.event/2"}',
        }

        # 1. Untouched pending row (>7d old) -> MUST expire
        assert obx.enqueue(fingerprint="fp_pending_old", incident_id=new_hex32(), seen_at=t0, **base_kwargs)
        # 2. Uncertain row (>7d old, begin_post committed) -> MUST NEVER expire
        assert obx.enqueue(fingerprint="fp_uncertain_old", incident_id=new_hex32(), seen_at=t0, **base_kwargs)
        claimed_u = obx.claim_batch(10, lease_token="tok_u", now=t0 + 10)
        assert any(e.fingerprint == "fp_uncertain_old" for e in claimed_u)
        u_after = obx.begin_post("fp_uncertain_old", lease_token="tok_u", now=t0 + 11)
        assert u_after.state == "uncertain"
        assert u_after.attempts == 1
        assert u_after.attempt_timestamp == t0 + 11
        # Release lease on pending_old so only pending_old stays untouched pending attempts=0
        obx.release_lease("fp_pending_old", lease_token="tok_u", now=t0 + 11)

        # 3. Retry row with attempts>0 (>7d old) -> MUST NEVER expire
        assert obx.enqueue(fingerprint="fp_retry_old", incident_id=new_hex32(), seen_at=t0, **base_kwargs)
        obx._conn.execute(
            "UPDATE outbox SET state='retry', attempts=1 WHERE fingerprint='fp_retry_old'"
        )

        # 4. Published row (>7d old) -> MUST NEVER expire
        assert obx.enqueue(fingerprint="fp_pub_old", incident_id=new_hex32(), seen_at=t0, **base_kwargs)
        obx.mark_published("fp_pub_old", issue_number=42, issue_url="https://github.com/x/y/issues/42", now=t0 + 5)

        # 5. Fresh pending row (<7d old) -> MUST stay pending
        assert obx.enqueue(
            fingerprint="fp_pending_fresh",
            incident_id=new_hex32(),
            seen_at=t0 + 6 * 86400,
            **base_kwargs,
        )

        # Run 7d TTL at t0 + 8 days
        expired_n = obx.expire_stale_pending(now=t0 + 8 * 86400)
        assert expired_n == 1
        assert obx.get_entry("fp_pending_old").state == "expired"  # type: ignore[union-attr]
        assert obx.get_entry("fp_uncertain_old").state == "uncertain"  # type: ignore[union-attr]
        assert obx.get_entry("fp_retry_old").state == "retry"  # type: ignore[union-attr]
        assert obx.get_entry("fp_pub_old").state == "published"  # type: ignore[union-attr]
        assert obx.get_entry("fp_pending_fresh").state == "pending"  # type: ignore[union-attr]

    # Capacity limit test
    cap_db = tmp_path / "state" / "cap.sqlite3"
    with Outbox.open_writable(cap_db, capacity=2) as obx2:
        for i in range(2):
            obx2.enqueue(
                fingerprint=f"fp_{i}",
                build_fingerprint=f"b_{i}",
                fault_signature=f"s_{i}",
                incident_id=new_hex32(),
                component="sim",
                operation="op",
                repository="Ascend/MindIE-Agent",
                provider="github",
                consent_revision=1,
                consent_json="{}",
                payload_json="{}",
            )
        with pytest.raises(QueueFullError):
            obx2.enqueue(
                fingerprint="fp_overflow",
                build_fingerprint="b_3",
                fault_signature="s_3",
                incident_id=new_hex32(),
                component="sim",
                operation="op",
                repository="Ascend/MindIE-Agent",
                provider="github",
                consent_revision=1,
                consent_json="{}",
                payload_json="{}",
            )

    # Zero-byte corrupt DB is reported honestly without recreation
    corrupt_db = tmp_path / "state" / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"")
    c_summary = Outbox.read_summary(corrupt_db)
    assert c_summary.initialized is True
    assert c_summary.corrupted is True
    assert c_summary.error == "outbox_corrupted"
    assert corrupt_db.stat().st_size == 0


# ---------------------------------------------------------------------------
# 6. reporter.py tests
# ---------------------------------------------------------------------------


class _FakeTransport:
    """In-memory mock IssueTransport for deterministic reporter state-machine testing."""

    def __init__(
        self,
        *,
        provider: str = "github",
        repository: str = "Ascend/MindIE-Agent",
        max_response_bytes: int = 8 * 1024 * 1024,
        search_results: list[tuple[list[dict[str, object]], bool]] | None = None,
        list_results: list[tuple[list[dict[str, object]], bool]] | None = None,
        comment_results: list[tuple[list[dict[str, object]], bool]] | None = None,
        bytes_per_call: int = 128,
        fail_create: Exception | None = None,
    ) -> None:
        self.provider = provider
        self.repository = repository
        self.response_bytes_used = 0
        self.max_response_bytes = max_response_bytes
        self._search_results = list(search_results or [])
        self._list_results = list(list_results or [])
        self._comment_results = list(comment_results or [])
        self._bytes_per_call = bytes_per_call
        self._fail_create = fail_create
        self.created_issues: list[tuple[str, str]] = []
        self.created_comments: list[tuple[int, str]] = []
        self.search_calls = 0
        self.list_calls = 0
        self.comment_list_calls = 0

    def _charge(self) -> None:
        self.response_bytes_used += self._bytes_per_call
        if self.response_bytes_used > self.max_response_bytes:
            raise BudgetExhaustedError(self.response_bytes_used, self.max_response_bytes)

    def begin_cycle(self, *, timeout_s: float = 30.0) -> None:
        self.response_bytes_used = 0

    def search_issues(
        self, marker: str, *, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        self.search_calls += 1
        self._charge()
        if self._search_results:
            idx = min(page - 1, len(self._search_results) - 1)
            return self._search_results[idx]
        return (), False

    def list_recent_issues(
        self, *, since_iso: str, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        self.list_calls += 1
        self._charge()
        if self._list_results:
            idx = min(page - 1, len(self._list_results) - 1)
            return self._list_results[idx]
        return (), False

    def list_issue_comments(
        self, issue_number: int, *, page: int, per_page: int = 25
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        self.comment_list_calls += 1
        self._charge()
        if self._comment_results:
            idx = min(page - 1, len(self._comment_results) - 1)
            return self._comment_results[idx]
        return (), False

    def create_issue(
        self, *, title: str, body: str, labels: Sequence[str] = ()
    ) -> tuple[int, str]:
        self._charge()
        if self._fail_create is not None:
            raise self._fail_create
        num = 100 + len(self.created_issues) + 1
        self.created_issues.append((title, body))
        host = "gitcode.com" if self.provider == "gitcode" else "github.com"
        return num, f"https://{host}/{self.repository}/issues/{num}"

    def create_comment(self, issue_number: int, *, body: str) -> str:
        self._charge()
        self.created_comments.append((issue_number, body))
        host = "gitcode.com" if self.provider == "gitcode" else "github.com"
        return f"https://{host}/{self.repository}/issues/{issue_number}#issuecomment-1"


@pytest.mark.tier1
def test_reporter_proxy_allowlist_dry_run_singleflight_and_batch_8(tmp_path: Path) -> None:
    # 20L proxy allowlist strips PATs & keeps proxy/CA vars
    ca = tmp_path / "enterprise-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\n-----END CERTIFICATE-----\n", encoding="utf-8")
    config_dir = tmp_path / "gh"
    raw_env = {
        "HTTPS_PROXY": "http://proxy.example.com:8080",
        "SSL_CERT_FILE": str(ca),
        "GH_CONFIG_DIR": str(config_dir),
        "GH_TOKEN": "ghp_" + "SHOULD_NOT_LEAK_1234567890",
        "GITHUB_TOKEN": "gho_" + "SHOULD_NOT_LEAK_1234567890",
        "GITCODE_TOKEN": "gcpat_" + "SHOULD_NOT_LEAK_1234567890",
        "GIT_ASKPASS": "/bin/evil",
        "RANDOM_SECRET": "nope",
    }
    clean_env = build_transport_env(raw_env)
    assert clean_env["HTTPS_PROXY"] == "http://proxy.example.com:8080"
    assert clean_env["SSL_CERT_FILE"] == str(ca)
    assert clean_env["GH_CONFIG_DIR"] == str(config_dir)
    for forbidden in ("GH_TOKEN", "GITHUB_TOKEN", "GITCODE_TOKEN", "GIT_ASKPASS", "RANDOM_SECRET"):
        assert forbidden not in clean_env
    assert len(PROXY_TRANSPORT_ENV_ALLOWLIST) == 19

    # Dynamic source permalinks for GitHub & GitCode (no 17-repo hardcoding)
    sha = "a" * 40
    assert (
        build_source_permalink(
            "mindie_agent.diagnostics.ring",
            42,
            provider="github",
            repository="Ascend/MindIE-Agent",
            git_commit=sha,
        )
        == f"https://github.com/Ascend/MindIE-Agent/blob/{sha}/mindie_agent/diagnostics/ring.py#L42"
    )
    assert (
        build_source_permalink(
            "mindie_agent.diagnostics",
            10,
            init=True,
            provider="gitcode",
            repository="Ascend/MindIE-Agent",
            git_commit=sha,
        )
        == f"https://gitcode.com/Ascend/MindIE-Agent/blob/{sha}/mindie_agent/diagnostics/__init__.py#L10"
    )

    diag_root = tmp_path / "diag"
    cfg_home = tmp_path / "cfg"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)

    # Record 10 distinct reportable failures (exceeds MAX_DRAIN_BATCH=8)
    for i in range(10):
        record_failure(
            "sim",
            f"solve_{i}",
            RuntimeError("bug"),
            diagnostics_root=diag_root,
            config_home=cfg_home,
            git_commit=sha,
        )

    # 1. Single-flight lock contention coalesces with exit 0
    lock_path = diag_root / "state" / "report-drain.lock"
    held = try_singleflight_lock(lock_path)
    assert held and held.lock_path == lock_path and lock_path.is_file()
    try:
        coalesced = run_report_drain(diagnostics_root=diag_root, config_home=cfg_home)
        assert coalesced.status == "coalesced"
        assert coalesced.coalesced_reason == "another_report_in_progress"
    finally:
        held.close()

    # 2. --dry-run does 0 network calls, 0 Outbox DB writes (REQ-025), clamps batch to 8
    fake = _FakeTransport()
    dry = run_report_drain(
        dry_run=True,
        batch=99,
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=fake,
        enable_gitleaks=False,
    )
    assert dry.status == "dry_run"
    assert dry.attempted_count == MAX_DRAIN_BATCH
    assert fake.search_calls == 0 and len(fake.created_issues) == 0
    assert all(item.outcome == "dry_run_ready" for item in dry.items)
    assert all("<!-- mindie-incident:" in (item.dry_run_body_preview or "") for item in dry.items)

    # REQ-025: --dry-run creates zero reporter.sqlite3 files
    assert not (diag_root / "state" / "reporter.sqlite3").exists()

    # 3. Real drain clamps batch=25 to MAX_DRAIN_BATCH=8 and publishes cleanly
    real_receipt = run_report_drain(
        dry_run=False,
        batch=25,
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=fake,
        enable_gitleaks=False,
    )
    assert real_receipt.status == "completed"
    assert real_receipt.attempted_count == MAX_DRAIN_BATCH
    assert len(fake.created_issues) == MAX_DRAIN_BATCH
    assert all(item.outcome == "published" for item in real_receipt.items)
    with Outbox.open_writable(diag_root / "state" / "reporter.sqlite3") as obx:
        entries = obx.list_entries()
        assert len(entries) == 10
        assert sum(1 for e in entries if e.state == "published") == MAX_DRAIN_BATCH
        assert sum(1 for e in entries if e.state == "pending" and e.attempts == 0) == 2
    # Anti-backfill: withdraw & re-enable consent; old revision events must NOT backfill
    write_consent(tier=ConsentTier.LOCAL_ONLY, updated_by="test", config_home=cfg_home)
    skipped = run_report_drain(diagnostics_root=diag_root, config_home=cfg_home, transport=fake)
    assert skipped.status == "skipped_consent"
    # Outbox rows NOT deleted on withdrawal!
    assert Outbox.read_summary(diag_root / "state" / "reporter.sqlite3").initialized is True


@pytest.mark.tier1
def test_reporter_reconciliation_window_exhausted_comment_and_receipt_honesty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diag_root = tmp_path / "diag"
    cfg_home = tmp_path / "cfg"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    now = 1_750_000_000.0
    record_failure("debugger", "triage_crash", RuntimeError("bug"), diagnostics_root=diag_root, config_home=cfg_home)

    # Case A: Phase 1 search misses, Phase 2 returns 5 full pages ALL newer than attempt_ts - 300s
    # -> MUST hard-stop as reconciliation_window_exhausted and NEVER POST!
    too_new_iso = datetime.fromtimestamp(now + 600.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    page_issues = [{"number": i, "body": "unrelated", "created_at": too_new_iso} for i in range(1, 31)]
    exhausted_transport = _FakeTransport(
        search_results=[([], False)],
        list_results=[(page_issues, True)] * 6,
    )
    rec_ex = run_report_drain(
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=exhausted_transport,
        enable_gitleaks=False,
        now=now,
    )
    assert rec_ex.attempted_count == 1
    assert rec_ex.items[0].outcome == "reconciliation_window_exhausted"
    assert rec_ex.items[0].next_attempt_epoch == now + 3600.0
    assert len(exhausted_transport.created_issues) == 0, "MUST NEVER POST when reconciliation window is exhausted!"

    # Case B: Phase 1 search matches an existing CLOSED issue by fault_signature -> posts Regression comment
    diag_root_b = tmp_path / "diag_b"
    record_failure("debugger", "triage_crash", RuntimeError("bug"), diagnostics_root=diag_root_b, config_home=cfg_home)
    # Grab fault signature via dry-run
    dry_b = run_report_drain(
        dry_run=True,
        diagnostics_root=diag_root_b,
        config_home=cfg_home,
        enable_gitleaks=False,
    )
    fault_sig = dry_b.items[0].fault_signature
    matched_transport = _FakeTransport(
        search_results=[
            (
                [
                    {
                        "number": 77,
                        "state": "closed",
                        "html_url": "https://github.com/Ascend/MindIE-Agent/issues/77",
                        "body": f"<!-- mindie-fault:{fault_sig} -->\nold build",
                    }
                ],
                False,
            )
        ],
        comment_results=[([], False)],
    )
    rec_b = run_report_drain(
        diagnostics_root=diag_root_b,
        config_home=cfg_home,
        transport=matched_transport,
        enable_gitleaks=False,
        now=now,
    )
    assert rec_b.items[0].outcome == "commented"
    assert rec_b.items[0].issue_number == 77
    assert len(matched_transport.created_comments) == 1
    assert "### Regression" in matched_transport.created_comments[0][1]

    # Case C: Receipt Honesty — remote create_issue succeeds, then local SQLite mark_published fails!
    diag_root_c = tmp_path / "diag_c"
    record_failure("profiler", "parse_crash", RuntimeError("bug"), diagnostics_root=diag_root_c, config_home=cfg_home)

    def _boom_mark_published(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("disk I/O error simulated")

    monkeypatch.setattr(Outbox, "mark_published", _boom_mark_published)
    ok_remote = _FakeTransport()
    rec_c = run_report_drain(
        diagnostics_root=diag_root_c,
        config_home=cfg_home,
        transport=ok_remote,
        enable_gitleaks=False,
        now=now,
    )
    assert rec_c.status == "completed"
    assert rec_c.receipt_unconfirmed is True
    assert rec_c.receipt_warning == "local_outbox_record_failed:OperationalError"
    assert rec_c.items[0].outcome == "recording_failed"
    assert rec_c.items[0].issue_number == 101
    assert rec_c.items[0].receipt_unconfirmed is True

    # ToolResult wrapper keeps is_error=False and ExitCode.OK (P4.1 Receipt Honesty!)
    tr = drain_receipt_to_tool_result(rec_c)
    assert tr.is_error is False
    assert tr.exit_code == ExitCode.OK
    assert tr.receipt_unconfirmed is True
    assert tr.receipt_warning == rec_c.receipt_warning

    # Case D: Corrupt privacy.json stops reporting (status=error) WITHOUT clearing existing Outbox
    (cfg_home / "privacy.json").write_text("{corrupt-json", encoding="utf-8")
    rec_corrupt = run_report_drain(
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=ok_remote,
        enable_gitleaks=False,
    )
    assert rec_corrupt.status == "error"
    assert Outbox.read_summary(diag_root / "state" / "reporter.sqlite3").initialized is True

    # Case E: Retryable TransportError after begin_post keeps row in 'uncertain' with attempt_timestamp & backoff
    cfg_home_e = tmp_path / "cfg_e"
    diag_root_e = tmp_path / "diag_e"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home_e)
    record_failure("sim", "net_flake", RuntimeError("bug"), diagnostics_root=diag_root_e, config_home=cfg_home_e)
    flaky = _FakeTransport(
        fail_create=TransportError("network reset", error_code="net_reset", retryable=True)
    )
    rec_e = run_report_drain(
        diagnostics_root=diag_root_e,
        config_home=cfg_home_e,
        transport=flaky,
        enable_gitleaks=False,
        now=now,
    )
    assert rec_e.items[0].outcome == "retry_scheduled"
    assert (rec_e.items[0].next_attempt_epoch or 0) >= now + 30.0
    with Outbox.open_writable(diag_root_e / "state" / "reporter.sqlite3") as obx_e:
        entry_e = obx_e.list_entries()[0]
        assert entry_e.state == "uncertain"
        assert entry_e.attempt_timestamp == now
        assert entry_e.attempts == 1


@pytest.mark.tier0
def test_reporter_redaction_blocks_secret_and_card_size_cap(tmp_path: Path) -> None:
    leaked_pat = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234"

    diag_root = tmp_path / "diag_redact"
    cfg_home = tmp_path / "cfg_redact"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    rec = active_consent_scope_key(
        write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    )
    # Inject a reportable event whose operation text contains a real GitHub PAT pattern
    logs_dir = diag_root / "logs" / "sim"
    logs_dir.mkdir(parents=True, exist_ok=True)
    leaky_evt = {
        "schema": "mindie.diag.event/2",
        "incident_id": new_hex32(),
        "component": "sim",
        "operation": f"leak {leaked_pat}",
        "status": "error",
        "timestamp_utc": "2026-11-29T00:00:00Z",
        "classification": {"category": "internal", "reason_code": "bug", "reportable": True},
        "evidence": None,
        "consent_scope_key": rec,
        "attributes": [],
    }
    (logs_dir / "reportable-0.jsonl").write_text(json.dumps(leaky_evt) + "\n", encoding="utf-8")

    fake = _FakeTransport()
    receipt = run_report_drain(diagnostics_root=diag_root, config_home=cfg_home, transport=fake)
    assert receipt.items[0].outcome == "blocked_redaction"
    assert len(fake.created_issues) == 0
    with Outbox.open_writable(diag_root / "state" / "reporter.sqlite3") as obx:
        assert obx.list_entries()[0].state == "blocked"

    # Also verify render_triage_card strips correlation/timestamp/pid completely
    clean_evt = {
        "schema": "mindie.diag.event/2",
        "incident_id": new_hex32(),
        "component": "sim",
        "operation": "solve",
        "status": "error",
        "timestamp_utc": "2026-11-29T12:34:56Z",
        "pid": 99999,
        "correlation": {"trace_id": "a" * 32, "operation_id": "b" * 32},
        "classification": {"category": "internal", "reason_code": "bug", "reportable": True},
        "evidence": {"component": "sim", "stack_frames": [], "exception_chain": ["RuntimeError"]},
    }
    bfp = compute_build_fingerprint(clean_evt)
    fsig = compute_fault_signature(clean_evt)
    _, body = render_triage_card(clean_evt, build_fingerprint=bfp, fault_signature=fsig)
    assert "2026-11-29T12:34:56Z" not in body
    assert "a" * 32 not in body
    assert "99999" not in body
    assert len(body.encode("utf-8")) <= 60 * 1024


# ---------------------------------------------------------------------------
# 7. bundle_doctor.py tests (bundle <=1 MiB, 4-step prune, 0-write doctor)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_bundle_cap_1mib_redaction_drop_and_modes(tmp_path: Path) -> None:
    event_pat = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"

    logs_root = tmp_path / "logs"
    comp_dir = logs_root / "sim"
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Write 1 clean event + 1 secret-bearing event + many padding events (>1.2 MiB total)
    op_target = new_hex32()
    clean_evt = {
        "schema": "mindie.diag.event/2",
        "incident_id": new_hex32(),
        "component": "sim",
        "operation": "clean_op",
        "status": "error",
        "timestamp_utc": "2026-11-29T00:00:00Z",
        "pid": 4321,
        "correlation": {"trace_id": new_hex32(), "operation_id": op_target},
        "classification": {"category": "internal", "reason_code": "err", "reportable": True},
        "consent_scope_key": "global:r1:diag-only",
        "attributes": [["step", 1]],
    }
    secret_evt = dict(clean_evt)
    secret_evt["incident_id"] = new_hex32()
    secret_evt["attributes"] = [["note", f"token {event_pat}"]]

    with (comp_dir / "slot-0.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(clean_evt) + "\n")
        fh.write(json.dumps(secret_evt) + "\n")
        for i in range(400):
            pad = dict(clean_evt)
            pad["incident_id"] = new_hex32()
            pad["attributes"] = [["pad", "z" * 4000], ["idx", i]]
            fh.write(json.dumps(pad) + "\n")

    out_file = tmp_path / "bundle.json"
    receipt, bundle_text = build_bundle(
        logs_root=logs_root,
        mode="issue",
        output_path=out_file,
    )
    assert receipt.output_bytes <= 1024 * 1024
    assert receipt.events_dropped_redaction == 1
    assert receipt.events_included > 0
    assert out_file.exists()
    parsed = json.loads(bundle_text)
    assert parsed["schema"] == "mindie-diag-bundle/2"
    assert parsed["mode"] == "issue"
    # Issue mode strips timestamp_utc, correlation, pid, consent_scope_key
    first = parsed["events"][0]
    assert "timestamp_utc" not in first
    assert "correlation" not in first
    assert "pid" not in first
    assert "consent_scope_key" not in first

    # Public mode preserves correlation & supports --operation-id filter
    pub_rec, pub_text = build_bundle(
        logs_root=logs_root,
        mode="public",
        operation_id=op_target,
        incident_id=str(clean_evt["incident_id"]),
    )
    assert pub_rec.events_included == 1
    pub_evt = json.loads(pub_text)["events"][0]
    assert pub_evt["correlation"]["operation_id"] == op_target
    assert export_public_event(clean_evt) == pub_evt
    assert export_issue_event(clean_evt) == first


@pytest.mark.tier1
def test_prune_four_step_orphan_fd_safety(tmp_path: Path) -> None:
    logs_root = tmp_path / "logs"
    comp_dir = logs_root / "debugger"
    comp_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    old_mtime = now - (10 * 86400)

    # 1. Recent file (<300s) -> skipped by Step 1 even under quota
    recent_file = comp_dir / "slot-3.jsonl"
    recent_file.write_text('{"a":1}\n', encoding="utf-8")

    # 2. Old unlocked rotated file -> MUST be removed
    old_removable = comp_dir / "slot-2.jsonl"
    old_removable.write_text('{"old":true}\n', encoding="utf-8")
    os.utime(old_removable, (old_mtime, old_mtime))

    # 3. Old file with live embedded PID + start_sig -> skipped by Step 3
    my_pid = os.getpid()
    my_sig = process_start_signature(my_pid)
    assert my_sig and my_sig.pid == my_pid and my_sig.start_token
    pid_live_file = comp_dir / f"debugger-p{my_pid}-s{my_sig.start_token}-1.jsonl"
    pid_live_file.write_text('{"live_pid":true}\n', encoding="utf-8")
    os.utime(pid_live_file, (old_mtime, old_mtime))

    # 4. Old file with POSIX live shared-lock FD (c62c1a6 protection) -> skipped by Step 4!
    fd_live_file = comp_dir / "slot-1.jsonl"
    fd_live_file.write_text('{"live_fd":true}\n', encoding="utf-8")
    os.utime(fd_live_file, (old_mtime, old_mtime))

    live_fd: int | None = None
    if sys.platform != "win32":
        live_fd = os.open(str(fd_live_file), os.O_RDONLY)
        fcntl.flock(live_fd, fcntl.LOCK_SH)
    try:
        receipt = prune_diagnostics(
            logs_root=logs_root,
            max_total_files=1,
            now=now,
        )
        assert not old_removable.exists()
        assert recent_file.exists()
        assert pid_live_file.exists()
        if sys.platform != "win32":
            assert fd_live_file.exists(), "POSIX flock(LOCK_SH) live FD MUST NOT be unlinked!"
        assert receipt.files_removed >= 1
        assert receipt.files_skipped_live_writer >= 2
    finally:
        if live_fd is not None:
            fcntl.flock(live_fd, fcntl.LOCK_UN)
            os.close(live_fd)


@pytest.mark.tier1
def test_doctor_strict_zero_disk_writes_local_only_and_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_home = Path(os.environ["MINDIE_CONFIG_HOME"])
    data_home = Path(os.environ["MINDIE_DATA_HOME"])
    diag_root = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"])

    # Simulate missing `gh` binary so doctor stays fast (<50ms) and local-only stays healthy
    monkeypatch.setenv("PATH", "")

    assert not cfg_home.exists()
    assert not data_home.exists()
    assert not diag_root.exists()

    report = run_doctor()
    assert report.schema == "mindie-doctor/1"
    assert report.overall_status == "healthy"
    assert report.outbox_initialized is False
    assert len(report.checks) == 5
    # Verify ZERO disk writes!
    assert not cfg_home.exists()
    assert not data_home.exists()
    assert not diag_root.exists()

    # Check issue_channel is healthy ("optional_unconfigured") in local-only mode without gh
    ic = next(c for c in report.checks if c.section == "issue_channel")
    assert ic.status == "healthy"
    assert ic.summary == "optional_unconfigured"

    # Now record a local failure (still local-only) and verify local_snapshot surfaces it <=150ms
    record_failure("sim", "local_bug", RuntimeError("err"))
    t0 = time.perf_counter()
    snap = local_snapshot()
    assert (time.perf_counter() - t0) < 0.150
    assert len(snap) == 1
    assert snap[0].component == "sim"
    assert snap[0].reporting_eligibility == "consent_local_only"

    # Test --probe-remote with machines.json stripping legacy password + custom probe_fn
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "machines.json").write_text(
        json.dumps({"npu0": {"host": "192.0.2.10", "user": "root", "password": "legacy-secret"}}),
        encoding="utf-8",
    )
    seen_cfg: dict[str, object] = {}

    def _fake_probe(alias: str, cfg: Mapping[str, object], deadline: object) -> tuple[bool, str]:
        seen_cfg.update(cfg)
        return True, "Linux aarch64 | 8x Ascend 910B"

    remote_rep = run_doctor(probe_remote=True, remote_alias="npu0", remote_probe_fn=_fake_probe)
    assert "password" not in seen_cfg
    rem_check = next(c for c in remote_rep.checks if c.section == "remote_npu")
    assert rem_check.status == "healthy"
    assert any(k == "escape_command" for k, _ in rem_check.details)


# ---------------------------------------------------------------------------
# 8. cli.py dispatch tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_cli_diag_and_doctor_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "")

    # diag status --json (0 disk writes)
    out = io.StringIO()
    rc = run_diag_cli(["status", "--json"], stdout=out)
    assert rc == 0
    doc_payload = json.loads(out.getvalue())
    assert doc_payload["schema"] == "mindie-doctor/1"
    assert doc_payload["overall_status"] == "healthy"
    assert not Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]).exists()

    # Record a failure then run diag bundle, diag report --dry-run, diag prune
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="cli-test")
    record_failure("sim", "cli_err", RuntimeError("cli-boom"))

    bundle_out = tmp_path / "cli_bundle.json"
    out_b = io.StringIO()
    assert (
        run_diag_cli(["bundle", "--mode", "issue", "-o", str(bundle_out), "--json"], stdout=out_b)
        == 0
    )
    b_payload = json.loads(out_b.getvalue())
    assert b_payload["schema"] == "mindie-diag-bundle/2"
    assert b_payload["events_included"] == 1

    out_r = io.StringIO()
    assert (
        run_diag_cli(["report", "--dry-run", "--provider", "gitcode", "--json"], stdout=out_r) == 0
    )
    r_payload = json.loads(out_r.getvalue())
    assert r_payload["schema"] == "mindie-diag-report/2"
    assert r_payload["status"] == "dry_run"
    assert r_payload["provider"] == "gitcode"

    out_p = io.StringIO()
    assert run_diag_cli(["prune", "--budget-sec", "5", "--json"], stdout=out_p) == 0
    assert "files_scanned" in json.loads(out_p.getvalue())

    # Top-level main() router supports `diag`
    out_m = io.StringIO()
    assert diag_cli_main(["diag", "status", "--json"], stdout=out_m) == 0
    assert json.loads(out_m.getvalue())["schema"] == "mindie-doctor/1"


# ---------------------------------------------------------------------------
# 9. Additional invariants: 0-SQLite cold import, 8 MiB budget hard-stop, CLI transport
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_cold_import_zero_sqlite_and_ring_zero_outbox_ast() -> None:
    import ast

    # Verify ring.py has zero static imports of sqlite3 or diagnostics.outbox
    repo_root = Path(__file__).resolve().parents[2]
    ring_path = repo_root / "mindie_agent" / "diagnostics" / "ring.py"
    tree = ast.parse(ring_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "sqlite3" not in imported
    assert not any("outbox" in name for name in imported)

    # Fresh interpreter import must NOT load sqlite3 or torch/torch_npu
    code = (
        "import json, sys, mindie_agent.diagnostics; "
        "print(json.dumps({"
        "'sqlite3': 'sqlite3' in sys.modules, "
        "'torch': 'torch' in sys.modules, "
        "'torch_npu': 'torch_npu' in sys.modules"
        "}))"
    )
    out = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-E", "-B", "-c", code),
            cwd=repo_root,
            deadline=Deadline.from_timeout(10.0),
        )
    )
    assert out.exit_code == 0
    flags = json.loads(out.stdout.decode("utf-8").strip())
    assert flags == {"sqlite3": False, "torch": False, "torch_npu": False}


@pytest.mark.tier1
def test_reporter_8mib_budget_exhausted_hard_stop_and_gh_transport_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.diagnostics import GhIssueTransport

    diag_root = tmp_path / "diag_budget"
    cfg_home = tmp_path / "cfg_budget"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    record_failure("sim", "budget_op", RuntimeError("bug"), diagnostics_root=diag_root, config_home=cfg_home)

    now = 1_760_000_000.0
    # Transport whose response budget runs out during Phase 2 list -> MUST hard-stop and NEVER POST!
    tight = _FakeTransport(
        max_response_bytes=200,
        bytes_per_call=150,
        search_results=[([], False)],
        list_results=[([], False)],
    )
    rec = run_report_drain(
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=tight,
        enable_gitleaks=False,
        now=now,
    )
    assert rec.items[0].outcome == "reconciliation_window_exhausted"
    assert len(tight.created_issues) == 0

    # Verify GhIssueTransport sends JSON via stdin (never argv), blanks GH_TOKEN, discards stderr
    if sys.platform != "win32":
        fake_gh = tmp_path / "fake_gh.py"
        probe_out = tmp_path / "gh_probe.json"
        fake_gh.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "raw_in = sys.stdin.read()\n"
            f"with open({str(probe_out)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'stdin': raw_in, 'gh_token': os.environ.get('GH_TOKEN', '')}, f)\n"
            "sys.stderr.write('SENSITIVE_STDERR_SHOULD_BE_DISCARDED\\n')\n"
            "sys.stdout.write(json.dumps({'number': 99, 'html_url': 'https://github.com/Ascend/MindIE-Agent/issues/99'}))\n",
            encoding="utf-8",
        )
        fake_gh.chmod(0o755)
        monkeypatch.setenv("GH_TOKEN", "ghp_" + "SHOULD_BE_BLANKED_1234567890123456")

        gh = GhIssueTransport(cli_path=fake_gh)
        gh.begin_cycle(timeout_s=10.0)
        num, url = gh.create_issue(title="triage title", body="secret-free body text")
        assert num == 99
        assert url.endswith("/issues/99")
        assert gh.response_bytes_used > len("SENSITIVE_STDERR_SHOULD_BE_DISCARDED\n")
        captured = json.loads(probe_out.read_text(encoding="utf-8"))
        assert captured["gh_token"] == ""
        assert "secret-free body text" not in " ".join(captured["argv"])
        assert json.loads(captured["stdin"])["body"] == "secret-free body text"

