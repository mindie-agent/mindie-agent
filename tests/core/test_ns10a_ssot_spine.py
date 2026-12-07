# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for the additive IO, CLI, runtime and SSH boundaries."""

import argparse
import io
import json
import os
import shlex
import threading
import time
from pathlib import Path

import pytest
from mindie_agent.contracts.codec import CodecError
from mindie_agent.core import ascend_env, cli_kit, dfx_trace, outcome, platform, redact, result
from mindie_agent.core import io as core_io
from mindie_agent.core.json_stream import iter_binary_jsonl_records
from mindie_agent.core.locks import (
    acquire_generation_lease,
    try_acquire_existing_file_lock,
    try_acquire_generation_retirement_lease,
)
from mindie_agent.core.process import BoundedPipeCapture, finalize_pipe_capture
from mindie_agent.remote import ssh_pool, target

pytestmark = pytest.mark.tier0


def test_ordered_device_policies_and_host_environment(tmp_path: Path) -> None:
    assert ascend_env.parse_visible_devices(
        "7,2-4,,2", allow_ranges=True, duplicates="deduplicate", empty_entries="skip"
    ) == (7, 2, 3, 4)
    for malformed in ("3,3", "1,", "1-2", "²", [True]):
        with pytest.raises(ValueError):
            ascend_env.parse_visible_devices(malformed)
    with pytest.raises(ValueError):
        ascend_env.parse_visible_devices("1-1000000", allow_ranges=True)
    assert ascend_env.match_davinci_device("/dev/davinci17") == 17
    assert ascend_env.match_davinci_device("/mnt/dev/davinci17") is None
    env = ascend_env.decode_proc_environ(
        b"HCCL_MODE=a=b\0HCCL_TOKEN=" + b"secret\0partial=value", truncated=True
    )
    assert ascend_env.filter_allowed_env(env) == {"HCCL_MODE": "a=b"}
    root = tmp_path / "cann-9.0"
    (root / "aarch64-linux").mkdir(parents=True)
    assert root in ascend_env.candidate_cann_roots(environ={}, ascend_base=tmp_path)
    assert ascend_env.discover_cann_root(environ={}, ascend_base=tmp_path) == root
    assert ascend_env.discover_cann_arch_dir(root, host_machine="x86_64") == root / "aarch64-linux"


def test_atomic_verification_cleans_failed_stage_and_fd_read_is_bounded(tmp_path: Path) -> None:
    target_path = tmp_path / "artifact"
    digest, size = core_io.staged_atomic_publish(
        target_path, io.BytesIO(b"verified"), expected_size=8
    )
    assert (digest, size) == core_io.sha256_file_with_size(target_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        core_io.staged_atomic_publish(
            target_path, lambda stream: stream.write(b"different"), expected_sha256=digest
        )
    assert list(tmp_path.iterdir()) == [target_path]
    with target_path.open("rb", buffering=0) as source:
        assert core_io.read_bounded_fd(source.fileno(), 2) == b"ve"
        assert source.read() == b"rified"
    with pytest.raises(ValueError, match="exceeds"):
        core_io.copy_and_hash_stream(io.BytesIO(b"abc"), max_bytes=2)


def test_binary_jsonl_framing_and_bounded_pipe() -> None:
    reports = []
    rows = list(
        iter_binary_jsonl_records(
            io.BytesIO(b'{"a":0}\n\n{"b":'),
            start_offset=20,
            on_invalid=lambda offset, code: reports.append((offset, code)),
        )
    )
    assert [(row.offset, row.raw) for row in rows] == [(20, b'{"a":0}\n')]
    assert reports == [(28, "blank"), (29, "torn")]
    with pytest.raises(CodecError, match="wire_size"):
        list(iter_binary_jsonl_records(io.BytesIO(b"{}\n"), max_row_bytes=2))
    capture = BoundedPipeCapture()
    observed = []
    capture.drain_stream(io.BytesIO(b"one-two"), 3, consume_chunk=observed.append)
    assert observed == [b"one-two"]
    assert finalize_pipe_capture(capture, threading.Thread()) == (b"one", True)


def test_file_locks_hold_and_reject_links(tmp_path: Path) -> None:
    lock_path = tmp_path / "existing"
    with pytest.raises(FileNotFoundError):
        try_acquire_existing_file_lock(lock_path)
    lock_path.write_text("original", encoding="utf-8")
    lease = try_acquire_existing_file_lock(lock_path)
    assert lease and lease.lock_path == lock_path
    with lease:
        assert try_acquire_existing_file_lock(lock_path) is None
    assert lock_path.read_text(encoding="utf-8") == "original"
    with acquire_generation_lease(tmp_path):
        assert try_acquire_generation_retirement_lease(tmp_path) is None
    retirement = try_acquire_generation_retirement_lease(tmp_path)
    assert retirement and retirement.inuse_path == tmp_path / ".inuse"
    with retirement, pytest.raises(outcome.LockContentionError):
        acquire_generation_lease(tmp_path)
    if os.name != "nt":
        link = tmp_path / "symlink"
        link.symlink_to(lock_path)
        with pytest.raises(OSError):
            try_acquire_existing_file_lock(link)


def test_owned_spills_leave_runtime_logs_and_aliases_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))
    temp_spills = tmp_path / "mindie-agent-spills"
    temp_spills.mkdir()
    bounded = cli_kit.bound_agent_text_output("资料" * 200, max_bytes=256, data_home=tmp_path)
    assert bounded.spill and Path(bounded.spill.path).parent == tmp_path / "spills"
    assert cli_kit.read_owned_spill(bounded.spill, data_home=tmp_path) == ("资料" * 200).encode()
    spill = Path(bounded.spill.path)
    temp_copy = temp_spills / spill.name
    temp_copy.write_bytes(spill.read_bytes())
    user_log = tmp_path / spill.name
    user_log.write_bytes(b"runtime log")
    past = time.time() - 100
    for path in (spill, temp_copy, user_log):
        os.utime(path, (past, past))
    for path in (temp_copy, user_log):
        with pytest.raises(PermissionError):
            cli_kit.read_owned_spill(path, data_home=tmp_path)
    assert cli_kit.sweep_spill_dir(data_home=tmp_path, ttl_s=10) == 1
    assert not spill.exists()
    assert temp_copy.read_bytes() == ("资料" * 200).encode()
    assert user_log.read_bytes() == b"runtime log"


def test_cli_modes_errors_and_deep_redaction(tmp_path: Path) -> None:
    assert cli_kit.scan_cli_modes(("--schema", "--", "--json")) == (False, True)
    parser = argparse.ArgumentParser()
    assert cli_kit.parse_with_exit_guard(parser, ("--bad",)) == 2
    assert cli_kit.truncate_utf8("文文文", 7) == "文..."
    assert outcome.normalize_exit_code(3, allowed={0, 1, 2}) == 1
    failure = outcome.MindieCoreError(
        "failed", error_code="DENIED", exit_code=outcome.ExitCode.PRECONDITION_DENIED
    )
    failure.__cause__ = ValueError("cause")
    failure.__context__ = TypeError("context")
    failure.__cause__.__context__ = failure
    assert tuple(outcome.iter_causal_chain(failure)) == (
        failure,
        failure.__cause__,
        failure.__context__,
    )
    info = result.build_error_result(failure, op_id="op")
    assert info.exit_code == 10
    restored = result.rehydrate_worker_error(result.serialize_worker_error(failure))
    assert isinstance(restored, outcome.MindieCoreError) and restored.exit_code == 10
    assert result.unwrap_mindie_result({"schema": "mindie.result/1", "payload": {"n": 1}}) == {
        "n": 1
    }
    assert (
        result.http_error_reason({"http_status": 403, "error": {"code": "http_rejected"}})
        == "http_status_403"
    )
    assert platform.resolve_diagnostics_root(tmp_path) == tmp_path / "diagnostics"
    assert platform.resolve_exp_ledger_path(tmp_path) == tmp_path / "exp-ledger.sqlite3"
    assert (
        platform.resolve_reporter_db_path(data_home=tmp_path)
        == tmp_path / "diagnostics/state/reporter.sqlite3"
    )
    assert platform.resolve_machines_path(tmp_path) == tmp_path / "machines.json"
    assert platform.is_pe_binary_header(b"MZ\0")

    password = "syntheticSecretABC"
    secret = "=".join(("password", password))
    leaf = {secret: secret}
    nested = leaf
    for _ in range(1100):
        nested = {"child": nested}
    assert redact.has_redaction_findings(nested)
    redacted = redact.redact_json_value(nested)
    for _ in range(1100):
        redacted = redacted["child"]
    assert password not in str(redacted)
    assert password not in redact.redact_env_assignment("PASSWORD", password)
    stream = io.StringIO()
    dfx_trace.write_child_error(ValueError(secret), component="test", op_id="op", stream=stream)
    assert json.loads(stream.getvalue())["schema"] == "mindie-child-error/1"
    assert "syntheticSecretABC" not in stream.getvalue()
    assert dfx_trace.parse_dfx_trace_sentinel(
        dfx_trace.build_dfx_trace_sentinel({"schema": "test"})
    ) == {"schema": "test"}


def test_ssh_password_and_endpoint_modes(tmp_path: Path) -> None:
    spec = target.parse_explicit_endpoint("engine@[2001:db8::1]:2202/worker:/srv/work")
    assert (spec.user, spec.host, spec.port, spec.container_name, spec.cwd) == (
        "engine",
        "2001:db8::1",
        2202,
        "worker",
        "/srv/work",
    )
    record = target.target_from_machine_entry(
        "host", {"ssh_host": "example.test", "identity_file": "/keys/key"}, default_user="engine"
    )
    normal = ssh_pool.build_ssh_argv(record, "true", ssh_bin="ssh")
    assert "BatchMode=yes" in normal and "-i" in normal
    password = ssh_pool.build_ssh_argv(
        record, "true", ssh_bin="ssh", auth_mode="password", use_mux=True
    )
    assert (
        "BatchMode=no" in password
        and "PubkeyAuthentication=no" in password
        and "-i" not in password
    )
    assert "-i" not in ssh_pool.build_ssh_argv(record, "true", ssh_bin="ssh", omit_identity=True)
    command = "printf '%s' 'two words'"
    assert shlex.split(ssh_pool.render_shell_ssh_cmd(spec, command))[-1] == command
    ssh_path = tmp_path / "ssh"
    ssh_path.touch(mode=0o700)
    assert ssh_pool.discover_ssh_binary(
        env_path="",
        extra_dirs=(tmp_path,),
        platform_override=platform.PlatformKind.LINUX,
    ) == str(ssh_path)
    expired = ssh_pool.run_machine_ssh_command(
        {}, "true", deadline=outcome.Deadline.from_timeout(0)
    )
    assert expired.timed_out and expired.pid is None


def test_iter_causal_chain_visits_exception_group_members_and_causes_once() -> None:
    cause = ValueError("root")
    outer = RuntimeError("outer")
    outer.__cause__ = cause
    leaf = KeyboardInterrupt("leaf")
    leaf.__context__ = cause
    grouped = BaseExceptionGroup("group", [outer, leaf])

    assert tuple(outcome.iter_causal_chain(grouped)) == (grouped, outer, leaf, cause)
    assert tuple(outcome.iter_causal_chain(outer)) == (outer, cause)
