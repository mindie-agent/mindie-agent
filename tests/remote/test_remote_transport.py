# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive Tier 0/1 tests for mindie_agent.remote transport, auth, pool, stream, subreaper, and policy."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import shutil
import socket
import sqlite3
import stat
import struct
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import (
    Deadline,
    OutcomeState,
    PlatformKind,
    ProcessOutcome,
    ProcessSpec,
    SpawnSpec,
    StateCorruptError,
    SubmissionState,
    run_owned,
    spawn_owned,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.remote.api import (
    ARTIFACT_CHUNK_BYTES,
    ARTIFACT_FAST_MAX_BYTES,
    ARTIFACT_FAST_MAX_FILES,
    RPC_MAX_FRAME_PAYLOAD,
    RPC_WIRE_MAGIC,
    RPC_WIRE_VERSION,
    AuthError,
    AuthProfile,
    CommandPolicyError,
    ContainerMode,
    ContainerPinnedError,
    DangerCategory,
    JobLifecycleState,
    PathPolicyError,
    ReadLedgerEntry,
    RemoteError,
    RemoteJobState,
    RpcFrame,
    RpcFrameFlags,
    RpcProtocolError,
    RpcStreamType,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.artifact_stream import (
    REMOTE_ARTIFACT_WORKER_SOURCE,
    ArtifactStream,
    build_artifact_stream_ssh_argv,
    compute_local_manifest,
    diff_manifests,
    should_use_fast_rpc_path,
)
from mindie_agent.remote.auth import (
    askpass_prompt_allowed,
    auth_status,
    build_install_public_key_script,
    compute_auth_id,
    compute_identity_sha256,
    create_askpass_context,
    ensure_key,
    forget_access,
    load_auth_profile,
    load_auth_profile_for_target,
    load_stored_secret,
    safe_auth_error_details,
    save_auth_profile,
    setup_access,
    store_secret,
)
from mindie_agent.remote.command_policy import (
    CONFIRM_ENV_VAR,
    check_command,
    evaluate_command,
    split_shell_commands,
)
from mindie_agent.remote.ssh_pool import (
    MDRP_HEADER_SIZE,
    MDRP_HEADER_STRUCT,
    TRIPLET_NO_MUX_OPTS,
    ContainerIdCache,
    MacOSProcessGuardian,
    RpcConnection,
    RpcConnectionPool,
    build_remote_worker_bootstrap,
    build_ssh_argv,
    classify_connect_failure,
    clear_ssh_discovery_cache,
    decode_frame_from_stream,
    decode_frame_payload,
    diagnose_connection,
    encode_binary_split_frame,
    encode_frame,
    encode_json_frame,
    read_only,
    repair_allowed,
    wrap_docker_exec_cmd,
)
from mindie_agent.remote.subreaper_daemon import (
    CappedLog,
    check_listening_ports_from_proc,
    fold_repeated_lines,
    parse_proc_net_tcp_listening_ports,
    parse_proc_stat_fields,
    scan_matching_descendants,
    uds_call,
)
from mindie_agent.remote.target import (
    build_runtime_env_prefix,
    clear_caches,
    clear_target_resolvers,
    endpoint_key_for_target,
    get_read_entry,
    lazy_prune_state,
    list_job_states,
    load_jobs_index,
    load_machines_doc,
    load_read_ledger,
    record_read_entry,
    register_target_resolver,
    resolve_ssh_config,
    resolve_target,
    update_machine_entry,
    upsert_job_state,
    validate_remote_path,
)

# ---------------------------------------------------------------------------
# 1. MDRP v2 20B Frame Protocol & Real Full-Duplex RpcConnection Tests
# ---------------------------------------------------------------------------
_TEST_RPC_WORKER_SCRIPT = r"""
import json, struct, sys

HDR = struct.Struct("!4sBBHQI")
META_LEN = struct.Struct("!I")

def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        c = stream.read(n - len(buf))
        if not c:
            raise EOFError()
        buf.extend(c)
    return bytes(buf)

def write_frame(stream, stype, flags, req_id, payload):
    stream.write(HDR.pack(b"MDRP", 2, stype, flags, req_id, len(payload)) + payload)
    stream.flush()

inp = sys.stdin.buffer
out = sys.stdout.buffer
ready = json.dumps({"event": "ready", "protocol": 2, "pid": 42, "caps": ["binary_frame"]}).encode("utf-8")
write_frame(out, 0x05, 0, 0, ready)

code_cache = {}
while True:
    try:
        hdr = read_exact(inp, 20)
    except EOFError:
        break
    magic, ver, stype, flags, req_id, plen = HDR.unpack(hdr)
    payload = read_exact(inp, plen)
    if stype == 0x04:
        continue
    req = json.loads(payload.decode("utf-8"))
    op = req.get("op")
    params = req.get("params") or {}
    if op == "echo":
        resp = json.dumps({"ok": True, "result": {"echo": params}}).encode("utf-8")
        write_frame(out, 0x02, 0, req_id, resp)
    elif op == "read_bin":
        raw = bytes(range(256)) * 16
        meta = json.dumps({"ok": True, "result": {"size": len(raw)}}).encode("utf-8")
        write_frame(out, 0x03, 0x0002, req_id, META_LEN.pack(len(meta)) + meta + raw)
    elif op == "python":
        ck = params["code_key"]
        if "source" in params:
            code_cache[ck] = params["source"]
        elif params.get("args", {}).get("force_evict"):
            code_cache.pop(ck, None)
        if ck not in code_cache:
            resp = json.dumps({"ok": False, "error_code": "ERR_UNKNOWN_CODE_KEY", "submission_state": "not_sent"}).encode("utf-8")
            write_frame(out, 0x02, 0, req_id, resp)
        else:
            resp = json.dumps({"ok": True, "result": {"had_source": "source" in params, "len": len(code_cache[ck])}}).encode("utf-8")
            write_frame(out, 0x02, 0, req_id, resp)
    elif op == "crash_now":
        sys.exit(2)
"""


@pytest.mark.tier0
def test_mdrp_v2_20b_frame_encode_decode_including_rpc_bin() -> None:
    assert MDRP_HEADER_SIZE == 20

    # Standard JSON frame
    wire = encode_json_frame(
        RpcStreamType.RPC_REQ,
        req_id=0x0102030405060708,
        body={"op": "read", "params": {"path": "/etc/hosts"}},
        flags=RpcFrameFlags.LANE_CONTROL,
    )
    magic, ver, stype, flags, req_id, plen = MDRP_HEADER_STRUCT.unpack(wire[:20])
    assert magic == RPC_WIRE_MAGIC == b"MDRP"
    assert ver == RPC_WIRE_VERSION == 2
    assert stype == int(RpcStreamType.RPC_REQ)
    assert flags == int(RpcFrameFlags.LANE_CONTROL)
    assert req_id == 0x0102030405060708
    assert plen == len(wire) - 20

    decoded_frame = decode_frame_from_stream(io.BytesIO(wire))
    meta, raw = decode_frame_payload(decoded_frame)
    assert meta == {"op": "read", "params": {"path": "/etc/hosts"}}
    assert raw == b""

    # Compressed JSON frame
    comp_wire = encode_json_frame(
        RpcStreamType.RPC_RESP,
        req_id=9,
        body={"ok": True, "result": {"text": "hello" * 200}},
        compress=True,
    )
    comp_frame = decode_frame_from_stream(io.BytesIO(comp_wire))
    assert comp_frame.flags & int(RpcFrameFlags.COMPRESSED_ZLIB)
    cmeta, craw = decode_frame_payload(comp_frame)
    assert cmeta["result"]["text"] == "hello" * 200
    assert craw == b""

    # RPC_BIN raw binary split frame (zero Base64)
    raw_bytes = bytes(range(256)) + b"\x00\xff\x89PNG\r\n\x1a\n"
    bin_wire = encode_binary_split_frame(
        req_id=77,
        meta={"ok": True, "result": {"mime": "image/png", "size": len(raw_bytes)}},
        raw_bytes=raw_bytes,
    )
    bin_frame = decode_frame_from_stream(io.BytesIO(bin_wire))
    assert bin_frame.stream_type is RpcStreamType.RPC_BIN
    assert bin_frame.flags & int(RpcFrameFlags.BINARY_SPLIT)
    assert bin_frame.req_id == 77
    bmeta, bdata = decode_frame_payload(bin_frame)
    assert bmeta["result"]["mime"] == "image/png"
    assert bdata == raw_bytes


@pytest.mark.tier0
def test_mdrp_v2_bad_magic_version_and_size_guards() -> None:
    # Shell MOTD / .bashrc noise before magic triggers immediate bad_magic without OOM
    noise = b"Welcome to Ubuntu 22.04 LTS!\n" + (b"\xff" * 64)
    with pytest.raises(RpcProtocolError) as exc_info:
        decode_frame_from_stream(io.BytesIO(noise))
    assert exc_info.value.code == "bad_magic"
    assert "Welcome" in exc_info.value.details["sample"]

    # Wrong protocol version
    bad_ver = MDRP_HEADER_STRUCT.pack(b"MDRP", 1, int(RpcStreamType.RPC_RESP), 0, 1, 2) + b"{}"
    with pytest.raises(RpcProtocolError) as exc_ver:
        decode_frame_from_stream(io.BytesIO(bad_ver))
    assert exc_ver.value.code == "unsupported_version"

    # Frame exceeding RPC_MAX_FRAME_PAYLOAD (36 MiB)
    huge_hdr = MDRP_HEADER_STRUCT.pack(
        b"MDRP", 2, int(RpcStreamType.RPC_RESP), 0, 1, RPC_MAX_FRAME_PAYLOAD + 1
    )
    with pytest.raises(RpcProtocolError) as exc_huge:
        decode_frame_from_stream(io.BytesIO(huge_hdr))
    assert exc_huge.value.code == "frame_too_large"

    # Encoder also enforces payload ceiling
    with pytest.raises(RpcProtocolError):
        encode_frame(
            RpcFrame(
                stream_type=RpcStreamType.RPC_REQ,
                req_id=1,
                payload=b"x" * (RPC_MAX_FRAME_PAYLOAD + 1),
            )
        )


@pytest.mark.tier0
def test_remote_worker_bootstrap_inline_and_stdin_fallback() -> None:
    small_cmd, small_blob = build_remote_worker_bootstrap("print('ok')")
    assert small_blob is None
    assert "-I -u -c" in small_cmd
    assert len(small_cmd) <= 4096

    # Large pseudo-random/incompressible source forces stdin fallback (<4096B cmdline for Win 8191B safety)
    big_source = "\n".join(f"x_{i} = '{hashlib.sha256(str(i).encode()).hexdigest()}'" for i in range(400))
    big_cmd, big_blob = build_remote_worker_bootstrap(big_source)
    assert big_blob is not None
    assert len(big_cmd) < 512
    (blob_len,) = struct.unpack("!I", big_blob[:4])
    assert blob_len == len(big_blob) - 4


@pytest.mark.tier1
def test_rpc_connection_live_duplex_rpc_bin_code_cache_and_uncertain_crash() -> None:
    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-I", "-u", "-c", _TEST_RPC_WORKER_SCRIPT),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    assert proc.stdin is not None and proc.stdout is not None
    conn = RpcConnection(
        pool_key=("127.0.0.1", 22, "tester", "hash", None),
        stdin=proc.stdin,
        stdout=proc.stdout,
        stderr=proc.stderr,
        process=proc,
    )
    try:
        ready = conn.wait_ready(Deadline.from_timeout(5.0))
        assert ready["protocol"] == 2
        assert ready["pid"] == 42

        # Regular JSON RPC
        r1 = conn.call("echo", {"hello": "world"}, deadline=Deadline.from_timeout(5.0))
        assert r1.ok is True
        assert r1.result["echo"] == {"hello": "world"}
        assert r1.submission_state is SubmissionState.COMMITTED

        # 1-RTT raw binary RPC_BIN response
        r2 = conn.call("read_bin", {}, deadline=Deadline.from_timeout(5.0))
        assert r2.ok is True
        assert len(r2.binary_data) == 256 * 16
        assert r2.binary_data[:256] == bytes(range(256))

        # Per-connection LRU-32 code_key dedup + auto-resend on ERR_UNKNOWN_CODE_KEY
        src = "print('ascend')"
        p1 = conn.call_python(src, deadline=Deadline.from_timeout(5.0))
        assert p1.ok and p1.result["had_source"] is True
        p2 = conn.call_python(src, deadline=Deadline.from_timeout(5.0))
        assert p2.ok and p2.result["had_source"] is False
        # Simulate remote eviction -> automatic single resend
        p3 = conn.call_python(src, args={"force_evict": True}, deadline=Deadline.from_timeout(5.0))
        assert p3.ok and p3.result["had_source"] is True

        # Remote crash mid-request -> UncertainSubmissionError (0 automatic retries)
        with pytest.raises(UncertainSubmissionError) as exc_crash:
            conn.call("crash_now", {}, deadline=Deadline.from_timeout(5.0))
        assert exc_crash.value.submission_state is SubmissionState.UNCERTAIN
        assert exc_crash.value.outcome is OutcomeState.UNKNOWN
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. 16-State not_sent Lazy-Repair Truth Table & Pure Pool Key Tests
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_16_state_not_sent_lazy_repair_truth_table() -> None:
    repair_true_cells: list[tuple[bool, bool, bool, bool]] = []
    for rc_255, zero_out, not_ready, pubkey_denied in itertools.product((False, True), repeat=4):
        dec = classify_connect_failure(
            exit_code=255 if rc_255 else 1,
            stdout_bytes=0 if zero_out else 12,
            ready_received=not not_ready,
            stderr_text=(
                "root@192.0.2.1: Permission denied (publickey,password)."
                if pubkey_denied
                else "ssh: connect to host 192.0.2.1 port 22: Connection timed out"
            ),
            repair_allowed_flag=True,
            has_fallback_cred=True,
            repair_attempt=0,
        )
        if dec.should_repair:
            repair_true_cells.append((rc_255, zero_out, not_ready, pubkey_denied))
            assert dec.submission_state is SubmissionState.NOT_SENT
            assert dec.is_auth_failure is True
        else:
            # Every post-ready or non-zero-stdout failure MUST be uncertain
            if (not not_ready) or (not zero_out):
                assert dec.submission_state is SubmissionState.UNCERTAIN

    # Strictly 1 of 16 states permits repair; all other 15 states have 0 repairs!
    assert repair_true_cells == [(True, True, True, True)]

    # Verify read_only(), missing fallback cred, and repair_attempt==1 suppress even the single valid cell
    for kwargs in (
        {"repair_allowed_flag": False, "has_fallback_cred": True, "repair_attempt": 0},
        {"repair_allowed_flag": True, "has_fallback_cred": False, "repair_attempt": 0},
        {"repair_allowed_flag": True, "has_fallback_cred": True, "repair_attempt": 1},
    ):
        dec = classify_connect_failure(
            exit_code=255,
            stdout_bytes=0,
            ready_received=False,
            stderr_text="Permission denied (publickey).",
            **kwargs,
        )
        assert dec.submission_state is SubmissionState.NOT_SENT
        assert dec.should_repair is False


@pytest.mark.tier1
def test_pool_key_excludes_repair_allowed_and_lazy_repair_integration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = TargetSpec(host="198.51.100.10", port=22, user="root")
    assert repair_allowed() is True
    key_rw = target.pool_key("idhash123")
    with read_only():
        assert repair_allowed() is False
        key_ro = target.pool_key("idhash123")
    assert key_rw == key_ro
    assert target.route_key in key_rw

    # Save profile with env fallback credential
    monkeypatch.setenv("MINDIE_TEST_REPAIR_PW", tmp_path.name)
    auth_id = compute_auth_id(target.host, target.port, target.user)
    save_auth_profile(
        AuthProfile(
            auth_id=auth_id,
            host=target.host,
            port=target.port,
            user=target.user,
            identity_file=str(tmp_path / "repair_identity"),
            identity_sha256="a" * 64,
            fallback_mode="env",
            password_env_var="MINDIE_TEST_REPAIR_PW",
            has_stored_secret=False,
        )
    )

    connect_calls = 0
    repair_calls = 0

    def _spawn_echo_conn(
        tgt: TargetSpec,
        _prof: AuthProfile | None,
        id_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls == 1:
            # First connect fails with exact 3-tuple not_sent + Permission denied (publickey
            proc = spawn_owned(
                SpawnSpec(
                    argv=(
                        sys.executable,
                        "-I",
                        "-u",
                        "-c",
                        "import sys; sys.stderr.write('Permission denied (publickey).\\n'); sys.exit(255)",
                    ),
                    stdin_pipe=True,
                    stdout_pipe=True,
                    stderr_pipe=True,
                )
            )
        else:
            proc = spawn_owned(
                SpawnSpec(
                    argv=(sys.executable, "-I", "-u", "-c", _TEST_RPC_WORKER_SCRIPT),
                    stdin_pipe=True,
                    stdout_pipe=True,
                    stderr_pipe=True,
                )
            )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=tgt.pool_key(id_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    def _repair(_t: TargetSpec, _p: AuthProfile, _d: Deadline) -> bool:
        nonlocal repair_calls
        repair_calls += 1
        return True

    pool = RpcConnectionPool(connector=_spawn_echo_conn, repair_fn=_repair)
    try:
        conn1 = pool.acquire(target, deadline=Deadline.from_timeout(5.0))
        assert repair_calls == 1
        assert connect_calls == 2

        # Re-acquiring inside read_only() MUST reuse the exact same pooled connection!
        with read_only():
            conn2 = pool.acquire(target, deadline=Deadline.from_timeout(5.0))
        assert conn2 is conn1
        assert connect_calls == 2
        assert pool.pool_size() == 1
    finally:
        pool.close_all()

    # Inside read_only(), even valid 3-tuple pubkey denial MUST NOT trigger repair and MUST raise AuthError(not_sent)
    ro_repairs = 0

    def _always_denied(
        tgt: TargetSpec,
        _prof: AuthProfile | None,
        id_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        proc = spawn_owned(
            SpawnSpec(
                argv=(
                    sys.executable,
                    "-I",
                    "-u",
                    "-c",
                    "import sys; sys.stderr.write('Permission denied (publickey).\\n'); sys.exit(255)",
                ),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=tgt.pool_key(id_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    def _ro_repair(_t: TargetSpec, _p: AuthProfile, _d: Deadline) -> bool:
        nonlocal ro_repairs
        ro_repairs += 1
        return True

    ro_pool = RpcConnectionPool(connector=_always_denied, repair_fn=_ro_repair)
    try:
        with read_only(), pytest.raises(AuthError) as exc_ro:
            ro_pool.acquire(target, deadline=Deadline.from_timeout(5.0))
        assert exc_ro.value.submission_state is SubmissionState.NOT_SENT
        assert ro_repairs == 0
    finally:
        ro_pool.close_all()


# ---------------------------------------------------------------------------
# 3. 4-Class command_policy Tests (Blocks, Whitelist, confirm=True, <0.2ms Perf)
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_command_policy_4_classes_positive_blocks_and_whitelists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(CONFIRM_ENV_VAR, raising=False)

    blocked_cases: list[tuple[str, DangerCategory]] = [
        # Class 1: npu_reset
        ("npu-smi set -i 0 -t reset", DangerCategory.NPU_RESET),
        ("sudo -u root npu-smi set -t=reset -i 3", DangerCategory.NPU_RESET),
        ("bash -lc 'npu-smi set -i 1 -t reset'", DangerCategory.NPU_RESET),
        ("ssh node2 npu-smi set -i 0 -t reset", DangerCategory.NPU_RESET),
        # Class 2: shutdown
        ("poweroff", DangerCategory.SHUTDOWN),
        ("halt", DangerCategory.SHUTDOWN),
        ("shutdown -h now", DangerCategory.SHUTDOWN),
        ("/sbin/init 0", DangerCategory.SHUTDOWN),
        ("systemctl poweroff", DangerCategory.SHUTDOWN),
        ("ipmitool power off", DangerCategory.SHUTDOWN),
        ("echo ok && $(halt)", DangerCategory.SHUTDOWN),
        # Class 3: reboot
        ("reboot", DangerCategory.REBOOT),
        ("shutdown -r +1", DangerCategory.REBOOT),
        ("telinit 6", DangerCategory.REBOOT),
        ("systemctl reboot", DangerCategory.REBOOT),
        ("systemctl kexec", DangerCategory.REBOOT),
        ("ipmitool power cycle", DangerCategory.REBOOT),
        ("timeout 10 env FOO=1 nohup /usr/sbin/reboot", DangerCategory.REBOOT),
        # Class 4: disk_format
        ("mkfs.ext4 /dev/sdb", DangerCategory.DISK_FORMAT),
        ("mkfs /dev/nvme0n1", DangerCategory.DISK_FORMAT),
        ("wipefs -a /dev/sdb", DangerCategory.DISK_FORMAT),
        ("wipefs -o 0x438 /dev/sdb", DangerCategory.DISK_FORMAT),
        ("fdisk /dev/sdb", DangerCategory.DISK_FORMAT),
        ("parted -s /dev/sdb mklabel gpt", DangerCategory.DISK_FORMAT),
        ("parted /dev/sdb", DangerCategory.DISK_FORMAT),
        ("dd if=/dev/zero of=/dev/sda bs=1M count=1", DangerCategory.DISK_FORMAT),
    ]
    for cmd, expected_cat in blocked_cases:
        verdict = evaluate_command(cmd)
        assert verdict.allowed is False, f"Expected blocked: {cmd}"
        assert verdict.requires_confirm is True
        assert verdict.category is expected_cat
        with pytest.raises(CommandPolicyError) as exc:
            check_command(cmd)
        assert exc.value.code == "dangerous_command_blocked"
        assert exc.value.submission_state is SubmissionState.NOT_SENT

    # Zero-false-positive whitelist guards
    allowed_cases = [
        "npu-smi info",
        "shutdown -c",
        "shutdown --show",
        "shutdown -k +5 'maintenance'",
        "systemctl restart mindie-service",
        "fdisk -l",
        "fdisk --list /dev/sda",
        "fdisk -v",
        "parted -l",
        "parted /dev/sda print",
        "parted /dev/sda unit s print",
        "parted -v",
        "wipefs /dev/sda",
        "wipefs -p /dev/sda",
        "wipefs --parsable --noheadings /dev/sda",
        "dd if=/dev/zero of=/dev/null bs=1M count=1",
        "dd if=/dev/urandom of=/dev/zero bs=4k count=1",
        "dd if=foo.bin of=/dev/stdout",
        "dd if=foo.bin of=/dev/stderr",
        "dd if=foo.bin of=/dev/tty0",
        "dd if=foo.bin of=/dev/fd/1",
        "dd if=/dev/zero of=/tmp/benchmark.img bs=1M count=4",
        "echo 'reboot mkfs.ext4 poweroff'",
    ]
    for cmd in allowed_cases:
        verdict = check_command(cmd)
        assert verdict.allowed is True, f"False positive on safe command: {cmd} ({verdict})"

    # confirm=True & REMOTE_DEV_CONFIRM_DANGEROUS=1 bypass
    bypass_v = check_command("mkfs.ext4 /dev/sdb", confirm=True)
    assert bypass_v.allowed is True
    assert bypass_v.category is DangerCategory.DISK_FORMAT

    monkeypatch.setenv(CONFIRM_ENV_VAR, "1")
    env_v = check_command("reboot")
    assert env_v.allowed is True

    # Nesting split sanity
    assert split_shell_commands("VAR=1 sudo bash -c 'echo hi && reboot'")[-1] == ["reboot"]


@pytest.mark.tier0
def test_command_policy_performance_under_200us() -> None:
    samples = [
        "pytest -q tests/test_vllm.py && ls -la /workspace",
        "dd if=/dev/zero of=/dev/null bs=1M count=10",
        "parted /dev/sda unit s print",
        "sudo -u root env ASCEND_RT_VISIBLE_DEVICES=0 python3 train.py --lr 1e-4",
    ]
    # Warmup
    for s in samples:
        evaluate_command(s)

    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        for s in samples:
            evaluate_command(s)
    avg_us = ((time.perf_counter() - t0) / (n_iters * len(samples))) * 1_000_000.0
    assert avg_us < 200.0, f"command_policy too slow: {avg_us:.1f}us (budget <200us)"


# ---------------------------------------------------------------------------
# 4. target.py Parsing, machines.json, ~/.ssh/config Fallback & mtime Cache
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize(
    "raw,code,problem,message",
    [
        (None, "no_default_target", "missing_target", "No target or default_alias"),
        ("unassigned", "target_port_required", "missing_port", "Missing port"),
        ("dev@192.0.2.90", "target_port_required", "missing_port", "Missing port"),
    ],
)
def test_target_repair_does_not_suggest_an_unverified_endpoint(
    tmp_path: Path, raw: str | None, code: str, problem: str, message: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("MINDIE_SSH_CONFIG", raising=False)
    with pytest.raises(RemoteError) as failure:
        resolve_target(raw, machines_path=tmp_path / "machines")
    error = failure.value
    assert error.code == code
    assert error.message == message
    assert error.submission_state is SubmissionState.NOT_SENT
    assert error.input_repair and error.input_repair["field"] == "target"
    assert error.input_repair["problem"] == problem
    advice = error.input_repair["suggestion"]
    assert "host:port" in advice and "local tools" in advice and ":22" not in advice
    assert str(raw) not in advice


@pytest.mark.tier1
@pytest.mark.skipif(shutil.which("ssh") is None, reason="requires native OpenSSH client")
def test_target_parsing_machines_json_ssh_config_and_mtime_cache(tmp_path: Path) -> None:
    clear_caches()
    clear_target_resolvers()

    # Populate machines.json via atomic deep-merge update_machine_entry
    update_machine_entry(
        "a3-dev",
        {
            "host": "198.51.100.20",
            "port": 2222,
            "user": "ascend",
            "root": "/workspace",
            "runtime_env_file": "/usr/local/Ascend/set_env.sh",
            "container": {"mode": "docker_exec", "name": "vllm-box"},
        },
        set_default=True,
    )
    update_machine_entry(
        "bare-node",
        {"host": "198.51.100.21", "port": 22, "user": "root"},
    )

    # Default target resolution
    t_def = resolve_target(None)
    assert t_def.host == "198.51.100.20"
    assert t_def.port == 2222
    assert t_def.container_mode is ContainerMode.DOCKER_EXEC
    assert t_def.container_name == "vllm-box"
    assert t_def.source == "machines_json"

    # -host override & :cwd suffix
    t_host = resolve_target("a3-dev-host:/workspace/proj")
    assert t_host.container_mode is ContainerMode.NONE
    assert t_host.cwd == "/workspace/proj"

    # -docker error with input_repair when unbound
    with pytest.raises(RemoteError) as exc_nodocker:
        resolve_target("bare-node-docker")
    assert exc_nodocker.value.code == "container_not_configured"
    assert exc_nodocker.value.input_repair is not None

    # Explicit [user@]host[:port][/container][:cwd] and IPv6
    t_exp = resolve_target("dev@198.51.100.30:2200/mybox:/data/runs")
    assert t_exp.user == "dev"
    assert t_exp.host == "198.51.100.30"
    assert t_exp.port == 2200
    assert t_exp.container_mode is ContainerMode.DOCKER_EXEC
    assert t_exp.container_name == "mybox"
    assert t_exp.cwd == "/data/runs"

    t_v6 = resolve_target("root@[::1]:2222/c1:/opt")
    assert t_v6.host == "::1"
    assert t_v6.port == 2222
    assert t_v6.container_name == "c1"
    assert t_v6.cwd == "/opt"

    # Unregistered host omitting port rejected unless allow_default_port=True
    with pytest.raises(RemoteError) as exc_port:
        resolve_target("198.51.100.99")
    assert exc_port.value.code == "target_port_required"
    t_allow = resolve_target("198.51.100.99", allow_default_port=True)
    assert t_allow.port == 22

    # ~/.ssh/config fallback + mtime cache invalidation
    ssh_cfg = Path.home() / ".ssh" / "config"
    ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
    ssh_cfg.write_text(
        "Host lab-box\n  HostName 203.0.113.5\n  User ubuntu\n  Port 2201\n  IdentityFile ~/.ssh/lab_key\n",
        encoding="utf-8",
    )
    t_ssh = resolve_target("lab-box:/home/ubuntu")
    assert t_ssh.host == "203.0.113.5"
    assert t_ssh.port == 2201
    assert t_ssh.user == "ubuntu"
    assert t_ssh.source == "ssh_config"
    assert resolve_ssh_config("lab-box")[1]

    # Modify ~/.ssh/config with new mtime/size -> mtime cache must refresh!
    ssh_cfg.write_text(
        "Host lab-box\n  HostName 203.0.113.9\n  User ubuntu\n  Port 2299\n",
        encoding="utf-8",
    )
    os.utime(ssh_cfg, ns=(time.time_ns() + 1_000_000_000, time.time_ns() + 1_000_000_000))
    t_ssh2 = resolve_target("lab-box")
    assert t_ssh2.host == "203.0.113.9"
    assert t_ssh2.port == 2299

    # Static TargetResolver protocol
    class _StaticResolver:
        def resolve(self, raw_target: str) -> TargetSpec | None:
            if raw_target == "custom-alias":
                return TargetSpec(host="198.51.100.77", port=22, user="ai", source="resolver")
            return None

    register_target_resolver(_StaticResolver())
    try:
        assert resolve_target("custom-alias").host == "198.51.100.77"
    finally:
        clear_target_resolvers()

    # Corrupt machines.json raises honestly
    bad_machines = tmp_path / "corrupt_machines.json"
    bad_machines.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(RemoteError) as exc_bad:
        load_machines_doc(machines_path=bad_machines)
    assert exc_bad.value.code == "machines_json_corrupt"

    # Path policy & runtime env prefix
    assert validate_remote_path("sub/a.py", root="/workspace", cwd="/workspace/proj") == "/workspace/proj/sub/a.py"
    with pytest.raises(PathPolicyError):
        validate_remote_path("../etc/passwd", root="/workspace", cwd="/workspace")
    assert build_runtime_env_prefix("/opt/set_env.sh") == "set +eu; . /opt/set_env.sh"

    # Lean state store & lazy_prune_state preserving active/unknown jobs
    ekey = endpoint_key_for_target(t_def)
    upsert_job_state(
        RemoteJobState("j-active", ekey, JobLifecycleState.RUNNING, started_at=time.time() - 30 * 86400)
    )
    upsert_job_state(
        RemoteJobState("j-old", ekey, JobLifecycleState.COMPLETED, finished_at=time.time() - 30 * 86400)
    )
    record_read_entry(
        ReadLedgerEntry(ekey, "/workspace/a.py", 100, 1, 1, hashlib.sha256(b"payload").hexdigest(), recorded_at=time.time() - 10 * 86400)
    )
    assert get_read_entry(ekey, "/workspace/a.py") is not None
    pruned = lazy_prune_state(force=True)
    assert pruned["ledger_pruned"] == 1
    assert pruned["jobs_pruned"] == 1
    assert get_read_entry(ekey, "/workspace/a.py") is None
    remaining_ids = [j.job_id for j in list_job_states()]
    assert "j-active" in remaining_ids
    assert "j-old" not in remaining_ids


# ---------------------------------------------------------------------------
# 5. auth.py Tests (<=2 Handshakes, Burn Password, Askpass, Redaction)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires a POSIX /bin/sh")
def test_install_public_key_script_is_literal_private_and_idempotent(tmp_path: Path) -> None:
    home = tmp_path / "home with spaces"
    home.mkdir()
    public_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest O'Connor $(printf injected); *"
    script = build_install_public_key_script(public_key)
    for _ in range(2):
        result = run_owned(
            ProcessSpec(
                argv=("/bin/sh", "-c", script),
                deadline=Deadline.from_timeout(5.0),
                cwd=home,
                env_overrides=(("HOME", str(home)),),
            )
        )
        assert result.exit_code == 0, result.stderr
        assert result.stdout == b""
        ssh_dir = home / ".ssh"
        authorized_keys = ssh_dir / "authorized_keys"
        assert stat.S_IMODE(ssh_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(authorized_keys.stat().st_mode) == 0o600
        assert authorized_keys.read_bytes() == f"{public_key}\n".encode()


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux OpenSSH sshd and Unix mux sockets")
def test_openssh_mux_reuses_ephemeral_localhost_connection(tmp_path: Path) -> None:
    import pwd

    ssh = shutil.which("ssh")
    sshd = shutil.which("sshd") or shutil.which("sshd", path="/usr/sbin:/sbin")
    keygen = shutil.which("ssh-keygen")
    if not (ssh and sshd and keygen):
        pytest.skip("OpenSSH ssh, sshd and ssh-keygen are required")

    def run(argv: tuple[str, ...]) -> ProcessOutcome:
        return run_owned(ProcessSpec(argv=argv, deadline=Deadline.from_timeout(8.0), cwd=tmp_path))

    client_key = tmp_path / "client"
    host_key = tmp_path / "host"
    for key in (client_key, host_key):
        generated = run((keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(key)))
        assert generated.exit_code == 0, generated.stderr

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    known_hosts = tmp_path / "known_hosts"
    host_public_key = host_key.with_suffix(".pub").read_text(encoding="utf-8")
    atomic_write_text(known_hosts, f"[127.0.0.1]:{port} {host_public_key}")
    client_config = tmp_path / "ssh_config"
    atomic_write_text(
        client_config,
        f'UserKnownHostsFile "{known_hosts}"\n'
        "GlobalKnownHostsFile /dev/null\n"
        "StrictHostKeyChecking yes\n"
        "IdentityAgent none\n",
    )
    server_config = tmp_path / "sshd_config"
    user = pwd.getpwuid(os.getuid()).pw_name
    atomic_write_text(
        server_config,
        f"Port {port}\n"
        "ListenAddress 127.0.0.1\n"
        f'HostKey "{host_key}"\n'
        f'PidFile "{tmp_path / "sshd.pid"}"\n'
        f'AuthorizedKeysFile "{client_key.with_suffix(".pub")}"\n'
        f"AllowUsers {user}\n"
        "StrictModes no\n"
        "PasswordAuthentication no\n"
        "KbdInteractiveAuthentication no\n"
        "PermitRootLogin prohibit-password\n"
        "PermitUserRC no\n"
        "DisableForwarding yes\n"
        f"UsePAM {'yes' if os.getuid() == 0 else 'no'}\n",
    )
    server = (sshd, "-e", "-f", str(server_config))
    config_check = run((*server, "-t"))
    if (
        config_check.exit_code != 0
        and b"Missing privilege separation directory" in config_check.stderr
    ):
        pytest.skip(config_check.stderr.decode(errors="replace").strip())
    assert config_check.exit_code == 0, config_check.stderr

    endpoint = TargetSpec(host="127.0.0.1", port=port, user=user)
    with spawn_owned(SpawnSpec(argv=(*server, "-D"), stdin_pipe=False, stdout_pipe=False)) as daemon:
        ready_by = time.monotonic() + 5.0
        while True:
            assert daemon.poll() is None, f"sshd exited with status {daemon.poll()}"
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except ConnectionRefusedError:
                assert time.monotonic() < ready_by, "sshd did not listen on loopback"
                time.sleep(0.02)

        def argv(command: str, *options: str) -> tuple[str, ...]:
            return build_ssh_argv(
                endpoint, command, ssh_bin=ssh, identity_file=str(client_key),
                use_mux=True, disable_mux=False, connect_timeout_s=2,
                extra_ssh_opts=("-F", str(client_config), *options),
            )

        def mux_path(ssh_argv: tuple[str, ...]) -> str:
            return next(
                option.removeprefix("ControlPath=")
                for option in ssh_argv
                if option.startswith("ControlPath=")
            )

        first = argv("printf first")
        control_path = mux_path(first)
        assert len(os.fsencode(control_path)) <= 52
        assert stat.S_IMODE(Path(control_path).parent.stat().st_mode) == 0o700
        reuse_argv = argv("printf reused", "-o", "PubkeyAuthentication=no")
        assert mux_path(reuse_argv) == control_path
        assert mux_path(argv("printf reused", "-o", "ProxyCommand=/bin/false")) != control_path
        control = (ssh, "-F", str(client_config), "-S", control_path)
        master_argv = (ssh, "-N", "-o", "ControlPersist=no", *first[1:-1])
        with spawn_owned(SpawnSpec(
            argv=master_argv, stdin_pipe=False, stdout_pipe=False,
        )) as master:
            ready_by = time.monotonic() + 5.0
            while not Path(control_path).is_socket():
                assert master.poll() is None, f"SSH master exited with status {master.poll()}"
                assert time.monotonic() < ready_by, "SSH master did not create a control socket"
                time.sleep(0.02)

            before = run((*control, "-O", "check", endpoint.host))
            assert before.exit_code == 0, before.stderr
            started = run(first)
            assert started.exit_code == 0 and started.stdout == b"first", started
            # A fresh connection cannot authenticate with public-key auth disabled.
            reused = run(reuse_argv)
            assert reused.exit_code == 0 and reused.stdout == b"reused", reused
            after = run((*control, "-O", "check", endpoint.host))
            assert after.exit_code == 0 and after.stderr == before.stderr, after
            closed = run((*control, "-O", "exit", endpoint.host))
            assert closed.exit_code == 0, closed.stderr
            master.wait(timeout=2.0)
            assert not Path(control_path).exists()


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX SSH command and askpass fixtures")
def test_auth_setup_access_handshakes_burn_password_and_askpass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_ip = "10." + "20.30.40"

    # Askpass prompt guard
    assert askpass_prompt_allowed("root@198.51.100.1's password:") is True
    assert askpass_prompt_allowed("Are you sure you want to continue connecting (yes/no)?") is False
    assert askpass_prompt_allowed("Enter passphrase for key '/home/user/.ssh/id_ed25519':") is False
    assert askpass_prompt_allowed("Retype new password:") is False

    # Askpass temp file created 0o600 and completely cleaned up on exit (0 TMPDIR leak)
    with create_askpass_context("MySecretPass!") as env_pairs:
        env_d = dict(env_pairs)
        assert env_d["SSH_ASKPASS_REQUIRE"] == "force"
        assert env_d["DISPLAY"] == "mindie:0"
        sec_path = Path(env_d["MINDIE_ASKPASS_SECRET_FILE"])
        assert sec_path.is_file()
        assert sec_path.read_text(encoding="utf-8") == "MySecretPass!"
    assert not sec_path.exists()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    keygen = bin_dir / "ssh-keygen"
    keygen.write_text(
        """#!/bin/sh
set -eu
[ "$1" = -t ] && [ "$2" = ed25519 ] && [ "$7" = -f ] || exit 2
umask 077
printf 'test identity used by the SSH shim\n' > "$8"
printf 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey tester@auth.example\n' > "$8.pub"
""",
        encoding="utf-8",
    )
    keygen.chmod(0o755)
    priv, pub = ensure_key()
    assert stat.S_IMODE(Path(priv).stat().st_mode) == 0o600
    assert pub.startswith("ssh-ed25519 ")

    remote_home = tmp_path / "remote-home"
    remote_home.mkdir()
    calls = tmp_path / "ssh-calls"
    monkeypatch.setenv("MINDIE_TEST_REMOTE_HOME", str(remote_home))
    monkeypatch.setenv("MINDIE_TEST_SSH_CALLS", str(calls))
    monkeypatch.setenv("MINDIE_TEST_PUBLIC_KEY", pub)
    ssh = bin_dir / "ssh"
    ssh.write_text(
        """#!/bin/sh
set -eu
export HOME="$MINDIE_TEST_REMOTE_HOME"
for command do :; done
if [ "${SSH_ASKPASS_REQUIRE:-}" = force ]; then
    printf 'password\n' >> "$MINDIE_TEST_SSH_CALLS"
    password=$("$SSH_ASKPASS" 'root@198.51.100.40 password:')
    case "$password" in ephemeral-password|keep-for-repair) ;; *) exit 255;; esac
else
    printf 'publickey\n' >> "$MINDIE_TEST_SSH_CALLS"
    grep -qxF "$MINDIE_TEST_PUBLIC_KEY" "$HOME/.ssh/authorized_keys" || exit 255
fi
exec /bin/sh -c "$command"
""",
        encoding="utf-8",
    )
    ssh.chmod(0o755)

    # Pre-seed stale stored secret to prove default setup_access burns it immediately
    auth_id = compute_auth_id("198.51.100.40", 22, "root")
    store_secret(auth_id, "stale-secret")
    assert load_stored_secret(auth_id) == "stale-secret"

    res = setup_access(
        "root@198.51.100.40:22",
        password="ephemeral-password",
        discover=True,
        save_alias="node40",
    )
    assert res.verified is True
    assert res.handshakes == 2  # Strictly <= 2 handshakes!
    assert res.secret_burned is True
    assert res.profile.has_stored_secret is False
    assert load_stored_secret(auth_id) is None  # Plaintext burned!
    assert res.discovered is not None
    assert res.discovered["hostname"] == socket.gethostname()
    assert calls.read_text(encoding="utf-8").splitlines() == ["password", "publickey"]
    authorized_keys = remote_home / ".ssh" / "authorized_keys"
    assert authorized_keys.read_text(encoding="utf-8").splitlines() == [pub]
    assert load_auth_profile(auth_id) is not None
    assert auth_status("root@198.51.100.40:22")["configured"] is True

    # Fast path (existing key, no password) -> strictly 1 handshake!
    res_fast = setup_access(
        "root@198.51.100.40:22",
    )
    assert res_fast.verified is True
    assert res_fast.handshakes == 1
    assert calls.read_text(encoding="utf-8").splitlines() == ["password", "publickey", "publickey"]

    # Explicit auto_repair retains secret; forget_access cleans profile + secret + machines.json auth_ref
    res_ar = setup_access(
        "root@198.51.100.40:22",
        password="keep-for-repair",
        auto_repair=True,
    )
    assert res_ar.profile.has_stored_secret is True
    assert load_stored_secret(auth_id) == "keep-for-repair"
    forgot = forget_access("root@198.51.100.40:22")
    assert forgot["profile_removed"] is True
    assert forgot["secret_removed"] is True
    assert forgot["machine_refs_cleared"] == 1

    # Safe auth error details redact private IP and whitelist keys strictly
    details = safe_auth_error_details(
        auth_id=auth_id,
        host=private_ip,
        port=22,
        user="root",
        stage="connect",
        reason_code="pubkey_denied",
    )
    assert set(details.keys()) == {
        "auth_id",
        "host",
        "port",
        "user",
        "stage",
        "reason_code",
        "recommended_cli",
    }
    assert private_ip not in details["host"]

    # Receipt Honesty: local write error after remote verification keeps verified=True + receipt_unconfirmed=True
    blocked_profile = save_auth_profile(res.profile)
    blocked_profile.unlink()
    blocked_profile.mkdir()
    res_honest = setup_access(
        "root@198.51.100.40:22",
    )
    assert res_honest.verified is True
    assert res_honest.receipt_unconfirmed is True
    assert res_honest.receipt_warning is not None
    assert "profile_save_failed" in res_honest.receipt_warning
    assert blocked_profile.is_dir()
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "password", "publickey", "publickey", "password", "publickey", "publickey",
    ]


# ---------------------------------------------------------------------------
# 6. artifact_stream.py Mux-Disabled Args, Dual SHA-256 & commit_possible -> uncertain
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_artifact_stream_mux_args_dual_sha256_and_commit_possible_uncertain(tmp_path: Path) -> None:
    clear_ssh_discovery_cache()
    target = TargetSpec(host="198.51.100.50", port=22, user="root")
    argv = build_artifact_stream_ssh_argv(target, "python3 -I -u", ssh_bin="/usr/bin/ssh")
    # Verify triple mux-disable strictly at front of argv + '--' before host
    assert argv[1 : 1 + len(TRIPLET_NO_MUX_OPTS)] == TRIPLET_NO_MUX_OPTS
    assert "ControlMaster=no" in argv
    assert "ControlPath=none" in argv
    assert "ControlPersist=no" in argv
    assert argv[argv.index("--") + 1] == "198.51.100.50"

    # Win32 forbids use_mux=True
    with pytest.raises(RemoteError) as exc_win:
        build_ssh_argv(
            target,
            "true",
            ssh_bin="ssh.exe",
            use_mux=True,
            disable_mux=False,
            platform_override=PlatformKind.WIN32,
        )
    assert exc_win.value.code == "win_mux_forbidden"

    # Smart routing threshold
    assert should_use_fast_rpc_path(ARTIFACT_FAST_MAX_BYTES, ARTIFACT_FAST_MAX_FILES) is True
    assert should_use_fast_rpc_path(ARTIFACT_FAST_MAX_BYTES + 1, 1) is False
    assert should_use_fast_rpc_path(1024, ARTIFACT_FAST_MAX_FILES + 1) is False

    # Real end-to-end streaming push & pull (> 2 * 256 KiB multi-chunk!) via REMOTE_ARTIFACT_WORKER_SOURCE
    src_file = tmp_path / "weights.bin"
    payload = (os.urandom(1024) * 600)  # 600 KiB > 2 * ARTIFACT_CHUNK_BYTES (256 KiB)
    assert len(payload) > 2 * ARTIFACT_CHUNK_BYTES
    src_file.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    remote_root = tmp_path / "remote_store"
    remote_root.mkdir()
    remote_file = remote_root / "sub" / "weights.bin"

    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-I", "-u", "-c", REMOTE_ARTIFACT_WORKER_SOURCE),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
        )
    )
    assert proc.stdin is not None and proc.stdout is not None
    with ArtifactStream(stdin=proc.stdin, stdout=proc.stdout, stderr=proc.stderr, process=proc) as stream:
        push_res = stream.push_file(src_file, "sub/weights.bin", str(remote_file), overwrite=True)
        assert push_res.bytes_transferred == len(payload)
        assert push_res.sha256 == expected_sha
        assert remote_file.read_bytes() == payload

        # Pull with overwrite=False (default): creates file cleanly with ZERO manifest.json pollution
        local_pull_dir = tmp_path / "pulled"
        pull_res = stream.pull_files(str(remote_root), ["sub/weights.bin"], local_pull_dir, overwrite=False)
        assert pull_res.files_transferred == 1
        assert pull_res.total_bytes == len(payload)
        assert (local_pull_dir / "sub" / "weights.bin").read_bytes() == payload
        assert not (local_pull_dir / "manifest.json").exists()

        # Re-pulling into existing path with overwrite=False MUST refuse overwrite
        with pytest.raises(RemoteError) as exc_exists:
            stream.pull_files(str(remote_root), ["sub/weights.bin"], local_pull_dir, overwrite=False)
        assert exc_exists.value.code == "artifact_exists_no_overwrite"

        # Pull with overwrite=True succeeds atomically
        pull_res2 = stream.pull_files(str(remote_root), ["sub/weights.bin"], local_pull_dir, overwrite=True)
        assert pull_res2.files_transferred == 1

    # commit_possible -> uncertain iron rule: EOF after final byte chunk & put_end MUST raise UncertainSubmissionError
    fake_in = io.BytesIO()
    fake_out_eof = io.BytesIO(b"")  # Immediate EOF before ACK!
    uncertain_stream = ArtifactStream(stdin=fake_in, stdout=fake_out_eof)
    with pytest.raises(UncertainSubmissionError) as exc_unc:
        uncertain_stream.push_file(src_file, "weights.bin", "/remote/weights.bin")
    assert exc_unc.value.code == "artifact_push_uncertain"
    assert exc_unc.value.submission_state is SubmissionState.UNCERTAIN
    assert exc_unc.value.outcome is OutcomeState.UNKNOWN
    assert exc_unc.value.details.get("commit_possible") is True

    # Manifest in-root symlink allowed, out-of-root symlink skipped with warning
    man_dir = tmp_path / "man_root"
    man_dir.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (man_dir / "real.txt").write_text("hello", encoding="utf-8")
    (man_dir / "good_link.txt").symlink_to(man_dir / "real.txt")
    (man_dir / "bad_link.txt").symlink_to(outside)
    manifest = compute_local_manifest(man_dir)
    rels = {e.rel_path for e in manifest.entries}
    assert "real.txt" in rels
    assert "good_link.txt" in rels
    assert "bad_link.txt" not in rels
    assert any("skipped_symlink_outside_root" in w for w in manifest.warnings)
    assert diff_manifests(manifest, manifest) == ()


# ---------------------------------------------------------------------------
# 7. Container 64-Char ID 12s TTL Cache & Mismatch Refusing Silent Retry
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_container_64_id_ttl_cache_and_mismatch_forbids_silent_retry() -> None:
    cid_a = "a" * 64
    cid_b = "b" * 64
    target = TargetSpec(
        host="198.51.100.60",
        port=22,
        user="root",
        container_mode=ContainerMode.DOCKER_EXEC,
        container_name="mindie-dev",
    )
    cache = ContainerIdCache(ttl_s=12.0)
    inspect_calls = 0

    def _inspector(_t: TargetSpec) -> tuple[str, bool]:
        nonlocal inspect_calls
        inspect_calls += 1
        return (cid_a if inspect_calls == 1 else cid_b, True)

    assert cache.resolve_pinned_id(target, "idhash", _inspector, now_monotonic=100.0) == cid_a
    assert inspect_calls == 1
    # Within 12s TTL -> cache hit, 0 extra inspect
    assert cache.resolve_pinned_id(target, "idhash", _inspector, now_monotonic=111.5) == cid_a
    assert inspect_calls == 1
    # Past 12s TTL -> cache expired, refreshes
    assert cache.resolve_pinned_id(target, "idhash", _inspector, now_monotonic=113.0) == cid_b
    assert inspect_calls == 2

    # Invalid non-64-hex ID rejected
    with pytest.raises(ContainerPinnedError):
        wrap_docker_exec_cmd("not-a-64-hex-id", "echo hi")

    # End-to-end pool test: container vanished during connect MUST evict & raise ContainerPinnedError
    # WITHOUT re-inspecting by name or silently retrying!
    pool_inspect_calls = 0
    pool_connect_calls = 0

    def _pool_inspector(_t: TargetSpec) -> tuple[str, bool]:
        nonlocal pool_inspect_calls
        pool_inspect_calls += 1
        return (cid_a, True)

    def _vanished_connector(
        tgt: TargetSpec,
        _prof: AuthProfile | None,
        id_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        nonlocal pool_connect_calls
        pool_connect_calls += 1
        assert tgt.container_id == cid_a
        proc = spawn_owned(
            SpawnSpec(
                argv=(
                    sys.executable,
                    "-I",
                    "-u",
                    "-c",
                    f"import sys; sys.stderr.write('Error: No such container: {cid_a}\\n'); sys.exit(1)",
                ),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=tgt.pool_key(id_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    pool = RpcConnectionPool(connector=_vanished_connector, container_inspector=_pool_inspector)
    try:
        pinned = pool.pin_stream_target(target, deadline=Deadline.from_timeout(5.0))
        assert pinned.container_id == cid_a and target.container_id is None
        assert pool.pin_stream_target(pinned, deadline=Deadline.from_timeout(5.0)) == pinned
        with pytest.raises(ContainerPinnedError) as exc_pin:
            pool.acquire(target, deadline=Deadline.from_timeout(5.0))
        assert exc_pin.value.code == "container_pinned_mismatch"
        assert exc_pin.value.submission_state is SubmissionState.NOT_SENT
        # Strictly 1 inspect & 1 connect attempt: ZERO silent re-inspect or replay!
        assert pool_inspect_calls == 1
        assert pool_connect_calls == 1
        # Cache entry must be evicted after mismatch
        assert pool.container_cache.get(target, "default") is None
    finally:
        pool.close_all()


# ---------------------------------------------------------------------------
# 8. Real Local subreaper_daemon.py over Temp UDS Socket + CappedLog + /proc
# ---------------------------------------------------------------------------
def _wait_for_uds_ready(sock_path: Path, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                return uds_call(sock_path, {"op": "ping"}, timeout_s=2.0)
            except Exception as exc:
                last_err = exc
        time.sleep(0.02)
    raise AssertionError(f"subreaper_daemon did not become ready at {sock_path}: {last_err}")


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is a POSIX/Linux remote daemon")
def test_real_local_subreaper_daemon_uds_lifecycle(tmp_path: Path) -> None:
    daemon_script = Path(__file__).resolve().parents[2] / "mindie_agent" / "remote" / "subreaper_daemon.py"
    run_dir = tmp_path / "sr"
    jobs_dir = tmp_path / "jobs"
    sock_path = run_dir / "daemon.sock"
    short_tmp_run_dir: Path | None = None
    # Keep Unix domain socket path strictly below macOS 104-byte sun_path limit
    if len(str(sock_path).encode("utf-8")) >= 98:
        import tempfile

        short_tmp_run_dir = Path(tempfile.mkdtemp(prefix="msr-", dir=None if sys.platform == "win32" else "/tmp"))
        run_dir = short_tmp_run_dir
        sock_path = run_dir / "daemon.sock"

    daemon_proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable, "-I", "-u", str(daemon_script),
                "--run-dir", str(run_dir), "--jobs-dir", str(jobs_dir), "--idle-exit-s", "30",
            ),
            stdin_pipe=False, stdout_pipe=True, stderr_pipe=True,
            start_new_session=True, kill_tree=True,
        )
    )
    try:
        # 1. Ping & 0600 socket permission verification
        pong = _wait_for_uds_ready(sock_path)
        assert pong["ok"] is True and pong["protocol"] == 2
        assert stat.S_IMODE(sock_path.stat().st_mode) == 0o600
        assert (run_dir / "daemon.lock").is_file()

        # 2. exec_fast 0-disk-write fast lane (0 job dir created!)
        fast_res = uds_call(sock_path, {
            "op": "exec_fast", "job_id": "job-fast-01",
            "command": "printf 'fast-lane-ok\\n'", "cwd": str(tmp_path), "yield_ms": 5000,
        })
        assert fast_res["ok"] is True and fast_res["mode"] == "fast_done"
        assert fast_res["exit_code"] == 0 and fast_res["promoted_to_disk"] is False
        assert "fast-lane-ok" in fast_res["stdout"]
        assert not (jobs_dir / "job-fast-01").exists()

        # 3. exec_fast timeout promotion (0 reparent) + SupervisorWakeup wait_event + CappedLog
        promo_res = uds_call(sock_path, {
            "op": "exec_fast", "job_id": "job-promo-01",
            "command": "printf 'part1\\n'; sleep 0.4; printf 'part2\\n'",
            "cwd": str(tmp_path), "yield_ms": 120,
        })
        assert promo_res["ok"] is True and promo_res["mode"] == "background"
        assert promo_res["promoted_to_disk"] is True
        orig_pid = promo_res["pid"]
        assert orig_pid is not None and (jobs_dir / "job-promo-01" / "job.json").is_file()

        # Event-based SupervisorWakeup wait_event (no polling, wakes immediately on output/exit)
        cur = int(promo_res.get("cursor", 0))
        collected = promo_res.get("stdout", "")
        t_wait_start = time.monotonic()
        for _ in range(5):
            ev = uds_call(sock_path, {"op": "wait_event", "job_id": "job-promo-01", "wait_ms": 5000, "cursor": cur})
            assert ev["ok"] is True
            collected += ev["stdout"]
            cur = ev["cursor"]
            if ev["eof"]:
                break
        assert (time.monotonic() - t_wait_start) < 3.0
        assert "part1" in collected and "part2" in collected
        st_after = uds_call(sock_path, {"op": "status", "job_id": "job-promo-01"})
        assert st_after["job"]["pid"] == orig_pid and st_after["job"]["state"] == "completed"

        # 4. CappedLog rollover & honest UTF-8 cursor alignment
        cap_res = uds_call(sock_path, {
            "op": "exec_fast", "job_id": "job-capped-01",
            "command": f"{sys.executable} -I -c \"import sys; [sys.stdout.write(f'中文日志行-{{i:04d}}\\n') for i in range(180)]\"",
            "cwd": str(tmp_path), "yield_ms": 0, "max_log_bytes": 1024,
        })
        assert cap_res["ok"] is True
        for _ in range(10):
            ev_cap = uds_call(sock_path, {"op": "wait_event", "job_id": "job-capped-01", "wait_ms": 5000, "cursor": 0})
            if ev_cap["eof"]:
                break
        tail_cap = uds_call(sock_path, {"op": "tail", "job_id": "job-capped-01", "cursor": 0})
        assert tail_cap["ok"] is True and tail_cap["truncated"] is True and tail_cap["truncated_head_bytes"] > 0
        assert "\ufffd" not in tail_cap["stdout"]
        assert (jobs_dir / "job-capped-01" / "stdout.log.prev").is_file()
        assert (jobs_dir / "job-capped-01" / "stdout.log").is_file()

        # 5. prepare / go two-phase gating + disconnect-resilient in-place exit_hooks against real HostQueue schema
        from mindie_agent.coord import host_queue_remote as hqr

        hq_state_dir = tmp_path / "hq_state"
        hq_db = hq_state_dir / "queue.sqlite3"
        acq = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "submit-acquire",
                "host_state_dir": str(hq_state_dir),
                "lease_id": "lease-99",
                "owner": "tester",
                "mode": "compile",
                "compile_slots": 1,
                "service_port_count": 0,
            },
            now=1000.0,
            listening_ports=[],
            compile_budget_override={
                "memory_limit_mb": 8192,
                "cpu_quota_cores": 4.0,
                "total_workers": 4,
                "jobs_per_slot": 2,
            },
        )
        assert acq["ok"] is True and acq["lease"]["state"] == "active"
        hq_epoch = acq["coordination_epoch"]
        hq_fence = acq["lease"]["fence_token"]

        prep = uds_call(sock_path, {
            "op": "prepare", "job_id": "job-gated-01",
            "command": "printf 'gated-env=%s\\n' \"$ASCEND_RT_VISIBLE_DEVICES\"",
            "cwd": str(tmp_path), "gated": True,
        })
        assert prep["ok"] is True and prep["state"] == "prepared" and Path(prep["lock_path"]).is_file()

        go_res = uds_call(sock_path, {
            "op": "go", "job_id": "job-gated-01",
            "extra_env": [["ASCEND_RT_VISIBLE_DEVICES", "0,1"]],
            "exit_hooks": [{
                "hook_id": "hq-rel-1", "kind": "hostqueue_release",
                "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(__import__("mindie_agent.coord.host_queue_client", fromlist=["load_host_queue_payload"]).load_host_queue_payload().source_bytes), p.chmod(0o700), p)[3])(tmp_path / "_hq_zipapp" / "hq.py")),
                "db_path": str(hq_db),
                "lease_id": "lease-99", "coordination_epoch": hq_epoch, "fence_token": hq_fence,
                "quiet": True, "timeout_ms": 5000,
            }],
        })
        assert go_res["ok"] is True and go_res["state"] == "running"

        receipt_path = jobs_dir / "job-gated-01" / "exit_hooks_receipt.json"
        wait_deadline = time.monotonic() + 5.0
        while time.monotonic() < wait_deadline and not receipt_path.is_file():
            time.sleep(0.02)
        assert receipt_path.is_file()
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert receipt["drained_clean"] is True
        assert receipt["hooks"][0]["hook_id"] == "hq-rel-1"
        assert receipt["hooks"][0]["status"] == "ok" and receipt["hooks"][0]["effective_quiet"] is True

        check_db = sqlite3.connect(hq_db)
        lease_row = check_db.execute("SELECT state FROM leases WHERE lease_id='lease-99'").fetchone()
        port_row = check_db.execute("SELECT port FROM ports WHERE lease_id='lease-99'").fetchone()
        slot_row = check_db.execute("SELECT slots FROM compile_slots WHERE lease_id='lease-99'").fetchone()
        ev_row = check_db.execute("SELECT action FROM events WHERE lease_id='lease-99' ORDER BY seq DESC LIMIT 1").fetchone()
        check_db.close()
        assert lease_row == ("released",) and port_row is None and slot_row is None and ev_row == ("released",)

        # 6. Interactive UTF-8 stdin write + eof & explicit stop on long-running job
        inter = uds_call(sock_path, {
            "op": "exec_fast", "job_id": "job-stdin-01", "command": "cat",
            "cwd": str(tmp_path), "yield_ms": 0, "interactive": True,
        })
        assert inter["ok"] is True
        st_in = uds_call(sock_path, {"op": "stdin", "job_id": "job-stdin-01", "chars": "昇腾NPU你好\n", "eof": True})
        assert st_in["ok"] is True and st_in["written_chars"] == len("昇腾NPU你好\n")
        for _ in range(5):
            ev_in = uds_call(sock_path, {"op": "wait_event", "job_id": "job-stdin-01", "wait_ms": 3000, "cursor": 0})
            if ev_in["eof"]:
                break
        assert "昇腾NPU你好" in ev_in["stdout"]

        sleeper = uds_call(sock_path, {
            "op": "exec_fast", "job_id": "job-stop-01", "command": "sleep 30",
            "cwd": str(tmp_path), "yield_ms": 0,
        })
        assert sleeper["ok"] is True
        stopped = uds_call(sock_path, {"op": "stop", "job_id": "job-stop-01", "grace_ms": 200, "drain_ms": 3500})
        assert stopped["ok"] is True and stopped["job"]["state"] == "killed"

        batch = uds_call(sock_path, {"op": "batch_status", "job_ids": ["job-promo-01", "job-gated-01", "job-stop-01", "missing-id"]})
        assert batch["ok"] is True
        assert batch["statuses"]["job-promo-01"]["state"] == "completed"
        assert batch["statuses"]["job-gated-01"]["state"] == "completed"
        assert batch["statuses"]["job-stop-01"]["state"] == "killed"
        assert batch["statuses"]["missing-id"] is None

        shut = uds_call(sock_path, {"op": "shutdown"})
        assert shut["ok"] is True and daemon_proc.wait(timeout=5.0) == 0
        assert not sock_path.exists() and (run_dir / "daemon.lock").is_file()
    finally:
        if daemon_proc.poll() is None:
            daemon_proc.terminate_tree(grace_s=0.5)
        daemon_proc.close()
        # Clean up short UDS run_dir unconditionally
        if short_tmp_run_dir is not None and short_tmp_run_dir.exists():
            import shutil

            shutil.rmtree(short_tmp_run_dir, ignore_errors=True)


@pytest.mark.tier0
def test_subreaper_proc_parsers_capped_log_and_diagnose_connection(tmp_path: Path) -> None:
    # /proc/<pid>/stat with spaces and nested parentheses inside comm
    stat_line = "4321 (python (worker 1)) S 100 4321 4321 0 -1 4194304 1 0 0 0 0 0 0 0 20 0 1 0 987654 0 0"
    parsed = parse_proc_stat_fields(stat_line)
    assert parsed == ("S", 100, 4321, 987654)

    # Synthetic /proc tree for 4-tuple escaped grandchild discovery
    fake_proc = tmp_path / "proc"
    p_child = fake_proc / "5555"
    p_child.mkdir(parents=True)
    (p_child / "stat").write_text(
        "5555 (escaped_gpu) S 100 9999 9999 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 999000 0 0",
        encoding="utf-8",
    )
    job_token = "job_tok_test"
    (p_child / "environ").write_bytes(f"PATH=/usr/bin\x00REMOTE_DEV_JOB_TOKEN={job_token}\x00".encode())
    matches = scan_matching_descendants(
        daemon_pid=100,
        my_uid=os.getuid(),
        job_pgid=4321,
        job_start_ticks=987654,
        job_token=job_token,
        proc_root=fake_proc,
    )
    assert matches == [(5555, 999000)]

    # /proc/net/tcp & tcp6 listening port parsing (0A = TCP_LISTEN)
    tcp_sample = (
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 00000000:1F90 00000000:0000 0A 00000000:00000000\n"  # 0x1F90 = 8080 LISTEN
        "   1: 0100007F:2382 0100007F:C123 01 00000000:00000000\n"  # 0x2382 = 9090 ESTABLISHED
    )
    assert parse_proc_net_tcp_listening_ports(tcp_sample) == {8080}
    proc_net = tmp_path / "proc_net"
    proc_net.mkdir()
    (proc_net / "tcp").write_text(tcp_sample, encoding="utf-8")
    (proc_net / "tcp6").write_text(
        "  sl  local_address rem_address   st\n"
        "   0: 00000000000000000000000000000000:7531 00000000000000000000000000000000:0000 0A\n",
        encoding="utf-8",
    )
    assert check_listening_ports_from_proc((8080, 9090, 30001), proc_net_dir=proc_net) == (8080, 30001)

    # Repeated line folding & CappedLog direct preview test
    folded = fold_repeated_lines("a\na\na\na\nb\n")
    assert "... (repeated 3 times)" in folded
    clog = CappedLog(tmp_path / "clog", "stdout", max_bytes=512)
    clog.open_writer()
    clog.append(b"0123456789" * 80)
    clog.close()
    text, cur, trunc, head_trunc = clog.read_from_cursor(0)
    assert trunc is True and head_trunc > 0 and cur == 800 and len(text) > 0

    # The SSH subprocess reports a stale mux socket, then succeeds in direct mode.
    ssh = tmp_path / "ssh"
    ssh.write_text(
        """#!/bin/sh
for arg do
    if [ "$arg" = ControlMaster=auto ]; then
        printf 'debug1: ControlSocket stale\n' >&2
        exit 255
    fi
done
printf 'debug1: Connection established.\ndebug1: Authentication succeeded (publickey).\n' >&2
printf '__MINDIE_PROBE_OK__ 1700000000000\n'
""",
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    report = diagnose_connection(
        TargetSpec(host="198.51.100.88", port=22, user="root"),
        ssh_bin=str(ssh),
    )
    assert report.stage1_mux_ok is False
    assert report.stage2_direct_ok is True
    assert report.diagnosis == "mux_stale_or_blocked_direct_ok"


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="MacOSProcessGuardian is POSIX-only")
def test_macos_single_shared_guardian_lifecycle() -> None:
    guardian = MacOSProcessGuardian()
    try:
        # Spawns a single shared guardian lazily and reuses same PID across registrations
        dummy = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-c", "import time; time.sleep(0.2)"),
                stdin_pipe=False,
                stdout_pipe=False,
                stderr_pipe=False,
                start_new_session=True,
            )
        )
        try:
            assert guardian.register_pgid(dummy.pid) is True
            gpid1 = guardian.pid
            assert gpid1 is not None
            assert guardian.register_pgid(dummy.pid) is True
            assert guardian.pid == gpid1  # Single shared guardian!
            assert guardian.unregister_pgid(dummy.pid) is True
        finally:
            dummy.terminate_tree(grace_s=0.3)
            dummy.close()
    finally:
        guardian.shutdown()
        assert guardian.pid is None


if os.name == "posix":
    from mindie_agent.remote import rpc_worker


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="The standalone artifact worker uses POSIX file locking")
@pytest.mark.parametrize("failure", ["open", "fsync", "timeout"])
def test_artifact_publication_keeps_path_and_reports_unconfirmed_durability(tmp_path, failure):
    src = tmp_path / "local.bin"
    payload = b"checkpoint shard" * 25_000
    src.write_bytes(payload)
    destination = tmp_path / "remote" / "shard.bin"
    bootstrap = f"""
import os, stat
original_open = os.open
original_fsync = os.fsync
def open_file(path, flags, *args, **kwargs):
    if {failure!r} == "open" and path == {str(destination.parent)!r} and flags & os.O_DIRECTORY:
        raise PermissionError("directory handle unavailable")
    return original_open(path, flags, *args, **kwargs)
def sync_file(fd):
    if stat.S_ISDIR(os.fstat(fd).st_mode):
        if {failure!r} == "fsync":
            raise OSError("directory sync failed")
        if {failure!r} == "timeout":
            raise TimeoutError("directory sync timed out")
    original_fsync(fd)
os.open = open_file
os.fsync = sync_file
"""
    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-I", "-u", "-c", bootstrap + REMOTE_ARTIFACT_WORKER_SOURCE),
            env_overrides=(("MINDIE_DISABLE_FSYNC", "0"), ("HOME", str(tmp_path))),
            stdin_pipe=True, stdout_pipe=True, stderr_pipe=True,
        ),
    )
    with (
        ArtifactStream(stdin=proc.stdin, stdout=proc.stdout, stderr=proc.stderr, process=proc) as stream,
        pytest.raises(UncertainSubmissionError) as error,
    ):
        stream.push_file(src, "shard.bin", str(destination), overwrite=False)
    assert error.value.submission_state is SubmissionState.UNCERTAIN
    assert error.value.code == "artifact_publication_uncertain"
    ack = error.value.details["remote_error"]
    assert ack["target_path"] == str(destination) and ack["ok"] is False
    assert ack["sha256"] == hashlib.sha256(payload).hexdigest()
    assert destination.read_bytes() == payload


@pytest.mark.tier0
def test_identity_error_names_selected_key_and_valid_fingerprint_tracks_key_content(tmp_path):
    identity = tmp_path / "identity"
    identity.write_bytes(b"private-key fixture")
    public = identity.with_suffix(".pub")
    public.mkdir()
    with pytest.raises(AuthError) as error:
        compute_identity_sha256(identity)
    assert error.value.code == "identity_read_failed"
    assert error.value.details["path"] == str(public)
    assert isinstance(error.value.__cause__, OSError)

    public.rmdir()
    for content in (b"public-key one", b"public-key two"):
        public.write_bytes(content + b"\n")
        assert compute_identity_sha256(identity) == hashlib.sha256(content).hexdigest()


@pytest.mark.tier0
@pytest.mark.parametrize("failure", [
    "unreadable", "invalid_utf8", "invalid_json", "invalid_root", "missing_field",
    "invalid_port", "invalid_policy", "missing_repair_policy",
])
def test_auth_profile_rejects_present_invalid_binding(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("REMOTE_DEV_AUTH_DIR", str(tmp_path / "ssh"))
    spec = TargetSpec("build.example", 2222, "tester")
    auth_id = compute_auth_id(spec.host, spec.port, spec.user)
    assert load_auth_profile(auth_id) is None
    profile = AuthProfile(auth_id, spec.host, spec.port, spec.user, str(tmp_path / "identity"), "a" * 64)
    path = save_auth_profile(profile)
    data = asdict(profile)
    if failure == "unreadable":
        path.unlink()
        path.mkdir()
    elif failure == "invalid_utf8":
        path.write_bytes(b"\xff")
    elif failure == "invalid_json":
        path.write_text("{", encoding="utf-8")
    elif failure == "invalid_root":
        path.write_text("[]", encoding="utf-8")
    else:
        if failure == "missing_field":
            del data["identity_file"]
        elif failure == "invalid_port":
            data["port"] = True
        elif failure == "missing_repair_policy":
            del data["fallback_mode"]
        else:
            data["fallback_mode"] = "env"
        path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(AuthError) as error:
        load_auth_profile_for_target(spec)
    assert error.value.code == (
        "auth_profile_unreadable" if failure in ("unreadable", "invalid_utf8") else "invalid_auth_profile"
    )
    assert error.value.details == {"auth_id": auth_id, "path": str(path)}


@pytest.mark.tier0
def test_dangling_auth_ref_cannot_select_endpoint_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTE_DEV_AUTH_DIR", str(tmp_path / "ssh"))
    endpoint = TargetSpec("build.example", 2222, "tester")
    auth_id = compute_auth_id(endpoint.host, endpoint.port, endpoint.user)
    profile = AuthProfile(auth_id, endpoint.host, endpoint.port, endpoint.user, str(tmp_path / "identity"), "b" * 64)
    save_auth_profile(profile)
    assert load_auth_profile_for_target(endpoint) == profile
    with pytest.raises(AuthError) as error:
        load_auth_profile_for_target(replace(endpoint, auth_ref="missing-registered-key"))
    assert error.value.code == "auth_profile_not_found"
    assert error.value.details["auth_id"] == "missing-registered-key"


@pytest.mark.tier0
@pytest.mark.skipif(shutil.which("ssh") is None, reason="requires native OpenSSH client")
def test_invalid_ssh_directive_in_include_reports_exact_source_line(tmp_path):
    root = tmp_path / "config"
    child = tmp_path / "build.conf"
    root.write_text(f'Include "{tmp_path}/*.conf"\n', encoding="utf-8")
    child.write_text('Host build\n  HostName build.example\n  IdentityFile "unterminated\n', encoding="utf-8")
    with pytest.raises(RemoteError) as error:
        resolve_ssh_config("build", ssh_config_path=root)
    assert error.value.code == "ssh_config_invalid"
    assert f"{child} line 3" in str(error.value) or f"{child}: line 3" in str(error.value)


@pytest.mark.tier0
@pytest.mark.skipif(shutil.which("ssh") is None, reason="requires native OpenSSH client")
def test_ssh_open_errors_distinguish_optional_globs_from_explicit_paths(tmp_path, monkeypatch):
    root = tmp_path / "config"
    root.write_text(
        f'Include "{tmp_path}/optional-*.conf" "{tmp_path}/missing.conf"\n'
        "Host build\n  HostName build.example\n", encoding="utf-8",
    )
    assert resolve_ssh_config("build", ssh_config_path=root)[0]["hostname"] == "build.example"
    child = tmp_path / "unreadable.conf"
    child.mkdir()
    for selected in (child, tmp_path / "missing"):
        with pytest.raises(RemoteError) as error:
            resolve_ssh_config("build", ssh_config_path=selected)
        assert error.value.code == "ssh_config_unreadable"
        assert error.value.details["path"] == str(selected)
    monkeypatch.setenv("MINDIE_SSH_CONFIG", str(child))
    with pytest.raises(RemoteError) as error:
        resolve_ssh_config("build")
    assert error.value.details["path"] == str(child)


@pytest.mark.tier0
@pytest.mark.parametrize("bad_row", [[], {"size": 3}, {"endpoint_key": "endpoint", "path": "/wrong-path"}])
def test_ledger_update_preserves_corrupt_row_and_names_key(tmp_path, bad_row):
    good = ReadLedgerEntry("endpoint", "/workspace/config", 3, 7, 11, None, time.time())
    record_read_entry(good, state_dir=tmp_path)
    ledger = tmp_path / "read_ledger.json"
    doc = json.loads(ledger.read_text(encoding="utf-8"))
    key, = doc["entries"]
    doc["entries"][key] = bad_row
    ledger.write_text(json.dumps(doc), encoding="utf-8")
    original = ledger.read_bytes()

    with pytest.raises(StateCorruptError) as error:
        load_read_ledger(state_dir=tmp_path)
    assert repr(key) in str(error.value)
    with pytest.raises(StateCorruptError):
        record_read_entry(replace(good, path="/workspace/other"), state_dir=tmp_path)
    assert ledger.read_bytes() == original


@pytest.mark.tier0
@pytest.mark.parametrize("failure", ["missing_jobs", "missing_target", "invalid_state", "inconsistent_endpoint"])
def test_job_index_rejects_invalid_document_or_row_without_rewrite(tmp_path, failure):
    endpoint = TargetSpec("192.0.2.5", 2222, "tester")
    job = RemoteJobState("job-a", endpoint_key_for_target(endpoint), JobLifecycleState.RUNNING)
    assert load_jobs_index(state_dir=tmp_path) == {}
    upsert_job_state(job, target=endpoint, state_dir=tmp_path)
    index = tmp_path / "jobs_index.json"
    doc = json.loads(index.read_text(encoding="utf-8"))
    if failure == "missing_jobs":
        del doc["jobs"]
        invalid = "jobs"
    else:
        row = doc["jobs"]["job-a"]
        if failure == "missing_target":
            del row["target_key"]
        elif failure == "invalid_state":
            row["state"] = "lost"
        else:
            row["endpoint"]["host"] = "192.0.2.6"
        invalid = "state" if failure == "invalid_state" else "target_key"
    index.write_text(json.dumps(doc), encoding="utf-8")
    original = index.read_bytes()
    with pytest.raises(StateCorruptError) as error:
        upsert_job_state(replace(job, job_id="job-b"), target=endpoint, state_dir=tmp_path)
    assert invalid in str(error.value)
    if failure != "missing_jobs":
        assert "job-a" in str(error.value)
    assert index.read_bytes() == original


def _assert_subtree_enumeration_error(root):
    denied = root / "unavailable"
    assert not os.access(denied, os.R_OK)
    with pytest.raises(rpc_worker.WorkerOpError) as error:
        rpc_worker._op_ls({"path": str(root), "max_depth": 2}, rpc_worker.InflightToken(1))
    assert error.value.code == "ls_failed" and error.value.details["path"] == str(denied)
    result, _ = rpc_worker._op_glob({"path": str(root), "pattern": "*.txt"}, rpc_worker.InflightToken(2))
    assert [entry["rel_path"] for entry in result["matches"]] == ["visible.txt"]
    assert result["incomplete"] is True
    failure, = result["coverage_errors"]
    assert (failure["path"], failure["operation"]) == (str(denied), "scandir")
    with pytest.raises(rpc_worker.WorkerOpError) as error:
        rpc_worker._op_glob(
            {"path": str(denied), "pattern": "*", "respect_gitignore": False}, rpc_worker.InflightToken(3),
        )
    assert error.value.code == "glob_root_unavailable" and error.value.details["path"] == str(denied)


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="The RPC worker uses POSIX file locking")
def test_ls_and_glob_report_subtree_enumeration_error(tmp_path):
    denied = tmp_path / "unavailable"
    denied.mkdir()
    (tmp_path / "visible.txt").write_text("visible", encoding="utf-8")
    denied.chmod(0o100)
    try:
        if not os.access(denied, os.R_OK):
            _assert_subtree_enumeration_error(tmp_path)
            return
        if sys.platform != "linux":
            pytest.skip("The test account bypasses directory permissions")
        # Farm workers run as root. Keep ownership of the test tree but drop the
        # capabilities that bypass mode bits in a child process.
        script = """
import ctypes
import sys
from pathlib import Path
from tests.remote.test_remote_transport import _assert_subtree_enumeration_error

# Linux capabilities v3 header (version and pid), followed by two data words.
header = (ctypes.c_uint32 * 2)(0x20080522, 0)
data = (ctypes.c_uint32 * 6)()
libc = ctypes.CDLL(None, use_errno=True)
assert libc.capset(header, data) == 0, ctypes.get_errno()
_assert_subtree_enumeration_error(Path(sys.argv[1]))
"""
        result = run_owned(ProcessSpec(
            argv=(sys.executable, "-B", "-c", script, str(tmp_path)),
            cwd=Path(__file__).resolve().parents[2],
            deadline=Deadline.from_timeout(5),
        ))
        assert result.exit_code == 0, result.stderr.decode(errors="replace")
    finally:
        denied.chmod(0o700)


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX symlinks and the RPC worker")
def test_glob_marks_dangling_internal_symlink_and_prunes_external_target(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (root / "external.txt").symlink_to(outside)
    link = root / "missing.txt"
    link.symlink_to(root / "nonexistent")
    result, _ = rpc_worker._op_glob({"path": str(root), "pattern": "*.txt"}, rpc_worker.InflightToken(1))
    assert result["total_matched"] == 0 and result["incomplete"] is True
    error, = result["coverage_errors"]
    assert (error["path"], error["operation"]) == (str(link), "stat_target")


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="The RPC worker uses POSIX file locking")
def test_glob_fails_when_gitignore_cannot_be_read(tmp_path):
    ignore = tmp_path / ".gitignore"
    ignore.mkdir()
    (tmp_path / "test.txt").write_text("candidate", encoding="utf-8")
    with pytest.raises(rpc_worker.WorkerOpError) as error:
        rpc_worker._op_glob({"path": str(tmp_path), "pattern": "*.txt"}, rpc_worker.InflightToken(1))
    assert error.value.code == "gitignore_read_failed" and error.value.details["path"] == str(ignore)


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="The RPC worker uses POSIX file locking")
def test_grep_uses_bounded_python_regex_when_ripgrep_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("needle 3\n", encoding="utf-8")
    (tmp_path / "binary.txt").write_bytes(b"needle 4\n\x00")
    (tmp_path / "code.txt").write_text("before\nneedle 1\nafter\nneedle 2\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "doc.txt").write_text("needle 5\n", encoding="utf-8")
    (tmp_path / "alias").symlink_to(tmp_path / "nested", target_is_directory=True)

    options = {"path": str(tmp_path), "pattern": r"needle [0-9]"}
    content, _ = rpc_worker._op_grep({**options, "context_lines": 1}, rpc_worker.InflightToken(1))
    assert content["engine"] == "python_re"
    assert content["total_matches"] == 3
    assert [(item["rel_path"], item["line_number"]) for item in content["matches"]] == [
        ("code.txt", 2), ("code.txt", 4), ("nested/doc.txt", 1),
    ]
    first = content["matches"][0]
    assert first["before"] == [{"line_number": 1, "text": "before"}]
    assert first["after"] == [{"line_number": 3, "text": "after"}]

    files, _ = rpc_worker._op_grep({**options, "output_mode": "files"}, rpc_worker.InflightToken(2))
    assert files["files"] == ["code.txt", "nested/doc.txt"]
    assert files["total_matches"] == 2

    counts, _ = rpc_worker._op_grep(
        {**options, "output_mode": "count", "limit": 1, "offset": 1}, rpc_worker.InflightToken(3),
    )
    assert counts["counts"] == [{"rel_path": "nested/doc.txt", "count": 1}]
    assert counts["total_matches"] == 3
    assert counts["truncated"] is False


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="The RPC worker uses POSIX file locking")
@pytest.mark.parametrize("operation", ["ls", "glob"])
def test_ls_and_glob_surface_entries_removed_between_enumeration_and_stat(tmp_path, operation):
    missing = tmp_path / "removed.txt"
    missing.write_text("initial contents", encoding="utf-8")

    # Remove the real directory entry immediately before its first native stat call.
    def remove_before_stat(frame, event, function):
        if event != "c_call" or function.__name__ != "stat":
            return
        entry = getattr(function, "__self__", None)
        if isinstance(entry, os.DirEntry) and entry.path == str(missing):
            missing.unlink()

    params = {"path": str(tmp_path), "pattern": "*"}
    token = rpc_worker.InflightToken(1)
    previous = sys.getprofile()
    try:
        sys.setprofile(remove_before_stat)
        if operation == "ls":
            with pytest.raises(rpc_worker.WorkerOpError) as error:
                rpc_worker._op_ls(params, token)
            assert error.value.code == "ls_failed" and error.value.details["path"] == str(missing)
        else:
            partial, _ = rpc_worker._op_glob(params, token)
            assert partial["incomplete"] is True and partial["total_matched"] == 0
            failure, = partial["coverage_errors"]
            assert (failure["path"], failure["operation"]) == (str(missing), "lstat")
    finally:
        sys.setprofile(previous)
    assert not missing.exists()


@pytest.mark.tier1
def test_v01_legacy_auth_profile_loads_cleanly_after_host_migrate(tmp_path, monkeypatch):
    """#447: v0.1 schema_version=1 SSH auth profiles normalize cleanly after `host migrate`, while corrupt profiles fail closed."""
    from mindie_agent.coord.machines import migrate_legacy_endpoints
    from mindie_agent.remote.auth import auth_status
    from mindie_agent.remote.target import resolve_target

    cfg_home = tmp_path / "cfg"
    ssh_dir = cfg_home / "ssh"
    profiles_dir = ssh_dir / "profiles"
    profiles_dir.mkdir(parents=True)
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("REMOTE_DEV_AUTH_DIR", str(ssh_dir))

    key_file = ssh_dir / "id_ed25519"
    key_pub = ssh_dir / "id_ed25519.pub"
    key_file.write_text("PRIVATE-KEY-PLACEHOLDER\n", encoding="utf-8")
    key_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey user@host\n", encoding="utf-8")
    expected_sha = compute_identity_sha256(key_file)

    auth_ref = compute_auth_id("203.0.113.48", 33491, "root")
    v01_profile = {
        "schema_version": 1,
        "auth_ref": auth_ref,
        "target": {"host": "203.0.113.48", "port": 33491, "user": "root"},
        "auth_method": "publickey",
        "identity_file": str(key_file),
        "known_hosts_file": None,
        "credential_ref": f"file:{ssh_dir}/credentials.json#{auth_ref}",
        "revision": "b9ab1234567890abcdef1234567890ab",
        "bootstrap": {
            "status": "completed",
            "installation": "completed",
            "key_verified": True,
            "exit_code": 0,
            "verification": "completed",
        },
    }
    # Write with UTF-8 BOM + CRLF to also verify Windows v0.1 profiles
    (profiles_dir / f"{auth_ref}.json").write_bytes(
        b"\xef\xbb\xbf" + (json.dumps(v01_profile, indent=2) + "\r\n").encode("utf-8")
    )

    # 1. Migrate legacy v0.1 endpoints.json -> mindie-machines/2 machines.json
    endpoints_path = cfg_home / "endpoints.json"
    endpoints_path.write_text(
        json.dumps(
            {
                "default_alias": "a5-upgrade-box",
                "endpoints": {
                    "a5-upgrade-box": {
                        "host": "203.0.113.48",
                        "port": 33491,
                        "user": "root",
                        "auth_ref": auth_ref,
                        "machine_type": "A5",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    mig = migrate_legacy_endpoints(endpoints_path=endpoints_path, config_home=cfg_home)
    assert mig.migrated_aliases == ("a5-upgrade-box",)

    # 2. Resolve migrated target & load its v0.1 auth profile seamlessly
    spec = resolve_target("a5-upgrade-box", machines_path=cfg_home / "machines.json")
    assert spec.auth_ref == auth_ref
    prof = load_auth_profile_for_target(spec)
    assert prof is not None
    assert prof.auth_id == auth_ref
    assert (prof.host, prof.port, prof.user) == ("203.0.113.48", 33491, "root")
    assert prof.identity_file == str(key_file)
    assert prof.identity_sha256 == expected_sha
    assert prof.fallback_mode == "none" and prof.has_stored_secret is False

    # 3. `auth_status()` enumerates v0.1 profiles without crashing
    st_all = auth_status()
    assert st_all["count"] == 1 and st_all["profiles"][0]["auth_id"] == auth_ref

    # 4. Corrupt v0.1 profiles STILL fail closed with invalid_auth_profile
    bad_id = "ssh-deadbeefdeadbeefdeadbeef"
    for bad_doc in (
        {"schema_version": 1, "auth_ref": "ssh-wrongname", "target": {"host": "203.0.113.48", "port": 22, "user": "root"}, "identity_file": str(key_file)},
        {"schema_version": 1, "auth_ref": bad_id, "target": {"host": "203.0.113.48", "port": True, "user": "root"}, "identity_file": str(key_file)},
        {"schema_version": 1, "auth_ref": bad_id, "target": {"host": "203.0.113.48", "port": 22, "user": "root"}, "identity_file": ""},
        {"schema_version": True, "auth_ref": bad_id, "target": {"host": "203.0.113.48", "port": 22, "user": "root"}, "identity_file": str(key_file)},
    ):
        (profiles_dir / f"{bad_id}.json").write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(AuthError) as err:
            load_auth_profile(bad_id)
        assert err.value.code == "invalid_auth_profile"


@pytest.mark.tier0
@pytest.mark.parametrize(("stderr", "code"), [
    ("ssh: Could not resolve hostname sample: Name or service not known", "ssh_name_resolution_failed"),
    ("ssh: connect to host sample port 22: Connection refused", "ssh_connect_refused"),
    ("ssh: connect to host sample port 22: Network is unreachable", "tcp_unreachable"),
])
def test_ssh_preconnect_failure_classes(stderr: str, code: str) -> None:
    decision = classify_connect_failure(
        exit_code=255, stdout_bytes=0, ready_received=False, stderr_text=stderr,
        repair_allowed_flag=True, has_fallback_cred=True,
    )
    assert decision.error_code == code
    assert decision.submission_state is SubmissionState.NOT_SENT and not decision.should_repair
