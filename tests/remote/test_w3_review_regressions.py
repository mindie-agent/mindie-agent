# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for remote/{artifact_stream,rpc_worker}.py."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import pytest
from mindie_agent.core.api import Deadline, SubmissionState
from mindie_agent.remote import artifact_stream as a
from mindie_agent.remote import rpc_worker as w
from mindie_agent.remote.api import RemoteError, TargetSpec
from tests.remote.test_remote_ops import (
    isolated_env as isolated_env,
)
from tests.remote.test_remote_ops import (
    local_worker_pool as local_worker_pool,
)
from tests.remote.test_remote_ops import (
    loopback_ssh as loopback_ssh,
)


def _jline(**kw: object) -> bytes:
    return (json.dumps(kw) + "\n").encode("utf-8")


@pytest.mark.tier1
def test_w3_artifact_stream_deadlines_manifest_and_ack(tmp_path: Path, local_worker_pool, loopback_ssh) -> None:
    # 1. _readline_bounded and _read_exact_bounded honor Deadline on empty & partial OS pipes.
    rd, wr = os.pipe()
    try:
        with os.fdopen(rd, "rb") as fh:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                a._readline_bounded(fh, Deadline.from_timeout(0.03))
            assert time.monotonic() - t0 < 0.5

            os.write(wr, b"partial-no-nl")
            with pytest.raises(TimeoutError):
                a._readline_bounded(fh, Deadline.from_timeout(0.03))

            with pytest.raises(TimeoutError):
                a._read_exact_bounded(fh, 100, Deadline.from_timeout(0.03))
    finally:
        os.close(wr)

    # 2. pull_single_to_bytes rejects get_done ok=False negative ACK.
    payload = b"xy"
    digest = hashlib.sha256(payload).hexdigest()
    wire_fail = (
        _jline(op="file", rel_path=".", size=2)
        + payload
        + _jline(op="file_end", rel_path=".", sha256=digest, bytes=2)
        + _jline(op="get_done", ok=False, count=0)
    )
    stream = a.ArtifactStream(stdin=io.BytesIO(), stdout=io.BytesIO(wire_fail))
    with pytest.raises(RemoteError, match="get_done"):
        stream.pull_single_to_bytes("/jobs/x")

    # Collect the manifest over RPC, pull over SSH, then change the source without changing its size.
    pool, _, workspace = local_worker_pool
    target = TargetSpec("build.example", 22, "tester", root=str(workspace))
    source = workspace / "out.bin"
    source.write_bytes(b"A" * (a.ARTIFACT_FAST_MAX_BYTES + 1))
    manifest = a.artifact_manifest(target, str(source), pool=pool)
    (entry,) = manifest.entries
    assert (entry.rel_path, entry.size, entry.sha256) == (
        ".", source.stat().st_size, hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    dest = tmp_path / "out.bin"
    pulled = a.artifact_pull(target, str(source), dest, overwrite=True, pool=pool)
    assert pulled.transport == "artifact_stream"
    assert pulled.sha256_by_rel == ((".", entry.sha256),)
    assert dest.read_bytes() == source.read_bytes()

    with source.open("r+b") as stream:
        stream.write(b"B")
    dest.unlink()
    with (
        a.ArtifactStream.open_ssh(target) as stream,
        pytest.raises(RemoteError, match="does not match manifest") as mismatch,
    ):
        stream.pull_files(
            str(source), [entry.rel_path], dest, overwrite=True, root=target.root,
            expected_entries={entry.rel_path: entry}, deadline=Deadline.from_timeout(10),
        )
    assert mismatch.value.code == "artifact_sha256_mismatch"
    assert not dest.exists()

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside root")
    link = workspace / "outside-link"
    link.symlink_to(outside)
    with pytest.raises(RemoteError) as escaped:
        a.remote_read_bytes(target, str(link), pool=pool)
    assert escaped.value.code == "path_escape"


    # An unscoped endpoint uses the artifact's parent as the direct-path boundary.
    unscoped = TargetSpec("build.example", 22, "tester")
    with pytest.raises(RemoteError) as manifest_error:
        a.artifact_manifest(unscoped, str(link), pool=pool)
    assert manifest_error.value.code == "path_escape"
    with pytest.raises(RemoteError) as pull_error:
        a.artifact_pull(unscoped, str(link), dest, pool=pool)
    assert pull_error.value.code == "path_escape"
    assert not dest.exists()


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX worker file locks and permissions")
def test_w3_rpc_worker_protocol_cas_cancel_grep_and_patch_regressions(
    tmp_path: Path, isolated_env: Path, local_worker_pool,
) -> None:
    body = b'{"count":1}'
    with pytest.raises(ValueError, match="Truncated"):
        w.decode_frame_payload(w.FLAG_COMPRESSED_ZLIB, zlib.compress(body)[:-1])
    truncated_wire = w.encode_json_frame(w.STREAM_RPC_REQ, 1, {"op": "stat"})[:-1]
    assert w.RpcWorkerServer(io.BytesIO(truncated_wire), io.BytesIO()).serve_forever() == 1

    pool, _, workspace = local_worker_pool
    target = TargetSpec("build.example", 22, "tester", root=str(workspace))
    conn = pool.acquire(target, deadline=Deadline.from_timeout(10))
    missing = workspace / "nonexistent.txt"
    response = conn.call("write", {
        "path": str(missing), "content": "after", "expected_sha256": hashlib.sha256(b"prior").hexdigest(),
    })
    assert not response.ok and response.error_code == "concurrent_modification_conflict"
    assert not missing.exists()

    locked = workspace / "locked.txt"
    locked.write_text("before", encoding="utf-8")
    lock_mgr = w.BucketLockManager(isolated_env / "locks")
    with lock_mgr.lock_paths([str(locked)]), concurrent.futures.ThreadPoolExecutor(max_workers=1) as threads:
        request = threads.submit(
            conn.call, "write", {"path": str(locked), "content": "after"},
            deadline=Deadline.from_timeout(3.0),
        )
        retry = Deadline.from_timeout(1.0)
        while retry.remaining_s() > 0:
            with conn._state_lock:
                pending = tuple(conn._pending)
            if pending:
                break
            time.sleep(0.005)
        assert len(pending) == 1
        while not request.done() and retry.remaining_s() > 0:
            conn.send_cancel(pending[0])
            time.sleep(0.01)
        cancelled = request.result(timeout=3)
        assert not cancelled.ok and cancelled.error_code == "cancelled"
        assert cancelled.submission_state is SubmissionState.NOT_SENT
    assert locked.read_text(encoding="utf-8") == "before"

    grep = conn.call("grep", {"path": str(missing), "pattern": "hello"})
    assert not grep.ok and grep.error_code == "grep_root_unavailable"

    large = workspace / "large.bin"
    large.write_bytes(b"X" * 100)
    bounded = conn.call("read_bytes", {"path": str(large), "max_bytes": 10})
    assert not bounded.ok and bounded.error_code == "read_bytes_limit_exceeded"
    if sys.platform == "linux":
        # procfs reports zero st_size, but read() returns the worker's argv.
        virtual = Path("/proc/self/cmdline")
        assert virtual.stat().st_size == 0
        bounded = conn.call("read_bytes", {"path": str(virtual), "max_bytes": 10})
        assert not bounded.ok and bounded.error_code == "read_bytes_limit_exceeded"
        assert bounded.error_details == {"size": 11, "max_bytes": 10}

    src_bin = workspace / "raw.bin"
    src_bin.write_bytes(b"\xff\x01\xfe\x00")
    src_bin.chmod(0o444)
    patch_text = "diff --git a/raw.bin b/moved.bin\nsimilarity index 100%\nrename from raw.bin\nrename to moved.bin\n"
    renamed = conn.call("apply_patch", {"cwd": str(workspace), "patch": patch_text})
    assert renamed.ok, renamed.error_message
    moved = workspace / "moved.bin"
    assert moved.read_bytes() == b"\xff\x01\xfe\x00"
    assert moved.stat().st_mode & 0o777 == 0o444
    assert not src_bin.exists()

    # The second write cannot create a temp file in a regular file, even for privileged CI users.
    patch_text = (
        "*** Begin Patch\n*** Add File: first.txt\n+1\n"
        "*** Add File: first.txt/second.txt\n+2\n*** End Patch"
    )
    rejected = conn.call("apply_patch", {"cwd": str(workspace), "patch": patch_text})
    assert not rejected.ok and rejected.error_code == "patch_commit_failed_rolled_back"
    assert rejected.submission_state is SubmissionState.NOT_SENT
    assert rejected.error_details["rolled_back"] is True
    assert "rolled back 1 paths" in rejected.error_message
    assert not (workspace / "first.txt").exists()
    assert moved.read_bytes() == b"\xff\x01\xfe\x00"


@pytest.mark.tier1
def test_w2_patrol_001_machines_v2_schema_and_container_resolution(tmp_path: Path) -> None:
    """W2-PATROL-001: remote.target resolves canonical mindie-machines/2, legacy keys, and containers map."""
    from mindie_agent.coord.api import ContainerBinding, MachineRecord
    from mindie_agent.coord.machines import load_machines, upsert_machine
    from mindie_agent.remote.api import ContainerMode
    from mindie_agent.remote.target import (
        clear_caches,
        resolve_target,
        update_machine_entry,
    )

    clear_caches()
    mpath = tmp_path / "machines.json"
    full_cid = "a" * 64
    upsert_machine(
        MachineRecord(
            alias="a3-canon",
            ssh_host="192.0.2.10",
            ssh_port=2222,
            ssh_user="ascend",
            auth_ref="ssh-key:default",
            machine_type="A3",
            container=ContainerBinding(
                mode="docker_exec",
                name="vllm_ctr",
                image="vllm-ascend:test",
                python="/opt/venv/bin/python",
                container_id="deadbeef1234",  # 12-hex Docker short ID
            ),
        ),
        path=mpath,
    )
    spec = resolve_target("a3-canon", machines_path=mpath)
    assert spec.host == "192.0.2.10"
    assert spec.port == 2222
    assert spec.user == "ascend"
    assert spec.container_mode is ContainerMode.DOCKER_EXEC
    assert spec.container_name == "vllm_ctr"
    assert spec.container_id is None  # Short ID defers 64-hex pinning to ssh_pool docker inspect
    assert spec.default_python == "/opt/venv/bin/python"

    # -host forces host execution; pinned 64-hex container_id is preserved
    spec_host = resolve_target("a3-canon-host", machines_path=mpath)
    assert spec_host.container_mode is ContainerMode.NONE
    assert spec_host.container_name is None

    # Canonical Docker pinning and named containers, plus rejected legacy bindings.
    mpath2 = tmp_path / "machines_mixed.json"
    mpath2.write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "machines": {
                    "pinned-a3": {
                        "ssh_host": "192.0.2.11",
                        "ssh_port": 2201,
                        "ssh_user": "root",
                        "container": {
                            "mode": "docker_exec",
                            "name": "ctr64",
                            "container_id": full_cid,
                        },
                        "containers": {
                            "sidecar-ctr": {
                                "mode": "docker_exec",
                                "name": "exp_sidecar",
                                "python": "/usr/local/bin/python3",
                            }
                        },
                    },
                    "legacy-a2": {
                        "host": "192.0.2.12",
                        "port": 2202,
                        "user": "tester",
                        "container": {"mode": "docker_exec", "name": "old_ctr", "id": full_cid},
                    },
                    "legacy-flat": {
                        "ssh_host": "192.0.2.14",
                        "ssh_port": 22,
                        "ssh_user": "tester",
                        "container_mode": "docker_exec",
                        "container_name": "old_ctr",
                    },
                    "bad-cid": {
                        "ssh_host": "192.0.2.13",
                        "ssh_port": 22,
                        "ssh_user": "root",
                        "container": {"mode": "docker_exec", "name": "c", "container_id": "not-hex!"},
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    clear_caches()
    sp_pin = resolve_target("pinned-a3", machines_path=mpath2)
    assert sp_pin.container_id == full_cid and sp_pin.container_name == "ctr64"

    sp_map = resolve_target("pinned-a3/sidecar-ctr", machines_path=mpath2)
    assert sp_map.container_mode is ContainerMode.DOCKER_EXEC
    assert sp_map.container_name == "exp_sidecar"
    assert sp_map.default_python == "/usr/local/bin/python3"
    assert resolve_target("pinned-a3-host/sidecar-ctr", machines_path=mpath2) == sp_map
    assert resolve_target("pinned-a3-host/other", machines_path=mpath2).container_name == "other"
    assert resolve_target("pinned-a3-host", machines_path=mpath2).container_mode is ContainerMode.NONE

    sp_bare_ctr = resolve_target("sidecar-ctr", machines_path=mpath2)
    assert sp_bare_ctr.host == "192.0.2.11" and sp_bare_ctr.container_name == "exp_sidecar"

    for alias in ("legacy-a2", "legacy-flat"):
        with pytest.raises(RemoteError) as legacy:
            resolve_target(alias, machines_path=mpath2)
        assert legacy.value.code == "legacy_container_binding"
        assert "host migrate" in str(legacy.value)

    with pytest.raises(RemoteError) as bad_exc:
        resolve_target("bad-cid", machines_path=mpath2)
    assert bad_exc.value.code == "invalid_container_id"

    # update_machine_entry writes canonical schema_version readable by coord.machines.load_machines
    mpath3 = tmp_path / "machines_from_remote.json"
    update_machine_entry(
        "auth-added",
        {"ssh_host": "192.0.2.14", "ssh_port": 22, "ssh_user": "ascend"},
        set_default=True,
        machines_path=mpath3,
    )
    reg = load_machines(path=mpath3)
    assert reg.get("auth-added") is not None
    assert reg.get("auth-added").ssh_host == "192.0.2.14"  # type: ignore[union-attr]
