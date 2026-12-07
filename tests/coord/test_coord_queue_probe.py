# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for coord machines, identity, npu_smi_parser, fleet_probe, host_queue, and continuation."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shlex
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import (
    DEFAULT_HOST_STATE_DIR,
    HOST_QUEUE_PROTOCOL_VERSION,
    HOST_QUEUE_SCHEMA_VERSION,
    MACHINES_SCHEMA_VERSION,
    SERVICE_PORT_MAX,
    SERVICE_PORT_MIN,
    ContainerBinding,
    HardwareSummary,
    LeaseRequest,
    MachineRecord,
    MountSpec,
    ProcessAnchor,
)
from mindie_agent.coord.continuation import (
    build_native_ssh_cmd,
    lazy_cleanup_stale_files,
    project_continuation,
    record_coord_event,
)
from mindie_agent.coord.fleet_probe import (
    FLEET_PROBE_SCRIPT,
    parse_fleet_probe_output,
    probe_hosts,
    recommend_capacity,
)
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
    build_lease_attachment,
    build_subreaper_exit_hook,
    build_subreaper_start_spec,
    load_host_queue_payload,
    remote_script_path,
    validate_user_env,
)
from mindie_agent.coord.identity import (
    default_container_name,
    normalize_owner_slug,
    resolve_identity,
    resolve_owner,
)
from mindie_agent.coord.lease_index import LeaseIndexEntry
from mindie_agent.coord.lease_manager import RemoteManagedJobBridge
from mindie_agent.coord.machines import (
    MachinesRegistryError,
    expand_host_aliases,
    load_machines,
    machine_to_target_spec,
    remove_machine,
    set_container_binding,
    upsert_machine,
)
from mindie_agent.coord.npu_smi_parser import (
    HbmFallbackSample,
    parse_df_mounts,
    parse_npu_smi,
    parse_proc_npu_section,
    summarize_hardware,
)
from mindie_agent.core.api import (
    Deadline,
    ProcessSpec,
    SpawnSpec,
    register_diagnostic_sink,
    run_owned,
    spawn_owned,
)
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote.api import (
    ContainerMode as RemoteContainerMode,
)
from mindie_agent.remote.api import (
    LeaseAttachment,
    SubreaperExitHook,
    SubreaperStartSpec,
)
from mindie_agent.remote.subreaper_daemon import (
    check_listening_ports_from_proc,
    get_boot_id,
    read_proc_stat,
)
from tests.coord.test_coord_gang_container import write_queue_probe_commands

if sys.platform != "win32":
    import fcntl

# ---------------------------------------------------------------------------
# Realistic Golden Captures across all 4 Ascend Chip Families
# ---------------------------------------------------------------------------
SAMPLE_A2_NPU_SMI = """
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.0                   Version: 23.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 92.5        42                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           3284 / 15143      2850 / 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 105.0       48                0    / 0             |
| 0                         | 0000:81:00.0  | 0           3284 / 15143      4096 / 65536         |
+===========================+===============+====================================================+
| 2     910B3               | Warning       | 175.0       86                0    / 0             |
| 0                         | 0000:41:00.0  | 85          4100 / 15143      32000/ 65536         |
+===========================+===============+====================================================+
| 3     910B3               | OK            | 91.0        41                0    / 0             |
| 0                         | 0000:01:00.0  | 0           1024 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 2       0                 | 54321         | vllm-worker              | 30000                   |
+===========================+===============+====================================================+
"""

SAMPLE_A2_IDLE_4_CARDS = """
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.0                   Version: 23.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:81:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 2     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:41:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 3     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:01:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""

SAMPLE_A3_DUAL_DIE_16 = (
    """
+------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc3                 Version: 24.1.rc3                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
"""
    + "".join(
        f"| {nid:<5d} 910_9391            | OK            | 185.2       45                0    / 0             |\n"
        f"| 0     {nid * 2:<19d} | 0000:9{nid:X}:00.0  | {12 if nid == 1 else 0:<11d} 0    / 0          {12000 if nid == 1 else 3100:<5d}/ 65536         |\n"
        f"| 1     {nid * 2 + 1:<19d} | 0000:9{nid:X}:00.1  | 0           0    / 0          3100 / 65536         |\n"
        f"+===========================+===============+====================================================+\n"
        for nid in range(8)
    )
    + """
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 1       0                 | 88001         | python3                  | 10240                   |
+===========================+===============+====================================================+
"""
)

SAMPLE_A5_26_2 = """
+------------------------------------------------------------------------------------------------+
| npu-smi 26.2.0                   Version: 26.2.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)                                |
| Bus-Id                    | AICore(%)     | HBM-Usage(MB)                                      |
+===========================+===============+====================================================+
| 0     Ascend950DT         | OK            | 112.4       41                                     |
| 0000:C1:00.0              | 0             | 4812 / 131072                                      |
+===========================+===============+====================================================+
| 1     Ascend950DT         | OK            | 240.0       82                                     |
| 0000:C2:00.0              | 65            | 42000 / 131072                                     |
+===========================+===============+====================================================+
| NPU   PID                 | Process name  | Process memory(MB)                                 |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
| 1     77100               | mindie-llm    | 36000                                              |
+===========================+===============+====================================================+
"""

SAMPLE_310P = """
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.0                   Version: 23.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)                       |
+===========================+===============+====================================================+
| 0     310P3               | OK            | 21.5        39                0    / 0             |
| 0                         | 0000:3B:00.0  | 0           1024 / 21527                         |
+===========================+===============+====================================================+
| 1     310P3               | OK            | 45.0        55                0    / 0             |
| 0                         | 0000:3C:00.0  | 10          6000 / 21527                         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""


# ---------------------------------------------------------------------------
# 1. HostQueue Remote Engine Tests (Real SQLite + CLI + Size Invariant)
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_host_queue_payload_archives_canonical_sources() -> None:
    payload = load_host_queue_payload()
    assert len(payload.source_bytes) <= 96 * 1024
    assert payload.sha256 == hashlib.sha256(payload.source_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(payload.source_bytes)) as bundle:
        assert bundle.testzip() is None
        for name in ("host_queue_remote", "npu_smi_parser", "python_selector"):
            entry = f"mindie_agent/coord/{name}.py"
            assert bundle.read(entry) == (Path(__file__).resolve().parents[2] / entry).read_bytes()


def test_host_queue_5table_ddl_and_status_zero_write_lock(tmp_path: Path) -> None:
    """Verify 5-table DDL (user_version=1, protocol=2) and PRAGMA query_only=ON status."""
    sdir = tmp_path / "hq-v2"
    db_path = sdir / "queue.sqlite3"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("2\n", encoding="utf-8")

    # Status before initialization MUST NOT create DB or state_dir.
    res0 = hqr.handle_request(
        {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir)},
        protected_regular_path=str(prot_file),
    )
    assert res0["ok"] is True
    assert res0["initialized"] is False
    assert not db_path.exists()
    assert not sdir.exists()

    # Protocol version < 2 rejected before DB creation.
    bad_pv = hqr.handle_request(
        {"protocol_version": 1, "action": "submit-acquire", "host_state_dir": str(sdir)},
        protected_regular_path=str(prot_file),
    )
    assert bad_pv["ok"] is False
    assert bad_pv["error_code"] == "protocol_version_unsupported"
    assert not db_path.exists()

    # Cold 1-RTT submit-acquire with expected_epoch="auto".
    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "owner": "alice",
            "mode": "exclusive",
            "requested_count": 2,
            "service_port_count": 2,
            "expected_epoch": "auto",
        },
        now=1000.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[30000],
        protected_regular_path=str(prot_file),
    )
    assert acq["ok"] is True
    assert acq["lease"]["state"] == "active"
    assert acq["lease"]["fence_token"] == 1
    assert acq["lease"]["allowed_phy_ids"] == [0, 1]
    assert acq["lease"]["service_ports"] == [30001, 30002]
    assert all(SERVICE_PORT_MIN <= p <= SERVICE_PORT_MAX for p in acq["lease"]["service_ports"])

    # Verify exact 5 tables + user_version=1 + protocol_version=2.
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert tables == {"meta", "leases", "ports", "compile_slots", "events"}
        assert conn.execute("PRAGMA user_version").fetchone()[0] == HOST_QUEUE_SCHEMA_VERSION
        meta_row = conn.execute("SELECT min_protocol_version, next_fence FROM meta WHERE id=1").fetchone()
        assert meta_row == (HOST_QUEUE_PROTOCOL_VERSION, 2)
    finally:
        conn.close()

    # Hold a BEGIN IMMEDIATE write transaction on a second connection and verify `status`
    # succeeds concurrently with zero write lock (PRAGMA query_only=ON + BEGIN DEFERRED).
    writer = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE;")
        st = hqr.handle_request(
            {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir)},
            protected_regular_path=str(prot_file),
        )
        assert st["ok"] is True
        assert st["initialized"] is True
        assert len(st["leases"]) == 1
        assert len(st["ports"]) == 2
        writer.execute("ROLLBACK;")
    finally:
        writer.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_host_queue_status_uses_read_only_sqlite_uri(tmp_path: Path) -> None:
    state_dir = tmp_path / "read-only"
    db_path = state_dir / "queue#status%.sqlite3"
    request = {"protocol_version": 2, "host_state_dir": str(state_dir), "db_path": str(db_path)}
    acquired = hqr.handle_request(
        {**request, "action": "submit-acquire", "lease_id": "lease-readonly", "requested_count": 1},
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
    )
    assert acquired["lease"]["state"] == "active"
    # A read-only WAL directory requires pre-existing sidecars. Exercise a sidecar-free snapshot.
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)

    before = db_path.read_bytes()
    db_path.chmod(0o444)
    state_dir.chmod(0o555)
    try:
        status = hqr.handle_request({**request, "action": "status", "lease_id": "lease-readonly"})
        assert status["initialized"] is True
        assert status["coordination_epoch"] == acquired["coordination_epoch"]
        assert status["leases"] == [{**acquired["lease"], "ttl_elapsed": False}]
        assert db_path.read_bytes() == before
        assert set(state_dir.iterdir()) == {db_path, state_dir / "scripts"}

        missing = state_dir / "missing.sqlite3"
        assert hqr.handle_request({**request, "action": "status", "db_path": str(missing)})["initialized"] is False
        assert set(state_dir.iterdir()) == {db_path, state_dir / "scripts"}
    finally:
        state_dir.chmod(0o755)
        db_path.chmod(0o644)

    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA user_version=99")
    assert hqr.handle_request({**request, "action": "status"}) == {
        "ok": False, "error_code": "schema_version_mismatch", "user_version": 99,
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sticky-bit permissions")
def test_host_queue_non_sticky_and_protected_regular_self_check(tmp_path: Path) -> None:
    """Verify non-sticky dir creation (S_ISVTX==0) and sticky protected_regular fail-fast."""
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("2\n", encoding="utf-8")

    # Fresh directory created with S_ISVTX == 0.
    fresh_dir = tmp_path / "coord-parent" / "v2"
    umask_val = hqr.ensure_non_sticky_state_dir(
        str(fresh_dir), protected_regular_path=str(prot_file)
    )
    assert umask_val == 0o000
    assert (os.stat(fresh_dir).st_mode & stat.S_ISVTX) == 0

    # Sticky world-writable directory with strip_sticky=False MUST raise HostStateDirError.
    sticky_dir = tmp_path / "sticky-trap"
    sticky_dir.mkdir(mode=0o777)
    os.chmod(sticky_dir, 0o1777)
    assert bool(os.stat(sticky_dir).st_mode & stat.S_ISVTX)
    with pytest.raises(hqr.HostStateDirError) as exc_info:
        hqr.ensure_non_sticky_state_dir(
            str(sticky_dir),
            protected_regular_path=str(prot_file),
            strip_sticky=False,
        )
    assert exc_info.value.error_code == "host_state_dir_sticky_protected_regular"

    # With strip_sticky=True on an owned non-/tmp dir, sticky bit is explicitly stripped.
    hqr.ensure_non_sticky_state_dir(
        str(sticky_dir),
        protected_regular_path=str(prot_file),
        strip_sticky=True,
    )
    assert (os.stat(sticky_dir).st_mode & stat.S_ISVTX) == 0

    # /tmp itself cannot be stripped -> fails fast when passed directly as state_dir.
    if os.path.exists("/tmp") and bool(os.stat("/tmp").st_mode & stat.S_ISVTX):
        with pytest.raises(hqr.HostStateDirError) as tmp_exc:
            hqr.ensure_non_sticky_state_dir("/tmp", protected_regular_path=str(prot_file))
        assert tmp_exc.value.error_code == "host_state_dir_sticky_protected_regular"


def test_host_queue_aging_boost_and_easy_backfilling(tmp_path: Path) -> None:
    """Verify 120s aging boost (+1 priority/120s) and Easy Backfilling without starving head."""
    sdir = tmp_path / "hq-sched"
    prot = tmp_path / "prot"
    prot.write_text("0\n", encoding="utf-8")

    # T=1000: Job A takes 2 cards [0,1] for 600s (ends at 1600).
    res_a = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "job-a",
            "owner": "alice",
            "requested_count": 2,
            "estimated_duration_s": 600.0,
            "heartbeat_ttl_s": 1000.0,
        },
        now=1000.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    assert res_a["lease"]["state"] == "active"
    assert res_a["lease"]["allowed_phy_ids"] == [0, 1]
    epoch = res_a["coordination_epoch"]

    # T=1010: Head Job H requests 4 cards -> blocked (shadow time = 1600, reserves [2,3]).
    res_h = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "job-h",
            "owner": "bob",
            "requested_count": 4,
            "estimated_duration_s": 500.0,
            "expected_epoch": epoch,
        },
        now=1010.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    assert res_h["lease"]["state"] == "queued"

    # T=1020: Long Job L requests 2 cards for 900s (ends 1920 > shadow 1600) -> MUST NOT backfill
    # onto reserved [2,3] (protects Head H from starvation).
    res_l = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "job-long",
            "owner": "carol",
            "requested_count": 2,
            "estimated_duration_s": 900.0,
            "expected_epoch": epoch,
        },
        now=1020.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    assert res_l["lease"]["state"] == "queued"

    # T=1030: Short Job S requests 2 cards for 300s (ends 1330 <= shadow 1600) -> Easy Backfills!
    res_s = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "job-short",
            "owner": "dave",
            "requested_count": 2,
            "estimated_duration_s": 300.0,
            "heartbeat_ttl_s": 1000.0,
            "expected_epoch": epoch,
        },
        now=1030.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    assert res_s["lease"]["state"] == "active"
    assert res_s["lease"]["allowed_phy_ids"] == [2, 3]

    # Now test 120s aging boost: queue a low-priority job at T=1040 (prio=0) and a higher-priority
    # job at T=1290 (prio=1). At T=1300, aged prio of older job = 0 + (260 // 120) = 2 > 1!
    hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "aged-low",
            "owner": "eve",
            "requested_count": 2,
            "priority": 0,
            "estimated_duration_s": 100.0,
            "expected_epoch": epoch,
        },
        now=1040.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "lease_id": "fresh-hi",
            "owner": "frank",
            "requested_count": 2,
            "priority": 1,
            "estimated_duration_s": 100.0,
            "expected_epoch": epoch,
        },
        now=1290.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    # Cancel job-h & job-long so head is aged-low vs fresh-hi, then release job-short at T=1300.
    for cid in ("job-h", "job-long"):
        hqr.handle_request(
            {"protocol_version": 2, "action": "release", "host_state_dir": str(sdir), "lease_id": cid, "expected_epoch": epoch},
            now=1295.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[],
            protected_regular_path=str(prot),
        )
    hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "release",
            "host_state_dir": str(sdir),
            "lease_id": "job-short",
            "expected_epoch": epoch,
            "fence_token": res_s["lease"]["fence_token"],
            "quiet": True,
        },
        now=1300.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    # The release transaction already ran scheduling, using the observed hardware.
    hk = hqr.handle_request(
        {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir)}
    )
    states = {lease["lease_id"]: lease["state"] for lease in hk["leases"]}
    assert states["aged-low"] == "active"
    assert states["fresh-hi"] == "queued"


def test_host_queue_shared_hbm_counts_existing_and_same_pass_grants(tmp_path: Path) -> None:
    base = {"protocol_version": 2, "host_state_dir": str(tmp_path / "hq")}
    shared = {"action": "submit-acquire", "mode": "shared", "requested_devices": [0], "per_die_hbm_mb": 48 * 1024}
    for lease_id, now in (("first", 1000.0), ("second", 1001.0)):
        receipt = hqr.handle_request(
            {**base, **shared, "lease_id": lease_id}, now=now, npu_smi_text="", listening_ports=[]
        )
        assert receipt["lease"]["state"] == "queued"
    housekeep = hqr.handle_request(
        {**base, "action": "housekeep"}, now=1002.0, npu_smi_text=SAMPLE_A2_IDLE_4_CARDS, listening_ports=[]
    )
    assert housekeep["activated_leases"] == ["first"]
    third = hqr.handle_request(
        {**base, **shared, "lease_id": "third"}, now=1003.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS, listening_ports=[],
    )
    assert third["lease"]["state"] == "queued"


def test_host_queue_quiet_release_checks_hardware_and_rejects_missing_fence_generation(tmp_path: Path) -> None:
    base = {"protocol_version": 2, "host_state_dir": str(tmp_path / "hq")}
    receipt = hqr.handle_request(
        {**base, "action": "submit-acquire", "lease_id": "busy", "requested_devices": [0]},
        now=1000.0, npu_smi_text=SAMPLE_A2_IDLE_4_CARDS, listening_ports=[],
    )
    assert receipt["lease"]["state"] == "active"
    request = {
        **base, "action": "release", "lease_id": "busy", "quiet": True,
        "expected_epoch": receipt["coordination_epoch"], "fence_token": receipt["lease"]["fence_token"],
    }
    busy = SAMPLE_A2_IDLE_4_CARDS.replace("1200 / 65536", "6000 / 65536", 1)
    receipt = hqr.handle_request(request, now=1001.0, npu_smi_text=busy, listening_ports=[])
    assert receipt["lease"]["state"] == "orphaned_busy"
    absent = hqr.handle_request(
        {**request, "lease_id": "absent"}, now=1002.0, npu_smi_text=SAMPLE_A2_IDLE_4_CARDS, listening_ports=[]
    )
    assert not absent["ok"] and absent["error_code"] == "lease_not_found"


@pytest.mark.tier1
def test_active_and_orphaned_release_require_current_epoch_and_fence(tmp_path: Path) -> None:
    base = {"protocol_version": 2, "host_state_dir": str(tmp_path / "queue")}
    observed = {"npu_smi_text": SAMPLE_A2_IDLE_4_CARDS, "listening_ports": []}
    acquired = hqr.handle_request({
        **base, "action": "submit-acquire", "lease_id": "serving", "requested_devices": [0],
        "service_port_count": 1,
    }, now=1000.0, **observed)
    owner = acquired["lease"]
    assert owner["state"] == "active"
    epoch = acquired["coordination_epoch"]
    fence = owner["fence_token"]
    release = {**base, "action": "release", "lease_id": "serving", "quiet": True}
    status = {**base, "action": "status", "lease_id": "serving"}
    for fields, error in (
        ({"fence_token": fence}, "epoch_mismatch"),
        ({"expected_epoch": epoch}, "fence_mismatch"),
        ({"expected_epoch": epoch, "fence_token": 0}, "fence_mismatch"),
        ({"expected_epoch": epoch, "fence_token": fence + 1}, "fence_mismatch"),
    ):
        denied = hqr.handle_request({**release, **fields}, now=1001.0, **observed)
        assert denied["ok"] is False and denied["error_code"] == error
        persisted = hqr.handle_request(status, now=1001.0)
        assert persisted["leases"] == [{**owner, "ttl_elapsed": False}]
        assert [item["port"] for item in persisted["ports"]] == owner["service_ports"]

    queued = hqr.handle_request({
        **base, "action": "submit-acquire", "lease_id": "waiting", "requested_devices": [0],
    }, now=1002.0, **observed)
    assert queued["lease"]["state"] == "queued"
    cancelled = hqr.handle_request({
        **release, "lease_id": "waiting", "expected_epoch": epoch,
    }, now=1003.0, **observed)
    assert cancelled["lease"]["reason"] == "cancelled_queued"

    held = hqr.handle_request({
        **release, "expected_epoch": epoch, "fence_token": fence,
    }, now=1004.0, npu_smi_text=SAMPLE_A2_IDLE_4_CARDS, listening_ports=owner["service_ports"])
    assert held["lease"]["state"] == "orphaned_busy"
    denied = hqr.handle_request({**release, "expected_epoch": epoch}, now=1005.0, **observed)
    assert denied["error_code"] == "fence_mismatch"
    assert hqr.handle_request(status, now=1005.0)["leases"] == [{**held["lease"], "ttl_elapsed": False}]
    reclaimed = hqr.handle_request({
        **release, "action": "reclaim", "expected_epoch": epoch, "force": True,
    }, now=1006.0, **observed)
    assert reclaimed["lease"]["reason"] == "reclaim_force"
    assert hqr.handle_request(status)["ports"] == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock anchor")
def test_host_queue_orphaned_busy_port_reclaim_anchor_and_reclaim_force(tmp_path: Path) -> None:
    """Verify orphaned_busy port auto-reclaim, flock/proc anchor, and reclaim --force never killing PIDs."""
    sdir = tmp_path / "hq-orphan"
    prot = tmp_path / "prot"
    prot.write_text("0\n", encoding="utf-8")

    # Create a real non-unlinked flock lockfile held by this process.
    lock_file = tmp_path / "job.lock"
    lock_file.write_bytes(b"")
    lock_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        acq = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "submit-acquire",
                "host_state_dir": str(sdir),
                "lease_id": "srv-1",
                "owner": "alice",
                "requested_count": 1,
                "service_port_count": 1,
                "heartbeat_ttl_s": 30.0,
            },
            now=2000.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[],
            protected_regular_path=str(prot),
        )
        epoch = acq["coordination_epoch"]
        fence = acq["lease"]["fence_token"]
        port = acq["lease"]["service_ports"][0]
        assert SERVICE_PORT_MIN <= port <= SERVICE_PORT_MAX

        # Attach ProcessAnchor with live flock.
        anc_res = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "lease_id": "srv-1",
                "expected_epoch": epoch,
                "fence_token": fence,
                "anchor": {
                    "host_pid": os.getpid(),
                    "start_ticks": 12345,
                    "boot_id": "boot-abc",
                    "lock_path": str(lock_file),
                },
            },
            now=2005.0,
            protected_regular_path=str(prot),
        )
        assert anc_res["ok"] is True

        # Heartbeat expires at T=2050 while port is listening AND flock is held -> orphaned_busy.
        hqr.handle_request(
            {"protocol_version": 2, "action": "housekeep", "host_state_dir": str(sdir)},
            now=2050.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[port],
            protected_regular_path=str(prot),
        )
        st1 = hqr.handle_request(
            {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir), "lease_id": "srv-1"}
        )
        assert st1["leases"][0]["state"] == "orphaned_busy"
        assert st1["leases"][0]["service_ports"] == [port]

        # Port closes, but flock is STILL held -> MUST remain orphaned_busy.
        hqr.handle_request(
            {"protocol_version": 2, "action": "housekeep", "host_state_dir": str(sdir)},
            now=2060.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[],
            protected_regular_path=str(prot),
        )
        st2 = hqr.handle_request(
            {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir), "lease_id": "srv-1"}
        )
        assert st2["leases"][0]["state"] == "orphaned_busy"
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # Flock released AND port closed AND hw quiet -> housekeep auto-reclaims orphaned_busy + port!
    hqr.handle_request(
        {"protocol_version": 2, "action": "housekeep", "host_state_dir": str(sdir)},
        now=2070.0,
        npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    st3 = hqr.handle_request(
        {"protocol_version": 2, "action": "status", "host_state_dir": str(sdir), "lease_id": "srv-1"}
    )
    assert st3["leases"][0]["state"] == "released"
    assert st3["leases"][0]["service_ports"] == []
    assert st3["ports"] == []

    # Verify reclaim --force NEVER kills an external process (spawn a real sleeping child).
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        acq2 = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "submit-acquire",
                "host_state_dir": str(sdir),
                "lease_id": "srv-2",
                "owner": "alice",
                "requested_count": 1,
                "service_port_count": 1,
                "expected_epoch": epoch,
            },
            now=2100.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[],
            protected_regular_path=str(prot),
        )
        assert acq2["lease"]["state"] == "active"

        # Without force=True, reclaim fails closed.
        deny = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "reclaim",
                "host_state_dir": str(sdir),
                "lease_id": "srv-2",
                "expected_epoch": epoch,
                "force": False,
            },
            now=2110.0,
            protected_regular_path=str(prot),
        )
        assert deny["ok"] is False
        assert deny["error_code"] == "reclaim_requires_force"

        # With force=True, lease and ports are released and external child stays alive!
        rec = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "reclaim",
                "host_state_dir": str(sdir),
                "lease_id": "srv-2",
                "expected_epoch": epoch,
                "force": True,
            },
            now=2111.0,
            npu_smi_text=SAMPLE_A2_IDLE_4_CARDS,
            listening_ports=[],
            protected_regular_path=str(prot),
        )
        assert rec["ok"] is True
        assert rec["lease"]["state"] == "released"
        assert rec["lease"]["service_ports"] == []
        assert child.poll() is None  # External process strictly untouched!
    finally:
        child.terminate()
        child.wait(timeout=5)


def test_host_queue_proc_anchor_and_lazy_7d_4096_prune_and_cli(tmp_path: Path) -> None:
    """Verify O(1) /proc anchor check, lazy 7d/4096 pruning, and standalone CLI execution."""
    # Test O(1) /proc/(host_pid, start_ticks, boot_id) check including zombie & reboot detection.
    proc_root = tmp_path / "proc"
    (proc_root / "sys/kernel/random").mkdir(parents=True)
    (proc_root / "sys/kernel/random/boot_id").write_text("boot-uuid-1\n", encoding="utf-8")
    (proc_root / "4242").mkdir()
    # /proc/<pid>/stat: pid (comm with ) paren) state f4..f21 start_ticks(f22 = index 19 after ') ')
    fields_alive = ["S"] + ["0"] * 18 + ["987654"] + ["0"]
    (proc_root / "4242/stat").write_text(f"4242 (my ) proc) {' '.join(fields_alive)}\n", encoding="utf-8")

    assert hqr.is_anchor_alive(
        {"host_pid": 4242, "start_ticks": 987654, "boot_id": "boot-uuid-1"},
        proc_root=str(proc_root),
    ) is True
    assert hqr.is_anchor_alive(
        {"host_pid": 4242, "start_ticks": 111111, "boot_id": "boot-uuid-1"},
        proc_root=str(proc_root),
    ) is False  # PID reused with different start_ticks
    assert hqr.is_anchor_alive(
        {"host_pid": 4242, "start_ticks": 987654, "boot_id": "old-boot"},
        proc_root=str(proc_root),
    ) is False  # Host rebooted
    fields_zombie = ["Z"] + ["0"] * 18 + ["987654"] + ["0"]
    (proc_root / "4242/stat").write_text(f"4242 (my proc) {' '.join(fields_zombie)}\n", encoding="utf-8")
    assert hqr.is_anchor_alive(
        {"host_pid": 4242, "start_ticks": 987654, "boot_id": "boot-uuid-1"},
        proc_root=str(proc_root),
    ) is False  # Zombie already exited

    # Test real CLI invocation via stdin/stdout + lazy 7d/4096 pruning.
    sdir = tmp_path / "hq-cli"
    prot = tmp_path / "prot"
    prot.write_text("0\n", encoding="utf-8")
    cli_req = {
        "protocol_version": 2,
        "action": "submit-acquire",
        "host_state_dir": str(sdir),
        "lease_id": "cli-lease",
        "owner": "cli-user",
        "mode": "compile",
        "compile_slots": 2,
        "_test_now": 10000.0,
        "_test_listening_ports": [],
        "_test_compile_budget": {
            "memory_limit_mb": 32768,
            "cpu_quota_cores": 16.0,
            "total_workers": 16,
            "jobs_per_slot": 4,
        },
        "_test_protected_regular_path": str(prot),
    }
    helper_path = tmp_path / "isolated-hq.py"
    helper_path.write_bytes(load_host_queue_payload().source_bytes)
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", str(helper_path)),
        stdin_bytes=json.dumps(cli_req).encode(),
        env_overrides=(("MINDIE_HQ_TEST_HOOKS", "1"),),
        deadline=Deadline.from_timeout(10, cleanup_grace_s=0.0),
    ))
    assert proc.exit_code == 0, proc.stderr.decode()
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["lease"]["state"] == "active"
    assert out["lease"]["compile_budget"]["slots"] == 2
    assert out["lease"]["compile_budget"]["jobs_per_slot"] == 4

    # Seed old terminal leases (>7d) and 4,200 events, then trigger write past 300s prune window.
    db = sqlite3.connect(str(sdir / "queue.sqlite3"))
    try:
        db.execute(
            "INSERT INTO leases(lease_id,owner,mode,state,queued_at,expires_at,released_at) "
            "VALUES('ancient-1','old','exclusive','released',100.0,200.0,200.0)"
        )
        db.executemany(
            "INSERT INTO events(ts,lease_id,action,owner,detail_json) VALUES(?,?,?,?,?)",
            [(10000.0 + i, "cli-lease", "tick", "cli-user", "{}") for i in range(4200)],
        )
        db.commit()
    finally:
        db.close()

    rel_res = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "release",
            "host_state_dir": str(sdir),
            "lease_id": "cli-lease",
            "expected_epoch": out["coordination_epoch"],
            "fence_token": out["lease"]["fence_token"],
            "quiet": True,
        },
        now=10000.0 + 8 * 86400.0,
        listening_ports=[],
        protected_regular_path=str(prot),
    )
    assert rel_res["ok"] is True
    assert rel_res["pruned"] is True

    db = sqlite3.connect(str(sdir / "queue.sqlite3"))
    try:
        assert db.execute("SELECT COUNT(*) FROM leases WHERE lease_id='ancient-1'").fetchone()[0] == 0
        ev_count = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert ev_count == 4096
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. npu_smi_parser SSOT Tests (A2, A3 Dual-Die 0..15, A5 26.2.0+, 310P)
# ---------------------------------------------------------------------------
def test_npu_smi_parser_all_4_chips_and_inline_ssot_parity() -> None:
    """Verify A2, A3 dual-Die (0..15), A5 (26.2.0+), 310P, 4096MB vs shared, alerts, wchan, and inline parity."""
    # A2: 4096 MB threshold, Warning/86C thermal throttle, shared admission, wchan D-state.
    proc_info = parse_proc_npu_section(
        "PID:54321 STAT:54321 (vllm-worker) D 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 999 WCHAN:nfs_wait_bit_killable\n"
        "PID:54321 CGROUP:0::/system.slice/docker-" + ("a" * 64) + ".scope;\n"
    )
    a2_devs = parse_npu_smi(SAMPLE_A2_NPU_SMI, proc_inspect=proc_info)
    assert len(a2_devs) == 4
    assert [d.phy_id for d in a2_devs] == [0, 1, 2, 3]
    assert a2_devs[0].chip_family == "A2"
    assert a2_devs[0].busy_exclusive is False  # 2850 MB < 4096 MB
    assert a2_devs[1].busy_exclusive is True  # 4096 MB >= 4096 MB unified exclusive threshold
    assert a2_devs[1].can_admit_shared(32768) is True  # 61440 MB free >= 32768 MB
    assert a2_devs[2].thermal_throttle is True  # Warning + 86C
    assert a2_devs[2].processes[0].is_uninterruptible_io is True
    assert a2_devs[2].processes[0].wchan == "nfs_wait_bit_killable"
    assert a2_devs[2].processes[0].container_id == "a" * 64
    assert a2_devs[2].can_admit_shared(32000) is True  # 33536 MB free
    assert a2_devs[2].can_admit_shared(40000) is False

    # A3 Dual-Die (0..15)
    a3_devs = parse_npu_smi(SAMPLE_A3_DUAL_DIE_16)
    assert len(a3_devs) == 16
    assert [d.phy_id for d in a3_devs] == list(range(16))
    assert [d.package_id for d in a3_devs] == [i // 2 for i in range(16)]
    assert a3_devs[2].busy_exclusive is True  # Phy-ID 2 (NPU 1 Chip 0) has proc 88001 + 12000 MB
    assert a3_devs[3].busy_exclusive is False  # Sibling Phy-ID 3 (NPU 1 Chip 1) is idle!
    hw_a3 = summarize_hardware(a3_devs, cpu_cores=192)
    assert hw_a3.machine_type == "A3"
    assert hw_a3.npu_count == 8
    assert hw_a3.die_count == 16

    # A5 (26.2.0+ single-col layout): ~4.7 GiB static firmware HBM is NOT busy; proc IS busy;
    # power throttle at aicore>=50, temp>=80, power<300W triggers thermal_throttle.
    a5_devs = parse_npu_smi(SAMPLE_A5_26_2)
    assert len(a5_devs) == 2
    assert a5_devs[0].chip_family == "A5"
    assert a5_devs[0].hbm_used_mb == 4812  # Raw baseline preserved, never subtracted
    assert a5_devs[0].busy_exclusive is False  # Firmware HBM alone does not mark A5 busy
    assert a5_devs[1].busy_exclusive is True
    assert a5_devs[1].thermal_throttle is True  # aicore=65, temp=82, power=240 < 300W floor
    assert a5_devs[1].foreign_pids == (77100,)

    # 310P: Memory-Usage parsed cleanly
    d310 = parse_npu_smi(SAMPLE_310P)
    assert len(d310) == 2
    assert d310[0].chip_family == "310P"
    assert d310[0].hbm_used_mb == 1024 and d310[0].hbm_total_mb == 21527
    assert d310[0].busy_exclusive is False
    assert d310[1].busy_exclusive is True

@pytest.mark.parametrize(
    ("sample", "idle", "busy"),
    [
        (SAMPLE_A2_NPU_SMI, 0, 1),
        (SAMPLE_A3_DUAL_DIE_16, 3, 2),
        (SAMPLE_A5_26_2, 0, 1),
        (SAMPLE_310P, 0, 1),
    ],
    ids=["a2", "a3", "a5", "310p"],
)
@pytest.mark.tier1
def test_bundled_host_queue_admission_uses_fleet_parser_fixture(tmp_path, sample, idle, busy) -> None:
    machine = MachineRecord(alias="queue-node", ssh_host="192.0.2.10")
    client = HostQueueClient(
        transport=LocalHostQueueTransport(test_hooks={
            "_test_npu_smi_text": sample, "_test_listening_ports": [],
        }, python_executable=sys.executable),
        host_state_dir=str(tmp_path / "queue"),
        data_home=tmp_path / "data",
    )
    fleet = parse_fleet_probe_output(machine, f"===NPU_SMI===\n{sample}===NPU_SMI_RC===0\n")
    assert fleet.error_code is None
    devices = {device.phy_id: device for device in fleet.devices}
    assert devices[idle].busy_exclusive is False
    assert devices[busy].busy_exclusive is True
    refused = client.submit_acquire(
        LeaseRequest(host_alias=machine.alias, owner="worker", requested_devices=(busy,)), machine=machine,
    )
    granted = client.submit_acquire(
        LeaseRequest(host_alias=machine.alias, owner="worker", requested_devices=(idle,)), machine=machine,
    )
    assert refused.state == "queued" and refused.allowed_phy_ids == ()
    assert granted.state == "active" and granted.allowed_phy_ids == (idle,)


@pytest.mark.parametrize(
    ("sample", "raw_pair", "usage_prefix", "total"),
    [
        (SAMPLE_A2_IDLE_4_CARDS, "1200 / 65536", "HBM", 65536),
        (SAMPLE_310P, "1024 / 21527", "Memory", 21527),
    ],
    ids=["hbm", "310p-memory"],
)
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell executable shim")
def test_capacity_only_fallback_cannot_grant_npu(tmp_path, monkeypatch, sample, raw_pair, usage_prefix, total):
    npu_info = tmp_path / "npu-info"
    npu_info.write_text(sample.replace(raw_pair, "0 / 0", 1))
    usage = tmp_path / "npu-usages"
    capacity_line = f"{usage_prefix} Capacity(MB): {total}\n"
    usage.write_text(capacity_line)
    executable = tmp_path / "npu-smi"
    executable.write_text(
        '#!/bin/sh\n'
        'case "$*" in\n'
        '  "info") exec /bin/cat "$MINDIE_TEST_NPU_INFO" ;;\n'
        '  "info -t usages -i 0") exec /bin/cat "$MINDIE_TEST_NPU_USAGES" ;;\n'
        '  *) exit 2 ;;\n'
        'esac\n'
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("MINDIE_TEST_NPU_INFO", str(npu_info))
    monkeypatch.setenv("MINDIE_TEST_NPU_USAGES", str(usage))
    machine = MachineRecord(alias="queue-node", ssh_host="192.0.2.10")
    client = HostQueueClient(
        transport=LocalHostQueueTransport(
            test_hooks={"_test_listening_ports": []}, python_executable=sys.executable,
        ),
        host_state_dir=str(tmp_path / "queue"),
        data_home=tmp_path / "data",
    )
    request = LeaseRequest(
        host_alias=machine.alias, owner="worker", mode="shared", requested_devices=(0,),
        per_die_hbm_mb=1024, allow_external_busy=True,
    )
    denied = client.submit_acquire(request, machine=machine)
    assert denied.state == "queued" and denied.allowed_phy_ids == ()

    # Out-of-range usage is still unobserved. An explicit zero percentage is valid evidence.
    usage.write_text(capacity_line + f"{usage_prefix} Usage Rate(%): 101\n")
    still_waiting = client.submit_acquire(request, machine=machine)
    assert still_waiting.state == "queued"

    usage.write_text(capacity_line + f"{usage_prefix} Usage Rate(%): 0\n")
    observed = client.submit_acquire(request, machine=machine)
    assert observed.state == "active" and observed.allowed_phy_ids == (0,)
    assert client.status(machine, lease_id=denied.lease_id)["leases"][0]["state"] == "active"


@pytest.mark.parametrize(
    ("npu_output", "expected_cards"),
    [
        (SAMPLE_A2_IDLE_4_CARDS, []),
        (SAMPLE_A3_DUAL_DIE_16, []),
        (SAMPLE_A5_26_2.replace("42000 / 131072", "0 / 0"), ["---NPU:1 RC:0---"]),
        (
            "\n".join(
                line.replace("3100 / 65536", "0 / 0") if "95:00.1" in line else line
                for line in SAMPLE_A3_DUAL_DIE_16.splitlines()
            ),
            ["---NPU:5 RC:0---"],
        ),
    ],
    ids=["a2-idle", "a3-idle", "a5-bus", "a3-second-die"],
)
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell probe script")
def test_fleet_probe_calls_hbm_fallback_only_for_affected_card(npu_output, expected_cards) -> None:
    mock_commands = """
timeout() {
    shift
    case "$*" in
        "npu-smi info") printf '%s\\n' "$MINDIE_TEST_NPU_OUTPUT" ;;
        "npu-smi info -t usages -i "*) printf 'fallback\\n' ;;
        *) return 1 ;;
    esac
}
"""
    script = FLEET_PROBE_SCRIPT.split('echo "===DOCKER_PS==="', 1)[0]
    result = run_owned(ProcessSpec(
        argv=("/bin/sh", "-c", mock_commands + script),
        env_overrides=(("MINDIE_TEST_NPU_OUTPUT", npu_output),),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert result.exit_code == 0
    fallback_cards = [line for line in result.stdout.decode().splitlines() if line.startswith("---NPU:")]
    assert fallback_cards == expected_cards


def test_npu_smi_hbm_zero_fallback_fail_closed_and_weight_disk() -> None:
    """Verify HBM 0/0 usages fallback (including A3 anti-split fail-closed) and df weight-disk tags."""
    zero_a3 = SAMPLE_A3_DUAL_DIE_16.replace("3100 / 65536", "0    / 0    ")
    # Aggregate-only usages without Chip ID MUST fail closed on A3 (never split evenly!).
    devs_fail = parse_npu_smi(
        zero_a3,
        hbm_fallbacks={0: HbmFallbackSample(0, 0, "HBM Capacity(MB) : 131072\nHBM Usage Rate(%) : 10\n")},
    )
    assert devs_fail[0].vram_free_observed is False
    assert devs_fail[0].busy_exclusive is True
    assert devs_fail[0].hbm_probe_error == "usages_missing_per_die_hbm"
    assert devs_fail[0].can_admit_shared(1024) is False

    # Explicit per-Chip usages fills each Die accurately; rc=124 timeout fails closed.
    per_chip_out = (
        "Chip ID : 0\nHBM Capacity(MB) : 65536\nHBM Usage Rate(%) : 2\n"
        "Chip ID : 1\nHBM Capacity(MB) : 65536\nHBM Usage Rate(%) : 10\n"
    )
    devs_ok = parse_npu_smi(
        zero_a3,
        hbm_fallbacks={
            0: HbmFallbackSample(0, 0, per_chip_out),
            2: HbmFallbackSample(2, 124, ""),
        },
    )
    assert devs_ok[0].vram_free_observed is True
    assert devs_ok[0].hbm_total_mb == 65536 and devs_ok[0].busy_exclusive is False
    assert devs_ok[1].hbm_used_mb == 6554 and devs_ok[1].busy_exclusive is True
    assert devs_ok[4].hbm_probe_error == "usages_rc_124" and devs_ok[4].busy_exclusive is True

    # Weight-disk identification from `df -PT -BG`.
    df_out = """
Filesystem Type 1G-blocks Used Available Capacity Mounted on
tmpfs tmpfs 256G 1G 255G 1% /dev/shm
/dev/nvme0n1p1 ext4 50G 10G 40G 20% /
/dev/nvme1n1 xfs 2000G 400G 1600G 20% /data/models
192.0.2.5:/export nfs4 10000G 2000G 8000G 20% /mnt/cluster
/dev/sda1 ext4 500G 100G 400G 20% /var/log
"""
    mounts = parse_df_mounts(df_out)
    by_path = {m.path: m for m in mounts}
    assert "/dev/shm" not in by_path  # tmpfs excluded
    assert by_path["/"].weight_candidate is False  # < 100G
    assert by_path["/data/models"].weight_candidate is True  # >= 100G + path match
    assert by_path["/mnt/cluster"].weight_candidate is True  # >= 100G + nfs4
    assert by_path["/var/log"].weight_candidate is False


# ---------------------------------------------------------------------------
# 3. Machines Registry, Identity Chain, Fleet Probe, Client & Continuation
# ---------------------------------------------------------------------------
def test_machines_atomic_deep_merge_corrupt_json_and_expansion(tmp_path: Path) -> None:
    """Verify global machines.json atomic lock deep merge, honest corrupt JSON error, and expansion."""
    mpath = tmp_path / "machines.json"
    rec1 = MachineRecord(
        alias="a3-01",
        ssh_host="198.51.100.11",
        ssh_user="ascend",
        machine_type="A3",
        soc_name="910_9391",
        hardware=HardwareSummary("A3", "910_9391", 8, 16, 65536, cpu_cores=192),
        mounts=(MountSpec("/data/weights", 1200.0, 2000.0, "xfs", True),),
        container=ContainerBinding("docker_exec", "mindie-alice", "vllm-ascend:v0.7.3", python="/usr/bin/python3"),
        tags=("prod", "a3"),
    )
    upsert_machine(rec1, path=mpath)

    # Concurrent updates to sibling aliases AND nested field deep-merge preserve container binding.
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            upsert_machine(
                MachineRecord(alias=f"a3-0{idx}", ssh_host=f"198.51.100.1{idx}", tags=("prod",)),
                path=mpath,
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2, 6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    # Deep-merge patch on a3-01 updates hardware cpu_cores without clobbering container or tags!
    updated = upsert_machine(
        alias="a3-01",
        patch={"hardware": {"memory_avail_mb": 262144}},
        path=mpath,
    )
    assert updated.container is not None and updated.container.name == "mindie-alice"
    assert updated.hardware is not None and updated.hardware.cpu_cores == 192
    assert updated.hardware.memory_avail_mb == 262144
    assert updated.tags == ("prod", "a3")

    # Dynamic alias expansion: ranges, tags, globs, ad-hoc.
    reg = load_machines(path=mpath)
    assert reg.schema_version == MACHINES_SCHEMA_VERSION
    assert [m.alias for m in expand_host_aliases("a3-0[1-3]", reg)] == ["a3-01", "a3-02", "a3-03"]
    assert [m.alias for m in expand_host_aliases("@a3", reg)] == ["a3-01"]
    assert len(expand_host_aliases("all", reg)) == 5
    adhoc = expand_host_aliases("root@192.0.2.9:2222", reg)
    assert adhoc[0].ssh_host == "192.0.2.9" and adhoc[0].ssh_port == 2222
    assert adhoc[0].canonical_host_id.startswith("host:") and adhoc[0].canonical_host_id.endswith(":2222")
    assert "192.0.2.9" not in adhoc[0].canonical_host_id

    # TargetSpec projection for docker_exec container.
    tspec = machine_to_target_spec(updated, use_container=True)
    assert tspec.container_mode is RemoteContainerMode.DOCKER_EXEC
    assert tspec.container_name == "mindie-alice"

    # Container binding update & removal.
    cleared = set_container_binding("a3-01", None, path=mpath)
    assert cleared.container is None
    document = json.loads(mpath.read_text(encoding="utf-8"))
    document["default_alias"] = "a3-05"
    mpath.write_text(json.dumps(document), encoding="utf-8")
    assert remove_machine("a3-05", path=mpath) is True
    assert json.loads(mpath.read_text(encoding="utf-8"))["default_alias"] is None
    assert remove_machine("a3-05", path=mpath) is False

    # Corrupt JSON reports honest MachinesRegistryError (never silently returns {}).
    mpath.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(MachinesRegistryError) as exc_info:
        load_machines(path=mpath)
    assert exc_info.value.error_code == "MACHINES_JSON_CORRUPT"


def test_identity_offline_resolution_chain(tmp_path: Path) -> None:
    """Verify explicit -> MINDIE_USER -> config.json -> gitconfig -> getuser + slug normalization."""
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / ".gitconfig").write_text('[user]\n    name = "Jane Doe"\n', encoding="utf-8")

    # Explicit override wins.
    i1 = resolve_identity("  Mao Qi! ", config_home=cfg, env={"MINDIE_USER": "envuser", "HOME": str(home)})
    assert (i1.source, i1.slug) == ("explicit", "mao-qi")

    # MINDIE_USER wins over config & git.
    (cfg / "config.json").write_text(json.dumps({"user": "Config_User"}), encoding="utf-8")
    i2 = resolve_identity(config_home=cfg, env={"MINDIE_USER": "Alice.Dev", "HOME": str(home)})
    assert (i2.source, i2.slug) == ("env", "alice-dev")

    # config.json wins over git.
    i3 = resolve_identity(config_home=cfg, env={"HOME": str(home)})
    assert (i3.source, i3.slug) == ("config", "config_user")

    # gitconfig wins when config.json absent.
    (cfg / "config.json").unlink()
    i4 = resolve_identity(config_home=cfg, env={"HOME": str(home)})
    assert (i4.source, i4.slug) == ("git", "jane-doe")
    assert default_container_name(config_home=cfg, env={"HOME": str(home)}) == "mindie-jane-doe"

    # OS env USER fallback when gitconfig absent.
    (home / ".gitconfig").unlink()
    assert resolve_owner(config_home=cfg, env={"HOME": str(home), "USER": "Op_01"}) == "op_01"
    # Pure non-ASCII gets deterministic u-<hash> slug.
    assert normalize_owner_slug("中文用户").startswith("u-")


def test_fleet_probe_cache_deadline_and_capacity(tmp_path: Path) -> None:
    """Verify ~2.5 KiB script, 30s atomic cache, hard deadline without blocking, and capacity scoring."""
    assert len(FLEET_PROBE_SCRIPT.encode("utf-8")) <= 3072

    sample_probe_out = (
        "===NPU_SMI===\n"
        + SAMPLE_A3_DUAL_DIE_16
        + "===NPU_SMI_RC===0\n"
        + "===DOCKER_PS===\n"
        + "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef|mindie-alice|vllm:v1|Up 2 hours\n"
        + "===DOCKER_PS_RC===0\n"
        + "===PROC_NPU===\n"
        + "===SYS===\n192\n1.20 0.80 0.50 1/200 99\nMemTotal: 1048576000 kB\nMemAvailable: 524288000 kB\n"
        + "===DF===\n/dev/nvme0 ext4 2000G 500G 1500G 25% /data/weights\n"
        + "===TOP_CPU===\nPID %CPU %MEM USER COMMAND\n101 12.0 1.0 root python3\n"
    )
    h1 = MachineRecord(alias="a3-fast", ssh_host="192.0.2.1")
    h2 = MachineRecord(alias="a3-slow", ssh_host="192.0.2.2")
    cache_path = tmp_path / "state" / "probe_cache.json"
    calls: list[str] = []
    unblock = threading.Event()

    def _runner(rec: MachineRecord, script: str, timeout_s: float, cancel_tok: Any) -> tuple[int, str, str]:
        del script, timeout_s
        calls.append(rec.alias)
        if rec.alias == "a3-slow":
            unblock.wait(timeout=2.0)
            return (124, "", "timeout")
        return (0, sample_probe_out, "")

    try:
        t0 = time.monotonic()
        snap = probe_hosts(
            [h1, h2],
            runner=_runner,
            timeout_s=0.15,
            cache_path=cache_path,
            now_fn=lambda: 5000.0,
        )
        elapsed = time.monotonic() - t0
    finally:
        unblock.set()

    assert elapsed < 1.0  # Did NOT block waiting on blackhole host!
    assert snap.from_cache is False
    assert snap.deadline_exceeded is True
    by_alias = {h.alias: h for h in snap.hosts}
    assert by_alias["a3-fast"].reachable is True
    assert by_alias["a3-fast"].containers == ("mindie-alice",)
    assert by_alias["a3-fast"].mounts[0].weight_candidate is True
    assert by_alias["a3-slow"].reachable is False
    assert by_alias["a3-slow"].error_code == "probe_deadline_exceeded"

    # Cache hit within 30s TTL (<1ms, zero runner calls).
    prev_calls = len(calls)
    snap_cached = probe_hosts(
        [h1, h2],
        runner=_runner,
        cache_path=cache_path,
        now_fn=lambda: 5020.0,
    )
    assert snap_cached.from_cache is True
    assert snap_cached.cache_age_s == 20.0
    assert len(calls) == prev_calls
    live_host = by_alias["a3-fast"]
    cached_host = {h.alias: h for h in snap_cached.hosts}["a3-fast"]
    assert (live_host.cpu_cores, live_host.memory_total_mb, live_host.memory_avail_mb) == (
        192, 1024000, 512000,
    )
    assert cached_host == live_host

    legacy_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    for key in ("cpu_cores", "memory_total_mb", "memory_avail_mb"):
        del legacy_cache["entries"]["a3-fast"]["result"][key]
    cache_path.write_text(json.dumps(legacy_cache), encoding="utf-8")
    legacy_hit = probe_hosts([h1], runner=_runner, cache_path=cache_path, now_fn=lambda: 5020.0)
    assert legacy_hit.from_cache is True
    assert legacy_hit.hosts == (live_host,)

    # Capacity recommendation prefers contiguous power-of-2 dual-Die aligned blocks.
    recs = recommend_capacity(snap, count=4, chip_family="A3")
    assert recs[0].alias == "a3-fast"
    assert recs[0].recommended_phy_ids == (4, 5, 6, 7)
    assert recs[0].ascend_rt_visible_devices == "4,5,6,7"
    assert recs[0].is_contiguous_pow2 is True
    assert recs[0].is_dual_die_aligned is True

    # Non-zero npu-smi RC marks npu_smi_failed honestly.
    bad_probe = parse_fleet_probe_output(h1, "===NPU_SMI===\ndriver failed\n===NPU_SMI_RC===255\n")
    assert bad_probe.error_code == "npu_smi_failed"
    assert bad_probe.devices == ()


@pytest.mark.parametrize(
    "npu_response",
    [
        f"===NPU_SMI===\n{SAMPLE_A2_IDLE_4_CARDS}",
        f"===NPU_SMI===\n{SAMPLE_A2_IDLE_4_CARDS}===NPU_SMI_RC===bad\n",
        f"===NPU_SMI_RC===0\n===NPU_SMI===\n{SAMPLE_A2_IDLE_4_CARDS}",
        f"===NPU_SMI===\n{SAMPLE_A2_IDLE_4_CARDS}===NPU_SMI_RC===0\n===NPU_SMI_RC===0\n",
        "===NPU_SMI===\ntruncated table\n===NPU_SMI_RC===0\n",
    ],
)
@pytest.mark.tier0
def test_unframed_npu_inventory_preserves_ssh_reachability(npu_response: str) -> None:
    machine = MachineRecord(alias="a2-node", ssh_host="192.0.2.10")
    result = parse_fleet_probe_output(machine, npu_response)
    assert result.reachable is True
    assert result.error_code == "npu_smi_invalid_response"
    assert result.hardware is None and result.devices == ()


@pytest.mark.tier1
def test_failed_npu_inventory_persists_only_live_cpu_and_reachability(tmp_path: Path) -> None:
    path = tmp_path / "machines.json"
    saved = HardwareSummary("A2", "Ascend910B3", 4, 4, 65536, cpu_cores=32, memory_avail_mb=1024)
    upsert_machine(MachineRecord(alias="verified", ssh_host="192.0.2.10", hardware=saved), path=path)
    upsert_machine(MachineRecord(alias="unprobed", ssh_host="192.0.2.11"), path=path)
    reply = (
        "===NPU_SMI===\ndriver unavailable\n===NPU_SMI_RC===17\n"
        "===CPU_MEM===\nCPU_CORES=64\nMEM_TOTAL_KB=67108864\nMEM_AVAIL_KB=0\n"
    )

    cache_path = tmp_path / "probe.json"
    snapshot = probe_hosts(
        registry=load_machines(path=path), runner=lambda *_: (0, reply, ""), refresh=True,
        cache_path=cache_path,
    )
    assert {result.alias for result in snapshot.hosts} == {"verified", "unprobed"}
    assert all(result.reachable and result.error_code == "npu_smi_failed" for result in snapshot.hosts)
    assert all(result.hardware is None and result.devices == () for result in snapshot.hosts)
    cache_hit = probe_hosts(registry=load_machines(path=path), cache_path=cache_path)
    assert cache_hit.from_cache is True
    assert cache_hit.hosts == snapshot.hosts
    doc = json.loads(path.read_text())["machines"]
    verified = doc["verified"]["hardware"]
    assert (verified["npu_count"], verified["die_count"], verified["hbm_per_die_mb"]) == (4, 4, 65536)
    assert (verified["cpu_cores"], verified["memory_total_mb"], verified["memory_avail_mb"]) == (64, 65536, 0)
    assert doc["unprobed"].get("hardware") is None
    cpu = doc["unprobed"]["cpu_observation"]
    assert (cpu["cpu_cores"], cpu["memory_total_mb"], cpu["memory_avail_mb"]) == (64, 65536, 0)
    for machine in doc.values():
        assert machine["reachable"] is True
        assert machine["probe_error_code"] == "npu_smi_failed"


def test_host_queue_client_caching_subreaper_hooks_and_continuation(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    """Verify SHA-256 caching, 1-RTT cold acquire, SubreaperExitHook, and ContinuationRoute."""
    sdir = tmp_path / "hq-client-state"
    prot = tmp_path / "prot"
    prot.write_text("0\n", encoding="utf-8")
    machine = MachineRecord(alias="a2-01", ssh_host="203.0.113.10", ssh_port=22, ssh_user="ascend")
    write_queue_probe_commands(loopback_ssh, SAMPLE_A2_IDLE_4_CARDS)
    listening = check_listening_ports_from_proc(list(range(SERVICE_PORT_MIN, SERVICE_PORT_MAX + 1)))

    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": SAMPLE_A2_IDLE_4_CARDS,
            "_test_listening_ports": list(listening),
            "_test_protected_regular_path": str(prot),
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(sdir))

    # Cold acquire uploads SHA-256 cached script once with 0o555.
    req = LeaseRequest(
        host_alias="a2-01",
        owner="alice",
        requested_count=2,
        service_port_count=1,
        expected_epoch="auto",
    )
    receipt = client.submit_acquire(req, machine=machine)
    assert receipt.state == "active"
    assert receipt.allowed_phy_ids == (0, 1)
    assert receipt.ascend_rt_visible_devices == "0,1"
    assert len(receipt.service_ports) == 1
    assert receipt.submission_state == "confirmed"
    assert transport.upload_count == 1
    cached_script = Path(remote_script_path(str(sdir)))
    assert cached_script.is_file()
    assert (os.stat(cached_script).st_mode & 0o777) == 0o555

    # Second RPC hits cached script (upload_count stays 1).
    hb = client.heartbeat(
        machine,
        lease_id=receipt.lease_id,
        coordination_epoch=receipt.coordination_epoch,
        fence_token=receipt.fence_token,
    )
    assert hb.state == "active"
    assert transport.upload_count == 1

    # Construct LeaseAttachment, SubreaperExitHook, and SubreaperStartSpec matching remote/api.py.
    attachment = build_lease_attachment(receipt, host_state_dir=str(sdir))
    hook = build_subreaper_exit_hook(receipt, host_state_dir=str(sdir))
    spec = build_subreaper_start_spec(
        receipt,
        job_id="job-123",
        command="python3 train.py",
        cwd="/workspace",
        extra_env={"CUSTOM_FLAG": "1"},
        host_state_dir=str(sdir),
    )
    assert isinstance(attachment, LeaseAttachment)
    assert isinstance(hook, SubreaperExitHook)
    assert isinstance(spec, SubreaperStartSpec)
    assert hook.kind == "hostqueue_release"
    assert hook.lease_id == receipt.lease_id
    assert hook.fence_token == receipt.fence_token
    assert hook.host_queue_script == str(cached_script)
    assert attachment.stop_drain_s >= attachment.stop_grace_s + 3
    assert ("ASCEND_RT_VISIBLE_DEVICES", "0,1") in spec.extra_env
    assert ("MINDIE_SERVICE_PORT", str(receipt.service_ports[0])) in spec.extra_env

    # Reserved env guard rejects ASCEND_RT_VISIBLE_DEVICES / REMOTE_DEV_JOB_* overrides.
    with pytest.raises(ValueError, match="(?i)reserved environment variable"):
        validate_user_env({"ASCEND_RT_VISIBLE_DEVICES": "7"})
    with pytest.raises(ValueError, match="(?i)reserved environment variable"):
        validate_user_env({"REMOTE_DEV_JOB_TOKEN": "spoof"})

    bridge = RemoteManagedJobBridge()
    target = machine_to_target_spec(machine, cwd=str(tmp_path))
    finish = tmp_path / "finish"
    workload = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "deadline = time.monotonic() + 10\n"
        "while not Path(sys.argv[1]).exists():\n"
        "    if time.monotonic() >= deadline:\n"
        "        sys.exit('Parent did not unblock the workload')\n"
        "    time.sleep(0.02)\n"
        "print(os.environ['ASCEND_RT_VISIBLE_DEVICES'])\n"
        "print(os.environ['MINDIE_SERVICE_PORT'])\n"
    )
    dispatched = client.submit_dispatched(
        LeaseRequest(host_alias="a2-01", owner="bob", requested_count=1, service_port_count=1),
        command=shlex.join((sys.executable, "-c", workload, str(finish))),
        cwd=str(tmp_path),
        subreaper=bridge,
        machine=machine,
    )
    try:
        assert dispatched.receipt.allowed_phy_ids == (2,)
        assert bridge.observe(target, dispatched.job_id).state == "running"
        db = open_database(sdir / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
        with contextlib.closing(db):
            pid, ticks, boot, lock_path = db.execute(
                "SELECT anchor_host_pid, anchor_start_ticks, anchor_boot_id, anchor_lock_path "
                "FROM leases WHERE lease_id = ?", (dispatched.receipt.lease_id,),
            ).fetchone()
        assert pid > 0 and ticks > 0 and boot and Path(lock_path).is_file()
        anchored = client.anchor(
            machine,
            lease_id=dispatched.receipt.lease_id,
            coordination_epoch=dispatched.receipt.coordination_epoch,
            fence_token=dispatched.receipt.fence_token,
            process_anchor=ProcessAnchor(pid, ticks, boot, lock_path),
        )
        assert anchored.state == "active"
    finally:
        finish.touch()
        observed = bridge.wait_with_receipt(target, dispatched.job_id, timeout_s=10)
    assert (observed.job_id, observed.state, observed.exit_code) == (dispatched.job_id, "completed", 0)
    assert observed.stdout.splitlines() == ["2", str(dispatched.receipt.service_ports[0])]
    assert observed.exit_hooks_receipt is not None
    (release_hook,) = observed.exit_hooks_receipt["hooks"]
    assert (release_hook["kind"], release_hook["status"]) == ("hostqueue_release", "ok"), release_hook
    (released,) = client.status(machine, lease_id=dispatched.receipt.lease_id)["leases"]
    assert released["state"] == "released"

    # Manual release with interval=0.0 succeeds immediately; reclaim without yes=True fails closed.
    rel = client.release(
        machine,
        lease_id=receipt.lease_id,
        coordination_epoch=receipt.coordination_epoch,
        fence_token=receipt.fence_token,
        quiet=True,
        interval=0.0,
    )
    assert rel.state == "released" and rel.resources_released is True
    with pytest.raises(HostQueueError) as rec_err:
        client.reclaim(
            machine,
            lease_id=dispatched.receipt.lease_id,
            coordination_epoch=dispatched.receipt.coordination_epoch,
            force=True,
            yes=False,
        )
    assert rec_err.value.error_code == "reclaim_confirmation_required"

    # ContinuationRoute invariants + observability sink + lazy hygiene.
    unc = project_continuation(
        error_code="timeout",
        submission_state="uncertain",
        resources_released=True,  # Forced to None on uncertain!
        host="203.0.113.10",
        port=2222,
        user="ascend",
        lease_id="lease-x",
    )
    assert unc.action == "inspect_remote"
    assert unc.resources_released is None
    assert unc.allow_blind_resubmit is False
    assert "-l ascend -p 2222 -- 203.0.113.10" in unc.native_escape_cmd

    safe = project_continuation(
        error_code="gang_rollback_complete",
        submission_state="confirmed",
        resources_released=True,
        host="203.0.113.10",
    )
    assert safe.action == "retry_safe"
    assert safe.allow_blind_resubmit is True
    assert "docker exec mindie-a" in build_native_ssh_cmd("192.0.2.1", container_name="mindie-a")

    captured: list[tuple[str, str, tuple[tuple[str, str], ...]]] = []
    register_diagnostic_sink(lambda k, oid, flds: captured.append((k, oid, flds)))
    try:
        record_coord_event("parser_anomaly", host_alias="a2-01", error_code="bad_row", detail="test")
    finally:
        register_diagnostic_sink(None)
    assert captured and captured[0][0] == "coord.parser_anomaly"

    stale_dir = tmp_path / "hygiene"
    stale_dir.mkdir()
    stale_tmp = stale_dir / ".probe_cache.json.abc.tmp"
    stale_tmp.write_text("stale", encoding="utf-8")
    os.utime(stale_tmp, (1000.0, 1000.0))
    active_cache = stale_dir / "probe_cache.json"
    active_cache.write_text("{}", encoding="utf-8")
    assert lazy_cleanup_stale_files(state_dir=stale_dir, now=200000.0) == 1
    assert not stale_tmp.exists()
    assert active_cache.exists()
    assert DEFAULT_HOST_STATE_DIR == "/var/tmp/mindie-coord/v2"


@pytest.mark.parametrize("invalid_field", ["fence_token", "allowed_phy_ids", "coordination_epoch", "mode"])
@pytest.mark.tier1
def test_active_wire_receipt_requires_observed_epoch_fence_and_allocation(tmp_path, invalid_field) -> None:
    class DamagedTransport(LocalHostQueueTransport):
        def invoke(self, machine, **kwargs):
            response = super().invoke(machine, **kwargs)
            if kwargs["request"]["action"] == "submit-acquire":
                if invalid_field == "coordination_epoch":
                    del response[invalid_field]
                elif invalid_field == "mode":
                    response["lease"]["mode"] = "compile"
                else:
                    del response["lease"][invalid_field]
            return response

    machine = MachineRecord(alias="queue-node", ssh_host="192.0.2.10")
    client = HostQueueClient(
        transport=DamagedTransport(
            test_hooks={"_test_npu_smi_text": SAMPLE_A2_IDLE_4_CARDS, "_test_listening_ports": []},
            python_executable=sys.executable,
        ),
        host_state_dir=str(tmp_path / "queue"), data_home=tmp_path / "data",
    )
    with pytest.raises(HostQueueError) as invalid:
        client.submit_acquire(LeaseRequest(host_alias=machine.alias, owner="worker"), machine=machine)
    assert invalid.value.error_code == "host_queue_invalid_receipt"
    (actual,) = client.status(machine)["leases"]
    assert actual["state"] == "active" and actual["allowed_phy_ids"] == [0] and actual["fence_token"] > 0
    assert not (tmp_path / "data" / "leases" / "leases_index.json").exists()


@pytest.mark.tier0
def test_host_queue_anchor_rejects_unverified_proc(tmp_path: Path) -> None:
    anchor = {"host_pid": 42, "start_ticks": 10, "boot_id": "test-boot"}
    proc_dir = tmp_path / "42"
    proc_dir.mkdir()
    stat_path = proc_dir / "stat"
    stat_path.mkdir()
    with pytest.raises(IsADirectoryError):
        hqr.is_anchor_alive(anchor, proc_root=tmp_path, boot_id_override="test-boot")

    stat_path.rmdir()
    stat_path.write_text("42 (incomplete)", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed process stat"):
        hqr.is_anchor_alive(anchor, proc_root=tmp_path, boot_id_override="test-boot")


@pytest.mark.tier1
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Requires Linux procfs")
def test_host_queue_anchor_process_disappears() -> None:
    with spawn_owned(SpawnSpec(argv=(sys.executable, "-c", "input()"))) as child:
        identity = read_proc_stat(child.pid)
        assert identity is not None
        anchor = {"host_pid": child.pid, "start_ticks": identity[3], "boot_id": get_boot_id()}
        assert hqr.is_anchor_alive(anchor)
        assert child.stdin is not None
        child.stdin.write(b"\n")
        child.stdin.flush()
        assert child.wait(timeout=5) == 0
    assert not hqr.is_anchor_alive(anchor)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock and permission bits")
def test_host_queue_anchor_permission_and_lock_fallback(tmp_path: Path) -> None:
    proc_dir = tmp_path / "42"
    proc_dir.mkdir()
    fields = ["S"] + ["0"] * 18 + ["10"]
    (proc_dir / "stat").write_text(f"42 (worker) {' '.join(fields)}\n", encoding="utf-8")
    denied_proc_dir = tmp_path / "43"
    denied_proc_dir.mkdir()
    denied_stat = denied_proc_dir / "stat"
    denied_stat.touch()
    lock_path = tmp_path / "anchor.lock"
    lock_path.touch()
    tmp_path.chmod(0o755)
    for directory in (proc_dir, denied_proc_dir):
        directory.chmod(0o755)
    (proc_dir / "stat").chmod(0o644)
    for denied in (denied_stat, lock_path):
        denied.chmod(0o000)

    # Use a separate process so root farm workers can exercise real EACCES as well.
    code = """
import os
from pathlib import Path

from mindie_agent.coord.host_queue_remote import is_anchor_alive
from mindie_agent.core.api import trace_operation

if os.geteuid() == 0:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

anchor = {"host_pid": 43, "start_ticks": 10, "boot_id": "test-boot"}
for path in (Path("43/stat"), Path("anchor.lock")):
    try:
        with path.open("r+b"):
            raise AssertionError(f"{path} must deny access to the observer")
    except PermissionError:
        pass
assert is_anchor_alive(anchor, proc_root=".", boot_id_override="test-boot")

anchor.update(host_pid=42, lock_path="anchor.lock")
with trace_operation("test_anchor_lock_permission", surface="test") as trace:
    assert is_anchor_alive(anchor, proc_root=".", boot_id_override="test-boot")
    assert not is_anchor_alive({**anchor, "start_ticks": 11}, proc_root=".", boot_id_override="test-boot")
assert trace.degraded_reasons == [("anchor_lock_permission_denied", "anchor.lock")] * 2
"""
    outcome = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", code),
        cwd=tmp_path,
        env_overrides=(("PYTHONPATH", str(Path(__file__).resolve().parents[2])),),
        deadline=Deadline.from_timeout(5),
    ))
    assert outcome.exit_code == 0, outcome.stderr.decode()


@pytest.mark.tier0
def test_lease_index_validates_both_path_styles() -> None:
    row = LeaseIndexEntry("lease-1", "queue-node", "epoch-1", 1, "/var/tmp/queue").to_dict()
    for directory in ("/var/tmp/queue", r"C:\queue", "D:/queue"):
        assert LeaseIndexEntry.from_dict({**row, "host_state_dir": directory}).host_state_dir == directory
    for directory in ("queue", r"C:queue", r"\queue", "/var/../queue", r"C:\state/..\queue"):
        with pytest.raises(ValueError, match="host_state_dir must be an absolute remote path"):
            LeaseIndexEntry.from_dict({**row, "host_state_dir": directory})


def test_queue_ttl_boundary_is_read_only_until_housekeeping(tmp_path: Path) -> None:
    request = {"protocol_version": 2, "host_state_dir": str(tmp_path / "queue"), "lease_id": "fraction"}
    observed = {"npu_smi_text": SAMPLE_A2_IDLE_4_CARDS, "listening_ports": []}
    acquired = hqr.handle_request(
        {**request, "action": "submit-acquire", "requested_devices": [0], "heartbeat_ttl_s": 0.25},
        now=1000.125, **observed,
    )
    lease = acquired["lease"]
    assert lease["expires_at"] == 1000.375
    status = hqr.handle_request({**request, "action": "status"}, now=1000.375)
    assert status["leases"] == [{**lease, "ttl_elapsed": True}]
    expired = hqr.handle_request({
        **request, "action": "heartbeat", "expected_epoch": acquired["coordination_epoch"],
        "fence_token": lease["fence_token"], "heartbeat_ttl_s": 5,
    }, now=1000.375, **observed)
    assert expired["error_code"] == "lease_expired"
    assert hqr.handle_request({**request, "action": "status"}, now=1000.375) == status
    hqr.handle_request({**request, "action": "housekeep"}, now=1000.375, **observed)
    assert hqr.handle_request({**request, "action": "status"}, now=1000.375)["leases"][0]["state"] == "expired"
