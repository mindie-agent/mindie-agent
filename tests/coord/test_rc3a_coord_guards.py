# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED real business-guarding tests for `mindie_agent.coord` (`v0.2.0-rc3a`)."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.sqlite import SqlitePolicy, open_database

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.tier1
def test_machines_lossless_roundtrip_and_injection_rejection(tmp_path: Path) -> None:
    """REQ-005 / RC2-COORD-SSH-AUTH-001 / S6."""
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.machines import (
        MachinesRegistryError,
        load_machines,
        machine_from_dict,
        machine_to_dict,
        machine_to_target_spec,
        upsert_machine,
    )

    # Default auth_ref must be None (no Windows-illegal 'ssh-key:default' default).
    default_rec = MachineRecord(alias="node-a", ssh_host="192.0.2.1")
    assert default_rec.auth_ref is None
    assert hasattr(default_rec, "identity_file")

    # Round-trip preserves identity_file AND unknown/remote fields losslessly.
    mpath = tmp_path / "machines.json"
    raw_entry = {
        "ssh_host": "198.51.100.5",
        "ssh_port": 2222,
        "ssh_user": "ascend",
        "identity_file": "/var/tmp/example-keys/id_ed25519",
        "auth_ref": "auth-abc123",
        "machine_type": "A3",
        "cwd": "/workspace/proj",
        "root": "/workspace",
        "runtime_env_file": "/usr/local/Ascend/set_env.sh",
        "default_python": "/opt/py/bin/python3",
        "containers": {"dev": {"mode": "docker_exec", "name": "dev-ctr"}},
        "custom_vendor_flag": {"nested": True},
    }
    rec = machine_from_dict("a3-node", raw_entry)
    assert rec.identity_file == "/var/tmp/example-keys/id_ed25519"
    spec = machine_to_target_spec(rec)
    assert spec.identity_file == "/var/tmp/example-keys/id_ed25519"

    serialized = machine_to_dict(rec)
    for k in ("identity_file", "cwd", "root", "runtime_env_file", "default_python", "containers", "custom_vendor_flag"):
        assert serialized[k] == raw_entry[k], f"Lost field {k!r} on machine_to_dict()"

    upsert_machine(rec, path=mpath)
    loaded = load_machines(path=mpath)
    reloaded = loaded.get("a3-node")
    assert reloaded is not None and reloaded.identity_file == raw_entry["identity_file"]
    disk_doc = json.loads(mpath.read_text(encoding="utf-8"))["machines"]["a3-node"]
    assert disk_doc["custom_vendor_flag"] == {"nested": True}
    assert disk_doc["runtime_env_file"] == "/usr/local/Ascend/set_env.sh"

    # Reject leading '-' / whitespace / control chars in ssh_host, ssh_user, identity_file (REQ-005).
    for bad in (
        {"ssh_host": "-oProxyCommand=id", "ssh_user": "root"},
        {"ssh_host": "192.0.2.1", "ssh_user": "-oProxyCommand=id"},
        {"ssh_host": "192.0.2.1", "ssh_user": "root", "identity_file": "-oProxyCommand=id"},
        {"ssh_host": "192.0.2.1 evil", "ssh_user": "root"},
    ):
        with pytest.raises(MachinesRegistryError):
            machine_from_dict("bad-node", bad)


@pytest.mark.tier0
def test_coord_zero_raw_ssh_builders() -> None:
    for rel in (
        'mindie_agent/coord/fleet_probe.py',
        'mindie_agent/coord/container_provision.py',
        'mindie_agent/coord/host_queue_client.py',
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id == "which_native" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value == "ssh":
                        pytest.fail(f"{rel}:{node.lineno} still calls which_native('ssh') directly!")
        assert "run_machine_ssh_command" in src, (
            f"{rel} must route SSH execution through remote.ssh_pool.run_machine_ssh_command"
        )


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Mesh scripts require a POSIX shell")
def test_setup_host_mesh_passes_keyscan_operands_and_persists_peer_keys(tmp_path: Path) -> None:
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.container_provision import setup_host_mesh
    from mindie_agent.coord.machines import load_machines, upsert_machine

    machines_path = tmp_path / "machines.json"
    nodes = (
        MachineRecord(alias="left", ssh_host="192.0.2.11", ssh_port=2221),
        MachineRecord(alias="right", ssh_host="192.0.2.12", ssh_port=2222),
    )
    keys = {node.alias: f"ssh-ed25519 AAAA test-{node.alias}" for node in nodes}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    atomic_write_text(
        bin_dir / "ssh-keyscan",
        '#!/bin/sh\n'
        'printf "%s\\n" "$@" >> "$HOME/keyscan.argv"\n'
        'printf "[%s]:%s ssh-ed25519 HOSTKEY\\n" "$6" "$4"\n',
        mode=0o755,
    )
    for node in nodes:
        upsert_machine(node, path=machines_path)
        ssh_dir = tmp_path / node.alias / ".ssh"
        ssh_dir.mkdir(parents=True)
        atomic_write_text(ssh_dir / "id_ed25519", "fixture key\n")
        atomic_write_text(ssh_dir / "id_ed25519.pub", keys[node.alias] + "\n")

    def runner(machine, script, timeout_s, cancel_token):
        home = tmp_path / machine.alias
        result = run_owned(ProcessSpec(
            argv=("/bin/sh", "-s"),
            stdin_bytes=script.encode("utf-8"),
            env_overrides=(("HOME", str(home)), ("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")),
            deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0),
            cancel_token=cancel_token,
        ))
        assert result.exit_code is not None and not result.timed_out, result
        return result.exit_code, result.stdout.decode(), result.stderr.decode()

    for _ in range(2):
        result = setup_host_mesh(
            [node.alias for node in nodes], target_mode="host",
            registry=load_machines(path=machines_path), runner=runner,
        )
        assert result.ok and result.rounds == 2, result
        assert {node.alias: node.peers_installed for node in result.nodes} == {"left": 1, "right": 1}

    for node, peer in (nodes, nodes[::-1]):
        home = tmp_path / node.alias
        assert (home / "keyscan.argv").read_text(encoding="utf-8").splitlines() == [
            "-T", "5", "-p", str(peer.ssh_port), "--", peer.ssh_host,
        ] * 2
        assert (home / ".ssh" / "authorized_keys").read_text(encoding="utf-8").splitlines() == [keys[peer.alias]]
        assert (home / ".ssh" / "known_hosts").read_text(encoding="utf-8").splitlines() == [
            f"[{peer.ssh_host}]:{peer.ssh_port} ssh-ed25519 HOSTKEY"
        ]


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Cache bootstrap requires /bin/sh")
def test_host_queue_stdin_cold_bootstrap_and_timeout_arithmetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERF-004 / PERF-020 / PERF-025 / PERF-027."""
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.host_queue_client import (
        HostQueueError,
        SshHostQueueTransport,
        load_host_queue_payload,
        remote_script_path,
    )
    from mindie_agent.coord.machines import load_machines, upsert_machine

    # 1. Cold bootstrap streams the HostQueue zipapp over stdin (<4KB argv, zero .hq-tmp leak, <=2 hq-*.py).
    payload = load_host_queue_payload()
    upsert_machine(MachineRecord(alias="a3-0", ssh_host="192.0.2.2", ssh_user="root"))
    machine = load_machines().machines["a3-0"]
    state_dir = tmp_path / "remote_hq"
    scripts_dir = state_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    # Seed 3 old hq-*.py files to verify Active + Rollback (<=2 retained) pruning!
    for idx in range(3):
        old_p = scripts_dir / f"hq-00000000000{idx}.py"
        old_p.write_text("# old\n", encoding="utf-8")
        os.utime(old_p, (1000 + idx, 1000 + idx))

    log = tmp_path / "ssh-calls"
    monkeypatch.setenv("TEST_SSH_CALLS", str(log))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    ssh = tmp_path / "ssh"
    ssh.write_text("""#!/bin/sh
for arg do
    command=$arg
    case "$arg" in ConnectTimeout=*) connect_timeout=${arg#*=} ;; esac
done
if [ ! -f "$TEST_SSH_CALLS" ]; then sleep 0.75; fi
printf '%s %s\\n' "$connect_timeout" "${#command}" >> "$TEST_SSH_CALLS"
exec /bin/sh -c "$command"
""", encoding="utf-8")
    ssh.chmod(0o755)

    transport = SshHostQueueTransport()
    resp = transport.invoke(
        machine,
        payload=payload,
        host_state_dir=str(state_dir),
        request={"action": "status", "protocol_version": 2, "host_state_dir": str(state_dir)},
        timeout_s=5.5,
    )
    assert resp["ok"] is True
    (hot_timeout, hot_length), (cold_timeout, cold_length) = [
        tuple(map(int, line.split())) for line in log.read_text(encoding="utf-8").splitlines()
    ]
    assert hot_timeout == 6 and cold_timeout <= 5
    assert max(hot_length, cold_length) < 4096
    # Target script exists, zero leftover .hq-tmp-* files, <= 2 hq-*.py retained.
    cached_path = Path(remote_script_path(str(state_dir), payload=payload))
    expected = hashlib.sha256(payload.source_bytes).hexdigest()
    assert hashlib.sha256(cached_path.read_bytes()).hexdigest() == expected
    assert cached_path.name == f"hq-{expected[:16]}.py"
    assert not list(scripts_dir.glob(".hq-tmp-*"))
    assert len(list(scripts_dir.glob("hq-*.py"))) <= 2

    request = {"action": "status", "protocol_version": 2, "host_state_dir": str(state_dir)}
    assert transport.invoke(machine, payload=payload, host_state_dir=str(state_dir),
                            request=request, timeout_s=5.0)["initialized"] is False
    cached_path.chmod(0o755)
    cached_path.write_bytes(payload.source_bytes + b"corrupted after deployment")
    with pytest.raises(HostQueueError) as mismatch:
        transport.invoke(machine, payload=payload, host_state_dir=str(state_dir),
                         request=request, timeout_s=5.0)
    assert mismatch.value.error_code == "host_queue_payload_hash_mismatch"
    assert transport.upload_count == 1

@pytest.mark.tier1
def test_host_queue_sqlite_pragmas_and_committed_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.coord import host_queue_remote

    monkeypatch.delenv("MINDIE_COORD_SHARED_GROUP", raising=False)
    db_dir = tmp_path / "hq_db"
    db_path = db_dir / "queue.sqlite3"
    request = {"protocol_version": 2, "host_state_dir": str(db_dir), "db_path": str(db_path)}
    initialized = host_queue_remote.handle_request({**request, "action": "housekeep"}, npu_smi_text="", listening_ports=[])
    assert initialized["ok"] is True, initialized
    epoch = initialized["coordination_epoch"]

    # The trigger reads connection-local PRAGMAs on the actual lease writer.
    writer = open_database(db_path, policy=SqlitePolicy(create=False))
    assert writer is not None
    with closing(writer):
        # SQLite exposes wal_autocheckpoint only as a direct PRAGMA statement.
        assert writer.execute("PRAGMA wal_autocheckpoint").fetchone() == (1000,)
        writer.executescript("""
            CREATE TABLE writer_settings (busy_ms, sync_mode, journal_limit, fk_enabled);
            CREATE TRIGGER observe_lease_writer AFTER INSERT ON leases BEGIN
                INSERT INTO writer_settings
                SELECT timeout, synchronous, journal_size_limit, foreign_keys
                FROM pragma_busy_timeout, pragma_synchronous, pragma_journal_size_limit, pragma_foreign_keys;
            END;
        """)
    for owner in ("build-one", "build-two"):
        response = host_queue_remote.handle_request(
            {**request, "action": "submit-acquire", "mode": "compile", "compile_slots": 1, "owner": owner},
            listening_ports=[],
            compile_budget_override={"total_workers": 2, "jobs_per_slot": 1, "memory_limit_mb": 8192, "cpu_quota_cores": 2.0},
        )
        assert response["ok"] is True, response
        assert response["coordination_epoch"] == epoch

    reader = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True))
    assert reader is not None
    with closing(reader):
        assert reader.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert reader.execute("PRAGMA user_version").fetchone() == (1,)
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert reader.execute("PRAGMA foreign_key_check").fetchall() == []
        assert reader.execute("SELECT coordination_epoch, min_protocol_version FROM meta").fetchall() == [(epoch, 2)]
        assert reader.execute("SELECT * FROM writer_settings").fetchall() == [(5000, 1, 16777216, 1)] * 2
        assert reader.execute("SELECT owner FROM leases ORDER BY owner").fetchall() == [("build-one",), ("build-two",)]
    assert epoch


@pytest.mark.tier1
def test_gang_lease_enforces_shared_outer_deadline_against_ttl(tmp_path: Path) -> None:
    """PERF-020: gang_lease Phase 2 clamps per-member acquire timeout to shared outer Deadline."""
    from mindie_agent.coord.api import (
        FleetProbeSnapshot,
        GangLeaseSpec,
        HardwareSummary,
        HostProbeResult,
        MachineRecord,
        NpuDeviceState,
    )
    from mindie_agent.coord.gang_lease import acquire_gang_lease
    from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
    from mindie_agent.coord.machines import load_machines, upsert_machine

    def _make_dev(phy: int) -> NpuDeviceState:
        return NpuDeviceState(
            npu_id=phy, chip_id=0, phy_id=phy, package_id=phy,
            chip_family="A2", soc_name="Ascend910B2", health="OK",
            temp_c=40, power_w=100.0, thermal_throttle=False,
            aicore_util_pct=0, hbm_used_mb=100, hbm_total_mb=65536,
            vram_free_observed=True, hbm_probe_error=None, processes=(),
            busy_exclusive=False, foreign_pids=(),
        )

    for i in range(2):
        upsert_machine(MachineRecord(alias=f"n{i}", ssh_host=f"192.0.2.{i+1}", machine_type="A2"))
    registry = load_machines()
    machines = registry.machines
    hw = HardwareSummary("A2", "Ascend910B2", 2, 2, 65536)
    snap = FleetProbeSnapshot(
        probed_at="2026-01-01T00:00:00Z",
        from_cache=False,
        cache_age_s=0.0,
        deadline_exceeded=False,
        hosts=tuple(
            HostProbeResult(
                alias=m.alias, canonical_host_id=m.canonical_host_id, reachable=True,
                probed_at="2026-01-01T00:00:00Z", latency_ms=1.0, hardware=hw,
                devices=(_make_dev(0), _make_dev(1)), mounts=(), load_avg=(0.1, 0.1, 0.1),
                top_cpu_processes=(), hbm_fallback_invoked=False,
            )
            for m in machines.values()
        ),
    )

    npu_smi = """\
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |
+===========================+===============+====================================================+
| 1     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           100 / 32768       100  / 65536         |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
| No running processes found in NPU 1                                                            |
+===========================+===============+====================================================+
"""
    observed_timeouts: list[float] = []

    class PerHostTransport(LocalHostQueueTransport):
        def invoke(self, machine: MachineRecord, *, payload, host_state_dir, request, timeout_s):
            db_path = Path(host_state_dir) / f"{machine.alias}.sqlite3"
            if request["action"] == "submit-acquire":
                observed_timeouts.append(timeout_s)
            return super().invoke(
                machine, payload=payload, host_state_dir=host_state_dir,
                request={**request, "db_path": str(db_path)}, timeout_s=timeout_s,
            )

    transport = PerHostTransport(
        test_hooks={"_test_npu_smi_text": npu_smi, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(registry=registry, transport=transport, host_state_dir=str(tmp_path / "hq"))

    spec = GangLeaseSpec(
        hosts=("n0", "n1"),
        total_count=4,
        topology="multi_node_roce",
        reservation_ttl_s=20.0,
    )
    receipt = acquire_gang_lease(
        spec,
        client=client,
        machines=machines,
        snapshot=snap,
        acquire_timeout_s=30.0,
    )
    assert receipt.state == "active", receipt.next
    assert receipt.nnodes == 2 and receipt.master_port is not None
    first_timeout, second_timeout = observed_timeouts
    assert 0 < second_timeout < first_timeout <= 10.0
    for alias in machines:
        (lease,) = client.status(alias)["leases"]
        assert lease["state"] == "active" and lease["gang_id"] == receipt.lease_id
        assert lease["allowed_phy_ids"] == [0, 1]


@pytest.mark.tier1
def test_lease_index_managed_lease_and_zero_ceremony_cli(tmp_path: Path) -> None:
    """S9 / S10 / S13 / RT-22: atomic lease_index, managed_lease ordering, 1-arg CLI & lease run."""
    from mindie_agent.coord.api import LeaseReceipt, MachineRecord
    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main
    from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
    from mindie_agent.coord.lease_index import (
        LeaseIndexEntry,
        list_lease_entries,
        lookup_lease_entry,
        upsert_lease_entry,
    )
    from mindie_agent.coord.lease_manager import ManagedLeaseReleaseError, managed_lease
    from mindie_agent.coord.machines import upsert_machine
    from mindie_agent.core.outcome import ExitCode, OutcomeState

    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"
    mpath = cfg_home / "machines.json"

    # 1. Concurrent atomic read-modify-write merge by lease_id in leases_index.json.
    def _write_entry(idx: int) -> None:
        upsert_lease_entry(
            LeaseIndexEntry(
                lease_id=f"lease-{idx:02d}",
                host_alias="a2-0",
                coordination_epoch="ep-1",
                fence_token=idx + 1,
                host_state_dir="/tmp/hq",
                npu_ids=(idx % 8,),
                gang_members=(),
                acquired_at="2026-01-01T00:00:00Z",
                expires_at="2026-01-01T01:00:00Z",
                released_at=None,
            ),
            data_home=data_home,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_write_entry, range(8)))
    entries = list_lease_entries(data_home=data_home)
    assert len(entries) == 8
    assert lookup_lease_entry("lease-05", data_home=data_home) is not None

    # 2. managed_lease stops & joins heartbeat thread STRICTLY BEFORE calling client.release() (RT-22).
    events: list[str] = []
    hb_running = threading.Event()
    hb_exited = threading.Event()

    class _OrderCheckClient:
        def submit_acquire(self, req: Any, **_kw: Any) -> LeaseReceipt:
            events.append("acquire")
            return LeaseReceipt(
                schema_version="mindie-lease-receipt/1", lease_id="lease-mgr-1", mode="exclusive",
                state="active", owner="dev", host="192.0.2.1", host_alias=req.host_alias,
                container=None, canonical_host_id="192.0.2.1:22", coordination_epoch="ep-mgr",
                fence_token=9, allowed_phy_ids=(0,), ascend_rt_visible_devices="0",
                service_ports=(), compile_budget=None, master_addr=None, master_port=None,
                nnodes=1, node_rank=0, gang=None, nodes=(), expires_at="2099-01-01T00:00:00Z",
                submission_state="confirmed", resources_released=False,
            )

        def heartbeat(self, *_a: Any, **_kw: Any) -> LeaseReceipt:
            hb_running.set()
            events.append("heartbeat")
            return self.submit_acquire(type("R", (), {"host_alias": "a2-0"})())

        def release(self, *_a: Any, **_kw: Any) -> LeaseReceipt:
            events.append("release")
            assert hb_exited.is_set(), "RT-22 violated: client.release() called before heartbeat thread stopped!"
            return LeaseReceipt(
                schema_version="mindie-lease-receipt/1", lease_id="lease-mgr-1", mode="exclusive",
                state="released", owner="dev", host="192.0.2.1", host_alias="a2-0",
                container=None, canonical_host_id="192.0.2.1:22", coordination_epoch="ep-mgr",
                fence_token=9, allowed_phy_ids=(0,), ascend_rt_visible_devices="0",
                service_ports=(), compile_budget=None, master_addr=None, master_port=None,
                nnodes=1, node_rank=0, gang=None, nodes=(), expires_at="2099-01-01T00:00:00Z",
                submission_state="confirmed", resources_released=True,
            )

        def status(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True, "leases": []}

    with managed_lease(
        "a2-0",
        count=1,
        client=_OrderCheckClient(),  # type: ignore[arg-type]
        heartbeat_interval_s=0.05,
        data_home=data_home,
        _on_heartbeat_stopped=hb_exited.set,
    ) as lease_rcpt:
        assert lease_rcpt.lease_id == "lease-mgr-1"
        assert hb_running.wait(timeout=1.0)
    assert events[-1] == "release"

    # 3. Release network drop -> 1 bounded read-only status check -> OutcomeState.UNKNOWN, exit 11, allow_blind_resubmit=False.
    status_calls = 0

    class _DropReleaseClient(_OrderCheckClient):
        def release(self, *_a: Any, **_kw: Any) -> LeaseReceipt:
            raise OSError("ssh connection reset during release")

        def observe_lease(self, *_a: Any, **_kw: Any) -> LeaseReceipt:
            nonlocal status_calls
            status_calls += 1
            raise OSError("still unreachable")

    with pytest.raises(ManagedLeaseReleaseError) as exc_unk, managed_lease(
        "a2-0",
        count=1,
        client=_DropReleaseClient(),  # type: ignore[arg-type]
        heartbeat_interval_s=60.0,
        data_home=data_home,
    ):
        pass
    assert status_calls == 1
    assert exc_unk.value.outcome is OutcomeState.UNKNOWN
    assert int(exc_unk.value.exit_code) == int(ExitCode.UNCERTAIN)
    assert exc_unk.value.allow_blind_resubmit is False

    # 4. 1-arg CLI `lease release <lease_id>`, `lease list`, and `lease run <target> --count 1 -- <cmd>`.
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="203.0.113.10", machine_type="A2"), path=mpath)
    hq_state = tmp_path / "hq_local"
    hq_state.mkdir(mode=0o770)
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": (
                "+------------------------------------------------------------------------------------------------+\n"
                "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
                "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
                "+===========================+===============+====================================================+\n"
                "| 0     910B2               | OK            | 75.0        40                0    / 0             |\n"
                "| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |\n"
                "+===========================+===============+====================================================+\n"
            ),
            "_test_listening_ports": [],
        },
        python_executable=sys.executable,
    )
    from mindie_agent.coord.machines import load_machines

    reg = load_machines(path=mpath)
    hq_client = HostQueueClient(registry=reg, transport=transport, host_state_dir=str(hq_state), data_home=data_home)

    def _run_coord(argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg_home, data_home=data_home, machines_path=mpath,
            host_queue_client=hq_client, stdout=out, stderr=err,
        )
        rc = coord_main(argv, deps=deps)
        return rc, out.getvalue(), err.getvalue()

    rc, out, _ = _run_coord(["lease", "acquire", "a2-0", "--count", "1", "--json"])
    assert rc == 0
    lid = json.loads(out)["receipt"]["lease_id"]

    rc, out, _ = _run_coord(["lease", "list", "--json"])
    assert rc == 0 and any(e["lease_id"] == lid for e in json.loads(out)["leases"])

    # Zero-ceremony 1-arg `lease release <lease_id>` (no alias, no --epoch, no --fence-token)!
    rc, out, _ = _run_coord(["lease", "release", lid, "--json"])
    assert rc == 0 and json.loads(out)["receipt"]["state"] == "released"

    # `lease run <target> --count 1 -- <cmd>` runs foreground command on local target and releases lease cleanly.
    upsert_machine(MachineRecord(alias="local-0", ssh_host="127.0.0.1", machine_type="A2"), path=mpath)
    hq_client_local = HostQueueClient(
        registry=load_machines(path=mpath), transport=transport, host_state_dir=str(hq_state), data_home=data_home
    )
    out_run, err_run = io.StringIO(), io.StringIO()
    rc = coord_main(
        ["lease", "run", "local-0", "--count", "1", "--json", "--", sys.executable, "-c", "import os; print(os.environ['MINDIE_LEASE_ID'])"],
        deps=CoordCliDeps(
            config_home=cfg_home, data_home=data_home, machines_path=mpath,
            host_queue_client=hq_client_local, stdout=out_run, stderr=err_run,
        ),
    )
    assert rc == 0
    run_doc = json.loads(out_run.getvalue())
    assert run_doc["ok"] is True and run_doc["released"] is True


@pytest.mark.tier1
def test_coord_cli_schema_compact_json_rta10_spill_and_lazy_barrel(tmp_path: Path) -> None:
    """PERF-007 / PERF-009 / RTA-10."""
    from mindie_agent.coord.cli import CoordCliDeps, _emit_result
    from mindie_agent.coord.cli import main as coord_main

    # 1. --schema returns valid compact JSON schema (exit 0).
    out, err = io.StringIO(), io.StringIO()
    deps = CoordCliDeps(config_home=tmp_path / "c", data_home=tmp_path / "d", stdout=out, stderr=err)
    rc = coord_main(["lease", "acquire", "--schema"], deps=deps)
    assert rc == 0 and not err.getvalue()
    schema_doc = json.loads(out.getvalue())
    assert schema_doc["schema"] == "mindie-cli-schema/1"
    assert schema_doc["command"] == "mindie-agent lease acquire"
    assert schema_doc["subcommands"] == []
    assert [(item["name"], item.get("required")) for item in schema_doc["positionals"]] == [("alias", True)]
    count = next(option for option in schema_doc["options"] if option["name"] == "--count")
    assert (count["flags"], count["type"]) == (["--count"], "integer")
    assert "default" not in count

    # 2. Compact JSON default (no indent=2 bloat) + RTA-10 DFX keys & bounded snapshot summary on spill.
    small_out = io.StringIO()
    _emit_result({"ok": True, "a": 1, "b": [1, 2]}, as_json=True, human_text="ok", stdout=small_out, data_home=tmp_path / "d")
    raw_small = small_out.getvalue()
    assert raw_small.count("\n") == 1, "coord/cli.py must emit compact single-line JSON!"

    # Oversized probe payload (>16 KiB) with DFX keys + snapshot.
    big_hosts = [
        {
            "alias": f"a3-{i:02d}",
            "reachable": True,
            "hardware": {"machine_type": "A3", "soc_name": "Ascend910C"},
            "devices": [
                {"phy_id": d, "hbm_total_mb": 65536, "hbm_used_mb": 1000, "busy_exclusive": False, "padding": "x" * 120}
                for d in range(8)
            ],
        }
        for i in range(15)
    ]
    probe_payload = {
        "ok": True,
        "command": "probe",
        "op_id": "op-rta10-test",
        "timing_summary": {"total_ms": 123},
        "degraded": False,
        "degraded_reasons": [],
        "effect_state": "not_applied",
        "original_error": None,
        "native_escape_hint": None,
        "reconcile_command": None,
        "retryable": True,
        "snapshot": {"probed_at": "2026-01-01T00:00:00Z", "hosts": big_hosts},
    }
    spill_out = io.StringIO()
    _emit_result(probe_payload, as_json=True, human_text="ok", stdout=spill_out, data_home=tmp_path / "d")
    spilled_doc = json.loads(spill_out.getvalue())
    assert spilled_doc["truncated"] is True
    for dfx_key in (
        "op_id", "timing_summary", "degraded", "degraded_reasons",
        "effect_state", "original_error", "native_escape_hint", "reconcile_command", "retryable",
    ):
        assert dfx_key in spilled_doc, f"Spill dropped required DFX key {dfx_key!r}"
    assert "snapshot" in spilled_doc and spilled_doc["snapshot"]["details_spilled"] is True
    snap_bytes = len(json.dumps(spilled_doc["snapshot"], separators=(",", ":")).encode("utf-8"))
    assert snap_bytes <= 8192
    assert spilled_doc["snapshot"]["hosts"][0]["devices"][0]["hbm_free_mb"] == 64536

    # Spill write OSError -> degraded=True (NOT silent pass).
    blocked_file = tmp_path / "blocked_data_home"
    blocked_file.write_text("not a directory", encoding="utf-8")
    deg_out = io.StringIO()
    _emit_result(probe_payload, as_json=True, human_text="ok", stdout=deg_out, data_home=blocked_file)
    deg_doc = json.loads(deg_out.getvalue())
    assert deg_doc["degraded"] is True
    assert deg_doc["degraded_reasons"]

    # 3. PERF-009: coord/__init__.py uses PEP 562 lazy __getattr__.
    proc = run_owned(ProcessSpec(
        argv=(
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, mindie_agent.coord; "
                "assert 'mindie_agent.coord.cli' not in sys.modules; "
                "assert 'mindie_agent.coord.fleet_probe' not in sys.modules"
            ),
        ),
        cwd=REPO_ROOT,
        env_unset=("PYTHONPATH",),
        deadline=Deadline.from_timeout(10, cleanup_grace_s=0),
    ))
    assert proc.exit_code == 0, f"coord/__init__.py eagerly imported heavy modules:\n{proc.stderr.decode()}"


@pytest.mark.tier0
def test_bug56_utf8_bom_coord_machines_cli_identity_and_legacy_endpoints(tmp_path: Path) -> None:
    """Windows UTF-8 BOM in machines.json, endpoints.json, config.json, and .gitconfig must decode consistently."""
    import json

    from mindie_agent.coord.cli import _read_default_alias, _set_default_alias
    from mindie_agent.coord.identity import _parse_gitconfig_user_name, _read_config_user
    from mindie_agent.coord.machines import (
        MACHINES_SCHEMA_VERSION,
        inspect_legacy_endpoints,
        load_machines,
        migrate_legacy_endpoints,
    )
    from mindie_agent.remote.target import resolve_target

    mp = tmp_path / "machines.json"
    machines_doc = {
        "schema_version": MACHINES_SCHEMA_VERSION,
        "default_alias": "a5burn",
        "machines": {
            "a5burn": {
                "alias": "a5burn",
                "ssh_host": "192.0.2.56",
                "ssh_user": "ops",
                "ssh_port": 2222,
            }
        },
    }
    mp.write_bytes(b"\xef\xbb\xbf" + json.dumps(machines_doc).encode("utf-8"))

    # Parity between remote.target.resolve_target and coord.machines.load_machines + coord.cli helpers.
    resolved = resolve_target("a5burn", machines_path=mp)
    assert resolved.host == "192.0.2.56"
    loaded = load_machines(mp)
    assert loaded.machines["a5burn"].ssh_host == "192.0.2.56"
    assert _read_default_alias(mp) == "a5burn"

    # Re-write with BOM before _set_default_alias to ensure write path handles BOM input too.
    mp.write_bytes(b"\xef\xbb\xbf" + json.dumps(machines_doc).encode("utf-8"))
    assert _set_default_alias(mp, "a5burn") == "a5burn"
    assert _read_default_alias(mp) == "a5burn"

    # Legacy endpoints.json with UTF-8 BOM: inspect + migrate must succeed.
    ep = tmp_path / "endpoints.json"
    ep_doc = {
        "default_alias": "legacybox",
        "endpoints": {
            "legacybox": {"host": "198.51.100.56", "user": "root", "port": 2200},
        },
    }
    ep.write_bytes(b"\xef\xbb\xbf" + json.dumps(ep_doc).encode("utf-8"))
    info = inspect_legacy_endpoints(endpoints_path=ep)
    assert info is not None and info.parse_error is None
    assert info.aliases == ("legacybox",)
    mig_mp = tmp_path / "migrated_machines.json"
    mig = migrate_legacy_endpoints(endpoints_path=ep, machines_path=mig_mp)
    assert "legacybox" in mig.migrated_aliases
    assert load_machines(mig_mp).machines["legacybox"].ssh_host == "198.51.100.56"

    # config.json and .gitconfig with UTF-8 BOM in coord.identity.
    cfg_home = tmp_path / "cfg_home"
    cfg_home.mkdir()
    (cfg_home / "config.json").write_bytes(b'\xef\xbb\xbf{"user": "alice-bom"}')
    assert _read_config_user(cfg_home) == "alice-bom"

    gitconfig = tmp_path / ".gitconfig"
    gitconfig.write_bytes(b"\xef\xbb\xbf[user]\r\n\tname = Bob BOM\r\n")
    assert _parse_gitconfig_user_name(gitconfig) == "Bob BOM"


@pytest.mark.tier0
def test_bug64_image_resolver_detects_colon_delimited_official_cann_images() -> None:
    """BUG-64: official Huawei Ascend CANN images (.../cann:<ver>-...) must detect CANN version and enforce chip floor."""
    from mindie_agent.coord.image_resolver import (
        ImageResolutionError,
        detect_image_cann_version,
        resolve_image,
    )

    assert detect_image_cann_version("quay.io/ascend/cann:8.3.rc1-910b-ubuntu22.04") == "8.3.rc1"
    assert detect_image_cann_version("swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.3.0-950-ubuntu22.04") == "9.3.0"
    assert detect_image_cann_version("quay.io/ascend/cann:26.1.1-a3-ubuntu22.04") == "26.1.1"
    assert detect_image_cann_version("quay.io/ascend/cann:7.0.0-a5-ubuntu22.04") == "7.0.0"
    assert detect_image_cann_version("quay.io/ascend/cann:v8.3.0-a3-ubuntu22.04") == "8.3.0"

    # Below-floor CANN 7.0.0 on A5 (>= 8.2) and A3 (>= 8.0) must fail closed.
    with pytest.raises(ImageResolutionError):
        resolve_image("quay.io/ascend/cann:7.0.0-a5-ubuntu22.04", host_chip="A5")
    with pytest.raises(ImageResolutionError):
        resolve_image("quay.io/ascend/cann:7.0.0-a3-ubuntu22.04", host_chip="A3")

    # Compatible A5 image with CANN 9.3.0 resolves cleanly with detected image_cann.
    ok = resolve_image("swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.3.0-950-ubuntu22.04", host_chip="A5")
    assert ok.image_cann == "9.3.0"


@pytest.mark.tier1
def test_bug74_coord_probe_capacity_preserves_parent_flags_and_zero_subparser_clobbers(
    tmp_path: Path,
) -> None:
    """BUG-74: `coord probe <parent flags> capacity ...` preserves parent flags and no coord subparser clobbers parent dests."""
    import argparse

    from mindie_agent.coord.cli import CoordCliDeps, build_coord_parser
    from mindie_agent.coord.cli import main as coord_main
    from mindie_agent.coord.fleet_probe import PROBE_GLOBAL_DEADLINE_S
    from mindie_agent.coord.machines import MACHINES_SCHEMA_VERSION

    parser = build_coord_parser()

    # 1. Exact repro: parent flags before `capacity` must survive subparser parsing.
    ns_parent = parser.parse_args(
        [
            "probe",
            "--refresh",
            "--timeout",
            "5",
            "--json",
            "--input-file",
            "/tmp/x.json",
            "capacity",
            "--count",
            "1",
        ]
    )
    assert ns_parent.refresh is True
    assert ns_parent.timeout == 5.0
    assert ns_parent.as_json is True
    assert ns_parent.input_file == "/tmp/x.json"
    assert ns_parent.count == 1

    # 2. Defaults remain intact when neither parent nor child supplies the flags.
    ns_default = parser.parse_args(["probe", "capacity", "--count", "1"])
    assert ns_default.refresh is False
    assert ns_default.timeout == PROBE_GLOBAL_DEADLINE_S
    assert ns_default.as_json is False
    assert ns_default.input_file is None

    # 3. Child flags override parent flags without clobbering sibling parent flags.
    ns_override = parser.parse_args(
        ["probe", "--refresh", "--timeout", "5", "capacity", "--count", "2", "--timeout", "9", "--json"]
    )
    assert ns_override.refresh is True
    assert ns_override.timeout == 9.0
    assert ns_override.as_json is True
    assert ns_override.count == 2

    # 4. Exhaustive subparser-clobber invariant across the entire `coord` parser tree.
    clobbers: list[tuple[str, str, object]] = []

    def _walk(p_node: argparse.ArgumentParser, inherited_dests: set[str], path: str) -> None:
        own_dests: set[str] = set()
        for act in p_node._actions:
            if isinstance(act, argparse._SubParsersAction):
                for name, child in act.choices.items():
                    _walk(child, inherited_dests | own_dests, f"{path} {name}")
                continue
            if not act.option_strings or act.dest == "help":
                continue
            if act.dest in inherited_dests and act.default is not argparse.SUPPRESS:
                clobbers.append((path, act.dest, act.default))
            own_dests.add(act.dest)

    _walk(parser, set(), "mindie-agent")
    assert clobbers == [], f"Subparser option(s) clobber parent dest without SUPPRESS: {clobbers}"

    # 5. Live end-to-end `coord_main` honors parent flags before `capacity` (including `--refresh`, `--timeout`, `--json`, `--input-file`).
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    cfg.mkdir()
    mpath.write_text(
        json.dumps(
            {
                "schema_version": MACHINES_SCHEMA_VERSION,
                "default_alias": "a2-0",
                "machines": {
                    "a2-0": {
                        "alias": "a2-0",
                        "ssh_host": "203.0.113.55",
                        "ssh_port": 22,
                        "ssh_user": "tester",
                        "machine_type": "A2",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    override_file = tmp_path / "cap_override.json"
    override_file.write_text(json.dumps({"count": 1}), encoding="utf-8")

    observed_timeouts: list[float] = []
    npu_smi = (
        "+------------------------------------------------------------------------------------------------+\n"
        "| npu-smi 24.1.0                   Version: 24.1.0                                               |\n"
        "+---------------------------+---------------+----------------------------------------------------+\n"
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
        "+===========================+===============+====================================================+\n"
        "| 0     910B4               | OK            | 70.0        40                0    / 0             |\n"
        "| 0                         | 0000:C1:00.0  | 0           0    / 0          1000 / 65536         |\n"
        "+===========================+===============+====================================================+\n"
    )

    def _probe_runner(machine: object, script: str, timeout_s: float, cancel_token: object) -> tuple[int, str, str]:
        observed_timeouts.append(timeout_s)
        return (
            0,
            f"===NPU_SMI===\n{npu_smi}===NPU_SMI_RC===0\n===CPU_MEM===\nCPU_CORES=64\nMEM_TOTAL_KB=268435456\nMEM_AVAIL_KB=200000000\n",
            "",
        )

    out1, err1 = io.StringIO(), io.StringIO()
    rc1 = coord_main(
        ["probe", "a2-0", "--refresh", "--json"],
        deps=CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, probe_runner=_probe_runner, stdout=out1, stderr=err1),
    )
    assert rc1 == 0 and len(observed_timeouts) == 1

    # Now invoke `probe <parent flags> capacity` right after cache warm: `--refresh` MUST re-probe, `--timeout 5` MUST cap timeout <= 5.0,
    # `--input-file` MUST populate count=1, and `--json` MUST emit JSON!
    out2, err2 = io.StringIO(), io.StringIO()
    rc2 = coord_main(
        [
            "probe",
            "--refresh",
            "--timeout",
            "5",
            "--json",
            "--input-file",
            str(override_file),
            "capacity",
        ],
        deps=CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, probe_runner=_probe_runner, stdout=out2, stderr=err2),
    )
    assert rc2 == 0, f"stderr={err2.getvalue()} stdout={out2.getvalue()}"
    assert len(observed_timeouts) == 2, "Parent --refresh before `capacity` must bypass 30s probe cache"
    assert observed_timeouts[-1] <= 5.0, f"Parent --timeout 5 before `capacity` ignored: {observed_timeouts[-1]}"
    doc2 = json.loads(out2.getvalue())
    assert doc2["ok"] is True and doc2["command"] == "probe capacity" and doc2["count"] == 1


@pytest.mark.tier1
def test_host_queue_zipapp_python38_310_compatibility_guard(tmp_path: Path) -> None:
    """#450: HostQueue remote zipapp contains zero unconditional Python 3.10+/3.11+-only stdlib/syntax APIs."""
    import ast
    import io as _io
    import shutil
    import subprocess
    import zipfile

    from mindie_agent.coord.host_queue_client import load_host_queue_payload
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.core.platform import PlatformKind

    # 1. StrEnum compatibility preserves string behavior locally.
    assert isinstance(OutcomeState.SUCCEEDED, str) and str(OutcomeState.SUCCEEDED) == "succeeded"
    assert isinstance(PlatformKind.LINUX, str) and str(PlatformKind.LINUX) == "linux"

    # 2. Inspect EVERY .py file inside the built zipapp for Python 3.8-3.10 incompatibilities.
    payload = load_host_queue_payload()
    assert payload.size_bytes <= 96 * 1024
    forbidden_hits: list[str] = []
    with zipfile.ZipFile(_io.BytesIO(payload.source_bytes), "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".py"):
                continue
            src = zf.read(name).decode("utf-8")
            tree = ast.parse(src, filename=name)
            # Track ImportFrom nodes inside Try blocks or `if TYPE_CHECKING:` branches.
            guarded_imports: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Try) or (
                    isinstance(node, ast.If)
                    and (
                        (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
                        or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
                    )
                ):
                    for body_node in node.body:
                        for sub in ast.walk(body_node):
                            if isinstance(sub, ast.ImportFrom):
                                guarded_imports.add(id(sub))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in ("UTC", "tomllib", "Self", "ExceptionGroup"):
                            forbidden_hits.append(f"{name}:{node.lineno}: import {alias.name}")
                        if alias.name == "StrEnum" and id(node) not in guarded_imports:
                            forbidden_hits.append(f"{name}:{node.lineno}: unguarded StrEnum import")
                elif isinstance(node, ast.Attribute) and node.attr in ("add_note", "removeprefix", "removesuffix"):
                    forbidden_hits.append(f"{name}:{node.lineno}: .{node.attr}()")
                elif isinstance(node, ast.Call):
                    fn = node.func
                    fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fn_name == "dataclass" and any(kw.arg == "slots" for kw in node.keywords):
                        forbidden_hits.append(f"{name}:{node.lineno}: dataclass(slots=...)")
                    if fn_name == "zip" and any(kw.arg == "strict" for kw in node.keywords):
                        forbidden_hits.append(f"{name}:{node.lineno}: zip(strict=...)")
    assert forbidden_hits == [], f"Zipapp contains Python <3.11 incompatible constructs: {forbidden_hits}"

    # 3. Execute zipapp under python3.10 or python3.9 if present on host.
    hq_path = tmp_path / "hq.py"
    hq_path.write_bytes(payload.source_bytes)
    for py_name in ("python3.10", "python3.9"):
        py_bin = shutil.which(py_name)
        if not py_bin:
            continue
        st_dir = str(tmp_path / f"st_{py_name}")
        proc = subprocess.run(
            [py_bin, "-I", str(hq_path)],
            input=json.dumps({"protocol_version": 2, "action": "status", "host_state_dir": st_dir}),
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"{py_name} failed: {proc.stderr}"
        assert json.loads(proc.stdout)["ok"] is True
