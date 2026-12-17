# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive unit and integration tests for Sub-Wave 1.2 coord modules.

Covers:
1. Generic A2/A3 dual-Die (2k, 2k+1) / HCCS / PD / RoCE topology planning (zero site-specific rules).
2. Daemonless lexicographically-ordered `gang_lease` + concurrent atomic rollback & uncertain handling.
3. Zero-NPU cgroup v2 `2048 MiB/worker` `compile_lease` budgeting, env clamping & slot lifecycle.
4. Offline cross-framework `image_resolver` chip/CANN compatibility & mismatch rejection (0 network).
5. Deterministic <10ms zero-NPU, zero-torch-import `python_selector`.
6. <10 KiB `docker_exec` `container_provision` + `/etc/profile.d/mindie-ascend-env.sh` + 1-RTT
   non-root `docker inspect` fast reuse + 2-round parallel `host mesh`.
7. First-class `coord/cli.py` dispatch, `--input-file`, output spill, and global exit codes
   strictly within `{0, 1, 2, 10, 11, 130}` (never `3` or `4`).
"""

from __future__ import annotations

import ast
import io
import json
import os
import shlex
import shutil
import stat
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import (
    ALLOWED_COORD_EXIT_CODES,
    ASCEND_ENV_PROFILE_PATH,
    COMPILE_MEMORY_PER_WORKER_MB,
    LEASE_RECEIPT_SCHEMA_VERSION,
    OUTPUT_SPILL_THRESHOLD_BYTES,
    PIP_CONSTRAINT_PATH,
    PREFLIGHT_SCRIPT_MAX_BYTES,
    PROVISION_SCRIPT_MAX_BYTES,
    ChipFamily,
    CompileLeaseSpec,
    ContainerBinding,
    ContainerProvisionSpec,
    CoordCliDeps,
    FleetProbeSnapshot,
    GangLeaseSpec,
    HardwareSummary,
    HostProbeResult,
    HostQueueClient,
    HostQueueError,
    ImageResolutionError,
    LeaseReceipt,
    LocalHostQueueTransport,
    MachineRecord,
    NpuDeviceState,
    PlacementConstraints,
    TopologyPlanError,
    acquire_compile_lease,
    acquire_gang_lease,
    bind_container,
    build_compile_budget,
    build_fast_reuse_probe_script,
    build_host_preflight_script,
    build_provision_script,
    cli_main,
    compute_compile_budget_linux,
    compute_compile_env_clamp,
    dispatch_compile_lease,
    evaluate_fast_reuse,
    extract_pip_constraints,
    inspect_container,
    load_machines,
    normalize_coord_exit_code,
    parse_docker_images_output,
    parse_host_preflight_output,
    plan_gang,
    plan_topology,
    provision_container,
    release_compile_lease,
    release_gang_lease,
    remove_container,
    render_ascend_env_profile,
    render_remote_python_selector_snippet,
    resolve_image,
    select_python,
    setup_host_mesh,
    upsert_machine,
    validate_user_env,
)
from mindie_agent.coord.container_provision import ContainerProvisionError, _extract_json_sentinel
from mindie_agent.coord.lease_manager import RemoteManagedJobBridge
from mindie_agent.coord.machines import machine_to_target_spec
from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    ExitCode,
    PreconditionError,
    ProcessSpec,
    run_owned,
)
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote.auth import INSTALL_PUBLIC_KEY_SH
from mindie_agent.remote.ssh_pool import get_rpc_pool

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------
_FAKE_CID_64 = "a" * 64
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate all config/data/home/cache env vars so tests never pollute host paths."""
    home = tmp_path / "home"
    cfg = tmp_path / "config"
    data = tmp_path / "data"
    home.mkdir(exist_ok=True)
    cfg.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    for key, val in {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(cfg),
        "XDG_DATA_HOME": str(data),
        "MINDIE_CONFIG_HOME": str(cfg),
        "MINDIE_DATA_HOME": str(data),
        "MINDIE_USER": "testops",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.delenv("MINDIE_PYTHON", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)


@pytest.fixture
def loopback_ssh(
    tmp_path: Path, isolated_env: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    if os.name != "posix":
        pytest.skip("POSIX SSH command fixture")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text('#!/bin/sh\nfor arg do command=$arg; done\nexec /bin/sh -c "$command"\n', encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("SUBREAPER_JOBS_DIR", str(isolated_env / "jobs"))
    write_queue_probe_commands(ssh, "")
    try:
        yield ssh
    finally:
        get_rpc_pool().close_all()


def write_queue_probe_commands(ssh: Path, npu_smi_text: str) -> None:
    npu_smi = ssh.with_name("npu-smi")
    npu_smi.write_text(
        f"#!/bin/sh\n[ \"$#\" -eq 1 ] && [ \"$1\" = info ] || exit 97\n"
        f"printf '%s' {shlex.quote(npu_smi_text)}\n",
        encoding="utf-8",
    )
    npu_smi.chmod(0o755)
    ss = ssh.with_name("ss")
    ss.write_text('#!/bin/sh\n[ "$#" -eq 1 ] && [ "$1" = -ltnH ]\n', encoding="utf-8")
    ss.chmod(0o755)


def install_ssh_fault_relay(ssh: Path) -> Path:
    """Forward RPCs to the real worker with faults selected by a file next to SSH."""
    relay = ssh.with_name("rpc-relay.py")
    relay.write_text(
        """import os
import signal
import struct
import sys
from pathlib import Path

from mindie_agent.core.api import SpawnSpec, spawn_owned
from mindie_agent.remote.api import RpcStreamType
from mindie_agent.remote.ssh_pool import (
    decode_frame_from_stream, decode_frame_payload, encode_frame, encode_json_frame,
)

fault_path = Path(__file__).with_name("ssh-fault")
input_stream = sys.stdin.buffer
output_stream = sys.stdout.buffer

def send(wire):
    output_stream.write(wire)
    output_stream.flush()

with spawn_owned(SpawnSpec(argv=("/bin/sh", "-c", sys.argv[2]), stderr_pipe=False)) as worker:
    # The worker bootstrap reads its compressed source before emitting the ready frame.
    prefix = input_stream.read(4)
    (size,) = struct.unpack("!I", prefix)
    worker.stdin.write(prefix + input_stream.read(size))
    worker.stdin.flush()
    send(encode_frame(decode_frame_from_stream(worker.stdout)))
    while True:
        try:
            frame = decode_frame_from_stream(input_stream)
        except EOFError:
            break
        request, _ = decode_frame_payload(frame)
        op = request.get("op")
        fault = fault_path.read_text().strip() if fault_path.exists() else ""
        if op == "subreaper.wait_event" and fault.startswith("interrupt"):
            fault_path.with_name("interrupted-job").write_text(request["params"]["job_id"])
            os.kill(int(sys.argv[1]), signal.SIGINT)
            continue
        if op == "subreaper.stop" and fault == "interrupt-disconnect":
            sys.exit(255)
        if op == "subreaper.stop" and fault == "interrupt-invalid-receipt":
            response = {"ok": True, "result": True}
        elif op == "subreaper.go" and fault == "reject-go":
            response = {
                "ok": False, "error_code": "dispatch_not_sent",
                "error_message": "SSH relay rejected go before delivery",
                "submission_state": "not_sent",
            }
        else:
            worker.stdin.write(encode_frame(frame))
            worker.stdin.flush()
            if frame.stream_type is RpcStreamType.RPC_REQ:
                send(encode_frame(decode_frame_from_stream(worker.stdout)))
            continue
        send(encode_json_frame(RpcStreamType.RPC_RESP, frame.req_id, response))
""",
        encoding="utf-8",
    )
    argv = shlex.join((sys.executable, str(relay), str(os.getpid())))
    ssh.write_text(
        f'#!/bin/sh\nfor arg do command=$arg; done\n'
        f'PYTHONPATH={shlex.quote(str(REPO_ROOT))} exec {argv} "$command"\n',
        encoding="utf-8",
    )
    return ssh.with_name("ssh-fault")


def _make_device(
    phy_id: int,
    *,
    chip_family: ChipFamily = "A3",
    busy: bool = False,
    hbm_used_mb: int = 1024,
    hbm_total_mb: int = 65536,
    vram_free_observed: bool = True,
    hbm_probe_error: str | None = None,
    health: str = "OK",
) -> NpuDeviceState:
    soc_map = {"A3": "Ascend910C", "A2": "Ascend910B4", "A5": "Ascend950DT", "310P": "Ascend310P3"}
    is_a3 = chip_family == "A3"
    return NpuDeviceState(
        npu_id=phy_id // 2 if is_a3 else phy_id,
        chip_id=phy_id % 2 if is_a3 else 0,
        phy_id=phy_id,
        package_id=phy_id // 2 if is_a3 else phy_id,
        chip_family=chip_family,
        soc_name=soc_map.get(chip_family, "Ascend310P3"),
        health=health,
        temp_c=42,
        power_w=75.0,
        thermal_throttle=False,
        aicore_util_pct=80 if busy else 0,
        hbm_used_mb=hbm_used_mb,
        hbm_total_mb=hbm_total_mb,
        vram_free_observed=vram_free_observed,
        hbm_probe_error=hbm_probe_error,
        processes=(),
        busy_exclusive=busy or (not vram_free_observed) or (hbm_probe_error is not None),
        foreign_pids=(),
    )


def _make_host_probe(
    alias: str,
    ssh_host: str,
    devices: tuple[NpuDeviceState, ...],
    *,
    ssh_port: int = 22,
    chip_family: ChipFamily = "A3",
    reachable: bool = True,
    cpu_cores: int | None = 64,
    memory_total_mb: int | None = 262144,
    memory_avail_mb: int | None = 196608,
) -> HostProbeResult:
    hw = (
        HardwareSummary(
            machine_type=chip_family,
            soc_name="Ascend910C" if chip_family == "A3" else "Ascend910B4",
            npu_count=len(devices) // 2 if chip_family == "A3" else len(devices),
            die_count=len(devices),
            hbm_per_die_mb=65536,
            cpu_cores=cpu_cores,
            memory_total_mb=memory_total_mb,
            memory_avail_mb=memory_avail_mb,
        )
        if reachable
        else None
    )
    return HostProbeResult(
        alias=alias,
        canonical_host_id=f"{ssh_host}:{ssh_port}",
        reachable=reachable,
        probed_at="2026-11-29T00:00:00Z",
        latency_ms=15,
        hardware=hw,
        devices=devices if reachable else (),
        error_code=None if reachable else "ssh_unreachable",
        error_message=None if reachable else "connection refused",
    )


def _make_snapshot(*hosts: HostProbeResult) -> FleetProbeSnapshot:
    return FleetProbeSnapshot(
        probed_at="2026-11-29T00:00:00Z", from_cache=False, cache_age_s=0.0, deadline_exceeded=False, hosts=tuple(hosts)
    )


def _make_fake_python_env(
    root: Path,
    name: str,
    *,
    py_ver: str = "3.11",
    dists: Mapping[str, str] = (),
    fake_wrapper: bool = False,
) -> Path:
    env_dir = root / name
    bin_dir = env_dir / "bin"
    sp_dir = env_dir / "lib" / f"python{py_ver}" / "site-packages"
    bin_dir.mkdir(parents=True, exist_ok=True)
    sp_dir.mkdir(parents=True, exist_ok=True)

    py_bin = bin_dir / "python3"
    if fake_wrapper:
        py_bin.write_text("#!/bin/sh\n# mindie-fake-python rewrite -I to -s\nexec /usr/bin/python3 \"$@\"\n")
    else:
        py_bin.write_text("#!/bin/sh\nexit 0\n")
    py_bin.chmod(0o755)

    for pkg_name, pkg_ver in dict(dists).items():
        dist_dir = sp_dir / f"{pkg_name.replace('-', '_')}-{pkg_ver}.dist-info"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: {pkg_ver}\n",
            encoding="utf-8",
        )
    return py_bin


# ---------------------------------------------------------------------------
# 1. Topology Planner Tests (A2/A3 dual-Die, HCCS, PD, RoCE, zero S0-S3)
# ---------------------------------------------------------------------------
def test_topology_same_npu_dual_die_a3_prefers_pow2_contiguous_and_never_splits() -> None:
    # A3 host with busy die 5 (breaks package 2: dies 4,5) and free packages 0(0,1), 1(2,3), 3(6,7).
    devs = tuple(
        _make_device(i, chip_family="A3", busy=(i == 5))
        for i in range(8)
    )
    snap = _make_snapshot(_make_host_probe("a3-0", "198.51.100.10", devs, chip_family="A3"))

    plan = plan_topology(snap, strategy="same_npu_dual_die", total_count=4)
    assert len(plan.nodes) == 1
    node = plan.nodes[0]
    assert node.allowed_phy_ids == (0, 1, 2, 3)
    assert node.is_dual_die_aligned is True
    assert node.is_contiguous_pow2 is True

    # If only unpaired dies (0, 2, 4, 6) are free, same_npu_dual_die MUST reject (never split package).
    unpaired_devs = tuple(
        _make_device(i, chip_family="A3", busy=(i % 2 == 1))
        for i in range(8)
    )
    snap_unpaired = _make_snapshot(_make_host_probe("a3-unpaired", "198.51.100.11", unpaired_devs, chip_family="A3"))
    with pytest.raises(TopologyPlanError) as exc_info:
        plan_topology(snap_unpaired, strategy="same_npu_dual_die", total_count=2)
    assert exc_info.value.error_code == "resource_unavailable"
    assert not exc_info.value.is_usage_error

    # Odd count is a usage error (CLI exit code 2).
    with pytest.raises(TopologyPlanError) as odd_exc:
        plan_topology(snap, strategy="same_npu_dual_die", total_count=3)
    assert odd_exc.value.is_usage_error is True

    # A2 host cannot satisfy same_npu_dual_die.
    a2_devs = tuple(_make_device(i, chip_family="A2") for i in range(8))
    snap_a2 = _make_snapshot(_make_host_probe("a2-0", "198.51.100.20", a2_devs, chip_family="A2"))
    with pytest.raises(TopologyPlanError) as a2_exc:
        plan_topology(snap_a2, strategy="same_npu_dual_die", total_count=2)
    assert a2_exc.value.error_code == "resource_unavailable"


def test_topology_intra_node_hccs_supports_arbitrary_odd_and_even_counts() -> None:
    # A3 host with 16 dies; verify arbitrary counts like 1, 3, 5, 7, 12 all succeed (zero S0-S3 bans).
    a3_devs = tuple(_make_device(i, chip_family="A3", busy=(i == 1)) for i in range(16))
    snap = _make_snapshot(_make_host_probe("a3-big", "203.0.113.10", a3_devs, chip_family="A3"))

    # Requesting 3 dies on A3 should pick an intact pair (2,3) + unpaired single (0) instead of breaking pair (4,5)!
    plan3 = plan_topology(snap, strategy="intra_node_hccs", total_count=3)
    assert len(plan3.nodes) == 1
    assert plan3.nodes[0].allowed_phy_ids == (0, 2, 3)

    for n in (1, 5, 7, 12):
        plan_n = plan_topology(snap, strategy="intra_node_hccs", total_count=n)
        assert len(plan_n.nodes) == 1
        assert len(plan_n.nodes[0].allowed_phy_ids) == n

    # A2 host with arbitrary count 3 selects contiguous [0,1,2].
    a2_devs = tuple(_make_device(i, chip_family="A2") for i in range(8))
    snap_a2 = _make_snapshot(_make_host_probe("a2-0", "203.0.113.20", a2_devs, chip_family="A2"))
    plan_a2 = plan_topology(snap_a2, strategy="intra_node_hccs", total_count=3)
    assert plan_a2.nodes[0].allowed_phy_ids == (0, 1, 2)


def test_topology_disaggregated_pd_same_host_and_multi_host() -> None:
    # Same-host disjoint PD split (low latency inner test).
    devs_8 = tuple(_make_device(i, chip_family="A3") for i in range(8))
    snap_one = _make_snapshot(_make_host_probe("a3-0", "192.0.2.100", devs_8, chip_family="A3"))
    plan_same = plan_topology(
        snap_one,
        strategy="disaggregated_pd_pair",
        prefill_count=2,
        decode_count=4,
    )
    assert len(plan_same.nodes) == 2
    p_node, d_node = plan_same.nodes
    assert p_node.role == "prefill" and d_node.role == "decode"
    assert p_node.alias == d_node.alias == "a3-0"
    assert set(p_node.allowed_phy_ids).isdisjoint(set(d_node.allowed_phy_ids))
    assert len(p_node.allowed_phy_ids) == 2 and len(d_node.allowed_phy_ids) == 4
    assert p_node.is_dual_die_aligned and d_node.is_dual_die_aligned

    # Multi-host asymmetric PD: host A has 2 free, host B has 4 free, prefill=2 decode=4.
    devs_2free = tuple(_make_device(i, chip_family="A2", busy=(i >= 2)) for i in range(8))
    devs_4free = tuple(_make_device(i, chip_family="A2", busy=(i >= 4)) for i in range(8))
    snap_two = _make_snapshot(
        _make_host_probe("a2-small", "192.0.2.11", devs_2free, chip_family="A2"),
        _make_host_probe("a2-large", "192.0.2.12", devs_4free, chip_family="A2"),
    )
    spec = GangLeaseSpec(
        hosts=("a2-small", "a2-large"),
        total_count=6,
        topology="disaggregated_pd_pair",
        prefill_count=2,
        decode_count=4,
    )
    plan_multi = plan_gang(snap_two, spec)
    assert len(plan_multi.nodes) == 2
    assert plan_multi.nodes[0].role == "prefill" and plan_multi.nodes[0].alias == "a2-small"
    assert plan_multi.nodes[1].role == "decode" and plan_multi.nodes[1].alias == "a2-large"


def test_topology_multi_node_roce_symmetric_and_asymmetric_waterfill() -> None:
    devs_8 = tuple(_make_device(i, chip_family="A2") for i in range(8))
    devs_4 = tuple(_make_device(i, chip_family="A2", busy=(i >= 4)) for i in range(8))
    snap = _make_snapshot(
        _make_host_probe("node-b", "198.51.100.101", devs_8, chip_family="A2"),
        _make_host_probe("node-a", "198.51.100.100", devs_8, chip_family="A2"),
    )
    # Symmetric 2x4 with deterministic canonical_host_id tie-break (node-a before node-b).
    sym = plan_topology(snap, strategy="multi_node_roce", total_count=8)
    assert sym.symmetric is True
    assert [n.alias for n in sym.nodes] == ["node-a", "node-b"]
    assert [n.nproc_per_node for n in sym.nodes] == [4, 4]

    # Asymmetric water-fill (8 + 4 free, requesting 10 -> 8 + 2).
    snap_asym = _make_snapshot(
        _make_host_probe("node-small", "198.51.100.100", devs_4, chip_family="A2"),
        _make_host_probe("node-big", "198.51.100.101", devs_8, chip_family="A2"),
    )
    asym = plan_topology(snap_asym, strategy="multi_node_roce", total_count=10)
    assert asym.symmetric is False
    assert [(n.alias, n.nproc_per_node) for n in asym.nodes] == [("node-big", 8), ("node-small", 2)]


def test_topology_fail_closed_filters_and_reserved_env_guard_and_zero_site_hardcodes() -> None:
    # Unobserved VRAM, low HBM, insufficient CPU/RAM must all fail closed with structured reasons.
    h_unobs = _make_host_probe(
        "h-unobs", "203.0.113.1", (_make_device(0, vram_free_observed=False),), chip_family="A2"
    )
    h_low_hbm = _make_host_probe(
        "h-low-hbm", "203.0.113.2", (_make_device(0, hbm_used_mb=55000, hbm_total_mb=65536),), chip_family="A2"
    )
    h_low_cpu = _make_host_probe(
        "h-low-cpu", "203.0.113.3", (_make_device(0),), chip_family="A2", cpu_cores=4
    )
    snap = _make_snapshot(h_unobs, h_low_hbm, h_low_cpu)
    with pytest.raises(TopologyPlanError) as exc_info:
        plan_topology(
            snap,
            strategy="intra_node_hccs",
            total_count=1,
            constraints=PlacementConstraints(per_die_hbm_mb=32768, min_cpu_cores=16),
        )
    reasons = {sf.alias: sf.reason for sf in exc_info.value.shortfalls}
    assert "vram_free_observed=False" in reasons["h-unobs"]
    assert "hbm_free_mb=" in reasons["h-low-hbm"]
    assert "cpu_cores=4 < min_cpu_cores=16" in reasons["h-low-cpu"]

    # validate_user_env rejects reserved keys/prefixes.
    assert validate_user_env({"FOO": "bar"}) == (("FOO", "bar"),)
    for bad_key in (
        "ASCEND_RT_VISIBLE_DEVICES",
        "MINDIE_SERVICE_PORT",
        "MINDIE_PYTHON",
        "REMOTE_DEV_JOB_TOKEN",
    ):
        with pytest.raises(ValueError, match="Reserved environment variable"):
            validate_user_env({bad_key: "override"})

    # Source hygiene: zero hardcoded S0/S1/S2/S3 site-specific logic in topology_planner.py.
    topo_src = Path('mindie_agent/coord/topology_planner.py').read_text(encoding="utf-8")
    for banned in ("allocate_s1", "allocate_s2", "allocate_s3", "S0", "S1", "S2", "S3"):
        assert banned not in topo_src


# ---------------------------------------------------------------------------
# 2. Gang Lease Tests (Lexicographical Order + Atomic Rollback + Uncertain)
# ---------------------------------------------------------------------------
class _MultiHostLocalTransport:
    """Routes each machine alias to its own isolated LocalHostQueueTransport state_dir."""

    def __init__(
        self,
        base_dir: Path,
        *,
        hooks_by_alias: Mapping[str, Mapping[str, Any]] | None = None,
        fail_acquire_alias: str | None = None,
        fail_acquire_mode: str = "queued",
        fail_release_aliases: set[str] | None = None,
    ) -> None:
        self.base_dir = base_dir
        self.hooks_by_alias = hooks_by_alias or {}
        self.fail_acquire_alias = fail_acquire_alias
        self.fail_acquire_mode = fail_acquire_mode
        self.fail_release_aliases = fail_release_aliases or set()
        self.calls: list[tuple[str, str, str]] = []  # (canonical_host_id, alias, action)
        self._lock = threading.Lock()
        self._transports: dict[str, LocalHostQueueTransport] = {}

    def _for_alias(self, alias: str) -> LocalHostQueueTransport:
        if alias not in self._transports:
            self._transports[alias] = LocalHostQueueTransport(
                test_hooks=self.hooks_by_alias.get(alias, {})
            )
        return self._transports[alias]

    def invoke(
        self,
        machine: MachineRecord,
        *,
        payload: Any,
        host_state_dir: str,
        request: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        action = str(request.get("action", ""))
        with self._lock:
            self.calls.append((machine.canonical_host_id, machine.alias, action))

        host_dir = str(self.base_dir / machine.alias)
        per_host_req = {**request, "host_state_dir": host_dir}
        per_host_req.pop("db_path", None)

        if action == "submit-acquire" and machine.alias == self.fail_acquire_alias:
            if self.fail_acquire_mode == "timeout":
                raise TimeoutError(f"simulated timeout on {machine.alias}")
            if self.fail_acquire_mode == "error":
                raise HostQueueError("lease_busy", f"simulated busy on {machine.alias}")
            if self.fail_acquire_mode == "queued":
                busy_lines = [
                    "+------------------------------------------------------------------------------------------------+",
                    "| npu-smi 24.1.0                   Version: 24.1.0                                               |",
                    "+---------------------------+---------------+----------------------------------------------------+",
                    "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
                    "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
                    "+===========================+===============+====================================================+",
                ]
                for idx in range(4):
                    busy_lines.append(
                        f"| {idx:<5} 910B4               | OK            | 120.0       60                0    / 0             |"
                    )
                    busy_lines.append(
                        f"| 0                         | 0000:C{idx}:00.0 | 85          0    / 0          48000/ 65536         |"
                    )
                    busy_lines.append(
                        "+---------------------------+---------------+----------------------------------------------------+"
                    )
                self._for_alias(machine.alias)._test_hooks["_test_npu_smi_text"] = "\n".join(busy_lines) + "\n"

        if action == "release" and machine.alias in self.fail_release_aliases:
            raise TimeoutError(f"simulated rollback disconnect on {machine.alias}")

        result = self._for_alias(machine.alias).invoke(
            machine,
            payload=payload,
            host_state_dir=host_dir,
            request=per_host_req,
            timeout_s=timeout_s,
        )
        if "host_state_dir" in result:
            result["host_state_dir"] = host_state_dir
        return result


def _a2_free_4_hooks() -> dict[str, Any]:
    npu_lines = [
        "+------------------------------------------------------------------------------------------------+",
        "| npu-smi 24.1.0                   Version: 24.1.0                                               |",
        "+---------------------------+---------------+----------------------------------------------------+",
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
        "+===========================+===============+====================================================+",
    ]
    for i in range(4):
        npu_lines.append(
            f"| {i:<5} 910B4               | OK            | 65.0        42                0    / 0             |"
        )
        npu_lines.append(
            f"| 0                         | 0000:C{i}:00.0 | 0           0    / 0          1024 / 65536         |"
        )
        npu_lines.append(
            "+---------------------------+---------------+----------------------------------------------------+"
        )
    npu_lines.append("| No running processes found in NPU 0..3                                                         |")
    return {
        "_test_npu_smi_text": "\n".join(npu_lines) + "\n",
        "_test_listening_ports": [],
    }


def test_gang_lease_lexicographical_order_and_full_receipt(tmp_path: Path) -> None:
    m_z = MachineRecord(alias="node-z", ssh_host="192.0.2.30", ssh_port=22, machine_type="A2")
    m_a = MachineRecord(alias="node-a", ssh_host="192.0.2.10", ssh_port=22, machine_type="A2")
    m_m = MachineRecord(alias="node-m", ssh_host="192.0.2.20", ssh_port=22, machine_type="A2")
    machines = {m.alias: m for m in (m_z, m_a, m_m)}

    devs = tuple(_make_device(i, chip_family="A2") for i in range(4))
    snap = _make_snapshot(
        _make_host_probe("node-z", "192.0.2.30", devs, chip_family="A2"),
        _make_host_probe("node-a", "192.0.2.10", devs, chip_family="A2"),
        _make_host_probe("node-m", "192.0.2.20", devs, chip_family="A2"),
    )
    transport = _MultiHostLocalTransport(
        tmp_path / "hq_ok",
        hooks_by_alias={alias: _a2_free_4_hooks() for alias in machines},
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(tmp_path / "hq_ok"))

    # Pass hosts in UNSORTED reverse order; acquire MUST execute in strict ascending canonical_host_id order!
    spec = GangLeaseSpec(
        hosts=("node-z", "node-m", "node-a"),
        total_count=6,
        topology="multi_node_roce",
        service_port_per_node=1,
        owner="alice",
    )
    receipt = acquire_gang_lease(spec, client=client, machines=machines, snapshot=snap)

    acq_order = [cid for cid, _, act in transport.calls if act == "submit-acquire"]
    assert acq_order == ["alias:node-a:22", "alias:node-m:22", "alias:node-z:22"]

    assert receipt.schema_version == LEASE_RECEIPT_SCHEMA_VERSION
    assert receipt.mode == "gang"
    assert receipt.state == "active"
    assert receipt.nnodes == 3
    assert receipt.master_addr == "192.0.2.10"
    assert receipt.master_port is not None and 30000 <= receipt.master_port <= 45999
    assert [n.node_rank for n in receipt.nodes] == [0, 1, 2]
    assert [n.nproc_per_node for n in receipt.nodes] == [2, 2, 2]

    # Cleanly release all member nodes.
    ok, unreleased = release_gang_lease(receipt, client=client, machines=machines)
    assert ok is True
    assert unreleased == ()


def test_gang_lease_atomic_rollback_on_later_host_failure(tmp_path: Path) -> None:
    m_a = MachineRecord(alias="node-a", ssh_host="192.0.2.10", ssh_port=22, machine_type="A2")
    m_b = MachineRecord(alias="node-b", ssh_host="192.0.2.20", ssh_port=22, machine_type="A2")
    m_c = MachineRecord(alias="node-c", ssh_host="192.0.2.30", ssh_port=22, machine_type="A2")
    machines = {m.alias: m for m in (m_a, m_b, m_c)}

    devs = tuple(_make_device(i, chip_family="A2") for i in range(4))
    snap = _make_snapshot(
        _make_host_probe("node-c", "192.0.2.30", devs, chip_family="A2"),
        _make_host_probe("node-b", "192.0.2.20", devs, chip_family="A2"),
        _make_host_probe("node-a", "192.0.2.10", devs, chip_family="A2"),
    )

    # Case 1: 3rd host (node-c) fails with HostQueueError -> node-a and node-b MUST both roll back!
    transport = _MultiHostLocalTransport(
        tmp_path / "hq_rb",
        hooks_by_alias={alias: _a2_free_4_hooks() for alias in machines},
        fail_acquire_alias="node-c",
        fail_acquire_mode="error",
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(tmp_path / "hq_rb"))
    spec = GangLeaseSpec(
        hosts=("node-c", "node-a", "node-b"),
        total_count=6,
        topology="multi_node_roce",
        owner="alice",
    )
    receipt = acquire_gang_lease(spec, client=client, machines=machines, snapshot=snap)
    assert receipt.state == "released"
    assert receipt.submission_state == "confirmed"
    assert receipt.resources_released is True
    assert receipt.next is not None
    assert receipt.next.action == "retry_safe"
    assert receipt.next.allow_blind_resubmit is True

    released_aliases = {alias for _, alias, act in transport.calls if act == "release"}
    assert released_aliases == {"node-a", "node-b"}

    # Verify zero active leases remain in node-a and node-b HostQueue SQLite DBs!
    for alias in ("node-a", "node-b"):
        st = client.status(machines[alias])
        active_leases = [item for item in st["leases"] if item["state"] == "active"]
        assert active_leases == []

    # Case 1b: 3rd host returns `queued` -> rolls back node-a, node-b, AND queued node-c!
    transport_q = _MultiHostLocalTransport(
        tmp_path / "hq_rb_q",
        hooks_by_alias={alias: _a2_free_4_hooks() for alias in machines},
        fail_acquire_alias="node-c",
        fail_acquire_mode="queued",
    )
    client_q = HostQueueClient(transport=transport_q, host_state_dir=str(tmp_path / "hq_rb_q"))
    rec_q = acquire_gang_lease(spec, client=client_q, machines=machines, snapshot=snap)
    assert rec_q.state == "released" and rec_q.resources_released is True
    assert {alias for _, alias, act in transport_q.calls if act == "release"} == {
        "node-a",
        "node-b",
        "node-c",
    }

    # Case 2: Rollback fails on node-a -> MUST report uncertain & forbid blind resubmit!
    transport_unc = _MultiHostLocalTransport(
        tmp_path / "hq_unc",
        hooks_by_alias={alias: _a2_free_4_hooks() for alias in machines},
        fail_acquire_alias="node-c",
        fail_acquire_mode="error",
        fail_release_aliases={"node-a"},
    )
    client_unc = HostQueueClient(transport=transport_unc, host_state_dir=str(tmp_path / "hq_unc"))
    rec_unc = acquire_gang_lease(
        spec, client=client_unc, machines=machines, snapshot=snap, rollback_retries=1
    )
    assert rec_unc.submission_state == "uncertain"
    assert rec_unc.resources_released is False
    assert rec_unc.next is not None
    assert rec_unc.next.action == "inspect_remote"
    assert rec_unc.next.allow_blind_resubmit is False
    assert any("node-a:" in u for u in rec_unc.next.unreleased_leases)


# ---------------------------------------------------------------------------
# 3. Compile Lease Tests (cgroup v2 2048 MiB/worker + slot acquire/release)
# ---------------------------------------------------------------------------
def test_compile_lease_cgroup_v2_budget_and_env_clamp() -> None:
    meminfo = "MemTotal:       67108864 kB\nMemAvailable:   67108864 kB\n"
    # cgroup memory.max = 16 GiB, memory.current = 2 GiB, cpu.max = 8 cores:
    # 10% headroom => int(16384 * 0.9) - 2048 = 12697 MiB => 12697 // 2048 = 6 workers.
    # Across max_slots=4 => jobs_per_slot = 6 // 4 = 1.
    raw = compute_compile_budget_linux(
        requested_slots=2,
        max_slots=4,
        meminfo_text=meminfo,
        cgroup_memory_max=str(16 * 1024 * 1024 * 1024),
        cgroup_memory_current=str(2 * 1024 * 1024 * 1024),
        cgroup_cpu_max="800000 100000",
        cpu_count=32,
    )
    assert COMPILE_MEMORY_PER_WORKER_MB == 2048
    assert raw["memory_limit_mb"] == 12697
    assert raw["cpu_quota_cores"] == 8.0
    assert raw["total_workers"] == 6
    assert raw["jobs_per_slot"] == 1

    # Higher cgroup budget: 64 GiB memory, 16 cores => 16 workers / 4 slots = 4 jobs/slot.
    budget = build_compile_budget(
        requested_slots=2,
        meminfo_text=meminfo,
        cgroup_memory_max="max",
        cgroup_cpu_max="1600000 100000",
        cpu_count=32,
    )
    assert budget is not None
    assert budget.jobs_per_slot == 4
    assert budget.max_jobs == 8

    # Clamp user_max_jobs = 32 down to 8, and user_max_jobs = 3 stays at 3.
    env_clamped, n_clamped = compute_compile_env_clamp(budget, user_max_jobs=32)
    assert n_clamped == 8
    assert env_clamped == {
        "MAX_JOBS": "8",
        "MINDIE_BUILD_JOBS": "8",
        "CMAKE_BUILD_PARALLEL_LEVEL": "8",
    }
    env_small, n_small = compute_compile_env_clamp(budget, user_max_jobs=3)
    assert n_small == 3 and env_small["MAX_JOBS"] == "3"

    # Insufficient memory (< 2048 MiB) returns None budget.
    tiny = build_compile_budget(
        requested_slots=1,
        meminfo_text=meminfo,
        cgroup_memory_max=str(1500 * 1024 * 1024),
        cgroup_memory_current="0",
        cgroup_cpu_max="400000 100000",
        cpu_count=8,
    )
    assert tiny is None


def test_compile_lease_slot_acquire_release_and_subreaper_dispatch(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    machine = MachineRecord(alias="build-0", ssh_host="192.0.2.101", ssh_port=22, machine_type="A3")
    state_dir = tmp_path / "hq_compile"
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": "",
            "_test_listening_ports": [],
            "_test_compile_budget": {
                "memory_limit_mb": 32768,
                "cpu_quota_cores": 16.0,
                "total_workers": 16,
                "jobs_per_slot": 4,
            },
        }
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(state_dir))

    # Acquire 2 slots, clamp user_max_jobs=16 -> 8.
    spec = CompileLeaseSpec(
        host_alias="build-0",
        command=(
            "/bin/sh",
            "-c",
            'printf "%s\\n" "$MAX_JOBS" "$MINDIE_BUILD_JOBS" "$CMAKE_BUILD_PARALLEL_LEVEL"',
        ),
        cwd=str(tmp_path),
        slots=2,
        owner="alice",
        user_max_jobs=16,
    )
    acq = acquire_compile_lease(spec, client=client, machine=machine)
    assert acq.receipt.mode == "compile"
    assert acq.receipt.state == "active"
    assert acq.receipt.allowed_phy_ids == ()
    assert acq.clamped_jobs == 8
    assert acq.compile_env["CMAKE_BUILD_PARALLEL_LEVEL"] == "8"

    # Requesting 3 more slots exceeds DEFAULT_MAX_COMPILE_SLOTS=4 -> queued.
    spec_over = CompileLeaseSpec(host_alias="build-0", command=("make",), slots=3, owner="bob")
    acq_over = acquire_compile_lease(spec_over, client=client, machine=machine)
    assert acq_over.receipt.state == "queued"

    # Release first lease -> HostQueue immediately promotes queued 3-slot lease to active!
    rel = release_compile_lease(acq.receipt, client=client, machine=machine, quiet=True)
    assert rel.state == "released" and rel.resources_released is True
    promoted = [
        item for item in client.status(machine)["leases"]
        if item["lease_id"] == acq_over.receipt.lease_id
    ][0]
    assert promoted["state"] == "active" and promoted["fence_token"] > 0
    client.release(
        machine,
        lease_id=promoted["lease_id"],
        coordination_epoch=acq_over.receipt.coordination_epoch,
        fence_token=promoted["fence_token"],
        quiet=True,
    )

    fault_path = install_ssh_fault_relay(loopback_ssh)
    bridge = RemoteManagedJobBridge()
    target = machine_to_target_spec(machine, cwd=str(tmp_path))
    dispatched = dispatch_compile_lease(spec, subreaper=bridge, client=client, machine=machine)
    assert dispatched.clamped_jobs == 8
    assert dispatched.lease_attachment.lease_id == dispatched.receipt.lease_id
    observed = bridge.wait_with_receipt(target, dispatched.job_id, timeout_s=10)
    assert (observed.job_id, observed.state, observed.exit_code) == (dispatched.job_id, "completed", 0)
    assert observed.stdout.splitlines() == ["8", "8", "8"]
    assert observed.exit_hooks_receipt is not None
    (hook,) = observed.exit_hooks_receipt["hooks"]
    assert (hook["kind"], hook["status"], hook["effective_quiet"]) == ("hostqueue_release", "ok", True)
    db = open_database(state_dir / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
    with closing(db):
        event, = db.execute(
            "SELECT detail_json FROM events WHERE lease_id = ? AND action = 'released'",
            (dispatched.receipt.lease_id,),
        ).fetchone()
    assert json.loads(event)["quiet"] is hook["effective_quiet"]

    fault_path.write_text("reject-go", encoding="utf-8")
    with pytest.raises(HostQueueError, match="SSH relay rejected go before delivery") as rejected:
        dispatch_compile_lease(spec, subreaper=bridge, client=client, machine=machine)
    assert rejected.value.error_code == "dispatch_not_sent"
    leases = client.status(machine)["leases"]
    assert len(leases) == 4 and {lease["state"] for lease in leases} == {"released"}


# ---------------------------------------------------------------------------
# 4. Offline Image Resolver Tests (Chip/CANN Match & Mismatch, 0 Network)
# ---------------------------------------------------------------------------
def test_image_resolver_bans_latest_auto_untagged_and_enforces_chip_cann_compatibility() -> None:
    # Hard bans: :latest, untagged (including registry port), auto, empty.
    for bad_ref, expected_code in (
        ("quay.io/ascend/vllm-ascend:latest", "image_latest_banned"),
        ("quay.io/ascend/vllm-ascend", "image_untagged_banned"),
        ("registry.example:5000/ascend/mindie", "image_untagged_banned"),
        ("auto", "image_auto_banned"),
        ("   ", "image_invalid"),
    ):
        with pytest.raises(ImageResolutionError) as exc_info:
            resolve_image(bad_ref, host_chip="A3")
        assert exc_info.value.error_code == expected_code
        assert exc_info.value.exit_code == ExitCode.USAGE_ERROR

    # Valid explicit chip + CANN match (same major.minor 8.0).
    ok_res = resolve_image(
        "quay.io/ascend/vllm-ascend:v0.9.1-a3-cann8.0.rc3",
        host_chip="A3",
        host_cann="8.0.0",
        framework="vllm-ascend",
    )
    assert ok_res.image_chip == "A3"
    assert ok_res.image_cann == "8.0.rc3"
    assert ok_res.source == "explicit"

    # Digest-pinned image is accepted even without tag.
    digest_ref = "registry.example:5000/ascend/mindie@sha256:" + ("b" * 64)
    res_dig = resolve_image(digest_ref, host_chip="A2", framework="mindie")
    assert res_dig.digest == "sha256:" + ("b" * 64)

    # Chip mismatch hard rejection across frameworks.
    with pytest.raises(ImageResolutionError) as chip_exc:
        resolve_image("quay.io/ascend/vllm-ascend:v0.9.1-a2", host_chip="A3")
    assert chip_exc.value.error_code == "image_chip_mismatch"

    with pytest.raises(ImageResolutionError) as chip_exc2:
        resolve_image("repo/xllm:1.0-950dt", host_chip="A2")
    assert chip_exc2.value.error_code == "image_chip_mismatch"

    # CANN major.minor mismatch hard rejection & A3 CANN >= 8.0 floor rejection.
    with pytest.raises(ImageResolutionError) as cann_exc:
        resolve_image("repo/mindie:2.0-a3-cann8.1.0", host_chip="A3", host_cann="8.0.RC3")
    assert cann_exc.value.error_code == "image_cann_mismatch"

    with pytest.raises(ImageResolutionError) as floor_exc:
        resolve_image("repo/mindie:1.0-a3-cann7.0.rc1", host_chip="A3")
    assert floor_exc.value.error_code == "image_cann_mismatch"

    # `local-latest` selects newest compatible chip+framework image, ignoring :latest & mismatched chips.
    docker_images_out = "\n".join(
        [
            "<none>:<none>|<none>|img0|2026-03-20 10:00:00 +0800 CST",
            "quay.io/ascend/vllm-ascend:latest|<none>|img1|2026-03-20 09:00:00 +0800 CST",
            "quay.io/ascend/vllm-ascend:v0.9.5-a2-cann8.0|<none>|img2|2026-03-19 09:00:00 +0800 CST",
            "quay.io/ascend/vllm-ascend:v0.9.0-a3-cann8.0|sha256:" + ("1" * 64) + "|img3|2026-03-10 09:00:00 +0800 CST",
            "quay.io/ascend/vllm-ascend:v0.9.2-a3-cann8.0|sha256:" + ("2" * 64) + "|img4|2026-03-18 09:00:00 +0800 CST",
            "quay.io/ascend/mindie-sd:v1.0-a3|<none>|img5|2026-03-21 09:00:00 +0800 CST",
        ]
    )
    entries = parse_docker_images_output(docker_images_out)
    chosen = resolve_image(
        "local-latest",
        host_chip="A3",
        host_cann="8.0.RC3",
        framework="vllm-ascend",
        local_images=entries,
    )
    assert chosen.image == "quay.io/ascend/vllm-ascend:v0.9.2-a3-cann8.0"
    assert chosen.source == "local_latest"

    # Verify ZERO network/HTTP imports in image_resolver.py.
    tree = ast.parse(Path('mindie_agent/coord/image_resolver.py').read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert imported.isdisjoint({"urllib", "http", "socket", "requests", "httpx", "aiohttp"})


# ---------------------------------------------------------------------------
# 5. Python Selector Tests (<10ms, Zero-NPU, Zero torch import)
# ---------------------------------------------------------------------------
def test_python_selector_distinguishes_symlinked_venv_from_base(tmp_path: Path) -> None:
    base = _make_fake_python_env(tmp_path, "base", dists={"pip": "24.0"})
    venv = _make_fake_python_env(tmp_path, "venv", dists={"torch-npu": "2.5.1"})
    (venv.parent.parent / "pyvenv.cfg").write_text(f"home = {base.parent}\n", encoding="utf-8")
    venv.unlink()
    venv.symlink_to(base)

    selection = select_python(env={}, candidate_paths=(base, venv))
    assert selection.selected_python == str(venv)
    assert {candidate.path for candidate in selection.candidates} == {str(base), str(venv)}


def test_python_selector_deterministic_under_10ms_zero_torch_import(tmp_path: Path) -> None:
    py_plain = _make_fake_python_env(tmp_path, "sys-py310", py_ver="3.10", dists={"pip": "24.0"})
    py_torch = _make_fake_python_env(
        tmp_path, "conda/envs/torch", py_ver="3.11", dists={"torch": "2.5.1"}
    )
    py_ascend = _make_fake_python_env(
        tmp_path,
        "conda/envs/ascend",
        py_ver="3.11",
        dists={"torch": "2.5.1", "torch-npu": "2.5.1.post1", "vllm-ascend": "0.9.1", "triton-ascend": "3.2.0"},
    )
    py_fake = _make_fake_python_env(tmp_path, "fake-wrap", fake_wrapper=True)

    # Priority 3 scan picks torch_npu + framework candidate and rejects fake wrapper.
    res = select_python(
        framework="vllm-ascend",
        env={},
        candidate_paths=(py_fake, py_plain, py_torch, py_ascend),
    )
    assert res.status == "selected"
    assert res.selected_python == str(py_ascend)
    assert res.elapsed_ms < 50.0  # Typically <2ms; generous upper bound for loaded CI boxes
    assert all(c.path != str(py_fake) for c in res.candidates)
    assert res.pip_constraints == (
        "torch==2.5.1",
        "torch-npu==2.5.1.post1",
        "triton-ascend==3.2.0",
    )
    assert res.selected is not None
    assert extract_pip_constraints(res.selected) == res.pip_constraints

    # Priority 1: MINDIE_PYTHON short-circuits immediately.
    res_p1 = select_python(
        framework="vllm-ascend",
        env={"MINDIE_PYTHON": str(py_plain)},
        candidate_paths=(py_ascend,),
    )
    assert res_p1.selected_python == str(py_plain)
    assert res_p1.selected is not None and res_p1.selected.source == "env_mindie_python"
    assert res_p1.elapsed_ms < 10.0

    # Priority 2: active VIRTUAL_ENV short-circuits immediately.
    res_p2 = select_python(
        framework="vllm-ascend",
        env={"VIRTUAL_ENV": str(py_torch.parent.parent)},
        candidate_paths=(py_ascend,),
    )
    assert res_p2.selected_python == str(py_torch)
    assert res_p2.selected is not None and res_p2.selected.source == "active_venv"
    assert res_p2.elapsed_ms < 10.0

    # Verify zero torch/torch_npu imports in python_selector.py AST.
    src = (REPO_ROOT / "mindie_agent/coord/python_selector.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("torch", "torch_npu")
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in ("torch", "torch_npu")


@pytest.mark.tier1
def test_broken_dist_info_cannot_qualify_python_locally_or_in_container(tmp_path: Path, caplog) -> None:
    broken = _make_fake_python_env(
        tmp_path, "broken", dists={"torch-npu": "2.5.1", "vllm-ascend": "0.9.1"},
    )
    metadata = next((broken.parents[1] / "lib").rglob("torch_npu-*.dist-info")) / "METADATA"
    metadata.unlink()
    metadata.mkdir()
    verified = _make_fake_python_env(tmp_path, "verified", dists={"torch": "2.5.1"})

    selection = select_python(env={"MINDIE_PYTHON": str(broken)}, candidate_paths=(broken, verified))
    assert selection.selected_python == str(verified)
    assert [candidate.path for candidate in selection.candidates] == [str(verified)]
    assert "Rejecting Python candidate" in caplog.text and "METADATA" in caplog.text

    output = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-c", render_remote_python_selector_snippet()),
        env_overrides=(("MINDIE_PYTHON", str(broken)), ("VIRTUAL_ENV", str(verified.parents[1]))),
        deadline=Deadline.from_timeout(10, cleanup_grace_s=0.0),
    ))
    assert output.exit_code == 0
    assert output.stdout.decode().strip() == str(verified)
    assert b"METADATA" in output.stderr


@pytest.mark.parametrize("transport", [["--with-sshd"], ["--mode", "ssh"]])
@pytest.mark.tier1
def test_container_create_rejects_legacy_ssh_before_preflight(tmp_path: Path, transport) -> None:
    mpath = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10"), path=mpath)

    def unexpected_runner(*_):
        pytest.fail("SSH provisioning must be rejected before any preflight or port allocation")

    deps = CoordCliDeps(
        machines_path=mpath, config_home=tmp_path, data_home=tmp_path / "data",
        command_runner=unexpected_runner,
    )
    argv = ["container", "create", "a2-0", "--image", "quay.io/ascend/vllm-ascend:v0.9.1-a3"]
    code, out, _ = _run_cli([*argv, *transport, "--json"], deps)
    assert code == ExitCode.USAGE_ERROR and json.loads(out)["error_code"] == "invalid_argument"
    with pytest.raises(ContainerProvisionError) as denied:
        provision_container(
            ContainerProvisionSpec(host_alias="a2-0", image=argv[-1], mode="ssh", with_sshd=True),
            registry=load_machines(path=mpath), runner=unexpected_runner, machines_path=mpath,
        )
    assert denied.value.error_code == "container_provision_transport_unsupported"
    assert load_machines(path=mpath).machines["a2-0"].container is None


# ---------------------------------------------------------------------------
# 6. Container Provisioning, Fast Reuse & 2-Round Parallel Mesh Tests
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Container scripts require POSIX shells")
def test_container_scripts_execute_with_fake_docker(tmp_path: Path) -> None:
    preflight = build_host_preflight_script()
    assert len(preflight.encode("utf-8")) < PREFLIGHT_SCRIPT_MAX_BYTES
    profile = render_ascend_env_profile()
    spec = ContainerProvisionSpec(
        host_alias="a3-0",
        image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
        framework="vllm-ascend",
        ccache_host_dir=str(tmp_path / "cache with spaces"),
    )
    prov_script = build_provision_script(
        spec,
        resolved_image=spec.image,
        owner="alice",
        machine_type="A3",
        container_name="mindie-alice",
    )
    assert len(prov_script.encode("utf-8")) < PROVISION_SCRIPT_MAX_BYTES
    reuse_script = build_fast_reuse_probe_script("mindie-alice", require_provision_ready=True)
    assert len(reuse_script.encode("utf-8")) < 1024

    for shell in ("sh", "bash"):
        shell_path = shutil.which(shell)
        assert shell_path is not None, f"{shell} is required to validate container scripts"
        for name, script in (
            ("preflight", preflight), ("provision", prov_script),
            ("profile", profile), ("reuse", reuse_script),
        ):
            check = run_owned(ProcessSpec(
                argv=(shell_path, "-n"),
                stdin_bytes=script.encode("utf-8"),
                deadline=Deadline.from_timeout(5, cleanup_grace_s=0),
            ))
            assert check.exit_code == 0, (shell, name, check.stderr.decode())

    selected = _make_fake_python_env(
        tmp_path, "selected python", dists={"torch-npu": "2.5.1", "vllm-ascend": "0.9.1"},
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("cat", "grep", "head", "ls"):
        executable = shutil.which(command)
        assert executable is not None
        (bin_dir / command).symlink_to(executable)
    fake_host = """\
mkdir() { [ "$#" -eq 3 ] && [ "$1" = -p ] && [ "$2" = "$TEST_CACHE" ] &&
          [ "$3" = /var/tmp/mindie-compile-cache/alice ]; }
chmod() { [ "$#" -eq 3 ] && [ "$1" = 0755 ] && [ "$2" = "$TEST_CACHE" ] &&
          [ "$3" = /var/tmp/mindie-compile-cache/alice ]; }
timeout() {
    [ "$*" = '5 npu-smi info' ] || return 97
    printf 'Ascend 910B\\n'
}
ss() { printf 'unexpected port scan\\n' >> commands; return 97; }
docker() {
    printf '%s\\n' "$@" >> docker.argv
    case "$1 $2" in
        'info --format') printf '25.0.1\\n' ;;
        'images --format') printf '%s|<none>|fixture-id|2026-01-01\\n' "$TEST_IMAGE" ;;
        'run --name')
            [ ! -s running ] || return 97
            printf '%s\\n' "$TEST_CID" > running
            printf '%s\\n' "$TEST_CID"
            ;;
        'rm -f')
            [ "$3" = "$TEST_CID" ] && [ -s running ] || return 97
            [ "$TEST_DENY_REMOVE" = 0 ] || return 43
            : > running
            ;;
        'inspect --format')
            if [ ! -s running ]; then
                printf 'No such container\n'
                return 1
            fi
            printf '%s|true|%s|true|docker_exec|A3|alice\n' "$TEST_CID" "$TEST_IMAGE"
            ;;
        'exec -i')
            if [ "$3" = "$TEST_CID" ]; then
                [ "$4" = sh ] && [ "$5" = -c ] && [ "$6" = 'cat > /etc/mindie-container-ready' ] || return 97
                cat > ready
                return
            fi
            [ "$3" = mindie-alice ] || return 97
            case "$4" in
                sh)
                    [ "$5" = -c ] && [ "$6" = "$TEST_PROFILE_COMMAND" ] || return 97
                    if [ "$TEST_DENY_PROFILE" = 1 ]; then
                        printf 'profile denied\\n' >&2
                        return 42
                    fi
                    cat > profile
                    ;;
                python3)
                    [ "$5" = -I ] && [ "$6" = - ] || return 97
                    "$TEST_PYTHON" -I -
                    ;;
                "$MINDIE_PYTHON")
                    [ "$5" = -I ] && [ "$6" = - ] || return 97
                    "$TEST_PYTHON" -I -c 'import sys; compile(sys.stdin.read(), "pip-constraints", "exec")'
                    ;;
                *) return 97 ;;
            esac
            ;;
        'exec mindie-alice')
            [ "$3" = "$MINDIE_PYTHON" ] && [ "$4" = -I ] && [ "$5" = -c ] || return 97
            printf '1\\n'
            ;;
        "exec $TEST_CID")
            [ "$3" = cat ] && [ "$4" = /etc/mindie-container-ready ] || return 97
            cat ready
            ;;
        *) return 97 ;;
    esac
}
"""

    def execute(
        script: str, *, deny_profile: bool = False, deny_remove: bool = False, expected_rc: int = 0,
    ) -> str:
        output = run_owned(ProcessSpec(
            argv=("/bin/sh", "-s"),
            cwd=tmp_path,
            stdin_bytes=(fake_host + script).encode("utf-8"),
            env_overrides=(
                ("PATH", str(bin_dir)),
                ("MINDIE_PYTHON", str(selected)),
                ("TEST_PYTHON", sys.executable),
                ("TEST_CACHE", str(tmp_path / "cache with spaces")),
                ("TEST_CID", _FAKE_CID_64),
                ("TEST_IMAGE", spec.image),
                ("TEST_DENY_PROFILE", "1" if deny_profile else "0"),
                ("TEST_DENY_REMOVE", "1" if deny_remove else "0"),
                ("TEST_PROFILE_COMMAND", f"cat > {ASCEND_ENV_PROFILE_PATH} && chmod 0644 {ASCEND_ENV_PROFILE_PATH}"),
            ),
            deadline=Deadline.from_timeout(10, cleanup_grace_s=0),
        ))
        assert output.exit_code == expected_rc, (output.stdout.decode(), output.stderr.decode())
        return output.stdout.decode()

    preflight_result = parse_host_preflight_output(execute(preflight))
    assert preflight_result.docker_version == "25.0.1"
    assert len(preflight_result.local_images) == 1
    docker_log = tmp_path / "docker.argv"
    assert docker_log.read_text(encoding="utf-8").splitlines()[::3] == ["info", "images"]
    assert not (tmp_path / "commands").exists()
    docker_log.unlink()

    for _ in range(2):
        assert execute(prov_script, deny_profile=True, expected_rc=42) == ""
        assert (tmp_path / "running").read_bytes() == b""
    failed_argv = docker_log.read_text(encoding="utf-8").splitlines()
    assert failed_argv.count("run") == failed_argv.count("exec") == failed_argv.count("rm") == 2
    assert failed_argv[-3:] == ["rm", "-f", _FAKE_CID_64]
    docker_log.unlink()

    assert execute(prov_script, deny_profile=True, deny_remove=True, expected_rc=43) == ""
    assert (tmp_path / "running").read_text(encoding="utf-8") == f"{_FAKE_CID_64}\n"
    machines = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a3-0", ssh_host="198.51.100.102", machine_type="A3"), path=machines)

    def retry_runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken,
    ) -> tuple[int, str, str]:
        return 0, execute(script, deny_profile=True), ""

    with pytest.raises(ContainerProvisionError, match="readiness probe failed"):
        provision_container(
            ContainerProvisionSpec(host_alias="a3-0", image=spec.image, owner="alice", name="mindie-alice"),
            runner=retry_runner, machines_path=machines,
        )
    assert load_machines(path=machines).machines["a3-0"].container is None
    assert not (tmp_path / "ready").exists()
    execute(f'docker rm -f "{_FAKE_CID_64}"\n')
    docker_log.unlink()

    receipt = _extract_json_sentinel(execute(prov_script))
    assert receipt is not None
    assert receipt["success"] is True and receipt["smoke_verified"] is True
    assert receipt["container_id"] == _FAKE_CID_64 and receipt["container_name"] == "mindie-alice"
    assert receipt["python_path"] == str(selected)
    assert receipt["pip_constraint_file"] == PIP_CONSTRAINT_PATH and receipt["ssh_port"] is None
    assert (tmp_path / "profile").read_text(encoding="utf-8") == profile
    argv = docker_log.read_text(encoding="utf-8").splitlines()
    assert argv[:4] == ["run", "--name", "mindie-alice", "--detach"]
    assert argv[argv.index(spec.image):][:4] == [spec.image, "tail", "-f", "/dev/null"]
    assert f"{spec.ccache_host_dir}:{receipt['ccache_dir']}" in argv
    assert f"/var/tmp/mindie-compile-cache/alice:{receipt['compile_cache_root']}" in argv
    assert argv.count("exec") == 5
    assert (tmp_path / "running").read_text(encoding="utf-8") == f"{_FAKE_CID_64}\n"
    assert (tmp_path / "ready").read_text(encoding="utf-8") == f"{_FAKE_CID_64}\n"
    assert "EXEC_RC=0" in execute(reuse_script)


def test_container_1rtt_fast_reuse_and_fail_closed_matrix(tmp_path: Path) -> None:
    mpath = tmp_path / "machines.json"
    upsert_machine(
        MachineRecord(
            alias="a3-0",
            ssh_host="198.51.100.102",
            machine_type="A3",
            container=ContainerBinding(
                mode="docker_exec",
                name="mindie-testops",
                image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
                python="/usr/local/python3.11/bin/python3",
                privileged=True,
                container_id=_FAKE_CID_64,
            ),
        ),
        path=mpath,
    )

    # 1-RTT fast reuse succeeds in 1 call and preserves existing python binding.
    calls: list[str] = []

    def runner_reuse(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        calls.append(script)
        return (
            0,
            f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.9.1-a3|true|docker_exec|A3|testops\nEXEC_RC=0\n",
            "",
        )

    spec = ContainerProvisionSpec(
        host_alias="a3-0",
        image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
        framework="vllm-ascend",
    )
    rec = provision_container(spec, runner=runner_reuse, machines_path=mpath)
    assert len(calls) == 1  # Strictly 1 RTT!
    assert rec.reused is True
    assert rec.fast_reuse_ms is not None and rec.fast_reuse_ms < 500
    assert rec.python_path == "/usr/local/python3.11/bin/python3"
    assert rec.mode == "docker_exec" and rec.ssh_port is None

    # Conflict (image mismatch or stopped) aborts with exit code 2 (never creates duplicate).
    dec_conflict = evaluate_fast_reuse(
        0,
        f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.8.0-a3|true|docker_exec|A3|testops\nEXEC_RC=0\n",
        "",
        expected_image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
        expected_mode="docker_exec",
        expected_privileged=True,
        expected_machine_type="A3",
    )
    assert dec_conflict.action == "conflict"

    # Observation error aborts fail-closed (never falls through to create).
    dec_err = evaluate_fast_reuse(
        1,
        "STATUS=OBSERVATION_ERROR\nCannot connect to Docker daemon\n",
        "",
        expected_image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
        expected_mode="docker_exec",
        expected_privileged=True,
        expected_machine_type="A3",
    )
    assert dec_err.action == "error"


def test_container_create_timeout_recovery_and_receipt_honesty(tmp_path: Path) -> None:
    mpath = tmp_path / "machines.json"
    upsert_machine(
        MachineRecord(alias="a3-1", ssh_host="203.0.113.11", machine_type="A3"),
        path=mpath,
    )

    step = {"n": 0}

    def runner_create(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        step["n"] += 1
        if step["n"] == 1:
            # RTT 1: fast reuse probe reports missing
            return (0, "STATUS=UNUSABLE_MISSING\n", "")
        # RTT 2: provision returns rc=124 AFTER emitting valid __MINDIE_JSON__ sentinel!
        payload = json.dumps(
            {
                "success": True,
                "container_id": _FAKE_CID_64,
                "container_name": "mindie-testops",
                "python_path": "/usr/local/python3.11/bin/python3",
                "smoke_verified": True,
                "ssh_port": None,
                "ccache_dir": "/var/cache/mindie-ccache",
                "compile_cache_root": "/var/cache/mindie-compile",
                "pip_constraint_file": PIP_CONSTRAINT_PATH,
            }
        )
        return (124, f"__MINDIE_JSON__={payload}\n", "timed out closing mux")

    spec = ContainerProvisionSpec(
        host_alias="a3-1",
        image="quay.io/ascend/vllm-ascend:v0.9.1-a3",
        framework="vllm-ascend",
    )
    receipt = provision_container(spec, runner=runner_create, machines_path=mpath)
    assert step["n"] == 2  # Strictly 2 RTTs!
    assert receipt.reused is False
    assert receipt.timeout_recovered_after_payload is True
    assert receipt.smoke_verified is True
    assert receipt.receipt_unconfirmed is False

    # Verify machines.json updated cleanly.
    reg = load_machines(path=mpath)
    bound = reg.get("a3-1")
    assert bound is not None and bound.container is not None
    assert bound.container.name == "mindie-testops"
    assert bound.container.container_id == _FAKE_CID_64

    # Inspect, bind, and remove lifecycle.
    def runner_inspect(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        if "docker rm -f" in script:
            return (0, "mindie-testops\n", "")
        py_lines = "PYTHON_OK=1\nPYTHON_PATH=/opt/py/bin/python3\n" if "PYTHON_OK=" in script else ""
        return (
            0,
            f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.9.1-a3|true|docker_exec|A3|testops\n"
            f"EXEC_RC=0\n{py_lines}",
            "",
        )

    insp = inspect_container("a3-1", runner=runner_inspect, machines_path=mpath)
    assert insp.exists is True and insp.running is True and insp.exec_ok is True

    bound_rec = bind_container(
        "a3-1", "mindie-testops", python_path="/opt/py/bin/python3", runner=runner_inspect, machines_path=mpath
    )
    assert bound_rec.python_path == "/opt/py/bin/python3"

    # Parse preflight output helper check.
    pf = parse_host_preflight_output(
        "===DOCKER_VER===\n24.0.7\n===DRIVER===\nDAVINCI_MANAGER=1\nDRIVER_LIB64=1\n/dev/davinci0\n"
        "===CANN_INFO===\nVersion=8.0.RC3\n===NPU_SMI===\n===NPU_BOARD===\nChip Name : Ascend910C\n"
        "===DOCKER_IMAGES===\nquay.io/ascend/vllm-ascend:v0.9.1-a3|<none>|id1|2026-03-18 09:00:00 +0800 CST\n"
    )
    assert pf.driver_ready is True and pf.machine_type == "A3" and pf.host_cann == "8.0.RC3"

    # Receipt Honesty: local machines.json write failure after remote success keeps success + warning.
    bad_path = tmp_path / "missing_dir_as_file"
    bad_path.write_text("blocker", encoding="utf-8")
    rec_unconfirmed = provision_container(
        ContainerProvisionSpec(host_alias="a3-1", image="quay.io/ascend/vllm-ascend:v0.9.1-a3", privileged=False, device_ids=(0, 1)),
        registry=reg,
        runner=lambda m, s, t, c: (0, f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.9.1-a3|false|docker_exec|A3|testops\nEXEC_RC=0\n", ""),
        machines_path=bad_path / "machines.json",
    )
    assert rec_unconfirmed.reused is True and rec_unconfirmed.receipt_unconfirmed is True and rec_unconfirmed.receipt_warning

    rm_rec = remove_container("a3-1", runner=runner_inspect, machines_path=mpath)
    assert rm_rec.removed is True and rm_rec.binding_cleared is True


def test_host_mesh_2_round_parallel_and_partial_failure_honesty(tmp_path: Path) -> None:
    mpath = tmp_path / "machines.json"
    for idx in range(4):
        upsert_machine(
            MachineRecord(
                alias=f"n{idx}",
                ssh_host=f"10.0.8.{10 + idx}",
                machine_type="A3",
                container=ContainerBinding(
                    mode="docker_exec",
                    name=f"mindie-n{idx}",
                    image="repo/vllm-ascend:v0.9-a3",
                ),
            ),
            path=mpath,
        )

    r1_seen: list[str] = []
    r2_scripts: dict[str, str] = {}
    lock = threading.Lock()

    def mesh_runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        with lock:
            if "ssh-keygen" in script:
                r1_seen.append(machine.alias)
                return (
                    0,
                    f"PUBKEY=ssh-ed25519 AAAAC3Nza-{machine.alias} {machine.alias}@host\n"
                    f"SSH_HOST={machine.ssh_host}\nSSH_PORT=22\n",
                    "",
                )
            r2_scripts[machine.alias] = script
            return (0, "MESH_PEERS_INSTALLED=3\n", "")

    res = setup_host_mesh(["n0", "n1", "n2", "n3"], runner=mesh_runner, machines_path=mpath)
    assert res.ok is True
    assert res.rounds == 2
    assert len(r1_seen) == 4
    assert len(r2_scripts) == 4
    # Every node received the other 3 peer public keys via INSTALL_PUBLIC_KEY_SH + ssh-keyscan.
    for idx in range(4):
        alias = f"n{idx}"
        script = r2_scripts[alias]
        assert INSTALL_PUBLIC_KEY_SH in script
        assert "ssh-keyscan" in script
        for peer_idx in range(4):
            peer_key = f"AAAAC3Nza-n{peer_idx}"
            if peer_idx == idx:
                assert peer_key not in script
            else:
                assert peer_key in script

    # Partial failure honesty: n3 fails in Round 2 -> ok=False, exact retryable_aliases=('n3',).
    def mesh_runner_partial(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        if "ssh-keygen" in script:
            return (
                0,
                f"PUBKEY=ssh-ed25519 AAAAC3Nza-{machine.alias}\nSSH_HOST={machine.ssh_host}\nSSH_PORT=22\n",
                "",
            )
        if machine.alias == "n3":
            return (1, "", "permission denied on authorized_keys")
        return (0, "MESH_PEERS_INSTALLED=3\n", "")

    res_partial = setup_host_mesh(
        ["n0", "n1", "n2", "n3"], runner=mesh_runner_partial, machines_path=mpath
    )
    assert res_partial.ok is False
    assert res_partial.retryable_aliases == ("n3",)


# ---------------------------------------------------------------------------
# 7. CLI Dispatch, Output Spill & Exit Codes {0, 1, 2, 10, 11, 130} Tests
# ---------------------------------------------------------------------------
def _run_cli(argv: list[str], deps: CoordCliDeps) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    wired = CoordCliDeps(
        config_home=deps.config_home,
        data_home=deps.data_home,
        machines_path=deps.machines_path,
        probe_runner=deps.probe_runner,
        command_runner=deps.command_runner,
        host_queue_client=deps.host_queue_client,
        subreaper_bridge=deps.subreaper_bridge,
        auth_setup_fn=deps.auth_setup_fn,
        stdout=out,
        stderr=err,
        stdin=deps.stdin,
    )
    rc = cli_main(argv, deps=wired)
    assert rc in ALLOWED_COORD_EXIT_CODES
    assert rc not in (3, 4)
    return (rc, out.getvalue(), err.getvalue())


def test_cli_host_probe_container_lease_and_all_exit_codes(tmp_path: Path, loopback_ssh: Path) -> None:
    cfg = tmp_path / "cli_cfg"
    data = tmp_path / "cli_data"
    mpath = cfg / "machines.json"
    hq_dir = tmp_path / "cli_hq"

    transport = LocalHostQueueTransport(
        test_hooks={
            **_a2_free_4_hooks(),
            "_test_compile_budget": {
                "memory_limit_mb": 32768,
                "cpu_quota_cores": 8.0,
                "total_workers": 8,
                "jobs_per_slot": 2,
            },
        }
    )

    def probe_runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        return (
            0,
            "===NPU_SMI===\n"
            + _a2_free_4_hooks()["_test_npu_smi_text"]
            + "===NPU_SMI_RC===0\n===CPU_MEM===\nCPU_CORES=64\nMEM_TOTAL_KB=268435456\nMEM_AVAIL_KB=200000000\n",
            "",
        )

    def cmd_runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        if "docker inspect" in script:
            if "task-iso" in script:
                return (0, "STATUS=UNUSABLE_MISSING\n", "")
            return (
                0,
                f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.9-a2|true|docker_exec|A2|testops\nEXEC_RC=0\n",
                "",
            )
        if "docker run" in script and "task-iso" in script:
            return (
                0,
                f'__MINDIE_JSON__={{"success":true,"container_id":"{_FAKE_CID_64}","container_name":"task-iso",'
                '"python_path":"/usr/bin/python3","smoke_verified":true,"ssh_port":null,'
                '"ccache_dir":"/var/cache/mindie-ccache","compile_cache_root":"/var/cache/mindie-compile",'
                '"pip_constraint_file":"/etc/mindie-pip-constraints.txt"}\n',
                "",
            )
        return (0, "", "")

    base_deps = CoordCliDeps(
        config_home=cfg,
        data_home=data,
        machines_path=mpath,
        probe_runner=probe_runner,
        command_runner=cmd_runner,
        host_queue_client=None,
    )

    # host add --default (exit 0) + host list + host show default
    rc, out, _ = _run_cli(
        ["host", "add", "a2-0", "--host", "203.0.113.100", "--machine-type", "A2", "--default", "--json"],
        base_deps,
    )
    assert rc == 0 and json.loads(out)["alias"] == "a2-0"

    rc, out, _ = _run_cli(["host", "show", "default", "--json"], base_deps)
    assert rc == 0 and json.loads(out)["alias"] == "a2-0"

    # --input-file support for host add
    in_json = tmp_path / "add.json"
    in_json.write_text(json.dumps({"ssh_host": "203.0.113.101", "machine_type": "A2"}), encoding="utf-8")
    rc, out, _ = _run_cli(["host", "add", "a2-1", "--input-file", str(in_json), "--json"], base_deps)
    assert rc == 0 and json.loads(out)["machine"]["ssh_host"] == "203.0.113.101"

    # probe & probe capacity (exit 0)
    rc, out, _ = _run_cli(["probe", "a2-0", "--refresh", "--json"], base_deps)
    assert rc == 0 and json.loads(out)["ok"] is True

    rc, out, _ = _run_cli(
        ["probe", "capacity", "--count", "2", "--chip", "A2", "--topology", "intra_node_hccs", "--json"],
        base_deps,
    )
    assert rc == 0 and json.loads(out)["ok"] is True

    # container create reuse (exit 0), bare :latest (exit 2), chip mismatch (exit 2)
    rc, out, _ = _run_cli(
        ["container", "create", "a2-0", "--image", "quay.io/ascend/vllm-ascend:v0.9-a2", "--json"],
        base_deps,
    )
    assert rc == 0 and json.loads(out)["receipt"]["reused"] is True

    rc, out, _ = _run_cli(["host", "show", "a2-0"], base_deps)
    assert rc == 0 and "container:" in out and "privileged=True" in out

    # container create --no-bind --mount validates mounts, keeps existing host binding, and rejects bad mounts
    rc, out, _ = _run_cli(
        [
            "container", "create", "a2-0",
            "--image", "quay.io/ascend/vllm-ascend:v0.9-a2",
            "--name", "task-iso",
            "--no-bind",
            "--mount", "/srv/work:/srv/work:rw",
            "--mount", "/srv/models:/srv/models:ro",
            "--json",
        ],
        base_deps,
    )
    assert rc == 0
    no_bind_doc = json.loads(out)["receipt"]
    assert no_bind_doc["bound"] is False and no_bind_doc["container_name"] == "task-iso"
    # Existing binding for a2-0 in machines.json stays unchanged when --no-bind is passed.
    bound_after = load_machines(path=mpath).get("a2-0")
    assert bound_after is not None and bound_after.container is not None
    assert bound_after.container.name != "task-iso"

    rc, out, _ = _run_cli(
        [
            "container", "create", "a2-0",
            "--image", "quay.io/ascend/vllm-ascend:v0.9-a2",
            "--name", "bad-mnt",
            "--mount", "relative/path:/work:rw",
            "--json",
        ],
        base_deps,
    )
    assert rc == 2 and json.loads(out)["error_code"] == "invalid_mount_spec"

    # Provision script includes Ascend 950DT/A2/A3 conditional host mounts, extra mounts, and mounts_sha label.
    a5_script = build_provision_script(
        ContainerProvisionSpec(
            host_alias="a5-0",
            image="quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5",
            name="a5-task",
            framework="vllm-ascend",
            extra_mounts=("/srv/work:/srv/work:rw", "/srv/models:/srv/models:ro"),
            bind=False,
        ),
        resolved_image="quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5",
        owner="testops",
        machine_type="A5",
        container_name="a5-task",
    )
    assert len(a5_script.encode("utf-8")) < PROVISION_SCRIPT_MAX_BYTES
    assert "--privileged=true" in a5_script
    for expected_path in ("/usr/local/Ascend/firmware", "/usr/local/dcmi", "/etc/hixlep", "/etc/ascend_driver.conf", "/etc/hccn.conf"):
        assert expected_path in a5_script
    assert "-v /srv/work:/srv/work:rw" in a5_script
    assert "-v /srv/models:/srv/models:ro" in a5_script
    assert "com.mindie.mounts_sha=" in a5_script

    # Fast reuse fails closed when requested extra_mounts digest differs from existing container label.
    dec_mnt_conflict = evaluate_fast_reuse(
        0,
        f"INSPECT={_FAKE_CID_64}|true|quay.io/ascend/vllm-ascend:v0.9-a2|true|docker_exec|A2|testops|deadbeef00000000\nEXEC_RC=0\n",
        "",
        expected_image="quay.io/ascend/vllm-ascend:v0.9-a2",
        expected_mode="docker_exec",
        expected_privileged=True,
        expected_machine_type="A2",
        expected_mounts_sha="1111222233334444",
    )
    assert dec_mnt_conflict.action == "conflict" and "mounts_sha" in dec_mnt_conflict.reason

    rc, out, _ = _run_cli(
        ["container", "create", "a2-0", "--image", "quay.io/ascend/vllm-ascend:latest", "--json"],
        base_deps,
    )
    assert rc == 2 and json.loads(out)["error_code"] == "image_latest_banned"

    rc, out, _ = _run_cli(
        ["container", "create", "a2-0", "--image", "quay.io/ascend/vllm-ascend:v0.9-a3", "--json"],
        base_deps,
    )
    assert rc == 2 and json.loads(out)["error_code"] == "image_chip_mismatch"

    # lease acquire -> status -> heartbeat -> release -> compile via LocalHostQueueTransport
    reg = load_machines(path=mpath)
    hq_client = HostQueueClient(registry=reg, transport=transport, host_state_dir=str(hq_dir), data_home=data)
    lease_deps = CoordCliDeps(
        config_home=cfg,
        data_home=data,
        machines_path=mpath,
        probe_runner=probe_runner,
        command_runner=cmd_runner,
        host_queue_client=hq_client,
    )

    rc, out, _ = _run_cli(
        ["lease", "acquire", "a2-0", "--count", "1", "--service-port", "auto", "--json"],
        lease_deps,
    )
    assert rc == 0
    acq_doc = json.loads(out)["receipt"]
    lid = acq_doc["lease_id"]

    rc, out, _ = _run_cli(["lease", "status", "a2-0", "--lease-id", lid, "--json"], lease_deps)
    assert rc == 0 and json.loads(out)["ok"] is True

    for mutation in ("heartbeat", "release", "reclaim"):
        rc, out, _ = _run_cli(["lease", mutation, "a2-0", lid, "--json"], lease_deps)
        assert rc == 2
        rejected = json.loads(out)
        assert rejected["error_code"] == "invalid_argument"
        assert f"unrecognized arguments: {lid}" in rejected["message"]
    (active,) = hq_client.status("a2-0", lease_id=lid)["leases"]
    assert active["state"] == "active"

    rc, out, _ = _run_cli(
        ["lease", "heartbeat", lid, "--json"],
        lease_deps,
    )
    assert rc == 0 and json.loads(out)["receipt"]["state"] == "active"

    # Reclaim without --yes -> exit code 2
    rc, out, _ = _run_cli(["lease", "reclaim", lid, "--force", "--json"], lease_deps)
    assert rc == 2 and json.loads(out)["error_code"] == "reclaim_confirmation_required"

    rc, out, _ = _run_cli(
        ["lease", "release", lid, "--target", "a2-0", "--quiet", "--json"],
        lease_deps,
    )
    assert rc == 0 and json.loads(out)["receipt"]["state"] == "released"

    rc, out, _ = _run_cli(["lease", "compile", "a2-0", "--slots", "2", "--max-jobs", "16", "--json"], lease_deps)
    assert rc == 0 and json.loads(out)["clamped_jobs"] == 4
    # Release compile slot so subsequent -- <cmd...> subreaper dispatch succeeds cleanly.
    c_doc = json.loads(out)["receipt"]
    hq_client.release("a2-0", lease_id=c_doc["lease_id"], coordination_epoch=c_doc["coordination_epoch"], fence_token=c_doc["fence_token"], quiet=True)
    rc, out, _ = _run_cli(
        ["lease", "compile", "a2-1", "--slots", "1", "--max-jobs", "4", "--json", "--",
         sys.executable, "-c", "import os, sys; print(os.environ['MAX_JOBS'], sys.argv[1])", "--verbose"],
        lease_deps,
    )
    assert rc == 0, out
    compiled_doc = json.loads(out)
    job_id = compiled_doc["job_id"]
    machine = reg.get("a2-1")
    assert machine is not None
    target = machine_to_target_spec(machine, cwd="/tmp")
    observed = RemoteManagedJobBridge().wait_with_receipt(target, job_id, timeout_s=10)
    assert (observed.job_id, observed.exit_code, observed.stdout) == (job_id, 0, "2 --verbose\n")
    (compiled,) = hq_client.status(machine, lease_id=compiled_doc["receipt"]["lease_id"])["leases"]
    assert compiled["state"] == "released"

    # Exit code 10 (precondition denied)
    class _StickyClient(HostQueueClient):
        def status(
            self,
            host: Any,
            *,
            lease_id: str | None = None,
            active_only: bool = False,
            timeout_s: float = 15.0,
        ) -> dict[str, Any]:
            raise PreconditionError("host_state_dir_sticky_protected_regular", "sticky bit detected", "chmod 02770")

    rc, out, _ = _run_cli(
        ["lease", "status", "a2-0", "--json"],
        CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, host_queue_client=_StickyClient(registry=reg, transport=transport)),
    )
    assert rc == 10 and json.loads(out)["error_code"] == "host_state_dir_sticky_protected_regular"

    # Exit code 11 (uncertain external write)
    class _UncertainClient(HostQueueClient):
        def submit_acquire(self, request: Any, *, machine: Any = None, timeout_s: float = 30.0) -> LeaseReceipt:
            return LeaseReceipt(
                schema_version=LEASE_RECEIPT_SCHEMA_VERSION, lease_id="", mode="exclusive", state="queued",
                owner="testops", host="203.0.113.100", host_alias="a2-0", container=None, canonical_host_id="203.0.113.100:22",
                coordination_epoch="", fence_token=0, allowed_phy_ids=(), ascend_rt_visible_devices="", service_ports=(),
                compile_budget=None, master_addr=None, master_port=None, nnodes=1, node_rank=0, gang=None, nodes=(),
                expires_at="", submission_state="uncertain", resources_released=False,
            )

    rc, _, _ = _run_cli(
        ["lease", "acquire", "a2-0", "--count", "1", "--json"],
        CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, host_queue_client=_UncertainClient(registry=reg, transport=transport)),
    )
    assert rc == 11

    # Exit code 130 (SIGINT) & never 3/4 & corrupt machines.json -> exit 2
    def _interrupt_runner(*args: Any, **kwargs: Any) -> tuple[int, str, str]:
        raise KeyboardInterrupt()

    rc, _, _ = _run_cli(["probe", "a2-0", "--refresh", "--json"], CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, probe_runner=_interrupt_runner))
    assert rc == 130 and normalize_coord_exit_code(3) == 1 and normalize_coord_exit_code(4) == 1

    mpath.write_text("{corrupt json", encoding="utf-8")
    rc, out, _ = _run_cli(["host", "list", "--json"], base_deps)
    assert rc == 2 and json.loads(out)["error_code"] == "MACHINES_JSON_CORRUPT"


def test_cli_output_spill_over_16kib_and_ci_no_subprocess_or_kill0(tmp_path: Path) -> None:
    cfg = tmp_path / "spill_cfg"
    data = tmp_path / "spill_data"
    mpath = cfg / "machines.json"
    # Register enough hosts so `host list --json` exceeds 16,384 bytes.
    for i in range(60):
        upsert_machine(
            MachineRecord(
                alias=f"fleet-node-{i:03d}",
                ssh_host=f"10.20.{i // 250}.{i % 250 + 1}",
                machine_type="A3",
                tags=(f"rack-{i:03d}", "production-cluster-tag-padding-for-spill-test"),
            ),
            path=mpath,
        )
    deps = CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath)
    rc, out, _ = _run_cli(["host", "list", "--json"], deps)
    assert rc == 0
    doc = json.loads(out)
    assert doc["truncated"] is True
    assert doc["full_output_bytes"] > OUTPUT_SPILL_THRESHOLD_BYTES
    spill_file = Path(doc["full_output_path"])
    assert spill_file.is_file()
    assert len(json.loads(spill_file.read_text(encoding="utf-8"))["machines"]) == 60

    # Static CI invariant: zero direct `subprocess` imports & zero `os.kill(..., 0)` across all Sub-Wave 1.2 files.
    subwave_12_files = (
        'mindie_agent/coord/topology_planner.py',
        'mindie_agent/coord/gang_lease.py',
        'mindie_agent/coord/compile_lease.py',
        'mindie_agent/coord/image_resolver.py',
        'mindie_agent/coord/python_selector.py',
        'mindie_agent/coord/container_provision.py',
        'mindie_agent/coord/cli.py',
        'mindie_agent/coord/__init__.py',
    )
    for rel in subwave_12_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"direct subprocess import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "subprocess", f"subprocess import in {rel}"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "kill"
                and len(node.args) >= 2
            ):
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and arg1.value == 0:
                    raise AssertionError(f"raw os.kill(pid, 0) found in {rel}")
    # Ensure no read-only temp file permission surprises during pytest teardown.
    assert stat.S_ISREG(spill_file.stat().st_mode)


@pytest.mark.tier1
def test_container_unbind_and_lease_explicit_container_or_host_targeting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`container unbind` clears machines.json cleanly; `lease run|compile` support `<alias>/<ctr>`, `<alias>-host`, `--container`, `--host-only`, and `MINDIE_TASK_TARGET`."""
    from mindie_agent.coord.cli import _CliArgumentError, _resolve_lease_target, build_coord_parser
    from mindie_agent.coord.lease_manager import _resolve_leased_job_dispatch
    from mindie_agent.coord.machines import load_machines, upsert_machine

    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    bound_rec = MachineRecord(
        alias="a5-0",
        ssh_host="192.0.2.50",
        machine_type="A5",
        container=ContainerBinding(
            mode="docker_exec",
            name="shared-old-ctr",
            image="quay.io/ascend/vllm-ascend:v0.9-a5",
            python="/usr/bin/python3",
            privileged=False,
            container_id=_FAKE_CID_64,
        ),
    )
    upsert_machine(bound_rec, path=mpath)

    # 1. `_resolve_lease_target` parses <alias>/<ctr>, <alias>-host, <alias>-host/<ctr>, flags, and MINDIE_TASK_TARGET.
    reg = load_machines(path=mpath)
    assert _resolve_lease_target("a5-0", reg, mpath) == ("a5-0", None, True)
    assert _resolve_lease_target("a5-0-host", reg, mpath) == ("a5-0", None, False)
    assert _resolve_lease_target("a5-0/zc-task", reg, mpath) == ("a5-0", "zc-task", True)
    assert _resolve_lease_target("a5-0-host/zc-task", reg, mpath) == ("a5-0", "zc-task", True)
    assert _resolve_lease_target("a5-0", reg, mpath, container_flag="zc-task") == ("a5-0", "zc-task", True)
    assert _resolve_lease_target("a5-0", reg, mpath, host_only_flag=True) == ("a5-0", None, False)
    assert _resolve_lease_target("a5-0/zc-task", reg, mpath, container_flag="zc-task") == ("a5-0", "zc-task", True)

    monkeypatch.setenv("MINDIE_TASK_TARGET", "a5-0/zc-env")
    assert _resolve_lease_target("default", reg, mpath) == ("a5-0", "zc-env", True)
    monkeypatch.delenv("MINDIE_TASK_TARGET", raising=False)

    with pytest.raises(_CliArgumentError):
        _resolve_lease_target("a5-0/zc-task", reg, mpath, host_only_flag=True)
    with pytest.raises(_CliArgumentError):
        _resolve_lease_target("a5-0", reg, mpath, container_flag="zc-task", host_only_flag=True)
    with pytest.raises(_CliArgumentError):
        _resolve_lease_target("a5-0/zc-a", reg, mpath, container_flag="zc-b")

    # 2. `_resolve_leased_job_dispatch` honors container_override and use_container=False without mutating machines.json.
    override_cid = "b" * 64
    probe_scripts: list[str] = []

    def _inspect_runner(rec: MachineRecord, script: str, _timeout_s: float, _cancel: Any) -> tuple[int, str, str]:
        probe_scripts.append(script)
        return (
            0,
            f"INSPECT={override_cid}|true|quay.io/ascend/vllm-ascend:nightly-main-a5|true|docker_exec|A5|tester|\nEXEC_RC=0\n",
            "",
        )

    tspec_c, host_cwd_c, c_name, c_id, c_cwd = _resolve_leased_job_dispatch(
        bound_rec, cwd="/srv/work", use_container=True, container_override="zc-task", runner=_inspect_runner,
    )
    assert len(probe_scripts) == 1 and "zc-task" in probe_scripts[0]
    assert tspec_c.container_name is None and host_cwd_c == "/tmp"
    assert c_name == "zc-task" and c_id == override_cid and c_cwd == "/srv/work"

    tspec_h, host_cwd_h, h_cname, h_cid, h_ccwd = _resolve_leased_job_dispatch(
        bound_rec, cwd="/srv/work", use_container=False, container_override=None,
    )
    assert tspec_h.container_name is None and host_cwd_h == "/srv/work"
    assert (h_cname, h_cid, h_ccwd) == (None, None, None)

    # 3. CLI parser accepts --container and --host-only on both `lease run` and `lease compile`.
    parser = build_coord_parser()
    ns_run = parser.parse_args(["lease", "run", "a5-0/zc-task", "--count", "2", "--container", "zc-task"])
    assert ns_run.alias == "a5-0/zc-task" and ns_run.container == "zc-task" and ns_run.host_only is False
    ns_comp = parser.parse_args(["lease", "compile", "a5-0", "--host-only", "--slots", "1"])
    assert ns_comp.alias == "a5-0" and ns_comp.host_only is True and ns_comp.container is None

    # 4. `container unbind` clears machines.json without touching remote containers and is idempotent.
    called_remote: list[str] = []

    def _forbidden_runner(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:
        called_remote.append("called")
        return (1, "", "should not call ssh")

    deps = CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, command_runner=_forbidden_runner)
    rc, out, _ = _run_cli(["container", "unbind", "a5-0", "--json"], deps)
    assert rc == 0 and called_remote == []
    doc = json.loads(out)
    assert doc["ok"] is True and doc["receipt"]["removed"] is False and doc["receipt"]["binding_cleared"] is True
    assert doc["receipt"]["container_name"] == "shared-old-ctr"
    reloaded = load_machines(path=mpath).get("a5-0")
    assert reloaded is not None and reloaded.container is None

    # Idempotent second call when already unbound.
    rc2, out2, _ = _run_cli(["container", "unbind", "a5-0", "--json"], deps)
    assert rc2 == 0 and json.loads(out2)["receipt"]["binding_cleared"] is False

    # 5. `container inspect <alias>/<ctr>` and `container remove <alias>/<ctr>` parse shorthand target.
    inspect_deps = CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, command_runner=_inspect_runner)
    rc_i, out_i, _ = _run_cli(["container", "inspect", "a5-0/zc-task", "--json"], inspect_deps)
    assert rc_i == 0 and json.loads(out_i)["container"]["container_name"] == "zc-task"
    rc_bad_c, out_bad_c, err_bad_c = _run_cli(
        ["container", "inspect", "a5-0/zc-task", "--name", "other-ctr", "--json"], inspect_deps
    )
    assert rc_bad_c == 2 and "Conflicting container names" in (out_bad_c + err_bad_c)

    # 6. Conflicting `--devices` + `--count` fails closed with usage error instead of silently ignoring `--count`.
    rc_bad_d, out_bad_d, err_bad_d = _run_cli(
        ["lease", "acquire", "a5-0", "--devices", "0,1", "--count", "4", "--json"], deps
    )
    assert rc_bad_d == 2 and "--count" in (out_bad_d + err_bad_d)


