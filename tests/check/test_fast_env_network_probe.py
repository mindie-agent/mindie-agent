# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for fast stack inventory, bounded network/mirror probe, and mesh_clos HCCL diagnostics."""

from __future__ import annotations

import json
import socket
import sys
import threading
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from uuid import UUID

import pytest
from mindie_agent.check import (
    HostEnvProbe,
    NetworkProbeReport,
    PreflightIssue,
    StackInventory,
    check_env,
    classify_fabric,
    parse_fabric_topology,
    preflight_fabric,
)
from mindie_agent.check.cli import main as check_cli_main
from mindie_agent.check.env_check import (
    _check_host_probe_rules,
    _collect_fabric_layer_summary,
    _collect_stack_inventory,
    _read_git_head_sha,
    _read_pip_index_url,
    build_remote_env_script,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_tcp_listener() -> tuple[socket.socket, int]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = int(srv.getsockname()[1])
    return srv, port


def _start_connect_proxy(status_line: bytes) -> tuple[socket.socket, int, threading.Thread]:
    srv, port = _start_tcp_listener()

    def _serve() -> None:
        srv.settimeout(3.0)
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(1.0)
            try:
                conn.recv(512)
                conn.sendall(status_line + b"\r\n\r\n")
            except OSError:
                return

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    return srv, port, thread


def _mesh_clos_docs(*, active_layer: int = 0) -> tuple[bytes, bytes]:
    size = 4
    edges: list[dict[str, object]] = []
    if active_layer == 0:
        for a, b in combinations(range(size), 2):
            edges.append(
                {
                    "net_layer": 0,
                    "link_type": "PEER2PEER",
                    "topo_type": "1DMESH",
                    "local_a": a,
                    "local_b": b,
                    "local_a_ports": [f"1/{b + 1}"],
                    "local_b_ports": [f"1/{a + 1}"],
                    "protocols": ["UB_CTP", "UB_MEM"],
                    "position": "DEVICE",
                }
            )
    ranks = []
    for dev in range(size):
        edges.append(
            {
                "net_layer": 1,
                "link_type": "PEER2NET",
                "topo_type": "CLOS",
                "local_a": dev,
                "local_a_ports": [f"0/{p}" for p in range(1, 5)],
                "protocols": ["UB_CTP", "UB_MEM"],
                "position": "DEVICE",
            }
        )
        ports = [f"0/{p}" for p in range(1, 5)] if active_layer == 1 else [
            f"1/{peer + 1}" for peer in range(size) if peer != dev
        ]
        addrs = [
            {"addr_type": "EID", "addr": f"{dev * 10 + i + 1:032x}", "ports": [p]}
            for i, p in enumerate(ports)
        ]
        ranks.append(
            {
                "device_id": dev,
                "local_id": dev,
                "level_list": [
                    {"net_layer": active_layer, "net_type": "TOPO_FILE_DESC", "rank_addr_list": addrs}
                ],
            }
        )
    root = json.dumps(
        {"version": "2.0", "topo_file_path": "atlas.json", "rank_count": size, "rank_list": ranks}
    ).encode()
    topo = json.dumps(
        {
            "version": "2.0",
            "peer_count": size,
            "peer_list": [{"local_id": i} for i in range(size)],
            "edge_count": len(edges),
            "edge_list": edges,
        }
    ).encode()
    return root, topo


@pytest.mark.tier0
def test_stack_inventory_git_head_and_pip_index_redaction(tmp_path: Path) -> None:
    # 1. Loose ref git repo
    repo = tmp_path / "repo_loose"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "main").write_text(
        "0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8"
    )
    assert _read_git_head_sha(str(repo)) == "0123456789ab"

    # 2. Worktree gitdir + commondir packed-refs
    common = tmp_path / "common_git"
    wt_git = common / "worktrees" / "wt1"
    wt_git.mkdir(parents=True)
    (common / "packed-refs").write_text(
        "# pack-refs\nfedcba9876543210fedcba9876543210fedcba98 refs/heads/feat\n",
        encoding="utf-8",
    )
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    (wt_git / "HEAD").write_text("ref: refs/heads/feat\n", encoding="utf-8")
    wt_dir = tmp_path / "wt1"
    wt_dir.mkdir()
    (wt_dir / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    assert _read_git_head_sha(str(wt_dir)) == "fedcba987654"

    # 3. Detached HEAD
    detached = tmp_path / "detached"
    (detached / ".git").mkdir(parents=True)
    (detached / ".git" / "HEAD").write_text("aabbccddeeff00112233445566778899aabbccdd\n", encoding="utf-8")
    assert _read_git_head_sha(str(detached)) == "aabbccddeeff"

    # 4. Pip index URL redaction strips userinfo and query secrets
    sanitized, host, port = _read_pip_index_url(
        {"PIP_INDEX_URL": "https://user:topsecret@mirror.example.org:8443/simple?token=abc"}
    )
    assert sanitized == "https://mirror.example.org:8443/simple"
    assert host == "mirror.example.org" and port == 8443
    assert "topsecret" not in sanitized and "abc" not in sanitized

    # 5. Zero-import stack inventory returns python metadata, toolchains, OPP vendors
    inv_raw = _collect_stack_inventory(
        {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "PIP_INDEX_URL": "https://mirror.example.org/simple",
            "ASCEND_CUSTOM_OPP_PATH": "/opt/vendor_a/:/opt/vendor_b",
        }
    )
    assert inv_raw["python_executable"] == sys.executable
    assert inv_raw["pip_index_url"] == "https://mirror.example.org/simple"
    assert inv_raw["custom_opp_vendors"] == ["/opt/vendor_a", "/opt/vendor_b"]
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_network_probe_loopback_mirrors_and_secret_redaction() -> None:
    open_srv, open_port = _start_tcp_listener()
    closed_port = _unused_loopback_port()
    try:
        endpoints = (
            ("github", "git_upstream", "127.0.0.1", closed_port),
            ("gitcode", "git_mirror", "127.0.0.1", open_port),
            ("huggingface", "model_hub", "127.0.0.1", closed_port),
            ("hf_mirror", "model_mirror", "127.0.0.1", open_port),
            ("pip_index", "pip_index", "127.0.0.1", closed_port),
        )
        report = check_env(
            env={"HTTPS_PROXY": "http://alice:supersecret@proxy.example:8080"},
            check_network=True,
            network_timeout_s=0.5,
            network_endpoints=endpoints,
        )
        assert isinstance(report.network_probe, NetworkProbeReport)
        assert report.network_probe.offline is False
        by_name = {ep.name: ep for ep in report.network_probe.endpoints}
        assert by_name["gitcode"].reachable is True and by_name["gitcode"].status == "ok"
        assert by_name["hf_mirror"].reachable is True and by_name["hf_mirror"].status == "ok"
        assert by_name["github"].reachable is False and by_name["github"].status == "refused"
        assert by_name["pip_index"].reachable is False
        assert dict(report.recommended_env).get("HF_ENDPOINT") == "https://hf-mirror.com"
        assert dict(report.network_probe.recommended_mirrors)["huggingface"] == "https://hf-mirror.com"
        assert dict(report.network_probe.recommended_mirrors)["git"] == "https://gitcode.com"
        warning_codes = {w.code for w in report.warnings}
        assert {"network_endpoint_unreachable", "pip_index_unreachable"} <= warning_codes
        # Credentials in proxy env must be stripped
        assert all("supersecret" not in item for item in report.network_probe.proxy_env)
        assert "HTTPS_PROXY=http://proxy.example:8080" in report.network_probe.proxy_env

        # When HF_ENDPOINT is already set, do not re-emit HF_ENDPOINT recommendation
        report_set = check_env(
            env={"HF_ENDPOINT": "https://hf-mirror.com"},
            check_network=True,
            network_timeout_s=0.5,
            network_endpoints=(
                ("huggingface", "model_hub", "127.0.0.1", closed_port),
                ("hf_mirror", "model_mirror", "127.0.0.1", open_port),
            ),
        )
        assert "HF_ENDPOINT" not in dict(report_set.recommended_env)
    finally:
        open_srv.close()


@pytest.mark.tier0
def test_network_probe_offline_and_http_proxy_connect() -> None:
    offline_rep = check_env(
        env={"MINDIE_OFFLINE": "1"},
        check_network=True,
        network_timeout_s=0.5,
    )
    assert offline_rep.network_probe is not None
    assert offline_rep.network_probe.offline is True
    assert offline_rep.network_probe.endpoints == ()

    # HTTP proxy 407 auth required
    srv407, port407, t407 = _start_connect_proxy(b"HTTP/1.1 407 Proxy Authentication Required")
    try:
        rep407 = check_env(
            env={"HTTPS_PROXY": f"http://127.0.0.1:{port407}"},
            check_network=True,
            network_timeout_s=1.0,
            network_endpoints=(("github", "git_upstream", "github.example", 443),),
        )
        assert rep407.network_probe is not None
        assert rep407.network_probe.endpoints[0].status == "proxy_auth_required"
        assert any(w.code == "proxy_auth_required" for w in rep407.warnings)
    finally:
        t407.join(timeout=2.0)
        srv407.close()

    # HTTP proxy 200 Connection Established
    srv200, port200, t200 = _start_connect_proxy(b"HTTP/1.1 200 Connection Established")
    try:
        rep200 = check_env(
            env={"HTTPS_PROXY": f"http://127.0.0.1:{port200}"},
            check_network=True,
            network_timeout_s=1.0,
            network_endpoints=(("github", "git_upstream", "github.example", 443),),
        )
        assert rep200.network_probe is not None
        ep = rep200.network_probe.endpoints[0]
        assert ep.reachable is True and ep.status == "ok" and ep.detail == "via_http_proxy"
    finally:
        t200.join(timeout=2.0)
        srv200.close()


@pytest.mark.tier0
def test_mesh_clos_unwired_plane_advisory_in_fabric_and_env(tmp_path: Path) -> None:
    root, topo = _mesh_clos_docs(active_layer=0)
    ev = parse_fabric_topology(root, topo, physical_device_id=0, rootinfo_path=tmp_path / "root.json")
    assert ev.graph_kind == "mesh_clos"
    assert ev.active_net_layers == (0,)
    assert ev.clos_net_layers == (1,)

    rep = classify_fabric(
        replace(ev, dcmi_board_id="0x03", boot_id=str(UUID(int=1)), free_hugepages_1g=2)
    )
    preflight = preflight_fabric(rep, port=_unused_loopback_port())
    assert dict(preflight.recommended_env) == {"HCCL_USE_NET_LAYER": "0"}
    assert any("HCCL_USE_NET_LAYER=0" in item for item in preflight.advisories)

    # global_clos with active layer 1 has NO unwired CLOS plane
    g_root, g_topo = _mesh_clos_docs(active_layer=1)
    g_ev = parse_fabric_topology(g_root, g_topo, physical_device_id=0, rootinfo_path=tmp_path / "g.json")
    assert g_ev.graph_kind == "global_clos"
    assert g_ev.active_net_layers == (1,) and g_ev.clos_net_layers == (1,)
    g_rep = classify_fabric(
        replace(g_ev, dcmi_board_id="0x46", boot_id=str(UUID(int=1)), free_hugepages_1g=2)
    )
    g_pre = preflight_fabric(g_rep, port=_unused_loopback_port())
    assert g_pre.recommended_env == () and g_pre.advisories == ()

    # check env fabric layer collector + rule
    (tmp_path / "hccl_rootinfo.json").write_bytes(root)
    (tmp_path / "atlas.json").write_bytes(topo)
    topo_950 = tmp_path / "topo_950"
    topo_950.mkdir()
    summary = _collect_fabric_layer_summary(
        rootinfo_path=str(tmp_path / "hccl_rootinfo.json"),
        topo_950_dir=str(topo_950),
    )
    assert summary == {
        "rootinfo_present": True,
        "ascend_950_topo_present": True,
        "fabric_active_net_layers": [0],
        "fabric_clos_net_layers": [1],
        "fabric_parse_errors": [],
    }

    host = HostEnvProbe(
        is_container=True,
        cann_home=None,
        cann_version=None,
        cann_env_sourced=True,
        driver_version=None,
        davinci_devices=("/dev/davinci0", "/dev/davinci1"),
        visible_devices_env=None,
        shm_total_mb=16384,
        shm_free_mb=16000,
        ulimit_nofile_soft=65535,
        ulimit_memlock_kb=-1,
        rootinfo_present=True,
        ascend_950_topo_present=True,
        fabric_active_net_layers=(0,),
        fabric_clos_net_layers=(1,),
    )
    issues: list[PreflightIssue] = []
    rec: dict[str, str] = {}
    _check_host_probe_rules(host, multi_node=False, issues=issues, env={}, recommended=rec)
    assert any(i.code == "hccl_unwired_clos_plane" for i in issues)
    assert rec["HCCL_USE_NET_LAYER"] == "0"

    # Once HCCL_USE_NET_LAYER=0 is set, warning clears
    issues_ok: list[PreflightIssue] = []
    rec_ok: dict[str, str] = {}
    _check_host_probe_rules(
        host, multi_node=False, issues=issues_ok, env={"HCCL_USE_NET_LAYER": "0"}, recommended=rec_ok
    )
    assert not any(i.code == "hccl_unwired_clos_plane" for i in issues_ok)
    assert "HCCL_USE_NET_LAYER" not in rec_ok

    # Container on Ascend 950 missing /etc/hccl_rootinfo.json emits warning
    missing_host = replace(host, rootinfo_present=False, fabric_active_net_layers=(), fabric_clos_net_layers=())
    issues_missing: list[PreflightIssue] = []
    _check_host_probe_rules(missing_host, multi_node=False, issues=issues_missing, env={})
    assert any(i.code == "hccl_rootinfo_missing_in_container" for i in issues_missing)


@pytest.mark.tier0
def test_remote_env_script_collects_stack_and_network_in_one_rtt(tmp_path: Path) -> None:
    open_srv, open_port = _start_tcp_listener()
    closed_port = _unused_loopback_port()
    try:
        def _isolated_runner(_target: str, script: str, payload: dict[str, object]) -> dict[str, object]:
            proc = run_owned(
                ProcessSpec(
                    argv=(sys.executable, "-I", "-c", script),
                    deadline=Deadline.from_timeout(10.0),
                    stdin_bytes=json.dumps(payload).encode("utf-8"),
                    env_overrides=(
                        ("HF_ENDPOINT", ""),
                        ("HTTPS_PROXY", "http://bob:topsecret_remote@proxy.example:8080"),
                    ),
                    max_capture_bytes=256 * 1024,
                )
            )
            assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
            return json.loads(proc.stdout.decode("utf-8"))

        report = check_env(
            target="remote-sim",
            shm_dir=tmp_path,
            check_network=True,
            network_timeout_s=0.5,
            network_endpoints=(
                ("huggingface", "model_hub", "127.0.0.1", closed_port),
                ("hf_mirror", "model_mirror", "127.0.0.1", open_port),
            ),
            remote_runner=_isolated_runner,
        )
        assert report.executed_remotely is True
        assert isinstance(report.stack_inventory, StackInventory)
        assert report.stack_inventory.python_executable == sys.executable
        assert isinstance(report.network_probe, NetworkProbeReport)
        assert dict(report.recommended_env).get("HF_ENDPOINT") == "https://hf-mirror.com"
        assert all("topsecret_remote" not in item for item in report.network_probe.proxy_env)
        assert "_probe_network_endpoints" in build_remote_env_script()
    finally:
        open_srv.close()


@pytest.mark.tier0
def test_cli_network_flag_schema_and_offline_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for sub in ("env", "preflight"):
        assert check_cli_main([sub, "--schema"]) == 0
        out = capsys.readouterr().out
        schema = json.loads(out)
        opts = {opt["name"] for opt in schema["options"]}
        assert {"--network", "--network-timeout"} <= opts

    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    rc = check_cli_main(["env", "--network", "--json"])
    packet = json.loads(capsys.readouterr().out)
    assert packet["schema"] == "mindie.result/1"
    expected_rc = 0 if packet["payload"]["valid"] else 3
    assert rc == expected_rc
    assert packet["payload"]["network_probe"]["offline"] is True
    assert packet["payload"]["stack_inventory"]["python_executable"] == sys.executable
