# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical fabric evidence. No device context, rank group or driver doubles."""

from __future__ import annotations

import hashlib
import json
import socket
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from uuid import UUID

import pytest
from mindie_agent.check import (
    FabricEvidence,
    FabricPortProbe,
    FabricTopologyReport,
    check_fabric,
    classify_board_id,
    classify_fabric,
    detect_fabric_topology,
    parse_fabric_topology,
    preflight_fabric,
    probe_fabric_ports,
    validate_fabric_consensus,
)
from mindie_agent.check.cli import main
from mindie_agent.check.fabric import (
    MAX_FILE_BYTES,
    _dcmi_call,
    _dcmi_result,
    _host_facts,
    _probe_descriptors,
)
from mindie_agent.core.process import Deadline

_BOOT = str(UUID(int=1))
# Port pairs observed on the 8-peer Atlas 850 host. Device addresses are synthetic.
_A5_PORTS = (
    (7, 7),
    (6, 6),
    (5, 5),
    (4, 4),
    (3, 4),
    (2, 4),
    (1, 4),
    (5, 5),
    (6, 6),
    (4, 3),
    (3, 3),
    (2, 3),
    (1, 3),
    (7, 7),
    (4, 2),
    (3, 2),
    (2, 2),
    (1, 2),
    (4, 1),
    (3, 1),
    (2, 1),
    (1, 1),
    (7, 7),
    (6, 6),
    (5, 5),
    (5, 5),
    (6, 6),
    (7, 7),
)


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def _documents(
    kind: str = "mesh_clos",
    *,
    missing_pair: bool = False,
    host_addr: bool = False,
    invalid_eid: bool = False,
    missing_port: bool = False,
) -> tuple[bytes, bytes]:
    """Reproduce HCCL v2, including non-active upper layers from a5-dev."""
    size = 8 if kind == "mesh_clos" else 4
    edges: list[dict[str, object]] = []
    ranks = []
    if kind != "global_clos":
        for i, (a, b) in enumerate(combinations(range(size), 2)):
            if missing_pair and (a, b) == (0, 1):
                continue
            ap, bp = _A5_PORTS[i] if size == 8 else (b, a + 1)
            edges.append(
                dict(
                    net_layer=0,
                    link_type="PEER2PEER",
                    topo_type="1DMESH",
                    local_a=a,
                    local_b=b,
                    local_a_ports=[f"1/{ap}"],
                    local_b_ports=[f"1/{bp}"],
                    protocols=["UB_CTP", "UB_MEM"],
                    position="DEVICE",
                )
            )
    if kind == "mesh_pcie":
        edges.append(
            dict(
                net_layer=1,
                link_type="PEER2PEER",
                topo_type="PCIE",
                local_a=0,
                local_b=1,
                protocols=["PCIE"],
                position="DEVICE",
            )
        )
    for device in range(size):
        if kind != "mesh_pcie":
            edges.append(
                dict(
                    net_layer=1,
                    link_type="PEER2NET",
                    topo_type="CLOS",
                    local_a=device,
                    local_a_ports=[f"0/{p}" for p in range(1, 9)],
                    protocols=["UB_CTP", "UB_MEM"],
                    position="DEVICE",
                )
            )
        edges.extend(
            [
                dict(
                    net_layer=2,
                    link_type="PEER2NET",
                    topo_type="",
                    local_a=device,
                    local_a_ports=["1/8"],
                    protocols=["UBOE"],
                    position="DEVICE",
                ),
                dict(
                    net_layer=3,
                    link_type="PEER2NET",
                    topo_type="",
                    local_a=device,
                    local_a_ports=["d2h"],
                    protocols=["ROCE"],
                    position="HOST",
                ),
            ]
        )
        layer = int(kind == "global_clos")
        ports = [f"0/{p}" for p in range(1, 9)] if layer else [f"1/{p}" for p in range(1, size)]
        if missing_pair and device < 2:
            ports.remove("1/1")
        if missing_port and not device:
            ports.pop()
        addresses = [
            dict(
                addr_type="EID",
                addr=("bad" if invalid_eid and not i else f"{device * 10 + i + 1:032x}"),
                ports=[p],
                plane_id="plane_1",
            )
            for i, p in enumerate(ports)
        ]
        levels = [dict(net_layer=layer, net_type="TOPO_FILE_DESC", rank_addr_list=addresses)]
        if host_addr:
            levels.append(
                dict(
                    net_layer=3,
                    net_type="TOPO_FILE_DESC",
                    rank_addr_list=[dict(addr_type="IP", addr="192.0.2.5", ports=["d2h"])],
                )
            )
        ranks.append(dict(device_id=device, local_id=device, level_list=levels))
    return (
        _json(dict(version="2.0", topo_file_path="atlas.json", rank_count=size, rank_list=ranks)),
        _json(
            dict(
                version="2.0",
                peer_count=size,
                peer_list=[dict(local_id=i) for i in range(size)],
                edge_count=len(edges),
                edge_list=edges,
            )
        ),
    )


def test_a5_dev_anonymized_rootinfo_active_layer_and_unlisted_board(tmp_path: Path) -> None:
    # Real read-only observation: 8 ranks, 52 edges, board 0x31, main board 0x27,
    # no available 1 GiB pages. A mesh+Clos graph alone cannot authorize this board.
    root, topo = _documents()
    assert len(json.loads(topo)["edge_list"]) == 52
    evidence = parse_fabric_topology(
        root, topo, physical_device_id=5, rootinfo_path=tmp_path / "root"
    )
    assert evidence.reasons == ()
    assert (evidence.graph_kind, evidence.rank_count, evidence.mesh_edges, evidence.clos_edges) == (
        "mesh_clos",
        8,
        28,
        8,
    )
    assert evidence.filtered_d2h_ports == 8 and evidence.physical_device_id == 5
    assert evidence.rootinfo_sha256 == hashlib.sha256(root).hexdigest()
    assert evidence.topo_sha256 == hashlib.sha256(topo).hexdigest()
    assert evidence.topo_file_path == str(tmp_path / "atlas.json")
    # The independent npu-smi observations above are not DCMI results.
    # The installed driver rejected dcmi_init with -8255 before any board query.
    probe = _dcmi_result("init -8255\n", 5)
    report = classify_fabric(
        replace(
            evidence,
            dcmi_stage=probe.dcmi_stage,
            dcmi_return_code=probe.dcmi_return_code,
            reasons=probe.reasons,
            free_hugepages_1g=0,
            boot_id=_BOOT,
        )
    )
    assert report.kind == "unknown" and report.evidence.dcmi_board_id == ""
    assert report.evidence.dcmi_return_code == -8255 and report.evidence.dcmi_stage == "init"
    assert classify_board_id("0x31") == classify_board_id("0x27") == "unknown"
    result = preflight_fabric(report)
    assert not result.valid and set(result.reasons) >= {"dcmi_unavailable", "no_free_1g_hugepages"}


@pytest.mark.parametrize(
    ("board", "kind"),
    [
        ("0x03", "mesh_clos"),
        ("0x07", "mesh_clos"),
        ("0x46", "global_clos"),
        ("0x48", "global_clos"),
        ("0x6c", "mesh_pcie"),
    ],
)
def test_board_and_graph_must_agree(board: str, kind: str) -> None:
    evidence = parse_fabric_topology(*_documents(kind, host_addr=True))
    assert evidence.filtered_d2h_ports == evidence.rank_count
    assert evidence.filtered_pcie_edges == int(kind == "mesh_pcie")
    assert evidence.graph_kind == classify_board_id(board) == kind
    assert classify_fabric(replace(evidence, dcmi_board_id=board)).kind == kind
    other = "0x46" if kind != "global_clos" else "0x03"
    mismatch = classify_fabric(replace(evidence, dcmi_board_id=other))
    assert mismatch.kind == "unknown" and mismatch.evidence.reasons == ("board_graph_mismatch",)


def test_mesh4_is_a_clique_not_just_four_peers() -> None:
    evidence = parse_fabric_topology(*_documents("mesh_pcie", missing_pair=True))
    assert evidence.reasons == ("incomplete_mesh",)
    assert classify_fabric(replace(evidence, dcmi_board_id="0x6C")).kind == "unknown"


def test_invalid_eid_missing_port_device_and_duplicate_keys() -> None:
    assert parse_fabric_topology(*_documents(invalid_eid=True)).reasons == ("invalid_eid",)
    assert parse_fabric_topology(*_documents(missing_port=True)).reasons == ("port_mismatch",)
    root, topo = _documents()
    assert parse_fabric_topology(root, topo, physical_device_id=9).reasons == (
        "device_not_in_rootinfo",
    )
    assert parse_fabric_topology(root, b'{"version":"2.0",' + topo[1:]).reasons == (
        "topology_invalid",
    )
    assert parse_fabric_topology(root, topo.replace(b'"1/7"', b'"1/77"')).reasons == (
        "port_mismatch",
    )
    assert parse_fabric_topology(root, b" " * (MAX_FILE_BYTES + 1)).reasons == (
        "topology_too_large",
    )


@pytest.mark.parametrize("implicit", [True, False])
def test_bad_descriptors_never_use_dcmi(tmp_path: Path, implicit: bool) -> None:
    path = tmp_path / "hccl_rootinfo.json"
    path.write_bytes(b"{broken")
    bad = _probe_descriptors(path, 0, implicit_default=implicit)
    assert bad.reasons == ("rootinfo_invalid",) and not bad.dcmi_board_id
    assert bad.rootinfo_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    root, _ = _documents()
    path.write_bytes(root)
    assert _probe_descriptors(path, 0, implicit_default=implicit).reasons == (
        "topology_unreadable",
    )
    (tmp_path / "atlas.json").write_bytes(b"null")
    invalid = _probe_descriptors(path, 0, implicit_default=implicit)
    assert invalid.reasons == ("topology_invalid",) and not invalid.dcmi_board_id
    with path.open("wb") as stream:
        stream.truncate(MAX_FILE_BYTES + 1)
    assert _probe_descriptors(path, 0, implicit_default=implicit).reasons == ("rootinfo_too_large",)


def test_explicit_missing_and_dangling_default_never_downgrade(tmp_path: Path) -> None:
    path = tmp_path / "missing"
    report = detect_fabric_topology(path)
    assert report.kind == "unknown" and "rootinfo_missing" in report.evidence.reasons
    assert report.evidence.dcmi_stage == "not_run"
    assert report.evidence.dcmi_board_id == ""
    if sys.platform != "win32":
        path.symlink_to(tmp_path / "absent")
        assert _probe_descriptors(path, 0, implicit_default=True).reasons == ("rootinfo_missing",)


def test_dcmi_timeout_kills_only_isolated_process_and_rejects_ambiguous_board(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "starts"
    with pytest.raises(ValueError, match="dcmi_timeout"):
        _dcmi_call(
            (
                sys.executable,
                "-I",
                "-c",
                "import sys,time; open(sys.argv[1],'a').write('1'); time.sleep(20)",
                str(marker),
            ),
            Deadline.from_timeout(1.0, cleanup_grace_s=0.1),
        )
    assert marker.read_text() == "1"
    assert "torch_npu" not in sys.modules
    for text in (
        "Main Board ID: 0x03",
        "board 0 0x07\nboard 0 0x03",
        "board 0 03",
        "init 0 0x07",
        "board -2 0x07",
        "mapping 0",
        "board 0",
    ):
        with pytest.raises(ValueError, match="dcmi_invalid"):
            _dcmi_result(text, 0)
    success = _dcmi_result("board 0 0x3\n", 3)
    assert success.dcmi_board_id == "0x03" and success.physical_device_id == 3
    assert success.dcmi_return_code == 0 and success.dcmi_stage == "board"


def _rank(rank: int, board: str = "0x6C") -> FabricTopologyReport:
    evidence = parse_fabric_topology(*_documents(classify_board_id(board)), physical_device_id=rank)
    return classify_fabric(
        replace(evidence, dcmi_board_id=board, boot_id=_BOOT, free_hugepages_1g=2),
        rank=rank,
        world_size=2,
    )


def test_consensus_coverage_boot_physical_and_seal_guards() -> None:
    left, right = _rank(0), _rank(1)
    assert validate_fabric_consensus((right, left)).status == "agreed"
    for ranks in ((), (left,), (left, left)):
        assert "incomplete_ranks" in validate_fabric_consensus(ranks).reasons
    assert "topology_mismatch" in validate_fabric_consensus((left, _rank(1, "0x48"))).reasons
    for facts, reason in (
        (replace(right.evidence, physical_device_id=0), "duplicate_device"),
        (replace(right.evidence, reasons=("topology_invalid",)), "evidence_mismatch"),
        (replace(right.evidence, reasons=("default_rootinfo_absent",)), "evidence_mismatch"),
        (replace(right.evidence, dcmi_board_id="0x07"), "evidence_mismatch"),
        (replace(right.evidence, boot_id=""), "boot_id_unavailable"),
        (replace(right.evidence, boot_id=str(UUID(int=2))), "boot_id_mismatch"),
        (replace(right.evidence, rootinfo_sha256="b" * 64), "evidence_mismatch"),
    ):
        assert reason in validate_fabric_consensus((left, replace(right, evidence=facts))).reasons
    other = _rank(1, "0x07")
    remote = replace(
        other.evidence, boot_id=str(UUID(int=2)), rootinfo_sha256="a" * 64, physical_device_id=0
    )
    assert (
        validate_fabric_consensus((_rank(0, "0x03"), replace(other, evidence=remote))).status
        == "agreed"
    )


def test_host_facts_hugepage_reservations_and_missing_files(tmp_path: Path) -> None:
    boot = tmp_path / "boot_id"
    missing = _host_facts(FabricEvidence(0), boot, tmp_path)
    assert missing.reasons == ("boot_id_unavailable", "hugepages_unavailable")
    boot.write_text(_BOOT)
    (tmp_path / "free_hugepages").write_text("4\n")
    (tmp_path / "resv_hugepages").write_text("4\n")
    assert _host_facts(FabricEvidence(0), boot, tmp_path).reasons == ("no_free_1g_hugepages",)
    (tmp_path / "resv_hugepages").write_text("1")
    assert _host_facts(FabricEvidence(0), boot, tmp_path).free_hugepages_1g == 3


@pytest.mark.parametrize("offset", [0, 2])
def test_real_tcp_pair_collision_and_peer_preflight(offset: int) -> None:
    left, right = _rank(0), _rank(1)
    port = 0
    for candidate in range(42000, 42200, 4):
        initial = probe_fabric_ports(candidate)
        if not initial.occupied_ports and not initial.unverified_ports:
            port = candidate
            break
    assert port > 0
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", port + offset))
        probe = probe_fabric_ports(port)
        assert isinstance(probe, FabricPortProbe)
        assert probe.port_pair == (port, port + 2) and port + offset in probe.occupied_ports
        result = preflight_fabric(left, peers=(right,), port=port)
        assert not result.valid and "port_in_use" in result.reasons
        assert port + offset in result.occupied_ports
    released = preflight_fabric(left, peers=(right,), port=port)
    assert released.valid and released.topology.evidence.consensus == "agreed"
    assert not released.occupied_ports and not released.unverified_ports
    peer = replace(
        right,
        evidence=replace(right.evidence, free_hugepages_1g=0, reasons=("no_free_1g_hugepages",)),
    )
    assert validate_fabric_consensus([left, peer]).status == "agreed"
    assert not preflight_fabric(left, peers=(peer,), port=port).valid
    assert not preflight_fabric(left, port=port).valid


def test_fabric_cli_envelope_and_invalid_ports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(b"[]")
    assert (
        main(["fabric", "--rootinfo", str(path), "--device-id", "5", "--port", "40000", "--json"])
        == 3
    )
    stdio = capsys.readouterr()
    packet = json.loads(stdio.out)
    assert stdio.err == "" and packet["schema"] == "mindie.result/1"
    assert packet["error_code"] == "FABRIC_PREFLIGHT_FAILED"
    assert packet["payload"]["port_pair"] == [40000, 40002]
    assert packet["payload"]["topology"]["evidence"]["physical_device_id"] == 5
    assert "rootinfo_invalid" in packet["payload"]["reasons"]
    for port in (0, -1, 65534, 65535):
        with pytest.raises(ValueError, match="port"):
            check_fabric(path, port=port)


def test_fabric_cli_schema_and_invalid_input(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fabric", "--schema"]) == 0
    capture = capsys.readouterr()
    schema = json.loads(capture.out)
    assert not capture.err and schema["command"] == "mindie-agent check fabric"
    assert schema["schema"] == "mindie-cli-schema/1" and schema["description"]
    assert {"--port", "--rootinfo", "--device-id", "--json"} <= {
        option["name"] for option in schema["options"]
    }
    assert main(["fabric", "--port", "65534", "--json"]) == 2
    capture = capsys.readouterr()
    assert not capture.err and json.loads(capture.out)["error_code"] == "VALIDATION_ERROR"


def test_only_an_absent_implicit_default_can_authorize_board_only_detection() -> None:
    missing = FabricEvidence(0, dcmi_board_id="0x46", reasons=("rootinfo_missing",))
    assert classify_fabric(missing).kind == "unknown"
    implicit = replace(
        missing, reasons=("default_rootinfo_absent",), free_hugepages_1g=1, boot_id=_BOOT
    )
    report = classify_fabric(implicit)
    assert report.kind == "global_clos"
    assert validate_fabric_consensus([report]).status == "local_only"
    unsealed = replace(_rank(1).evidence, topo_sha256="")
    assert (
        validate_fabric_consensus([_rank(0), replace(_rank(1), evidence=unsealed)]).status
        == "rejected"
    )


def test_contract_rejects_unbounded_paths_and_malformed_seals() -> None:
    with pytest.raises(ValueError, match="path"):
        FabricEvidence(0, rootinfo_path="界" * 1500)
    with pytest.raises(ValueError, match="SHA-256"):
        FabricEvidence(0, topo_sha256="g" * 64)
    with pytest.raises(ValueError, match="boot_id"):
        FabricEvidence(0, boot_id=str(UUID(int=0)))
    with pytest.raises(ValueError, match="hugepage"):
        FabricEvidence(0, free_hugepages_1g=-1)


@pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 unavailable")
def test_ipv6_only_listener_is_a_port_conflict() -> None:
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        listener.bind(("::1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = preflight_fabric(_rank(0), peers=(_rank(1),), port=port - 2)
        assert port in result.occupied_ports and not result.valid
