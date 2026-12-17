# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend 950 host-local fabric inspection without a device runtime.

Rootinfo v2 names the active network layers. The hardware graph may also
describe unwired layers, so compare ports on each *declared* (peer, layer)
and use the complete device graph to distinguish mesh, Clos and PCIe.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import socket
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast
from uuid import UUID

from mindie_agent.check.api import FabricPortProbe
from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.fabric import (
    DcmiStage,
    FabricConsensus,
    FabricEvidence,
    FabricPreflightResult,
    FabricReason,
    FabricTopologyKind,
    FabricTopologyReport,
)
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

DEFAULT_ROOTINFO = Path("/etc/hccl_rootinfo.json")
DEFAULT_PORT = 29500
MAX_FILE_BYTES = 16 * 1024 * 1024
_DCMI_TIMEOUT_S = 5.0
_HUGEPAGES = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_BOARDS: dict[int, FabricTopologyKind] = {
    0x03: "mesh_clos",
    0x07: "mesh_clos",
    0x46: "global_clos",
    0x48: "global_clos",
    0x6C: "mesh_pcie",
}
_HOST_FAILURES = frozenset(("boot_id_unavailable", "hugepages_unavailable", "no_free_1g_hugepages"))
_Port = tuple[int, int, str]  # local_id, net_layer, port


class _Invalid(ValueError):
    def __init__(self, reason: FabricReason) -> None:
        super().__init__(reason)
        self.reason = reason


def classify_board_id(board_id: str) -> FabricTopologyKind:
    """Accept only the DCMI Board ID, never a product name or a rank group."""
    if not re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", board_id):
        return "unknown"
    key = int(board_id, 16)
    if key not in _BOARDS:
        return "unknown"
    return _BOARDS[key]


def _number(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected non-negative integer")
    return value


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise ValueError("expected JSON array")
    return [_object(row) for row in value]


def _strings(value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(s, str) and s and s == s.strip() for s in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError("expected non-empty distinct names")
    return tuple(value)


def _document(raw: bytes) -> dict[str, object]:
    doc = _object(load_json(raw, max_bytes=MAX_FILE_BYTES))
    if doc["version"] != "2.0":
        raise ValueError("unsupported descriptor version")
    return doc


@dataclass(frozen=True, slots=True)
class _Ranks:
    peers: set[int]
    layers: set[tuple[int, int]]
    ports: set[_Port]
    host_ports: set[_Port]


def _parse_ranks(doc: dict[str, object], device: int) -> _Ranks:
    ranks = _rows(doc["rank_list"])
    peers: set[int] = set()
    devices: set[int] = set()
    layers: set[tuple[int, int]] = set()
    ports: set[_Port] = set()
    host_ports: set[_Port] = set()
    if not ranks or len(ranks) != _number(doc["rank_count"]):
        raise _Invalid("rootinfo_invalid")
    for rank in ranks:
        peer, physical = _number(rank["local_id"]), _number(rank["device_id"])
        if peer in peers or physical in devices:
            raise _Invalid("rootinfo_invalid")
        peers.add(peer)
        devices.add(physical)
        for level in _rows(rank["level_list"]):
            layer = _number(level["net_layer"])
            if (peer, layer) in layers:
                raise _Invalid("rootinfo_invalid")
            layers.add((peer, layer))
            for addr in _rows(level["rank_addr_list"]):
                for name in _strings(addr["ports"]):
                    key = peer, layer, name
                    if name.casefold() == "d2h":
                        host_ports.add((peer, layer, "d2h"))
                        continue
                    if (
                        addr["addr_type"] != "EID"
                        or not isinstance(addr["addr"], str)
                        or not re.fullmatch(r"[0-9a-fA-F]{32}", addr["addr"])
                    ):
                        raise _Invalid("invalid_eid")
                    if key in ports:
                        raise _Invalid("port_mismatch")
                    ports.add(key)
    if device not in devices:
        raise _Invalid("device_not_in_rootinfo")
    return _Ranks(peers, layers, ports, host_ports)


def _graph_kind(neighbors: dict[int, set[int]], clos: set[int]) -> FabricTopologyKind:
    peers = set(neighbors)
    if clos and clos != peers:
        raise _Invalid("unsupported_graph")
    if not any(neighbors.values()):
        if clos:
            return "global_clos"
        raise _Invalid("unsupported_graph")
    # Equality of closed neighborhoods proves a disjoint union of cliques,
    # including the six independent edges required for each four-device mesh.
    remaining = peers.copy()
    while remaining:
        peer = remaining.pop()
        group = neighbors[peer] | {peer}
        if (
            len(group) < 2
            or (not clos and len(group) != 4)
            or any(neighbors[node] != group - {node} for node in group)
        ):
            raise _Invalid("incomplete_mesh")
        remaining.difference_update(group)
    return "mesh_clos" if clos else "mesh_pcie"


def _parse_edges(doc: dict[str, object], ranks: _Ranks, evidence: FabricEvidence) -> FabricEvidence:
    peers = [_number(p["local_id"]) for p in _rows(doc["peer_list"])]
    edges = _rows(doc["edge_list"])
    if (
        len(peers) != _number(doc["peer_count"])
        or len(peers) != len(ranks.peers)
        or set(peers) != ranks.peers
        or len(edges) != _number(doc["edge_count"])
    ):
        raise _Invalid("topology_invalid")
    neighbors: dict[int, set[int]] = {peer: set() for peer in peers}
    clos: set[int] = set()
    clos_layers: set[int] = set()
    active_peers: set[int] = set()
    ports: set[_Port] = set()
    host_ports = ranks.host_ports.copy()
    pcie_ports: set[_Port] = set()
    pcie_count = mesh_count = clos_count = 0
    for edge in edges:
        layer = _number(edge["net_layer"])
        link, kind = edge["link_type"], edge["topo_type"]
        protocols = {s.upper() for s in _strings(edge["protocols"])}
        if link not in ("PEER2PEER", "PEER2NET"):
            raise _Invalid("topology_invalid")
        ends = ("local_a", "local_b") if link == "PEER2PEER" else ("local_a",)
        endpoints = [_number(edge[end]) for end in ends]
        if not ranks.peers.issuperset(endpoints) or len(set(endpoints)) != len(ends):
            raise _Invalid("topology_invalid")
        pcie = "PCIE" in protocols or kind in ("PCIE", "PCIe")
        edge_ports: set[_Port] = set()
        for end, peer in zip(ends, endpoints, strict=True):
            if pcie and (end + "_ports" not in edge or edge[end + "_ports"] == []):
                continue
            for name in _strings(edge[end + "_ports"]):
                key = peer, layer, name
                if name.casefold() == "d2h":
                    host_ports.add((peer, layer, "d2h"))
                else:
                    edge_ports.add(key)
        if pcie:
            pcie_count += 1
            pcie_ports.update(edge_ports)
            continue
        if not edge_ports:
            continue
        if edge["position"] != "DEVICE" or {p[0] for p in edge_ports} != set(endpoints):
            raise _Invalid("topology_invalid")
        if ports & edge_ports:
            raise _Invalid("port_mismatch")
        ports.update(edge_ports)
        if link == "PEER2PEER" and kind == "1DMESH":
            a, b = endpoints
            neighbors[a].add(b)
            neighbors[b].add(a)
            mesh_count += 1
        elif link == "PEER2NET" and kind == "CLOS":
            clos.add(endpoints[0])
            clos_layers.add(layer)
            clos_count += 1
        elif link == "PEER2NET" and kind == "" and protocols == {"UBOE"}:
            continue
        else:
            raise _Invalid("unsupported_graph")
        active_peers.update(peer for peer in endpoints if (peer, layer) in ranks.layers)
    active = {key for key in ports if key[:2] in ranks.layers}
    if active != ranks.ports - pcie_ports or active_peers != ranks.peers or ports & pcie_ports:
        raise _Invalid("port_mismatch")
    return replace(
        evidence,
        graph_kind=_graph_kind(neighbors, clos),
        mesh_edges=mesh_count,
        clos_edges=clos_count,
        filtered_d2h_ports=len(host_ports),
        filtered_pcie_edges=pcie_count,
        active_net_layers=tuple(sorted({layer for _, layer in ranks.layers})),
        clos_net_layers=tuple(sorted(clos_layers)),
    )


def _read_file(path: Path, too_large: FabricReason) -> bytes:
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("invalid descriptor path")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > MAX_FILE_BYTES:
            raise _Invalid(too_large)
        raw = stream.read(size)
        if len(raw) != size or os.fstat(stream.fileno()).st_size != size:
            raise ValueError("fabric descriptor changed during read")
    return raw


def _parse_root(raw: bytes, path: Path, device: int) -> tuple[Path, _Ranks]:
    root = _document(raw)
    ref = root["topo_file_path"]
    if not isinstance(ref, str) or not ref.strip() or "\x00" in ref:
        raise _Invalid("rootinfo_invalid")
    return path.parent / ref, _parse_ranks(root, device)


def parse_fabric_topology(
    rootinfo: bytes,
    topology: bytes,
    *,
    physical_device_id: int = 0,
    rootinfo_path: str | Path = DEFAULT_ROOTINFO,
) -> FabricEvidence:
    """Parse and seal two immutable v2 documents without filesystem or driver access."""
    if not isinstance(rootinfo, bytes) or not isinstance(topology, bytes):
        raise TypeError("both fabric descriptors must be bytes")
    return _descriptors(Path(rootinfo_path), physical_device_id, rootinfo, topology)


def _descriptors(
    path: Path, device: int, rootinfo: bytes | None = None, topology: bytes | None = None
) -> FabricEvidence:
    evidence = FabricEvidence(_number(device))
    reason: FabricReason = "rootinfo_invalid"
    try:
        evidence = replace(evidence, rootinfo_path=str(path))
        raw = _read_file(path, "rootinfo_too_large") if rootinfo is None else rootinfo
        if len(raw) > MAX_FILE_BYTES:
            raise _Invalid("rootinfo_too_large")
        evidence = replace(evidence, rootinfo_sha256=hashlib.sha256(raw).hexdigest())
        topo, ranks = _parse_root(raw, path, device)
        reason = "topology_invalid"
        evidence = replace(evidence, topo_file_path=str(topo), rank_count=len(ranks.peers))
        data = _read_file(topo, "topology_too_large") if topology is None else topology
        if len(data) > MAX_FILE_BYTES:
            raise _Invalid("topology_too_large")
        evidence = replace(evidence, topo_sha256=hashlib.sha256(data).hexdigest())
        return _parse_edges(_document(data), ranks, evidence)
    except _Invalid as exc:
        reason = exc.reason
    except TimeoutError:
        raise
    except FileNotFoundError:
        reason = "topology_unreadable" if evidence.topo_file_path else "rootinfo_missing"
    except OSError:
        reason = "topology_unreadable" if evidence.topo_file_path else "rootinfo_unreadable"
    except (KeyError, ValueError):
        return replace(evidence, reasons=(reason,))
    return replace(evidence, reasons=(reason,))


def _dcmi_call(argv: tuple[str, ...], deadline: Deadline) -> str:
    try:
        result = run_owned(
            ProcessSpec(
                argv=argv,
                deadline=deadline,
                max_capture_bytes=64 * 1024,
                env_overrides=(("LC_ALL", "C"),),
            )
        )
    except TimeoutError:
        raise
    except OSError as exc:
        raise _Invalid("dcmi_unavailable") from exc
    if result.timed_out:
        raise _Invalid("dcmi_timeout")
    if result.exit_code != 0:
        raise _Invalid("dcmi_unavailable")
    if result.output_errors or result.stdout_truncated:
        raise _Invalid("dcmi_invalid")
    try:
        return result.stdout.decode("utf-8")
    except UnicodeError as exc:
        raise _Invalid("dcmi_invalid") from exc


# Isolated stdlib interpreter. Only scalar public DCMI entry points, no driver
# structures, device runtime, inherited site packages or retry on a failed call.
_DCMI_QUERY = """
import ctypes as c
import sys

driver = c.CDLL("libdcmi.so")
driver.dcmi_init.argtypes = ()
rc = driver.dcmi_init()
if rc:
    print("init", rc)
    sys.exit(0)
card, chip = c.c_int(-1), c.c_int(-1)
mapping = driver.dcmi_get_card_id_device_id_from_phyid
mapping.argtypes = (c.POINTER(c.c_int), c.POINTER(c.c_int), c.c_uint)
rc = mapping(c.byref(card), c.byref(chip), int(sys.argv[1]))
if rc or card.value < 0 or chip.value < 0:
    print("mapping", rc)
    sys.exit(0)
board = c.c_uint()
query = driver.dcmi_get_device_board_id
query.argtypes = (c.c_int, c.c_int, c.POINTER(c.c_uint))
rc = query(card, chip, c.byref(board))
if rc:
    print("board", rc)
else:
    print("board", 0, hex(board.value))
"""


def _dcmi_result(text: str, device: int) -> FabricEvidence:
    fields = text.split()
    if len(fields) not in (2, 3) or not re.fullmatch(r"-?[0-9]{1,10}", fields[1]):
        raise _Invalid("dcmi_invalid")
    stage, code = fields[0], int(fields[1])
    if stage not in ("init", "mapping", "board"):
        raise _Invalid("dcmi_invalid")
    if len(fields) == 2 and code:
        return FabricEvidence(
            device,
            dcmi_stage=cast(DcmiStage, stage),
            dcmi_return_code=code,
            reasons=("dcmi_unavailable",),
        )
    if (
        len(fields) != 3
        or stage != "board"
        or code
        or not re.fullmatch(r"0x[0-9a-fA-F]{1,8}", fields[2])
    ):
        raise _Invalid("dcmi_invalid")
    return FabricEvidence(
        device, dcmi_board_id=f"0x{int(fields[2], 16):02X}", dcmi_stage="board", dcmi_return_code=0
    )


def probe_dcmi_board(physical_device_id: int) -> FabricEvidence:
    """Resolve the physical device and query the board in one five-second child process."""
    if _number(physical_device_id) >= 1 << 32:
        raise ValueError("physical device ID exceeds uint32")
    argv = (sys.executable, "-I", "-S", "-c", _DCMI_QUERY, str(physical_device_id))
    deadline = Deadline.from_timeout(_DCMI_TIMEOUT_S, cleanup_grace_s=0.1)
    try:
        return _dcmi_result(_dcmi_call(argv, deadline), physical_device_id)
    except _Invalid as exc:
        return FabricEvidence(physical_device_id, reasons=(exc.reason,))


def _probe_descriptors(path: Path, device: int, *, implicit_default: bool) -> FabricEvidence:
    """Only absence of the implicit default permits a board-only classification."""
    evidence = _descriptors(path, device)
    absent = (
        implicit_default and evidence.reasons == ("rootinfo_missing",) and not path.is_symlink()
    )
    if evidence.reasons and not absent:
        return evidence
    if absent:
        evidence = replace(evidence, reasons=("default_rootinfo_absent",))
    board = probe_dcmi_board(device)
    return replace(
        evidence,
        dcmi_board_id=board.dcmi_board_id,
        dcmi_stage=board.dcmi_stage,
        dcmi_return_code=board.dcmi_return_code,
        reasons=evidence.reasons + board.reasons,
    )


def classify_fabric(
    evidence: FabricEvidence, *, rank: int = 0, world_size: int = 1
) -> FabricTopologyReport:
    """Require the board and physical graph to agree whenever both are present."""
    if _number(rank) >= _number(world_size):
        raise ValueError("rank must be in [0, world_size)")
    # Availability of host resources controls readiness independently of the
    # physical graph. Reclassify already gathered records using the same rules.
    reasons = tuple(r for r in evidence.reasons if r not in _HOST_FAILURES)
    board_only = reasons == ("default_rootinfo_absent",)
    if reasons and not board_only:
        return FabricTopologyReport("unknown", evidence, rank, world_size)
    kind = classify_board_id(evidence.dcmi_board_id)
    if kind == "unknown":
        evidence = replace(evidence, reasons=evidence.reasons + ("unknown_board_id",))
    elif not board_only and evidence.graph_kind != kind:
        evidence = replace(evidence, reasons=evidence.reasons + ("board_graph_mismatch",))
        kind = "unknown"
    elif (
        board_only
        and (
            evidence.rootinfo_sha256
            or evidence.topo_sha256
            or evidence.topo_file_path
            or evidence.graph_kind != "unknown"
        )
    ) or (not board_only and not (evidence.rootinfo_sha256 and evidence.topo_sha256)):
        evidence = replace(evidence, reasons=evidence.reasons + ("evidence_mismatch",))
        kind = "unknown"
    return FabricTopologyReport(kind, evidence, rank, world_size)


def detect_fabric_topology(
    rootinfo: str | Path | None = None,
    *,
    physical_device_id: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> FabricTopologyReport:
    """Collect a rank record for all-gather. No distributed runtime is needed here."""
    path = DEFAULT_ROOTINFO if rootinfo is None else Path(rootinfo)
    evidence = _probe_descriptors(path, physical_device_id, implicit_default=rootinfo is None)
    report = classify_fabric(evidence, rank=rank, world_size=world_size)
    return replace(report, evidence=_host_facts(report.evidence, _BOOT_ID, _HUGEPAGES))


def validate_fabric_consensus(records: Sequence[FabricTopologyReport]) -> FabricConsensus:
    """Validate an already-gathered job. Never initiate a collective to check one."""
    if not records:
        return FabricConsensus("rejected", ("incomplete_ranks",))
    reasons: list[FabricReason] = []
    if any(
        type(r.world_size) is not int or type(r.rank) is not int or r.world_size != len(records)
        for r in records
    ) or {r.rank for r in records} != set(range(len(records))):
        reasons.append("incomplete_ranks")
    if any(r.kind == "unknown" for r in records):
        reasons.append("unclassified_rank")
    if len({r.kind for r in records}) != 1:
        reasons.append("topology_mismatch")
    if any(r.kind == "mesh_pcie" for r in records):
        if not all(r.evidence.boot_id for r in records):
            reasons.append("boot_id_unavailable")
        elif len({r.evidence.boot_id for r in records}) != 1:
            reasons.append("boot_id_mismatch")
    # Rootinfo includes host-specific EIDs. Compare seals only within one boot.
    devices: set[tuple[str, int]] = set()
    seals: dict[str, tuple[str, str]] = {}
    for record in records:
        e = record.evidence
        if record.kind != "unknown" and classify_fabric(e).kind != record.kind:
            reasons.append("evidence_mismatch")
        if e.boot_id:
            key = e.boot_id, e.physical_device_id
            if key in devices:
                reasons.append("duplicate_device")
            devices.add(key)
            seal = e.rootinfo_sha256, e.topo_sha256
            if seals.setdefault(e.boot_id, seal) != seal:
                reasons.append("evidence_mismatch")
    if reasons:
        return FabricConsensus("rejected", tuple(dict.fromkeys(reasons)))
    return FabricConsensus("agreed" if len(records) > 1 else "local_only")


def _host_facts(evidence: FabricEvidence, boot_path: Path, hugepages: Path) -> FabricEvidence:
    reasons = evidence.reasons
    try:
        boot = UUID(boot_path.read_text(encoding="ascii").strip())
        if not boot.int:
            raise ValueError("nil boot_id")
        boot_id = str(boot)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        boot_id = ""
        reasons += ("boot_id_unavailable",)
    try:
        free = _number(int((hugepages / "free_hugepages").read_text(encoding="ascii")))
        reserved = _number(int((hugepages / "resv_hugepages").read_text(encoding="ascii")))
        available = max(0, free - reserved)
        if not available:
            reasons += ("no_free_1g_hugepages",)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return replace(
            evidence,
            boot_id=boot_id,
            free_hugepages_1g=None,
            reasons=(*reasons, "hugepages_unavailable"),
        )
    return replace(evidence, boot_id=boot_id, free_hugepages_1g=available, reasons=reasons)


def _port_pair(port: int) -> tuple[int, int]:
    if type(port) is not int or not 1 <= port <= 65533:
        raise ValueError("port must be between 1 and 65533 to allow port+2")
    return port, port + 2


def probe_fabric_ports(port: int) -> FabricPortProbe:
    """Check both local TCP ports on each available address family without listening."""
    pair = _port_pair(port)
    occupied: list[int] = []
    unverified: list[int] = []
    families = [socket.AF_INET]
    if socket.has_ipv6:
        families.append(socket.AF_INET6)
    for port in pair:
        for family in families:
            try:
                # Short-lived wildcard binds only. Never listen, connect or reuse a port.
                with socket.socket(family, socket.SOCK_STREAM) as sock:
                    sock.bind(("", port))
            except TimeoutError:
                raise
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    occupied.append(port)
                    break
                if family != socket.AF_INET6 or exc.errno not in (
                    errno.EAFNOSUPPORT,
                    errno.EADDRNOTAVAIL,
                ):
                    unverified.append(port)
    return FabricPortProbe(pair, tuple(occupied), tuple(dict.fromkeys(unverified)))


def preflight_fabric(
    report: FabricTopologyReport,
    *,
    peers: Sequence[FabricTopologyReport] = (),
    port: int = DEFAULT_PORT,
) -> FabricPreflightResult:
    """Combine gathered, host-enriched reports with a local port-pair check."""
    records = (report, *peers)
    consensus = validate_fabric_consensus(records)
    report = replace(report, evidence=replace(report.evidence, consensus=consensus.status))
    ports = probe_fabric_ports(port)
    failures: list[FabricReason] = []
    for record in records:
        evidence = record.evidence
        # A missing implicit default remains visible in evidence with a verified board.
        failures.extend(
            r
            for r in evidence.reasons
            if r != "default_rootinfo_absent" or record.kind == "unknown"
        )
        if evidence.free_hugepages_1g is None:
            failures.append("hugepages_unavailable")
        elif evidence.free_hugepages_1g < 1:
            failures.append("no_free_1g_hugepages")
    failures.extend(consensus.reasons)
    if ports.occupied_ports:
        failures.append("port_in_use")
    if ports.unverified_ports:
        failures.append("port_probe_failed")
    reasons = tuple(dict.fromkeys(failures))
    recommended_env: list[tuple[str, str]] = []
    advisories: list[str] = []
    for record in records:
        ev = record.evidence
        unwired_clos = tuple(
            layer for layer in ev.clos_net_layers if layer not in ev.active_net_layers
        )
        if ev.graph_kind == "mesh_clos" and 0 in ev.active_net_layers and unwired_clos:
            recommended_env.append(("HCCL_USE_NET_LAYER", "0"))
            advisories.append(
                f"Topology declares unwired CLOS net_layer(s) {list(unwired_clos)} absent from "
                f"rootinfo active net_layers {list(ev.active_net_layers)}; export "
                "HCCL_USE_NET_LAYER=0 for intra-node multi-rank collectives to avoid EI0006 stalls."
            )
            break
    return FabricPreflightResult(
        not reasons,
        report,
        ports.port_pair,
        ports.occupied_ports,
        ports.unverified_ports,
        reasons,
        recommended_env=tuple(recommended_env),
        advisories=tuple(advisories),
    )


def check_fabric(
    rootinfo: str | Path | None = None,
    *,
    port: int = DEFAULT_PORT,
    physical_device_id: int = 0,
    rank: int = 0,
    world_size: int = 1,
    peers: Sequence[FabricTopologyReport] = (),
) -> FabricPreflightResult:
    """Preflight a physical device and supplied peer records without opening a process group."""
    _port_pair(port)
    report = detect_fabric_topology(
        rootinfo, physical_device_id=physical_device_id, rank=rank, world_size=world_size
    )
    return preflight_fabric(report, peers=peers, port=port)
