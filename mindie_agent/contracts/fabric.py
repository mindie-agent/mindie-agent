# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable physical fabric facts. A local preflight cannot certify a distributed job."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

MAX_FABRIC_PATH_BYTES = 4096
FabricTopologyKind = Literal["mesh_clos", "global_clos", "mesh_pcie", "unknown"]
ConsensusStatus = Literal["not_checked", "local_only", "agreed", "rejected"]
DcmiStage = Literal["not_run", "init", "mapping", "board"]
FabricReason = Literal[
    "default_rootinfo_absent",
    "rootinfo_missing",
    "rootinfo_unreadable",
    "rootinfo_too_large",
    "rootinfo_invalid",
    "topology_unreadable",
    "topology_too_large",
    "topology_invalid",
    "device_not_in_rootinfo",
    "invalid_eid",
    "port_mismatch",
    "incomplete_mesh",
    "unsupported_graph",
    "dcmi_unavailable",
    "dcmi_timeout",
    "dcmi_invalid",
    "unknown_board_id",
    "board_graph_mismatch",
    "incomplete_ranks",
    "unclassified_rank",
    "topology_mismatch",
    "evidence_mismatch",
    "duplicate_device",
    "boot_id_unavailable",
    "boot_id_mismatch",
    "hugepages_unavailable",
    "no_free_1g_hugepages",
    "port_in_use",
    "port_probe_failed",
]


@dataclass(frozen=True, slots=True)
class FabricEvidence:
    """Sealed inputs and scalar measurements only. No raw EIDs or driver output."""

    physical_device_id: int
    rootinfo_path: str = ""
    rootinfo_sha256: str = ""
    topo_file_path: str = ""
    topo_sha256: str = ""
    rank_count: int = 0
    filtered_d2h_ports: int = 0
    filtered_pcie_edges: int = 0
    mesh_edges: int = 0
    clos_edges: int = 0
    graph_kind: FabricTopologyKind = "unknown"
    dcmi_board_id: str = ""
    dcmi_stage: DcmiStage = "not_run"
    dcmi_return_code: int | None = None
    boot_id: str = ""
    free_hugepages_1g: int | None = None
    consensus: ConsensusStatus = "not_checked"
    reasons: tuple[FabricReason, ...] = ()
    active_net_layers: tuple[int, ...] = ()
    clos_net_layers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for path in (self.rootinfo_path, self.topo_file_path):
            if "\x00" in path or len(path.encode("utf-8")) > MAX_FABRIC_PATH_BYTES:
                raise ValueError("invalid fabric descriptor path")
        for digest in (self.rootinfo_sha256, self.topo_sha256):
            if digest and not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid fabric SHA-256")
        if self.dcmi_board_id and not re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", self.dcmi_board_id):
            raise ValueError("invalid DCMI board ID")
        if self.dcmi_return_code is not None and (
            type(self.dcmi_return_code) is not int
            or bool(self.dcmi_board_id)
            != (self.dcmi_stage == "board" and self.dcmi_return_code == 0)
        ):
            raise ValueError("contradictory DCMI result")
        for count in (
            self.physical_device_id,
            self.rank_count,
            self.filtered_d2h_ports,
            self.filtered_pcie_edges,
            self.mesh_edges,
            self.clos_edges,
        ):
            if type(count) is not int or count < 0:
                raise ValueError("invalid fabric identity or count")
        if self.free_hugepages_1g is not None and (
            type(self.free_hugepages_1g) is not int or self.free_hugepages_1g < 0
        ):
            raise ValueError("invalid hugepage count")
        if self.boot_id:
            boot = UUID(self.boot_id)
            if not boot.int or str(boot) != self.boot_id:
                raise ValueError("invalid boot_id")
        for layer_group in (self.active_net_layers, self.clos_net_layers):
            if any(type(layer) is not int or layer < 0 for layer in layer_group):
                raise ValueError("invalid fabric net_layer")


@dataclass(frozen=True, slots=True)
class FabricTopologyReport:
    """One physical device per rank. The job world size is independent of rootinfo rank_count."""

    kind: FabricTopologyKind
    evidence: FabricEvidence
    rank: int = 0
    world_size: int = 1


@dataclass(frozen=True, slots=True)
class FabricConsensus:
    status: ConsensusStatus
    reasons: tuple[FabricReason, ...] = ()


@dataclass(frozen=True, slots=True)
class FabricPreflightResult:
    valid: bool
    topology: FabricTopologyReport
    port_pair: tuple[int, int]
    occupied_ports: tuple[int, ...]
    unverified_ports: tuple[int, ...]
    reasons: tuple[FabricReason, ...]
    schema: Literal["mindie-fabric-preflight/1"] = "mindie-fabric-preflight/1"
    recommended_env: tuple[tuple[str, str], ...] = ()
    advisories: tuple[str, ...] = ()
