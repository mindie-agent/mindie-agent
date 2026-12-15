# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sharding-layer facade re-exporting L2 SSA collective reshard projection.

[Role] Expose rank reshard action projection from pure SSA ``LogicalOpNode``
  streams to L3 sharding/execution and L4 spine consumers via strictly downward
  L3->L2 delegation.
[Invariants] Strictly downward imports from ``prediction.collectives.reshard_projection``.
[Timeouts & Locks] Pure module re-exports; no locks or I/O.
[Side-Effect Policy] Read-only symbol exports.
"""
from __future__ import annotations

from mindie_agent.sim.prediction.collectives.reshard_projection import (
    COLLECTIVE_FAMILIES,
    extract_directed_peer_edges,
    is_mesh_axis_name,
    project_ep_exchange_action_logical,
    project_rank_reshard_actions_logical,
    reshard_for_collective_node_logical,
    resolve_ep_payload_spec_logical,
    resolve_op_comm_group_spec_logical,
    resolve_transport_rank_groups_logical,
)

_COLLECTIVE_FAMILIES = COLLECTIVE_FAMILIES
_is_mesh_axis_name = is_mesh_axis_name
_reshard_for_collective_node_logical = reshard_for_collective_node_logical
_extract_directed_peer_edges = extract_directed_peer_edges
_resolve_ep_payload_spec_logical = resolve_ep_payload_spec_logical

__all__ = [
    "COLLECTIVE_FAMILIES",
    "extract_directed_peer_edges",
    "is_mesh_axis_name",
    "project_ep_exchange_action_logical",
    "project_rank_reshard_actions_logical",
    "reshard_for_collective_node_logical",
    "resolve_ep_payload_spec_logical",
    "resolve_op_comm_group_spec_logical",
    "resolve_transport_rank_groups_logical",
]
