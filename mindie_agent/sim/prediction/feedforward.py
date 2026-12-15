# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Minimal backend re-export facade for MoE transport ABI, issuance, and overlap ordering.

[Role] Re-export the retained backend core from
  ``mindie_agent.sim.prediction.collectives.moe_transport`` after deleting
  legacy Dense/AllToAll/MoE frontend assembly.
[Invariants] Zero frontend graph assembly imports or routines.
[Timeouts & Locks] Pure re-exports; no locks or I/O.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from mindie_agent.sim.prediction.collectives.moe_transport import (
    SourceTrafficView as SourceTrafficView,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    TokenPartitionView as TokenPartitionView,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    bind_moe_transport_logical as bind_moe_transport_logical,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    reorder_overlapped_shared_logical as reorder_overlapped_shared_logical,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    source_issuance as source_issuance,
)

__all__ = (
    "SourceTrafficView",
    "TokenPartitionView",
    "bind_moe_transport_logical",
    "reorder_overlapped_shared_logical",
    "source_issuance",
)
