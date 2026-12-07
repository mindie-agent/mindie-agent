# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical connector service for a complete P/D cache handoff.

[Role] Bind declared connector framing, propagation and capacity to topology.
[Invariants] Endpoints 0/1 denote prefill/decode pools, not inferred model ranks.
  One handoff is one logical message; wire bytes exclude duplicated capacity
  demands. HBM work follows each transfer's physical source and destination dies.
  Optional chunk/credit/startup fields are explicit already-normalized T06
  services; absent fields keep the legacy whole-message path. A finite receiver
  credit is an Engine transport pool shared by plans on the same Engine, never
  extra wire work. Source readiness, destination grant and consumer release are
  distinct events; both transport branches consume the same common readiness
  boundary and neither branch drops a caller-provided event.
[Timeouts & Locks] Constant-sized connector graph and aggregate counters only.
[Side-Effect Policy] Submits tasks only to the caller's in-memory engine.
"""
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware, Link
from mindie_agent.sim.schema.hardware_links import MessageFlow

from ..topology import Topology, TransportOptions
from .connector import PDConnector
from .handoff import PDHandoff, PDLayerHandoff, PDPortWork, PDTransfer, circular_kv_transfers
from .handoff import _non_negative_number as _non_negative_number
from .handoff import _normalize_releases as _normalize_releases

__all__ = [
    "Hardware",
    "Link",
    "Mapping",
    "MessageFlow",
    "ModelingError",
    "PDConnector",
    "PDHandoff",
    "PDLayerHandoff",
    "PDPortWork",
    "PDTransfer",
    "Topology",
    "TransportOptions",
    "circular_kv_transfers",
    "dataclass",
    "defaultdict",
    "math",
    "replace",
]
