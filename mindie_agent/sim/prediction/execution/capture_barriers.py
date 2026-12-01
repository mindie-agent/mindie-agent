# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project frontend replay declarations onto the typed capture contract."""
from __future__ import annotations

from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility
from mindie_agent.sim.schema.operators import OpSpec

_MUTATING_ACTIONS = frozenset({"write", "read_write", "write_candidate", "commit", "rollback"})


def capture_eligibility(op: OpSpec, scope: str) -> CaptureEligibility:
    # OpSpec precedes physical lowering. Preserve its declared state and
    # pointer constraints when constructing the capture eligibility record.
    metadata = dict(op.metadata)
    writes_state = any(
        effect["action"] in _MUTATING_ACTIONS
        for key in ("state_effects", "gdn_state_effects")
        for effect in metadata.get(key, ())
    )
    blocker = metadata.get("capture_blocker")
    if metadata.get("capture_ineligible") or metadata.get("pointer_stable") is False:
        blocker = blocker or "capture_ineligible"
    if writes_state and scope == "piecewise":
        blocker = blocker or "state_write"
    update = bool(metadata.get("requires_mutable_task_update") or (
        op.family == "attention" and op.phase == "decode" and metadata.get("block_table")
    ))
    capturable = blocker is None
    mode = "aclgraph_full" if scope == "full" else "aclgraph_piecewise"
    return CaptureEligibility(
        graph_capturable=capturable,
        effective_capture_mode=mode if capturable else "eager",
        host_launch_boundary="aclgraph_replay" if capturable else "eager_host_dispatch",
        blocker_reason=blocker,
        requires_mutable_task_update=update and scope == "full",
    )
