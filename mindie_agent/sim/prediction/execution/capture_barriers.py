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

from collections.abc import Iterable
from typing import Never

from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, CaptureMode
from mindie_agent.sim.schema.operators import OpSpec

_MUTATING_ACTIONS = frozenset({"write", "read_write", "write_candidate", "commit", "rollback"})


def capture_eligibility(op: OpSpec, scope: str, *, metadata: Iterable[Never] = ()) -> CaptureEligibility:
    """Resolve admission from the capture and execution contracts."""
    # The graph caller still supplies an empty keyword during the cutover.
    del metadata
    capture = op.capture_replay
    memory = op.execution.memory
    program = op.execution.lowering.program_execution
    writes_state = program.present and any(action in _MUTATING_ACTIONS for action in program.value.state_effects)
    blocker = capture.capture_blocker.value_or("")
    if capture.capture_ineligible.value_or(False) or not memory.pointer_stable.value_or(True):
        blocker = blocker or "capture_ineligible"
    # Reading a split from the device in host control flow breaks capture.
    requires_d2h_sync = capture.requires_d2h_sync.value_or(False)
    if capture.synchronizes_host:
        blocker = blocker or "host_control_flow_sync"
    if writes_state and scope == "piecewise":
        blocker = blocker or "state_write"
    view = op.execution.attention.attention_tensor_view
    update = capture.requires_mutable_task_update.value_or(False) or (
        op.family == "attention" and op.phase == "decode"
        and view.present and view.value.block_table.present
    )
    capturable = not blocker
    mode: CaptureMode = "aclgraph_full" if scope == "full" else "aclgraph_piecewise"
    return CaptureEligibility(
        graph_capturable=capturable,
        effective_capture_mode=mode if capturable else "eager",
        host_launch_boundary="aclgraph_replay" if capturable else "eager_host_dispatch",
        requires_d2h_sync=requires_d2h_sync,
        blocker_reason=blocker,
        requires_mutable_task_update=capturable and update and scope == "full",
    )
