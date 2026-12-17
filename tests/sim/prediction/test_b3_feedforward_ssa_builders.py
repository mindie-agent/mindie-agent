# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA tests for retained ``feedforward.py`` / ``collectives/moe_transport.py`` cores."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.prediction.collectives import moe_transport
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.runtime_policies import RuntimeShardingOverrides

pytestmark = pytest.mark.tier0


def test_feedforward_facade_reexports_moe_transport_core() -> None:
    """Keep feedforward re-export facade synchronized with collectives.moe_transport."""
    exported = vars(feedforward)
    assert "reorder_overlapped_shared_logical" not in exported
    for symbol in (
        "SourceTrafficView",
        "TokenPartitionView",
        "bind_moe_transport_logical",
        "source_issuance",
    ):
        assert symbol in exported, f"missing export: {symbol}"
        assert exported[symbol] is getattr(moe_transport, symbol)


def test_bind_moe_transport_logical_enforces_abi_quant_mode() -> None:
    """Verify bind_moe_transport_logical ABI policy checks on pure-SSA collective nodes."""
    abi = ResolvedAbiCapability(
        implementation_id="mc2_dispatch_v3",
        aclnn_symbol="aclnnMoeDistributeDispatchV3",
        abi_available=True,
        fallback_reason=EMPTY_SLOT,
        launch_path="aclnn",
        binding_origin="stack_policy",
        comm_quant_mode=Slot.of(1),
    )
    node = LogicalOpNode(
        op_id="l3.ffn.dispatch", semantic_kind="alltoall", layer_idx=3, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(),
        quant_role="collective",
        quant=OpQuantContract(comm_quant_mode=Slot.of("1")),
    )
    sw_routed = Software(sharding_overrides=RuntimeShardingOverrides(moe_dispatch_quantization="routed_expert"))
    binding = feedforward.bind_moe_transport_logical(node, sw_routed, abi)
    assert binding.comm_quant_mode == 1

    abi_mismatch = replace(abi, comm_quant_mode=Slot.of(0))
    with pytest.raises(ModelingError, match="moe_transport_quant_mode_mismatch"):
        feedforward.bind_moe_transport_logical(node, sw_routed, abi_mismatch)
