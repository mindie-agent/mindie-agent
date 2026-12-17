# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Serving work is read from immutable logical ports at the point of consumption."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.frontend.driver import _FrontendIterationLowerer
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.ring_pairwise import _collective_declared_hbm_bytes
from mindie_agent.sim.prediction.collectives.waves import _collective_link_bytes
from mindie_agent.sim.prediction.execution.cohort_traffic import (
    _node_wire_bytes as _cohort_wire_bytes,
)
from mindie_agent.sim.prediction.execution.cohort_traffic import _rank_wire_bytes
from mindie_agent.sim.prediction.execution.context import _node_wire_bytes
from mindie_agent.sim.prediction.fusion_regions import iteration_resource_work
from mindie_agent.sim.prediction.graph_analysis import (
    ROLE_CONTROL,
    _dominant_role,
    _node_work_scalars,
)
from mindie_agent.sim.prediction.network.cost import CostModel, _op_work_vector, primitive_key
from mindie_agent.sim.prediction.physical_recipe_base import work_from_op
from mindie_agent.sim.prediction.spine import _work_items
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from tests.sim.hub._fixtures import compose_hub_case


def _node(kind: KernelFamily) -> LogicalOpNode:
    return LogicalOpNode(
        op_id="s0.l0.op", semantic_kind=kind, layer_idx=0, role="decode", stage=0,
        logical_inputs=(TensorSpec("x", (2, 3, 8), DTypeCode.BF16, 96),),
        logical_outputs=(TensorSpec("y", (2, 3, 16), DTypeCode.BF16, 192),),
        data_deps=(), control_deps=(), quant_role="none",
    )


def test_serving_iteration_prices_raw_gemm_without_annotating_the_graph() -> None:
    case = compose_hub_case("qwen3-32b", "Ascend910_9362", tp=1, layers=1, quant="bf16", runtime_stack="vllm_ascend")
    plan = IterationPlan((RequestView("request", 1, 128, True, "decode"),))
    work = _FrontendIterationLowerer().lower_iteration_logical(plan, case.model, case.runtime, case.machine)
    gate = next(n for n in work.nodes if n.op_id == "s0.l0.gate_up")
    assert not gate.execution.lowering.resource_work.present
    k, n = case.model.hidden_size, case.model.intermediate_size * 2
    expected = float(2 * k * n)
    cost = CostModel(case)
    assert cost.price(gate, work.replay_scope).work["cube"] == expected
    assert _node_work_scalars(gate)[0] == expected
    assert work_from_op(gate).matrix == {"bf16": expected}
    assert [item.amount for item in _work_items(gate) if item.resource == "cube"] == [expected]
    explicit = replace(
        gate, execution=replace(
            gate.execution, lowering=replace(gate.execution.lowering, resource_work=Slot.of(iteration_resource_work(gate))),
        ),
    )
    assert primitive_key(case, gate, work.replay_scope) == primitive_key(case, explicit, work.replay_scope)
    assert not gate.execution.lowering.resource_work.present


@pytest.mark.parametrize("kind", ["gemm", "grouped_gemm", "batched_gemm", "logits"])
def test_matrix_work_uses_all_input_rows_and_output_precision(kind: KernelFamily) -> None:
    node = _node(kind)
    assert _node_work_scalars(node) == (1536.0, 0.0, 448.0, 0.0, 256.0, 192.0, (("bf16", 1536.0),))
    assert _op_work_vector(node) == (
        {"cube": 1536.0, "hbm": 448.0, "mte2_aic": 256.0, "mte3": 192.0}, {"bf16": 1536.0},
    )
    unsupported = replace(node, logical_outputs=(TensorSpec("out", (6, 16), DTypeCode.INT32, 384),))
    with pytest.raises(ModelingError, match="unsupported_iteration_gemm_dtype"):
        iteration_resource_work(unsupported)


def test_vector_work_and_explicit_pipe_declarations_are_not_added_twice() -> None:
    node = _node("add")
    assert _node_work_scalars(node) == (0.0, 96.0, 288.0, 0.0, 96.0, 192.0, ())
    declared = ResourceWorkTerms(
        aiv_ops=17.0, aiv_ops_by_dtype=(("bf16", 17.0),), mte1_bytes=5.0, fixpipe_bytes=7.0, hbm_read_bytes=13.0,
    )
    explicit = replace(
        node, quant=OpQuantContract(fixpipe_bytes=Slot.of(7.0)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=Slot.of(declared)), memory=OpMemoryContract(mte1_bytes=Slot.of(5.0)),
        ),
    )
    assert iteration_resource_work(explicit) is declared
    expected = {"vector": 17.0, "hbm": 13.0, "mte1": 5.0, "fixpipe": 7.0}
    assert _op_work_vector(explicit) == (expected, {})
    assert work_from_op(explicit).resources == expected
    assert [item.amount for item in _work_items(explicit) if item.resource == "vector"] == [17.0]


@pytest.mark.parametrize("wire", [None, 0, 37])
def test_wire_and_local_traffic_agree_across_replay_consumers(wire: int | None) -> None:
    node = _node("allgather")
    if wire is not None:
        node = replace(node, sharding=OpShardingContract(wire_bytes=Slot.of(float(wire))))
    expected = 192.0 if wire is None else float(wire)
    assert _node_wire_bytes(node) == _collective_link_bytes(node) == _node_work_scalars(node)[3] == expected
    assert _collective_declared_hbm_bytes(node) == 288.0
    priced, _ = _op_work_vector(node)
    assert priced == ({"hbm": 288.0, "link": expected} if expected else {"hbm": 288.0})
    assert work_from_op(node).resources == priced
    assert not node.execution.lowering.resource_work.present


@pytest.mark.parametrize("kind", ["barrier", "event", "view", "tensor_view", "reshape", "transpose_view"])
def test_structural_ops_have_no_iteration_work(kind: KernelFamily) -> None:
    node = _node(kind)
    assert iteration_resource_work(node) == ResourceWorkTerms()
    assert _op_work_vector(node) == ({}, {})
    assert not _work_items(node) and not work_from_op(node).resources
    assert not node.execution.lowering.resource_work.present


def test_zero_launch_and_missing_ports_do_not_invent_work() -> None:
    source = _node("copy")
    alias = replace(source, ports=OpPortContract(alias_of=Slot.of(NodeId("source"))))
    no_launch = replace(
        source,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(launch_count=Slot.of(0)),
            memory=OpMemoryContract(
                mte1_bytes=Slot.of(5.0), api_bytes_per_rank=Slot.of(128.0), cert_hbm_bytes=Slot.of(96.0),
            ),
        ),
    )
    empty = replace(source, logical_inputs=(), logical_outputs=())
    for node in (alias, no_launch, empty):
        assert _node_work_scalars(node) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())
        assert _op_work_vector(node) == ({}, {})
        assert _dominant_role(node) == ROLE_CONTROL
        assert _rank_wire_bytes(node, 0, 2) == _cohort_wire_bytes(node) == 0.0
        assert _collective_declared_hbm_bytes(node) == 0.0
        assert not _work_items(node) and not work_from_op(node).resources
    materialized = replace(_node("tensor_view"), ports=OpPortContract(materialized=Slot.of(True)))
    assert _op_work_vector(materialized)[0]["hbm"] == 288.0


def test_explicit_zero_work_overrides_tensor_geometry() -> None:
    node = replace(
        _node("gemm"),
        execution=OpExecutionContract(lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms()))),
    )
    assert _op_work_vector(node) == ({}, {})
    assert not _work_items(node) and not work_from_op(node).matrix
