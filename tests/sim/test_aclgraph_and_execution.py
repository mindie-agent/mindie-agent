# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ACLGraph selection, primitive custody and submitted execution regressions."""
from dataclasses import replace

import pytest
from mindie_agent.sim import compose_case
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.graph_analysis import graph_costs
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView


def _view(name, width, phase="decode"):
    return RequestView(name, width, 128, True, phase)


def _vector(name, *, deps=(), metadata=()):
    shape = (128,)
    return OpSpec(name, "elementwise", "decode", 0, 0, (), shape, shape, shape, shape,
                  vector_ops=128, deps=deps, dtype="bf16", metadata=metadata)


def _case(sku):
    return parse_case(compose_case("qwen3-32b", hardware=sku, layers=1, tp=1))


def test_capture_modes_and_request_buckets():
    graph = GraphPolicy()
    verify = (_view("a", 3), _view("b", 3), _view("c", 3))
    draft = (_view("a", 1), _view("b", 1), _view("c", 1))
    prefill = (_view("a", 7, "prefill"),)
    mixed = (*prefill, _view("b", 1))
    config = dict(graph_capture_keys=(8, 16), piecewise_capture_keys=(8, 16),
                  decode_cudagraph_capture_request_sizes=(2, 4))
    full = Software(**config, metadata=(("captured_execution_mode", "FULL"),))
    decode = replace(full, metadata=(("captured_execution_mode", "FULL_DECODE_ONLY"),))
    hybrid = replace(full, metadata=(("captured_execution_mode", "FULL_AND_PIECEWISE"),))
    assert graph.select(verify, full) == (12, "full")
    assert graph.select(draft, decode) == (4, "full")
    assert graph.select(prefill, full) == (8, "full")
    assert graph.select(mixed, full) == (8, "full")
    assert graph.select(prefill, decode) == (None, "none")
    assert graph.select(mixed, hybrid) == (8, "piecewise")
    assert graph.select((_view("a", 2), _view("b", 1)), hybrid) == (8, "piecewise")
    assert graph.select(tuple(_view(str(i), 1) for i in range(5)), decode) == (None, "none")


def test_piecewise_splits_at_ineligible_operator():
    graph = GraphPolicy()
    ops = (_vector("a"), _vector("b", metadata=(("capture_ineligible", True),)), _vector("c"))
    annotations = [dict(op.metadata) for op in graph.apply(ops, "piecewise", Software())]
    assert [meta["graph_captured"] for meta in annotations] == [True, False, True]
    assert [meta["graph_segment"] for meta in annotations] == [1, 2, 3]
    assert all(not dict(op.metadata)["graph_captured"] for op in graph.apply(ops, "full", Software()))


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9362", "Ascend910_9382", "Ascend950DT_9582"])
def test_graph_p15_host_enqueue_and_stars(sku):
    case = _case(sku)
    context = EvaluationContext.create(case)
    profile = context.bindings.stage_profiles[0]
    envelope = profile.dispatch_envelope
    ops = tuple(_vector(str(i), deps=(str(i - 1),) if i else ()) for i in range(8))
    eager = graph_costs(case, ops, include_submission=True, isolated=False, evaluation=context)
    update_ops = (replace(ops[0], metadata=(("requires_mutable_task_update", True),)), *ops[1:])
    full = graph_costs(case, GraphPolicy().apply(update_ops, "full", case.runtime), replay_scope="full",
                       include_submission=True, isolated=False, evaluation=context)
    eager_dispatch = eager["execution"]["submission"]
    full_dispatch = full["execution"]["submission"]
    burst = envelope.host_submit_burst_ms or envelope.host_submit_ms
    assert eager_dispatch["host_service_ms"] == pytest.approx(envelope.host_submit_ms + 7 * burst)
    update_ms = envelope.graph_task_update_ms or envelope.host_submit_ms / 4
    replay_ms = envelope.npugraph_issue_ms or envelope.host_submit_ms
    assert full_dispatch["host_service_ms"] == pytest.approx(replay_ms + update_ms)
    assert full_dispatch["graph_replays"] == 1
    assert full["duration_ms"] < eager["duration_ms"]
    assert eager["execution"]["stars"]
    assert full["execution"]["stars"]


@pytest.mark.parametrize("sku, primitive_table", [("Ascend950DT_9582", False), ("Ascend950PR_958b", None)])
def test_disabled_and_uncalibrated_primitives_leave_no_dispatch_envelope(sku, primitive_table):
    context = EvaluationContext.create(_case(sku), primitive_table=primitive_table)
    assert context.bindings.primitive_table is None
    assert all(p.primitive_table is None and p.dispatch_envelope is None
               for p in context.bindings.stage_profiles)
