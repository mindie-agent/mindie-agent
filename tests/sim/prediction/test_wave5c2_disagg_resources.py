# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the physical resource and precedence invariants on the shared Engine."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import FabricPortKey
from mindie_agent.sim.ir.leaf_program import FabricPortWork, ResourceWorkTerms
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan
from mindie_agent.sim.prediction.disaggregated.serving import _handoff_memory_work
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.evaluation import context_for
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.pd_connector import (
    PDConnector,
    PDHandoff,
    PDLayerHandoff,
    PDPortWork,
    PDTransfer,
    circular_kv_transfers,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import NS_PER_MS, StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _case(*, tp: int, dp: int):
    return api.compose_case("qwen3-8b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 4, "output_tokens": 2,
        "tp": tp, "dp": dp, "num_devices": tp * dp,
    })


def _replay(case, engine: Engine, namespace: str):
    evaluation = context_for(case, None, None, None)
    return DeclaredGraphReplay(
        case, evaluation.cost, bindings=evaluation.bindings, evaluation=evaluation,
        engine=engine, namespace=namespace, include_submission=False,
    )


@pytest.fixture
def two_die_handoff():
    case = _case(tp=2, dp=1)
    dies = tuple(replace(die, rates=tuple(
        (name, 1_000.0 if name == "hbm" else rate) for name, rate in die.rates
    )) for die in case.machine.dies)
    case = replace(case, machine=replace(case.machine, dies=dies))
    engine = Engine(())
    execution = {pool: _replay(case, engine, f"{pool}:") for pool in ("prefill", "decode")}
    ranks = {
        pool: {die.rank: (0, 0, index) for index, die in enumerate(replay.stage_dies[0, 0])}
        for pool, replay in execution.items()
    }
    return engine, execution, ranks


def _handoff(request: str, *ranks: int):
    return PDHandoff.build(request, (PDTransfer(rank, rank, 100) for rank in ranks))


def test_tp2_bills_every_physical_byte(two_die_handoff):
    engine, execution, ranks = two_die_handoff
    work, totals, _ = _handoff_memory_work(_handoff("request", 0, 1), "request", execution, ranks)
    assert work == [
        {"prefill:die0:hbm": 100, "decode:die0:hbm": 100},
        {"prefill:die1:hbm": 100, "decode:die1:hbm": 100},
    ]
    assert totals == {name: 100 for name in ("prefill:die0:hbm", "prefill:die1:hbm",
                                             "decode:die0:hbm", "decode:die1:hbm")}
    for index, flow in enumerate(work):
        engine.submit(f"flow{index}", work=flow, coupled=True)
    engine.advance()
    assert engine.now == pytest.approx(100)
    assert {resource: engine.serviced[resource] for resource in totals} == totals


@pytest.mark.parametrize(("rank_pair", "semantics", "root", "rails", "span"), [
    ((0, 1), "direct", "", ("a", "a"), 100),
    ((0, 0), "direct", "", ("a", "b"), 200),
    ((0, 1), "shared", "", ("a", "a"), 200),
    ((0, 1), "shared", "", ("a", "b"), 100),
    ((0, 1), "direct", "rc0", ("a", "b"), 200),
])
def test_handoff_overlap_follows_die_rail_and_root_complex(two_die_handoff, rank_pair, semantics, root, rails, span):
    engine, execution, ranks = two_die_handoff
    connector = PDConnector({
        "link": {"capacity_bytes_per_ms": 1, "semantics": semantics, "root_complex_id": root},
    }, nodes={0: 0, 1: 0, 2: 1, 3: 1})
    completions = []
    for index, (rank, rail) in enumerate(zip(rank_pair, rails, strict=True)):
        request = f"q{index}"
        handoff = _handoff(request, rank)
        flow_work, _, _ = _handoff_memory_work(handoff, request, execution, ranks)
        physical = PDHandoff.build(request, (PDTransfer(rank, rank + 2, 100, rail_id=rail),))
        ready = engine.submit(f"{request}:ready")
        completions.append(connector.submit_handoff(
            engine, physical, source_ready_by_rank={rank: ready},
            destination_ready_by_rank={rank + 2: ready}, flow_memory_work=flow_work,
        ))

    engine.advance(until=tuple(completions), first=False)
    assert engine.now == pytest.approx(span)
    assert connector.wire_bytes == pytest.approx(200)


def test_rejects_missing_and_duplicate_port_declarations(two_die_handoff):
    _, execution, ranks = two_die_handoff
    with pytest.raises(ModelingError, match="pd_missing_physical_port"):
        _handoff_memory_work(_handoff("request", 0), "request", execution, {**ranks, "decode": {}})

    with pytest.raises(ModelingError, match="pd_duplicate_physical_port"):
        _handoff_memory_work(_handoff("request", 0), "request", {
            "prefill": execution["prefill"], "decode": execution["prefill"],
        }, ranks)

    with pytest.raises(ModelingError, match="pd_duplicate_rank_endpoint"):
        PDConnector({"bytes_per_s": 1_000}, rank_endpoints=((0, 1, "nic0"), (0, 2, "nic0")))

    with pytest.raises(ModelingError, match="pd_missing_endpoint_port"):
        PDConnector({"bytes_per_s": 1_000}, rank_endpoints=((0, 1, ""),))


def test_epd_layerwise_handoff_and_receive_precedence():
    engine = Engine((Resource("prefill:die0", 1, "ms", "fifo"),))
    connector = PDConnector({"bytes_per_s": 1_000})
    layers = []
    for index, (published, grant, rx_ready, rx_service) in enumerate(((4, 7, 5, 13), (1, 2, 3, 5), (30, 40, 65, 2))):
        handoff = PDHandoff.build(f"encoder:{index}", (PDTransfer(0, 1, 10, component="encoder"),))
        layers.append(PDLayerHandoff(
            handoff,
            engine.submit(f"encoder:{index}:publication", release=published),
            engine.submit(f"prefill:{index}:grant", release=grant),
            engine.submit(f"prefill:{index}:ready", release=rx_ready),
            (PDPortWork("prefill:die0", rx_service),),
        ))
    steps = connector.submit_layerwise(engine, "epd", layers)
    engine.advance()
    assert [(transfer.time, receive.time) for transfer, receive in steps] == [(17, 30), (27, 35), (50, 67)]
    assert connector.wire_bytes == 30


@pytest.mark.parametrize(("count", "offset", "segments"), [
    (3, 4, ((4, 7),)),
    (5, 6, ((6, 8), (0, 3))),
])
def test_circular_copy_emits_independent_key_and_value_descriptors(count, offset, segments):
    key = PDTransfer(0, 1, count, component="gqa_k", source_storage="key",
                     source_byte_range=(10, 10 + count), destination_byte_range=(20, 20 + count))
    value = PDTransfer(0, 1, count, component="gqa_v", source_storage="value",
                       source_byte_range=(30, 30 + count), destination_byte_range=(40, 40 + count))
    transfers = circular_kv_transfers(key, value, capacity=8, offset=offset)
    assert sum(item.payload_bytes for item in transfers) == 2 * count
    for component, source, destination in (("gqa_k", 10, 20), ("gqa_v", 30, 40)):
        rows = [item for item in transfers if item.component == component]
        assert [item.source_byte_range for item in rows] == [(source + lo, source + hi) for lo, hi in segments]
        assert rows[0].destination_byte_range[0] == destination
        assert rows[-1].destination_byte_range[1] == destination + count
        assert all(left.destination_byte_range[1] == right.destination_byte_range[0]
                   for left, right in zip(rows, rows[1:], strict=False))


@pytest.fixture(scope="module")
def priced_step():
    case = _case(tp=1, dp=2)
    view = RequestView("request", 4, 0, True, "prefill")
    priced = CanonicalOriginSpine._evaluate_sla_step(
        case, StepRequest("prefill", 4, 0, admission_mode=_PROBE, scope="model", requests=(view,)),
    )
    span_ns = 100 * NS_PER_MS
    extra_wait_ns = span_ns - priced.summary.step_span_ns
    origin = replace(priced, summary=replace(
        priced.summary, step_span_ns=span_ns, step_span_us=100_000.0,
        idle_or_wait_ns=priced.summary.idle_or_wait_ns + extra_wait_ns,
    ))
    return case, view, origin


@pytest.mark.parametrize(("second_replica", "dependent", "end"), [(0, False, 200), (1, False, 100), (1, True, 200)])
def test_isolated_device_commits_consume_shared_physical_work(priced_step, second_replica, dependent, end):
    case, view, origin = priced_step
    engine = Engine(())
    replay = _replay(case, engine, "prefill:")
    first = replay.submit_isolated_step(IterationPlan((view,), iteration=0), view, origin)
    second = replay.submit_isolated_step(
        IterationPlan((view,), iteration=1), view, origin, replica=second_replica,
        after=(first.device_complete,) if dependent else (),
    )
    engine.advance()
    assert first.device_complete.time == pytest.approx(100)
    assert second.device_complete.time == pytest.approx(end)
    assert sum(engine.serviced.values()) == pytest.approx(200)


def test_isolated_steps_on_different_dies_share_declared_root_complex(priced_step):
    case, view, origin = priced_step
    engine = Engine(())
    replay = _replay(case, engine, "prefill:")
    port = FabricPortKey("pcie_rc", 0, "rc0", "d2h")
    term = FabricPortWork(port, "hccl_tx", 100, explicit_bytes_per_ms=(1.0,))
    kernel = replace(origin.kernels[0], issued_work=Slot.of(ResourceWorkTerms(fabric_work=(term,))))
    origin = replace(origin, kernels=(kernel,))
    for replica in (0, 1):
        replay.submit_isolated_step(IterationPlan((view,)), view, origin, replica=replica)
    engine.advance()
    assert engine.now == pytest.approx(200)
    assert engine.serviced[port.engine_resource_name] == 200


def test_connector_plan_exports_the_physical_transfer_records():
    case = _case(tp=1, dp=1)
    typed = compute_pd_handoff_plan(case, case, tokens=4)
    exported = compute_pd_handoff_plan(case, case, tokens=4, strict_connector=True)
    assert exported["total_transfer_bytes"] == typed["total_transfer_bytes"]
    assert exported["transfers"][0]["source_rank"] == typed["transfers"][0].source_rank
