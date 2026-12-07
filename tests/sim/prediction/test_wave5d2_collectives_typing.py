# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise collective planning, accounting, and launch on the shared Engine."""

from dataclasses import replace
from fractions import Fraction

import pytest
from _support.collective_cases import case, exchange, per_pair_topology, ready_events, topology
from mindie_agent.sim.ir import Slot
from mindie_agent.sim.ir.bindings import FabricPortKey
from mindie_agent.sim.ir.leaf_linkage import UrmaQueueEntry, UrmaQueueTrace
from mindie_agent.sim.ir.leaf_program import FabricPipeWork, NativePeerProtocolSpec
from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
from mindie_agent.sim.prediction.collectives.direct_peer import resolve_transport_options
from mindie_agent.sim.prediction.collectives.launch import (
    Mc2LaunchView,
    PrefixedResourceView,
    build_launch_view,
    launch_native_cohort,
)
from mindie_agent.sim.prediction.collectives.peer_program import direct_peer_collective
from mindie_agent.sim.prediction.collectives.ring_pairwise import (
    CollectivePlanOptions,
    PairwisePlan,
)
from mindie_agent.sim.prediction.collectives.topology_program import lower_topology_collective
from mindie_agent.sim.prediction.collectives.waves import (
    RECIPE,
    WavePlan,
    startup_waves_recipe,
    wave_offsets,
)
from mindie_agent.sim.prediction.communication import MessageFlow
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.operators.moe_transport import _NativePeerExecution
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.stages import KernelProgram, NativeProgram, Stage
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec

pytestmark = pytest.mark.tier0


def test_band_plan_cache_reuse_and_wire_accounting() -> None:
    raw = case(tp=2)
    band = CollectiveBandSpec(
        collective="allreduce", stack_id="default", topology_scope="any",
        group_min=2, group_max=2, expansion_mode="AIV",
        payload_min_inclusive=0, payload_max_exclusive=Slot(),
        algorithm="ring", protocol="declared", startup_scope="collective",
        startup_us=10, payload_bytes_per_frame=4, wire_bytes_per_frame=6,
        credit_bytes=0, evidence_id="test_framing",
    )
    raw["machine"]["links"][0]["protocol_bands"] = [band.to_dict()]
    fabric = topology(raw)
    op = exchange(16, family="allreduce")
    plan = fabric.band_collective_plan(op, {0: 16}, expansion_mode="AIV")
    assert isinstance(plan, BandCollectivePlan)
    assert fabric.band_collective_plan(op, {0: 16}, expansion_mode="AIV") is plan

    receipt = plan.evaluated_transport_receipt(op_id=op.op_id, source_ranks=(0,))
    account = plan.accounting(source_ranks=(0,))
    assert account.useful_by_rank == {0: 16}
    assert account.physical_wire_bytes == receipt["total_wire_bytes"] == 24
    assert plan.accounting().physical_wire_bytes == 48

    engine = Engine(fabric.resources())
    complete = plan.start_participants(engine, "band", ready_events(engine, (0, 0.01)))
    engine.advance(until=tuple(complete.values()), first=False)
    assert all(event.done for event in complete.values())
    assert engine.serviced["link:fabric"] == pytest.approx(48)


def test_launch_view_and_prefixed_submission_keep_rank_local_caps() -> None:
    declared = Mc2LaunchView(
        rank=0, peer_labels=(1, 2), peer_classes=((1, "hccs"), (2, "roce")),
        node_ranks=2, intra_latency_ms=Fraction(1, 8), inter_latency_ms=Fraction(1, 4),
        resource_names=(("copy", "die:0:copy"),),
    )
    view = build_launch_view(declared, 1, (0, 2), resource_names={"copy": "die:1:copy"})
    assert view.class_for(0, 0) == "hccs"
    assert view.class_for(1, 2) == "roce"
    assert view.latency_for("roce") == Fraction(1, 4)
    assert dict(declared.resource_names) == {"copy": "die:0:copy"}
    assert dict(view.resource_names) == {"copy": "die:1:copy"}

    engine = Engine((Resource("die:0:copy", 8), Resource("die:1:copy", 8)))
    rank_engine = PrefixedResourceView(engine, 1)
    ready = engine.submit("ready")
    program = KernelProgram((Stage("copy", work={"copy": 8}, caps={"copy": 4}),))
    done = program.start(rank_engine, "rank1", ready)
    engine.advance(until=(done,))
    assert done.time == pytest.approx(2)
    assert engine.serviced == {"die:0:copy": 0, "die:1:copy": 8}


@pytest.mark.parametrize("defer", [False, True])
def test_native_cohort_resolves_directed_queue_arrivals(defer: bool) -> None:
    engine = Engine(())
    launches = []
    for rank, release in enumerate((0.0, 1.0)):
        peer = 1 - rank
        queue = UrmaQueueTrace((UrmaQueueEntry(peer, rank, 0, 1, 1, rank, 8),))
        protocol = NativePeerProtocolSpec(
            "urma_peer", (0, 1), rank, 4, 2, queue_trace=Slot.of(queue),
            incoming_peer_ranks=(peer,),
        )
        port = FabricPortKey("nic_port", rank, "p0", "tx")
        stages = (
            Stage("prologue"), Stage("issue"), Stage("transfer", caps={"link": 8}),
            Stage("drain"), Stage("consume"),
        )
        body = _NativePeerExecution(
            protocol, stages, (), (FabricPipeWork("qdedma_send", 8, "bytes", port, 8),),
        )
        program = NativeProgram(body, ((port.engine_resource_name, Fraction(8)),))
        launches.append({
            "program": program, "name": f"rank{rank}", "rank_index": rank,
            "ready": engine.submit(f"ready{rank}", latency=release),
            "payload_packet_bytes": 4,
        })
    result = launch_native_cohort(engine, launches, defer=defer)
    engine.advance(until=(result["join"],))
    assert result["rank_indices"] == {"rank0": 0, "rank1": 1}
    assert result["unresolved_edges"] == 0
    assert result["payload_frames"] == {"rank0": {1: 2}, "rank1": {0: 2}}
    assert all(parent.time == pytest.approx(2.0) for parent in result["parents"].values())
    assert sorted(engine.serviced.values()) == pytest.approx([8, 8])


def test_direct_peer_recipe_uses_frozen_plan_options() -> None:
    op = exchange(8)
    standard = direct_peer_collective(chunk_bytes=4, max_inflight_per_rank=1)
    options: CollectivePlanOptions = standard.plan_options
    assert options["chunk_bytes"] == 4
    assert options["max_inflight_per_rank"] == 1

    unlimited = direct_peer_collective(chunk_bytes=2.5, max_physical_chunks=None)
    resolved = resolve_transport_options(unlimited, op)
    assert resolved == unlimited.resolve_transport(op)
    assert resolved.chunk_bytes.value == 2.5
    assert not resolved.max_physical_chunks.present

    fabric = per_pair_topology(2, capacity=8)
    plan = fabric.joint_plan(op, {0: 8}, algorithm="direct_peer")
    assert isinstance(plan, PairwisePlan)
    context = RecipeContext(op, {}, {}, {}, 1, native_work={"link": 8}, collective_plan=lambda: plan)
    engine = Engine(fabric.resources())
    done = direct_peer_collective().lower(context).start(engine, "peer", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time == pytest.approx(1)
    assert sum(engine.serviced.values()) == pytest.approx(16)


def test_transport_plan_freezes_flows_and_respects_receive_credits() -> None:
    fabric = per_pair_topology(2, capacity=20, framing={"transaction_bytes": 4, "protocol_overhead_bytes": 2})
    flows = (MessageFlow(0, 1, payload) for payload in (10, 2))
    plan = fabric.transport_plan(flows, chunk_bytes=4, receive_capacity_bytes={1: 4})
    assert tuple(tuple(chunk.flow.payload_bytes for chunk in path.chunks) for path in plan.flows) == (
        (4.0, 4.0, 2.0), (2.0,),
    )
    engine = Engine(plan.resources())
    run = plan.start(engine, "chunked", ready_events(engine, (0, 0.05)))
    engine.advance(until=run.completions, first=False)
    report = run.report()
    assert report["receiver_reserved_peak_bytes"] == {1: 4.0}
    assert report["receiver_resident_bytes_at_end"] == {1: 0.0}
    assert sum(engine.serviced.values()) == pytest.approx(24)


def test_topology_matches_channel_identity_to_physical_port() -> None:
    raw = case(tp=2)
    raw["machine"]["links"][0].update(
        scope="node", channel="d2d_intra_node", semantics="per_port", rail_id="rail-a",
    )
    fabric = topology(raw)
    assert fabric.route(0, 1, rail_id="rail-a") == (("fabric", 0, 1),)
    assert fabric.port_key(fabric.links["fabric"], 0, "tx").rail == "rail-a"
    assert fabric.location(1)["rank"] == 1
    assert {resource.name for resource in fabric.resources_for_ranks((0, 1))} == {
        resource.name for resource in fabric.resources()
    }
    with pytest.raises(ValueError, match="physical_route_missing"):
        fabric.route(0, 1, rail_id="rail-b")


def test_topology_program_applies_mesh_service_caps() -> None:
    raw = case(tp=2)
    raw["machine"]["links"][0].update(
        channel="d2d_intra_node", semantics="per_pair", capacity_bytes_per_ms=8, scope="node",
    )
    fabric = topology(raw)
    fabric = type(fabric)(replace(
        fabric.machine, transfer_channels=(("d2d_intra_node", (
            ("mesh_contention_factor", 0.5), ("mesh_contention_min_ranks", 2),
        )),),
    ), fabric.parallel)
    op = exchange(8, family="allreduce")
    plan = fabric.joint_plan(op, {0: 8}, algorithm="direct_mesh")
    program = lower_topology_collective(RecipeContext(op, {}, {}, {}, 1), plan)
    engine = Engine(fabric.resources())
    done = program.start(engine, "mesh", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time == pytest.approx(2)
    assert sorted(engine.serviced.values()) == pytest.approx([8, 8])


@pytest.mark.parametrize("chunk_bytes", [None, 2.0])
def test_startup_waves_conserve_rank_payloads(chunk_bytes: float | None) -> None:
    fabric = per_pair_topology(3, capacity=10)
    fabric.collective_startup_mode = "concurrent"
    op = exchange(8)
    assert startup_waves_recipe(op, None, "concurrent") is RECIPE
    assert tuple(wave_offsets(3, 1)) == ((0, 1), (0, 2))
    plan = fabric.joint_plan(op, {0: 8}, algorithm="startup_waves", chunk_bytes=chunk_bytes)
    assert isinstance(plan, WavePlan)
    assert plan.startup_rounds == 1
    engine = Engine(fabric.resources())
    done = plan.start_participants(engine, "waves", ready_events(engine, (0, 0.01, 0.02)))
    engine.advance(until=tuple(done.values()), first=False)
    assert all(event.done for event in done.values())
    assert sum(engine.serviced.values()) == pytest.approx(24)
    with pytest.raises(ModelingError, match="collective_ready_coverage_mismatch"):
        plan.start_participants(engine, "incomplete", {})
