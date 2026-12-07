# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the Wave 5D2 communication base through its physical entry points."""

import json
import struct
from dataclasses import fields, replace

import pytest
from mindie_agent.sim.custom_hardware import parse_hardware
from mindie_agent.sim.hub.hardware_env import _ascend_hardware
from mindie_agent.sim.ir import CANONICAL_WIRE_VERSION, Slot, canonical_json_value, canonical_sha256
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.linear_sharding import ReshardAction
from mindie_agent.sim.prediction.collectives.direct_peer import (
    DirectMeshGroup,
    DirectMeshPhase,
    DirectMeshPlan,
    DirectPeerGroup,
)
from mindie_agent.sim.prediction.collectives.peer_traffic import PeerTraffic
from mindie_agent.sim.prediction.collectives.ports import find_shared_port_keys, link_pair_key
from mindie_agent.sim.prediction.collectives.protocol import (
    lower_collective,
    lower_reshard_action,
    publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.ring_pairwise import PairwiseGroup, RingGroup
from mindie_agent.sim.prediction.collectives.startup import resolve_collective_startup
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.collectives.transport import chunk_sizes
from mindie_agent.sim.prediction.communication import MessageFlow
from mindie_agent.sim.prediction.engine import Engine
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import Link
from mindie_agent.sim.schema.parallel import ParallelSpec

pytestmark = pytest.mark.tier0


@pytest.fixture
def tp4():
    return Topology(_ascend_hardware("Ascend950DT_9582", ""), ParallelSpec(tp=4))


def test_collective_fields_survive_canonical_wire_v2():
    default = CollectiveKernelSpec()
    assert (default.in_place_alias_witness, default.reduction_op_kind, default.ready_time_skew_ns) == (
        False, "auto", 0.0,
    )
    spec = replace(default, in_place_alias_witness=True, reduction_op_kind="prod", ready_time_skew_ns=12.5)
    expected_keys = sorted(field.name for field in fields(CollectiveKernelSpec))
    assert all(field.compare for field in fields(spec))
    assert list(spec.canonical_fields(canonical_json_value)) == expected_keys

    assert CANONICAL_WIRE_VERSION == "sim.canonical_wire/2"
    wire = canonical_json_value(spec)
    loaded = json.loads(json.dumps(wire))
    assert loaded["$type"] == "mindie_agent.sim.ir.leaf_specs.CollectiveKernelSpec"
    assert [key for key, _ in loaded["fields"]] == [field.name for field in fields(spec)]
    encoded_fields = dict(loaded["fields"])
    recovered = replace(
        default,
        in_place_alias_witness=encoded_fields["in_place_alias_witness"],
        reduction_op_kind=encoded_fields["reduction_op_kind"],
        ready_time_skew_ns=struct.unpack(">d", bytes.fromhex(encoded_fields["ready_time_skew_ns"]["$f64"][2:]))[0],
    )
    assert recovered == spec
    assert canonical_json_value(recovered) == loaded
    for field in ("in_place_alias_witness", "reduction_op_kind", "ready_time_skew_ns"):
        variant = replace(spec, **{field: getattr(default, field)})
        assert variant != spec
        assert canonical_sha256(variant) != canonical_sha256(spec)


@pytest.mark.parametrize("has_element_count", [False, True])
def test_uneven_tp4_reshard_conserves_bf16_storage_blocks(tp4, has_element_count):
    tokens = 14
    group = (0, 1, 2, 3)
    assert tokens % len(group) == 2
    # The directional-byte-only action is the form emitted by the MC2
    # dispatch/combine path. Reversing its traffic ratio yields fractional bytes.
    action = ReshardAction("alltoall", "tp", len(group), 53_803, True, "mc2_dispatch")
    if has_element_count:
        action = replace(action, payload_elements=Slot.of(tokens), element_bits=Slot.of(16))

    lowered = lower_reshard_action(action, group, tp4, dtype="bf16")
    payload = 28 if has_element_count else 71_738
    assert lowered.api_bytes_per_rank == payload
    assert len(lowered.self_copy_bytes_by_rank) == len(group)
    assert max(amount for _, amount in lowered.self_copy_bytes_by_rank) - min(
        amount for _, amount in lowered.self_copy_bytes_by_rank
    ) == 2
    transfers = [transfer for phase in lowered.phases for transfer in phase.transfers]
    assert transfers
    assert all(transfer.payload_bytes % 2 == 0 for transfer in transfers)
    assert dict(lowered.self_copy_bytes_by_rank).keys() == set(group)
    for (_, local), (_, sent) in zip(lowered.self_copy_bytes_by_rank, lowered.per_rank_payload_bytes, strict=True):
        assert local % 2 == 0
        assert local + sent == payload
    assert sum(transfer.payload_bytes for transfer in transfers) == (len(group) - 1) * payload
    assert publish_evaluated_transport_receipt(lowered)["total_payload_bytes"] == lowered.total_payload_bytes

    with pytest.raises(ModelingError, match="collective_payload_requires_whole_storage_blocks:3.0:2"):
        lower_collective("alltoall", group, tp4, 3, dtype="bf16")


def test_mc2_ep16_directional_estimate_projects_to_complete_storage_blocks():
    machine = parse_hardware({"backend": "ascend", "sku": "Ascend950DT_9582", "num_devices": 16})
    topology = Topology(machine, ParallelSpec(dp=16, ep=16))
    group = tuple(range(16))
    # The previous inverse ratio yielded 71736.53333333334 bytes per rank.
    action = ReshardAction("alltoall", "ep", len(group), 67_253, True, "mc2_dispatch")
    lowered = lower_reshard_action(action, group, topology, dtype="bf16")
    assert lowered.api_bytes_per_rank == 71_738
    assert lowered.total_payload_bytes == (len(group) - 1) * lowered.api_bytes_per_rank
    assert all(transfer.payload_bytes % 2 == 0 for phase in lowered.phases for transfer in phase.transfers)


def test_reshard_element_count_preserves_packed_block_overhead(tp4):
    group = (0, 1, 2, 3)
    action = ReshardAction(
        "alltoall", "tp", len(group), 13, True, "packed_reshard",
        payload_elements=Slot.of(33), element_bits=Slot.of(4),
    )
    lowered = lower_reshard_action(action, group, tp4, dtype="mxfp4")
    assert lowered.api_bytes_per_rank == 68
    assert lowered.total_payload_bytes == 204
    assert {transfer.payload_bytes for phase in lowered.phases for transfer in phase.transfers} == {17}


def test_int4_allgather_packs_each_logical_shard_independently(tp4):
    group = (0, 1)
    action = ReshardAction(
        "allgather", "tp", len(group), 3, True, "packed_reshard",
        payload_elements=Slot.of(10), element_bits=Slot.of(4),
    )
    lowered = lower_reshard_action(action, group, tp4, dtype="int4")
    explicit = lower_reshard_action(replace(action, partition_shards=(3, 3)), group, tp4, dtype="int4")
    assert lowered.per_rank_payload_bytes == explicit.per_rank_payload_bytes == ((0, 3.0), (1, 3.0))
    assert lowered.total_payload_bytes == explicit.total_payload_bytes == 6


def test_single_rank_alltoall_retains_the_local_copy(tp4):
    lowered = lower_collective("alltoall", (0,), tp4, 64, dtype="bf16")
    assert lowered.self_copy_bytes_by_rank == ((0, 64.0),)
    assert lowered.total_wire_bytes == 0
    assert lowered.phases == ()


def test_ring_pairwise_and_direct_peer_complete_rank_obligations(tp4):
    ranks = (0, 1)
    peer = PeerTraffic.from_mapping({"kind": "matrix", "payload_bytes": [[0, 6], [10, 0]]}, 2)
    assert peer.transposed().row_total(0) == 10
    assert peer.row_total(0) == 6
    volumes = ((0, 6.0), (1, 10.0))
    messages = tuple(tp4.route_message(MessageFlow(source, 1 - source, volume)) for source, volume in volumes)
    plans = (
        RingGroup(ranks, 1, messages),
        PairwiseGroup(ranks, volumes, 1, tp4, peer),
        DirectPeerGroup(ranks, volumes, 1, tp4, chunk_bytes=4, peer_traffic=peer),
    )
    for plan in plans:
        engine = Engine(tp4.resources())
        initial = {rank: engine.submit(f"ready:{rank}", latency=rank / 100) for rank in ranks}
        done = plan.start_participants(engine, "collective", initial)
        engine.advance(until=tuple(done.values()), first=False)
        assert set(done) == set(ranks)
        assert all(event.time is not None and event.time > 0.01 for event in done.values())


def test_transport_chunking_and_mesh_accounting(tp4):
    assert chunk_sizes(10, 4) == (4.0, 4.0, 2.0)
    plan = tp4.transport_plan((MessageFlow(0, 1, 10),), chunk_bytes=4, receive_capacity_bytes={1: 4})
    chunks = plan.flows[0].chunks
    assert [chunk.flow.payload_bytes for chunk in chunks] == [4.0, 4.0, 2.0]
    assert chunks[-1].flow.payload_bytes == 2.0
    engine = Engine(plan.resources())
    ready = {rank: engine.submit(f"ready:{rank}") for rank in plan.ranks}
    run = plan.start(engine, "transport", ready)
    engine.advance()
    report = run.report()
    assert report["chunks"] == 3
    assert report["receiver_reserved_peak_bytes"] == {1: 4.0}
    assert report["receiver_resident_bytes_at_end"] == {1: 0.0}
    assert report["service_lower_bound_ms"] > 0.0

    ranks = (0, 1)
    phase = DirectMeshPhase(ranks, 10, tp4)
    mesh = DirectMeshPlan("alltoall", (DirectMeshGroup(ranks, ((0, 10.0), (1, 10.0)), (phase,), tp4),))
    work = mesh.accounting().to_dict()
    assert work["messages"] == 2
    assert work["useful_bytes_by_rank"] == {"0": 10.0, "1": 10.0}
    assert work["wire_bytes"] >= 20.0


def test_shared_ports_use_declared_rail_and_tightest_capacity():
    links = (
        Link("first", 30, (0, 1), channel="test", rail_id="rail1", endpoint_ids=((0, "p0"),)),
        Link("second", 20, (0, 2), channel="test", rail_id="rail1", endpoint_ids=((0, "p0"),)),
    )
    rates, by_link = find_shared_port_keys(links, lambda _: 0, port_semantics=frozenset())
    tx = by_link[("first", 0, "tx")]
    assert tx == by_link[("second", 0, "tx")]
    assert tx.rail == link_pair_key(links[0], 0, 1).rail == "rail1"
    assert rates[tx] == 20


def test_collective_startup_precedence_keeps_peer_count():
    arguments = {
        "family": "alltoallv", "group_size": 4, "runtime_mode": "topology",
        "topology_protocols": {"alltoallv": "direct"},
    }
    explicit = resolve_collective_startup(
        metadata={"steps": 2, "collective_startup_mode": "ring"}, **arguments,
    )
    assert (explicit.peer_phases, explicit.startup_rounds, explicit.origin) == (3, 2, "explicit_steps")
    topology = resolve_collective_startup(metadata={}, **arguments)
    assert (topology.peer_phases, topology.startup_rounds, topology.mode) == (3, 1, "concurrent")
    with pytest.raises(ModelingError, match="communication_round_count_invalid:True"):
        resolve_collective_startup(metadata={"steps": True}, **arguments)
