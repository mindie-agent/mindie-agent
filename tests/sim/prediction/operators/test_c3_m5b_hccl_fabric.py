# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real hardware descriptions and independently derived collective geometry."""

import os
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.custom_hardware import parse_hardware
from mindie_agent.sim.hub.evaluator import _bind_fabric
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import StageRole
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.protocol import lower_reshard_action
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import resolve_fabric_route
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from tests.profiler.live_npu_bench_support import visible_live_phy_ids

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _topology(sku: str, count: int) -> Topology:
    machine = parse_hardware({"backend": "ascend", "sku": sku, "num_devices": count,
                              "topology_preset": "a5_pod" if sku == _A5 else "a3_superpod"})
    return Topology(machine, ParallelSpec(tp=count, ep=count))


def test_collective_reuse_preserves_rendezvous_and_every_wire_constraint():
    count = 16
    topo = _topology(_A5, count)
    group = tuple(range(count))
    base = ReshardAction("alltoall", "ep", count, 8192 * count, True, "uniform", group_ranks=group)
    first, = topo.directed_obligations_for_reshard(replace(base, op_id="src"), dtype="bf16")
    repeated, = topo.directed_obligations_for_reshard(replace(base, op_id="dst"), dtype="bf16")
    assert first.phases is repeated.phases
    assert first.communicator_id == "src" and repeated.communicator_id == "dst"
    transfers = [item for phase in repeated.phases for item in phase.transfers]
    assert {(t.source, t.destination) for t in transfers} == {(s, d) for s in group for d in group if s != d}
    assert sum(t.payload_bytes for t in transfers) == repeated.total_payload_bytes
    for action in (
        replace(base, op_id="wider", directional_bytes_per_rank=base.directional_bytes_per_rank * 2),
        replace(base, op_id="reordered", group_ranks=group[::-1]),
        replace(base, op_id="uneven", partition_shards=tuple(1024 * (i + 1) for i in group)),
        replace(base, op_id="sparse", directed_peer_bytes=((0, 1, 4096), (1, 0, 8192))),
    ):
        actual, = topo.directed_obligations_for_reshard(action, dtype="bf16")
        rebuilt = lower_reshard_action(action, action.group_ranks, topo, dtype="bf16", coset_id="g0")
        assert actual == rebuilt
        assert actual.phases is not first.phases


def test_directed_receipt_round_trip_preserves_duplicate_and_filtered_service():
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan_from_reshard,
    )
    from mindie_agent.sim.prediction.collectives.protocol import publish_evaluated_transport_receipt

    count = 8
    topo = _topology(_A5, count)
    group = tuple(range(count))
    action = ReshardAction("alltoall", "ep", count, 8192 * count, True, "uniform", group_ranks=group)
    plan = build_band_collective_plan_from_reshard(topo, action, dtype="bf16")
    assert plan is not None
    obs = plan.directed_obligations()
    collected = publish_evaluated_transport_receipt(obs)
    rows = obs["source_resource_demands"]
    assert list(rows) == collected["source_resource_demands"]
    assert obs["resources"] == collected["resources"]
    assert collected["total_wire_bytes"] == plan.groups[0].lowered.total_wire_bytes
    legacy = {**obs, "source_resource_demands": [dict(reversed(tuple(row.items()))) for row in rows]}
    assert publish_evaluated_transport_receipt(legacy) == collected
    sources = (1, 3)
    filtered = publish_evaluated_transport_receipt(obs, source_ranks=sources)
    direct = publish_evaluated_transport_receipt(plan, source_ranks=sources)
    for field in ("source_resource_demands", "total_wire_bytes", "total_payload_bytes", "source_ranks"):
        assert filtered[field] == direct[field]
    duplicate = publish_evaluated_transport_receipt({**obs, "source_resource_demands": (*rows, rows[0])})
    merged = duplicate["source_resource_demands"][0]
    assert merged["wire_bytes"] == rows[0]["wire_bytes"] * 2
    assert merged["matched_service_ms"] == rows[0]["matched_service_ms"] * 2
    assert merged["capacity_bytes_per_ms"] == rows[0]["capacity_bytes_per_ms"]
    assert collected["source_resource_demands"][0] is not rows[0]


def test_duplex_port_reuse_preserves_each_rank_rail_and_service_ceiling():
    for sku in (_A3, _A5):
        topo = _topology(sku, 128)
        for src, dst in ((0, 1), (1, 0), (3, 31), (5, 127), (127, 5)):
            for name, begin, end in topo.route(src, dst):
                link = topo.links[name]
                hop = topo.lowered_hop(name, begin, end)
                assert hop.tx_port == topo.port_key(link, begin, "tx")
                assert hop.rx_port == topo.port_key(link, end, "rx")
                assert hop.pair_key == topo.pair_key(link, begin, end)
                assert hop.resources == topo.capacity_resources(link, begin, end)
                assert hop.resource_capacities == topo.hop_physical_resource_capacities(link, begin, end)
                assert hop.service_resource_capacities == topo.hop_resource_capacities(link, begin, end)
        source, dest = topo.route(0, 126)[0], topo.route(0, 127)[0]
        first = topo.lowered_hop(*source)
        second = topo.lowered_hop(*dest)
        assert first != second
        assert first.tx_port is second.tx_port
        assert first.rx_port != second.rx_port


def test_receipt_rows_are_validated_once_and_isolated_between_publications():
    from mindie_agent.sim.prediction.collectives.protocol import publish_evaluated_transport_receipt
    from mindie_agent.sim.schema.common import ModelingError

    topo = _topology(_A3, 8)
    action = ReshardAction("alltoall", "ep", 8, 8192 * 8, True, "uniform", group_ranks=tuple(range(8)))
    lowered, = topo.directed_obligations_for_reshard(action, dtype="bf16")
    obs = lowered.directed_obligations()
    original = publish_evaluated_transport_receipt(obs)
    for key in ("source_die_totals", "source_resource_demands"):
        first = obs[key][0]
        malformed = {**first, "wire_bytes": object()}
        with pytest.raises(ModelingError, match=f"collective_receipt_field_invalid:{key}"):
            publish_evaluated_transport_receipt({**obs, key: (malformed,)})
        original[key][0]["wire_bytes"] = 0
        assert first["wire_bytes"] > 0
        assert publish_evaluated_transport_receipt(obs)[key][0] == first


def _program(sku, payload, *, mode="AI_CPU", count=4, capture="eager", rank=0, chunk=0):
    spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=payload, dtype=DTypeCode.BF16, chunk_bytes=chunk)
    abi = ResolvedAbiCapability("allreduce", "HcclAllReduce", True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
                                hccl_expansion_mode=Slot.of(mode))
    group = HcclCommGroup("g", tuple(range(count)), "HCCS", fabric_tier="d2d_intra_node")
    op = PhysicalKernelOp((0, 0, rank, "ar"), ("ar",), "collectives", abi, (), (), spec, 0,
                          Slot.of(group), 0, capture, (), ())
    hw = resolve_hardware_env(sku)
    program = COLLECTIVES_DESCRIPTOR.kernel.build_program(op, hw)
    return hw, op, program


_MIB = 1024**2


def _steps(program, role):
    return tuple(s for s in program.stages if s.stage_role is role)


def test_a3_hd_and_double_ring_conserve_local_staging_and_wire_work():
    count = 8
    threshold = count * 512 * 1024
    for payload in (threshold, threshold + 2):
        outgoing = incoming = 0
        for rank in range(count):
            hw, op, p = _program(_A3, payload, count=count, rank=rank)
            wires = _steps(p, StageRole.WIRE_EXCHANGE)
            reductions = _steps(p, StageRole.WIRE_REDUCE)
            assert len(wires) == (3 if payload == threshold else 14)
            assert len(reductions) == (3 if payload == threshold else 7)
            local = [s.work for s in p.stages if s.stage_id.startswith(("hd_scratch", "double_ring_"))]
            assert sum(w.hbm_read_bytes + w.hbm_write_bytes for w in local) == (6 if payload == threshold else 4) * payload
            assert sum(v.amount for v in p.total_work.extended if v.pipe == "sdma") == sum(
                v.amount for s in p.stages for v in s.work.extended if v.pipe == "sdma"
            )
            assert not p.total_work.total_aiv_ops
            assert all(s.work.hbm_read_bytes == 0 and s.work.hbm_write_bytes > 0 for s in reductions)
            assert all(s.coupled for s in wires)
            kinds = [next(t.fabric.value.port.resource_kind for t in s.work.extended if t.fabric.present) for s in wires]
            assert kinds == (["sio_link", "hccs_port", "hccs_port"] if payload == threshold else ["hccs_port"] * 14)
            outgoing += sum(t.amount for s in wires for t in s.deliveries if t.counter_id == "hccl_tx_bytes")
            incoming += sum(t.amount for s in wires for t in s.deliveries if t.counter_id == "hccl_rx_bytes")
            resources = {}
            _, lowered = _bind_fabric(hw, op, lower_leaf_program(p, hw), resources)
            assert set(resources).issubset({key for st in lowered.program.stages for key in st.caps})
        assert outgoing == incoming == (count * 3 if payload == threshold else 2 * (count - 1)) * payload


@pytest.mark.parametrize("count,owners", [(2, 24), (4, 12), (8, 24)])
def test_a5_two_shot_write_owners_and_whole_payload_scratch(count, owners):
    hw, _, p = _program(_A5, 2 * _MIB, count=count, mode="AIV")
    wires = _steps(p, StageRole.WIRE_EXCHANGE)
    assert len(wires) == 2
    assert all(len(placement.units) == owners for s in wires for placement in s.placement)
    if count == 8:
        for mode, at, extra in (("AIV", (199 * _MIB // 5) & ~1, 48 * _MIB), ("AI_CPU", 199 * _MIB // 2, 100 * _MIB)):
            for size, steps in ((at, 2), (at + 2, 4), (extra, 4)):
                _, _, leaf = _program(_A5, size, count=count, mode=mode)
                assert len(_steps(leaf, StageRole.WIRE_EXCHANGE)) == steps
                rank_zero_shard = ((size // 2 + count - 1) // count) * 2
                assert leaf.total_work.hccl_bytes == size + (count - 2) * rank_zero_shard
        assert hw.runtime_env.value.effective_buffsize_bytes("tp") == 200 * _MIB


def test_a5_one_shot_consumer_initializes_own_slot_then_atomically_reduces_remote_slots():
    count, size = 8, 16 * 1024
    hw, _, p = _program(_A5, size, count=count, mode="AIV")
    wire, = _steps(p, StageRole.WIRE_EXCHANGE)
    reduce, = _steps(p, StageRole.WIRE_REDUCE)
    own = next(s for s in p.stages if s.stage_id.endswith(".local_copy"))
    assert wire.work.hbm_read_bytes == wire.work.hbm_write_bytes == size * count
    assert p.total_work.hbm_read_bytes == p.total_work.hbm_write_bytes == 2 * size * count
    assert own.work.hbm_read_bytes == own.work.hbm_write_bytes == size and not own.caps
    assert reduce.work.hbm_read_bytes == reduce.work.hbm_write_bytes == size * (count - 1)
    assert {pl.units for pl in own.placement} == {pl.units for pl in reduce.placement} == {(count,)}
    assert not p.total_work.total_aiv_ops
    assert reduce.caps[0].max_rate == hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value / 1000
    assert sum(t.amount for t in reduce.deliveries if t.counter_id == "hccl_reduce_elements") == size // 2 * (count - 1)


@pytest.mark.parametrize("count,size", [(4, 1024), (4, 8 * _MIB), (8, 8 * _MIB)])
def test_a5_schedule_hardware_reducer_and_physical_wire_are_distinct(count, size):
    hw, op, p = _program(_A5, size, count=count, mode="CCU_SCHED")
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=0)
    reduce, = _steps(p, StageRole.WIRE_REDUCE)
    assert reduce.latency_ms == pytest.approx(size / count / 35e6)
    pre, = _steps(p, StageRole.CCU_PRESYNC)
    post, = _steps(p, StageRole.CCU_POSTSYNC)
    # CcuTempAllReduceMeshMem2Mem1D::CalcCostCoeff includes three
    # round trips across both control and data. A fourth cannot come
    # from a separate transport/launch stage, even for tiny payloads.
    rounds = _steps(p, StageRole.WIRE_EXCHANGE)
    assert len(rounds) == 2 and all(w.coupled and w.caps for w in rounds)
    control = sum(st.latency_ms for st in p.stages if st is not reduce) * 1000
    assert control == pytest.approx(0.6 * count + max(3 * 2, 2 * route.physical_hop_us) + 2 * (count.bit_length() - 1))
    assert pre.latency_ms + post.latency_ms == pytest.approx(control / 1000)
    assert not _steps(p, StageRole.WIRE_STARTUP)
    shard = size // count
    assert reduce.work.hbm_read_bytes == size and reduce.work.hbm_write_bytes == shard
    for wire in rounds:
        assert wire.work.hbm_read_bytes == wire.work.hbm_write_bytes == size - shard
    assert p.total_work.hbm_read_bytes == 3 * size - 2 * shard
    assert p.total_work.hbm_write_bytes == 2 * size - shard
    assert all(t.pipe != "sdma" for s in p.stages for t in s.work.extended)
    assert not p.total_work.total_aiv_ops


@pytest.mark.parametrize("hop_us,propagation", [(1.0, 6.0), (2.25, 6.0), (5.0, 10.0)])
def test_a5_schedule_bounds_propagation_separately_from_the_selector_rtt(hop_us, propagation):
    hw, op, _ = _program(_A5, 4096, count=4, mode="CCU_SCHED", capture="aclgraph_full")
    fabric = hw.fabric.value
    tiers = tuple(replace(t, latency_us=hop_us) if t.tier == "d2d_intra_node" else t for t in fabric.tiers)
    variant = replace(hw, fabric=Slot.of(replace(fabric, tiers=tiers)))
    program = COLLECTIVES_DESCRIPTOR.kernel.build_program(op, variant)
    fixed = sum(s.latency_ms for s in program.stages if s.stage_role != StageRole.WIRE_REDUCE)
    assert fixed * 1000 == pytest.approx(4 * 0.6 + propagation + 2 * 2)
    assert not hw.primitive_band(
        "P18_hccl_collective_band", "npugraph_startup_ns", mode="d2d_intra_node.CCU_SCHED.4.allreduce"
    ).found


def test_a5_schedule_assigns_all_tail_elements_to_last_rank():
    # Three complete BF16 elements per shard and two tail elements.
    count, size = 4, 28
    received = []
    for rank in range(count):
        _, _, program = _program(_A5, size, count=count, rank=rank, mode="CCU_SCHED")
        reduce, = _steps(program, StageRole.WIRE_REDUCE)
        owned = reduce.work.hbm_write_bytes
        received.append(owned)
        assert reduce.work.hbm_read_bytes == count * owned
        assert reduce.latency_ms == pytest.approx(owned / 35e6)
        first, last = _steps(program, StageRole.WIRE_EXCHANGE)
        assert first.work.hbm_read_bytes == last.work.hbm_write_bytes == size - owned
        assert first.work.hbm_write_bytes == last.work.hbm_read_bytes == (count - 1) * owned
    assert received == [6, 6, 6, 10]


@pytest.mark.live_npu
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU pair")
def test_live_hccl_directions_and_element_conservation():
    visible_live_phy_ids(min_count=2)
    with TemporaryDirectory() as directory:
        result = run_owned(ProcessSpec(
            (sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
             str(Path(__file__).resolve())),
            Deadline.from_timeout(55, cleanup_grace_s=3), env_overrides=(("TMPDIR", directory),),
        ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"collective bytes and values verified") == 2


def _live_hccl_rank():
    import torch
    import torch.distributed as dist
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=20))
    try:
        for size in (4096, _MIB):
            payload = torch.full((size // 2,), rank + 1, device=f"npu:{rank}", dtype=torch.bfloat16)
            dist.all_reduce(payload)
            assert payload.numel() * payload.element_size() == size and (payload == 3).all().item()
        shard = torch.full((8, 256), rank + 1, dtype=torch.bfloat16, device=f"npu:{rank}")
        exchanged = torch.empty_like(shard)
        dist.all_to_all_single(exchanged, shard)
        assert all((part == peer + 1).all().item() for peer, part in enumerate(exchanged.chunk(2)))
        print("collective bytes and values verified", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _live_hccl_rank()
