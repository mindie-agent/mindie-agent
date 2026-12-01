# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 unit locks for directed pair, port, die, rail, and switch transport obligations."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim import api
from mindie_agent.sim.catalog.ops import comm_op
from mindie_agent.sim.ir import RuntimeEnvSemantics
from mindie_agent.sim.prediction.collectives.band_plan import (
    build_band_collective_plan,
    build_band_collective_plan_from_reshard,
    publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.peer_traffic import PeerTraffic
from mindie_agent.sim.prediction.collectives.protocol import (
    EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
    lower_collective,
    lower_directed_transfers,
    lower_reshard_action,
    select_band,
    submit_lowered_collective,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.engine import Engine
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.prediction.frontend.ports import (
    project_directed_transport_obligations,
    project_rank_reshard_actions,
    resolve_op_comm_group_spec,
)
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.network.peaks import (
    _transport_invocation_key,
    occurrence_transport_bound_ms,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.operators.moe_transport.moe_transport_exchange import (
    project_ep_exchange_action,
)
from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, Hardware, Link
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec
from mindie_agent.sim.schema.operators import IterationWork, OpSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.workload import IterationPlan

pytestmark = pytest.mark.tier0


def _synthetic_die(rank: int, *, node: int, package: int) -> Device:
    return Device(
        rank=rank,
        memory_bytes=64 * 1024**3,
        node=node,
        package=package,
        compute_units=8,
        compute_peaks=(("bf16", 1e14),),
        rates=(("hbm", 1e12), ("vector", 1e12), ("cube", 1e14)),
        buffers=(("hbm", 64 * 1024**3), ("l2", 32 * 1024**2)),
    )


def _dual_rail_switch_topology() -> Topology:
    """Two-node, 8-die topology with intra-node UB rail + inter-node switch rail."""
    dies = tuple(_synthetic_die(r, node=r // 4, package=r // 4) for r in range(8))
    links = (
        Link(
            name="intra_n0",
            members=(0, 1, 2, 3),
            capacity_bytes_per_ms=142_500_000.0,
            latency_us=1.0,
            channel="d2d_intra_node",
            semantics="per_port",
            scope="node",
            rail_id="ub",
            switch_capacity_bytes_per_ms=400_000_000.0,
            switch_id="ub_sw0",
        ),
        Link(
            name="intra_n1",
            members=(4, 5, 6, 7),
            capacity_bytes_per_ms=142_500_000.0,
            latency_us=1.0,
            channel="d2d_intra_node",
            semantics="per_port",
            scope="node",
            rail_id="ub",
            switch_capacity_bytes_per_ms=400_000_000.0,
            switch_id="ub_sw1",
        ),
        Link(
            name="inter_r0",
            members=(0, 1, 2, 3, 4, 5, 6, 7),
            capacity_bytes_per_ms=50_000_000.0,
            latency_us=5.0,
            channel="d2d_inter_node",
            semantics="per_port",
            scope="cross_node",
            rail_id="roce0",
            switch_capacity_bytes_per_ms=200_000_000.0,
            switch_id="tor_sw0",
        ),
        Link(
            name="inter_r1",
            members=(0, 1, 2, 3, 4, 5, 6, 7),
            capacity_bytes_per_ms=50_000_000.0,
            latency_us=5.0,
            channel="d2d_inter_node",
            semantics="per_port",
            scope="cross_node",
            rail_id="roce1",
            switch_capacity_bytes_per_ms=200_000_000.0,
            switch_id="tor_sw1",
        ),
    )
    machine = Hardware(name="dual_rail_8d", dies=dies, links=links, ranks_per_node=4, dies_per_package=1)
    parallel = ParallelSpec(dp=2, tp=4, ep=8, pp=1)
    return Topology(machine, parallel)


def test_reshard_action_rejects_self_send_and_preserves_axis_and_stage_metadata() -> None:
    with pytest.raises(ModelingError, match="reshard_directed_peer_self_send"):
        ReshardAction(
            "alltoallv", "ep", 4, 1024, True, "bad_self",
            op_id="l0.bad", directed_peer_bytes=((1, 1, 512),),
        )
    spec = TensorShardingSpec("pp_p2p", (16, 64), (AxisPartition("stage", "pp", 1),), group_ranks=(0, 2))
    pp_act = derive_reshard(
        spec, spec, elem_bytes=2, pp_stage_delta=1, op_id="l0.pp",
        source_stage=0, transport_rail_id="roce0",
    )
    assert pp_act.kind == "p2p"
    assert pp_act.group_axis == "pp"
    assert pp_act.group_size == 2
    assert pp_act.group_ranks == (0, 2)
    assert pp_act.source_stage == 0
    assert pp_act.destination_stage == 1
    assert pp_act.transport_rail_id == "roce0"
    assert pp_act.directed_bytes_from(0) == 2048
    assert pp_act.directed_bytes_from(3) == 0


def test_allreduce_rs_ag_alltoall_obligations_conservation_and_port_symmetry() -> None:
    topo = _dual_rail_switch_topology()
    group = (0, 1, 2, 3)
    cases = (
        ("allreduce", "tp", 65_536, 4 * 65_536),
        ("reduce_scatter", "tp", 65_536, 4 * 65_536),
        ("allgather", "tp", 65_536, 4 * 65_536),
        ("alltoall", "tp", 65_536, 4 * 65_536),
    )
    for kind, axis, dir_b, expected_total in cases:
        action = ReshardAction(kind, axis, 4, dir_b, True, f"test_{kind}", op_id=f"l0.{kind}", group_ranks=group)
        lowered = lower_reshard_action(action, group, topo)
        obs = lowered.directed_obligations()
        assert obs["group_axis"] == axis
        assert obs["group_size"] == 4
        assert obs["scopes"] == ("node",)
        assert obs["rails"] == ("ub",)
        assert all(pk.physical_src != pk.physical_dst for pk in obs["pair_bytes"])
        assert math.isclose(obs["total_payload_bytes"], expected_total, rel_tol=1e-9)
        assert math.isclose(sum(obs["pair_payload_bytes"].values()), expected_total, rel_tol=1e-9)
        assert len(obs["switch_bytes"]) == 1
        assert math.isclose(sum(obs["switch_payload_bytes"].values()), expected_total, rel_tol=1e-9)
        for rank in group:
            assert math.isclose(obs["die_payload_bytes"][(rank, "tx")], dir_b, rel_tol=1e-9)
            assert math.isclose(obs["die_payload_bytes"][(rank, "rx")], dir_b, rel_tol=1e-9)
        tx_ports = [v for pk, v in obs["port_payload_bytes"].items() if pk.direction == "tx"]
        rx_ports = [v for pk, v in obs["port_payload_bytes"].items() if pk.direction == "rx"]
        assert len(tx_ports) == 4 and len(rx_ports) == 4
        assert math.isclose(sum(tx_ports), expected_total, rel_tol=1e-9)
        assert math.isclose(sum(rx_ports), expected_total, rel_tol=1e-9)


def test_mixed_dp8_tp4_ep32_rail_separation_and_service_bound() -> None:
    raw = api.compose_case(
        "qwen3.8-flash-next",
        "Ascend950DT_9582",
        options={"layers": 1, "dp": 8, "tp": 4, "ep": 32, "pp": 1, "num_devices": 32},
    )
    parsed = parse_case(raw)
    topo = Topology(parsed.machine, parsed.runtime.parallel)
    assert parsed.machine.ranks_per_node == 8

    tp_ar = replace(
        comm_op(
            op_id="l0.linear_reduce", deps=(), stage=0, layer=0, requests=("r0",),
            family="allreduce", phase="decode", recipe="ring_allreduce",
            link_bytes=17_600_000.0, shape=(128, 4096),
            metadata=(("group_axis", "tp"), ("comm_group_size", 4)),
        ),
        dtype="bf16",
    )
    ep_a2a = replace(
        comm_op(
            op_id="l0.ep_combine", deps=(), stage=0, layer=0, requests=("r0",),
            family="alltoall", phase="decode", recipe="expert_combine",
            link_bytes=17_600_000.0, shape=(128, 4096),
            metadata=(("group_axis", "ep"), ("comm_group_size", 32)),
        ),
        dtype="bf16",
    )
    assert resolve_op_comm_group_spec(tp_ar, parsed.runtime.parallel) == ("tp", 4)
    assert resolve_op_comm_group_spec(ep_a2a, parsed.runtime.parallel) == ("ep", 32)

    projected = project_directed_transport_obligations((tp_ar, ep_a2a), topology=topo, replica=0)
    tp_obs = projected["l0.linear_reduce"]["obligations"]
    ep_obs = projected["l0.ep_combine"]["obligations"]

    assert tp_obs["group_axis"] == "tp"
    assert tp_obs["group_size"] == 4
    assert tp_obs["scopes"] == ("node",)
    assert "cross_node" not in tp_obs["scopes"]
    assert all(scope == "node" for _, _, scope, _ in tp_obs["die_rail_bytes"])
    assert tp_obs["max_resource_service_ms"] > 0.0

    assert ep_obs["group_axis"] == "ep"
    assert ep_obs["group_size"] == 32
    assert "node" in ep_obs["scopes"] and "cross_node" in ep_obs["scopes"]
    ep_node_tx = sum(v for (r, d, sc, _), v in ep_obs["die_rail_payload_bytes"].items() if r == 0 and d == "tx" and sc == "node")
    ep_xnode_tx = sum(v for (r, d, sc, _), v in ep_obs["die_rail_payload_bytes"].items() if r == 0 and d == "tx" and sc == "cross_node")
    assert ep_node_tx > 0.0 and ep_xnode_tx > 0.0
    assert math.isclose(ep_xnode_tx / ep_node_tx, 24.0 / 7.0, rel_tol=1e-6)
    expected_max = max(entry["service_ms"] for entry in ep_obs["resources"].values())
    assert math.isclose(ep_obs["max_resource_service_ms"], expected_max, rel_tol=1e-12)
    # Multi-rail service time is governed by per-resource max, strictly separating node vs cross_node rails.
    inter_caps = [e["capacity_bytes_per_ms"] for e in ep_obs["resources"].values() if e["scope"] == "cross_node"]
    intra_caps = [e["capacity_bytes_per_ms"] for e in ep_obs["resources"].values() if e["scope"] == "node"]
    assert inter_caps and intra_caps and min(inter_caps) < max(intra_caps)


def test_alltoallv_asymmetric_matrix_zero_self_send_and_tx_rx_conservation() -> None:
    topo = _dual_rail_switch_topology()
    matrix = (
        (9_000, 1_000, 2_000, 3_000),
        (4_000, 8_000, 0, 5_000),
        (0, 6_000, 7_000, 1_500),
        (2_500, 0, 3_500, 6_000),
    )
    a2av_op = replace(
        comm_op(
            op_id="l0.ep_a2av", deps=(), stage=0, layer=0, requests=("r0",),
            family="alltoallv", phase="decode", recipe="expert_quantized_dispatch",
            link_bytes=7_125.0, shape=(16, 256),
            metadata=(
                ("group_axis", "ep"),
                ("comm_group_size", 4),
                ("group_ranks", (0, 1, 2, 3)),
                ("peer_volume_basis", "group_mean"),
                ("peer_traffic", {"kind": "matrix", "payload_bytes": matrix}),
            ),
        ),
        dtype="bf16",
    )
    actions = project_rank_reshard_actions((a2av_op,), parallel=ParallelSpec(dp=1, tp=4, ep=4, pp=1))
    act = actions["l0.ep_a2av"]
    assert act.kind == "alltoallv"
    assert act.group_ranks == (0, 1, 2, 3)
    assert all(s != d for s, d, _ in act.directed_peer_bytes)

    projected = project_directed_transport_obligations((a2av_op,), topology=topo, replica=0)
    obs = projected["l0.ep_a2av"]["obligations"]
    off_diag_sum = sum(matrix[s][d] for s in range(4) for d in range(4) if s != d)
    assert math.isclose(obs["total_payload_bytes"], off_diag_sum, rel_tol=1e-9)
    assert math.isclose(sum(obs["pair_payload_bytes"].values()), off_diag_sum, rel_tol=1e-9)
    assert all(pk.physical_src != pk.physical_dst for pk in obs["pair_payload_bytes"])
    for r in range(4):
        exp_tx = sum(matrix[r][d] for d in range(4) if d != r)
        exp_rx = sum(matrix[s][r] for s in range(4) if s != r)
        assert math.isclose(obs["die_payload_bytes"].get((r, "tx"), 0.0), exp_tx, rel_tol=1e-9)
        assert math.isclose(obs["die_payload_bytes"].get((r, "rx"), 0.0), exp_rx, rel_tol=1e-9)

    direct_lowered = lower_directed_transfers(
        "alltoallv", (0, 1, 2, 3), topo,
        [(s, d, matrix[s][d]) for s in range(4) for d in range(4)],
        group_axis="ep",
    )
    direct_obs = direct_lowered.directed_obligations()
    for r in range(4):
        assert math.isclose(direct_obs["self_copy_bytes_by_rank"][r], float(matrix[r][r]), rel_tol=1e-9)
    assert math.isclose(direct_obs["total_payload_bytes"], off_diag_sum, rel_tol=1e-9)


def test_pipeline_p2p_directional_obligations_and_zero_reverse_billing() -> None:
    dies = tuple(_synthetic_die(r, node=r // 2, package=r // 2) for r in range(4))
    links = (
        Link(
            name="pp_inter", members=(0, 1, 2, 3),
            capacity_bytes_per_ms=50_000_000.0, latency_us=4.0,
            channel="d2d_inter_node", semantics="per_port", scope="cross_node", rail_id="roce0",
        ),
    )
    topo = Topology(
        Hardware(name="pp2_tp2", dies=dies, links=links, ranks_per_node=2, dies_per_package=1),
        ParallelSpec(dp=1, tp=2, ep=1, pp=2),
    )
    pp_op = replace(
        comm_op(
            op_id="l0.pp_send", deps=(), stage=0, layer=0, requests=("r0",),
            family="pp_p2p", phase="prefill", recipe="pp_p2p",
            link_bytes=131_072.0, shape=(16, 4096),
            metadata=(("group_axis", "pp"), ("source_stage", 0), ("destination_stage", 1)),
        ),
        dtype="bf16",
    )
    obs = project_directed_transport_obligations((pp_op,), topology=topo, replica=0)["l0.pp_send"]["obligations"]
    assert obs["group_axis"] == "pp"
    assert obs["group_size"] == 2
    assert obs["scopes"] == ("cross_node",)
    assert math.isclose(obs["total_payload_bytes"], 2 * 131_072.0, rel_tol=1e-9)
    for src_r, dst_r in ((0, 2), (1, 3)):
        assert math.isclose(obs["die_payload_bytes"].get((src_r, "tx"), 0.0), 131_072.0, rel_tol=1e-9)
        assert obs["die_payload_bytes"].get((src_r, "rx"), 0.0) == 0.0
        assert math.isclose(obs["die_payload_bytes"].get((dst_r, "rx"), 0.0), 131_072.0, rel_tol=1e-9)
        assert obs["die_payload_bytes"].get((dst_r, "tx"), 0.0) == 0.0


def test_mc2_dispatch_combine_megamoe_and_execution_runner_publication() -> None:
    topo = _dual_rail_switch_topology()
    fwd_rows = ((4, 2, 1, 0), (1, 4, 0, 3), (0, 2, 4, 1), (3, 0, 2, 4))
    row_b = 512
    disp_op = replace(
        comm_op(
            op_id="l0.mc2_dispatch", deps=(), stage=0, layer=0, requests=("r0",),
            family="mc2_transport", phase="decode", recipe="mc2_dispatch",
            link_bytes=float(14 * row_b / 4), shape=(7, 256),
            metadata=(
                ("group_axis", "ep"), ("comm_group_size", 4), ("group_ranks", (0, 1, 2, 3)),
                ("row_bytes", row_b),
                ("mc2_phase", {"kind": "dispatch", "route_matrix": fwd_rows, "width": 256}),
            ),
        ),
        dtype="bf16",
    )
    comb_op = replace(
        comm_op(
            op_id="l0.mc2_combine", deps=("l0.mc2_dispatch",), stage=0, layer=0, requests=("r0",),
            family="mc2_transport", phase="decode", recipe="mc2_combine",
            link_bytes=float(14 * row_b / 4), shape=(7, 256),
            metadata=(
                ("group_axis", "ep"), ("comm_group_size", 4), ("group_ranks", (0, 1, 2, 3)),
                ("row_bytes", row_b),
                ("mc2_phase", {"kind": "combine", "route_matrix": fwd_rows, "route_reverse": True, "width": 256}),
            ),
        ),
        dtype="bf16",
    )
    mega_op = replace(
        comm_op(
            op_id="l0.megamoe", deps=(), stage=0, layer=0, requests=("r0",),
            family="mc2_protocol", phase="decode", recipe="megamoe_arch35",
            link_bytes=12_288.0, shape=(16, 256),
            metadata=(
                ("group_axis", "ep"), ("comm_group_size", 4), ("group_ranks", (0, 1, 2, 3)),
                ("megamoe_geometry", {"dispatch_link_bytes": 4_096.0, "combine_link_bytes": 8_192.0, "group_axis": "ep"}),
            ),
        ),
        dtype="bf16",
    )
    proj = project_directed_transport_obligations((disp_op, comb_op, mega_op), topology=topo, replica=0)
    d_obs = proj["l0.mc2_dispatch"]["obligations"]
    c_obs = proj["l0.mc2_combine"]["obligations"]
    m_obs = proj["l0.megamoe"]["obligations"]
    # Forward dispatch TX on rank r equals reverse combine RX on rank r (exact transpose).
    for r in range(4):
        assert math.isclose(d_obs["die_payload_bytes"][(r, "tx")], c_obs["die_payload_bytes"][(r, "rx")], rel_tol=1e-9)
        assert math.isclose(d_obs["die_payload_bytes"][(r, "rx")], c_obs["die_payload_bytes"][(r, "tx")], rel_tol=1e-9)
    assert math.isclose(m_obs["total_payload_bytes"], 4 * 12_288.0, rel_tol=1e-9)

    # Verify Execution runner wires directed transport obligations cleanly on live step replay.
    raw = api.compose_case(
        "qwen3.8-flash-next",
        "Ascend950DT_9582",
        options={"layers": 1, "dp": 1, "tp": 4, "ep": 1, "pp": 1, "num_devices": 4},
    )
    parsed = parse_case(raw)
    ar_op = replace(
        comm_op(
            op_id="l0.tp_ar", deps=(), stage=0, layer=0, requests=("r0",),
            family="allreduce", phase="decode", recipe="ring_allreduce",
            link_bytes=98_304.0, shape=(16, 4096),
            metadata=(("group_axis", "tp"), ("comm_group_size", 4)),
        ),
        dtype="bf16",
    )
    book = recipe_book_from_mapping(parsed.runtime.kernels)
    work = IterationWork(
        plan=IterationPlan(iteration=0, requests=()),
        ops=(ar_op,), valid_tokens=16, padded_tokens=16, mode="decode",
        stage_count=1, graph_bucket=None, recipe="test_transport",
    )
    for lazy in (False, True):
        runner = Execution(
            parsed, CostModel(parsed), recipes=book,
            include_submission=False, lazy_frontier=lazy,
        )
        runner.add(work, replica=0, release_ms=0.0)
        runner.engine.advance()
        published = runner.transport_obligations()
        assert (0, "l0.tp_ar") in published
        entry = published[(0, "l0.tp_ar")]
        assert entry["group_axis"] == "tp"
        assert entry["group_size"] == 4
        assert entry["obligations"]["scopes"] == ("node",)
        summary = runner.summary()
        assert "r0:l0.tp_ar" in summary["transport_obligations"]
        json.dumps(summary["transport_obligations"])


def test_explicit_multi_rail_isolation_and_band_plan_from_reshard() -> None:
    topo = _dual_rail_switch_topology()
    act_r0 = ReshardAction(
        "alltoall", "ep", 8, 28_000, True, "ep_r0",
        op_id="l0.r0", group_ranks=(0, 4), transport_rail_id="roce0",
    )
    act_r1 = ReshardAction(
        "alltoall", "ep", 8, 28_000, True, "ep_r1",
        op_id="l0.r1", group_ranks=(0, 4), transport_rail_id="roce1",
    )
    plan0 = build_band_collective_plan_from_reshard(topo, act_r0)
    plan1 = build_band_collective_plan_from_reshard(topo, act_r1)
    assert plan0 is not None and plan1 is not None
    obs0 = plan0.directed_obligations()
    obs1 = plan1.directed_obligations()
    assert obs0["rails"] == ("roce0",)
    assert obs1["rails"] == ("roce1",)
    assert set(obs0["pair_bytes"]).isdisjoint(set(obs1["pair_bytes"]))
    assert set(obs0["port_bytes"]).isdisjoint(set(obs1["port_bytes"]))
    assert set(obs0["switch_bytes"]).isdisjoint(set(obs1["switch_bytes"]))


def test_uneven_reshard_exact_shards_and_selected_rail_across_algorithms() -> None:
    topo = _dual_rail_switch_topology()
    group3 = (0, 1, 2)
    src = TensorShardingSpec("activation", (1,), (AxisPartition("k", "tp", 3, is_partial_sum=True),), group3)
    dst = TensorShardingSpec("activation", (1,), (), group3)
    act = derive_reshard(src, dst, elem_bytes=2)
    assert act.payload_elements == 1
    assert act.element_bits == 16
    assert act.packed_bytes == 2
    assert act.partition_shards == (2, 0, 0)
    assert act.directional_bytes_per_rank == 3
    lowered = lower_reshard_action(act, group3, topo, dtype="bf16")
    ref = lower_collective("allreduce", group3, topo, 2, dtype="bf16", band_override=lowered.band)
    assert lowered.api_bytes_per_rank == 2.0
    assert lowered.total_payload_bytes == 8.0
    assert ref.total_payload_bytes == 8.0

    # Sub-byte FP4 single-pack per integral shard (3 elems across 3 ranks -> 1 byte per shard).
    fp4_src = TensorShardingSpec("activation", (3,), (AxisPartition("k", "tp", 3, is_partial_sum=True),), group3)
    fp4_act = derive_reshard(fp4_src, TensorShardingSpec("activation", (3,), (), group3), elem_bytes=0.5)
    assert fp4_act.partition_shards == (1, 1, 1)
    assert fp4_act.packed_bytes == 3

    # Selected rail must propagate through every collective algorithm and band lookup.
    pair_group = (0, 4)
    base_band = lower_directed_transfers("allreduce", pair_group, topo, ((0, 4, 512),), rail_id="roce1").band
    for algo in ("ring", "halving_doubling", "tree", "direct", "one_shot_mesh", "nhr", "double_ring"):
        low = lower_collective(
            "allreduce", pair_group, topo, 512,
            band_override=replace(base_band, algorithm=algo), rail_id="roce1",
        )
        assert low.directed_obligations()["rails"] == ("roce1",)
    overridden = lower_collective(
        "allreduce", pair_group, topo, 512, band_override=base_band, rail_id="roce1", collective_algorithm="tree",
    )
    assert overridden.band.algorithm == "tree"
    assert overridden.directed_obligations()["rails"] == ("roce1",)

    # Band lookup itself honors rail_id and explicit collective_algorithm override.
    b_r0 = CollectiveBandSpec(
        collective="allreduce", stack_id="default", topology_scope="cross_node",
        group_min=2, group_max=8, expansion_mode="*", payload_min_inclusive=0, payload_max_exclusive=None,
        algorithm="ring", protocol="roce0_band", startup_scope="collective", startup_us=2.0,
        payload_bytes_per_frame=1024, wire_bytes_per_frame=1024, credit_bytes=0, evidence_id="ev_r0",
    )
    b_r1 = replace(b_r0, protocol="roce1_band", startup_us=3.0, evidence_id="ev_r1")
    banded_links = tuple(
        replace(lnk, protocol_bands=(b_r0,)) if lnk.name == "inter_r0"
        else (replace(lnk, protocol_bands=(b_r1,)) if lnk.name == "inter_r1" else lnk)
        for lnk in topo.machine.links
    )
    banded_topo = Topology(replace(topo.machine, links=banded_links), topo.parallel)
    sel_r1 = select_band("allreduce", pair_group, banded_topo, 512, rail_id="roce1", collective_algorithm="tree")
    assert sel_r1.protocol == "roce1_band"
    assert sel_r1.algorithm == "tree"
    low_r1 = lower_collective("allreduce", pair_group, banded_topo, 512, rail_id="roce1", collective_algorithm="direct")
    assert low_r1.band.protocol == "roce1_band"
    assert low_r1.band.algorithm == "direct"
    assert low_r1.directed_obligations()["rails"] == ("roce1",)


def test_evaluated_transport_receipt_preserves_groups_wire_volume_and_demands() -> None:
    topo = _dual_rail_switch_topology()
    mib = 1 << 20
    act0 = ReshardAction("alltoallv", "tp", 2, mib, True, "tp0", op_id="x", group_ranks=(0, 1), directed_peer_bytes=((0, 1, mib),))
    act1 = ReshardAction("alltoallv", "tp", 2, mib, True, "tp1", op_id="x", group_ranks=(2, 3), directed_peer_bytes=((2, 3, mib),))
    plan0 = build_band_collective_plan_from_reshard(topo, act0)
    plan1 = build_band_collective_plan_from_reshard(topo, act1)
    assert plan0 is not None and plan1 is not None
    rec0 = plan0.evaluated_transport_receipt(op_id="x", replica=0)
    rec1 = plan1.evaluated_transport_receipt(op_id="x", replica=1)
    json.dumps([rec0, rec1])

    assert rec0["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
    assert rec0["groups"] == [[0, 1]] and rec0["participants"] == [0, 1]
    assert rec1["groups"] == [[2, 3]] and rec1["participants"] == [2, 3]
    assert rec0["invocation_id"] != rec1["invocation_id"]
    # Single transfer wire volume (1 MiB) — never summed across TX + RX + switch.
    assert math.isclose(float(rec0["total_wire_bytes"]), float(mib), rel_tol=1e-9)
    demands = rec0["service_demands"]
    assert isinstance(demands, dict)
    assert len(demands["tx_ports"]) == 1 and len(demands["rx_ports"]) == 1 and len(demands["switches"]) == 1
    for cat in ("tx_ports", "rx_ports", "switches"):
        entry = next(iter(demands[cat].values()))
        assert math.isclose(float(entry["bytes"]), float(mib), rel_tol=1e-9)
        assert float(entry["rate_bps"]) > 0.0 and float(entry["time_ms"]) > 0.0
    assert math.isclose(float(rec0["bound_ms"]), float(rec0["max_resource_service_ms"]), rel_tol=1e-12)

    # Same cross-replica cohort produces identical invocation_id across replica views.
    shared = ReshardAction(
        "alltoallv", "ep", 4, mib, True, "ep_cohort", op_id="y",
        group_ranks=(0, 1, 2, 3), directed_peer_bytes=((0, 1, mib), (2, 3, mib)),
    )
    shared_plan = build_band_collective_plan_from_reshard(topo, shared)
    assert shared_plan is not None
    view0 = publish_evaluated_transport_receipt(shared_plan, op_id="y", replica=0)
    view1 = publish_evaluated_transport_receipt(shared_plan, op_id="y", replica=1)
    assert view0["invocation_id"] == view1["invocation_id"]
    assert view0["groups"] == [[0, 1, 2, 3]]


def test_padded_ep_combine_active_uniform_traffic_never_inflates_reshard() -> None:
    active_link_bytes = 917_504
    op = replace(
        comm_op(
            op_id="s0.l0.combine.payload_network", deps=(), stage=0, layer=0, requests=("r0",),
            family="alltoall", phase="decode", recipe="arch22_v2_declared_peer_channel",
            link_bytes=float(active_link_bytes), shape=(1024, 4096),
            metadata=(
                ("group_axis", "ep"),
                ("steps", 7),
                ("traffic_model", "uniform_peer_payload"),
                ("peer_traffic_row_format", {"forward_bytes": 4112, "reverse_bytes": 8192}),
                ("mc2_v2_caller", {"kind": "combine", "source_tokens": 128, "valid_source_tokens": 16, "top_k": 8, "width": 4096, "ep": 8}),
                ("peer_traffic", {"kind": "uniform_peers", "source_bytes": [float(active_link_bytes)] * 8, "direction": "transpose"}),
                ("semantic_effects", ("moe_fused_combine", "moe_reverse_transport")),
            ),
        ),
        dtype="bf16",
    )
    par = ParallelSpec(dp=8, tp=1, ep=8, pp=1)
    act = project_ep_exchange_action(op, par, source_rank=0)
    assert act.directional_bytes_per_rank == active_link_bytes
    assert act.packed_bytes == 128 * 4096 * 2

    op_no_pt = replace(op, metadata=tuple((k, v) for k, v in op.metadata if k != "peer_traffic"))
    act_no_pt = project_ep_exchange_action(op_no_pt, par, source_rank=0)
    assert act_no_pt.directional_bytes_per_rank == active_link_bytes

    # Asymmetric uniform_peers emits explicit off-diagonal directed peer edges.
    topo = _dual_rail_switch_topology()
    asym_op = replace(
        comm_op(
            op_id="s0.l0.asym_uniform", deps=(), stage=0, layer=0, requests=("r0",),
            family="alltoall", phase="decode", recipe="expert_combine",
            link_bytes=6_000.0, shape=(16, 256),
            metadata=(
                ("group_axis", "ep"), ("comm_group_size", 4), ("group_ranks", (0, 1, 2, 3)),
                ("peer_traffic", {"kind": "uniform_peers", "source_bytes": [3_000.0, 6_000.0, 9_000.0, 6_000.0], "direction": "forward"}),
            ),
        ),
        dtype="bf16",
    )
    proj = project_directed_transport_obligations((asym_op,), topology=topo, replica=0)
    assert math.isclose(float(proj["s0.l0.asym_uniform"]["receipt"]["total_wire_bytes"]), 24_000.0, rel_tol=1e-9)


def _two_package_dual_rail_topology() -> Topology:
    """Four-die, 2-package topology (pkgs (0,1) and (2,3)) with two selectable rails."""
    dies = tuple(_synthetic_die(r, node=0, package=r // 2) for r in range(4))
    links = (
        Link(
            name="sio_p0_r0", members=(0, 1), capacity_bytes_per_ms=200_000_000.0,
            latency_us=0.5, channel="sio", semantics="per_pair", scope="package", rail_id="rail0",
        ),
        Link(
            name="sio_p1_r0", members=(2, 3), capacity_bytes_per_ms=200_000_000.0,
            latency_us=0.5, channel="sio", semantics="per_pair", scope="package", rail_id="rail0",
        ),
        Link(
            name="sw_r0", members=(0, 1, 2, 3), capacity_bytes_per_ms=100_000_000.0,
            latency_us=2.0, channel="hccs_sw", semantics="per_port", scope="node",
            rail_id="rail0", switch_capacity_bytes_per_ms=250_000_000.0, switch_id="sw_r0",
        ),
        Link(
            name="sio_p0_r1", members=(0, 1), capacity_bytes_per_ms=200_000_000.0,
            latency_us=0.5, channel="sio", semantics="per_pair", scope="package", rail_id="rail1",
        ),
        Link(
            name="sio_p1_r1", members=(2, 3), capacity_bytes_per_ms=200_000_000.0,
            latency_us=0.5, channel="sio", semantics="per_pair", scope="package", rail_id="rail1",
        ),
        Link(
            name="sw_r1", members=(0, 1, 2, 3), capacity_bytes_per_ms=100_000_000.0,
            latency_us=2.0, channel="hccs_sw", semantics="per_port", scope="node",
            rail_id="rail1", switch_capacity_bytes_per_ms=250_000_000.0, switch_id="sw_r1",
        ),
    )
    machine = Hardware(name="two_pkg_dual_rail", dies=dies, links=links, ranks_per_node=4, dies_per_package=2)
    return Topology(machine, ParallelSpec(dp=1, tp=4, ep=1, pp=1))


def test_owner_indexed_ring_double_ring_and_hierarchical_2d_schedules() -> None:
    """Ring, double-ring, and hierarchical_2d preserve chunk ownership, delivery, FP4 packing, and rail_id."""
    group = (0, 1, 2, 3)
    raw = api.compose_case("qwen3-32b", "Ascend910_9362", options={"tp": 4, "layers": 1})
    parsed = parse_case(raw)
    topo = Topology(parsed.machine, parsed.runtime.parallel)

    def _spec(shape: tuple[int, ...], parts: tuple[AxisPartition, ...], grp: tuple[int, ...] = group) -> TensorShardingSpec:
        return TensorShardingSpec("activation", shape, parts, grp)

    sharded_1 = _spec((1,), (AxisPartition("dim0", "tp", 4),))
    partial_1 = _spec((1,), (AxisPartition("dim0", "tp", 4, is_partial_sum=True),))
    repl_1 = _spec((1,), ())

    def _lower_edges(
        src: TensorShardingSpec, dst: TensorShardingSpec, alg: str,
        *, elem_bytes: int | float = 2, dtype: str = "bf16", topo_in: Topology = topo,
        rail_id: int | str | None = None,
    ):
        act = derive_reshard(src, dst, elem_bytes=elem_bytes, transport_rail_id=rail_id)
        low = lower_reshard_action(act, src.group_ranks or group, topo_in, dtype=dtype, collective_algorithm=alg)
        return low, [[(x.source, x.destination, x.payload_bytes) for x in ph.transfers] for ph in low.phases]

    # 1-element BF16 on rank 0 across 4 ranks: AG visits {1,2,3}, RS lands at 0, hier_2d AG only sends from rank 0.
    low_ag, ag = _lower_edges(sharded_1, repl_1, "double_ring")
    low_rs, rs = _lower_edges(partial_1, sharded_1, "ring")
    low_hi, hi = _lower_edges(sharded_1, repl_1, "hierarchical_2d")
    assert ({dst for _, dst, _ in ag[0]}, rs[0][-1][1], {src for src, _, _ in hi[0]}) == ({1, 2, 3}, 0, {0})
    assert ag[0] == [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)]
    assert rs[0] == [(1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0)]
    assert hi == [[(0, 1, 2.0)], [(0, 2, 2.0), (1, 3, 2.0)]]
    assert low_ag.total_payload_bytes == pytest.approx(6.0)
    assert low_rs.total_payload_bytes == pytest.approx(6.0)
    assert low_hi.total_payload_bytes == pytest.approx(6.0)

    # Ring AllReduce: RS lands shard 0 on rank 0, succeeding AG starts from rank 0 -> {1, 2, 3}.
    low_ar_ring, ar_ring = _lower_edges(partial_1, repl_1, "ring")
    assert ar_ring == [[(1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0)], [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)]]
    assert low_ar_ring.total_payload_bytes == pytest.approx(12.0)

    # Bidirectional double_ring with 2 BF16 elements (4 B -> 2 B CW + 2 B CCW) on rank 0.
    sharded_1x2 = _spec((1, 2), (AxisPartition("dim0", "tp", 4),))
    partial_1x2 = _spec((1, 2), (AxisPartition("dim0", "tp", 4, is_partial_sum=True),))
    repl_1x2 = _spec((1, 2), ())
    low_dr_ag, _ = _lower_edges(sharded_1x2, repl_1x2, "double_ring")
    cw_ag = [(x.source, x.destination, x.payload_bytes) for x in low_dr_ag.phases[0].transfers if x.lane_index == 0]
    ccw_ag = [(x.source, x.destination, x.payload_bytes) for x in low_dr_ag.phases[0].transfers if x.lane_index == 1]
    assert cw_ag == [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)]
    assert ccw_ag == [(0, 3, 2.0), (3, 2, 2.0), (2, 1, 2.0)]
    assert low_dr_ag.total_payload_bytes == pytest.approx(12.0)

    low_dr_ar, _ = _lower_edges(partial_1x2, repl_1x2, "double_ring")
    rs_cw = [(x.source, x.destination) for x in low_dr_ar.phases[0].transfers if x.lane_index == 0]
    rs_ccw = [(x.source, x.destination) for x in low_dr_ar.phases[0].transfers if x.lane_index == 1]
    ag_cw = [(x.source, x.destination) for x in low_dr_ar.phases[1].transfers if x.lane_index == 0]
    ag_ccw = [(x.source, x.destination) for x in low_dr_ar.phases[1].transfers if x.lane_index == 1]
    assert rs_cw == [(1, 2), (2, 3), (3, 0)]
    assert rs_ccw == [(3, 2), (2, 1), (1, 0)]
    assert ag_cw == [(0, 1), (1, 2), (2, 3)]
    assert ag_ccw == [(0, 3), (3, 2), (2, 1)]
    assert low_dr_ar.total_payload_bytes == pytest.approx(24.0)

    # Hierarchical 2D RS and AR aggregate explicit shards by package and slot.
    low_hi_rs, hi_rs = _lower_edges(partial_1, sharded_1, "hierarchical_2d")
    assert hi_rs == [[(2, 0, 2.0), (3, 1, 2.0)], [(1, 0, 2.0)]]
    assert low_hi_rs.total_payload_bytes == pytest.approx(6.0)
    low_hi_ar, hi_ar = _lower_edges(partial_1, repl_1, "hierarchical_2d")
    assert hi_ar == [[(1, 0, 2.0), (3, 2, 2.0)], [(2, 0, 2.0)], [(0, 2, 2.0)], [(0, 1, 2.0), (2, 3, 2.0)]]
    assert low_hi_ar.total_payload_bytes == pytest.approx(12.0)

    # Uneven shards whose sum happens to be divisible by count * element_bytes (6x4 BF16 dim0 -> (16, 16, 8, 8)).
    uneven_ar = derive_reshard(
        _spec((6, 4), (AxisPartition("dim0", "tp", 4, is_partial_sum=True),)),
        _spec((6, 4), ()),
        elem_bytes=2,
    )
    assert uneven_ar.partition_shards == (16, 16, 8, 8)
    for alg in ("ring", "double_ring", "hierarchical_2d"):
        low_u = lower_reshard_action(uneven_ar, group, topo, dtype="bf16", collective_algorithm=alg)
        assert low_u.total_payload_bytes == pytest.approx(288.0)

    # FP4 packing (3 elems across 4 ranks -> (1, 1, 1, 0) B) + selected rail_id across all 3 schedules.
    dual_pkg_topo = _two_package_dual_rail_topology()
    fp4_sharded = _spec((3,), (AxisPartition("dim0", "tp", 4),))
    fp4_repl = _spec((3,), ())
    fp4_act = derive_reshard(fp4_sharded, fp4_repl, elem_bytes=0.5, transport_rail_id="rail1")
    assert fp4_act.partition_shards == (1, 1, 1, 0)
    for alg in ("ring", "double_ring", "hierarchical_2d"):
        low_fp4 = lower_reshard_action(fp4_act, group, dual_pkg_topo, dtype="fp4", collective_algorithm=alg)
        assert low_fp4.total_payload_bytes == pytest.approx(9.0)
        assert low_fp4.directed_obligations()["rails"] == ("rail1",)
        if alg == "hierarchical_2d":
            assert {x.source for x in low_fp4.phases[0].transfers} == {0, 1, 2}

    # Rank-free & zero-remote-byte ReshardAction transposes preserve peer_matrix_bytes and local_copy_bytes.
    rank_free_t = derive_reshard(
        TensorShardingSpec("activation", (3, 4), (AxisPartition("dim0", "tp", 2),)),
        TensorShardingSpec("activation", (3, 4), (AxisPartition("dim1", "tp", 2),)),
        elem_bytes=2,
    )
    assert rank_free_t.directed_peer_bytes == ()
    assert rank_free_t.peer_matrix_bytes == ((0, 8), (4, 0))
    low_t = lower_reshard_action(rank_free_t, (0, 1), dual_pkg_topo, dtype="bf16")
    t_edges = {(x.source, x.destination): x.payload_bytes for ph in low_t.phases for x in ph.transfers}
    assert t_edges == {(0, 1): 8.0, (1, 0): 4.0}
    assert dict(low_t.self_copy_bytes_by_rank) == {0: 8.0, 1: 4.0}

    zero_remote_t = derive_reshard(
        TensorShardingSpec("activation", (1, 1), (AxisPartition("dim0", "tp", 2),), (0, 1)),
        TensorShardingSpec("activation", (1, 1), (AxisPartition("dim1", "tp", 2),), (0, 1)),
        elem_bytes=2,
    )
    low_zero = lower_reshard_action(zero_remote_t, (0, 1), dual_pkg_topo, dtype="bf16")
    assert low_zero.total_payload_bytes == 0.0
    assert dict(low_zero.self_copy_bytes_by_rank) == {0: 2.0, 1: 0.0}


def test_evaluated_transport_receipt_publishes_per_source_resource_demands() -> None:
    """Receipts carry per-(source_rank, resource) demands and source_ranks across full and partial views."""
    topo = _dual_rail_switch_topology()
    mib = 1 << 20
    act = ReshardAction(
        "alltoallv", "ep", 4, mib, True, "exchange",
        op_id="ep_x", group_ranks=(0, 1, 2, 3),
        directed_peer_bytes=((0, 1, mib), (1, 2, mib), (2, 3, mib)),
    )
    plan = build_band_collective_plan_from_reshard(topo, act)
    assert plan is not None

    full = plan.evaluated_transport_receipt(op_id="ep_x")
    p0 = plan.evaluated_transport_receipt(op_id="ep_x", replica=0, source_ranks=(0,))
    p1 = plan.evaluated_transport_receipt(op_id="ep_x", replica=1, source_ranks=(1,))
    p23 = plan.evaluated_transport_receipt(op_id="ep_x", replica=2, source_ranks=(2, 3))
    p01 = plan.evaluated_transport_receipt(op_id="ep_x", replica=0, source_ranks=(0, 1))
    p12 = plan.evaluated_transport_receipt(op_id="ep_x", replica=1, source_ranks=(1, 2))
    p3_empty = plan.evaluated_transport_receipt(op_id="ep_x", replica=3, source_ranks=(3,))
    json.dumps([full, p0, p1, p23, p01, p12, p3_empty])

    assert full["source_ranks"] == [0, 1, 2, 3]
    assert p0["source_ranks"] == [0]
    assert p1["source_ranks"] == [1]
    assert p23["source_ranks"] == [2, 3]
    assert p3_empty["source_ranks"] == [3]
    assert p3_empty["source_resource_demands"] == []
    assert p3_empty["resources"] == {}
    assert p3_empty["total_wire_bytes"] == 0.0

    # All partial and full views share one physical invocation identity and participant group.
    for view in (p0, p1, p23, p01, p12, p3_empty):
        assert view["invocation_id"] == full["invocation_id"]
        assert view["groups"] == full["groups"] == [[0, 1, 2, 3]]
        assert view["participants"] == full["participants"] == [0, 1, 2, 3]

    # Required schema keys and exact per-resource conservation in every view.
    required_keys = {
        "source_rank", "resource", "kind", "bytes", "payload_bytes", "wire_bytes",
        "frames", "capacity_bytes_per_ms", "rate_bps", "service_ms", "time_ms",
        "scope", "rail", "channel",
    }
    for view in (full, p0, p1, p23, p01, p12):
        demands = view["source_resource_demands"]
        assert isinstance(demands, list) and demands
        by_res: dict[str, float] = {}
        for entry in demands:
            assert required_keys.issubset(entry)
            assert entry["source_rank"] in view["source_ranks"]
            by_res[str(entry["resource"])] = by_res.get(str(entry["resource"]), 0.0) + float(entry["wire_bytes"])
        assert set(by_res) == set(view["resources"])
        for res_name, wire_sum in by_res.items():
            assert math.isclose(wire_sum, float(view["resources"][res_name]["wire_bytes"]), rel_tol=1e-12)

    # Unioning (invocation_id, source_rank, resource) across any cover reproduces the exact full switch demand.
    def _union_res_wire(views: tuple[dict[str, object], ...]) -> dict[str, float]:
        dedup: dict[tuple[str, int, str], float] = {}
        for rec in views:
            inv = str(rec["invocation_id"])
            for entry in rec["source_resource_demands"]:  # type: ignore[union-attr]
                key = (inv, int(entry["source_rank"]), str(entry["resource"]))
                dedup[key] = max(dedup.get(key, 0.0), float(entry["wire_bytes"]))
        totals: dict[str, float] = {}
        for (_, _, res_name), wb in dedup.items():
            totals[res_name] = totals.get(res_name, 0.0) + wb
        return totals

    expected_full_wire = {k: float(v["wire_bytes"]) for k, v in full["resources"].items()}  # type: ignore[union-attr]
    for cover in (
        (full, full),
        (full, p0),
        (p0, p1, p23),
        (p01, p12, p23),
        (p0, p1, p23, p3_empty),
    ):
        assert _union_res_wire(cover) == pytest.approx(expected_full_wire)

    # Preserved through BandCollectivePlan.directed_obligations -> publish_evaluated_transport_receipt
    # and through re-filtering a raw receipt dict.
    obs_p0 = plan.directed_obligations(source_ranks=(0,))
    assert obs_p0["source_ranks"] == (0,)
    rec_from_obs = publish_evaluated_transport_receipt(obs_p0, op_id="ep_x", replica=0, family="alltoallv")
    assert rec_from_obs["source_ranks"] == [0]
    assert rec_from_obs["source_resource_demands"] == p0["source_resource_demands"]

    rec_refiltered = publish_evaluated_transport_receipt(full, source_ranks=(0,))
    assert rec_refiltered["source_ranks"] == [0]
    assert rec_refiltered["source_resource_demands"] == p0["source_resource_demands"]
    assert rec_refiltered["resources"] == p0["resources"]
    assert math.isclose(float(rec_refiltered["total_wire_bytes"]), float(p0["total_wire_bytes"]), rel_tol=1e-12)

    # Multi-group MegaMoE plan accumulates per-(source_rank, resource) across dispatch + combine phases.
    mega_op = replace(
        comm_op(
            op_id="l0.megamoe_src", deps=(), stage=0, layer=0, requests=("r0",),
            family="mc2_protocol", phase="decode", recipe="megamoe_arch35",
            link_bytes=12_288.0, shape=(16, 256),
            metadata=(
                ("group_axis", "ep"), ("comm_group_size", 4), ("group_ranks", (0, 1, 2, 3)),
                ("megamoe_geometry", {"dispatch_link_bytes": 4_096.0, "combine_link_bytes": 8_192.0, "group_axis": "ep"}),
            ),
        ),
        dtype="bf16",
    )
    proj_full = project_directed_transport_obligations((mega_op,), topology=topo, replica=0)["l0.megamoe_src"]
    mega_plan = proj_full["plan"]
    mega_full = mega_plan.evaluated_transport_receipt(op_id="l0.megamoe_src")
    mega_parts = tuple(
        mega_plan.evaluated_transport_receipt(op_id="l0.megamoe_src", replica=r, source_ranks=(r,))
        for r in (0, 1, 2, 3)
    )
    expected_mega = {k: float(v["wire_bytes"]) for k, v in mega_full["resources"].items()}
    assert _union_res_wire(mega_parts) == pytest.approx(expected_mega)


def _simulate_plan_ms(topo: Topology, plan) -> float:
    engine = Engine(topo.resources())
    ready = engine.submit("ready")
    done = plan.start(engine, "coll", ready)
    engine.advance()
    return float(done.time)


def test_ordered_communicator_identity_and_deduplicated_mixed_view_totals() -> None:
    """(0,1,2,3) != (2,0,3,1) in groups & invocation_id; mixed TX-port/pair views never drop pair traffic."""
    raw = api.compose_case(
        "qwen3.8-flash-next",
        "Ascend950DT_9582",
        options={"layers": 1, "dp": 8, "tp": 4, "ep": 32, "pp": 1, "num_devices": 32},
    )
    parsed = parse_case(raw)
    topo = Topology(parsed.machine, parsed.runtime.parallel)
    mib = 1 << 20

    plan_a = build_band_collective_plan(
        topo, "allreduce", ((0, 1, 2, 3),), {r: float(mib) for r in (0, 1, 2, 3)},
        {"group_axis": "tp", "collective_id": "tp_ar"},
    )
    plan_b = build_band_collective_plan(
        topo, "allreduce", ((2, 0, 3, 1),), {r: float(mib) for r in (2, 0, 3, 1)},
        {"group_axis": "tp", "collective_id": "tp_ar"},
    )
    rec_a = plan_a.evaluated_transport_receipt(op_id="tp_ar", replica=0)
    rec_b = plan_b.evaluated_transport_receipt(op_id="tp_ar", replica=0)
    assert rec_a["groups"] == [[0, 1, 2, 3]]
    assert rec_b["groups"] == [[2, 0, 3, 1]]
    assert rec_a["participants"] == [0, 1, 2, 3] == rec_b["participants"]
    assert rec_a["invocation_id"] != rec_b["invocation_id"]
    # Legacy fallback key without invocation_id also preserves ordered group ranks.
    occ = type("Occ", (), {"op_id": "tp_ar", "stage": 0})()
    k_a = _transport_invocation_key({"groups": [[0, 1, 2, 3]], "communicator_id": "c"}, occ)
    k_b = _transport_invocation_key({"groups": [[2, 0, 3, 1]], "communicator_id": "c"}, occ)
    assert k_a != k_b

    # Mixed UB per_pair + RoCE tx_port receipt refiltered to rank 0 preserves BOTH pair & tx_port wire.
    ep_ranks = tuple(range(32))
    ep_plan = build_band_collective_plan(
        topo, "alltoall", (ep_ranks,), {r: float(31 * 4096) for r in ep_ranks},
        {"group_axis": "ep", "collective_id": "ep_a2a"},
    )
    ep_full = ep_plan.evaluated_transport_receipt(op_id="ep_a2a")
    ep_direct_r0 = ep_plan.evaluated_transport_receipt(op_id="ep_a2a", source_ranks=(0,))
    ep_refilt_r0 = publish_evaluated_transport_receipt(ep_full, source_ranks=(0,))
    assert ep_refilt_r0["service_demands"]["pairs"] and ep_refilt_r0["service_demands"]["tx_ports"]
    assert ep_refilt_r0["total_wire_bytes"] == pytest.approx(ep_direct_r0["total_wire_bytes"], rel=1e-12)
    assert ep_refilt_r0["total_wire_bytes"] == pytest.approx(float(31 * 4096), rel=1e-12)
    # Even legacy mixed receipt without source_transfer_totals preserves pair-only channels.
    legacy_ep = dict(ep_full)
    legacy_ep.pop("source_transfer_totals", None)
    legacy_r0 = publish_evaluated_transport_receipt(legacy_ep, source_ranks=(0,))
    assert legacy_r0["total_wire_bytes"] == pytest.approx(float(31 * 4096), rel=1e-12)

    # Two distinct groups/executions from the same source rank count twice.
    two_exec = replace(ep_plan, groups=(plan_a.groups[0], plan_a.groups[0]))
    r0_one = plan_a.evaluated_transport_receipt(op_id="dup", source_ranks=(0,))
    r0_two_full = two_exec.evaluated_transport_receipt(op_id="dup")
    r0_two_refilt = publish_evaluated_transport_receipt(r0_two_full, source_ranks=(0,))
    assert r0_two_refilt["total_wire_bytes"] == pytest.approx(2.0 * float(r0_one["total_wire_bytes"]), rel=1e-12)


def test_physical_ceiling_vs_service_rate_separation_and_cann_algorithms() -> None:
    """Separate A5 UB 56 / A3 SIO 270 / A3 HCCS 196 physical ceilings from service rates; pred >= L*."""
    # 1. ascend_channels effective_uni_bw_gbps override never overwrites physical peak 56.0 GB/s.
    raw_a5_ovr = api.compose_case(
        "qwen3-32b",
        {
            "sku": "Ascend950DT_9582",
            "transfer_channels": {"d2d_intra_node": {"effective_uni_bw_gbps": 40.0}},
        },
        options={"tp": 4, "layers": 1},
    )
    parsed_a5_ovr = parse_case(raw_a5_ovr)
    ub_ovr_link = next(lk for lk in parsed_a5_ovr.machine.links if lk.channel == "d2d_intra_node")
    assert ub_ovr_link.capacity_bytes_per_ms == pytest.approx(40_000_000.0)
    assert ub_ovr_link.effective_peak_capacity_bytes_per_ms == pytest.approx(56_000_000.0)

    # 2. A5 UB W=4: zero 280 GB/s die injection, mesh algo, 56 GB/s physical vs 47.5*0.87 service, pred >= L*.
    raw_a5 = api.compose_case("qwen3-32b", "Ascend950DT_9582", options={"tp": 4, "layers": 1})
    parsed_a5 = parse_case(raw_a5)
    topo_a5 = Topology(parsed_a5.machine, parsed_a5.runtime.parallel)
    assert not any("ub_inj" in r.name for r in topo_a5.resources())
    ar_bytes = 64 * (1 << 20)
    plan_a5_ar = build_band_collective_plan(
        topo_a5, "allreduce", ((0, 1, 2, 3),), {r: 1.5 * ar_bytes for r in (0, 1, 2, 3)},
        {"group_axis": "tp", "api_bytes_per_rank": ar_bytes},
    )
    low_a5 = plan_a5_ar.groups[0].lowered
    assert low_a5.band.algorithm == "mesh"
    assert low_a5.die_injection_ceiling_bytes_per_ms is None
    rec_a5 = plan_a5_ar.evaluated_transport_receipt(op_id="a5_ar")
    assert not any("ub_inj" in k for k in rec_a5["resources"])
    pair_entry = next(iter(rec_a5["service_demands"]["pairs"].values()))
    assert pair_entry["physical_capacity_bytes_per_ms"] == pytest.approx(56_000_000.0)
    assert pair_entry["service_capacity_bytes_per_ms"] == pytest.approx(47_500_000.0 * 0.87)
    l_star_a5 = occurrence_transport_bound_ms(rec_a5)
    assert l_star_a5 is not None
    # Caller resource_rates never override receipt physical ceiling in peaks.py.
    l_star_with_override = occurrence_transport_bound_ms(
        rec_a5, resource_rates={k: 10_000_000.0 for k in rec_a5["resources"]},
    )
    assert l_star_with_override is not None
    assert l_star_with_override[0] == pytest.approx(l_star_a5[0], rel=1e-12)
    # Uncapped receipt entries never fall back to service_ms.
    uncapped_rec = {
        "resources": {"link:x": {"wire_bytes": 1000.0, "capacity_bytes_per_ms": 0.0, "service_ms": 9.9}},
        "total_wire_bytes": 1000.0,
    }
    assert occurrence_transport_bound_ms(uncapped_rec)[0] == 0.0
    pred_a5_ms = _simulate_plan_ms(topo_a5, plan_a5_ar)
    assert pred_a5_ms >= l_star_a5[0]
    assert rec_a5["service_bound_ms"] > rec_a5["bound_ms"]

    # 3. A3 SIO + HCCS_SW with sealed P18: no capacity overwrite, no cross-scope fallback, CANN algos & incast.
    raw_a3 = api.compose_case("qwen3-32b", "Ascend910_9362", options={"tp": 16, "layers": 1})
    parsed_a3 = parse_case(raw_a3)
    ptable_a3 = load_primitives("Ascend910_9362")
    topo_a3 = Topology(parsed_a3.machine, parsed_a3.runtime.parallel, primitive_table=ptable_a3)
    sio_link = next(lk for lk in topo_a3.links.values() if lk.channel == "d2d_intra_package")
    hccs_link = next(lk for lk in topo_a3.links.values() if lk.channel == "d2d_intra_node")
    assert sio_link.capacity_bytes_per_ms == pytest.approx(122_000_000.0)
    assert sio_link.effective_peak_capacity_bytes_per_ms == pytest.approx(270_000_000.0)
    assert hccs_link.effective_peak_capacity_bytes_per_ms == pytest.approx(196_000_000.0)
    assert topo_a3.single_peer_flow_cap_bytes_per_ms(hccs_link.name) is None

    # A3 SIO W=2 AllReduce: P18 applies to service rate only, physical stays 270 GB/s, HBM single-counted.
    low_sio_ar = lower_collective("allreduce", (0, 1), topo_a3, ar_bytes)
    assert low_sio_ar.local_hbm_bytes_per_rank == 0.0
    rec_sio_ar = low_sio_ar.evaluated_transport_receipt(op_id="sio_ar")
    sio_res = next(iter(rec_sio_ar["resources"].values()))
    assert sio_res["physical_capacity_bytes_per_ms"] == pytest.approx(270_000_000.0)
    assert sio_res["service_capacity_bytes_per_ms"] < 122_000_000.0
    low_sio_ag = lower_collective("allgather", (0, 1), topo_a3, ar_bytes)
    sio_ag_res = next(iter(low_sio_ag.evaluated_transport_receipt(op_id="sio_ag")["resources"].values()))
    assert sio_ag_res["physical_capacity_bytes_per_ms"] == pytest.approx(270_000_000.0)
    assert sio_ag_res["service_capacity_bytes_per_ms"] == pytest.approx(122_000_000.0)

    # A3 HCCS_SW CANN algos: W=4/8 AG -> hierarchical_2d, AR -> double_ring, A2A -> direct_mesh + incast.
    assert select_band("allgather", (0, 1, 2, 3), topo_a3, 1 << 20).algorithm == "hierarchical_2d"
    assert select_band("allgather", tuple(range(8)), topo_a3, 1 << 24).algorithm == "hierarchical_2d"
    assert select_band("allreduce", tuple(range(8)), topo_a3, 1 << 24).algorithm == "double_ring"
    assert select_band("alltoall", tuple(range(8)), topo_a3, 1 << 24).algorithm == "direct_mesh"

    hccs_a2a_rates = []
    for w in (4, 8, 16):
        grp = tuple(range(w))
        low_a2a = lower_collective("alltoall", grp, topo_a3, 16 * (1 << 20))
        rec_a2a = low_a2a.evaluated_transport_receipt(op_id=f"a2a_{w}")
        hccs_entries = [e for e in rec_a2a["resources"].values() if e["channel"] == "d2d_intra_node"]
        assert hccs_entries
        assert all(e["physical_capacity_bytes_per_ms"] == pytest.approx(196_000_000.0) for e in hccs_entries)
        hccs_a2a_rates.append(float(hccs_entries[0]["service_capacity_bytes_per_ms"]))
    assert hccs_a2a_rates[0] > hccs_a2a_rates[1] > hccs_a2a_rates[2]

    # A3 HCCS_SW single-peer P2P enforces 84 GB/s SDMA cap while physical ceiling stays 196 GB/s.
    low_p2p = lower_directed_transfers("p2p", (0, 2), topo_a3, ((0, 2, 16 * (1 << 20)),))
    rec_p2p = low_p2p.evaluated_transport_receipt(op_id="hccs_p2p")
    p2p_entry = next(iter(rec_p2p["resources"].values()))
    assert p2p_entry["physical_capacity_bytes_per_ms"] == pytest.approx(196_000_000.0)
    assert p2p_entry["service_capacity_bytes_per_ms"] == pytest.approx(84_000_000.0)
    step_b = step_transport_bound_ms(
        (type("Row", (), {"occurrence": type("O", (), {"replica": 0, "stage": 0, "rank": 0, "op_id": "p"})(), "predecessors": (), "transport_obligations": rec_p2p})(),),
        resource_rates={k: 10_000_000.0 for k in rec_p2p["resources"]},
    )
    assert step_b["bound_ms"] == pytest.approx(rec_p2p["bound_ms"], rel=1e-12)


def test_single_startup_publisher_and_stars_table_absent_defaults() -> None:
    """Startup is strictly single-publisher across table-present/matched, unmatched, and table-absent."""
    raw_a3 = api.compose_case("qwen3-32b", "Ascend910_9362", options={"tp": 8, "layers": 1})
    parsed_a3 = parse_case(raw_a3)
    ptable_a3 = load_primitives("Ascend910_9362")
    topo_with_pt = Topology(parsed_a3.machine, parsed_a3.runtime.parallel, primitive_table=ptable_a3)
    topo_no_pt = Topology(parsed_a3.machine, parsed_a3.runtime.parallel)

    # 1. Table-present & P18 matched: never leaks larger band.startup_us via max(base, matched).
    p18_stub_band = type("Band", (), {"p50": 15_000.0})()
    p18_stub_cell = type(
        "Cell", (), {
            "parameters": {"measured_scope": "package", "measured_collective": "all_reduce", "measured_world_size": 2},
            "metrics": {"startup_blocked_ns": p18_stub_band, "startup_ns": p18_stub_band},
        },
    )()
    p18_stub_table = type("Tbl", (), {"cell": lambda self, pid: p18_stub_cell if pid == "P18_hccl_collective_band" else None})()
    topo_p18_matched = Topology(parsed_a3.machine, parsed_a3.runtime.parallel, primitive_table=p18_stub_table)
    large_base_band = CollectiveBandSpec(
        "allreduce", "default", "package", 2, 2, "*", 0, None,
        "halving_doubling", "sio_large", "collective", 999.0, 4096, 4096, 65536, "test_base",
    )
    matched_p18 = topo_p18_matched.p18_matched_startup_us("allreduce", (0, 1), stack="graph")
    assert matched_p18 == pytest.approx(15.0)
    low_matched = lower_collective("allreduce", (0, 1), topo_p18_matched, 4096, stack="graph", band_override=large_base_band)
    assert low_matched.collective_startup_us == pytest.approx(15.0)
    assert low_matched.uses_calibrated_startup is True

    # 2. Table-present & unmatched (device-step): helper excludes eager host sync; caller adds it for eager only.
    ds_graph = topo_with_pt.collective_device_step_us("allgather", tuple(range(8)), alpha_us=2.5, stack="graph")
    ds_eager = topo_with_pt.collective_device_step_us("allgather", tuple(range(8)), alpha_us=2.5, stack="eager")
    assert ds_graph == pytest.approx(ds_eager) and ds_graph > 0.0
    low_unmatched_graph = lower_collective("allgather", tuple(range(8)), topo_with_pt, 4096, stack="graph")
    low_unmatched_eager = lower_collective("allgather", tuple(range(8)), topo_with_pt, 4096, stack="eager")
    assert low_unmatched_eager.collective_startup_us > low_unmatched_graph.collective_startup_us

    # 3. Table-absent: exclusive declared STARS defaults from ascend.json (zero phase double-count).
    low_a3_sio = lower_collective("allreduce", (0, 1), topo_no_pt, 4096)
    assert low_a3_sio.collective_startup_us == pytest.approx(12.0)
    assert low_a3_sio.uses_calibrated_startup is True
    low_a3_hccs_ar = lower_collective("allreduce", tuple(range(8)), topo_no_pt, 1 << 22)
    low_a3_hccs_ag = lower_collective("allgather", tuple(range(8)), topo_no_pt, 1 << 22)
    assert low_a3_hccs_ar.collective_startup_us == pytest.approx(21.5)
    assert low_a3_hccs_ag.collective_startup_us == pytest.approx(23.0)
    assert all(ph.startup_us == 0.0 for ph in low_a3_hccs_ar.phases)

    raw_a5 = api.compose_case("qwen3-32b", "Ascend950DT_9582", options={"tp": 4, "layers": 1})
    parsed_a5 = parse_case(raw_a5)
    topo_a5_no_pt = Topology(parsed_a5.machine, parsed_a5.runtime.parallel)
    assert lower_collective("allreduce", (0, 1), topo_a5_no_pt, 4096).collective_startup_us == pytest.approx(10.5)
    assert lower_collective("allreduce", (0, 1, 2, 3), topo_a5_no_pt, 4096).collective_startup_us == pytest.approx(14.5)
    assert lower_directed_transfers("p2p", (0, 1), topo_a5_no_pt, ((0, 1, 4096),)).collective_startup_us == pytest.approx(9.5)


def test_reshard_physical_owner_permutation_and_skewed_circulant_alltoallv() -> None:
    """R3 #1 physical owner identity in lower_reshard_action & R3 #6 skewed circulant alltoallv (524,288 B vs 1,048,576 B)."""
    raw_a5 = api.compose_case("qwen3-32b", "Ascend950DT_9582", options={"tp": 4, "layers": 1})
    parsed_a5 = parse_case(raw_a5)
    topo_a5 = Topology(parsed_a5.machine, parsed_a5.runtime.parallel)

    # R3 #1: physical owner rank identity under permuted actual_group=(1, 0).
    swap_act = ReshardAction(
        "alltoallv", "tp", 2, 2, True, "owner_perm",
        op_id="perm", group_ranks=(0, 1),
        directed_peer_bytes=((0, 1, 2), (1, 0, 2)),
        local_copy_bytes=(10, 20),
    )
    low_swap = lower_reshard_action(swap_act, (1, 0), topo_a5, dtype="bf16")
    edges = {(t.source, t.destination): t.payload_bytes for ph in low_swap.phases for t in ph.transfers}
    assert edges == {(0, 1): 2.0, (1, 0): 2.0}
    assert low_swap.total_payload_bytes == pytest.approx(4.0)
    assert dict(low_swap.self_copy_bytes_by_rank) == {0: 10.0, 1: 20.0}

    # R3 #6: alltoallv aliases fail closed without explicit peer matrix (never uniform alltoall).
    for alias in ("alltoallv", "all_to_all_v", "hcclAlltoAllV"):
        with pytest.raises(ModelingError, match="pairwise_collective_alltoallv_requires_explicit_peer_matrix"):
            build_band_collective_plan(
                topo_a5, alias, ((0, 1),), {0: 524_288.0, 1: 524_288.0}, {"group_axis": "tp"},
            )

    # R3 #6: skew_circulant (196608, 65536) fp32 -> 786,432 B local + 262,144 B remote/rank = 524,288 B total wire (NOT 1,048,576 B).
    local_b = 196_608 * 4
    remote_b = 65_536 * 4
    peer_circ = PeerTraffic.from_mapping({"kind": "matrix", "payload_bytes": [[0, remote_b], [remote_b, 0]]}, 2)
    plan_a2av = build_band_collective_plan(
        topo_a5, "all_to_all_v", ((0, 1),), {0: float(remote_b), 1: float(remote_b)},
        {"group_axis": "tp", "local_copy_bytes": (local_b, local_b)},
        peer=peer_circ, dtype="fp32",
    )
    assert plan_a2av.family == "alltoallv"
    rec_a2av = plan_a2av.evaluated_transport_receipt(op_id="skew_circ")
    assert rec_a2av["total_wire_bytes"] == pytest.approx(524_288.0)
    assert rec_a2av["total_wire_bytes"] < 1_048_576.0
    assert dict(plan_a2av.groups[0].lowered.self_copy_bytes_by_rank) == {0: float(local_b), 1: float(local_b)}
    l_star_a2av = occurrence_transport_bound_ms(rec_a2av)
    assert l_star_a2av is not None
    assert _simulate_plan_ms(topo_a5, plan_a2av) >= l_star_a2av[0]



@pytest.mark.parametrize("width", [64, 128])
def test_wide_alltoallv_lowering_reuses_physical_hops(width):
    group = tuple(range(width))
    payload = 256 * 1024**2
    link = Link("mesh", 18_200_000, group, semantics="per_pair", scope="node")
    machine = Hardware(
        name="wide_mesh", dies=tuple(_synthetic_die(rank, node=0, package=rank) for rank in group),
        links=(link,), ranks_per_node=width, dies_per_package=1,
    )
    topo = Topology(machine, ParallelSpec(tp=width, ep=width))
    band = CollectiveBandSpec(
        "alltoallv", "default", "node", 2, width, "*", 0, None,
        "direct_mesh", "fabric_large", "collective", 0.0, 4096, 4096, 65536, "test_mesh",
    )
    peer_bytes = payload // width
    matrix = tuple((peer_bytes,) * width for _ in group)
    lowered = lower_collective("alltoallv", group, topo, payload, peer_matrix=matrix, band_override=band)
    assert lowered.total_wire_bytes == width * (width - 1) * peer_bytes
    assert len(lowered.phases) == 1
    assert len(lowered.phases[0].transfers) == width * (width - 1)
    assert lowered.physical_link_floor_us == pytest.approx(peer_bytes / 18_200)
    assert topo.lowered_hop("mesh", 0, 1) is topo.lowered_hop("mesh", 0, 1)


def test_ep_runtime_buffer_and_folded_credit_conserve_wire_work():
    reference = _dual_rail_switch_topology()
    runtime = RuntimeEnvSemantics(parse_cann_version("9.3"), hccl_buffsize_mib=2, hccl_buffsize_ep_mib=1)
    topo = Topology(reference.machine, reference.parallel, runtime_env=runtime)
    band = CollectiveBandSpec(
        "allreduce", "default", "node", 2, 2, "*", 0, None,
        "ring", "fabric_large", "collective", 0.0, 4096, 4096, 65536, "test_credit",
    )
    group = (0, 1)
    lowered = lower_collective("allreduce", group, topo, 64 * 1024**2, band_override=band, group_axis="ep")
    assert lowered.buffsize_bytes == 1024**2
    engine = Engine(topo.resources())
    ready = engine.submit("ready")
    done = submit_lowered_collective(engine, "collective", lowered, dict.fromkeys(group, ready))
    engine.advance()
    assert min(event.time for event in done.values()) * 1000 >= lowered.physical_link_floor_us
