# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for directed occurrence resource bounds, dual_cert, and zero pred < l*."""
from __future__ import annotations

from dataclasses import replace
import pickle
from types import SimpleNamespace

import pytest

from _support.axes import DUAL_DIE_SKU
from mindie_agent.sim import api
from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.prediction.collectives.band_plan import (
    EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
    build_band_collective_plan_from_reshard,
    publish_evaluated_transport_receipt,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import (
    analyze_operator_row,
    extract_hardware_peaks,
    occurrence_transport_bound_ms,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.execution import runner as runner_mod
from mindie_agent.sim.prediction.execution.operator_replay import operator_costs
from mindie_agent.sim.prediction.program.primitive_lowering import (
    SORT_BLOCK_ELEMS,
    UB_BLOCK_BYTES,
    lower_primitive,
    plan_sort32_mrgsort4,
)
from mindie_agent.sim.prediction.execution.submission import (
    StarsDescriptorQueue,
    p15_first_issue_ms,
    p15_issue_interval_ms,
    resolve_stars_launch_eligibility,
)
from mindie_agent.sim.prediction.frontend.ports import project_directed_transport_obligations
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json
from mindie_agent.sim.schema.step import (
    OpOccurrence,
    OperatorSequenceRow,
    StepEvaluation,
    StepRequest,
    validate_dual_track_bound_chains,
)
from mindie_agent.sim.prediction import spine as spine_mod
from mindie_agent.sim.prediction.spine import resolve_step_transport_obligations
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.rewrite import dual_cert as dc
from mindie_agent.sim.rewrite.verify import SoundnessInversionError, verify_occurrence_transport_bounds
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import StarsSpec
from mindie_agent.sim.schema.hardware import Device, Hardware, Link
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord
from mindie_agent.sim.schema.subgraphs import SemanticRegion

pytestmark = pytest.mark.tier0

MIB = 1 << 20
BYTES_17_6_MB = 17_600_000
A5_INTRA_PAIR_BPMS = 56_000_000.0
A5_INTER_PORT_BPMS = 50_000_000.0
TP4_INTRA_PEERS = 3
TP4_PRED_MS = 0.167
COMBINE_PRED_MS = 0.221
COMBINE_BYTES = 16_200_000
RAIL_CAP_BPMS = float(100 * MIB)
PORT_CAP_BPMS = float(10 * MIB)
SWITCH_CAP_BPMS = float(20 * MIB)
NS_PER_MS = 1_000_000
HALF_NS_BELOW_ONE_MS = 0.9999995
UNIT_SWITCH_CAP_BPMS = float(MIB)
SHARED_SW_TWO_TP_MS = 2.0
THREE_RANK_SWITCH_COUNT = 3
THREE_RANK_SWITCH_CAP_BPMS = 1.5 * float(MIB)
CROSS_NODE_CLUSTER_DP = 64
CROSS_NODE_CLUSTER_DEVICES = 128
CROSS_NODE_RANKS = (0, 64)
CROSS_NODE_REVERSED_RANKS = (64, 0)
INTER_NODE_PORT_BPMS = 25_000_000.0
US_PER_MS = 1000.0
BOUND_REL_TOL = 0.02
A5_CASE_SKU = "950dt"
A5_PRIM_SKU = "Ascend950DT_9582"


def _die(rank: int, *, node: int = 0, package: int = 0) -> Device:
    return Device(
        rank=rank, compute_units=32, memory_bytes=64 << 30,
        rates=(("hbm", 1.6e12), ("vector", 1.0e14), ("mte2", 1.6e12), ("mte3", 1.6e12)),
        compute_peaks=(("bf16", 1.0e15), ("fp16", 1.0e15)), node=node, package=package,
    )


def _cert_ns(program, dag) -> int:
    cert, _ = dc.solve_dual_lower_bound(program, dag)
    assert dc.check_optimality_certificate(program, dag, cert)
    return cert.l_star_lean_ns


def _make_two_rail_machine() -> Hardware:
    dies = tuple(_die(r, node=r, package=r) for r in (0, 1))
    links = (
        Link(name="rail0", capacity_bytes_per_ms=RAIL_CAP_BPMS, members=(0, 1), semantics="per_port", scope="cross_node", channel="rail0", rail_id=0),
        Link(name="rail1", capacity_bytes_per_ms=RAIL_CAP_BPMS, members=(0, 1), semantics="per_port", scope="cross_node", channel="rail1", rail_id=1),
    )
    return Hardware(name="two_rail", dies=dies, links=links, dies_per_package=1, ranks_per_node=1)


def _make_port_switch_machine(*, n_ranks: int = 4, sw_cap: float | None = SWITCH_CAP_BPMS) -> Hardware:
    dies = tuple(_die(r, node=r, package=r) for r in range(n_ranks))
    links = (
        Link(
            name="fabric_sw", capacity_bytes_per_ms=PORT_CAP_BPMS, members=tuple(range(n_ranks)),
            semantics="per_port", scope="cross_node", channel="fabric_sw",
            switch_capacity_bytes_per_ms=sw_cap, switch_id="sw0" if sw_cap is not None else "",
        ),
    )
    return Hardware(name="port_sw", dies=dies, links=links, dies_per_package=1, ranks_per_node=1)


def _minimal_case(hw: Hardware, parallel: ParallelSpec):
    return SimpleNamespace(
        machine=hw,
        runtime=SimpleNamespace(parallel=parallel, matrix_compute_policy="auto", kernels={}, metadata=()),
        model=SimpleNamespace(compute_dtype="bf16", layer_plans=()),
    )


def test_mixed_tp4_intra_and_ep32_inter_peaks_and_17_6mb_bound() -> None:
    """dp8, tp4, ep32, rpn=8 never collapses intra TP=4 UB to 50 GB/s; 17.6 MB l* ~ 104.8 us <= 167 us."""
    case = parse_case(api.compose_case("kimi-k3.1", A5_CASE_SKU, options={"layers": 2, "dp": 8, "tp": 4, "ep": 32, "pp": 1}))
    peaks = extract_hardware_peaks(case)
    assert peaks["link_peak_bytes_per_s"] > A5_INTER_PORT_BPMS * 1000.0
    assert peaks["intra_package_link_bytes_per_s"] > peaks["inter_package_link_bytes_per_s"]

    op_tp4 = comm_op(
        op_id="s0.l0.linear_reduce.reduce_scatter", deps=(), stage=0, layer=0, requests=("r0",),
        family="reduce_scatter", phase="prefill", recipe="ring_reduce_scatter",
        link_bytes=float(BYTES_17_6_MB), shape=(0,), metadata=(("group_axis", "tp"), ("comm_group_size", 4)),
    )
    bound_tp4 = occurrence_transport_bound_ms(None, parsed=case, op=op_tp4, replica=0)
    assert bound_tp4 is not None
    expected_tp4_ms = BYTES_17_6_MB / (TP4_INTRA_PEERS * A5_INTRA_PAIR_BPMS)
    assert bound_tp4[0] == pytest.approx(expected_tp4_ms, rel=BOUND_REL_TOL)
    assert bound_tp4[0] <= TP4_PRED_MS

    analyzed_tp4 = analyze_operator_row(
        {"operator": op_tp4.to_dict(), "duration_ms": TP4_PRED_MS, "occurrences": 1, "replica": 0}, case, peaks=peaks,
    )
    assert analyzed_tp4["t_link_ideal_ms"] == pytest.approx(expected_tp4_ms, rel=BOUND_REL_TOL)
    assert analyzed_tp4["t_link_ideal_ms"] <= TP4_PRED_MS

    # Inter-node EP=32 CombineV3 with joint_native_service=True routes 7/31 intra + 24/31 inter.
    op_comb = comm_op(
        op_id="s0.l1.combine", deps=(), stage=0, layer=1, requests=("r0",),
        family="mc2_protocol", phase="decode", recipe="ascend_a5_mc2",
        link_bytes=float(COMBINE_BYTES), shape=(0,),
        metadata=(("group_axis", "ep"), ("comm_group_size", 32), ("mc2_phase", "combine")),
    )
    analyzed_comb = analyze_operator_row(
        {"operator": op_comb.to_dict(), "duration_ms": COMBINE_PRED_MS, "occurrences": 1, "replica": 0, "joint_native_service": True},
        case, peaks=peaks,
    )
    assert analyzed_comb["t_link_ideal_ms"] < COMBINE_BYTES / A5_INTER_PORT_BPMS

    # Spine obligation propagation and StepEvaluation pickle round-trip.
    obs_by_occ, reshard_by_occ = resolve_step_transport_obligations(case, {0: (op_tp4, op_comb)}, {})
    occ_tp4 = OpOccurrence(0, 0, 0, op_tp4.op_id)
    occ_comb = OpOccurrence(0, 0, 0, op_comb.op_id)
    assert occ_tp4 in obs_by_occ and occ_comb in obs_by_occ and occ_tp4 in reshard_by_occ
    tp4_receipt = obs_by_occ[occ_tp4]
    assert tp4_receipt["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
    assert tp4_receipt["groups"] == [[0, 1, 2, 3]] and tp4_receipt["invocation_id"]
    step_eval = StepEvaluation(
        graph_id="g0",
        request=StepRequest(phase="prefill", tokens=16, context=0, sequences=1, scope="body"),
        tier="mainline",
        span_ms=TP4_PRED_MS + COMBINE_PRED_MS,
        operators=(
            OperatorSequenceRow(
                occ_tp4, 0, op_tp4.family, "ring_reduce_scatter", (), "main", (), "bf16", (),
                0.0, 0.0, TP4_PRED_MS, op_spec=op_tp4,
                transport_obligations=freeze_json(tp4_receipt),  # type: ignore[arg-type]
                reshard_action=reshard_by_occ[occ_tp4], transport_bound_ms=bound_tp4[0],
            ),
        ),
        pipelines=(),
        effective_case=case,
        transport_obligations=freeze_json({"r0:" + op_tp4.op_id: tp4_receipt}),  # type: ignore[arg-type]
    )
    restored = pickle.loads(pickle.dumps(step_eval))
    assert "r0:" + op_tp4.op_id in restored.transport_obligations
    assert restored.operators[0].transport_bound_ms == pytest.approx(bound_tp4[0])
    verify_occurrence_transport_bounds(restored)


def test_two_rail_separation_never_overbounds_and_dep_path_max() -> None:
    """2 concurrent rails yield max(b0/c0, b1/c1) = 1.0 ms (never total/max = 2.0 ms); dep chain = 2.0 ms."""
    hw = _make_two_rail_machine()
    par = ParallelSpec(tp=2, dp=1, ep=1, pp=1)
    topo = Topology(hw, par)
    pt = load_primitives(A5_PRIM_SKU)

    act0 = ReshardAction("alltoallv", "tp", 2, 100 * MIB, True, "r0", op_id="comm_r0", group_ranks=(0, 1), directed_peer_bytes=((0, 1, 100 * MIB),), transport_rail_id=0)
    act1 = ReshardAction("alltoallv", "tp", 2, 100 * MIB, True, "r1", op_id="comm_r1", group_ranks=(0, 1), directed_peer_bytes=((0, 1, 100 * MIB),), transport_rail_id=1)
    plan0 = build_band_collective_plan_from_reshard(topo, act0)
    plan1 = build_band_collective_plan_from_reshard(topo, act1)
    assert plan0 is not None and plan1 is not None
    obs0, obs1 = plan0.directed_obligations(), plan1.directed_obligations()
    b0, b1 = occurrence_transport_bound_ms(obs0), occurrence_transport_bound_ms(obs1)
    assert b0 is not None and b1 is not None and b0[0] == pytest.approx(1.0) and b1[0] == pytest.approx(1.0)

    # Parallel independent rows across 2 rails: additive = 1.0 ms, dep = 1.0 ms (never 2.0 ms!).
    occ0, occ1 = OpOccurrence(0, 0, 0, "comm_r0"), OpOccurrence(0, 0, 0, "comm_r1")
    row0 = OperatorSequenceRow(occ0, 0, "alltoallv", "direct", (), "main", (), "bf16", (), 0.0, 0.0, 1.0, transport_obligations=freeze_json(obs0), reshard_action=act0, transport_bound_ms=b0[0])  # type: ignore[arg-type]
    row1_par = OperatorSequenceRow(occ1, 1, "alltoallv", "direct", (), "main", (), "bf16", (), 0.0, 0.0, 1.0, transport_obligations=freeze_json(obs1), reshard_action=act1, transport_bound_ms=b1[0])  # type: ignore[arg-type]
    par_bound = step_transport_bound_ms((row0, row1_par))
    assert par_bound["additive_resource_ms"] == pytest.approx(1.0)
    assert par_bound["dep_path_ms"] == pytest.approx(1.0) and par_bound["bound_ms"] == pytest.approx(1.0)

    # Dependent chain (comm_r0 -> comm_r1): additive = 1.0 ms, dep_path = 2.0 ms, max = 2.0 ms!
    row1_dep = replace(row1_par, predecessors=(occ0,), ready_ms=1.0, start_ms=1.0, end_ms=2.0)
    dep_bound = step_transport_bound_ms((row0, row1_dep))
    assert dep_bound["additive_resource_ms"] == pytest.approx(1.0)
    assert dep_bound["dep_path_ms"] == pytest.approx(2.0) and dep_bound["bound_ms"] == pytest.approx(2.0)

    # Dual cert over parallel 2-rail ops: L_global == L_cur == ~1.0 ms (never 2.0 ms!).
    op0 = comm_op(op_id="comm_r0", deps=(), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="direct", link_bytes=float(100 * MIB), shape=(0,), metadata=(("group_axis", "tp"), ("transport_rail_id", 0)))
    op1 = comm_op(op_id="comm_r1", deps=(), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="direct", link_bytes=float(100 * MIB), shape=(0,), metadata=(("group_axis", "tp"), ("transport_rail_id", 1)))
    reg = SemanticRegion("reg_2r", "moe_block", "mlp", "target", 0, 0, ("comm_r0", "comm_r1"), (), ("comm_r1",), irreducible_reshards=(act0, act1))
    scen = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(op0, op1)),), semantic_regions=(reg,))
    gp, gd, _ = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt)
    lg, lc = _cert_ns(gp, gd), _cert_ns(cp, cd)
    assert 0 < lg <= lc <= NS_PER_MS and lg == pytest.approx(NS_PER_MS, rel=BOUND_REL_TOL)


def test_asymmetric_alltoallv_rx_port_and_switch_bottlenecks() -> None:
    """Asymmetric AllToAllV incast binds hot RX port (3 ms); symmetric burst binds shared switch (2 ms)."""
    hw = _make_port_switch_machine(n_ranks=4, sw_cap=SWITCH_CAP_BPMS)
    par = ParallelSpec(tp=4, dp=1, ep=4, pp=1)
    topo = Topology(hw, par)
    pt = load_primitives(A5_PRIM_SKU)

    # 3 senders -> rank 0 (10 MiB each): TX port = 1 ms, switch = 1.5 ms, rank-0 RX port = 30/10 = 3.0 ms!
    asym_edges = ((1, 0, 10 * MIB), (2, 0, 10 * MIB), (3, 0, 10 * MIB))
    act_asym = ReshardAction("alltoallv", "ep", 4, 0, True, "asym_incast", op_id="asym_ep", group_ranks=(0, 1, 2, 3), directed_peer_bytes=asym_edges)
    plan_asym = build_band_collective_plan_from_reshard(topo, act_asym)
    assert plan_asym is not None
    ob_asym = occurrence_transport_bound_ms(plan_asym.directed_obligations())
    assert ob_asym is not None and ob_asym[0] == pytest.approx(3.0) and ob_asym[2] is not None and "rx:port0" in ob_asym[2]

    op_asym = comm_op(op_id="asym_ep", deps=(), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="expert_dispatch", link_bytes=0.0, shape=(0,), metadata=(("group_axis", "ep"), ("comm_group_size", 4)))
    reg_asym = SemanticRegion("reg_a", "moe_block", "mlp", "target", 0, 0, ("asym_ep",), (), ("asym_ep",), irreducible_reshards=(act_asym,))
    scen_asym = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(op_asym,)),), semantic_regions=(reg_asym,))
    gp, gd, _ = dc.build_global_pre_lowering_inputs(scen_asym, primitive_table=pt)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen_asym, primitive_table=pt)
    lg, lc = _cert_ns(gp, gd), _cert_ns(cp, cd)
    assert 0 < lg <= lc and lg == pytest.approx(3 * NS_PER_MS, rel=BOUND_REL_TOL)

    # Switch bottleneck: 4 ranks send 10 MiB ring -> each port 1 ms, switch 40/20 = 2.0 ms!
    sw_edges = ((0, 1, 10 * MIB), (1, 2, 10 * MIB), (2, 3, 10 * MIB), (3, 0, 10 * MIB))
    act_sw = ReshardAction("alltoallv", "ep", 4, 10 * MIB, True, "sw_ring", op_id="sw_ep", group_ranks=(0, 1, 2, 3), directed_peer_bytes=sw_edges)
    plan_sw = build_band_collective_plan_from_reshard(topo, act_sw)
    assert plan_sw is not None
    ob_sw = occurrence_transport_bound_ms(plan_sw.directed_obligations())
    assert ob_sw is not None and ob_sw[0] == pytest.approx(2.0) and ob_sw[2] is not None and "switch" in ob_sw[2]

    op_sw = comm_op(op_id="sw_ep", deps=(), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="expert_dispatch", link_bytes=float(10 * MIB), shape=(0,), metadata=(("group_axis", "ep"), ("comm_group_size", 4)))
    reg_sw = SemanticRegion("reg_sw", "moe_block", "mlp", "target", 0, 0, ("sw_ep",), (), ("sw_ep",), irreducible_reshards=(act_sw,))
    scen_sw = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(op_sw,)),), semantic_regions=(reg_sw,))
    gp_sw, gd_sw, _ = dc.build_global_pre_lowering_inputs(scen_sw, primitive_table=pt)
    assert _cert_ns(gp_sw, gd_sw) == pytest.approx(2 * NS_PER_MS, rel=BOUND_REL_TOL)


def test_zero_send_and_mc2_dispatch_combine_1x_billing() -> None:
    """Zero-send charges 0; MC2 protocol+transport shadow, cross-replica cohorts, and MegaMoE bill 1x."""
    hw = _make_port_switch_machine(n_ranks=2, sw_cap=None)
    par = ParallelSpec(tp=1, dp=2, ep=2, pp=1)
    topo = Topology(hw, par)
    pt = load_primitives(A5_PRIM_SKU)

    work = vector_op(op_id="w0", deps=(), stage=0, layer=0, requests=("r0",), elements=1024, ops_per_element=2.0, dtype="bf16", family="rmsnorm", phase="decode", recipe="rmsnorm")
    zero_op = comm_op(op_id="zero_ep", deps=("w0",), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="expert_dispatch", link_bytes=0.0, shape=(0,), metadata=(("group_axis", "ep"), ("comm_group_size", 2)))
    zero_act = ReshardAction("alltoallv", "ep", 2, 0, False, "zero_send", op_id="zero_ep", group_ranks=(0, 1))
    proj_zero = project_directed_transport_obligations((zero_op,), topology=topo, replica=0)
    if zero_op.op_id in proj_zero and proj_zero[zero_op.op_id].get("obligations") is not None:
        zb = occurrence_transport_bound_ms(proj_zero[zero_op.op_id])
        assert zb is not None and zb[0] == 0.0

    # MC2 1x billing: mc2_protocol + duplicate mc2_transport on same (replica, layer, mc2_phase) bills once.
    mc2_proto = replace(
        comm_op(op_id="l0.mc2_dispatch", deps=("w0",), stage=0, layer=0, requests=("r0",), family="mc2_protocol", phase="decode", recipe="ascend_a5_mc2", link_bytes=float(10 * MIB), shape=(5120, 2048), metadata=(("group_axis", "ep"), ("comm_group_size", 2), ("mc2_phase", "dispatch"), ("remote_fraction", 0.5))),
        dtype="bf16",
    )
    mc2_dup = replace(
        comm_op(op_id="l0.mc2_dispatch_shadow", deps=("l0.mc2_dispatch",), stage=0, layer=0, requests=("r0",), family="mc2_transport", phase="decode", recipe="ascend_a5_mc2", link_bytes=float(10 * MIB), shape=(5120, 2048), metadata=(("group_axis", "ep"), ("comm_group_size", 2), ("mc2_phase", "dispatch"), ("remote_fraction", 0.5))),
        dtype="bf16",
    )
    scen_1x = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(work, mc2_proto)), SimpleNamespace(replica=1, ops=(work, mc2_proto))), semantic_regions=())
    scen_dup = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(work, mc2_proto, mc2_dup)), SimpleNamespace(replica=1, ops=(work, mc2_proto, mc2_dup))), semantic_regions=())
    gp1, gd1, _ = dc.build_global_pre_lowering_inputs(scen_1x, primitive_table=pt)
    cp1, cd1, _ = dc.build_dual_inputs_from_scenario(scen_1x, primitive_table=pt)
    gp2, gd2, _ = dc.build_global_pre_lowering_inputs(scen_dup, primitive_table=pt)
    cp2, cd2, _ = dc.build_dual_inputs_from_scenario(scen_dup, primitive_table=pt)
    lg1, lc1 = _cert_ns(gp1, gd1), _cert_ns(cp1, cd1)
    lg2, lc2 = _cert_ns(gp2, gd2), _cert_ns(cp2, cd2)
    assert 0 < lg1 <= lc1 and lg1 == pytest.approx(NS_PER_MS, rel=BOUND_REL_TOL)
    assert lg2 == lg1 and lc2 == lc1

    # Fused MegaMoE dispatch+combine bills 1x across both phases.
    mega_op = comm_op(op_id="l0.megamoe", deps=("w0",), stage=0, layer=0, requests=("r0",), family="grouped_gemm", phase="decode", recipe="megamoe", link_bytes=0.0, shape=(0,), metadata=(("group_axis", "ep"), ("megamoe_geometry", {"dispatch_link_bytes": float(5 * MIB), "combine_link_bytes": float(5 * MIB), "group_axis": "ep"})))
    scen_mega = SimpleNamespace(case=_minimal_case(hw, par), machine=hw, atomic_ops=(SimpleNamespace(replica=0, ops=(work, mega_op)), SimpleNamespace(replica=1, ops=(work, mega_op))), semantic_regions=())
    gpm, gdm, _ = dc.build_global_pre_lowering_inputs(scen_mega, primitive_table=pt)
    cpm, cdm, _ = dc.build_dual_inputs_from_scenario(scen_mega, primitive_table=pt)
    lgm, lcm = _cert_ns(gpm, gdm), _cert_ns(cpm, cdm)
    assert 0 < lgm <= lcm and lgm == pytest.approx(NS_PER_MS, rel=BOUND_REL_TOL)
    assert zero_act.directional_bytes_per_rank == 0


def test_canonical_dual_track_bound_chains_and_pred_ge_l_star_enforcement() -> None:
    """Enforce both canonical dual-track chains (incl. fusion breakthrough) and zero pred < l*."""
    attrs_80 = (EngineeringAttributionRecord("r0", "new_op", 80),)
    # Astra CX: l_cur_ship=90 > u_fused=40 is VALID (fusion breakthrough = 50)!
    breakthrough = DualTrackBoundSummary(120, 20, 90, 35, 110, 40, attributions=attrs_80)
    assert breakthrough.fusion_breakthrough_ns == 50
    assert validate_dual_track_bound_chains(breakthrough, require_positive_global=True) is True

    zero_global = DualTrackBoundSummary(120, 0, 90, 35, 110, 40, attributions=attrs_80)
    with pytest.raises(ModelingError, match="dual_track_global_bound_nonpositive"):
        validate_dual_track_bound_chains(zero_global, require_positive_global=True)

    with pytest.raises(ModelingError, match="dual_track_left_chain_violated"):
        DualTrackBoundSummary(100, 20, 105, 30, 100, 50, attributions=(EngineeringAttributionRecord("r0", "new_op", 50),))
    with pytest.raises(ModelingError, match="dual_track_right_chain_violated"):
        DualTrackBoundSummary(120, 20, 90, 55, 110, 40, attributions=attrs_80)

    # verify_occurrence_transport_bounds catches pred < l* immediately.
    req = StepRequest(phase="prefill", tokens=16, context=0, sequences=1, scope="body")
    occ = OpOccurrence(0, 0, 0, "bad_comm")
    bad_row = OperatorSequenceRow(occ, 0, "reduce_scatter", "ring", (), "main", (), "bf16", (), 0.0, 0.0, TP4_PRED_MS, transport_bound_ms=0.352)
    bad_step = StepEvaluation("g_bad", req, "mainline", 1.0, (bad_row,), (), transport_obligations=FrozenJsonMapping())
    with pytest.raises(SoundnessInversionError, match="SOUNDNESS_BUG_OCCURRENCE_PRED_BELOW_LOWER_BOUND"):
        verify_occurrence_transport_bounds(bad_step)

    good_row = replace(bad_row, transport_bound_ms=0.1235)
    good_step = StepEvaluation("g_ok", req, "mainline", TP4_PRED_MS, (good_row,), (), transport_obligations=FrozenJsonMapping())
    verify_occurrence_transport_bounds(good_step)


def test_disjoint_tp_groups_sum_shared_switch_and_preserve_transfer_wire_bytes() -> None:
    """Two separate TP groups executing 'x' preserve groups, bill 1 MiB wire each, and sum to 2 ms on sw0."""
    assert not hasattr(runner_mod, "_serialize_transport_obligation")
    assert not hasattr(spine_mod, "_serialize_projected_obligation")

    hw = _make_port_switch_machine(n_ranks=4, sw_cap=UNIT_SWITCH_CAP_BPMS)
    par = ParallelSpec(dp=2, tp=2, ep=1, pp=1)
    topo = Topology(hw, par)
    pt = load_primitives(A5_PRIM_SKU)

    rows: list[OperatorSequenceRow] = []
    actions: list[ReshardAction] = []
    for rep, (a, b) in enumerate(((0, 1), (2, 3))):
        act = ReshardAction(
            "alltoallv", "tp", 2, MIB, True, "exchange",
            op_id="x", group_ranks=(a, b), directed_peer_bytes=((a, b, MIB),),
        )
        actions.append(act)
        plan = build_band_collective_plan_from_reshard(topo, act)
        assert plan is not None
        obs = plan.directed_obligations()
        receipt = publish_evaluated_transport_receipt(obs, op_id="x", replica=rep, stage=0, family="alltoallv")
        assert receipt["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
        assert receipt["groups"] == [[a, b]] and receipt["participants"] == [a, b]
        assert receipt["total_wire_bytes"] == pytest.approx(float(MIB))
        bound_res = occurrence_transport_bound_ms(receipt)
        assert bound_res is not None
        assert bound_res[0] == pytest.approx(1.0)
        # Single physical transfer wire volume (1 MiB), never TX + RX + switch (3 MiB).
        assert bound_res[1] == pytest.approx(float(MIB))
        assert len(bound_res[3]) == 3
        occ = OpOccurrence(rep, 0, a, "x")
        rows.append(OperatorSequenceRow(
            occ, rep, "alltoallv", "direct", (), "main", (MIB // 2,), "bf16", (),
            0.0, 0.0, SHARED_SW_TWO_TP_MS,
            transport_obligations=freeze_json(receipt),  # type: ignore[arg-type]
            reshard_action=act, transport_bound_ms=bound_res[0],
        ))

    step_bound = step_transport_bound_ms(rows)
    assert step_bound["bound_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS)
    assert step_bound["additive_resource_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS)
    assert set(step_bound["occurrence_bounds_ms"]) == {r.occurrence for r in rows}

    # Same cross-replica cohort viewed from two replicas deduplicates to 1x (never 2x).
    shared_act = ReshardAction(
        "alltoallv", "ep", 4, MIB, True, "cohort",
        op_id="y", group_ranks=(0, 1, 2, 3), directed_peer_bytes=((0, 1, MIB),),
    )
    shared_plan = build_band_collective_plan_from_reshard(topo, shared_act)
    assert shared_plan is not None
    shared_rows = tuple(
        OperatorSequenceRow(
            OpOccurrence(rep, 0, rep * 2, "y"), rep, "alltoallv", "direct", (), "main", (MIB // 2,), "bf16", (),
            0.0, 0.0, 1.0,
            transport_obligations=freeze_json(shared_plan.evaluated_transport_receipt(op_id="y", replica=rep)),  # type: ignore[arg-type]
            reshard_action=shared_act, transport_bound_ms=1.0,
        )
        for rep in (0, 1)
    )
    assert step_transport_bound_ms(shared_rows)["bound_ms"] == pytest.approx(1.0)

    # Full OpOccurrence keys keep distinct stages sharing (replica, op_id) separate on dep paths.
    occ_s0, occ_s1 = OpOccurrence(0, 0, 0, "stage_comm"), OpOccurrence(0, 1, 1, "stage_comm")
    r_s0 = OperatorSequenceRow(occ_s0, 0, "allreduce", "ring", (), "main", (), "bf16", (), 0.0, 0.0, 1.0, transport_bound_ms=1.0)
    r_s1 = OperatorSequenceRow(occ_s1, 1, "allreduce", "ring", (occ_s0,), "main", (), "bf16", (), 1.0, 1.0, 2.0, transport_bound_ms=1.0)
    stage_bound = step_transport_bound_ms((r_s0, r_s1))
    assert stage_bound["dep_path_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS)
    assert set(stage_bound["occurrence_bounds_ms"]) == {occ_s0, occ_s1}

    # Dual certification over the two separate TP groups also sums both communicators on sw0 (2 ms).
    op_x = comm_op(op_id="x", deps=(), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="direct", link_bytes=float(MIB), shape=(0,), metadata=(("group_axis", "tp"), ("comm_group_size", 2)))
    regs = (
        SemanticRegion("reg_tp0", "moe_block", "mlp", "target", 0, 0, ("x",), (), ("x",), irreducible_reshards=(actions[0],)),
        SemanticRegion("reg_tp1", "moe_block", "mlp", "target", 0, 0, ("x",), (), ("x",), irreducible_reshards=(actions[1],)),
    )
    scen = SimpleNamespace(
        case=_minimal_case(hw, par), machine=hw,
        atomic_ops=(SimpleNamespace(replica=0, ops=(op_x,)), SimpleNamespace(replica=1, ops=(op_x,))),
        semantic_regions=regs,
    )
    gp, gd, _ = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt)
    assert _cert_ns(gp, gd) == pytest.approx(2 * NS_PER_MS, rel=BOUND_REL_TOL)
    assert _cert_ns(cp, cd) == pytest.approx(2 * NS_PER_MS, rel=BOUND_REL_TOL)


def test_verify_occurrence_transport_bounds_rejects_half_ns_inversion() -> None:
    """Half-nanosecond inversion (0.9999995 ms < 1.0 ms) must fail at both occurrence and step level."""
    req = StepRequest(phase="decode", tokens=1, context=8, sequences=1, scope="body")
    occ = OpOccurrence(0, 0, 0, "c")
    bad_occ_row = OperatorSequenceRow(
        occ, 0, "allreduce", "ring", (), "main", (MIB // 2,), "bf16", (),
        0.0, 0.0, HALF_NS_BELOW_ONE_MS, transport_bound_ms=1.0,
    )
    bad_occ_eval = StepEvaluation("g_occ", req, "mainline", HALF_NS_BELOW_ONE_MS, (bad_occ_row,), ())
    with pytest.raises(SoundnessInversionError, match="SOUNDNESS_BUG_OCCURRENCE_PRED_BELOW_LOWER_BOUND"):
        verify_occurrence_transport_bounds(bad_occ_eval)

    ok_occ_row = replace(bad_occ_row, end_ms=1.0)
    bad_step_eval = StepEvaluation("g_step", req, "mainline", HALF_NS_BELOW_ONE_MS, (ok_occ_row,), ())
    with pytest.raises(SoundnessInversionError, match="SOUNDNESS_BUG_STEP_TRANSPORT_BOUND_INVERTED"):
        verify_occurrence_transport_bounds(bad_step_eval)

    exact_eval = StepEvaluation("g_exact", req, "mainline", 1.0, (ok_occ_row,), ())
    verify_occurrence_transport_bounds(exact_eval)


def test_step_transport_bound_unions_partial_source_views_on_shared_switch() -> None:
    """Full, partial, disjoint, and overlapping source-filtered views reproduce the full switch bound."""
    topo = Topology(_make_port_switch_machine(n_ranks=2, sw_cap=UNIT_SWITCH_CAP_BPMS), ParallelSpec(dp=2, ep=2))
    action = ReshardAction(
        "alltoallv", "ep", 2, MIB, True, "exchange",
        op_id="x", group_ranks=(0, 1), directed_peer_bytes=((0, 1, MIB), (1, 0, MIB)),
    )
    plan = build_band_collective_plan_from_reshard(topo, action)
    assert plan is not None
    full_receipt = plan.evaluated_transport_receipt(op_id="x")
    full_bound = occurrence_transport_bound_ms(full_receipt)
    assert full_bound is not None and full_bound[0] == pytest.approx(SHARED_SW_TWO_TP_MS)
    assert full_receipt["total_wire_bytes"] == pytest.approx(2.0 * MIB)

    def _row(rep: int, src_ranks: tuple[int, ...] | None) -> OperatorSequenceRow:
        rec = plan.evaluated_transport_receipt(op_id="x", replica=rep, source_ranks=src_ranks)
        if src_ranks is not None and len(src_ranks) == 1:
            assert rec["total_wire_bytes"] == pytest.approx(float(MIB))
        return OperatorSequenceRow(
            OpOccurrence(rep, 0, rep, "x"), rep, "alltoallv", "direct", (), "main", (MIB // 2,), "bf16", (),
            0.0, 0.0, SHARED_SW_TWO_TP_MS,
            transport_obligations=freeze_json(rec),  # type: ignore[arg-type]
        )

    for label, rows in (
        ("full+full", (_row(0, None), _row(1, None))),
        ("full+partial", (_row(0, None), _row(1, (0,)))),
        ("disjoint", (_row(0, (0,)), _row(1, (1,)))),
        ("overlapping", (_row(0, None), _row(0, (0,)), _row(1, (1,)))),
    ):
        got = step_transport_bound_ms(rows)
        assert got["bound_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS), label
        assert got["additive_resource_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS), label

    # Strict overlapping partials (neither view is full) on a 3-rank switch ring also match full.
    topo3 = Topology(
        _make_port_switch_machine(n_ranks=THREE_RANK_SWITCH_COUNT, sw_cap=THREE_RANK_SWITCH_CAP_BPMS),
        ParallelSpec(dp=THREE_RANK_SWITCH_COUNT, ep=THREE_RANK_SWITCH_COUNT),
    )
    act3 = ReshardAction(
        "alltoallv", "ep", THREE_RANK_SWITCH_COUNT, MIB, True, "ring3",
        op_id="x3", group_ranks=(0, 1, 2), directed_peer_bytes=((0, 1, MIB), (1, 2, MIB), (2, 0, MIB)),
    )
    plan3 = build_band_collective_plan_from_reshard(topo3, act3)
    assert plan3 is not None
    full3 = occurrence_transport_bound_ms(plan3.evaluated_transport_receipt(op_id="x3"))
    assert full3 is not None and full3[0] == pytest.approx(SHARED_SW_TWO_TP_MS)
    rows_overlap = tuple(
        OperatorSequenceRow(
            OpOccurrence(idx, 0, idx, "x3"), idx, "alltoallv", "direct", (), "main", (MIB // 2,), "bf16", (),
            0.0, 0.0, SHARED_SW_TWO_TP_MS,
            transport_obligations=freeze_json(  # type: ignore[arg-type]
                plan3.evaluated_transport_receipt(op_id="x3", replica=idx, source_ranks=src)
            ),
        )
        for idx, src in enumerate(((0, 1), (1, 2)))
    )
    assert step_transport_bound_ms(rows_overlap)["bound_ms"] == pytest.approx(SHARED_SW_TWO_TP_MS)

    # Legacy aggregate-only receipts without source_resource_demands still resolve cleanly.
    legacy = {
        "invocation_id": "legacy|s0|ep|alltoallv|x|g0|g:0,1",
        "op_id": "legacy",
        "groups": [[0, 1]],
        "total_wire_bytes": float(MIB),
        "resources": {"link:fabric_sw:switch:sw0": {"wire_bytes": float(MIB), "capacity_bytes_per_ms": UNIT_SWITCH_CAP_BPMS}},
    }
    legacy_rows = tuple(
        OperatorSequenceRow(
            OpOccurrence(rep, 0, rep, "legacy"), rep, "alltoallv", "direct", (), "main", (), "bf16", (),
            0.0, 0.0, 1.0, transport_obligations=freeze_json(legacy),  # type: ignore[arg-type]
        )
        for rep in (0, 1)
    )
    assert step_transport_bound_ms(legacy_rows)["bound_ms"] == pytest.approx(1.0)


def test_operator_costs_evaluates_explicit_cross_node_communicator_with_receipt() -> None:
    """Explicit physical communicators never silently fall back to (0, 1) and return evaluated receipts."""
    case = parse_case(api.compose_case(
        "qwen3-32b", DUAL_DIE_SKU,
        options={"layers": 1, "tp": 2, "dp": CROSS_NODE_CLUSTER_DP, "num_devices": CROSS_NODE_CLUSTER_DEVICES},
    ))
    expected_bound_ms = float(MIB) / INTER_NODE_PORT_BPMS
    expected_bound_us = expected_bound_ms * US_PER_MS

    def _ar_op(op_id: str, **rank_kw: tuple[int, ...]) -> OpSpec:
        meta = [
            ("collective", "allreduce"), ("group_axis", "tp"), ("comm_axis", "tp"),
            ("comm_group_size", 2), ("collective_algorithm", "ring"),
            ("api_bytes_per_rank", float(MIB)), ("payload_semantics", "logical_activation"),
        ]
        meta.extend(rank_kw.items())
        return OpSpec(
            op_id=op_id, family="allreduce", phase="decode", stage=0, layer=0, requests=("fabric:0",),
            semantic_shape=(1, MIB), local_shape=(1, MIB), padded_shape=(1, MIB), launch_shape=(1, MIB),
            link_bytes=float(MIB), link_scope="d2d", recipe="catalog_tp_allreduce", metadata=tuple(meta),
        )

    ec = EvaluationContext.create(case)
    op_cross = _ar_op("fabric.ar_cross", ordered_rank_placement=CROSS_NODE_RANKS)
    op_local = _ar_op("fabric.ar_local", group_ranks=(0, 1))
    op_rev = _ar_op("fabric.ar_rev", ordered_rank_placement=CROSS_NODE_REVERSED_RANKS)

    res_local = operator_costs(case, [op_local], evaluation=ec)
    res_cross = operator_costs(case, [op_cross], evaluation=ec)
    res_rev = operator_costs(case, [op_rev], evaluation=ec)
    res_cached = operator_costs(case, [replace(op_cross, op_id="fabric.ar_cross_cached")], evaluation=ec)

    row_cross = res_cross["operators"][0]
    receipt = row_cross["transport_obligations"]
    assert receipt["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
    assert receipt["groups"] == [list(CROSS_NODE_RANKS)]
    assert row_cross["evaluated_group_ranks"] == [list(CROSS_NODE_RANKS)]
    assert receipt["algorithm"] == "ring" and receipt["scopes"] == ["cross_node"]
    assert receipt["bound_ms"] == pytest.approx(expected_bound_ms)
    assert row_cross["transport_bound_ms"] == pytest.approx(expected_bound_ms)
    assert res_cross["transport_obligations"]["fabric.ar_cross"] == receipt
    assert row_cross["service_delta"] == {}

    pred_us = float(res_cross["operator_sum_ms"]) * US_PER_MS
    bound_us = float(row_cross["transport_bound_ms"]) * US_PER_MS
    assert pred_us >= bound_us >= expected_bound_us - 1e-6
    assert pred_us > float(res_local["operator_sum_ms"]) * US_PER_MS
    assert res_local["operators"][0]["transport_obligations"]["groups"] == [[0, 1]]
    assert res_rev["operators"][0]["evaluated_group_ranks"] == [list(CROSS_NODE_REVERSED_RANKS)]
    assert res_cached["operators"][0]["transport_obligations"]["op_id"] == "fabric.ar_cross_cached"

    # Fail-closed when requested ranks exceed machine capacity, conflict, or lack a physical route.
    small_case = parse_case(api.compose_case("qwen3-32b", DUAL_DIE_SKU, options={"layers": 1, "tp": 2, "dp": 1}))
    with pytest.raises(ModelingError, match="explicit_communicator_rank_out_of_range"):
        operator_costs(small_case, [op_cross])
    conflict_op = _ar_op("fabric.conflict", group_ranks=(0, 1), ordered_rank_placement=CROSS_NODE_RANKS)
    with pytest.raises(ModelingError, match="explicit_communicator_ranks_conflict"):
        operator_costs(case, [conflict_op])
    no_inter = replace(case, machine=replace(case.machine, links=tuple(
        link for link in case.machine.links if "inter_node" not in link.name
    )))
    with pytest.raises(ValueError, match="physical_route_missing"):
        operator_costs(no_inter, [op_cross])


def test_stars_p15_launch_eligibility_honors_includes_min_kernel() -> None:
    """Centralized P15 STARS eligibility suppresses kernel-inclusive double-billing and charges once per replay."""
    pt = load_primitives(A5_PRIM_SKU)
    p15 = pt.cell("P15_rts_stars")
    assert p15.parameters.get("first_issue_includes_min_kernel") is True
    assert p15.parameters.get("issue_interval_includes_min_kernel") is True

    # Kernel-inclusive P15 must suppress both first-issue and interval billing on real kernel work.
    assert p15_first_issue_ms(pt, owner_kind="aiv", has_kernel_work=True) == 0.0
    assert p15_issue_interval_ms(pt, owner_kind="aiv", has_kernel_work=True) == 0.0
    empty_elig = resolve_stars_launch_eligibility(pt, owner_kind="aiv", has_kernel_work=False)
    assert empty_elig.first_issue_eligible is True
    assert empty_elig.issue_interval_eligible is True
    assert empty_elig.first_issue_total_ns == pytest.approx(float(p15.band("aiv_first_issue_ns").p50))

    # StarsDescriptorQueue honors P15 includes_min_kernel flags on real kernel work vs empty descriptors.
    spec = StarsSpec("die", 8, 1, 1.0, 2.0, "descriptor_ready", "p15_test")
    eng_inc = Engine([Resource("vector", 1.0, "ms")])
    q_inc = StarsDescriptorQueue(spec, die_id=0, primitive_table=pt)
    ready = eng_inc.submit("ready", release=0.0)
    assert q_inc.first_issue_eligible((0, 0), has_kernel_work=True) is False
    assert q_inc.issue_interval_eligible(has_kernel_work=True) is False
    _, rec_work = q_inc.submit_kernel(
        eng_inc, replay=0, stream="main", kernel_occurrence=0,
        descriptor_ready=ready, work={"vector": 0.5},
    )
    assert rec_work is not None and rec_work.issue_duration_ms == 0.0

    # Dispatch-only P15 table (includes_min_kernel=False) charges first-issue once per (replay, die).
    dispatch_p15 = replace(
        p15,
        parameters={
            **dict(p15.parameters),
            "first_issue_includes_min_kernel": False,
            "issue_interval_includes_min_kernel": False,
        },
    )
    dispatch_pt = replace(pt, primitives={**dict(pt.primitives), "P15_rts_stars": dispatch_p15})
    disp_elig = resolve_stars_launch_eligibility(dispatch_pt, owner_kind="aiv", has_kernel_work=True)
    assert disp_elig.first_issue_eligible is True
    assert disp_elig.issue_interval_eligible is True
    assert p15_first_issue_ms(dispatch_pt, owner_kind="aiv", has_kernel_work=True) == pytest.approx(
        float(p15.band("aiv_first_issue_ns").p50) / NS_PER_MS
    )

    eng_disp = Engine([Resource("vector", 1.0, "ms")])
    q_disp = StarsDescriptorQueue(spec, die_id=0, primitive_table=dispatch_pt)
    ready_d = eng_disp.submit("ready_d", release=0.0)
    _, rec_r0_0 = q_disp.submit_kernel(
        eng_disp, replay=0, stream="main", kernel_occurrence=0,
        descriptor_ready=ready_d, work={"vector": 0.5},
    )
    _, rec_r0_1 = q_disp.submit_kernel(
        eng_disp, replay=0, stream="main", kernel_occurrence=1,
        descriptor_ready=ready_d, work={"vector": 0.5},
    )
    _, rec_r1_0 = q_disp.submit_kernel(
        eng_disp, replay=1, stream="main", kernel_occurrence=2,
        descriptor_ready=ready_d, work={"vector": 0.5},
    )
    assert rec_r0_0 is not None and rec_r0_0.issue_duration_ms == pytest.approx(3.0 / US_PER_MS)
    assert rec_r0_1 is not None and rec_r0_1.issue_duration_ms == pytest.approx(1.0 / US_PER_MS)
    assert rec_r1_0 is not None and rec_r1_0.issue_duration_ms == pytest.approx(3.0 / US_PER_MS)

    # Primitive lowering P15_rts_stars delegates strictly to submission.resolve_stars_launch_eligibility.
    stub_ctx = SimpleNamespace(rates={"vector": 1.0}, resource_names={}, resource_units={})
    low_work = lower_primitive(
        "P15_rts_stars",
        {"owner_kind": "aiv", "descriptors": [{"replay": 0, "work": {"vector": 1.0}}]},
        pt,
        context=stub_ctx,  # type: ignore[arg-type]
    )
    low_empty = lower_primitive("P15_rts_stars", {"owner_kind": "aiv", "descriptors": 1}, pt)
    assert low_work.stars_spec is not None and low_empty.stars_spec is not None
    assert low_work.stars_spec.issue_interval_us == 0.0
    assert low_work.stars_spec.first_issue_us == 0.0
    assert low_empty.stars_spec.issue_interval_us > 0.0
    assert low_empty.stars_spec.first_issue_us > 0.0


def test_sort32_mrgsort4_extended_padded_tail_and_sub32b_domain() -> None:
    """Sort32/MrgSort4 lowerer supports arbitrary padded/tail widths, >2048 lengths, and A3 sub-32B alignment."""
    pt_a3 = load_primitives(DUAL_DIE_SKU)

    # A3 sub-32B width (n=4, fp32 -> 16B < 32B): 1 full Sort32 block, 0 merge passes, 32B aligned transaction.
    res_sub = lower_primitive(
        "P10_sort_topk",
        {"n": 4, "algorithm": "sort32_mrgsort4", "dtype": "fp32", "include_aligned_dma": True},
        pt_a3,
    )
    plan_sub = res_sub.sort_plan
    assert plan_sub is not None
    meta_sub = dict(res_sub.metadata)
    assert plan_sub.padded_n == SORT_BLOCK_ELEMS
    assert plan_sub.sort32_blocks == 1 and plan_sub.merge_passes == 0 and plan_sub.needs_copyback is False
    assert plan_sub.raw_row_bytes == 16 and plan_sub.aligned_row_bytes == UB_BLOCK_BYTES
    assert plan_sub.sub_32b_aligned is True and meta_sub["a3_sub_32b_aligned"] is True
    stage_names_sub = [st.name for st in res_sub.stages]
    assert "Sort32" in stage_names_sub and "Sort32:PipeBarrier<PIPE_V>" in stage_names_sub
    assert "copyback" not in stage_names_sub
    dma_read = next(st for st in res_sub.stages if st.name == "sort_dma_read")
    assert dma_read.work["hbm"] == pytest.approx(float(UB_BLOCK_BYTES))

    # Non-power-of-two tail lengths (n=160 and n=352): exact element conservation with zero floor-division drop.
    res_160 = lower_primitive("P10_sort_topk", {"n": 160, "algorithm": "sort32_mrgsort4"}, pt_a3)
    plan_160 = res_160.sort_plan
    assert plan_160 is not None
    assert plan_160.padded_n == 160 and plan_160.sort32_blocks == 5 and plan_160.merge_passes == 2
    assert plan_160.mrgsort4_beats == pytest.approx((160.0 / 4.0) * 2.0)
    assert plan_160.tail_passes == 2 and plan_160.needs_copyback is True
    assert any(st.name == "copyback" for st in res_160.stages)

    res_352 = lower_primitive("P10_sort_topk", {"n": 352, "algorithm": "sort32_mrgsort4"}, pt_a3)
    plan_352 = res_352.sort_plan
    assert plan_352 is not None
    assert plan_352.padded_n == 352 and plan_352.sort32_blocks == 11 and plan_352.merge_passes == 2
    mrg1 = next(st for st in res_352.stages if st.name == "MrgSort:1")
    assert mrg1.work["vmrgsort4"] == pytest.approx(3.0)
    assert mrg1.metadata["tail_blocks"] == 3 and mrg1.metadata["padded_elems"] == 352
    sort_rate_ms = float(pt_a3.cell("P10_sort_topk").band("sort_elems_per_s_per_aiv").p50) / US_PER_MS
    assert mrg1.caps["vmrgsort4"] == pytest.approx(sort_rate_ms / (352.0 / 3.0))

    # Native width > 2048 (n=4096): 128 blocks, 4 merge passes = ceil(log4(128)), copyback included.
    res_4096 = lower_primitive("P10_sort_topk", {"n": 4096, "algorithm": "sort32_mrgsort4"}, pt_a3)
    plan_4096 = res_4096.sort_plan
    assert plan_4096 is not None
    assert plan_4096.sort32_blocks == 128 and plan_4096.merge_passes == 4
    assert plan_4096.mrgsort4_beats == pytest.approx((4096.0 / 4.0) * 4.0)
    assert plan_4096.needs_copyback is True

    # Invalid zero length fails closed.
    with pytest.raises(ModelingError, match="primitive_sortall_length_unsupported"):
        plan_sort32_mrgsort4(0)
    with pytest.raises(ModelingError, match="primitive_sortall_length_unsupported"):
        lower_primitive("P10_sort_topk", {"n": 0, "algorithm": "sort32_mrgsort4"}, pt_a3)


def test_operator_costs_alltoallv_split_decoding_and_ordered_communicator() -> None:
    """AllToAllV routes to alltoallv with split decoding, local copy separation, ordered ranks, and fail-closed errors."""
    case = parse_case(api.compose_case(
        "qwen3-32b", DUAL_DIE_SKU,
        options={"layers": 1, "tp": 2, "dp": CROSS_NODE_CLUSTER_DP, "num_devices": CROSS_NODE_CLUSTER_DEVICES},
    ))
    ec = EvaluationContext.create(case)

    def _a2av_op(op_id: str, *, splits=None, style: str | None = None, ranks=CROSS_NODE_RANKS) -> OpSpec:
        meta: list[tuple[str, object]] = [
            ("collective", "all_to_all_v"),
            ("implementation", "hcclAlltoAllV"),
            ("group_axis", "tp"),
            ("comm_axis", "tp"),
            ("comm_group_size", 2),
        ]
        if ranks is not None:
            meta.append(("ordered_rank_placement", ranks))
        if splits is not None:
            meta.append(("split_sizes", splits))
        if style is not None:
            meta.append(("split_style", style))
        return OpSpec(
            op_id=op_id, family="all_to_all_v", phase="decode", stage=0, layer=0, requests=("fabric:0",),
            semantic_shape=(1, MIB), local_shape=(1, MIB), padded_shape=(1, MIB), launch_shape=(1, MIB),
            dtype="fp32", link_bytes=float(MIB), link_scope="d2d", recipe="alltoall", metadata=tuple(meta),
        )

    # Exact R3 #6 counterexample: uniform (131072, 131072) = 1,048,576 B vs skew_circulant (196608, 65536) = 524,288 B.
    res_unif = operator_costs(case, [_a2av_op("a2av.unif", splits=(131072, 131072), style="uniform")], evaluation=ec)
    res_skew = operator_costs(case, [_a2av_op("a2av.skew", splits=(196608, 65536), style="skew_circulant")], evaluation=ec)
    row_unif = res_unif["operators"][0]
    row_skew = res_skew["operators"][0]
    rec_unif = row_unif["transport_obligations"]
    rec_skew = row_skew["transport_obligations"]

    assert rec_unif["collective"] == "alltoallv" and rec_skew["collective"] == "alltoallv"
    assert rec_unif["total_wire_bytes"] == pytest.approx(float(MIB))
    assert rec_skew["total_wire_bytes"] == pytest.approx(float(MIB // 2))
    assert row_unif["local_copy_bytes"] == [MIB // 2, MIB // 2]
    assert row_skew["local_copy_bytes"] == [3 * (MIB // 4), 3 * (MIB // 4)]
    assert rec_unif["bound_ms"] == pytest.approx((MIB // 2) / INTER_NODE_PORT_BPMS)
    assert rec_skew["bound_ms"] == pytest.approx((MIB // 4) / INTER_NODE_PORT_BPMS)
    assert row_unif["duration_ms"] >= rec_unif["bound_ms"]
    assert row_skew["duration_ms"] >= rec_skew["bound_ms"]
    assert row_skew["duration_ms"] < row_unif["duration_ms"]

    # All-local diagonal copy carries 0 wire bytes while preserving evaluated receipt & ordered ranks.
    res_local_only = operator_costs(
        case, [_a2av_op("a2av.local_only", splits=(262144, 0), style="skew_circulant")], evaluation=ec,
    )
    row_loc = res_local_only["operators"][0]
    assert row_loc["transport_obligations"]["total_wire_bytes"] == 0.0
    assert row_loc["transport_obligations"]["bound_ms"] == 0.0
    assert row_loc["local_copy_bytes"] == [MIB, MIB]
    assert row_loc["evaluated_group_ranks"] == [list(CROSS_NODE_RANKS)]

    # Ordered physical communicator via explicit_group_ranks kwarg flips directional peer traffic cleanly.
    op_asym_fwd = _a2av_op("a2av.asym_fwd", splits=(196608, 65536), style="per_destination", ranks=None)
    op_asym_rev = _a2av_op("a2av.asym_rev", splits=(196608, 65536), style="per_destination", ranks=None)
    res_fwd = operator_costs(case, [op_asym_fwd], evaluation=ec, explicit_group_ranks=CROSS_NODE_RANKS)
    res_rev = operator_costs(case, [op_asym_rev], evaluation=ec, explicit_group_ranks=CROSS_NODE_REVERSED_RANKS)
    row_fwd = res_fwd["operators"][0]
    row_rev = res_rev["operators"][0]
    assert row_fwd["evaluated_group_ranks"] == [list(CROSS_NODE_RANKS)]
    assert row_rev["evaluated_group_ranks"] == [list(CROSS_NODE_REVERSED_RANKS)]
    assert row_fwd["transport_obligations"]["groups"] == [list(CROSS_NODE_RANKS)]
    fwd_res = row_fwd["transport_obligations"]["resources"]
    rev_res = row_rev["transport_obligations"]["resources"]
    assert fwd_res["link:d2d_inter_node:0:tx:port0"]["wire_bytes"] == pytest.approx(float(MIB // 4))
    assert fwd_res["link:d2d_inter_node:0:tx:port64"]["wire_bytes"] == pytest.approx(float(3 * (MIB // 4)))
    assert rev_res["link:d2d_inter_node:0:tx:port64"]["wire_bytes"] == pytest.approx(float(MIB // 4))
    assert rev_res["link:d2d_inter_node:0:tx:port0"]["wire_bytes"] == pytest.approx(float(3 * (MIB // 4)))

    # Intra-replica asymmetric alltoallv on (0, 1) vs (1, 0) also preserves ordered physical traffic.
    res_intra_fwd = operator_costs(case, [op_asym_fwd], evaluation=ec, explicit_group_ranks=(0, 1))
    res_intra_rev = operator_costs(case, [op_asym_rev], evaluation=ec, explicit_group_ranks=(1, 0))
    intra_fwd_res = res_intra_fwd["operators"][0]["transport_obligations"]["resources"]
    intra_rev_res = res_intra_rev["operators"][0]["transport_obligations"]["resources"]
    assert intra_fwd_res["link:d2d_intra_package:0:tx:port0"]["wire_bytes"] == pytest.approx(float(MIB // 4))
    assert intra_fwd_res["link:d2d_intra_package:0:tx:port1"]["wire_bytes"] == pytest.approx(float(3 * (MIB // 4)))
    assert intra_rev_res["link:d2d_intra_package:0:tx:port1"]["wire_bytes"] == pytest.approx(float(MIB // 4))
    assert intra_rev_res["link:d2d_intra_package:0:tx:port0"]["wire_bytes"] == pytest.approx(float(3 * (MIB // 4)))

    # Fail closed on missing splits, wrong shape, mismatched uniform style, unknown style, or rank conflict.
    with pytest.raises(ModelingError, match="alltoallv_split_sizes_required"):
        operator_costs(case, [_a2av_op("a2av.missing", splits=None, style="skew_circulant")])
    with pytest.raises(ModelingError, match="alltoallv_split_sizes_shape_invalid"):
        operator_costs(case, [_a2av_op("a2av.bad_len", splits=(131072,), style="uniform")])
    with pytest.raises(ModelingError, match="alltoallv_uniform_split_sizes_mismatch"):
        operator_costs(case, [_a2av_op("a2av.bad_unif", splits=(196608, 65536), style="uniform")])
    with pytest.raises(ModelingError, match="alltoallv_split_style_unsupported"):
        operator_costs(case, [_a2av_op("a2av.bad_style", splits=(196608, 65536), style="bogus_mode")])
    with pytest.raises(ModelingError, match="explicit_communicator_ranks_conflict"):
        operator_costs(
            case,
            [_a2av_op("a2av.rank_conflict", splits=(131072, 131072), style="uniform", ranks=CROSS_NODE_RANKS)],
            explicit_group_ranks=CROSS_NODE_REVERSED_RANKS,
        )
