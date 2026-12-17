# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for A5 HCCL_OP_EXPANSION_MODE=AIV protocol closure (Wave 2F)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.sim.hub.hardware_env import (
    decode_hccl_expansion_mode,
    hccl_aiv_expansion_grid,
    p19_status_sync_ns,
    resolve_hardware_env,
    resolve_runtime_env_semantics,
)
from mindie_agent.sim.ir import (
    DTypeCode,
    HcclOpExpansionMode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, StageRole
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.op_enums import ExecutorMode
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    bind_collective_service,
    lookup_aiv_grid_curve,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import (
    PrimitiveTable,
    compute_envelope_sha256,
    parse_primitive_table,
)
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.spec import UNSET
from mindie_agent.sim.spec.launch import from_launch
from mindie_agent.sim.spec.launch_flags import (
    LaunchBuildState,
    apply_env_vars,
    parse_launch_hccl_mode,
)
from tests.sim._support.modes import ExpansionOrigin

pytestmark = pytest.mark.tier0

_SKU_A5_950DT = "Ascend950DT_9582"
_SKU_A5_950PR = "Ascend950PR_9579"
_SKU_A3_9382 = "Ascend910_9382"
_SKU_A2 = "Ascend910B4"
_P19_STATUS_SYNC_NS = 2064.435547
_CCU_SCHED_2P_AR_US = 15.92

# Clean Round-2 bare-kernel A5 950DT P18 4 KiB startups (aclgraph_full / hcclOpExpansionMode=4, us).
_R2_FORCED_4KB_US: dict[tuple[int, str], float] = {
    (2, "allreduce"): 11.68803917,
    (2, "allgather"): 9.59606282,
    (2, "reduce_scatter"): 8.96114483,
    (4, "allreduce"): 14.07722663,
    (4, "allgather"): 9.75249568,
    (4, "reduce_scatter"): 10.37188666,
    (8, "allreduce"): 18.44241843,
    (8, "allgather"): 10.21050382,
    (8, "reduce_scatter"): 11.64108608,
}


def _a5_table_with_status_sync(status_sync_ns: float) -> PrimitiveTable:
    base = load_primitives(_SKU_A5_950DT)
    raw = deepcopy(base.to_envelope_dict())
    primitives = raw["primitives"]
    assert isinstance(primitives, dict)
    p19 = primitives["P19_direct_peer_window"]
    assert isinstance(p19, dict)
    p19_metrics = p19["metrics"]
    assert isinstance(p19_metrics, dict)
    band = p19_metrics["status_sync_ns"]
    assert isinstance(band, dict)
    for stat in ("p05", "p50", "p95", "p99", "trimmed_mean"):
        band[stat] = status_sync_ns
    raw["envelope_sha256"] = compute_envelope_sha256(raw)
    return parse_primitive_table(raw, source=base.source)


def _group(hw: ResolvedHardwareEnv, ranks: tuple[int, ...], tier_name: str = "d2d_intra_node") -> HcclCommGroup:
    tier = hw.fabric.value.tier(tier_name).value
    return HcclCommGroup(
        f"tp:{tier_name}", ranks, "HCCS", fabric_tier=tier.tier,
        link_semantics=tier.semantics, effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _coll_op(
    hw: ResolvedHardwareEnv,
    collective: Literal["allreduce", "allgather", "reduce_scatter"],
    total_bytes: int,
    *,
    ranks: tuple[int, ...],
    mode: HcclOpExpansionMode = "AIV",
    capture: Literal["aclgraph_full", "eager"] = "aclgraph_full",
) -> PhysicalKernelOp:
    sym_map = {
        "allreduce": "HcclAllReduce",
        "allgather": "HcclAllGather",
        "reduce_scatter": "HcclReduceScatter",
    }
    spec = CollectiveKernelSpec(collective=collective, payload_bytes=total_bytes, dtype=DTypeCode.BF16)
    abi = ResolvedAbiCapability(
        collective, sym_map[collective], True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode),
    )
    return PhysicalKernelOp(
        (0, 0, ranks[0], f"coll.{collective}"), (f"coll.{collective}",), "collectives", abi,
        (), (), spec, 0, Slot.of(_group(hw, ranks)), 0, capture, (), (),
    )


def _program_wire_plus_ctrl_us(program: LeafExecutionProgram) -> float:
    total_us = 0.0
    for st in program.stages:
        hccl_cap = next((c.max_rate for c in st.caps if c.pipe_name == "hccl"), 0.0)
        busiest = max((t.amount for t in st.work.extended if t.pipe in {"hccl_tx", "hccl_rx"}), default=0.0)
        wire_us = (busiest / hccl_cap) * 1_000.0 if hccl_cap > 0.0 and busiest > 0.0 else 0.0
        total_us += max(st.latency_ms * 1_000.0, wire_us)
    return total_us


def test_hardware_env_accessors_smooth_none_on_legacy_tables_and_read_sealed_a5() -> None:
    for sku in (_SKU_A3_9382, _SKU_A2, _SKU_A5_950PR):
        table = load_primitives(sku)
        assert hccl_aiv_expansion_grid(table) is None
        assert p19_status_sync_ns(table) is None

    sealed_table = load_primitives(_SKU_A5_950DT)
    grid = hccl_aiv_expansion_grid(sealed_table)
    assert grid is not None
    assert grid["schema_version"] == "p18-aiv-grid/2"
    assert grid["hccl_op_expansion_mode"] == "AIV"
    assert grid["allow_arch_default"] is False
    tiers = grid["tiers"]
    assert isinstance(tiers, FrozenJsonMapping)
    assert set(tiers.keys()) == {"ub_2p", "ub_4p", "ub_8p"}

    # Clean Round-2 P18 curves_by_topology & curve_evidence provenance on bundled 950DT table.
    p18_params = sealed_table.cell("P18_hccl_collective_band").parameters
    curve_evidence = p18_params["curve_evidence"]
    assert isinstance(curve_evidence, FrozenJsonMapping)
    assert {"r2_950dt_pg4", "r2_950dt_aiv_env", "r2_950dt_aiv_queued"} <= set(curve_evidence.keys())
    cbt = p18_params["curves_by_topology"]
    assert isinstance(cbt, FrozenJsonMapping)
    cbt_aiv = cbt["AIV"]
    assert isinstance(cbt_aiv, FrozenJsonMapping)
    cbt_node = cbt_aiv["d2d_intra_node"]
    assert isinstance(cbt_node, FrozenJsonMapping)
    for (ranks_n, coll), expected_us in _R2_FORCED_4KB_US.items():
        rank_map = cbt_node[str(ranks_n)]
        assert isinstance(rank_map, FrozenJsonMapping)
        op_entry = rank_map[coll]
        assert isinstance(op_entry, FrozenJsonMapping)
        ng_entry = op_entry["npugraph_startup_ns"]
        assert isinstance(ng_entry, FrozenJsonMapping)
        assert ng_entry["source"] == "r2_950dt_pg4"
        p50 = ng_entry["p50"]
        assert isinstance(p50, (int, float))
        assert p50 == pytest.approx(expected_us * 1_000.0, rel=1e-4)

    assert p19_status_sync_ns(sealed_table) == pytest.approx(_P19_STATUS_SYNC_NS)

    hw_sealed = resolve_hardware_env(_SKU_A5_950DT)
    assert hw_sealed.runtime_env.value.hccl_op_expansion_mode == "CCU_SCHED"
    route2 = resolve_fabric_route(hw_sealed, _group(hw_sealed, (0, 1)), local_die=0)
    assert route2.status_sync_us == pytest.approx(_P19_STATUS_SYNC_NS / 1_000.0)
    curve_forced = lookup_aiv_grid_curve(hw_sealed, route2, "allreduce", captured=True, forced_only=True)
    curve_env = lookup_aiv_grid_curve(hw_sealed, route2, "allreduce", captured=True, forced_only=False)
    assert curve_forced.present and curve_env.present
    assert curve_forced.value.startup_4kb_us == pytest.approx(11.68803917, rel=1e-4)
    assert curve_env.value.startup_4kb_us == pytest.approx(11.70802349, rel=1e-4)


def test_launch_codec_and_runtime_env_a5_aiv_passthrough_without_blind_switch() -> None:
    # Explicit HCCL_OP_EXPANSION_MODE=AIV and hcclOpExpansionMode=4 pass through cleanly everywhere.
    assert decode_hccl_expansion_mode("AIV", "A5") == ("AIV", False)
    assert decode_hccl_expansion_mode(4, "A5") == ("AIV", True)
    assert decode_hccl_expansion_mode("4", "A5") == ("AIV", True)
    assert decode_hccl_expansion_mode(6, "A5") == ("CCU_SCHED", False)
    assert parse_launch_hccl_mode("AIV", "env.hccl_op_expansion_mode") == "AIV"
    assert parse_launch_hccl_mode(4, "env.hccl_op_expansion_mode") == "AIV"
    assert parse_launch_hccl_mode(6, "env.hccl_op_expansion_mode") == "CCU_SCHED"

    for env_map, expected_mode in (
        ({}, UNSET),
        ({"HCCL_OP_EXPANSION_MODE": "AIV"}, "AIV"),
        ({"hcclOpExpansionMode": "4"}, "AIV"),
        ({"HCCL_OP_EXPANSION_MODE": "CCU_SCHED"}, "CCU_SCHED"),
    ):
        state = LaunchBuildState()
        apply_env_vars(state, env_map, "launch_env")
        assert state.env.hccl_op_expansion_mode == expected_mode

    spec_aiv, receipt_aiv = from_launch(
        'export HCCL_OP_EXPANSION_MODE="AIV"\nvllm serve qwen3-32b --tensor-parallel-size 8',
        hardware=_SKU_A5_950DT,
        admission_tier="structural_probe",
    )
    assert spec_aiv.env.hccl_op_expansion_mode == "AIV"
    assert receipt_aiv.unconsumed_flags == ()
    scen_aiv = resolve_scenario(spec_aiv, enforce_production_admission=False)
    case_aiv = resolve_deployment(scen_aiv).as_case()
    rt_aiv = resolve_runtime_env_semantics(case_aiv.runtime, "A5")
    assert (rt_aiv.hccl_op_expansion_mode, rt_aiv.hccl_op_expansion_origin) == ("AIV", "env_explicit")

    spec_enum4, receipt_enum4 = from_launch(
        "export hcclOpExpansionMode=4\nvllm serve qwen3-32b --tensor-parallel-size 8",
        hardware=_SKU_A5_950DT,
        admission_tier="structural_probe",
    )
    assert spec_enum4.env.hccl_op_expansion_mode == "AIV"
    assert receipt_enum4.unconsumed_flags == ()
    scen_enum4 = resolve_scenario(spec_enum4, enforce_production_admission=False)
    case_enum4 = resolve_deployment(scen_enum4).as_case()
    rt_enum4 = resolve_runtime_env_semantics(case_enum4.runtime, "A5")
    assert (rt_enum4.hccl_op_expansion_mode, rt_enum4.hccl_op_expansion_origin) == ("AIV", "env_explicit")

    # A5 stack policy selects AICPU_TS. Bare hardware retains the architectural CCU default.
    spec_default, receipt_default = from_launch(
        "vllm serve qwen3-32b --tensor-parallel-size 8",
        hardware=_SKU_A5_950DT,
        admission_tier="structural_probe",
    )
    assert spec_default.env.hccl_op_expansion_mode is UNSET
    assert receipt_default.unconsumed_flags == ()
    scen_default = resolve_scenario(spec_default, enforce_production_admission=False)
    case_default = resolve_deployment(scen_default).as_case()
    rt_default = resolve_runtime_env_semantics(case_default.runtime, "A5")
    assert (rt_default.hccl_op_expansion_mode, rt_default.hccl_op_expansion_origin) == (ExecutorMode.AI_CPU.value, ExpansionOrigin.STACK_POLICY.value)

    hw_rt_default = resolve_runtime_env_semantics(Software(), "A5")
    assert (hw_rt_default.hccl_op_expansion_mode, hw_rt_default.hccl_op_expansion_origin) == ("CCU_SCHED", "arch_default")
    hw_rt_enum4 = resolve_runtime_env_semantics(
        Software(environment=Slot.of(replace(Software().environment_declaration, expansion_mode="4"))),
        "A5",
    )
    assert (hw_rt_enum4.hccl_op_expansion_mode, hw_rt_enum4.hccl_op_expansion_origin) == ("AIV", "env_explicit")

    spec_ccu, _ = from_launch(
        'export HCCL_OP_EXPANSION_MODE="CCU_SCHED"\nvllm serve qwen3-32b --tensor-parallel-size 8',
        hardware=_SKU_A5_950DT,
        admission_tier="structural_probe",
    )
    scen_ccu = resolve_scenario(spec_ccu, enforce_production_admission=False)
    case_ccu = resolve_deployment(scen_ccu).as_case()
    rt_ccu = resolve_runtime_env_semantics(case_ccu.runtime, "A5")
    assert (rt_ccu.hccl_op_expansion_mode, rt_ccu.hccl_op_expansion_origin) == ("CCU_SCHED", "env_explicit")


def test_a5_aiv_selector_engine_isolation_and_never_borrows_ccu_sched_15_92us() -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    route2 = resolve_fabric_route(hw, _group(hw, (0, 1)), local_die=0)
    op_aiv = _coll_op(hw, "allreduce", 4096, ranks=(0, 1), mode="AIV")

    # selector_engine.cc:96-104: AIV -> {AIV, AICPU_TS}; AIV_ONLY rejects instead of CCU fallback.
    assert resolve_hccl_executor(op_aiv, hw, route2, collective="allreduce", payload_bytes=4096, dtype="bf16") == "aiv"
    assert resolve_hccl_executor(op_aiv, hw, route2, collective="allreduce", payload_bytes=4096, dtype="bf16", reduce_op="prod") == "aicpu_sdma"
    with pytest.raises(ModelingError, match="hccl_executor_strict_only_rejected"):
        resolve_hccl_executor(op_aiv, hw, route2, collective="allreduce", payload_bytes=4096, dtype="bf16", reduce_op="prod", strict_only=True)

    # A5 AIV uses clean Round-2 2P AR 11.71us / AG 9.54us / RS 8.90us — NEVER CCU_SCHED 15.92us.
    ar_aiv = COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allreduce", 4096, ranks=(0, 1), mode="AIV"), hw)
    ag_aiv = COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allgather", 4096, ranks=(0, 1), mode="AIV"), hw)
    rs_aiv = COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "reduce_scatter", 4096, ranks=(0, 1), mode="AIV"), hw)
    ar_ccu = COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allreduce", 4096, ranks=(0, 1), mode="CCU_SCHED"), hw)

    assert _program_wire_plus_ctrl_us(ar_aiv) == pytest.approx(11.70802349, rel=1e-3)
    assert _program_wire_plus_ctrl_us(ag_aiv) == pytest.approx(9.54280468, rel=1e-3)
    assert _program_wire_plus_ctrl_us(rs_aiv) == pytest.approx(8.89532035, rel=1e-3)
    assert _program_wire_plus_ctrl_us(ar_aiv) < _CCU_SCHED_2P_AR_US
    assert _program_wire_plus_ctrl_us(rs_aiv) < 10.0

    ccu_ctrl_us = sum(s.latency_ms for s in ar_ccu.stages if s.stage_role in {StageRole.CCU_PRESYNC, StageRole.CCU_POSTSYNC}) * 1_000.0
    assert ccu_ctrl_us == pytest.approx(_CCU_SCHED_2P_AR_US, rel=1e-3)


@pytest.mark.parametrize(
    ("ranks_n", "collective", "capture", "expected_us"),
    [
        (2, "allreduce", "aclgraph_full", 11.70802349),
        (2, "allgather", "aclgraph_full", 9.54280468),
        (2, "reduce_scatter", "aclgraph_full", 8.89532035),
        (4, "allreduce", "aclgraph_full", 14.15996486),
        (4, "allgather", "aclgraph_full", 9.70794959),
        (4, "reduce_scatter", "aclgraph_full", 10.37687482),
        (8, "allreduce", "aclgraph_full", 18.46953947),
        (8, "allgather", "aclgraph_full", 10.16213326),
        (8, "reduce_scatter", "aclgraph_full", 11.62541006),
        (2, "allreduce", "eager", 9.41250008),
        (2, "allgather", "eager", 8.57724994),
        (2, "reduce_scatter", "eager", 7.24742189),
        (4, "allreduce", "eager", 11.93403127),
        (4, "allgather", "eager", 8.69298447),
        (4, "reduce_scatter", "eager", 8.46598437),
        (8, "allreduce", "eager", 16.57648385),
        (8, "allgather", "eager", 9.28198453),
        (8, "reduce_scatter", "eager", 10.10403084),
    ],
)
def test_a5_aiv_grid_18_cell_startup_matrix(
    ranks_n: int,
    collective: Literal["allreduce", "allgather", "reduce_scatter"],
    capture: Literal["aclgraph_full", "eager"],
    expected_us: float,
) -> None:
    hw = resolve_hardware_env(_SKU_A5_950DT)
    ranks = tuple(range(ranks_n))
    prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw, collective, 4096, ranks=ranks, mode="AIV", capture=capture), hw,
    )
    assert _program_wire_plus_ctrl_us(prog) == pytest.approx(expected_us, rel=2e-3)
    if capture == "aclgraph_full":
        route = resolve_fabric_route(hw, _group(hw, ranks), local_die=0)
        forced_curve = lookup_aiv_grid_curve(hw, route, collective, captured=True, forced_only=True)
        assert forced_curve.present
        assert forced_curve.value.startup_4kb_us == pytest.approx(_R2_FORCED_4KB_US[(ranks_n, collective)], rel=1e-4)


def test_a5_aiv_p19_status_sync_floor_and_log_interpolated_ramp_conservation() -> None:
    # 1. Clean 3-stage conservation: P19 push RTT (2.06444 us) anchors prepare_us, and elevated status_sync_ns
    # caps prepare_us at T_event without double-billing above max(T_event, T_physical).
    hw = resolve_hardware_env(_SKU_A5_950DT)
    rs_clean = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw, "reduce_scatter", 4096, ranks=(0, 1), mode="AIV"), hw,
    )
    prep_clean = next(s for s in rs_clean.stages if s.stage_role is StageRole.RANK_BARRIER)
    assert prep_clean.latency_ms * 1_000.0 == pytest.approx(_P19_STATUS_SYNC_NS / 1_000.0, rel=1e-4)
    assert _program_wire_plus_ctrl_us(rs_clean) == pytest.approx(8.89532035, rel=1e-3)

    hw_high_sync = resolve_hardware_env(_SKU_A5_950DT, primitive_table=Slot.of(_a5_table_with_status_sync(15_000.0)))
    rs_hi = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw_high_sync, "reduce_scatter", 4096, ranks=(0, 1), mode="AIV"), hw_high_sync,
    )
    prep_hi = next(s for s in rs_hi.stages if s.stage_role is StageRole.RANK_BARRIER)
    assert prep_hi.latency_ms * 1_000.0 == pytest.approx(8.89532035, rel=1e-3)
    assert _program_wire_plus_ctrl_us(rs_hi) == pytest.approx(8.95828771, rel=1e-2)

    # 2. Log-interpolation across measured R2 2P AR aclgraph_env points, intermediate midpoint, and busbw extrapolation.
    ar2_points = {
        4096: 11.70802349, 16384: 12.300996, 65536: 15.09294,
        262144: 30.59485, 1048576: 90.91859, 2097152: 74.12797,
    }
    for size, expected_us in ar2_points.items():
        prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _coll_op(hw, "allreduce", size, ranks=(0, 1), mode="AIV"), hw,
        )
        assert _program_wire_plus_ctrl_us(prog) == pytest.approx(expected_us, rel=2e-3)
        assert prog.total_work.hccl_bytes == size

    # Intermediate log2 midpoint (512 KiB between 256 KiB and 1 MiB) strictly interpolates.
    t_256k = _program_wire_plus_ctrl_us(COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allreduce", 262144, ranks=(0, 1)), hw))
    t_512k = _program_wire_plus_ctrl_us(COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allreduce", 524288, ranks=(0, 1)), hw))
    t_1m = _program_wire_plus_ctrl_us(COLLECTIVES_DESCRIPTOR.kernel.build_program(_coll_op(hw, "allreduce", 1048576, ranks=(0, 1)), hw))
    assert t_256k < t_512k < t_1m

    # Above aclgraph_env curve max (8 MiB > 2 MiB on 8P): extrapolates linearly via peak sealed busbw (102.1747 GB/s).
    prog_8m = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _coll_op(hw, "allreduce", 8 * 1024 * 1024, ranks=tuple(range(8)), mode="AIV"), hw,
    )
    expected_8m_us = (8 * 1024 * 1024 * 1.75) / (102.1747 * 1_000.0)
    assert _program_wire_plus_ctrl_us(prog_8m) == pytest.approx(expected_8m_us, rel=1e-2)

    # 3. Verify bind_collective_service exposes separate aclgraph_env / aclgraph_full / queued_device curves.
    route8 = resolve_fabric_route(hw, _group(hw, tuple(range(8))), local_die=0)
    b_env = bind_collective_service(hw, route8, "aiv", "allreduce", captured=True, forced_only=False)
    b_forced = bind_collective_service(hw, route8, "aiv", "allreduce", captured=True, forced_only=True)
    b_eager = bind_collective_service(hw, route8, "aiv", "allreduce", captured=False)
    assert b_env.aiv_grid_curve.present and b_forced.aiv_grid_curve.present and b_eager.aiv_grid_curve.present
    assert b_env.startup_blocked_us == pytest.approx(_P19_STATUS_SYNC_NS / 1_000.0)
    assert b_eager.startup_eager_us == pytest.approx(_P19_STATUS_SYNC_NS / 1_000.0)
    assert b_env.aiv_grid_curve.value.startup_4kb_us == pytest.approx(18.46953947, rel=1e-4)
    assert b_forced.aiv_grid_curve.value.startup_4kb_us == pytest.approx(18.44241843, rel=1e-4)
    assert b_eager.aiv_grid_curve.value.startup_4kb_us == pytest.approx(16.57648385, rel=1e-4)
