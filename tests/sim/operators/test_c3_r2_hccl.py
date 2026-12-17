# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Campaign 3 R2 Package #2: P18/P19 schema+sealer, explicit AIV provenance, selector & 3-stage conservation."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.sim.hub.hardware_env import (
    decode_hccl_expansion_mode,
    hccl_aiv_expansion_grid,
    p19_status_sync_ns,
    resolve_hardware_env,
    resolve_runtime_env_semantics,
)
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, StageRole
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.op_enums import ExecutorMode
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    SelectorCostSegment,
    WireExchangeOptions,
    compute_slice_schedule,
    emit_wire_exchange_stages,
    evaluate_selector_cost,
    is_aiv_oneshot_allreduce,
    lookup_aiv_grid_curve,
    plan_aiv_three_stage_budget,
    query_ub_util,
    resolve_fabric_route,
    resolve_hccl_executor,
    select_a5_ub_collective_algorithm,
)
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.primitives import load_primitives
from mindie_agent.sim.primitives.schema import (
    MAX_CALIBRATED_CV_PCT,
    PrimitiveTable,
    UncertaintyBand,
    validate_strict_calibrated_band,
)
from mindie_agent.sim.primitives.sealer import (
    build_primitive_table_with_diagnostics,
    seal_p18_p19_candidates,
    update_manifest,
)
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import decode_json_object, plain_json_object
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.spec import UNSET
from mindie_agent.sim.spec.launch import from_launch
from mindie_agent.sim.spec.launch_flags import (
    LaunchBuildState,
    apply_env_vars,
    parse_launch_hccl_mode,
)
from tests.sim._support.modes import ExpansionOrigin

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PRIMITIVES_DIR = _REPO_ROOT / "mindie_agent" / "sim" / "_data" / "primitives"
_L4_DELTAS = _REPO_ROOT / "scripts" / "ci" / "l4_asset_deltas.json"
_CANDIDATES_DIR = Path("/Volumes/data/mindie_tmp/c3-r2-phys.77mmdu4f")
_A5_SKU = "Ascend950DT_9582"
_A3_SKU = "Ascend910_9382"
_MIB = 1024 * 1024
_KIB = 1024
_P19_PUSH_RTT_NS = 2064.435547
_P19_PEER_BPS = 50104691020.74305


_HCCL_SYM = {
    "allreduce": "HcclAllReduce",
    "allgather": "HcclAllGather",
    "reduce_scatter": "HcclReduceScatter",
    "alltoall": "HcclAlltoAll",
    "alltoallv": "HcclAlltoAllV",
}


def _op(
    collective: str,
    payload_bytes: int,
    *,
    ranks: tuple[int, ...] = (0, 1),
    rank: int = 0,
    mode: str | None = "AIV",
    capture: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "aclgraph_full",
    tier: str = "d2d_intra_node",
    transport: str = "HCCS",
    matrix: tuple[tuple[float, ...], ...] = (),
    chunk: int = 0,
    remote_signal: bool = False,
) -> PhysicalKernelOp:
    spec = CollectiveKernelSpec(
        collective=collective,  # type: ignore[arg-type]
        payload_bytes=payload_bytes,
        payload_matrix_bytes=matrix,
        dtype=DTypeCode.BF16,
        chunk_bytes=chunk,
        remote_signal_enabled=remote_signal,
    )
    abi = ResolvedAbiCapability(
        collective, _HCCL_SYM[collective], True, EMPTY_SLOT, "hccl", "caller", EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode) if mode is not None else EMPTY_SLOT,  # type: ignore[arg-type]
    )
    group = HcclCommGroup("g", ranks, transport, fabric_tier=tier)  # type: ignore[arg-type]
    return PhysicalKernelOp(
        (0, 0, ranks[rank], collective), (collective,), "collectives", abi, (), (), spec, 0,
        Slot.of(group), 0, capture, (), (),
    )


def _bundled_p18_p19_candidates() -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    """Extract real-hardware P19/P18 candidate payloads from the committed sealed A5 table."""
    table_raw = json.loads((_PRIMITIVES_DIR / "arch35_a5_950dt.json").read_text(encoding="utf-8"))
    p19_candidate: dict[str, object] = table_raw["primitives"]["P19_direct_peer_window"]
    p18_params = table_raw["primitives"]["P18_hccl_collective_band"]["parameters"]
    grid = p18_params["aiv_expansion_grid"]
    evidence = p18_params["curve_evidence"]
    graph_obs: list[dict[str, object]] = []
    env_pts: list[dict[str, object]] = []
    env_fallbacks: list[dict[str, object]] = []
    queued_obs: list[dict[str, object]] = []
    queued_policy = "AIV_ONLY"
    for tier in grid["tiers"].values():
        world = int(tier["world_size"])
        for op_name, caps in tier["ops"].items():
            for cap_name, cell in caps.items():
                if cap_name == "queued_device":
                    queued_policy = str(cell["policy"])
                for size_key, point in cell["points"].items():
                    row: dict[str, object] = {"world": world, "op": op_name, "bytes": int(size_key), **point}
                    if cap_name == "aclgraph_full":
                        graph_obs.append(row)
                    elif cap_name == "aclgraph_env":
                        env_pts.append(row)
                    elif cap_name == "queued_device":
                        queued_obs.append(row)
                for size_key, point in cell.get("non_aiv_fallbacks", {}).items():
                    if cap_name == "aclgraph_env":
                        env_fallbacks.append({"world": world, "op": op_name, "bytes": int(size_key), **point})
    p18_graph: dict[str, object] = {
        "scope": {
            "sku": grid["sku"],
            "cann": grid["cann_version"],
            "dtype": grid["dtype"],
            "allow_arch_default": grid["allow_arch_default"],
            "comm_config": grid["forced_comm_config"],
        },
        "parameters_fragment": {
            "curve_evidence": {"r2_950dt_pg4": evidence["r2_950dt_pg4"]},
            "curves_by_topology": {},
        },
        "observations": graph_obs,
    }
    p18_env: dict[str, object] = {
        "source": evidence["r2_950dt_aiv_env"]["capture_uri"],
        "points": env_pts,
        "non_aiv_control": env_fallbacks,
    }
    p18_queued: dict[str, object] = {
        "evidence": evidence["r2_950dt_aiv_queued"]["capture_uri"],
        "policy": queued_policy,
        "observations": queued_obs,
    }
    return p19_candidate, p18_graph, p18_env, p18_queued


def _sealed_a5_table(tmp_path: Path) -> tuple[PrimitiveTable, Path]:
    """Seal real pure-hardware P19 + P18 candidates into a temp copy of bundled primitives."""
    dest_dir = tmp_path / "primitives"
    shutil.copytree(_PRIMITIVES_DIR, dest_dir)
    table_path = dest_dir / "arch35_a5_950dt.json"
    manifest_path = dest_dir / "manifest.json"
    l4_path = tmp_path / "l4_asset_deltas.json"
    shutil.copy2(_L4_DELTAS, l4_path)
    p19_raw, p18_graph_raw, p18_env_raw, p18_queued_raw = _bundled_p18_p19_candidates()
    sealed = seal_p18_p19_candidates(
        decode_json_object(table_path.read_text(encoding="utf-8")),
        p19_candidate=decode_json_object(json.dumps(p19_raw)),
        p18_graph=decode_json_object(json.dumps(p18_graph_raw)),
        p18_env=decode_json_object(json.dumps(p18_env_raw)),
        p18_queued=decode_json_object(json.dumps(p18_queued_raw)),
    )
    table_path.write_text(json.dumps(plain_json_object(sealed), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    update_manifest(manifest_path, table_path, sealed, l4_deltas_path=Slot.of(l4_path))
    return load_primitives(_A5_SKU, primitives_dir=Slot.of(dest_dir)), dest_dir


def _wire_cut_us(program: LeafExecutionProgram) -> float:
    total = 0.0
    for stage in program.stages:
        if stage.stage_role is StageRole.WIRE_EXCHANGE:
            busiest = max((t.amount for t in stage.work.extended if t.pipe in ("hccl_tx", "hccl_rx")), default=0.0)
            cap = next((c.max_rate for c in stage.caps if c.pipe == "hccl"), 0.0)
            if busiest > 0.0 and cap > 0.0:
                total += busiest * 1_000.0 / cap
    return total


def _stage_latency_us(program: LeafExecutionProgram) -> float:
    return sum(st.latency_ms * 1_000.0 for st in program.stages)


# ---------------------------------------------------------------------------
# 1. Open-Source SelectorEngine Cost Math & Exact 2-Byte Boundary Pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world,oneshot_bytes,twoshot_bytes",
    [(2, 1_095_652, 1_095_654), (4, 51_546, 51_548), (8, 31_272, 31_274)],
)
def test_selector_exact_2b_oneshot_to_twoshot_flips(
    world: int, oneshot_bytes: int, twoshot_bytes: int,
) -> None:
    hw = resolve_hardware_env(_A5_SKU)
    ranks = tuple(range(world))
    route = resolve_fabric_route(hw, HcclCommGroup("g", ranks, "HCCS", fabric_tier="d2d_intra_node"), local_die=0)

    dec_one = select_a5_ub_collective_algorithm(route, "allreduce", oneshot_bytes)
    dec_two = select_a5_ub_collective_algorithm(route, "allreduce", twoshot_bytes)
    assert dec_one.algorithm_name == "AivAllReduceSoleMeshOneShot"
    assert dec_two.algorithm_name == "AivAllReduceSoleMeshTwoShot"
    assert is_aiv_oneshot_allreduce(route, oneshot_bytes) is True
    assert is_aiv_oneshot_allreduce(route, twoshot_bytes) is False

    prog_one = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _op("allreduce", oneshot_bytes, ranks=ranks, mode="AIV"), hw,
    )
    prog_two = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _op("allreduce", twoshot_bytes, ranks=ranks, mode="AIV"), hw,
    )
    assert len([s for s in prog_one.stages if s.stage_role is StageRole.WIRE_EXCHANGE]) == 1
    assert len([s for s in prog_two.stages if s.stage_role is StageRole.WIRE_EXCHANGE]) == 2


def test_selector_matches_hardware_selector_cases_and_cost_table_rules() -> None:
    cases_path = _CANDIDATES_DIR / "selector_cases.json"
    hw = resolve_hardware_env(_A5_SKU)
    if cases_path.is_file():
        cases = json.loads(cases_path.read_text(encoding="utf-8"))["checks"]
        for row in cases:
            ranks = tuple(range(int(row["world"])))
            route = resolve_fabric_route(hw, HcclCommGroup("g", ranks, "HCCS", fabric_tier="d2d_intra_node"), local_die=0)
            dec = select_a5_ub_collective_algorithm(route, "allreduce", int(row["bytes"]))
            assert dec.algorithm_name == row["alg"]

    # First strictly-greater upper bound lookup: 1 MiB - 1 -> 0.7135 bucket; 1 MiB -> 0.7758 bucket.
    u_below = query_ub_util(_MIB - 1, is_mesh=True, is_aiv=False)
    u_at = query_ub_util(_MIB, is_mesh=True, is_aiv=False)
    assert u_below == pytest.approx(0.7135)
    assert u_at == pytest.approx(0.7758)
    assert query_ub_util(_MIB - 1, is_mesh=True, is_aiv=True) == pytest.approx(0.7135 / 0.85 * 0.65)
    # CLOS AllGather < 1 MiB clamps to 1 MiB bucket.
    assert query_ub_util(64 * _KIB, is_mesh=False, is_aiv=False, is_allgather=True) == pytest.approx(0.3)

    # B_eff = max(0, B - savedB) applies ONLY when support_symmetric_memory=True; group max/sum vs sum(D_i).
    seg_a = SelectorCostSegment(a=1.0 / 56e9, b=2.0 / 1400e9, saved_b=1.0 / 1400e9, b_red=1.0 / 900e9, c=2e-6, d=1e-6)
    seg_b = SelectorCostSegment(a=0.0, b=1.0 / 1400e9, saved_b=5.0 / 1400e9, c=5e-6, d=50e-6)
    cost_nosym = evaluate_selector_cost((seg_a,), _MIB, is_mesh=True, is_aiv=False, support_symmetric_memory=False)
    cost_sym = evaluate_selector_cost((seg_a,), _MIB, is_mesh=True, is_aiv=False, support_symmetric_memory=True)
    assert cost_nosym - cost_sym == pytest.approx(_MIB / 1400e9)
    # Clamping max(0, B - savedB) prevents negative bandwidth cost; sum(D_i) dominates when larger.
    cost_d_floor = evaluate_selector_cost(
        (seg_a, seg_b), 4096, is_mesh=True, is_aiv=False, support_symmetric_memory=True,
        group_sizes=(2,), group_agg_modes=("max",),
    )
    assert cost_d_floor == pytest.approx(51e-6)


def test_selector_2p_2mib_ag_aicpu_fallback_and_forced_2p_4mib_rs() -> None:
    hw = resolve_hardware_env(_A5_SKU)
    route2 = resolve_fabric_route(hw, HcclCommGroup("g", (0, 1), "HCCS", fabric_tier="d2d_intra_node"), local_die=0)
    route4 = resolve_fabric_route(hw, HcclCommGroup("g", (0, 1, 2, 3), "HCCS", fabric_tier="d2d_intra_node"), local_die=0)
    route8 = resolve_fabric_route(hw, HcclCommGroup("g", tuple(range(8)), "HCCS", fabric_tier="d2d_intra_node"), local_die=0)

    # 2P 2MiB AG (per-rank input shard = 1MiB) falls back to AICPU_TS under auto AIV, stays AIV if strict_only.
    op_ag_2m = _op("allgather", _MIB, ranks=(0, 1), mode="AIV")
    assert resolve_hccl_executor(op_ag_2m, hw, route2, collective="allgather", payload_bytes=_MIB, dtype="bf16") == "aicpu_sdma"
    assert resolve_hccl_executor(op_ag_2m, hw, route2, collective="allgather", payload_bytes=_MIB, dtype="bf16", strict_only=True) == "aiv"
    # Smaller 2P (1MiB total = 512KiB shard), 4P (2MiB total), 8P (4MiB total) remain AIV.
    assert resolve_hccl_executor(_op("allgather", 512 * _KIB, ranks=(0, 1)), hw, route2, collective="allgather", payload_bytes=512 * _KIB, dtype="bf16") == "aiv"
    assert resolve_hccl_executor(_op("allgather", 512 * _KIB, ranks=(0, 1, 2, 3)), hw, route4, collective="allgather", payload_bytes=512 * _KIB, dtype="bf16") == "aiv"
    assert resolve_hccl_executor(_op("allgather", 512 * _KIB, ranks=tuple(range(8))), hw, route8, collective="allgather", payload_bytes=512 * _KIB, dtype="bf16") == "aiv"

    # Forced 2P 4MiB & 8MiB RS under strict_only=True stay AIV; auto 2P 8MiB RS falls back to AICPU_TS.
    op_rs_4m = _op("reduce_scatter", 4 * _MIB, ranks=(0, 1), mode="AIV")
    op_rs_8m = _op("reduce_scatter", 8 * _MIB, ranks=(0, 1), mode="AIV")
    assert resolve_hccl_executor(op_rs_4m, hw, route2, collective="reduce_scatter", payload_bytes=4 * _MIB, dtype="bf16", strict_only=True) == "aiv"
    assert resolve_hccl_executor(op_rs_8m, hw, route2, collective="reduce_scatter", payload_bytes=8 * _MIB, dtype="bf16", strict_only=True) == "aiv"
    assert resolve_hccl_executor(op_rs_8m, hw, route2, collective="reduce_scatter", payload_bytes=8 * _MIB, dtype="bf16", strict_only=False) == "aicpu_sdma"


# ---------------------------------------------------------------------------
# 2. Explicit HCCL Expansion Provenance (Undo c597f8c6 Auto-Switch)
# ---------------------------------------------------------------------------


def test_explicit_hccl_expansion_provenance_no_arch_auto_switch(tmp_path: Path) -> None:
    # Enum mapping: 4 -> forced AIV, 6 -> CCU_SCHED (NEVER forced AIV!), 0 -> default.
    assert decode_hccl_expansion_mode(4, "A5") == ("AIV", True)
    assert decode_hccl_expansion_mode("4", "A5") == ("AIV", True)
    assert decode_hccl_expansion_mode(3, "A5") == ("AIV", False)
    assert decode_hccl_expansion_mode("AIV", "A5") == ("AIV", False)
    assert decode_hccl_expansion_mode(6, "A5") == ("CCU_SCHED", False)
    assert decode_hccl_expansion_mode(0, "A5") == ("CCU_SCHED", False)

    # Even with a cleanly resealed P18 AIV grid, default A5 hardware env stays CCU_SCHED.
    table, _ = _sealed_a5_table(tmp_path)
    hw_default = resolve_hardware_env(_A5_SKU, primitive_table=Slot.of(table))
    assert hw_default.runtime_env.value.hccl_op_expansion_mode == "CCU_SCHED"
    assert hw_default.runtime_env.value.hccl_op_expansion_origin == "arch_default"

    # Explicit AIV (string or enum 4) propagates cleanly through Software, launch flags, and scenario resolution.
    rt_explicit = resolve_runtime_env_semantics(
        Software(environment=Slot.of(replace(Software().environment_declaration, expansion_mode="4"))),
        "A5",
    )
    assert (rt_explicit.hccl_op_expansion_mode, rt_explicit.hccl_op_expansion_origin) == ("AIV", "env_explicit")
    assert parse_launch_hccl_mode(4, "env.hccl_op_expansion_mode") == "AIV"
    assert parse_launch_hccl_mode(6, "env.hccl_op_expansion_mode") == "CCU_SCHED"
    assert parse_launch_hccl_mode(0, "env.hccl_op_expansion_mode") is None

    for env_map, expected_mode in (
        ({}, UNSET),
        ({"hcclOpExpansionMode": "4"}, "AIV"),
        ({"hcclOpExpansionMode": "6"}, "CCU_SCHED"),
    ):
        state = LaunchBuildState()
        apply_env_vars(state, env_map, "launch_env")
        assert state.env.hccl_op_expansion_mode == expected_mode

    spec_default, receipt_default = from_launch(
        "vllm serve glm-5 --tensor-parallel-size 8",
        hardware=_A5_SKU,
        admission_tier="structural_probe",
    )
    assert spec_default.env.hccl_op_expansion_mode is UNSET
    assert receipt_default.unconsumed_flags == ()
    scen_default = resolve_scenario(spec_default, enforce_production_admission=False)
    case_default = resolve_deployment(scen_default).as_case()
    rt_default = resolve_runtime_env_semantics(case_default.runtime, "A5")
    assert scen_default.moe_comm.hccl_op_expansion_mode == ExecutorMode.AI_CPU.value
    assert (rt_default.hccl_op_expansion_mode, rt_default.hccl_op_expansion_origin) == (ExecutorMode.AI_CPU.value, ExpansionOrigin.STACK_POLICY.value)

    spec_enum4, receipt_enum4 = from_launch(
        "export hcclOpExpansionMode=4\nvllm serve glm-5 --tensor-parallel-size 8",
        hardware=_A5_SKU,
        admission_tier="structural_probe",
    )
    assert spec_enum4.env.hccl_op_expansion_mode == "AIV"
    assert receipt_enum4.unconsumed_flags == ()
    scen_enum4 = resolve_scenario(spec_enum4, enforce_production_admission=False)
    case_enum4 = resolve_deployment(scen_enum4).as_case()
    rt_enum4 = resolve_runtime_env_semantics(case_enum4.runtime, "A5")
    assert scen_enum4.moe_comm.hccl_op_expansion_mode == "AIV"
    assert (rt_enum4.hccl_op_expansion_mode, rt_enum4.hccl_op_expansion_origin) == ("AIV", "env_explicit")

    spec_enum6, _ = from_launch(
        "export hcclOpExpansionMode=6\nvllm serve glm-5 --tensor-parallel-size 8",
        hardware=_A5_SKU,
        admission_tier="structural_probe",
    )
    scen_enum6 = resolve_scenario(spec_enum6, enforce_production_admission=False)
    case_enum6 = resolve_deployment(scen_enum6).as_case()
    rt_enum6 = resolve_runtime_env_semantics(case_enum6.runtime, "A5")
    assert (rt_enum6.hccl_op_expansion_mode, rt_enum6.hccl_op_expansion_origin) == ("CCU_SCHED", "env_explicit")

    # Ordered oracle explicit provenance helper retains default when unrecorded and decodes enum 4/6.
    sys.path.insert(0, str(_REPO_ROOT / "scripts" / "dev"))
    try:
        import glm53_flash_ordered_oracle as oracle_mod
    finally:
        sys.path.pop(0)
    assert oracle_mod._explicit_hccl_expansion({}, _A5_SKU) is None
    assert oracle_mod._explicit_hccl_expansion({"hccl_comm_config": {"hcclOpExpansionMode": 4}}, _A5_SKU) == ("AIV", True, "capture_meta.hccl_comm_config.hcclOpExpansionMode")
    assert oracle_mod._explicit_hccl_expansion({"env": {"HCCL_OP_EXPANSION_MODE": "AIV"}}, _A5_SKU) == ("AIV", False, "capture_meta.env.HCCL_OP_EXPANSION_MODE")
    assert oracle_mod._explicit_hccl_expansion({"hccl_comm_config": {"hcclOpExpansionMode": 6}}, _A5_SKU) == ("CCU_SCHED", False, "capture_meta.hccl_comm_config.hcclOpExpansionMode")


# ---------------------------------------------------------------------------
# 3. 3-Stage Conservation, Zero Double-Billing, Chunking, Overlap & Scope Guard
# ---------------------------------------------------------------------------


def test_three_stage_conservation_zero_double_billing_and_scope_guard(tmp_path: Path) -> None:
    table, _ = _sealed_a5_table(tmp_path)
    hw_sealed = resolve_hardware_env(_A5_SKU, primitive_table=Slot.of(table))
    hw_bundled = resolve_hardware_env(_A5_SKU)

    # Strict P19 Scope Guard: 2.06444 us full no-backoff push RTT undivided on intra-node UB; NEVER leaks onto RoCE!
    assert p19_status_sync_ns(table) == pytest.approx(_P19_PUSH_RTT_NS)
    route2 = resolve_fabric_route(hw_sealed, HcclCommGroup("g", (0, 1), "HCCS", fabric_tier="d2d_intra_node"), local_die=0)
    route_roce = resolve_fabric_route(hw_sealed, HcclCommGroup("g", (0, 8), "RoCE", fabric_tier="d2d_inter_node"), local_die=0)
    assert route2.status_sync_us == pytest.approx(_P19_PUSH_RTT_NS / 1_000.0)
    assert route_roce.status_sync_us == pytest.approx(2.0 * route_roce.physical_hop_us)

    # Verify exact 3-stage conservation T = max(T_event, T_physical) across AR (512B/OneShot/TwoShot), AG, RS.
    cases: tuple[tuple[str, int, tuple[int, ...], Literal["aclgraph_full", "eager"]], ...] = (
        ("allreduce", 512, (0, 1), "aclgraph_full"),
        ("allreduce", 64 * _KIB, (0, 1), "aclgraph_full"),
        ("allreduce", 2 * _MIB, (0, 1), "aclgraph_full"),
        ("allreduce", 64 * _KIB, (0, 1, 2, 3), "eager"),
        ("allgather", 32 * _KIB, (0, 1), "aclgraph_full"),
        ("allgather", 512 * _KIB, (0, 1), "aclgraph_full"),
        ("reduce_scatter", 64 * _KIB, (0, 1), "aclgraph_full"),
    )
    for collective, payload, ranks, capture in cases:
        op = _op(collective, payload, ranks=ranks, mode="AIV", capture=capture)
        prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(op, hw_sealed)
        route = resolve_fabric_route(hw_sealed, op.hccl_group.value, local_die=0)
        captured = capture == "aclgraph_full"
        curve = lookup_aiv_grid_curve(hw_sealed, route, collective, captured=captured)  # type: ignore[arg-type]
        assert curve.present
        bound_route = replace(route, aiv_grid_curve=curve)
        budget = plan_aiv_three_stage_budget(bound_route, collective, payload, 0.0)  # type: ignore[arg-type]
        wires = [s for s in prog.stages if s.stage_role is StageRole.WIRE_EXCHANGE]
        assert wires and all(w.latency_ms == 0.0 for w in wires)
        total_modeled_us = _stage_latency_us(prog) + _wire_cut_us(prog)
        assert total_modeled_us == pytest.approx(max(budget.event_target_us, budget.physical_floor_us), rel=1e-4)
        # 512B AR MUST NOT be inflated up to the 4KiB startup floor (~11.71 us)!
        if collective == "allreduce" and payload == 512:
            assert total_modeled_us < curve.value.startup_4kb_us

    # Physical-limited dominance: degrade service_bw so T_physical > T_event -> T == T_physical.
    curve2 = lookup_aiv_grid_curve(hw_sealed, route2, "allreduce", captured=True)
    assert curve2.present
    slow_route = replace(route2, aiv_grid_curve=curve2)
    phys_dom = plan_aiv_three_stage_budget(slow_route, "allreduce", 64 * _KIB, 500.0)
    assert phys_dom.total_us == pytest.approx(phys_dom.physical_floor_us)
    assert phys_dom.total_us > phys_dom.event_target_us

    # Multi-slice AIV collective pays single-owner status sync ONCE and publish+confirm ONCE.
    multi_op = _op("allreduce", 2 * _MIB, ranks=(0, 1, 2, 3), mode="AIV", capture="aclgraph_full", chunk=512 * _KIB)
    multi_prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(multi_op, hw_sealed)
    assert len([s for s in multi_prog.stages if s.stage_role is StageRole.WIRE_EXCHANGE]) == 8
    barriers = [s for s in multi_prog.stages if s.stage_role is StageRole.RANK_BARRIER]
    assert len(barriers) == 1
    red_latencies = [s.latency_ms for s in multi_prog.stages if s.stage_role is StageRole.WIRE_REDUCE]
    assert sum(1 for v in red_latencies if v > 0.0) == 1

    # Non-AIV (CCU_SCHED, AI_CPU) and A3 remain bit-identical!
    for mode in ("CCU_SCHED", "AI_CPU"):
        op_ccu = _op("allreduce", 64 * _KIB, ranks=(0, 1, 2, 3), mode=mode, capture="aclgraph_full")
        p_bundled = COLLECTIVES_DESCRIPTOR.kernel.build_program(op_ccu, hw_bundled)
        p_sealed = COLLECTIVES_DESCRIPTOR.kernel.build_program(op_ccu, hw_sealed)
        assert p_bundled == p_sealed
    hw_a3 = resolve_hardware_env(_A3_SKU)
    p_a3 = COLLECTIVES_DESCRIPTOR.kernel.build_program(_op("allreduce", 64 * _KIB, ranks=(0, 1, 2, 3), mode="AI_CPU"), hw_a3)
    assert p_a3.total_work.hccl_bytes > 0


def test_tp1_empty_rank_nondivisible_chunking_and_slice_overlap() -> None:
    hw = resolve_hardware_env(_A5_SKU)

    # TP1 invariance: zero wire stages and identical work across modes.
    tp1_aiv = COLLECTIVES_DESCRIPTOR.kernel.build_program(_op("allreduce", 64 * _KIB, ranks=(0,), mode="AIV"), hw)
    tp1_ccu = COLLECTIVES_DESCRIPTOR.kernel.build_program(_op("allreduce", 64 * _KIB, ranks=(0,), mode="CCU_SCHED"), hw)
    assert tp1_aiv.stages == () and tp1_ccu.stages == ()
    assert tp1_aiv.total_work.hccl_bytes == 0 and tp1_ccu.total_work.hccl_bytes == 0

    # Empty rank (payload=0) and sparse alltoallv with an idle rank.
    empty_prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(_op("allreduce", 0, ranks=(0, 1), mode="AIV"), hw)
    assert empty_prog.stages == () and empty_prog.total_work.hccl_bytes == 0
    sparse_matrix = ((0.0, 0.0, 0.0), (0.0, 0.0, 1024.0), (0.0, 2048.0, 0.0))
    idle_r0 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _op("alltoallv", 0, ranks=(0, 1, 2), rank=0, mode="AIV", matrix=sparse_matrix), hw,
    )
    active_r1 = COLLECTIVES_DESCRIPTOR.kernel.build_program(
        _op("alltoallv", 0, ranks=(0, 1, 2), rank=1, mode="AIV", matrix=sparse_matrix), hw,
    )
    assert idle_r0.total_work.hccl_bytes == 0 and active_r1.total_work.hccl_bytes == 1024

    # Non-divisible chunking: exact OneShot (P-1)*M vs TwoShot (P-1)*M/P conservation across peers.
    p_ranks = 4
    oneshot_m = 22  # 11 BF16 elements (not divisible by 4)
    os_tx = sum(
        COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _op("allreduce", oneshot_m, ranks=tuple(range(p_ranks)), rank=r, mode="AIV"), hw,
        ).total_work.hccl_bytes
        for r in range(p_ranks)
    )
    assert os_tx == p_ranks * (p_ranks - 1) * oneshot_m

    twoshot_m = 51_550  # > 51,548 TwoShot flip and 25,775 BF16 elems (not divisible by 4)
    stage_tx, stage_rx = [0, 0], [0, 0]
    for r in range(p_ranks):
        prog = COLLECTIVES_DESCRIPTOR.kernel.build_program(
            _op("allreduce", twoshot_m, ranks=tuple(range(p_ranks)), rank=r, mode="AIV"), hw,
        )
        wires = [s for s in prog.stages if s.stage_role is StageRole.WIRE_EXCHANGE]
        assert len(wires) == 2
        for idx, w in enumerate(wires):
            stage_tx[idx] += round(sum(d.amount for d in w.deliveries if d.counter_id == "hccl_tx_bytes"))
            stage_rx[idx] += round(sum(d.amount for d in w.deliveries if d.counter_id == "hccl_rx_bytes"))
    assert stage_tx == [(p_ranks - 1) * twoshot_m, (p_ranks - 1) * twoshot_m]
    assert stage_rx == [(p_ranks - 1) * twoshot_m, (p_ranks - 1) * twoshot_m]

    # Same-stream vs cross-stream multi-slice overlap & cohort wait non-duplication.
    same = compute_slice_schedule(
        (0.0, 5.0, 2.0, 1.0), (10.0, 10.0, 10.0), prepare_us=2.0, publish_confirm_us=1.0,
        slice_prepare_us=4.0, same_stream=True, cohort_aligned=True,
    )
    cross = compute_slice_schedule(
        (0.0, 5.0, 2.0, 1.0), (10.0, 10.0, 10.0), prepare_us=2.0, publish_confirm_us=1.0,
        slice_prepare_us=4.0, same_stream=False, cohort_aligned=True,
    )
    skewed = compute_slice_schedule(
        (0.0, 5.0, 2.0, 1.0), (10.0, 10.0, 10.0), prepare_us=2.0, publish_confirm_us=1.0,
        slice_prepare_us=4.0, same_stream=False, cohort_aligned=False,
    )
    assert same.ready_us[1][0] == 0.0 and same.t0_us[0] == pytest.approx(2.0)  # cohort skew NOT duplicated
    assert cross.total_span_us < same.total_span_us
    assert cross.total_span_us == pytest.approx(2.0 + 30.0 + 1.0)
    assert skewed.t0_us[0] == pytest.approx(5.0 + 2.0)

    # Pure direct emit_wire_exchange_stages with empty rounds returns zero emission.
    route2 = resolve_fabric_route(hw, HcclCommGroup("g", (0, 1), "HCCS", fabric_tier="d2d_intra_node"), local_die=0)
    assert emit_wire_exchange_stages(route2, "aiv", (), WireExchangeOptions(collective="allreduce")).stages == ()


# ---------------------------------------------------------------------------
# 4. Strict P18/P19 Schema & Sealer Quality Gate + Clean Temp-Dir Reseal CLI
# ---------------------------------------------------------------------------


class _FallbackEngine(StrEnum):
    AICPU_TS = "AICPU_TS"


def _grid_section(grid: FrozenJsonMapping, *path: str) -> FrozenJsonMapping:
    for key in path:
        section = grid[key]
        assert isinstance(section, FrozenJsonMapping), key
        grid = section
    return grid


def test_sealer_rejects_cv_gt_5pct_unvalidated_grid_and_obs_id_downgrade(tmp_path: Path) -> None:
    # observation_id-only band without cv_pct / n_samples MUST be rejected by strict gate.
    obs_only = UncertaintyBand(
        0.0, p50=Slot.of(8598.17), n_samples=0, bound_kind="latency_lower",
        observation_id=Slot.of("C3-A5-9582/legacy_only"),
    )
    with pytest.raises(ValueError, match="observation_id_downgrade_forbidden"):
        validate_strict_calibrated_band("P19.status_sync_ns", obs_only)

    # Untrimmed cv_pct > 5.0 MUST be rejected even when trimmed_cv_pct <= 5.0.
    high_cv = UncertaintyBand(
        0.0, p05=Slot.of(1900.0), p50=Slot.of(2064.0), p95=Slot.of(2400.0),
        p99=Slot.of(2500.0), trimmed_mean=Slot.of(2050.0),
        cv_pct=Slot.of(MAX_CALIBRATED_CV_PCT + 0.01), n_samples=32, bound_kind="latency_lower",
    )
    with pytest.raises(ValueError, match="primitive_metric_calibration_invalid"):
        validate_strict_calibrated_band("P19.status_sync_ns", high_cv)

    # Sealer rejects unvalidated custom aiv_expansion_grid passed via P18 raw measurements.
    bad_p18 = decode_json_object(json.dumps({
        "P18_hccl_collective_band": {
            "aiv_expansion_grid": {"tiers": {"ub_2p": {"world_size": 2}}},
        },
    }))
    with pytest.raises(ValueError, match="p18_custom_aiv_grid_requires_strict_candidate_sealer"):
        build_primitive_table_with_diagnostics(
            sku=_A5_SKU,
            cann_version="9.3.0",
            endpoint_alias="a5-9582-ep",
            campaign_id="camp-test",
            raw_measurements=bad_p18,
        )

    # Candidate sealer rejects a P19 candidate with cv_pct > 5.0%.
    base_payload = decode_json_object((_PRIMITIVES_DIR / "arch35_a5_950dt.json").read_text(encoding="utf-8"))
    bad_p19_raw, p18_graph_raw, p18_env_raw, p18_queued_raw = _bundled_p18_p19_candidates()
    bad_p19_metrics = bad_p19_raw["metrics"]
    assert isinstance(bad_p19_metrics, dict)
    bad_p19_metrics["status_sync_ns"]["cv_pct"] = 5.5
    with pytest.raises(ValueError, match="primitive_metric_calibration_invalid"):
        seal_p18_p19_candidates(
            base_payload,
            p19_candidate=decode_json_object(json.dumps(bad_p19_raw)),
            p18_graph=decode_json_object(json.dumps(p18_graph_raw)),
            p18_env=decode_json_object(json.dumps(p18_env_raw)),
            p18_queued=decode_json_object(json.dumps(p18_queued_raw)),
        )


def test_sealer_cli_temp_dir_clean_reseal_updates_table_manifest_and_l4(tmp_path: Path) -> None:
    dest_dir = tmp_path / "primitives"
    shutil.copytree(_PRIMITIVES_DIR, dest_dir)
    table_path = dest_dir / "arch35_a5_950dt.json"
    manifest_path = dest_dir / "manifest.json"
    l4_path = tmp_path / "l4_asset_deltas.json"
    shutil.copy2(_L4_DELTAS, l4_path)
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    p19_raw, p18_graph_raw, p18_env_raw, p18_queued_raw = _bundled_p18_p19_candidates()
    for name, payload in (
        ("P19_candidate.json", p19_raw),
        ("P18_graph_candidates.json", p18_graph_raw),
        ("P18_env_candidates.json", p18_env_raw),
        ("P18_queued_candidates.json", p18_queued_raw),
    ):
        (cand_dir / name).write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable, "-m", "mindie_agent.sim.primitives.sealer",
            "--table", str(table_path),
            "--manifest", str(manifest_path),
            "--l4-deltas", str(l4_path),
            "--p19", str(cand_dir / "P19_candidate.json"),
            "--p18-graph", str(cand_dir / "P18_graph_candidates.json"),
            "--p18-env", str(cand_dir / "P18_env_candidates.json"),
            "--p18-queued", str(cand_dir / "P18_queued_candidates.json"),
        ],
        check=True, capture_output=True, text=True,
    )
    receipt = json.loads(proc.stdout)
    assert receipt["p19_status_sync_ns"] == pytest.approx(_P19_PUSH_RTT_NS)
    assert receipt["p19_peer_bytes_per_s"] == pytest.approx(_P19_PEER_BPS)

    reloaded = load_primitives(_A5_SKU, primitives_dir=Slot.of(dest_dir))
    assert sum(1 for cell in reloaded.primitives.values() if cell.status == "calibrated") == 20
    p19 = reloaded.cell("P19_direct_peer_window")
    raw_p19 = json.loads(table_path.read_text(encoding="utf-8"))["primitives"]["P19_direct_peer_window"]
    assert "unmeasured_reason" not in raw_p19 and "unmeasured_reason" not in p19.parameters
    assert "hccl_duplex_diagnostics" in p19.parameters
    assert p19.metrics["status_sync_ns"].p50.value == pytest.approx(_P19_PUSH_RTT_NS)
    assert p19.metrics["peer_bytes_per_s"].p50.value == pytest.approx(_P19_PEER_BPS)

    grid = hccl_aiv_expansion_grid(reloaded)
    assert grid is not None and grid["schema_version"] == "p18-aiv-grid/2"
    assert grid["allow_arch_default"] is False
    ub_2p_ops = _grid_section(grid, "tiers", "ub_2p", "ops")
    # 2P 2MiB AG kept as AICPU_TS fallback in aclgraph_env, NOT in AIV points!
    ag_env = _grid_section(ub_2p_ops, "allgather", "aclgraph_env")
    assert str(2 * _MIB) not in _grid_section(ag_env, "points")
    fallback = _grid_section(ag_env, "non_aiv_fallbacks", str(2 * _MIB))
    assert fallback["engine"] == _FallbackEngine.AICPU_TS
    # Unmeasured 2P 4MiB auto RS is NEVER fabricated in aclgraph_env; forced 4MiB RS lives in aclgraph_full.
    assert str(4 * _MIB) not in _grid_section(ub_2p_ops, "reduce_scatter", "aclgraph_env", "points")
    assert str(4 * _MIB) in _grid_section(ub_2p_ops, "reduce_scatter", "aclgraph_full", "points")

    # Overlay resolution verifies manifest + l4_asset_deltas integrity end-to-end.
    hw_overlay = resolve_hardware_env(_A5_SKU, primitives_overlay_dir=Slot.of(dest_dir))
    assert hw_overlay.runtime_env.value.hccl_op_expansion_mode == "CCU_SCHED"
    l4_doc = json.loads(l4_path.read_text(encoding="utf-8"))
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    table_sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    deltas_by_path = {row["destination_path"]: row for row in l4_doc["deltas"]}
    assert manifest_doc["tables"][_A5_SKU]["sha256"] == table_sha
    assert deltas_by_path["mindie_agent/sim/_data/primitives/arch35_a5_950dt.json"]["new_sha256"] == table_sha
    assert deltas_by_path["mindie_agent/sim/_data/primitives/manifest.json"]["new_sha256"] == manifest_sha
