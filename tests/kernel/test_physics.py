# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Measured negative controls and exact boundaries of the mandatory promotion gates."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import (
    MANDATORY_PHYSICS_GATES,
    BlockKernelDispatch,
    Capability,
    CoDesignKind,
    DispatchRole,
    GateCode,
    KernelCutSpec,
    KernelScope,
    LinearityPoint,
    MatchStatus,
    MicrokernelBenchmark,
    MicrokernelKind,
    PhysicsTarget,
    Role,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconTier,
    SplitKReductionSpec,
    StageTiming,
    StrategyKind,
    Verdict,
)
from mindie_agent.core.outcome import ExitCode
from mindie_agent.integrations.kernel_bridge import (
    score_region_with_sim,
    stage_timings_from_cycle_spans,
    verify_bundle,
)
from mindie_agent.kernel.api import (
    evaluate_fusion_capture,
    evaluate_linearity,
    evaluate_physics,
    evaluate_stride_diagnostic,
    evaluate_sublayer_dispatch,
    verdicts,
)
from mindie_agent.kernel.evaluate import (
    effective_min_overlap,
    evaluate_microkernel,
    evaluate_overlap,
    evaluate_schedules,
    evaluate_silicon,
    shared_resource_overlap_ceiling,
)
from mindie_agent.profiler.analyze.cycle_ring import CycleLane, CycleRecord, CycleRing, CycleSpan

from .records import physics, run


def _coordinates(pipe="cube", floor=85, measured=100):
    return {
        "l_star_us": floor, "cube_floor_us": 10, "hbm_floor_us": 10, "vector_floor_us": 0,
        "fixpipe_floor_us": 0, f"{pipe}_floor_us": floor, "measured_us": measured,
        "total_flops": 85_000 if pipe == "cube" else 10_000, "compulsory_hbm_bytes": 1000,
        "ridge_point_flops_per_byte": 85, "regime": ("compute" if pipe == "cube" else pipe) + "_bound",
    }


@pytest.mark.parametrize(("pipe", "strict", "standard"), (
    ("cube", 85, 80), ("hbm", 60, 50), ("fixpipe", 70, 70), ("vector", 70, 70),
))
def test_efficiency_and_headroom_by_regime(pipe, strict, standard):
    for tier, bar in ((SiliconTier.DEEPSEEK_STRICT, strict), (SiliconTier.STANDARD, standard)):
        card = _coordinates(pipe, bar)
        gate = evaluate_silicon(card, tier=tier)
        assert gate.code == "pass" and gate.dominant_pipe == pipe
        assert gate.required_pct == pytest.approx(bar)
        assert gate.achieved_pct == pytest.approx(bar)
        # A stale producer grade and precomputed utilization cannot override a slow measurement.
        failed = evaluate_silicon(dict(card, measured_us=101, verdict="pass", mbu=1, mfu=1), tier=tier)
        assert failed.code == "fail_below_silicon_bar"
        assert failed.achieved_pct == pytest.approx(bar / 101 * 100)
        assert failed.headroom_x == pytest.approx(101 / bar)


def test_decode_ceiling_and_wave_one_low_utilization_are_independent_of_baseline():
    decode = evaluate_silicon(_coordinates("hbm", 26.3))
    assert decode.code == GateCode.SILICON and decode.achieved_pct == pytest.approx(26.3)
    assert decode.theoretical_max_mfu == pytest.approx(10 / 85)
    assert evaluate_silicon(_coordinates("cube", 36.3)).code == GateCode.SILICON
    card = dict(_coordinates(), schema="mindie-sim.formula-score/1", cube_flops=80_000,
                cube_peak_flops_per_s=1e9, mfu=1, measured_us=100, dominant_pipe="cube")
    assert evaluate_silicon(card).mfu == 0.8
    assert evaluate_silicon(card).code == GateCode.SILICON
    assert evaluate_silicon(card, tier=SiliconTier.STANDARD).code == GateCode.PASS


def test_launch_uses_projection_only_below_15us():
    card = physics()["regions"][0]["scorecard"]
    assert evaluate_silicon(dict(card, measured_us=8.75)).code == GateCode.PASS
    rejected = evaluate_silicon(dict(card, measured_us=8.751))
    assert rejected.code == GateCode.SILICON and rejected.required_pct == 125
    assert rejected.achieved_pct == pytest.approx(8.751 / 7 * 100)
    assert evaluate_silicon(dict(card, measured_us=10.5), tier=SiliconTier.STANDARD).code == GateCode.PASS
    assert evaluate_silicon(_coordinates("cube", 15, 20)).metric == "mfu"
    with pytest.raises(ValueError, match="projected_us"):
        evaluate_silicon({k: v for k, v in card.items() if k != "projected_us"})
    assert evaluate_silicon(dict(card, measured_us=1)).code == GateCode.SILICON


@pytest.mark.parametrize(("key", "bad"), (
    ("l_star_us", 0), ("measured_us", math.nan), ("measured_us", None), ("cube_floor_us", True),
    ("hbm_floor_us", math.inf), ("regime", "hbm_bound"), ("dominant_pipe", "hbm"),
    ("l_star_us", 86), ("compulsory_hbm_bytes", -1), ("ridge_point_flops_per_byte", 0),
))
def test_invalid_coordinates_are_not_admitted(key, bad):
    with pytest.raises(ValueError):
        evaluate_silicon({**_coordinates(), key: bad})


def test_wave_one_p12288_serial_moe_and_pipelined_control():
    measurements = (107, 222, 29, 143, 352, 1967.5, 22.5, 210)
    stages = tuple(StageTiming(str(i), t) for i, t in enumerate(measurements))
    rejected = evaluate_overlap(stages, global_barrier_count=7, total_measured_us=3050)
    assert rejected.code == "reject_serial_megakernel"
    assert rejected.sum_stage_us == 3053 and rejected.overlap_ratio == pytest.approx(1 - 3050 / 3053)
    assert rejected.exposed_non_dominant_share == pytest.approx((3050 - 1967.5) / 3050)
    pipelined = evaluate_overlap(stages, 1, 1980)
    assert pipelined.code == "pass" and pipelined.overlap_ratio >= 0.35


def test_barrier_trigger_is_independent_of_total_overlap():
    stages = (StageTiming("cube", 80), StageTiming("gather", 76))
    gate = evaluate_overlap(stages, 2, 100)
    assert gate.overlap_ratio > 0.35 and gate.code == GateCode.SERIAL
    assert evaluate_overlap(stages, 1, 100).code == GateCode.PASS
    assert evaluate_overlap(stages, 1, 100, min_overlap=0.40).code == GateCode.SERIAL
    assert evaluate_overlap((StageTiming("a", 86), StageTiming("b", 80)), 2, 100).code == GateCode.PASS
    assert evaluate_overlap((StageTiming("a", 99),), 0, 100).overlap_ratio == 0
    assert evaluate_overlap((StageTiming("a", 99),), 0, 100, fused=True).code == GateCode.SERIAL
    for rows in ((), (StageTiming("a", 98),), (StageTiming("a", 101),), (stages[0], stages[0])):
        with pytest.raises(ValueError):
            evaluate_overlap(rows, 0, 100)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            evaluate_overlap(stages, bad, 100)


def test_cycle_ring_unions_work_across_lanes_and_preserves_large_tick_precision():
    t = 2**60
    spans = (
        CycleSpan(0, "work", t, t+50_000, 0), CycleSpan(0, "work", t+30_000, t+80_000, 0),
        CycleSpan(1, "work", t+20_000, t+100_000, 0), CycleSpan(1, "wait", t, t+20_000, 0),
        CycleSpan(2, "async", t, t+100_000, 1),
    )
    stages = stage_timings_from_cycle_spans(spans)
    assert [s.stage_us for s in stages] == [80, 80]
    gate = evaluate_overlap(stages, 1, 100)
    assert gate.overlap_ratio == 0.375 and gate.exposed_non_dominant_share == 0.2
    with pytest.raises(ValueError, match="coverage"):
        evaluate_overlap(stages, 1, 110)
    with pytest.raises(ValueError, match="no measured work"):
        stage_timings_from_cycle_spans(spans[-2:])


def test_cycle_ring_json_must_match_rank_window_and_coverage(tmp_path: Path, capsys):
    folder = run().write(tmp_path / "bundle")
    path = folder / "physics.json"
    args = ["kernel", "verify", "--bundle", str(folder), "--json"]
    t = 2**60 + 1
    lanes = []
    for group in range(32):
        for offset, role in enumerate(("AIC", "AIV0", "AIV1")):
            span = (CycleRecord(t, t+7000, 0, "work", 0, 0) if offset == 0 else
                    CycleRecord(t+2000, t+8000, 1, "work", 0, 0))
            lanes.append(CycleLane(group, role, group*3+offset, t, t+8000, 0, (span,)))
    ring = CycleRing(0, 1, "fine", 8, tuple(lanes))
    doc = physics()
    row = doc["regions"][0]
    del row["stage_timings_us"]
    row["cycle_ring"] = json.loads(ring.to_json())
    path.write_text(json.dumps(doc))
    assert main(args) == ExitCode.OK
    report, = json.loads(capsys.readouterr().out)["payload"]["physics"]
    assert report["overlap"]["overlap_ratio"] == pytest.approx(1 - 8 / 13)
    for invalid in (replace(ring, rank=1), replace(ring, lanes=ring.lanes[:3],
                                                   coverage_scope="observed_biu_subset_only")):
        row["cycle_ring"] = json.loads(invalid.to_json())
        path.write_text(json.dumps(doc))
        assert main(args) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
    row.update(cycle_ring=json.loads(ring.to_json()), total_measured_us=7)
    path.write_text(json.dumps(doc))
    assert main(args) == ExitCode.USAGE_ERROR
    assert "window differs" in capsys.readouterr().out


@pytest.mark.parametrize(("kind", "floor"), ((MicrokernelKind.CUBE, 80), (MicrokernelKind.GATHER, 60)))
def test_standalone_requires_a_matching_record(kind, floor):
    record = MicrokernelBenchmark("block-0", kind, floor, 100)
    assert evaluate_microkernel(kind, record).code == GateCode.PASS
    for bad in (None, replace(record, measured_us=101), replace(record, measured_us=10)):
        assert evaluate_microkernel(kind, bad).code == "fail_weak_base_microkernel"


def test_two_distinct_modeled_schedules_and_one_nonserial_choice():
    winner = ScheduleCandidate("one", StrategyKind.PIPELINE, 20, 26, 0.41, ScheduleStatus.SELECTED, "local flags")
    loser = ScheduleCandidate("two", StrategyKind.SERIAL, 20, 51, 0, ScheduleStatus.REJECTED, "grid waits")
    near_tie = ScheduleCandidate(
        "three", StrategyKind.PERSISTENT, 20, 26.2, 0.40, ScheduleStatus.CANDIDATE,
        "discriminating_probe: within simplified model resolution",
    )
    assert evaluate_schedules((winner, loser)).code == GateCode.PASS
    assert evaluate_schedules((winner, near_tie)).code == GateCode.PASS
    for rows in ((), (winner,), (near_tie, replace(near_tie, schedule_id="four", strategy_kind=StrategyKind.SPLIT_KV)),
                 (winner, replace(loser, schedule_id="one")),
                 (winner, replace(winner, schedule_id="alias", status=ScheduleStatus.LOSER)),
                 (winner, replace(loser, status=ScheduleStatus.SELECTED)),
                 (replace(winner, strategy_kind=StrategyKind.SERIAL), loser),
                 (winner, replace(loser, predicted_projected_us=19)), (winner, replace(loser, reason=""))):
        assert evaluate_schedules(rows).code == "fail_single_schedule_tunnel_vision"


def test_aggregate_performance_cannot_bypass_one_failed_region(tmp_path):
    bundle = run().write(tmp_path / "bundle", include_physics=True)
    report, = verify_bundle(bundle).physics
    supported, matched = (Capability.SUPPORTED,), (MatchStatus.MATCHED,)
    assert verdicts(supported, matched, performance=Verdict.PASS).performance == Verdict.FAIL
    assert verdicts(supported, matched, performance=Verdict.PASS, physics=(report,)).performance == Verdict.PASS
    assert verdicts(supported * 2, matched * 2, performance=Verdict.PASS,
                    physics=(report, report)).performance == Verdict.FAIL
    serial = replace(report, overlap=evaluate_overlap((StageTiming("a", 50), StageTiming("b", 50)), 0, 100))
    assert verdicts(supported, matched, performance=Verdict.PASS, physics=(serial,)).performance == Verdict.FAIL


def test_cli_regrades_tier_and_overlap_without_changing_the_input(tmp_path, capsys):
    folder = run().write(tmp_path / "bundle")
    data = physics()
    row = data["regions"][0]
    row["scorecard"] = _coordinates("cube", 82)
    row["stage_timings_us"] = [{"name": "cube", "stage_us": 80}, {"name": "vec", "stage_us": 76}]
    row["total_measured_us"] = 100
    path = folder / "physics.json"
    original = json.dumps(data)
    path.write_text(original)
    args = ["kernel", "verify", "--bundle", str(folder), "--json"]
    assert main(args) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["physics_failures"] == [GateCode.SILICON]
    assert main([*args, "--tier", "standard"]) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["payload"]["physics"][0]["silicon"]["achieved_pct"] == 82
    assert main([*args, "--tier", "standard", "--min-overlap", "0.40"]) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["physics_failures"] == [GateCode.SERIAL]
    assert path.read_text() == original


def test_cli_lists_every_failure_and_checks_scope(tmp_path: Path, capsys):
    folder = run().write(tmp_path / "bundle")
    path = tmp_path / "physics.json"
    args = ["kernel", "verify", "--json", "--bundle", str(folder), "--physics", str(path)]
    data = physics()
    row = data["regions"][0]
    row["scorecard"] = _coordinates("hbm", 26.3)
    row["stage_timings_us"] = [{"name": str(i), "stage_us": t}
                               for i, t in enumerate((107, 222, 29, 143, 352, 1967.5, 22.5, 210))]
    row.update(global_barrier_count=7, total_measured_us=3050, microkernel=None, schedules=row["schedules"][:1])
    path.write_text(json.dumps(data))
    assert main(args) == ExitCode.DOMAIN_GATE_3
    output = json.loads(capsys.readouterr().out)
    assert output["payload"]["physics_failures"] == [c.value for c in MANDATORY_PHYSICS_GATES]
    assert output["payload"]["structure"] == "pass"
    assert "reject_serial_megakernel" in output["message"]
    data = physics()
    data["regions"][0]["bucket"] = 1
    path.write_text(json.dumps(data))
    assert main(args) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["physics_failures"]
    for broken in (dict(data, run="wrong"), dict(data, source_sha256="0"*64), dict(data, verdict="pass")):
        path.write_text(json.dumps(broken))
        assert main(args) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["is_error"]


def test_tiered_small_kernel_vs_megakernel_and_fusion_linearity_stride_gates():
    # Small streaming kernel (>=100MB) requires >=80% MBU under deepseek_strict.
    small_stream = dict(_coordinates("hbm", 80, 100), compulsory_hbm_bytes=120_000_000)
    assert evaluate_silicon(small_stream, scope=KernelScope.SMALL_KERNEL).code == GateCode.PASS
    assert evaluate_silicon(dict(small_stream, measured_us=102), scope=KernelScope.SMALL_KERNEL).code == GateCode.SILICON
    # Large decode MegaKernel (>=120MB) requires >=70% MBU (60% with comm) and <=1.25x projected_us.
    large_mega = dict(_coordinates("hbm", 70, 100), compulsory_hbm_bytes=150_000_000, projected_us=82.0)
    assert evaluate_silicon(large_mega).code == GateCode.PASS
    assert evaluate_silicon(dict(large_mega, measured_us=105)).code == GateCode.SILICON
    comm_mega = dict(_coordinates("hbm", 60, 100), compulsory_hbm_bytes=150_000_000, projected_us=85.0)
    assert evaluate_silicon(comm_mega, has_comm=False).code == GateCode.SILICON
    assert evaluate_silicon(comm_mega, has_comm=True).code == GateCode.PASS

    # Fusion capture efficiency: physics-bounded dividend capture >=65% vs strong unfused.
    good_fusion = evaluate_fusion_capture(unfused_best_us=100.0, projected_mega_us=60.0, measured_us=72.0)
    assert good_fusion.code == GateCode.PASS and good_fusion.admitted
    assert good_fusion.capture_efficiency == pytest.approx(0.70)
    weak_fusion = evaluate_fusion_capture(unfused_best_us=100.0, projected_mega_us=60.0, measured_us=82.0)
    assert weak_fusion.code == GateCode.FUSION_CAPTURE
    tiny_dividend = evaluate_fusion_capture(unfused_best_us=100.0, projected_mega_us=94.0, measured_us=95.5)
    assert not tiny_dividend.admitted and tiny_dividend.code == GateCode.PASS

    # 2D (context x batch) linearity envelope gate catches cliffs & uncertified fallbacks.
    smooth = (
        LinearityPoint(4096, 32, 50.0, 70.0, 35.0),
        LinearityPoint(16384, 32, 190.0, 260.0, 140.0),
        LinearityPoint(131072, 32, 1520.0, 2200.0, 1120.0),
    )
    assert evaluate_linearity(smooth).code == GateCode.PASS
    cliff = (*smooth[:2], LinearityPoint(131072, 32, 3100.0, 3200.0, 1120.0))
    assert evaluate_linearity(cliff).code == GateCode.LINEARITY
    fallback = (*smooth[:2], LinearityPoint(131072, 32, 1500.0, 2200.0, 1120.0, fell_back=True))
    assert evaluate_linearity(fallback).code == GateCode.LINEARITY

    # 3-Way Sim stride diagnostic emits paired Framework + Kernel CoDesignOrder on layout cliffs.
    layout_cliff = evaluate_stride_diagnostic(2960.0, 344.0, 180.0, region="qsa")
    assert layout_cliff.code == GateCode.STRIDE_LAYOUT
    assert layout_cliff.classification == "framework_layout_bound"
    assert layout_cliff.codesign_order is not None
    assert layout_cliff.codesign_order.kind == CoDesignKind.FRAMEWORK_LAYOUT
    kernel_bound = evaluate_stride_diagnostic(350.0, 344.0, 180.0, region="qsa")
    assert kernel_bound.code == GateCode.PASS and kernel_bound.classification == "kernel_bound"


def test_zero_enumeration_sublayer_dispatch_and_physical_cuts(tmp_path: Path, capsys) -> None:
    # 1. token_parallel (MoE / Dense FFN / MLP): strictly <= 1 core + <= 1 residual = <= 2, 0 glue.
    fused_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (BlockKernelDispatch("megamoe_fused_residual", DispatchRole.CORE),),
    )
    assert fused_tp.code is GateCode.PASS
    assert (fused_tp.total_dispatches, fused_tp.allowed_core_dispatches, fused_tp.max_total_dispatches) == (1, 1, 2)

    two_slot_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe_a2a_gmm", DispatchRole.CORE, comm_fused=True),
            BlockKernelDispatch("residual_add_prenorm", DispatchRole.RESIDUAL),
        ),
    )
    assert two_slot_tp.code is GateCode.PASS and two_slot_tp.total_dispatches == 2
    assert two_slot_tp.has_comm_fused is True

    # inter_device_collective without collective_category or without hardware probe evidence is rejected.
    unclassified_comm = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
            BlockKernelDispatch("residual_add_prenorm", DispatchRole.RESIDUAL),
        ),
        (KernelCutSpec("megamoe", "residual_add_prenorm", "inter_device_collective"),),
    )
    assert unclassified_comm.code is GateCode.DISPATCH_BUDGET
    assert "Matmul-adjacent collectives MUST fuse" in unclassified_comm.reason

    no_probe_comm = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
            BlockKernelDispatch("residual_add_prenorm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec(
                "megamoe", "residual_add_prenorm", "inter_device_collective",
                collective_category="hardware_no_device_launch",
            ),
        ),
    )
    assert no_probe_comm.code is GateCode.DISPATCH_BUDGET
    assert "hardware/topology probe evidence" in no_probe_comm.reason

    seq_comm_in_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
            BlockKernelDispatch("residual_add_prenorm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec(
                "megamoe", "residual_add_prenorm", "inter_device_collective",
                collective_category="non_matmul_sequence_collective",
            ),
        ),
    )
    assert seq_comm_in_tp.code is GateCode.DISPATCH_BUDGET

    probed_roce_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
            BlockKernelDispatch("residual_add_prenorm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec(
                "megamoe", "residual_add_prenorm", "inter_device_collective",
                collective_category="hardware_no_device_launch",
                hardware_probe_evidence="fabric_probe:inter_node_roce_aicpu_only",
            ),
        ),
    )
    assert probed_roce_tp.code is GateCode.PASS

    split_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("gmm1_swiglu", DispatchRole.CORE),
            BlockKernelDispatch("gmm2_combine", DispatchRole.CORE),
            BlockKernelDispatch("residual_add", DispatchRole.RESIDUAL),
        ),
    )
    assert split_tp.code is GateCode.DISPATCH_BUDGET
    assert "core dispatches 2 > 1" in split_tp.reason

    prolog_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("pre_quant", DispatchRole.PROLOG),
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
        ),
    )
    assert prolog_tp.code is GateCode.DISPATCH_BUDGET

    glue_tp = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("megamoe", DispatchRole.CORE),
            BlockKernelDispatch("standalone_rmsnorm", DispatchRole.GLUE),
        ),
    )
    assert glue_tp.code is GateCode.DISPATCH_BUDGET and glue_tp.standalone_glue_count == 1
    assert "standalone_rmsnorm" in glue_tp.reason

    # 2. sequence_mixing without selection barrier (N_core=1 -> <= 3 + 1): e.g. MLA / GQA / GDN / KDA.
    # Matmul-adjacent AllGather+Matmul -> Prolog (comm_fused=True), Matmul+AllReduce -> Postlog (comm_fused=True).
    seq_single = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog_ag_qkv_norm_rope_store", DispatchRole.PROLOG, comm_fused=True),
            BlockKernelDispatch("seq_core", DispatchRole.CORE),
            BlockKernelDispatch("postlog_oproj_allreduce", DispatchRole.POSTLOG, comm_fused=True),
            BlockKernelDispatch("residual_add_norm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec("prolog_ag_qkv_norm_rope_store", "seq_core", "axis_flip"),
            KernelCutSpec("seq_core", "postlog_oproj_allreduce", "axis_flip"),
        ),
    )
    assert seq_single.code is GateCode.PASS and seq_single.has_comm_fused is True
    assert (seq_single.allowed_core_dispatches, seq_single.max_total_dispatches, seq_single.total_dispatches) == (1, 4, 4)

    # Non-Matmul sequence/state collective (e.g. DCP/PCP/Ring KV/LSE exchange) is legal on core->core.
    seq_dcp = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("dcp_local_attn", DispatchRole.CORE),
            BlockKernelDispatch("dcp_lse_merge", DispatchRole.CORE),
            BlockKernelDispatch("postlog_oproj", DispatchRole.POSTLOG),
            BlockKernelDispatch("residual_add_norm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec(
                "dcp_local_attn", "dcp_lse_merge", "inter_device_collective",
                collective_category="non_matmul_sequence_collective",
                reason="DCP partial (O, LSE) exchange between non-GEMM attention stages",
            ),
        ),
    )
    assert seq_dcp.code is GateCode.PASS
    assert (seq_dcp.allowed_core_dispatches, seq_dcp.max_total_dispatches) == (2, 5)

    # Non-Matmul sequence collective cannot be abused on Matmul-adjacent postlog -> residual.
    bad_postlog_comm = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("seq_core", DispatchRole.CORE),
            BlockKernelDispatch("postlog_oproj", DispatchRole.POSTLOG),
            BlockKernelDispatch("residual_add_norm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec(
                "postlog_oproj", "residual_add_norm", "inter_device_collective",
                collective_category="non_matmul_sequence_collective",
            ),
        ),
    )
    assert bad_postlog_comm.code is GateCode.DISPATCH_BUDGET

    # Full-activation split (e.g. Conv -> Recurrent) fails whether unjustified, abusing axis_flip, or >5% handoff.
    unjustified_split = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("conv_stage", DispatchRole.CORE),
            BlockKernelDispatch("recurrent_stage", DispatchRole.CORE),
            BlockKernelDispatch("postlog", DispatchRole.POSTLOG),
        ),
    )
    assert unjustified_split.code is GateCode.DISPATCH_BUDGET
    assert "unjustified core split conv_stage -> recurrent_stage" in unjustified_split.reason

    fat_barrier = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("conv_stage", DispatchRole.CORE),
            BlockKernelDispatch("recurrent_stage", DispatchRole.CORE),
            BlockKernelDispatch("postlog", DispatchRole.POSTLOG),
        ),
        (KernelCutSpec("conv_stage", "recurrent_stage", "global_barrier", handoff_bytes=4_000_000, stage_hbm_bytes=8_000_000),),
    )
    assert fat_barrier.code is GateCode.DISPATCH_BUDGET
    assert "handoff ratio 0.5000 > 0.05" in fat_barrier.reason

    fake_axis_flip = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("conv_stage", DispatchRole.CORE),
            BlockKernelDispatch("recurrent_stage", DispatchRole.CORE),
            BlockKernelDispatch("postlog", DispatchRole.POSTLOG),
        ),
        (KernelCutSpec("conv_stage", "recurrent_stage", "axis_flip"),),
    )
    assert fake_axis_flip.code is GateCode.DISPATCH_BUDGET
    assert "axis_flip cut conv_stage -> recurrent_stage" in fake_axis_flip.reason

    # 3. sequence_mixing with 1 compact global_barrier (<=5% handoff, e.g. Selector -> Sparse -> N_core=2, <= 4+1).
    seq_sparse = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog_qkv_idx_store", DispatchRole.PROLOG),
            BlockKernelDispatch("selector_topk_map", DispatchRole.CORE),
            BlockKernelDispatch("sparse_attn", DispatchRole.CORE),
            BlockKernelDispatch("postlog_oproj", DispatchRole.POSTLOG),
            BlockKernelDispatch("residual_add_norm", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec("prolog_qkv_idx_store", "selector_topk_map", "axis_flip"),
            KernelCutSpec(
                "selector_topk_map", "sparse_attn", "global_barrier",
                handoff_bytes=65_536, stage_hbm_bytes=16_777_216, reason="compact top-k indices",
            ),
            KernelCutSpec("sparse_attn", "postlog_oproj", "axis_flip"),
        ),
    )
    assert seq_sparse.code is GateCode.PASS
    assert (seq_sparse.allowed_core_dispatches, seq_sparse.max_total_dispatches, seq_sparse.total_dispatches) == (2, 5, 5)

    # 4. Future multi-stage sequence_mixing (2 compact global barriers -> N_core=3, <= 5+1) passes with zero hardcoding.
    seq_future = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("coarse_select", DispatchRole.CORE),
            BlockKernelDispatch("fine_select", DispatchRole.CORE),
            BlockKernelDispatch("sparse_read", DispatchRole.CORE),
            BlockKernelDispatch("postlog", DispatchRole.POSTLOG),
            BlockKernelDispatch("residual", DispatchRole.RESIDUAL),
        ),
        (
            KernelCutSpec("coarse_select", "fine_select", "global_barrier", handoff_bytes=32_768, stage_hbm_bytes=8_000_000),
            KernelCutSpec("fine_select", "sparse_read", "global_barrier", handoff_bytes=16_384, stage_hbm_bytes=4_000_000),
        ),
    )
    assert seq_future.code is GateCode.PASS
    assert (seq_future.allowed_core_dispatches, seq_future.max_total_dispatches) == (3, 6)

    # Standalone glue (c8_pack / map / kv_store) or out-of-order stages always fail.
    seq_glue = evaluate_sublayer_dispatch(
        "sequence_mixing",
        (
            BlockKernelDispatch("prolog", DispatchRole.PROLOG),
            BlockKernelDispatch("c8_pack", DispatchRole.GLUE),
            BlockKernelDispatch("sparse_attn", DispatchRole.CORE),
        ),
    )
    assert seq_glue.code is GateCode.DISPATCH_BUDGET and "c8_pack" in seq_glue.reason

    # 5. CLI `kernel verify --physics` enforces sublayer_dispatches + sublayer_cuts end-to-end.
    folder = run().write(tmp_path / "bundle_sublayer")
    data = physics()
    data["regions"][0]["sublayer_kind"] = "sequence_mixing"
    data["regions"][0]["sublayer_dispatches"] = [
        {"name": "prolog", "role": "prolog"},
        {"name": "selector", "role": "core"},
        {"name": "sparse", "role": "core"},
        {"name": "postlog", "role": "postlog"},
    ]
    data["regions"][0]["sublayer_cuts"] = [
        {"upstream": "selector", "downstream": "sparse", "justification": "global_barrier",
         "handoff_bytes": 2_000_000, "stage_hbm_bytes": 10_000_000},
    ]
    (folder / "physics.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["kernel", "verify", "--bundle", str(folder), "--json"]) == ExitCode.DOMAIN_GATE_3
    bad_payload = json.loads(capsys.readouterr().out)["payload"]
    assert bad_payload["physics_failures"] == [GateCode.DISPATCH_BUDGET]

    data["regions"][0]["sublayer_cuts"][0]["handoff_bytes"] = 65_536
    (folder / "physics.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["kernel", "verify", "--bundle", str(folder), "--json"]) == ExitCode.OK
    ok_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ok_payload["physics_failures"] == []
    assert ok_payload["physics"][0]["sublayer_dispatch"]["allowed_core_dispatches"] == 2

    # comm_fused=True slot automatically applies the comm-fused silicon bar (60% MBU vs 70% non-comm).
    comm_data = physics()
    comm_data["regions"][0]["scorecard"] = dict(_coordinates("hbm", 62, 100), compulsory_hbm_bytes=150_000_000, projected_us=85.0)
    comm_data["regions"][0]["microkernel"] = {"benchmark_id": "gather-1", "kind": "gather", "floor_us": 65, "measured_us": 100}
    comm_data["regions"][0]["total_measured_us"] = 100
    comm_data["regions"][0]["stage_timings_us"] = [{"name": "load", "stage_us": 80}, {"name": "compute", "stage_us": 80}]
    comm_data["regions"][0]["sublayer_kind"] = "token_parallel"
    comm_data["regions"][0]["sublayer_dispatches"] = [{"name": "megamoe", "role": "core", "comm_fused": False}]
    (folder / "physics.json").write_text(json.dumps(comm_data), encoding="utf-8")
    assert main(["kernel", "verify", "--bundle", str(folder), "--json"]) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["physics_failures"] == [GateCode.SILICON]
    comm_data["regions"][0]["sublayer_dispatches"] = [{"name": "megamoe_mc2", "role": "core", "comm_fused": True}]
    (folder / "physics.json").write_text(json.dumps(comm_data), encoding="utf-8")
    assert main(["kernel", "verify", "--bundle", str(folder), "--json"]) == ExitCode.OK
    comm_payload = json.loads(capsys.readouterr().out)["payload"]
    assert comm_payload["physics_failures"] == []
    assert comm_payload["physics"][0]["sublayer_dispatch"]["has_comm_fused"] is True

    # Direct bridge into Sim S5 Formula Roofline works with case-insensitive SKU alias.
    sim_card = score_region_with_sim(
        name="rmsnorm_stream", sku="A5", equations=("y = rmsnorm(x)",),
        read_bytes=128_000_000, write_bytes=128_000_000, measured_us=85.0,
    )
    assert sim_card.schema == "mindie-sim.formula-score/1"
    assert sim_card.sku == "Ascend950DT_9582"
    assert sim_card.l_star_us > 0 and sim_card.projected_us >= sim_card.l_star_us
    assert evaluate_silicon(sim_card.to_scorecard(), scope=KernelScope.SMALL_KERNEL).code == GateCode.PASS


def test_physics_aware_overlap_waiver_scaling_and_controlled_split_k_exception():
    # 1. effective_min_overlap scaling law: waived < 15%, scaled to 50% of ideal in [15%, 35%), exact >= 35%, 0.0 round-trips.
    assert effective_min_overlap(0.037, 0.35) == (0.0, True)
    assert effective_min_overlap(0.149, 0.35) == (0.0, True)
    assert effective_min_overlap(0.45, 0.0) == (0.0, True)
    eff_asym, waived_asym = effective_min_overlap(0.24, 0.35)
    assert not waived_asym and eff_asym == pytest.approx(0.12)
    assert effective_min_overlap(0.42, 0.35) == (0.35, False)
    with pytest.raises(ValueError):
        effective_min_overlap(1.1, 0.35)

    # P1-09: Shared HBM bus grouping aligns verifier with scaffold (hbm_read=50 + hbm_write=50 + cube=1 -> ideal 0.99%).
    shared_hbm = (StageTiming("hbm_read", 50.0), StageTiming("hbm_write", 50.0), StageTiming("cube", 1.0))
    summed_us, floor_us, ideal_ov = shared_resource_overlap_ceiling(shared_hbm)
    assert summed_us == pytest.approx(101.0) and floor_us == pytest.approx(100.0)
    assert ideal_ov == pytest.approx(1.0 / 101.0)
    hbm_gate = evaluate_overlap(shared_hbm, global_barrier_count=0, total_measured_us=100.5, fused=True)
    assert hbm_gate.code is GateCode.PASS and hbm_gate.overlap_waived is True
    assert hbm_gate.ideal_overlap_ratio == pytest.approx(1.0 / 101.0)
    # Waived threshold (min_overlap=0.0) round-trips cleanly through evaluate_physics.
    winner = ScheduleCandidate("pipe-64", StrategyKind.PIPELINE, 85.0, 95.0, 0.4, ScheduleStatus.SELECTED, "pipeline")
    loser = ScheduleCandidate("serial-64", StrategyKind.SERIAL, 85.0, 120.0, 0.0, ScheduleStatus.REJECTED, "serial")
    phys_waived = evaluate_physics(
        PhysicsTarget("r1", Role.MAIN, "decode", "moe", 96),
        _coordinates("hbm", 85.0, 100.5),
        stage_timings_us=shared_hbm,
        global_barrier_count=0,
        total_measured_us=100.5,
        microkernel=MicrokernelBenchmark("g1", MicrokernelKind.GATHER, 70.0, 100.0),
        schedules=(winner, loser),
        min_overlap=0.0,
    )
    assert phys_waived.failures == () and phys_waived.overlap.overlap_waived is True

    # 2. Pure one-sided HBM-bound decode (read=113.4, cube=4.36 -> ideal=3.70% < 15%):
    # Must NOT fail reject_serial_megakernel for <35% overlap when barriers=0!
    one_sided = (StageTiming("hbm_read", 113.4), StageTiming("cube", 4.36))
    ok = evaluate_overlap(one_sided, global_barrier_count=0, total_measured_us=116.0, fused=True)
    assert ok.code is GateCode.PASS and ok.overlap_waived is True and ok.required_overlap == 0.0
    assert ok.ideal_overlap_ratio == pytest.approx(4.36 / 117.76)
    # Multi-barrier serial wrapper on a one-sided kernel is STILL rejected.
    bad_serial = evaluate_overlap(one_sided, global_barrier_count=3, total_measured_us=117.76, fused=True)
    assert bad_serial.code is GateCode.SERIAL

    # 3. Partially asymmetric kernel (read=75, cube=25 -> ideal=25% -> effective min_overlap=12.5%):
    asym = (StageTiming("hbm_read", 75.0), StageTiming("cube", 25.0))
    ok_asym = evaluate_overlap(asym, global_barrier_count=0, total_measured_us=85.0, fused=True)
    assert ok_asym.code is GateCode.PASS and not ok_asym.overlap_waived and ok_asym.required_overlap == pytest.approx(0.125)
    bad_asym = evaluate_overlap(asym, global_barrier_count=0, total_measured_us=95.0, fused=True)
    assert bad_asym.code is GateCode.SERIAL

    # 4. P1-10: Single validated SplitKReductionSpec contract in evaluate_overlap:
    split_k_stages = (StageTiming("splitk_gemm", 25.0), StageTiming("partial_reduce", 9.0))
    # Without split_k_spec, exposed=9/34=26.5% > 25% + 0% overlap rejects as SERIAL.
    assert evaluate_overlap(split_k_stages, global_barrier_count=1, total_measured_us=34.0, fused=True).code is GateCode.SERIAL
    # Arbitrary serial stages claiming split_k_reduction=True WITHOUT explicit partial+reduce stage identities FAIL!
    no_stage_ids = evaluate_overlap(
        split_k_stages, global_barrier_count=1, total_measured_us=34.0, fused=True,
        split_k_reduction=True, handoff_bytes=65_536, stage_hbm_bytes=4_194_304,
    )
    assert no_stage_ids.code is GateCode.SERIAL and no_stage_ids.split_k_exception_used is False
    # With validated SplitKReductionSpec matching partial+reduce stages and compact handoff (<= 5%): PASS!
    valid_spec = SplitKReductionSpec("splitk_gemm", "partial_reduce", 65_536, 4_194_304)
    sk_ok = evaluate_overlap(
        split_k_stages, global_barrier_count=1, total_measured_us=34.0, fused=True,
        split_k_spec=valid_spec, compulsory_hbm_bytes=4_194_304,
    )
    assert sk_ok.code is GateCode.PASS and sk_ok.split_k_exception_used is True
    # Inflating stage_hbm_bytes above independently established compulsory_hbm_bytes is rejected!
    inflated_hbm = evaluate_overlap(
        split_k_stages, global_barrier_count=1, total_measured_us=34.0, fused=True,
        split_k_spec=valid_spec, compulsory_hbm_bytes=512_000,
    )
    assert inflated_hbm.code is GateCode.SERIAL and inflated_hbm.split_k_exception_used is False
    # 3-stage pipeline: Split-K waives ONLY partial->reduce, NEVER an unrelated serial third stage!
    three_stage = (StageTiming("splitk_gemm", 25.0), StageTiming("partial_reduce", 9.0), StageTiming("extra_stage", 30.0))
    serial_third = evaluate_overlap(
        three_stage, global_barrier_count=1, total_measured_us=64.0, fused=True, split_k_spec=valid_spec,
    )
    assert serial_third.code is GateCode.SERIAL
    overlapped_third = evaluate_overlap(
        three_stage, global_barrier_count=1, total_measured_us=36.0, fused=True, split_k_spec=valid_spec,
    )
    assert overlapped_third.code is GateCode.PASS and overlapped_third.split_k_exception_used is True
    # Fat handoff (>5%), missing bytes, wrong stage names, or >1 barrier are all rejected.
    for barriers, hb, sb, p_s, r_s in (
        (2, 65_536, 4_194_304, "splitk_gemm", "partial_reduce"),
        (1, 500_000, 4_000_000, "splitk_gemm", "partial_reduce"),
        (1, 0, 4_000_000, "splitk_gemm", "partial_reduce"),
        (1, 65_536, 4_194_304, "other_stage", "partial_reduce"),
    ):
        bad_sk = evaluate_overlap(
            split_k_stages, global_barrier_count=barriers, total_measured_us=34.0, fused=True,
            split_k_reduction=True, handoff_bytes=hb, stage_hbm_bytes=sb,
            split_k_partial_stage=p_s, split_k_reduce_stage=r_s,
        )
        assert bad_sk.code is GateCode.SERIAL and bad_sk.split_k_exception_used is False

    # 5. Controlled Split-K exception in evaluate_sublayer_dispatch (token_parallel small-M tall-K):
    cut_spec = KernelCutSpec(
        "hc_splitk_gemm", "hc_splitk_reduce", "split_k_reduction",
        handoff_bytes=65_536, stage_hbm_bytes=4_194_304,
        reason="small-M tall-K Split-K saturating 32 AIC cores",
    )
    assert cut_spec.to_split_k_spec() == SplitKReductionSpec(
        "hc_splitk_gemm", "hc_splitk_reduce", 65_536, 4_194_304,
        reason="small-M tall-K Split-K saturating 32 AIC cores",
    )
    tp_splitk_ok = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("hc_splitk_gemm", DispatchRole.CORE),
            BlockKernelDispatch("hc_splitk_reduce", DispatchRole.CORE),
            BlockKernelDispatch("residual_add", DispatchRole.RESIDUAL),
        ),
        (cut_spec,),
        compulsory_hbm_bytes=4_194_304,
    )
    assert tp_splitk_ok.code is GateCode.PASS
    assert (tp_splitk_ok.allowed_core_dispatches, tp_splitk_ok.max_total_dispatches) == (2, 3)

    # Generic global_barrier in token_parallel cannot masquerade as split_k_reduction.
    tp_global_reject = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("hc_splitk_gemm", DispatchRole.CORE),
            BlockKernelDispatch("hc_splitk_reduce", DispatchRole.CORE),
        ),
        (KernelCutSpec("hc_splitk_gemm", "hc_splitk_reduce", "global_barrier", handoff_bytes=65_536, stage_hbm_bytes=4_194_304),),
        split_k_reduction=True,
    )
    assert tp_global_reject.code is GateCode.DISPATCH_BUDGET

    # Non-compact Split-K handoff (>5%), inflated stage_hbm_bytes, or >1 Split-K barrier is rejected.
    tp_splitk_fat = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("hc_splitk_gemm", DispatchRole.CORE),
            BlockKernelDispatch("hc_splitk_reduce", DispatchRole.CORE),
        ),
        (KernelCutSpec("hc_splitk_gemm", "hc_splitk_reduce", "split_k_reduction", handoff_bytes=500_000, stage_hbm_bytes=4_000_000),),
    )
    assert tp_splitk_fat.code is GateCode.DISPATCH_BUDGET and "handoff ratio" in tp_splitk_fat.reason

    tp_splitk_inflated = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("hc_splitk_gemm", DispatchRole.CORE),
            BlockKernelDispatch("hc_splitk_reduce", DispatchRole.CORE),
        ),
        (cut_spec,),
        compulsory_hbm_bytes=512_000,
    )
    assert tp_splitk_inflated.code is GateCode.DISPATCH_BUDGET and "handoff ratio" in tp_splitk_inflated.reason

    tp_splitk_two = evaluate_sublayer_dispatch(
        "token_parallel",
        (
            BlockKernelDispatch("s1", DispatchRole.CORE),
            BlockKernelDispatch("s2", DispatchRole.CORE),
            BlockKernelDispatch("s3", DispatchRole.CORE),
        ),
        (
            KernelCutSpec("s1", "s2", "split_k_reduction", handoff_bytes=16_384, stage_hbm_bytes=4_000_000),
            KernelCutSpec("s2", "s3", "split_k_reduction", handoff_bytes=16_384, stage_hbm_bytes=4_000_000),
        ),
    )
    assert tp_splitk_two.code is GateCode.DISPATCH_BUDGET and "at most 1 compact split_k_reduction" in tp_splitk_two.reason


def test_linearity_rejects_diagonal_grids_inconsistent_floors_and_missing_baselines():
    # P1-11: Diagonal-only grid [(1024, 32), (2048, 64)] has 0 neighbor comparisons -> FAIL!
    diagonal = (
        LinearityPoint(1024, 32, 40.0, 60.0, 25.0),
        LinearityPoint(2048, 64, 160.0, 240.0, 100.0),
    )
    diag_gate = evaluate_linearity(diagonal)
    assert diag_gate.code is GateCode.LINEARITY
    assert diag_gate.worst_neighbor_ratio == 0.0
    assert "neighbor" in diag_gate.reason

    # P1-11: Physical floor > measured_us -> FAIL!
    bad_floor = (
        LinearityPoint(1024, 32, 20.0, 40.0, 25.0),
        LinearityPoint(2048, 32, 40.0, 80.0, 35.0),
    )
    floor_gate = evaluate_linearity(bad_floor)
    assert floor_gate.code is GateCode.LINEARITY and "physical floor" in floor_gate.reason

    # P1-11: Missing or unmeasured baseline_us -> FAIL!
    no_base = (
        LinearityPoint(1024, 32, 40.0, None, 25.0),
        LinearityPoint(2048, 32, 80.0, None, 50.0),
    )
    no_base_gate = evaluate_linearity(no_base)
    assert no_base_gate.code is GateCode.LINEARITY and "baseline_us" in no_base_gate.reason

    unmeasured_base = (
        LinearityPoint(1024, 32, 40.0, 40.0, 25.0, baseline_measured=False),
        LinearityPoint(2048, 32, 80.0, 80.0, 50.0, baseline_measured=False),
    )
    unmeas_gate = evaluate_linearity(unmeasured_base)
    assert unmeas_gate.code is GateCode.LINEARITY and "baseline_us" in unmeas_gate.reason
