# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact tests for Ordered-Silicon Structural Evaluation Metrics V2."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.schema.step import StepRequest
from scripts.dev.audit_stage_e_launch_parity import (
    Launch,
    aggregate_metrics_v2,
    compare_launches,
    compare_launches_v2,
    observed_launch,
    plan_launches,
    read_device_types,
)
from tests.sim.hub._fixtures import HubStepEvaluation
from tests.sim.hub._fixtures import compose_hub_case as compose_case
from tests.sim.hub._fixtures import evaluate_hub_step as evaluate_step

pytestmark = pytest.mark.tier0

_ROOT = Path(__file__).resolve().parents[3]
_CANN_CSV = _ROOT / "tests/profiler/fixtures/trace_structure/cann/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
_NZ_CSV = _ROOT / "tests/profiler/fixtures/r64_qbmm_dual_load/kernel_details.csv"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _mk(
    symbol: str, stream: str | None, *,
    in_s: tuple[str, ...] = ("4,512",), in_dt: tuple[str, ...] = ("bf16",),
    out_s: tuple[str, ...] = ("4,512",), out_dt: tuple[str, ...] = ("bf16",),
    in_ly: tuple[str, ...] | None = ("ND",), out_ly: tuple[str, ...] | None = ("ND",),
    sig: tuple[str, ...] = (), wait: tuple[str, ...] = (),
    cap: str | None = None, core: str | None = None, mix_blk: int | None = None,
    conc: bool | None = None, ov_span: tuple[int, int] | None = None,
) -> Launch:
    return Launch(
        symbol, stream, in_s, in_dt, out_s, out_dt, None, None, None, cap,
        in_ly, out_ly, sig, wait, core, None, mix_blk, conc, ov_span,
    )


def test_arbitrary_interleaving_zero_false_penalty_across_all_topologies() -> None:
    init, fork = _mk("Embedding", "0"), _mk("RmsNorm", "0", sig=("e_fork",))
    p1 = _mk("DynamicQuant", "0", in_s=("4,512",), out_s=("4,512",))
    p2 = _mk("QuantBatchMatmulV3", "0", in_s=("4,512",), out_s=("4,1024",))
    s1 = _mk("MatMulV2", "1", in_s=("4,512",), out_s=("4,256",), wait=("e_fork",))
    s2 = _mk("Swiglu", "1", in_s=("4,256",), out_s=("4,128",), sig=("e_join",))
    join = _mk("Add", "0", wait=("e_join",))
    sim = (init, fork, s1, s2, p1, p2, join)

    o_init, o_fork = _mk("Embedding", "171"), _mk("RmsNorm", "171")
    o_p1 = _mk("DynamicQuant", "171", in_s=("4,512",), out_s=("4,512",))
    o_p2 = _mk("QuantBatchMatmulV3", "171", in_s=("4,512",), out_s=("4,1024",))
    o_s1 = _mk("MatMulV2", "169", in_s=("4,512",), out_s=("4,256",))
    o_s2 = _mk("Swiglu", "169", in_s=("4,256",), out_s=("4,128",))
    o_join = _mk("Add", "171")
    all_interleavings = (
        (o_init, o_fork, o_s1, o_p1, o_s2, o_p2, o_join),
        (o_init, o_fork, o_s1, o_p1, o_p2, o_s2, o_join),
        (o_init, o_fork, o_s1, o_s2, o_p1, o_p2, o_join),
        (o_init, o_fork, o_p1, o_s1, o_p2, o_s2, o_join),
        (o_init, o_fork, o_p1, o_s1, o_s2, o_p2, o_join),
        (o_init, o_fork, o_p1, o_p2, o_s1, o_s2, o_join),
    )
    for obs in all_interleavings:
        v2 = compare_launches_v2(sim, obs)
        assert v2["stream_oracle_available"] is True and v2["per_stream_sym_lcs_ratio"] == 1.0
        assert v2["fork_join_mode"] == "asymmetric_causal" and v2["fork_join_boundary_acc"] == 1.0
        assert v2["matched_abi_acc"] == 1.0 and v2["matched_shape_acc"] == 1.0
        assert v2["matched_primary_shape_acc"] == 1.0 and v2["matched_dtype_acc"] == 1.0
        assert v2["matched_layout_acc"] == 1.0
    assert compare_launches(sim, all_interleavings[-1])["lcs_ratio"] < 1.0

    # Wide single-region interleaving [Fork, s1, s2, p1..p6, s3, Join] must NOT false-split.
    wide_p = tuple(_mk(f"OpP{k}", "0") for k in range(6))
    sim_wide = (
        _mk("RmsNorm", "0", sig=("wf",)),
        _mk("OpS1", "1", wait=("wf",)), _mk("OpS2", "1"), _mk("OpS3", "1", sig=("wj",)),
        *wide_p, _mk("Add", "0", wait=("wj",)),
    )
    obs_wide = (
        _mk("RmsNorm", "10"), _mk("OpS1", "7"), _mk("OpS2", "7"),
        *(op._replace(stream="10") for op in wide_p), _mk("OpS3", "7"), _mk("Add", "10"),
    )
    v2_wide = compare_launches_v2(sim_wide, obs_wide)
    assert v2_wide["fork_join_total"] == 1 and v2_wide["fork_join_boundary_acc"] == 1.0
    assert v2_wide["fork_join_exact_anchor_acc"] == 1.0
    assert v2_wide["mean_fork_slack"] == 0.0 and v2_wide["mean_join_slack"] == 0.0


def test_fork_join_boundary_catches_misalignment_swallowing_and_unlabeled_modes() -> None:
    sim = (
        _mk("Embedding", "0"), _mk("RmsNorm", "0", sig=("f0",)),
        _mk("MatMulV2", "1", wait=("f0",)), _mk("Swiglu", "1", sig=("j0",)),
        _mk("DynamicQuant", "0"), _mk("Add", "0", wait=("j0",)), _mk("Cast", "0"),
    )
    obs_ok = (
        _mk("Embedding", "10"), _mk("RmsNorm", "10"), _mk("MatMulV2", "7"),
        _mk("DynamicQuant", "10"), _mk("Swiglu", "7"), _mk("Add", "10"), _mk("Cast", "10"),
    )
    # 1. Pre-fork & 2. Post-join violations.
    obs_pre = (_mk("Embedding", "10"), _mk("MatMulV2", "7"), _mk("RmsNorm", "10"),
               _mk("DynamicQuant", "10"), _mk("Swiglu", "7"), _mk("Add", "10"), _mk("Cast", "10"))
    res_pre = compare_launches_v2(sim, obs_pre)
    assert res_pre["fork_join_boundary_acc"] == 0.0
    assert res_pre["fork_join_mismatches"][0]["kind"] == "fork_mismatch"

    obs_post = (_mk("Embedding", "10"), _mk("RmsNorm", "10"), _mk("MatMulV2", "7"),
                _mk("DynamicQuant", "10"), _mk("Add", "10"), _mk("Swiglu", "7"), _mk("Cast", "10"))
    res_post = compare_launches_v2(sim, obs_post)
    assert res_post["fork_join_boundary_acc"] == 0.0
    assert res_post["fork_join_mismatches"][0]["kind"] == "join_mismatch"

    # 3. Missing join signal in simulator.
    sim_no_join = (
        _mk("Embedding", "0"), _mk("RmsNorm", "0", sig=("f0",)),
        _mk("MatMulV2", "1", wait=("f0",)), _mk("Swiglu", "1"),
        _mk("DynamicQuant", "0"), _mk("Add", "0"), _mk("Cast", "0"),
    )
    res_no_join = compare_launches_v2(sim_no_join, obs_ok)
    assert res_no_join["fork_join_boundary_acc"] == 0.0
    assert res_no_join["fork_join_mismatches"][0]["kind"] == "missing_join_sync"

    # 4. Wide-window swallowing (sim omits inter-layer join between L0 and L1).
    sim_swallow = (
        _mk("RmsNorm", "0", sig=("f0",)), _mk("MatMulV2", "1", wait=("f0",)), _mk("Add", "0"),
        _mk("RmsNorm", "0"), _mk("MatMulV2", "1", sig=("j1",)), _mk("Add", "0", wait=("j1",)),
    )
    obs_two = (
        _mk("RmsNorm", "10"), _mk("MatMulV2", "7"), _mk("Add", "10"),
        _mk("RmsNorm", "10"), _mk("MatMulV2", "7"), _mk("Add", "10"),
    )
    res_swallow = compare_launches_v2(sim_swallow, obs_two)
    assert res_swallow["fork_join_boundary_acc"] == 0.0
    assert res_swallow["fork_join_mismatches"][0]["kind"] == "swallowed_multiple_regions"

    # 5. Valid single-region with fork/join symbols repeated inside P_win must NOT false-trigger swallow;
    #    hybrid 2-layer swallow (different boundary symbols, 10 primary ops apart) MUST be caught.
    sim_repro_a = (
        _mk("RmsNorm", "0", sig=("fa",)), _mk("MatMulV2", "1", wait=("fa",)),
        _mk("Swiglu", "1", sig=("ja",)), _mk("Add", "0"), _mk("RmsNorm", "0"), _mk("Add", "0", wait=("ja",)),
    )
    obs_repro_a = (
        _mk("RmsNorm", "10"), _mk("MatMulV2", "7"), _mk("Add", "10"),
        _mk("RmsNorm", "10"), _mk("Swiglu", "7"), _mk("Add", "10"),
    )
    assert compare_launches_v2(sim_repro_a, obs_repro_a)["fork_join_boundary_acc"] == 1.0

    mid_gap = tuple(_mk(f"Mid{k}", "0") for k in range(8))
    sim_hybrid = (
        _mk("AttnResFwd", "0", sig=("fh",)), _mk("MatMulV2", "1", wait=("fh",)), _mk("Swiglu", "1"),
        _mk("Add", "0"), *mid_gap, _mk("RmsNorm", "0"),
        _mk("MatMulV2", "1"), _mk("Swiglu", "1", sig=("jh",)), _mk("Cast", "0", wait=("jh",)),
    )
    obs_hybrid = (
        _mk("AttnResFwd", "10"), _mk("MatMulV2", "7"), _mk("Swiglu", "7"),
        _mk("Add", "10"), *(m._replace(stream="10") for m in mid_gap), _mk("RmsNorm", "10"),
        _mk("MatMulV2", "7"), _mk("Swiglu", "7"), _mk("Cast", "10"),
    )
    res_hybrid = compare_launches_v2(sim_hybrid, obs_hybrid)
    assert res_hybrid["fork_join_boundary_acc"] == 0.0
    assert res_hybrid["fork_join_mismatches"][0]["kind"] == "swallowed_multiple_regions"

    # 6. Over-wide 1-region window exposes slack and exact-anchor drop.
    sim_loose = (
        _mk("Embedding", "0", sig=("fe",)), _mk("RmsNorm", "0"),
        _mk("MatMulV2", "1", wait=("fe",)), _mk("Swiglu", "1", sig=("jl",)),
        _mk("DynamicQuant", "0"), _mk("Add", "0"), _mk("Cast", "0", wait=("jl",)),
    )
    res_loose = compare_launches_v2(sim_loose, obs_ok)
    assert res_loose["fork_join_exact_anchor_acc"] == 0.0
    assert res_loose["mean_fork_slack"] == 1.0 and res_loose["mean_join_slack"] == 1.0

    # 6. Single-stream asymmetry, single-stream N/A, and stream-unlabeled N/A.
    sim_single = tuple(row._replace(stream="0", signal_events=(), wait_events=()) for row in obs_ok)
    assert compare_launches_v2(sim_single, obs_ok)["fork_join_boundary_acc"] == 0.0
    assert compare_launches_v2(sim_single, sim_single)["fork_join_mode"] == "single_stream"
    assert compare_launches_v2(sim_single, sim_single)["fork_join_boundary_acc"] is None
    res_unlab = compare_launches_v2(sim, tuple(row._replace(stream=None) for row in obs_ok))
    assert res_unlab["stream_oracle_available"] is False
    assert res_unlab["per_stream_sym_lcs_ratio"] is None
    assert res_unlab["fork_join_boundary_acc"] is None


def test_core_vs_hygiene_accounting_and_per_stream_lcs_pairing() -> None:
    real_rows = read_device_types(_CANN_CSV)[:20]
    assert any(row.input_layouts is not None for row in real_rows)
    cast_idx = next(i for i, row in enumerate(real_rows) if row.symbol == "Cast")
    core_idx = next(i for i, row in enumerate(real_rows) if row.symbol == "AttnResFwd")
    sim_rows = tuple(r for i, r in enumerate(real_rows) if i not in {cast_idx, core_idx}) + (_mk("ViewCopy", "113"),)
    v2 = compare_launches_v2(sim_rows, real_rows)
    assert v2["core_missing_count"] + v2["hygiene_missing_count"] == v2["missing_count"] == 2
    assert v2["core_unexpected_count"] + v2["hygiene_unexpected_count"] == v2["unexpected_count"] == 1
    assert v2["hygiene_missing_by_kind"]["dtype"] == 1
    assert v2["hygiene_unexpected_by_kind"]["layout"] == 1
    assert v2["layout_hygiene_proxy"]["unexpected_by_op"]["ViewCopy"] == 1
    assert v2["matched_abi_acc"] == pytest.approx(v2["sym_f1"])

    # Per-stream LCS pairing prevents 1 extra prologue RmsNorm from shifting all layer shapes.
    obs_ctx = tuple(
        item for k in range(4)
        for item in (_mk(f"LayerAnchor{k}", "10"), _mk("RmsNorm", "10", in_s=(f"{k + 1},512",), out_s=(f"{k + 1},512",)))
    )
    sim_ctx = (_mk("RmsNorm", "0", in_s=("99,512",), out_s=("99,512",)), *obs_ctx)
    v2_shift = compare_launches_v2(sim_ctx, obs_ctx)
    assert v2_shift["matched_primary_shape_acc"] == 1.0
    assert v2_shift["sym_recall"] == 1.0
    assert v2_shift["sym_precision"] == pytest.approx(len(obs_ctx) / len(sim_ctx))


def test_shape_arity_dtype_and_real_nz_layout_redlines() -> None:
    nz_obs = read_device_types(_NZ_CSV)
    assert nz_obs[0].input_layouts == ("ND", "FRACTAL_NZ", "ND", "ND")

    # Simulator NZ matches silicon FRACTAL_NZ; PACKED_LATENT projects to ND; raw dist stays exact.
    nz_sim = tuple(
        row._replace(stream="0", input_layouts=("ND", "NZ", "PACKED_LATENT", "ND"), output_layouts=("ND",))
        for row in nz_obs
    )
    v2_ok = compare_launches_v2(nz_sim, nz_obs)
    assert v2_ok["layout_oracle_available"] is True and v2_ok["matched_layout_acc"] == 1.0
    assert v2_ok["sim_layout_distribution"]["NZ"] == 2 and v2_ok["sim_layout_distribution"]["PACKED_LATENT"] == 2

    nz_bad = tuple(row._replace(input_layouts=("ND", "ND", "ND", "ND")) for row in nz_sim)
    v2_bad = compare_launches_v2(nz_bad, nz_obs)
    assert v2_bad["matched_layout_acc"] == 0.0 and v2_bad["top_layout_mismatches"][0][0] == "QuantBatchMatmulV3"

    # When observed oracle lacks formats, report unavailable/None (never fake 1.0).
    nz_no_fmt = tuple(row._replace(input_layouts=None, output_layouts=None) for row in nz_obs)
    v2_no_fmt = compare_launches_v2(nz_sim, nz_no_fmt)
    assert v2_no_fmt["layout_oracle_available"] is False and v2_no_fmt["matched_layout_acc"] is None
    assert v2_no_fmt["sim_layout_distribution"]["NZ"] == 2

    # Real CANN NCL/NCHW/NCDHW -> ND, FRACTAL_NZ_C0_16 -> FRACTAL_NZ, NC1HWC0 stays distinct with raw diags.
    obs_fmt = (
        observed_launch("MatMulV3", "11", '"4,512;512,512"', "DT_BF16;DT_BF16", '"4,512"', "DT_BF16", 1.0,
                        in_formats="NCL;FRACTAL_NZ_C0_16", out_formats="NCHW"),
        observed_launch("Conv2D", "11", '"1,4,4,8"', "DT_BF16", '"1,4,4,8"', "DT_BF16", 1.0,
                        in_formats="NC1HWC0", out_formats="NCDHW"),
    )
    sim_fmt = (
        _mk("MatMulV3", "0", in_s=("4,512", "512,512"), in_dt=("bf16", "bf16"), out_s=("4,512",), out_dt=("bf16",), in_ly=("ND", "NZ"), out_ly=("ND",)),
        _mk("Conv2D", "0", in_s=("1,4,4,8",), in_dt=("bf16",), out_s=("1,4,4,8",), out_dt=("bf16",), in_ly=("ND",), out_ly=("ND",)),
    )
    v2_fmt = compare_launches_v2(sim_fmt, obs_fmt)
    assert v2_fmt["matched_layout_acc"] == pytest.approx(0.5)
    assert v2_fmt["top_layout_mismatches"][0][:2] == ("Conv2D", "in=NC1HWC0|out=ND(NCDHW)")

    # NULL layout token on a shaped port must NOT contaminate shape, arity, dtype, or comparable layout.
    obs_null_ly = (observed_launch("MatMulV3", "11", '"4,512;512,512"', "DT_BF16;DT_BF16", '"4,512"', "DT_BF16", 1.0, in_formats="ND;NULL", out_formats="ND"),)
    sim_null_ly = (_mk("MatMulV3", "0", in_s=("4,512", "512,512"), in_dt=("bf16", "bf16"), out_s=("4,512",), out_dt=("bf16",), in_ly=("ND", "ND"), out_ly=("ND",)),)
    v2_null_ly = compare_launches_v2(sim_null_ly, obs_null_ly)
    assert v2_null_ly["matched_shape_acc"] == 1.0 and v2_null_ly["matched_port_arity_acc"] == 1.0
    assert v2_null_ly["matched_dtype_acc"] == 1.0 and v2_null_ly["matched_layout_acc"] == 1.0

    # Separate primary shape bugs from optional-port arity and dtype bugs.
    obs_mix = (
        observed_launch("RmsNorm", "11", '"1,5120;5120"', "DT_BF16;DT_BF16", '"1,5120;1,1"', "DT_BF16;FLOAT", 1.0),
        observed_launch("GroupedMatmul", "11", '"48,5120;8,160,288,16,32;;;;8,4608,80,2;;8;48,80,2"',
                        "DT_FLOAT8_E4M3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0", '"48,4608"', "DT_BF16", 1.0),
        observed_launch("HcPre", "11", '"1,4,5120;24,20480"', "DT_BF16;FLOAT", '"1,5120"', "DT_BF16", 1.0),
        observed_launch("MatMulV3", "11", '"1,5120;64,5120"', "DT_BF16;DT_BF16", '"1,64"', "FLOAT", 1.0),
    )
    sim_mix = (
        _mk("RmsNorm", "0", in_s=("1,5120", "5120"), in_dt=("bf16", "bf16"), out_s=("1,5120",), out_dt=("bf16",)),
        _mk("GroupedMatmul", "0", in_s=("48,5120", "8,160,288,16,32", "8,4608,80,2", "8", "48,80,2"),
            in_dt=("fp8_e4m3", "fp4_e2m1", "fp8_e8m0", "int64", "fp8_e8m0"), out_s=("48,4608",), out_dt=("bf16",)),
        _mk("HcPre", "0", in_s=("1,5120", "24,20480"), in_dt=("bf16", "fp32"), out_s=("1,5120",), out_dt=("bf16",)),
        _mk("MatMulV3", "0", in_s=("1,5120", "64,5120"), in_dt=("bf16", "bf16"), out_s=("1,64",), out_dt=("bf16",)),
    )
    v2_mix = compare_launches_v2(sim_mix, obs_mix)
    assert v2_mix["matched_primary_shape_acc"] == pytest.approx(3 / 4) and v2_mix["matched_port_arity_acc"] == pytest.approx(3 / 4)
    assert v2_mix["top_primary_shape_mismatches"][0][0] == "HcPre" and v2_mix["top_port_arity_mismatches"][0][0] == "RmsNorm"
    assert v2_mix["matched_primary_dtype_acc"] == pytest.approx(3 / 4) and v2_mix["top_primary_dtype_mismatches"][0][0] == "MatMulV3"


def test_real_simulator_mso_open_until_join_and_suite_aggregation() -> None:
    case = compose_case(
        "kimi-k3.1", "Ascend910_9382",
        options={
            "layers": 4, "tp": 2, "ep": 2, "quant": "bf16", "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "admission_mode": _PROBE,
        },
    )
    ev = evaluate_step(case, StepRequest("decode", 1, 512, 2, scope="model", admission_mode=_PROBE))
    assert isinstance(ev, HubStepEvaluation)
    assert ev.evaluated_origin.physical_plan_sha256 == ev.physical_plan.physical_plan_sha256
    assert ev.physical_plan.logical_graph_sha256 == ev.logical_graph.logical_graph_sha256
    launches = plan_launches(ev.physical_plan, ev.evaluated_origin, 0)
    assert any(row.signal_events for row in launches) and any(row.wait_events for row in launches)
    assert any(row.input_layouts is not None for row in launches)
    assert len({row.core_type for row in launches if row.core_type is not None}) >= 3
    assert any(row.capture_mode is not None for row in launches)

    # Open-until-join-signal emits 4 regions across 4L kimi-k3.1 (3 FFN MSO + l3 sparse indexer aux).
    v2_self = compare_launches_v2(launches, launches)
    assert v2_self["fork_join_mode"] == "explicit_event" and v2_self["fork_join_total"] == 4
    assert v2_self["fork_join_boundary_acc"] == 1.0 and v2_self["per_stream_sym_lcs_ratio"] == 1.0
    assert v2_self["matched_core_type_acc"] == 1.0 and v2_self["matched_capture_mode_acc"] == 1.0
    assert compare_launches(launches, launches)["exact_ordered_match"] is True

    # Self-identity in asymmetric_causal mode against an unannotated stream-renamed copy (preserve distinct streams).
    stream_map = {"0": "15", "1": "13", "2": "17"}
    renamed_obs = tuple(
        row._replace(stream=stream_map.get(row.stream or "", "19"), signal_events=(), wait_events=())
        for row in launches
    )
    v2_asym_self = compare_launches_v2(launches, renamed_obs)
    assert v2_asym_self["fork_join_mode"] == "asymmetric_causal" and v2_asym_self["fork_join_total"] == 4
    assert v2_asym_self["fork_join_boundary_acc"] == 1.0

    unlabeled_obs = tuple(
        row._replace(stream=None, capture_mode=None, input_layouts=None, output_layouts=None,
                     signal_events=(), wait_events=(), core_type=None, concurrent_other_stream=None, overlap_ord_span=None)
        for row in launches
    )
    agg = aggregate_metrics_v2([v2_self, compare_launches_v2(launches, unlabeled_obs)])
    stream_agg, layout_agg = cast(dict[str, object], agg["stream"]), cast(dict[str, object], agg["layout"])
    core_agg, cap_agg = cast(dict[str, object], agg["core_type"]), cast(dict[str, object], agg["capture_mode"])
    assert agg["count"] == 2 and agg["matched_abi_acc"] == 1.0 and stream_agg["oracle_labeled_entries"] == 1
    assert stream_agg["fork_join_total"] == 4 and stream_agg["fork_join_boundary_acc"] == 1.0
    assert layout_agg["oracle_available_entries"] == 1 and core_agg["oracle_available_entries"] == 1
    assert core_agg["matched_core_type_acc"] == 1.0 and cap_agg["oracle_available_entries"] == 1
    assert cap_agg["matched_capture_mode_acc"] == 1.0


def test_v2b_core_type_capture_mode_abi_port_alignment_and_hw_overlap() -> None:
    real_rows = read_device_types(_CANN_CSV)[:10]
    assert any(row.core_type is not None for row in real_rows) and any(row.block_num is not None for row in real_rows)

    # 1. core_type (incl. mix_block_num==0 vs None/positive) + capture_mode (Model ID vs eager).
    obs_cc = (
        observed_launch("DynamicQuantV2", "10", '"4,512"', "DT_BF16", '"4,512"', "INT8", 1.0, core_type="MIX_AIV", mix_block_num=0, model_id="7", op_state="static"),
        observed_launch("QuantBatchMatmulV3", "10", '"4,512"', "INT8", '"4,512"', "DT_BF16", 1.0, core_type="MIX_AIC", mix_block_num=64, model_id="4294967295", op_state="static"),
        observed_launch("HcclLaunchAicpuKernel", "10", '"1"', "INT64", '"1"', "INT64", 1.0, core_type="AI_CPU", model_id="N/A"),
        observed_launch("hcom_allReduce_", "10", '"4,512"', "DT_BF16", '"4,512"', "DT_BF16", 1.0, core_type="COMMUNICATION", model_id="-1"),
        observed_launch("DsaHelper", "10", '"4,512"', "DT_BF16", '"4,512"', "DT_BF16", 1.0, core_type="DSA", model_id=""),
        observed_launch("LegacyMixOp", "10", '"4,512"', "DT_BF16", '"4,512"', "DT_BF16", 1.0, core_type="MIX_AIV"),
    )
    sim_cc = (
        _mk("DynamicQuantV2", "0", core="AIV", cap="aclgraph_full"),
        _mk("QuantBatchMatmulV3", "0", core="AIC", cap="aclgraph_piecewise"),
        _mk("HcclLaunchAicpuKernel", "0", core="AIV", cap=""),
        _mk("hcom_allReduce_", "0", core="HCCL", cap="none"),
        _mk("DsaHelper", "0", core="HCCL", cap="eager"),
        _mk("LegacyMixOp", "0", core="AIV", cap="eager"),
    )
    v2_cc = compare_launches_v2(sim_cc, obs_cc)
    assert v2_cc["core_type_oracle_available"] is True and v2_cc["matched_core_type_acc"] == pytest.approx(2 / 6)
    mm_ct = {sym: (o, s) for sym, o, s, _ in v2_cc["top_core_type_mismatches"]}
    assert mm_ct["QuantBatchMatmulV3"] == ("MIX(MIX_AIC,mix=64)", "AIC") and mm_ct["LegacyMixOp"] == ("MIX(MIX_AIV)", "AIV")
    assert mm_ct["HcclLaunchAicpuKernel"] == ("AICPU(AI_CPU)", "AIV") and mm_ct["DsaHelper"] == ("DSA", "HCCL")
    assert v2_cc["capture_mode_oracle_available"] is True and v2_cc["capture_mode_compared_count"] == 3
    assert v2_cc["matched_capture_mode_acc"] == pytest.approx(2 / 3)
    assert v2_cc["top_capture_mode_mismatches"] == [("QuantBatchMatmulV3", "eager", "aclgraph_piecewise", 1)]

    # 2. ABI primary payload alignment: Rule A (MC2 context 6164), Rule B (KvCompressEpilogV2), shape-only guard.
    obs_abi = (
        observed_launch("MoeDistributeDispatchV3", "10", '"6164;1,5120;1,6;;1"', "INT32;DT_BF16;INT32;DT_UNDEFINED;BOOL",
                        '"24,5120;24"', "INT8;FLOAT", 1.0, in_formats="ND;ND;ND;NULL;ND", out_formats="ND;ND"),
        observed_launch("MoeDistributeCombineV3", "10", '"6164;24,5120;1,6"', "INT32;DT_BF16;INT32", '"1,5120"', "DT_BF16", 1.0, in_formats="ND;ND;ND", out_formats="ND"),
        observed_launch("KvCompressEpilogV2", "10", '"400,128,1,544;1,512;1"', "DT_FLOAT8_E4M3FN;DT_BF16;INT64", '"400,128,1,544"', "DT_FLOAT8_E4M3FN", 1.0, in_formats="ND;ND;ND", out_formats="ND"),
        observed_launch("_write_keypool_caches_kernel", "10", '"1,512;1,64"', "DT_BF16;DT_BF16", '"1,512"', "DT_BF16", 1.0),
    )
    sim_abi = (
        _mk("MoeDistributeDispatchV3", "0", in_s=("1,5120", "1,6"), in_dt=("bf16", "fp32"), out_s=("6,5120", "6"), out_dt=("int8", "fp32"), in_ly=("ND", "ND"), out_ly=("ND", "ND")),
        _mk("MoeDistributeCombineV3", "0", in_s=("24,5120", "1,6"), in_dt=("bf16", "int32"), out_s=("1,5120",), out_dt=("bf16",), in_ly=("ND", "ND"), out_ly=("ND",)),
        _mk("KvCompressEpilogV2", "0", in_s=("1,512",), in_dt=("bf16",), out_s=("400,128,1,544",), out_dt=("bf16",)),
        _mk("_write_keypool_caches_kernel", "0", in_s=("1,512", "1,64"), in_dt=("bf16", "bf16"), out_s=("1,512",), out_dt=("bf16",)),
    )
    v2_abi = compare_launches_v2(sim_abi, obs_abi)
    assert v2_abi["matched_primary_dtype_acc"] == pytest.approx(3 / 4) and v2_abi["matched_primary_shape_acc"] == pytest.approx(3 / 4)
    assert v2_abi["top_primary_dtype_mismatches"] == [("KvCompressEpilogV2", "in=bf16|out=fp8_e4m3", "in=bf16|out=bf16", 1)]
    assert v2_abi["top_primary_shape_mismatches"] == [("MoeDistributeDispatchV3", "in=1,5120|out=24,5120", "in=1,5120|out=6,5120", 1)]
    assert v2_abi["matched_primary_layout_acc"] == 1.0
    # Shape-only MC2 launch (in_dtypes=None) must NOT mis-shift port 0.
    v2_sh_only = compare_launches_v2(
        (Launch("MoeDistributeDispatchV3", "0", ("1,5120",), None, ("6,5120",), None),),
        (Launch("MoeDistributeDispatchV3", "10", ("6164", "1,5120"), None, ("6,5120",), None),),
    )
    assert v2_sh_only["matched_primary_shape_acc"] == 0.0

    # 3. Pure-topology hardware overlap verification, out-of-window guard, unlabeled-stream flag & aggregation.
    sim_ov = (_mk("RmsNorm", "0", sig=("f",)), _mk("MatMulV2", "1", wait=("f",), sig=("j",)), _mk("DynamicQuant", "0"), _mk("Add", "0", wait=("j",)))
    obs_ov = (_mk("RmsNorm", "10", conc=False), _mk("MatMulV2", "7", conc=True, ov_span=(2, 2)), _mk("DynamicQuant", "10", conc=True, ov_span=(1, 1)), _mk("Add", "10", conc=False))
    v2_ov = compare_launches_v2(sim_ov, obs_ov)
    assert v2_ov["hw_overlap_oracle_available"] is True and v2_ov["obs_hw_concurrent_op_count"] == 2
    assert v2_ov["fork_join_hw_overlap_verified_count"] == 1 and v2_ov["fork_join_hw_overlap_verified_ratio"] == 1.0
    v2_oow = compare_launches_v2(sim_ov, (obs_ov[0], obs_ov[1]._replace(overlap_ord_span=(99, 100)), obs_ov[2], obs_ov[3]))
    assert v2_oow["fork_join_hw_overlap_verified_count"] == 0 and v2_oow["fork_join_hw_overlap_verified_ratio"] == 0.0
    v2_unlab_ov = compare_launches_v2(sim_ov, tuple(r._replace(stream=None) for r in obs_ov))
    assert v2_unlab_ov["obs_unlabeled_stream_hw_overlap_detected"] is True and v2_unlab_ov["obs_unlabeled_stream_hw_concurrent_op_count"] == 2
    hw_agg = cast(dict[str, object], aggregate_metrics_v2([v2_ov, v2_oow, v2_unlab_ov])["hw_overlap"])
    assert hw_agg["fork_join_hw_overlap_verified_count"] == 1 and hw_agg["fork_join_hw_overlap_verified_ratio"] == pytest.approx(0.5)
    assert hw_agg["obs_unlabeled_stream_hw_overlap_entries"] == 1


def test_v2c_sequence_bracketed_observed_capture_mode() -> None:
    def _obs_cap(symbol: str, model_id: str | None) -> Launch:
        return observed_launch(
            symbol, "175", '"1,512"', "DT_BF16", '"1,512"', "DT_BF16", 1.0, model_id=model_id,
        )

    # (a) Sandwiched Triton/SuperKernel inside unbroken ACLGraph (mid=47 -> 4294967295 -> 47) -> aclgraph.
    obs_in_graph = (
        _obs_cap("MatMulV2", "47"),
        _obs_cap("_minimax_qknorm_rope_cache_kernel", "4294967295"),
        _obs_cap("MsaIndexScore", "47"),
    )
    sim_in_graph = (
        _mk("MatMulV2", "0", cap="aclgraph_full"),
        _mk("_minimax_qknorm_rope_cache_kernel", "0", cap="aclgraph_full"),
        _mk("MsaIndexScore", "0", cap="aclgraph_full"),
    )
    v2_in_graph = compare_launches_v2(sim_in_graph, obs_in_graph)
    assert v2_in_graph["capture_mode_oracle_available"] is True
    assert v2_in_graph["capture_mode_compared_count"] == 3
    assert v2_in_graph["matched_capture_mode_acc"] == 1.0
    assert v2_in_graph["top_capture_mode_mismatches"] == []
    # Bracketing uses the full ordered obs sequence before pairing (even if flanking ops are missing in sim).
    v2_unpaired_flanks = compare_launches_v2(
        (_mk("_minimax_qknorm_rope_cache_kernel", "0", cap="aclgraph_full"),),
        obs_in_graph,
    )
    assert v2_unpaired_flanks["capture_mode_compared_count"] == 1
    assert v2_unpaired_flanks["matched_capture_mode_acc"] == 1.0

    # (b) PIECEWISE FIA break between different graph IDs (47 -> 4294967295 -> 48) -> eager.
    obs_piecewise = (
        _obs_cap("RmsNorm", "47"),
        _obs_cap("SparseFlashAttentionVllm", "4294967295"),
        _obs_cap("QuantBatchMatmulV3", "48"),
    )
    sim_piecewise_ok = (
        _mk("RmsNorm", "0", cap="aclgraph_piecewise"),
        _mk("SparseFlashAttentionVllm", "0", cap="eager"),
        _mk("QuantBatchMatmulV3", "0", cap="aclgraph_piecewise"),
    )
    v2_pw_ok = compare_launches_v2(sim_piecewise_ok, obs_piecewise)
    assert v2_pw_ok["capture_mode_compared_count"] == 3
    assert v2_pw_ok["matched_capture_mode_acc"] == 1.0
    sim_piecewise_bad = (
        _mk("RmsNorm", "0", cap="aclgraph_piecewise"),
        _mk("SparseFlashAttentionVllm", "0", cap="aclgraph_piecewise"),
        _mk("QuantBatchMatmulV3", "0", cap="aclgraph_piecewise"),
    )
    v2_pw_bad = compare_launches_v2(sim_piecewise_bad, obs_piecewise)
    assert v2_pw_bad["matched_capture_mode_acc"] == pytest.approx(2 / 3)
    assert v2_pw_bad["top_capture_mode_mismatches"] == [
        ("SparseFlashAttentionVllm", "eager", "aclgraph_piecewise", 1),
    ]

    # (c) Pre/post-graph edge ops (before first valid mid / after last valid mid) -> eager.
    obs_edges = (
        _obs_cap("GatherV2", "4294967295"),
        _obs_cap("AddRmsNorm", "47"),
        _obs_cap("QuantBatchMatmulV3", "47"),
        _obs_cap("MatMulV2", "-1"),
    )
    sim_edges = (
        _mk("GatherV2", "0", cap="eager"),
        _mk("AddRmsNorm", "0", cap="decode_only_graph_capture"),
        _mk("QuantBatchMatmulV3", "0", cap="decode_only_graph_capture"),
        _mk("MatMulV2", "0", cap="eager"),
    )
    v2_edges = compare_launches_v2(sim_edges, obs_edges)
    assert v2_edges["capture_mode_compared_count"] == 4
    assert v2_edges["matched_capture_mode_acc"] == 1.0

    # (d) Pure enforce_eager step (zero valid model_id) -> every sentinel is eager.
    obs_eager = (
        _obs_cap("RmsNorm", "4294967295"),
        _obs_cap("_minimax_qknorm_rope_cache_kernel", "4294967295"),
        _obs_cap("MatMulV2", "-1"),
    )
    sim_eager = (
        _mk("RmsNorm", "0", cap="none"),
        _mk("_minimax_qknorm_rope_cache_kernel", "0", cap="eager"),
        _mk("MatMulV2", "0", cap="none"),
    )
    v2_eager = compare_launches_v2(sim_eager, obs_eager)
    assert v2_eager["capture_mode_oracle_available"] is True
    assert v2_eager["capture_mode_compared_count"] == 3
    assert v2_eager["matched_capture_mode_acc"] == 1.0

    # (e) Empty / N/A / None / non-numeric model_id -> None (excluded), without breaking neighbor bracketing.
    obs_nulls = (
        _obs_cap("MatMulV2", "47"),
        _obs_cap("HcclLaunchAicpuKernel", "N/A"),
        _obs_cap("_minimax_qknorm_rope_cache_kernel", "4294967295"),
        _obs_cap("DsaHelper", ""),
        _obs_cap("UnlabeledOp", None),
        Launch("MalformedMidOp", "175", ("1,512",), ("bf16",), ("1,512",), ("bf16",), capture_mode="aclgraph", model_id="unknown_tag"),
        _obs_cap("GenericBlockSparseAttention", "47"),
    )
    sim_nulls = (
        _mk("MatMulV2", "0", cap="aclgraph_full"),
        _mk("HcclLaunchAicpuKernel", "0", cap="eager"),
        _mk("_minimax_qknorm_rope_cache_kernel", "0", cap="aclgraph_full"),
        _mk("DsaHelper", "0", cap="eager"),
        _mk("UnlabeledOp", "0", cap="eager"),
        _mk("MalformedMidOp", "0", cap="eager"),
        _mk("GenericBlockSparseAttention", "0", cap="aclgraph_full"),
    )
    v2_nulls = compare_launches_v2(sim_nulls, obs_nulls)
    assert v2_nulls["capture_mode_oracle_available"] is True
    assert v2_nulls["capture_mode_compared_count"] == 3
    assert v2_nulls["matched_capture_mode_acc"] == 1.0
    assert v2_nulls["top_capture_mode_mismatches"] == []

    # Oracle unavailable when all observed rows have null/non-numeric model_id.
    null_idxs = (1, 3, 4, 5)
    v2_unavail = compare_launches_v2(
        tuple(sim_nulls[i] for i in null_idxs),
        tuple(obs_nulls[i] for i in null_idxs),
    )
    assert v2_unavail["capture_mode_oracle_available"] is False
    assert v2_unavail["capture_mode_compared_count"] == 0
    assert v2_unavail["matched_capture_mode_acc"] is None
