# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock offline tests for mindie_agent.kernel.target_kit.distributed_bench."""

from __future__ import annotations

import dataclasses
import json
import multiprocessing
import sys
import time
from pathlib import Path

import pytest
from mindie_agent.kernel.target_kit.distributed_bench import (
    SUPPORTED_COLLECTIVE_OPS,
    SUPPORTED_OVERLAP_MODES,
    AlphaBetaFit,
    CollectiveSweepResult,
    CommComputeDecomposition,
    PreQuantComparison,
    _build_cli_parser,
    _join_spawn_context_with_deadline,
    _resolve_init_method,
    build_collective_point,
    collective_busbw_factor,
    collective_payload_bytes_per_rank,
    compare_pre_comm_quantization,
    decompose_comm_compute,
    dtype_element_bytes,
    fit_collective_alpha_beta,
    is_wire_transport_proxy_dtype,
    run_comm_compute_overlap_bench,
    run_distributed_collective_sweep,
    select_alpha_beta_fit,
)


def _sleep_forever_worker(duration_s: float) -> None:
    time.sleep(duration_s)


class _RealChildProcessContext:
    """Minimal real multiprocessing ProcessContext adapter for deadline cleanup verification."""

    def __init__(self, processes: list[multiprocessing.Process]) -> None:
        self.processes = processes

    def join(self, timeout: float | None = None) -> bool:
        deadline = time.monotonic() + (timeout if timeout is not None else 0.0)
        for proc in self.processes:
            remaining = max(0.0, deadline - time.monotonic()) if timeout is not None else None
            proc.join(timeout=remaining)
            if proc.is_alive():
                return False
        return True


def test_import_stays_torch_npu_free() -> None:
    assert "torch_npu" not in sys.modules
    assert SUPPORTED_COLLECTIVE_OPS == ("allgather", "reduce_scatter", "allreduce", "alltoall")
    assert dtype_element_bytes("bf16") == 2
    assert dtype_element_bytes("int8") == 1
    assert dtype_element_bytes("fp8_e4m3") == 1
    assert dtype_element_bytes("fp32") == 4


@pytest.mark.parametrize("world_size", [2, 4, 8, 16])
def test_exact_nccl_hccl_busbw_scaling_factors(world_size: int) -> None:
    single_ring = (world_size - 1) / world_size
    assert collective_busbw_factor("allgather", world_size) == pytest.approx(single_ring)
    assert collective_busbw_factor("reduce_scatter", world_size) == pytest.approx(single_ring)
    assert collective_busbw_factor("alltoall", world_size) == pytest.approx(single_ring)
    assert collective_busbw_factor("allreduce", world_size) == pytest.approx(2.0 * single_ring)

    # Verify algbw/busbw calculation and rank-skew metrics on CollectivePoint.
    payload_bytes = 16_000_000  # 16 MB
    rank_times = [100.0 + i * 5.0 for i in range(world_size)]
    worst_us = max(rank_times)
    mean_us = sum(rank_times) / world_size
    expected_algbw = payload_bytes / (worst_us * 1e3)

    for op in SUPPORTED_COLLECTIVE_OPS:
        pt = build_collective_point(
            op=op,
            world_size=world_size,
            payload_bytes_per_rank=payload_bytes,
            dtype="bf16",
            rank_times_us=rank_times,
        )
        factor = collective_busbw_factor(op, world_size)
        assert pt.worst_rank_us == pytest.approx(worst_us)
        assert pt.mean_rank_us == pytest.approx(mean_us)
        assert pt.algbw_gbps == pytest.approx(expected_algbw)
        assert pt.busbw_gbps == pytest.approx(expected_algbw * factor)
        assert pt.bus_bytes_per_rank == pytest.approx(payload_bytes * factor)
        assert pt.rank_skew_ratio == pytest.approx(worst_us / mean_us)


def test_payload_bytes_and_allgather_vs_alltoall_wire_amplification() -> None:
    # EP8 decode step: 4,608 rows/rank, hidden=2048, BF16 (2 B)
    ag_payload = collective_payload_bytes_per_rank("allgather", 8, 4608, 2048, "bf16")
    rs_payload = collective_payload_bytes_per_rank("reduce_scatter", 8, 4608, 2048, "bf16")
    a2a_payload = collective_payload_bytes_per_rank("alltoall", 8, 4608, 2048, "bf16")
    ar_payload = collective_payload_bytes_per_rank("allreduce", 8, 4608, 2048, "bf16")

    local_bytes = 4608 * 2048 * 2
    assert ag_payload == 8 * local_bytes
    assert rs_payload == 8 * local_bytes
    assert a2a_payload == local_bytes
    assert ar_payload == local_bytes

    # Physical wire bytes transmitted per rank: AllGather sends 8x more traffic than AllToAll at W=8!
    ag_bus = ag_payload * collective_busbw_factor("allgather", 8)
    a2a_bus = a2a_payload * collective_busbw_factor("alltoall", 8)
    assert ag_bus == pytest.approx(7.0 * local_bytes)
    assert a2a_bus == pytest.approx((7.0 / 8.0) * local_bytes)
    assert ag_bus / a2a_bus == pytest.approx(8.0)


@pytest.mark.parametrize("op", SUPPORTED_COLLECTIVE_OPS)
def test_alpha_beta_linear_regression_exact_recovery(op: str) -> None:
    world_size = 8
    true_alpha_us = 28.5
    true_beta_gbps = 180.0
    factor = collective_busbw_factor(op, world_size)

    payloads = (262_144, 1_048_576, 8_388_608, 33_554_432)
    points = []
    for payload in payloads:
        bus_bytes = payload * factor
        t_us = true_alpha_us + (bus_bytes / 1e3) / true_beta_gbps
        points.append(
            build_collective_point(
                op=op,
                world_size=world_size,
                payload_bytes_per_rank=payload,
                dtype="bf16",
                worst_rank_us=t_us,
                mean_rank_us=t_us * 0.98,
            )
        )

    fit = fit_collective_alpha_beta(points)
    assert isinstance(fit, AlphaBetaFit)
    assert fit.op == op
    assert fit.world_size == world_size
    assert fit.fixed_launch_us == pytest.approx(true_alpha_us, rel=1e-6)
    assert fit.effective_busbw_gbps == pytest.approx(true_beta_gbps, rel=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)
    assert fit.crossover_bus_bytes == pytest.approx(true_alpha_us * true_beta_gbps * 1e3, rel=1e-6)


def test_alpha_beta_regime_classification_and_edge_cases() -> None:
    # 1. Pure AICPU launch-bound: fixed 45 us dominates across small payloads.
    launch_points = [
        build_collective_point(
            op="alltoall",
            world_size=2,
            payload_bytes_per_rank=sz,
            dtype="bf16",
            worst_rank_us=45.0 + (sz * 0.5 / 1e3) / 200.0,
        )
        for sz in (65_536, 131_072, 262_144, 524_288)
    ]
    launch_fit = fit_collective_alpha_beta(launch_points)
    assert launch_fit.regime_hint == "AICPU_LAUNCH_BOUND"
    assert launch_fit.fixed_launch_us == pytest.approx(45.0, rel=1e-5)

    # 2. Pure link bandwidth-bound: large payloads saturate link bandwidth.
    bw_points = [
        build_collective_point(
            op="allgather",
            world_size=8,
            payload_bytes_per_rank=sz,
            dtype="bf16",
            worst_rank_us=12.0 + (sz * (7 / 8) / 1e3) / 100.0,
        )
        for sz in (4_000_000, 16_000_000, 32_000_000, 64_000_000)
    ]
    bw_fit = fit_collective_alpha_beta(bw_points)
    assert bw_fit.regime_hint == "LINK_BANDWIDTH_BOUND"
    assert bw_fit.effective_busbw_gbps == pytest.approx(100.0, rel=1e-5)

    # 3. Mixed sweep crossing from launch-bound small shapes to bw-bound large shapes.
    mixed_points = [
        build_collective_point(
            op="allgather",
            world_size=2,
            payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, r, 2048, "bf16"),
            dtype="bf16",
            worst_rank_us=30.0 + (r * 2048 * 2 / 1e3) / 150.0,
        )
        for r in (32, 128, 512, 4608)
    ]
    mixed_fit = fit_collective_alpha_beta(mixed_points)
    assert mixed_fit.regime_hint == "MIXED_LAUNCH_AND_BANDWIDTH"

    # 4. Flat / noisy non-increasing latency stays JSON-safe and reports AICPU_LAUNCH_BOUND.
    flat_points = [
        build_collective_point(
            op="allreduce",
            world_size=2,
            payload_bytes_per_rank=131_072,
            dtype="bf16",
            worst_rank_us=52.0,
        ),
        build_collective_point(
            op="allreduce",
            world_size=2,
            payload_bytes_per_rank=262_144,
            dtype="bf16",
            worst_rank_us=51.5,
        ),
    ]
    flat_fit = fit_collective_alpha_beta(flat_points)
    assert flat_fit.regime_hint == "AICPU_LAUNCH_BOUND"
    assert flat_fit.effective_busbw_gbps == 0.0
    assert flat_fit.crossover_bus_bytes is None
    json.dumps(flat_fit.to_dict(), allow_nan=False)

    # 5. Negative unconstrained intercept clamps via exact NNLS through origin (alpha == 0).
    superlinear_points = [
        build_collective_point(
            op="reduce_scatter",
            world_size=2,
            payload_bytes_per_rank=1_000_000,
            dtype="bf16",
            worst_rank_us=5.0,
        ),
        build_collective_point(
            op="reduce_scatter",
            world_size=2,
            payload_bytes_per_rank=20_000_000,
            dtype="bf16",
            worst_rank_us=150.0,
        ),
    ]
    nnls_fit = fit_collective_alpha_beta(superlinear_points)
    assert nnls_fit.fixed_launch_us == 0.0
    assert nnls_fit.effective_busbw_gbps > 0.0

    # 6. Poor R^2 positive slope and high-variance nonpositive slope report INSUFFICIENT_FIT_QUALITY (P1-25).
    noisy_pos_points = [
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=100_000, dtype="bf16", worst_rank_us=30.0),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=200_000, dtype="bf16", worst_rank_us=140.0),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=300_000, dtype="bf16", worst_rank_us=35.0),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=400_000, dtype="bf16", worst_rank_us=150.0),
    ]
    noisy_pos_fit = fit_collective_alpha_beta(noisy_pos_points)
    assert noisy_pos_fit.r_squared < 0.75
    assert noisy_pos_fit.regime_hint == "INSUFFICIENT_FIT_QUALITY"

    noisy_neg_points = [
        build_collective_point(op="allreduce", world_size=2, payload_bytes_per_rank=131_072, dtype="bf16", worst_rank_us=120.0),
        build_collective_point(op="allreduce", world_size=2, payload_bytes_per_rank=262_144, dtype="bf16", worst_rank_us=60.0),
    ]
    noisy_neg_fit = fit_collective_alpha_beta(noisy_neg_points)
    assert noisy_neg_fit.effective_busbw_gbps == 0.0
    assert noisy_neg_fit.regime_hint == "INSUFFICIENT_FIT_QUALITY"


def test_alpha_beta_validation_errors() -> None:
    pt = build_collective_point(
        op="allgather",
        world_size=2,
        payload_bytes_per_rank=1024,
        dtype="bf16",
        worst_rank_us=20.0,
    )
    with pytest.raises(ValueError, match="at least 2"):
        fit_collective_alpha_beta([pt])

    pt_same_size = build_collective_point(
        op="allgather",
        world_size=2,
        payload_bytes_per_rank=1024,
        dtype="bf16",
        worst_rank_us=22.0,
    )
    with pytest.raises(ValueError, match="distinct payload sizes"):
        fit_collective_alpha_beta([pt, pt_same_size])

    pt_other_op = build_collective_point(
        op="alltoall",
        world_size=2,
        payload_bytes_per_rank=2048,
        dtype="bf16",
        worst_rank_us=30.0,
    )
    with pytest.raises(ValueError, match="single op"):
        fit_collective_alpha_beta([pt, pt_other_op])

    pt_other_ws = build_collective_point(
        op="allgather",
        world_size=4,
        payload_bytes_per_rank=2048,
        dtype="bf16",
        worst_rank_us=30.0,
    )
    with pytest.raises(ValueError, match="single world_size"):
        fit_collective_alpha_beta([pt, pt_other_ws])

    # P2-05: build_collective_point strictly requires len(rank_times_us) == world_size.
    with pytest.raises(ValueError, match="must equal world_size"):
        build_collective_point(
            op="allgather",
            world_size=4,
            payload_bytes_per_rank=2048,
            dtype="bf16",
            rank_times_us=(20.0, 21.0),
        )
    with pytest.raises(ValueError, match="must equal world_size"):
        build_collective_point(
            op="allgather",
            world_size=2,
            payload_bytes_per_rank=2048,
            dtype="bf16",
            rank_times_us=(20.0, 21.0, 22.0),
        )
    with pytest.raises(ValueError, match="must equal world_size"):
        build_collective_point(
            op="allgather",
            world_size=2,
            payload_bytes_per_rank=2048,
            dtype="bf16",
            rank_times_us=(),
        )


def test_per_dtype_fit_selection_fp8_proxy_and_quant_overhead() -> None:
    # P1-27: FP8 wire-transport proxy flags & invalid reduction rejection.
    assert is_wire_transport_proxy_dtype("bf16") is False
    assert is_wire_transport_proxy_dtype("int8") is False
    assert is_wire_transport_proxy_dtype("fp8") is True
    assert is_wire_transport_proxy_dtype("fp8_e4m3") is True
    assert is_wire_transport_proxy_dtype("float8_e5m2") is True

    fp8_ag = build_collective_point(
        op="allgather", world_size=2, payload_bytes_per_rank=16_384, dtype="fp8_e4m3", worst_rank_us=40.0
    )
    bf16_ag = build_collective_point(
        op="allgather", world_size=2, payload_bytes_per_rank=32_768, dtype="bf16", worst_rank_us=70.0
    )
    assert fp8_ag.wire_transport_proxy is True
    assert bf16_ag.wire_transport_proxy is False

    for bad_op in ("allreduce", "reduce_scatter"):
        with pytest.raises(ValueError, match="wire-transport proxy"):
            build_collective_point(
                op=bad_op, world_size=2, payload_bytes_per_rank=16_384, dtype="fp8_e4m3", worst_rank_us=40.0
            )
        with pytest.raises(ValueError, match="wire-transport proxy"):
            run_distributed_collective_sweep(world_size=2, ops=(bad_op,), dtypes=("fp8",))
        with pytest.raises(ValueError, match="wire-transport proxy"):
            run_comm_compute_overlap_bench(world_size=2, collective_op=bad_op, dtype="float8_e4m3fn")

    # Conversion-inclusive compare_pre_comm_quantization with quant_overhead_us.
    comps_no_oh = compare_pre_comm_quantization((bf16_ag, fp8_ag), baseline_dtype="bf16", quantized_dtype="fp8_e4m3")
    assert len(comps_no_oh) == 1
    assert comps_no_oh[0].wire_transport_proxy is True
    assert comps_no_oh[0].quant_overhead_us == 0.0
    assert comps_no_oh[0].effective_quantized_us == pytest.approx(40.0)
    assert comps_no_oh[0].speedup_x == pytest.approx(70.0 / 40.0)

    comps_with_oh = compare_pre_comm_quantization(
        (bf16_ag, fp8_ag), baseline_dtype="bf16", quantized_dtype="fp8_e4m3", quant_overhead_us=40.0
    )
    assert comps_with_oh[0].quant_overhead_us == pytest.approx(40.0)
    assert comps_with_oh[0].effective_quantized_us == pytest.approx(80.0)
    assert comps_with_oh[0].speedup_x == pytest.approx(70.0 / 80.0)
    assert comps_with_oh[0].latency_saved_us == pytest.approx(-10.0)

    # P1-25: select_alpha_beta_fit picks exact matching (op, dtype) fit, never pooled fit.
    bf16_fit = AlphaBetaFit("allgather", 2, 42.0, 150.0, 0.99, "MIXED_LAUNCH_AND_BANDWIDTH")
    int8_fit = AlphaBetaFit("allgather", 2, 18.0, 180.0, 0.99, "MIXED_LAUNCH_AND_BANDWIDTH")
    pooled_fit = AlphaBetaFit("allgather", 2, 99.0, 120.0, 0.80, "MIXED_LAUNCH_AND_BANDWIDTH")
    sweep = CollectiveSweepResult(
        world_size=2,
        hidden_dim=2048,
        rows_list=(32, 4608),
        ops=("allgather",),
        dtypes=("bf16", "int8"),
        points=(bf16_ag,),
        alpha_beta_fits=(pooled_fit,),
        per_dtype_fits=(("bf16", bf16_fit), ("int8", int8_fit)),
        quant_comparisons=(),
    )
    assert select_alpha_beta_fit(sweep, "allgather", "bf16") == bf16_fit
    assert select_alpha_beta_fit(sweep, "allgather", "int8") == int8_fit
    assert select_alpha_beta_fit(sweep, "allgather", "fp16") is None
    assert select_alpha_beta_fit(sweep, "alltoall", "bf16") is None


def test_file_rendezvous_and_spawn_deadline_reaps_children(tmp_path: Path) -> None:
    # P1-24: default rendezvous uses unique local file:// store; explicit master_port keeps tcp://.
    init_file, port_none = _resolve_init_method(None, tmp_path)
    assert init_file.startswith("file://")
    assert str(tmp_path) in init_file
    assert port_none is None

    init_tcp, port_val = _resolve_init_method(29512, tmp_path)
    assert init_tcp == "tcp://127.0.0.1:29512"
    assert port_val == 29512

    with pytest.raises(ValueError, match="master_port"):
        _resolve_init_method(0, tmp_path)

    # Parent deadline terminates, kills if needed, and joins surviving worker processes cleanly.
    mp_ctx = multiprocessing.get_context("spawn")
    procs = [mp_ctx.Process(target=_sleep_forever_worker, args=(30.0,)) for _ in range(2)]
    for proc in procs:
        proc.start()
    spawn_ctx = _RealChildProcessContext(procs)

    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="parent wall-clock deadline"):
        _join_spawn_context_with_deadline(
            spawn_ctx,
            timeout_s=0.4,
            label="test_hang",
            poll_interval_s=0.05,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    for proc in procs:
        assert not proc.is_alive()
        assert proc.exitcode is not None


def test_pre_comm_quantization_comparison_bf16_vs_int8() -> None:
    alpha = 25.0
    beta = 160.0
    points = []
    for dt in ("bf16", "int8"):
        for rows in (32, 4608):
            payload = collective_payload_bytes_per_rank("allgather", 2, rows, 2048, dt)
            bus_bytes = payload * collective_busbw_factor("allgather", 2)
            t_us = alpha + (bus_bytes / 1e3) / beta
            points.append(
                build_collective_point(
                    op="allgather",
                    world_size=2,
                    payload_bytes_per_rank=payload,
                    dtype=dt,
                    worst_rank_us=t_us,
                )
            )

    comps = compare_pre_comm_quantization(points, baseline_dtype="bf16", quantized_dtype="int8")
    assert len(comps) == 2
    small_cmp, large_cmp = comps
    assert isinstance(small_cmp, PreQuantComparison)
    assert small_cmp.payload_reduction_x == pytest.approx(2.0)
    assert large_cmp.payload_reduction_x == pytest.approx(2.0)
    # Launch-bound small shape gets modest speedup; bw-bound large shape approaches 2x.
    assert 1.0 < small_cmp.speedup_x < 1.15
    assert large_cmp.speedup_x > 1.65
    assert large_cmp.latency_saved_us > small_cmp.latency_saved_us


def test_comm_compute_decomposition_and_allgather_row_explosion_diagnosis() -> None:
    # Real fe6a6562 EP8 combat scenario: 4,608 -> 36,864 BF16 rows, 16.9 ms comm, 4.7 ms exposed.
    ep8 = decompose_comm_compute(
        world_size=8,
        rows_per_rank=4608,
        hidden_dim=2048,
        isolated_comm_us=16_900.0,
        isolated_compute_us=21_800.0,
        overlapped_us=26_500.0,
        collective_op="allgather",
        dtype="bf16",
    )
    assert isinstance(ep8, CommComputeDecomposition)
    assert ep8.exposed_comm_us == pytest.approx(4_700.0)
    assert ep8.comm_phase_share == pytest.approx(16_900.0 / (16_900.0 + 21_800.0))
    assert ep8.overlap_ratio == pytest.approx((16_900.0 + 21_800.0 - 26_500.0) / 16_900.0)
    assert ep8.row_amplification_factor == pytest.approx(8.0)
    assert ep8.diagnosis == "ALLGATHER_ROW_AMPLIFICATION_TRY_PREQUANT_OR_ALLTOALL"
    assert "4608 -> 36864" in ep8.suggested_action
    assert "FP8/INT8" in ep8.suggested_action

    # AICPU launch-bound diagnosis.
    launch_diag = decompose_comm_compute(
        world_size=2,
        rows_per_rank=32,
        hidden_dim=2048,
        isolated_comm_us=60.0,
        isolated_compute_us=80.0,
        overlapped_us=120.0,
        collective_op="alltoall",
        fixed_launch_us=42.0,
    )
    assert launch_diag.diagnosis == "AICPU_LAUNCH_BOUND_FUSE_COLLECTIVE"
    assert launch_diag.row_amplification_factor == pytest.approx(1.0)

    # Poor dual-stream overlap diagnosis (nearly serialized + contention clamped to 0.0, raw retained < 0).
    poor_ovl = decompose_comm_compute(
        world_size=2,
        rows_per_rank=128,
        hidden_dim=2048,
        isolated_comm_us=200.0,
        isolated_compute_us=250.0,
        overlapped_us=470.0,  # slower than serial -> clamped to 0.0
        collective_op="alltoall",
    )
    assert poor_ovl.overlap_ratio == 0.0
    assert poor_ovl.raw_overlap_ratio == pytest.approx(-0.10)
    assert poor_ovl.timing_anomaly is False
    assert poor_ovl.exposed_comm_us == pytest.approx(220.0)
    assert poor_ovl.diagnosis == "POOR_COMM_COMPUTE_OVERLAP"

    # Link bandwidth-bound diagnosis (good overlap, but comm exceeds compute).
    bw_diag = decompose_comm_compute(
        world_size=8,
        rows_per_rank=4608,
        hidden_dim=2048,
        isolated_comm_us=500.0,
        isolated_compute_us=300.0,
        overlapped_us=510.0,
        collective_op="alltoall",
    )
    assert bw_diag.overlap_ratio == pytest.approx(290.0 / 300.0)
    assert bw_diag.raw_overlap_ratio == pytest.approx(290.0 / 300.0)
    assert bw_diag.timing_anomaly is False
    assert bw_diag.exposed_comm_us == pytest.approx(210.0)
    assert bw_diag.diagnosis == "LINK_BANDWIDTH_BOUND_QUANTIZE_PAYLOAD"

    # Compute-bound well-hidden diagnosis (small jitter within 10% -> raw 1.04 retained, clipped to 1.0, not anomalous).
    hidden_diag = decompose_comm_compute(
        world_size=2,
        rows_per_rank=128,
        hidden_dim=2048,
        isolated_comm_us=50.0,
        isolated_compute_us=400.0,
        overlapped_us=398.0,
        collective_op="alltoall",
    )
    assert hidden_diag.overlap_ratio == 1.0
    assert hidden_diag.raw_overlap_ratio == pytest.approx(1.04)
    assert hidden_diag.timing_anomaly is False
    assert hidden_diag.exposed_comm_us == 0.0
    assert hidden_diag.diagnosis == "COMPUTE_BOUND_COMM_WELL_HIDDEN"

    # P1-26: Physically anomalous timing (overlapped_us < 0.90*min or raw_overlap_ratio > 1.10) flagged explicitly!
    anomalous = decompose_comm_compute(
        world_size=2,
        rows_per_rank=128,
        hidden_dim=2048,
        isolated_comm_us=200.0,
        isolated_compute_us=220.0,
        overlapped_us=150.0,
        collective_op="alltoall",
    )
    assert anomalous.timing_anomaly is True
    assert anomalous.timing_anomaly_reason is not None
    assert anomalous.raw_overlap_ratio == pytest.approx((200.0 + 220.0 - 150.0) / 200.0)
    assert anomalous.overlap_ratio == 1.0
    assert anomalous.diagnosis == "ANOMALOUS_OVERLAP_TIMING_RECHECK_MEASUREMENT"

    # P1-26: EP gathered-consumer mode records actual W * rows_per_rank downstream GEMM row count.
    ep_consumer = decompose_comm_compute(
        world_size=4,
        rows_per_rank=512,
        hidden_dim=2048,
        isolated_comm_us=300.0,
        isolated_compute_us=450.0,
        overlapped_us=520.0,
        collective_op="allgather",
        overlap_mode="ep_gathered_consumer",
    )
    assert ep_consumer.overlap_mode == "ep_gathered_consumer"
    assert ep_consumer.compute_rows == 2048
    assert SUPPORTED_OVERLAP_MODES == ("independent_stream_potential", "ep_gathered_consumer")


def test_frozen_contracts_json_schema_and_offline_validation() -> None:
    pt_a = build_collective_point(
        op="allgather",
        world_size=2,
        payload_bytes_per_rank=262_144,
        dtype="bf16",
        rank_times_us=(32.0, 34.0),
    )
    pt_b = build_collective_point(
        op="allgather",
        world_size=2,
        payload_bytes_per_rank=18_874_368,
        dtype="bf16",
        rank_times_us=(145.0, 150.0),
    )
    fit = fit_collective_alpha_beta([pt_a, pt_b])
    decomp = decompose_comm_compute(
        world_size=2,
        rows_per_rank=4608,
        hidden_dim=2048,
        isolated_comm_us=150.0,
        isolated_compute_us=120.0,
        overlapped_us=195.0,
        collective_op="allgather",
    )
    sweep = CollectiveSweepResult(
        world_size=2,
        hidden_dim=2048,
        rows_list=(32, 4608),
        ops=("allgather",),
        dtypes=("bf16",),
        points=(pt_a, pt_b),
        alpha_beta_fits=(fit,),
        per_dtype_fits=(("bf16", fit),),
        quant_comparisons=(),
    )

    # Contracts are immutable frozen dataclasses.
    for obj, field_name in (
        (pt_a, "worst_rank_us"),
        (fit, "fixed_launch_us"),
        (decomp, "diagnosis"),
        (sweep, "world_size"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field_name, 0)

    # JSON schema exact keys and strict allow_nan=False round-trip.
    pt_json = json.loads(json.dumps(pt_a.to_dict(), allow_nan=False))
    assert set(pt_json) == {
        "op",
        "world_size",
        "payload_bytes_per_rank",
        "dtype",
        "worst_rank_us",
        "mean_rank_us",
        "algbw_gbps",
        "busbw_gbps",
        "wire_transport_proxy",
    }

    fit_json = json.loads(json.dumps(fit.to_dict(), allow_nan=False))
    assert set(fit_json) == {
        "op",
        "world_size",
        "fixed_launch_us",
        "effective_busbw_gbps",
        "r_squared",
        "regime_hint",
    }

    decomp_json = json.loads(json.dumps(decomp.to_dict(), allow_nan=False))
    assert set(decomp_json) == {
        "world_size",
        "rows_per_rank",
        "hidden_dim",
        "isolated_comm_us",
        "isolated_compute_us",
        "overlapped_us",
        "comm_phase_share",
        "overlap_ratio",
        "raw_overlap_ratio",
        "exposed_comm_us",
        "row_amplification_factor",
        "diagnosis",
        "suggested_action",
        "timing_anomaly",
        "timing_anomaly_reason",
        "overlap_mode",
        "compute_rows",
    }

    sweep_json = json.loads(json.dumps(sweep.to_dict(), allow_nan=False))
    assert set(sweep_json) == {
        "world_size",
        "hidden_dim",
        "rows_list",
        "ops",
        "dtypes",
        "points",
        "alpha_beta_fits",
        "per_dtype_fits",
        "quant_comparisons",
    }

    # Argument validation in NPU runners executes cleanly offline before touching torch_npu.
    with pytest.raises(ValueError, match="world_size"):
        run_distributed_collective_sweep(world_size=1)
    with pytest.raises(ValueError, match="unsupported collective op"):
        run_distributed_collective_sweep(world_size=2, ops=("broadcast",))
    with pytest.raises(ValueError, match="unsupported dtype"):
        run_comm_compute_overlap_bench(world_size=2, dtype="int4_invalid")
    with pytest.raises(ValueError, match="allgather"):
        run_comm_compute_overlap_bench(world_size=2, collective_op="alltoall", consume_gathered=True)
    with pytest.raises(ValueError, match="conflicting"):
        run_comm_compute_overlap_bench(
            world_size=2,
            collective_op="allgather",
            consume_gathered=True,
            mode="independent_stream_potential",
        )

    # CLI parser smoke check.
    parsed = _build_cli_parser().parse_args(
        [
            "--world-size",
            "2",
            "--rows",
            "32",
            "128",
            "512",
            "4608",
            "--hidden",
            "2048",
            "--consume-gathered",
            "--timeout",
            "90",
            "--json",
        ]
    )
    assert parsed.world_size == 2
    assert parsed.rows == [32, 128, 512, 4608]
    assert parsed.hidden_dim == 2048
    assert parsed.consume_gathered is True
    assert parsed.timeout == 90
    assert parsed.as_json is True
    assert "torch_npu" not in sys.modules
