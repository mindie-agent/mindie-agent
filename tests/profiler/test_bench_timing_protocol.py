# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Timing arithmetic, CPU smoke, and real Ascend event protocol regressions."""

from __future__ import annotations

import math
import time

import pytest
from mindie_agent.profiler.bench import timing
from mindie_agent.profiler.bench.subgraph_runtime import TorchJointRuntime
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import admit_live_npu_context, require_live_npu

MIB = 1024 * 1024
GIB = 1024 * MIB


@pytest.fixture(autouse=True)
def _torch_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))


@pytest.fixture
def live_timing():
    torch, _, context = admit_live_npu_context(l2_bytes=None, allocate=False)
    try:
        yield torch, context["runtime"]
    finally:
        timing.close_context(context)


def _blocker(torch, runtime):
    unit = timing.make_blocker_unit_op(torch, 0, size=4096)
    calibrated = timing.calibrate_blocker(runtime, unit)
    return calibrated.build_arm(unit), calibrated.receipt()


@pytest.mark.parametrize("l2_mib,slots,total_mib", [
    (96, 36, 288),
    (168, 63, 504),
    (192, 72, 576),
])
def test_cold_ring_is_three_times_l2_disjoint_slots(l2_mib, slots, total_mib):
    plan = timing.cold_ring_plan(l2_mib * MIB)
    assert plan["slots"] == slots
    assert plan["total_mib"] == total_mib
    assert plan["required_mib"] == 3 * l2_mib
    assert plan["total_bytes"] >= 3 * l2_mib * MIB
    assert plan["disjoint_cacheline"] is True
    assert plan["slot_stride_bytes"] % timing.CACHELINE_BYTES == 0
    assert plan["hot_control"]["slots"] == 1
    assert plan["hot_control"]["label"] == "hot_control"


def test_cold_ring_refuses_unknown_l2_and_aligns_odd_slots():
    with pytest.raises(ProfilerUsageError, match="bench_l2_unknown"):
        timing.cold_ring_plan(None)
    plan = timing.cold_ring_plan(96 * MIB, slot_bytes=1000)
    assert plan["slot_stride_bytes"] == 1024
    assert plan["slot_bytes"] == 1000


def test_ring_rotation_advances_and_hot_control_reuses_one_slot():
    plan = timing.cold_ring_plan(96 * MIB)
    ring = timing.ColdRing(None, plan, ordinal=0)
    first = ring.rotate()
    second = ring.rotate()
    assert first["offset_bytes"] == 0
    assert second["offset_bytes"] == plan["slot_stride_bytes"]
    assert first["reuse_distance_slots"] == plan["slots"]
    assert ring.hot() == {"slot_index": 0, "offset_bytes": 0,
                          "reuse_distance_slots": 0, "kind": "hot_control"}
    assert ring.receipt()["rotations"] == 2
    ring.close()
    assert ring.allocated is False


@pytest.mark.parametrize("unit_ms,repeats,calibrated", [
    (0.05, 50, True),
    (0.025, 100, True),
    (3.0, 1, False),
])
def test_stream_blocker_calibration(unit_ms, repeats, calibrated):
    blocker = timing.StreamBlocker().calibrate(unit_ms, unit_host_ms=0.005)
    assert blocker.repeats == repeats
    assert blocker.calibrated is calibrated
    assert blocker.receipt()["estimated_ms"] == pytest.approx(unit_ms * repeats)
    with pytest.raises(ProfilerUsageError):
        timing.StreamBlocker().calibrate(0)


@pytest.mark.live_npu
def test_calibrate_blocker_measures_one_unit_and_sizes_the_prefix(live_timing):
    torch, runtime = live_timing
    unit = timing.make_blocker_unit_op(torch, 0, size=4096)
    blocker = timing.calibrate_blocker(runtime, unit)
    assert 0 < blocker.unit_ms < timing.BLOCKER_TARGET_MS
    assert blocker.repeats == max(1, round(timing.BLOCKER_TARGET_MS / blocker.unit_ms))
    assert blocker.calibrated is True
    assert blocker.effective_hold_ms > 0


@pytest.mark.live_npu
def test_protocol_reports_5_plus_3x20_and_both_modes_for_small_ops(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime)
    tensor = torch.zeros(256, device="npu")

    def enqueue():
        tensor.add_(1)

    arm, receipt = _blocker(torch, runtime)
    payload = protocol.run(enqueue, case_id="d1.vector", nbytes=1024,
                           blocker=arm, blocker_receipt=receipt)
    assert payload["warmups"] == 5
    assert payload["trials"] == 3
    assert payload["repeats"] == 20
    assert payload["startup_ms"] == 0.0
    assert payload["inclusive_minimum"] is True
    assert sorted(payload["modes"]) == ["eager", "stream_saturated"]
    for mode in payload["modes"].values():
        assert len(mode["trials"]) == 3
        assert all(len(trial["repeats_us"]) == 20 for trial in mode["trials"])
        assert mode["repeat_count"] == 60
    saturated = payload["modes"]["stream_saturated"]
    assert 0 < payload["minimum_ms"] < 0.05
    assert saturated["trials"][0]["stream_saturated_qualified"] is True
    assert payload["modes"]["eager"]["qualified"] is True
    assert saturated["qualified"] is True
    assert payload["qualified"] is True


@pytest.mark.live_npu
def test_protocol_uses_only_eager_for_large_work_and_4k_collectives_use_both(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=2)
    gemm = timing.make_blocker_unit_op(torch, 0, size=4096)

    def big():
        for _ in range(4):
            gemm()

    assert list(protocol.run(big, case_id="big")["modes"]) == ["eager"]

    tensor = torch.zeros(1024, device="npu")
    payload = protocol.run(tensor.zero_, case_id="4k", kind="collective",
                           nbytes=timing.SMALL_COLLECTIVE_BYTES)
    assert sorted(payload["modes"]) == ["eager", "stream_saturated"]


@pytest.mark.live_npu
def test_stream_saturation_is_unqualified_when_enqueue_outlives_the_blocker(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=0, trials=1, repeats=2)
    tensor = torch.zeros(256, device="npu")
    _, receipt = _blocker(torch, runtime)
    unit = timing.make_blocker_unit_op(torch, 0, size=4096)

    def fixed_blocker():
        for _ in range(receipt["repeats"]):
            unit()

    def slow_enqueue():
        time.sleep(0.008)
        tensor.add_(1)

    payload = protocol.run(slow_enqueue, case_id="tiny", nbytes=1024,
                           blocker=fixed_blocker, blocker_receipt=receipt,
                           timing_modes=("stream_saturated",))
    saturated = payload["modes"]["stream_saturated"]
    assert saturated["trials"][0]["stream_saturated_qualified"] is False
    assert payload["qualified"] is False
    assert saturated["underrun_detected"] is True


def test_protocol_fails_closed_without_events_unless_allow_cpu_smoke():
    strict_runtime = timing.TorchTimingRuntime(None)
    assert strict_runtime.available is False
    with pytest.raises(ProfilerUsageError, match="bench_host_fallback_forbidden"):
        timing.MeasurementProtocol(strict_runtime).run(lambda: None, case_id="empty")

    runtime = timing.TorchTimingRuntime(None, allow_cpu_smoke=True)
    assert runtime.allow_cpu_smoke is True

    def measured():
        time.sleep(0.0002)

    payload = timing.MeasurementProtocol(runtime).run(measured, case_id="host")
    assert payload["timer_source"] == "perf_counter_host_fallback"
    assert payload["qualified"] is False
    assert payload["modes"]["eager"]["qualified"] is False
    assert list(payload["modes"]) == ["eager"]
    assert payload["modes"]["eager"]["minimum_us"] > 0


@pytest.mark.live_npu
def test_admit_context_binds_locks_and_allocates_the_ring():
    torch, _, context = admit_live_npu_context(lock=True)
    try:
        assert context["device"]["ordinal"] == 0
        assert torch.npu.current_device() == 0
        assert context["device"]["visible_devices"] == [5]
        assert context["ring_plan"]["total_mib"] == 288
        assert context["ring"].allocated is True
        assert context["clock"]["repeats"] == timing.GEMM_LOCK_REPEATS
        assert context["clock"]["idle_dvfs_escaped"] is True
        assert context["clock"]["clock_warmup_completed"] is True
        assert context["ring"].allocated_bytes == 288 * MIB
    finally:
        timing.close_context(context)
    assert context["ring"].allocated is False


@pytest.mark.live_npu
def test_admit_context_refuses_a_ring_above_the_s0_cap():
    _, _, context = admit_live_npu_context(free_bytes=8 * GIB, l2_bytes=GIB, allocate=False)
    try:
        assert context["budget"]["cap_bytes"] == 4 * GIB
        assert context["ring_plan"]["total_bytes"] == 3 * GIB
    finally:
        timing.close_context(context)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        admit_live_npu_context(free_bytes=8 * GIB, l2_bytes=2 * GIB, allocate=False)  # 6 GiB ring > 4 GiB cap


@pytest.mark.live_npu
def test_admit_context_can_skip_allocation_and_clock_lock():
    _, _, context = admit_live_npu_context(allocate=False)
    try:
        assert context["ring"].allocated is False
        assert context["clock"]["skipped"] is True
        assert context["clock"]["repeats"] == 0
    finally:
        timing.close_context(context)


def test_measurement_modes_thresholds():
    assert timing.measurement_modes("operator", observed_us=49.9) == (
        "eager", "stream_saturated")
    assert timing.measurement_modes("operator", observed_us=50.0) == ("eager",)
    assert timing.measurement_modes("collective", nbytes=4096) == (
        "eager", "stream_saturated")
    assert timing.measurement_modes("collective", nbytes=8192) == ("eager",)


@pytest.mark.live_npu
def test_admit_context_without_l2_skips_the_cold_ring():
    torch, _ = require_live_npu()
    before = torch.npu.memory_allocated()
    _, _, context = admit_live_npu_context(l2_bytes=None)
    try:
        assert context["ring"] is None and context["ring_plan"] is None
        assert torch.npu.memory_allocated() == before
    finally:
        timing.close_context(context)


def test_lock_clock_checks_the_budget_before_allocating_gemms():
    receipt = timing.lock_clock(None, ordinal=0, budget={"cap_bytes": 1024})
    assert receipt["skipped"] is True
    assert receipt["clock_warmup_completed"] is False
    assert receipt["idle_dvfs_escaped"] is False
    assert receipt["observed_clock_mhz"] is None
    assert receipt["basis"] == "30x4096_bf16_gemm_warmup"
    assert receipt["reason"] == "bench_clock_lock_over_budget"
    assert receipt["clock_bytes"] == timing.GEMM_LOCK_SIZE ** 2 * 4


@pytest.mark.live_npu
def test_lock_clock_reports_an_unreadable_clock_as_none():
    torch, torch_npu = require_live_npu()
    receipt = timing.lock_clock(torch, torch_npu=torch_npu, ordinal=0,
                                size=256, repeats=3, budget={"cap_bytes": 8 * MIB})
    assert receipt["clock_warmup_completed"] is True
    assert receipt["idle_dvfs_escaped"] is True
    assert receipt["observed_clock_mhz"] is None
    assert receipt["repeats"] == 3


@pytest.mark.live_npu
def test_cold_ring_slice_bytes_rotates_and_hot_uses_offset_zero():
    torch, _ = require_live_npu()
    plan = timing.cold_ring_plan(4096, slot_bytes=1024)
    ring = timing.ColdRing(torch, plan, ordinal=0).allocate()
    try:
        first, first_receipt = ring.slice_bytes(128)
        second, second_receipt = ring.slice_bytes(128)
        assert first_receipt["offset_bytes"] == 0
        assert second_receipt["offset_bytes"] == plan["slot_stride_bytes"]
        assert first_receipt["view_fallback"] is False
        assert second.data_ptr() - first.data_ptr() == plan["slot_stride_bytes"]
        hot, hot_receipt = ring.slice_bytes(128, hot=True)
        assert hot_receipt["offset_bytes"] == 0
        assert hot_receipt["kind"] == "hot_control"
        assert ring.slice_bytes(128, hot=True)[0].data_ptr() == hot.data_ptr()
        with pytest.raises(ProfilerUsageError, match="bench_cold_ring_slice_too_large"):
            ring.slice_bytes(plan["slot_stride_bytes"] + 1)
    finally:
        ring.close()
    with pytest.raises(ProfilerUsageError, match="bench_cold_ring_not_allocated"):
        ring.slice_bytes(128)


@pytest.mark.live_npu
def test_cold_ring_slice_bytes_views_narrowed_slice_not_full_buffer():
    torch, _ = require_live_npu()
    plan = timing.cold_ring_plan(4096, slot_bytes=1024)
    ring = timing.ColdRing(torch, plan, ordinal=0).allocate()
    try:
        s0, r0 = ring.slice_bytes(1024, dtype=torch.bfloat16)
        s1, r1 = ring.slice_bytes(1024, dtype=torch.bfloat16)
        assert r0["view_fallback"] is False
        assert r1["view_fallback"] is False
        assert s0.nbytes == s1.nbytes == 1024
        assert s0.element_size() == s1.element_size() == 2
        assert s0.storage_offset() == 0
        assert s1.data_ptr() - s0.data_ptr() == plan["slot_stride_bytes"]
        shaped = s1.view(16, 32)
        assert shaped.data_ptr() == s1.data_ptr()
        assert shaped.shape == (16, 32)
    finally:
        ring.close()


@pytest.mark.live_npu
def test_stream_saturation_is_unqualified_without_a_calibrated_blocker(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=2)
    tensor = torch.zeros(256, device="npu")
    payload = protocol.run(tensor.zero_, case_id="tiny", nbytes=1024,
                           timing_modes=("eager", "stream_saturated"))
    assert "stream_saturated" in payload["modes"]
    assert payload["stream_saturated_available"] is False
    assert payload["modes"]["eager"]["qualified"] is True
    assert payload["modes"]["stream_saturated"]["qualified"] is False
    assert all(
        trial["stream_saturated_qualified"] is False
        for trial in payload["modes"]["stream_saturated"]["trials"]
    )
    assert payload["qualified"] is False


@pytest.mark.live_npu
def test_protocol_retains_enqueue_samples_and_runs_a_hot_control(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=2, repeats=3)
    plan = timing.cold_ring_plan(4096, slot_bytes=1024)
    ring = timing.ColdRing(torch, plan, ordinal=0).allocate()
    try:
        payload = protocol.run(
            lambda: ring.slice_bytes(512)[0].zero_(),
            case_id="ring", nbytes=512, cold_ring=ring, timing_modes=("eager",),
            hot_enqueue=lambda: ring.slice_bytes(512, hot=True)[0].zero_())
        eager = payload["modes"]["eager"]
        assert len(eager["enqueue_us_samples"]) == protocol.repeats * protocol.trials
        assert eager["enqueue_us"] > 0
        assert all(len(trial["enqueue_us_samples"]) == protocol.repeats
                   for trial in eager["trials"])
        assert payload["cold_ring"]["allocated"] is True
        assert payload["cold_ring"]["rotations"] == protocol.warmups + protocol.repeats * protocol.trials
        assert payload["hot_control"]["kind"] == "hot_control"
        assert payload["hot_control"]["offset_bytes"] == 0
        assert len(payload["hot_control"]["repeats_us"]) == protocol.repeats
    finally:
        ring.close()


def test_case_working_set_is_checked_against_the_budget():
    case = {"dtype": "bf16", "work_bytes": 4096,
            "shape": {"m": 1024, "k": 1024}}
    assert timing.estimate_working_set_bytes(case) >= 1024 * 1024
    assert timing.case_over_budget(case, {"cap_bytes": 1024}) is True
    assert timing.case_over_budget(case, {"cap_bytes": 64 * 1024 * 1024}) is False
    assert timing.case_over_budget({"estimated_bytes": 99}, {"cap_bytes": 1}) is True


def test_exported_subgraph_logits_footprint_is_rejected_by_the_s0_cap():
    node = {"node_id": "logits", "dtype": "bf16",
            "shape": {"m": 8, "n": 18992, "k": 5120}}
    case = {"case_id": "qwen.logits", "dtype": "bf16",
            "hbm_bytes": 194 * MIB, "nodes": [node]}
    assert timing.estimate_working_set_bytes(case) == 2 * (8 * 5120 + 5120 * 18992 + 8 * 18992)
    assert timing.case_over_budget(case, {"cap_bytes": 64 * MIB}) is True
    nodes_only = {"dtype": "bf16", "nodes": [node]}
    assert timing.estimate_working_set_bytes(nodes_only) > 64 * MIB
    assert timing.case_over_budget(nodes_only, {"cap_bytes": 64 * MIB}) is True
    inline = {"dtype": "bf16", "nodes": [{"m": 8, "n": 18992, "k": 5120}]}
    assert timing.estimate_working_set_bytes(inline) > 64 * MIB
    empty = {"dtype": "bf16", "nodes": []}
    with pytest.raises(ProfilerUsageError, match="bench_working_set_unresolved"):
        timing.estimate_working_set_bytes(empty)


def test_host_fallback_marks_every_timed_mode_unqualified():
    runtime = timing.TorchTimingRuntime(None, allow_cpu_smoke=True)

    def enqueue():
        math.sqrt(42)

    payload = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=2).run(
        enqueue, case_id="host", timing_modes=("eager", "stream_saturated"))
    assert payload["timer_source"] == "perf_counter_host_fallback"
    assert payload["qualified"] is False
    assert sorted(payload["modes"]) == ["eager", "stream_saturated"]
    assert all(mode["qualified"] is False for mode in payload["modes"].values())


@pytest.mark.live_npu
def test_probe_uses_calibrated_blocker_and_prefers_stream_saturated_primary(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=3)
    arm, receipt = _blocker(torch, runtime)
    tensor = torch.zeros(256, device="npu")
    policy_host_floor_s = 0.0003

    def enqueue():
        begin = time.perf_counter()
        while time.perf_counter() - begin < policy_host_floor_s:
            pass
        tensor.add_(1)

    payload = protocol.run(enqueue, case_id="host_floor_small_op",
                           blocker=arm, blocker_receipt=receipt)
    assert sorted(payload["modes"]) == ["eager", "stream_saturated"]
    saturated = payload["modes"]["stream_saturated"]
    assert saturated["qualified"] is True
    assert 0 < saturated["median_us"] < 50
    assert payload["modes"]["eager"]["median_us"] > 200
    assert payload["minimum_ms"] == pytest.approx(saturated["minimum_us"] / 1000, abs=0.000001)
    assert payload["median_ms"] == pytest.approx(saturated["median_us"] / 1000, abs=0.000001)
    assert payload["qualified"] is True


@pytest.mark.live_npu
def test_captured_multi_op_runs_stream_saturated_when_blocker_ready(live_timing):
    torch, runtime = live_timing
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=2)
    arm, receipt = _blocker(torch, runtime)
    joint = TorchJointRuntime(torch)
    left = torch.ones(256, device="npu")
    out = torch.empty_like(left)

    def launch():
        torch.add(left, 2, out=out)
        out.mul_(3)
        return out

    launch()
    runtime.synchronize()
    captured, capture = joint.capture(launch, "captured_subgraph")
    assert capture["status"] == "captured"
    try:
        payload = protocol.run(
            lambda: joint.replay(captured),
            case_id="captured_subgraph", multi_op=True, captured=True,
            blocker=arm, blocker_receipt=receipt,
        )
        assert sorted(payload["modes"]) == ["eager", "stream_saturated"]
        assert payload["modes"]["stream_saturated"]["qualified"] is True
        assert payload["qualified"] is True
        assert torch.equal(out, torch.full_like(out, 9))
    finally:
        joint.release_graph(captured)
        joint.close()
