# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Graph lifetime, blocker timing, and rank coordination on real runtimes."""

from __future__ import annotations

import gc
import json
import os
import signal
import socket
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from multiprocessing import get_context

import pytest
from mindie_agent.profiler.bench import campaign_runner, subgraph_runtime, timing
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    admit_live_npu_context,
    live_operator_executor,
)

MIB = 1024 * 1024


@pytest.fixture(autouse=True)
def _torch_cache(tmp_path, monkeypatch, request):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    if request.node.get_closest_marker("live_npu") is None:
        monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


@pytest.fixture
def live_timing():
    torch, _, ctx = admit_live_npu_context(l2_bytes=None, allocate=False)
    try:
        yield torch, ctx
    finally:
        timing.close_context(ctx)


@pytest.fixture
def live_graph():
    torch, ctx, executor = live_operator_executor(l2_bytes=None, allocate=False)
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    try:
        yield torch, ctx, executor, runtime
    finally:
        executor.reset()
        runtime.close()
        timing.close_context(ctx)


def _matmul_node(node_id):
    return {"node_id": node_id, "kind": "operator", "builder": "matmul", "dtype": "bf16",
            "shape": {"m": 32, "n": 32, "k": 32}}


def _graph_case(case_id, nodes, *, edges=()):
    return {"case_id": case_id, "phase": "decode", "soc_arch": "A5",
            "nodes": nodes, "edges": list(edges), "timed_boundary": {"include": ["n0"]}}


def _graph_workload(torch):
    source = torch.ones(256, device="npu")
    source.add_(1)
    torch.npu.synchronize()
    return lambda: source + 3


def _capture_success(runtime, launch, name):
    capture, receipt = runtime.capture(launch, name)
    assert receipt == {"status": "captured", "case_id": name, "mode": "aclgraph"}
    assert capture is not None
    return capture


@pytest.mark.live_npu
def test_npugraph_lifecycle_drops_outputs_before_reset_and_reuses_single_pool_across_1200_captures(live_graph):
    torch, ctx, executor, runtime = live_graph
    source = torch.ones(256, device="npu")
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=0, trials=1, repeats=1)
    case = {"case_id": "pool-endurance"}
    nodes = [{"node_id": "n0"}]
    output_refs = []
    pools = []
    allocated = []

    def launch():
        output = source + 2
        output_refs.append(weakref.ref(output))
        executor.outputs["n0"] = output
        return [output]

    assert runtime.graph_available is True
    for _ in range(1200):
        timed, capture, agree, qualified = subgraph_runtime._capture_and_time_graph(
            executor, runtime, protocol, case, nodes, launch, {"timing_modes": ("eager",)},
        )
        assert capture["status"] == "captured"
        assert agree is True and qualified is True
        assert timed["modes"]["eager"]["repeat_count"] == 1
        assert executor.outputs == {}
        assert all(ref() is None for ref in output_refs)
        output_refs.clear()
        pools.append(runtime._graph_pool)
        allocated.append(torch.npu.memory_allocated())

    assert pools[0] is not None
    assert all(pool is pools[0] for pool in pools)
    assert runtime._graph_captures == 1200
    assert max(allocated[2:]) == min(allocated[2:])
    runtime.close()
    assert runtime._graph_pool is None


@pytest.mark.live_npu
def test_logged_optional_import_failure_does_not_retain_graph_case_tensors(live_graph, caplog):
    torch, ctx, executor, runtime = live_graph
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    operator_logger = "mindie_agent.profiler.bench.operators_common"
    caplog.set_level("WARNING", logger=operator_logger)
    captures = 64
    case = _graph_case("lifecycle", [_matmul_node("n0")])
    pools = []
    allocated = []
    assert runtime.graph_available is True
    for _ in range(captures):
        rec = subgraph_runtime.execute_local_case(
            executor, case, protocol, runtime=runtime, execution_modes=["aclgraph"],
        )
        assert rec["status"] == "ok" and rec["qualified"] is True
        assert rec["capture"]["status"] == "captured"
        assert rec["outputs_agree"] is True
        assert rec["eager_ran"] is False
        assert executor.outputs == {}
        assert rec["aclgraph"]["modes"]["eager"]["repeat_count"] == 2
        pools.append(runtime._graph_pool)
        executor.reset()
        allocated.append(torch.npu.memory_allocated())

    assert pools[0] is not None
    assert all(pool is pools[0] for pool in pools)
    assert runtime._graph_captures == captures
    runtime.close()
    assert runtime._graph_pool is None
    gc.collect()
    torch.npu.synchronize()
    after_close = torch.npu.memory_allocated()
    retained_import_errors = sum(
        record.name == operator_logger and isinstance(record.args[1], ModuleNotFoundError)
        for record in caplog.records
        if isinstance(record.args, tuple) and len(record.args) == 2
    )
    assert max(allocated[2:]) == min(allocated[2:]), (
        f"live bytes after captures 1–4: {allocated[:4]}, "
        f"after {captures} captures: {allocated[-1]}, after close and GC: {after_close}, "
        f"captured import exceptions: {retained_import_errors}"
    )


@pytest.mark.live_npu
def test_npugraph_teardown_releases_graph_pool_output_references(live_graph):
    torch, ctx, executor, runtime = live_graph
    source = torch.ones(256, device="npu")
    refs = []

    def launch():
        output = source + 2
        refs.append(weakref.ref(output))
        executor.outputs["n0"] = output
        return [output]

    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    payload, receipt, agrees, qualified = subgraph_runtime._capture_and_time_graph(
        executor, runtime, protocol, {"case_id": "output-references"}, [{"node_id": "n0"}],
        launch, {},
    )
    assert receipt["status"] == "captured"
    assert agrees is True
    assert qualified is True
    assert payload["modes"]["eager"]["repeat_count"] == 2
    assert len(refs) == 2
    assert all(ref() is None for ref in refs)
    assert executor.outputs == {}


@pytest.mark.live_npu
def test_npugraph_resets_and_flushes_on_capture_oom_retry_replay_and_timeout_errors(live_graph):
    torch, ctx, executor, runtime = live_graph
    launch = _graph_workload(torch)
    invalid = torch.ones((2, 3), device="npu")
    released = []
    live_refs = []

    def invalid_capture():
        output = launch()
        live_refs.append(weakref.ref(output))
        return torch.mm(invalid, invalid)

    captured, receipt = runtime.capture(invalid_capture, "invalid-matmul",
                                        on_before_retry=lambda: released.append(True))
    assert captured is None
    assert receipt["status"] == "capture_failed"
    assert receipt["reason"]
    assert released == [True]
    assert runtime._graph_pool is None
    assert runtime._graph_captures == 0
    assert live_refs[0]() is None

    _, total = torch.npu.mem_get_info()
    attempts = 0

    def recoverable_oom():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return torch.empty(2 * total, dtype=torch.uint8, device="npu")
        return launch()

    captured = _capture_success(runtime, recoverable_oom, "allocator-retry")
    output = None
    try:
        assert attempts == 2
        output = runtime.replay(captured)
        runtime.synchronize()
        assert torch.equal(output, torch.full_like(output, 5))
        output_ref = weakref.ref(output)
    finally:
        del output
        graph = captured[0]
        del captured
        runtime.release_graph(graph, reclaim_virt_addr=True)
    assert output_ref() is None
    assert runtime._graph_captures == 1

    unrecorded = torch.npu.NPUGraph()
    try:
        with pytest.raises(RuntimeError, match=r"(?i)replay|capture"):
            runtime.replay((unrecorded, None))
    finally:
        runtime.release_graph(unrecorded)
    assert executor.outputs == {}

    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(0.05)

        def timed_out():
            launch()
            return reader.recv(1)

        with pytest.raises(TimeoutError, match="timed out"):
            runtime.capture(timed_out, "capture-timeout")
        assert runtime._graph_pool is None
        writer.sendall(b"x")
        assert reader.recv(1) == b"x"
    assert executor.outputs == {}
    assert ctx["runtime"].available is True


@pytest.mark.live_npu
def test_npugraph_preserves_default_pool_output_for_post_nodes_and_caches_local_runtime(live_graph):
    torch, ctx, executor, _ = live_graph
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    case = _graph_case("post-cut", [_matmul_node("n0"), _matmul_node("p1")],
                       edges=[{"from": "n0", "to": "p1", "kind": "data"}])
    runtimes, pools = [], []
    for _ in range(5):
        rec = subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["aclgraph"])
        assert rec["status"] == "ok" and rec["post_nodes"] == ["p1"]
        assert rec["timed_nodes"] == ["n0"]
        assert rec["outputs_agree"] is True
        assert executor.outputs["n0"].shape == (32, 32)
        assert executor.outputs["p1"].shape == (32, 32)
        assert torch.isfinite(executor.outputs["p1"]).all().item() is True
        local_runtime = ctx["_graph_runtime"]
        runtimes.append(local_runtime)
        pools.append(local_runtime._graph_pool)
        executor.reset()
    assert local_runtime._graph_captures == 5
    assert all(item is local_runtime for item in runtimes)
    assert pools[0] is not None and all(pool is pools[0] for pool in pools)
    timing.close_context(ctx)
    assert "_graph_runtime" not in ctx
    assert local_runtime._graph_pool is None


@pytest.mark.live_npu
def test_cold_ring_release_hot_prevents_high_water_mark_retention_across_cases(live_graph):
    torch, ctx, executor, _ = live_graph
    plan = timing.cold_ring_plan(MIB, slot_bytes=MIB)
    ring = timing.ColdRing(torch, plan, ordinal=0).allocate()
    ctx["ring"] = ring
    base = ring.allocated_bytes
    small_address = ring.slice_hot(MIB // 2)[0].data_ptr()
    assert ring.allocated_bytes == base + plan["slot_stride_bytes"]
    executor.reset()
    assert ring.allocated_bytes == base + plan["slot_stride_bytes"]
    assert ring.slice_hot(MIB // 2)[0].data_ptr() == small_address
    ring.slice_hot(4 * MIB)
    assert ring.allocated_bytes == base + 4 * MIB
    executor.reset()
    assert ring.allocated_bytes == base
    assert ctx["_byte_ledger"]["peak_bytes"] == base


def _slow_host(delay):
    until = time.perf_counter() + delay
    while time.perf_counter() < until:
        pass


@pytest.fixture
def live_blocker(live_timing):
    torch, ctx = live_timing
    unit = timing.make_blocker_unit_op(torch, 0, size=4096)
    cal = timing.calibrate_blocker(ctx["runtime"], unit)
    assert cal.calibrated is True
    assert cal.device_bound is True
    return torch, ctx["runtime"], cal, unit


def _slow_replay(torch, runtime, delay):
    workload = _graph_workload(torch)
    captured = _capture_success(runtime, workload, "slow-host-replay")

    def replay():
        _slow_host(delay)
        return runtime.replay(captured)

    return captured, replay


@pytest.mark.live_npu
def test_stream_blocker_adapts_hold_budget_for_a3_280us_x_10_replay_burst(live_blocker):
    torch, device, cal, unit = live_blocker
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    captured, replay = _slow_replay(torch, runtime, 0.00028)
    protocol = timing.MeasurementProtocol(device, warmups=2, trials=1, repeats=10)
    arm = cal.build_arm(unit)
    try:
        assert arm.scalable is True
        assert cal.repeats == round(cal.target_ms / cal.unit_ms)
        payload = protocol.run(replay, case_id="a3-host-replay", captured=True, multi_op=True,
                               blocker=arm, blocker_receipt=cal.receipt())
        assert "stream_saturated" in payload["modes"]
        sat = payload["modes"]["stream_saturated"]
        assert sat["qualified"] is True
        assert sat["underrun_detected"] is False
        assert sat["repeat_count"] == 10
        assert 0 < sat["p50_us"] < 100
        assert sat["p50_us"] <= sat["p99_us"] < 280
        assert sat["effective_hold_ms"] > cal.target_ms
        assert payload["median_ms"] == pytest.approx(sat["p50_us"] / 1000, abs=0.000001)
        assert payload["qualified"] is True
        events = tuple(protocol.timer._burst_events)
        again = protocol.run(replay, case_id="a3-reuse", captured=True, multi_op=True,
                             blocker=arm, blocker_receipt=cal.receipt())
        assert again["qualified"] is True
        assert tuple(protocol.timer._burst_events) == events
    finally:
        runtime.release_graph(captured)
        runtime.close()


@pytest.mark.live_npu
def test_stream_blocker_chunks_subbursts_when_hold_window_is_capped(live_blocker):
    torch, device, cal, unit = live_blocker
    protocol = timing.MeasurementProtocol(device, warmups=2, trials=1, repeats=10)
    tensor = torch.zeros(256, device="npu")
    blocker = cal.build_arm(unit, max_hold_ms=cal.estimated_ms)

    def enqueue():
        _slow_host(0.00035)
        tensor.add_(1)

    payload = protocol.run(enqueue, case_id="capped-hold", blocker=blocker,
                           blocker_receipt=cal.receipt(), timing_modes=["stream_saturated"])
    sat = payload["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert sat["underrun_detected"] is False
    assert sat["repeat_count"] == 10
    assert 0 < sat["p50_us"] <= sat["p99_us"] < 350
    assert payload["qualified"] is True
    assert 1 <= len(protocol.timer._burst_events) < protocol.repeats
    assert sat["trials"][0]["stream_saturated_qualified"] is True


def test_saturation_math_distinguishes_high285_and_low22_from_long_device_work():
    host = [280.0] * 10
    assert timing._is_host_floor_suspect([284.0] * 10, host) is True
    assert timing._is_host_floor_suspect([22.0] * 10, host) is False
    assert timing._is_host_floor_suspect([284.0] * 10, [20.0] * 10) is False
    low22 = [22.0] * 6 + [284.0] * 4
    assert timing._is_bimodal_underrun(low22, host) is True
    assert timing._is_bimodal_underrun([22.0] * 10, host) is False
    assert timing._is_bimodal_underrun(low22, [20.0] * 10) is False
    assert timing._cv_pct(low22) > 100
    assert timing._cv_pct([22.0] * 10) == 0
    assert timing._percentile(low22, 0.99) == 284.0


@pytest.mark.live_npu
def test_high285_full_underrun_detected_recovered_and_never_silently_qualified(live_blocker):
    torch, device, cal, unit = live_blocker
    tensor = torch.zeros(256, device="npu")
    protocol = timing.MeasurementProtocol(device, warmups=0, trials=1, repeats=4)

    def lag():
        _slow_host(0.004)
        tensor.add_(1)

    options = {"blocker_receipt": cal.receipt(), "timing_modes": ["stream_saturated"]}
    adaptive = protocol.run(lag, case_id="recover-arm", blocker=cal.build_arm(unit), **options)
    sat = adaptive["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert 0 < sat["p50_us"] <= sat["p99_us"] < 100
    assert sat["blocker_retries"] > 0
    capped = protocol.run(lag, case_id="unrecoverable",
                          blocker=cal.build_arm(unit, max_hold_ms=cal.estimated_ms), **options)
    assert capped["modes"]["stream_saturated"]["qualified"] is False
    assert capped["modes"]["stream_saturated"]["underrun_detected"] is True
    assert capped["stream_blocker_underrun"] is True
    assert capped["qualified"] is False

    def device_work():
        for _ in range(4):
            unit()

    genuine = protocol.run(device_work, case_id="long-device-work", blocker=cal.build_arm(unit), **options)
    assert genuine["modes"]["stream_saturated"]["qualified"] is True
    assert genuine["modes"]["stream_saturated"]["p50_us"] > 100


@pytest.mark.live_npu
def test_low22_midburst_bimodal_underrun_detected_retried_and_rejected_when_persistent(live_blocker):
    torch, device, cal, unit = live_blocker
    tensor = torch.zeros(256, device="npu")
    protocol = timing.MeasurementProtocol(device, warmups=0, trials=1, repeats=6)
    calls = 0

    def transient():
        nonlocal calls
        calls += 1
        _slow_host(0.004 if calls == 4 else 0.00028)
        tensor.add_(1)

    options = {"blocker_receipt": cal.receipt(), "timing_modes": ["stream_saturated"]}
    recovered = protocol.run(transient, case_id="transient-low22", blocker=cal.build_arm(unit), **options)
    sat = recovered["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert sat["underrun_detected"] is False
    assert sat["blocker_retries"] >= 1
    assert sat["repeat_count"] == 6
    assert 0 < sat["p50_us"] <= sat["p99_us"] < 280
    assert recovered["qualified"] is True

    def persistent():
        nonlocal calls
        calls += 1
        _slow_host(0.005 if calls % 2 == 0 else 0.00028)
        tensor.add_(1)

    rejected = protocol.run(persistent, case_id="persistent-low22",
                            blocker=cal.build_arm(unit, max_hold_ms=cal.estimated_ms), **options)
    sat = rejected["modes"]["stream_saturated"]
    assert sat["qualified"] is False
    assert sat["underrun_detected"] is True
    assert sat["repeat_count"] == 6
    assert rejected["stream_blocker_underrun"] is True
    assert rejected["qualified"] is False


@pytest.mark.live_npu
def test_probe_underrun_recovers_stream_saturated_without_falling_back_to_eager(live_blocker):
    torch, device, cal, unit = live_blocker
    tensor = torch.zeros(256, device="npu")
    calls = 0

    def enqueue():
        nonlocal calls
        calls += 1
        if calls == 1:
            _slow_host(0.004)
        tensor.add_(1)

    protocol = timing.MeasurementProtocol(device, warmups=0, trials=1, repeats=3)
    payload = protocol.run(enqueue, case_id="probe-retry",
                           blocker=cal.build_arm(unit), blocker_receipt=cal.receipt())
    sat = payload["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert sat["blocker_retries"] >= 1
    assert 0 < sat["p50_us"] < 50
    assert payload["median_ms"] == pytest.approx(sat["p50_us"] / 1000, abs=0.000001)
    assert payload["qualified"] is True


@pytest.mark.live_npu
def test_calibrate_context_blocker_auto_upsizes_host_bound_2048_gemm_on_a5(live_timing):
    torch, ctx = live_timing
    campaign_runner._calibrate_context_blocker(ctx, auto_unit_op=True)
    receipt = ctx["blocker_receipt"]
    assert receipt["calibrated"] is True
    assert receipt["device_bound"] is True
    assert 0 < receipt["unit_ms"] < timing.BLOCKER_TARGET_MS
    assert receipt["effective_hold_ms"] > 1.5
    assert isinstance(ctx["blocker"], timing.AdaptiveBlockerArm)
    assert ctx["blocker"].scalable is True
    output = ctx["blocker_unit_op"]()
    assert output.device.type == "npu"
    assert output.shape[0] in campaign_runner.BLOCKER_UNIT_SIZES
    # A native device-bound first candidate requires no upsize.
    first_unit = timing.make_blocker_unit_op(torch, 0, size=campaign_runner.BLOCKER_UNIT_SIZES[0])
    first = timing.calibrate_blocker(ctx["runtime"], first_unit)
    first_size = campaign_runner.BLOCKER_UNIT_SIZES[0]
    if first.calibrated and first.device_bound:
        assert output.shape == (first_size, first_size)
    else:
        assert output.shape[0] > first_size
        assert output.shape[0] == output.shape[1]


@pytest.mark.live_npu
def test_multirank_spmd_lockstep_for_eager_collectives_and_s1_subgraphs(live_blocker):
    torch, device, cal, unit = live_blocker
    protocol = timing.MeasurementProtocol(device, warmups=2, trials=2, repeats=4)
    tensor = torch.zeros(1024, device="npu")
    counts = [0, 0]

    def run(rank, **kwargs):
        def enqueue():
            counts[rank] += 1
            if rank == 0:
                _slow_host(0.004)
            tensor.add_(1)
        return protocol.run(enqueue, case_id=f"spmd-rank-{rank}", world_size=2, **kwargs)

    eager = [run(rank, kind="collective", nbytes=8192) for rank in range(2)]
    assert counts == [10, 10]
    assert list(eager[0]["modes"]) == list(eager[1]["modes"]) == ["eager"]
    assert all(row["spmd_lockstep"] for row in eager)
    assert all(row["modes"]["eager"]["repeat_count"] == 8 for row in eager)
    counts[:] = [0, 0]
    saturated = [run(rank, multi_op=True, timing_modes=["stream_saturated"],
                     blocker=cal.build_arm(unit, max_hold_ms=cal.estimated_ms),
                     blocker_receipt=cal.receipt()) for rank in range(2)]
    assert counts == [10, 10]
    assert all(list(row["modes"]) == ["stream_saturated"] for row in saturated)
    assert all(row["modes"]["stream_saturated"]["blocker_retries"] == 0 for row in saturated)
    assert saturated[0]["modes"]["stream_saturated"]["underrun_detected"] is True
    assert saturated[1]["modes"]["stream_saturated"]["underrun_detected"] is False


def _store_gather(store, rank, payload):
    channel = subgraph_runtime.ControlChannel(store, rank, timeout_s=1)
    return channel.gather((0, 1), payload), channel.generations


def test_rc1_spmd_lockstep_without_probe_reduce_and_blocker_consensus():
    dist = pytest.importorskip("torch.distributed")
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(None, allow_cpu_smoke=True),
                                          warmups=1, trials=1, repeats=2)
    store = dist.HashStore()
    with ThreadPoolExecutor(max_workers=2) as pool:
        votes = [pool.submit(_store_gather, store, rank, float(rank)) for rank in range(2)]
        for vote in votes:
            assert vote.result(timeout=2) == ([0.0, 1.0], {(0, 1): 1})

    counts = [0, 0]
    for rank in range(2):
        def enqueue(current=rank):
            counts[current] += 1

        result = protocol.run(enqueue, case_id=f"unreduced-{rank}", kind="collective",
                              nbytes=4096, world_size=2, deadline_monotonic=0)
        assert list(result["modes"]) == ["eager"]
        assert result["spmd_lockstep"] is True
        assert result["deadline_exceeded"] is False
        assert result["modes"]["eager"]["repeat_count"] == 2
        assert result["stream_saturated_available"] is False
        assert result["qualified"] is False
    assert counts == [3, 3]
    with pytest.raises(TimeoutError, match="bench_gang_vote_timeout"):
        subgraph_runtime.ControlChannel(dist.HashStore(), 0, timeout_s=0.05).gather((0, 1), True)

    def run_negotiated(rank):
        channel = subgraph_runtime.ControlChannel(dist.PrefixStore("probe-vote", store), rank, timeout_s=1)
        local = timing.MeasurementProtocol(timing.TorchTimingRuntime(None, allow_cpu_smoke=True),
                                           warmups=1, trials=1, repeats=2)
        executed = []
        blocker = timing.StreamBlocker().calibrate(0.05, unit_host_ms=0.005)
        arm = blocker.build_arm(lambda: sum(range(128)))
        row = local.run(
            lambda: executed.append(time.perf_counter_ns()), case_id=f"negotiated-{rank}",
            multi_op=True, world_size=2, blocker=arm if rank == 0 else None,
            blocker_receipt=blocker.receipt(),
            probe_reduce=lambda value: max(channel.gather((0, 1), value)),
        )
        return row, executed, channel.generations

    with ThreadPoolExecutor(max_workers=2) as pool:
        negotiated = [pool.submit(run_negotiated, rank) for rank in range(2)]
        for future in negotiated:
            row, executed, generations = future.result(timeout=2)
            assert len(executed) == 4
            assert row["stream_saturated_available"] is False
            assert list(row["modes"]) == ["eager"]
            assert row["spmd_lockstep"] is True
            assert generations == {(0, 1): 2}


@pytest.mark.live_npu
def test_rc7_npugraph_capture_clears_pool_on_sigint_and_cleanup_timeout(live_graph):
    torch, _, _, runtime = live_graph
    launch = _graph_workload(torch)
    prior = _capture_success(runtime, launch, "before-interrupt")
    original_pool = runtime._graph_pool
    runtime.release_graph(prior[0])
    del prior
    cleaned = []

    def interrupt():
        launch()
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        runtime.capture(interrupt, "interrupted", on_before_retry=lambda: cleaned.append(True))
    assert runtime._graph_pool is None
    assert cleaned == [True]
    assert runtime._graph_captures == 1
    next_capture = _capture_success(runtime, launch, "after-interrupt")
    assert runtime._graph_pool != original_pool
    runtime.release_graph(next_capture[0])
    del next_capture

    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(0.05)
        with pytest.raises(TimeoutError, match="timed out"):
            runtime.capture(interrupt, "cleanup-deadline", on_before_retry=lambda: reader.recv(1))
        writer.sendall(b"x")
        assert reader.recv(1) == b"x"
    assert runtime._graph_pool is None
    assert runtime._graph_captures == 2
    recovered = _capture_success(runtime, launch, "after-timeout")
    assert torch.equal(runtime.replay(recovered), torch.full((256,), 5, device="npu"))
    runtime.release_graph(recovered[0])


def _subset_worker(rank, rendezvous, reports):
    import torch
    import torch.distributed as dist

    world_size = 3
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=4))
    try:
        case = {"case_id": "subset", "group_ranks": [0, 1],
                "nodes": [{"node_id": "n0", "kind": "collective", "group_ranks": [0, 1]}]}
        rt = subgraph_runtime.TorchJointRuntime(torch, rank=rank, world_size=world_size, cases=[case])
        rt.dist = dist
        rt._create_groups()
        group = subgraph_runtime._case_group(case, rt, None)
        report = {"missing_subset": campaign_runner._collective_cache_hit_consensus(
            True, runtime=rt, world_size=world_size, group_size=2,
        )}
        if rank < 2:
            report["alias"] = group is rt.groups["n0@0,1"]
            report["ranks"] = dist.get_process_group_ranks(group)
            report["cache_hit"] = campaign_runner._collective_cache_hit_consensus(
                rank == 0, runtime=rt, world_size=world_size, group=group, group_size=2,
            )
            report["deadline"] = campaign_runner._collective_deadline_exceeded_consensus(
                rank == 1, runtime=rt, executor=None, world_size=world_size, group=group, group_size=2,
            )
        else:
            report["has_group"] = group is not None
        (reports / f"rank{rank}.json").write_text(json.dumps(report), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.name != "posix", reason="Gloo rank test uses POSIX multiprocessing")
def test_rc1_r2_subset_group_lookup_and_deadline_consensus(tmp_path):
    pytest.importorskip("torch.distributed")
    mp = get_context("spawn")
    rendezvous = (tmp_path / "gloo").as_uri()
    processes = [mp.Process(target=_subset_worker, args=(rank, rendezvous, tmp_path))
                 for rank in range(3)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(8)
        assert [process.exitcode for process in processes] == [0, 0, 0]
        reports = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(3)]
        assert [report["missing_subset"] for report in reports] == [False, False, False]
        assert [report["alias"] for report in reports[:2]] == [True, True]
        assert [report["ranks"] for report in reports[:2]] == [[0, 1], [0, 1]]
        assert [report["cache_hit"] for report in reports[:2]] == [False, False]
        assert [report["deadline"] for report in reports[:2]] == [True, True]
        assert reports[2]["has_group"] is False
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(2)
            process.close()


@pytest.mark.live_npu
@pytest.mark.skipif(sys.platform != "linux", reason="device synchronization deadline uses SIGALRM")
def test_rc7_r2_release_graph_sync_timeout_and_exit_failure_drop_outputs(live_graph, caplog):
    torch, _, _, runtime = live_graph
    launch = _graph_workload(torch)
    capture = _capture_success(runtime, launch, "release")
    graph, output = capture
    graph_ref, output_ref = weakref.ref(graph), weakref.ref(output)
    assert graph.pool() is not None
    del capture, output

    matrix = torch.ones((4096, 4096), dtype=torch.bfloat16, device="npu")
    out = torch.empty_like(matrix)
    torch.mm(matrix, matrix, out=out)
    runtime.synchronize()
    for _ in range(128):
        torch.mm(matrix, matrix, out=out)

    def expire(_signum, _frame):
        raise TimeoutError("graph release deadline")

    previous = signal.signal(signal.SIGALRM, expire)
    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    began = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="graph release deadline") as failure:
            signal.setitimer(signal.ITIMER_REAL, 0.002)
            runtime.release_graph(graph, reclaim_virt_addr=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        remaining = max(1e-6, delay - (time.monotonic() - began)) if delay else 0.0
        signal.setitimer(signal.ITIMER_REAL, remaining, interval)
    assert any(entry.name == "synchronize" for entry in failure.traceback)
    del failure, graph
    gc.collect()
    assert graph_ref() is None
    assert output_ref() is None

    def captured_host_read():
        output = launch()
        output.sum().item()
        return output

    with caplog.at_level("ERROR", logger="torch_npu.npugraph.__cudagraphs"):
        rejected, receipt = runtime.capture(captured_host_read, "capture-host-read")
    assert rejected is None
    assert receipt["status"] == "capture_failed"
    assert "LocalScalarDenseNpu.cpp" in receipt["reason"]
    assert any("during the capture stage is not supported" in message for message in caplog.messages)
    assert runtime._graph_pool is None
    assert runtime._graph_captures == 1
    recovered = _capture_success(runtime, launch, "release-recovered")
    assert runtime._graph_pool is not None
    assert runtime._graph_captures == 2
    runtime.release_graph(recovered[0])


def test_control_store_propagates_a_peer_abort():
    dist = pytest.importorskip("torch.distributed")
    store = dist.HashStore()
    first = subgraph_runtime.ControlChannel(store, 0, timeout_s=0.1)
    peer = subgraph_runtime.ControlChannel(store, 1, timeout_s=0.1)
    first.abort("collective failed")
    assert store.check(["abort"]) is True
    assert store.get("abort") == b"rank 0: collective failed"
    with pytest.raises(ProfilerUsageError, match="bench_gang_aborted: rank 0: collective failed"):
        peer.gather((0, 1), True)
    assert peer.generations == {(0, 1): 1}
