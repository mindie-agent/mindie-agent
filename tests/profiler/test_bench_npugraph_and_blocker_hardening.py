# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for NPUGraph O(1) pool teardown (Bug 1) and StreamBlocker hardening (Bug 2).

[Role]
  Deterministically verify:
  1. ``NPUGraph`` lifecycle across 1,200+ sequential captures: single reusable
     ``graph_pool_handle()``, strict teardown ordering (all captured output refs
     including ``executor.outputs`` dropped BEFORE ``graph.reset()``), cleanup
     on capture/replay/compare/timeout exceptions, transient OOM pool-rotation
     retry, default-pool output restoration for post nodes, and ``ColdRing``
     oversized hot-buffer release on ``OperatorExecutor.reset()``.
  2. ``StreamBlocker`` adaptive hold budgeting, sub-burst chunking, A5
     device-bound unit-GEMM auto-sizing, and explicit underrun detection/retry
     eliminating ``HIGH285`` full underrun, ``LOW22`` mid-burst bimodal drain,
     and spurious fallback to host-bound ``"eager"`` timing.

[Invariants]
  * Pure CPU deterministic execution using virtual clocks and fake NPU surfaces;
    zero live NPU contexts or real sleeps.
  * Every test verifies observable physics and reference-count invariants via
    ``weakref`` and exact simulated device timelines.

[Timeouts & Locks]
  Runs in < 2 s; no threads, sockets, or host locks.

[Side-Effect Policy]
  Writes only inside pytest ``tmp_path`` when testing ``campaign_runner``.
"""

from __future__ import annotations

import contextlib
import gc
import types
import weakref
from typing import Any

import pytest
from mindie_agent.profiler.bench import (
    campaign_runner,
    env_fingerprint,
    subgraph_runtime,
    timing,
)
from tests.profiler.test_bench_timing_protocol import FakeTorch

MIB = 1024 * 1024


class _TrackedTensor:
    """Tensor double carrying pool provenance and weakref support."""

    def __init__(self, shape: tuple[int, ...], *, pool: Any = None, value: float = 1.0) -> None:
        self.shape = tuple(shape)
        self.dtype = "bf16"
        self.pool = pool
        self.value = float(value)

    def detach(self) -> _TrackedTensor:
        return self

    def clone(self) -> _TrackedTensor:
        return _TrackedTensor(self.shape, pool=None, value=self.value)

    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= int(dim)
        return out


class _PoolTrackingGraph:
    """NPUGraph double enforcing live_allocations == 0 at reset() time."""

    def __init__(self, npu: _PoolTrackingNpu) -> None:
        self._npu = npu
        self.pool_used: Any = None
        self.replays = 0
        self.reset_calls = 0
        self.allocated_weakrefs: list[weakref.ref[Any]] = []

    def replay(self) -> None:
        self.replays += 1
        self._npu.replays += 1

    def reset(self) -> None:
        self.reset_calls += 1
        self._npu.graphs_reset += 1
        live = sum(1 for ref in self.allocated_weakrefs if ref() is not None)
        if live > 0:
            self._npu.live_allocations_at_reset_violations += 1


class _PoolTrackingGraphCtx:
    def __init__(self, npu: _PoolTrackingNpu, graph: _PoolTrackingGraph, pool: Any = None) -> None:
        self._npu = npu
        self._graph = graph
        self._pool = pool

    def __enter__(self) -> _PoolTrackingGraph:
        self._graph.pool_used = self._pool
        self._npu.pools_passed.append(self._pool)
        self._npu.active_capture_graph = self._graph
        self._npu.active_capture_pool = self._pool
        return self._graph

    def __exit__(self, *_exc: Any) -> bool:
        self._npu.active_capture_graph = None
        self._npu.active_capture_pool = None
        return False


class _PoolTrackingNpu:
    def __init__(self) -> None:
        self.pool_handles_created = 0
        self.pools_passed: list[Any] = []
        self.graphs_created = 0
        self.graphs_reset = 0
        self.replays = 0
        self.syncs = 0
        self.empty_cache_calls = 0
        self.empty_virt_addr_cache_calls = 0
        self.live_allocations_at_reset_violations = 0
        self.active_capture_graph: _PoolTrackingGraph | None = None
        self.active_capture_pool: Any = None
        self.graph_weakrefs: list[weakref.ref[Any]] = []
        self.tensor_weakrefs: list[weakref.ref[Any]] = []

    def graph_pool_handle(self) -> tuple[int, int]:
        self.pool_handles_created += 1
        return (0, self.pool_handles_created)

    def NPUGraph(self) -> _PoolTrackingGraph:
        self.graphs_created += 1
        g = _PoolTrackingGraph(self)
        self.graph_weakrefs.append(weakref.ref(g))
        return g

    def graph(self, target: _PoolTrackingGraph, *, pool: Any = None) -> _PoolTrackingGraphCtx:
        return _PoolTrackingGraphCtx(self, target, pool=pool)

    def synchronize(self) -> None:
        self.syncs += 1

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1

    def empty_virt_addr_cache(self) -> None:
        self.empty_virt_addr_cache_calls += 1

    def track_output(self, shape: tuple[int, ...] = (4, 8), value: float = 1.0) -> _TrackedTensor:
        tensor = _TrackedTensor(shape, pool=self.active_capture_pool, value=value)
        if self.active_capture_graph is not None:
            ref = weakref.ref(tensor)
            self.active_capture_graph.allocated_weakrefs.append(ref)
            self.tensor_weakrefs.append(ref)
        return tensor


class _PoolTrackingTorch:
    def __init__(self) -> None:
        self.npu = _PoolTrackingNpu()
        self.bfloat16 = "bf16"
        self.float32 = "float32"
        self.uint8 = "uint8"

    def zeros(self, *dims: int, dtype: Any = None, device: Any = None) -> _TrackedTensor:
        return self.npu.track_output(tuple(int(d) for d in dims), value=0.0)

    def ones(self, *dims: int, dtype: Any = None, device: Any = None) -> _TrackedTensor:
        return self.npu.track_output(tuple(int(d) for d in dims), value=1.0)

    def allclose(self, left: Any, right: Any, **_kwargs: Any) -> bool:
        return (
            isinstance(left, _TrackedTensor)
            and isinstance(right, _TrackedTensor)
            and left.shape == right.shape
            and left.value == right.value
        )


class _FastNoopProtocol:
    def run(self, enqueue: Any, *, case_id: str, **_kwargs: Any) -> dict[str, Any]:
        enqueue()
        return {
            "schema": timing.TIMING_SCHEMA,
            "case_id": case_id,
            "minimum_ms": 0.02,
            "median_ms": 0.02,
            "startup_ms": 0.0,
            "timer_source": "torch.npu.Event(enable_timing=True)",
            "qualified": True,
            "modes": {
                "stream_saturated": {
                    "qualified": True,
                    "p50_us": 20.0,
                    "trials": [{"trial": 0, "repeats_us": [20.0]}],
                }
            },
        }


def test_npugraph_lifecycle_drops_outputs_before_reset_and_reuses_single_pool_across_1200_captures() -> None:
    """Bug 1: 1,200 sequential aclgraph captures stay strictly O(1) in pools, graphs, and live tensors."""
    torch = _PoolTrackingTorch()

    def fake_rms(x: Any, *_args: Any, **_kwargs: Any) -> _TrackedTensor:
        return torch.npu.track_output(getattr(x, "shape", (4, 8)), value=2.5)

    ctx: dict[str, Any] = {
        "torch": torch,
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "op_overrides": {"rms_norm": fake_rms},
    }
    executor = subgraph_runtime.OperatorExecutor(torch, ctx)
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    protocol = _FastNoopProtocol()
    node = {
        "node_id": "n0",
        "kind": "operator",
        "op": "rms_norm",
        "builder": "rms_norm",
        "dtype": "bf16",
        "shape": {"tokens": 4, "width": 8},
    }

    for idx in range(1200):
        case = {
            "case_id": f"a5-op-{idx}",
            "kind": "operator",
            "phase": "decode",
            "nodes": [node],
            "edges": [],
            "timed_boundary": {"include": ["n0"]},
            "split": "train",
        }
        rec = subgraph_runtime.execute_local_case(
            executor, case, protocol, runtime=runtime, execution_modes=["aclgraph"]
        )
        assert rec["status"] == "ok" and rec["qualified"] is True
        executor.reset()

    gc.collect()
    assert torch.npu.pool_handles_created == 1
    assert set(torch.npu.pools_passed) == {(0, 1)}
    assert torch.npu.graphs_created == 1200
    assert torch.npu.graphs_reset == 1200
    assert torch.npu.live_allocations_at_reset_violations == 0
    assert sum(1 for ref in torch.npu.graph_weakrefs if ref() is not None) == 0
    assert sum(1 for ref in torch.npu.tensor_weakrefs if ref() is not None) == 0
    assert torch.npu.empty_cache_calls >= 1200
    assert torch.npu.empty_virt_addr_cache_calls >= 1200


def test_npugraph_resets_and_flushes_on_capture_oom_retry_replay_and_timeout_errors() -> None:
    """Bug 1: Every exception path (capture, OOM retry, replay, TimeoutError) resets graphs & flushes pools."""
    # (a) Capture failure (non-OOM) still resets graph and flushes cache
    torch_a = _PoolTrackingTorch()
    rt_a = subgraph_runtime.TorchJointRuntime(torch_a)
    cleaned: list[bool] = []

    def boom_capture() -> Any:
        torch_a.npu.track_output((4, 8))
        raise RuntimeError("unsupported_capture_op")

    cap_a, rcpt_a = rt_a.capture(boom_capture, "c-fail", on_before_retry=lambda: cleaned.append(True))
    assert cap_a is None and rcpt_a["status"] == "capture_failed"
    assert torch_a.npu.graphs_created == 1 and torch_a.npu.graphs_reset == 1
    assert torch_a.npu.empty_cache_calls >= 1 and torch_a.npu.empty_virt_addr_cache_calls >= 1
    assert cleaned == [True]
    # Non-OOM capture failure (e.g. CANN capture_end error 107025) must also clear
    # `_graph_pool` so the next capture allocates a fresh pool instead of cascading
    # `beginAllocateToPool: already recording to mempool_id`.
    assert rt_a._graph_pool is None
    cap_a2, rcpt_a2 = rt_a.capture(lambda: torch_a.npu.track_output((4, 8)), "c-after-fail")
    assert cap_a2 is not None and rcpt_a2["status"] == "captured"
    assert torch_a.npu.pool_handles_created == 2
    rt_a.release_graph(cap_a2[0], reclaim_virt_addr=True, full_gc=True)

    # (b) Transient capture OOM rotates pool handle, flushes cache, clears partial outputs, and retries cleanly
    torch_b = _PoolTrackingTorch()
    rt_b = subgraph_runtime.TorchJointRuntime(torch_b)
    attempts = [0]

    def flaky_oom_capture() -> list[Any]:
        attempts[0] += 1
        out = torch_b.npu.track_output((4, 8), value=3.0)
        if attempts[0] == 1:
            raise RuntimeError("NPU out of memory. Tried to allocate 2.00 MiB (NPU 0; 91.75 GiB total capacity; 4.46 GiB already allocated)")
        return [out]

    exec_b = types.SimpleNamespace(torch=torch_b, outputs={}, context={"torch_npu": torch_b.npu})
    # Launch once for reference (eager, outside graph), then capture attempt 1 OOMs and attempt 2 succeeds
    call_count = [0]

    def launch_b() -> list[Any]:
        call_count[0] += 1
        if call_count[0] == 1:
            out = torch_b.npu.track_output((4, 8), value=3.0)
            exec_b.outputs["n0"] = out
            return [out]
        res = flaky_oom_capture()
        exec_b.outputs["n0"] = res[0]
        return res

    _g, rcpt_b, agree_b, ok_b = subgraph_runtime._capture_and_time_graph(
        exec_b, rt_b, _FastNoopProtocol(), {"case_id": "c-oom-retry"}, [{"node_id": "n0"}], launch_b, {}
    )
    assert rcpt_b["status"] == "captured" and agree_b is True and ok_b is True
    assert torch_b.npu.pool_handles_created == 2  # rotated pool on OOM retry
    assert torch_b.npu.graphs_created == 2 and torch_b.npu.graphs_reset == 2
    assert torch_b.npu.live_allocations_at_reset_violations == 0

    # (c) Exception during replay (previously outside try..finally!) STILL resets graph & drops refs
    torch_c = _PoolTrackingTorch()
    rt_c = subgraph_runtime.TorchJointRuntime(torch_c)

    def bad_replay(_cap: Any) -> Any:
        raise RuntimeError("aclmdlRIExecuteAsync failed")

    rt_c.replay = bad_replay  # type: ignore[method-assign]
    exec_c = types.SimpleNamespace(torch=torch_c, outputs={}, context={"torch_npu": torch_c.npu})

    def launch_c() -> list[Any]:
        out = torch_c.npu.track_output((4, 8), value=1.0)
        exec_c.outputs["n0"] = out
        return [out]

    with pytest.raises(RuntimeError, match="aclmdlRIExecuteAsync"):
        subgraph_runtime._capture_and_time_graph(
            exec_c, rt_c, _FastNoopProtocol(), {"case_id": "c-replay-err"}, [{"node_id": "n0"}], launch_c, {}
        )
    gc.collect()
    assert torch_c.npu.graphs_reset == 1
    assert torch_c.npu.live_allocations_at_reset_violations == 0
    assert "n0" not in exec_c.outputs
    assert sum(1 for ref in torch_c.npu.graph_weakrefs if ref() is not None) == 0

    # (d) TimeoutError during protocol.run resets graph AND propagates TimeoutError
    torch_d = _PoolTrackingTorch()
    rt_d = subgraph_runtime.TorchJointRuntime(torch_d)
    exec_d = types.SimpleNamespace(torch=torch_d, outputs={}, context={"torch_npu": torch_d.npu})

    class _TimeoutProtocol:
        def run(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise TimeoutError("case_timeout")

    with pytest.raises(TimeoutError, match="case_timeout"):
        subgraph_runtime._capture_and_time_graph(
            exec_d, rt_d, _TimeoutProtocol(), {"case_id": "c-timeout"}, [{"node_id": "n0"}],
            lambda: [torch_d.npu.track_output((4, 8), value=1.0)], {},
        )
    assert torch_d.npu.graphs_reset == 1
    assert torch_d.npu.live_allocations_at_reset_violations == 0


def test_npugraph_preserves_default_pool_output_for_post_nodes_and_caches_local_runtime() -> None:
    """Bug 1: Post nodes receive safe default-pool outputs; local runtime reuses one pool."""
    torch = _PoolTrackingTorch()
    seen_post_pools: list[Any] = []

    def fake_rms(x: Any, *_args: Any, **_kwargs: Any) -> _TrackedTensor:
        if torch.npu.active_capture_graph is None and getattr(x, "value", None) == 7.0:
            seen_post_pools.append(x.pool)
        return torch.npu.track_output(getattr(x, "shape", (4, 8)), value=7.0)

    ctx: dict[str, Any] = {
        "torch": torch,
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "op_overrides": {"rms_norm": fake_rms},
    }
    executor = subgraph_runtime.OperatorExecutor(torch, ctx)
    protocol = _FastNoopProtocol()
    case = {
        "case_id": "c-post",
        "kind": "subgraph",
        "phase": "decode",
        "nodes": [
            {"node_id": "t1", "kind": "operator", "op": "rms_norm", "builder": "rms_norm", "dtype": "bf16", "shape": {"tokens": 4, "width": 8}},
            {"node_id": "p1", "kind": "operator", "op": "rms_norm", "builder": "rms_norm", "dtype": "bf16", "shape": {"tokens": 4, "width": 8}},
        ],
        "edges": [{"from": "t1", "to": "p1", "kind": "data"}],
        "timed_boundary": {"include": ["t1"]},
        "split": "train",
    }
    for _ in range(5):
        rec = subgraph_runtime.execute_local_case(executor, case, protocol, runtime=None, execution_modes=["aclgraph"])
        assert rec["status"] == "ok" and rec["post_nodes"] == ["p1"]
        executor.reset()

    assert torch.npu.pool_handles_created == 1
    assert torch.npu.graphs_reset == 5
    assert torch.npu.live_allocations_at_reset_violations == 0
    assert seen_post_pools == [None] * 5  # default pool, never freed graph pool!
    timing.close_context(ctx)
    assert "_graph_runtime" not in ctx


def test_cold_ring_release_hot_prevents_high_water_mark_retention_across_cases() -> None:
    """Bug 1: Oversized ColdRing._hot_buffer (> 1 slot stride) is freed on OperatorExecutor.reset()."""
    fake_torch = FakeTorch()
    plan = timing.cold_ring_plan(96 * MIB)
    ring = timing.ColdRing(fake_torch, plan, ordinal=0).allocate()
    base_bytes = ring.allocated_bytes
    ctx: dict[str, Any] = {"ring": ring, "device": {"ordinal": 0}}
    executor = subgraph_runtime.OperatorExecutor(fake_torch, ctx)

    # Small <= 8 MiB hot allocation is retained without churn
    ring.slice_hot(4 * MIB)
    assert ring.allocated_bytes == base_bytes + plan["slot_stride_bytes"]
    executor.reset()
    assert ring.allocated_bytes == base_bytes + plan["slot_stride_bytes"]

    # Large 128 MiB hot allocation (e.g. big aclgraph attention/KV case) is released on reset()
    ring.slice_hot(128 * MIB)
    assert ring.allocated_bytes == base_bytes + 128 * MIB
    executor.reset()
    assert ring.allocated_bytes == base_bytes


# ---------------------------------------------------------------------------
# Bug 2: Deterministic Virtual-Timeline StreamBlocker Physics Simulator
# ---------------------------------------------------------------------------


class _VirtualNpuSim:
    """Exact deterministic simulator of host enqueue timeline vs NPU stream timeline."""

    def __init__(
        self,
        *,
        replay_host_us: float = 280.0,
        kernel_device_us: float = 22.0,
        unit_device_us: float = 250.0,
        unit_host_us: float = 30.0,
        support_event_query: bool = True,
        hidden_sq_lag_us: float = 0.0,
        force_unrecoverable_bimodal: bool = False,
    ) -> None:
        self.host_us = 0.0
        self.replay_host_us = float(replay_host_us)
        self.kernel_device_us = float(kernel_device_us)
        self.unit_device_us = float(unit_device_us)
        self.unit_host_us = float(unit_host_us)
        self.support_event_query = bool(support_event_query)
        self.hidden_sq_lag_us = float(hidden_sq_lag_us)
        self.force_unrecoverable_bimodal = bool(force_unrecoverable_bimodal)
        self.blocker_stream_free_us = 0.0
        self.main_stream_free_us = 0.0
        self.current_stream_name = "main"
        self.blocker_arm_history: list[int] = []
        self._cur_blocker_units = 0
        self._burst_iter_idx = 0
        self.event_alloc_count = 0

    def perf_counter_ns(self) -> int:
        return int(round(self.host_us * 1000.0))

    def unit_op(self) -> None:
        # Device starts unit as soon as host launches it (or after previous unit)
        self.blocker_stream_free_us = max(self.blocker_stream_free_us, self.host_us) + self.unit_device_us
        self.host_us += self.unit_host_us
        self._cur_blocker_units += 1

    def enqueue_op(self) -> None:
        # Host spends replay_host_us (e.g. 280 us for A3 NPUGraph.replay())
        self.host_us += self.replay_host_us
        effective_host_us = self.host_us + self.hidden_sq_lag_us
        if self.force_unrecoverable_bimodal:
            # Persistent alternating fast (22 us) / host-floor (300 us) fault across every attempt
            dur = self.kernel_device_us if (self._burst_iter_idx % 2 == 0) else (self.replay_host_us + 20.0)
            self._burst_iter_idx += 1
            self.main_stream_free_us = max(self.main_stream_free_us, effective_host_us) + dur
            return
        # Device cannot finish this op before host finishes enqueueing it!
        start_on_device = max(self.main_stream_free_us, effective_host_us)
        self.main_stream_free_us = start_on_device + self.kernel_device_us

    def make_torch(self) -> Any:
        sim = self

        class _SimEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing
                self.device_us = 0.0
                self.stream_name = "main"

            def record(self, stream: Any = None) -> None:
                name = getattr(stream, "name", sim.current_stream_name)
                self.stream_name = name
                if name == "blocker":
                    if sim._cur_blocker_units > 0:
                        sim.blocker_arm_history.append(sim._cur_blocker_units)
                        sim._cur_blocker_units = 0
                    self.device_us = max(sim.blocker_stream_free_us, sim.host_us)
                else:
                    self.device_us = max(sim.main_stream_free_us, sim.host_us + sim.hidden_sq_lag_us)

            def synchronize(self) -> None:
                done = max(sim.main_stream_free_us, sim.blocker_stream_free_us, self.device_us)
                sim.host_us = max(sim.host_us, done)
                sim.main_stream_free_us = max(sim.main_stream_free_us, sim.host_us)
                sim.blocker_stream_free_us = max(sim.blocker_stream_free_us, sim.host_us)

            def elapsed_time(self, other: _SimEvent) -> float:
                return max(0.0, (other.device_us - self.device_us) / 1000.0)

        if sim.support_event_query:
            def _query(self: _SimEvent) -> bool:
                return sim.host_us >= self.device_us

            _SimEvent.query = _query  # type: ignore[attr-defined]

        class _SimStream:
            def __init__(self, name: str) -> None:
                self.name = name

            def wait_event(self, event: _SimEvent) -> None:
                if self.name == "main":
                    sim.main_stream_free_us = max(sim.main_stream_free_us, event.device_us)

        class _StreamCtx:
            def __init__(self, stream: _SimStream) -> None:
                self._stream = stream
                self._prev = "main"

            def __enter__(self) -> None:
                self._prev = sim.current_stream_name
                sim.current_stream_name = self._stream.name

            def __exit__(self, *_exc: Any) -> bool:
                sim.current_stream_name = self._prev
                return False

        main_stream = _SimStream("main")

        class _SimNpu:
            def Event(self, enable_timing: bool = False) -> _SimEvent:
                sim.event_alloc_count += 1
                return _SimEvent(enable_timing=enable_timing)

            def Stream(self) -> _SimStream:
                return _SimStream("blocker")

            def current_stream(self) -> _SimStream:
                return main_stream

            def stream(self, s: _SimStream) -> _StreamCtx:
                return _StreamCtx(s)

            def synchronize(self) -> None:
                done = max(sim.main_stream_free_us, sim.blocker_stream_free_us)
                sim.host_us = max(sim.host_us, done)
                sim.main_stream_free_us = sim.host_us
                sim.blocker_stream_free_us = sim.host_us

        return types.SimpleNamespace(npu=_SimNpu())


def test_stream_blocker_adapts_hold_budget_for_a3_280us_x_10_replay_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 2: A3 280 us/replay x 10 iters (2.8 ms host enqueue) expands blocker & recovers pure 22 us device time."""
    sim = _VirtualNpuSim(replay_host_us=280.0, kernel_device_us=22.0, unit_device_us=250.0, unit_host_us=30.0)
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim.perf_counter_ns)

    runtime = timing.TorchTimingRuntime(sim.make_torch())
    blocker_obj = timing.calibrate_blocker(runtime, sim.unit_op)
    assert blocker_obj.calibrated is True
    assert blocker_obj.repeats == 10  # 10 * 0.25 ms = 2.5 ms initial (< 2.8 ms burst!)
    arm = blocker_obj.build_arm(sim.unit_op)
    assert arm.scalable is True

    protocol = timing.MeasurementProtocol(runtime, warmups=2, trials=1, repeats=10)
    payload = protocol.run(
        sim.enqueue_op,
        case_id="a3_aclgraph_10iter",
        captured=True,
        blocker=arm,
        blocker_receipt=blocker_obj.receipt(),
    )
    assert "stream_saturated" in payload["modes"]
    sat = payload["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert sat["underrun_detected"] is False
    assert sat["p50_us"] == pytest.approx(22.0, abs=0.5)
    assert sat["p99_us"] == pytest.approx(22.0, abs=0.5)
    assert sat["cv_pct"] < 1.0
    assert payload["median_ms"] == pytest.approx(0.022, abs=0.001)
    assert payload["qualified"] is True
    assert max(sim.blocker_arm_history) > blocker_obj.repeats  # blocker expanded above 2.5 ms!
    # Re-run 20 more times to prove event allocations stay strictly O(1)
    events_after_first = sim.event_alloc_count
    for idx in range(20):
        p = protocol.run(
            sim.enqueue_op,
            case_id=f"a3_repeat_{idx}",
            captured=True,
            blocker=arm,
            blocker_receipt=blocker_obj.receipt(),
        )
        assert p["qualified"] is True
    assert sim.event_alloc_count == events_after_first


def test_stream_blocker_chunks_subbursts_when_hold_window_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 2: When blocker hold is capped at 2.5 ms, 280 us x 10 iters auto-chunks into sub-bursts with 0 underrun."""
    sim = _VirtualNpuSim(replay_host_us=280.0, kernel_device_us=22.0, unit_device_us=250.0, unit_host_us=30.0)
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim.perf_counter_ns)

    runtime = timing.TorchTimingRuntime(sim.make_torch())
    blocker_obj = timing.calibrate_blocker(runtime, sim.unit_op)
    # Cap max_hold_ms at 2.5 ms so blocker CANNOT expand to 8.4 ms -> must sub-burst chunk!
    capped_arm = blocker_obj.build_arm(sim.unit_op, max_hold_ms=2.5)
    protocol = timing.MeasurementProtocol(runtime, warmups=2, trials=1, repeats=10)
    payload = protocol.run(
        sim.enqueue_op,
        case_id="a3_capped_subburst",
        captured=True,
        blocker=capped_arm,
        blocker_receipt=blocker_obj.receipt(),
    )
    sat = payload["modes"]["stream_saturated"]
    assert sat["qualified"] is True
    assert sat["underrun_detected"] is False
    assert sat["repeat_count"] == 10
    assert sat["p50_us"] == pytest.approx(22.0, abs=0.5)
    assert sat["p99_us"] == pytest.approx(22.0, abs=0.5)
    assert payload["qualified"] is True
    # Must have armed multiple sub-bursts (probe + >= 3 sub-bursts for 10 iters at 280 us)
    assert len(sim.blocker_arm_history) >= 4


def test_high285_full_underrun_detected_recovered_and_never_silently_qualified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 2: HIGH285 (all iters at ~284 us, cv ~1.9%) is caught via query/verification, never silently accepted."""
    # (a) Recoverable hidden SQ lag without Event.query(): verification probe expands blocker & recovers 22 us!
    sim_lag = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=22.0,
        unit_device_us=250.0,
        unit_host_us=30.0,
        support_event_query=False,
        hidden_sq_lag_us=2600.0,  # defeats 2.5 ms blocker (2500 us) -> HIGH285 unless expanded >= 5 ms!
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim_lag.perf_counter_ns)
    rt_lag = timing.TorchTimingRuntime(sim_lag.make_torch())
    blk_lag = timing.calibrate_blocker(rt_lag, sim_lag.unit_op)
    arm_lag = blk_lag.build_arm(sim_lag.unit_op)
    proto_lag = timing.MeasurementProtocol(rt_lag, warmups=0, trials=1, repeats=10)
    res_lag = proto_lag.run(
        sim_lag.enqueue_op,
        case_id="high285_recoverable",
        timing_modes=("stream_saturated",),
        blocker=arm_lag,
        blocker_receipt=blk_lag.receipt(),
    )
    sat_lag = res_lag["modes"]["stream_saturated"]
    assert sat_lag["qualified"] is True
    assert sat_lag["p50_us"] == pytest.approx(22.0, abs=0.5)
    assert sat_lag["p99_us"] == pytest.approx(22.0, abs=0.5)

    # (b) Unrecoverable HIGH285 on fixed non-scalable blocker (all 10 iters = 280 us, cv = 0%):
    #     query() catches blocker already finished -> NEVER marked qualified=True!
    sim_unrec = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=22.0,
        unit_device_us=20.0,  # host-bound blocker: 20 us device vs 30 us host -> drains immediately!
        unit_host_us=30.0,
        support_event_query=True,
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim_unrec.perf_counter_ns)
    rt_unrec = timing.TorchTimingRuntime(sim_unrec.make_torch())
    fixed_receipt = {"estimated_ms": 2.5, "calibrated": True}
    proto_unrec = timing.MeasurementProtocol(rt_unrec, warmups=1, trials=1, repeats=10)
    res_unrec = proto_unrec.run(
        sim_unrec.enqueue_op,
        case_id="high285_unrecoverable",
        timing_modes=("stream_saturated",),
        blocker=lambda: [sim_unrec.unit_op() for _ in range(5)],
        blocker_receipt=fixed_receipt,
    )
    assert res_unrec["modes"]["stream_saturated"]["qualified"] is False
    assert res_unrec["modes"]["stream_saturated"]["underrun_detected"] is True
    assert res_unrec["stream_blocker_underrun"] is True
    assert res_unrec["qualified"] is False

    # (c) Genuine 284 us device kernel (still 284 us under 2x expanded blocker) -> honestly qualified=True!
    sim_real = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=284.0,
        unit_device_us=250.0,
        unit_host_us=30.0,
        support_event_query=True,
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim_real.perf_counter_ns)
    rt_real = timing.TorchTimingRuntime(sim_real.make_torch())
    blk_real = timing.calibrate_blocker(rt_real, sim_real.unit_op)
    proto_real = timing.MeasurementProtocol(rt_real, warmups=1, trials=1, repeats=10)
    res_real = proto_real.run(
        sim_real.enqueue_op,
        case_id="genuine_284us_kernel",
        timing_modes=("stream_saturated",),
        blocker=blk_real.build_arm(sim_real.unit_op),
        blocker_receipt=blk_real.receipt(),
    )
    assert res_real["modes"]["stream_saturated"]["qualified"] is True
    assert res_real["modes"]["stream_saturated"]["p50_us"] == pytest.approx(284.0, abs=1.0)


def test_low22_midburst_bimodal_underrun_detected_retried_and_rejected_when_persistent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Bug 2: LOW22 (first 6 iters 22 us, last 4 iters 280+ us, cv > 100%) is rejected and retried."""
    # Direct unit test of bimodal detector on exact A3 LOW22 telemetry
    low22_durs = [11.42, 15.0, 21.8, 22.1, 22.35, 22.8, 253.66, 280.2, 293.9, 350.0]
    low22_enqs = [280.0] * 10
    assert timing._is_bimodal_underrun(low22_durs, low22_enqs) is True
    assert timing._is_bimodal_underrun([22.0] * 10, low22_enqs) is False

    # Recoverable LOW22 (warmups=0 starts at 2.5 ms blocker < 2.8 ms burst -> mid-burst underrun on attempt 0 -> retry recovers 22 us!)
    sim_rec = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=22.0,
        unit_device_us=250.0,
        unit_host_us=30.0,
        support_event_query=False,
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim_rec.perf_counter_ns)
    rt_rec = timing.TorchTimingRuntime(sim_rec.make_torch())
    blk_rec = timing.calibrate_blocker(rt_rec, sim_rec.unit_op)
    proto_rec = timing.MeasurementProtocol(rt_rec, warmups=0, trials=1, repeats=10)
    res_rec = proto_rec.run(
        sim_rec.enqueue_op,
        case_id="low22_recoverable",
        timing_modes=("stream_saturated",),
        blocker=blk_rec.build_arm(sim_rec.unit_op),
        blocker_receipt=blk_rec.receipt(),
    )
    sat_rec = res_rec["modes"]["stream_saturated"]
    assert sat_rec["qualified"] is True
    assert sat_rec["underrun_detected"] is False
    assert sat_rec["blocker_retries"] >= 1
    assert sat_rec["p50_us"] == pytest.approx(22.0, abs=0.5)
    assert sat_rec["p99_us"] == pytest.approx(22.0, abs=0.5)
    assert sat_rec["cv_pct"] < 1.0

    # Persistent bimodal fault (no query() support, still caught by _is_bimodal_underrun!)
    sim_bim = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=22.0,
        unit_device_us=250.0,
        unit_host_us=30.0,
        support_event_query=False,
        force_unrecoverable_bimodal=True,
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim_bim.perf_counter_ns)
    rt_bim = timing.TorchTimingRuntime(sim_bim.make_torch())
    blk_bim = timing.calibrate_blocker(rt_bim, sim_bim.unit_op)
    proto_bim = timing.MeasurementProtocol(rt_bim, warmups=1, trials=1, repeats=10)
    res_bim = proto_bim.run(
        sim_bim.enqueue_op,
        case_id="low22_persistent",
        timing_modes=("stream_saturated",),
        blocker=blk_bim.build_arm(sim_bim.unit_op),
        blocker_receipt=blk_bim.receipt(),
    )
    assert res_bim["modes"]["stream_saturated"]["qualified"] is False
    assert res_bim["modes"]["stream_saturated"]["underrun_detected"] is True
    assert res_bim["stream_blocker_underrun"] is True
    assert res_bim["qualified"] is False

    # Verify campaign_runner surfaces "stream_blocker_underrun" in unqualified_reasons
    from tests.profiler.test_bench_campaign_spine import _make_v2_case, _make_v2_plan
    from tests.profiler.test_bench_operators import FakeBackend

    backend = FakeBackend()
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582", soc_arch="A5", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    case = _make_v2_case(acq="acq-bim", shape={"tokens": 16, "width": 64})
    case["timing_mode"] = "stream_saturated"
    plan = _make_v2_plan([case], plan_id="bimodal-plan")

    class _BimodalProto:
        def run(self, enqueue: Any, *, case_id: str, **_kw: Any) -> dict[str, Any]:
            enqueue()
            return res_bim

    manifest = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "bim-camp",
        env_fingerprint=env_fp,
        executor=subgraph_runtime.OperatorExecutor(backend.torch, backend.context()),
        protocol=_BimodalProto(),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
    )
    entry = manifest["cases"][0]
    assert entry["qualified"] is False
    assert "stream_blocker_underrun" in entry["unqualified_reasons"]


def test_probe_underrun_recovers_stream_saturated_without_falling_back_to_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 2: Slow first-probe enqueue never causes silent fallback to host-bound timing_mode='eager'."""
    sim = _VirtualNpuSim(
        replay_host_us=280.0,
        kernel_device_us=18.0,
        unit_device_us=250.0,
        unit_host_us=30.0,
        support_event_query=True,
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", sim.perf_counter_ns)

    # First call (probe attempt 0) spikes host enqueue to 3.5 ms (> 2.5 ms initial blocker)
    calls = [0]

    def spiky_enqueue() -> None:
        calls[0] += 1
        if calls[0] == 1:
            sim.host_us += 3500.0
            sim.main_stream_free_us = max(sim.main_stream_free_us, sim.host_us) + sim.kernel_device_us
            return
        sim.enqueue_op()

    rt = timing.TorchTimingRuntime(sim.make_torch())
    blk = timing.calibrate_blocker(rt, sim.unit_op)
    proto = timing.MeasurementProtocol(rt, warmups=0, trials=1, repeats=10)
    payload = proto.run(
        spiky_enqueue,
        case_id="probe_spike_no_eager_fallback",
        blocker=blk.build_arm(sim.unit_op),
        blocker_receipt=blk.receipt(),
    )
    assert "stream_saturated" in payload["modes"]
    assert payload["modes"]["stream_saturated"]["qualified"] is True
    assert payload["modes"]["stream_saturated"]["p50_us"] == pytest.approx(18.0, abs=0.5)
    assert payload["median_ms"] == pytest.approx(0.018, abs=0.001)
    assert payload["qualified"] is True


def test_calibrate_context_blocker_auto_upsizes_host_bound_2048_gemm_on_a5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 2: Auto-calibration detects host-bound 2048x2048 on A5 and steps up to device-bound 4096x4096."""
    host_us = [0.0]
    dev_us = [0.0]
    chosen_sizes: list[int] = []

    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: int(round(host_us[0] * 1000.0)))

    # A5-like GEMM timings: 2048 -> 22 us (host-bound < 40 us!), 3072 -> 70 us (< 3x 40 us), 4096 -> 180 us (>= 3x 40 us!)
    size_to_dev_us = {2048: 22.0, 3072: 70.0, 4096: 180.0}

    class _CalEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.stamp_us = 0.0

        def record(self, stream: Any = None) -> None:
            self.stamp_us = max(dev_us[0], host_us[0])

        def synchronize(self) -> None:
            host_us[0] = max(host_us[0], dev_us[0])

        def elapsed_time(self, other: _CalEvent) -> float:
            return max(0.0, (other.stamp_us - self.stamp_us) / 1000.0)

    class _A5CalTorch:
        bfloat16 = "bf16"

        def __init__(self) -> None:
            self.npu = types.SimpleNamespace(
                Event=lambda enable_timing=False: _CalEvent(enable_timing),
                Stream=lambda: object(),
                current_stream=lambda: object(),
                stream=lambda _s: contextlib.nullcontext(),
                synchronize=lambda: None,
            )

        def randn(self, *shape: int, **_kw: Any) -> Any:
            return types.SimpleNamespace(shape=shape)

        def mm(self, left: Any, _right: Any) -> Any:
            dim = int(left.shape[0])
            chosen_sizes.append(dim)
            dev_us[0] = max(dev_us[0], host_us[0]) + size_to_dev_us[dim]
            host_us[0] += 40.0
            return left

    a5_torch = _A5CalTorch()
    rt = timing.TorchTimingRuntime(a5_torch)
    ctx: dict[str, Any] = {
        "torch": a5_torch,
        "runtime": rt,
        "device": {"ordinal": 0},
        "budget": {"cap_bytes": 8 * 1024 * MIB},
    }
    campaign_runner._calibrate_context_blocker(ctx, auto_unit_op=True)
    receipt = ctx["blocker_receipt"]
    assert receipt["calibrated"] is True
    assert receipt["device_bound"] is True
    assert receipt["unit_ms"] == pytest.approx(0.18, abs=0.01)
    assert receipt["effective_hold_ms"] > 1.5
    assert isinstance(ctx["blocker"], timing.AdaptiveBlockerArm)
    assert ctx["blocker"].scalable is True
    assert 4096 in chosen_sizes


def test_multirank_spmd_lockstep_for_eager_collectives_and_s1_subgraphs() -> None:
    """Hotfix P4: world_size > 1 must execute identical enqueue call counts across asymmetric ranks."""

    class _AsymmetricTimer:
        """Simulates rank-0 slow enqueue + underrun + bimodal durations vs rank-1 clean fast timings."""

        def __init__(self, *, is_slow_rank: bool) -> None:
            self.is_slow_rank = is_slow_rank
            self.calls = 0

        def measure(self, fn: Any, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            fn()
            if self.is_slow_rank:
                # Alternate bimodal durations & flag underrun + slow host enqueue to try triggering
                # retries, mode promotion, and bimodal trial re-runs.
                dur = 120.0 if (self.calls % 2 == 0) else 25.0
                return {
                    "duration_us": dur,
                    "enqueue_us": 500.0,
                    "blocked_enqueue_us": 500.0,
                    "underrun": True,
                    "near_limit": True,
                    "stream_saturated_qualified": False,
                }
            return {
                "duration_us": 30.0,
                "enqueue_us": 5.0,
                "blocked_enqueue_us": 5.0,
                "underrun": False,
                "near_limit": False,
                "stream_saturated_qualified": True,
            }

        def measure_burst(self, fn: Any, chunk: int, **_kwargs: Any) -> dict[str, Any]:
            durs: list[float] = []
            enqs: list[float] = []
            for _ in range(chunk):
                res = self.measure(fn)
                durs.append(float(res["duration_us"]))
                enqs.append(float(res["enqueue_us"]))
            return {
                "durations_us": durs,
                "enqueue_us_samples": enqs,
                "burst_enqueue_us": sum(enqs),
                "blocked_enqueue_us": sum(enqs),
                "underrun": self.is_slow_rank,
                "stream_saturated_qualified": not self.is_slow_rank,
            }

    class _StubRuntime:
        available = True
        source = "torch.npu.Event(enable_timing=True)"

        def require_device_timing(self) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def new_event(self) -> Any:
            return object()

        def new_stream(self) -> Any:
            return None

    sb = timing.StreamBlocker().calibrate(0.2, unit_host_ms=0.01)
    blocker = timing.AdaptiveBlockerArm(sb, lambda: None, max_hold_ms=16.0)
    receipt = sb.receipt()

    # (a) Eager collective (world_size=2, captured=False, observed=500us -> measurement_modes=['eager'],
    #     rank-0 has huge probe_enq=500us + underrun + already-expired deadline; rank-1 is clean).
    counts_a = [0, 0]
    payloads_a: list[dict[str, Any]] = []
    for rk, slow in ((0, True), (1, False)):
        proto = timing.MeasurementProtocol(_StubRuntime(), warmups=2, trials=2, repeats=4)
        proto.timer = _AsymmetricTimer(is_slow_rank=slow)  # type: ignore[assignment]
        res = proto.run(
            lambda r=rk: counts_a.__setitem__(r, counts_a[r] + 1),
            case_id=f"eager_allreduce_r{rk}",
            kind="collective",
            nbytes=65_536,
            blocker=blocker,
            blocker_receipt=receipt,
            probe_reduce=lambda v: 0.0 if v == 0.0 else 500.0,
            captured=False,
            world_size=2,
            deadline_monotonic=(0.0 if slow else None),
        )
        payloads_a.append(res)
    assert counts_a[0] == counts_a[1] == (2 + 1 + 1 * 2 * 4)
    assert list(payloads_a[0]["modes"]) == list(payloads_a[1]["modes"]) == ["eager"]
    assert payloads_a[0]["spmd_lockstep"] is True and payloads_a[1]["spmd_lockstep"] is True

    # (b) S1 L2 multi-op collective subgraph (world_size=2, multi_op=True, captured=False ->
    #     stream_saturated mode; rank-0 triggers underrun + bimodal + host-floor suspect; rank-1 clean).
    counts_b = [0, 0]
    payloads_b: list[dict[str, Any]] = []
    for rk, slow in ((0, True), (1, False)):
        proto = timing.MeasurementProtocol(_StubRuntime(), warmups=2, trials=2, repeats=6)
        proto.timer = _AsymmetricTimer(is_slow_rank=slow)  # type: ignore[assignment]
        res = proto.run(
            lambda r=rk: counts_b.__setitem__(r, counts_b[r] + 1),
            case_id=f"s1_l2_subgraph_r{rk}",
            kind="collective",
            nbytes=65_536,
            blocker=blocker,
            blocker_receipt=receipt,
            probe_reduce=lambda v: 0.0 if v == 0.0 else 30.0,
            multi_op=True,
            captured=False,
            world_size=2,
        )
        payloads_b.append(res)
    assert counts_b[0] == counts_b[1] == (2 + 1 + 1 * 2 * 6)
    assert list(payloads_b[0]["modes"]) == list(payloads_b[1]["modes"]) == ["stream_saturated"]
    assert payloads_b[0]["modes"]["stream_saturated"]["blocker_retries"] == 0
    assert payloads_b[0]["modes"]["stream_saturated"]["underrun_detected"] is True
    assert payloads_b[1]["modes"]["stream_saturated"]["underrun_detected"] is False

    # (c) Small 4 KiB eager collective (modes=['eager', 'stream_saturated'], world_size=2)
    counts_c = [0, 0]
    for rk, slow in ((0, True), (1, False)):
        proto = timing.MeasurementProtocol(_StubRuntime(), warmups=1, trials=2, repeats=3)
        proto.timer = _AsymmetricTimer(is_slow_rank=slow)  # type: ignore[assignment]
        proto.run(
            lambda r=rk: counts_c.__setitem__(r, counts_c[r] + 1),
            case_id=f"small_4k_r{rk}",
            kind="collective",
            nbytes=timing.SMALL_COLLECTIVE_BYTES,
            blocker=blocker,
            blocker_receipt=receipt,
            probe_reduce=lambda v: 0.0 if v == 0.0 else 20.0,
            captured=False,
            world_size=2,
        )
    assert counts_c[0] == counts_c[1] == (1 + 1 + 2 * 2 * 3)


def test_rc1_spmd_lockstep_without_probe_reduce_and_blocker_consensus() -> None:
    """RC-1: Unreduced multi-rank lockstep forces deterministic modes; probe_reduce consensus-reduces blocker_ready."""
    import threading
    import time

    # (a) Exact RC-1 counterexample: asymmetric delay with world_size=2 and probe_reduce=None.
    results: list[tuple[int, list[str], bool]] = []
    for delay in (0.0, 0.005):
        calls: list[int] = []

        def enqueue(d: float = delay, c: list[int] = calls) -> None:
            c.append(1)
            if d:
                time.sleep(d)

        proto = timing.MeasurementProtocol(
            timing.TorchTimingRuntime(None, allow_cpu_smoke=True),
            warmups=0,
            trials=1,
            repeats=2,
        )
        res = proto.run(enqueue, case_id="rank", kind="collective", nbytes=16 << 20, world_size=2)
        results.append((len(calls), list(res["modes"]), bool(res["spmd_lockstep"])))
    assert results[0] == results[1] == (2, ["eager"], True)

    # (b) Asymmetric blocker_ready + multi_op=True with world_size=2 and probe_reduce=None still locks to ("eager",).
    sb = timing.StreamBlocker().calibrate(0.2, unit_host_ms=0.01)
    blocker = timing.AdaptiveBlockerArm(sb, lambda: None, max_hold_ms=16.0)
    receipt = sb.receipt()
    unreduced_counts = [0, 0]
    unreduced_modes: list[list[str]] = []
    for rk, has_blocker in ((0, True), (1, False)):
        proto = timing.MeasurementProtocol(
            timing.TorchTimingRuntime(None, allow_cpu_smoke=True),
            warmups=1,
            trials=1,
            repeats=2,
        )
        res = proto.run(
            lambda r=rk: unreduced_counts.__setitem__(r, unreduced_counts[r] + 1),
            case_id=f"unreduced-multi-{rk}",
            kind="collective",
            nbytes=16 << 20,
            blocker=blocker if has_blocker else None,
            blocker_receipt=receipt if has_blocker else None,
            multi_op=True,
            captured=True,
            world_size=2,
        )
        unreduced_modes.append(list(res["modes"]))
    assert unreduced_counts[0] == unreduced_counts[1] == 3
    assert unreduced_modes[0] == unreduced_modes[1] == ["eager"]

    # (c) Real 2-thread Barrier MAX probe_reduce consensus-reduces asymmetric blocker_ready across ranks.
    barrier = threading.Barrier(2)
    slot_vals = [0.0, 0.0]

    def make_barrier_max_reduce(rk: int) -> Any:
        def _reduce(val: float) -> float:
            slot_vals[rk] = float(val)
            barrier.wait(timeout=5.0)
            out = max(slot_vals[0], slot_vals[1])
            barrier.wait(timeout=5.0)
            return out

        return _reduce

    class _StubDevRuntime:
        available = True
        source = "torch.npu.Event(enable_timing=True)"

        def require_device_timing(self) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def new_event(self) -> Any:
            return object()

        def new_stream(self) -> Any:
            return None

    class _FixedTimer:
        def __init__(self, dur_us: float) -> None:
            self.dur_us = dur_us

        def measure(self, fn: Any, **_kw: Any) -> dict[str, Any]:
            fn()
            return {
                "duration_us": self.dur_us,
                "enqueue_us": 5.0,
                "stream_saturated_qualified": True,
            }

    consensus_counts = [0, 0]
    consensus_payloads: dict[int, dict[str, Any]] = {}
    errors: list[BaseException] = []

    def _worker(rk: int, has_blocker: bool, dur_us: float) -> None:
        try:
            proto = timing.MeasurementProtocol(_StubDevRuntime(), warmups=1, trials=1, repeats=2)
            proto.timer = _FixedTimer(dur_us)  # type: ignore[assignment]
            consensus_payloads[rk] = proto.run(
                lambda: consensus_counts.__setitem__(rk, consensus_counts[rk] + 1),
                case_id=f"consensus-{rk}",
                kind="collective",
                nbytes=16 << 20,
                blocker=blocker if has_blocker else None,
                blocker_receipt=receipt if has_blocker else None,
                probe_reduce=make_barrier_max_reduce(rk),
                multi_op=True,
                captured=False,
                world_size=2,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t0 = threading.Thread(target=_worker, args=(0, True, 20.0))
    t1 = threading.Thread(target=_worker, args=(1, False, 500.0))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not errors, errors
    assert consensus_counts[0] == consensus_counts[1] == (1 + 1 + 1 * 1 * 2)
    assert list(consensus_payloads[0]["modes"]) == list(consensus_payloads[1]["modes"]) == ["eager"]
    assert consensus_payloads[0]["stream_saturated_available"] is False
    assert consensus_payloads[1]["stream_saturated_available"] is False

    # (d) The campaign wires the repeat reducer to the compiled WORLD handle.
    reduced_vals: list[float] = []

    class _Buf:
        def __init__(self, v: float) -> None:
            self._v = float(v)

        def item(self) -> float:
            return self._v

    class _FakeReduceOp:
        MAX = "MAX"

    class _FakeDist:
        ReduceOp = _FakeReduceOp

        def all_reduce(self, buf: _Buf, op: Any = None, group: Any = None) -> None:
            assert group is world_group and op == "MAX"
            reduced_vals.append(buf._v)

    fake_torch = types.SimpleNamespace(
        float32="fp32",
        tensor=lambda vals, dtype=None, device=None: _Buf(vals[0]),
    )
    world_group = object()
    ctx_coll = {"dist": _FakeDist(), "dist_initialized": True, "device": {"ordinal": 0},
                "rank": 0, "world_size": 2, "groups": {"hccl@0,1": world_group}}
    joint = types.SimpleNamespace(dist=ctx_coll["dist"], synchronize=lambda: None, initialized=True)
    exec_coll = types.SimpleNamespace(
        torch=fake_torch,
        context=ctx_coll,
        launch=lambda _node: None,
    )
    seen_kw: dict[str, Any] = {}

    class _CaptureProto:
        def run(self, enqueue: Any, **kwargs: Any) -> dict[str, Any]:
            seen_kw.update(kwargs)
            reducer = kwargs.get("probe_reduce")
            assert callable(reducer)
            assert reducer(0.0) == 0.0
            assert reducer(123.0) == 123.0
            enqueue()
            return {
                "schema": timing.TIMING_SCHEMA,
                "case_id": kwargs["case_id"],
                "minimum_ms": 0.123,
                "median_ms": 0.123,
                "startup_ms": 0.0,
                "timer_source": "torch.npu.Event(enable_timing=True)",
                "qualified": True,
                "modes": {"eager": {"qualified": True, "p50_us": 123.0, "trials": [{"trial": 0, "repeats_us": [123.0]}]}},
            }

    from mindie_agent.profiler.bench.campaign_store import (
        canonical_key_digest,
        normalize_canonical_key,
    )

    coll_ckey = normalize_canonical_key({
        "sig_version": 2,
        "sku": "Ascend910_9392",
        "soc_arch": "A3",
        "kind": "collective",
        "bench_builder": "all_reduce",
        "upstream_abi": "hcclAllReduce",
        "abi_backend": "hccl",
        "capture_mode": "eager",
        "residency": "cold_hbm",
        "canonical_shapes": {"bytes": 4096},
        "dtypes": {"input": "bf16", "output": "bf16"},
        "layouts": {"input": "ND", "output": "ND"},
    })
    coll_case = {
        "case_id": "coll-single-node",
        "canonical_key": coll_ckey,
        "canonical_key_digest": canonical_key_digest(coll_ckey),
        "acquisition_uid": "acq-coll",
        "capture_mode": "eager",
        "residency": "cold_hbm",
        "split": "train",
        "work_bytes": 4096,
        "nodes": [{
            "node_id": "n0",
            "kind": "collective",
            "op": "all_reduce",
            "builder": "all_reduce",
            "dtype": "bf16",
            "shape": {"bytes": 4096},
        }],
    }
    entry, _rows, dest = campaign_runner._execute_measured_case(
        coll_case,
        execution_plan=campaign_runner._compile_campaign({"cases": [coll_case]}, "s1_joint", 2).case_plans[0],
        executor=exec_coll,
        protocol=_CaptureProto(),
        runtime=joint,
        stage="s0_local",
        soc_arch="A3",
        rank=0,
        world_size=2,
        campaign_id="camp-1",
        run_id="run-1",
        env_id="env-1",
        observed_clock_mhz=1650.0,
        clock_source="npu_smi",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=None,
        deadline_monotonic=None,
        traced_intervals_provider=None,
        home=None,
    )
    assert dest == "cases" and entry["status"] == "ok"
    assert callable(seen_kw.get("probe_reduce"))
    assert reduced_vals == [0.0, 123.0]


def test_rc7_npugraph_capture_clears_pool_on_sigint_and_cleanup_timeout() -> None:
    """RC-7: KeyboardInterrupt (SIGINT) and cleanup TimeoutError must reset graph and clear _graph_pool."""
    import signal

    # (a) SIGINT -> KeyboardInterrupt during capture clears _graph_pool, invokes on_before_retry, resets graph.
    torch_i = _PoolTrackingTorch()
    rt_i = subgraph_runtime.TorchJointRuntime(torch_i)
    cleaned: list[bool] = []

    def interrupted_call() -> Any:
        torch_i.npu.track_output((4, 8))
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        rt_i.capture(interrupted_call, "interrupted", on_before_retry=lambda: cleaned.append(True))

    assert rt_i._graph_pool is None
    assert torch_i.npu.graphs_reset == 1
    assert cleaned == [True]
    cap_next, rcpt_next = rt_i.capture(lambda: torch_i.npu.track_output((4, 8)), "following")
    assert cap_next is not None and rcpt_next["status"] == "captured"
    assert torch_i.npu.pools_passed == [(0, 1), (0, 2)]
    rt_i.release_graph(cap_next[0], reclaim_virt_addr=True, full_gc=True)

    # (b) TimeoutError raised inside release_graph during failed capture still clears _graph_pool first.
    torch_t = _PoolTrackingTorch()
    rt_t = subgraph_runtime.TorchJointRuntime(torch_t)
    orig_release = rt_t.release_graph

    def timeout_release(*args: Any, **kwargs: Any) -> None:
        orig_release(*args, **kwargs)
        raise TimeoutError("sync_cleanup_timeout")

    rt_t.release_graph = timeout_release  # type: ignore[method-assign]
    with pytest.raises(TimeoutError, match="sync_cleanup_timeout"):
        rt_t.capture(lambda: (_ for _ in ()).throw(RuntimeError("capture_end_107025")), "c-clean-to")
    assert rt_t._graph_pool is None
    assert torch_t.npu.graphs_reset == 1
    rt_t.release_graph = orig_release  # type: ignore[method-assign]
    cap_after, rcpt_after = rt_t.capture(lambda: torch_t.npu.track_output((4, 8)), "after-clean-to")
    assert cap_after is not None and rcpt_after["status"] == "captured"
    assert torch_t.npu.pools_passed == [(0, 1), (0, 2)]
    rt_t.release_graph(cap_after[0], reclaim_virt_addr=True, full_gc=True)


def test_rc1_r2_subset_group_lookup_and_deadline_consensus(tmp_path: Any) -> None:
    """RC-1 (R2): unified subset group key, zero WORLD gather on strict subset, and deadline consensus."""
    import threading
    from unittest.mock import Mock, patch

    from mindie_agent.profiler.bench.campaign_store import seal_payload
    from tests.profiler.test_bench_campaign_spine import (
        FakeBackend,
        _CampaignProtocol,
        _make_v2_case,
        _make_v2_plan,
    )

    raw = _make_v2_case(
        acq="all", kind="collective", builder="all_reduce",
        shape={"bytes": 4096, "group_size": 2}, abi_backend="hccl_mc2",
        upstream_abi="hcclAllReduce", ordered_rank_placement=[0, 1],
    )
    case = campaign_runner.normalize_plan(_make_v2_plan([raw]))["cases"][0]
    rt = subgraph_runtime.TorchJointRuntime(None, rank=0, world_size=4, cases=[case])
    rt.dist = Mock()
    rt._create_groups()
    grp = subgraph_runtime._case_group(case, rt, None)
    assert grp is not None and grp is rt.groups["n0@0,1"]
    campaign_runner._collective_cache_hit_consensus(
        False, runtime=rt, world_size=4, group=grp, group_size=2
    )
    rt.dist.all_gather_object.assert_called_once_with([False, False], False, group=grp)

    # Strict subset with group=None must NEVER fall back to 4-rank WORLD gather.
    rt_none = subgraph_runtime.TorchJointRuntime(None, rank=0, world_size=4, cases=[case])
    rt_none.dist = Mock()
    assert campaign_runner._collective_cache_hit_consensus(
        True, runtime=rt_none, world_size=4, group=None, group_size=2
    ) is False
    assert rt_none.dist.all_gather_object.call_count == 0

    # Skewed-clock deadline without reducer: never skip locally on rank 1 while rank 0 measures.
    plan = seal_payload(dict(_make_v2_plan([raw]), world_size=2, budget_s=1), "plan_sha256")
    bk = FakeBackend()
    counts: list[int] = []
    for rk, now in enumerate((0.9, 1.1)):
        with (
            patch.object(campaign_runner, "CampaignStore") as st,
            patch.object(campaign_runner.time, "monotonic", side_effect=[0.0, now]),
            patch.object(campaign_runner, "_execute_measured_case", return_value=({}, [], "cases")) as m,
            patch.object(campaign_runner, "_merge_world_case_records", side_effect=StopIteration),
        ):
            st.return_value.ensure_bucket.return_value = {"env_fingerprint_id": "audit"}
            with contextlib.suppress(StopIteration):
                campaign_runner.run_campaign(
                    plan, campaign_dir=tmp_path / "dl", env_fingerprint={}, rank=rk, world_size=2,
                    force_remeasure=True, protocol=_CampaignProtocol(),
                    executor=subgraph_runtime.OperatorExecutor(bk.torch, bk.context()),
                )
            counts.append(m.call_count)
    assert counts == [1, 1]

    # Skewed-clock deadline WITH 2-rank consensus: both ranks agree to skip together (0 == 0).
    lock = threading.Lock()
    cond = threading.Condition(lock)
    vals: dict[int, Any] = {}
    epoch = [0]
    last: list[Any] = [[]]

    def _gather(out: list[Any], obj: Any, group: Any = None) -> None:
        del group
        rk = int(threading.current_thread().name.split("-")[1])
        with cond:
            my_ep = epoch[0]
            vals[rk] = obj
            if len(vals) == 2:
                last[0] = [vals[0], vals[1]]
                vals.clear()
                epoch[0] += 1
                cond.notify_all()
            else:
                while epoch[0] == my_ep:
                    cond.wait(timeout=5.0)
            out[:] = list(last[0])

    dist_2 = types.SimpleNamespace(all_gather_object=_gather)
    clocks = {0: iter([0.0, 0.9]), 1: iter([0.0, 1.1])}
    agreed_measure: dict[int, int] = {}
    errs: list[BaseException] = []

    def _per_thread_monotonic() -> float:
        return next(clocks[int(threading.current_thread().name.split("-")[1])])

    with (
        patch.object(campaign_runner, "CampaignStore") as st,
        patch.object(campaign_runner.time, "monotonic", side_effect=_per_thread_monotonic),
        patch.object(campaign_runner, "_execute_measured_case", return_value=({}, [], "cases")) as m_shared,
        patch.object(campaign_runner, "_merge_world_case_records", side_effect=StopIteration),
    ):
        st.return_value.ensure_bucket.return_value = {"env_fingerprint_id": "audit"}

        def _worker(rk: int) -> None:
            try:
                rt_w = types.SimpleNamespace(dist=dist_2, groups={"n0@0,1": object()}, rank=rk, world_size=2, initialized=True)
                with contextlib.suppress(StopIteration):
                    campaign_runner.run_campaign(
                        plan, campaign_dir=tmp_path / "dl2", env_fingerprint={}, rank=rk, world_size=2,
                        force_remeasure=True, protocol=_CampaignProtocol(), runtime=rt_w,
                        executor=subgraph_runtime.OperatorExecutor(bk.torch, bk.context()),
                    )
                agreed_measure[rk] = m_shared.call_count
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        ts = [threading.Thread(target=_worker, args=(r,), name=f"r-{r}") for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
    assert not errs and agreed_measure == {0: 0, 1: 0} and m_shared.call_count == 0


def test_rc7_r2_release_graph_sync_timeout_and_exit_failure_drop_outputs() -> None:
    """RC-7 (R2): sync TimeoutError still calls graph.reset(); __exit__ failure drops outputs first."""
    from unittest.mock import Mock, patch

    t_sync = _PoolTrackingTorch()
    rt_sync = subgraph_runtime.TorchJointRuntime(t_sync)
    with (
        patch.object(t_sync.npu, "synchronize", side_effect=TimeoutError("sync")),
        pytest.raises(TimeoutError, match="sync"),
    ):
        rt_sync.capture(Mock(side_effect=KeyboardInterrupt), "a")
    assert rt_sync._graph_pool is None
    assert t_sync.npu.graphs_reset == 1
    assert t_sync.npu.empty_cache_calls >= 1
    assert t_sync.npu.live_allocations_at_reset_violations == 0

    t_exit = _PoolTrackingTorch()
    rt_exit = subgraph_runtime.TorchJointRuntime(t_exit)
    with patch.object(_PoolTrackingGraphCtx, "__exit__", side_effect=RuntimeError("capture_end")):
        cap, rcpt = rt_exit.capture(lambda: t_exit.npu.track_output((4, 8)), "b")
    assert cap is None and rcpt["status"] == "capture_failed"
    assert rt_exit._graph_pool is None
    assert t_exit.npu.graphs_reset == 1
    assert t_exit.npu.live_allocations_at_reset_violations == 0


