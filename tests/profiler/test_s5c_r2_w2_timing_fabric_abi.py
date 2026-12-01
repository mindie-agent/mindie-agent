# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R2 W2 regression tests: Timing, Fabric probe, and Device ABI.

[Role]
  Verify every Bucket A bug fix and Bucket B cleanup owned by W2:
  - A4: Fabric probe ``_begin`` / ``_finish`` disqualifies expired saturation
    blockers (pre-``host_begin`` host deschedule, completed blocker event via
    ``query()``, or missing stream ``wait_event``) aligned with ``timing.py``.
  - A5: Fabric probe ``_begin`` rendezvous failures stay inside the per-step
    coordinated failure boundary, emitting structured ``collective_failed`` /
    ``peer_aborted`` receipts, flushing disqualified buffered rows, and
    preserving ``TimeoutError`` propagation.
  - A17-timing: ``estimate_working_set_bytes`` honors preserved
    ``resident_hbm_bytes`` on normalized v1 cases with ``canonical_key`` while
    still decoupling v2 ``work_bytes`` / ``physical_work.hbm_bytes`` traffic.
  - A19: Measured zero free HBM ``(0, total)`` stays ``free_bytes=0`` and takes
    the exhausted-budget refusal path even under ``allow_cpu_smoke=True``.
  - A20-timing: ``MeasurementProtocol.run`` never falls back to rotating
    ``enqueue`` for ``hot_control`` and honors ``hot_control_allowed``.
  - B1/B2: No ``timer.__dict__`` rendezvous stripping or shared fake mutation.

[Invariants]
  * Pure CPU execution (DEV-ZERO-CTX); zero ``torch_npu`` imports or live NPUs.
  * Deterministic virtual clocks; no real sleeps or host-state pollution.

[Timeouts & Locks]
  Runs in < 2 s; all files confined to pytest ``tmp_path``.

[Side-Effect Policy]
  Writes only inside pytest ``tmp_path``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.profiler.bench import abi, timing
from mindie_agent.profiler.bench import fabric_probe as probe
from mindie_agent.profiler.bench.timing_ring import ColdRing, cold_ring_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_memory_budget_s5c import (
    test_c3_c5_dynamic_hbm_budget_and_no_device_safe_default,
)
from tests.profiler.test_bench_timing_protocol import FakeNpu, FakeTorch, timing_env

MIB = 1024 * 1024
GIB = 1024 * MIB


def _fabric_namespace(plan: dict[str, Any]) -> dict[str, Any]:
    script = probe.emit_fabric_probe_script(plan)["script"]
    namespace: dict[str, Any] = {"__name__": "fabric_probe_w2_test"}
    exec(compile(script, "<probe-w2>", "exec"), namespace)
    return namespace


def _small_fabric_plan(*, iterations: int = 2, timing_modes: list[str] | None = None) -> dict[str, Any]:
    return probe.build_fabric_probe_plan(
        world_size=2,
        ranks_per_node=2,
        sizes=[4096],
        ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=0,
        iterations=iterations,
        timing_modes=timing_modes or ["eager"],
    )


class _FabricFakeEvent:
    def __init__(self, clock: Any, *, query_result: Any = None, has_query: bool = False) -> None:
        self.clock = clock
        self.stamp: float | None = None
        self._query_result = query_result
        if has_query:
            self.query = self._query

    def record(self, _stream: Any = None) -> None:
        self.stamp = float(self.clock.ms)

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, other: _FabricFakeEvent) -> float:
        return max(0.0, float(other.stamp or 0.0) - float(self.stamp or 0.0))

    def _query(self) -> Any:
        if isinstance(self._query_result, BaseException):
            raise self._query_result
        if callable(self._query_result):
            return self._query_result()
        return self._query_result


# ---------------------------------------------------------------------------
# A4: Fabric saturation blocker expiration & query() alignment
# ---------------------------------------------------------------------------


def test_a4_fabric_disqualifies_blocker_expired_by_host_deschedule_before_host_begin() -> None:
    """A4: 4 ms host deschedule before host_begin expires a 2.5 ms blocker even with 30 us enqueue."""
    ns = _fabric_namespace(_small_fabric_plan(timing_modes=["stream_saturated"]))
    dev_clock = types.SimpleNamespace(ms=0.0)
    host_ns = [0]
    ns["time"] = types.SimpleNamespace(
        monotonic=lambda: host_ns[0] / 1e9,
        perf_counter_ns=lambda: host_ns[0],
    )

    class _Stream:
        def __init__(self) -> None:
            self.waits = 0

        def wait_event(self, _ev: Any) -> None:
            self.waits += 1
            # Simulate 4.0 ms host deschedule right after arming, before host_begin.
            host_ns[0] += 4_000_000

    class _Npu:
        def __init__(self) -> None:
            self.main = _Stream()
            self.blk = _Stream()

        def Event(self, enable_timing: bool = False) -> _FabricFakeEvent:
            return _FabricFakeEvent(dev_clock, has_query=False)

        def Stream(self) -> _Stream:
            return self.blk

        def current_stream(self) -> _Stream:
            return self.main

    torch = types.SimpleNamespace(npu=_Npu())
    timer = ns["_new_timer"](torch)
    timer.update({"unit": lambda: None, "unit_ms": 0.05, "repeats": 50, "calibrated": True})

    host_begin, timed = ns["_begin"](timer, True)
    assert timed is True
    # Enqueue timed op in 30 us (< 2.5 ms), while arm-to-end is 4.03 ms (> 2.5 ms).
    host_ns[0] += 30_000
    dev_clock.ms += 0.015
    sample = ns["_finish"](timer, host_begin, timed, True, 2.5)
    assert sample["timing_mode"] == "stream_saturated"
    assert sample["enqueue_us"] == pytest.approx(30.0)
    assert sample["blocker_arm_us"] == pytest.approx(4000.0)
    assert sample["blocked_enqueue_us"] == pytest.approx(4030.0)
    assert sample["underrun"] is True
    assert sample["qualified"] is False


def test_a4_fabric_disqualifies_when_blocker_event_query_reports_completed_early() -> None:
    """A4: blocker_done.query() == True disqualifies even when host timing looks fast."""
    ns = _fabric_namespace(_small_fabric_plan(timing_modes=["stream_saturated"]))
    dev_clock = types.SimpleNamespace(ms=0.0)
    host_ns = [0]
    ns["time"] = types.SimpleNamespace(
        monotonic=lambda: host_ns[0] / 1e9,
        perf_counter_ns=lambda: host_ns[0],
    )
    query_flag = [True]

    class _Stream:
        def wait_event(self, _ev: Any) -> None:
            return None

    class _Npu:
        def __init__(self) -> None:
            self.main = _Stream()
            self.blk = _Stream()

        def Event(self, enable_timing: bool = False) -> _FabricFakeEvent:
            return _FabricFakeEvent(dev_clock, query_result=lambda: query_flag[0], has_query=True)

        def Stream(self) -> _Stream:
            return self.blk

        def current_stream(self) -> _Stream:
            return self.main

    torch = types.SimpleNamespace(npu=_Npu())
    timer = ns["_new_timer"](torch)
    timer.update({"unit": lambda: None, "unit_ms": 0.05, "repeats": 50, "calibrated": True})

    # Blocker already finished on device -> query() returns True -> unqualified.
    host_begin, timed = ns["_begin"](timer, True)
    host_ns[0] += 30_000
    dev_clock.ms += 0.015
    early = ns["_finish"](timer, host_begin, timed, True, 2.5)
    assert early["blocker_completed_early"] is True
    assert early["underrun"] is True
    assert early["qualified"] is False

    # Blocker still active on device -> query() returns False and span < hold -> qualified.
    query_flag[0] = False
    host_begin, timed = ns["_begin"](timer, True)
    host_ns[0] += 30_000
    dev_clock.ms += 0.015
    ok = ns["_finish"](timer, host_begin, timed, True, 2.5)
    assert ok["blocker_completed_early"] is False
    assert ok["underrun"] is False
    assert ok["qualified"] is True


def test_a4_fabric_disqualifies_without_wait_event_and_propagates_query_timeout() -> None:
    """A4: Stream lacking wait_event fails closed; TimeoutError in event.query() propagates."""
    ns = _fabric_namespace(_small_fabric_plan(timing_modes=["stream_saturated"]))
    dev_clock = types.SimpleNamespace(ms=0.0)
    host_ns = [0]
    ns["time"] = types.SimpleNamespace(
        monotonic=lambda: host_ns[0] / 1e9,
        perf_counter_ns=lambda: host_ns[0],
    )

    class _NoWaitStream:
        pass

    class _Npu:
        def __init__(self) -> None:
            self.main = _NoWaitStream()
            self.blk = _NoWaitStream()

        def Event(self, enable_timing: bool = False) -> _FabricFakeEvent:
            return _FabricFakeEvent(dev_clock)

        def Stream(self) -> _NoWaitStream:
            return self.blk

        def current_stream(self) -> _NoWaitStream:
            return self.main

    timer = ns["_new_timer"](types.SimpleNamespace(npu=_Npu()))
    timer.update({"unit": lambda: None, "unit_ms": 0.05, "repeats": 50, "calibrated": True})
    host_begin, timed = ns["_begin"](timer, True)
    host_ns[0] += 20_000
    dev_clock.ms += 0.01
    sample = ns["_finish"](timer, host_begin, timed, True, 2.5)
    assert sample["underrun"] is True
    assert sample["qualified"] is False

    timeout_ev = _FabricFakeEvent(dev_clock, query_result=TimeoutError("event_query_timeout"), has_query=True)
    with pytest.raises(TimeoutError, match="event_query_timeout"):
        ns["_query_event"](timeout_ev)


# ---------------------------------------------------------------------------
# A5: Rendezvous failure preserves buffered fabric evidence & failure receipt
# ---------------------------------------------------------------------------


class PeerAbortedError(RuntimeError):
    """Sentinel exception matching fabric probe peer-abort classification."""


def _run_single_rank_fabric_with_rendezvous_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fault_exc: BaseException,
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    plan = _small_fabric_plan(iterations=2, timing_modes=["eager"])
    ns = _fabric_namespace(plan)
    dev_clock = types.SimpleNamespace(ms=0.0)
    state: dict[str, Any] = {"rendezvous_calls": 0, "destroy_calls": 0}

    class _FakeTensor:
        def __init__(self, count: int, dtype: Any, item: int = 1) -> None:
            self._count = int(count)
            self.dtype = dtype
            self._item = item

        def numel(self) -> int:
            return self._count

        def item(self) -> int:
            return self._item

        def all(self) -> _FakeTensor:
            return self

        def fill_(self, _v: Any) -> _FakeTensor:
            return self

    class _Stream:
        def wait_event(self, _ev: Any) -> None:
            return None

    class _Npu:
        def __init__(self) -> None:
            self._main = _Stream()
            self._blk = _Stream()

        def set_device(self, _ordinal: int) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def Event(self, enable_timing: bool = False) -> _FabricFakeEvent:
            return _FabricFakeEvent(dev_clock)

        def Stream(self) -> _Stream:
            return self._blk

        def current_stream(self) -> _Stream:
            return self._main

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.5.0"
    torch_mod.float32 = "float32"
    torch_mod.int32 = "int32"
    torch_mod.npu = _Npu()
    torch_mod.zeros = lambda count, dtype=None, device=None: _FakeTensor(count, dtype, item=0)
    torch_mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(len(vals), dtype, item=vals[0])
    torch_mod.add = lambda a, b, out=None: (dev_clock.__setattr__("ms", dev_clock.ms + 0.05), out)[1]
    torch_mod.isfinite = lambda _t: _FakeTensor(1, "bool", item=1)

    torch_npu_mod = types.ModuleType("torch_npu")
    torch_npu_mod.__version__ = "2.5.0"
    torch_npu_mod.npu_get_clock_rate = lambda: 1.65e9

    dist_mod = types.ModuleType("torch.distributed")
    dist_mod.ReduceOp = types.SimpleNamespace(MIN="MIN", MAX="MAX")
    dist_mod.group = types.SimpleNamespace(WORLD=object())
    dist_mod.init_process_group = lambda **_kw: None
    dist_mod.new_group = lambda ranks, **_kw: tuple(ranks)

    def _destroy() -> None:
        state["destroy_calls"] += 1

    def _all_reduce(buf: Any, op: Any = None, group: Any = None) -> None:
        if op == "MIN":
            return None
        if op == "MAX":
            return None
        # Rendezvous uses 1-element int32 tensor with op=None.
        if buf.dtype == "int32" and buf.numel() == 1:
            state["rendezvous_calls"] += 1
            if state["rendezvous_calls"] == 2:
                raise fault_exc
            return None
        dev_clock.ms += 0.012
        return None

    dist_mod.destroy_process_group = _destroy
    dist_mod.all_reduce = _all_reduce
    torch_mod.distributed = dist_mod

    saved = {k: sys.modules.get(k) for k in ("torch", "torch_npu", "torch.distributed")}
    sys.modules.update({"torch": torch_mod, "torch_npu": torch_npu_mod, "torch.distributed": dist_mod})
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    tmp_path.mkdir(parents=True, exist_ok=True)
    out_prefix = tmp_path / "fab"
    abort_path = tmp_path / "abort.json"
    try:
        code = ns["main"](["--output", str(out_prefix), "--abort-file", str(abort_path), "--run-id", "run-a5"])
    finally:
        for k, mod in saved.items():
            if mod is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod

    rank_file, = sorted(tmp_path.glob(f"{out_prefix.name}.rank0.*.jsonl"))
    assert not out_prefix.with_name(f"{out_prefix.name}.rank0.jsonl").exists()
    rows = [json.loads(line) for line in rank_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    state["abort_written"] = abort_path.exists()
    state["abort_record"] = (
        json.loads(abort_path.read_text(encoding="utf-8").strip())
        if abort_path.exists()
        else None
    )
    return code, rows, state


def test_a5_fabric_rendezvous_runtime_error_flushes_buffered_rows_and_emits_collective_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A5: HCCL RuntimeError in repeat-1 rendezvous emits collective_failed and writes repeat-0 evidence."""
    code, rows, state = _run_single_rank_fabric_with_rendezvous_fault(
        tmp_path, monkeypatch, fault_exc=RuntimeError("HCCL rendezvous sync error")
    )
    assert code == 2
    assert state["rendezvous_calls"] == 2
    assert state["destroy_calls"] == 0
    assert state["abort_written"] is True
    assert state["abort_record"]["kind"] == "abort"
    assert state["abort_record"]["step"] == "timed_rendezvous"

    failed_rows = [r for r in rows if r.get("kind") == "failed"]
    assert len(failed_rows) == 1
    assert failed_rows[0]["status"] == "collective_failed"
    assert failed_rows[0]["stage"] == "timed_rendezvous"
    assert "HCCL rendezvous sync error" in failed_rows[0]["error"]

    sample_rows = [r for r in rows if r.get("record_type") == "observation"]
    assert len(sample_rows) == 1
    assert sample_rows[0]["repeat_index"] == 0
    assert sample_rows[0]["collective_rendezvous"] == "same_stream_all_reduce"
    assert sample_rows[0]["validated"] is False
    assert sample_rows[0]["qualified"] is False
    assert sample_rows[0]["status"] == "step_failed"
    assert sample_rows[0]["disqualified_reason"] == "group_faulted"


def test_a5_fabric_rendezvous_peer_aborted_and_timeout_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A5: PeerAbortedError emits peer_aborted + buffered rows; TimeoutError propagates untouched."""
    code, rows, state = _run_single_rank_fabric_with_rendezvous_fault(
        tmp_path / "peer", monkeypatch, fault_exc=PeerAbortedError("peer aborted during sync")
    )
    assert code == 2
    assert state["destroy_calls"] == 0
    failed_rows = [r for r in rows if r.get("kind") == "failed"]
    assert len(failed_rows) == 1
    assert failed_rows[0]["status"] == "peer_aborted"
    assert failed_rows[0]["stage"] == "timed_rendezvous"
    sample_rows = [r for r in rows if r.get("record_type") == "observation"]
    assert len(sample_rows) == 1
    assert sample_rows[0]["validated"] is False
    assert sample_rows[0]["disqualified_reason"] == "group_faulted"

    with pytest.raises(TimeoutError, match="hccl_rendezvous_timeout"):
        _run_single_rank_fabric_with_rendezvous_fault(
            tmp_path / "timeout", monkeypatch, fault_exc=TimeoutError("hccl_rendezvous_timeout")
        )


# ---------------------------------------------------------------------------
# A17-timing: Normalized v1 resident_hbm_bytes preserved alongside canonical_key
# ---------------------------------------------------------------------------


def test_a17_normalized_v1_preserves_declared_resident_hbm_bytes_under_canonical_key() -> None:
    """A17: Normalized v1 logits case retains 194 MiB resident footprint even with canonical_key."""
    node = {"node_id": "logits", "dtype": "bf16", "shape": {"m": 8, "n": 18992, "k": 5120}}
    normalized_v1 = {
        "case_id": "qwen.logits.norm",
        "dtype": "bf16",
        "hbm_bytes": 194 * MIB,
        "resident_hbm_bytes": 194 * MIB,
        "canonical_key": {"bench_builder": "matmul", "sig_version": 2},
        "nodes": [node],
    }
    # Raw operand total is (8*5120 + 5120*18992 + 8*18992) * 2 = 194,863,872 B (~185.84 MiB).
    assert timing.estimate_working_set_bytes(normalized_v1) == 194 * MIB
    assert timing.case_over_budget(normalized_v1, {"cap_bytes": 190 * MIB}) is True
    assert timing.case_over_budget(normalized_v1, {"cap_bytes": 200 * MIB}) is False

    # Raw traffic has no declared resident footprint until v1 plan normalization.
    raw_v1 = {"case_id": "qwen.logits", "dtype": "bf16", "hbm_bytes": 194 * MIB, "nodes": [node]}
    assert timing.estimate_working_set_bytes(raw_v1) == 194_863_872

    # V2 traffic counters (work_bytes / hbm_bytes / physical_work.hbm_bytes without resident_hbm_bytes)
    # remain strictly excluded from resident admission.
    v2_traffic = {
        "builder": "matmul",
        "dtype": "bf16",
        "work_bytes": 60 * GIB,
        "hbm_bytes": 60 * GIB,
        "physical_work": {"hbm_bytes": 60 * GIB},
        "canonical_key": {"bench_builder": "matmul", "sig_version": 2},
        "shape": {"m": 128, "n": 128, "k": 128},
    }
    assert timing.estimate_working_set_bytes(v2_traffic) < 1 * MIB
    assert timing.case_over_budget(v2_traffic, {"cap_bytes": 8 * GIB}) is False


# ---------------------------------------------------------------------------
# A19: Measured zero free HBM refuses instead of falling back to 8 GiB default
# ---------------------------------------------------------------------------


def test_a19_measured_zero_free_hbm_stays_zero_and_refuses_under_cpu_smoke() -> None:
    """A19: mem_get_info() == (0, 64 GiB) must take the exhausted-budget path, never 8 GiB default."""
    zero_npu = types.SimpleNamespace(
        set_device=lambda _o: None,
        synchronize=lambda: None,
        mem_get_info=lambda: (0, 64 * GIB),
    )
    zero_torch = FakeTorch(events=False, free=0)
    zero_torch.npu = zero_npu

    mem = abi.measure_memory(zero_npu, 0, torch=zero_torch)
    assert mem["measured"] is True
    assert mem["free_bytes"] == 0
    assert mem["total_bytes"] == 64 * GIB

    dict_npu = types.SimpleNamespace(mem_get_info=lambda: {"free": 0, "total": 64 * GIB})
    dict_mem = abi.measure_memory(dict_npu, 0)
    assert dict_mem["measured"] is True
    assert dict_mem["free_bytes"] == 0

    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(0, total_bytes=64 * GIB, allow_default=True)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(0, allow_default=True)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_unknown"):
        abi.vram_budget(None, total_bytes=64 * GIB, allow_default=True)

    # Absent device metrics still allow the no-device default under allow_default=True.
    no_dev = abi.vram_budget(None, total_bytes=None, allow_default=True)
    assert no_dev["measured"] is False
    assert no_dev["cap_bytes"] == abi.S0_VRAM_DEFAULT_CAP_BYTES

    # Exact Astra counterexample: bound 64 GiB device returning (0, 64 GiB) under allow_cpu_smoke=True.
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        timing.admit_context(
            torch=zero_torch,
            torch_npu=zero_npu,
            environ={timing_env(): "0"},
            l2_bytes=96 * MIB,
            allocate=False,
            lock=False,
            allow_cpu_smoke=True,
        )

    # Explicit free_bytes=0 override also refuses under allow_cpu_smoke=True.
    no_mem_npu = types.SimpleNamespace(set_device=lambda _o: None, synchronize=lambda: None)
    no_mem_torch = FakeTorch(events=False)
    no_mem_torch.npu = no_mem_npu
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        timing.admit_context(
            torch=no_mem_torch,
            torch_npu=no_mem_npu,
            environ={timing_env(): "0"},
            l2_bytes=96 * MIB,
            free_bytes=0,
            allocate=False,
            lock=False,
            allow_cpu_smoke=True,
        )

    # build_abi_receipt records honest exhausted refusal rather than unknown.
    receipt = abi.build_abi_receipt(
        environ={abi.LOCAL_RANK_ENV: "0"},
        torch=zero_torch,
        torch_npu=zero_npu,
        namespaces={"npu": None, "torch_npu": None, "fla_npu": None, "cann_ops_transformer": None},
    )
    assert receipt["device_facts"]["memory"]["measured"] is True
    assert receipt["device_facts"]["memory"]["free_bytes"] == 0
    assert receipt["device_facts"]["budget"] is None
    assert "bench_vram_budget_exhausted" in receipt["device_facts"]["budget_refusal"]


# ---------------------------------------------------------------------------
# A20-timing: Honest hot_control omission (no rotating fallback)
# ---------------------------------------------------------------------------


def test_a20_protocol_omits_hot_control_when_hot_enqueue_absent_or_disallowed() -> None:
    """A20: Never run rotating enqueue as hot_control; omit hot_control when unavailable/disallowed."""
    torch = FakeTorch()
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(torch), warmups=1, trials=1, repeats=3)
    # Single-slot fallback geometry from Astra A20: L2=128 MiB, slot=320 MiB, cap=600 MiB.
    ring_plan = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    assert ring_plan["single_slot_fallback"] is True
    ring = ColdRing(torch, ring_plan, ordinal=0).allocate()

    # (1) hot_enqueue omitted -> no fallback to enqueue, no hot_control emitted.
    cold_calls = [0]

    def cold_enqueue() -> None:
        cold_calls[0] += 1
        torch.clock.ms += 0.08

    payload_none = protocol.run(
        cold_enqueue,
        case_id="a20_no_hot",
        cold_ring=ring,
        hot_enqueue=None,
    )
    assert "cold_ring" in payload_none
    assert "hot_control" not in payload_none
    # 1 warmup + 1 probe + 3 repeats = 5 calls (0 hot_control calls!).
    assert cold_calls[0] == 5

    # (2) hot_enqueue supplied, but hot_control_allowed returns False -> skipped & omitted.
    hot_calls = [0]

    def hot_enqueue() -> None:
        hot_calls[0] += 1
        torch.clock.ms += 0.05

    payload_denied = protocol.run(
        cold_enqueue,
        case_id="a20_denied_hot",
        cold_ring=ring,
        hot_enqueue=hot_enqueue,
        hot_control_allowed=lambda: False,
    )
    assert "cold_ring" in payload_denied
    assert "hot_control" not in payload_denied
    assert hot_calls[0] == 0

    # (3) hot_control_allowed flips False during the cold run -> re-checked before _hot_control!
    allow_state = [True]

    def cold_that_exhausts_budget() -> None:
        allow_state[0] = False
        torch.clock.ms += 0.08

    payload_flipped = protocol.run(
        cold_that_exhausts_budget,
        case_id="a20_flipped_hot",
        cold_ring=ring,
        hot_enqueue=hot_enqueue,
        hot_control_allowed=lambda: allow_state[0],
    )
    assert "hot_control" not in payload_flipped
    assert hot_calls[0] == 0

    # (4) hot_enqueue supplied and hot_control_allowed returns True -> hot_control runs normally.
    payload_ok = protocol.run(
        cold_enqueue,
        case_id="a20_allowed_hot",
        cold_ring=ring,
        hot_enqueue=hot_enqueue,
        hot_control_allowed=lambda: True,
    )
    assert hot_calls[0] == protocol.repeats
    assert payload_ok["hot_control"]["kind"] == "hot_control"
    assert payload_ok["hot_control"]["offset_bytes"] == 0
    assert len(payload_ok["hot_control"]["repeats_us"]) == protocol.repeats


# ---------------------------------------------------------------------------
# Bucket B: Clean forwarding without __dict__ probes & no FakeNpu class mutation
# ---------------------------------------------------------------------------


def test_b1_protocol_forwards_rendezvous_when_timer_measure_is_wrapped() -> None:
    """B1: Wrapped protocol.timer.measure still receives rendezvous (no __dict__ drop)."""
    torch = FakeTorch()
    runtime = timing.TorchTimingRuntime(torch)
    protocol = timing.MeasurementProtocol(runtime, warmups=1, trials=1, repeats=2)
    blocker = timing.StreamBlocker().calibrate(0.05)

    seen_rendezvous: list[bool] = []
    real_measure = protocol.timer.measure

    def wrapped_measure(enqueue: Any, **kwargs: Any) -> dict[str, Any]:
        seen_rendezvous.append(callable(kwargs.get("rendezvous")))
        return real_measure(enqueue, **kwargs)

    # Assigning on the instance puts "measure" in protocol.timer.__dict__.
    protocol.timer.measure = wrapped_measure  # type: ignore[method-assign]
    assert "measure" in protocol.timer.__dict__

    rdzv_calls = [0]

    def rdzv() -> None:
        rdzv_calls[0] += 1

    payload = protocol.run(
        lambda: torch.clock.__setattr__("ms", torch.clock.ms + 0.02),
        case_id="b1_wrapped_measure",
        kind="collective",
        nbytes=timing.SMALL_COLLECTIVE_BYTES,
        blocker=lambda: None,
        blocker_receipt=blocker.receipt(),
        probe_reduce=lambda v: v,
        collective_rendezvous=rdzv,
        world_size=2,
    )
    assert payload["collective_rendezvous"] == timing.COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    # 1 probe + 2 eager + 2 stream_saturated = 5 calls, every one forwarded rendezvous.
    assert rdzv_calls[0] == 5
    assert seen_rendezvous == [True] * 5


def test_b2_memory_budget_test_does_not_mutate_shared_fake_npu_class() -> None:
    """B2: Running test_c3_c5_dynamic_hbm_budget_and_no_device_safe_default leaves FakeNpu intact."""
    assert hasattr(FakeNpu, "mem_get_info")
    test_c3_c5_dynamic_hbm_budget_and_no_device_safe_default()
    assert hasattr(FakeNpu, "mem_get_info")
    fresh = FakeTorch()
    assert fresh.npu.mem_get_info() == (24 * GIB, 64 * GIB)
