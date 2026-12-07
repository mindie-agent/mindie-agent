# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real fabric timing, abort receipts, and ABI residency contracts."""

from __future__ import annotations

import errno
import json
import socket
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.profiler.bench import abi, campaign_runner, subgraph_runtime, timing
from mindie_agent.profiler.bench import fabric_probe as probe
from mindie_agent.profiler.bench.timing_ring import ColdRing, cold_ring_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    admit_live_npu_context,
    require_live_npu,
    seal_raw_bench_plan,
)

MIB = 1024 * 1024
GIB = 1024 * MIB


@pytest.fixture(autouse=True)
def _torch_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))


def _fabric_namespace(plan: dict[str, Any]) -> dict[str, Any]:
    script = probe.emit_fabric_probe_script(plan)["script"]
    namespace: dict[str, Any] = {"__name__": "fabric_probe_w2_test"}
    exec(compile(script, "<probe-w2>", "exec"), namespace)
    return namespace


def _small_fabric_plan(*, local=False, iterations=2, timing_modes=("eager",)):
    return probe.build_fabric_probe_plan(
        world_size=1 if local else 2,
        ranks_per_node=1 if local else 2,
        sizes=[4096],
        ops=[probe.LOCAL_COPY] if local else ["all_reduce"],
        warmup=0,
        iterations=iterations,
        timing_modes=list(timing_modes),
        allowed_phy_ids=[5] if local else (),
    )


@pytest.fixture
def live_fabric_timer():
    torch, _ = require_live_npu()
    ns = _fabric_namespace(_small_fabric_plan(timing_modes=("stream_saturated",)))
    timer = ns["_new_timer"](torch)
    warmup = torch.zeros(262144, dtype=torch.float32, device="npu")
    with torch.npu.stream(timer["blocker_stream"]):
        for _ in range(3):
            torch.add(warmup, warmup, out=warmup)
    torch.npu.synchronize()
    ns["_calibrate_blocker"](torch, timer)
    tensor = torch.ones(1024, device="npu")
    torch.npu.synchronize()
    assert timer["mode"] == "device_event"
    assert timer["calibrated"] is True, ns["_blocker_receipt"](timer)
    assert timer["repeats"] > 0
    return ns, timer, tensor


@pytest.mark.live_npu
def test_a4_fabric_disqualifies_blocker_expired_by_host_deschedule_before_host_begin(live_fabric_timer):
    ns, timer, tensor = live_fabric_timer
    hold = ns["_blocker_receipt"](timer)["estimated_ms"]
    host_begin, timed = ns["_begin"](timer, True, rendezvous=lambda: time.sleep(0.008))
    assert timed is True
    tensor.add_(1)
    sample = ns["_finish"](timer, host_begin, timed, True, hold)
    assert sample["timing_mode"] == "stream_saturated"
    assert 0 < sample["enqueue_us"] < 1000
    assert sample["blocker_arm_us"] >= 8000
    assert sample["blocked_enqueue_us"] > hold * 1000
    assert sample["underrun"] is True
    assert sample["qualified"] is False


@pytest.mark.live_npu
def test_a4_fabric_disqualifies_when_blocker_event_query_reports_completed_early(live_fabric_timer):
    ns, timer, tensor = live_fabric_timer
    # Widen the wall threshold so only completion of the real event can fail qualification.
    host_begin, timed = ns["_begin"](timer, True)
    timer["blocker_done"].synchronize()
    tensor.add_(1)
    early = ns["_finish"](timer, host_begin, timed, True, 100)
    assert early["blocked_enqueue_us"] < 90_000
    assert early["blocker_completed_early"] is True
    assert early["underrun"] is True
    assert early["qualified"] is False

    host_begin, timed = ns["_begin"](timer, True)
    tensor.add_(1)
    ok = ns["_finish"](timer, host_begin, timed, True, 100)
    assert ok["blocker_completed_early"] is False
    assert ok["underrun"] is False
    assert ok["qualified"] is True


@pytest.mark.live_npu
def test_a4_fabric_disqualifies_without_wait_event_and_propagates_query_timeout(live_fabric_timer):
    ns, calibrated_timer, tensor = live_fabric_timer
    timer = ns["_new_timer"](calibrated_timer["torch"])
    host_begin, timed = ns["_begin"](timer, True)
    assert timed is True
    tensor.add_(1)
    sample = ns["_finish"](timer, host_begin, timed, True, 2.5)
    assert timer["_blocker_ran"] is False
    assert timer["_blocker_blocked"] is False
    assert sample["underrun"] is True
    assert sample["qualified"] is False
    assert ns["_query_event"](None) is None

    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(0.05)
        with pytest.raises(TimeoutError, match="timed out"):
            ns["_begin"](timer, False, rendezvous=lambda: reader.recv(1))


def test_fabric_placement_and_standalone_dry_run(tmp_path: Path):
    plan = _small_fabric_plan()
    assert plan["world_size"] == plan["ranks_per_node"] == 2
    assert plan["tiers"][0]["ranks"] == [0, 1]
    assert plan["admitted"][0]["bytes"] == 4096
    ns = _fabric_namespace(plan)
    output = tmp_path / "fabric.json"
    assert ns["main"](["--dry-run", "--output", str(output)]) == 0
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt == {"schema": plan["schema"], "status": "dry_run", "plan_id": plan["plan_id"],
                       "world_size": 2, "case_count": 2}
    wire = campaign_runner.normalize_plan(seal_raw_bench_plan(ns["BENCH_PLAN_V2"]))
    assert len(wire["cases"]) == 2
    for case in wire["cases"]:
        key = case["canonical_key"]
        assert key["ordered_rank_placement"] == [0, 1]
        assert key["canonical_shapes"]["bytes"] == 4096
        assert case["nodes"][0]["group_ranks"] == [0, 1]


@pytest.mark.live_npu
def test_a5_fabric_rendezvous_runtime_error_flushes_buffered_rows_and_emits_collective_failed(
    tmp_path: Path, monkeypatch,
):
    require_live_npu()
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    ns = _fabric_namespace(_small_fabric_plan(local=True, iterations=1))
    output = tmp_path / "fabric"
    abort = tmp_path / "abort.json"
    rc = ns["main"](["--output", str(output), "--abort-file", str(abort), "--run-id", "a5-local"])
    assert rc == 0
    assert not abort.exists()
    assert not output.with_suffix(".rank0.jsonl").exists()
    rank_file, = tmp_path.glob("fabric.rank0.*.jsonl")
    header, sample = (json.loads(line) for line in rank_file.read_text().splitlines())
    assert header["rank"] == 0
    assert header["run_id"] == "a5-local"
    assert header["timer"]["mode"] == "device_event"
    assert sample["validated"] is True
    assert sample["qualified"] is True
    assert sample["op"] == probe.LOCAL_COPY
    assert sample["repeat_index"] == 0
    assert sample["device_completion_us"] > 0

    # A refused loopback connection supplies a real rendezvous error to the
    # same abort and observation writers used by the standalone probe.
    with socket.socket() as server, socket.socket() as client:
        server.bind(("127.0.0.1", 0))
        with pytest.raises(ConnectionRefusedError) as failure:
            client.connect(server.getsockname())
    assert failure.value.errno == errno.ECONNREFUSED
    ns["_signal_abort"](None, 0, "timed_rendezvous", failure.value)
    assert ns["_abort_signaled"]() is True
    abort_record = json.loads(abort.read_text(encoding="utf-8"))
    assert abort_record == {"kind": "abort", "rank": 0, "step": "timed_rendezvous",
                            "error": str(failure.value)}
    ns["_report"](None, str(rank_file), "failed", {"tier": sample["tier"], "op": sample["op"]},
                  sample["bytes"], status="collective_failed", stage="timed_rendezvous",
                  error=str(failure.value))
    downgraded, = ns["_disqualify"]([sample], "step_failed", "group_faulted")
    ns["_write"](None, downgraded, str(rank_file))
    _, original, failed, retained = (json.loads(line) for line in rank_file.read_text().splitlines())
    assert original["qualified"] is True
    assert failed["kind"] == "failed"
    assert failed["status"] == "collective_failed"
    assert failed["stage"] == abort_record["step"]
    assert failed["error"] == abort_record["error"]
    assert retained["repeat_index"] == original["repeat_index"]
    assert retained["sample_id"] == original["sample_id"]
    assert retained["device_completion_us"] == original["device_completion_us"]
    assert retained["status"] == "step_failed"
    assert retained["disqualified_reason"] == "group_faulted"
    assert retained["qualified"] is False
    assert retained["validated"] is False


def test_a5_fabric_rendezvous_peer_aborted_and_timeout_contracts(tmp_path: Path):
    ns = _fabric_namespace(_small_fabric_plan())
    abort = tmp_path / "peer.json"
    ns["ABORT_FILE"] = str(abort)
    ns["_register_group"](None)
    try:
        assert ns["_abort_signaled"]() is False
        ns["_signal_abort"](None, 1, "timed_rendezvous", "peer closed its rendezvous")
        assert ns["_PEER_ABORTED"].wait(0.5) is True
        assert ns["_abort_signaled"]() is True
        assert ns["_continue_decision"](None, None, None, True, 1, time.monotonic() + 1) == 0
        record = json.loads(abort.read_text())
        assert record["rank"] == 1
        assert record["step"] == "timed_rendezvous"
        assert record["kind"] == "abort"
    finally:
        ns["_stop_abort_watcher"]()
    assert ns["_ABORT_STATE"]["thread"].is_alive() is False

    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(0.05)
        with pytest.raises(TimeoutError, match="timed out"):
            ns["_cleanup_call"](lambda: reader.recv(1))
        writer.sendall(b"x")
        assert reader.recv(1) == b"x"


def test_a17_normalized_v1_preserves_declared_resident_hbm_bytes_under_canonical_key() -> None:
    """A17: Normalized v1 logits case retains 194 MiB resident footprint even with canonical_key."""
    node = {"node_id": "logits", "kind": "operator", "builder": "matmul", "dtype": "bf16",
            "shape": {"m": 8, "n": 18992, "k": 5120}}
    raw_v1 = {"case_id": "qwen.logits", "dtype": "bf16", "hbm_bytes": 194 * MIB,
              "nodes": [node], "timed_boundary": {"include": ["logits"]}}
    plan = seal_raw_bench_plan({
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "stage": "s0_local",
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "world_size": 1,
        "execution_modes": ["eager"],
        "cases": [raw_v1],
    })
    normalized_v1, = campaign_runner.normalize_plan(plan)["cases"]
    assert normalized_v1["resident_hbm_bytes"] == 194 * MIB
    assert normalized_v1["canonical_key"]["bench_builder"] == "matmul"
    assert timing.estimate_working_set_bytes(normalized_v1) == 194 * MIB
    assert timing.case_over_budget(normalized_v1, {"cap_bytes": 190 * MIB}) is True
    assert timing.case_over_budget(normalized_v1, {"cap_bytes": 200 * MIB}) is False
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


def test_a19_measured_zero_free_hbm_stays_zero_and_refuses_under_cpu_smoke():
    missing = abi.measure_memory(None, 0)
    assert missing == {"measured": False, "free_bytes": None, "total_bytes": None,
                       "missing": ["mem_get_info"]}
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(0, total_bytes=64 * GIB, allow_default=True)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(0, allow_default=True)
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_unknown"):
        abi.vram_budget(None, total_bytes=64 * GIB, allow_default=True)
    default = abi.vram_budget(None, allow_default=True)
    assert default["measured"] is False
    assert default["cap_bytes"] == abi.S0_VRAM_DEFAULT_CAP_BYTES


@pytest.mark.live_npu
def test_zero_hbm_override_refuses_and_live_abi_reports_real_device():
    torch, torch_npu = require_live_npu()
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        admit_live_npu_context(l2_bytes=None, free_bytes=0, allocate=False, allow_cpu_smoke=True)
    receipt = abi.build_abi_receipt(
        environ={abi.LOCAL_RANK_ENV: "0", abi.VISIBLE_DEVICES_ENV: "5"},
        torch=torch, torch_npu=torch_npu, namespaces={"npu": torch.ops.npu},
    )
    facts = receipt["device_facts"]
    assert facts["memory"]["measured"] is True
    assert facts["memory"]["free_bytes"] > 0
    assert facts["memory"]["total_bytes"] >= facts["memory"]["free_bytes"]
    assert facts["budget"]["cap_bytes"] < facts["memory"]["free_bytes"]
    assert facts["budget"]["measured"] is True


@pytest.mark.live_npu
def test_a20_protocol_omits_hot_control_when_hot_enqueue_absent_or_disallowed():
    torch, _ = require_live_npu()
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(torch), warmups=1, trials=1, repeats=3)
    ring_plan = cold_ring_plan(MIB, slot_bytes=2560 * 1024, cap_bytes=4800 * 1024)
    assert ring_plan["single_slot_fallback"] is True
    ring = ColdRing(torch, ring_plan, ordinal=0).allocate()
    cold_calls = 0
    hot_calls = 0

    def cold_enqueue():
        nonlocal cold_calls
        cold_calls += 1
        ring.slice_bytes(512)[0].zero_()

    def hot_enqueue():
        nonlocal hot_calls
        hot_calls += 1
        ring.slice_bytes(512, hot=True)[0].zero_()

    try:
        run = {"cold_ring": ring, "timing_modes": ["eager"]}
        absent = protocol.run(cold_enqueue, case_id="a20_no_hot", **run)
        assert "cold_ring" in absent
        assert "hot_control" not in absent
        assert cold_calls == 4
        denied = protocol.run(cold_enqueue, case_id="a20_denied_hot", hot_enqueue=hot_enqueue,
                              hot_control_allowed=lambda: False, **run)
        assert "cold_ring" in denied
        assert "hot_control" not in denied
        assert hot_calls == 0

        allow_state = True

        def cold_with_budget_change():
            nonlocal allow_state
            cold_enqueue()
            allow_state = False

        flipped = protocol.run(cold_with_budget_change, case_id="a20_flipped_hot", hot_enqueue=hot_enqueue,
                               hot_control_allowed=lambda: allow_state, **run)
        assert "hot_control" not in flipped
        assert hot_calls == 0
        assert ring.receipt()["hot_calls"] == 0
        allowed = protocol.run(cold_enqueue, case_id="a20_allowed_hot", hot_enqueue=hot_enqueue,
                               hot_control_allowed=lambda: True, **run)
        assert hot_calls == protocol.repeats
        assert allowed["hot_control"]["kind"] == "hot_control"
        assert allowed["hot_control"]["offset_bytes"] == 0
        assert len(allowed["hot_control"]["repeats_us"]) == protocol.repeats
    finally:
        ring.close()


@pytest.mark.live_npu
def test_b1_protocol_forwards_rendezvous_when_timer_measure_is_wrapped():
    torch, _ = require_live_npu()
    dist = torch.distributed
    dist.init_process_group("hccl", store=dist.HashStore(), rank=0, world_size=1, timeout=timedelta(seconds=3))
    try:
        assert dist.get_backend() == "hccl"
        assert dist.get_world_size() == 1
        runtime = subgraph_runtime.TorchJointRuntime(torch)
        runtime.dist = dist
        runtime.initialized = True
        executor = subgraph_runtime.OperatorExecutor(torch, {"device": {"ordinal": 0}})
        rendezvous = subgraph_runtime._make_collective_rendezvous(runtime, executor, group=dist.group.WORLD)
        reducer = subgraph_runtime._make_probe_reducer(runtime, executor, group=dist.group.WORLD)
        assert callable(rendezvous)
        assert reducer(0.0) == 0.0
        assert reducer(123.0) == 123.0

        tensor = torch.ones(1024, device="npu")
        calls = 0

        def sync():
            nonlocal calls
            rendezvous()
            calls += 1

        device = timing.TorchTimingRuntime(torch)
        protocol = timing.MeasurementProtocol(device, warmups=1, trials=1, repeats=2)
        unit = timing.make_blocker_unit_op(torch, 0, size=4096)
        blocker = timing.calibrate_blocker(device, unit)
        adapter = campaign_runner._ProtocolAdapter(protocol, world_size=2)
        payload = adapter.run(
            lambda: dist.all_reduce(tensor), case_id="b1-real-rendezvous", kind="collective",
            nbytes=timing.SMALL_COLLECTIVE_BYTES, blocker=blocker.build_arm(unit),
            blocker_receipt=blocker.receipt(), probe_reduce=reducer, collective_rendezvous=sync,
        )
        assert payload["collective_rendezvous"] == timing.COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        assert calls == 5
        assert payload["spmd_lockstep"] is True
        assert set(payload["modes"]) == {"eager", "stream_saturated"}
        assert torch.equal(tensor, torch.ones_like(tensor))
    finally:
        dist.destroy_process_group()
        assert dist.is_initialized() is False


def test_b2_memory_budget_test_does_not_mutate_shared_fake_npu_class():
    missing = abi.measure_memory(None, 0)
    fallback = abi.vram_budget(missing["free_bytes"], allow_default=True)
    real = abi.vram_budget(20 * GIB, total_bytes=64 * GIB)
    assert missing == abi.measure_memory(None, 0)
    assert fallback["cap_bytes"] == abi.S0_VRAM_DEFAULT_CAP_BYTES
    assert fallback["measured"] is False
    assert real["measured"] is True
    assert real["cap_bytes"] == 16 * GIB
    assert abi.vram_budget(None, allow_default=True) == fallback
