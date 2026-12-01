# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C regression tests for bench memory ledger, dynamic HBM budget, and traffic decoupling.

[Role]
  Verify C1 (O(N) segmented ColdRing.slice_hot ledger and arena hygiene across
  multi-node aclgraph subgraphs), C2 (post-run valid silicon measurements never
  discarded as over_budget), C3/C5 (dynamic free-HBM budget formula, no-device
  safe default, and slots=1 + explicit L2 flush fallback), and C4 (resident
  working set strictly decoupled from HBM traffic counters).

[Invariants]
  * Pure CPU (DEV-ZERO-CTX); zero torch_npu imports or live NPU allocations.
  * Every test writes only inside pytest tmp_path.

[Timeouts & Locks]
  Deterministic in-memory tests (<2s total).

[Side-Effect Policy]
  Writes only under pytest tmp_path.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from tests.profiler.test_bench_campaign_spine import _CampaignProtocol, _make_v2_case, _make_v2_plan
from tests.profiler.test_bench_operators import FakeBackend
from tests.profiler.test_bench_timing_protocol import FakeTorch, timing_env

from mindie_agent.profiler.bench import abi, campaign_runner, env_fingerprint, subgraph_runtime, timing
from mindie_agent.profiler.bench.timing_ring import ColdRing, cold_ring_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError

MIB = 1024 * 1024
GIB = 1024 * MIB


def test_c1_cold_ring_slice_hot_multi_node_arena_is_linear_not_quadratic() -> None:
    """C1: 16-node bump _hot_arena stays O(N) in both real allocations and _byte_ledger."""
    backend = FakeBackend()
    ring_plan = cold_ring_plan(96 * MIB)  # 288 MiB cold ring, 8 MiB slot stride
    ring = ColdRing(backend.torch, ring_plan, ordinal=0).allocate()
    ring_base = ring.allocated_bytes
    assert ring_base == 288 * MIB

    ledger: dict[str, Any] = {"persistent_bytes": ring_base, "peak_bytes": ring_base}
    cap_bytes = 4 * GIB  # Easily fits 288 MiB + 16 * 128 MiB = 2.34 GiB; O(N^2) would be 17.4 GiB!
    chunk = 128 * MIB
    views = []
    for idx in range(16):
        sliced, receipt = ring.slice_hot(
            chunk,
            offset_bytes=idx * chunk,
            reserve_bytes=chunk,
            ledger=ledger,
            cap_bytes=cap_bytes,
        )
        views.append((sliced, receipt))
        assert receipt["offset_bytes"] == idx * chunk
        assert receipt["slice_bytes"] == chunk

    expected_total = ring_base + 16 * chunk
    assert ledger["persistent_bytes"] == expected_total
    assert ledger["peak_bytes"] == expected_total
    assert expected_total < cap_bytes
    # Every view points to a distinct storage address / offset and valid size.
    assert len({v.addr for v, _ in views}) == 16

    # Between cases, release_hot() drops oversized chunk and resets base offset to 0.
    assert ring.release_hot() is True
    assert ring.allocated_bytes == ring_base
    assert ring._hot_base_offset == 0

    # Small <= slot_stride buffer is retained and reused at offset 0 after reset.
    small_ledger = {"persistent_bytes": ring_base, "peak_bytes": ring_base}
    s0, r0 = ring.slice_hot(2 * MIB, offset_bytes=0, ledger=small_ledger, cap_bytes=cap_bytes)
    assert r0["offset_bytes"] == 0
    assert ring.release_hot() is False  # Retained (8 MiB <= 8 MiB)
    assert ring._hot_base_offset == 0
    s1, r1 = ring.slice_hot(2 * MIB, offset_bytes=0, ledger=small_ledger, cap_bytes=cap_bytes)
    assert s1.addr == s0.addr and r1["offset_bytes"] == 0
    assert small_ledger["persistent_bytes"] == ring_base + ring_plan["slot_stride_bytes"]


def test_c1_executor_resets_invocation_bytes_per_node_on_hot_subgraph() -> None:
    """C1: A large node's invocation_bytes must not inflate trailing small nodes' hot chunks."""
    backend = FakeBackend()
    ring_plan = cold_ring_plan(96 * MIB)
    ring = ColdRing(backend.torch, ring_plan, ordinal=0).allocate()
    ctx = backend.context(
        ring=ring,
        ring_plan=ring_plan,
        budget={"cap_bytes": 2 * GIB},
        _actual_shape={},
    )
    executor = subgraph_runtime.OperatorExecutor(backend.torch, ctx)
    executor.reset()

    big_node = {
        "node_id": "n0_big",
        "kind": "operator",
        "builder": "matmul",
        "dtype": "bf16",
        "shape": {"m": 4096, "n": 4096, "k": 4096},
    }
    small_nodes = [
        {
            "node_id": f"n{i}_small",
            "kind": "operator",
            "builder": "rms_norm",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 1024},
        }
        for i in range(1, 9)
    ]

    executor.build(big_node, hot=True)
    peak_after_big = ctx["_byte_ledger"]["peak_bytes"]
    for node in small_nodes:
        executor.build(node, hot=True)
    peak_after_small = ctx["_byte_ledger"]["peak_bytes"]

    # 8 small rms_norm nodes (128 KiB each) must fit inside at most one 8 MiB stride chunk,
    # NOT re-allocate 8x the big matmul's working set!
    assert peak_after_small - peak_after_big <= 2 * ring_plan["slot_stride_bytes"]


def test_c2_completed_measurement_not_discarded_when_peak_exceeds_advisory_cap(tmp_path) -> None:
    """C2: Valid post-run silicon timing stays status='ok' with honest peak metadata."""
    backend = FakeBackend()
    # Simulate device reporting 14 GiB peak while advisory budget cap is 8 GiB.
    peak_14g = 14 * GIB
    cap_8g = 8 * GIB
    fake_npu = SimpleNamespace(
        max_memory_allocated=lambda _ord=0: peak_14g,
        reset_peak_memory_stats=lambda _ord=0: None,
        empty_cache=lambda: None,
    )
    ctx = backend.context(
        torch_npu=fake_npu,
        budget={"cap_bytes": cap_8g},
    )
    case = _make_v2_case(acq="acq-c2", builder="rms_norm", shape={"tokens": 32, "width": 64})
    plan = _make_v2_plan([case], plan_id="c2-plan")
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        observed_clock_mhz=1650.0,
        clock_source="test",
        environ={},
    )
    manifest = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "c2-camp",
        env_fingerprint=env_fp,
        executor=subgraph_runtime.OperatorExecutor(backend.torch, ctx),
        protocol=_CampaignProtocol(repeat_us=42.0),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
        run_id="run-c2",
    )
    assert manifest["blocked_cases"] == []
    assert len(manifest["cases"]) == 1
    entry = manifest["cases"][0]
    assert entry["status"] == "ok"
    assert entry["p50_us"] == pytest.approx(43.0)
    assert entry["hbm_peak_bytes"] == peak_14g
    assert entry["hbm_budget_cap_bytes"] == cap_8g
    assert entry["hbm_peak_exceeded_advisory_cap"] is True

    # Normal case within advisory cap keeps schema clean without advisory flag.
    fake_npu_ok = SimpleNamespace(
        max_memory_allocated=lambda _ord=0: 256 * MIB,
        reset_peak_memory_stats=lambda _ord=0: None,
        empty_cache=lambda: None,
    )
    ctx_ok = backend.context(torch_npu=fake_npu_ok, budget={"cap_bytes": cap_8g})
    manifest_ok = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "c2-camp-ok",
        env_fingerprint=env_fp,
        executor=subgraph_runtime.OperatorExecutor(backend.torch, ctx_ok),
        protocol=_CampaignProtocol(repeat_us=42.0),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
        run_id="run-c2-ok",
    )
    ok_entry = manifest_ok["cases"][0]
    assert ok_entry["status"] == "ok"
    assert ok_entry["hbm_peak_bytes"] == 256 * MIB
    assert "hbm_peak_exceeded_advisory_cap" not in ok_entry


def test_c2_genuine_runtime_oom_still_reports_over_budget(tmp_path) -> None:
    """Genuine NPU OOM during execution must still be reported honestly as over_budget."""
    backend = FakeBackend()

    class _OomExecutor(subgraph_runtime.OperatorExecutor):
        def build(self, node, *, hot=False):
            raise RuntimeError("NPU out of memory. Tried to allocate 96.00 GiB")

    case = _make_v2_case(acq="acq-oom", builder="rms_norm", shape={"tokens": 32, "width": 64})
    plan = _make_v2_plan([case], plan_id="oom-plan")
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        observed_clock_mhz=1650.0,
        clock_source="test",
        environ={},
    )
    manifest = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "oom-camp",
        env_fingerprint=env_fp,
        executor=_OomExecutor(backend.torch, backend.context()),
        protocol=_CampaignProtocol(),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
        run_id="run-oom",
    )
    assert manifest["cases"] == []
    assert len(manifest["blocked_cases"]) == 1
    assert manifest["blocked_cases"][0]["status"] == "over_budget"
    assert manifest["blocked_cases"][0]["measured_ns"] is None


def test_c3_c5_dynamic_hbm_budget_and_no_device_safe_default() -> None:
    """C3/C5: Dynamic HBM budget scales to A3 (~52 GiB) & A5 (~78 GiB), with safe CPU default."""
    a3_free = int(61.28 * GIB)
    a3_budget = abi.vram_budget(a3_free, total_bytes=64 * GIB)
    assert a3_budget["measured"] is True
    assert a3_budget["cap_bytes"] == int(a3_free * 0.85)
    assert 52 * GIB <= a3_budget["cap_bytes"] <= 53 * GIB

    a5_free = int(91.75 * GIB)
    a5_budget = abi.vram_budget(a5_free, total_bytes=96 * GIB)
    assert a5_budget["measured"] is True
    assert a5_budget["cap_bytes"] == int(a5_free * 0.85)
    assert 77 * GIB <= a5_budget["cap_bytes"] <= 79 * GIB

    # Reserve floor binds when free < 4 GiB / 0.15 (~26.67 GiB).
    mid_budget = abi.vram_budget(20 * GIB)
    assert mid_budget["cap_bytes"] == 16 * GIB

    # Exhausted HBM <= 4 GiB fails closed.
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
        abi.vram_budget(4 * GIB)

    # Live unknown HBM fails closed unless allow_default=True (CPU smoke / unit tests).
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_unknown"):
        abi.vram_budget(None)

    default_budget = abi.vram_budget(None, allow_default=True)
    assert default_budget["measured"] is False
    assert default_budget["cap_bytes"] == abi.S0_VRAM_DEFAULT_CAP_BYTES

    # admit_context(allow_cpu_smoke=True) works even when mem_get_info is absent.
    no_mem_torch = FakeTorch(events=False)
    no_mem_npu = SimpleNamespace(set_device=lambda _o: None, synchronize=lambda: None)
    no_mem_torch.npu = no_mem_npu
    ctx = timing.admit_context(
        torch=no_mem_torch,
        torch_npu=no_mem_npu,
        environ={timing_env(): "0"},
        l2_bytes=96 * MIB,
        allocate=False,
        lock=False,
        allow_cpu_smoke=True,
    )
    assert ctx["budget"]["measured"] is False
    assert ctx["budget"]["cap_bytes"] == abi.S0_VRAM_DEFAULT_CAP_BYTES
    timing.close_context(ctx)


def test_c3_c5_cold_ring_downgrades_to_single_slot_with_l2_flush_or_rejects_physical_overflow() -> None:
    """C3/C5: Multi-slot > cap downgrades to slots=1 + L2 flush; truly impossible HBM fails."""
    # L2 = 128 MiB -> 3*L2 = 384 MiB; slot_bytes = 256 MiB -> multi-slot = 2 * 256 = 512 MiB.
    # Under cap = 512 MiB - 1 MiB (511 MiB), 1 slot (256 MiB) + 2*L2 flush (256 MiB + 128 B) > 511 MiB -> no downgrade.
    # Under cap = 600 MiB, multi-slot 2*384 = 768 MiB > 600 MiB, while 1 slot (384? no: slot=300 MiB -> 2*300=600, slot=320 -> 2*320=640 > 600, 320 + 256 = 576 <= 600!).
    plan = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    assert plan["slots"] == 1
    assert plan["total_bytes"] == 320 * MIB
    assert plan["single_slot_fallback"] is True
    assert plan["explicit_l2_flush_required"] is True

    # Genuine physical overflow: L2 = 1024 MiB (flush = 2 GiB), cap = 1 GiB -> stays > cap so admit_context refuses.
    overflow = cold_ring_plan(1024 * MIB, slot_bytes=8 * MIB, cap_bytes=1 * GIB)
    assert overflow["single_slot_fallback"] is False
    assert overflow["total_bytes"] > 1 * GIB

    # _allow_hot_control prevents a 3rd hot-control buffer from overflowing cap_bytes.
    assert subgraph_runtime._allow_hot_control(
        {"_byte_ledger": {"persistent_bytes": 40 * GIB}},
        cap_bytes=52 * GIB,
        ws_bytes=20 * GIB,
        ring_single_slot=False,
    ) is False
    assert subgraph_runtime._allow_hot_control(
        {"_byte_ledger": {"persistent_bytes": 10 * GIB}},
        cap_bytes=52 * GIB,
        ws_bytes=20 * GIB,
        ring_single_slot=False,
    ) is True
    assert subgraph_runtime._allow_hot_control(
        {"_byte_ledger": {"persistent_bytes": 1 * GIB}},
        cap_bytes=52 * GIB,
        ws_bytes=1 * GIB,
        ring_single_slot=True,
    ) is False


def test_c4_working_set_decoupled_from_hbm_traffic_work_bytes() -> None:
    """C4: work_bytes and physical_work.hbm_bytes traffic must NEVER trigger false over_budget."""
    # Real C4 reproducer 1: fusion_attention with 32.25 GiB HBM traffic but ~192 MiB resident tensors.
    fa_case = {
        "builder": "fusion_attention",
        "dtype": "bf16",
        "work_bytes": 34_630_270_976,
        "canonical_key": {"bench_builder": "fusion_attention"},
        "shape": {
            "head_dim": 128,
            "heads": 32,
            "is_prefill": 1,
            "kv_heads": 2,
            "kv_len": 8192,
            "q_len": 2048,
            "seq_len": 8192,
            "sequences": 8,
            "tokens": 16384,
        },
    }
    ws_fa = timing.estimate_working_set_bytes(fa_case)
    assert ws_fa < 512 * MIB
    assert timing.case_over_budget(fa_case, {"cap_bytes": 8 * GIB}) is False

    # Real C4 reproducer 2: absorbed_mla with 73.3 GiB HBM traffic but ~2.8 GiB resident tensors.
    mla_case = {
        "builder": "absorbed_mla",
        "dtype": "bf16",
        "work_bytes": 78_718_697_472,
        "canonical_key": {"bench_builder": "absorbed_mla"},
        "shape": {
            "head_dim": 512,
            "heads": 16,
            "is_prefill": 1,
            "kv_heads": 1,
            "kv_len": 131072,
            "q_len": 2048,
            "sequences": 16,
            "tokens": 32768,
        },
    }
    ws_mla = timing.estimate_working_set_bytes(mla_case)
    assert 2 * GIB <= ws_mla <= 4 * GIB
    assert timing.case_over_budget(mla_case, {"cap_bytes": 52 * GIB}) is False

    # physical_work.hbm_bytes and v2 hbm_bytes traffic must not inflate resident estimate either.
    mm_case = {
        "builder": "matmul",
        "dtype": "bf16",
        "work_bytes": 60 * GIB,
        "hbm_bytes": 60 * GIB,
        "physical_work": {"hbm_bytes": 60 * GIB},
        "canonical_key": {"bench_builder": "matmul"},
        "shape": {"m": 128, "n": 128, "k": 128},
    }
    assert timing.estimate_working_set_bytes(mm_case) < 1 * MIB
    assert timing.case_over_budget(mm_case, {"cap_bytes": 8 * GIB}) is False

    # Truly > physical HBM resident tensor MUST still be rejected as over_budget.
    impossible_case = {
        "builder": "matmul",
        "dtype": "bf16",
        "canonical_key": {"bench_builder": "matmul"},
        "shape": {"m": 1, "k": 65536, "n": 1_000_000},  # ~131 GB weight tensor
    }
    assert timing.estimate_working_set_bytes(impossible_case) > 100 * GIB
    assert timing.case_over_budget(impossible_case, {"cap_bytes": 78 * GIB}) is True


def test_c3_execute_local_case_restores_explicit_l2_flush_flag(monkeypatch) -> None:
    """C3: Per-case single-slot L2 flush must restore ctx['explicit_l2_flush'] afterward."""
    backend = FakeBackend()
    ring_plan = cold_ring_plan(1024, slot_bytes=2560, cap_bytes=4800)
    assert ring_plan["single_slot_fallback"] is True
    ring = ColdRing(backend.torch, ring_plan, ordinal=0).allocate()
    ctx = backend.context(
        ring=ring,
        ring_plan=ring_plan,
        budget={"cap_bytes": 64 * MIB},
        explicit_l2_flush=False,
    )
    observed: dict[str, Any] = {}

    class _SpyProtocol:
        def run(self, enqueue, *, pre_repeat=None, **kwargs):
            observed["pre_repeat_callable"] = callable(pre_repeat)
            observed["ctx_flag_during_run"] = ctx.get("explicit_l2_flush")
            enqueue()
            return {
                "minimum_ms": 0.05,
                "qualified": True,
                "explicit_l2_flush": callable(pre_repeat),
            }

    monkeypatch.setattr(subgraph_runtime, "make_l2_flush_op", lambda *a, **kw: (lambda: None))
    case = _make_v2_case(acq="acq-c3-flush", builder="rms_norm", shape={"tokens": 32, "width": 64})
    executor = subgraph_runtime.OperatorExecutor(backend.torch, ctx)
    rec = subgraph_runtime.execute_local_case(
        executor,
        case,
        _SpyProtocol(),
        execution_modes=["eager"],
    )
    assert rec["status"] == "ok"
    assert observed["pre_repeat_callable"] is True
    assert observed["ctx_flag_during_run"] is True
    assert ctx["explicit_l2_flush"] is False
    ring.close()
