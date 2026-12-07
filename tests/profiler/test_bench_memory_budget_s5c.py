# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""S5C resident HBM admission, real allocator peaks, and cold/hot arenas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mindie_agent.profiler.bench import abi, campaign_runner, subgraph_runtime, timing
from mindie_agent.profiler.bench.operators_common import charge_alloc_bytes, check_alloc_bytes
from mindie_agent.profiler.bench.timing_ring import ColdRing, cold_ring_plan
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    require_live_npu,
    seal_raw_bench_plan,
)

MIB = 1024 * 1024
GIB = 1024 * MIB


@pytest.fixture(autouse=True)
def _torch_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))


def _case(builder="rms_norm", *, shape=None):
    return {
        "case_id": f"s5c-{builder}",
        "phase": "decode",
        "residency": "warm_l2",
        "work_bytes": 4096,
        "warmup": 1,
        "iterations": 2,
        "timing_mode": "eager",
        "nodes": [{
            "node_id": "n0",
            "kind": "operator",
            "builder": builder,
            "op": builder,
            "dtype": "bf16",
            "shape": shape or {"tokens": 32, "width": 64},
        }],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
    }


def _plan(case):
    return seal_raw_bench_plan({
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "plan_id": "s5c-memory-budget",
        "stage": "s0_local",
        "world_size": 1,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "execution_modes": ["eager"],
        "cases": [case],
    })


@pytest.fixture
def live_executor():
    torch, ctx, executor = live_operator_executor(l2_bytes=None, allocate=False)
    try:
        yield torch, ctx, executor
    finally:
        executor.reset()
        timing.close_context(ctx)


def _measure(case, out_dir, ctx, executor):
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    return campaign_runner.run_campaign(
        _plan(case), campaign_dir=out_dir, env_fingerprint=live_env_fingerprint(),
        executor=executor, protocol=protocol, nominal_clock_mhz=1650.0,
    )


def test_ledger_charges_one_chunk_and_reuses_sequential_workspace():
    ctx = {"_byte_ledger": {"persistent_bytes": 1024, "peak_bytes": 1024},
           "budget": {"cap_bytes": 8192}}
    assert check_alloc_bytes(ctx, 1024, workspace_bytes=2048) == 4096
    assert ctx["_byte_ledger"]["persistent_bytes"] == 1024
    charge_alloc_bytes(ctx, 1024, workspace_bytes=2048)
    charge_alloc_bytes(ctx, 1024, workspace_bytes=128)
    assert ctx["_byte_ledger"] == {
        "persistent_bytes": 3072, "peak_bytes": 5120, "max_workspace_bytes": 2048,
    }
    with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exceeded"):
        charge_alloc_bytes(ctx, 4096)
    assert ctx["_byte_ledger"]["peak_bytes"] == 5120


@pytest.mark.live_npu
def test_c1_cold_ring_slice_hot_multi_node_arena_is_linear_not_quadratic() -> None:
    """C1: 16-node bump _hot_arena stays O(N) in both real allocations and _byte_ledger."""
    torch, _ = require_live_npu()
    ring_plan = cold_ring_plan(MIB, slot_bytes=MIB)
    ring = ColdRing(torch, ring_plan, ordinal=0).allocate()
    ring_base = ring.allocated_bytes
    assert ring_base == 3 * MIB

    ledger: dict[str, Any] = {"persistent_bytes": ring_base, "peak_bytes": ring_base}
    cap_bytes = 64 * MIB
    chunk = 2 * MIB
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
    assert len({v.data_ptr() for v, _ in views}) == 16

    # Between cases, release_hot() drops oversized chunk and resets base offset to 0.
    assert ring.release_hot() is True
    assert ring.allocated_bytes == ring_base
    assert ring._hot_base_offset == 0

    # Small <= slot_stride buffer is retained and reused at offset 0 after reset.
    small_ledger = {"persistent_bytes": ring_base, "peak_bytes": ring_base}
    s0, r0 = ring.slice_hot(MIB // 2, offset_bytes=0, ledger=small_ledger, cap_bytes=cap_bytes)
    assert r0["offset_bytes"] == 0
    assert ring.release_hot() is False
    assert ring._hot_base_offset == 0
    s1, r1 = ring.slice_hot(MIB // 2, offset_bytes=0, ledger=small_ledger, cap_bytes=cap_bytes)
    assert s1.data_ptr() == s0.data_ptr() and r1["offset_bytes"] == 0
    assert small_ledger["persistent_bytes"] == ring_base + ring_plan["slot_stride_bytes"]
    assert all(view.nbytes == chunk for view, _ in views)
    ring.close()
    assert ring.allocated_bytes == 0


@pytest.mark.live_npu
def test_c1_executor_resets_invocation_bytes_per_node_on_hot_subgraph(live_executor) -> None:
    """C1: A large node's invocation_bytes must not inflate trailing small nodes' hot chunks."""
    torch, ctx, executor = live_executor
    ring_plan = cold_ring_plan(MIB, slot_bytes=256 * 1024)
    ctx.update(ring=ColdRing(torch, ring_plan, ordinal=0).allocate(), ring_plan=ring_plan)
    executor.reset()

    big_node = {
        "node_id": "n0_big",
        "kind": "operator",
        "cold_ring": True,
        "builder": "matmul",
        "dtype": "bf16",
        "shape": {"m": 512, "n": 512, "k": 512},
    }
    small_nodes = [
        {
            "node_id": f"n{i}_small",
            "kind": "operator",
            "cold_ring": True,
            "builder": "rms_norm",
            "dtype": "bf16",
            "shape": {"tokens": 16, "width": 256},
        }
        for i in range(1, 9)
    ]

    executor.build(big_node, hot=True)
    peak_after_big = ctx["_byte_ledger"]["peak_bytes"]
    for node in small_nodes:
        executor.build(node, hot=True)
    peak_after_small = ctx["_byte_ledger"]["peak_bytes"]

    assert peak_after_big > ctx["ring"].plan["total_bytes"]
    assert len(executor.built) == 9
    assert peak_after_small >= peak_after_big
    assert peak_after_small - peak_after_big <= 2 * ring_plan["slot_stride_bytes"]


@pytest.mark.live_npu
def test_c2_completed_measurement_not_discarded_when_peak_exceeds_advisory_cap(
    tmp_path: Path, live_executor
) -> None:
    torch, ctx, executor = live_executor
    cap = torch.npu.memory_allocated() + 4 * MIB
    ctx["budget"] = {**ctx["budget"], "cap_bytes": cap}
    case = _case()
    assert timing.estimate_working_set_bytes(case) < cap
    ballast = torch.empty(8 * MIB, dtype=torch.uint8, device="npu")
    live_bytes = torch.npu.memory_allocated()
    manifest = _measure(case, tmp_path / "above", ctx, executor)
    assert manifest["blocked_cases"] == []
    entry, = manifest["cases"]
    assert entry["status"] == "ok"
    assert entry["samples_count"] == 2
    assert entry["p50_us"] > 0
    assert entry["hbm_peak_bytes"] >= live_bytes > cap
    assert entry["hbm_budget_cap_bytes"] == cap
    assert entry["hbm_peak_exceeded_advisory_cap"] is True

    del ballast
    manifest_ok = _measure(case, tmp_path / "within", ctx, executor)
    assert manifest_ok["blocked_cases"] == []
    ok_entry, = manifest_ok["cases"]
    assert ok_entry["status"] == "ok"
    assert 0 < ok_entry["hbm_peak_bytes"] <= cap
    assert "hbm_peak_exceeded_advisory_cap" not in ok_entry


@pytest.mark.live_npu
def test_c2_genuine_runtime_oom_still_reports_over_budget(tmp_path: Path, live_executor) -> None:
    torch, ctx, executor = live_executor
    case = _case("matmul", shape={"m": 64, "n": 2048, "k": 2048})
    assert timing.case_over_budget(case, ctx["budget"]) is False
    _, total = torch.npu.mem_get_info()
    torch.npu.empty_cache()
    torch.npu.set_per_process_memory_fraction(4 * MIB / total, 0)
    try:
        manifest = _measure(case, tmp_path / "oom", ctx, executor)
    finally:
        torch.npu.set_per_process_memory_fraction(1.0, 0)
    assert manifest["cases"] == []
    assert len(manifest["blocked_cases"]) == 1
    blocked = manifest["blocked_cases"][0]
    assert blocked["status"] == "over_budget"
    assert blocked["measured_ns"] is None
    assert "out of memory" in blocked["reason"].lower()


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

    missing = abi.measure_memory(None, 0)
    assert missing["measured"] is False
    assert missing["missing"] == ["mem_get_info"]
    assert abi.vram_budget(
        missing["free_bytes"], total_bytes=missing["total_bytes"], allow_default=True,
    ) == default_budget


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


@pytest.mark.live_npu
def test_c3_execute_local_case_restores_explicit_l2_flush_flag(live_executor) -> None:
    torch, ctx, executor = live_executor
    ring_plan = cold_ring_plan(1024 * 1024, slot_bytes=2560 * 1024, cap_bytes=4800 * 1024)
    assert ring_plan["single_slot_fallback"] is True
    ctx.update(
        ring=ColdRing(torch, ring_plan, ordinal=0).allocate(),
        ring_plan=ring_plan,
        explicit_l2_flush=False,
    )
    case = {**_case(), "residency": "cold_hbm"}
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    rec = subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])
    assert rec["status"] == "ok"
    assert rec["timing"]["explicit_l2_flush"] is True
    assert ctx["_cold_coverage"]["explicit_l2_flush"] is True
    assert ctx["explicit_l2_flush"] is False
    assert "hot_control" not in rec["timing"]
