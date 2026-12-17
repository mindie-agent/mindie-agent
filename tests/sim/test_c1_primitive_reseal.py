# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the MP-10 C1 seal and its execution-mode boundaries."""


import pytest
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import PrimitiveId, RuntimeEnvSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import (
    default_primitives_dir,
    load_manifest,
    load_primitives,
    resolve_primitive_rate,
)
from mindie_agent.sim.primitives.schema import execution_band_mode, parse_primitive_table
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import decode_json_object, wire_mapping, wire_text
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import live_npu_enabled

_STARS: PrimitiveId = "P15_rts_stars"
_DMA: PrimitiveId = "P20_host_dma_sync"
_ISSUE = "issue_interval_ns"
# Phase 1A replaces the C1 copy and async tiny-add medians only on directly probed SKUs.
_CASES = {
    "Ascend910_9362": (
        1_240_516_936_037.0845, 1_045.937475, 19_419, 184_620_000_000, 196_000_000_000, 60_510_000_000, 42_350_000_000,
        (57_386_051_000, 40_665_784_000),
    ),
    "Ascend910_9382": (
        1_258_030_000_000, 852, 34_120, 133_430_000_000, 196_000_000_000, 62_250_000_000, 42_170_000_000,
        (62_250_000_000, 42_170_000_000),
    ),
    "Ascend950DT_9582": (
        3_287_353_909_217.703, 796.781271, 7_176.25, 50_104_691_020.74305, 56_000_000_000, 43_980_000_000, 43_980_000_000,
        (50_374_183_000, 50_373_854_000),
    ),
}


def _table_bytes(sku: str) -> bytes:
    tables = wire_mapping(load_manifest()["tables"], "tables")
    entry = wire_mapping(tables[sku], sku)
    filename = wire_text(entry["file"], "file")
    return (default_primitives_dir() / filename).read_bytes()


@pytest.mark.parametrize(("sku", "read", "write", "rw21"), [
    ("Ascend910_9362", 1_483_833_998_191.214, 1_423_004_489_239.7993, 1_082_954_180_392.5892),
    ("Ascend910_9382", 1_494_449_356_232.2214, 1_415_948_188_955.914, 1_122_880_316_234.027),
    ("Ascend950DT_9582", 3_813_653_678_428.2827, 3_493_797_586_239.782, 3_244_764_628_430.672),
])
def test_directional_and_mixed_bands_keep_native_measurements(
    sku: str, read: float, write: float, rw21: float,
) -> None:
    table = load_primitives(sku)
    p01 = table.cell("P01_datacopy")
    assert p01.evidence_id == table.provenance.capture_uri
    for field, expected in (("read", read), ("write", write), ("rw21", rw21)):
        band = p01.metrics[f"hbm_{field}_bytes_per_s"]
        assert band.p50.value == expected
        assert 0 < band.p05.value <= expected <= band.p99.value <= band.certified_upper_capacity
        assert band.cv_pct.value <= 5


@pytest.mark.parametrize("sku", _CASES)
def test_approved_c1_values_and_active_queue_binding(sku: str) -> None:
    hbm, async_ns, sync_ns, peer, peer_cap, h2d, d2h, sustained = _CASES[sku]
    table = load_primitives(sku)
    assert resolve_primitive_rate(table, "P01_datacopy", "hbm_rw11_bytes_per_s") == (hbm, ())
    assert resolve_primitive_rate(table, "P19_direct_peer_window", "peer_bytes_per_s") == (peer, ())
    assert resolve_primitive_rate(table, "P19_direct_peer_window", "peer_bytes_per_s", role="dual") == (peer_cap, ())
    assert table.cell(_STARS).metrics[_ISSUE].p50.value == async_ns
    # A dedicated large-payload observation may differ from the 32 MiB async queue probe.
    assert table.cell(_DMA).metrics["host_h2d_bytes_per_s"].p50.value == sustained[0]
    assert table.cell(_DMA).metrics["host_d2h_bytes_per_s"].p50.value == sustained[1]

    for level in (0, 1, 2):
        mode = execution_band_mode("eager", level)
        expect_ns = async_ns if level else sync_ns
        assert resolve_primitive_rate(table, _STARS, _ISSUE, mode=Slot.of(mode)) == (expect_ns, ())
        runtime = RuntimeEnvSemantics(
            parse_cann_version(table.cann_version), hccl_op_expansion_mode="HOST", task_queue_level=level,
        )
        hardware = resolve_hardware_env(sku, runtime_env=Slot.of(runtime))
        assert hardware.dispatch_envelope.value.issue_interval_ms * 1_000_000 == pytest.approx(expect_ns)
        assert hardware.dispatch_envelope.value.task_queue_level == level
        assert hardware.primitive_band(_STARS, _ISSUE).value == expect_ns
        if level == 0:
            assert hardware.dispatch_envelope.value.host_submit_ms == hardware.dispatch_envelope.value.issue_interval_ms
            assert hardware.dispatch_envelope.value.host_submit_burst_ms == 0.0
        for metric, expected in (("host_h2d_bytes_per_s", h2d), ("host_d2h_bytes_per_s", d2h)):
            if level:
                assert resolve_primitive_rate(table, _DMA, metric, mode=Slot.of(mode)) == (expected, ())
                assert hardware.primitive_band(_DMA, metric).value == expected
            else:
                assert not hardware.primitive_band(_DMA, metric).found
                with pytest.raises(ModelingError, match="primitive_mode_unknown:.*:sync_queue"):
                    resolve_primitive_rate(table, _DMA, metric, mode=Slot.of(mode))


def test_missing_or_unqualified_execution_bands_fail_closed() -> None:
    sku = "Ascend910_9362"
    table = load_primitives(sku)
    for primitive, metric in ((_STARS, _ISSUE), (_DMA, "host_h2d_bytes_per_s")):
        with pytest.raises(ModelingError, match="primitive_execution_mode_required"):
            resolve_primitive_rate(table, primitive, metric)
        for capture_mode in ("aclgraph_full", "aclgraph_piecewise"):
            with pytest.raises(ModelingError, match=f"primitive_mode_unknown:.*:{capture_mode}"):
                resolve_primitive_rate(table, primitive, metric, mode=Slot.of(execution_band_mode(capture_mode, 2)))
    with pytest.raises(ModelingError, match="dispatch_envelope_execution_band_required:.*:aclgraph_full.async"):
        resolve_hardware_env(sku, capture_mode="aclgraph_full")

    raw = decode_json_object(_table_bytes(sku).decode())
    cell = raw
    for key in ("primitives", _STARS, "modes", "sync_queue", "metrics"):
        cell = wire_mapping(cell[key], key)
    del cell[_ISSUE]
    incomplete = parse_primitive_table(raw, verify_envelope=False, source=table.source)
    with pytest.raises(ModelingError, match="primitive_metric_unknown:.*:sync_queue:issue_interval_ns"):
        resolve_primitive_rate(incomplete, _STARS, _ISSUE, mode=Slot.of("sync_queue"), allow_uncalibrated_declaration=True)
    runtime = RuntimeEnvSemantics(parse_cann_version(table.cann_version), hccl_op_expansion_mode="HOST", task_queue_level=0)
    with pytest.raises(ModelingError, match="dispatch_envelope_execution_band_required:.*:sync_queue"):
        resolve_hardware_env(sku, primitive_table=Slot.of(incomplete), runtime_env=Slot.of(runtime))


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_c1_copy_directions_on_assigned_die() -> None:
    visible_live_phy_ids()
    torch, _torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    sku = torch.npu.get_device_name(ordinal)
    if sku not in _CASES:
        pytest.skip(f"Requires a C1-captured SKU, got {sku}")
    table = load_primitives(sku)
    device = torch.device("npu", ordinal)
    copy_bytes = 256 * 1024**2
    host_bytes = 32 * 1024**2
    source = torch.full((copy_bytes,), 13, dtype=torch.uint8, device=device)
    destination = torch.empty_like(source)
    pinned_in = torch.empty((host_bytes,), dtype=torch.uint8, pin_memory=True).fill_(29)
    pinned_out = torch.empty((host_bytes,), dtype=torch.uint8, pin_memory=True)
    device_small = torch.empty((host_bytes,), dtype=torch.uint8, device=device)
    for target, origin, moved_bytes, primitive, metric, mode in (
        (destination, source, 2 * copy_bytes, "P01_datacopy", "hbm_rw11_bytes_per_s", Slot()),
        (device_small, pinned_in, host_bytes, _DMA, "host_h2d_bytes_per_s", Slot.of("async")),
        (pinned_out, device_small, host_bytes, _DMA, "host_d2h_bytes_per_s", Slot.of("async")),
    ):
        target.copy_(origin, non_blocking=True)
        torch.npu.synchronize()
        start = torch.npu.Event(enable_timing=True)
        finish = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            target.copy_(origin, non_blocking=True)
        finish.record()
        torch.npu.synchronize()
        elapsed_ms = start.elapsed_time(finish)
        assert elapsed_ms > 0
        measured = 8 * moved_bytes * 1_000 / elapsed_ms
        estimate, _ = resolve_primitive_rate(table, primitive, metric, mode=mode)
        capacity, _ = resolve_primitive_rate(table, primitive, metric, mode=mode, role="dual")
        assert 0 < estimate <= capacity
        assert 0 < measured <= capacity, (sku, metric, measured, estimate, capacity)
        assert target[-1].item() == origin[-1].item()
