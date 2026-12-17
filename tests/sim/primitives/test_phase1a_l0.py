# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay untrimmed Phase 1A device-event slices through the bundled primitive bindings."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from os import getenv
from pathlib import Path
from statistics import mean, median, stdev

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, FabricTier, PrimitiveId
from mindie_agent.sim.ir.op_enums import ExecutorMode
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_routes import (
    CollectiveKind,
    bind_collective_service,
    plan_aiv_three_stage_budget,
    resolve_fabric_route,
)
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import (
    PrimitiveTable,
    parse_primitive_table,
    validate_strict_calibrated_band,
)
from mindie_agent.sim.primitives.sealer import summarize_samples_with_reason
from mindie_agent.sim.resolve.modes import CellStatus
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    WireFields,
    decode_json_object,
    strict_wire_integer,
    wire_array,
    wire_mapping,
    wire_number,
    wire_text,
)
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import Switch, live_npu_enabled

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/phase1a_l0_events.json"
_P01: PrimitiveId = "P01_datacopy"
_P15: PrimitiveId = "P15_rts_stars"
_P18: PrimitiveId = "P18_hccl_collective_band"
_NODE: FabricTier = "d2d_intra_node"
_PACKAGE: FabricTier = "d2d_intra_package"
_COLLECTIVES: tuple[CollectiveKind, ...] = ("allreduce", "allgather", "reduce_scatter")


class _CaptureSku(StrEnum):
    A3 = "Ascend910_9362"
    A5 = "Ascend950DT_9582"

    @classmethod
    def require_capture(cls, device: str) -> "_CaptureSku":
        """A device probe needs an event band captured on the same SKU."""
        for sku in cls:
            if sku == device:
                return sku
        pytest.skip(f"No Phase 1A capture for {device}")

    @property
    def copy_bytes(self) -> int:
        return (384 if self is _CaptureSku.A5 else 256) << 20


class _EventLabel(StrEnum):
    SCHEMA = "phase1a-events/1"
    CV_BASIS = "event_time"
    CAPTURES = "phase1a_captures"


class _Operation(StrEnum):
    COPY = "copy"
    ADD = "add_"
    REDUCE = "allreduce"
    GATHER = "allgather"
    SCATTER = "reduce_scatter"


class _Scope(StrEnum):
    UNSCOPED = ""
    NODE = "d2d_intra_node"
    PACKAGE = "d2d_intra_package"
    DEFAULT = "default"
    FULL = "aclgraph_full"
    ENV = "aclgraph_env"


@dataclass(frozen=True, slots=True)
class _Window:
    source: str
    op: _Operation
    dtype: DTypeCode
    size: int
    repeats: int
    mode: _Scope
    ranks: tuple[tuple[float, ...], ...]

    @classmethod
    def decode(cls, row: JsonObject) -> "_Window":
        ranks = tuple(
            tuple(wire_number(sample, "event") for sample in wire_array(rank, "rank"))
            for rank in wire_array(row["rank_ns"], "rank_ns")
        )
        return cls(
            wire_text(row["source"], "source"), _Operation(wire_text(row["op"], "op")),
            DTypeCode(wire_text(row["dtype"], "dtype")), strict_wire_integer(row["bytes"], "bytes"),
            strict_wire_integer(row["k"], "k"), _Scope(WireFields(row, "window").text("mode")), ranks,
        )

    def times(self) -> list[float]:
        assert self.repeats > 0
        assert len(self.ranks) == (2 if self.op in _COLLECTIVES else 1)
        samples = [max(pair) / self.repeats for pair in zip(*self.ranks, strict=True)]
        assert len(samples) >= 32 and min(samples) > 0
        return samples


def _section(data: JsonObject, *path: str) -> JsonObject:
    for key in path:
        data = wire_mapping(data[key], key)
    return data


def _cv(series: Sequence[float]) -> float:
    cv = 100 * stdev(series) / mean(series)
    assert 0 <= cv <= 5
    return round(cv, 6)


def _verify_band(
    table: PrimitiveTable, bands: dict[str, float], cells: JsonObject, uri: str, row: _Window, times: list[float],
) -> None:
    values = times
    scope: str = _Scope.UNSCOPED
    if row.op is _Operation.COPY:
        primitive, name = _P01, "hbm_rw11_bytes_per_s"
        values = [2 * row.size * 1e9 / t for t in times]
    elif row.op is _Operation.ADD:
        primitive, name, scope = _P15, "issue_interval_ns", "async"
        assert row.repeats == 32 and row.dtype is DTypeCode.FP32
    else:
        assert row.op is _Operation.REDUCE and table.sku == _CaptureSku.A3
        primitive, scope = _P18, row.mode
        if row.size == 64:
            name = "startup_blocked_ns"
        else:
            assert row.size == 64 << 20
            name = "link_bytes_per_s"
            values = [row.size * 1e9 / t for t in times]
    cell = _section(cells, primitive)
    raw = _section(cell, "modes", scope) if scope else cell
    band = _section(raw, "metrics", name)
    result, status = summarize_samples_with_reason(
        values, certified_bound=wire_number(band["certified_upper_capacity"], name),
        bound_kind=wire_text(band["bound_kind"], "bound_kind"),
    )
    assert status == CellStatus.CALIBRATED and result == band
    if scope != _NODE:
        assert _section(cell, "metrics", name) == band
        assert _section(cell, "parameters", "metric_diagnostics", name)["capture_uri"] == uri
        validate_strict_calibrated_band(name, table.cell(primitive).metrics[name])
    if primitive == _P18:
        assert raw["evidence_id"] == uri
    prefix = f"{primitive}.{scope}" if scope else primitive
    assert bands[f"{prefix}.{name}.p50"] == round(median(values), 6)
    assert bands[f"{prefix}.{name}.n_samples"] == len(values)


def _verify_collective(
    bands: dict[str, float], params: JsonObject, uri: str, row: _Window, times: list[float],
) -> None:
    size, op, mode = row.size, row.op, row.mode
    assert row.repeats == 32 and row.dtype is DTypeCode.BF16 and len(times) == 48
    prefix = f"{_P18}.{_NODE}"
    if mode is _Scope.DEFAULT:
        assert size == 4096
        metric = _section(params, "curves_by_topology", "AICPU_TS", _NODE, "2", op, "npugraph_startup_ns")
        assert metric["cv_pct"] == _cv(times)
        assert metric["cv_basis"] == _EventLabel.CV_BASIS
        key = f"{prefix}.AICPU_TS.2.{op}.npugraph_startup_ns.p50"
    else:
        grid = _section(params, "aiv_expansion_grid", "tiers", "ub_2p", "ops", op, mode)
        metric = _section(grid, "points", str(size))
        assert metric["time_cv_pct"] == _cv(times)
        assert metric["engine"] == ExecutorMode.AIV and metric["n"] == len(times)
        assert grid["startup_4kb_ns"] == _section(grid, "points", "4096")["p50_ns"]
        bus = [(size if op is _Operation.REDUCE else size / 2) * 1e9 / t for t in times]
        assert metric["bus_cv_pct"] == _cv(bus)
        assert metric["bus_p50_Bps"] == round(median(bus), 6)
        key = f"{prefix}.aiv_grid.2.{op}.{mode}"
        assert bands[f"{key}.busbw_gbps.{size}.p50"] == wire_number(metric["bus_p50_Bps"], "bus_p50_Bps") / 1e9
        key = f"{key}.lat_ns.{size}.p50"
    assert _section(params, "curve_evidence", wire_text(metric["source"], "source"))["capture_uri"] == uri
    assert bands[key] == round(median(times), 6)


@pytest.mark.parametrize("sku", [_CaptureSku.A3, _CaptureSku.A5])
def test_phase1a_event_windows_reconstruct_every_updated_band(sku: str) -> None:
    evidence = decode_json_object(_FIXTURE.read_text(encoding="utf-8"))
    assert evidence["schema"] == _EventLabel.SCHEMA
    table = load_primitives(sku)
    payload = table.to_envelope_dict()
    cells = _section(payload, "primitives")
    bands = dict(table.binding_bands(execution_mode=Slot.of("async")))
    windows: set[tuple[str, str, int, str]] = set()
    for sample in wire_array(evidence["windows"], "windows"):
        row = _Window.decode(wire_mapping(sample, "window"))
        capture = _section(evidence, "captures", row.source)
        if capture["sku"] != sku:
            continue
        key = (row.source, row.op, row.size, row.mode)
        assert key not in windows
        windows.add(key)
        provenance = _section(payload, "provenance", _EventLabel.CAPTURES, row.source)
        uri = wire_text(provenance["capture_uri"], "capture_uri")
        assert uri.endswith("/" + wire_text(capture["sha256"], "sha256"))
        times = row.times()
        if sku == _CaptureSku.A5 and row.op in _COLLECTIVES:
            _verify_collective(bands, _section(cells, _P18, "parameters"), uri, row, times)
        else:
            _verify_band(table, bands, cells, uri, row, times)
    assert len(windows) == (5 if sku == _CaptureSku.A3 else 32)
    if sku == _CaptureSku.A5:
        for mode, source, sizes in (
            ("default", "aicpu", (4096,)),
            ("aclgraph_full", "aiv4", (64, 128, 256, 512, 1024, 2048)),
            ("aclgraph_env", "aivenv", (64, 128, 256)),
        ):
            assert {(source, op, size, mode) for op in _COLLECTIVES for size in sizes} <= windows
    else:
        assert f"{_P18}.{_NODE}.startup_blocked_ns.p50" not in bands
        assert f"{_P18}.{_PACKAGE}.startup_ns.p50" not in bands


def test_phase1a_rejects_noisy_grid_points_and_missing_engine_evidence() -> None:
    invalid: tuple[tuple[str, float | str], ...] = (("cv_pct", 5.01), ("source", "absent"))
    for field, value in invalid:
        raw = load_primitives(_CaptureSku.A5).to_envelope_dict()
        params = _section(raw, "primitives", _P18, "parameters")
        point = _section(params, "curves_by_topology", "AICPU_TS", _NODE, "2", "allreduce", "npugraph_startup_ns")
        point[field] = value
        with pytest.raises(ModelingError, match="primitive_collective_(point|curve)_invalid"):
            parse_primitive_table(raw, verify_envelope=False).binding_bands()
    assert _EventLabel.CAPTURES not in _section(load_primitives("Ascend910_9382").to_envelope_dict(), "provenance")


def test_phase1a_routes_preserve_engine_and_tier_boundaries() -> None:
    a3 = resolve_hardware_env(_CaptureSku.A3)
    routes: tuple[tuple[tuple[int, ...], FabricTier, float], ...] = (
        ((0, 1), _PACKAGE, 112.61967356293115), ((0, 2), _NODE, 99.2617179091466),
    )
    for ranks, tier, gbps in routes:
        route = resolve_fabric_route(a3, HcclCommGroup("g", ranks, "HCCS", fabric_tier=tier), local_die=0)
        assert route.endpoint_service_gbps == pytest.approx(gbps)
    a5 = resolve_hardware_env(_CaptureSku.A5)
    ub = resolve_fabric_route(a5, HcclCommGroup("g", (0, 1), "HCCS", fabric_tier=_NODE), local_die=0)
    for op in _COLLECTIVES:
        for mode, force in (("aclgraph_env", False), ("aclgraph_full", True)):
            bound = bind_collective_service(a5, ub, "aiv", op, forced_only=force)
            event = plan_aiv_three_stage_budget(bound, op, 64, 0.0).event_target_us
            band = a5.primitive_band(_P18, "lat_ns.64", mode=f"{_NODE}.aiv_grid.2.{op}.{mode}")
            assert event == pytest.approx(band.value / 1000)
        # The AICPU sample includes its P17 launch. Do not bill the launch twice.
        observed = a5.primitive_band(_P18, "npugraph_startup_ns", mode=f"{_NODE}.AICPU_TS.2.{op}")
        net = observed.value / 1000 - ub.aicpu_launch_floor_ms * 1000
        cpu = bind_collective_service(a5, ub, "aicpu_sdma", op)
        assert cpu.startup_blocked_us == pytest.approx(max(ub.startup_blocked_us, net))


@pytest.mark.live_npu
@pytest.mark.case_timeout(80)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
@pytest.mark.skipif(getenv("TASK_QUEUE_ENABLE") == Switch.DISABLED, reason="Phase 1A requires the async queue")
def test_phase1a_prequeued_device_copy_and_tiny_add() -> None:
    """Both the same-SKU seal and an asynchronous device queue are required."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    npu = torch.npu
    sku = _CaptureSku.require_capture(npu.get_device_name(npu.current_device()))
    hardware = resolve_hardware_env(sku)
    size = sku.copy_bytes
    src = torch.full((size // 2,), 0.125, dtype=torch.bfloat16, device="npu")
    dst = torch.empty_like(src)
    x = torch.zeros(32, dtype=torch.float32, device="npu")
    intervals = []
    for _ in range(12):
        dst.copy_(src, non_blocking=True)
        x.add_(1)
    npu.synchronize()
    for _ in range(16):
        start, copy, finish = (npu.Event(enable_timing=True) for _ in range(3))
        for _ in range(4):
            dst.copy_(src, non_blocking=True)
        start.record()
        dst.copy_(src, non_blocking=True)
        copy.record()
        for _ in range(32):
            x.add_(1)
        finish.record()
        intervals.append((start, copy, finish))
    npu.synchronize()
    assert float(dst[-1]) == 0.125 and torch.all(x.cpu() == 12 + 16 * 32)
    copy_bps = median(2 * size * 1000 / start.elapsed_time(copy) for start, copy, _ in intervals)
    issue_ns = median(copy.elapsed_time(finish) * 1e6 / 32 for _, copy, finish in intervals)
    # Broad cross-host smoke limits. Only the frozen, full-CV samples above determine the seal.
    measurements: tuple[tuple[PrimitiveId, str, float], ...] = (
        (_P01, "hbm_rw11_bytes_per_s", copy_bps), (_P15, "issue_interval_ns", issue_ns),
    )
    for name, metric, measured in measurements:
        expected = hardware.primitive_band(name, metric).value
        assert 0.5 * expected <= measured <= 2 * expected, (sku, metric, measured, expected)
