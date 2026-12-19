# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-way and mixed HBM traffic under the sealed controller model."""

import ctypes
import math
import weakref
from typing import Literal

import pytest
from mindie_agent.sim.hub.roofline import _hbm_times
from mindie_agent.sim.ir.hbm import hbm_linear_alpha
from mindie_agent.sim.ir.leaf_program import DirectionalHbmAccess
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.primitive_lowering import lower_primitive
from mindie_agent.sim.prediction.runtime import Engine, ExecutionError, Resource
from mindie_agent.sim.prediction.runtime.accel_abi import MsimHbmBus
from mindie_agent.sim.prediction.runtime.accel_loader import (
    load_accel_cdll,
    toolchain_or_cache_ready,
)
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView, bind_memory_access
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    ByteLedger,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
)
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import validate_hbm_rw_alpha


@pytest.mark.tier0
@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0, 1.354732, 2.0])
@pytest.mark.parametrize(("read", "write"), [(0, 0), (2048, 0), (0, 1024), (2048, 1024), (256, 2048)])
def test_directional_and_aggregate_cuts(read: int, write: int, alpha: float) -> None:
    bus = HbmBusSpec(0, 2048, 1024, alpha)
    read_ms, write_ms = read / 2048, write / 1024
    major, minor = sorted((read_ms, write_ms), reverse=True)
    expected = major + minor * alpha
    assert max(bus.service_rows(read, write)) == expected
    assert _hbm_times(read, write, 2.048, 1.024, alpha) == (read_ms, write_ms, expected)
    # The convex cut must hold even for a schedule serializing the two directions.
    cut = major + minor * hbm_linear_alpha(alpha)
    assert cut <= min(read_ms + write_ms, expected)
    assert validate_hbm_rw_alpha(alpha) == alpha


@pytest.mark.skipif(not toolchain_or_cache_ready(), reason="native accelerator needs a C compiler or validated build")
@pytest.mark.parametrize("alpha", [0.0, 0.61, 1.0, 1.354732, 2.0, math.inf, math.nan, -1.0, 2.001])
def test_c11_matches_python_without_pure_direction_turnaround(alpha: float) -> None:
    _, lib = load_accel_cdll()
    native = MsimHbmBus(0, 0, 1, 0, 1, 1987.2, 987.6, alpha)
    r, w = ctypes.c_double(), ctypes.c_double()
    size = 69632.0
    if not 0 <= alpha <= 2:
        with pytest.raises(ModelingError):
            HbmBusSpec(0, 1987.2, 987.6, alpha)
        with pytest.raises(ModelingError):
            validate_hbm_rw_alpha(alpha)
        assert lib.msim_hbm_terms(ctypes.byref(native), 0, size, ctypes.byref(r), ctypes.byref(w)) != 0
        return
    bus = HbmBusSpec(0, native.bw_r_bytes_per_ms, native.bw_w_bytes_per_ms, alpha)
    directions: tuple[tuple[Literal["read", "write"], int, float], ...] = (
        ("read", 0, bus.read_bytes_per_ms), ("write", 1, bus.write_bytes_per_ms),
    )
    for direction, code, rate in directions:
        assert lib.msim_hbm_terms(ctypes.byref(native), code, size, ctypes.byref(r), ctypes.byref(w)) == 0
        assert max(r.value, w.value) == size / rate
        assert (r.value, w.value) == tuple(t.ms_per_progress for t in bus.terms_for(direction, size))


@pytest.mark.parametrize("sku", ["Ascend910_9362", "Ascend950DT_9582"])
def test_atomic_rmw_charges_exactly_one_logical_payload(sku: str) -> None:
    table = load_primitives(sku)
    assert table is not None
    size = 64 * 1024
    result = lower_primitive(
        "P04_mte3_store", {"bytes": size, "atomic": True}, table,
        allow_uncalibrated_declaration=True,
    )
    rate = table.cell("P04_mte3_store").band("atomic_rmw_bytes_per_s").p50.value
    assert result.facts.dram_sector_bytes.value == result.facts.dram_service_bytes.value == size
    write = result.stages[-1]
    assert dict(write.deliveries) == {"mte3": size, "hbm_write@d0": size}
    assert write.work["hbm_bus_w@d0"] == pytest.approx(size * 1000 / rate)
    assert write.work["hbm_bus_r@d0"] == write.work["hbm_bus_w@d0"]


@pytest.mark.parametrize("dram", [-512, float("nan"), float("inf")])
def test_invalid_scale_service_cannot_cancel_another_operand(dram: float) -> None:
    with pytest.raises(ModelingError, match="invalid_directional_hbm_traffic"):
        DirectionalHbmAccess(0, "read", 0, 0, 0, 0, 512, dram, "mte2_aic")


@pytest.mark.parametrize("backend", ["python", "c"])
def test_repeated_stage_respects_each_supply_cap(backend: str) -> None:
    engine = Engine([Resource("copy", 1.0)], backend=Slot.of(backend))
    caps = {"copy": 1.0}
    try:
        for coupled in (False, True):
            for rate in (0.25, 1.0, 0.25):
                caps["copy"] = rate
                start = engine.now
                event = engine.submit("transfer", {"copy": 1.0}, caps=caps, coupled=coupled)
                engine.advance()
                assert event.time == pytest.approx(start + 1 / rate)
            caps["copy"] = 0.0
            with pytest.raises(ExecutionError, match="invalid_supply_rate"):
                engine.submit("invalid", {"copy": 1.0}, caps=caps, coupled=coupled)
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["python", "c"])
def test_overlapping_fill_retries_bind_once_and_release_callbacks(backend: str) -> None:
    size = 4096
    view = AdmissionMemoryView({0: 16 * size})
    bus = HbmBusSpec(0, size, size, 1.0)
    engine = Engine([Resource("copy", size), Resource("l2", size)], backend=Slot.of(backend))
    engine.add_hbm_bus(bus)
    pattern = MemoryAccessPattern(
        "weight", 0, 0, 0, "read", "mte2_aic", size, AddressRunPlan((AddressRun(0, 1, size, size),)),
        reuse_key=Slot.of(ReuseKey(0, "weight", 0)),
    )
    bound = bind_memory_access(
        pattern, EMPTY_SLOT, hbm_bus=bus, copy_hit_bytes_per_ms=size, copy_miss_bytes_per_ms=size,
        l2_bytes_per_ms=size, pipe_row_id="copy", l2_row_id="l2",
    )
    delivered: list[tuple[int, int, int]] = []

    def observe(ledger: ByteLedger, _resident: SectorCoverage, extra: int) -> None:
        delivered.append((ledger.l2_hit_bytes, ledger.dram_sector_bytes, extra))

    callback = weakref.ref(observe)
    try:
        for name in ("first", "waiting"):
            engine.submit_bound_access(name, bound, memory_state=view, pattern=pattern, on_delivery=observe)
        del observe
        engine.advance()
        assert delivered == [(0, size, 0), (size, 0, 0)]
        assert callback() is None
    finally:
        engine.close()
