# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Conservation at an MSO fork, including nonuniform owner masks."""

from dataclasses import replace

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    PipeCapTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.accel_loader import toolchain_or_cache_ready
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafResourceBinding,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.memory_physics import HbmBusSpec
from mindie_agent.sim.schema.common import ModelingError
from tests.sim._support.modes import EngineBackend

_NATIVE = pytest.mark.skipif(not toolchain_or_cache_ready(), reason="engine-arena/2 requires a C compiler")
_CUBE = "die:0:cube"
_VECTOR = "die:0:vector"
_REMOTE = "die:1:cube"


def _check_native(engine: Engine, backend: str) -> None:
    if backend == EngineBackend.C.value:
        status = engine.accel_status()
        assert status["accel_backend"] == EngineBackend.C_NATIVE.value
        steps = status["native_steps"]
        assert type(steps) is int and steps > 0


def _fork(backend: str, other: str, *, delayed: bool = False) -> tuple[float, ...]:
    engine = Engine([Resource(name, 4.0, units=4) for name in (_CUBE, _VECTOR, _REMOTE)],
                    backend=Slot.of(backend))
    try:
        routed = engine.submit("routed", {_CUBE: 4.0})
        shared = engine.submit("shared", {other: 4.0}, release=0.5 if delayed else 0.0)
        engine.advance()
        _check_native(engine, backend)
        assert engine.serviced[_CUBE] == (8.0 if other == _CUBE else 4.0)
        assert all(engine.serviced[name] <= 4.0 * engine.now for name in engine.resources)
        assert routed.time is not None and shared.time is not None
        return routed.time, shared.time, engine.now
    finally:
        engine.close()


@_NATIVE
@pytest.mark.parametrize(("other", "delayed", "expected"), [
    (_CUBE, False, (2.0, 2.0, 2.0)),
    (_CUBE, True, (1.5, 2.0, 2.0)),
    (_VECTOR, False, (1.0, 1.0, 1.0)),
    (_REMOTE, False, (1.0, 1.0, 1.0)),
])
def test_mso_only_overlapping_units_serialize(
    other: str, delayed: bool, expected: tuple[float, float, float],
) -> None:
    assert _fork("python", other, delayed=delayed) == _fork("c", other, delayed=delayed) == expected


def _partial(backend: str, *, pinned: bool, coupled: bool) -> tuple[float, float]:
    engine = Engine([Resource(_CUBE, 4.0, units=4), Resource(_VECTOR, 4.0, units=4)],
                    backend=Slot.of(backend))
    try:
        routed = engine.submit("routed", {_CUBE: 4.0}, coupled=coupled,
                               placement={_CUBE: (0, 1, 2, 3)} if pinned else {})
        shared = engine.submit("shared", {_CUBE: 2.0, _VECTOR: 1.0}, coupled=True,
                               placement={_CUBE: (0, 1)})
        engine.advance()
        _check_native(engine, backend)
        assert engine.serviced[_CUBE] == pytest.approx(6.0)
        assert engine.serviced[_VECTOR] == pytest.approx(1.0)
        assert routed.time is not None and shared.time is not None
        return routed.time, shared.time
    finally:
        engine.close()


@_NATIVE
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("coupled", [False, True])
def test_mso_residual_capacity_only_moves_to_unpinned_flows(pinned: bool, coupled: bool) -> None:
    # Each stream gets half of owners 0 and 1. An unpinned flow can consume
    # all of 2 and 3, so its rate is 3. The pinned stream drains at 2 after it.
    expected = (2.0, 2.0) if pinned else (4 / 3, 4 / 3 + (2 - 4 / 3) / 2)
    reference = _partial("python", pinned=pinned, coupled=coupled)
    assert reference == pytest.approx(expected)
    assert _partial("c", pinned=pinned, coupled=coupled) == reference


def _memory_leaf(
    name: str, work: ResourceWorkTerms, *, scalar: bool, caps: tuple[PipeCapTerm, ...] = (),
) -> LeafExecutionProgram:
    key = (0, 0, 0, name)
    lineage = CaptureAndCalibrationLineage(
        key, (name,), "matrix", "gemm", "aclnnMm", "AIC",
        CaptureEligibility(True, "eager", "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    return LeafExecutionProgram(
        key, "matrix", "gemm", "dag", work, lineage,
        StreamOverlapContract(1, "compute_shared_expert") if scalar else StreamOverlapContract(0, "compute_main"),
        stages=(LeafStageSpec("transfer", work, caps=caps),),
        hbm_bus_policy="legacy_scalar" if scalar else "coupled_directional",
    )


def _mixed_memory(backend: str, writing: bool) -> tuple[float, float]:
    hw = replace(resolve_hardware_env("Ascend910_9362"), rate_overlay=EMPTY_SLOT)
    arch = hw.microarch.value
    read = arch.hbm_read_gbps * 1e6
    write = arch.hbm_write_gbps * 1e6
    bus = HbmBusSpec(0, read, write, arch.hbm_rw_alpha)
    physical = replace(bus, row_r="die:0:hbm_read", row_w="die:0:hbm_write")
    engine = Engine([Resource("die:0:hbm", read)], backend=Slot.of(backend))
    try:
        engine.add_hbm_bus(physical, base=Slot.of(""))
        binding = LeafResourceBinding(engine.resources, {
            "hbm": "die:0:hbm", bus.row_r: physical.row_r, bus.row_w: physical.row_w,
        }, {})
        ready = engine.submit("fork")
        for index, name in enumerate(("shared", "routed")):
            work = (ResourceWorkTerms(hbm_write_bytes=write) if writing and index == 0
                    else ResourceWorkTerms(hbm_read_bytes=read))
            leaf = _memory_leaf(name, work, scalar=index == 0)
            lower_leaf_program(leaf, hw).bind_rank(binding).start(engine, name, ready)
        engine.advance()
        _check_native(engine, backend)
        assert engine.delivered["hbm_read@d0"] == read * (1 if writing else 2)
        write_row = "hbm_write@d0"
        written = sum(amount for row, amount in engine.delivered.items() if row == write_row)
        assert written == (write if writing else 0)
        return engine.now, engine.serviced[physical.row_r]
    finally:
        engine.close()


@_NATIVE
@pytest.mark.parametrize("writing", [False, True])
def test_mso_scalar_and_directional_transfers_share_the_die_bus(writing: bool) -> None:
    # The controller's linear cross coefficient clamps to one. A pure
    # transfer on each stream requires a total of two controller-ms.
    reference = _mixed_memory("python", writing)
    assert reference == (2.0, 2.0)
    assert _mixed_memory("c", writing) == reference


def _disconnected(backend: str) -> tuple[float, ...]:
    # The uncoupled copy services two independent components. Its Vector
    # link must not introduce an extra rounding step into the HBM fill.
    hbm = "die:0:hbm"
    engine = Engine([Resource(_CUBE, 8.0, units=8), Resource(_VECTOR, 16.0, units=16), Resource(hbm, 64.0)],
                    backend=Slot.of(backend))
    try:
        events = (
            engine.submit("routed", {_VECTOR: 39, _CUBE: 23}, caps={_VECTOR: 1}, coupled=True),
            engine.submit("copy", {_VECTOR: 50, hbm: 2}),
            engine.submit("read", {hbm: 8}, caps={hbm: 42}, coupled=True),
            engine.submit("write", {hbm: 16}),
            engine.submit("shared", {hbm: 14, _VECTOR: 44}),
        )
        engine.advance()
        _check_native(engine, backend)
        assert all(event.done for event in events)
        return tuple(event.time for event in events if event.time is not None)
    finally:
        engine.close()


@_NATIVE
def test_independent_links_do_not_change_coupled_fill_rounding() -> None:
    reference = _disconnected("python")
    # A total of 26 bytes have crossed the controller when "read" retires.
    assert reference[2] == 26 / 64
    assert _disconnected("c") == reference

@pytest.mark.parametrize("directional", [False, True])
def test_scalar_cap_survives_resource_binding(directional: bool) -> None:
    hw = replace(resolve_hardware_env("Ascend910_9362"), rate_overlay=EMPTY_SLOT)
    arch = hw.microarch.value
    read = arch.hbm_read_gbps * 1e6
    bus = HbmBusSpec(0, read, arch.hbm_write_gbps * 1e6, arch.hbm_rw_alpha)
    physical = replace(bus, row_r="die:0:hbm_read", row_w="die:0:hbm_write")
    engine = Engine([Resource("die:0:hbm", read)], backend=Slot.of("python"))
    try:
        aliases = {"hbm": "die:0:hbm"}
        leaf = _memory_leaf("shared", ResourceWorkTerms(hbm_read_bytes=read), scalar=True,
                            caps=(PipeCapTerm("hbm_r", read / 4),))
        lowered = lower_leaf_program(leaf, hw).bind_resources(engine.resources)
        if directional:
            engine.add_hbm_bus(physical, base=Slot.of(""))
            aliases[bus.row_r] = physical.row_r
            with pytest.raises(ModelingError, match="cohort_resource_missing"):
                lowered.bind_rank(LeafResourceBinding(engine.resources, aliases, {}))
            aliases[bus.row_w] = physical.row_w
        bound = lowered.bind_rank(LeafResourceBinding(engine.resources, aliases, {}))
        bound.start(engine, "read", engine.submit("start"))
        engine.advance()
        assert engine.now == 4.0
        assert engine.serviced["die:0:hbm"] == (0.0 if directional else read)
        assert engine.delivered["hbm_read@d0"] == read
    finally:
        engine.close()


def _queued(backend: str) -> tuple[float, ...]:
    link = "die:0:sdma"
    engine = Engine([Resource(link, 1.0, policy="fifo"), Resource(_CUBE, 4.0, units=4),
                     Resource(_VECTOR, 4.0, units=4)], backend=Slot.of(backend))
    try:
        holder = engine.submit("copy", {link: 1.0})
        waiter = engine.submit("waiting", {link: 1.0, _CUBE: 2.0, _VECTOR: 1.0},
                               placement={_CUBE: (0, 1), _VECTOR: (0, 1, 2, 3)}, coupled=True)
        routed = engine.submit("routed", {_CUBE: 4.0})
        engine.advance()
        _check_native(engine, backend)
        assert holder.time is not None and waiter.time is not None and routed.time is not None
        assert engine.serviced[link] == 2
        assert engine.serviced[_CUBE] == 6
        return holder.time, waiter.time, routed.time
    finally:
        engine.close()


@_NATIVE
def test_fifo_waiter_cannot_reserve_compute_before_its_copy() -> None:
    assert _queued("python") == _queued("c") == (1.0, 2.0, 1.0)


@_NATIVE
def test_disjoint_transfer_has_identical_rate_with_and_without_a_coupled_peer() -> None:
    for backend in ("python", "c"):
        engine = Engine([Resource(_CUBE, 1.0), Resource(_VECTOR, 7.0)], backend=Slot.of(backend))
        try:
            engine.submit("peer", {_CUBE: 2.0}, coupled=True)
            transfer = engine.submit("transfer", {_VECTOR: 9.0})
            engine.advance()
            _check_native(engine, backend)
            assert transfer.time == 9 / 7
        finally:
            engine.close()


@_NATIVE
def test_unit_tier_does_not_narrow_arena_cohort_size() -> None:
    for backend in ("python", "c"):
        engine = Engine([Resource(_CUBE, 4.0, units=4), Resource(_VECTOR, 4.0, units=4)],
                        backend=Slot.of(backend))
        try:
            engine.submit("wave", {_CUBE: 2.0, _VECTOR: 1.0}, placement={_CUBE: (0, 1)},
                          coupled=True, cohort_size=2**32)
            engine.advance()
            _check_native(engine, backend)
            assert engine.now == 1.0
        finally:
            engine.close()


@_NATIVE
def test_mixed_flow_normalizes_over_all_48_vector_owners() -> None:
    # 24.7 / 48 * 48 differs from the installed rate by one binary64 step.
    # The shared row denominator must use the per-owner span in both engines.
    results = []
    for backend in ("python", "c"):
        engine = Engine([Resource(_CUBE, 1.0), Resource(_VECTOR, 24.7, units=48)],
                        backend=Slot.of(backend))
        try:
            copy = engine.submit("copy", {_VECTOR: 1.0})
            routed = engine.submit("routed", {_CUBE: 8.0, _VECTOR: 1.0}, coupled=True)
            engine.advance()
            _check_native(engine, backend)
            alpha = 24.7 / (24.7 + 1 / 8)
            assert copy.time == pytest.approx(1 / (24.7 * alpha))
            assert routed.time is not None and routed.time >= 8
            results.append((copy.time, routed.time))
        finally:
            engine.close()
    assert results[0] == results[1]
