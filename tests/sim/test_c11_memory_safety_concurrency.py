# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise native Ascend prediction and independent Engine arena lifetimes."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import sys
import weakref
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime import accel_build, accel_loader, accel_terms, accel_waves
from mindie_agent.sim.prediction.runtime.accel_abi import MsimObs
from mindie_agent.sim.prediction.runtime.execution_trace import ExecutionRecorder
from mindie_agent.sim.prediction.runtime.exposed_observer import ServiceGrantObserver
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from tests.sim._support.accel import sku_resources
from tests.sim._support.clean_step import compose_clean_case, evaluate_clean_step

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier1

A2 = "Ascend910B2"
A3 = "Ascend910_9362"
A5 = "Ascend950DT_9582"
SKUS = (A2, A3, A5)
THREADS = 16
TOLERANCE = 1e-6


@pytest.fixture(autouse=True)
def _instrumented_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    if path := os.environ.get("MINDIE_C11_SANITIZER_LIBRARY"):
        library = Path(path)
        compiler = os.environ["MINDIE_C11_SANITIZER_CC"]
        # The shared test conftest resets the ordinary build environment.
        monkeypatch.setenv("MINDIE_CACHE_HOME", str(library.parents[len(accel_build.CACHE_SUBDIR)]))
        monkeypatch.setenv("MINDIE_SIM_CC", compiler)
        # Read the compiler marker seeded before Python was started with ASan.
        accel_build._compiler_identity(compiler, persist=True)
        status = accel_build.build_accel(check_only=True)
        assert status["cache_path"] == path
        assert accel_loader.load_library(status)._name == path


@dataclass(frozen=True, slots=True)
class Shape:
    model: str
    sku: str
    tp: int = 1
    dp: int = 1
    ep: int = 1
    layers: int = 1
    kv_length: int = 65
    batch: int = 1
    sparse: bool = False

    @property
    def sequences(self) -> int | tuple[int, ...]:
        return (self.batch,) + (0,) * (self.dp - 1) if self.sparse else self.batch

    def case(self) -> Case:
        return compose_clean_case(
            self.model, self.sku, admission_mode=_PROBE, tp=self.tp, dp=self.dp, ep=self.ep, pp=1,
            layers=self.layers, max_model_len=self.kv_length,
            max_num_seqs=self.batch, max_num_batched_tokens=self.batch,
            graph_capture_mode="none", mtp_proposal_tokens=0,
            moe_comm_mode="alltoall" if self.sparse else None,
        )


EXTREME_SHAPES = (
    pytest.param(
        Shape("deepseek-v3", A3, tp=8, dp=16, ep=128, layers=4, sparse=True),
        id="a3-deepseek-ep128-idle-replicas",
        # Paired Python+C EP128 full-front-end predictions exceed 30s tier1 budget on ARM workers.
        marks=pytest.mark.case_timeout(90),
    ),
    pytest.param(
        Shape("deepseek-v3", A5, tp=8, dp=32, ep=256, layers=4, sparse=True),
        id="a5-deepseek-ep256-idle-replicas",
        # Two full EP256 predictions include transport planning and per-rank
        # rooflines. The second replay alone crosses 90 s elapsed on ARM CI.
        marks=pytest.mark.case_timeout(180),
    ),
    *(
        pytest.param(
            Shape("deepseek-v4-flash-0731", A5, tp=4, ep=4, layers=3, kv_length=length),
            id=f"a5-deepseek-kv{length}",
        )
        for length in (131072, 262144, 524288, 1048576)
    ),
    *(
        pytest.param(
            Shape("qwen3-30b-a3b", A5, tp=4, ep=4, kv_length=33, batch=batch),
            id=f"a5-qwen-batch{batch}",
            # The largest admission shape runs the full Python and C pipelines.
            marks=pytest.mark.case_timeout(90) if batch == 4096 else (),
        )
        for batch in (32, 256, 1024, 4096)
    ),
)


@dataclass(frozen=True, slots=True)
class Observation:
    counts: tuple[int, ...]
    names: tuple[str, ...]
    numbers: tuple[float, ...]

    def compare(self, other: Observation) -> None:
        assert (self.counts, self.names) == (other.counts, other.names)
        assert all(math.isfinite(value) for value in (*self.numbers, *other.numbers))
        assert tuple(map(float.hex, self.numbers)) == tuple(map(float.hex, other.numbers))


def _assert_backend(status: Mapping[str, object], backend: str) -> None:
    if backend == "c":
        assert status["accel_backend"] == "c_native", status
        native_steps = status["native_steps"]
        assert isinstance(native_steps, int) and native_steps > 0, status
        expected_path = os.environ.get("MINDIE_C11_SANITIZER_LIBRARY")
        assert (status["cache_path"] == expected_path) if expected_path else bool(status["cache_path"]), status
    else:
        assert status["accel_backend"] == "python", status
        assert status["native_steps"] == 0, status


def _prediction(case: Case, shape: Shape, backend: str) -> Observation:
    # kv_length includes this decode query, including at the 1M catalog limit.
    request = StepRequest(
        "decode", tokens=1, context=shape.kv_length - 1,
        sequences=shape.sequences, scope="body", admission_mode=_PROBE,
    )
    accel_status: dict[str, object] = {}
    step = evaluate_clean_step(case, request, accel_status_out=accel_status)
    _assert_backend(accel_status, backend)
    receipt = step.evaluated_origin
    assert receipt.summary.step_span_ns > 0 and receipt.kernels
    assert receipt.memory.fits_hbm, receipt.memory
    rows = tuple(
        sum(view.q_len for view in views if not view.padding)
        for _, views in sorted(step.physical_plan.requests_by_replica)
    )
    expected_rows = shape.sequences if isinstance(shape.sequences, tuple) else (shape.batch,) * shape.dp
    assert rows == expected_rows, (rows, expected_rows)
    kernel_ids = tuple(f"{k.occurrence_key[0]}:{k.occurrence_key[-1]}" for k in receipt.kernels)
    return Observation(
        (len(receipt.kernels), *rows),
        kernel_ids,
        (
            float(receipt.summary.step_span_ns),
            *(float(k.duration_ns) for k in receipt.kernels),
        ),
    )


def _schedule(
    sku: str, width: int, backend: str, *, explicit_close: bool = True,
) -> tuple[Observation, weakref.ReferenceType[Engine]]:
    resources = sku_resources(sku)
    cube, vector = resources[:2]
    engine = Engine(resources, backend=Slot.of(backend))
    reference = weakref.ref(engine)
    events = []
    try:
        for wave, count in enumerate((width, max(4, width // 2))):
            start = engine.now
            ready = engine.submit(f"wave{wave}:dispatch")
            events.append(ready)
            for index in range(count):
                # Paired AIC/AIV slices overlap in two groups. Burst schedules
                # outgrow the placement, link, ready, release and edge pools.
                begin = (index % 2) * (cube.units // 4)
                end = begin + cube.units // 2
                ratio = vector.units // cube.units
                events.append(engine.submit(
                    f"wave{wave}:compute{index}",
                    {"cube": cube.rate / 16, "vector": vector.rate / 32},
                    coupled=True, after=(ready,), release=start + (index % 4) / 64,
                    placement={"cube": tuple(range(begin, end)),
                               "vector": tuple(range(begin * ratio, end * ratio))},
                ))
            engine.advance()
            assert ready.started == ready.time == start
            assert engine.completed_count == len(events)

        status = engine.accel_status()
        _assert_backend(status, backend)
        assert status["mirrored_live"] == 0
        if backend == "c" and (path := os.environ.get("MINDIE_C11_SANITIZER_LIBRARY")):
            assert status["cache_path"] == path
        assert all(event.done for event in events)
        names = tuple(sorted(engine.resources))
        event_times: list[float] = []
        for event in events:
            assert event.started is not None and event.time is not None
            event_times.extend((float(event.started), float(event.time)))
        numbers = (
            float(engine.now),
            *event_times,
            *(float(value) for name in names for value in (
                engine.serviced[name], engine.busy_ms[name],
            )),
        )
        return Observation((engine.completed_count,), names, numbers), reference
    finally:
        if explicit_close:
            engine.close()


@pytest.mark.parametrize("shape", EXTREME_SHAPES)
def test_predict_extreme_ascend_shapes(shape: Shape, monkeypatch: pytest.MonkeyPatch) -> None:
    case = shape.case()
    assert case.runtime.parallel.ep == shape.ep
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    reference = _prediction(case, shape, "python")
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "c")
    _prediction(case, shape, "c").compare(reference)


@pytest.mark.parametrize("sku", SKUS)
def test_engine_schedule_parity(sku: str) -> None:
    reference, _ = _schedule(sku, 320, "python")
    actual, _ = _schedule(sku, 320, "c")
    actual.compare(reference)


# Sixteen concurrent C-native predict+schedule threads contend on ARM workers.
@pytest.mark.case_timeout(90)
def test_sixteen_threads_predict_and_advance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "c")
    shapes = tuple(
        Shape("qwen3-30b-a3b", sku, tp=2, ep=2, batch=batch)
        for sku, batch in zip((A3, A5, A5), (1, 2, 4), strict=True)
    )
    cases = tuple(shape.case() for shape in shapes)
    widths = (64, 72, 80)
    predicted = tuple(
        _prediction(case, shape, "c") for case, shape in zip(cases, shapes, strict=True)
    )
    scheduled = tuple(
        _schedule(sku, width, "c")[0] for sku, width in zip(SKUS, widths, strict=True)
    )
    barrier = Barrier(THREADS, timeout=30)

    def exercise(worker: int) -> None:
        for turn in range(2):
            choice = (worker + turn) % len(shapes)
            barrier.wait()
            if worker % 2:
                observation, _ = _schedule(SKUS[choice], widths[choice], "c")
                prediction = _prediction(cases[choice], shapes[choice], "c")
            else:
                prediction = _prediction(cases[choice], shapes[choice], "c")
                observation, _ = _schedule(SKUS[choice], widths[choice], "c")
            prediction.compare(predicted[choice])
            observation.compare(scheduled[choice])

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [pool.submit(exercise, worker) for worker in range(THREADS)]
        for future in futures:
            future.result()


def _rss_bytes() -> int:
    resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


# 256 C-native arena lifecycle cycles with periodic gc.collect() exceed 30s under load.
@pytest.mark.case_timeout(90)
def test_engine_arena_growth_reuse_close_and_gc() -> None:
    # Warm the allocator, including ASan quarantine, before sampling current RSS.
    # A lost arena grows by multiple MiB per cycle, so a 64 MiB budget across
    # both measured windows allows allocator slack and still detects gross leaks.
    rss: list[int] = []
    observations: dict[tuple[str, int], Observation] = {}
    for first, last in ((0, 64), (64, 160), (160, 256)):
        references = []
        for index in range(first, last):
            sku = SKUS[index % len(SKUS)]
            width = 320 if index % 32 == 0 else 8
            observed, reference = _schedule(sku, width, "c", explicit_close=index % 8 != 7)
            observed.compare(observations.setdefault((sku, width), observed))
            references.append(reference)
            if index % 8 == 7:
                gc.collect()
        assert all(reference() is None for reference in references)
        if sys.platform == "linux":
            rss.append(_rss_bytes())
    if rss:
        assert max(rss[1:]) - rss[0] <= 64 * 1024**2, rss


def _minimal_wave_plan(work: float) -> accel_terms.PackedWavePlan:
    i32, u8, dbl = ctypes.c_int32, ctypes.c_uint8, ctypes.c_double
    arrays: dict[str, ctypes.Array[Any]] = {
        "wave_wsig": (i32 * 1)(0),
        "core_res_off": (i32 * 2)(0, 1),
        "core_res_units": (i32 * 1)(0),
        "wsig_prun_off": (i32 * 1)(0),
        "wsig_prun_len": (i32 * 1)(1),
        "wsig_drain_phase": (i32 * 1)(-1),
        "prun_phase": (i32 * 1)(0),
        "prun_count": (i32 * 1)(1),
        "phase_stage_off": (i32 * 1)(0),
        "phase_stage_len": (i32 * 1)(1),
        "phase_stages": (i32 * 1)(0),
        "st_name_id": (i32 * 1)(0),
        "st_coupled": (u8 * 1)(0),
        "st_latency": (dbl * 1)(0.0),
        "st_link_off": (i32 * 1)(0),
        "st_link_len": (i32 * 1)(1),
        "st_after_off": (i32 * 1)(0),
        "st_after_len": (i32 * 1)(0),
        "st_prev_off": (i32 * 1)(0),
        "st_prev_len": (i32 * 1)(0),
        "st_deliv_off": (i32 * 1)(0),
        "st_deliv_len": (i32 * 1)(0),
        "lnk_res": (i32 * 1)(0),
        "lnk_work": (dbl * 1)(work),
        "lnk_cap": (dbl * 1)(math.inf),
        "lnk_placed": (u8 * 1)(0),
    }
    struct = accel_terms.MsimWavePlan(
        n_cores=1, n_waves=1, n_wsigs=1, n_phases=1, n_stages=1,
        n_name_ids=1, n_counters=0, slots_depth=2,
        max_steps=accel_terms.WAVE_DEFAULT_MAX_STEPS,
        n_pruns=1, n_phase_stages=1, n_plinks=1,
        n_pafter=0, n_pprev=0, n_pdelivs=0, n_core_units=1,
        **arrays,
    )
    return accel_terms.PackedWavePlan(
        struct=struct,
        buffers=tuple(arrays.values()),
        res_names=("cube",),
        counter_names=(),
        active_cores=(0,),
        digest=f"h3-wave-{work.hex()}".encode(),
        res_units=(1,),
        res_policies=("fair",),
    )


def test_engine_close_releases_periodic_wave_arena_immediately() -> None:
    engine = Engine([Resource("cube", 1.0, units=1)], backend=Slot.of("c"), trace_limit=0)
    plan = _minimal_wave_plan(2.5)
    result = accel_waves.run_native_periodic_waves(engine, plan)
    assert result.present
    assert math.isclose(result.value[0], 2.5, rel_tol=0.0, abs_tol=TOLERANCE)
    backend = engine._accel.value if engine._accel.present else None
    assert backend is not None
    arena = backend.wave_arena.value
    assert not arena.closed
    engine.close()
    assert not backend.wave_arena.present and arena.closed


def test_periodic_wave_contexts_are_isolated_across_concurrent_engines() -> None:
    plan_count = 36
    plans = tuple(_minimal_wave_plan(float(index + 1)) for index in range(plan_count))
    barrier = Barrier(THREADS, timeout=30)

    def exercise(worker: int) -> None:
        engine = Engine([Resource("cube", 1.0, units=1)], backend=Slot.of("c"), trace_limit=0)
        try:
            barrier.wait()
            for step in range(plan_count * 2):
                idx = (worker * 3 + step) % plan_count
                result = accel_waves.run_native_periodic_waves(engine, plans[idx])
                assert result.present
                assert math.isclose(result.value[0], float(idx + 1), rel_tol=0.0, abs_tol=TOLERANCE)
        finally:
            engine.close()

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [pool.submit(exercise, worker) for worker in range(THREADS)]
        for future in futures:
            future.result()


def test_execution_stream_reuses_drained_space_without_splitting_owners() -> None:
    engine = Engine([Resource("cube", 8.0, units=8)], backend=Slot.of("c"))
    try:
        engine.attach_wave_recorder(ExecutionRecorder(""), byte_budget=ctypes.sizeof(MsimObs))
        for _ in range(16):
            engine.submit("work", {"cube": 0.125})
            engine.advance()
        trace = engine.execution_trace()
        assert engine.accel_status()["native_steps"] == 16
        assert engine.accel_status()["obs_overflow_count"] == 0
        assert len(trace.tasks) == 16
        assert all(len(task.grants) == 1 and task.grants[0].delivered == 0.125 for task in trace.tasks)
    finally:
        engine.close()


def test_diagnostic_budget_remains_cumulative_across_drains() -> None:
    engine = Engine([Resource("cube", 1.0)], backend=Slot.of("c"))
    try:
        observer = ServiceGrantObserver()
        observer.current_node_idx = Slot.of(1)
        engine.attach_wave_recorder(observer, byte_budget=ctypes.sizeof(MsimObs))
        for _ in range(3):
            engine.submit("work", {"cube": 1.0})
            engine.advance()
        assert engine.accel_status()["obs_overflow_count"] == 2
        assert observer.grants == [(0.0, 1.0, "cube", 1, 1.0)]
    finally:
        engine.close()


def test_trace_paths_reject_invalid_offsets_cycles_and_overflow() -> None:
    _, lib = accel_loader.load_accel_cdll()
    out = (ctypes.c_uint64 * 5)()
    limit = (1 << 64) - 1
    for words in (
        (1, 1, 1, 1, 2, 1, 0),  # bad predecessor offset
        (1, 1, 1, 1, 0, 1, 1),  # self edge
        (1, 1, 1, 1, 0, 1, limit),  # source outside trace
        (2, 1, 1, 1, 0, 1, 0),  # solo exceeds observed
        (1, 1, limit, 1, 0, 1, 0),  # observed path exceeds wire
    ):
        data = (ctypes.c_uint64 * len(words))(*words)
        assert lib.msim_trace_paths(2, data, len(data), out, len(out)) != 0
    valid = (ctypes.c_uint64 * 7)(1, 1, 2, 2, 0, 1, 0)
    assert lib.msim_trace_paths(2, valid, len(valid) - 1, out, len(out)) != 0
    assert lib.msim_trace_paths(2, valid, len(valid), out, len(out) - 1) != 0
    assert lib.msim_trace_paths(2, valid, len(valid), out, len(out)) == 0
    assert tuple(out) == (2, 4, 2, 1, 0)
