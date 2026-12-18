# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""2D (context x batch) linearity sweep harness feeding LinearityEnvelopeGate."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from mindie_agent.contracts.kernel import LinearityEnvelopeGate, LinearityPoint
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    DEFAULT_A5_L2_BYTES,
    _evict_l2_cache,
    _make_l2_eviction_pair,
    _require_npu_runtime,
    _try_acl_l2_flush,
)

DEFAULT_MIN_LINEARITY_NEIGHBOR_RATIO: float = 0.75


@dataclass(frozen=True, slots=True)
class LinearitySweepSummary:
    gate: LinearityEnvelopeGate
    points: tuple[LinearityPoint, ...]
    achieved_cold_l2: bool = False

    def to_universal_points(self) -> list[dict[str, object]]:
        """Serialize points in the exact list schema consumed by evaluate_universal_bench()."""
        return [
            {
                "context": p.context,
                "batch": p.batch,
                "measured_us": p.measured_us,
                "baseline_us": p.baseline_us,
                "floor_us": p.floor_us,
                "fell_back": p.fell_back,
                "variant": p.variant,
                "baseline_measured": p.baseline_measured,
            }
            for p in self.points
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "gate": asdict(self.gate),
            "points": self.to_universal_points(),
            "achieved_cold_l2": self.achieved_cold_l2,
        }


@dataclass(frozen=True, slots=True)
class NpuLinearityRunner:
    """Per-(context, batch) executable kernel bundle returned by kernel_runner_factory."""

    candidate_fn: Callable[[], object]
    baseline_fn: Callable[[], object] | None = None
    used_fallback: Callable[[], bool] | bool = False
    variant: str = ""


def build_2d_grid(
    contexts: Sequence[int],
    batches: Sequence[int],
    *,
    boundary_neighbors: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[int, int], ...]:
    """Build a deterministic deduplicated 2D (context, batch) coordinate grid including tile/switch boundaries."""
    if not contexts or not batches:
        raise ValueError("nonempty contexts and batches required")
    coords: set[tuple[int, int]] = set()
    for ctx in contexts:
        for bs in batches:
            if type(ctx) is not int or ctx < 0 or type(bs) is not int or bs < 1:
                raise ValueError(f"invalid (context, batch) grid point: ({ctx!r}, {bs!r})")
            coords.add((ctx, bs))
    for ctx, bs in boundary_neighbors:
        if type(ctx) is not int or ctx < 0 or type(bs) is not int or bs < 1:
            raise ValueError(f"invalid boundary neighbor point: ({ctx!r}, {bs!r})")
        coords.add((ctx, bs))
    return tuple(sorted(coords))


def run_linearity_sweep(
    grid: Sequence[tuple[int, int]],
    measure_fn: Callable[[int, int], LinearityPoint],
    *,
    min_neighbor_ratio: float = DEFAULT_MIN_LINEARITY_NEIGHBOR_RATIO,
    require_baseline: bool = True,
) -> LinearitySweepSummary:
    """Measure every (context, batch) point and evaluate the 2D linearity envelope gate."""
    from mindie_agent.kernel.evaluate import evaluate_linearity

    points = tuple(measure_fn(ctx, bs) for ctx, bs in grid)
    gate = evaluate_linearity(
        points, min_neighbor_ratio=min_neighbor_ratio, require_baseline=require_baseline,
    )
    return LinearitySweepSummary(gate=gate, points=points)


def _normalize_runner(raw: object) -> NpuLinearityRunner:
    match raw:
        case NpuLinearityRunner():
            return raw
        case Mapping():
            if "candidate_fn" not in raw or not callable(raw["candidate_fn"]):
                raise TypeError("runner mapping must provide callable 'candidate_fn'")
            base = raw.get("baseline_fn", None)
            if base is not None and not callable(base):
                raise TypeError("runner mapping 'baseline_fn' must be callable or None")
            fb = raw.get("used_fallback", False)
            var = str(raw["variant"]) if "variant" in raw else ""
            return NpuLinearityRunner(candidate_fn=raw["candidate_fn"], baseline_fn=base, used_fallback=fb, variant=var)
        case tuple():
            if not 1 <= len(raw) <= 4 or not callable(raw[0]):
                raise TypeError("runner tuple must be (candidate_fn[, baseline_fn[, used_fallback[, variant]]])")
            cand = raw[0]
            base = raw[1] if len(raw) >= 2 else None
            if base is not None and not callable(base):
                raise TypeError("runner tuple baseline_fn must be callable or None")
            fb = raw[2] if len(raw) >= 3 else False
            var = str(raw[3]) if len(raw) >= 4 else ""
            return NpuLinearityRunner(candidate_fn=cand, baseline_fn=base, used_fallback=fb, variant=var)
        case _ if callable(raw):
            return NpuLinearityRunner(candidate_fn=raw)
        case _:
            raise TypeError(
                "kernel_runner_factory must return NpuLinearityRunner, callable, mapping, or (candidate_fn, ...) tuple"
            )


def _probe_any_fell_back(probes: Sequence[Callable[[], bool] | bool]) -> bool:
    for probe in probes:
        if callable(probe):
            if bool(probe()):
                return True
        elif bool(probe):
            return True
    return False


_MAX_SWEEP_RING_BYTES: int = 1280 * 1024 * 1024
_MAX_SWEEP_RING_SLOTS: int = 12


def _measure_runner_ring_us(
    torch_mod: Any,
    fns: Sequence[Callable[[], object]],
    *,
    iters: int,
    warmup: int,
    use_npu_graph: bool,
    cold_l2: bool,
    eviction_pair: tuple[Any, Any] | None,
    use_acl_flush: bool,
    flush_each_pass: bool = False,
    fallback_probes: Sequence[Callable[[], bool] | bool] = (),
) -> tuple[float, bool]:
    """Measure median per-invocation latency (us) and aggregate fallback state across all runners/repeats."""
    graphs: list[Any] = []
    any_fell_back = _probe_any_fell_back(fallback_probes)
    try:
        if use_npu_graph:
            stream = torch_mod.npu.Stream()
            with torch_mod.npu.stream(stream):
                for _ in range(max(2, warmup)):
                    fns[0]()
            stream.synchronize()
            any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)
            for fn in fns:
                g = torch_mod.npu.NPUGraph()
                with torch_mod.npu.graph(g, stream=stream):
                    fn()
                graphs.append(g)
            torch_mod.npu.synchronize()
            any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)

            blocks = max(5, min(iters, 10))
            passes = max(1, math.ceil(max(6, iters) / len(graphs)))
            samples_us: list[float] = []
            for _ in range(blocks):
                if cold_l2 and flush_each_pass:
                    pass_times: list[float] = []
                    for _ in range(passes):
                        _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
                        start = torch_mod.npu.Event(enable_timing=True)
                        end = torch_mod.npu.Event(enable_timing=True)
                        start.record()
                        for g in graphs:
                            g.replay()
                        end.record()
                        torch_mod.npu.synchronize()
                        any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)
                        pass_times.append(float(start.elapsed_time(end)) * 1000.0 / float(len(graphs)))
                    samples_us.append(float(statistics.median(pass_times)))
                else:
                    if cold_l2:
                        _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
                    start = torch_mod.npu.Event(enable_timing=True)
                    end = torch_mod.npu.Event(enable_timing=True)
                    start.record()
                    for _ in range(passes):
                        for g in graphs:
                            g.replay()
                    end.record()
                    torch_mod.npu.synchronize()
                    any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)
                    samples_us.append(float(start.elapsed_time(end)) * 1000.0 / float(len(graphs) * passes))
            return float(statistics.median(samples_us)), any_fell_back

        for _ in range(max(2, warmup)):
            fns[0]()
        torch_mod.npu.synchronize()
        any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)
        samples_us = []
        ring_len = len(fns)
        for i in range(iters):
            if cold_l2:
                _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
            start = torch_mod.npu.Event(enable_timing=True)
            end = torch_mod.npu.Event(enable_timing=True)
            start.record()
            fns[i % ring_len]()
            end.record()
            torch_mod.npu.synchronize()
            any_fell_back = any_fell_back or _probe_any_fell_back(fallback_probes)
            samples_us.append(float(start.elapsed_time(end)) * 1000.0)
        return float(statistics.median(samples_us)), any_fell_back
    finally:
        graphs.clear()


def sweep_npu_2d_linearity(
    contexts: Sequence[int],
    batches: Sequence[int],
    kernel_runner_factory: Callable[[int, int], object],
    *,
    floor_us_fn: Callable[[int, int], float],
    boundary_neighbors: Sequence[tuple[int, int]] = (),
    iters: int = 15,
    warmup: int = 5,
    use_npu_graph: bool = True,
    cold_l2: bool = True,
    l2_bytes: int = DEFAULT_A5_L2_BYTES,
    min_neighbor_ratio: float = DEFAULT_MIN_LINEARITY_NEIGHBOR_RATIO,
    max_regression_ratio: float = 1.01,
    require_baseline: bool = True,
) -> LinearitySweepSummary:
    """Benchmark a real NPU kernel across a 2D (context x batch) grid and evaluate LinearityEnvelopeGate."""
    from mindie_agent.kernel.evaluate import evaluate_linearity

    grid = build_2d_grid(contexts, batches, boundary_neighbors=boundary_neighbors)
    if len(grid) < 2:
        raise ValueError("at least two (context, batch) points are required for 2D linearity sweeping")
    if type(iters) is not int or iters < 1:
        raise ValueError(f"iters must be a positive integer, got {iters!r}")
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
    if type(l2_bytes) is not int or l2_bytes < 1:
        raise ValueError(f"l2_bytes must be a positive integer, got {l2_bytes!r}")

    torch_mod, _torch_npu = _require_npu_runtime()
    acl_ok = False
    eviction_pair: tuple[Any, Any] | None = None
    if cold_l2:
        acl_ok, _rc, _err = _try_acl_l2_flush()
        eviction_pair = _make_l2_eviction_pair(torch_mod, l2_bytes)

    points: list[LinearityPoint] = []
    all_cold_l2 = cold_l2
    try:
        for ctx, bs in grid:
            runners: list[NpuLinearityRunner] = []
            try:
                mem_before = int(torch_mod.npu.memory_allocated())
                first = _normalize_runner(kernel_runner_factory(ctx, bs))
                has_baseline = first.baseline_fn is not None
                runners.append(first)
                if cold_l2:
                    mem_delta = max(int(torch_mod.npu.memory_allocated()) - mem_before, 0)
                    if mem_delta > 0:
                        target_bytes = 3 * l2_bytes
                        desired_slots = max(1, math.ceil(target_bytes / mem_delta))
                        max_slots = _MAX_SWEEP_RING_BYTES // mem_delta
                        ring_slots = max(1, min(desired_slots, max_slots, _MAX_SWEEP_RING_SLOTS))
                    else:
                        ring_slots = 1
                    for _ in range(1, ring_slots):
                        slot_runner = _normalize_runner(kernel_runner_factory(ctx, bs))
                        if (slot_runner.baseline_fn is not None) != has_baseline:
                            raise ValueError(
                                f"inconsistent baseline_fn presence across ring slots at (context={ctx}, batch={bs})"
                            )
                        runners.append(slot_runner)

                ring_unique_bytes = max(int(torch_mod.npu.memory_allocated()) - mem_before, 0)
                ring_exceeds_l2 = len(runners) >= 2 and ring_unique_bytes >= 2 * l2_bytes
                flush_each_pass = cold_l2 and (not ring_exceeds_l2)
                if cold_l2 and not (ring_exceeds_l2 or acl_ok or eviction_pair is not None):
                    all_cold_l2 = False

                cand_fns = tuple(r.candidate_fn for r in runners)
                fallback_probes = tuple(r.used_fallback for r in runners)
                measured_us, fell_back = _measure_runner_ring_us(
                    torch_mod,
                    cand_fns,
                    iters=iters,
                    warmup=warmup,
                    use_npu_graph=use_npu_graph,
                    cold_l2=cold_l2,
                    eviction_pair=eviction_pair,
                    use_acl_flush=acl_ok,
                    flush_each_pass=flush_each_pass,
                    fallback_probes=fallback_probes,
                )
                baseline_us: float | None = None
                if has_baseline:
                    base_fns = tuple(r.baseline_fn for r in runners if r.baseline_fn is not None)
                    baseline_us, _ = _measure_runner_ring_us(
                        torch_mod,
                        base_fns,
                        iters=iters,
                        warmup=warmup,
                        use_npu_graph=use_npu_graph,
                        cold_l2=cold_l2,
                        eviction_pair=eviction_pair,
                        use_acl_flush=acl_ok,
                        flush_each_pass=flush_each_pass,
                    )
                floor_us = float(floor_us_fn(ctx, bs))
                if not math.isfinite(floor_us) or floor_us <= 0:
                    raise ValueError(f"floor_us_fn({ctx}, {bs}) returned invalid floor {floor_us!r}")
                points.append(
                    LinearityPoint(
                        context=ctx,
                        batch=bs,
                        measured_us=measured_us,
                        baseline_us=baseline_us,
                        floor_us=floor_us,
                        fell_back=fell_back,
                        variant=first.variant,
                        baseline_measured=has_baseline,
                    )
                )
            finally:
                runners.clear()
                torch_mod.npu.empty_cache()
    finally:
        eviction_pair = None
        torch_mod.npu.empty_cache()

    gate = evaluate_linearity(
        points,
        min_neighbor_ratio=min_neighbor_ratio,
        max_regression_ratio=max_regression_ratio,
        require_baseline=require_baseline,
    )
    return LinearitySweepSummary(gate=gate, points=tuple(points), achieved_cold_l2=all_cold_l2)
