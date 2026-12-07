# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execution coalescing, stage folding, and floor-parallel program execution.

[Role] Inline pure wrapper stages, fold zero-work acquire/free wrappers and
  strictly serial integer compute chains, execute ``_FloorParallelProgram``,
  and expose ``is_pure_static_program`` and ``coalesce_execution_program``.
[Invariants] Folding conserves every resource total, buffer grant/release,
  and completion instant; uncoupled stages mixing placed and unplaced work
  never remain coalesced into distorted fair shares.
[Timeouts & Locks] Materialization windows are bounded by
  ``PIPELINE_COHORT_WINDOW`` and ``unroll_limit``; no I/O or locks.
[Side-Effect Policy] Pure program transformation; ``_FloorParallelProgram``
  submits tasks only to the caller's ``Engine``.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypeGuard, overload, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime

from ..engine import Allocation, Engine, Event
from .lowering import coalesce_programs
from .pipeline import PIPELINE_COHORT_WINDOW, PipelineProgram
from .stages import (
    _COMPILED_CACHE_LIMIT,
    PIPELINE_UNROLL_LIMIT,
    KernelProgram,
    NativeProgram,
    ParallelProgram,
    Program,
    Stage,
    _compile_leaf_kernel_ops,
    _compiled_cache,
    _CompiledOp,
    _declares_no_work,
    _is_pure_root_delay,
    _run_compiled_ops,
)

if TYPE_CHECKING:
    from .invocation import _FloorJoinProgram
    from .lowering import _SignatureMemo

_EXACT_INT_SUM_LIMIT = 4e15


class _MergePrograms(Protocol):
    def __call__(
        self, programs: Sequence[Program], *, widen_pipelines: bool, _sig_memo: _SignatureMemo,
    ) -> tuple[Program, ...]: ...


_merge_programs: _MergePrograms = coalesce_programs


@runtime_checkable
class _QueuedStore(Protocol):
    outstanding: int
    granule_bytes: int
    rows: int
    cols: int


def _is_empty_queued_store(program: Program) -> bool:
    if type(program).__name__ != "QueuedStore":
        return False
    # The queued-store declaration publishes these four counters. The defaults
    # also preserve the call boundary for legacy partial declarations.
    if TYPE_CHECKING:
        assert isinstance(program, _QueuedStore)
    outstanding = 0
    with suppress(AttributeError):
        outstanding = program.outstanding
    if int(outstanding) < 1:
        return False
    granule_bytes = 0
    with suppress(AttributeError):
        granule_bytes = program.granule_bytes
    if int(granule_bytes) < 1:
        return False
    rows = 1
    with suppress(AttributeError):
        rows = program.rows
    rows = int(rows)
    cols = 1
    with suppress(AttributeError):
        cols = program.cols
    return rows * int(cols) == 0


def _inline_wrapper_stages(
    stages: Sequence[Stage], *, protected_names: Collection[str] = (),
) -> tuple[Stage, ...]:
    sink_alias: dict[str, str] = {}
    out: list[Stage] = []
    for stage in stages:
        if sink_alias:
            after = tuple(sink_alias.get(d, d) for d in stage.after)
            prev = tuple(sink_alias.get(d, d) for d in stage.previous)
            if after != stage.after or prev != stage.previous:
                stage = replace(stage, after=after, previous=prev)
        if (
            stage.name not in protected_names
            and stage.program.present and isinstance(stage.program.value, KernelProgram)
            and stage.program.value.minimum_ms == 0.0
            and not stage.work and not stage.caps and not stage.acquire and not stage.free
            and stage.latency <= 0.0 and not stage.placement
            and not stage.previous and not stage.keep_empty and not stage.fragment.present
        ):
            inner = stage.program.value.stages
            if inner and not any(
                s.acquire or s.free or s.previous or s.keep_empty or s.fragment.present
                for s in inner
            ):
                consumed = {d for s in inner for d in s.after}
                sinks = [s.name for s in inner if s.name not in consumed]
                if len(sinks) == 1:
                    prefix = stage.name
                    for inner_stage in inner:
                        s_after = (
                            tuple(f"{prefix}:{d}" for d in inner_stage.after)
                            if inner_stage.after else stage.after
                        )
                        out.append(replace(
                            inner_stage, name=f"{prefix}:{inner_stage.name}", after=s_after
                        ))
                    sink_alias[prefix] = f"{prefix}:{sinks[0]}"
                    continue
        out.append(stage)
    return tuple(out)


@dataclass(frozen=True)
class _FloorParallelProgram:
    """Parallel cohort program with a single floor-released completion join."""

    programs: tuple[Program, ...]
    minimum_ms: float
    single_body: bool = False

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        if ready.time is None:
            from mindie_agent.sim.schema.invocation import InvocationTiming

            from .invocation import InvocationProgram
            return InvocationProgram(
                self.programs[0] if self.single_body else ParallelProgram(self.programs),
                InvocationTiming(minimum_ms=self.minimum_ms),
            ).start(engine, name, ready, owner=owner)
        comp_cache = _compiled_cache(engine)
        if comp_cache is not None:
            hit = comp_cache.get(id(self))
            if hit is not None and hit[0] is self:
                plan = hit[1]
            else:
                all_ops: list[_CompiledOp] = []
                branch_sinks: list[int] = []
                next_slot, ok, any_root_delay = 1, True, False
                for index, program in enumerate(self.programs):
                    if not isinstance(program, KernelProgram):
                        ok = False
                        break
                    g_pref = ":body" if self.single_body else f":group{index}"
                    compiled = _compile_leaf_kernel_ops(engine, program, g_pref, next_slot)
                    if compiled is None:
                        ok = False
                        break
                    b_ops, b_sink, next_slot, _had, hrd = compiled
                    if hrd:
                        any_root_delay = True
                    all_ops.extend(b_ops)
                    branch_sinks.append(b_sink)
                plan = (tuple(all_ops), tuple(branch_sinks), any_root_delay) if ok else False
                if len(comp_cache) >= _COMPILED_CACHE_LIMIT:
                    comp_cache.clear()
                comp_cache[id(self)] = (self, plan)
            if plan is not False:
                if TYPE_CHECKING:
                    assert len(plan) == 3 and isinstance(plan[1], tuple)
                plan_ops, sink_slots, any_root_delay = plan
                if not any_root_delay or (
                    (not engine._trace_maxlen or engine._compact_step)
                    and not engine._periodic_runs and not engine.occurrence_metrics
                ):
                    ev = _run_compiled_ops(engine, name, ready, owner, plan_ops) if plan_ops else [ready]
                    n_sinks = len(sink_slots)
                    after_events: Event | tuple[Event, ...]
                    if n_sinks == 1:
                        after_events = ev[sink_slots[0]]
                    elif n_sinks == 2:
                        after_events = (ev[sink_slots[0]], ev[sink_slots[1]])
                    elif n_sinks:
                        after_events = tuple(ev[s] for s in sink_slots)
                    else:
                        after_events = ready
                    return engine._submit_prepared(
                        engine._empty_task, name + ":complete",
                        after=after_events, release=ready.time + self.minimum_ms, owner=owner,
                    )
        if self.single_body:
            body_ev = self.programs[0].start(engine, f"{name}:body", ready, owner=owner)
            return engine.submit(
                name + ":complete", after=(body_ev,),
                release=ready.time + self.minimum_ms, owner=owner,
            )
        events = tuple(
            program.start(engine, f"{name}:group{index}", ready, owner=owner)
            for index, program in enumerate(self.programs)
        )
        return engine.submit(
            name + ":complete", after=events or (ready,),
            release=ready.time + self.minimum_ms, owner=owner,
        )


def _fold_kernel_stages(
    stages: tuple[Stage, ...],
    *,
    protected_names: AbstractSet[str] = frozenset(),
    fair_resources: AbstractSet[str] | None = None,
) -> tuple[Stage, ...]:
    """Fold zero-work acquire/free wrappers and verified-fair serial integer compute chains in O(S)."""
    if len(stages) < 2 or any(s.previous or s.previous_lags or s.keep_empty or s.fragment.present for s in stages):
        return stages
    if fair_resources is None and not any(s.acquire or s.free for s in stages):
        return stages
    cur: list[Stage | None] = list(stages)
    consumers: dict[str, list[int]] = {}
    by_name: dict[str, int] = {}
    for idx, stage in enumerate(stages):
        if stage.name in by_name:
            return stages
        by_name[stage.name] = idx
        consumers[stage.name] = []
    for idx, stage in enumerate(stages):
        for dep in stage.after:
            if dep in consumers:
                consumers[dep].append(idx)
    worklist: deque[int] = deque(range(len(cur)))
    in_queue: set[int] = set(worklist)

    def _enqueue(i: int) -> None:
        if cur[i] is not None and i not in in_queue:
            in_queue.add(i)
            worklist.append(i)

    while worklist:
        idx = worklist.popleft()
        in_queue.discard(idx)
        s = cur[idx]
        if s is None:
            continue
        empty_ctrl = (
            not s.program.present and not any(s.work.values()) and not any(s.caps.values())
            and s.latency <= 0.0 and not s.coupled and s.priority == 0
            and not s.metadata and not s.deliveries
        )
        s_cons = consumers[s.name]
        if (
            empty_ctrl and s.name not in protected_names
            and s.acquire and not s.free and len(s_cons) == 1
        ):
            succ_idx = s_cons[0]
            succ = cur[succ_idx]
            if succ is not None and not succ.program.present and succ.after == (s.name,) and not succ.acquire:
                cur[succ_idx] = replace(succ, after=s.after, acquire=s.acquire)
                cur[idx] = None
                for dep in s.after:
                    if dep in consumers:
                        consumers[dep] = [succ_idx if c == idx else c for c in consumers[dep]]
                        _enqueue(by_name[dep])
                consumers.pop(s.name, None)
                _enqueue(succ_idx)
                continue
        if (
            empty_ctrl and s.name not in protected_names
            and s.free and not s.acquire and not s_cons
            and len(s.after) == 1 and s.after[0] in by_name
        ):
            pred_idx = by_name[s.after[0]]
            pred = cur[pred_idx]
            if (
                pred is not None and not pred.program.present
                and consumers[pred.name] == [idx]
                and not any(x.name in {y.name for y in pred.free} for x in s.free)
            ):
                cur[pred_idx] = replace(pred, free=pred.free + s.free)
                cur[idx] = None
                consumers[pred.name] = []
                consumers.pop(s.name, None)
                _enqueue(pred_idx)
                continue
        if (
            fair_resources is not None
            and not s.program.present and not s.coupled and s.latency <= 0.0
            and not s.acquire and not s.free and len(s.work) == 1
            and len(s_cons) == 1
        ):
            succ_idx = s_cons[0]
            succ = cur[succ_idx]
            rname = next(iter(s.work))
            if (
                succ is not None
                and rname in fair_resources
                and succ.name not in protected_names
                and not succ.program.present and not succ.coupled and succ.latency <= 0.0
                and not succ.acquire and not succ.free and succ.after == (s.name,)
                and len(succ.work) == 1 and s.work.keys() == succ.work.keys()
                and s.caps == succ.caps and s.placement == succ.placement
                and s.priority == succ.priority and s.work_units == succ.work_units
                and s.cohort_size <= 1 and succ.cohort_size <= 1
                and not s.cohort_widened and not succ.cohort_widened
                and not s.cohort_members and not succ.cohort_members
                and s.metadata == succ.metadata
                and not s.deliveries and not succ.deliveries
                and not s.latency_from_first_service and not succ.latency_from_first_service
            ):
                w1, w2 = s.work[rname], succ.work[rname]
                if (
                    w1 == int(w1) and w2 == int(w2)
                    and abs(w1) + abs(w2) < _EXACT_INT_SUM_LIMIT
                ):
                    merged_name = s.name
                    cur[idx] = replace(s, work={rname: w1 + w2})
                    succ_cons = consumers.pop(succ.name)
                    for c_idx in succ_cons:
                        c_stage = cur[c_idx]
                        if c_stage is not None:
                            cur[c_idx] = replace(
                                c_stage,
                                after=tuple(merged_name if d == succ.name else d for d in c_stage.after),
                            )
                    consumers[merged_name] = succ_cons
                    cur[succ_idx] = None
                    _enqueue(idx)
                    for c_idx in succ_cons:
                        _enqueue(c_idx)
    return tuple(s for s in cur if s is not None)


def is_pure_static_program(program: Program) -> bool:
    """True for a callback-free finite DAG of plain kernel stages."""
    if isinstance(program, KernelProgram):
        return not any(
            stage.program.present or stage.acquire or stage.free
            for stage in program.stages
        )
    if isinstance(program, (ParallelProgram, _FloorParallelProgram)):
        return bool(program.programs) and all(
            is_pure_static_program(child) for child in program.programs
        )
    return False


def _is_floor_join(program: Program | NativeProgram) -> TypeGuard[_FloorJoinProgram]:
    return type(program).__name__ == "_FloorJoinProgram"


def _is_native_program(program: Program | NativeProgram) -> TypeGuard[NativeProgram]:
    return type(program).__name__ == "NativeProgram"


@overload
def coalesce_execution_program(
    program: Program, *, unroll_limit: int = PIPELINE_UNROLL_LIMIT,
    fair_resources: AbstractSet[str] | None = None, _sig_memo: _SignatureMemo | None = None,
) -> Program: ...


@overload
def coalesce_execution_program(
    program: NativeProgram, *, unroll_limit: int = PIPELINE_UNROLL_LIMIT,
    fair_resources: AbstractSet[str] | None = None, _sig_memo: _SignatureMemo | None = None,
) -> NativeProgram: ...


def coalesce_execution_program(
    program: Program | NativeProgram,
    *,
    unroll_limit: int = PIPELINE_UNROLL_LIMIT,
    fair_resources: AbstractSet[str] | None = None,
    _sig_memo: _SignatureMemo | None = None,
) -> Program | NativeProgram:
    """Unwrap single-tile pipelines and coalesce symmetric cohorts for Execution."""
    sig_memo = {} if _sig_memo is None else _sig_memo
    if _is_floor_join(program):
        body = coalesce_execution_program(
            program.body, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=sig_memo,
        )
        minimum: tuple[Callable[[], float], ...] = ()
        with suppress(AttributeError):
            effective_minimum: Callable[[], float] = program.effective_minimum
            minimum = (effective_minimum,)
        eff_min = minimum[0]() if minimum else program.minimum_ms
        if eff_min <= 0.0:
            return body
        if isinstance(body, ParallelProgram):
            if len(body.programs) == 1:
                body = body.programs[0]
            elif len(body.programs) > 1:
                return _FloorParallelProgram(body.programs, eff_min)
        if isinstance(body, KernelProgram) and body.minimum_ms == 0.0:
            real_stages = [
                s for s in body.stages
                if not (not s.program.present and _declares_no_work(s) and len(s.after) <= 1)
            ]
            if len(real_stages) == 1:
                s0 = real_stages[0]
                if (
                    not s0.acquire and not s0.free and not s0.program.present
                    and s0.latency == 0.0 and not s0.previous
                    and not s0.keep_empty and not s0.fragment.present
                    and not s0.latency_from_first_service
                ):
                    return KernelProgram((replace(s0, after=(), latency=eff_min),))
            elif len(real_stages) == 2 and len(body.stages) == 2:
                s0, s1 = real_stages
                if (
                    _is_pure_root_delay(s0, {s0.name}, body.stages)
                    and s0.latency >= eff_min and s1.after == (s0.name,)
                    and not s1.program.present and not s1.fragment.present
                ):
                    return body
            return _FloorParallelProgram((body,), eff_min, single_body=True)
        return program if body is program.body else replace(program, body=body)

    if _is_native_program(program):
        inner = coalesce_execution_program(
            program.program, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=sig_memo,
        )
        return program if inner is program.program else replace(program, program=inner)

    if isinstance(program, KernelProgram):
        unwrapped = tuple(
            _unwrap_stage(stage, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=sig_memo)
            for stage in program.stages
        )
        inlined = _fold_kernel_stages(
            _inline_wrapper_stages(unwrapped), fair_resources=fair_resources,
        )
        if program.minimum_ms == 0.0 and len(inlined) == 1:
            s0 = inlined[0]
            if (
                s0.program.present and not s0.work and not s0.caps
                and not s0.acquire and not s0.free and s0.latency <= 0.0
                and not s0.placement and not s0.after and not s0.previous
                and not s0.keep_empty and not s0.fragment.present
            ):
                return s0.program.value
        return program if inlined == program.stages else KernelProgram(inlined, program.minimum_ms)

    match program:
        case PipelineProgram():
            return _coalesce_pipeline(
                program, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=sig_memo,
            )

    if isinstance(program, ParallelProgram):
        children = tuple(
            coalesce_execution_program(
                child, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=sig_memo,
            )
            for child in program.programs
        )
        merged = _merge_programs(children, widen_pipelines=True, _sig_memo=sig_memo)
        reverted_unplaced = (
            len(merged) < len(children) and any(
                isinstance(m, KernelProgram)
                and any(
                    (not s.coupled) and bool(s.placement) and bool(set(s.work) - set(s.placement))
                    for s in m.stages
                )
                for m in merged
            )
        )
        if reverted_unplaced:
            merged = children
        if (
            unroll_limit > 0
            and len(merged) > 1
            and sum((len(m.stages) for m in merged if isinstance(m, KernelProgram)), 0) > unroll_limit
        ):
            child_limit = unroll_limit // max(1, len(program.programs))
            if child_limit < unroll_limit:
                children = tuple(
                    coalesce_execution_program(
                        child, unroll_limit=child_limit, fair_resources=fair_resources, _sig_memo=sig_memo,
                    )
                    for child in program.programs
                )
                merged = (
                    children if reverted_unplaced
                    else _merge_programs(children, widen_pipelines=True, _sig_memo=sig_memo)
                )
        if (
            len(merged) == 1 and isinstance(merged[0], KernelProgram)
            and not any(s.acquire or s.free for s in merged[0].stages)
        ):
            return merged[0]
        return program if merged == program.programs else ParallelProgram(merged)

    return program


def _unwrap_stage(
    stage: Stage,
    *,
    unroll_limit: int,
    fair_resources: AbstractSet[str] | None = None,
    _sig_memo: _SignatureMemo | None = None,
) -> Stage:
    if not stage.program.present:
        return stage
    if (
        _is_empty_queued_store(stage.program.value) and not stage.work and not stage.caps
        and not stage.acquire and not stage.free and stage.latency <= 0.0
        and not stage.placement and not stage.fragment.present
    ):
        return replace(stage, program=EMPTY_SLOT)
    nested = coalesce_execution_program(
        stage.program.value, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=_sig_memo,
    )
    return stage if nested is stage.program.value else replace(stage, program=Slot.of(nested) if nested is not None else EMPTY_SLOT)


def _coalesce_pipeline(
    program: PipelineProgram,
    *,
    unroll_limit: int,
    fair_resources: AbstractSet[str] | None = None,
    _sig_memo: _SignatureMemo | None = None,
) -> Program:
    if (
        program.homogeneous or program.setup_ms or program.minimum_ms
        or program.producer_bindings is not None
    ):
        return program
    if program.count == 1:
        raw_stages = tuple(program.tile(0))
        seen: set[str] = set()
        flat: list[Stage] = []
        valid = True
        for stage in raw_stages:
            if stage.name in seen:
                valid = False
                break
            seen.add(stage.name)
            flat.append(_unwrap_stage(
                replace(stage, previous=()),
                unroll_limit=unroll_limit,
                fair_resources=fair_resources,
                _sig_memo=_sig_memo,
            ))
        if valid:
            return KernelProgram(_fold_kernel_stages(
                _inline_wrapper_stages(flat), fair_resources=fair_resources,
            ))
    if 1 < program.count <= PIPELINE_COHORT_WINDOW:
        raw_tiles = [tuple(program.tile(i)) for i in range(program.count)]
        if (
            program.slots == 1
            and sum(len(tile) for tile in raw_tiles) <= unroll_limit
            and all(len({s.name for s in tile}) == len(tile) for tile in raw_tiles)
        ):
            unrolled: list[Stage] = []
            prev_sinks: tuple[str, ...] = ()
            for t_idx, tile in enumerate(raw_tiles):
                t_stages = _fold_kernel_stages(
                    _inline_wrapper_stages(tuple(
                        _unwrap_stage(
                            s, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=_sig_memo,
                        )
                        for s in tile
                    )),
                    fair_resources=fair_resources,
                )
                if not t_stages:
                    continue
                local_both = (
                    {a.name for s in t_stages for a in s.acquire}
                    & {a.name for s in t_stages for a in s.free}
                )
                pfx = f"t{t_idx}:"
                consumed_t = {d for s in t_stages for d in s.after}
                for s in t_stages:
                    new_after = tuple(pfx + d for d in s.after) if s.after else prev_sinks
                    new_acq = (
                        tuple(
                            Allocation(pfx + a.name, a.pool, a.size, a.units)
                            if a.name in local_both else a
                            for a in s.acquire
                        )
                        if local_both and s.acquire else s.acquire
                    )
                    new_free = (
                        tuple(
                            Allocation(pfx + a.name, a.pool, a.size, a.units)
                            if a.name in local_both else a
                            for a in s.free
                        )
                        if local_both and s.free else s.free
                    )
                    unrolled.append(replace(
                        s, name=pfx + s.name, after=new_after, previous=(),
                        acquire=new_acq, free=new_free,
                    ))
                prev_sinks = tuple(
                    pfx + s.name for s in t_stages if s.name not in consumed_t
                ) or prev_sinks
            return KernelProgram(_fold_kernel_stages(
                tuple(unrolled), fair_resources=fair_resources,
            ))
        cross_tile_refs = {p for tile in raw_tiles for s in tile for p in s.previous}
        cross_tile_refs.update(
            p for tile in raw_tiles for s in tile for p, _ in s.previous_lags
        )
        protected = cross_tile_refs | {s.name for tile in raw_tiles for s in tile}
        allow_inline = cross_tile_refs if program.slots == 1 else protected
        deduped_tiles: list[tuple[Stage, ...]] = []
        prev_raw: tuple[Stage, ...] | None = None
        prev_folded: tuple[Stage, ...] | None = None
        for tile in raw_tiles:
            if prev_raw is not None and tile == prev_raw:
                assert prev_folded is not None
                deduped_tiles.append(prev_folded)
                continue
            prev_raw = tile
            prev_folded = _fold_kernel_stages(
                _inline_wrapper_stages(
                    tuple(
                        _unwrap_stage(
                            s, unroll_limit=unroll_limit, fair_resources=fair_resources, _sig_memo=_sig_memo,
                        )
                        for s in tile
                    ),
                    protected_names=allow_inline,
                ),
                protected_names=allow_inline,
                fair_resources=fair_resources,
            )
            deduped_tiles.append(prev_folded)
        new_tiles = tuple(deduped_tiles)
        def tile_at(idx: int, tiles: tuple[tuple[Stage, ...], ...] = new_tiles) -> tuple[Stage, ...]:
            return tiles[idx]

        # The legacy rebuild writes its zero setup value into minimum provenance.
        pipeline_constructor: type[PipelineProgram] = PipelineProgram
        rebuild: Callable[[int, int, Callable[[int], Sequence[Stage]], float, float], PipelineProgram] = partial(
            pipeline_constructor, producer_bindings=program.producer_bindings,
        )
        return rebuild(program.count, program.slots, tile_at, program.minimum_ms, program.setup_ms)
    return program
