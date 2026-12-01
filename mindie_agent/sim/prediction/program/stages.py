# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable stage declarations and leaf kernel/parallel programs.

[Role] Define native, parallel, and kernel programs on the shared Engine and
  re-export the stage declarations used to build them.
[Invariants] ``Stage`` mappings are frozen copies (``MappingProxyType``) and
  cohort widening metadata uses exact immutable builtins. Pure zero-work stages
  never invent service demand, and acquired allocations hold through completion.
[Timeouts & Locks] Pure virtual submission; compiled-plan caches are bounded by
  ``_COMPILED_CACHE_LIMIT`` with no I/O, threads, or locks.
[Side-Effect Policy] Submits tasks only to the caller's ``Engine`` instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..runtime.engine import Engine, Event
from ..runtime.engine_types import Allocation
from ..runtime.stage import Program as Program
from ..runtime.stage import Stage as Stage
from ..runtime.stage import scope_allocations as scope_allocations
from ..runtime.stage import stage_from_fragment as stage_from_fragment

#: Default live-stage bound for coalescing a repeated finite pipeline window.
PIPELINE_UNROLL_LIMIT = 64
_COMPILED_CACHE_LIMIT = 4096


@dataclass(frozen=True)
class NativeProgram:
    """Canonical executable native program plus its exact source ledger."""

    program: Any
    work: tuple[tuple[str, Fraction], ...]
    fidelity: str = "native_program"

    def start(
        self, engine: Any, name: str, ready: Any, *,
        peer_ready: Any = None, peer_send: Any = None,
        launch: Any = None, source_send: Any = None,
        send_placeholders: Any = None, transport: Any = None,
    ) -> Any:
        if (
            peer_ready is None and peer_send is None and launch is None
            and source_send is None and send_placeholders is None
            and transport is None
        ):
            return self.program.start(engine, name, ready)
        arguments = dict(
            peer_ready=peer_ready, peer_send=peer_send, launch=launch,
            source_send=source_send, send_placeholders=send_placeholders,
        )
        if transport is not None:
            arguments["transport"] = transport
        return self.program.start(engine, name, ready, **arguments)

    def start_with_handles(
        self, engine: Any, name: str, ready: Any, *,
        peer_ready: Any = None, peer_send: Any = None,
        launch: Any = None, source_send: Any = None,
        send_placeholders: Any = None, transport: Any = None,
    ):
        arguments = dict(
            peer_ready=peer_ready, peer_send=peer_send, launch=launch,
            source_send=source_send, send_placeholders=send_placeholders,
        )
        if transport is not None:
            arguments["transport"] = transport
        return self.program.start_with_handles(engine, name, ready, **arguments)


@dataclass(frozen=True)
class ParallelProgram:
    programs: tuple[Program, ...]

    def start(self, engine, name, ready, *, owner=""):
        if len(self.programs) == 1:
            return self.programs[0].start(engine, f"{name}:group0", ready, owner=owner)
        comp_cache = getattr(engine, "_compiled_programs", None)
        if comp_cache is not None and self.programs:
            hit = comp_cache.get(id(self))
            if hit is not None and hit[0] is self:
                plan = hit[1]
            else:
                all_ops = []
                branch_sinks = []
                next_slot = 1
                ok = True
                any_root_delay = False
                for index, program in enumerate(self.programs):
                    if not isinstance(program, KernelProgram):
                        ok = False
                        break
                    compiled = _compile_leaf_kernel_ops(
                        engine, program, f":group{index}", next_slot
                    )
                    if compiled is None:
                        ok = False
                        break
                    b_ops, b_sink, next_slot, _, b_root_delay = compiled
                    if b_root_delay:
                        any_root_delay = True
                    all_ops.extend(b_ops)
                    branch_sinks.append(b_sink)
                if ok:
                    unique_sinks = tuple(dict.fromkeys(branch_sinks)) or (0,)
                    join_slot = next_slot
                    pred_m = 1 if len(unique_sinks) == 1 else 2
                    pred_a = unique_sinks[0] if pred_m == 1 else unique_sinks
                    all_ops.append(
                        (":complete", engine._empty_task, None, None, pred_m, pred_a)
                    )
                    plan = (tuple(all_ops), join_slot, any_root_delay)
                else:
                    plan = False
                if len(comp_cache) >= _COMPILED_CACHE_LIMIT:
                    comp_cache.clear()
                comp_cache[id(self)] = (self, plan)
            if plan is not False:
                plan_ops, sink_slot, any_root_delay = plan
                if not any_root_delay or (
                    ready.__class__ is not tuple
                    and ready.time is not None
                    and (not engine._trace_maxlen or getattr(engine, "_compact_step", False))
                    and not engine._periodic_runs
                    and not engine.occurrence_metrics
                ):
                    ev = _run_compiled_ops(engine, name, ready, owner, plan_ops)
                    return ev[sink_slot]
        events = tuple(
            program.start(engine, f"{name}:group{index}", ready, owner=owner)
            for index, program in enumerate(self.programs)
        )
        return engine.submit(name + ":complete", after=events or (ready,), owner=owner)


def _declares_no_work(stage) -> bool:
    """True when a Stage owns no service demand, time, buffer or supply."""
    return (
        not stage.keep_empty and not any(stage.work.values())
        and stage.latency <= 0.0 and not stage.acquire and not stage.free
        and not any(stage.caps.values()) and not stage.coupled
        and stage.priority == 0 and stage.fragment is None
        and not stage.metadata and not stage.deliveries
    )


def _is_pure_root_delay(stage, all_consumed: set[str], stages) -> bool:
    """True when a root stage is a pure clock delay before sole-dep stages."""
    return (
        not stage.after and stage.name in all_consumed and not stage.keep_empty
        and not any(stage.work.values()) and stage.latency > 0.0
        and not stage.acquire and not stage.free and not any(stage.caps.values())
        and not stage.coupled and stage.priority == 0 and stage.program is None
        and stage.fragment is None and not stage.previous and not stage.previous_lags
        and not stage.metadata and not stage.deliveries
        and all(st.after == (stage.name,) for st in stages if stage.name in st.after)
    )


def _compile_leaf_kernel_ops(
    engine, prog: KernelProgram, group_prefix: str, next_slot: int
):
    """Compile a leaf KernelProgram into flat prepared submission instructions."""
    stages = prog.stages
    for s in stages:
        if s.program is not None or s.fragment is not None or s.metadata or s.deliveries or s.latency_from_first_service:
            return None
    all_consumed = {k for st in stages for k in st.after}
    slot_by_name: dict[str, int] = {}
    delay_by_name: dict[str, float] = {}
    consumed: set[str] = set()
    has_acquire = False
    has_root_delay = False
    ops = []
    for s in stages:
        if _is_pure_root_delay(s, all_consumed, stages):
            delay_by_name[s.name] = s.latency
            has_root_delay = True
            continue
        from_delay = None
        if s.after:
            consumed.update(s.after)
            if len(s.after) == 1 and s.after[0] in delay_by_name:
                from_delay = delay_by_name[s.after[0]]
                preds = (0,)
            else:
                preds = tuple(slot_by_name[k] for k in s.after)
        else:
            preds = (0,)
        if from_delay is None and _declares_no_work(s) and len(preds) == 1:
            slot_by_name[s.name] = preds[0]
            continue
        static = engine.prepared_stage(s, s.acquire, s.free)
        task_suf = f"{group_prefix}:{s.name}"
        if s.acquire:
            has_acquire = True
            acq_specs = tuple(
                (f"{group_prefix}:{a.name}", a.pool, a.size, a.units)
                for a in s.acquire
            )
        else:
            acq_specs = None
        free_specs = (
            tuple(f"{group_prefix}:{a.name}" for a in s.free) if s.free else None
        )
        if from_delay is not None:
            pred_m, pred_a = 0, from_delay
        elif len(preds) == 1:
            pred_m, pred_a = 1, preds[0]
        else:
            pred_m, pred_a = 2, preds
        my_slot = next_slot
        next_slot += 1
        slot_by_name[s.name] = my_slot
        ops.append((task_suf, static, acq_specs, free_specs, pred_m, pred_a))
    term_slots = [slot_by_name[s.name] for s in stages if s.name not in consumed]
    if prog.minimum_ms:
        obs_prep = engine._prepare(
            f"{group_prefix}:observation", None, latency=prog.minimum_ms
        )
        obs_slot = next_slot
        next_slot += 1
        ops.append((f"{group_prefix}:observation", obs_prep, None, None, 1, 0))
        term_slots.append(obs_slot)
    unique_terms = tuple(dict.fromkeys(term_slots)) or (0,)
    if len(unique_terms) == 1 and not prog.minimum_ms:
        sink_slot = unique_terms[0]
    else:
        join_slot = next_slot
        next_slot += 1
        pred_m = 1 if len(unique_terms) == 1 else 2
        pred_a = unique_terms[0] if pred_m == 1 else unique_terms
        ops.append((f"{group_prefix}:complete", engine._empty_task, None, None, pred_m, pred_a))
        sink_slot = join_slot
    return (
        tuple(ops), sink_slot, next_slot,
        has_acquire or has_root_delay, has_root_delay,
    )


def _build_scoped_allocs(name: str, specs) -> tuple[Allocation, ...]:
    if len(specs) == 1:
        a0 = specs[0]
        return (Allocation(name + a0[0], a0[1], a0[2], a0[3]),)
    return tuple(Allocation(name + s, p, sz, u) for s, p, sz, u in specs)


def _build_scoped_free_names(name: str, specs) -> tuple[str, ...]:
    if len(specs) == 1:
        return (name + specs[0],)
    return tuple(name + s for s in specs)


def _run_compiled_ops(engine, name: str, ready, owner: str, plan_ops):
    sub_prep = engine._submit_prepared
    now = engine.now
    ready_is_tuple = ready.__class__ is tuple
    ready_t = None if ready_is_tuple else ready.time
    delay_base = now if (ready_t is None or ready_t <= now) else ready_t
    ev = [None] if ready_is_tuple else [ready]
    ev_append = ev.append
    for task_suf, static, acq_specs, free_specs, pred_m, pred_a in plan_ops:
        rel = None
        if pred_m == 1:
            after = ready if (ready_is_tuple and pred_a == 0) else ev[pred_a]
        elif pred_m == 0:
            after = ()
            rel = delay_base + pred_a
        elif ready_is_tuple and 0 in pred_a:
            after = tuple([*ready, *[ev[i] for i in pred_a if i != 0]])
        else:
            after = tuple(ev[i] for i in pred_a)
        if acq_specs is None and free_specs is None:
            ev_append(sub_prep(static, name + task_suf, after=after, release=rel, owner=owner))
        else:
            acq = _build_scoped_allocs(name, acq_specs) if acq_specs is not None else ()
            fr = _build_scoped_free_names(name, free_specs) if free_specs is not None else ()
            ev_append(sub_prep(
                static, name + task_suf, after=after, release=rel, owner=owner,
                acquire_override=acq, free_override=fr,
            ))
    return ev


@dataclass(frozen=True)
class KernelProgram:
    stages: tuple[Stage, ...]
    minimum_ms: float = 0.0

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        comp_cache = getattr(engine, "_compiled_programs", None)
        if comp_cache is not None:
            hit = comp_cache.get(id(self))
            if hit is not None and hit[0] is self:
                plan = hit[1]
            else:
                compiled = _compile_leaf_kernel_ops(engine, self, "", 1)
                if compiled is not None:
                    c_ops, c_sink, _, has_acq_or_delay, has_root_delay = compiled
                    single_fast = None
                    delay_fast = None
                    if (
                        len(c_ops) == 1 and c_sink == 1
                        and c_ops[0][2] is None and c_ops[0][3] is None
                    ):
                        if not has_root_delay and c_ops[0][4] == 1 and c_ops[0][5] == 0:
                            single_fast = (c_ops[0][0], c_ops[0][1])
                        elif c_ops[0][4] == 0:
                            delay_fast = (c_ops[0][0], c_ops[0][1], c_ops[0][5])
                    plan = (
                        c_ops, c_sink, single_fast, has_acq_or_delay,
                        has_root_delay, delay_fast,
                    )
                else:
                    plan = False
                if len(comp_cache) >= _COMPILED_CACHE_LIMIT:
                    comp_cache.clear()
                comp_cache[id(self)] = (self, plan)
            if plan is not False:
                (
                    plan_ops, sink_slot, single_fast, _has_ad,
                    has_root_delay, delay_fast,
                ) = plan
                if single_fast is not None:
                    return engine._submit_prepared(
                        single_fast[1], name + single_fast[0], after=ready, owner=owner,
                    )
                if not has_root_delay or (
                    ready.__class__ is not tuple
                    and ready.time is not None
                    and (not engine._trace_maxlen or getattr(engine, "_compact_step", False))
                    and not engine._periodic_runs
                    and not engine.occurrence_metrics
                ):
                    if delay_fast is not None:
                        base_t = engine.now if ready.time <= engine.now else ready.time
                        return engine._submit_prepared(
                            delay_fast[1], name + delay_fast[0],
                            release=base_t + delay_fast[2], owner=owner,
                        )
                    if not plan_ops:
                        return ready
                    ev = _run_compiled_ops(engine, name, ready, owner, plan_ops)
                    return ev[sink_slot]
        events: dict[str, Event] = {}
        consumed: set[str] = set()

        def scoped(items):
            return scope_allocations(name, items)

        for stage in self.stages:
            if stage.after:
                consumed.update(stage.after)
            predecessors = tuple(events[key] for key in stage.after) or (ready,)
            if (
                stage.program is None and _declares_no_work(stage)
                and len(predecessors) == 1
            ):
                events[stage.name] = predecessors[0]
                continue
            events[stage.name] = stage.submit(
                engine, f"{name}:{stage.name}", predecessors, scoped, owner
            )
        terminal_list = [
            events[stage.name] for stage in self.stages if stage.name not in consumed
        ]
        if self.minimum_ms:
            obs = engine.submit(
                name + ":observation", after=(ready,), latency=self.minimum_ms, owner=owner,
            )
            events["observation"] = obs
            terminal_list.append(obs)
        terminal = tuple(dict.fromkeys(terminal_list)) or (ready,)
        if len(terminal) == 1 and not self.minimum_ms:
            return terminal[0]
        return engine.submit(name + ":complete", after=terminal, owner=owner)
