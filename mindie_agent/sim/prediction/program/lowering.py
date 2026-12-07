# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Symmetric cohort coalescing, stage folding, and execution lowering.

[Role] Merge structurally identical programs into explicit cohort stages
  carrying ``cohort_widened`` and per-member ``cohort_members``, fold
  zero-work wrappers and strictly serial integer compute chains, and expose
  ``coalesce_execution_program``.
[Invariants] Every merged cohort explicitly records which resources are
  disjointly widened versus shared across members; uncoupled stages mixing
  placed and unplaced work never silently coalesce into distorted shares.
[Timeouts & Locks] Materialization windows are bounded by
  ``PIPELINE_COHORT_WINDOW`` and ``unroll_limit``; no I/O or locks.
[Side-Effect Policy] Pure program transformation; ``_FloorParallelProgram``
  submits tasks only to the caller's ``Engine``.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, TypeGuard, TypeVar

from mindie_agent.sim.ir.total_values import Slot

from ..engine import Allocation
from .pipeline import (
    PIPELINE_COHORT_WINDOW,
    PipelinePhase,
    PipelineProgram,
    PipelineTemplate,
    PipelineTemplateProgram,
)
from .stages import KernelProgram, Program, Stage

_Signature = tuple[Hashable, ...]
_SignatureMemo = dict[tuple[int, bool], tuple[Program, _Signature | None]]
_Footprint = dict[tuple[str, str], set[int] | None]
_ProgramT = TypeVar("_ProgramT", bound=Program)


def _homogeneous_programs(
    programs: Sequence[Program], kind: type[_ProgramT],
) -> TypeGuard[Sequence[_ProgramT]]:
    return all(isinstance(program, kind) for program in programs)


@dataclass(frozen=True, slots=True)
class _SignatureDetail:
    """Compare arbitrary metadata and phase keys exactly without hashing their values."""

    value: tuple[Hashable, ...] = field(hash=False)


def _units_mergeable(rows: Sequence[tuple[int, ...]]) -> bool:
    """True when per-program unit tuples are identical or pairwise disjoint."""
    if len({tuple(units) for units in rows}) == 1:
        return True
    seen: set[int] = set()
    for units in rows:
        if any(unit in seen for unit in units):
            return False
        seen.update(units)
    return True


def _allocation_signature(items: Sequence[Allocation]) -> tuple[tuple[str, str, float, int], ...]:
    return tuple(sorted((item.name, item.pool, item.size, len(item.units)) for item in items))


def _stage_signature(
    stage: Stage, *, widen_pipelines: bool = False, _memo: _SignatureMemo | None = None,
) -> _Signature | None:
    program = (
        None if not stage.program.present
        else _program_signature(stage.program.value, widen_pipelines=widen_pipelines, _memo=_memo)
    )
    if stage.program.present and program is None:
        return None
    return (
        stage.name, stage.after, stage.previous, stage.previous_lags,
        stage.latency, stage.coupled, stage.priority, stage.cohort_size,
        stage.keep_empty, stage.cohort_widened, stage.latency_from_first_service,
        stage.deliveries,
        _SignatureDetail(tuple(sorted(stage.metadata.values_by_key.items()))) if stage.metadata else (),
        tuple(sorted(stage.work_units.items())),
        tuple(sorted(stage.work.items())),
        tuple(sorted(stage.caps.items())),
        tuple(sorted((key, len(units)) for key, units in stage.placement.items())),
        _allocation_signature(stage.acquire),
        _allocation_signature(stage.free),
        program,
        None if not stage.fragment.present else stage.fragment.value.name,
    )


def _template_signature(
    program: PipelineTemplateProgram, *, _memo: _SignatureMemo | None = None,
) -> _Signature | None:
    template = program.template
    if (
        template.setup or template.drain or template.bindings
        or template.setup_ms or template.minimum_ms
        or template.indexed_panels is not None or template.motif_repeats != 1
    ):
        return None
    phases = []
    for phase in template.phases:
        if phase.residue_stages or len(phase.stages) != 1:
            return None
        signature = _stage_signature(phase.stages[0], _memo=_memo)
        if signature is None:
            return None
        phases.append((phase.kind, phase.count, _SignatureDetail(phase.key), signature))
    return ("template", template.slots, tuple(phases))


def _pipeline_signature(
    program: PipelineProgram, *, widen_pipelines: bool = False, _memo: _SignatureMemo | None = None,
) -> _Signature | None:
    """Structural identity of one bounded non-homogeneous tile window."""
    if program.homogeneous or program.setup_ms or program.minimum_ms:
        return None
    if program.count < 0 or program.count > PIPELINE_COHORT_WINDOW:
        return None
    tiles = []
    for index in range(program.count):
        row = []
        for stage in tuple(program.tile(index)):
            signature = _stage_signature(stage, widen_pipelines=widen_pipelines, _memo=_memo)
            if signature is None:
                return None
            row.append(signature)
        tiles.append(tuple(row))
    return ("pipeline", program.count, program.slots, tuple(tiles))


def _program_signature(
    program: Program, *, widen_pipelines: bool = False, _memo: _SignatureMemo | None = None,
) -> _Signature | None:
    """Unit-agnostic structural identity for cohort coalescing, or ``None``."""
    memo = {} if _memo is None else _memo
    key = (id(program), widen_pipelines)
    cached = memo.get(key)
    if cached is not None:
        return cached[1]
    sig: _Signature | None = None
    if isinstance(program, KernelProgram):
        stages = []
        valid = True
        for stage in program.stages:
            signature = _stage_signature(stage, widen_pipelines=widen_pipelines, _memo=memo)
            if signature is None:
                valid = False
                break
            stages.append(signature)
        if valid:
            sig = ("kernel", program.minimum_ms, tuple(stages))
    elif isinstance(program, PipelineTemplateProgram):
        sig = _template_signature(program, _memo=memo)
    elif widen_pipelines and isinstance(program, PipelineProgram):
        sig = _pipeline_signature(program, widen_pipelines=True, _memo=memo)
    memo[key] = (program, sig)
    return sig


def _merge_allocations(groups: Sequence[Sequence[Allocation]]) -> tuple[Allocation, ...] | None:
    """Combine equal-named allocations; ``None`` when identities do not match."""
    order: list[str] = []
    merged: dict[str, tuple[str, float, list[int], set[int]]] = {}
    for items in groups:
        for item in items:
            row = merged.get(item.name)
            if row is None:
                merged[item.name] = (item.pool, item.size, list(item.units), set(item.units))
                order.append(item.name)
                continue
            if row[0] != item.pool or row[1] != item.size:
                return None
            if any(unit in row[3] for unit in item.units):
                return None
            row[2].extend(item.units)
            row[3].update(item.units)
    return tuple(
        Allocation(name, merged[name][0], merged[name][1], tuple(merged[name][2]))
        for name in order
    )


def _merge_stages(
    stages: Sequence[Stage],
    *,
    scale_coupled_cohort: bool = True,
    widen_pipelines: bool = False,
    allow_disjoint_placement: bool = True,
) -> Stage | None:
    """Combine N structurally identical stages into one cohort stage."""
    if len(stages) < 2:
        return stages[0] if stages else None
    first = stages[0]
    if any(stage.fragment.present for stage in stages):
        return None
    if len({
        (
            stage.latency, stage.name, stage.coupled, stage.priority,
            stage.keep_empty, stage.after, stage.previous, stage.previous_lags,
            stage.latency_from_first_service,
            tuple(sorted(stage.work_units.items())),
            _SignatureDetail(tuple(sorted(stage.metadata.values_by_key.items()))) if stage.metadata else (),
        )
        for stage in stages
    }) != 1:
        return None
    if any(stage.program.present for stage in stages):
        if any(not stage.program.present for stage in stages):
            return None
        if any(
            stage.work or stage.caps or stage.acquire or stage.free
            or stage.placement or stage.latency or stage.deliveries
            for stage in stages
        ):
            return None
        merged = merge_programs(
            [stage.program.value for stage in stages],
            scale_coupled_cohort=scale_coupled_cohort,
            widen_pipelines=widen_pipelines,
        )
        if merged is None:
            return None
        return Stage(
            first.name, after=first.after, previous=first.previous,
            previous_lags=first.previous_lags,
            coupled=first.coupled, work_units=first.work_units,
            priority=first.priority, program=Slot.of(merged), keep_empty=first.keep_empty,
            metadata=first.metadata,
        )
    if any(set(stage.placement) != set(first.placement) for stage in stages):
        return None
    work = {key: sum(stage.work[key] for stage in stages) for key in first.work}
    caps = {key: sum(stage.caps[key] for stage in stages) for key in first.caps}
    active_work = {k for k, v in first.work.items() if v > 0.0}
    if not first.coupled and active_work:
        # Merging uncoupled work that shares any unplaced or common-placement
        # resource collapses fair-share contender multiplicity (e.g. 2+1 -> 1+1)
        # or coalesces distinct FIFO grants. Only allow uncoupled merge when
        # every active work resource has strictly disjoint per-member placement.
        if not active_work.issubset(first.placement):
            return None
        for key in active_work:
            rows_k = [tuple(stage.placement[key]) for stage in stages]
            if len(set(rows_k)) == 1:
                return None
    cohort_size = (
        sum(stage.cohort_size for stage in stages)
        if ((first.coupled and scale_coupled_cohort) or (not first.coupled and active_work))
        else first.cohort_size
    )
    has_unplaced_work = (
        not first.coupled and bool(first.placement)
        and bool(set(first.work) - set(first.placement))
    )
    placement: dict[str, tuple[int, ...]] = {}
    widened_keys: list[str] = []
    cohort_members: dict[str, tuple[tuple[int, ...], ...]] = {}
    for key in first.placement:
        rows = [tuple(stage.placement[key]) for stage in stages]
        if not _units_mergeable(rows):
            return None
        if len(set(rows)) == 1:
            # All members share the exact same unit tuple: keep NOT widened.
            placement[key] = rows[0]
            if cohort_size > 1:
                expanded: list[tuple[int, ...]] = []
                for stage in stages:
                    prev_m = stage.cohort_members.get(key)
                    if prev_m:
                        expanded.extend(prev_m)
                    else:
                        expanded.extend(rows[0] for _ in range(stage.cohort_size))
                cohort_members[key] = tuple(expanded)
            continue
        if not allow_disjoint_placement or has_unplaced_work:
            return None
        if len({len(r) for r in rows}) != 1:
            return None
        units: list[int] = []
        expanded_m: list[tuple[int, ...]] = []
        for stage, row in zip(stages, rows, strict=True):
            units.extend(row)
            prev_m = stage.cohort_members.get(key)
            if prev_m:
                expanded_m.extend(prev_m)
            elif stage.cohort_size == 1:
                expanded_m.append(row)
            else:
                return None
        placement[key] = tuple(units)
        if cohort_size > 1:
            if len(expanded_m) != cohort_size or len({len(m) for m in expanded_m}) != 1:
                return None
            widened_keys.append(key)
            cohort_members[key] = tuple(expanded_m)
    acquire = _merge_allocations([stage.acquire for stage in stages])
    free = _merge_allocations([stage.free for stage in stages])
    if acquire is None or free is None:
        return None
    deliv_sum: dict[str, float] = {}
    for stage in stages:
        for cid, amt in stage.deliveries:
            deliv_sum[cid] = deliv_sum.get(cid, 0.0) + float(amt)
    return Stage(
        first.name, work, after=first.after, latency=first.latency,
        caps=caps, acquire=acquire, free=free, placement=placement,
        previous=first.previous, previous_lags=first.previous_lags,
        coupled=first.coupled, work_units=first.work_units,
        priority=first.priority, cohort_size=cohort_size, keep_empty=first.keep_empty,
        cohort_widened=tuple(widened_keys),
        cohort_members=cohort_members if widened_keys else {},
        metadata=first.metadata,
        deliveries=tuple(deliv_sum.items()),
        latency_from_first_service=first.latency_from_first_service,
    )


def _merge_pipelines(
    programs: Sequence[PipelineProgram], *, scale_coupled_cohort: bool = True, widen_pipelines: bool = False,
) -> PipelineProgram | None:
    """Merge symmetric owners of one bounded, opaque tile pipeline."""
    first = programs[0]
    if len({
        (p.count, p.slots, p.setup_ms, p.minimum_ms, p.homogeneous, p.producer_bindings is not None)
        for p in programs
    }) != 1:
        return None
    if first.homogeneous or first.setup_ms or first.minimum_ms:
        return None
    if first.count < 0 or first.count > PIPELINE_COHORT_WINDOW:
        return None
    allow_disjoint = first.count <= 1
    tiles = []
    for index in range(first.count):
        rows = [tuple(program.tile(index)) for program in programs]
        if len({len(row) for row in rows}) != 1:
            return None
        stage_disjoint = allow_disjoint and len(rows[0]) <= 1
        stages = []
        for position in range(len(rows[0])):
            merged = _merge_stages(
                [row[position] for row in rows],
                scale_coupled_cohort=scale_coupled_cohort,
                widen_pipelines=widen_pipelines,
                allow_disjoint_placement=(
                    stage_disjoint and not any(r[position].acquire or r[position].free for r in rows)
                ),
            )
            if merged is None:
                return None
            stages.append(merged)
        tiles.append(tuple(stages))
    def tile(index: int, tiles: tuple[tuple[Stage, ...], ...] = tuple(tiles)) -> tuple[Stage, ...]:
        return tiles[index]

    return PipelineProgram(
        first.count, first.slots, tile,
        first.minimum_ms, first.setup_ms, producer_bindings=first.producer_bindings,
    )


def _merge_kernels(
    programs: Sequence[KernelProgram], *, scale_coupled_cohort: bool = True, widen_pipelines: bool = False,
) -> KernelProgram | None:
    first = programs[0]
    if len({p.minimum_ms for p in programs}) != 1 or len({len(p.stages) for p in programs}) != 1:
        return None
    allow_disjoint = (
        len(first.stages) <= 1 and not any(s.acquire or s.free for s in first.stages)
    )
    stages = []
    for index in range(len(first.stages)):
        merged = _merge_stages(
            [program.stages[index] for program in programs],
            scale_coupled_cohort=scale_coupled_cohort,
            widen_pipelines=widen_pipelines,
            allow_disjoint_placement=allow_disjoint,
        )
        if merged is None:
            return None
        stages.append(merged)
    return KernelProgram(tuple(stages), first.minimum_ms)


def _merge_wrapper_stages(
    stages: Sequence[Stage], *, scale_coupled_cohort: bool = True, allow_disjoint_placement: bool = True,
) -> Stage | None:
    """Merge single-static wrapper stages that own one nested program."""
    if any(not stage.program.present for stage in stages):
        return _merge_stages(
            stages,
            scale_coupled_cohort=scale_coupled_cohort,
            allow_disjoint_placement=allow_disjoint_placement,
        )
    if any(
        stage.work or stage.caps or stage.acquire or stage.free
        or stage.placement or stage.latency or stage.deliveries
        for stage in stages
    ):
        return None
    if len({
        (
            s.name, s.after, s.previous, s.previous_lags, s.coupled,
            s.priority, s.keep_empty, tuple(sorted(s.metadata.values_by_key.items())),
        )
        for s in stages
    }) != 1:
        return None
    merged = merge_programs(
        [stage.program.value for stage in stages], scale_coupled_cohort=scale_coupled_cohort,
    )
    if merged is None:
        return None
    first = stages[0]
    return Stage(
        first.name, after=first.after, previous=first.previous,
        previous_lags=first.previous_lags, program=Slot.of(merged),
        coupled=first.coupled, work_units=first.work_units, priority=first.priority,
        keep_empty=first.keep_empty, metadata=first.metadata,
    )


def _merge_templates(
    programs: Sequence[PipelineTemplateProgram], *, scale_coupled_cohort: bool = True,
) -> PipelineTemplateProgram | None:
    first = programs[0].template
    if any(
        p.template.setup or p.template.drain or p.template.bindings
        or p.template.setup_ms or p.template.minimum_ms
        or p.template.indexed_panels is not None or p.template.motif_repeats != 1
        for p in programs
    ):
        return None
    if (
        len({p.template.slots for p in programs}) != 1
        or len({len(p.template.phases) for p in programs}) != 1
    ):
        return None
    total_tiles = sum(phase.count for phase in first.phases)
    allow_disjoint = (
        total_tiles <= 1
        and len(first.phases) <= 1
        and not any(s.acquire or s.free for phase in first.phases for s in phase.stages)
    )
    phases = []
    for index, phase in enumerate(first.phases):
        rows = [program.template.phases[index] for program in programs]
        if (
            len({(row.kind, row.count, row.key, len(row.stages)) for row in rows}) != 1
            or any(row.residue_stages for row in rows)
        ):
            return None
        stage_disjoint = allow_disjoint and len(phase.stages) <= 1
        merged_stages = []
        for stage_index in range(len(phase.stages)):
            merged = _merge_wrapper_stages(
                [row.stages[stage_index] for row in rows],
                scale_coupled_cohort=scale_coupled_cohort,
                allow_disjoint_placement=stage_disjoint,
            )
            if merged is None:
                return None
            merged_stages.append(merged)
        phases.append(PipelinePhase(phase.kind, tuple(merged_stages), phase.count, key=phase.key))
    return PipelineTemplateProgram(PipelineTemplate(
        first.owner, first.slots, tuple(phases),
        setup_ms=first.setup_ms, minimum_ms=first.minimum_ms,
        tile_factory_calls=first.tile_factory_calls,
        phase_objects=len(phases),
        stage_objects=sum(len(phase.stages) for phase in phases),
        static_phase_classes=len(phases),
        dynamic_instances=sum(phase.count for phase in phases),
    ))


def _collect_stage_footprint(stage: Stage, out: _Footprint) -> bool:
    for res, amt in stage.work.items():
        if not amt:
            continue
        key = ("res", res)
        if res not in stage.placement:
            out[key] = None
        elif out.get(key, set()) is not None:
            units = out.setdefault(key, set())
            if TYPE_CHECKING:
                assert units is not None
            units.update(stage.placement[res])
    for alloc in (*stage.acquire, *stage.free):
        key = ("pool", alloc.pool)
        if out.get(key, set()) is not None:
            units = out.setdefault(key, set())
            if TYPE_CHECKING:
                assert units is not None
            units.update(alloc.units or (0,))
    if stage.program.present:
        return _collect_program_footprint(stage.program.value, out)
    return True


def _collect_program_footprint(program: Program, out: _Footprint) -> bool:
    if isinstance(program, KernelProgram):
        return all(_collect_stage_footprint(stage, out) for stage in program.stages)
    if isinstance(program, PipelineTemplateProgram):
        tpl = program.template
        if tpl.indexed_panels is not None:
            return False
        stages = [*tpl.setup, *tpl.drain]
        for phase in tpl.phases:
            for group in (phase.residue_stages or (phase.stages,)):
                stages.extend(group)
        return all(_collect_stage_footprint(stage, out) for stage in stages)
    if isinstance(program, PipelineProgram):
        if program.homogeneous or program.count < 0 or program.count > PIPELINE_COHORT_WINDOW:
            return False
        for idx in range(program.count):
            for stage in tuple(program.tile(idx)):
                if not _collect_stage_footprint(stage, out):
                    return False
        return True
    return False


def _program_footprint(program: Program) -> _Footprint | None:
    out: _Footprint = {}
    return out if _collect_program_footprint(program, out) else None


def _footprints_conflict(
    left: _Footprint | None,
    right: _Footprint | None,
) -> bool:
    if left is None or right is None:
        return True
    for res in left.keys() & right.keys():
        lu, ru = left[res], right[res]
        if lu is None or ru is None or not lu.isdisjoint(ru):
            return True
    return False


class _FootprintState(Enum):
    MISSING = 0


def _merge_footprint_into(
    acc: _Footprint,
    fp: _Footprint | None,
) -> bool:
    """Fold ``fp`` into ``acc`` in place; return False iff ``fp`` is opaque (``None``)."""
    if fp is None:
        return False
    for res, units in fp.items():
        if units is None:
            acc[res] = None
        elif res not in acc:
            acc[res] = set(units)
        elif (existing := acc[res]) is not None:
            existing.update(units)
    return True


def coalesce_programs(
    programs: Iterable[Program], *, widen_pipelines: bool = False, _sig_memo: _SignatureMemo | None = None,
) -> tuple[Program, ...]:
    """Combine symmetric owners into cohort programs; keep the exact fallback."""
    cohort = tuple(programs)
    n = len(cohort)
    if n < 2:
        return cohort
    sig_memo = {} if _sig_memo is None else _sig_memo
    sigs = [_program_signature(p, widen_pipelines=widen_pipelines, _memo=sig_memo) for p in cohort]
    sig_last = {sig: idx for idx, sig in enumerate(sigs) if sig is not None}
    footprints: list[_Footprint | _FootprintState | None] | None = None
    consumed = [False] * n
    result = []

    def _footprint_at(idx: int) -> _Footprint | None:
        nonlocal footprints
        if footprints is None:
            footprints = [_FootprintState.MISSING] * n
        fp = footprints[idx]
        if fp is _FootprintState.MISSING:
            fp = _program_footprint(cohort[idx])
            footprints[idx] = fp
        return fp

    for i in range(n):
        if consumed[i]:
            continue
        sig_i = sigs[i]
        if sig_i is None or sig_last[sig_i] <= i:
            consumed[i] = True
            result.append(cohort[i])
            continue
        indices = [i]
        pending_intervening: list[int] = []
        intervening_fp: _Footprint = {}
        intervening_has_any = False
        intervening_opaque = False
        stop = sig_last[sig_i] + 1
        for j in range(i + 1, stop):
            if consumed[j]:
                continue
            if sigs[j] != sig_i:
                pending_intervening.append(j)
                continue
            if pending_intervening:
                intervening_has_any = True
                for k in pending_intervening:
                    if not _merge_footprint_into(intervening_fp, _footprint_at(k)):
                        intervening_opaque = True
                        break
                pending_intervening.clear()
            if intervening_opaque:
                break
            if intervening_has_any and _footprints_conflict(_footprint_at(j), intervening_fp):
                pending_intervening.append(j)
                continue
            indices.append(j)
        if len(indices) > 1:
            merged = merge_programs(
                [cohort[idx] for idx in indices], widen_pipelines=widen_pipelines,
            )
            if merged is not None:
                for idx in indices:
                    consumed[idx] = True
                result.append(merged)
                continue
        consumed[i] = True
        result.append(cohort[i])
    return tuple(result)


def merge_programs(
    programs: Sequence[Program], *, scale_coupled_cohort: bool = True, widen_pipelines: bool = False,
) -> Program | None:
    """Merge one cohort of structurally identical programs, or ``None``."""
    if not programs:
        return None
    first = programs[0]
    if isinstance(first, KernelProgram):
        if TYPE_CHECKING:
            assert _homogeneous_programs(programs, KernelProgram)
        return _merge_kernels(
            programs, scale_coupled_cohort=scale_coupled_cohort, widen_pipelines=widen_pipelines
        )
    if isinstance(first, PipelineTemplateProgram):
        if TYPE_CHECKING:
            assert _homogeneous_programs(programs, PipelineTemplateProgram)
        return _merge_templates(programs, scale_coupled_cohort=scale_coupled_cohort)
    if widen_pipelines and isinstance(first, PipelineProgram):
        if TYPE_CHECKING:
            assert _homogeneous_programs(programs, PipelineProgram)
        return _merge_pipelines(
            programs, scale_coupled_cohort=scale_coupled_cohort, widen_pipelines=True
        )
    return None
