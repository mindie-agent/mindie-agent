# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure compilation of public program declarations into causal catalogs.

[Role] Translate existing KernelProgram/PipelineTemplate declarations into the
  frozen ProgramCatalog/FiniteProgramSpec records and bind fresh BindingFrames.
[Invariants] Compilation is pure: no Engine, Event, allocation, cursor or
  elapsed time enters a catalog. Names are labels; local ids, finite absolute
  indices and allocation symbols are the structural identity. Every existing
  Stage work amount is service milliseconds and is preserved exactly.
  Repeated homogeneous producers compile a bounded class catalog; index_of is
  the only per-index lookup and performs no enumeration.
[Timeouts & Locks] None: pure bounded construction O(number of declared
  classes * stages). No all-panel materialization.
[Side-Effect Policy] None. Submission helpers only call the caller's Engine.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import MISSING, Field, fields, is_dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.program.pipeline import PipelineCatalogSource, PipelineTemplate
from mindie_agent.sim.prediction.program.stages import (
    KernelProgram,
    ParallelProgram,
    Program,
    Stage,
)
from mindie_agent.sim.prediction.runtime.contracts import (
    AllocationBinding,
    AllocationKey,
    AllocationSpec,
    BindingFrame,
    CapTerm,
    CatalogGeneration,
    EdgeSpec,
    FiniteProgramSpec,
    GeometryValue,
    OccurrenceKey,
    PlacementSpec,
    PoolKey,
    PortBinding,
    PortSpec,
    ProgramCatalog,
    ReleaseSpec,
    ScalarExpr,
    StageClass,
    StageSpec,
    Submission,
    VersionBinding,
    WorkTerm,
)
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Allocation, Event
from mindie_agent.sim.prediction.scheduling.templates import start_pipeline_template
from mindie_agent.sim.schema.common import ModelingError

# ---------------------------------------------------------------------------
# Canonical structural identity


if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    _CanonicalInput: TypeAlias = (
        "DataclassInstance | ScalarExpr | Callable[[BindingFrame], bool] "
        "| Callable[[int], tuple[int, int, int, int, int]] | str | int | float | None "
        "| Sequence[_CanonicalInput] | Mapping[str, _CanonicalInput] | Mapping[int, _CanonicalInput]"
    )


_CanonicalJson: TypeAlias = "bool | int | float | str | None | list[_CanonicalJson] | dict[str, _CanonicalJson]"


@runtime_checkable
class _CallableIdentity(Protocol):
    __qualname__: str


def _canonical_callable(
    value: Callable[[BindingFrame], bool] | Callable[[int], tuple[int, int, int, int, int]],
) -> _CanonicalJson:
    if TYPE_CHECKING:
        assert isinstance(value, _CallableIdentity)
    module: str = ""
    with suppress(AttributeError):
        module = value.__module__
    qualname: str = ""
    with suppress(AttributeError):
        qualname = value.__qualname__
    return {"$callable": [str(module), str(qualname), id(value)]}


def _canonical(value: _CanonicalInput) -> _CanonicalJson:
    """Deterministic JSON-safe projection; never reads live runtime state."""
    if isinstance(value, Mapping):
        mapping: Mapping[str, _CanonicalInput] | Mapping[int, _CanonicalInput] = value
        rows: list[list[_CanonicalJson]] = [
            [_canonical(key), _canonical(item)] for key, item in mapping.items()
        ]
        def sort_key(row: list[_CanonicalJson]) -> str:
            return json.dumps(row[0], sort_keys=True)

        rows.sort(key=sort_key)
        mapped: list[_CanonicalJson] = list(rows)
        return {"$map": mapped}
    if isinstance(value, (tuple, list)):
        sequence: Sequence[_CanonicalInput] = value
        return [_canonical(item) for item in sequence]
    if isinstance(value, float):
        # repr distinguishes -0.0, NaN spelling and integral floats without
        # introducing host-dependent formatting.
        return {"$float": repr(value)}
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if callable(value):
        return _canonical_callable(value)
    if is_dataclass(value):
        field_specs: tuple[Field[_CanonicalInput], ...] = fields(value)
        result: dict[str, _CanonicalJson] = {"$type": type(value).__qualname__}
        # Read shallow dataclass storage so nested values retain their types.
        read_state = object.__getstate__
        state = read_state(value)
        members: Mapping[str, _CanonicalInput]
        if isinstance(state, tuple):
            stored: tuple[dict[str, _CanonicalInput] | None, dict[str, _CanonicalInput]] = state
            instance, slots = stored
            members = {**instance, **slots} if instance is not None else slots
        elif isinstance(state, dict):
            members = state
        else:
            members = {}
        for item in field_specs:
            if item.name in members:
                member = members[item.name]
            else:
                # Plain dataclasses can keep init=False defaults on the class.
                default = item.default
                if default is MISSING:
                    raise AttributeError(f"{type(value).__name__!r} object has no attribute {item.name!r}")
                member = default
            result[item.name] = _canonical(member)
        return result
    return {"$type": type(value).__qualname__, "$repr": repr(value)}


def _digest(value: _CanonicalInput) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _catalog_identity(catalog: ProgramCatalog) -> str:
    """Content identity of a catalog, excluding its derived display ids."""
    finite = catalog.finite.value if catalog.finite.present else None
    catalog_fields: dict[str, _CanonicalInput] = {
        "generation": catalog.generation,
        "stages": catalog.stages,
        "ports": catalog.ports,
        "external_edges": catalog.external_edges,
        "allocation_symbols": catalog.allocation_symbols,
        "state_schema": catalog.state_schema,
        "finite": None if finite is None else {
            "total": finite.total,
            "slots": finite.slots,
            "classes": finite.classes,
            "setup": finite.setup,
            "drain": finite.drain,
            "setup_ms": finite.setup_ms,
            "minimum_ms": finite.minimum_ms,
            "translation": finite.translation.value if finite.translation.present else None,
        },
        "host_spec": catalog.host_spec.value if catalog.host_spec.present else None,
        "selected_call_count": catalog.selected_call_count,
        "semantic_sources": catalog.semantic_sources,
        "guard": catalog.guard or None,
        "translation": catalog.translation.value if catalog.translation.present else None,
    }
    return _digest(catalog_fields)


# ---------------------------------------------------------------------------
# Stage / allocation translation



@runtime_checkable
class _ProducerBindingRows(Protocol):
    def rows(self, owner: int, /) -> Iterable[Mapping[str, JsonValue]]: ...


def _template_scopes(
    template: PipelineTemplate | None,
    producer_bindings: _ProducerBindingRows | Mapping[str, JsonValue] | None,
) -> dict[str, str]:
    scopes: dict[str, str] = {}
    rows: tuple[Mapping[str, JsonValue], ...] = ()
    if producer_bindings is not None:
        producer = producer_bindings
        if TYPE_CHECKING:
            assert isinstance(producer, _ProducerBindingRows)
        recorder = None
        with suppress(AttributeError):
            recorder = producer.rows
        if callable(recorder):
            rows = tuple(recorder(template.owner if template is not None else 0))
    if template is not None:
        rows = (*rows, *template.bindings)
    if isinstance(producer_bindings, Mapping):
        rows = (*rows, producer_bindings)
    for row in rows:
        if TYPE_CHECKING:
            # A producer may emit a non-record wire value.
            raw_row: Mapping[str, JsonValue] | JsonValue = row
        else:
            raw_row = row
        if not isinstance(raw_row, Mapping):
            continue
        row = raw_row
        name = row.get("name")
        scope = row.get("scope")
        if isinstance(name, str) and scope in {
                "invocation", "output", "panel", "slot"}:
            previous = scopes.get(name)
            if previous is not None and previous != scope:
                raise ModelingError(f"program_allocation_scope_conflict:{name}")
            scopes[name] = str(scope)
    return scopes


def _compile_stages(stages: Sequence[Stage], *, class_id: int,
                    scopes: Mapping[str, str],
                    symbols: dict[str, int],
                    specifications: list[AllocationSpec],
                    streams: dict[str, int],
                    nested: Mapping[str, ProgramCatalog] | None = None
                    ) -> tuple[StageSpec, ...]:
    """Compile one relative stage group. ``after``/``previous`` are local."""
    stages = tuple(stages)
    if not stages:
        raise ModelingError("program_catalog_stage_group_empty")
    local: dict[str, int] = {}
    for index, stage in enumerate(stages):
        if not isinstance(stage, Stage):
            raise ModelingError(
                f"program_catalog_requires_stage:{type(stage).__name__}")
        if stage.name in local:
            raise ModelingError(f"program_catalog_duplicate_stage:{stage.name}")
        local[stage.name] = index
        streams.setdefault(stage.name, len(streams))
    specs: list[StageSpec] = []
    for index, stage in enumerate(stages):
        edges: list[EdgeSpec] = []
        for key in stage.after:
            if key not in local:
                raise ModelingError(
                    f"program_catalog_unknown_predecessor:{stage.name}:{key}")
            edges.append(EdgeSpec(source_node=Slot.of(local[key])))
        previous_seen: set[tuple[int, int]] = set()
        for key in stage.previous:
            if key not in streams:
                raise ModelingError(
                    f"program_catalog_unknown_previous:{stage.name}:{key}")
            source = streams[key]
            if (source, -1) not in previous_seen:
                edges.append(EdgeSpec(source_node=Slot.of(source), iteration_delta=-1))
                previous_seen.add((source, -1))
        for key, lag in stage.previous_lags:
            if key not in streams:
                raise ModelingError(
                    f"program_catalog_unknown_previous:{stage.name}:{key}")
            source = streams[key]
            if (source, -lag) not in previous_seen:
                edges.append(EdgeSpec(source_node=Slot.of(source), iteration_delta=-lag))
                previous_seen.add((source, -lag))
        work = tuple(WorkTerm(
            physical_resource_role=str(role), issued=float(amount),
            useful=float(amount), unit="ms", service_conversion=1.0)
            for role, amount in stage.work.items() if float(amount) != 0.0)
        caps = tuple(CapTerm(physical_resource_role=str(role), rate=float(rate))
                     for role, rate in stage.caps.items())
        placement = tuple(PlacementSpec(
            physical_resource_role=str(role),
            units=tuple(int(unit) for unit in units))
            for role, units in stage.placement.items())
        acquire: list[AllocationSpec] = []
        release: list[ReleaseSpec] = []
        for allocation in stage.acquire:
            acquire.append(_allocation_spec(
                allocation, scopes, symbols, specifications))
        for allocation in stage.free:
            _allocation_spec(allocation, scopes, symbols, specifications)
            release.append(ReleaseSpec(
                symbol=symbols[allocation.name],
                scope_kind=scopes.get(allocation.name, "invocation")))
        nested_catalog = (nested or {}).get(stage.name)
        if stage.program.present and nested_catalog is None:
            raise ModelingError(
                f"program_catalog_nested_program_uncompiled:{stage.name}")
        specs.append(StageSpec(
            local_id=index,
            label=stage.name,
            class_id=class_id,
            relative_after=tuple(edges),
            stream_symbol=Slot.of(streams.setdefault(stage.name, len(streams))),
            work=work,
            latency_expr=float(stage.latency),
            caps=caps,
            coupled=bool(stage.coupled),
            priority=int(stage.priority),
            cohort_size=int(stage.cohort_size),
            cohort_widened=stage.cohort_widened,
            placement=placement,
            acquire=tuple(acquire),
            release=tuple(release),
            state_effects=(),
            output_ports=(),
            nested_catalog=Slot.of(nested_catalog) if nested_catalog is not None else EMPTY_SLOT,
        ))
    return tuple(specs)


def _allocation_spec(allocation: Allocation, scopes: Mapping[str, str],
                     symbols: dict[str, int],
                     specifications: list[AllocationSpec]) -> AllocationSpec:
    name = allocation.name
    scope = scopes.get(name, "invocation")
    amount = float(allocation.size)
    units = tuple(int(unit) for unit in allocation.units) or (0,)
    existing = next((spec for spec in specifications if spec.label == name), None)
    if existing is not None:
        existing_amount = existing.amount
        if TYPE_CHECKING:
            assert isinstance(existing_amount, (int, float))
        if (existing.pool_role != allocation.pool
                or float(existing_amount) != amount
                or tuple(existing.units) != units
                or existing.scope_kind != scope):
            raise ModelingError(f"program_allocation_conflict:{name}")
        return existing
    symbol = len(specifications)
    symbols[name] = symbol
    spec = AllocationSpec(
        symbol=symbol,
        label=name,
        pool_role=str(allocation.pool),
        amount=amount,
        scope_kind=scope,
        units=units,
        generation=0,
    )
    specifications.append(spec)
    return spec


def _freeze_catalog(*, implementation_id: str,
                    generation: CatalogGeneration,
                    stages: tuple[StageSpec, ...],
                    ports: tuple[PortSpec, ...],
                    external_edges: tuple[EdgeSpec, ...],
                    allocation_symbols: tuple[AllocationSpec, ...],
                    finite: FiniteProgramSpec | None,
                    selected_call_count: int,
                    semantic_sources: tuple[str, ...],
                    guard: Callable[[BindingFrame], bool] | Literal[False] | None = None) -> ProgramCatalog:
    skeleton = ProgramCatalog(
        catalog_id="catalog",
        implementation_id=implementation_id,
        generation=generation,
        stages=stages,
        ports=ports,
        external_edges=external_edges,
        allocation_symbols=allocation_symbols,
        finite=Slot.of(finite) if finite is not None else EMPTY_SLOT,
        selected_call_count=selected_call_count,
        semantic_sources=semantic_sources,
        guard=guard if guard is not None else False,
    )
    digest = _catalog_identity(skeleton)
    return ProgramCatalog(
        catalog_id="catalog:" + digest[:32],
        implementation_id=implementation_id + ":" + digest[:16],
        generation=generation,
        stages=stages,
        ports=ports,
        external_edges=external_edges,
        allocation_symbols=allocation_symbols,
        finite=Slot.of(finite) if finite is not None else EMPTY_SLOT,
        selected_call_count=selected_call_count,
        semantic_sources=semantic_sources,
        guard=guard if guard is not None else False,
    )


# ---------------------------------------------------------------------------
# Ordinary kernel DAG


def _stage_requires_stage_runtime(stage: Stage) -> bool:
    return bool(
        stage.deliveries or stage.latency_from_first_service
        or stage.cohort_members or stage.metadata or stage.keep_empty
        or stage.previous_lags
    )


def _iter_template_groups(template: PipelineTemplate) -> Iterator[tuple[Stage, ...]]:
    yield template.setup
    yield template.drain
    for phase in template.phases:
        yield from (phase.residue_stages or (phase.stages,))


def catalog_compilable(program: Program) -> bool:
    """True when a declaration has no opaque producer boundary.

    Opaque nested callbacks remain executable through the same public Engine,
    but they cannot be folded into an immutable catalog or a finite class.
    """
    match program:
        case KernelProgram():
            if not program.stages:
                return False
            # The causal Engine's flat catalog path submits a nested catalog
            # without the parent stage's dependencies today, so nested producers
            # must use the public Stage.submit path until that is fixed. Never run
            # nested work before its declared ready boundary.
            if any(
                stage.program.present or _stage_requires_stage_runtime(stage)
                for stage in program.stages
            ):
                return False
            # Cross-stage release identity is owned by the repeating/Engine public
            # submit path today; a catalog release must bind the same live grant.
            acquired_at: dict[str, int] = {}
            for index, stage in enumerate(program.stages):
                for allocation in stage.acquire:
                    acquired_at.setdefault(allocation.name, index)
            for index, stage in enumerate(program.stages):
                for allocation in stage.free:
                    if acquired_at.get(allocation.name) != index:
                        return False
            return True
        case PipelineCatalogSource():
            # Callback producers require explicit compilation.
            if program._catalog_template_kind != "declared":
                return False
            template = program._catalog_template()
            # Nested work or allocation lifecycles still need the Stage consumer.
            return (not _template_has_nested(template)
                    and not _template_has_allocations(template)
                    and not template.setup_ms
                    and not _template_requires_stage_runtime(template)
                    and not _has_cross_stage_previous(template)
                    and not _has_multi_class_stream_collision(template))
        case ParallelProgram():
            return bool(program.programs) and all(
                catalog_compilable(child) for child in program.programs)
    return False


def _template_has_allocations(template: PipelineTemplate) -> bool:
    return any(
        stage.acquire or stage.free
        for group in _iter_template_groups(template) for stage in group)


def _template_has_nested(template: PipelineTemplate) -> bool:
    return any(
        stage.program.present
        for group in _iter_template_groups(template) for stage in group)


def _template_requires_stage_runtime(template: PipelineTemplate) -> bool:
    return any(
        _stage_requires_stage_runtime(stage)
        for group in _iter_template_groups(template) for stage in group)


def _compile_nested(program: Program, *, generation: CatalogGeneration) -> ProgramCatalog:
    match program:
        case KernelProgram():
            return _compile_kernel(program, generation=generation, port_specs=())
        case PipelineCatalogSource():
            return _compile_template(program._catalog_template(),
                                     generation=generation, port_specs=())
        case ParallelProgram():
            children = tuple(
                _compile_nested(child, generation=generation)
                for child in program.programs)
            stages = tuple(StageSpec(
                local_id=index,
                label=f"parallel:{index}",
                class_id=0,
                nested_catalog=Slot.of(child),
            ) for index, child in enumerate(children))
            return _freeze_catalog(
                implementation_id="parallel-group",
                generation=generation,
                stages=stages,
                ports=(),
                external_edges=(),
                allocation_symbols=(),
                finite=None,
                selected_call_count=sum(child.selected_call_count for child in children),
                semantic_sources=tuple(
                    source for child in children for source in child.semantic_sources))
    raise ModelingError(
        f"program_catalog_unsupported_nested:{type(program).__name__}")


def _compile_kernel(program: KernelProgram, *,
                    generation: CatalogGeneration,
                    port_specs: Sequence[PortSpec]) -> ProgramCatalog:
    declarations = list(program.stages)
    if not declarations and not program.minimum_ms:
        raise ModelingError("program_catalog_kernel_requires_stages")
    names = [stage.name for stage in declarations]
    if len(set(names)) != len(names):
        raise ModelingError("program_catalog_duplicate_stage")
    if program.minimum_ms:
        declarations.append(Stage("__observation__", latency=float(program.minimum_ms)))
    if declarations:
        declarations.append(Stage(
            "__complete__", after=tuple(stage.name for stage in declarations)))
    symbols: dict[str, int] = {}
    specifications: list[AllocationSpec] = []
    streams: dict[str, int] = {}
    scopes: dict[str, str] = {}
    nested = {
        stage.name: _compile_nested(stage.program.value, generation=generation)
        for stage in declarations if stage.program.present
    }
    specs = _compile_stages(
        declarations, class_id=0, scopes=scopes, symbols=symbols,
        specifications=specifications, streams=streams, nested=nested)
    body_calls = sum(
        1 for stage in specs
        if stage.work or stage.latency_expr or stage.acquire or stage.release
        or stage.caps or stage.placement)
    return _freeze_catalog(
        implementation_id="kernel-program",
        generation=generation,
        stages=specs,
        ports=tuple(port_specs),
        external_edges=(),
        allocation_symbols=tuple(specifications),
        finite=None,
        selected_call_count=body_calls,
        semantic_sources=tuple(stage.name for stage in program.stages),
    )


# ---------------------------------------------------------------------------
# Finite pipeline template


def _compile_template(template: PipelineTemplate, *,
                      generation: CatalogGeneration,
                      port_specs: Sequence[PortSpec]) -> ProgramCatalog:
    if not isinstance(template, PipelineTemplate):
        raise ModelingError("program_catalog_requires_pipeline_template")
    scopes = _template_scopes(template, None)
    symbols: dict[str, int] = {}
    specifications: list[AllocationSpec] = []
    streams: dict[str, int] = {}
    for phase in template.phases:
        for group in (phase.residue_stages or (phase.stages,)):
            for stage in group:
                if isinstance(stage, Stage):
                    streams.setdefault(stage.name, len(streams))

    classes: list[StageClass] = []
    phase_classes: list[tuple[int, ...]] = []
    for phase in template.phases:
        groups = phase.residue_stages or (phase.stages,)
        ids: list[int] = []
        for group in groups:
            class_id = len(classes)
            nested = {
                stage.name: _compile_nested(stage.program.value, generation=generation)
                for stage in group if stage.program.present
            }
            classes.append(StageClass(
                class_id=class_id,
                stages=_compile_stages(
                    group, class_id=class_id, scopes=scopes,
                    symbols=symbols, specifications=specifications,
                    streams=streams, nested=nested)))
            ids.append(class_id)
        phase_classes.append(tuple(ids))

    setup_nested = {
        stage.name: _compile_nested(stage.program.value, generation=generation)
        for stage in template.setup if stage.program.present
    }
    drain_nested = {
        stage.name: _compile_nested(stage.program.value, generation=generation)
        for stage in template.drain if stage.program.present
    }
    setup = _compile_stages(
        template.setup, class_id=-1, scopes=scopes, symbols=symbols,
        specifications=specifications, streams=streams,
        nested=setup_nested) if template.setup else ()
    drain = _compile_stages(
        template.drain, class_id=-2, scopes=scopes, symbols=symbols,
        specifications=specifications, streams=streams,
        nested=drain_nested) if template.drain else ()

    index_of: Callable[[int], tuple[int, int, int, int, int]]
    if template.indexed_panels is not None:
        total = int(template.indexed_panels)
        producer_index = template.index_of
        if TYPE_CHECKING:
            assert producer_index is not None

        def indexed_panel(
            index: int, _producer: Callable[[int], tuple[int, int, int, int, int]] = producer_index,
            _ids: list[tuple[int, ...]] = phase_classes, _total: int = total,
        ) -> tuple[int, int, int, int, int]:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("program_catalog_index_requires_integer")
            if index < 0 or index >= _total:
                raise IndexError("program_catalog_index_out_of_range")
            phase_id, end, output, panel, slot = _producer(index)
            if (isinstance(phase_id, bool) or not isinstance(phase_id, int)
                    or not 0 <= phase_id < len(_ids)):
                raise ModelingError("program_catalog_index_mapping_invalid")
            ids = _ids[phase_id]
            class_id = ids[index % len(ids)] if len(ids) > 1 else ids[0]
            return (class_id, int(end), int(output), int(panel), int(slot))

        index_of = indexed_panel
        body_stages = len(classes[0].stages) if classes else 0
        selected = total * body_stages
    else:
        counts = tuple(int(phase.count) for phase in template.phases)
        total = sum(counts)
        ends = tuple(sum(counts[:position + 1])
                     for position in range(len(counts)))

        def sequential_panel(
            index: int, _counts: tuple[int, ...] = counts, _ends: tuple[int, ...] = ends,
            _ids: list[tuple[int, ...]] = phase_classes, _total: int = total,
        ) -> tuple[int, int, int, int, int]:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("program_catalog_index_requires_integer")
            if index < 0 or index >= _total:
                raise IndexError("program_catalog_index_out_of_range")
            phase_id = 0
            while phase_id < len(_ends) and index >= _ends[phase_id]:
                phase_id += 1
            if phase_id >= len(_ids):
                raise ModelingError("program_catalog_index_mapping_invalid")
            ids = _ids[phase_id]
            class_id = ids[index % len(ids)] if len(ids) > 1 else ids[0]
            return (class_id, _ends[phase_id], 0, index,
                    index % max(1, int(template.slots)))

        index_of = sequential_panel
        selected = 0
        cursor = 0
        for phase in template.phases:
            if phase.residue_stages:
                period = len(phase.residue_stages)
                full, rem = divmod(int(phase.count), period)
                selected += full * sum(len(group) for group in phase.residue_stages)
                selected += sum(
                    len(phase.residue_stages[(cursor + offset) % period])
                    for offset in range(rem)
                )
            else:
                selected += int(phase.count) * len(phase.stages)
            cursor += int(phase.count)

    finite = FiniteProgramSpec(
        total=total,
        slots=int(template.slots),
        classes=tuple(classes),
        index_of=index_of,
        setup=setup,
        drain=drain,
        setup_ms=float(template.setup_ms),
        minimum_ms=float(template.minimum_ms),
    )
    return _freeze_catalog(
        implementation_id="finite-pipeline",
        generation=generation,
        stages=(),
        ports=tuple(port_specs),
        external_edges=(),
        allocation_symbols=tuple(specifications),
        finite=finite,
        selected_call_count=selected,
        semantic_sources=tuple(phase.kind for phase in template.phases),
    )


# ---------------------------------------------------------------------------
# Public compiler / binder


def compile_program(program: Program, *, generation: CatalogGeneration,
                    port_specs: Sequence[PortSpec] = ()) -> ProgramCatalog:
    """Compile one immutable public program declaration.

    ``KernelProgram`` yields a flat relative DAG. ``PipelineTemplateProgram``
    and ``PipelineProgram`` yield a bounded finite class catalog. No Event,
    grant, cursor or measured duration is captured.
    """
    match program:
        case KernelProgram():
            return _compile_kernel(
                program, generation=generation, port_specs=port_specs)
        case PipelineCatalogSource():
            if program._catalog_template_kind == "opaque":
                raise ModelingError(
                    "program_catalog_opaque_pipeline_requires_finite_window")
            return _compile_template(
                program._catalog_template(), generation=generation, port_specs=port_specs)
        case ParallelProgram():
            return _compile_nested(program, generation=generation)
    raise ModelingError(
        f"program_catalog_unsupported_program:{type(program).__name__}")


def compile_pipeline_template(template: PipelineTemplate, *,
                              generation: CatalogGeneration,
                              port_specs: Sequence[PortSpec] = ()) -> ProgramCatalog:
    return _compile_template(
        template, generation=generation, port_specs=port_specs)


def _derived_allocations(catalog: ProgramCatalog, occurrence: OccurrenceKey,
                         memory_domain: str | None,
                         coordinates: Mapping[str, int]) -> dict[int, AllocationBinding]:
    result: dict[int, AllocationBinding] = {}
    for spec in catalog.allocation_symbols:
        amount = spec.amount
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            raise ModelingError(
                f"program_bind_allocation_scalar_requires_expression_eval:"
                f"{spec.label}")
        scope = str(spec.scope_kind)
        ordinal = 0
        if scope == "panel":
            ordinal = int(coordinates.get("panel_ordinal", 0))
        elif scope == "output":
            ordinal = int(coordinates.get("output_ordinal", 0))
        elif scope == "slot":
            ordinal = int(coordinates.get("slot_ordinal", 0))
        units = tuple(spec.units) or (0,)
        pool = PoolKey(
            physical_domain=str(memory_domain or "local"),
            rank=int(occurrence.rank),
            tier=str(spec.pool_role),
            name=str(spec.pool_role),
            unit=int(units[0]),
            quantity_unit="bytes",
        )
        key = AllocationKey(
            occurrence=occurrence,
            scope_kind=scope,
            scope_ordinal=ordinal,
            symbol=int(spec.symbol),
            generation=int(spec.generation),
        )
        result[int(spec.symbol)] = AllocationBinding(
            key=key,
            pool=pool,
            amount=float(amount),
            byte_ranges=(),
            owner="",
            storage=str(spec.label),
            access="readwrite",
            acquire=True,
        )
    return result


def bind_program(catalog: ProgramCatalog, *, occurrence: OccurrenceKey,
                 geometry: Mapping[str, GeometryValue],
                 values: Mapping[str, PortBinding],
                 resources: Mapping[str, str],
                 allocations: Sequence[AllocationBinding] = (),
                 state_reads: Mapping[str, VersionBinding] | tuple[()] = (),
                 conditions: Mapping[str, bool] | tuple[()] = (),
                 placement: Mapping[str, Sequence[int]] | tuple[()] = (),
                 host_fifo: str | None = None,
                 stream_bindings: Mapping[int, str] | tuple[()] = (),
                 memory_domain: str | None = None) -> BindingFrame:
    """Bind a fresh invocation frame. Never reuses another occurrence."""
    if not isinstance(occurrence, OccurrenceKey):
        raise ModelingError("program_bind_requires_occurrence_key")
    supplied: dict[int, AllocationBinding] = {}
    for binding in allocations:
        if not isinstance(binding, AllocationBinding):
            raise ModelingError("program_bind_requires_allocation_bindings")
        if binding.key.symbol in supplied:
            raise ModelingError(
                f"program_bind_duplicate_allocation_symbol:{binding.key.symbol}")
        supplied[binding.key.symbol] = binding
    derived = _derived_allocations(catalog, occurrence, memory_domain, {})
    for symbol, binding in derived.items():
        supplied.setdefault(symbol, binding)
    declared = {int(spec.symbol) for spec in catalog.allocation_symbols}
    unknown = set(supplied) - declared
    if unknown:
        raise ModelingError(
            "program_bind_unknown_allocation_symbol:" +
            ",".join(str(symbol) for symbol in sorted(unknown)))
    return BindingFrame(
        occurrence=occurrence,
        geometry=dict(geometry),
        values=dict(values),
        resources=dict(resources),
        allocations=supplied,
        state_reads=dict(state_reads or ()),
        conditions=dict(conditions or ()),
        placement={key: tuple(units)
                   for key, units in dict(placement or ()).items()},
        host_fifo=Slot.of(host_fifo) if host_fifo is not None else EMPTY_SLOT,
        stream_bindings={int(key): str(value)
                         for key, value in dict(stream_bindings or ()).items()},
        memory_domain=Slot.of(memory_domain) if memory_domain is not None else EMPTY_SLOT,
        coordinates={},
    )


def catalog_resource_roles(catalog: ProgramCatalog) -> tuple[str, ...]:
    """Every physical role the catalog can address, in stable order."""
    roles: set[str] = set()
    groups = [catalog.stages]
    if catalog.finite.present:
        finite = catalog.finite.value
        groups.extend((finite.setup, finite.drain,
                       *(item.stages for item in finite.classes)))
    for stages in groups:
        for stage in stages:
            roles.update(term.physical_resource_role for term in stage.work)
            roles.update(term.physical_resource_role for term in stage.caps)
            roles.update(item.physical_resource_role for item in stage.placement)
    return tuple(sorted(roles))


@runtime_checkable
class _CatalogGenerationSource(Protocol):
    catalog_generation: CatalogGeneration


def _generation(engine: Engine) -> CatalogGeneration:
    if TYPE_CHECKING:
        assert isinstance(engine, _CatalogGenerationSource)
    generation = None
    with suppress(AttributeError):
        generation = engine.catalog_generation
    if isinstance(generation, CatalogGeneration):
        return generation
    uid = ""
    with suppress(AttributeError):
        uid = engine.uid
    return CatalogGeneration(implementation_generation=str(uid or ""))


def _occurrence(engine: Engine) -> OccurrenceKey:
    creator = None
    with suppress(AttributeError):
        creator = engine.new_occurrence
    if not callable(creator):
        raise ModelingError("program_catalog_engine_requires_new_occurrence")
    occurrence = creator()
    if not isinstance(occurrence, OccurrenceKey):
        raise ModelingError("program_catalog_engine_occurrence_invalid")
    return occurrence


def submit_program_catalog(engine: Engine, catalog: ProgramCatalog, *,
                           name: str, after: Sequence[Event] = (),
                           owner: str = "") -> Submission:
    """Submit one catalog once with a fresh occurrence and binding frame."""
    submitter = None
    with suppress(AttributeError):
        submitter = engine.submit_catalog
    if not callable(submitter):
        raise ModelingError("program_catalog_engine_requires_submit_catalog")
    occurrence = _occurrence(engine)
    roles = catalog_resource_roles(catalog)
    binding = bind_program(
        catalog,
        occurrence=occurrence,
        geometry={},
        values={},
        resources={role: role for role in roles},
        memory_domain=None,
    )
    return submitter(catalog, binding, name=name, after=tuple(after),
                     owner=owner)


def submit_program(engine: Engine, program: Program, *, name: str, ready: Event,
                   owner: str = "") -> Submission:
    if isinstance(program, PipelineCatalogSource) and program._catalog_template_kind != "opaque":
        return submit_template(engine, program._catalog_template(),
                               name=name, ready=ready, owner=owner)
    if (
        isinstance(program, (KernelProgram, ParallelProgram))
        and not catalog_compilable(program)
    ):
        done = program.start(engine, name, ready, owner=owner)
        return Submission(
            occurrence=_occurrence(engine), start=ready, done=done,
            ports={}, allocations={}, selected_program_id=type(program).__name__)
    catalog = compile_program(program, generation=_generation(engine))
    return submit_program_catalog(
        engine, catalog, name=name, after=(ready,), owner=owner)


def _has_cross_stage_previous(template: PipelineTemplate) -> bool:
    for group in _iter_template_groups(template):
        names = {stage.name for stage in group}
        for stage in group:
            if any(dep != stage.name or dep not in names for dep in stage.previous):
                return True
    return False


def _has_multi_class_stream_collision(template: PipelineTemplate) -> bool:
    """True when distinct phase classes place different stage names at one local_id."""
    local_names: dict[int, str] = {}
    for phase in template.phases:
        for group in (phase.residue_stages or (phase.stages,)):
            for local_id, stage in enumerate(group):
                seen = local_names.get(local_id)
                if seen is not None and seen != stage.name:
                    return True
                local_names[local_id] = stage.name
    return False


def submit_template(engine: Engine, template: PipelineTemplate, *, name: str, ready: Event,
                    owner: str = "") -> Submission:
    start_direct: Callable[[Engine, str, Event, str], Event | None] = template._start_direct_if_needed
    done = start_direct(engine, name, ready, owner)
    if done is not None:
        return Submission(
            occurrence=_occurrence(engine), start=ready, done=done,
            ports={}, allocations={}, selected_program_id="finite-pipeline")
    if (
        _has_cross_stage_previous(template)
        or _has_multi_class_stream_collision(template)
        or template.setup_ms
        or _template_requires_stage_runtime(template)
    ):
        done = start_pipeline_template(
            engine, template, name, ready, owner=owner)
        return Submission(
            occurrence=_occurrence(engine), start=ready, done=done,
            ports={}, allocations={}, selected_program_id="finite-pipeline")
    catalog = compile_pipeline_template(
        template, generation=_generation(engine))
    return submit_program_catalog(
        engine, catalog, name=name, after=(ready,), owner=owner)


def submit_pipeline_catalog(engine: Engine, program: Program, *, name: str, ready: Event, owner: str) -> Event:
    """Submit a finite pipeline through the catalog on a configured engine."""
    if not isinstance(program, PipelineCatalogSource):
        raise ModelingError("program_catalog_requires_pipeline_source")
    return submit_template(engine, program._catalog_template(), name=name, ready=ready, owner=owner).done
