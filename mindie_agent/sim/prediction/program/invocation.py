# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kernel invocation descriptors and physical binding resolution.

[Role] Own invocation schemas and bind operator invocations to program primitives.
[Invariants] Deterministic binding without hidden physical defaults.
[Timeouts & Locks] Pure in-memory resolution; no locks.
[Side-Effect Policy] Read-only."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, TypeGuard, TypeVar, runtime_checkable

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.engine import Engine, Event
from mindie_agent.sim.prediction.program.stages import KernelProgram, Program, Stage
from mindie_agent.sim.prediction.runtime.contracts import (
    JsonField,
    project_json_fields,
    snapshot_json_fields,
)
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.invocation import (
    FloorConstraint,
    InvocationTiming,
    invocation_wire_json,
)
from mindie_agent.sim.schema.json_wire import decode_json_object
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.hardware import Device

    from .binding import Recipe, RecipeContext, _IdentityValue


InvocationRecord = Mapping[str, JsonValue | Mapping[str, tuple[str, ...]]]
_InvocationSelection = tuple[InvocationTiming, InvocationRecord]
_HardwareInvocations = tuple[tuple[int, tuple[tuple[str, tuple[float, float, str]], ...]], ...]
_MAX_HARDWARE_INVOCATIONS = 1024


@runtime_checkable
class _AlgorithmRecipe(Protocol):
    @property
    def algorithm(self) -> str: ...


@runtime_checkable
class _RecipeDeclaration(Protocol):
    @property
    def metadata(self) -> Mapping[str, JsonValue]: ...


def _context_operator(context: RecipeContext) -> OpSpec:
    op = context.op
    if TYPE_CHECKING:
        assert isinstance(op, OpSpec)
    return op


@dataclass(frozen=True)
class _InvocationFields:
    body: Program
    timing: InvocationTiming
    #: Independently provenanced merged floors; empty keeps legacy timing only.
    constraints: tuple[FloorConstraint, ...] = ()
    #: Optional deferred body resolver evaluated when startup finishes.
    body_resolver: Callable[[], Program] | None = None


@dataclass(frozen=True)
class InvocationProgram(_InvocationFields):
    """Start one prepared body behind declared invocation timing."""

    def __post_init__(self) -> None:
        if not isinstance(self.timing, InvocationTiming):
            raise TypeError("invocation_program_requires_invocation_timing")
        constraints = tuple(self.constraints)
        if not all(isinstance(item, FloorConstraint) for item in constraints):
            raise TypeError("invocation_program_requires_floor_constraints")
        _InvocationFields.__init__(self, self.body, self.timing, constraints, self.body_resolver)

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        startup_ms = max((self.timing.startup_ms, *(item.startup_ms
                          for item in self.constraints)), default=self.timing.startup_ms)
        minimum_ms = max((self.timing.minimum_ms, *(item.minimum_ms
                          for item in self.constraints)), default=self.timing.minimum_ms)
        if startup_ms == 0 and ready.done:
            body_prog = self.body_resolver() if self.body_resolver is not None else self.body
            body = body_prog.start(engine, name + ":body", ready, owner=owner)
            if minimum_ms == 0:
                return body
            immediate_floor = engine.submit(
                name + ":minimum", after=(ready,), latency=minimum_ms, owner=owner,
            )
            return engine.submit(name + ":complete", after=(body, immediate_floor), owner=owner)

        completion = engine.future(name + ":complete")
        floor: Event | None = (
            engine.submit(name + ":minimum", after=(ready,), latency=minimum_ms, owner=owner)
            if minimum_ms else None
        )

        def launch(startup: Event) -> None:
            # Expand the body only after startup has completed. This keeps idle
            # invocation state bounded and preserves the body's input readiness.
            body_prog = self.body_resolver() if self.body_resolver is not None else self.body
            body = body_prog.start(engine, name + ":body", startup, owner=owner)
            dependencies = (body,) if floor is None else (body, floor)

            def resolve_body(_: Event) -> None:
                engine.resolve(completion)

            engine.submit(
                name + ":body_complete", after=dependencies, owner=owner,
                on_complete=resolve_body,
            )

        engine.submit(
            name + ":startup", after=(ready,), latency=startup_ms,
            on_complete=launch, owner=owner,
        )
        return completion


def invocation_identity(
    case: Case, op: OpSpec, scope: str | None, device: Device,
) -> dict[str, _IdentityValue]:
    lowering = op.execution.lowering
    return {
        "hardware": {"key": case.machine.hardware_key or case.machine.sku,
                     "architecture": case.machine.arch_family,
                     "compute_units": device.compute_units,
                     "resource_units": dict(device.resource_units)},
        "runtime": case.runtime.stack_impl,
        "revision": case.runtime.stack_version,
        "format": case.runtime.kernel_format,
        "kernel": lowering.kernel.value.value if lowering.kernel.present else op.recipe,
        "implementation": lowering.implementation.value_or(""),
        "dtype": op.dtype or case.model.compute_dtype,
        "layout": op.layout,
        "replay_scope": scope or "none",
    }


class InvocationPolicy:
    def __init__(self, rules: Iterable[Mapping[str, JsonValue]] = ()) -> None:
        self.rules: list[tuple[JsonObject, InvocationTiming, str]] = []
        allowed = {"hardware", "runtime", "revision", "format", "kernel", "implementation",
                   "dtype", "layout", "replay_scope", "recipe", "family", "phase"}
        for raw in rules:
            match_fields = raw.get("match", {})
            if TYPE_CHECKING:
                assert isinstance(match_fields, dict)
            match = dict(match_fields)
            if match.keys() - allowed:
                raise ModelingError("invocation_unknown_identity_axes:" +
                                    ",".join(sorted(match.keys() - allowed)))
            timing = InvocationTiming.from_mapping({k: v for k, v in raw.items() if k != "match"})
            payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
            self.rules.append((match, timing, hashlib.sha256(payload.encode()).hexdigest()))

    def select(
        self, context: RecipeContext, recipe: Recipe | None, *, devices: Sequence[Device] = (),
    ) -> _InvocationSelection | None:
        op = _context_operator(context)
        lowering = op.execution.lowering
        explicit_class = lowering.invocation_class.text_or("")
        if not explicit_class and lowering.program_execution.present:
            explicit_class = lowering.program_execution.value.execution_class.text_or("")
        # A receive-only rank still enters an explicitly declared native
        # group. It may match a kernel rule even without locally charged work;
        # absent that rule, hardware class selection still requires evidence.
        if (context.service_boundary != "device_kernel"
                or (not context.work and not _recipe_algorithm(recipe)
                    and not (op.source_boundary == "kernel" and explicit_class)
                    and not op.execution.fusion.fusion_group_key.present)
                or op.family in {"barrier", "token_commit"}):
            return None
        service_identity = context.service_identity
        hardware = service_identity["hardware"]
        if TYPE_CHECKING:
            assert isinstance(hardware, Mapping)
        identity = {**service_identity, "hardware": hardware["key"],
                    "recipe": op.recipe, "family": op.family, "phase": op.phase}
        matches = [(len(match), timing, key, match) for match, timing, key in self.rules
                   if all(identity.get(axis) == value for axis, value in match.items())]
        if not matches:
            hardware_selection = hardware_invocation(context, devices, explicit_class=explicit_class or None)
            if hardware_selection is None:
                return None
            timing, record = hardware_selection
        else:
            specificity = max(row[0] for row in matches)
            selected = [row for row in matches if row[0] == specificity]
            if len(selected) != 1:
                raise ModelingError("invocation_ambiguous_matching_rules")
            _, timing, key, match = selected[0]
            record = {"id": key, "match": match, **timing.to_dict()}
        return timing, record


def hardware_invocation(
    context: RecipeContext, devices: Sequence[Device], *, explicit_class: str | None = None,
) -> _InvocationSelection | None:
    """An enclosing physical kernel pays its declared execution classes once."""
    work = context.native_work
    classes: tuple[str, ...]
    if explicit_class:
        classes = (explicit_class,)
    elif work.get("link", 0) or _context_operator(context).family == "collective":
        # Communication libraries and pure DMA do not imply an AIV kernel.
        return None
    else:
        classes = tuple(role for role in ("cube", "vector") if work.get(role, 0))
    return hardware_invocation_for_roles(devices, classes)


def hardware_invocation_for_roles(
    devices: Sequence[Device], roles: tuple[str, ...],
) -> _InvocationSelection | None:
    declarations = tuple(
        (device.rank, tuple((role, timing._cache_sig) for role, timing in device.kernel_invocations
                            if role in roles))
        for device in devices
    )
    selected = _cached_hardware_invocation(declarations)
    if selected is None:
        return None
    timing, digest = selected
    return timing, {
        "id": digest, "match": {"execution_classes": roles},
        "source": "device.kernel_invocations", **timing.to_dict(),
    }


@_bounded_lru_cache(maxsize=_MAX_HARDWARE_INVOCATIONS)
def _cached_hardware_invocation(
    declarations: _HardwareInvocations,
) -> tuple[InvocationTiming, str] | None:
    selected = [
        (rank, role, startup, minimum, provenance)
        for rank, device_classes in declarations
        for role, (startup, minimum, provenance) in device_classes
    ]
    if not selected:
        return None
    # Use the slowest shard member and pay a mixed cube/vector invocation once.
    rows: list[JsonValue] = [
        {"rank": rank, "class": role, "startup_ms": startup, "minimum_ms": minimum,
         "provenance": decode_json_object(provenance)}
        for rank, role, startup, minimum, provenance in selected
    ]
    timing = InvocationTiming.create(
        startup_ms=max(row[2] for row in selected),
        minimum_ms=max(row[3] for row in selected),
        provenance={"basis": "hardware_execution_class", "declarations": rows},
    )
    payload = invocation_wire_json(timing.to_dict())
    return timing, hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class _FloorJoinProgram:
    """Zero-startup invocation whose completion floor needs no second task.

    The declared floor completes at ``ready + minimum`` and the invocation
    completes at ``max(body, floor)``.  When the input is already ready that
    instant is known at submission, so one zero-work boundary with an explicit
    release expresses it exactly.  A not-yet-ready input keeps the general
    ``InvocationProgram`` (startup, floor and join) unchanged.
    """

    body: Program
    minimum_ms: float
    #: The selection provenance is carried as data; SOL admission reads it.
    provenance_fields: tuple[JsonField, ...] = ()
    #: Independently provenanced merged floors; empty keeps legacy behavior.
    constraints: tuple[FloorConstraint, ...] = ()

    @property
    def provenance(self) -> Mapping[str, JsonValue]:
        return project_json_fields(self.provenance_fields)

    def effective_minimum(self) -> float:
        return max((self.minimum_ms, *(item.minimum_ms
                                       for item in self.constraints)),
                   default=self.minimum_ms)

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        minimum = self.effective_minimum()
        if ready.time is None:
            return InvocationProgram(
                self.body,
                InvocationTiming.create(minimum_ms=minimum, provenance=self.provenance),
                self.constraints,
            ).start(engine, name, ready, owner=owner)
        body = self.body.start(engine, name + ":body", ready, owner=owner)
        return engine.submit(
            name + ":complete", after=(body,),
            release=ready.time + minimum, owner=owner,
        )


def _constraints(context: RecipeContext, timing: InvocationTiming) -> tuple[FloorConstraint, ...]:
    """Keep each merged source's floor and provenance separate."""
    constraints = [FloorConstraint.create(timing.startup_ms, timing.minimum_ms,
                                   timing.provenance, "invocation")]
    minimum = float(context.minimum_ms or 0.0)
    if minimum > 0:
        constraints.append(FloorConstraint.create(
            0.0, minimum,
            _minimum_provenance(context),
            "observation_diagnostic"))
    return tuple(constraints)


def _minimum_provenance(context: RecipeContext) -> JsonObject:
    provenance: Mapping[str, JsonValue] = context.minimum_provenance
    return dict(provenance or {})


def _recipe_algorithm(recipe: Recipe | None) -> str | None:
    return recipe.algorithm if isinstance(recipe, _AlgorithmRecipe) else None


_RecipeCandidate = TypeVar("_RecipeCandidate")


def _has_recipe_declaration(recipe: _RecipeCandidate) -> TypeGuard[_RecipeDeclaration]:
    return isinstance(recipe, _RecipeDeclaration) and isinstance(recipe.metadata, Mapping)


def _recipe_launch_fields(recipe: Recipe | None) -> Mapping[str, JsonValue] | None:
    if _has_recipe_declaration(recipe):
        fields = recipe.metadata
        if "launch_count" in fields or "launch_boundaries" in fields:
            return fields
    return None


def _declared_launch_count(recipe: Recipe | None, context: RecipeContext) -> int:
    """Return declared sequential device kernel launch count (default 1)."""
    fields = _recipe_launch_fields(recipe)
    raw = fields.get("launch_count") if fields is not None else None
    if fields is None and isinstance(context.op, OpSpec):
        lowering = context.op.execution.lowering
        program = lowering.program_execution
        submitted = program.value.submitted_kernels.value_or(1) if program.present else 1
        raw = lowering.launch_count.value_or(submitted)
    if type(raw) is int and raw >= 0:
        return raw
    return 1


def _nonempty_boundary_names(raw: JsonValue | None) -> TypeGuard[Sequence[str]]:
    return isinstance(raw, (list, tuple)) and bool(raw) and all(type(item) is str and item for item in raw)


def _declared_launch_boundaries(recipe: Recipe) -> tuple[str, ...]:
    """Return declared sequential launch-boundary stage names when present."""
    fields = _recipe_launch_fields(recipe)
    raw = fields.get("launch_boundaries") if fields is not None else None
    if _nonempty_boundary_names(raw):
        return tuple(raw)
    return ()


def _wrap_launch_program(
    body: Program, timing: InvocationTiming, constraints: tuple[FloorConstraint, ...],
) -> Program:
    if timing.startup_ms == 0 and timing.minimum_ms > 0:
        return _FloorJoinProgram(body, timing.minimum_ms, snapshot_json_fields(timing.provenance), constraints)
    return InvocationProgram(body, timing, constraints)


def _wrap_boundary_stages(
    program: Program,
    boundaries: tuple[str, ...],
    timing: InvocationTiming,
    single_constraints: tuple[FloorConstraint, ...],
) -> Program | None:
    """Wrap each declared launch-boundary Stage in its own per-launch invocation."""
    if not isinstance(program, KernelProgram):
        return None
    stage_names = [s.name for s in program.stages]
    if len(stage_names) == len(boundaries) and set(stage_names) == set(boundaries):
        if any(s.acquire or s.free or s.previous for s in program.stages):
            return None
        wrapped = tuple(
            Stage(
                s.name,
                after=s.after,
                program=Slot.of(_wrap_launch_program(
                    KernelProgram((replace(s, after=()),)),
                    timing,
                    single_constraints,
                )),
            )
            for s in program.stages
        )
        return KernelProgram(wrapped, minimum_ms=program.minimum_ms)
    if (
        len(program.stages) == 2
        and program.stages[0].name == "setup"
        and program.stages[1].name == "body"
        and program.stages[1].program.present
    ):
        inner = _wrap_boundary_stages(
            program.stages[1].program.value, boundaries, timing, single_constraints,
        )
        if inner is not None:
            return KernelProgram(
                (program.stages[0], replace(program.stages[1], program=Slot.of(inner))),
                minimum_ms=program.minimum_ms,
            )
    return None


def lower_invocation(recipe: Recipe, context: RecipeContext) -> Program:
    timing = context.invocation_timing
    if timing is None:
        return recipe.lower(context)
    if TYPE_CHECKING:
        assert isinstance(timing, InvocationTiming)
    launch_count = _declared_launch_count(recipe, context)
    if launch_count == 0:
        return recipe.lower(replace(context, invocation_timing=None))
    body = recipe.lower(replace(context, minimum_ms=0, invocation_timing=None))
    if launch_count > 1 and (timing.startup_ms > 0.0 or timing.minimum_ms > 0.0):
        boundaries = _declared_launch_boundaries(recipe)
        if len(boundaries) == launch_count:
            single_constraints = (
                FloorConstraint.create(timing.startup_ms, timing.minimum_ms,
                                timing.provenance, "invocation"),
            )
            wrapped_body = _wrap_boundary_stages(body, boundaries, timing, single_constraints)
            if wrapped_body is not None:
                regime_min = float(context.minimum_ms or 0.0)
                if regime_min > 0.0:
                    regime_prov = _minimum_provenance(context)
                    regime_constraint = (
                        FloorConstraint.create(0.0, regime_min, regime_prov, "observation_diagnostic"),
                    )
                    return _FloorJoinProgram(
                        wrapped_body, regime_min, snapshot_json_fields(regime_prov), regime_constraint,
                    )
                return wrapped_body
        provenance = {**dict(timing.provenance), "launch_count": launch_count}
        timing = InvocationTiming.create(
            startup_ms=timing.startup_ms * launch_count,
            minimum_ms=timing.minimum_ms * launch_count,
            provenance=provenance,
        )
    constraints = _constraints(context, timing)
    # Keep ``timing`` as the invocation's own declaration; the merged floor
    # stays in ``constraints`` so its provenance is never overwritten.
    return _wrap_launch_program(body, timing, constraints)
