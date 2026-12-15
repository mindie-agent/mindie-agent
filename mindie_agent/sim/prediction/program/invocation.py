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
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.prediction.engine import Engine, Event
from mindie_agent.sim.prediction.program.stages import Program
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

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import Device, Hardware
    from mindie_agent.sim.schema.runtime_contracts import Software

    from .binding import Recipe, RecipeContext, _IdentityValue

    class _ModelDtype(Protocol):
        @property
        def compute_dtype(self) -> str: ...

    class _InvocationCase(Protocol):
        @property
        def machine(self) -> Hardware: ...
        @property
        def runtime(self) -> Software: ...
        @property
        def model(self) -> _ModelDtype | None: ...


InvocationRecord = Mapping[str, JsonValue | Mapping[str, tuple[str, ...]]]
_InvocationSelection = tuple[InvocationTiming, InvocationRecord]
_HardwareInvocations = tuple[tuple[int, tuple[tuple[str, tuple[float, float, str]], ...]], ...]
_MAX_HARDWARE_INVOCATIONS = 1024


@runtime_checkable
class _AlgorithmRecipe(Protocol):
    @property
    def algorithm(self) -> str: ...


_ProgramOp: TypeAlias = LogicalOpNode | PhysicalKernelOp


def _op_family(op: _ProgramOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        return op.family
    sem = op.execution.lowering.semantic_family
    return sem.value.value if sem.present else op.semantic_kind


def _op_binding_label(op: _ProgramOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        abi = op.abi_binding
        return abi.implementation_id or abi.abi_id or abi.aclnn_symbol or op.family
    lowering = op.execution.lowering
    return (
        lowering.kernel.value.value if lowering.kernel.present else
        lowering.implementation.value if lowering.implementation.present else
        lowering.native_kind.value.value if lowering.native_kind.present else
        lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else _op_family(op)
    )


def _op_dtype(op: _ProgramOp, fallback: str) -> str:
    if isinstance(op, PhysicalKernelOp):
        return (op.outputs[0].dtype.value if op.outputs else "") or fallback
    return (
        op.logical_outputs[0].dtype.value if op.logical_outputs
        else (op.quant.output_format.text_or("") or op.quant.compute_format.text_or(""))
    ) or fallback


def _op_layout(op: _ProgramOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        return op.outputs[0].storage_format if op.outputs else ""
    if op.logical_attrs.view.value_or(False):
        return "strided"
    outs = op.ports.tensor_outputs
    return outs[0].layout.value.format if (outs and outs[0].layout.present) else ""


def _op_phase(op: _ProgramOp) -> str:
    return op.role if isinstance(op, LogicalOpNode) else ""


def _context_operator(context: RecipeContext) -> _ProgramOp:
    if not isinstance(context.op, (LogicalOpNode, PhysicalKernelOp)):
        raise ModelingError("invocation_context_requires_operator")
    return context.op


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
        startup_ms = max((self.timing.startup_ms, *(c.startup_ms for c in self.constraints)), default=self.timing.startup_ms)
        minimum_ms = max((self.timing.minimum_ms, *(c.minimum_ms for c in self.constraints)), default=self.timing.minimum_ms)
        if startup_ms == 0 and ready.done:
            body_prog = self.body_resolver() if self.body_resolver is not None else self.body
            body = body_prog.start(engine, name + ":body", ready, owner=owner)
            if minimum_ms == 0:
                return body
            floor_ev = engine.submit(name + ":minimum", after=(ready,), latency=minimum_ms, owner=owner)
            return engine.submit(name + ":complete", after=(body, floor_ev), owner=owner)
        completion = engine.future(name + ":complete")
        floor = engine.submit(name + ":minimum", after=(ready,), latency=minimum_ms, owner=owner) if minimum_ms else None

        def finish(_: Event) -> None:
            engine.resolve(completion)

        def launch(startup: Event) -> None:
            body_prog = self.body_resolver() if self.body_resolver is not None else self.body
            body = body_prog.start(engine, name + ":body", startup, owner=owner)
            deps = (body,) if floor is None else (body, floor)
            engine.submit(name + ":body_complete", after=deps, owner=owner, on_complete=finish)

        engine.submit(name + ":startup", after=(ready,), latency=startup_ms, on_complete=launch, owner=owner)
        return completion


def invocation_identity(case: _InvocationCase, op: _ProgramOp, scope: str | None, device: Device) -> dict[str, _IdentityValue]:
    implementation = (
        op.abi_binding.implementation_id if isinstance(op, PhysicalKernelOp)
        else op.execution.lowering.implementation.value_or("")
    )
    default_dtype = case.model.compute_dtype if case.model is not None else ""
    return {
        "hardware": {
            "key": case.machine.hardware_key or case.machine.sku, "architecture": case.machine.arch_family,
            "compute_units": device.compute_units, "resource_units": dict(device.resource_units),
        },
        "runtime": case.runtime.stack_impl, "revision": case.runtime.stack_version,
        "format": case.runtime.kernel_format, "kernel": _op_binding_label(op),
        "implementation": implementation, "dtype": _op_dtype(op, default_dtype),
        "layout": _op_layout(op), "replay_scope": scope or "none",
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
        if isinstance(op, PhysicalKernelOp):
            explicit_class, source_boundary, has_fusion_group = "", "kernel", False
        else:
            lowering = op.execution.lowering
            explicit_class = lowering.invocation_class.text_or("")
            if not explicit_class and lowering.program_execution.present:
                explicit_class = lowering.program_execution.value.execution_class.text_or("")
            source_boundary = op.source_boundary
            has_fusion_group = op.execution.fusion.fusion_group_key.present
        family = _op_family(op)
        # A receive-only rank still enters an explicitly declared native
        # group. It may match a kernel rule even without locally charged work;
        # absent that rule, hardware class selection still requires evidence.
        if (context.service_boundary != "device_kernel"
                or (not context.work and not _recipe_algorithm(recipe)
                    and not (source_boundary == "kernel" and explicit_class)
                    and not has_fusion_group)
                or family in {"barrier", "token_commit"}):
            return None
        service_identity = context.service_identity
        hardware = service_identity["hardware"]
        if TYPE_CHECKING:
            assert isinstance(hardware, Mapping)
        identity = {**service_identity, "hardware": hardware["key"],
                    "recipe": _op_binding_label(op), "family": family, "phase": _op_phase(op)}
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
    elif work.get("link", 0) or _op_family(_context_operator(context)) == "collective":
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
    """Zero-startup invocation whose completion floor needs no second task."""

    body: Program
    minimum_ms: float
    provenance_fields: tuple[JsonField, ...] = ()
    constraints: tuple[FloorConstraint, ...] = ()

    @property
    def provenance(self) -> Mapping[str, JsonValue]:
        return project_json_fields(self.provenance_fields)

    def effective_minimum(self) -> float:
        return max((self.minimum_ms, *(item.minimum_ms for item in self.constraints)), default=self.minimum_ms)

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        minimum = self.effective_minimum()
        if ready.time is None:
            return InvocationProgram(
                self.body, InvocationTiming.create(minimum_ms=minimum, provenance=self.provenance), self.constraints,
            ).start(engine, name, ready, owner=owner)
        body = self.body.start(engine, name + ":body", ready, owner=owner)
        return engine.submit(name + ":complete", after=(body,), release=ready.time + minimum, owner=owner)


def _constraints(context: RecipeContext, timing: InvocationTiming) -> tuple[FloorConstraint, ...]:
    """Keep each merged source's floor and provenance separate."""
    constraints = [FloorConstraint.create(timing.startup_ms, timing.minimum_ms, timing.provenance, "invocation")]
    minimum = float(context.minimum_ms or 0.0)
    if minimum > 0:
        constraints.append(FloorConstraint.create(0.0, minimum, dict(context.minimum_provenance or {}), "observation_diagnostic"))
    return tuple(constraints)


def _is_algorithm_recipe(recipe: Recipe | None) -> TypeGuard[_AlgorithmRecipe]:
    return isinstance(recipe, _AlgorithmRecipe)


def _recipe_algorithm(recipe: Recipe | None) -> str | None:
    return recipe.algorithm if _is_algorithm_recipe(recipe) else None


def _declared_launch_count(recipe: Recipe | None, context: RecipeContext) -> int:
    """Return declared sequential device kernel launch count (default 1)."""
    del recipe
    raw: int | None = None
    if isinstance(context.op, PhysicalKernelOp):
        raw = len(context.op.abi_binding.device_kernel_expansion) or 1
    elif isinstance(context.op, LogicalOpNode):
        lowering = context.op.execution.lowering
        program = lowering.program_execution
        raw = lowering.launch_count.value_or(program.value.submitted_kernels.value_or(1) if program.present else 1)
    return raw if type(raw) is int and raw >= 0 else 1


def _wrap_launch_program(body: Program, timing: InvocationTiming, constraints: tuple[FloorConstraint, ...]) -> Program:
    if timing.startup_ms == 0 and timing.minimum_ms > 0:
        return _FloorJoinProgram(body, timing.minimum_ms, snapshot_json_fields(timing.provenance), constraints)
    return InvocationProgram(body, timing, constraints)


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
        timing = InvocationTiming.create(
            startup_ms=timing.startup_ms * launch_count, minimum_ms=timing.minimum_ms * launch_count,
            provenance={**dict(timing.provenance), "launch_count": launch_count},
        )
    return _wrap_launch_program(body, timing, _constraints(context, timing))
