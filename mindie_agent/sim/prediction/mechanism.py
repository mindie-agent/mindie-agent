# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-derived operator plans on the common resource engine.

[Role] Bind explicit typed work and executable programs as one operator extension.
[Invariants] Precision changes service demand on the same matrix resource.
  A plan owns physical work, including workspace traffic; semantic input shape
  remains on OpSpec. Calibration and observations are not planner arguments.
[Timeouts & Locks] Pure metadata operations; planners must stay bounded.
[Side-Effect Policy] No imports of device runtimes, measurements or external I/O.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import InitVar, dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.ir.op_execution_contracts import NativeProgramExecution
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_devices
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.operators import Work as Work

from .program.binding import RecipeContext
from .program.stages import KernelProgram, NativeProgram, Program, Stage
from .runtime.l2_residency import (
    AdmissionMemoryView,
    RawDieL2Bytes,
    UsableL2Bytes,
    resolve_usable_l2_bytes,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import ChannelRecords, Device, Link
    from mindie_agent.sim.schema.physical_mechanisms import PhysicalMechanismSpec
    from mindie_agent.sim.schema.workload import RequestView

    from .runtime.tile_solver import TilePipelineSpec
    from .streams import StreamOwners


@dataclass(frozen=True)
class Geometry:
    """Physical ownership inputs without vendor labels or calibration timings."""

    compute_units: int
    resource_units: Mapping[str, int] = field(default_factory=dict)
    buffers: Mapping[str, int] = field(default_factory=dict)
    buffer_units: Mapping[str, int] = field(default_factory=dict)
    physical_mechanisms: PhysicalMechanismSpec | None = None
    #: Declared per-second pipe rates and precision peaks.  A planner that must
    #: screen the same mapping the executor will select needs the same declared
    #: physical supply; these are source hardware facts, not observations.
    rates: Mapping[str, float] = field(default_factory=dict)
    compute_peaks: Mapping[str, float] = field(default_factory=dict)
    compute_arch: ComputeArchSpec | None = None
    datapath: DatapathCapabilitySpec | None = None
    replica: int = 0
    rank: int | None = None
    stream_owners: StreamOwners | None = None
    admission_memory_view: AdmissionMemoryView | None = None
    requests: tuple[RequestView, ...] = ()
    padded_tokens: int = 0
    layout: str = ""

    @property
    def raw_l2_bytes(self) -> RawDieL2Bytes:
        """Installed physical L2 capacity on this die before reservations or stream sharing."""
        if "l2" in self.buffers:
            return RawDieL2Bytes(max(0, int(self.buffers["l2"])))
        if self.datapath is not None:
            dp_buffers = dict(self.datapath.buffers)
            if "l2" in dp_buffers:
                return RawDieL2Bytes(max(0, int(dp_buffers["l2"])))
        if self.physical_mechanisms is not None:
            with suppress(AttributeError):
                capacity = self.physical_mechanisms.memory_hierarchy.l2_capacity_bytes
                return RawDieL2Bytes(max(0, int(capacity)))
        return RawDieL2Bytes(0)

    def usable_l2_bytes(self, die: int | None = None) -> UsableL2Bytes:
        """Live usable L2 capacity bounded by ``admission_memory_view`` and ``raw_l2_bytes``."""
        resolved_die = (0 if self.rank is None else int(self.rank)) if die is None else int(die)
        return resolve_usable_l2_bytes(
            Slot.of(self.admission_memory_view) if self.admission_memory_view is not None else EMPTY_SLOT, resolved_die, fallback_raw_l2=self.raw_l2_bytes,
        )

    @classmethod
    def from_devices(
        cls, devices: Sequence[Device], *, links: Sequence[Link] = (), transfer_channels: ChannelRecords = (),
    ) -> Geometry:
        """Use the same representative-shard ownership in export and execution."""
        first = devices[0]
        compute_arch, datapath = datapath_for_devices(
            devices, links=links, transfer_channels=transfer_channels
        )
        roles = dict(first.rates).keys() | {"cube", "host"}
        modes = dict(first.service_modes)
        pools = dict(first.buffers)
        return cls(
            first.compute_units,
            {**{role: first.units(role) for role in roles},
             **{name: first.units(role) for name, (role, _) in modes.items()}},
            {pool: min(dict(device.buffers)[pool] for device in devices) for pool in pools},
            {pool: first.pool_units(pool) for pool in pools},
            first.physical_mechanisms,
            dict(first.rates),
            dict(first.compute_peaks),
            compute_arch,
            datapath,
            0,
            int(first.rank),
        )


class _LegacyPlannerOptions(TypedDict, total=False):
    """Constructor compatibility for the optimizer's former audit flag."""

    optimizer_prefetch: bool


@runtime_checkable
class _ProgramWork(Protocol):
    @property
    def work(self) -> Iterable[tuple[str, Fraction]] | None: ...


@runtime_checkable
class _RecipeProgram(Program, Protocol):
    pass


def _recipe_program(program: Program | NativeProgram) -> Program:
    # The recipe interface predates native launch dispatch, which handles
    # NativeProgram before the generic stage path passes an owner keyword.
    if TYPE_CHECKING:
        assert isinstance(program, _RecipeProgram)
    return program


@dataclass(frozen=True, slots=True)
class OperatorPlan:
    work: Work
    program: Callable[[RecipeContext], Program]
    metadata: InitVar[_LegacyPlannerOptions | None] = None
    #: A native peer program owns its own phase events and launch handles. The
    #: common Execution launches it through launch_native_cohort instead of
    #: wrapping it in a synthetic KernelProgram stage.
    native: bool = False
    #: Structured pipeline specification attached before Engine lowering (never
    #: placed inside C11 Stage metadata).
    pipeline_spec: TilePipelineSpec | None = None
    #: Optional physical service context binder applied before work binding.
    context_binder: Callable[[RecipeContext], RecipeContext] | None = None
    traffic_rewrite_capable: bool = False
    program_execution: Slot[NativeProgramExecution] = EMPTY_SLOT

    def bind_context(self, context: RecipeContext) -> RecipeContext:
        if self.context_binder is not None:
            return self.context_binder(context)
        return context

    def lower(self, context: RecipeContext) -> Program:
        if self.native:
            inner = self.program(replace(context, setup_ms=0, minimum_ms=0))
            if TYPE_CHECKING:
                assert isinstance(inner, _ProgramWork)
            work: Iterable[tuple[str, Fraction]] | None = ()
            with suppress(AttributeError):
                work = inner.work
            return _recipe_program(NativeProgram(inner, tuple(work or ())))
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("body", after=("setup",),
                  program=Slot.of(self.program(replace(context, setup_ms=0, minimum_ms=0)))),
        ), minimum_ms=context.minimum_ms)


@dataclass(frozen=True)
class PlannedRecipe:
    """A scoped module supplies a planner; registry ownership stays with the caller."""

    build: Callable[[OpSpec, Geometry], OperatorPlan]
    kernels: Callable[[OpSpec], tuple[OpSpec, ...]] | None = None
    traffic_rewrite_capable: bool = False

    @staticmethod
    def declared_work(op: OpSpec) -> Work:
        """Capture canonical typed work from ``op`` before ``prepare()`` mutates work fields."""
        return Work.from_op(op)

    def lower(self, context: RecipeContext) -> Program:
        raise ModelingError("planned_recipe_requires_preparation")

    def prepare(self, op: OpSpec, geometry: Geometry) -> tuple[OpSpec, OperatorPlan]:
        plan = self.build(op, geometry)
        prepared = plan.work.apply(op)
        if plan.program_execution.present:
            execution = prepared.execution
            prepared = prepared.with_execution(replace(
                execution, lowering=replace(execution.lowering, program_execution=plan.program_execution),
            ))
        return prepared, plan

    def prepare_with_declared_work(self, op: OpSpec, geometry: Geometry) -> tuple[Work, OpSpec, OperatorPlan]:
        """Capture canonical pre-``prepare()`` typed work alongside ``(prepared, plan)``."""
        floor = Work.from_op(op)
        prepared, plan = self.prepare(op, geometry)
        return floor, prepared, plan
