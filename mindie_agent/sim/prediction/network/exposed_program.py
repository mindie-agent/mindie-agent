# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable program role and overlap descriptors for attribution.

[Role]
  Attach semantic service roles and independent/concurrent overlap structure to
  the existing Stage/program declarations so the exposed observer can price a
  realized schedule without re-simulating it.

[Invariants]
  * Cube, vector, memory and communication work map to semantic resource roles,
    never op-name substrings.
  * A coupled Roofline stage uses its four demands concurrently; distinct serial
    stages are joined by the observer's causal edges.
  * Host launch/minimum latency is explicit control, disclosed separately from
    measured AIV arithmetic.

[Timeouts & Locks]
  Pure record construction; no I/O or locks.

[Side-Effect Policy]
  Read-only immutable descriptors.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.prediction.runtime.exposed_intervals import service_role
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree

from ..runtime.exposed_clocks import (
    ROLE_COMMUNICATION as ROLE_COMMUNICATION,
)
from ..runtime.exposed_clocks import (
    ROLE_CONTROL as ROLE_CONTROL,
)
from ..runtime.exposed_clocks import (
    ROLE_COUPLED as ROLE_COUPLED,
)
from ..runtime.exposed_clocks import (
    ROLE_CUBE as ROLE_CUBE,
)
from ..runtime.exposed_clocks import (
    ROLE_MEMORY as ROLE_MEMORY,
)
from ..runtime.exposed_clocks import (
    ROLE_VECTOR as ROLE_VECTOR,
)
from ..runtime.exposed_clocks import (
    ROLES as ROLES,
)
from ..runtime.exposed_clocks import (
    StageDescriptor as StageDescriptor,
)
from ..runtime.stage import Program, Stage

MEMORY_RESOURCES = frozenset({"hbm", "mte2", "mte2_aic", "mte2_aiv", "mte3"})
COMMUNICATION_RESOURCES = frozenset({"link"})
VECTOR_RESOURCES = frozenset({"vector", "scalar"})


MATRIX_PREFIXES = ("matrix@", "cube@")
VECTOR_PREFIXES = ("vector@", "scalar@")
MEMORY_PREFIXES = ("mte", "fixpipe", "l2@", "ub", "l0")


def _resource_role(name: str) -> str:
    """Semantic role of one scoped physical resource or legacy alias."""
    role = service_role(name)
    if role != ROLE_CONTROL:
        return role
    if name.startswith(MATRIX_PREFIXES):
        return ROLE_CUBE
    if name.startswith(VECTOR_PREFIXES):
        return ROLE_VECTOR
    if name.startswith(MEMORY_PREFIXES):
        return ROLE_MEMORY
    return ROLE_CONTROL


class _RoleTimes(TypedDict):
    cube_ms: float
    vector_ms: float
    memory_ms: float
    communication_ms: float


@runtime_checkable
class _StagedProgram(Protocol):
    @property
    def stages(self) -> tuple[Stage, ...]: ...


@runtime_checkable
class _MinimumProvenance(Protocol):
    @property
    def minimum_provenance(self) -> JsonTree: ...


def _role_times(work: Mapping[str, float], rates: Mapping[str, float]) -> _RoleTimes:
    cube = vector = memory = communication = 0.0
    for name, amount in work.items():
        value = float(amount)
        if value <= 0.0:
            continue
        rate = rates.get(name, 0.0)
        if rate <= 0.0:
            raise ModelingError(f"exposed_stage_rate_missing:{name}")
        service = value / rate
        role = _resource_role(str(name))
        if role == ROLE_CUBE:
            cube = max(cube, service)
        elif role == ROLE_VECTOR:
            vector = max(vector, service)
        elif role == ROLE_MEMORY:
            memory = max(memory, service)
        elif role == ROLE_COMMUNICATION:
            communication = max(communication, service)
        else:
            # Host launch/control is a vector/control service node.
            vector = max(vector, service)
    return {"cube_ms": cube, "vector_ms": vector,
            "memory_ms": memory, "communication_ms": communication}


def descriptor_for_stage(
    stage: Stage, rates: Mapping[str, float], *,
    minimum_ms: float = 0.0, minimum_opaque: bool = False,
) -> StageDescriptor:
    """Derive a stage descriptor from its declared work and service rates."""
    times = _role_times(stage.work, rates)
    latency = stage.latency
    control = float(minimum_ms or 0.0) + max(0.0, latency)
    coupled = stage.coupled
    if coupled:
        role = ROLE_COUPLED
    elif times["cube_ms"] > 0.0:
        role = ROLE_CUBE
    elif times["vector_ms"] > 0.0:
        role = ROLE_VECTOR
    elif times["memory_ms"] > 0.0:
        role = ROLE_MEMORY
    elif times["communication_ms"] > 0.0:
        role = ROLE_COMMUNICATION
    else:
        role = ROLE_CONTROL
    return StageDescriptor(
        role=role, control_ms=control,
        opaque_control_ms=(control if minimum_opaque else 0.0),
        serial_after=stage.after,
        **times)


def program_descriptors(
    program: Program | _StagedProgram, rates: Mapping[str, float], *,
    minimum_ms: float = 0.0,
) -> tuple[StageDescriptor, ...]:
    """Describe every stage of one executable program in declaration order."""
    stages = program.stages if isinstance(program, _StagedProgram) else ()
    total_minimum = float(minimum_ms or 0.0)
    minimum_opaque = isinstance(program, _MinimumProvenance) and bool(program.minimum_provenance)
    descriptors = []
    for index, stage in enumerate(stages):
        descriptors.append(descriptor_for_stage(
            stage, rates,
            minimum_ms=(total_minimum if index == 0 else 0.0),
            minimum_opaque=minimum_opaque,
        ))
    if not stages and total_minimum > 0.0:
        descriptors.append(StageDescriptor(
            ROLE_CONTROL, control_ms=total_minimum, opaque_control_ms=total_minimum))
    return tuple(descriptors)


def declarations_from_program(
    program: Program | _StagedProgram, rates: Mapping[str, float], *, minimum_ms: float = 0.0,
) -> tuple[dict[str, JsonTree], ...]:
    """Serializable form of every stage descriptor."""
    return tuple({
        "role": item.role,
        **({"cube_ms": item.cube_ms} if item.cube_ms else {}),
        **({"vector_ms": item.vector_ms} if item.vector_ms else {}),
        **({"memory_ms": item.memory_ms} if item.memory_ms else {}),
        **({"communication_ms": item.communication_ms} if item.communication_ms else {}),
        **({"control_ms": item.control_ms} if item.control_ms else {}),
        **({"opaque_control_ms": item.opaque_control_ms}
           if item.opaque_control_ms else {}),
        **({"serial_after": list(item.serial_after)} if item.serial_after else {}),
    } for item in program_descriptors(program, rates, minimum_ms=minimum_ms))
