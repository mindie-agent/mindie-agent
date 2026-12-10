# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Serving qualification and lazy registration at the adapter boundary."""
from __future__ import annotations

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Generic, Protocol, TypeAlias, TypeVar, runtime_checkable

from mindie_agent.contracts.ir.capability import (
    QualificationContext,
    QualifiedPolicy,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.reconciliation import Qwen4ExpSyncEvidence as Qwen4ExpSyncEvidence
from mindie_agent.sim.ir.bindings import AdapterGenerationId as AdapterGenerationId
from mindie_agent.sim.ir.bindings import ModelingError, ModelKey, ResourceKey, ValidatedDomainId
from mindie_agent.sim.ir.domain_types import SealedStackState, parse_stack_revision
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, ResolvedFeaturePlan
from mindie_agent.sim.ir.op_enums import MoeCommMode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

_LaunchIngress = TypeVar("_LaunchIngress", covariant=True)
_Hooks = TypeVar("_Hooks")
_BOOTSTRAP_GROUP = "mindie_agent.sim.bootstrap"
_bootstrap: StackWireCodec | None = None
_BOOTSTRAP_LOCK = Lock()
LaunchPlan: TypeAlias = PhysicalKernelPlan | Mapping[str, JsonValue]
LaunchRuntimeByRole: TypeAlias = Mapping[str, Mapping[str, JsonValue]]
EMPTY_LAUNCH_RUNTIME: LaunchRuntimeByRole = MappingProxyType({})


def project_stack_state(
    model: ModelKey,
    features: ResolvedFeaturePlan,
    *,
    stack_revision: str,
) -> SealedStackState:
    """Seal the stack identity and framework-neutral policies used by a step."""
    return SealedStackState(
        model=Slot.of(model), stack=Slot.of(ResourceKey(features.stack_id)),
        stack_revision=Slot.of(parse_stack_revision(stack_revision)) if stack_revision else EMPTY_SLOT,
        sequence_parallel=Slot.of(features.essence.sequence_parallel),
        capture=Slot.of(features.essence.capture), speculation=Slot.of(features.essence.speculative),
    )


@dataclass(frozen=True, slots=True)
class AdapterEventIdentity:
    """Sealed identity for pending work and adapter generation checks."""

    adapter_id: str
    generation_id: AdapterGenerationId
    plan_sha256: str
    request_id: str
    plane_id: str
    slot_id: str
    incarnation: int
    version: int

    def __post_init__(self) -> None:
        for label in (self.adapter_id, self.request_id, self.plane_id, self.slot_id):
            ValidatedDomainId(label)
        if len(self.plan_sha256) != _SHA256_HEX_LENGTH or any(
            char not in "0123456789abcdef" for char in self.plan_sha256
        ):
            raise ModelingError("adapter_event_invalid_plan_digest")
        if any(type(n) is not int or n < 0 for n in (self.incarnation, self.version)):
            raise ModelingError("adapter_event_invalid_incarnation_or_version")


_SHA256_HEX_LENGTH = 64
_REALIZED_EPLB_TRANSPORTS: frozenset[MoeCommMode] = frozenset({
    "allgather", "alltoall", "alltoallv", "mc2", "ep_alltoall", "tp_join_reduce",
})


@dataclass(frozen=True, slots=True)
class ForceEplbSourceDescriptor:
    """Realized caller geometry for one Force-EPLB source rank."""

    rank: int
    allocated_rows: int
    valid_rows: int
    routing_width: int
    transport: MoeCommMode
    destination_count: int
    experts_per_destination: int

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (
            self.rank, self.allocated_rows, self.valid_rows, self.routing_width,
            self.destination_count, self.experts_per_destination,
        )):
            raise ModelingError("force_eplb_source_requires_integer_geometry")
        if not (self.rank >= 0 and 0 <= self.valid_rows <= self.allocated_rows
                and min(self.routing_width, self.destination_count, self.experts_per_destination) > 0):
            raise ModelingError("force_eplb_source_invalid_geometry")
        if self.transport not in _REALIZED_EPLB_TRANSPORTS:
            raise ModelingError("force_eplb_source_requires_realized_transport")


class ServingCapabilities(Protocol):
    @property
    def stack_id(self) -> str: ...

    @property
    def stack_revision(self) -> str: ...


@runtime_checkable
class ServingStackAdapter(Protocol[_LaunchIngress]):
    """Qualify neutral engine policy and verify its deployed representation."""

    @property
    def stack_id(self) -> str: ...

    @property
    def stack_label(self) -> str: ...

    @property
    def default_stack_revision(self) -> str: ...

    def capability_catalog(self, stack_revision: str) -> ServingCapabilities: ...

    def decode_launch_config(self, raw_input: Path | str) -> tuple[_LaunchIngress, ...]: ...

    def qualify_policy(self, policy: EngineFeatureEssenceIR, ctx: QualificationContext) -> QualifiedPolicy: ...

    def resolve_deployment_binding(
        self, qualified: QualifiedPolicy, ctx: QualificationContext,
    ) -> ResolvedDeploymentBinding:
        """Project qualified feature decisions into a framework-neutral deployment binding."""
        ...

    def emit_launch_bundle(
        self, plan: LaunchPlan,
        binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
        *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME,
    ) -> dict[str, str]: ...

    def verify_launch_bundle(
        self, bundle: Mapping[str, str], plan: LaunchPlan,
        binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
        *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME,
    ) -> Mapping[str, JsonValue]: ...


@runtime_checkable
class SealedDeploymentDecoder(Protocol):
    def decode_deployment_binding(self, row: Mapping[str, JsonValue]) -> ResolvedDeploymentBinding: ...


@runtime_checkable
class StackWireCodec(Protocol):
    def normalize_wire(self, payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]: ...

    def encode_abi_wire(self, payload: Mapping[str, JsonValue]) -> JsonObject: ...

    def supports_dynamic_moe_comm(self, stack_id: str) -> bool: ...


def stack_wire_codec() -> StackWireCodec:
    global _bootstrap
    with _BOOTSTRAP_LOCK:
        if _bootstrap is None:
            _bootstrap = _load_stack_bootstrap()
        return _bootstrap


def _load_stack_bootstrap() -> StackWireCodec:
    # A checkout can run via python -m without distribution metadata. Read
    # the same entry-point declaration used by the installed wheel.
    source_config = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if source_config.is_file():
        config: Mapping[str, Mapping[str, Mapping[str, Mapping[str, str]]]] = tomllib.loads(
            source_config.read_text(encoding="utf-8")
        )
        bootstrap = config["project"]["entry-points"][_BOOTSTRAP_GROUP]["builtin"]
        entry = EntryPoint("builtin", bootstrap, _BOOTSTRAP_GROUP)
    else:
        (entry,) = entry_points(group=_BOOTSTRAP_GROUP, name="builtin")
    factory: Callable[[], StackWireCodec] = entry.load()
    codec = factory()
    if not isinstance(codec, StackWireCodec):
        raise TypeError("sim_stack_bootstrap_missing_wire_codec")
    return codec


class StackHookRegistry(Generic[_Hooks]):
    """Typed handle to the adapter hooks registered by the production entry point."""

    def __init__(self, hooks_type: type[_Hooks]) -> None:
        self._hooks_type = hooks_type

    def get(self) -> _Hooks:
        hooks = stack_wire_codec()
        if not isinstance(hooks, self._hooks_type):
            raise TypeError(f"sim_stack_bootstrap_expected:{self._hooks_type.__name__}")
        return hooks
