# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen Sim hub bindings and structural interfaces."""

from dataclasses import dataclass
from typing import Literal, Protocol

from .bindings import (
    CacheStorageBinding as CacheStateABI,
)
from .bindings import (
    CannVersionSpec,
    LayerQuantBinding,
    LinkCalibrationOverlay,
    PrimitiveTableBinding,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    ResolvedWeightQuant,
    canonical_sha256,
)
from .feature_plan import DeploymentRole, ResolvedFeaturePlan, StepPhase
from .leaf_program import LeafExecutionProgram
from .leaf_specs import LEAF_SPEC_KINDS
from .logical_graph import LogicalOpNode
from .origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from .physical_plan import PhysicalKernelOp, PhysicalKernelPlan

__all__ = [
    "AbiCapabilityResolver",
    "AbiEntryRecord",
    "FeatureResolver",
    "CacheStateABI",
    "CannAbiSnapshot",
    "LayerQuantBinding",
    "LeafFamilyRegistry",
    "LeafKernelDescriptor",
    "LinkCalibrationOverlay",
    "OperatorPhysicsKernel",
    "PrimitiveTableBinding",
    "ResolvedAbiCapability",
    "ResolvedCheckpointQuant",
    "ResolvedHardwareEnv",
    "StackBindingPolicy",
    "StepEvaluator",
    "canonical_sha256",
]


@dataclass(frozen=True, slots=True)
class AbiEntryRecord:
    """Pure versioned projection of a probed ABI row."""

    entry_id: str
    abi_id: str
    symbol_or_kernel: str
    min_cann_version: CannVersionSpec | None = None
    max_cann_version: CannVersionSpec | None = None
    optional_provider_pkg: str | None = None
    device_kernel_expansion: tuple[str, ...] = ()
    source_ref: str = ""


@dataclass(frozen=True, slots=True)
class CannAbiSnapshot:
    cann_version: str | CannVersionSpec
    soc_arch: Literal["A2", "A3", "A5"]
    available_symbols: frozenset[str]
    source_ref: str
    entries_by_symbol: tuple[tuple[str, tuple[str, ...]], ...] = ()
    manifest_sha256: str = ""
    entries: tuple[AbiEntryRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class StackBindingPolicy:
    stack_id: str
    phase: StepPhase
    role: DeploymentRole
    caller_pins: tuple[tuple[str, str], ...] = ()
    stack_bindings: tuple[tuple[str, str], ...] = ()


class FeatureResolver(Protocol):
    """Resolve a typed feature plan before ABI binding and lowering."""

    def resolve(
        self,
        *,
        hw: ResolvedHardwareEnv,
        weight_quant: ResolvedWeightQuant | ResolvedCheckpointQuant,
        abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
    ) -> ResolvedFeaturePlan: ...


class AbiCapabilityResolver(Protocol):
    """Resolve stack and provider eligibility for one logical operator."""

    def resolve_abi(
        self,
        *,
        logical_op: LogicalOpNode,
        hw: ResolvedHardwareEnv,
        cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
        quant_binding: LayerQuantBinding,
        requested_layout: str,
        feature_plan: ResolvedFeaturePlan | None = None,
    ) -> ResolvedAbiCapability: ...


class OperatorPhysicsKernel(Protocol):
    """Pure L3 physics program builder.

    FORBIDDEN inside implementations:
      - importing backends.abi_registry, primitives.loader, catalog, stacks, compose, hub
      - calling default_abi_registry(), _table_band_p50(), resolve_gather_cold_bw(),
        resolve_dispatch_envelope(), getattr(), hasattr()
      - branching on SKU strings or probing untyped metadata/kernel_params dicts
    """

    def build_program(
        self,
        op: PhysicalKernelOp,
        hw: ResolvedHardwareEnv,
    ) -> LeafExecutionProgram: ...


@dataclass(frozen=True, slots=True)
class LeafKernelDescriptor:
    """Single-owner immutable registration descriptor for one L3 leaf operator family."""

    family_name: str
    supported_spec_kinds: frozenset[str]
    owned_implementation_ids: frozenset[str]
    kernel: OperatorPhysicsKernel
    declared_feature_flags: frozenset[str] = frozenset()
    supports_periodic_waves: bool = False
    supports_native_peer: bool = False
    upstream_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = self.supported_spec_kinds - LEAF_SPEC_KINDS
        if unknown:
            raise ValueError(f"unknown_leaf_spec_kinds:{self.family_name}:{sorted(unknown)}")


class LeafFamilyRegistry(Protocol):
    """Frozen single-owner dispatch table mapping PhysicalKernelOp -> LeafKernelDescriptor.

    Validates unique ownership of family_name, owned_implementation_ids, and
    declared_feature_flags across all 21 families (closes PURE-007 / PURE-008).
    """

    def lookup(self, op: PhysicalKernelOp, /) -> LeafKernelDescriptor: ...

    def descriptor_for_family(self, family: str, /) -> LeafKernelDescriptor | None: ...

    def feature_owner(self, feature_id: str, /) -> LeafKernelDescriptor | None: ...

    def descriptors(self) -> tuple[LeafKernelDescriptor, ...]: ...


class StepEvaluator(Protocol):
    """Evaluate a compiled step for a caller-specified scope."""

    def evaluate(self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope) -> EvaluatedOriginReceipt: ...
