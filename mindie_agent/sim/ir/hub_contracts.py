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

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    COMPOSITE_PLACEHOLDER_SUFFIX,
    CacheDtypeBinding,
    CannVersionSpec,
    LayerQuantBinding,
    LinkCalibrationOverlay,
    PrimitiveTableBinding,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    ResolvedWeightQuant,
    SortedLabels,
    assert_non_composite_implementation_id,
    canonical_sha256,
    validate_executable_abi,
)
from .cache_abi import CacheStateABI
from .domain_types import AbiPinBinding, CannSymbolEntry, StackBindingEntry
from .feature_plan import DeploymentRole, ResolvedFeaturePlan, StepPhase
from .leaf_program import LeafExecutionProgram
from .leaf_specs import LEAF_SPEC_KINDS
from .logical_graph import CANONICAL_ATTENTION_KINDS, LogicalModelGraph, LogicalOpNode
from .origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from .physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from .total_values import LookupResult, Slot

__all__ = (
    "AbiCapabilityResolver",
    "AbiEntryRecord",
    "CANONICAL_ATTENTION_KINDS",
    "CANONICAL_KERNEL_RESOLUTION",
    "COMPOSITE_PLACEHOLDER_SUFFIX",
    "FeatureResolver",
    "CacheDtypeBinding",
    "CacheStateABI",
    "CannAbiSnapshot",
    "LayerQuantBinding",
    "LeafFamilyRegistry",
    "LeafKernelDescriptor",
    "LinkCalibrationOverlay",
    "MoeTransportBindingContract",
    "OperatorPhysicsKernel",
    "PrimitiveTableBinding",
    "ResolvedAbiCapability",
    "ResolvedCheckpointQuant",
    "ResolvedHardwareEnv",
    "StackBindingPolicy",
    "StepEvaluator",
    "TypedAttentionGraphBuilder",
    "assert_non_composite_implementation_id",
    "canonical_sha256",
    "validate_executable_abi",
)

# Step A1 caller shards must use this exact replacement contract.
CANONICAL_KERNEL_RESOLUTION: Final = (
    "Resolve typed execution with one "
    "mindie_agent.sim.hub.spine.CanonicalOriginSpine instance. Call "
    "CanonicalOriginSpine.resolve_invocation(request), then "
    "CanonicalOriginSpine.compile_physical_plan(invocation.program, invocation), then "
    "CanonicalOriginSpine.evaluate(physical_plan, scope). Project the result from the "
    "EvaluatedOriginReceipt for the requested scope. For operator-only inspection, use "
    "DefaultLeafFamilyRegistry.descriptors() or DefaultLeafFamilyRegistry.descriptor_for_family(family) "
    "from mindie_agent.sim.hub.leaf_registry. Resolve a concrete binding using "
    "DefaultAbiCapabilityResolver.resolve_abi(logical_op=logical_op, hw=environment.hardware, "
    "cann_abi_snapshot=environment.abi_snapshot, stack_policy=environment.stack_policy, "
    "quant_binding=quant_binding, requested_layout=requested_layout, feature_plan=environment.feature_plan) "
    "from mindie_agent.sim.hub.abi_resolver and validate the result with validate_executable_abi."
)


@dataclass(frozen=True, slots=True)
class AbiEntryRecord:
    """Pure versioned projection of a probed ABI row."""

    entry_id: str
    abi_id: str
    symbol_or_kernel: str
    min_cann_version: Slot[CannVersionSpec] = field(default_factory=Slot.empty)
    max_cann_version: Slot[CannVersionSpec] = field(default_factory=Slot.empty)
    optional_provider_pkg: str = ""
    device_kernel_expansion: tuple[str, ...] = field(default_factory=tuple)
    source_ref: str = ""
    graph_motif: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields: JsonObject = {
            "abi_id": encode(self.abi_id),
            "device_kernel_expansion": encode(self.device_kernel_expansion),
            "entry_id": encode(self.entry_id),
            "max_cann_version": encode(self.max_cann_version),
            "min_cann_version": encode(self.min_cann_version),
            "optional_provider_pkg": encode(self.optional_provider_pkg),
            "source_ref": encode(self.source_ref),
            "symbol_or_kernel": encode(self.symbol_or_kernel),
            "graph_motif": encode(self.graph_motif),
        }
        return fields


@dataclass(frozen=True, slots=True)
class _CannAbiSnapshotFields:
    cann_version: str | CannVersionSpec
    soc_arch: str
    available_symbols: SortedLabels[str]
    source_ref: str
    entries_by_symbol: tuple[CannSymbolEntry, ...] = ()
    manifest_sha256: str = ""
    entries: tuple[AbiEntryRecord, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class CannAbiSnapshot(_CannAbiSnapshotFields):

    def __init__(
        self,
        cann_version: str | CannVersionSpec,
        soc_arch: str,
        available_symbols: Iterable[str],
        source_ref: str,
        entries_by_symbol: tuple[CannSymbolEntry, ...] = (),
        manifest_sha256: str = '',
        entries: tuple[AbiEntryRecord, ...] = (),
    ) -> None:
        _CannAbiSnapshotFields.__init__(
            self,
            cann_version=cann_version,
            soc_arch=soc_arch,
            available_symbols=SortedLabels(available_symbols),
            source_ref=source_ref,
            entries_by_symbol=entries_by_symbol,
            manifest_sha256=manifest_sha256,
            entries=entries,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "available_symbols": encode(self.available_symbols),
            "cann_version": encode(self.cann_version),
            "entries": encode(self.entries),
            "entries_by_symbol": encode(self.entries_by_symbol),
            "manifest_sha256": encode(self.manifest_sha256),
            "soc_arch": encode(self.soc_arch),
            "source_ref": encode(self.source_ref),
        }


@dataclass(frozen=True, slots=True)
class StackBindingPolicy:
    stack_id: str
    phase: StepPhase
    role: DeploymentRole
    caller_pins: tuple[AbiPinBinding, ...] = ()
    stack_bindings: tuple[StackBindingEntry, ...] = ()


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


NO_FEATURE_PLAN: Slot[ResolvedFeaturePlan] = Slot.empty()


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
        feature_plan: Slot[ResolvedFeaturePlan] = NO_FEATURE_PLAN,
    ) -> ResolvedAbiCapability: ...


class TypedAttentionGraphBuilder(Protocol):
    """Expand one attention node using the logical graph's typed phase and topology."""

    def gqa(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]: ...

    def mla(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]: ...

    def kda(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]: ...

    def gdn(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]: ...

    def dcp(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]: ...


@dataclass(frozen=True, slots=True)
class MoeTransportBindingContract:
    """Carry the chosen dispatch quantization policy and its resolved transport ABI."""

    moe_dispatch_quantization: Literal["none", "routed_expert"]
    abi_binding: ResolvedAbiCapability

    def __post_init__(self) -> None:
        if self.moe_dispatch_quantization not in ("none", "routed_expert"):
            raise ValueError("unknown_moe_dispatch_quantization")
        validate_executable_abi(self.abi_binding)

    @property
    def comm_quant_mode(self) -> int | Literal["default"]:
        mode = self.abi_binding.comm_quant_mode
        return mode.value if mode.present else "default"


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

    def descriptor_for_family(self, family: str, /) -> LookupResult[LeafKernelDescriptor]: ...

    def feature_owner(self, feature_id: str, /) -> LookupResult[LeafKernelDescriptor]: ...

    def descriptors(self) -> tuple[LeafKernelDescriptor, ...]: ...


class StepEvaluator(Protocol):
    """Evaluate a compiled step for a caller-specified scope.

    At cutover, CanonicalOriginSpine owns the logical graph, concrete ABI
    binding, physical plan and typed replay that produce the origin receipt.
    Model, body and subgraph consumers project that receipt through one path.
    See ``CANONICAL_KERNEL_RESOLUTION`` for the caller entrypoints.
    """

    def evaluate(self, physical_plan: PhysicalKernelPlan, scope: ReceiptScope) -> EvaluatedOriginReceipt: ...
