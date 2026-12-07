# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias, TypeVar, cast

from .types import DeploymentRole, FeatureTrack, KvTransferProtocol, MeshAxisName, Phase

_CanonicalValue = TypeVar("_CanonicalValue")
CanonicalFieldEncoder: TypeAlias = Callable[[object], _CanonicalValue]

CapabilitySeverity = Literal["blocking", "degraded", "advisory"]
CapabilityScope = Literal["simulation", "framework_shipping", "framework_target"]


@dataclass(frozen=True, slots=True)
class CapabilityGap:
    """Unified fail-closed gap for BOTH v0.2.0 simulation scope locks (Load3D/SuperKernel)
    and outer serving-framework shipping gaps."""

    gap_id: str
    code: str                                       # e.g. "SIM_CAPABILITY_GAP_V021", "STACK_ADAPTER_UNSHIPPED"
    gap_scope: CapabilityScope
    stack_id: str                                   # "sim_core" | "vllm-ascend" | "sglang-ascend" | "mindie-llm"
    stack_revision: str
    feature_or_knob: str
    reason: str
    severity: CapabilitySeverity = "blocking"
    blocking_shipping: bool = True
    phase: Phase | Literal["all"] = "all"
    role: DeploymentRole | Literal["all"] = "all"
    hw_arch: str = "all"
    remediation: str = ""


FrameworkCapabilityGap = CapabilityGap  # Canonical additive alias (identical L0 class)


@dataclass(frozen=True, slots=True)
class ConditionExpr:
    """Typed atomic predicate for multi-conjunct mutual-exclusion rules (MX-01..MX-15)."""

    subject: str                                    # e.g. "model.is_moe", "mesh.tp", "policy.recompute_scheduler_enable"
    op: Literal["eq", "ne", "gt", "ge", "lt", "le", "in", "not_in", "divisible_by"]
    value: int | float | bool | str | tuple[str, ...] | tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MutualExclusionRule:
    rule_id: str                                    # e.g. "MX-07" (9 conjuncts expressed cleanly!)
    when: tuple[ConditionExpr, ...]
    requires: tuple[ConditionExpr, ...]
    reason: str
    remediation: str
    severity: CapabilitySeverity = "blocking"


@dataclass(frozen=True, slots=True)
class QualificationContext:
    """Full immutable context for deterministic stack policy qualification (closes MX-06/07/08/14)."""

    stack_id: str
    stack_revision: str
    track: FeatureTrack
    phase: Phase
    role: DeploymentRole
    hw_arch: str
    mesh_axis_sizes: tuple[tuple[MeshAxisName, int], ...]
    model_facts: tuple[tuple[str, int | float | bool | str], ...] = ()
    operand_dtypes: tuple[tuple[str, str], ...] = ()
    available_abi_symbols: frozenset[str] = frozenset()
    hardware_caps: frozenset[str] = frozenset()
    recompute_scheduler_enable: bool = False
    raw_eager_baseline: bool = False
    launch_intent: Literal["evaluate", "solve_shipping", "solve_target", "emit_launch"] = "evaluate"

    def canonical_fields(self, encode: CanonicalFieldEncoder[_CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "available_abi_symbols": encode(self.available_abi_symbols),
            "hardware_caps": encode(self.hardware_caps),
            "hw_arch": encode(self.hw_arch),
            "launch_intent": encode(self.launch_intent),
            "mesh_axis_sizes": encode(self.mesh_axis_sizes),
            "model_facts": encode(self.model_facts),
            "operand_dtypes": encode(self.operand_dtypes),
            "phase": encode(self.phase),
            "raw_eager_baseline": encode(self.raw_eager_baseline),
            "recompute_scheduler_enable": encode(self.recompute_scheduler_enable),
            "role": encode(self.role),
            "stack_id": encode(self.stack_id),
            "stack_revision": encode(self.stack_revision),
            "track": encode(self.track),
        }


@dataclass(frozen=True, slots=True)
class PolicyDisposition:
    field_path: str
    status: Literal["applied", "downgraded", "rejected", "unmodeled"]
    reason: str
    provenance: Literal["explicit_caller", "stack_default", "catalog_default", "hardware_gate"]


@dataclass(frozen=True, slots=True)
class QualifiedPolicy:
    eligible_for_shipping: bool
    effective_policy_sha256: str
    effective_overrides: tuple[tuple[str, int | float | bool | str], ...] = ()
    dispositions: tuple[PolicyDisposition, ...] = ()
    gaps: tuple[CapabilityGap, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedCaptureDomainBinding:
    """Per-domain resolved capture signature (supports 1D buckets, multidimensional VLM/DiT shapes, & fallback)."""

    domain: str
    units: Literal["tokens", "requests", "verify_slots", "latent_tokens"]
    buckets: tuple[int, ...] = ()
    shape_signature_buckets: tuple[tuple[tuple[str, int], ...], ...] = ()
    verify_stride: int = 1
    fallback_mode: Literal["eager", "piecewise", "reject"] = "eager"

    def canonical_fields(self, encode: CanonicalFieldEncoder[_CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "buckets": encode(self.buckets),
            "domain": encode(self.domain),
            "fallback_mode": encode(self.fallback_mode),
            "shape_signature_buckets": encode(self.shape_signature_buckets),
            "units": encode(self.units),
            "verify_stride": encode(self.verify_stride),
        }

_ReplayRecord = TypeVar("_ReplayRecord", covariant=True)


class _ReplayConstructor(Protocol[_ReplayRecord]):
    def __call__(self, **fields: object) -> _ReplayRecord: ...


@dataclass(frozen=True, slots=True)
class ResolvedDeploymentBinding:
    """Pre-evaluation deployment binding: evaluated physics == emitted launch scripts 100%."""

    binding_sha256: str
    stack_id: str
    stack_revision: str
    role: DeploymentRole
    hw_arch: str
    hccl_expansion_by_comm: tuple[
        tuple[str, Literal["AI_CPU", "AIV", "CCU_MS", "CCU_SCHED", "SDMA", "HOST", "HOST_TS"]], ...
    ]
    capture_mode_by_phase: tuple[tuple[Phase, Literal["eager", "full", "piecewise", "mixed"]], ...]
    capture_domains: tuple[ResolvedCaptureDomainBinding, ...] = ()
    ordered_ranks: tuple[int, ...] = ()
    placement_sha256: str = ""
    kv_transfer_protocol: KvTransferProtocol = KvTransferProtocol.NONE
    proxy_router_affinity: Literal["round_robin", "chain_sticky", "load_aware", "none"] = "none"
    abi_pins: tuple[tuple[str, str], ...] = ()      # (logical_group_id, physical_abi_symbol)
    operating_batch_size: int = 1
    rank_nodes: tuple[tuple[int, int], ...] = ()
    schema_version: Literal["mindie.deployment-binding/1"] = field(
        init=False, default="mindie.deployment-binding/1"
    )

    @classmethod
    def from_replay_row(cls, row: Mapping[str, object]) -> ResolvedDeploymentBinding:
        """Restore the base binding from the in-process dataclass projection."""
        values = dict(row)
        del values["schema_version"]
        domains = cast(Iterable[Mapping[str, object]], values["capture_domains"])
        # The replay projection supplies the constructor's field names and values.
        capture_domain = cast(_ReplayConstructor[ResolvedCaptureDomainBinding], ResolvedCaptureDomainBinding)
        values["capture_domains"] = tuple(capture_domain(**domain) for domain in domains)
        values["kv_transfer_protocol"] = KvTransferProtocol(values["kv_transfer_protocol"])
        binding = cast(_ReplayConstructor[ResolvedDeploymentBinding], cls)
        return binding(**values)

    def canonical_fields(self, encode: CanonicalFieldEncoder[_CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "abi_pins": encode(self.abi_pins),
            "binding_sha256": encode(self.binding_sha256),
            "capture_domains": encode(self.capture_domains),
            "capture_mode_by_phase": encode(self.capture_mode_by_phase),
            "hccl_expansion_by_comm": encode(self.hccl_expansion_by_comm),
            "hw_arch": encode(self.hw_arch),
            "kv_transfer_protocol": encode(self.kv_transfer_protocol),
            "operating_batch_size": encode(self.operating_batch_size),
            "ordered_ranks": encode(self.ordered_ranks),
            "placement_sha256": encode(self.placement_sha256),
            "proxy_router_affinity": encode(self.proxy_router_affinity),
            "rank_nodes": encode(self.rank_nodes),
            "role": encode(self.role),
            "schema_version": encode(self.schema_version),
            "stack_id": encode(self.stack_id),
            "stack_revision": encode(self.stack_revision),
        }
