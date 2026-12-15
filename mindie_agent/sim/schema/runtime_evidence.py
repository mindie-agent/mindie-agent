# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Profiler provenance, environment declarations, and feature-track report contracts.

[Role] Define pure strongly-typed L0 profiler evidence, environment, and feature
  track contracts without legacy ``dict <-> Case`` round-trip parsing.
[Invariants] Strictly frozen dataclasses with deterministic ``canonical_fields``.
[Timeouts & Locks] Pure metadata records; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    normalize_provider_names,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .common import ModelingError

CompilationScalar: TypeAlias = JsonNull | bool | int | float | str
PROVIDER_DECLARATION_FIELDS = ("installed_providers", "installed_providers_declared", "config_package_evidence")


def _string(value: JsonValue, code: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(code)
    return value


def _flag(value: JsonValue, code: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(code)
    return value

@dataclass(frozen=True, slots=True)
class ProfileStepSequenceEntry:
    """Closed typed sequence record inside ``ProfileStepEntry``."""

    request_id: str
    prompt_tokens: int = 0
    prefix_tokens: int = 0
    prefix_generation: int = 0
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    prefix_cache_key: str = ""
    samples: Slot[bool] = EMPTY_SLOT
    media_encoded: bool = False

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "prefix_tokens": self.prefix_tokens,
            "prefix_generation": self.prefix_generation,
            "draft_proposal_tokens": self.draft_proposal_tokens,
            "draft_accepted_tokens": self.draft_accepted_tokens,
            "prefix_cache_key": self.prefix_cache_key,
            "media_encoded": self.media_encoded,
        }
        if self.samples.present:
            out["samples"] = self.samples.value
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "draft_accepted_tokens": encode(self.draft_accepted_tokens),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "media_encoded": encode(self.media_encoded),
            "prefix_cache_key": encode(self.prefix_cache_key),
            "prefix_generation": encode(self.prefix_generation),
            "prefix_tokens": encode(self.prefix_tokens),
            "prompt_tokens": encode(self.prompt_tokens),
            "request_id": encode(self.request_id),
            "samples": encode(self.samples),
        }


@dataclass(frozen=True, slots=True)
class ProfileReplicaAssignmentEntry:
    """Closed typed request-to-DP-replica mapping entry inside ``ProfileStepEntry``."""

    request_id: str
    replica: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replica": encode(self.replica),
            "request_id": encode(self.request_id),
        }


@dataclass(frozen=True, slots=True)
class ProfileStepEntry:
    """Closed typed profiler step geometry consumed by ``ProfileStepEvidence``."""

    step_id: str = ""
    selection_basis: str = ""
    scenario: str = ""
    phase: Literal["", "prefill", "decode"] = ""
    scope: Literal["", "model", "body"] = ""
    query_tokens: tuple[int, ...] = ()
    context_tokens: tuple[int, ...] = ()
    sequences: tuple[ProfileStepSequenceEntry, ...] = ()
    replica_assignment: tuple[ProfileReplicaAssignmentEntry, ...] = ()
    media_tokens_per_sequence: Slot[int] = EMPTY_SLOT
    image_size_declared: bool = False
    image_size: Slot[tuple[int, ...]] = EMPTY_SLOT
    chunk_id: int = 0

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {
            "phase": self.phase,
            "scope": self.scope,
            "sequences": [seq.to_wire_dict() for seq in self.sequences],
            "replica_assignment": {row.request_id: row.replica for row in self.replica_assignment},
            "chunk_id": self.chunk_id,
        }
        if self.step_id:
            out["step_id"] = self.step_id
        if self.selection_basis:
            out["selection_basis"] = self.selection_basis
        if self.scenario:
            out["scenario"] = self.scenario
        if len(self.query_tokens) == 1 and len(self.sequences) != 1:
            out["query_tokens"] = self.query_tokens[0]
        elif self.query_tokens:
            out["query_tokens"] = list(self.query_tokens)
        if len(self.context_tokens) == 1 and len(self.sequences) != 1:
            out["context_tokens"] = self.context_tokens[0]
        elif self.context_tokens:
            out["context_tokens"] = list(self.context_tokens)
        if self.media_tokens_per_sequence.present:
            out["media_tokens_per_sequence"] = self.media_tokens_per_sequence.value
        if self.image_size_declared:
            out["image_size"] = list(self.image_size.value) if self.image_size.present else True
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "chunk_id": encode(self.chunk_id),
            "context_tokens": encode(self.context_tokens),
            "image_size": encode(self.image_size),
            "image_size_declared": encode(self.image_size_declared),
            "media_tokens_per_sequence": encode(self.media_tokens_per_sequence),
            "phase": encode(self.phase),
            "query_tokens": encode(self.query_tokens),
            "replica_assignment": encode(self.replica_assignment),
            "scenario": encode(self.scenario),
            "scope": encode(self.scope),
            "selection_basis": encode(self.selection_basis),
            "sequences": encode(self.sequences),
            "step_id": encode(self.step_id),
        }


@dataclass(frozen=True, slots=True)
class ProfileStepGeometrySpec:
    """Closed strongly-typed profiler step geometry (single step or multi-step list)."""

    steps: tuple[ProfileStepEntry, ...] = ()
    multi_step: bool = False

    def to_wire_dict(self) -> JsonObject:
        if self.multi_step:
            return {"steps": [entry.to_wire_dict() for entry in self.steps]}
        if len(self.steps) == 1:
            return self.steps[0].to_wire_dict()
        return {"steps": [entry.to_wire_dict() for entry in self.steps]}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "multi_step": encode(self.multi_step),
            "steps": encode(self.steps),
        }


@dataclass(frozen=True, slots=True)
class ProfilerProvenance:
    """Non-causal profiler provenance attached to ``Software`` (C7-aligned)."""

    source_kind: str
    no_forward_latency_leakage: bool = True
    schema_version: str = ""
    parser_version: str = ""
    source_path: str = ""
    quantization_initialization: str = ""
    execution_mode: str = ""
    graph_capture_gap: str = ""
    runtime_origins: OpaqueProvenance = EMPTY_PROVENANCE
    observed_profile: OpaqueProvenance = EMPTY_PROVENANCE
    profile_step: OpaqueProvenance = EMPTY_PROVENANCE
    profile_step_geometry: Slot[ProfileStepGeometrySpec] = EMPTY_SLOT
    bridge_summary: OpaqueProvenance = EMPTY_PROVENANCE
    capture_model_config: OpaqueProvenance = EMPTY_PROVENANCE
    trace_geometry: OpaqueProvenance = EMPTY_PROVENANCE
    workload_timing: OpaqueProvenance = EMPTY_PROVENANCE
    extra: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bridge_summary": encode(self.bridge_summary),
            "capture_model_config": encode(self.capture_model_config),
            "execution_mode": encode(self.execution_mode),
            "extra": encode(self.extra),
            "graph_capture_gap": encode(self.graph_capture_gap),
            "no_forward_latency_leakage": encode(self.no_forward_latency_leakage),
            "observed_profile": encode(self.observed_profile),
            "parser_version": encode(self.parser_version),
            "profile_step": encode(self.profile_step),
            "profile_step_geometry": encode(self.profile_step_geometry),
            "quantization_initialization": encode(self.quantization_initialization),
            "runtime_origins": encode(self.runtime_origins),
            "schema_version": encode(self.schema_version),
            "source_kind": encode(self.source_kind),
            "source_path": encode(self.source_path),
            "trace_geometry": encode(self.trace_geometry),
            "workload_timing": encode(self.workload_timing),
        }


@dataclass(frozen=True, slots=True)
class ScopedTpOverride:
    """Typed per-submodule tensor-parallelism override record."""

    o_proj_tp_size: int = 0
    mlp_tp_size: int = 0
    lmhead_tp_size: int = 0
    embed_tp_size: int = 0
    qkv_iproj_tp_size: int = 0
    g_proj_tp_size: int = 0
    shared_expert_tp_size: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "embed_tp_size": encode(self.embed_tp_size),
            "g_proj_tp_size": encode(self.g_proj_tp_size),
            "lmhead_tp_size": encode(self.lmhead_tp_size),
            "mlp_tp_size": encode(self.mlp_tp_size),
            "o_proj_tp_size": encode(self.o_proj_tp_size),
            "qkv_iproj_tp_size": encode(self.qkv_iproj_tp_size),
            "shared_expert_tp_size": encode(self.shared_expert_tp_size),
        }


@dataclass(frozen=True, slots=True)
class CompilationDeclaration:
    """Independent vLLM compile and graph-capture declarations."""

    dialect: Literal["level", "mode", "unspecified"]
    mode: Slot[int | str]
    graph_mode: str
    capture_sizes: tuple[int, ...]
    splitting_ops: Slot[tuple[str, ...]]
    custom_ops: Slot[tuple[str, ...]]
    pass_config: tuple[tuple[str, CompilationScalar], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProviderPackageDeclarationFields:
    installed_providers: tuple[str, ...] = ()
    installed_providers_declared: bool = False
    provider_evidence: tuple[tuple[str, bool], ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class ProviderPackageDeclaration(_ProviderPackageDeclarationFields):
    """Installed providers and the observations that establish package availability."""

    def __init__(
        self, *, installed_providers: tuple[str, ...] = (),
        installed_providers_declared: bool = False,
        provider_evidence: tuple[tuple[str, bool], ...] = (),
    ) -> None:
        declared = _flag(installed_providers_declared, "installed_providers_declared_requires_bool")
        installed = set(normalize_provider_names(installed_providers))
        evidence: dict[str, bool] = {}
        for name, present in provider_evidence:
            normalized = _string(name, "config_package_evidence_requires_package_names").strip()
            if not normalized:
                raise ModelingError("config_package_evidence_requires_package_names")
            evidence[normalized] = _flag(present, f"config_package_evidence_requires_bool:{normalized}")
        for name, present in evidence.items():
            if present:
                installed.add(name)
            else:
                installed.discard(name)
        _ProviderPackageDeclarationFields.__init__(
            self, installed_providers=tuple(sorted(installed)), installed_providers_declared=declared,
            provider_evidence=tuple(sorted(evidence.items())),
        )

    def package_state(self, name: str) -> bool | None:
        """Return present, absent, or unobserved for a package."""
        name = name.strip()
        if name in self.installed_providers:
            return True
        if self.installed_providers_declared or any(key == name for key, _ in self.provider_evidence):
            return False
        return None

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "installed_providers": encode(self.installed_providers),
            "installed_providers_declared": encode(self.installed_providers_declared),
            "provider_evidence": encode(self.provider_evidence),
        }


@dataclass(frozen=True, slots=True)
class RuntimeEnvironmentDeclaration:
    """Launch controls selected before architecture-specific defaults are applied."""

    expansion_mode: str
    stack_expansion_mode: str
    task_queue_level: int
    hccl_buffsize_mib: int
    hccl_buffsize_ep_mib: Slot[int]
    hccl_intra_roce_enable: bool
    hccl_intra_pcie_enable: bool
    hccl_algorithms: Slot[str]
    hccl_algo_overrides: tuple[tuple[str, str], ...]
    allocator_settings: str
    cann_version: str
    packages: ProviderPackageDeclaration = field(default_factory=ProviderPackageDeclaration)
    configured_hccl_buffsize_mib: Slot[int] = EMPTY_SLOT

    @property
    def installed_providers(self) -> tuple[str, ...]:
        return self.packages.installed_providers

    @property
    def installed_providers_declared(self) -> bool:
        return self.packages.installed_providers_declared

    @property
    def provider_evidence(self) -> tuple[tuple[str, bool], ...]:
        return self.packages.provider_evidence

    def package_state(self, name: str) -> bool | None:
        return self.packages.package_state(name)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocator_settings": encode(self.allocator_settings),
            "cann_version": encode(self.cann_version),
            "configured_hccl_buffsize_mib": encode(self.configured_hccl_buffsize_mib),
            "expansion_mode": encode(self.expansion_mode),
            "hccl_algo_overrides": encode(self.hccl_algo_overrides),
            "hccl_algorithms": encode(self.hccl_algorithms),
            "hccl_buffsize_ep_mib": encode(self.hccl_buffsize_ep_mib),
            "hccl_buffsize_mib": encode(self.hccl_buffsize_mib),
            "hccl_intra_pcie_enable": encode(self.hccl_intra_pcie_enable),
            "hccl_intra_roce_enable": encode(self.hccl_intra_roce_enable),
            "packages": encode(self.packages),
            "stack_expansion_mode": encode(self.stack_expansion_mode),
            "task_queue_level": encode(self.task_queue_level),
        }


@dataclass(frozen=True, slots=True)
class FeatureTrackMechanismEntry:
    """Closed typed mechanism binding record inside ``FeatureTrackReportSpec``."""

    mechanism_id: str = ""
    state: str = ""
    ref: str = ""
    lowering_pass_id: str = ""
    notes: str = ""
    archs: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    phase_scope: Slot[tuple[str, ...]] = EMPTY_SLOT
    capability_predicates: tuple[str, ...] = ()
    options: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "archs": encode(self.archs),
            "capability_predicates": encode(self.capability_predicates),
            "lowering_pass_id": encode(self.lowering_pass_id),
            "mechanism_id": encode(self.mechanism_id),
            "models": encode(self.models),
            "notes": encode(self.notes),
            "options": encode(self.options),
            "phase_scope": encode(self.phase_scope),
            "ref": encode(self.ref),
            "state": encode(self.state),
        }


@dataclass(frozen=True, slots=True)
class FeatureTrackGapEntry:
    """Closed typed unimplemented target-track mechanism gap entry."""

    mechanism_id: str = ""
    category: str = ""
    summary: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "category": encode(self.category),
            "mechanism_id": encode(self.mechanism_id),
            "summary": encode(self.summary),
        }


@dataclass(frozen=True, slots=True)
class FeatureTrackReportSpec:
    """Closed strongly-typed feature track resolution report attached to ``RuntimeStackContext``."""

    stack: str = ""
    repository: str = ""
    feature_track: str = ""
    arch: str = ""
    active_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    merged_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    unmerged_pr_mechanisms: tuple[FeatureTrackMechanismEntry, ...] = ()
    unimplemented_gaps: tuple[FeatureTrackGapEntry, ...] = ()
    explicit_included: Slot[tuple[str, ...]] = EMPTY_SLOT
    explicit_excluded: Slot[tuple[str, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_mechanisms": encode(self.active_mechanisms),
            "arch": encode(self.arch),
            "explicit_excluded": encode(self.explicit_excluded),
            "explicit_included": encode(self.explicit_included),
            "feature_track": encode(self.feature_track),
            "merged_mechanisms": encode(self.merged_mechanisms),
            "repository": encode(self.repository),
            "stack": encode(self.stack),
            "unimplemented_gaps": encode(self.unimplemented_gaps),
            "unmerged_pr_mechanisms": encode(self.unmerged_pr_mechanisms),
        }
