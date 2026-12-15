# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified L0 stack contracts, launch ingress metadata, and runtime hook registry.

[Role] Define launch ingress records, ``RuntimeStackAdapter`` protocol, and
  ``STACK_HOOKS`` while re-exporting orthogonal stack admission, quantization,
  cache ABI, execution, scheduling, and capability contracts.
[Invariants] Zero inference-engine implementation imports; pure L0 contracts.
[Timeouts & Locks] Pure in-memory contracts and hook lookup; no locks.
[Side-Effect Policy] Immutable records; explicit hook registration only.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.contracts.stage_e_admission import (
    ARCHIVED_A2_SKUS as ARCHIVED_A2_SKUS,
)
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS as STAGE_E_ACTIVE_SKUS,
)
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_CANONICAL_QUANT_CLASSES as STAGE_E_CANONICAL_QUANT_CLASSES,
)
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS as STAGE_E_OFFICIAL_TRACK_PINS,
)
from mindie_agent.contracts.stage_e_admission import (
    UNSUPPORTED_EFFECTIVE_QUANT_CLASSES as UNSUPPORTED_EFFECTIVE_QUANT_CLASSES,
)
from mindie_agent.contracts.stage_e_admission import (
    AdmissionCommitment as AdmissionCommitment,
)
from mindie_agent.contracts.stage_e_admission import (
    CertificationScope as CertificationScope,
)
from mindie_agent.contracts.stage_e_admission import (
    CertificationStatus as CertificationStatus,
)
from mindie_agent.contracts.stage_e_admission import (
    FiveTupleKey as FiveTupleKey,
)
from mindie_agent.contracts.stage_e_admission import (
    ProvenanceTier as ProvenanceTier,
)
from mindie_agent.contracts.stage_e_admission import (
    SimulationAdmissionMode as SimulationAdmissionMode,
)
from mindie_agent.contracts.stage_e_admission import (
    StackReleasePin as StackReleasePin,
)
from mindie_agent.contracts.stage_e_admission import (
    is_archived_a2_sku as is_archived_a2_sku,
)
from mindie_agent.contracts.stage_e_admission import (
    is_supported_effective_quant_class as is_supported_effective_quant_class,
)
from mindie_agent.sim.ir.cache_abi import (
    CachePlacementRule as CachePlacementRule,
)
from mindie_agent.sim.ir.cache_abi import (
    CachePlaneABI as CachePlaneABI,
)
from mindie_agent.sim.ir.cache_abi import (
    CacheStateABI as CacheStateABI,
)
from mindie_agent.sim.ir.stack_protocol import ServingStackAdapter, StackHookRegistry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

from .checkpoint import CheckpointQuantMap
from .common import ModelingError
from .datapath import SourceRef
from .hardware import Hardware
from .json_codec import freeze_json_pairs
from .json_wire import project_json
from .model import LayerPlan, ModelSpec
from .parallel import ParallelSpec
from .stack_admission import (
    ALLOCATION_FREQUENCIES as ALLOCATION_FREQUENCIES,
)
from .stack_admission import (
    CACHE_COMPONENT_ROLES as CACHE_COMPONENT_ROLES,
)
from .stack_admission import (
    CACHE_PLANE_KINDS as CACHE_PLANE_KINDS,
)
from .stack_admission import (
    CACHE_SCOPES as CACHE_SCOPES,
)
from .stack_admission import (
    CAPTURE_FALLBACKS as CAPTURE_FALLBACKS,
)
from .stack_admission import (
    CAPTURE_MODE_TO_RUNTIME as CAPTURE_MODE_TO_RUNTIME,
)
from .stack_admission import (
    CAPTURE_MODES as CAPTURE_MODES,
)
from .stack_admission import (
    CAPTURE_UNITS as CAPTURE_UNITS,
)
from .stack_admission import (
    DEFAULT_INDEX_KERNEL_BLOCK_SIZE as DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
)
from .stack_admission import (
    FRAMEWORK_REWRITE_KINDS as FRAMEWORK_REWRITE_KINDS,
)
from .stack_admission import (
    INDEX_KERNEL_BLOCK_ALIGN as INDEX_KERNEL_BLOCK_ALIGN,
)
from .stack_admission import (
    INDEX_KERNEL_BLOCK_MAX as INDEX_KERNEL_BLOCK_MAX,
)
from .stack_admission import (
    MANIFEST_BINDING_STATES as MANIFEST_BINDING_STATES,
)
from .stack_admission import (
    MEMORY_TIERS as MEMORY_TIERS,
)
from .stack_admission import (
    PD_TRANSFER_MODES as PD_TRANSFER_MODES,
)
from .stack_admission import (
    PD_TRANSPORT_KINDS as PD_TRANSPORT_KINDS,
)
from .stack_admission import (
    PREEMPTION_POLICIES as PREEMPTION_POLICIES,
)
from .stack_admission import (
    REWRITE_TRACKS as REWRITE_TRACKS,
)
from .stack_admission import (
    STACK_ADAPTER_PROTOCOL_VERSION as STACK_ADAPTER_PROTOCOL_VERSION,
)
from .stack_admission import (
    STACK_OPTIMIZATION_MODES as STACK_OPTIMIZATION_MODES,
)
from .stack_admission import (
    STACK_TRACKS as STACK_TRACKS,
)
from .stack_admission import (
    SYNTHESIS_READINESS_CLASSES as SYNTHESIS_READINESS_CLASSES,
)
from .stack_admission import (
    TOKEN_OWNERSHIP_AXES as TOKEN_OWNERSHIP_AXES,
)
from .stack_admission import (
    WORK_UNIT_KINDS as WORK_UNIT_KINDS,
)
from .stack_admission import (
    WORKLOAD_DOMAINS as WORKLOAD_DOMAINS,
)
from .stack_admission import (
    WRITE_TRIGGERS as WRITE_TRIGGERS,
)
from .stack_admission import (
    AdmissionDecision as AdmissionDecision,
)
from .stack_admission import (
    AllocationFrequency as AllocationFrequency,
)
from .stack_admission import (
    CacheComponentRole as CacheComponentRole,
)
from .stack_admission import (
    CachePlaneKind as CachePlaneKind,
)
from .stack_admission import (
    CacheScope as CacheScope,
)
from .stack_admission import (
    CaptureFallback as CaptureFallback,
)
from .stack_admission import (
    CaptureMode as CaptureMode,
)
from .stack_admission import (
    CaptureUnit as CaptureUnit,
)
from .stack_admission import (
    FiveTupleLedgerEntry as FiveTupleLedgerEntry,
)
from .stack_admission import (
    FrameworkRewriteKind as FrameworkRewriteKind,
)
from .stack_admission import (
    ManifestBindingState as ManifestBindingState,
)
from .stack_admission import (
    MemoryTier as MemoryTier,
)
from .stack_admission import (
    PdConnectorProtocol as PdConnectorProtocol,
)
from .stack_admission import (
    PdReleasePolicy as PdReleasePolicy,
)
from .stack_admission import (
    PdTransferMode as PdTransferMode,
)
from .stack_admission import (
    PdTransportKind as PdTransportKind,
)
from .stack_admission import (
    PdTransportPath as PdTransportPath,
)
from .stack_admission import (
    PreemptionPolicy as PreemptionPolicy,
)
from .stack_admission import (
    RewriteTrack as RewriteTrack,
)
from .stack_admission import (
    SealedFiveTupleLedger as SealedFiveTupleLedger,
)
from .stack_admission import (
    StackOptimizationMode as StackOptimizationMode,
)
from .stack_admission import (
    StackPairs as StackPairs,
)
from .stack_admission import (
    StackTrack as StackTrack,
)
from .stack_admission import (
    StackValue as StackValue,
)
from .stack_admission import (
    TokenOwnershipAxis as TokenOwnershipAxis,
)
from .stack_admission import (
    WorkloadDomain as WorkloadDomain,
)
from .stack_admission import (
    WorkUnitKind as WorkUnitKind,
)
from .stack_admission import (
    WriteTrigger as WriteTrigger,
)
from .stack_admission import (
    compute_model_checkpoint_fingerprint as compute_model_checkpoint_fingerprint,
)
from .stack_admission import (
    evaluate_five_tuple_admission as evaluate_five_tuple_admission,
)
from .stack_admission import (
    freeze_pairs as _freeze_pairs,
)
from .stack_admission import (
    load_five_tuple_ledger as load_five_tuple_ledger,
)
from .stack_admission import (
    req_str as _req_str,
)
from .stack_admission import (
    validate_admission_commitment as validate_admission_commitment,
)
from .stack_cache_abi import (
    align_manager_block_size as align_manager_block_size,
)
from .stack_cache_abi import (
    expand_manager_block_ids as expand_manager_block_ids,
)
from .stack_cache_abi import (
    expand_manager_block_table as expand_manager_block_table,
)
from .stack_cache_abi import (
    resolve_checkpoint_cache_abis as resolve_checkpoint_cache_abis,
)
from .stack_cache_abi import (
    validate_checkpoint_cache_tags as validate_checkpoint_cache_tags,
)
from .stack_cache_abi import (
    validate_index_cache_page_geometry as validate_index_cache_page_geometry,
)
from .stack_capabilities import (
    ManifestBinding as ManifestBinding,
)
from .stack_capabilities import (
    RecipeLoweringBinding as RecipeLoweringBinding,
)
from .stack_capabilities import (
    ResolvedStackOptions as ResolvedStackOptions,
)
from .stack_capabilities import (
    StackCapabilitySpec as StackCapabilitySpec,
)
from .stack_capabilities import (
    StackLoweringPlan as StackLoweringPlan,
)
from .stack_capabilities import (
    StackTrackSpec as StackTrackSpec,
)
from .stack_capabilities import (
    _eval_capability_predicate as _eval_capability_predicate,
)
from .stack_capabilities import (
    compile_selector_lowering_policy as compile_selector_lowering_policy,
)
from .stack_capabilities import (
    eval_capability_predicate as eval_capability_predicate,
)
from .stack_execution import (
    CaptureBucketRule as CaptureBucketRule,
)
from .stack_execution import (
    PiecewiseSplitPoint as PiecewiseSplitPoint,
)
from .stack_execution import (
    PostAcceptCommitSpec as PostAcceptCommitSpec,
)
from .stack_execution import (
    RuntimeCaptureProjection as RuntimeCaptureProjection,
)
from .stack_execution import (
    StarsSubmitPolicy as StarsSubmitPolicy,
)
from .stack_execution import (
    StreamLaneBudget as StreamLaneBudget,
)
from .stack_execution import (
    StreamOverlapPolicy as StreamOverlapPolicy,
)
from .stack_execution import (
    StreamSyncEdge as StreamSyncEdge,
)
from .stack_quant import (
    PreparedWeightSpec as PreparedWeightSpec,
)
from .stack_quant import (
    RuntimeQuantPlan as RuntimeQuantPlan,
)
from .stack_quant import (
    resolve_checkpoint_tensor_abi as resolve_checkpoint_tensor_abi,
)
from .stack_quant import (
    resolve_synthetic_preset_tag as resolve_synthetic_preset_tag,
)
from .stack_scheduling import (
    IterationDecision as IterationDecision,
)
from .stack_scheduling import (
    IterationSchedulerState as IterationSchedulerState,
)
from .stack_scheduling import (
    PdKvTransferSpec as PdKvTransferSpec,
)
from .stack_scheduling import (
    PdLayerTransferEdge as PdLayerTransferEdge,
)
from .stack_scheduling import (
    SchedulerDone as SchedulerDone,
)
from .stack_scheduling import (
    SchedulingContract as SchedulingContract,
)
from .stack_scheduling import (
    WaitForEvent as WaitForEvent,
)

_SECRET_NAME_RE = re.compile(r"(?:^|[_-])(?:token|api[_-]?key|authorization|bearer|password|passwd|secret|credentials?|private[_-]?key)(?:$|[_-])", re.I)
_USER_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/](?:Users|home|root)[\\/][^\s'\";,]+", re.I)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
)


def _launch_secret_key(key: str) -> bool:
    normalized = key.casefold().strip("_-")
    return normalized in {"hf_token", "bearer", "authorization"} or (
        bool(_SECRET_NAME_RE.search(normalized)) and not normalized.endswith(("_tokens", "_token_count"))
    )


def _redact_launch_value(value: StackValue) -> StackValue:
    """Redact private launch metadata before it reaches public receipts."""
    match value:
        case str():
            if value.startswith(("/", "~/", "./", "../")) or re.match(r"^[A-Za-z]:[\\/]", value):
                return "<redacted>"
            return _PRIVATE_IP_RE.sub("<redacted>", _USER_PATH_RE.sub("<redacted>", value))
        case dict() | Mapping():
            return {key: "<redacted>" if _launch_secret_key(key) else project_json(_redact_launch_value(item))
                    for key, item in value.items()}
        case list():
            return [project_json(_redact_launch_value(item)) for item in value]
        case tuple():
            return tuple(freeze_json_pairs(project_json(_redact_launch_value(item))) for item in value)
        case _:
            return value


@dataclass(frozen=True, slots=True)
class LaunchFlag:
    """A public serving argument and its static round-trip disposition."""

    name: str
    values: tuple[str, ...] = ()
    disposition: Literal["preserved", "changed", "parameterized", "unsupported"] = "preserved"
    parameter: str = ""


@dataclass(frozen=True, slots=True)
class LaunchCheckpointEvidence:
    identity: str
    source: Literal["local_inventory", "local_config", "catalog", "unresolved"]
    weight_inventory_verified: bool = False
    content_digest: str = ""
    inventory_diagnostic: str = ""


@dataclass(frozen=True, slots=True)
class _LaunchConfigIngressFields:
    stack_id: str
    source_label: str
    model_ref: str
    checkpoint_hint: str
    parallel: ParallelSpec
    deployment_mode_hint: Slot[str] = EMPTY_SLOT
    runtime_limits: StackPairs = ()
    raw_stack_flags: StackPairs = ()
    field_origins: tuple[tuple[str, str], ...] = ()
    checkpoint: Slot[LaunchCheckpointEvidence] = EMPTY_SLOT
    launch_flags: tuple[LaunchFlag, ...] = ()
    model_parameter: str = ""


@dataclass(frozen=True, slots=True, init=False)
class LaunchConfigIngress(_LaunchConfigIngressFields):
    """Schema-level launch declaration decoded statically from script, YAML, or CLI."""

    def __init__(
        self,
        stack_id: str,
        source_label: str,
        model_ref: str,
        checkpoint_hint: str,
        parallel: ParallelSpec,
        deployment_mode_hint: Slot[str] = EMPTY_SLOT,
        runtime_limits: StackPairs = (),
        raw_stack_flags: StackPairs = (),
        field_origins: tuple[tuple[str, str], ...] = (),
        checkpoint: Slot[LaunchCheckpointEvidence] = EMPTY_SLOT,
        launch_flags: tuple[LaunchFlag, ...] = (),
        model_parameter: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "launch_ingress_stack_id_required")
        source_label = _req_str(source_label, "launch_ingress_source_required")
        if not isinstance(parallel, ParallelSpec):
            raise ModelingError("launch_ingress_parallel_invalid")
        runtime_limits = _freeze_pairs(runtime_limits, "launch_ingress_limits_invalid")
        raw_stack_flags = _freeze_pairs(raw_stack_flags, "launch_ingress_flags_invalid")
        field_origins = tuple((str(k), str(v)) for k, v in field_origins)
        _LaunchConfigIngressFields.__init__(
            self,
            stack_id=stack_id, source_label=source_label, model_ref=model_ref,
            checkpoint_hint=checkpoint_hint, parallel=parallel,
            deployment_mode_hint=deployment_mode_hint, runtime_limits=runtime_limits,
            raw_stack_flags=raw_stack_flags, field_origins=field_origins, checkpoint=checkpoint,
            launch_flags=launch_flags, model_parameter=model_parameter,
        )


@runtime_checkable
class LaunchConfigCodec(Protocol):
    """Optional script/YAML/CLI ingress and egress codec; never imports export/ or compose/."""

    def parse_launch_config(self, source: Path | str) -> LaunchConfigIngress: ...

    def audit_launch_config(
        self,
        ingress: LaunchConfigIngress,
        before_facts: Mapping[str, JsonValue],
        tuned_facts: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]: ...

    def render_launch_config(self, tuned_facts: Mapping[str, JsonValue]) -> str: ...


@dataclass(frozen=True, slots=True)
class _DecodedLaunch:
    """Working inputs for checkpoint lookup. Only ingress is public."""

    ingress: LaunchConfigIngress
    local_model: Slot[Path]
    draft_model: str


@runtime_checkable
class _RecordedLaunchCodec(LaunchConfigCodec, Protocol):
    def read_recorded_launch(
        self, source: Path | str, *, source_label: str = "", private_labels: tuple[str, ...] = (),
    ) -> _DecodedLaunch: ...

    def inspect_checkpoint(self, path: Path, backend: str, *, kv_dtype: str = "") -> LaunchCheckpointEvidence: ...

    def render_recorded_launch(
        self, ingress: LaunchConfigIngress, *, updates: Slot[Mapping[str, tuple[str, ...]]] = EMPTY_SLOT,
        replace_checkpoint: bool = False,
    ) -> tuple[str, tuple[dict[str, str], ...]]: ...

    def bind_recorded_companion(
        self, model: ModelSpec, *, method: Slot[str], draft: str, proposals: int,
        hardware: str, tp: int, kv_dtype: Slot[str],
    ) -> ModelSpec: ...


@runtime_checkable
class RuntimeStackAdapter(Protocol):
    """Authoritative plugin boundary for any inference runtime stack."""

    def capabilities(self) -> StackCapabilitySpec: ...

    def default_checkpoint_for(
        self, canonical_model: str, hardware: Hardware
    ) -> Slot[str]: ...

    def resolve_options(
        self,
        model: ModelSpec,
        hardware: Hardware,
        parallel: ParallelSpec,
        *,
        role: str,
        track: StackTrack,
        requested_options: Mapping[str, JsonValue],
        field_origins: Mapping[str, str],
    ) -> ResolvedStackOptions: ...

    def resolve_quant_instantiation(
        self,
        model: ModelSpec,
        checkpoint: CheckpointQuantMap,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
        *,
        role: str,
        phase: str,
    ) -> RuntimeQuantPlan: ...

    def select_lowering_plan(
        self,
        model: ModelSpec,
        quant_plan: RuntimeQuantPlan,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
    ) -> StackLoweringPlan: ...

    def plan_iteration(
        self,
        model: ModelSpec,
        state: IterationSchedulerState,
        options: ResolvedStackOptions,
        *,
        phase: str,
    ) -> IterationDecision: ...

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]: ...



class _AttachCompanion(Protocol):
    def __call__(self, model: ModelSpec, method: str, *, hw_family: str, tp: int, proposals: int) -> ModelSpec: ...


class _SummarizeCompanion(Protocol):
    def __call__(
        self, model_name: str, *, hw_family: str, tp: int, dp: int, ep: int, pp: int,
        target_kv_dtype: str, proposals: int, max_num_seqs: int,
    ) -> Mapping[str, JsonValue]: ...


class _RecommendConfig(Protocol):
    def __call__(
        self, model_or_key: ModelSpec | str, sku: str, arch: str, *,
        role: Slot[str] = EMPTY_SLOT, model: Slot[ModelSpec] = EMPTY_SLOT,
    ) -> JsonObject: ...


class _CollectivePolicy(Protocol):
    def __call__(
        self, arch: str, *, canonical: str = "", role: Slot[str] = EMPTY_SLOT,
        model: Slot[ModelSpec] = EMPTY_SLOT,
    ) -> Slot[JsonObject]: ...


class _ProjectWeightLayout(Protocol):
    def __call__(self, additional: JsonObject, *, arch: str, model_spec: ModelSpec) -> None: ...


class _ProjectMoeRoute(Protocol):
    def __call__(
        self, runtime_dict: JsonObject, *, arch: str, model_spec: ModelSpec, tp: int,
        strict_level3: bool = False,
    ) -> JsonObject: ...


class _BindRecipeIntents(Protocol):
    def __call__(self, runtime: JsonObject, intents: Mapping[str, JsonValue], *, arch: str) -> None: ...


class _DecodeCaptureRule(Protocol):
    def __call__(
        self, runtime: Mapping[str, JsonValue], mode: CaptureMode, *, decode_requested: bool,
    ) -> CaptureBucketRule: ...


class _MlaPrologSupport(Protocol):
    def supports_mla_prolog_v3(
        self, device_arch: str, weight_quant: str, *, input_size: int, q_rank: int,
        kv_rank: int, rope_dim: int, nope_dim: int,
    ) -> bool: ...


class _MlaPreprocessMode(Protocol):
    def __call__(
        self, plan: LayerPlan, *, hw: str, phase: str, num_tokens: int, pcp: int,
        eff_opts: Mapping[str, JsonValue], sparse: bool, strided: bool, act_dtype: str,
        weight_quant: str, is_w4a8: bool, is_int8_kv: bool, has_kv_scale: bool,
        input_size: int, registry: _MlaPrologSupport,
    ) -> str: ...


class _ValidateIndexBlockSize(Protocol):
    def __call__(
        self, model: ModelSpec, *, kv_block_size: int, explicit_kernel_block_size: Slot[int] = EMPTY_SLOT,
        require_v1_bounds: bool = True,
    ) -> int: ...


@runtime_checkable
class _StackDefaultTrack(Protocol):
    @property
    def default_track(self) -> Slot[StackTrack]: ...


class _ResolveStackAdapter(Protocol):
    def __call__(
        self, requested_stack: Slot[str | Path | Mapping[str, JsonValue]] = EMPTY_SLOT,
        workload_domain: WorkloadDomain = "llm", work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
        hardware_family: Slot[str] = EMPTY_SLOT,
    ) -> RuntimeStackAdapter: ...


class _RuntimeCaptureRule(Protocol):
    def __call__(
        self, runtime: JsonObject, metadata: JsonObject, *, raw_eager: bool,
    ) -> CaptureBucketRule: ...


@dataclass(frozen=True, slots=True)
class SpeculativeCompanionPolicy:
    """Default speculative execution and optional shipping companions."""

    default_proposals: int = 3
    zero_neural_methods: frozenset[str] = frozenset({"ngram", "ngram_gpu"})
    companion_methods: frozenset[str] = frozenset()
    attach_companion: Slot[_AttachCompanion] = EMPTY_SLOT
    summarize: Slot[_SummarizeCompanion] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class StackRuntimePolicy:
    """Optional shipping projections used while composing a neutral case."""

    speculation: SpeculativeCompanionPolicy = SpeculativeCompanionPolicy()
    recommend_config: Slot[_RecommendConfig] = EMPTY_SLOT
    collective_policy: Slot[_CollectivePolicy] = EMPTY_SLOT
    project_weight_layout: Slot[_ProjectWeightLayout] = EMPTY_SLOT
    project_moe_route: Slot[_ProjectMoeRoute] = EMPTY_SLOT
    project_recipe: Slot[Callable[[RecipeLoweringBinding, JsonObject], bool]] = EMPTY_SLOT
    bind_recipe_intents: Slot[_BindRecipeIntents] = EMPTY_SLOT
    decode_capture_rule: Slot[_DecodeCaptureRule] = EMPTY_SLOT
    mla_preprocess_mode: Slot[_MlaPreprocessMode] = EMPTY_SLOT
    index_kernel_block_size: Slot[int] = EMPTY_SLOT
    validate_index_block_size: Slot[_ValidateIndexBlockSize] = EMPTY_SLOT
    reject_dual_batch_overlap: bool = False
    quantized_kv_producer_overrides: bool = False
    profile_kv_pool_startup: bool = False


@dataclass(frozen=True, slots=True)
class StackHooks:
    default_stack_id: str
    get_adapter: Callable[[str], RuntimeStackAdapter | ServingStackAdapter[LaunchConfigIngress]]
    resolve_adapter: _ResolveStackAdapter
    runtime_policy: Callable[[str], StackRuntimePolicy]
    hardware_backend: Callable[[Hardware], str]
    capture_rule: _RuntimeCaptureRule
    normalize_wire: Callable[[Mapping[str, JsonValue]], Mapping[str, JsonValue]]
    normalize_abi_wire: Callable[[Mapping[str, JsonValue]], Mapping[str, JsonValue]]
    encode_abi_wire: Callable[[Mapping[str, JsonValue]], JsonObject]
    source_index: Callable[[], Mapping[str, SourceRef]]
    inspect_vendor_launch: Callable[[str, Slot[str]], Slot[Mapping[str, JsonValue]]]
    supports_dynamic_moe_comm: Callable[[str], bool] = lambda _stack_id: False


STACK_HOOKS = StackHookRegistry(StackHooks)


def stack_runtime_policy(stack_id: str = "") -> StackRuntimePolicy:
    hooks = STACK_HOOKS.get()
    return hooks.runtime_policy(stack_id or hooks.default_stack_id)
