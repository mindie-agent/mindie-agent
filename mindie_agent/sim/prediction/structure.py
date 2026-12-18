# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural input normalization for the mechanism simulator.

[Role] Turn catalog or explicit geometry into the same layer and quant records.
[Invariants] A catalog supplies structure, never latency. Layer count and
  dimensions are calculation inputs. Measured pools and serving floors do not
  participate in admission or in model normalization.
[Timeouts & Locks] Metadata-only parsing; no weights or device contexts.
[Side-Effect Policy] Creates immutable records without modifying caller inputs.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import StrEnum
from typing import Literal, Protocol, TypeVar, get_args

from mindie_agent.contracts.ir.spine import LinearShardingPlan, LinearShardingRole
from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.ir.feature_plan import (
    ArchFamilyCode,
    BindingOriginKind,
    CacheAllocatorKind,
    CapturedExecutionMode,
    ForceEplbMode,
    ForceEplbTransportKind,
    KdaParallelAxisKind,
    MmEncoderTpMode,
    ResolvedMoeComm,
    RuntimeKvPoolStorageKind,
    RuntimeMambaCacheDtype,
    RuntimeMambaCacheMode,
    RuntimeOptimizationMode,
    SpeculativeDraftMode,
    SpScopeKind,
    StageEAdmissionModeKind,
    StageEProvenanceTierKind,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance, ProvenanceRecord
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.schema.common import ModelingError, validate_expert_partition
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    encode_json,
    is_json_object,
    is_wire_null,
    normalize_json_object,
    require_wire_record,
    wire_mapping,
)
from mindie_agent.sim.schema.json_wire import WireFields as WireFields
from mindie_agent.sim.schema.json_wire import finite_wire_number as _number
from mindie_agent.sim.schema.json_wire import named_wire_fields as _named_fields
from mindie_agent.sim.schema.json_wire import strict_wire_integer as _integer
from mindie_agent.sim.schema.json_wire import unpack_wire_slot as _unpack_slot
from mindie_agent.sim.schema.json_wire import wire_flag as _flag
from mindie_agent.sim.schema.json_wire import wire_items as _items
from mindie_agent.sim.schema.json_wire import wire_text as _text
from mindie_agent.sim.schema.model import ModelSpec, SloSpec, WorkloadSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    MediaGridSpec,
    ProfileReplicaAssignmentEntry,
    ProfilerProvenance,
    ProfileStepEntry,
    ProfileStepGeometrySpec,
    ProfileStepSequenceEntry,
    ProviderPackageDeclaration,
    QuantizedAllReduceOverride,
    RecipeBindingOriginEntry,
    RequestMediaGridEntry,
    RequestMediaTokensEntry,
    RuntimeAdmissionPolicy,
    RuntimeEnvironmentDeclaration,
    RuntimeExecutionOverrides,
    RuntimeMediaEngramInput,
    RuntimeShardingOverrides,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    ScopedTpOverride,
    ShippingCollectivePolicy,
    Software,
    SpeculativeAcceptanceSource,
)


class _AssignmentBasis(StrEnum):
    DECLARED_BALANCED = "declared_balanced"


class _AcceptanceSource(StrEnum):
    MEASURED = "measured"
    EXPLICIT = "explicit"


class _TransportMode(StrEnum):
    EP_ALLTOALL = "ep_alltoall"


class _Attention(StrEnum):
    GQA = "gqa"
    PROJECTION_ONLY = "projection_only"


class _Optimization(StrEnum):
    SIMULATION = "simulation"


class _StackTrack(StrEnum):
    EAGER = "eager"
    SHIPPING = "shipping"
    PROPOSED = "proposed"


_EPLB_MODES: tuple[ForceEplbMode, ...] = get_args(ForceEplbMode)
_SP_SCOPES: tuple[SpScopeKind, ...] = get_args(SpScopeKind)
_EPLB_TRANSPORTS: tuple[ForceEplbTransportKind, ...] = get_args(ForceEplbTransportKind)
_KDA_AXES: tuple[KdaParallelAxisKind, ...] = get_args(KdaParallelAxisKind)
_MM_TP_MODES: tuple[MmEncoderTpMode, ...] = get_args(MmEncoderTpMode)
_BINDING_ORIGINS: tuple[BindingOriginKind, ...] = get_args(BindingOriginKind)
_ALLOCATORS: tuple[CacheAllocatorKind, ...] = get_args(CacheAllocatorKind)
_KV_STORAGE: tuple[RuntimeKvPoolStorageKind, ...] = get_args(RuntimeKvPoolStorageKind)
_ARCH_FAMILIES: tuple[ArchFamilyCode, ...] = get_args(ArchFamilyCode)


@dataclass(frozen=True, slots=True)
class StructureLayer:
    """Projection shared by target and speculative layer declarations in a structure graph."""

    attention: str
    architecture: Slot[str]
    ffn: str
    hyper_connections: bool
    residual_block_size: int
    cache_kind: Slot[str]
    compress_ratio: int
    window: int
    indexer: bool
    owns_topk: bool
    index_query_per_layer: bool
    topk_owner_layer_id: Slot[int]

    @classmethod
    def decode(cls, value: JsonValue) -> StructureLayer:
        row = WireFields(wire_mapping(value, "structure_layer_invalid"), "layer_plan")
        return cls(
            row.text("attention"), row.optional("architecture", _text), row.text("ffn"),
            row.flag("hyper_connections"), row.integer("residual_block_size"), row.optional("cache_kind", _text),
            row.integer("compress_ratio"), row.integer("window"), row.flag("indexer"), row.flag("owns_topk"),
            row.flag("index_query_per_layer"), row.optional("topk_owner_layer_id", _integer),
        )

    def project(self) -> dict[str, JsonTree]:
        return {
            "attention_kind": self.attention,
            "attention_architecture": self.architecture.value if self.architecture.present else None,
            "ffn_kind": self.ffn,
            "residual_kind": "mhc" if self.hyper_connections else "attention_residual" if self.residual_block_size else "residual",
            "cache_kind": self.cache_kind.value if self.cache_kind.present else None,
            "compress_ratio": self.compress_ratio, "window": self.window, "indexer": self.indexer,
            "owns_topk": self.owns_topk, "index_query_per_layer": self.index_query_per_layer,
            "topk_owner_layer_id": self.topk_owner_layer_id.value if self.topk_owner_layer_id.present else None,
        }


class _WireField(Protocol):
    @property
    def name(self) -> str: ...


_Record = TypeVar("_Record")


def wire_field_names(kind: type[_Record]) -> frozenset[str]:
    """Inspect only the declared names, never the values or types of a record."""
    if not is_dataclass(kind):
        raise TypeError(f"wire_record_required:{kind.__name__}")
    declarations: tuple[_WireField, ...] = fields(kind)
    return frozenset(item.name for item in declarations)


CASE_SECTIONS = wire_field_names(Case)
_NAMED_CASE_FIELDS = CASE_SECTIONS | {"name"}
_SCOPED_TP_FIELDS = wire_field_names(ScopedTpOverride)
_SHIPPING_COLLECTIVE_FIELDS = wire_field_names(ShippingCollectivePolicy)
_QUANTIZED_ALLREDUCE_FIELDS = wire_field_names(QuantizedAllReduceOverride)
_SHARDING_FIELDS = wire_field_names(RuntimeShardingOverrides)
_BINDING_ORIGIN_FIELDS = wire_field_names(RecipeBindingOriginEntry)
_EXECUTION_FIELDS = wire_field_names(RuntimeExecutionOverrides)
_MEDIA_GRID_FIELDS = wire_field_names(MediaGridSpec)
_MEDIA_GRIDS_FIELDS = wire_field_names(RequestMediaGridEntry)
_MEDIA_TOKENS_FIELDS = wire_field_names(RequestMediaTokensEntry)
_MEDIA_ENGRAM_FIELDS = wire_field_names(RuntimeMediaEngramInput)
_PROFILE_PHASES: tuple[Literal["", "prefill", "decode"], ...] = ("", "prefill", "decode")
_PROFILE_SCOPES: tuple[Literal["", "model", "body"], ...] = ("", "model", "body")
_PROFILE_SEQUENCE_FIELDS = wire_field_names(ProfileStepSequenceEntry) | {"image_grid_thw"}
_PROFILE_STEP_FIELDS = wire_field_names(ProfileStepEntry) | {"replica_assignment_basis"}
_PROVENANCE_FIELDS = wire_field_names(ProfilerProvenance)
_ATTNRES_NATIVE_KIND = "AttnResFwd"
_PARSE_MEMO_LIMIT = 8
_MC2_FUSED_LEVELS: tuple[Literal[0, 1, 2, 3], ...] = (0, 1, 2, 3)
_DEFAULT_SOFTWARE = Software()


def normalize_case(value: Case) -> Case:
    """Normalize a frozen case and reuse the result for the same declaration."""
    if not isinstance(value, Case):
        raise ModelingError("case_normalization_requires_frozen_case")
    return _normalize_case_cached(IdentityKey(value), default_abi_registry())


@_bounded_lru_cache(maxsize=_PARSE_MEMO_LIMIT)
def _normalize_case_cached(value: IdentityKey[Case], registry: ProbedAbiRegistry) -> Case:
    return _normalize_parsed_case(value.value, registry)


_CAPTURE_MODES: tuple[CapturedExecutionMode, ...] = get_args(CapturedExecutionMode)
_OPTIMIZATION_MODES: tuple[RuntimeOptimizationMode, ...] = get_args(RuntimeOptimizationMode)
_ADMISSION_MODES: tuple[StageEAdmissionModeKind, ...] = get_args(StageEAdmissionModeKind)
_PROVENANCE_TIERS: tuple[StageEProvenanceTierKind, ...] = get_args(StageEProvenanceTierKind)
_DRAFT_MODES: tuple[SpeculativeDraftMode, ...] = get_args(SpeculativeDraftMode)
_MAMBA_MODES: tuple[RuntimeMambaCacheMode, ...] = get_args(RuntimeMambaCacheMode)
_MAMBA_DTYPES: tuple[RuntimeMambaCacheDtype, ...] = get_args(RuntimeMambaCacheDtype)
_STACK_FIELDS = wire_field_names(RuntimeStackContext)
_ADMISSION_FIELDS = wire_field_names(RuntimeAdmissionPolicy)
_SPECULATIVE_FIELDS = wire_field_names(RuntimeSpeculativeInput)
_ENVIRONMENT_FIELDS = wire_field_names(RuntimeEnvironmentDeclaration)


_Value = TypeVar("_Value")
_T = TypeVar("_T")
_PARALLEL_AXES = frozenset({
    "dp", "tp", "ep", "pp", "cp", "pcp", "dcp", "external_dp", "tensor_parallel_size",
    "pipeline_parallel_size", "data_parallel_size", "expert_parallel_size", "external_data_parallel_size",
    "prefill_context_parallel_size", "decode_context_parallel_size", "world_size",
})
_PARALLEL_RUNTIME_KEYS = _PARALLEL_AXES | {
    "etp", "rank_table", "linear_sharding", "expert_tp", "expert_dp", "enable_expert_parallel",
}


_RUNTIME_FIELDS = wire_field_names(Software) | _PARALLEL_RUNTIME_KEYS | {
    "metadata", "compilation_config", "kv_cache_dtype", "draft_max_model_len", "sequence_parallel",
    "enable_prefix_caching",
}


def _unpack_fields(raw: JsonObject, kind: type[_T], path: str) -> JsonObject:
    """Accept the named record or its canonical pair encoding, never a mixture."""
    if set(raw) == {"$map"}:
        return _named_fields(raw["$map"], path)
    if "fields" not in raw and "$type" not in raw:
        return raw
    if set(raw) not in ({"fields"}, {"$type", "fields"}):
        raise ModelingError(f"invalid_record_envelope:{path}")
    if "$type" in raw and raw["$type"] != f"{kind.__module__}.{kind.__qualname__}":
        raise ModelingError(f"invalid_record_type:{path}")
    return _named_fields(raw["fields"], path)


def _integers(value: JsonValue, path: str) -> tuple[int, ...]:
    return tuple(_integer(item, path) for item in _items(value, path))


def _strings(value: JsonValue, path: str) -> tuple[str, ...]:
    return tuple(_text(item, path) for item in _items(value, path))


def _parallel_record(raw: JsonObject) -> JsonObject:
    declared = raw.copy()
    for name in ("expert_tp", "expert_dp", "rank_table"):
        if name not in declared:
            continue
        slot = _unpack_slot(declared[name], name)
        if not slot.present:
            del declared[name]
        elif name == "rank_table":
            declared[name] = [list(_integers(group, name)) for group in _items(slot.value, name)]
        else:
            declared[name] = _integer(slot.value, name)
    if "linear_sharding" in declared:
        sharding = _unpack_fields(wire_mapping(declared["linear_sharding"], "invalid_linear_sharding"),
                                  LinearShardingPlan, "linear_sharding")
        if "placements" in sharding:
            row = WireFields(sharding, "linear_sharding")
            row.only(frozenset({"placements"}))
            placements = _pairs(row, "placements", _integer)
            plan = LinearShardingPlan(tuple((LinearShardingRole(key), width) for key, width in placements))
            declared["linear_sharding"] = {key: width for key, width in plan.to_dict().items()}
    return declared


def decode_parallel(raw: JsonObject, *, prefix: str = "parallel") -> ParallelSpec:
    """Validate integer tokens before the schema binds equivalent axis spellings."""
    raw = _parallel_record(_unpack_fields(raw, ParallelSpec, prefix))
    for key in raw.keys() & _PARALLEL_AXES:
        value = raw[key]
        if type(value) is not int or value < 1:
            raise ModelingError(f"{prefix}.{key}_invalid:{raw[key]!r}")
    return ParallelSpec.from_mapping(raw, prefix=prefix)


def decode_runtime_parallel(runtime: JsonObject) -> ParallelSpec:
    """A flat declaration and its nested equivalent must describe the same rank lattice."""
    raw = WireFields(runtime, "runtime").section("parallel")
    if not _PARALLEL_RUNTIME_KEYS.intersection(runtime):
        return decode_parallel(raw, prefix="runtime.parallel")
    raw = _unpack_fields(raw, ParallelSpec, "parallel").copy()
    for key in _PARALLEL_RUNTIME_KEYS & runtime.keys():
        value = runtime[key]
        if key in raw and (type(value) is not type(raw[key]) or value != raw[key]):
            raise ModelingError(f"runtime.parallel.{key}_conflict")
        raw[key] = value
    return decode_parallel(raw, prefix="runtime.parallel")


def _decode_stack_context(raw: JsonObject) -> RuntimeStackContext:
    row = WireFields(_unpack_fields(raw, RuntimeStackContext, "stack_context"), "stack_context")
    row.only(_STACK_FIELDS)
    row.require_absent("feature_track_report", "abi_track_spec")
    if row.field("abi_manifest_bindings", _items, list[JsonValue]()):
        raise ModelingError("unsupported_wire_field:stack_context.abi_manifest_bindings")
    return RuntimeStackContext(
        stack_id=row.text("stack_id"), feature_track=row.text("feature_track"),
        stack_track=row.text("stack_track"), deployment_role=row.text("deployment_role"),
        target_arch=row.text("target_arch"), hardware_sku=row.text("hardware_sku"),
        raw_eager=row.flag("raw_eager"),
        captured_execution_mode=row.choice("captured_execution_mode", _CAPTURE_MODES),
        model_runner_v2=row.optional("model_runner_v2", _flag),
        optimization_mode=row.choice("optimization_mode", _OPTIMIZATION_MODES),
        va_recommended=row.flag("va_recommended"),
        va_recommended_explicit=row.optional("va_recommended_explicit", _flag),
        va_recommended_mtp_proposal_tokens=row.integer("va_recommended_mtp_proposal_tokens"),
        va_profile_present=row.flag("va_profile_present"), va_profile_sp=row.optional("va_profile_sp", _flag),
        va_profile_name=row.text("va_profile_name"), va_profile_hardware_arch=row.text("va_profile_hardware_arch"),
        scenario_declared=row.optional("scenario_declared", _flag),
        language_model_only=row.flag("language_model_only"),
        legacy_service_regime_diagnostics=row.flag("legacy_service_regime_diagnostics"),
        abi_pr_track=row.text("abi_pr_track"),
    )


def _decode_admission(raw: JsonObject) -> RuntimeAdmissionPolicy:
    row = WireFields(_unpack_fields(raw, RuntimeAdmissionPolicy, "admission"), "admission")
    row.only(_ADMISSION_FIELDS)
    return RuntimeAdmissionPolicy(
        stage_e_admission_mode=row.choice("stage_e_admission_mode", _ADMISSION_MODES),
        provenance_tier=row.choice("provenance_tier", _PROVENANCE_TIERS),
        production_prediction=row.flag("production_prediction", True),
        diagnostic_mode=row.flag("diagnostic_mode"),
        diagnostic_gaps=row.field("diagnostic_gaps", _strings, ()),
        model_checkpoint_fingerprint=row.text("model_checkpoint_fingerprint"),
        effective_quant_class=row.text("effective_quant_class"),
    )


def _proposal(value: JsonValue, path: str) -> int | tuple[int, ...]:
    if type(value) is int:
        if value < 0:
            raise ModelingError(f"invalid_draft_proposal_tokens:{path}")
        return value
    values = _integers(value, path)
    if not values or min(values) < 0:
        raise ModelingError(f"invalid_draft_proposal_tokens:{path}")
    return values


def _decode_speculative_input(raw: JsonObject) -> RuntimeSpeculativeInput:
    row = WireFields(_unpack_fields(raw, RuntimeSpeculativeInput, "speculative_input"), "speculative_input")
    row.only(_SPECULATIVE_FIELDS)
    row.require_absent("dspark_overrides", "speculative_contract", "speculative_spec", "speculative_policy")
    draft_mode = row.choice("draft_mode", _DRAFT_MODES)
    count = row.integer("num_speculative_tokens")
    proposal: int | tuple[int, ...] = (
        _proposal(row.data["draft_proposal_tokens"], "speculative_input.draft_proposal_tokens")
        if "draft_proposal_tokens" in row.data else 0
    )
    count_declared = row.flag("num_speculative_tokens_declared", "num_speculative_tokens" in row.data)
    proposal_declared = row.flag("draft_proposal_tokens_declared", "draft_proposal_tokens" in row.data)
    if count_declared and proposal_declared and count != (proposal if isinstance(proposal, int) else max(proposal)):
        raise ModelingError("conflicting_speculative_proposal_tokens")
    return RuntimeSpeculativeInput(
        spec_method=row.text("spec_method", draft_mode), draft_mode=draft_mode,
        num_speculative_tokens=count,
        num_speculative_tokens_declared=count_declared,
        draft_proposal_tokens=proposal,
        draft_proposal_tokens_declared=proposal_declared,
        draft_accept_tokens=row.optional("draft_accept_tokens", _number),
        speculative_draft_tensor_parallel_size=row.integer("speculative_draft_tensor_parallel_size"),
        draft_max_model_len=row.integer("draft_max_model_len"),
        draft_enforce_eager=row.optional("draft_enforce_eager", _flag),
        allow_synthetic_gqa_draft=row.flag("allow_synthetic_gqa_draft"),
        draft_capture_bucket=row.optional("draft_capture_bucket", _integer),
        multi_module_mtp_n_predict=row.integer("multi_module_mtp_n_predict"),
        num_speculative_state_blocks=row.optional("num_speculative_state_blocks", _integer),
        num_prefill_checkpoint_blocks=row.integer("num_prefill_checkpoint_blocks"),
        mamba_cache_mode=row.choice("mamba_cache_mode", _MAMBA_MODES),
        mamba_cache_dtype=row.choice("mamba_cache_dtype", _MAMBA_DTYPES),
        mamba_ssm_cache_dtype=row.choice("mamba_ssm_cache_dtype", _MAMBA_DTYPES),
        record_stride=row.optional("record_stride", _integer),
        speculative_kv_dtype=row.text("speculative_kv_dtype"), draft_model_name=row.text("draft_model_name"),
        draft_model_key=row.text("draft_model_key"), draft_quantization=row.text("draft_quantization"),
        draft_sample_method=row.text("draft_sample_method"), draft_activation_dtype=row.text("draft_activation_dtype"),
        draft_weight_dtype=row.text("draft_weight_dtype"), latent_moe_dspark_c8_mla=row.flag("latent_moe_dspark_c8_mla"),
        mtp_propose_kv_dtype=row.text("mtp_propose_kv_dtype"), mtp_draft_decode_mode=row.text("mtp_draft_decode_mode"),
        wy_cube_speculative_verify=row.flag("wy_cube_speculative_verify"),
        async_recover_ssm_commit=row.flag("async_recover_ssm_commit"),
        recover_ssm_readiness=row.text("recover_ssm_readiness"),
    )


def _moe_comm(value: JsonValue, path: str) -> ResolvedMoeComm:
    row = WireFields(_unpack_fields(wire_mapping(value, path), ResolvedMoeComm, path), path)
    row.only(frozenset({"enable_fused_mc2", "mega_moe_supported"}))
    if "enable_fused_mc2" not in row.data:
        raise ModelingError("missing_enable_fused_mc2")
    level = row.integer("enable_fused_mc2")
    if level >= len(_MC2_FUSED_LEVELS):
        raise ModelingError(f"invalid_enable_fused_mc2:{level}")
    return ResolvedMoeComm(_MC2_FUSED_LEVELS[level], row.flag("mega_moe_supported"))


def _environment(value: JsonValue, path: str) -> RuntimeEnvironmentDeclaration:
    row = WireFields(_unpack_fields(wire_mapping(value, path), RuntimeEnvironmentDeclaration, path), path)
    row.only(_ENVIRONMENT_FIELDS)
    default = _DEFAULT_SOFTWARE.environment_declaration
    packages = row.section("packages")
    package = WireFields(_unpack_fields(packages, ProviderPackageDeclaration, "packages"), "packages")
    package.only(frozenset({"installed_providers", "installed_providers_declared", "provider_evidence"}))
    return replace(
        default,
        expansion_mode=row.text("expansion_mode"),
        stack_expansion_mode=row.text("stack_expansion_mode"),
        cann_version=row.text("cann_version", default.cann_version),
        task_queue_level=row.integer("task_queue_level", default.task_queue_level),
        hccl_buffsize_mib=row.integer("hccl_buffsize_mib", default.hccl_buffsize_mib, minimum=1),
        hccl_buffsize_ep_mib=row.optional("hccl_buffsize_ep_mib", _integer),
        hccl_intra_roce_enable=row.flag("hccl_intra_roce_enable"),
        hccl_intra_pcie_enable=row.flag("hccl_intra_pcie_enable"),
        hccl_algorithms=row.optional("hccl_algorithms", _text),
        allocator_settings=row.text("allocator_settings"),
        packages=ProviderPackageDeclaration(
            installed_providers=package.field("installed_providers", _strings, ()),
            installed_providers_declared=package.flag("installed_providers_declared"),
            provider_evidence=_pairs(package, "provider_evidence", _flag),
        ),
        hccl_algo_overrides=_pairs(row, "hccl_algo_overrides", _text),
        configured_hccl_buffsize_mib=row.optional("configured_hccl_buffsize_mib", _integer),
    )


def _pairs(row: WireFields, name: str, decode: Callable[[JsonValue, str], _T]) -> tuple[tuple[str, _T], ...]:
    pairs: list[tuple[str, _T]] = []
    for item in row.field(name, _items, list[JsonValue]()):
        pair = _items(item, name)
        if len(pair) != 2:
            raise ModelingError(f"invalid_pair:{row.path}.{name}")
        pairs.append((_text(pair[0], name), decode(pair[1], name)))
    return tuple(pairs)


def _record(value: JsonValue, kind: type[_T], path: str) -> WireFields:
    return WireFields(_unpack_fields(wire_mapping(value, f"invalid_{path}"), kind, path), path)


def _profile_sequence(value: JsonValue) -> ProfileStepSequenceEntry:
    row = _record(value, ProfileStepSequenceEntry, "profile_sequence")
    row.only(_PROFILE_SEQUENCE_FIELDS)
    if "image_grid_thw" in row.data:
        grid = _integers(row.data["image_grid_thw"], "profile_sequence.image_grid_thw")
        if len(grid) != 3 or min(grid) < 1:
            raise ModelingError("invalid_profile_image_grid_thw")
    identifier = row.text("request_id")
    if not identifier.strip():
        raise ModelingError("profile_step_sequence_request_id_required")
    return ProfileStepSequenceEntry(
        request_id=identifier,
        prompt_tokens=row.integer("prompt_tokens"), prefix_tokens=row.integer("prefix_tokens"),
        prefix_generation=row.integer("prefix_generation"), prefix_cache_key=row.text("prefix_cache_key"),
        draft_proposal_tokens=row.integer("draft_proposal_tokens"),
        draft_accepted_tokens=row.integer("draft_accepted_tokens"),
        samples=row.optional("samples", _flag), media_encoded=row.flag("media_encoded"),
    )


def _assignments(value: JsonValue, path: str) -> tuple[ProfileReplicaAssignmentEntry, ...]:
    if is_json_object(value) and "$tuple" not in value:
        return tuple(ProfileReplicaAssignmentEntry(key, _integer(rank, path)) for key, rank in value.items())
    entries: list[ProfileReplicaAssignmentEntry] = []
    for item in _items(value, path):
        row = _record(item, ProfileReplicaAssignmentEntry, path)
        row.only(frozenset({"request_id", "replica"}))
        if not row.text("request_id").strip() or "replica" not in row.data:
            raise ModelingError("invalid_profile_replica_assignment")
        entries.append(ProfileReplicaAssignmentEntry(row.text("request_id"), _integer(row.data["replica"], path)))
    return tuple(entries)


def _axis(value: JsonValue, path: str) -> tuple[int, ...]:
    return (value,) if type(value) is int else _integers(value, path)


def _profile_step(value: JsonValue) -> ProfileStepEntry:
    row = _record(value, ProfileStepEntry, "profile_step")
    row.only(_PROFILE_STEP_FIELDS)
    if "replica_assignment_basis" in row.data and row.text("replica_assignment_basis") != _AssignmentBasis.DECLARED_BALANCED.value:
        raise ModelingError("invalid_profile_replica_assignment_basis")
    image_marker = "image_size" in row.data and row.data["image_size"] is True
    size: Slot[tuple[int, ...]] = EMPTY_SLOT if image_marker else row.optional("image_size", _axis)
    declared = row.flag("image_size_declared", image_marker or size.present)
    if size.present and (not declared or not size.value or min(size.value) < 1):
        raise ModelingError("invalid_profile_image_size")
    return ProfileStepEntry(
        step_id=row.text("step_id"), selection_basis=row.text("selection_basis"), scenario=row.text("scenario"),
        phase=row.choice("phase", _PROFILE_PHASES), scope=row.choice("scope", _PROFILE_SCOPES),
        query_tokens=row.field("query_tokens", _axis, ()), context_tokens=row.field("context_tokens", _axis, ()),
        sequences=tuple(_profile_sequence(item) for item in row.field("sequences", _items, list[JsonValue]())),
        replica_assignment=row.field("replica_assignment", _assignments, ()),
        media_tokens_per_sequence=row.optional("media_tokens_per_sequence", _integer),
        image_size_declared=declared, image_size=size, chunk_id=row.integer("chunk_id"),
    )


def _geometry(value: JsonValue, path: str) -> ProfileStepGeometrySpec:
    row = _record(value, ProfileStepGeometrySpec, path)
    if "steps" not in row.data:
        raise ModelingError("profile_step_requires_steps")
    if not row.data.keys() <= {"steps", "multi_step"}:
        raise ModelingError("profile_step_conflicting_step_formats")
    steps = tuple(_profile_step(step) for step in _items(row.data["steps"], path))
    if not steps:
        raise ModelingError("profile_step_requires_nonempty_steps")
    multi = row.flag("multi_step", True)
    if not multi and len(steps) != 1:
        raise ModelingError("profile_step_conflicting_step_formats")
    return ProfileStepGeometrySpec(steps, multi)


def _evidence_records(raw: JsonObject, key: str) -> OpaqueProvenance:
    if key not in raw:
        return EMPTY_PROVENANCE
    row = _record(raw[key], OpaqueProvenance, key)
    if "_entries" in row.data:
        row.only(frozenset({"_entries"}))
        records: list[ProvenanceRecord] = []
        for item in _items(row.data["_entries"], key):
            entry = _record(item, ProvenanceRecord, key)
            if set(entry.data) != {"label", "text"}:
                raise ModelingError(f"invalid_provenance_record:{key}")
            records.append(ProvenanceRecord(entry.text("label"), entry.text("text")))
        return OpaqueProvenance(tuple(records))
    return OpaqueProvenance.from_pairs(tuple(
        (name, value if isinstance(value, str) else encode_json(value)) for name, value in row.data.items()
    ))


def _profiler_provenance(value: JsonValue, path: str) -> ProfilerProvenance:
    row = _record(value, ProfilerProvenance, path)
    raw = row.data
    if not row.flag("no_forward_latency_leakage", True):
        raise ModelingError("profiler_case_forward_latency_leakage")
    geometry = row.optional("profile_step_geometry", _geometry)
    observation = EMPTY_PROVENANCE
    if "profile_step" in raw:
        profile = wire_mapping(raw["profile_step"], "profile_step_requires_step_object")
        if "fields" in profile or "_entries" in profile:
            observation = _evidence_records(raw, "profile_step")
        else:
            step_geometry = (
                _geometry(profile, "profile_step") if "steps" in profile
                else ProfileStepGeometrySpec((_profile_step(profile),))
            )
            if geometry.present and geometry.value != step_geometry:
                raise ModelingError("conflicting_profiler_provenance:profile_step_geometry")
            geometry = Slot.of(step_geometry)
    extra = _evidence_records(raw, "extra").merged(OpaqueProvenance.from_pairs(tuple(
        (key, encode_json(item)) for key, item in raw.items() if key not in _PROVENANCE_FIELDS
    )))
    return ProfilerProvenance(
        source_kind=row.text("source_kind"), schema_version=row.text("schema_version"),
        parser_version=row.text("parser_version"), source_path=row.optional("source_path", _text).text_or(),
        quantization_initialization=row.text("quantization_initialization"),
        profile_step=observation, profile_step_geometry=geometry,
        execution_mode=row.text("execution_mode"), graph_capture_gap=row.text("graph_capture_gap"),
        runtime_origins=_evidence_records(raw, "runtime_origins"),
        observed_profile=_evidence_records(raw, "observed_profile"),
        bridge_summary=_evidence_records(raw, "bridge_summary"),
        capture_model_config=_evidence_records(raw, "capture_model_config"),
        trace_geometry=_evidence_records(raw, "trace_geometry"),
        workload_timing=_evidence_records(raw, "workload_timing"), extra=extra,
    )


def _nonnegative(value: JsonValue, path: str) -> int:
    parsed = _integer(value, path)
    if parsed < 0:
        raise ModelingError(f"nonnegative_integer_required:{path}")
    return parsed


def _group_rows(value: JsonValue, path: str) -> int | str:
    return value if isinstance(value, str) else _nonnegative(value, path)


def _rows(row: WireFields, name: str, decode: Callable[[JsonValue, str], _T]) -> tuple[_T, ...]:
    return tuple(
        decode(item, f"{row.path}.{name}[{idx}]")
        for idx, item in enumerate(row.field(name, _items, list[JsonValue]()))
    )


def _acceptance_source(value: JsonValue, path: str) -> SpeculativeAcceptanceSource:
    if value == _AcceptanceSource.MEASURED.value:
        return "measured"
    if value == _AcceptanceSource.EXPLICIT.value:
        return "explicit"
    raise ModelingError(f"invalid_acceptance_source:{path}")


def _acceptance_table(value: JsonValue, path: str) -> tuple[tuple[int, float], ...]:
    entries: list[tuple[int, float]] = []
    if is_json_object(value) and "$tuple" not in value:
        for key, mean in value.items():
            if not re.fullmatch(r"[1-9][0-9]*", key):
                raise ModelingError(f"invalid_acceptance_length:{path}")
            entries.append((int(key), _number(mean, path)))
    else:
        for item in _items(value, path):
            pair = _items(item, path)
            if len(pair) != 2:
                raise ModelingError(f"invalid_acceptance_pair:{path}")
            entries.append((_integer(pair[0], path), _number(pair[1], path)))
    if any(length < 1 or accepted < 0 for length, accepted in entries):
        raise ModelingError(f"invalid_acceptance_pair:{path}")
    if len({length for length, _ in entries}) != len(entries):
        raise ModelingError(f"duplicate_acceptance_length:{path}")
    return tuple(entries)


def _scoped_tp(value: JsonValue, path: str) -> ScopedTpOverride:
    row = _record(value, ScopedTpOverride, path)
    row.only(_SCOPED_TP_FIELDS)
    return ScopedTpOverride(
        o_proj_tp_size=row.integer("o_proj_tp_size"),
        mlp_tp_size=row.integer("mlp_tp_size"),
        lmhead_tp_size=row.integer("lmhead_tp_size"),
        embed_tp_size=row.integer("embed_tp_size"),
        qkv_iproj_tp_size=row.integer("qkv_iproj_tp_size"),
        g_proj_tp_size=row.integer("g_proj_tp_size"),
        shared_expert_tp_size=row.integer("shared_expert_tp_size"),
    )


def _shipping_collective(value: JsonValue, path: str) -> ShippingCollectivePolicy:
    row = _record(value, ShippingCollectivePolicy, path)
    row.only(_SHIPPING_COLLECTIVE_FIELDS)
    return ShippingCollectivePolicy(
        allreduce_algo=row.text("allreduce_algo"),
        allgather_algo=row.text("allgather_algo"),
        reduce_scatter_algo=row.text("reduce_scatter_algo"),
        alltoall_algo=row.text("alltoall_algo"),
        alltoallv_algo=row.text("alltoallv_algo"),
        transport=row.text("transport"),
    )


def _quantized_allreduce(value: JsonValue, path: str) -> QuantizedAllReduceOverride:
    row = _record(value, QuantizedAllReduceOverride, path)
    row.only(_QUANTIZED_ALLREDUCE_FIELDS)
    return QuantizedAllReduceOverride(
        enabled=row.flag("enabled"),
        dtype=row.text("dtype"),
        scope=row.text("scope"),
        min_numel=row.optional("min_numel", _nonnegative),
    )


def _sharding(value: JsonValue, path: str) -> RuntimeShardingOverrides:
    row = _record(value, RuntimeShardingOverrides, path)
    row.only(_SHARDING_FIELDS)
    return RuntimeShardingOverrides(
        o_proj_tp_size=row.integer("o_proj_tp_size"),
        mlp_tp_size=row.integer("mlp_tp_size"),
        lmhead_tp_size=row.integer("lmhead_tp_size"),
        embed_tp_size=row.integer("embed_tp_size"),
        scoped_tp_config=row.optional("scoped_tp_config", _scoped_tp),
        draft_tp_overrides=row.optional("draft_tp_overrides", _scoped_tp),
        enable_flashcomm1=row.flag("enable_flashcomm1"),
        sp_enabled=row.optional("sp_enabled", _flag),
        sp_scope=row.choice("sp_scope", _SP_SCOPES),
        force_eplb_mode=row.choice("force_eplb_mode", _EPLB_MODES, "off"),
        force_eplb_transport=row.choice("force_eplb_transport", _EPLB_TRANSPORTS),
        enable_ep_alltoall=row.flag("enable_ep_alltoall"),
        ep_ranks_per_node=row.integer("ep_ranks_per_node"),
        engram_dp_shared_memory=row.flag("engram_dp_shared_memory"),
        kda_parallel_axis=row.choice("kda_parallel_axis", _KDA_AXES),
        kda_pcp_head_sharding=row.optional("kda_pcp_head_sharding", _flag),
        all2all_backend=row.text("all2all_backend"),
        moe_comm_mode=row.text("moe_comm_mode"),
        moe_dynamic_comm_enabled=row.optional("moe_dynamic_comm_enabled", _flag),
        moe_dynamic_default_max_seqs=row.integer("moe_dynamic_default_max_seqs"),
        quantized_allreduce=row.optional("quantized_allreduce", _quantized_allreduce),
        shipping_collective_policy=row.optional("shipping_collective_policy", _shipping_collective),
        enable_shared_expert_dp=row.flag("enable_shared_expert_dp"),
        enable_multistream_moe=row.flag("enable_multistream_moe"),
        multistream_overlap_gate=row.flag("multistream_overlap_gate"),
        cp_kv_cache_interleave_size=row.integer("cp_kv_cache_interleave_size"),
        enable_sfa_dcp_sharded_indexer=row.optional("enable_sfa_dcp_sharded_indexer", _flag),
        dcp_q_replicate=row.flag("dcp_q_replicate"),
        universal_dcp_query_gather=row.optional("universal_dcp_query_gather", _flag),
        mm_encoder_tp_mode=row.choice("mm_encoder_tp_mode", _MM_TP_MODES),
        enable_pcp_o_proj_weight_sharding=row.flag("enable_pcp_o_proj_weight_sharding"),
        dcp_sparse_imbalance=row.optional("dcp_sparse_imbalance", _number),
        pcp_w8a8_quantized_allgather=row.flag("pcp_w8a8_quantized_allgather"),
        sfa_dcp_force_tmajor_restore=row.flag("sfa_dcp_force_tmajor_restore"),
        moe_dispatch_quantization=row.text("moe_dispatch_quantization"),
        eplb_peak_to_avg=row.optional("eplb_peak_to_avg", _number),
        ep_overlap_ratio=row.optional("ep_overlap_ratio", _number),
        enable_group_send=row.optional("enable_group_send", _flag),
        shared_expert_layout=row.text("shared_expert_layout"),
        shared_expert_parallel_mode=row.text("shared_expert_parallel_mode"),
        moe_grouped_gemm_rows=row.optional("moe_grouped_gemm_rows", _group_rows),
        moe_mega_moe_supported=row.optional("moe_mega_moe_supported", _flag),
    )


def _binding_origin(value: JsonValue, path: str) -> RecipeBindingOriginEntry:
    row = _record(value, RecipeBindingOriginEntry, path)
    row.only(_BINDING_ORIGIN_FIELDS)
    if not row.text("binding_key").strip():
        raise ModelingError(f"missing_binding_key:{path}")
    return RecipeBindingOriginEntry(
        binding_key=row.text("binding_key"),
        origin=row.choice("origin", _BINDING_ORIGINS),
    )


def _execution(value: JsonValue, path: str) -> RuntimeExecutionOverrides:
    row = _record(value, RuntimeExecutionOverrides, path)
    row.only(_EXECUTION_FIELDS)
    row.require_absent(
        "execution_policy", "operator_selection_summary", "index_cache_page_geometry",
        "lora", "vision_accounting", "pd_pool_summary",
        "startup_memory_profile", "offload", "offload_policy",
        "kv_transfer_config", "sparse_kv_offload_budget", "sparse_kv_offload_base_page_groups",
        "rank_token_owners",
    )
    return RuntimeExecutionOverrides(
        recipe_binding_origins=_rows(row, "recipe_binding_origins", _binding_origin),
        automatic_lowerings=row.field("automatic_lowerings", _strings, ()),
        kv_cache_dtype=row.text("kv_cache_dtype"),
        gbsa_cache_layout=row.text("gbsa_cache_layout"),
        cache_allocator=row.choice("cache_allocator", _ALLOCATORS),
        kv_pool_storage=row.choice("kv_pool_storage", _KV_STORAGE),
        kv_cache_memory_bytes=row.optional("kv_cache_memory_bytes", _nonnegative),
        num_gpu_blocks_override=row.optional("num_gpu_blocks_override", _nonnegative),
        handoff_tpot_ms=row.optional("handoff_tpot_ms", _number),
        enable_prefix_caching=row.optional("enable_prefix_caching", _flag),
        enable_weight_nz=row.optional("enable_weight_nz", _flag),
        enable_shared_expert_nz=row.optional("enable_shared_expert_nz", _flag),
        enable_mlapo=row.optional("enable_mlapo", _flag),
        is_strided_kv_cache=row.flag("is_strided_kv_cache"),
        analytical_implementations=row.field("analytical_implementations", _strings, ()),
        enable_eplb=row.flag("enable_eplb"),
        redundant_experts_per_rank=row.integer("redundant_experts_per_rank"),
        sparse_kv_offload=row.flag("sparse_kv_offload"),
        attnres_shipping_arch=row.choice("attnres_shipping_arch", _ARCH_FAMILIES),
        multistream_dsv4_dsa_overlap=row.optional("multistream_dsv4_dsa_overlap", _flag),
        resource_fusion=row.optional("resource_fusion", _flag),
        fuse_muls_add=row.optional("fuse_muls_add", _flag),
        collective_readiness=row.text("collective_readiness"),
        collective_participant_profile=row.text("collective_participant_profile"),
    )


def _media_grid(value: JsonValue, path: str) -> MediaGridSpec:
    row = _record(value, MediaGridSpec, path)
    row.only(_MEDIA_GRID_FIELDS)
    return MediaGridSpec(
        frames=row.integer("frames", 1, minimum=1),
        height_patches=row.integer("height_patches"),
        width_patches=row.integer("width_patches"),
    )


def _media_grids(value: JsonValue, path: str) -> RequestMediaGridEntry:
    row = _record(value, RequestMediaGridEntry, path)
    row.only(_MEDIA_GRIDS_FIELDS)
    if not row.text("request_id").strip():
        raise ModelingError(f"missing_request_id:{path}")
    return RequestMediaGridEntry(
        request_id=row.text("request_id"),
        grids=_rows(row, "grids", _media_grid),
    )


def _media_tokens(value: JsonValue, path: str) -> RequestMediaTokensEntry:
    row = _record(value, RequestMediaTokensEntry, path)
    row.only(_MEDIA_TOKENS_FIELDS)
    if not row.text("request_id").strip():
        raise ModelingError(f"missing_request_id:{path}")
    return RequestMediaTokensEntry(
        request_id=row.text("request_id"),
        tokens=row.integer("tokens"),
    )


def _media_engram(value: JsonValue, path: str) -> RuntimeMediaEngramInput:
    row = _record(value, RuntimeMediaEngramInput, path)
    row.only(_MEDIA_ENGRAM_FIELDS)
    return RuntimeMediaEngramInput(
        request_media_grids=_rows(row, "request_media_grids", _media_grids),
        request_media_tokens=_rows(row, "request_media_tokens", _media_tokens),
        engram_host_hit_rate=row.optional("engram_host_hit_rate", _number),
        engram_prefetch_overlap=row.optional("engram_prefetch_overlap", _number),
    )


def _runtime_section(
    row: WireFields, name: str, kind: type[_T], aliases: tuple[tuple[str, str], ...],
) -> JsonObject:
    data = _unpack_fields(row.section(name), kind, name).copy()
    for alias, target in aliases:
        if alias not in row.data:
            continue
        value = row.data[alias]
        if target in data:
            nested = _unpack_slot(data[target], f"{name}.{target}")
            if not nested.present or encode_json(nested.value) != encode_json(value):
                raise ModelingError(f"conflicting_runtime_alias:{alias}")
        data[target] = value
    return data


def _runtime_record(raw: JsonObject) -> WireFields:
    """Accept the registered framework's namespaced impl/version only at wire ingress."""
    row = WireFields(_unpack_fields(raw, Software, "runtime"), "runtime")
    unknown = row.data.keys() - _RUNTIME_FIELDS
    if not unknown:
        return row
    if not all(key.endswith(("_impl", "_version")) for key in unknown):
        row.only(_RUNTIME_FIELDS)

    from mindie_agent.sim.ir.stack_protocol import stack_wire_codec
    from mindie_agent.sim.schema.stack_contracts import StackHooks

    hooks = stack_wire_codec()
    if not isinstance(hooks, StackHooks):
        raise ModelingError("runtime_stack_hooks_required")
    # Shipped declarations use the framework part of the framework_backend ID.
    framework, _, _ = hooks.default_stack_id.partition("_")
    aliases = (("stack_impl", f"{framework}_impl"), ("stack_version", f"{framework}_version"))
    row.only(_RUNTIME_FIELDS | {alias for _, alias in aliases})
    normalized = row.data.copy()
    for key, alias in aliases:
        if alias in normalized:
            normalized[key] = row.alias_text(key, alias)
            del normalized[alias]
    return WireFields(normalized, "runtime")


def decode_software(raw: JsonObject) -> Software:
    """Single decoder for a normalized runtime section. Never coerce bad fields to defaults."""
    from mindie_agent.sim.schema.runtime_features import validate_runtime_features

    row = _runtime_record(raw)
    row.require_absent("spine_contract", "engine_feature_essence", "dspark")
    # Archive-only sections never participate in forward runtime policy.
    row.section("metadata")
    row.section("compilation_config")
    defaults = _DEFAULT_SOFTWARE
    speculative = _runtime_section(row, "speculative_input", RuntimeSpeculativeInput, (
        ("draft_max_model_len", "draft_max_model_len"),
    ))
    sharding = _runtime_section(row, "sharding_overrides", RuntimeShardingOverrides, (
        ("sequence_parallel", "sp_enabled"),
    ))
    execution = _runtime_section(row, "execution_overrides", RuntimeExecutionOverrides, (
        ("kv_cache_dtype", "kv_cache_dtype"), ("enable_prefix_caching", "enable_prefix_caching"),
    ))
    acceptance = (
        row.optional("mtp_acceptance_length", _number)
        if "mtp_acceptance_length" in row.data else defaults.mtp_acceptance_length
    )
    utilization = row.number("gpu_memory_utilization", defaults.gpu_memory_utilization)
    if not 0 < utilization <= 1:
        raise ModelingError("memory_utilization_must_be_in_0_1")
    runtime = Software(
        max_num_batched_tokens=row.integer("max_num_batched_tokens", defaults.max_num_batched_tokens, minimum=1),
        max_num_seqs=row.integer("max_num_seqs", defaults.max_num_seqs, minimum=1),
        max_model_len=row.integer("max_model_len", defaults.max_model_len, minimum=1),
        max_num_input_tokens=row.optional("max_num_input_tokens", _integer),
        enable_chunked_prefill=row.flag("enable_chunked_prefill", defaults.enable_chunked_prefill),
        kv_block_size=row.integer("kv_block_size", defaults.kv_block_size, minimum=1),
        kv_block_size_defaulted=row.flag("kv_block_size_defaulted", "kv_block_size" not in row.data),
        gpu_memory_utilization=utilization,
        parallel=decode_runtime_parallel(row.data),
        pp_layer_partition=row.optional("pp_layer_partition", _integers),
        pp_microbatches=row.integer("pp_microbatches", defaults.pp_microbatches, minimum=1),
        async_scheduling=row.flag("async_scheduling"),
        graph_mode=row.text("graph_mode", defaults.graph_mode),
        graph_capture_mode=row.text("graph_capture_mode", defaults.graph_capture_mode),
        enable_torch_compile=row.flag("enable_torch_compile", defaults.enable_torch_compile),
        enable_npugraph_ex=row.flag("enable_npugraph_ex", defaults.enable_npugraph_ex),
        graph_buckets=row.field("graph_buckets", _integers, ()),
        graph_capture_keys=row.field("graph_capture_keys", _integers, ()),
        piecewise_capture_keys=row.field("piecewise_capture_keys", _integers, ()),
        decode_cudagraph_capture_request_sizes=row.field("decode_cudagraph_capture_request_sizes", _integers, ()),
        mixed_mode=row.text("mixed_mode", defaults.mixed_mode),
        splitting_ops=row.optional("splitting_ops", _strings),
        invalid_full_modes=row.flag("invalid_full_modes"),
        ep_alltoall_high_throughput=row.flag("ep_alltoall_high_throughput"),
        multistream_overlap_shared_expert=row.flag("multistream_overlap_shared_expert"),
        moe_recipe=row.text("moe_recipe", defaults.moe_recipe),
        mc2_chunks=row.integer("mc2_chunks", defaults.mc2_chunks, minimum=1),
        mtp_acceptance_length=acceptance,
        acceptance_source=row.optional("acceptance_source", _acceptance_source),
        mtp_acceptance_by_output_tokens=row.field("mtp_acceptance_by_output_tokens", _acceptance_table, ()),
        recover_ssm=row.flag("recover_ssm"),
        engram_cpu_offload=row.flag("engram_cpu_offload"),
        stack_impl=row.text("stack_impl"),
        stack_version=row.text("stack_version"),
        kernel_format=row.text("kernel_format"),
        kernels=row.section("kernels"), submission=row.section("submission"),
        serving_io=row.section("serving_io"), attention_policy=row.section("attention_policy"),
        routing=row.section("routing"), tensor_layouts=row.section("tensor_layouts"),
        final_norm_scope=row.text("final_norm_scope", defaults.final_norm_scope),
        lowering_passes=row.field("lowering_passes", _strings, defaults.lowering_passes),
        memory=row.section("memory"),
        collective_startup_mode=row.text("collective_startup_mode", defaults.collective_startup_mode),
        matrix_compute_policy=row.text("matrix_compute_policy", defaults.matrix_compute_policy),
        prefix_cache_mode=row.text("prefix_cache_mode", defaults.prefix_cache_mode),
        prefix_read_mode=row.text("prefix_read_mode", defaults.prefix_read_mode),
        homogeneous_graph_reuse=row.text("homogeneous_graph_reuse", defaults.homogeneous_graph_reuse),
        resolved_moe_comm=row.optional("resolved_moe_comm", _moe_comm),
        stack_context=_decode_stack_context(row.section("stack_context")),
        admission=_decode_admission(row.section("admission")),
        speculative_input=_decode_speculative_input(speculative),
        sharding_overrides=_sharding(sharding, "sharding_overrides"),
        execution_overrides=_execution(execution, "execution_overrides"),
        media_engram=row.field("media_engram", _media_engram, defaults.media_engram),
        environment=row.optional("environment", _environment),
        profiler_provenance=row.optional("profiler_provenance", _profiler_provenance),
    )
    validate_runtime_features(runtime)
    return runtime


_MODEL_IDENTITIES = ("catalog_key", "model_catalog_key", "preset")


def decode_model(raw: JsonObject) -> ModelSpec:
    """A bare name identifies a catalog entry. Explicit models may carry their own display name."""
    row = WireFields(raw, "model")
    identities = tuple(row.text(key) for key in _MODEL_IDENTITIES if key in raw)
    if identities and (not all(key.strip() for key in identities) or len(set(identities)) != 1):
        raise ModelingError("model_catalog_key_conflict")
    if "name" in raw and raw.keys() <= {*_MODEL_IDENTITIES, "name"}:
        name = row.text("name")
        if not name.strip() or identities and name != identities[0]:
            raise ModelingError("model_identity_conflict")
        return load_model(name)
    return parse_model_spec(raw)


_LENGTH_ALIASES = (("prompt_tokens", "prompt_len"), ("output_tokens", "output_len"))
_REQUEST_ALIASES = (*_LENGTH_ALIASES, ("text_prompt_tokens", "text_tokens"),
                    ("prefix_tokens", "prefix_len"), ("request_id", "id"))


def _check_aliases(row: WireFields, aliases: tuple[tuple[str, str], ...]) -> None:
    for name, alias in aliases:
        if name in row.data and alias in row.data and encode_json(row.data[name]) != encode_json(row.data[alias]):
            raise ModelingError(f"{row.path}.{name}_{alias}_conflict")


def _decode_workload(raw: JsonObject) -> WorkloadSpec:
    row = WireFields(raw, "workload")
    _check_aliases(row, _LENGTH_ALIASES)
    row.flag("synthetic")
    if "requests" in raw:
        for index, item in enumerate(_items(raw["requests"], "workload.requests")):
            request = wire_mapping(item, "workload.request_invalid")
            _check_aliases(WireFields(request, f"workload.requests[{index}]"), _REQUEST_ALIASES)
    else:
        if "num_requests" in raw:
            row.integer("num_requests", minimum=1)
        for key in ("prompt_tokens", "prompt_len", "output_tokens", "output_len", "prefix_tokens"):
            if key in raw:
                _axis(raw[key], f"workload.{key}")
    return WorkloadSpec.from_mapping(raw)


def _decode_case(
    raw: Mapping[str, _Value], *, pure_model: bool,
    section: Callable[[_Value], JsonObject] = normalize_json_object,
) -> Case:
    """Keep typed components intact. Normalize each mutable section exactly once."""
    # Named structural declarations carry a display label outside the causal Case.
    if "name" in raw:
        label = raw["name"]
        if not isinstance(label, str) or not label.strip():
            raise ModelingError("invalid_case_name")
    extra = raw.keys() - _NAMED_CASE_FIELDS
    if extra:
        raise ModelingError(f"unexpected_case_fields:{','.join(sorted(extra))}")
    if "machine" not in raw or "model" not in raw:
        raise ModelingError("case_decoding_requires_typed_case")
    machine = raw["machine"]
    model = raw["model"]
    if not pure_model and "workload" not in raw:
        raise ModelingError("workload.requests_required")
    if pure_model:
        workload_spec = WorkloadSpec._pure_model_sentinel()
    else:
        raw_workload = raw["workload"]
        workload_spec = (
            raw_workload if isinstance(raw_workload, WorkloadSpec) else _decode_workload(section(raw_workload))
        )
    if "runtime" in raw:
        raw_runtime = raw["runtime"]
        runtime_spec = raw_runtime if isinstance(raw_runtime, Software) else decode_software(section(raw_runtime))
    else:
        runtime_spec = Software()
    if "slo" in raw:
        raw_slo = raw["slo"]
        slo_spec = raw_slo if isinstance(raw_slo, SloSpec) else SloSpec.from_mapping(section(raw_slo))
    else:
        slo_spec = SloSpec()
    return Case(
        machine=machine if isinstance(machine, Hardware) else parse_hardware(section(machine)),
        model=(model if isinstance(model, ModelSpec) else load_model(model)
               if isinstance(model, str) else decode_model(section(model))),
        workload=workload_spec,
        runtime=runtime_spec,
        slo=slo_spec,
    )


def decode_case_document(raw: JsonObject) -> Case:
    """Bind an already validated JSON tree without projecting it back through JSON."""
    return _normalize_parsed_case(
        _decode_case(raw, pure_model=False, section=lambda item: wire_mapping(item, "invalid_case_section")),
        default_abi_registry(),
    )


def parse_case(value: Case | Mapping[str, _Value]) -> Case:
    """Only frozen cases are identity-cached. A mutable declaration is always decoded anew."""
    if isinstance(value, Case):
        return normalize_case(value)
    declaration = require_wire_record(value, "case_decoding_requires_typed_case")
    return _normalize_parsed_case(_decode_case(declaration, pure_model=False), default_abi_registry())


def parse_model(value: Case | Mapping[str, JsonValue]) -> Case:
    """Normalize a pure model without fabricating a workload."""
    if isinstance(value, Case):
        case = replace(value, workload=WorkloadSpec._pure_model_sentinel())
    else:
        case = _decode_case(require_wire_record(value, "parse_model_requires_typed_case"), pure_model=True)
    return _normalize_parsed_case(case, default_abi_registry())


@dataclass(frozen=True, slots=True)
class _GdnBindings:
    recurrent_implementation: Slot[str]
    gating_beta_store: Slot[str]


@dataclass(frozen=True, slots=True)
class _StructureBindings:
    pool_key_indexer: bool
    mla_head_padding: bool
    causal_conv_update: bool
    kda_input_projection: bool
    mx_matrix: bool
    sparse_kv_offload: bool
    needs_node_geometry: bool
    gdn: Slot[_GdnBindings]


def _decode_gdn(lowerings: WireFields) -> Slot[_GdnBindings]:
    if "gdn_decode" not in lowerings.data:
        return EMPTY_SLOT
    binding = lowerings.data["gdn_decode"]
    if isinstance(binding, str):
        return EMPTY_SLOT
    declared = WireFields(wire_mapping(binding, "invalid_gdn_decode"), "gdn_decode")
    options = WireFields(declared.section("options"), "gdn_decode.options")
    recurrent = (
        Slot.of(options.text("recurrent_implementation")) if "recurrent_implementation" in options.data else EMPTY_SLOT
    )
    gating: Slot[str] = EMPTY_SLOT
    if "gating_beta_store" in options.data:
        value = options.data["gating_beta_store"]
        if is_wire_null(value) or value == {}:
            store: JsonObject = {"disabled": True}
        else:
            store = wire_mapping(value, "invalid_gdn_gating_beta_store").copy()
            if not WireFields(store, "gating_beta_store").flag("from_hardware"):
                store.pop("bytes_per_element", None)
        gating = Slot.of(encode_json(store, compact=False, sort_keys=True))
    return Slot.of(_GdnBindings(recurrent, gating))


def _decode_bindings(runtime: Software) -> _StructureBindings:
    """Project the kernel declaration once, including for already-bound Python cases."""
    from .binding_provenance import select
    from .implementation_selection import prepared_selection

    kernels = WireFields(runtime.kernels, "kernels")
    lowerings = kernels.section("lowerings")
    transport = WireFields(kernels.section("moe_transport"), "moe_transport")
    relay = transport.text("mode") == _TransportMode.EP_ALLTOALL.value or runtime.sharding_overrides.enable_ep_alltoall
    ranks = transport.integer("ranks_per_node", minimum=1) if "ranks_per_node" in transport.data else 0
    return _StructureBindings(
        pool_key_indexer=prepared_selection(lowerings, "pool_key_indexer") is not None,
        mla_head_padding=prepared_selection(lowerings, "mla_head_padding") is not None,
        causal_conv_update=prepared_selection(lowerings, "causal_conv_update") is not None,
        kda_input_projection=select(lowerings, "kda_input_projection") is not None,
        mx_matrix=prepared_selection(lowerings, "mx_matrix") is not None,
        sparse_kv_offload=select(lowerings, "sparse_kv_offload") is not None,
        needs_node_geometry=relay and ranks == 0 and not runtime.sharding_overrides.ep_ranks_per_node,
        gdn=_decode_gdn(WireFields(lowerings, "lowerings")),
    )


def _partition(model: ModelSpec, runtime: Software) -> tuple[int, ...]:
    if runtime.pp_layer_partition.present:
        return runtime.pp_layer_partition.value
    width, remainder = divmod(model.layers, runtime.parallel.pp)
    return tuple(width + int(stage < remainder) for stage in range(runtime.parallel.pp))


def _arch_family_code(arch: str) -> ArchFamilyCode:
    match arch.strip().upper():
        case "A2":
            return "A2"
        case "A3":
            return "A3"
        case "A5":
            return "A5"
        case _:
            return ""


def _prepare_lowered_case(
    model: ModelSpec, runtime: Software, bindings: _StructureBindings,
) -> tuple[ModelSpec, Software]:
    if not bindings.pool_key_indexer and model.cache_policy.native_keypool_caller.present:
        model = replace(model, cache_policy=replace(model.cache_policy, native_keypool_caller=EMPTY_SLOT))
    if not bindings.mla_head_padding and model.cache_policy.mla_head_padding.present:
        model = replace(model, cache_policy=replace(model.cache_policy, mla_head_padding=EMPTY_SLOT))
    if not bindings.causal_conv_update and model.lowering_hints.causal_conv_update.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, causal_conv_update=EMPTY_SLOT))
    if not bindings.kda_input_projection and model.lowering_hints.kda_input_projection.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, kda_input_projection=EMPTY_SLOT))
    if not bindings.mx_matrix and model.lowering_hints.prepared_mx32_matrix.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, prepared_mx32_matrix=EMPTY_SLOT))
    if not bindings.sparse_kv_offload:
        if model.cache_policy.sparse_kv_offload:
            model = replace(model, cache_policy=replace(model.cache_policy, sparse_kv_offload=False))
        if (
            runtime.execution_overrides.sparse_kv_offload
            or runtime.execution_overrides.sparse_kv_offload_budget.present
        ):
            runtime = replace(
                runtime,
                execution_overrides=replace(
                    runtime.execution_overrides,
                    sparse_kv_offload=False,
                    sparse_kv_offload_budget=EMPTY_SLOT,
                ),
            )
    return model, runtime


def _finalize_parsed_runtime(
    case: Case,
    machine: Hardware,
    runtime: Software,
    bindings: _StructureBindings,
    counts: tuple[int, ...],
    attnres_arch: ArchFamilyCode,
    arch_code: ArchFamilyCode,
) -> Software:
    if case.workload.requests:
        media_pairs = sorted(
            (request.request_id, request.media_tokens)
            for request in case.workload.requests
            if request.media_tokens and not request.media_encoded
        )
        new_media_engram = replace(
            runtime.media_engram,
            request_media_tokens=tuple(
                RequestMediaTokensEntry(request_id=request_id, tokens=tokens)
                for request_id, tokens in media_pairs
            ),
        )
    else:
        new_media_engram = runtime.media_engram
    new_sharding = runtime.sharding_overrides
    if bindings.needs_node_geometry:
        new_sharding = replace(new_sharding, ep_ranks_per_node=machine.ranks_per_node)
    new_exec = replace(runtime.execution_overrides, attnres_shipping_arch=attnres_arch)
    new_stack_context = (
        replace(runtime.stack_context, target_arch=arch_code)
        if arch_code else runtime.stack_context
    )
    return replace(
        runtime,
        pp_layer_partition=Slot.of(counts),
        stack_context=new_stack_context,
        sharding_overrides=new_sharding,
        execution_overrides=new_exec,
        media_engram=new_media_engram,
    )


def _normalize_parsed_case(case: Case, registry: ProbedAbiRegistry) -> Case:
    model = normalize_model(case.model)
    # Every declared model acquires its explicit native auxiliary plans here,
    # once, before geometry, residency or execution can consume them.  Adapters
    # that already declared plans keep them; an undeclared auxiliary still
    # raises ``draft_explicit_layer_plans_required`` at the geometry entry.
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans
    model = declare_native_auxiliary_plans(model)
    bindings = _decode_bindings(case.runtime)
    model, runtime = _prepare_lowered_case(model, case.runtime, bindings)
    for index, layer in enumerate(model.layer_plans):
        if layer.index != index:
            raise ModelingError("layer_indices_must_be_contiguous")
        for owner in (layer.kv_owner_layer_id, layer.index_k_owner_layer_id,
                      layer.topk_owner_layer_id, layer.candidate_source_layer_id):
            if owner > index:
                raise ModelingError(f"layer_owner_must_precede_consumer:{index}:{owner}")
    p = runtime.parallel
    counts = _partition(model, runtime)
    validate_expert_partition(model, p.ep)
    validate_parallel(p, model, layer_partition=Slot.of(counts))
    stages = tuple(stage for stage, count in enumerate(counts) for _ in range(count))
    if any(layer.attention in {_Attention.GQA.value, _Attention.PROJECTION_ONLY.value}
           and 0 <= layer.kv_owner_layer_id < layer.index
           and stages[layer.kv_owner_layer_id] != stages[layer.index]
           for layer in model.layer_plans):
        gaps = tuple(sorted({
            *model.coverage.unmodeled_features,
            "cross_pp_shared_kv_receive_residency_and_copy_endpoints",
        }))
        degraded = tuple(sorted({
            *model.coverage.degraded_submodules,
            "cross_pp_shared_kv:transport_only_proxy",
        }))
        new_coverage = replace(
            model.coverage,
            status="partial",
            unmodeled_features=gaps,
            degraded_submodules=degraded,
        )
        model = replace(model, coverage=new_coverage)
    case.machine.validate_placement(p)
    if p.linear_sharding.placements:
        from .sharding.local_tp import validate_local_projection_tp
        validate_local_projection_tp(case)
    case.workload.validate_model(model, runtime)
    if model.auxiliary.present and any(
        draft.value.is_synthetic for draft in (model.auxiliary.value.mtp, model.auxiliary.value.dspark)
        if draft.present
    ):
        spine_slot = runtime.spine_contract
        if spine_slot.present and (
            spine_slot.value.requested_options.optimization_mode == _Optimization.SIMULATION.value
            or runtime.stack_context.optimization_mode == _Optimization.SIMULATION.value
            or spine_slot.value.stack_track in {_StackTrack.EAGER.value, _StackTrack.SHIPPING.value, _StackTrack.PROPOSED.value}
        ):
            raise ModelingError(
                "simulation_mode_forbids_synthetic_gqa_draft:"
                "actual_deployment_requires_real_speculative_checkpoint"
            )
    arch_text = case.machine.arch_family
    arch_code = _arch_family_code(arch_text)
    attnres_arch: ArchFamilyCode = (
        arch_code
        if (
            arch_code
            and arch_text in registry.archs
            and any(layer.residual_block_size for layer in model.layer_plans)
            and registry.is_shipping_available(_ATTNRES_NATIVE_KIND, arch_text)
        )
        else ""
    )
    qar_slot = runtime.sharding_overrides.quantized_allreduce
    if qar_slot.present and qar_slot.value.enabled:
        qar = qar_slot.value
        qar_cfg: JsonObject = {"enable": True}
        if qar.min_numel.present:
            qar_cfg["min_numel"] = qar.min_numel.value
        from .sharding.context_parallel import validate_quantized_allreduce_runtime

        validate_quantized_allreduce_runtime(
            {"quantized_all_reduce_config": qar_cfg},
            arch=case.machine.arch_family,
            tp=p.tp,
        )
    machine = case.machine
    if bindings.gdn.present:
        gdn = bindings.gdn.value
        assumptions = dict(machine.assumptions)
        assumptions["gdn_decode_selected"] = "1"
        if gdn.recurrent_implementation.present:
            assumptions["gdn_recurrent_implementation"] = gdn.recurrent_implementation.value
        if gdn.gating_beta_store.present:
            assumptions["gdn_gating_beta_store"] = gdn.gating_beta_store.value
        machine = replace(machine, assumptions=tuple(sorted(assumptions.items())))
    final_rt = _finalize_parsed_runtime(case, machine, runtime, bindings, counts, attnres_arch, arch_code)
    return replace(case, machine=machine, model=model, runtime=final_rt)


def stage_map(model: ModelSpec, runtime: Software) -> tuple[int, ...]:
    counts = _partition(model, runtime)
    return tuple(stage for stage, count in enumerate(counts) for _ in range(count))
