# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime-agnostic plugin adapter, cache-state ABI, and live scheduling contracts.

[Role] Define immutable L0 contracts at the boundary between Core ``mindie_sim``
  and pluggable inference-runtime adapters: ``WorkloadDomain``, ``WorkUnitKind``,
  typed per-layer physical ``CachePlaneABI`` / ``CacheStateABI``,
  ``RuntimeQuantPlan``, live scheduling contracts (``CaptureBucketRule``,
  ``PiecewiseSplitPoint``, ``StarsSubmitPolicy``, ``StreamOverlapPolicy``,
  ``PostAcceptCommitSpec``, ``PdKvTransferSpec``, ``SchedulingContract``),
  ``StackLoweringPlan``, ``LaunchConfigCodec``, and ``RuntimeStackAdapter``.
[Invariants] Zero inference-engine implementation names or imports reside here.
  ``RuntimeQuantPlan`` cache fields are strictly typed ``tuple[CacheStateABI, ...]``
  with unique ``producer_key`` ownership. ``plan_iteration`` preserves one-step
  live scheduling semantics returning ``IterationPlan | WaitForEvent | SchedulerDone``.
  ``PostAcceptCommitSpec`` requires strictly advancing published state versions.
[Timeouts & Locks] Immutable metadata validation and deterministic hashing;
  the certification ledger loader reads one local JSON file.
[Side-Effect Policy] Cache verified ledger snapshots by payload content.
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, TypedDict, runtime_checkable

from mindie_agent.contracts.stage_e_admission import (
    ARCHIVED_A2_SKUS,
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_CANONICAL_QUANT_CLASSES,
    STAGE_E_OFFICIAL_TRACK_PINS,
    UNSUPPORTED_EFFECTIVE_QUANT_CLASSES,
    AdmissionCommitment,
    CertificationScope,
    CertificationStatus,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
    is_archived_a2_sku,
    is_supported_effective_quant_class,
    is_valid_nonzero_sha256,
)
from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import CachePlacementRule as CachePlacementRule
from mindie_agent.sim.ir.cache_abi import CachePlaneABI as CachePlaneABI
from mindie_agent.sim.ir.cache_abi import CacheStateABI as CacheStateABI
from mindie_agent.sim.ir.op_enums import parse_deployment_role, parse_execution_phase
from mindie_agent.sim.ir.stack_protocol import ServingStackAdapter, StackHookRegistry
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)

from .checkpoint import (
    CHECKPOINT_ORIGINS,
    CacheQuantRule,
    CheckpointOrigin,
    CheckpointQuantMap,
    TensorQuantRule,
)
from .common import ModelingError, _text, dtype_bytes
from .datapath import SourceRef
from .hardware import Hardware
from .json_codec import FrozenJsonValue, declared_field, freeze_json_pairs
from .json_wire import (
    WireEncoder,
    decode_json_object,
    encode_json,
    is_wire_null,
    normalize_json,
    project_json,
    slot_wire_value,
    wire_array,
    wire_mapping,
)
from .model import LayerPlan, ModelSpec
from .model_types import LayerSequence
from .operators import (
    KERNEL_READINESS_VALUES,
    OWNER_KINDS,
    ActivationQuantMode,
    KernelReadiness,
    OwnerKind,
    TensorPrecisionABI,
)
from .parallel import ParallelSpec, local_kv_heads
from .speculative import SpeculativeSpec
from .workload import IterationPlan

STACK_ADAPTER_PROTOCOL_VERSION = "mindie-sim.stack-adapter/1"
INDEX_KERNEL_BLOCK_ALIGN = 16
INDEX_KERNEL_BLOCK_MAX = 1024
DEFAULT_INDEX_KERNEL_BLOCK_SIZE = 128
_FIVE_TUPLE_LEDGER_SCHEMA = "mindie-sim.five-tuple-ledger/1"
_FIVE_TUPLE_LEDGER_VERSION = 1
_CERTIFICATION_CLEAN_MAX_APE_PCT = 6.0
_CERTIFICATION_OOD_MAX_APE_PCT = 12.0

WorkloadDomain = Literal["llm", "vlm", "diffusion", "custom"]
WORKLOAD_DOMAINS: frozenset[WorkloadDomain] = frozenset({"llm", "vlm", "diffusion", "custom"})

WorkUnitKind = Literal[
    "prefill_decode_step",
    "denoise_timestep",
    "vae_decode",
    "text_encode",
    "vision_encode",
    "custom_step",
]
WORK_UNIT_KINDS: frozenset[WorkUnitKind] = frozenset({
    "prefill_decode_step",
    "denoise_timestep",
    "vae_decode",
    "text_encode",
    "vision_encode",
    "custom_step",
})

StackTrack = Literal["eager", "shipping", "proposed", "target"]
STACK_TRACKS: frozenset[StackTrack] = frozenset({"eager", "shipping", "proposed", "target"})

ManifestBindingState = Literal["merged", "unmerged_pr"]
MANIFEST_BINDING_STATES = frozenset({"merged", "unmerged_pr"})

StackOptimizationMode = Literal["simulation", "modeling"]
STACK_OPTIMIZATION_MODES: frozenset[StackOptimizationMode] = frozenset({"simulation", "modeling"})

SYNTHESIS_READINESS_CLASSES: frozenset[KernelReadiness] = frozenset({"synthesized_target", "tiler_extension"})

RewriteTrack = Literal["config", "framework", "kernel_new", "kernel_tune"]
REWRITE_TRACKS: frozenset[RewriteTrack] = frozenset({"config", "framework", "kernel_new", "kernel_tune"})

FrameworkRewriteKind = Literal[
    "merge_sibling_projections",
    "bind_shipping_op",
    "multistream_overlap",
    "eliminate_graph_break",
]
FRAMEWORK_REWRITE_KINDS: frozenset[FrameworkRewriteKind] = frozenset({
    "merge_sibling_projections",
    "bind_shipping_op",
    "multistream_overlap",
    "eliminate_graph_break",
})

CacheScope = Literal["target", "draft"]
CACHE_SCOPES = frozenset({"target", "draft"})

CacheComponentRole = Literal[
    "kv_k",
    "kv_v",
    "kv_combined",
    "mla_latent",
    "mla_rotary",
    "window_kv",
    "compressed_kv",
    "index_k",
    "index_scale",
    "index_tail",
    "compressor_state",
    "conv_history",
    "recurrent_state",
    "recurrent_checkpoint",
    "replay_record",
    "transient_state",
    "engram_table",
    "ple_conv_state",
]
CACHE_COMPONENT_ROLES = frozenset({
    "kv_k", "kv_v", "kv_combined", "mla_latent", "mla_rotary",
    "window_kv", "compressed_kv", "index_k", "index_scale", "index_tail",
    "compressor_state", "conv_history", "recurrent_state",
    "recurrent_checkpoint", "replay_record", "transient_state",
    "engram_table", "ple_conv_state",
})

CachePlaneKind = Literal["payload", "scale", "offset", "suffix", "padding", "page_table"]
CACHE_PLANE_KINDS = frozenset({"payload", "scale", "offset", "suffix", "padding", "page_table"})

AllocationFrequency = Literal[
    "checkpoint", "layer", "page", "token_group", "token", "request_slot",
]
ALLOCATION_FREQUENCIES = frozenset({
    "checkpoint", "layer", "page", "token_group", "token", "request_slot",
})

WriteTrigger = Literal[
    "load", "page_assign", "page_reassign", "append", "verify", "accepted_commit",
]
WRITE_TRIGGERS = frozenset({
    "load", "page_assign", "page_reassign", "append", "verify", "accepted_commit",
})

MemoryTier = Literal["hbm", "dram", "ssd"]
MEMORY_TIERS = frozenset({"hbm", "dram", "ssd"})

TokenOwnershipAxis = Literal["replicated", "cp_striped", "cp_contiguous", "dcp_head", "none"]
TOKEN_OWNERSHIP_AXES = frozenset({"replicated", "cp_striped", "cp_contiguous", "dcp_head", "none"})

CaptureMode = Literal["none", "piecewise", "full", "decode_only_graph_capture", "full_and_piecewise"]
CAPTURE_MODES: frozenset[CaptureMode] = frozenset({"none", "piecewise", "full", "decode_only_graph_capture", "full_and_piecewise"})
CAPTURE_MODE_TO_RUNTIME: Mapping[CaptureMode, tuple[str, str]] = MappingProxyType({
    "none": ("none", "NONE"),
    "piecewise": ("piecewise", "PIECEWISE"),
    "full": ("full", "FULL"),
    "decode_only_graph_capture": ("full", "DECODE_ONLY_GRAPH_CAPTURE"),
    "full_and_piecewise": ("piecewise", "FULL_AND_PIECEWISE"),
})

_ALL_MANIFEST_PHASES: tuple[()] = ()

_FULL_CAPTURE_PHASES = {
    "decode_only_graph_capture": ("decode",),
    "full_and_piecewise": ("decode",),
}

CaptureUnit = Literal["tokens", "verify_slots", "sequences"]
CAPTURE_UNITS = frozenset({"tokens", "verify_slots", "sequences"})

CaptureFallback = Literal["eager", "piecewise", "reject"]
CAPTURE_FALLBACKS = frozenset({"eager", "piecewise", "reject"})

PdTransferMode = Literal["blocking", "layerwise_overlap"]
PD_TRANSFER_MODES: frozenset[PdTransferMode] = frozenset({"blocking", "layerwise_overlap"})

PdTransportKind = Literal["direct_d2d", "pooled_dram", "pooled_ssd"]
PD_TRANSPORT_KINDS: frozenset[PdTransportKind] = frozenset({"direct_d2d", "pooled_dram", "pooled_ssd"})
PdConnectorProtocol = Literal["v1", "v2"]
PdTransportPath = Literal["ubmem", "roce"]
PdReleasePolicy = Literal["transfer_complete", "ack", "delayed_free"]

PreemptionPolicy = Literal["recompute", "swap", "reject"]
PREEMPTION_POLICIES = frozenset({"recompute", "swap", "reject"})


def _req_str(value: str, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


def _nonneg_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _pos_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _nonneg_float(value: float, code: str) -> float:
    if isinstance(value, bool):
        raise ModelingError(f"{code}:{value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelingError(f"{code}:{value!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ModelingError(f"{code}:{value!r}")
    return num


def _int_tuple(values: Sequence[int], code: str, *, minimum: int = 0) -> tuple[int, ...]:
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
            raise ModelingError(f"{code}:{item!r}")
        out.append(int(item))
    return tuple(out)


StackValue: TypeAlias = "JsonValue | FrozenJsonValue"
StackPairs: TypeAlias = tuple[tuple[str, StackValue], ...]


def _freeze_pairs(raw: StackPairs, code: str) -> StackPairs:
    try:
        return tuple((str(key), freeze_json_pairs(project_json(value))) for key, value in raw)
    except ValueError as exc:
        raise ModelingError(code) from exc


def _sha256_payload(payload: JsonObject) -> str:
    encoded = encode_json(payload, ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FiveTupleLedgerEntry:
    status: CertificationStatus
    family: str
    model_checkpoint_fingerprint: str
    effective_quant_class: str
    hw_sku: str
    stack_pin_and_cann: str
    scope: CertificationScope | None
    pool_entry_id: str
    receipt_signature_sha256: str
    clean_sample_count: int
    clean_max_ape_pct: float
    ood_sample_count: int
    ood_max_ape_pct: float
    clock_basis: str
    metric: str
    lock_reason: str = ""

    def _identity(self) -> tuple[str, str, str, str, str]:
        return self.family, self.model_checkpoint_fingerprint, self.effective_quant_class, self.hw_sku, self.stack_pin_and_cann

    def __post_init__(self) -> None:
        if not isinstance(self.status, CertificationStatus) or not all(part.strip() for part in self._identity()):
            raise ModelingError("five_tuple_ledger_invalid_identity")
        if self.receipt_signature_sha256 and not is_valid_nonzero_sha256(self.receipt_signature_sha256):
            raise ModelingError("five_tuple_ledger_invalid_receipt_signature_sha256")
        if self.scope is not None and not isinstance(self.scope, CertificationScope):
            raise ModelingError("five_tuple_ledger_invalid_scope")
        if self.status == CertificationStatus.LOCKED and not self.lock_reason.strip():
            raise ModelingError("five_tuple_ledger_lock_reason_required")
        if self.status == CertificationStatus.CERTIFIED and not (
            is_supported_effective_quant_class(self.effective_quant_class)
            and not is_archived_a2_sku(self.hw_sku)
            and isinstance(self.scope, CertificationScope)
            and self.pool_entry_id.strip()
            and self.receipt_signature_sha256
            and type(self.clean_sample_count) is int and self.clean_sample_count >= 1
            and not isinstance(self.clean_max_ape_pct, bool)
            and 0 <= self.clean_max_ape_pct <= _CERTIFICATION_CLEAN_MAX_APE_PCT
            and type(self.ood_sample_count) is int and self.ood_sample_count >= 1
            and not isinstance(self.ood_max_ape_pct, bool)
            and 0 <= self.ood_max_ape_pct <= _CERTIFICATION_OOD_MAX_APE_PCT
            and self.clock_basis.strip()
            and self.metric.strip()
        ):
            raise ModelingError("five_tuple_ledger_certification_evidence_invalid")


@dataclass(frozen=True, slots=True)
class SealedFiveTupleLedger:
    schema: str
    ledger_version: int
    ledger_sha256: str
    entries: tuple[FiveTupleLedgerEntry, ...]

    def __post_init__(self) -> None:
        if self.schema != _FIVE_TUPLE_LEDGER_SCHEMA or self.ledger_version != _FIVE_TUPLE_LEDGER_VERSION:
            raise ModelingError("five_tuple_ledger_unsupported_schema")
        if not is_valid_nonzero_sha256(self.ledger_sha256):
            raise ModelingError("five_tuple_ledger_invalid_sha256")
        if len({(entry._identity(), entry.scope) for entry in self.entries}) != len(self.entries):
            raise ModelingError("five_tuple_ledger_duplicate_key")


def _ledger_string(row: JsonObject, key: str) -> str:
    value = row[key]
    if not isinstance(value, str):
        raise ModelingError(f"five_tuple_ledger_expected_string:{key}")
    return value


def _ledger_int(value: JsonValue, key: str) -> int:
    if type(value) is not int:
        raise ModelingError(f"five_tuple_ledger_expected_integer:{key}")
    return value


def _ledger_ape(row: JsonObject, key: str) -> float:
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ModelingError(f"five_tuple_ledger_invalid_ape:{key}")
    return float(value)


def _ledger_bounds(row: JsonObject, key: str) -> tuple[int, int]:
    values = wire_array(row[key], f"five_tuple_ledger_invalid_range:{key}")
    if len(values) != 2:
        raise ModelingError(f"five_tuple_ledger_invalid_range:{key}")
    return _ledger_int(values[0], key), _ledger_int(values[1], key)


def _decode_certification_scope(value: JsonValue) -> CertificationScope | None:
    if is_wire_null(value):
        return None
    row = wire_mapping(value, "five_tuple_ledger_invalid_scope")
    phase = row["phase"]
    match phase:
        case "prefill" | "decode" | "mixed":
            pass
        case _:
            raise ModelingError("five_tuple_ledger_invalid_phase")
    flags = wire_array(row["feature_flags"], "five_tuple_ledger_invalid_feature_flags")
    if not all(isinstance(flag, str) for flag in flags):
        raise ModelingError("five_tuple_ledger_invalid_feature_flags")
    return CertificationScope(
        parallel_topology=_ledger_string(row, "parallel_topology"), phase=phase,
        capture_mode=_ledger_string(row, "capture_mode"),
        feature_flags=tuple(flag for flag in flags if isinstance(flag, str)),
        verified_layers=_ledger_int(row["verified_layers"], "verified_layers"),
        batch_range=_ledger_bounds(row, "batch_range"),
        context_len_range=_ledger_bounds(row, "context_len_range"),
        decode_len_range=_ledger_bounds(row, "decode_len_range"),
        prefill_len_range=_ledger_bounds(row, "prefill_len_range") if "prefill_len_range" in row else (0, 0),
    )


def _decode_five_tuple_entry(value: JsonValue) -> FiveTupleLedgerEntry:
    row = wire_mapping(value, "five_tuple_ledger_invalid_entry")
    return FiveTupleLedgerEntry(
        status=CertificationStatus(_ledger_string(row, "status")),
        family=_ledger_string(row, "family"),
        model_checkpoint_fingerprint=_ledger_string(row, "model_checkpoint_fingerprint"),
        effective_quant_class=_ledger_string(row, "effective_quant_class"),
        hw_sku=_ledger_string(row, "hw_sku"),
        stack_pin_and_cann=_ledger_string(row, "stack_pin_and_cann"),
        scope=_decode_certification_scope(row["scope"]) if "scope" in row else None,
        pool_entry_id=_ledger_string(row, "pool_entry_id"),
        receipt_signature_sha256=_ledger_string(row, "receipt_signature_sha256"),
        clean_sample_count=_ledger_int(row["clean_sample_count"], "clean_sample_count"),
        clean_max_ape_pct=_ledger_ape(row, "clean_max_ape_pct"),
        ood_sample_count=_ledger_int(row["ood_sample_count"], "ood_sample_count"),
        ood_max_ape_pct=_ledger_ape(row, "ood_max_ape_pct"),
        clock_basis=_ledger_string(row, "clock_basis"),
        metric=_ledger_string(row, "metric"),
        lock_reason=_ledger_string(row, "lock_reason") if "lock_reason" in row else "",
    )


def load_five_tuple_ledger(path: Path | None = None) -> SealedFiveTupleLedger:
    """Return the verified ledger snapshot for the current file contents."""
    source = path if path is not None else Path(__file__).parents[1] / "_data/certification/five_tuple_ledger.json"
    try:
        return _load_five_tuple_snapshot(source.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, KeyError, ValueError, OverflowError) as exc:
        raise ModelingError(f"five_tuple_ledger_load_failed:{source}:{exc}") from exc


@_bounded_lru_cache(maxsize=16)
def _load_five_tuple_snapshot(raw: str) -> SealedFiveTupleLedger:
    """Verify an immutable payload snapshot, excluding its digest field from the seal."""
    payload = decode_json_object(raw)
    digest = _ledger_string(payload, "payload_sha256")
    del payload["payload_sha256"]
    if not is_valid_nonzero_sha256(digest) or digest != _sha256_payload(payload):
        raise ModelingError("five_tuple_ledger_seal_mismatch")
    schema = _ledger_string(payload, "schema")
    version = _ledger_int(payload["ledger_version"], "ledger_version")
    rows = wire_array(payload["entries"], "five_tuple_ledger_invalid_entries")
    return SealedFiveTupleLedger(schema, version, digest, tuple(map(_decode_five_tuple_entry, rows)))


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    status: CertificationStatus
    provenance_tier: ProvenanceTier
    admission_mode: SimulationAdmissionMode
    five_tuple_key: FiveTupleKey
    scope_sha256: str
    ledger_sha256: str
    reason: str
    matched_pool_entry_id: str = ""


def _scope_covers(certified: CertificationScope, requested: CertificationScope) -> bool:
    return all(
        certified.contains_workload(
            requested.batch_range[edge], requested.context_len_range[edge], requested.decode_len_range[edge],
            requested.phase, requested.capture_mode, requested.parallel_topology,
            requested.feature_flags, requested.verified_layers, prefill_len=requested.prefill_len_range[edge],
        )
        for edge in (0, 1)
    )


_OFFICIAL_STACK_AND_CANN_PINS = frozenset(
    f"{pin.value}+{version}" for pin, version in STAGE_E_OFFICIAL_TRACK_PINS.items()
)


def evaluate_five_tuple_admission(
    key: FiveTupleKey, *, admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    runtime_stack: str = "", ledger: SealedFiveTupleLedger | None = None,
) -> AdmissionDecision:
    """Evaluate the exact workload identity against the sealed shipping evidence."""
    if not isinstance(admission_mode, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{admission_mode!r}")
    scope_sha256 = key.scope.scope_sha256()
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    locked = CertificationStatus.LOCKED
    if runtime_stack == StackReleasePin.IDEAL_TARGET.value:
        return AdmissionDecision(
            locked, ProvenanceTier.THEORETICAL_UPPER_BOUND, probe, key, scope_sha256,
            ledger.ledger_sha256 if ledger is not None else "", "ideal_target",
        )

    shipping = admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
    if is_archived_a2_sku(key.hw_sku):
        if shipping:
            raise ModelingError(f"legacy_a2_archived_not_certified:{key.family}:{key.hw_sku}")
        return AdmissionDecision(
            CertificationStatus.LEGACY_A2_ARCHIVED, ProvenanceTier.LEGACY_A2_ARCHIVED, probe,
            key, scope_sha256, ledger.ledger_sha256 if ledger is not None else "", "legacy_a2_archived",
        )

    sealed = ledger if ledger is not None else load_five_tuple_ledger()
    reason = "unsupported_effective_quant_class"
    if shipping and key.stack_pin_and_cann not in _OFFICIAL_STACK_AND_CANN_PINS:
        raise ModelingError(f"five_tuple_not_certified:{key.family}:{key.hw_sku}:exact_cann_patch_required")
    if is_supported_effective_quant_class(key.effective_quant_class):
        identity = key.family, key.model_checkpoint_fingerprint, key.effective_quant_class, key.hw_sku, key.stack_pin_and_cann
        reason = "five_tuple_missing"
        for entry in sealed.entries:
            if entry._identity() != identity:
                continue
            if entry.status == CertificationStatus.CERTIFIED and entry.scope is not None:
                if _scope_covers(entry.scope, key.scope):
                    return AdmissionDecision(
                        entry.status, ProvenanceTier.SEALED_SIMULATION if shipping else ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE,
                        admission_mode, key, scope_sha256, sealed.ledger_sha256, "certified_scope_match", entry.pool_entry_id,
                    )
                reason = "scope_not_covered"
            elif reason == "five_tuple_missing" and (entry.scope is None or _scope_covers(entry.scope, key.scope)):
                reason = entry.lock_reason or "five_tuple_locked"
    if shipping:
        raise ModelingError(f"five_tuple_not_certified:{key.family}:{key.hw_sku}:{key.effective_quant_class}:{reason}")
    return AdmissionDecision(
        locked, ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE, probe, key, scope_sha256, sealed.ledger_sha256, reason,
    )


class _AdmissionCommitment(Protocol):
    @property
    def provenance_tier(self) -> ProvenanceTier: ...

    @property
    def admission_mode(self) -> SimulationAdmissionMode: ...

    @property
    def five_tuple_key(self) -> Slot[FiveTupleKey]: ...

    @property
    def scope_sha256(self) -> str: ...

    @property
    def ledger_sha256(self) -> str: ...


def validate_admission_commitment(commitment: _AdmissionCommitment, *, stack_id: str) -> None:
    if commitment.provenance_tier == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    if not commitment.five_tuple_key.present:
        raise ModelingError("stage_e_admission_key_required")
    key = commitment.five_tuple_key.value
    if (stack_id == StackReleasePin.IDEAL_TARGET.value) != (key.stack_pin_and_cann == StackReleasePin.IDEAL_TARGET.value):
        raise ModelingError("stage_e_admission_stack_mismatch")
    ledger = load_five_tuple_ledger()
    if commitment.ledger_sha256 != ledger.ledger_sha256 or commitment.scope_sha256 != key.scope.scope_sha256():
        raise ModelingError("stage_e_admission_seal_mismatch")
    decision = evaluate_five_tuple_admission(key, admission_mode=commitment.admission_mode,
                                             runtime_stack=stack_id, ledger=ledger)
    if (commitment.admission_mode, commitment.provenance_tier) != (decision.admission_mode, decision.provenance_tier):
        raise ModelingError("stage_e_admission_provenance_mismatch")


@_bounded_lru_cache(maxsize=64)
def _checkpoint_layer_sha256(plans: IdentityKey[LayerSequence[LayerPlan]]) -> str:
    return _sha256_payload({"layers": [plan.to_dict() for plan in plans.value]})


def compute_model_checkpoint_fingerprint(model: ModelSpec) -> str:
    """Hash model dimensions and native layer structure independently of the stack pin."""
    schedule = _checkpoint_layer_sha256(IdentityKey(model.layer_plans))
    architecture = declared_field(model.catalog_facts, "model_type")
    if not architecture.present:
        architecture = declared_field(model.metadata, "source_model_type")
    return _sha256_payload({
        "schema": "mindie-sim.model-checkpoint-fingerprint/1",
        "architecture": architecture.value_or(model.attention),
        "attention": model.attention,
        "ffn": model.ffn,
        "num_layers": model.layers,
        "body_layers": model.body_layers,
        "hidden_size": model.hidden_size,
        "num_heads": model.num_heads,
        "num_kv_heads": model.num_kv_heads,
        "head_dim": model.head_dim,
        "intermediate_size": model.intermediate_size,
        "moe_intermediate_size": model.moe_intermediate_size,
        "num_routed_experts": model.num_experts,
        "num_shared_experts": model.num_shared_experts,
        "num_active_experts": model.top_k,
        "vocab_size": model.vocab_size,
        "layer_schedule_sha256": schedule,
    })


@dataclass(frozen=True, slots=True)
class _PreparedWeightSpecFields:
    allocation_id: str
    source_tensors: tuple[str, ...]
    transform: str
    scope: str
    layer_indices: tuple[int, ...]
    local_shape: tuple[int, ...]
    dtype: str
    layout: str
    extra_metadata_bytes: int = 0
    retains_source_tensors: bool = True
    alias_of: str = ""
    lifetime: Literal["persistent", "load_peak_only"] = "persistent"


@dataclass(frozen=True, slots=True, init=False)
class PreparedWeightSpec(_PreparedWeightSpecFields):
    """Runtime-synthesized or post-load repacked weight copy (0 checkpoint bytes, real HBM)."""

    def __init__(
        self,
        allocation_id: str,
        source_tensors: tuple[str, ...],
        transform: str,
        scope: str,
        layer_indices: tuple[int, ...],
        local_shape: tuple[int, ...],
        dtype: str,
        layout: str,
        extra_metadata_bytes: int = 0,
        retains_source_tensors: bool = True,
        alias_of: str = "",
        lifetime: Literal["persistent", "load_peak_only"] = "persistent",
    ) -> None:
        allocation_id = _req_str(allocation_id, "prepared_weight_id_required")
        transform = _req_str(transform, "prepared_weight_transform_required")
        scope = _req_str(scope, "prepared_weight_scope_required")
        dtype = _req_str(dtype, "prepared_weight_dtype_required").lower()
        layout = _req_str(layout, "prepared_weight_layout_required")
        source_tensors = tuple(_req_str(t, "prepared_weight_source_invalid") for t in source_tensors)
        layer_indices = _int_tuple(layer_indices, "prepared_weight_layers_invalid")
        local_shape = _int_tuple(local_shape, "prepared_weight_shape_invalid")
        extra_metadata_bytes = _nonneg_int(extra_metadata_bytes, "prepared_weight_meta_bytes_invalid")
        if lifetime not in {"persistent", "load_peak_only"}:
            raise ModelingError(f"prepared_weight_lifetime_invalid:{lifetime!r}")
        _PreparedWeightSpecFields.__init__(
            self,
            allocation_id=allocation_id, source_tensors=source_tensors, transform=transform, scope=scope,
            layer_indices=layer_indices, local_shape=local_shape, dtype=dtype, layout=layout,
            extra_metadata_bytes=extra_metadata_bytes, retains_source_tensors=retains_source_tensors,
            alias_of=alias_of, lifetime=lifetime,
        )

    def to_dict(self) -> JsonObject:
        return {
            "allocation_id": self.allocation_id,
            "source_tensors": list(self.source_tensors),
            "transform": self.transform,
            "scope": self.scope,
            "layer_indices": list(self.layer_indices),
            "local_shape": list(self.local_shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "extra_metadata_bytes": self.extra_metadata_bytes,
            "retains_source_tensors": self.retains_source_tensors,
            "alias_of": self.alias_of,
            "lifetime": self.lifetime,
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _RuntimeQuantPlanFields:
    checkpoint_digest: str
    stack_id: str
    port_abis: tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...] = ()
    packed_groups: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    kv_cache_abi: tuple[CacheStateABI, ...] = ()
    index_cache_abi: tuple[CacheStateABI, ...] = ()
    recurrent_state_abi: tuple[CacheStateABI, ...] = ()
    prepared_weights: tuple[PreparedWeightSpec, ...] = ()
    dispositions: tuple[tuple[str, str, str], ...] = ()
    provenance: CheckpointOrigin = "verified_checkpoint_descriptor"
    expected_plan_digest: InitVar[str] = ""
    plan_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class RuntimeQuantPlan(_RuntimeQuantPlanFields):
    """Stack-instantiated per-port execution ABI, typed cache ABIs, and prepared weights."""

    def __init__(
        self,
        checkpoint_digest: str,
        stack_id: str,
        port_abis: tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...] = (),
        packed_groups: tuple[tuple[str, tuple[str, ...], str], ...] = (),
        kv_cache_abi: tuple[CacheStateABI, ...] = (),
        index_cache_abi: tuple[CacheStateABI, ...] = (),
        recurrent_state_abi: tuple[CacheStateABI, ...] = (),
        prepared_weights: tuple[PreparedWeightSpec, ...] = (),
        dispositions: tuple[tuple[str, str, str], ...] = (),
        provenance: CheckpointOrigin = "verified_checkpoint_descriptor",
        expected_plan_digest: str = "",
        *,
        plan_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "runtime_quant_plan_stack_id_required")
        if not isinstance(checkpoint_digest, str):
            raise ModelingError("runtime_quant_plan_checkpoint_digest_invalid")
        if provenance not in CHECKPOINT_ORIGINS:
            raise ModelingError(f"runtime_quant_plan_provenance_invalid:{provenance!r}")
        ports: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
        for entry in port_abis:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ModelingError("runtime_quant_plan_port_entry_invalid")
            coord, abi = entry
            if (
                not isinstance(coord, (tuple, list))
                or len(coord) != 3
                or not isinstance(abi, TensorPrecisionABI)
            ):
                raise ModelingError("runtime_quant_plan_port_abi_invalid")
            ports.append(((str(coord[0]), _nonneg_int(coord[1], "port_layer_invalid"), str(coord[2])), abi))
        port_abis = tuple(ports)
        kv_cache_abi = tuple(kv_cache_abi)
        index_cache_abi = tuple(index_cache_abi)
        recurrent_state_abi = tuple(recurrent_state_abi)
        for field_name, items in (
            ("kv_cache_abi", kv_cache_abi),
            ("index_cache_abi", index_cache_abi),
            ("recurrent_state_abi", recurrent_state_abi),
        ):
            if not all(isinstance(item, CacheStateABI) for item in items):
                raise ModelingError(f"runtime_quant_plan_{field_name}_must_be_typed_cache_state_abi")
        seen_owners: set[str] = set()
        for cache_abi in (*kv_cache_abi, *index_cache_abi, *recurrent_state_abi):
            if cache_abi.producer_key in seen_owners:
                raise ModelingError(f"runtime_quant_plan_duplicate_cache_owner:{cache_abi.producer_key}")
            seen_owners.add(cache_abi.producer_key)
        prepared = tuple(prepared_weights)
        if not all(isinstance(item, PreparedWeightSpec) for item in prepared):
            raise ModelingError("runtime_quant_plan_prepared_weights_invalid")
        prepared_weights = prepared
        packed_groups = tuple((str(name), tuple(str(r) for r in roles), str(sig)) for name, roles, sig in packed_groups)
        dispositions = tuple((str(a), str(b), str(c)) for a, b, c in dispositions)
        digest = _sha256_payload({
            "checkpoint_digest": checkpoint_digest,
            "stack_id": stack_id,
            "port_abis": [[list(coord), abi.abi_signature] for coord, abi in port_abis],
            "packed_groups": [[n, list(r), s] for n, r, s in packed_groups],
            "kv_cache_abi": [item.digest() for item in kv_cache_abi],
            "index_cache_abi": [item.digest() for item in index_cache_abi],
            "recurrent_state_abi": [item.digest() for item in recurrent_state_abi],
            "prepared_weights": [item.to_dict() for item in prepared_weights],
            "dispositions": project_json(dispositions),
            "provenance": provenance,
        })
        if expected_plan_digest and expected_plan_digest != digest:
            raise ModelingError("runtime_quant_plan_digest_mismatch")
        plan_digest = digest
        _RuntimeQuantPlanFields.__init__(
            self,
            checkpoint_digest=checkpoint_digest, stack_id=stack_id, port_abis=port_abis,
            packed_groups=packed_groups, kv_cache_abi=kv_cache_abi, index_cache_abi=index_cache_abi,
            recurrent_state_abi=recurrent_state_abi, prepared_weights=prepared_weights,
            dispositions=dispositions, provenance=provenance, plan_digest=plan_digest,
        )

    def all_cache_abis(self) -> tuple[CacheStateABI, ...]:
        return (*self.kv_cache_abi, *self.index_cache_abi, *self.recurrent_state_abi)

    def cache_abi_for(self, producer_key: str) -> LookupResult[CacheStateABI]:
        for abi in self.all_cache_abis():
            if abi.producer_key == producer_key:
                return LookupResult.hit(abi)
        return LookupResult.miss()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "checkpoint_digest": encode(self.checkpoint_digest),
            "stack_id": encode(self.stack_id),
            "port_abis": encode(self.port_abis),
            "packed_groups": encode(self.packed_groups),
            "kv_cache_abi": encode(self.kv_cache_abi),
            "index_cache_abi": encode(self.index_cache_abi),
            "recurrent_state_abi": encode(self.recurrent_state_abi),
            "prepared_weights": encode(self.prepared_weights),
            "dispositions": encode(self.dispositions),
            "provenance": encode(self.provenance),
            "plan_digest": encode(self.plan_digest),
        }


class RuntimeCaptureProjection(TypedDict):
    graph_capture_mode: str
    graph_capture_keys: tuple[int, ...]
    piecewise_capture_keys: tuple[int, ...]
    graph_buckets: tuple[int, ...]
    captured_execution_mode: str
    compilation_config: Slot[JsonObject]


@dataclass(frozen=True, slots=True)
class _CaptureBucketRuleFields:
    mode: CaptureMode
    units: CaptureUnit = "tokens"
    full_keys: tuple[int, ...] = ()
    piecewise_keys: tuple[int, ...] = ()
    verify_stride: int = 1
    max_slots: Slot[int] = EMPTY_SLOT
    allow_mixed: bool = False
    allow_ragged: bool = False
    fallback_mode: CaptureFallback = "eager"
    enforce_eager_scopes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class CaptureBucketRule(_CaptureBucketRuleFields):
    """Non-lossy graph-capture eligibility, bucket sizing, and fallback rule."""

    def __init__(
        self,
        mode: CaptureMode,
        units: CaptureUnit = "tokens",
        full_keys: tuple[int, ...] = (),
        piecewise_keys: tuple[int, ...] = (),
        verify_stride: int = 1,
        max_slots: Slot[int] = EMPTY_SLOT,
        allow_mixed: bool = False,
        allow_ragged: bool = False,
        fallback_mode: CaptureFallback = "eager",
        enforce_eager_scopes: tuple[str, ...] = (),
    ) -> None:
        if mode not in CAPTURE_MODES:
            raise ModelingError(f"capture_bucket_mode_invalid:{mode!r}")
        if units not in CAPTURE_UNITS:
            raise ModelingError(f"capture_bucket_units_invalid:{units!r}")
        if fallback_mode not in CAPTURE_FALLBACKS:
            raise ModelingError(f"capture_bucket_fallback_invalid:{fallback_mode!r}")
        full_keys = tuple(sorted(set(_int_tuple(full_keys, "capture_full_keys_invalid", minimum=1))))
        piecewise_keys = tuple(sorted(set(_int_tuple(piecewise_keys, "capture_piecewise_keys_invalid", minimum=1))))
        verify_stride = _pos_int(verify_stride, "capture_verify_stride_invalid")
        if max_slots.present:
            max_slots = Slot.of(_pos_int(max_slots.value, "capture_max_slots_invalid"))
        enforce_eager_scopes = tuple(str(s).strip() for s in enforce_eager_scopes if str(s).strip())
        _CaptureBucketRuleFields.__init__(
            self,
            mode=mode, units=units, full_keys=full_keys, piecewise_keys=piecewise_keys,
            verify_stride=verify_stride, max_slots=max_slots, allow_mixed=allow_mixed,
            allow_ragged=allow_ragged, fallback_mode=fallback_mode,
            enforce_eager_scopes=enforce_eager_scopes,
        )

    def select_bucket(
        self,
        *,
        phase: str,
        active_tokens: int,
        is_ragged: bool = False,
        is_mixed: bool = False,
        scope: str = "target",
    ) -> tuple[Slot[int], Literal["full", "piecewise", "none"]]:
        """Resolve exact capture bucket and scope without collapsing FULL_AND_PIECEWISE."""
        if self.mode == "none" or scope in self.enforce_eager_scopes:
            return EMPTY_SLOT, "none"
        tokens = _pos_int(active_tokens, "capture_active_tokens_invalid")
        if self.max_slots.present and tokens > self.max_slots.value:
            return self._fallback(tokens, is_mixed=is_mixed)
        full_eligible = self.mode == "full" or phase in _FULL_CAPTURE_PHASES.get(self.mode, ())
        if (is_ragged and not self.allow_ragged) or (is_mixed and not self.allow_mixed):
            full_eligible = False
        if full_eligible:
            bucket = next(
                (k for k in self.full_keys if k >= tokens and k % self.verify_stride == 0),
                None,
            )
            if bucket is not None:
                return Slot.of(bucket), "full"
        if self.mode in {"piecewise", "full_and_piecewise"} and (not is_mixed or self.allow_mixed):
            pw = next((k for k in self.piecewise_keys if k >= tokens), None)
            if pw is not None:
                return Slot.of(pw), "piecewise"
        return self._fallback(tokens, is_mixed=is_mixed)

    def _fallback(
        self, tokens: int, *, is_mixed: bool
    ) -> tuple[Slot[int], Literal["full", "piecewise", "none"]]:
        if self.fallback_mode == "piecewise" and (not is_mixed or self.allow_mixed):
            pw = next((k for k in self.piecewise_keys if k >= tokens), None)
            if pw is not None:
                return Slot.of(pw), "piecewise"
        if self.fallback_mode == "reject":
            raise ModelingError(f"capture_bucket_unavailable:mode={self.mode}:tokens={tokens}")
        return EMPTY_SLOT, "none"

    def project_runtime_capture(
        self,
        *,
        existing_compilation_config: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
        ensure_compilation_config: bool = False,
    ) -> RuntimeCaptureProjection:
        """Project this rule unconditionally onto canonical runtime capture fields.

        Both raw compose synchronization and typed ``PredictionSpine`` preparation
        consume this single projection so ``graph_capture_keys``,
        ``piecewise_capture_keys``, the legacy ``graph_buckets`` alias,
        ``captured_execution_mode``, and ``compilation_config`` remain mutually
        consistent and removed buckets can never be resurrected by parsing or
        ``GraphPolicy.select``.
        """
        graph_capture_mode, captured_execution_mode = CAPTURE_MODE_TO_RUNTIME[self.mode]
        full_keys = (
            self.full_keys
            if self.mode == "full" or self.mode in _FULL_CAPTURE_PHASES
            else ()
        )
        piecewise_keys = (
            self.piecewise_keys
            if (
                self.mode in {"piecewise", "full_and_piecewise"}
                or (self.mode != "none" and self.fallback_mode == "piecewise")
            )
            else ()
        )
        normalized_comp: Slot[JsonObject] = EMPTY_SLOT
        if existing_compilation_config.present or (
            ensure_compilation_config and self.mode != "none"
        ):
            comp = (
                dict(existing_compilation_config.value)
                if existing_compilation_config.present
                else {}
            )
            comp.pop("cudagraph_capture_sizes", None)
            if self.mode == "none":
                comp.pop("cudagraph_mode", None)
            else:
                comp["cudagraph_mode"] = captured_execution_mode
            if comp:
                normalized_comp = Slot.of(comp)
        return {
            "graph_capture_mode": graph_capture_mode,
            "graph_capture_keys": full_keys,
            "piecewise_capture_keys": piecewise_keys,
            "graph_buckets": (),
            "captured_execution_mode": captured_execution_mode,
            "compilation_config": normalized_comp,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "units": encode(self.units),
            "full_keys": encode(self.full_keys),
            "piecewise_keys": encode(self.piecewise_keys),
            "verify_stride": encode(self.verify_stride),
            "max_slots": encode(self.max_slots),
            "allow_mixed": encode(self.allow_mixed),
            "allow_ragged": encode(self.allow_ragged),
            "fallback_mode": encode(self.fallback_mode),
            "enforce_eager_scopes": encode(self.enforce_eager_scopes),
        }


@dataclass(frozen=True, slots=True)
class _PiecewiseSplitPointFields:
    call_or_occurrence_id: str
    scope: str = "target"
    stage: int = 0
    segment_index: int = 0
    reason: str = ""
    selected_key: Slot[int] = EMPTY_SLOT
    physical_rows: int = 0
    active_mask_count: int = 0
    host_launch_id: str = ""
    eager_island: bool = True


@dataclass(frozen=True, slots=True, init=False)
class PiecewiseSplitPoint(_PiecewiseSplitPointFields):
    """Stable occurrence-bound split point dividing captured segments and eager islands."""

    def __init__(
        self,
        call_or_occurrence_id: str,
        scope: str = "target",
        stage: int = 0,
        segment_index: int = 0,
        reason: str = "",
        selected_key: Slot[int] = EMPTY_SLOT,
        physical_rows: int = 0,
        active_mask_count: int = 0,
        host_launch_id: str = "",
        eager_island: bool = True,
    ) -> None:
        call_or_occurrence_id = _req_str(call_or_occurrence_id, "piecewise_split_id_required")
        stage = _nonneg_int(stage, "piecewise_split_stage_invalid")
        segment_index = _nonneg_int(segment_index, "piecewise_split_segment_invalid")
        physical_rows = _nonneg_int(physical_rows, "piecewise_split_rows_invalid")
        active_mask_count = _nonneg_int(active_mask_count, "piecewise_split_mask_invalid")
        if selected_key.present:
            selected_key = Slot.of(_pos_int(selected_key.value, "piecewise_split_key_invalid"))
        _PiecewiseSplitPointFields.__init__(
            self,
            call_or_occurrence_id=call_or_occurrence_id, scope=scope, stage=stage,
            segment_index=segment_index, reason=reason, selected_key=selected_key,
            physical_rows=physical_rows, active_mask_count=active_mask_count,
            host_launch_id=host_launch_id, eager_island=eager_island,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "call_or_occurrence_id": encode(self.call_or_occurrence_id),
            "scope": encode(self.scope),
            "stage": encode(self.stage),
            "segment_index": encode(self.segment_index),
            "reason": encode(self.reason),
            "selected_key": encode(self.selected_key),
            "physical_rows": encode(self.physical_rows),
            "active_mask_count": encode(self.active_mask_count),
            "host_launch_id": encode(self.host_launch_id),
            "eager_island": encode(self.eager_island),
        }


@dataclass(frozen=True, slots=True)
class _StarsSubmitPolicyFields:
    controller_scope: Literal["die", "chip", "node"] = "die"
    die_id: int = 0
    stream_id: str = "main"
    owner_kind: OwnerKind = "aic"
    fifo_lanes: int = 1
    queue_depth: int = 1
    issue_cadence_ns: float = 0.0
    first_issue_cost_ns: float = 0.0
    predecessor_policy: Literal["stream_fifo", "explicit_deps", "barrier"] = "stream_fifo"
    credit_release_on: Literal["kernel_complete", "stage_complete", "replay_complete"] = "kernel_complete"
    replay_mode: Literal["eager", "captured_segment", "full_graph"] = "eager"


@dataclass(frozen=True, slots=True, init=False)
class StarsSubmitPolicy(_StarsSubmitPolicyFields):
    """Per-occurrence STARS descriptor queue and host/replay submission contract."""

    def __init__(
        self,
        controller_scope: Literal["die", "chip", "node"] = "die",
        die_id: int = 0,
        stream_id: str = "main",
        owner_kind: OwnerKind = "aic",
        fifo_lanes: int = 1,
        queue_depth: int = 1,
        issue_cadence_ns: float = 0.0,
        first_issue_cost_ns: float = 0.0,
        predecessor_policy: Literal["stream_fifo", "explicit_deps", "barrier"] = "stream_fifo",
        credit_release_on: Literal["kernel_complete", "stage_complete", "replay_complete"] = "kernel_complete",
        replay_mode: Literal["eager", "captured_segment", "full_graph"] = "eager",
    ) -> None:
        if controller_scope not in {"die", "chip", "node"}:
            raise ModelingError(f"stars_submit_controller_scope_invalid:{controller_scope!r}")
        if owner_kind not in OWNER_KINDS:
            raise ModelingError(f"stars_submit_owner_kind_invalid:{owner_kind!r}")
        if predecessor_policy not in {"stream_fifo", "explicit_deps", "barrier"}:
            raise ModelingError(f"stars_submit_predecessor_policy_invalid:{predecessor_policy!r}")
        if credit_release_on not in {"kernel_complete", "stage_complete", "replay_complete"}:
            raise ModelingError(f"stars_submit_credit_release_invalid:{credit_release_on!r}")
        if replay_mode not in {"eager", "captured_segment", "full_graph"}:
            raise ModelingError(f"stars_submit_replay_mode_invalid:{replay_mode!r}")
        die_id = _nonneg_int(die_id, "stars_submit_die_id_invalid")
        stream_id = _req_str(stream_id, "stars_submit_stream_id_required")
        fifo_lanes = _pos_int(fifo_lanes, "stars_submit_fifo_lanes_invalid")
        queue_depth = _pos_int(queue_depth, "stars_submit_queue_depth_invalid")
        issue_cadence_ns = _nonneg_float(issue_cadence_ns, "stars_submit_cadence_invalid")
        first_issue_cost_ns = _nonneg_float(first_issue_cost_ns, "stars_submit_first_issue_invalid")
        _StarsSubmitPolicyFields.__init__(
            self,
            controller_scope=controller_scope, die_id=die_id, stream_id=stream_id, owner_kind=owner_kind,
            fifo_lanes=fifo_lanes, queue_depth=queue_depth, issue_cadence_ns=issue_cadence_ns,
            first_issue_cost_ns=first_issue_cost_ns, predecessor_policy=predecessor_policy,
            credit_release_on=credit_release_on, replay_mode=replay_mode,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "controller_scope": encode(self.controller_scope),
            "die_id": encode(self.die_id),
            "stream_id": encode(self.stream_id),
            "owner_kind": encode(self.owner_kind),
            "fifo_lanes": encode(self.fifo_lanes),
            "queue_depth": encode(self.queue_depth),
            "issue_cadence_ns": encode(self.issue_cadence_ns),
            "first_issue_cost_ns": encode(self.first_issue_cost_ns),
            "predecessor_policy": encode(self.predecessor_policy),
            "credit_release_on": encode(self.credit_release_on),
            "replay_mode": encode(self.replay_mode),
        }


@dataclass(frozen=True, slots=True)
class _StreamLaneBudgetFields:
    stream_id: str
    die_id: int = 0
    aic_budget: Slot[int] = EMPTY_SLOT
    aiv_budget: Slot[int] = EMPTY_SLOT
    isolation: Literal["disjoint", "shared_cap"] = "disjoint"
    priority: int = 0


@dataclass(frozen=True, slots=True, init=False)
class StreamLaneBudget(_StreamLaneBudgetFields):
    """Per-die stream lane core budget and isolation mode."""

    def __init__(
        self,
        stream_id: str,
        die_id: int = 0,
        aic_budget: Slot[int] = EMPTY_SLOT,
        aiv_budget: Slot[int] = EMPTY_SLOT,
        isolation: Literal["disjoint", "shared_cap"] = "disjoint",
        priority: int = 0,
    ) -> None:
        stream_id = _req_str(stream_id, "stream_lane_id_required")
        die_id = _nonneg_int(die_id, "stream_lane_die_invalid")
        if aic_budget.present:
            aic_budget = Slot.of(_nonneg_int(aic_budget.value, "stream_lane_aic_invalid"))
        if aiv_budget.present:
            aiv_budget = Slot.of(_nonneg_int(aiv_budget.value, "stream_lane_aiv_invalid"))
        if isolation not in {"disjoint", "shared_cap"}:
            raise ModelingError(f"stream_lane_isolation_invalid:{isolation!r}")
        priority = _nonneg_int(priority, "stream_lane_priority_invalid")
        _StreamLaneBudgetFields.__init__(
            self,
            stream_id=stream_id, die_id=die_id, aic_budget=aic_budget, aiv_budget=aiv_budget,
            isolation=isolation, priority=priority,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stream_id": encode(self.stream_id),
            "die_id": encode(self.die_id),
            "aic_budget": encode(self.aic_budget),
            "aiv_budget": encode(self.aiv_budget),
            "isolation": encode(self.isolation),
            "priority": encode(self.priority),
        }


@dataclass(frozen=True, slots=True)
class _StreamSyncEdgeFields:
    event_id: str
    record_stream: str
    record_after: str
    wait_stream: str
    wait_before: tuple[str, ...]


@dataclass(frozen=True, slots=True, init=False)
class StreamSyncEdge(_StreamSyncEdgeFields):
    """Cross-stream event record/wait synchronization edge."""

    def __init__(
        self,
        event_id: str,
        record_stream: str,
        record_after: str,
        wait_stream: str,
        wait_before: tuple[str, ...],
    ) -> None:
        event_id = _req_str(event_id, "stream_sync_event_id_required")
        record_stream = _req_str(record_stream, "stream_sync_record_stream_required")
        record_after = _req_str(record_after, "stream_sync_record_after_required")
        wait_stream = _req_str(wait_stream, "stream_sync_wait_stream_required")
        waits = tuple(_req_str(w, "stream_sync_wait_before_invalid") for w in wait_before)
        if not waits:
            raise ModelingError(f"stream_sync_wait_before_required:{event_id}")
        wait_before = waits
        _StreamSyncEdgeFields.__init__(
            self,
            event_id=event_id, record_stream=record_stream, record_after=record_after,
            wait_stream=wait_stream, wait_before=wait_before,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "event_id": encode(self.event_id),
            "record_stream": encode(self.record_stream),
            "record_after": encode(self.record_after),
            "wait_stream": encode(self.wait_stream),
            "wait_before": encode(self.wait_before),
        }


@dataclass(frozen=True, slots=True)
class _StreamOverlapPolicyFields:
    lanes: tuple[StreamLaneBudget, ...] = ()
    sync_edges: tuple[StreamSyncEdge, ...] = ()
    joins: tuple[tuple[str, tuple[str, ...]], ...] = ()
    service_terminal: str = ""
    enabled_overlaps: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class StreamOverlapPolicy(_StreamOverlapPolicyFields):
    """Per-die stream lanes, sync edges, joins, and service terminal."""

    def __init__(
        self,
        lanes: tuple[StreamLaneBudget, ...] = (),
        sync_edges: tuple[StreamSyncEdge, ...] = (),
        joins: tuple[tuple[str, tuple[str, ...]], ...] = (),
        service_terminal: str = "",
        enabled_overlaps: tuple[str, ...] = (),
    ) -> None:
        lanes = tuple(lanes)
        if not all(isinstance(lane, StreamLaneBudget) for lane in lanes):
            raise ModelingError("stream_overlap_lanes_invalid")
        edges = tuple(sync_edges)
        if not all(isinstance(edge, StreamSyncEdge) for edge in edges):
            raise ModelingError("stream_overlap_edges_invalid")
        sync_edges = edges
        joins = tuple((str(name), tuple(str(dep) for dep in deps)) for name, deps in joins)
        enabled_overlaps = tuple(str(x) for x in enabled_overlaps)
        _StreamOverlapPolicyFields.__init__(
            self,
            lanes=lanes, sync_edges=sync_edges, joins=joins, service_terminal=service_terminal,
            enabled_overlaps=enabled_overlaps,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "lanes": encode(self.lanes),
            "sync_edges": encode(self.sync_edges),
            "joins": encode(self.joins),
            "service_terminal": encode(self.service_terminal),
            "enabled_overlaps": encode(self.enabled_overlaps),
        }


@dataclass(frozen=True, slots=True)
class _PostAcceptCommitSpecFields:
    recurrent_abi_key: str
    request_id: str
    slot_id: int
    accepted_prefix: int
    base_version: int
    published_version: int
    verify_record_ready_event: str
    acceptance_ready_event: str
    base_version_ready_event: str
    publish_event: str
    dependent_consumer_events: tuple[str, ...] = ()
    crosses_checkpoint_boundary: bool = False
    owner_count: int = 1
    batched_kernel_launches: int = 1


@dataclass(frozen=True, slots=True, init=False)
class PostAcceptCommitSpec(_PostAcceptCommitSpecFields):
    """RecoverSSM / recurrent post-accept state commit causal contract."""

    def __init__(
        self,
        recurrent_abi_key: str,
        request_id: str,
        slot_id: int,
        accepted_prefix: int,
        base_version: int,
        published_version: int,
        verify_record_ready_event: str,
        acceptance_ready_event: str,
        base_version_ready_event: str,
        publish_event: str,
        dependent_consumer_events: tuple[str, ...] = (),
        crosses_checkpoint_boundary: bool = False,
        owner_count: int = 1,
        batched_kernel_launches: int = 1,
    ) -> None:
        recurrent_abi_key = _req_str(recurrent_abi_key, "post_accept_abi_key_required")
        request_id = _req_str(request_id, "post_accept_request_id_required")
        slot_id = _nonneg_int(slot_id, "post_accept_slot_invalid")
        accepted_prefix = _nonneg_int(accepted_prefix, "post_accept_prefix_invalid")
        base_ver = _nonneg_int(base_version, "post_accept_base_version_invalid")
        pub_ver = _nonneg_int(published_version, "post_accept_published_version_invalid")
        if pub_ver <= base_ver:
            raise ModelingError(
                f"post_accept_version_must_advance:base={base_ver}:published={pub_ver}"
            )
        base_version = base_ver
        published_version = pub_ver
        verify_record_ready_event = _req_str(verify_record_ready_event, "post_accept_verify_record_ready_event_required")
        acceptance_ready_event = _req_str(acceptance_ready_event, "post_accept_acceptance_ready_event_required")
        base_version_ready_event = _req_str(base_version_ready_event, "post_accept_base_version_ready_event_required")
        publish_event = _req_str(publish_event, "post_accept_publish_event_required")
        dependent_consumer_events = tuple(_req_str(ev, "post_accept_consumer_event_invalid") for ev in dependent_consumer_events)
        owner_count = _pos_int(owner_count, "post_accept_owner_count_invalid")
        batched_kernel_launches = _pos_int(batched_kernel_launches, "post_accept_batched_launches_invalid")
        _PostAcceptCommitSpecFields.__init__(
            self,
            recurrent_abi_key=recurrent_abi_key, request_id=request_id, slot_id=slot_id,
            accepted_prefix=accepted_prefix, base_version=base_version,
            published_version=published_version, verify_record_ready_event=verify_record_ready_event,
            acceptance_ready_event=acceptance_ready_event,
            base_version_ready_event=base_version_ready_event, publish_event=publish_event,
            dependent_consumer_events=dependent_consumer_events,
            crosses_checkpoint_boundary=crosses_checkpoint_boundary, owner_count=owner_count,
            batched_kernel_launches=batched_kernel_launches,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "recurrent_abi_key": self.recurrent_abi_key, "request_id": self.request_id,
            "slot_id": self.slot_id, "accepted_prefix": self.accepted_prefix,
            "base_version": self.base_version, "published_version": self.published_version,
            "verify_record_ready_event": self.verify_record_ready_event,
            "acceptance_ready_event": self.acceptance_ready_event,
            "base_version_ready_event": self.base_version_ready_event, "publish_event": self.publish_event,
            "dependent_consumer_events": encode(self.dependent_consumer_events),
            "crosses_checkpoint_boundary": self.crosses_checkpoint_boundary,
            "owner_count": self.owner_count, "batched_kernel_launches": self.batched_kernel_launches,
        }


@dataclass(frozen=True, slots=True)
class _PdLayerTransferEdgeFields:
    native_layer: int
    source_ready_event: str
    dest_ready_event: str
    source_abi_key: str
    dest_abi_key: str
    byte_range: tuple[int, int] = (0, 0)
    requires_repack: bool = False
    repack_recipe_id: str = ""


@dataclass(frozen=True, slots=True, init=False)
class PdLayerTransferEdge(_PdLayerTransferEdgeFields):
    """One per-layer source-ready -> destination-ready KV/state transfer edge."""

    def __init__(
        self,
        native_layer: int,
        source_ready_event: str,
        dest_ready_event: str,
        source_abi_key: str,
        dest_abi_key: str,
        byte_range: tuple[int, int] = (0, 0),
        requires_repack: bool = False,
        repack_recipe_id: str = "",
    ) -> None:
        native_layer = _nonneg_int(native_layer, "pd_edge_layer_invalid")
        source_ready_event = _req_str(source_ready_event, "pd_edge_source_event_required")
        dest_ready_event = _req_str(dest_ready_event, "pd_edge_dest_event_required")
        source_abi_key = _req_str(source_abi_key, "pd_edge_source_abi_required")
        dest_abi_key = _req_str(dest_abi_key, "pd_edge_dest_abi_required")
        br = _int_tuple(byte_range, "pd_edge_byte_range_invalid")
        if len(br) != 2 or br[1] < br[0]:
            raise ModelingError(f"pd_edge_byte_range_bounds_invalid:{br!r}")
        byte_range = (br[0], br[1])
        if requires_repack and not repack_recipe_id.strip():
            raise ModelingError(f"pd_edge_repack_recipe_required:layer={native_layer}")
        _PdLayerTransferEdgeFields.__init__(
            self,
            native_layer=native_layer, source_ready_event=source_ready_event,
            dest_ready_event=dest_ready_event, source_abi_key=source_abi_key, dest_abi_key=dest_abi_key,
            byte_range=byte_range, requires_repack=requires_repack, repack_recipe_id=repack_recipe_id,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "native_layer": encode(self.native_layer),
            "source_ready_event": encode(self.source_ready_event),
            "dest_ready_event": encode(self.dest_ready_event),
            "source_abi_key": encode(self.source_abi_key),
            "dest_abi_key": encode(self.dest_abi_key),
            "byte_range": encode(self.byte_range),
            "requires_repack": encode(self.requires_repack),
            "repack_recipe_id": encode(self.repack_recipe_id),
        }


@dataclass(frozen=True, slots=True)
class _PdKvTransferSpecFields:
    mode: PdTransferMode
    transport: PdTransportKind = "direct_d2d"
    source_pool_id: str = "prefill"
    dest_pool_id: str = "decode"
    layer_edges: tuple[PdLayerTransferEdge, ...] = ()
    route: str = ""
    receive_credits: int = 1
    conversion_required: bool = False
    conversion_recipe_id: str = ""
    last_reader_event: str = ""
    pooled_tier_policy: StackPairs = ()
    protocol: PdConnectorProtocol | None = None
    transport_path: PdTransportPath | None = None
    release_policy: PdReleasePolicy = "transfer_complete"


@dataclass(frozen=True, slots=True, init=False)
class PdKvTransferSpec(_PdKvTransferSpecFields):
    """Explicit disaggregated KV/state handoff schedule (blocking or layerwise overlap).

    The protocol versions correspond to MooncakeConnectorV1 and MooncakeConnectorV2.
    Stack adapters map their connector names to the canonical version at ingress.
    """

    def __init__(
        self,
        mode: PdTransferMode,
        transport: PdTransportKind = "direct_d2d",
        source_pool_id: str = "prefill",
        dest_pool_id: str = "decode",
        layer_edges: tuple[PdLayerTransferEdge, ...] = (),
        route: str = "",
        receive_credits: int = 1,
        conversion_required: bool = False,
        conversion_recipe_id: str = "",
        last_reader_event: str = "",
        pooled_tier_policy: StackPairs = (),
        *,
        protocol: PdConnectorProtocol | None = None,
        transport_path: PdTransportPath | None = None,
        release_policy: PdReleasePolicy | None = None,
    ) -> None:
        if mode not in PD_TRANSFER_MODES:
            raise ModelingError(f"pd_transfer_mode_invalid:{mode!r}")
        if transport not in PD_TRANSPORT_KINDS:
            raise ModelingError(f"pd_transfer_transport_invalid:{transport!r}")
        if protocol not in (None, "v1", "v2"):
            raise ModelingError(f"pd_transfer_protocol_invalid:{protocol!r}")
        if transport_path not in (None, "ubmem", "roce"):
            raise ModelingError(f"pd_transfer_transport_path_invalid:{transport_path!r}")
        if release_policy is None:
            release_policy = "ack" if protocol is not None else "transfer_complete"
        if (release_policy not in ("transfer_complete", "ack", "delayed_free")
                or (protocol is None) != (release_policy == "transfer_complete")
                or (release_policy == "delayed_free" and protocol != "v1")):
            raise ModelingError(f"pd_transfer_release_policy_invalid:{release_policy!r}")
        source_pool_id = _req_str(source_pool_id, "pd_transfer_source_pool_required")
        dest_pool_id = _req_str(dest_pool_id, "pd_transfer_dest_pool_required")
        edges = tuple(layer_edges)
        if not all(isinstance(edge, PdLayerTransferEdge) for edge in edges):
            raise ModelingError("pd_transfer_layer_edges_invalid")
        layer_edges = edges
        receive_credits = _pos_int(receive_credits, "pd_transfer_receive_credits_invalid")
        if conversion_required and not conversion_recipe_id.strip():
            raise ModelingError("pd_transfer_conversion_recipe_required")
        pooled_tier_policy = _freeze_pairs(pooled_tier_policy, "pd_transfer_pooled_policy_invalid")
        _PdKvTransferSpecFields.__init__(
            self,
            mode=mode, transport=transport, source_pool_id=source_pool_id, dest_pool_id=dest_pool_id,
            layer_edges=layer_edges, route=route, receive_credits=receive_credits,
            conversion_required=conversion_required, conversion_recipe_id=conversion_recipe_id,
            last_reader_event=last_reader_event, pooled_tier_policy=pooled_tier_policy,
            protocol=protocol, transport_path=transport_path, release_policy=release_policy,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "transport": encode(self.transport),
            "source_pool_id": encode(self.source_pool_id),
            "dest_pool_id": encode(self.dest_pool_id),
            "layer_edges": encode(self.layer_edges),
            "route": encode(self.route),
            "receive_credits": encode(self.receive_credits),
            "conversion_required": encode(self.conversion_required),
            "conversion_recipe_id": encode(self.conversion_recipe_id),
            "last_reader_event": encode(self.last_reader_event),
            "pooled_tier_policy": encode(self.pooled_tier_policy),
            **({"protocol": encode(self.protocol), "release_policy": encode(self.release_policy)}
               if self.protocol is not None else {}),
            **({"transport_path": encode(self.transport_path)} if self.transport_path is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class _SchedulingContractFields:
    capture_bucket_rule: Slot[CaptureBucketRule] = EMPTY_SLOT
    piecewise_split_points: tuple[PiecewiseSplitPoint, ...] = ()
    stars_submit_policy: tuple[StarsSubmitPolicy, ...] = ()
    stream_overlap_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT
    post_accept_commits: tuple[PostAcceptCommitSpec, ...] = ()
    pd_kv_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT
    chunked_prefill_enabled: bool = True
    preemption_policy: PreemptionPolicy = "recompute"
    async_scheduling: bool = False
    speculative_proposal_count: int = 0
    draft_invocation_count: int = 0


@dataclass(frozen=True, slots=True, init=False)
class SchedulingContract(_SchedulingContractFields):
    """Bundled capture, split-point, STARS, stream, RecoverSSM, and PD transfer policy."""

    def __init__(
        self,
        capture_bucket_rule: Slot[CaptureBucketRule] = EMPTY_SLOT,
        piecewise_split_points: tuple[PiecewiseSplitPoint, ...] = (),
        stars_submit_policy: tuple[StarsSubmitPolicy, ...] = (),
        stream_overlap_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT,
        post_accept_commits: tuple[PostAcceptCommitSpec, ...] = (),
        pd_kv_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT,
        chunked_prefill_enabled: bool = True,
        preemption_policy: PreemptionPolicy = "recompute",
        async_scheduling: bool = False,
        speculative_proposal_count: int = 0,
        draft_invocation_count: int = 0,
    ) -> None:
        if capture_bucket_rule.present and not isinstance(capture_bucket_rule.value, CaptureBucketRule):
            raise ModelingError("scheduling_contract_capture_rule_invalid")
        splits = tuple(piecewise_split_points)
        if not all(isinstance(sp, PiecewiseSplitPoint) for sp in splits):
            raise ModelingError("scheduling_contract_split_points_invalid")
        stars = tuple(stars_submit_policy)
        if not all(isinstance(st, StarsSubmitPolicy) for st in stars):
            raise ModelingError("scheduling_contract_stars_policy_invalid")
        if stream_overlap_policy.present and not isinstance(
            stream_overlap_policy.value, StreamOverlapPolicy
        ):
            raise ModelingError("scheduling_contract_stream_policy_invalid")
        commits = tuple(post_accept_commits)
        if not all(isinstance(cm, PostAcceptCommitSpec) for cm in commits):
            raise ModelingError("scheduling_contract_post_accept_commits_invalid")
        if pd_kv_transfer.present and not isinstance(pd_kv_transfer.value, PdKvTransferSpec):
            raise ModelingError("scheduling_contract_pd_transfer_invalid")
        if preemption_policy not in PREEMPTION_POLICIES:
            raise ModelingError(f"scheduling_contract_preemption_invalid:{preemption_policy!r}")
        piecewise_split_points = splits
        stars_submit_policy = stars
        post_accept_commits = commits
        speculative_proposal_count = _nonneg_int(speculative_proposal_count, "scheduling_contract_proposal_count_invalid")
        draft_invocation_count = _nonneg_int(draft_invocation_count, "scheduling_contract_draft_invocations_invalid")
        _SchedulingContractFields.__init__(
            self,
            capture_bucket_rule=capture_bucket_rule, piecewise_split_points=piecewise_split_points,
            stars_submit_policy=stars_submit_policy, stream_overlap_policy=stream_overlap_policy,
            post_accept_commits=post_accept_commits, pd_kv_transfer=pd_kv_transfer,
            chunked_prefill_enabled=chunked_prefill_enabled, preemption_policy=preemption_policy,
            async_scheduling=async_scheduling, speculative_proposal_count=speculative_proposal_count,
            draft_invocation_count=draft_invocation_count,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "capture_bucket_rule": encode(self.capture_bucket_rule),
            "piecewise_split_points": encode(self.piecewise_split_points),
            "stars_submit_policy": encode(self.stars_submit_policy),
            "stream_overlap_policy": encode(self.stream_overlap_policy),
            "post_accept_commits": encode(self.post_accept_commits),
            "pd_kv_transfer": encode(self.pd_kv_transfer),
            "chunked_prefill_enabled": encode(self.chunked_prefill_enabled),
            "preemption_policy": encode(self.preemption_policy),
            "async_scheduling": encode(self.async_scheduling),
            "speculative_proposal_count": encode(self.speculative_proposal_count),
            "draft_invocation_count": encode(self.draft_invocation_count),
        }


@dataclass(frozen=True, slots=True)
class _IterationSchedulerStateFields:
    now_ms: float
    ready_request_ids: tuple[str, ...] = ()
    request_priorities: tuple[tuple[str, int], ...] = ()
    request_progress: tuple[tuple[str, int, int], ...] = ()
    in_flight_completions: tuple[tuple[str, float], ...] = ()
    grant_epochs: tuple[tuple[str, int], ...] = ()
    prefix_hits: tuple[tuple[str, int], ...] = ()
    pool_ready_bytes: int = 0
    max_num_seqs: int = 1
    max_num_batched_tokens: int = 1
    max_num_input_tokens: Slot[int] = EMPTY_SLOT
    chunked_prefill: bool = True
    preemption_policy: PreemptionPolicy = "recompute"
    async_scheduling: bool = False


@dataclass(frozen=True, slots=True, init=False)
class IterationSchedulerState(_IterationSchedulerStateFields):
    """Live scheduler and memory snapshot consumed by one-step ``plan_iteration``."""

    def __init__(
        self,
        now_ms: float,
        ready_request_ids: tuple[str, ...] = (),
        request_priorities: tuple[tuple[str, int], ...] = (),
        request_progress: tuple[tuple[str, int, int], ...] = (),
        in_flight_completions: tuple[tuple[str, float], ...] = (),
        grant_epochs: tuple[tuple[str, int], ...] = (),
        prefix_hits: tuple[tuple[str, int], ...] = (),
        pool_ready_bytes: int = 0,
        max_num_seqs: int = 1,
        max_num_batched_tokens: int = 1,
        max_num_input_tokens: Slot[int] = EMPTY_SLOT,
        chunked_prefill: bool = True,
        preemption_policy: PreemptionPolicy = "recompute",
        async_scheduling: bool = False,
    ) -> None:
        now_ms = _nonneg_float(now_ms, "scheduler_state_now_invalid")
        pool_ready_bytes = _nonneg_int(pool_ready_bytes, "scheduler_state_pool_invalid")
        max_num_seqs = _pos_int(max_num_seqs, "scheduler_state_max_seqs_invalid")
        max_num_batched_tokens = _pos_int(max_num_batched_tokens, "scheduler_state_max_tokens_invalid")
        if max_num_input_tokens.present:
            max_num_input_tokens = Slot.of(_pos_int(max_num_input_tokens.value, "scheduler_state_max_input_invalid"))
        if preemption_policy not in PREEMPTION_POLICIES:
            raise ModelingError(f"scheduler_state_preemption_invalid:{preemption_policy!r}")
        _IterationSchedulerStateFields.__init__(
            self,
            now_ms=now_ms, ready_request_ids=ready_request_ids, request_priorities=request_priorities,
            request_progress=request_progress, in_flight_completions=in_flight_completions,
            grant_epochs=grant_epochs, prefix_hits=prefix_hits, pool_ready_bytes=pool_ready_bytes,
            max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
            max_num_input_tokens=max_num_input_tokens, chunked_prefill=chunked_prefill,
            preemption_policy=preemption_policy, async_scheduling=async_scheduling,
        )


@dataclass(frozen=True, slots=True)
class _WaitForEventFields:
    reason: Literal["arrival", "completion", "grant_release", "pd_transfer", "pool_restore"]
    until_ms: Slot[float] = EMPTY_SLOT
    event_id: str = ""


@dataclass(frozen=True, slots=True, init=False)
class WaitForEvent(_WaitForEventFields):
    """Live scheduler response indicating no step can launch until an event or arrival."""

    def __init__(
        self,
        reason: Literal["arrival", "completion", "grant_release", "pd_transfer", "pool_restore"],
        until_ms: Slot[float] = EMPTY_SLOT,
        event_id: str = "",
    ) -> None:
        if reason not in {"arrival", "completion", "grant_release", "pd_transfer", "pool_restore"}:
            raise ModelingError(f"wait_for_event_reason_invalid:{reason!r}")
        if until_ms.present:
            until_ms = Slot.of(_nonneg_float(until_ms.value, "wait_for_event_until_invalid"))
        _WaitForEventFields.__init__(
            self,
            reason=reason, until_ms=until_ms, event_id=event_id,
        )


@dataclass(frozen=True, slots=True)
class _SchedulerDoneFields:
    completed_requests: int = 0
    reason: str = "all_requests_completed"


@dataclass(frozen=True, slots=True, init=False)
class SchedulerDone(_SchedulerDoneFields):
    """Live scheduler terminal response once every eligible request has completed."""

    def __init__(
        self,
        completed_requests: int = 0,
        reason: str = "all_requests_completed",
    ) -> None:
        completed_requests = _nonneg_int(completed_requests, "scheduler_done_count_invalid")
        _SchedulerDoneFields.__init__(
            self,
            completed_requests=completed_requests, reason=reason,
        )


IterationDecision: TypeAlias = IterationPlan | WaitForEvent | SchedulerDone


@dataclass(frozen=True, slots=True)
class _StackCapabilitySpecFields:
    stack_id: str
    manifest_revision: str
    supported_domains: tuple[WorkloadDomain, ...]
    supported_work_units: tuple[WorkUnitKind, ...]
    supported_hardware_backends: tuple[str, ...]
    supported_phases: tuple[str, ...]
    supported_checkpoint_formats: tuple[str, ...]
    supported_tracks: tuple[StackTrack, ...]
    supported_recipe_ids: frozenset[str]
    has_launch_codec: bool
    protocol_version: str = STACK_ADAPTER_PROTOCOL_VERSION


@dataclass(frozen=True, slots=True, init=False)
class StackCapabilitySpec(_StackCapabilitySpecFields):
    """Declared domain, work-unit, hardware, checkpoint, and recipe capabilities of one plugin."""

    def __init__(
        self,
        stack_id: str,
        manifest_revision: str,
        supported_domains: tuple[WorkloadDomain, ...],
        supported_work_units: tuple[WorkUnitKind, ...],
        supported_hardware_backends: tuple[str, ...],
        supported_phases: tuple[str, ...],
        supported_checkpoint_formats: tuple[str, ...],
        supported_tracks: tuple[StackTrack, ...],
        supported_recipe_ids: frozenset[str],
        has_launch_codec: bool,
        protocol_version: str = STACK_ADAPTER_PROTOCOL_VERSION,
    ) -> None:
        stack_id = _req_str(stack_id, "stack_capability_id_required")
        manifest_revision = _req_str(manifest_revision, "stack_capability_revision_required")
        domains = tuple(supported_domains)
        if not domains or any(d not in WORKLOAD_DOMAINS for d in domains):
            raise ModelingError(f"stack_capability_domains_invalid:{domains!r}")
        work_units = tuple(supported_work_units)
        if not work_units or any(w not in WORK_UNIT_KINDS for w in work_units):
            raise ModelingError(f"stack_capability_work_units_invalid:{work_units!r}")
        tracks = tuple(supported_tracks)
        if not tracks or any(t not in STACK_TRACKS for t in tracks):
            raise ModelingError(f"stack_capability_tracks_invalid:{tracks!r}")
        supported_domains = domains
        supported_work_units = work_units
        supported_hardware_backends = tuple(str(x).lower() for x in supported_hardware_backends)
        supported_phases = tuple(str(x) for x in supported_phases)
        supported_checkpoint_formats = tuple(str(x) for x in supported_checkpoint_formats)
        supported_tracks = tracks
        supported_recipe_ids = frozenset(str(x) for x in supported_recipe_ids)
        _StackCapabilitySpecFields.__init__(
            self,
            stack_id=stack_id, manifest_revision=manifest_revision, supported_domains=supported_domains,
            supported_work_units=supported_work_units,
            supported_hardware_backends=supported_hardware_backends, supported_phases=supported_phases,
            supported_checkpoint_formats=supported_checkpoint_formats, supported_tracks=supported_tracks,
            supported_recipe_ids=supported_recipe_ids, has_launch_codec=has_launch_codec,
            protocol_version=protocol_version,
        )

    def supports_domain(self, domain: WorkloadDomain) -> bool:
        return domain in self.supported_domains

    def supports_work_unit(self, work_unit: WorkUnitKind) -> bool:
        return work_unit in self.supported_work_units


@dataclass(frozen=True, slots=True)
class _ResolvedStackOptionsFields:
    stack_id: str
    track: StackTrack
    requested_mechanisms: StackPairs = ()
    effective_mechanisms: StackPairs = ()
    dispositions: tuple[tuple[str, str, str], ...] = ()
    capture_rule: Slot[CaptureBucketRule] = EMPTY_SLOT
    graph_capture_mode: CaptureMode = "none"
    graph_capture_keys: tuple[int, ...] = ()
    piecewise_capture_keys: tuple[int, ...] = ()
    splitting_ops: tuple[str, ...] = ()
    speculative: Slot[SpeculativeSpec] = EMPTY_SLOT
    stream_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT
    collective_policy: StackPairs = ()
    expected_options_digest: InitVar[str] = ""
    options_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class ResolvedStackOptions(_ResolvedStackOptionsFields):
    """Separates user-requested options from stack-effective canonical mechanisms with reasons."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        requested_mechanisms: StackPairs = (),
        effective_mechanisms: StackPairs = (),
        dispositions: tuple[tuple[str, str, str], ...] = (),
        capture_rule: Slot[CaptureBucketRule] = EMPTY_SLOT,
        graph_capture_mode: CaptureMode = "none",
        graph_capture_keys: tuple[int, ...] = (),
        piecewise_capture_keys: tuple[int, ...] = (),
        splitting_ops: tuple[str, ...] = (),
        speculative: Slot[SpeculativeSpec] = EMPTY_SLOT,
        stream_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT,
        collective_policy: StackPairs = (),
        expected_options_digest: str = "",
        *,
        options_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "resolved_options_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"resolved_options_track_invalid:{track!r}")
        if graph_capture_mode not in CAPTURE_MODES:
            raise ModelingError(f"resolved_options_capture_mode_invalid:{graph_capture_mode!r}")
        requested_mechanisms = _freeze_pairs(requested_mechanisms, "resolved_options_req_invalid")
        effective_mechanisms = _freeze_pairs(effective_mechanisms, "resolved_options_eff_invalid")
        collective_policy = _freeze_pairs(collective_policy, "resolved_options_coll_invalid")
        dispositions = tuple((str(k), str(status), str(reason)) for k, status, reason in dispositions)
        graph_capture_keys = _int_tuple(graph_capture_keys, "resolved_options_full_keys_invalid", minimum=1)
        piecewise_capture_keys = _int_tuple(piecewise_capture_keys, "resolved_options_pw_keys_invalid", minimum=1)
        splitting_ops = tuple(str(op) for op in splitting_ops)
        digest = _sha256_payload({
            "stack_id": stack_id,
            "track": track,
            "effective_mechanisms": project_json(effective_mechanisms),
            "graph_capture_mode": graph_capture_mode,
            "graph_capture_keys": project_json(graph_capture_keys),
            "piecewise_capture_keys": project_json(piecewise_capture_keys),
            "splitting_ops": project_json(splitting_ops),
            "collective_policy": project_json(collective_policy),
            "capture_rule": project_json(capture_rule),
            "speculative": (
                {
                    "draft_len": speculative.value.draft_len,
                    "acceptance": project_json(speculative.value.acceptance),
                    "acceptance_mode": speculative.value.acceptance_mode,
                    "accepted_distribution": project_json(speculative.value.accepted_distribution),
                    "source": speculative.value.source,
                    "label": speculative.value.label,
                }
                if speculative.present else JsonNull.NULL
            ),
            "stream_policy": project_json(stream_policy),
        })
        if expected_options_digest and expected_options_digest != digest:
            raise ModelingError("resolved_options_digest_mismatch")
        options_digest = digest
        _ResolvedStackOptionsFields.__init__(
            self,
            stack_id=stack_id, track=track, requested_mechanisms=requested_mechanisms,
            effective_mechanisms=effective_mechanisms, dispositions=dispositions,
            capture_rule=capture_rule, graph_capture_mode=graph_capture_mode,
            graph_capture_keys=graph_capture_keys, piecewise_capture_keys=piecewise_capture_keys,
            splitting_ops=splitting_ops, speculative=speculative, stream_policy=stream_policy,
            collective_policy=collective_policy, options_digest=options_digest,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "requested_mechanisms": encode(self.requested_mechanisms),
            "effective_mechanisms": encode(self.effective_mechanisms),
            "dispositions": encode(self.dispositions),
            "capture_rule": encode(self.capture_rule),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "piecewise_capture_keys": encode(self.piecewise_capture_keys),
            "splitting_ops": encode(self.splitting_ops),
            "speculative": encode(self.speculative),
            "stream_policy": encode(self.stream_policy),
            "collective_policy": encode(self.collective_policy),
            "options_digest": encode(self.options_digest),
        }


PredicateValue: TypeAlias = "JsonNull | bool | int | float | str | tuple[PredicateValue, ...]"


def _predicate_value(value: JsonValue) -> PredicateValue:
    if isinstance(value, list):
        return tuple(_predicate_value(entry) for entry in value)
    if isinstance(value, dict):
        raise TypeError(f"incompatible predicate operand: {type(value).__name__}")
    return value


def _predicate_less(left: PredicateValue, right: PredicateValue) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left < right
    if isinstance(left, str) and isinstance(right, str):
        return left < right
    if isinstance(left, tuple) and isinstance(right, tuple):
        shared_length = min(len(left), len(right))
        for a, b in zip(left[:shared_length], right[:shared_length], strict=True):
            if a != b:
                return _predicate_less(a, b)
        return len(left) < len(right)
    raise TypeError(f"incompatible comparison operands: {type(left).__name__}, {type(right).__name__}")


def _predicate_truth(value: PredicateValue) -> bool:
    return value is not JsonNull.NULL and bool(value)


def _eval_pred_node(node: ast.AST, capabilities: Mapping[str, JsonValue]) -> PredicateValue:
    if isinstance(node, ast.Constant):
        return _predicate_value(normalize_json(node.value))
    if isinstance(node, ast.Name):
        if node.id not in capabilities:
            raise KeyError(node.id)
        return _predicate_value(capabilities[node.id])
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return tuple(_eval_pred_node(elt, capabilities) for elt in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _predicate_truth(_eval_pred_node(node.operand, capabilities))
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(tuple(_predicate_truth(_eval_pred_node(child, capabilities)) for child in node.values))
        return any(tuple(_predicate_truth(_eval_pred_node(child, capabilities)) for child in node.values))
    if isinstance(node, ast.Compare):
        left = _eval_pred_node(node.left, capabilities)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval_pred_node(comp, capabilities)
            if isinstance(op, (ast.In, ast.NotIn)):
                members = right if isinstance(right, tuple) else (right,)
                if not isinstance(right, (tuple, str)) or any(type(left) is not type(item) for item in members):
                    raise TypeError(f"incompatible membership operands: {type(left).__name__}, {type(right).__name__}")
            elif type(left) is not type(right):
                raise TypeError(f"incompatible comparison operands: {type(left).__name__}, {type(right).__name__}")
            if isinstance(op, (ast.In, ast.NotIn)):
                included = (left in right if isinstance(right, tuple) else
                            isinstance(left, str) and isinstance(right, str) and left in right)
                ok = included if isinstance(op, ast.In) else not included
            elif isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            else:
                equals = left == right
                if isinstance(op, (ast.Lt, ast.LtE)):
                    ok = _predicate_less(left, right) or (equals and isinstance(op, ast.LtE))
                else:
                    ok = _predicate_less(right, left) or (equals and isinstance(op, ast.GtE))
            if not ok:
                return False
            left = right
        return True
    raise ModelingError("manifest_binding_predicate_unsupported_syntax")


def _parse_capability_predicate(predicate: str) -> ast.Expression:
    allowed = (
        ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Tuple, ast.List, ast.Set,
        ast.Not, ast.UnaryOp, ast.BoolOp, ast.And, ast.Or, ast.Compare,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    )
    try:
        expr = ast.parse(predicate, mode="eval")
    except SyntaxError as exc:
        raise ModelingError(f"manifest_binding_predicate_invalid:{predicate}:{exc.msg}") from exc
    if any(not isinstance(node, allowed) for node in ast.walk(expr)):
        raise ModelingError(f"manifest_binding_predicate_unsupported_syntax:{predicate}")
    return expr


def _eval_capability_predicate(predicate: str, capabilities: Mapping[str, JsonValue]) -> bool:
    expr = _parse_capability_predicate(predicate)
    missing = {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)} - capabilities.keys()
    if missing:
        return False
    try:
        return _predicate_truth(_eval_pred_node(expr.body, capabilities))
    except TypeError as exc:
        raise ModelingError(f"manifest_binding_predicate_invalid_operands:{predicate}:{exc}") from exc


_EMPTY_MANIFEST_SOURCE = SourceRef("", "", "", "")


@dataclass(frozen=True, slots=True)
class _ManifestBindingFields:
    mechanism_id: str
    state: ManifestBindingState
    ref: str
    lowering_pass_id: str = ""
    provenance: SourceRef = field(default_factory=lambda: SourceRef("", "", "", ""))
    archs: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    options: StackPairs = ()
    capability_predicates: tuple[str, ...] = ()
    phase_scope: tuple[str, ...] = _ALL_MANIFEST_PHASES
    notes: str = ""


@dataclass(frozen=True, slots=True, init=False)
class ManifestBinding(_ManifestBindingFields):
    """One verified stack manifest entry binding a mechanism to an executable lowering pass."""

    def __init__(
        self,
        mechanism_id: str,
        state: ManifestBindingState,
        ref: str,
        lowering_pass_id: str = "",
        provenance: SourceRef = _EMPTY_MANIFEST_SOURCE,
        archs: tuple[str, ...] = (),
        models: tuple[str, ...] = (),
        options: StackPairs = (),
        capability_predicates: tuple[str, ...] = (),
        phase_scope: tuple[str, ...] = _ALL_MANIFEST_PHASES,
        notes: str = "",
    ) -> None:
        mechanism_id = _req_str(mechanism_id, "manifest_binding_mechanism_id_required")
        if state not in MANIFEST_BINDING_STATES:
            raise ModelingError(f"manifest_binding_state_invalid:{state!r}")
        ref = _req_str(ref, "manifest_binding_ref_required")
        if not isinstance(lowering_pass_id, str):
            raise ModelingError("manifest_binding_lowering_pass_id_invalid")
        lowering_pass_id = lowering_pass_id.strip()
        if not isinstance(provenance, SourceRef):
            raise ModelingError("manifest_binding_provenance_must_be_source_ref")
        archs = tuple(str(a).strip().lower() for a in archs if str(a).strip())
        models = tuple(str(m).strip() for m in models if str(m).strip())
        options = _freeze_pairs(options, "manifest_binding_options_invalid")
        capability_predicates = tuple(_req_str(p, "manifest_binding_predicate_invalid") for p in capability_predicates)
        phase_scope = tuple(str(p).strip().lower() for p in phase_scope if str(p).strip())
        for predicate in capability_predicates:
            _parse_capability_predicate(predicate)
        if not isinstance(notes, str):
            raise ModelingError("manifest_binding_notes_invalid")
        _ManifestBindingFields.__init__(
            self,
            mechanism_id=mechanism_id, state=state, ref=ref, lowering_pass_id=lowering_pass_id,
            provenance=provenance, archs=archs, models=models, options=options,
            capability_predicates=capability_predicates, phase_scope=phase_scope, notes=notes,
        )

    @property
    def phases(self) -> tuple[str, ...]:
        """Alias for ``phase_scope`` used by manifest-binding consumers."""
        return self.phase_scope

    def matches(
        self,
        canonical_model: str,
        arch: str,
        phase: Slot[str] = EMPTY_SLOT,
        *,
        capabilities: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    ) -> bool:
        """Return whether this binding applies to ``(canonical_model, arch, phase, capabilities)``."""
        if self.models and canonical_model not in self.models:
            return False
        if self.archs and arch.strip().lower() not in self.archs:
            return False
        if phase.present and phase.value and self.phase_scope and phase.value.strip().lower() not in self.phase_scope:
            return False
        if self.capability_predicates:
            if not capabilities.present:
                raise ModelingError(f"manifest_binding_predicate_capabilities_required:{self.mechanism_id}")
            return all(tuple(_eval_capability_predicate(pred, capabilities.value) for pred in self.capability_predicates))
        return True

    def matches_arch_and_phase(self, arch: str, phase: str) -> bool:
        """Return whether this binding applies to the requested architecture and phase."""
        arch_ok = not self.archs or arch.strip().lower() in self.archs
        phase_ok = not self.phase_scope or phase.strip().lower() in self.phase_scope
        return arch_ok and phase_ok

    def to_dict(self) -> JsonObject:
        return {
            "mechanism_id": self.mechanism_id,
            "state": self.state,
            "ref": self.ref,
            "lowering_pass_id": self.lowering_pass_id,
            "provenance": {
                "repository": self.provenance.repository,
                "revision": self.provenance.revision,
                "relative_path": self.provenance.relative_path,
                "source_sha256": self.provenance.source_sha256,
            },
            "archs": list(self.archs),
            "models": list(self.models),
            "options": [[key, project_json(value)] for key, value in self.options],
            "capability_predicates": list(self.capability_predicates),
            "phase_scope": list(self.phase_scope),
            "notes": self.notes,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mechanism_id": encode(self.mechanism_id),
            "state": encode(self.state),
            "ref": encode(self.ref),
            "lowering_pass_id": encode(self.lowering_pass_id),
            "provenance": encode(self.provenance),
            "archs": encode(self.archs),
            "models": encode(self.models),
            "options": encode(self.options),
            "capability_predicates": encode(self.capability_predicates),
            "phase_scope": encode(self.phase_scope),
            "notes": encode(self.notes),
        }


@dataclass(frozen=True, slots=True)
class _StackTrackSpecFields:
    stack_id: str
    track: StackTrack
    optimization_mode: StackOptimizationMode
    active_bindings: tuple[ManifestBinding, ...] = ()
    allowed_readiness: frozenset[KernelReadiness] = frozenset({"shipping"})
    allows_target_synthesis: bool = False
    spec_digest: str = field(kw_only=True)


@dataclass(frozen=True, slots=True, init=False)
class StackTrackSpec(_StackTrackSpecFields):
    """Resolved 4-track stack capability contract coupling active manifest bindings to readiness."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        optimization_mode: StackOptimizationMode,
        active_bindings: tuple[ManifestBinding, ...] = (),
        allowed_readiness: frozenset[KernelReadiness] = frozenset({"shipping"}),
        allows_target_synthesis: bool = False,
        *,
        spec_digest: str = "",
    ) -> None:
        stack_id = _req_str(stack_id, "stack_track_spec_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_spec_track_invalid:{track!r}")
        if optimization_mode not in STACK_OPTIMIZATION_MODES:
            raise ModelingError(f"stack_track_spec_optimization_mode_invalid:{optimization_mode!r}")
        bindings = tuple(active_bindings)
        if not all(isinstance(item, ManifestBinding) for item in bindings):
            raise ModelingError("stack_track_spec_active_bindings_invalid")
        if len({(item.mechanism_id, item.state) for item in bindings}) != len(bindings):
            raise ModelingError("stack_track_spec_duplicate_mechanism_id")
        readiness = frozenset(allowed_readiness)
        if not readiness or any(item not in KERNEL_READINESS_VALUES for item in readiness):
            raise ModelingError(f"stack_track_spec_readiness_invalid:{sorted(readiness)!r}")
        if not isinstance(allows_target_synthesis, bool):
            raise ModelingError("stack_track_spec_allows_target_synthesis_invalid")
        if track != "target":
            if allows_target_synthesis:
                raise ModelingError(f"stack_track_spec_target_synthesis_requires_target_track:{track}")
            if readiness & SYNTHESIS_READINESS_CLASSES:
                raise ModelingError(f"stack_track_spec_non_target_forbids_synthesis_readiness:{sorted(readiness)}")
        if allows_target_synthesis and optimization_mode != "modeling":
            raise ModelingError("stack_track_spec_target_synthesis_requires_modeling_mode")
        if optimization_mode == "simulation" and (readiness & SYNTHESIS_READINESS_CLASSES):
            raise ModelingError(f"stack_track_spec_simulation_forbids_synthesis_readiness:{sorted(readiness)}")
        if track == "shipping" and any(item.state != "merged" for item in bindings):
            raise ModelingError("stack_track_spec_shipping_requires_merged_bindings_only")
        if track == "eager" and bindings:
            raise ModelingError("stack_track_spec_eager_forbids_active_bindings")
        active_bindings = bindings
        allowed_readiness = readiness
        digest = _sha256_payload({
            "stack_id": stack_id,
            "track": track,
            "optimization_mode": optimization_mode,
            "active_bindings": [item.to_dict() for item in bindings],
            "allowed_readiness": [item for item in sorted(readiness)],
            "allows_target_synthesis": allows_target_synthesis,
        })
        spec_digest = digest
        _StackTrackSpecFields.__init__(
            self,
            stack_id=stack_id, track=track, optimization_mode=optimization_mode,
            active_bindings=active_bindings, allowed_readiness=allowed_readiness,
            allows_target_synthesis=allows_target_synthesis, spec_digest=spec_digest,
        )

    def to_dict(self) -> JsonObject:
        return {
            "stack_id": self.stack_id,
            "track": self.track,
            "optimization_mode": self.optimization_mode,
            "active_bindings": [item.to_dict() for item in self.active_bindings],
            "allowed_readiness": [item for item in sorted(self.allowed_readiness)],
            "allows_target_synthesis": self.allows_target_synthesis,
            "spec_digest": self.spec_digest,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "optimization_mode": encode(self.optimization_mode),
            "active_bindings": encode(self.active_bindings),
            "allowed_readiness": encode(self.allowed_readiness),
            "allows_target_synthesis": encode(self.allows_target_synthesis),
            "spec_digest": encode(self.spec_digest),
        }


@dataclass(frozen=True, slots=True)
class _RecipeLoweringBindingFields:
    selector: str
    recipe_id: str
    options: StackPairs = ()
    phase: Slot[str] = EMPTY_SLOT
    min_query_tokens: Slot[int] = EMPTY_SLOT
    max_query_tokens: Slot[int] = EMPTY_SLOT
    collective_policy: StackPairs = ()


@dataclass(frozen=True, slots=True, init=False)
class RecipeLoweringBinding(_RecipeLoweringBindingFields):
    """Typed single lowering binding carrying selector, recipe, phase/token domain, and collective policy."""

    def __init__(
        self,
        selector: str,
        recipe_id: str,
        options: StackPairs = (),
        phase: Slot[str] = EMPTY_SLOT,
        min_query_tokens: Slot[int] = EMPTY_SLOT,
        max_query_tokens: Slot[int] = EMPTY_SLOT,
        collective_policy: StackPairs = (),
    ) -> None:
        selector = _req_str(selector, "lowering_binding_selector_required")
        recipe_id = _req_str(recipe_id, "lowering_binding_recipe_id_required")
        options = _freeze_pairs(options, "lowering_binding_options_invalid")
        if phase.present:
            ph = phase.value.strip().lower()
            if not ph:
                raise ModelingError("lowering_binding_phase_empty")
            phase = Slot.of(ph)
        if min_query_tokens.present and (
            isinstance(min_query_tokens.value, bool)
            or not isinstance(min_query_tokens.value, int)
            or min_query_tokens.value < 1
        ):
            raise ModelingError(f"lowering_binding_min_query_tokens_invalid:{min_query_tokens.value!r}")
        if max_query_tokens.present and (
            isinstance(max_query_tokens.value, bool)
            or not isinstance(max_query_tokens.value, int)
            or max_query_tokens.value < 1
        ):
            raise ModelingError(f"lowering_binding_max_query_tokens_invalid:{max_query_tokens.value!r}")
        if (
            min_query_tokens.present
            and max_query_tokens.present
            and min_query_tokens.value > max_query_tokens.value
        ):
            raise ModelingError(
                f"lowering_binding_query_token_bounds_inverted:{min_query_tokens.value}>{max_query_tokens.value}"
            )
        collective_policy = _freeze_pairs(collective_policy, "lowering_binding_collective_policy_invalid")
        _RecipeLoweringBindingFields.__init__(
            self,
            selector=selector, recipe_id=recipe_id, options=options, phase=phase,
            min_query_tokens=min_query_tokens, max_query_tokens=max_query_tokens,
            collective_policy=collective_policy,
        )

    def has_domain_predicate(self) -> bool:
        return (
            self.phase.present
            or self.min_query_tokens.present
            or self.max_query_tokens.present
        )

    def to_dict(self) -> JsonObject:
        return {
            "selector": self.selector,
            "recipe_id": self.recipe_id,
            "options": [[k, project_json(v)] for k, v in self.options],
            "phase": slot_wire_value(self.phase),
            "min_query_tokens": slot_wire_value(self.min_query_tokens),
            "max_query_tokens": slot_wire_value(self.max_query_tokens),
            "collective_policy": [[k, project_json(v)] for k, v in self.collective_policy],
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


def compile_selector_lowering_policy(
    entries: Sequence[tuple[RecipeLoweringBinding, Mapping[str, JsonValue]]],
) -> str | JsonObject:
    """Compile typed ``RecipeLoweringBinding`` entries for one selector into a lowering policy."""
    def _leaf(recipe_id: str, opts: Mapping[str, JsonValue]) -> str | JsonObject:
        return {"implementation": recipe_id, "options": dict(opts)} if opts else recipe_id

    if len(entries) == 1 and not entries[0][0].has_domain_predicate():
        binding, valid_opts = entries[0]
        return _leaf(binding.recipe_id, valid_opts)
    cases: list[JsonValue] = []
    for binding, valid_opts in entries:
        domain: JsonObject = {}
        if binding.phase.present:
            domain["phases"] = [binding.phase.value]
        if binding.min_query_tokens.present:
            domain["min_query_tokens"] = {"min": binding.min_query_tokens.value}
        if binding.max_query_tokens.present:
            domain["max_query_tokens"] = {"max": binding.max_query_tokens.value}
        cases.append({"domain": domain, "binding": _leaf(binding.recipe_id, valid_opts)})
    return {"cases": cases, "otherwise": "analytical"}


@dataclass(frozen=True, slots=True)
class _StackLoweringPlanFields:
    stack_id: str
    track: StackTrack
    recipe_bindings: tuple[RecipeLoweringBinding, ...] = ()
    lowering_passes: tuple[str, ...] = ()
    allowed_rewrite_classes: frozenset[KernelReadiness] = frozenset({"shipping"})
    allowed_rewrite_tracks: tuple[RewriteTrack, ...] = ("config",)
    allowed_framework_rewrites: tuple[FrameworkRewriteKind, ...] = ()
    scheduling: SchedulingContract = field(default_factory=SchedulingContract)
    tensor_layouts: tuple[tuple[str, str, str], ...] = ()
    binding_origins: tuple[tuple[str, str], ...] = ()
    collective_policy: StackPairs = ()
    plan_digest: str = ""
    track_spec: Slot[StackTrackSpec] = EMPTY_SLOT


_DEFAULT_SCHEDULING = SchedulingContract()


@dataclass(frozen=True, slots=True, init=False)
class StackLoweringPlan(_StackLoweringPlanFields):
    """Frozen effective lowering and scheduling directives injected into Core PredictionSpine."""

    def __init__(
        self,
        stack_id: str,
        track: StackTrack,
        recipe_bindings: tuple[RecipeLoweringBinding, ...] = (),
        lowering_passes: tuple[str, ...] = (),
        allowed_rewrite_classes: frozenset[KernelReadiness] = frozenset({"shipping"}),
        allowed_rewrite_tracks: tuple[RewriteTrack, ...] = ("config",),
        allowed_framework_rewrites: tuple[FrameworkRewriteKind, ...] = (),
        scheduling: SchedulingContract = _DEFAULT_SCHEDULING,
        tensor_layouts: tuple[tuple[str, str, str], ...] = (),
        binding_origins: tuple[tuple[str, str], ...] = (),
        collective_policy: StackPairs = (),
        plan_digest: str = "",
        track_spec: Slot[StackTrackSpec] = EMPTY_SLOT,
    ) -> None:
        stack_id = _req_str(stack_id, "lowering_plan_stack_id_required")
        if track not in STACK_TRACKS:
            raise ModelingError(f"lowering_plan_track_invalid:{track!r}")
        readiness = frozenset(allowed_rewrite_classes)
        if not readiness or any(item not in KERNEL_READINESS_VALUES for item in readiness):
            raise ModelingError(f"lowering_plan_rewrite_classes_invalid:{sorted(readiness)!r}")
        tracks = tuple(allowed_rewrite_tracks)
        if any(item not in REWRITE_TRACKS for item in tracks):
            raise ModelingError(f"lowering_plan_rewrite_tracks_invalid:{tracks!r}")
        fw_rewrites = tuple(allowed_framework_rewrites)
        if any(item not in FRAMEWORK_REWRITE_KINDS for item in fw_rewrites):
            raise ModelingError(f"lowering_plan_framework_rewrites_invalid:{fw_rewrites!r}")
        if "kernel_new" in tracks and "synthesized_target" not in readiness:
            raise ModelingError("lowering_plan_kernel_new_requires_synthesized_target_readiness")
        if "kernel_tune" in tracks and "tiler_extension" not in readiness:
            raise ModelingError("lowering_plan_kernel_tune_requires_tiler_extension_readiness")
        if not isinstance(scheduling, SchedulingContract):
            raise ModelingError("lowering_plan_scheduling_invalid")
        if track_spec.present:
            if not isinstance(track_spec.value, StackTrackSpec):
                raise ModelingError("lowering_plan_track_spec_invalid")
            if track_spec.value.stack_id != stack_id:
                raise ModelingError("lowering_plan_track_spec_stack_id_mismatch")
            if track_spec.value.track != track:
                raise ModelingError("lowering_plan_track_spec_track_mismatch")
            if not readiness.issubset(track_spec.value.allowed_readiness):
                raise ModelingError("lowering_plan_readiness_exceeds_track_spec")
            if not track_spec.value.allows_target_synthesis and (set(tracks) & {"kernel_new", "kernel_tune"}):
                raise ModelingError("lowering_plan_synthesis_track_forbidden_by_track_spec")
        bindings_list: list[RecipeLoweringBinding] = []
        for entry in recipe_bindings:
            if not isinstance(entry, RecipeLoweringBinding):
                raise ModelingError(f"lowering_plan_recipe_binding_type_invalid:{type(entry).__name__}")
            bindings_list.append(entry)
        bindings = tuple(bindings_list)
        coll_policy = _freeze_pairs(collective_policy, "lowering_plan_collective_policy_invalid")
        recipe_bindings = bindings
        lowering_passes = tuple(str(p) for p in lowering_passes)
        allowed_rewrite_classes = readiness
        allowed_rewrite_tracks = tracks
        allowed_framework_rewrites = fw_rewrites
        tensor_layouts = tuple((str(a), str(b), str(c)) for a, b, c in tensor_layouts)
        binding_origins = tuple((str(k), str(v)) for k, v in binding_origins)
        collective_policy = coll_policy
        payload: JsonObject = {
            "stack_id": stack_id,
            "track": track,
            "recipe_bindings": [b.to_dict() for b in bindings],
            "lowering_passes": list(lowering_passes),
            "allowed_rewrite_classes": [item for item in sorted(readiness)],
            "allowed_rewrite_tracks": list(tracks),
            "allowed_framework_rewrites": list(fw_rewrites),
            "scheduling": project_json(scheduling),
            "tensor_layouts": [list(x) for x in tensor_layouts],
            "binding_origins": [list(x) for x in binding_origins],
            "collective_policy": [[k, project_json(v)] for k, v in coll_policy],
        }
        if track_spec.present:
            payload["track_spec_digest"] = track_spec.value.spec_digest
        plan_digest = _sha256_payload(payload)
        _StackLoweringPlanFields.__init__(
            self,
            stack_id=stack_id, track=track, recipe_bindings=recipe_bindings,
            lowering_passes=lowering_passes, allowed_rewrite_classes=allowed_rewrite_classes,
            allowed_rewrite_tracks=allowed_rewrite_tracks,
            allowed_framework_rewrites=allowed_framework_rewrites, scheduling=scheduling,
            tensor_layouts=tensor_layouts, binding_origins=binding_origins,
            collective_policy=collective_policy, plan_digest=plan_digest, track_spec=track_spec,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stack_id": encode(self.stack_id),
            "track": encode(self.track),
            "recipe_bindings": encode(self.recipe_bindings),
            "lowering_passes": encode(self.lowering_passes),
            "allowed_rewrite_classes": encode(self.allowed_rewrite_classes),
            "allowed_rewrite_tracks": encode(self.allowed_rewrite_tracks),
            "allowed_framework_rewrites": encode(self.allowed_framework_rewrites),
            "scheduling": encode(self.scheduling),
            "tensor_layouts": encode(self.tensor_layouts),
            "binding_origins": encode(self.binding_origins),
            "collective_policy": encode(self.collective_policy),
            "plan_digest": encode(self.plan_digest),
            "track_spec": encode(self.track_spec),
        }


_SECRET_NAME_RE = re.compile(r"(?:^|[_-])(?:token|api[_-]?key|authorization|bearer|password|passwd|secret|credentials?|private[_-]?key)(?:$|[_-])", re.I)
_USER_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/](?:Users|home|root)[\\/][^\s'\";,]+", re.I)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
)


def launch_secret_key(key: str) -> bool:
    normalized = key.casefold().strip("_-")
    return normalized in {"hf_token", "bearer", "authorization"} or (
        bool(_SECRET_NAME_RE.search(normalized)) and not normalized.endswith(("_tokens", "_token_count"))
    )


def redact_launch_value(value: StackValue) -> StackValue:
    """Redact private launch metadata before it reaches public receipts."""
    match value:
        case str():
            if value.startswith(("/", "~/", "./", "../")) or re.match(r"^[A-Za-z]:[\\/]", value):
                return "<redacted>"
            return _PRIVATE_IP_RE.sub("<redacted>", _USER_PATH_RE.sub("<redacted>", value))
        case dict() | Mapping():
            return {key: "<redacted>" if launch_secret_key(key) else project_json(redact_launch_value(item))
                    for key, item in value.items()}
        case list():
            return [project_json(redact_launch_value(item)) for item in value]
        case tuple():
            return tuple(freeze_json_pairs(project_json(redact_launch_value(item))) for item in value)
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
class DecodedLaunch:
    """Working inputs for checkpoint lookup. Only ingress is public."""

    ingress: LaunchConfigIngress
    local_model: Slot[Path]
    draft_model: str


@runtime_checkable
class RecordedLaunchCodec(LaunchConfigCodec, Protocol):
    def read_recorded_launch(
        self, source: Path | str, *, source_label: str = "", private_labels: tuple[str, ...] = (),
    ) -> DecodedLaunch: ...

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


_DEFAULT_KV_BLOCK_SIZE = 128
_MX_BLOCK_ELEMENTS = 32
_MX_KV_SCALE_VALUES_PER_GROUP = 2
_MX_KV_NZ_DIM_FRAG = 32
_MX_K_SCALE_NZ_TOKEN_FRAG = 16
_MX_V_SCALE_NZ_DIM_FRAG = 16
_FP8_BLOCK_ELEMENTS = 128
_INT4_GROUP_ELEMENTS = 128
_MLA_SCALE_GROUP_SIZE = 128
_FP32_SCALE_BYTES = 4
_E8M0_SCALE_BYTES = 1
_DEFAULT_CONV_KERNEL_SIZE = 4
_DEFAULT_LINEAR_HEAD_DIM = 128
_MIN_CONV_KERNEL_SIZE = 2
_LINEAR_ATTENTION_KINDS = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})


_SYNTHETIC_PRESET_ROLE_TAGS: dict[str, tuple[str, str]] = {
    "MXFP4_ROUTED_ONLY": ("FLOAT", "W4A8_MXFP"),
    "MXFP8_MXFP4": ("W8A8_MXFP8", "W4A8_MXFP"),
    "W4A8_MXFP": ("W8A8_MXFP8", "W4A8_MXFP"),
    "W4A8": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W4A8_DYNAMIC": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W8A8_MIX": ("W8A8_MIX", "W8A8_DYNAMIC"),
}
_DIRECT_PRESET_DENSE_TAGS: dict[str, str] = {
    "MXFP4_ROUTED_ONLY": "FLOAT",
    "MXFP8_MXFP4": "W8A8_MXFP8",
}


def resolve_synthetic_preset_tag(preset: str, *, is_routed_expert: bool) -> str:
    """Resolve a model-level synthetic preset name into its per-tensor tag."""
    raw = str(preset or "").strip()
    if not raw:
        return "FLOAT"
    upper = raw.upper().replace("-", "_")
    pair = _SYNTHETIC_PRESET_ROLE_TAGS.get(upper)
    if pair is not None:
        return pair[1] if is_routed_expert else pair[0]
    return raw


def resolve_checkpoint_tensor_abi(
    raw_tag: str,
    native_dtype: str,
    rule: Slot[TensorQuantRule] = EMPTY_SLOT,
    *,
    role: str = "",
    is_routed_expert: Slot[bool] = EMPTY_SLOT,
) -> TensorPrecisionABI:
    """Resolve a checkpoint's physical declarations and role-dependent quantizer."""
    upper = (raw_tag or "").strip().upper().replace("-", "_")
    if is_routed_expert.present and is_routed_expert.value is False and upper in _DIRECT_PRESET_DENSE_TAGS:
        upper = _DIRECT_PRESET_DENSE_TAGS[upper]
    abi = _tensor_abi_for_tag(upper, native_dtype, role)
    if not rule.present:
        return abi
    quant_rule = rule.value
    weight = quant_rule.weight_dtype or abi.weight_dtype
    activation = quant_rule.activation_dtype or abi.input_dtype
    scale = quant_rule.scale_dtype or abi.weight_scale_dtype
    block = quant_rule.group_size or abi.weight_block
    return replace(
        abi, weight_dtype=weight, input_dtype=activation,
        compute_dtype=(activation if abi.compute_dtype == abi.input_dtype else abi.compute_dtype),
        weight_block=block, weight_scale_dtype=scale,
        weight_scale_bytes=int(dtype_bytes(scale)) if scale and scale != "none" else 0,
        act_group_size=block[-1] if block and abi.act_group_size else abi.act_group_size,
        act_scale_dtype=scale if abi.act_scale_dtype else "",
    )


def _tensor_abi_for_tag(upper: str, native_dtype: str, role: str) -> TensorPrecisionABI:
    dense = {"": native_dtype, "NONE": native_dtype, "FLOAT": native_dtype, "BF16": "bf16", "BFLOAT16": "bf16",
             "FP16": "fp16", "FLOAT16": "fp16", "FP32": "fp32", "FLOAT32": "fp32"}
    if upper in dense:
        dtype = dense[upper]
        return TensorPrecisionABI("dense", dtype, dtype, dtype, dtype)
    if upper in {"W4A4", "W4A4_DYNAMIC"}:
        return TensorPrecisionABI(
            "w4a4_laos", "int4", "int4", native_dtype, "int4", accum_dtype="int32",
            weight_scale_dtype="fp32", weight_scale_bytes=_FP32_SCALE_BYTES,
            weight_offset_dtype="fp32", weight_layout="INT4PACK", act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token", explicit_cast_on_exit=native_dtype,
        )
    if upper in {"W8A8_MXFP8", "W8A8_MXFP", "W8A8_MXFP8_MXFP8", "MXFP8", "MXFP8_DYNAMIC"}:
        blk = (1, _MX_BLOCK_ELEMENTS)
        return TensorPrecisionABI(
            linear_method="mx_fp8", activation_quant_mode="dynamic_mx32",
            input_dtype="fp8_e4m3",
            weight_dtype="fp8_e4m3",
            output_dtype=native_dtype,
            compute_dtype="fp8_e4m3",
            accum_dtype="fp32",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=_E8M0_SCALE_BYTES,
            act_group_size=blk[-1],
            act_scale_dtype="e8m0",
            act_scale_pack="2",
        )
    if upper in {
        "W4A8_MXFP", "W4A8_MXFP4", "W4A8_MXFP4_DYNAMIC", "W4A8_MXFP4_MXFP8",
        "W4A4_MXFP", "W4A4_MXFP4", "W4A4_MXFP4_MXFP4",
        "W4A4F4_DAOS", "MXFP4", "MXFP4_W4A4", "MXFP4_ROUTED_ONLY", "MXFP4_ALL",
        "MXFP8_MXFP4", "FP4", "QUARK_MXFP4", "QUANT_FOUR_OVER_SIX",
    }:
        blk = (1, _MX_BLOCK_ELEMENTS)
        if "A8" in upper or upper in {
            "MXFP4", "MXFP4_ROUTED_ONLY", "MXFP4_ALL", "MXFP8_MXFP4", "QUARK_MXFP4",
        }:
            act = "fp8_e4m3"
        else:
            act = "fp4_e2m1"
        return TensorPrecisionABI(
            linear_method="mx_fp4", activation_quant_mode="dynamic_mx32",
            input_dtype=act,
            weight_dtype="fp4_e2m1",
            output_dtype=native_dtype,
            compute_dtype="fp4_e2m1",
            accum_dtype="fp32",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=_E8M0_SCALE_BYTES,
            act_group_size=blk[-1],
            act_scale_dtype="e8m0",
            act_scale_pack="2",
        )
    if upper in {"W8A8_FP8", "FP8", "FP8_DYNAMIC", "FP8_E4M3", "FP8_E5M2", "FP8_BLOCK", "QUARK_FP8"}:
        dtype = "fp8_e5m2" if upper == "FP8_E5M2" else "fp8_e4m3"
        return TensorPrecisionABI(
            "fp8", dtype, dtype, native_dtype, dtype,
            weight_block=(_FP8_BLOCK_ELEMENTS, _FP8_BLOCK_ELEMENTS),
            weight_scale_dtype="fp32", weight_scale_bytes=_FP32_SCALE_BYTES,
            act_group_size=_FP8_BLOCK_ELEMENTS, act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token",
        )
    if upper in {"W8A8", "W8A8_INT8", "W8A8_DYNAMIC", "W8A8_MIX", "W8A8_PDMIX",
                 "INT8", "INT8_DYNAMIC", "INT8_SYM", "QUARK_INT8"}:
        dynamic = upper in {"W8A8_DYNAMIC", "W8A8_INT8", "INT8_DYNAMIC", "INT8_SYM"}
        mode: ActivationQuantMode = "dynamic_per_token" if dynamic else "static_per_tensor"
        if upper in {"W8A8_MIX", "W8A8_PDMIX"}:
            mix_modes: dict[str, ActivationQuantMode] = {
                "pd_decode": "static_per_tensor",
                "pd_prefill": "dynamic_per_token",
            }
            mode = mix_modes.get(role, "pd_mixed")
        return TensorPrecisionABI(
            linear_method="w8a8", activation_quant_mode=mode,
            input_dtype="int8",
            weight_dtype="int8",
            output_dtype=native_dtype,
            compute_dtype="int8",
            accum_dtype="int32",
            weight_scale_dtype="fp32",
            weight_scale_bytes=_FP32_SCALE_BYTES,
            act_scale_dtype="fp32",
        )
    if upper in {"W4A8", "W4A8_DYNAMIC", "W4A8_COMPRESSED"}:
        return TensorPrecisionABI(
            linear_method="w4a8", activation_quant_mode="dynamic_per_token",
            input_dtype="int8",
            weight_dtype="int4",
            output_dtype=native_dtype,
            compute_dtype="int8",
            accum_dtype="int32",
            weight_scale_dtype="fp32",
            weight_scale_bytes=_FP32_SCALE_BYTES,
            act_scale_dtype="fp32",
        )
    if upper in {"W4A16", "INT4", "AWQ", "GPTQ", "W4A16_AWQ", "W4A16_GPTQ", "W4A16_COMPRESSED",
                 "W8A16_AWQ", "W8A16_GPTQ"}:
        is_int8 = upper.startswith("W8A16")
        return TensorPrecisionABI(
            linear_method="w8a16" if is_int8 else "w4a16",
            input_dtype=native_dtype,
            weight_dtype="int8" if is_int8 else "int4",
            output_dtype=native_dtype,
            compute_dtype=native_dtype,
            accum_dtype="fp32",
            weight_block=(1, _INT4_GROUP_ELEMENTS),
            weight_scale_dtype=native_dtype,
            weight_scale_bytes=int(dtype_bytes(native_dtype)),
        )
    raise ModelingError(f"unknown_checkpoint_quant_tag:{upper}")


_FLOAT_CACHE_DTYPES = {
    "BF16": "bf16", "BFLOAT16": "bf16",
    "FP16": "fp16", "FLOAT16": "fp16",
    "FP32": "fp32", "FLOAT32": "fp32",
}
_STATIC_INT8_CACHE = {"C8", "KV_C8", "INT8", "INT8_SYM", "FAQUANT", "FAKQUANT"}
_FP8_CACHE = {"FP8", "FP8_DYNAMIC", "FP8_E4M3", "FP8_E5M2"}
_MX_CACHE = {"MXFP8", "MXFP8_DYNAMIC", "W8A8_MXFP8"}
_MX_GQA_PACKET_TAGS = frozenset({
    "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
    "MXFP8_KV",
    "MXFP8_PER_CHANNEL",
})


def _cache_dtype(tag: str, native_dtype: str) -> str:
    if tag in {"", "AUTO", "NONE", "FLOAT"}:
        return native_dtype
    if tag in _FLOAT_CACHE_DTYPES:
        return _FLOAT_CACHE_DTYPES[tag]
    if tag in _STATIC_INT8_CACHE or tag == "INT8_DYNAMIC":
        return "int8"
    if tag in _FP8_CACHE or tag in _MX_CACHE or tag in _MX_GQA_PACKET_TAGS:
        return "fp8_e5m2" if tag == "FP8_E5M2" else "fp8_e4m3"
    raise ModelingError(f"unknown_checkpoint_cache_tag:{tag}")


def validate_checkpoint_cache_tags(checkpoint: CheckpointQuantMap, native_dtype: str) -> None:
    for tag in checkpoint.cache_rule.declared_tags:
        _cache_dtype(tag.strip().upper(), native_dtype)


def _plane(name: str, kind: CachePlaneKind, axes: tuple[str, ...], shape: tuple[int, ...],
           dtype: str | DTypeCode, frequency: AllocationFrequency, *, group_axes: tuple[int, ...] = (),
           group_extents: tuple[int, ...] = ()) -> CachePlaneABI:
    return CachePlaneABI(name, kind, axes, shape, shape, parse_dtype_code(dtype), allocation_frequency=frequency,
                         write_trigger="load" if frequency in {"checkpoint", "layer"} else "append",
                         group_axes=group_axes, group_extents=group_extents)


def _mxfp8_page(heads: int, block: int, kd: int, vd: int) -> tuple[CachePlaneABI, ...]:
    group = _MX_BLOCK_ELEMENTS
    pair = _MX_KV_SCALE_VALUES_PER_GROUP
    for value, alignment, axis in ((block, group * pair, "block"), (kd, group * pair, "k_dim"),
                                   (vd, _MX_KV_NZ_DIM_FRAG, "v_dim")):
        if value <= 0 or value % alignment:
            raise ModelingError(f"mxfp8_kv_{axis}_not_aligned:{value}%{alignment}")
    frag = _MX_KV_NZ_DIM_FRAG
    kt = _MX_K_SCALE_NZ_TOKEN_FRAG
    vc = _MX_V_SCALE_NZ_DIM_FRAG
    planes = (
        CachePlaneABI("k_payload", "payload", ("head", "token", "dim"), (heads, block, kd),
                      (heads, kd // frag, block, frag), DTypeCode.FP8_E4M3, layout="PA_NZ", alignment=frag),
        CachePlaneABI("k_scale", "scale", ("head", "token", "group"), (heads, block, kd // group),
                      (heads, block // kt, kd // (group * pair), kt, pair), DTypeCode.FP8_E8M0, layout="PA_NZ",
                      group_axes=(2,), group_extents=(group,), scale_dtype=DTypeCode.FP8_E8M0, alignment=kt),
        CachePlaneABI("v_payload", "payload", ("head", "token", "dim"), (heads, block, vd),
                      (heads, vd // frag, block, frag), DTypeCode.FP8_E4M3, layout="PA_NZ", alignment=frag),
        CachePlaneABI("v_scale", "scale", ("head", "dim", "block_group"), (heads, vd, block // group),
                      (heads, vd // vc, block // (group * pair), vc, pair), DTypeCode.FP8_E8M0, layout="PA_NZ",
                      group_axes=(2,), group_extents=(group,), scale_dtype=DTypeCode.FP8_E8M0, alignment=vc,
                      write_trigger="page_reassign"),
    )
    offset = 0
    pitch = sum(p.exact_bytes() for p in planes)
    packet = []
    for plane in planes:
        packet.append(replace(plane, offset_in_page=offset, page_pitch=pitch))
        offset += plane.exact_bytes()
    return tuple(packet)


def _cache_scale_family(tag: str) -> str:
    upper = tag.strip().upper()
    if upper in _MX_CACHE or upper in _MX_GQA_PACKET_TAGS:
        return "mx"
    if upper in _FP8_CACHE:
        return "fp8"
    if upper in _STATIC_INT8_CACHE or upper == "INT8_DYNAMIC":
        return "int8"
    return "float"


def _effective_cache_scale_dtype(
    tag: str,
    global_tag: str,
    declared_scale: str,
    default_scale: str,
) -> str:
    if tag in _MX_CACHE:
        return "e8m0"
    if declared_scale and (
        not global_tag.strip()
        or _cache_scale_family(tag) == _cache_scale_family(global_tag)
    ):
        return declared_scale
    return default_scale


def _resolve_gqa_kv_planes(plan: LayerPlan, tag: str, rule: CacheQuantRule, native_dtype: str,
                           heads: int, tp: int, block: int) -> tuple[CachePlaneABI, ...]:
    kd, vd = plan.head_dim, plan.v_head_dim or plan.head_dim
    if tag in _MX_GQA_PACKET_TAGS:
        return _mxfp8_page(heads, block, kd, vd)
    dtype = _cache_dtype(tag, native_dtype)
    sides = (("k", kd), ("v", vd))
    if (tag in {"", "AUTO", "NONE", "FLOAT"} or tag in _FLOAT_CACHE_DTYPES) and kd == vd:
        return (_plane("kv_payload", "payload", ("kv", "head", "token", "dim"),
                       (2, heads, block, kd), dtype, "page"),)
    planes = [_plane(f"{side}_payload", "payload", ("head", "token", "dim"),
                     (heads, block, width), dtype, "page") for side, width in sides]
    if tag in _STATIC_INT8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        offset = rule.kv_offset_dtype or "int8"
        aux_kinds: tuple[tuple[CachePlaneKind, str], ...] = (("scale", scale), ("offset", offset))
        for kind, dt in aux_kinds:
            if dt != "none":
                planes.extend(_plane(f"{side}_{kind}", kind, ("head", "dim"), (heads, width),
                                     dt, "checkpoint") for side, width in sides)
        if tag == "FAQUANT":
            q_heads = max(1, plan.num_heads // tp)
            planes.append(_plane("q_scale", "scale", ("head", "dim"), (q_heads, kd), scale, "layer"))
    elif tag in _FP8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        planes.extend(_plane(f"{side}_scale", "scale", ("tensor",), (1,), scale,
                             "checkpoint") for side, _ in sides)
    elif tag in _MX_CACHE or tag == "INT8_DYNAMIC":
        scale = _effective_cache_scale_dtype(
            tag, rule.kv_tag, rule.kv_scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
        )
        for side, width in sides:
            group = _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else width
            groups = (width + group - 1) // group
            planes.append(_plane(f"{side}_scale", "scale", ("head", "group"), (heads, groups),
                                 scale, "token", group_axes=(1,), group_extents=(group,)))
    return tuple(planes)


def _resolve_mla_cache_planes(plan: LayerPlan, tag: str, rule: CacheQuantRule,
                              native_dtype: str) -> tuple[CachePlaneABI, ...]:
    width = plan.cache_row_elements
    rope = plan.qk_rope_head_dim
    latent = width - rope
    if latent < 0:
        raise ModelingError(f"cache_suffix_exceeds_row_width:{rope}>{width}")
    dtype = _cache_dtype(tag, native_dtype)
    planes = [_plane("mla_latent", "payload", ("dim",), (latent,), dtype, "token")]
    if tag in _STATIC_INT8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        planes.append(_plane("mla_latent_scale", "scale", ("kv_head",), (1,),
                             scale, "checkpoint"))
        if rule.kv_offset_dtype and rule.kv_offset_dtype != "none":
            planes.append(_plane("mla_latent_offset", "offset", ("kv_head",), (1,),
                                 rule.kv_offset_dtype, "checkpoint"))
    elif tag in _MX_CACHE or tag in _FP8_CACHE or tag == "INT8_DYNAMIC":
        group = _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else _MLA_SCALE_GROUP_SIZE
        groups = (latent + group - 1) // group
        scale = _effective_cache_scale_dtype(
            tag, rule.kv_tag, rule.kv_scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
        )
        planes.append(_plane("mla_latent_scale", "scale", ("group",), (groups,), scale, "token",
                             group_axes=(0,), group_extents=(group,)))
    if rope:
        rope_dtype = dtype if tag in _FLOAT_CACHE_DTYPES else native_dtype
        planes.append(_plane("mla_rotary", "suffix", ("dim",), (rope,), rope_dtype, "token"))
    return tuple(planes)


def _resolve_index_cache_planes(tag: str, native_dtype: str, width: int,
                                scale_dtype: str, global_tag: str = "") -> tuple[CachePlaneABI, ...]:
    dtype = _cache_dtype(tag, native_dtype)
    payload = _plane("index_k", "payload", ("dim",), (width,), dtype, "token")
    if tag in {"", "AUTO", "NONE", "FLOAT"} or tag in _FLOAT_CACHE_DTYPES:
        return (payload,)
    scale = _effective_cache_scale_dtype(
        tag, global_tag, scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
    )
    groups = (width + _MX_BLOCK_ELEMENTS - 1) // _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else 1
    return payload, _plane("index_k_scale", "scale", ("group",), (groups,), scale, "token")


def _resolve_recurrent_cache_abi(
    plan: LayerPlan,
    parallel: ParallelSpec,
    *,
    native_id: int,
    role: str,
    phase: str,
    ckpt_digest: str,
    scope: CacheScope,
    kda_parallel_axis: str,
    stage: int,
) -> CacheStateABI:
    """Resolve sharded recurrent state + convolution history planes for GDN/KDA layers."""
    attn = str(plan.attention or "").lower()
    use_pcp = attn == "kda" and parallel.pcp > 1 and kda_parallel_axis == "tp_x_pcp"
    shard_div = parallel.tp * (parallel.pcp if use_pcp else 1)
    shard_axis = "tp_x_pcp" if use_pcp else "tp"
    v_heads = max(1, int(plan.linear_value_heads or plan.linear_heads or 1))
    local_heads = max(1, v_heads // shard_div)
    v_dim = max(1, int(plan.linear_head_dim or _DEFAULT_LINEAR_HEAD_DIM))
    k_dim = max(1, int(plan.linear_key_head_dim or v_dim))
    rec_dtype = _text(plan.recurrent_state_dtype, "recurrent_state_dtype_required").lower()
    rec_bytes = int(math.ceil(local_heads * k_dim * v_dim * dtype_bytes(rec_dtype)))

    raw_conv_k = int(plan.conv_kernel) if plan.conv_kernel is not None else _DEFAULT_CONV_KERNEL_SIZE
    has_conv = raw_conv_k >= _MIN_CONV_KERNEL_SIZE and not (
        plan.conv_state_elements is not None and int(plan.conv_state_elements) == 0 and raw_conv_k <= 1
    )
    history_slots = max(0, raw_conv_k - 1) if has_conv else 0
    rec_plane = CachePlaneABI(
        plane_id="recurrent_state",
        plane_kind="payload",
        logical_axes=("head", "k_dim", "v_dim"),
        logical_shape=(local_heads, k_dim, v_dim),
        physical_shape=(local_heads, k_dim, v_dim),
        dtype=parse_dtype_code(rec_dtype),
        layout="ND",
        allocation_frequency="request_slot",
        write_trigger="accepted_commit",
        bytes_per_unit=rec_bytes,
    )
    if has_conv:
        conv_w = int(plan.conv_width or (plan.conv_state_elements // max(1, history_slots)) or 0)
        local_conv_w = max(1, conv_w // shard_div) if conv_w > 0 else max(1, local_heads * v_dim)
        conv_dtype = _text(plan.conv_state_dtype, "conv_state_dtype_required").lower()
        conv_bytes = int(math.ceil(local_conv_w * history_slots * dtype_bytes(conv_dtype)))
        planes: tuple[CachePlaneABI, ...] = (
            rec_plane,
            CachePlaneABI(
                plane_id="conv_history",
                plane_kind="payload",
                logical_axes=("channel", "history_slot"),
                logical_shape=(local_conv_w, history_slots),
                physical_shape=(local_conv_w, history_slots),
                dtype=parse_dtype_code(conv_dtype),
                layout="ND",
                offset_in_page=rec_bytes,
                allocation_frequency="request_slot",
                write_trigger="append",
                bytes_per_unit=conv_bytes,
            ),
        )
    else:
        planes = (rec_plane,)

    return CacheStateABI(
        scope=scope,
        native_layer=native_id,
        component_role="recurrent_state",
        producer_key=f"{scope}.l{native_id}.recurrent_state",
        planes=planes,
        phase=parse_execution_phase(phase),
        deployment_role=parse_deployment_role(role),
        checkpoint_digest=ckpt_digest,
        recipe_abi_id=f"{attn}_recurrent_state",
        history_slots=history_slots,
        placement=CachePlacementRule(
            pp_stage=stage, token_ownership_axis="none",
            replication_factor=1,
            state_shard_axis=shard_axis,
        ),
    )


def _cache_scope(plan: LayerPlan) -> CacheScope:
    if plan.scope in {"target", "body"}:
        return "target"
    if plan.scope in {"draft", "mtp", "dspark", "standalone_draft"}:
        return "draft"
    raise ModelingError(f"cache_state_scope_invalid:{plan.scope}")


def _cache_placement(plan: LayerPlan, parallel: ParallelSpec, stage: int) -> CachePlacementRule:
    gqa = plan.attention in {"gqa", "projection_only"}
    heads = plan.num_kv_heads or plan.num_heads or 1
    replication = max(1, parallel.tp // heads) if gqa else 1
    gather = parallel.dcp_tp_gather
    if gqa:
        if replication == 1:
            gather = 1
        elif replication % gather:
            raise ModelingError(f"cp_exceeds_gqa_decode_domain:tp={parallel.tp},kv_heads={heads}")
    striped = parallel.dcp_pcp_factor * gather * parallel.dcp_dp_width > 1
    return CachePlacementRule(
        pp_stage=stage, token_ownership_axis="cp_striped" if striped else "replicated",
        replication_factor=replication, head_range=Slot.of((0, local_kv_heads(heads, parallel.tp))) if gqa else Slot(),
        state_shard_axis="tp" if gqa else "",
    )


def _pp_stage_map_for_layers(
    layers: tuple[LayerPlan, ...],
    parallel: ParallelSpec,
    *,
    pp_layer_partition: Slot[Sequence[int]] = EMPTY_SLOT,
    total_layers: Slot[int] = EMPTY_SLOT,
) -> tuple[Slot[tuple[int, ...]], int, int]:
    """Build per-layer PP stage map matching ``layer_stage_map`` without catalog imports."""
    pp = max(1, int(parallel.pp))
    target_count = (
        max(1, total_layers.value)
        if total_layers.present
        else max(1, sum(1 for plan in layers if _cache_scope(plan) == "target"))
    )
    if (partition := pp_layer_partition.value_or(())):
        part = tuple(int(v) for v in partition)
        if len(part) != pp or sum(part) != target_count or any(v < 0 for v in part):
            raise ModelingError(f"pp_partition_layers:{sum(part)}!={target_count}")
        stage_map = tuple(s for s, count in enumerate(part) for _ in range(count))
        return Slot.of(stage_map), pp, target_count
    return EMPTY_SLOT, pp, target_count


def validate_index_cache_page_geometry(
    manager_block_size: int,
    kernel_block_size: int,
    *,
    require_v1_bounds: bool = True,
) -> int:
    """Validate manager-block vs index-kernel-page geometry and return pages per manager block."""
    mgr = _pos_int(manager_block_size, "index_manager_block_size_invalid")
    kern = _pos_int(kernel_block_size, "index_kernel_block_size_invalid")
    if require_v1_bounds and (
        kern % INDEX_KERNEL_BLOCK_ALIGN != 0
        or kern < INDEX_KERNEL_BLOCK_ALIGN
        or kern > INDEX_KERNEL_BLOCK_MAX
    ):
        raise ModelingError(f"index_kernel_block_size_unsupported:{kern}")
    if mgr % kern != 0:
        raise ModelingError(f"index_manager_block_not_divisible_by_kernel_block:{mgr}%{kern}")
    return mgr // kern


def align_manager_block_size(
    minimum_rows: int,
    kernel_block_size: int,
    *,
    base_block_size: int = 0,
) -> int:
    """Smallest multiple of ``kernel_block_size`` covering both ``minimum_rows`` and ``base_block_size``."""
    kern = _pos_int(kernel_block_size, "index_kernel_block_size_invalid")
    min_rows = _nonneg_int(minimum_rows, "index_manager_min_rows_invalid")
    base = _nonneg_int(base_block_size, "index_manager_base_block_invalid")
    target = max(min_rows, base, kern)
    return ((target + kern - 1) // kern) * kern


def expand_manager_block_ids(
    manager_block_ids: Sequence[int],
    *,
    manager_block_size: int,
    kernel_block_size: int,
) -> tuple[int, ...]:
    """Expand allocator manager block IDs into contiguous physical kernel-page IDs."""
    pages = validate_index_cache_page_geometry(
        manager_block_size, kernel_block_size, require_v1_bounds=False,
    )
    out: list[int] = []
    for raw_id in manager_block_ids:
        block_id = _nonneg_int(raw_id, "index_manager_block_id_invalid")
        base_page = block_id * pages
        out.extend(range(base_page, base_page + pages))
    return tuple(out)


def expand_manager_block_table(
    block_table: Sequence[Sequence[int]],
    *,
    manager_block_size: int,
    kernel_block_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Expand a 2D ``[requests, manager_blocks]`` block table to physical kernel-page IDs."""
    return tuple(
        expand_manager_block_ids(
            row,
            manager_block_size=manager_block_size,
            kernel_block_size=kernel_block_size,
        )
        for row in block_table
    )


def resolve_checkpoint_cache_abis(
    layers: tuple[LayerPlan, ...],
    checkpoint: CheckpointQuantMap,
    parallel: ParallelSpec,
    native_dtype: str,
    *,
    role: str,
    phase: str,
    kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE,
    index_kernel_block_size: Slot[int] = EMPTY_SLOT,
    cp_interleave_size: Slot[int] = EMPTY_SLOT,
    kda_parallel_axis: Literal["tp", "tp_x_pcp"] = "tp_x_pcp",
    stage: Slot[int] = EMPTY_SLOT,
    pp_layer_partition: Slot[Sequence[int]] = EMPTY_SLOT,
    total_layers: Slot[int] = EMPTY_SLOT,
    default_kv_tag: str = "",
    default_index_tag: str = "",
    kv_tag_override_explicit: bool = False,
    index_tag_override_explicit: bool = False,
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    """Instantiate storage at the native producer and attach same-scope consumers."""
    block = _pos_int(kv_block_size, "cache_state_kv_block_invalid")
    idx_kernel_block = (
        block if not index_kernel_block_size.present
        else _pos_int(index_kernel_block_size.value, "cache_state_kernel_block_invalid")
    )
    if index_kernel_block_size.present:
        validate_index_cache_page_geometry(block, idx_kernel_block, require_v1_bounds=False)
    interleave = block if not cp_interleave_size.present else _pos_int(cp_interleave_size.value, "cache_state_cp_interleave_invalid")
    if kda_parallel_axis not in {"tp", "tp_x_pcp"}:
        raise ModelingError(f"kda_parallel_axis_invalid:{kda_parallel_axis}")
    digest = checkpoint.digest()
    rule = checkpoint.cache_rule
    fallback_kv = str(default_kv_tag or "").strip().upper()
    fallback_idx = str(default_index_tag or "").strip().upper()
    explicit_kv = bool(kv_tag_override_explicit and fallback_kv and fallback_kv not in {"AUTO", "NONE"})
    explicit_idx = bool(index_tag_override_explicit and fallback_idx and fallback_idx not in {"AUTO", "NONE"})
    stage_map, pp, target_count = _pp_stage_map_for_layers(
        layers, parallel, pp_layer_partition=pp_layer_partition, total_layers=total_layers,
    )
    last_stage = pp - 1

    def stage_for(plan: LayerPlan, scope: CacheScope) -> int:
        if stage.present:
            return stage.value
        if scope == "draft":
            return last_stage
        if pp <= 1:
            return 0
        idx = max(0, int(plan.index))
        if stage_map.present:
            return stage_map.value[idx] if idx < len(stage_map.value) else last_stage
        return min(last_stage, idx * pp // target_count)

    native_ids = {(_cache_scope(p), p.index): p.native_layer_id if p.native_layer_id >= 0 else p.index
                  for p in layers}

    def owner_id(scope: CacheScope, owner: int, native: int) -> int:
        return native_ids.get((scope, owner), owner) if owner >= 0 else native

    consumers: dict[tuple[CacheScope, int, str], list[str]] = {}
    for plan in layers:
        scope = _cache_scope(plan)
        native = native_ids[scope, plan.index]
        for component, owner in (("kv", plan.kv_owner_layer_id), ("index_k", plan.index_k_owner_layer_id)):
            if component == "index_k" and not plan.indexer:
                continue
            producer = owner_id(scope, owner, native)
            if producer != native:
                consumers.setdefault((scope, producer, component), []).append(f"{scope}.l{native}.{component}_consumer")

    kv_abis = []
    idx_abis = []
    rec_abis = []
    resolved_phase = parse_execution_phase(phase)
    resolved_role = parse_deployment_role(role)
    for plan in layers:
        scope = _cache_scope(plan)
        native = native_ids[scope, plan.index]
        layer_stage = stage_for(plan, scope)
        if plan.attention in _LINEAR_ATTENTION_KINDS:
            rec_abis.append(_resolve_recurrent_cache_abi(
                plan, parallel, native_id=native, role=role, phase=phase, ckpt_digest=digest,
                scope=scope, kda_parallel_axis=kda_parallel_axis, stage=layer_stage,
            ))
            continue
        if plan.cache_kind == "none":
            continue
        placement = _cache_placement(plan, parallel, layer_stage)
        ratio = max(1, plan.compress_ratio)
        owns_kv = owner_id(scope, plan.kv_owner_layer_id, native) == native
        windowed_mla = plan.attention == "mla" and plan.cache_kind == "window_compressed"
        if owns_kv or windowed_mla:
            tag = (
                fallback_kv
                if explicit_kv
                else (rule.kv_tag_for_layer(Slot.of(native), scope=scope).strip() or fallback_kv).upper()
            )
            components: list[CacheComponentRole]
            if plan.attention == "mla":
                planes = _resolve_mla_cache_planes(plan, tag, rule, native_dtype)
                components = ["window_kv"] if windowed_mla else ["mla_latent"]
                if windowed_mla and owns_kv and plan.owns_long_kv:
                    components.append("compressed_kv")
            else:
                heads = local_kv_heads(plan.num_kv_heads or plan.num_heads or 1, parallel.tp)
                planes = _resolve_gqa_kv_planes(plan, tag, rule, native_dtype, heads, parallel.tp, block)
                components = ["kv_combined"]
            for component in components:
                shared = () if component == "window_kv" else tuple(consumers.get((scope, native, "kv"), ()))
                kv_abis.append(CacheStateABI(
                    scope=scope, native_layer=native, phase=resolved_phase, deployment_role=resolved_role,
                    checkpoint_digest=digest, kv_block_size=block, kernel_block_size=block,
                    cp_interleave_size=interleave, placement=placement,
                    component_role=component, producer_key=f"{scope}.l{native}.{component}",
                    planes=planes, window=Slot.of(plan.window) if plan.window and component != "compressed_kv" else Slot(),
                    compression_ratio=1 if component == "window_kv" else ratio, consumer_keys=shared,
                ))
        if (plan.indexer or plan.owns_index_k) and owner_id(scope, plan.index_k_owner_layer_id, native) == native:
            pool = max(1, plan.index_kpool)
            idx_tag = (
                fallback_idx
                if explicit_idx
                else (rule.index_tag_for_layer(Slot.of(native), scope=scope).strip() or fallback_idx).upper()
            )
            idx_abis.append(CacheStateABI(
                scope=scope, native_layer=native, phase=resolved_phase, deployment_role=resolved_role,
                checkpoint_digest=digest, kv_block_size=block, kernel_block_size=idx_kernel_block,
                cp_interleave_size=interleave, placement=placement,
                component_role="index_k", producer_key=f"{scope}.l{native}.index_k",
                planes=_resolve_index_cache_planes(
                    idx_tag, native_dtype, plan.index_dim, rule.index_scale_dtype, rule.index_tag,
                ),
                compression_ratio=ratio, pooling_ratio=pool, tail_slots=2 * pool if pool > 1 else 0,
                consumer_keys=tuple(consumers.get((scope, native, "index_k"), ())),
            ))
    return tuple(kv_abis), tuple(idx_abis), tuple(rec_abis)


__all__ = [
    "ARCHIVED_A2_SKUS",
    "STAGE_E_ACTIVE_SKUS",
    "STAGE_E_CANONICAL_QUANT_CLASSES",
    "STAGE_E_OFFICIAL_TRACK_PINS",
    "UNSUPPORTED_EFFECTIVE_QUANT_CLASSES",
    "AdmissionCommitment",
    "AdmissionDecision",
    "CertificationScope",
    "CertificationStatus",
    "FiveTupleKey",
    "FiveTupleLedgerEntry",
    "ProvenanceTier",
    "SealedFiveTupleLedger",
    "SimulationAdmissionMode",
    "StackReleasePin",
    "compute_model_checkpoint_fingerprint",
    "evaluate_five_tuple_admission",
    "is_archived_a2_sku",
    "is_supported_effective_quant_class",
    "load_five_tuple_ledger",
    "DEFAULT_INDEX_KERNEL_BLOCK_SIZE",
    "INDEX_KERNEL_BLOCK_ALIGN",
    "INDEX_KERNEL_BLOCK_MAX",
    "align_manager_block_size",
    "compile_selector_lowering_policy",
    "expand_manager_block_ids",
    "expand_manager_block_table",
    "resolve_checkpoint_cache_abis",
    "resolve_checkpoint_tensor_abi",
    "resolve_synthetic_preset_tag",
    "validate_index_cache_page_geometry",
    "ALLOCATION_FREQUENCIES",
    "CACHE_COMPONENT_ROLES",
    "CACHE_PLANE_KINDS",
    "CACHE_SCOPES",
    "CAPTURE_FALLBACKS",
    "CAPTURE_MODES",
    "CAPTURE_MODE_TO_RUNTIME",
    "CAPTURE_UNITS",
    "FRAMEWORK_REWRITE_KINDS",
    "MANIFEST_BINDING_STATES",
    "MEMORY_TIERS",
    "PD_TRANSFER_MODES",
    "PD_TRANSPORT_KINDS",
    "PREEMPTION_POLICIES",
    "REWRITE_TRACKS",
    "STACK_ADAPTER_PROTOCOL_VERSION",
    "STACK_OPTIMIZATION_MODES",
    "STACK_TRACKS",
    "SYNTHESIS_READINESS_CLASSES",
    "TOKEN_OWNERSHIP_AXES",
    "WORKLOAD_DOMAINS",
    "WORK_UNIT_KINDS",
    "WRITE_TRIGGERS",
    "AllocationFrequency",
    "CacheComponentRole",
    "CachePlacementRule",
    "CachePlaneABI",
    "CachePlaneKind",
    "CacheScope",
    "CacheStateABI",
    "CaptureBucketRule",
    "CaptureFallback",
    "CaptureMode",
    "CaptureUnit",
    "FrameworkRewriteKind",
    "IterationDecision",
    "IterationSchedulerState",
    "LaunchConfigCodec",
    "LaunchConfigIngress",
    "ManifestBinding",
    "ManifestBindingState",
    "MemoryTier",
    "PdKvTransferSpec",
    "PdConnectorProtocol",
    "PdLayerTransferEdge",
    "PdTransferMode",
    "PdTransportKind",
    "PdTransportPath",
    "PdReleasePolicy",
    "PiecewiseSplitPoint",
    "PostAcceptCommitSpec",
    "PreemptionPolicy",
    "PreparedWeightSpec",
    "RecipeLoweringBinding",
    "ResolvedStackOptions",
    "RewriteTrack",
    "RuntimeQuantPlan",
    "RuntimeStackAdapter",
    "SchedulerDone",
    "SchedulingContract",
    "StackCapabilitySpec",
    "StackLoweringPlan",
    "StackOptimizationMode",
    "StackTrack",
    "StackTrackSpec",
    "StarsSubmitPolicy",
    "StreamLaneBudget",
    "StreamOverlapPolicy",
    "StreamSyncEdge",
    "TokenOwnershipAxis",
    "WaitForEvent",
    "WorkUnitKind",
    "WorkloadDomain",
    "WriteTrigger",
]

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
class StackDefaultTrack(Protocol):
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
