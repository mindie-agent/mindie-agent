# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stack shared enums, scalar validators, and Stage-E five-tuple admission contracts.

[Role] Own L0 stack domain enums, deterministic hashing helpers, five-tuple ledger
  verification, and checkpoint fingerprinting.
[Invariants] Zero inference-engine implementation imports; pure deterministic L0 contracts.
[Timeouts & Locks] Reads one local sealed JSON ledger snapshot; no locks.
[Side-Effect Policy] Caches verified ledger snapshots by content.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias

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
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot

from .common import ModelingError
from .json_codec import FrozenJsonValue, freeze_json_pairs
from .json_wire import (
    decode_json_object,
    encode_json,
    is_wire_null,
    project_json,
    wire_array,
    wire_mapping,
)
from .model import LayerPlan, ModelSpec
from .model_types import LayerSequence
from .operators import KernelReadiness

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
    if model.fact_model_type:
        architecture = model.fact_model_type
    elif model.source_model_type:
        architecture = model.source_model_type
    else:
        architecture = model.attention
    return _sha256_payload({
        "schema": "mindie-sim.model-checkpoint-fingerprint/1",
        "architecture": architecture,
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

FULL_CAPTURE_PHASES = _FULL_CAPTURE_PHASES
req_str = _req_str
nonneg_int = _nonneg_int
pos_int = _pos_int
nonneg_float = _nonneg_float
int_tuple = _int_tuple
freeze_pairs = _freeze_pairs
sha256_payload = _sha256_payload
