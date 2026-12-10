# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage-E workload identity and executable admission commitments."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

__all__ = [
    "ARCHIVED_A2_SKUS",
    "STAGE_E_ACTIVE_SKUS",
    "STAGE_E_CANONICAL_QUANT_CLASSES",
    "STAGE_E_OFFICIAL_TRACK_PINS",
    "UNSUPPORTED_EFFECTIVE_QUANT_CLASSES",
    "AdmissionCommitment",
    "CertificationScope",
    "CertificationStatus",
    "FiveTupleKey",
    "ProvenanceTier",
    "SimulationAdmissionMode",
    "StackReleasePin",
    "is_archived_a2_sku",
    "is_supported_effective_quant_class",
    "is_valid_nonzero_sha256",
]


class ProvenanceTier(StrEnum):
    SEALED_SIMULATION = "SEALED_SIMULATION"
    UNCERTIFIED_STRUCTURAL_PROBE = "UNCERTIFIED_STRUCTURAL_PROBE"
    LEGACY_A2_ARCHIVED = "LEGACY_A2_ARCHIVED"
    THEORETICAL_UPPER_BOUND = "THEORETICAL_UPPER_BOUND"
    DIAGNOSTIC_UNSEALED = "DIAGNOSTIC_UNSEALED"


class SimulationAdmissionMode(StrEnum):
    CERTIFIED_SHIPPING = "certified_shipping"
    UNCERTIFIED_STRUCTURAL_PROBE = "uncertified_structural_probe"


class CertificationStatus(StrEnum):
    CERTIFIED = "CERTIFIED"
    LOCKED = "LOCKED"
    LEGACY_A2_ARCHIVED = "LEGACY_A2_ARCHIVED"


class StackReleasePin(StrEnum):
    ASCEND_V0340RC1 = "v0.34.0rc1@f76408ca"
    ASCEND_NIGHTLY = "nightly-main@a28bbccfd"
    ASCEND_QWEN4_PREVIEW = "qwen4-35b-a3b@cd01a021"  # Qwen4MoeForConditionalGeneration only
    IDEAL_TARGET = "ideal-target"


STAGE_E_CANONICAL_QUANT_CLASSES: frozenset[str] = frozenset({
    "bf16", "bf16_glm", "fp16", "fp32",
    "w8a8", "w8a8_static", "w8a8_dynamic", "w8a8_mix", "w8a8_int8", "w8a8_c8", "w8a8c8", "w8a8_dynamic_c8",
    "w8a16", "w4a8", "w4a8_dynamic", "w4a8_int8", "w4a8c8", "w4a8_mxfp",
    "w4a4", "w4a4_dynamic", "w4a4_flatquant_dynamic", "w4a4_mxfp4",
    "fp8", "fp8_dynamic", "fp8_experts", "mxfp8", "mxfp8_mxfp4",
    "w8a8_mxfp", "w8a8_mxfp8", "w8a8_mxfp8+w4a8_mxfp",
    "mxfp4", "mxfp4_all", "mxfp4_experts", "mxfp4_routed_only", "nvfp4",
})
UNSUPPORTED_EFFECTIVE_QUANT_CLASSES: frozenset[str] = frozenset({
    "auto", "auto_va", "w4a16", "int4", "awq", "gptq",
    "w4a16_awq", "w4a16_gptq", "w4a16_compressed",
})
ARCHIVED_A2_SKUS: frozenset[str] = frozenset({
    "Ascend910B", "Ascend910B1", "Ascend910B2", "Ascend910B2C", "Ascend910B3", "Ascend910B4",
    "Ascend910B4-1", "910b", "910b1", "910b2", "910b2c", "910b3", "910b4", "910b4-1",
    "910b4-64g", "a2", "a2-64g", "a2-8p", "800i-a2", "800i-a2-64g",
})
STAGE_E_ACTIVE_SKUS: frozenset[str] = frozenset({
    "Ascend910_9362", "Ascend910_9382", "Ascend950DT_9582", "Ascend950PR_9579",
})
STAGE_E_OFFICIAL_TRACK_PINS: Mapping[StackReleasePin, str] = MappingProxyType({
    StackReleasePin.ASCEND_V0340RC1: "9.3.0.P257",
    StackReleasePin.ASCEND_NIGHTLY: "9.3.0.P253",
    StackReleasePin.ASCEND_QWEN4_PREVIEW: "9.3.0.P253",
})

_CACHE_PRECISION_CLASSES = frozenset({"bf16", "fp16", "fp32", "c8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "turboquant_4bit_nc"})

_ARCHIVED_A2_NAMES = frozenset(sku.casefold().removeprefix("ascend") for sku in ARCHIVED_A2_SKUS)


def is_supported_effective_quant_class(quant_class: str) -> bool:
    weight, *cache = quant_class.strip().casefold().split("+")
    return weight in STAGE_E_CANONICAL_QUANT_CLASSES and all(
        part in STAGE_E_CANONICAL_QUANT_CLASSES
        or (part.partition("_")[0] in {"kv", "index", "handoff"} and part.partition("_")[2] in _CACHE_PRECISION_CLASSES)
        for part in cache
    )


def is_archived_a2_sku(sku: str) -> bool:
    return "".join(sku.split()).casefold().removeprefix("ascend") in _ARCHIVED_A2_NAMES


def is_valid_nonzero_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
        and any(c != "0" for c in value)
    )


def _canonical_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class CertificationScope:
    parallel_topology: str
    phase: Literal["prefill", "decode", "mixed"]
    capture_mode: str
    feature_flags: tuple[str, ...]
    verified_layers: int
    batch_range: tuple[int, int]
    context_len_range: tuple[int, int]
    decode_len_range: tuple[int, int]
    prefill_len_range: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if not isinstance(self.parallel_topology, str) or not self.parallel_topology.strip():
            raise ValueError("parallel_topology must be non-empty")
        if self.phase not in ("prefill", "decode", "mixed"):
            raise ValueError("phase must be prefill, decode, or mixed")
        if not isinstance(self.capture_mode, str) or re.fullmatch(r"[a-z][a-z0-9_]*", self.capture_mode) is None:
            raise ValueError("capture_mode must be a lowercase identifier matching [a-z][a-z0-9_]*")
        if (
            not isinstance(self.feature_flags, tuple)
            or any(not isinstance(flag, str) or not flag.strip() for flag in self.feature_flags)
            or self.feature_flags != tuple(sorted(set(self.feature_flags)))
        ):
            raise ValueError("feature_flags must be sorted, unique, non-empty feature IDs")
        if type(self.verified_layers) is not int or self.verified_layers < 1:
            raise ValueError("verified_layers must be a positive integer")
        for field, bounds, minimum in (
            ("batch_range", self.batch_range, 1),
            ("context_len_range", self.context_len_range, 0),
            ("decode_len_range", self.decode_len_range, 0),
            ("prefill_len_range", self.prefill_len_range, 0),
        ):
            if (
                not isinstance(bounds, tuple)
                or len(bounds) != 2
                or any(type(bound) is not int for bound in bounds)
                or not minimum <= bounds[0] <= bounds[1]
            ):
                raise ValueError(f"{field} must be an ordered pair of integers >= {minimum}")

    def canonical_dict(self) -> dict[str, object]:
        return {
            "parallel_topology": self.parallel_topology,
            "phase": self.phase,
            "capture_mode": self.capture_mode,
            "feature_flags": list(self.feature_flags),
            "verified_layers": self.verified_layers,
            "batch_range": list(self.batch_range),
            "context_len_range": list(self.context_len_range),
            "decode_len_range": list(self.decode_len_range),
            "prefill_len_range": list(self.prefill_len_range),
        }

    def scope_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.canonical_dict()).encode("ascii")).hexdigest()

    def contains_workload(
        self, batch: int, context_len: int, decode_len: int, phase: str, capture_mode: str,
        parallel_topology: str, feature_flags: tuple[str, ...], layers: int, *, prefill_len: int = 0,
    ) -> bool:
        """Match the certified execution identity and inclusive workload limits."""
        return (
            phase == self.phase
            and capture_mode == self.capture_mode
            and parallel_topology == self.parallel_topology
            and feature_flags == self.feature_flags
            and all(type(value) is int for value in (batch, context_len, decode_len, layers, prefill_len))
            and self.batch_range[0] <= batch <= self.batch_range[1]
            and self.context_len_range[0] <= context_len <= self.context_len_range[1]
            and self.decode_len_range[0] <= decode_len <= self.decode_len_range[1]
            and self.prefill_len_range[0] <= prefill_len <= self.prefill_len_range[1]
            and 1 <= layers <= self.verified_layers
        )


@dataclass(frozen=True, slots=True)
class FiveTupleKey:
    family: str
    model_checkpoint_fingerprint: str
    effective_quant_class: str
    hw_sku: str
    stack_pin_and_cann: str
    scope: CertificationScope

    def __post_init__(self) -> None:
        for field, value in (
            ("family", self.family),
            ("model_checkpoint_fingerprint", self.model_checkpoint_fingerprint),
            ("effective_quant_class", self.effective_quant_class),
            ("hw_sku", self.hw_sku),
            ("stack_pin_and_cann", self.stack_pin_and_cann),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty")
        if not isinstance(self.scope, CertificationScope):
            raise ValueError("scope must be a CertificationScope")

    def canonical_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "model_checkpoint_fingerprint": self.model_checkpoint_fingerprint,
            "effective_quant_class": self.effective_quant_class,
            "hw_sku": self.hw_sku,
            "stack_pin_and_cann": self.stack_pin_and_cann,
            "scope": self.scope.canonical_dict(),
        }

    def canonical_key_str(self) -> str:
        return _canonical_json(self.canonical_dict())

    def key_sha256(self) -> str:
        return hashlib.sha256(self.canonical_key_str().encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class AdmissionCommitment:
    admission_mode: SimulationAdmissionMode
    provenance_tier: ProvenanceTier
    five_tuple_key: FiveTupleKey | None
    scope_sha256: str
    ledger_sha256: str
    schema_version: Literal["mindie.stage_e_admission/1"] = "mindie.stage_e_admission/1"

    def __post_init__(self) -> None:
        if self.schema_version != "mindie.stage_e_admission/1":
            raise ValueError("invalid Stage-E admission schema version")
        if not isinstance(self.admission_mode, SimulationAdmissionMode):
            raise ValueError("invalid admission mode")
        if not isinstance(self.provenance_tier, ProvenanceTier):
            raise ValueError("invalid provenance tier")
        if self.provenance_tier == ProvenanceTier.DIAGNOSTIC_UNSEALED:
            raise ValueError("diagnostic provenance cannot form an executable commitment")
        certified = self.admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        if certified != (self.provenance_tier == ProvenanceTier.SEALED_SIMULATION):
            raise ValueError("admission mode and provenance tier disagree")
        key = self.five_tuple_key
        if key is None and certified:
            raise ValueError("certified shipping requires a five-tuple key")
        if not is_valid_nonzero_sha256(self.scope_sha256) or not is_valid_nonzero_sha256(self.ledger_sha256):
            raise ValueError("scope and ledger must have non-zero lowercase SHA-256 digests")
        if key is not None and (
            not isinstance(key, FiveTupleKey) or key.scope.scope_sha256() != self.scope_sha256
        ):
            raise ValueError("five-tuple scope digest does not match the commitment")
