# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Primitive units and input parsing.

[Role] Common numerical contracts independent of device vendors.
[Invariants] Units and declared precision are explicit.
[Timeouts & Locks] Pure arithmetic and validation.
[Side-Effect Policy] No I/O or mutable global state.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from typing import Protocol, TypeAlias, TypedDict

from mindie_agent.sim.ir.bindings import ModelingError as ModelingError
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

_CASE_PROVENANCE_FIELDS = (
    "source", "revision", "commit", "git_commit", "source_sha", "name",
    "description",
)

_IGNORED_DOCUMENT_FIELDS = {
    "metadata", "notes", "assumptions",
}

_DTYPE_BYTES = {
    "fp32": 4.0, "float32": 4.0, "bf16": 2.0, "bfloat16": 2.0, "fp16": 2.0,
    "float16": 2.0, "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e4m3fn": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "uint8": 1.0, "w8a8": 1.0, "int4": 0.5, "w4a8": 0.5, "fp4": 0.5,
    "fp4_e2m1": 0.5, "turboquant_4bit_nc": 0.5, "int32": 4.0, "int64": 8.0,
    "hifloat8": 1.0, "hif8": 1.0, "bool": 1.0, "fp8_e8m0": 1.0, "e8m0": 1.0,
    # MXFP8 transports 32 E4M3 elements plus one E8M0 block scale byte:
    # 32 payload bytes + 1 scale byte per 32 elements = 33/32 B per element.
    "mxfp8": 33.0 / 32.0, "mx_fp8": 33.0 / 32.0, "mxfp8_e4m3": 33.0 / 32.0,
    # MXFP4 transports 32 E2M1 elements (16 B) plus one E8M0 scale byte (1 B):
    "mxfp4": 17.0 / 32.0, "mx_fp4": 17.0 / 32.0, "mxfp4_e2m1": 17.0 / 32.0,
}

_DTYPE_PEAK = {
    "bf16": 1.0, "bfloat16": 1.0, "fp16": 1.0, "float16": 1.0,
    "fp32": 0.5, "float32": 0.5, "fp8": 2.0, "fp8_e4m3": 2.0, "fp8_e4m3fn": 2.0,
    "fp8_e5m2": 2.0, "int8": 2.0, "w8a8": 2.0, "int4": 4.0, "w4a8": 2.0,
    "fp4": 4.0, "fp4_e2m1": 4.0, "mxfp4": 4.0, "mx_fp4": 4.0,
    "mxfp4_e2m1": 4.0, "mxfp8": 2.0, "mx_fp8": 2.0, "mxfp8_e4m3": 2.0,
}

FP8_PEAK_DTYPES = frozenset({
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "mxfp8", "mx_fp8", "mxfp8_e4m3",
})

_PEAK_DTYPE_ALIASES = {
    "fp8": ("fp8", "fp8_e4m3", "fp8_e5m2"),
    "fp8_e4m3": ("fp8_e4m3", "fp8"),
    "fp8_e5m2": ("fp8_e5m2", "fp8"),
    "mxfp8": ("mxfp8", "fp8_e4m3", "fp8"),
    "mx_fp8": ("mxfp8", "fp8_e4m3", "fp8"),
    "mxfp8_e4m3": ("mxfp8", "fp8_e4m3", "fp8"),
    "bf16": ("bf16", "bfloat16"),
    "bfloat16": ("bfloat16", "bf16"),
    "fp16": ("fp16", "float16"),
    "float16": ("float16", "fp16"),
    "fp32": ("fp32", "float32"),
    "float32": ("float32", "fp32"),
}

_BASE_PEAK_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16"})

#: Expected maximum deviation of a 2-rank zero-sum normal split (E[|Z|] = sqrt(2 / pi)).
ORDER_STAT_M2_Z = math.sqrt(2.0 / math.pi)
#: Precomputed ln(4 * pi) term in the Cramér-Leadbetter normal maximum order statistic.
ORDER_STAT_LN_FOUR_PI = math.log(4.0 * math.pi)


def normal_max_order_z(rank_count: int) -> float:
    """Closed-form expected maximum of ``rank_count`` standard normals."""
    m = int(rank_count)
    if m <= 1:
        return 0.0
    if m == 2:
        return ORDER_STAT_M2_Z
    log_m = math.log(float(m))
    root = math.sqrt(2.0 * log_m)
    asymptotic = root - (math.log(log_m) + ORDER_STAT_LN_FOUR_PI) / (2.0 * root)
    return max(ORDER_STAT_M2_Z, asymptotic)


def inclusion_probability(draws: float, hit_prob: float) -> float:
    """Exact ``1 - (1 - hit_prob) ** draws`` with zero-draw guard checked first."""
    n = float(draws)
    if not math.isfinite(n) or n <= 0.0:
        return 0.0
    p = float(hit_prob)
    if not math.isfinite(p) or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return -math.expm1(n * math.log1p(-p))


class SimulationDeadlineExceeded(TimeoutError):
    """An explicit simulation evaluation budget expired."""


def _mapping(value: JsonValue | Mapping[str, JsonValue], reason: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise ModelingError(reason)
    return value

def _unknown(mapping: Mapping[str, JsonValue], allowed: set[str], context: str) -> None:
    for key in mapping:
        if (key not in allowed and key not in _CASE_PROVENANCE_FIELDS
                and key not in _IGNORED_DOCUMENT_FIELDS
                and not str(key).startswith("x_")):
            raise ModelingError(f"unknown_field:{context}.{key}")

def _int(value: JsonValue | Fraction | Decimal, reason: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction, Decimal)):
        raise ModelingError(reason)
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError(reason) from exc
    if result < minimum or float(value) != float(result):
        raise ModelingError(reason)
    return result

def _positive_float(value: JsonValue | Fraction | Decimal, reason: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction, Decimal)):
        raise ModelingError(reason)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError(reason) from exc
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        raise ModelingError(reason)
    return result

def _text(value: JsonValue, reason: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(reason)
    return value.strip()

_COMPOSITE_MX_PAYLOAD_BITS = {
    "mxfp8": 8,
    "mx_fp8": 8,
    "mxfp8_e4m3": 8,
    "mxfp4": 4,
    "mx_fp4": 4,
    "mxfp4_e2m1": 4,
}


def dtype_bytes(dtype: str) -> float:
    key = str(dtype).strip().lower()
    if key not in _DTYPE_BYTES:
        raise ModelingError(f"unsupported_dtype:{dtype}")
    return _DTYPE_BYTES[key]


def _elem_bits_for_dtype(raw: JsonValue) -> int:
    tok = str("" if raw is JsonNull.NULL else raw or "").strip().lower().replace("-", "_")
    if tok in _COMPOSITE_MX_PAYLOAD_BITS:
        return _COMPOSITE_MX_PAYLOAD_BITS[tok]
    bits = Fraction(str(dtype_bytes(tok))) * 8
    if bits.denominator != 1 or bits.numerator < 1:
        raise ModelingError(f"operand_element_bits_unsupported:{tok}:{bits}")
    return bits.numerator

def dtype_peak_scale(dtype: str) -> float:
    key = str(dtype).strip().lower()
    if key not in _DTYPE_PEAK:
        raise ModelingError(f"unsupported_compute_dtype:{dtype}")
    return _DTYPE_PEAK[key]

def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return int(value)
    return (int(value) + alignment - 1) // alignment * alignment

def _normalize_dtype(value: JsonValue, reason: str) -> str:
    text = _text(value, reason).lower().replace("-", "_")
    if text not in _DTYPE_BYTES:
        raise ModelingError(f"{reason}:{text}")
    return text

def _metadata(mapping: Mapping[str, JsonValue]) -> tuple[tuple[str, JsonValue], ...]:
    items: JsonObject = {}
    for key in _CASE_PROVENANCE_FIELDS:
        value = mapping.get(key)
        if value is not None and value is not JsonNull.NULL:
            items[key] = str(value)
    extensions = mapping.get("metadata")
    if isinstance(extensions, dict):
        # Coverage lists and nested source contracts remain structured through
        # normalization; explicit metadata overrides top-level provenance.
        items.update((str(key), deepcopy(value)) for key, value in extensions.items())
    return tuple(sorted(items.items()))


GAP_SCHEMA = "mindie-sim.gap/1"
GAP_KINDS = frozenset({
    "unmodeled_capability", "insufficient_fields", "infeasible",
    "invalid_input",
})


class UnsupportedDcpError(ModelingError):
    """The selected stack rejected the requested decode context parallel width."""


class ExtensionError(ModelingError):
    """A declared extension source or selected provider is unusable."""


class _GapFields(TypedDict):
    capability: str
    entry: str
    code: str
    message: str
    affected_results: tuple[str, ...]
    minimal_replay_input: JsonValue


class _CapabilityGapFields(_GapFields):
    kind: str
    fallback: str


class _UnmodeledCapabilityFields(_GapFields):
    blockers: tuple[JsonObject, ...]
    hints: tuple[JsonObject, ...]


def _unpickle_capability_gap(kwargs: _CapabilityGapFields) -> CapabilityGap:
    return CapabilityGap(**kwargs)


def _unpickle_unmodeled_capability_error(kwargs: _UnmodeledCapabilityFields) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(**kwargs)


class CapabilityGap(ExtensionError):
    """An actionable gap: what is missing, what it affects and how to replay.

    The exception remains a ``ModelingError`` so existing callers keep working.
    ``gap`` is a JSON-compatible payload with a stable schema; it never reports
    a substituted integer/generic result because no result was produced.
    """

    def __init__(self, *, capability: str, entry: str, kind: str, code: str,
                 message: str, affected_results: Iterable[str] = (),
                 minimal_replay_input: JsonValue = JsonNull.NULL,
                 fallback: str = "not_attempted",
                 cause: Slot[BaseException] = EMPTY_SLOT) -> None:
        if kind not in GAP_KINDS:
            raise ValueError("capability_gap_kind_invalid:" + str(kind))
        self.capability = str(capability)
        self.entry = str(entry)
        self.kind = str(kind)
        self.code = str(code)
        self.message = str(message)
        self.affected_results = tuple(str(item) for item in affected_results)
        self.minimal_replay_input = minimal_replay_input
        self.fallback = str(fallback)
        payload: JsonObject = {
            "schema": GAP_SCHEMA,
            "status": "gap",
            "capability": self.capability,
            "entry": self.entry,
            "kind": self.kind,
            "code": self.code,
            "message": self.message,
            "affected_results": list(self.affected_results),
            "minimal_replay_input": self.minimal_replay_input,
            "fallback": self.fallback,
            "result_available": False,
            "replayable": isinstance(minimal_replay_input, Mapping) and bool(minimal_replay_input),
        }
        self.gap: JsonObject = payload
        super().__init__(self.code + ": " + self.message)
        if cause.present:
            self.__cause__ = cause.value

    def to_dict(self) -> JsonObject:
        return dict(self.gap)

    def __reduce__(self) -> _GapReduction:
        fields: _CapabilityGapFields = {
            "capability": self.capability, "entry": self.entry,
            "kind": self.kind, "code": self.code, "message": self.message,
            "affected_results": self.affected_results,
            "minimal_replay_input": self.minimal_replay_input,
            "fallback": self.fallback,
        }
        return _unpickle_capability_gap, (fields,)

    def __repr__(self) -> str:
        return (f"CapabilityGap(capability={self.capability!r}, kind={self.kind!r}, code={self.code!r})")


class UnmodeledCapabilityError(CapabilityGap):
    """A timing entry refused to fabricate work for an unmodeled core.

    The exception remains a ``ModelingError`` (through ``CapabilityGap``), so
    callers that already handle modeling gaps keep working, but it carries the
    structured ``mindie-unmodeled-structure-hint/1`` payload an agent needs to
    implement the missing physical model. ``result_available`` is always false:
    no latency, throughput or efficiency number was produced.
    """

    KIND = "unmodeled_capability"
    RESULT_AVAILABLE = False
    FALLBACK = "timing_rejected"

    def __init__(self, *, capability: str, entry: str, code: str, message: str,
                 blockers: Iterable[JsonObject] = (), hints: Iterable[JsonObject] = (),
                 affected_results: Iterable[str] = (), minimal_replay_input: JsonValue = JsonNull.NULL,
                 cause: Slot[BaseException] = EMPTY_SLOT) -> None:
        hint_list = tuple(dict(hint) for hint in hints)
        super().__init__(
            capability=capability, entry=entry, kind=self.KIND, code=code,
            message=message, affected_results=affected_results,
            minimal_replay_input=minimal_replay_input,
            fallback=self.FALLBACK, cause=cause)
        self.blockers = tuple(dict(item) for item in blockers)
        self.result_available = self.RESULT_AVAILABLE
        self.onboarding_hint = (dict(hint_list[0]) if hint_list else {})
        self.unmodeled_structure_onboarding_hints = hint_list
        self.gap.update({
            "result_available": self.result_available,
            "onboarding_hint": self.onboarding_hint,
            "unmodeled_structure_onboarding_hints": list(hint_list),
            "blockers": list(self.blockers),
        })

    def to_dict(self) -> JsonObject:
        payload = dict(self.gap)
        payload["unmodeled_structure_onboarding_hints"] = [
            dict(hint) for hint in self.unmodeled_structure_onboarding_hints]
        return payload

    def __reduce__(self) -> tuple[
        Callable[[_UnmodeledCapabilityFields], UnmodeledCapabilityError],
        tuple[_UnmodeledCapabilityFields],
    ]:
        return (_unpickle_unmodeled_capability_error, ({
            "capability": self.capability, "entry": self.entry,
            "code": self.code, "message": self.message,
            "blockers": self.blockers,
            "hints": self.unmodeled_structure_onboarding_hints,
            "affected_results": self.affected_results,
            "minimal_replay_input": self.minimal_replay_input,
        },))

    def __repr__(self) -> str:
        return (f"UnmodeledCapabilityError(capability={self.capability!r}, entry={self.entry!r}, code={self.code!r})")


_GapReduction: TypeAlias = (
    tuple[Callable[[_CapabilityGapFields], CapabilityGap], tuple[_CapabilityGapFields]]
    | tuple[Callable[[_UnmodeledCapabilityFields], UnmodeledCapabilityError], tuple[_UnmodeledCapabilityFields]]
)


class _ExpertLayer(Protocol):
    @property
    def ffn(self) -> str: ...

    @property
    def num_experts(self) -> int: ...

    @property
    def index(self) -> int: ...


class _ExpertPartitionModel(Protocol):
    @property
    def layer_plans(self) -> Iterable[_ExpertLayer]: ...

    @property
    def num_experts(self) -> int: ...


def validate_expert_partition(model: _ExpertPartitionModel, ep: int) -> None:
    """Every routed layer must partition its expert slots evenly over EP."""
    for layer in model.layer_plans:
        if layer.ffn == "moe":
            experts = layer.num_experts or model.num_experts
            if experts % ep:
                raise ModelingError(
                    f"experts_not_divisible_by_ep:num_experts={experts}:ep={ep}:layer={layer.index}"
                )


def capture_keys(max_num_seqs: int, mtp_proposal_tokens: int = 0) -> list[int]:
    """Capture buckets up to ``max_num_seqs * (1 + mtp)`` including strides."""
    sequences = max(1, int(max_num_seqs))
    stride = max(1, 1 + int(mtp_proposal_tokens))
    keys = {1, 2, 4, 8, 16, 32, 64, 128, 256}
    keys.update(stride * step for step in range(1, sequences + 1))
    keys.add(sequences * stride)
    return sorted(keys)
