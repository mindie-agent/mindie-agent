# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lossless, runtime-agnostic on-disk checkpoint quantization contracts.

[Role] Define immutable L0 records describing on-disk checkpoint quantization
  metadata (``CheckpointProvenance``, ``TensorPresenceDomain``,
  ``TensorQuantRule``, ``LayerQuantException``, ``AuxiliaryParamObligation``, ``CacheQuantRule``,
  ``CheckpointQuantMap``) independently of any inference engine runtime.
[Invariants] Preserves raw checkpoint tags verbatim, maintains exact
  source-native layer and expert coordinates, enforces precedence
  (``layer_exceptions`` -> ``ignored_modules`` -> ``rules``), never guesses
  unknown float dtypes, and never embeds runtime-specific prefix rewrites or
  fallback defaults.
[Timeouts & Locks] In-memory validation and deterministic SHA-256 hashing.
  A short lock protects publication of compiled lookup indexes.
[Side-Effect Policy] Strictly immutable dataclasses; zero mutation of inputs.
"""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Slot

from .common import ModelingError
from .json_codec import FrozenJsonValue, freeze_json_pairs
from .json_wire import JsonNull, JsonObject, JsonValue, WireEncoder, encode_json, project_json

CHECKPOINT_QUANT_MAP_SCHEMA = "mindie-sim.checkpoint-quant-map/1"
QUANT_MAP_INDEX_CACHE_MAX = 64
_NO_GROUP_SIZE: tuple[()] = ()

CheckpointFormat = Literal[
    "modelslim_description",
    "hf_quantization_config",
    "unquantized_native",
    "explicit_synthetic_preset",
]
CHECKPOINT_FORMATS = frozenset({
    "modelslim_description",
    "hf_quantization_config",
    "unquantized_native",
    "explicit_synthetic_preset",
})

ModelScope = Literal["target", "draft", "vision", "projector"]
MODEL_SCOPES = frozenset({"target", "draft", "vision", "projector"})

CacheQuantScope = Literal["target", "draft"]
CACHE_QUANT_SCOPES = frozenset({"target", "draft"})

CacheQuantProvenance = Literal[
    "checkpoint",
    "cli_override",
    "stack_default",
    "native",
]
CACHE_QUANT_PROVENANCES = frozenset({
    "checkpoint",
    "cli_override",
    "stack_default",
    "native",
})

CheckpointOrigin = Literal[
    "verified_checkpoint_descriptor",
    "hf_config_quantization",
    "unquantized_native",
    "explicit_synthetic_preset",
    "stack_default_quant_projection",
]
CHECKPOINT_ORIGINS = frozenset({
    "verified_checkpoint_descriptor",
    "hf_config_quantization",
    "unquantized_native",
    "explicit_synthetic_preset",
    "stack_default_quant_projection",
})

_ABS_HOME_PREFIX_RE = re.compile(r"^(?:/(?:Users|home|root)/|[A-Za-z]:\\Users\\)")


def _require_nonempty_str(value: str, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


def _require_nonneg_int_tuple(
    values: Sequence[int], code: str, *, require_nonempty: bool = False
) -> tuple[int, ...]:
    items = tuple(values)
    if require_nonempty and not items:
        raise ModelingError(code)
    out: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ModelingError(f"{code}:{item!r}")
        out.append(int(item))
    return tuple(sorted(set(out)))


def _require_pos_int_tuple(values: Sequence[int], code: str) -> tuple[int, ...]:
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ModelingError(f"{code}:{item!r}")
        out.append(int(item))
    return tuple(out)


def _pattern_matches(pattern: str, tensor_path: str) -> bool:
    """Match dot-separated tensor paths where ``*`` matches one segment."""
    pat_parts = pattern.split(".")
    path_parts = tensor_path.split(".")
    if len(pat_parts) != len(path_parts):
        return False
    for pat_tok, path_tok in zip(pat_parts, path_parts, strict=True):
        if pat_tok == "*":
            continue
        if pat_tok != path_tok:
            return False
    return True


def _ignored_module_matches(entry: str, tensor_path: str) -> bool:
    if entry.startswith("re:"):
        rx = re.compile(entry[len("re:"):])
        if rx.search(tensor_path) is not None:
            return True
        if tensor_path.endswith(".weight"):
            return rx.search(tensor_path[: -len(".weight")]) is not None
        return False
    pattern = entry.split(".")
    path = tensor_path.split(".")
    return len(pattern) <= len(path) and all(
        part == "*" or part == actual for part, actual in zip(pattern, path[:len(pattern)], strict=True)
    )


@dataclass(frozen=True, slots=True)
class _CompiledPresence:
    scope: ModelScope
    layers: frozenset[int]
    experts: frozenset[int]


def _presence_matches(
    presence: Slot[_CompiledPresence], scope: ModelScope, layer: Slot[int], expert: Slot[int],
) -> bool:
    if not presence.present:
        return True
    domain = presence.value
    return (
        domain.scope == scope
        and (not domain.layers or (layer.present and layer.value in domain.layers))
        and (not domain.experts or (expert.present and expert.value in domain.experts))
    )


def _parts_match(parts: list[str], non_star: tuple[tuple[int, str], ...]) -> bool:
    return all(parts[idx] == tok for idx, tok in non_star)


_RankedRule: TypeAlias = tuple[int, "TensorQuantRule"]
_RuleCoordinate: TypeAlias = tuple[ModelScope | None, int | None, int | None]


class _RuleBucket:
    __slots__ = ("first", "presence", "by_coordinate")

    def __init__(self, rules: list[_RankedRule]) -> None:
        self.first = rules[0]
        self.presence: Slot[_CompiledPresence] = EMPTY_SLOT
        self.by_coordinate: dict[_RuleCoordinate, _RankedRule] = {}
        domain = self.first[1].presence
        if not domain.present:
            return
        if len(rules) == 1:
            self.presence = Slot.of(_CompiledPresence(
                domain.value.scope, frozenset(domain.value.layer_indices), frozenset(domain.value.expert_indices),
            ))
            return
        for ranked in rules:
            presence = ranked[1].presence
            if not presence.present:
                self.by_coordinate.setdefault((None, None, None), ranked)
                break
            item = presence.value
            layers = item.layer_indices or (None,)
            experts = item.expert_indices or (None,)
            for layer in layers:
                for expert in experts:
                    self.by_coordinate.setdefault((item.scope, layer, expert), ranked)

    def match(self, scope: ModelScope, layer: Slot[int], expert: Slot[int]) -> _RankedRule | None:
        if not self.by_coordinate:
            return self.first if _presence_matches(self.presence, scope, layer, expert) else None
        layer_id = layer.value if layer.present else None
        expert_id = expert.value if expert.present else None
        candidates = (
            (scope, layer_id, expert_id), (scope, layer_id, None),
            (scope, None, expert_id), (scope, None, None), (None, None, None),
        )
        best: _RankedRule | None = None
        for coordinate in candidates:
            match = self.by_coordinate.get(coordinate)
            if match is not None and (best is None or match[0] < best[0]):
                best = match
        return best


class QuantRuleIndex:
    """Immutable O(1)-bucketed lookup index & lazy digest memo for a CheckpointQuantMap."""

    __slots__ = (
        "has_exceptions",
        "exc_by_key",
        "ignored_exact",
        "ignored_wildcards",
        "ignored_regexes",
        "rules_exact",
        "rules_wc",
        "all_rule_tags",
        "digest_hex",
    )

    def __init__(self, qmap: CheckpointQuantMap) -> None:
        exc_buckets: dict[
            tuple[str, int, str],
            list[tuple[int, tuple[tuple[int, str], ...], frozenset[int], frozenset[int], str]],
        ] = {}
        ordered_exc = sorted(qmap.layer_exceptions, key=LayerQuantException.specificity, reverse=True)
        for rank, exc in enumerate(ordered_exc):
            pat_parts = exc.pattern.split(".")
            non_star = tuple((i, tok) for i, tok in enumerate(pat_parts) if tok != "*")
            layers_set = frozenset(exc.layer_indices)
            experts_set = frozenset(exc.expert_indices)
            exc_buckets.setdefault((exc.scope, len(pat_parts), pat_parts[-1]), []).append(
                (rank, non_star, layers_set, experts_set, exc.raw_tag)
            )
        self.has_exceptions = bool(exc_buckets)
        self.exc_by_key = {k: tuple(v) for k, v in exc_buckets.items()}

        ign_exact: list[str] = []
        ign_wc: list[str] = []
        ign_re: list[re.Pattern[str]] = []
        for entry in qmap.ignored_modules:
            if entry.startswith("re:"):
                try:
                    ign_re.append(re.compile(entry[len("re:"):]))
                except re.error as exc:
                    raise ModelingError(f"checkpoint_ignored_module_regex_invalid:{entry!r}") from exc
            elif "*" in entry:
                ign_wc.append(entry)
            else:
                ign_exact.append(entry)
        self.ignored_exact = frozenset(ign_exact)
        self.ignored_wildcards = tuple(ign_wc)
        self.ignored_regexes = tuple(ign_re)

        exact_buckets: dict[str, list[_RankedRule]] = {}
        wc_buckets: dict[int, dict[tuple[int, ...], dict[tuple[str, ...], list[_RankedRule]]]] = {}
        for order_idx, rule in enumerate(qmap.rules):
            parts = rule.pattern.split(".")
            if "*" not in parts:
                exact_buckets.setdefault(rule.pattern, []).append((order_idx, rule))
                continue
            positions = tuple(i for i, part in enumerate(parts) if part != "*")
            fields = tuple(parts[i] for i in positions)
            patterns = wc_buckets.setdefault(len(parts), {}).setdefault(positions, {})
            patterns.setdefault(fields, []).append((order_idx, rule))
        self.rules_exact = {path: _RuleBucket(rules) for path, rules in exact_buckets.items()}
        self.rules_wc = {
            depth: tuple((positions, {fields: _RuleBucket(rules) for fields, rules in patterns.items()})
                         for positions, patterns in masks.items())
            for depth, masks in wc_buckets.items()
        }
        self.all_rule_tags = frozenset(rule.raw_tag for rule in qmap.rules).union(
            exception.raw_tag for exception in qmap.layer_exceptions
        )
        self.digest_hex: Slot[str] = EMPTY_SLOT

    def resolve_rule(
        self, tensor_path: str, *, scope: ModelScope = "target", source_native_layer_id: Slot[int] = EMPTY_SLOT,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> LookupResult[TensorQuantRule]:
        """Return the first matching base rule and its declared precision fields."""
        if scope not in MODEL_SCOPES:
            raise ModelingError(f"checkpoint_lookup_scope_invalid:{scope!r}")
        exact = self.rules_exact.get(tensor_path)
        best = exact.match(scope, source_native_layer_id, expert_id) if exact is not None else None
        if self.rules_wc:
            parts = tensor_path.split(".")
            masks = self.rules_wc.get(len(parts))
            for positions, patterns in masks or ():
                bucket = patterns.get(tuple(parts[i] for i in positions))
                if bucket is not None:
                    match = bucket.match(scope, source_native_layer_id, expert_id)
                    if match is not None and (best is None or match[0] < best[0]):
                        best = match
        return LookupResult.hit(best[1]) if best is not None else LookupResult.miss()


_QUANT_MAP_INDEX_CACHE: OrderedDict[int, tuple[CheckpointQuantMap, QuantRuleIndex]] = (
    OrderedDict()
)
_QUANT_MAP_INDEX_LOCK = Lock()


def _get_quant_map_index(qmap: CheckpointQuantMap) -> QuantRuleIndex:
    key = id(qmap)
    cached = _QUANT_MAP_INDEX_CACHE.get(key)
    if cached is not None and cached[0] is qmap:
        return cached[1]
    compiled = QuantRuleIndex(qmap)
    with _QUANT_MAP_INDEX_LOCK:
        cached = _QUANT_MAP_INDEX_CACHE.get(key)
        if cached is not None and cached[0] is qmap:
            return cached[1]
        _QUANT_MAP_INDEX_CACHE[key] = (qmap, compiled)
        if len(_QUANT_MAP_INDEX_CACHE) > QUANT_MAP_INDEX_CACHE_MAX:
            _QUANT_MAP_INDEX_CACHE.popitem(last=False)
    return compiled


@dataclass(frozen=True, slots=True)
class _CheckpointProvenanceFields:
    checkpoint_id: str
    source_format: CheckpointFormat
    source_revision: str = ""
    source_sha256: str = ""
    descriptor_path: str = ""
    origin: CheckpointOrigin = "verified_checkpoint_descriptor"


@dataclass(frozen=True, slots=True, init=False)
class CheckpointProvenance(_CheckpointProvenanceFields):
    """Immutable source provenance for an on-disk or synthetic checkpoint map."""

    def __init__(
        self,
        checkpoint_id: str,
        source_format: CheckpointFormat,
        source_revision: str = "",
        source_sha256: str = "",
        descriptor_path: str = "",
        origin: CheckpointOrigin = "verified_checkpoint_descriptor",
    ) -> None:
        checkpoint_id = _require_nonempty_str(checkpoint_id, "checkpoint_id_required")
        if _ABS_HOME_PREFIX_RE.match(checkpoint_id):
            raise ModelingError(f"checkpoint_id_leaks_host_home:{checkpoint_id}")
        if source_format not in CHECKPOINT_FORMATS:
            raise ModelingError(f"checkpoint_source_format_invalid:{source_format!r}")
        if origin not in CHECKPOINT_ORIGINS:
            raise ModelingError(f"checkpoint_origin_invalid:{origin!r}")
        for attr, val in (("source_revision", source_revision), ("source_sha256", source_sha256),
                          ("descriptor_path", descriptor_path)):
            if not isinstance(val, str):
                raise ModelingError(f"checkpoint_provenance_field_invalid:{attr}")
        if descriptor_path and _ABS_HOME_PREFIX_RE.match(descriptor_path):
            raise ModelingError(f"checkpoint_descriptor_path_leaks_host_home:{descriptor_path}")
        _CheckpointProvenanceFields.__init__(
            self,
            checkpoint_id=checkpoint_id,
            source_format=source_format,
            source_revision=source_revision,
            source_sha256=source_sha256,
            descriptor_path=descriptor_path,
            origin=origin,
        )


    def to_dict(self) -> JsonObject:
        return {
            "checkpoint_id": self.checkpoint_id,
            "source_format": self.source_format,
            "source_revision": self.source_revision,
            "source_sha256": self.source_sha256,
            "descriptor_path": self.descriptor_path,
            "origin": self.origin,
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _TensorPresenceDomainFields:
    scope: ModelScope
    layer_indices: tuple[int, ...] = ()
    expert_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class TensorPresenceDomain(_TensorPresenceDomainFields):
    """Exact on-disk coordinates where a wildcard tensor pattern exists."""

    def __init__(
        self,
        scope: ModelScope,
        layer_indices: tuple[int, ...] = (),
        expert_indices: tuple[int, ...] = (),
    ) -> None:
        if scope not in MODEL_SCOPES:
            raise ModelingError(f"tensor_presence_scope_invalid:{scope!r}")
        layer_indices = _require_nonneg_int_tuple(layer_indices, "tensor_presence_layers_invalid")
        expert_indices = _require_nonneg_int_tuple(expert_indices, "tensor_presence_experts_invalid")
        _TensorPresenceDomainFields.__init__(
            self,
            scope=scope,
            layer_indices=layer_indices,
            expert_indices=expert_indices,
        )


    def contains(
        self,
        *,
        scope: ModelScope,
        source_native_layer_id: Slot[int],
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> bool:
        if self.scope != scope:
            return False
        layer = source_native_layer_id
        expert = expert_id
        if self.layer_indices and (not layer.present or layer.value not in self.layer_indices):
            return False
        return not (self.expert_indices and (not expert.present or expert.value not in self.expert_indices))

    def to_dict(self) -> JsonObject:
        return {
            "scope": self.scope,
            "layer_indices": list(self.layer_indices),
            "expert_indices": list(self.expert_indices),
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _TensorQuantRuleFields:
    pattern: str
    raw_tag: str
    presence: Slot[TensorPresenceDomain] = EMPTY_SLOT
    weight_dtype: str = ""
    activation_dtype: str = ""
    scale_dtype: str = ""
    group_size: tuple[int, ...] = _NO_GROUP_SIZE
    symmetric: Slot[bool] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class TensorQuantRule(_TensorQuantRuleFields):
    """Lossless on-disk tensor quantization rule with optional presence domain."""

    def __init__(
        self,
        pattern: str,
        raw_tag: str,
        presence: Slot[TensorPresenceDomain] = EMPTY_SLOT,
        weight_dtype: str = "",
        activation_dtype: str = "",
        scale_dtype: str = "",
        group_size: tuple[int, ...] = _NO_GROUP_SIZE,
        symmetric: Slot[bool] = EMPTY_SLOT,
    ) -> None:
        pattern = _require_nonempty_str(pattern, "tensor_quant_rule_pattern_required")
        raw_tag = _require_nonempty_str(raw_tag, "tensor_quant_rule_raw_tag_required")
        domain = presence
        if domain.present and not isinstance(domain.value, TensorPresenceDomain):
            raise ModelingError("tensor_quant_rule_presence_invalid")
        for name, value in (
            ("weight_dtype", weight_dtype), ("activation_dtype", activation_dtype), ("scale_dtype", scale_dtype),
        ):
            if not isinstance(value, str):
                raise ModelingError(f"tensor_quant_rule_field_invalid:{name}")
        symmetry = symmetric
        if symmetry.present and not isinstance(symmetry.value, bool):
            raise ModelingError("tensor_quant_rule_symmetric_invalid")
        group_size = _require_pos_int_tuple(group_size, "tensor_quant_rule_group_size_invalid")
        _TensorQuantRuleFields.__init__(
            self,
            pattern=pattern,
            raw_tag=raw_tag,
            presence=domain,
            weight_dtype=weight_dtype,
            activation_dtype=activation_dtype,
            scale_dtype=scale_dtype,
            group_size=group_size,
            symmetric=symmetry,
        )


    def matches(
        self,
        tensor_path: str,
        *,
        scope: ModelScope,
        source_native_layer_id: Slot[int],
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> bool:
        if not _pattern_matches(self.pattern, tensor_path):
            return False
        if self.presence.present:
            return self.presence.value.contains(
                scope=scope,
                source_native_layer_id=source_native_layer_id,
                expert_id=expert_id,
            )
        return True

    def to_dict(self) -> JsonObject:
        return {
            "pattern": self.pattern,
            "raw_tag": self.raw_tag,
            "presence": self.presence.value.to_dict() if self.presence.present else JsonNull.NULL,
            "weight_dtype": self.weight_dtype,
            "activation_dtype": self.activation_dtype,
            "scale_dtype": self.scale_dtype,
            "group_size": list(self.group_size),
            "symmetric": self.symmetric.value if self.symmetric.present else JsonNull.NULL,
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _LayerQuantExceptionFields:
    pattern: str
    scope: ModelScope
    layer_indices: tuple[int, ...]
    raw_tag: str
    expert_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class LayerQuantException(_LayerQuantExceptionFields):
    """Lossless per-layer / per-expert tag override from raw checkpoint metadata."""

    def __init__(
        self,
        pattern: str,
        scope: ModelScope,
        layer_indices: tuple[int, ...],
        raw_tag: str,
        expert_indices: tuple[int, ...] = (),
    ) -> None:
        pattern = _require_nonempty_str(pattern, "layer_quant_exception_pattern_required")
        raw_tag = _require_nonempty_str(raw_tag, "layer_quant_exception_raw_tag_required")
        if scope not in MODEL_SCOPES:
            raise ModelingError(f"layer_quant_exception_scope_invalid:{scope!r}")
        layer_indices = _require_nonneg_int_tuple(
            layer_indices, "layer_quant_exception_layers_invalid", require_nonempty=True,
        )
        expert_indices = _require_nonneg_int_tuple(expert_indices, "layer_quant_exception_experts_invalid")
        _LayerQuantExceptionFields.__init__(
            self,
            pattern=pattern,
            scope=scope,
            layer_indices=layer_indices,
            raw_tag=raw_tag,
            expert_indices=expert_indices,
        )


    def matches(
        self,
        tensor_path: str,
        *,
        scope: ModelScope,
        source_native_layer_id: Slot[int],
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> bool:
        if self.scope != scope:
            return False
        layer = source_native_layer_id
        expert = expert_id
        if not layer.present or layer.value not in self.layer_indices:
            return False
        if self.expert_indices and (not expert.present or expert.value not in self.expert_indices):
            return False
        return _pattern_matches(self.pattern, tensor_path)

    def specificity(self) -> tuple[int, int]:
        literal_tokens = sum(1 for tok in self.pattern.split(".") if tok != "*")
        return (1 if self.expert_indices else 0, literal_tokens)

    def to_dict(self) -> JsonObject:
        return {
            "pattern": self.pattern,
            "scope": self.scope,
            "layer_indices": list(self.layer_indices),
            "raw_tag": self.raw_tag,
            "expert_indices": list(self.expert_indices),
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _AuxiliaryParamObligationFields:
    scope: ModelScope
    pattern: str
    suffix: str
    raw_tag: str
    layer_indices: tuple[int, ...] = ()
    expert_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class AuxiliaryParamObligation(_AuxiliaryParamObligationFields):
    """Source coordinates for a checkpoint bias or quantization auxiliary."""

    def __init__(
        self,
        scope: ModelScope,
        pattern: str,
        suffix: str,
        raw_tag: str,
        layer_indices: tuple[int, ...] = (),
        expert_indices: tuple[int, ...] = (),
    ) -> None:
        if scope not in MODEL_SCOPES:
            raise ModelingError(f"auxiliary_param_scope_invalid:{scope!r}")
        _AuxiliaryParamObligationFields.__init__(
            self,
            scope=scope,
            pattern=_require_nonempty_str(pattern, "auxiliary_param_pattern_required"),
            suffix=_require_nonempty_str(suffix, "auxiliary_param_suffix_required"),
            raw_tag=_require_nonempty_str(raw_tag, "auxiliary_param_raw_tag_required"),
            layer_indices=_require_nonneg_int_tuple(layer_indices, "auxiliary_param_layers_invalid"),
            expert_indices=_require_nonneg_int_tuple(expert_indices, "auxiliary_param_experts_invalid"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "scope": self.scope,
            "pattern": self.pattern,
            "suffix": self.suffix,
            "raw_tag": self.raw_tag,
            "layer_indices": list(self.layer_indices),
            "expert_indices": list(self.expert_indices),
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


def _layer_cache_tags(entries: Sequence[tuple[int, str]], field_name: str) -> tuple[tuple[int, str], ...]:
    normalized: dict[int, str] = {}
    for entry in entries:
        if len(entry) != 2:
            raise ModelingError(f"cache_quant_layer_scope_invalid:{field_name}")
        layer_id, tag = entry
        if type(layer_id) is not int or layer_id < 0:
            raise ModelingError(f"cache_quant_layer_id_invalid:{field_name}:{layer_id!r}")
        if layer_id in normalized:
            raise ModelingError(f"cache_quant_duplicate_layer:{field_name}:{layer_id}")
        normalized[layer_id] = _require_nonempty_str(tag, f"cache_quant_tag_empty:{field_name}")
    return tuple(sorted(normalized.items()))


@dataclass(frozen=True, slots=True)
class _CacheQuantRuleFields:
    kv_tag: str = ""
    index_tag: str = ""
    kv_scale_dtype: str = ""
    index_scale_dtype: str = ""
    kv_offset_dtype: str = ""
    layer_scoped_kv: tuple[tuple[int, str], ...] = ()
    layer_scoped_index: tuple[tuple[int, str], ...] = ()
    provenance: CacheQuantProvenance = "native"
    scope: CacheQuantScope = "target"
    draft_layer_scoped_kv: tuple[tuple[int, str], ...] = ()
    draft_layer_scoped_index: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class CacheQuantRule(_CacheQuantRuleFields):
    """Independent per-field on-disk KV and Indexer cache quantization rule."""

    def __init__(
        self,
        kv_tag: str = "",
        index_tag: str = "",
        kv_scale_dtype: str = "",
        index_scale_dtype: str = "",
        kv_offset_dtype: str = "",
        layer_scoped_kv: tuple[tuple[int, str], ...] = (),
        layer_scoped_index: tuple[tuple[int, str], ...] = (),
        provenance: CacheQuantProvenance = "native",
        scope: CacheQuantScope = "target",
        draft_layer_scoped_kv: tuple[tuple[int, str], ...] = (),
        draft_layer_scoped_index: tuple[tuple[int, str], ...] = (),
    ) -> None:
        if provenance not in CACHE_QUANT_PROVENANCES:
            raise ModelingError(f"cache_quant_provenance_invalid:{provenance!r}")
        if scope not in CACHE_QUANT_SCOPES:
            raise ModelingError(f"cache_quant_scope_invalid:{scope!r}")
        for name, value in (
            ("kv_tag", kv_tag), ("index_tag", index_tag), ("kv_scale_dtype", kv_scale_dtype),
            ("index_scale_dtype", index_scale_dtype), ("kv_offset_dtype", kv_offset_dtype),
        ):
            if not isinstance(value, str):
                raise ModelingError(f"cache_quant_field_invalid:{name}")
        _CacheQuantRuleFields.__init__(
            self,
            kv_tag=kv_tag,
            index_tag=index_tag,
            kv_scale_dtype=kv_scale_dtype,
            index_scale_dtype=index_scale_dtype,
            kv_offset_dtype=kv_offset_dtype,
            layer_scoped_kv=_layer_cache_tags(layer_scoped_kv, "layer_scoped_kv"),
            layer_scoped_index=_layer_cache_tags(layer_scoped_index, "layer_scoped_index"),
            provenance=provenance,
            scope=scope,
            draft_layer_scoped_kv=_layer_cache_tags(draft_layer_scoped_kv, "draft_layer_scoped_kv"),
            draft_layer_scoped_index=_layer_cache_tags(draft_layer_scoped_index, "draft_layer_scoped_index"),
        )


    @property
    def declared_tags(self) -> tuple[str, ...]:
        scoped = (*self.layer_scoped_kv, *self.layer_scoped_index,
                  *self.draft_layer_scoped_kv, *self.draft_layer_scoped_index)
        return self.kv_tag, self.index_tag, *(tag for _, tag in scoped)

    def kv_tag_for_layer(
        self,
        source_native_layer_id: Slot[int],
        *,
        scope: CacheQuantScope = "target",
    ) -> str:
        if scope not in CACHE_QUANT_SCOPES:
            raise ModelingError(f"cache_quant_scope_invalid:{scope!r}")
        layer = source_native_layer_id
        if layer.present:
            if scope == "draft":
                for layer_id, tag in self.draft_layer_scoped_kv:
                    if layer_id == layer.value:
                        return tag
                if self.scope == "draft":
                    for layer_id, tag in self.layer_scoped_kv:
                        if layer_id == layer.value:
                            return tag
            elif self.scope == "target":
                for layer_id, tag in self.layer_scoped_kv:
                    if layer_id == layer.value:
                        return tag
        return self.kv_tag

    def index_tag_for_layer(
        self,
        source_native_layer_id: Slot[int],
        *,
        scope: CacheQuantScope = "target",
    ) -> str:
        if scope not in CACHE_QUANT_SCOPES:
            raise ModelingError(f"cache_quant_scope_invalid:{scope!r}")
        layer = source_native_layer_id
        if layer.present:
            if scope == "draft":
                for layer_id, tag in self.draft_layer_scoped_index:
                    if layer_id == layer.value:
                        return tag
                if self.scope == "draft":
                    for layer_id, tag in self.layer_scoped_index:
                        if layer_id == layer.value:
                            return tag
            elif self.scope == "target":
                for layer_id, tag in self.layer_scoped_index:
                    if layer_id == layer.value:
                        return tag
        return self.index_tag

    def to_dict(self) -> JsonObject:
        payload: JsonObject = {
            "kv_tag": self.kv_tag,
            "index_tag": self.index_tag,
            "kv_scale_dtype": self.kv_scale_dtype,
            "index_scale_dtype": self.index_scale_dtype,
            "kv_offset_dtype": self.kv_offset_dtype,
            "layer_scoped_kv": [list(item) for item in self.layer_scoped_kv],
            "layer_scoped_index": [list(item) for item in self.layer_scoped_index],
            "provenance": self.provenance,
        }
        if self.scope != "target":
            payload["scope"] = self.scope
        if self.draft_layer_scoped_kv:
            payload["draft_layer_scoped_kv"] = [list(item) for item in self.draft_layer_scoped_kv]
        if self.draft_layer_scoped_index:
            payload["draft_layer_scoped_index"] = [list(item) for item in self.draft_layer_scoped_index]
        return payload

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "kv_tag": encode(self.kv_tag),
            "index_tag": encode(self.index_tag),
            "kv_scale_dtype": encode(self.kv_scale_dtype),
            "index_scale_dtype": encode(self.index_scale_dtype),
            "kv_offset_dtype": encode(self.kv_offset_dtype),
            "layer_scoped_kv": encode(self.layer_scoped_kv),
            "layer_scoped_index": encode(self.layer_scoped_index),
            "provenance": encode(self.provenance),
            "scope": encode(self.scope),
            "draft_layer_scoped_kv": encode(self.draft_layer_scoped_kv),
            "draft_layer_scoped_index": encode(self.draft_layer_scoped_index),
        }


@dataclass(frozen=True, slots=True)
class _CheckpointQuantMapFields:
    provenance: CheckpointProvenance
    schema_version: str = CHECKPOINT_QUANT_MAP_SCHEMA
    native_float_dtype: str = ""
    model_quant_type: str = ""
    rules: tuple[TensorQuantRule, ...] = ()
    layer_exceptions: tuple[LayerQuantException, ...] = ()
    auxiliary_buffers: tuple[str, ...] = ()
    hf_quant_config: tuple[tuple[str, FrozenJsonValue], ...] = ()
    ignored_modules: tuple[str, ...] = ()
    cache_rule: CacheQuantRule = field(default_factory=CacheQuantRule)
    auxiliary_obligations: tuple[AuxiliaryParamObligation, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class CheckpointQuantMap(_CheckpointQuantMapFields):
    """Lossless, runtime-agnostic representation of on-disk checkpoint quantization."""

    def __init__(
        self,
        provenance: CheckpointProvenance,
        schema_version: str = CHECKPOINT_QUANT_MAP_SCHEMA,
        native_float_dtype: str = "",
        model_quant_type: str = "",
        rules: tuple[TensorQuantRule, ...] = (),
        layer_exceptions: tuple[LayerQuantException, ...] = (),
        auxiliary_buffers: tuple[str, ...] = (),
        hf_quant_config: tuple[tuple[str, FrozenJsonValue], ...] = (),
        ignored_modules: tuple[str, ...] = (),
        cache_rule: CacheQuantRule = CacheQuantRule(),
        auxiliary_obligations: tuple[AuxiliaryParamObligation, ...] = (),
    ) -> None:
        if not isinstance(provenance, CheckpointProvenance):
            raise ModelingError("checkpoint_quant_map_provenance_invalid")
        if schema_version != CHECKPOINT_QUANT_MAP_SCHEMA:
            raise ModelingError(f"checkpoint_quant_map_schema_unsupported:{schema_version!r}")
        for attr, value in (("native_float_dtype", native_float_dtype), ("model_quant_type", model_quant_type)):
            if not isinstance(value, str):
                raise ModelingError(f"checkpoint_quant_map_field_invalid:{attr}")
        rules = tuple(rules)
        if not all(isinstance(rule, TensorQuantRule) for rule in rules):
            raise ModelingError("checkpoint_quant_map_rules_invalid")
        exceptions = tuple(layer_exceptions)
        if not all(isinstance(exc, LayerQuantException) for exc in exceptions):
            raise ModelingError("checkpoint_quant_map_exceptions_invalid")
        auxiliary_buffers = tuple(auxiliary_buffers)
        if not all(isinstance(buf, str) and buf.strip() for buf in auxiliary_buffers):
            raise ModelingError("checkpoint_quant_map_auxiliary_buffers_invalid")
        auxiliary_obligations = tuple(auxiliary_obligations)
        if not all(isinstance(item, AuxiliaryParamObligation) for item in auxiliary_obligations):
            raise ModelingError("checkpoint_quant_map_auxiliary_obligations_invalid")
        ignored_modules = tuple(ignored_modules)
        if not all(isinstance(mod, str) and mod.strip() for mod in ignored_modules):
            raise ModelingError("checkpoint_quant_map_ignored_modules_invalid")
        if not isinstance(cache_rule, CacheQuantRule):
            raise ModelingError("checkpoint_quant_map_cache_rule_invalid")
        _CheckpointQuantMapFields.__init__(
            self,
            provenance=provenance,
            schema_version=schema_version,
            native_float_dtype=native_float_dtype,
            model_quant_type=model_quant_type,
            rules=rules,
            layer_exceptions=exceptions,
            auxiliary_buffers=auxiliary_buffers,
            hf_quant_config=hf_quant_config,
            ignored_modules=ignored_modules,
            cache_rule=cache_rule,
            auxiliary_obligations=auxiliary_obligations,
        )

    @classmethod
    def from_mapping(
        cls,
        hf_quant_config: Mapping[str, JsonValue],
        *,
        provenance: CheckpointProvenance,
        native_float_dtype: str,
        model_quant_type: str,
        rules: tuple[TensorQuantRule, ...],
        ignored_modules: tuple[str, ...],
        cache_rule: CacheQuantRule,
    ) -> CheckpointQuantMap:
        """Freeze Hugging Face quantization fields at the Mapping boundary."""
        return cls(
            provenance=provenance,
            native_float_dtype=native_float_dtype,
            model_quant_type=model_quant_type,
            rules=rules,
            hf_quant_config=tuple(
                (key, freeze_json_pairs(project_json(value))) for key, value in sorted(hf_quant_config.items())
            ),
            ignored_modules=ignored_modules,
            cache_rule=cache_rule,
        )


    @property
    def checkpoint_id(self) -> str:
        return self.provenance.checkpoint_id

    @property
    def source_format(self) -> CheckpointFormat:
        return self.provenance.source_format

    @property
    def rule_index(self) -> QuantRuleIndex:
        return _get_quant_map_index(self)

    @property
    def all_rule_tags(self) -> frozenset[str]:
        """Raw tags across base rules and exceptions, including shadowed rules."""
        return self.rule_index.all_rule_tags

    def resolve_exception_or_ignored(
        self,
        tensor_path: str,
        *,
        scope: ModelScope = "target",
        source_native_layer_id: Slot[int] = EMPTY_SLOT,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> LookupResult[str]:
        """Exact lossless lookup over (1) layer_exceptions -> (2) ignored_modules only."""
        if scope not in MODEL_SCOPES:
            raise ModelingError(f"checkpoint_lookup_scope_invalid:{scope!r}")
        idx = self.rule_index
        layer = source_native_layer_id
        expert = expert_id
        if idx.has_exceptions and layer.present:
            parts = tensor_path.split(".")
            n_parts = len(parts)
            tail = parts[-1]
            best: Slot[tuple[int, str]] = EMPTY_SLOT
            for bkey in ((scope, n_parts, tail), (scope, n_parts, "*")) if tail != "*" else ((scope, n_parts, "*"),):
                bucket = idx.exc_by_key.get(bkey)
                if not bucket:
                    continue
                for rank, non_star, layers_set, experts_set, raw_tag in bucket:
                    if best.present and rank >= best.value[0]:
                        break
                    if layer.value not in layers_set:
                        continue
                    if experts_set and (not expert.present or expert.value not in experts_set):
                        continue
                    if _parts_match(parts, non_star):
                        best = Slot.of((rank, raw_tag))
                        break
            if best.present:
                return LookupResult.hit(best.value[1])
        if idx.ignored_exact:
            if tensor_path in idx.ignored_exact:
                return LookupResult.hit("FLOAT")
            dot = tensor_path.find(".")
            while dot != -1:
                if tensor_path[:dot] in idx.ignored_exact:
                    return LookupResult.hit("FLOAT")
                dot = tensor_path.find(".", dot + 1)
        for ignored in idx.ignored_wildcards:
            if _ignored_module_matches(ignored, tensor_path):
                return LookupResult.hit("FLOAT")
        if idx.ignored_regexes:
            mod_path = tensor_path[: -len(".weight")] if tensor_path.endswith(".weight") else tensor_path
            for rx in idx.ignored_regexes:
                if rx.search(tensor_path) is not None or (
                    mod_path != tensor_path and rx.search(mod_path) is not None
                ):
                    return LookupResult.hit("FLOAT")
        return LookupResult.miss()

    def resolve_raw_tag(
        self,
        tensor_path: str,
        *,
        scope: ModelScope = "target",
        source_native_layer_id: Slot[int] = EMPTY_SLOT,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> LookupResult[str]:
        """Exact lossless lookup: (1) layer_exceptions -> (2) ignored_modules -> (3) rules."""
        match = self.resolve_tag_and_rule(
            tensor_path, scope=scope, source_native_layer_id=source_native_layer_id, expert_id=expert_id,
        )
        return LookupResult.hit(match.value[0]) if match.found else LookupResult.miss()

    def resolve_tag_and_rule(
        self, tensor_path: str, *, scope: ModelScope = "target", source_native_layer_id: Slot[int] = EMPTY_SLOT,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> LookupResult[tuple[str, Slot[TensorQuantRule]]]:
        """Return the effective raw tag and its matching rule, if it came from a base rule."""
        exc_or_ignored = self.resolve_exception_or_ignored(
            tensor_path,
            scope=scope,
            source_native_layer_id=source_native_layer_id,
            expert_id=expert_id,
        )
        if exc_or_ignored.found:
            return LookupResult.hit((exc_or_ignored.value, EMPTY_SLOT))
        rule = self.rule_index.resolve_rule(
            tensor_path, scope=scope, source_native_layer_id=source_native_layer_id, expert_id=expert_id,
        )
        return LookupResult.hit((rule.value.raw_tag, Slot.of(rule.value))) if rule.found else LookupResult.miss()

    def to_dict(self) -> JsonObject:
        result: JsonObject = {
            "schema_version": self.schema_version,
            "provenance": self.provenance.to_dict(),
            "native_float_dtype": self.native_float_dtype,
            "model_quant_type": self.model_quant_type,
            "rules": [rule.to_dict() for rule in self.rules],
            "layer_exceptions": [exc.to_dict() for exc in self.layer_exceptions],
            "auxiliary_buffers": list(self.auxiliary_buffers),
            "hf_quant_config": project_json(self.hf_quant_config),
            "ignored_modules": list(self.ignored_modules),
            "cache_rule": self.cache_rule.to_dict(),
        }
        if self.auxiliary_obligations:
            result["auxiliary_obligations"] = [item.to_dict() for item in self.auxiliary_obligations]
        return result

    def digest(self) -> str:
        """Deterministic SHA-256 hex digest of this checkpoint quant map."""
        idx = self.rule_index
        if not idx.digest_hex.present:
            payload = encode_json(self.to_dict(), ensure_ascii=True)
            idx.digest_hex = Slot.of(hashlib.sha256(payload.encode("utf-8")).hexdigest())
        return idx.digest_hex.value

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "provenance": encode(self.provenance),
            "schema_version": encode(self.schema_version),
            "native_float_dtype": encode(self.native_float_dtype),
            "model_quant_type": encode(self.model_quant_type),
            "rules": encode(self.rules),
            "layer_exceptions": encode(self.layer_exceptions),
            "auxiliary_buffers": encode(self.auxiliary_buffers),
            "hf_quant_config": encode(self.hf_quant_config),
            "ignored_modules": encode(self.ignored_modules),
            "cache_rule": encode(self.cache_rule),
            "auxiliary_obligations": encode(self.auxiliary_obligations),
        }


__all__ = [
    "CACHE_QUANT_PROVENANCES",
    "CACHE_QUANT_SCOPES",
    "CHECKPOINT_FORMATS",
    "CHECKPOINT_ORIGINS",
    "CHECKPOINT_QUANT_MAP_SCHEMA",
    "MODEL_SCOPES",
    "AuxiliaryParamObligation",
    "CacheQuantProvenance",
    "CacheQuantRule",
    "CacheQuantScope",
    "CheckpointFormat",
    "CheckpointOrigin",
    "CheckpointProvenance",
    "CheckpointQuantMap",
    "LayerQuantException",
    "ModelScope",
    "QuantRuleIndex",
    "TensorPresenceDomain",
    "TensorQuantRule",
]
