# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] mindie-graded-unit/1 parser, _UniqueLoader YAML guard, semantic_digest, and schema validation.

[Invariants]
- _UniqueLoader rejects duplicate YAML mapping keys at any nesting depth.
- Orthogonal tier x category x evidence_strength validation; L1 strictly forbids
  single_observation and hypothesis; L4 reproduced_empirical requires ablation_receipt.
- _common/ directories only permit L1 units.
- semantic_digest excludes domain_path/node_path/revision and never injects default status
  into raw_frontmatter so 1->N git mv produces zero digest drift.
- Two-state lifecycle strictly limited to active | deprecated(replaced_by).
- Zero sqlite3 or state_store imports; zero disk writes.
[Timeouts & Locks] None (pure CPU parsing and validation).
[Side-Effect Policy] None.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import yaml

from mindie_agent.knowledge.api import (
    L1_ALLOWED_STRENGTHS,
    TIER_ALLOWED_CATEGORIES,
    UNIT_SCHEMA_VERSION,
    EvidenceStrength,
    GradedUnit,
    OriginTier,
    SourceLayer,
    UnitCategory,
    UnitIdentity,
    UnitProvenance,
    UnitStatus,
    UnitTier,
    UnitTriggers,
)
from mindie_agent.knowledge.uri import (
    MAX_UNIT_FILE_BYTES,
    is_common_node_path,
    validate_corpus_relpath,
    validate_node_path,
    validate_unit_id,
    validate_unit_path_budget,
)

__all__ = (
    "UnitValidationError",
    "_UniqueLoader",
    "canonical_json",
    "compute_semantic_digest",
    "estimate_text_tokens",
    "freeze_mapping",
    "load_yaml_unique",
    "parse_unit_bytes",
    "parse_unit_text",
    "render_unit_markdown",
    "split_frontmatter",
)

_DIGEST_EXCLUDED_KEYS: frozenset[str] = frozenset({"domain_path", "node_path", "revision"})
_VALID_TIERS: frozenset[str] = frozenset({"L1", "L2", "L3", "L4"})
_VALID_STRENGTHS: frozenset[str] = frozenset(
    {
        "hardware_spec",
        "software_contract",
        "reproduced_empirical",
        "single_observation",
        "hypothesis",
    }
)
_VALID_STATUSES: frozenset[str] = frozenset({"active", "deprecated"})
_VALID_ORIGIN_TIERS: frozenset[str] = frozenset({"public", "contribute", "local-only"})
_VALID_SOURCE_LAYERS: frozenset[str] = frozenset({"feed", "local"})


class UnitValidationError(ValueError):
    """Raised when a mindie-graded-unit/1 document violates schema or structural invariants."""

    def __init__(self, message: str, *, errors: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.errors: tuple[str, ...] = tuple(errors) if errors else (message,)


_BASE_YAML_LOADER: type[Any] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _UniqueLoader(_BASE_YAML_LOADER):  # type: ignore[misc,valid-type]
    """YAML CSafeLoader/SafeLoader rejecting duplicate mapping keys in a single pass."""


def _construct_unique_mapping(
    loader: _UniqueLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"duplicate YAML key: {key!r}",
                    key_node.start_mark,
                )
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"unhashable YAML key: {key!r}",
                key_node.start_mark,
            ) from exc
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_yaml_unique(text: str) -> Any:
    """Parse YAML strictly using _UniqueLoader (rejecting duplicate keys and unsafe tags)."""
    try:
        return yaml.load(text, Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise UnitValidationError(f"Invalid YAML frontmatter: {exc}") from exc


def _to_json_native(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _to_json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_native(v) for v in value]
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return value


def canonical_json(value: Any) -> str:
    """Deterministic compact JSON serializer forbidding NaN/Infinity."""
    return json.dumps(
        _to_json_native(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def freeze_value(value: Any) -> Any:
    """Recursively freeze dicts/lists into MappingProxyType/tuple for immutable snapshots."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze_value(v) for v in value)
    return value


def parse_unit_status(value: object) -> UnitStatus:
    if not isinstance(value, str) or value not in _VALID_STATUSES:
        raise UnitValidationError(f"Invalid status {value!r}: must be 'active' or 'deprecated'")
    return cast(UnitStatus, value)


def parse_origin_tier(value: object) -> OriginTier:
    if not isinstance(value, str) or value not in _VALID_ORIGIN_TIERS:
        raise UnitValidationError(f"Invalid origin_tier {value!r}")
    return cast(OriginTier, value)


def freeze_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a deeply immutable MappingProxyType copy of mapping."""
    return cast(Mapping[str, Any], freeze_value(dict(mapping)))


def compute_semantic_digest(raw_frontmatter: Mapping[str, Any], body: str) -> str:
    """Compute location-independent, revision-independent SHA-256 semantic digest.

    Never mutates raw_frontmatter or injects default keys (e.g. status: active) so historical
    506 units preserve 100% bit-identical digests across 1->N directory subdivisions.
    """
    normalized_meta = {
        k: v for k, v in raw_frontmatter.items() if k not in _DIGEST_EXCLUDED_KEYS
    }
    normalized_body = body.replace("\r\n", "\n").replace("\r", "\n").strip() + "\n"
    payload = canonical_json([normalized_meta, normalized_body]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def estimate_text_tokens(text: str) -> int:
    """Fast O(1) byte-proportional token estimate: ceil(utf8_bytes / 4)."""
    utf8_bytes = len(text.encode("utf-8"))
    return (utf8_bytes + 3) // 4


def split_frontmatter(text: str) -> tuple[str, str]:
    """Split a Markdown unit document into (raw_yaml_frontmatter, body)."""
    if text.startswith("\ufeff"):
        raise UnitValidationError("Unit text must not contain a UTF-8 BOM")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        raise UnitValidationError("Unit document must begin with YAML frontmatter delimiter '---'")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise UnitValidationError("Unterminated YAML frontmatter: missing closing '---'")

    fm_text = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return fm_text, body


def _as_str_tuple(raw: Any, field_name: str, *, allow_none: bool = True) -> tuple[str, ...]:
    if raw is None and allow_none:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise UnitValidationError(f"Field {field_name!r} must be a list of strings")
    items: list[str] = []
    for elem in raw:
        if not isinstance(elem, str) or not elem.strip():
            raise UnitValidationError(
                f"Field {field_name!r} must contain non-empty strings, got {elem!r}"
            )
        items.append(elem.strip())
    return tuple(items)


def _as_unique_unit_id_tuple(
    raw: Any,
    field_name: str,
    *,
    self_unit_id: str,
) -> tuple[str, ...]:
    items = _as_str_tuple(raw, field_name, allow_none=True)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        try:
            uid = validate_unit_id(item)
        except ValueError as exc:
            raise UnitValidationError(f"Invalid unit_id in {field_name!r}: {exc}") from exc
        if uid == self_unit_id:
            raise UnitValidationError(
                f"Field {field_name!r} must not self-reference {self_unit_id!r}"
            )
        if uid not in seen:
            seen.add(uid)
            ordered.append(uid)
    return tuple(ordered)


def _parse_triggers(raw: Any) -> UnitTriggers:
    if raw is None:
        return UnitTriggers()
    if not isinstance(raw, Mapping):
        raise UnitValidationError("Field 'triggers' must be a mapping")
    return UnitTriggers(
        error_signatures=_as_str_tuple(raw.get("error_signatures"), "triggers.error_signatures"),
        keywords=_as_str_tuple(raw.get("keywords"), "triggers.keywords"),
    )


def _parse_provenance(
    raw: Any,
    *,
    tier: UnitTier,
    evidence_strength: EvidenceStrength,
    strict_ablation_receipt: bool = False,
) -> UnitProvenance:
    if not isinstance(raw, Mapping):
        raise UnitValidationError("Field 'provenance' is required and must be a mapping")
    source_type = raw.get("source_type")
    source_locator = raw.get("source_locator")
    if not isinstance(source_type, str) or not source_type.strip():
        raise UnitValidationError("provenance.source_type must be a non-empty string")
    if not isinstance(source_locator, str) or not source_locator.strip():
        raise UnitValidationError("provenance.source_locator must be a non-empty string")

    evidence_refs = _as_str_tuple(raw.get("evidence_refs"), "provenance.evidence_refs")
    supersedes = _as_str_tuple(raw.get("supersedes"), "provenance.supersedes")

    source_digest_raw = raw.get("source_digest")
    if source_digest_raw is not None and not isinstance(source_digest_raw, str):
        raise UnitValidationError("provenance.source_digest must be a string when provided")

    exp_status_raw = raw.get("experiment_status")
    if exp_status_raw is not None and not isinstance(exp_status_raw, str):
        raise UnitValidationError("provenance.experiment_status must be a string when provided")

    ablation_raw = raw.get("ablation_receipt")
    if ablation_raw is not None and not isinstance(ablation_raw, Mapping):
        raise UnitValidationError("provenance.ablation_receipt must be a mapping when provided")
    if (
        tier == "L4"
        and evidence_strength == "reproduced_empirical"
        and not ablation_raw
        and (strict_ablation_receipt or not evidence_refs)
    ):
        raise UnitValidationError(
            "L4 units with evidence_strength='reproduced_empirical' require a non-empty "
            "provenance.ablation_receipt"
        )

    ablation_frozen = freeze_mapping(ablation_raw) if ablation_raw is not None else None
    return UnitProvenance(
        source_type=source_type.strip(),
        source_locator=source_locator.strip(),
        evidence_refs=evidence_refs,
        source_digest=source_digest_raw.strip() if source_digest_raw else None,
        experiment_status=exp_status_raw.strip() if exp_status_raw else None,
        ablation_receipt=ablation_frozen,
        supersedes=supersedes,
    )


def _validate_core_fields(
    raw_meta: Mapping[str, Any],
    *,
    node_path: str,
) -> tuple[
    str,
    int,
    UnitTier,
    UnitCategory,
    EvidenceStrength,
    UnitStatus,
    str,
    str,
    Mapping[str, Any],
]:
    schema = raw_meta.get("schema")
    if schema != UNIT_SCHEMA_VERSION:
        raise UnitValidationError(
            f"Unsupported unit schema {schema!r}: expected {UNIT_SCHEMA_VERSION!r}"
        )

    raw_id = raw_meta.get("id")
    if not isinstance(raw_id, str):
        raise UnitValidationError("Field 'id' is required and must be a string")
    try:
        unit_id = validate_unit_id(raw_id)
        validate_node_path(node_path)
        validate_unit_path_budget(node_path, unit_id)
    except ValueError as exc:
        raise UnitValidationError(str(exc)) from exc

    rev = raw_meta.get("revision")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1:
        raise UnitValidationError(f"Field 'revision' must be a positive integer >= 1, got {rev!r}")

    tier_raw = raw_meta.get("tier")
    if not isinstance(tier_raw, str) or tier_raw not in _VALID_TIERS:
        raise UnitValidationError(f"Invalid tier {tier_raw!r}: must be one of L1, L2, L3, L4")
    tier = cast(UnitTier, tier_raw)

    if is_common_node_path(node_path) and tier != "L1":
        raise UnitValidationError(
            f"_common/ directories only permit L1 units, got tier={tier!r} at {node_path!r}"
        )

    cat_raw = raw_meta.get("category")
    allowed_cats = TIER_ALLOWED_CATEGORIES[tier]
    if not isinstance(cat_raw, str) or cat_raw not in allowed_cats:
        raise UnitValidationError(
            f"Category {cat_raw!r} is not allowed for tier {tier}: "
            f"expected one of {sorted(allowed_cats)}"
        )
    category = cast(UnitCategory, cat_raw)

    strength_raw = raw_meta.get("evidence_strength")
    if not isinstance(strength_raw, str) or strength_raw not in _VALID_STRENGTHS:
        raise UnitValidationError(
            f"Invalid evidence_strength {strength_raw!r}: "
            f"must be one of {sorted(_VALID_STRENGTHS)}"
        )
    strength = cast(EvidenceStrength, strength_raw)
    if tier == "L1" and strength not in L1_ALLOWED_STRENGTHS:
        raise UnitValidationError(
            f"L1 units forbid evidence_strength={strength!r}; "
            f"allowed: {sorted(L1_ALLOWED_STRENGTHS)}"
        )

    raw_status = raw_meta.get("status")
    if not isinstance(raw_status, str) or not raw_status.strip():
        raise UnitValidationError("Field 'status' is required")
    status = parse_unit_status(raw_status)

    title = raw_meta.get("title")
    if not isinstance(title, str) or not title.strip():
        raise UnitValidationError("Field 'title' must be a non-empty string")
    summary_raw = raw_meta.get("summary")
    if summary_raw is None:
        summary_str = title.strip()
    elif isinstance(summary_raw, str) and summary_raw.strip():
        summary_str = summary_raw.strip()
    else:
        raise UnitValidationError("Field 'summary' must be a non-empty string when provided")

    cond_raw = raw_meta.get("conditions")
    if cond_raw is None:
        conditions: Mapping[str, Any] = MappingProxyType({})
    elif isinstance(cond_raw, Mapping):
        conditions = freeze_mapping(cond_raw)
    else:
        raise UnitValidationError("Field 'conditions' must be a mapping when provided")

    return (
        unit_id,
        rev,
        tier,
        category,
        strength,
        status,
        title.strip(),
        summary_str,
        conditions,
    )


def parse_unit_text(
    text: str,
    *,
    node_path: str,
    source_layer: SourceLayer = "feed",
    origin_tier: OriginTier = "public",
    relative_path: str = "",
    file_sha256: str = "",
    reject_crlf: bool = False,
    strict_ablation_receipt: bool = False,
) -> GradedUnit:
    """Parse and strictly validate a mindie-graded-unit/1 Markdown document."""
    if source_layer not in _VALID_SOURCE_LAYERS:
        raise UnitValidationError(f"Invalid source_layer {source_layer!r}")
    parse_origin_tier(origin_tier)
    if reject_crlf and "\r" in text:
        raise UnitValidationError("Unit file must use Unix LF line endings (CR forbidden)")

    raw_bytes = text.encode("utf-8")
    if len(raw_bytes) > MAX_UNIT_FILE_BYTES:
        raise UnitValidationError(
            f"Unit file size ({len(raw_bytes)} B) exceeds limit ({MAX_UNIT_FILE_BYTES} B)"
        )
    if relative_path:
        try:
            validate_corpus_relpath(relative_path)
        except ValueError as exc:
            raise UnitValidationError(str(exc)) from exc

    fm_text, body = split_frontmatter(text)
    if not body.strip():
        raise UnitValidationError("Unit Markdown body must not be empty")

    raw_meta = load_yaml_unique(fm_text)
    if not isinstance(raw_meta, Mapping):
        raise UnitValidationError("YAML frontmatter must be a mapping")

    validation_meta = raw_meta
    # Apply the v1 migration for validation while preserving the source frontmatter.
    if raw_meta.get("schema") == "mindie-graded-unit/1" and "status" not in raw_meta:
        validation_meta = {**raw_meta, "status": "active"}

    (
        unit_id,
        revision,
        tier,
        category,
        strength,
        status,
        title,
        summary,
        conditions,
    ) = _validate_core_fields(validation_meta, node_path=node_path)

    inherits_from = _as_unique_unit_id_tuple(
        raw_meta.get("inherits_from"),
        "inherits_from",
        self_unit_id=unit_id,
    )
    replaced_by = _as_unique_unit_id_tuple(
        raw_meta.get("replaced_by"),
        "replaced_by",
        self_unit_id=unit_id,
    )
    if status == "active" and replaced_by:
        raise UnitValidationError("Active units must not declare replaced_by")

    triggers = _parse_triggers(raw_meta.get("triggers"))
    provenance = _parse_provenance(
        raw_meta.get("provenance"),
        tier=tier,
        evidence_strength=strength,
        strict_ablation_receipt=strict_ablation_receipt,
    )

    digest = compute_semantic_digest(raw_meta, body)
    normalized_body = body.strip() + "\n"
    resolved_sha = file_sha256 or hashlib.sha256(raw_bytes).hexdigest()
    resolved_rel = relative_path or f"nodes/{node_path}/{unit_id}.md"

    return GradedUnit(
        identity=UnitIdentity(unit_id=unit_id, revision=revision, node_path=node_path),
        tier=tier,
        category=category,
        evidence_strength=strength,
        status=status,
        title=title,
        summary=summary,
        conditions=conditions,
        triggers=triggers,
        inherits_from=inherits_from,
        replaced_by=replaced_by,
        provenance=provenance,
        body=normalized_body,
        semantic_digest=digest,
        body_token_estimate=estimate_text_tokens(normalized_body),
        source_layer=source_layer,
        origin_tier=origin_tier,
        relative_path=resolved_rel,
        file_sha256=resolved_sha,
        raw_frontmatter=freeze_mapping(raw_meta),
    )


def parse_unit_bytes(
    data: bytes,
    *,
    node_path: str,
    source_layer: SourceLayer = "feed",
    origin_tier: OriginTier = "public",
    relative_path: str = "",
    file_sha256: str = "",
    reject_crlf: bool = True,
    strict_ablation_receipt: bool = False,
) -> GradedUnit:
    """Validate raw bytes (<=256KiB, no UTF-8 BOM, LF-only) and parse GradedUnit."""
    if len(data) > MAX_UNIT_FILE_BYTES:
        raise UnitValidationError(
            f"Unit file size ({len(data)} B) exceeds limit ({MAX_UNIT_FILE_BYTES} B)"
        )
    if data.startswith(b"\xef\xbb\xbf"):
        raise UnitValidationError("Unit file must not contain a UTF-8 BOM")
    if reject_crlf and b"\r" in data:
        raise UnitValidationError("Unit file must use Unix LF line endings (CR forbidden)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnitValidationError(f"Unit file is not valid UTF-8: {exc}") from exc
    resolved_sha = file_sha256 or hashlib.sha256(data).hexdigest()
    return parse_unit_text(
        text,
        node_path=node_path,
        source_layer=source_layer,
        origin_tier=origin_tier,
        relative_path=relative_path,
        file_sha256=resolved_sha,
        reject_crlf=reject_crlf,
        strict_ablation_receipt=strict_ablation_receipt,
    )


def render_unit_markdown(unit: GradedUnit) -> str:
    """Render a GradedUnit to canonical LF-only Markdown with YAML frontmatter."""
    fm: dict[str, Any] = {
        "schema": UNIT_SCHEMA_VERSION,
        "id": unit.unit_id,
        "revision": unit.revision,
        "tier": unit.tier,
        "category": unit.category,
        "evidence_strength": unit.evidence_strength,
        "status": unit.status,
        "title": unit.title,
        "summary": unit.summary,
        "conditions": _to_json_native(unit.conditions),
    }
    if unit.triggers.error_signatures or unit.triggers.keywords:
        fm["triggers"] = {
            "error_signatures": list(unit.triggers.error_signatures),
            "keywords": list(unit.triggers.keywords),
        }
    if unit.inherits_from:
        fm["inherits_from"] = list(unit.inherits_from)
    if unit.replaced_by:
        fm["replaced_by"] = list(unit.replaced_by)
    prov: dict[str, Any] = {
        "source_type": unit.provenance.source_type,
        "source_locator": unit.provenance.source_locator,
    }
    if unit.provenance.evidence_refs:
        prov["evidence_refs"] = list(unit.provenance.evidence_refs)
    if unit.provenance.source_digest:
        prov["source_digest"] = unit.provenance.source_digest
    if unit.provenance.experiment_status:
        prov["experiment_status"] = unit.provenance.experiment_status
    if unit.provenance.ablation_receipt:
        prov["ablation_receipt"] = _to_json_native(unit.provenance.ablation_receipt)
    if unit.provenance.supersedes:
        prov["supersedes"] = list(unit.provenance.supersedes)
    fm["provenance"] = prov

    yaml_text = yaml.safe_dump(
        fm,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")
    body = unit.body.replace("\r\n", "\n").replace("\r", "\n").strip()
    return f"---\n{yaml_text}\n---\n\n{body}\n"
