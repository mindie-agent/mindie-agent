# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified single-source Ascend operator ABI & builder registry (schema v3).

[Role]
  Index ``data/ascend_op_abi_registry.json`` (``mindie-op-abi-registry/3``)
  once by byte span, resolve operator names by exact name/alias only (never by
  prefix), resolve canonical bench builders and ``abi_id``/``repro_recipe``
  metadata from the same single source of truth, gate captured occurrences on
  an explicit CANN release and optional ABI identity, project
  ``mindie-bench-builders/1`` for ``bench abi --export-builders``, and expose
  ``inspect-op-abi`` with deterministic ``<= 250``-token byte-offset paging
  (zero MCP).

[Invariants]
  * No prefix or fuzzy name matching exists.  ``aclnnMatmulBogusV999`` and
    ``aclnnFlashAttentionVarLenScoreV999`` are uncatalogued; they return
    ``unknown_abi`` with every raw descriptor preserved.
  * A missing release blocks binding. Unverified modern releases preserve
    the requested release and carry a qualification warning.
  * The registry text is scanned once per (mtime, size); a lookup parses only
    its own byte span.  Full validation runs in ``load_catalog`` for
    CLI/summary/builder projection.
  * Compact CLI cards and paginated responses use a 250-token budget.
    Explicit larger lists and ``--full`` cards report when they exceed it.
    Direct Python resolvers remain lossless.

[Timeouts & Locks]
  One bounded file read per registry mtime/size plus cached span/lookup tables.
  No waits, subprocesses or hardware access.

[Side-Effect Policy]
  Read-only except for the optional ``--output`` file written by ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from mindie_agent.contracts.abi_invocation import AbiEcosystem, L1BackendKind
from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_broadcast
from mindie_agent.profiler.sources.errors import ProfilerUsageError
from mindie_agent.profiler.sources.values import bounded_mapping

from .op_abi_binding import (
    BINDING_SCHEMA,
    _field,
    bind_resolved_occurrence,
    build_qualification,
    captured_version,
    operator_name,
    row_attrs,
)
from .op_api_paging import (
    DEFAULT_LIST_PAGE_SIZE,
    build_registry_ndjson_index,
    list_registry_page,
    read_registry_span,
    span_page,
)
from .token_budget import TOKENIZER_ID, estimate_tokens

REGISTRY_SCHEMA = "mindie-op-abi-registry/3"
CATALOG_SCHEMA = REGISTRY_SCHEMA
CARD_SCHEMA = "mindie-op-abi-card/2"
BUILDERS_EXPORT_SCHEMA = "mindie-bench-builders/1"
REGISTRY_DIRNAME = "data"
REGISTRY_FILENAME = "ascend_op_abi_registry.json"
CARD_TOKEN_LIMIT = 250
DIRECT_CARD_LIMIT = 20000
PADDING_MODES = ("masked_varlen", "grouped_prefix", "full_padded_tensor")
SURFACES = ("aclnn_c_api", "torch_npu_op", "vllm_ascend_op", "hccl_collective")

_L1_BACKEND_BY_ECOSYSTEM: dict[AbiEcosystem, L1BackendKind] = {
    "cann_aclnn": L1BackendKind.CANN_ACLNN,
    "vllm_ascend_csrc": L1BackendKind.CUSTOM_CSRC,
    "triton": L1BackendKind.TRITON_ASCEND,
    "tilelang": L1BackendKind.TILELANG_PTO,
    "pto": L1BackendKind.TILELANG_PTO,
}


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def registry_path() -> Path:
    """Return the canonical path to the unified v3 operator/builder registry JSON."""
    return Path(__file__).resolve().parents[1] / REGISTRY_DIRNAME / REGISTRY_FILENAME


def _catalog_path() -> Path:
    return registry_path()


def _skip_string(text: str, index: int) -> int:
    index += 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
        elif text[index] == '"':
            return index + 1
        else:
            index += 1
    raise ProfilerUsageError("unterminated JSON string in operator registry")


def _scan_object_spans(text: str, field_name: str, *, required: bool) -> dict[str, tuple[int, int]]:
    """Scan top-level object member spans for ``field_name`` without full JSON decode."""
    match = re.search(rf'"{re.escape(field_name)}"\s*:\s*\{{', text)
    if not match:
        if required:
            raise ProfilerUsageError(f"operator registry has no {field_name} object")
        return {}
    index = match.end()
    spans: dict[str, tuple[int, int]] = {}
    while True:
        while index < len(text) and text[index] in " \n\r\t,":
            index += 1
        if index >= len(text):
            raise ProfilerUsageError(f"unterminated {field_name} object")
        if text[index] == "}":
            break
        if text[index] != '"':
            raise ProfilerUsageError(f"malformed {field_name} key")
        end = _skip_string(text, index)
        key = json.loads(text[index:end])
        index = end
        while index < len(text) and text[index] != ":":
            index += 1
        index += 1
        while index < len(text) and text[index] in " \n\r\t":
            index += 1
        start, depth = index, 0
        while index < len(text):
            if text[index] == '"':
                index = _skip_string(text, index)
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        spans[str(key)] = (start, index + 1)
        index += 1
    return spans


def _scan_index(text: str) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], dict[str, str]]:
    """Return operator spans, builder spans, and alias map without parsing full entries."""
    spans = _scan_object_spans(text, "operators", required=True)
    builder_spans = _scan_object_spans(text, "builders", required=False)
    alias_match = re.search(r'"aliases"\s*:\s*\{', text)
    aliases: dict[str, str] = {}
    if alias_match:
        cursor = alias_match.end()
        while True:
            while cursor < len(text) and text[cursor] in " \n\r\t,":
                cursor += 1
            if cursor >= len(text) or text[cursor] == "}":
                break
            key_end = _skip_string(text, cursor)
            alias = json.loads(text[cursor:key_end])
            cursor = key_end
            while text[cursor] != ":":
                cursor += 1
            cursor += 1
            while text[cursor] in " \n\r\t":
                cursor += 1
            value_end = _skip_string(text, cursor)
            aliases[str(alias)] = json.loads(text[cursor:value_end])
            cursor = value_end
    return spans, builder_spans, aliases


@lru_cache(maxsize=8)
def _catalog_index(path_str: str, mtime_ns: int, size: int) -> dict[str, Any]:
    path = Path(path_str)
    try:
        text = path.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot read operator registry {path}: {exc}") from exc
    try:
        spans, builder_spans, aliases = _scan_index(text)
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"invalid operator registry {path}: {exc}") from exc
    return {
        "path": str(path.resolve()), "mtime_ns": mtime_ns, "stat_size": size,
        "text": text, "spans": spans, "builder_spans": builder_spans,
        "aliases": aliases,
        "sha256": "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "size": len(text.encode("utf-8")),
    }


def _index(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else _catalog_path()
    try:
        stat = target.stat()
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"operator registry not found: {target}") from exc
    return _catalog_index(str(target.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache
def _registry_tables(path_str: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """Build cached ``abi_id`` lookup table, paging config, and NDJSON byte-offset index."""
    index = _catalog_index(path_str, mtime_ns, size)
    try:
        doc = json.loads(index["text"])
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"invalid operator registry: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != REGISTRY_SCHEMA:
        raise ProfilerUsageError(f"expected schema {REGISTRY_SCHEMA}")

    abi_map: dict[str, tuple[str, str]] = {}
    ndjson_rows: list[dict[str, Any]] = []
    op_versions: dict[str, tuple[str, ...]] = {}
    entry_version_clauses: list[tuple[tuple[str, ...], ...]] = []
    for name, entry in (doc.get("operators") or {}).items():
        if not isinstance(entry, dict):
            continue
        abi_val = _text(entry.get("abi_id"))
        if abi_val:
            abi_key = abi_val.lower()
            if abi_key in abi_map:
                prev_kind, prev_name = abi_map[abi_key]
                raise ProfilerUsageError(
                    f"duplicate abi_id {abi_val!r}: operator:{name} collides with {prev_kind}:{prev_name}"
                )
            abi_map[abi_key] = ("operator", str(name))
        ndjson_rows.append({
            "op": str(name),
            "family": str(entry.get("family") or ""),
            "kind": "operator",
            "pipe": str(entry.get("pipe") or ""),
        })
        op_copy = dict(entry)
        _extend_hc_versions(path_str, str(name), op_copy)
        versions = tuple(str(item) for item in op_copy.get("cann_versions") or ())
        op_versions[str(name)] = versions
        entry_version_clauses.append((versions,))

    cann_versions = tuple(str(item) for item in doc.get("cann_versions") or ())
    for b_id, entry in (doc.get("builders") or {}).items():
        if not isinstance(entry, dict):
            continue
        abi_val = _text(entry.get("abi_id"))
        if abi_val:
            abi_key = abi_val.lower()
            if abi_key in abi_map:
                prev_kind, prev_name = abi_map[abi_key]
                raise ProfilerUsageError(
                    f"duplicate abi_id {abi_val!r}: builder:{b_id} collides with {prev_kind}:{prev_name}"
                )
            abi_map[abi_key] = ("builder", str(b_id))
        ndjson_rows.append({
            "op": str(b_id),
            "family": str(entry.get("family") or ""),
            "kind": "builder",
            "pipe": str(entry.get("pipe") or ""),
        })
        clauses: list[tuple[str, ...]] = []
        declared_b = entry.get("cann_versions")
        if isinstance(declared_b, (list, tuple)) and declared_b:
            clauses.append(tuple(str(item) for item in declared_b))
        linked_op = entry.get("catalog_operator")
        if linked_op and str(linked_op) in op_versions:
            clauses.append(op_versions[str(linked_op)])
        if not clauses:
            clauses.append(cann_versions)
        entry_version_clauses.append(tuple(clauses))

    ndjson_bytes, ndjson_offsets = build_registry_ndjson_index(ndjson_rows)
    paging = doc.get("paging")
    paging_raw = paging if isinstance(paging, dict) else {}
    max_tokens = int(paging_raw.get("max_tokens") or CARD_TOKEN_LIMIT)
    default_span_bytes = int(paging_raw.get("default_span_bytes") or max_tokens)
    return {
        "abi_map": abi_map,
        "cann_versions": cann_versions,
        "ndjson_rows": tuple(ndjson_rows),
        "entry_version_clauses": tuple(entry_version_clauses),
        "ndjson_bytes": ndjson_bytes,
        "ndjson_offsets": ndjson_offsets,
        "max_tokens": max_tokens,
        "default_span_bytes": default_span_bytes,
    }


def _tables(path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    index = _index(path)
    return index, _registry_tables(index["path"], index["mtime_ns"], index["stat_size"])


def _normalize_cann_version(version: str) -> str:
    return version[:-2] if re.fullmatch(r"[0-9]+\.[0-9]+\.0", version) else version


def _cann_version_declared(version: str, declared: Iterable[str]) -> bool:
    normalized = _normalize_cann_version(version)
    return any(_normalize_cann_version(item) == normalized for item in declared)


def _extend_hc_versions(catalog_path: str, name: str, entry: dict[str, Any]) -> None:
    # The shipped mHC builders inherit the version tags from these linked operators.
    if name in {"HcPre", "HcPost"} and catalog_path == str(registry_path().resolve()):
        versions = entry.get("cann_versions")
        if isinstance(versions, list) and versions and versions[-1] == "9.2" and "9.3" not in versions:
            versions.append("9.3")


def _entry(index: Mapping[str, Any], name: str) -> dict[str, Any]:
    span = index["spans"].get(name)
    if span is None:
        raise ProfilerUsageError(f"operator not catalogued: {name!r}")
    try:
        entry = json.loads(index["text"][span[0]:span[1]])
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"invalid entry {name!r}: {exc}") from exc
    if not isinstance(entry, dict):
        raise ProfilerUsageError(f"operator entry {name!r} is not an object")
    _extend_hc_versions(index["path"], name, entry)
    return entry


def _builder(index: Mapping[str, Any], builder_id: str) -> dict[str, Any]:
    span = index["builder_spans"].get(builder_id)
    if span is None:
        raise ProfilerUsageError(f"builder not registered: {builder_id!r}")
    try:
        entry = json.loads(index["text"][span[0]:span[1]])
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"invalid builder entry {builder_id!r}: {exc}") from exc
    if not isinstance(entry, dict):
        raise ProfilerUsageError(f"builder entry {builder_id!r} is not an object")
    return entry


def _validate_entry(name: str, entry: Mapping[str, Any], versions: set[str]) -> None:
    if not isinstance(entry, dict):
        raise ProfilerUsageError(f"{name}: operator entry must be an object")
    if not isinstance(entry.get("abi_id"), str) or not str(entry["abi_id"]).strip():
        raise ProfilerUsageError(f"{name}: missing non-empty abi_id")
    padding = entry.get("padding_semantics")
    if not isinstance(padding, dict) or padding.get("mode") not in PADDING_MODES:
        raise ProfilerUsageError(f"{name}: invalid padding_semantics")
    slots = entry.get("c_abi_slots")
    if not isinstance(slots, dict) or not isinstance(slots.get("parameters"), list):
        raise ProfilerUsageError(f"{name}: missing c_abi_slots.parameters")
    if entry.get("surface") not in SURFACES:
        raise ProfilerUsageError(f"{name}: invalid surface")
    declared = {_normalize_cann_version(str(item)) for item in entry.get("cann_versions") or ()}
    if not declared <= versions:
        raise ProfilerUsageError(f"{name}: unknown CANN version tag")
    if not isinstance(entry.get("sources"), list) or not entry["sources"]:
        raise ProfilerUsageError(f"{name}: no pinned source")


def _validate_builder(
    name: str,
    entry: Mapping[str, Any],
    operators: Mapping[str, Any],
    versions: set[str] | None = None,
) -> None:
    if not isinstance(entry, dict):
        raise ProfilerUsageError(f"builder {name}: must be an object")
    for req in ("builder_id", "op_name", "abi_id", "family", "backend_kind", "upstream_abi"):
        if not isinstance(entry.get(req), str) or not str(entry[req]).strip():
            raise ProfilerUsageError(f"builder {name}: missing non-empty {req}")
    if entry.get("surface") not in SURFACES:
        raise ProfilerUsageError(f"builder {name}: invalid surface")
    if not isinstance(entry.get("supports_cold_ring"), bool):
        raise ProfilerUsageError(f"builder {name}: supports_cold_ring must be bool")
    if "cann_versions" in entry and entry["cann_versions"] is not None:
        raw_versions = entry["cann_versions"]
        if not isinstance(raw_versions, list) or not raw_versions:
            raise ProfilerUsageError(f"builder {name}: invalid cann_versions")
        declared = {_normalize_cann_version(str(item)) for item in raw_versions}
        if versions is not None and not declared <= versions:
            raise ProfilerUsageError(f"builder {name}: unknown CANN version tag")
    linked = entry.get("catalog_operator")
    if linked is not None and linked not in operators:
        raise ProfilerUsageError(f"builder {name}: linked catalog_operator {linked!r} missing")
    linked_abi = entry.get("catalog_abi_id")
    if linked is not None and linked_abi is not None and linked_abi != operators[linked].get("abi_id"):
        raise ProfilerUsageError(
            f"builder {name}: catalog_abi_id {linked_abi!r} disagrees with {linked!r}"
        )


def _assert_unique_abi_ids(
    operators: Mapping[str, Any], builders: Mapping[str, Any]
) -> None:
    seen: dict[str, str] = {}
    for kind, section in (("operator", operators), ("builder", builders)):
        for name, entry in section.items():
            abi_val = _text(entry.get("abi_id")) if isinstance(entry, Mapping) else ""
            if not abi_val:
                raise ProfilerUsageError(f"{kind} {name}: missing non-empty abi_id")
            abi_key = abi_val.lower()
            owner = f"{kind}:{name}"
            if abi_key in seen:
                raise ProfilerUsageError(
                    f"duplicate abi_id {abi_val!r}: {owner} collides with {seen[abi_key]}"
                )
            seen[abi_key] = owner


def load_catalog(path: str | Path | None = None) -> dict[str, Any]:
    """Validate and return the complete unified v3 registry (CLI/summary/export)."""
    index = _index(path)
    try:
        doc = json.loads(index["text"])
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"invalid operator registry: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != REGISTRY_SCHEMA:
        raise ProfilerUsageError(f"expected schema {REGISTRY_SCHEMA}")
    versions = {_normalize_cann_version(str(item)) for item in doc.get("cann_versions") or ()}
    operators = doc.get("operators")
    builders = doc.get("builders")
    if not isinstance(operators, dict) or not isinstance(builders, dict) or not versions:
        raise ProfilerUsageError("registry needs cann_versions[], operators{}, and builders{}")
    for name, entry in operators.items():
        _validate_entry(str(name), entry, versions)
        _extend_hc_versions(index["path"], name, entry)
    _assert_unique_abi_ids(operators, builders)
    for b_id, entry in builders.items():
        _validate_builder(str(b_id), entry, operators, versions)
    if len(operators) != len(index["spans"]):
        raise ProfilerUsageError("operator span index disagrees with parsed registry")
    if len(builders) != len(index["builder_spans"]):
        raise ProfilerUsageError("builder span index disagrees with parsed registry")
    return doc


def operator_names(path: str | Path | None = None) -> tuple[str, ...]:
    return tuple(_index(path)["spans"])


def builder_names(
    path: str | Path | None = None,
    *,
    canonical_only: bool = False,
) -> tuple[str, ...]:
    """Return sorted bench builder IDs registered in the unified v3 registry."""
    if not canonical_only:
        return tuple(_index(path)["builder_spans"])
    doc = load_catalog(path)
    return tuple(
        name for name, spec in doc["builders"].items()
        if isinstance(spec, dict) and spec.get("canonical")
    )


def _resolve_name(index: Mapping[str, Any], raw: str) -> tuple[str | None, str, str | None]:
    spans = index["spans"]
    if raw in spans:
        return raw, "exact", None
    lowered = raw.lower()
    for name in spans:
        if name.lower() == lowered:
            return name, "exact_casefold", None
    alias = index["aliases"].get(lowered)
    if alias == "__ambiguous__":
        return None, "", "ambiguous_alias"
    if alias:
        return alias, "alias", None
    return None, "", "uncatalogued_name"


def _resolve_builder_name(index: Mapping[str, Any], raw: str) -> str | None:
    spans = index["builder_spans"]
    if raw in spans:
        return raw
    lowered = raw.lower()
    for name in spans:
        if name.lower() == lowered:
            return name
    # Native names for builders without a standalone C-ABI operator card.
    alias = {
        "aclnnrecurrentkda": "fused_recurrent_kda",
        "aclnnchunkkdafwd": "chunk_kda_fwd",
        "fusedkdagating": "fused_gdn_gating",
        "kdagating": "fused_gdn_gating",
        "dspark": "block_sparse_attention_c8",
    }.get(lowered)
    return alias if alias in spans else None


def _warn_unverified_release(version: str) -> bool:
    release = re.fullmatch(r"(8|9)\.([0-9]+)(?:\.[0-9]+)?(?:[.rcRC-][0-9A-Za-z.-]+)?", version.strip())
    return release is not None and (release[1] == "9" or int(release[2]) >= 5)


def catalog_operator(
    op_name: str,
    *,
    cann_version: str | None = None,
    abi_id: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Resolve one C-ABI operator by exact name/alias and gate identity exactly."""
    raw = _text(op_name)
    if not raw:
        return None
    index = _index(path)
    canonical, match, reason = _resolve_name(index, raw)
    if canonical is None:
        return None
    entry = _entry(index, canonical)
    versions = [str(item) for item in entry.get("cann_versions") or ()]
    source_pinned = any(source.get("pinned") and source.get("sha256")
                        for source in entry.get("sources") or ())
    signature_status = str(entry["c_abi_slots"].get("signature_status") or
                           ("pinned" if source_pinned else "external_doc_unpinned"))
    version_ok = cann_version is not None and _cann_version_declared(str(cann_version), versions)
    abi_ok = abi_id is None or str(abi_id) == entry.get("abi_id")
    release_basis = str(entry.get("release_basis") or
                        "declared_compatibility_tags_not_build_verified")
    verified_versions = {str(item) for item in
                         entry.get("release_verified_versions") or ()}
    capture_verified = bool((entry.get("flatten_adapter") or {}).get(
        "verified_against_capture"))
    version_qualified = bool(version_ok and (
        _cann_version_declared(str(cann_version), verified_versions) or capture_verified))
    if cann_version is None:
        qualification_state = "version_not_requested"
    elif not version_ok:
        qualification_state = "release_not_declared"
    elif version_qualified:
        qualification_state = ("capture_verified" if capture_verified
                               else "schema_pinned")
    elif source_pinned:
        qualification_state = "schema_pinned_unverified"
    else:
        qualification_state = "release_unverified"
    return {
        "name": canonical, "entry": entry, "match": match,
        "requested_version": None if cann_version is None else str(cann_version),
        "versions": versions,
        "version_supported": version_ok,
        "release_warning": "unverified_cann_version" if (
            cann_version is not None and not version_ok and _warn_unverified_release(str(cann_version))
        ) else None,
        "version_qualified": version_qualified,
        "release_verified": bool(cann_version and str(cann_version) in verified_versions),
        "qualification_state": qualification_state,
        "release_basis": ("declared_not_build_verified" if "not_build_verified"
                          in release_basis else release_basis),
        "schema_pinned": bool(entry["c_abi_slots"].get("pinned")),
        "capture_verified": capture_verified,
        "signature_supported": bool(source_pinned and signature_status == "pinned"),
        "signature_status": signature_status,
        "abi_id": entry.get("abi_id"),
        "abi_id_supported": abi_ok,
        "unknown_reason": reason or (
            "missing_cann_version" if cann_version is None
            else "unverified_cann_version" if not version_ok
            else "abi_id_mismatch" if not abi_ok
            else None if source_pinned else "abi_signature_unpinned"),
    }


def builder_entry(
    builder_id: str,
    *,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return one bench builder entry by exact builder_id (case-insensitive)."""
    raw = _text(builder_id)
    if not raw:
        return None
    index = _index(path)
    resolved = _resolve_builder_name(index, raw)
    return None if resolved is None else _builder(index, resolved)


def lookup_by_abi_id(
    abi_id: str,
    *,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Resolve an exact ``abi_id`` (``sha256:...`` or ``builder.<id>``) to its registry entry."""
    raw = _text(abi_id)
    if not raw:
        return None
    index, tables = _tables(path)
    target = tables["abi_map"].get(raw.lower())
    if target is None:
        return None
    kind, name = target
    if kind == "operator":
        entry = _entry(index, name)
        return {
            "kind": "operator",
            "name": name,
            "abi_id": entry.get("abi_id"),
            "family": entry.get("family"),
            "surface": entry.get("surface"),
            "pipe": entry.get("pipe"),
            "entry": entry,
            "linked_operator": name,
            "linked_entry": entry,
            "repro_recipe": entry.get("repro_recipe") or {},
        }
    entry = _builder(index, name)
    linked_op = entry.get("catalog_operator")
    linked_entry = _entry(index, linked_op) if linked_op and linked_op in index["spans"] else None
    return {
        "kind": "builder",
        "name": name,
        "abi_id": entry.get("abi_id"),
        "family": entry.get("family"),
        "surface": entry.get("surface"),
        "pipe": entry.get("pipe"),
        "entry": entry,
        "linked_operator": linked_op,
        "linked_entry": linked_entry,
        "repro_recipe": entry.get("repro_recipe") or {},
    }


def _repro_recipe_payload(
    kind: str,
    name: str,
    entry: Mapping[str, Any],
    linked_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if kind == "operator":
        return {
            "schema": REGISTRY_SCHEMA,
            "kind": "operator",
            "name": name,
            "abi_id": entry.get("abi_id"),
            "family": entry.get("family"),
            "surface": entry.get("surface"),
            "pipe": entry.get("pipe"),
            "c_abi_slots": entry.get("c_abi_slots"),
            "repro_recipe": entry.get("repro_recipe") or {},
            "catalog_operator": name,
            "builder_ids": list(entry.get("builder_ids") or ()),
            "supports_cold_ring": entry.get("surface") != "hccl_collective",
        }
    return {
        "schema": REGISTRY_SCHEMA,
        "kind": "builder",
        "name": name,
        "builder_id": entry.get("builder_id"),
        "abi_id": entry.get("abi_id"),
        "family": entry.get("family"),
        "surface": entry.get("surface"),
        "pipe": entry.get("pipe"),
        "c_abi_slots": (
            linked_entry.get("c_abi_slots")
            if linked_entry is not None
            else entry.get("c_abi_slots")
        ),
        "repro_recipe": entry.get("repro_recipe") or {},
        "catalog_operator": entry.get("catalog_operator"),
        "catalog_abi_id": entry.get("catalog_abi_id"),
        "catalog_repro_recipe": (
            linked_entry.get("repro_recipe") if linked_entry is not None else None
        ),
        "supports_cold_ring": bool(entry.get("supports_cold_ring")),
    }


def _require_supported_cann_version(
    op_name: str,
    *,
    cann_version: str | None,
    path: str | Path | None = None,
    context_label: str | None = None,
) -> dict[str, Any] | None:
    match = catalog_operator(op_name, cann_version=cann_version, path=path)
    if match is None:
        return None
    if cann_version is not None and not match["version_supported"]:
        label = context_label or match["name"]
        raise ProfilerUsageError(
            f"{label} is not declared for CANN {cann_version}; "
            f"declared: {', '.join(match['versions']) or 'none'}"
        )
    return match


def _require_registry_cann_version(
    cann_version: str | None,
    *,
    path: str | Path | None = None,
    context_label: str = "registry",
) -> None:
    if cann_version is None:
        return
    _index_obj, tables = _tables(path)
    declared = tables["cann_versions"]
    if not _cann_version_declared(str(cann_version), declared):
        raise ProfilerUsageError(
            f"{context_label} is not declared for CANN {cann_version}; "
            f"declared: {', '.join(declared) or 'none'}"
        )


def _require_builder_cann_version(
    builder_name: str,
    entry: Mapping[str, Any],
    *,
    cann_version: str | None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    if cann_version is None:
        return None
    declared_versions = entry.get("cann_versions")
    if isinstance(declared_versions, (list, tuple)) and declared_versions:
        versions = [str(item) for item in declared_versions]
        if not _cann_version_declared(str(cann_version), versions):
            raise ProfilerUsageError(
                f"{builder_name} is not declared for CANN {cann_version}; "
                f"declared: {', '.join(versions) or 'none'}"
            )
    linked_op = entry.get("catalog_operator")
    if linked_op:
        return _require_supported_cann_version(
            str(linked_op),
            cann_version=cann_version,
            path=path,
            context_label=f"{builder_name} ({linked_op})",
        )
    if not (isinstance(declared_versions, (list, tuple)) and declared_versions):
        _require_registry_cann_version(
            cann_version,
            path=path,
            context_label=builder_name,
        )
    return None


def _require_entry_cann_version(
    kind: str,
    name: str,
    entry: Mapping[str, Any],
    *,
    cann_version: str | None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    if cann_version is None:
        return None
    if kind == "operator":
        return _require_supported_cann_version(name, cann_version=cann_version, path=path)
    return _require_builder_cann_version(name, entry, cann_version=cann_version, path=path)


def resolve_repro_recipe(
    selector: str,
    *,
    cann_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Resolve ``repro_recipe`` and ABI slot metadata by ``abi_id``, op name/alias, or builder ID."""
    raw = _text(selector)
    if not raw:
        return None
    by_abi = lookup_by_abi_id(raw, path=path)
    if by_abi is not None:
        _require_entry_cann_version(
            by_abi["kind"],
            by_abi["name"],
            by_abi["entry"],
            cann_version=cann_version,
            path=path,
        )
        return _repro_recipe_payload(
            by_abi["kind"], by_abi["name"], by_abi["entry"], by_abi["linked_entry"]
        )
    op_match = _require_supported_cann_version(
        raw, cann_version=cann_version, path=path
    )
    if op_match is not None:
        return _repro_recipe_payload("operator", op_match["name"], op_match["entry"])
    index = _index(path)
    b_name = _resolve_builder_name(index, raw)
    if b_name is None:
        return None
    entry = _builder(index, b_name)
    _require_builder_cann_version(b_name, entry, cann_version=cann_version, path=path)
    linked_op = entry.get("catalog_operator")
    linked_entry = _entry(index, linked_op) if linked_op and linked_op in index["spans"] else None
    return _repro_recipe_payload("builder", b_name, entry, linked_entry)


def export_registry_builders(path: str | Path | None = None) -> dict[str, Any]:
    """Project all bench builders from the unified v3 registry into ``mindie-bench-builders/1``."""
    doc = load_catalog(path)
    builders_list: list[dict[str, Any]] = []
    builders_by_id: dict[str, dict[str, Any]] = {}
    canonical: list[str] = []
    collective: list[str] = []
    for name in sorted(doc["builders"]):
        raw = doc["builders"][name]
        projected = {
            "builder_id": str(raw["builder_id"]),
            "op_name": str(raw["op_name"]),
            "abi_id": str(raw["abi_id"]),
            "family": str(raw["family"]),
            "surface": str(raw["surface"]),
            "pipe": str(raw["pipe"]),
            "backend_kind": str(raw["backend_kind"]),
            "upstream_abi": str(raw["upstream_abi"]),
            "candidates": list(raw.get("candidates") or ()),
            "extra_modules": list(raw.get("extra_modules") or ()),
            "supported_archs": list(raw.get("supported_archs") or ()),
            "supported_dtypes": list(raw.get("supported_dtypes") or ()),
            "supports_cold_ring": bool(raw["supports_cold_ring"]),
            "supports_aclgraph": bool(raw.get("supports_aclgraph", True)),
            "canonical": bool(raw.get("canonical", False)),
            "collective": bool(raw.get("collective", False)),
            "catalog_operator": raw.get("catalog_operator"),
            "catalog_abi_id": raw.get("catalog_abi_id"),
        }
        builders_list.append(projected)
        builders_by_id[name] = projected
        if projected["canonical"]:
            canonical.append(name)
        if projected["collective"]:
            collective.append(name)
    return {
        "schema": BUILDERS_EXPORT_SCHEMA,
        "registry_schema": str(doc["schema"]),
        "status": "ok",
        "backends": list(doc.get("backends") or ()),
        "builder_count": len(builders_list),
        "canonical_builder_count": len(canonical),
        "builders": builders_list,
        "builders_by_id": builders_by_id,
        "canonical_builders": canonical,
        "collective_ops": collective,
    }


def bind_captured_occurrence(row: Any, *, cann_version: str | None = None,
                             catalog: Any = None,
                             path: str | Path | None = None,
                             inspect_trace: bool = False) -> dict[str, Any]:
    """Bind one captured occurrence, preserving raw slots on every failure."""
    if isinstance(row, Mapping):
        from .abi_enrichment import derive_row_abi_invocation

        row = bounded_mapping(row, "capture row")
        if "abi_invocation" not in row:
            row = {**row, "abi_invocation": derive_row_abi_invocation(row, explicit_attrs=row_attrs(row))}
    version = cann_version if cann_version is not None else captured_version(row)
    captured_abi = _text(_field(row, "abi_id")) or None
    target = path if path is not None else (catalog if isinstance(catalog, (str, Path))
                                            else None)
    name = operator_name(row)
    capture_name = _text(_field(row, "name"))
    core = _text(_field(row, "core_type")) or _text(_field(row, "core"))
    tensor_broadcast = classify_cann_broadcast(capture_name, name, core=core) == "Copy_Layout"
    match = catalog_operator(name, cann_version=version, abi_id=captured_abi, path=target)
    signature = resolve_captured_signature(DEFAULT_ABI_REGISTRY, op_type=name, name=capture_name)
    if match is None and signature is not None:
        match = catalog_operator(signature.abi_id, cann_version=version, abi_id=captured_abi, path=target)
    if tensor_broadcast and match is not None and match["entry"]["surface"] == "hccl_collective":
        match = None
    binding = bind_resolved_occurrence(row, match, cann_version=version, inspect_trace=inspect_trace)
    if signature is not None:
        backend = (
            L1BackendKind.COMM_FABRIC_OFFLOAD
            if signature.family == L1BackendKind.COMM_FABRIC_OFFLOAD.value
            else _L1_BACKEND_BY_ECOSYSTEM.get(signature.ecosystem)
        )
        if backend is not None:
            binding["l1_backend_kind"] = backend.value
    return binding


def _compact_slots(slots: list[dict[str, Any]], limit: int = 24) -> str:
    rendered = [f"{slot['name']}:{slot['role']}{'?' if slot.get('optional') else ''}"
                for slot in slots[:limit]]
    if len(slots) > limit:
        rendered.append(f"+{len(slots) - limit}")
    return ",".join(rendered)


def _slot_names(slots: Any) -> list[str]:
    return [str(slot.get("name")) for slot in slots or ()
            if isinstance(slot, dict) and slot.get("name")]


def _slot_specs(slots: Any) -> list[dict[str, Any]]:
    fields = ("name", "c_name", "cat", "role", "optional", "mutable",
              "dtypes", "layouts", "undefined_means_null")
    return [{key: slot[key] for key in fields if key in slot}
            for slot in slots or () if isinstance(slot, dict)]


def _catalog_reference(index: Mapping[str, Any], name: str) -> dict[str, Any]:
    span = index["spans"].get(name) or index["builder_spans"][name]
    return {"kind": "catalog_span",
            "catalog_sha256_16": index["sha256"].removeprefix("sha256:")[:16],
            "span": list(span)}


def _full_card(match: Mapping[str, Any]) -> dict[str, Any]:
    """Complete direct-call ABI card for a C-ABI operator entry."""
    entry = match["entry"]
    slots = entry["c_abi_slots"]
    specs = slots.get("slot_specs") or {}
    recipe = entry.get("repro_recipe") or {}
    repro_supported = bool(recipe.get("supported")
                           or recipe.get("repro_supported"))
    repro_status = str(recipe.get("status") or (
        "ready" if repro_supported else "blocked"))
    return {
        "api": match["name"], "abi_id": match["abi_id"],
        "c_abi_slots": slots, "slot_specs": specs,
        "surface": entry["surface"], "pipe": entry["pipe"],
        "signature": slots["kind"], "versions": match["versions"],
        "pinned": bool(slots.get("pinned")),
        "schema_pinned": bool(match["schema_pinned"]),
        "capture_verified": bool(match["capture_verified"]),
        "version_qualified": bool(match["version_qualified"]),
        "qualification": {
            "state": match["qualification_state"],
            "release_basis": match["release_basis"],
            "signature_status": match["signature_status"]},
        "qualification_state": match["qualification_state"],
        "release_basis": match["release_basis"],
        "padding": entry["padding_semantics"]["mode"],
        "inputs": _slot_specs(specs.get("inputs")),
        "input_slots": _slot_names(specs.get("inputs")),
        "input_summary": _compact_slots(specs.get("inputs") or []),
        "outputs": _slot_specs(specs.get("outputs")),
        "output_slots": _slot_names(specs.get("outputs")),
        "output_summary": _compact_slots(specs.get("outputs") or [], 12),
        "attrs": list(slots.get("attr_slots") or ()),
        "recipe": recipe,
        "repro_supported": repro_supported,
        "repro_status": repro_status,
        "complete": bool(match["schema_pinned"] and match["capture_verified"]
                         and match["version_qualified"] and repro_supported
                         and repro_status == "ready"),
        "padding_semantics": entry["padding_semantics"],
    }


def _builder_card(name: str, entry: Mapping[str, Any], index: Mapping[str, Any]) -> dict[str, Any]:
    linked_op = entry.get("catalog_operator")
    linked_entry = _entry(index, linked_op) if linked_op and linked_op in index["spans"] else None
    recipe = dict(entry.get("repro_recipe") or {})
    return {
        "api": name,
        "builder_id": entry["builder_id"],
        "abi_id": entry["abi_id"],
        "family": entry["family"],
        "surface": entry["surface"],
        "pipe": entry["pipe"],
        "backend_kind": entry["backend_kind"],
        "upstream_abi": entry["upstream_abi"],
        "candidates": list(entry.get("candidates") or ()),
        "extra_modules": list(entry.get("extra_modules") or ()),
        "supported_archs": list(entry.get("supported_archs") or ()),
        "supported_dtypes": list(entry.get("supported_dtypes") or ()),
        "supports_cold_ring": bool(entry.get("supports_cold_ring")),
        "supports_aclgraph": bool(entry.get("supports_aclgraph", True)),
        "canonical": bool(entry.get("canonical", False)),
        "catalog_operator": linked_op,
        "catalog_abi_id": entry.get("catalog_abi_id"),
        "c_abi_slots": (
            linked_entry.get("c_abi_slots")
            if linked_entry is not None
            else entry.get("c_abi_slots")
        ),
        "recipe": recipe,
    }


def _receipted(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    """Measure the complete card, including its receipt."""
    candidate = bounded_mapping(payload, "receipt")
    receipt = {"tokenizer": TOKENIZER_ID, "token_estimate": 0,
               "token_limit": limit, "within_budget": True}
    candidate["receipt"] = receipt
    while True:
        estimate = estimate_tokens(candidate)
        if estimate == receipt["token_estimate"]:
            return candidate
        receipt["token_estimate"] = estimate
        receipt["within_budget"] = estimate <= limit


def _compact_card(payload: Mapping[str, Any]) -> dict[str, Any]:
    card = payload["card"]
    identity = payload["identity"]
    return {
        "schema": payload["schema"],
        "card": {key: card[key] for key in ("api", "abi_id", "surface")},
        "identity": {key: identity[key] for key in ("requested_version", "version_supported")},
    }


def _span_target(index: Mapping[str, Any], span: Any) -> tuple[str, str] | None:
    try:
        target = (int(span[0]), int(span[1]))
    except (TypeError, ValueError, IndexError, KeyError):
        raise ProfilerUsageError("invalid catalog span") from None
    for name, candidate in index["spans"].items():
        if tuple(candidate) == target:
            return "operator", name
    for name, candidate in index["builder_spans"].items():
        if tuple(candidate) == target:
            return "builder", name
    return None


def _span_name(index: Mapping[str, Any], span: Any) -> str:
    found = _span_target(index, span)
    if found is None:
        raise ProfilerUsageError("no operator occupies that catalog span")
    return found[1]


def resolve_op_abi_catalog_span(
    span: Any = None, *, op: str | None = None,
    op_name: str | None = None, catalog_sha256_16: str | None = None,
    catalog_sha256: str | None = None, cann_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve a byte-span reference to the full operator or builder constraints."""
    index = _index(path)
    digest = catalog_sha256 or catalog_sha256_16
    if digest is not None:
        full_digest = index["sha256"].removeprefix("sha256:")
        text = str(digest).removeprefix("sha256:")
        if full_digest[:len(text)] != text:
            raise ProfilerUsageError("catalog digest does not match the span")
    if span is None:
        raw = str(op or op_name or "")
        by_abi = lookup_by_abi_id(raw, path=path)
        if by_abi is not None:
            kind, name = by_abi["kind"], by_abi["name"]
        else:
            name, _, reason = _resolve_name(index, raw)
            if name is not None:
                kind = "operator"
            else:
                b_name = _resolve_builder_name(index, raw)
                if b_name is None:
                    raise ProfilerUsageError(f"operator not catalogued: {raw!r} ({reason})")
                kind, name = "builder", b_name
    else:
        found = _span_target(index, span)
        if found is None:
            raise ProfilerUsageError("no operator occupies that catalog span")
        kind, name = found
    entry = _entry(index, name) if kind == "operator" else _builder(index, name)
    _require_entry_cann_version(kind, name, entry, cann_version=cann_version, path=path)
    reference = _catalog_reference(index, name)
    return {"schema": CARD_SCHEMA, "api": name, "kind": kind,
            "abi_id": entry.get("abi_id"), "artifact": reference,
            "span": reference["span"], "entry": entry,
            "constraints": entry.get("c_abi_slots"),
            "padding_semantics": entry.get("padding_semantics")}


def inspect_op_abi(op_name: str | None = None, *,
                   cann_version: str | None = None, span: Any = None,
                   catalog_sha256_16: str | None = None,
                   path: str | Path | None = None) -> dict[str, Any]:
    """Return the complete direct-call ABI card plus its registry span continuation."""
    if span is not None:
        resolved = resolve_op_abi_catalog_span(
            span, catalog_sha256_16=catalog_sha256_16,
            cann_version=cann_version, path=path)
        op_name = resolved["abi_id"] if resolved["kind"] == "builder" else resolved["api"]
    raw = _text(op_name)
    if not raw:
        raise ProfilerUsageError(f"operator not catalogued: {op_name!r}")

    # Allow lookup by exact abi_id (sha256:... or builder.<id>)
    by_abi = lookup_by_abi_id(raw, path=path)
    force_builder = by_abi is not None and by_abi["kind"] == "builder"
    if by_abi is not None:
        raw = by_abi["name"]

    match = None if force_builder else _require_supported_cann_version(
        raw, cann_version=cann_version, path=path,
    )
    if match is not None:
        entry = match["entry"]
        index = _index(path)
        digests = [source.get("sha256") for source in entry.get("sources") or ()
                   if source.get("sha256")]
        card = _full_card(match)
        if "builder_ids" in entry:
            card["builder_ids"] = list(entry["builder_ids"])
        payload = {
            "schema": CARD_SCHEMA, "card": card,
            "invocation_status": "signature_only",
            "recipe_status": ("available" if entry["repro_recipe"].get("supported") else "unavailable"),
            "build_qualification": build_qualification(match),
            "identity": {"match": match["match"],
                         "source_sha256": digests[:1],
                         "requested_version": cann_version,
                         "version_supported": match["version_supported"]},
            "artifact": _catalog_reference(index, match["name"]),
        }
        return _receipted(payload, DIRECT_CARD_LIMIT)

    index = _index(path)
    b_name = _resolve_builder_name(index, raw)
    if b_name is None:
        raise ProfilerUsageError(f"operator not catalogued: {op_name!r}")
    entry = _builder(index, b_name)
    _require_builder_cann_version(b_name, entry, cann_version=cann_version, path=path)
    payload = {
        "schema": CARD_SCHEMA,
        "card": _builder_card(b_name, entry, index),
        "invocation_status": "recipe_only",
        "recipe_status": "available" if entry.get("upstream_abi") else "unavailable",
        "build_qualification": "unverified",
        "identity": {
            "match": "builder",
            "source_sha256": [],
            "requested_version": cann_version,
            "version_supported": True,
        },
        "artifact": _catalog_reference(index, b_name),
    }
    return _receipted(payload, DIRECT_CARD_LIMIT)


def _parse_span_expr(raw: str | tuple[int, int] | list[int], default_span_bytes: int) -> tuple[int, int]:
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        try:
            start, end = int(raw[0]), int(raw[1])
        except (TypeError, ValueError):
            raise ProfilerUsageError("invalid --span: expected A:B") from None
        if isinstance(raw[0], bool) or isinstance(raw[1], bool) or start < 0 or end < start:
            raise ProfilerUsageError("invalid --span: expected 0 <= A <= B")
        return start, end
    text = _text(raw)
    if ":" not in text:
        raise ProfilerUsageError("invalid --span: expected A:B")
    left, right = text.split(":", 1)
    try:
        start = int(left.strip()) if left.strip() else 0
        end = int(right.strip()) if right.strip() else start + int(default_span_bytes)
    except ValueError:
        raise ProfilerUsageError("invalid --span: expected integer A:B") from None
    if start < 0 or end < start:
        raise ProfilerUsageError("invalid --span: expected 0 <= A <= B")
    return start, end


def inspect_op_abi_list(
    *,
    page: int = 1,
    page_size: int = DEFAULT_LIST_PAGE_SIZE,
    family: str | None = None,
    cann_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a deterministic 1-based page of up to ``page_size`` entries over the v3 registry."""
    _index_obj, tables = _tables(path)
    _require_registry_cann_version(cann_version, path=path)
    ndjson_bytes = tables["ndjson_bytes"]
    ndjson_offsets = tables["ndjson_offsets"]
    if cann_version is not None:
        filtered_rows = [
            row
            for row, clauses in zip(
                tables["ndjson_rows"], tables["entry_version_clauses"], strict=True
            )
            if all(_cann_version_declared(str(cann_version), clause) for clause in clauses)
        ]
        ndjson_bytes, ndjson_offsets = build_registry_ndjson_index(filtered_rows)
    return list_registry_page(
        ndjson_bytes,
        ndjson_offsets,
        schema=REGISTRY_SCHEMA,
        page=page,
        page_size=page_size,
        family=family,
    )


def inspect_op_abi_span(
    span: str | tuple[int, int] | list[int],
    *,
    page: int | None = None,
    family: str | None = None,
    cann_version: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Read a deterministic byte-offset span (``<= 250`` tokens) from the v3 registry."""
    index, tables = _tables(path)
    start, end = _parse_span_expr(span, tables["default_span_bytes"])
    if family is None:
        exact = _span_target(index, (start, end))
        if exact is not None:
            kind, name = exact
            entry = _entry(index, name) if kind == "operator" else _builder(index, name)
            _require_entry_cann_version(
                kind, name, entry, cann_version=cann_version, path=path
            )
            artifact = _catalog_reference(index, name)
            return span_page(name, artifact, entry, 0 if page is None else page)
    _require_registry_cann_version(cann_version, path=path)
    return read_registry_span(
        tables["ndjson_bytes"],
        tables["ndjson_offsets"],
        start,
        end,
        schema=REGISTRY_SCHEMA,
        limit=tables["max_tokens"],
        family=family,
    )


def catalog_entry(op_name: str, *, path: str | Path | None = None
                  ) -> dict[str, Any] | None:
    """Return one C-ABI operator entry by exact name/alias without a version gate."""
    index = _index(path)
    canonical, _, _ = _resolve_name(index, _text(op_name))
    return None if canonical is None else _entry(index, canonical)


def catalog_summary(path: str | Path | None = None) -> dict[str, Any]:
    doc = load_catalog(path)
    families: dict[str, int] = {}
    operator_families: dict[str, int] = {}
    builder_families: dict[str, int] = {}
    surfaces: dict[str, int] = {}
    modes: dict[str, int] = {}
    pinned = 0
    for entry in doc["operators"].values():
        fam = entry["family"]
        families[fam] = families.get(fam, 0) + 1
        operator_families[fam] = operator_families.get(fam, 0) + 1
        surfaces[entry["surface"]] = surfaces.get(entry["surface"], 0) + 1
        mode = entry["padding_semantics"]["mode"]
        modes[mode] = modes.get(mode, 0) + 1
        pinned += int(bool(entry["c_abi_slots"].get("pinned")))
    canonical_builders = 0
    for entry in doc["builders"].values():
        fam = entry["family"]
        families[fam] = families.get(fam, 0) + 1
        builder_families[fam] = builder_families.get(fam, 0) + 1
        surfaces[entry["surface"]] = surfaces.get(entry["surface"], 0) + 1
        canonical_builders += int(bool(entry.get("canonical")))
    op_count = len(doc["operators"])
    builder_count = len(doc["builders"])
    return {
        "schema": doc["schema"],
        "cann_versions": doc["cann_versions"],
        "operator_count": op_count,
        "builder_count": builder_count,
        "canonical_builder_count": canonical_builders,
        "total_count": op_count + builder_count,
        "pinned_signatures": pinned,
        "families": families,
        "operator_families": operator_families,
        "builder_families": builder_families,
        "surfaces": surfaces,
        "padding_modes": modes,
    }


def _parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(prog="mindie-profiler inspect-op-abi")
    parser.description = "Inspect a pinned Ascend operator/builder ABI card or page the unified v3 registry."
    parser.allow_abbrev = False
    parser.add_argument("op_name", nargs="?", help="operator API, builder ID, or abi_id to inspect")
    parser.add_argument("--op", "--op-name", dest="op_flag", default=None, help="operator API, builder ID, or abi_id to inspect")
    parser.add_argument("--version", "--cann-version", dest="version", default=None, help="CANN release version to check qualification against")
    parser.add_argument("--full", action="store_true", help="show the complete ABI card for an operator or builder")
    parser.add_argument("--list", action="store_true", help="page entries in the unified v3 ABI registry")
    parser.add_argument("--span", default=None, help="deterministic byte-offset span A:B (<=250 tok)")
    parser.add_argument("--page", type=int, default=None, help="page number (1-based for --list; 0-based for entry span)")
    parser.add_argument("--page-size", type=int, default=DEFAULT_LIST_PAGE_SIZE, help=f"entries per --list page (default: {DEFAULT_LIST_PAGE_SIZE})")
    parser.add_argument("--family", default=None, help="filter --list / --span by operator family")
    parser.add_argument("--output", "-o", default=None, help="write JSON payload to path instead of stdout")
    parser.add_argument("--json", action="store_true", help="emit a JSON result")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    parser: argparse.ArgumentParser | None = None,
    emit: Callable[[Mapping[str, Any]], int] | None = None,
) -> int:
    parser = _parser(parser)
    args = parser.parse_args(list(argv or ()))
    if args.op_name and args.op_flag and args.op_name != args.op_flag:
        parser.error("conflicting positional op_name and --op")
    selected_op = args.op_flag or args.op_name
    if args.full and (not selected_op or args.list
                      or args.span is not None or args.page is not None):
        parser.error("--full requires a direct operator or builder lookup")

    compact_wire = False
    if args.span is not None:
        payload = inspect_op_abi_span(
            args.span, page=args.page, family=args.family, cann_version=args.version
        )
        compact_wire = True
    elif args.list or not selected_op:
        page_num = 1 if args.page is None else args.page
        payload = inspect_op_abi_list(
            page=page_num, page_size=args.page_size, family=args.family, cann_version=args.version
        )
        compact_wire = True
    elif args.page is not None:
        resolved = resolve_op_abi_catalog_span(op=selected_op, cann_version=args.version)
        payload = span_page(resolved["api"], resolved["artifact"], resolved["entry"], args.page)
        compact_wire = True
    else:
        card = inspect_op_abi(selected_op, cann_version=args.version)
        compact_wire = not args.full
        payload = _receipted(_compact_card(card) if compact_wire else card, CARD_TOKEN_LIMIT)

    if emit is not None and not args.output:
        return emit(payload)
    if compact_wire:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8", newline="\n")
        if emit is not None:
            return emit({"output": args.output})
    else:
        print(text, end="")
    return 0


__all__ = [
    "BINDING_SCHEMA", "BUILDERS_EXPORT_SCHEMA", "CARD_SCHEMA", "CARD_TOKEN_LIMIT",
    "CATALOG_SCHEMA", "DIRECT_CARD_LIMIT", "PADDING_MODES", "REGISTRY_SCHEMA",
    "SURFACES",
    "bind_captured_occurrence", "builder_entry", "builder_names",
    "catalog_entry", "catalog_operator", "catalog_summary",
    "export_registry_builders", "inspect_op_abi", "inspect_op_abi_list",
    "inspect_op_abi_span", "load_catalog", "lookup_by_abi_id", "main",
    "operator_names", "registry_path", "resolve_op_abi_catalog_span",
    "resolve_repro_recipe",
]


if __name__ == "__main__":
    raise SystemExit(main())
