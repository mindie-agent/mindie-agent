# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lossless, bounded deterministic pagination over the unified v3 ABI registry.

[Role]
  Provide two deterministic ``<= 250``-token pagination primitives over
  ``data/ascend_op_abi_registry.json`` (``mindie-op-abi-registry/3``):
  1. ``span_page``: lossless depth-first pagination over one full entry's
     catalog byte span so following ``next_page`` reconstructs the entry
     exactly.
  2. ``build_registry_ndjson_index`` / ``read_registry_span`` /
     ``list_registry_page``: deterministic byte-offset NDJSON indexing and
     bounded ``--list`` / ``--family`` / ``--span A:B`` / ``--page N`` paging
     for ``inspect-op-abi`` with zero MCP dependencies.

[Invariants]
  * ``span_page`` emits deterministic depth-first ``[path, value]`` fragments
    whose reassembly reconstructs the full entry without loss.
  * Span pages and default list pages fit within 250 tokens, receipt included.
    Explicit larger list pages report whether they fit the same budget.
  * Byte offsets are deterministic UTF-8 byte indices over sorted/ordered
    compact NDJSON rows; ``--family`` filtering produces contiguous filtered
    spans without ever mutating the underlying registry.
  * Cached entry pages are keyed by operator, byte span and registry digest;
    the direct Python resolver is never narrowed.

[Timeouts & Locks]
  Pure in-memory work.  The cache is a process-local dictionary; a duplicate
  concurrent build is harmless.

[Side-Effect Policy]
  No file, network or subprocess I/O.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.sources.values import bounded_mapping

from .token_budget import (
    TOKENIZER_ID,
    bounded_envelope,
    estimate_tokens,
)

CARD_SCHEMA = "mindie-op-abi-card/2"
PAGE_LIMIT = 250
DEFAULT_LIST_PAGE_SIZE = 1
_UNIT_LIMIT = 64
_STRING_BYTES = 44
_MAX_ITEMS = 8
_PAGE_CACHE: dict[tuple[str, tuple[int, int], str], tuple[dict[str, Any], ...]] = {}


def _segments(value: str, limit: int = _STRING_BYTES) -> Iterator[str]:
    start = size = 0
    for index, character in enumerate(value):
        width = len(character.encode("utf-8"))
        if size and size + width > limit:
            yield value[start:index]
            start, size = index, 0
        size += width
    yield value[start:]


def _units(value: Any, path: tuple[Any, ...] = ()) -> Iterator[list[Any]]:
    """Flatten a JSON value into path-addressed fragments small enough to pack."""
    if isinstance(value, dict):
        if not value or estimate_tokens(value) <= _UNIT_LIMIT:
            yield [list(path), value]
            return
        for key, item in value.items():
            yield from _units(item, path + (key,))
        return
    if isinstance(value, list):
        if not value or estimate_tokens(value) <= _UNIT_LIMIT:
            yield [list(path), value]
            return
        for index, item in enumerate(value):
            yield from _units(item, path + (index,))
        return
    if isinstance(value, str) and estimate_tokens(value) > _UNIT_LIMIT:
        offset = 0
        for part in _segments(value):
            yield [list(path), part, offset]
            offset += len(part)
        return
    yield [list(path), value]


def _payload(api: str, artifact: dict[str, Any], page: int, next_page: int | None,
             items: list[list[Any]], first: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CARD_SCHEMA, "artifact": dict(artifact),
        "page": int(page), "cursor": next_page, "next": next_page,
        "next_page": next_page, "items": items,
    }
    if first:
        payload["api"] = api
    return payload


def _fits(payload: dict[str, Any]) -> bool:
    probe = dict(payload)
    estimate = estimate_tokens(probe)
    probe["receipt"] = {"tokenizer": TOKENIZER_ID,
                        "token_estimate": estimate, "within_budget": True}
    full = estimate_tokens(probe)
    for _ in range(8):
        probe["receipt"]["token_estimate"] = estimate
        full = estimate_tokens(probe)
        probe["receipt"]["within_budget"] = full <= PAGE_LIMIT
        if full <= PAGE_LIMIT:
            return True
    return False


def _pack(api: str, artifact: dict[str, Any],
          entry: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    units = list(_units(entry))
    pages: list[dict[str, Any]] = []
    index = 0
    while index < len(units) or not pages:
        items: list[list[Any]] = []
        while index < len(units) and len(items) < _MAX_ITEMS:
            candidate = items + [units[index]]
            body = _payload(api, artifact, len(pages), len(pages) + 1,
                            candidate, not pages)
            if items and not _fits(body):
                break
            items, index = candidate, index + 1
        next_page = None if index >= len(units) else len(pages) + 1
        body = _payload(api, artifact, len(pages), next_page, items, not pages)
        if not _fits(body):
            raise ProfilerUsageError(
                "catalog entry cannot be paged within the 250-token limit")
        bounded = bounded_envelope(body, limit=PAGE_LIMIT)
        if (bounded.get("items") != items
                or bounded.get("page") != len(pages)
                or bounded.get("next_page") != next_page
                or "receipt" not in bounded):
            raise ProfilerUsageError(
                "catalog page lost information under the 250-token limit")
        pages.append(bounded)
        if index >= len(units):
            break
    return tuple(pages)


def span_page(api: str, artifact: dict[str, Any], entry: dict[str, Any],
              page: Any = 0) -> dict[str, Any]:
    """Return one lossless bounded page of the complete catalog entry."""
    artifact = bounded_mapping(artifact, "catalog artifact")
    entry = bounded_mapping(entry, "catalog entry")
    if isinstance(page, bool):
        raise ProfilerUsageError("invalid catalog page")
    try:
        number = int(page)
    except (TypeError, ValueError):
        raise ProfilerUsageError("invalid catalog page") from None
    if number < 0:
        raise ProfilerUsageError("invalid catalog page")
    try:
        span = (int(artifact["span"][0]), int(artifact["span"][1]))
        digest = str(artifact["catalog_sha256_16"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProfilerUsageError("invalid catalog artifact reference") from None
    key = (str(api), span, digest)
    pages = _PAGE_CACHE.get(key)
    if pages is None:
        pages = _pack(str(api), artifact, entry)
        if len(_PAGE_CACHE) >= 64:
            _PAGE_CACHE.clear()
        _PAGE_CACHE[key] = pages
    if number >= len(pages):
        raise ProfilerUsageError(
            f"catalog page {number} out of range 0..{len(pages) - 1}")
    return copy.deepcopy(pages[number])


def build_registry_ndjson_index(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[bytes, tuple[tuple[int, int, str, str], ...]]:
    """Build deterministic UTF-8 NDJSON bytes and ``(start, end, op, family)`` offsets."""
    buf = bytearray()
    offsets: list[tuple[int, int, str, str]] = []
    for entry in entries:
        start = len(buf)
        row: dict[str, Any] = {
            "op": str(entry["op"]),
            "family": str(entry["family"]),
            "kind": str(entry["kind"]),
        }
        if entry.get("pipe"):
            row["pipe"] = str(entry["pipe"])
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        buf.extend(line)
        offsets.append((start, len(buf), row["op"], row["family"]))
    return bytes(buf), tuple(offsets)


def _filter_ndjson(
    ndjson_bytes: bytes,
    offsets: Sequence[tuple[int, int, str, str]],
    family: str | None,
) -> tuple[bytes, tuple[tuple[int, int, str, str], ...]]:
    if family is None:
        return ndjson_bytes, tuple(offsets)
    wanted = family.strip().lower()
    if not wanted:
        return ndjson_bytes, tuple(offsets)
    buf = bytearray()
    filtered: list[tuple[int, int, str, str]] = []
    for off_start, off_end, op_name, fam in offsets:
        if fam.lower() != wanted:
            continue
        start = len(buf)
        buf.extend(ndjson_bytes[off_start:off_end])
        filtered.append((start, len(buf), op_name, fam))
    return bytes(buf), tuple(filtered)


def _attach_registry_receipt(body: dict[str, Any], limit: int) -> tuple[bool, dict[str, Any]]:
    candidate = {
        **body,
        "receipt": {
            "tokenizer": TOKENIZER_ID,
            "token_estimate": estimate_tokens(body),
            "within_budget": True,
        },
    }
    receipt = candidate["receipt"]
    full = estimate_tokens(candidate)
    while full != receipt["token_estimate"]:
        receipt["token_estimate"] = full
        receipt["within_budget"] = full <= limit
        full = estimate_tokens(candidate)
    return receipt["within_budget"], candidate


def _compact_list_row(row: Mapping[str, Any], *, include_pipe: bool = False) -> dict[str, Any]:
    compact: dict[str, Any] = {
        "op": str(row["op"]),
        "family": str(row["family"]),
        "kind": str(row["kind"]),
    }
    if include_pipe and row.get("pipe"):
        compact["pipe"] = str(row["pipe"])
    return compact


def read_registry_span(
    ndjson_bytes: bytes,
    offsets: Sequence[tuple[int, int, str, str]],
    start: int,
    end: int,
    *,
    schema: str,
    limit: int = PAGE_LIMIT,
    family: str | None = None,
) -> dict[str, Any]:
    """Return a deterministic byte-offset slice ``[start, end)`` strictly ``<= limit`` tokens."""
    if isinstance(start, bool) or isinstance(end, bool) or start < 0 or end < start:
        raise ProfilerUsageError("invalid byte span: expected 0 <= start <= end")
    data, spans = _filter_ndjson(ndjson_bytes, offsets, family)
    total = len(data)
    s = min(int(start), total)
    e = min(int(end), total)
    items: list[dict[str, Any]] = []
    actual_end = s
    fam_tag = family.strip() if family and family.strip() else None

    active_spans = () if s >= e else spans
    for off_start, off_end, _op_name, _fam in active_spans:
        if off_end <= s:
            continue
        if off_start >= e:
            break
        raw_row = json.loads(data[off_start:off_end].decode("utf-8"))
        row = _compact_list_row(raw_row, include_pipe=True)
        tentative = [*items, row]
        next_off = off_end if off_end < total else None
        probe: dict[str, Any] = {
            "schema": schema,
            "span": [s, off_end],
            "total_bytes": total,
            "next_offset": next_off,
            "items": tentative,
        }
        if fam_tag is not None:
            probe["family"] = fam_tag
        ok, _ = _attach_registry_receipt(probe, limit)
        if not ok:
            if not items:
                fallback_row = _compact_list_row(raw_row, include_pipe=False)
                probe["items"] = [fallback_row]
                ok_fb, _ = _attach_registry_receipt(probe, limit)
                if not ok_fb:
                    probe["items"] = [{"op": str(raw_row["op"])}]
                    ok_min, _ = _attach_registry_receipt(probe, limit)
                    if not ok_min:
                        raise ProfilerUsageError("registry span entry exceeds token budget")
                items = list(probe["items"])
                actual_end = off_end
            break
        items = tentative
        actual_end = off_end

    body: dict[str, Any] = {
        "schema": schema,
        "span": [s, actual_end],
        "total_bytes": total,
        "next_offset": actual_end if actual_end < total else None,
        "items": items,
    }
    if fam_tag is not None:
        body["family"] = fam_tag
    ok, result = _attach_registry_receipt(body, limit)
    if not ok:
        raise ProfilerUsageError("registry span exceeds token budget")
    return result


def list_registry_page(
    ndjson_bytes: bytes,
    offsets: Sequence[tuple[int, int, str, str]],
    *,
    schema: str,
    page: int = 1,
    page_size: int = DEFAULT_LIST_PAGE_SIZE,
    limit: int | None = None,
    family: str | None = None,
) -> dict[str, Any]:
    """Return a deterministic 1-based page of up to ``page_size`` entries over the registry."""
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ProfilerUsageError("invalid catalog page: expected integer >= 1")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ProfilerUsageError("invalid catalog page_size: expected integer >= 1")
    data, spans = _filter_ndjson(ndjson_bytes, offsets, family)
    total_bytes = len(data)
    total_items = len(spans)
    fam_tag = family.strip() if family and family.strip() else None

    total_pages = max(1, (total_items + page_size - 1) // page_size)
    start_idx = (page - 1) * page_size
    page_spans = spans[start_idx : start_idx + page_size]
    if page_spans:
        span_start = page_spans[0][0]
        span_end = page_spans[-1][1]
        page_items = [
            _compact_list_row(json.loads(data[off_s:off_e].decode("utf-8")), include_pipe=False)
            for off_s, off_e, _op_name, _fam in page_spans
        ]
    else:
        span_start = total_bytes
        span_end = total_bytes
        page_items = []
    next_page = page + 1 if page < total_pages else None
    next_offset = span_end if span_end < total_bytes else None

    body: dict[str, Any] = {
        "schema": schema,
        "page": page,
        "page_size": page_size,
        "pages": total_pages,
        "total": total_items,
        "next_page": next_page,
        "span": [span_start, span_end],
        "next_offset": next_offset,
        "total_bytes": total_bytes,
        "items": page_items,
    }
    if fam_tag is not None:
        body["family"] = fam_tag
    if limit is not None:
        ok, result = _attach_registry_receipt(body, limit)
        if not ok:
            raise ProfilerUsageError("registry list page exceeds token budget")
        return result
    _, result = _attach_registry_receipt(body, PAGE_LIMIT)
    return result


__all__ = [
    "DEFAULT_LIST_PAGE_SIZE",
    "PAGE_LIMIT",
    "build_registry_ndjson_index",
    "list_registry_page",
    "read_registry_span",
    "span_page",
]
