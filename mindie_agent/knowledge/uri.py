# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Two-layer unit identity, hierarchical URI parsing/formatting, and corpus path guards.

[Invariants]
- Decouples stable logical unit_id from directory node_path so 1->N git mv never breaks refs.
- Enforces strict POSIX segment syntax, Windows reserved device name bans, _common leaf-only
  placement, and the <=180-byte UTF-8 corpus relative path budget.
- Zero sqlite3 or state_store imports; pure deterministic helpers.
[Timeouts & Locks] None (pure in-memory checks, optional stat in resolve_evidence_path).
[Side-Effect Policy] Strictly read-only, zero disk writes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from mindie_agent.core.observability import record_degraded
from mindie_agent.knowledge.api import ParsedRef, UnitIdentity

__all__ = (
    "MAX_CORPUS_RELPATH_BYTES",
    "MAX_UNIT_FILE_BYTES",
    "SEGMENT_RE",
    "UNIT_ID_RE",
    "WINDOWS_RESERVED_NAMES",
    "canonical_unit_relpath",
    "common_scope_for_node_path",
    "derive_node_path",
    "format_ref",
    "is_common_node_path",
    "is_valid_unit_id",
    "is_windows_reserved_name",
    "normalize_node_prefix",
    "parse_known_refs",
    "parse_ref",
    "resolve_evidence_path",
    "redirect_legacy_ref",
    "validate_corpus_relpath",
    "validate_node_path",
    "validate_unit_id",
    "validate_unit_path_budget",
)

MAX_CORPUS_RELPATH_BYTES: int = 180
MAX_UNIT_FILE_BYTES: int = 262_144

UNIT_ID_RE = re.compile(r"^unit-[a-z0-9][a-z0-9-]{2,119}$")
SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_SHORT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,119}$")
_URI_SCHEME_RE = re.compile(r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_REV_RE = re.compile(r"^[1-9][0-9]*$")
_GIT_LOCATOR_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-fA-F]{7,64}:.+$")

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def is_windows_reserved_name(segment: str) -> bool:
    """Return True if segment collides with a Windows reserved device name (with or without suffix)."""
    stem = segment.rstrip(" .").split(".", 1)[0].lower()
    return stem in WINDOWS_RESERVED_NAMES


def is_valid_unit_id(unit_id: str) -> bool:
    """Return True iff unit_id satisfies the global logical ID contract."""
    return isinstance(unit_id, str) and bool(UNIT_ID_RE.match(unit_id))


def validate_unit_id(unit_id: str) -> str:
    """Validate and return unit_id, raising ValueError if invalid."""
    if not is_valid_unit_id(unit_id):
        raise ValueError(
            f"Invalid unit_id {unit_id!r}: must match {UNIT_ID_RE.pattern!r}"
        )
    return unit_id


def is_common_node_path(node_path: str) -> bool:
    """Return True iff node_path designates a _common baseline leaf directory."""
    return node_path == "_common" or node_path.endswith("/_common")


def common_scope_for_node_path(node_path: str) -> str | None:
    """Return the cascade prefix scope for a _common node_path, or None for ordinary nodes."""
    if node_path == "_common":
        return ""
    if node_path.endswith("/_common"):
        return node_path[: -len("/_common")]
    return None


def validate_node_path(node_path: str) -> str:
    """Validate a POSIX node_path relative to nodes/ (supports arbitrary depth + leaf _common)."""
    if not isinstance(node_path, str) or not node_path:
        raise ValueError("node_path must be a non-empty string")
    if "\\" in node_path or "\x00" in node_path:
        raise ValueError(f"node_path contains forbidden backslash or NUL: {node_path!r}")
    if node_path.startswith("/") or node_path.endswith("/") or "//" in node_path:
        raise ValueError(f"node_path must be a normalized relative POSIX path: {node_path!r}")

    parts = node_path.split("/")
    last_idx = len(parts) - 1
    for idx, seg in enumerate(parts):
        if seg in (".", ".."):
            raise ValueError(f"node_path contains path traversal segment: {node_path!r}")
        if seg == "_common":
            if idx != last_idx:
                raise ValueError(
                    f"_common may only appear as the final segment of node_path: {node_path!r}"
                )
            continue
        if not SEGMENT_RE.match(seg):
            raise ValueError(
                f"Invalid node_path segment {seg!r} in {node_path!r}: "
                f"must match {SEGMENT_RE.pattern!r}"
            )
        if is_windows_reserved_name(seg):
            raise ValueError(
                f"node_path segment {seg!r} collides with a Windows reserved device name"
            )
    return node_path


def validate_corpus_relpath(rel_path: str) -> str:
    """Validate a corpus-relative POSIX path against traversal, reserved names, and <=180B limit."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("Corpus relative path must be non-empty")
    if "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"Corpus relative path contains forbidden separator/NUL: {rel_path!r}")
    if rel_path.startswith("/") or rel_path.endswith("/") or "//" in rel_path:
        raise ValueError(f"Corpus relative path must be normalized POSIX relative: {rel_path!r}")

    utf8_len = len(rel_path.encode("utf-8"))
    if utf8_len > MAX_CORPUS_RELPATH_BYTES:
        raise ValueError(
            f"Corpus relative path exceeds {MAX_CORPUS_RELPATH_BYTES} UTF-8 bytes "
            f"({utf8_len} B): {rel_path!r}"
        )

    for seg in rel_path.split("/"):
        if not seg or seg in (".", ".."):
            raise ValueError(f"Illegal path segment {seg!r} in {rel_path!r}")
        if seg.endswith((" ", ".")):
            raise ValueError(f"Trailing dot/space unsafe on Windows in {rel_path!r}")
        if is_windows_reserved_name(seg):
            raise ValueError(
                f"Path segment {seg!r} collides with a Windows reserved device name in {rel_path!r}"
            )
    return rel_path


def validate_unit_path_budget(node_path: str, unit_id: str) -> str:
    """Validate node_path + unit_id and return canonical nodes/<node_path>/<unit_id>.md (<=180B)."""
    validate_node_path(node_path)
    validate_unit_id(unit_id)
    rel_path = f"nodes/{node_path}/{unit_id}.md"
    return validate_corpus_relpath(rel_path)


def canonical_unit_relpath(node_path: str, unit_id: str) -> str:
    """Build and validate canonical nodes/<node_path>/<unit_id>.md relative path (<=180B)."""
    return validate_unit_path_budget(node_path, unit_id)


def derive_node_path(rel_path_from_nodes: str) -> str:
    """Derive and validate node_path from a POSIX file path relative to nodes/."""
    if not isinstance(rel_path_from_nodes, str) or not rel_path_from_nodes:
        raise ValueError("rel_path_from_nodes must be non-empty")
    if "\\" in rel_path_from_nodes or "\x00" in rel_path_from_nodes:
        raise ValueError(f"Invalid path characters in {rel_path_from_nodes!r}")
    normalized = rel_path_from_nodes.strip("/")
    if "/" not in normalized:
        raise ValueError(
            f"Unit file must reside inside a node directory (or _common/), got {rel_path_from_nodes!r}"
        )
    parent, filename = normalized.rsplit("/", 1)
    if not filename or filename in (".", "..") or is_windows_reserved_name(filename):
        raise ValueError(f"Invalid unit filename {filename!r} in {rel_path_from_nodes!r}")
    return validate_node_path(parent)


def normalize_node_prefix(prefix: str | None) -> str | None:
    """Normalize and validate an optional node_prefix query filter.

    Strips case-insensitive mindie:// and leading nodes/, collapses repeated slashes,
    normalizes backslashes, and lowercases ASCII while hard-rejecting non-mindie URI
    schemes, Windows drive letters, NUL bytes, traversal, and Windows reserved names.
    """
    if prefix is None:
        return None
    if not isinstance(prefix, str):
        raise ValueError(f"node_prefix must be a string or None, got {type(prefix).__name__}")
    if "\x00" in prefix:
        raise ValueError(f"node_prefix contains forbidden NUL byte: {prefix!r}")
    raw = prefix.strip()
    if not raw:
        return None
    scheme_match = _URI_SCHEME_RE.match(raw)
    if scheme_match is not None:
        scheme = scheme_match.group("scheme").lower()
        if scheme != "mindie":
            raise ValueError(
                f"node_prefix must not include a non-mindie URI scheme ({prefix!r}); "
                "pass a relative slash-separated node path prefix such as 'vllm-ascend'."
            )
        raw = raw[len(scheme_match.group(0)) :]
    if _WIN_DRIVE_RE.match(raw):
        raise ValueError(f"node_prefix must not be a Windows drive path: {prefix!r}")
    normalized = re.sub(r"/+", "/", raw.replace("\\", "/")).strip("/").lower()
    if not normalized or normalized == "nodes":
        return None
    if normalized.startswith("nodes/"):
        normalized = normalized[len("nodes/") :].strip("/")
    if not normalized:
        return None
    return validate_node_path(normalized)


def format_ref(node_path: str, unit_id: str, revision: int) -> str:
    """Format a validated canonical hierarchical URI mindie://<node_path>/<unit_id>@<rev>."""
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError(f"revision must be a positive integer >= 1, got {revision!r}")
    validate_unit_path_budget(node_path, unit_id)
    return UnitIdentity(unit_id=unit_id, revision=revision, node_path=node_path).ref


def redirect_legacy_ref(raw: str) -> str:
    """Translate the old /units/ link spelling at a reference intake boundary."""
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    scheme = _URI_SCHEME_RE.match(text)
    if scheme is not None:
        if scheme.group("scheme").lower() != "mindie":
            return raw
        text = text[scheme.end():]
    if text.lower().startswith("nodes/"):
        text = text[len("nodes/"):]
    path, _, leaf = text.rpartition("/")
    if not path.lower().endswith("/units"):
        return raw
    unit, at, revision = leaf.partition("@")
    return f"mindie://{path[:-len('/units')].lower()}/{unit.lower().removesuffix('.md')}{at}{revision}"


def parse_ref(raw: str) -> ParsedRef | None:
    """Parse a canonical URI, bare path, corpus path, unit ID, or short slug.

    Returns None on any non-mindie scheme, traversal, invalid segment, non-positive revision,
    Windows reserved name, or path exceeding the 180-byte corpus path budget.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or "\x00" in text or "\\" in text or any(ch.isspace() for ch in text):
        return None

    scheme_match = _URI_SCHEME_RE.match(text)
    if scheme_match is not None:
        if scheme_match.group("scheme").lower() != "mindie":
            return None
        text = text[len(scheme_match.group(0)) :]

    if _WIN_DRIVE_RE.match(text):
        return None

    revision: int | None = None
    if "@" in text:
        body_part, rev_str = text.rsplit("@", 1)
        if "@" in body_part or not _REV_RE.match(rev_str):
            return None
        revision = int(rev_str)
    else:
        body_part = text

    body = body_part.lower()
    if body.endswith(".md"):
        body = body[:-3]
    if body.startswith("nodes/"):
        body = body[len("nodes/") :]
    if not body or body.startswith("/") or body.endswith("/") or "//" in body:
        return None

    node_path: str | None = None
    if "/" in body:
        node_path, leaf = body.rsplit("/", 1)
        try:
            validate_node_path(node_path)
        except ValueError as exc:
            record_degraded("knowledge_ref_invalid", type(exc).__name__)
            return None
    else:
        leaf = body

    if UNIT_ID_RE.match(leaf):
        if node_path is not None:
            try:
                validate_unit_path_budget(node_path, leaf)
            except ValueError as exc:
                record_degraded("knowledge_ref_invalid", type(exc).__name__)
                return None
        return ParsedRef(
            raw=raw,
            unit_id=leaf,
            revision=revision,
            requested_node_path=node_path,
            is_short_slug=False,
        )

    if (
        not leaf.startswith("unit-")
        and _SHORT_SLUG_RE.match(leaf)
        and not is_windows_reserved_name(leaf)
    ):
        if node_path is not None:
            try:
                validate_unit_path_budget(node_path, f"unit-{leaf}")
            except ValueError as exc:
                record_degraded("knowledge_ref_invalid", type(exc).__name__)
                return None
        return ParsedRef(
            raw=raw,
            unit_id=leaf,
            revision=revision,
            requested_node_path=node_path,
            is_short_slug=True,
        )

    return None


def parse_known_refs(
    known_refs: Sequence[str],
    *,
    snapshot: object | None = None,
) -> frozenset[tuple[str, int]]:
    """Normalize known refs and bind unversioned refs when a snapshot is provided."""
    pairs: set[tuple[str, int]] = set()
    id_to_idx = getattr(snapshot, "id_to_idx", None) if snapshot is not None else None
    units = getattr(snapshot, "units", None) if snapshot is not None else None
    for raw in known_refs:
        parsed = parse_ref(redirect_legacy_ref(raw))
        if parsed is None:
            continue
        candidate_id = f"unit-{parsed.unit_id}" if parsed.is_short_slug else parsed.unit_id
        if parsed.revision is not None:
            if not parsed.is_short_slug or snapshot is not None:
                pairs.add((candidate_id, parsed.revision))
            continue
        if id_to_idx is not None and units is not None:
            idx = id_to_idx.get(candidate_id)
            if idx is not None:
                unit = units[idx]
                pairs.add((unit.unit_id, unit.revision))
    return frozenset(pairs)


def resolve_evidence_path(
    raw_ref: str,
    unit_node_path: str,
    *,
    corpus_root: Path | None = None,
) -> str | None:
    """Resolve a local corpus evidence reference under namespace-isolated evidence/<subtree>/."""
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        return None
    base_ref = raw_ref.split("#", 1)[0].strip()
    if not base_ref:
        return None
    if base_ref.startswith(("http://", "https://")) or _GIT_LOCATOR_RE.match(base_ref):
        return None
    if "\\" in base_ref or base_ref.startswith("/") or ".." in base_ref.split("/"):
        return None

    candidates: list[str] = []
    if base_ref.startswith("evidence/"):
        candidates.append(base_ref)
    elif base_ref.startswith("docs/evidence/"):
        subpath = base_ref[len("docs/evidence/") :]
        if not subpath:
            return None
        top_subtree = unit_node_path.split("/", 1)[0]
        if top_subtree and top_subtree != "_common":
            candidates.append(f"evidence/{top_subtree}/{subpath}")
        candidates.append(f"evidence/{subpath}")
    else:
        return None

    if corpus_root is None:
        return candidates[0] if candidates else None

    root_resolved = corpus_root.resolve()
    for cand in candidates:
        target = (root_resolved / cand).resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError as exc:
            record_degraded("evidence_root_mismatch", type(exc).__name__)
            continue
        if target.is_file():
            return cand
    return None
