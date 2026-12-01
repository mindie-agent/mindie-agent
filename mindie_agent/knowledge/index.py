# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Immutable in-memory knowledge snapshot, BM25 inverted index, DAG closure, and 8 MiB LRU body cache.

[Invariants]
- FrozenKnowledgeSnapshot and IndexedUnit are deeply immutable frozen dataclasses with slots=True.
- Global cross-subtree inherits_from graph is verified acyclic via 3-color DFS with deterministic
  topological closures (ancestors strictly before descendants).
- Active-only inverted postings, O(1) arbitrary-depth prefix_to_docs lookup, and O(depth)
  cascading _common L1 baseline collection.
- BoundedBodyCache is content-addressed by file_sha256 with a strict 8 MiB memory cap.
- Zero sqlite3 or state_store imports; zero disk writes.
[Timeouts & Locks] BoundedBodyCache uses a short in-memory threading.Lock around OrderedDict ops.
[Side-Effect Policy] Strictly in-memory read-only structures.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.knowledge.api import (
    ConditionalAvoidEntry,
    EvidenceStrength,
    GradedUnit,
    OriginTier,
    SourceLayer,
    UnitCategory,
    UnitStatus,
    UnitTier,
)
from mindie_agent.knowledge.model import canonical_json, freeze_mapping
from mindie_agent.knowledge.tokenizer import VocabBundle, default_vocab_bundle, tokenize_counts
from mindie_agent.knowledge.uri import common_scope_for_node_path

__all__ = (
    "DEFAULT_BODY_CACHE_MAX_BYTES",
    "BoundedBodyCache",
    "DependencyGraphError",
    "FrozenKnowledgeSnapshot",
    "IndexedUnit",
    "assemble_frozen_snapshot_from_indexed",
    "build_frozen_snapshot",
    "collect_common_chain",
    "compute_snapshot_digest",
    "validate_and_compute_closures",
)

DEFAULT_BODY_CACHE_MAX_BYTES: int = 8 * 1024 * 1024


class DependencyGraphError(ValueError):
    """Raised when inherits_from or replaced_by contains missing targets or a directed cycle."""


class IndexIntegrityError(ValueError):
    """Raised when an index cannot account for required retrieval data."""


@dataclass(frozen=True, slots=True)
class IndexedUnit:
    """Immutable precomputed metadata & lexical statistics for one unit in FrozenKnowledgeSnapshot."""

    unit_id: str
    revision: int
    node_path: str
    tier: UnitTier
    category: UnitCategory
    evidence_strength: EvidenceStrength
    status: UnitStatus
    title: str
    summary: str
    conditions: Mapping[str, Any]
    condition_key: str
    inherits_from: tuple[str, ...]
    closure: tuple[str, ...]
    replaced_by: tuple[str, ...]
    provenance: Mapping[str, Any]
    semantic_digest: str
    source_layer: SourceLayer
    origin_tier: OriginTier
    relative_path: str
    file_sha256: str
    body_tokens: int
    closure_tokens: int
    doc_len: int
    header_terms: frozenset[str]
    path_terms: frozenset[str]
    term_freqs: Mapping[str, int]

    @property
    def unit_key(self) -> str:
        return f"{self.unit_id}@{self.revision}"

    @property
    def ref(self) -> str:
        return f"mindie://{self.node_path}/{self.unit_id}@{self.revision}"


@dataclass(frozen=True, slots=True)
class FrozenKnowledgeSnapshot:
    """Immutable in-memory knowledge index enabling lock-free concurrent <1.5ms reads."""

    snapshot_digest: str
    vocab_digest: str
    feeds_root: Path | None
    local_root: Path | None
    units: tuple[IndexedUnit, ...]
    id_to_idx: Mapping[str, int]
    active_indices: tuple[int, ...]
    inverted: Mapping[str, tuple[tuple[int, int], ...]]
    idf: Mapping[str, float]
    avg_doc_len: float
    condition_groups: Mapping[str, Mapping[str, Any]]
    common_by_prefix: Mapping[str, tuple[int, ...]]
    prefix_to_docs: Mapping[str, tuple[int, ...]]
    conditional_avoid_pool: tuple[ConditionalAvoidEntry, ...]
    vocab: VocabBundle
    corpus_version: str = "0.2.0"
    feeds_digest: str = ""
    local_digest: str = ""
    inline_bodies: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        missing_idf = self.inverted.keys() - self.idf.keys()
        if missing_idf:
            raise IndexIntegrityError(f"Missing IDF for indexed term {min(missing_idf)!r}")


class BoundedBodyCache:
    """Thread-safe content-addressed LRU cache for verified unit bodies (default cap: 8 MiB)."""

    def __init__(self, max_bytes: int = DEFAULT_BODY_CACHE_MAX_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes}")
        self._max_bytes = max_bytes
        self._current_bytes = 0
        self._entries: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, file_sha256: str) -> str | None:
        if not file_sha256:
            return None
        with self._lock:
            entry = self._entries.get(file_sha256)
            if entry is None:
                return None
            self._entries.move_to_end(file_sha256)
            return entry[0]

    def put(self, file_sha256: str, body: str) -> None:
        if not file_sha256:
            return
        size = len(body.encode("utf-8"))
        if size > self._max_bytes:
            return
        with self._lock:
            existing = self._entries.pop(file_sha256, None)
            if existing is not None:
                self._current_bytes -= existing[1]
            while self._entries and (self._current_bytes + size > self._max_bytes):
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._current_bytes -= evicted_size
            self._entries[file_sha256] = (body, size)
            self._current_bytes += size

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            return MappingProxyType(
                {
                    "entries": len(self._entries),
                    "current_bytes": self._current_bytes,
                    "max_bytes": self._max_bytes,
                }
            )


def _check_acyclic_edges(
    edges: Mapping[str, tuple[str, ...]],
    *,
    edge_name: str,
    require_targets_exist: bool,
) -> dict[str, tuple[str, ...]]:
    """Verify graph acyclicity via 3-color DFS and return deterministic topological closures."""
    # color: 0 = unvisited, 1 = visiting (on stack), 2 = visited
    color: dict[str, int] = {}
    closures: dict[str, tuple[str, ...]] = {}

    def dfs(uid: str, path_stack: list[str]) -> tuple[str, ...]:
        state = color.get(uid, 0)
        if state == 2:
            return closures[uid]
        if state == 1:
            cycle_start = path_stack.index(uid)
            cycle = " -> ".join([*path_stack[cycle_start:], uid])
            raise DependencyGraphError(f"Cycle detected in {edge_name}: {cycle}")

        color[uid] = 1
        path_stack.append(uid)
        ordered: list[str] = []
        seen: set[str] = set()

        for target in edges.get(uid, ()):
            if target not in edges:
                if require_targets_exist:
                    raise DependencyGraphError(
                        f"Missing {edge_name} target {target!r} referenced by {uid!r}"
                    )
                continue
            for ancestor in dfs(target, path_stack):
                if ancestor not in seen:
                    seen.add(ancestor)
                    ordered.append(ancestor)
            if target not in seen:
                seen.add(target)
                ordered.append(target)

        path_stack.pop()
        color[uid] = 2
        result = tuple(ordered)
        closures[uid] = result
        return result

    for uid in sorted(edges.keys()):
        if color.get(uid, 0) == 0:
            dfs(uid, [])
    return closures


def validate_and_compute_closures(
    units_by_id: Mapping[str, GradedUnit],
    *,
    strict_replaced_by: bool = True,
) -> dict[str, tuple[str, ...]]:
    """Validate global cross-subtree inherits_from (and replaced_by) DAGs and compute closures."""
    inherit_edges: dict[str, tuple[str, ...]] = {
        uid: u.inherits_from for uid, u in units_by_id.items()
    }
    closures = _check_acyclic_edges(
        inherit_edges,
        edge_name="inherits_from",
        require_targets_exist=True,
    )

    replace_edges: dict[str, tuple[str, ...]] = {
        uid: u.replaced_by for uid, u in units_by_id.items()
    }
    _check_acyclic_edges(
        replace_edges,
        edge_name="replaced_by",
        require_targets_exist=strict_replaced_by,
    )
    return closures


def _provenance_to_mapping(unit: GradedUnit) -> Mapping[str, Any]:
    prov: dict[str, Any] = {
        "source_type": unit.provenance.source_type,
        "source_locator": unit.provenance.source_locator,
    }
    if unit.provenance.evidence_refs:
        prov["evidence_refs"] = unit.provenance.evidence_refs
    if unit.provenance.source_digest:
        prov["source_digest"] = unit.provenance.source_digest
    if unit.provenance.experiment_status:
        prov["experiment_status"] = unit.provenance.experiment_status
    if unit.provenance.ablation_receipt is not None:
        prov["ablation_receipt"] = unit.provenance.ablation_receipt
    if unit.provenance.supersedes:
        prov["supersedes"] = unit.provenance.supersedes
    return freeze_mapping(prov)


def compute_snapshot_digest(
    *,
    units: Sequence[IndexedUnit],
    feeds_digest: str,
    local_digest: str,
    vocab_digest: str,
    corpus_version: str,
    conditional_avoid_pool: Sequence[ConditionalAvoidEntry],
) -> str:
    """Compute a deterministic sha256:<64hex> digest over snapshot structural identity."""
    payload = {
        "corpus_version": corpus_version,
        "feeds_digest": feeds_digest,
        "local_digest": local_digest,
        "vocab_digest": vocab_digest,
        "units": [
            (
                u.unit_id,
                u.revision,
                u.node_path,
                u.status,
                u.semantic_digest,
                u.file_sha256,
                u.source_layer,
                u.origin_tier,
            )
            for u in units
        ],
        "conditional_avoid_pool": [
            (a.scope_digest, a.summary, a.conditions, a.reason, a.recorded_at)
            for a in conditional_avoid_pool
        ],
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def assemble_frozen_snapshot_from_indexed(
    indexed_units: Sequence[IndexedUnit],
    *,
    vocab: VocabBundle,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    conditional_avoid_pool: Sequence[ConditionalAvoidEntry] = (),
    corpus_version: str = "0.2.0",
    feeds_digest: str = "",
    local_digest: str = "",
    inline_bodies: Mapping[str, str] | None = None,
) -> FrozenKnowledgeSnapshot:
    """Build BM25 inverted index, prefix tree, _common map, and condition groups from IndexedUnits."""
    ordered_units = tuple(sorted(indexed_units, key=lambda u: u.unit_id))
    id_to_idx: dict[str, int] = {u.unit_id: idx for idx, u in enumerate(ordered_units)}
    if len(id_to_idx) != len(ordered_units):
        raise IndexIntegrityError("Snapshot contains duplicate unit IDs")
    try:
        closures = _check_acyclic_edges(
            {u.unit_id: u.inherits_from for u in ordered_units},
            edge_name="inherits_from",
            require_targets_exist=True,
        )
    except DependencyGraphError as exc:
        raise IndexIntegrityError(str(exc)) from exc
    for unit in ordered_units:
        for ancestor in unit.closure:
            if ancestor not in id_to_idx:
                raise IndexIntegrityError(f"Unresolved ancestor {ancestor!r} in closure for {unit.unit_id!r}")
        if unit.closure != closures[unit.unit_id]:
            raise IndexIntegrityError(f"Invalid dependency closure for {unit.unit_id!r}")

    active_list: list[int] = []
    postings_builder: dict[str, list[tuple[int, int]]] = {}
    condition_groups: dict[str, Mapping[str, Any]] = {}
    common_builder: dict[str, list[int]] = {}
    prefix_builder: dict[str, list[int]] = {}
    total_active_len = 0

    for idx, unit in enumerate(ordered_units):
        if unit.condition_key not in condition_groups:
            condition_groups[unit.condition_key] = unit.conditions

        if unit.status != "active":
            continue

        active_list.append(idx)
        total_active_len += unit.doc_len

        for term, tf in unit.term_freqs.items():
            if tf > 0:
                postings_builder.setdefault(term, []).append((idx, tf))

        scope = common_scope_for_node_path(unit.node_path)
        if scope is not None and unit.tier == "L1":
            common_builder.setdefault(scope, []).append(idx)

        parts = unit.node_path.split("/")
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            prefix_builder.setdefault(prefix, []).append(idx)

    active_count = len(active_list)
    avg_doc_len = (total_active_len / active_count) if active_count > 0 else 1.0

    inverted: dict[str, tuple[tuple[int, int], ...]] = {}
    idf: dict[str, float] = {}
    for term, postings in postings_builder.items():
        df = len(postings)
        inverted[term] = tuple(postings)
        idf[term] = math.log(1.0 + (active_count - df + 0.5) / (df + 0.5))

    avoid_tuple = tuple(conditional_avoid_pool)
    resolved_digest = compute_snapshot_digest(
        units=ordered_units,
        feeds_digest=feeds_digest,
        local_digest=local_digest,
        vocab_digest=vocab.vocab_digest,
        corpus_version=corpus_version,
        conditional_avoid_pool=avoid_tuple,
    )

    return FrozenKnowledgeSnapshot(
        snapshot_digest=resolved_digest,
        vocab_digest=vocab.vocab_digest,
        feeds_root=feeds_root,
        local_root=local_root,
        units=ordered_units,
        id_to_idx=MappingProxyType(id_to_idx),
        active_indices=tuple(active_list),
        inverted=MappingProxyType(inverted),
        idf=MappingProxyType(idf),
        avg_doc_len=avg_doc_len,
        condition_groups=MappingProxyType(condition_groups),
        common_by_prefix=MappingProxyType(
            {prefix: tuple(indices) for prefix, indices in sorted(common_builder.items())}
        ),
        prefix_to_docs=MappingProxyType(
            {prefix: tuple(indices) for prefix, indices in sorted(prefix_builder.items())}
        ),
        conditional_avoid_pool=avoid_tuple,
        vocab=vocab,
        corpus_version=corpus_version,
        feeds_digest=feeds_digest,
        local_digest=local_digest,
        inline_bodies=MappingProxyType(dict(inline_bodies)) if inline_bodies else MappingProxyType({}),
    )


def build_frozen_snapshot(
    units: Sequence[GradedUnit],
    *,
    vocab: VocabBundle | None = None,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    conditional_avoid_pool: Sequence[ConditionalAvoidEntry] = (),
    corpus_version: str = "0.2.0",
    feeds_digest: str = "",
    local_digest: str = "",
    keep_inline_bodies: bool = False,
    strict_replaced_by: bool = True,
) -> FrozenKnowledgeSnapshot:
    """Validate DAGs, tokenize documents, and construct a FrozenKnowledgeSnapshot."""
    active_vocab = default_vocab_bundle() if vocab is None else vocab
    units_by_id: dict[str, GradedUnit] = {}
    for unit in units:
        if unit.unit_id in units_by_id:
            raise ValueError(f"Duplicate unit_id in snapshot build: {unit.unit_id!r}")
        units_by_id[unit.unit_id] = unit

    closures = validate_and_compute_closures(units_by_id, strict_replaced_by=strict_replaced_by)

    indexed: list[IndexedUnit] = []
    inline_map: dict[str, str] = {}
    for uid in sorted(units_by_id.keys()):
        unit = units_by_id[uid]
        closure = closures[uid]
        closure_tokens = unit.body_token_estimate + sum(
            units_by_id[aid].body_token_estimate for aid in closure
        )
        header_text = " ".join(
            (unit.title, *unit.triggers.keywords, *unit.triggers.error_signatures)
        )
        header_terms = frozenset(tokenize_counts(header_text, active_vocab, expand_aliases=False))
        path_terms = frozenset(
            tokenize_counts(unit.node_path.replace("/", " "), active_vocab, expand_aliases=False)
        )
        full_text = "\n".join(
            (
                unit.title,
                unit.summary,
                *unit.triggers.keywords,
                *unit.triggers.error_signatures,
                unit.node_path.replace("/", " "),
                unit.body,
            )
        )
        term_freqs = tokenize_counts(full_text, active_vocab, expand_aliases=False)
        doc_len = sum(term_freqs.values())
        cond_key = canonical_json(unit.conditions)

        indexed.append(
            IndexedUnit(
                unit_id=unit.unit_id,
                revision=unit.revision,
                node_path=unit.node_path,
                tier=unit.tier,
                category=unit.category,
                evidence_strength=unit.evidence_strength,
                status=unit.status,
                title=unit.title,
                summary=unit.summary,
                conditions=unit.conditions,
                condition_key=cond_key,
                inherits_from=unit.inherits_from,
                closure=closure,
                replaced_by=unit.replaced_by,
                provenance=_provenance_to_mapping(unit),
                semantic_digest=unit.semantic_digest,
                source_layer=unit.source_layer,
                origin_tier=unit.origin_tier,
                relative_path=unit.relative_path,
                file_sha256=unit.file_sha256,
                body_tokens=unit.body_token_estimate,
                closure_tokens=closure_tokens,
                doc_len=doc_len,
                header_terms=header_terms,
                path_terms=path_terms,
                term_freqs=MappingProxyType(term_freqs),
            )
        )
        if keep_inline_bodies:
            inline_map[unit.unit_id] = unit.body

    return assemble_frozen_snapshot_from_indexed(
        indexed,
        vocab=active_vocab,
        feeds_root=feeds_root,
        local_root=local_root,
        conditional_avoid_pool=conditional_avoid_pool,
        corpus_version=corpus_version,
        feeds_digest=feeds_digest,
        local_digest=local_digest,
        inline_bodies=inline_map if keep_inline_bodies else None,
    )


def collect_common_chain(snapshot: FrozenKnowledgeSnapshot, node_prefix: str) -> tuple[int, ...]:
    """Collect cascading L1 _common baseline doc indices from root '' down to node_prefix."""
    seen: set[int] = set()
    chain: list[int] = []
    prefixes = [""]
    cleaned = node_prefix.strip("/") if node_prefix else ""
    if cleaned == "_common":
        cleaned = ""
    elif cleaned.endswith("/_common"):
        cleaned = cleaned[: -len("/_common")]

    if cleaned:
        parts = cleaned.split("/")
        for i in range(1, len(parts) + 1):
            prefixes.append("/".join(parts[:i]))

    for prefix in prefixes:
        for idx in snapshot.common_by_prefix.get(prefix, ()):
            if idx not in seen:
                seen.add(idx)
                chain.append(idx)
    return tuple(chain)
