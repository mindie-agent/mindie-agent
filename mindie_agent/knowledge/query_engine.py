# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Pure read-only zero-side-effect kb_query and kb_explain retrieval engine.

[Invariants]
- Implements KnowledgeReadEngine Protocol with zero disk writes, zero locks, zero sqlite3/state_store.
- kb_query defaults to navigation_only=True, full-tree or O(1) arbitrary-depth node_prefix search,
  real (unit_id, revision) known_refs deduplication, PR #140 dual intent locking ready_to_apply=False
  under intent='reference', mode='explore' L3 stripping with L1/L2 promotion & single units[] copy.
- kb_explain enforces strict @REV gate for intent='reference', detects relocated_refs on 1->N git mv,
  blocks ready_to_apply on any stale (deprecated) ancestor, deduplicates topological requires[] with
  zero _legacy_view double copy, and delegates budget assembly to O(N) budget.py.
[Timeouts & Locks] Lock-free single-stat snapshot lookup via SnapshotManager.
[Side-Effect Policy] Strictly read-only, zero side effects.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.knowledge.api import (
    ApplicabilityResult,
    ApplicabilityState,
    ConditionalAvoidEntry,
    KbExplainRequest,
    KbExplainResponse,
    KbQueryRequest,
    KbQueryResponse,
    NavigationCard,
    ParsedRef,
    QueryIntent,
    RelocatedRef,
    RevisionMismatch,
    StaleAncestor,
    UnitBodyView,
    UnitRoute,
)
from mindie_agent.knowledge.budget import (
    MAX_BUDGET_EXCLUDED_ITEMS,
    assemble_explain_response,
    assemble_query_response,
    estimate_card_base_bytes,
    estimate_card_condition_bytes,
    estimate_unit_bytes,
)
from mindie_agent.knowledge.conditions import (
    combine_applicability,
    match_conditions,
    mismatches_to_mapping,
)
from mindie_agent.knowledge.index import (
    FrozenKnowledgeSnapshot,
    IndexedUnit,
    IndexIntegrityError,
    collect_common_chain,
)
from mindie_agent.knowledge.snapshot import (
    CORPORA_EMPTY_REMEDIATION,
    CORPORA_EMPTY_WARNING,
    SnapshotManager,
)
from mindie_agent.knowledge.tokenizer import tokenize_query_weights
from mindie_agent.knowledge.uri import (
    normalize_node_prefix,
    parse_known_refs,
    parse_ref,
    redirect_legacy_ref,
)

__all__ = (
    "DEFAULT_EXPLAIN_TOKEN_BUDGET",
    "DEFAULT_QUERY_TOKEN_BUDGET",
    "KnowledgeEngine",
    "create_read_engine",
)

DEFAULT_QUERY_TOKEN_BUDGET: int = 8_000
MAX_QUERY_TOKEN_BUDGET: int = 64_000
DEFAULT_EXPLAIN_TOKEN_BUDGET: int = 16_000
MAX_EXPLAIN_TOKEN_BUDGET: int = 128_000

_BM25_K1: float = 1.5
_BM25_B: float = 0.75
_ASCEND_TOPIC_TERMS = frozenset({"cann", "hccl"})
_BASELINE_SCORE: float = 0.05
_MAX_REFERENCE_CARDS: int = 5
_TOP_HITS_FOR_COMMON_CHAIN: int = 5

_TIER_RANK: Mapping[str, int] = MappingProxyType({"L1": 1, "L2": 2, "L3": 3, "L4": 4})
_CardKey = tuple[str, int, ApplicabilityState, bool]

_EMPTY_MISMATCH_MAP: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
_EMPTY_BYTE_MAP: Mapping[tuple[str, int], int] = MappingProxyType({})
_VERDICT_CACHE_MAX_ENTRIES: int = 64
_ENVELOPE_OVERHEAD_BYTES: int = 440
_MIN_CARD_BYTES: int = 365
_UNIT_META_OVERHEAD_BYTES: int = 420
_REF_ENTRY_OVERHEAD_BYTES: int = 16


def _utf8_len(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8"))


def _estimate_indexed_unit_bytes(unit: IndexedUnit, eff_app: ApplicabilityResult) -> int:
    """O(1) zero-I/O byte estimate for a deduped unit aligned with budget.estimate_unit_bytes."""
    cond_b = sum(_utf8_len(str(k)) + _utf8_len(str(v)) + 8 for k, v in unit.conditions.items())
    prov_b = sum(_utf8_len(str(k)) + _utf8_len(str(v)) + 8 for k, v in unit.provenance.items())
    inh_b = sum(_utf8_len(uid) + 4 for uid in unit.inherits_from)
    miss_b = sum(_utf8_len(k) + 4 for k in eff_app.missing_conditions)
    mm_b = len(eff_app.mismatched_conditions) * 96
    raw = (
        _UNIT_META_OVERHEAD_BYTES
        + _utf8_len(unit.ref)
        + _utf8_len(unit.unit_id)
        + _utf8_len(unit.node_path)
        + _utf8_len(unit.title)
        + (unit.body_tokens * 4)
        + cond_b
        + prov_b
        + inh_b
        + miss_b
        + mm_b
    )
    return int(raw * 1.05) + 8


def _card_bytes_for_doc(
    doc_idx: int,
    eff_app: ApplicabilityResult,
    card_base_bytes: tuple[int, ...],
    cond_extra_memo: dict[int, int],
) -> int:
    cond_extra = cond_extra_memo.get(doc_idx)
    if cond_extra is None:
        mismatched = eff_app.mismatched_conditions
        cond_extra = estimate_card_condition_bytes(
            eff_app.missing_conditions,
            {mm.key for mm in mismatched} if mismatched else (),
        )
        cond_extra_memo[doc_idx] = cond_extra
    return card_base_bytes[doc_idx] + cond_extra


class _LazyConditionGroupCache(dict[str, ApplicabilityResult]):
    """On-demand memoizing cache mapping condition_key -> ApplicabilityResult."""

    __slots__ = ("_groups", "_observed")

    def __init__(
        self,
        groups: Mapping[str, Mapping[str, Any]],
        observed: Mapping[str, Any],
    ) -> None:
        super().__init__()
        self._groups = groups
        self._observed = observed

    def __missing__(self, cond_key: str) -> ApplicabilityResult:
        res = match_conditions(self._groups[cond_key], self._observed)
        self[cond_key] = res
        return res


def _observed_cache_key(observed: Mapping[str, Any]) -> str:
    if not observed:
        return "{}"
    return json.dumps(observed, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _eval_condition_groups(
    snapshot: FrozenKnowledgeSnapshot,
    observed: Mapping[str, Any],
) -> Mapping[str, ApplicabilityResult]:
    return _LazyConditionGroupCache(snapshot.condition_groups, observed)


def _required_unit_index(snapshot: FrozenKnowledgeSnapshot, unit_id: str) -> int:
    try:
        return snapshot.id_to_idx[unit_id]
    except KeyError as exc:
        raise IndexIntegrityError(f"Unresolved required unit {unit_id!r}") from exc


def _compute_effective_verdict(
    snapshot: FrozenKnowledgeSnapshot,
    doc_idx: int,
    group_results: Mapping[str, ApplicabilityResult],
    memo: dict[int, tuple[ApplicabilityResult, bool]],
) -> tuple[ApplicabilityResult, bool]:
    cached = memo.get(doc_idx)
    if cached is not None:
        return cached

    unit = snapshot.units[doc_idx]
    results: list[ApplicabilityResult] = []
    has_stale = unit.status == "deprecated"
    for anc_id in unit.closure:
        anc_idx = _required_unit_index(snapshot, anc_id)
        anc = snapshot.units[anc_idx]
        if anc.status == "deprecated":
            has_stale = True
        results.append(group_results[anc.condition_key])
    results.append(group_results[unit.condition_key])

    combined = combine_applicability(results)
    verdict = (combined, has_stale)
    memo[doc_idx] = verdict
    return verdict


def _ready_to_apply(
    unit: IndexedUnit, applicability: ApplicabilityResult, has_stale: bool, intent: QueryIntent
) -> bool:
    return (
        intent == "apply"
        and applicability.state == "matched"
        and not has_stale
        and unit.status == "active"
    )


def _make_card(
    unit: IndexedUnit,
    *,
    score: float,
    applicability: ApplicabilityResult,
    has_stale: bool,
    intent: QueryIntent,
    ref: str | None = None,
) -> NavigationCard:
    return NavigationCard(
        ref=unit.ref if ref is None else ref,
        unit_id=unit.unit_id,
        revision=unit.revision,
        node_path=unit.node_path,
        tier=unit.tier,
        category=unit.category,
        evidence_strength=unit.evidence_strength,
        title=unit.title,
        summary=unit.summary,
        score=round(score, 6),
        applicability_state=applicability.state,
        missing_conditions=applicability.missing_conditions,
        mismatched_conditions=(
            mismatches_to_mapping(applicability.mismatched_conditions)
            if applicability.mismatched_conditions
            else _EMPTY_MISMATCH_MAP
        ),
        ready_to_apply=_ready_to_apply(unit, applicability, has_stale, intent),
        body_token_estimate=unit.body_tokens,
        closure_token_estimate=unit.closure_tokens,
        source_layer=unit.source_layer,
    )


def _make_body_view(
    unit: IndexedUnit,
    *,
    body: str,
    route: UnitRoute,
    applicability: ApplicabilityResult,
    has_stale: bool,
    intent: QueryIntent,
) -> UnitBodyView:
    return UnitBodyView(
        ref=unit.ref,
        unit_id=unit.unit_id,
        revision=unit.revision,
        node_path=unit.node_path,
        tier=unit.tier,
        category=unit.category,
        evidence_strength=unit.evidence_strength,
        status=unit.status,
        title=unit.title,
        route=route,
        applicability_state=applicability.state,
        missing_conditions=applicability.missing_conditions,
        mismatched_conditions=mismatches_to_mapping(applicability.mismatched_conditions),
        ready_to_apply=_ready_to_apply(unit, applicability, has_stale, intent),
        inherits_from=unit.inherits_from,
        conditions=unit.conditions,
        provenance=unit.provenance,
        body=body,
        source_layer=unit.source_layer,
    )


@dataclass(frozen=True, slots=True)
class _SnapshotQueryAccel:
    """Immutable per-snapshot lookup tables for sub-millisecond hot kb_query."""

    refs: tuple[str, ...]
    card_base_bytes: tuple[int, ...]
    bm25_doc_norm: tuple[float, ...]
    tier_rank: tuple[int, ...]
    unit_ids: tuple[str, ...]
    is_l4: tuple[bool, ...]
    header_postings: Mapping[str, tuple[int, ...]]
    path_postings: Mapping[str, tuple[int, ...]]


def _build_snapshot_accel(snapshot: FrozenKnowledgeSnapshot) -> _SnapshotQueryAccel:
    avgdl = snapshot.avg_doc_len if snapshot.avg_doc_len > 0.0 else 1.0
    one_minus_b = 1.0 - _BM25_B
    inv_avgdl = _BM25_B / avgdl

    refs: list[str] = []
    card_base_bytes: list[int] = []
    bm25_doc_norm: list[float] = []
    tier_rank: list[int] = []
    unit_ids: list[str] = []
    is_l4: list[bool] = []
    h_map: dict[str, list[int]] = {}
    p_map: dict[str, list[int]] = {}

    for idx, unit in enumerate(snapshot.units):
        ref = unit.ref
        refs.append(ref)
        card_base_bytes.append(
            estimate_card_base_bytes(
                ref,
                unit.title,
                unit.summary,
                unit_id=unit.unit_id,
                node_path=unit.node_path,
            )
        )
        bm25_doc_norm.append(_BM25_K1 * (one_minus_b + unit.doc_len * inv_avgdl))
        tier_rank.append(_TIER_RANK[unit.tier])
        unit_ids.append(unit.unit_id)
        is_l4.append(unit.tier == "L4")
        for term in unit.header_terms:
            bucket = h_map.get(term)
            if bucket is None:
                h_map[term] = [idx]
            else:
                bucket.append(idx)
        for term in unit.path_terms:
            bucket = p_map.get(term)
            if bucket is None:
                p_map[term] = [idx]
            else:
                bucket.append(idx)

    return _SnapshotQueryAccel(
        refs=tuple(refs),
        card_base_bytes=tuple(card_base_bytes),
        bm25_doc_norm=tuple(bm25_doc_norm),
        tier_rank=tuple(tier_rank),
        unit_ids=tuple(unit_ids),
        is_l4=tuple(is_l4),
        header_postings=MappingProxyType({t: tuple(v) for t, v in h_map.items()}),
        path_postings=MappingProxyType({t: tuple(v) for t, v in p_map.items()}),
    )


def _score_bm25(
    snapshot: FrozenKnowledgeSnapshot,
    query: str,
    *,
    norm_prefix: str | None,
    mode: str,
    accel: _SnapshotQueryAccel | None = None,
) -> list[tuple[int, float]]:
    """Require HCCL/CANN overlap for agent-engineering hits in unscoped topic queries."""
    q_weights = tokenize_query_weights(query, snapshot.vocab)
    if not q_weights:
        return []

    cand_lookup: set[int] | None = None
    if norm_prefix is not None:
        prefix_docs = snapshot.prefix_to_docs.get(norm_prefix, ())
        if not prefix_docs:
            return []
        cand_lookup = set(prefix_docs)

    if accel is None:
        accel = _build_snapshot_accel(snapshot)

    inverted = snapshot.inverted
    idf_map = snapshot.idf
    doc_norms = accel.bm25_doc_norm
    k1_plus_1 = _BM25_K1 + 1.0

    raw_scores: dict[int, float] = {}
    raw_get = raw_scores.get
    header_postings = accel.header_postings
    path_postings = accel.path_postings
    header_hits: set[int] = set()
    path_hits: set[int] = set()

    for term, weight in q_weights.items():
        hp = header_postings.get(term)
        if hp:
            header_hits.update(hp)
        pp = path_postings.get(term)
        if pp:
            path_hits.update(pp)
        postings = inverted.get(term)
        if not postings:
            continue
        try:
            idf = idf_map[term]
        except KeyError as exc:
            raise IndexIntegrityError(f"Missing IDF for indexed term {term!r}") from exc
        if idf <= 0.0:
            continue
        w_idf = weight * idf
        if cand_lookup is None:
            for doc_idx, tf in postings:
                raw_scores[doc_idx] = (
                    raw_get(doc_idx, 0.0) + w_idf * (tf * k1_plus_1) / (tf + doc_norms[doc_idx])
                )
        else:
            for doc_idx, tf in postings:
                if doc_idx not in cand_lookup:
                    continue
                raw_scores[doc_idx] = (
                    raw_get(doc_idx, 0.0) + w_idf * (tf * k1_plus_1) / (tf + doc_norms[doc_idx])
                )

    if not raw_scores:
        return []

    topic_terms = _ASCEND_TOPIC_TERMS.intersection(q_weights) if norm_prefix is None else ()
    topic_docs = {
        doc_idx for term in topic_terms for doc_idx, _ in inverted.get(term, ())
    }

    tier_ranks = accel.tier_rank
    unit_ids = accel.unit_ids
    is_l4 = accel.is_l4
    l4_mult = 0.55 if mode == "reuse" else (1.35 if mode == "explore" else 1.0)

    scored_tuples: list[tuple[float, int, str, int]] = []
    append_tuple = scored_tuples.append
    for doc_idx, score in raw_scores.items():
        if topic_terms and doc_idx not in topic_docs:
            node_path = snapshot.units[doc_idx].node_path
            if node_path == "agent-engineering" or node_path.startswith("agent-engineering/"):
                continue
        if doc_idx in header_hits:
            score *= 1.25
        if doc_idx in path_hits:
            score *= 1.10
        if is_l4[doc_idx]:
            score *= l4_mult
        append_tuple((-score, tier_ranks[doc_idx], unit_ids[doc_idx], doc_idx))

    scored_tuples.sort()
    return [(doc_idx, -neg_score) for neg_score, _, _, doc_idx in scored_tuples]


def _record_known_hit(hits: list[str], seen: set[str], ref: str) -> None:
    if ref not in seen:
        seen.add(ref)
        hits.append(ref)


def _admit_cards_into_window(
    candidates: Iterable[tuple[int, float, ApplicabilityResult, bool]],
    *,
    snap: FrozenKnowledgeSnapshot,
    accel: _SnapshotQueryAccel,
    cond_extra_memo: dict[int, int],
    intent: QueryIntent,
    known_cards: frozenset[_CardKey],
    explicit_known: frozenset[tuple[str, int]],
    emitted_ids: set[str],
    skip_known_hit_ids: set[str],
    known_hits: list[str],
    known_hits_seen: set[str],
    excluded: list[str],
    out_cards: list[NavigationCard],
    virtual_used: int,
    max_bytes: int,
) -> int:
    """Admit cards into the query budget window while reserving slots for deduped hits."""
    units = snap.units
    refs = accel.refs
    unit_ids = accel.unit_ids
    card_base_bytes = accel.card_base_bytes
    has_explicit = bool(explicit_known)

    for doc_idx, score, eff_app, has_stale in candidates:
        unit_id = unit_ids[doc_idx]
        if unit_id in emitted_ids:
            continue
        unit = units[doc_idx]
        key = (unit_id, unit.revision)
        ref = refs[doc_idx]

        if max_bytes - virtual_used < _MIN_CARD_BYTES:
            if has_explicit and key in explicit_known:
                emitted_ids.add(unit_id)
                if unit_id not in skip_known_hit_ids:
                    _record_known_hit(known_hits, known_hits_seen, ref)
                continue
            if len(excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
                emitted_ids.add(unit_id)
                excluded.append(ref)
                continue
            if not has_explicit:
                break
            continue

        emitted_ids.add(unit_id)
        c_bytes = _card_bytes_for_doc(doc_idx, eff_app, card_base_bytes, cond_extra_memo)

        card_key = (unit_id, unit.revision, eff_app.state, _ready_to_apply(unit, eff_app, has_stale, intent))
        if key in explicit_known or card_key in known_cards:
            if unit_id in skip_known_hit_ids:
                continue
            if virtual_used + c_bytes <= max_bytes:
                _record_known_hit(known_hits, known_hits_seen, ref)
                virtual_used += c_bytes
            elif has_explicit and key in explicit_known:
                _record_known_hit(known_hits, known_hits_seen, ref)
            elif len(excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
                excluded.append(ref)
            continue

        if virtual_used + c_bytes <= max_bytes:
            virtual_used += c_bytes
            out_cards.append(
                _make_card(
                    unit,
                    ref=ref,
                    score=score,
                    applicability=eff_app,
                    has_stale=has_stale,
                    intent=intent,
                )
            )
        elif len(excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
            excluded.append(ref)

    return virtual_used


class _SessionDedupTracker:
    """Bounded thread-safe LRU tracking delivered unit bodies and navigation cards per snapshot."""

    __slots__ = (
        "_bodies",
        "_cache_bodies",
        "_cache_cards",
        "_cache_digest",
        "_cards",
        "_lock",
        "_max_entries",
    )

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._bodies: OrderedDict[tuple[str, str, int], int] = OrderedDict()
        self._cards: OrderedDict[tuple[str, _CardKey], None] = OrderedDict()
        self._max_entries = max(1, max_entries)
        self._cache_digest: str | None = None
        self._cache_bodies: Mapping[tuple[str, int], int] = _EMPTY_BYTE_MAP
        self._cache_cards: frozenset[_CardKey] = frozenset()

    def _snapshot_views_locked(
        self, snapshot_digest: str
    ) -> tuple[Mapping[tuple[str, int], int], frozenset[_CardKey]]:
        if self._cache_digest == snapshot_digest:
            return self._cache_bodies, self._cache_cards
        bodies = MappingProxyType(
            {
                (uid, rev): est_bytes
                for (digest, uid, rev), est_bytes in self._bodies.items()
                if digest == snapshot_digest
            }
        )
        cards = frozenset(
            key for digest, key in self._cards if digest == snapshot_digest
        )
        self._cache_digest = snapshot_digest
        self._cache_bodies = bodies
        self._cache_cards = cards
        return bodies, cards

    def delivered_for(self, snapshot_digest: str) -> frozenset[tuple[str, int]]:
        """Return (unit_id, revision) pairs delivered as full unit bodies."""
        with self._lock:
            bodies, _ = self._snapshot_views_locked(snapshot_digest)
            return frozenset(bodies)

    def delivered_state_for(
        self, snapshot_digest: str
    ) -> tuple[Mapping[tuple[str, int], int], frozenset[_CardKey]]:
        """Return (body_bytes_map, delivered_card_keys) for snapshot_digest."""
        with self._lock:
            return self._snapshot_views_locked(snapshot_digest)

    def record(
        self,
        snapshot_digest: str,
        units: Sequence[UnitBodyView] = (),
        cards: Sequence[NavigationCard] = (),
    ) -> None:
        if not units and not cards:
            return
        with self._lock:
            changed = False
            for unit in units:
                key = (snapshot_digest, unit.unit_id, unit.revision)
                u_bytes = estimate_unit_bytes(unit)
                if self._bodies.get(key) != u_bytes:
                    changed = True
                self._bodies[key] = u_bytes
                self._bodies.move_to_end(key)
            for card in chain(units, cards):
                key = (snapshot_digest, (card.unit_id, card.revision, card.applicability_state, card.ready_to_apply))
                if key not in self._cards:
                    changed = True
                self._cards[key] = None
                self._cards.move_to_end(key)
            while len(self._bodies) > self._max_entries:
                self._bodies.popitem(last=False)
                changed = True
            while len(self._cards) > self._max_entries:
                self._cards.popitem(last=False)
                changed = True
            if changed:
                self._cache_digest = None


def _resolve_ref_in_snapshot(
    snap: FrozenKnowledgeSnapshot,
    raw_ref: str,
    parsed: ParsedRef,
    accel: _SnapshotQueryAccel,
) -> tuple[int | None, Mapping[str, Any] | None]:
    """Deterministic 4-tier snapshot ref lookup (exact -> unit- prefix -> scoped unique suffix -> BM25 suggestions)."""
    exact = snap.id_to_idx.get(parsed.unit_id)
    if exact is not None:
        return exact, None

    if parsed.is_short_slug:
        prefixed = snap.id_to_idx.get(f"unit-{parsed.unit_id}")
        if prefixed is not None:
            return prefixed, None

    slug = parsed.unit_id.removeprefix("unit-")
    if parsed.requested_node_path is not None:
        pool: Sequence[int] = snap.prefix_to_docs.get(parsed.requested_node_path, ())
        if not pool:
            pool = snap.active_indices or tuple(range(len(snap.units)))
    else:
        pool = snap.active_indices or tuple(range(len(snap.units)))

    suffix_matches: list[int] = []
    for idx in pool:
        uid = snap.units[idx].unit_id
        bare_uid = uid.removeprefix("unit-")
        if uid == f"unit-{slug}" or bare_uid == slug or uid.endswith(f"-{slug}"):
            suffix_matches.append(idx)

    if len(suffix_matches) == 1:
        return suffix_matches[0], None
    if len(suffix_matches) > 1:
        candidates = tuple(snap.units[i].ref for i in suffix_matches[:8])
        return None, MappingProxyType(
            {
                "ref": raw_ref,
                "error_code": "ambiguous_ref",
                "reason": (
                    f"Short ref matched {len(suffix_matches)} units; "
                    "pass one of the canonical candidates."
                ),
                "candidates": candidates,
            }
        )

    bm25_hits = _score_bm25(snap, raw_ref, norm_prefix=None, mode="reuse", accel=accel)[:3]
    suggestions = tuple(snap.units[i].ref for i, _ in bm25_hits)
    return None, MappingProxyType(
        {
            "ref": raw_ref,
            "unit_id": parsed.unit_id,
            "error_code": "not_found",
            "reason": "Unit not found in active snapshot",
            "suggestions": suggestions,
        }
    )


class KnowledgeEngine:
    """Pure read-only retrieval engine implementing KnowledgeReadEngine."""

    def __init__(
        self,
        snapshot_manager: SnapshotManager,
        *,
        enable_session_dedup: bool = False,
    ) -> None:
        self._manager = snapshot_manager
        self._verdict_lock = threading.Lock()
        self._verdict_cache: OrderedDict[
            tuple[str, str],
            tuple[_LazyConditionGroupCache, dict[int, tuple[ApplicabilityResult, bool]], dict[int, int]],
        ] = OrderedDict()
        self._last_accel_pair: tuple[FrozenKnowledgeSnapshot, _SnapshotQueryAccel] | None = None
        self._session_dedup: _SessionDedupTracker | None = (
            _SessionDedupTracker() if enable_session_dedup else None
        )

    @property
    def snapshot_manager(self) -> SnapshotManager:
        return self._manager

    def _get_snapshot_accel(self, snap: FrozenKnowledgeSnapshot) -> _SnapshotQueryAccel:
        pair = self._last_accel_pair
        if pair is not None and pair[0] is snap:
            return pair[1]
        with self._verdict_lock:
            pair = self._last_accel_pair
            if pair is not None and pair[0] is snap:
                return pair[1]
            accel = _build_snapshot_accel(snap)
            self._last_accel_pair = (snap, accel)
            return accel

    def _get_verdict_caches(
        self,
        snap: FrozenKnowledgeSnapshot,
        observed: Mapping[str, Any],
    ) -> tuple[
        Mapping[str, ApplicabilityResult],
        dict[int, tuple[ApplicabilityResult, bool]],
        dict[int, int],
    ]:
        cache_key = (snap.snapshot_digest, _observed_cache_key(observed))
        with self._verdict_lock:
            hit = self._verdict_cache.get(cache_key)
            if hit is not None:
                self._verdict_cache.move_to_end(cache_key)
                return hit
            entry = (_LazyConditionGroupCache(snap.condition_groups, observed), {}, {})
            self._verdict_cache[cache_key] = entry
            if len(self._verdict_cache) > _VERDICT_CACHE_MAX_ENTRIES:
                self._verdict_cache.popitem(last=False)
            return entry

    def kb_query(self, req: KbQueryRequest) -> KbQueryResponse:
        """[Cohesive-Pipeline] Search the knowledge tree; defaults to navigation_only=True full-tree cards."""
        if not isinstance(req.query, str) or not req.query.strip():
            raise ValueError("KbQueryRequest.query must be a non-empty string")
        if req.intent not in ("apply", "reference"):
            raise ValueError(f"Unsupported intent {req.intent!r}: expected 'apply' or 'reference'")
        if req.mode not in ("reuse", "explore"):
            raise ValueError(f"Unsupported mode {req.mode!r}: expected 'reuse' or 'explore'")

        budget = DEFAULT_QUERY_TOKEN_BUDGET if req.token_budget is None else req.token_budget
        if isinstance(budget, bool) or not isinstance(budget, int) or not (
            1 <= budget <= MAX_QUERY_TOKEN_BUDGET
        ):
            raise ValueError(
                f"token_budget must be an integer in 1..{MAX_QUERY_TOKEN_BUDGET}, got {budget!r}"
            )

        norm_prefix = normalize_node_prefix(req.node_prefix)
        snap = self._manager.current()
        explicit_known = parse_known_refs(req.known_refs, snapshot=snap)
        if self._session_dedup is not None:
            session_bodies, session_cards = self._session_dedup.delivered_state_for(
                snap.snapshot_digest
            )
        else:
            session_bodies, session_cards = _EMPTY_BYTE_MAP, frozenset()
        known_bodies = explicit_known | frozenset(session_bodies) if session_bodies else explicit_known
        observed = req.conditions if req.conditions is not None else {}

        group_results, verdict_memo, cond_extra_memo = self._get_verdict_caches(snap, observed)
        accel = self._get_snapshot_accel(snap)

        scored = _score_bm25(
            snap, req.query, norm_prefix=norm_prefix, mode=req.mode, accel=accel
        )

        matched_hits: list[tuple[int, float, ApplicabilityResult, bool]] = []
        unknown_hits: list[tuple[int, float, ApplicabilityResult, bool]] = []
        reference_hits: list[tuple[int, float, ApplicabilityResult, bool]] = []
        verdict_get = verdict_memo.get
        intent_is_ref = req.intent == "reference"

        for doc_idx, score in scored:
            verdict = verdict_get(doc_idx)
            if verdict is None:
                verdict = _compute_effective_verdict(snap, doc_idx, group_results, verdict_memo)
            eff_app, has_stale = verdict
            state = eff_app.state
            if state == "matched":
                matched_hits.append((doc_idx, score, eff_app, has_stale))
            elif state == "unknown":
                unknown_hits.append((doc_idx, score, eff_app, has_stale))
            elif intent_is_ref:
                reference_hits.append((doc_idx, score, eff_app, has_stale))

        # Collect cascading _common L1 baselines
        common_indices = self._collect_applicable_commons(
            snap,
            norm_prefix=norm_prefix,
            matched_hits=matched_hits,
            unknown_hits=unknown_hits,
            reference_hits=reference_hits,
            group_results=group_results,
            verdict_memo=verdict_memo,
        )

        # mode="explore": strip L3 workflows, promote matched L1/L2 ancestors, filter avoid pool
        stripped_l3_ids: list[str] = []
        promoted_indices: list[int] = []
        promoted_seen: set[int] = set()
        conditional_avoid: list[ConditionalAvoidEntry] = []

        if req.mode == "explore":
            for hits in (matched_hits, unknown_hits, reference_hits):
                retained = []
                for item in hits:
                    unit = snap.units[item[0]]
                    if unit.tier != "L3":
                        retained.append(item)
                        continue
                    stripped_l3_ids.append(unit.unit_id)
                    for anc_id in unit.closure:
                        anc_idx = _required_unit_index(snap, anc_id)
                        if anc_idx in promoted_seen:
                            continue
                        anc = snap.units[anc_idx]
                        if anc.status != "active" or anc.tier not in ("L1", "L2"):
                            continue
                        anc_app, anc_stale = _compute_effective_verdict(
                            snap, anc_idx, group_results, verdict_memo
                        )
                        if anc_app.state == "matched" and not anc_stale:
                            promoted_seen.add(anc_idx)
                            promoted_indices.append(anc_idx)
                hits[:] = retained

            for avoid_entry in snap.conditional_avoid_pool:
                if match_conditions(avoid_entry.conditions, observed).state == "matched":
                    conditional_avoid.append(avoid_entry)

        known_hits: list[str] = []
        known_hits_seen: set[str] = set()
        max_bytes = budget * 4
        base_skeleton_bytes = _ENVELOPE_OVERHEAD_BYTES + sum(
            _REF_ENTRY_OVERHEAD_BYTES + _utf8_len(uid) for uid in stripped_l3_ids
        )
        ref_slice = reference_hits[:_MAX_REFERENCE_CARDS]

        if req.navigation_only is not False:
            # Tri-state navigation_only: True = strict cards; None = adaptive inline L1/L2 expansion
            auto_units, auto_virtual_bytes = self._try_adaptive_inline(
                snap,
                req,
                budget=budget,
                matched_hits=matched_hits,
                unknown_hits=unknown_hits,
                known_bodies=known_bodies,
                session_bodies=session_bodies,
                group_results=group_results,
                verdict_memo=verdict_memo,
                known_hits=known_hits,
                known_hits_seen=known_hits_seen,
            )
            auto_unit_ids = {u.unit_id for u in auto_units}
            virtual_used = base_skeleton_bytes + auto_virtual_bytes
            emitted_ids: set[str] = set()
            tail_excluded: list[str] = []

            foundation_candidates = [
                (doc_idx, _BASELINE_SCORE, verdict_memo[doc_idx][0], verdict_memo[doc_idx][1])
                for doc_idx in chain(common_indices, promoted_indices)
            ]
            foundation_cards: list[NavigationCard] = []
            virtual_used = _admit_cards_into_window(
                foundation_candidates,
                snap=snap,
                accel=accel,
                cond_extra_memo=cond_extra_memo,
                intent=req.intent,
                known_cards=session_cards,
                explicit_known=explicit_known,
                emitted_ids=emitted_ids,
                skip_known_hit_ids=auto_unit_ids,
                known_hits=known_hits,
                known_hits_seen=known_hits_seen,
                excluded=tail_excluded,
                out_cards=foundation_cards,
                virtual_used=virtual_used,
                max_bytes=max_bytes,
            )

            cards: list[NavigationCard] = []
            virtual_used = _admit_cards_into_window(
                chain(matched_hits, unknown_hits),
                snap=snap,
                accel=accel,
                cond_extra_memo=cond_extra_memo,
                intent=req.intent,
                known_cards=session_cards,
                explicit_known=explicit_known,
                emitted_ids=emitted_ids,
                skip_known_hit_ids=auto_unit_ids,
                known_hits=known_hits,
                known_hits_seen=known_hits_seen,
                excluded=tail_excluded,
                out_cards=cards,
                virtual_used=virtual_used,
                max_bytes=max_bytes,
            )

            reference_cards: list[NavigationCard] = []
            if ref_slice:
                _admit_cards_into_window(
                    ref_slice,
                    snap=snap,
                    accel=accel,
                    cond_extra_memo=cond_extra_memo,
                    intent="reference",
                    known_cards=session_cards,
                    explicit_known=explicit_known,
                    emitted_ids=emitted_ids,
                    skip_known_hit_ids=auto_unit_ids,
                    known_hits=known_hits,
                    known_hits_seen=known_hits_seen,
                    excluded=tail_excluded,
                    out_cards=reference_cards,
                    virtual_used=virtual_used,
                    max_bytes=max_bytes,
                )

            resp = assemble_query_response(
                intent=req.intent,
                mode=req.mode,
                navigation_only=(len(auto_units) == 0),
                cards=cards,
                foundation_cards=foundation_cards,
                reference_cards=reference_cards,
                units=auto_units,
                stripped_l3_ids=stripped_l3_ids,
                conditional_avoid=conditional_avoid,
                known_ref_hits=known_hits,
                pre_excluded=tail_excluded,
                token_budget=budget,
                snapshot_digest=snap.snapshot_digest,
            )
            if req.navigation_only is None:
                resp = replace(resp, navigation_only=(len(resp.units) == 0))
            if len(snap.units) == 0:
                resp = replace(
                    resp,
                    warnings=(*resp.warnings, CORPORA_EMPTY_WARNING),
                    remediation=CORPORA_EMPTY_REMEDIATION,
                )
            if self._session_dedup is not None:
                self._session_dedup.record(
                    snap.snapshot_digest,
                    units=resp.units,
                    cards=(*resp.foundation_cards, *resp.cards, *resp.reference_cards),
                )
            return resp

        # navigation_only=False: single deduplicated units[] array (zero mirror copies)
        loaded_units: list[UnitBodyView] = []
        pre_excluded: list[str] = []
        seen_unit_ids: set[str] = set()
        virtual_used_bytes = base_skeleton_bytes

        def _try_load_unit(
            doc_idx: int,
            route: UnitRoute,
            eff_app: ApplicabilityResult,
            has_stale: bool,
        ) -> None:
            nonlocal virtual_used_bytes
            unit = snap.units[doc_idx]
            if unit.unit_id in seen_unit_ids:
                return
            seen_unit_ids.add(unit.unit_id)
            key = (unit.unit_id, unit.revision)

            if key in known_bodies:
                u_bytes = session_bodies.get(key)
                if u_bytes is None:
                    u_bytes = _estimate_indexed_unit_bytes(unit, eff_app)
                if unit.tier == "L1" or virtual_used_bytes + u_bytes <= max_bytes:
                    _record_known_hit(known_hits, known_hits_seen, unit.ref)
                    virtual_used_bytes += u_bytes
                elif key in explicit_known:
                    _record_known_hit(known_hits, known_hits_seen, unit.ref)
                elif len(pre_excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
                    pre_excluded.append(unit.ref)
                return

            # Always read L1 units in full; for non-L1 skip disk read if guaranteed over budget
            if unit.tier != "L1":
                min_possible = _UNIT_META_OVERHEAD_BYTES + max(0, (unit.body_tokens - 1) * 4)
                if virtual_used_bytes + min_possible > max_bytes:
                    if len(pre_excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
                        pre_excluded.append(unit.ref)
                    return

            body = self._manager.read_unit_body(snap, unit)
            view = _make_body_view(
                unit,
                body=body,
                route="reference_only" if req.intent == "reference" else route,
                applicability=eff_app,
                has_stale=has_stale,
                intent=req.intent,
            )
            u_bytes = estimate_unit_bytes(view)
            if unit.tier != "L1" and virtual_used_bytes + u_bytes > max_bytes:
                if len(pre_excluded) < MAX_BUDGET_EXCLUDED_ITEMS:
                    pre_excluded.append(unit.ref)
                return
            loaded_units.append(view)
            virtual_used_bytes += u_bytes

        # Admit L1 units first (budget.py Tier 2 never-truncate guarantee), then non-L1 (Tier 3).
        unit_candidates: list[tuple[int, UnitRoute, ApplicabilityResult, bool]] = []
        for doc_idx in common_indices:
            eff_app, has_stale = verdict_memo[doc_idx]
            unit_candidates.append((doc_idx, "foundation_baseline", eff_app, has_stale))
        for doc_idx in promoted_indices:
            eff_app, has_stale = verdict_memo[doc_idx]
            unit_candidates.append((doc_idx, "promoted_l3_foundation", eff_app, has_stale))
        for doc_idx, _score, eff_app, has_stale in matched_hits:
            unit_candidates.append((doc_idx, "direct_hit", eff_app, has_stale))

        for doc_idx, route, eff_app, has_stale in unit_candidates:
            if snap.units[doc_idx].tier == "L1":
                _try_load_unit(doc_idx, route, eff_app, has_stale)
        for doc_idx, route, eff_app, has_stale in unit_candidates:
            if snap.units[doc_idx].tier != "L1":
                _try_load_unit(doc_idx, route, eff_app, has_stale)

        unknown_cards: list[NavigationCard] = []
        virtual_used_bytes = _admit_cards_into_window(
            unknown_hits,
            snap=snap,
            accel=accel,
            cond_extra_memo=cond_extra_memo,
            intent=req.intent,
            known_cards=session_cards,
            explicit_known=explicit_known,
            emitted_ids=seen_unit_ids,
            skip_known_hit_ids=set(),
            known_hits=known_hits,
            known_hits_seen=known_hits_seen,
            excluded=pre_excluded,
            out_cards=unknown_cards,
            virtual_used=virtual_used_bytes,
            max_bytes=max_bytes,
        )

        full_ref_cards: list[NavigationCard] = []
        if ref_slice:
            _admit_cards_into_window(
                ref_slice,
                snap=snap,
                accel=accel,
                cond_extra_memo=cond_extra_memo,
                intent="reference",
                known_cards=session_cards,
                explicit_known=explicit_known,
                emitted_ids=seen_unit_ids,
                skip_known_hit_ids=set(),
                known_hits=known_hits,
                known_hits_seen=known_hits_seen,
                excluded=pre_excluded,
                out_cards=full_ref_cards,
                virtual_used=virtual_used_bytes,
                max_bytes=max_bytes,
            )

        full_resp = assemble_query_response(
            intent=req.intent,
            mode=req.mode,
            navigation_only=False,
            cards=unknown_cards,
            foundation_cards=(),
            reference_cards=full_ref_cards,
            units=loaded_units,
            stripped_l3_ids=stripped_l3_ids,
            conditional_avoid=conditional_avoid,
            known_ref_hits=known_hits,
            pre_excluded=pre_excluded,
            token_budget=budget,
            snapshot_digest=snap.snapshot_digest,
        )
        if len(snap.units) == 0:
            full_resp = replace(
                full_resp,
                warnings=(*full_resp.warnings, CORPORA_EMPTY_WARNING),
                remediation=CORPORA_EMPTY_REMEDIATION,
            )
        if self._session_dedup is not None:
            self._session_dedup.record(
                snap.snapshot_digest,
                units=full_resp.units,
                cards=(*full_resp.foundation_cards, *full_resp.cards, *full_resp.reference_cards),
            )
        return full_resp

    def _try_adaptive_inline(
        self,
        snap: FrozenKnowledgeSnapshot,
        req: KbQueryRequest,
        *,
        budget: int,
        matched_hits: Sequence[tuple[int, float, ApplicabilityResult, bool]],
        unknown_hits: Sequence[tuple[int, float, ApplicabilityResult, bool]],
        known_bodies: frozenset[tuple[str, int]],
        session_bodies: Mapping[tuple[str, int], int],
        group_results: Mapping[str, ApplicabilityResult],
        verdict_memo: dict[int, tuple[ApplicabilityResult, bool]],
        known_hits: list[str],
        known_hits_seen: set[str],
    ) -> tuple[list[UnitBodyView], int]:
        """Expand an unambiguous L1/L2 top hit inline (navigation_only=None), returning (units, virtual_bytes)."""
        if req.navigation_only is not None or budget < 2048:
            return [], 0
        ranked = matched_hits if matched_hits else unknown_hits
        if not ranked:
            return [], 0
        top_idx, top_score, top_app, top_stale = ranked[0]
        top_unit = snap.units[top_idx]
        q_norm = req.query.strip().lower()
        is_unambiguous = (
            len(ranked) == 1
            or top_score >= 1.35 * ranked[1][1]
            or q_norm == top_unit.unit_id
            or (
                q_norm in top_unit.header_terms
                and q_norm not in snap.units[ranked[1][0]].header_terms
            )
        )
        if not (
            is_unambiguous
            and top_unit.tier in ("L1", "L2")
            and not top_stale
            and top_app.state != "mismatch"
        ):
            return [], 0

        top_key = (top_unit.unit_id, top_unit.revision)
        if top_key in known_bodies:
            _record_known_hit(known_hits, known_hits_seen, top_unit.ref)
            dedup_bytes = session_bodies.get(top_key)
            if dedup_bytes is None:
                dedup_bytes = _estimate_indexed_unit_bytes(top_unit, top_app)
            for aid in top_unit.closure:
                aid_idx = _required_unit_index(snap, aid)
                anc = snap.units[aid_idx]
                anc_key = (anc.unit_id, anc.revision)
                if anc.tier != "L1" or anc.status != "active" or anc_key not in known_bodies:
                    continue
                _record_known_hit(known_hits, known_hits_seen, anc.ref)
                anc_bytes = session_bodies.get(anc_key)
                if anc_bytes is None:
                    anc_app, _ = _compute_effective_verdict(
                        snap, aid_idx, group_results, verdict_memo
                    )
                    anc_bytes = _estimate_indexed_unit_bytes(anc, anc_app)
                dedup_bytes += anc_bytes
            return [], dedup_bytes

        l1_prereq_indices: list[int] = []
        prereq_tokens = 0
        dedup_prereq_bytes = 0
        for aid in top_unit.closure:
            aid_idx = _required_unit_index(snap, aid)
            anc = snap.units[aid_idx]
            if anc.tier != "L1" or anc.status != "active":
                continue
            anc_key = (anc.unit_id, anc.revision)
            if anc_key in known_bodies:
                _record_known_hit(known_hits, known_hits_seen, anc.ref)
                anc_bytes = session_bodies.get(anc_key)
                if anc_bytes is None:
                    anc_app, _ = _compute_effective_verdict(
                        snap, aid_idx, group_results, verdict_memo
                    )
                    anc_bytes = _estimate_indexed_unit_bytes(anc, anc_app)
                dedup_prereq_bytes += anc_bytes
                continue
            l1_prereq_indices.append(aid_idx)
            prereq_tokens += anc.body_tokens

        max_inline_tokens = min(int(budget * 0.40), 2400)
        if top_unit.body_tokens + prereq_tokens > max_inline_tokens:
            return [], dedup_prereq_bytes

        auto_units: list[UnitBodyView] = []
        virtual_bytes = dedup_prereq_bytes
        for aid_idx in l1_prereq_indices:
            anc = snap.units[aid_idx]
            anc_app, anc_stale = _compute_effective_verdict(
                snap, aid_idx, group_results, verdict_memo
            )
            anc_body = self._manager.read_unit_body(snap, anc)
            anc_route: UnitRoute = (
                "reference_only"
                if req.intent == "reference" or anc_app.state == "unknown"
                else "foundation_baseline"
            )
            anc_view = _make_body_view(
                anc,
                body=anc_body,
                route=anc_route,
                applicability=anc_app,
                has_stale=anc_stale,
                intent=req.intent,
            )
            auto_units.append(anc_view)
            virtual_bytes += estimate_unit_bytes(anc_view)

        top_body = self._manager.read_unit_body(snap, top_unit)
        top_route: UnitRoute = (
            "reference_only"
            if req.intent == "reference" or top_app.state == "unknown"
            else "direct_hit"
        )
        top_view = _make_body_view(
            top_unit,
            body=top_body,
            route=top_route,
            applicability=top_app,
            has_stale=top_stale,
            intent=req.intent,
        )
        auto_units.append(top_view)
        virtual_bytes += estimate_unit_bytes(top_view)
        return auto_units, virtual_bytes

    def _collect_applicable_commons(
        self,
        snap: FrozenKnowledgeSnapshot,
        *,
        norm_prefix: str | None,
        matched_hits: list[tuple[int, float, ApplicabilityResult, bool]],
        unknown_hits: list[tuple[int, float, ApplicabilityResult, bool]],
        reference_hits: list[tuple[int, float, ApplicabilityResult, bool]],
        group_results: Mapping[str, ApplicabilityResult],
        verdict_memo: dict[int, tuple[ApplicabilityResult, bool]],
    ) -> list[int]:
        raw_indices: list[int] = []
        seen: set[int] = set()

        def _add_chain(prefix: str) -> None:
            for idx in collect_common_chain(snap, prefix):
                if idx not in seen:
                    seen.add(idx)
                    raw_indices.append(idx)

        if norm_prefix is not None:
            _add_chain(norm_prefix)
        else:
            top_hits = (*matched_hits, *unknown_hits)[:_TOP_HITS_FOR_COMMON_CHAIN]
            if not top_hits:
                top_hits = tuple(reference_hits[:_TOP_HITS_FOR_COMMON_CHAIN])
            if top_hits:
                for doc_idx, _, _, _ in top_hits:
                    _add_chain(snap.units[doc_idx].node_path)
            else:
                _add_chain("")

        applicable: list[int] = []
        for idx in raw_indices:
            eff_app, has_stale = _compute_effective_verdict(
                snap, idx, group_results, verdict_memo
            )
            if eff_app.state == "matched" and not has_stale:
                applicable.append(idx)
        return applicable

    def kb_explain(self, req: KbExplainRequest) -> KbExplainResponse:
        """[Cohesive-Pipeline] Read full unit bodies and topological prerequisite closure by batch refs."""
        if not req.refs:
            raise ValueError("KbExplainRequest.refs must not be empty")
        if req.intent not in ("apply", "reference"):
            raise ValueError(f"Unsupported intent {req.intent!r}: expected 'apply' or 'reference'")

        budget = DEFAULT_EXPLAIN_TOKEN_BUDGET if req.token_budget is None else req.token_budget
        if isinstance(budget, bool) or not isinstance(budget, int) or not (
            1 <= budget <= MAX_EXPLAIN_TOKEN_BUDGET
        ):
            raise ValueError(
                f"token_budget must be an integer in 1..{MAX_EXPLAIN_TOKEN_BUDGET}, got {budget!r}"
            )

        snap = self._manager.current()
        explicit_known = parse_known_refs(req.known_refs, snapshot=snap)
        session_known = (
            self._session_dedup.delivered_for(snap.snapshot_digest)
            if self._session_dedup is not None
            else frozenset()
        )
        prereq_known = explicit_known | session_known
        observed = req.conditions if req.conditions is not None else {}
        group_results, verdict_memo, _ = self._get_verdict_caches(snap, observed)
        accel = self._get_snapshot_accel(snap)

        unresolved: list[Mapping[str, Any]] = []
        revision_mismatches: list[RevisionMismatch] = []
        relocated_refs: list[RelocatedRef] = []
        relocated_seen: set[tuple[str, str]] = set()
        resolved_target_indices: list[int] = []
        resolved_target_seen: set[int] = set()

        for raw_ref in req.refs:
            lookup_ref = redirect_legacy_ref(raw_ref)
            parsed = parse_ref(lookup_ref)
            if parsed is None:
                unresolved.append(
                    MappingProxyType(
                        {
                            "ref": raw_ref,
                            "error_code": "invalid_ref",
                            "reason": "Malformed unit reference or exceeds 180B path guard",
                        }
                    )
                )
                continue

            doc_idx, err_entry = _resolve_ref_in_snapshot(snap, raw_ref, parsed, accel)
            if doc_idx is None:
                assert err_entry is not None
                unresolved.append(err_entry)
                continue

            unit = snap.units[doc_idx]
            if parsed.revision is not None and parsed.revision != unit.revision:
                revision_mismatches.append(
                    RevisionMismatch(
                        requested_ref=raw_ref,
                        unit_id=unit.unit_id,
                        requested_revision=parsed.revision,
                        current_ref=unit.ref,
                        current_revision=unit.revision,
                        replaced_by=unit.replaced_by,
                    )
                )
                continue

            needs_reloc = (
                parsed.is_short_slug
                or lookup_ref != raw_ref
                or (parsed.requested_node_path is not None and parsed.requested_node_path != unit.node_path)
                or (req.intent == "reference" and parsed.revision is None)
            )
            if needs_reloc and raw_ref != unit.ref:
                rel_key = (raw_ref, unit.ref)
                if rel_key not in relocated_seen:
                    relocated_seen.add(rel_key)
                    relocated_refs.append(RelocatedRef(requested=raw_ref, canonical=unit.ref))

            if doc_idx not in resolved_target_seen:
                resolved_target_seen.add(doc_idx)
                resolved_target_indices.append(doc_idx)

        stale_map: dict[str, StaleAncestor] = {}
        admitted_targets: list[int] = []
        target_closures: dict[str, tuple[str, ...]] = {}
        ordered_req_ids: list[str] = []
        seen_req_ids: set[str] = set()
        all_targets_ready = True

        for target_idx in resolved_target_indices:
            target = snap.units[target_idx]
            chain = (*target.closure, target.unit_id)
            chain_has_stale = False
            for uid in chain:
                node_idx = _required_unit_index(snap, uid)
                node = snap.units[node_idx]
                if node.status == "deprecated":
                    chain_has_stale = True
                    if uid not in stale_map:
                        stale_map[uid] = StaleAncestor(
                            unit_id=node.unit_id,
                            revision=node.revision,
                            status=node.status,
                            replaced_by=node.replaced_by,
                        )

            eff_app, _ = _compute_effective_verdict(
                snap, target_idx, group_results, verdict_memo
            )

            # PR #140 safety: hard-block mismatch under intent='apply'; deliver unknown as reference_only (ready_to_apply=False)
            if req.intent == "apply" and eff_app.state == "mismatch":
                remediation = (
                    "Default intent='apply' enforces strict condition matching. "
                    "Align observed conditions with the unit's requirements to verify applicability, "
                    f"or retry with intent='reference' and pinned @REV (e.g. refs=['{target.ref}'], intent='reference') "
                    "when exploring or inspecting mismatched units."
                )
                input_repair = MappingProxyType(
                    {
                        "field": "intent",
                        "problem": f"Applicability state is {eff_app.state!r} under default intent='apply'",
                        "expected": (
                            "Matching conditions dict for intent='apply', or intent='reference' with explicit @REV"
                        ),
                        "suggestion": (
                            "Use intent='reference' with explicit @REV refs to read unit bodies unconditionally "
                            "when exploring or inspecting mismatched units, or pass matching conditions."
                        ),
                        "example": f"kb_explain(refs=['{target.ref}'], intent='reference')",
                    }
                )
                unresolved.append(
                    MappingProxyType(
                        {
                            "ref": target.ref,
                            "unit_id": target.unit_id,
                            "error_code": "conditions_not_matched",
                            "applicability_state": eff_app.state,
                            "missing_conditions": eff_app.missing_conditions,
                            "mismatched_conditions": mismatches_to_mapping(
                                eff_app.mismatched_conditions
                            ),
                            "reason": "; ".join(eff_app.reasons)
                            or f"Applicability state is {eff_app.state}",
                            "remediation": remediation,
                            "input_repair": input_repair,
                        }
                    )
                )
                all_targets_ready = False
                continue

            admitted_targets.append(target_idx)
            target_closures[target.unit_id] = target.closure
            all_targets_ready &= _ready_to_apply(target, eff_app, chain_has_stale, req.intent)
            for aid in target.closure:
                if aid not in seen_req_ids:
                    seen_req_ids.add(aid)
                    ordered_req_ids.append(aid)

        admitted_target_ids = {snap.units[idx].unit_id for idx in admitted_targets}
        known_hits: list[str] = []
        known_hits_seen: set[str] = set()

        requires_views: list[UnitBodyView] = []
        for aid in ordered_req_ids:
            if aid in admitted_target_ids:
                continue
            anc_idx = _required_unit_index(snap, aid)
            anc = snap.units[anc_idx]
            if (anc.unit_id, anc.revision) in prereq_known:
                _record_known_hit(known_hits, known_hits_seen, anc.ref)
                continue
            anc_app, anc_stale = _compute_effective_verdict(
                snap, anc_idx, group_results, verdict_memo
            )
            body = self._manager.read_unit_body(snap, anc)
            anc_route: UnitRoute = (
                "reference_only"
                if req.intent == "reference" or anc_app.state == "unknown"
                else "dependency_closure"
            )
            requires_views.append(
                _make_body_view(
                    anc,
                    body=body,
                    route=anc_route,
                    applicability=anc_app,
                    has_stale=anc_stale,
                    intent=req.intent,
                )
            )

        unit_views: list[UnitBodyView] = []
        for target_idx in admitted_targets:
            target = snap.units[target_idx]
            # Anti-compaction escape hatch: explicitly requested target refs check ONLY explicit_known!
            if (target.unit_id, target.revision) in explicit_known:
                _record_known_hit(known_hits, known_hits_seen, target.ref)
                continue
            eff_app, has_stale = verdict_memo[target_idx]
            body = self._manager.read_unit_body(snap, target)
            target_route: UnitRoute = (
                "reference_only"
                if req.intent == "reference" or eff_app.state == "unknown"
                else "direct_hit"
            )
            unit_views.append(
                _make_body_view(
                    target,
                    body=body,
                    route=target_route,
                    applicability=eff_app,
                    has_stale=has_stale,
                    intent=req.intent,
                )
            )

        top_ready = (
            req.intent == "apply"
            and len(admitted_targets) > 0
            and len(unresolved) == 0
            and len(revision_mismatches) == 0
            and len(stale_map) == 0
            and all_targets_ready
        )

        resp = assemble_explain_response(
            intent=req.intent,
            ready_to_apply=top_ready,
            requires=requires_views,
            units=unit_views,
            target_refs={snap.units[idx].unit_id: snap.units[idx].ref for idx in admitted_targets},
            unit_closures=target_closures,
            known_ref_hits=known_hits,
            relocated_refs=relocated_refs,
            stale_ancestors=tuple(stale_map.values()),
            revision_mismatches=revision_mismatches,
            unresolved=unresolved,
            token_budget=budget,
            snapshot_digest=snap.snapshot_digest,
        )
        if self._session_dedup is not None and (resp.requires or resp.units):
            self._session_dedup.record(snap.snapshot_digest, (*resp.requires, *resp.units))
        return resp


def create_read_engine(
    *,
    kb_root: Path | None = None,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    snapshots_dir: Path | None = None,
    snapshot: FrozenKnowledgeSnapshot | None = None,
    enable_session_dedup: bool = False,
) -> KnowledgeEngine:
    """Construct a pure read-only KnowledgeEngine from disk paths or an in-memory snapshot."""
    if snapshot is not None:
        return KnowledgeEngine(
            SnapshotManager.from_snapshot(snapshot),
            enable_session_dedup=enable_session_dedup,
        )
    return KnowledgeEngine(
        SnapshotManager(
            kb_root=kb_root,
            feeds_root=feeds_root,
            local_root=local_root,
            snapshots_dir=snapshots_dir,
        ),
        enable_session_dedup=enable_session_dedup,
    )
