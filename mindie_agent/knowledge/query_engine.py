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
import re
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.knowledge.api import (
    MAX_EXPLAIN_TOKEN_BUDGET,
    MAX_QUERY_TOKEN_BUDGET,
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
    assemble_explain_response,
    assemble_query_response,
    measure_response_tokens,
    unit_view_bytes,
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
    "SessionDelivery",
    "create_read_engine",
    "defer_session_delivery",
)

DEFAULT_QUERY_TOKEN_BUDGET: int = 8_000
DEFAULT_EXPLAIN_TOKEN_BUDGET: int = 16_000

_BM25_K1: float = 1.5
_BM25_B: float = 0.75
_ASCEND_TOPIC_TERMS = frozenset({"cann", "hccl"})
_ERROR_CODE = re.compile(
    r"(?:\berr(?:or)?(?:[ _-]?code)?\b|错误码|返回码|报错)\s*[:：=为]?\s*([0-9]{6})(?![0-9a-z_]|\.\d)",
    re.IGNORECASE,
)
_RUNTIME_CODE = re.compile(r"\b(?:ascend|cann|hccl)\s+([0-9]{6})(?![0-9a-z_]|\.\d)", re.IGNORECASE)
_FAULT_TERMS = frozenset({"errcode", "error", "exception", "fault", "retcode"})
_BASELINE_SCORE: float = 0.05
_MAX_REFERENCE_CARDS: int = 5
_TOP_HITS_FOR_COMMON_CHAIN: int = 5

_TIER_RANK: Mapping[str, int] = MappingProxyType({"L1": 1, "L2": 2, "L3": 3, "L4": 4})
_CardKey = tuple[str, int, ApplicabilityState, bool]

_EMPTY_MISMATCH_MAP: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
_VERDICT_CACHE_MAX_ENTRIES: int = 64
_ENVELOPE_OVERHEAD_BYTES: int = 440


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
    bm25_doc_norm: list[float] = []
    tier_rank: list[int] = []
    unit_ids: list[str] = []
    is_l4: list[bool] = []
    h_map: dict[str, list[int]] = {}
    p_map: dict[str, list[int]] = {}

    for idx, unit in enumerate(snapshot.units):
        ref = unit.ref
        refs.append(ref)
        bm25_doc_norm.append(_BM25_K1 * (one_minus_b + unit.doc_len * inv_avgdl))
        tier_rank.append(_TIER_RANK[unit.tier])
        unit_ids.append(unit.unit_id)
        is_l4.append(unit.tier == "L4")
        # Keep array indices aligned, but match the active-only inverted index.
        if unit.status != "active":
            continue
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
    """Score relevance before evaluating applicability or expanding prerequisites."""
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
    # Six-digit context lengths, token budgets and decimal fragments also occur in
    # the index. Accept runtime shorthand only for codes indexed by fault headers.
    codes = {code for code in _ERROR_CODE.findall(query) if code in inverted and code in q_weights}
    for code in _RUNTIME_CODE.findall(query):
        if code in q_weights and any(
            not _FAULT_TERMS.isdisjoint(snapshot.units[idx].header_terms)
            for idx in header_postings.get(code, ())
        ):
            codes.add(code)
    literals = {term for term, weight in q_weights.items() if weight == 1.0 and term in inverted}
    has_topic = any(not word.isdecimal() for word in literals)
    for term, weight in sorted(q_weights.items()):
        postings = inverted.get(term)
        if not postings:
            continue
        try:
            idf = idf_map[term]
        except KeyError as exc:
            raise IndexIntegrityError(f"Missing IDF for indexed term {term!r}") from exc
        headers = set(header_postings.get(term, ()))
        paths = set(path_postings.get(term, ()))
        numeric_code = term in codes or (
            len(term) == 6 and term.isdecimal() and weight == 1.0 and bool(headers)
            and (cand_lookup is None or not headers.isdisjoint(cand_lookup))
        )
        require_context = numeric_code and term not in codes and has_topic
        identifier = len(term) > 3 and term.isascii() and any(char.isdigit() for char in term) and any(char.isalpha() for char in term)
        specificity = 5.0 if numeric_code else 3.0 if identifier and weight == 1.0 else 1.0
        w_idf = weight * idf * specificity
        for doc_idx, tf in postings:
            if cand_lookup is not None and doc_idx not in cand_lookup:
                continue
            match_idf = w_idf
            if require_context:
                # Another unit's header cannot establish the relevance of a bare
                # number. Keep the boost for a local header hit or a full match.
                unit = snapshot.units[doc_idx]
                if literals.isdisjoint(unit.header_terms) and not literals <= unit.term_freqs.keys():
                    match_idf = weight * idf
            field_weight = 1.65 if doc_idx in headers else 1.15 if doc_idx in paths else 1.0
            raw_scores[doc_idx] = (
                raw_get(doc_idx, 0.0)
                + match_idf * field_weight * (tf * k1_plus_1) / (tf + doc_norms[doc_idx])
            )

    if not raw_scores:
        return []

    code_docs = {doc_idx for term in codes for doc_idx, _ in inverted[term]}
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
        if code_docs and doc_idx not in code_docs:
            continue
        if topic_terms and snapshot.units[doc_idx].node_path.split("/")[0] == "agent-engineering":
            if doc_idx not in topic_docs:
                continue
            score *= 0.5
        if is_l4[doc_idx]:
            score *= l4_mult
        append_tuple((-score, tier_ranks[doc_idx], unit_ids[doc_idx], doc_idx))

    scored_tuples.sort()
    return [(doc_idx, -neg_score) for neg_score, _, _, doc_idx in scored_tuples]


def _adaptive_target(
    snap: FrozenKnowledgeSnapshot,
    query: str,
    ranked: Sequence[tuple[int, float, ApplicabilityResult, bool]],
) -> IndexedUnit | None:
    if not ranked:
        return None
    top_idx, score, _, stale = ranked[0]
    target = snap.units[top_idx]
    if stale or target.tier not in ("L1", "L2"):
        return None
    normalized = query.strip().lower()
    if (
        len(ranked) == 1
        or score >= 1.35 * ranked[1][1]
        or normalized == target.unit_id
        or (normalized in target.header_terms and normalized not in snap.units[ranked[1][0]].header_terms)
    ):
        return target
    return None


def _record_known_hit(hits: list[str], seen: set[str], ref: str) -> None:
    if ref not in seen:
        seen.add(ref)
        hits.append(ref)


def _suppress_session_deliveries(
    response: KbQueryResponse,
    known_bodies: frozenset[tuple[str, int]],
    known_cards: frozenset[_CardKey],
    explicit_known: frozenset[tuple[str, int]],
    *,
    adaptive: bool,
) -> KbQueryResponse:
    """Deduplicate within the same ranked budget window on repeated session requests."""
    if not known_bodies and not known_cards and not explicit_known:
        return response
    hits = list(response.known_ref_hits)
    seen = set(hits)

    def new_cards(cards: tuple[NavigationCard, ...]) -> tuple[NavigationCard, ...]:
        remaining = []
        for card in cards:
            key = (card.unit_id, card.revision, card.applicability_state, card.ready_to_apply)
            if key in known_cards or (card.unit_id, card.revision) in explicit_known:
                _record_known_hit(hits, seen, card.ref)
            else:
                remaining.append(card)
        return tuple(remaining)

    units = []
    for unit in response.units:
        if (unit.unit_id, unit.revision) in known_bodies or (unit.unit_id, unit.revision) in explicit_known:
            _record_known_hit(hits, seen, unit.ref)
        else:
            units.append(unit)
    response = replace(
        response,
        navigation_only=response.navigation_only or (adaptive and not units),
        cards=new_cards(response.cards),
        foundation_cards=new_cards(response.foundation_cards),
        reference_cards=new_cards(response.reference_cards),
        units=tuple(units),
        known_ref_hits=tuple(hits),
    )
    return replace(response, usage=replace(response.usage, estimated_tokens=measure_response_tokens(response)))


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
        self._bodies: OrderedDict[tuple[str, str, int], None] = OrderedDict()
        self._cards: OrderedDict[tuple[str, _CardKey], None] = OrderedDict()
        self._max_entries = max(1, max_entries)
        self._cache_digest: str | None = None
        self._cache_bodies: frozenset[tuple[str, int]] = frozenset()
        self._cache_cards: frozenset[_CardKey] = frozenset()

    def _snapshot_views_locked(
        self, snapshot_digest: str
    ) -> tuple[frozenset[tuple[str, int]], frozenset[_CardKey]]:
        if self._cache_digest == snapshot_digest:
            return self._cache_bodies, self._cache_cards
        bodies = frozenset((uid, rev) for digest, uid, rev in self._bodies if digest == snapshot_digest)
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
            return bodies

    def delivered_state_for(
        self, snapshot_digest: str
    ) -> tuple[frozenset[tuple[str, int]], frozenset[_CardKey]]:
        """Return delivered body and card keys for snapshot_digest."""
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
        pending = _DEFERRED.get()
        if pending is not None:
            pending.append(SessionDelivery(self, snapshot_digest, tuple(units), tuple(cards)))
            return
        with self._lock:
            changed = False
            for unit in units:
                key = (snapshot_digest, unit.unit_id, unit.revision)
                if key not in self._bodies:
                    changed = True
                self._bodies[key] = None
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


@dataclass(frozen=True, slots=True)
class SessionDelivery:
    """One snapshot projection awaiting the client's final inline selection."""

    tracker: _SessionDedupTracker
    snapshot_digest: str
    units: tuple[UnitBodyView, ...]
    cards: tuple[NavigationCard, ...]

    def confirm(self, *, bodies: frozenset[str], cards: frozenset[str]) -> None:
        """Record only fully visible bodies and independently delivered card revisions."""
        self.tracker.record(
            self.snapshot_digest,
            units=tuple(unit for unit in self.units if unit.ref in bodies),
            cards=tuple(card for card in self.cards if card.ref in cards),
        )


_DEFERRED: ContextVar[list[SessionDelivery] | None] = ContextVar("kb_session_delivery", default=None)


@contextmanager
def defer_session_delivery() -> Iterator[list[SessionDelivery]]:
    """Defer deduplication until a transport has finished selecting the inline result.

    Direct SDK callers receive their entire response and retain eager deduplication.
    Concurrent tool calls each have their own pending projection.
    """
    pending: list[SessionDelivery] = []
    token = _DEFERRED.set(pending)
    try:
        yield pending
    finally:
        _DEFERRED.reset(token)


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
            tuple[_LazyConditionGroupCache, dict[int, tuple[ApplicabilityResult, bool]]],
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
    ]:
        cache_key = (snap.snapshot_digest, _observed_cache_key(observed))
        with self._verdict_lock:
            hit = self._verdict_cache.get(cache_key)
            if hit is not None:
                self._verdict_cache.move_to_end(cache_key)
                return hit
            entry = (_LazyConditionGroupCache(snap.condition_groups, observed), {})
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
            session_bodies, session_cards = frozenset(), frozenset()
        observed = req.conditions if req.conditions is not None else {}

        group_results, verdict_memo = self._get_verdict_caches(snap, observed)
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

        foundation = tuple(dict.fromkeys(chain(common_indices, promoted_indices)))
        foundation_set = set(foundation)
        ranked_hits = sorted(
            (hit for hit in chain(matched_hits, unknown_hits) if hit[0] not in foundation_set),
            key=lambda hit: -hit[1],
        )
        ref_slice = reference_hits[:_MAX_REFERENCE_CARDS]
        matched_refs = tuple(accel.refs[hit[0]] for hit in chain(ranked_hits, ref_slice))
        if not matched_refs:
            matched_refs = tuple(accel.refs[hit[0]] for hit in chain(matched_hits, unknown_hits))
        known_hits: list[str] = []
        known_hits_seen: set[str] = set()
        max_bytes = budget * 4
        virtual_used = _ENVELOPE_OVERHEAD_BYTES
        body_views: dict[str, UnitBodyView] = {}
        closures: dict[str, tuple[str, ...]] = {}
        full = req.navigation_only is False
        omitted_bodies = False

        if req.navigation_only is None and budget >= 2048:
            top = _adaptive_target(snap, req.query, ranked_hits)
            if top is not None:
                inline = self._load_query_closure(
                    snap, top, req.intent, group_results, verdict_memo, explicit_known, body_views,
                    min(int(budget * 0.40), 2400) * 4,
                )
                if inline is not None:
                    views, cost = inline
                    virtual_used += cost
                    closures[top.ref] = tuple(view.ref for view in views)
                    body_views.update((view.ref, view) for view in views)

        def make_cards(
            hits: Iterable[tuple[int, float, ApplicabilityResult, bool]],
            intent: QueryIntent,
            *,
            route: UnitRoute = "direct_hit",
            bodies: bool = full,
        ) -> list[NavigationCard]:
            nonlocal virtual_used, omitted_bodies
            cards: list[NavigationCard] = []
            for idx, score, applicability, stale in hits:
                unit = snap.units[idx]
                wants_body = bodies and applicability.state == "matched"
                if wants_body:
                    closure = self._load_query_closure(
                        snap, unit, req.intent, group_results, verdict_memo, explicit_known,
                        body_views, max_bytes - virtual_used, route=route,
                    )
                    if closure is not None:
                        views, cost = closure
                        virtual_used += cost
                        closures[unit.ref] = tuple(view.ref for view in views)
                        body_views.update((view.ref, view) for view in views)
                        for ancestor in unit.closure:
                            dependency = snap.units[_required_unit_index(snap, ancestor)]
                            if (dependency.unit_id, dependency.revision) in explicit_known:
                                _record_known_hit(known_hits, known_hits_seen, dependency.ref)
                    else:
                        omitted_bodies = True
                cards.append(_make_card(
                    unit, score=score, applicability=applicability, has_stale=stale, intent=intent
                ))
            return cards

        cards = make_cards(ranked_hits, req.intent)
        refs = make_cards(ref_slice, "reference")
        foundation_cards = make_cards(
            ((idx, _BASELINE_SCORE, *verdict_memo[idx]) for idx in promoted_indices),
            req.intent,
            route="promoted_l3_foundation",
        )
        promoted = set(promoted_indices)
        foundation_cards.extend(make_cards(
            ((idx, _BASELINE_SCORE, *verdict_memo[idx]) for idx in common_indices if idx not in promoted),
            req.intent,
            route="foundation_baseline",
        ))
        warnings: tuple[str, ...] = ()
        remediation = None
        if full and (unknown_hits or ref_slice or omitted_bodies):
            warnings = ("bodies_withheld",)
            remediation = (
                "Bodies require matching conditions and a complete closure within the token budget. "
                "See each card's missing conditions or use kb explain REF --intent reference."
            )
        if not snap.units:
            warnings = (CORPORA_EMPTY_WARNING,)
            remediation = CORPORA_EMPTY_REMEDIATION

        resp = assemble_query_response(
            intent=req.intent,
            mode=req.mode,
            navigation_only=not full,
            cards=cards,
            foundation_cards=foundation_cards,
            reference_cards=refs,
            units=tuple(body_views.values()),
            unit_closures=closures,
            stripped_l3_ids=stripped_l3_ids,
            conditional_avoid=conditional_avoid,
            known_ref_hits=known_hits,
            matched_refs=matched_refs,
            token_budget=budget,
            snapshot_digest=snap.snapshot_digest,
            warnings=warnings,
            remediation=remediation,
        )
        resp = _suppress_session_deliveries(
            resp, session_bodies, session_cards, explicit_known, adaptive=req.navigation_only is None
        )
        if self._session_dedup is not None:
            self._session_dedup.record(
                snap.snapshot_digest,
                units=resp.units,
                cards=(*resp.foundation_cards, *resp.cards, *resp.reference_cards),
            )
        return resp

    def _load_query_closure(
        self,
        snap: FrozenKnowledgeSnapshot,
        target: IndexedUnit,
        intent: QueryIntent,
        groups: Mapping[str, ApplicabilityResult],
        verdicts: dict[int, tuple[ApplicabilityResult, bool]],
        known: frozenset[tuple[str, int]],
        cached: Mapping[str, UnitBodyView],
        bytes_available: int,
        *,
        route: UnitRoute = "direct_hit",
    ) -> tuple[tuple[UnitBodyView, ...], int] | None:
        units = [
            snap.units[_required_unit_index(snap, uid)]
            for uid in (*target.closure, target.unit_id)
        ]
        pending = [
            unit for unit in units
            if unit is target or (unit.unit_id, unit.revision) not in known
        ]
        unloaded = [unit for unit in pending if unit.ref not in cached]
        if sum(max(0, (unit.body_tokens - 1) * 4) for unit in unloaded) > bytes_available:
            return None
        views = {}
        cost = 0
        for unit in unloaded:
            idx = _required_unit_index(snap, unit.unit_id)
            applicability, stale = _compute_effective_verdict(snap, idx, groups, verdicts)
            view = _make_body_view(
                unit,
                body=self._manager.read_unit_body(snap, unit),
                route=(
                    "reference_only" if intent == "reference" or applicability.state == "unknown"
                    else route if unit is target
                    else "dependency_closure"
                ),
                applicability=applicability,
                has_stale=stale,
                intent=intent,
            )
            cost += unit_view_bytes(view) + 1
            if cost > bytes_available:
                return None
            views[unit.ref] = view
        return tuple(cached[unit.ref] if unit.ref in cached else views[unit.ref] for unit in pending), cost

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
            top_hits = sorted(chain(matched_hits, unknown_hits), key=lambda hit: -hit[1])[:_TOP_HITS_FOR_COMMON_CHAIN]
            if not top_hits:
                top_hits = tuple(reference_hits[:_TOP_HITS_FOR_COMMON_CHAIN])
            if top_hits:
                for doc_idx, _, _, _ in top_hits:
                    _add_chain(snap.units[doc_idx].node_path)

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
        group_results, verdict_memo = self._get_verdict_caches(snap, observed)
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
        if self._session_dedup is not None:
            if resp.requires or resp.units:
                self._session_dedup.record(snap.snapshot_digest, (*resp.requires, *resp.units))
            elif _DEFERRED.get() is not None and not resp.budget_met and len(req.refs) == 1:
                # The transport may deliver whole prerequisites first. They
                # remain pending until it confirms the actual inline bodies.
                self._session_dedup.record(snap.snapshot_digest, requires_views)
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
