# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Assembly-time token budget accounting for knowledge responses.

[Invariants]
- Uses deterministic O(1) UTF-8 byte arithmetic: tokens = ceil(utf8_bytes / 4).
- Never truncates an already-loaded L1 unit body (or any admitted unit body).
- Query retains loaded L1 units and reports their minimum cost. Explain bounds compact JSON
  bytes and reports the minimum cost of one complete closure.
- Enforces dependency closure atomicity in kb_explain: a child unit is admitted only if it and
  all its unloaded prerequisite ancestors fit together inside remaining budget.
- Zero sqlite3 or state_store imports; pure CPU arithmetic.
[Timeouts & Locks] None.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from mindie_agent.core.cli_kit import to_json_compatible
from mindie_agent.knowledge.api import (
    ConditionalAvoidEntry,
    KbExplainResponse,
    KbQueryResponse,
    NavigationCard,
    QueryIntent,
    QueryMode,
    RelocatedRef,
    RevisionMismatch,
    StaleAncestor,
    UnitBodyView,
    UsageStats,
)

__all__ = (
    "MAX_BUDGET_EXCLUDED_ITEMS",
    "assemble_explain_response",
    "assemble_query_response",
    "estimate_avoid_bytes",
    "estimate_card_base_bytes",
    "estimate_card_bytes",
    "estimate_card_condition_bytes",
    "estimate_tokens_from_bytes",
    "estimate_unit_bytes",
)

_ENVELOPE_OVERHEAD_BYTES: int = 440
_CARD_META_OVERHEAD_BYTES: int = 365
_UNIT_META_OVERHEAD_BYTES: int = 420
_AVOID_META_OVERHEAD_BYTES: int = 190
_REF_ENTRY_OVERHEAD_BYTES: int = 16
MAX_BUDGET_EXCLUDED_ITEMS: int = 10
_BUDGET_EXCLUDED_SHARE: float = 0.10


def estimate_tokens_from_bytes(utf8_bytes: int) -> int:
    """Compute ceil(utf8_bytes / 4) without JSON serialization overhead."""
    if utf8_bytes <= 0:
        return 0
    return (utf8_bytes + 3) // 4


def _utf8_len(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8"))


def estimate_card_base_bytes(
    ref: str,
    title: str,
    summary: str,
    *,
    unit_id: str = "",
    node_path: str = "",
) -> int:
    """O(1) calibrated byte estimate for the immutable fields of a NavigationCard (PERF-005)."""
    ref_b = _utf8_len(ref)
    id_path_b = (_utf8_len(unit_id) + _utf8_len(node_path)) if (unit_id or node_path) else ref_b
    raw = _CARD_META_OVERHEAD_BYTES + ref_b + id_path_b + _utf8_len(title) + _utf8_len(summary)
    return int(raw * 1.05) + 4


def estimate_card_condition_bytes(
    missing_conditions: Sequence[str],
    mismatched_keys: Sequence[str] | Mapping[str, Any] | set[str] | frozenset[str],
) -> int:
    """O(1) byte estimate for condition annotations attached to a NavigationCard."""
    extra = 0
    for key in missing_conditions:
        extra += _utf8_len(key) + 4
    for key in mismatched_keys:
        extra += _utf8_len(key) + 96
    return extra


def estimate_unit_bytes(unit: UnitBodyView) -> int:
    """O(1) calibrated byte estimate for a full UnitBodyView."""
    cond_b = sum(_utf8_len(str(k)) + _utf8_len(str(v)) + 8 for k, v in unit.conditions.items())
    prov_b = sum(_utf8_len(str(k)) + _utf8_len(str(v)) + 8 for k, v in unit.provenance.items())
    inh_b = sum(_utf8_len(uid) + 4 for uid in unit.inherits_from)
    miss_b = sum(_utf8_len(k) + 4 for k in unit.missing_conditions)
    mm_b = len(unit.mismatched_conditions) * 96
    raw = (
        _UNIT_META_OVERHEAD_BYTES
        + _utf8_len(unit.ref)
        + _utf8_len(unit.unit_id)
        + _utf8_len(unit.node_path)
        + _utf8_len(unit.title)
        + _utf8_len(unit.body)
        + cond_b
        + prov_b
        + inh_b
        + miss_b
        + mm_b
    )
    return int(raw * 1.05) + 8


def estimate_card_bytes(card: NavigationCard) -> int:
    """O(1) calibrated byte estimate for a lightweight NavigationCard."""
    extra = estimate_card_condition_bytes(card.missing_conditions, card.mismatched_conditions)
    return (
        estimate_card_base_bytes(
            card.ref,
            card.title,
            card.summary,
            unit_id=card.unit_id,
            node_path=card.node_path,
        )
        + extra
    )


def estimate_avoid_bytes(entry: ConditionalAvoidEntry) -> int:
    """O(1) byte estimate for a ConditionalAvoidEntry."""
    return (
        _AVOID_META_OVERHEAD_BYTES
        + _utf8_len(entry.scope_digest)
        + _utf8_len(entry.summary)
        + _utf8_len(entry.reason)
        + _utf8_len(entry.recorded_at)
    )


def _estimate_query_skeleton_bytes(
    known_ref_hits: Sequence[str],
    stripped_l3_ids: Sequence[str],
) -> int:
    total = _ENVELOPE_OVERHEAD_BYTES
    for ref in known_ref_hits:
        total += _REF_ENTRY_OVERHEAD_BYTES + _utf8_len(ref)
    for uid in stripped_l3_ids:
        total += _REF_ENTRY_OVERHEAD_BYTES + _utf8_len(uid)
    return total


def _record_excluded(excluded: list[str], seen: set[str], ref: str) -> None:
    if ref not in seen:
        seen.add(ref)
        excluded.append(ref)


def _cap_and_charge_excluded(
    candidates: Sequence[str],
    *,
    max_bytes: int,
    used_bytes: int,
    enforce_total_budget: bool,
) -> tuple[tuple[str, ...], int]:
    """Cap budget_excluded to <=10 refs within <=10% of max_bytes and charge against used_bytes."""
    if not candidates:
        return (), used_bytes
    share_cap = int(max_bytes * _BUDGET_EXCLUDED_SHARE)
    kept: list[str] = []
    excl_json_bytes = 2  # "[]"
    cur_used = used_bytes
    for ref in candidates:
        if len(kept) >= MAX_BUDGET_EXCLUDED_ITEMS:
            break
        # Cost inside JSON array: '"<ref>"' plus ',' if not first item
        entry_delta = _utf8_len(ref) + 2 + (1 if kept else 0)
        next_excl_bytes = excl_json_bytes + entry_delta
        if enforce_total_budget:
            if next_excl_bytes > share_cap:
                break
            if cur_used + entry_delta > max_bytes:
                break
        else:
            # When budget_met=False (minimum_bytes > max_bytes), still cap <=10 and keep >=1 ref
            if kept and next_excl_bytes > share_cap:
                break
        kept.append(ref)
        excl_json_bytes = next_excl_bytes
        cur_used += entry_delta
    return tuple(kept), cur_used


def assemble_query_response(
    *,
    intent: QueryIntent,
    mode: QueryMode,
    navigation_only: bool,
    cards: Sequence[NavigationCard],
    foundation_cards: Sequence[NavigationCard],
    reference_cards: Sequence[NavigationCard],
    units: Sequence[UnitBodyView],
    stripped_l3_ids: Sequence[str],
    conditional_avoid: Sequence[ConditionalAvoidEntry],
    known_ref_hits: Sequence[str],
    pre_excluded: Sequence[str] = (),
    token_budget: int,
    snapshot_digest: str,
) -> KbQueryResponse:
    """Assemble KbQueryResponse in one O(N) pass, strictly bounding total bytes and budget_excluded."""
    max_bytes = max(1, token_budget) * 4
    used_bytes = _estimate_query_skeleton_bytes(known_ref_hits, stripped_l3_ids)

    excluded: list[str] = []
    excluded_seen: set[str] = set()
    for ref in pre_excluded:
        _record_excluded(excluded, excluded_seen, ref)

    # Tier 2: Never-truncate required L1 units already loaded into units[]
    l1_units: list[UnitBodyView] = []
    other_units: list[UnitBodyView] = []
    for unit in units:
        if unit.tier == "L1":
            l1_units.append(unit)
            used_bytes += estimate_unit_bytes(unit)
        else:
            other_units.append(unit)

    minimum_bytes = used_bytes
    minimum_tokens = estimate_tokens_from_bytes(minimum_bytes)

    if minimum_bytes > max_bytes:
        for unit in other_units:
            _record_excluded(excluded, excluded_seen, unit.ref)
        for card in foundation_cards:
            _record_excluded(excluded, excluded_seen, card.ref)
        for card in cards:
            _record_excluded(excluded, excluded_seen, card.ref)
        for card in reference_cards:
            _record_excluded(excluded, excluded_seen, card.ref)
        capped_excl, _ = _cap_and_charge_excluded(
            excluded, max_bytes=max_bytes, used_bytes=used_bytes, enforce_total_budget=False
        )
        return KbQueryResponse(
            intent=intent,
            mode=mode,
            navigation_only=navigation_only,
            cards=(),
            foundation_cards=(),
            reference_cards=(),
            units=tuple(l1_units),
            stripped_l3_ids=tuple(stripped_l3_ids),
            conditional_avoid=(),
            known_ref_hits=tuple(known_ref_hits),
            budget_excluded=capped_excl,
            budget_met=False,
            minimum_tokens=minimum_tokens,
            usage=UsageStats(estimated_tokens=minimum_tokens, snapshot_digest=snapshot_digest),
        )

    # Tier 3: Non-L1 full units (whole-unit admission, zero truncation)
    kept_units: list[UnitBodyView] = list(l1_units)
    for unit in other_units:
        item_bytes = estimate_unit_bytes(unit)
        if used_bytes + item_bytes <= max_bytes:
            kept_units.append(unit)
            used_bytes += item_bytes
        else:
            _record_excluded(excluded, excluded_seen, unit.ref)

    # Tier 4: foundation_cards -> cards
    kept_foundation_cards: list[NavigationCard] = []
    for card in foundation_cards:
        item_bytes = estimate_card_bytes(card)
        if used_bytes + item_bytes <= max_bytes:
            kept_foundation_cards.append(card)
            used_bytes += item_bytes
        else:
            _record_excluded(excluded, excluded_seen, card.ref)

    kept_cards: list[NavigationCard] = []
    for card in cards:
        item_bytes = estimate_card_bytes(card)
        if used_bytes + item_bytes <= max_bytes:
            kept_cards.append(card)
            used_bytes += item_bytes
        else:
            _record_excluded(excluded, excluded_seen, card.ref)

    # Tier 5: conditional_avoid
    kept_avoid: list[ConditionalAvoidEntry] = []
    for entry in conditional_avoid:
        item_bytes = estimate_avoid_bytes(entry)
        if used_bytes + item_bytes <= max_bytes:
            kept_avoid.append(entry)
            used_bytes += item_bytes

    # Tier 6: reference_cards
    kept_reference_cards: list[NavigationCard] = []
    for card in reference_cards:
        item_bytes = estimate_card_bytes(card)
        if used_bytes + item_bytes <= max_bytes:
            kept_reference_cards.append(card)
            used_bytes += item_bytes
        else:
            _record_excluded(excluded, excluded_seen, card.ref)

    capped_excl, used_bytes = _cap_and_charge_excluded(
        excluded, max_bytes=max_bytes, used_bytes=used_bytes, enforce_total_budget=True
    )

    return KbQueryResponse(
        intent=intent,
        mode=mode,
        navigation_only=navigation_only,
        cards=tuple(kept_cards),
        foundation_cards=tuple(kept_foundation_cards),
        reference_cards=tuple(kept_reference_cards),
        units=tuple(kept_units),
        stripped_l3_ids=tuple(stripped_l3_ids),
        conditional_avoid=tuple(kept_avoid),
        known_ref_hits=tuple(known_ref_hits),
        budget_excluded=capped_excl,
        budget_met=True,
        minimum_tokens=minimum_tokens,
        usage=UsageStats(
            estimated_tokens=estimate_tokens_from_bytes(used_bytes),
            snapshot_digest=snapshot_digest,
        ),
    )


def _json_bytes(value: Any) -> int:
    return _utf8_len(json.dumps(to_json_compatible(value), ensure_ascii=False, separators=(",", ":")))


def _explain_tokens(content_bytes: int, minimum_tokens: int | None = None) -> int:
    """Count the two token fields as well as the rest of the compact payload."""
    tokens = 0
    while True:
        minimum = tokens if minimum_tokens is None else minimum_tokens
        total = estimate_tokens_from_bytes(content_bytes + len(str(minimum)) + len(str(tokens)))
        if total == tokens:
            return total
        tokens = total


def assemble_explain_response(
    *,
    intent: QueryIntent,
    ready_to_apply: bool,
    requires: Sequence[UnitBodyView],
    units: Sequence[UnitBodyView],
    target_refs: Mapping[str, str],
    unit_closures: Mapping[str, tuple[str, ...]],
    known_ref_hits: Sequence[str],
    relocated_refs: Sequence[RelocatedRef],
    stale_ancestors: Sequence[StaleAncestor],
    revision_mismatches: Sequence[RevisionMismatch],
    unresolved: Sequence[Mapping[str, Any]],
    token_budget: int,
    snapshot_digest: str,
) -> KbExplainResponse:
    """Admit whole closures against the compact serialized response size."""
    budget = token_budget
    shell = KbExplainResponse(intent=intent, usage=UsageStats(0, snapshot_digest))
    # The shell contains budget_met=true, ready_to_apply=false and two one-digit counters.
    shell_bytes = _json_bytes(shell) - 2
    unit_ids = {unit.unit_id for unit in units}
    body_costs = {unit.unit_id: _json_bytes(unit) + 1 for unit in (*requires, *units)}
    closure_ids = {
        uid: tuple(aid for aid in (*ancestors, uid) if aid in body_costs)
        for uid, ancestors in unit_closures.items()
    }

    def closure_cost(ids: Sequence[str], *, has_units: bool, has_requires: bool) -> int:
        target_count = sum(uid in unit_ids for uid in ids)
        return (
            sum(body_costs[uid] for uid in ids)
            - (target_count > 0 and not has_units)
            - (len(ids) > target_count and not has_requires)
        )

    smallest = min(
        (closure_cost(ids, has_units=False, has_requires=False) for ids in closure_ids.values()),
        default=0,
    )
    minimum_tokens = _explain_tokens(shell_bytes + smallest - ready_to_apply)
    full_cost = sum(body_costs.values()) - bool(units) - bool(requires)
    used_bytes = shell_bytes - ready_to_apply
    if _explain_tokens(used_bytes + full_cost, minimum_tokens) > budget:
        used_bytes = shell_bytes + 1  # budget_met=false

    envelope_tokens = _explain_tokens(used_bytes, minimum_tokens)
    if envelope_tokens > budget:
        raise ValueError(
            f"token_budget={budget} cannot fit the kb_explain response envelope. "
            f"Retry with at least {envelope_tokens} tokens."
        )

    delivered: set[str] = set()
    excluded: list[str] = []
    has_units = has_requires = False
    for uid, ids in closure_ids.items():
        needed = tuple(aid for aid in ids if aid not in delivered)
        delta = closure_cost(needed, has_units=has_units, has_requires=has_requires)
        if _explain_tokens(used_bytes + delta, minimum_tokens) > budget:
            excluded.append(target_refs[uid])
            continue
        used_bytes += delta
        delivered.update(needed)
        has_units |= any(aid in unit_ids for aid in needed)
        has_requires |= any(aid not in unit_ids for aid in needed)

    def fit(items: Sequence[Any]) -> tuple[Any, ...]:
        nonlocal used_bytes
        kept: list[Any] = []
        for item in items:
            delta = _json_bytes(item) + bool(kept)
            if _explain_tokens(used_bytes + delta, minimum_tokens) <= budget:
                kept.append(item)
                used_bytes += delta
        return tuple(kept)

    budget_excluded = fit(excluded[:MAX_BUDGET_EXCLUDED_ITEMS])
    known_hits = fit(known_ref_hits)
    relocations = fit(relocated_refs)
    stale = fit(stale_ancestors)
    mismatches = fit(revision_mismatches)
    unresolved_items = fit(unresolved)
    return replace(
        shell,
        ready_to_apply=ready_to_apply and not excluded,
        requires=tuple(unit for unit in requires if unit.unit_id in delivered),
        units=tuple(unit for unit in units if unit.unit_id in delivered),
        known_ref_hits=known_hits,
        relocated_refs=relocations,
        stale_ancestors=stale,
        revision_mismatches=mismatches,
        unresolved=unresolved_items,
        budget_excluded=budget_excluded,
        budget_met=not excluded,
        minimum_tokens=minimum_tokens,
        usage=UsageStats(_explain_tokens(used_bytes, minimum_tokens), snapshot_digest),
    )
