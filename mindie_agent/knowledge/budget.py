# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pack knowledge responses against the compact UTF-8 JSON token estimate.

Resolution facts are reserved before bodies, and dependencies are delivered as
whole closures. Usage accounts for the final envelope and its own counters.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, replace
from operator import attrgetter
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
    "estimate_tokens_from_bytes",
)

MAX_BUDGET_EXCLUDED_ITEMS: int = 10


def estimate_tokens_from_bytes(utf8_bytes: int) -> int:
    """Compute ceil(utf8_bytes / 4) without JSON serialization overhead."""
    if utf8_bytes <= 0:
        return 0
    return (utf8_bytes + 3) // 4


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
    token_budget: int,
    snapshot_digest: str,
    unit_closures: Mapping[str, tuple[str, ...]] | None = None,
    warnings: tuple[str, ...] = (),
    remediation: str | None = None,
    matched_refs: Sequence[str] | None = None,
) -> KbQueryResponse:
    """Pack ranked cards and complete body closures using their compact JSON byte costs."""
    body_targets = unit_closures if unit_closures is not None else {unit.ref: (unit.ref,) for unit in units}
    if matched_refs is None:
        matched_refs = tuple(
            dict.fromkeys([*(card.ref for card in cards), *body_targets, *known_ref_hits])
        )
    matched_set = frozenset(matched_refs)
    matched = len(matched_set)
    admitted_refs = set(matched_set.intersection(known_ref_hits))
    admitted = len(admitted_refs)
    # Stripped workflows are diagnostics. Reserve a bounded notice, never the
    # potentially corpus-sized list of IDs, before admitting the leading hit.
    diagnostics = (
        (f"stripped_l3_ids_truncated(total={len(stripped_l3_ids)})",) if stripped_l3_ids else ()
    )
    shell = KbQueryResponse(
        intent=intent,
        mode=mode,
        navigation_only=navigation_only,
        known_ref_hits=tuple(known_ref_hits),
        matched_count=matched,
        warnings=warnings + diagnostics,
        remediation=remediation,
        usage=UsageStats(0, snapshot_digest),
    )
    shell_bytes = _json_bytes(shell) - 4
    body_costs = {unit.ref: _json_bytes(unit) + 1 for unit in units}
    card_costs = tuple((card, _json_bytes(card) + 1) for card in cards)
    ref_costs = tuple((card, _json_bytes(card) + 1) for card in reference_cards)
    foundation_costs = tuple((card, _json_bytes(card) + 1) for card in foundation_cards)
    ranked_cards = (*card_costs, *ref_costs, *foundation_costs)
    first_card = next((item for item in ranked_cards if item[0].ref in matched_set), None)
    first_ref = first_card[0].ref if first_card else next(
        (ref for ref in body_targets if ref in matched_set), None
    )
    needs_answer = first_ref is not None and first_ref not in admitted_refs
    # Reserve enough space for the leading hit before packing lower-ranked material.
    answer_costs = []
    if first_card is not None:
        answer_costs.append(first_card[1] - 1)
    if first_ref in body_targets:
        answer_costs.append(sum(body_costs[ref] for ref in body_targets[first_ref]) - 1 + navigation_only)
    smallest = min(answer_costs, default=0) if needs_answer else 0
    minimum_tokens = _accounting_tokens(
        shell_bytes + smallest + _count_bytes(admitted + needs_answer, matched)
    )
    if _accounting_tokens(shell_bytes + _count_bytes(admitted, matched), minimum_tokens) > token_budget:
        raise KnowledgeBudgetError(token_budget, minimum_tokens)

    content_bytes = 0
    body_refs: set[str] = set()
    kept_cards: list[NavigationCard] = []
    kept_foundations: list[NavigationCard] = []
    kept_references: list[NavigationCard] = []
    kept_avoid: list[ConditionalAvoidEntry] = []
    excluded: dict[str, None] = {}

    def admit(delta: int, ref: str | None = None) -> bool:
        nonlocal content_bytes, admitted
        new_hit = ref in matched_set and ref not in admitted_refs
        after = admitted + new_hit
        size = shell_bytes + content_bytes + delta + _count_bytes(after, matched)
        if _accounting_tokens(size, minimum_tokens) > token_budget:
            if ref is not None:
                excluded[ref] = None
            return False
        content_bytes += delta
        admitted = after
        if new_hit:
            admitted_refs.add(ref)
        return True

    def pack_cards(
        candidates: Sequence[tuple[NavigationCard, int]], kept: list[NavigationCard],
        *, ranked_prefix: bool = False,
    ) -> None:
        for card, cost in candidates:
            if card.ref in body_refs:
                continue
            if admit(cost - (not kept), card.ref):
                kept.append(card)
            elif ranked_prefix:
                break

    def pack_body(ref: str, closure: tuple[str, ...]) -> None:
        pending = tuple(item for item in closure if item not in body_refs)
        delta = sum(body_costs[item] for item in pending) - (bool(pending) and not body_refs)
        delta += navigation_only and bool(pending) and not body_refs
        if admit(delta, ref):
            body_refs.update(pending)

    if needs_answer:
        if not navigation_only and first_ref in body_targets:
            pack_body(first_ref, body_targets[first_ref])
        if first_card is not None and first_ref not in admitted_refs:
            first_group = (
                kept_cards if first_card in card_costs else
                kept_references if first_card in ref_costs else kept_foundations
            )
            pack_cards((first_card,), first_group)
        if first_ref not in admitted_refs and first_ref in body_targets:
            pack_body(first_ref, body_targets[first_ref])

    budget_met = not matched or (first_ref in admitted_refs if first_ref is not None else admitted > 0)
    kept_stripped: list[str] = []
    if budget_met:
        # A diagnostic prefix uses at most a tenth of the output byte budget.
        # Apply the same byte accounting as cards, including JSON punctuation.
        stripped_bytes = 2
        for unit_id in stripped_l3_ids:
            delta = _json_bytes(unit_id) + int(bool(kept_stripped))
            if (stripped_bytes + delta) * 10 > token_budget * 4 or not admit(delta):
                break
            kept_stripped.append(unit_id)
            stripped_bytes += delta
        for ref, closure in body_targets.items():
            if ref not in admitted_refs or ref not in body_refs:
                pack_body(ref, closure)
        pack_cards(tuple(item for item in card_costs if item[0] not in kept_cards), kept_cards, ranked_prefix=True)
        pack_cards(tuple(item for item in ref_costs if item[0] not in kept_references), kept_references)
        pack_cards(tuple(
            item for item in foundation_costs if item[0].ref in matched_set and item[0] not in kept_foundations
        ), kept_foundations)
        pack_cards(tuple(item for item in foundation_costs if item[0].ref not in matched_set), kept_foundations)
        for entry in conditional_avoid:
            if admit(_json_bytes(entry) + bool(kept_avoid)):
                kept_avoid.append(entry)

    content_bytes += not budget_met
    kept_excluded: list[str] = []
    list_bytes = 2
    for ref in excluded:
        if ref in admitted_refs:
            continue
        delta = _json_bytes(ref) + bool(kept_excluded)
        if len(kept_excluded) == MAX_BUDGET_EXCLUDED_ITEMS or list_bytes + delta > token_budget * 0.4:
            break
        if not admit(delta):
            break
        kept_excluded.append(ref)
        list_bytes += delta

    final = replace(
        shell,
        navigation_only=navigation_only and not body_refs,
        cards=tuple(kept_cards),
        foundation_cards=tuple(kept_foundations),
        stripped_l3_ids=tuple(kept_stripped),
        warnings=warnings if len(kept_stripped) == len(stripped_l3_ids) else shell.warnings,
        reference_cards=tuple(kept_references),
        units=tuple(unit for unit in units if unit.ref in body_refs),
        conditional_avoid=tuple(kept_avoid),
        budget_excluded=tuple(kept_excluded),
        budget_met=budget_met,
        minimum_tokens=minimum_tokens,
        admitted_count=admitted,
        omitted_count=matched - admitted,
    )
    actual_tokens = measure_response_tokens(final)
    if actual_tokens > token_budget:
        raise KnowledgeBudgetError(token_budget, max(actual_tokens, minimum_tokens))
    return replace(final, usage=UsageStats(actual_tokens, snapshot_digest))


# The encoder already handles strings, numbers and tuples in C. Cache only
# the schema accessors, never query contents or snapshot-dependent sizes.
_NAVIGATION_FIELDS: dict[type[object], tuple[tuple[str, Callable[[object], object]], ...]] = {
    cls: tuple((field.name, attrgetter(field.name)) for field in fields(cls))
    for cls in (KbQueryResponse, NavigationCard, UsageStats)
}


def _budget_record(value: object) -> object:
    accessors = _NAVIGATION_FIELDS.get(type(value))
    if accessors is None:
        return to_json_compatible(value)
    record = {name: read(value) for name, read in accessors}
    if isinstance(value, NavigationCard):
        # Conditions may contain frozen mappings and non-primitive values.
        mismatches = value.mismatched_conditions
        record["mismatched_conditions"] = to_json_compatible(mismatches) if mismatches else {}
    return record


_BUDGET_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=_budget_record)


def _json_bytes(value: Any) -> int:
    return len(_BUDGET_ENCODER.encode(value).encode("utf-8"))


def unit_view_bytes(unit: UnitBodyView) -> int:
    return _json_bytes(unit)


def measure_response_tokens(response: KbQueryResponse | KbExplainResponse) -> int:
    """Measure the serialized envelope after recomputing its usage field."""
    content = _json_bytes(response) - len(str(response.minimum_tokens)) - len(str(response.usage.estimated_tokens))
    return _accounting_tokens(content, response.minimum_tokens)


def _accounting_tokens(content_bytes: int, minimum_tokens: int | None = None) -> int:
    """Count the two token fields as well as the rest of the compact payload."""
    tokens = 0
    while True:
        minimum = tokens if minimum_tokens is None else minimum_tokens
        total = estimate_tokens_from_bytes(content_bytes + len(str(minimum)) + len(str(tokens)))
        if total == tokens:
            return total
        tokens = total


class KnowledgeBudgetError(ValueError):
    def __init__(self, token_budget: int, minimum_tokens: int):
        self.minimum_tokens = minimum_tokens
        super().__init__(
            f"token_budget={token_budget} cannot fit the response envelope. "
            f"Retry with at least {minimum_tokens} tokens."
        )


def _count_bytes(admitted: int, matched: int) -> int:
    return len(str(admitted)) + len(str(matched - admitted))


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
    """Reserve resolution details, then admit whole prerequisite closures."""
    matched = len(target_refs)
    shell = KbExplainResponse(
        intent=intent,
        known_ref_hits=tuple(known_ref_hits),
        relocated_refs=tuple(relocated_refs),
        stale_ancestors=tuple(stale_ancestors),
        revision_mismatches=tuple(revision_mismatches),
        unresolved=tuple(unresolved),
        matched_count=matched,
        usage=UsageStats(0, snapshot_digest),
    )
    # The two token fields and two admission counters start at one digit each.
    shell_bytes = _json_bytes(shell) - 4
    target_count = len(target_refs)
    unit_ids = {unit.unit_id for unit in units}
    body_costs = {unit.unit_id: _json_bytes(unit) + 1 for unit in (*requires, *units)}
    closures = {
        uid: tuple(aid for aid in (*ancestors, uid) if aid in body_costs)
        for uid, ancestors in unit_closures.items()
    }

    def closure_cost(ids: Sequence[str], *, has_units: bool, has_requires: bool) -> int:
        own_count = sum(uid in unit_ids for uid in ids)
        return (
            sum(body_costs[uid] for uid in ids)
            - (own_count > 0 and not has_units)
            - (len(ids) > own_count and not has_requires)
        )

    def size(body_bytes: int, admitted: int) -> int:
        return (
            shell_bytes
            + body_bytes
            + _count_bytes(admitted, matched)
            + (admitted < target_count)
            - (ready_to_apply and admitted == target_count)
        )

    smallest = min(
        (closure_cost(ids, has_units=False, has_requires=False) for ids in closures.values()),
        default=0,
    )
    minimum_tokens = _accounting_tokens(size(smallest, min(target_count, 1)))
    if _accounting_tokens(size(0, 0), minimum_tokens) > token_budget:
        raise KnowledgeBudgetError(token_budget, minimum_tokens)

    delivered: set[str] = set()
    excluded: list[str] = []
    has_units = has_requires = False
    body_bytes = admitted = 0
    for uid, ids in closures.items():
        needed = tuple(aid for aid in ids if aid not in delivered)
        delta = closure_cost(needed, has_units=has_units, has_requires=has_requires)
        if _accounting_tokens(size(body_bytes + delta, admitted + 1), minimum_tokens) > token_budget:
            excluded.append(target_refs[uid])
            continue
        body_bytes += delta
        admitted += 1
        delivered.update(needed)
        has_units |= any(aid in unit_ids for aid in needed)
        has_requires |= any(aid not in unit_ids for aid in needed)

    # An earlier admission can share dependencies with a later target. Recheck
    # the final envelope when the final counters cross a decimal boundary.
    kept: list[str] = []
    used_bytes = size(body_bytes, admitted)
    for ref in excluded[:MAX_BUDGET_EXCLUDED_ITEMS]:
        delta = _json_bytes(ref) + bool(kept)
        if _accounting_tokens(used_bytes + delta, minimum_tokens) <= token_budget:
            kept.append(ref)
            used_bytes += delta

    final = replace(
        shell,
        ready_to_apply=ready_to_apply and not excluded,
        requires=tuple(unit for unit in requires if unit.unit_id in delivered),
        units=tuple(unit for unit in units if unit.unit_id in delivered),
        budget_excluded=tuple(kept),
        budget_met=not excluded,
        minimum_tokens=minimum_tokens,
        admitted_count=admitted,
        omitted_count=matched - admitted,
        usage=UsageStats(_accounting_tokens(used_bytes, minimum_tokens), snapshot_digest),
    )
    actual_tokens = measure_response_tokens(final)
    if actual_tokens > token_budget:
        raise KnowledgeBudgetError(token_budget, max(actual_tokens, minimum_tokens))
    return replace(final, usage=UsageStats(actual_tokens, snapshot_digest))
