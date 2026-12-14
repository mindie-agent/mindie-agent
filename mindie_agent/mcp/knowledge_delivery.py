# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Account for what a knowledge session can actually read over MCP.

[Role] Keep session deduplication in sync with compact navigation and inline limits.
[Invariants] Only visible cards and complete bodies advance the session. A spill
pointer is a recovery option, never evidence that the client has read the file.
[Timeouts & Locks] No additional waits or locks.
[Side-Effect Policy] Updates the active engine's in-memory delivery tracker only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

from mindie_agent.core.api import EffectState
from mindie_agent.core.cli_kit import AGENT_TEXT_MAX_BYTES, decode_output_object, to_json_compatible
from mindie_agent.knowledge.api import EXPLAIN_RESULT_SCHEMA, QUERY_RESULT_SCHEMA
from mindie_agent.mcp.api import AdapterInputError, KbExplainOp, KbQueryOp, KernelOp

if TYPE_CHECKING:
    from mindie_agent.knowledge.query_engine import SessionDelivery


def pending_delivery(op: KernelOp) -> AbstractContextManager[list[SessionDelivery]]:
    if isinstance(op, (KbQueryOp, KbExplainOp)):
        from mindie_agent.knowledge.query_engine import defer_session_delivery

        return defer_session_delivery()
    return nullcontext([])


def _rows(payload: Mapping[str, Any], group: str) -> list[Mapping[str, Any]]:
    value = payload.get(group)
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, Mapping) and isinstance(row.get("ref"), str)]


def _encode_page(payload: dict[str, Any]) -> str:
    """Count the final envelope, including its own decimal token estimate."""
    usage = payload["usage"]
    while True:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        actual = (len(text.encode("utf-8")) + 3) // 4
        if actual == usage["estimated_tokens"]:
            return text
        usage["estimated_tokens"] = actual


def inline_navigation(op: KbQueryOp, response: dict[str, Any]) -> None:
    """Page ranked navigation before the generic spill preview and session confirmation."""
    if not op.navigation_only or op.token_budget is None or response.get("isError") is not False:
        return
    limit = min(AGENT_TEXT_MAX_BYTES, 4 * op.token_budget)
    content = response.get("content")
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
        return
    raw = content[0].get("text")
    if not isinstance(raw, str) or len(raw.encode("utf-8")) <= limit:
        return
    payload = decode_output_object(raw)
    if (
        not payload or payload.get("schema") != QUERY_RESULT_SCHEMA
        or payload.get("navigation_only") is not True or payload.get("units")
    ):
        return
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return

    # SDK counts describe matched refs, including already known hits. Track the
    # transport remainder separately for each group, including promoted cards.
    groups = ("cards", "reference_cards", "foundation_cards")
    parts: dict[str, list[Any]] = {
        group: [
            {"ref": row["ref"], "title": row["title"], "ready_to_apply": False}
            for row in _rows(payload, group)
        ]
        for group in groups
    }
    card_count = sum(map(len, parts.values()))
    for name in ("known_ref_hits", "budget_excluded", "stripped_l3_ids", "conditional_avoid"):
        entries = payload.get(name)
        if isinstance(entries, list):
            parts[name] = entries

    def encode(count: int) -> str:
        page = {**payload, "usage": dict(usage), "truncated": True}
        page["continuation_hint"] = (
            "Repeat kb_query in this session for remaining cards. " if count < card_count else ""
        ) + "Narrow the query for omitted matches. Use kb_explain for complete units."
        for name, entries in parts.items():
            page[name] = entries[:count]
            if count < len(entries):
                page[f"{name}_remaining"] = len(entries) - count
            count = max(0, count - len(entries))
        return _encode_page(page)

    # Keep complete UTF-8 titles and pinned refs. Never slice encoded JSON.
    low, high = 0, sum(map(len, parts.values()))
    while low <= high:
        mid = (low + high) // 2
        text = encode(mid)
        if len(text.encode("utf-8")) <= limit:
            content[0]["text"] = text
            low = mid + 1
        else:
            high = mid - 1


def _transport_tokens(op: KbQueryOp | KbExplainOp, op_id: str) -> int:
    """Reserve the actual JSON fields added outside SDK accounting."""
    envelope: dict[str, Any] = {"op_id": op_id, "effect_state": str(EffectState.COMPLETED)}
    # A partial batch can still contain bodies. A single admitted target is complete.
    if isinstance(op, KbQueryOp) or len(op.refs) > 1:
        envelope["truncated"] = True
    # The braces become one comma. Both decimal counters can grow by one digit.
    size = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return (size - 1 + 2 + 3) // 4


def body_budget(op: KbQueryOp | KbExplainOp, op_id: str) -> int | None:
    """Keep SDK responses whole while leaving space for the MCP envelope."""
    if isinstance(op, KbQueryOp) and op.navigation_only:
        return op.token_budget if op.token_budget is not None else 1500
    if op.token_budget is None:
        return None
    remaining = op.token_budget - _transport_tokens(op, op_id)
    if remaining <= 0:
        raise AdapterInputError("token_budget cannot fit the MCP operation identifier.")
    return remaining


def _account_wire(op: KbQueryOp | KbExplainOp, response: dict[str, Any]) -> None:
    """Measure the final UTF-8 payload, including receipt metadata, before paging."""
    content = response.get("content")
    if response.get("isError") is not False or not isinstance(content, list) or len(content) != 1:
        return
    block = content[0]
    raw = block.get("text") if isinstance(block, dict) else None
    payload = decode_output_object(raw) if isinstance(raw, str) else None
    if not payload or not isinstance(payload.get("usage"), dict):
        return
    minimum = payload.get("minimum_tokens")
    op_id = payload.get("op_id")
    if isinstance(minimum, int) and minimum > 0 and isinstance(op_id, str):
        payload["minimum_tokens"] = minimum + _transport_tokens(op, op_id)
    block["text"] = _encode_page(payload)


def _guide_partial_batch(payload: dict[str, Any], limit: int) -> str | None:
    """Keep admitted bodies intact and avoid repeating the first batch indefinitely."""
    if payload.get("budget_met") is not False:
        return None
    page = {**payload, "usage": dict(payload["usage"]), "ready_to_apply": False}
    for hint in (
        "Call kb_explain once per missing ref in the same session. Keep intent and conditions. "
        "Check the original refs because budget_excluded may be incomplete.",
        "Call kb_explain once per missing ref. Keep intent and conditions.",
    ):
        page["continuation_hint"] = hint
        text = _encode_page(page)
        if len(text.encode("utf-8")) <= limit:
            return text
    return None


def inline_prerequisites(
    op: KernelOp, pending: list[SessionDelivery], response: dict[str, Any]
) -> None:
    """Guide partial batches and page single refs without splitting a procedure.

    The session owns the topological order and snapshot. Only a fully delivered
    prerequisite may disappear from a repeated request. No target is admitted
    on a prerequisite page, even if the unbounded answer would be applicable.
    """
    if not isinstance(op, KbExplainOp) or not op.refs or len(pending) > 1:
        return
    content = response.get("content")
    if response.get("isError") is not False or not isinstance(content, list) or len(content) != 1:
        return
    block = content[0]
    raw = block.get("text") if isinstance(block, dict) else None
    if not isinstance(raw, str):
        return
    decoded = decode_output_object(raw)
    if not decoded or decoded.get("schema") != EXPLAIN_RESULT_SCHEMA:
        return
    delivery = pending[0] if pending else None
    usage = decoded.get("usage")
    if not isinstance(usage, dict) or delivery and usage.get("snapshot_digest") != delivery.snapshot_digest:
        return
    limit = AGENT_TEXT_MAX_BYTES
    if op.token_budget is not None:
        limit = min(limit, op.token_budget * 4)
    if len(op.refs) > 1:
        if guided := _guide_partial_batch(decoded, limit):
            block["text"] = guided
        return
    if decoded.get("matched_count") != 1:
        return
    targets = _rows(decoded, "units")
    if targets:
        if delivery is None or len(raw.encode("utf-8")) <= AGENT_TEXT_MAX_BYTES:
            return
        target = targets[0]["ref"]
        candidates = delivery.units[:len(_rows(decoded, "requires"))]
    elif decoded.get("budget_met") is False and decoded.get("admitted_count") == 0:
        target = op.refs[0]
        candidates = delivery.units if delivery else ()
    else:
        return
    hint = "Repeat kb_explain in this session."
    minimum = decoded.get("minimum_tokens")
    if not targets and isinstance(minimum, int) and minimum > 0:
        # Reuse the current closure's upper bound for the shorter remainder.
        # Quote the next budget even when a prerequisite replaces the empty page.
        budget = min(minimum, AGENT_TEXT_MAX_BYTES // 4)
        if budget * 4 > limit:
            hint = f"Repeat kb_explain in this session with token_budget={budget}."
            retry = {**decoded, "usage": dict(usage), "continuation_hint": hint}
            text = _encode_page(retry)
            if len(text.encode("utf-8")) <= limit:
                block["text"] = text
    if not candidates:
        return
    page: dict[str, Any] = {
        **decoded, "usage": dict(usage), "units": [], "requires": [], "truncated": True,
        "ready_to_apply": False, "budget_met": False, "budget_excluded": [target],
        "admitted_count": 0, "omitted_count": 1,
        "continuation_hint": (
            f"{hint} Keep refs, intent and conditions. "
            "Read all prerequisites and the target before applying."
        ),
    }
    for unit in candidates:
        if not unit.body:
            break
        row = to_json_compatible(unit)
        if not isinstance(row, dict):
            break
        page["requires"].append({**row, "ready_to_apply": False})
        text = _encode_page(page)
        if len(text.encode("utf-8")) > limit:
            break
        block["text"] = text


def finish_delivery(op: KernelOp, pending: list[SessionDelivery], response: dict[str, Any]) -> None:
    """Bound the output before marking any visible session cards or bodies as delivered."""
    if not isinstance(op, (KbQueryOp, KbExplainOp)):
        return
    _account_wire(op, response)
    if isinstance(op, KbQueryOp):
        inline_navigation(op, response)
    else:
        inline_prerequisites(op, pending, response)
    if op.token_budget is not None and response.get("isError") is False:
        # An unexpectedly large receipt warning must never confirm an unseen body.
        size = len(response["content"][0]["text"].encode("utf-8"))
        if size > 4 * op.token_budget:
            raise AdapterInputError(f"Final MCP response exceeds token_budget. Retry with at least {(size + 3) // 4}.")
    if pending:
        confirm_inline(pending, response)


def confirm_inline(pending: list[SessionDelivery], response: Mapping[str, Any]) -> None:
    """Commit only refs represented in the single, final text block."""
    content = response.get("content")
    if response.get("isError") is not False or not isinstance(content, list) or len(content) != 1:
        return
    text = content[0].get("text") if isinstance(content[0], Mapping) else None
    if not isinstance(text, str) or len(text.encode("utf-8")) > AGENT_TEXT_MAX_BYTES:
        return
    payload = decode_output_object(text)
    if payload is None:
        return
    bodies = frozenset(
        row["ref"]
        for group in ("units", "requires")
        for row in _rows(payload, group)
        if isinstance(row.get("body"), str)
    )
    cards = frozenset(
        row["ref"]
        for group in ("cards", "foundation_cards", "reference_cards")
        for row in _rows(payload, group)
    )
    for item in pending:
        item.confirm(bodies=bodies, cards=cards)


def guide_oversize_knowledge(payload: Mapping[str, Any], summary: dict[str, Any]) -> None:
    """Offer a protocol-level way to retrieve complete prerequisites in order."""
    schema = payload.get("schema")
    if schema not in (QUERY_RESULT_SCHEMA, EXPLAIN_RESULT_SCHEMA):
        return
    # The full artifact retains the original verdict. Its preview cannot authorize a change.
    summary.pop("preview", None)
    if schema == EXPLAIN_RESULT_SCHEMA:
        summary["ready_to_apply"] = False
    # Avoid exposing a partial procedure, including nested previews of long lists.
    for group in ("units", "requires", "cards", "foundation_cards", "reference_cards"):
        rows = _rows(payload, group)
        if rows:
            summary[group] = [{"ref": row["ref"], "ready_to_apply": False} for row in rows[:5]]
            if len(rows) > 5:
                summary[f"{group}_remaining"] = len(rows) - 5
    if schema == QUERY_RESULT_SCHEMA:
        hint = "Repeat kb_query with navigation_only=true and a smaller token_budget, then explain pinned refs."
    elif len(payload.get("units", ())) > 1:
        hint = (
            "Call kb_explain once per missing ref from the original request. Keep intent and conditions. "
            "Only include fully read refs in known_refs."
        )
    elif payload.get("requires"):
        hint = (
            "Call kb_explain on the listed requires[].ref in order, keeping intent and conditions. "
            "Repeat the original request, adding only fully read prerequisite refs to known_refs."
        )
    elif summary.get("full_output_path"):
        hint = "One unit exceeds the inline limit. Read the full artifact only if accessible and verify its SHA-256."
    else:
        hint = "The full result is unavailable. Narrow the request before using this material."
    summary["continuation_hint"] = hint
