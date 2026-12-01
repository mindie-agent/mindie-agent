# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RC3A-CTX02-MCP-DEDUP-001 unit & multi-unit session deduplication regressions."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
from mindie_agent.knowledge.index import build_frozen_snapshot
from mindie_agent.knowledge.model import parse_unit_text
from mindie_agent.knowledge.query_engine import create_read_engine

REPO_ROOT = Path(__file__).resolve().parents[2]


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _serialize_bytes(resp: Any) -> int:
    return len(
        json.dumps(_to_jsonable(resp), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _make_unit_md(
    unit_id: str,
    *,
    tier: str = "L2",
    category: str = "sop",
    evidence_strength: str = "reproduced_empirical",
    title: str,
    summary: str,
    conditions: Mapping[str, Any],
    keywords: list[str],
    inherits_from: list[str] | None = None,
    body: str,
    revision: int = 1,
) -> str:
    fm = {
        "schema": "mindie-graded-unit/1",
        "id": unit_id,
        "revision": revision,
        "tier": tier,
        "category": category,
        "status": "active",
        "evidence_strength": evidence_strength,
        "title": title,
        "summary": summary,
        "triggers": {"keywords": keywords, "error_signatures": []},
        "conditions": dict(conditions),
        "inherits_from": list(inherits_from or []),
        "replaced_by": [],
        "provenance": {
            "source_type": "experiment",
            "source_locator": f"ascend/vllm-ascend@abcdef1234567:{unit_id}.md",
        },
    }
    return f"---\n{yaml.safe_dump(fm, sort_keys=False)}---\n{body}\n"


def _build_multi_unit_snapshot(*, count: int = 24, revision: int = 1) -> Any:
    """Build a realistic >=20-unit snapshot with L1 baseline, matched units, unknown tail, and mismatch."""
    units = [
        parse_unit_text(
            _make_unit_md(
                "unit-hccl-l1-baseline",
                tier="L1",
                category="axiom",
                evidence_strength="hardware_spec",
                title="HCCL Collective Timeout L1 Transport Baseline",
                summary="Verify HCCL link health and watchdog timers before raising collective timeouts.",
                conditions={"soc": ["Ascend910_93"]},
                keywords=["hccl", "timeout", "507015", "collective", "transport"],
                body="## L1 Baseline\n\n"
                + ("Check RoCE/HCCS link state and HCCL_EXEC_TIMEOUT before debugging rank stalls. " * 20),
                revision=revision,
            ),
            node_path="vllm-ascend/_common",
        )
    ]

    # 4 units matching soc=Ascend910_93 & framework=vllm-ascend (size ~2.8KB each so 4 fill token_budget=4000)
    for idx in range(1, 5):
        units.append(
            parse_unit_text(
                _make_unit_md(
                    f"unit-hccl-matched-sop-{idx:02d}",
                    tier="L2",
                    category="sop",
                    title=f"HCCL 507015 Timeout Matched Remediation SOP #{idx}",
                    summary=(
                        f"Matched SOP #{idx} for HCCL 507015 timeout collective stalls on Ascend910_93 "
                        "covering watchdog, rank barrier alignment, and NIC queue depth."
                    ),
                    conditions={"soc": ["Ascend910_93"], "framework": ["vllm-ascend"]},
                    keywords=["hccl", "timeout", "507015", "matched", f"sop{idx}"],
                    inherits_from=["unit-hccl-l1-baseline"],
                    body=f"## Remediation #{idx}\n\n"
                    + (
                        f"Step {idx}: align HCCL_EXEC_TIMEOUT, inspect rank barrier skew, and verify RDMA queue depth. "
                        * 28
                    ),
                    revision=revision,
                ),
                node_path="vllm-ascend/hccl",
            )
        )

    # 18 units requiring an extra 'cann' condition so they are 'unknown' when only soc+framework are supplied
    for idx in range(1, count - 5):
        units.append(
            parse_unit_text(
                _make_unit_md(
                    f"unit-hccl-unknown-tail-{idx:02d}",
                    tier="L2",
                    category="sop",
                    title=f"HCCL 507015 Timeout Extended Diagnostic Note #{idx}",
                    summary=(
                        f"Extended diagnostic note #{idx} for HCCL 507015 collective timeout analysis "
                        "including rank trace correlation, host CPU contention, and switch ECN counters."
                    ),
                    conditions={
                        "soc": ["Ascend910_93"],
                        "framework": ["vllm-ascend"],
                        "cann": [f"8.{idx}.RC1"],
                    },
                    keywords=["hccl", "timeout", "507015", "diagnostic", f"tail{idx}"],
                    body=f"## Extended Diagnostic #{idx}\n\n"
                    + (
                        f"Check rank-{idx} plog markers, ECN drops, and collective watchdog telemetry. "
                        * 18
                    ),
                    revision=revision,
                ),
                node_path="vllm-ascend/hccl/diagnostics",
            )
        )

    # 2 units with unrelated topic & mismatched SoC for cross-topic recall and intent="reference"
    units.append(
        parse_unit_text(
            _make_unit_md(
                "unit-aclgraph-unrelated-01",
                tier="L2",
                category="sop",
                title="ACLGraph Stream Capture Unrelated SOP",
                summary="Completely separate topic for verifying zero cross-topic dedup interference.",
                conditions={"soc": ["Ascend910_93"]},
                keywords=["aclgraph", "streamcapture", "mempool"],
                body="## ACLGraph\n\nKeep static input buffers during stream capture.\n",
                revision=revision,
            ),
            node_path="vllm-ascend/aclgraph",
        )
    )
    units.append(
        parse_unit_text(
            _make_unit_md(
                "unit-hccl-a5-mismatch-ref",
                tier="L2",
                category="sop",
                title="Ascend950 HCCL 507015 Reference SOP",
                summary="Ascend950-only HCCL 507015 guidance surfaced via reference_cards.",
                conditions={"soc": ["Ascend950"]},
                keywords=["hccl", "timeout", "507015", "ascend950"],
                body="## Ascend950 HCCL\n\nUse A5 fabric collective flags.\n",
                revision=revision,
            ),
            node_path="vllm-ascend/a5",
        )
    )
    assert len(units) >= 20
    return build_frozen_snapshot(units, keep_inline_bodies=True)


@pytest.mark.tier0
def test_session_dedup_tracks_cards_and_prevents_unknown_backfill_multi_unit() -> None:
    """>=20 units: repeat kb_query drops >=60% both without conditions (cards) and with conditions (units)."""
    snap = _build_multi_unit_snapshot(count=24)

    # A. Without conditions -> Turn 1 emits cards[]; Turn 2 must deduplicate cards with zero tail backfill.
    eng_no_cond = create_read_engine(snapshot=snap, enable_session_dedup=True)
    req_no_cond = KbQueryRequest(
        query="hccl timeout 507015",
        token_budget=3000,
        navigation_only=False,
    )
    r1 = eng_no_cond.kb_query(req_no_cond)
    r2 = eng_no_cond.kb_query(req_no_cond)
    assert len(r1.units) == 0
    assert len(r1.cards) >= 8
    assert len(r2.units) == 0
    assert len(r2.cards) == 0, f"Expected 0 backfilled tail cards on Turn 2, got {len(r2.cards)}"
    assert len(r2.known_ref_hits) == len(r1.cards)
    b1, b2 = _serialize_bytes(r1), _serialize_bytes(r2)
    assert b2 / b1 <= 0.40, f"Expected >=60% drop without conditions, got {b2}/{b1} ({b2/b1:.3f})"

    # B. With matching conditions -> Turn 1 emits units[]; Turn 2 must NOT backfill unknown_cards!
    eng_cond = create_read_engine(snapshot=snap, enable_session_dedup=True)
    req_cond = KbQueryRequest(
        query="hccl timeout 507015",
        conditions={"soc": "Ascend910_93", "framework": "vllm-ascend"},
        token_budget=3200,
        navigation_only=False,
    )
    c1 = eng_cond.kb_query(req_cond)
    c2 = eng_cond.kb_query(req_cond)
    assert len(c1.units) >= 3
    assert len(c2.units) == 0
    assert len(c2.cards) == 0, f"Turn 2 backfilled {len(c2.cards)} unknown_cards after unit dedup!"
    assert len(c2.known_ref_hits) >= len(c1.units)
    cb1, cb2 = _serialize_bytes(c1), _serialize_bytes(c2)
    assert cb2 / cb1 <= 0.40, f"Expected >=60% drop with conditions, got {cb2}/{cb1} ({cb2/cb1:.3f})"

    # C. Unrelated query in same session keeps 100% recall!
    unrelated = eng_cond.kb_query(
        KbQueryRequest(
            query="aclgraph streamcapture mempool",
            conditions={"soc": "Ascend910_93"},
            navigation_only=False,
        )
    )
    assert any(u.unit_id == "unit-aclgraph-unrelated-01" for u in unrelated.units)


@pytest.mark.tier0
def test_session_dedup_card_to_body_upgrade_and_explain_prereq_safety() -> None:
    """Card delivery deduplicates repeat cards but NEVER suppresses body upgrade or kb_explain L1 requires."""
    snap = _build_multi_unit_snapshot(count=24)
    eng = create_read_engine(snapshot=snap, enable_session_dedup=True)
    cond = {"soc": "Ascend910_93", "framework": "vllm-ascend"}

    # Turn 1: cards-only navigation query
    n1 = eng.kb_query(
        KbQueryRequest(query="hccl timeout 507015", conditions=cond, token_budget=3200, navigation_only=True)
    )
    assert n1.units == ()
    assert len(n1.foundation_cards) + len(n1.cards) >= 8

    # Turn 2: repeat cards-only query -> deduplicates foundation_cards & cards (>=60% reduction)
    n2 = eng.kb_query(
        KbQueryRequest(query="hccl timeout 507015", conditions=cond, token_budget=3200, navigation_only=True)
    )
    assert n2.foundation_cards == ()
    assert n2.cards == ()
    assert len(n2.known_ref_hits) == len(n1.foundation_cards) + len(n1.cards)
    assert _serialize_bytes(n2) / _serialize_bytes(n1) <= 0.40

    # Turn 3: kb_explain after ONLY card delivery MUST still include L1 prerequisite in requires[]!
    exp_before_body = eng.kb_explain(
        KbExplainRequest(refs=("unit-hccl-matched-sop-01",), conditions=cond)
    )
    assert [u.unit_id for u in exp_before_body.units] == ["unit-hccl-matched-sop-01"]
    assert [r.unit_id for r in exp_before_body.requires] == ["unit-hccl-l1-baseline"]

    # Turn 4: upgrading to navigation_only=False still delivers unseen matched bodies (sop-02..04),
    # while deduplicating baseline & sop-01 already delivered by kb_explain!
    full_after = eng.kb_query(
        KbQueryRequest(query="hccl timeout 507015", conditions=cond, token_budget=3200, navigation_only=False)
    )
    delivered_ids = {u.unit_id for u in full_after.units}
    assert "unit-hccl-matched-sop-02" in delivered_ids
    assert "unit-hccl-matched-sop-01" not in delivered_ids
    assert "unit-hccl-l1-baseline" not in delivered_ids
    assert any("unit-hccl-matched-sop-01@1" in h for h in full_after.known_ref_hits)

    # Turn 5: kb_explain anti-compaction escape hatch still re-hydrates explicit target body
    # while deduplicating L1 prerequisite whose body was already delivered.
    exp_rehydrate = eng.kb_explain(
        KbExplainRequest(refs=("unit-hccl-matched-sop-01",), conditions=cond)
    )
    assert [u.unit_id for u in exp_rehydrate.units] == ["unit-hccl-matched-sop-01"]
    assert len(exp_rehydrate.units[0].body) > 100
    assert exp_rehydrate.requires == ()
    assert any("unit-hccl-l1-baseline@1" in h for h in exp_rehydrate.known_ref_hits)


@pytest.mark.tier0
def test_session_dedup_explicit_known_refs_coherence_reference_cards_budget_growth_and_snapshot_swap() -> None:
    """Explicit known_refs, reference_cards, larger token_budget delta, and snapshot swap behave coherently."""
    snap_v1 = _build_multi_unit_snapshot(count=24, revision=1)

    # 1. Explicit known_refs on stateless AND session-dedup engines avoids tail backfill coherently.
    for enable_dedup in (False, True):
        eng = create_read_engine(snapshot=snap_v1, enable_session_dedup=enable_dedup)
        q1 = KbQueryRequest(query="hccl timeout 507015", token_budget=3000, navigation_only=False)
        r1 = eng.kb_query(q1)
        r1_refs = tuple(c.ref for c in r1.cards)
        r2 = eng.kb_query(
            KbQueryRequest(
                query="hccl timeout 507015",
                token_budget=3000,
                navigation_only=False,
                known_refs=r1_refs,
            )
        )
        assert r2.cards == ()
        assert len(r2.known_ref_hits) == len(r1_refs)
        assert _serialize_bytes(r2) / _serialize_bytes(r1) <= 0.40

    # 2. Increasing token_budget returns ONLY the incremental delta without re-sending Turn-1 prefix.
    eng_grow = create_read_engine(snapshot=snap_v1, enable_session_dedup=True)
    small = eng_grow.kb_query(
        KbQueryRequest(query="hccl timeout 507015", token_budget=1800, navigation_only=True)
    )
    grown = eng_grow.kb_query(
        KbQueryRequest(query="hccl timeout 507015", token_budget=4000, navigation_only=True)
    )
    small_refs = {c.ref for c in small.cards}
    grown_refs = {c.ref for c in grown.cards}
    assert small_refs
    assert grown_refs, "Expanding token_budget must deliver newly unlocked cards"
    assert small_refs.isdisjoint(grown_refs), "Expanded query must not duplicate Turn-1 prefix cards"
    assert small_refs.issubset(set(grown.known_ref_hits))

    # 3. intent='reference' deduplicates reference_cards on repeat query.
    eng_ref = create_read_engine(snapshot=snap_v1, enable_session_dedup=True)
    ref_req = KbQueryRequest(
        query="hccl timeout 507015 ascend950",
        conditions={"soc": "Ascend910_93"},
        intent="reference",
        token_budget=8000,
        navigation_only=True,
    )
    rf1 = eng_ref.kb_query(ref_req)
    rf2 = eng_ref.kb_query(ref_req)
    assert any(c.unit_id == "unit-hccl-a5-mismatch-ref" for c in rf1.reference_cards)
    assert rf2.reference_cards == ()
    assert rf2.cards == ()
    assert any("unit-hccl-a5-mismatch-ref@1" in h for h in rf2.known_ref_hits)

    # 4. Oversized unit delivered under a large budget never blocks smaller units under a tighter budget.
    big_u = parse_unit_text(
        _make_unit_md(
            "unit-oversized-l3",
            tier="L3",
            category="workflow",
            title="Oversized UniqueToken99 Workflow",
            summary="Large body exceeding 2000-token budget.",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["uniquetoken99", "oversized"],
            body="## Oversized\n\n" + ("Detailed workflow step covering large trace matrix. " * 260),
        ),
        node_path="vllm-ascend/workflows",
    )
    small_u = parse_unit_text(
        _make_unit_md(
            "unit-compact-l2",
            tier="L2",
            category="sop",
            title="Compact UniqueToken99 SOP",
            summary="Small SOP that must remain reachable under tighter budget.",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["uniquetoken99"],
            body="## Compact SOP\n\nApply concise fix immediately.\n",
        ),
        node_path="vllm-ascend/ops",
    )
    snap_size = build_frozen_snapshot([big_u, small_u], keep_inline_bodies=True)
    eng_size = create_read_engine(snapshot=snap_size, enable_session_dedup=True)
    # Deliver oversized unit under large budget first (matching only oversized keyword)
    eng_size.kb_query(
        KbQueryRequest(
            query="oversized",
            conditions={"soc": "Ascend910_93"},
            token_budget=8000,
            navigation_only=False,
        )
    )
    # Tighter budget query hitting both oversized + compact MUST still deliver compact_u!
    tight = eng_size.kb_query(
        KbQueryRequest(
            query="uniquetoken99",
            conditions={"soc": "Ascend910_93"},
            token_budget=1500,
            navigation_only=False,
        )
    )
    assert [u.unit_id for u in tight.units] == ["unit-compact-l2"]

    # 5. Snapshot digest change invalidates prior session dedup entries cleanly.
    snap_v2 = _build_multi_unit_snapshot(count=24, revision=2)
    assert snap_v2.snapshot_digest != snap_v1.snapshot_digest
    eng_swap = create_read_engine(snapshot=snap_v1, enable_session_dedup=True)
    s1 = eng_swap.kb_query(
        KbQueryRequest(query="hccl timeout 507015", token_budget=3000, navigation_only=False)
    )
    assert len(s1.cards) >= 8
    eng_swap._manager._pinned = snap_v2  # type: ignore[attr-defined]
    s2 = eng_swap.kb_query(
        KbQueryRequest(query="hccl timeout 507015", token_budget=3000, navigation_only=False)
    )
    assert len(s2.cards) >= 8
    assert s2.known_ref_hits == ()
