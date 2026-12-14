# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise inline KB budgets and session delivery using real local artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.cli_kit import AGENT_TEXT_MAX_BYTES, to_json_compatible
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest, NavigationCard
from mindie_agent.knowledge.budget import assemble_query_response
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import build_snapshot
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import KbExplainOp, KbQueryOp
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.server import _bound_mcp_result
from tests.knowledge.test_kb_readonly import _make_unit_md, _write_unit_file


def _router(feeds: Path) -> MCPRouter:
    engine = create_read_engine(
        snapshot=build_snapshot(feeds_root=feeds), enable_session_dedup=True
    )
    router = MCPRouter(executor=InProcessKernelExecutor(kb_engine=engine))
    router.bind_session(resolve_host_session(cli_host="dsh"))
    return router


def _payload(result: dict[str, Any]) -> dict[str, Any]:
    assert not result["isError"], result["content"]
    return json.loads(result["content"][0]["text"])


@pytest.mark.tier0
@pytest.mark.parametrize("budget", [512, 1_500, 2_000, 3_072])
def test_explore_workflow_diagnostics_cannot_crowd_out_first_card(budget: int) -> None:
    card = NavigationCard(
        ref="mindie://graph/unit-replay@1",
        unit_id="unit-replay",
        revision=1,
        node_path="graph",
        tier="L2",
        category="sop",
        evidence_strength="reproduced_empirical",
        title="Graph replay",
        summary="Check the capture buckets.",
        score=1.0,
        applicability_state="unknown",
        missing_conditions=("soc",),
        mismatched_conditions={},
        ready_to_apply=False,
        body_token_estimate=300,
        closure_token_estimate=450,
    )
    removed = tuple(
        f"unit-graph-capture-buckets-and-stream-replay-workflow-{i}" for i in range(240)
    )
    result = assemble_query_response(
        intent="reference",
        mode="explore",
        navigation_only=True,
        cards=(card,),
        foundation_cards=(),
        reference_cards=(),
        units=(),
        stripped_l3_ids=removed,
        conditional_avoid=(),
        known_ref_hits=(),
        token_budget=budget,
        snapshot_digest="sha256:" + "2" * 64,
    )
    assert result.budget_met and result.cards == (card,)
    assert result.matched_count == result.admitted_count == 1 and result.omitted_count == 0
    assert result.minimum_tokens < 512
    assert (
        result.stripped_l3_ids and result.stripped_l3_ids == removed[: len(result.stripped_l3_ids)]
    )
    assert (
        len(json.dumps(result.stripped_l3_ids, separators=(",", ":")).encode()) <= budget * 4 // 10
    )
    assert result.warnings == ("stripped_l3_ids_truncated(total=240)",)
    encoded = json.dumps(
        to_json_compatible(result), ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert result.usage.estimated_tokens == (len(encoded) + 3) // 4 <= budget


@pytest.mark.tier0
def test_query_schema_separates_discovery_mode_from_intent() -> None:
    router = MCPRouter()
    router.bind_session(resolve_host_session(cli_host="dsh"))
    tools = {t["name"]: t for t in router.list_tools()}
    assert 'refs=["id@REV"]' in tools["kb_explain"]["description"]
    query = tools["kb_query"]
    properties = query["inputSchema"]["properties"]
    assert set(properties["mode"]["enum"]) == {"reuse", "explore"}
    assert set(properties["intent"]["enum"]) == {"apply", "reference"}
    assert len(json.dumps(query, separators=(",", ":")).encode()) <= 450
    result = router.call_tool("kb_query", {"query": "capture", "intent": "explore"})
    assert result["isError"]
    repair = json.loads(result["content"][0]["text"])["input_repair"]
    assert repair["field"] == "intent"
    assert "mode" in repair["suggestion"] and "reference" in repair["suggestion"]


@pytest.mark.tier0
@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
@pytest.mark.parametrize("key", ["ref", "unit_id", "refs", None])
def test_explain_rejects_invalid_reference_form_and_shows_complete_argument(
    host: str, key: str | None,
) -> None:
    router = MCPRouter()
    router.bind_session(resolve_host_session(cli_host=host))
    reply = router.call_tool("kb_explain", {key: "unit-name@1"} if key else {})
    assert reply["isError"]
    assert len(reply["content"][0]["text"].encode("utf-8")) <= 450
    data = json.loads(reply["content"][0]["text"])
    assert data["error_code"] == "invalid_argument"
    assert data["input_repair"]["field"] == (key or "refs")
    assert '{"refs":["id@REV"]}' in data["input_repair"]["suggestion"]


@pytest.mark.tier1
def test_compact_navigation_deduplicates_only_refs_seen_by_client(tmp_path: Path) -> None:
    for i in range(8):
        uid = f"unit-graph-bucket-{i:02d}"
        _write_unit_file(
            tmp_path,
            "graph",
            uid,
            _make_unit_md(uid, title=f"Capture bucket {i}", body=f"Check replay bucket {i}."),
        )
    router = _router(tmp_path)
    query = {"query": "graph replay capture bucket", "navigation_only": True}
    compact = _payload(router.call_tool("kb_query", query))
    visible = {card["ref"] for card in compact["cards"]}
    assert visible and compact["truncated"] and compact["more"] > 0
    expanded = _payload(router.call_tool("kb_query", {**query, "token_budget": 4_000}))
    assert set(expanded["known_ref_hits"]) == visible
    remaining = {card["ref"] for card in expanded["cards"]}
    assert remaining and remaining.isdisjoint(visible)
    assert len(visible | remaining) == 8


@pytest.mark.tier1
@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
def test_navigation_growing_budget_keeps_ranked_cards_and_pages_only_delivered_refs(
    tmp_path: Path, host: str,
) -> None:
    for i in range(125):
        uid = f"unit-stream-window-{i:03d}"
        title = f'窗口 {i} "stream" ' + "检查执行顺序和队列状态。" * 5
        _write_unit_file(tmp_path, "stream", uid, _make_unit_md(uid, title=title))
    snapshot = build_snapshot(feeds_root=tmp_path)
    sdk = create_read_engine(snapshot=snapshot)
    query = {"query": "stream", "navigation_only": True}
    previous: list[str] = []
    for budget in (1500, 6000, 8000, 64000):
        expected = sdk.kb_query(KbQueryRequest(query="stream", navigation_only=True, token_budget=budget))
        router = MCPRouter(executor=InProcessKernelExecutor(
            kb_engine=create_read_engine(snapshot=snapshot, enable_session_dedup=True)
        ))
        router.bind_session(resolve_host_session(cli_host=host))
        args = {**query, "token_budget": budget}
        response = router.call_tool("kb_query", args)
        raw = response["content"][0]["text"].encode()
        assert len(raw) <= min(AGENT_TEXT_MAX_BYTES, 4 * budget)
        data = _payload(_bound_mcp_result(
            response, op_id="navigation", read_only=False, continuation=None, data_home=tmp_path,
        ))
        assert "spill" not in data
        assert data["omitted_count"] == expected.omitted_count
        assert data["admitted_count"] == expected.admitted_count
        assert data["matched_count"] == len(snapshot.units)
        cards = data["cards"]
        visible = [c["ref"] for c in cards]
        assert visible and visible[:len(previous)] == previous
        assert [(c["ref"], c["title"]) for c in cards] == [
            (c.ref, c.title) for c in expected.cards[:len(cards)]
        ]
        previous = visible
        if budget == 8000:
            assert len(cards) == len(expected.cards) > 5
            assert data["truncated"] and all(not c["ready_to_apply"] for c in cards)
            assert data["usage"]["estimated_tokens"] == (len(raw) + 3) // 4
        if budget == 64000:
            assert data["cards_remaining"] == len(expected.cards) - len(cards) > 0
            assert "kb_query" in data["continuation_hint"]
            second = _payload(router.call_tool("kb_query", args))
            assert [c["ref"] for c in second["cards"]] == [
                c.ref for c in expected.cards[len(cards):]
            ]
            assert set(second["known_ref_hits"]) == set(visible)
            assert not second.get("cards_remaining")
            explain = _payload(router.call_tool("kb_explain", {
                "refs": [visible[0]], "intent": "reference", "token_budget": 1500,
            }))
            assert explain["units"][0]["ref"] == visible[0] and explain["units"][0]["body"]


@pytest.mark.tier1
def test_spill_does_not_mark_prerequisites_read_or_permit_partial_application(
    tmp_path: Path,
) -> None:
    prerequisite, target = "unit-graph-foundation", "unit-graph-workflow"
    feeds = tmp_path / "feed"
    _write_unit_file(
        feeds,
        "graph",
        prerequisite,
        _make_unit_md(prerequisite, body="Inspect the capture buckets.\n" * 480),
    )
    _write_unit_file(
        feeds,
        "graph",
        target,
        _make_unit_md(
            target,
            tier="L3",
            category="workflow",
            inherits_from=[prerequisite],
            body="Inspect replay event ownership.\n" * 480,
        ),
    )
    # Keep the multi-target spill path independent of single-ref paging.
    extra = "unit-graph-other"
    _write_unit_file(feeds, "graph", extra, _make_unit_md(extra, body="Inspect this separate graph."))
    router = _router(feeds)
    req = {"refs": [f"mindie://graph/{target}@1", f"mindie://graph/{extra}@1"],
           "conditions": {"soc": "Ascend910_93"}}
    first = router.call_tool("kb_explain", req)
    complete = _payload(first)
    assert complete["ready_to_apply"] and complete["budget_met"]
    raw = first["content"][0]["text"].encode()
    assert len(raw) > AGENT_TEXT_MAX_BYTES
    limited = _bound_mcp_result(
        first,
        op_id=complete["op_id"],
        read_only=False,
        continuation=None,
        data_home=tmp_path / "data",
    )
    preview = _payload(limited)
    assert preview["truncated"] and preview["ready_to_apply"] is False
    assert all(not row["ready_to_apply"] for row in preview["requires"] + preview["units"])
    assert (
        "kb_explain" in preview["continuation_hint"]
        and "known_refs" in preview["continuation_hint"]
    )
    assert "once per missing ref" in preview["continuation_hint"]
    assert preview["spill"]["sha256"] == hashlib.sha256(raw).hexdigest()
    repeated = _payload(router.call_tool("kb_explain", req))
    assert repeated["known_ref_hits"] == [] and repeated["requires"] == complete["requires"]
    dep = complete["requires"][0]["ref"]
    prerequisite_result = router.call_tool("kb_explain", {**req, "refs": [dep]})
    assert len(prerequisite_result["content"][0]["text"].encode()) < AGENT_TEXT_MAX_BYTES
    assert _payload(prerequisite_result)["units"][0]["body"] == complete["requires"][0]["body"]
    final = _payload(router.call_tool("kb_explain", req))
    assert final["ready_to_apply"] and final["known_ref_hits"] == [dep]
    assert final["requires"] == [] and final["units"] == complete["units"]


@pytest.mark.tier1
@pytest.mark.parametrize("intent", ["apply", "reference"])
@pytest.mark.parametrize("budget", [None, 4600, 9000])
def test_single_explanation_pages_complete_prerequisites_and_honors_utf8_budget(
    tmp_path: Path, intent: str, budget: int | None,
) -> None:
    feeds = tmp_path / "feed"
    parent, target = "unit-graph-parent", "unit-graph-target"
    first_text = "Verify buffer ownership and rank.\n" * 375
    last_text = "检查回放地址和有效批次。\n" * 345
    _write_unit_file(feeds, "graph", parent, _make_unit_md(parent, body=first_text))
    _write_unit_file(feeds, "graph", target, _make_unit_md(
        target, body=last_text, tier="L3", category="workflow", inherits_from=[parent],
    ))
    router = _router(feeds)
    req: dict[str, Any] = dict(refs=[f"mindie://graph/{target}@1"],
                               conditions={"soc": "Ascend910_93"}, intent=intent)
    if budget is not None:
        req["token_budget"] = budget
    tiny = _payload(router.call_tool("kb_explain", {**req, "token_budget": 512}))
    assert not tiny["budget_met"] and not tiny["requires"] and not tiny["units"]
    result = router.call_tool("kb_explain", req)
    page = _payload(result)
    size = len(result["content"][0]["text"].encode("utf-8"))
    assert size <= min(AGENT_TEXT_MAX_BYTES, (budget or 16000) * 4)
    assert page["usage"]["estimated_tokens"] == (size + 3) // 4
    assert page["truncated"] and not page["budget_met"] and "kb_explain" in page["continuation_hint"]
    assert page["admitted_count"] == 0 and page["omitted_count"] == 1 and not page["ready_to_apply"]
    if budget is None or budget * 4 >= AGENT_TEXT_MAX_BYTES:
        assert "token_budget=" not in page["continuation_hint"]
    assert page["known_ref_hits"] == page["units"] == [] and page["budget_excluded"] == req["refs"]
    dep, = page["requires"]
    assert dep["body"].strip() == first_text.strip() and not dep["ready_to_apply"]
    other = _payload(_router(feeds).call_tool("kb_explain", req))
    assert other["known_ref_hits"] == [] and other["requires"] == [dep]
    final = _payload(router.call_tool("kb_explain", req))
    assert final["budget_met"] and final["known_ref_hits"] == [dep["ref"]] and not final["requires"]
    assert final["units"][0]["body"].strip() == last_text.strip()
    assert final["ready_to_apply"] == (intent == "apply")


@pytest.mark.tier1
@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
def test_body_budget_includes_mcp_fields_at_sdk_boundary(tmp_path: Path, host: str) -> None:
    uid = "unit-trace-buffers"
    text = "轮换文件后检查活动队列。\n" * 46
    _write_unit_file(tmp_path, "trace", uid, _make_unit_md(uid, title="Trace buffers", body=text))
    snapshot = build_snapshot(feeds_root=tmp_path)
    sdk = create_read_engine(snapshot=snapshot)
    ref = snapshot.units[0].ref
    conditions = {"soc": "Ascend910_93"}
    explain = sdk.kb_explain(KbExplainRequest(refs=(ref,), conditions=conditions))
    query = sdk.kb_query(KbQueryRequest(query="Trace buffers", navigation_only=False, conditions=conditions))
    for name, material, args in (
        ("kb_explain", explain, {"refs": [ref]}),
        ("kb_query", query, {"query": "Trace buffers", "navigation_only": False}),
    ):
        assert material.units[0].body.strip() == text.strip()
        budget = material.usage.estimated_tokens
        router = MCPRouter(executor=InProcessKernelExecutor(
            kb_engine=create_read_engine(snapshot=snapshot, enable_session_dedup=True)
        ))
        router.bind_session(resolve_host_session(cli_host=host))
        request = {**args, "conditions": conditions, "token_budget": budget}
        op_id = '查询-"test"'
        first = router.call_tool(name, request, op_id=op_id)
        page = _payload(first)
        size = len(first["content"][0]["text"].encode())
        assert page["op_id"] == op_id and size <= budget * 4
        assert page["usage"]["estimated_tokens"] == (size + 3) // 4
        if name == "kb_explain":
            assert not page["budget_met"] and not page["units"] and page["minimum_tokens"] > budget
            assert f"token_budget={page['minimum_tokens']}" in page["continuation_hint"]
        if not page["units"]:
            retry = page["minimum_tokens"] if name == "kb_explain" else budget + 128
            final = router.call_tool(name, {**request, "token_budget": retry}, op_id='复验-"test"')
            data = _payload(final)
            size = len(final["content"][0]["text"].encode())
            assert data["budget_met"] and data["units"][0]["body"].strip() == text.strip()
            assert size <= retry * 4 and data["usage"]["estimated_tokens"] == (size + 3) // 4


@pytest.mark.tier1
def test_single_unit_shows_an_actionable_retry_within_budget(tmp_path: Path) -> None:
    feeds = tmp_path / "feed"
    target = "unit-graph-no-parent"
    _write_unit_file(feeds, "graph", target, _make_unit_md(target, body="Inspect the capture.\n" * 170))
    router = _router(feeds)
    req = {"refs": [f"mindie://graph/{target}@1"], "intent": "reference", "token_budget": 384}
    result = router.call_tool("kb_explain", req)
    page = _payload(result)
    assert len(result["content"][0]["text"].encode("utf-8")) <= 384 * 4
    assert not page["budget_met"] and not page["requires"] and not page["units"]
    assert f"token_budget={page['minimum_tokens']}" in page["continuation_hint"]
    assert "session" in page["continuation_hint"]
    final = router.call_tool("kb_explain", {**req, "token_budget": page["minimum_tokens"]})
    assert len(final["content"][0]["text"].encode("utf-8")) <= page["minimum_tokens"] * 4
    full = _payload(final)
    assert full["budget_met"] and full["units"][0]["unit_id"] == target


@pytest.mark.tier1
@pytest.mark.parametrize(("budget", "admitted"), [(512, 0), (2400, 1)])
def test_batch_guides_only_missing_refs_without_advancing_unseen_bodies(
    tmp_path: Path, budget: int, admitted: int,
) -> None:
    feeds = tmp_path / "feed"
    texts = {"unit-graph-first": "Check the active slot.\n" * 220,
             "unit-graph-second": "检查活动槽位和批次。\n" * 175}
    for uid, body in texts.items():
        _write_unit_file(feeds, "graph", uid, _make_unit_md(uid, body=body))
    router = _router(feeds)
    refs = [f"mindie://graph/{uid}@1" for uid in texts]
    args = {"refs": refs, "intent": "apply", "conditions": {"soc": "Ascend910_93"}}
    result = router.call_tool("kb_explain", {**args, "token_budget": budget})
    partial = _payload(result)
    size = len(result["content"][0]["text"].encode("utf-8"))
    assert size <= budget * 4 and partial["usage"]["estimated_tokens"] == (size + 3) // 4
    assert not partial["budget_met"] and not partial["ready_to_apply"]
    assert "kb_explain once per missing ref" in partial["continuation_hint"]
    got = {row["ref"]: row["body"] for row in partial["units"]}
    assert len(got) == admitted and not partial["known_ref_hits"]
    for ref in refs:
        if ref in got:
            continue
        single = _payload(router.call_tool("kb_explain", {**args, "refs": [ref], "token_budget": 3000}))
        assert not single["known_ref_hits"] and single["budget_met"] and single["ready_to_apply"]
        row, = single["units"]
        assert row["ref"] == ref
        got[ref] = row["body"]
    assert [got[key].strip() for key in refs] == [text.strip() for text in texts.values()]
    complete = _payload(router.call_tool("kb_explain", {**args, "token_budget": 5000}))
    assert complete["budget_met"] and complete["ready_to_apply"] and "continuation_hint" not in complete


@pytest.mark.tier1
def test_compact_explore_retains_promoted_foundation_without_workflow(tmp_path: Path) -> None:
    parent, child = "unit-graph-guard", "unit-graph-workflow"
    _write_unit_file(tmp_path, "graph", parent, _make_unit_md(parent, conditions={}))
    _write_unit_file(
        tmp_path,
        "graph",
        child,
        _make_unit_md(child, tier="L3", category="workflow", inherits_from=[parent]),
    )
    router = _router(tmp_path)
    request = {"query": "ACLGraph", "mode": "explore"}
    first = router.call_tool("kb_query", request)
    assert len(first["content"][0]["text"].encode()) <= 450
    compact = _payload(first)
    assert compact["cards"] == []
    assert [row["unit_id"] for row in compact["foundation_cards"]] == [parent]
    expanded = _payload(router.call_tool("kb_query", {**request, "token_budget": 2_000}))
    assert expanded["known_ref_hits"] == [compact["foundation_cards"][0]["ref"]]
    assert expanded["stripped_l3_ids"] == [child]


@pytest.mark.tier1
def test_compact_reference_does_not_promote_mismatched_unit(tmp_path: Path) -> None:
    uid = "unit-graph-reference"
    _write_unit_file(
        tmp_path, "graph", uid, _make_unit_md(uid, conditions={"soc": ["Ascend910_93"]})
    )
    router = _router(tmp_path)
    request = {"query": "ACLGraph", "intent": "reference", "conditions": {"soc": "Ascend950"}}
    first = router.call_tool("kb_query", request)
    assert len(first["content"][0]["text"].encode()) <= 450
    compact = _payload(first)
    assert compact["cards"] == []
    assert [row["unit_id"] for row in compact["reference_cards"]] == [uid]


@pytest.mark.tier0
@pytest.mark.parametrize("host", ["agy", "codex", "dsh"])
@pytest.mark.parametrize(
    "tool,args,maximum",
    [
        ("kb_query", {"query": "graph", "navigation_only": True}, 64_000),
        ("kb_explain", {"refs": ["unit-graph-parent@1"]}, 128_000),
    ],
)
def test_kb_wire_contract_and_validator_agree(
    host: str, tool: str, args: dict[str, Any], maximum: int
) -> None:
    session = resolve_host_session(cli_host=host)
    router = MCPRouter()
    router.bind_session(session)
    advertised = next(item for item in router.list_tools() if item["name"] == tool)
    assert len(json.dumps(advertised, separators=(",", ":")).encode()) <= 450
    schema = advertised["inputSchema"]
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert schema["required"] == (["query"] if tool == "kb_query" else ["refs"])
    props = schema["properties"]
    assert props["conditions"]["type"] == "object"
    assert props["token_budget"] == {"type": "integer", "minimum": 256, "maximum": maximum}
    adapter = get_adapter(session.family, session.dialect)
    for budget in (256, maximum):
        op = adapter.adapt_in(
            tool, {**args, "conditions": {"domain": "graph"}, "token_budget": budget}
        )
        assert isinstance(op, (KbQueryOp, KbExplainOp))
        assert op.token_budget == budget and op.conditions == {"domain": "graph"}
    for budget in (255, maximum + 1, True, "2000"):
        invalid = router.call_tool(tool, {**args, "token_budget": budget})
        assert invalid["isError"]
        problem = json.loads(invalid["content"][0]["text"])
        assert problem["error_code"] == "invalid_argument"
        repair = problem["input_repair"]
        assert repair["field"] == "token_budget"
        if type(budget) is int:
            assert repair["expected"] == f"256..{maximum}"
    for wrong in ("{}", '{"domain":"graph"}', [], None):
        invalid = router.call_tool(tool, {**args, "conditions": wrong})
        assert invalid["isError"]
        problem = json.loads(invalid["content"][0]["text"])
        assert problem["error_code"] == "invalid_argument"
        repair = problem["input_repair"]
        assert repair["field"] == "conditions" and repair["expected"] == "object"
        assert "JSON object" in repair["suggestion"] and "omit conditions" in repair["suggestion"]


@pytest.mark.tier1
@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
@pytest.mark.parametrize(("intent", "known"), [("reference", False), ("apply", True)])
def test_prerequisite_page_quotes_sufficient_same_session_budget(
    tmp_path: Path, host: str, intent: str, known: bool,
) -> None:
    feeds = tmp_path / "feed"
    parents = ["unit-graph-storage", "unit-graph-queue"]
    for uid in parents:
        _write_unit_file(feeds, "graph", uid, _make_unit_md(uid, body='检查 "队列" 与地址。\n' * 36))
    target = "unit-graph-replay"
    body = '核验实际批量、地址与 "事件"。\n' * 240
    _write_unit_file(feeds, "graph", target, _make_unit_md(
        target, body=body, tier="L3", category="workflow", inherits_from=parents,
    ))
    snapshot = build_snapshot(feeds_root=feeds)

    def fresh() -> MCPRouter:
        router = MCPRouter(executor=InProcessKernelExecutor(
            kb_engine=create_read_engine(snapshot=snapshot, enable_session_dedup=True)
        ))
        router.bind_session(resolve_host_session(cli_host=host))
        return router

    refs = [f"mindie://graph/{uid}@1" for uid in parents]
    req: dict[str, Any] = {
        "refs": [f"mindie://graph/{target}@1"], "intent": intent, "conditions": {"soc": "Ascend910_93"},
        "known_refs": refs[:int(known)], "token_budget": 1500,
    }
    router = fresh()
    first = router.call_tool("kb_explain", req)
    page = _payload(first)
    assert not page["units"] and not page["budget_met"] and not page["ready_to_apply"]
    assert {r["ref"] for r in page["requires"]} == set(refs[int(known):])
    assert all(r["body"] and not r["ready_to_apply"] for r in page["requires"])
    assert page["known_ref_hits"] == refs[:int(known)]
    size = len(first["content"][0]["text"].encode("utf-8"))
    assert size <= req["token_budget"] * 4 and page["usage"]["estimated_tokens"] == (size + 3) // 4
    hint = page["continuation_hint"]
    assert "token_budget=" in hint and "session" in hint
    retry = int(hint.split("token_budget=")[1].split()[0].rstrip(".,"))
    assert req["token_budget"] < retry == page["minimum_tokens"]
    assert retry <= AGENT_TEXT_MAX_BYTES // 4
    follow = {**req, "token_budget": retry}
    isolated = _payload(fresh().call_tool("kb_explain", follow))
    assert isolated["known_ref_hits"] == refs[:int(known)]
    assert {r["ref"] for r in isolated["requires"]} == set(refs[int(known):])
    answer = router.call_tool("kb_explain", follow)
    final = _payload(answer)
    assert final["budget_met"] and final["ready_to_apply"] == (intent == "apply")
    assert set(final["known_ref_hits"]) == set(refs) and not final["requires"]
    assert final["units"][0]["body"].strip() == body.strip()
    assert final["minimum_tokens"] <= retry
    size = len(answer["content"][0]["text"].encode("utf-8"))
    assert size <= min(AGENT_TEXT_MAX_BYTES, 4 * retry)
    assert final["usage"]["estimated_tokens"] == (size + 3) // 4


@pytest.mark.tier1
def test_repeated_prerequisite_hint_respects_inline_cap_and_only_confirms_visible_units(tmp_path: Path) -> None:
    parents = ["unit-memory-map", "unit-memory-view"]
    for uid in parents:
        _write_unit_file(tmp_path, "memory", uid, _make_unit_md(uid, body="Verify ownership.\n" * 715))
    target = "unit-memory-reclaim"
    body = "Check active contexts.\n" * 738
    _write_unit_file(tmp_path, "memory", target, _make_unit_md(
        target, body=body, tier="L3", category="workflow", inherits_from=parents,
    ))
    router = _router(tmp_path)
    req: dict[str, Any] = {
        "refs": [f"mindie://memory/{target}@1"], "intent": "reference", "token_budget": 3900,
    }
    seen: set[str] = set()
    for _ in parents:
        result = router.call_tool("kb_explain", req)
        page = _payload(result)
        size = len(result["content"][0]["text"].encode("utf-8"))
        assert size <= min(AGENT_TEXT_MAX_BYTES, 4 * req["token_budget"])
        assert page["usage"]["estimated_tokens"] == (size + 3) // 4
        assert not page["ready_to_apply"] and not page["units"] and set(page["known_ref_hits"]) == seen
        row, = page["requires"]
        assert row["body"] and row["ref"] not in seen and not row["ready_to_apply"]
        seen.add(row["ref"])
        hint = page["continuation_hint"]
        assert "session" in hint
        if req["token_budget"] * 4 < AGENT_TEXT_MAX_BYTES:
            assert f"token_budget={AGENT_TEXT_MAX_BYTES // 4}" in hint
            req["token_budget"] = AGENT_TEXT_MAX_BYTES // 4
        else:
            assert "token_budget=" not in hint
    final = _payload(router.call_tool("kb_explain", req))
    assert set(final["known_ref_hits"]) == seen and not final["requires"] and final["budget_met"]
    assert final["units"][0]["body"].strip() == body.strip() and not final["ready_to_apply"]
