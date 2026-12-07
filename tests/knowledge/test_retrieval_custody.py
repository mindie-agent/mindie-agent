# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from mindie_agent.core.cli_kit import read_owned_spill, to_json_compatible
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.knowledge import cli
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
from mindie_agent.knowledge.budget import KnowledgeBudgetError
from mindie_agent.knowledge.query_engine import KnowledgeEngine, create_read_engine
from mindie_agent.knowledge.tokenizer import tokenize_query_weights
from tests.knowledge.test_kb_write_and_migration import _build_gitleaks_cli

_CORPUS = Path(__file__).resolve().parents[2] / "corpora"
_TRIAGE = "vllm-ascend-cann-error-code-and-hang-crash-triage-sop"
_PLOG = "ascend-plog-root-cause-and-asys-msaicerr-collection-sop"
_QUANT = "vllm-ascend-compressed-tensors-quantization-and-step-breakdown-workflow"
_TOPOLOGY = "observed-dual-die-phy-id-topology"
_CONTEXT = "vllm-ascend-ring-ulysses-dcp-kv-partition-and-lse-workflow"
_ABLATION_REF = "evidence/operators/c4-assembly-health-ablation.json"

# Each answer key identifies a unit and a body marker from its substantive procedure or evidence.
_QUESTIONS = (
    ("HBM OOM", "昇腾显存不足 HBM 内存溢出怎么排查", (
        ("vllm-ascend-compilation-tiling-whitelists-and-peak-memory-oom-sop", "peak-activation"),
    )),
    ("507018", "昇腾报错 507018 怎么定位", ((_PLOG, "0x715002a"), (_TRIAGE, "AI CPU task"))),
    ("507011", "昇腾报错 507011 怎么定位", ((_TRIAGE, "ACL_ERROR_RT_MODEL_EXECUTE"),)),
    ("HCCL timeout", "HCCL 集合通信超时怎么排查", (
        ("ascend-hccl-secondary-timeout-and-in-kernel-mc2-sync-workflow", "rank"),
        ("ascend-hccl-notify-wait-timeout-and-hccn-link-triage-sop", "hccn_tool"),
    )),
    ("W8A8C8", "昇腾 W8A8C8 量化怎么配置", ((_QUANT, "compressed-tensors"),)),
    ("DFlash speculative decoding", "DFlash 投机解码怎么启用", (
        ("vllm-ascend-llm-base-dspark-and-dflash-proposer-sop", "AscendDflashProposer"),
    )),
    ("EAGLE3", "昇腾 EAGLE3 投机解码怎么使用", (
        ("vllm-ascend-eagle-medusa-suffix-and-ngram-proposer-sop", "eagle3"),
        ("xllm-async-speculative-mtp-eagle3-scheduler-sop", "eagle3"),
    )),
    ("A3 dual-die topology", "A3 双 Die 拓扑和卡号怎么映射", ((_TOPOLOGY, "Chip 0"),)),
    ("ACLGraph capture failure 207008", "ACLGraph 图捕获失败 207008 怎么排查", (
        (_TRIAGE, "max_cudagraph_capture_size"),
    )),
    ("vllm-ascend FULL_DECODE_ONLY vs PIECEWISE", "vllm-ascend 的 FULL_DECODE_ONLY 和 PIECEWISE 有什么区别", (
        ("vllm-ascend-aclgraph-full-piecewise-bucket-and-mempool-sop", "mempool"),
    )),
    ("Ascend950 FP8", "昇腾 950 的 FP8 支持和限制是什么", (
        ("infer-core-atlas-a3-ascend950-and-kernel-dsl-platform-axioms", "FP8"),
    )),
    ("EPLB expert load balance", "EPLB 专家负载均衡怎么调优", (
        ("vllm-ascend-eplb-swift-balancer-and-dyntra-lb-workflow", "FlashLB"),
    )),
    ("MC2 MoeDistributeDispatchV2", "MC2 的 MoeDistributeDispatchV2 算子怎么使用", (
        ("ops-transformer-mc2-moe-distribute-dispatch-and-combine-v2-contract", "Fused Collective-Compute Contract"),
    )),
    ("MLA absorb decode", "MLA 吸收矩阵解码怎么工作", (
        ("infer-core-tnd-layout-fia-mla-absorb-and-prolog-fusion-sop", "absorb"),
        ("vllm-ascend-superkernel-scope-and-paged-fa-tnd-sop", 'input_layout="TND_NTD"'),
    )),
    ("GDN linear attention", "GDN 门控增量线性注意力怎么实现", (
        ("xllm-ops-mla-sfa-lightning-indexer-and-kda-gdn-kernels-sop", "Gated DeltaNet"),
    )),
    ("KDA", "昇腾 KDA 线性注意力怎么运行", (
        ("flash-kda-and-mega-recurrent-replayssm-dsl-sop", "ReplaySSM"),
        ("xllm-ops-mla-sfa-lightning-indexer-and-kda-gdn-kernels-sop", "xllm_chunk_kda_fwd_prepare"),
    )),
    ("PCP context parallelism", "PCP 预填充上下文并行怎么配置", ((_CONTEXT, "Ring"),)),
    ("DCP decode context parallelism", "DCP 解码上下文并行怎么配置", ((_CONTEXT, "Log-Sum-Exp"),)),
    ("msprof capture overhead", "msprof 采集开销怎么测量和降低", (
        ("ascend-msprof-aicore-pipe-and-host-wall-clock-axioms", "profiling overhead is inside the window"),
    )),
    ("CANN plog root cause", "CANN plog 怎么定位首个根因", ((_PLOG, "msaicerr"),)),
)


@pytest.fixture(scope="module")
def corpus_engine() -> KnowledgeEngine:
    return create_read_engine(feeds_root=_CORPUS)


@pytest.mark.tier1
@pytest.mark.parametrize("language", (0, 1), ids=("en", "zh"))
def test_audit_question_relevance(corpus_engine: KnowledgeEngine, language: int) -> None:
    snapshot = corpus_engine.snapshot_manager.current()
    assert len(snapshot.units) == 535
    for english, chinese, key in _QUESTIONS:
        query = (english, chinese)[language]
        result = corpus_engine.kb_query(KbQueryRequest(query))
        alternative = (english, language) in {("MLA absorb decode", 0), ("KDA", 1)}
        unit, marker = key[int(alternative)]
        # These two search intents currently surface the procedural answer second.
        rank = 2 if english == "W8A8C8" or (english, language) == ("HBM OOM", 1) else 1
        card = result.cards[rank - 1]
        assert card.unit_id == "unit-" + unit, (query, rank)
        body = corpus_engine.snapshot_manager.read_unit_body(
            snapshot, snapshot.units[snapshot.id_to_idx[card.unit_id]]
        )
        assert marker.casefold() in body.casefold()


@pytest.mark.tier1
def test_exact_identifiers_and_condition_qualification(corpus_engine: KnowledgeEngine) -> None:
    vocab = corpus_engine.snapshot_manager.current().vocab
    weights = tokenize_query_weights("图捕获报错207008，W8A8C8解码", vocab)
    assert weights["207008"] == weights["w8a8c8"] == 1
    assert "capture" in weights and "decode" in weights
    assert "prefill" not in weights and "怎么" not in weights

    for query in ("207008", "流资源不足 207008 怎样缩减图捕获桶"):
        result = corpus_engine.kb_query(KbQueryRequest(query, navigation_only=False))
        card = result.cards[0]
        assert card.unit_id == "unit-" + _TRIAGE
        assert card.applicability_state == "unknown"
        assert card.missing_conditions
        assert result.units == ()
        assert result.warnings == ("bodies_withheld",)
        assert "kb explain REF --intent reference" in result.remediation
        explained = corpus_engine.kb_explain(KbExplainRequest((card.ref,), intent="reference"))
        assert "ACL_ERROR_RT_NO_STREAM_RESOURCE" in explained.units[0].body


def _compact_tokens(value: object) -> int:
    return (len(json.dumps(to_json_compatible(value), ensure_ascii=False, separators=(",", ":")).encode()) + 3) // 4


@pytest.mark.tier1
@pytest.mark.parametrize(("query", "unit_id"), [
    (
        "vLLM-Ascend ACLGraph 整图和分段图如何选，图捕获分桶与内存池有什么关系？",
        "unit-vllm-ascend-aclgraph-full-piecewise-bucket-and-mempool-sop",
    ),
    (
        "vLLM-Ascend ACLGraph 图捕获失效，重放失败怎么定位？",
        "unit-vllm-ascend-aclgraph-capture-invalidation-triage-sop",
    ),
])
def test_chinese_aclgraph_query_ranks_the_dedicated_runbook_first(
    corpus_engine: KnowledgeEngine, query: str, unit_id: str,
) -> None:
    assert corpus_engine.kb_query(KbQueryRequest(query)).cards[0].unit_id == unit_id


@pytest.mark.tier1
def test_eplb_tight_budget_reserves_the_best_hit(corpus_engine: KnowledgeEngine) -> None:
    query = "vLLM-Ascend dynamic EPLB expert load imbalance in MoE inference"
    for budget in (269, 270, 300):
        result = corpus_engine.kb_query(KbQueryRequest(query, token_budget=budget))
        assert result.budget_met is False
        assert result.cards == result.reference_cards == result.foundation_cards == result.units == ()
        assert result.admitted_count == 0
        assert result.omitted_count == result.matched_count == 535
        assert result.minimum_tokens == 351
        assert result.usage.estimated_tokens == _compact_tokens(result) <= budget

    for budget in (351, 500):
        result = corpus_engine.kb_query(KbQueryRequest(query, token_budget=budget))
        assert result.budget_met is True
        assert [card.unit_id for card in result.cards] == [
            "unit-vllm-ascend-eplb-swift-balancer-and-dyntra-lb-workflow"
        ]
        assert result.admitted_count == 1
        assert result.usage.estimated_tokens == _compact_tokens(result) <= budget


@pytest.mark.tier1
def test_budget_accounts_for_mandatory_envelope(corpus_engine: KnowledgeEngine) -> None:
    query = corpus_engine.kb_query(KbQueryRequest("507018", token_budget=256))
    assert query.usage.estimated_tokens == _compact_tokens(query) <= 256
    assert query.matched_count == query.admitted_count + query.omitted_count > 0
    if not query.budget_met:
        assert query.minimum_tokens > 256
        retry = corpus_engine.kb_query(KbQueryRequest("507018", token_budget=query.minimum_tokens))
        assert retry.budget_met and retry.cards
        assert retry.usage.estimated_tokens == _compact_tokens(retry)

    with pytest.raises(KnowledgeBudgetError) as rejected:
        corpus_engine.kb_query(KbQueryRequest("507018", token_budget=1))
    assert rejected.value.minimum_tokens > 1
    empty = corpus_engine.kb_query(KbQueryRequest("zzxvnonexistentq", token_budget=256))
    assert empty.budget_met and empty.matched_count == 0

    request = KbExplainRequest(("unit-" + _PLOG + "@999",), token_budget=128)
    with pytest.raises(KnowledgeBudgetError) as stale:
        corpus_engine.kb_explain(request)
    response = corpus_engine.kb_explain(
        KbExplainRequest(request.refs, token_budget=stale.value.minimum_tokens)
    )
    assert response.revision_mismatches[0].requested_revision == 999
    assert response.usage.estimated_tokens == _compact_tokens(response)


def _call(capsys: pytest.CaptureFixture[str], argv: Sequence[str]) -> tuple[int, dict]:
    rc = cli.main([*argv, "--json"])
    captured = capsys.readouterr()
    assert not captured.err
    return rc, json.loads(captured.out)


@pytest.mark.tier1
def test_cli_pinned_refs_budget_errors_and_spill(
    corpus_engine: KnowledgeEngine, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    snapshot = corpus_engine.snapshot_manager.current()
    refs = [snapshot.units[snapshot.id_to_idx["unit-" + unit]].ref for unit in (_PLOG, _TRIAGE)]
    explicit = ["--feeds-root", str(_CORPUS), "--kb-root", str(tmp_path / "kb")]
    suffix = [flag for ref in refs for flag in ("--known-ref", ref)]
    rc, repeated = _call(capsys, ["query", "507018", *explicit, *suffix])
    assert rc == 0 and set(repeated["payload"]["known_ref_hits"]) == set(refs)

    request = tmp_path / "input.json"
    request.write_text(json.dumps({"query": "507018", "known_refs": refs}), encoding="utf-8")
    rc, json_request = _call(capsys, ["query", "--input-file", str(request), *explicit])
    assert rc == 0 and json_request["payload"] == repeated["payload"]

    request.write_text(json.dumps({"refs": refs, "known_refs": refs, "intent": "reference"}), encoding="utf-8")
    rc, explained = _call(capsys, ["explain", "--input-file", str(request), *explicit])
    assert rc == 0 and set(explained["payload"]["known_ref_hits"]) == set(refs)
    assert not explained["payload"]["units"]

    stale = refs[0].split("@")[0] + "@999"
    rc, stale_query = _call(capsys, ["query", "507018", *explicit, "--known-ref", stale])
    assert rc == 0 and any(card["ref"] == refs[0] for card in stale_query["payload"]["cards"])
    for argv in (["query", "507018", "--token-budget", "1"], ["explain", stale, "--token-budget", "128"]):
        rc, failure = _call(capsys, [*argv, *explicit])
        assert rc == 2 and failure["error_code"] == "KB_TOKEN_BUDGET_TOO_SMALL"
        assert failure["payload"]["minimum_tokens"] > 0

    rc, spill = _call(capsys, ["query", "HBM OOM", *explicit])
    assert rc == 0 and spill["truncated"]
    receipt = spill["spill"]
    assert isinstance(spill["payload"]["cards"], list)
    assert spill["payload"]["preview_counts"]["cards"] > len(spill["payload"]["cards"])
    full = read_owned_spill(receipt["path"])
    assert hashlib.sha256(full).hexdigest() == receipt["sha256"]
    decoded = json.loads(full)
    if "payload" in decoded:
        decoded = decoded["payload"]
    assert len(decoded["cards"]) == spill["payload"]["preview_counts"]["cards"]


@pytest.mark.tier1
def test_redact_validates_paths_and_finds_structured_hosts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    evidence = root / "capture.json"
    host = "capture-host-07"
    evidence.write_text(json.dumps({"runs": [{"conditions": {"hostname": host}}]}), encoding="utf-8")
    binary = root / "binary"
    binary.write_bytes(b"\x00data")
    for paths in (["missing.json"], ["capture.json", "missing.json"], [str(tmp_path)], ["binary"], []):
        rc, invalid = _call(capsys, ["redact", "--repo-root", str(root), "--paths", *paths])
        assert rc != 0 and invalid["is_error"]
    rc, report = _call(capsys, ["redact", "--repo-root", str(root), "--paths", "capture.json"])
    assert rc == 3 and report["payload"]["scanned_files"] == 1
    assert report["payload"]["findings"][0]["rule_id"] == "evidence_hostname"
    assert host not in json.dumps(report)

    rc, report = _call(capsys, ["redact", "--repo-root", str(_CORPUS), "--paths", _ABLATION_REF])
    assert rc == 0 and report["payload"]["scanned_files"] == 1


def _authorize(workspace: Path, config: Path, tier: ConsentTier) -> None:
    write_consent(
        tier=tier, project_roots=[str(workspace)], updated_by="test", config_home=config
    )


@pytest.mark.tier1
def test_kda_single_capture_and_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "kda.csv"
    csv.write_text(
        "Name,Duration(us)\n" + "".join(f"RecurrentKda,{us}\n" for us in (36.391, 37.649, 36.802, 36.989, 37.13, 37.26)),
        encoding="utf-8",
    )
    renamed = tmp_path / "kda-renamed.csv"
    renamed.write_bytes(csv.read_bytes())
    failed = tmp_path / "failed.log"
    failed.write_text("Unrelated capture timed out", encoding="utf-8")
    config, kb = tmp_path / "config", tmp_path / "kb"
    _authorize(tmp_path, config, ConsentTier.LOCAL_ONLY)
    command = [
        "distill", "--kb-root", str(kb), "--config-home", str(config),
        "--workspace-root", str(tmp_path), "--title", "RecurrentKda Q8 ACC4 device duration",
        "--observation", "Six samples measured 36.391–37.649 microseconds.",
        "--evidence", str(csv),
    ]
    rc, rejected = _call(capsys, [*command, "--tier", "L1", "--evidence", str(renamed), "--evidence", str(failed)])
    assert rc == 2 and "single_observation" in rejected["payload"]["reason"]
    rc, dry_run = _call(capsys, [*command, "--dry-run"])
    assert rc == 0 and dry_run["submission"] == "not_sent"
    assert dry_run["payload"]["written_refs"] == []
    assert len(dry_run["payload"]["planned_refs"]) == 1
    assert not kb.exists()
    rc, written = _call(capsys, command)
    assert rc == 0 and written["payload"]["written_refs"] == dry_run["payload"]["planned_refs"]
    engine = create_read_engine(kb_root=kb)
    note = engine.kb_explain(KbExplainRequest(tuple(written["payload"]["written_refs"]), intent="reference"))
    assert note.units[0].evidence_strength == "single_observation"


@pytest.mark.tier1
def test_verified_ablation_and_publication_preview(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, kb = tmp_path / "config", tmp_path / "kb"
    _authorize(tmp_path, config, ConsentTier.CONTRIBUTE_KB)
    raw = (_CORPUS / _ABLATION_REF).read_bytes()
    receipt = json.loads(raw)
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    candidate = {
        "schema": "mindie-distill-candidate/1", "verdict": "supported",
        "title": "Measured native residual-free RMSNorm ablation", "tier": "L4", "domain": "operators",
        "observation": "The final combination recorded 1.724170128087756x with correctness verified.",
        "workspace_root": str(tmp_path), "ablation_receipt": receipt,
        "evidence_refs": [_ABLATION_REF], "fingerprint": {"source_digest": digest},
    }
    source = tmp_path / "candidate.json"
    source.write_text(json.dumps(candidate), encoding="utf-8")
    distill = ["distill", "--input-file", str(source), "--kb-root", str(kb), "--config-home", str(config)]
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(_CORPUS))
    rc, planned = _call(capsys, [*distill, "--dry-run"])
    assert rc == 0 and planned["payload"]["written_refs"] == []
    assert not kb.exists()
    rc, result = _call(capsys, distill)
    assert rc == 0, result
    ref, = result["payload"]["written_refs"]
    assert [ref] == planned["payload"]["planned_refs"]
    engine = create_read_engine(kb_root=kb)
    note, = engine.kb_explain(KbExplainRequest((ref,), intent="reference")).units
    assert note.evidence_strength == "reproduced_empirical"
    assert note.provenance["source_digest"] == digest
    assert note.provenance["evidence_refs"] == (_ABLATION_REF,)
    retained = note.provenance["ablation_receipt"]
    assert retained["final_combination"]["final_speedup_p50"] == receipt["final_combination"]["final_speedup_p50"]
    assert {run["conditions"]["hostname"] for run in retained["runs"]} == {"[REDACTED:HOSTNAME]"}

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        closed_port = probe_sock.getsockname()[1]

    git_trace = tmp_path / "git-preview-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(git_trace))
    scanner = _build_gitleaks_cli(tmp_path / "bin")
    command = [
        "publish", "--kb-root", str(kb), "--config-home", str(config),
        "--target-repo", f"https://127.0.0.1:{closed_port}/org/repo.git", "--workspace-root", str(tmp_path),
    ]
    before = {path.relative_to(kb): path.read_bytes() for path in kb.rglob("*") if path.is_file()}
    rc, unavailable = _call(capsys, [*command, "--dry-run", "--gitleaks-bin", str(tmp_path / "missing")])
    assert rc != 0 and unavailable["payload"]["error_code"] == "outbound_redaction_blocked"
    rc, preview = _call(capsys, [*command, "--dry-run", "--gitleaks-bin", str(scanner)])
    assert rc == 0, preview
    assert preview["submission"] == "not_sent" and preview["effect_state"] == "not_applied"
    assert preview["payload"]["planned_refs"] == [ref]
    assert preview["payload"]["state"] == "dry_run"
    rc, missing_consent = _call(capsys, [
        *command, "--config-home", str(tmp_path / "no-consent"), "--gitleaks-bin", str(scanner),
    ])
    assert rc == 10 and missing_consent["error_code"] == "SHARING_SCOPE_REQUIRED"
    assert missing_consent["submission"] == "not_sent"
    assert not git_trace.exists(), "Preview or consent-blocked publish must not spawn git transport"
    assert not (kb / "outbox").exists()
    assert before == {path.relative_to(kb): path.read_bytes() for path in kb.rglob("*") if path.is_file()}
