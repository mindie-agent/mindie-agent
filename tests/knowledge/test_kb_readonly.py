# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 & Tier-1 tests for the pure read-only knowledge query/index subsystem."""

from __future__ import annotations

import ast
import json
import os
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import yaml
from mindie_agent.core.cli_kit import to_json_compatible
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.api import (
    INDEX_SCHEMA_VERSION,
    UNIT_SCHEMA_VERSION,
    ConditionalAvoidEntry,
    GradedUnit,
    KbExplainRequest,
    KbQueryRequest,
    KbQueryResponse,
    KnowledgeReadEngine,
)
from mindie_agent.knowledge.budget import (
    KnowledgeBudgetError,
    assemble_query_response,
    measure_response_tokens,
)
from mindie_agent.knowledge.conditions import (
    combine_applicability,
    match_conditions,
)
from mindie_agent.knowledge.index import (
    BoundedBodyCache,
    DependencyGraphError,
    FrozenKnowledgeSnapshot,
    IndexIntegrityError,
    build_frozen_snapshot,
    collect_common_chain,
)
from mindie_agent.knowledge.model import (
    UnitValidationError,
    compute_semantic_digest,
    load_yaml_unique,
    parse_unit_bytes,
    parse_unit_text,
    render_unit_markdown,
)
from mindie_agent.knowledge.query_engine import KnowledgeEngine, create_read_engine
from mindie_agent.knowledge.snapshot import (
    SnapshotManager,
    build_snapshot,
    compact_staged_corpus_dir,
    deserialize_snapshot,
    serialize_snapshot,
    write_snapshot,
)
from mindie_agent.knowledge.tokenizer import (
    build_vocab_bundle,
    default_vocab_bundle,
    load_vocab,
    tokenize_counts,
    tokenize_query_weights,
)
from mindie_agent.knowledge.uri import (
    MAX_CORPUS_RELPATH_BYTES,
    canonical_unit_relpath,
    format_ref,
    parse_known_refs,
    parse_ref,
    redirect_legacy_ref,
    resolve_evidence_path,
    validate_corpus_relpath,
    validate_node_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_SRC_DIR = REPO_ROOT / "mindie_agent" / "knowledge"
READONLY_MODULES = (
    "model.py",
    "uri.py",
    "tokenizer.py",
    "conditions.py",
    "snapshot.py",
    "index.py",
    "budget.py",
    "query_engine.py",
)


def _make_unit_md(
    unit_id: str,
    *,
    revision: int = 1,
    tier: str = "L2",
    category: str = "sop",
    evidence_strength: str = "reproduced_empirical",
    status: str | None = None,
    title: str = "AclGraph Capture Guard",
    summary: str = "Keep static graph capture deterministic on Ascend NPU.",
    conditions: dict[str, Any] | None = None,
    keywords: list[str] | None = None,
    error_signatures: list[str] | None = None,
    inherits_from: list[str] | None = None,
    replaced_by: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    body: str = "## Procedure\n\nVerify stream capture invariants and HBM budget before graph replay.\n",
    extra_frontmatter: dict[str, Any] | None = None,
) -> str:
    fm: dict[str, Any] = {
        "schema": UNIT_SCHEMA_VERSION,
        "id": unit_id,
        "revision": revision,
        "tier": tier,
        "category": category,
        "evidence_strength": evidence_strength,
        "title": title,
        "summary": summary,
        "conditions": conditions if conditions is not None else {"soc": ["Ascend910_93"]},
    }
    if status is not None:
        fm["status"] = status
    if keywords or error_signatures:
        fm["triggers"] = {
            "keywords": keywords or [],
            "error_signatures": error_signatures or [],
        }
    if inherits_from:
        fm["inherits_from"] = inherits_from
    if replaced_by:
        fm["replaced_by"] = replaced_by
    if provenance is not None:
        fm["provenance"] = provenance
    else:
        prov: dict[str, Any] = {
            "source_type": "commit",
            "source_locator": "vllm-ascend@abcdef123456:vllm_ascend/worker.py",
        }
        if tier == "L4" and evidence_strength == "reproduced_empirical":
            prov["ablation_receipt"] = {"metric": "tps", "delta_pct": 12.4}
        fm["provenance"] = prov
    if extra_frontmatter:
        fm.update(extra_frontmatter)

    yaml_text = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip("\n")
    return f"---\n{yaml_text}\n---\n\n{body.strip()}\n"


def _write_unit_file(layer_root: Path, node_path: str, unit_id: str, content: str) -> Path:
    target = layer_root / "nodes" / node_path / f"{unit_id}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content.encode("utf-8"))
    return target


# ---------------------------------------------------------------------------
# 1. Hard Architectural Isolation: Zero sqlite3 / state_store imports
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_readonly_modules_ast_zero_sqlite_or_state_store_imports() -> None:
    forbidden_roots = {"sqlite3", "state_store"}
    forbidden_full = {
        "mindie_agent.core.sqlite",
        "mindie_agent.core.api",
        "mindie_agent.knowledge.state_store",
    }
    for filename in READONLY_MODULES:
        path = KB_SRC_DIR / filename
        assert path.is_file(), f"Missing read-only module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_roots, f"{filename} imports forbidden {alias.name}"
                    assert alias.name not in forbidden_full, (
                        f"{filename} imports forbidden {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                assert parts.isdisjoint(forbidden_roots), (
                    f"{filename} imports from forbidden module {mod}"
                )
                assert mod not in forbidden_full, f"{filename} imports from forbidden {mod}"
                for alias in node.names:
                    assert alias.name not in forbidden_roots, (
                        f"{filename} imports forbidden symbol {alias.name} from {mod}"
                    )


@pytest.mark.tier1
def test_readonly_hot_path_subprocess_never_loads_sqlite3(tmp_path: Path) -> None:
    feeds = tmp_path / "feeds" / "releases" / "rel1"
    _write_unit_file(
        feeds,
        "_common",
        "unit-global-hbm-axiom",
        _make_unit_md(
            "unit-global-hbm-axiom",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="Ascend HBM Alignment Axiom",
            conditions={"soc": ["Ascend910_93"]},
            body="Always keep HBM tensor allocations 512-byte aligned on Ascend910_93.\n",
        ),
    )
    script = (
        "import sys; from pathlib import Path; "
        "from mindie_agent.knowledge.api import KbQueryRequest, KbExplainRequest; "
        "from mindie_agent.knowledge.query_engine import create_read_engine; "
        f"eng = create_read_engine(feeds_root=Path({str(feeds)!r})); "
        "q = eng.kb_query(KbQueryRequest(query='HBM alignment', conditions={'soc': 'Ascend910_93'})); "
        "assert len(q.foundation_cards) == 1 or len(q.cards) == 1; "
        "ref = (q.foundation_cards or q.cards)[0].ref; "
        "e = eng.kb_explain(KbExplainRequest(refs=(ref,), conditions={'soc': 'Ascend910_93'})); "
        "assert e.ready_to_apply is True; "
        "assert 'sqlite3' not in sys.modules, 'sqlite3 loaded!'; "
        "assert 'mindie_agent.knowledge.state_store' not in sys.modules, 'state_store loaded!'; "
        "print('CLEAN_ISOLATION_OK')"
    )
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", script),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        deadline=Deadline.from_timeout(15),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
    assert proc.stdout.strip() == b"CLEAN_ISOLATION_OK"


# ---------------------------------------------------------------------------
# 2. model.py: _UniqueLoader, L1 guard, lifecycle, semantic_digest stability
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_unique_loader_rejects_duplicate_yaml_keys() -> None:
    dup_top = "schema: mindie-graded-unit/1\nid: unit-alpha\nid: unit-beta\n"
    with pytest.raises(UnitValidationError, match="duplicate YAML key"):
        load_yaml_unique(dup_top)

    dup_nested = (
        "---\n"
        "schema: mindie-graded-unit/1\n"
        "id: unit-dup-nested\n"
        "revision: 1\n"
        "tier: L2\n"
        "category: sop\n"
        "evidence_strength: reproduced_empirical\n"
        "title: Duplicate Key Test\n"
        "summary: Should fail\n"
        "conditions:\n"
        "  soc: Ascend910_93\n"
        "  soc: Ascend910B\n"
        "provenance:\n"
        "  source_type: commit\n"
        "  source_locator: repo@abcdef1:a.py\n"
        "---\n\nBody text.\n"
    )
    with pytest.raises(UnitValidationError, match="duplicate YAML key"):
        parse_unit_text(dup_nested, node_path="vllm-ascend/aclgraph")


@pytest.mark.tier0
def test_l1_evidence_strength_and_orthogonal_guards() -> None:
    for forbidden in ("single_observation", "hypothesis"):
        md = _make_unit_md(
            "unit-l1-bad-strength",
            tier="L1",
            category="axiom",
            evidence_strength=forbidden,
        )
        with pytest.raises(UnitValidationError, match="L1 units forbid"):
            parse_unit_text(md, node_path="_common")

    # Non-L1 forbidden inside _common/
    l2_in_common = _make_unit_md("unit-l2-in-common", tier="L2", category="sop")
    with pytest.raises(UnitValidationError, match="_common/"):
        parse_unit_text(l2_in_common, node_path="vllm-ascend/_common")

    # Wrong tier x category combination
    bad_cat = _make_unit_md("unit-bad-cat", tier="L2", category="axiom")
    with pytest.raises(UnitValidationError, match="Category"):
        parse_unit_text(bad_cat, node_path="vllm-ascend")

    # L4 reproduced_empirical requires ablation_receipt (or evidence_refs for historical units)
    bad_l4 = _make_unit_md(
        "unit-l4-no-ablation",
        tier="L4",
        category="mutator",
        evidence_strength="reproduced_empirical",
        provenance={"source_type": "experiment", "source_locator": "exp-01"},
    )
    with pytest.raises(UnitValidationError, match="ablation_receipt"):
        parse_unit_text(bad_l4, node_path="operators/fusion")

    historical_l4 = _make_unit_md(
        "unit-l4-historical-evidence",
        tier="L4",
        category="mutator",
        evidence_strength="reproduced_empirical",
        provenance={
            "source_type": "experiment",
            "source_locator": "exp-02",
            "evidence_refs": ["docs/evidence/ablation.json"],
        },
    )
    parsed_hist = parse_unit_text(historical_l4, node_path="operators/fusion")
    assert parsed_hist.tier == "L4"
    with pytest.raises(UnitValidationError, match="ablation_receipt"):
        parse_unit_text(
            historical_l4,
            node_path="operators/fusion",
            strict_ablation_receipt=True,
        )

    # Historical units omitting frontmatter summary default summary to title without altering digest
    no_summary_md = (
        "---\n"
        "schema: mindie-graded-unit/1\n"
        "id: unit-no-summary-legacy\n"
        "revision: 1\n"
        "tier: L2\n"
        "category: sop\n"
        "evidence_strength: reproduced_empirical\n"
        "title: Historical SOP Title\n"
        "conditions: {}\n"
        "provenance:\n"
        "  source_type: commit\n"
        "  source_locator: repo@abcdef1:a.py\n"
        "---\n\nHistorical body.\n"
    )
    parsed_no_sum = parse_unit_text(no_summary_md, node_path="vllm-ascend")
    assert parsed_no_sum.summary == "Historical SOP Title"
    assert "summary" not in parsed_no_sum.raw_frontmatter

    # Active vs deprecated lifecycle checks
    bad_status = _make_unit_md("unit-bad-status", status="draft")
    with pytest.raises(UnitValidationError, match="Invalid status"):
        parse_unit_text(bad_status, node_path="vllm-ascend")

    active_with_replaced = _make_unit_md(
        "unit-active-replaced",
        status="active",
        replaced_by=["unit-newer-card"],
    )
    with pytest.raises(UnitValidationError, match="Active units must not declare replaced_by"):
        parse_unit_text(active_with_replaced, node_path="vllm-ascend")

    self_replace = _make_unit_md(
        "unit-self-replace",
        status="deprecated",
        replaced_by=["unit-self-replace"],
    )
    with pytest.raises(UnitValidationError, match="self-reference"):
        parse_unit_text(self_replace, node_path="vllm-ascend")


@pytest.mark.tier0
def test_semantic_digest_excludes_node_path_domain_path_and_revision() -> None:
    md_v1 = _make_unit_md(
        "unit-move-stable",
        revision=1,
        extra_frontmatter={"domain_path": "vllm-ascend"},
    )
    md_v2 = _make_unit_md(
        "unit-move-stable",
        revision=4,
        extra_frontmatter={"node_path": "vllm-ascend/aclgraph/capture"},
    )
    u1 = parse_unit_text(md_v1, node_path="vllm-ascend")
    u2 = parse_unit_text(md_v2, node_path="vllm-ascend/aclgraph/capture")

    assert u1.semantic_digest == u2.semantic_digest
    # raw_frontmatter must NOT have injected default 'status'
    assert "status" not in u1.raw_frontmatter
    assert u1.status == "active"
    assert compute_semantic_digest(u1.raw_frontmatter, u1.body) == u1.semantic_digest

    # BOM and CRLF guards on parse_unit_bytes + render_unit_markdown round-trip
    rendered = render_unit_markdown(u1)
    reparsed = parse_unit_bytes(rendered.encode(), node_path=u1.node_path)
    assert reparsed.unit_id == u1.unit_id
    assert reparsed.body == u1.body
    with pytest.raises(UnitValidationError, match="UTF-8 BOM"):
        parse_unit_bytes(b"\xef\xbb\xbf" + rendered.encode(), node_path=u1.node_path)
    with pytest.raises(UnitValidationError, match="LF"):
        parse_unit_bytes(rendered.replace("\n", "\r\n").encode(), node_path=u1.node_path)


# ---------------------------------------------------------------------------
# 3. uri.py: dual-layer identity, legacy /units/, <=180B guard, Win names
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_uri_parsing_legacy_compat_and_180b_guard() -> None:
    p1 = parse_ref("mindie://vllm-ascend/aclgraph/capture/unit-aclgraph-guard@2")
    assert p1 is not None
    assert p1.unit_id == "unit-aclgraph-guard"
    assert p1.revision == 2
    assert p1.requested_node_path == "vllm-ascend/aclgraph/capture"

    # Legacy flat /units/ reference
    p_legacy = parse_ref(redirect_legacy_ref("mindie://vllm-ascend/units/unit-aclgraph-guard@2"))
    assert p_legacy is not None
    assert p_legacy.unit_id == "unit-aclgraph-guard"
    assert p_legacy.revision == 2
    assert p_legacy.requested_node_path == "vllm-ascend"

    # Compact short ref
    p_short = parse_ref("unit-aclgraph-guard@3")
    assert p_short is not None
    assert p_short.unit_id == "unit-aclgraph-guard"
    assert p_short.revision == 3
    assert p_short.requested_node_path is None

    # Bare corpus/unit, nodes/...md, and short slug shapes (RC3a 6-shape parse_ref)
    p_bare = parse_ref("vllm-ascend/aclgraph/unit-aclgraph-guard")
    assert p_bare is not None
    assert p_bare.unit_id == "unit-aclgraph-guard"
    assert p_bare.requested_node_path == "vllm-ascend/aclgraph"
    assert p_bare.is_short_slug is False

    p_nodes = parse_ref("nodes/vllm-ascend/aclgraph/unit-aclgraph-guard.md")
    assert p_nodes is not None
    assert p_nodes.unit_id == "unit-aclgraph-guard"
    assert p_nodes.requested_node_path == "vllm-ascend/aclgraph"

    p_slug = parse_ref("vllm-ascend/aclgraph-guard")
    assert p_slug is not None
    assert p_slug.unit_id == "aclgraph-guard"
    assert p_slug.requested_node_path == "vllm-ascend"
    assert p_slug.is_short_slug is True

    # Invalid refs rejected
    for bad in (
        "",
        "mindie://../unit-abc@1",
        "mindie://vllm-ascend/unit-abc@0",
        "mindie://vllm-ascend/unit-abc@-1",
        "mindie://vllm_ascend/unit-abc@1",
        "mindie://_common/nested/unit-abc@1",
        "mindie://con/unit-abc@1",
        "mindie://vllm-ascend/aux/unit-abc@1",
        "http://example.com/unit-abc@1",
        "file:///etc/passwd",
        "bad_id@1",
    ):
        assert parse_ref(bad) is None, f"Should have rejected {bad!r}"

    # <= 180B path & URI guard
    long_node = "/".join(["seg-" + "a" * 50, "seg-" + "b" * 50, "seg-" + "c" * 50])
    uid = "unit-exceeds-budget"
    rel_len = len(f"nodes/{long_node}/{uid}.md".encode())
    assert rel_len > MAX_CORPUS_RELPATH_BYTES

    with pytest.raises(ValueError, match="180"):
        canonical_unit_relpath(long_node, uid)
    with pytest.raises(ValueError, match="180"):
        format_ref(long_node, uid, 1)
    with pytest.raises(ValueError, match="180"):
        validate_corpus_relpath(f"nodes/{long_node}/{uid}.md")
    assert parse_ref(f"mindie://{long_node}/{uid}@1") is None

    # Segment guards
    with pytest.raises(ValueError, match="Windows reserved"):
        validate_node_path("vllm-ascend/lpt1")
    with pytest.raises(ValueError, match="_common"):
        validate_node_path("vllm-ascend/_common/sub")

    # known_refs ignores entries without explicit @rev
    known = parse_known_refs(
        [
            "mindie://vllm-ascend/unit-aclgraph-guard@2",
            "mindie://vllm-ascend/unit-no-rev",
            "unit-short-known@5",
            "unit-also-no-rev",
        ]
    )
    assert known == frozenset({("unit-aclgraph-guard", 2), ("unit-short-known", 5)})

    # Evidence path resolution
    assert (
        resolve_evidence_path("docs/evidence/report.json#L10", "vllm-ascend/aclgraph")
        == "evidence/vllm-ascend/report.json"
    )
    assert (
        resolve_evidence_path("evidence/operators/bench.json", "operators/fusion")
        == "evidence/operators/bench.json"
    )
    assert resolve_evidence_path("https://example.com/e.json", "operators") is None
    assert resolve_evidence_path("vllm-ascend@abcdef123:a/b.py", "vllm-ascend") is None


# ---------------------------------------------------------------------------
# 4. tokenizer.py: external vocab, subwords, bidirectional CJK-EN bridge
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_tokenizer_external_vocab_subwords_and_cjk_en_bridge(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocab"
    vocab_dir.mkdir()
    (vocab_dir / "vocab-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-vocab/1",
                "version": "1.2.0",
                "files": ["ascend_compounds.yaml", "cjk_en_aliases.yaml", "stopwords.yaml"],
            }
        ),
        encoding="utf-8",
    )
    (vocab_dir / "ascend_compounds.yaml").write_text(
        "aclgraph: [acl, graph]\nnpugraph_ex: [npugraph, npu, graph, ex]\n",
        encoding="utf-8",
    )
    (vocab_dir / "cjk_en_aliases.yaml").write_text(
        "groups:\n- [显存, 内存, hbm, oom, memory]\n- [图模式, 静态图, aclgraph, graph, capture]\n",
        encoding="utf-8",
    )
    (vocab_dir / "stopwords.yaml").write_text("- the\n- 的\n", encoding="utf-8")

    vocab = load_vocab(vocab_dir)
    assert vocab.version == "1.2.0"

    # camelCase + numeric + snake_case + compound subwords
    toks = tokenize_counts("DataCopyPad Ascend910B4 npugraph_ex aclgraph", vocab)
    for expected in ("data", "copy", "pad", "ascend", "910b4", "npugraph", "acl", "graph"):
        assert expected in toks, f"Missing subword {expected!r} in {toks}"

    # Bidirectional CJK <-> EN bridge
    zh_q = tokenize_query_weights("显存不足导致崩溃", vocab)
    assert "hbm" in zh_q and zh_q["hbm"] == pytest.approx(0.7)
    assert "oom" in zh_q and "memory" in zh_q

    en_q = tokenize_query_weights("aclgraph capture", vocab)
    assert "静态图" in en_q and en_q["静态图"] == pytest.approx(0.7)
    assert "图模式" in en_q


@pytest.mark.tier0
def test_tokenizer_mixed_aliases_match_declared_literals_without_double_counting() -> None:
    vocab = build_vocab_bundle(
        version="1", compounds={}, stopwords=[],
        alias_groups=[["互联", "跨PCIe"], ["共享缓存", "L2共享"], ["硬件回读", "DMA回读V2"]],
        directions={"启用压缩": ["开启ZIP"]},
    )
    for mixed, chinese in (("跨PCIe", "互联"), ("L2共享", "共享缓存"), ("DMA回读V2", "硬件回读")):
        text = f"请检查{mixed.swapcase()}，确认完成。"
        assert tokenize_counts(text, vocab)[mixed.lower()] == 1
        assert tokenize_query_weights(text, vocab)[chinese] == pytest.approx(0.7)
        assert tokenize_query_weights(chinese, vocab)[mixed.lower()] == pytest.approx(0.7)
    counts = tokenize_counts("跨PCIe 跨pcie", vocab)
    assert counts["跨pcie"] == counts["pcie"] == 2
    query = tokenize_query_weights("跨pcie 互联 跨PCIE", vocab)
    assert query["跨pcie"] == 1.0 and query["互联"] == pytest.approx(0.7)
    assert tokenize_counts("开启ZIP", vocab)["开启zip"] == 1
    assert "开启zip" in tokenize_query_weights("启用压缩", vocab)
    assert "启用压缩" not in tokenize_query_weights("开启ZIP", vocab)
    for text in ("跨 PCIe", "跨-PCIe", "跨PCIe3", "跨PCIe_debug", "fooL2共享", "DMA回读V20", "DMA回读V2.foo"):
        weights = tokenize_query_weights(text, vocab)
        assert {"互联", "共享缓存", "硬件回读"}.isdisjoint(weights)


@pytest.mark.tier0
def test_mixed_alias_search_uses_complete_terms_and_rejects_stale_vocabulary() -> None:
    vocab = build_vocab_bundle(
        version="1", compounds={}, stopwords=[], alias_groups=[["双端互联", "双Link"]]
    )
    units = [
        parse_unit_text(_make_unit_md(uid, body=body), node_path="hardware")
        for uid, body in (("unit-pair", "检查双LINK。"), ("unit-other", "Check Link status."))
    ]
    snapshot = build_frozen_snapshot(units, vocab=vocab, keep_inline_bodies=True)
    engine = create_read_engine(snapshot=snapshot)
    response = engine.kb_query(KbQueryRequest("双端互联", navigation_only=True))
    assert [card.unit_id for card in response.cards] == ["unit-pair"]
    raw = serialize_snapshot(snapshot)
    restored = deserialize_snapshot(raw, vocab=vocab)
    assert restored.inverted == snapshot.inverted
    with pytest.raises(IndexIntegrityError, match="mindie kb index"):
        deserialize_snapshot(raw, vocab=default_vocab_bundle())


# ---------------------------------------------------------------------------
# 5. conditions.py: 3-state, SpecifierSet, framework aliases, redacted skip
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_conditions_three_state_specifier_framework_and_redacted_skip() -> None:
    # Matched with version range + framework alias + exact_set + nested dict
    req = {
        "soc": ["Ascend910_93", "Ascend910B"],
        "cann": ">=8.0.0,<9.0.0",
        "framework": ["vllm-ascend>=0.7.0"],
        "features": {"exact_set": ["aclgraph", "chunked-prefill"]},
        "runtime": {"dtype": ["bf16", "fp16"]},
        "note": "any",
    }
    obs_ok = {
        "soc": "Ascend910_93",
        "cann": "8.1.0",
        "framework": "vllmascend==0.8.2",
        "features": ["chunked-prefill", "aclgraph"],
        "runtime": {"dtype": "bf16"},
    }
    res_ok = match_conditions(req, obs_ok)
    assert res_ok.state == "matched"
    assert res_ok.missing_conditions == ()
    assert res_ok.mismatched_conditions == ()

    # Missing key -> unknown
    obs_missing = dict(obs_ok)
    del obs_missing["cann"]
    res_unk = match_conditions(req, obs_missing)
    assert res_unk.state == "unknown"
    assert "cann" in res_unk.missing_conditions

    # Framework name-only observed against ranged requirement -> unknown
    obs_fw_nover = dict(obs_ok, framework="vllm-ascend")
    assert match_conditions(req, obs_fw_nover).state == "unknown"

    # Framework mismatch -> mismatch
    obs_fw_bad = dict(obs_ok, framework="xllm==0.5.0")
    res_mm = match_conditions(req, obs_fw_bad)
    assert res_mm.state == "mismatch"
    assert any(m.key == "framework" for m in res_mm.mismatched_conditions)

    # Framework requirement with marker/url/extras -> unknown
    assert (
        match_conditions({"framework": "vllm-ascend[extra]>=0.7.0"}, {"framework": "vllm-ascend==0.8.0"}).state
        == "unknown"
    )

    # Redacted placeholders skipped (NEVER parsed as '<' version specifier!)
    res_red_exp = match_conditions(
        {"host_tag": "<redacted:host:a1b2c3d4e5f6>"},
        {"host_tag": "prod-01"},
    )
    assert res_red_exp.state == "unknown"
    assert "host_tag" in res_red_exp.missing_conditions

    res_red_obs = match_conditions(
        {"cann": ">=8.0.0"},
        {"cann": "<redacted:cann:0123456789ab>"},
    )
    assert res_red_obs.state == "unknown"

    # Lattice combine: mismatch > unknown > matched
    combined = combine_applicability([res_ok, res_unk, res_mm])
    assert combined.state == "mismatch"


# ---------------------------------------------------------------------------
# 6. DAG check, 1->N git mv zero broken links, local/feeds isolation & hot swap
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_acyclic_inherits_from_dag_and_cross_subtree_closure() -> None:
    u_a = parse_unit_text(
        _make_unit_md(
            "unit-cycle-a",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            inherits_from=["unit-cycle-b"],
        ),
        node_path="operators/ascendc",
    )
    u_b = parse_unit_text(
        _make_unit_md(
            "unit-cycle-b",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            inherits_from=["unit-cycle-a"],
        ),
        node_path="vllm-ascend/aclgraph",
    )
    with pytest.raises(DependencyGraphError, match="Cycle detected"):
        build_frozen_snapshot([u_a, u_b])

    # Missing parent rejected
    u_orphan = parse_unit_text(
        _make_unit_md("unit-orphan-child", inherits_from=["unit-does-not-exist"]),
        node_path="vllm-ascend/aclgraph",
    )
    with pytest.raises(DependencyGraphError, match="Missing inherits_from"):
        build_frozen_snapshot([u_orphan])

    # Valid cross-subtree chain: operators/_common -> infer-core -> vllm-ascend/aclgraph
    root_l1 = parse_unit_text(
        _make_unit_md("unit-cross-root", tier="L1", category="axiom", evidence_strength="hardware_spec"),
        node_path="operators/_common",
    )
    mid_l2 = parse_unit_text(
        _make_unit_md("unit-cross-mid", tier="L2", category="sop", inherits_from=["unit-cross-root"]),
        node_path="infer-core/runtime",
    )
    leaf_l3 = parse_unit_text(
        _make_unit_md("unit-cross-leaf", tier="L3", category="workflow", inherits_from=["unit-cross-mid"]),
        node_path="vllm-ascend/aclgraph/capture",
    )
    snap = build_frozen_snapshot([leaf_l3, mid_l2, root_l1], keep_inline_bodies=True)
    leaf_idx = snap.id_to_idx["unit-cross-leaf"]
    assert snap.units[leaf_idx].closure == ("unit-cross-root", "unit-cross-mid")


@pytest.mark.tier1
def test_one_to_n_git_mv_subdivision_zero_broken_links(tmp_path: Path) -> None:
    feeds_v1 = tmp_path / "feeds_v1"
    parent_md = _make_unit_md(
        "unit-aclgraph-capture-guard",
        revision=2,
        tier="L1",
        category="axiom",
        evidence_strength="software_contract",
        title="AclGraph Capture Guard",
        conditions={"soc": ["Ascend910_93"]},
        body="Never allocate dynamic tensors during graph capture.\n",
    )
    child_md = _make_unit_md(
        "unit-qwen-capture-sop",
        revision=1,
        tier="L2",
        category="sop",
        title="Qwen Capture SOP",
        conditions={"soc": ["Ascend910_93"]},
        inherits_from=["unit-aclgraph-capture-guard"],
        body="Apply capture guard before warming up Qwen decode batches.\n",
    )
    _write_unit_file(feeds_v1, "vllm-ascend", "unit-aclgraph-capture-guard", parent_md)
    _write_unit_file(feeds_v1, "vllm-ascend/0day/qwen3-5", "unit-qwen-capture-sop", child_md)
    snap1 = build_snapshot(feeds_root=feeds_v1)

    # Simulate 1->N git mv: move unit-aclgraph-capture-guard deeper with ZERO content change
    feeds_v2 = tmp_path / "feeds_v2"
    _write_unit_file(
        feeds_v2,
        "vllm-ascend/aclgraph/capture",
        "unit-aclgraph-capture-guard",
        parent_md,
    )
    _write_unit_file(feeds_v2, "vllm-ascend/0day/qwen3-5", "unit-qwen-capture-sop", child_md)
    snap2 = build_snapshot(feeds_root=feeds_v2)

    # 1. semantic_digest 100% bit-identical
    p1 = snap1.units[snap1.id_to_idx["unit-aclgraph-capture-guard"]]
    p2 = snap2.units[snap2.id_to_idx["unit-aclgraph-capture-guard"]]
    assert p1.semantic_digest == p2.semantic_digest
    assert p1.revision == p2.revision == 2
    assert p2.node_path == "vllm-ascend/aclgraph/capture"

    # 2. Cross-subtree inherits_from has 0 broken links
    engine = create_read_engine(snapshot=snap2)
    child_explain = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/0day/qwen3-5/unit-qwen-capture-sop@1",),
            conditions={"soc": "Ascend910_93"},
        )
    )
    assert child_explain.ready_to_apply is True
    assert [u.unit_id for u in child_explain.requires] == ["unit-aclgraph-capture-guard"]

    # 3. Old pre-mv URI resolves cleanly + emits RelocatedRef
    old_uri = "mindie://vllm-ascend/units/unit-aclgraph-capture-guard@2"
    reloc_resp = engine.kb_explain(
        KbExplainRequest(refs=(old_uri,), conditions={"soc": "Ascend910_93"})
    )
    assert reloc_resp.ready_to_apply is True
    assert len(reloc_resp.units) == 1
    assert "Never allocate dynamic tensors" in reloc_resp.units[0].body
    assert len(reloc_resp.relocated_refs) == 1
    assert reloc_resp.relocated_refs[0].requested == old_uri
    assert (
        reloc_resp.relocated_refs[0].canonical
        == "mindie://vllm-ascend/aclgraph/capture/unit-aclgraph-capture-guard@2"
    )

    # 4. known_refs with OLD pre-mv URI deduplicates by (unit_id, revision)!
    dedup_resp = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/0day/qwen3-5/unit-qwen-capture-sop@1",),
            conditions={"soc": "Ascend910_93"},
            known_refs=(old_uri,),
        )
    )
    assert dedup_resp.requires == ()
    assert (
        "mindie://vllm-ascend/aclgraph/capture/unit-aclgraph-capture-guard@2"
        in dedup_resp.known_ref_hits
    )


@pytest.mark.tier1
def test_local_feeds_isolation_hot_swap_and_tamper_detection(tmp_path: Path) -> None:
    kb_root = tmp_path / "kb"
    release_sha = "1" * 64
    feeds_root = kb_root / "feeds" / "r" / release_sha[:16]
    staged_feed = tmp_path / "stage"
    local_root = kb_root / "local"
    snapshots_dir = kb_root / "snapshots"

    (kb_root / "feeds").mkdir(parents=True, exist_ok=True)
    (kb_root / "feeds" / "active-pointer.json").write_text(
        json.dumps({"release_sha": release_sha, "release_dir": release_sha[:16], "corpus_version": "0.2.0"}),
        encoding="utf-8",
    )

    # Feed has rev 1; local has rev 2 (local wins) + local-only unit without registry entry
    _write_unit_file(
        staged_feed,
        "vllm-ascend/aclgraph",
        "unit-shared-sop",
        _make_unit_md("unit-shared-sop", revision=1, title="Feed Version", body="Feed body.\n"),
    )
    _write_unit_file(
        local_root,
        "vllm-ascend/aclgraph",
        "unit-shared-sop",
        _make_unit_md("unit-shared-sop", revision=2, title="Local Override", body="Local body.\n"),
    )
    local_file = _write_unit_file(
        local_root,
        "vllm-ascend/aclgraph",
        "unit-private-tip",
        _make_unit_md("unit-private-tip", revision=1, title="Private Tip", body="Local secret.\n"),
    )
    (local_root / "local-registry.json").write_text(
        json.dumps({"units": {"unit-shared-sop": {"origin_tier": "contribute"}}}),
        encoding="utf-8",
    )

    compact_staged_corpus_dir(staged_feed, feeds_root)

    snap1 = build_snapshot(kb_root=kb_root)
    u_shared = snap1.units[snap1.id_to_idx["unit-shared-sop"]]
    u_priv = snap1.units[snap1.id_to_idx["unit-private-tip"]]
    assert u_shared.source_layer == "local"
    assert u_shared.origin_tier == "contribute"
    assert u_shared.revision == 2
    assert u_priv.source_layer == "local"
    # Conservative default for missing registry entry
    assert u_priv.origin_tier == "local-only"

    # Write generation 1 and verify lock-free hot swap on generation 2 & 3 (<=2 files kept)
    write_snapshot(snap1, snapshots_dir)
    mgr = SnapshotManager(kb_root=kb_root)
    loaded1 = mgr.current()
    assert loaded1.snapshot_digest == snap1.snapshot_digest
    # Second call hits stat cache returning exact same immutable object
    assert mgr.current() is loaded1

    # Add a new unit, write gen 2 and gen 3 -> hot swap + GC keeps <=2 snapshot JSONs
    _write_unit_file(
        local_root,
        "operators/fusion",
        "unit-gen2-extra",
        _make_unit_md("unit-gen2-extra", revision=1, title="Gen 2 Extra", body="Gen 2.\n"),
    )
    snap2 = build_snapshot(kb_root=kb_root)
    write_snapshot(snap2, snapshots_dir)
    loaded2 = mgr.current()
    assert loaded2.snapshot_digest == snap2.snapshot_digest
    assert "unit-gen2-extra" in loaded2.id_to_idx

    _write_unit_file(
        local_root,
        "operators/fusion",
        "unit-gen3-extra",
        _make_unit_md("unit-gen3-extra", revision=1, title="Gen 3 Extra", body="Gen 3.\n"),
    )
    snap3 = build_snapshot(kb_root=kb_root)
    write_snapshot(snap3, snapshots_dir)
    loaded3 = mgr.current()
    assert loaded3.snapshot_digest == snap3.snapshot_digest
    index_files = list(snapshots_dir.glob("index-v3-*.json"))
    assert len(index_files) <= 2

    # Body read uses safe_read_bounded + SHA-256 verification + LRU cache
    body = mgr.read_unit_body(loaded3, loaded3.units[loaded3.id_to_idx["unit-private-tip"]])
    assert "Local secret." in body
    assert mgr.body_cache.stats()["entries"] >= 1

    # Tampering file on disk after clearing LRU must raise SHA-256 mismatch
    mgr.body_cache.clear()
    local_file.write_text(local_file.read_text(encoding="utf-8") + "TAMPERED\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mgr.read_unit_body(loaded3, loaded3.units[loaded3.id_to_idx["unit-private-tip"]])


@pytest.mark.tier0
def test_bounded_body_cache_eviction_and_common_cascade() -> None:
    cache = BoundedBodyCache(max_bytes=100)
    cache.put("sha1", "a" * 60)
    cache.put("sha2", "b" * 60)
    # sha1 evicted to keep total <= 100 bytes
    assert cache.get("sha1") is None
    assert cache.get("sha2") == "b" * 60
    assert cache.stats()["current_bytes"] == 60

    # Multi-level cascading _common
    u0 = parse_unit_text(
        _make_unit_md("unit-root-common", tier="L1", category="axiom", evidence_strength="hardware_spec"),
        node_path="_common",
    )
    u1 = parse_unit_text(
        _make_unit_md("unit-vllm-common", tier="L1", category="axiom", evidence_strength="software_contract"),
        node_path="vllm-ascend/_common",
    )
    u2 = parse_unit_text(
        _make_unit_md("unit-acl-common", tier="L1", category="measurement", evidence_strength="reproduced_empirical"),
        node_path="vllm-ascend/aclgraph/_common",
    )
    u_other = parse_unit_text(
        _make_unit_md("unit-ops-common", tier="L1", category="axiom", evidence_strength="hardware_spec"),
        node_path="operators/_common",
    )
    snap = build_frozen_snapshot([u0, u1, u2, u_other], keep_inline_bodies=True)
    chain_ids = [
        snap.units[i].unit_id
        for i in collect_common_chain(snap, "vllm-ascend/aclgraph/capture")
    ]
    assert chain_ids == ["unit-root-common", "unit-vllm-common", "unit-acl-common"]


# ---------------------------------------------------------------------------
# 7. PR #140, stale_ancestors, known_refs, explore mode, and budget invariants
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pr140_reference_intent_stale_ancestors_and_explore_mode() -> None:
    u_l1_common = parse_unit_text(
        _make_unit_md(
            "unit-ascend-hbm-baseline",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="Ascend HBM Baseline",
            conditions={"soc": ["Ascend910_93"]},
            body="L1 baseline body that must never be truncated: " + ("HBM-RULE " * 60) + "\n",
        ),
        node_path="vllm-ascend/_common",
    )
    u_l2_promo = parse_unit_text(
        _make_unit_md(
            "unit-aclgraph-capture-sop",
            tier="L2",
            category="sop",
            title="AclGraph Capture SOP",
            conditions={"soc": ["Ascend910_93"]},
            inherits_from=["unit-ascend-hbm-baseline"],
            keywords=["aclgraph", "capture"],
            body="L2 SOP for deterministic aclgraph capture.\n",
        ),
        node_path="vllm-ascend/aclgraph/capture",
    )
    u_l3_workflow = parse_unit_text(
        _make_unit_md(
            "unit-aclgraph-end2end-workflow",
            tier="L3",
            category="workflow",
            title="AclGraph End-to-End Workflow",
            conditions={"soc": ["Ascend910_93"]},
            inherits_from=["unit-aclgraph-capture-sop"],
            keywords=["aclgraph", "capture", "workflow"],
            body="L3 workflow to be stripped in explore mode.\n",
        ),
        node_path="vllm-ascend/aclgraph/capture",
    )
    u_l4_mutator = parse_unit_text(
        _make_unit_md(
            "unit-aclgraph-pad-mutator",
            tier="L4",
            category="mutator",
            evidence_strength="reproduced_empirical",
            title="AclGraph Padding Mutator",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["aclgraph", "capture", "padding"],
            body="L4 mutator exploring dynamic capture padding.\n",
        ),
        node_path="vllm-ascend/aclgraph/capture",
    )
    u_other_soc = parse_unit_text(
        _make_unit_md(
            "unit-a5-only-aclgraph",
            revision=3,
            tier="L2",
            category="sop",
            title="Ascend A5 AclGraph SOP",
            conditions={"soc": ["Ascend950"]},
            keywords=["aclgraph", "capture"],
            body="Ascend950 specific aclgraph tuning.\n",
        ),
        node_path="vllm-ascend/aclgraph/a5",
    )
    u_replacement = parse_unit_text(
        _make_unit_md(
            "unit-new-runtime-axiom",
            tier="L1",
            category="axiom",
            evidence_strength="software_contract",
            title="New Runtime Axiom",
            conditions={"soc": ["Ascend910_93"]},
            body="Replacement runtime invariant.\n",
        ),
        node_path="vllm-ascend/runtime",
    )
    u_deprecated = parse_unit_text(
        _make_unit_md(
            "unit-old-runtime-axiom",
            revision=2,
            tier="L1",
            category="axiom",
            evidence_strength="software_contract",
            status="deprecated",
            replaced_by=["unit-new-runtime-axiom"],
            title="Old Runtime Axiom",
            conditions={"soc": ["Ascend910_93"]},
            body="Deprecated invariant.\n",
        ),
        node_path="vllm-ascend/runtime",
    )
    u_stale_child = parse_unit_text(
        _make_unit_md(
            "unit-child-of-deprecated",
            revision=1,
            tier="L2",
            category="sop",
            title="Child of Deprecated Ancestor",
            conditions={"soc": ["Ascend910_93"]},
            inherits_from=["unit-old-runtime-axiom"],
            body="Still inherits from deprecated unit.\n",
        ),
        node_path="vllm-ascend/runtime",
    )

    avoid_pool = (
        ConditionalAvoidEntry(
            scope_digest="sha256:avoid1",
            summary="Disabling NZ layout regressed 18%",
            conditions={"soc": ["Ascend910_93"]},
            reason="refuted_ablation",
            recorded_at="2026-11-28T10:00:00Z",
        ),
        ConditionalAvoidEntry(
            scope_digest="sha256:avoid-a5",
            summary="A5-only avoid entry",
            conditions={"soc": ["Ascend950"]},
            reason="refuted_ablation",
            recorded_at="2026-11-28T10:00:00Z",
        ),
    )

    snap = build_frozen_snapshot(
        [
            u_l1_common,
            u_l2_promo,
            u_l3_workflow,
            u_l4_mutator,
            u_other_soc,
            u_replacement,
            u_deprecated,
            u_stale_child,
        ],
        conditional_avoid_pool=avoid_pool,
        keep_inline_bodies=True,
    )
    engine: KnowledgeReadEngine = create_read_engine(snapshot=snap)

    # A. PR #140 kb_query intent="reference" -> mismatched unit in reference_cards, ready_to_apply=False
    ref_query = engine.kb_query(
        KbQueryRequest(
            query="aclgraph capture",
            conditions={"soc": "Ascend910_93"},
            intent="reference",
        )
    )
    assert ref_query.navigation_only is True
    assert ref_query.units == ()
    assert any(c.unit_id == "unit-a5-only-aclgraph" for c in ref_query.reference_cards)
    for card in (*ref_query.cards, *ref_query.foundation_cards, *ref_query.reference_cards):
        assert card.ready_to_apply is False
    a5_card = next(c for c in ref_query.reference_cards if c.unit_id == "unit-a5-only-aclgraph")
    assert "soc" in a5_card.mismatched_conditions

    # B. RC3a kb_explain intent="reference" WITHOUT @REV -> auto-pins current @rev in relocated_refs, locks ready_to_apply=False
    bare_ref_explain = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/aclgraph/a5/unit-a5-only-aclgraph",),
            conditions={"soc": "Ascend910_93"},
            intent="reference",
        )
    )
    assert bare_ref_explain.ready_to_apply is False
    assert len(bare_ref_explain.units) == 1
    assert bare_ref_explain.units[0].ready_to_apply is False
    assert bare_ref_explain.units[0].route == "reference_only"
    assert any(
        r.requested == "mindie://vllm-ascend/aclgraph/a5/unit-a5-only-aclgraph"
        and r.canonical == "mindie://vllm-ascend/aclgraph/a5/unit-a5-only-aclgraph@3"
        for r in bare_ref_explain.relocated_refs
    )

    # C. PR #140 kb_explain intent="reference" WITH @REV -> loads body, locks ready_to_apply=False
    ok_ref_explain = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/aclgraph/a5/unit-a5-only-aclgraph@3",),
            conditions={"soc": "Ascend910_93"},
            intent="reference",
        )
    )
    assert ok_ref_explain.ready_to_apply is False
    assert len(ok_ref_explain.units) == 1
    assert ok_ref_explain.units[0].ready_to_apply is False
    assert ok_ref_explain.units[0].route == "reference_only"
    assert "soc" in ok_ref_explain.units[0].mismatched_conditions

    # D. Revision mismatch never silently returns wrong revision
    rev_mm = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/aclgraph/a5/unit-a5-only-aclgraph@1",),
            conditions={"soc": "Ascend950"},
            intent="apply",
        )
    )
    assert rev_mm.ready_to_apply is False
    assert rev_mm.units == ()
    assert len(rev_mm.revision_mismatches) == 1
    assert rev_mm.revision_mismatches[0].requested_revision == 1
    assert rev_mm.revision_mismatches[0].current_revision == 3

    # E. Stale (deprecated) ancestor blocks ready_to_apply unconditionally
    stale_resp = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/runtime/unit-child-of-deprecated@1",),
            conditions={"soc": "Ascend910_93"},
            intent="apply",
        )
    )
    assert stale_resp.ready_to_apply is False
    assert len(stale_resp.stale_ancestors) == 1
    assert stale_resp.stale_ancestors[0].unit_id == "unit-old-runtime-axiom"
    assert stale_resp.stale_ancestors[0].replaced_by == ("unit-new-runtime-axiom",)

    # F. mode="explore": strips L3, promotes L1/L2, filters conditional_avoid, single units[] <= 8K
    explore_resp = engine.kb_query(
        KbQueryRequest(
            query="aclgraph capture workflow",
            conditions={"soc": "Ascend910_93"},
            mode="explore",
            navigation_only=False,
        )
    )
    assert "unit-aclgraph-end2end-workflow" in explore_resp.stripped_l3_ids
    unit_ids = [u.unit_id for u in explore_resp.units]
    # Single copy per unit_id, zero L3 present
    assert len(unit_ids) == len(set(unit_ids))
    assert "unit-aclgraph-end2end-workflow" not in unit_ids
    assert "unit-aclgraph-capture-sop" in unit_ids
    promoted = next(u for u in explore_resp.units if u.unit_id == "unit-aclgraph-capture-sop")
    assert promoted.route == "promoted_l3_foundation"
    assert [a.scope_digest for a in explore_resp.conditional_avoid] == ["sha256:avoid1"]
    assert explore_resp.usage.estimated_tokens <= 8_000

    # G. known_refs dedup in kb_query & kb_explain (bare ref binds active snapshot rev; wrong @rev does NOT dedup!)
    known_resp = engine.kb_query(
        KbQueryRequest(
            query="aclgraph capture",
            conditions={"soc": "Ascend910_93"},
            navigation_only=False,
            known_refs=(
                "unit-ascend-hbm-baseline@1",
                "unit-aclgraph-capture-sop@99",  # wrong @rev -> must NOT deduplicate
            ),
        )
    )
    assert (
        "mindie://vllm-ascend/_common/unit-ascend-hbm-baseline@1"
        in known_resp.known_ref_hits
    )
    assert "unit-ascend-hbm-baseline" not in {u.unit_id for u in known_resp.units}
    assert "unit-aclgraph-capture-sop" in {u.unit_id for u in known_resp.units}

    # Bare known_ref without @rev resolves against active snapshot
    bare_known_resp = engine.kb_query(
        KbQueryRequest(
            query="aclgraph capture",
            conditions={"soc": "Ascend910_93"},
            navigation_only=False,
            known_refs=("unit-aclgraph-capture-sop",),
        )
    )
    assert "unit-aclgraph-capture-sop" not in {u.unit_id for u in bare_known_resp.units}
    assert any("unit-aclgraph-capture-sop@1" in r for r in bare_known_resp.known_ref_hits)

    # H. An envelope that cannot fit is an explicit error.
    with pytest.raises(KnowledgeBudgetError) as too_small:
        engine.kb_query(
            KbQueryRequest(
                query="aclgraph capture",
                conditions={"soc": "Ascend910_93"},
                navigation_only=False,
                token_budget=50,
            )
        )
    assert too_small.value.minimum_tokens > 50

    # I. kb_explain atomic dependency closure exclusion when budget fits L1 but not L2+L3
    atomic_explain = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/aclgraph/capture/unit-aclgraph-end2end-workflow@1",),
            conditions={"soc": "Ascend910_93"},
            token_budget=512,
        )
    )
    assert atomic_explain.budget_met is False
    assert atomic_explain.units == ()
    assert atomic_explain.requires == ()
    assert (
        "mindie://vllm-ascend/aclgraph/capture/unit-aclgraph-end2end-workflow@1"
        in atomic_explain.budget_excluded
    )
    assert atomic_explain.ready_to_apply is False

    # J. node_prefix O(1) arbitrary-depth scoping
    scoped_resp = engine.kb_query(
        KbQueryRequest(
            query="aclgraph",
            node_prefix="vllm-ascend/aclgraph/a5",
            conditions={"soc": "Ascend950"},
        )
    )
    assert [c.unit_id for c in scoped_resp.cards] == ["unit-a5-only-aclgraph"]


# ---------------------------------------------------------------------------
# 8. Corpus retrieval, snapshot size, and token accounting
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_ascend_topic_queries_rank_ahead_of_generic_agent_engineering() -> None:
    snapshot = build_snapshot(feeds_root=REPO_ROOT / "corpora")
    engine = KnowledgeEngine(SnapshotManager.from_snapshot(snapshot))

    for query in (
        "Ascend HCCL failure evidence and verification",
        "HCCL_EXEC_TIMEOUT",
        "Ascend CANN verification before claiming completion",
    ):
        response = engine.kb_query(KbQueryRequest(query=query, navigation_only=True))
        assert len(response.cards) >= 2, query
        assert all(
            card.node_path.split("/")[0] != "agent-engineering"
            for card in response.cards[:2]
        ), query

    response = engine.kb_query(
        KbQueryRequest(query="superpowers verification before completion", navigation_only=True)
    )
    assert response.cards[0].unit_id == "unit-superpowers-claim-evidence-scope"

    scoped = engine.kb_query(
        KbQueryRequest(
            query="CANN verification before claiming completion",
            node_prefix="agent-engineering",
            navigation_only=True,
        )
    )
    assert scoped.cards[0].unit_id == "unit-superpowers-claim-evidence-scope"


@pytest.mark.tier0
def test_numeric_parameters_do_not_filter_out_relevant_knowledge() -> None:
    def unit(uid: str, title: str, body: str) -> GradedUnit:
        return parse_unit_text(
            _make_unit_md(uid, title=title, summary=title, body=body),
            node_path="operators/attention",
        )

    snapshot = build_frozen_snapshot(
        [
            unit("unit-mask", "Causal attention masks", "Check the mask before starting attention."),
            unit("unit-shapes", "Context 123456", "Benchmark length 234567 and tolerance 0.062500."),
            unit("unit-fault", "Runtime error 507015", "Diagnose a failed kernel before retrying."),
        ],
        keep_inline_bodies=True,
    )
    engine = create_read_engine(snapshot=snapshot)

    def ids(text: str) -> list[str]:
        result = engine.kb_query(KbQueryRequest(query=text, navigation_only=True))
        return [card.unit_id for card in result.cards]

    for parameter in (
        "--max-model-len 123456", "tokens=234567", "tolerance=0.062500",
        "tokens=507015", "tolerance=0.507015", "CANN 123456",
    ):
        assert "unit-mask" in ids(f"Causal attention masks {parameter}")
    for error in (
        "ErrCode=507015", "error code: 507015", "错误码：507015", "错误码为507015",
        "CANN 507015", "HCCL 507015", "算子报错 507015", "CANN error 507015",
    ):
        assert ids(f"attention masks {error} tokens=234567") == ["unit-fault"]
    assert ids("507015") == ["unit-fault"]


@pytest.mark.tier0
def test_unqualified_number_does_not_promote_unrelated_body_mentions() -> None:
    number = str(2**18)
    scope = "operators/layout"

    def unit(uid: str, title: str, body: str, path: str = scope) -> GradedUnit:
        return parse_unit_text(
            _make_unit_md(uid, title=title, summary="Read the local procedure.", body=body),
            node_path=path,
        )

    def scores(in_title: bool, *, prefix: str | None = None) -> dict[str, float]:
        # Keep document frequencies and lengths constant when moving the number.
        heading, detail = (number, "record") if in_title else ("record", number)
        snapshot = build_frozen_snapshot(
            [
                unit("unit-layout", "Window partitioning", "Check tile alignment."),
                unit("unit-related", "Window partitioning", f"See trace {number}."),
                unit("unit-trace", "Troubleshooting", f"Window trace {number}."),
                unit("unit-other", "Transport queues", f"See trace {number}."),
                unit("unit-runtime", f"Runtime fault {heading}", f"Inspect {detail}.", "runtime/errors"),
            ],
            keep_inline_bodies=True,
        )
        engine = create_read_engine(snapshot=snapshot, enable_session_dedup=False)
        result = engine.kb_query(
            KbQueryRequest(query=f"Window {number}", node_prefix=prefix, navigation_only=True)
        )
        return {card.unit_id: card.score for card in result.cards}

    plain, named = scores(False), scores(True)
    assert named["unit-other"] == plain["unit-other"]
    assert named["unit-runtime"] > plain["unit-runtime"]
    assert named["unit-related"] > plain["unit-related"]
    assert named["unit-trace"] > plain["unit-trace"]
    assert named["unit-layout"] > named["unit-other"]
    assert scores(False, prefix=scope) == scores(True, prefix=scope)


@pytest.mark.tier0
@pytest.mark.parametrize("active_mention", [False, True])
def test_deprecated_header_does_not_turn_a_number_into_a_runtime_filter(active_mention: bool) -> None:
    number = str(2**18)
    topic = _make_unit_md("unit-layout", title="Window partitioning")
    other = _make_unit_md("unit-transfer", title="Transfer queues", body=number if active_mention else "Queues.")
    retired = _make_unit_md(
        "unit-archived", title=f"Runtime fault {number}", status="deprecated", replaced_by=["unit-layout"]
    )
    snapshot = build_frozen_snapshot(
        [parse_unit_text(text, node_path="operators/layout") for text in (topic, other, retired)],
        keep_inline_bodies=True,
    )
    engine = create_read_engine(snapshot=snapshot)
    result = engine.kb_query(KbQueryRequest(query=f"Window CANN {number}", navigation_only=True))
    assert result.cards[0].unit_id == "unit-layout"
    assert all(card.unit_id != "unit-archived" for card in result.cards)


@pytest.fixture
def large_snapshot() -> FrozenKnowledgeSnapshot:
    subtrees = (
        "vllm-ascend/aclgraph/capture",
        "vllm-ascend/0day/qwen3-5",
        "operators/ascendc/tiling",
        "operators/fusion/matmul",
        "infer-core/kvcache/paged",
        "infer-observability/profiling/msprof",
        "infer-distributed/hccl/allreduce",
        "infer-ops-compat/aclnn/attention",
        "agent-engineering/orchestration/harness",
        "mindie-sd/dit/cache",
        "xllm/scheduler/prefill",
    )
    topic_terms = (
        ("aclgraph", "capture", "stream", "graph", "静态图"),
        ("hbm", "memory", "oom", "alignment", "显存"),
        ("tiling", "ub", "multibuffer", "ascendc", "算子"),
        ("matmul", "nz", "cube", "fp16", "bf16"),
        ("kvcache", "pagedattention", "block", "prefix", "缓存"),
        ("msprof", "timeline", "latency", "aicpu", "性能"),
        ("hccl", "allreduce", "allgather", "ring", "通信"),
        ("aclnn", "flashattention", "compat", "operator", "算子"),
        ("quant", "w8a8", "mxfp8", "modelslim", "量化"),
        ("prefill", "decode", "chunked", "scheduler", "吞吐"),
        ("precision", "nan", "overflow", "cast", "精度"),
    )
    socs = ("Ascend910_93", "Ascend910B", "Ascend910B4")

    units = []
    # 1 global _common L1 + 11 subtree L1s + 494 mixed L2/L3/L4 = 506 units total
    units.append(
        parse_unit_text(
            _make_unit_md(
                "unit-global-ascend-axiom",
                tier="L1",
                category="axiom",
                evidence_strength="hardware_spec",
                title="Global Ascend HBM and Alignment Axiom",
                conditions={"soc": list(socs)},
                keywords=["hbm", "alignment", "ascend"],
                body="Global hardware axiom covering 512-byte HBM alignment and stream sync.\n",
            ),
            node_path="_common",
        )
    )
    subtree_roots: list[str] = []
    for idx, subtree in enumerate(subtrees):
        top = subtree.split("/")[0]
        uid = f"unit-l1-base-{idx:02d}"
        subtree_roots.append(uid)
        units.append(
            parse_unit_text(
                _make_unit_md(
                    uid,
                    tier="L1",
                    category="axiom",
                    evidence_strength="software_contract",
                    title=f"Baseline Invariant for {subtree}",
                    conditions={"soc": [socs[idx % len(socs)]]},
                    keywords=list(topic_terms[idx]),
                    inherits_from=["unit-global-ascend-axiom"],
                    body=f"Baseline L1 invariant for {subtree} covering {' '.join(topic_terms[idx])}.\n",
                ),
                node_path=f"{top}/_common" if idx < 6 else subtree,
            )
        )

    for i in range(494):
        st_idx = i % len(subtrees)
        subtree = subtrees[st_idx]
        terms = topic_terms[st_idx]
        tier = "L2" if i % 4 != 3 else ("L3" if i % 8 == 3 else "L4")
        cat = {"L2": "sop", "L3": "workflow", "L4": "mutator"}[tier]
        strength = "reproduced_empirical" if tier != "L4" else "hypothesis"
        uid = f"unit-bench-{st_idx:02d}-{i:04d}"
        units.append(
            parse_unit_text(
                _make_unit_md(
                    uid,
                    tier=tier,
                    category=cat,
                    evidence_strength=strength,
                    title=f"{terms[0].title()} {terms[1]} tuning recipe {i}",
                    summary=f"Apply {terms[0]} and {terms[2]} optimization under {subtree}.",
                    conditions={"soc": [socs[i % len(socs)]]},
                    keywords=list(terms[:3]),
                    inherits_from=[subtree_roots[st_idx]],
                    body=(
                        f"Detailed Ascend guidance #{i} on {terms[0]} {terms[1]} {terms[2]} "
                        f"with {terms[3]} verification and DataCopyPad tiling analysis.\n"
                    ),
                ),
                node_path=subtree,
            )
        )

    assert len(units) == 506
    return build_frozen_snapshot(units, vocab=default_vocab_bundle(), keep_inline_bodies=True)


def _assemble_navigation_cards(response: KbQueryResponse, token_budget: int) -> KbQueryResponse:
    return assemble_query_response(
        intent="apply",
        mode="reuse",
        navigation_only=True,
        cards=response.cards,
        foundation_cards=response.foundation_cards,
        reference_cards=response.reference_cards,
        units=(),
        stripped_l3_ids=(),
        conditional_avoid=(),
        known_ref_hits=(),
        token_budget=token_budget,
        snapshot_digest=response.usage.snapshot_digest,
    )


@pytest.mark.tier1
def test_large_snapshot_round_trip_and_query_token_budget(large_snapshot: FrozenKnowledgeSnapshot) -> None:
    snap = large_snapshot
    payload = serialize_snapshot(snap)
    assert payload["schema"] == INDEX_SCHEMA_VERSION
    assert payload["unit_count"] == 506
    serialized_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(serialized_bytes) < 2 * 1024 * 1024, (
        f"Snapshot JSON too large: {len(serialized_bytes)} bytes"
    )

    deserialized = deserialize_snapshot(json.loads(serialized_bytes.decode("utf-8")), vocab=snap.vocab)
    assert deserialized.snapshot_digest == snap.snapshot_digest
    assert len(deserialized.units) == 506

    engine = KnowledgeEngine(SnapshotManager.from_snapshot(snap))
    req = KbQueryRequest(
        query="aclgraph 静态图 capture stream",
        conditions={"soc": "Ascend910_93"},
        navigation_only=True,
    )
    response = engine.kb_query(req)
    assert response.cards and response.budget_met
    assert 0 < response.usage.estimated_tokens <= 8_000

    complete = _assemble_navigation_cards(response, 8_000)
    exact_budget = complete.usage.estimated_tokens
    assembled = _assemble_navigation_cards(response, exact_budget)
    assert assembled.budget_met and not assembled.budget_excluded
    assert assembled.cards == response.cards
    assert assembled.foundation_cards == response.foundation_cards
    assert assembled.reference_cards == response.reference_cards
    assert assembled.usage.estimated_tokens == exact_budget

    trimmed = _assemble_navigation_cards(response, exact_budget - 1)
    assert trimmed.budget_met
    assert trimmed.usage.estimated_tokens <= exact_budget - 1
    assert len(trimmed.cards) + len(trimmed.foundation_cards) < len(assembled.cards) + len(assembled.foundation_cards)


@pytest.mark.tier1
def test_query_budget_matches_wire_for_nested_conditions_and_mixed_cards(
    large_snapshot: FrozenKnowledgeSnapshot,
) -> None:
    engine = KnowledgeEngine(SnapshotManager.from_snapshot(large_snapshot))
    req = KbQueryRequest(query="aclgraph 静态图 capture stream", navigation_only=True)
    response = engine.kb_query(req)
    card = replace(
        response.cards[0],
        title='切换"流"\\检查\nΔ',
        mismatched_conditions=MappingProxyType({
            "device": MappingProxyType({"expected": ("卡一", "卡二"), "observed": None}),
        }),
    )
    mixed = replace(response, cards=(card,), reference_cards=response.cards[1:3])
    complete = _assemble_navigation_cards(mixed, 8_000)
    assert complete.cards == (card,) and complete.reference_cards == mixed.reference_cards
    for result in (
        response, complete,
        _assemble_navigation_cards(mixed, complete.usage.estimated_tokens - 1),
        engine.kb_query(replace(req, navigation_only=False)),
    ):
        wire = json.dumps(to_json_compatible(result), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        assert result.usage.estimated_tokens == measure_response_tokens(result) == (len(wire) + 3) // 4


@pytest.mark.skipif(
    os.environ.get("MINDIE_KB_RUN_BENCHMARKS") != "1",
    reason="Set MINDIE_KB_RUN_BENCHMARKS=1 to measure the knowledge latency targets",
)
def test_large_snapshot_latency_benchmark(large_snapshot: FrozenKnowledgeSnapshot) -> None:
    snap = large_snapshot
    serialized_bytes = json.dumps(
        serialize_snapshot(snap), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    load_start = time.perf_counter()
    deserialize_snapshot(json.loads(serialized_bytes.decode("utf-8")), vocab=snap.vocab)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    assert load_ms < 250.0, f"Cold deserialize unexpectedly slow: {load_ms:.2f}ms"

    engine = KnowledgeEngine(SnapshotManager.from_snapshot(snap))
    req = KbQueryRequest(
        query="aclgraph 静态图 capture stream",
        conditions={"soc": "Ascend910_93"},
        navigation_only=True,
    )
    warm = engine.kb_query(req)
    query_times_ms: list[float] = []
    budget_times_ms: list[float] = []
    for _ in range(25):
        query_start = time.perf_counter()
        engine.kb_query(req)
        query_times_ms.append((time.perf_counter() - query_start) * 1000.0)

        budget_start = time.perf_counter()
        _assemble_navigation_cards(warm, 8_000)
        budget_times_ms.append((time.perf_counter() - budget_start) * 1000.0)

    median_query_ms = statistics.median(query_times_ms)
    assert median_query_ms < 1.5, (
        f"Hot kb_query median {median_query_ms:.3f}ms exceeded 1.5ms SLA "
        f"(min={min(query_times_ms):.3f}ms, p90={sorted(query_times_ms)[22]:.3f}ms)"
    )

    median_budget_ms = statistics.median(budget_times_ms)
    assert median_budget_ms < 0.5, (
        f"budget assemble_query_response median {median_budget_ms:.3f}ms exceeded 0.5ms SLA"
    )


@pytest.mark.tier1
def test_bidirectional_cjk_en_query_ancestor_conditions_batch_dedup_and_cold_readonly(
    tmp_path: Path,
) -> None:
    kb_root = tmp_path / "kb"
    release_sha = "2" * 64
    feeds_root = kb_root / "feeds" / "r" / release_sha[:16]
    staged_feed = tmp_path / "stage"
    local_root = kb_root / "local"
    (kb_root / "feeds").mkdir(parents=True, exist_ok=True)
    (kb_root / "feeds" / "active-pointer.json").write_text(
        json.dumps({"release_sha": release_sha, "release_dir": release_sha[:16], "corpus_version": "0.2.0"}),
        encoding="utf-8",
    )

    # 1. English HBM unit (to be recalled by Chinese query) + Chinese 静态图 unit (recalled by EN)
    _write_unit_file(
        staged_feed,
        "infer-core/memory",
        "unit-en-hbm-oom",
        _make_unit_md(
            "unit-en-hbm-oom",
            revision=1,
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="HBM Memory OOM Guard",
            conditions={"soc": ["Ascend910_93"]},
            body="Prevent HBM memory OOM by capping KV cache block reservations.\n",
        ),
    )
    _write_unit_file(
        staged_feed,
        "vllm-ascend/aclgraph",
        "unit-zh-static-graph",
        _make_unit_md(
            "unit-zh-static-graph",
            revision=1,
            tier="L2",
            category="sop",
            title="静态图捕获约束",
            conditions={"soc": ["Ascend910_93"]},
            inherits_from=["unit-en-hbm-oom"],
            body="在静态图捕获阶段禁止动态张量形状变更与同步拷贝。\n",
        ),
    )
    # Second child sharing the same L1 ancestor for batch kb_explain dedup verification
    _write_unit_file(
        staged_feed,
        "vllm-ascend/aclgraph",
        "unit-shared-child-two",
        _make_unit_md(
            "unit-shared-child-two",
            revision=1,
            tier="L2",
            category="sop",
            title="Second Capture Child",
            conditions={"soc": ["Ascend910_93"]},
            inherits_from=["unit-en-hbm-oom"],
            body="Second child sharing the HBM axiom.\n",
        ),
    )
    # Ancestor condition mismatch propagates to child whose own conditions are empty
    _write_unit_file(
        staged_feed,
        "vllm-ascend/a5",
        "unit-a5-parent-axiom",
        _make_unit_md(
            "unit-a5-parent-axiom",
            revision=1,
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="Ascend A5 Only Hardware Axiom",
            conditions={"soc": ["Ascend950"]},
            body="Only valid on Ascend950.\n",
        ),
    )
    _write_unit_file(
        staged_feed,
        "vllm-ascend/a5",
        "unit-child-inherits-a5",
        _make_unit_md(
            "unit-child-inherits-a5",
            revision=1,
            tier="L2",
            category="sop",
            title="Unconstrained Child Inheriting A5 Axiom",
            conditions={},
            inherits_from=["unit-a5-parent-axiom"],
            keywords=["a5special", "capture"],
            body="Child with empty conditions inheriting A5 parent.\n",
        ),
    )
    # Feed rev=3 vs local rev=1 with identical semantic_digest -> feed wins merge
    same_body = "Identical content upgraded upstream in feed.\n"
    _write_unit_file(
        staged_feed,
        "operators/fusion",
        "unit-feed-wins-merge",
        _make_unit_md("unit-feed-wins-merge", revision=3, title="Feed Wins", body=same_body),
    )
    _write_unit_file(
        local_root,
        "operators/fusion",
        "unit-feed-wins-merge",
        _make_unit_md("unit-feed-wins-merge", revision=1, title="Feed Wins", body=same_body),
    )

    compact_staged_corpus_dir(staged_feed, feeds_root)

    # Cold-start without snapshots/active-pointer.json MUST perform zero disk writes
    engine = create_read_engine(kb_root=kb_root)
    snap = engine.snapshot_manager.current()
    assert not (kb_root / "snapshots").exists()
    assert snap.units[snap.id_to_idx["unit-feed-wins-merge"]].source_layer == "feed"
    assert snap.units[snap.id_to_idx["unit-feed-wins-merge"]].revision == 3

    # Bidirectional CJK -> EN and EN -> CJK query recall
    zh_q = engine.kb_query(
        KbQueryRequest(query="显存不足", conditions={"soc": "Ascend910_93"})
    )
    assert any(c.unit_id == "unit-en-hbm-oom" for c in zh_q.cards)

    en_q = engine.kb_query(
        KbQueryRequest(query="aclgraph", conditions={"soc": "Ascend910_93"})
    )
    assert any(c.unit_id == "unit-zh-static-graph" for c in en_q.cards)

    # Ancestor condition mismatch excludes unconstrained child under intent="apply"
    anc_q = engine.kb_query(
        KbQueryRequest(query="a5special", conditions={"soc": "Ascend910_93"}, intent="apply")
    )
    assert "unit-child-inherits-a5" not in {c.unit_id for c in anc_q.cards}
    anc_exp = engine.kb_explain(
        KbExplainRequest(
            refs=("mindie://vllm-ascend/a5/unit-child-inherits-a5@1",),
            conditions={"soc": "Ascend910_93"},
            intent="apply",
        )
    )
    assert anc_exp.ready_to_apply is False
    assert anc_exp.units == ()
    assert anc_exp.unresolved[0]["error_code"] == "conditions_not_matched"

    # Batch kb_explain deduplicates shared ancestor & has zero _legacy_view
    batch_exp = engine.kb_explain(
        KbExplainRequest(
            refs=(
                "mindie://vllm-ascend/aclgraph/unit-zh-static-graph@1",
                "mindie://vllm-ascend/aclgraph/unit-shared-child-two@1",
            ),
            conditions={"soc": "Ascend910_93"},
        )
    )
    assert batch_exp.ready_to_apply is True
    assert [r.unit_id for r in batch_exp.requires] == ["unit-en-hbm-oom"]
    assert [u.unit_id for u in batch_exp.units] == [
        "unit-zh-static-graph",
        "unit-shared-child-two",
    ]
    assert not hasattr(batch_exp, "_legacy_view")
    assert not (kb_root / "snapshots").exists()


@pytest.mark.tier0
def test_v1_unit_status_migrates_only_when_absent() -> None:
    unit_id = "unit-aclgraph-capture-guard"
    node_path = "vllm-ascend/runtime"
    assert parse_unit_text(_make_unit_md(unit_id), node_path=node_path).status == "active"
    for raw_status in (None, "", "  ", False):
        document = _make_unit_md(unit_id, extra_frontmatter={"status": raw_status})
        with pytest.raises(UnitValidationError, match="Field 'status' is required"):
            parse_unit_text(document, node_path=node_path)
