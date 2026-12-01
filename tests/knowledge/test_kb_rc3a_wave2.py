# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RC3a Wave-2 business-guarding tests for mindie_agent.knowledge.

Covers:
1. PERF-005: Real kb_query serialized byte budget <= token_budget * 4 and budget_excluded <= 10 (<=10% budget).
2. URI normalization: mindie:// & nodes/ stripping, non-mindie/traversal rejection, 6-shape parse_ref().
3. Adaptive navigation_only: bool | None = None preserving exact 954 B MCP schema + _SessionDedupTracker.
4. kb distill quick CLI flags, mindie-distill-candidate/1 intake, MA-P0-05 corrupt local-registry.json -> StateCorruptError, REQ-026 project_path threading.
5. PERF-008 + MA-P0-01: 6 read-only KbStateStore getters zero-create + symlink event op_id fix.
6. sync.py: core.net integration (offline/CA/HTML interstitial), compact feeds/r/<sha16>, duplicate YAML key rejection, fail-closed missing SHA.
7. publish.py & git_host.py: corpora/corpus-manifest.json -> corpora/nodes/ (REQ-014), -c protocol.ext.allow=never -- (REQ-007), bounded 4 MiB HTTP response read (PERF-028).
8. knowledge/cli.py on core.cli_kit: zero raw stderr on --json errors, 15-key mindie.result/1, --schema, --input-file, unified exit codes (no exit 5).
9. PERF-009: PEP 562 lazy __getattr__ in mindie_agent.knowledge.__init__.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import json
import os
import shutil
import ssl
import sys
import tarfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.observability import register_diagnostic_sink, trace_operation
from mindie_agent.core.outcome import Deadline, EffectState, OutcomeState, StateCorruptError
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.api import (
    DistillMaterial,
    DistillProposal,
    KbExplainRequest,
    KbQueryRequest,
    UnitProvenance,
    UnitTriggers,
    generate_mcp_tool_schemas,
)
from mindie_agent.knowledge.cli import main as kb_cli_main
from mindie_agent.knowledge.distill import allows_publication, run_distill
from mindie_agent.knowledge.git_host import (
    BareGitPushAdapter,
    ForgeError,
    _git_ls_remote_head,
    _http_json,
)
from mindie_agent.knowledge.index import build_frozen_snapshot
from mindie_agent.knowledge.model import (
    UnitValidationError,
    _UniqueLoader,
    load_yaml_unique,
    parse_unit_text,
)
from mindie_agent.knowledge.publish import run_publish
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import resolve_active_feeds_root
from mindie_agent.knowledge.state_store import (
    KbStateStore,
    count_unresolved_intents_readonly,
    inspect_db_health,
)
from mindie_agent.knowledge.sync import run_sync
from mindie_agent.knowledge.uri import normalize_node_prefix, parse_ref, redirect_legacy_ref

REPO_ROOT = Path(__file__).resolve().parents[2]
_CANONICAL_ENVELOPE_KEYS = frozenset(
    {
        "schema",
        "outcome",
        "op_id",
        "submission",
        "is_error",
        "exit_code",
        "payload",
        "spill",
        "error_code",
        "message",
        "remediation",
        "input_repair",
        "reportable",
        "receipt_unconfirmed",
        "receipt_warning",
    }
)


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _make_unit_md(
    unit_id: str,
    *,
    revision: int = 1,
    tier: str = "L2",
    category: str = "sop",
    evidence_strength: str = "reproduced_empirical",
    title: str = "ACLGraph Capture SOP",
    summary: str = "Validate static shapes before aclgraph capture on Ascend910_93.",
    conditions: dict[str, Any] | None = None,
    keywords: list[str] | None = None,
    error_signatures: list[str] | None = None,
    inherits_from: list[str] | None = None,
    body: str = "## Procedure\n\nAlways warm up fixed shapes before capturing aclgraph on Ascend910_93.\n",
) -> str:
    fm: dict[str, Any] = {
        "schema": "mindie-graded-unit/1",
        "id": unit_id,
        "revision": revision,
        "tier": tier,
        "category": category,
        "evidence_strength": evidence_strength,
        "status": "active",
        "title": title,
        "summary": summary,
        "conditions": {"soc": ["Ascend910_93"]} if conditions is None else conditions,
        "triggers": {
            "error_signatures": error_signatures or [],
            "keywords": keywords or ["aclgraph", "capture"],
        },
        "inherits_from": inherits_from or [],
        "replaced_by": [],
        "provenance": {
            "source_type": "experiment",
            "source_locator": "ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
        },
    }
    if tier == "L4" and evidence_strength == "reproduced_empirical":
        fm["provenance"]["ablation_receipt"] = {
            "baseline_median": 10.0,
            "candidate_median": 8.5,
            "speedup_ratio": 1.18,
            "paired_rounds": 3,
        }
    return f"---\n{yaml.safe_dump(fm, sort_keys=False, allow_unicode=True)}---\n\n{body}"


def _write_mini_corpus(root: Path, *, unit_id: str = "unit-aclgraph-capture-guard") -> Path:
    (root / "nodes" / "vllm-ascend" / "aclgraph").mkdir(parents=True, exist_ok=True)
    (root / "vocab").mkdir(parents=True, exist_ok=True)
    (root / "evidence").mkdir(parents=True, exist_ok=True)
    (root / "corpus-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-corpus/3",
                "corpus_version": "0.2.99-wave2",
                "nodes_dir": "nodes",
                "vocab_dir": "vocab",
                "evidence_dir": "evidence",
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "vocab" / "vocab-manifest.json").write_text(
        json.dumps({"schema": "mindie-vocab/1", "version": "1.0.0"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "evidence" / "README.md").write_text("# Synthetic Evidence\n", encoding="utf-8", newline="\n")
    (root / "nodes" / "vllm-ascend" / "aclgraph" / f"{unit_id}.md").write_text(
        _make_unit_md(unit_id, revision=2),
        encoding="utf-8",
        newline="\n",
    )
    return root


def _build_tar_bundle(corpus_dir: Path, out_dir: Path, name: str = "corpora-bundle.tar.gz") -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / name
    with tarfile.open(tar_path, "w:gz") as tf:
        for path in sorted(corpus_dir.rglob("*")):
            if path.is_file():
                tf.add(path, arcname=path.relative_to(corpus_dir).as_posix())
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (out_dir / "SHA256SUMS").write_text(f"{sha}  {name}\n", encoding="utf-8", newline="\n")
    return tar_path, sha


def _run_git(cwd: Path, *args: str) -> str:
    git_bin = resolve_git()
    assert git_bin is not None
    res = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(cwd), *args),
            deadline=Deadline.from_timeout(30.0),
            env_overrides=(("GIT_TERMINAL_PROMPT", "0"),),
        )
    )
    assert res.outcome is OutcomeState.SUCCEEDED, res.stderr.decode("utf-8", errors="replace")
    return res.stdout.decode("utf-8", errors="replace").strip()


def _make_fake_gitleaks(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        script = dest_dir / "gitleaks.cmd"
        script.write_text(
            "@echo off\r\nif \"%1\"==\"version\" (\r\n  echo 8.30.1\r\n  exit /b 0\r\n)\r\nexit /b 0\r\n",
            encoding="utf-8",
        )
        return script
    script = dest_dir / "gitleaks"
    script.write_text(
        "#!/bin/sh\nif [ \"$1\" = \"version\" ]; then echo \"8.30.1\"; exit 0; fi\nexit 0\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


# ---------------------------------------------------------------------------
# 1. PERF-005: Real kb_query serialized byte budget & budget_excluded cap
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_perf005_kb_query_strict_token_budget_and_excluded_cap() -> None:
    """PERF-005: Serialized kb_query JSON MUST stay <= token_budget*4 and budget_excluded <= 10 (<=10% budget)."""
    units = [
        parse_unit_text(
            _make_unit_md(
                f"unit-aclgraph-capture-budget-item-{i:04d}",
                title=f"ACLGraph Capture Static Shape Guard Recipe #{i:04d}",
                summary=(
                    f"Recipe #{i:04d}: enforce static batch shapes and preallocated HBM workspace "
                    "buffers during ACLGraph capture on Ascend910_93."
                ),
                conditions={"soc": ["Ascend910_93"], "cann_version": ">=8.0"},
                keywords=["aclgraph", "capture", "static", "workspace"],
                body=f"Detailed ACLGraph capture procedure #{i:04d} for Ascend910_93.\n",
            ),
            node_path="vllm-ascend/aclgraph/capture",
        )
        for i in range(200)
    ]
    snap = build_frozen_snapshot(units, keep_inline_bodies=True)
    engine = create_read_engine(snapshot=snap)

    for budget in (256, 512, 1000, 2000, 4000, 8000):
        resp = engine.kb_query(
            KbQueryRequest(
                query="aclgraph capture static workspace",
                conditions={"soc": "Ascend910_93"},
                navigation_only=True,
                token_budget=budget,
            )
        )
        max_bytes = budget * 4
        serialized = json.dumps(
            _to_jsonable(resp), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        excl_bytes = json.dumps(
            list(resp.budget_excluded), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        assert len(resp.budget_excluded) <= 10, (
            f"budget={budget}: budget_excluded dumped {len(resp.budget_excluded)} refs (cap <= 10)"
        )
        if resp.budget_excluded:
            assert len(excl_bytes) <= int(max_bytes * 0.10), (
                f"budget={budget}: budget_excluded took {len(excl_bytes)} B > 10% of {max_bytes} B"
            )
        assert resp.budget_met is True, f"budget={budget}: cards should be prunable to fit {max_bytes} B"
        assert len(serialized) <= max_bytes, (
            f"PERF-005 blowout at token_budget={budget}: {len(serialized)} B > {max_bytes} B"
        )


# ---------------------------------------------------------------------------
# 2. URI normalization & 6-shape parse_ref()
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_uri_normalize_node_prefix_and_six_shape_parse_ref() -> None:
    """uri.py normalizes mindie:// & nodes/, rejects http(s)/file/traversal, and parses all 6 ref shapes."""
    assert normalize_node_prefix(None) is None
    assert normalize_node_prefix("   ") is None
    assert normalize_node_prefix("mindie://") is None
    assert normalize_node_prefix("mindie:///") is None
    assert normalize_node_prefix("mindie://vllm-ascend/aclgraph") == "vllm-ascend/aclgraph"
    assert normalize_node_prefix("MINDIE://VLLM-ASCEND/AclGraph/") == "vllm-ascend/aclgraph"
    assert normalize_node_prefix("nodes/vllm-ascend/aclgraph") == "vllm-ascend/aclgraph"
    assert normalize_node_prefix("mindie://nodes/vllm-ascend/aclgraph/") == "vllm-ascend/aclgraph"
    assert normalize_node_prefix("vllm-ascend\\aclgraph//capture") == "vllm-ascend/aclgraph/capture"

    for bad_prefix in (
        "http://example.com/vllm-ascend",
        "https://gitcode.com/Ascend/MindIE-Agent",
        "file:///etc/passwd",
        "ftp://host/nodes",
        "../etc",
        "vllm-ascend/../secret",
        "C:\\Users\\alice",
        "con",
        "vllm-ascend/aux",
        "_common/sub",
        "vllm-ascend/\x00bad",
    ):
        with pytest.raises(ValueError):
            normalize_node_prefix(bad_prefix)

    # Shape 1: Canonical URI
    p1 = parse_ref("mindie://vllm-ascend/aclgraph/unit-aclgraph-capture-guard@2")
    assert p1 is not None
    assert p1.unit_id == "unit-aclgraph-capture-guard"
    assert p1.revision == 2
    assert p1.requested_node_path == "vllm-ascend/aclgraph"
    assert p1.is_short_slug is False

    # Shape 2: Legacy flat /units/ URI
    redirected = redirect_legacy_ref("mindie://vllm-ascend/units/unit-aclgraph-capture-guard@2")
    p2 = parse_ref(redirected)
    assert p2 is not None
    assert p2.unit_id == "unit-aclgraph-capture-guard"
    assert p2.revision == 2
    assert p2.requested_node_path == "vllm-ascend"
    assert p2.is_short_slug is False

    # Shape 3: Bare corpus/unit path (with and without @rev)
    p3 = parse_ref("vllm-ascend/aclgraph/unit-aclgraph-capture-guard@2")
    assert p3 is not None
    assert p3.unit_id == "unit-aclgraph-capture-guard"
    assert p3.revision == 2
    assert p3.requested_node_path == "vllm-ascend/aclgraph"
    assert p3.is_short_slug is False

    p3b = parse_ref("vllm-ascend/aclgraph/unit-aclgraph-capture-guard")
    assert p3b is not None
    assert p3b.unit_id == "unit-aclgraph-capture-guard"
    assert p3b.revision is None
    assert p3b.requested_node_path == "vllm-ascend/aclgraph"
    assert p3b.is_short_slug is False

    # Shape 4: Repo nodes/...md path
    p4 = parse_ref("nodes/vllm-ascend/aclgraph/unit-aclgraph-capture-guard.md")
    assert p4 is not None
    assert p4.unit_id == "unit-aclgraph-capture-guard"
    assert p4.revision is None
    assert p4.requested_node_path == "vllm-ascend/aclgraph"
    assert p4.is_short_slug is False

    # Shape 5: Compact unit_id (with .md or @rev)
    p5 = parse_ref("unit-aclgraph-capture-guard.md")
    assert p5 is not None
    assert p5.unit_id == "unit-aclgraph-capture-guard"
    assert p5.revision is None
    assert p5.requested_node_path is None
    assert p5.is_short_slug is False

    # Shape 6: Short slug (scoped and unscoped)
    p6a = parse_ref("vllm-ascend/aclgraph-capture-guard")
    assert p6a is not None
    assert p6a.unit_id == "aclgraph-capture-guard"
    assert p6a.revision is None
    assert p6a.requested_node_path == "vllm-ascend"
    assert p6a.is_short_slug is True

    p6b = parse_ref("aclgraph-capture-guard")
    assert p6b is not None
    assert p6b.unit_id == "aclgraph-capture-guard"
    assert p6b.revision is None
    assert p6b.requested_node_path is None
    assert p6b.is_short_slug is True

    # Security / invalid refs strictly rejected
    for bad_ref in (
        "",
        "http://example.com/vllm-ascend/unit-abc@1",
        "https://example.com/vllm-ascend/unit-abc@1",
        "file:///etc/passwd",
        "../unit-abc@1",
        "mindie://../unit-abc@1",
        "vllm-ascend/../unit-abc",
        "con/unit-abc@1",
        "unit-abc@0",
        "unit-abc@-2",
        "bad_underscore@1",
        "unit-abc\x00@1",
    ):
        assert parse_ref(bad_ref) is None, f"Should have rejected {bad_ref!r}"


# ---------------------------------------------------------------------------
# 3. Adaptive navigation_only (954 B schema lock) + _SessionDedupTracker
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_adaptive_navigation_only_exact_954b_schema_and_session_dedup() -> None:
    """Adaptive navigation_only preserves exact 954 B MCP schema and deduplicates via _SessionDedupTracker."""
    # Exact 954 B MCP schema lock + default navigation_only=None
    default_req = KbQueryRequest(query="EZ9999")
    assert default_req.navigation_only is None

    kb_q_schema, kb_e_schema = generate_mcp_tool_schemas()
    q_bytes = json.dumps(kb_q_schema, separators=(",", ":")).encode("utf-8")
    e_bytes = json.dumps(kb_e_schema, separators=(",", ":")).encode("utf-8")
    assert len(q_bytes) == 526
    assert len(e_bytes) == 428
    assert len(q_bytes) + len(e_bytes) == 954

    u_l1 = parse_unit_text(
        _make_unit_md(
            "unit-hbm-align-axiom",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="Ascend HBM 512B Alignment Axiom",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["hbm", "alignment"],
            body="All Ascend910_93 HBM workspaces require 512-byte alignment.\n",
        ),
        node_path="_common",
    )
    u_ez = parse_unit_text(
        _make_unit_md(
            "unit-ez9999-launch-blocking",
            tier="L2",
            category="sop",
            title="Fix EZ9999 Stream Capture Launch Blocking",
            conditions={"soc": ["Ascend910_93"]},
            error_signatures=["EZ9999"],
            keywords=["ez9999", "launchblocking", "capture"],
            inherits_from=["unit-hbm-align-axiom"],
            body="Unset ASCEND_LAUNCH_BLOCKING=1 before capturing ACLGraph streams.\n",
        ),
        node_path="vllm-ascend/aclgraph",
    )
    u_amb1 = parse_unit_text(
        _make_unit_md(
            "unit-alpha-shared-guard",
            tier="L2",
            category="sop",
            title="Alpha PerfTune Shared Guard",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["perftune", "sharedguard"],
            body="Alpha performance tuning SOP for shared guard.\n",
        ),
        node_path="vllm-ascend/perf",
    )
    u_amb2 = parse_unit_text(
        _make_unit_md(
            "unit-beta-shared-guard",
            tier="L2",
            category="sop",
            title="Beta PerfTune Shared Guard",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["perftune", "sharedguard"],
            body="Beta performance tuning SOP for shared guard.\n",
        ),
        node_path="vllm-ascend/perf",
    )
    u_l3 = parse_unit_text(
        _make_unit_md(
            "unit-l3-only-workflow",
            tier="L3",
            category="workflow",
            title="End-to-End L3OnlyUnique Workflow",
            conditions={"soc": ["Ascend910_93"]},
            keywords=["l3onlyunique"],
            body="Full L3 multi-stage workflow.\n",
        ),
        node_path="vllm-ascend/workflows",
    )
    u_a5 = parse_unit_text(
        _make_unit_md(
            "unit-a5-only-mismatch",
            tier="L2",
            category="sop",
            title="Ascend950 A5MismatchUnique SOP",
            conditions={"soc": ["Ascend950"]},
            keywords=["a5mismatchunique"],
            body="Ascend950 specific guidance.\n",
        ),
        node_path="vllm-ascend/a5",
    )

    snap = build_frozen_snapshot([u_l1, u_ez, u_amb1, u_amb2, u_l3, u_a5], keep_inline_bodies=True)
    stateless_engine = create_read_engine(snapshot=snap)

    # 1. Targeted unambiguous L2 hit with default navigation_only=None -> inline expansion!
    r_hit = stateless_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"})
    )
    assert r_hit.navigation_only is False
    assert any(c.unit_id == "unit-ez9999-launch-blocking" for c in r_hit.cards)
    expanded_ids = {u.unit_id for u in r_hit.units}
    assert "unit-ez9999-launch-blocking" in expanded_ids
    assert "unit-hbm-align-axiom" in expanded_ids

    # 2. Targeted unambiguous hit with omitted conditions (unknown) -> expands with ready_to_apply=False
    r_unk = stateless_engine.kb_query(KbQueryRequest(query="EZ9999"))
    assert r_unk.navigation_only is False
    ez_view = next(u for u in r_unk.units if u.unit_id == "unit-ez9999-launch-blocking")
    assert ez_view.applicability_state == "unknown"
    assert ez_view.ready_to_apply is False
    assert ez_view.route == "reference_only"
    assert "soc" in ez_view.missing_conditions

    # 3. Mismatch under intent='apply' -> NEVER auto-expands
    r_mm = stateless_engine.kb_query(
        KbQueryRequest(query="a5mismatchunique", conditions={"soc": "Ascend910_93"})
    )
    assert r_mm.units == ()
    assert r_mm.navigation_only is True

    # 4. Ambiguous broad query -> stays cards-only
    r_broad = stateless_engine.kb_query(
        KbQueryRequest(query="perftune sharedguard", conditions={"soc": "Ascend910_93"})
    )
    assert r_broad.units == ()
    assert r_broad.navigation_only is True
    assert len(r_broad.cards) == 2

    # 5. Explicit navigation_only=True, small budget <2048, and L3 top hit -> stay cards-only
    r_strict = stateless_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"}, navigation_only=True)
    )
    assert r_strict.units == () and r_strict.navigation_only is True

    r_small = stateless_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"}, token_budget=1024)
    )
    assert r_small.units == () and r_small.navigation_only is True

    r_l3 = stateless_engine.kb_query(
        KbQueryRequest(query="l3onlyunique", conditions={"soc": "Ascend910_93"})
    )
    assert r_l3.units == () and r_l3.navigation_only is True

    # 6. _SessionDedupTracker via create_read_engine(..., enable_session_dedup=True)
    dedup_engine = create_read_engine(snapshot=snap, enable_session_dedup=True)

    # Cards-only call must NOT mark units as delivered
    c1 = dedup_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"}, navigation_only=True)
    )
    assert c1.units == ()

    # First adaptive call delivers full bodies and registers them in session tracker
    c2 = dedup_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"})
    )
    assert "unit-ez9999-launch-blocking" in {u.unit_id for u in c2.units}

    # Repeated call skips re-sending already delivered bodies and reports them in known_ref_hits
    c3 = dedup_engine.kb_query(
        KbQueryRequest(query="EZ9999", conditions={"soc": "Ascend910_93"})
    )
    assert c3.units == ()
    assert any("unit-ez9999-launch-blocking@1" in ref for ref in c3.known_ref_hits)

    # Anti-compaction escape hatch on kb_explain: explicit target ref is STILL delivered,
    # while transitive L1 prerequisite is deduplicated via session tracker!
    e1 = dedup_engine.kb_explain(
        KbExplainRequest(
            refs=("ez9999-launch-blocking",),
            conditions={"soc": "Ascend910_93"},
        )
    )
    assert [u.unit_id for u in e1.units] == ["unit-ez9999-launch-blocking"]
    assert e1.requires == ()
    assert any("unit-hbm-align-axiom@1" in ref for ref in e1.known_ref_hits)
    assert any(rel.requested == "ez9999-launch-blocking" for rel in e1.relocated_refs)

    # 4-tier fuzzy resolution: ambiguous short slug & not_found suggestions
    e_amb = dedup_engine.kb_explain(
        KbExplainRequest(refs=("shared-guard",), conditions={"soc": "Ascend910_93"})
    )
    assert e_amb.units == ()
    assert e_amb.unresolved[0]["error_code"] == "ambiguous_ref"
    assert len(e_amb.unresolved[0]["candidates"]) == 2

    e_miss = dedup_engine.kb_explain(
        KbExplainRequest(refs=("unit-nonexistent-ez9999-xyz",), conditions={"soc": "Ascend910_93"})
    )
    assert e_miss.unresolved[0]["error_code"] == "not_found"
    assert len(e_miss.unresolved[0].get("suggestions", ())) >= 1


# ---------------------------------------------------------------------------
# 4. kb distill quick flags, mindie-distill-candidate/1, MA-P0-05 & REQ-026
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_distill_quick_flags_candidate_v1_corrupt_registry_and_req026(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """kb distill quick CLI flags, mindie-distill-candidate/1, StateCorruptError on corrupt registry, and REQ-026."""
    kb_root = tmp_path / "kb"
    cfg_home = tmp_path / "cfg"
    ws = tmp_path / "workspace"
    other_ws = tmp_path / "other_workspace"
    ws.mkdir()
    other_ws.mkdir()

    # A. Missing consent on quick distill -> unified exit 10 (NOT legacy exit 5) + mindie.result/1 on stdout
    rc_denied = kb_cli_main(
        [
            "distill",
            "--title",
            "ACLGraph fails when ASCEND_LAUNCH_BLOCKING=1",
            "--observation",
            "Hit RTS 161001 stream capture violation on Ascend910_93.",
            "--root-cause",
            "ASCEND_LAUNCH_BLOCKING=1 injects synchronous waits into capture stream.",
            "--fix",
            "Unset ASCEND_LAUNCH_BLOCKING or set it to 0 during graph capture.",
            "--domain",
            "vllm-ascend/aclgraph",
            "--workspace-root",
            str(ws),
            "--kb-root",
            str(kb_root),
            "--config-home",
            str(cfg_home),
            "--json",
        ]
    )
    cap_denied = capsys.readouterr()
    assert rc_denied == 10
    assert cap_denied.err == ""
    env_denied = json.loads(cap_denied.out)
    assert env_denied["schema"] == "mindie.result/1"
    assert env_denied["exit_code"] == 10

    # Authorize workspace and run quick-flag distill -> written, then repeat -> noop
    write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)
    evidence = ws / "capture-trials.txt"
    evidence.write_text(
        "Capture reproduced RTS 161001 in three trials with ASCEND_LAUNCH_BLOCKING=1. "
        "All three trials passed with ASCEND_LAUNCH_BLOCKING=0.\n",
        encoding="utf-8",
    )
    quick_argv = [
        "distill",
        "--title",
        "ACLGraph fails when ASCEND_LAUNCH_BLOCKING=1",
        "--observation",
        "Hit RTS 161001 stream capture violation on Ascend910_93.",
        "--root-cause",
        "ASCEND_LAUNCH_BLOCKING=1 injects synchronous waits into capture stream.",
        "--fix",
        "Unset ASCEND_LAUNCH_BLOCKING or set it to 0 during graph capture.",
        "--domain",
        "vllm-ascend/aclgraph",
        "--conditions",
        '{"soc": ["Ascend910_93"]}',
        "--error-code",
        "161001",
        "--evidence",
        str(evidence),
        "--workspace-root",
        str(ws),
        "--kb-root",
        str(kb_root),
        "--config-home",
        str(cfg_home),
        "--json",
    ]
    rc_ok = kb_cli_main(quick_argv)
    cap_ok = capsys.readouterr()
    assert rc_ok == 0, cap_ok.out + cap_ok.err
    assert cap_ok.err == ""
    env_ok = json.loads(cap_ok.out)
    assert env_ok["schema"] == "mindie.result/1"
    assert env_ok["payload"]["action"] == "written"
    assert env_ok["payload"]["model_calls"] == 0
    assert len(env_ok["payload"]["written_refs"]) == 1

    rc_noop = kb_cli_main(quick_argv)
    cap_noop = capsys.readouterr()
    assert rc_noop == 0
    env_noop = json.loads(cap_noop.out)
    assert env_noop["payload"]["action"] == "noop"

    # B. mindie-distill-candidate/1 intake via --input-file (with UTF-8 BOM!)
    cand_file = tmp_path / "candidate.json"
    candidate_doc = {
        "schema": "mindie-distill-candidate/1",
        "exp_id": "exp_fia_001",
        "campaign_id": "camp_decode_001",
        "title": "Enable FIA V2 split-KV on A3 for 1.18x decode speedup",
        "domain": "vllm-ascend/attention",
        "tier": "L4",
        "verdict": "supported",
        "conditions": {"soc": ["Ascend910_93"], "framework": "vllm-ascend>=0.9.0"},
        "fingerprint": {
            "source_digest": "sha256:0123456789abcdef",
            "git_head": "abcdef1234567",
            "config_key": "fia-v2-splitkv",
        },
        "ablation_receipt": {
            "baseline_median": 42.1,
            "candidate_median": 35.6,
            "speedup_ratio": 1.182,
            "paired_rounds": 3,
            "ci_lower_ratio": 1.14,
        },
        "observation": "Decode TPOT dropped from 42.1 ms to 35.6 ms at batch=32.",
        "root_cause": "Default FIA kernel leaves vector cores underutilized on long KV.",
        "fix": "Set VLLM_ASCEND_FIA_SPLIT_KV=1 for decode phase on Ascend910_93.",
        "evidence_refs": ["exp_fia_001/ablation.json"],
    }
    cand_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(candidate_doc).encode("utf-8"))
    rc_cand = kb_cli_main(
        [
            "distill",
            "--input-file",
            str(cand_file),
            "--workspace-root",
            str(ws),
            "--kb-root",
            str(kb_root),
            "--config-home",
            str(cfg_home),
            "--json",
        ]
    )
    cap_cand = capsys.readouterr()
    assert rc_cand == 0, cap_cand.out + cap_cand.err
    env_cand = json.loads(cap_cand.out)
    assert env_cand["payload"]["action"] == "written"
    written_l4_files = list((kb_root / "local" / "nodes" / "vllm-ascend" / "attention").glob("unit-*.md"))
    assert len(written_l4_files) == 1
    parsed_l4 = parse_unit_text(written_l4_files[0].read_text(encoding="utf-8"), node_path="vllm-ascend/attention")
    assert parsed_l4.tier == "L4"
    assert parsed_l4.category == "mutator"
    assert parsed_l4.provenance.ablation_receipt is not None

    # C. MA-P0-05: Corrupt local-registry.json -> Loud Fail StateCorruptError WITHOUT overwriting disk!
    registry_path = kb_root / "local" / "local-registry.json"
    corrupt_bytes = b"{corrupt-local-registry-never-overwrite"
    registry_path.write_bytes(corrupt_bytes)

    mat = DistillMaterial(
        kind="diagnosis",
        outcome="verified",
        source_locator="ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
        content="Verified fix.",
    )
    prop = DistillProposal(
        unit_id="unit-after-corrupt-registry",
        node_path="vllm-ascend/aclgraph",
        tier="L2",
        category="sop",
        evidence_strength="reproduced_empirical",
        title="Guard After Corrupt Registry",
        summary="Should never overwrite corrupt local-registry.json.",
        conditions={"soc": ["Ascend910_93"]},
        triggers=UnitTriggers(keywords=("aclgraph",)),
        inherits_from=(),
        provenance=UnitProvenance(
            source_type="diagnosis",
            source_locator="ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
        ),
        body="## Procedure\n\nAlways inspect corrupt local-registry.json before overwriting.\n",
    )
    with pytest.raises(StateCorruptError) as corrupt_exc:
        run_distill(
            task_state="completed",
            workspace_root=ws,
            materials=(mat,),
            proposal=prop,
            kb_root=kb_root,
            config_home=cfg_home,
        )
    assert corrupt_exc.value.error_code == "STATE_CORRUPT"
    assert corrupt_exc.value.effect_state is EffectState.NOT_APPLIED
    assert corrupt_exc.value.retryable is False
    assert registry_path.read_bytes() == corrupt_bytes

    # D. REQ-026: project_path threading in allows_publication & run_publish
    write_consent(tier=ConsentTier.CONTRIBUTE_KB, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)
    c_none = allows_publication("https://gitcode.com/Ascend/MindIE-Agent.git", config_home=cfg_home)
    assert c_none.allowed is False and "project_path_required" in c_none.reason

    c_other = allows_publication(
        "https://gitcode.com/Ascend/MindIE-Agent.git", project_path=other_ws, config_home=cfg_home
    )
    assert c_other.allowed is False and "project_root_not_authorized" in c_other.reason

    c_ws = allows_publication(
        "https://gitcode.com/Ascend/MindIE-Agent.git", project_path=ws, config_home=cfg_home
    )
    assert c_ws.allowed is True

    p_none = run_publish(
        target_repo="https://gitcode.com/Ascend/MindIE-Agent.git",
        kb_root=kb_root,
        config_home=cfg_home,
    )
    assert not p_none.ok and p_none.error_code == "consent_denied"
    assert "project_path_required" in p_none.message

    p_other = run_publish(
        target_repo="https://gitcode.com/Ascend/MindIE-Agent.git",
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=other_ws,
    )
    assert not p_other.ok and p_other.error_code == "consent_denied"
    assert "project_root_not_authorized" in p_other.message


# ---------------------------------------------------------------------------
# 5. PERF-008 + MA-P0-01: state_store.py zero-create getters & op_id fix
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_state_store_readonly_zero_create_and_symlink_op_id(
    tmp_path: Path,
) -> None:
    """PERF-008: 6 read-only KbStateStore getters create ZERO files; MA-P0-01: symlink event passes real op_id."""
    missing_dir = tmp_path / "never_created_kb"
    db_path = missing_dir / "kb-state.sqlite3"
    store = KbStateStore(db_path)

    assert store.query_rejected("sha256:abc") == ()
    assert store.list_recent_rejected() == ()
    assert store.get_publish_intent("pub-missing") is None
    assert store.list_unresolved_intents() == ()
    assert store.get_unit_origin("unit-missing") is None
    assert store.get_sync_backoff() is None

    assert not missing_dir.exists()
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()

    # Initialize the store and read it back with writes to the database disabled.
    store.initialize()
    store.record_rejected(
        scope_digest="sha256:abc",
        summary="Bad knob",
        conditions={"soc": "Ascend910_93"},
        reason="regressed",
    )
    store.create_publish_intent(
        batch_id="pub-1",
        target_repo="https://gitcode.com/Ascend/MindIE-Agent.git",
        forge="gitcode",
        branch_name="contrib/pub-1",
        base_branch="main",
        expected_head="a" * 40,
        manifest_sha256="b" * 64,
    )
    store.record_unit_origin("unit-alpha", "local-only")
    store.set_sync_backoff({"failures": 1, "next_delay_s": 60})

    before_read = {path.name: path.read_bytes() for path in missing_dir.iterdir()}
    db_path.chmod(0o444)
    try:
        (rejection,) = store.query_rejected("sha256:abc")
        assert rejection.summary == "Bad knob" and rejection.reason == "regressed"
        assert store.list_recent_rejected() == (rejection,)
        (intent,) = store.list_unresolved_intents()
        assert intent.expected_head == "a" * 40
        assert store.get_publish_intent("pub-1") == intent
        assert store.get_unit_origin("unit-alpha") == "local-only"
        assert store.get_sync_backoff() == {"failures": 1, "next_delay_s": 60}
        assert count_unresolved_intents_readonly(db_path) == 1
        assert {path.name: path.read_bytes() for path in missing_dir.iterdir()} == before_read
    finally:
        db_path.chmod(0o644)

    # MA-P0-01: inspect_db_health symlink event MUST NOT pass "warning" as op_id
    target_file = tmp_path / "real.sqlite3"
    target_file.write_bytes(b"abc")
    sym_db = tmp_path / "symlink.sqlite3"
    sym_db.symlink_to(target_file)

    captured_events: list[tuple[str, str, tuple[tuple[str, str], ...]]] = []

    def _sink(kind: str, op_id: str, fields: tuple[tuple[str, str], ...]) -> None:
        captured_events.append((kind, op_id, fields))

    register_diagnostic_sink(_sink)
    try:
        with trace_operation("kb.doctor", surface="cli", op_id="op_kb_symlink_01"):
            health, detail = inspect_db_health(sym_db)
        assert (health, detail) == ("corrupt", "symlink_disallowed")
        inspect_db_health(sym_db)
    finally:
        register_diagnostic_sink(None)

    assert len(captured_events) == 2
    assert captured_events[0][0] == "kb.state_store.symlink_disallowed"
    assert captured_events[0][1] == "op_kb_symlink_01"
    assert captured_events[1][1] != "warning"
    assert bool(captured_events[1][1])


# ---------------------------------------------------------------------------
# 6. sync.py: core.net, compact feeds/r/<sha16>, YAML validation
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_sync_installs_compact_release_and_rejects_missing_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install a real corpus under its compact release path and validate sync inputs."""
    # PERF-011: _UniqueLoader inherits CSafeLoader when available and still rejects duplicate keys
    if hasattr(yaml, "CSafeLoader"):
        assert issubclass(_UniqueLoader, yaml.CSafeLoader)
    with pytest.raises(UnitValidationError, match="duplicate YAML key"):
        load_yaml_unique("a: 1\na: 2\n")

    corpus_dir = _write_mini_corpus(tmp_path / "corpus")
    bundle_dir = tmp_path / "bundle"
    tar_path, tar_sha = _build_tar_bundle(corpus_dir, bundle_dir)

    kb_root = tmp_path / "kb"
    rc = run_sync(kb_root=kb_root, offline_bundle=tar_path)
    assert rc.ok is True, f"{rc.error_code}: {rc.message}"
    assert rc.unit_count == 1
    short_dir = kb_root / "feeds" / "r" / tar_sha[:16]
    assert short_dir.is_dir(), f"Expected compact release dir {short_dir}"
    resolved_root, resolved_sha, _ = resolve_active_feeds_root(kb_root, allow_env_override=False)
    assert resolved_root == short_dir
    assert resolved_sha == tar_sha
    response = create_read_engine(kb_root=kb_root).kb_query(
        KbQueryRequest(query="aclgraph", navigation_only=True)
    )
    assert [(card.unit_id, card.revision) for card in response.cards] == [
        ("unit-aclgraph-capture-guard", 2)
    ]

    # Fail-closed when sibling SHA256SUMS exists but omits bundle filename
    (bundle_dir / "SHA256SUMS").write_text("a" * 64 + "  other-file.tar.gz\n", encoding="utf-8")
    rc_missing_sha = run_sync(kb_root=kb_root, offline_bundle=tar_path)
    assert rc_missing_sha.ok is False

    # Restore SHA256SUMS and verify MINDIE_OFFLINE blocks outbound bundle_url with 0 network calls
    (bundle_dir / "SHA256SUMS").write_text(f"{tar_sha}  {tar_path.name}\n", encoding="utf-8")
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    rc_offline = run_sync(kb_root=kb_root, bundle_url="https://127.0.0.1:1/corpora-bundle.tar.gz")
    assert rc_offline.ok is False
    assert rc_offline.error_code == "INCOMPLETE_AIRGAP_BUNDLE"
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)


@pytest.mark.tier1
def test_sync_tls_custom_ca_and_html_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openssl_bin = shutil.which("openssl")
    if openssl_bin is None and not (os.environ.get("CI") or sys.platform.startswith("linux")):
        pytest.skip("openssl executable required for local TLS")
    assert openssl_bin is not None, "openssl executable required for local TLS in CI and on Linux"

    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    corpus = _write_mini_corpus(tmp_path / "corpus")
    tar_path, tar_sha = _build_tar_bundle(corpus, tmp_path / "bundle")
    openssl_config = tmp_path / "openssl.cnf"
    openssl_config.write_text("[req]\ndistinguished_name = dn\n[dn]\n", encoding="utf-8", newline="\n")
    cert_file = tmp_path / "server.pem"
    key_file = tmp_path / "server.key"
    gen = run_owned(ProcessSpec(
        argv=(
            openssl_bin,
            "req",
            "-config",
            str(openssl_config),
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_file),
            "-out",
            str(cert_file),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ),
        deadline=Deadline.from_timeout(30),
    ))
    assert gen.outcome is OutcomeState.SUCCEEDED, gen.stderr.decode(errors="replace")

    bundle_bytes = tar_path.read_bytes()
    sums_bytes = f"{tar_sha}  corpora-bundle.tar.gz\n".encode()
    html_interstitial = b"<!DOCTYPE html><html><head><title>SSO Login</title></head><body>Sign in</body></html>"

    class _SyncTlsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/corpora-bundle.tar.gz":
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.end_headers()
                self.wfile.write(bundle_bytes)
            elif self.path == "/SHA256SUMS":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(sums_bytes)
            elif self.path == "/html-spoofed.tar.gz":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(html_interstitial)
            elif self.path == "/html-sums":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(html_interstitial)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SyncTlsHandler)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    server.socket = srv_ctx.wrap_socket(server.socket, server_side=True)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MINDIE_CA_BUNDLE", str(cert_file))
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        kb_tls = tmp_path / "kb_tls"
        rc_https = run_sync(
            kb_root=kb_tls,
            bundle_url=f"https://127.0.0.1:{port}/corpora-bundle.tar.gz",
            sha256sums_url=f"https://127.0.0.1:{port}/SHA256SUMS",
        )
        assert rc_https.ok is True, f"MINDIE_CA_BUNDLE sync failed: {rc_https.error_code}: {rc_https.message}"
        assert rc_https.unit_count == 1

        # Spoofed octet-stream HTML interstitial -> GITCODE_RELEASE_BLOCKED
        rc_html_bin = run_sync(
            kb_root=kb_tls,
            bundle_url=f"https://127.0.0.1:{port}/html-spoofed.tar.gz",
            expected_sha256=tar_sha,
        )
        assert rc_html_bin.ok is False
        assert rc_html_bin.error_code == "GITCODE_RELEASE_BLOCKED"

        # HTML interstitial on SHA256SUMS -> GITCODE_RELEASE_BLOCKED
        rc_html_sums = run_sync(
            kb_root=kb_tls,
            bundle_url=f"https://127.0.0.1:{port}/corpora-bundle.tar.gz",
            sha256sums_url=f"https://127.0.0.1:{port}/html-sums",
        )
        assert rc_html_sums.ok is False
        assert rc_html_sums.error_code == "GITCODE_RELEASE_BLOCKED"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 7. REQ-014 (corpora/nodes/), REQ-007 (git RCE guards), PERF-028 (4 MiB cap)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_publish_corpora_subdir_git_rce_guards_and_git_host_4mib_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """publish.py targets corpora/nodes/ (REQ-014), blocks git option/ext:: RCE (REQ-007), git_host caps HTTP at 4 MiB (PERF-028)."""
    kb_root = tmp_path / "kb"
    cfg_home = tmp_path / "cfg"
    ws = tmp_path / "ws"
    ws.mkdir()
    write_consent(tier=ConsentTier.CONTRIBUTE_KB, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)

    # REQ-007: Reject leading '-' and 'ext::' in target_repo and base_branch
    for bad_repo in ("--upload-pack=touch /tmp/pwn", "-u touch /tmp/pwn", "ext::sh -c id"):
        assert allows_publication(bad_repo, project_path=ws, config_home=cfg_home).allowed is False

    # Seed a single-repo bare remote with corpora/corpus-manifest.json
    bare_remote = tmp_path / "single-repo.git"
    bare_remote.mkdir()
    _run_git(bare_remote, "init", "--bare", "-b", "main")
    seed_repo = tmp_path / "seed"
    seed_repo.mkdir()
    _run_git(seed_repo, "init", "-b", "main")
    _run_git(seed_repo, "config", "user.name", "tester")
    _run_git(seed_repo, "config", "user.email", "tester@example.org")
    _run_git(seed_repo, "config", "commit.gpgsign", "false")
    (seed_repo / "README.md").write_text("# MindIE-Agent Single Repo\n", encoding="utf-8")
    _write_mini_corpus(seed_repo / "corpora", unit_id="unit-existing-base")
    _run_git(seed_repo, "add", "-A")
    _run_git(seed_repo, "commit", "-m", "init single-repo")
    _run_git(seed_repo, "remote", "add", "origin", str(bare_remote))
    _run_git(seed_repo, "push", "origin", "main")

    # Distill a contribute-eligible unit
    mat = DistillMaterial(
        kind="experiment",
        outcome="verified",
        source_locator="ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
        content="Verified single-repo publish.",
    )
    prop = DistillProposal(
        unit_id="unit-contrib-single-repo",
        node_path="vllm-ascend/aclgraph",
        tier="L2",
        category="sop",
        evidence_strength="reproduced_empirical",
        title="Single Repo Contrib Guard",
        summary="Publish into corpora/nodes/ when corpora/corpus-manifest.json exists.",
        conditions={"soc": ["Ascend910_93"]},
        triggers=UnitTriggers(keywords=("aclgraph",)),
        inherits_from=(),
        provenance=UnitProvenance(
            source_type="experiment",
            source_locator="ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
        ),
        body="## Procedure\n\nEnsure single-repo publishes land inside corpora/nodes/.\n",
    )
    rec = run_distill(
        task_state="completed",
        workspace_root=ws,
        materials=(mat,),
        proposal=prop,
        kb_root=kb_root,
        config_home=cfg_home,
    )
    assert rec.ok and rec.origin_tier == "contribute"

    gl_ok = _make_fake_gitleaks(tmp_path / "gl_ok")

    # REQ-007: Reject malicious base_branch without running git
    bad_branch_rc = run_publish(
        target_repo=str(bare_remote),
        base_branch="--upload-pack=id",
        forge="git",
        unit_ids=("unit-contrib-single-repo",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
        adapter=BareGitPushAdapter(),
        gitleaks_bin=gl_ok,
    )
    assert not bad_branch_rc.ok and bad_branch_rc.error_code == "invalid_branch_name"
    assert _run_git(bare_remote, "for-each-ref", "--format=%(refname)", "refs/heads") == "refs/heads/main"

    trace_path = tmp_path / "git-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace_path))

    pub_rc = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-single-repo",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
        adapter=BareGitPushAdapter(),
        gitleaks_bin=gl_ok,
    )
    assert pub_rc.ok is True, f"publish failed: {pub_rc.error_code}: {pub_rc.message}"

    # REQ-014: Published unit MUST land under corpora/nodes/, NOT root nodes/
    tree_files = set(_run_git(bare_remote, "ls-tree", "-r", "--name-only", pub_rc.branch_name).splitlines())
    assert "corpora/nodes/vllm-ascend/aclgraph/unit-contrib-single-repo.md" in tree_files
    assert "nodes/vllm-ascend/aclgraph/unit-contrib-single-repo.md" not in tree_files

    # Verify _git_ls_remote_head also passes protocol.ext.allow=never and '--'
    exists, sha = _git_ls_remote_head(str(bare_remote), pub_rc.branch_name, deadline=Deadline.from_timeout(15.0))
    assert exists and sha == _run_git(bare_remote, "rev-parse", pub_rc.branch_name)
    git_argvs = [
        event["argv"]
        for event in map(json.loads, trace_path.read_text(encoding="utf-8").splitlines())
        if event["event"] == "start"
    ]
    clone_argvs = [a for a in git_argvs if "clone" in a]
    ls_remote_argvs = [a for a in git_argvs if "ls-remote" in a]
    assert clone_argvs and ls_remote_argvs
    for argv in (*clone_argvs, *ls_remote_argvs):
        assert "protocol.ext.allow=never" in argv, f"REQ-007 missing protocol.ext.allow=never in {argv}"
        assert "--" in argv, f"REQ-007 missing '--' before positional args in {argv}"
        dd_idx = argv.index("--")
        repo_idx = argv.index(str(bare_remote))
        assert dd_idx < repo_idx, f"REQ-007 '--' must precede target_repo in {argv}"

    # PERF-028: git_host._http_json enforces bounded 4 MiB response cap
    huge_payload = b'{"data":"' + (b"x" * (4 * 1024 * 1024 + 4096)) + b'"}'

    class _HugeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(huge_payload)))
            self.end_headers()
            self.wfile.write(huge_payload)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = http.server.HTTPServer(("127.0.0.1", 0), _HugeHandler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(ForgeError, match=r"4\s*MiB|exceeds|limit|too large"):
            _http_json(
                "GET",
                f"http://127.0.0.1:{port}/huge",
                headers={},
                deadline=Deadline.from_timeout(10.0),
            )
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 8. knowledge/cli.py migrated onto core/cli_kit.py
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_kb_cli_kit_envelope_zero_stderr_schema_input_file_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """knowledge/cli.py emits canonical 15-key mindie.result/1, 0 raw stderr on --json errors, --schema, --input-file, and unified exit codes."""
    corpus_dir = _write_mini_corpus(tmp_path / "corpus")

    # 1. Zero raw stderr on unknown flag & missing required arg in --json mode
    rc_bad = kb_cli_main(["query", "aclgraph", "--bogus-unknown-flag", "--json"])
    cap_bad = capsys.readouterr()
    assert rc_bad == 2
    assert cap_bad.err == "", f"Raw stderr leaked in --json mode: {cap_bad.err!r}"
    env_bad = json.loads(cap_bad.out)
    assert _CANONICAL_ENVELOPE_KEYS.issubset(env_bad.keys())
    assert env_bad["schema"] == "mindie.result/1"
    assert env_bad["is_error"] is True
    assert env_bad["exit_code"] == 2
    assert env_bad["error_code"] == "INVALID_ARGUMENTS"
    assert len(env_bad["input_repair"]) >= 1

    rc_missing = kb_cli_main(["query", "--json"])
    cap_missing = capsys.readouterr()
    assert rc_missing == 2
    assert cap_missing.err == "", f"Raw stderr leaked on missing arg: {cap_missing.err!r}"
    env_missing = json.loads(cap_missing.out)
    assert env_missing["schema"] == "mindie.result/1"
    assert env_missing["is_error"] is True
    assert env_missing["exit_code"] == 2

    rc_bad_prefix = kb_cli_main(
        ["query", "aclgraph", "--node-prefix", "http://evil.example/x", "--feeds-root", str(corpus_dir), "--json"]
    )
    cap_bad_prefix = capsys.readouterr()
    assert rc_bad_prefix == 2
    assert cap_bad_prefix.err == ""
    env_bp = json.loads(cap_bad_prefix.out)
    assert env_bp["schema"] == "mindie.result/1" and env_bp["is_error"] is True

    # 2. Canonical 15-key mindie.result/1 envelope on success
    rc_q = kb_cli_main(["query", "aclgraph", "--feeds-root", str(corpus_dir), "--json"])
    cap_q = capsys.readouterr()
    assert rc_q == 0
    assert cap_q.err == ""
    env_q = json.loads(cap_q.out)
    assert _CANONICAL_ENVELOPE_KEYS.issubset(env_q.keys())
    assert env_q["schema"] == "mindie.result/1"
    assert env_q["outcome"] == "succeeded"
    assert env_q["is_error"] is False
    assert env_q["exit_code"] == 0
    assert env_q["payload"]["schema"] == "mindie-kb-query-result/3"
    assert len(env_q["payload"]["cards"]) == 1

    # 3. Zero-I/O --schema (top-level & leaf subcommands, unified exit codes without 5)
    for schema_argv, expected_flag in (
        (["--schema"], None),
        (["query", "--schema"], "--node-prefix"),
        (["distill", "--schema"], "--title"),
    ):
        rc_s = kb_cli_main(schema_argv)
        cap_s = capsys.readouterr()
        assert rc_s == 0
        assert cap_s.err == ""
        doc = json.loads(cap_s.out)
        assert doc["schema"] == "mindie-cli-schema/1"
        assert 5 not in doc["exit_codes"]
        if expected_flag is not None:
            all_flags = {f for opt in doc["options"] for f in opt.get("flags", ())}
            assert expected_flag in all_flags, f"{schema_argv} missing {expected_flag} in {all_flags}"

    # 4. --input-file flag-mapped defaults on kb query
    query_input = tmp_path / "query_input.json"
    query_input.write_text(
        json.dumps({"query": "aclgraph", "navigation_only": True}),
        encoding="utf-8",
    )
    rc_in = kb_cli_main(["query", "--input-file", str(query_input), "--feeds-root", str(corpus_dir), "--json"])
    cap_in = capsys.readouterr()
    assert rc_in == 0, cap_in.out + cap_in.err
    assert cap_in.err == ""
    env_in = json.loads(cap_in.out)
    assert env_in["schema"] == "mindie.result/1"
    assert env_in["payload"]["navigation_only"] is True
    assert env_in["payload"]["units"] == []
    assert len(env_in["payload"]["cards"]) == 1

    # 5. Unified exit code 10 (NOT legacy 5) on consent denied in kb publish
    rc_pub_denied = kb_cli_main(
        [
            "publish",
            "--target-repo",
            "https://gitcode.com/Ascend/MindIE-Agent.git",
            "--kb-root",
            str(tmp_path / "empty_kb"),
            "--config-home",
            str(tmp_path / "empty_cfg"),
            "--json",
        ]
    )
    cap_pub_denied = capsys.readouterr()
    assert rc_pub_denied == 10
    assert cap_pub_denied.err == ""
    env_pub = json.loads(cap_pub_denied.out)
    assert env_pub["schema"] == "mindie.result/1"
    assert env_pub["exit_code"] == 10


# ---------------------------------------------------------------------------
# 9. PERF-009: PEP 562 lazy __getattr__ in mindie_agent.knowledge.__init__
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_perf009_knowledge_init_pep562_lazy_imports() -> None:
    """PERF-009: import mindie_agent.knowledge MUST NOT eagerly import heavy submodules."""
    script = """
import sys
import mindie_agent.knowledge as kb

forbidden = (
    "mindie_agent.knowledge.sync",
    "mindie_agent.knowledge.publish",
    "mindie_agent.knowledge.distill",
    "mindie_agent.knowledge.query_engine",
    "mindie_agent.knowledge.git_host",
    "mindie_agent.knowledge.maintenance",
    "mindie_agent.knowledge.snapshot",
    "mindie_agent.knowledge.state_store",
    "sqlite3",
    "yaml",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported heavy modules on import mindie_agent.knowledge: {loaded}"

# Lazy PEP 562 resolution still works for public API
assert callable(kb.parse_ref)
assert kb.KbQueryRequest is not None
assert callable(kb.create_read_engine)
try:
    _ = kb._nonexistent_symbol_xyz
except AttributeError:
    pass
else:
    raise AssertionError("Expected AttributeError for unknown attribute")
print("LAZY_OK")
"""
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", script),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        deadline=Deadline.from_timeout(15),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
    assert proc.stdout.strip() == b"LAZY_OK"
