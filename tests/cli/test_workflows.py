# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

'Tests for L3 consolidated workflow orchestrator `mindie_agent/cli/workflows.py` (`S7`/`RT-06`).'

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.artifacts import RunArtifactRef, register_run_artifact
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.exp.api import ExperimentFingerprint, LoadedNativeLib, TrialMeasurement
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.knowledge.api import UNIT_SCHEMA_VERSION
from mindie_agent.knowledge.snapshot import build_snapshot, write_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_PATH = REPO_ROOT / "mindie_agent" / "cli" / "workflows.py"


def _seed_hbm_oom_kb(kb_root: Path, count: int = 5) -> Path:
    """Seed `count` real local graded KB units matching EA0000 / HBM OOM."""
    local_root = kb_root / "local"
    for idx in range(1, count + 1):
        uid = f"unit-hbm-oom-case-{idx}"
        fm = {
            "schema": UNIT_SCHEMA_VERSION,
            "id": uid,
            "revision": 1,
            "tier": "L2",
            "category": "sop",
            "evidence_strength": "reproduced_empirical",
            "title": f"EA0000 HBM OOM Mitigation Case {idx}",
            "summary": f"Fix Ascend EA0000 NPU out of memory during inference batching (case {idx}).",
            "conditions": {"soc": ["Ascend910_93"]},
            "triggers": {
                "keywords": ["EA0000", "hbm", "oom", "out of memory", "rtMalloc"],
                "error_signatures": ["EA0000", "107010"],
            },
            "provenance": {
                "source_type": "commit",
                "source_locator": f"vllm-ascend@deadbeef000{idx}:vllm_ascend/worker.py",
            },
        }
        body = f"## Fix {idx}\n\nLower max_num_seqs and verify PYTORCH_NPU_ALLOC_CONF for EA0000 HBM OOM.\n"
        md = f"---\n{yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip()}\n---\n\n{body}"
        out = local_root / "nodes" / "ascend" / "hbm" / f"{uid}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(md.encode("utf-8"))
    snap = build_snapshot(kb_root=kb_root)
    write_snapshot(snap, kb_root / "snapshots")
    return kb_root


def _seed_supported_experiment(
    tmp_path: Path,
    *,
    campaign_id: str = "camp-w3",
    exp_id: str = "exp-w3-001",
) -> tuple[Path, Path, Path, Path]:
    """Create a real ExperimentLedger + supported experiment + linked RunManifest artifact."""
    data_home = tmp_path / "data"
    db_path = data_home / "exp-ledger.sqlite3"
    ledger = ExperimentLedger(db_path=db_path, data_home=data_home)
    ledger.init_campaign(
        campaign_id,
        goal="Reduce decode TPOT on Ascend 910_93",
        metric_name="tpot_ms",
        direction="minimize",
        min_speedup_ratio=1.05,
        noise_margin=0.01,
    )

    pr_ab_doc = {
        "schema": "mindie-bench-pr-ab/1",
        "trials": [
            {"round_index": 1, "order": "AB", "baseline_metric": 20.0, "candidate_metric": 16.0, "card_seconds": 4.0},
            {"round_index": 2, "order": "BA", "baseline_metric": 20.2, "candidate_metric": 16.1, "card_seconds": 4.0},
            {"round_index": 3, "order": "AB", "baseline_metric": 19.9, "candidate_metric": 15.9, "card_seconds": 4.0},
        ],
    }
    pr_ab_path = tmp_path / "pr-ab.json"
    pr_ab_bytes = (json.dumps(pr_ab_doc, indent=2) + "\n").encode("utf-8")
    pr_ab_path.write_bytes(pr_ab_bytes)
    pr_ab_sha = hashlib.sha256(pr_ab_bytes).hexdigest()

    fp = ExperimentFingerprint(
        source_digest="sha256:" + "b" * 64,
        git_head="a" * 40,
        dirty=False,
        config_key="enable_fused_fa=true",
        loaded_so_sha256=(LoadedNativeLib(path="/usr/local/lib/libcustom.so", sha256="d" * 64),),
    )
    trials = tuple(
        TrialMeasurement(
            round_index=int(t["round_index"]),
            order=str(t["order"]),  # type: ignore[arg-type]
            baseline_metric=float(t["baseline_metric"]),
            candidate_metric=float(t["candidate_metric"]),
            card_seconds=float(t["card_seconds"]),
        )
        for t in pr_ab_doc["trials"]
    )
    rec = ledger.record_experiment(
        campaign_id,
        exp_id=exp_id,
        hypothesis="Enable fused FlashAttention kernel to cut decode TPOT by ~20%",
        fingerprint=fp,
        trials=trials,
        conditions={"soc": ["Ascend910_93"], "cann": ">=8.0"},
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
    )
    assert rec.record.gate_verdict.verdict == "supported"
    assert rec.record.gate_verdict.distill_ready is True

    register_run_artifact(
        exp_id,
        RunArtifactRef(
            kind="profiler_pr_ab",
            schema="mindie-bench-pr-ab/1",
            path=str(pr_ab_path),
            sha256=pr_ab_sha,
            created_at="2026-11-29T00:00:00Z",
            exp_id=exp_id,
        ),
        campaign_id=campaign_id,
        data_home=data_home,
    )
    return data_home, db_path, pr_ab_path, tmp_path / "workspace"


@pytest.mark.tier0
def test_workflows_module_size_budget_and_zero_l2_cycles() -> None:
    """`cli/workflows.py` exists, stays <=250 L, and introduces 0 L2 cross-edges."""
    assert WORKFLOWS_PATH.is_file(), f"Missing L3 orchestrator: {WORKFLOWS_PATH}"
    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    lines = lic_mod.strip_license_header(WORKFLOWS_PATH.read_text(encoding="utf-8")).splitlines()
    assert len(lines) <= 250, f"cli/workflows.py exceeded <=250 L business budget: {len(lines)} lines"

    # Confirm debugger/ and exp/ still have 0 direct imports into knowledge/
    for sub in ("debugger", "exp"):
        for py in (REPO_ROOT / "mindie_agent" / sub).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("mindie_agent.knowledge"), (
                        f"Forbidden L2 edge {py} -> {node.module}"
                    )


@pytest.mark.tier1
def test_dbg_triage_auto_matches_at_most_3_kb_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`dbg triage --json` enriches triage payload with <=3 real KB refs from local corpus without L2 edge."""
    data_home = tmp_path / "data"
    _seed_hbm_oom_kb(data_home / "kb", count=5)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))

    log_text = "[ERROR] 2026-11-29-10:00:01.000 [rank 0] EA0000 NPU out of memory: rtMalloc failed\n"
    rc = cli_main(["dbg", "triage", "--text", log_text, "--json"])
    captured = capsys.readouterr()

    assert rc == 0, f"dbg triage failed rc={rc} stderr={captured.err!r}"
    assert captured.err == ""
    env_obj = json.loads(captured.out)
    assert env_obj["schema"] == "mindie.result/1"
    payload = env_obj["payload"]
    assert payload["root_cause_category"] == "hbm_oom"
    matches = payload.get("kb_matches")
    assert isinstance(matches, list)
    assert 1 <= len(matches) <= 3, f"Expected 1..3 KB matches (capped at <=3), got {matches}"
    for m in matches:
        assert isinstance(m.get("ref"), str) and "@" in m["ref"]
        assert isinstance(m.get("unit_id"), str) and m["unit_id"].startswith("unit-hbm-oom-case-")
        assert isinstance(m.get("title"), str) and m["title"]


@pytest.mark.tier1
def test_exp_verify_validates_manifest_sha256_and_detects_tampering(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`exp verify --exp <id>` verifies linked RunManifest artifact SHA-256 + ledger verdict and fails closed on tamper."""
    data_home, db_path, pr_ab_path, _ = _seed_supported_experiment(tmp_path)
    monkeypatch.setenv("MINDIE_EXP_LEDGER", str(db_path))

    # 1. exp --schema exposes verify & promote-to-kb; subcommand --schema works zero-I/O
    rc_s = cli_main(["exp", "--schema"])
    schema_root = json.loads(capsys.readouterr().out)
    assert rc_s == 0
    assert "verify" in schema_root["subcommands"]
    assert "promote-to-kb" in schema_root["subcommands"]

    rc_vs = cli_main(["exp", "verify", "--schema"])
    assert rc_vs == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "mindie-cli-schema/1"

    # 2. Clean verify passes (rc=0)
    rc_ok = cli_main(
        [
            "exp",
            "verify",
            "--exp",
            "exp-w3-001",
            "--campaign",
            "camp-w3",
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0, out_ok
    assert out_ok["schema"] == "mindie.result/1"
    assert out_ok["payload"]["exp_id"] == "exp-w3-001"
    assert out_ok["payload"]["verdict"] == "supported"
    assert out_ok["payload"]["distill_ready"] is True
    assert out_ok["payload"]["artifacts_verified"] == 1

    # 3. Tamper artifact file -> verify MUST fail closed (rc=3) with SHA mismatch
    pr_ab_path.write_text('{"tampered": true}\n', encoding="utf-8")
    rc_bad = cli_main(
        [
            "exp",
            "verify",
            "--exp",
            "exp-w3-001",
            "--campaign",
            "camp-w3",
            "--ledger",
            str(db_path),
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 3, out_bad
    assert out_bad["is_error"] is True
    assert out_bad["error_code"] == "ARTIFACT_SHA256_MISMATCH"


@pytest.mark.tier1
def test_exp_promote_to_kb_runs_kb_distill_with_consent_enforcement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`exp promote-to-kb` enforces consent (exit 10 when denied) and distills a real graded KB unit when allowed."""
    data_home, db_path, _, ws_root = _seed_supported_experiment(tmp_path)
    monkeypatch.setenv("MINDIE_EXP_LEDGER", str(db_path))
    ws_root.mkdir(parents=True, exist_ok=True)
    kb_root = data_home / "kb"
    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir(parents=True, exist_ok=True)

    # 1. Without consent -> fails closed with exit 10 (CONSENT_DENIED) and writes 0 local units
    rc_denied = cli_main(
        [
            "exp",
            "promote-to-kb",
            "--exp",
            "exp-w3-001",
            "--campaign",
            "camp-w3",
            "--data-home",
            str(data_home),
            "--kb-root",
            str(kb_root),
            "--config-home",
            str(cfg_home),
            "--workspace-root",
            str(ws_root),
            "--json",
        ]
    )
    denied_obj: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert rc_denied == 10, denied_obj
    assert denied_obj["error_code"] == "CONSENT_DENIED"
    assert not list((kb_root / "local").rglob("*.md"))

    # 2. Authorize local-only consent for ws_root -> promotes directly into kb local/
    write_consent(
        tier=ConsentTier.LOCAL_ONLY,
        project_roots=(str(ws_root.resolve()),),
        updated_by="test_workflows",
        config_home=cfg_home,
    )
    rc_ok = cli_main(
        [
            "exp",
            "promote-to-kb",
            "--exp",
            "exp-w3-001",
            "--campaign",
            "camp-w3",
            "--ledger",
            str(db_path),
            "--data-home",
            str(data_home),
            "--kb-root",
            str(kb_root),
            "--config-home",
            str(cfg_home),
            "--workspace-root",
            str(ws_root),
            "--title",
            "Fused FlashAttention Cuts Ascend Decode TPOT",
            "--root-cause",
            "Unfused attention kernels incurred extra HBM round-trips per decode token.",
            "--fix",
            "Enable fused FlashAttention kernel via --enable-fused-fa.",
            "--json",
        ]
    )
    ok_obj: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert rc_ok == 0, ok_obj
    assert ok_obj["schema"] == "mindie.result/1"
    assert ok_obj["payload"]["exp_id"] == "exp-w3-001"
    assert ok_obj["payload"]["distill_receipt"]["ok"] is True
    distilled_files = list((kb_root / "local").rglob("*.md"))
    assert len(distilled_files) == 1, f"Expected 1 distilled KB markdown file, got {distilled_files}"
