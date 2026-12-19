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
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.artifacts import RunArtifactRef, RunManifest, write_run_manifest
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.exp.api import ExperimentFingerprint, LoadedNativeLib, TrialMeasurement
from mindie_agent.exp.ledger import EvidenceIntent, ExperimentLedger, link_run_artifact
from mindie_agent.knowledge.api import UNIT_SCHEMA_VERSION
from mindie_agent.knowledge.model import parse_unit_text
from mindie_agent.knowledge.snapshot import build_snapshot, write_snapshot
from tests.exp.test_ledger_custody import BASELINE, WORKLOAD, qualified_trials

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_PATH = REPO_ROOT / "mindie_agent" / "cli" / "workflows.py"
ABLATION_REF = "evidence/operators/c4-assembly-health-ablation.json"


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


def pr_ab_artifact(path: Path, exp_id: str, trials: tuple[TrialMeasurement, ...]) -> EvidenceIntent:
    schema = "mindie-bench-pr-ab/1"
    content = json.dumps({"schema": schema, "trials": [asdict(row) for row in trials]}).encode("utf-8")
    path.write_bytes(content)
    return EvidenceIntent(RunArtifactRef(
        "profiler_pr_ab", schema, str(path), hashlib.sha256(content).hexdigest(),
        "2026-11-29T00:00:00Z", exp_id,
    ))


def _seed_supported_experiment(
    tmp_path: Path,
    *,
    campaign_id: str = "camp-w3",
    exp_id: str = "exp-w3-001",
    ablation_retained: bool | None = None,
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

    fp = ExperimentFingerprint(
        source_digest="sha256:" + "b" * 64,
        git_head="a" * 40,
        dirty=False,
        config_key="enable_fused_fa=true",
        loaded_so_sha256=(LoadedNativeLib(path="/usr/local/lib/libcustom.so", sha256="d" * 64),),
    )
    trials = qualified_trials(
        fp, exp_id, (1.25, 1.254, 1.252, 1.248, 1.251),
        metric="tpot_ms", direction="minimize", unit="ms", card_seconds=4.0,
    )
    pr_ab_path = tmp_path / "pr-ab.json"
    rec = ledger.record_experiment(
        campaign_id,
        exp_id=exp_id,
        hypothesis="Enable fused FlashAttention kernel to cut decode TPOT by ~20%",
        fingerprint=fp,
        trials=trials,
        run_ids=tuple(trial.candidate_run_id for trial in trials if trial.candidate_run_id is not None),
        baseline_source_digest=BASELINE,
        workload_id=WORKLOAD,
        conditions={"soc": ["Ascend910_93"], "cann": ">=8.0"},
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        ablation_retained=ablation_retained,
        evidence=(pr_ab_artifact(pr_ab_path, exp_id, trials),),
        build_purpose="release",
    )
    assert rec.record.gate_verdict.verdict == "supported"
    assert rec.record.gate_verdict.distill_ready is True

    assert ledger.verify_experiment(campaign_id, exp_id).verified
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
    assert out_bad["error_code"] == "EXP_EVIDENCE_UNVERIFIED"
    assert "sha256_mismatch" in out_bad["payload"]["artifact_mismatches"][0]


@pytest.mark.tier1
def test_exp_promote_to_kb_runs_kb_distill_with_consent_enforcement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`exp promote-to-kb` enforces consent (exit 10 when denied) and distills a real graded KB unit when allowed."""
    data_home, db_path, pr_ab_path, ws_root = _seed_supported_experiment(tmp_path)
    write_run_manifest(RunManifest("exp-w3-001", campaign_id="other-campaign"), data_home=data_home)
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
    candidate = ok_obj["payload"]["candidate"]
    unit = parse_unit_text(distilled_files[0].read_text(encoding="utf-8"), node_path="performance")
    assert unit.evidence_strength == "single_observation"
    assert candidate["ablation_receipt"] is unit.provenance.ablation_receipt is None
    assert unit.provenance.source_digest == candidate["fingerprint"]["source_digest"]
    digest = hashlib.sha256(pr_ab_path.read_bytes()).hexdigest()
    assert unit.provenance.evidence_refs == tuple(candidate["evidence_refs"]) == (f"profiler_pr_ab:sha256:{digest}",)


@pytest.mark.tier1
@pytest.mark.parametrize(("tier", "retained", "attached"), [
    ("L2", True, False), ("L4", None, False), ("L2", None, True),
])
def test_exp_promotion_cannot_substitute_statistics_for_ablation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tier: str, retained: bool | None, attached: bool,
) -> None:
    data_home, ledger, _, workspace = _seed_supported_experiment(tmp_path, ablation_retained=retained)
    workspace.mkdir()
    if attached:
        # A real RMSNorm report cannot substantiate this FlashAttention experiment.
        link_run_artifact(
            "exp-w3-001", campaign_id="camp-w3", data_home=data_home,
            kind="ablation", schema="mindie-bench-ablation/1", path=REPO_ROOT / "corpora" / ABLATION_REF,
        )
    config, kb = tmp_path / "config", tmp_path / "kb"
    write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=(str(workspace.resolve()),),
                  updated_by="test_workflows", config_home=config)
    rc = cli_main([
        "exp", "promote-to-kb", "--campaign", "camp-w3", "--exp", "exp-w3-001",
        "--ledger", str(ledger), "--data-home", str(data_home), "--tier", tier,
        "--workspace-root", str(workspace), "--config-home", str(config), "--kb-root", str(kb),
        "--allow-unverified", "--json",
    ])
    result = json.loads(capsys.readouterr().out)
    assert rc == 2 and result["error_code"] == "DISTILL_REJECTED", result
    assert "ablation_requires_verified_hash_linked_evidence" in result["message"]
    assert "mindie kb distill --input-file" in result["remediation"]
    assert result["payload"]["candidate"]["ablation_receipt"]["retained"] is retained
    assert not list(kb.rglob("*.md"))


@pytest.mark.tier1
def test_kb_ablation_remediation_verifies_linked_report_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    raw = (REPO_ROOT / "corpora" / ABLATION_REF).read_bytes()
    linked = tmp_path / ABLATION_REF
    linked.parent.mkdir(parents=True)
    linked.write_bytes(raw)
    config, kb = tmp_path / "config", tmp_path / "kb"
    write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=(str(tmp_path.resolve()),),
                  updated_by="test_workflows", config_home=config)
    source = tmp_path / "candidate.json"
    source.write_text(json.dumps({
        "schema": "mindie-distill-candidate/1", "verdict": "supported",
        "tier": "L4", "domain": "operators", "title": "Residual-free RMSNorm ablation",
        "observation": "Verified the final combination against independent captures.",
        "workspace_root": str(tmp_path), "ablation_receipt": json.loads(raw),
        "evidence_refs": [ABLATION_REF], "fingerprint": {"source_digest": "sha256:" + hashlib.sha256(raw).hexdigest()},
    }), encoding="utf-8")
    command = [
        "kb", "distill", "--input-file", str(source), "--dry-run", "--json",
        "--config-home", str(config), "--kb-root", str(kb),
    ]
    assert cli_main(command) == 0
    planned = json.loads(capsys.readouterr().out)["payload"]
    assert planned["planned_refs"] and not planned["written_refs"]
    linked.write_bytes(raw + b"\n")
    assert cli_main(command) == 2
    rejected = json.loads(capsys.readouterr().out)
    assert "ablation_requires_verified_hash_linked_evidence" in rejected["payload"]["reason"]
    assert not kb.exists()


@pytest.mark.tier1
def test_bug75_exp_promote_to_kb_and_export_missing_exp_return_experiment_not_found(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-75: `exp promote-to-kb` and `exp export --format distill-candidate` return structured EXPERIMENT_NOT_FOUND (rc=10) on missing --exp, and CAMPAIGN_NOT_FOUND (rc=2) on missing --campaign."""
    data_home, db_path, _, _ = _seed_supported_experiment(tmp_path)
    monkeypatch.setenv("MINDIE_EXP_LEDGER", str(db_path))

    # 1. Parity baseline: `exp verify` on missing exp returns rc=10 + EXPERIMENT_NOT_FOUND
    rc_v = cli_main(
        ["exp", "verify", "--exp", "exp-does-not-exist", "--campaign", "camp-w3", "--data-home", str(data_home), "--json"]
    )
    doc_v = json.loads(capsys.readouterr().out)
    assert rc_v == 10, doc_v
    assert doc_v["is_error"] is True and doc_v["error_code"] == "EXPERIMENT_NOT_FOUND"

    # 2. `exp promote-to-kb` on missing exp returns rc=10 + EXPERIMENT_NOT_FOUND (never uncaught KeyError rc=1)
    rc_p = cli_main(
        [
            "exp",
            "promote-to-kb",
            "--exp",
            "exp-does-not-exist",
            "--campaign",
            "camp-w3",
            "--ledger",
            str(db_path),
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    doc_p = json.loads(capsys.readouterr().out)
    assert rc_p == 10, doc_p
    assert doc_p["is_error"] is True and doc_p["error_code"] == "EXPERIMENT_NOT_FOUND"
    assert "exp-does-not-exist" in doc_p["message"]

    # 3. `exp export --format distill-candidate` on missing exp also returns rc=10 + EXPERIMENT_NOT_FOUND (never CAMPAIGN_NOT_FOUND rc=2)
    rc_e = cli_main(
        [
            "exp",
            "export",
            "--campaign",
            "camp-w3",
            "--format",
            "distill-candidate",
            "--exp-id",
            "exp-does-not-exist",
            "--output",
            "-",
            "--ledger",
            str(db_path),
            "--json",
        ]
    )
    doc_e = json.loads(capsys.readouterr().out)
    assert rc_e == 10, doc_e
    assert doc_e["is_error"] is True and doc_e["error_code"] == "EXPERIMENT_NOT_FOUND"

    # 4. `exp promote-to-kb` on missing campaign returns rc=2 + CAMPAIGN_NOT_FOUND (matching other exp subcommands)
    rc_c = cli_main(
        [
            "exp",
            "promote-to-kb",
            "--exp",
            "exp-w3-001",
            "--campaign",
            "camp-does-not-exist",
            "--ledger",
            str(db_path),
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    doc_c = json.loads(capsys.readouterr().out)
    assert rc_c == 2, doc_c
    assert doc_c["is_error"] is True and doc_c["error_code"] == "CAMPAIGN_NOT_FOUND"
