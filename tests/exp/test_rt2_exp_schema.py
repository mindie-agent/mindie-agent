# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RT-P2-019 tests: `exp --help` vs `exp --schema` 1:1 parity & strict unknown subcommand/flag rejection."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.artifacts import RunArtifactRef, register_run_artifact
from mindie_agent.core.outcome import ExitCode
from mindie_agent.exp import cli as exp_cli
from mindie_agent.exp import ledger as exp_ledger
from mindie_agent.exp.api import ExperimentFingerprint, LoadedNativeLib

from .test_ledger_custody import BASELINE, WORKLOAD, qualified_trials

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso"
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "config"),
        ("MINDIE_DATA_HOME", "data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    return iso


def _schema_subcommand_names(schema_doc: dict[str, Any]) -> set[str]:
    subs = schema_doc.get("subcommands")
    if isinstance(subs, dict):
        return set(subs.keys())
    if isinstance(subs, list):
        out: set[str] = set()
        for item in subs:
            if isinstance(item, str):
                out.add(item)
            elif isinstance(item, dict) and "name" in item:
                out.add(str(item["name"]))
        return out
    return set()


@pytest.mark.tier0
def test_rt_p2_019_exp_help_and_schema_match_1_to_1_including_verify_and_promote(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_help = exp_cli.run_cli(["--help"])
    help_text = capsys.readouterr().out
    assert rc_help == int(ExitCode.OK)

    rc_schema = exp_cli.run_cli(["--schema"])
    schema_raw = capsys.readouterr().out
    assert rc_schema == int(ExitCode.OK)
    schema_doc = json.loads(schema_raw)
    schema_subs = _schema_subcommand_names(schema_doc)

    # Extract `{cmd1,cmd2,...}` usage choice set from `--help`.
    match = re.search(r"\{([a-z0-9,-]+)\}", help_text)
    help_subs = set(match.group(1).split(",")) if match else set()

    assert help_subs == schema_subs
    assert "verify" in schema_subs
    assert "promote-to-kb" in schema_subs

    # Top-level `mindie exp --help` and `mindie exp --schema` also match 1:1.
    rc_top_help = cli_main(["exp", "--help"])
    top_help = capsys.readouterr().out
    assert rc_top_help == int(ExitCode.OK)
    m_top = re.search(r"\{([a-z0-9,-]+)\}", top_help)
    top_help_subs = set(m_top.group(1).split(",")) if m_top else set()

    rc_top_schema = cli_main(["exp", "--schema"])
    assert rc_top_schema == int(ExitCode.OK)
    top_schema_subs = _schema_subcommand_names(json.loads(capsys.readouterr().out))
    assert top_help_subs == top_schema_subs == schema_subs

    # Subcommand-level `--schema` works cleanly for `verify` and `promote-to-kb`.
    for sub in ("verify", "promote-to-kb"):
        rc_sub = exp_cli.run_cli([sub, "--schema"])
        sub_out = capsys.readouterr().out
        assert rc_sub == int(ExitCode.OK)
        sub_doc = json.loads(sub_out)
        assert sub in str(sub_doc.get("command") or sub_doc.get("prog") or "")


@pytest.mark.tier0
def test_rt_p2_019_exp_cli_preserves_l2_boundary_no_knowledge_or_cli_imports() -> None:
    src = (REPO_ROOT / "mindie_agent" / "exp" / "cli.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(m.startswith("mindie_agent.knowledge") for m in imported)
    assert not any(m.startswith("mindie_agent.cli") for m in imported)
    assert not any(m.startswith("mindie_agent.integrations") for m in imported)


@pytest.mark.tier0
@pytest.mark.parametrize(
    "argv",
    [
        ["bogus", "--schema", "--json"],
        ["--bogus-flag", "--schema", "--json"],
        ["init", "extra", "--schema", "--json"],
        ["task", "list", "extra", "--schema", "--json"],
        ["task", "list", "--campaign", "demo", "--compact", "--task", "layout", "--json"],
        ["status", "--unknown-flag-xyz", "--json"],
        ["bogus-subcmd", "--json"],
    ],
)
def test_rt_p2_019_exp_rejects_bogus_schema_and_unknown_flags_rc2(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = exp_cli.run_cli(argv)
    out = capsys.readouterr().out.strip()
    assert rc == int(ExitCode.USAGE_ERROR), f"{argv} returned rc={rc} out={out!r}"
    doc = json.loads(out)
    assert doc["is_error"] is True
    assert doc["exit_code"] == int(ExitCode.USAGE_ERROR)
    assert doc["error_code"] == "INVALID_ARGUMENTS"


@pytest.mark.tier1
def test_rt_p2_019_exp_verify_and_promote_to_kb_via_cli(
    tmp_path: Path,
    _isolate_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_home = _isolate_env / "data"
    db_path = data_home / "exp-ledger.sqlite3"
    ledger = exp_ledger.ExperimentLedger(db_path=db_path, data_home=data_home)
    ledger.init_campaign(
        "camp-rt2",
        goal="Reduce decode TPOT",
        metric_name="tpot_ms",
        direction="minimize",
        min_speedup_ratio=1.05,
        noise_margin=0.01,
    )
    fp = ExperimentFingerprint(
        source_digest="sha256:" + "b" * 64,
        git_head="a" * 40,
        dirty=False,
        config_key="fused_rmsnorm=true",
        loaded_so_sha256=(LoadedNativeLib(path="/usr/local/lib/libcustom.so", sha256="d" * 64),),
    )
    trials = qualified_trials(fp, "exp-rt2-001", metric="tpot_ms", direction="minimize", unit="ms")
    ledger.record_experiment(
        "camp-rt2",
        exp_id="exp-rt2-001",
        hypothesis="Fuse RMSNorm to cut decode TPOT",
        fingerprint=fp,
        trials=trials, baseline_source_digest=BASELINE, workload_id=WORKLOAD,
        conditions={"soc": ["Ascend910_93"], "cann": ">=8.0"},
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        build_purpose="release",
    )

    art = tmp_path / "pr-ab.json"
    art_bytes = json.dumps({"rounds": [asdict(t) for t in trials]}).encode()
    art.write_bytes(art_bytes)
    art_sha = hashlib.sha256(art_bytes).hexdigest()
    register_run_artifact(
        "exp-rt2-001",
        RunArtifactRef(
            kind="profiler_pr_ab",
            schema="mindie-bench-pr-ab/1",
            path=str(art),
            sha256=art_sha,
            created_at="2026-11-30T00:00:00Z",
            exp_id="exp-rt2-001",
        ),
        campaign_id="camp-rt2",
        data_home=data_home,
    )

    # 1. `exp verify` passes on intact SHA-256 + supported verdict.
    rc_ok = exp_cli.run_cli(
        [
            "verify",
            "--ledger",
            str(db_path),
            "--exp",
            "exp-rt2-001",
            "--campaign",
            "camp-rt2",
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    doc_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == int(ExitCode.OK), doc_ok
    assert doc_ok["payload"]["artifacts_verified"] == 1
    assert doc_ok["payload"]["artifact_mismatches"] == []

    # 2. Tampering blocks custody verification.
    art.write_bytes(b'{"tampered": true}\n')
    rc_bad = exp_cli.run_cli(
        [
            "verify",
            "--ledger",
            str(db_path),
            "--exp",
            "exp-rt2-001",
            "--campaign",
            "camp-rt2",
            "--data-home",
            str(data_home),
            "--json",
        ]
    )
    doc_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == int(ExitCode.DOMAIN_GATE_3)
    assert doc_bad["error_code"] == "EXP_EVIDENCE_UNVERIFIED"
    art.write_bytes(art_bytes)

    # 3. Direct L2 `exp_cli.run_cli(["promote-to-kb", ...])` refuses cleanly without importing knowledge.
    rc_l2 = exp_cli.run_cli(["promote-to-kb", "--exp", "exp-rt2-001", "--campaign", "camp-rt2", "--json"])
    doc_l2 = json.loads(capsys.readouterr().out)
    assert rc_l2 == int(ExitCode.PRECONDITION_DENIED)
    assert doc_l2["error_code"] == "L3_ORCHESTRATOR_REQUIRED"

    # 4. Top-level L3 `cli_main(["exp", "promote-to-kb", ...])` executes promote-to-kb dry-run.
    rc_prom = cli_main(
        [
            "exp",
            "promote-to-kb",
            "--ledger",
            str(db_path),
            "--exp",
            "exp-rt2-001",
            "--campaign",
            "camp-rt2",
            "--data-home",
            str(data_home),
            "--kb-root",
            str(tmp_path / "kb"),
            "--config-home",
            str(_isolate_env / "config"),
            "--workspace-root",
            str(tmp_path),
            "--dry-run",
            "--json",
        ]
    )
    doc_prom = json.loads(capsys.readouterr().out)
    assert rc_prom in (int(ExitCode.OK), int(ExitCode.PRECONDITION_DENIED)), doc_prom
    assert "payload" in doc_prom
