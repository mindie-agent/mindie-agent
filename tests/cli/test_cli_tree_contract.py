# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Permanent Gate G1 — Exhaustive CLI Tree Contract (`--help`, leaf `--schema`, `--json` errors, aliases, hygiene).

[Role] Recursively crawl every group and leaf subcommand under `mindie` to lock in:
1. Fast zero-gate `--help` (`rc == 0`, `< 250ms` in-process, 0 Domain-1/RAM/lease/window errors, 0 disk writes).
2. Leaf-specific zero-I/O unified `mindie-cli-schema/1` (`options`, `positionals`, `subcommands`, `exit_codes`).
3. Malformed flags + `--json` emit strictly 1 `mindie.result/1` on stdout with 0 stderr (incl. RT-LIVE-014 & RT-LIVE-017).
4. Zero 2x JSON bloat (`stdout_text` omitted whenever `result` is structured).
5. Top-level aliases (`prof`, `wf`, `debug`, `debugger`, `diagnostics`, `knowledge`), `uninstall` route,
   `difflib` unknown-command suggestions, `dbg triage` text KB auto-match (RT-LIVE-016),
   `P0-6` consent remediation (`mindie sharing allow-root`), and dropped standalone `mindie-sim`/`mindie-profiler` scripts.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.cli.main import _CANONICAL_ALIAS_MAP, SUBCOMMAND_ROUTES, main
from mindie_agent.core.artifacts import RunArtifactRef, register_run_artifact
from mindie_agent.exp.api import ExperimentFingerprint, LoadedNativeLib, TrialMeasurement
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.knowledge.api import UNIT_SCHEMA_VERSION
from mindie_agent.knowledge.snapshot import build_snapshot, write_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_SFA_DIR = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service"

ALL_CANONICAL_GROUPS: tuple[str, ...] = tuple(
    sorted(SUBCOMMAND_ROUTES.keys() - _CANONICAL_ALIAS_MAP.keys())
)

STRICT_LEAF_SCHEMA_GROUPS: tuple[str, ...] = ALL_CANONICAL_GROUPS

FORBIDDEN_HELP_GATE_TOKENS: tuple[str, ...] = (
    "INVALID_DEPLOYMENT_MODE",
    "LOCAL_RAM_CIRCUIT_BREAKER",
    "MISSING_EXPLICIT_WINDOW",
    "LEASE_REQUIRED",
    "MISSING_LEASE",
    "INVALID_EXPORT_FORMAT",
    "INVALID_COMPARE_TARGET",
)

UNIFIED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {"schema", "command", "options", "positionals", "subcommands", "exit_codes"}
)

CANONICAL_15_RESULT_KEYS: frozenset[str] = frozenset(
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


def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    iso = tmp_path / "iso"
    for key in tuple(os.environ):
        if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")):
            monkeypatch.delenv(key)
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_cfg"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "mindie_cfg"),
        ("MINDIE_DATA_HOME", "mindie_data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "mindie_diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    monkeypatch.setenv("MINDIE_DISABLE_FSYNC", "1")
    return iso


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        snap[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def _discover_paths_via_schema(
    group: str,
    capsys: pytest.CaptureFixture[str],
    *,
    max_depth: int = 3,
) -> list[tuple[str, ...]]:
    """Recursively discover all command paths under `group` using zero-I/O `--schema`."""
    discovered: list[tuple[str, ...]] = []
    queue: list[tuple[str, ...]] = [(group,)]
    seen: set[tuple[str, ...]] = set()
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        discovered.append(path)
        if len(path) >= max_depth:
            continue
        rc = main([*path, "--schema"])
        captured = capsys.readouterr()
        assert rc == 0 and captured.err == "", (path, rc, captured)
        doc = json.loads(captured.out)
        subs = doc["subcommands"]
        assert isinstance(subs, list) and all(isinstance(sub, str) and sub for sub in subs), (path, subs)
        for sub in subs:
            if sub not in path:
                queue.append((*path, sub))
    return discovered


@pytest.mark.tier1
def test_g1_recursive_cli_tree_help_fast_zero_gate_and_zero_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every group and leaf `--help` under `mindie` exits 0, skips execution gates, and runs <250ms in-process."""
    iso = _isolate_env(monkeypatch, tmp_path)

    # Warm parser imports once so per-leaf timing measures steady in-process dispatch without one-time import noise.
    for warm in (["sim", "catalog", "--help"], ["profiler", "analyze", "--help"]):
        main(warm)
        capsys.readouterr()

    paths_to_check: list[tuple[str, ...]] = []
    for group in ALL_CANONICAL_GROUPS:
        paths_to_check.extend(_discover_paths_via_schema(group, capsys))

    # Explicit nested leaves that MUST always be reachable for `--help` without gates.
    for explicit in (
        ("sim", "report"),
        ("sim", "solve"),
        ("sim", "export"),
        ("sim", "quickstart"),
        ("sim", "optimize"),
        ("sim", "structure"),
        ("sim", "doctor"),
        ("sim", "doctor", "remote"),
        ("sim", "compare"),
        ("sim", "onboard-sku"),
        ("sim", "onboard-sku", "probe-soc"),
        ("sim", "onboard-operator"),
        ("sim", "onboard-operator", "generate-cliff-plan"),
        ("profiler", "analyze"),
        ("profiler", "correlate"),
        ("profiler", "capture"),
        ("profiler", "capture", "http"),
        ("profiler", "profile"),
        ("profiler", "bench", "abi"),
        ("profiler", "bench", "diff"),
        ("profiler", "aclgraph", "sq-budget"),
        ("profiler", "memory", "weights"),
        ("profiler", "inspect-op-abi"),
        ("profiler", "repro-op"),
        ("profiler", "doctor"),
        ("profiler", "version"),
        ("remote", "read"),
        ("remote", "auth", "setup"),
        ("remote", "artifact", "push"),
    ):
        if explicit not in paths_to_check:
            paths_to_check.append(explicit)

    assert len(paths_to_check) >= 70, f"Expected broad CLI tree coverage, got only {len(paths_to_check)}"

    for path in paths_to_check:
        t0 = time.perf_counter()
        rc = main([*path, "--help"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cap = capsys.readouterr()
        combined = f"{cap.out}\n{cap.err}"

        assert rc == 0, f"`mindie {' '.join(path)} --help` failed rc={rc} stdout={cap.out!r} stderr={cap.err!r}"
        assert cap.out.strip(), f"`mindie {' '.join(path)} --help` produced empty stdout"
        for forbidden in FORBIDDEN_HELP_GATE_TOKENS:
            assert forbidden not in combined, (
                f"`mindie {' '.join(path)} --help` tripped gate {forbidden}: {combined!r}"
            )
        assert elapsed_ms < 250.0, (
            f"`mindie {' '.join(path)} --help` took {elapsed_ms:.1f}ms (>= 250ms budget)"
        )

    assert _snapshot_tree(iso) == {}, f"`--help` crawler wrote files to disk: {_snapshot_tree(iso)}"


@pytest.mark.tier1
def test_g1_recursive_leaf_schema_unified_zero_io_and_leaf_specific(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every canonical group and leaf returns a command-specific schema with zero stderr and writes."""
    iso = _isolate_env(monkeypatch, tmp_path)

    leaf_paths: list[tuple[str, ...]] = []
    for group in STRICT_LEAF_SCHEMA_GROUPS:
        leaf_paths.extend(_discover_paths_via_schema(group, capsys))

    # Guarantee critical nested leaves are always verified even if discovery fails pre-fix.
    for critical in (
        ("remote", "read"),
        ("remote", "bash"),
        ("remote", "auth", "setup"),
        ("remote", "artifact", "push"),
        ("update", "status"),
        ("sharing", "allow-root"),
        ("sim", "report"),
        ("sim", "export"),
        ("sim", "quickstart"),
        ("sim", "onboard-sku"),
        ("sim", "onboard-sku", "probe-soc"),
        ("sim", "onboard-operator", "generate-cliff-plan"),
        ("profiler", "analyze"),
        ("profiler", "aclgraph", "sq-budget"),
        ("profiler", "memory", "weights"),
        ("profiler", "capture", "http"),
        ("profiler", "bench", "abi"),
        ("profiler", "inspect-op-abi"),
        ("profiler", "repro-op"),
        ("profiler", "sql"),
        ("profiler", "compare"),
        ("profiler", "doctor"),
        ("profiler", "version"),
    ):
        if critical not in leaf_paths:
            leaf_paths.append(critical)

    for path in leaf_paths:
        rc = main([*path, "--schema"])
        cap = capsys.readouterr()
        assert rc == 0, f"`mindie {' '.join(path)} --schema` failed rc={rc} err={cap.err!r}"
        assert cap.err == "", f"`mindie {' '.join(path)} --schema` wrote stderr: {cap.err!r}"
        doc = json.loads(cap.out)
        assert doc.get("schema") == "mindie-cli-schema/1", f"{path}: bad schema: {doc}"
        assert UNIFIED_SCHEMA_KEYS.issubset(doc.keys()), (
            f"{path}: missing unified schema keys {sorted(UNIFIED_SCHEMA_KEYS - set(doc.keys()))}: {doc}"
        )
        assert "properties" not in doc, f"{path}: legacy divergent 'properties' schema still emitted: {doc}"
        assert isinstance(doc["options"], list)
        assert isinstance(doc["positionals"], list)
        assert isinstance(doc["subcommands"], list)
        assert isinstance(doc["exit_codes"], list) and 0 in doc["exit_codes"]
        # Leaf specificity: leaf token must appear in `command` (NOT parent group only!).
        leaf = path[-1]
        assert leaf in doc["command"] or (path == ("dbg",) and "debug" in doc["command"]), (
            f"`mindie {' '.join(path)} --schema` returned non-leaf command={doc['command']!r}"
        )

    # Explicit option verification proving descent happened on remote/sim/profiler leaves.
    main(["remote", "read", "--schema"])
    remote_read_doc = json.loads(capsys.readouterr().out)
    assert "--max-chars" in {o["name"] for o in remote_read_doc["options"]}

    main(["remote", "auth", "setup", "--schema"])
    remote_auth_doc = json.loads(capsys.readouterr().out)
    assert "--password-stdin" in {o["name"] for o in remote_auth_doc["options"]}

    # Invalid subcommand under strict sim group exits 2 INVALID_ARGUMENTS on `--help` and `--schema`.
    for bad_argv in (
        ["sim", "onboard-sku", "bogus", "--help"],
        ["sim", "onboard-sku", "bogus", "--schema"],
    ):
        rc_bad = main(bad_argv)
        cap_bad = capsys.readouterr()
        assert rc_bad == 2, f"{bad_argv} expected rc=2, got {rc_bad}"
        assert json.loads(cap_bad.err).get("error_code") == "INVALID_ARGUMENTS"

    assert _snapshot_tree(iso) == {}, f"`--schema` crawler wrote to disk: {_snapshot_tree(iso)}"


@pytest.mark.tier0
def test_root_schema_lists_all_canonical_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    iso = _isolate_env(monkeypatch, tmp_path)
    assert main(["--schema"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    doc = json.loads(captured.out)
    assert doc["schema"] == "mindie-cli-schema/1"
    assert UNIFIED_SCHEMA_KEYS.issubset(doc)
    assert sorted(doc["subcommands"]) == list(ALL_CANONICAL_GROUPS)
    assert _snapshot_tree(iso) == {}


@pytest.mark.tier0
@pytest.mark.parametrize(
    "argv",
    [
        ["profiler", "memory", "/tmp", "--json"],  # RT-LIVE-017
        ["profiler", "capture", "--warmup-s", "notanumber", "--json"],
        ["profiler", "analyze", "--step-window", "--json"],
        ["profiler", "aclgraph", "sq-budget", "--op_count", "2400", "--json"],
        ["sim", "report", "--deployment-mode", "--json"],
        ["sim", "export", "--format", "bogus", "--json"],
        ["sim", "solve", "--deployment-mode", "colocated", "--bogus-flag", "--json"],
        ["check", "publication-check", "--json"],  # RT-LIVE-014
    ],
)
def test_g1_malformed_flags_with_json_emit_result_envelope_zero_stderr(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed leaf invocations with `--json` ALWAYS emit strictly 1 `mindie.result/1` on stdout and 0 stderr."""
    _isolate_env(monkeypatch, tmp_path)

    rc = main(argv)
    cap = capsys.readouterr()

    assert rc == 2, f"{argv}: expected rc=2, got {rc} (stdout={cap.out!r}, stderr={cap.err!r})"
    assert cap.err == "", f"{argv}: expected 0 bytes stderr on --json error, got {cap.err!r}"
    lines = [ln for ln in cap.out.splitlines() if ln.strip()]
    assert len(lines) == 1, f"{argv}: expected strictly 1 JSON object on stdout, got {cap.out!r}"
    env = json.loads(lines[0])
    assert env["schema"] == "mindie.result/1"
    assert CANONICAL_15_RESULT_KEYS.issubset(env.keys())
    assert env["is_error"] is True
    assert env["exit_code"] == 2
    assert env["outcome"] == "failed"

    # RT-LIVE-014 guard: `'publication-check'` must NEVER be corrupted into `field == "-check"`.
    if argv[:2] == ["check", "publication-check"]:
        for hint in env.get("input_repair") or []:
            assert hint.get("field") != "-check", f"RT-LIVE-014 regex corruption resurfaced: {hint}"


@pytest.mark.tier1
def test_g1_zero_duplicate_stdout_text_when_result_is_structured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Structured JSON results MUST NOT embed a 2x duplicate `stdout_text` copy alongside `result`."""
    _isolate_env(monkeypatch, tmp_path)

    for argv in (
        ["sim", "catalog", "--json"],
        ["sim", "quickstart", "--json"],
        ["profiler", "doctor", "--json"],
        ["profiler", "version", "--json"],
        ["profiler", "inventory", "--target", "local", "--root", str(FIXTURE_SFA_DIR), "--json"],
        ["profiler", "inspect-op-abi", "--list", "--page", "1", "--json"],
    ):
        rc = main(argv)
        cap = capsys.readouterr()
        assert rc == 0, f"{argv} failed rc={rc} stdout={cap.out!r} stderr={cap.err!r}"
        assert cap.err == "", f"{argv} wrote stderr: {cap.err!r}"
        env = json.loads(cap.out)
        assert env["schema"] == "mindie.result/1"
        payload = env["payload"]
        assert isinstance(payload, dict)
        if isinstance(payload.get("result"), (dict, list)):
            assert "stdout_text" not in payload, (
                f"{argv} duplicated structured JSON in stdout_text (2x token bloat!): keys={sorted(payload.keys())}"
            )


@pytest.mark.tier1
def test_g1_aliases_uninstall_difflib_suggestions_dbg_text_kb_and_consent_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify top-level aliases, `uninstall` route, unknown-command difflib hints, RT-LIVE-016, P0-6, and scripts."""
    iso = _isolate_env(monkeypatch, tmp_path)

    # 1. All 6 top-level aliases route cleanly with rc == 0 on `--help`.
    for alias, canonical in _CANONICAL_ALIAS_MAP.items():
        assert SUBCOMMAND_ROUTES[alias] == SUBCOMMAND_ROUTES[canonical]
        rc = main([alias, "--help"])
        cap = capsys.readouterr()
        assert rc == 0, f"Alias `{alias} --help` failed rc={rc} err={cap.err!r}"
        assert cap.out.strip()

    # 2. `uninstall` wired into SUBCOMMAND_ROUTES and `--help`/`--schema` exit 0.
    assert SUBCOMMAND_ROUTES.get("uninstall") == "mindie_agent.install.cli:run_uninstall_cli"
    assert main(["uninstall", "--help"]) == 0
    assert capsys.readouterr().out.strip()
    assert main(["uninstall", "--schema"]) == 0
    uninst_schema = json.loads(capsys.readouterr().out)
    assert uninst_schema["schema"] == "mindie-cli-schema/1"

    # 3. Unknown top-level command returns difflib top-3 suggestions + valid command list.
    rc_typo = main(["profier"])
    err_typo = capsys.readouterr().err
    assert rc_typo == 2
    assert "profiler" in err_typo, f"Missing difflib suggestion for 'profier': {err_typo!r}"
    assert "workflow" in err_typo and "sim" in err_typo, f"Missing valid command list: {err_typo!r}"

    rc_typo_json = main(["workflw", "--json"])
    cap_j = capsys.readouterr()
    assert rc_typo_json == 2
    assert cap_j.err == ""
    env_j = json.loads(cap_j.out)
    assert env_j["schema"] == "mindie.result/1"
    assert env_j["error_code"] == "UNKNOWN_COMMAND"
    assert "workflow" in (env_j.get("remediation") or "") or "workflow" in (env_j.get("message") or "")

    # 4. RT-LIVE-016: `dbg triage` text mode (NO `--json`) runs L3 KB auto-match and renders matched remedies.
    kb_root = iso / "mindie_data" / "kb"
    local_unit = kb_root / "local" / "nodes" / "ascend" / "hbm" / "unit-oom-text.md"
    local_unit.parent.mkdir(parents=True, exist_ok=True)
    fm = {
        "schema": UNIT_SCHEMA_VERSION,
        "id": "unit-oom-text",
        "revision": 1,
        "tier": "L2",
        "category": "sop",
        "evidence_strength": "reproduced_empirical",
        "title": "EA0000 HBM OOM Text-Mode Remedy",
        "summary": "Reduce max_num_seqs to mitigate Ascend EA0000 HBM OOM.",
        "conditions": {"soc": ["Ascend910_93"]},
        "triggers": {"keywords": ["EA0000", "hbm", "oom", "rtMalloc"], "error_signatures": ["EA0000"]},
        "provenance": {"source_type": "commit", "source_locator": "vllm-ascend@deadbeef:worker.py"},
    }
    local_unit.write_text(
        f"---\n{yaml.safe_dump(fm, sort_keys=False).rstrip()}\n---\n\n## Fix\nLower max_num_seqs.\n",
        encoding="utf-8", newline="\n",
    )
    write_snapshot(build_snapshot(kb_root=kb_root), kb_root / "snapshots")

    rc_txt = main(
        ["dbg", "triage", "--text", "[ERROR] [rank 0] EA0000 NPU out of memory: rtMalloc failed"]
    )
    cap_txt = capsys.readouterr()
    assert rc_txt == 0, cap_txt.err
    assert "EA0000 HBM OOM Text-Mode Remedy" in cap_txt.out, (
        f"RT-LIVE-016: dbg triage text mode did not render matched KB remedies: {cap_txt.out!r}"
    )

    # 5. P0-6: `exp promote-to-kb` consent denied remediation uses `mindie sharing allow-root <ws_root>`.
    data_home = tmp_path / "exp_data"
    db_path = data_home / "exp-ledger.sqlite3"
    ledger = ExperimentLedger(db_path=db_path, data_home=data_home)
    ledger.init_campaign(
        "c-p06",
        goal="cut tpot",
        metric_name="tpot_ms",
        direction="minimize",
        min_speedup_ratio=1.05,
        noise_margin=0.01,
    )
    fp = ExperimentFingerprint(
        source_digest="sha256:" + "a" * 64,
        git_head="b" * 40,
        dirty=False,
        config_key="k=1",
        loaded_so_sha256=(LoadedNativeLib(path="/lib/a.so", sha256="c" * 64),),
    )
    trials = (
        TrialMeasurement(round_index=1, order="AB", baseline_metric=20.0, candidate_metric=16.0, card_seconds=4.0),
        TrialMeasurement(round_index=2, order="BA", baseline_metric=20.2, candidate_metric=16.1, card_seconds=4.0),
        TrialMeasurement(round_index=3, order="AB", baseline_metric=19.9, candidate_metric=15.9, card_seconds=4.0),
    )
    rec = ledger.record_experiment(
        "c-p06",
        exp_id="exp-p06",
        hypothesis="Enable fused kernel to cut decode TPOT",
        fingerprint=fp,
        trials=trials,
        conditions={"soc": ["Ascend910_93"], "cann": ">=8.0"},
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
    )
    assert rec.record.gate_verdict.distill_ready is True
    art = tmp_path / "a.json"
    art_bytes = b"{}\n"
    art.write_bytes(art_bytes)
    register_run_artifact(
        "exp-p06",
        RunArtifactRef(
            "profiler_pr_ab",
            "mindie-bench-pr-ab/1",
            str(art),
            hashlib.sha256(art_bytes).hexdigest(),
            "2026-11-30T00:00:00Z",
            "exp-p06",
        ),
        campaign_id="c-p06",
        data_home=data_home,
    )
    ws_dir = tmp_path / "ws_p06"
    ws_dir.mkdir()
    cfg_dir = tmp_path / "cfg_p06"
    cfg_dir.mkdir()
    rc_den = main(
        [
            "exp",
            "promote-to-kb",
            "--exp",
            "exp-p06",
            "--campaign",
            "c-p06",
            "--ledger",
            str(db_path),
            "--data-home",
            str(data_home),
            "--kb-root",
            str(data_home / "kb"),
            "--config-home",
            str(cfg_dir),
            "--workspace-root",
            str(ws_dir),
            "--json",
        ]
    )
    den_env = json.loads(capsys.readouterr().out)
    assert rc_den == 10
    remed = str(den_env.get("remediation") or "")
    assert "mindie sharing allow-root" in remed, f"P0-6 broken consent remediation: {remed!r}"
    assert "--allow-root" not in remed

    # 6. `pyproject.toml [project.scripts]` drops standalone `mindie-sim` and `mindie-profiler`.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts: dict[str, Any] = pyproject["project"]["scripts"]
    assert set(scripts.keys()) == {"mindie", "mindie-agent", "mindie-askpass"}
