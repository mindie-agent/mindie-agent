# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real end-to-end tests for CI acceleration tools (reseal, pre_gate_check, select_tests, shard_disjointness)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_DATA_SHA256 = REPO_ROOT / "scripts/ci/check_data_sha256.py"
PRE_GATE_CHECK = REPO_ROOT / "scripts/ci/pre_gate_check.py"
SELECT_TESTS = REPO_ROOT / "scripts/ci/select_tests.py"
CHECK_SHARD_DISJOINTNESS = REPO_ROOT / "scripts/ci/check_shard_disjointness.py"

MULAN_HEADER = "\n".join(
    [
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.",
        "# MindIE is licensed under Mulan PSL v2.",
        "# You can use this software according to the terms and conditions of the Mulan PSL v2.",
        "# You may obtain a copy of Mulan PSL v2 at:",
        "#          http://license.coscl.org.cn/MulanPSL2",
        '# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,',
        "# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,",
        "# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.",
        "# See the Mulan PSL v2 for more details.",
        "",
    ]
)


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _stage_asset_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = tmp_path / "asset_repo"
    ci_dir = repo / "scripts" / "ci"
    ci_dir.mkdir(parents=True)
    baseline = ci_dir / "l4_asset_baseline.json"
    deltas = ci_dir / "l4_asset_deltas.json"
    shutil.copy2(REPO_ROOT / "scripts/ci/l4_asset_baseline.json", baseline)
    shutil.copy2(REPO_ROOT / "scripts/ci/l4_asset_deltas.json", deltas)
    base_doc = json.loads(baseline.read_bytes())
    for row in base_doc["assets"]:
        rel = row["destination_path"]
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    return repo, baseline, deltas


def _run_py(script: Path, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_sample_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "git_repo"
    (repo / "mindie_agent" / "core").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _write_lf(
        repo / "pyproject.toml",
        '[project]\nname = "sample"\n[project.scripts]\nsample = "mindie_agent.core.mod:main"\n',
    )
    _write_lf(repo / "AGENTS.md", "# Agents\n\nMinimal synthetic repo rules.\n")
    _write_lf(repo / "mindie_agent" / "__init__.py", MULAN_HEADER + "\n")
    _write_lf(repo / "mindie_agent" / "core" / "__init__.py", MULAN_HEADER + "\n")
    _write_lf(
        repo / "mindie_agent" / "core" / "mod.py",
        MULAN_HEADER
        + "\n"
        + "def existing_pair(xs: list[int], ys: list[int]) -> list[tuple[int, int]]:\n"
        + "    return list(zip(xs, ys, strict=False))\n\n"
        + "def main() -> int:\n"
        + "    return len(existing_pair([1], [1]))\n",
    )
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Sec1\n\n## Sec2\n")
    _write_lf(repo / "docs" / "guide.en.md", "# Guide\n\n## Sec1\n\n## Sec2\n")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Bot")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    return repo


@pytest.mark.tier1
def test_check_data_sha256_reseal_requires_reason_and_syncs_abi_manifest(tmp_path: Path) -> None:
    from mindie_agent.sim.backends.abi_registry import load_abi_snapshots

    repo, baseline, deltas = _stage_asset_repo(tmp_path)
    target_rel = "mindie_agent/sim/_data/abi/cann_abi_matrix_a2.json"
    manifest_rel = "mindie_agent/sim/_data/abi/abi_schema_manifest.json"
    target = repo / target_rel
    manifest = repo / manifest_rel
    original_bytes = target.read_bytes()
    original_manifest_bytes = manifest.read_bytes()
    doc = json.loads(original_bytes)
    doc["entries"][0]["probe_domain_note"] = "intentional test reseal update"
    target.write_bytes((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    # 1. Plain verification fails and emits an actionable --reseal HINT
    fail_proc = _run_py(
        CHECK_DATA_SHA256,
        "--repo",
        str(repo),
        "--baseline",
        str(baseline),
        "--deltas",
        str(deltas),
    )
    assert fail_proc.returncode == 1
    combined_fail = fail_proc.stdout + fail_proc.stderr
    assert "ASSET_SHA256_VERDICT=FAIL" in combined_fail
    assert (
        f"HINT: python3 scripts/ci/check_data_sha256.py --reseal {target_rel} "
        f'--reason "<explain intentional change>"'
    ) in combined_fail

    # 2. --reseal without --reason (or blank --reason) fails closed with exit 2
    before_deltas = deltas.read_bytes()
    for extra in ((), ("--reason", "   ")):
        no_reason = _run_py(
            CHECK_DATA_SHA256,
            "--repo",
            str(repo),
            "--baseline",
            str(baseline),
            "--deltas",
            str(deltas),
            "--reseal",
            target_rel,
            *extra,
        )
        assert no_reason.returncode == 2
        assert deltas.read_bytes() == before_deltas

    # 3. --reseal updates matrix payload_sha256, syncs abi_schema_manifest.json, sorts deltas, and passes verify
    reason_text = "Update probe_domain_note for A2 ABI matrix regression check."
    reseal_proc = _run_py(
        CHECK_DATA_SHA256,
        "--repo",
        str(repo),
        "--baseline",
        str(baseline),
        "--deltas",
        str(deltas),
        "--reseal",
        target_rel,
        "--reason",
        reason_text,
    )
    assert reseal_proc.returncode == 0, reseal_proc.stderr + reseal_proc.stdout
    assert "ASSET_SHA256_VERDICT=PASS" in reseal_proc.stdout

    resealed_bytes = target.read_bytes()
    assert b"\r\n" not in resealed_bytes
    assert b"\r\n" not in manifest.read_bytes()

    # Full directory seal check via load_abi_snapshots() must succeed without manifest drift!
    snaps = load_abi_snapshots(repo / "mindie_agent/sim/_data/abi")
    assert snaps["A2"].entries[0].probe_domain_note == "intentional test reseal update"

    deltas_doc = json.loads(deltas.read_bytes())
    assert b"\r\n" not in deltas.read_bytes()
    delta_paths = [d["destination_path"] for d in deltas_doc["deltas"]]
    assert delta_paths == sorted(delta_paths, key=str.encode)
    matching = [d for d in deltas_doc["deltas"] if d["destination_path"] == target_rel]
    assert len(matching) == 1
    assert matching[0]["reason"] == reason_text
    assert matching[0]["byte_length"] == len(resealed_bytes)
    assert manifest_rel in delta_paths

    # 4. Subsequent plain check passes
    reverify = _run_py(
        CHECK_DATA_SHA256,
        "--repo",
        str(repo),
        "--baseline",
        str(baseline),
        "--deltas",
        str(deltas),
    )
    assert reverify.returncode == 0
    assert "ASSET_SHA256_VERDICT=PASS" in reverify.stdout

    # 5. Reverting back to baseline bytes auto-prunes delta rows (when baseline matches original)
    baseline_doc = json.loads(baseline.read_bytes())
    base_target = next(r for r in baseline_doc["assets"] if r["destination_path"] == target_rel)
    if hashlib.sha256(original_bytes).hexdigest() == base_target["sha256"]:
        target.write_bytes(original_bytes)
        manifest.write_bytes(original_manifest_bytes)
        revert_proc = _run_py(
            CHECK_DATA_SHA256,
            "--repo",
            str(repo),
            "--baseline",
            str(baseline),
            "--deltas",
            str(deltas),
            "--reseal",
            target_rel,
            "--reason",
            "Revert to baseline bytes",
        )
        assert revert_proc.returncode == 0
        reverted_deltas = [d["destination_path"] for d in json.loads(deltas.read_bytes())["deltas"]]
        assert target_rel not in reverted_deltas
        assert manifest.read_bytes() == original_manifest_bytes
        snaps_reverted = load_abi_snapshots(repo / "mindie_agent/sim/_data/abi")
        assert snaps_reverted["A2"].entries[0].probe_domain_note != "intentional test reseal update"


@pytest.mark.tier1
def test_pre_gate_check_catches_license_sfg_h2_crlf_syntax_target_ref_and_merge_conflicts(tmp_path: Path) -> None:
    repo = _init_sample_git_repo(tmp_path)

    # 1. Clean modification + clean merge-target -> PASS
    mod_py = repo / "mindie_agent" / "core" / "mod.py"
    original_mod = mod_py.read_text(encoding="utf-8")
    _write_lf(mod_py, original_mod + "\ndef helper_ok(x: int) -> int:\n    return x + 1\n")
    clean_proc = _run_py(
        PRE_GATE_CHECK,
        "--root",
        str(repo),
        "--base",
        "main",
        "--merge-target",
        "main",
        "--json",
    )
    assert clean_proc.returncode == 0, clean_proc.stdout + clean_proc.stderr
    clean_data = json.loads(clean_proc.stdout)
    assert clean_data["ok"] is True
    by_name = {c["name"]: c for c in clean_data["checks"]}
    assert by_name["syntax_compile"]["status"] == "PASS"
    assert by_name["license_headers"]["status"] == "PASS"
    assert by_name["no_silent_fallback_delta"]["status"] == "PASS"
    assert by_name["merge_tree"]["status"] == "PASS"

    # 2. Syntax error -> syntax_compile FAIL (clean JSON)
    _write_lf(mod_py, original_mod + "\ndef broken(:\n")
    syn_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert syn_proc.returncode == 1
    syn_checks = {c["name"]: c for c in json.loads(syn_proc.stdout)["checks"]}
    assert syn_checks["syntax_compile"]["status"] == "FAIL"
    _write_lf(mod_py, original_mod)

    # 3. Missing Mulan PSL v2 header -> license_headers FAIL, --fix-headers repairs it
    bad_file = repo / "mindie_agent" / "core" / "no_header.py"
    _write_lf(bad_file, "def x() -> int:\n    return 1\n")
    _write_lf(mod_py, original_mod + "\nfrom .no_header import x\n\ndef call_x() -> int:\n    return x()\n")
    hdr_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert hdr_proc.returncode == 1
    hdr_checks = {c["name"]: c for c in json.loads(hdr_proc.stdout)["checks"]}
    assert hdr_checks["license_headers"]["status"] == "FAIL"

    fix_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--fix-headers", "--json")
    assert fix_proc.returncode == 0, fix_proc.stdout + fix_proc.stderr
    assert "Mulan PSL v2" in bad_file.read_text(encoding="utf-8")
    bad_file.unlink()

    # 4. Newly added SFG-012 -> no_silent_fallback_delta FAIL
    _write_lf(
        mod_py,
        original_mod
        + "\ndef new_trunc(a: list[int], b: list[int]) -> list[tuple[int, int]]:\n"
        + "    return list(zip(a, b, strict=False))\n",
    )
    sfg_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert sfg_proc.returncode == 1
    sfg_checks = {c["name"]: c for c in json.loads(sfg_proc.stdout)["checks"]}
    assert sfg_checks["no_silent_fallback_delta"]["status"] == "FAIL"
    assert any("SFG-012" in d for d in sfg_checks["no_silent_fallback_delta"]["details"])
    _write_lf(mod_py, original_mod)

    # 5. Bilingual .md <-> .en.md H2 count drift -> bilingual_h2_parity FAIL
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Sec1\n\n## Sec2\n\n## Sec3\n")
    h2_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert h2_proc.returncode == 1
    h2_checks = {c["name"]: c for c in json.loads(h2_proc.stdout)["checks"]}
    assert h2_checks["bilingual_h2_parity"]["status"] == "FAIL"
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Sec1\n\n## Sec2\n")

    # 6. CRLF line ending -> lf_eol FAIL
    (repo / "docs" / "guide.md").write_bytes(b"# Guide\r\n\r\n## Sec1\r\n\r\n## Sec2\r\n")
    crlf_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert crlf_proc.returncode == 1
    crlf_checks = {c["name"]: c for c in json.loads(crlf_proc.stdout)["checks"]}
    assert crlf_checks["lf_eol"]["status"] == "FAIL"
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Sec1\n\n## Sec2\n")

    # 7. HostQueue headroom warning when remaining bytes < 1,024
    _write_lf(
        repo / "pyproject.toml",
        '[project]\nname = "sample"\n[project.scripts]\n'
        'sample = "mindie_agent.core.mod:main"\n'
        'hq = "mindie_agent.coord.host_queue_client:load_host_queue_payload"\n',
    )
    coord_dir = repo / "mindie_agent" / "coord"
    _write_lf(coord_dir / "__init__.py", MULAN_HEADER + "\n")
    _write_lf(
        coord_dir / "host_queue_client.py",
        MULAN_HEADER
        + "\nfrom types import SimpleNamespace\n"
        + "def load_host_queue_payload():\n"
        + "    return SimpleNamespace(size_bytes=98000)\n",
    )
    hq_proc = _run_py(PRE_GATE_CHECK, "--root", str(repo), "--base", "main", "--json")
    assert hq_proc.returncode == 0, hq_proc.stdout + hq_proc.stderr
    hq_checks = {c["name"]: c for c in json.loads(hq_proc.stdout)["checks"]}
    assert hq_checks["host_queue_size"]["status"] == "PASS"
    assert "98000/98304" in hq_checks["host_queue_size"]["summary"]
    assert "LOW HEADROOM" in hq_checks["host_queue_size"]["summary"]
    assert any("< 1024 B" in d for d in hq_checks["host_queue_size"]["details"])
    shutil.rmtree(coord_dir)
    _write_lf(
        repo / "pyproject.toml",
        '[project]\nname = "sample"\n[project.scripts]\nsample = "mindie_agent.core.mod:main"\n',
    )

    # 8. --target <ref> materializes committed ref independently of clean working tree
    _git(repo, "checkout", "-b", "target_bad")
    (repo / "docs" / "guide.md").write_bytes(b"# Guide\r\n\r\n## Sec1\r\n\r\n## Sec2\r\n")
    _git(repo, "commit", "-am", "target crlf")
    _git(repo, "checkout", "main")
    tgt_proc = _run_py(
        PRE_GATE_CHECK,
        "--root",
        str(repo),
        "--base",
        "main",
        "--target",
        "target_bad",
        "--json",
    )
    assert tgt_proc.returncode == 1
    tgt_checks = {c["name"]: c for c in json.loads(tgt_proc.stdout)["checks"]}
    assert tgt_checks["lf_eol"]["status"] == "FAIL"

    # 9. git merge-tree conflict detection -> merge_tree FAIL
    _git(repo, "checkout", "-b", "other")
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Other1\n\n## Other2\n")
    _git(repo, "commit", "-am", "other edit")
    _git(repo, "checkout", "main")
    _git(repo, "checkout", "-b", "feat")
    _write_lf(repo / "docs" / "guide.md", "# Guide\n\n## Feat1\n\n## Feat2\n")
    _git(repo, "commit", "-am", "feat edit")
    merge_proc = _run_py(
        PRE_GATE_CHECK,
        "--root",
        str(repo),
        "--base",
        "main",
        "--merge-target",
        "other",
        "--json",
    )
    assert merge_proc.returncode == 1
    merge_checks = {c["name"]: c for c in json.loads(merge_proc.stdout)["checks"]}
    assert merge_checks["merge_tree"]["status"] == "FAIL"


@pytest.mark.tier1
def test_clone_merge_fallback_handles_df_conflict_and_nonoverlapping_same_file(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts/ci"))
    import check_shard_disjointness
    import pre_gate_check

    repo = tmp_path / "merge_repo"
    repo.mkdir(parents=True)
    lines = [f"line_{i}\n" for i in range(1, 31)]
    _write_lf(repo / "shared.txt", "".join(lines))
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Bot")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    # Non-overlapping edits in shared.txt (line 1 vs line 28) -> MUST pass
    _git(repo, "checkout", "-b", "clean_a")
    _write_lf(repo / "shared.txt", "".join(["line_1_a\n", *lines[1:]]))
    _git(repo, "commit", "-am", "edit line 1")
    _git(repo, "checkout", "main")

    _git(repo, "checkout", "-b", "clean_b")
    _write_lf(repo / "shared.txt", "".join([*lines[:27], "line_28_b\n", *lines[28:]]))
    _git(repo, "commit", "-am", "edit line 28")
    _git(repo, "checkout", "main")

    # D/F conflict: file "foo" vs directory file "foo/bar" -> MUST fail
    _git(repo, "checkout", "-b", "df_file")
    _write_lf(repo / "foo", "as file\n")
    _git(repo, "add", "foo")
    _git(repo, "commit", "-m", "add foo file")
    _git(repo, "checkout", "main")

    _git(repo, "checkout", "-b", "df_dir")
    _write_lf(repo / "foo" / "bar", "inside dir\n")
    _git(repo, "add", "foo/bar")
    _git(repo, "commit", "-m", "add foo/bar")
    _git(repo, "checkout", "main")

    ok_pg, _, _ = pre_gate_check.check_git_merge_clean(repo, "clean_a", "clean_b", force_clone_fallback=True)
    ok_sd, _ = check_shard_disjointness.check_git_merge_clean(repo, "clean_a", "clean_b", force_clone_fallback=True)
    assert ok_pg is True
    assert ok_sd is True

    df_pg, _, _ = pre_gate_check.check_git_merge_clean(repo, "df_file", "df_dir", force_clone_fallback=True)
    df_sd, _ = check_shard_disjointness.check_git_merge_clean(repo, "df_file", "df_dir", force_clone_fallback=True)
    assert df_pg is False
    assert df_sd is False
    conflicts = check_shard_disjointness.verify_branches(
        repo, ["df_file", "df_dir"], base_ref="main", force_clone_fallback=True
    )
    assert any("PAIRWISE_CONFLICT" in c for c in conflicts)


@pytest.mark.tier1
def test_select_tests_routes_sim_contracts_workflows_and_workers(tmp_path: Path) -> None:
    repo = tmp_path / "select_repo"
    for rel in (
        "mindie_agent/sim/prediction/operators/fia/arch01.py",
        "mindie_agent/contracts/common.py",
        "mindie_agent/workflows/flow.py",
        "tests/sim/leaves/test_leaf_fia.py",
        "tests/perf/test_l0_contracts_ir.py",
        "tests/perf/test_l1_operator_formulas.py",
        "tests/perf/test_l2_subgraph_and_collectives.py",
        "tests/subgraph_guards/test_guard.py",
        "tests/sim/product/test_full_universe_invariants.py",
        "tests/contracts/test_common.py",
        "tests/workflows/test_flow.py",
        "tests/workflows/test_workflow_cli.py",
        "tests/gates/test_gate.py",
    ):
        _write_lf(repo / rel, "# stub\n")

    _write_lf(repo / "mindie_agent/workflows/flow.py", "from mindie_agent.contracts.common import X\n")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Bot")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    # 1. Sim operator edit -> fast/standard defers heavy suite, full includes it
    op_file = repo / "mindie_agent/sim/prediction/operators/fia/arch01.py"
    _write_lf(op_file, "# modified\n")
    fast_proc = _run_py(SELECT_TESTS, "--root", str(repo), "--base", "main", "--tier", "fast", "--json")
    assert fast_proc.returncode == 0
    fast_data = json.loads(fast_proc.stdout)
    assert "tests/sim/leaves/test_leaf_fia.py" in fast_data["tests"]
    assert "tests/perf/test_l0_contracts_ir.py" in fast_data["tests"]
    assert "tests/sim/product/test_full_universe_invariants.py" in fast_data["deferred"]
    assert "tests/sim/product/test_full_universe_invariants.py" not in fast_data["tests"]

    full_proc = _run_py(SELECT_TESTS, "--root", str(repo), "--base", "main", "--tier", "full", "--json")
    full_data = json.loads(full_proc.stdout)
    assert "tests/sim/product/test_full_universe_invariants.py" in full_data["tests"]
    _git(repo, "checkout", "--", "mindie_agent/sim/prediction/operators/fia/arch01.py")

    # 2. Contracts edit -> 1-hop AST reverse-importer finds workflows/
    _write_lf(repo / "mindie_agent/contracts/common.py", "# updated contract\n")
    c_proc = _run_py(SELECT_TESTS, "--root", str(repo), "--base", "main", "--tier", "standard", "--json")
    c_data = json.loads(c_proc.stdout)
    assert "tests/contracts/" in c_data["tests"]
    assert "tests/workflows/" in c_data["tests"]
    assert "tests/gates/" in c_data["tests"]
    _git(repo, "checkout", "--", "mindie_agent/contracts/common.py")

    # 3. Single modified test file -> adaptive workers == 1 (no -n flag)
    _write_lf(repo / "tests/workflows/test_flow.py", "# edited test\n")
    cmd_proc = _run_py(SELECT_TESTS, "--root", str(repo), "--base", "main", "--print-cmd")
    assert cmd_proc.returncode == 0
    assert cmd_proc.stdout.strip() == "tests/workflows/test_flow.py"


@pytest.mark.tier1
def test_check_shard_disjointness_validates_plans_and_branches(tmp_path: Path) -> None:
    repo = tmp_path / "shard_repo"
    for rel in ("mindie_agent/core/a.py", "mindie_agent/core/b.py", "mindie_agent/sim/x.py", "mindie_agent/sim/y.py"):
        _write_lf(repo / rel, "# base\n")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Bot")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    # Clean disjoint branches b1, b2 + conflicting branch b3
    _git(repo, "checkout", "-b", "b1")
    _write_lf(repo / "mindie_agent/core/a.py", "# b1\n")
    _git(repo, "commit", "-am", "b1")
    _git(repo, "checkout", "main")

    _git(repo, "checkout", "-b", "b2")
    _write_lf(repo / "mindie_agent/core/b.py", "# b2\n")
    _git(repo, "commit", "-am", "b2")
    _git(repo, "checkout", "main")

    _git(repo, "checkout", "-b", "b3")
    _write_lf(repo / "mindie_agent/core/a.py", "# conflict b3\n")
    _git(repo, "commit", "-am", "b3")
    _git(repo, "checkout", "main")

    plan_path = tmp_path / "plan.json"

    # 1. Clean plan + disjoint branches b1, b2 -> PASS
    _write_lf(
        plan_path,
        json.dumps(
            {
                "forbidden_prefixes": ["mindie_agent/sim/"],
                "shards": [
                    {
                        "id": "s1",
                        "files": ["mindie_agent/core/a.py"],
                        "new_files": ["mindie_agent/core/new_a.py"],
                    },
                    {
                        "shard_id": "s2",
                        "owned_paths": ["mindie_agent/core/b.py"],
                        "git_rm_files": [],
                    },
                ],
            }
        ),
    )
    ok_proc = _run_py(
        CHECK_SHARD_DISJOINTNESS,
        "--root",
        str(repo),
        "--plan",
        str(plan_path),
        "--base",
        "main",
        "--verify-branches",
        "b1",
        "b2",
        "--json",
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert json.loads(ok_proc.stdout)["ok"] is True

    # 2. Overlapping glob, forbidden prefix, missing git_rm_files, and branch conflict -> FAIL
    _write_lf(
        plan_path,
        json.dumps(
            {
                "forbidden_prefixes": ["mindie_agent/sim/"],
                "shards": [
                    {"id": "s1", "files": ["mindie_agent/core/a.py", "mindie_agent/sim/x.py"]},
                    {
                        "id": "s2",
                        "files": ["mindie_agent/core/*.py"],
                        "git_rm_files": ["mindie_agent/core/nonexistent.py"],
                    },
                ],
            }
        ),
    )
    bad_proc = _run_py(
        CHECK_SHARD_DISJOINTNESS,
        "--root",
        str(repo),
        "--plan",
        str(plan_path),
        "--base",
        "main",
        "--verify-branches",
        "b1",
        "b3",
        "--json",
    )
    assert bad_proc.returncode == 1
    bad_data = json.loads(bad_proc.stdout)
    assert bad_data["ok"] is False
    assert any("OVERLAP" in x for x in bad_data["overlaps"])
    assert any("FORBIDDEN_SCOPE" in x for x in bad_data["forbidden_hits"])
    assert any("MISSING_FILE" in x for x in bad_data["missing_existing"])
    assert any("CONFLICT" in x for x in bad_data["branch_conflicts"])
