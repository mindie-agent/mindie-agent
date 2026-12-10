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

import ast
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
    from mindie_agent.sim.ir.total_values import Slot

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
    snaps = load_abi_snapshots(Slot.of(repo / "mindie_agent/sim/_data/abi"))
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
        snaps_reverted = load_abi_snapshots(Slot.of(repo / "mindie_agent/sim/_data/abi"))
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
    _write_lf(mod_py, original_mod + "\n\ndef call_x() -> int:\n    from .no_header import x\n\n    return x()\n")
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
        + "\nfrom types import SimpleNamespace\n\n\n"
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


@pytest.fixture
def wave_plan(tmp_path: Path) -> tuple[Path, dict]:
    repo = _init_sample_git_repo(tmp_path)
    for rel, source in {
        "pkg/__init__.py": "",
        "pkg/protocol.py": "version = 1\n",
        "pkg/legacy.py": "old = True\n",
        "pkg/port.py": "from .legacy import old\n",
        "pkg/peer.py": 'example = "from . import port"\n',
        "pkg/end.py": "from . import port\n",
        "tests/test_early.py": "from pkg import legacy as previous\n",
    }.items():
        _write_lf(repo / rel, source)
    _git(repo, "add", "pkg", "tests")
    _git(repo, "commit", "-m", "fixture plan base")
    oid = _git(repo, "rev-parse", "HEAD")
    return repo, {
        "schema": "mindie-sim.wave-b-master-shard-plan/3.3",
        "base_commit": oid,
        "preflight": {
            "id": "pre",
            "base_commit": oid,
            "files": ["AGENTS.md"],
            "new_files": ["ci/plan.json"],
        },
        "waves": ["W0", "W1", "W2"],
        "shards": [
            {
                "id": "freeze",
                "wave": "W0",
                "depends_on": [],
                "files": ["pkg/protocol.py", "tests/test_early.py"],
                "new_files": ["pkg/frozen.py"],
            },
            {
                "id": "port",
                "wave": "W1",
                "depends_on": ["freeze"],
                "files": ["pkg/port.py"],
                "new_files": ["pkg/extra.py"],
                "git_rm_files": ["pkg/legacy.py"],
            },
            {"id": "peer", "wave": "W1", "depends_on": ["freeze"], "files": ["pkg/peer.py"]},
            {
                "id": "cut",
                "wave": "W2",
                "depends_on": ["port", "peer"],
                "files": ["pkg/end.py"],
                "ordered_cutover_files": ["pkg/protocol.py"],
            },
        ],
        "ordered_cutover_handoffs": [
            {
                "file": "pkg/protocol.py",
                "freeze_shard": "freeze",
                "consumer_shards": ["port", "peer"],
                "amputate_shard": "cut",
            },
        ],
    }


def _plan_report(repo: Path, plan: dict | list, *args: str, expected: int = 0) -> dict:
    path = repo.parent / "plan.json"
    _write_lf(path, json.dumps(plan))
    result = _run_py(
        CHECK_SHARD_DISJOINTNESS, "--manifest", str(path), "--root", str(repo), "--json", *args
    )
    assert result.returncode == expected, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.mark.tier1
def test_legacy_list_and_directory_globs_without_git(tmp_path):
    repo = tmp_path / "source"
    _write_lf(repo / "pkg/sub/mod.py", "value = 1\n")
    plan = [
        {"name": "one", "owned_paths": ["pkg/**/*.py"]},
        {"id": "two", "new_files": ["docs/new.md"]},
    ]
    assert _plan_report(repo, plan)["ok"]
    plan[1]["new_files"].append("pkg/sub/new.py")
    assert any("pkg/sub/new.py" in s for s in _plan_report(repo, plan, expected=1)["overlaps"])
    plan[1].update(new_files=["private/*.txt"], forbidden_prefixes=["private/"])
    assert _plan_report(repo, plan, expected=1)["forbidden_hits"]


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_commit", "PENDING_PREFLIGHT_MERGE_OID"),
        ("preflight.base_commit", "PENDING_PREFLIGHT_MERGE_OID"),
        ("base_commit", "a" * 39),
        ("preflight.base_commit", "Z" * 40),
        ("preflight.base_commit", "0" * 40),
    ],
)
def test_wave_b_rejects_unsealed_or_inconsistent_oid(wave_plan, field, value):
    repo, plan = wave_plan
    owner = plan["preflight"] if field.startswith("preflight.") else plan
    owner["base_commit"] = value
    assert field in _plan_report(repo, plan, expected=2)["error"]


@pytest.mark.tier1
def test_wave_b_immutable_plan_base_and_worktree_selection(wave_plan):
    repo, plan = wave_plan
    plan_base = plan["base_commit"]
    _write_lf(repo / "pkg/frozen.py", "ready = True\n")
    _git(repo, "add", "pkg/frozen.py")
    _git(repo, "commit", "-m", "earlier wave")
    wave = _git(repo, "rev-parse", "HEAD")
    assert "--plan-base" in _plan_report(repo, plan, "--plan-base", "HEAD", expected=2)["error"]
    common = ("--plan-base", plan_base[:12], "--wave-base", wave, "--shard", "port")

    _write_lf(repo / "pkg/port.py", "ready = True\n")
    _write_lf(repo / "pkg/extra.py", "extra = True\n")
    _git(repo, "rm", "pkg/legacy.py")
    _git(repo, "add", "pkg/port.py", "pkg/extra.py")
    _git(repo, "commit", "-m", "in-bounds M A D")
    worker = _git(repo, "rev-parse", "HEAD")
    _write_lf(repo / "staged.txt", "staged\n")
    _git(repo, "add", "staged.txt")
    _write_lf(repo / "pkg/peer.py", "dirty = True\n")
    _write_lf(repo / "untracked.txt", "untracked\n")

    for rev in ((), ("HEAD",), (worker,)):
        assert _plan_report(repo, plan, *common, "--verify-worker-diff", *rev)["ok"]
    for extra in (("WORKTREE",), ("HEAD", "--include-worktree")):
        issues = _plan_report(repo, plan, *common, "--verify-worker-diff", *extra, expected=1)[
            "worker_diff_issues"
        ]
        assert len(issues) == 3
        assert any("M pkg/peer.py" in s for s in issues)
        assert any("A untracked.txt" in s for s in issues)
        assert any("A staged.txt" in s for s in issues)
    local = _plan_report(repo, plan, "--shard", "port", "--verify-worker-diff", expected=1)
    assert any("A untracked.txt" in s for s in local["worker_diff_issues"])

    _git(repo, "commit", "-m", "out-of-bounds staged file")
    assert _plan_report(repo, plan, *common, "--verify-worker-diff", worker)["ok"]
    bad = _plan_report(repo, plan, *common, "--verify-worker-diff", "HEAD", expected=1)
    assert len(bad["worker_diff_issues"]) == 1 and "A staged.txt" in bad["worker_diff_issues"][0]


@pytest.mark.tier1
def test_wave_b_rejects_wrong_worker_operations(wave_plan):
    repo, plan = wave_plan
    _write_lf(repo / "pkg/extra.py", "already_created = True\n")
    _git(repo, "add", "pkg/extra.py")
    _git(repo, "commit", "-m", "wave start with earlier addition")
    wave = _git(repo, "rev-parse", "HEAD")
    _git(repo, "rm", "pkg/port.py")
    _write_lf(repo / "pkg/legacy.py", "changed = True\n")
    _write_lf(repo / "pkg/extra.py", "changed = True\n")
    worker = ("--wave-base", wave, "--shard", "port", "--verify-worker-diff", "WORKTREE")
    bad = _plan_report(repo, plan, *worker, expected=1)["worker_diff_issues"]
    assert len(bad) == 3
    for edit in ("D pkg/port.py", "M pkg/legacy.py", "M pkg/extra.py"):
        assert any(edit in s for s in bad)
    _git(repo, "rm", "-f", "pkg/extra.py")
    assert any(
        "D pkg/extra.py" in s
        for s in _plan_report(repo, plan, *worker, expected=1)["worker_diff_issues"]
    )


@pytest.mark.tier1
def test_wave_b_preflight_and_shard_paths_are_disjoint_and_checked_at_plan_base(wave_plan):
    repo, plan = wave_plan
    _write_lf(repo / "pkg/local_only.py", "new = True\n")
    plan["shards"][0]["files"].append("pkg/local_only.py")
    plan["shards"][1]["new_files"].extend(["pkg/end.py", "ci/plan.json"])
    plan["preflight"]["git_rm_files"] = ["pkg/protocol.py"]
    data = _plan_report(repo, plan, expected=1)
    assert data["missing_existing"] == ["MISSING_FILE [freeze] files: pkg/local_only.py"]
    assert data["existing_in_new_files"] == ["EXISTING_NEW_FILE [port] pkg/end.py"]
    assert len(data["overlaps"]) == 3
    for path in ("pkg/end.py", "ci/plan.json", "pkg/protocol.py"):
        assert any(path in s for s in data["overlaps"])


@pytest.mark.tier1
def test_wave_b_dependency_cycles_unknown_refs_and_wave_order(wave_plan):
    repo, plan = wave_plan
    freeze, port, peer, _ = plan["shards"]
    freeze["depends_on"] = ["port"]
    peer["depends_on"] = ["port", "absent"]
    issues = _plan_report(repo, plan, expected=1)["dep_issues"]
    assert any("cycle" in s and "freeze" in s and "port" in s for s in issues)
    assert any("peer:" in s and "earlier wave" in s for s in issues)
    assert any("unknown dependency absent" in s for s in issues)
    freeze["depends_on"], peer["depends_on"] = [], []
    plan["waves"].reverse()
    assert any(
        "port: dependency freeze" in s for s in _plan_report(repo, plan, expected=1)["dep_issues"]
    )
    port["wave"] = "absent"
    plan["waves"].append("W0")
    issues = _plan_report(repo, plan, expected=1)["dep_issues"]
    assert any("distinct waves" in s for s in issues)
    assert any("unknown wave" in s for s in issues)


@pytest.mark.tier1
def test_wave_b_worker_cutover_requires_strictly_earlier_freeze_and_consumers(wave_plan):
    repo, plan = wave_plan
    path = "pkg/protocol.py"
    _write_lf(repo / path, "version = 2\n")
    handoff = plan["ordered_cutover_handoffs"][0]
    plan["ordered_cutover_handoffs"].append({**handoff, "consumer_shards": ["peer"]})
    for shard in ("freeze", "cut"):
        assert _plan_report(repo, plan, "--shard", shard, "--verify-worker-diff", "WORKTREE")["ok"]
    assert _plan_report(repo, plan, "--shard", "port", "--verify-worker-diff", expected=1)[
        "worker_diff_issues"
    ]
    handoff["consumer_shards"] = ["cut"]
    worker = ("--shard", "cut", "--verify-worker-diff", "WORKTREE")
    bad = _plan_report(repo, plan, *worker, expected=1)
    assert bad["worker_diff_issues"] and any(
        "strictly precede" in s for s in bad["ordered_cutover_errors"]
    )
    handoff["consumer_shards"] = ["port"]
    plan["shards"][0]["wave"] = "W2"
    assert any(
        "strictly precede" in s
        for s in _plan_report(repo, plan, *worker, expected=1)["ordered_cutover_errors"]
    )
    plan["shards"][0]["wave"] = "W0"
    (repo / path).unlink()
    assert any(
        f"D {path}" in s
        for s in _plan_report(repo, plan, *worker, expected=1)["worker_diff_issues"]
    )


@pytest.mark.tier1
def test_wave_b_checks_both_sides_of_cutover_and_same_wave_writers(wave_plan):
    repo, plan = wave_plan
    handoff = plan["ordered_cutover_handoffs"][0]
    cut = plan["shards"][-1]
    plan["shards"].append({**cut, "id": "other", "files": []})
    plan["ordered_cutover_handoffs"].append({**handoff, "amputate_shard": "other"})
    issues = _plan_report(repo, plan, expected=1)["ordered_cutover_errors"]
    assert any("same-wave cutover overlap" in s for s in issues)
    plan["shards"].pop()
    plan["ordered_cutover_handoffs"].pop()
    for field in ("freeze_shard", "amputate_shard", "consumer_shards"):
        old = handoff[field]
        handoff[field] = ["absent"] if field == "consumer_shards" else "absent"
        assert any(
            "unknown shard" in s
            for s in _plan_report(repo, plan, expected=1)["ordered_cutover_errors"]
        )
        handoff[field] = old
    cut["ordered_cutover_files"] = []
    assert any(
        "missing from cut" in s
        for s in _plan_report(repo, plan, expected=1)["ordered_cutover_errors"]
    )
    cut["ordered_cutover_files"] = ["pkg/protocol.py", "pkg/peer.py"]
    assert any(
        "pkg/peer.py: no valid handoff" in s
        for s in _plan_report(repo, plan, expected=1)["ordered_cutover_errors"]
    )


@pytest.mark.tier1
def test_wave_b_ast_imports_cover_relative_absolute_package_local_and_new_files(wave_plan):
    repo, plan = wave_plan
    base = plan["base_commit"]
    assert _plan_report(repo, plan, "--check-same-wave-imports")["ok"]
    _write_lf(repo / "pkg/extra.py", "from . import peer as sibling\n")
    _write_lf(repo / "pkg/port.py", "def load():\n    import pkg.peer as sibling\n")
    _write_lf(repo / "pkg/peer.py", "from pkg.port import ready\n")
    _git(repo, "add", "pkg")
    _git(repo, "commit", "-m", "same-wave imports")
    # Import checks must inspect the worker snapshot, including modules absent at plan sealing.
    args = (
        "--wave-base",
        base,
        "--check-same-wave-imports",
        "--shard",
        "port",
        "--verify-worker-diff",
    )
    issues = _plan_report(repo, plan, *args, "HEAD", expected=1)["same_wave_api_races"]
    assert len(issues) == 3
    for edge in (
        "pkg/extra.py:1 -> pkg/peer.py",
        "pkg/port.py:2 -> pkg/peer.py",
        "pkg/peer.py:1 -> pkg/port.py",
    ):
        assert any(edge in s for s in issues)
    assert _plan_report(repo, plan, *args, base)["ok"]
    _write_lf(repo / "pkg/extra.py", "# from . import peer\n")
    assert len(_plan_report(repo, plan, *args, "WORKTREE", expected=1)["same_wave_api_races"]) == 2
    assert (
        len(
            _plan_report(repo, plan, "--check-same-wave-imports", expected=1)["same_wave_api_races"]
        )
        == 2
    )


@pytest.mark.tier1
@pytest.mark.parametrize("frozen_shards", [("peer", "port"), ("peer",), ("port",), ()])
def test_wave_b_same_wave_imports_require_both_shards_to_freeze_signatures(wave_plan, frozen_shards):
    repo, plan = wave_plan
    _write_lf(repo / "pkg/peer.py", "from .port import old\n")
    for shard in plan["shards"]:
        if shard["id"] in frozen_shards:
            shard["interface_freeze_mode"] = "no_public_signature_breaking_changes"

    expected_races = [] if len(frozen_shards) == 2 else ["pkg/peer.py:1 -> pkg/port.py (peer -> port)"]
    report = _plan_report(repo, plan, "--check-same-wave-imports", expected=int(bool(expected_races)))
    assert report["same_wave_api_races"] == expected_races


@pytest.mark.tier1
@pytest.mark.parametrize("importer", ["pkg/end.py", "tests/test_unowned.py"])
def test_wave_b_deletion_consumers_include_late_and_unowned_test_importers(wave_plan, importer):
    repo, plan = wave_plan
    # pkg/port.py imports in the deleting wave, tests/test_early.py imports in the preceding one.
    assert _plan_report(repo, plan)["deletion_consumer_issues"] == []
    _write_lf(repo / importer, "def load():\n    from pkg import legacy as old\n")
    _git(repo, "add", importer)
    _git(repo, "commit", "-m", "add importer")
    issues = _plan_report(repo, plan, "--wave-base", "HEAD", expected=1)["deletion_consumer_issues"]
    assert len(issues) == 1
    assert f"{importer}:2 -> pkg/legacy.py" in issues[0]


@pytest.mark.tier1
def test_wave_b_wave_branch_diffs_and_import_barrier(wave_plan):
    repo, plan = wave_plan
    base = plan["base_commit"]
    _write_lf(repo / "pkg/frozen.py", "from_previous_wave = True\n")
    _git(repo, "add", "pkg/frozen.py")
    _git(repo, "commit", "-m", "wave start")
    wave = _git(repo, "rev-parse", "HEAD")
    for branch, path in (
        ("first", "pkg/port.py"),
        ("second", "pkg/peer.py"),
        ("shared", "pkg/port.py"),
    ):
        _git(repo, "checkout", "-b", branch, wave)
        _write_lf(repo / path, "# independent worker\n")
        _git(repo, "commit", "-am", "worker")
    args = ("--plan-base", base, "--wave-base", wave, "--verify-branches", "first")
    assert _plan_report(repo, plan, *args, "second")["ok"]
    # Identical changes merge cleanly, but still violate pairwise file ownership.
    issues = _plan_report(repo, plan, *args, "shared", expected=1)["branch_conflicts"]
    assert issues == ["BRANCH_OVERLAP first and shared: pkg/port.py"]
    _git(repo, "checkout", "second")
    _write_lf(repo / "pkg/peer.py", "from .port import ready\n")
    _git(repo, "commit", "-am", "same-wave dependency")
    bad = _plan_report(repo, plan, *args, "second", expected=1)
    assert not bad["branch_conflicts"] and any(
        "pkg/peer.py:1 -> pkg/port.py" in s for s in bad["same_wave_api_races"]
    )


@pytest.mark.tier1
def test_shard_manifest_validates_against_sealed_git_inventory(tmp_path):
    repo = _init_sample_git_repo(tmp_path)
    module = "mindie_agent/core/mod.py"
    consumer = "mindie_agent/core/consumer.py"
    _write_lf(repo / consumer, "from .mod import existing_pair\n")
    _git(repo, "add", consumer)
    _git(repo, "commit", "-m", "add consumer")
    base = _git(repo, "rev-parse", "HEAD")
    manifest = {
        "base_commit": base,
        "preflight": {"id": "preflight", "base_commit": base, "files": ["AGENTS.md"]},
        "waves": ["B1a", "B1b"],
        "shards": [
            {"id": "module", "wave": "B1a", "files": [module]},
            {"id": "consumer", "wave": "B1b", "files": [consumer], "depends_on": ["module"]},
        ],
    }
    args = ("--plan-base", base, "--wave-base", base, "--check-same-wave-imports")
    report = _plan_report(repo, manifest, *args)
    assert report["shard_count"] == 2
    for key in (
        "overlaps",
        "missing_existing",
        "existing_in_new_files",
        "dep_issues",
        "ordered_cutover_errors",
        "deletion_consumer_issues",
        "forbidden_hits",
        "same_wave_api_races",
    ):
        assert report[key] == []
    manifest["waves"].reverse()
    report = _plan_report(repo, manifest, *args, expected=1)
    assert "Execution phases must be in ascending order" in report["dep_issues"]


@pytest.mark.tier1
def test_pre_gate_sfg_only_uses_delta_and_green_receipt_uses_committed_snapshot(tmp_path):
    repo = _init_sample_git_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    mod = repo / "mindie_agent/core/mod.py"
    original = mod.read_text()
    _write_lf(mod, original + "\n# line movement, existing SFG only\n")
    args = ("--root", str(repo), "--base", base, "--only", "sfg", "--json")
    result = _run_py(PRE_GATE_CHECK, *args)
    assert result.returncode == 0
    assert [(check["name"], check["status"]) for check in json.loads(result.stdout)["checks"]] == [
        ("no_silent_fallback_delta", "PASS"),
        ("zero_fallback_hard_gates", "PASS"),
    ]
    _write_lf(mod, original + "\ndef bad(a, b):\n    return list(zip(a, b, strict=False))\n")
    result = _run_py(PRE_GATE_CHECK, *args)
    assert result.returncode == 1
    assert "SFG-012" in json.loads(result.stdout)["checks"][0]["details"][0]
    _write_lf(mod, original)
    sim = repo / "mindie_agent/sim/__init__.py"
    test = repo / "tests/sim/test_sim.py"
    _write_lf(sim, "value = 42\n")
    _write_lf(
        test, "from mindie_agent.sim import value\n\ndef test_sim():\n    assert value == 42\n"
    )
    _git(repo, "add", "mindie_agent/sim", "tests/sim")
    _git(repo, "commit", "-m", "collectable Sim")
    green = _git(repo, "rev-parse", "HEAD")
    _write_lf(test, "raise RuntimeError('broken collection')\n")
    _git(repo, "commit", "-am", "broken collection")
    _write_lf(sim, "raise ImportError('broken sim')\n")
    _git(repo, "commit", "-am", "broken sim import")
    for target, expected in (("HEAD", "broken sim"), ("HEAD~1", "broken collection"), (green, "")):
        result = _run_py(PRE_GATE_CHECK, *args, "--green-receipt", "--target", target)
        checks = json.loads(result.stdout)["checks"]
        receipt = checks[-1]
        assert receipt["name"] == "green_receipt"
        if expected:
            assert result.returncode == 1 and receipt["status"] == "FAIL"
            assert expected in "\n".join(receipt["details"])
        else:
            assert result.returncode == 0 and receipt["summary"] == green
            assert receipt["details"] == [
                "import mindie_agent.sim passed",
                "pytest --collect-only -q tests/sim passed",
            ]


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("path", "symbol"),
    [
        ("mindie_agent/workflows/calibrate_stack.py", "_execute_stage4_one_layer"),
        ("mindie_agent/profiler/sim_export/sim_bridge_observed.py", "_build_case"),
        ("mindie_agent/sim/prediction/runtime/accel_loader.py", "load_library"),
        ("mindie_agent/sim/prediction/runtime/accel_loader.py", "load_accel_cdll"),
        ("mindie_agent/sim/public/api_support.py", "project_origin_step"),
        ("mindie_agent/sim/public/origin.py", "finalize_evaluation"),
    ],
)
def test_release_audit_subjects_exist_in_current_sources(path, symbol):
    tree = ast.parse((REPO_ROOT / path).read_bytes(), filename=path)
    assert symbol in {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


@pytest.mark.tier1
def test_efficiency_and_phase_validation():
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.core.outcome import PreconditionError
    from mindie_agent.integrations import sim_adapter

    sku = "Ascend910_9392"
    efficiency = sim_adapter.analyze_sim_efficiency_4d(
        {"model": "qwen3-32b", "sku": sku, "tp": 4, "batch_size": 4, "layers": 2},
        phase="decode",
        tokens=1,
        context=2048,
        sequences=4,
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    assert efficiency["schema"] == "mindie-sim.efficiency-4d/1"
    assert efficiency["roofline"]["realized_ms"] > 0
    for dimension in ("compute_eff", "memory_bw_eff", "comm_overlap_eff", "sched_batch_bubble_eff"):
        assert 0.0 <= efficiency["efficiency_4d"][dimension] <= 1.0
    # A ceiling request for a phase the solver cannot supply must surface its diagnostic.
    for mode, phase in (
        ("pd_decode", "prefill"),
        ("pd_prefill", "decode"),
    ):
        with pytest.raises(PreconditionError) as exc:
            sim_adapter.run_sim_model_ceiling(
                "qwen3-32b",
                sku=sku,
                include_efficiency_4d=True,
                deployment_mode=mode,
                efficiency_kwargs={"phase": phase},
            )
        assert exc.value.error_code == "SIM_CEILING_PHASE_PLAN_CONFLICT"


@pytest.mark.tier1
def test_mr2_inherited_placed_worker_document_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    import os

    from mindie_agent.integrations import sim_adapter

    # 1. Real placed local worker subprocess (`python -m mindie_agent.sim catalog --json --hardware`) succeeds.
    rc, result = (
        sim_adapter.run_placed_cli(("catalog", "--hardware"), "local", force_local=True, as_json=True),
        json.loads(capsys.readouterr().out),
    )
    assert rc == 0, result
    assert result["payload"]["schema"] == "mindie-sim.catalog/1"
    assert "Ascend910_9392" in {row["sku"] for row in result["payload"]["hardware"]}

    # 2. Malformed child worker documents over the real subprocess pipe fail closed with SIM_RESULT_MISSING.
    pkg_override = tmp_path / "placed_override"
    sim_pkg = pkg_override / "mindie_agent" / "sim"
    sim_pkg.mkdir(parents=True)
    _write_lf(
        pkg_override / "mindie_agent" / "__init__.py",
        "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n",
    )
    _write_lf(
        sim_pkg / "__init__.py",
        "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n",
    )
    doc_file = tmp_path / "worker_doc.txt"
    _write_lf(
        sim_pkg / "__main__.py",
        f"from pathlib import Path\nimport sys\nsys.stdout.write(Path({str(doc_file)!r}).read_text(encoding='utf-8'))\n",
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, (str(pkg_override), str(REPO_ROOT), os.environ.get("PYTHONPATH")))),
    )
    monkeypatch.chdir(tmp_path)

    for invalid_raw in (
        "not-json\n",
        json.dumps({"schema": "mindie-sim.catalog/1"}) + "\n",
        json.dumps(
            {
                "schema": "mindie.result/1",
                "outcome": "succeeded",
                "exit_code": 0,
                "is_error": True,
                "payload": result["payload"],
            }
        )
        + "\n",
    ):
        doc_file.write_text(invalid_raw, encoding="utf-8")
        rc_bad = sim_adapter.run_placed_cli(
            ("catalog", "--hardware"), "local", force_local=True, as_json=True
        )
        res_bad = json.loads(capsys.readouterr().out)
        assert rc_bad != 0 and res_bad["error_code"] == "SIM_RESULT_MISSING"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("role", "field", "invalid"),
    [
        ("pd_prefill", "ttft", None),
        ("pd_prefill", "prefill", 0),
        ("pd_decode", "tpot", float("nan")),
        ("pd_decode", "output", float("inf")),
        ("colocated", "output", -1),
        ("colocated", "batch", 0),
        ("colocated", "batch", 1.5),
        ("pd_disaggregated", "batch", True),
    ],
)
def test_mr4_rejects_unconfirmed_role_metrics(role, field, invalid):
    from mindie_agent.workflows.model_ceiling import (
        CeilingGridCell,
        CeilingUsageError,
        _require_cell_metrics,
    )

    cell = CeilingGridCell("Ascend910_9392", "single", 1, role, 128, 16, None, None)
    metrics = {"ttft": 1.0, "tpot": 1.0, "prefill": 1.0, "output": 1.0, "batch": 1}
    _require_cell_metrics(cell, feasible=True, **metrics)
    metrics[field] = invalid
    with pytest.raises(CeilingUsageError) as exc:
        _require_cell_metrics(cell, feasible=True, **metrics)
    assert exc.value.error_code == "CEILING_METRICS_UNCONFIRMED"


@pytest.mark.tier0
def test_mr4_prefill_only_accepts_absent_decode_metrics():
    from mindie_agent.workflows.model_ceiling import CeilingGridCell, _require_cell_metrics

    prefill = CeilingGridCell("Ascend910_9392", "single", 1, "pd_prefill", 128, 16, None, None)
    _require_cell_metrics(
        prefill, feasible=True, ttft=1.25, prefill=10, batch=1, tpot=None, output=None
    )


@pytest.mark.tier0
def test_scoped_agents_budget_and_links_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts/ci"))
    import check_docs_and_agents
    import pre_gate_check

    repo = tmp_path / "repo"
    (repo / "mindie_agent" / "sim").mkdir(parents=True)
    _write_lf(repo / "AGENTS.md", "# Root\n\nSee [sim](mindie_agent/sim/AGENTS.md).\n")
    _write_lf(repo / "mindie_agent" / "sim" / "AGENTS.md", "# Sim\n\nSee [root](../../AGENTS.md).\n")
    assert check_docs_and_agents.check_repo(repo) == []

    # Broken link in a nested AGENTS.md is caught by both check_repo and scoped pre_gate_check.
    _write_lf(repo / "mindie_agent" / "sim" / "AGENTS.md", "# Sim\n\nSee [missing](missing.md).\n")
    violations = check_docs_and_agents.check_repo(repo)
    assert any("mindie_agent/sim/AGENTS.md: broken relative link" in v for v in violations)
    res = pre_gate_check._check_docs_and_agents(
        repo, ["mindie_agent/sim/AGENTS.md"], full_scan=False
    )
    assert res.status == "FAIL"

    # Over-budget nested AGENTS.md (> MAX_SCOPED_AGENTS_LINES) fails closed.
    too_long = "\n".join(f"- rule {idx}" for idx in range(check_docs_and_agents.MAX_SCOPED_AGENTS_LINES + 2))
    _write_lf(repo / "mindie_agent" / "sim" / "AGENTS.md", too_long + "\n")
    budget_violations = check_docs_and_agents._check_agents_budget(repo)
    assert any("mindie_agent/sim/AGENTS.md:" in v for v in budget_violations)

