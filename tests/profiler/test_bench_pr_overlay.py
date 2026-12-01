# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for the ephemeral PR-overlay A/B harness.

[Role]
  Exercise diff parsing/classification, real temporary-git worktree planning,
  compiled-extension staging, per-arm cache isolation, ABBA scheduling, paired
  differences and failure containment without an NPU or network.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.profiler.sources import storage_locks

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE_PATH = _REPO_ROOT / "mindie_agent" / "profiler" / "bench" / "pr_overlay.py"
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "Overlay Test",
    "GIT_AUTHOR_EMAIL": "ci@example.invalid",
    "GIT_COMMITTER_NAME": "Overlay Test",
    "GIT_COMMITTER_EMAIL": "ci@example.invalid",
}
_GIT_CONFIG = (
    "-c", "user.name=Overlay Test", "-c", "user.email=ci@example.invalid",
    "-c", "commit.gpgsign=false",
)


def _load_module():
    try:
        from mindie_agent.profiler.bench import pr_overlay

        return pr_overlay
    except Exception:
        spec = importlib.util.spec_from_file_location("_bench_pr_overlay", _MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


po = _load_module()


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(_GIT_ENV)
    proc = subprocess.run(
        ["git", *_GIT_CONFIG, "-C", str(repo), *args],
        capture_output=True, text=True, timeout=30, check=False, env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def _make_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "a.py").write_text("value = 2\n", encoding="utf-8")
    (repo / "b.py").write_text("other = 3\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "candidate")
    return repo, base


def _fake_plan(tmp_path: Path) -> dict:
    base_tree, pr_tree = tmp_path / "overlay" / "base", tmp_path / "overlay" / "pr"
    base_tree.mkdir(parents=True)
    pr_tree.mkdir(parents=True)
    return {
        "schema": po.PLAN_SCHEMA,
        "overlay_id": "trial",
        "root": str(tmp_path / "overlay"),
        "arms": {
            "base": {"tree": str(base_tree), "pythonpath": str(base_tree)},
            "pr": {"tree": str(pr_tree), "pythonpath": str(pr_tree)},
        },
        "classification": {"verdict": "pure_python"},
    }


def test_parse_name_status_z_nul_and_newline_forms() -> None:
    nul = b"R100\x00old.py\x00new.py\x00M\x00a.py\x00"
    assert po.parse_name_status_z(nul) == [
        ("R100", "old.py", "new.py"),
        ("M", "a.py"),
    ]
    newline = "M\ta.py\nR087\told.py\tnew.py\nA\tdocs/readme.md\n"
    assert po.parse_name_status_z(newline) == [
        ("M", "a.py"),
        ("R087", "old.py", "new.py"),
        ("A", "docs/readme.md"),
    ]
    assert po.parse_name_status_z("") == []
    with pytest.raises(ValueError) as excinfo:
        po.parse_name_status_z(b"R100\x00only-old\x00")
    assert len(str(excinfo.value)) <= 200
    with pytest.raises(ValueError):
        po.parse_name_status_z("Z\tnot-a-status\n")


def test_classify_diff_pure_rename_native_and_empty() -> None:
    pure = po.classify_diff([
        ("M", "pkg/ops.py"),
        ("A", "tests/test_ops.py"),
        ("M", "docs/ops.md"),
    ])
    assert pure["schema"] == po.CLASSIFICATION_SCHEMA
    assert pure["verdict"] == "pure_python"
    assert pure["native_paths"] == []
    assert pure["requires_abi_matched_build"] is False
    assert {"pkg/ops.py", "tests/test_ops.py", "docs/ops.md"} <= set(pure["python_paths"])

    renamed = po.classify_diff([("R100", "pkg/old.py", "pkg/new.py")])
    assert renamed["verdict"] == "pure_python"
    assert renamed["renames"] == [{"from": "pkg/old.py", "to": "pkg/new.py"}]
    assert {"pkg/old.py", "pkg/new.py"} <= set(renamed["python_paths"])

    copied = po.classify_diff([("C75", "pkg/a.py", "pkg/b.py")])
    assert copied["verdict"] == "pure_python"
    assert {"pkg/a.py", "pkg/b.py"} <= set(copied["python_paths"])

    native = po.classify_diff([("M", "csrc/kernel.cpp")])
    assert native["verdict"] == "native_rebuild_required"
    assert native["native_paths"] == ["csrc/kernel.cpp"]
    assert native["requires_abi_matched_build"] is True
    assert any("csrc" in reason or "native" in reason for reason in native["reasons"])

    opp = po.classify_diff([
        ("M", "vllm_ascend/opp/op_metadata.json"),
        ("A", "vllm_ascend/opp/op_kernel.bin"),
    ])
    assert opp["verdict"] == "native_rebuild_required"
    assert set(opp["native_paths"]) == {
        "vllm_ascend/opp/op_metadata.json",
        "vllm_ascend/opp/op_kernel.bin",
    }

    deleted = po.classify_diff([("D", "csrc/removed.cpp")])
    assert deleted["verdict"] == "native_rebuild_required"
    assert deleted["deleted_paths"] == ["csrc/removed.cpp"]

    empty = po.classify_diff([])
    assert empty["verdict"] == "no_change"
    assert empty["python_paths"] == [] and empty["native_paths"] == []


def test_plan_overlay_real_repo_and_mismatch_cleanup(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path)
    root = tmp_path / "overlay"
    plan = po.plan_overlay(repo, base, "HEAD", overlay_id="unit", overlay_root=root)
    try:
        assert plan["schema"] == po.PLAN_SCHEMA
        assert plan["base_rev"] == base
        assert plan["base_parent"] == base
        assert plan["candidate_rev"] == _git(repo, "rev-parse", "HEAD").strip()
        assert plan["overlay_id"] == "unit"
        assert plan["classification"]["verdict"] == "pure_python"
        assert {"a.py", "b.py"} <= set(plan["classification"]["python_paths"])
        for arm in ("base", "pr"):
            tree = plan["arms"][arm]["tree"]
            assert Path(tree).is_dir()
            assert plan["arms"][arm]["pythonpath"] == tree
            assert os.path.isabs(tree)
        assert len(plan["worktrees"]) == 2
        assert (Path(plan["arms"]["pr"]["tree"]) / "b.py").read_text() == "other = 3\n"
    finally:
        po.remove_overlay(plan)
    assert not root.exists()

    bad_root = tmp_path / "bad-overlay"
    with pytest.raises(ValueError) as excinfo:
        po.plan_overlay(repo, "HEAD", "HEAD", overlay_id="bad", overlay_root=bad_root)
    message = str(excinfo.value)
    assert "candidate" in message and "base" in message
    assert not bad_root.exists()
    assert not (Path(repo) / ".git" / "worktrees" / "bad").exists()


def test_stage_compiled_extensions_symlink_skip_escape_and_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = tmp_path / "site-packages" / "vllm_ascend"
    (installed / "sub").mkdir(parents=True)
    (installed / "_C.abi3.so").write_bytes(b"root-extension")
    (installed / "sub" / "_C_ops.so").write_bytes(b"sub-extension")
    outside = tmp_path / "outside.so"
    outside.write_bytes(b"outside")
    os.symlink(outside, installed / "_C_evil.so")

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "_C.abi3.so").write_bytes(b"keep-me")

    result = po.stage_compiled_extensions(overlay, installed)
    assert result["installed_package_dir"] == str(installed)
    assert "_C.abi3.so" in result["skipped_existing"]
    assert (overlay / "_C.abi3.so").read_bytes() == b"keep-me"
    assert "_C_evil.so" not in result["linked"]
    assert not os.path.lexists(overlay / "_C_evil.so")
    assert "_C_evil.so" in result["rejected_unsafe"]

    linked_sub = overlay / "sub" / "_C_ops.so"
    assert linked_sub.is_symlink()
    assert linked_sub.resolve() == (installed / "sub" / "_C_ops.so").resolve()
    assert not os.path.isabs(os.readlink(linked_sub))

    copy_overlay = tmp_path / "copy-overlay"

    def deny_symlink(*_args, **_kwargs):
        raise OSError("symlinks unavailable")

    monkeypatch.setattr(po.os, "symlink", deny_symlink)
    copied = po.stage_compiled_extensions(copy_overlay, installed)
    assert copied["mode"] == "copy"
    assert set(copied["linked"]) == {"_C.abi3.so", "sub/_C_ops.so"}
    assert all(mode == "copy" for mode in copied["modes"].values())
    destination = copy_overlay / "sub" / "_C_ops.so"
    assert destination.is_file() and not destination.is_symlink()
    assert destination.read_bytes() == b"sub-extension"


def test_cache_environment_is_absolute_isolated_and_not_home(tmp_path: Path) -> None:
    base_dir = tmp_path / "overlay"
    base_env = po.cache_environment("base", "ovl1", base_dir=base_dir)
    pr_env = po.cache_environment("pr", "ovl1", base_dir=base_dir)
    required = {
        "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CACHE_ROOT",
        "VLLM_ASSETS_CACHE", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX",
    }
    assert required <= set(base_env)
    home = str(Path.home())
    for env in (base_env, pr_env):
        for value in env.values():
            assert os.path.isabs(value)
            assert os.path.commonpath([value, str(base_dir)]) == str(base_dir)
            assert not value.startswith(home)
    for key in required:
        assert base_env[key] != pr_env[key]
        assert "/base/" in base_env[key].replace("\\", "/") and "/pr/" in pr_env[key].replace("\\", "/")

    default_env = po.cache_environment("base", "ovl2")
    overlay_root = os.path.abspath(po.OVERLAY_ROOT_TEMPLATE.format(overlay_id="ovl2"))
    for value in default_env.values():
        assert os.path.commonpath([value, overlay_root]) == overlay_root
        assert not value.startswith(home)

    with pytest.raises(ValueError):
        po.cache_environment("base", "ovl1", base_dir=Path.home())


def test_abba_schedule_shapes_and_bounds() -> None:
    assert po.abba_schedule(1) == [("base", "pr")]
    assert po.abba_schedule(2) == [("base", "pr"), ("pr", "base")]
    assert po.abba_schedule(4) == [
        ("base", "pr"), ("pr", "base"), ("base", "pr"), ("pr", "base"),
    ]
    for invalid in (0, 65):
        with pytest.raises(ValueError):
            po.abba_schedule(invalid)


def test_run_paired_trials_abba_order_and_partial_failure(tmp_path: Path) -> None:
    plan = _fake_plan(tmp_path)
    seen: list[tuple[int, str]] = []

    def runner(**kwargs):
        seen.append((kwargs["sequence"], kwargs["arm"]))
        assert os.path.isabs(kwargs["tree"])
        assert os.path.isabs(kwargs["pythonpath"])
        assert kwargs["env"]["TRITON_CACHE_DIR"].replace("\\", "/").endswith(f"/{kwargs['arm']}/triton")
        return {"duration_ms": 10.0 + kwargs["sequence"], "outputs_ok": True}

    result = po.run_paired_trials(plan, runner, trials=2)
    assert seen == [(0, "base"), (0, "pr"), (1, "pr"), (1, "base")]
    assert result["schema"] == po.TRIALS_SCHEMA
    assert result["status"] == "completed"
    assert result["environment_mode"] == "separate_contexts"
    assert len(result["records"]) == 4
    assert all(record["outputs_ok"] is True for record in result["records"])
    assert any("separate_contexts" in note for note in result["notes"])

    def failing(**kwargs):
        if kwargs["sequence"] == 1 and kwargs["arm"] == "base":
            raise RuntimeError("simulated arm crash")
        return {"duration_ms": 20.0}

    partial = po.run_paired_trials(plan, failing, trials=2)
    assert partial["status"] == "partial"
    assert len(partial["records"]) == 3
    assert any("simulated arm crash" in note for note in partial["notes"])
    assert partial["differences"]["pairs"][0]["status"] == "paired"
    assert partial["differences"]["pairs"][-1]["status"] == "unpaired"


def test_pair_differences_median_direction_and_unpaired() -> None:
    records = [
        {"trial": 1, "arm": "base", "duration_ms": 100.0, "sequence": 0},
        {"trial": 1, "arm": "pr", "duration_ms": 90.0, "sequence": 0},
        {"trial": 2, "arm": "base", "duration_ms": 100.0, "sequence": 1},
        {"trial": 2, "arm": "pr", "duration_ms": 110.0, "sequence": 1},
        {"trial": 3, "arm": "base", "duration_ms": 100.0, "sequence": 2},
    ]
    differences = po.pair_differences(records)
    assert len(differences["pairs"]) == 3
    assert differences["paired_median_delta_ms"] == pytest.approx(0.0)
    assert differences["paired_median_relative"] == pytest.approx(0.0)
    assert differences["direction_counts"] == {"faster": 1, "slower": 1, "equal": 0}
    unpaired = differences["pairs"][-1]
    assert unpaired["trial"] == 3
    assert unpaired["status"] == "unpaired"
    assert unpaired["reason"] == "missing pr arm"
    assert unpaired["pr_ms"] is None and unpaired["delta_ms"] is None
    assert differences["between_arm_distribution"]["base"]["count"] == 2

    warm = po.pair_differences(records, warmup=1)
    assert warm["paired_median_delta_ms"] == pytest.approx(10.0)
    assert 1 in warm["excluded_trials"]

    for bad_duration in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            po.pair_differences(
                [{"trial": 1, "arm": "base", "duration_ms": bad_duration, "sequence": 0}]
            )


def test_remove_overlay_refuses_unowned_root(tmp_path: Path) -> None:
    home = Path.home()
    home.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError):
        po.remove_overlay({"root": str(home), "worktrees": []})
    assert home.exists()
    with pytest.raises(ValueError):
        po.remove_overlay("/")
    with pytest.raises(ValueError):
        po.remove_overlay({"root": str(tmp_path.parent / "outside-overlay"), "worktrees": []})


def test_remove_overlay_guard_rejects_escaping_worktree(tmp_path: Path) -> None:
    root = tmp_path / "overlay"
    root.mkdir()
    outsider = tmp_path / "outsider"
    outsider.mkdir()
    result = po.remove_overlay({
        "root": str(root),
        "worktrees": [{"arm": "base", "path": str(outsider), "rev": "deadbeef"}],
    })
    assert result["failed_worktrees"][0]["path"] == str(outsider)
    assert outsider.is_dir()
    assert not root.exists()


def test_plan_overlay_allows_a_multi_commit_pr_branch(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path)
    (repo / "b.py").write_text("other = 4\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "second candidate commit")
    root = tmp_path / "overlay-multi"
    plan = po.plan_overlay(repo, base, "HEAD", overlay_id="multi",
                           overlay_root=root)
    try:
        assert plan["base_parent"] == base
        assert plan["candidate_parent"] != plan["candidate_rev"]
        assert plan["candidate_parent"] == _git(
            repo, "rev-parse", "HEAD^1").strip()
        assert plan["classification"]["verdict"] == "pure_python"
    finally:
        po.remove_overlay(plan)


def test_inert_directories_and_root_lint_configs_are_not_native() -> None:
    for path in ("benchmarks/tests/latency-tests.json", "typos.toml",
                 ".ruff.toml", "ruff.toml", "docs/guide.md"):
        kind, rule, inert = po._path_class(path)
        assert kind == "python", path
        assert rule is None, path
        assert inert is True, path
    kind, rule, inert = po._path_class("csrc/ops.cpp")
    assert kind == "native" and inert is False and rule


def test_triton_python_kernels_are_listed_but_stay_pure_python(tmp_path: Path) -> None:
    kernel = tmp_path / "vllm_ascend" / "ops" / "triton_ops.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("import triton\n@triton.jit\ndef kernel():\n    pass\n",
                      encoding="utf-8")
    classification = po.classify_diff([("M", "vllm_ascend/ops/triton_ops.py")],
                                      repo=str(tmp_path))
    assert classification["verdict"] == "pure_python"
    assert classification["triton_paths"] == ["vllm_ascend/ops/triton_ops.py"]
    assert classification["requires_abi_matched_build"] is False


def test_nested_shared_libraries_are_staged(tmp_path: Path) -> None:
    installed = tmp_path / "site-packages" / "vllm_ascend"
    nested = installed / "third_party" / "engram"
    nested.mkdir(parents=True)
    (nested / "libengram_hixl.so").write_bytes(b"nested-library")
    overlay = tmp_path / "overlay-nested"
    result = po.stage_compiled_extensions(overlay, installed)
    assert result["linked"] == ["third_party/engram/libengram_hixl.so"]
    staged = overlay / "third_party" / "engram" / "libengram_hixl.so"
    assert staged.is_symlink()
    assert staged.resolve() == (nested / "libengram_hixl.so").resolve()


def test_wrong_output_arms_are_excluded_from_delta_reporting() -> None:
    records = [
        {"trial": 1, "arm": "base", "duration_ms": 100.0, "outputs_ok": False},
        {"trial": 1, "arm": "pr", "duration_ms": 50.0, "outputs_ok": True},
        {"trial": 2, "arm": "base", "duration_ms": 100.0, "outputs_ok": True},
        {"trial": 2, "arm": "pr", "duration_ms": 90.0, "outputs_ok": True},
    ]
    differences = po.pair_differences(records)
    excluded = differences["pairs"][0]
    assert excluded["status"] == "excluded_output_mismatch"
    assert excluded["delta_ms"] is None
    assert differences["direction_counts"] == {"faster": 1, "slower": 0, "equal": 0}
    assert differences["paired_median_delta_ms"] == pytest.approx(-10.0)
    assert differences["excluded_output_mismatch_count"] == 1


def test_subprocess_trial_runner_reports_exit_status(tmp_path: Path) -> None:
    runner = po.subprocess_trial_runner(
        "python3 -c \"print('ok')\"", timeout_s=30.0)
    outcome = runner(arm="base", tree=str(tmp_path),
                     pythonpath=str(tmp_path),
                     env={"TRITON_CACHE_DIR": str(tmp_path / "triton")},
                     sequence=0, trial=1)
    assert outcome["returncode"] == 0
    assert outcome["outputs_ok"] is False
    assert outcome["duration_ms"] >= 0.0


def test_build_and_dependency_declarations_are_never_pure_python() -> None:
    paths = (
        "CMakeLists.txt", "requirements.txt", "setup.cfg",
        "csrc/CMakeLists.txt", "requirements/npu.txt", "constraints/base.in",
    )
    for path in paths:
        kind, rule, inert = po._path_class(path)
        assert kind == "native", path
        assert rule and "declaration" in rule, path
        assert inert is False, path
    classification = po.classify_diff([
        ("M", "CMakeLists.txt"), ("M", "requirements.txt"), ("M", "setup.cfg"),
    ])
    assert classification["verdict"] == "native_rebuild_required"
    assert classification["requires_abi_matched_build"] is True
    assert set(classification["native_paths"]) == {
        "CMakeLists.txt", "requirements.txt", "setup.cfg"}
    assert po._path_class("tests/CMakeLists.txt") == ("python", None, True)
    assert po._path_class("docs/requirements.txt") == ("python", None, True)


def test_stage_compiled_extensions_targets_worktree_package(tmp_path: Path) -> None:
    installed = tmp_path / "site-packages" / "vllm_ascend"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("", encoding="utf-8")
    (installed / "_C.so").write_bytes(b"installed-extension")
    tree = tmp_path / "overlay" / "base"
    package = tree / "vllm_ascend"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")

    result = po.stage_compiled_extensions(tree, installed)
    staged = package / "_C.so"
    assert staged.is_symlink()
    assert staged.resolve() == (installed / "_C.so").resolve()
    assert not (tree / "_C.so").exists()
    assert result["linked"] == ["_C.so"]

    direct = tmp_path / "direct"
    direct.mkdir()
    (direct / "__init__.py").write_text("", encoding="utf-8")
    po.stage_compiled_extensions(direct, installed)
    assert (direct / "_C.so").is_symlink()

    bare = tmp_path / "bare-tree"
    bare.mkdir()
    po.stage_compiled_extensions(bare, installed)
    assert (bare / "_C.so").is_symlink()


def test_subprocess_trial_runner_prefers_device_timed_receipt(tmp_path: Path) -> None:
    code = ("import json, time; time.sleep(0.05); "
            "print(json.dumps({'duration_ms': 1.5, 'outputs_ok': True}))")
    runner = po.subprocess_trial_runner([sys.executable, "-c", code], timeout_s=30.0)
    outcome = runner(arm="base", tree=str(tmp_path), pythonpath=str(tmp_path),
                     env={}, sequence=0, trial=1)
    assert outcome["duration_ms"] == pytest.approx(1.5)
    assert outcome["wall_duration_ms"] > outcome["duration_ms"]
    assert outcome["returncode"] == 0
    assert outcome["outputs_ok"] is True

    failing = po.subprocess_trial_runner(
        [sys.executable, "-c",
         "import json; print(json.dumps({'minimum_ms': 2.0})); raise SystemExit(3)"],
        timeout_s=30.0)
    failed = failing(arm="pr", tree=str(tmp_path), pythonpath=str(tmp_path),
                     env={}, sequence=0, trial=1)
    assert failed["duration_ms"] == pytest.approx(2.0)
    assert failed["returncode"] == 3
    assert failed["outputs_ok"] is False

    mismatch = po.subprocess_trial_runner(
        [sys.executable, "-c",
         "import json; print(json.dumps({'duration_ms': 3.0, 'validated': False}))"],
        timeout_s=30.0)
    invalid = mismatch(arm="pr", tree=str(tmp_path), pythonpath=str(tmp_path),
                       env={}, sequence=0, trial=1)
    assert invalid["returncode"] == 0
    assert invalid["outputs_ok"] is False


def test_failed_trial_arms_report_failed_and_cli_exits_nonzero(tmp_path: Path) -> None:
    plan = _fake_plan(tmp_path)
    fail_argv = [sys.executable, "-c", "raise SystemExit(1)"]
    fail_cmd = f'"{sys.executable.replace(chr(92), "/")}" -c "raise SystemExit(1)"'
    runner = po.subprocess_trial_runner(fail_argv, timeout_s=30.0)
    result = po.run_paired_trials(plan, runner, trials=2)
    assert result["status"] == "failed"
    assert result["differences"]["eligible_pairs"] == 0
    assert len(result["records"]) == 4
    assert all(record["outputs_ok"] is False for record in result["records"])
    assert all(record["returncode"] != 0 for record in result["records"])

    repo, base = _make_repo(tmp_path)
    root = tmp_path / "overlay-cli"
    rc = po.main([
        "--repo", str(repo), "--base", base, "--candidate", "HEAD",
        "--overlay-id", "cli", "--overlay-root", str(root),
        "--trial-cmd", fail_cmd, "--trials", "1", "--remove",
    ])
    assert rc == 1
    assert not root.exists()


def test_main_removes_overlay_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, base = _make_repo(tmp_path)
    root = tmp_path / "overlay-timeout"

    def timeout_runner(_command):
        def runner(**_kwargs):
            raise TimeoutError("simulated child timeout")
        return runner

    monkeypatch.setattr(po, "subprocess_trial_runner", timeout_runner)
    with pytest.raises(TimeoutError, match="simulated child timeout"):
        po.main([
            "--repo", str(repo), "--base", base, "--candidate", "HEAD",
            "--overlay-id", "timeout", "--overlay-root", str(root),
            "--trial-cmd", "true", "--trials", "1", "--remove",
        ])
    assert not root.exists()


def test_multiline_indented_json_receipt_preserves_false_verdict(tmp_path: Path) -> None:
    import sys as _sys

    repo, base = _make_repo(tmp_path)
    root = tmp_path / "overlay-multiline"
    plan = po.plan_overlay(
        repo, base, "HEAD", overlay_id="multiline", overlay_root=root
    )
    try:
        cmd = [
            _sys.executable,
            "-c",
            "import json; print('log line'); print(json.dumps({'outputs_ok': False, 'duration_ms': 0.002}, indent=2))",
        ]
        result = po.run_paired_trials(
            plan, po.subprocess_trial_runner(cmd), trials=1
        )
        assert result["status"] == "failed"
        assert result["differences"]["eligible_pairs"] == 0
        assert all(r["outputs_ok"] is False for r in result["records"])
        assert all(r["duration_ms"] == pytest.approx(0.002) for r in result["records"])
    finally:
        po.remove_overlay(plan)


def _registered_worktrees(repo: Path) -> list[str]:
    porcelain = _git(repo, "worktree", "list", "--porcelain")
    return [
        line.split(" ", 1)[1].strip()
        for line in porcelain.splitlines()
        if line.startswith("worktree ")
    ]


def test_main_cleans_up_worktrees_on_runtime_exception_and_keyboard_interrupt_without_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, base = _make_repo(tmp_path)

    # 1. RuntimeError mid-run (NO --remove flag) must still remove all worktrees.
    root_err = tmp_path / "overlay-runtime-err"

    def crashing_stage(*_args, **_kwargs):
        raise RuntimeError("simulated staging failure")

    monkeypatch.setattr(po, "stage_compiled_extensions", crashing_stage)
    rc_err = po.main([
        "--repo", str(repo), "--base", base, "--candidate", "HEAD",
        "--overlay-id", "errclean", "--overlay-root", str(root_err),
        "--installed-package-dir", str(tmp_path),
    ])
    assert rc_err == 1
    assert not root_err.exists()
    assert len(_registered_worktrees(repo)) == 1

    # 2. KeyboardInterrupt mid-trials (NO --remove flag) cleans up and exits 130.
    root_kb = tmp_path / "overlay-kbint"

    def kb_runner(_command):
        def runner(**_kwargs):
            raise KeyboardInterrupt()
        return runner

    monkeypatch.setattr(po, "subprocess_trial_runner", kb_runner)
    rc_kb = po.main([
        "--repo", str(repo), "--base", base, "--candidate", "HEAD",
        "--overlay-id", "kbclean", "--overlay-root", str(root_kb),
        "--trial-cmd", "true", "--trials", "1",
    ])
    assert rc_kb == 128 + int(signal.SIGINT)
    assert not root_kb.exists()
    assert len(_registered_worktrees(repo)) == 1

    # 3. Unexpected exception inside run_paired_trials still removes all worktrees.
    root_exc = tmp_path / "overlay-custom-exc"

    def crashing_trials(*_args, **_kwargs):
        raise ZeroDivisionError("unexpected internal crash")

    monkeypatch.setattr(po, "run_paired_trials", crashing_trials)
    with pytest.raises(ZeroDivisionError, match="unexpected internal crash"):
        po.main([
            "--repo", str(repo), "--base", base, "--candidate", "HEAD",
            "--overlay-id", "boomclean", "--overlay-root", str(root_exc),
            "--trial-cmd", "true", "--trials", "1",
        ])
    assert not root_exc.exists()
    assert len(_registered_worktrees(repo)) == 1


def test_main_in_process_signal_traps_cleanup_and_restore_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, base = _make_repo(tmp_path)
    orig_sigint = signal.getsignal(signal.SIGINT)
    sigterm = getattr(signal, "SIGTERM", None)
    orig_sigterm = signal.getsignal(sigterm) if sigterm is not None else None

    signals_to_test = [signal.SIGINT]
    if sigterm is not None and os.name != "nt":
        signals_to_test.append(sigterm)

    for sig in signals_to_test:
        root = tmp_path / f"overlay-inproc-{int(sig)}"

        def sig_runner(_command, _sig=sig, _root=root):
            def runner(**_kwargs):
                # Prove both worktrees exist right before the signal hits.
                assert (_root / "base").is_dir() and (_root / "pr").is_dir()
                assert len(_registered_worktrees(repo)) == 3
                signal.raise_signal(_sig)
                return {"duration_ms": 1.0, "outputs_ok": True}
            return runner

        monkeypatch.setattr(po, "subprocess_trial_runner", sig_runner)
        rc = po.main([
            "--repo", str(repo), "--base", base, "--candidate", "HEAD",
            "--overlay-id", f"inproc-{int(sig)}", "--overlay-root", str(root),
            "--trial-cmd", "true", "--trials", "1",
        ])
        assert rc == 128 + int(sig)
        assert not root.exists()
        assert len(_registered_worktrees(repo)) == 1
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        if sigterm is not None:
            assert signal.getsignal(sigterm) is orig_sigterm

    # Non-main-thread execution skips signal.signal cleanly without raising ValueError.
    root_thread = tmp_path / "overlay-worker-thread"
    thread_rc: list[int] = []
    thread_exc: list[BaseException] = []

    def worker() -> None:
        try:
            thread_rc.append(po.main([
                "--repo", str(repo), "--base", base, "--candidate", "HEAD",
                "--overlay-id", "threadsafe", "--overlay-root", str(root_thread),
                "--remove",
            ]))
        except BaseException as exc:  # pragma: no cover
            thread_exc.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=30.0)
    assert not thread_exc
    assert thread_rc == [0]
    assert not root_thread.exists()
    assert len(_registered_worktrees(repo)) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX subprocess SIGINT/SIGTERM delivery test")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_real_subprocess_signal_leaves_zero_residual_worktrees(
    tmp_path: Path, sig: signal.Signals,
) -> None:
    repo, base = _make_repo(tmp_path)
    root = tmp_path / f"overlay-subproc-{int(sig)}"
    ready_flag = tmp_path / f"ready-{int(sig)}.flag"
    # Child signals readiness outside the overlay root and exits automatically if parent dies.
    waiter = tmp_path / f"waiter-{int(sig)}.py"
    waiter.write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(ready_flag)!r}).write_text('ready', encoding='utf-8')\n"
        "ppid = os.getppid()\n"
        "deadline = time.monotonic() + 20.0\n"
        "while time.monotonic() < deadline and os.getppid() == ppid:\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    trial_cmd = f'"{sys.executable}" "{waiter}"'
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    proc = subprocess.Popen(
        [
            sys.executable, "-m", 'mindie_agent.profiler', "bench", "pr-ab",
            "--repo", str(repo),
            "--base", base,
            "--candidate", "HEAD",
            "--overlay-id", f"subproc-{int(sig)}",
            "--overlay-root", str(root),
            "--trial-cmd", trial_cmd,
            "--trials", "1",
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_flag.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"pr-ab exited early ({proc.returncode}) before trial started: out={out!r} err={err!r}"
                )
            assert time.monotonic() < deadline, "timed out waiting for pr-ab trial to start"
            time.sleep(0.02)
        # Confirm both temporary Git worktrees exist before sending signal.
        assert (root / "base").is_dir() and (root / "pr").is_dir()
        assert len(_registered_worktrees(repo)) == 3
        proc.send_signal(sig)
        _out, _err = proc.communicate(timeout=20.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
    assert proc.returncode == 128 + int(sig)
    assert not root.exists()
    assert len(_registered_worktrees(repo)) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX subprocess SIGINT/SIGTERM orphan-child test")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_rc2_signal_kills_non_self_exiting_trial_child_and_removes_worktrees(
    tmp_path: Path, sig: signal.Signals,
) -> None:
    """RC-2(a): SIGTERM/SIGINT must kill trial subprocesses that do NOT self-exit on parent death."""
    repo, base = _make_repo(tmp_path)
    root = tmp_path / f"mindie_pr_overlay_orphan_{int(sig)}"
    pid_file = tmp_path / f"child-{int(sig)}.pid"
    sleeper = tmp_path / f"sleeper-{int(sig)}.py"
    sleeper.write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    trial_cmd = f'"{sys.executable}" "{sleeper}"'
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    proc = subprocess.Popen(
        [
            sys.executable, "-B", "-m", 'mindie_agent.profiler', "bench", "pr-ab",
            "--repo", str(repo),
            "--base", base,
            "--candidate", "HEAD",
            "--overlay-id", f"orphan-{int(sig)}",
            "--overlay-root", str(root),
            "--trial-cmd", trial_cmd,
            "--trials", "1",
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    cpid: int | None = None
    try:
        deadline = time.monotonic() + 15.0
        while not pid_file.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"pr-ab exited early ({proc.returncode}): out={out!r} err={err!r}"
                )
            assert time.monotonic() < deadline, "timed out waiting for trial child PID"
            time.sleep(0.02)
        cpid = int(pid_file.read_text(encoding="utf-8").strip())
        proc.send_signal(sig)
        _out, _err = proc.communicate(timeout=20.0)
        assert proc.returncode == 128 + int(sig)
        assert not root.exists()
        assert len(_registered_worktrees(repo)) == 1
        assert storage_locks.process_exited(cpid) is True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
        if cpid is not None:
            with contextlib.suppress(OSError):
                os.kill(cpid, signal.SIGKILL)


def test_rc2_failed_trial_without_remove_cleans_worktrees_and_atexit_trap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-2(b/c): Failing trials without --remove still clean worktrees; atexit trap is registered & idempotent."""
    import atexit
    import json

    repo, base = _make_repo(tmp_path)
    root = tmp_path / "mindie_pr_overlay_failed_noremove"
    out_file = tmp_path / "result.json"
    fail_cmd = f'"{Path(sys.executable).as_posix()}" -c "raise SystemExit(1)"'

    registered: list[Any] = []
    unregistered: list[Any] = []
    orig_reg = atexit.register
    orig_unreg = atexit.unregister

    def spy_reg(fn: Any, *args: Any, **kwargs: Any) -> Any:
        registered.append(fn)
        return orig_reg(fn, *args, **kwargs)

    def spy_unreg(fn: Any) -> None:
        unregistered.append(fn)
        orig_unreg(fn)

    monkeypatch.setattr(atexit, "register", spy_reg)
    monkeypatch.setattr(atexit, "unregister", spy_unreg)

    rc = po.main([
        "--repo", str(repo), "--base", base, "--candidate", "HEAD",
        "--overlay-root", str(root), "--overlay-id", "failed-noremove",
        "--trial-cmd", fail_cmd, "--trials", "1", "--out", str(out_file),
    ])
    assert rc == 1
    assert not root.exists()
    assert len(_registered_worktrees(repo)) == 1
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["trials"]["status"] == "failed"
    assert len(registered) == 1 and unregistered == registered

    # Verify idempotent atexit callback removes an active overlay when invoked before finally.
    root_atexit = tmp_path / "mindie_pr_overlay_atexit"
    plan = po.plan_overlay(repo, base, "HEAD", overlay_id="atexit-direct", overlay_root=root_atexit)
    assert root_atexit.exists() and len(_registered_worktrees(repo)) == 3
    cb = po._make_atexit_cleanup({"plan": plan, "done": False})
    cb()
    assert not root_atexit.exists()
    assert len(_registered_worktrees(repo)) == 1
    # Second invocation is a safe no-op.
    cb()
    assert len(_registered_worktrees(repo)) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group grandchild teardown test")
def test_rc2_r2_sigterm_and_timeout_kill_pipe_holding_grandchild_without_hang(
    tmp_path: Path,
) -> None:
    """RC-2(a) R2: pipe-holding grandchild is killed immediately on SIGTERM and timeout."""
    import shlex

    gc_pid_file = tmp_path / "grandchild.pid"
    grandchild_script = tmp_path / "grandchild.py"
    grandchild_script.write_text(
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    parent_script = tmp_path / "parent_sigterm.py"
    parent_script.write_text(
        "import os, pathlib, signal, subprocess, sys, time\n"
        "pid_file = pathlib.Path(sys.argv[2])\n"
        "subprocess.Popen([sys.executable, '-B', sys.argv[1], str(pid_file)])\n"
        "deadline = time.monotonic() + 5.0\n"
        "while not pid_file.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "os.kill(os.getppid(), signal.SIGTERM)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    old = po._install_cleanup_signal_traps({"cleaning": False, "signal": None})
    t0 = time.monotonic()
    try:
        with pytest.raises(po._OverlayInterrupted):
            po.subprocess_trial_runner(
                shlex.join([sys.executable, "-B", str(parent_script), str(grandchild_script), str(gc_pid_file)])
            )(
                arm="base", tree=str(tmp_path), pythonpath=str(tmp_path),
                env={}, trial=1, sequence=0,
            )
        blocked_s = time.monotonic() - t0
    finally:
        po._restore_signal_handlers(old)
    assert blocked_s < 0.5
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    dead = False
    for _ in range(20):
        if storage_locks.process_exited(gc_pid) is True:
            dead = True
            break
        time.sleep(0.02)
    assert dead

    # Timeout path also kills pipe-holding grandchild promptly without hanging communicate().
    gc_to_pid_file = tmp_path / "grandchild_timeout.pid"
    parent_to_script = tmp_path / "parent_timeout.py"
    parent_to_script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "pid_file = pathlib.Path(sys.argv[2])\n"
        "subprocess.Popen([sys.executable, '-B', sys.argv[1], str(pid_file)])\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    t1 = time.monotonic()
    with pytest.raises(TimeoutError):
        po.subprocess_trial_runner(
            [sys.executable, "-B", str(parent_to_script), str(grandchild_script), str(gc_to_pid_file)],
            timeout_s=0.35,
        )(
            arm="base", tree=str(tmp_path), pythonpath=str(tmp_path),
            env={}, trial=1, sequence=0,
        )
    assert time.monotonic() - t1 < 1.5
    if gc_to_pid_file.exists():
        gc_to_pid = int(gc_to_pid_file.read_text(encoding="utf-8").strip())
        assert storage_locks.process_exited(gc_to_pid) is True


def test_rc2_r2_custom_overlay_root_atexit_retry_and_mixed_clock_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-2(b/c) R2: custom overlay root cleanup, atexit retry on transient OSError, mixed-clock exclusion."""
    import atexit
    from unittest.mock import patch

    # 1. Custom non-/tmp overlay root planned by plan_overlay is removable by remove_overlay;
    #    forbidden system/home roots are rejected BEFORE os.mkdir.
    custom_root = os.path.join(os.path.abspath(os.sep), "virtual-scratch", "custom-overlay")
    orig_isdir = os.path.isdir
    with (
        patch.object(po.os, "mkdir") as mk,
        patch.object(po.os.path, "isdir", side_effect=lambda p: True if os.path.abspath(p) == os.path.dirname(custom_root) else orig_isdir(p)),
        patch.object(po, "_git", return_value=b""),
        patch.object(po, "_resolved_commit", side_effect=["a" * 40, "b" * 40, "a" * 40]),
    ):
        owned = po.plan_overlay(".", "base", "pr", overlay_id="t", overlay_root=custom_root)
        assert mk.call_count == 1
        res = po.remove_overlay(owned)
        assert res["root_removed"] is True

    with (
        patch.object(po.os, "mkdir") as mk_bad,
        patch.object(po, "_git", return_value=b""),
        patch.object(po, "_resolved_commit", side_effect=["a" * 40, "b" * 40, "a" * 40]),
    ):
        with pytest.raises(ValueError, match="forbidden"):
            po.plan_overlay(".", "base", "pr", overlay_id="badhome", overlay_root=str(Path.home() / "ovl"))
        assert mk_bad.call_count == 0

    # 2. _make_atexit_cleanup retries after transient PermissionError and only marks done on success.
    with patch.object(po, "remove_overlay", side_effect=[PermissionError("busy"), {"failed_worktrees": []}]) as rm:
        st = {"plan": owned, "done": False}
        cb = po._make_atexit_cleanup(st)
        cb()
        assert rm.call_count == 1 and st["done"] is False
        cb()
        assert rm.call_count == 2 and st["done"] is True
        cb()
        assert rm.call_count == 2

    # 3. main() keeps atexit cleanup registered if remove_overlay fails in finally during an error.
    repo, base = _make_repo(tmp_path)
    root_retry = tmp_path / "mindie_pr_overlay_retry"
    registered: list[Any] = []
    unregistered: list[Any] = []
    orig_reg, orig_unreg = atexit.register, atexit.unregister
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: (registered.append(fn), orig_reg(fn, *a, **k))[1])
    monkeypatch.setattr(atexit, "unregister", lambda fn: (unregistered.append(fn), orig_unreg(fn))[1])
    orig_remove = po.remove_overlay
    rm_attempts = [0]

    def flaky_remove(plan_arg: Any) -> dict[str, Any]:
        rm_attempts[0] += 1
        if rm_attempts[0] == 1:
            raise PermissionError("transient lock")
        return orig_remove(plan_arg)

    monkeypatch.setattr(po, "remove_overlay", flaky_remove)
    try:
        rc = po.main([
            "--repo", str(repo), "--base", base, "--candidate", "HEAD",
            "--overlay-id", "retry-cb", "--overlay-root", str(root_retry),
            "--trial-cmd", f'"{Path(sys.executable).as_posix()}" -c "raise SystemExit(1)"',
            "--trials", "1",
        ])
        # PermissionError propagates because in_flight is False when trials returned failed normally;
        # either way atexit cleanup MUST still be registered to retry!
        assert rc == 1
    except PermissionError:
        pass
    assert len(registered) == 1 and registered[0] not in unregistered
    registered[0]()
    orig_unreg(registered[0])
    assert not root_retry.exists()

    # 4. Mixed-clock pairs (device_receipt vs wall) are excluded from pair_differences & run_paired_trials.
    diff = po.pair_differences([
        {"trial": 1, "arm": "base", "duration_ms": 1.0, "clock_source": "device_receipt"},
        {"trial": 1, "arm": "pr", "duration_ms": 57.6, "clock_source": "wall"},
        {"trial": 2, "arm": "base", "duration_ms": 1.0, "clock_source": "device_receipt"},
        {"trial": 2, "arm": "pr", "duration_ms": 0.9, "clock_source": "device_receipt"},
    ])
    assert diff["eligible_pairs"] == 1
    assert diff["excluded_pairs"] == 1
    assert diff["excluded_clock_mismatch_count"] == 1
    assert diff["excluded_output_mismatch_count"] == 0
    assert diff["pairs"][0]["status"] == "excluded_clock_mismatch"
    assert diff["paired_median_delta_ms"] == pytest.approx(-0.1)

    plan_mixed = _fake_plan(tmp_path)
    script = tmp_path / "mixed_clock_arm.py"
    script.write_text(
        "import json, os\n"
        "if os.path.basename(os.getcwd()) == 'base':\n"
        "    print(json.dumps({'duration_ms': 1.0, 'outputs_ok': True}))\n"
        "else:\n"
        "    print(json.dumps({'outputs_ok': True}))\n",
        encoding="utf-8",
    )
    res_mixed = po.run_paired_trials(
        plan_mixed,
        po.subprocess_trial_runner([sys.executable, "-B", str(script)], timeout_s=30.0),
        trials=1,
    )
    assert res_mixed["status"] == "failed"
    assert res_mixed["differences"]["eligible_pairs"] == 0
    assert res_mixed["differences"]["excluded_clock_mismatch_count"] == 1
    assert {r["arm"]: r["clock_source"] for r in res_mixed["records"]} == {
        "base": "device_receipt",
        "pr": "wall",
    }

