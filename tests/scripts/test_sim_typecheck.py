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

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_gate():
    spec = importlib.util.spec_from_file_location(
        "check_sim_typecheck",
        ROOT / "scripts" / "ci" / "check_sim_typecheck.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["check_sim_typecheck"] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_repo(repo: Path) -> None:
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)


def test_suppression_scanner_catches_type_ignore_and_cast_any() -> None:
    gate = _load_gate()
    src = (
        "from typing import Any, cast\n"
        "def f(x: object) -> int:\n"
        "    y = cast(Any, x)\n"
        "    return y.foo  # type: ignore[no-any-return]\n"
    )
    hits = gate.scan_suppressions("mindie_agent/sim/sample.py", src)
    rules = {h.rule for h in hits}
    assert rules == {"TC_IGNORE", "TC_CAST_ANY"}


@pytest.mark.skipif(
    _load_gate().find_mypy_command() is None,
    reason="mypy dev dependency not installed in test environment",
)
def test_diff_ratchet_enforces_real_mypy_and_blocks_new_errors(tmp_path: Path) -> None:
    gate = _load_gate()
    mypy_cmd = gate.find_mypy_command()
    assert mypy_cmd is not None

    repo = tmp_path / "repo"
    sim_dir = repo / "mindie_agent" / "sim"
    sim_dir.mkdir(parents=True)
    (repo / "mindie_agent" / "__init__.py").write_text("", encoding="utf-8")
    (sim_dir / "__init__.py").write_text("", encoding="utf-8")

    # Legacy file with 1 pre-existing error
    legacy = sim_dir / "legacy.py"
    legacy.write_text(
        "def old_bug(x: int) -> str:\n    return x\n",
        encoding="utf-8",
    )
    _init_repo(repo)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True)

    # 1. Clean new file passes
    clean_new = sim_dir / "clean_new.py"
    clean_new.write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class Spec:\n"
        "    heads: int\n"
        "def double_heads(spec: Spec) -> int:\n"
        "    return spec.heads * 2\n",
        encoding="utf-8",
    )
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/sim/clean_new.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert hits == []

    # 2. Broken new file fails closed on real attr-defined error
    bad_new = sim_dir / "bad_new.py"
    bad_new.write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class Spec:\n"
        "    heads: int\n"
        "def broken(spec: Spec) -> int:\n"
        "    return spec.missing_field\n",
        encoding="utf-8",
    )
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/sim/bad_new.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert any(h.code == "attr-defined" for h in hits)

    # 3. Legacy file: adding a 2nd error fails closed, while fixing or leaving untouched passes
    legacy.write_text(
        "def old_bug(x: int) -> str:\n    return x\n"
        "def new_bug(y: str) -> int:\n    return y\n",
        encoding="utf-8",
    )
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/sim/legacy.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert len(hits) == 1 and hits[0].code == "return-value"

    # 4. Cheating by slapping `# type: ignore` on the pre-existing error fails closed!
    legacy.write_text(
        "def old_bug(x: int) -> str:\n    return x  # type: ignore[return-value]\n",
        encoding="utf-8",
    )
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/sim/legacy.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert any(h.rule == "TC_IGNORE" for h in hits)

    # 5. Genuinely fixing the legacy error passes with 0 findings
    legacy.write_text(
        "def old_bug(x: int) -> str:\n    return str(x)\n",
        encoding="utf-8",
    )
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/sim/legacy.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert hits == []

    # 6. Verify mindie_agent/profiler/ (non-sim package) is ALSO enforced by mypy gate!
    prof_dir = repo / "mindie_agent" / "profiler"
    prof_dir.mkdir(parents=True)
    (prof_dir / "__init__.py").write_text("", encoding="utf-8")
    bad_prof = prof_dir / "bad_prof.py"
    bad_prof.write_text("def bad(x: int) -> str:\n    return x\n", encoding="utf-8")
    hits, err = gate.scan_diff_ratchet(repo, repo, ["mindie_agent/profiler/bad_prof.py"], "HEAD", mypy_cmd=mypy_cmd)
    assert err is None
    assert any(h.code == "return-value" for h in hits)
