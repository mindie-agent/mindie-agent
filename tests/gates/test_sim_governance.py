# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CI gate tests for `mindie_sim` architecture governance, parity, and magic-number policy."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_ARCH_GATE = REPO_ROOT / "scripts" / "ci" / "sim" / "check_arch_governance.py"
PROFILER_MAGIC_GATE = REPO_ROOT / "scripts" / "ci" / "profiler" / "check_no_magic_numbers.py"

@pytest.mark.tier0
def test_profiler_magic_number_gate_semantic_constants_and_antitautology(tmp_path: Path) -> None:
    """Profiler magic gate allows semantic UPPER_SNAKE_CASE & structural slices while blocking magic/tautologies."""
    clean_file = tmp_path / "clean.py"
    clean_file.write_text(
        "FIA_COMPACT_INPUT_COUNT = 7\n"
        "MLA_FULL_SLOTS = (0, 1, 2, 6, 14)\n"
        "def check(inputs):\n"
        "    if len(inputs) != 7:\n"
        "        return False\n"
        "    return inputs[3:7] != ()\n",
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, "-B", str(PROFILER_MAGIC_GATE), "--root", f"clean={clean_file}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr

    for bad_name, bad_code in (
        ("tautology.py", "SEVEN = 7\n"),
        ("tautology_zero.py", "ZERO = 0\n"),
        ("inline_magic.py", "def scale(x):\n    return x * 3.7\n"),
        ("func_local_upper.py", "def f():\n    LOCAL_CAP = 42\n    return LOCAL_CAP\n"),
    ):
        bad_file = tmp_path / bad_name
        bad_file.write_text(bad_code, encoding="utf-8")
        proc_bad = subprocess.run(
            [sys.executable, "-B", str(PROFILER_MAGIC_GATE), "--root", f"bad={bad_file}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc_bad.returncode == 1, f"{bad_name} unexpectedly passed: {proc_bad.stdout}"


@pytest.mark.tier0
def test_canonical_observed_contracts_single_owner_and_magic_gate() -> None:
    """Duplicated observed_contracts mirrors stay retired and canonical contract modules pass magic gate."""
    assert not (REPO_ROOT / "mindie_agent" / "sim" / "observed_contracts").exists()
    assert not (REPO_ROOT / "mindie_agent" / "profiler" / "observed_contracts").exists()
    canonical_modules = (
        REPO_ROOT / "mindie_agent" / "contracts" / "attention.py",
        REPO_ROOT / "mindie_agent" / "contracts" / "fusion.py",
        REPO_ROOT / "mindie_agent" / "contracts" / "matrix.py",
        REPO_ROOT / "mindie_agent" / "contracts" / "moe.py",
        REPO_ROOT / "mindie_agent" / "contracts" / "signatures.py",
        REPO_ROOT / "mindie_agent" / "contracts" / "vocabulary.py",
    )
    cmd = [sys.executable, "-B", str(PROFILER_MAGIC_GATE)]
    for path in canonical_modules:
        assert path.is_file(), f"Missing canonical contract module: {path}"
        cmd.extend(["--root", f"{path.stem}={path}"])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Magic-number gate failed on canonical contracts:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
@pytest.mark.case_timeout(190)  # Allow the strict subprocess its declared 180 s budget.
def test_sim_arch_governance_strict_zero_violations() -> None:
    """Full strict mindie_sim architecture governance (AG001..AG020, AG012, AG015) passes with 0 violations."""
    proc = subprocess.run(
        [sys.executable, "-B", str(SIM_ARCH_GATE), "--root", str(REPO_ROOT), "--strict"],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"sim arch governance --strict failed:\n{proc.stdout}\n{proc.stderr}"
