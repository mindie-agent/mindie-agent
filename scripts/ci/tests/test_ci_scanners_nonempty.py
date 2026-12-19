# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Exercise CI scanners through their CLI with observed reads and planted failures."""

from __future__ import annotations

import os
import re
import runpy
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CI = ROOT / "scripts/ci"
PKG = Path("mindie_agent")
NEGATIVE = PKG / "sim/g5_negative.py"
ASSET = PKG / "profiler/data/ascend_hardware_presets.json"


@dataclass(frozen=True, slots=True)
class Scanner:
    name: str
    path: Path
    bad: bytes
    diagnostic: str
    root_flag: str = "--root"
    options: tuple[str, ...] = ()
    scope: Path = PKG


SCANNERS = (
    Scanner("check_lf_eol", NEGATIVE, b"pass\r\n", "CRLF line endings"),
    Scanner("check_no_raw_kill0", NEGATIVE, b"import os\nos.kill(123, 0)\n", "signal-0"),
    Scanner(
        "check_win_no_window",
        NEGATIVE,
        b"import subprocess\nsubprocess.run(['example'])\n",
        "subprocess.run",
    ),
    Scanner("check_license_headers", NEGATIVE, b"pass\n", "missing leading Huawei"),
    Scanner("check_data_sha256", ASSET, b"{}\n", "asset seal mismatch", "--repo"),
    Scanner(
        "check_cann_firewall",
        PKG / "acl.h",
        b"/* restricted basename sentinel */\n",
        "acl.h",
        "--repo",
    ),
    Scanner(
        "check_cann_firewall",
        PKG / "g5_negative.txt",
        b"\x7fELF" + bytes(60),
        "g5_negative.txt",
        "--repo",
    ),
    Scanner(
        "check_monorepo_isolation",
        NEGATIVE,
        b"from ..profiler import cli\n",
        "forbidden layer edge sim -> profiler",
    ),
    Scanner(
        "check_monorepo_isolation",
        NEGATIVE,
        b"def bad(self):\n    return 'measure' in self.timer.__dict__\n",
        "timer __dict__ measure probe",
    ),
    Scanner("check_monorepo_isolation", NEGATIVE, b"pass\n", "unreachable from production"),
    Scanner(
        "check_monorepo_isolation", Path("src/g5_negative.py"), b"pass\n", "legacy src/ tree exists"
    ),
    # This gate reads Markdown, including its AGENTS.md rules and relative link targets.
    Scanner(
        "check_docs_and_agents",
        Path("docs/g5_negative.md"),
        b"[missing](../mindie_agent/g5_missing.py)\n",
        "broken relative link",
        scope=Path("docs"),
    ),
    Scanner("check_cross_platform_safety", NEGATIVE, b"import fcntl\n", "fcntl"),
    Scanner(
        "check_dfx_no_silent_suppression",
        NEGATIVE,
        b"def write(path):\n    try:\n        path.write_text('x')\n    except TimeoutError:\n        pass\n",
        "DFX005",
    ),
    Scanner(
        "check_enterprise_net_invariants",
        NEGATIVE,
        b"import ssl\nssl._create_unverified_context()\n",
        "ENT001",
    ),
    Scanner(
        "check_timeout_before_oserror",
        NEGATIVE,
        b"try:\n    pass\nexcept OSError:\n    raise\n",
        "except OSError without preceding except TimeoutError",
    ),
    Scanner("sim/check_arch_governance", NEGATIVE, b"def :\n", "syntax_error"),
    Scanner(
        "sim/check_operator_provenance",
        PKG / "sim/prediction/operators/g5_negative.py",
        b"def :\n",
        "source_scan_failed",
    ),
    Scanner(
        "profiler/check_no_magic_numbers",
        PKG / "profiler/g5_negative.py",
        b"def execute(data):\n    return data * 73281\n",
        "g5_negative.py",
        scope=PKG / "profiler",
    ),
)


def run_scanner(monkeypatch, name: str, argv: tuple[str, ...], root: Path) -> int:
    script = CI / f"{name}.py"
    with monkeypatch.context() as patch:
        patch.chdir(root)
        patch.syspath_prepend(str(script.parent))
        patch.setattr(sys, "argv", [str(script), *argv])
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            return exc.code or 0
    return 0


def arguments(scanner: Scanner, root: Path) -> tuple[str, ...]:
    if scanner.name == "profiler/check_no_magic_numbers":
        return ("--root", f"production={root / scanner.scope}")
    return (scanner.root_flag, str(root), *scanner.options)


def real_scanners() -> list[Scanner]:
    return list({scanner.name: scanner for scanner in reversed(SCANNERS)}.values())


@pytest.mark.parametrize("scanner", real_scanners(), ids=lambda scanner: scanner.name)
def test_scanner_reads_real_files(scanner, monkeypatch, tmp_path):
    visited: set[Path] = set()
    real_open, real_os_open = Path.open, os.open
    scope = ROOT / scanner.scope
    visit_log = tmp_path / "visited_paths.txt"
    visit_fd = real_os_open(str(visit_log), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)

    def record(path):
        if isinstance(path, (str, Path)):
            candidate = Path(path)
            if candidate.is_relative_to(scope) and candidate.is_file():
                visited.add(candidate)
                os.write(visit_fd, (str(candidate) + "\n").encode("utf-8"))

    def path_open(path, *args, **kwargs):
        record(path)
        return real_open(path, *args, **kwargs)

    def os_open(path, *args, **kwargs):
        record(path)
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(os, "open", os_open)
    try:
        run_scanner(monkeypatch, scanner.name, arguments(scanner, ROOT), ROOT)
    finally:
        os.close(visit_fd)
    if not visited and visit_log.is_file():
        visited.update(
            Path(line) for line in visit_log.read_text(encoding="utf-8").splitlines() if line
        )
    assert visited, f"{scanner.name} did not read a real file under {scanner.scope}"


def prepare_fixture(root: Path, scanner: Scanner) -> None:
    (root / PKG / "sim").mkdir(parents=True)
    (root / PKG / "__init__.py").touch()
    (root / PKG / "sim/__init__.py").touch()
    if scanner.name == "check_data_sha256":
        for package in ("sim", "profiler"):
            source = ROOT / PKG / package
            for file in source.rglob("*.json"):
                target = root / file.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
    if scanner.name == "check_docs_and_agents":
        (root / "AGENTS.md").write_text("# Test charter\n", encoding="utf-8")
    if scanner.name == "check_monorepo_isolation":
        main = root / PKG / "__main__.py"
        main.write_text("import mindie_agent.sim\n", encoding="utf-8")
        if scanner.diagnostic.startswith(("forbidden", "timer")):
            main.write_text("import mindie_agent.sim.g5_negative\n", encoding="utf-8")
    if scanner.name == "profiler/check_no_magic_numbers":
        (root / scanner.scope).mkdir()


@pytest.mark.parametrize(
    "scanner", SCANNERS, ids=lambda scanner: f"{scanner.name}:{scanner.diagnostic}"
)
def test_scanner_rejects_planted_negative(scanner, monkeypatch, tmp_path, capsys):
    prepare_fixture(tmp_path, scanner)
    bad = tmp_path / scanner.path
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(scanner.bad)
    assert run_scanner(monkeypatch, scanner.name, arguments(scanner, tmp_path), tmp_path) != 0
    captured = capsys.readouterr()
    diagnostic = captured.out + captured.err
    assert scanner.diagnostic in diagnostic, diagnostic
    if scanner.path.parts[0] != "src":
        assert scanner.path.name in diagnostic, diagnostic


def git(root: Path, *argv: str) -> str:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    result = run_owned(
        ProcessSpec(
            ("git", *argv),
            Deadline.from_timeout(15),
            cwd=root,
            env_overrides=(
                ("GIT_AUTHOR_NAME", "G5"),
                ("GIT_AUTHOR_EMAIL", "g5@example.invalid"),
                ("GIT_COMMITTER_NAME", "G5"),
                ("GIT_COMMITTER_EMAIL", "g5@example.invalid"),
            ),
        )
    )
    assert result.exit_code == 0, result.stderr.decode()
    return result.stdout.decode().strip()


def test_sim_magic_numbers_scans_candidate_and_rejects_new_literal(monkeypatch, tmp_path, capsys):
    name = "sim/check_no_magic_numbers"
    real_argv = ("--base", "2255413^", "--root", str(ROOT))
    run_scanner(monkeypatch, name, real_argv, ROOT)
    real = capsys.readouterr()
    assert re.search(r"changed implementation files checked: [1-9]\d*", real.out), real

    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "--allow-empty", "-qm", "baseline")
    subject = tmp_path / PKG / "sim/prediction/g5_negative.py"
    subject.parent.mkdir(parents=True)
    subject.write_text("def execute(data):\n    return data * 73281\n", encoding="utf-8")
    argv = ("--base", "HEAD", "--root", str(tmp_path))
    assert run_scanner(monkeypatch, name, argv, tmp_path) == 1
    output = capsys.readouterr()
    assert "g5_negative.py" in output.err + output.out, output


def test_ownership_scans_real_diff_and_rejects_outside_owner(monkeypatch, tmp_path, capsys):
    name = "check_l4_ownership"
    ledger = tmp_path / "ownership.tsv"
    ledger.write_text("path\towner\taction\n", encoding="utf-8")
    argv = ("--base", "2255413^", "--head", "2255413", "--ownership", str(ledger), "--phase", "W0")
    assert run_scanner(monkeypatch, name, argv, ROOT) == 1
    assert "A mindie_agent/" in capsys.readouterr().err

    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "--allow-empty", "-qm", "baseline")
    planted = tmp_path / NEGATIVE
    planted.parent.mkdir(parents=True)
    planted.touch()
    argv = (
        "--base",
        "HEAD",
        "--head",
        "HEAD",
        "--ownership",
        str(ledger),
        "--phase",
        "W1",
        "--working-tree",
    )
    assert run_scanner(monkeypatch, name, argv, tmp_path) == 1
    assert f"A {NEGATIVE.as_posix()} (unassigned)" in capsys.readouterr().err
