# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the diff gate against committed and working-tree Git changes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci/check_anti_defensive_diff.py"
SOURCE = "mindie_agent/service.py"

pytestmark = pytest.mark.tier1


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def write(root: Path, path: str, source: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dedent(source).lstrip("\n"), encoding="utf-8", newline="\n")


def commit(root: Path, *paths: str) -> str:
    if paths:
        git(root, "add", "--", *paths)
    git(root, "commit", "--no-gpg-sign", "-m", "Update fixture")
    return git(root, "rev-parse", "HEAD")


def gate(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=root, capture_output=True, text=True, check=False
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "config", "user.name", "Diff Gate Test")
    git(tmp_path, "config", "user.email", "diff-gate@example.com")
    write(tmp_path, SOURCE, '"""Fixture module."""\n')
    commit(tmp_path, SOURCE)
    return tmp_path


@pytest.mark.parametrize(
    ("path", "source", "rule", "line"),
    [
        (SOURCE, "try:\n    run()\nexcept:\n    pass\n", "AD001_BROAD_EXCEPT", 3),
        (SOURCE, "try:\n    run()\nexcept BaseException:\n    handle()\n", "AD001_BROAD_EXCEPT", 3),
        (SOURCE, "try:\n    run()\nexcept (OSError, Exception):\n    handle()\n", "AD001_BROAD_EXCEPT", 3),
        (SOURCE, "try:\n    run()\nexcept* Exception:\n    handle()\n", "AD001_BROAD_EXCEPT", 3),
        (SOURCE, "try:\n    run()\nexcept Exception:\n    if retry:\n        raise RuntimeError()\n    raise\n",
         "AD001_BROAD_EXCEPT", 3),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        return {}\n",
         "AD002_SILENT_DEFAULT_MASKING", 5),
        (SOURCE, "try:\n    read()\nexcept ValueError:\n    items = []\n", "AD002_SILENT_DEFAULT_MASKING", 4),
        (SOURCE, "try:\n    read()\nexcept ValueError:\n    count = cached or 0\n", "AD002_SILENT_DEFAULT_MASKING", 4),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        return None\n",
         "AD002_SILENT_DEFAULT_MASKING", 5),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        return ()\n",
         "AD002_SILENT_DEFAULT_MASKING", 5),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        state.result = None\n        raise\n",
         "AD002_SILENT_DEFAULT_MASKING", 5),
        (SOURCE, "def run():\n    global result\n    try:\n        read()\n    except ValueError:\n        result = None\n        raise\n",
         "AD002_SILENT_DEFAULT_MASKING", 6),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        if verbose:\n            _notify_degraded()\n        return None\n",
         "AD002_SILENT_DEFAULT_MASKING", 7),
        (SOURCE, "def run():\n    try:\n        read()\n    except ValueError:\n        def stream():\n            yield 1\n        return\n",
         "AD002_SILENT_DEFAULT_MASKING", 7),
        (SOURCE, "try:\n    read()\nexcept ValueError:\n    reply = Result(ok=True)\n", "AD002_SILENT_DEFAULT_MASKING", 4),
        (SOURCE, "try:\n    read()\nexcept ValueError:\n    state.degraded = False\n", "AD002_SILENT_DEFAULT_MASKING", 4),
        (SOURCE, 'try:\n    read()\nexcept ValueError:\n    reply = {\n        "degraded": False,\n    }\n',
         "AD002_SILENT_DEFAULT_MASKING", 5),
        (SOURCE, 'def read(value):\n    if isinstance(value, dict) and hasattr(value, "data"):\n        return getattr(value, "data", None)\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 2),
        (SOURCE, 'def read(a, b, c):\n    return hasattr(a, "data"), getattr(b, "data", None), hasattr(c, "data")\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 2),
        (SOURCE, 'def read(value):\n    return isinstance(value[0], str), isinstance((value[0]), int), isinstance(value[0], bytes)\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 2),
        (SOURCE, 'def read(value):\n    return isinstance(value, dict), hasattr(value, "data"), getattr(value, "data")\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 2),
        (SOURCE, 'from .contracts import Request\n\ndef read(req: Request):\n    return getattr(getattr(req, "config"), "value")\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 4),
        (SOURCE, 'from .api import Request\n\ndef read(req: Request):\n    return getattr(req, "value", getattr(req, "name"))\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 4),
        (SOURCE, 'from dataclasses import dataclass\n\n@dataclass\nclass Request:\n    value: int\n\ndef read(req: Request):\n    return hasattr(req, "value") and hasattr(req, "name")\n',
         "AD003_DEFENSIVE_TYPE_PYRAMID", 8),
        ("mindie_agent/reader_fallback.py", "value = 1\n", "AD004_FORBIDDEN_SHIM_NAME", 1),
        (SOURCE, "class Reader_legacy:\n    value = 1\n", "AD004_FORBIDDEN_SHIM_NAME", 1),
        (SOURCE, "async def read_compat():\n    return read()\n", "AD004_FORBIDDEN_SHIM_NAME", 1),
        (SOURCE, "def read_old():\n    return read()\n", "AD004_FORBIDDEN_SHIM_NAME", 1),
        ("mindie_agent/state_backup.py", "", "AD004_FORBIDDEN_SHIM_NAME", 1),
        ("mindie_agent/state_copy.py", "value = 1\n", "AD004_FORBIDDEN_SHIM_NAME", 1),
        (SOURCE, 'object.__setattr__(state, "value", 1)\n', "AD005_MUTATION_OR_MONKEYPATCH", 1),
        (SOURCE, 'class State:\n    value = 0\n\nsetattr(State, "value", 1)\n', "AD005_MUTATION_OR_MONKEYPATCH", 4),
        (SOURCE, 'import math as numeric\nsetattr(numeric, "value", 1)\n', "AD005_MUTATION_OR_MONKEYPATCH", 2),
        (SOURCE, "class Svc:\n    pass\n\nSvc.run = lambda self: None\n", "AD005_MUTATION_OR_MONKEYPATCH", 4),
        (SOURCE, "import os\nos.kill = lambda p, s: None\n", "AD005_MUTATION_OR_MONKEYPATCH", 2),
        (SOURCE, "import os\n\nclass Svc:\n    del os.kill\n", "AD005_MUTATION_OR_MONKEYPATCH", 4),
        (SOURCE, 'import sys as runtime\nruntime.modules["reader"] = replacement\n', "AD005_MUTATION_OR_MONKEYPATCH", 2),
        (SOURCE, 'from sys import modules as loaded\ndel loaded["reader"]\n', "AD005_MUTATION_OR_MONKEYPATCH", 2),
        (SOURCE, 'import sys\nsys.modules.update({"reader": replacement})\n', "AD005_MUTATION_OR_MONKEYPATCH", 2),
    ],
)
def test_violation(repo: Path, path: str, source: str, rule: str, line: int) -> None:
    write(repo, path, source)
    commit(repo, path)
    result = gate(repo)
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith(f"{path}:{line}: {rule} ")
    assert len(result.stdout.splitlines()) == 1


def test_clean_diff(repo: Path) -> None:
    path = "mindie_agent/cli/__main__.py"
    write(repo, path, """
        def parse(raw):
            if not isinstance(raw, dict):
                raise ValueError("expected an object")
            return raw["value"]

        def main():
            try:
                run()
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

            try:
                cleanup()
            except Exception:
                raise

            try:
                dispatch()
            except Exception as exc:
                return Failure(ok=False, error=str(exc))
            return 0

        def worker():
            try:
                dispatch()
            # anti-defensive-allow: worker process entry point
            except BaseException as exc:
                report(exc)
                return 1

        def update(instance, name, value):
            setattr(instance, name, value)
    """)
    write(repo, "tests/test_fixture.py", "try:\n    run()\nexcept:\n    pass\n")
    write(repo, "mindie_agent/tests/sample.py", "try:\n    run()\nexcept:\n    pass\n")
    commit(repo, path, "tests/test_fixture.py", "mindie_agent/tests/sample.py")
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == "ANTI_DEFENSIVE_DIFF_VERDICT=PASS (2 changed files, 0 violations)\n"


@pytest.mark.parametrize(
    ("body", "line"),
    [
        ("assert rc in (0, 2, 3)", 3),
        ("assert process.returncode in [0, 1]", 3),
        ("assert response['exit_code'] in {0, 2}", 3),
        ("assert status in ('ok', 'degraded', 'partial')", 3),
        ("assert response.get('status') in ('ok', 'partial')", 3),
        ("assert reply.verdict in {'PASS': 1, 'FAIL': 2}", 3),
        ("assert nonempty and (status in ('ok', 'partial'))", 3),
        ("assert 0 <= rc in (0, 2)", 3),
        ("if value is not None:\n    assert value.count == 3", 3),
        ("if None is not receipt:\n    assert receipt.count == 3", 3),
        ("if result:\n    assert result.count == 3\n    assert result.total == 10", 3),
        ("if payload.get('rows'):\n    assert payload['rows'][0] == 3", 3),
        ("pytest.skip('cannot check the result')", 3),
        ("try:\n    run()\nexcept OSError:\n    pytest.skip('unexpected failure')", 6),
        ("if rc != 0:\n    pytest.skip('child failed')", 4),
        ("if not shutil.which('git') or rc != 0:\n    pytest.skip('unavailable or failed')", 4),
        ("if sys.platform == 'win32' and rc != 0:\n    pytest.skip('child failed on Windows')", 4),
        ("if sys.platform == 'win32':\n    if rc != 0:\n        pytest.skip('child failed on Windows')", 5),
        ("if sys.platform == 'win32':\n    try:\n        run()\n    except OSError:\n        pytest.skip('failed')", 7),
    ],
)
def test_sloppy_assertions_in_test_diffs(repo: Path, body: str, line: int) -> None:
    path = "tests/deep/test_result.py"
    write(repo, path, "import pytest\ndef test_result():\n" + "\n".join(f"    {row}" for row in body.splitlines()))
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "add", "--", path)
    result = gate(repo, "--base", base, "--include-worktree", "--json")
    assert result.returncode == 1, result.stderr
    assert [(item["file"], item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == [
        (path, line, "AD006_SLOPPY_TEST_ASSERTION"),
    ]


def test_runtime_skip_uses_pytest_aliases_in_async_methods(repo: Path) -> None:
    path = "tests/test_async.py"
    write(repo, path, """
        import pytest as pt
        from pytest import skip as skip_test

        class TestWorker:
            async def test_status(self):
                pt.skip("no result")
                skip_test("abandoning the assertion")
    """)
    commit(repo, path)
    result = gate(repo, "--json")
    assert result.returncode == 1, result.stderr
    assert [(item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == [
        (6, "AD006_SLOPPY_TEST_ASSERTION"), (7, "AD006_SLOPPY_TEST_ASSERTION"),
    ]


def test_clean_assertions_and_explicit_prerequisites(repo: Path) -> None:
    path = "tests/test_result_fallback.py"
    write(repo, path, """
        import os
        import shutil as binaries
        import sys
        from importlib.util import find_spec as locate

        import pytest

        if sys.platform == "win32":
            pytest.skip("POSIX integration", allow_module_level=True)

        @pytest.fixture
        def binary():
            pytest.skip("fixture owns the prerequisites")

        def test_result():
            if sys.platform.startswith("win"):
                pytest.skip("POSIX integration")
            if os.name == "nt":
                pytest.skip("POSIX integration")
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                pytest.skip("root has different permissions")
            git = binaries.which("git")
            if git is None:
                pytest.skip("Git integration")
            archive = os.environ.get("PASS3_CORPUS")
            if not archive:
                pytest.skip("corpus integration")
            if not os.environ["PASS3_CORPUS"]:
                pytest.skip("corpus integration")
            if locate("optional_dependency") is None:
                pytest.skip("dependency integration")
            if not PASS3_CORPUS.is_dir():
                pytest.skip("corpus directory")
            if pytest.importorskip("optional_dependency") is None:
                pytest.skip("dependency integration")
            pytest.importorskip("optional_backend")

            assert rc == 0
            assert status == "ok"
            assert value in expected_set
            assert value in (1, 2, 3)
            assert "foo" in text
            assert status in ("ok",)
            assert status not in {"ok", "degraded"}
            assert flags[status] in {"a", "b"}
            if value is not None:
                assert value == 3
            else:
                assert expected is None
            if result:
                observed = result.total
                assert observed == 3
            if mode == "full":
                assert result.total == 3
            if mode == "full" or mode == "partial":
                assert result.total == 3
            if value is None:
                assert expected is None
    """)
    commit(repo, path)
    result = gate(repo, "--json")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"ok": True, "changed_files": 1, "findings": []}


def test_ad006_reports_only_changed_code(repo: Path) -> None:
    path = "tests/test_result.py"
    baseline = """
        import pytest
        import shutil

        def test_result():
            assert rc in (
                0, 1,
            )
            if receipt:
                assert receipt.total == 3
            if not shutil.which("git"):
                pytest.skip("Git integration")
            assert status == "ok"
    """
    write(repo, path, baseline)
    base = commit(repo, path)
    write(repo, path, baseline.replace('status == "ok"', 'status == "ready"').replace(
        "0, 1,", "# Retained behavior\n                0, 1,",
    ))
    result = gate(repo, "--base", base, "--include-worktree", "--json")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"ok": True, "changed_files": 1, "findings": []}

    write(repo, path, baseline.replace("0, 1,", "0, 2,").replace(
        "receipt.total == 3", "receipt.total == 4",
    ).replace('not shutil.which("git")', "rc != 0"))
    result = gate(repo, "--base", base, "--include-worktree", "--json")
    assert result.returncode == 1, result.stderr
    assert [(item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == [
        (6, "AD006_SLOPPY_TEST_ASSERTION"),
        (9, "AD006_SLOPPY_TEST_ASSERTION"),
        (10, "AD006_SLOPPY_TEST_ASSERTION"),
    ]


def test_reraise_after_cleanup_on_every_branch(repo: Path) -> None:
    write(repo, SOURCE, """
        def run():
            try:
                work()
            except Exception:
                result = None
                cleanup(result)
                if urgent:
                    report()
                    raise
                cleanup()
                raise
    """)
    commit(repo, SOURCE)
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("exception", ["(ValueError, OSError)", "Exception", ""])
@pytest.mark.parametrize("notify", ["_notify_degraded", "self.record_degraded"])
def test_reported_degradation_requires_narrow_handler(repo: Path, exception: str, notify: str) -> None:
    header = f"except {exception}:" if exception else "except:"
    write(repo, SOURCE, f"""
        def run(self):
            try:
                read()
            {header}
                {notify}("read_failed")
                return None
    """)
    commit(repo, SOURCE)
    result = gate(repo, "--json")
    expected = [] if exception.startswith("(") else [
        (4, "AD001_BROAD_EXCEPT"), (6, "AD002_SILENT_DEFAULT_MASKING"),
    ]
    assert result.returncode == bool(expected), result.stderr
    assert [(item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == expected


@pytest.mark.parametrize(("prefix", "yield_stmt"), [("", "yield from read()"), ("async ", "yield 1")])
def test_generator_bare_return(repo: Path, prefix: str, yield_stmt: str) -> None:
    write(repo, SOURCE, f"""
        {prefix}def stream():
            try:
                {yield_stmt}
            except ValueError:
                return
    """)
    commit(repo, SOURCE)
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_distinct_ingress_checks_outside_unchanged_guard_group(repo: Path) -> None:
    baseline = """
        def read(value, a, b, c):
            checks = isinstance(value, str), isinstance(value, int), isinstance(value, bytes)
            return checks, a, b, c
    """
    write(repo, SOURCE, baseline)
    commit(repo, SOURCE)
    write(repo, SOURCE, baseline.replace(
        "return checks, a, b, c",
        "return checks, isinstance(a, str), isinstance(b, int), isinstance(c, bytes)",
    ))
    commit(repo, SOURCE)
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["ClientFallback", "RouterLegacy", "ParserCompat", "ReaderOld", "StateBackup", "StateCopy"])
def test_camel_case_class_shim(repo: Path, name: str) -> None:
    write(repo, SOURCE, f"class {name}:\n    pass\n")
    commit(repo, SOURCE)
    result = gate(repo)
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith(f"{SOURCE}:1: AD004_FORBIDDEN_SHIM_NAME ")


@pytest.mark.parametrize(
    ("decorator", "method", "target", "allowed"),
    [
        ("@dc.dataclass(frozen=True)", "__post_init__", "self", True),
        ("@dc.dataclass(frozen=True)", "reset", "self", False),
        ("@dc.dataclass(frozen=True)", "__post_init__", "other", False),
        ("@dc.dataclass(frozen=False)", "__post_init__", "self", False),
        ("@dc.dataclass", "__post_init__", "self", False),
        ("@other_dataclass(frozen=True)", "__post_init__", "self", False),
    ],
)
def test_object_setattr_only_allowed_in_frozen_post_init(
    repo: Path, decorator: str, method: str, target: str, allowed: bool,
) -> None:
    write(repo, SOURCE, f"""
        import dataclasses as dc

        {decorator}
        class State:
            def {method}(self):
                object.__setattr__({target}, "value", 1)
    """)
    commit(repo, SOURCE)
    result = gate(repo, "--json")
    assert result.returncode == (0 if allowed else 1), result.stderr
    expected = [] if allowed else [(6, "AD005_MUTATION_OR_MONKEYPATCH")]
    assert [(item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == expected


def test_marker_cannot_hide_swallowing(repo: Path) -> None:
    write(repo, SOURCE, """
        def worker():
            try:
                dispatch()
            except Exception:  # anti-defensive-allow: worker entry point
                return {"ok": True}
    """)
    commit(repo, SOURCE)
    result = gate(repo, "--json")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["changed_files"] == 1
    assert [(item["file"], item["line"], item["rule"]) for item in payload["findings"]] == [
        (SOURCE, 4, "AD001_BROAD_EXCEPT"),
        (SOURCE, 5, "AD002_SILENT_DEFAULT_MASKING"),
    ]


def test_untouched_baseline_and_nested_scopes(repo: Path) -> None:
    path = "mindie_agent/service_legacy.py"
    baseline = """
        def read_copy(raw):
            if isinstance(raw, dict) and hasattr(raw, "read"):
                return getattr(raw, "read", None)
            try:
                run(raw)
            except Exception:
                count = cached or 0
                return {"ok": True}

        object.__setattr__(state, "value", 1)
    """
    write(repo, path, baseline)
    commit(repo, path)
    write(repo, path, dedent(baseline).replace("run(raw)", "run_now(raw)") + dedent("""
        def read(raw):
            if isinstance(raw, dict):
                return raw["value"]

            def read_field(record):
                if hasattr(record, "field"):
                    return getattr(record, "field", None)
                raise ValueError("missing field")
            return read_field(raw)
    """))
    commit(repo, path)
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_reports_changed_operand_lines_only(repo: Path) -> None:
    baseline = """
        def read(raw):
            if isinstance(raw, dict) and hasattr(raw, "value"):
                return raw["value"]
            try:
                load(raw)
            except ValueError:
                return {
                    "ok": False,
                    "degraded": False,
                    "error": str(raw),
                }
    """
    write(repo, SOURCE, baseline)
    commit(repo, SOURCE)
    write(repo, SOURCE, baseline.replace('raw["value"]', 'getattr(raw, "value", None)').replace('"ok": False', '"ok": True'))
    commit(repo, SOURCE)
    result = gate(repo, "--json")
    assert result.returncode == 1
    assert [(item["line"], item["rule"]) for item in json.loads(result.stdout)["findings"]] == [
        (3, "AD003_DEFENSIVE_TYPE_PYRAMID"),
        (8, "AD002_SILENT_DEFAULT_MASKING"),
    ]


def test_worktree_and_historical_head(repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    base = git(repo, "rev-parse", "HEAD")
    path = "mindie_agent/staged café.py"
    write(repo, path, 'class Reader_backup:\n    """Temporary reader."""\n')
    git(repo, "add", "--", path)
    write(repo, SOURCE, "try:\n    load()\nexcept Exception:\n    report()\n")
    outside = tmp_path_factory.mktemp("outside")
    result = gate(outside, "--root", str(repo), "--base", base, "--include-worktree", "--json")
    assert result.returncode == 1, result.stderr
    assert [(item["file"], item["line"]) for item in json.loads(result.stdout)["findings"]] == [
        (SOURCE, 3), (path, 1),
    ]
    historical = commit(repo, path, SOURCE)
    write(repo, SOURCE, "run()\n")
    git(repo, "rm", "--force", "--", path)
    commit(repo, SOURCE)
    assert gate(repo, "--base", base).returncode == 0
    result = gate(repo, "--base", base, "--head", historical, "--json")
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["changed_files"] == 2


def test_rename_does_not_rescan_unchanged_lines(repo: Path) -> None:
    write(repo, SOURCE, "try:\n    run()\nexcept:\n    pass\n")
    commit(repo, SOURCE)
    renamed = "mindie_agent/reader_old.py"
    git(repo, "mv", "--", SOURCE, renamed)
    commit(repo)
    result = gate(repo)
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith(f"{renamed}:1: AD004_FORBIDDEN_SHIM_NAME ")
    assert len(result.stdout.splitlines()) == 1


def test_comment_in_unchanged_call_is_ignored(repo: Path) -> None:
    source = 'object.__setattr__(\n    state,\n    "value",\n    1,\n)\n'
    write(repo, SOURCE, source)
    commit(repo, SOURCE)
    write(repo, SOURCE, source.replace('    "value",', '    # Field name\n    "value",'))
    commit(repo, SOURCE)
    result = gate(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_move_into_production_checks_added_lines(repo: Path) -> None:
    fixture = "mindie_agent/tests/sample.py"
    target = "mindie_agent/sample.py"
    write(repo, fixture, "try:\n    run()\nexcept:\n    pass\n")
    commit(repo, fixture)
    git(repo, "mv", "--", fixture, target)
    commit(repo)
    result = gate(repo)
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith(f"{target}:3: AD001_BROAD_EXCEPT ")


def test_invalid_ref_reports_an_error(repo: Path) -> None:
    result = gate(repo, "--base", "missing-ref", "--json")
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error"]
