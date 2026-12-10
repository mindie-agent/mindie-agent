# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Use real sources, Git snapshots, and JSON dispatch receipts to check Stage-E gates."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from scripts.ci import check_anti_defensive_diff, check_no_two_skin
from scripts.ci.sim import check_no_magic_numbers


def write(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dedent(text), encoding="utf-8")
    return target


def git(root: Path, *args: str) -> str:
    result = run_owned(ProcessSpec(("git", *args), Deadline.from_timeout(15), cwd=root))
    assert result.exit_code == 0, result.stderr
    return result.stdout.decode().strip()


def commit(root: Path, *paths: str) -> str:
    git(root, "add", "--", *paths)
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "snapshot")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    write(tmp_path, "pyproject.toml", "[project]\n")
    write(tmp_path, "mindie_agent/sim/__init__.py", "__all__ = []\n")
    write(tmp_path, "mindie_agent/sim/api.py", "def run():\n    return None\n")
    commit(tmp_path, "pyproject.toml", "mindie_agent/sim")
    return tmp_path


def test_ts001_symbols_use_production_roots_and_reject_unrooted_cycles(repository: Path) -> None:
    base = git(repository, "rev-parse", "HEAD")
    write(repository, "mindie_agent/sim/unit.py", """
        def orphan():
            return None

        def left():
            return Right()

        class Right:
            def calculate(self):
                return left()

        def production():
            return Helper()

        class Helper:
            pass
    """)
    write(repository, "mindie_agent/sim/api.py", """
        def run():
            from .unit import production
            return production()
    """)
    target = commit(repository, "mindie_agent/sim")
    for ref in (None, target):
        findings = check_no_two_skin.check_sources(repository, base, ref)
        assert [(item.rule, item.line) for item in findings] == [
            (check_no_two_skin.ORPHAN, 2), (check_no_two_skin.ORPHAN, 5), (check_no_two_skin.ORPHAN, 8),
        ]
    assert check_no_two_skin.check_sources(repository, target, None) == []


def test_ts001_uses_leaf_registry_dispatch_roots(repository: Path) -> None:
    base = git(repository, "rev-parse", "HEAD")
    write(repository, "mindie_agent/sim/hub/leaf_registry.py", """
        from ..leaf import DESCRIPTOR
        _DEFAULT_DESCRIPTORS = (DESCRIPTOR,)
    """)
    write(repository, "mindie_agent/sim/leaf.py", """
        class Leaf:
            pass
        DESCRIPTOR = Leaf
    """)
    assert check_no_two_skin.check_sources(repository, base, None) == []


@pytest.mark.parametrize("path", [
    "scripts/dev/report.py", "scripts/dev/closure/review.py", "scripts/ci/sim/weekly_track_audit.py",
])
def test_ts002_requires_canonical_import_and_rejects_local_copies(tmp_path: Path, path: str) -> None:
    write(tmp_path, path, """
        STAGE_E_CANONICAL_QUANT_CLASSES = ("bf16",)
        PINNED_STAGE_E_TRACKS = {"track": {"pin_id": "local", "commit": "abc"}}
    """)
    findings = check_no_two_skin.check_sources(tmp_path, None, None)
    assert {(item.rule, item.line) for item in findings} == {
        (check_no_two_skin.SSOT, 1), (check_no_two_skin.SSOT, 2), (check_no_two_skin.SSOT, 3),
    }
    write(tmp_path, path, """
        from mindie_agent.contracts.stage_e_admission import STAGE_E_CANONICAL_QUANT_CLASSES
        def report():
            return STAGE_E_CANONICAL_QUANT_CLASSES
    """)
    assert check_no_two_skin.check_sources(tmp_path, None, None) == []


def test_ts003_rejects_all_constant_forged_sha_forms(tmp_path: Path) -> None:
    literal = "0" * 64
    write(tmp_path, "mindie_agent/sim/evidence.py", f'A = "0" * 64\nB = 64 * "0"\nC = "{literal}"\nD = "0" * 63\n')
    write(tmp_path, "mindie_agent/sim/evidence.json", json.dumps({"source_sha256": literal}))
    findings = check_no_two_skin.check_sources(tmp_path, None, None)
    assert {(item.rule, item.path, item.line) for item in findings} == {
        (check_no_two_skin.ZERO_SHA, "mindie_agent/sim/evidence.py", 1),
        (check_no_two_skin.ZERO_SHA, "mindie_agent/sim/evidence.py", 2),
        (check_no_two_skin.ZERO_SHA, "mindie_agent/sim/evidence.py", 3),
        (check_no_two_skin.ZERO_SHA, "mindie_agent/sim/evidence.json", 1),
    }


def ledger_entry() -> dict[str, str | int]:
    return {
        "shard_id": "5EG-S4",
        "wave_base_sha": "abc1234",
        "output_commit_sha": "def5678",
        "runner": "python3 /opt/runner/p5_openai_fast.py --mode fast",
        "auth_provider": "openai",
        "model": "gpt-6.2-sol",
        "exit_code": 0,
        "gemini_repo_edit_count": 0,
    }


@pytest.mark.parametrize("wrapper", ["entries", "shards", "list"])
def test_ts004_valid_ledger_and_plan_pass(tmp_path: Path, capsys: pytest.CaptureFixture, wrapper: str) -> None:
    plan = write(tmp_path, "plan.json", json.dumps({"shards": [{"id": "5EG-S4"}]}))
    entries = [ledger_entry()]
    payload = entries if wrapper == "list" else {
        "wave_id": "5E-Gate", "plan_path": plan.name, wrapper: entries, "gemini_repo_edit_count": 0,
    }
    ledger = write(tmp_path, "dispatch.json", json.dumps(payload))
    explicit = ["--plan", str(plan)] if wrapper == "list" else []
    code = check_no_two_skin.main(["--repo", str(tmp_path), "--audit-ledger", str(ledger), "--json", *explicit])
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"status": "PASS", "findings": [], "errors": []}


@pytest.mark.parametrize(("field", "value"), [
    ("runner", "magpie p5_openai_fast.py"),
    ("runner", "python3 /tmp/fake_p5_openai_fast.py"),
    ("runner", "p5_magpie_sol.py"),
    ("provider", "Magpie"),
    ("auth_provider", "magpie"),
    ("gemini_repo_edit_count", 1),
    ("model", "gpt-6.2-astra"),
    ("exit_code", 1),
    ("exit_code", False),
    ("wave_base_sha", ""),
    ("wave_base_sha", "garbage"),
    ("output_commit_sha", "garbage"),
    ("wave_base_sha", "0" * 40),
    ("output_commit_sha", "0" * 7),
    ("shard_id", ""),
])
def test_ts004_rejects_nonpassing_entries(tmp_path: Path, field: str, value: object) -> None:
    ledger = write(tmp_path, "dispatch.json", json.dumps([{**ledger_entry(), field: value}]))
    findings = check_no_two_skin.audit_ledger(ledger)
    assert len(findings) == 1
    assert findings[0].rule == check_no_two_skin.LEDGER
    assert field in findings[0].message


@pytest.fixture
def magpie_entry() -> dict[str, str | int | None]:
    return {
        **ledger_entry(), "runner": "python3 /opt/runner/p5_magpie_fast.py", "auth_provider": "magpie_home",
        "model": "codex/gpt-6.2-sol", "service_tier": "fast",
    }


@pytest.mark.parametrize(("runner", "provider"), [
    ("python3 /opt/runner/p5_magpie_fast.py", "magpie_home"),
    ("p5_magpie_fast.py", ""),
    ("codex-magpie", None),
])
def test_ts004_accepts_magpie_fast(tmp_path: Path, magpie_entry, runner: str, provider: str | None) -> None:
    plan = write(tmp_path, "plan.json", json.dumps(["5EG-S4"]))
    entry = {**magpie_entry, "runner": runner, "provider": provider}
    ledger = write(tmp_path, "dispatch.json", json.dumps({"runner": runner, "entries": [entry]}))
    assert check_no_two_skin.audit_ledger(ledger, plan) == []


@pytest.mark.parametrize(("field", "value"), [
    ("runner", "p5_magpie_sol.py"),
    ("runner", "p5_openai_fast.py"),
    ("runner", "p5_magpie_sol.py p5_magpie_fast.py"),
    ("provider", "openai"),
    ("auth_provider", "openai"),
    ("model", "gpt-6.2-sol"),
    ("service_tier", None),
    ("service_tier", "standard"),
])
def test_ts004_rejects_mismatched_magpie_dispatch(tmp_path: Path, magpie_entry, field: str, value: object) -> None:
    entry = {**magpie_entry, field: value}
    if value is None:
        del entry[field]
    ledger = write(tmp_path, "dispatch.json", json.dumps([entry]))
    finding, = check_no_two_skin.audit_ledger(ledger)
    assert finding.rule == check_no_two_skin.LEDGER
    assert ("provider" if value == "p5_openai_fast.py" else field) in finding.message


@pytest.mark.parametrize("field", ["wave_base_sha", "output_commit_sha", "base_commit"])
def test_ts004_rejects_nonexistent_git_commits(repository: Path, capsys: pytest.CaptureFixture, field: str) -> None:
    head = git(repository, "rev-parse", "HEAD")
    blob = git(repository, "hash-object", "pyproject.toml")
    entry = {**ledger_entry(), "wave_base_sha": head, "output_commit_sha": head}
    plan = {"base_commit": head, "shards": [entry["shard_id"]]}
    target = plan if field == "base_commit" else entry
    # An existing blob and a nonexistent object both fail commit resolution.
    for value in (blob, "0123456789abcdef0123456789abcdef01234567"):
        target[field] = value
        ledger_path = write(repository, "dispatch.json", json.dumps([entry]))
        plan_path = write(repository, "plan.json", json.dumps(plan))
        code = check_no_two_skin.main([
            "--repo", str(repository), "--audit-ledger", str(ledger_path), "--plan", str(plan_path), "--json",
        ])
        assert code == 1
        findings = json.loads(capsys.readouterr().out)["findings"]
        assert all(item["rule"] == check_no_two_skin.LEDGER for item in findings)
        assert any(field in item["message"] for item in findings)


def test_ts004_checks_both_commits_descend_from_the_plan_base(repository: Path) -> None:
    first = git(repository, "rev-parse", "HEAD")
    write(repository, "change.txt", "change\n")
    second = commit(repository, "change.txt")
    plan = write(repository, "plan.json", json.dumps({"base_commit": first[:7], "shards": ["5EG-S4"]}))
    entry = {**ledger_entry(), "wave_base_sha": first, "output_commit_sha": second[:9]}
    ledger = write(repository, "dispatch.json", json.dumps([entry]))
    assert check_no_two_skin.audit_ledger(ledger, plan, repo=repository) == []
    plan = write(repository, "plan.json", json.dumps({"base_commit": second, "shards": ["5EG-S4"]}))
    for field in ("wave_base_sha", "output_commit_sha"):
        ledger = write(repository, "dispatch.json", json.dumps([{
            **entry, "wave_base_sha": second, "output_commit_sha": second, field: first,
        }]))
        findings = check_no_two_skin.audit_ledger(ledger, plan, repo=repository)
        assert any(f"{field} (" in item.message and "is not an ancestor" in item.message for item in findings)


def test_ts004_checks_top_level_edits_and_missing_shard(tmp_path: Path) -> None:
    plan = write(tmp_path, "plan.json", json.dumps({"shards": [{"shard_id": "5EG-S4"}, {"shard_id": "5EG-S3"}]}))
    ledger = write(tmp_path, "dispatch.json", json.dumps({
        "entries": [ledger_entry()], "plan_path": plan.name, "gemini_repo_edit_count": 1,
    }))
    findings = check_no_two_skin.audit_ledger(ledger)
    assert [item.message for item in findings] == [
        "Top-level gemini_repo_edit_count must be the integer 0.",
        "Missing passing ledger entry for plan shard '5EG-S3'.",
    ]


def test_ts004_rejects_an_empty_ledger(tmp_path: Path) -> None:
    ledger = write(tmp_path, "dispatch.json", '{"entries": []}')
    assert [item.rule for item in check_no_two_skin.audit_ledger(ledger)] == [check_no_two_skin.LEDGER]


def test_calibrated_timing_rejects_literals_in_target_but_allows_units_and_hard_specs(repository: Path) -> None:
    base = git(repository, "rev-parse", "HEAD")
    path = "mindie_agent/sim/prediction/timing.py"
    write(repository, path, """
        A3_SCHEDULER_PYTHON_BASE_US = 3850.0
        _AICPU_CONTROL_TASK_US = 2.0
        BW_UTIL_SCALE: float = 0.85

        class Architecture:
            NS_PER_MS = 1_000_000
            A3_UB_BYTES = 196_608
    """)
    target = commit(repository, path)
    write(repository, path, "NS_PER_MS = 1_000_000\n")
    assert check_no_magic_numbers.check(repository, base) == ([], 1)
    findings, count = check_no_magic_numbers.check(repository, base, target)
    assert count == 1
    assert [(item.kind, item.name, item.value) for item in findings] == [
        ("MN_CALIBRATED_TIMING_CONSTANT", "A3_SCHEDULER_PYTHON_BASE_US", 3850.0),
        ("MN_CALIBRATED_TIMING_CONSTANT", "_AICPU_CONTROL_TASK_US", 2.0),
        ("MN_CALIBRATED_TIMING_CONSTANT", "BW_UTIL_SCALE", 0.85),
    ]
    assert check_no_magic_numbers.check(repository, target, target) == ([], 0)


def test_anti_defensive_allows_repeat_narrowing_of_a_declared_union() -> None:
    source = dedent("""
        from collections.abc import Sequence
        from .events import Event
        from .capture import ObservedKernelRecord

        def scan(rows: Sequence[Event | ObservedKernelRecord]):
            for index, row in enumerate(rows):
                field = row.kernel_type if isinstance(row, ObservedKernelRecord) else row.op_type
                kind = row.collective_kind if isinstance(row, ObservedKernelRecord) else None
                if isinstance(row, Event):
                    consume(field, kind)

        def probe(row):
            return isinstance(row, Event), isinstance(row, str), isinstance(row, dict)
    """).encode()
    lines = tuple(range(1, len(source.splitlines()) + 1))
    change = check_anti_defensive_diff.ChangedFile("mindie_agent/profiler/adaptor.py", "", lines, True)
    findings = check_anti_defensive_diff.Scanner(source, change).scan()
    assert [(item.rule, item.line) for item in findings] == [("AD003_DEFENSIVE_TYPE_PYRAMID", 14)]
