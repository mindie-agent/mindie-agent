# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Four-end closure locks across Lean proofs, bilingual spec, Python owners, and spec oracles."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from tests.sim.spec_oracle import oracles as spec_oracles
from tests.sim.spec_oracle import test_closure_oracles
from tests.sim.spec_oracle.wave_schedule import WAVES

from scripts import check_lean_no_sorry

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MANIFEST_PATH = _REPO_ROOT / "tests" / "sim" / "spec_oracle" / "closure_manifest.json"
_ZH_SPEC_PATH = _REPO_ROOT / "docs" / "architecture" / "mindie-sim-closure-spec.md"
_EN_SPEC_PATH = _REPO_ROOT / "docs" / "architecture" / "mindie-sim-closure-spec.en.md"
_AXIOM_CHECK_PATH = _REPO_ROOT / "formal" / "AxiomCheck.lean"


# Pytest isolates HOME and removes MINDIE_* for each case. Preserve the
# invocation's toolchain settings before the autouse isolation fixture runs.
_REQUIRE_LEAN = os.environ.get("MINDIE_REQUIRE_LEAN") == "1"
_ELAN_HOME = os.environ.get("ELAN_HOME", str(Path.home() / ".elan"))
_LEAN_INVARIANTS = {
    "formal/MindIESimSpec/ClosureInvariants.lean": "MindIESimSpec.ClosureInvariants.",
    "formal/MindIESimSpec/Wave5C2Invariants.lean": "MindIESimSpec.Wave5C2.",
}


def _run(argv: tuple[str, ...], cwd: Path, env: tuple[tuple[str, str], ...] = ()) -> str:
    result = run_owned(ProcessSpec(argv, Deadline.from_timeout(120), cwd=cwd, env_overrides=env))
    output = (result.stdout + result.stderr).decode()
    assert result.exit_code == 0, output
    assert not (result.stdout_truncated or result.stderr_truncated)
    return output


def test_formal_lean_sources_and_axioms() -> None:
    formal = _REPO_ROOT / "formal"
    assert check_lean_no_sorry.main(["--formal-dir", str(formal)]) == 0
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    declared = [name for entry in manifest["invariants"] for name in entry["lean_theorems"]]
    assert all(entry["lean_file"] in _LEAN_INVARIANTS and entry["lean_theorems"]
               for entry in manifest["invariants"])
    theorems = []
    for path, namespace in _LEAN_INVARIANTS.items():
        source = (_REPO_ROOT / path).read_text(encoding="utf-8")
        code = check_lean_no_sorry.strip_lean_comments_and_strings(source)
        assert not re.search(r"^#print axioms\b", code, re.M)
        sections = re.split(r"^/-! (INV-[A-Z0-9-]+)\.", source, flags=re.M)
        by_id: dict[str, list[str]] = {}
        for inv_id, body in zip(sections[1::2], sections[2::2], strict=True):
            section_code = check_lean_no_sorry.strip_lean_comments_and_strings("/-!" + body)
            by_id.setdefault(inv_id, []).extend(
                namespace + name for name in re.findall(r"^theorem\s+(\w+)", section_code, re.M)
            )
        assert by_id == {entry["inv_id"]: entry["lean_theorems"] for entry in manifest["invariants"]
                         if entry["lean_file"] == path}
        theorems.extend(namespace + name for name in re.findall(r"^theorem\s+(\w+)", code, re.M))

    printed = _axiom_queries()
    closure_printed = [name for name in printed if name.startswith(tuple(_LEAN_INVARIANTS.values()))]
    assert len(printed) == len(set(printed)) == 320
    assert len(declared) == len(set(declared)) == 283
    assert sorted(declared) == sorted(closure_printed) == sorted(theorems)


def _axiom_queries() -> list[str]:
    source = _AXIOM_CHECK_PATH.read_text(encoding="utf-8")
    code = check_lean_no_sorry.strip_lean_comments_and_strings(source)
    names = re.findall(r"^[ \t]*#print axioms[ \t]+(\S+)", code, re.M)
    assert all(name.startswith("MindIESimSpec.") for name in names)
    return names


@pytest.mark.case_timeout(300)
def test_lean_build_and_axiom_dependencies() -> None:
    lake = shutil.which("lake", path=os.pathsep.join((os.environ.get("PATH", ""), str(Path(_ELAN_HOME) / "bin"))))
    if lake is None:
        if _REQUIRE_LEAN or os.environ.get("MINDIE_REQUIRE_LEAN") == "1":
            pytest.fail("MINDIE_REQUIRE_LEAN=1 requires the pinned Lean toolchain and lake")
        pytest.skip("lake is unavailable")
    env = (("ELAN_HOME", _ELAN_HOME),)
    formal = _REPO_ROOT / "formal"
    _run((lake, "build"), formal, env)
    output = _run((lake, "env", "lean", "AxiomCheck.lean"), formal, env)
    reports = re.findall(r"^'([\w.]+)' (?:depends on axioms:|does not depend on any axioms)", output, re.M)
    assert reports == _axiom_queries()
    assert "sorryAx" not in output
    assert len(re.findall(r"depends on axioms:", output)) == len(re.findall(r"depends on axioms:\s*\[[^\]]*\]", output))
    for axioms in re.findall(r"depends on axioms:\s*\[([^\]]*)\]", output):
        assert set(re.findall(r"[\w.]+", axioms)) <= {"propext", "Classical.choice", "Quot.sound"}


def test_bilingual_closure_spec_parity() -> None:
    assert _ZH_SPEC_PATH.is_file(), "missing Chinese closure spec"
    assert _EN_SPEC_PATH.is_file(), "missing English closure spec"

    zh_text = _ZH_SPEC_PATH.read_text(encoding="utf-8")
    en_text = _EN_SPEC_PATH.read_text(encoding="utf-8")
    for contents in (zh_text, en_text):
        headings = re.findall(r"^## (.+)$", contents, re.M)
        assert [heading.split(". ", 1)[0] for heading in headings] == list("123456")

    zh_invs = re.findall(r"^### (INV-[A-Z0-9-]+)$", zh_text, re.M)
    en_invs = re.findall(r"^### (INV-[A-Z0-9-]+)$", en_text, re.M)
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_invs = [item["inv_id"] for item in manifest["invariants"]]
    assert zh_invs == en_invs == manifest_invs
    assert len(set(manifest_invs)) == len(manifest_invs) >= 15

    for path, contents in ((_ZH_SPEC_PATH, zh_text), (_EN_SPEC_PATH, en_text)):
        assert not re.search(r"/(?:Users|home)/", contents), f"local path in {path.name}"
        links = re.findall(r"\[[^\]]*\]\(([^ )]+)\)", contents)
        assert all("://" not in link and not Path(link).is_absolute() for link in links), path.name
        relative = [link.split("#", 1)[0] for link in links if not link.startswith("#")]
        assert [target for target in relative if not (path.parent / target).is_file()] == [], path.name

    _run((sys.executable, "scripts/ci/check_docs_and_agents.py", "--root", str(_REPO_ROOT)), _REPO_ROOT)


def test_manifest_owners_oracles_and_test_nodes_resolve() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    active = manifest["active_closed_waves"]
    assert active == list(WAVES[:len(active)]), "closure waves must form an ordered prefix"
    test_names = {name for name, _ in inspect.getmembers(test_closure_oracles, inspect.isfunction)
                  if name.startswith("test_inv_")}
    oracle_names = {name for name, _ in inspect.getmembers(spec_oracles, inspect.isfunction)
                    if name.startswith("oracle_")}
    imports = [node for node in ast.walk(ast.parse(inspect.getsource(spec_oracles)))
               if isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in imports:
        modules = [name.name for name in node.names] if isinstance(node, ast.Import) else [node.module]
        assert all(module and module.split(".")[0] in sys.stdlib_module_names for module in modules)
    entries = manifest["invariants"]
    assert manifest["spec_revision"] == 12
    assert len(entries) == 34
    assert sum(entry["closes_in"] in active for entry in entries) == 34
    wave_entries = [entry for entry in entries if entry["lean_file"].endswith("/Wave5C2Invariants.lean")]
    assert [entry["rc_id"] for entry in wave_entries] == [f"INV-{n}" for n in range(27, 35)]
    assert all(entry["spec_revision"] == 12 and entry["closes_in"] == "5C2" for entry in wave_entries)
    assert len({entry["oracle_symbol"] for entry in entries}) == len(entries)
    assert {entry["oracle_symbol"] for entry in entries} == oracle_names
    assert {entry["test_node_id"] for entry in entries} == {
        f"tests/sim/spec_oracle/test_closure_oracles.py::{name}" for name in test_names}
    for entry in entries:
        inv_id = entry["inv_id"]
        assert hashlib.sha256(entry["input_description"].encode()).hexdigest() == entry["input_digest"]
        assert entry["closes_in"] in WAVES
        expected_func = "test_" + inv_id.lower().replace("-", "_")
        assert entry["test_node_id"].endswith("::" + expected_func)
        test_code = ast.parse(inspect.getsource(getattr(test_closure_oracles, expected_func)))
        invoked = {node.func.id for node in ast.walk(test_code)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        assert entry["oracle_symbol"] in invoked and "_assert_ratchet" in invoked
        assert entry["spec_zh"] == f"docs/architecture/mindie-sim-closure-spec.md#{inv_id.lower()}"
        assert entry["spec_en"] == f"docs/architecture/mindie-sim-closure-spec.en.md#{inv_id.lower()}"
        assert entry["baseline_status"] == (
            "green" if entry["baseline_prod_value"] == entry["expected_oracle_value"] else "red_reproduced")
        owner = importlib.import_module(entry["owner_module"])
        for part in entry["owner_symbol"].split("."):
            owner = getattr(owner, part)
        if entry["closes_in"] in active:
            if inv_id == "INV-CAUSAL-DVFS-WATERFALL":
                # The sealed Phase-B retiming refactor moved this historical
                # tag to the waterfall half of the same joint invariant.
                assert "integrate_clock_work_ratio" in invoked and "_delta_group" in invoked
                owner = importlib.import_module("mindie_agent.profiler.reconcile.law5_and_waterfall")._delta_group
            assert re.search(rf"(?<![\w-]){re.escape(inv_id)}(?![\w-])", inspect.getsource(owner)), (
                f"{entry['owner_module']}:{entry['owner_symbol']} lacks closed contract {inv_id}")
