# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AG015 zero-allowlist UML bijection, reachability & hardware target lock tests.

[Role] Verify permanent ``AG015-A``, ``AG015-B``, and ``AG015-C`` governance
  invariants: literal-zero ceilings, zero banned allowlist identifiers, exact
  ``Code <-> docs/architecture.md`` manifest/Mermaid bijection, production-root
  anti-barrel & anti-registry-stuffing reachability, Ascend/neutral hardware
  provenance enforcement, unconditional non-differential CLI enforcement, and
  ``ci_scope.py`` / ``ci.yml`` architecture-contract wiring.
[Invariants] Pure Tier-0 in-memory/``tmp_path`` behavioral tests with zero
  subprocesses, network I/O, or repository mutations.
[Timeouts & Locks] Bounded local AST and synthetic fixture checks (< 5s).
[Side-Effect Policy] Writes synthetic fixtures exclusively under ``tmp_path``.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path, PurePosixPath

import pytest
import scripts.ci.sim._arch_governance_ag015 as ag015
import scripts.ci.sim.check_arch_governance as arch_gov

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[3]
_BANNED_AG015_NAME_RE = re.compile(r"^_?AG015_.*(?:ALLOWLIST|EXEMPT|IGNORE|SKIP)$")
_VALID_REV = "a" * 40
_VALID_SHA = "b" * 64


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _load_ci_scope():
    scope_path = REPO_ROOT / ".github" / "scripts" / "ci_scope.py"
    spec = importlib.util.spec_from_file_location("sim_ci_scope_test_mod", scope_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_minimal_valid_repo(root: Path) -> None:
    """Create a minimal self-contained repo that passes AG015-A, AG015-B, and AG015-C."""
    _write(
        root / "pyproject.toml",
        '[project]\nname = "mindie-agent"\n\n[project.scripts]\n',
    )
    init_all = sorted(ag015.PUBLIC_ENTRYPOINT_CONTRACT["init_all"])
    lazy_aliases = dict(ag015.PUBLIC_ENTRYPOINT_CONTRACT["init_lazy_aliases"])
    init_lines = [
        "from . import api as _api_ref",
        "__all__ = " + repr(init_all),
        "_LAZY_SUBMODULES = " + repr(sorted(ag015.PUBLIC_ENTRYPOINT_CONTRACT["init_lazy_submodules"])),
        "_LAZY_ALIASES = " + repr(lazy_aliases),
    ]
    _write(root / "mindie_agent" / "sim" / "__init__.py", "\n".join(init_lines) + "\n")
    _write(root / "mindie_agent" / "sim" / "__main__.py", 'from mindie_agent.sim.cli import main\n')
    _write(
        root / "mindie_agent" / "sim" / "cli" / "__init__.py",
        "from mindie_agent.sim.hub.leaf_registry import _DEFAULT_DESCRIPTORS\n"
        "def main():\n"
        "    return _DEFAULT_DESCRIPTORS\n",
    )
    _write(root / "mindie_agent" / "sim" / "cli" / "export.py", "def run(): return 0\n")
    _write(
        root / "mindie_agent" / "sim" / "api.py",
        'from mindie_agent.sim.cli import export as _e\n'
        'from .ir import attention, fusion, matrix, moe, signatures, vocabulary\n'
        'from .dev_probe import PROBE_OK\n'
        '__all__ = ["attention", "fusion", "matrix", "moe", "signatures", "vocabulary", "PROBE_OK"]\n',
    )
    _write(root / "mindie_agent" / "sim" / "solve.py", "SOLVE_OK = True\n")
    _write(root / "mindie_agent" / "sim" / "export.py", "EXPORT_OK = True\n")
    _write(root / "mindie_agent" / "sim" / "cohort_accuracy.py", "COHORT_OK = True\n")
    _write(root / "mindie_agent" / "sim" / "structure" / "__init__.py", "STRUCT_OK = True\n")
    for package, module, symbol in (
        ("agent", "efficiency", "project_efficiency"),
        ("calibration", "bundle", "load_calibration_bundle"),
    ):
        directory = root / "mindie_agent" / "sim" / package
        _write(directory / "__init__.py", f"from .{module} import {symbol}\n__all__ = ['{symbol}']\n")
        _write(directory / f"{module}.py", f"def {symbol}(value): return value\n")
    for sub in ("__init__", "attention", "fusion", "matrix", "moe", "signatures", "vocabulary"):
        _write(root / "mindie_agent" / "sim" / "ir" / f"{sub}.py", "OK = True\n")
    for sub in ("__init__", "scoreboard", "subgraph_parity"):
        _write(root / "mindie_agent" / "sim" / "observations" / f"{sub}.py", "OK = True\n")
    _write(root / "mindie_agent" / "sim" / "observations" / "communication" / "__init__.py", "OK = True\n")
    _write(root / "mindie_agent" / "sim" / "observations" / "scoreboard.py",
           'from .communication import OK\n__all__ = ["OK"]\n')
    _write(root / "mindie_agent" / "sim" / "prediction" / "__init__.py", "OK = True\n")
    _write(root / "mindie_agent" / "sim" / "hub" / "__init__.py", "")
    _write(
        root / "mindie_agent" / "sim" / "hub" / "leaf_registry.py",
        "from mindie_agent.sim.prediction.operators.demo.kernel import DEMO_DESCRIPTOR\n"
        "_DEFAULT_DESCRIPTORS = (DEMO_DESCRIPTOR,)\n",
    )
    _write(root / "mindie_agent" / "sim" / "prediction" / "operators" / "__init__.py", "OK = True\n")
    _write(root / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "__init__.py", "OK = True\n")
    _write(
        root / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "kernel.py",
        "# sm90 is unsupported; Ascend Triton kernel only.\n"
        'TARGET_BACKEND = "ascend"\n'
        "class SourceRef:\n"
        "    def __init__(self, repository, revision, relative_path, source_sha256):\n"
        "        pass\n"
        "SOURCES = (\n"
        f'    SourceRef("vllm-project/vllm-ascend", "{_VALID_REV}", "vllm_ascend/ops/demo.py", "{_VALID_SHA}"),\n'
        ")\n"
        "class DemoLeaf:\n"
        "    def build_program(self, op, hw):\n"
        "        return op\n"
        "DEMO_DESCRIPTOR = LeafKernelDescriptor('demo', frozenset(), frozenset({'ascend_demo_kernel'}), DemoLeaf())\n",
    )
    _write(root / "mindie_agent" / "sim" / "dev_probe.py", "PROBE_OK = True\n")

    manifest = {
        "schema": "mindie-sim.ag015-architecture-manifest/1",
        "bilingual_mirror_required": False,
        "subsystems": [
            {
                "id": "L0_CONTRACTS",
                "layer": "L0",
                "selectors": ["mindie_agent/sim/ir/**"],
                "allowed_edges": [],
            },
            {
                "id": "L2_PROGRAM",
                "layer": "L2",
                "selectors": [
                    "mindie_agent/sim/prediction/__init__.py",
                    "mindie_agent/sim/hub/__init__.py",
                ],
                "allowed_edges": ["L0_CONTRACTS"],
            },
            {
                "id": "L3_OPERATORS",
                "layer": "L3",
                "selectors": ["mindie_agent/sim/prediction/operators/**"],
                "allowed_edges": ["L0_CONTRACTS", "L2_PROGRAM"],
            },
            {
                "id": "L5_ENTRY",
                "layer": "L5b",
                "selectors": [
                    "mindie_agent/sim/__init__.py",
                    "mindie_agent/sim/__main__.py",
                    "mindie_agent/sim/cli/**",
                    "mindie_agent/sim/hub/leaf_registry.py",
                    "mindie_agent/sim/api.py",
                    "mindie_agent/sim/solve.py",
                    "mindie_agent/sim/export.py",
                    "mindie_agent/sim/cohort_accuracy.py",
                    "mindie_agent/sim/structure/**",
                    "mindie_agent/sim/agent/**",
                    "mindie_agent/sim/calibration/**",
                    "mindie_agent/sim/observations/**",
                ],
                "allowed_edges": ["L0_CONTRACTS", "L2_PROGRAM", "L3_OPERATORS", "DEV_TOOLS"],
            },
            {
                "id": "DEV_TOOLS",
                "layer": "DEV",
                "selectors": ["mindie_agent/sim/dev_probe.py"],
                "allowed_edges": ["L0_CONTRACTS", "L2_PROGRAM", "L3_OPERATORS"],
            },
        ],
    }
    mermaid = "\n".join([
        "flowchart TD",
        '    L0_CONTRACTS["L0_CONTRACTS"]',
        '    L2_PROGRAM["L2_PROGRAM"]',
        '    L3_OPERATORS["L3_OPERATORS"]',
        '    L5_ENTRY["L5_ENTRY"]',
        '    DEV_TOOLS["DEV_TOOLS"]',
        "    L2_PROGRAM --> L0_CONTRACTS",
        "    L3_OPERATORS --> L0_CONTRACTS",
        "    L3_OPERATORS --> L2_PROGRAM",
        "    L5_ENTRY --> L0_CONTRACTS",
        "    L5_ENTRY --> L2_PROGRAM",
        "    L5_ENTRY --> L3_OPERATORS",
        "    DEV_TOOLS --> L0_CONTRACTS",
        "    DEV_TOOLS --> L2_PROGRAM",
        "    DEV_TOOLS --> L3_OPERATORS",
        "    L5_ENTRY --> DEV_TOOLS",
    ])
    doc = (
        "# Architecture\n\n"
        "<!-- ag015:architecture-manifest:start -->\n"
        "```json\n"
        + json.dumps(manifest, indent=2)
        + "\n```\n"
        "<!-- ag015:architecture-manifest:end -->\n\n"
        "```mermaid\n"
        + mermaid
        + "\n```\n"
    )
    _write(root / "docs" / "architecture" / "mindie-sim.md", doc)


@pytest.mark.case_timeout(30)
def test_ag015_real_repo_passes_and_ratchet_zero_ceilings_locked() -> None:
    expected_ceilings = (
        "AG015_MAX_UNMAPPED_MODULES",
        "AG015_MAX_UNREACHABLE_MODULES",
        "AG015_MAX_UNREACHABLE_HOOKS",
        "AG015_MAX_FOREIGN_HW_MODULES",
    )
    ag015_src = (REPO_ROOT / "scripts" / "ci" / "sim" / "_arch_governance_ag015.py").read_text(encoding="utf-8")
    ag015_tree = ast.parse(ag015_src)
    counts = {name: 0 for name in expected_ceilings}
    for node in ast.walk(ag015_tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in counts:
                    assert isinstance(node.value, ast.Constant) and type(node.value.value) is int and node.value.value == 0
                    counts[t.id] += 1
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in counts:
            assert isinstance(node.value, ast.Constant) and type(node.value.value) is int and node.value.value == 0
            counts[node.target.id] += 1
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            assert node.target.id not in counts
    assert all(count == 1 for count in counts.values())

    for script_rel in (
        "scripts/ci/sim/_arch_governance_ag015.py",
        "scripts/ci/sim/check_arch_governance.py",
    ):
        tree = ast.parse((REPO_ROOT / script_rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            for attr in ("id", "name", "attr", "arg", "asname"):
                val = getattr(node, attr, None)
                if isinstance(val, str):
                    assert not _BANNED_AG015_NAME_RE.match(val), f"banned AG015 identifier {val!r} in {script_rel}"

    assert ag015.check_ag015(REPO_ROOT) == ()


def test_ag015_minimal_fixture_passes_and_bare_tree_fails_closed(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    _build_minimal_valid_repo(proj)
    assert ag015.check_ag015(proj) == ()

    bare = tmp_path / "bare"
    _write(bare / "mindie_agent" / "sim" / "lone.py", "X = 1\n")
    bare_findings = ag015.check_ag015(bare)
    assert any(v.rule == "AG015-A" and "docs/architecture/mindie-sim.md" in v.message for v in bare_findings)


@pytest.mark.parametrize(("package", "module"), [("agent", "efficiency"), ("calibration", "bundle")])
def test_sdk_reachability_requires_a_public_binding(tmp_path: Path, package: str, module: str) -> None:
    _build_minimal_valid_repo(tmp_path)
    init = tmp_path / "mindie_agent" / "sim" / package / "__init__.py"
    # A private import alone must not rescue an unused implementation.
    _write(init, init.read_text(encoding="utf-8").splitlines()[0] + "\n__all__ = []\n")
    findings = ag015.check_ag015(tmp_path)
    assert [(item.rule, item.path) for item in findings] == [
        ("AG015-B", PurePosixPath(f"mindie_agent/sim/{package}/{module}.py")),
    ]


def test_ag015_a_catches_unmapped_phantom_overlap_mermaid_edge_and_bilingual_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Unmapped python, json, and nested build/ data file
    proj = tmp_path / "unmapped"
    _build_minimal_valid_repo(proj)
    _write(proj / "mindie_agent" / "sim" / "unmapped_mod.py", "X = 1\n")
    _write(proj / "mindie_agent" / "sim" / "_data" / "abi" / "orphan.json", "{}\n")
    _write(proj / "mindie_agent" / "sim" / "_data" / "primitives" / "build" / "table.json", "{}\n")
    rc = arch_gov.main(["--root", str(proj)])
    out = capsys.readouterr().out
    assert rc == arch_gov.EXIT_VIOLATIONS
    assert "AG015-A" in out and "unmapped_mod.py" in out and "orphan.json" in out and "build/table.json" in out

    # 2. Phantom selector, overlapping selectors, & Mermaid edge mismatch
    proj2 = tmp_path / "phantom_mermaid"
    _build_minimal_valid_repo(proj2)
    doc_path = proj2 / "docs" / "architecture" / "mindie-sim.md"
    doc_txt = doc_path.read_text(encoding="utf-8")
    doc_txt = doc_txt.replace('"mindie_agent/sim/dev_probe.py"', '"mindie_agent/sim/dev_probe.py", "mindie_agent/sim/nonexistent_phantom.py", "mindie_agent/sim/api.py"')
    doc_txt = doc_txt.replace("    L2_PROGRAM --> L0_CONTRACTS\n", "")
    _write(doc_path, doc_txt)
    findings = ag015.check_ag015(proj2)
    msgs = [v.message for v in findings if v.rule == "AG015-A"]
    assert any("phantom" in m for m in msgs)
    assert any("matches multiple selectors" in m and "mindie_agent/sim/api.py" in m for m in msgs)
    assert any("L2_PROGRAM -> L0_CONTRACTS" in m for m in msgs)

    # 3. Forbidden cross-subsystem import edges (direct, import_module, from mindie_agent.sim, dev_probe) & aliased TYPE_CHECKING
    proj3 = tmp_path / "bad_edge"
    _build_minimal_valid_repo(proj3)
    _write(
        proj3 / "mindie_agent" / "sim" / "ir" / "attention.py",
        "from typing import TYPE_CHECKING as TC\n"
        "import importlib\n"
        "if TC:\n"
        "    from mindie_agent.sim.prediction.operators.demo import kernel\n"
        "from mindie_agent.sim import api\n"
        "import mindie_agent.sim.dev_probe\n"
        'def go(): return importlib.import_module("mindie_agent.sim.cli")\n',
    )
    findings3 = [v for v in ag015.check_ag015(proj3) if v.rule == "AG015-A"]
    assert not any("demo.kernel" in v.message for v in findings3)
    assert any("L0_CONTRACTS -> L5_ENTRY" in v.message and 'mindie_agent.sim.api' in v.message for v in findings3)
    assert any("L0_CONTRACTS -> L5_ENTRY" in v.message and 'mindie_agent.sim.cli' in v.message for v in findings3)
    assert any("L0_CONTRACTS -> DEV_TOOLS" in v.message and "mindie_agent.sim.dev_probe" in v.message for v in findings3)

    # 4. Chained Mermaid edge in bilingual mirror & wildcard recursive selector matching
    proj4 = tmp_path / "bilingual"
    _build_minimal_valid_repo(proj4)
    en_doc = (proj4 / "docs" / "architecture" / "mindie-sim.md").read_text(encoding="utf-8").replace(
        "L5_ENTRY --> DEV_TOOLS", "L5_ENTRY --> DEV_TOOLS\n    L0_CONTRACTS --> Ghost --> DEV_TOOLS",
    )
    _write(proj4 / "docs" / "architecture" / "mindie-sim.en.md", en_doc)
    findings4 = ag015.check_ag015(proj4)
    assert any(v.rule == "AG015-A" and "mindie-sim.en.md" in v.message for v in findings4)
    assert ag015._match_selector("mindie_agent/sim/prediction/operators/demo/kernel.py", "mindie_agent/sim/prediction/op*/**")


def test_ag015_b_catches_unreviewed_exports_unregistered_leaves_and_collisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Unreviewed __all__, pure barrel hiding zombie, unread JSON cannot forge witness, tools/ cannot rescue
    proj = tmp_path / "barrel_and_all"
    _build_minimal_valid_repo(proj)
    init_path = proj / "mindie_agent" / "sim" / "__init__.py"
    bad_all = [*sorted(ag015.PUBLIC_ENTRYPOINT_CONTRACT["init_all"]), "sneaky_zombie"]
    init_path.write_text(
        re.sub(r"^__all__ = .*$", f"__all__ = {bad_all!r}", init_path.read_text(encoding="utf-8"), flags=re.M),
        encoding="utf-8",
    )
    _write(proj / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "zombie.py", "Z = 1\n")
    _write(
        proj / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "__init__.py",
        "from .zombie import Z\n__all__ = ['Z']\n",
    )
    _write(proj / "mindie_agent" / "sim" / "cli" / "unused.json", '{"note": "ghost_key"}\n')
    _write(proj / "tools" / "probe.py", 'from mindie_agent.sim.prediction.operators.demo.zombie import Z\n')
    rc = arch_gov.main(["--root", str(proj)])
    out = capsys.readouterr().out
    assert rc == arch_gov.EXIT_VIOLATIONS
    assert "AG015-B" in out
    assert "sneaky_zombie" in out
    assert 'mindie_agent.sim.prediction.operators.demo.zombie' in out

    # An unresolved descriptor and an aliased dynamic import fail closed.
    proj2 = tmp_path / "descriptor_and_collision"
    _build_minimal_valid_repo(proj2)
    reg_path = proj2 / "mindie_agent" / "sim" / "hub" / "leaf_registry.py"
    reg_path.write_text(
        reg_path.read_text(encoding="utf-8").replace(
            "_DEFAULT_DESCRIPTORS = (DEMO_DESCRIPTOR,)",
            "_DEFAULT_DESCRIPTORS = (DEMO_DESCRIPTOR, UNKNOWN_DESCRIPTOR, DEMO_DESCRIPTOR)",
        ),
        encoding="utf-8",
    )
    _write(proj2 / "mindie_agent" / "sim" / "cli" / "export" / "__init__.py", "OK = True\n")
    kern_path = proj2 / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "kernel.py"
    kern_path.write_text(
        kern_path.read_text(encoding="utf-8")
        + "from importlib import import_module as dyn_load\n"
        + "def wrap(x): return x\n"
        + "def load_dyn(name): return dyn_load(name)\n",
        encoding="utf-8",
    )
    findings2 = ag015.check_ag015(proj2)
    b_msgs = [v.message for v in findings2 if v.rule == "AG015-B"]
    assert any("statically imported descriptor" in m for m in b_msgs)
    assert any("DEMO_DESCRIPTOR is duplicate or undefined" in m for m in b_msgs)
    assert any("open-ended dynamic import_module" in m for m in b_msgs)
    assert any("collides with package" in m for m in b_msgs)


def test_ag015_c_catches_foreign_hw_reassignments_bad_repos_profiles_and_allows_ascend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    proj = tmp_path / "foreign_hw"
    _build_minimal_valid_repo(proj)
    _write(proj / "mindie_agent" / "sim" / "backends" / "nvidia.py", "PROFILE = {}\n")
    _write(
        proj / "mindie_agent" / "sim" / "backends" / "profiles" / "hopper.json",
        '{"backend": "cuda", "compute_capability": "sm90"}\n',
    )
    _write(
        proj / "mindie_agent" / "sim" / "prediction" / "operators" / "vector" / "fast_norm.py",
        'SRC = "csrc/kernels/rmsnorm_kernel.cu"\n'
        "def lower_op(op):\n"
        "    return op\n",
    )
    _write(
        proj / "mindie_agent" / "sim" / "prediction" / "operators" / "demo" / "kernel.py",
        'TARGET_BACKEND = "ascend"\n'
        'TARGET_BACKEND = "cuda"\n'
        "class SourceRef:\n"
        "    def __init__(self, repository, revision, relative_path, source_sha256):\n"
        "        pass\n"
        "def extra(): return None\n"
        "SOURCES = (\n"
        f'    SourceRef("vllm-project/vllm-ascend-cuda", "{_VALID_REV}", "../external/kernel.cpp", "{_VALID_SHA}"),\n'
        "    extra(),\n"
        ")\n"
        "class DemoLeaf:\n"
        "    def build_program(self, op, hw):\n"
        "        return op\n"
        "DEMO_DESCRIPTOR = LeafKernelDescriptor('demo', frozenset(), frozenset({'ascend_demo_kernel'}), DemoLeaf())\n",
    )
    rc = arch_gov.main(["--root", str(proj)])
    out = capsys.readouterr().out
    assert rc == arch_gov.EXIT_VIOLATIONS
    c_lines = [line for line in out.splitlines() if "AG015-C" in line]
    assert any("backends/nvidia.py" in line for line in c_lines)
    assert any("hopper.json" in line for line in c_lines)
    assert any("fast_norm.py" in line and ".cu" in line for line in c_lines)
    assert any("kernel.py" in line and "TARGET_BACKEND" in line for line in c_lines)
    assert any("vllm-project/vllm-ascend-cuda" in line for line in c_lines)
    assert any("../external/kernel.cpp" in line for line in c_lines)
    assert any("unresolvable/opaque SourceRef" in line for line in c_lines)


def test_ag015_unconditional_non_subtraction_and_ci_scope_contract() -> None:
    v_a = arch_gov.Violation("AG015-A", PurePosixPath("docs/architecture/mindie-sim.md"), 1, "fp_a", "unmapped")
    v_b = arch_gov.Violation("AG015-B", PurePosixPath("mindie_agent/sim/foo.py"), 1, "fp_b", "unreachable")
    v_c = arch_gov.Violation("AG015-C", PurePosixPath("mindie_agent/sim/backends/nvidia.py"), 1, "fp_c", "foreign")
    findings = (v_a, v_b, v_c)

    assert arch_gov.filter_allowlisted(findings) == findings
    assert arch_gov.new_violations(findings, findings) == findings

    ci_scope_path = REPO_ROOT / ".github" / "scripts" / "ci_scope.py"
    if ci_scope_path.is_file():
        ci_scope = _load_ci_scope()
        assert ci_scope.is_pure_doc_path("docs/architecture.md") is False
        assert ci_scope.is_pure_doc_path("docs/architecture.en.md") is False
        assert ci_scope.is_pure_doc_path("CONTRIBUTING.md") is True
        assert ci_scope.is_pure_doc_path("docs/modeling-fidelity.md") is True
        ci_scope_src = ci_scope_path.read_text(encoding="utf-8")
        assert '"--no-renames"' in ci_scope_src
        ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        quality_section = ci_yml.split("\n  test:\n", 1)[0]
        assert "python3 -B scripts/check_arch_governance.py --root . --strict" in quality_section
    else:
        gate_test_path = REPO_ROOT / "tests" / "gates" / "test_sim_governance.py"
        assert gate_test_path.is_file(), f"Missing monorepo sim governance gate test: {gate_test_path}"
        gate_test_src = gate_test_path.read_text(encoding="utf-8")
        assert "check_arch_governance.py" in gate_test_src
        assert "--strict" in gate_test_src
