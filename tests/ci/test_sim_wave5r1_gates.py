# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise each Wave 5R1 rule with source fixtures and the checked-out tree."""

import ast
from pathlib import Path
from textwrap import dedent

import pytest
from scripts.ci import check_sim_hub_dag as dag
from scripts.ci import check_sim_wave5r1_gates as gates

ROOT = Path(__file__).resolve().parents[2]


def _rules(path, code):
    return {item.rule for item in gates.check_source(path, ast.parse(dedent(code)))}


@pytest.mark.parametrize(("path", "code"), (
    (gates.EVALUATOR, "from ..schema.case import Case as Scenario"),
    (gates.EVALUATOR, "def replay(x: 'Case'): return x"),
    (gates.EVALUATOR, "def run(): return schema.Case()"),
    (gates.EVALUATOR, "def run(self): return self.case"),
    (gates.PHYSICAL_PLAN, "result = module.plan_projection_metadata"),
    (gates.PHYSICAL_PLAN, "result = _replay_case(plan)"),
    (gates.SPINE, "result = _logical_graph_bindings"),
    (gates.SPINE, "result = _PROJECTIONS"),
    (gates.SPINE, "def evaluate_physical_plan(plan, /, *, source: Case): return plan"),
    (gates.SPINE, "def helper(): return schema.Case()\ndef evaluate_physical_plan(plan): return helper()"),
    (gates.SPINE, """
        class CanonicalOriginSpine:
            def evaluate(self, plan):
                return self.forward(plan)
            def forward(self, plan):
                return self.replay(plan)
            def replay(self, plan):
                return self.case
    """),
    (gates.EVALUATOR, "def helper(self): return self.case\ndef evaluate_physical_plan(plan): return helper(plan)"),
    (gates.SPINE, """
        class CanonicalOriginSpine:
            async def evaluate(self, plan):
                def inner():
                    return self.case
                return inner()
    """),
    (gates.SIM + "prediction/execution/sub.py", "result = _PROJECTIONS"),
    (gates.SIM + "prediction/execution/sub.py", """
        from ...ir.physical_plan import PhysicalKernelPlan as Physical
        from ...schema.case import Case as Ambient
        async def replay(*plans: 'tuple[Physical, ...]', case: 'Ambient'):
            return plans
    """),
    (gates.SIM + "prediction/execution/sub.py", """
        class Replay:
            def run(self, plan: ir.PhysicalKernelPlan):
                return self.case
    """),
))
def test_no_ambient_case_rejects_replay_dependencies(path, code):
    assert _rules(path, code) == {gates.NO_CASE}


@pytest.mark.parametrize("path", (gates.SPINE, gates.SIM + "prediction/execution/other.py"))
def test_no_ambient_case_allows_frontend_ingress_and_case_free_replay(path):
    assert not _rules(path, """
        from ..schema.case import Case
        class CanonicalOriginSpine:
            def resolve(self, case: Case):
                return self.case
            def evaluate(self, plan: PhysicalKernelPlan):
                return self.replay(plan)
            def replay(self, plan):
                return submit(plan)
        def evaluate_physical_plan(plan: PhysicalKernelPlan):
            return submit(plan)
    """)


@pytest.mark.parametrize("code", (
    "from collections import OrderedDict as order\nMEMO = order()",
    "import collections as c\nMEMO = c.defaultdict(int)",
    "from collections import deque as queue\nMEMO = queue()",
    "import collections as c\nMEMO = c.deque()",
    "if feature_flag:\n    MEMO = set()",
    "MEMO = list(range(3))",
    "MEMO = dict(x=1)",
    "_CACHE = {}",
    "_CACHE: list[int] = []",
    "def load():\n    global _CACHE\n    _CACHE = {}",
    "LOOKUP = {'a': 1}\ndef load():\n    LOOKUP['b'] = 2",
    "LOOKUP = {'a': 1}\ndef load():\n    alias = LOOKUP\n    alias.clear()",
    "ITEMS = [1]\ndef load():\n    ITEMS.append(2)",
    "ITEMS = {1}\ndef load():\n    ITEMS.add(2)",
    "ITEMS = {1}\ndef load():\n    ITEMS.pop()",
    "ITEMS = {'a': 1}\nITEMS.update(b=2)",
    "from functools import lru_cache as memo\n@memo(4)\ndef get():\n    result = {'x': 1}\n    return result",
    "import functools as f\n@f.cache\ndef get() -> tuple[list[int], ...]:\n    return ([],)",
))
def test_purity_rejects_mutable_global_containers(code):
    assert gates.PURITY in _rules(gates.SIM + "prediction/example.py", code)


def test_purity_allows_read_only_tables_local_mutation_and_immutable_results():
    assert not _rules(gates.SIM + "rewrite/example.py", """
        from functools import lru_cache
        from collections import deque
        from types import MappingProxyType
        TABLE = {"constant": (0, 1)}
        FROZEN = MappingProxyType({})
        LABELS = frozenset({"x", "y"})
        @lru_cache
        def get():
            table = dict(TABLE)
            table.update(x=())
            return tuple(deque(table))
        def update(TABLE):
            TABLE.clear()
    """)
    assert gates.PURITY in _rules(gates.SIM + "ir/example.py", "TABLE = {'x': 1}")


@pytest.mark.parametrize("package", ("prediction", "hub", "rewrite", "optimization", "public", "export", "cli"))
def test_both_gates_reject_transitive_frontend_imports(tmp_path, package):
    def write(path, code):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")

    write(gates.SIM + "catalog/obligation_deriver.py", "from . import helper\n")
    write(gates.SIM + "catalog/helper.py", "from mindie_agent.core import bridge\n")
    write("mindie_agent/core/bridge.py", f"from mindie_agent.sim.{package} import forbidden\n")
    assert [v.rule for v in gates.audit(tmp_path)] == [gates.PURITY]
    report = dag.audit(tmp_path, "all", strict_leaf_purity=True)
    assert any(v["rule"] == gates.PURITY for v in report["forbidden_edges"])
    write("mindie_agent/core/bridge.py", "from mindie_agent.sim.schema import allowed\n")
    assert not gates.audit(tmp_path)
    assert not any(v["rule"] == gates.PURITY for v in dag.audit(tmp_path, "all")["forbidden_edges"])


def test_purity_checks_dynamic_imports_and_initializers(tmp_path):
    folder = tmp_path / gates.SIM / "catalog"
    folder.mkdir(parents=True)
    (folder / "obligation_deriver.py").write_text("", encoding="utf-8")
    (folder / "__init__.py").write_text(dedent("""
        from importlib import import_module as load
        def reader():
            return load("mindie_agent.sim.hub" + ".evaluator")
    """), encoding="utf-8")
    assert [v.rule for v in gates.audit(tmp_path)] == [gates.PURITY]


@pytest.mark.parametrize("code", (
    "x = field(default=0, compare=False)",
    "x = dataclasses.field(compare=False)",
    "import dataclasses as dc\nx = dc.field(compare=False)",
    "from dataclasses import field as member\nx = member(compare=False)",
    "from dataclasses import field as f\nFLAG = False\nx = f(compare=FLAG)",
    "import dataclasses as dc\nFLAG = True\nx = dc.field(compare=FLAG)",
    "x = field(compare=1)",
))
def test_total_comparison_rejects_all_field_exemptions(code):
    assert _rules(gates.SIM + "schema/example.py", code) == {gates.TOTAL_CMP}


def test_total_comparison_allows_fields_with_default_comparison():
    assert not _rules(gates.SIM + "schema/example.py", """
        import dataclasses as dc
        from dataclasses import field as f
        x = field(default=0, repr=False)
        y = dc.field(compare=True)
        w = f(compare=True)
        z = something.field(compare=False)
    """)


@pytest.mark.parametrize(("path", "code"), (
    (gates.SIM + "cli/demo.py", "result = replace(record, plan_sha256='forged')"),
    ("mindie_agent/mcp/demo.py", "result = dataclasses.replace(record, receipt_sha256='forged')"),
    (gates.SIM + "export/demo.py", "import dataclasses as dc\nx = dc.replace(record, physical_plan_sha256='forged')"),
    (gates.SIM + "public/demo.py", "from dataclasses import replace as r\nx = r(receipt, plan_sha256='forged')"),
    (gates.SIM + "public/demo.py", "import dataclasses as dc\nr = dc.replace\nx = r(receipt, plan_sha256='forged')"),
    (gates.SIM + "public/demo.py", """
        from receipt import EvaluatedOriginReceipt as Sealed
        def edit(record: 'Sealed'):
            alias = record
            return replace(alias, summary=other)
    """),
    (gates.SIM + "optimization/demo.py", """
        from dataclasses import replace as change
        def edit():
            verified = VerifiedLogicalProgram()
            return change(verified, graph=other)
    """),
    (gates.SIM + "optimization/demo.py", "price = oracle._report(scenario)"),
    (gates.ORACLE, "def finalize_plan(plan):\n    return _report(plan)"),
    (gates.SURFACES[0], "def verify_surface_projection(receipts, row): pass"),
    (gates.SURFACES[1], "from .verify import verify_surface_projection"),
))
def test_single_receipt_rejects_forgery_bypasses_and_missing_verifiers(path, code):
    assert _rules(path, code) == {gates.SINGLE_RECEIPT}


def test_single_receipt_allows_projection_and_unrelated_replacements():
    for path in gates.SURFACES:
        assert not _rules(path, """
            from dataclasses import replace as r
            def project(receipts, bundle):
                verify_surface_projection(receipts, bundle)
                return r(bundle, title="summary")
        """)
    assert not _rules(gates.ORACLE, "def screen(plan):\n    return _report(plan)")


@pytest.mark.parametrize("code", (
    "EvaluatedOriginReceipt()",
    "from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt as R\nR()",
    "from mindie_agent.sim.ir import origin_receipt\norigin_receipt.EvaluatedOriginReceipt()",
    "import mindie_agent.sim.ir.origin_receipt as mod\nmod.EvaluatedOriginReceipt()",
    "from mindie_agent.sim.ir import EvaluatedOriginReceipt as R\nR()",
))
def test_single_receipt_allows_only_the_evaluator_to_construct_receipts(tmp_path, code):
    constructor_paths = (
        gates.EVALUATOR,
        gates.SIM + "public/reporting.py",
        gates.ORACLE,
        gates.SIM + "cli/commands.py",
        "mindie_agent/mcp/tools.py",
        gates.SIM + "schema/example.py",
    )
    expected = []
    for path in constructor_paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        prefix = "verify_surface_projection(receipts, bundle)\n" if path in gates.SURFACES else ""
        target.write_text(prefix + code, encoding="utf-8")
        if path != gates.EVALUATOR:
            expected.append((gates.SINGLE_RECEIPT, path, (prefix + code).count("\n") + 1))

    assert [(v.rule, v.path, v.line) for v in gates.audit(tmp_path)] == sorted(expected)


def test_single_receipt_allows_type_references():
    assert not _rules(gates.ORACLE, """
        from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt as R

        def project(receipt: R) -> R:
            return receipt
    """)


def test_repository_passes_all_four_gates():
    assert not gates.audit(ROOT)
