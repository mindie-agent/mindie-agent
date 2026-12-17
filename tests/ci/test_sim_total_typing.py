# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the total-typing rules and protected-baseline CLI."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from textwrap import dedent, indent

import pytest
from scripts.ci import check_sim_total_typing as gate
from scripts.ci import pre_gate_check

ROOT = Path(__file__).resolve().parents[2]
SOURCE = f"{gate.SIM_PATH}/example.py"
W0_SOURCE = f"{gate.SIM_PATH}/ir/__init__.py"
POST_W0_SOURCE = f"{gate.SIM_PATH}/ir/op_extended_contracts.py"
CODEC_IR, CODEC_SCHEMA = gate.CODEC_BIJECTION_PATHS


def write(root: Path, path: str, source: str) -> Path:
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(dedent(source), encoding="utf-8")
    return destination


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    write(root, SOURCE, "value: int = 1\n")
    write(root, "mindie_agent/__init__.py", "")
    write(root, f"{gate.SIM_PATH}/__init__.py", "")
    (root / gate.CONFIG).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / gate.CONFIG, root / gate.CONFIG)
    return root


def snapshot(root: Path) -> str:
    gate.git(root, "add", "--all")
    tree_id = gate.git(root, "write-tree").decode().strip()
    head = gate.git(
        root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
        "commit-tree", tree_id, "-m", "Fixture snapshot",
    ).decode().strip()
    gate.git(root, "update-ref", "HEAD", head)
    return head


@pytest.fixture
def locked_tree(tree: Path) -> Path:
    write(tree, f"{gate.SIM_PATH}/prediction/__init__.py", "")
    for path in gate.LOCKED_TOTAL_TYPED_DIRS:
        write(tree, path if path.endswith(".py") else f"{path}/__init__.py", "")
    return tree


@pytest.fixture
def repo(locked_tree: Path) -> Path:
    gate.git(locked_tree, "init", "--quiet")
    snapshot(locked_tree)
    return locked_tree


def scan_rules(root: Path) -> set[str]:
    return {item.rule for item in gate.scan_tree(root).findings}


def codec_findings(root: Path) -> list[tuple[str, str]]:
    return [(item.path, item.expression) for item in gate.scan_tree(root).findings
            if item.rule == gate.CODEC_BIJECTION_RULE]


def tt04_findings(root: Path, rule: str) -> list[gate.Finding]:
    return [item for item in gate.scan_tree(root).findings if item.rule == rule]


@pytest.mark.parametrize("annotation", [
    "dict[str, float]", "Mapping[int, float]", "MutableMapping[int, float]", "Payload",
    "tuple[tuple[str, float], ...]", "tuple[Pair, ...]", "tuple[tuple[Key | int, float], ...]",
    "Slot[Key]", "Slot[Any]", "object", "CanonicalTable[Key, float]", "CanonicalTable[str | int, float]",
    "Mutable", "Unslotted", "list[int]", "OtherRecord",
])
def test_tt04_constructive_rejects_open_inherited_field_types(tree: Path, annotation: str) -> None:
    path = f"{gate.SIM_PATH}/schema/op_fields.py"
    write(tree, path, f"""
        from dataclasses import dataclass
        from collections.abc import Mapping, MutableMapping
        from typing import Any, TypeAlias
        from ..ir.domain_types import CanonicalTable
        from ..ir.total_values import Slot
        from ..ir.aliases import JsonValue as Payload, StringKey as Key

        Pair: TypeAlias = tuple[int | str, float]

        @dataclass(slots=True)
        class Mutable:
            value: int

        @dataclass(frozen=True)
        class Unslotted:
            value: int

        class OtherRecord:
            value: int

        @dataclass(frozen=True, slots=True)
        class Branch:
            data: "{annotation}"

        @dataclass(frozen=True, slots=True)
        class _OpSpecFields:
            branches: tuple[Slot[Branch], ...]
    """)
    write(tree, f"{CODEC_IR}/aliases.py", """
        from typing import NewType as Define, TypeAlias

        StringKey = Define("StringKey", str)
        JsonValue: TypeAlias = str | int | dict[str, "JsonValue"]
    """)
    write(tree, f"{CODEC_SCHEMA}/operators.py", """
        from dataclasses import dataclass
        from . import op_fields as contracts

        @dataclass(frozen=True, slots=True)
        class OpSpec(contracts._OpSpecFields):
            pass
    """)
    finding, = tt04_findings(tree, gate.TT04_CONSTRUCTIVE_RULE)
    assert (finding.path, finding.qualname) == (path, "Branch")
    assert finding.expression.startswith(f"data: {annotation!r} (")


@pytest.mark.parametrize(("module", "root_name"), [
    ("ir/logical_graph", "LogicalModelGraph"), ("ir/conservation", "VerifiedLogicalProgram"),
    ("schema/operators", "OpSpec"), ("ir/physical_plan", "PhysicalKernelPlan"),
    ("ir/origin_receipt", "EvaluatedOriginReceipt"), ("hub/spine", "ResolvedStepEnvironment"),
    ("ir/conservation", "SourceObligationLedger"),
])
def test_tt04_constructive_applies_to_each_causal_root(tree: Path, module: str, root_name: str) -> None:
    path = f"{gate.SIM_PATH}/{module}.py"
    write(tree, path, f"""
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)
        class {root_name}:
            payload: dict[int, float]
    """)
    finding, = tt04_findings(tree, gate.TT04_CONSTRUCTIVE_RULE)
    assert (finding.path, finding.qualname) == (path, root_name)


def test_tt04_constructive_accepts_exact_rational_scalars(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/logical_graph.py", """
        from dataclasses import dataclass
        from fractions import Fraction as Rational

        @dataclass(frozen=True, slots=True)
        class LogicalModelGraph:
            acceptance: float | Rational
            weights: tuple[Rational, ...]
    """)
    assert tt04_findings(tree, gate.TT04_CONSTRUCTIVE_RULE) == []


def test_tt04_constructive_accepts_closed_recursive_and_generic_records(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/bindings.py", """
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)
        class ValidatedDomainId:
            value: str
    """)
    write(tree, f"{CODEC_SCHEMA}/operators.py", """
        from dataclasses import dataclass
        from enum import StrEnum
        from typing import ClassVar, Generic, Literal, TypeAlias, TypeVar
        from ..ir.bindings import ValidatedDomainId as Identifier
        from ..ir.domain_types import CanonicalTable as Table
        from ..ir.provenance import OpaqueProvenance
        from ..ir.total_values import Metric, Slot
        from .overrides import Override

        T = TypeVar("T")
        ScalarMetric: TypeAlias = Metric[float]

        class Closed(StrEnum):
            FIRST = "first"

        @dataclass(frozen=True, slots=True)
        class NodeId(Identifier):
            pass

        @dataclass(frozen=True, slots=True)
        class Node(Generic[T]):
            value: T
            children: tuple["Node[T]", ...]

        @dataclass(frozen=True, slots=True)
        class OpSpec:
            registry: ClassVar[dict[str, str]] = {}
            trace: OpaqueProvenance
            scale: ScalarMetric
            feature: Slot[Literal["fast", "slow"]] | Override[Closed]
            count: tuple[int, str, bytes]
            node: Node[NodeId]
            rates: Table[Closed, float]
            ids: Table[NodeId | Literal[10, 20], Slot[int]]
            choices: tuple[tuple[Literal["a", "b"], float], ...]
    """)
    assert not any(item.rule in gate.TT04_RULES for item in gate.scan_tree(tree).findings)


@pytest.mark.parametrize(("path", "source"), [
    ("public/deleted.py", "OperatorFields = tuple[tuple[str, float], ...]"),
    ("catalog/deleted.py", "class OperatorDeclaration: pass"),
    ("stacks/deleted.py", "def build() -> 'tuple[LogicalAttrValue, ...]': pass"),
    ("compose/deleted.py", "from ..schema.operators import OperatorField as Field"),
    ("schema/operators.py", """
        from dataclasses import dataclass
        @dataclass(frozen=True, slots=True)
        class Base:
            metadata: int
        @dataclass(frozen=True, slots=True)
        class OpSpec(Base):
            pass
    """),
    ("ir/logical_graph.py", "class LogicalOpNode:\n    attrs: int"),
    ("schema/operators.py", "class TensorPrecisionABI:\n    weight_metadata = 1"),
    ("schema/structure_native.py", "class StructureOperator:\n    @property\n    def semantic_attrs(self): pass"),
    ("hub/rows.py", """
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class Rows:
            rows: tuple[tuple[str, int], ...]
            source: FrozenJsonMapping
    """),
    ("prediction/rows.py", """
        from dataclasses import dataclass
        from typing import NewType, TypeAlias
        Key = NewType("Key", str)
        Records: TypeAlias = tuple[tuple[Key | int, float], ...]
        @dataclass(frozen=True, slots=True)
        class Rows:
            rows: Records
    """),
    ("ir/rows.py", """
        from collections.abc import Mapping
        from dataclasses import dataclass
        @dataclass
        class Rows:
            index: Mapping[str, float]
            other: dict[int, float]
    """),
    ("catalog/rows.py", """
        from typing import Tuple as Row
        class Rows:
            keys: Row[str, ...]
            values: tuple[int, ...]
            def lookup(record, key: str) -> int:
                keys = record.keys
                return record.values[keys.index(key)]
    """),
])
def test_tt04_bag_rejects_explicit_and_disguised_bags(tree: Path, path: str, source: str) -> None:
    target = f"{gate.SIM_PATH}/{path}"
    write(tree, target, source)
    findings = tt04_findings(tree, gate.TT04_BAG_RULE)
    assert findings
    assert {item.path for item in findings} == {target}


def test_tt04_bag_checks_reachable_classes_outside_causal_dirs(tree: Path) -> None:
    path = f"{gate.SIM_PATH}/public/rows.py"
    write(tree, path, """
        from dataclasses import dataclass
        @dataclass(frozen=True, slots=True)
        class Rows:
            data: tuple[tuple[str, int], ...]
    """)
    write(tree, f"{CODEC_SCHEMA}/operators.py", """
        from dataclasses import dataclass
        from ..public.rows import Rows
        @dataclass(frozen=True, slots=True)
        class OpSpec:
            rows: Rows
    """)
    finding, = tt04_findings(tree, gate.TT04_BAG_RULE)
    assert (finding.path, finding.qualname) == (path, "Rows")


def test_tt04_bag_accepts_records_and_a_single_string_tuple(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/rows.py", """
        from dataclasses import dataclass
        from typing import Literal

        @dataclass(frozen=True, slots=True)
        class Row:
            key: str
            value: float

        @dataclass(frozen=True, slots=True)
        class Rows:
            records: tuple[Row, ...]
            pairs: tuple[tuple[Literal["first", "second"], int], ...]
            matrix: tuple[tuple[int, ...], ...]

        @dataclass(frozen=True, slots=True)
        class Names:
            names: tuple[str, ...]
            def position(self, name: str) -> int:
                return self.names.index(name)
    """)
    assert tt04_findings(tree, gate.TT04_BAG_RULE) == []


def test_tt04_bag_rejects_parallel_tuple_parameters_and_locals(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/prediction/rows.py", """
        def f(keys: tuple[str, ...], values: tuple[int, ...], k: str) -> int:
            return values[keys.index(k)]

        def g(k: str) -> int:
            keys: tuple[str, ...] = ("a", "b")
            values: tuple[int, ...] = (1, 2)
            return values[keys.index(k)]

        def position(keys: tuple[str, ...], k: str) -> int:
            return keys.index(k)
    """)
    assert [item.line for item in tt04_findings(tree, gate.TT04_BAG_RULE)] == [3, 8]


def test_tt04_bag_rejects_assigned_parallel_tuple_indices(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/prediction/rows.py", """
        def lookup(keys: tuple[str, ...], values: tuple[int, ...], key: str) -> int:
            idx = keys.index(key)
            return values[idx]

        def lookup_local(key: str) -> int:
            keys: tuple[str, ...] = ("a", "b")
            values: tuple[int, ...] = (1, 2)
            idx: int = keys.index(key)
            return values[idx]

        def same_tuple(keys: tuple[str, ...], key: str) -> str:
            idx = keys.index(key)
            return keys[idx]
    """)
    findings = tt04_findings(tree, gate.TT04_BAG_RULE)
    assert [(item.line, item.expression) for item in findings] == [
        (4, "parallel tuple lookup: keys"), (10, "parallel tuple lookup: keys"),
    ]


@pytest.mark.parametrize("directory", ["ir", "hub", "hub/lowering", "modeling", "prediction"])
@pytest.mark.parametrize(("module", "function"), [("json", "loads"), ("yaml", "safe_load"), ("ast", "literal_eval")])
def test_tt04_domain_rejects_deserializers(tree: Path, directory: str, module: str, function: str) -> None:
    write(tree, f"{gate.SIM_PATH}/{directory}/deserialize.py", f"""
        import {module}
        import {module} as codec
        from {module} import {function} as decode
        read = decode

        {module}.{function}("[]")
        codec.{function}("[]")
        decode("[]")
        read("[]")

        def unrelated(decode):
            return decode("[]")
    """)
    assert [item.expression for item in tt04_findings(tree, gate.TT04_DOMAIN_RULE)] == [
        f"{module}.{function}('[]')", f"codec.{function}('[]')", "decode('[]')", "read('[]')",
    ]


@pytest.mark.parametrize("filename", [
    "op_semantics.py", "op_domain_contracts.py", "op_audit_contracts_extra.py", "op_semantics_extra.py",
])
def test_tt04_domain_accepts_closed_fields_and_rejects_string_escapes(tree: Path, filename: str) -> None:
    write(tree, f"{CODEC_IR}/{filename}", """
        from typing import Literal, TypeAlias
        from .total_values import Slot as Maybe

        String: TypeAlias = str
        class Contract:
            compute_format: Maybe[String]
            visibility_scope: "str"
            materialization: str
            protocol_kind: Maybe[Literal["ring", "tree"]]
            request_id: Maybe[str]
    """)
    write(tree, f"{gate.SIM_PATH}/catalog/loader.py", """
        import json
        json.loads("[]")
    """)
    assert [item.expression for item in tt04_findings(tree, gate.TT04_DOMAIN_RULE)] == [
        "compute_format: Maybe[String]", "visibility_scope: 'str'", "materialization: str",
    ]


def test_tt04_domain_checks_bare_names_and_string_newtypes_in_op_contracts(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/op_contracts.py", """
        from typing import Literal, NewType
        from .total_values import Slot

        Role = NewType("Role", str)
        class Contract:
            role: Slot[str]
            transport_role: Slot[Role]
            mode: Slot[Literal["ring", "tree"]]
    """)
    assert [item.expression for item in tt04_findings(tree, gate.TT04_DOMAIN_RULE)] == [
        "role: Slot[str]", "transport_role: Slot[Role]",
    ]


@pytest.mark.parametrize("directory", [
    "hub", "prediction", "rewrite", "optimization", "public", "catalog", "stacks", "reconciliation",
    "observations", "compose", "templates", "onboarding", "cli", "sweep", "coverage", "ir",
])
def test_tt04_noninterference_rejects_export_helpers_outside_rendering(tree: Path, directory: str) -> None:
    write(tree, f"{gate.SIM_PATH}/{directory}/consumer.py", """
        from mindie_agent.sim.ir.provenance import export_provenance_pairs as pairs
        import mindie_agent.sim.ir.provenance as evidence

        pairs(prov)
        evidence.export_provenance_records(prov)
    """)
    assert [item.line for item in tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)] == [2, 5, 6]


def test_tt04_noninterference_tracks_opaque_values_across_annotated_attributes_and_aliases(tree: Path) -> None:
    write(tree, f"{CODEC_SCHEMA}/operators.py", """
        from dataclasses import dataclass
        from ..ir.provenance import OpaqueProvenance
        @dataclass(frozen=True, slots=True)
        class Base:
            provenance: OpaqueProvenance
        @dataclass(frozen=True, slots=True)
        class OpSpec(Base):
            pass
    """)
    write(tree, f"{CODEC_IR}/read.py", """
        from typing import TypeAlias
        from .provenance import OpaqueProvenance as Evidence
        from ..schema.operators import OpSpec

        MaybeEvidence: TypeAlias = Evidence | None

        def consume(op: OpSpec, prov: MaybeEvidence, other: Evidence) -> None:
            prov._entries
            len(prov)
            for x in prov:
                pass
            [x for x in prov]
            prov[0]
            prov == other
            "" in prov
            match prov:
                case _:
                    pass
            copy = op.provenance
            copy.entries
            made = Evidence.from_diagnostic("label", "value")
            made.other_attribute
    """)
    findings = tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)
    assert [item.line for item in findings] == [9, 10, 11, 13, 14, 15, 16, 17, 21, 23]


def test_tt04_noninterference_tracks_instances_loops_and_unpacking(tree: Path) -> None:
    path = f"{gate.SIM_PATH}/public/consumer.py"
    write(tree, path, """
        from typing import Optional
        from ..ir.provenance import EMPTY_PROVENANCE as empty, OpaqueProvenance

        class Op:
            def __init__(self, provenance: OpaqueProvenance) -> None:
                self.provenance: OpaqueProvenance = provenance

        def consume(ops: tuple[Op, ...], maybe: Optional[OpaqueProvenance]) -> None:
            for op in ops:
                len(op.provenance)
            evidence, _ = (empty, 0)
            evidence[0]
            maybe == empty
            evidence, _ = empty
            assert empty
    """)
    assert [item.line for item in tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)] == [11, 13, 14, 15, 16]


def test_tt04_noninterference_tracks_inferred_dict_values_and_truth_tests(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/prediction/consumer.py", """
        from ..ir.provenance import OpaqueProvenance

        def consume(prov: OpaqueProvenance) -> None:
            d = {"p": prov, "ordinary": True}
            d["p"]._entries
            d["ordinary"].real
            prov and True
            not prov
            bool(prov)
            if prov:
                pass
            if True and prov:
                pass
            [1 for _ in (1,) if prov]
    """)
    assert [item.line for item in tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)] == [6, 8, 9, 10, 11, 13, 15]


def test_tt04_noninterference_rejects_opaque_match_guards(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/prediction/consumer.py", """
        from ..ir.provenance import OpaqueProvenance

        def consume(prov: OpaqueProvenance, ready: bool) -> None:
            match 0:
                case _ if ready:
                    pass
                case _ if prov:
                    pass
                case _ if ready and prov:
                    pass
                case _:
                    pass
    """)
    assert [item.expression for item in tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)] == [
        "prov", "ready and prov",
    ]


def test_tt04_noninterference_rejects_operator_truth_calls(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/prediction/consumer.py", """
        import operator
        from operator import truth
        from operator import not_ as negate

        from ..ir.provenance import OpaqueProvenance

        def consume(prov: OpaqueProvenance, ready: bool) -> None:
            operator.truth(prov)
            operator.not_(prov)
            truth(prov)
            negate(ready and prov)
            truth(ready)

        def unrelated(truth, prov: OpaqueProvenance) -> None:
            truth(prov)
    """)
    assert [item.expression for item in tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)] == [
        "operator.truth(prov)", "operator.not_(prov)", "truth(prov)", "negate(ready and prov)",
    ]


def test_tt04_noninterference_accepts_write_only_paths_and_read_only_export(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/provenance.py", """
        from dataclasses import dataclass
        @dataclass(frozen=True, slots=True)
        class OpaqueProvenance:
            _entries: tuple[str, ...]

        def export_provenance_records(value: OpaqueProvenance) -> tuple[str, ...]:
            return value._entries
    """)
    write(tree, f"{gate.SIM_PATH}/public/annotate.py", """
        from ..ir.provenance import OpaqueProvenance
        class Op:
            provenance: OpaqueProvenance

        class Text:
            provenance: str

        def annotate(op: Op, more: OpaqueProvenance, text: Text) -> OpaqueProvenance:
            assert len(text.provenance) != 0
            return op.provenance.with_entry("name", "test").merged(more)
    """)
    write(tree, f"{gate.SIM_PATH}/export/renderer.py", """
        from ..ir.provenance import OpaqueProvenance, export_provenance_records
        def render(value: OpaqueProvenance) -> list[str]:
            return list(export_provenance_records(value))
    """)
    assert tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE) == []


def test_tt04_noninterference_rejects_public_entries_on_opaque_provenance(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/provenance.py", """
        class OpaqueProvenance:
            @property
            def entries(self):
                return self._entries
    """)
    finding, = tt04_findings(tree, gate.TT04_NONINTERFERENCE_RULE)
    assert finding.expression == "public OpaqueProvenance.entries"


def test_tt04_findings_are_always_enforced(repo: Path) -> None:
    write(repo, f"{CODEC_SCHEMA}/operators.py", """
        from dataclasses import dataclass
        @dataclass(frozen=True, slots=True)
        class OpSpec:
            data: dict[str, float]
    """)
    # Put two findings in an unlocked file so locked-directory enforcement
    # alone cannot account for the rejection.
    write(repo, SOURCE, """
        from .schema.operators import OperatorFields
        from .ir.provenance import export_provenance_records
    """)
    write(repo, f"{CODEC_IR}/decode.py", "import json\njson.loads('[]')")
    scan = gate.scan_tree(repo)
    baseline = {"schema_version": gate.SCHEMA, "entries": scan.entries(), "locked_dirs": []}
    args = argparse.Namespace(base=None, target=None, verify=False, check_locked_mypy=False, require_mypy=False)
    findings, _ = gate.verify(repo, repo, args, scan, baseline, repo / gate.CONFIG)
    assert {item.rule for item in findings} == gate.TT04_RULES


def test_codec_rejects_inherited_writer_missing_aicpu_transfers(tree: Path) -> None:
    path = f"{CODEC_IR}/leaf_specs.py"
    write(tree, path, """
        from dataclasses import dataclass

        @dataclass
        class CollectiveKernelSpec:
            count: int

            def canonical_fields(self, encode):
                return {"count": encode(self.count)}

        @dataclass
        class AicpuCommKernelSpec(CollectiveKernelSpec):
            transfers: tuple[int, ...]
    """)
    assert codec_findings(tree) == [(path, "canonical_fields_missing:AicpuCommKernelSpec:transfers")]


@pytest.mark.parametrize("import_base", [
    "from .base import Base",
    f"from {gate.SIM}.ir.base import Base",
    "from . import Base",
])
def test_codec_resolves_cross_file_inheritance(tree: Path, import_base: str) -> None:
    write(tree, f"{CODEC_IR}/__init__.py", "from .base import Base\n")
    write(tree, f"{CODEC_IR}/base.py", """
        import dataclasses as dc
        from typing import ClassVar

        @dc.dataclass(frozen=True)
        class Base:
            count: int
            setting: "ClassVar[str]" = "setting"
            init_only: dc.InitVar[int]

            def canonical_fields(self, encode):
                return {"count": encode(self.count)}
    """)
    child_path = f"{CODEC_IR}/child.py"
    child = """
        from dataclasses import dataclass

        class Intermediate(Base):
            pass

        @dataclass
        class Child(Intermediate):
            extra: int
    """
    write(tree, child_path, f"{import_base}\n{dedent(child)}")
    assert codec_findings(tree) == [(child_path, "canonical_fields_missing:Child:extra")]

    override = """
            def canonical_fields(self, encode):
                fields = Base.canonical_fields(self, encode)
                fields["extra"] = encode(self.extra)
                return fields
    """
    write(tree, child_path, f"{import_base}\n{dedent(child)}{indent(dedent(override), '    ')}")
    assert codec_findings(tree) == []


def test_codec_uses_cooperative_mro_for_super(tree: Path) -> None:
    write(tree, f"{CODEC_IR}/diamond.py", """
        from dataclasses import dataclass

        @dataclass
        class Base:
            base: int

            def canonical_fields(self, encode):
                return {"base": encode(self.base)}

        @dataclass
        class Left(Base):
            left: int

            def canonical_fields(self, encode):
                return {**super().canonical_fields(encode), "left": encode(self.left)}

        @dataclass
        class Right(Base):
            right: int

            def canonical_fields(self, encode):
                return {**super().canonical_fields(encode), "right": encode(self.right)}

        @dataclass
        class Child(Left, Right):
            pass
    """)
    assert codec_findings(tree) == []


def test_codec_resolves_cross_directory_fields_and_excludes_protocols(tree: Path) -> None:
    write(tree, f"{CODEC_SCHEMA}/base.py", """
        from dataclasses import dataclass, field
        from typing import Protocol

        @dataclass
        class WriterProtocol(Protocol):
            count: int

            def canonical_fields(self, encode): ...

        @dataclass
        class Base:
            count: int
            label: str = field(default="", compare=False)

            def canonical_fields(self, encode):
                return {"count": encode(self.count)}
    """)
    path = f"{CODEC_IR}/record.py"
    write(tree, path, """
        from dataclasses import dataclass
        from ..schema.base import Base

        @dataclass
        class Record(Base):
            pass
    """)
    assert codec_findings(tree) == [(path, "canonical_fields_missing:Record:label")]


@pytest.mark.parametrize("conditional", ["", '    if self.extra:\n        fields["extra"] = encode(self.extra)\n'])
def test_codec_rejects_missing_and_conditionally_emitted_fields(tree: Path, conditional: str) -> None:
    path = f"{CODEC_IR}/record.py"
    source = dedent("""
        from dataclasses import dataclass

        @dataclass
        class Record:
            count: int
            extra: int

            def canonical_fields(self, encode):
                fields: dict[str, int] = {"count": encode(self.count)}
    """)
    write(tree, path, f"{source}{indent(conditional, '    ')}        return fields\n")
    assert codec_findings(tree) == [(path, "canonical_fields_missing:Record:extra")]


def test_codec_rejects_dynamic_dict_delegation(tree: Path) -> None:
    path = f"{CODEC_IR}/dynamic.py"
    write(tree, path, """
        from dataclasses import dataclass

        @dataclass
        class Record:
            count: int

            def canonical_fields(self, encode):
                fields = {"count": encode(self.count)}
                fields = self.to_dict()
                return fields
    """)
    assert codec_findings(tree) == [(path, "canonical_fields_missing:Record:count")]


@pytest.mark.parametrize("body", [
    'return {"count": encode(self.count if False else 0)}',
    'fields = {"count": encode(self.count)}\n'
    'if self.count:\n    fields["count"] = encode(0)\nreturn fields',
])
def test_codec_rejects_conditional_field_substitution(tree: Path, body: str) -> None:
    path = f"{CODEC_IR}/record.py"
    source = dedent("""
        from dataclasses import dataclass

        @dataclass
        class Record:
            count: int

            def canonical_fields(self, encode):
    """)
    write(tree, path, source + indent(body, "        "))
    assert codec_findings(tree) == [(path, "canonical_fields_unbound_value:Record:count")]


def test_codec_requires_fields_inherited_from_contracts(tree: Path) -> None:
    write(tree, "mindie_agent/contracts/nested/base.py", """
        from dataclasses import dataclass

        @dataclass
        class Base:
            count: int
    """)
    path = f"{CODEC_IR}/record.py"
    write(tree, path, """
        from dataclasses import dataclass
        from mindie_agent.contracts.nested.base import Base

        @dataclass
        class Record(Base):
            extra: int

            def canonical_fields(self, encode):
                return {"extra": encode(self.extra)}
    """)
    assert codec_findings(tree) == [(path, "canonical_fields_missing:Record:count")]


@pytest.mark.parametrize("directory", [CODEC_IR, CODEC_SCHEMA])
def test_codec_rejects_keys_outside_dataclass_fields(tree: Path, directory: str) -> None:
    path = f"{directory}/record.py"
    write(tree, path, """
        from dataclasses import dataclass

        @dataclass
        class Record:
            x: int

            def canonical_fields(self, encode):
                return {"x": encode(self.x), "extra": encode(self.x)}
    """)
    assert codec_findings(tree) == [(path, "canonical_fields_extra:Record:extra")]


@pytest.mark.parametrize("body", [
    'return {"x": encode(0), "other": encode(self.other)}',
    'fields = {"x": encode(self.x), "other": encode(self.other)}\n'
    'fields["x"] = encode(self.other)\nreturn fields',
])
def test_codec_rejects_values_without_their_field_read(tree: Path, body: str) -> None:
    path = f"{CODEC_IR}/record.py"
    source = dedent("""
        from dataclasses import dataclass

        @dataclass
        class Record:
            x: int
            other: int

            def canonical_fields(self, encode):
    """)
    write(tree, path, source + indent(body, "        "))
    assert codec_findings(tree) == [(path, "canonical_fields_unbound_value:Record:x")]


@pytest.mark.parametrize("directory", [CODEC_IR, CODEC_SCHEMA, gate.SIM_PATH])
def test_codec_only_forbids_compare_false_in_ir(tree: Path, directory: str) -> None:
    path = f"{directory}/record.py"
    write(tree, path, """
        from dataclasses import dataclass, field

        @dataclass
        class Record:
            count: int
            _digest_cache: str = field(default="", compare=False)

            def canonical_fields(self, encode):
                return {"count": encode(self.count)}
    """)
    assert codec_findings(tree) == ([(path, "ir_compare_false_forbidden:_digest_cache")] if directory == CODEC_IR else [])


@pytest.mark.parametrize(("version", "slot", "issue"), [
    ("", "$slot", "expected_version=sim.canonical_wire/2"),
    ('CANONICAL_WIRE_VERSION = "sim.canonical_wire/1"', "$slot", "expected_version=sim.canonical_wire/2"),
    ('CANONICAL_WIRE_VERSION = "sim.canonical_wire/2"', "slot", "missing_tags=$slot"),
    ('CANONICAL_WIRE_VERSION = "sim.canonical_wire/2"', "$slot", ""),
    ('CANONICAL_WIRE_VERSION: Literal["sim.canonical_wire/2"] = "sim.canonical_wire/2"', "$slot", ""),
])
def test_codec_locks_wire_v2(tree: Path, version: str, slot: str, issue: str) -> None:
    path = gate.CANONICAL_WIRE_PATH
    write(tree, path, f"""
        from typing import Literal

        {version}

        class _CanonicalEncoder:
            def __call__(self):
                return {{"{slot}": [], "$f64": "00", "$tuple": [], "$type": "Test"}}
    """)
    assert codec_findings(tree) == ([(path, f"canonical_wire:{issue}")] if issue else [])


def test_codec_requires_wire_tags_as_encoder_dict_keys(tree: Path) -> None:
    path = gate.CANONICAL_WIRE_PATH
    write(tree, path, """
        CANONICAL_WIRE_VERSION = "sim.canonical_wire/2"
        DEAD_TAGS = ("$slot", "$f64", "$tuple", "$type")
        OTHER_DICT = {"$slot": False, "$f64": "", "$tuple": [], "$type": ""}

        class _CanonicalEncoder:
            def __call__(self, value):
                return {"value": "$slot"}
    """)
    assert codec_findings(tree) == [(path, "canonical_wire:missing_tags=$f64,$slot,$tuple,$type")]


@pytest.mark.parametrize(("path", "source", "rule"), [
    (SOURCE, "from typing import Any as X\nx: X\n", "TT01"),
    (SOURCE, "import typing as t\nx: t.Any\n", "TT01"),
    (SOURCE, "from typing_extensions import Any\n", "TT01"),
    (SOURCE, "if False:\n    Alias = Any\n", "TT01"),
    (SOURCE, 'class Box:\n    class Inner:\n        item: "list[Any]"\n', "TT01"),
    (SOURCE, "x = 1  # type: Any\n", "TT01"),
    (SOURCE, "def f(x):  # type: (Any) -> Any\n    return x\n", "TT01"),
    (f"{gate.SIM_PATH}/example.pyi", "def f() -> Any: ...\n", "TT01"),
    (SOURCE, "from builtins import object as O\nx: list[O]\n", "TT01_OBJECT_OUTSIDE_BOUNDARY"),
    (SOURCE, "from typing import Optional as O\nx: O[int]\n", "TT02"),
    (SOURCE, "from typing import Union as U\nx: U[str, None]\n", "TT02"),
    (SOURCE, "x: Slot[int] | None = None\n", "TT02"),
    (SOURCE, "x: Slot[int] | None = None\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "def f() -> 'None | Metric[float]': ...\n", "TT02"),
    (SOURCE, "from types import NoneType as N\nx: Override[int] | N\n", "TT02"),
    (SOURCE, "from typing import Annotated, Literal\nx: Annotated[Metric[int], 'units'] | Literal[None]\n", "TT02"),
    (SOURCE, """
        from .ir.total_values import Metric as Evidence
        Result = Evidence[int] | str
        x: list[Result | None]
        """, "TT02"),
    (SOURCE, "clock_mhz: tuple[float, ...] = ()\n", "TT02_UNCONSTRAINED_SLOT"),
    (SOURCE, "Rate = tuple[float, ...]\nclock_mhz: Rate = ()\n", "TT02_UNCONSTRAINED_SLOT"),
    (SOURCE, "getattr(x, 'key')\n", "TT03"),
    (SOURCE, "hasattr(x, 'key')\n", "TT03"),
    (SOURCE, "setattr(x, 'key', 3)\n", "TT03"),
    (SOURCE, "delattr(x, 'key')\n", "TT03"),
    (SOURCE, "import builtins as b\nb.getattr(x, 'key')\n", "TT03"),
    (SOURCE, "from builtins import getattr as read\nfn = read\n", "TT03"),
    (SOURCE, "fn = getattr\n", "TT03"),
    (SOURCE, "from builtins import *\n", "TT03"),
    (SOURCE, "from operator import attrgetter as lookup\nfn = lookup\n", "TT03"),
    (SOURCE, "import inspect as i\ni.getattr_static(x, 'a')\n", "TT03"),
    (SOURCE, "x.__dict__\n", "TT03"),
    (SOURCE, "vars(x)\n", "TT03"),
    (SOURCE, "fn = object.__setattr__\nfn(x, 'field', 1)\n", "TT03"),
    (SOURCE, "object.__getattribute__(x, 'field')\n", "TT03"),
    (SOURCE, "class Box:\n    def __getattr__(self, name: str) -> int: return 0\n", "TT03"),
    (SOURCE, "class Box:\n    def __getattribute__(self, name: str) -> int: return 0\n", "TT03"),
    (SOURCE, "try: raise ValueError\nexcept AttributeError: raise\n", "TT04"),
    (SOURCE, "try: raise ValueError\nexcept (KeyError, AttributeError): raise\n", "TT04"),
    (SOURCE, """
        from builtins import AttributeError as Missing
        failures = (KeyError, Missing)
        try: raise ExceptionGroup("bad", [Missing()])
        except* failures: raise
        """, "TT04"),
    (SOURCE, "def f() -> int:\n    try: return 1\n    except Exception: return 0\n", "TT04"),
    (SOURCE, "D = dict\nD(x).get('k')\n", "TT04"),
    (SOURCE, "x.__dict__.get('k')\n", "TT04"),
    (SOURCE, "op.metadata.get('k')\n", "TT04"),
    (SOURCE, "def f(meta: int) -> int:\n    return meta.get('k')\n", "TT04"),
    (SOURCE, "take(**op.metadata)\n", "TT04"),
    (SOURCE, "dict(op.metadata)\n", "TT04"),
    (SOURCE, "tags = op.metadata\nx = tags.items()\n", "TT04"),
    (SOURCE, "tags = op.metadata\nlookup = tags.get\n", "TT04"),
    (SOURCE, "data = {} | op.metadata\nx = data['k']\n", "TT04"),
    (SOURCE, "metadata: 'dict[str, int]'\n", "TT04"),
    (SOURCE, "from collections.abc import Mapping as M\nmd: M[str, int]\n", "TT04"),
    (SOURCE, "import typing as t\nf = t.cast\n", "TT05"),
    (SOURCE, "from typing import cast as convert\nx = convert(int, 0)\n", "TT05"),
    (SOURCE, "value = 1  # type: ignore\n", "TT05"),
    (SOURCE, "value = 1  # type: ignore[arg-type]\n", "TT05"),
    (SOURCE, "# mypy: ignore-errors\n", "TT05"),
    (SOURCE, "# mypy: disable-error-code=attr-defined\n", "TT05"),
    (SOURCE, "x: int | Slot[int]\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "slot.value_or(None)\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "lookup.value_or(default=None)\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "def f(x: 'Slot[T] | T') -> Slot[T]: ...\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, """
        import typing as t
        from .ir.total_values import Slot as Value
        Bound = Value[DFlashScorer] | Value[int]
        x: t.Union[Bound, JsonObject]
        """, "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "isinstance(x, Slot)\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, """
        from builtins import issubclass as check
        from .ir.total_values import Slot as OptionalValue
        types = (int, OptionalValue)
        check(cls, types)
        """, "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "class LegacySlotView: pass\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "def legacy_slot(x): return x\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "view = wire.legacy_slot_value\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "from .schema.json_wire import legacy_slot as convert\n", "TT05_DUAL_SLOT_COMPAT"),
    (f"{gate.SIM_PATH}/schema/json_wire.py", "x: Slot[T] | T\n", "TT05_DUAL_SLOT_COMPAT"),
    (SOURCE, "from typing import no_type_check as skip\n@skip\ndef f() -> int: return 2\n", "TT05"),
    (SOURCE, "e = eval\ne('field')\nexec('x')\nglobals()['x']\n", "TT05"),
    (f"{gate.SIM_PATH}/example.pyi", "value: int\n", "TT05"),
    (SOURCE, """
        from typing import Union as U
        class A:
            value: int
        class B:
            value: int
        Choice = U[A, B]
        def read(obj: Choice) -> int:
            if isinstance(obj, A):
                return obj.value
            return obj.value
        """, "TT05_SHADOW_UNION_DISPATCH"),
    (SOURCE, """
        class A:
            value: int
        class B:
            value: int
        def read(obj: 'A | B') -> int:
            match obj:
                case A(value=x): return x
                case B(value=x): return x
        """, "TT05_SHADOW_UNION_DISPATCH"),
    (SOURCE, "def value_or_zero() -> int: return 0\n", "TT06"),
    (SOURCE, "def f() -> int:\n    if missing: return present(0.0)\n    return present(1)\n", "TT06"),
    (SOURCE, "if clock is not None: pass\nelse: result = Metric('present', (-1,))\n", "TT06"),
    (SOURCE, "try: measure()\nexcept KeyError: result = present('')\n", "TT06"),
    (SOURCE, "try: result = measure()\nexcept KeyError: result = 0.0\nmetric = present(result)\n", "TT06"),
    (SOURCE, "result = present(0 if missing else measured)\n", "TT06"),
    (SOURCE, "getattr(x, 'lat', 0.0)\n", "TT06"),
    (SOURCE, "metric = fields.get('clock_mhz', 0)\n", "TT06"),
    (SOURCE, "ratio = ratio or 0.0\n", "TT06"),
    (f"{gate.SIM_PATH}/ir/x.py", "from .. import schema\n", "TT07"),
    (f"{gate.SIM_PATH}/ir/x.py", "from ..prediction import engine as en\n", "TT07"),
    (f"{gate.SIM_PATH}/export/x.py", "from ..prediction.runtime import Engine as E\n", "TT07"),
    (f"{gate.SIM_PATH}/export/x.py", "from ..hub import lowering\n", "TT07"),
    (f"{gate.SIM_PATH}/export/x.py", "from ..solve import solve_dual\n", "TT07"),
    (SOURCE, "from .. import profiler\n", "TT07"),
    (SOURCE, "import mindie_agent.profiler.api as p\n", "TT07"),
    (SOURCE, "class _PortWork: pass\n", "TT07"),
    (SOURCE, "class _FabricWork: pass\nclass RecurrentStateTransfer: pass\n", "TT07"),
    (SOURCE, "class ParallelTopology: pass\nclass ResolvedHardwareEnv: pass\n", "TT07"),
    (SOURCE, "from .ir.leaf_program import FabricPortWork as P\nclass Custom(P): pass\n", "TT07"),
])
def test_rejects_escape_hatches(tree: Path, path: str, source: str, rule: str) -> None:
    write(tree, path, source)
    assert rule in scan_rules(tree)


@pytest.mark.parametrize(("path", "source"), [
    (SOURCE, "from typing import TypeAlias\nCount: TypeAlias = None | int\n"),
    (SOURCE, "x = 1  # type: int | None\n"),
    (SOURCE, 'x: "dict[str, str | int | None]"\n'),
    (SOURCE, "x: list[Metric[int]] | None\n"),
    (SOURCE, "def f(*xs: 'int | None', **ys: 'None | str') -> None: ...\n"),
    (SOURCE, """
        from dataclasses import dataclass, field
        @dataclass(frozen=True, slots=True)
        class Options:
            count: int | None = None
            label: str | None = field(default=None)
        def f(x: int | None = None, /, *, y: str | None = None) -> int | None:
            return x if y is None else len(y)
        """),
    (SOURCE, "x: Slot[int] | Slot[float]\n"),
    (SOURCE, "from typing import Union\nx: Union[Slot[int], Slot[float]]\n"),
    (SOURCE, "slot.value_or(0)\nlookup.value_or(default='fallback')\n"),
    (f"{gate.SIM_PATH}/schema/json_wire.py", "isinstance(x, Slot)\n"),
    (gate.CANONICAL_WIRE_PATH, """
        CANONICAL_WIRE_VERSION = "sim.canonical_wire/2"

        class _CanonicalEncoder:
            def __call__(self):
                issubclass(cls, Slot)
                return {"$slot": [], "$f64": "00", "$tuple": [], "$type": "Test"}
        """),
    (f"{gate.SIM_PATH}/schema/json_wire.py", """
        from builtins import object as O
        def decode(raw: O) -> None:
            if raw is None: return
        """),
    (SOURCE, """
        from dataclasses import dataclass
        from typing import Annotated, Literal
        @dataclass(frozen=True, slots=True)
        class Options:
            ranks: tuple[int, ...] = ()
            matches: tuple[str, ...] = ()
            enabled: bool = False
        def f(*, rows: tuple[int, ...] = ()) -> None:
            measured: Annotated[float, "Any"] = 0.0
            label: Literal["None"] = "None"
            output = present(measured)
        """),
    (SOURCE, """
        fields: dict[str, int] = {"queue_index": 0}
        index = fields.get("queue_index", 0)
        evidence = present(0.0)
        initial_clock = Metric("present", (0,))
        explicit = Override((False,))
        error = present(-1.0)
        """),
    (SOURCE, """
        def cast(x: int) -> int:
            return x
        def f(getattr: int) -> str:
            try:
                return str(cast(getattr))
            except KeyError:
                raise ValueError("missing input")
        description = "# type: ignore[arg-type]"
        note = "# mypy: ignore-errors"
        """),
    (SOURCE, """
        class A:
            cost: int
        class B:
            duration: int
        def cost_or_duration(obj: A | B) -> int:
            if isinstance(obj, A):
                return obj.cost
            return obj.duration
        """),
    (f"{gate.SIM_PATH}/ir/leaf_program.py", """
        from dataclasses import dataclass
        @dataclass(frozen=True, slots=True)
        class FabricPortWork:
            explicit_bytes_per_ms: tuple[float, ...] = ()
        """),
    (f"{gate.SIM_PATH}/export/report.py", "from ..schema.report import Report\n"),
    (f"{gate.SIM_PATH}/unique.pyi", "value: int\n"),
])
def test_accepts_total_typed_patterns(tree: Path, path: str, source: str) -> None:
    write(tree, path, source)
    assert scan_rules(tree) == set()


def test_reexports_dead_code_and_type_comments(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/reexport.py", """
        from typing_extensions import Any as T
        from builtins import getattr as lookup
        Endpoint = T
        """)
    write(tree, SOURCE, """
        from typing import TYPE_CHECKING
        from .reexport import Endpoint as Alias, lookup as read
        if TYPE_CHECKING:
            type_alias = Alias
        if False:
            def f(x):  # type: (Alias) -> None
                return read(x, 'field')
        """)
    findings = gate.scan_tree(tree).findings
    assert any(f.path == SOURCE and f.rule == "TT01" and f.qualname == "f" for f in findings)
    assert any(f.path == SOURCE and f.rule == "TT03" and f.qualname == "f" for f in findings)


def test_resolves_total_wrappers_and_nullable_aliases_at_use_site(tree: Path) -> None:
    write(tree, f"{gate.SIM_PATH}/ir/total_values.py", """
        from typing import TypeAlias, TypeVar
        from types import NoneType

        class Slot: ...
        class Metric: ...
        T = TypeVar("T")
        ScalarMetric: TypeAlias = Metric[float]
        Maybe: TypeAlias = T | None
        NullableInt: TypeAlias = int | NoneType
        """)
    write(tree, f"{gate.SIM_PATH}/reexport.py", """
        from .ir.total_values import ScalarMetric as Scalar, Maybe as Nullable
        """)
    write(tree, SOURCE, """
        from typing import Annotated, Literal, TypeAlias, TypeVar
        from .ir.total_values import Maybe, NullableInt, ScalarMetric, Slot, T as ImportedType
        from .reexport import Nullable, Scalar

        T = TypeVar("T")
        U = TypeVar("U")
        S = Slot[T]
        M: TypeAlias = T | None
        ImportedMaybe: TypeAlias = ImportedType | None
        AliasOfT = T
        RepeatedType: TypeAlias = tuple[T, AliasOfT | None]
        Pair: TypeAlias = tuple[T, U | None]
        local: S[int] | None = None
        concrete: ScalarMetric | None = None
        reexported: Scalar | None = None
        generic: M[Slot[int]] = None
        imported_generic: Maybe[Slot[int]] = None
        reexported_generic: Nullable[Slot[int]] = None
        imported_typevar: ImportedMaybe[Slot[int]] = None
        repeated_typevar: RepeatedType[Slot[int]]
        multi_parameter: Pair[int, Slot[int]]
        forward: 'S[NullableInt]'
        plain: int | None = None
        plain_alias: M[int] = None
        second_only: Pair[Slot[int], int]
        total: S[Annotated[Literal["None"], None]]
        """)
    findings = {(item.qualname, item.rule) for item in gate.scan_tree(tree).findings if item.path == SOURCE}
    assert findings == {
        (name, "TT02") for name in (
            "local", "concrete", "reexported", "generic", "imported_generic",
            "reexported_generic", "imported_typevar", "repeated_typevar", "multi_parameter", "forward",
        )
    } | {
        (name, gate.DUAL_SLOT_RULE) for name in (
            "local", "generic", "imported_generic", "reexported_generic",
            "imported_typevar", "repeated_typevar", "multi_parameter",
        )
    }


@pytest.mark.parametrize("annotation", [
    "Slot[int | None]",
    "Metric[float | None]",
    "Override[int | None]",
    "Slot[tuple[Annotated[int | NoneType, 'unit'], str]]",
    "Metric[Literal[None]]",
])
def test_rejects_nullable_wrapper_payloads(tree: Path, annotation: str) -> None:
    write(tree, SOURCE, f"from typing import Annotated, Literal\nfrom types import NoneType\nx: {annotation}\n")
    assert scan_rules(tree) == {"TT02"}


def test_stable_ids_ignore_line_and_whitespace_changes(tree: Path) -> None:
    path = write(tree, SOURCE, "def f() -> None:\n    getattr(x, 'id')\n    getattr(x, 'id')\n")
    first = gate.scan_tree(tree).findings
    path.write_text("\n\ndef f() -> None:\n    getattr( x ,  'id' )\n\n    getattr(x, 'id')\n", encoding="utf-8")
    second = gate.scan_tree(tree).findings
    assert len(first) == len(second) == 2
    assert first[0].stable_id != first[1].stable_id
    assert [item.stable_id for item in first] == [item.stable_id for item in second]
    assert [item.line for item in first] != [item.line for item in second]


def report(root: Path, capsys: pytest.CaptureFixture, *options: str) -> tuple[int, dict]:
    code = gate.main(["--repo", str(root), "--json", *options])
    return code, json.loads(capsys.readouterr().out)


def generate(repo: Path, capsys: pytest.CaptureFixture) -> Path:
    path = repo / gate.BASELINE
    code, output = report(repo, capsys, "--generate-baseline", str(path))
    assert code == 0, output
    return path


def set_locks(path: Path, *locks: str) -> None:
    data = json.loads(path.read_bytes())
    data["locked_dirs"] = sorted(set(locks) | set(gate.LOCKED_TOTAL_TYPED_DIRS))
    path.write_text(json.dumps(data), encoding="utf-8")


def legacy_baseline(scan: gate.Scan, commit: str, locks: list[str], config: Path) -> dict:
    data = gate.baseline_data(scan, commit, locks, config)
    del data["w0_grandfathered_paths"], data["source_inventory"]
    data.update(schema_version=gate.SCHEMA, entries=scan.entries(),
                source_inventory_sha256=gate.source_inventory_digest(scan.files))
    return data


@pytest.fixture
def v2_baseline(tree: Path) -> dict:
    return gate.baseline_data(gate.scan_tree(tree), gate.W0_COMMIT, [gate.SIM_PATH], tree / gate.CONFIG)


def test_load_sparse_baseline_without_debt(v2_baseline: dict) -> None:
    loaded = gate.load_baseline(json.dumps(v2_baseline).encode())
    assert loaded == v2_baseline
    assert loaded["schema_version"] == gate.SCHEMA_V2
    assert loaded["locked_dirs"] == [gate.SIM_PATH]
    assert loaded["entries"] == {}
    assert loaded["source_inventory"] == [f"{gate.SIM_PATH}/__init__.py", SOURCE]


def test_embedded_w0_paths_match_git_inventory() -> None:
    pinned = gate._pinned_w0_paths()
    assert len(pinned) == 824
    assert pinned == set(gate.git_inventory(ROOT, gate.W0_COMMIT))


def test_sparse_baseline_requires_w0_grandfathered_paths(v2_baseline: dict) -> None:
    del v2_baseline["w0_grandfathered_paths"]
    with pytest.raises(ValueError, match="w0_grandfathered_paths"):
        gate.load_baseline(json.dumps(v2_baseline).encode())


@pytest.mark.parametrize(("field", "value", "error"), [
    ("source_inventory", [SOURCE, f"{gate.SIM_PATH}/__init__.py"], "source_inventory"),
    ("source_inventory", [SOURCE, SOURCE], "source_inventory"),
    ("source_inventory", [f"{gate.SIM_PATH}/../outside.py", SOURCE], "source_inventory"),
    ("source_inventory", [SOURCE], "files_scanned"),
    ("source_inventory_sha256", "0" * 64, "source_inventory_sha256"),
    ("w0_grandfathered_paths", ["mindie_agent/outside.py"], "w0_grandfathered_paths"),
    ("w0_grandfathered_paths", [SOURCE, SOURCE], "w0_grandfathered_paths"),
    ("entries", {SOURCE: {}}, "sparse baseline entry"),
])
def test_reject_malformed_sparse_baseline(v2_baseline: dict, field: str, value: object, error: str) -> None:
    v2_baseline[field] = value
    with pytest.raises(ValueError, match=error):
        gate.load_baseline(json.dumps(v2_baseline).encode())


@pytest.mark.parametrize("schema", gate.SUPPORTED_SCHEMAS)
@pytest.mark.parametrize("full_git", [False, True], ids=["source-archive", "full-git-history"])
def test_baseline_uses_w0_paths_for_line_limit(
    locked_tree: Path, capsys: pytest.CaptureFixture, schema: str, *, full_git: bool,
) -> None:
    assert not (locked_tree / ".git").exists()
    git_args = ("--git-repo", str(ROOT)) if full_git else ()
    limit = gate.MAX_NEW_FILE_LOC
    write(locked_tree, W0_SOURCE, "# Grandfathered path\n" * (limit + 1))
    write(locked_tree, POST_W0_SOURCE, "# Post-W0 path\n" * limit)
    scan = gate.scan_tree(locked_tree, git_root=ROOT if full_git else None)
    publisher = legacy_baseline if schema == gate.SCHEMA else gate.baseline_data
    baseline = publisher(scan, gate.W0_COMMIT, [gate.SIM_PATH], locked_tree / gate.CONFIG)
    inventory = baseline["entries"] if schema == gate.SCHEMA else baseline["source_inventory"]
    assert POST_W0_SOURCE in inventory
    write(locked_tree, gate.BASELINE, json.dumps(baseline))
    assert report(locked_tree, capsys, *git_args)[0] == 0

    write(locked_tree, POST_W0_SOURCE, "# Post-W0 path\n" * (limit + 1))
    code, result = report(locked_tree, capsys, *git_args)
    assert code == 1
    assert not result["errors"]
    assert [(item["path"], item["rule"]) for item in result["findings"]] == [
        (POST_W0_SOURCE, gate.MAX_NEW_FILE_LOC_RULE),
    ]


@pytest.mark.parametrize("original_schema", gate.SUPPORTED_SCHEMAS)
def test_protected_sparse_baseline_without_debt(
    repo: Path, original_schema: str, capsys: pytest.CaptureFixture,
) -> None:
    write(repo, POST_W0_SOURCE, "# Post-W0 path\n")
    scan = gate.scan_tree(repo)
    commit = gate.git_commit(repo, "HEAD")
    config = repo / gate.CONFIG
    publisher = legacy_baseline if original_schema == gate.SCHEMA else gate.baseline_data
    original = publisher(scan, commit, [W0_SOURCE, POST_W0_SOURCE], config)
    write(repo, gate.BASELINE, json.dumps(original))
    protected = snapshot(repo)

    sparse = gate.load_baseline(generate(repo, capsys).read_bytes())
    assert sparse["entries"] == {}
    assert sparse["locked_dirs"] == [gate.SIM_PATH]

    assert gate.protected_checks(repo, repo, protected, None, sparse, scan) == []
    stale = {**sparse, "total_loc": sparse["total_loc"] + 1}
    assert gate.protected_checks(repo, repo, protected, None, stale, scan) == [
        "edited baseline total_loc must match the current scan",
    ]
    forged = {**sparse, "w0_grandfathered_paths": sorted([*sparse["w0_grandfathered_paths"], POST_W0_SOURCE])}
    error = "baseline w0_grandfathered_paths must match pinned W0 inventory"
    assert gate.protected_checks(repo, repo, protected, None, forged, scan) == [error]
    with pytest.raises(ValueError, match=error):
        gate.load_baseline(json.dumps(forged).encode())


def test_protected_sparse_baseline_cannot_downgrade(repo: Path) -> None:
    scan = gate.scan_tree(repo)
    commit = gate.git_commit(repo, "HEAD")
    config = repo / gate.CONFIG
    locks = [gate.SIM_PATH]
    write(repo, gate.BASELINE, json.dumps(gate.baseline_data(scan, commit, locks, config)))
    protected = snapshot(repo)
    legacy = legacy_baseline(scan, commit, locks, config)
    assert gate.protected_checks(repo, repo, protected, None, legacy, scan) == [
        "baseline schema_version cannot downgrade from /2 to /1",
    ]


def test_sparse_baseline_rejects_stale_source_inventory(locked_tree: Path, capsys: pytest.CaptureFixture) -> None:
    scan = gate.scan_tree(locked_tree)
    baseline = gate.baseline_data(scan, gate.W0_COMMIT, [gate.SIM_PATH], locked_tree / gate.CONFIG)
    write(locked_tree, gate.BASELINE, json.dumps(baseline))
    assert report(locked_tree, capsys)[0] == 0

    write(locked_tree, POST_W0_SOURCE, "# Clean source added after the baseline was published\n")
    code, result = report(locked_tree, capsys)
    assert code == 1
    assert result["findings"] == []
    assert result["errors"] == [
        "baseline source_inventory must match the current scan",
        "baseline source_inventory_sha256 must match the current scan",
    ]


def test_codec_cannot_use_baseline_debt(repo: Path) -> None:
    write(repo, gate.CANONICAL_WIRE_PATH, "")
    scan = gate.scan_tree(repo)
    finding, = scan.findings
    baseline = {
        "schema_version": gate.SCHEMA,
        "entries": {gate.CANONICAL_WIRE_PATH: {gate.CODEC_BIJECTION_RULE: [finding.stable_id]}},
        "locked_dirs": [],
    }
    args = argparse.Namespace(
        base=None, target=None, verify=False, check_locked_mypy=False, require_mypy=False,
    )
    findings, _errors = gate.verify(repo, repo, args, scan, baseline, repo / gate.CONFIG)
    assert [(item.path, item.rule) for item in findings] == [
        (gate.CANONICAL_WIRE_PATH, gate.CODEC_BIJECTION_RULE),
    ]


@pytest.fixture
def partial_lock() -> list[str]:
    return [f"{gate.SIM_PATH}/prediction"]


def test_ratchet_does_not_trade_violations(repo: Path, partial_lock: list[str]) -> None:
    write(repo, SOURCE, "first = getattr(x, 'old')\nsecond = getattr(x, 'second')\n")
    baseline = gate.baseline_data(gate.scan_tree(repo), gate.git_commit(repo, "HEAD"), partial_lock, repo / gate.CONFIG)
    write(repo, SOURCE, "second = getattr(x, 'second')\n")
    assert gate.uncovered_findings(gate.scan_tree(repo), baseline) == []
    write(repo, SOURCE, "first = getattr(x, 'new')\nsecond = getattr(x, 'second')\n")
    assert [f.qualname for f in gate.uncovered_findings(gate.scan_tree(repo), baseline)] == ["first"]


def test_new_file_and_duplicate_occurrence_fail(repo: Path, partial_lock: list[str]) -> None:
    write(repo, SOURCE, "def read() -> None:\n    getattr(x, 'key')\n")
    baseline = gate.baseline_data(gate.scan_tree(repo), gate.git_commit(repo, "HEAD"), partial_lock, repo / gate.CONFIG)
    write(repo, SOURCE, "def read() -> None:\n    getattr(x, 'key')\n    getattr(x, 'key')\n")
    new_path = f"{gate.SIM_PATH}/new.py"
    write(repo, new_path, "field = getattr(x, 'key')\n")
    findings = gate.uncovered_findings(gate.scan_tree(repo), baseline)
    assert {f.path for f in findings} == {SOURCE, new_path}
    assert len(findings) == 2


def test_new_python_file_line_limit(repo: Path, capsys: pytest.CaptureFixture) -> None:
    limit = gate.MAX_NEW_FILE_LOC
    write(repo, f"{gate.SIM_PATH}/ir/__init__.py", "# Existing path\n" * (limit + 1))
    write(repo, f"{gate.SIM_PATH}/at_limit.py", "# Exactly the limit\n" * limit)
    write(repo, f"{gate.SIM_PATH}/type_stub.pyi", "# Stub\n" * (limit + 1))
    oversized = f"{gate.SIM_PATH}/oversized.py"
    write(repo, oversized, "# New path\n" * (limit + 1))
    git_options = ("--git-repo", str(ROOT))
    code, generated = report(repo, capsys, *git_options, "--generate-baseline", str(repo / gate.BASELINE))
    assert code == 0
    assert generated["summary"]["TT08"] == 1

    code, result = report(repo, capsys, *git_options, "--verify")
    assert code == 1
    assert not result["errors"]
    assert result["summary"]["TT08"] == 1
    assert [(item["path"], item["rule"], item["line"]) for item in result["findings"]] == [
        (oversized, "TT08_MAX_NEW_FILE_LOC", 1),
    ]


def test_scan_without_w0_git_tree(tree: Path) -> None:
    write(tree, SOURCE, "# Source archive\n" * gate.MAX_NEW_FILE_LOC + "value = getattr(x, 'key')\n")
    assert scan_rules(tree) == {"TT03", gate.MAX_NEW_FILE_LOC_RULE}


def test_shallow_clone_checks_new_file_line_limit(repo: Path, capsys: pytest.CaptureFixture) -> None:
    write(repo, W0_SOURCE, "# Grandfathered path\n")
    write(repo, POST_W0_SOURCE, "# Post-W0 path\n")
    generate(repo, capsys)
    snapshot(repo)
    clone = repo.parent / "shallow"
    gate.git(repo, "clone", "--quiet", "--depth=1", repo.as_uri(), str(clone))
    assert gate.git(clone, "rev-parse", "--is-shallow-repository").strip() == b"true"
    repo = clone
    over = gate.MAX_NEW_FILE_LOC + 1
    write(repo, W0_SOURCE, "# Grandfathered path\n" * over)
    write(repo, POST_W0_SOURCE, "# Post-W0 path\n" * over)
    code, result = report(repo, capsys, "--verify")
    assert code == 1
    assert not result["errors"]
    assert [(item["path"], item["rule"]) for item in result["findings"]] == [
        (POST_W0_SOURCE, gate.MAX_NEW_FILE_LOC_RULE),
    ]


def test_locked_path_cannot_use_baseline_debt(
    repo: Path, capsys: pytest.CaptureFixture, partial_lock: list[str],
) -> None:
    write(repo, SOURCE, "field = getattr(x, 'key')\n")
    baseline = gate.load_baseline(generate(repo, capsys).read_bytes())
    scan = gate.scan_tree(repo)
    assert gate.uncovered_findings(scan, {**baseline, "locked_dirs": partial_lock}) == []
    assert baseline["locked_dirs"] == [gate.SIM_PATH]
    code, result = report(repo, capsys, "--base", snapshot(repo))
    assert code == 1
    assert [item["rule"] for item in result["findings"]] == ["TT03"]


def test_modified_baseline_cannot_restore_or_admit_debt(repo: Path, capsys: pytest.CaptureFixture) -> None:
    write(repo, SOURCE, "first = getattr(x, 'old')\n")
    generate(repo, capsys)
    protected = snapshot(repo)
    write(repo, SOURCE, "first = getattr(x, 'different')\n")
    new_file = f"{gate.SIM_PATH}/new.py"
    write(repo, new_file, "value = getattr(x, 'new')\n")
    generate(repo, capsys)
    code, result = report(repo, capsys, "--verify", "--base", protected)
    assert code == 1
    assert len(result["errors"]) == 2
    assert all(error.startswith("baseline increased:") for error in result["errors"])


def test_protected_lock_cannot_shrink(repo: Path, capsys: pytest.CaptureFixture) -> None:
    baseline = generate(repo, capsys)
    protected = snapshot(repo)
    data = gate.load_baseline(baseline.read_bytes())
    baseline.write_text(json.dumps({**data, "locked_dirs": [SOURCE]}), encoding="utf-8")
    code, result = report(repo, capsys, "--base", protected)
    assert code == 1
    assert result["errors"] == [f"required locked path missing: {gate.SIM_PATH}", f"locked_dirs shrank: {gate.SIM_PATH}"]


@pytest.mark.parametrize("staged", [False, True])
def test_rename_inherits_protected_directory_lock(
    repo: Path, capsys: pytest.CaptureFixture, *, staged: bool,
) -> None:
    path = f"{gate.SIM_PATH}/locked"
    old = write(repo, f"{path}/sample.py", "def count() -> int: return 1\n")
    write(repo, f"{path}/keep.py", "def count() -> int: return 2\n")
    generate(repo, capsys)
    protected = snapshot(repo)
    dest = old.rename(repo / "mindie_agent/sample.py")
    if staged:
        gate.git(repo, "add", "--all")
    generate(repo, capsys)
    code, result = report(repo, capsys, "--base", protected)
    assert code == 1
    assert result["errors"] == [
        f"locked rename must keep destination locked: {old.relative_to(repo)} -> {dest.relative_to(repo)}",
    ]


def test_locked_strict_mypy_checks_untyped_and_clean_code(repo: Path, capsys: pytest.CaptureFixture) -> None:
    assert gate.mypy_command(), "mypy must be installed in the CI environment"
    lock = f"{gate.SIM_PATH}/locked"
    path = f"{lock}/typed.py"
    write(repo, path, """
        def count(rows: tuple[int, ...] | None = None) -> int:
            return len(rows) if rows is not None else 0
        """)
    baseline = generate(repo, capsys)
    set_locks(baseline, lock)
    assert report(repo, capsys, "--verify", "--check-locked-mypy")[0] == 0
    write(repo, path, "def count(rows): return len(rows)\n")
    code, result = report(repo, capsys, "--verify", "--require-mypy")
    assert code == 1
    assert any("[no-untyped-def]" in err for err in result["errors"])
    write(repo, path, "from typing import Any\ndef read(value: Any) -> int: return int(value)\n")
    code, result = report(repo, capsys, "--verify")
    assert code == 1
    assert any(finding["rule"] == "TT01" for finding in result["findings"])
    assert any("[explicit-any]" in err for err in result["errors"])


def test_missing_mypy_fails_closed_for_locks(
    repo: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = generate(repo, capsys)
    set_locks(baseline, SOURCE)
    monkeypatch.setenv("PATH", "")
    code, out, err = gate.managed(
        ROOT, sys.executable, "-I", "-S", str(ROOT / "scripts/ci/check_sim_total_typing.py"),
        "--repo", str(repo), "--verify", "--json",
    )
    result = json.loads(out or err)
    assert code == 1
    assert "mypy is required" in result["errors"][0]


def test_config_cannot_hide_imports_or_override_locked_scope(repo: Path, capsys: pytest.CaptureFixture) -> None:
    generate(repo, capsys)
    config = repo / gate.CONFIG
    config.write_text(config.read_text(encoding="utf-8") + "\n[mypy-mindie_agent.sim.*]\nignore_errors = True\n",
                      encoding="utf-8")
    code, result = report(repo, capsys, "--verify")
    assert code == 1
    assert "required strict settings" in result["errors"][0]


def test_generation_fails_closed_on_syntax_error(repo: Path, capsys: pytest.CaptureFixture) -> None:
    baseline = generate(repo, capsys)
    old = baseline.read_bytes()
    write(repo, SOURCE, "def broken(\n")
    code, result = report(repo, capsys, "--generate-baseline", str(baseline))
    assert code == 1
    assert "was never closed" in result["errors"][0]
    assert baseline.read_bytes() == old


@pytest.mark.parametrize(("changed", "full", "runs"), [
    ([], False, False),
    ([], True, True),
    ([SOURCE], False, True),
    ([gate.BASELINE], False, True),
    ([gate.CONFIG], False, True),
    (["scripts/ci/check_sim_total_typing.py"], False, True),
])
def test_pre_gate_trigger(
    repo: Path, capsys: pytest.CaptureFixture, changed: list[str], full: bool, runs: bool,
) -> None:
    generate(repo, capsys)
    base = snapshot(repo)
    install_checker(repo)
    result = pre_gate_check._check_sim_total_typing(repo, repo, changed, base, None, full_scan=full)
    if runs:
        assert result.status == "PASS"
        files = sum(1 for _ in (repo / gate.SIM_PATH).rglob("*.py"))
        assert f"({files} files," in result.summary
    else:
        assert result.status == "SKIP"


def install_checker(repo: Path) -> Path:
    name = Path("scripts/ci/check_sim_total_typing.py")
    path = repo / name
    shutil.copyfile(ROOT / name, path)
    shutil.copytree(ROOT / "mindie_agent/core", repo / "mindie_agent/core", ignore=shutil.ignore_patterns("__pycache__"))
    return path


def test_pre_gate_runs_protected_checker_for_gate_changes(repo: Path, capsys: pytest.CaptureFixture) -> None:
    generate(repo, capsys)
    checker = install_checker(repo)
    protected = snapshot(repo)
    original = checker.read_text(encoding="utf-8")
    checker.write_text(original.replace('if refs & _REFLECTION_REFS:', 'if refs & (_REFLECTION_REFS - {"builtins.hasattr"}):'),
                       encoding="utf-8")
    write(repo, SOURCE, "x = hasattr(1, 'numerator')\n")
    candidate = snapshot(repo)
    current = pre_gate_check._run_subprocess_gate(
        "sim_total_typing", str(checker), ["--repo", str(repo), "--verify"], root=repo,
    )
    assert current.status == "PASS", current.details
    result = pre_gate_check._check_sim_total_typing(
        repo, repo, [checker.relative_to(repo).as_posix(), SOURCE], protected, candidate, full_scan=False,
    )
    assert result.status == "FAIL"
    assert any(f"[TT03] {SOURCE}" in detail for detail in result.details)


def run_live_gate(*args: str, expected_exit: int | None = 0) -> dict:
    from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

    # The gate's internal runner bounds individual git/mypy calls at 120 s.
    # This outer process also scans the full tree before it starts mypy.
    result = run_owned(ProcessSpec(
        (sys.executable, str(ROOT / "scripts/ci/check_sim_total_typing.py"), "--repo", str(ROOT), "--json", *args),
        cwd=ROOT, deadline=Deadline.from_timeout(360),
    ))
    assert not result.timed_out and not result.cancelled
    assert not result.stdout_truncated and not result.stderr_truncated
    code, out, err = result.exit_code, result.stdout, result.stderr
    assert code in (0, 1) and (expected_exit is None or code == expected_exit), (out.decode(), err.decode())
    result = json.loads(out)
    assert result["status"] == ("PASS" if code == 0 else "FAIL")
    return result


# A complete 495k-line semantic scan takes about 185 s on the ARM CPU runner.
@pytest.mark.case_timeout(720)
def test_live_repo_baseline() -> None:
    # Slice 5r0-s3 adds the gate while 5r0-s1 repairs the pinned IR and schema.
    diff, _, _ = gate.managed(ROOT, "git", "diff", "--quiet", "05b138f48c5ffdb6109fe5fac57dbe6efae8a194", "--",
                             *gate.CODEC_BIJECTION_PATHS)
    if diff == 0:
        result = run_live_gate("--verify", expected_exit=1)
        expected = {
            ("<module>", "canonical_wire:expected_version=sim.canonical_wire/2:missing_tags=$f64,$slot,$tuple"),
            *((name, f"canonical_fields_missing:{name}:{fields}") for name, fields in (
                ("AbiEntryRecord", "graph_motif"),
                ("DieMicroarchSpec", "service_mode_roles"),
                ("FabricPortBinding", "port,port_rate"),
                ("LogicalModelGraph", "lowering_binding_sha256"),
                ("PhysicalKernelPlan", "capture_segments,sealed_leaf_programs,sealed_region_programs"),
                ("RequestView", "draft_acceptance_resolved,prefix_identity"),
                ("RoutingRealizationContract", "uniform_source_assignments"),
            )),
            *((name, "ir_compare_false_forbidden:_digest_cache") for name in (
                "EvaluatedOriginReceipt", "FeatureExecutionReceipt", "LeafExecutionProgram", "LogicalModelGraph",
                "PhysicalKernelOp", "PhysicalKernelPlan", "ResidentMemoryLedger", "ResolvedFeaturePlan",
                "ResolvedHardwareEnv",
            )),
        }
        assert result["status"] == "FAIL"
        assert not result["errors"]
        legacy = [item for item in result["findings"] if item["rule"] not in gate.TT04_RULES]
        assert len(legacy) == len(expected)
        assert {item["rule"] for item in legacy} == {gate.CODEC_BIJECTION_RULE}
        assert {(item["qualname"], item["expression"]) for item in legacy} == expected
        return

    # Audit the live snapshot even while its source debt is being repaired in
    # a separate worktree. The synthetic tests above exercise strict mypy.
    result = run_live_gate(expected_exit=None)
    assert not result["errors"]
    assert result["status"] == ("FAIL" if result["findings"] else "PASS")
    for rule in gate.TT04_RULES:
        assert sum(item["rule"] == rule for item in result["findings"]) == result["summary"].get(rule, 0)
    if not result["findings"]:
        run_live_gate("--verify")
    if gate.git_commit(ROOT, "HEAD") == gate.W0_COMMIT:
        assert result["files_scanned"] == 824
        assert result["total_loc"] == 556_069
        assert {key: result["summary"][key] for key in gate.TELEMETRY} == {
            "explicit_any": 6_625, "pipe_none": 7_371, "getattr": 5_885,
            "hasattr": 219, "metadata_get": 3_636,
        }


# Generate both inventories independently under xdist.
@pytest.mark.case_timeout(600)
def test_live_repo_baseline_is_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    run_live_gate("--generate-baseline", str(first))
    run_live_gate("--generate-baseline", str(second))
    assert first.read_bytes() == second.read_bytes()
    if gate.git_commit(ROOT, "HEAD") == gate.W0_COMMIT:
        assert first.read_bytes() == (ROOT / gate.BASELINE).read_bytes()


@pytest.mark.parametrize("prefix", ["mindie_agent/contracts", "scripts/dev"])
def test_external_typing_full_scan_checks_existing_sites(
    repo: Path, capsys: pytest.CaptureFixture, prefix: str,
) -> None:
    path = f"{prefix}/boundary.py"
    write(repo, path, """
        from typing import Any, TypeAlias

        Codec: TypeAlias = "dict[str, Any]"
        item: Any
        def decode(value: "Any") -> object:
            return getattr(value, "kind")
    """)
    base = snapshot(repo)
    assert gate.main(["--check-external-typing", "--repo", str(repo), "--base", base, "--json"]) == 1
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert {(item["rule"], item["line"]) for item in findings} == {
        ("EXTERNAL_ANY", 2), ("EXTERNAL_ANY", 4), ("EXTERNAL_ANY", 5), ("EXTERNAL_ANY", 6),
        ("EXTERNAL_REFLECTION", 7),
    }
    assert {item["path"] for item in findings} == {path}


@pytest.mark.parametrize("prefix", ["mindie_agent/profiler/sim_export", "mindie_agent/integrations"])
def test_external_typing_ratchets_new_sites_in_target(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture, prefix: str,
) -> None:
    path = f"{prefix}/adapter.py"
    original = 'old: Any = getattr(row, "legacy")\n'
    write(repo, path, original)
    base = snapshot(repo)
    args = ["--check-external-typing", "--base", base, "--git-repo", str(repo), "--json"]
    assert gate.main([*args, "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["findings"] == []
    write(repo, path, original + dedent("""
        expanded: "dict[str, Any]"
        context: dict[
            str,
            object,
        ]
        dynamic = getattr(
            row,
            "kind",
        )
        reflected = hasattr(row, "kind")  # ALLOWED_REFLECT: external library capability probe
    """))
    target = snapshot(repo)
    write(repo, path, original)
    assert gate.main([*args, "--repo", str(tmp_path), "--target", target]) == 1
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert {(item["rule"], item["line"]) for item in findings} == {
        ("EXTERNAL_ANY", 3), ("EXTERNAL_OPEN_DICT", 4), ("EXTERNAL_REFLECTION", 8),
    }


@pytest.mark.parametrize("empty_dev", [False, True])
def test_external_typing_accepts_absent_or_empty_dev_with_reflection_hook(
    tree: Path, capsys: pytest.CaptureFixture, empty_dev: bool,
) -> None:
    if empty_dev:
        write(tree, "scripts/dev/empty.py", "")
    write(tree, "mindie_agent/contracts/records.py", """
        from typing import Literal
        label: Literal["Any"] = "Any"
        value = getattr(record, "id")  # ALLOWED_REFLECT: external decoder predicate
        capability = hasattr(record, "id")  # ALLOWED_REFLECT: external decoder predicate
    """)
    assert gate.main(["--check-external-typing", "--repo", str(tree), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["findings"] == []


@pytest.mark.parametrize("changed", [
    "mindie_agent/contracts/sample.py",
    "mindie_agent/profiler/sim_export/sample.py",
    "mindie_agent/integrations/sample.py",
    "scripts/dev/sample.py",
    "scripts/ci/check_sim_total_typing.py",
])
def test_pre_gate_external_typing_triggers_without_sim_changes(repo: Path, changed: str) -> None:
    base = gate.git_commit(repo, "HEAD")
    install_checker(repo)
    write(repo, "mindie_agent/contracts/opaque.py", 'item: "Any"\n')
    result = pre_gate_check._check_external_typing(repo, repo, [changed], base, None, full_scan=False)
    assert result.status == "FAIL"
    assert result.details[0].startswith("[EXTERNAL_ANY] mindie_agent/contracts/opaque.py:1:")
