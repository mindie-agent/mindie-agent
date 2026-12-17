# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CI gate tests for MindIE-Sim AST ratchet governance rules (AG021-INH, AG022..AG027)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.ci.sim._arch_governance_ratchet import (
    AG021_MAX_BY_FILE,
    AG021_MAX_TOTAL,
    AG022_MAX_BY_FILE,
    AG022_MAX_TOTAL,
    AG023_MAX_BY_FILE,
    AG023_MAX_TOTAL,
    AG024_MAX_BY_FILE,
    AG024_MAX_TOTAL,
    AG025_MAX_BY_FILE,
    AG025_MAX_OPSPEC_CALLS_TOTAL,
    AG025_MAX_PARALLEL_SHAPE_TOTAL,
    AG026_MAX_BY_FILE,
    AG026_MAX_TOTAL,
    AG027_MAX_BY_FILE,
    AG027_MAX_OP_ID_STRING_MATCH,
    AG027_MAX_OP_ID_STRING_MATCH_BY_FILE,
    AG027_MAX_TOTAL,
    HUB_ABI_SOFT_MAX_MODULES,
    HUB_LOWERING_SOFT_MAX_MODULES,
    RULE_AG021,
    RULE_AG022,
    RULE_AG023,
    RULE_AG024,
    RULE_AG025,
    RULE_AG026,
    RULE_AG027,
    RatchetCeilings,
    check_ratchet_gates,
    main,
    measure_ratchet_baselines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RATCHET_SCRIPT = REPO_ROOT / "scripts" / "ci" / "sim" / "_arch_governance_ratchet.py"


def _write_module(root: Path, rel_path: str, source: str) -> Path:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    return target


@pytest.mark.tier1
def test_real_repo_ratchet_gates_zero_violations_and_exact_baselines() -> None:
    """Real repository passes AG021-INH and AG022..AG025 with 0 violations and exact baselines."""
    assert RULE_AG021 == "AG021-INH"
    violations = check_ratchet_gates(REPO_ROOT)
    assert violations == [], f"Unexpected ratchet violations: {violations}"

    measured = measure_ratchet_baselines(REPO_ROOT)
    assert measured["AG021-INH"]["total"] == AG021_MAX_TOTAL == 0
    assert measured["AG021-INH"]["by_file"] == dict(AG021_MAX_BY_FILE) == {}
    assert measured["AG021-INH"]["classes"] == []

    assert measured["AG022"]["total"] == AG022_MAX_TOTAL == 0
    assert measured["AG022"]["by_file"] == dict(AG022_MAX_BY_FILE) == {}
    assert measured["AG023"]["total"] == AG023_MAX_TOTAL == 0
    assert measured["AG023"]["by_file"] == dict(AG023_MAX_BY_FILE) == {}
    assert measured["AG024"]["total"] == AG024_MAX_TOTAL == 0
    assert measured["AG024"]["by_file"] == dict(AG024_MAX_BY_FILE) == {}
    assert measured["AG025"]["parallel_shape_total"] == AG025_MAX_PARALLEL_SHAPE_TOTAL == 0
    assert measured["AG025"]["opspec_calls_total"] == AG025_MAX_OPSPEC_CALLS_TOTAL == 0
    assert measured["AG025"]["by_file"] == dict(AG025_MAX_BY_FILE) == {}
    assert measured["AG026"]["total"] == AG026_MAX_TOTAL == 0
    assert measured["AG026"]["by_file"] == dict(AG026_MAX_BY_FILE) == {}
    assert measured["AG027"]["total"] == AG027_MAX_TOTAL == 0
    assert measured["AG027"]["by_file"] == dict(AG027_MAX_BY_FILE) == {}
    assert measured["AG027"]["op_id_string_match_total"] == AG027_MAX_OP_ID_STRING_MATCH == 0
    assert measured["AG027"]["op_id_string_match_by_file"] == dict(AG027_MAX_OP_ID_STRING_MATCH_BY_FILE)
    assert sum(AG027_MAX_OP_ID_STRING_MATCH_BY_FILE.values()) == AG027_MAX_OP_ID_STRING_MATCH
    assert 0 < measured["AG027"]["hub_abi"]["modules"] <= HUB_ABI_SOFT_MAX_MODULES
    assert 0 < measured["AG027"]["hub_lowering"]["modules"] <= HUB_LOWERING_SOFT_MAX_MODULES

    zero_locked = check_ratchet_gates(
        REPO_ROOT,
        ceilings=RatchetCeilings.zero(),
        rules=frozenset({RULE_AG021, RULE_AG022, RULE_AG023, RULE_AG024, RULE_AG025, RULE_AG026}),
    )
    assert zero_locked == []
    zero_violations = check_ratchet_gates(REPO_ROOT, ceilings=RatchetCeilings.zero())
    assert len(zero_violations) == AG027_MAX_OP_ID_STRING_MATCH
    assert all(v.rule == RULE_AG027 and "op_id startswith/endswith" in v.message for v in zero_violations)


@pytest.mark.tier1
@pytest.mark.case_timeout(150)  # Two independent whole-tree CLI passes.
def test_ratchet_cli_default_and_measure_json() -> None:
    """Standalone CLI exits 0 on repo baseline and emits valid JSON for --measure."""
    proc_ok = subprocess.run(
        [sys.executable, "-B", str(RATCHET_SCRIPT), "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=65,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    assert "violations: 0" in proc_ok.stdout

    proc_measure = subprocess.run(
        [sys.executable, "-B", str(RATCHET_SCRIPT), "--root", str(REPO_ROOT), "--measure"],
        capture_output=True,
        text=True,
        timeout=65,
        check=False,
    )
    assert proc_measure.returncode == 0, proc_measure.stdout + proc_measure.stderr
    payload = json.loads(proc_measure.stdout)
    assert set(payload) == {"AG021-INH", "AG022", "AG023", "AG024", "AG025", "AG026", "AG027", "AG028"}
    assert payload["AG028"] == {"total": 0, "by_file": {}, "post_construct_total": 0, "sku_arch_pin_total": 0}
    assert payload["AG021-INH"]["total"] == AG021_MAX_TOTAL == 0
    assert payload["AG022"]["total"] == AG022_MAX_TOTAL == 0
    assert payload["AG023"]["total"] == AG023_MAX_TOTAL == 0
    assert payload["AG024"]["total"] == AG024_MAX_TOTAL == 0
    assert payload["AG025"]["parallel_shape_total"] == AG025_MAX_PARALLEL_SHAPE_TOTAL == 0
    assert payload["AG025"]["opspec_calls_total"] == AG025_MAX_OPSPEC_CALLS_TOTAL == 0
    assert payload["AG026"]["total"] == AG026_MAX_TOTAL == 0
    assert payload["AG027"]["total"] == AG027_MAX_TOTAL == 0
    assert payload["AG027"]["op_id_string_match_total"] == AG027_MAX_OP_ID_STRING_MATCH
    assert payload["AG027"]["hub_abi"]["soft_max_modules"] == HUB_ABI_SOFT_MAX_MODULES
    assert payload["AG027"]["hub_lowering"]["soft_max_modules"] == HUB_LOWERING_SOFT_MAX_MODULES


@pytest.mark.tier0
def test_ag021_concrete_subclass_detected_and_allowed_bases_clean(tmp_path: Path) -> None:
    """AG021 allows protocols, mixins, enums, transitive TypedDicts, errors; bans concrete subclasses."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/clean_bases.py",
        """from __future__ import annotations
from abc import ABC
from enum import Enum, IntEnum, StrEnum
from typing import Generic, NamedTuple, Protocol, TypedDict, TypeVar

T = TypeVar("T")

class ValidatedDomainId: ...
class _PrivateFields: ...
class OpShardingFields: ...
class BaseProto(Protocol): ...

class MyId(ValidatedDomainId): ...
class PrivateMixinUser(_PrivateFields): ...
class PublicMixinUser(OpShardingFields): ...
class SubProto(BaseProto, Protocol): ...
class MyEnum(Enum): ...
class MyStrEnum(StrEnum): ...
class MyIntEnum(IntEnum): ...
class MyGeneric(Generic[T]): ...
class MyTuple(tuple[int, ...]): ...
class MyNamed(NamedTuple):
    x: int
class BaseView(TypedDict):
    a: int
class ChildView(BaseView):
    b: int
class GrandChildView(ChildView):
    c: int
class DomainError(ValueError): ...
class SubDomainError(DomainError): ...
class CustomExc(Exception): ...
class MyAbc(ABC): ...
class PlainObj(object): ...
class WireTag(str): ...
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG021})) == []

    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/bad_concrete.py",
        """class ConcreteParent:
    pass

class ConcreteChild(ConcreteParent):
    pass
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/operators/demo/leaf.py",
        """from typing import Generic, TypeVar
T = TypeVar("T")

class BaseLeaf:
    pass

class DerivedLeaf(BaseLeaf, Generic[T]):
    pass
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG021})
    )
    assert len(violations) == 2
    assert {(v.rule, v.path.as_posix(), v.line) for v in violations} == {
        (RULE_AG021, "mindie_agent/sim/ir/bad_concrete.py", 4),
        (RULE_AG021, "mindie_agent/sim/prediction/operators/demo/leaf.py", 7),
    }


@pytest.mark.tier0
def test_ag022_bare_str_precision_enum_fields_and_exclusions(tmp_path: Path) -> None:
    """AG022 flags bare str precision/enum dataclass fields while excluding digests/hashes/ClassVar."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/clean_types.py",
        """from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar, TypedDict

class WireDescriptor(TypedDict):
    dtype: str
    layout: str

@dataclass(frozen=True)
class CleanSpec:
    dtype: DTypeCode
    scale_dtype: Slot[DTypeCode]
    phase: PhaseEnum
    workload_binding_sha256: str
    scope_sha256: str
    dtype_digest_hex: str
    dtype_sha256: str
    layout_digest_hex: str
    format_hash: str
    layout_ref: str
    scope_path: str
    binding_message: str
    phase_reason: str
    sync_kind: SyncKind
    family: ClassVar[str] = "ok"
    dtype_malformed_literal: "not valid !!" = ""
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG022})) == []

    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/bad_types.py",
        """from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class BadSpec:
    dtype: str
    weight_dtype: Slot[str]
    storage_format: str | None
    phase: tuple[str, ...]
    scope: frozenset[str]
    pcp_lane_policy: Optional[str]
    quant_role: "str"
    dtype_a: str
    native_matrix_dtypes: tuple[str, ...]
    activation_output_dtypes: Slot[tuple[str, ...]]
    layout_a: str
    sync_kind: str
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/schema/tensors.py",
        """from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class TensorValue:
    layout_kind: str
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG022})
    )
    assert len(violations) == 13
    assert all(v.rule == RULE_AG022 for v in violations)
    assert {(v.path.as_posix(), v.line) for v in violations} == {
        ("mindie_agent/sim/ir/bad_types.py", 7),
        ("mindie_agent/sim/ir/bad_types.py", 8),
        ("mindie_agent/sim/ir/bad_types.py", 9),
        ("mindie_agent/sim/ir/bad_types.py", 10),
        ("mindie_agent/sim/ir/bad_types.py", 11),
        ("mindie_agent/sim/ir/bad_types.py", 12),
        ("mindie_agent/sim/ir/bad_types.py", 13),
        ("mindie_agent/sim/ir/bad_types.py", 14),
        ("mindie_agent/sim/ir/bad_types.py", 15),
        ("mindie_agent/sim/ir/bad_types.py", 16),
        ("mindie_agent/sim/ir/bad_types.py", 17),
        ("mindie_agent/sim/ir/bad_types.py", 18),
        ("mindie_agent/sim/schema/tensors.py", 6),
    }


@pytest.mark.tier0
def test_ag023_frontend_hand_emitted_copy_slice_ratchet(tmp_path: Path) -> None:
    """AG023 ignores docstrings/comments and flags Slice/ViewCopy/InplaceCopy/TensorMove regressions."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/frontend/clean_fe.py",
        '''"""Slice ViewCopy InplaceCopy TensorMove are documented only."""

class Builder:
    """Never emits ViewCopy."""

    def emit(self) -> str:
        """InplaceCopy docstring is ignored."""
        # Slice ViewCopy InplaceCopy TensorMove comment is ignored
        return "MatMul"
''',
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG023})) == []

    bad_rel = "mindie_agent/sim/prediction/frontend/bad_fe.py"
    _write_module(
        tmp_path,
        bad_rel,
        """from mindie_agent.sim.backends import symbols
from mindie_agent.sim.backends.cann_symbols import Slice as direct_slice, ViewCopy as unused_vc

def build(cann_symbols):
    a = "Slice"
    b = "ViewCopy"
    c = "InplaceCopy"
    d = "TensorMove"
    e = cann_symbols.Slice
    f = cann_symbols.InplaceCopy
    g = symbols.Slice
    h = direct_slice
    i = "aclnnSlice"
    j = "aclnnInplaceCopy"
    return (a, b, c, d, e, f, g, h, i, j)
""",
    )
    zero_hits = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG023})
    )
    assert len(zero_hits) == 11
    assert sorted(v.line for v in zero_hits) == [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    ratchet_ceilings = RatchetCeilings(ag023_max_total=10, ag023_max_by_file={bad_rel: 10})
    excess = check_ratchet_gates(tmp_path, ceilings=ratchet_ceilings, rules=frozenset({RULE_AG023}))
    assert len(excess) == 1
    assert excess[0].line == 14
    assert excess[0].rule == RULE_AG023


@pytest.mark.tier0
def test_ag024_opspec_and_declared_work_reads_with_work_terms_exclusion(tmp_path: Path) -> None:
    """AG024 flags OpSpec/declared_work scalar reads while sparing legitimate ResourceWorkTerms."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/operators/clean/leaf.py",
        """def compute(work, stage, total, terms, receipt, plan, die, schedule, stages, op):
    a = work.mte3_bytes + stage.work.mte3_bytes + total.mte3_bytes
    b = terms.mte2_bytes + receipt.hbm_bytes + plan.flops + die.hbm_bytes + schedule.vector_ops
    # Comprehension target shadows any outer declared_work alias.
    dw = op.declared_work
    shadowed = sum(dw.mte3_bytes for dw in stages)
    # Reassignment clears declared_work alias.
    dw = work
    cleared = dw.mte3_bytes
    return a + b + shadowed + cleared
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG024})) == []

    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/lowering/compile.py",
        """def lower(op, dense, left, right, kernel):
    x = op.flops + op.mte2_bytes + op.mte3_bytes + op.vector_ops
    y = dense.hbm_bytes + left.flops + right.mte3_bytes
    z = kernel.declared_work.aic_flops
    return dict(read=op.declared_work.hbm_read_bytes, total=x + y + z)
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/operators/bad/leaf.py",
        """from dataclasses import replace

def plan_leaf(op, cond):
    comm = op.declared_work.hccl_bytes
    declared = op.declared_work
    read = declared.hbm_read_bytes
    work = op.declared_work
    work = replace(work, aiv_ops=1.0)
    write = work.mte3_bytes
    # Propagate copy alias, replace(op.declared_work, ...), post-branch alias, and walrus test.
    dw2 = declared
    aliased = dw2.total_aiv_ops
    replaced = replace(op.declared_work, aiv_ops=2.0)
    replaced_read = replaced.hbm_read_bytes
    if cond:
        branched = op.declared_work
    else:
        branched = op.declared_work
    after_branch = branched.hccl_bytes
    walrus_hit = 0
    if (dw := op.declared_work) and dw.mte3_bytes:
        walrus_hit = dw.hbm_write_bytes
    return comm + read + write + aliased + replaced_read + after_branch + walrus_hit
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG024})
    )
    lowering_hits = [v for v in violations if v.path.as_posix() == "mindie_agent/sim/hub/lowering/compile.py"]
    bad_leaf_hits = [v for v in violations if v.path.as_posix() == "mindie_agent/sim/prediction/operators/bad/leaf.py"]
    assert len(lowering_hits) == 9
    assert len(bad_leaf_hits) == 8
    assert [v.line for v in bad_leaf_hits] == [4, 6, 9, 12, 14, 19, 21, 22]


@pytest.mark.tier0
def test_ag024_expanded_hub_and_operator_shape_and_cost_firewall(tmp_path: Path) -> None:
    """Expanded AG024 bans legacy cost scalars in all hub/+operators/ and legacy shapes in non-lowering hub/+operators/."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/spine.py",
        """def rewrite(op, mix, candidate):
    cost = op.hbm_bytes + mix.mte3_bytes
    shapes = (op.local_shape, candidate.padded_shape, op.launch_shape, op.semantic_shape)
    flat = (op.rows, op.hidden_size, op.heads, op.kv_heads, op.head_dim)
    return cost, shapes, flat
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/operators/demo/leaf.py",
        """def plan_leaf(op, up):
    return (op.local_shape, up.semantic_shape, op.batch_size, op.seq_len, op.cols, op.k_dim, op.flops)
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/lowering/geometry.py",
        """def lower(op):
    # Legacy shape transition under hub/lowering/ stays exempt, while cost scalars stay banned.
    return op.local_shape, op.mte2_bytes
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/abi/resolver.py",
        """def resolve(op):
    # Non-lowering hub/abi/ must reject both legacy shapes and cost scalars.
    return op.local_shape, op.mte3_bytes
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG024})
    )
    by_file: dict[str, list[str]] = {}
    for item in violations:
        by_file.setdefault(item.path.as_posix(), []).append(item.message)
    assert len(by_file["mindie_agent/sim/hub/spine.py"]) == 11
    assert len(by_file["mindie_agent/sim/prediction/operators/demo/leaf.py"]) == 7
    assert len(by_file["mindie_agent/sim/hub/lowering/geometry.py"]) == 1
    assert "op.mte2_bytes" in by_file["mindie_agent/sim/hub/lowering/geometry.py"][0]
    assert len(by_file["mindie_agent/sim/hub/abi/resolver.py"]) == 2


@pytest.mark.tier0
def test_ag025_parallel_shape_fields_and_direct_opspec_ratchet(tmp_path: Path) -> None:
    """AG025 caps legacy parallel shape kwargs/writes and direct OpSpec( calls in frontend/."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/frontend/clean_builder.py",
        """def build(vector_op, term):
    # Reading VectorTermBinding.output_shape is not a hand-filled parallel shape field.
    dims = term.output_shape
    return vector_op(op_id="clean", shape=dims)
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG025})) == []

    bad_rel = "mindie_agent/sim/prediction/frontend/legacy_builder.py"
    _write_module(
        tmp_path,
        bad_rel,
        """def build(OpSpec, replace, helper, op):
    a = OpSpec(
        op_id="x",
        semantic_shape=(1, 2),
        local_shape=(1, 2),
        padded_shape=(1, 2),
        launch_shape=(1, 2),
    )
    pos = OpSpec("id", "fam", "rec", (), 0, 0, (1, 2), (1, 2), (1, 2), (1, 2))
    b = replace(a, input_shape=(1, 2), output_shape=(1, 2))
    c = helper(tail_shape=(1, 2))
    op.local_shape = (1, 2)
    return (a, pos, b, c)
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG025})
    )
    # 12 parallel shape field fills (4 OpSpec kw + 4 OpSpec positional 6..9 + 2 replace + 1 helper + 1 attr store)
    # + 2 direct OpSpec( calls.
    assert len(violations) == 14
    assert sum("direct OpSpec" in v.message for v in violations) == 2
    assert sum("legacy parallel shape field" in v.message for v in violations) == 12
    assert sum("positional " in v.message for v in violations) == 4

    # Tight per-file tuple cap catches an increase in either dimension independently.
    cap_shapes_only = RatchetCeilings(
        ag025_max_parallel_shape_total=11,
        ag025_max_opspec_calls_total=2,
        ag025_max_by_file={bad_rel: (11, 2)},
    )
    v_shapes = check_ratchet_gates(tmp_path, ceilings=cap_shapes_only, rules=frozenset({RULE_AG025}))
    assert len(v_shapes) == 1 and "legacy parallel shape field" in v_shapes[0].message

    cap_opspec_only = RatchetCeilings(
        ag025_max_parallel_shape_total=12,
        ag025_max_opspec_calls_total=1,
        ag025_max_by_file={bad_rel: (12, 1)},
    )
    v_opspec = check_ratchet_gates(tmp_path, ceilings=cap_opspec_only, rules=frozenset({RULE_AG025}))
    assert len(v_opspec) == 1 and "direct OpSpec" in v_opspec[0].message


@pytest.mark.tier0
def test_total_ceiling_override_fails_closed_even_with_per_file_headroom(tmp_path: Path) -> None:
    """Lowering a rule's total cap (or locking it to 0) fails closed at exact file:line."""
    rel_a = "mindie_agent/sim/ir/mod_a.py"
    rel_b = "mindie_agent/sim/ir/mod_b.py"
    _write_module(tmp_path, rel_a, "class Base: ...\nclass ChildA(Base): ...\n")
    _write_module(tmp_path, rel_b, "class Base: ...\nclass ChildB(Base): ...\n")

    tight_total = RatchetCeilings(
        ag021_max_total=1,
        ag021_max_by_file={rel_a: 1, rel_b: 1},
    )
    v_tight = check_ratchet_gates(tmp_path, ceilings=tight_total, rules=frozenset({RULE_AG021}))
    assert len(v_tight) == 1
    assert v_tight[0].path.as_posix() == rel_b and v_tight[0].line == 2

    locked_zero = RatchetCeilings(
        ag021_max_total=0,
        ag021_max_by_file={rel_a: 1, rel_b: 1},
    )
    v_zero = check_ratchet_gates(tmp_path, ceilings=locked_zero, rules=frozenset({RULE_AG021}))
    assert len(v_zero) == 2
    assert main(["--root", str(tmp_path), "--zero"]) == 1


@pytest.mark.tier0
def test_ag027_single_ssa_hub_hygiene_legacy_recipe_dtype_and_budgets(tmp_path: Path) -> None:
    """AG027 permanently bans retired SSA bridges, private hub imports, legacy recipes, and bare dtype Slots."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/operators/demo/leaf.py",
        """from __future__ import annotations
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.total_values import Slot

def clean(x):
    # Local variable named query_ports is legitimate (only import/def/attr are banned).
    query_ports = (x,)
    return query_ports, Slot.of(DTypeCode.BF16), Slot.of("allreduce")
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/abi/clean_mod.py",
        '''"""Mentions source_recipe and temp_legacy only in docstring prose."""
from .types import AbiCallContext

def ok(ctx: AbiCallContext) -> str:
    return ctx.arch
''',
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/op_enums.py",
        """from typing import Literal, TypeAlias
from .bindings import DTypeCode

NumericFormat: TypeAlias = DTypeCode | Literal["none", "auto"]
ScaleFormat: TypeAlias = DTypeCode | Literal["none"]
WeightOffsetFormat: TypeAlias = DTypeCode | Literal["none"]
WeightPackFormat = Literal["NONE", "INT4PACK", "MXFP8_E8M0"]
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/_data/abi/abi_schema_manifest.json",
        '{"resolver_spec": {"candidate_rules": {"families": []}}}\n',
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027})) == []

    # 1. Retired OpSpec / bridge / query_ports resurrection
    _write_module(
        tmp_path,
        "mindie_agent/sim/prediction/ssa/bridge.py",
        """from mindie_agent.sim.hub.abi import query_ports

def emit_op_spec_bridge(x: OpSpec) -> RankOps:
    return logical_nodes_to_ops_bridge(x.query_ports)
""",
    )
    # 2. Sibling private imports in hub/abi/ and hub/lowering/
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/abi/bad_priv.py",
        """from .types import _secret_helper
from mindie_agent.sim.hub.abi.resolver import _another_priv
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/lowering/bad_priv.py",
        """from .types import _hidden_shape
""",
    )
    # 3. source_recipe / temp_legacy / legacy_tag in ir/, hub/abi/, and ABI manifest
    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/bad_legacy.py",
        """class BadAttrs:
    source_recipe: str = ""

def read(x) -> str:
    return x.legacy_tag or "temp_legacy"
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/_data/abi/abi_schema_manifest.json",
        '{"resolver_spec": {"candidate_rules": {"temp_legacy": []}}}\n',
    )
    # 4. Bare Slot.of("<dtype>") and duplicate raw dtype Literal in ir/op_enums.py
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/bad_dtype.py",
        """from mindie_agent.sim.ir.total_values import Slot
X = Slot.of("bf16")
Y = Slot.of("fp8_e4m3")
""",
    )
    _write_module(
        tmp_path,
        "mindie_agent/sim/ir/op_enums.py",
        """from typing import Literal
NumericFormat = Literal["none", "bf16", "fp8"]
""",
    )
    # 5. Soft hub/abi/ module ceiling exceedance (> 12)
    for idx in range(HUB_ABI_SOFT_MAX_MODULES):
        _write_module(tmp_path, f"mindie_agent/sim/hub/abi/mod_{idx}.py", "VALUE = 1\n")

    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027})
    )
    assert all(v.rule == RULE_AG027 for v in violations)
    by_file: dict[str, list[str]] = {}
    for item in violations:
        by_file.setdefault(item.path.as_posix(), []).append(item.message)

    assert "mindie_agent/sim/prediction/ssa/bridge.py" in by_file
    assert any("retired module" in m for m in by_file["mindie_agent/sim/prediction/ssa/bridge.py"])
    assert any("OpSpec" in m for m in by_file["mindie_agent/sim/prediction/ssa/bridge.py"])
    assert any("emit_op_spec_bridge" in m for m in by_file["mindie_agent/sim/prediction/ssa/bridge.py"])
    assert any("query_ports" in m for m in by_file["mindie_agent/sim/prediction/ssa/bridge.py"])
    assert len(by_file["mindie_agent/sim/hub/abi/bad_priv.py"]) == 2
    assert len(by_file["mindie_agent/sim/hub/lowering/bad_priv.py"]) == 1
    assert len(by_file["mindie_agent/sim/ir/bad_legacy.py"]) == 3
    assert len(by_file["mindie_agent/sim/_data/abi/abi_schema_manifest.json"]) == 1
    assert len(by_file["mindie_agent/sim/hub/bad_dtype.py"]) == 2
    assert len(by_file["mindie_agent/sim/ir/op_enums.py"]) == 2
    assert len(by_file["mindie_agent/sim/hub/abi"]) == 1


@pytest.mark.tier0
def test_ag026_retired_config_metadata_helpers_markers_and_whitelists(tmp_path: Path) -> None:
    """AG026 bans retired config metadata bags/bridges while preserving stdlib & non-config .metadata."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/schema/clean_non_config.py",
        """from __future__ import annotations
from dataclasses import dataclass, field
import importlib.metadata

@dataclass(frozen=True, slots=True)
class StepOp:
    name: str = field(default="op", metadata={"hidden": True})
    metadata: str = ""

@dataclass(frozen=True, slots=True)
class PrimitiveOp:
    metadata: str = ""

@dataclass(frozen=True, slots=True)
class Event:
    metadata: str = ""

@dataclass(frozen=True, slots=True)
class CaptureMetadata:
    metadata: str = ""

@dataclass(frozen=True, slots=True)
class ExportMetadata:
    metadata: str = ""

@dataclass(frozen=True, slots=True)
class SparseMlaMetadata:
    metadata: str = ""

def read_whitelisted(stage, task, op: StepOp, model):
    ver = importlib.metadata.version("mindie-agent")
    facts = model.catalog_facts
    return (ver, stage.metadata, task.metadata, op.metadata, facts)
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG026})) == []

    helpers_rel = "mindie_agent/sim/compose/bad_helpers.py"
    _write_module(
        tmp_path,
        helpers_rel,
        """# TEMP_B5_META_BRIDGE: forbidden temporary bridge marker
def bad_calls(raw, pairs, model):
    a = declared_field(raw, "k")
    b = entry_value(pairs, "k")
    c = replace_declarations(pairs, {})
    d = sorted_declarations(pairs)
    e = mirror_model_metadata_bridge(model)
    return (a, b, c, d, e)
""",
    )
    config_rel = "mindie_agent/sim/schema/bad_config_metadata.py"
    _write_module(
        tmp_path,
        config_rel,
        """from dataclasses import dataclass, replace
from typing import TypedDict

@dataclass(frozen=True)
class _SoftwareFields:
    metadata: dict[str, object]

@dataclass(frozen=True)
class Software(_SoftwareFields):
    metadata: dict[str, object]

@dataclass(frozen=True)
class _ModelSpecFields:
    metadata: dict[str, object]

@dataclass(frozen=True)
class ModelSpec(_ModelSpecFields):
    metadata: dict[str, object]

@dataclass(frozen=True)
class WorkloadSpec:
    metadata: dict[str, object]

@dataclass(frozen=True)
class LayerPlan:
    metadata: dict[str, object]

@dataclass(frozen=True)
class _FeatureConfigInput:
    metadata: dict[str, object]

@dataclass(frozen=True)
class FeatureConfig(_FeatureConfigInput):
    metadata: dict[str, object]

class _FeatureOverrides(TypedDict, total=False):
    metadata: dict[str, object]

class _ModelChanges(TypedDict, total=False):
    metadata: dict[str, object]

@dataclass(frozen=True)
class OperatorPlan:
    metadata: dict[str, object]

@dataclass(frozen=True)
class _RecipeDeclaration:
    metadata: dict[str, object]

def probe_access(sw: Software, case):
    cls_read = Software.metadata
    inst_read = sw.metadata
    sw.metadata = {}
    attr_read = case.model.metadata
    ctor_kw = ModelSpec(metadata={})
    repl_kw = replace(sw, metadata={})
    return (cls_read, inst_read, attr_read, ctor_kw, repl_kw)
""",
    )
    violations = check_ratchet_gates(
        tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG026})
    )
    assert all(v.rule == RULE_AG026 for v in violations)
    by_file: dict[str, list[tuple[int, str]]] = {}
    for item in violations:
        by_file.setdefault(item.path.as_posix(), []).append((item.line, item.message))

    assert [line for line, _ in by_file[helpers_rel]] == [1, 3, 4, 5, 6, 7]
    assert any("TEMP_B5_META_BRIDGE" in msg for _, msg in by_file[helpers_rel])
    assert any("declared_field" in msg for _, msg in by_file[helpers_rel])
    assert any("entry_value" in msg for _, msg in by_file[helpers_rel])
    assert any("replace_declarations" in msg for _, msg in by_file[helpers_rel])
    assert any("sorted_declarations" in msg for _, msg in by_file[helpers_rel])
    assert any("mirror_model_metadata_bridge" in msg for _, msg in by_file[helpers_rel])

    # 12 banned config class field declarations + 6 access/write/kwarg regressions.
    assert len(by_file[config_rel]) == 18
    assert [line for line, _ in by_file[config_rel][-6:]] == [51, 52, 53, 54, 55, 56]
    assert any("Software.metadata access" in msg for _, msg in by_file[config_rel])
    assert any("Software.metadata write" in msg for _, msg in by_file[config_rel])
    assert any("ModelSpec(..., metadata=...)" in msg for _, msg in by_file[config_rel])
    assert any("replace(Software, ..., metadata=...)" in msg for _, msg in by_file[config_rel])


@pytest.mark.tier0
def test_ag027_op_id_string_match_downward_ratchet(tmp_path: Path) -> None:
    """AG027 enforces zero new .op_id.endswith( / .op_id.startswith( string-matching patches."""
    _write_module(
        tmp_path,
        "mindie_agent/sim/hub/clean_op_id.py",
        """def classify(node, name: str) -> bool:
    return node.semantic_kind == "cache_store" and name.endswith(".ok")
""",
    )
    assert check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027})) == []

    rel_a = "mindie_agent/sim/hub/op_id_a.py"
    rel_b = "mindie_agent/sim/hub/op_id_b.py"
    _write_module(
        tmp_path,
        rel_a,
        """def patch(node, op, op_id: str) -> bool:
    a = node.op_id.endswith(".kv_cache_ready")
    b = op.op_id.startswith("draft")
    c = op_id.endswith(".aicpu_comm")
    return a or b or c
""",
    )
    zero_hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027}))
    assert [(v.path.as_posix(), v.line) for v in zero_hits] == [(rel_a, 2), (rel_a, 3), (rel_a, 4)]

    # Exact per-file + total cap passes; adding 1 more call exceeds per-file ceiling.
    exact_cap = RatchetCeilings(
        ag027_max_op_id_string_match=3,
        ag027_max_op_id_string_match_by_file={rel_a: 3},
    )
    assert check_ratchet_gates(tmp_path, ceilings=exact_cap, rules=frozenset({RULE_AG027})) == []

    tight_file_cap = RatchetCeilings(
        ag027_max_op_id_string_match=3,
        ag027_max_op_id_string_match_by_file={rel_a: 2},
    )
    exceeded_file = check_ratchet_gates(tmp_path, ceilings=tight_file_cap, rules=frozenset({RULE_AG027}))
    assert [(v.rule, v.path.as_posix(), v.line) for v in exceeded_file] == [(RULE_AG027, rel_a, 4)]

    # Unlisted new file has implicit cap 0; repo total cap also fails closed even with per-file headroom.
    _write_module(
        tmp_path,
        rel_b,
        """def extra(node) -> bool:
    return node.op_id.endswith(".new_patch")
""",
    )
    unlisted_hit = check_ratchet_gates(tmp_path, ceilings=exact_cap, rules=frozenset({RULE_AG027}))
    assert [(v.rule, v.path.as_posix(), v.line) for v in unlisted_hit] == [(RULE_AG027, rel_b, 2)]

    tight_total_cap = RatchetCeilings(
        ag027_max_op_id_string_match=3,
        ag027_max_op_id_string_match_by_file={rel_a: 3, rel_b: 1},
    )
    exceeded_total = check_ratchet_gates(tmp_path, ceilings=tight_total_cap, rules=frozenset({RULE_AG027}))
    assert [(v.rule, v.path.as_posix(), v.line) for v in exceeded_total] == [(RULE_AG027, rel_b, 2)]
    assert "repo total exceeded" in exceeded_total[0].message


@pytest.mark.tier0
def test_ag026_and_ag027_prefilter_bypass_and_staticmethod_regressions(tmp_path: Path) -> None:
    """Prefilters never miss split-line/comment AST violations or relative ssa.bridge imports."""
    abs_bridge_rel = "mindie_agent/sim/hub/abs_bridge_import.py"
    _write_module(
        tmp_path,
        abs_bridge_rel,
        "from mindie_agent.sim.prediction.ssa import bridge\n",
    )
    rel_bridge_rel = "mindie_agent/sim/prediction/frontend/rel_bridge_import.py"
    _write_module(
        tmp_path,
        rel_bridge_rel,
        "from ..ssa import bridge\n",
    )
    comment_slot_rel = "mindie_agent/sim/hub/comment_slot_dtype.py"
    _write_module(
        tmp_path,
        comment_slot_rel,
        """from mindie_agent.sim.ir.total_values import Slot
X = Slot.of(
    # comment between open paren and dtype literal
    'bf16'
)
""",
    )
    comment_op_id_rel = "mindie_agent/sim/hub/comment_op_id_match.py"
    _write_module(
        tmp_path,
        comment_op_id_rel,
        """def check(node) -> bool:
    return (
        node.op_id  # comment before method call
        .endswith('.x')
    )
""",
    )
    ag027_hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027}))
    assert [(v.path.as_posix(), v.line) for v in ag027_hits] == [
        (abs_bridge_rel, 1),
        (comment_op_id_rel, 3),
        (comment_slot_rel, 2),
        (rel_bridge_rel, 1),
    ]

    comment_meta_rel = "mindie_agent/sim/schema/comment_meta_access.py"
    _write_module(
        tmp_path,
        comment_meta_rel,
        """class Software:
    @staticmethod
    def read_stage(stage):
        return stage.metadata

def bad(sw: Software):
    return (
        sw.
        # comment between dot and metadata
        metadata
    )
""",
    )
    ag026_hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG026}))
    assert [(v.path.as_posix(), v.line) for v in ag026_hits] == [(comment_meta_rel, 8)]
