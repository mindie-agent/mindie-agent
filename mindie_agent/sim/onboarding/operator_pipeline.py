# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scaffold, validate, benchmark, and certify Ascend operators and templates."""
from __future__ import annotations

import ast
import hashlib
import keyword
import math
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from textwrap import dedent
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.backends import ascend, parse_hardware
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafFamilyRegistry
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.observations.multilevel import SHA256_HEX_LENGTH
from mindie_agent.sim.optimization import dual_bound
from mindie_agent.sim.optimization.dual_bound import NS_PER_SECOND
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.templates import dsl_catalog
from mindie_agent.sim.templates.catlass_catalog import CatlassProblem
from mindie_agent.sim.templates.contracts import CatlassKernelSpec
from mindie_agent.sim.templates.registry import TemplateCatalog, builtin_template_catalog

from . import contracts
from .contracts import GateCheckOutcome, OperatorCliffParameters
from .profiler_normalizer import (
    acquire_stage3_observations,
    assign_plan_point_level,
    resolve_profiler_builder_strict,
)
from .whitebox_runner import score_sealed_gate_cases

if TYPE_CHECKING:
    from mindie_agent.sim.observations.acquisition import _LeaseValue
    from mindie_agent.sim.observations.multilevel import EvaluationRunner
    from mindie_agent.sim.prediction.runtime.engine_types import Event
    from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
    from mindie_agent.sim.templates.contracts import TemplateProgram

    from .profiler_normalizer import _Document, _DocumentDict, _ProfilerJson

_SCAFFOLD_LICENSE = """# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""

_FORBIDDEN_FAMILY_RE = re.compile(r"(?:arch22|arch35|cann|(?:^|_)(?:a2|a3|a5)(?:$|_))", re.IGNORECASE)
_ABI_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{3,}$")
_UPSTREAM_ABI_LINE_RE = re.compile(r"^\s*Upstream-ABI\s*:\s*([A-Za-z_][A-Za-z0-9_:.<>/-]*)\s*$")
_HEX_40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HEX_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ABI_GENERIC = frozenset({"v1", "v2", "v3", "v4", "legacy", "internal", "custom", "default", "none", "todo", "refactor", "fallback"})
_REQUIRED_FAMILY_FILES = ("__init__.py", "leaf.py")
_GIT_CAT_TIMEOUT_S = 15
_DEFAULT_PROBE_SKU, _DEFAULT_PROBE_SKU_A5 = "Ascend910B2", "Ascend950DT_9582"
_DEFAULT_PROBE_SHAPE = (1, 128)
_DEFAULT_TEMPLATE_DIM = 128
_MAX_STAGE_DEPTH = 16
_REGISTRATION_ANCHOR = "_DEFAULT_DESCRIPTORS = (\n"
_BUILTIN_FAMILIES_MODULE = "mindie_agent/sim/hub/leaf_registry.py"
_TEMPLATE_CATALOG_MODULE = "mindie_agent/sim/templates/registry.py"
_TEMPLATE_IDS_ANCHOR = '            return (*DSL_KERNEL_IDS, "fuse_region"'

def _render_source_refs_code(source_refs: Sequence[_Document]) -> str:
    contracts._require(bool(source_refs), "operator_scaffold_requires_source_refs")
    lines = ["SOURCES: tuple[SourceRef, ...] = ("]
    for ref in source_refs:
        repo, rev = str(ref.get("repository") or "").strip(), str(ref.get("revision") or "").strip()
        rpath, sha = str(ref.get("relative_path") or "").strip(), str(ref.get("source_sha256") or "").strip()
        if not repo or not _HEX_40_RE.fullmatch(rev) or not rpath or not _HEX_64_RE.fullmatch(sha):
            raise ModelingError(f"operator_scaffold_source_ref_invalid:{repo}:{rpath}")
        lines.extend(("    SourceRef(", f"        repository={repo!r},", f"        revision={rev!r},", f"        relative_path={rpath!r},", f"        source_sha256={sha.lower()!r},", "    ),"))
    lines.append(")")
    return "\n".join(lines)

_MAPPING_IMPORTS = "from __future__ import annotations\n\nfrom types import MappingProxyType\n\n"

_ABI_REGION_IMPORTS = """\
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, AbiSignatureRegistry
from mindie_agent.sim.ir.abi_derivation import derive_modeled_abi_invocation
from mindie_agent.sim.ir.feature_plan import SubgraphRegion
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError
"""

def _render_region_binder(family: str, upstream_abis: tuple[str, ...]) -> str:
    return dedent(f'''
        def bind_region(
            kernel: PhysicalKernelOp, upstream_abi: str, *,
            registry: AbiSignatureRegistry = DEFAULT_ABI_REGISTRY,
        ) -> tuple[SubgraphRegion, AbiInvocationSpec]:
            """Bind a compiled occurrence to the declared upstream ABI."""
            signature = resolve_captured_signature(registry, name=upstream_abi, op_type=upstream_abi)
            if signature is None:
                raise ModelingError(f"scaffold_abi_unregistered:{{upstream_abi}}")
            if upstream_abi not in {upstream_abis!r}:
                raise ModelingError(f"scaffold_abi_undeclared:{{upstream_abi}}")
            invocation = derive_modeled_abi_invocation(kernel, registry=registry).invocation
            if invocation.abi_id != signature.abi_id:
                raise ModelingError(f"scaffold_abi_mismatch:{{upstream_abi}}:{{invocation.abi_id}}")
            if invocation.status != "complete":
                raise ModelingError(f"scaffold_abi_incomplete:{{upstream_abi}}:{{invocation.status}}")
            op_id = kernel.occurrence_key[-1]
            region = SubgraphRegion(
                region_id=op_id,
                hook_id={family!r},
                op_ids=(op_id,),
                input_port_ids=tuple(f"{{op_id}}:{{port.name}}" for port in kernel.inputs),
                output_port_ids=tuple(f"{{op_id}}:{{port.name}}" for port in kernel.outputs),
            )
            return region, invocation
    ''')

def _scaffold_registration(root: Path, family: str, target_kind: Literal["operator_family", "template"],) -> tuple[Path, str] | None:
    """Wire a scaffold into an existing target checkout's production registry."""
    if target_kind == "operator_family":
        path = root / _BUILTIN_FAMILIES_MODULE
        anchor = _REGISTRATION_ANCHOR
        family_symbol = f"{family.upper()}_DESCRIPTOR"
        replacement = (f"from mindie_agent.sim.prediction.operators.{family} import {family_symbol}\n\n" f"{anchor}    {family_symbol},\n")
    else:
        path = root / _TEMPLATE_CATALOG_MODULE
        anchor = '        if tier == "K2":\n'
        family_symbol = f"template_id == {family!r}"
        replacement = (f'        if tier == "K3" and {family_symbol}:\n' f"            from .{family}_spec import enumerate_template_specs\n\n"
                       "            return enumerate_template_specs(problem, datapath, **options)\n" + anchor)
    if not path.is_file():
        return None
    source = path.read_text(encoding="utf-8")
    if family_symbol in source:
        return None
    if target_kind == "template":
        start = source.index("    def enumerate(")
        before, source = source[:start], source[start:]
    else:
        before = ""
    contracts._require(source.count(anchor) == 1, f"scaffold_registration_anchor_missing:{path.name}")
    if target_kind == "template":
        contracts._require(before.count(_TEMPLATE_IDS_ANCHOR) == 1, f"scaffold_template_ids_anchor_missing:{path.name}")
        before = before.replace(_TEMPLATE_IDS_ANCHOR, f"{_TEMPLATE_IDS_ANCHOR}, {family!r}", 1)
    return path, before + source.replace(anchor, replacement, 1)

def scaffold_operator(*, family: str, upstream_abi_arch22: str, upstream_abi_arch35: str,
    source_refs: Sequence[_Document], target_root: str | Path, target_kind: Literal["operator_family", "template"] = "operator_family",
    profiler_builder: str = "", tile_dim: int = contracts.DEFAULT_TILE_DIM, overwrite: bool = False, scaffold_test: bool = True,) -> _DocumentDict:
    """Stage 1A: Scaffold a governed operator family package or template skeleton."""
    contracts._require(not (not family or not family.isidentifier() or keyword.iskeyword(family)), f"operator_family_identifier_invalid:{family}")
    contracts._require(not _FORBIDDEN_FAMILY_RE.search(family), f"operator_family_forbidden_hardware_token:{family}")
    if type(tile_dim) is not int or tile_dim <= 0:
        raise ModelingError(f"operator_scaffold_tile_dim_invalid:{tile_dim}")
    contracts._require(target_kind in {"operator_family", "template"}, f"operator_scaffold_target_kind_invalid:{target_kind}")
    for lbl, abi in (("arch22", upstream_abi_arch22), ("arch35", upstream_abi_arch35)):
        contracts._require(not (not abi or not _ABI_SYMBOL_RE.fullmatch(abi) or abi.lower() in _ABI_GENERIC), f"operator_upstream_abi_invalid:{lbl}:{abi}")
    builder_name = (profiler_builder or family).strip()
    root = Path(target_root).resolve()
    src_block = _render_source_refs_code(source_refs)
    if target_kind == "template":
        rel_target = f"mindie_agent/sim/templates/{family}_spec.py"
        files_to_write: dict[Path, str] = {root / rel_target: (f'"""Governed template specification for ``{family}``.\n\nUpstream-ABI: {upstream_abi_arch35}\n\n'
                f"[Role] Declare pinned provenance, ``TILING_AXES``, ``SemanticWorkItem``, and ``TensorRangeObligation`` for ``{family}``.\n"
                "[Invariants] Verified SourceRef provenance.\n[Timeouts & Locks] Deterministic; no locks.\n[Side-Effect Policy] Zero side effects.\n\"\"\"\n"
                + _MAPPING_IMPORTS + _ABI_REGION_IMPORTS +
                "from mindie_agent.sim.schema.datapath import SourceRef\nfrom mindie_agent.sim.templates.contracts import SemanticWorkItem, TensorRangeObligation\n\n"
                f"TARGET_BACKEND = 'ascend'\nUPSTREAM_ABI = {upstream_abi_arch35!r}\nPROFILER_BENCH_BUILDER = {builder_name!r}\n"
                f"TILING_AXES = MappingProxyType(dict(tile_dims=({tile_dim},)))\n{src_block}\n" + _render_region_binder(family, (upstream_abi_arch35,)) +
                "\n\ndef build_template_obligations(problem: object) -> tuple[tuple[SemanticWorkItem, ...], tuple[TensorRangeObligation, ...]]:\n"
                f"    del problem\n    raise ModelingError('scaffold_semantic_work_required:{family}')\n"
                "\n\ndef enumerate_template_specs(problem, datapath, **options):\n" "    del datapath, options\n    build_template_obligations(problem)\n"
                f"    raise ModelingError('scaffold_template_lowering_required:{family}')\n")}
    else:
        rel_target = f"mindie_agent/sim/prediction/operators/{family}"
        pkg = root / rel_target

        descriptor = family.upper() + "_DESCRIPTOR"
        files_to_write = {pkg / "__init__.py": (f'"""Track A descriptor for {family}."""\n\n' f"from .leaf import {descriptor} as {descriptor}\n"), pkg / "leaf.py": (
                f'"""Typed {family} leaf and pinned upstream provenance."""\n\n' + _MAPPING_IMPORTS + _ABI_REGION_IMPORTS
                + "from mindie_agent.sim.ir import ResolvedHardwareEnv\n" + "from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor\n"
                + "from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram\n" + "from mindie_agent.sim.schema.datapath import SourceRef\n"
                + "from mindie_agent.sim.templates.contracts import SemanticWorkItem, TensorRangeObligation\n\n"
                + f"TARGET_BACKEND = 'ascend'\nUPSTREAM_ABI_ARCH22 = {upstream_abi_arch22!r}\n"
                + f"UPSTREAM_ABI_ARCH35 = {upstream_abi_arch35!r}\n" + f"PROFILER_BENCH_BUILDER = {builder_name!r}\n"
                + f"TILING_AXES = MappingProxyType(dict(tile_dims=({tile_dim},)))\n{src_block}\n"
                + _render_region_binder(family, (upstream_abi_arch22, upstream_abi_arch35)) + "\n\nclass Physics:\n"
                + "    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, /) -> LeafExecutionProgram:\n"
                + f"        raise NotImplementedError('scaffold_operator_lowering_required:{family}')\n\n" + f"{descriptor} = LeafKernelDescriptor(\n"
                + f"    {family!r}, frozenset(), frozenset({(upstream_abi_arch22, upstream_abi_arch35)!r}), Physics(),\n"
                + "    upstream_sources=tuple(source.relative_path for source in SOURCES),\n)\n"),}
    test_rel = f"tests/operators/test_{family}.py"
    if scaffold_test:
        module = (rel_target.removesuffix(".py").replace("/", ".") if target_kind == "template" else f"{rel_target.replace('/', '.')}.leaf")
        files_to_write[root / test_rel] = dedent(f'''\
            """Check the generated {family} tiling declaration."""
            import pytest
            from {module} import TILING_AXES
            from mindie_agent.sim.onboarding import TilingAxes
            pytestmark = pytest.mark.tier0

            def test_{family}_tiling_axes() -> None:
                axes = TilingAxes(**TILING_AXES)
                assert axes.tile_dims == ({tile_dim},)
        ''')
    if not overwrite:
        existing = [str(p.relative_to(root)) for p in files_to_write if p.exists()]
        if existing:
            raise ModelingError(f"operator_scaffold_files_exist:{','.join(existing)}")
    registration = _scaffold_registration(root, family, target_kind)
    written = []
    for path, content in files_to_write.items():
        contracts.write_atomic_bytes(path, (_SCAFFOLD_LICENSE + content).encode("utf-8"))
        written.append(str(path.relative_to(root)))
    if registration is not None:
        path, content = registration
        contracts.write_atomic_bytes(path, content.encode("utf-8"))
        written.append(str(path.relative_to(root)))
    return {"stage": "scaffold", "ok": True, "status": "requires_implementation", "family": family, "target_kind": target_kind, "package_rel": rel_target, "files_written": sorted(written), "taxonomy_snippet": f'[[module]]\npath = "operators/test_{family}.py"\ntier = "tier0"\nowns = ["{rel_target}"]\n'}
def _eval_str(node: ast.AST | None, consts: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lo, hi = _eval_str(node.left, consts), _eval_str(node.right, consts)
        return (lo + hi) if (lo is not None and hi is not None) else None
    return None
def _has_not_implemented_stub(fn_node: ast.AST) -> bool:
    for inner in ast.walk(fn_node):
        if isinstance(inner, ast.Raise) and inner.exc is not None:
            ex = inner.exc
            ename = ex.id if isinstance(ex, ast.Name) else (ex.func.id if isinstance(ex, ast.Call) and isinstance(ex.func, ast.Name) else "")
            if ename == "NotImplementedError":
                return True
            match ex:
                case ast.Call(func=ast.Name(id="ModelingError"), args=[first, *_]):
                    message = _eval_str(first, {})
                    if message and message.startswith("scaffold_") and "_required:" in message:
                        return True
    return False

_SOURCE_REF_FIELDS = ("repository", "revision", "relative_path", "source_sha256")

def _assignment_names(node: ast.stmt) -> tuple[str, ...]:
    if isinstance(node, ast.Assign):
        return tuple(target.id for target in node.targets if isinstance(target, ast.Name))
    return (node.target.id,) if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else ()
def _walk_file_ast_nodes(f: Path, tree: ast.Module, shared: Mapping[str, str], symbols: set[str], refs: list[dict[str, str]], viols: list[str],) -> None:
    """Collect symbol references, SourceRef calls, and unimplemented stubs from one file AST."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            symbols.add(n.id)
        elif isinstance(n, ast.Attribute):
            symbols.add(n.attr)
        elif isinstance(n, ast.ImportFrom):
            symbols.update(alias.name for alias in n.names)
        elif isinstance(n, ast.Call):
            fn = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
            if fn in {"SourceRef", "TemplateSourceRef"}:
                values = {_SOURCE_REF_FIELDS[i]: _eval_str(arg, shared) for i, arg in enumerate(n.args[:len(_SOURCE_REF_FIELDS)])}
                overrides = {kw.arg: _eval_str(kw.value, shared) for kw in n.keywords if kw.arg}
                values.update({key: value for key, value in overrides.items() if value})
                refs.append({"file": f.name, **{name: values.get(name) or "" for name in _SOURCE_REF_FIELDS}})
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_not_implemented_stub(n):
            viols.append(f"operator_target_unimplemented_stub:{f.name}:{n.name}")
def _scan_ast_files(files: Sequence[Path], *, is_pkg: bool) -> tuple[dict[str, str], list[dict[str, str]], set[str], str, list[str]]:
    abis: dict[str, str] = {}
    refs: list[dict[str, str]] = []
    symbols: set[str] = set()
    shared: dict[str, str] = {}
    viols: list[str] = []
    trees = [(f, ast.parse(f.read_text(encoding="utf-8"), filename=str(f))) for f in files]
    for _file, tree in trees:
        for stmt in tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and (value := _eval_str(stmt.value, shared)) is not None:
                shared.update(dict.fromkeys(_assignment_names(stmt), value))
    for f, tree in trees:
        top = {name for stmt in tree.body for name in _assignment_names(stmt)}
        top.update(stmt.name for stmt in tree.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
        _walk_file_ast_nodes(f, tree, shared, symbols, refs, viols)
        docstring: str | None = ast.get_docstring(tree)
        abi = ""
        for line in (docstring or "").splitlines():
            if (match := _UPSTREAM_ABI_LINE_RE.match(line)) is not None:
                symbol: str = match.group(1)
                abi = symbol.strip()
                break
        if is_pkg and f.name == "leaf.py":
            for arch in ("ARCH22", "ARCH35"):
                name = f"UPSTREAM_ABI_{arch}"
                if name in top and shared.get(name):
                    abis[f"{f.name}:{arch.lower()}"] = shared[name]
                else:
                    viols.append(f"missing_upstream_abi_header:{f.name}:{arch.lower()}")
            if "SOURCES" not in top and not any(r["file"] == f.name for r in refs):
                viols.append(f"missing_sources_declaration:{f.name}")
        elif not is_pkg:
            if not abi:
                viols.append(f"missing_upstream_abi_header:{f.name}")
            else:
                abis[f.name] = abi
            if "SOURCES" not in top and not any(r["file"] == f.name for r in refs):
                viols.append(f"missing_sources_declaration:{f.name}")
    return abis, refs, symbols, shared.get("PROFILER_BENCH_BUILDER", ""), viols
def _probe_geometry(sku: str) -> Geometry:
    die = parse_hardware(ascend({"sku": sku, "num_devices": 1})).dies[0]
    return Geometry(compute_units=die.compute_units, resource_units=dict(die.resource_units), buffers=dict(die.buffers),
                    buffer_units=dict(die.buffer_units), rates=dict(die.rates), compute_peaks=dict(die.compute_peaks),
                    compute_arch=die.compute_arch, datapath=datapath_for_die(die))
_NodeT = TypeVar("_NodeT")

@runtime_checkable
class _StageWork(Protocol):
    @property
    def work(self) -> Mapping[str, float] | None: ...
@runtime_checkable
class _NamedStage(_StageWork, Protocol):
    name: str
    after: Sequence[str] | None
@runtime_checkable
class _ExecutableStage(_StageWork, Protocol):
    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event: ...
@runtime_checkable
class _StageLatency(Protocol):
    latency: float | None
@runtime_checkable
class _StageName(Protocol):
    name: str
@runtime_checkable
class _StageAfter(Protocol):
    after: Sequence[str] | None
@runtime_checkable
class _StageGroup(Protocol):
    stages: Sequence[TemplateProgram] | None
@runtime_checkable
class _PhaseCount(Protocol):
    count: int | None
@runtime_checkable
class _Phase(_StageGroup, _PhaseCount, Protocol): ...
@runtime_checkable
class _PhasedProgram(Protocol):
    phases: Sequence[_StageGroup] | None
    setup: Sequence[TemplateProgram] | None
    drain: Sequence[TemplateProgram] | None
@runtime_checkable
class _ProgramChild(Protocol):
    program: TemplateProgram | None
@runtime_checkable
class _IndexedPanels(Protocol):
    indexed_panels: int | None
    index_of: Callable[[int], tuple[int, ...]] | None
@runtime_checkable
class _Residues(Protocol):
    residue_stages: Sequence[_Residue] | None
@runtime_checkable
class _Setup(Protocol):
    setup: Sequence[TemplateProgram] | None
@runtime_checkable
class _Drain(Protocol):
    drain: Sequence[TemplateProgram] | None
@runtime_checkable
class _Branches(Protocol):
    branches: Sequence[TemplateProgram] | None
@runtime_checkable
class _Programs(Protocol):
    programs: Sequence[TemplateProgram] | None
@runtime_checkable
class _Phases(Protocol):
    phases: Sequence[_StageGroup] | None
@runtime_checkable
class _Placed(Protocol):
    placed: TemplateProgram | None
@runtime_checkable
class _Inner(Protocol):
    inner: TemplateProgram | None
@runtime_checkable
class _Body(Protocol):
    body: TemplateProgram | None
@runtime_checkable
class _Template(Protocol):
    template: TemplateProgram | None

@dataclass(frozen=True, slots=True)
class _ScopedStage:
    stage: _StageWork
    scope: tuple[str | int, ...] = ()
    repeat: int = 1
def _program_child(node: _NodeT) -> TemplateProgram | None:
    return node.program if isinstance(node, _ProgramChild) else None

_ChildT = TypeVar("_ChildT")
_Residue: TypeAlias = "Sequence[TemplateProgram] | TemplateProgram"


def _stage_sequence(value: Sequence[_ChildT] | None) -> TypeGuard[Sequence[_ChildT]]:
    return isinstance(value, (tuple, list))
def _residue_group(group: _Residue) -> TypeGuard[Sequence[TemplateProgram]]:
    return isinstance(group, (tuple, list))
def _phase_residues(phase: _NodeT) -> Sequence[_Residue] | None:
    return phase.residue_stages if isinstance(phase, _Residues) else None
def _collect_phase_stages(ph: _NodeT, depth: int, scope: tuple[str | int, ...], repeat: int, offset: int = 0) -> tuple[list[_ScopedStage], int]:
    cnt = int((ph.count or 0) if isinstance(ph, _PhaseCount) else 1)
    if cnt <= 0:
        return [], 0
    found: list[_ScopedStage] = []
    res = _phase_residues(ph)
    if _stage_sequence(res) and res:
        period = len(res)
        q, rem = divmod(cnt, period)
        for r, grp in enumerate(res):
            r_cnt = q + (1 if ((r - offset) % period) < rem else 0)
            if r_cnt > 0:
                children = grp if _residue_group(grp) else (grp,)
                for c in children:
                    found.extend(_collect_stages(c, depth + 1, (*scope, "residue", r), repeat * r_cnt))
    elif isinstance(ph, _StageGroup) and _stage_sequence(stages := ph.stages):
        for c in stages:
            found.extend(_collect_stages(c, depth + 1, (*scope, "phase"), repeat * cnt))
    return found, cnt
def _indexed_panels(node: _NodeT) -> _IndexedPanels | None:
    return node if isinstance(node, _IndexedPanels) else None
def _collect_stages(obj: _NodeT, depth: int = 0, scope: tuple[str | int, ...] = (), repeat: int = 1) -> list[_ScopedStage]:
    if obj is None or depth > _MAX_STAGE_DEPTH or repeat <= 0 or isinstance(obj, (tuple, list, dict, str, bytes, int, float)):
        return []
    found: list[_ScopedStage] = []
    match obj:
        case _NamedStage():
            found.append(_ScopedStage(obj, scope, repeat))
            child = _program_child(obj)
            return found if child is None else [*found, *_collect_stages(child, depth + 1, (*scope, "sub"), repeat)]
        case _PhasedProgram():
            for attr, children in (("setup", obj.setup), ("drain", obj.drain)):
                for c in children or ():
                    found.extend(_collect_stages(c, depth + 1, (*scope, attr), repeat))
            indexed = _indexed_panels(obj)
            if indexed is not None and indexed.indexed_panels is not None and callable(index_of := indexed.index_of):
                phases = obj.phases
                assert phases is not None
                counts: dict[tuple[int, int], int] = {}
                residues: dict[int, Sequence[Sequence[TemplateProgram] | TemplateProgram]] = {}
                for i in range(int(indexed.indexed_panels)):
                    pid = int(index_of(i)[0])
                    ph = phases[pid]
                    res = _phase_residues(ph)
                    key = (pid, i % len(res) if res else -1)
                    counts[key] = counts.get(key, 0) + 1
                    if res:
                        residues[pid] = res
                for (pid, r), r_cnt in counts.items():
                    grp = residues[pid][r] if r >= 0 else phases[pid].stages
                    if not isinstance(grp, Sequence):
                        raise TypeError("indexed_operator_phase_requires_stage_sequence")
                    for c in grp:
                        found.extend(_collect_stages(c, depth + 1, (*scope, "phases", pid, "residue" if r >= 0 else "phase", r), repeat * r_cnt))
                return found
            offset = 0
            for pidx, ph in enumerate(obj.phases or ()):
                p_found, cnt = _collect_phase_stages(ph, depth + 1, (*scope, "phases", pidx), repeat, offset)
                found.extend(p_found)
                offset += cnt
            return found
        case _Phase():
            return _collect_phase_stages(obj, depth, scope, repeat)[0]
    for attr in ("stages", "setup", "drain", "branches", "phases", "programs"):
        match attr, obj:
            case (("stages", _StageGroup(stages=group)) | ("setup", _Setup(setup=group)) | ("drain", _Drain(drain=group))
                  | ("branches", _Branches(branches=group)) | ("phases", _Phases(phases=group)) | ("programs", _Programs(programs=group))):
                if _stage_sequence(group):
                    for idx, member in enumerate(group):
                        child_scope = (*scope, attr) if attr in ("stages", "setup", "drain") else (*scope, attr, idx)
                        found.extend(_collect_stages(member, depth + 1, child_scope, repeat))
    for attr in ("placed", "program", "inner", "body", "template"):
        match attr, obj:
            case (("placed", _Placed(placed=sub)) | ("program", _ProgramChild(program=sub)) | ("inner", _Inner(inner=sub))
                  | ("body", _Body(body=sub)) | ("template", _Template(template=sub))) if sub is not None and sub is not obj:
                found.extend(_collect_stages(sub, depth + 1, (*scope, attr), repeat))
    match obj:
        case _ExecutableStage() if not found and callable(obj.start):
            found.append(_ScopedStage(obj, scope, repeat))
    return found

_STAGE_RESOURCE_ALIASES: Mapping[str, str] = {"hbm_bytes": "hbm", "mte2_bytes": "mte2_aiv", "mte2": "mte2_aiv", "mte3_bytes": "mte3", "vector_ops": "vector",}

def _resolve_stage_resource(raw_name: str, rates: Mapping[str, float], peaks: Mapping[str, float],) -> tuple[str, float]:
    rk = str(raw_name)
    alias_rk = _STAGE_RESOURCE_ALIASES.get(rk, rk)
    if rk in rates:
        return rk, float(rates[rk] or 0.0)
    if alias_rk in rates:
        return alias_rk, float(rates[alias_rk] or 0.0)
    if rk in peaks:
        return "cube", float(peaks[rk] or 0.0)
    return ("cube", float(peaks.get(rk.split(":", 1)[-1], peaks.get("bf16", 0.0)) or 0.0)) if rk.startswith("cube") else (alias_rk, 0.0)
def _certify_stages_dual_bound(stages: Sequence[_ScopedStage | _StageWork], geom: Geometry) -> tuple[bool, int, str]:
    rates, peaks = dict(geom.rates), dict(geom.compute_peaks)
    res_exact_ns: dict[str, Fraction] = {}
    quanta: list[int] = []
    scope_name_idx: dict[tuple[tuple[str | int, ...], str], int] = {}
    edges: list[dual_bound.DagEdge] = []
    unresolved_deps: list[tuple[int, tuple[str | int, ...], str]] = []
    has_executable_work = False
    for item in stages:
        st, scope, rep = (item.stage, item.scope, item.repeat) if isinstance(item, _ScopedStage) else (item, (), 1)
        if rep <= 0:
            continue
        match st:
            case _StageLatency(latency=latency) if latency is not None:
                lat_ms = float(latency)
            case _:
                lat_ms = 0.0
        if not math.isfinite(lat_ms) or lat_ms < 0.0:
            return False, 0, "resolved_stage_latency_invalid"
        st_exact_ns = Fraction(lat_ms) * contracts.NS_PER_MS if lat_ms > 0.0 else Fraction(0)
        if lat_ms > 0.0:
            has_executable_work = True
        wmap = st.work
        if isinstance(wmap, Mapping):
            for rn, amt_raw in wmap.items():
                amt = float(amt_raw)
                if amt <= 0.0:
                    continue
                if not math.isfinite(amt):
                    return False, 0, f"resolved_stage_work_invalid:{rn}"
                canon_rk, rate = _resolve_stage_resource(str(rn), rates, peaks)
                if rate <= 0.0 or not math.isfinite(rate):
                    return False, 0, f"resolved_stage_resource_rate_missing:{rn}"
                has_executable_work = True
                dur_ns = Fraction(amt) * NS_PER_SECOND / Fraction(rate)
                res_exact_ns[canon_rk] = res_exact_ns.get(canon_rk, Fraction(0)) + dur_ns * rep
                if dur_ns > st_exact_ns:
                    st_exact_ns = dur_ns
        idx = len(quanta)
        quanta.append(dual_bound.inward_floor_ns(st_exact_ns))
        for dep in ((st.after if isinstance(st, _StageAfter) else None) or ()):
            dname = str(dep)
            if (scope, dname) in scope_name_idx and scope_name_idx[(scope, dname)] != idx:
                edges.append(dual_bound.DagEdge(scope_name_idx[(scope, dname)], idx, 0))
            else:
                unresolved_deps.append((idx, scope, dname))
        scope_name_idx[(scope, str(st.name if isinstance(st, _StageName) else f"s{idx}"))] = idx
    if not quanta or not has_executable_work:
        return False, 0, "resolved_operator_program_zero_executable_events"
    for dst, scope, dname in unresolved_deps:
        if (scope, dname) in scope_name_idx and scope_name_idx[(scope, dname)] != dst:
            edges.append(dual_bound.DagEdge(scope_name_idx[(scope, dname)], dst, 0))
    gwork = tuple(sorted(dual_bound.inward_floor_ns(total_ns) for total_ns in res_exact_ns.values())) if res_exact_ns else (max(quanta),)
    prog, dag = dual_bound.ResourceChoiceProgram(len(gwork), gwork, ()), dual_bound.EventDagSpec(tuple(quanta), tuple(edges))
    cert, _ = dual_bound.certify_lower_bound(prog, dag)
    if not dual_bound.check_optimality_certificate(prog, dag, cert) or cert.l_star_lean_ns < 0:
        return False, int(cert.l_star_lean_ns), "lean_optimality_certificate_rejected"
    return True, int(cert.l_star_lean_ns), "verified"
@runtime_checkable
class _LeafWithReferenceProbe(Protocol):
    def reference_probe(self, hw: ResolvedHardwareEnv, /) -> PhysicalKernelOp: ...
def _verify_sim_owner(is_pkg: bool, target_path: Path, family: str, template_id: str, family_registry: LeafFamilyRegistry | None,
    template_catalog: TemplateCatalog | None, abis: Mapping[str, str]) -> tuple[bool, _DocumentDict, list[str]]:
    if is_pkg:
        registry = family_registry or DefaultLeafFamilyRegistry()
        match = registry.descriptor_for_family(family)
        detail: _DocumentDict = {"owner": "leaf_registry", "checked": True, "matched": match.found, "lowered": False}
        if not match.found:
            return False, detail, [f"sim_registry_unmatched:{family}"]
        descriptor = match.value
        kernel = descriptor.kernel
        if not isinstance(kernel, _LeafWithReferenceProbe):
            return False, detail, [f"sim_leaf_reference_probe_required:{family}"]
        proofs: list[_DocumentDict] = []
        violations: list[str] = []
        for sku in (_DEFAULT_PROBE_SKU, _DEFAULT_PROBE_SKU_A5):
            hw = resolve_hardware_env(sku)
            try:
                physical = kernel.reference_probe(hw)
                if not isinstance(physical, PhysicalKernelOp):
                    raise ModelingError("sim_leaf_probe_requires_physical_operator")
                contracts._require(registry.lookup(physical) is descriptor, "sim_leaf_probe_owner_mismatch")
                abi = physical.validate_executable_abi()
                contracts._require(abi.aclnn_symbol in abis.values(), f"sim_leaf_probe_abi_undeclared:{abi.aclnn_symbol}")
                program = descriptor.kernel.build_program(physical, hw)
                proofs.append({"sku": sku, "soc_arch": hw.soc_arch, "resolved_implementation": abi.implementation_id,
                               "lean_lower_bound_ns": dual_bound.inward_floor_ns(Fraction(str(program.floor.minimum_ms)) * 1_000_000)})
            except (ModelingError, NotImplementedError) as exc:
                violations.append(f"sim_leaf_probe_failed:{family}:{sku}:{exc}")
        detail.update(lowered=not violations, architecture_proofs=proofs, owned_implementation_ids=sorted(descriptor.owned_implementation_ids))
        return not violations, detail, violations
    cat = template_catalog or builtin_template_catalog()
    k2, k3 = set(cat.ids("K2")), set(cat.ids("K3"))
    req_id = template_id.strip() or family
    if req_id not in (k2 | k3):
        return False, {"owner": "builtin_template_catalog", "checked": True, "matched": False, "lowered": False}, [f"template_catalog_unregistered:{req_id}"]
    tier: Literal["K2", "K3"] = "K2" if req_id in k2 else "K3"
    if template_catalog is None:
        from mindie_agent.sim.templates import catlass_catalog, catlass_lower
        modules = (catlass_catalog, catlass_lower) if tier == "K2" else (dsl_catalog,)
        owners = set()
        for module in modules:
            module_path = module.__file__
            assert module_path is not None
            owners.add(Path(module_path).resolve())
        if target_path not in owners:
            return False, {"owner": "builtin_template_catalog", "checked": True, "matched": False, "lowered": False}, [f"template_id_not_owned_by_target:{req_id}:{target_path.name}"]
    problem = CatlassProblem(_DEFAULT_TEMPLATE_DIM, _DEFAULT_TEMPLATE_DIM, _DEFAULT_TEMPLATE_DIM) if tier == "K2" else None
    probe_skus = (_DEFAULT_PROBE_SKU, _DEFAULT_PROBE_SKU_A5) if tier == "K2" else (_DEFAULT_PROBE_SKU_A5,)
    probe_errors: list[str] = []
    for sku in probe_skus:
        geom = _probe_geometry(sku)
        dp = geom.datapath
        assert dp is not None
        try:
            probe = problem if problem is not None else dsl_catalog.reference_probe_problem(req_id)
            specs = tuple(cat.enumerate(tier, probe, dp, template_id=Slot.of(req_id)))
            if not specs:
                continue
            if tier == "K3":
                return True, {"owner": "builtin_template_catalog", "checked": True, "matched": True, "tier": "K3",
                              "template_id": req_id, "lowered": False, "verification": "reference_enumeration_only"}, []
            spec = specs[0]
            if not isinstance(spec, CatlassKernelSpec) or problem is None:
                raise ModelingError(f"template_tier_spec_mismatch:{tier}:{type(spec).__name__}")
            low = cat.lower(tier, spec, problem, dp)
            lowered_program = _program_child(low) if isinstance(low, _ProgramChild) else low
            ok_l, l_star, reason = _certify_stages_dual_bound(_collect_stages(lowered_program), geom)
            return ok_l, {"owner": "builtin_template_catalog", "checked": True, "matched": True, "tier": tier, "template_id": req_id, "lowered": ok_l, "lean_lower_bound_ns": l_star, "lean_status": reason}, ([] if ok_l else [f"template_lower_verification_failed:{req_id}:{reason}"])
        except TimeoutError:
            raise
        except ModelingError as exc:
            probe_errors.append(f"template_probe_failed:{req_id}:{sku}:{exc}")
    return False, {"owner": "builtin_template_catalog", "checked": True, "matched": True, "lowered": False}, probe_errors or [f"template_enumeration_empty:{req_id}"]
def _read_document(source: str | Path | _Document) -> _Document:
    return _document(contracts.read_bounded_json(source)) if isinstance(source, (str, Path)) else source
def _is_document(value: _ProfilerJson) -> TypeGuard[_Document]:
    return isinstance(value, Mapping)
def _document(value: _ProfilerJson) -> _Document:
    if not _is_document(value):
        raise TypeError("onboarding_expected_mapping")
    return value
def _document_rows(value: _ProfilerJson) -> list[_Document]:
    return [_document(row) for row in _wire_items(value)]
def _wire_items(value: _ProfilerJson) -> Sequence[_ProfilerJson]:
    if isinstance(value, Sequence):
        return value
    if _is_document(value):
        return tuple(value)
    raise TypeError("onboarding_expected_iterable")

def validate_operator_contract(*, target_path: str | Path, repo_root: str | Path | None = None, refs_root: str | Path | None = None,
    repo_map: Mapping[str, str | Path] | None = None, profiler_root: str | Path | None = None,
    profiler_family: str = "", profiler_recipe: str = "", profiler_impl: str = "", template_id: str = "",
    family_registry: LeafFamilyRegistry | None = None, template_catalog: TemplateCatalog | None = None, require_sim_owner: bool = True, require_taxonomy: bool = True,
    require_profiler_builder: bool = True, require_tiling_axes: bool = True, require_mounted_refs: bool = False,) -> _DocumentDict:
    """Stage 1B: Validate ABI, SourceRef Git blob SHAs, Sim/Profiler owners, obligations, and taxonomy."""
    root = contracts.resolve_repo_root(repo_root)
    raw_t = Path(target_path)
    target = (raw_t if raw_t.is_absolute() else (root / raw_t)).resolve()
    contracts._require(bool(target.exists()), f"operator_target_not_found:{target}")
    is_pkg = target.is_dir()
    family = target.name if is_pkg else target.stem.removesuffix("_spec")
    viols: list[str] = []
    if is_pkg:
        files = [target / fn for fn in _REQUIRED_FAMILY_FILES if (target / fn).is_file()]
        viols.extend(f"missing_required_family_file:{fn}" for fn in _REQUIRED_FAMILY_FILES if not (target / fn).is_file())
    else:
        files = [target]
    abis, refs, symbols, decl_builder, ast_v = _scan_ast_files(files, is_pkg=is_pkg)
    viols.extend(ast_v)
    has_sem, has_obl, has_axes = "SemanticWorkItem" in symbols, "TensorRangeObligation" in symbols, "TilingAxes" in symbols or "TILING_AXES" in symbols
    if not has_sem:
        viols.append("missing_semantic_work_item_declaration")
    if not has_obl:
        viols.append("missing_tensor_range_obligation_declaration")
    if require_tiling_axes and not has_axes:
        viols.append("missing_tiling_axes_declaration")
    r_root = Path(refs_root).resolve() if refs_root is not None else None
    r_map = {str(k): Path(v).resolve() for k, v in (repo_map or {}).items()}
    if not refs:
        viols.append("source_ref_missing")
    verified_blob_count = 0
    verified_source_files: set[str] = set()
    for ref in refs:
        repo, rev, rel, exp_sha = ref["repository"], ref["revision"], ref["relative_path"], ref["source_sha256"].lower()
        if not repo or len(rev) < contracts.HEX_COMMIT_LEN or not rel or rel.startswith("/") or len(exp_sha) != SHA256_HEX_LENGTH:
            viols.append(f"source_ref_invalid:{ref['file']}")
            continue
        rdir = r_map.get(repo) or r_map.get(repo.rsplit("/", 1)[-1]) or (next((r_root / c for c in (repo, repo.rsplit("/", 1)[-1]) if (r_root / c).exists()), None) if r_root else None)
        if rdir is None:
            if r_root is not None or r_map or require_mounted_refs:
                viols.append(f"source_repo_not_mounted:{repo}")
            continue
        try:
            done = run_owned(ProcessSpec(("git", "-C", str(rdir), "cat-file", "-p", f"{rev}:{rel}"), Deadline.from_timeout(_GIT_CAT_TIMEOUT_S),))
        except TimeoutError:
            raise
        except OSError as exc:
            viols.append(f"git_cat_file_error:{repo}:{exc}")
            continue
        if done.timed_out:
            raise TimeoutError(f"git_cat_file_timeout:{repo}:{rel}")
        if done.exit_code != 0 or done.stdout_truncated or hashlib.sha256(done.stdout).hexdigest() != exp_sha:
            viols.append(f"source_sha256_mismatch:{repo}:{rel}")
        else:
            verified_blob_count += 1
            verified_source_files.add(ref["file"])
    all_blobs_ok = bool(refs) and verified_blob_count == len(refs)
    shared_abi = len(abis) != len(set(abis.values()))
    abi_source_files = {name.partition(":")[0] for name in abis}
    if shared_abi and (not all_blobs_ok or abi_source_files - verified_source_files):
        viols.append("shared_operator_abi_requires_verified_source_per_architecture")
    requires_implementation = any(error.startswith("operator_target_unimplemented_stub:") for error in ast_v)
    sim_disp: _DocumentDict = {"checked": False, "matched": False, "lowered": False, "lean_status": "skipped"}
    if (require_sim_owner or shared_abi) and not requires_implementation:
        _ok_s, sim_disp, s_v = _verify_sim_owner(is_pkg, target, family, template_id, family_registry, template_catalog, abis)
        viols.extend(s_v)
    prof_disp: _DocumentDict = {"checked": False, "verified": False}
    if require_profiler_builder and not requires_implementation:
        pfam, prec = profiler_family or family, profiler_recipe or decl_builder or family
        pimpl = profiler_impl or next(iter(abis.values()), "")
        try:
            bname, r_abi = resolve_profiler_builder_strict(pfam, prec, pimpl, profiler_root=profiler_root)
            prof_disp = {"checked": True, "verified": True, "builder": bname, "resolved_abi": r_abi}
            if abis and r_abi and r_abi not in set(abis.values()):
                viols.append(f"profiler_abi_mismatch:resolved={r_abi}:declared={sorted(abis.values())}")
        except ModelingError as exc:
            prof_disp = {"checked": True, "verified": False, "error": str(exc)}
            viols.append(str(exc))
    tax_info: _DocumentDict = {"checked": False, "registered": False}
    if require_taxonomy:
        t_rel = str(target.relative_to(root)) if target.is_relative_to(root) else str(target_path)
        tax_f = root / "tests" / "TAXONOMY.toml"
        reg_ok, reg_det = False, "taxonomy_toml_missing"
        if tax_f.is_file():
            parsed: _DocumentDict = tomllib.loads(tax_f.read_text(encoding="utf-8"))
            for mod in _wire_items(parsed.get("module", ())):
                if _is_document(mod):
                    mpath = str(mod.get("path") or "")
                    owns = [str(o).rstrip("/") for o in _wire_items(mod.get("owns", ()))]
                    if any(t_rel.rstrip("/") == o or t_rel.rstrip("/").startswith(o + "/") for o in owns) or f"test_{family}.py" in mpath:
                        reg_ok = (root / "tests" / mpath).is_file()
                        reg_det = mpath if reg_ok else f"taxonomy_module_missing_on_disk:{mpath}"
                        break
            else:
                reg_det = f"taxonomy_registration_missing:{t_rel}"
        tax_info = {"checked": True, "registered": reg_ok, "detail": reg_det}
        if not reg_ok:
            viols.append(reg_det)
    if r_root is not None and (root / "scripts" / "check_template_provenance.py").is_file():
        prov_gate = contracts.run_template_provenance_gate(repo_root=root, refs_root=r_root, repo_map=r_map or None)
        if not prov_gate.passed:
            viols.append(f"template_provenance_gate_failed:{prov_gate.detail}")
    ok = not viols
    out: _DocumentDict = {"stage": "validate-contract", "ok": ok, "status": "requires_implementation" if requires_implementation else "pass" if ok else "fail",
        "family": family, "upstream_abis": abis, "source_blobs_verified": all_blobs_ok,
        "semantic_work_declared": has_sem, "tensor_obligations_declared": has_obl, "tiling_axes_declared": has_axes,
        "sim_owner_dispatch": sim_disp, "profiler_builder": prof_disp, "taxonomy": tax_info, "violations": viols,}
    contracts.assert_sanitized_payload(out, field_name="operator_contract_report")
    return out

def generate_operator_cliff_plan(*, operator_id: str, family: str, sku: str, tile_dim: int, core_count: int, l2_bytes: int,
    bytes_per_token: int = 0, topk_threshold: int | None = None, context_min: int = contracts.CONTEXT_MIN_TOKENS, context_max: int = contracts.CONTEXT_MAX_TOKENS,
    campaign_id: str = "onboard-op", plan_out: str | Path | None = None, local_kv_heads: int = 1,) -> _DocumentDict:
    """Stage 2: Synthesize disjoint Anchor + Off-Grid Cliff + ABI-rejection plan for an operator."""
    plan: _DocumentDict = contracts.synthesize_operator_cliff_plan(
        OperatorCliffParameters(operator_id, family, int(tile_dim), int(core_count), int(l2_bytes), int(bytes_per_token), topk_threshold, int(context_min), int(context_max), local_kv_heads=int(local_kv_heads)),
        sku=sku, campaign_id=campaign_id,).to_dict()
    if plan_out is not None:
        contracts.write_atomic_json(plan_out, plan)
    return {"stage": "generate-cliff-plan", "ok": True, "status": "pass", "plan": plan}

def bench_and_score_operator(*, cliff_plan: str | Path | _Document, sku: str, captured_json: str | Path | Sequence[_Document] | None = None,
    live_profiler: bool = False, endpoint_alias: str = "", profiler_root: str | Path | None = None,
    coordinator_bin: str = "", threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT,
    atol_ns: int = contracts.DEFAULT_PHYSICAL_ATOL_NS, out_score: str | Path | None = None, capture_root: str | Path | None = None, require_capture_files: bool = False,
    runner: EvaluationRunner | None = None, bench_dispatcher: Callable[[_Document, int], Sequence[_Document]] | None = None,
    abi_rejection_results: Sequence[_Document] | None = None,
    lease_acquirer: Callable[[str, int], AbstractContextManager[Mapping[str, _LeaseValue]]] | None = None,) -> _DocumentDict:
    """Stage 3: Dispatch operator bench plan or score captured silicon rows against white-box ``mindie-sim``."""
    cap_pct, eff_atol = contracts.validate_strict_threshold_pct(threshold_pct), contracts.validate_strict_atol_ns(atol_ns)
    plan_doc = dict(_read_document(cliff_plan))
    plan_sha = contracts.verify_cliff_plan_integrity(plan_doc)
    plan_sku = str(plan_doc.get("sku") or "").strip()
    contracts._require(not (plan_sku and plan_sku != sku), f"cliff_plan_sku_mismatch:expected={sku}:plan={plan_sku}")
    plan_family = str(plan_doc.get("family") or "").strip()
    custom_run: Callable[[_Document], Sequence[_Document]] | None = None
    if bench_dispatcher is not None:
        dispatch = bench_dispatcher

        def custom_run(plan: _Document) -> Sequence[_Document]:
            return dispatch(plan, contracts.DEFAULT_GATE_SUBPROCESS_TIMEOUT_S)
    rows, abi_obs, lease_pub, req_npus = acquire_stage3_observations(plan_doc, sku=sku, raw_source=captured_json, custom_runner=custom_run,
        live_profiler=live_profiler, endpoint_alias=endpoint_alias, profiler_root=profiler_root,
        coordinator_bin=coordinator_bin, capture_root=capture_root, abi_rejection_results=abi_rejection_results, lease_acquirer=lease_acquirer,)
    train_points = _document_rows(plan_doc.get("train_points") or ())
    heldout_points = _document_rows(plan_doc.get("heldout_points") or ())
    exp_levels = {str(p["point_id"]): assign_plan_point_level(plan_doc, p) for p in (*train_points, *heldout_points) if p.get("point_id")}
    scored: _DocumentDict = score_sealed_gate_cases(rows, sku=sku, runner=runner, threshold_pct=cap_pct, atol_ns=eff_atol,
        external_train_roots=[str(plan_doc["train_lineage_root"])] if plan_doc.get("train_lineage_root") else [],
        expected_points=heldout_points, expected_train_points=train_points, expected_levels=exp_levels, expected_family=plan_family, require_disjoint_level_roots=False,
        capture_root=capture_root, require_capture_files=require_capture_files,)
    abi_chk: _DocumentDict = contracts.evaluate_abi_rejections(_document_rows(plan_doc.get("abi_rejection_points") or ()), abi_obs)
    ok = bool(scored["ok"]) and bool(abi_chk["ok"])
    status = "insufficient_evidence" if scored["status"] == "insufficient_evidence" else ("pass" if ok else "fail")
    report: _DocumentDict = {"stage": "bench-and-score", "ok": ok, "status": status, "sku": sku,
        "threshold_pct": cap_pct, "atol_ns": eff_atol, "target_id": str(plan_doc.get("target_id") or ""),
        "family": plan_family, "plan_sha256": plan_sha, "required_ranks": req_npus, "acquisition_mode": "live_silicon" if live_profiler else "offline_reverify",
        "capture_files_verified": bool(scored["capture_files_verified"]), "lease": lease_pub,
        "missing_heldout_points": scored["missing_plan_points"], "missing_train_points": scored["missing_train_points"],
        "over_budget_points": scored["over_budget_points"], "failing_cases": scored["failing_cases"], "abi_rejection_check": abi_chk, "lineage": scored["lineage"],
        "heldout_summary": scored["heldout_summary"], "train_summary": scored["train_summary"], "residuals": scored["residuals"],}
    return contracts._finish_report(report, lease_pub, "bench_and_score_report", out_score)

def certify_operator(*, operator_id: str, sku: str, contract_report: str | Path | _Document, score_report: str | Path | _Document,
    lean_bounds_json: str | Path | Sequence[_Document] | None = None, capture_root: str | Path | None = None, require_capture_files: bool = False,
    repo_root: str | Path | None = None, threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT,
    atol_ns: int = contracts.DEFAULT_PHYSICAL_ATOL_NS, run_repo_gates: bool = True, orthogonality_base: str | None = None,
    out_receipt: str | Path | None = None, diagnosis_out: str | Path | None = None, ) -> _DocumentDict:
    """Stage 4: Certify operator contract, pointwise cliff APE, certified lower-bound non-inversion, and repo gates."""
    cap_pct, eff_atol = contracts.validate_strict_threshold_pct(threshold_pct), contracts.validate_strict_atol_ns(atol_ns)
    c_doc = dict(_read_document(contract_report))
    s_doc = dict(_read_document(score_report))
    c_sku = str(c_doc.get("sku") or "").strip()
    id_ok = (s_doc.get("target_id") == operator_id and s_doc.get("family") == c_doc.get("family") and bool(c_doc.get("ok")) and (not c_sku or c_sku == sku))
    lowered = _document(c_doc.get("sim_owner_dispatch", {})).get("lowered") is True
    sources_verified = c_doc.get("source_blobs_verified") is True
    pre = (GateCheckOutcome("operator_contract", id_ok, "pass" if id_ok else "fail", "contract valid" if id_ok else f"contract_or_id_invalid:{operator_id}"),
        GateCheckOutcome("operator_semantic_lowering", lowered, "pass" if lowered else "fail",
                         "semantic lowering verified" if lowered else "semantic lowering evidence required"),
        GateCheckOutcome("operator_source_evidence", sources_verified, "pass" if sources_verified else "fail",
                         "source blobs verified" if sources_verified else "verified source blobs required"),)
    all_ok, status, receipt, diagnosis = contracts.finalize_stage4_certification( schema=contracts.OPERATOR_ONBOARDING_RECEIPT_SCHEMA,
        target_kind="operator", target_id=operator_id, sku=sku, score_doc=s_doc, lean_bounds_json=lean_bounds_json, cap_pct=cap_pct, eff_atol=eff_atol,
        pre_gates=pre, ape_gate_name="cliff_heldout_ape", artifacts={"plan_sha256": str(s_doc.get("plan_sha256") or "")}, capture_root=capture_root,
        require_capture_files=require_capture_files, repo_root=repo_root, run_repo_gates=run_repo_gates, orthogonality_base=orthogonality_base,
        out_receipt=out_receipt, diagnosis_out=diagnosis_out,)
    out: _DocumentDict = {"stage": "certify", "ok": all_ok, "status": status, "operator_id": operator_id, "sku": sku, "receipt": receipt}
    return out if diagnosis is None else {**out, "diagnosis": diagnosis}

def run_operator_onboarding(*, operator_id: str, family: str, target_path: str | Path, sku: str, tile_dim: int, core_count: int, l2_bytes: int,
    bytes_per_token: int = 0, topk_threshold: int | None = None, captured_json: str | Path | Sequence[_Document] | None = None,
    lean_bounds_json: str | Path | Sequence[_Document] | None = None, repo_root: str | Path | None = None, refs_root: str | Path | None = None,
    repo_map: Mapping[str, str | Path] | None = None, profiler_root: str | Path | None = None, profiler_family: str = "", profiler_recipe: str = "",
    profiler_impl: str = "", template_id: str = "", family_registry: LeafFamilyRegistry | None = None, template_catalog: TemplateCatalog | None = None,
    require_sim_owner: bool = True, require_taxonomy: bool = True, require_profiler_builder: bool = True, require_tiling_axes: bool = True,
    require_mounted_refs: bool = False, out_dir: str | Path | None = None, run_repo_gates: bool = True, orthogonality_base: str | None = None,
    threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT, live_profiler: bool = False, endpoint_alias: str = "",
    coordinator_bin: str = "", capture_root: str | Path | None = None, require_capture_files: bool = False, runner: EvaluationRunner | None = None,
    abi_rejection_results: Sequence[_Document] | None = None, ) -> _DocumentDict:
    """Execute all 4 New-Operator onboarding stages end-to-end."""
    base_out = Path(out_dir) if out_dir is not None else None
    s1 = validate_operator_contract(target_path=target_path, repo_root=repo_root, refs_root=refs_root, repo_map=repo_map, profiler_root=profiler_root, profiler_family=profiler_family, profiler_recipe=profiler_recipe, profiler_impl=profiler_impl, template_id=template_id, family_registry=family_registry, template_catalog=template_catalog, require_sim_owner=require_sim_owner, require_taxonomy=require_taxonomy, require_profiler_builder=require_profiler_builder, require_tiling_axes=require_tiling_axes, require_mounted_refs=require_mounted_refs)
    if not s1["ok"]:
        return {"stage": "run-all", "ok": False, "status": s1["status"], "operator_id": operator_id, "sku": sku, "stages": {"validate-contract": s1}}
    s2 = generate_operator_cliff_plan(operator_id=operator_id, family=family, sku=sku, tile_dim=tile_dim, core_count=core_count, l2_bytes=l2_bytes, bytes_per_token=bytes_per_token, topk_threshold=topk_threshold, plan_out=(base_out / "cliff_plan.json") if base_out else None)
    s3 = bench_and_score_operator(cliff_plan=_document(s2["plan"]), sku=sku, captured_json=captured_json, live_profiler=live_profiler, endpoint_alias=endpoint_alias, profiler_root=profiler_root, coordinator_bin=coordinator_bin, threshold_pct=threshold_pct, out_score=(base_out / "score_report.json") if base_out else None, capture_root=capture_root, require_capture_files=require_capture_files, runner=runner, abi_rejection_results=abi_rejection_results)
    s4 = certify_operator(operator_id=operator_id, sku=sku, contract_report=s1, score_report=s3, lean_bounds_json=lean_bounds_json, capture_root=capture_root, require_capture_files=require_capture_files, repo_root=repo_root, threshold_pct=threshold_pct, run_repo_gates=run_repo_gates, orthogonality_base=orthogonality_base, out_receipt=(base_out / "operator_onboarding_receipt.json") if base_out else None, diagnosis_out=(base_out / "tail_diagnosis.json") if base_out else None)
    ok = bool(s1["ok"] and s2["ok"] and s3["ok"] and s4["ok"])
    return {"stage": "run-all", "ok": ok, "status": s4["status"] if ok else "failed", "operator_id": operator_id, "sku": sku, "stages": {"validate-contract": s1, "generate-cliff-plan": s2, "bench-and-score": s3, "certify": s4}}
