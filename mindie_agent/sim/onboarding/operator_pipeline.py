# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scaffold, validate, benchmark, and certify Ascend operators."""
from __future__ import annotations

import ast
import hashlib
import keyword
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from textwrap import dedent
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeGuard,
    runtime_checkable,
)

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.hub.evaluator import leaf_occurrence, lower_physical_kernel
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafFamilyRegistry
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.observations.multilevel import SHA256_HEX_LENGTH
from mindie_agent.sim.schema.common import ModelingError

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
_HEX_40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HEX_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ABI_GENERIC = frozenset({"v1", "v2", "v3", "v4", "legacy", "internal", "custom", "default", "none", "todo", "refactor", "fallback"})
_REQUIRED_FAMILY_FILES = ("__init__.py", "leaf.py")
_GIT_CAT_TIMEOUT_S = 15
_DEFAULT_PROBE_SKU, _DEFAULT_PROBE_SKU_A5 = "Ascend910B2", "Ascend950DT_9582"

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

def scaffold_operator(*, family: str, upstream_abi_arch22: str, upstream_abi_arch35: str,
    source_refs: Sequence[_Document], target_root: str | Path,
    profiler_builder: str = "", tile_dim: int = contracts.DEFAULT_TILE_DIM, overwrite: bool = False, scaffold_test: bool = True,) -> _DocumentDict:
    """Generate a typed binder and registration factory for an operator implementation."""
    contracts._require(not (not family or not family.isidentifier() or keyword.iskeyword(family)), f"operator_family_identifier_invalid:{family}")
    contracts._require(not _FORBIDDEN_FAMILY_RE.search(family), f"operator_family_forbidden_hardware_token:{family}")
    if type(tile_dim) is not int or tile_dim <= 0:
        raise ModelingError(f"operator_scaffold_tile_dim_invalid:{tile_dim}")
    for lbl, abi in (("arch22", upstream_abi_arch22), ("arch35", upstream_abi_arch35)):
        contracts._require(not (not abi or not _ABI_SYMBOL_RE.fullmatch(abi) or abi.lower() in _ABI_GENERIC), f"operator_upstream_abi_invalid:{lbl}:{abi}")
    builder_name = (profiler_builder or family).strip()
    root = Path(target_root).resolve()
    src_block = _render_source_refs_code(source_refs)
    rel_target = f"mindie_agent/sim/prediction/operators/{family}"
    pkg = root / rel_target
    factory = dedent(f'''
        class ProbedPhysics(OperatorPhysicsKernel, Protocol):
            def reference_probe(self, hw: ResolvedHardwareEnv, /) -> PhysicalKernelOp: ...


        def descriptor(
            kernel: ProbedPhysics, *, supported_spec_kinds: frozenset[str],
            owned_implementation_ids: frozenset[str],
        ) -> LeafKernelDescriptor:
            if not supported_spec_kinds or not owned_implementation_ids:
                raise ModelingError("operator_registration_empty:{family}")
            return LeafKernelDescriptor(
                {family!r}, supported_spec_kinds, owned_implementation_ids, kernel,
                upstream_sources=tuple(source.relative_path for source in SOURCES),
            )
    ''')
    files_to_write = {
        pkg / "__init__.py": (
            f'"""Registration factory for {family}."""\n\n'
            "from .leaf import descriptor as descriptor\n"
        ),
        pkg / "leaf.py": (
            f'"""Typed {family} leaf and pinned upstream provenance."""\n\n'
            + _MAPPING_IMPORTS + "from typing import Protocol\n\n" + _ABI_REGION_IMPORTS
            + "from mindie_agent.sim.ir import ResolvedHardwareEnv\n"
            + "from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor, OperatorPhysicsKernel\n"
            + "from mindie_agent.sim.schema.datapath import SourceRef\n\n"
            + f"TARGET_BACKEND = 'ascend'\nUPSTREAM_ABI_ARCH22 = {upstream_abi_arch22!r}\n"
            + f"UPSTREAM_ABI_ARCH35 = {upstream_abi_arch35!r}\nPROFILER_BENCH_BUILDER = {builder_name!r}\n"
            + f"TILING_AXES = MappingProxyType(dict(tile_dims=({tile_dim},)))\n{src_block}\n"
            + _render_region_binder(family, (upstream_abi_arch22, upstream_abi_arch35)) + "\n" + factory
        ),
    }
    test_rel = f"tests/sim/operators/test_{family}.py"
    if scaffold_test:
        module = f"{rel_target.replace('/', '.')}.leaf"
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
    written = []
    for path, content in files_to_write.items():
        contracts.write_atomic_bytes(path, (_SCAFFOLD_LICENSE + content).encode("utf-8"))
        written.append(str(path.relative_to(root)))
    return {"stage": "scaffold", "ok": True, "status": "requires_implementation", "family": family, "target_kind": "operator_family", "package_rel": rel_target, "files_written": sorted(written), "taxonomy_snippet": f'[[module]]\npath = "operators/test_{family}.py"\ntier = "tier0"\nowns = ["{rel_target}"]\n'}
def _eval_str(node: ast.AST | None, consts: Mapping[str, str]) -> str | None:
    match node:
        case ast.Constant(value=str(value)):
            return value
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
            if fn == "SourceRef":
                values = {_SOURCE_REF_FIELDS[i]: _eval_str(arg, shared) for i, arg in enumerate(n.args[:len(_SOURCE_REF_FIELDS)])}
                overrides = {kw.arg: _eval_str(kw.value, shared) for kw in n.keywords if kw.arg}
                values.update({key: value for key, value in overrides.items() if value})
                refs.append({"file": f.name, **{name: values.get(name) or "" for name in _SOURCE_REF_FIELDS}})
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_not_implemented_stub(n):
            viols.append(f"operator_target_unimplemented_stub:{f.name}:{n.name}")
def _scan_ast_files(files: Sequence[Path]) -> tuple[dict[str, str], list[dict[str, str]], set[str], str, list[str]]:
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
        if f.name == "leaf.py":
            symbols.update(top)
            for arch in ("ARCH22", "ARCH35"):
                name = f"UPSTREAM_ABI_{arch}"
                if name in top and shared.get(name):
                    abis[f"{f.name}:{arch.lower()}"] = shared[name]
                else:
                    viols.append(f"missing_upstream_abi_header:{f.name}:{arch.lower()}")
            if "SOURCES" not in top and not any(r["file"] == f.name for r in refs):
                viols.append(f"missing_sources_declaration:{f.name}")
    return abis, refs, symbols, shared.get("PROFILER_BENCH_BUILDER", ""), viols


@runtime_checkable
class _LeafWithReferenceProbe(Protocol):
    def reference_probe(self, hw: ResolvedHardwareEnv, /) -> PhysicalKernelOp: ...


def _verify_leaf_probe(
    physical: PhysicalKernelOp, hw: ResolvedHardwareEnv, registry: LeafFamilyRegistry,
    family: str, upstream_abi: str,
) -> _DocumentDict:
    """Bind the declared operator to the same executable used by the evaluator."""
    if not isinstance(physical, PhysicalKernelOp):
        raise ModelingError("sim_leaf_probe_requires_physical_operator")
    owner = registry.descriptor_for_family(family)
    leaf = leaf_occurrence(physical, registry)
    contracts._require(owner.found and registry.lookup(leaf) is owner.value, "sim_leaf_probe_owner_mismatch")
    abi = physical.validate_executable_abi()
    contracts._require(abi.aclnn_symbol == upstream_abi, f"sim_leaf_probe_abi_undeclared:{abi.aclnn_symbol}")
    program = lower_physical_kernel(physical, hw, registry).source
    contracts._require(program.emitted_ports == physical.output_ports, "sim_leaf_probe_output_mismatch")
    stages = sum(count for _, count in program.stage_runs())
    contracts._require(stages > 0 or program.native_peer.present, "sim_leaf_probe_empty_program")
    return {
        "sku": hw.canonical_sku, "soc_arch": hw.soc_arch, "resolved_implementation": abi.implementation_id,
        "execution_kind": program.execution_kind, "stage_count": stages, "output_count": len(program.emitted_ports),
    }


def _verify_sim_owner(
    family: str, family_registry: LeafFamilyRegistry | None, abis: Mapping[str, str],
) -> tuple[bool, _DocumentDict, list[str]]:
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
    for sku, arch in ((_DEFAULT_PROBE_SKU, "arch22"), (_DEFAULT_PROBE_SKU_A5, "arch35")):
        hw = resolve_hardware_env(sku)
        try:
            abi_key = f"leaf.py:{arch}"
            if abi_key not in abis:
                raise ModelingError(f"sim_leaf_probe_missing_abi:{abi_key}")
            proofs.append(_verify_leaf_probe(
                kernel.reference_probe(hw), hw, registry, family, abis[abi_key],
            ))
        except (ModelingError, NotImplementedError, ValueError) as exc:
            violations.append(f"sim_leaf_probe_failed:{family}:{sku}:{exc}")
    detail.update(lowered=not violations, architecture_proofs=proofs, owned_implementation_ids=sorted(descriptor.owned_implementation_ids))
    return not violations, detail, violations


def _read_document(source: str | Path | _Document) -> _Document:
    if isinstance(source, Mapping):
        return source
    return _document(contracts.read_bounded_json(source))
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
    profiler_family: str = "", profiler_recipe: str = "", profiler_impl: str = "",
    family_registry: LeafFamilyRegistry | None = None, require_sim_owner: bool = True, require_taxonomy: bool = True,
    require_profiler_builder: bool = True, require_tiling_axes: bool = True, require_mounted_refs: bool = False,) -> _DocumentDict:
    """Stage 1B: Validate ABI, SourceRef Git blob SHAs, Sim/Profiler owners, executable programs, and taxonomy."""
    root = contracts.resolve_repo_root(repo_root)
    raw_t = Path(target_path)
    target = (raw_t if raw_t.is_absolute() else (root / raw_t)).resolve()
    contracts._require(bool(target.exists()), f"operator_target_not_found:{target}")
    if target.is_file() and target.name == "leaf.py":
        target = target.parent
    contracts._require(target.is_dir(), f"operator_family_package_required:{target.name}")
    family = target.name
    files = [target / fn for fn in _REQUIRED_FAMILY_FILES if (target / fn).is_file()]
    viols = [f"missing_required_family_file:{fn}" for fn in _REQUIRED_FAMILY_FILES if not (target / fn).is_file()]
    abis, refs, symbols, decl_builder, ast_v = _scan_ast_files(files)
    viols.extend(ast_v)
    has_axes = "TilingAxes" in symbols or "TILING_AXES" in symbols
    has_descriptor = any(name.endswith("_DESCRIPTOR") for name in symbols)
    if not has_descriptor:
        viols.append(f"missing_leaf_descriptor:{family}")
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
    requires_implementation = not has_descriptor or any(error.startswith("operator_target_unimplemented_stub:") for error in ast_v)
    sim_disp: _DocumentDict = {"checked": False, "matched": False, "lowered": False}
    if (require_sim_owner or shared_abi) and not requires_implementation:
        _ok_s, sim_disp, s_v = _verify_sim_owner(family, family_registry, abis)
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
        tax_f = root / "tests" / "sim" / "TAXONOMY.toml"
        reg_ok, reg_det = False, "taxonomy_toml_missing"
        if tax_f.is_file():
            parsed: _DocumentDict = tomllib.loads(tax_f.read_text(encoding="utf-8"))
            for mod in _wire_items(parsed.get("module", ())):
                if _is_document(mod):
                    mpath = str(mod.get("path") or "")
                    owns = [str(o).rstrip("/") for o in _wire_items(mod.get("owns", ()))]
                    if any(t_rel.rstrip("/") == o or t_rel.rstrip("/").startswith(o + "/") for o in owns) or f"test_{family}.py" in mpath:
                        reg_ok = (tax_f.parent / mpath).is_file()
                        reg_det = mpath if reg_ok else f"taxonomy_module_missing_on_disk:{mpath}"
                        break
            else:
                reg_det = f"taxonomy_registration_missing:{t_rel}"
        tax_info = {"checked": True, "registered": reg_ok, "detail": reg_det}
        if not reg_ok:
            viols.append(reg_det)
    ok = not viols
    out: _DocumentDict = {"stage": "validate-contract", "ok": ok, "status": "requires_implementation" if requires_implementation else "pass" if ok else "fail",
        "family": family, "upstream_abis": abis, "source_blobs_verified": all_blobs_ok,
        "leaf_descriptor_declared": has_descriptor, "tiling_axes_declared": has_axes,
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
    profiler_impl: str = "", family_registry: LeafFamilyRegistry | None = None,
    require_sim_owner: bool = True, require_taxonomy: bool = True, require_profiler_builder: bool = True, require_tiling_axes: bool = True,
    require_mounted_refs: bool = False, out_dir: str | Path | None = None, run_repo_gates: bool = True, orthogonality_base: str | None = None,
    threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT, live_profiler: bool = False, endpoint_alias: str = "",
    coordinator_bin: str = "", capture_root: str | Path | None = None, require_capture_files: bool = False, runner: EvaluationRunner | None = None,
    abi_rejection_results: Sequence[_Document] | None = None, ) -> _DocumentDict:
    """Execute all 4 New-Operator onboarding stages end-to-end."""
    base_out = Path(out_dir) if out_dir is not None else None
    s1 = validate_operator_contract(target_path=target_path, repo_root=repo_root, refs_root=refs_root, repo_map=repo_map, profiler_root=profiler_root, profiler_family=profiler_family, profiler_recipe=profiler_recipe, profiler_impl=profiler_impl, family_registry=family_registry, require_sim_owner=require_sim_owner, require_taxonomy=require_taxonomy, require_profiler_builder=require_profiler_builder, require_tiling_axes=require_tiling_axes, require_mounted_refs=require_mounted_refs)
    if not s1["ok"]:
        return {"stage": "run-all", "ok": False, "status": s1["status"], "operator_id": operator_id, "sku": sku, "stages": {"validate-contract": s1}}
    s2 = generate_operator_cliff_plan(operator_id=operator_id, family=family, sku=sku, tile_dim=tile_dim, core_count=core_count, l2_bytes=l2_bytes, bytes_per_token=bytes_per_token, topk_threshold=topk_threshold, plan_out=(base_out / "cliff_plan.json") if base_out else None)
    s3 = bench_and_score_operator(cliff_plan=_document(s2["plan"]), sku=sku, captured_json=captured_json, live_profiler=live_profiler, endpoint_alias=endpoint_alias, profiler_root=profiler_root, coordinator_bin=coordinator_bin, threshold_pct=threshold_pct, out_score=(base_out / "score_report.json") if base_out else None, capture_root=capture_root, require_capture_files=require_capture_files, runner=runner, abi_rejection_results=abi_rejection_results)
    s4 = certify_operator(operator_id=operator_id, sku=sku, contract_report=s1, score_report=s3, lean_bounds_json=lean_bounds_json, capture_root=capture_root, require_capture_files=require_capture_files, repo_root=repo_root, threshold_pct=threshold_pct, run_repo_gates=run_repo_gates, orthogonality_base=orthogonality_base, out_receipt=(base_out / "operator_onboarding_receipt.json") if base_out else None, diagnosis_out=(base_out / "tail_diagnosis.json") if base_out else None)
    ok = bool(s1["ok"] and s2["ok"] and s3["ok"] and s4["ok"])
    return {"stage": "run-all", "ok": ok, "status": s4["status"] if ok else "failed", "operator_id": operator_id, "sku": sku, "stages": {"validate-contract": s1, "generate-cliff-plan": s2, "bench-and-score": s3, "certify": s4}}
