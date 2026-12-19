#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Independent-denominator live-NPU surface matrix governance, verifier & 3-metric reporter.

[Invariants]
- Computes the surface denominator independently from the live repository:
  CLI parser tree U public Python entrypoints U target_kit execution modules
  U native/ U SUPPORTED_MOTIFS U (motif, backend, sku) capability table.
- Every discovered entry MUST be classified as control_plane | consumes_hw_artifact | drives_hardware;
  unclassified or orphaned entries fail CI.
- Exact canonical SKUs only (no family aliases); static unsupported combinations MUST have
  negative-rejection tests; positive and negative cells MUST NOT share identical node IDs.
- Future planned capabilities live strictly in tests/live_npu_future_surfaces.json and fail CI
  the instant they land in code until promoted into tests/live_npu_surface_matrix.json.
- Verifies full pytest node IDs, markers, parametrized IDs, and strict < 90s timeout budget via
  AST fast-check AND real `pytest --collect-only`.
- Reports three independent metrics (`mapped/required`, `collected/required`, `passed/required`)
  separating full-repo NPU totals from the changed subset; skip, xfail, wrong SKU, topology
  mismatch, uncollected node, or timeout NEVER count toward `passed`.
- Plans disjoint SKU / topology / fault-isolation execution batches.
[Timeouts & Locks] Pure read-only static + `pytest --collect-only` check; zero hardware access.
[Side-Effect Policy] Strictly read-only (writes only to explicit temp file or `--json-out`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MATRIX_SCHEMA = "mindie-live-npu-surface-matrix/1"
FUTURE_SCHEMA = "mindie-live-npu-future-surfaces/1"
REPORT_SCHEMA = "mindie-live-npu-three-metric-report/1"
COLLECT_SCHEMA = "mindie-live-npu-collect/1"
PYTEST_REPORT_SCHEMA = "mindie-live-npu-pytest-report/1"

STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S: float = 90.0
FAULT_ISOLATION_SKIP_PREFIX: str = "FAULT_ISOLATION_LEASE_REQUIRED:"
VERIFIED_IDENTITY_OBSERVATION_SOURCES: frozenset[str] = frozenset({"local_npu_smi"})
_ACTIVE_GRANT_STATES: frozenset[str] = frozenset({"active", "acquired", "running"})

VALID_CLASSIFICATIONS: frozenset[str] = frozenset(
    {"control_plane", "consumes_hw_artifact", "drives_hardware"}
)
VALID_POLARITIES: frozenset[str] = frozenset({"positive", "negative"})
VALID_SUPPORT_STATUS: frozenset[str] = frozenset({"supported", "unsupported"})
VALID_EXECUTION_MODES: frozenset[str] = frozenset(
    {"eager", "graph", "compile_only", "offline_artifact", "fault_isolated"}
)
VALID_TOPOLOGIES: frozenset[str] = frozenset(
    {"1die", "2die", "2die_sio", "2die_ub", "2die_hccs", "none"}
)
DUAL_DIE_TOPOLOGIES: frozenset[str] = frozenset({"2die", "2die_sio", "2die_ub", "2die_hccs"})
VALID_BACKENDS: frozenset[str] = frozenset(
    {
        "direct_elf",
        "shared_lib",
        "triton",
        "tilelang",
        "aclnn",
        "hccl",
        "mssanitizer",
        "npu_check",
        "msprof",
        "biu_perf",
        "npu_compute",
        "torch_npu",
        "aclgraph",
        "host_control",
    }
)
LIVE_EXECUTION_MODES: frozenset[str] = frozenset({"eager", "graph", "fault_isolated"})
_NATIVE_EXTS: frozenset[str] = frozenset({".hpp", ".cpp", ".h", ".c", ".cc", ".asc"})
_PROFILER_BENCH_HW_STEMS: tuple[str, ...] = (
    "abi",
    "campaign_runner",
    "fabric_probe",
    "operators",
    "qualify",
    "subgraph_runtime",
    "timing",
)
_CELL_KEY_FIELDS: tuple[str, ...] = (
    "surface_id",
    "operation",
    "backend",
    "sku",
    "execution_mode",
    "topology",
    "polarity",
)
_NODEID_RE = re.compile(r"^(?P<file>[^:\s]+\.py)::(?P<symbol>[A-Za-z_][A-Za-z0-9_:]*)(\[(?P<param>.+)\])?$")


@dataclass(frozen=True, slots=True)
class SurfaceEntry:
    """One independently discovered surface entry in the repository denominator."""

    surface_id: str
    source: str  # cli | py | target_kit | native | motif | capability
    owner_path: str
    subsystem: str


@dataclass(frozen=True, slots=True)
class IndependentDenominator:
    """Complete independent denominator built directly from repository code & parsers."""

    entries: dict[str, SurfaceEntry]
    by_source: dict[str, tuple[str, ...]]
    canonical_skus: tuple[str, ...]
    motifs: tuple[str, ...]
    backends: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Finding:
    """One structured governance, AST, or collection failure."""

    code: str
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class RequiredCellObligation:
    """One independently enumerated required 7-tuple matrix obligation that cannot be silently deleted or renamed."""

    surface_id: str
    operation: str
    backend: str
    sku: str
    execution_modes: tuple[str, ...]
    topology: str | None
    polarity: str
    fault_isolated: bool | None
    reason: str

    def obligation_key(self) -> str:
        mode_part = "|".join(self.execution_modes)
        topo_part = self.topology if self.topology is not None else "*"
        return (
            f"{self.surface_id}::{self.operation}/{self.backend}/"
            f"{self.sku}/{mode_part}/{topo_part}/{self.polarity}"
        )

    def matches_cell(self, cell: Mapping[str, Any]) -> bool:
        if str(cell.get("surface_id", "")) != self.surface_id:
            return False
        if str(cell.get("operation", "")) != self.operation:
            return False
        if str(cell.get("backend", "")) != self.backend:
            return False
        if str(cell.get("sku", "")) != self.sku:
            return False
        if str(cell.get("execution_mode", "")) not in self.execution_modes:
            return False
        if self.topology is not None and str(cell.get("topology", "")) != self.topology:
            return False
        if str(cell.get("polarity", "")) != self.polarity:
            return False
        if self.fault_isolated is not None:
            res_req = cell.get("resource_requirements")
            cell_fi = bool(res_req.get("fault_isolated")) if isinstance(res_req, Mapping) else False
            if cell_fi != self.fault_isolated:
                return False
        return True


@dataclass(frozen=True, slots=True)
class CollectionResult:
    """Structured result of real `pytest --collect-only` verification."""

    ok: bool
    findings: tuple[Finding, ...]
    collected_items: dict[str, dict[str, Any]]
    collected_cell_keys: tuple[str, ...]
    uncollected_cell_keys: tuple[str, ...]
    default_live_npu_timeout_s: float | None


@dataclass(frozen=True, slots=True)
class ExecutionBatch:
    """One isolated SKU / topology / fault-isolation execution batch."""

    batch_id: str
    execution_class: str  # live_1die | live_2die | live_fault_isolated | offline_artifact
    sku: str
    topology: str
    required_dies: int
    fault_isolated: bool
    node_ids: tuple[str, ...]
    cell_keys: tuple[str, ...]


def format_cell_key(cell: Mapping[str, Any]) -> str:
    """Render the canonical 7-tuple cell key as a deterministic slash-separated string."""
    return "/".join(str(cell[field]) for field in _CELL_KEY_FIELDS)


def _walk_parser_leaves(parser: Any, prefix: str) -> list[str]:
    if isinstance(parser, tuple):
        parser = parser[0]
    if parser is None:
        return [prefix]
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not sub_actions:
        return [prefix]
    leaves: list[str] = []
    for sub_action in sub_actions:
        seen_subparsers: set[int] = set()
        for choice_name, subparser in sub_action.choices.items():
            if id(subparser) in seen_subparsers:
                continue
            seen_subparsers.add(id(subparser))
            leaves.extend(_walk_parser_leaves(subparser, f"{prefix}/{choice_name}"))
    return leaves


def _discover_cli_surfaces() -> list[SurfaceEntry]:
    """Discover all canonical CLI leaf commands via real zero-side-effect parser factories."""
    cli_main = importlib.import_module("mindie_agent.cli.main")
    aliases = set(cli_main._CANONICAL_ALIAS_MAP.keys())
    canonical_top = sorted(k for k in cli_main.SUBCOMMAND_ROUTES if k not in aliases)

    simple_factories: dict[str, tuple[str, str, str]] = {
        "install": ("mindie_agent.install.cli", "_build_install_parser", "mindie_agent/install/cli.py"),
        "uninstall": ("mindie_agent.install.cli", "_build_uninstall_parser", "mindie_agent/install/cli.py"),
        "update": ("mindie_agent.install.cli", "_build_update_parser", "mindie_agent/install/cli.py"),
        "sharing": ("mindie_agent.install.cli", "_build_sharing_parser", "mindie_agent/install/cli.py"),
        "doctor": ("mindie_agent.install.doctor", "build_doctor_parser", "mindie_agent/install/doctor.py"),
        "remote": ("mindie_agent.remote.cli", "_build_parser", "mindie_agent/remote/cli.py"),
        "guide": ("mindie_agent.cli.guide", "_build_guide_parser", "mindie_agent/cli/guide.py"),
        "kernel": ("mindie_agent.cli.kernel", "parser", "mindie_agent/cli/kernel.py"),
        "sim": ("mindie_agent.sim.cli", "parser", "mindie_agent/sim/cli/"),
        "kb": ("mindie_agent.knowledge.cli", "build_parser", "mindie_agent/knowledge/cli.py"),
        "exp": ("mindie_agent.exp.cli", "build_parser", "mindie_agent/exp/cli.py"),
        "mcp": ("mindie_agent.mcp.__main__", "build_parser", "mindie_agent/mcp/__main__.py"),
    }
    handled_top: set[str] = set(simple_factories.keys()) | {
        "dfx",
        "host",
        "probe",
        "container",
        "lease",
        "check",
        "dbg",
        "diag",
        "profiler",
        "workflow",
        "version",
        "help",
    }
    unhandled = sorted(set(canonical_top) - handled_top)
    if unhandled:
        raise RuntimeError(
            f"CLI parser factory discovery missing canonical top-level command(s): {unhandled}"
        )

    entries: dict[str, SurfaceEntry] = {}

    def _add(surface_id: str, owner_path: str, subsystem: str) -> None:
        entries[surface_id] = SurfaceEntry(
            surface_id=surface_id,
            source="cli",
            owner_path=owner_path,
            subsystem=subsystem,
        )

    for cmd, (mod_name, fn_name, owner) in sorted(simple_factories.items()):
        parser = getattr(importlib.import_module(mod_name), fn_name)()
        for leaf in _walk_parser_leaves(parser, f"cli:{cmd}"):
            _add(leaf, owner, cmd)

    dfx_mod = importlib.import_module("mindie_agent.cli.dfx_cmd")
    for leaf in _walk_parser_leaves(dfx_mod._parser(argparse.ArgumentParser), "cli:dfx"):
        _add(leaf, "mindie_agent/cli/dfx_cmd.py", "dfx")

    coord_mod = importlib.import_module("mindie_agent.coord.cli")
    for leaf in _walk_parser_leaves(coord_mod.build_coord_parser(), "cli"):
        normalized = leaf.replace("cli/", "cli:", 1)
        top = normalized.split(":", 1)[1].split("/", 1)[0]
        _add(normalized, "mindie_agent/coord/cli.py", top)

    check_mod = importlib.import_module("mindie_agent.check.cli")
    for leaf in _walk_parser_leaves(check_mod._build_root_parser(), "cli:check"):
        _add(leaf, "mindie_agent/check/cli.py", "check")

    dbg_mod = importlib.import_module("mindie_agent.debugger.cli")
    for leaf in _walk_parser_leaves(dbg_mod._build_root_parser(), "cli:dbg"):
        _add(leaf, "mindie_agent/debugger/cli.py", "debugger")

    diag_mod = importlib.import_module("mindie_agent.diagnostics.cli")
    for sub in sorted(diag_mod._DIAG_SUBCOMMANDS):
        _add(f"cli:diag/{sub}", "mindie_agent/diagnostics/cli.py", "diagnostics")

    prof_mod = importlib.import_module("mindie_agent.profiler.cli.main")
    hidden_prof = set(getattr(prof_mod, "_HIDDEN_SUBCOMMANDS", ()))
    for sub in sorted(prof_mod.SUBCOMMANDS):
        if sub in hidden_prof:
            continue
        subparser = prof_mod._subcommand_schema_parser(sub, [])
        for leaf in _walk_parser_leaves(subparser, f"cli:profiler/{sub}"):
            _add(leaf, "mindie_agent/profiler/cli/main.py", "profiler")

    wf_mod = importlib.import_module("mindie_agent.workflows.cli")
    for sub in sorted(wf_mod.SUBCOMMANDS):
        _add(f"cli:workflow/{sub}", "mindie_agent/workflows/cli.py", "workflows")

    _add("cli:version", "mindie_agent/cli/main.py", "cli")
    _add("cli:help", "mindie_agent/cli/main.py", "cli")

    return [entries[k] for k in sorted(entries)]


def _discover_python_entrypoints(root: Path) -> list[SurfaceEntry]:
    """Discover public Python API, bridge, engine, and profiler entrypoint modules."""
    pkg_root = root / "mindie_agent"
    entries: dict[str, SurfaceEntry] = {}

    def _add_path(py_path: Path) -> None:
        rel = py_path.relative_to(root).as_posix()
        mod_parts = py_path.relative_to(root).with_suffix("").parts
        if mod_parts[-1] == "__init__":
            mod_parts = mod_parts[:-1]
        mod_name = ".".join(mod_parts)
        subsystem = mod_parts[1] if len(mod_parts) > 1 else "mindie_agent"
        sid = f"py:{mod_name}"
        entries[sid] = SurfaceEntry(
            surface_id=sid,
            source="py",
            owner_path=rel,
            subsystem=subsystem,
        )

    for api_file in sorted(pkg_root.rglob("api.py")):
        if "__pycache__" not in api_file.parts:
            _add_path(api_file)

    for subdir in ("integrations", "kernel", "debugger", "workflows", "check"):
        sub_path = pkg_root / subdir
        if not sub_path.is_dir():
            continue
        for py_file in sorted(sub_path.glob("*.py")):
            if py_file.name.startswith("_") or py_file.name == "api.py":
                continue
            _add_path(py_file)

    prof_mod = importlib.import_module("mindie_agent.profiler")
    lazy_exports: Mapping[str, tuple[str, str]] = getattr(prof_mod, "_LAZY_EXPORTS", {})
    for target_mod, _attr in lazy_exports.values():
        full_mod = f"mindie_agent.profiler{target_mod}" if target_mod.startswith(".") else target_mod
        rel_guess = full_mod.replace(".", "/") + ".py"
        if not (root / rel_guess).is_file():
            rel_guess = full_mod.replace(".", "/") + "/__init__.py"
        sid = f"py:{full_mod}"
        entries[sid] = SurfaceEntry(
            surface_id=sid,
            source="py",
            owner_path=rel_guess,
            subsystem="profiler",
        )

    bench_dir = pkg_root / "profiler" / "bench"
    if bench_dir.is_dir():
        for stem in _PROFILER_BENCH_HW_STEMS:
            candidate = bench_dir / f"{stem}.py"
            if candidate.is_file():
                _add_path(candidate)

    return [entries[k] for k in sorted(entries)]


def _discover_target_kit_modules(root: Path) -> list[SurfaceEntry]:
    tk_dir = root / "mindie_agent" / "kernel" / "target_kit"
    if not tk_dir.is_dir():
        return []
    out: list[SurfaceEntry] = []
    for py_file in sorted(tk_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        out.append(
            SurfaceEntry(
                surface_id=f"target_kit:{py_file.stem}",
                source="target_kit",
                owner_path=py_file.relative_to(root).as_posix(),
                subsystem="kernel",
            )
        )
    return out


def _discover_native_sources(root: Path) -> list[SurfaceEntry]:
    native_dir = root / "mindie_agent" / "kernel" / "native"
    if not native_dir.is_dir():
        return []
    out: list[SurfaceEntry] = []
    for item in sorted(native_dir.iterdir()):
        if not item.is_file() or item.suffix.lower() not in _NATIVE_EXTS:
            continue
        out.append(
            SurfaceEntry(
                surface_id=f"native:{item.name}",
                source="native",
                owner_path=item.relative_to(root).as_posix(),
                subsystem="kernel",
            )
        )
    return out


def _discover_motifs_and_capabilities() -> tuple[
    list[SurfaceEntry], list[SurfaceEntry], tuple[str, ...], tuple[str, ...], tuple[str, ...]
]:
    contracts_kernel = importlib.import_module("mindie_agent.contracts.kernel")
    motif_gen = importlib.import_module("mindie_agent.kernel.motif_generator")

    canonical_skus = tuple(sorted(contracts_kernel.CANONICAL_SKU_PROFILES.keys()))
    motifs = tuple(sorted(m.value for m in motif_gen.SUPPORTED_MOTIFS))
    backends = tuple(sorted(b.value for b in contracts_kernel.KernelBackend))

    motif_entries = [
        SurfaceEntry(
            surface_id=f"motif:{m}",
            source="motif",
            owner_path="mindie_agent/kernel/motif_generator.py",
            subsystem="kernel",
        )
        for m in motifs
    ]

    # If a dedicated capability table is exported in W1+, read directly from it;
    # otherwise compute the full canonical (motif, backend, sku) Cartesian product.
    explicit_cap = getattr(motif_gen, "MOTIF_BACKEND_SKU_CAPABILITIES", None)
    cap_triples: list[tuple[str, str, str]] = []
    if isinstance(explicit_cap, Mapping):
        for key in sorted(explicit_cap.keys()):
            if isinstance(key, tuple) and len(key) == 3:
                cap_triples.append((str(key[0]), str(key[1]), str(key[2])))
    else:
        for m in motifs:
            for b in backends:
                for sku in canonical_skus:
                    cap_triples.append((m, b, sku))

    cap_entries = [
        SurfaceEntry(
            surface_id=f"cap:{m}/{b}/{sku}",
            source="capability",
            owner_path="mindie_agent/kernel/motif_generator.py",
            subsystem="kernel",
        )
        for m, b, sku in sorted(set(cap_triples))
    ]
    return motif_entries, cap_entries, canonical_skus, motifs, backends


def discover_independent_denominator(root: Path = REPO_ROOT) -> IndependentDenominator:
    """Compute the full surface denominator independently of the matrix JSON file."""
    resolved = root.resolve()
    cli_entries = _discover_cli_surfaces()
    py_entries = _discover_python_entrypoints(resolved)
    tk_entries = _discover_target_kit_modules(resolved)
    native_entries = _discover_native_sources(resolved)
    motif_entries, cap_entries, canonical_skus, motifs, backends = _discover_motifs_and_capabilities()

    all_entries: dict[str, SurfaceEntry] = {}
    by_source: dict[str, list[str]] = defaultdict(list)
    for group in (cli_entries, py_entries, tk_entries, native_entries, motif_entries, cap_entries):
        for entry in group:
            all_entries[entry.surface_id] = entry
            by_source[entry.source].append(entry.surface_id)

    return IndependentDenominator(
        entries=all_entries,
        by_source={src: tuple(sorted(ids)) for src, ids in sorted(by_source.items())},
        canonical_skus=canonical_skus,
        motifs=motifs,
        backends=backends,
    )


def _validate_cell_structure(
    cell: Mapping[str, Any],
    *,
    canonical_skus: frozenset[str],
    denominator: IndependentDenominator,
    classifications: Mapping[str, str],
    seen_keys: set[tuple[str, ...]],
) -> list[Finding]:
    findings: list[Finding] = []
    missing_fields = [f for f in (*_CELL_KEY_FIELDS, "classification", "support_status", "node_ids",
                                  "required_markers", "max_timeout_s", "required_assets",
                                  "resource_requirements", "assertion_target", "owned_paths") if f not in cell]
    if missing_fields:
        return [
            Finding(
                "MALFORMED_CELL",
                str(cell["surface_id"]) if "surface_id" in cell else "<unknown>",
                f"missing required cell fields: {missing_fields}",
            )
        ]

    key_tuple = tuple(str(cell[f]) for f in _CELL_KEY_FIELDS)
    cell_key = "/".join(key_tuple)
    if any(not part.strip() for part in key_tuple):
        findings.append(Finding("EMPTY_CELL_KEY_COMPONENT", cell_key, "all 7 cell key fields must be non-empty"))
    if key_tuple in seen_keys:
        findings.append(Finding("DUPLICATE_CELL_KEY", cell_key, "duplicate 7-tuple cell key in matrix"))
    seen_keys.add(key_tuple)

    surface_id = str(cell["surface_id"])
    backend = str(cell["backend"])
    sku = str(cell["sku"])
    exec_mode = str(cell["execution_mode"])
    topology = str(cell["topology"])
    polarity = str(cell["polarity"])
    cell_cls = str(cell["classification"])
    support_status = str(cell["support_status"])

    if surface_id not in denominator.entries:
        findings.append(Finding("ORPHAN_MATRIX_CELL", cell_key, f"surface_id {surface_id!r} not in independent denominator"))
    elif surface_id in classifications:
        declared_cls = classifications[surface_id]
        if declared_cls == "control_plane":
            findings.append(
                Finding("CONTROL_PLANE_IN_HW_MATRIX", cell_key, f"{surface_id!r} is control_plane and belongs to offline unit tests")
            )
        elif declared_cls != cell_cls:
            findings.append(
                Finding(
                    "CLASSIFICATION_MISMATCH",
                    cell_key,
                    f"cell classification {cell_cls!r} != declared {declared_cls!r}",
                )
            )

    if sku not in canonical_skus:
        findings.append(
            Finding(
                "NON_CANONICAL_SKU",
                cell_key,
                f"sku {sku!r} must be an exact canonical SKU in {sorted(canonical_skus)} (aliases forbidden)",
            )
        )
    if backend not in VALID_BACKENDS:
        findings.append(Finding("INVALID_BACKEND", cell_key, f"backend {backend!r} not in {sorted(VALID_BACKENDS)}"))
    if exec_mode not in VALID_EXECUTION_MODES:
        findings.append(Finding("INVALID_EXECUTION_MODE", cell_key, f"execution_mode {exec_mode!r} invalid"))
    if topology not in VALID_TOPOLOGIES:
        findings.append(Finding("INVALID_TOPOLOGY", cell_key, f"topology {topology!r} invalid"))
    if polarity not in VALID_POLARITIES:
        findings.append(Finding("INVALID_POLARITY", cell_key, f"polarity {polarity!r} invalid"))
    if support_status not in VALID_SUPPORT_STATUS:
        findings.append(Finding("INVALID_SUPPORT_STATUS", cell_key, f"support_status {support_status!r} invalid"))
    if support_status == "unsupported" and polarity != "negative":
        findings.append(
            Finding(
                "UNSUPPORTED_POSITIVE_CELL",
                cell_key,
                "static unsupported combination must declare polarity='negative' rejection test",
            )
        )

    if surface_id.startswith("cap:"):
        parts = surface_id[4:].split("/")
        if len(parts) == 3:
            _m, cap_backend, cap_sku = parts
            if cap_backend != backend or cap_sku != sku:
                findings.append(
                    Finding(
                        "CAPABILITY_KEY_MISMATCH",
                        cell_key,
                        f"capability cell backend/sku ({backend}, {sku}) != surface_id ({cap_backend}, {cap_sku})",
                    )
                )

    node_ids = cell["node_ids"]
    if not isinstance(node_ids, list) or not node_ids or not all(isinstance(n, str) and n.strip() for n in node_ids):
        findings.append(Finding("MISSING_NODE_IDS", cell_key, "node_ids must be a non-empty list of pytest node IDs"))
    else:
        if len(node_ids) != len(set(node_ids)):
            findings.append(Finding("DUPLICATE_NODE_ID_IN_CELL", cell_key, "cell contains duplicate node_ids"))
        for nid in node_ids:
            if not _NODEID_RE.match(nid):
                findings.append(Finding("INVALID_NODE_ID_FORMAT", cell_key, f"invalid pytest node ID format: {nid!r}"))

    req_markers = cell["required_markers"]
    if not isinstance(req_markers, list) or not all(isinstance(m, str) and m.strip() for m in req_markers):
        findings.append(Finding("INVALID_REQUIRED_MARKERS", cell_key, "required_markers must be a list of strings"))
    elif exec_mode in LIVE_EXECUTION_MODES and "live_npu" not in req_markers:
        findings.append(
            Finding("MISSING_LIVE_NPU_MARKER_REQ", cell_key, f"execution_mode={exec_mode!r} requires 'live_npu' marker")
        )

    max_timeout = cell["max_timeout_s"]
    if not isinstance(max_timeout, (int, float)) or isinstance(max_timeout, bool):
        findings.append(Finding("INVALID_TIMEOUT_BUDGET", cell_key, "max_timeout_s must be a positive number"))
    else:
        max_timeout_f = float(max_timeout)
        if max_timeout_f <= 0.0:
            findings.append(Finding("DISABLED_TIMEOUT_BUDGET", cell_key, f"max_timeout_s={max_timeout_f} must be > 0"))
        elif (
            exec_mode in LIVE_EXECUTION_MODES
            or (isinstance(req_markers, list) and "live_npu" in req_markers)
        ) and max_timeout_f >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S:
            findings.append(
                Finding(
                    "TIMEOUT_BUDGET_VIOLATION",
                    cell_key,
                    f"live_npu max_timeout_s={max_timeout_f} must be strictly < {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
                )
            )

    res_req = cell["resource_requirements"]
    if not isinstance(res_req, Mapping) or "dies" not in res_req or "fault_isolated" not in res_req or "tools" not in res_req:
        findings.append(
            Finding(
                "INVALID_RESOURCE_REQUIREMENTS",
                cell_key,
                "resource_requirements must include 'dies', 'fault_isolated', and 'tools'",
            )
        )
    else:
        dies = res_req["dies"]
        fault_iso = res_req["fault_isolated"]
        if type(dies) is not int or dies < 0:
            findings.append(Finding("INVALID_DIE_COUNT", cell_key, f"dies must be non-negative int, got {dies!r}"))
        else:
            if topology == "1die" and dies != 1:
                findings.append(Finding("TOPOLOGY_DIE_MISMATCH", cell_key, f"topology='1die' requires dies=1, got {dies}"))
            elif topology in DUAL_DIE_TOPOLOGIES and dies < 2:
                findings.append(Finding("TOPOLOGY_DIE_MISMATCH", cell_key, f"topology={topology!r} requires dies>=2, got {dies}"))
            elif topology == "none" and dies != 0:
                findings.append(Finding("TOPOLOGY_DIE_MISMATCH", cell_key, f"topology='none' requires dies=0, got {dies}"))
        if type(fault_iso) is not bool:
            findings.append(Finding("INVALID_FAULT_ISOLATED", cell_key, "fault_isolated must be bool"))
        elif exec_mode == "fault_isolated" and not fault_iso:
            findings.append(
                Finding("FAULT_ISOLATION_MISMATCH", cell_key, "execution_mode='fault_isolated' requires fault_isolated=True")
            )
        tools_val = res_req["tools"]
        if not isinstance(tools_val, list) or not all(isinstance(t, str) and t.strip() for t in tools_val):
            findings.append(Finding("INVALID_RESOURCE_TOOLS", cell_key, "resource_requirements['tools'] must be a list of strings"))
        elif exec_mode == "compile_only" and not tools_val:
            findings.append(
                Finding(
                    "COMPILE_ONLY_WITHOUT_COMPILER_TOOL",
                    cell_key,
                    "execution_mode='compile_only' requires an actual compiler tool in resource_requirements['tools']; "
                    "pure syntax/AST generation checks must declare execution_mode='offline_artifact'",
                )
            )

    if not isinstance(cell["required_assets"], list):
        findings.append(Finding("INVALID_REQUIRED_ASSETS", cell_key, "required_assets must be a list"))
    if not isinstance(cell["assertion_target"], str) or not cell["assertion_target"].strip():
        findings.append(Finding("MISSING_ASSERTION_TARGET", cell_key, "assertion_target must be a non-empty string"))
    owned_paths = cell["owned_paths"]
    if not isinstance(owned_paths, list) or not owned_paths or not all(isinstance(p, str) and p.strip() for p in owned_paths):
        findings.append(Finding("MISSING_OWNED_PATHS", cell_key, "owned_paths must be a non-empty list of repo paths"))

    return findings


def _parser_option_choices(parser: Any) -> dict[str, tuple[str, ...] | None]:
    if isinstance(parser, tuple):
        parser = parser[0]
    out: dict[str, tuple[str, ...] | None] = {}
    if parser is None:
        return out
    for action in parser._actions:
        raw_choices = getattr(action, "choices", None)
        choices = tuple(str(c) for c in raw_choices) if raw_choices is not None and not isinstance(raw_choices, Mapping) else None
        for opt in action.option_strings:
            out[opt] = choices
    return out


def _subparser_by_name(parser: Any, name: str) -> Any:
    if isinstance(parser, tuple):
        parser = parser[0]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) and name in action.choices:
            return action.choices[name]
    return None


def enumerate_required_cell_obligations(
    denominator: IndependentDenominator,
) -> tuple[RequiredCellObligation, ...]:
    """Independently enumerate exact 7-tuple required matrix obligations from live code/parsers.

    Deleting OR renaming required operations (such as `cli:profiler/op-pipe` BIU or `npu-compute`
    cells, or `cli:dbg/sanitize` `npu-check` cells) MUST fail governance AND keep the independent
    required denominator intact.
    """
    obligations: list[RequiredCellObligation] = []
    entries = denominator.entries

    def _add(
        surface_id: str,
        operation: str,
        backend: str,
        sku: str,
        execution_modes: tuple[str, ...],
        topology: str | None,
        polarity: str,
        *,
        fault_isolated: bool | None = None,
        reason: str,
    ) -> None:
        if surface_id not in entries:
            return
        obligations.append(
            RequiredCellObligation(
                surface_id=surface_id,
                operation=operation,
                backend=backend,
                sku=sku,
                execution_modes=execution_modes,
                topology=topology,
                polarity=polarity,
                fault_isolated=fault_isolated,
                reason=reason,
            )
        )

    # 1. Multi-operation CLI & hardware surfaces derived directly from live argparse definitions
    prof_mod = importlib.import_module("mindie_agent.profiler.cli.main")
    op_pipe_opts = _parser_option_choices(prof_mod._subcommand_schema_parser("op-pipe", []))
    if "--biu-db" in op_pipe_opts:
        _add(
            "cli:profiler/op-pipe", "op_pipe_biu_db_cli", "biu_perf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "positive",
            fault_isolated=False, reason="op-pipe --biu-db offline CLI positive obligation",
        )
        _add(
            "cli:profiler/op-pipe", "op_pipe_analysis_reject", "biu_perf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="op-pipe --biu-db offline negative obligation",
        )
    collect_choices = op_pipe_opts.get("--collect") or ()
    if "npu-compute" in collect_choices:
        _add(
            "cli:profiler/op-pipe", "npu_compute_live_collect_and_stale_reject", "npu_compute", "Ascend950DT_9582",
            ("eager",), "1die", "positive",
            fault_isolated=False, reason="op-pipe --collect npu-compute active hardware collection obligation",
        )
        _add(
            "cli:profiler/op-pipe", "npu_compute_stale_report_and_pmu_reject", "npu_compute", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="op-pipe --collect npu-compute stale/PMU rejection obligation",
        )

    dbg_mod = importlib.import_module("mindie_agent.debugger.cli")
    sanitize_opts = _parser_option_choices(dbg_mod._build_sanitize_parser())
    sanitize_backends = sanitize_opts.get("--backend") or ()
    if "mssanitizer" in sanitize_backends:
        _add(
            "cli:dbg/sanitize", "mssanitizer_memcheck", "mssanitizer", "Ascend950DT_9582",
            ("fault_isolated",), "1die", "positive",
            fault_isolated=True, reason="dbg sanitize --backend mssanitizer fault-isolated live obligation",
        )
        _add(
            "cli:dbg/sanitize", "mssanitizer_memcheck_reject", "mssanitizer", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="dbg sanitize --backend mssanitizer rejection obligation",
        )
        _add(
            "py:mindie_agent.debugger.sanitize", "isolated_mssanitizer", "mssanitizer", "Ascend950DT_9582",
            ("fault_isolated",), "1die", "positive",
            fault_isolated=True, reason="debugger.sanitize mssanitizer fault-isolated live obligation",
        )
        _add(
            "py:mindie_agent.debugger.sanitize", "isolated_mssanitizer_reject", "mssanitizer", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="debugger.sanitize mssanitizer rejection obligation",
        )
    if "npu-check" in sanitize_backends or "npu_check" in sanitize_backends:
        _add(
            "cli:dbg/sanitize", "npu_check_and_mssanitizer_counterexamples", "npu_check", "Ascend950DT_9582",
            ("eager",), "1die", "positive",
            fault_isolated=False, reason="dbg sanitize --backend npu-check live obligation",
        )
        _add(
            "cli:dbg/sanitize", "npu_check_incomplete_and_rc0_sync_reject", "npu_check", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="dbg sanitize --backend npu-check rejection obligation",
        )
        _add(
            "py:mindie_agent.debugger.sanitize", "npu_check_clean_and_unsupported_capability_live",
            "npu_check", "Ascend950DT_9582", ("eager",), "1die", "positive",
            fault_isolated=False, reason="debugger.sanitize npu-check clean & capability live obligation",
        )
        _add(
            "py:mindie_agent.debugger.sanitize", "npu_check_clean_and_unsupported_capability_reject",
            "npu_check", "Ascend950DT_9582", ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="debugger.sanitize npu-check rejection obligation",
        )

    exc_opts = _parser_option_choices(dbg_mod._build_exception_parser())
    if "--fault-log" in exc_opts and "--binary" in exc_opts:
        _add(
            "cli:dbg/exception", "fault_pc_symbolization", "direct_elf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "positive",
            fault_isolated=False, reason="dbg exception offline symbolization positive obligation",
        )
        _add(
            "cli:dbg/exception", "fault_pc_symbolization_reject", "direct_elf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="dbg exception offline symbolization negative obligation",
        )
        _add(
            "cli:dbg/exception", "isolated_fault_exception_decode_and_recovery", "direct_elf", "Ascend950DT_9582",
            ("fault_isolated",), "1die", "positive",
            fault_isolated=True, reason="dbg exception live fault-isolated decode & recovery obligation",
        )

    k_mod = importlib.import_module("mindie_agent.cli.kernel")
    k_parser = k_mod.parser()
    build_opts = _parser_option_choices(_subparser_by_name(k_parser, "build"))
    build_kinds = build_opts.get("--kind") or ()
    if "elf" in build_kinds:
        _add(
            "cli:kernel/build", "direct_elf_compile", "direct_elf", "Ascend950DT_9582",
            ("eager",), "1die", "positive",
            fault_isolated=False, reason="kernel build --kind elf live direct_elf obligation",
        )
        _add(
            "cli:kernel/build", "direct_elf_compile_reject", "direct_elf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="kernel build --kind elf rejection obligation",
        )
    if "--debug-trace" in build_opts and "shared" in build_kinds:
        _add(
            "cli:kernel/build", "debug_trace_build_run_and_inspect", "shared_lib", "Ascend950DT_9582",
            ("eager",), "1die", "positive",
            fault_isolated=False, reason="kernel build --debug-trace --kind shared live obligation",
        )
        _add(
            "cli:kernel/build", "debug_trace_shared_lib_conflict_reject", "shared_lib", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="kernel build --debug-trace --kind shared rejection obligation",
        )

    jit_opts = _parser_option_choices(_subparser_by_name(k_parser, "jit"))
    if "--plan" in jit_opts:
        _add(
            "cli:kernel/jit", "jit_aba_hot_swap", "direct_elf", "Ascend950DT_9582",
            ("graph",), "1die", "positive",
            fault_isolated=False, reason="kernel jit graph-captured hot-swap live obligation",
        )
        _add(
            "cli:kernel/jit", "jit_aba_hot_swap_reject", "direct_elf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="kernel jit offline rejection obligation",
        )
        _add(
            "cli:kernel/jit", "jit_milestone_e2e_s01_to_s05", "direct_elf", "Ascend950DT_9582",
            ("graph",), "1die", "positive",
            fault_isolated=False, reason="kernel jit S01-S05 production CLI end-to-end milestone obligation",
        )

    if "target_kit:jit_runtime" in entries:
        _add(
            "target_kit:jit_runtime", "jit_runtime_aba_swap", "direct_elf", "Ascend950DT_9582",
            ("graph",), "1die", "positive",
            fault_isolated=False, reason="jit_runtime A->B->A graph hot-swap live obligation",
        )
        _add(
            "target_kit:jit_runtime", "jit_runtime_aba_swap_reject", "direct_elf", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="jit_runtime shadow validation offline rejection obligation",
        )
        _add(
            "target_kit:jit_runtime", "jit_runtime_shadow_status_and_aliasing_live_reject",
            "direct_elf", "Ascend950DT_9582", ("eager",), "1die", "negative",
            fault_isolated=False, reason="jit_runtime live shadow status-error & input-aliasing veto obligation",
        )

    comm_opts = _parser_option_choices(_subparser_by_name(k_parser, "comm-fusion"))
    if "--bench-2die" in comm_opts:
        _add(
            "cli:kernel/comm-fusion", "comm_fusion_2die_ub_vertical_slice", "hccl", "Ascend950DT_9582",
            ("eager",), "2die_ub", "positive",
            fault_isolated=False, reason="kernel comm-fusion --bench-2die live 2die_ub obligation",
        )
        _add(
            "cli:kernel/comm-fusion", "comm_fusion_2die_ub_vertical_slice_reject", "hccl", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="kernel comm-fusion offline rejection obligation",
        )

    if "target_kit:comm_fusion_bench" in entries:
        _add(
            "target_kit:comm_fusion_bench", "dual_die_comm_fusion_vertical_slice", "hccl", "Ascend950DT_9582",
            ("eager",), "2die_ub", "positive",
            fault_isolated=False, reason="comm_fusion_bench A5 2die_ub live obligation",
        )
        _add(
            "target_kit:comm_fusion_bench", "dual_die_comm_fusion_vertical_slice_reject", "hccl", "Ascend950DT_9582",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="comm_fusion_bench A5 rejection obligation",
        )
        _add(
            "target_kit:comm_fusion_bench", "dual_die_ubmem_urma_a3_unsupported", "hccl", "Ascend910_9362",
            ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason="comm_fusion_bench A3 unsupported-fabric rejection obligation",
        )

    for cli_sid, pos_op, neg_op in (
        ("cli:kernel/init", "cli_kernel_init_starters", "cli_kernel_init_reject"),
        ("cli:kernel/verify", "cli_kernel_verify_bundle", "cli_kernel_verify_reject"),
        ("cli:kernel/check", "cli_kernel_check_elf_and_resources", "cli_kernel_check_reject"),
    ):
        _add(
            cli_sid, pos_op, "direct_elf", "Ascend950DT_9582", ("offline_artifact",), "none", "positive",
            fault_isolated=False, reason=f"{cli_sid} positive CLI verification obligation",
        )
        _add(
            cli_sid, neg_op, "direct_elf", "Ascend950DT_9582", ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason=f"{cli_sid} negative CLI rejection obligation",
        )

    for sim_sid, live_op, live_backend in (
        ("cli:sim/calibrate", "stage_e_closure_live_sku", "torch_npu"),
        ("cli:sim/formula-score", "formula_roofline_live_npu", "torch_npu"),
        ("cli:sim/reconcile", "feature_trace_live_reconcile", "msprof"),
    ):
        _add(
            sim_sid, "hw_artifact_analysis", "torch_npu", "Ascend950DT_9582", ("offline_artifact",), "none", "positive",
            fault_isolated=False, reason=f"{sim_sid} offline hardware-artifact positive obligation",
        )
        _add(
            sim_sid, "hw_artifact_analysis_reject", "torch_npu", "Ascend950DT_9582", ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason=f"{sim_sid} offline hardware-artifact negative obligation",
        )
        _add(
            sim_sid, live_op, live_backend, "Ascend950DT_9582", ("eager",), "1die", "positive",
            fault_isolated=False, reason=f"{sim_sid} live hardware positive obligation",
        )
        _add(
            sim_sid, f"{live_op}_reject", live_backend, "Ascend950DT_9582", ("offline_artifact",), "none", "negative",
            fault_isolated=False, reason=f"{sim_sid} live hardware negative obligation",
        )

    # 2. Motif x Backend x SKU capability obligations derived from MOTIF_BACKEND_SKU_CAPABILITIES
    motif_gen = importlib.import_module("mindie_agent.kernel.motif_generator")
    explicit_cap = getattr(motif_gen, "MOTIF_BACKEND_SKU_CAPABILITIES", None)
    if isinstance(explicit_cap, Mapping):
        for (motif, backend, sku), cap in sorted(explicit_cap.items()):
            sid = f"cap:{motif}/{backend}/{sku}"
            if not getattr(cap, "supported", False):
                _add(
                    sid, "static_reject_unsupported_capability", str(backend), str(sku),
                    ("offline_artifact",), "none", "negative",
                    fault_isolated=False, reason=f"static unsupported capability {sid} negative rejection obligation",
                )
            elif str(sku) in ("Ascend910_9362", "Ascend910_9382"):
                _add(
                    sid, "capability_starter_syntax_a3", str(backend), str(sku),
                    ("offline_artifact",), "none", "positive",
                    fault_isolated=False, reason=f"A3 supported starter {sid} offline syntax-generation positive obligation",
                )
                _add(
                    sid, "capability_starter_compile_a3_reject", str(backend), str(sku),
                    ("offline_artifact",), "none", "negative",
                    fault_isolated=False, reason=f"A3 supported starter {sid} negative rejection obligation",
                )
            elif str(backend) == "tilelang":
                _add(
                    sid, "capability_tilelang_gemm_template_generate", str(backend), str(sku),
                    ("offline_artifact",), "none", "positive",
                    fault_isolated=False, reason=f"TileLang host starter {sid} positive obligation",
                )
                _add(
                    sid, "capability_tilelang_gemm_template_reject", str(backend), str(sku),
                    ("offline_artifact",), "none", "negative",
                    fault_isolated=False, reason=f"TileLang host starter {sid} negative obligation",
                )
            else:
                _add(
                    sid, "capability_execute", str(backend), str(sku),
                    ("eager", "graph"), "1die", "positive",
                    fault_isolated=False, reason=f"A5 supported capability {sid} live positive obligation",
                )
                _add(
                    sid, "capability_execute_reject", str(backend), str(sku),
                    ("offline_artifact", "eager", "graph"), None, "negative",
                    fault_isolated=False, reason=f"A5 supported capability {sid} negative rejection obligation",
                )

    return tuple(obligations)


def validate_matrix_governance(
    denominator: IndependentDenominator,
    matrix_doc: Mapping[str, Any],
    future_doc: Mapping[str, Any],
    *,
    required_obligations: Sequence[RequiredCellObligation] | None = None,
) -> list[Finding]:
    """Validate denominator classification completeness, future separation, and cell obligations."""
    findings: list[Finding] = []
    if not isinstance(matrix_doc, Mapping) or "schema" not in matrix_doc or matrix_doc["schema"] != MATRIX_SCHEMA:
        actual = matrix_doc["schema"] if isinstance(matrix_doc, Mapping) and "schema" in matrix_doc else None
        findings.append(
            Finding("INVALID_MATRIX_SCHEMA", "matrix", f"expected schema={MATRIX_SCHEMA!r}, got {actual!r}")
        )
    if not isinstance(future_doc, Mapping) or "schema" not in future_doc or future_doc["schema"] != FUTURE_SCHEMA:
        actual_f = future_doc["schema"] if isinstance(future_doc, Mapping) and "schema" in future_doc else None
        findings.append(
            Finding("INVALID_FUTURE_SCHEMA", "future", f"expected schema={FUTURE_SCHEMA!r}, got {actual_f!r}")
        )

    classifications_raw = matrix_doc.get("surface_classifications")
    if not isinstance(classifications_raw, Mapping):
        findings.append(Finding("MISSING_CLASSIFICATIONS", "matrix", "surface_classifications mapping is required"))
        return findings

    classifications: dict[str, str] = {}
    for sid, cls_val in sorted(classifications_raw.items()):
        if not isinstance(cls_val, str) or cls_val not in VALID_CLASSIFICATIONS:
            findings.append(
                Finding(
                    "INVALID_CLASSIFICATION",
                    str(sid),
                    f"classification {cls_val!r} must be one of {sorted(VALID_CLASSIFICATIONS)}",
                )
            )
            continue
        classifications[str(sid)] = cls_val

    discovered_ids = set(denominator.entries.keys())
    classified_ids = set(classifications.keys())

    for sid in sorted(discovered_ids - classified_ids):
        entry = denominator.entries[sid]
        findings.append(
            Finding(
                "UNCLASSIFIED_SURFACE",
                sid,
                f"discovered surface ({entry.source}, {entry.owner_path}) has no classification",
            )
        )
    for sid in sorted(classified_ids - discovered_ids):
        findings.append(
            Finding(
                "ORPHAN_CLASSIFICATION",
                sid,
                "classification entry no longer exists in independent repository denominator",
            )
        )

    future_surfaces_raw = future_doc.get("surfaces")
    future_ids: set[str] = set()
    if not isinstance(future_surfaces_raw, list):
        findings.append(Finding("INVALID_FUTURE_SURFACES", "future", "future_doc['surfaces'] must be a list"))
    else:
        for item in future_surfaces_raw:
            if not isinstance(item, Mapping) or "surface_id" not in item:
                findings.append(Finding("MALFORMED_FUTURE_SURFACE", "future", "each future surface needs surface_id"))
                continue
            fsid = str(item["surface_id"])
            if fsid in future_ids:
                findings.append(Finding("DUPLICATE_FUTURE_SURFACE", fsid, "duplicate future surface_id"))
            future_ids.add(fsid)
            if fsid in discovered_ids:
                findings.append(
                    Finding(
                        "FUTURE_SURFACE_LANDED",
                        fsid,
                        "planned future surface has landed in code; promote it into live_npu_surface_matrix.json",
                    )
                )

    cells_raw = matrix_doc.get("cells")
    if not isinstance(cells_raw, list):
        findings.append(Finding("MISSING_CELLS", "matrix", "matrix_doc['cells'] must be a list"))
        return findings

    canonical_skus = frozenset(denominator.canonical_skus)
    seen_keys: set[tuple[str, ...]] = set()
    cells_by_surface: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    pos_nodes_by_group: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    neg_nodes_by_group: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    supported_pos_groups: set[tuple[str, str, str]] = set()
    neg_groups: set[tuple[str, str, str]] = set()

    for cell in cells_raw:
        if not isinstance(cell, Mapping):
            findings.append(Finding("MALFORMED_CELL", "<non-dict>", "each matrix cell must be a JSON object"))
            continue
        cell_findings = _validate_cell_structure(
            cell,
            canonical_skus=canonical_skus,
            denominator=denominator,
            classifications=classifications,
            seen_keys=seen_keys,
        )
        findings.extend(cell_findings)
        if "surface_id" in cell:
            sid = str(cell["surface_id"])
            if sid in future_ids:
                findings.append(
                    Finding(
                        "FUTURE_SURFACE_IN_ACTIVE_MATRIX",
                        sid,
                        "future surface must not appear in live_npu_surface_matrix.json",
                    )
                )
            cells_by_surface[sid].append(cell)
            if "backend" in cell and "sku" in cell and "polarity" in cell and "support_status" in cell:
                grp = (sid, str(cell["backend"]), str(cell["sku"]))
                nodes = set(cell["node_ids"]) if "node_ids" in cell and isinstance(cell["node_ids"], list) else set()
                if cell["polarity"] == "positive":
                    if cell["support_status"] == "supported":
                        supported_pos_groups.add(grp)
                    pos_nodes_by_group[grp].update(nodes)
                elif cell["polarity"] == "negative":
                    neg_groups.add(grp)
                    neg_nodes_by_group[grp].update(nodes)

    for sid, cls_val in sorted(classifications.items()):
        if cls_val in ("drives_hardware", "consumes_hw_artifact") and sid in discovered_ids and not cells_by_surface[sid]:
            findings.append(
                Finding(
                    "UNMAPPED_REQUIRED_SURFACE",
                    sid,
                    f"surface classified as {cls_val!r} has zero cells in live_npu_surface_matrix.json",
                )
            )
        if cls_val == "drives_hardware" and sid in discovered_ids and cells_by_surface[sid]:
            has_live_positive = any(
                c.get("polarity") == "positive"
                and str(c.get("execution_mode")) in LIVE_EXECUTION_MODES
                and isinstance(c.get("required_markers"), list)
                and "live_npu" in c["required_markers"]
                for c in cells_by_surface[sid]
            )
            if not has_live_positive:
                findings.append(
                    Finding(
                        "DRIVES_HARDWARE_MISSING_LIVE_CELL",
                        sid,
                        "drives_hardware surface must have at least one positive cell in LIVE_EXECUTION_MODES with 'live_npu' marker",
                    )
                )

    for grp in sorted(supported_pos_groups):
        if grp not in neg_groups:
            sid, backend, sku = grp
            findings.append(
                Finding(
                    "MISSING_NEGATIVE_COUNTERPART",
                    f"{sid}/{backend}/{sku}",
                    "supported positive cell requires a paired negative-rejection cell for the same (surface_id, backend, sku)",
                )
            )
        else:
            overlap = sorted(pos_nodes_by_group[grp] & neg_nodes_by_group[grp])
            if overlap:
                sid, backend, sku = grp
                findings.append(
                    Finding(
                        "SHARED_POSITIVE_NEGATIVE_NODE_ID",
                        f"{sid}/{backend}/{sku}",
                        f"positive and negative cells share identical node_id(s): {overlap} (split or parametrize distinctly)",
                    )
                )

    obligations = (
        tuple(required_obligations)
        if required_obligations is not None
        else enumerate_required_cell_obligations(denominator)
    )
    valid_cells = [c for c in cells_raw if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)]
    obligations_by_surface: dict[str, list[RequiredCellObligation]] = defaultdict(list)
    for ob in obligations:
        obligations_by_surface[ob.surface_id].append(ob)

    # Bidirectional exact 7-tuple reconciliation between discovered obligations and mapped cells!
    for ob in obligations:
        if not any(ob.matches_cell(cell) for cell in valid_cells):
            findings.append(
                Finding(
                    "MISSING_REQUIRED_CELL_OBLIGATION",
                    ob.obligation_key(),
                    f"missing independently required 7-tuple matrix obligation ({ob.reason})",
                )
            )
    for cell in valid_cells:
        sid = str(cell["surface_id"])
        if sid in obligations_by_surface and not any(ob.matches_cell(cell) for ob in obligations_by_surface[sid]):
            findings.append(
                    Finding(
                        "UNEXPECTED_MAPPED_CELL_FOR_OBLIGATION_SURFACE",
                        format_cell_key(cell),
                        f"mapped cell on independently enumerated surface {sid!r} does not match any discovered 7-tuple obligation",
                    )
                )

    return findings


def _extract_numeric_case_timeout(dec: ast.expr) -> tuple[bool, float | None]:
    """Return (is_case_timeout, numeric_value_or_none_if_disabled_or_non_literal)."""
    if not isinstance(dec, ast.Call):
        return False, None
    func_text = ast.unparse(dec.func)
    if func_text != "pytest.mark.case_timeout" and not func_text.endswith(".case_timeout"):
        return False, None
    arg: ast.expr | None = None
    if dec.args:
        arg = dec.args[0]
    else:
        for kw in dec.keywords:
            if kw.arg == "seconds":
                arg = kw.value
                break
    if arg is None:
        return True, None
    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and not isinstance(arg.value, bool):
        return True, float(arg.value)
    return True, None


def _parse_test_file_ast(path: Path) -> tuple[set[str], dict[str, set[str]], dict[str, list[float | None]]]:
    """Parse one test file for symbol names, markers, and literal case_timeout declarations."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mod_markers: set[str] = set()
    mod_timeouts: list[float | None] = []
    for node in tree.body:
        val_node: ast.expr | None = None
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets)
        ) or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
        ):
            val_node = node.value
        if val_node is not None:
            values = val_node.elts if isinstance(val_node, (ast.List, ast.Tuple)) else [val_node]
            for val in values:
                txt = ast.unparse(val)
                if "pytest.mark." in txt:
                    m_name = txt.split("pytest.mark.", 1)[1].split("(", 1)[0].strip()
                    if m_name:
                        mod_markers.add(m_name)
                is_ct, ct_val = _extract_numeric_case_timeout(val)
                if is_ct:
                    mod_timeouts.append(ct_val)

    symbols: set[str] = set()
    markers_by_symbol: dict[str, set[str]] = {}
    timeouts_by_symbol: dict[str, list[float | None]] = {}

    def _record_func(sym: str, fn: ast.FunctionDef | ast.AsyncFunctionDef, inherited_markers: set[str], inherited_timeouts: list[float | None]) -> None:
        symbols.add(sym)
        sym_markers = set(inherited_markers)
        sym_timeouts = list(inherited_timeouts)
        for dec in fn.decorator_list:
            txt = ast.unparse(dec)
            if "pytest.mark." in txt:
                m_name = txt.split("pytest.mark.", 1)[1].split("(", 1)[0].strip()
                if m_name:
                    sym_markers.add(m_name)
            is_ct, ct_val = _extract_numeric_case_timeout(dec)
            if is_ct:
                sym_timeouts.append(ct_val)
        markers_by_symbol[sym] = sym_markers
        timeouts_by_symbol[sym] = sym_timeouts

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            _record_func(node.name, node, mod_markers, mod_timeouts)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            cls_markers = set(mod_markers)
            cls_timeouts = list(mod_timeouts)
            for dec in node.decorator_list:
                txt = ast.unparse(dec)
                if "pytest.mark." in txt:
                    m_name = txt.split("pytest.mark.", 1)[1].split("(", 1)[0].strip()
                    if m_name:
                        cls_markers.add(m_name)
                is_ct, ct_val = _extract_numeric_case_timeout(dec)
                if is_ct:
                    cls_timeouts.append(ct_val)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    _record_func(f"{node.name}::{item.name}", item, cls_markers, cls_timeouts)

    return symbols, markers_by_symbol, timeouts_by_symbol


def _check_conftest_default_budget(root: Path) -> list[Finding]:
    conftest_path = root / "tests" / "conftest.py"
    if not conftest_path.is_file():
        return [Finding("MISSING_CONFTEST", "tests/conftest.py", "tests/conftest.py not found")]
    tree = ast.parse(conftest_path.read_text(encoding="utf-8"), filename=str(conftest_path))
    live_default: float | None = None
    for node in tree.body:
        target_name = None
        val_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        if target_name == "DEFAULT_TIER_TIMEOUT_S" and isinstance(val_node, ast.Dict):
            for k, v in zip(val_node.keys, val_node.values, strict=True):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "live_npu"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, (int, float))
                ):
                    live_default = float(v.value)
    if live_default is None:
        return [Finding("MISSING_LIVE_NPU_DEFAULT_TIMEOUT", "tests/conftest.py", "DEFAULT_TIER_TIMEOUT_S['live_npu'] not found")]
    if live_default <= 0.0 or live_default >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S:
        return [
            Finding(
                "CONFTEST_LIVE_NPU_TIMEOUT_VIOLATION",
                "tests/conftest.py",
                f"DEFAULT_TIER_TIMEOUT_S['live_npu']={live_default}s must be strictly > 0 and < {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
            )
        ]
    return []


def ast_fast_check_matrix(
    root: Path,
    matrix_doc: Mapping[str, Any],
    *,
    scan_all_live_tests: bool = True,
) -> list[Finding]:
    """Static AST fast-check for matrix node IDs, markers, and strict < 90s live_npu timeouts."""
    findings = _check_conftest_default_budget(root)
    parsed_cache: dict[str, tuple[set[str], dict[str, set[str]], dict[str, list[float | None]]]] = {}

    cells = matrix_doc["cells"] if "cells" in matrix_doc and isinstance(matrix_doc["cells"], list) else []
    for cell in cells:
        if not isinstance(cell, Mapping) or "node_ids" not in cell or not isinstance(cell["node_ids"], list):
            continue
        cell_key = format_cell_key(cell) if all(f in cell for f in _CELL_KEY_FIELDS) else "<malformed>"
        req_markers = (
            set(cell["required_markers"])
            if "required_markers" in cell and isinstance(cell["required_markers"], list)
            else set()
        )
        max_timeout = (
            float(cell["max_timeout_s"])
            if "max_timeout_s" in cell and isinstance(cell["max_timeout_s"], (int, float))
            else 0.0
        )
        for nid in cell["node_ids"]:
            m = _NODEID_RE.match(str(nid))
            if not m:
                continue
            rel_file = m.group("file")
            symbol = m.group("symbol")
            file_path = root / rel_file
            if not file_path.is_file():
                findings.append(Finding("AST_MISSING_TEST_FILE", cell_key, f"test file not found: {rel_file}"))
                continue
            if rel_file not in parsed_cache:
                parsed_cache[rel_file] = _parse_test_file_ast(file_path)
            symbols, markers_by_sym, timeouts_by_sym = parsed_cache[rel_file]
            if symbol not in symbols:
                findings.append(Finding("AST_MISSING_TEST_NODE", cell_key, f"test symbol {symbol!r} not found in {rel_file}"))
                continue
            sym_markers = markers_by_sym[symbol]
            missing_mk = sorted(req_markers - sym_markers)
            if missing_mk:
                findings.append(
                    Finding(
                        "AST_MISSING_MARKER",
                        cell_key,
                        f"{nid} missing required marker(s) {missing_mk} (found {sorted(sym_markers)})",
                    )
                )
            for ct in timeouts_by_sym[symbol]:
                if ct is None or ct <= 0.0:
                    findings.append(Finding("AST_DISABLED_TIMEOUT", cell_key, f"{nid} disables or obscures case_timeout"))
                elif "live_npu" in sym_markers and ct >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S:
                    findings.append(
                        Finding(
                            "AST_TIMEOUT_EXCEEDS_90S",
                            cell_key,
                            f"{nid} declares case_timeout({ct}) >= {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
                        )
                    )
                elif max_timeout > 0.0 and ct > max_timeout:
                    findings.append(
                        Finding(
                            "AST_TIMEOUT_EXCEEDS_CELL_MAX",
                            cell_key,
                            f"{nid} declares case_timeout({ct}) > cell max_timeout_s={max_timeout}",
                        )
                    )

    if scan_all_live_tests and (root / "tests").is_dir():
        for py_file in sorted((root / "tests").rglob("test_*.py")):
            rel = py_file.relative_to(root).as_posix()
            text = py_file.read_text(encoding="utf-8", errors="replace")
            if "live_npu" not in text:
                continue
            if rel not in parsed_cache:
                parsed_cache[rel] = _parse_test_file_ast(py_file)
            _syms, markers_by_sym, timeouts_by_sym = parsed_cache[rel]
            for sym, sym_markers in sorted(markers_by_sym.items()):
                if "live_npu" not in sym_markers:
                    continue
                for ct in timeouts_by_sym[sym]:
                    if ct is None or ct <= 0.0:
                        findings.append(
                            Finding("REPO_LIVE_NPU_DISABLED_TIMEOUT", f"{rel}::{sym}", "live_npu test disables case_timeout")
                        )
                    elif ct >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S:
                        findings.append(
                            Finding(
                                "REPO_LIVE_NPU_TIMEOUT_EXCEEDS_90S",
                                f"{rel}::{sym}",
                                f"live_npu test declares case_timeout({ct}) >= {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
                            )
                        )

    return findings


def collect_verify_matrix(
    root: Path,
    matrix_doc: Mapping[str, Any],
    *,
    python_exe: str = sys.executable,
    timeout_s: float = 90.0,
) -> CollectionResult:
    """Run real `pytest --collect-only` and validate full node IDs, markers, and timeouts."""
    cells = matrix_doc["cells"] if "cells" in matrix_doc and isinstance(matrix_doc["cells"], list) else []
    test_files: list[str] = []
    seen_files: set[str] = set()
    for cell in cells:
        if not isinstance(cell, Mapping) or "node_ids" not in cell or not isinstance(cell["node_ids"], list):
            continue
        for nid in cell["node_ids"]:
            m = _NODEID_RE.match(str(nid))
            if m:
                rel_file = m.group("file")
                if rel_file not in seen_files and (root / rel_file).is_file():
                    seen_files.add(rel_file)
                    test_files.append(rel_file)

    findings: list[Finding] = []
    if not test_files:
        return CollectionResult(
            ok=False,
            findings=(Finding("NO_TEST_FILES", "matrix", "no existing test files referenced by matrix"),),
            collected_items={},
            collected_cell_keys=(),
            uncollected_cell_keys=tuple(format_cell_key(c) for c in cells if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)),
            default_live_npu_timeout_s=None,
        )

    with tempfile.TemporaryDirectory(prefix="mindie_matrix_collect_") as tmpdir:
        out_json = Path(tmpdir) / "collect.json"
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH") or ""
        pp_parts = [str(root)]
        if str(REPO_ROOT) not in pp_parts:
            pp_parts.append(str(REPO_ROOT))
        if existing_pp:
            pp_parts.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        env.pop("MINDIE_PYTEST_CASE_TIMEOUT", None)
        cmd = [
            python_exe,
            "-B",
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "--live-npu-collect-out",
            str(out_json),
            *sorted(test_files),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            return CollectionResult(
                ok=False,
                findings=(Finding("COLLECT_EXEC_ERROR", "pytest", f"failed to run pytest --collect-only: {exc}"),),
                collected_items={},
                collected_cell_keys=(),
                uncollected_cell_keys=tuple(format_cell_key(c) for c in cells if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)),
                default_live_npu_timeout_s=None,
            )

        if proc.returncode != 0 or not out_json.is_file():
            detail = (proc.stdout + "\n" + proc.stderr).strip()[-600:]
            return CollectionResult(
                ok=False,
                findings=(
                    Finding(
                        "PYTEST_COLLECT_FAILED",
                        "pytest",
                        f"pytest --collect-only exited rc={proc.returncode}: {detail}",
                    ),
                ),
                collected_items={},
                collected_cell_keys=(),
                uncollected_cell_keys=tuple(format_cell_key(c) for c in cells if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)),
                default_live_npu_timeout_s=None,
            )
        collect_doc = json.loads(out_json.read_text(encoding="utf-8"))

    if "schema" not in collect_doc or collect_doc["schema"] != COLLECT_SCHEMA:
        actual_schema = collect_doc.get("schema")
        findings.append(Finding("INVALID_COLLECT_SCHEMA", "pytest", f"unexpected schema {actual_schema!r}"))
    default_live_timeout = collect_doc.get("default_live_npu_timeout_s")
    if not isinstance(default_live_timeout, (int, float)) or float(default_live_timeout) >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S or float(default_live_timeout) <= 0.0:
        findings.append(
            Finding(
                "CONFTEST_LIVE_NPU_TIMEOUT_VIOLATION",
                "tests/conftest.py",
                f"collected default_live_npu_timeout_s={default_live_timeout!r} must be strictly > 0 and < {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
            )
        )

    dups = collect_doc.get("duplicate_nodeids") or []
    for dup in dups:
        findings.append(Finding("DUPLICATE_COLLECTED_NODE_ID", str(dup), "duplicate pytest node ID collected"))

    raw_items = collect_doc.get("items")
    items: dict[str, dict[str, Any]] = raw_items if isinstance(raw_items, dict) else {}
    collected_cells: list[str] = []
    uncollected_cells: list[str] = []

    for cell in cells:
        if not isinstance(cell, Mapping) or not all(f in cell for f in _CELL_KEY_FIELDS):
            continue
        cell_key = format_cell_key(cell)
        node_ids = cell["node_ids"] if "node_ids" in cell and isinstance(cell["node_ids"], list) else []
        req_markers = (
            set(cell["required_markers"])
            if "required_markers" in cell and isinstance(cell["required_markers"], list)
            else set()
        )
        max_timeout = (
            float(cell["max_timeout_s"])
            if "max_timeout_s" in cell and isinstance(cell["max_timeout_s"], (int, float))
            else 0.0
        )
        cell_ok = bool(node_ids)
        for nid in node_ids:
            nid_s = str(nid)
            if nid_s not in items:
                findings.append(Finding("UNCOLLECTED_NODE_ID", cell_key, f"node_id not collected by pytest: {nid_s}"))
                cell_ok = False
                continue
            meta = items[nid_s]
            item_markers = set(meta["markers"])
            missing_markers = sorted(req_markers - item_markers)
            if missing_markers:
                findings.append(
                    Finding(
                        "MISSING_COLLECTED_MARKER",
                        cell_key,
                        f"{nid_s} missing required marker(s) {missing_markers} (collected: {sorted(item_markers)})",
                    )
                )
                cell_ok = False
            timeout_s_val = meta["timeout_s"]
            if timeout_s_val is None or float(timeout_s_val) <= 0.0:
                findings.append(Finding("DISABLED_COLLECTED_TIMEOUT", cell_key, f"{nid_s} has disabled timeout"))
                cell_ok = False
            else:
                tf = float(timeout_s_val)
                if "live_npu" in item_markers and tf >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S:
                    findings.append(
                        Finding(
                            "COLLECTED_TIMEOUT_EXCEEDS_90S",
                            cell_key,
                            f"{nid_s} resolved timeout {tf}s >= {STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S}s",
                        )
                    )
                    cell_ok = False
                elif max_timeout > 0.0 and tf > max_timeout:
                    findings.append(
                        Finding(
                            "COLLECTED_TIMEOUT_EXCEEDS_CELL_MAX",
                            cell_key,
                            f"{nid_s} resolved timeout {tf}s > cell max_timeout_s={max_timeout}s",
                        )
                    )
                    cell_ok = False
        if cell_ok:
            collected_cells.append(cell_key)
        else:
            uncollected_cells.append(cell_key)

    return CollectionResult(
        ok=not findings,
        findings=tuple(findings),
        collected_items=items,
        collected_cell_keys=tuple(collected_cells),
        uncollected_cell_keys=tuple(uncollected_cells),
        default_live_npu_timeout_s=float(default_live_timeout) if isinstance(default_live_timeout, (int, float)) else None,
    )


def _path_matches_changed_files(path: str, changed_files: frozenset[str]) -> bool:
    norm = str(path).replace("\\", "/").lstrip("./").rstrip("/")
    if not norm:
        return False
    return any(ch == norm or ch.startswith(norm + "/") for ch in changed_files)


def _cell_matches_changed_files(cell: Mapping[str, Any], changed_files: frozenset[str]) -> bool:
    for owned in cell["owned_paths"]:
        if _path_matches_changed_files(str(owned), changed_files):
            return True
    for nid in cell["node_ids"]:
        rel_file = str(nid).split("::", 1)[0]
        if rel_file in changed_files:
            return True
    return False


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(UTC)


def _has_verified_identity_source(env_info: Mapping[str, Any]) -> bool:
    obs_source = str(env_info.get("identity_observation_source", "")).strip()
    return obs_source in VERIFIED_IDENTITY_OBSERVATION_SOURCES


def _has_valid_fault_isolation_grant(env_info: Mapping[str, Any]) -> bool:
    """R2-14: Require a complete validated exclusive coordinator grant; reject bare lease IDs."""
    if env_info.get("fault_isolated") is not True:
        return False
    raw_grant = env_info.get("fault_isolation_grant")
    if not isinstance(raw_grant, Mapping):
        raw_grant = env_info.get("lease_grant")
    if not isinstance(raw_grant, Mapping):
        return False
    if raw_grant.get("fault_isolated") is not True:
        return False
    if (
        raw_grant.get("receipt_unconfirmed") is True
        or raw_grant.get("resources_released") is True
        or raw_grant.get("released") is True
    ):
        return False
    state = str(raw_grant.get("state", "active")).strip().lower()
    if state not in _ACTIVE_GRANT_STATES:
        return False
    if str(raw_grant.get("mode", "")).strip().lower() != "exclusive":
        return False
    grant_lid = str(raw_grant.get("lease_id", "")).strip()
    if not grant_lid:
        return False
    env_fi_lid = str(env_info.get("fault_isolation_lease_id", "")).strip()
    if env_fi_lid and env_fi_lid != grant_lid:
        return False
    raw_epoch = raw_grant.get("coordination_epoch")
    if isinstance(raw_epoch, bool) or raw_epoch is None or not str(raw_epoch).strip():
        return False
    grant_epoch = str(raw_epoch).strip()
    env_fi_epoch = str(env_info.get("fault_isolation_coordination_epoch", "")).strip()
    if env_fi_epoch and env_fi_epoch != grant_epoch:
        return False
    raw_fence = raw_grant.get("fence_token")
    if isinstance(raw_fence, bool) or not isinstance(raw_fence, int) or raw_fence <= 0:
        return False
    env_fi_fence = env_info.get("fault_isolation_fence_token")
    if env_fi_fence is not None and env_fi_fence != 0 and (
        isinstance(env_fi_fence, bool) or not isinstance(env_fi_fence, int) or env_fi_fence != raw_fence
    ):
        return False
    raw_devs = raw_grant.get("devices")
    raw_allowed = raw_grant.get("allowed_phy_ids")
    chosen_devs = raw_devs if raw_devs is not None else raw_allowed
    if not isinstance(chosen_devs, list) or not chosen_devs:
        return False
    grant_devs: set[int] = set()
    for d in chosen_devs:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            return False
        grant_devs.add(d)
    if raw_devs is not None and raw_allowed is not None and (
        not isinstance(raw_allowed, list) or list(raw_allowed) != list(chosen_devs)
    ):
        return False
    vis = env_info.get("visible_devices")
    if not isinstance(vis, list) or not vis:
        return False
    vis_ints: set[int] = set()
    for tok in vis:
        s = str(tok).strip()
        if not s.isdigit():
            return False
        vis_ints.add(int(s))
    if not vis_ints.issubset(grant_devs):
        return False
    exp_dt = _parse_iso_utc(raw_grant.get("expires_at"))
    if exp_dt is None:
        return False
    recorded_dt = _parse_iso_utc(env_info.get("recorded_at"))
    reference_dt = recorded_dt if recorded_dt is not None else datetime.now(UTC)
    return exp_dt > reference_dt


def _topology_matches_report(cell_topology: str, env_info: Mapping[str, Any]) -> bool:
    if cell_topology == "none":
        return True
    if not _has_verified_identity_source(env_info):
        return False
    visible = env_info.get("visible_devices")
    die_count = len(visible) if isinstance(visible, list) else 0
    obs_topo = str(env_info["observed_topology"]).strip() if "observed_topology" in env_info else ""
    if obs_topo == "unknown":
        return False
    if cell_topology == "1die":
        return die_count == 1
    if cell_topology in DUAL_DIE_TOPOLOGIES:
        if die_count < 2:
            return False
        if cell_topology == "2die":
            return bool(obs_topo)
        # Specific dual-die fabric topology MUST be explicitly observed; empty/missing/unknown fails closed.
        return obs_topo == cell_topology
    return False


def compute_worktree_source_digest(root: Path) -> str:
    """Compute the exact deterministic worktree source_digest matching run_live_npu_pytest.py."""
    worktree = root.resolve()
    tracked = subprocess.run(
        ["git", "-C", str(worktree), "ls-files", "-z"],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if tracked.returncode != 0:
        raise RuntimeError(
            f"git ls-files failed for {worktree}: {tracked.stderr.decode('utf-8', errors='replace').strip()}"
        )
    untracked = subprocess.run(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if untracked.returncode != 0:
        raise RuntimeError(
            f"git ls-files --others failed for {worktree}: {untracked.stderr.decode('utf-8', errors='replace').strip()}"
        )
    rel_paths = sorted(
        {
            p
            for raw in (
                tracked.stdout.decode("utf-8", errors="surrogateescape"),
                untracked.stdout.decode("utf-8", errors="surrogateescape"),
            )
            for p in raw.split("\0")
            if p and (worktree / p).is_file()
        }
    )
    manifest_hash = hashlib.sha256()
    for rel in rel_paths:
        full_path = worktree / rel
        file_digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
        manifest_hash.update(f"{rel}\0{file_digest}\n".encode("utf-8", errors="surrogateescape"))
    return manifest_hash.hexdigest()


def _resolve_consistent_source_digest(
    execution_reports: Sequence[Mapping[str, Any]],
    expected_source_digest: str | None,
    *,
    root: Path | None = None,
) -> tuple[str | None, bool]:
    """Anchor execution reports to an explicit or checkout-computed source_digest (NEVER infer from reports)."""
    if expected_source_digest is not None and expected_source_digest.strip():
        anchor = expected_source_digest.strip()
    elif root is not None:
        anchor = compute_worktree_source_digest(root)
    else:
        # Fail closed when neither explicit expected_source_digest nor checkout root anchors the reports.
        return None, True

    has_mismatch = False
    for report in execution_reports:
        if "schema" not in report or report["schema"] != PYTEST_REPORT_SCHEMA:
            continue
        env_info = report["environment"] if "environment" in report and isinstance(report["environment"], Mapping) else {}
        digest = str(env_info["source_digest"]).strip() if "source_digest" in env_info else ""
        if not digest or digest != anchor:
            has_mismatch = True
    return anchor, has_mismatch


def _evaluate_cell_against_reports(
    cell: Mapping[str, Any],
    execution_reports: Sequence[Mapping[str, Any]],
    *,
    expected_source_digest: str | None = None,
    cross_batch_digest_inconsistent: bool = False,
) -> tuple[bool, str]:
    """Evaluate one cell across ALL execution reports without allowing reruns or stale digests to mask failures."""
    if not execution_reports:
        return False, "not_executed"

    node_ids = [str(n) for n in cell["node_ids"]]
    exec_mode = str(cell["execution_mode"])
    res_req = cell.get("resource_requirements")
    requires_fault_iso = exec_mode == "fault_isolated" or (
        isinstance(res_req, Mapping) and bool(res_req.get("fault_isolated"))
    )
    requires_live = (
        exec_mode in LIVE_EXECUTION_MODES
        or "live_npu" in cell["required_markers"]
    )
    target_sku = str(cell["sku"])
    target_topo = str(cell["topology"])
    max_timeout = float(cell["max_timeout_s"])

    saw_any_node = False
    passed_nodes: set[str] = set()
    failed_nodes: set[str] = set()
    saw_unverified_identity = False
    saw_wrong_sku = False
    saw_wrong_topo = False
    saw_digest_mismatch = False
    saw_skipped = False
    saw_xfailed = False
    saw_timed_out = False
    saw_failed = False
    saw_matching_non_pass = False
    saw_rerun_masked = False
    saw_fault_iso_unexecuted = False
    saw_missing_fault_iso_lease = False
    saw_exec_mode_mismatch = False

    for report in execution_reports:
        if "schema" not in report or report["schema"] != PYTEST_REPORT_SCHEMA:
            continue
        cases = report["cases"] if "cases" in report and isinstance(report["cases"], Mapping) else {}
        env_info = report["environment"] if "environment" in report and isinstance(report["environment"], Mapping) else {}
        if not any(nid in cases for nid in node_ids):
            continue
        saw_any_node = True

        rep_digest = str(env_info["source_digest"]).strip() if "source_digest" in env_info else ""
        digest_ok = (
            bool(rep_digest)
            and expected_source_digest is not None
            and bool(expected_source_digest.strip())
            and not cross_batch_digest_inconsistent
            and rep_digest == expected_source_digest.strip()
        )
        if not digest_ok:
            saw_digest_mismatch = True

        report_skipped_for_fault_lease = False
        for nid in node_ids:
            if nid in cases:
                rec_probe = cases[nid]
                skip_reason = str(rec_probe.get("skip_reason", ""))
                is_fault_skip = bool(rec_probe.get("skipped")) and (
                    FAULT_ISOLATION_SKIP_PREFIX in skip_reason or bool(rec_probe.get("fault_isolation_unverified"))
                )
                if is_fault_skip:
                    report_skipped_for_fault_lease = True
                    saw_fault_iso_unexecuted = True
                elif "skipped" in rec_probe and bool(rec_probe["skipped"]):
                    saw_skipped = True
                if ("xfailed" in rec_probe and bool(rec_probe["xfailed"])) or (
                    "xpassed" in rec_probe and bool(rec_probe["xpassed"])
                ):
                    saw_xfailed = True
                if "timed_out" in rec_probe and bool(rec_probe["timed_out"]):
                    saw_timed_out = True

        if requires_live:
            live_enabled = "mindie_live_npu" in env_info and bool(env_info["mindie_live_npu"])
            if not live_enabled:
                saw_failed = True
                saw_matching_non_pass = True
                continue
            if not _has_verified_identity_source(env_info):
                saw_unverified_identity = True
                saw_matching_non_pass = True
                continue
            obs_sku = str(env_info["observed_sku"]).strip() if "observed_sku" in env_info else ""
            if obs_sku != target_sku:
                saw_wrong_sku = True
                continue
            if not _topology_matches_report(target_topo, env_info):
                saw_wrong_topo = True
                continue

        if requires_fault_iso:
            if report_skipped_for_fault_lease:
                continue
            if not _has_valid_fault_isolation_grant(env_info):
                saw_missing_fault_iso_lease = True
                saw_matching_non_pass = True
                continue

        if not digest_ok:
            continue

        for nid in node_ids:
            if nid not in cases:
                continue
            rec = cases[nid]
            total_dur = float(rec["total_duration_s"]) if "total_duration_s" in rec else 0.0
            attempts_failed = int(rec["attempts_failed"]) if "attempts_failed" in rec else 0
            skip_reason = str(rec.get("skip_reason", ""))
            if bool(rec.get("skipped")) and (
                FAULT_ISOLATION_SKIP_PREFIX in skip_reason or bool(rec.get("fault_isolation_unverified"))
            ):
                saw_fault_iso_unexecuted = True
            elif "skipped" in rec and bool(rec["skipped"]):
                saw_skipped = True
                saw_matching_non_pass = True
                failed_nodes.add(nid)
            elif ("xfailed" in rec and bool(rec["xfailed"])) or ("xpassed" in rec and bool(rec["xpassed"])):
                saw_xfailed = True
                saw_matching_non_pass = True
                failed_nodes.add(nid)
            elif (
                ("timed_out" in rec and bool(rec["timed_out"]))
                or (requires_live and total_dur >= STRICT_LIVE_NPU_TIMEOUT_UPPER_BOUND_S)
                or total_dur > max_timeout
            ):
                saw_timed_out = True
                saw_matching_non_pass = True
                failed_nodes.add(nid)
            elif attempts_failed > 0:
                saw_failed = True
                saw_matching_non_pass = True
                failed_nodes.add(nid)
                if (
                    rec.get("setup_outcome") == "passed"
                    and rec.get("call_outcome") == "passed"
                    and rec.get("teardown_outcome") == "passed"
                ):
                    saw_rerun_masked = True
            else:
                obs_modes: set[str] = set()
                single_mode = str(rec.get("execution_mode_observed") or "").strip()
                if single_mode:
                    obs_modes.add(single_mode)
                multi_modes = rec.get("execution_modes_observed")
                if isinstance(multi_modes, list):
                    obs_modes.update(str(m).strip() for m in multi_modes if str(m).strip())

                obs_backends: set[str] = set()
                single_backend = str(rec.get("backend_observed") or "").strip()
                if single_backend:
                    obs_backends.add(single_backend)
                multi_backends = rec.get("backends_observed")
                if isinstance(multi_backends, list):
                    obs_backends.update(str(b).strip() for b in multi_backends if str(b).strip())

                expected_backend = str(cell["backend"])
                is_cli_surface = str(cell["surface_id"]).startswith("cli:")
                obs_graph = rec.get("graph_captured")
                obs_cli = rec.get("cli_invoked")

                evidence_mismatch = False
                if obs_backends and expected_backend not in obs_backends:
                    evidence_mismatch = True
                if obs_modes and exec_mode not in obs_modes:
                    evidence_mismatch = True
                if exec_mode == "graph" and obs_graph is False:
                    evidence_mismatch = True
                if is_cli_surface and obs_cli is False:
                    evidence_mismatch = True
                if requires_live:
                    # R2-20: Require explicit positive mode, backend, graph, and CLI evidence on ALL live cells!
                    if exec_mode not in obs_modes:
                        evidence_mismatch = True
                    if expected_backend not in obs_backends:
                        evidence_mismatch = True
                    if exec_mode == "graph" and obs_graph is not True:
                        evidence_mismatch = True
                    if is_cli_surface and obs_cli is not True:
                        evidence_mismatch = True

                if evidence_mismatch:
                    saw_exec_mode_mismatch = True
                    saw_matching_non_pass = True
                    failed_nodes.add(nid)
                elif not (
                    "passed_strict" in rec
                    and bool(rec["passed_strict"])
                    and "setup_outcome" in rec
                    and rec["setup_outcome"] == "passed"
                    and "call_outcome" in rec
                    and rec["call_outcome"] == "passed"
                    and "teardown_outcome" in rec
                    and rec["teardown_outcome"] == "passed"
                ):
                    saw_failed = True
                    saw_matching_non_pass = True
                    failed_nodes.add(nid)
                else:
                    passed_nodes.add(nid)

    all_nodes_passed = bool(node_ids) and all(nid in passed_nodes for nid in node_ids)
    if (
        all_nodes_passed
        and not failed_nodes
        and not saw_matching_non_pass
        and not saw_digest_mismatch
        and not saw_unverified_identity
        and not saw_missing_fault_iso_lease
        and not saw_exec_mode_mismatch
    ):
        return True, "passed"
    if saw_rerun_masked or bool(passed_nodes & failed_nodes) or (all_nodes_passed and saw_matching_non_pass):
        return False, "rerun_masked_failure"
    if not saw_any_node:
        return False, "not_executed"
    if saw_unverified_identity:
        return False, "unverified_identity"
    if saw_missing_fault_iso_lease:
        return False, "missing_fault_isolation_lease"
    if saw_fault_iso_unexecuted and not saw_skipped and not saw_failed:
        return False, "not_executed"
    if saw_exec_mode_mismatch:
        return False, "execution_mode_mismatch"
    if saw_skipped:
        return False, "skipped"
    if saw_xfailed:
        return False, "xfailed"
    if saw_timed_out:
        return False, "timed_out"
    if saw_digest_mismatch:
        return False, "source_digest_mismatch"
    if saw_wrong_sku:
        return False, "wrong_sku"
    if saw_wrong_topo:
        return False, "topology_mismatch"
    if saw_failed:
        return False, "failed"
    return False, "not_executed"


def _format_ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"
    return f"{numerator}/{denominator} ({100.0 * numerator / denominator:.1f}%)"


def _summarize_scope(
    cells: Sequence[Mapping[str, Any]],
    *,
    unmapped_surfaces: Sequence[str],
    missing_required_obligations: Sequence[str] = (),
    unexpected_mapped_cells: Sequence[str] = (),
    independent_required_count: int | None = None,
    collected_keys: frozenset[str],
    execution_reports: Sequence[Mapping[str, Any]],
    expected_source_digest: str | None = None,
    cross_batch_digest_inconsistent: bool = False,
) -> dict[str, Any]:
    unexpected_set = frozenset(unexpected_mapped_cells)
    valid_mapped_cells = [c for c in cells if format_cell_key(c) not in unexpected_set]
    mapped = len(valid_mapped_cells)
    missing_obs = list(missing_required_obligations)
    unmapped_only = [
        sid
        for sid in unmapped_surfaces
        if not any(ob.startswith(f"{sid}::") for ob in missing_obs)
    ]
    if independent_required_count is not None:
        required = independent_required_count
    else:
        required = mapped + len(unmapped_only) + len(missing_obs)
    collected = 0
    passed = 0
    buckets: dict[str, list[str]] = {
        "unmapped_surfaces": list(unmapped_surfaces),
        "missing_required_obligations": missing_obs,
        "unexpected_mapped_cells": list(unexpected_mapped_cells),
        "uncollected_cells": [],
        "unverified_identity_cells": [],
        "skipped_cells": [],
        "xfailed_cells": [],
        "wrong_sku_cells": [],
        "topology_mismatch_cells": [],
        "execution_mode_mismatch_cells": [],
        "missing_fault_isolation_lease_cells": [],
        "source_digest_mismatch_cells": [],
        "rerun_masked_failure_cells": [],
        "timed_out_cells": [],
        "failed_cells": [],
        "not_executed_cells": [],
    }
    by_sku: Counter[str] = Counter()
    by_topology: Counter[str] = Counter()
    by_polarity: Counter[str] = Counter()

    for cell in valid_mapped_cells:
        ck = format_cell_key(cell)
        by_sku[str(cell["sku"])] += 1
        by_topology[str(cell["topology"])] += 1
        by_polarity[str(cell["polarity"])] += 1
        is_collected = ck in collected_keys
        if is_collected:
            collected += 1
        else:
            buckets["uncollected_cells"].append(ck)

        if not is_collected:
            continue
        ok, reason = _evaluate_cell_against_reports(
            cell,
            execution_reports,
            expected_source_digest=expected_source_digest,
            cross_batch_digest_inconsistent=cross_batch_digest_inconsistent,
        )
        if ok:
            passed += 1
        else:
            bucket_name = f"{reason}_cells"
            if bucket_name in buckets:
                buckets[bucket_name].append(ck)
            else:
                buckets["failed_cells"].append(ck)

    return {
        "required": required,
        "mapped": mapped,
        "collected": collected,
        "passed": passed,
        "mapped_ratio": _format_ratio(mapped, required),
        "collected_ratio": _format_ratio(collected, required),
        "passed_ratio": _format_ratio(passed, required),
        "by_sku": dict(sorted(by_sku.items())),
        "by_topology": dict(sorted(by_topology.items())),
        "by_polarity": dict(sorted(by_polarity.items())),
        "gaps": buckets,
    }


def _compute_independent_required_count(
    denominator: IndependentDenominator,
    classifications: Mapping[str, Any],
    obligations: Sequence[RequiredCellObligation],
    valid_cells: Sequence[Mapping[str, Any]],
    *,
    scope_surfaces: frozenset[str] | None = None,
) -> int:
    """R2-19: Compute required cell count directly from independent obligations & denominator (never shrink on deletes)."""
    ob_by_surface: dict[str, int] = Counter(ob.surface_id for ob in obligations)
    cells_by_surface: dict[str, int] = Counter(str(c["surface_id"]) for c in valid_cells)
    total = 0
    for sid in sorted(denominator.entries):
        if scope_surfaces is not None and sid not in scope_surfaces:
            continue
        cls_val = str(classifications.get(sid, ""))
        if cls_val == "control_plane":
            continue
        if sid in ob_by_surface:
            # Strict independent obligation count: deleting or renaming cells NEVER shrinks this number!
            total += ob_by_surface[sid]
        elif cls_val in ("drives_hardware", "consumes_hw_artifact"):
            # Every required non-enumerated surface independently requires at least a positive+negative pair (2 cells).
            total += max(2, cells_by_surface.get(sid, 0))
    return total


def compute_three_metric_report(
    denominator: IndependentDenominator,
    matrix_doc: Mapping[str, Any],
    *,
    governance_findings: Sequence[Finding],
    ast_findings: Sequence[Finding],
    collection_result: CollectionResult | None,
    execution_reports: Sequence[Mapping[str, Any]] = (),
    changed_files: Sequence[str] | None = None,
    expected_source_digest: str | None = None,
    root: Path | None = None,
    required_obligations: Sequence[RequiredCellObligation] | None = None,
) -> dict[str, Any]:
    """Build the 3-metric independent report separating full-repo totals from changed subset."""
    cells = [
        c
        for c in (matrix_doc["cells"] if "cells" in matrix_doc and isinstance(matrix_doc["cells"], list) else [])
        if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)
    ]
    unmapped = sorted(f.subject for f in governance_findings if f.code == "UNMAPPED_REQUIRED_SURFACE")
    missing_obligations = sorted(
        f.subject for f in governance_findings if f.code == "MISSING_REQUIRED_CELL_OBLIGATION"
    )
    unexpected_mapped = sorted(
        f.subject for f in governance_findings if f.code == "UNEXPECTED_MAPPED_CELL_FOR_OBLIGATION_SURFACE"
    )
    collected_keys = frozenset(collection_result.collected_cell_keys) if collection_result is not None else frozenset()
    obligations = (
        tuple(required_obligations)
        if required_obligations is not None
        else enumerate_required_cell_obligations(denominator)
    )
    classifications = (
        matrix_doc["surface_classifications"]
        if isinstance(matrix_doc.get("surface_classifications"), Mapping)
        else {}
    )
    unexpected_set = frozenset(unexpected_mapped)
    valid_mapped_cells = [c for c in cells if format_cell_key(c) not in unexpected_set]
    full_independent_required = _compute_independent_required_count(
        denominator,
        classifications,
        obligations,
        valid_mapped_cells,
    )

    anchor_digest, digest_inconsistent = (
        _resolve_consistent_source_digest(execution_reports, expected_source_digest, root=root)
        if execution_reports
        else (expected_source_digest, False)
    )

    full_summary = _summarize_scope(
        cells,
        unmapped_surfaces=unmapped,
        missing_required_obligations=missing_obligations,
        unexpected_mapped_cells=unexpected_mapped,
        independent_required_count=full_independent_required,
        collected_keys=collected_keys,
        execution_reports=execution_reports,
        expected_source_digest=anchor_digest,
        cross_batch_digest_inconsistent=digest_inconsistent,
    )

    changed_set = frozenset(p.replace("\\", "/").lstrip("./") for p in (changed_files or ()))
    if changed_files is not None:
        owner_changed_surfaces = frozenset(
            sid
            for sid, ent in denominator.entries.items()
            if _path_matches_changed_files(ent.owner_path, changed_set)
        )
        subset_cells = [
            c
            for c in cells
            if str(c["surface_id"]) in owner_changed_surfaces or _cell_matches_changed_files(c, changed_set)
        ]
        subset_unmapped = [sid for sid in unmapped if sid in owner_changed_surfaces]
        cell_surface_by_key = {format_cell_key(c): str(c["surface_id"]) for c in cells}
        subset_missing_obs = [
            ob for ob in missing_obligations if ob.split("::", 1)[0] in owner_changed_surfaces
        ]
        subset_unexpected = [
            ck
            for ck in unexpected_mapped
            if cell_surface_by_key.get(ck, "") in owner_changed_surfaces
        ]
        subset_valid_mapped = [c for c in subset_cells if format_cell_key(c) not in unexpected_set]
        subset_owner_required = _compute_independent_required_count(
            denominator,
            classifications,
            obligations,
            subset_valid_mapped,
            scope_surfaces=owner_changed_surfaces,
        )
        subset_extra_required = sum(
            1 for c in subset_valid_mapped if str(c["surface_id"]) not in owner_changed_surfaces
        )
        changed_independent_required = subset_owner_required + subset_extra_required
        changed_summary = _summarize_scope(
            subset_cells,
            unmapped_surfaces=subset_unmapped,
            missing_required_obligations=subset_missing_obs,
            unexpected_mapped_cells=subset_unexpected,
            independent_required_count=changed_independent_required,
            collected_keys=collected_keys,
            execution_reports=execution_reports,
            expected_source_digest=anchor_digest,
            cross_batch_digest_inconsistent=digest_inconsistent,
        )
    else:
        changed_summary = {
            "required": 0,
            "mapped": 0,
            "collected": 0,
            "passed": 0,
            "mapped_ratio": "N/A",
            "collected_ratio": "N/A",
            "passed_ratio": "N/A",
            "by_sku": {},
            "by_topology": {},
            "by_polarity": {},
            "gaps": {},
        }

    cls_counts: Counter[str] = Counter()
    classifications = matrix_doc.get("surface_classifications")
    if isinstance(classifications, Mapping):
        for sid in denominator.entries:
            if sid in classifications:
                cls_counts[str(classifications[sid])] += 1
            else:
                cls_counts["unclassified"] += 1

    has_static_errors = bool(governance_findings) or bool(ast_findings) or (
        collection_result is not None and not collection_result.ok
    )
    governance_green = (
        not has_static_errors
        and full_summary["required"] > 0
        and full_summary["mapped"] == full_summary["required"]
        and (collection_result is None or full_summary["collected"] == full_summary["required"])
    )
    execution_all_green = (
        governance_green
        and collection_result is not None
        and full_summary["passed"] == full_summary["required"]
    )

    return {
        "schema": REPORT_SCHEMA,
        "expected_source_digest": anchor_digest,
        "denominator": {
            "total_surfaces": len(denominator.entries),
            "by_source": {k: len(v) for k, v in denominator.by_source.items()},
            "by_classification": dict(sorted(cls_counts.items())),
            "canonical_skus": list(denominator.canonical_skus),
            "motifs": list(denominator.motifs),
            "backends": list(denominator.backends),
        },
        "governance_green": governance_green,
        "all_green": execution_all_green,
        "full_repo": full_summary,
        "changed_subset": changed_summary,
        "findings": {
            "governance": [asdict(f) for f in governance_findings],
            "ast": [asdict(f) for f in ast_findings],
            "collection": [asdict(f) for f in (collection_result.findings if collection_result is not None else ())],
        },
    }


def plan_execution_batches(
    matrix_doc: Mapping[str, Any],
    *,
    sku_filter: str | None = None,
    topology_filter: str | None = None,
    changed_files: Sequence[str] | None = None,
) -> list[ExecutionBatch]:
    """Partition matrix cells into strictly isolated SKU / topology / fault-isolation batches."""
    cells = [
        c
        for c in (matrix_doc["cells"] if "cells" in matrix_doc and isinstance(matrix_doc["cells"], list) else [])
        if isinstance(c, Mapping) and all(f in c for f in _CELL_KEY_FIELDS)
    ]
    changed_set = frozenset(p.replace("\\", "/").lstrip("./") for p in (changed_files or ()))

    grouped: dict[tuple[str, str, str, int, bool], tuple[list[str], list[str]]] = {}
    for cell in cells:
        if changed_files is not None and not _cell_matches_changed_files(cell, changed_set):
            continue
        sku = str(cell["sku"])
        topo = str(cell["topology"])
        if sku_filter and sku != sku_filter:
            continue
        if topology_filter and topo != topology_filter:
            continue
        res_req = cell["resource_requirements"]
        dies = int(res_req["dies"])
        fault_iso = bool(res_req["fault_isolated"])
        exec_mode = str(cell["execution_mode"])
        if exec_mode in ("offline_artifact", "compile_only") and "live_npu" not in cell["required_markers"]:
            exec_cls = "offline_artifact"
        elif fault_iso or exec_mode == "fault_isolated":
            exec_cls = "live_fault_isolated"
        elif topo in DUAL_DIE_TOPOLOGIES or dies >= 2:
            exec_cls = "live_2die"
        else:
            exec_cls = "live_1die"

        group_key = (exec_cls, sku, topo, dies, fault_iso)
        if group_key not in grouped:
            grouped[group_key] = ([], [])
        node_bucket, key_bucket = grouped[group_key]
        ck = format_cell_key(cell)
        if ck not in key_bucket:
            key_bucket.append(ck)
        for nid in cell["node_ids"]:
            nid_s = str(nid)
            if nid_s not in node_bucket:
                node_bucket.append(nid_s)

    order_rank = {"live_1die": 0, "live_2die": 1, "live_fault_isolated": 2, "offline_artifact": 3}
    batches: list[ExecutionBatch] = []
    for group_key in sorted(grouped.keys(), key=lambda g: (order_rank[g[0]], g[1], g[2], g[3], g[4])):
        exec_cls, sku, topo, dies, fault_iso = group_key
        node_bucket, key_bucket = grouped[group_key]
        batch_id = f"{exec_cls}:{sku}:{topo}"
        batches.append(
            ExecutionBatch(
                batch_id=batch_id,
                execution_class=exec_cls,
                sku=sku,
                topology=topo,
                required_dies=dies,
                fault_isolated=fault_iso,
                node_ids=tuple(sorted(node_bucket)),
                cell_keys=tuple(sorted(key_bucket)),
            )
        )
    return batches


def _git_changed_files(root: Path, base_ref: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "--diff-filter=ACMRD", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(proc.stderr.strip() or f"git diff failed against {base_ref}")
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    paths = {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}
    paths.update(ln.strip() for ln in untracked.stdout.splitlines() if ln.strip())
    return sorted(paths)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent-denominator live-NPU surface matrix governance, collector, and 3-metric reporter."
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root.")
    parser.add_argument(
        "--matrix",
        type=Path,
        default=None,
        help="Path to live_npu_surface_matrix.json (default: <root>/tests/live_npu_surface_matrix.json).",
    )
    parser.add_argument(
        "--future",
        type=Path,
        default=None,
        help="Path to live_npu_future_surfaces.json (default: <root>/tests/live_npu_future_surfaces.json).",
    )
    parser.add_argument("--ast-only", action="store_true", help="Skip pytest --collect-only (AST fast-check only).")
    parser.add_argument(
        "--report",
        action="append",
        type=Path,
        default=[],
        help="Path to mindie-live-npu-pytest-report/1 JSON file (repeatable across SKU/topology batches).",
    )
    parser.add_argument(
        "--require-all-passed",
        action="store_true",
        help="Exit non-zero unless passed == required across all cells (strict all-green execution gate).",
    )
    parser.add_argument(
        "--source-digest",
        type=str,
        default=None,
        help="Optional expected source_digest required across all execution reports.",
    )
    parser.add_argument("--base", type=str, default=None, help="Optional git base ref for changed-subset reporting.")
    parser.add_argument("--plan-batches", action="store_true", help="Emit isolated SKU/topology/fault-isolation batches.")
    parser.add_argument("--sku", type=str, default=None, help="Optional canonical SKU filter for --plan-batches.")
    parser.add_argument("--topology", type=str, default=None, help="Optional topology filter for --plan-batches.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = args.root.resolve()
    matrix_path = args.matrix.resolve() if args.matrix is not None else root / "tests" / "live_npu_surface_matrix.json"
    future_path = args.future.resolve() if args.future is not None else root / "tests" / "live_npu_future_surfaces.json"

    if not matrix_path.is_file():
        print(f"LIVE_NPU_MATRIX_VERDICT=FAIL missing matrix file: {matrix_path}", file=sys.stderr)
        return 1
    if not future_path.is_file():
        print(f"LIVE_NPU_MATRIX_VERDICT=FAIL missing future surfaces file: {future_path}", file=sys.stderr)
        return 1

    matrix_doc = json.loads(matrix_path.read_text(encoding="utf-8"))
    future_doc = json.loads(future_path.read_text(encoding="utf-8"))
    denominator = discover_independent_denominator(root)

    gov_findings = validate_matrix_governance(denominator, matrix_doc, future_doc)
    ast_findings = ast_fast_check_matrix(root, matrix_doc, scan_all_live_tests=True)
    collect_result = None if args.ast_only else collect_verify_matrix(root, matrix_doc)

    exec_reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.report]
    changed_files = _git_changed_files(root, args.base) if args.base else None

    report = compute_three_metric_report(
        denominator,
        matrix_doc,
        governance_findings=gov_findings,
        ast_findings=ast_findings,
        collection_result=collect_result,
        execution_reports=exec_reports,
        changed_files=changed_files,
        expected_source_digest=args.source_digest,
        root=root,
    )
    if args.plan_batches:
        batches = plan_execution_batches(
            matrix_doc,
            sku_filter=args.sku,
            topology_filter=args.topology,
            changed_files=changed_files,
        )
        report["batches"] = [asdict(b) for b in batches]

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    passed_gate = report["all_green"] if (args.require_all_passed or exec_reports) else report["governance_green"]

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return 0 if passed_gate else 1

    denom = report["denominator"]
    full = report["full_repo"]
    ch = report["changed_subset"]
    print(
        f"Denominator: {denom['total_surfaces']} surfaces "
        f"(sources={denom['by_source']}, classes={denom['by_classification']})"
    )
    print(
        f"Full-Repo 3-Metrics: mapped={full['mapped_ratio']} | "
        f"collected={full['collected_ratio']} | passed={full['passed_ratio']}"
    )
    if changed_files is not None:
        print(
            f"Changed-Subset 3-Metrics: mapped={ch['mapped_ratio']} | "
            f"collected={ch['collected_ratio']} | passed={ch['passed_ratio']}"
        )
    for section in ("governance", "ast", "collection"):
        for item in report["findings"][section]:
            print(f"  [{section.upper()}:{item['code']}] {item['subject']}: {item['message']}")
    if args.plan_batches and "batches" in report:
        print(f"Execution Batches ({len(report['batches'])}):")
        for batch in report["batches"]:
            print(
                f"  - {batch['batch_id']}: dies={batch['required_dies']} "
                f"fault_isolated={batch['fault_isolated']} nodes={len(batch['node_ids'])} cells={len(batch['cell_keys'])}"
            )
    verdict = "PASS" if passed_gate else "FAIL"
    print(f"LIVE_NPU_MATRIX_VERDICT={verdict}")
    return 0 if passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
