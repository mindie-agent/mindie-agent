# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded single-worker JIT hot-swap session runner and 10s/15s latency benchmark harness.

[Role] Orchestrates `mindie kernel jit --plan P`: parses `JitSessionPlan`, executes candidates
inside one bounded in-process `JitRuntime` worker (sharing the exact same `target_kit/jit_runtime`
API used by serving overlays), verifies end-to-end `A -> B -> A` device-task reverse attribution,
and computes strictly separated cold-start / warm-hit / uncompiled new-tile p50/p95 summaries.
[Invariants]
- Isolated engine layer (`mindie_agent/kernel/`): imports only stdlib, `contracts/`, `core/`, `kernel/`.
- Never mixes warm cache hits into uncompiled new-tile compile metrics.
- Never drops failed or timed-out benchmark samples.
- Deliberately failing or diagnostic (`purpose != "release"`) candidates never enter the benefit ledger.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.factor_contrast import (
    CompileInputsSpec,
    SpecializedSourceEntry,
    SpecializedSourceSet,
)
from mindie_agent.contracts.jit import (
    JIT_OPTIMIZATION_TARGET_MS,
    JIT_WARM_NEW_TILE_P95_THRESHOLD_MS,
    ActiveSelectionKey,
    GraphPinStatus,
    JitBenchmarkSummary,
    JitCandidateSpec,
    JitGenerationState,
    JitLatencyBreakdown,
    JitSampleKind,
    JitSessionPlan,
    JitSessionReport,
    JitSwapResult,
    PairedAbBaMeasurement,
    PhysicalSymbolMapping,
    TaskImageAttribution,
)
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    DevicePlan,
    DispatchLog,
    LoadLog,
    Memory,
    ParameterABI,
    PostCompileResourceCheck,
    ResourcePlan,
    TileCandidate,
    TraceSource,
    Worker,
    require_sha256,
)
from mindie_agent.core.artifacts import RunArtifactRef, VerifiedRunArtifact
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction
from mindie_agent.kernel.attribution import verify_jit_run
from mindie_agent.kernel.build import (
    BuildRequest,
    CapturedSourceFile,
    capture_compile_time_sources,
    compile_device,
    read_depfile,
)
from mindie_agent.kernel.target_kit.jit_runtime import (
    DirectElfNativeBackend,
    GenerationHandle,
    JitExecutionBackend,
    JitRuntime,
    ShadowValidationCase,
    StepExecutionLease,
    evaluate_dual_residency_hbm,
    register_worker_jit_runtime,
    resolve_serving_worker_runtime,
    unregister_worker_jit_runtime,
)

_MAX_PLAN_BYTES = 4 * 1024 * 1024
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
_ABBA_PARITY_TOLERANCE: float = 1e-5
_DEFAULT_VALIDATION_CASES: tuple[ShadowValidationCase, ...] = (
    ShadowValidationCase(
        case_id="alt_contiguous_a",
        inputs=(1.0, 2.0, 3.0, 4.0),
        expected_outputs=(3.0, 5.0, 7.0, 9.0),
        stride_pattern="contiguous",
    ),
    ShadowValidationCase(
        case_id="alt_strided_b",
        inputs=(5.0, -1.0, 2.5, 0.5),
        expected_outputs=(11.0, -1.0, 6.0, 2.0),
        stride_pattern="strided_2x",
    ),
)


@dataclass(frozen=True, slots=True)
class CompiledCandidateArtifact:
    """Result of compiling or cache-reading one JIT candidate variant."""

    build_key: str
    elf_bytes: bytes
    abi: ParameterABI
    cache_hit: bool
    dep_check_ms: float
    compile_link_ms: float
    artifact_sha256: str = ""
    dependency_paths: tuple[Path, ...] = ()
    source_snapshot: tuple[CapturedSourceFile, ...] = ()
    compile_flags: tuple[str, ...] = ()
    compiler_resources_bytes: tuple[tuple[str, int], ...] = ()
    tile_candidate_id: str = ""
    source_set: SpecializedSourceSet | None = None

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)


def _check_session_deadline_ns(deadline_ns: int | None, stage: str) -> None:
    if deadline_ns is not None and time.monotonic_ns() > deadline_ns:
        raise TimeoutError(f"JIT session deadline exceeded at stage {stage!r}")


def _remaining_session_seconds(deadline_ns: int) -> float:
    return (deadline_ns - time.monotonic_ns()) / 1_000_000_000.0


def _merge_op_summary_csvs(chunks: Sequence[bytes]) -> bytes | None:
    """Merge one or more verified device profiler op_summary.csv payloads into one CSV."""
    non_empty = [chunk for chunk in chunks if chunk and chunk.strip()]
    if not non_empty:
        return None
    if len(non_empty) == 1:
        return non_empty[0]
    fieldnames: list[str] = []
    rows: list[dict[str, str]] = []
    for raw in non_empty:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        if not reader.fieldnames:
            continue
        for col in reader.fieldnames:
            if col not in fieldnames:
                fieldnames.append(col)
        for row in reader:
            rows.append({k: ("" if v is None else v) for k, v in row.items() if k is not None})
    if not fieldnames or not rows:
        return None
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in fieldnames})
    return buf.getvalue().encode("utf-8")


def _logical_posix_paths(resolved_paths: Sequence[Path]) -> dict[Path, str]:
    """Map captured absolute paths to deterministic unique relative POSIX paths purely in memory (zero disk I/O)."""
    unique = sorted(set(resolved_paths))
    if not unique:
        return {}
    unique_set = set(unique)
    roots = {(p.drive, p.root) for p in unique}
    common_parts: tuple[str, ...] = ()
    if len(roots) == 1:
        part_tuples = [p.parts for p in unique]
        min_len = min(len(pt) for pt in part_tuples)
        prefix: list[str] = []
        for depth in range(min_len):
            part0 = part_tuples[0][depth]
            if all(pt[depth] == part0 for pt in part_tuples):
                prefix.append(part0)
            else:
                break
        if prefix:
            cand_common = Path(*prefix)
            if cand_common in unique_set:
                cand_common = cand_common.parent
            common_parts = cand_common.parts
    mapping: dict[Path, str] = {}
    used_names: set[str] = set()
    for idx, path in enumerate(unique):
        rel_str: str | None = None
        if common_parts and len(path.parts) > len(common_parts) and path.parts[: len(common_parts)] == common_parts:
            rel_parts = path.parts[len(common_parts) :]
            if rel_parts and ".." not in rel_parts:
                rel_str = "/".join(rel_parts)
        if rel_str is None or rel_str in used_names:
            rel_str = f"src_{idx}/{path.name}"
        used_names.add(rel_str)
        mapping[path] = rel_str
    return mapping


def snapshot_candidate_sources(
    candidate: JitCandidateSpec,
    *,
    dependency_paths: Sequence[Path] = (),
) -> tuple[CapturedSourceFile, ...]:
    """Capture an immutable compile-time snapshot of candidate primary source and transitive headers."""
    src = Path(candidate.source_path).resolve()
    include_dirs = tuple(Path(p).resolve() for p in candidate.includes)
    headers = list(dependency_paths)
    headers.extend(collect_transitive_headers(src, include_dirs))
    return capture_compile_time_sources(src, headers, include_dirs)


def _compiler_resolved_defines_for_candidate(cand: JitCandidateSpec) -> dict[str, str]:
    """Extract unprefixed compiler-resolved defines (zero candidate_id or experiment labels)."""
    defines: dict[str, str] = {}
    for raw_def in cand.defines:
        key, sep, val = raw_def.partition("=")
        defines[key] = val if sep else "1"
    for param_k, param_v in cand.specialization_params:
        defines[f"MINDIE_JIT_PARAM_{param_k}"] = param_v
    return defines


def _compiler_resolved_flags_for_candidate(
    cand: JitCandidateSpec,
    compiled: CompiledCandidateArtifact,
) -> tuple[str, ...]:
    """Return ordered compiler flags (preserving argument order, excluding candidate labels)."""
    return tuple(compiled.compile_flags) if compiled.compile_flags else tuple(cand.flags)


def build_candidate_specialized_source_set(
    cand: JitCandidateSpec,
    compiled: CompiledCandidateArtifact,
    *,
    base_repo_source_sha256: str | None = None,
) -> SpecializedSourceSet:
    """Build per-artifact SpecializedSourceSet from compile-time source snapshot and compiler-resolved inputs."""
    snapshot = compiled.source_snapshot
    if not snapshot:
        snapshot = snapshot_candidate_sources(cand, dependency_paths=compiled.dependency_paths)
    if not snapshot:
        raise ValueError(f"cannot build SpecializedSourceSet without source snapshot for {cand.candidate_id!r}")

    logical_by_path = _logical_posix_paths([item.path for item in snapshot])
    source_entries: list[SpecializedSourceEntry] = []
    primary_contents: list[tuple[str, int]] = []
    for item in snapshot:
        logical = logical_by_path[item.path]
        source_entries.append(
            SpecializedSourceEntry(
                logical_path=logical,
                role=item.role,
                content_sha256=item.content_sha256,
                size_bytes=item.size_bytes,
            )
        )
        if item.is_primary:
            primary_contents.append((item.content_sha256, item.size_bytes))
    source_entries.sort(key=lambda e: e.logical_path)

    if base_repo_source_sha256 is not None:
        base_sha = base_repo_source_sha256.removeprefix("sha256:").lower()
        require_sha256(base_sha)
    else:
        raw_base = json.dumps(
            {
                "schema": "mindie-jit-base-sources/1",
                "sources": sorted(set(primary_contents)),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        base_sha = hashlib.sha256(raw_base).hexdigest()

    defines_map = _compiler_resolved_defines_for_candidate(cand)
    compile_inputs = CompileInputsSpec(
        sku=cand.sku,
        abi_sha256=compiled.abi.digest,
        defines=tuple(sorted(defines_map.items())),
        flags=_compiler_resolved_flags_for_candidate(cand, compiled),
        entries=(cand.symbol_mapping.physical_entry,),
    )
    return SpecializedSourceSet.from_entries(
        base_repo_source_sha256=base_sha,
        generator_id="mindie-jit",
        template_version=cand.template_id or "1",
        compile_inputs_sha256=compile_inputs.digest(),
        entries=tuple(source_entries),
    )


def collect_transitive_headers(source_path: Path, include_dirs: Sequence[Path]) -> tuple[Path, ...]:
    """Discover local transitive `#include \"...\"` headers reachable from `source_path`."""
    root_src = source_path.resolve()
    search_roots = tuple(p.resolve() for p in include_dirs)
    visited: set[Path] = {root_src}
    discovered: list[Path] = []
    stack: list[Path] = [root_src]
    while stack:
        current = stack.pop()
        if not current.is_file():
            continue
        text = safe_read_bounded(current, root=current.parent, max_bytes=4 << 20).data.decode(
            "utf-8", errors="replace"
        )
        for match in _INCLUDE_RE.finditer(text):
            inc_rel = match.group(1).strip()
            if not inc_rel:
                continue
            for base in (current.parent, *search_roots):
                cand = (base / inc_rel).resolve()
                if cand.is_file() and cand not in visited:
                    visited.add(cand)
                    discovered.append(cand)
                    stack.append(cand)
                    break
    return tuple(sorted(discovered))


def _check_post_compile_resources(
    cand: JitCandidateSpec,
    compiled: CompiledCandidateArtifact,
    *,
    tile_candidates_by_id: Mapping[str, TileCandidate] | None,
) -> tuple[PostCompileResourceCheck | None, str | None, str | None]:
    """Enforce R2-33 post-compile resource reconciliation whenever a TileCandidate, tile_candidate_id, or resource plan is attached."""
    bound_tile: TileCandidate | None = None
    if tile_candidates_by_id is not None:
        if cand.tile_candidate_id is not None and cand.tile_candidate_id in tile_candidates_by_id:
            bound_tile = tile_candidates_by_id[cand.tile_candidate_id]
        elif cand.candidate_id in tile_candidates_by_id:
            bound_tile = tile_candidates_by_id[cand.candidate_id]

    has_plan = cand.resource_plan_path is not None
    if cand.tile_candidate_id is not None:
        if bound_tile is None and not has_plan:
            return (
                None,
                "POST_COMPILE_RESOURCE_CHECK_FAILED",
                f"candidate {cand.candidate_id!r} declares tile_candidate_id={cand.tile_candidate_id!r} "
                "without a matching TileCandidate or resource_plan_path",
            )
        if compiled.tile_candidate_id != cand.tile_candidate_id:
            return (
                None,
                "POST_COMPILE_RESOURCE_CHECK_FAILED",
                f"build receipt tile_candidate_id={compiled.tile_candidate_id!r} disagrees with "
                f"candidate tile_candidate_id={cand.tile_candidate_id!r}",
            )
    if bound_tile is None and not has_plan:
        return None, None, None

    actual_map: dict[Memory | str, int] | None = None
    if compiled.compiler_resources_bytes:
        actual_map = {}
        for arena_name, used_bytes in compiled.compiler_resources_bytes:
            try:
                mem = Memory(arena_name)
            except ValueError as exc:
                return (
                    None,
                    "POST_COMPILE_RESOURCE_CHECK_FAILED",
                    f"unknown compiler resource memory arena {arena_name!r}: {exc}",
                )
            actual_map[mem] = used_bytes

    from mindie_agent.kernel.tile_solve import (
        cross_check_compiled_resources,
        cross_check_resource_plan,
    )

    try:
        if bound_tile is not None:
            check = cross_check_compiled_resources(bound_tile, actual_map)
        else:
            assert cand.resource_plan_path is not None
            plan_file = Path(cand.resource_plan_path).resolve()
            if not plan_file.is_file():
                return (
                    None,
                    "POST_COMPILE_RESOURCE_CHECK_FAILED",
                    f"resource plan file not found: {plan_file}",
                )
            raw_plan = safe_read_bounded(plan_file, root=plan_file.parent, max_bytes=_MAX_PLAN_BYTES)
            if raw_plan.truncated:
                return (
                    None,
                    "POST_COMPILE_RESOURCE_CHECK_FAILED",
                    f"resource plan file exceeds {_MAX_PLAN_BYTES} bytes: {plan_file}",
                )
            rplan_obj = KERNEL_CODEC.loads(raw_plan.data, expect=ResourcePlan)
            if not isinstance(rplan_obj, ResourcePlan):
                return (
                    None,
                    "POST_COMPILE_RESOURCE_CHECK_FAILED",
                    f"invalid ResourcePlan wire file: {plan_file}",
                )
            check = cross_check_resource_plan(
                rplan_obj,
                actual_map,
                candidate_id=cand.tile_candidate_id or cand.candidate_id,
            )
    except (ValueError, KeyError, TypeError) as exc:
        return None, "POST_COMPILE_RESOURCE_CHECK_FAILED", str(exc)

    if check.mode != "post_compile_verified" or not check.verified:
        violations_str = "; ".join(check.violations) if check.violations else "unverified static estimate"
        return (
            check,
            "POST_COMPILE_RESOURCE_CHECK_FAILED",
            (
                f"post-compile resource check rejected candidate {cand.candidate_id!r} "
                f"(mode={check.mode!r}, verified={check.verified}, violations={violations_str})"
            ),
        )
    return check, None, None


def build_jit_specialized_source_set(
    plan: JitSessionPlan,
    compiled_records: Sequence[tuple[JitCandidateSpec, CompiledCandidateArtifact]],
    *,
    base_repo_source_sha256: str | None = None,
) -> SpecializedSourceSet:
    """Build a real SpecializedSourceSet strictly from compile-time source snapshots & compiler-resolved inputs.

    R2-10 invariants:
    - NEVER prefixes defines/params with `candidate_id` or other experiment labels.
    - Preserves compiler flag argument ordering.
    - Uses immutable compile-time `compiled.source_snapshot` bytes/hashes when present
      (NEVER re-hashes post-compile disk files after compilation completed).
    """
    if not compiled_records:
        raise ValueError("cannot build SpecializedSourceSet without compiled candidate records")

    # Deduplicate and sort records strictly by compiler-resolved identity (never candidate_id!).
    dedup_by_key: dict[tuple[str, str, str], tuple[JitCandidateSpec, CompiledCandidateArtifact]] = {}
    for cand, compiled in compiled_records:
        rec_key = (cand.symbol_mapping.physical_entry, compiled.build_key, compiled.artifact_sha256)
        dedup_by_key.setdefault(rec_key, (cand, compiled))
    ordered_records = [dedup_by_key[k] for k in sorted(dedup_by_key)]

    # Collect compile-time snapshots (keyed by resolved content identity + logical path).
    snapshots_by_key: dict[tuple[str, int, str], CapturedSourceFile] = {}
    primary_contents: set[tuple[str, int]] = set()
    abi_digests: set[str] = set()
    defines_by_entry: dict[str, dict[str, str]] = {}
    flags_by_entry: dict[str, tuple[str, ...]] = {}
    entries_set: set[str] = set()
    templates: set[str] = set()

    for cand, compiled in ordered_records:
        snapshot = compiled.source_snapshot
        if not snapshot:
            snapshot = snapshot_candidate_sources(cand, dependency_paths=compiled.dependency_paths)
        for item in snapshot:
            snap_key = (item.content_sha256, item.size_bytes, item.role)
            existing = snapshots_by_key.get(snap_key)
            if existing is None or str(item.path) < str(existing.path):
                snapshots_by_key[snap_key] = item
            if item.is_primary:
                primary_contents.add((item.content_sha256, item.size_bytes))

        phys_entry = cand.symbol_mapping.physical_entry
        abi_digests.add(compiled.abi.digest)
        entries_set.add(phys_entry)
        templates.add(cand.template_id)
        defines_by_entry[phys_entry] = _compiler_resolved_defines_for_candidate(cand)
        flags_by_entry[phys_entry] = _compiler_resolved_flags_for_candidate(cand, compiled)

    # Assign unique deterministic relative POSIX logical paths purely in memory (zero post-compile disk I/O).
    ordered_items = [snapshots_by_key[k] for k in sorted(snapshots_by_key)]
    logical_by_path = _logical_posix_paths([item.path for item in ordered_items])
    used_logical_paths: set[str] = set()
    source_entries: list[SpecializedSourceEntry] = []
    for idx, item in enumerate(ordered_items):
        logical = logical_by_path[item.path]
        if logical in used_logical_paths:
            logical = f"snap_{idx}/{logical}"
        used_logical_paths.add(logical)
        source_entries.append(
            SpecializedSourceEntry(
                logical_path=logical,
                role=item.role,
                content_sha256=item.content_sha256,
                size_bytes=item.size_bytes,
            )
        )
    source_entries.sort(key=lambda e: e.logical_path)

    if base_repo_source_sha256 is not None:
        base_sha = base_repo_source_sha256.removeprefix("sha256:").lower()
        require_sha256(base_sha)
    else:
        raw_base = json.dumps(
            {
                "schema": "mindie-jit-base-sources/1",
                "sources": sorted(primary_contents),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        base_sha = hashlib.sha256(raw_base).hexdigest()

    # Build unprefixed compiler-resolved defines; disambiguate ONLY by physical_entry if two
    # distinct physical entries in one session pass different values for the same macro name.
    all_define_names: set[str] = set()
    for dmap in defines_by_entry.values():
        all_define_names.update(dmap.keys())
    merged_defines: dict[str, str] = {}
    for name in sorted(all_define_names):
        entry_vals = [
            (phys_entry, dmap[name])
            for phys_entry, dmap in sorted(defines_by_entry.items())
            if name in dmap
        ]
        distinct_vals = {val for _, val in entry_vals}
        if len(distinct_vals) == 1:
            merged_defines[name] = entry_vals[0][1]
        else:
            for phys_entry, val in entry_vals:
                merged_defines[f"{phys_entry}::{name}"] = val

    # Preserve exact compiler argument ordering!
    distinct_flag_tuples = {flags for flags in flags_by_entry.values()}
    if len(distinct_flag_tuples) == 1:
        ordered_flags = next(iter(distinct_flag_tuples))
    else:
        flag_list: list[str] = []
        for phys_entry in sorted(flags_by_entry):
            cand_flags = flags_by_entry[phys_entry]
            if cand_flags:
                flag_list.append(f"@{phys_entry}")
                flag_list.extend(cand_flags)
        ordered_flags = tuple(flag_list)

    sorted_abis = sorted(abi_digests)
    combined_abi_sha = (
        sorted_abis[0]
        if len(sorted_abis) == 1
        else hashlib.sha256("|".join(sorted_abis).encode("ascii")).hexdigest()
    )
    compile_inputs = CompileInputsSpec(
        sku=plan.sku,
        abi_sha256=combined_abi_sha,
        defines=tuple(sorted(merged_defines.items())),
        flags=ordered_flags,
        entries=tuple(sorted(entries_set)),
    )
    template_ver = ",".join(sorted(templates)) or "1"
    return SpecializedSourceSet.from_entries(
        base_repo_source_sha256=base_sha,
        generator_id="mindie-jit",
        template_version=template_ver,
        compile_inputs_sha256=compile_inputs.digest(),
        entries=tuple(source_entries),
    )


def _persist_admitted_jit_benefit(
    db_path: Path,
    *,
    session_id: str,
    invocation_id: str,
    plan_sha256: str,
    swap_index: int,
    swap: JitSwapResult,
    source_set: SpecializedSourceSet,
    attributions: tuple[TaskImageAttribution, ...],
) -> bool:
    """Persist one verified release JIT admission as an immutable append-only SQLite record."""
    if not swap.published or swap.rolled_back or swap.purpose != "release" or not attributions:
        return False
    policy = SqlitePolicy(
        create=True,
        readonly=False,
        busy_timeout_ms=5000,
        journal_mode="WAL",
        synchronous="NORMAL",
    )
    conn = open_database(db_path, policy=policy)
    if conn is None:
        return False
    admission_id = f"{invocation_id}:{swap_index}"
    recorded_at_ns = time.time_ns()
    try:
        with transaction(conn):
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jit_benefit_admissions (
                    admission_id TEXT PRIMARY KEY,
                    invocation_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    plan_sha256 TEXT NOT NULL,
                    swap_index INTEGER NOT NULL,
                    recorded_at_ns INTEGER NOT NULL,
                    candidate_id TEXT NOT NULL,
                    physical_entry TEXT NOT NULL,
                    build_key TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    module_generation INTEGER NOT NULL,
                    effective_source_digest TEXT NOT NULL,
                    attributed_task_count INTEGER NOT NULL,
                    paired_abba_json TEXT,
                    UNIQUE (invocation_id, swap_index)
                )
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS jit_benefit_admissions_no_update
                BEFORE UPDATE ON jit_benefit_admissions
                BEGIN
                    SELECT RAISE(ABORT, 'jit_benefit_admissions is append-only immutable');
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS jit_benefit_admissions_no_delete
                BEFORE DELETE ON jit_benefit_admissions
                BEGIN
                    SELECT RAISE(ABORT, 'jit_benefit_admissions is append-only immutable');
                END
                """
            )
            paired_json = (
                json.dumps(
                    {
                        "case_id": swap.paired_abba.case_id,
                        "order_ab_baseline_ms": swap.paired_abba.order_ab_baseline_ms,
                        "order_ab_candidate_ms": swap.paired_abba.order_ab_candidate_ms,
                        "order_ba_candidate_ms": swap.paired_abba.order_ba_candidate_ms,
                        "order_ba_baseline_ms": swap.paired_abba.order_ba_baseline_ms,
                        "order_ab_baseline_device_ms": swap.paired_abba.order_ab_baseline_device_ms,
                        "order_ab_candidate_device_ms": swap.paired_abba.order_ab_candidate_device_ms,
                        "order_ba_candidate_device_ms": swap.paired_abba.order_ba_candidate_device_ms,
                        "order_ba_baseline_device_ms": swap.paired_abba.order_ba_baseline_device_ms,
                        "order_ab_baseline_host_ms": swap.paired_abba.order_ab_baseline_host_ms,
                        "order_ab_candidate_host_ms": swap.paired_abba.order_ab_candidate_host_ms,
                        "order_ba_candidate_host_ms": swap.paired_abba.order_ba_candidate_host_ms,
                        "order_ba_baseline_host_ms": swap.paired_abba.order_ba_baseline_host_ms,
                        "profiler_instrumented": swap.paired_abba.profiler_instrumented,
                        "pair_valid": swap.paired_abba.pair_valid,
                    },
                    sort_keys=True,
                )
                if swap.paired_abba is not None
                else None
            )
            assert swap.module_generation is not None
            conn.execute(
                """
                INSERT INTO jit_benefit_admissions (
                    admission_id, invocation_id, session_id, plan_sha256, swap_index,
                    recorded_at_ns, candidate_id, physical_entry, build_key,
                    artifact_sha256, module_generation, effective_source_digest,
                    attributed_task_count, paired_abba_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    admission_id,
                    invocation_id,
                    session_id,
                    plan_sha256,
                    swap_index,
                    recorded_at_ns,
                    swap.candidate_id,
                    swap.physical_entry,
                    swap.build_key,
                    swap.artifact_sha256,
                    swap.module_generation,
                    source_set.effective_source_digest,
                    len(attributions),
                    paired_json,
                ),
            )
        row = conn.execute(
            """
            SELECT artifact_sha256, effective_source_digest, attributed_task_count
            FROM jit_benefit_admissions
            WHERE admission_id = ?
            """,
            (admission_id,),
        ).fetchone()
        return bool(
            row is not None
            and row[0] == swap.artifact_sha256
            and row[1] == source_set.effective_source_digest
            and int(row[2]) == len(attributions)
        )
    finally:
        conn.close()


def _candidate_needed_later(
    sequence: Sequence[str],
    benchmark_samples: int,
    round_idx: int,
    seq_pos: int,
    candidate_id: str,
) -> bool:
    if candidate_id in sequence[seq_pos + 1 :]:
        return True
    return (round_idx + 1) < benchmark_samples and candidate_id in sequence


class CandidateCompiler(Protocol):
    """Compiler protocol producing verified ELF bytes and canonical `build.py:build_key`."""

    def compile_candidate(
        self,
        candidate: JitCandidateSpec,
        *,
        sdk: str,
        cache_root: Path,
        timeout_s: float,
    ) -> CompiledCandidateArtifact: ...


def resolve_candidate_build_request(
    candidate: JitCandidateSpec,
    *,
    sdk: str,
    abi: ParameterABI,
    source_path: Path | None = None,
) -> BuildRequest:
    """Build a SKU- and purpose-explicit `BuildRequest` directly via S04's canonical `build.py` SSOT."""
    mapping = candidate.symbol_mapping
    purpose = BuildPurpose(candidate.purpose)
    mode = BuildMode.SANITIZER if purpose is BuildPurpose.SANITIZER else BuildMode.RELEASE
    macros = (
        *candidate.defines,
        f"MINDIE_JIT_PHYSICAL_ENTRY={mapping.physical_entry}",
        f"MINDIE_JIT_VARIANT_DIGEST={mapping.variant_digest}",
        f"MINDIE_JIT_SKU={candidate.sku}",
        f"MINDIE_JIT_PURPOSE={purpose.value}",
    )
    constexpr_defines = tuple(f"MINDIE_JIT_PARAM_{k}={v}" for k, v in candidate.specialization_params)
    resolved_source = source_path if source_path is not None else Path(candidate.source_path).resolve()
    return BuildRequest(
        source=resolved_source,
        entries=(mapping.physical_entry,),
        abi=abi,
        mode=mode,
        sdk=sdk,
        includes=tuple(Path(p) for p in candidate.includes),
        macros=macros,
        flags=candidate.flags,
        sku=candidate.sku,
        purpose=purpose,
        template_version=candidate.template_id,
        constexpr_defines=constexpr_defines,
        backend=candidate.backend,
        lowering="direct_elf/1",
        tile_candidate_id=candidate.tile_candidate_id or "",
    )


class DirectElfCandidateCompiler:
    """Real target-local `bisheng` + `ld.lld` compiler delegating strictly to `kernel/build.py`."""

    def compile_candidate(
        self,
        candidate: JitCandidateSpec,
        *,
        sdk: str,
        cache_root: Path,
        timeout_s: float,
    ) -> CompiledCandidateArtifact:
        t_dep0 = time.perf_counter()
        abi_path = Path(candidate.abi_path).resolve()
        if not abi_path.is_file():
            raise FileNotFoundError(f"ParameterABI wire file not found: {abi_path}")
        abi_raw = safe_read_bounded(abi_path, root=abi_path.parent, max_bytes=1 << 20).data
        abi = KERNEL_CODEC.loads(abi_raw, expect=ParameterABI)
        if not isinstance(abi, ParameterABI):
            raise ValueError(f"invalid ParameterABI wire file: {abi_path}")
        source_path = Path(candidate.source_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"kernel source not found: {source_path}")
        req = resolve_candidate_build_request(candidate, sdk=sdk, abi=abi, source_path=source_path)
        dep_check_ms = (time.perf_counter() - t_dep0) * 1000.0

        t_cc0 = time.perf_counter()
        built = compile_device(req, cache_root, timeout_s=timeout_s)
        cc_elapsed_ms = (time.perf_counter() - t_cc0) * 1000.0
        elf_bytes = built.read_verified_elf_bytes()
        dep_file = built.directory / "unit.d"
        dep_paths: tuple[Path, ...] = ()
        if dep_file.is_file():
            dep_paths = read_depfile(dep_file.read_text(encoding="utf-8"), source_path.parent)
        source_snapshot = (
            built.source_snapshot
            if built.source_snapshot
            else snapshot_candidate_sources(candidate, dependency_paths=dep_paths)
        )
        raw_flags = built.compile_flags if built.compile_flags else tuple(candidate.flags)
        compile_flags = tuple(flag for flag in raw_flags if not flag.startswith("-I"))
        preliminary = CompiledCandidateArtifact(
            build_key=built.artifact.build_key,
            elf_bytes=elf_bytes,
            abi=abi,
            cache_hit=built.cache_hit,
            dep_check_ms=dep_check_ms,
            compile_link_ms=0.0 if built.cache_hit else cc_elapsed_ms,
            artifact_sha256=built.artifact.artifact_sha256,
            dependency_paths=dep_paths,
            source_snapshot=source_snapshot,
            compile_flags=compile_flags,
            compiler_resources_bytes=built.compiler_resources_bytes,
            tile_candidate_id=built.tile_candidate_id,
        )
        source_set = build_candidate_specialized_source_set(candidate, preliminary)
        return replace(preliminary, source_set=source_set)


def load_jit_session_plan(plan_path: Path) -> JitSessionPlan:
    """Load and strictly validate a `mindie.jit-session-plan/1` JSON file."""
    resolved = plan_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"JIT session plan not found: {resolved}")
    raw_bytes = safe_read_bounded(resolved, root=resolved.parent, max_bytes=_MAX_PLAN_BYTES)
    if raw_bytes.truncated:
        raise ValueError(f"JIT session plan exceeds {_MAX_PLAN_BYTES} bytes: {resolved}")
    parsed = load_json(raw_bytes.data, max_bytes=_MAX_PLAN_BYTES)
    if not isinstance(parsed, Mapping):
        raise ValueError("JIT session plan root must be a JSON object")
    return JitSessionPlan.from_mapping(parsed)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = max(0, min(len(sorted_vals) - 1, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[rank]


def summarize_jit_latencies(
    breakdowns: Sequence[JitLatencyBreakdown],
    *,
    failed_by_kind: Mapping[JitSampleKind, int] | None = None,
    timeout_by_kind: Mapping[JitSampleKind, int] | None = None,
) -> tuple[JitBenchmarkSummary, ...]:
    """Aggregate p50/p95/max strictly per sample kind; cache hits never satisfy new-tile thresholds."""
    by_kind: dict[JitSampleKind, list[float]] = {}
    for item in breakdowns:
        if item.sample_kind not in by_kind:
            by_kind[item.sample_kind] = []
        if item.sample_kind is JitSampleKind.COLD_START:
            assert item.cold_start_ms is not None
            by_kind[item.sample_kind].append(item.cold_start_ms)
        elif item.sample_kind is JitSampleKind.WARM_CACHE_HIT:
            assert item.warm_cache_hit_ms is not None
            by_kind[item.sample_kind].append(item.warm_cache_hit_ms)
        elif item.sample_kind is JitSampleKind.NEW_TILE_COMPILE:
            assert item.new_tile_compile_ms is not None
            by_kind[item.sample_kind].append(item.new_tile_compile_ms)
        else:
            assert item.param_content_refresh_ms is not None
            by_kind[item.sample_kind].append(item.param_content_refresh_ms)

    all_kinds: set[JitSampleKind] = set(by_kind.keys())
    if failed_by_kind is not None:
        all_kinds.update(k for k, v in failed_by_kind.items() if v > 0)
    if timeout_by_kind is not None:
        all_kinds.update(k for k, v in timeout_by_kind.items() if v > 0)

    summaries: list[JitBenchmarkSummary] = []
    for kind in sorted(all_kinds, key=lambda k: k.value):
        vals = sorted(by_kind[kind]) if kind in by_kind else []
        failed = 0
        if failed_by_kind is not None and kind in failed_by_kind:
            failed = failed_by_kind[kind]
        timeouts = 0
        if timeout_by_kind is not None and kind in timeout_by_kind:
            timeouts = timeout_by_kind[kind]
        valid = len(vals)
        total = valid + failed + timeouts
        if total == 0:
            continue
        hit_rate = 1.0 if (kind is JitSampleKind.WARM_CACHE_HIT and valid > 0) else 0.0
        p50 = _percentile(vals, 50.0) if vals else None
        p95 = _percentile(vals, 95.0) if vals else None
        vmax = vals[-1] if vals else None
        no_errors = failed == 0 and timeouts == 0
        meets_10s = (p95 <= JIT_OPTIMIZATION_TARGET_MS and no_errors) if p95 is not None else False
        meets_15s: bool | None = None
        if kind is JitSampleKind.NEW_TILE_COMPILE:
            meets_15s = (p95 <= JIT_WARM_NEW_TILE_P95_THRESHOLD_MS and no_errors) if p95 is not None else False
        summaries.append(
            JitBenchmarkSummary(
                sample_kind=kind,
                sample_count=total,
                valid_count=valid,
                failed_count=failed,
                timeout_count=timeouts,
                cache_hit_rate=hit_rate,
                p50_ms=p50,
                p95_ms=p95,
                max_ms=vmax,
                meets_10s_target=meets_10s,
                meets_15s_p95_threshold=meets_15s,
            )
        )
    return tuple(summaries)


def dry_run_jit_session_plan(
    plan: JitSessionPlan,
    *,
    capture_graph: bool = True,
) -> dict[str, object]:
    """Validate plan symbols, non-collision, and total-resident HBM peaks offline using the live admission model."""
    by_id = {c.candidate_id: c for c in plan.candidates}
    symbol_map: dict[str, PhysicalSymbolMapping] = {}
    by_physical: dict[str, str] = {}
    collisions: list[str] = []
    for cand in plan.candidates:
        mapping = cand.symbol_mapping
        symbol_map[cand.candidate_id] = mapping
        if mapping.physical_entry in by_physical and by_physical[mapping.physical_entry] != cand.candidate_id:
            collisions.append(
                f"{cand.candidate_id} collides with {by_physical[mapping.physical_entry]} on {mapping.physical_entry}"
            )
        by_physical[mapping.physical_entry] = cand.candidate_id

    # R2-24: Reject zero or unset production cost fields in offline admission!
    cost_errors: list[str] = []
    if plan.baseline_hbm_used_bytes is None or plan.baseline_hbm_used_bytes <= 0:
        cost_errors.append("plan.baseline_hbm_used_bytes must be an explicit positive integer")
    if plan.shadow_state_bytes is None or plan.shadow_state_bytes <= 0:
        cost_errors.append("plan.shadow_state_bytes must be an explicit positive integer")
    if capture_graph:
        if plan.graph_pool_bytes_per_gen is None or plan.graph_pool_bytes_per_gen <= 0:
            cost_errors.append("plan.graph_pool_bytes_per_gen must be an explicit positive integer when capture_graph=True")
        if plan.capture_temp_bytes is None or plan.capture_temp_bytes <= 0:
            cost_errors.append("plan.capture_temp_bytes must be an explicit positive integer when capture_graph=True")
    for cand in plan.candidates:
        if cand.estimated_hbm_bytes is None or cand.estimated_hbm_bytes <= 0:
            cost_errors.append(
                f"candidate {cand.candidate_id!r} estimated_hbm_bytes must be an explicit positive integer"
            )
    if cost_errors:
        return {
            "schema": "mindie.jit-session-dry-run/1",
            "session_id": plan.session_id,
            "plan_sha256": plan.plan_sha256,
            "sku": plan.sku,
            "candidate_symbols": {
                cid: {
                    "logical_entry": m.logical_entry,
                    "physical_entry": m.physical_entry,
                    "variant_digest": m.variant_digest,
                    "is_mix": m.is_mix,
                    "metadata_sections": list(m.metadata_section_names),
                }
                for cid, m in symbol_map.items()
            },
            "symbol_collisions": collisions,
            "cost_estimate_errors": cost_errors,
            "hbm_checks": [],
            "passed": False,
        }

    assert plan.baseline_hbm_used_bytes is not None
    assert plan.shadow_state_bytes is not None
    per_gen_graph_pool = (plan.graph_pool_bytes_per_gen or 0) if capture_graph else 0
    cap_temp = (plan.capture_temp_bytes or 0) if capture_graph else 0

    def _resident_footprint(cand_id: str) -> int:
        c = by_id[cand_id]
        assert c.estimated_hbm_bytes is not None
        return c.estimated_hbm_bytes + c.workspace_bytes + per_gen_graph_pool

    hbm_checks: list[dict[str, object]] = []
    hbm_ok = True
    active_cid: str | None = None
    resident_cids: set[str] = set()
    for idx, cid in enumerate(plan.sequence):
        cand = by_id[cid]
        reusing = plan.reuse_resident_baseline and cid in resident_cids and cid != active_cid
        active_a_bytes = _resident_footprint(active_cid) if active_cid is not None else 0
        retained_bytes = sum(_resident_footprint(r) for r in resident_cids if r != active_cid)
        if reusing:
            est = evaluate_dual_residency_hbm(
                hbm_budget_bytes=plan.hbm_budget_bytes,
                current_used_bytes=plan.baseline_hbm_used_bytes,
                active_a_bytes=active_a_bytes,
                retained_resident_bytes=retained_bytes,
                candidate_b_bytes=0,
                baseline_weights_bytes=0,
                graph_pool_bytes=0,
                workspace_bytes=0,
                shadow_state_bytes=plan.shadow_state_bytes,
                capture_temp_bytes=0,
                has_rollback_baseline=(active_cid is not None),
            )
        else:
            assert cand.estimated_hbm_bytes is not None
            est = evaluate_dual_residency_hbm(
                hbm_budget_bytes=plan.hbm_budget_bytes,
                current_used_bytes=plan.baseline_hbm_used_bytes,
                active_a_bytes=active_a_bytes,
                retained_resident_bytes=retained_bytes,
                candidate_b_bytes=cand.estimated_hbm_bytes,
                baseline_weights_bytes=0,
                graph_pool_bytes=per_gen_graph_pool,
                workspace_bytes=cand.workspace_bytes,
                shadow_state_bytes=plan.shadow_state_bytes,
                capture_temp_bytes=cap_temp,
                has_rollback_baseline=(active_cid is not None),
            )
        if not est.fits:
            hbm_ok = False
        hbm_checks.append(
            {
                "step_index": idx,
                "candidate_id": cid,
                "physical_entry": symbol_map[cid].physical_entry,
                "active_a_bytes": est.active_a_bytes,
                "retained_resident_bytes": est.retained_resident_bytes,
                "peak_bytes": est.peak_bytes,
                "hbm_budget_bytes": est.hbm_budget_bytes,
                "fits": est.fits,
                "strategy": est.strategy,
                "reused_resident": reusing,
            }
        )
        # Update resident set identically to run_jit_session (failed/non-release candidates retire immediately).
        will_publish = (
            est.fits
            and not cand.expect_validation_failure
            and BuildPurpose(cand.purpose) is BuildPurpose.RELEASE
        )
        if will_publish:
            resident_cids.add(cid)
            prev_active = active_cid
            active_cid = cid
            if (
                prev_active is not None
                and prev_active != cid
                and not (
                    plan.reuse_resident_baseline
                    and _candidate_needed_later(plan.sequence, 1, 0, idx, prev_active)
                )
            ):
                resident_cids.discard(prev_active)

    return {
        "schema": "mindie.jit-session-dry-run/1",
        "session_id": plan.session_id,
        "plan_sha256": plan.plan_sha256,
        "sku": plan.sku,
        "candidate_symbols": {
            cid: {
                "logical_entry": m.logical_entry,
                "physical_entry": m.physical_entry,
                "variant_digest": m.variant_digest,
                "is_mix": m.is_mix,
                "metadata_sections": list(m.metadata_section_names),
            }
            for cid, m in symbol_map.items()
        },
        "symbol_collisions": collisions,
        "cost_estimate_errors": [],
        "hbm_checks": hbm_checks,
        "passed": (not collisions) and hbm_ok,
    }


def _build_verified_refs(
    run_id: str,
    worker: Worker,
    bundle: Mapping[str, object],
) -> tuple[VerifiedRunArtifact, ...]:
    source_sha = str(bundle["source_sha256"])
    spec_source_set = bundle.get("specialized_source_set")
    expected_items = bundle["expected"]
    artifacts_items = bundle["artifacts"]
    loads_obj = bundle["loads"]
    captures_items = bundle["captures"]
    windows_items = bundle["windows"]
    csv_bytes = bundle["csv_bytes"]
    elf_by_sha = bundle["elf_bytes_by_sha"]
    assert isinstance(expected_items, tuple)
    assert isinstance(artifacts_items, tuple)
    assert isinstance(loads_obj, LoadLog)
    assert isinstance(captures_items, tuple)
    assert isinstance(windows_items, tuple)
    assert isinstance(csv_bytes, bytes)
    assert isinstance(elf_by_sha, Mapping)
    if spec_source_set is not None and not isinstance(spec_source_set, SpecializedSourceSet):
        raise ValueError("bundle specialized_source_set must be a SpecializedSourceSet")

    plan_doc = DevicePlan(source_sha, expected_items, specialized_source_set=spec_source_set)
    manifest_doc = BuildManifest(source_sha, artifacts_items, specialized_source_set=spec_source_set)
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    dispatch_doc = DispatchLog(captures_items, windows_items, (TraceSource(worker, csv_sha),))

    refs: list[VerifiedRunArtifact] = []

    def _pack(kind: str, rel: str, content: bytes) -> None:
        sha = hashlib.sha256(content).hexdigest()
        refs.append(
            VerifiedRunArtifact(
                RunArtifactRef(
                    kind=kind,
                    schema=f"mindie-{kind}/1",
                    path=rel,
                    sha256=sha,
                    created_at="2026-12-19T00:00:00Z",
                    run_id=run_id,
                ),
                content,
            )
        )

    _pack("device_plan", "plan.json", KERNEL_CODEC.dumps(plan_doc))
    _pack("device_build_manifest", "build.json", KERNEL_CODEC.dumps(manifest_doc))
    _pack("device_loads", "loads.json", KERNEL_CODEC.dumps(loads_obj))
    _pack("device_dispatch", "dispatch.json", KERNEL_CODEC.dumps(dispatch_doc))
    _pack("device_trace", "op_summary.csv", csv_bytes)
    for sha, raw in sorted(elf_by_sha.items()):
        assert isinstance(raw, bytes)
        _pack("device_elf", f"{sha[:12]}.elf", raw)
    return tuple(refs)


def _classify_sample_kind(*, is_first_compile: bool, cache_hit: bool) -> JitSampleKind:
    if is_first_compile and not cache_hit:
        return JitSampleKind.COLD_START
    if cache_hit:
        return JitSampleKind.WARM_CACHE_HIT
    return JitSampleKind.NEW_TILE_COMPILE


def _make_latency_breakdown(
    *,
    kind: JitSampleKind,
    dep_check_ms: float,
    compile_link_ms: float,
    load_ms: float,
    warm_ms: float,
    recapture_ms: float,
    validate_ms: float,
    first_abba_ms: float,
    total_wall_ms: float,
) -> JitLatencyBreakdown:
    effective_compile = 0.0 if kind is JitSampleKind.WARM_CACHE_HIT else compile_link_ms
    return JitLatencyBreakdown(
        sample_kind=kind,
        dep_check_ms=dep_check_ms,
        compile_link_ms=effective_compile,
        load_ms=load_ms,
        warm_ms=warm_ms,
        recapture_ms=recapture_ms,
        validate_ms=validate_ms,
        first_abba_ms=first_abba_ms,
        total_wall_ms=total_wall_ms,
        cold_start_ms=total_wall_ms if kind is JitSampleKind.COLD_START else None,
        warm_cache_hit_ms=total_wall_ms if kind is JitSampleKind.WARM_CACHE_HIT else None,
        new_tile_compile_ms=total_wall_ms if kind is JitSampleKind.NEW_TILE_COMPILE else None,
        param_content_refresh_ms=total_wall_ms if kind is JitSampleKind.PARAM_CONTENT_REFRESH else None,
    )


def _outputs_match_expected(observed: Sequence[float], expected: Sequence[float]) -> bool:
    if len(observed) != len(expected):
        return False
    if any(not math.isfinite(val) for val in observed):
        return False
    return max(abs(a - b) for a, b in zip(observed, expected, strict=True)) <= _ABBA_PARITY_TOLERANCE


def run_jit_session(
    plan: JitSessionPlan,
    *,
    backend: JitExecutionBackend | None = None,
    compiler: CandidateCompiler | None = None,
    validation_cases: Sequence[ShadowValidationCase] | None = None,
    launcher_so: Path | str | None = None,
    capture_graph: bool = True,
    benchmark_samples: int = 1,
    source_sha256: str | None = None,
    external_trace_csv: bytes | None = None,
    trace_scope: Callable[[Callable[[], None]], bytes | None] | None = None,
    tile_candidates_by_id: Mapping[str, TileCandidate] | None = None,
    deadline_ns: int | None = None,
    benefit_ledger_sink: Callable[
        [JitSwapResult, SpecializedSourceSet, tuple[TaskImageAttribution, ...]], bool
    ]
    | None = None,
) -> JitSessionReport:
    """Run one bounded single-worker in-process JIT hot-swap session and verify device attribution."""
    if type(benchmark_samples) is not int or benchmark_samples < 1:
        raise ValueError("benchmark_samples must be a positive integer")

    cache_root = Path(plan.cache_root).resolve()
    cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)

    active_backend: JitExecutionBackend = (
        backend
        if backend is not None
        else DirectElfNativeBackend(
            launcher_so=launcher_so,
            build_dir=cache_root / ".launcher",
            device_id=plan.device_id,
        )
    )
    active_compiler: CandidateCompiler = (
        compiler if compiler is not None else DirectElfCandidateCompiler()
    )
    cases = tuple(validation_cases) if validation_cases is not None else _DEFAULT_VALIDATION_CASES
    if len(cases) < 2:
        raise ValueError("validation_cases must contain at least 2 alternating cases")

    attribution_device_id = (
        active_backend.physical_device_id(plan.device_id)
        if isinstance(active_backend, DirectElfNativeBackend)
        else plan.device_id
    )
    worker = Worker(
        run=plan.session_id,
        replica="worker-0",
        worker_incarnation=plan.worker_id,
        device=attribution_device_id,
        context=f"ctx-dev{attribution_device_id}",
        rank=0,
    )
    selection_key = ActiveSelectionKey(
        worker_id=plan.worker_id,
        region=plan.region,
        role=plan.role,
        phase=plan.phase,
        bucket=plan.bucket,
        concurrent_slot=0,
    )
    runtime = JitRuntime(
        worker=worker,
        sku=plan.sku,
        cache_root=cache_root,
        hbm_budget_bytes=plan.hbm_budget_bytes,
        backend=active_backend,
        default_selection_key=selection_key,
        require_graph_pin_support=plan.require_graph_pin_support,
    )

    caps = runtime.probe_capabilities()
    by_id = {c.candidate_id: c for c in plan.candidates}
    swaps: list[JitSwapResult] = []
    breakdowns: list[JitLatencyBreakdown] = []
    failed_by_kind: Counter[JitSampleKind] = Counter()
    timeout_by_kind: Counter[JitSampleKind] = Counter()
    seen_build_keys: set[str] = set()
    unique_artifacts: set[str] = set()
    compiled_records: list[tuple[JitCandidateSpec, CompiledCandidateArtifact]] = []
    step_counter = 1
    first_compile_done = False
    session_timed_out = False
    rollback_verified: bool | None = False if plan.verify_rollback else None
    invocation_id = uuid.uuid4().hex

    # R2-35: ONE monotonic deadline propagated through every stage of the session.
    work_start_ns = time.monotonic_ns()
    plan_deadline_ns = work_start_ns + int(plan.max_session_seconds * 1_000_000_000)
    if deadline_ns is not None:
        if type(deadline_ns) is not int or deadline_ns < 0:
            raise ValueError(f"deadline_ns must be a non-negative integer, got {deadline_ns!r}")
        deadline_ns = min(deadline_ns, plan_deadline_ns)
    else:
        deadline_ns = plan_deadline_ns

    # R2-21: Separate uninstrumented timed execution from dedicated device-profiler attribution passes
    # whenever DirectElfNativeBackend's built-in profiler is used (no external CSV / custom trace_scope).
    native_separated_profiling = (
        trace_scope is None
        and external_trace_csv is None
        and isinstance(active_backend, DirectElfNativeBackend)
        and caps.runtime_available
    )
    record_runtime_attr = not native_separated_profiling
    prof_root = cache_root / ".profiler" / f"{plan.session_id}-{invocation_id[:10]}"
    prof_csv_chunks: list[bytes] = []
    prof_pass_counter = 0
    attributed_mod_gens: set[int] = set()

    def _run_profiler_attribution_pass(tag: str) -> None:
        nonlocal step_counter, prof_pass_counter
        if not native_separated_profiling:
            return
        assert isinstance(active_backend, DirectElfNativeBackend)
        _check_session_deadline_ns(deadline_ns, f"profiler_attribution:{tag}:pre")
        prof_pass_counter += 1
        pass_dir = prof_root / f"pass_{prof_pass_counter:02d}_{tag}"

        def _attributed_step() -> None:
            nonlocal step_counter
            with runtime.step_lease(step_counter, selection_key=selection_key) as attr_lease:
                step_counter += 1
                runtime.execute_leased_step(
                    attr_lease,
                    inputs=cases[0].inputs,
                    record_attribution=True,
                )

        chunk = active_backend.run_with_device_profiler(
            _attributed_step,
            output_dir=pass_dir,
            device_id=plan.device_id,
            deadline_ns=deadline_ns,
        )
        if chunk is not None:
            prof_csv_chunks.append(chunk)
        _check_session_deadline_ns(deadline_ns, f"profiler_attribution:{tag}:post")

    def _release_open_leases(
        leases: Sequence[StepExecutionLease],
        *,
        execute_inputs: Sequence[float] | None = None,
    ) -> None:
        for lease in leases:
            if not runtime.is_lease_open(lease):
                continue
            try:
                if execute_inputs is not None:
                    runtime.execute_leased_step(
                        lease,
                        inputs=execute_inputs,
                        record_attribution=record_runtime_attr,
                    )
            finally:
                if runtime.is_lease_open(lease):
                    runtime.release_step(lease)

    def _run_paired_abba(
        *,
        baseline_handle: GenerationHandle,
        candidate_handle: GenerationHandle,
        baseline_leases: Sequence[StepExecutionLease],
        pair_case: ShadowValidationCase,
    ) -> tuple[PairedAbBaMeasurement, float]:
        """Execute balanced A(c0) -> B(c0) -> B(c0) -> A(c0) with IDENTICAL per-arm timing boundaries.

        R2-21:
        - ZERO `release_step()` calls inside ANY timed arm (all 4 arms time strictly `execute_leased_step`).
        - Uninstrumented when native separated profiling is active (`profiler_instrumented=False`).
        - Reports device execution latency (`outcome.duration_ns`) and host orchestration latency independently.
        """
        nonlocal step_counter
        assert len(baseline_leases) == 2
        lease_a_ab, lease_a_ba = baseline_leases
        _check_session_deadline_ns(deadline_ns, "paired_abba_start")
        t_pair0 = time.perf_counter()

        def _time_arm(
            lease: StepExecutionLease,
            arm_stage: str,
        ) -> tuple[list[float], float, float, float]:
            _check_session_deadline_ns(deadline_ns, arm_stage)
            t0 = time.perf_counter()
            out_vals, outcome = runtime.execute_leased_step(
                lease,
                inputs=pair_case.inputs,
                record_attribution=record_runtime_attr,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            dev_ms = outcome.duration_ns / 1_000_000.0
            host_ms = (
                outcome.host_orchestration_ns / 1_000_000.0
                if (wall_ms < dev_ms and outcome.host_orchestration_ns > 0)
                else max(0.0, wall_ms - dev_ms)
            )
            _check_session_deadline_ns(deadline_ns, f"{arm_stage}:post")
            return out_vals, wall_ms, dev_ms, host_ms

        # AB block: baseline A(c0), then candidate B(c0) — identical boundaries, release OUTSIDE timer!
        out_ab_a, ab_a_ms, ab_a_dev_ms, ab_a_host_ms = _time_arm(lease_a_ab, "paired_abba_ab_baseline")
        runtime.release_step(lease_a_ab)

        with runtime.step_lease(step_counter, selection_key=selection_key) as lease_b_ab:
            step_counter += 1
            out_ab_b, ab_b_ms, ab_b_dev_ms, ab_b_host_ms = _time_arm(lease_b_ab, "paired_abba_ab_candidate")

        # BA block: candidate B(c0), then baseline A(c0) on identical frozen inputs — identical boundaries!
        with runtime.step_lease(step_counter, selection_key=selection_key) as lease_b_ba:
            step_counter += 1
            out_ba_b, ba_b_ms, ba_b_dev_ms, ba_b_host_ms = _time_arm(lease_b_ba, "paired_abba_ba_candidate")

        out_ba_a, ba_a_ms, ba_a_dev_ms, ba_a_host_ms = _time_arm(lease_a_ba, "paired_abba_ba_baseline")
        runtime.release_step(lease_a_ba)

        total_abba_ms = (time.perf_counter() - t_pair0) * 1000.0
        pair_valid = (
            baseline_handle.native_handle.module_generation != candidate_handle.native_handle.module_generation
            and _outputs_match_expected(out_ab_a, pair_case.expected_outputs)
            and _outputs_match_expected(out_ab_b, pair_case.expected_outputs)
            and _outputs_match_expected(out_ba_b, pair_case.expected_outputs)
            and _outputs_match_expected(out_ba_a, pair_case.expected_outputs)
        )
        measurement = PairedAbBaMeasurement(
            case_id=pair_case.case_id,
            order_ab_baseline_ms=ab_a_ms,
            order_ab_candidate_ms=ab_b_ms,
            order_ba_candidate_ms=ba_b_ms,
            order_ba_baseline_ms=ba_a_ms,
            baseline_handle_generation=baseline_handle.native_handle.module_generation,
            candidate_handle_generation=candidate_handle.native_handle.module_generation,
            pair_valid=pair_valid,
            order_ab_baseline_device_ms=ab_a_dev_ms,
            order_ab_candidate_device_ms=ab_b_dev_ms,
            order_ba_candidate_device_ms=ba_b_dev_ms,
            order_ba_baseline_device_ms=ba_a_dev_ms,
            order_ab_baseline_host_ms=ab_a_host_ms,
            order_ab_candidate_host_ms=ab_b_host_ms,
            order_ba_candidate_host_ms=ba_b_host_ms,
            order_ba_baseline_host_ms=ba_a_host_ms,
            profiler_instrumented=(trace_scope is not None),
        )
        return measurement, total_abba_ms

    def _execute_session_swaps() -> None:
        nonlocal step_counter, first_compile_done, session_timed_out, rollback_verified
        # Confirm generation-qualified serving-worker runtime lookup is active in-process.
        _serving_reg, serving_rt = resolve_serving_worker_runtime(
            plan.worker_id, expected_process_generation=runtime.process_generation
        )
        assert serving_rt is runtime

        active_handle: GenerationHandle | None = None
        resident_handles_by_candidate: dict[str, GenerationHandle] = {}

        for round_idx in range(benchmark_samples):
            if session_timed_out:
                break
            for seq_pos, cid in enumerate(plan.sequence):
                cand = by_id[cid]
                mapping = cand.symbol_mapping
                t_iter0 = time.perf_counter()

                if time.monotonic_ns() > deadline_ns:
                    timeout_kind = (
                        JitSampleKind.COLD_START if not first_compile_done else JitSampleKind.NEW_TILE_COMPILE
                    )
                    timeout_by_kind[timeout_kind] += 1
                    session_timed_out = True
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key="",
                            artifact_sha256="",
                            purpose=cand.purpose,
                            module_generation=None,
                            function_generation=None,
                            graph_generation=None,
                            pin_status=GraphPinStatus.NOT_CAPTURING,
                            final_state=JitGenerationState.FAILED,
                            state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                            published=False,
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            error_code="SESSION_TIMEOUT",
                            error_message="bounded JIT session exceeded max_session_seconds",
                        )
                    )
                    break

                # Reuse exact resident generation if configured and still loaded in DRAINING state.
                if (
                    plan.reuse_resident_baseline
                    and cid in resident_handles_by_candidate
                    and resident_handles_by_candidate[cid].state is JitGenerationState.DRAINING
                ):
                    prev_active = active_handle
                    reused = resident_handles_by_candidate[cid]
                    t_rb0 = time.perf_counter()
                    reuse_baseline_leases: list[StepExecutionLease] = []
                    restored_sel = None
                    paired_reuse: PairedAbBaMeasurement | None = None
                    first_abba_ms = 0.0
                    try:
                        _check_session_deadline_ns(deadline_ns, "resident_reuse_start")
                        if prev_active is not None:
                            reuse_baseline_leases.append(runtime.acquire(step_counter, selection_key=selection_key))
                            step_counter += 1
                            reuse_baseline_leases.append(runtime.acquire(step_counter, selection_key=selection_key))
                            step_counter += 1
                        restored_sel = runtime.reactivate_resident(
                            reused,
                            runtime.current_epoch(selection_key),
                            selection_key=selection_key,
                            effective_step=step_counter,
                        )
                        active_handle = reused
                        if prev_active is not None:
                            paired_reuse, first_abba_ms = _run_paired_abba(
                                baseline_handle=prev_active,
                                candidate_handle=reused,
                                baseline_leases=reuse_baseline_leases,
                                pair_case=cases[0],
                            )
                        else:
                            t_s0 = time.perf_counter()
                            with runtime.step_lease(step_counter, selection_key=selection_key) as lease:
                                step_counter += 1
                                runtime.execute_leased_step(
                                    lease,
                                    inputs=cases[0].inputs,
                                    record_attribution=record_runtime_attr,
                                )
                            first_abba_ms = (time.perf_counter() - t_s0) * 1000.0
                        t_rb1 = time.perf_counter()
                        rb_ms = (t_rb1 - t_rb0) * 1000.0
                        if restored_sel.module_generation not in attributed_mod_gens:
                            _run_profiler_attribution_pass(f"reuse_gen_{restored_sel.module_generation}")
                            attributed_mod_gens.add(restored_sel.module_generation)
                    except TimeoutError as exc:
                        timeout_by_kind[JitSampleKind.WARM_CACHE_HIT] += 1
                        session_timed_out = True
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=reused.build_identity.build_key,
                                artifact_sha256=reused.build_identity.artifact_sha256,
                                purpose=cand.purpose,
                                module_generation=(
                                    restored_sel.module_generation
                                    if restored_sel is not None
                                    else reused.native_handle.module_generation
                                ),
                                function_generation=(
                                    restored_sel.function_generation
                                    if restored_sel is not None
                                    else reused.native_handle.function_generation
                                ),
                                graph_generation=(
                                    restored_sel.graph_generation
                                    if restored_sel is not None
                                    else (reused.graph_handle.graph_generation if reused.graph_handle is not None else None)
                                ),
                                pin_status=(
                                    reused.graph_handle.pin_status
                                    if reused.graph_handle is not None
                                    else GraphPinStatus.NOT_CAPTURING
                                ),
                                final_state=reused.state,
                                state_history=tuple(reused.state_history),
                                published=(restored_sel is not None),
                                rolled_back=False,
                                baseline_intact=True,
                                admitted_to_benefit_ledger=False,
                                validation=reused.validation_report,
                                hbm_check=reused.hbm_estimate,
                                error_code="STAGE_TIMEOUT",
                                error_message=str(exc),
                            )
                        )
                        break
                    finally:
                        _release_open_leases(reuse_baseline_leases)

                    assert restored_sel is not None
                    pair_ok = paired_reuse is None or paired_reuse.pair_valid
                    bd: JitLatencyBreakdown | None = None
                    if pair_ok:
                        bd = _make_latency_breakdown(
                            kind=JitSampleKind.WARM_CACHE_HIT,
                            dep_check_ms=0.0,
                            compile_link_ms=0.0,
                            load_ms=0.0,
                            warm_ms=0.0,
                            recapture_ms=0.0,
                            validate_ms=0.0,
                            first_abba_ms=first_abba_ms,
                            total_wall_ms=rb_ms,
                        )
                        breakdowns.append(bd)
                    else:
                        failed_by_kind[JitSampleKind.WARM_CACHE_HIT] += 1
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key=reused.build_identity.build_key,
                            artifact_sha256=reused.build_identity.artifact_sha256,
                            purpose=cand.purpose,
                            module_generation=restored_sel.module_generation,
                            function_generation=restored_sel.function_generation,
                            graph_generation=restored_sel.graph_generation,
                            pin_status=(
                                reused.graph_handle.pin_status
                                if reused.graph_handle is not None
                                else GraphPinStatus.NOT_CAPTURING
                            ),
                            final_state=reused.state,
                            state_history=tuple(reused.state_history),
                            published=True,
                            rolled_back=False,
                            baseline_intact=True,
                            admitted_to_benefit_ledger=False,
                            validation=reused.validation_report,
                            hbm_check=reused.hbm_estimate,
                            latency=bd,
                            paired_abba=paired_reuse,
                            error_code=None if pair_ok else "PAIRED_ABBA_INVALID",
                            error_message=None if pair_ok else "paired AB/BA validation failed during resident reuse",
                        )
                    )
                    keep_for_rollback = plan.verify_rollback and (
                        round_idx == benchmark_samples - 1 and seq_pos == len(plan.sequence) - 1
                    )
                    if (
                        prev_active is not None
                        and prev_active is not reused
                        and not keep_for_rollback
                        and not _candidate_needed_later(
                            plan.sequence, benchmark_samples, round_idx, seq_pos, prev_active.candidate.candidate_id
                        )
                    ):
                        try:
                            runtime.retire(prev_active, deadline_ns=deadline_ns)
                            resident_handles_by_candidate.pop(prev_active.candidate.candidate_id, None)
                        except TimeoutError:
                            timeout_by_kind[JitSampleKind.WARM_CACHE_HIT] += 1
                            session_timed_out = True
                            swaps[-1] = replace(
                                swaps[-1],
                                error_code="STAGE_TIMEOUT",
                                error_message="session deadline exceeded during generation retirement",
                            )
                            break
                    continue

                # Step 1: Compile or fetch from Tier-1 cache under exact monotonic deadline (no 1s floor!).
                remaining_s = _remaining_session_seconds(deadline_ns)
                try:
                    if remaining_s <= 0.0:
                        raise TimeoutError("JIT session deadline exceeded before compilation")
                    compiled = active_compiler.compile_candidate(
                        cand,
                        sdk=plan.sdk,
                        cache_root=cache_root,
                        timeout_s=remaining_s,
                    )
                    _check_session_deadline_ns(deadline_ns, "post_compile")
                except TimeoutError as exc:
                    timeout_kind = (
                        JitSampleKind.COLD_START if not first_compile_done else JitSampleKind.NEW_TILE_COMPILE
                    )
                    timeout_by_kind[timeout_kind] += 1
                    session_timed_out = True
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key="",
                            artifact_sha256="",
                            purpose=cand.purpose,
                            module_generation=None,
                            function_generation=None,
                            graph_generation=None,
                            pin_status=GraphPinStatus.NOT_CAPTURING,
                            final_state=JitGenerationState.FAILED,
                            state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                            published=False,
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            error_code="COMPILE_TIMEOUT",
                            error_message=str(exc) or f"candidate {cand.candidate_id!r} compilation timed out",
                        )
                    )
                    break
                except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
                    fail_kind = (
                        JitSampleKind.COLD_START if not first_compile_done else JitSampleKind.NEW_TILE_COMPILE
                    )
                    failed_by_kind[fail_kind] += 1
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key="",
                            artifact_sha256="",
                            purpose=cand.purpose,
                            module_generation=None,
                            function_generation=None,
                            graph_generation=None,
                            pin_status=GraphPinStatus.NOT_CAPTURING,
                            final_state=JitGenerationState.FAILED,
                            state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                            published=False,
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            error_code="COMPILE_FAILED",
                            error_message=str(exc),
                        )
                    )
                    continue

                # R2-10: Capture immutable compile-time source snapshot immediately if custom compiler omitted it!
                if not compiled.source_snapshot or compiled.source_set is None:
                    snap = (
                        compiled.source_snapshot
                        if compiled.source_snapshot
                        else snapshot_candidate_sources(cand, dependency_paths=compiled.dependency_paths)
                    )
                    c_flags = compiled.compile_flags if compiled.compile_flags else tuple(cand.flags)
                    compiled_with_snap = replace(compiled, source_snapshot=snap, compile_flags=c_flags)
                    compiled = replace(
                        compiled_with_snap,
                        source_set=build_candidate_specialized_source_set(cand, compiled_with_snap),
                    )

                is_cache_hit = compiled.cache_hit or (compiled.build_key in seen_build_keys)
                sample_kind = _classify_sample_kind(
                    is_first_compile=(not first_compile_done),
                    cache_hit=is_cache_hit,
                )
                first_compile_done = True
                seen_build_keys.add(compiled.build_key)

                # Verify authoritative build artifact digest before caching, loading, or recording!
                actual_elf_sha = hashlib.sha256(compiled.elf_bytes).hexdigest()
                if actual_elf_sha != compiled.artifact_sha256:
                    failed_by_kind[sample_kind] += 1
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key=compiled.build_key,
                            artifact_sha256=compiled.artifact_sha256,
                            purpose=cand.purpose,
                            module_generation=None,
                            function_generation=None,
                            graph_generation=None,
                            pin_status=GraphPinStatus.NOT_CAPTURING,
                            final_state=JitGenerationState.FAILED,
                            state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                            published=False,
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            error_code="ARTIFACT_DIGEST_MISMATCH",
                            error_message=(
                                f"compiled ELF bytes digest {actual_elf_sha} disagrees with "
                                f"authoritative artifact_sha256 {compiled.artifact_sha256}"
                            ),
                        )
                    )
                    continue

                elf_sha = compiled.artifact_sha256
                unique_artifacts.add(elf_sha)
                compiled_records.append((cand, compiled))

                # R2-33: Post-compile resource verification gate BEFORE loading/publication!
                cand_resource_check, res_err_code, res_err_msg = _check_post_compile_resources(
                    cand,
                    compiled,
                    tile_candidates_by_id=tile_candidates_by_id,
                )
                if res_err_code is not None:
                    failed_by_kind[sample_kind] += 1
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key=compiled.build_key,
                            artifact_sha256=elf_sha,
                            purpose=cand.purpose,
                            module_generation=None,
                            function_generation=None,
                            graph_generation=None,
                            pin_status=GraphPinStatus.NOT_CAPTURING,
                            final_state=JitGenerationState.FAILED,
                            state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                            published=False,
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            resource_check=cand_resource_check,
                            error_code=res_err_code,
                            error_message=res_err_msg,
                        )
                    )
                    continue

                # Hold two in-flight leases on active A for balanced AB & BA measurement (exception-safe!).
                inflight_a_leases: list[StepExecutionLease] = []
                cand_handle: GenerationHandle | None = None
                prev_active = None
                selection = None
                paired_abba: PairedAbBaMeasurement | None = None
                val_report = None
                validate_ms = 0.0
                first_abba_ms = 0.0
                total_wall_ms = 0.0
                stage_timeout_exc: TimeoutError | None = None

                try:
                    _check_session_deadline_ns(deadline_ns, "pre_prepare")
                    if active_handle is not None:
                        inflight_a_leases.append(runtime.acquire(step_counter, selection_key=selection_key))
                        step_counter += 1
                        inflight_a_leases.append(runtime.acquire(step_counter, selection_key=selection_key))
                        step_counter += 1

                    # Step 2: Prepare -> Load -> Warm -> Capture with authoritative digest & full HBM accounting.
                    try:
                        cand_handle = runtime.prepare(
                            cand,
                            elf_bytes=compiled.elf_bytes,
                            abi=compiled.abi,
                            build_key=compiled.build_key,
                            expected_artifact_sha256=compiled.artifact_sha256,
                            selection_key=selection_key,
                            current_used_hbm_bytes=plan.baseline_hbm_used_bytes,
                            graph_pool_bytes=plan.graph_pool_bytes_per_gen,
                            shadow_state_bytes=plan.shadow_state_bytes,
                            capture_temp_bytes=plan.capture_temp_bytes,
                            capture_graph=capture_graph,
                            deadline_ns=deadline_ns,
                            record_aux_invocations=record_runtime_attr,
                        )
                    except TimeoutError as exc:
                        stage_timeout_exc = exc
                    except (MemoryError, ValueError, RuntimeError) as exc:
                        _release_open_leases(inflight_a_leases, execute_inputs=cases[0].inputs)
                        failed_by_kind[sample_kind] += 1
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=compiled.build_key,
                                artifact_sha256=elf_sha,
                                purpose=cand.purpose,
                                module_generation=None,
                                function_generation=None,
                                graph_generation=None,
                                pin_status=GraphPinStatus.NOT_CAPTURING,
                                final_state=JitGenerationState.FAILED,
                                state_history=(JitGenerationState.PREPARE, JitGenerationState.FAILED),
                                published=False,
                                rolled_back=False,
                                baseline_intact=active_handle is not None,
                                admitted_to_benefit_ledger=False,
                                resource_check=cand_resource_check,
                                error_code="PREPARE_FAILED",
                                error_message=str(exc),
                            )
                        )
                        continue

                    if stage_timeout_exc is not None:
                        raise stage_timeout_exc

                    assert cand_handle is not None
                    if cand_handle.state is JitGenerationState.FAILED:
                        # Capture/pin failed: retire B immediately without touching active A!
                        failed_graph_gen = (
                            cand_handle.graph_handle.graph_generation
                            if cand_handle.graph_handle is not None
                            else None
                        )
                        failed_pin_status = (
                            cand_handle.graph_handle.pin_status
                            if cand_handle.graph_handle is not None
                            else GraphPinStatus.PIN_FAILED
                        )
                        runtime.retire(cand_handle)
                        _release_open_leases(inflight_a_leases, execute_inputs=cases[0].inputs)
                        failed_by_kind[sample_kind] += 1
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=compiled.build_key,
                                artifact_sha256=elf_sha,
                                purpose=cand.purpose,
                                module_generation=cand_handle.native_handle.module_generation,
                                function_generation=cand_handle.native_handle.function_generation,
                                graph_generation=failed_graph_gen,
                                pin_status=failed_pin_status,
                                final_state=cand_handle.state,
                                state_history=tuple(cand_handle.state_history),
                                published=False,
                                rolled_back=False,
                                baseline_intact=active_handle is not None,
                                admitted_to_benefit_ledger=False,
                                hbm_check=cand_handle.hbm_estimate,
                                resource_check=cand_resource_check,
                                error_code=cand_handle.error_code,
                                error_message=cand_handle.error_message,
                            )
                        )
                        continue

                    # Step 3: Isolated shadow-copy validation under monotonic deadline
                    t_val0 = time.perf_counter()
                    val_report = runtime.validate(
                        cand_handle,
                        cases,
                        deadline_ns=deadline_ns,
                        record_aux_invocations=record_runtime_attr,
                    )
                    validate_ms = (time.perf_counter() - t_val0) * 1000.0

                    if not val_report.passed:
                        # Validation rejected candidate: NEVER publish, NEVER corrupt A, NEVER enter ledger!
                        rejected_graph_gen = (
                            cand_handle.graph_handle.graph_generation
                            if cand_handle.graph_handle is not None
                            else None
                        )
                        rejected_pin_status = (
                            cand_handle.graph_handle.pin_status
                            if cand_handle.graph_handle is not None
                            else GraphPinStatus.NOT_CAPTURING
                        )
                        runtime.retire(cand_handle)
                        _release_open_leases(inflight_a_leases, execute_inputs=cases[0].inputs)
                        failed_by_kind[sample_kind] += 1
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=compiled.build_key,
                                artifact_sha256=elf_sha,
                                purpose=cand.purpose,
                                module_generation=cand_handle.native_handle.module_generation,
                                function_generation=cand_handle.native_handle.function_generation,
                                graph_generation=rejected_graph_gen,
                                pin_status=rejected_pin_status,
                                final_state=cand_handle.state,
                                state_history=tuple(cand_handle.state_history),
                                published=False,
                                rolled_back=False,
                                baseline_intact=active_handle is not None,
                                admitted_to_benefit_ledger=False,
                                validation=val_report,
                                hbm_check=cand_handle.hbm_estimate,
                                resource_check=cand_resource_check,
                                error_code=cand_handle.error_code,
                                error_message=cand_handle.error_message,
                            )
                        )
                        continue

                    # R2-22: Block expected-negative candidates BEFORE activation even if validation unexpectedly passed!
                    if cand.expect_validation_failure:
                        blocked_neg_graph_gen = (
                            cand_handle.graph_handle.graph_generation
                            if cand_handle.graph_handle is not None
                            else None
                        )
                        blocked_neg_pin_status = (
                            cand_handle.graph_handle.pin_status
                            if cand_handle.graph_handle is not None
                            else GraphPinStatus.NOT_CAPTURING
                        )
                        runtime.retire(cand_handle)
                        _release_open_leases(inflight_a_leases, execute_inputs=cases[0].inputs)
                        failed_by_kind[sample_kind] += 1
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=compiled.build_key,
                                artifact_sha256=elf_sha,
                                purpose=cand.purpose,
                                module_generation=cand_handle.native_handle.module_generation,
                                function_generation=cand_handle.native_handle.function_generation,
                                graph_generation=blocked_neg_graph_gen,
                                pin_status=blocked_neg_pin_status,
                                final_state=cand_handle.state,
                                state_history=tuple(cand_handle.state_history),
                                published=False,
                                rolled_back=False,
                                baseline_intact=active_handle is not None,
                                admitted_to_benefit_ledger=False,
                                validation=val_report,
                                hbm_check=cand_handle.hbm_estimate,
                                resource_check=cand_resource_check,
                                error_code="EXPECTED_VALIDATION_FAILURE_UNEXPECTEDLY_PASSED",
                                error_message=(
                                    f"candidate {cand.candidate_id!r} has expect_validation_failure=True "
                                    "but shadow validation unexpectedly passed; activation blocked before publish"
                                ),
                            )
                        )
                        continue

                    # Step 4: Enforce release-only publish (diagnostic builds never publish or enter accepted benefit).
                    if BuildPurpose(cand.purpose) is not BuildPurpose.RELEASE:
                        blocked_graph_gen = (
                            cand_handle.graph_handle.graph_generation
                            if cand_handle.graph_handle is not None
                            else None
                        )
                        blocked_pin_status = (
                            cand_handle.graph_handle.pin_status
                            if cand_handle.graph_handle is not None
                            else GraphPinStatus.NOT_CAPTURING
                        )
                        runtime.retire(cand_handle)
                        _release_open_leases(inflight_a_leases, execute_inputs=cases[0].inputs)
                        failed_by_kind[sample_kind] += 1
                        swaps.append(
                            JitSwapResult(
                                candidate_id=cand.candidate_id,
                                logical_entry=cand.logical_entry,
                                physical_entry=mapping.physical_entry,
                                variant_digest=mapping.variant_digest,
                                build_key=compiled.build_key,
                                artifact_sha256=elf_sha,
                                purpose=cand.purpose,
                                module_generation=cand_handle.native_handle.module_generation,
                                function_generation=cand_handle.native_handle.function_generation,
                                graph_generation=blocked_graph_gen,
                                pin_status=blocked_pin_status,
                                final_state=cand_handle.state,
                                state_history=tuple(cand_handle.state_history),
                                published=False,
                                rolled_back=False,
                                baseline_intact=active_handle is not None,
                                admitted_to_benefit_ledger=False,
                                validation=val_report,
                                hbm_check=cand_handle.hbm_estimate,
                                resource_check=cand_resource_check,
                                error_code="NON_RELEASE_PUBLISH_BLOCKED",
                                error_message=(
                                    f"non-release candidate purpose={cand.purpose!r} cannot publish or enter accepted benefit"
                                ),
                            )
                        )
                        continue

                    # Step 4b: Step-boundary CAS publish -> active
                    _check_session_deadline_ns(deadline_ns, "pre_activate")
                    prev_active = active_handle
                    expected_epoch = runtime.current_epoch(selection_key)
                    selection = runtime.activate(
                        cand_handle,
                        expected_epoch,
                        selection_key=selection_key,
                        effective_step=step_counter,
                    )
                    active_handle = cand_handle
                    resident_handles_by_candidate[cid] = cand_handle

                    # Step 5: Balanced paired AB/BA on identical frozen case (or cold-start baseline steps)!
                    if prev_active is not None:
                        paired_abba, first_abba_ms = _run_paired_abba(
                            baseline_handle=prev_active,
                            candidate_handle=cand_handle,
                            baseline_leases=inflight_a_leases,
                            pair_case=cases[0],
                        )
                    else:
                        _check_session_deadline_ns(deadline_ns, "cold_start_step_1")
                        t_base0 = time.perf_counter()
                        with runtime.step_lease(step_counter, selection_key=selection_key) as lease_1:
                            step_counter += 1
                            runtime.execute_leased_step(
                                lease_1,
                                inputs=cases[0].inputs,
                                record_attribution=record_runtime_attr,
                            )
                        _check_session_deadline_ns(deadline_ns, "cold_start_step_2")
                        with runtime.step_lease(step_counter, selection_key=selection_key) as lease_2:
                            step_counter += 1
                            runtime.execute_leased_step(
                                lease_2,
                                inputs=cases[1].inputs,
                                record_attribution=record_runtime_attr,
                            )
                        first_abba_ms = (time.perf_counter() - t_base0) * 1000.0
                    total_wall_ms = (time.perf_counter() - t_iter0) * 1000.0

                    # R2-21: Dedicated separated profiler attribution pass AFTER uninstrumented timing completes!
                    if selection.module_generation not in attributed_mod_gens:
                        _run_profiler_attribution_pass(f"gen_{selection.module_generation}")
                        attributed_mod_gens.add(selection.module_generation)
                except TimeoutError as exc:
                    timeout_by_kind[sample_kind] += 1
                    session_timed_out = True
                    swaps.append(
                        JitSwapResult(
                            candidate_id=cand.candidate_id,
                            logical_entry=cand.logical_entry,
                            physical_entry=mapping.physical_entry,
                            variant_digest=mapping.variant_digest,
                            build_key=compiled.build_key,
                            artifact_sha256=elf_sha,
                            purpose=cand.purpose,
                            module_generation=(
                                selection.module_generation
                                if selection is not None
                                else (cand_handle.native_handle.module_generation if cand_handle is not None else None)
                            ),
                            function_generation=(
                                selection.function_generation
                                if selection is not None
                                else (cand_handle.native_handle.function_generation if cand_handle is not None else None)
                            ),
                            graph_generation=(
                                selection.graph_generation
                                if selection is not None
                                else (
                                    cand_handle.graph_handle.graph_generation
                                    if (cand_handle is not None and cand_handle.graph_handle is not None)
                                    else None
                                )
                            ),
                            pin_status=(
                                cand_handle.graph_handle.pin_status
                                if (cand_handle is not None and cand_handle.graph_handle is not None)
                                else GraphPinStatus.NOT_CAPTURING
                            ),
                            final_state=(
                                cand_handle.state if cand_handle is not None else JitGenerationState.FAILED
                            ),
                            state_history=(
                                tuple(cand_handle.state_history)
                                if cand_handle is not None
                                else (JitGenerationState.PREPARE, JitGenerationState.FAILED)
                            ),
                            published=(selection is not None),
                            rolled_back=False,
                            baseline_intact=active_handle is not None,
                            admitted_to_benefit_ledger=False,
                            validation=val_report,
                            hbm_check=cand_handle.hbm_estimate if cand_handle is not None else None,
                            resource_check=cand_resource_check,
                            error_code="STAGE_TIMEOUT",
                            error_message=str(exc),
                        )
                    )
                    break
                finally:
                    _release_open_leases(inflight_a_leases)

                assert cand_handle is not None and selection is not None and val_report is not None

                # Drain and retire previous generation unless needed later or held for in-same-runtime rollback.
                keep_for_rollback = plan.verify_rollback and (
                    round_idx == benchmark_samples - 1 and seq_pos == len(plan.sequence) - 1
                )
                retire_timeout_err: str | None = None
                if (
                    prev_active is not None
                    and not keep_for_rollback
                    and not (
                        plan.reuse_resident_baseline
                        and _candidate_needed_later(
                            plan.sequence, benchmark_samples, round_idx, seq_pos, prev_active.candidate.candidate_id
                        )
                    )
                ):
                    try:
                        runtime.retire(prev_active, deadline_ns=deadline_ns)
                        resident_handles_by_candidate.pop(prev_active.candidate.candidate_id, None)
                    except TimeoutError as exc:
                        timeout_by_kind[sample_kind] += 1
                        session_timed_out = True
                        retire_timeout_err = str(exc)

                pair_ok = (paired_abba is None or paired_abba.pair_valid) and retire_timeout_err is None
                breakdown: JitLatencyBreakdown | None = None
                if pair_ok:
                    breakdown = _make_latency_breakdown(
                        kind=sample_kind,
                        dep_check_ms=compiled.dep_check_ms,
                        compile_link_ms=compiled.compile_link_ms,
                        load_ms=cand_handle.load_ms,
                        warm_ms=cand_handle.warm_ms,
                        recapture_ms=cand_handle.recapture_ms,
                        validate_ms=validate_ms,
                        first_abba_ms=first_abba_ms,
                        total_wall_ms=total_wall_ms,
                    )
                    breakdowns.append(breakdown)
                elif retire_timeout_err is None:
                    failed_by_kind[sample_kind] += 1

                # admitted_to_benefit_ledger starts False and is granted ONLY AFTER independent
                # attribution verification and durable ledger persistence succeed!
                swap_err_code: str | None = None
                swap_err_msg: str | None = None
                if retire_timeout_err is not None:
                    swap_err_code = "STAGE_TIMEOUT"
                    swap_err_msg = retire_timeout_err
                elif not pair_ok:
                    swap_err_code = "PAIRED_ABBA_INVALID"
                    swap_err_msg = "paired AB/BA validation failed"

                swaps.append(
                    JitSwapResult(
                        candidate_id=cand.candidate_id,
                        logical_entry=cand.logical_entry,
                        physical_entry=mapping.physical_entry,
                        variant_digest=mapping.variant_digest,
                        build_key=compiled.build_key,
                        artifact_sha256=elf_sha,
                        purpose=cand.purpose,
                        module_generation=selection.module_generation,
                        function_generation=selection.function_generation,
                        graph_generation=selection.graph_generation,
                        pin_status=(
                            cand_handle.graph_handle.pin_status
                            if cand_handle.graph_handle is not None
                            else GraphPinStatus.NOT_CAPTURING
                        ),
                        final_state=cand_handle.state,
                        state_history=tuple(cand_handle.state_history),
                        published=True,
                        rolled_back=False,
                        baseline_intact=True,
                        admitted_to_benefit_ledger=False,
                        validation=val_report,
                        hbm_check=cand_handle.hbm_estimate,
                        resource_check=cand_resource_check,
                        latency=breakdown,
                        paired_abba=paired_abba,
                        error_code=swap_err_code,
                        error_message=swap_err_msg,
                    )
                )
                if retire_timeout_err is not None:
                    break

        # R2-25: Perform live in-same-runtime rollback BEFORE tearing down the runtime when requested!
        if plan.verify_rollback and not session_timed_out:
            try:
                _check_session_deadline_ns(deadline_ns, "verify_rollback_start")
                if active_handle is None:
                    raise RuntimeError("verify_rollback requested but no active generation exists")
                pre_rb_handle = active_handle
                rolled_sel = runtime.rollback(
                    "session_verify_rollback",
                    selection_key=selection_key,
                    failed_step=step_counter,
                )
                step_counter = max(step_counter + 1, rolled_sel.effective_step)
                rolled_handle = resident_handles_by_candidate.get(rolled_sel.candidate_id)
                if rolled_handle is None or rolled_handle.native_handle.module_generation != rolled_sel.module_generation:
                    raise RuntimeError(
                        f"rollback restored unexpected candidate/generation "
                        f"{rolled_sel.candidate_id!r} mod_gen={rolled_sel.module_generation}"
                    )
                active_handle = rolled_handle
                with runtime.step_lease(step_counter, selection_key=selection_key) as rb_lease:
                    step_counter += 1
                    rb_out, _rb_outcome = runtime.execute_leased_step(
                        rb_lease,
                        inputs=cases[0].inputs,
                        record_attribution=record_runtime_attr,
                    )
                if not _outputs_match_expected(rb_out, cases[0].expected_outputs):
                    raise RuntimeError("rolled-back resident baseline failed output parity check")
                _run_profiler_attribution_pass(f"rollback_gen_{rolled_sel.module_generation}")
                attributed_mod_gens.add(rolled_sel.module_generation)
                # Retire the rolled-back-from candidate cleanly BEFORE runtime teardown!
                if pre_rb_handle is not rolled_handle:
                    runtime.retire(pre_rb_handle, deadline_ns=deadline_ns)
                    resident_handles_by_candidate.pop(pre_rb_handle.candidate.candidate_id, None)
                    ref_by_gen = dict(runtime.live_refcounts())
                    if ref_by_gen.get(pre_rb_handle.native_handle.module_generation, -1) != 0:
                        raise RuntimeError(
                            f"rolled-back candidate mod_gen={pre_rb_handle.native_handle.module_generation} "
                            "did not drain to refcount=0 before teardown"
                        )
                rollback_verified = True
                swaps.append(
                    JitSwapResult(
                        candidate_id=rolled_handle.candidate.candidate_id,
                        logical_entry=rolled_handle.candidate.logical_entry,
                        physical_entry=rolled_handle.symbol_mapping.physical_entry,
                        variant_digest=rolled_handle.symbol_mapping.variant_digest,
                        build_key=rolled_handle.build_identity.build_key,
                        artifact_sha256=rolled_handle.build_identity.artifact_sha256,
                        purpose=rolled_handle.candidate.purpose,
                        module_generation=rolled_sel.module_generation,
                        function_generation=rolled_sel.function_generation,
                        graph_generation=rolled_sel.graph_generation,
                        pin_status=(
                            rolled_handle.graph_handle.pin_status
                            if rolled_handle.graph_handle is not None
                            else GraphPinStatus.NOT_CAPTURING
                        ),
                        final_state=rolled_handle.state,
                        state_history=tuple(rolled_handle.state_history),
                        published=True,
                        rolled_back=True,
                        baseline_intact=True,
                        admitted_to_benefit_ledger=False,
                        validation=rolled_handle.validation_report,
                        hbm_check=rolled_handle.hbm_estimate,
                        error_code=None,
                        error_message=None,
                    )
                )
            except TimeoutError as exc:
                timeout_by_kind[JitSampleKind.WARM_CACHE_HIT] += 1
                session_timed_out = True
                rollback_verified = False
                if active_handle is not None:
                    swaps.append(
                        JitSwapResult(
                            candidate_id=active_handle.candidate.candidate_id,
                            logical_entry=active_handle.candidate.logical_entry,
                            physical_entry=active_handle.symbol_mapping.physical_entry,
                            variant_digest=active_handle.symbol_mapping.variant_digest,
                            build_key=active_handle.build_identity.build_key,
                            artifact_sha256=active_handle.build_identity.artifact_sha256,
                            purpose=active_handle.candidate.purpose,
                            module_generation=active_handle.native_handle.module_generation,
                            function_generation=active_handle.native_handle.function_generation,
                            graph_generation=(
                                active_handle.graph_handle.graph_generation
                                if active_handle.graph_handle is not None
                                else None
                            ),
                            pin_status=(
                                active_handle.graph_handle.pin_status
                                if active_handle.graph_handle is not None
                                else GraphPinStatus.NOT_CAPTURING
                            ),
                            final_state=active_handle.state,
                            state_history=tuple(active_handle.state_history),
                            published=False,
                            rolled_back=False,
                            baseline_intact=True,
                            admitted_to_benefit_ledger=False,
                            error_code="STAGE_TIMEOUT",
                            error_message=str(exc),
                        )
                    )
            except (RuntimeError, ValueError) as exc:
                rollback_verified = False
                if active_handle is not None:
                    swaps.append(
                        JitSwapResult(
                            candidate_id=active_handle.candidate.candidate_id,
                            logical_entry=active_handle.candidate.logical_entry,
                            physical_entry=active_handle.symbol_mapping.physical_entry,
                            variant_digest=active_handle.symbol_mapping.variant_digest,
                            build_key=active_handle.build_identity.build_key,
                            artifact_sha256=active_handle.build_identity.artifact_sha256,
                            purpose=active_handle.candidate.purpose,
                            module_generation=active_handle.native_handle.module_generation,
                            function_generation=active_handle.native_handle.function_generation,
                            graph_generation=(
                                active_handle.graph_handle.graph_generation
                                if active_handle.graph_handle is not None
                                else None
                            ),
                            pin_status=(
                                active_handle.graph_handle.pin_status
                                if active_handle.graph_handle is not None
                                else GraphPinStatus.NOT_CAPTURING
                            ),
                            final_state=active_handle.state,
                            state_history=tuple(active_handle.state_history),
                            published=False,
                            rolled_back=False,
                            baseline_intact=True,
                            admitted_to_benefit_ledger=False,
                            error_code="ROLLBACK_VERIFY_FAILED",
                            error_message=str(exc),
                        )
                    )

    reg_token = register_worker_jit_runtime(plan.worker_id, runtime)
    all_loads: LoadLog | None = None
    live_refcounts: tuple[tuple[int, int], ...] = ()
    specialized_source_set: SpecializedSourceSet | None = None
    effective_source_sha: str | None = None
    bundle: dict[str, object] | None = None
    body_exc: BaseException | None = None
    cleanup_exc: Exception | None = None
    measured_work_ms: float | None = None
    cleanup_duration_ms: float | None = None

    try:
        scoped_trace_csv: bytes | None = None
        if trace_scope is not None:
            scoped_trace_csv = trace_scope(_execute_session_swaps)
        else:
            _execute_session_swaps()
            if native_separated_profiling:
                scoped_trace_csv = _merge_op_summary_csvs(prof_csv_chunks)
        measured_work_ms = (time.monotonic_ns() - work_start_ns) / 1_000_000.0

        # R2-35: Measure cleanup duration independently of measured work!
        cleanup_start_ns = time.monotonic_ns()
        all_loads = runtime.close_all()
        live_refcounts = runtime.live_refcounts()
        cleanup_duration_ms = (time.monotonic_ns() - cleanup_start_ns) / 1_000_000.0

        if compiled_records:
            specialized_source_set = build_jit_specialized_source_set(
                plan,
                compiled_records,
                base_repo_source_sha256=source_sha256,
            )
            effective_source_sha = specialized_source_set.effective_source_digest
            resolved_external_csv = external_trace_csv if external_trace_csv is not None else scoped_trace_csv
            bundle = runtime.export_attribution_bundle(
                effective_source_sha,
                specialized_source_set=specialized_source_set,
                external_trace_csv=resolved_external_csv,
            )
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        cleanup_fallback_start = time.monotonic_ns()
        try:
            if all_loads is None:
                try:
                    runtime.close_all()
                except TimeoutError:
                    raise
                except (RuntimeError, ValueError, OSError) as close_err:
                    cleanup_exc = close_err
        finally:
            unregister_worker_jit_runtime(plan.worker_id, token=reg_token)
            if cleanup_duration_ms is None:
                cleanup_duration_ms = (time.monotonic_ns() - cleanup_fallback_start) / 1_000_000.0
        if cleanup_exc is not None:
            if body_exc is None:
                raise cleanup_exc
            raise RuntimeError(
                f"unresolved drain failure during abnormal JIT session exit ({body_exc}): {cleanup_exc}"
            ) from cleanup_exc

    assert all_loads is not None
    attribution_verified = False
    attribution_problems: tuple[str, ...] = ()
    attributions: tuple[TaskImageAttribution, ...] = ()
    if bundle is not None and effective_source_sha is not None:
        expected_tuple = bundle["expected"]
        assert isinstance(expected_tuple, tuple)
        if expected_tuple:
            if bundle["csv_bytes"] is None:
                attribution_verified = False
                attribution_problems = ("missing_external_device_trace",)
            else:
                refs = _build_verified_refs(plan.session_id, worker, bundle)
                sym_map = bundle["symbol_mappings"]
                assert isinstance(sym_map, Mapping)
                verification, attributions = verify_jit_run(
                    refs,
                    plan.session_id,
                    effective_source_sha,
                    symbol_mappings=sym_map,
                    require_specialized_source_set=True,
                )
                attribution_verified = verification.verified
                attribution_problems = verification.problems
        else:
            attribution_problems = ("no_executed_steps",)
    else:
        attribution_problems = ("no_compiled_artifacts",)

    summaries = summarize_jit_latencies(
        breakdowns,
        failed_by_kind=failed_by_kind,
        timeout_by_kind=timeout_by_kind,
    )

    swaps_ok = True
    for swap in swaps:
        if swap.rolled_back:
            if not swap.published or not swap.baseline_intact or swap.error_code is not None:
                swaps_ok = False
            continue
        spec = by_id[swap.candidate_id]
        if spec.expect_validation_failure:
            reached_validate = JitGenerationState.VALIDATE in swap.state_history
            val_failed = swap.validation is not None and not swap.validation.passed
            reason_ok = (
                spec.expected_failure_reason is None
                or spec.expected_failure_reason in (swap.error_message or "")
            )
            if (
                swap.published
                or swap.admitted_to_benefit_ledger
                or not swap.baseline_intact
                or not reached_validate
                or not val_failed
                or swap.error_code != "SHADOW_VALIDATION_FAILED"
                or not reason_ok
            ):
                swaps_ok = False
        elif BuildPurpose(spec.purpose) is not BuildPurpose.RELEASE:
            if (
                swap.published
                or swap.admitted_to_benefit_ledger
                or not swap.baseline_intact
                or swap.error_code != "NON_RELEASE_PUBLISH_BLOCKED"
            ):
                swaps_ok = False
        else:
            if (
                not swap.published
                or swap.error_code is not None
                or (swap.paired_abba is not None and not swap.paired_abba.pair_valid)
            ):
                swaps_ok = False

    zero_refcounts = all(rc == 0 for _, rc in live_refcounts)
    no_timeouts = (not session_timed_out) and sum(timeout_by_kind.values()) == 0
    rollback_ok = (not plan.verify_rollback) or (rollback_verified is True)
    overall_passed = (
        attribution_verified
        and zero_refcounts
        and swaps_ok
        and no_timeouts
        and rollback_ok
        and bool(swaps)
        and specialized_source_set is not None
    )

    # Grant admitted_to_benefit_ledger ONLY after independent verification succeeds AND durable
    # append-only ledger persistence succeeds and is confirmed!
    final_swaps: list[JitSwapResult] = list(swaps)
    if overall_passed and specialized_source_set is not None:
        default_ledger_db = cache_root / "jit-benefit-ledger.sqlite3"
        for idx, swap in enumerate(final_swaps):
            if (
                not swap.published
                or swap.rolled_back
                or swap.purpose != "release"
                or swap.validation is None
                or not swap.validation.passed
                or (swap.paired_abba is not None and not swap.paired_abba.pair_valid)
            ):
                continue
            swap_atts = tuple(
                a
                for a in attributions
                if a.physical_entry == swap.physical_entry
                and a.device_sha256 == swap.artifact_sha256
                and a.module_generation == swap.module_generation
            )
            if not swap_atts:
                continue
            if benefit_ledger_sink is not None:
                persisted = bool(benefit_ledger_sink(swap, specialized_source_set, swap_atts))
            else:
                persisted = _persist_admitted_jit_benefit(
                    default_ledger_db,
                    session_id=plan.session_id,
                    invocation_id=invocation_id,
                    plan_sha256=plan.plan_sha256,
                    swap_index=idx,
                    swap=swap,
                    source_set=specialized_source_set,
                    attributions=swap_atts,
                )
            if persisted:
                final_swaps[idx] = replace(swap, admitted_to_benefit_ledger=True)

    return JitSessionReport(
        session_id=plan.session_id,
        plan_sha256=plan.plan_sha256,
        sku=plan.sku,
        worker_id=plan.worker_id,
        launcher_capability=caps,
        swaps=tuple(final_swaps),
        unique_artifact_count=len(unique_artifacts),
        total_load_count=len(all_loads.loads),
        live_refcounts_at_exit=live_refcounts,
        attribution_verified=attribution_verified,
        attribution_problems=attribution_problems,
        attributions=attributions,
        latency_summaries=summaries,
        passed=overall_passed,
        specialized_source_set=specialized_source_set,
        measured_work_ms=measured_work_ms,
        cleanup_duration_ms=cleanup_duration_ms,
        rollback_verified=rollback_verified,
    )


__all__ = (
    "CandidateCompiler",
    "CompiledCandidateArtifact",
    "DirectElfCandidateCompiler",
    "build_candidate_specialized_source_set",
    "build_jit_specialized_source_set",
    "collect_transitive_headers",
    "dry_run_jit_session_plan",
    "load_jit_session_plan",
    "resolve_candidate_build_request",
    "run_jit_session",
    "snapshot_candidate_sources",
    "summarize_jit_latencies",
)
