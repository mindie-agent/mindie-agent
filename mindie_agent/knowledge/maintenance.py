# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Static maintenance (lint, redact --check, streaming publication_check, doctor, eval suite).

[Invariants]
- redact --check scans repository .py source files, docs, and corpora via core.redact.scan_source_files
  (never skips source directories; exit 3 on any finding).
- run_doctor (<150L) is strictly read-only and creates ZERO files, SQLite databases, or lock dirs.
- run_publication_check (<250L) streams mindie-corpus/3 validation with zero import/exec of PR code,
  supporting --base-revision semantic_digest revision guard (allowing pure git mv without rev bump).
- evaluate_retrieval_suite runs purely in-memory (<1.5ms/case) including tree subdivision invariance.
- All git subprocess calls route exclusively through mindie_agent.core.process.run_owned().
[Timeouts & Locks] Honors caller Deadline on git history inspection and outbound redaction checks.
[Side-Effect Policy] lint --bump-revisions modifies unit markdown files only when explicitly requested;
all other functions are strictly read-only.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.consent import ConsentState, read_consent
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import RedactionFinding, redact_outbound, scan_source_files
from mindie_agent.knowledge.api import (
    CORPUS_SCHEMA_VERSION,
    DbHealthState,
    GradedUnit,
    KbQueryRequest,
    QueryIntent,
    QueryMode,
    UnitIdentity,
)
from mindie_agent.knowledge.index import (
    DependencyGraphError,
    FrozenKnowledgeSnapshot,
    IndexedUnit,
    assemble_frozen_snapshot_from_indexed,
    validate_and_compute_closures,
)
from mindie_agent.knowledge.model import (
    UnitValidationError,
    parse_unit_bytes,
    render_unit_markdown,
)
from mindie_agent.knowledge.query_engine import KnowledgeEngine
from mindie_agent.knowledge.snapshot import (
    CORPORA_EMPTY_REMEDIATION,
    CORPORA_EMPTY_WARNING,
    SnapshotManager,
    load_compact_feed_manifest,
    resolve_active_feeds_root,
    resolve_kb_root,
)
from mindie_agent.knowledge.state_store import (
    count_unresolved_intents_readonly,
    inspect_db_health,
)
from mindie_agent.knowledge.tokenizer import load_vocab
from mindie_agent.knowledge.uri import (
    MAX_UNIT_FILE_BYTES,
    derive_node_path,
    resolve_evidence_path,
    validate_corpus_relpath,
)

__all__ = (
    "DoctorReport",
    "LintReport",
    "PublicationCheckReport",
    "RedactCheckReport",
    "RetrievalEvalCase",
    "RetrievalEvalReport",
    "evaluate_retrieval_suite",
    "run_doctor",
    "run_lint",
    "run_publication_check",
    "run_redact_check",
)

_REDACT_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)


@dataclass(frozen=True, slots=True)
class RedactCheckReport:
    ok: bool
    scanned_files: int
    findings: tuple[RedactionFinding, ...]


@dataclass(frozen=True, slots=True)
class LintReport:
    ok: bool
    unit_count: int
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    advisories: tuple[str, ...] = ()
    duplicates: tuple[tuple[str, str, str], ...] = ()
    bumped_units: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PublicationCheckReport:
    ok: bool
    unit_count: int
    evidence_checked: int
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    redaction_blocked: bool = False
    redaction_findings: tuple[RedactionFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class DoctorReport:
    ok: bool
    kb_root: str
    db_health: DbHealthState
    db_detail: str
    consent_state: str
    consent_tier: str | None
    unresolved_publish_intents: int | None
    snapshot_digest: str
    vocab_digest: str
    unit_count: int
    tier_counts: Mapping[str, int]
    feed_unit_count: int
    local_unit_count: int
    max_tree_depth: int
    severity: Literal["ok", "warn", "error"] = "ok"
    warnings: tuple[str, ...] = ()
    remediation: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievalEvalCase:
    name: str
    query: str
    conditions: Mapping[str, Any] | None = None
    node_prefix: str | None = None
    intent: QueryIntent = "apply"
    mode: QueryMode = "reuse"
    expected_unit_ids: tuple[str, ...] = ()
    forbidden_unit_ids: tuple[str, ...] = ()
    expected_foundation_ids: tuple[str, ...] = ()
    subdivision_moves: Mapping[str, str] = ()  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class RetrievalEvalReport:
    total_cases: int
    recall_at_k: float
    mrr: float
    foundation_baseline_rate: float
    forbidden_leak_rate: float
    explore_l3_strip_rate: float
    subdivision_invariance_passed: bool


# ---------------------------------------------------------------------------
# 1. kb redact --check
# ---------------------------------------------------------------------------


_HOSTNAME_REPLACEMENT = "[REDACTED:HOSTNAME]"
_HOSTNAME_REDACTION_MARKER = re.compile(r"<redacted:[a-z-]+:[0-9a-f]{12}>")
_MAX_STRUCTURED_EVIDENCE_BYTES = 16 * 1024 * 1024


def redact_evidence_hostnames(
    value: object, *, on_finding: Callable[[RedactionFinding], None], path: str | None = None
) -> object:
    """Redact hostname values in structured evidence, including nested capture runs."""
    if isinstance(value, Mapping):
        cleaned: dict[str, object] = {}
        for key, child in value.items():
            if (
                str(key).casefold() == "hostname"
                and child not in (None, "", _HOSTNAME_REPLACEMENT)
                and not _HOSTNAME_REDACTION_MARKER.fullmatch(str(child))
            ):
                on_finding(RedactionFinding(
                    "evidence_hostname", "r4", "hostname", 1, 1, 1, _HOSTNAME_REPLACEMENT, path
                ))
                cleaned[key] = _HOSTNAME_REPLACEMENT
            else:
                cleaned[key] = redact_evidence_hostnames(child, on_finding=on_finding, path=path)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_evidence_hostnames(item, on_finding=on_finding, path=path) for item in value]
    return value


def resolve_linked_evidence(ref: str, node_path: str, *, root: Path) -> Path | None:
    logical = resolve_evidence_path(ref, node_path, corpus_root=root)
    if logical is not None:
        return root / logical
    compact = load_compact_feed_manifest(root)
    if compact is None:
        return None
    names, _ = compact
    logical = resolve_evidence_path(ref, node_path)
    if logical is None:
        return None
    relative = names.get(logical)
    return root / relative if relative is not None else None


def structured_evidence_findings(path: Path, *, root: Path) -> tuple[RedactionFinding, ...]:
    if path.suffix.casefold() != ".json":
        return ()
    result = safe_read_bounded(path, root=root, max_bytes=_MAX_STRUCTURED_EVIDENCE_BYTES)
    if result.truncated:
        raise ValueError(f"Structured evidence exceeds scan limit: {path.relative_to(root)}")
    value = json.loads(result.data)
    findings: list[RedactionFinding] = []
    redact_evidence_hostnames(value, on_finding=findings.append, path=str(path.relative_to(root)))
    return tuple(findings)


def _walk_scan_paths(root: Path) -> list[Path]:
    def fail_walk(error: OSError) -> None:
        raise error

    collected = []
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail_walk):
        dirs[:] = sorted(d for d in dirs if d not in _REDACT_SKIP_DIRS)
        collected.extend(Path(directory) / name for name in sorted(files))
    return collected


def _collect_scan_paths(repo_root: Path, paths: Sequence[Path | str] | None) -> list[Path]:
    root = repo_root.resolve(strict=True)
    if paths is not None:
        collected: list[Path] = []
        for raw in paths:
            candidate = root / raw
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError(f"Redaction scan path escapes the repository root: {raw}")
            files = _walk_scan_paths(resolved) if resolved.is_dir() else [resolved]
            if not files:
                raise ValueError(f"Redaction scan path has no supported files: {raw}")
            for path in files:
                physical = path.resolve(strict=True)
                if not physical.is_relative_to(root) or not physical.is_file():
                    raise ValueError(f"Unsupported redaction scan path: {path}")
                with physical.open(encoding="utf-8") as stream:
                    for chunk in iter(lambda: stream.read(8192), ""):
                        if "\x00" in chunk:
                            raise ValueError(f"Binary file is unsupported for redaction scanning: {path}")
                collected.append(physical)
        if not collected:
            raise ValueError("Specify at least one redaction scan path")
        return list(dict.fromkeys(collected))

    git_bin = resolve_git()
    if git_bin is not None and (root / ".git").exists():
        res = run_owned(
            ProcessSpec(
                argv=(str(git_bin), "-C", str(root), "ls-files", "-z"),
                deadline=Deadline.from_timeout(15.0),
                max_capture_bytes=16 * 1024 * 1024,
            )
        )
        if res.outcome is not OutcomeState.SUCCEEDED:
            raise ValueError("Git could not list tracked files for the redaction scan")
        return [
            root / rel
            for rel in res.stdout.decode("utf-8", errors="surrogateescape").split("\x00")
            if rel and (root / rel).is_file() and not (root / rel).is_symlink()
        ]

    return [p for p in _walk_scan_paths(root) if p.is_file() and not p.is_symlink()]


def run_redact_check(
    *,
    repo_root: Path | str,
    paths: Sequence[Path | str] | None = None,
) -> RedactCheckReport:
    """Scan .py source files, docs, and corpus files via core.redact.scan_source_files."""
    root = Path(repo_root).resolve()
    files = _collect_scan_paths(root, paths)
    if not files:
        raise ValueError("Redaction scan found no files")
    findings = (
        *scan_source_files(files, repo_root=root),
        *(finding for path in files for finding in structured_evidence_findings(path, root=root)),
    )
    return RedactCheckReport(ok=(len(findings) == 0), scanned_files=len(files), findings=findings)


# ---------------------------------------------------------------------------
# 2. Streaming corpus helpers + <250L run_publication_check
# ---------------------------------------------------------------------------


def _load_base_units_from_git(
    corpus_root: Path, base_revision: str, *, deadline: Deadline
) -> dict[str, tuple[str, int]]:
    """Read {unit_id: (semantic_digest, revision)} from base_revision via core.process.run_owned."""
    git_bin = resolve_git()
    if git_bin is None:
        raise RuntimeError("git executable not found for --base-revision comparison")
    if base_revision.startswith("-"):
        raise RuntimeError(f"Invalid base revision {base_revision!r}")
    ls_out = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(corpus_root), "ls-tree", "-r", "-z", "--name-only", base_revision, "--", "nodes"),
            deadline=deadline,
            max_capture_bytes=4 * 1024 * 1024,
        )
    )
    if ls_out.timed_out:
        raise TimeoutError(f"git ls-tree timed out for {base_revision}")
    if ls_out.outcome is not OutcomeState.SUCCEEDED or ls_out.stdout_truncated:
        err = ls_out.stderr.decode("utf-8", errors="replace").strip()
        detail = "truncated path listing" if ls_out.stdout_truncated else err
        raise RuntimeError(f"git ls-tree failed for {base_revision}: {detail}")

    base_map: dict[str, tuple[str, int]] = {}
    for raw_rel in ls_out.stdout.split(b"\0"):
        if not raw_rel.endswith(b".md"):
            continue
        try:
            rel = raw_rel.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"Invalid tracked unit path at {base_revision}: {raw_rel!r}") from exc
        try:
            show_out = run_owned(
                ProcessSpec(
                    argv=(str(git_bin), "-C", str(corpus_root), "show", f"{base_revision}:./{rel}"),
                    deadline=deadline,
                    max_capture_bytes=MAX_UNIT_FILE_BYTES + 1024,
                )
            )
        except TimeoutError:
            raise
        except OSError as exc:
            raise RuntimeError(f"git show failed for {base_revision}:{rel}: {exc}") from exc
        if show_out.timed_out:
            raise TimeoutError(f"git show timed out for {base_revision}:{rel}")
        if show_out.outcome is not OutcomeState.SUCCEEDED:
            err = show_out.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git show failed for {base_revision}:{rel}: {err}")
        if show_out.stdout_truncated or len(show_out.stdout) > MAX_UNIT_FILE_BYTES:
            raise RuntimeError(f"Tracked unit at {base_revision}:{rel} exceeds {MAX_UNIT_FILE_BYTES} bytes")
        try:
            validate_corpus_relpath(rel)
            node_path = derive_node_path(rel.removeprefix("nodes/"))
            unit = parse_unit_bytes(show_out.stdout, node_path=node_path, relative_path=rel, reject_crlf=False)
        except ValueError as exc:
            raise RuntimeError(f"Invalid tracked unit at {base_revision}:{rel}: {exc}") from exc
        if unit.unit_id in base_map:
            raise RuntimeError(f"Duplicate unit ID {unit.unit_id!r} at {base_revision}:{rel}")
        base_map[unit.unit_id] = (unit.semantic_digest, unit.revision)
    return base_map


def _stream_corpus_units(
    corpus_root: Path,
    nodes_dir_name: str = "nodes",
) -> tuple[dict[str, GradedUnit], dict[str, Path], list[str]]:
    """Single-pass streaming scan of nodes/**/*.md collecting all path and schema violations."""
    root = corpus_root.resolve()
    nodes_dir = root / nodes_dir_name
    units: dict[str, GradedUnit] = {}
    unit_paths: dict[str, Path] = {}
    errors: list[str] = []

    if not nodes_dir.is_dir():
        return units, unit_paths, [f"Missing nodes directory: {nodes_dir}"]

    for dirpath, dirnames, filenames in os.walk(nodes_dir, followlinks=False):
        dirnames.sort()
        for dname in dirnames:
            dpath = Path(dirpath) / dname
            if dpath.is_symlink():
                errors.append(f"Symlink directory forbidden: {dpath.relative_to(root).as_posix()}")
        for fname in sorted(filenames):
            if not fname.endswith(".md"):
                continue
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                errors.append(f"Symlink file forbidden: {rel}")
                continue
            try:
                validate_corpus_relpath(rel)
                node_path = derive_node_path(fpath.relative_to(nodes_dir).as_posix())
                res = safe_read_bounded(fpath, root=root, max_bytes=MAX_UNIT_FILE_BYTES, compute_sha256=True)
                if res.truncated:
                    errors.append(f"Unit file exceeds 256 KiB: {rel}")
                    continue
                unit = parse_unit_bytes(
                    res.data,
                    node_path=node_path,
                    source_layer="feed",
                    origin_tier="public",
                    relative_path=rel,
                    file_sha256=res.sha256 or "",
                    reject_crlf=True,
                )
            except (UnitValidationError, ValueError) as exc:
                errors.append(f"{rel}: {exc}")
                continue
            if unit.unit_id in units:
                errors.append(f"Duplicate unit_id {unit.unit_id!r} at {rel}")
                continue
            units[unit.unit_id] = unit
            unit_paths[unit.unit_id] = fpath
    return units, unit_paths, errors


def _validate_graph_and_evidence(
    corpus_root: Path, units: Mapping[str, GradedUnit]
) -> tuple[list[str], list[str], int]:
    errors: list[str] = []
    warnings: list[str] = []
    evidence_checked = 0

    try:
        validate_and_compute_closures(units, strict_replaced_by=True)
    except DependencyGraphError as exc:
        errors.append(f"Dependency graph error: {exc}")

    for uid, unit in sorted(units.items()):
        if unit.status == "active":
            for parent_id in unit.inherits_from:
                parent = units.get(parent_id)
                if parent is not None and parent.status == "deprecated":
                    warnings.append(
                        f"STALE_ANCESTOR: {uid} inherits from deprecated {parent_id} "
                        f"(replaced_by={list(parent.replaced_by)})"
                    )
        for raw_ref in unit.provenance.evidence_refs:
            base_ref = raw_ref.split("#", 1)[0].strip()
            if base_ref.startswith(("evidence/", "docs/evidence/")):
                evidence_checked += 1
                resolved = resolve_evidence_path(raw_ref, unit.node_path, corpus_root=corpus_root)
                if resolved is None:
                    errors.append(f"Dangling local evidence_ref in {uid}: {raw_ref!r}")
    return errors, warnings, evidence_checked


def run_publication_check(
    corpus_root: Path | str,
    *,
    base_revision: str | None = None,
    check_outbound_redaction: bool = False,
    gitleaks_bin: Path | str | None = None,
    deadline: Deadline | None = None,
) -> PublicationCheckReport:
    """Zero-trust single-pass streaming CI verifier for mindie-corpus/3 (<250L)."""
    root = Path(corpus_root).resolve()
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    errors: list[str] = []
    warnings: list[str] = []

    # Step 1: Validate corpus-manifest.json (<=16 KiB, zero import/exec)
    manifest_path = root / "corpus-manifest.json"
    if not manifest_path.is_file():
        return PublicationCheckReport(False, 0, 0, errors=("Missing corpus-manifest.json",))
    try:
        m_res = safe_read_bounded(manifest_path, root=root, max_bytes=16_384)
        if m_res.truncated:
            return PublicationCheckReport(False, 0, 0, errors=("corpus-manifest.json exceeds 16 KiB",))
        manifest = json.loads(m_res.data.decode("utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") != CORPUS_SCHEMA_VERSION:
            return PublicationCheckReport(
                False, 0, 0, errors=(f"Invalid corpus-manifest.json schema: {manifest!r}",)
            )
        nodes_name = str(manifest.get("nodes_dir", "")).strip()
        vocab_name = str(manifest.get("vocab_dir", "")).strip()
        ev_name = str(manifest.get("evidence_dir", "")).strip()
        for key, name in (("nodes_dir", nodes_name), ("vocab_dir", vocab_name), ("evidence_dir", ev_name)):
            if not name or "/" in name or "\\" in name or name in (".", "..") or not (root / name).is_dir():
                errors.append(f"Invalid or missing {key}: {name!r}")
    except TimeoutError:
        raise
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        return PublicationCheckReport(False, 0, 0, errors=(f"corpus-manifest.json error: {exc}",))
    if errors:
        return PublicationCheckReport(False, 0, 0, errors=tuple(errors))

    # Steps 2 & 3: Stream nodes/**/*.md path/LF/size/schema checks
    units, unit_paths, scan_errors = _stream_corpus_units(root, nodes_name)
    errors.extend(scan_errors)

    # Step 4: Global ID, acyclic inherits_from, replaced_by, local evidence_refs
    g_errors, g_warnings, ev_checked = _validate_graph_and_evidence(root, units)
    errors.extend(g_errors)
    warnings.extend(g_warnings)

    # Step 5: Optional --base-revision semantic_digest revision bump guard
    if base_revision:
        try:
            base_map = _load_base_units_from_git(root, base_revision, deadline=budget)
            for uid, unit in sorted(units.items()):
                prev = base_map.get(uid)
                if prev is None:
                    continue
                old_digest, old_rev = prev
                if old_digest != unit.semantic_digest and unit.revision < old_rev + 1:
                    errors.append(
                        f"Revision bump required for semantically modified {uid}: "
                        f"old_rev={old_rev}, current_rev={unit.revision}"
                    )
        except RuntimeError as exc:
            errors.append(str(exc))

    # Step 6: Redaction gate (local or Fail-Closed dual-layer outbound)
    scan_files = list(unit_paths.values())
    ev_dir = root / ev_name
    if ev_dir.is_dir():
        scan_files.extend(p for p in sorted(ev_dir.rglob("*.json")) if not p.is_symlink())

    redaction_findings = [
        finding for path in scan_files for finding in structured_evidence_findings(path, root=root)
    ]
    redaction_blocked = bool(redaction_findings)
    if check_outbound_redaction:
        out_res = redact_outbound(scan_files, gitleaks_bin=gitleaks_bin, deadline=budget)
        for res in out_res:
            redaction_findings.extend(res.findings)
            if res.blocked or res.findings:
                redaction_blocked = True
                if res.block_reason:
                    reason = f"Outbound redaction blocked: {res.block_reason}"
                    if reason not in errors:
                        errors.append(reason)
    else:
        local_findings = scan_source_files(scan_files, repo_root=root)
        if local_findings:
            redaction_findings.extend(local_findings)
            redaction_blocked = True

    # Step 7: Validate vocab/ manifest and YAML files
    try:
        load_vocab(root / vocab_name)
    except TimeoutError:
        raise
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        errors.append(f"vocab validation failed: {exc}")

    return PublicationCheckReport(
        ok=(not errors and not redaction_blocked),
        unit_count=len(units),
        evidence_checked=ev_checked,
        errors=tuple(errors),
        warnings=tuple(warnings),
        redaction_blocked=redaction_blocked,
        redaction_findings=tuple(redaction_findings),
    )


# ---------------------------------------------------------------------------
# 3. kb lint (--check-duplicates / --bump-revisions / --advisory-max-units)
# ---------------------------------------------------------------------------


def run_lint(
    corpus_root: Path | str,
    *,
    check_duplicates: bool = False,
    bump_revisions: bool = False,
    base_rev: str | None = None,
    advisory_max_units: int = 25,
    deadline: Deadline | None = None,
) -> LintReport:
    """Run static corpus lint with duplicate detection, advisory split alerts, and revision bumping."""
    root = Path(corpus_root).resolve()
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    units, unit_paths, errors = _stream_corpus_units(root, "nodes")
    g_errors, warnings, _ = _validate_graph_and_evidence(root, units)
    errors.extend(g_errors)

    # Advisory dense-node warning (> advisory_max_units direct units in a single node_path)
    dir_counts: Counter[str] = Counter(u.node_path for u in units.values())
    advisories = tuple(
        f"DENSE_NODE: node_path={np!r} directly contains {cnt} units (> {advisory_max_units}); "
        "consider subdividing into child nodes."
        for np, cnt in sorted(dir_counts.items())
        if cnt > advisory_max_units
    )

    duplicates: list[tuple[str, str, str]] = []
    if check_duplicates:
        by_digest: dict[str, list[str]] = {}
        for uid, u in sorted(units.items()):
            by_digest.setdefault(u.semantic_digest, []).append(uid)
        for uids in by_digest.values():
            if len(uids) > 1:
                for i in range(len(uids)):
                    for j in range(i + 1, len(uids)):
                        duplicates.append((uids[i], uids[j], "identical_semantic_digest"))

        kw_sets = {
            uid: {k.lower() for k in u.triggers.keywords}
            for uid, u in units.items()
            if u.triggers.keywords
        }
        sorted_kw_ids = sorted(kw_sets)
        for i, id_a in enumerate(sorted_kw_ids):
            set_a = kw_sets[id_a]
            for id_b in sorted_kw_ids[i + 1 :]:
                set_b = kw_sets[id_b]
                union = set_a | set_b
                if union and (len(set_a & set_b) / len(union)) >= 0.75:
                    duplicates.append((id_a, id_b, "keyword_jaccard>=0.75"))

    bumped: list[str] = []
    if bump_revisions:
        if not base_rev:
            errors.append("--bump-revisions requires --base-rev <git_ref>")
        else:
            base_map = _load_base_units_from_git(root, base_rev, deadline=budget)
            for uid, unit in sorted(units.items()):
                prev = base_map.get(uid)
                if prev is None:
                    continue
                old_digest, old_rev = prev
                if old_digest != unit.semantic_digest and unit.revision <= old_rev:
                    bumped_unit = replace(
                        unit,
                        identity=UnitIdentity(
                            unit_id=unit.unit_id,
                            revision=old_rev + 1,
                            node_path=unit.node_path,
                        ),
                    )
                    atomic_write_text(unit_paths[uid], render_unit_markdown(bumped_unit))
                    bumped.append(uid)

    return LintReport(
        ok=(len(errors) == 0),
        unit_count=len(units),
        errors=tuple(errors),
        warnings=tuple(warnings),
        advisories=advisories,
        duplicates=tuple(duplicates),
        bumped_units=tuple(bumped),
    )


# ---------------------------------------------------------------------------
# 4. kb doctor (<150L, strictly read-only zero disk creation)
# ---------------------------------------------------------------------------


def run_doctor(
    *,
    kb_root: Path | None = None,
    config_home: Path | None = None,
    deadline: Deadline | None = None,
) -> DoctorReport:
    """Strictly read-only health diagnostics creating zero DBs, files, or lock dirs (<150L)."""
    resolved_kb = kb_root if kb_root is not None else resolve_kb_root()
    db_path = resolved_kb / "kb-state.sqlite3"
    db_health, db_detail = inspect_db_health(db_path, deadline=deadline)
    unresolved = count_unresolved_intents_readonly(db_path, deadline=deadline) if db_health == "ok" else None
    consent = read_consent(config_home=config_home)

    snap_digest = ""
    vocab_digest = ""
    tier_counts: Counter[str] = Counter()
    feed_count = 0
    local_count = 0
    max_depth = 0
    unit_count = 0

    has_sources = (
        (resolved_kb / "snapshots" / "active-pointer.json").is_file()
        or resolve_active_feeds_root(resolved_kb, read_only=True)[0] is not None
        or (resolved_kb / "local" / "nodes").is_dir()
    )
    if has_sources:
        mgr = SnapshotManager(kb_root=resolved_kb)
        snap = mgr.current(read_only=True)
        snap_digest = snap.snapshot_digest
        vocab_digest = snap.vocab_digest
        unit_count = len(snap.units)
        for u in snap.units:
            tier_counts[u.tier] += 1
            if u.source_layer == "local":
                local_count += 1
            else:
                feed_count += 1
            depth = 0 if u.node_path == "_common" else len(u.node_path.split("/"))
            if depth > max_depth:
                max_depth = depth

    base_ok = db_health in ("ok", "missing") and consent.state is not ConsentState.UNAVAILABLE
    if not base_ok:
        ok = False
        severity: Literal["ok", "warn", "error"] = "error"
        warnings: tuple[str, ...] = ()
        remediation: str | None = None
    elif unit_count == 0:
        ok = False
        severity = "warn"
        warnings = (CORPORA_EMPTY_WARNING,)
        remediation = CORPORA_EMPTY_REMEDIATION
    else:
        ok = True
        severity = "ok"
        warnings = ()
        remediation = None
    return DoctorReport(
        ok=ok,
        kb_root=str(resolved_kb),
        db_health=db_health,
        db_detail=db_detail,
        consent_state=consent.state.value,
        consent_tier=consent.record.tier.value if consent.record is not None else None,
        unresolved_publish_intents=unresolved,
        snapshot_digest=snap_digest,
        vocab_digest=vocab_digest,
        unit_count=unit_count,
        tier_counts={t: tier_counts.get(t, 0) for t in ("L1", "L2", "L3", "L4")},
        feed_unit_count=feed_count,
        local_unit_count=local_count,
        max_tree_depth=max_depth,
        severity=severity,
        warnings=warnings,
        remediation=remediation,
    )


# ---------------------------------------------------------------------------
# 5. Pure in-memory evaluate_retrieval_suite (with subdivision invariance)
# ---------------------------------------------------------------------------


def _relocate_snapshot_in_memory(
    snapshot: FrozenKnowledgeSnapshot, moves: Mapping[str, str]
) -> FrozenKnowledgeSnapshot:
    relocated: list[IndexedUnit] = []
    for u in snapshot.units:
        new_path = moves.get(u.unit_id)
        if new_path is not None and new_path != u.node_path:
            relocated.append(replace(u, node_path=new_path))
        else:
            relocated.append(u)
    return assemble_frozen_snapshot_from_indexed(
        relocated,
        vocab=snapshot.vocab,
        feeds_root=snapshot.feeds_root,
        local_root=snapshot.local_root,
        conditional_avoid_pool=snapshot.conditional_avoid_pool,
        corpus_version=snapshot.corpus_version,
        feeds_digest=snapshot.feeds_digest,
        local_digest=snapshot.local_digest,
        inline_bodies=snapshot.inline_bodies,
    )


def evaluate_retrieval_suite(
    snapshot: FrozenKnowledgeSnapshot,
    cases: Sequence[RetrievalEvalCase],
    *,
    top_k: int = 5,
) -> RetrievalEvalReport:
    """Evaluate retrieval Recall@K, MRR, safety leaks, explore L3 stripping, and subdivision invariance."""
    if not cases:
        return RetrievalEvalReport(0, 1.0, 1.0, 1.0, 0.0, 1.0, True)

    engine = KnowledgeEngine(SnapshotManager.from_snapshot(snapshot))
    recall_hits = 0
    recall_total = 0
    mrr_sum = 0.0
    mrr_total = 0
    found_hits = 0
    found_total = 0
    leaks = 0
    leak_checks = 0
    explore_cases = 0
    explore_clean = 0
    subdiv_ok = True

    for case in cases:
        resp = engine.kb_query(
            KbQueryRequest(
                query=case.query,
                conditions=case.conditions,
                node_prefix=case.node_prefix,
                intent=case.intent,
                mode=case.mode,
                navigation_only=(case.mode != "explore"),
            )
        )
        returned_ids = [c.unit_id for c in resp.cards[:top_k]] or [u.unit_id for u in resp.units[:top_k]]
        found_ids = {c.unit_id for c in resp.foundation_cards} | {
            u.unit_id for u in resp.units if u.route in ("foundation_baseline", "promoted_l3_foundation")
        }

        if case.expected_unit_ids:
            recall_total += 1
            mrr_total += 1
            if any(eid in returned_ids for eid in case.expected_unit_ids):
                recall_hits += 1
            for rank, uid in enumerate(returned_ids, start=1):
                if uid in case.expected_unit_ids:
                    mrr_sum += 1.0 / rank
                    break

        if case.expected_foundation_ids:
            found_total += 1
            if set(case.expected_foundation_ids).issubset(found_ids):
                found_hits += 1

        if case.forbidden_unit_ids:
            leak_checks += 1
            all_apply_ids = {c.unit_id for c in resp.cards if c.ready_to_apply} | {
                u.unit_id for u in resp.units if u.ready_to_apply
            }
            if any(fid in all_apply_ids for fid in case.forbidden_unit_ids):
                leaks += 1

        if case.mode == "explore":
            explore_cases += 1
            if all(item.tier != "L3" for item in (*resp.cards, *resp.foundation_cards, *resp.reference_cards, *resp.units)):
                explore_clean += 1

        if case.subdivision_moves:
            moved_snap = _relocate_snapshot_in_memory(snapshot, case.subdivision_moves)
            moved_engine = KnowledgeEngine(SnapshotManager.from_snapshot(moved_snap))
            moved_resp = moved_engine.kb_query(
                KbQueryRequest(
                    query=case.query,
                    conditions=case.conditions,
                    node_prefix=case.node_prefix,
                    intent=case.intent,
                    mode=case.mode,
                    navigation_only=(case.mode != "explore"),
                )
            )
            moved_ids = [c.unit_id for c in moved_resp.cards[:top_k]] or [
                u.unit_id for u in moved_resp.units[:top_k]
            ]
            if moved_ids != returned_ids:
                subdiv_ok = False
            # Verify old-path known_refs deduplication after subdivision
            for moved_uid in case.subdivision_moves:
                idx_old = snapshot.id_to_idx.get(moved_uid)
                if idx_old is None:
                    continue
                old_ref = snapshot.units[idx_old].ref
                dedup_resp = moved_engine.kb_query(
                    KbQueryRequest(
                        query=case.query,
                        conditions=case.conditions,
                        node_prefix=case.node_prefix,
                        intent=case.intent,
                        mode=case.mode,
                        navigation_only=False,
                        known_refs=(old_ref,),
                    )
                )
                if moved_uid in returned_ids and not any(
                    moved_uid in hit for hit in dedup_resp.known_ref_hits
                ):
                    subdiv_ok = False

    return RetrievalEvalReport(
        total_cases=len(cases),
        recall_at_k=(recall_hits / recall_total) if recall_total else 1.0,
        mrr=(mrr_sum / mrr_total) if mrr_total else 1.0,
        foundation_baseline_rate=(found_hits / found_total) if found_total else 1.0,
        forbidden_leak_rate=(leaks / leak_checks) if leak_checks else 0.0,
        explore_l3_strip_rate=(explore_clean / explore_cases) if explore_cases else 1.0,
        subdivision_invariance_passed=subdiv_ok,
    )
