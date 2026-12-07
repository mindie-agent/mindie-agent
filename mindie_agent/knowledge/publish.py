# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Explicit kb publish state machine, freeze_batch, Fail-Closed Track-2 redaction, and reconcile.

[Invariants]
- Zero background PR threads and zero LLM calls (model_calls=0 throughout outbound publish).
- Refuses new publish whenever unresolved intents (state in {'intent', 'unknown'}) exist (exit 4).
- freeze_batch (<120L) hard-blocks any origin_tier='local-only' unit (verified across BOTH
  local-registry.json and kb-state.sqlite3) with exit 5 even if consent was upgraded to contribute.
- Re-reads frozen outbox files with SHA-256 tamper check, runs full-tree DAG validation, and runs
  Fail-Closed dual-layer redaction (core.redact.redact_outbound with Gitleaks >= 8.30.1; exit 3).
- Writes publish_intents(state='intent') BEFORE git push; fast-forward LF-only push to
  contrib/<batch_id> (never --force, never base branch); timeout freezes to state='unknown' (exit 4).
- Receipt Honesty (Principle 14): once remote PR creation succeeds, local SQLite receipt failures
  preserve ok=True (exit 0) and set receipt_warning + receipt_unconfirmed=True.
- reconcile_intents (<80L) defaults to strictly read-only remote verification (0 remote/local writes).
- All subprocess calls route exclusively through mindie_agent.core.process.run_owned().
[Timeouts & Locks] Enforces caller Deadline on redaction, git push, forge API, and SQLite writes.
[Side-Effect Policy] Writes outbox/<batch_id>/, kb-state.sqlite3 publish_intents, and remote PR only
on explicit run_publish(); reconcile_intents is read-only unless mark_resolved/mark_abandoned set.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.net import git_transport_environment
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import redact_outbound, resolve_gitleaks
from mindie_agent.knowledge.api import (
    STAGED_CONTRIBUTION_SCHEMA,
    ForgeKind,
    GradedUnit,
    PublishIntent,
    PublishReceipt,
)
from mindie_agent.knowledge.distill import (
    MAX_DISTILL_INPUT_BYTES,
    allows_publication,
    is_safe_git_branch,
    is_safe_target_repo,
)
from mindie_agent.knowledge.git_host import (
    ForgeError,
    ForgeTimeoutError,
    GitHostAdapter,
    RemoteBranchStatus,
    build_git_host_adapter,
)
from mindie_agent.knowledge.index import DependencyGraphError, validate_and_compute_closures
from mindie_agent.knowledge.maintenance import (
    redact_evidence_hostnames,
    resolve_linked_evidence,
    structured_evidence_findings,
)
from mindie_agent.knowledge.model import UnitValidationError, parse_unit_bytes
from mindie_agent.knowledge.snapshot import (
    merge_layer_units,
    read_local_registry,
    resolve_active_feeds_root,
    resolve_kb_root,
    scan_nodes_tree,
)
from mindie_agent.knowledge.state_store import KbStateStore
from mindie_agent.knowledge.uri import MAX_UNIT_FILE_BYTES, canonical_unit_relpath

__all__ = (
    "MAX_BATCH_TOTAL_BYTES",
    "FrozenBatch",
    "ReconcileEntry",
    "freeze_batch",
    "reconcile_intents",
    "resolve_gitleaks",
    "run_publish",
)

MAX_BATCH_TOTAL_BYTES: int = 16 * 1024 * 1024
_FORBIDDEN_BASE_BRANCHES: frozenset[str] = frozenset({"main", "master"})


@dataclass(frozen=True, slots=True)
class FrozenBatch:
    """Immutable staged contribution batch inside kb_root/outbox/<batch_id>/."""

    batch_id: str
    batch_dir: Path
    manifest_path: Path
    manifest_sha256: str
    staged_files: tuple[Path, ...]
    unit_ids: tuple[str, ...]
    total_bytes: int
    unit_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReconcileEntry:
    """Read-only reconciliation comparison between local publish_intent and remote forge state."""

    intent: PublishIntent
    remote: RemoteBranchStatus
    head_matches: bool
    recommended_action: str
    updated_state: str | None = None


def _new_batch_id() -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"pub-{ts}-{uuid.uuid4().hex[:8]}"


def freeze_batch(
    *,
    kb_root: Path,
    store: KbStateStore,
    unit_ids: Sequence[str] | None = None,
    deadline: Deadline | None = None,
    staging_root: Path | None = None,
) -> tuple[FrozenBatch | None, str | None, str]:
    """Freeze contribute-eligible local units into immutable outbox/<batch_id>/ (<120L).

    Returns (FrozenBatch | None, error_code | None, message).
    """
    local_root = kb_root / "local"
    if not local_root.is_dir():
        return None, "nothing_to_publish", "No local units directory found"

    registry = read_local_registry(local_root)
    local_units = scan_nodes_tree(
        local_root,
        source_layer="local",
        origin_lookup=lambda uid: registry.get(uid, "local-only"),
    )
    if not local_units:
        return None, "nothing_to_publish", "No local units found to publish"

    requested = sorted(local_units) if unit_ids is None else tuple(dict.fromkeys(unit_ids))
    selected: list[GradedUnit] = []
    blocked_local_only: list[str] = []

    for uid in requested:
        unit = local_units.get(uid)
        if unit is None:
            return None, "unit_not_found", f"Requested local unit not found: {uid}"
        reg_tier = registry.get(uid, "local-only")
        db_tier = (
            store.get_unit_origin(uid, deadline=deadline) if store.db_path.exists() else None
        )
        if reg_tier == "local-only" or db_tier == "local-only" or unit.origin_tier == "local-only":
            blocked_local_only.append(uid)
            continue
        if reg_tier != "contribute":
            blocked_local_only.append(uid)
            continue
        selected.append(unit)

    if blocked_local_only and (unit_ids is not None or not selected):
        return (
            None,
            "local_only_unit_forbidden",
            f"Refusing to publish irreversible local-only units: {', '.join(sorted(blocked_local_only))}",
        )
    if not selected:
        return None, "nothing_to_publish", "No contribute-eligible local units found"

    batch_id = _new_batch_id()
    outbox = kb_root / "outbox" if staging_root is None else staging_root
    batch_dir = outbox / batch_id
    files_root = batch_dir / "files"
    files_root.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    staged_paths: list[Path] = []
    total_bytes = 0

    for unit in sorted(selected, key=lambda u: u.unit_id):
        rel = canonical_unit_relpath(unit.node_path, unit.unit_id)
        src = local_root / unit.relative_path
        read_res = safe_read_bounded(
            src, root=local_root, max_bytes=MAX_UNIT_FILE_BYTES, compute_sha256=True
        )
        if read_res.truncated:
            return None, "unit_too_large", f"Unit exceeds 256 KiB limit: {unit.unit_id}"
        if read_res.sha256 != unit.file_sha256:
            return None, "unit_changed_during_freeze", f"Local unit changed during freeze: {unit.unit_id}"
        total_bytes += len(read_res.data)
        if total_bytes > MAX_BATCH_TOTAL_BYTES:
            return None, "batch_too_large", f"Batch exceeds {MAX_BATCH_TOTAL_BYTES} B limit"

        dst = files_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(read_res.data)
        staged_paths.append(dst)
        manifest_entries.append(
            {
                "unit_id": unit.unit_id,
                "node_path": unit.node_path,
                "relative_path": rel,
                "revision": unit.revision,
                "origin_tier": "contribute",
                "size_bytes": len(read_res.data),
                "sha256": read_res.sha256,
            }
        )

    manifest_payload = {
        "schema": STAGED_CONTRIBUTION_SCHEMA,
        "batch_id": batch_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_bytes": total_bytes,
        "files": manifest_entries,
    }
    manifest_text = json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    manifest_path = batch_dir / "manifest.json"
    atomic_write_text(manifest_path, manifest_text)
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

    return (
        FrozenBatch(
            batch_id=batch_id,
            batch_dir=batch_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            staged_files=tuple(staged_paths),
            unit_ids=tuple(u.unit_id for u in sorted(selected, key=lambda item: item.unit_id)),
            total_bytes=total_bytes,
            unit_refs=tuple(u.ref for u in sorted(selected, key=lambda item: item.unit_id)),
        ),
        None,
        "frozen",
    )


def _verify_frozen_batch(
    batch: FrozenBatch,
    *,
    kb_root: Path,
    gitleaks_bin: Path | str | None,
    deadline: Deadline,
) -> tuple[bool, str | None, str]:
    """Re-read frozen outbox files, verify SHA-256 + DAG + Fail-Closed Track-2 redaction."""
    manifest_bytes = batch.manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != batch.manifest_sha256:
        return False, "outbox_tampered", "Outbox manifest SHA-256 mismatch"
    manifest = json.loads(manifest_bytes)
    files_root = batch.batch_dir / "files"
    staged_units: dict[str, GradedUnit] = {}
    verify_paths: list[Path] = []

    for entry in manifest["files"]:
        rel = str(entry["relative_path"])
        target = files_root / rel
        res = safe_read_bounded(
            target, root=files_root, max_bytes=MAX_UNIT_FILE_BYTES, compute_sha256=True
        )
        if res.truncated or len(res.data) != int(entry["size_bytes"]):
            return False, "outbox_tampered", f"Outbox byte-size mismatch for {rel}"
        if res.sha256 != str(entry["sha256"]):
            return False, "outbox_tampered", f"Outbox SHA-256 mismatch for {rel}"
        try:
            unit = parse_unit_bytes(
                res.data,
                node_path=str(entry["node_path"]),
                source_layer="local",
                origin_tier="contribute",
                relative_path=rel,
                file_sha256=res.sha256 or "",
                reject_crlf=True,
            )
        except (UnitValidationError, ValueError) as exc:
            return False, "outbox_schema_invalid", f"Staged unit schema invalid ({rel}): {exc}"
        staged_units[unit.unit_id] = unit
        verify_paths.append(target)

    feeds_root, _, _ = resolve_active_feeds_root(kb_root)
    feed_units = scan_nodes_tree(feeds_root, source_layer="feed") if feeds_root else {}
    projected = merge_layer_units(feed_units, staged_units)
    try:
        validate_and_compute_closures(projected, strict_replaced_by=True)
    except DependencyGraphError as exc:
        return False, "outbox_dag_invalid", f"Full-tree DAG verification failed: {exc}"

    evidence_digests: dict[Path, str] = {}
    for unit in staged_units.values():
        findings = []
        redact_evidence_hostnames(
            (unit.conditions, unit.provenance.ablation_receipt), on_finding=findings.append
        )
        if findings:
            return False, "outbound_redaction_blocked", f"Unredacted hostname in {unit.unit_id}"
        linked = []
        for ref in unit.provenance.evidence_refs:
            if not ref.startswith(("evidence/", "docs/evidence/")):
                continue
            evidence_path = (
                resolve_linked_evidence(ref, unit.node_path, root=feeds_root) if feeds_root else None
            )
            if evidence_path is None:
                return False, "missing_linked_evidence", f"Evidence for {unit.unit_id} is absent from the feed"
            linked.append(evidence_path)
            if evidence_path not in evidence_digests:
                if structured_evidence_findings(evidence_path, root=feeds_root):
                    return False, "outbound_redaction_blocked", f"Unredacted hostname in evidence for {unit.unit_id}"
                evidence = safe_read_bounded(
                    evidence_path, root=feeds_root, max_bytes=MAX_DISTILL_INPUT_BYTES, compute_sha256=True
                )
                if evidence.truncated:
                    return False, "linked_evidence_too_large", f"Evidence exceeds size limit for {unit.unit_id}"
                evidence_digests[evidence_path] = f"sha256:{evidence.sha256}"
                verify_paths.append(evidence_path)
        if (
            unit.provenance.ablation_receipt is not None
            and unit.provenance.source_digest not in {evidence_digests[path] for path in linked}
        ):
            return False, "linked_evidence_digest_mismatch", f"Evidence hash mismatch for {unit.unit_id}"

    redaction_results = redact_outbound(verify_paths, gitleaks_bin=gitleaks_bin, deadline=deadline)
    for idx, r in enumerate(redaction_results):
        if r.blocked:
            return (
                False,
                "outbound_redaction_blocked",
                f"Fail-Closed outbound redaction blocked {verify_paths[idx].name}: {r.block_reason}",
            )
        if r.findings:
            rules = sorted({f.rule_id for f in r.findings})
            return (
                False,
                "outbound_redaction_blocked",
                f"Unredacted sensitive matches in {verify_paths[idx].name}: {', '.join(rules)}",
            )
    return True, None, "verified"


def _run_git(
    git_bin: Path,
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    deadline: Deadline,
) -> tuple[bool, bool, str, str]:
    """Execute git via core.process.run_owned with LF enforcement, protocol.ext.allow=never, and enterprise CA env."""
    argv = (
        str(git_bin),
        "-c",
        "core.autocrlf=false",
        "-c",
        "core.eol=lf",
        "-c",
        "protocol.ext.allow=never",
        *args,
    )
    git_env = git_transport_environment()
    out = run_owned(
        ProcessSpec(
            argv=argv,
            cwd=cwd,
            deadline=deadline,
            env_overrides=tuple(git_env.items()),
            max_capture_bytes=512 * 1024,
        )
    )
    stdout = out.stdout.decode("utf-8", errors="replace").strip()
    stderr = out.stderr.decode("utf-8", errors="replace").strip()
    return out.outcome is OutcomeState.SUCCEEDED, out.timed_out or out.cancelled, stdout, stderr


def run_publish(
    *,
    target_repo: str,
    forge: ForgeKind = "git",
    base_branch: str = "main",
    unit_ids: Sequence[str] | None = None,
    kb_root: Path | None = None,
    config_home: Path | None = None,
    project_path: Path | str | None = None,
    adapter: GitHostAdapter | None = None,
    gitleaks_bin: Path | str | None = None,
    dry_run: bool = False,
    author_name: str = "mindie-agent",
    author_email: str = "mindie-agent@users.noreply.example",
    deadline: Deadline | None = None,
) -> PublishReceipt:
    """Execute explicit zero-model kb publish with Fail-Closed redaction, intents, and Receipt Honesty."""
    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    resolved_kb = kb_root if kb_root is not None else resolve_kb_root()
    store = KbStateStore(resolved_kb / "kb-state.sqlite3")

    if not is_safe_target_repo(target_repo):
        return PublishReceipt(
            ok=False,
            batch_id="",
            state="rejected",
            error_code="invalid_target_repo",
            message=f"Unsafe or malformed target_repo rejected: {target_repo!r}",
        )
    if not is_safe_git_branch(base_branch):
        return PublishReceipt(
            ok=False,
            batch_id="",
            state="rejected",
            error_code="invalid_branch_name",
            message=f"Unsafe or malformed base_branch rejected: {base_branch!r}",
        )

    # 1. Hard-block if any unresolved intent/unknown exists
    if store.db_path.exists():
        unresolved = store.list_unresolved_intents(deadline=budget)
        if unresolved:
            first = unresolved[0]
            return PublishReceipt(
                ok=False,
                batch_id=first.batch_id,
                state=first.state,
                branch_name=first.branch_name,
                error_code="unresolved_publish_intent",
                message=(
                    f"Unresolved publish batch {first.batch_id} (state={first.state}); "
                    "run `mindie-agent kb publish --reconcile` first."
                ),
            )

    # 2. Live consent check before freezing (REQ-026: threads explicit project_path)
    consent = allows_publication(target_repo, project_path=project_path, config_home=config_home)
    if not consent.allowed:
        return PublishReceipt(
            ok=False,
            batch_id="",
            state="rejected",
            error_code="consent_denied",
            message=f"Publication consent denied: {consent.reason}",
        )

    staging = tempfile.TemporaryDirectory(prefix="mindie-kb-preview-") if dry_run else nullcontext()
    with staging as scratch:
        # 3. Freeze contribute-only batch (<120L)
        batch, err_code, err_msg = freeze_batch(
            kb_root=resolved_kb, store=store, unit_ids=unit_ids, deadline=budget,
            staging_root=Path(scratch) if scratch is not None else None,
        )
        if batch is None:
            return PublishReceipt(
                ok=False,
                batch_id="",
                state="rejected",
                error_code=err_code,
                message=err_msg,
            )

        # 4. Zero-model SHA-256 + DAG + Fail-Closed Track 2 dual-layer redaction
        ok_ver, ver_code, ver_msg = _verify_frozen_batch(
            batch, kb_root=resolved_kb, gitleaks_bin=gitleaks_bin, deadline=budget
        )
        if not ok_ver:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="rejected",
                error_code=ver_code,
                message=ver_msg,
            )

    branch_name = f"contrib/{batch.batch_id}"
    if branch_name in _FORBIDDEN_BASE_BRANCHES or branch_name == base_branch:
        return PublishReceipt(
            ok=False,
            batch_id=batch.batch_id,
            state="rejected",
            error_code="invalid_branch_name",
            message=f"Refusing push to protected base branch: {branch_name}",
        )

    git_bin = resolve_git()
    if git_bin is None:
        return PublishReceipt(
            ok=False,
            batch_id=batch.batch_id,
            state="failed",
            branch_name=branch_name,
            error_code="git_missing",
            message="git executable not found",
        )

    host_adapter = adapter if adapter is not None else build_git_host_adapter(forge)

    if dry_run:
        return PublishReceipt(
            ok=True,
            batch_id="",
            state="dry_run",
            message="Validated eligible units and outbound redaction.",
            planned_refs=batch.unit_refs,
        )

    # 5. Prepare isolated worktree, commit LF-only files, persist pre-write intent, fast-forward push
    with tempfile.TemporaryDirectory(prefix="mindie-kb-pub-") as tmp_dir:
        repo_dir = Path(tmp_dir) / "repo"
        ok_clone, timed_out, _, err = _run_git(
            git_bin,
            ("clone", "--depth", "1", "--branch", base_branch, "--single-branch", "--", target_repo, str(repo_dir)),
            deadline=budget,
        )
        if timed_out:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_clone_timeout",
                message="Timed out cloning target repository before write",
            )
        if not ok_clone:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_clone_failed",
                message=f"Failed to clone {target_repo} ({base_branch}): {err}",
            )

        ok_co, _, _, err = _run_git(git_bin, ("checkout", "-b", branch_name), cwd=repo_dir, deadline=budget)
        if not ok_co:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_branch_failed",
                message=err,
            )

        # REQ-014: Single-repo layout (corpora/corpus-manifest.json) writes into corpora/nodes/
        use_corpora_subdir = (repo_dir / "corpora" / "corpus-manifest.json").is_file()
        corpus_root = (repo_dir / "corpora") if use_corpora_subdir else repo_dir
        add_target = "corpora/nodes" if use_corpora_subdir else "nodes"

        files_root = batch.batch_dir / "files"
        for staged in batch.staged_files:
            rel = staged.relative_to(files_root)
            dest = corpus_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged, dest)

        ok_add, _, _, err = _run_git(git_bin, ("add", "--", add_target), cwd=repo_dir, deadline=budget)
        if not ok_add:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_add_failed",
                message=err,
            )

        ok_diff, _, _, _ = _run_git(git_bin, ("diff", "--cached", "--quiet"), cwd=repo_dir, deadline=budget)
        if ok_diff:
            return PublishReceipt(
                ok=True,
                batch_id=batch.batch_id,
                state="unchanged",
                branch_name=branch_name,
                message="Target repository already contains identical units",
            )

        commit_msg = f"kb(contrib): publish {len(batch.unit_ids)} unit(s) [{batch.batch_id}]"
        ok_cm, _, _, err = _run_git(
            git_bin,
            (
                "-c",
                f"user.name={author_name}",
                "-c",
                f"user.email={author_email}",
                "commit",
                "-m",
                commit_msg,
            ),
            cwd=repo_dir,
            deadline=budget,
        )
        if not ok_cm:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_commit_failed",
                message=err,
            )

        ok_sha, _, expected_head, err = _run_git(
            git_bin, ("rev-parse", "HEAD"), cwd=repo_dir, deadline=budget
        )
        if not ok_sha or not expected_head:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_rev_parse_failed",
                message=err,
            )

        # Re-verify live consent immediately prior to writing intent & pushing
        consent_pre_push = allows_publication(target_repo, project_path=project_path, config_home=config_home)
        if not consent_pre_push.allowed:
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="rejected",
                branch_name=branch_name,
                error_code="consent_denied",
                message=f"Publication consent revoked before push: {consent_pre_push.reason}",
            )

        # Persist pre-write intent BEFORE remote mutation
        store.create_publish_intent(
            batch_id=batch.batch_id,
            target_repo=target_repo,
            forge=host_adapter.forge,
            branch_name=branch_name,
            base_branch=base_branch,
            expected_head=expected_head,
            manifest_sha256=batch.manifest_sha256,
            state="intent",
            step_receipts=({"step": "intent_recorded", "expected_head": expected_head},),
            deadline=budget,
        )

        # Strict fast-forward push to contrib/<batch_id> (never --force, never base branch)
        refspec = f"refs/heads/{branch_name}:refs/heads/{branch_name}"
        ok_push, push_timed_out, _, push_err = _run_git(
            git_bin, ("push", "origin", refspec), cwd=repo_dir, deadline=budget
        )
        if push_timed_out:
            store.transition_publish_state(
                batch.batch_id,
                state="unknown",
                append_receipt={"step": "push_timeout", "error": push_err[:256]},
                deadline=budget,
            )
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="unknown",
                branch_name=branch_name,
                error_code="push_timeout_unknown",
                message="git push timed out; batch frozen to unknown. Run --reconcile before retry.",
            )
        if not ok_push:
            store.transition_publish_state(
                batch.batch_id,
                state="failed",
                append_receipt={"step": "push_failed", "error": push_err[:256]},
                deadline=budget,
            )
            return PublishReceipt(
                ok=False,
                batch_id=batch.batch_id,
                state="failed",
                branch_name=branch_name,
                error_code="git_push_failed",
                message=f"git push rejected: {push_err}",
            )

    # 6. Re-verify consent before PR creation
    consent_pre_pr = allows_publication(target_repo, project_path=project_path, config_home=config_home)
    if not consent_pre_pr.allowed:
        store.transition_publish_state(
            batch.batch_id,
            state="unknown",
            append_receipt={"step": "consent_revoked_after_push", "reason": consent_pre_pr.reason},
            deadline=budget,
        )
        return PublishReceipt(
            ok=False,
            batch_id=batch.batch_id,
            state="unknown",
            branch_name=branch_name,
            error_code="consent_denied",
            message=f"Consent revoked after push: {consent_pre_pr.reason}",
        )

    pr_title = f"kb: publish {len(batch.unit_ids)} knowledge unit(s) ({batch.batch_id})"
    pr_body = (
        f"Automated explicit publication batch `{batch.batch_id}`.\n\n"
        f"- Manifest SHA-256: `{batch.manifest_sha256}`\n"
        f"- Units ({len(batch.unit_ids)}): " + ", ".join(f"`{u}`" for u in batch.unit_ids) + "\n"
    )
    try:
        pr_action, pr_url, pr_number = host_adapter.create_or_update_pr(
            target_repo=target_repo,
            head_branch=branch_name,
            base_branch=base_branch,
            title=pr_title,
            body=pr_body,
            deadline=budget,
        )
    except (ForgeTimeoutError, TimeoutError) as exc:
        store.transition_publish_state(
            batch.batch_id,
            state="unknown",
            append_receipt={"step": "pr_timeout", "error": str(exc)[:256]},
            deadline=budget,
        )
        return PublishReceipt(
            ok=False,
            batch_id=batch.batch_id,
            state="unknown",
            branch_name=branch_name,
            error_code="forge_timeout_unknown",
            message=f"Forge API timed out; batch frozen to unknown: {exc}",
        )
    except ForgeError as exc:
        store.transition_publish_state(
            batch.batch_id,
            state="failed",
            append_receipt={"step": "pr_failed", "error": str(exc)[:256]},
            deadline=budget,
        )
        return PublishReceipt(
            ok=False,
            batch_id=batch.batch_id,
            state="failed",
            branch_name=branch_name,
            error_code="forge_api_failed",
            message=str(exc),
        )

    # 7. Receipt Honesty (Principle 14): remote PR succeeded -> local receipt error keeps ok=True
    receipt_warning: str | None = None
    receipt_unconfirmed = False
    try:
        store.transition_publish_state(
            batch.batch_id,
            state=pr_action,
            pr_url=pr_url,
            pr_number=pr_number,
            append_receipt={"step": "pr_synced", "action": pr_action, "pr_url": pr_url},
            deadline=budget,
        )
    except TimeoutError:
        raise
    except Exception as exc:
        receipt_warning = f"local_receipt_update_failed:{type(exc).__name__}:{exc}"
        receipt_unconfirmed = True

    return PublishReceipt(
        ok=True,
        batch_id=batch.batch_id,
        state=pr_action,
        pr_url=pr_url,
        branch_name=branch_name,
        receipt_warning=receipt_warning,
        receipt_unconfirmed=receipt_unconfirmed,
        message=f"Published batch {batch.batch_id} ({pr_action})",
    )


def reconcile_intents(
    *,
    kb_root: Path | None = None,
    batch_id: str | None = None,
    adapter: GitHostAdapter | None = None,
    mark_resolved: bool = False,
    mark_abandoned: bool = False,
    deadline: Deadline | None = None,
) -> tuple[ReconcileEntry, ...]:
    """Read-only remote reconciliation of unresolved publish intents (<80L).

    Never performs remote writes or automatic retries. Only mutates local SQLite state when
    the user explicitly confirms --mark-resolved or --mark-abandoned.
    """
    if mark_resolved and mark_abandoned:
        raise ValueError("Cannot specify both mark_resolved and mark_abandoned")

    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    resolved_kb = kb_root if kb_root is not None else resolve_kb_root()
    store = KbStateStore(resolved_kb / "kb-state.sqlite3")
    if not store.db_path.exists():
        return ()

    if batch_id is not None:
        single = store.get_publish_intent(batch_id, deadline=budget)
        targets = (single,) if single is not None else ()
    else:
        targets = store.list_unresolved_intents(deadline=budget)

    entries: list[ReconcileEntry] = []
    for intent in targets:
        host = adapter if adapter is not None else build_git_host_adapter(intent.forge)
        remote = host.query_pr_and_branch(
            target_repo=intent.target_repo,
            head_branch=intent.branch_name,
            base_branch=intent.base_branch,
            deadline=budget,
        )
        head_matches = bool(remote.branch_exists and remote.remote_head_sha == intent.expected_head)
        if head_matches or remote.pr_state in ("open", "merged"):
            recommendation = "remote_present:confirm_with_--mark-resolved"
        else:
            recommendation = "remote_absent:confirm_with_--mark-abandoned"

        updated_state: str | None = None
        if mark_resolved:
            if not (head_matches or remote.pr_state in ("open", "merged")):
                raise ValueError(
                    f"Refusing --mark-resolved for {intent.batch_id}: remote head does not match expected_head"
                )
            store.transition_publish_state(
                intent.batch_id,
                state="submitted",
                pr_url=remote.pr_url,
                pr_number=remote.pr_number,
                append_receipt={"step": "reconciled_resolved", "remote_head": remote.remote_head_sha},
                deadline=budget,
            )
            updated_state = "submitted"
        elif mark_abandoned:
            store.transition_publish_state(
                intent.batch_id,
                state="failed",
                append_receipt={"step": "reconciled_abandoned", "remote_head": remote.remote_head_sha},
                deadline=budget,
            )
            updated_state = "failed"

        entries.append(
            ReconcileEntry(
                intent=intent,
                remote=remote,
                head_matches=head_matches,
                recommended_action=recommendation,
                updated_state=updated_state,
            )
        )
    return tuple(entries)
