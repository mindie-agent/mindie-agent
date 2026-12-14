# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Active milestone C6 distillation pipeline, unified privacy gate, and Track-1 local redaction.

[Invariants]
- Strictly milestone-triggered (task_state in {'verified_milestone', 'completed'}); rejects Stop/in_flight.
- Unified <200L consent gate built solely on core.consent.read_consent / evaluate_consent with live
  file reads and strict separation of allows_capture vs allows_publication.
- Proposal-first zero-model fast lane (<100ms, model_calls=0); optional --model-mode explicit uses
  KbStateStore summary_ledger (0 langmem/langgraph) and never replays outcome_unknown.
- Track 1 local redaction runs strictly in-process via core.redact.redact_local (<5ms, 0 network,
  0 Gitleaks) while decomposing valid repo@sha:path provenance locators to prevent false positives.
- origin_tier='local-only' is sticky and dual-written to local-registry.json and kb-state.sqlite3.
- All external processes route exclusively through mindie_agent.core.process.run_owned().
[Timeouts & Locks] Honors caller Deadline on SQLite writes and optional explicit model subprocesses.
[Side-Effect Policy] Dry-run performs zero disk writes; normal distill writes only inside kb_root/local/,
kb_root/snapshots/, and kb-state.sqlite3.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, Literal, cast

from mindie_agent.core.cli_kit import InputPayloadError, load_json_input_file
from mindie_agent.core.consent import (
    ConsentDecision,
    ConsentState,
    ConsentTier,
    evaluate_consent,
)
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline, EffectState, ExitCode, MindieCoreError, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import has_redaction_findings, redact_json_value
from mindie_agent.knowledge.api import (
    DISTILL_CANDIDATE_SCHEMA,
    DISTILL_INPUT_V2_SCHEMA,
    L1_ALLOWED_STRENGTHS,
    TIER_ALLOWED_CATEGORIES,
    DistillMaterial,
    DistillMaterialKind,
    DistillMaterialOutcome,
    DistillModelMode,
    DistillProposal,
    DistillReceipt,
    EvidenceStrength,
    GradedUnit,
    OriginTier,
    QuickDistillInput,
    UnitCategory,
    UnitIdentity,
    UnitProvenance,
    UnitStatus,
    UnitTier,
    UnitTriggers,
)
from mindie_agent.knowledge.conditions import match_conditions
from mindie_agent.knowledge.index import (
    DependencyGraphError,
    IndexedUnit,
    validate_and_compute_closures,
)
from mindie_agent.knowledge.maintenance import redact_evidence_hostnames, resolve_linked_evidence
from mindie_agent.knowledge.model import (
    UnitValidationError,
    canonical_json,
    estimate_text_tokens,
    freeze_mapping,
    parse_unit_text,
    render_unit_markdown,
)
from mindie_agent.knowledge.snapshot import (
    LOCAL_REGISTRY_SCHEMA_VERSION,
    build_snapshot,
    merge_layer_units,
    read_local_registry,
    read_local_registry_entries,
    resolve_active_feeds_root,
    resolve_kb_root,
    scan_nodes_tree,
    write_snapshot,
)
from mindie_agent.knowledge.state_store import KbStateStore, list_recent_rejected_readonly
from mindie_agent.knowledge.uri import (
    MAX_CORPUS_RELPATH_BYTES,
    canonical_unit_relpath,
    is_common_node_path,
    normalize_node_prefix,
    parse_ref,
    redirect_legacy_ref,
    validate_node_path,
    validate_unit_id,
    validate_unit_path_budget,
)

__all__ = (
    "MAX_DISTILL_INPUT_BYTES",
    "RELATED_BODY_BUDGET_BYTES",
    "ConsentCheck",
    "allows_capture",
    "allows_publication",
    "compact_unit_body",
    "compute_scope_digest",
    "is_safe_git_branch",
    "is_safe_target_repo",
    "load_distill_payload",
    "parse_distill_payload",
    "redact_proposal_local",
    "run_distill",
    "scaffold_distill_proposal",
    "validate_proposal_projection",
    "value_gate",
)

MAX_DISTILL_INPUT_BYTES: int = 2 * 1024 * 1024
RELATED_BODY_BUDGET_BYTES: int = 16_384
SOFT_BODY_BYTES: int = 4_096
HARD_BODY_BYTES: int = 8_192

_VALID_TASK_STATES: frozenset[str] = frozenset({"verified_milestone", "completed"})
_DISTILL_INPUT_V1_SCHEMA = "mindie-distill-input/1"
_VALID_MATERIAL_KINDS: frozenset[str] = frozenset(
    {"experiment", "commit", "diagnosis", "hardware_doc"}
)
_VALID_MATERIAL_OUTCOMES: frozenset[str] = frozenset({"verified", "refuted", "observed"})
_GIT_LOCATOR_RE = re.compile(
    r"^(?P<repo>[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)@(?P<rev>[0-9a-fA-F]{7,64}):(?P<path>.+)$"
)
_TARGET_REPO_RE = re.compile(r"^[^\s\x00-\x1f]{3,512}$")
_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,254}$")
# A six-digit measurement in a note about a failure must not become an error
# signature. Require a nearby code label, runtime shorthand or named ACL error.
_ERROR_CODE_RE = re.compile(
    r"""
    (?<![A-Za-z0-9_]) (?P<symbol>E[A-Z][0-9]{4}) (?![A-Za-z0-9_])
    | (?<![.A-Za-z0-9_]) (?P<acl>[1-9][0-9]{5}) (?=[ \t]+ACL_ERROR_[A-Z])
    | (?:
        (?i:(?<![a-z0-9_])
            (?:err(?:or)?(?:[ _-]?(?:code|no))?|ret(?:urn)?[ _-]?code|cann|ascend|hccl|rts|acl(?:nn)?)
            (?![a-z0-9_]))
        | 错误码 | 返回码 | 报错 | ACL_ERROR_[A-Z0-9_]+(?![A-Za-z0-9_])
    )
    [ \t:：=为(（\["'`]* (?P<number>[1-9][0-9]{5}) (?![A-Za-z0-9_]|[.,][0-9])
    (?![ \t-]*(?:
        (?i:tokens?|requests?|samples?|iterations?|batches|bytes?|[kmgt]i?b|[numμµ]?s|seconds?)\b
        | 毫秒 | 微秒 | 纳秒 | 秒 | 次 | 字节 | 个 | 条
    ))
    """,
    re.VERBOSE,
)
_LINK_OR_CODE_RE = re.compile(
    r"(?<!\\)(?:(?P<ticks>`+)|(?<![a-zA-Z0-9_])\[[^\[\]\\]*\]\([ \t]*"
    r"(?P<destination><[^<>]+>|(?:[^\s()\[\]\\<>]|\\.|\([^()]*\))+)"
    r"""(?:[ \t]+(?:"[^"]*"|'[^']*'))?[ \t]*\))"""
)
_STOP_WORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "with", "when", "from", "into", "that", "this", "before", "after", "under", "during"}
)


def is_safe_target_repo(target_repo: str) -> bool:
    """Reject git option injection (leading '-') and ext:: RCE protocol (REQ-007)."""
    if not isinstance(target_repo, str):
        return False
    cleaned = target_repo.strip()
    if not cleaned or not _TARGET_REPO_RE.match(cleaned):
        return False
    if cleaned.startswith("-"):
        return False
    low = cleaned.lower()
    return not (low.startswith("ext::") or "::" in low.split("/", 1)[0])


def is_safe_git_branch(branch: str) -> bool:
    """Reject leading '-', traversal '..', and control characters in git branch names (REQ-007)."""
    if not isinstance(branch, str):
        return False
    cleaned = branch.strip()
    if not cleaned or cleaned.startswith("-") or ".." in cleaned or "@{" in cleaned:
        return False
    return bool(_SAFE_BRANCH_RE.match(cleaned))


# ---------------------------------------------------------------------------
# Unified Privacy Gate (<200L, single source core.consent)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConsentCheck:
    """Result of evaluating capture or publication privacy consent."""

    allowed: bool
    state: ConsentState
    origin_tier: OriginTier
    reason: str
    decision: ConsentDecision


def _consent_tier_to_origin(tier: ConsentTier) -> OriginTier:
    if tier in (ConsentTier.CONTRIBUTE_KB, ConsentTier.CONTRIBUTE_ALL):
        return "contribute"
    return "local-only"


def allows_capture(
    workspace_root: Path | str,
    *,
    config_home: Path | None = None,
) -> ConsentCheck:
    """Check whether active milestone distillation is authorized for workspace_root."""
    ws = Path(workspace_root).expanduser()
    decision = evaluate_consent("kb_distill_local", project_path=ws, config_home=config_home)
    if decision.state is ConsentState.UNAVAILABLE:
        return ConsentCheck(False, ConsentState.UNAVAILABLE, "local-only", decision.reason, decision)
    if decision.state is not ConsentState.ALLOWED or decision.record is None:
        return ConsentCheck(False, ConsentState.WITHDRAWN, "local-only", decision.reason, decision)
    return ConsentCheck(
        allowed=True,
        state=ConsentState.ALLOWED,
        origin_tier=_consent_tier_to_origin(decision.record.tier),
        reason=decision.reason,
        decision=decision,
    )


def allows_publication(
    target_repo: str,
    *,
    project_path: Path | str | None = None,
    config_home: Path | None = None,
) -> ConsentCheck:
    """Check whether explicit outbound kb publish is authorized for target_repo & project_path (REQ-026/REQ-007)."""
    offline_flag = os.environ.get("MINDIE_OFFLINE", "").strip().lower()
    if offline_flag in ("1", "true", "yes", "on"):
        decision = evaluate_consent("kb_publish_public", project_path=project_path, config_home=config_home)
        return ConsentCheck(False, ConsentState.WITHDRAWN, "local-only", "offline_mode_enabled", decision)

    if not is_safe_target_repo(target_repo):
        decision = evaluate_consent("kb_publish_public", project_path=project_path, config_home=config_home)
        return ConsentCheck(False, ConsentState.WITHDRAWN, "local-only", "invalid_target_repo", decision)

    decision = evaluate_consent("kb_publish_public", project_path=project_path, config_home=config_home)
    if decision.state is ConsentState.UNAVAILABLE:
        return ConsentCheck(False, ConsentState.UNAVAILABLE, "local-only", decision.reason, decision)
    if decision.state is not ConsentState.ALLOWED or decision.record is None:
        return ConsentCheck(False, ConsentState.WITHDRAWN, "local-only", decision.reason, decision)
    return ConsentCheck(
        allowed=True,
        state=ConsentState.ALLOWED,
        origin_tier="contribute",
        reason=decision.reason,
        decision=decision,
    )


# ---------------------------------------------------------------------------
# Input Loading, Value Gate, Compression, Projection & Track-1 Redaction
# ---------------------------------------------------------------------------


def load_distill_payload(input_source: Path | str) -> dict[str, Any]:
    """Load JSON distillation payload from file or '-' (stdin), stripping UTF-8 BOM and enforcing <=2 MiB cap."""
    source: Path | str = "-"
    if str(input_source) != "-":
        source = Path(input_source).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Distill input is missing or not a regular file: {source}")
    try:
        parsed = load_json_input_file(source, max_bytes=MAX_DISTILL_INPUT_BYTES)
    except InputPayloadError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(parsed, dict):
        raise ValueError("Distill input payload must be a JSON object")
    return parsed


def _allocate_unit_id_within_budget(title: str, node_path: str) -> str:
    tokens = [t for t in re.findall(r"[a-z0-9]+", title.lower()) if t]
    title_hash = hashlib.sha256(f"{node_path}:{title.strip()}".encode()).hexdigest()[:6]
    max_slug = MAX_CORPUS_RELPATH_BYTES - len(f"nodes/{node_path}/unit-.md".encode())
    max_slug = min(max_slug, 118)
    if max_slug < 8:
        raise ValueError(f"node_path leaves insufficient path budget for unit_id: {node_path!r}")

    raw_slug = "-".join(tokens).strip("-")
    if len(raw_slug) < 3:
        slug = f"note-{title_hash}"
    elif len(raw_slug) > max_slug:
        keep = max(3, max_slug - 7)
        trimmed = raw_slug[:keep].rstrip("-") or "note"
        slug = f"{trimmed}-{title_hash}"
    else:
        slug = raw_slug
    unit_id = f"unit-{slug}"
    validate_unit_path_budget(node_path, unit_id)
    return unit_id


def _unused_unit_id(proposal: DistillProposal, existing: Mapping[str, GradedUnit]) -> str:
    """Reserve space for a sequence number even when the title fills the path budget."""
    uid = proposal.unit_id
    if uid not in existing:
        return uid
    prefix = f"nodes/{proposal.node_path}/unit-.md"
    budget = min(120, MAX_CORPUS_RELPATH_BYTES - len(prefix.encode()))
    slug = uid.removeprefix("unit-")
    for number in range(2, len(existing) + 3):
        suffix = f"-{number}"
        if budget - len(suffix) < 1:
            break
        candidate = f"unit-{slug[:budget - len(suffix)].rstrip('-')}{suffix}"
        if candidate not in existing:
            validate_unit_path_budget(proposal.node_path, candidate)
            return candidate
    raise ValueError("No unique unit ID fits this node. Choose a shorter domain.")


def _visible_trigger_text(text: str, destinations: list[str]) -> str:
    """Defer inline Markdown destinations while keeping labels, literal paths and code."""
    if "](" not in text:
        return text
    parts: list[str] = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not line[marker.end():].strip():
                fence = ""
        if fence or marker or line.startswith(("    ", "\t")):
            parts.append(line)
            continue
        start = 0
        ticks = ""
        for token in _LINK_OR_CODE_RE.finditer(line):
            if token["ticks"]:
                if not ticks:
                    ticks = token["ticks"]
                elif token["ticks"] == ticks:
                    ticks = ""
            elif not ticks:
                parts.append(line[start:token.start("destination")])
                destinations.append(token["destination"])
                start = token.end("destination")
        parts.append(line[start:])
    return " ".join(parts)


def scaffold_distill_proposal(
    quick: QuickDistillInput,
    *,
    existing_units: Mapping[str, GradedUnit | IndexedUnit] | None = None,
    conditions_override: Mapping[str, Any] | None = None,
) -> tuple[tuple[DistillMaterial, ...], DistillProposal]:
    """Deterministically transform QuickDistillInput into grounded DistillMaterial[] + DistillProposal."""
    title = quick.title.strip()
    observation = quick.observation.strip()
    if not title or not observation:
        raise ValueError("Quick distill requires non-empty title and observation")
    if quick.force_new and quick.update_ref:
        raise ValueError("Choose either --update or --force-new.")

    root_cause = quick.root_cause.strip()
    fix = quick.fix.strip()

    # 1. Material grounding (evidence files -> candidate exp -> synthesized CLI material)
    materials: list[DistillMaterial] = []
    has_receipt_or_ref = bool(quick.ablation_receipt) or any(ref.strip() for ref in quick.evidence_refs)
    has_evidence = has_receipt_or_ref
    for raw_ev in quick.evidence_paths:
        ev_path = Path(raw_ev).expanduser().resolve()
        if not ev_path.exists():
            raise MindieCoreError(
                f"Distill --evidence file does not exist: {ev_path}",
                error_code="EVIDENCE_FILE_NOT_FOUND",
                remediation="Pass an existing local regular file path to --evidence.",
                reportable=False,
                exit_code=ExitCode.USAGE_ERROR,
                effect_state=EffectState.NOT_APPLIED,
            )
        if not ev_path.is_file():
            raise MindieCoreError(
                f"Distill --evidence path is not a regular file: {ev_path}",
                error_code="EVIDENCE_NOT_A_FILE",
                remediation="Pass a regular file path (not a directory) to --evidence.",
                reportable=False,
                exit_code=ExitCode.USAGE_ERROR,
                effect_state=EffectState.NOT_APPLIED,
            )
        res = safe_read_bounded(ev_path, root=ev_path.parent, max_bytes=256 * 1024, compute_sha256=True)
        sha = res.sha256
        excerpt = res.data.decode("utf-8", errors="replace")[:4096]
        file_has_evidence = bool(res.data.strip())
        has_evidence |= file_has_evidence
        materials.append(
            DistillMaterial(
                kind="diagnosis",
                outcome="verified" if file_has_evidence else "observed",
                source_locator=f"local-evidence:{ev_path.name}@sha256:{sha[:12]}",
                content=excerpt or observation,
                evidence_refs=quick.evidence_refs,
                source_digest=f"sha256:{sha}",
            )
        )

    if not materials:
        if quick.exp_id or quick.ablation_receipt is not None:
            exp_tag = (quick.exp_id or "candidate").strip()
            head_tag = (quick.git_head or "local").strip()
            materials.append(
                DistillMaterial(
                    kind="experiment",
                    outcome="verified" if has_evidence else "observed",
                    source_locator=quick.evidence_refs[0] if quick.evidence_refs else f"exp:{exp_tag}@{head_tag}",
                    content="\n".join(p for p in (observation, root_cause, fix) if p),
                    evidence_refs=quick.evidence_refs,
                    source_digest=quick.source_digest,
                )
            )
        else:
            synth_digest = hashlib.sha256(
                canonical_json({"title": title, "observation": observation, "root_cause": root_cause, "fix": fix}).encode()
            ).hexdigest()
            materials.append(
                DistillMaterial(
                    kind="diagnosis",
                    outcome="verified" if has_evidence else "observed",
                    source_locator=f"cli-distill:{synth_digest[:12]}",
                    content="\n".join(p for p in (observation, root_cause, fix) if p),
                    evidence_refs=quick.evidence_refs,
                    source_digest=quick.source_digest or f"sha256:{synth_digest}",
                )
            )

    # 2. Resolve update identity before inferring defaults.
    existing_u = None
    if quick.update_ref:
        parsed_upd = parse_ref(redirect_legacy_ref(quick.update_ref))
        if parsed_upd is None:
            raise ValueError(f"Invalid --update ref: {quick.update_ref!r}")
        cand_id = f"unit-{parsed_upd.unit_id}" if parsed_upd.is_short_slug else parsed_upd.unit_id
        existing_u = existing_units.get(cand_id) if existing_units is not None else None
        if existing_u is None:
            raise ValueError(f"Update target {quick.update_ref!r} was not found in the active KB snapshot")
        if parsed_upd.revision is not None and parsed_upd.revision != existing_u.revision:
            raise ValueError(f"Stale --update ref {quick.update_ref!r}. Retry with {existing_u.ref!r}.")

    if quick.tier != "auto":
        tier: UnitTier = quick.tier
    elif existing_u is not None:
        tier = existing_u.tier
    elif quick.ablation_receipt is not None:
        tier = "L4"
    elif fix or root_cause:
        tier = "L2"
    else:
        tier = "L2"
    category: UnitCategory = {
        "L1": "measurement",
        "L2": "sop",
        "L3": "workflow",
        "L4": "mutator",
    }[tier]
    evidence_strength: EvidenceStrength = "single_observation"
    if existing_u is not None and existing_u.evidence_strength in ("hardware_spec", "software_contract"):
        evidence_strength = existing_u.evidence_strength

    action: Literal["create", "update"] = "create"
    conditions = quick.conditions if conditions_override is None else conditions_override
    inherits_from: tuple[str, ...] = ()
    if existing_u is not None:
        unit_id = existing_u.unit_id
        node_path = normalize_node_prefix(quick.domain) or existing_u.node_path
        if tier == existing_u.tier:
            category = existing_u.category
        if conditions_override is None and not quick.conditions:
            conditions = existing_u.conditions
        inherits_from = existing_u.inherits_from
        action = "update"
    else:
        node_path = normalize_node_prefix(quick.domain) or "local-notes"
        unit_id = _allocate_unit_id_within_budget(title, node_path)

    # 3. Markdown & trigger scaffolding
    sections: list[str] = [f"## Observation\n\n{observation}"]
    if root_cause:
        sections.append(f"## Root Cause\n\n{root_cause}")
    if fix:
        sections.append(f"## Verified Fix\n\n{fix}")
    if quick.exp_id:
        meta_bits = [f"exp_id={quick.exp_id}"]
        if quick.campaign_id:
            meta_bits.append(f"campaign_id={quick.campaign_id}")
        if quick.config_key:
            meta_bits.append(f"config_key={quick.config_key}")
        sections.append("## Experiment Metadata\n\n" + ", ".join(meta_bits))
    body = compact_unit_body("\n\n".join(sections) + "\n")

    fields = (title, observation, root_cause, fix)
    combined_text = " ".join(fields)
    detected_codes = (
        match["symbol"] or match["acl"] or match["number"]
        for field in fields
        for match in _ERROR_CODE_RE.finditer(field)
    )
    error_sigs = tuple(dict.fromkeys([*(c.strip() for c in quick.error_codes if c.strip()), *detected_codes]))

    # Keep link targets searchable, but let visible terms claim the eight trigger slots first.
    keyword_text = combined_text
    if "](" in combined_text:
        destinations: list[str] = []
        visible = [_visible_trigger_text(field, destinations) for field in fields]
        keyword_text = " ".join((*visible, *destinations))
    kw_candidates = [
        tok
        for tok in re.findall(r"[a-z][a-z0-9_-]{2,31}", keyword_text.lower())
        if tok not in _STOP_WORDS
    ]
    keywords = tuple(dict.fromkeys(kw_candidates))[:8]

    summary_src = fix or observation
    summary = summary_src[:240].strip()
    primary_mat = materials[0]
    provenance = UnitProvenance(
        source_type=primary_mat.kind,
        source_locator=primary_mat.source_locator,
        evidence_refs=primary_mat.evidence_refs,
        source_digest=primary_mat.source_digest,
        experiment_status="supported" if quick.ablation_receipt else None,
        ablation_receipt=freeze_mapping(quick.ablation_receipt) if quick.ablation_receipt is not None else None,
    )
    proposal = DistillProposal(
        unit_id=unit_id,
        node_path=node_path,
        tier=tier,
        category=category,
        evidence_strength=evidence_strength,
        title=title,
        summary=summary,
        conditions=freeze_mapping(conditions),
        triggers=UnitTriggers(error_signatures=error_sigs, keywords=keywords),
        inherits_from=inherits_from,
        provenance=provenance,
        body=body,
        action=action,
        id_policy="explicit" if quick.update_ref else ("force_new" if quick.force_new else "from_title"),
        expected_revision=existing_u.revision if existing_u is not None else None,
    )
    return tuple(materials), proposal


def _quick_input_from_mapping(
    payload: Mapping[str, Any],
    *,
    default_workspace_root: Path | None = None,
) -> tuple[Path, QuickDistillInput]:
    title = str(payload.get("title", "")).strip()
    observation = str(payload.get("observation", "")).strip()
    if not title or not observation:
        raise ValueError("Distill candidate/v2 payload requires non-empty 'title' and 'observation'")

    ws_raw = payload.get("workspace_root")
    if isinstance(ws_raw, str) and ws_raw.strip():
        ws = Path(ws_raw).expanduser()
    elif default_workspace_root is not None:
        ws = default_workspace_root
    else:
        ws = Path.cwd()

    tier_raw = str(payload.get("tier", "auto")).strip() or "auto"
    if tier_raw not in ("auto", "L1", "L2", "L3", "L4"):
        raise ValueError(f"Invalid tier in distill payload: {tier_raw!r}")

    conds_raw = payload.get("conditions")
    conds = freeze_mapping(conds_raw) if isinstance(conds_raw, Mapping) else freeze_mapping({})

    fp = payload.get("fingerprint") if isinstance(payload.get("fingerprint"), Mapping) else {}
    ablation = payload.get("ablation_receipt")
    ev_paths = tuple(str(x).strip() for x in (payload.get("evidence_paths") or ()) if str(x).strip())
    ev_refs = tuple(str(x).strip() for x in (payload.get("evidence_refs") or ()) if str(x).strip())
    err_codes = tuple(str(x).strip() for x in (payload.get("error_codes") or ()) if str(x).strip())

    force_new = payload.get("force_new", False)
    if not isinstance(force_new, bool):
        raise ValueError("force_new must be a boolean")
    quick = QuickDistillInput(
        title=title,
        observation=observation,
        root_cause=str(payload.get("root_cause", "")).strip(),
        fix=str(payload.get("fix", "")).strip(),
        domain=str(payload["domain"]).strip() if payload.get("domain") else None,
        tier=cast(Literal["auto", "L1", "L2", "L3", "L4"], tier_raw),
        evidence_paths=ev_paths,
        conditions=conds,
        error_codes=err_codes,
        workspace_root=str(ws),
        update_ref=str(payload["update_ref"]).strip() if payload.get("update_ref") else None,
        force_new=force_new,
        ablation_receipt=freeze_mapping(ablation) if isinstance(ablation, Mapping) else None,
        exp_id=str(payload["exp_id"]).strip() if payload.get("exp_id") else None,
        campaign_id=str(payload["campaign_id"]).strip() if payload.get("campaign_id") else None,
        evidence_refs=ev_refs,
        source_digest=str(fp["source_digest"]).strip() if fp.get("source_digest") else None,
        git_head=str(fp["git_head"]).strip() if fp.get("git_head") else None,
        config_key=str(fp["config_key"]).strip() if fp.get("config_key") else None,
    )
    return ws, quick


def parse_distill_payload(
    payload: Mapping[str, Any],
    *,
    default_workspace_root: Path | None = None,
    existing_units: Mapping[str, GradedUnit | IndexedUnit] | None = None,
) -> tuple[str, Path, tuple[DistillMaterial, ...], DistillProposal | None]:
    """Parse a distill payload selected by its explicit schema."""
    schema = payload.get("schema")
    if schema not in (_DISTILL_INPUT_V1_SCHEMA, DISTILL_INPUT_V2_SCHEMA, DISTILL_CANDIDATE_SCHEMA):
        raise ValueError(f"Unsupported distill schema: {schema!r}")
    if schema == _DISTILL_INPUT_V1_SCHEMA:
        conflicting_fields = {"title", "observation", "verdict", "force_new", "update_ref"}
    else:
        conflicting_fields = {"materials", "proposal", "task_state"}
        if schema == DISTILL_INPUT_V2_SCHEMA:
            conflicting_fields.add("verdict")
    conflicts = conflicting_fields.intersection(payload)
    if conflicts:
        raise ValueError(f"Conflicting fields for distill schema {schema!r}: {', '.join(sorted(conflicts))}")
    if schema == DISTILL_CANDIDATE_SCHEMA:
        verdict = payload.get("verdict")
        if not isinstance(verdict, str) or verdict.strip().lower() not in ("supported", "verified"):
            raise ValueError(f"Distill candidate requires a supported or verified verdict, got {verdict!r}")

    if schema in (DISTILL_CANDIDATE_SCHEMA, DISTILL_INPUT_V2_SCHEMA):
        ws, quick = _quick_input_from_mapping(payload, default_workspace_root=default_workspace_root)
        quick_materials, quick_proposal = scaffold_distill_proposal(
            quick, existing_units=existing_units,
            conditions_override=quick.conditions if "conditions" in payload else None,
        )
        return "completed", ws, quick_materials, quick_proposal

    task_state = str(payload.get("task_state", "")).strip()
    ws_raw = payload.get("workspace_root")
    if not isinstance(ws_raw, str) or not ws_raw.strip():
        raise ValueError("Distill payload requires a non-empty 'workspace_root' string")
    workspace_root = Path(ws_raw).expanduser()

    raw_materials = payload.get("materials")
    if not isinstance(raw_materials, list) or not raw_materials:
        raise ValueError("Distill payload requires a non-empty 'materials' list")
    materials: list[DistillMaterial] = []
    for idx, item in enumerate(raw_materials):
        if not isinstance(item, Mapping):
            raise ValueError(f"materials[{idx}] must be an object")
        kind = str(item.get("kind", "")).strip()
        outcome = str(item.get("outcome", "")).strip()
        locator = str(item.get("source_locator", "")).strip()
        content = str(item.get("content", ""))
        if kind not in _VALID_MATERIAL_KINDS:
            raise ValueError(f"materials[{idx}].kind invalid: {kind!r}")
        if outcome not in _VALID_MATERIAL_OUTCOMES:
            raise ValueError(f"materials[{idx}].outcome invalid: {outcome!r}")
        if not locator:
            raise ValueError(f"materials[{idx}].source_locator must be non-empty")
        ev_refs = tuple(str(x).strip() for x in (item.get("evidence_refs") or ()) if str(x).strip())
        src_digest = str(item["source_digest"]).strip() if item.get("source_digest") else None
        reps_raw = item.get("repetitions", 1)
        reps = int(reps_raw) if isinstance(reps_raw, int) and not isinstance(reps_raw, bool) else 1
        materials.append(
            DistillMaterial(
                kind=cast(DistillMaterialKind, kind),
                outcome=cast(DistillMaterialOutcome, outcome),
                source_locator=locator,
                content=content,
                evidence_refs=ev_refs,
                source_digest=src_digest,
                repetitions=max(1, reps),
            )
        )

    raw_prop = payload.get("proposal")
    proposal: DistillProposal | None = None
    if raw_prop is not None:
        if not isinstance(raw_prop, Mapping):
            raise ValueError("Distill payload 'proposal' must be an object")
        proposal = _parse_proposal_dict(raw_prop)
    return task_state, workspace_root, tuple(materials), proposal


def _parse_proposal_dict(raw: Mapping[str, Any]) -> DistillProposal:
    raw_triggers = raw.get("triggers")
    triggers = UnitTriggers()
    if isinstance(raw_triggers, Mapping):
        triggers = UnitTriggers(
            error_signatures=tuple(
                str(s).strip() for s in (raw_triggers.get("error_signatures") or ()) if str(s).strip()
            ),
            keywords=tuple(
                str(s).strip() for s in (raw_triggers.get("keywords") or ()) if str(s).strip()
            ),
        )
    raw_prov = raw.get("provenance")
    if not isinstance(raw_prov, Mapping):
        raise ValueError("proposal.provenance must be an object")
    ablation = raw_prov.get("ablation_receipt")
    provenance = UnitProvenance(
        source_type=str(raw_prov.get("source_type", "")).strip(),
        source_locator=str(raw_prov.get("source_locator", "")).strip(),
        evidence_refs=tuple(
            str(s).strip() for s in (raw_prov.get("evidence_refs") or ()) if str(s).strip()
        ),
        source_digest=str(raw_prov["source_digest"]).strip() if raw_prov.get("source_digest") else None,
        experiment_status=(
            str(raw_prov["experiment_status"]).strip() if raw_prov.get("experiment_status") else None
        ),
        ablation_receipt=freeze_mapping(ablation) if isinstance(ablation, Mapping) else None,
        supersedes=tuple(
            str(s).strip() for s in (raw_prov.get("supersedes") or ()) if str(s).strip()
        ),
    )
    conds_raw = raw.get("conditions")
    conditions = freeze_mapping(conds_raw) if isinstance(conds_raw, Mapping) else freeze_mapping({})
    action_raw = str(raw.get("action", "create")).strip()
    if action_raw not in ("create", "update", "deprecate"):
        raise ValueError(f"proposal.action invalid: {action_raw!r}")
    status_raw = str(raw.get("status", "deprecated" if action_raw == "deprecate" else "active")).strip()
    if status_raw not in ("active", "deprecated"):
        raise ValueError(f"proposal.status invalid: {status_raw!r}")
    return DistillProposal(
        unit_id=str(raw.get("unit_id", "")).strip(),
        node_path=str(raw.get("node_path", "")).strip(),
        tier=cast(UnitTier, str(raw.get("tier", "")).strip()),
        category=cast(UnitCategory, str(raw.get("category", "")).strip()),
        evidence_strength=cast(EvidenceStrength, str(raw.get("evidence_strength", "")).strip()),
        title=str(raw.get("title", "")).strip(),
        summary=str(raw.get("summary", "")).strip(),
        conditions=conditions,
        triggers=triggers,
        inherits_from=tuple(
            str(s).strip() for s in (raw.get("inherits_from") or ()) if str(s).strip()
        ),
        provenance=provenance,
        body=str(raw.get("body", "")),
        status=cast(UnitStatus, status_raw),
        replaced_by=tuple(
            str(s).strip() for s in (raw.get("replaced_by") or ()) if str(s).strip()
        ),
        affected_components=tuple(
            str(s).strip() for s in (raw.get("affected_components") or ()) if str(s).strip()
        ),
        action=cast(Literal["create", "update", "deprecate"], action_raw),
    )


def compute_scope_digest(node_path: str, conditions: Mapping[str, Any]) -> str:
    """Compute a deterministic scope digest over node_path and normalized conditions."""
    payload = canonical_json({"node_path": node_path, "conditions": dict(conditions)}).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def compact_unit_body(
    body: str,
    *,
    soft_bytes: int = SOFT_BODY_BYTES,
    hard_bytes: int = HARD_BODY_BYTES,
) -> str:
    """Deterministically normalize whitespace and compact body to 4K soft / 8K hard ceiling."""
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    normalized = "\n".join(collapsed).strip() + "\n"

    if len(normalized.encode("utf-8")) > soft_bytes:
        trimmed_lines: list[str] = []
        for line in normalized.splitlines():
            if line.startswith("|") and line.endswith("|"):
                cells = [c.strip()[:120] for c in line.strip("|").split("|")]
                trimmed_lines.append("| " + " | ".join(cells) + " |")
            else:
                trimmed_lines.append(re.sub(r"[ \t]{2,}", " ", line))
        normalized = "\n".join(trimmed_lines).strip() + "\n"

    encoded = normalized.encode("utf-8")
    if len(encoded) > hard_bytes:
        budget = max(64, hard_bytes - 64)
        truncated = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
        last_nl = truncated.rfind("\n")
        if last_nl > len(truncated) // 2:
            truncated = truncated[:last_nl].rstrip()
        normalized = truncated + "\n\n[compacted_to_8k_limit]\n"
    return normalized


def _ablation_reproduced(receipt: Mapping[str, Any], scope: Mapping[str, Any]) -> bool:
    if (
        receipt.get("schema_version") != "mindie-bench-ablation/1"
        or receipt.get("status") != "passed"
        or receipt.get("final_combination_verified") is not True
    ):
        return False
    final = receipt.get("final_combination")
    runs = receipt.get("runs")
    if not isinstance(final, Mapping) or not isinstance(runs, (list, tuple)):
        return False
    if not all(final.get(key) is True for key in ("correctness_verified", "performance_verified")):
        return False
    speedup = final.get("final_speedup_p50")
    if not isinstance(speedup, (int, float)) or isinstance(speedup, bool) or not math.isfinite(speedup) or speedup <= 1:
        return False
    by_id: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        if not isinstance(run, Mapping) or not isinstance(run.get("run_id"), str):
            return False
        run_id = run["run_id"]
        if not run_id or run_id in by_id:
            return False
        by_id[run_id] = run
    run_ids = (
        receipt.get("baseline_run_id"),
        receipt.get("full_candidate_run_id"),
        final.get("verification_run_id"),
    )
    if not all(isinstance(run_id, str) and run_id in by_id for run_id in run_ids):
        return False
    baseline, full, repeated = (by_id[run_id] for run_id in run_ids)
    task = receipt.get("task_id")
    if not isinstance(task, str) or not task.strip():
        return False
    digests: set[str] = set()
    captures: set[str] = set()
    medians = []
    for run in (baseline, full, repeated):
        if run.get("correctness_status") != "passed" or run.get("run_status") != "passed":
            return False
        if run.get("measurement_valid") is not True:
            return False
        conditions = run.get("conditions")
        samples = run.get("samples_ms")
        refs = run.get("evidence_refs")
        if not isinstance(conditions, Mapping) or conditions.get("task_id") != task:
            return False
        if not re.fullmatch(r"[0-9a-f]{64}", str(conditions.get("oracle_manifest_sha256", ""))):
            return False
        if match_conditions(scope, conditions).state != "matched":
            return False
        if not isinstance(samples, (list, tuple)) or not samples:
            return False
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples):
            return False
        if not isinstance(refs, (list, tuple)) or not refs or not all(isinstance(ref, str) for ref in refs):
            return False
        capture_refs = [ref for ref in refs if ref.endswith("/samples.json")]
        if len(capture_refs) != 1:
            return False
        captures.add(capture_refs[0])
        canonical_samples = canonical_json(sorted(float(x) for x in samples))
        digests.add(hashlib.sha256(canonical_samples.encode("utf-8")).hexdigest())
        medians.append(median(samples))
    base_ms, full_ms, repeated_ms = medians
    return (
        len(digests) == len(captures) == 3
        and baseline["conditions"] == full["conditions"] == repeated["conditions"]
        and full.get("active_factors") == repeated.get("active_factors") == final.get("retained_factors")
        and bool(final.get("retained_factors"))
        and not baseline.get("active_factors")
        and full_ms < base_ms
        and repeated_ms < base_ms
        and math.isclose(base_ms / repeated_ms, speedup, rel_tol=1e-6)
    )


def _verify_ablation_source(
    proposal: DistillProposal, *, workspace: Path, feeds: Path | None
) -> bool:
    receipt = proposal.provenance.ablation_receipt
    if receipt is None or not _ablation_reproduced(receipt, proposal.conditions):
        return False
    source_digest = proposal.provenance.source_digest
    if source_digest is None or not re.fullmatch(r"sha256:[0-9a-f]{64}", source_digest):
        return False
    for ref in proposal.provenance.evidence_refs:
        for root in (workspace, feeds):
            if root is None:
                continue
            path = resolve_linked_evidence(ref, proposal.node_path, root=root)
            if path is None:
                continue
            file = safe_read_bounded(
                path, root=root, max_bytes=MAX_DISTILL_INPUT_BYTES, compute_sha256=True
            )
            if file.truncated or source_digest != f"sha256:{file.sha256}":
                return False
            return canonical_json(json.loads(file.data)) == canonical_json(receipt)
    return False


def value_gate(
    proposal: DistillProposal,
    materials: Sequence[DistillMaterial],
    *,
    store: KbStateStore | None = None,
    deadline: Deadline | None = None,
    reproduced: bool = False,
) -> tuple[bool, str]:
    """Deterministic quality and anti-duplication gate prior to projection and write."""
    if not materials:
        return False, "empty_materials"
    if proposal.tier not in TIER_ALLOWED_CATEGORIES:
        return False, f"invalid_tier:{proposal.tier}"
    if proposal.category not in TIER_ALLOWED_CATEGORIES[proposal.tier]:
        return False, f"invalid_category:{proposal.category}_for_{proposal.tier}"
    if proposal.tier == "L1" and proposal.evidence_strength not in L1_ALLOWED_STRENGTHS:
        return False, f"l1_forbids_evidence_strength:{proposal.evidence_strength}"
    if proposal.evidence_strength == "reproduced_empirical" and not reproduced:
        return False, "reproduced_empirical_requires_independent_verified_captures"
    if not proposal.title.strip() or not proposal.summary.strip() or not proposal.body.strip():
        return False, "missing_title_summary_or_body"

    has_verified = any(m.outcome == "verified" for m in materials)
    max_reps = max(m.repetitions for m in materials)
    if (
        not has_verified
        and max_reps < 2
        and proposal.evidence_strength in ("single_observation", "hypothesis")
        and proposal.tier in ("L1", "L2", "L3")
    ):
        return False, "trivial_unreproduced_observation"

    if len(proposal.body.strip()) < 20:
        return False, "body_too_short"

    if store is not None and store.db_path.exists():
        scope_digest = compute_scope_digest(proposal.node_path, proposal.conditions)
        recent_rejected = store.query_rejected(scope_digest, limit=5, deadline=deadline)
        norm_summary = proposal.summary.strip().lower()
        for entry in recent_rejected:
            if entry.summary.strip().lower() == norm_summary:
                return False, "matches_rejected_history"
    return True, "ok"


def _decompose_git_locator(locator: str) -> dict[str, Any] | None:
    match = _GIT_LOCATOR_RE.match(locator.strip())
    if match is None:
        return None
    return {
        "repository": match.group("repo"),
        "revision": match.group("rev"),
        "path_segments": [seg for seg in match.group("path").split("/") if seg],
    }


def redact_proposal_local(proposal: DistillProposal) -> tuple[DistillProposal, int, bool]:
    """Run Track-1 zero-network local redaction while preserving valid repo@sha:path locators."""
    total_hits = 0
    blocked = False

    def count_finding(_finding: object) -> None:
        nonlocal total_hits
        total_hits += 1

    def scan_text(value: str) -> str:
        return cast(str, redact_json_value(value, on_finding=count_finding))

    def scan_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
        nonlocal blocked
        structured = redact_evidence_hostnames(value, on_finding=count_finding)
        cleaned = cast(dict[str, Any], redact_json_value(structured, on_finding=count_finding))
        pending: list[object] = [value]
        while pending and not blocked:
            item = pending.pop()
            if isinstance(item, Mapping):
                blocked = has_redaction_findings(tuple(str(key) for key in item))
                pending.extend(item.values())
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return freeze_mapping(cleaned)

    title = scan_text(proposal.title)
    summary = scan_text(proposal.summary)
    body = scan_text(proposal.body)
    conds = scan_mapping(proposal.conditions)
    err_sigs = tuple(scan_text(sig) for sig in proposal.triggers.error_signatures)
    kws = tuple(scan_text(kw) for kw in proposal.triggers.keywords)

    def scan_locator(raw_loc: str) -> str:
        decomposed = _decompose_git_locator(raw_loc)
        if decomposed is not None:
            hits_before = total_hits
            scan_text(canonical_json(decomposed))
            if hits_before == total_hits:
                return raw_loc
        return scan_text(raw_loc)

    red_locator = scan_locator(proposal.provenance.source_locator)
    red_ev_refs = tuple(scan_locator(ref) for ref in proposal.provenance.evidence_refs)
    ablation = proposal.provenance.ablation_receipt
    red_ablation = scan_mapping(ablation) if ablation is not None else None

    redacted = DistillProposal(
        unit_id=proposal.unit_id,
        node_path=proposal.node_path,
        tier=proposal.tier,
        category=proposal.category,
        evidence_strength=proposal.evidence_strength,
        title=title,
        summary=summary,
        conditions=conds,
        triggers=UnitTriggers(error_signatures=err_sigs, keywords=kws),
        inherits_from=proposal.inherits_from,
        provenance=UnitProvenance(
            source_type=proposal.provenance.source_type,
            source_locator=red_locator,
            evidence_refs=red_ev_refs,
            source_digest=proposal.provenance.source_digest,
            experiment_status=proposal.provenance.experiment_status,
            ablation_receipt=red_ablation,
            supersedes=proposal.provenance.supersedes,
        ),
        body=body,
        status=proposal.status,
        replaced_by=proposal.replaced_by,
        affected_components=proposal.affected_components,
        action=proposal.action,
        id_policy=proposal.id_policy,
        expected_revision=proposal.expected_revision,
    )
    return redacted, total_hits, blocked


def validate_proposal_projection(
    proposal: DistillProposal,
    materials: Sequence[DistillMaterial],
    existing_units: Mapping[str, GradedUnit],
    *,
    origin_tier: OriginTier = "local-only",
) -> tuple[GradedUnit, bool]:
    """Zero-trust full-tree in-memory projection check (anti-fabrication, schema, 180B, DAG).

    Returns (validated_unit, is_noop).
    """
    validate_unit_id(proposal.unit_id)
    validate_node_path(proposal.node_path)
    rel_path = validate_unit_path_budget(proposal.node_path, proposal.unit_id)
    if is_common_node_path(proposal.node_path) and proposal.tier != "L1":
        raise UnitValidationError(f"_common/ only permits L1 units, got {proposal.tier}")

    # Anti-fabrication provenance grounding against observed materials
    allowed_locators = {m.source_locator for m in materials}
    allowed_digests = {m.source_digest for m in materials if m.source_digest}
    allowed_ev_refs = set(allowed_locators)
    for m in materials:
        allowed_ev_refs.update(m.evidence_refs)

    if proposal.provenance.source_locator not in allowed_locators:
        raise UnitValidationError(
            f"Fabricated provenance.source_locator not grounded in materials: "
            f"{proposal.provenance.source_locator!r}"
        )
    if (
        proposal.provenance.source_digest is not None
        and proposal.provenance.source_digest not in allowed_digests
    ):
        raise UnitValidationError(
            f"Fabricated provenance.source_digest not grounded in materials: "
            f"{proposal.provenance.source_digest!r}"
        )
    for ref in proposal.provenance.evidence_refs:
        if ref not in allowed_ev_refs:
            raise UnitValidationError(
                f"Fabricated provenance.evidence_ref not grounded in materials: {ref!r}"
            )

    existing = existing_units.get(proposal.unit_id)
    tentative_rev = existing.revision if existing is not None else 1

    draft = GradedUnit(
        identity=UnitIdentity(
            unit_id=proposal.unit_id, revision=tentative_rev, node_path=proposal.node_path
        ),
        tier=proposal.tier,
        category=proposal.category,
        evidence_strength=proposal.evidence_strength,
        status=proposal.status,
        title=proposal.title,
        summary=proposal.summary,
        conditions=proposal.conditions,
        triggers=proposal.triggers,
        inherits_from=proposal.inherits_from,
        replaced_by=proposal.replaced_by,
        provenance=proposal.provenance,
        body=proposal.body.strip() + "\n",
        semantic_digest="",
        body_token_estimate=estimate_text_tokens(proposal.body),
        source_layer="local",
        origin_tier=origin_tier,
        relative_path=rel_path,
    )
    rendered = render_unit_markdown(draft)
    parsed = parse_unit_text(
        rendered,
        node_path=proposal.node_path,
        source_layer="local",
        origin_tier=origin_tier,
        relative_path=rel_path,
        reject_crlf=True,
        strict_ablation_receipt=True,
    )

    if existing is not None:
        if (
            parsed.semantic_digest == existing.semantic_digest
            and proposal.node_path == existing.node_path
            and proposal.action != "deprecate"
        ):
            return parsed, True
        next_rev = existing.revision + 1
        draft = GradedUnit(
            identity=UnitIdentity(
                unit_id=proposal.unit_id, revision=next_rev, node_path=proposal.node_path
            ),
            tier=parsed.tier,
            category=parsed.category,
            evidence_strength=parsed.evidence_strength,
            status=parsed.status,
            title=parsed.title,
            summary=parsed.summary,
            conditions=parsed.conditions,
            triggers=parsed.triggers,
            inherits_from=parsed.inherits_from,
            replaced_by=parsed.replaced_by,
            provenance=parsed.provenance,
            body=parsed.body,
            semantic_digest=parsed.semantic_digest,
            body_token_estimate=parsed.body_token_estimate,
            source_layer="local",
            origin_tier=origin_tier,
            relative_path=rel_path,
        )
        rendered = render_unit_markdown(draft)
        parsed = parse_unit_text(
            rendered,
            node_path=proposal.node_path,
            source_layer="local",
            origin_tier=origin_tier,
            relative_path=rel_path,
            reject_crlf=True,
        )

    projected = dict(existing_units)
    projected[parsed.unit_id] = parsed
    validate_and_compute_closures(projected, strict_replaced_by=True)
    return parsed, False


def _invoke_explicit_model(
    *,
    materials: Sequence[DistillMaterial],
    existing_units: Mapping[str, GradedUnit],
    model_cmd: Sequence[str],
    store: KbStateStore,
    deadline: Deadline,
) -> tuple[DistillProposal | None, str]:
    """Explicit LLM distillation guarded by KbStateStore summary_ledger (never replays unknown)."""
    related_chunks: list[str] = []
    used = 0
    for uid in sorted(existing_units):
        u = existing_units[uid]
        chunk = f"{u.ref}: {u.title}\n"
        c_bytes = len(chunk.encode("utf-8"))
        if used + c_bytes > RELATED_BODY_BUDGET_BYTES:
            break
        related_chunks.append(chunk)
        used += c_bytes

    prompt_payload = canonical_json(
        {
            "materials": [
                {
                    "kind": m.kind,
                    "outcome": m.outcome,
                    "source_locator": m.source_locator,
                    "content": m.content[:4096],
                    "evidence_refs": list(m.evidence_refs),
                    "source_digest": m.source_digest,
                }
                for m in materials
            ],
            "related_context": "".join(related_chunks),
        }
    ).encode("utf-8")
    req_digest = hashlib.sha256(prompt_payload).hexdigest()

    claimed, cur_state = store.claim_summary_call(
        req_digest, model_id=" ".join(model_cmd[:2]), deadline=deadline
    )
    if not claimed:
        return None, f"summary_ledger_replay_blocked:{cur_state}"

    store.update_summary_call(req_digest, state="invoking", deadline=deadline)
    inner_deadline = deadline.sub_deadline(
        max(1.0, deadline.remaining_s() - max(deadline.cleanup_grace_s, 5.0))
    )
    outcome = run_owned(
        ProcessSpec(
            argv=tuple(model_cmd),
            deadline=inner_deadline,
            stdin_bytes=prompt_payload,
            max_capture_bytes=2 * 1024 * 1024,
        )
    )
    if outcome.timed_out or outcome.cancelled:
        store.update_summary_call(
            req_digest, state="outcome_unknown", error_code="model_timeout", deadline=deadline
        )
        return None, "model_outcome_unknown"
    if outcome.outcome is not OutcomeState.SUCCEEDED:
        store.update_summary_call(
            req_digest,
            state="failed",
            error_code=f"exit_{outcome.exit_code}",
            deadline=deadline,
        )
        return None, f"model_failed:exit_{outcome.exit_code}"

    try:
        raw_out = json.loads(outcome.stdout.decode("utf-8"))
        prop = _parse_proposal_dict(raw_out if isinstance(raw_out, Mapping) else {})
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        store.update_summary_call(
            req_digest, state="failed", error_code="invalid_model_output", deadline=deadline
        )
        return None, f"invalid_model_output:{exc}"

    out_sha = hashlib.sha256(outcome.stdout).hexdigest()
    store.update_summary_call(req_digest, state="completed", output_sha256=out_sha, deadline=deadline)
    return prop, "ok"


def _write_local_registry_entry(
    local_root: Path,
    *,
    unit: GradedUnit,
    origin_tier: OriginTier,
) -> None:
    registry_path = local_root / "local-registry.json"
    entries = read_local_registry_entries(local_root)

    prev = entries.get(unit.unit_id, {})
    final_origin: OriginTier = (
        "local-only" if prev.get("origin_tier") == "local-only" else origin_tier
    )
    entries[unit.unit_id] = {
        "origin_tier": final_origin,
        "node_path": unit.node_path,
        "relative_path": unit.relative_path,
        "revision": unit.revision,
        "semantic_digest": unit.semantic_digest,
        "ready_for_publication": False,
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload = {"schema": LOCAL_REGISTRY_SCHEMA_VERSION, "units": dict(sorted(entries.items()))}
    atomic_write_text(
        registry_path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def _remove_relocated_local_unit(local_root: Path, unit_id: str, keep_relpath: str) -> None:
    nodes_dir = local_root / "nodes"
    if not nodes_dir.is_dir():
        return
    target_name = f"{unit_id}.md"
    for cand in nodes_dir.rglob(target_name):
        if cand.is_symlink() or not cand.is_file():
            continue
        rel = cand.relative_to(local_root).as_posix()
        if rel != keep_relpath:
            cand.unlink()


def _distill_inventory(
    feeds_root: Path | None, local_root: Path
) -> tuple[dict[str, OriginTier], dict[str, GradedUnit]]:
    feed_units = scan_nodes_tree(feeds_root, source_layer="feed") if feeds_root else {}
    local_registry = read_local_registry(local_root)
    local_units = (
        scan_nodes_tree(
            local_root,
            source_layer="local",
            origin_lookup=lambda uid: local_registry.get(uid, "local-only"),
        )
        if local_root.is_dir()
        else {}
    )
    return local_registry, merge_layer_units(feed_units, local_units)


def run_distill(
    *,
    task_state: str,
    workspace_root: Path | str,
    materials: Sequence[DistillMaterial],
    proposal: DistillProposal | None = None,
    model_mode: DistillModelMode = "off",
    model_cmd: Sequence[str] | None = None,
    kb_root: Path | None = None,
    config_home: Path | None = None,
    dry_run: bool = False,
    deadline: Deadline | None = None,
) -> DistillReceipt:
    """Execute the 9-step deterministic active milestone C6 distillation pipeline."""
    started = time.perf_counter()
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)

    def _elapsed() -> float:
        return round((time.perf_counter() - started) * 1000.0, 3)

    # Step 1: Active milestone gate
    if task_state not in _VALID_TASK_STATES:
        return DistillReceipt(
            ok=False,
            action="rejected",
            origin_tier="local-only",
            model_calls=0,
            reason=f"invalid_task_state:{task_state}",
            elapsed_ms=_elapsed(),
        )

    # Step 2: Live consent gate
    consent = allows_capture(workspace_root, config_home=config_home)
    if not consent.allowed:
        return DistillReceipt(
            ok=False,
            action="rejected",
            origin_tier="local-only",
            model_calls=0,
            reason=f"consent_denied:{consent.reason}",
            elapsed_ms=_elapsed(),
        )

    resolved_kb = kb_root if kb_root is not None else resolve_kb_root()
    local_root = resolved_kb / "local"
    db_path = resolved_kb / "kb-state.sqlite3"
    store = KbStateStore(db_path)

    feeds_root, _, _ = resolve_active_feeds_root(resolved_kb)
    # Step 3: Proposal-first or explicit LLM invocation
    model_calls = 0
    active_proposal = proposal
    if active_proposal is None:
        if dry_run or model_mode != "explicit" or not model_cmd:
            return DistillReceipt(
                ok=False,
                action="rejected",
                origin_tier=consent.origin_tier,
                model_calls=0,
                reason="proposal_required_for_dry_run" if dry_run else "proposal_required_when_model_mode_off",
                elapsed_ms=_elapsed(),
            )
        _, model_units = _distill_inventory(feeds_root, local_root)
        active_proposal, model_reason = _invoke_explicit_model(
            materials=materials,
            existing_units=model_units,
            model_cmd=model_cmd,
            store=store,
            deadline=budget,
        )
        model_calls = 1
        if active_proposal is None:
            return DistillReceipt(
                ok=False,
                action="rejected",
                origin_tier=consent.origin_tier,
                model_calls=model_calls,
                reason=model_reason,
                elapsed_ms=_elapsed(),
            )

    # Step 4: Value gate + deterministic body compaction
    compacted = replace(active_proposal, body=compact_unit_body(active_proposal.body))
    reproduced = _verify_ablation_source(compacted, workspace=Path(workspace_root), feeds=feeds_root)
    if reproduced and compacted.provenance.experiment_status == "supported":
        compacted = replace(
            compacted,
            evidence_strength="reproduced_empirical",
            provenance=replace(compacted.provenance, experiment_status="ablation_verified"),
        )
    gate_ok, gate_reason = value_gate(
        compacted, materials, store=store, deadline=budget, reproduced=reproduced
    )
    if gate_ok and compacted.provenance.ablation_receipt is not None and not reproduced:
        gate_ok, gate_reason = False, "ablation_requires_verified_hash_linked_evidence"
    if not gate_ok:
        return DistillReceipt(
            ok=False,
            action="rejected",
            origin_tier=consent.origin_tier,
            model_calls=model_calls,
            reason=f"value_gate_rejected:{gate_reason}",
            elapsed_ms=_elapsed(),
        )

    # Step 6 (before projection write): Track 1 zero-network local redaction
    redacted_proposal, redaction_hits, red_blocked = redact_proposal_local(compacted)
    if red_blocked:
        return DistillReceipt(
            ok=False,
            action="rejected",
            origin_tier=consent.origin_tier,
            model_calls=model_calls,
            redaction_hits=redaction_hits,
            reason="redaction_blocked",
            elapsed_ms=_elapsed(),
        )

    # FileLock creates its parent. Reject unusable evidence before taking it and
    # resolve identities from the latest disk state under the same lock as publication.
    guard = nullcontext() if dry_run else FileLock(resolved_kb / "distill.lock", deadline=budget)
    with guard:
        local_registry, existing_units = _distill_inventory(feeds_root, local_root)
        if redacted_proposal.id_policy == "force_new":
            uid = _unused_unit_id(redacted_proposal, existing_units)
            redacted_proposal = replace(redacted_proposal, unit_id=uid)
        if redacted_proposal.expected_revision is not None:
            current = existing_units.get(redacted_proposal.unit_id)
            if current is None or current.revision != redacted_proposal.expected_revision:
                return DistillReceipt(
                    ok=False,
                    action="rejected",
                    origin_tier=consent.origin_tier,
                    model_calls=model_calls,
                    redaction_hits=redaction_hits,
                    reason="Stale --update ref. Read the current revision before retrying.",
                    elapsed_ms=_elapsed(),
                )

        # Step 7: Sticky irreversible origin_tier
        effective_origin: OriginTier = consent.origin_tier
        if local_registry.get(redacted_proposal.unit_id) == "local-only" or (
            db_path.exists()
            and store.get_unit_origin(redacted_proposal.unit_id, deadline=budget) == "local-only"
        ):
            effective_origin = "local-only"
        for sup_id in redacted_proposal.provenance.supersedes:
            if local_registry.get(sup_id) == "local-only" or (
                db_path.exists() and store.get_unit_origin(sup_id, deadline=budget) == "local-only"
            ):
                effective_origin = "local-only"

        # Step 5: Zero-trust full-tree projection validation
        try:
            validated_unit, is_noop = validate_proposal_projection(
                redacted_proposal,
                materials,
                existing_units,
                origin_tier=effective_origin,
            )
        except (UnitValidationError, DependencyGraphError, ValueError) as exc:
            return DistillReceipt(
                ok=False,
                action="rejected",
                origin_tier=effective_origin,
                model_calls=model_calls,
                redaction_hits=redaction_hits,
                reason=f"projection_failed:{exc}",
                elapsed_ms=_elapsed(),
            )

        if not is_noop and redacted_proposal.id_policy == "from_title" and validated_unit.unit_id in existing_units:
            previous = existing_units[validated_unit.unit_id]
            return DistillReceipt(
                ok=False,
                action="duplicate_detected",
                origin_tier=effective_origin,
                model_calls=model_calls,
                redaction_hits=redaction_hits,
                reason=f"Generated ID already belongs to {previous.ref}",
                elapsed_ms=_elapsed(),
            )
        if dry_run or is_noop:
            return DistillReceipt(
                ok=True,
                action="dry_run" if dry_run else "noop",
                origin_tier=effective_origin,
                model_calls=model_calls,
                planned_refs=(validated_unit.ref,) if dry_run and not is_noop else (),
                redaction_hits=redaction_hits,
                reason="unchanged_semantic_digest" if is_noop else "dry_run_validated",
                elapsed_ms=_elapsed(),
            )

        # Step 8: Atomic disk writes inside local/ + dual-write sticky origin_tier
        rel_path = canonical_unit_relpath(validated_unit.node_path, validated_unit.unit_id)
        target_md = local_root / rel_path
        rendered_md = render_unit_markdown(validated_unit)
        atomic_write_text(target_md, rendered_md)
        _remove_relocated_local_unit(local_root, validated_unit.unit_id, rel_path)
        _write_local_registry_entry(local_root, unit=validated_unit, origin_tier=effective_origin)
        effective_origin = store.record_unit_origin(
            validated_unit.unit_id, effective_origin, sticky=True, deadline=budget
        )

        # Step 9: Atomic mindie-graded-index/3 snapshot rebuild & swap
        avoid_pool = list_recent_rejected_readonly(db_path, limit=200, deadline=budget)
        snap = build_snapshot(
            kb_root=resolved_kb,
            feeds_root=feeds_root,
            local_root=local_root,
            conditional_avoid_pool=avoid_pool,
        )
        write_snapshot(snap, resolved_kb / "snapshots")

        return DistillReceipt(
            ok=True,
            action="written",
            origin_tier=effective_origin,
            model_calls=model_calls,
            written_refs=(validated_unit.ref,),
            snapshot_digest=snap.snapshot_digest,
            redaction_hits=redaction_hits,
            reason="distilled",
            elapsed_ms=_elapsed(),
        )
