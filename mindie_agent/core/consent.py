# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""mindie-consent/1 privacy.json three-state store and evaluator.

[Role] Authoritative persistence and policy gating for privacy.json.
[Invariants] Imports only outcome/platform/locks/io; corrupt JSON -> UNAVAILABLE without mutating files/queues.
[Timeouts & Locks] write_consent holds privacy.lock bounded by Deadline; choice_revision monotonic.
[Side-Effect Policy] read_consent and evaluate_consent are strictly read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_text, read_text_utf8_sig
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline, PreconditionError
from mindie_agent.core.platform import resolve_config_home, strip_extended_path_prefix

__all__ = ["SHARING_SCOPE_REQUIRED", "ConsentTier", "ConsentState", "ConsentRecord", "ConsentDecision", "read_consent", "write_consent", "evaluate_consent"]
SHARING_SCOPE_REQUIRED = "SHARING_SCOPE_REQUIRED"
_SCHEMA: Literal["mindie-consent/1"] = "mindie-consent/1"
_GLOBAL_SCOPE = "explicit_global"
_TIER_ONLY_SCOPE = "tier_only"
_LOCAL_SCOPE = "local"
_EMPTY_SCOPE = "project_roots"

class ConsentTier(StrEnum):
    LOCAL_ONLY = "local-only"
    LOCAL_ASSIST = "local-assist"
    DIAG_ONLY = "diag-only"
    CONTRIBUTE_KB = "contribute-kb"
    CONTRIBUTE_ALL = "contribute-all"

class ConsentState(StrEnum):
    ALLOWED = "allowed"
    WITHDRAWN = "withdrawn"
    UNAVAILABLE = "unavailable"

@dataclass(frozen=True, slots=True)
class ConsentRecord:
    tier: ConsentTier
    choice_revision: int
    scope_key: str
    project_roots: tuple[str, ...]
    updated_at: str
    updated_by: str
    schema: Literal["mindie-consent/1"] = "mindie-consent/1"

@dataclass(frozen=True, slots=True)
class ConsentDecision:
    state: ConsentState
    record: ConsentRecord | None
    reason: str

_ACTION_TIERS: dict[str, frozenset[ConsentTier]] = {
    "kb_distill_local": frozenset(ConsentTier),
    "kb_publish_public": frozenset({ConsentTier.CONTRIBUTE_KB, ConsentTier.CONTRIBUTE_ALL}),
    "diag_report_public": frozenset({ConsentTier.DIAG_ONLY, ConsentTier.CONTRIBUTE_ALL}),
}

def _normalized_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(strip_extended_path_prefix(path)))


def _canonical_directory(path: str) -> str:
    if not path.strip() or "\x00" in path:
        raise ValueError("Project root is blank or malformed")
    expanded = os.path.expanduser(path)
    if not Path(expanded).is_absolute():
        raise ValueError("Project root must be absolute")
    resolved = _normalized_path(os.path.realpath(expanded, strict=True))
    if not stat.S_ISDIR(os.stat(resolved).st_mode):
        raise ValueError("Project root must be a directory")
    return resolved


def _scope_key(roots: tuple[str, ...]) -> str:
    if not roots:
        return _EMPTY_SCOPE
    return hashlib.sha256(json.dumps(sorted(roots)).encode("ascii")).hexdigest()


def _has_valid_scope(scope: str, roots: tuple[str, ...], tier: ConsentTier) -> bool:
    if not roots:
        return scope in (_GLOBAL_SCOPE, _TIER_ONLY_SCOPE, _EMPTY_SCOPE) or (
            scope == _LOCAL_SCOPE and tier in (ConsentTier.LOCAL_ONLY, ConsentTier.LOCAL_ASSIST)
        )
    return (
        len(set(roots)) == len(roots)
        and all(
            root.strip() and "\x00" not in root and Path(root).is_absolute()
            and root == _normalized_path(root) for root in roots
        )
        and scope == _scope_key(roots)
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate consent field")
    return fields


def _parse_record(raw: object) -> ConsentRecord | None:
    if not isinstance(raw, dict) or raw.get("schema") != _SCHEMA or raw.keys() != {
        "schema", "tier", "choice_revision", "scope_key", "project_roots", "updated_at", "updated_by",
    }:
        return None
    rev, roots = raw.get("choice_revision"), raw.get("project_roots")
    scope, ts, actor = raw.get("scope_key"), raw.get("updated_at"), raw.get("updated_by")
    if (isinstance(rev, bool) or not isinstance(rev, int) or rev < 1
            or not isinstance(roots, list) or not all(isinstance(r, str) for r in roots)
            or not all(isinstance(v, str) and v.strip() for v in (scope, ts, actor))):
        return None
    tier = raw.get("tier")
    if not isinstance(tier, str) or tier not in {choice.value for choice in ConsentTier}:
        return None
    record = ConsentRecord(ConsentTier(tier), rev, scope, tuple(roots), ts, actor, _SCHEMA)
    if not _has_valid_scope(record.scope_key, record.project_roots, record.tier):
        return None
    return record

def _empty_project_scope(record: ConsentRecord) -> bool:
    return record.scope_key == _EMPTY_SCOPE

def read_consent(*, config_home: Path | None = None) -> ConsentDecision:
    base = config_home if config_home is not None else resolve_config_home()
    consent_path = base / "privacy.json"
    try:
        if not stat.S_ISREG(consent_path.lstat().st_mode):
            return ConsentDecision(ConsentState.UNAVAILABLE, None, "consent_not_regular_file")
        data = json.loads(read_text_utf8_sig(consent_path), object_pairs_hook=_unique_object)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return ConsentDecision(ConsentState.WITHDRAWN, None, "consent_missing")
    except (OSError, ValueError, RecursionError) as exc:
        return ConsentDecision(ConsentState.UNAVAILABLE, None, f"consent_corrupt:{type(exc).__name__}")
    record = _parse_record(data)
    if record is None:
        return ConsentDecision(ConsentState.UNAVAILABLE, None, "consent_schema_invalid")
    if _empty_project_scope(record):
        return ConsentDecision(ConsentState.WITHDRAWN, record, "no_authorized_project_roots")
    state = ConsentState.WITHDRAWN if record.tier is ConsentTier.LOCAL_ONLY else ConsentState.ALLOWED
    return ConsentDecision(state, record, f"tier_{record.tier.value}")

def _pin_roots(paths: Sequence[str], pinned: tuple[str, ...]) -> tuple[str, ...]:
    try:
        return tuple(sorted({path if path in pinned else _canonical_directory(path) for path in paths}))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PreconditionError(
            "INVALID_PROJECT_ROOT",
            "Sharing roots must be existing absolute project directories.",
            "Provide an absolute directory path for each root.",
        ) from exc


def _sharing_scope_required() -> PreconditionError:
    return PreconditionError(
        SHARING_SCOPE_REQUIRED,
        "Outbound consent requires an explicit sharing scope.",
        "Use --project-root with an existing directory or --clear-roots to select global scope.",
    )


def write_consent(
    *,
    tier: ConsentTier,
    project_roots: Sequence[str] | None = None,
    clear_project_roots: bool = False,
    grant_project_roots: Sequence[str] | None = None,
    require_explicit_scope: bool = False,
    expected_revision: int | None = None,
    updated_by: str,
    config_home: Path | None = None,
    deadline: Deadline | None = None,
) -> ConsentRecord:
    """Update the tier and scope under one lock.

    A root list replaces the scope, a grant adds roots, and clearing selects global
    scope. An empty list with a local tier withdraws scoped access. Tier-only
    outbound writes default to global access when explicit scope is optional.
    """
    if not updated_by or not updated_by.strip():
        raise ValueError("updated_by must be a non-empty string")
    replacing_roots = project_roots is not None and (bool(project_roots) or not clear_project_roots)
    if sum((clear_project_roots, replacing_roots, grant_project_roots is not None)) > 1:
        raise ValueError("Choose one sharing scope operation")
    local_tier = tier in (ConsentTier.LOCAL_ONLY, ConsentTier.LOCAL_ASSIST)
    if replacing_roots and not project_roots and (require_explicit_scope or not local_tier):
        raise _sharing_scope_required()
    if grant_project_roots is not None and not grant_project_roots:
        raise _sharing_scope_required()
    base = config_home if config_home is not None else resolve_config_home()
    with FileLock(base / "privacy.lock", deadline=deadline):
        current = read_consent(config_home=base)
        prior = current.record
        prior_revision = prior.choice_revision if prior is not None else 0
        if expected_revision is not None and (
            current.state is ConsentState.UNAVAILABLE or expected_revision != prior_revision
        ):
            raise PreconditionError(
                "CONSENT_CHANGED",
                "Sharing consent changed while updating project roots.",
                "Review `mindie sharing status` and retry the root update.",
            )
        prior_roots = prior.project_roots if prior is not None else ()
        if clear_project_roots:
            roots, scope = (), _GLOBAL_SCOPE
        elif grant_project_roots is not None:
            if current.state is ConsentState.UNAVAILABLE:
                raise PreconditionError(
                    "CONSENT_UNAVAILABLE",
                    "Existing sharing scope is invalid.",
                    "Use `mindie sharing set --project-root` to select a new scope.",
                )
            added = _pin_roots(grant_project_roots, prior_roots)
            roots = tuple(sorted(set(prior_roots).union(added)))
            scope = _scope_key(roots)
        elif project_roots is not None:
            # Revision-checked callers submit a root edit based on a prior snapshot.
            roots = _pin_roots(project_roots, prior_roots if expected_revision is not None else ())
            scope = _scope_key(roots)
            if prior_roots and not roots:
                tier = ConsentTier.LOCAL_ONLY
        elif prior is not None and (
            local_tier or (
                prior.scope_key != _LOCAL_SCOPE
                and not (require_explicit_scope and prior.scope_key == _TIER_ONLY_SCOPE)
            )
        ):
            roots, scope = prior_roots, prior.scope_key
        elif local_tier:
            roots, scope = (), _LOCAL_SCOPE
        elif not require_explicit_scope and current.state is not ConsentState.UNAVAILABLE:
            roots, scope = (), _TIER_ONLY_SCOPE
        else:
            raise _sharing_scope_required()
        record = ConsentRecord(ConsentTier(tier), prior_revision + 1, scope, roots, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), updated_by.strip(), _SCHEMA)
        atomic_write_text(base / "privacy.json", json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", mode=0o600)
        return record

def _project_scope_failure(path: Path | str, roots: tuple[str, ...]) -> str | None:
    raw_path = os.fspath(path)
    if not raw_path.strip() or "\x00" in raw_path or not Path(raw_path).is_absolute():
        return "project_path_unavailable"
    try:
        try:
            resolved = os.path.realpath(raw_path, strict=getattr(os.path, "ALLOW_MISSING", True))
        except FileNotFoundError:
            # Older Python patch releases lack ALLOW_MISSING.
            resolved = os.path.realpath(raw_path)
        candidate = Path(_normalized_path(resolved))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return "project_path_unavailable"
    for root in roots:
        if not candidate.is_relative_to(root):
            continue
        try:
            current_target = _canonical_directory(root)
        except TimeoutError:
            raise
        except (OSError, ValueError):
            return "project_root_unavailable"
        if current_target != root:
            return "project_root_retargeted"
        return None
    return "project_root_not_authorized"


def evaluate_consent(action: Literal["kb_distill_local", "kb_publish_public", "diag_report_public"], *, project_path: Path | str | None = None, config_home: Path | None = None) -> ConsentDecision:
    allowed_tiers = _ACTION_TIERS.get(action)
    if allowed_tiers is None:
        raise ValueError(f"Unknown consent action: {action!r}")
    decision = read_consent(config_home=config_home)
    if decision.state is ConsentState.UNAVAILABLE or decision.record is None:
        return decision if decision.state is ConsentState.UNAVAILABLE else ConsentDecision(ConsentState.WITHDRAWN, None, f"{action}_denied:consent_missing")
    if _empty_project_scope(decision.record):
        return ConsentDecision(ConsentState.WITHDRAWN, decision.record, f"{action}_denied:{decision.reason}")
    if decision.record.tier not in allowed_tiers:
        return ConsentDecision(ConsentState.WITHDRAWN, decision.record, f"{action}_denied:tier_{decision.record.tier.value}")
    if decision.record.project_roots:
        if project_path is None:
            return ConsentDecision(
                ConsentState.WITHDRAWN,
                decision.record,
                f"{action}_denied:project_path_required",
            )
        if failure := _project_scope_failure(project_path, decision.record.project_roots):
            return ConsentDecision(ConsentState.WITHDRAWN, decision.record, f"{action}_denied:{failure}")
    return ConsentDecision(ConsentState.ALLOWED, decision.record, f"{action}_allowed:tier_{decision.record.tier.value}")
