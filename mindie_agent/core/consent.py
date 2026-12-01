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
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_text, read_text_utf8
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.platform import is_subpath, path_identity, resolve_config_home

__all__ = ["ConsentTier", "ConsentState", "ConsentRecord", "ConsentDecision", "read_consent", "write_consent", "evaluate_consent"]
_SCHEMA: Literal["mindie-consent/1"] = "mindie-consent/1"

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

def _parse_record(raw: object) -> ConsentRecord | None:
    if not isinstance(raw, dict) or raw.get("schema") != _SCHEMA:
        return None
    rev, roots = raw.get("choice_revision"), raw.get("project_roots")
    scope, ts, actor = raw.get("scope_key"), raw.get("updated_at"), raw.get("updated_by")
    if (isinstance(rev, bool) or not isinstance(rev, int) or rev < 1
            or not isinstance(roots, list) or not all(isinstance(r, str) for r in roots)
            or not all(isinstance(v, str) and v for v in (scope, ts, actor))):
        return None
    try:
        tier = ConsentTier(str(raw.get("tier", "")))
    except ValueError:
        return None
    return ConsentRecord(tier, rev, str(scope), tuple(roots), str(ts), str(actor), _SCHEMA)

def read_consent(*, config_home: Path | None = None) -> ConsentDecision:
    base = config_home if config_home is not None else resolve_config_home()
    consent_path = base / "privacy.json"
    if not consent_path.exists():
        return ConsentDecision(ConsentState.WITHDRAWN, None, "consent_missing")
    try:
        data = json.loads(read_text_utf8(consent_path))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ConsentDecision(ConsentState.UNAVAILABLE, None, f"consent_corrupt:{type(exc).__name__}")
    record = _parse_record(data)
    if record is None:
        return ConsentDecision(ConsentState.UNAVAILABLE, None, "consent_schema_invalid")
    state = ConsentState.WITHDRAWN if record.tier is ConsentTier.LOCAL_ONLY else ConsentState.ALLOWED
    return ConsentDecision(state, record, f"tier_{record.tier.value}")

def write_consent(*, tier: ConsentTier, project_roots: Sequence[str] | None = None, updated_by: str, config_home: Path | None = None, deadline: Deadline | None = None) -> ConsentRecord:
    if not updated_by or not updated_by.strip():
        raise ValueError("updated_by must be a non-empty string")
    base = config_home if config_home is not None else resolve_config_home()
    with FileLock(base / "privacy.lock", deadline=deadline):
        prior = read_consent(config_home=base).record
        next_rev = (prior.choice_revision + 1) if prior is not None else 1
        roots = (prior.project_roots if prior is not None else ()) if project_roots is None else tuple(dict.fromkeys(str(Path(r).expanduser()) for r in project_roots if str(r).strip()))
        scope = hashlib.sha256("|".join(sorted(path_identity(r) for r in roots)).encode()).hexdigest()[:16] if roots else "global"
        record = ConsentRecord(ConsentTier(tier), next_rev, scope, roots, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), updated_by.strip(), _SCHEMA)
        atomic_write_text(base / "privacy.json", json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", mode=0o600)
        return record

def evaluate_consent(action: Literal["kb_distill_local", "kb_publish_public", "diag_report_public"], *, project_path: Path | str | None = None, config_home: Path | None = None) -> ConsentDecision:
    allowed_tiers = _ACTION_TIERS.get(action)
    if allowed_tiers is None:
        raise ValueError(f"Unknown consent action: {action!r}")
    decision = read_consent(config_home=config_home)
    if decision.state is ConsentState.UNAVAILABLE or decision.record is None:
        return decision if decision.state is ConsentState.UNAVAILABLE else ConsentDecision(ConsentState.WITHDRAWN, None, f"{action}_denied:consent_missing")
    if decision.record.tier not in allowed_tiers:
        return ConsentDecision(ConsentState.WITHDRAWN, decision.record, f"{action}_denied:tier_{decision.record.tier.value}")
    if decision.record.project_roots:
        if project_path is None:
            return ConsentDecision(
                ConsentState.WITHDRAWN,
                decision.record,
                f"{action}_denied:project_path_required",
            )
        if not any(is_subpath(project_path, r) for r in decision.record.project_roots):
            return ConsentDecision(
                ConsentState.WITHDRAWN,
                decision.record,
                f"{action}_denied:project_root_not_authorized",
            )
    return ConsentDecision(ConsentState.ALLOWED, decision.record, f"{action}_allowed:tier_{decision.record.tier.value}")
