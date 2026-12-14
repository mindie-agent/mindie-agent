# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public data contracts and SSOT MCP schema generator for mindie_agent.knowledge.

[Invariants]
- All cross-module payloads are immutable frozen dataclasses with slots=True.
- MCP schemas for kb_query (526 B) and kb_explain (428 B) derive from a single source of truth
  matching KbQueryRequest / KbExplainRequest field names with additionalProperties=False.
- Zero runtime I/O, zero sqlite3 imports, zero mutable module state.
[Timeouts & Locks] Pure type definitions and deterministic schema builders.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Literal, Protocol

# ---------------------------------------------------------------------------
# Enumerated Literals (Illegal states unrepresentable)
# ---------------------------------------------------------------------------

UnitTier = Literal["L1", "L2", "L3", "L4"]
UnitCategory = Literal["axiom", "measurement", "sop", "workflow", "mutator"]
EvidenceStrength = Literal[
    "hardware_spec",
    "software_contract",
    "reproduced_empirical",
    "single_observation",
    "hypothesis",
]
UnitStatus = Literal["active", "deprecated"]
OriginTier = Literal["public", "contribute", "local-only"]
SourceLayer = Literal["feed", "local"]
ApplicabilityState = Literal["matched", "unknown", "mismatch"]
QueryIntent = Literal["apply", "reference"]
QueryMode = Literal["reuse", "explore"]
UnitRoute = Literal[
    "direct_hit",
    "foundation_baseline",
    "promoted_l3_foundation",
    "dependency_closure",
    "reference_only",
]
DistillTaskState = Literal["verified_milestone", "completed"]
DistillMaterialKind = Literal["experiment", "commit", "diagnosis", "hardware_doc"]
DistillMaterialOutcome = Literal["verified", "refuted", "observed"]
DistillModelMode = Literal["off", "explicit"]
PublishState = Literal[
    "intent",
    "submitted",
    "updated",
    "unchanged",
    "failed",
    "rejected",
    "unknown",
]
ForgeKind = Literal["github", "gitcode", "gitlab", "gitea", "git"]
DbHealthState = Literal["ok", "missing", "locked", "corrupt", "drvfs_blocked"]

UNIT_SCHEMA_VERSION = "mindie-graded-unit/1"
CORPUS_SCHEMA_VERSION = "mindie-corpus/3"
INDEX_SCHEMA_VERSION = "mindie-graded-index/3"
MAX_QUERY_TOKEN_BUDGET = 64_000
MAX_EXPLAIN_TOKEN_BUDGET = 128_000
MCP_MIN_TOKEN_BUDGET = 256
QUERY_RESULT_SCHEMA = "mindie-kb-query-result/3"
EXPLAIN_RESULT_SCHEMA = "mindie-kb-explain-result/3"
STAGED_CONTRIBUTION_SCHEMA = "mindie-staged-contribution/1"
DISTILL_CANDIDATE_SCHEMA = "mindie-distill-candidate/1"
DISTILL_INPUT_V2_SCHEMA = "mindie-distill-input/2"

TIER_ALLOWED_CATEGORIES: Mapping[UnitTier, frozenset[UnitCategory]] = MappingProxyType(
    {
        "L1": frozenset({"axiom", "measurement"}),
        "L2": frozenset({"sop"}),
        "L3": frozenset({"workflow"}),
        "L4": frozenset({"mutator"}),
    }
)
L1_ALLOWED_STRENGTHS: frozenset[EvidenceStrength] = frozenset(
    {"hardware_spec", "software_contract", "reproduced_empirical"}
)


# ---------------------------------------------------------------------------
# Core Domain Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnitIdentity:
    """Two-layer unit identity decoupling stable logical ID from directory node_path."""

    unit_id: str
    revision: int
    node_path: str  # POSIX relative to nodes/, e.g. "vllm-ascend/aclgraph/capture" or "_common"

    @property
    def unit_key(self) -> str:
        return f"{self.unit_id}@{self.revision}"

    @property
    def ref(self) -> str:
        return f"mindie://{self.node_path}/{self.unit_id}@{self.revision}"


@dataclass(frozen=True, slots=True)
class ParsedRef:
    """Normalized parse result from canonical URI, bare path, corpus path, or short slug."""

    raw: str
    unit_id: str
    revision: int | None
    requested_node_path: str | None
    legacy_flat: bool = False
    is_short_slug: bool = False


@dataclass(frozen=True, slots=True)
class UnitTriggers:
    error_signatures: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UnitProvenance:
    source_type: str
    source_locator: str
    evidence_refs: tuple[str, ...] = ()
    source_digest: str | None = None
    experiment_status: str | None = None
    ablation_receipt: Mapping[str, Any] | None = None
    supersedes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GradedUnit:
    """Immutable validated mindie-graded-unit/1 record."""

    identity: UnitIdentity
    tier: UnitTier
    category: UnitCategory
    evidence_strength: EvidenceStrength
    status: UnitStatus
    title: str
    summary: str
    conditions: Mapping[str, Any]
    triggers: UnitTriggers
    inherits_from: tuple[str, ...]
    replaced_by: tuple[str, ...]
    provenance: UnitProvenance
    body: str
    semantic_digest: str
    body_token_estimate: int
    source_layer: SourceLayer = "feed"
    origin_tier: OriginTier = "public"
    relative_path: str = ""
    file_sha256: str = ""
    raw_frontmatter: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def unit_id(self) -> str:
        return self.identity.unit_id

    @property
    def revision(self) -> int:
        return self.identity.revision

    @property
    def node_path(self) -> str:
        return self.identity.node_path

    @property
    def ref(self) -> str:
        return self.identity.ref


# ---------------------------------------------------------------------------
# Applicability & Retrieval Payloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConditionMismatch:
    key: str
    required: Any
    observed: Any
    reason: str


@dataclass(frozen=True, slots=True)
class ApplicabilityResult:
    """Strict three-state applicability verdict (matched / unknown / mismatch)."""

    state: ApplicabilityState
    missing_conditions: tuple[str, ...] = ()
    mismatched_conditions: tuple[ConditionMismatch, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NavigationCard:
    ref: str
    unit_id: str
    revision: int
    node_path: str
    tier: UnitTier
    category: UnitCategory
    evidence_strength: EvidenceStrength
    title: str
    summary: str
    score: float
    applicability_state: ApplicabilityState
    missing_conditions: tuple[str, ...]
    mismatched_conditions: Mapping[str, Mapping[str, Any]]
    ready_to_apply: bool
    body_token_estimate: int
    closure_token_estimate: int
    source_layer: SourceLayer = "feed"


@dataclass(frozen=True, slots=True)
class UnitBodyView:
    ref: str
    unit_id: str
    revision: int
    node_path: str
    tier: UnitTier
    category: UnitCategory
    evidence_strength: EvidenceStrength
    status: UnitStatus
    title: str
    route: UnitRoute
    applicability_state: ApplicabilityState
    missing_conditions: tuple[str, ...]
    mismatched_conditions: Mapping[str, Mapping[str, Any]]
    ready_to_apply: bool
    inherits_from: tuple[str, ...]
    conditions: Mapping[str, Any]
    provenance: Mapping[str, Any]
    body: str
    source_layer: SourceLayer = "feed"


@dataclass(frozen=True, slots=True)
class RelocatedRef:
    requested: str
    canonical: str


@dataclass(frozen=True, slots=True)
class StaleAncestor:
    unit_id: str
    revision: int
    status: UnitStatus
    replaced_by: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RevisionMismatch:
    requested_ref: str
    unit_id: str
    requested_revision: int
    current_ref: str
    current_revision: int
    replaced_by: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConditionalAvoidEntry:
    scope_digest: str
    summary: str
    conditions: Mapping[str, Any]
    reason: str
    recorded_at: str


@dataclass(frozen=True, slots=True)
class UsageStats:
    estimated_tokens: int
    snapshot_digest: str


# ---------------------------------------------------------------------------
# MCP / Engine Requests & Responses (Read-Only Hot Path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KbQueryRequest:
    query: str
    conditions: Mapping[str, Any] | None = None
    node_prefix: str | None = None
    intent: QueryIntent = "apply"
    mode: QueryMode = "reuse"
    navigation_only: bool | None = None
    known_refs: tuple[str, ...] = ()
    token_budget: int | None = None  # Default 8000 (both reuse & explore)


@dataclass(frozen=True, slots=True)
class KbQueryResponse:
    schema: str = QUERY_RESULT_SCHEMA
    intent: QueryIntent = "apply"
    mode: QueryMode = "reuse"
    navigation_only: bool = True
    cards: tuple[NavigationCard, ...] = ()
    foundation_cards: tuple[NavigationCard, ...] = ()
    reference_cards: tuple[NavigationCard, ...] = ()
    units: tuple[UnitBodyView, ...] = ()
    stripped_l3_ids: tuple[str, ...] = ()
    conditional_avoid: tuple[ConditionalAvoidEntry, ...] = ()
    known_ref_hits: tuple[str, ...] = ()
    budget_excluded: tuple[str, ...] = ()
    budget_met: bool = True
    minimum_tokens: int = 0
    matched_count: int = 0
    admitted_count: int = 0
    omitted_count: int = 0
    usage: UsageStats = field(default_factory=lambda: UsageStats(0, ""))
    warnings: tuple[str, ...] = ()
    remediation: str | None = None


@dataclass(frozen=True, slots=True)
class KbExplainRequest:
    refs: tuple[str, ...]
    conditions: Mapping[str, Any] | None = None
    intent: QueryIntent = "apply"
    known_refs: tuple[str, ...] = ()
    token_budget: int | None = None  # Default 16000


@dataclass(frozen=True, slots=True)
class KbExplainResponse:
    schema: str = EXPLAIN_RESULT_SCHEMA
    intent: QueryIntent = "apply"
    ready_to_apply: bool = False
    requires: tuple[UnitBodyView, ...] = ()
    units: tuple[UnitBodyView, ...] = ()
    known_ref_hits: tuple[str, ...] = ()
    relocated_refs: tuple[RelocatedRef, ...] = ()
    stale_ancestors: tuple[StaleAncestor, ...] = ()
    revision_mismatches: tuple[RevisionMismatch, ...] = ()
    unresolved: tuple[Mapping[str, Any], ...] = ()
    budget_excluded: tuple[str, ...] = ()
    budget_met: bool = True
    minimum_tokens: int = 0
    matched_count: int = 0
    admitted_count: int = 0
    omitted_count: int = 0
    usage: UsageStats = field(default_factory=lambda: UsageStats(0, ""))


# ---------------------------------------------------------------------------
# CLI Write / Governance Payloads (Cold Path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DistillMaterial:
    kind: DistillMaterialKind
    outcome: DistillMaterialOutcome
    source_locator: str
    content: str
    evidence_refs: tuple[str, ...] = ()
    source_digest: str | None = None
    repetitions: int = 1


@dataclass(frozen=True, slots=True)
class DistillProposal:
    """Structured zero-model proposal submitted by primary agent after verified milestone."""

    unit_id: str
    node_path: str
    tier: UnitTier
    category: UnitCategory
    evidence_strength: EvidenceStrength
    title: str
    summary: str
    conditions: Mapping[str, Any]
    triggers: UnitTriggers
    inherits_from: tuple[str, ...]
    provenance: UnitProvenance
    body: str
    status: UnitStatus = "active"
    replaced_by: tuple[str, ...] = ()
    affected_components: tuple[str, ...] = ()
    action: Literal["create", "update", "deprecate"] = "create"
    id_policy: Literal["explicit", "from_title", "force_new"] = "explicit"
    expected_revision: int | None = None


@dataclass(frozen=True, slots=True)
class QuickDistillInput:
    """Compact intent-first distillation input transformed into DistillMaterial + DistillProposal."""

    title: str
    observation: str
    root_cause: str = ""
    fix: str = ""
    domain: str | None = None
    tier: Literal["auto", "L1", "L2", "L3", "L4"] = "auto"
    evidence_paths: tuple[str, ...] = ()
    conditions: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    error_codes: tuple[str, ...] = ()
    workspace_root: str | None = None
    update_ref: str | None = None
    force_new: bool = False
    ablation_receipt: Mapping[str, Any] | None = None
    exp_id: str | None = None
    campaign_id: str | None = None
    evidence_refs: tuple[str, ...] = ()
    source_digest: str | None = None
    git_head: str | None = None
    config_key: str | None = None


@dataclass(frozen=True, slots=True)
class DistillReceipt:
    ok: bool
    action: Literal["written", "noop", "rejected", "dry_run", "duplicate_detected"]
    origin_tier: OriginTier
    model_calls: int
    written_refs: tuple[str, ...] = ()
    planned_refs: tuple[str, ...] = ()
    snapshot_digest: str = ""
    redaction_hits: int = 0
    reason: str = ""
    elapsed_ms: float = 0.0
    similar_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PublishIntent:
    batch_id: str
    target_repo: str
    forge: ForgeKind
    branch_name: str
    base_branch: str
    expected_head: str
    manifest_sha256: str
    state: PublishState
    pr_url: str | None = None
    pr_number: int | None = None
    step_receipts: tuple[Mapping[str, Any], ...] = ()
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class PublishReceipt:
    ok: bool
    batch_id: str
    state: PublishState | Literal["dry_run"]
    pr_url: str | None = None
    branch_name: str = ""
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    error_code: str | None = None
    message: str = ""
    planned_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SyncReceipt:
    ok: bool
    source: str
    corpus_version: str
    feeds_digest: str
    snapshot_digest: str
    unit_count: int
    local_unit_count: int
    changed: bool
    elapsed_ms: float
    error_code: str | None = None
    message: str = ""


# ---------------------------------------------------------------------------
# Engine Protocol (Consumed directly in-process by mindie_agent.mcp)
# ---------------------------------------------------------------------------


class KnowledgeReadEngine(Protocol):
    def kb_query(self, req: KbQueryRequest) -> KbQueryResponse: ...
    def kb_explain(self, req: KbExplainRequest) -> KbExplainResponse: ...


# ---------------------------------------------------------------------------
# SSOT MCP Schema Generator (Exact 526 B + 428 B = 954 B, 0 Drift Guaranteed)
# ---------------------------------------------------------------------------

_FIELD_JSON_TYPES: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "query": {"type": "string"},
        "conditions": {"type": "object"},
        "node_prefix": {"type": "string"},
        "intent": {"enum": ["apply", "reference"]},
        "mode": {"enum": ["reuse", "explore"]},
        "navigation_only": {"type": "boolean"},
        "known_refs": {"type": "array", "items": {"type": "string"}},
        "token_budget": {"type": "integer"},
        "refs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    }
)


def _schema_from_dataclass(
    dc_type: type[Any],
    *,
    name: str,
    description: str,
    required: Sequence[str],
) -> dict[str, Any]:
    props = {f.name: dict(_FIELD_JSON_TYPES[f.name]) for f in fields(dc_type)}
    is_query = dc_type is KbQueryRequest
    props["token_budget"].update(
        minimum=MCP_MIN_TOKEN_BUDGET,
        maximum=MAX_QUERY_TOKEN_BUDGET if is_query else MAX_EXPLAIN_TOKEN_BUDGET,
    )
    if is_query:
        props["conditions"]["description"] = "soc/cann"
    else:
        props["refs"]["description"] = "id@REV"
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "required": list(required),
            "additionalProperties": False,
            "properties": props,
        },
    }


def generate_mcp_tool_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """Single source of truth for MCP tool registration.

    Compact JSON sizes: kb_query = 526 B, kb_explain = 428 B, total = 954 B (~239 tok).
    """
    return (
        _schema_from_dataclass(
            KbQueryRequest,
            name="kb_query",
            description="KB search. Set mode=explore to omit workflows.",
            required=("query",),
        ),
        _schema_from_dataclass(
            KbExplainRequest,
            name="kb_explain",
            description="KB read by @REV.",
            required=("refs",),
        ),
    )
