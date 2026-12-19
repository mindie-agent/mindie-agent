# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-island optimization search journal backed by `exp-ledger.sqlite3`.

[Role] Track structurally distinct optimization islands, falsifiable pruning premises,
3-layer stack coverage (`framework`, `kernel`, `lower_layer`), typed metrics & workloads,
decoupled evidence scope / promotion stage / owner role metadata, premise-invalidation
re-opening, and independent Red-Team Critic checkpoints before campaign termination.
[Invariants]
- All SQLite access routes through `ExperimentLedger._connect` + `core.sqlite.transaction`.
- Incompatible metric names, units, directions, workload tags, or evidence scopes within an
  island are never compared as a single scalar; untyped legacy measurements (`metric_unit is None`)
  and directionless measurements without an unambiguous campaign direction are quarantined instead
  of default-ranked; `compile_only` and unmeasured nodes never count toward empirical 3-layer
  coverage, empirical promotion stages, or `best_metric`; legacy contradictory `compile_only` +
  empirical promotion rows are decoded conservatively, quarantined, and repairable via `update_node`;
  only `supported` nodes rank for `best_metric`.
- Stopping readiness combines empirical 3-layer coverage, zero quarantined contradictory rows,
  zero pending reopened/active/open core-codesign nodes (including compile-only or unmeasured
  `core_codesign` tracks), zero unresolved critic gaps, a revision-verified up-to-date Critic
  verdict (with optional `expected_journal_rev` optimistic concurrency guard), non-weakening
  goal/threshold enforcement, and distinct convergence predicates (`achieved_ceiling_ratio` under
  `ceiling_ratio`; structured serving metric threshold comparison under `explicit_target`).
- `stop_interrupted` snapshots currently active in-flight nodes into `interrupted_node_ids_json`
  inside the write transaction so historical interrupted attribution survives later node mutations.
- Every pruned/blocked node whose stored premises or prune_reason match an invalidated
  empirical fact is deterministically reopened in one atomic transaction.
[Timeouts & Locks] Uses ledger's WAL + busy_timeout transaction semantics; `frontier()` reads
under one `DEFERRED` snapshot transaction.
[Side-Effect Policy] Only mutates `search_journal_meta`, `search_journal_nodes`, and
`search_journal_critics` tables in the configured SQLite ledger DB.
"""
from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

from mindie_agent.core.artifacts import validate_artifact_id
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.core.sqlite import transaction
from mindie_agent.exp.api import (
    DEFAULT_CEILING_CONVERGENCE_RATIO,
    GOAL_MODES,
    JOURNAL_EMPIRICAL_PROMOTION_STAGES,
    JOURNAL_EVIDENCE_SCOPES,
    JOURNAL_LAYERS,
    JOURNAL_SERVING_EVIDENCE_SCOPES,
    METRIC_DIRECTIONS,
    CriticReview,
    CriticVerdict,
    GoalMode,
    IslandSummary,
    JournalEvidenceScope,
    JournalLayer,
    JournalNodeStatus,
    JournalOwnerRole,
    JournalPromotionStage,
    MetricDirection,
    PremiseInvalidationReceipt,
    SearchFrontier,
    SearchJournalNode,
)
from mindie_agent.exp.ledger import ExperimentLedger

_NODE_OPTIONAL_COLUMN_DEFS: tuple[tuple[str, str], ...] = (
    ("metric_name", "metric_name TEXT"),
    ("metric_unit", "metric_unit TEXT"),
    (
        "metric_direction",
        "metric_direction TEXT CHECK (metric_direction IS NULL OR metric_direction IN ('maximize', 'minimize'))",
    ),
    ("workload_tag", "workload_tag TEXT"),
    (
        "evidence_scope",
        "evidence_scope TEXT CHECK (evidence_scope IS NULL OR evidence_scope IN ("
        "'compile_only', 'unit_op', 'min_group_serving', 'full_target_serving'))",
    ),
    (
        "promotion_stage",
        "promotion_stage TEXT CHECK (promotion_stage IS NULL OR promotion_stage IN ("
        "'none', 'candidate_stackable', 'scale_up_justified', 'goal_converged'))",
    ),
    (
        "owner_role",
        "owner_role TEXT CHECK (owner_role IS NULL OR owner_role IN ("
        "'fast_track', 'core_codesign', 'infra', 'unspecified'))",
    ),
    ("evidence_run_id", "evidence_run_id TEXT"),
    ("updated_rev", "updated_rev INTEGER CHECK (updated_rev IS NULL OR updated_rev >= 0)"),
)

_META_OPTIONAL_COLUMN_DEFS: tuple[tuple[str, str], ...] = (
    (
        "goal_mode",
        "goal_mode TEXT CHECK ("
        "goal_mode IS NULL OR goal_mode IN ('ceiling_ratio', 'explicit_target', 'exploratory'))",
    ),
    (
        "ceiling_target_ratio",
        "ceiling_target_ratio REAL CHECK ("
        "ceiling_target_ratio IS NULL OR (ceiling_target_ratio > 0.0 AND ceiling_target_ratio <= 1.0))",
    ),
    ("target_metric_name", "target_metric_name TEXT"),
    ("target_metric_unit", "target_metric_unit TEXT"),
    (
        "target_metric_direction",
        "target_metric_direction TEXT CHECK ("
        "target_metric_direction IS NULL OR target_metric_direction IN ('maximize', 'minimize'))",
    ),
    ("target_threshold", "target_threshold REAL"),
    ("target_workload_tag", "target_workload_tag TEXT"),
    (
        "target_evidence_scope",
        "target_evidence_scope TEXT CHECK ("
        "target_evidence_scope IS NULL OR target_evidence_scope IN ("
        "'min_group_serving', 'full_target_serving'))",
    ),
)

_CRITIC_OPTIONAL_COLUMN_DEFS: tuple[tuple[str, str], ...] = (
    (
        "reviewed_journal_rev",
        "reviewed_journal_rev INTEGER CHECK (reviewed_journal_rev IS NULL OR reviewed_journal_rev >= 0)",
    ),
    ("interrupted_node_ids_json", "interrupted_node_ids_json TEXT"),
    (
        "ceiling_target_ratio",
        "ceiling_target_ratio REAL CHECK ("
        "ceiling_target_ratio IS NULL OR (ceiling_target_ratio > 0.0 AND ceiling_target_ratio <= 1.0))",
    ),
    ("target_metric_name", "target_metric_name TEXT"),
    ("target_metric_unit", "target_metric_unit TEXT"),
    (
        "target_metric_direction",
        "target_metric_direction TEXT CHECK ("
        "target_metric_direction IS NULL OR target_metric_direction IN ('maximize', 'minimize'))",
    ),
    ("target_threshold", "target_threshold REAL"),
    ("target_workload_tag", "target_workload_tag TEXT"),
    (
        "target_evidence_scope",
        "target_evidence_scope TEXT CHECK ("
        "target_evidence_scope IS NULL OR target_evidence_scope IN ("
        "'min_group_serving', 'full_target_serving'))",
    ),
)

_CREATE_JOURNAL_META = """
    CREATE TABLE IF NOT EXISTS search_journal_meta (
        campaign_id             TEXT PRIMARY KEY,
        journal_rev             INTEGER NOT NULL DEFAULT 0 CHECK (journal_rev >= 0),
        goal_mode               TEXT CHECK (
            goal_mode IS NULL OR goal_mode IN ('ceiling_ratio', 'explicit_target', 'exploratory')
        ),
        ceiling_target_ratio    REAL CHECK (
            ceiling_target_ratio IS NULL OR (ceiling_target_ratio > 0.0 AND ceiling_target_ratio <= 1.0)
        ),
        target_metric_name      TEXT,
        target_metric_unit      TEXT,
        target_metric_direction TEXT CHECK (
            target_metric_direction IS NULL OR target_metric_direction IN ('maximize', 'minimize')
        ),
        target_threshold        REAL,
        target_workload_tag     TEXT,
        target_evidence_scope   TEXT CHECK (
            target_evidence_scope IS NULL OR target_evidence_scope IN (
                'min_group_serving', 'full_target_serving'
            )
        )
    )
"""

_CREATE_JOURNAL_NODES = """
    CREATE TABLE IF NOT EXISTS search_journal_nodes (
        campaign_id               TEXT NOT NULL,
        node_id                   TEXT NOT NULL,
        island                    TEXT NOT NULL,
        layer                     TEXT NOT NULL CHECK (layer IN ('framework', 'kernel', 'lower_layer')),
        hypothesis                TEXT NOT NULL,
        status                    TEXT NOT NULL CHECK (status IN (
            'open', 'active', 'supported', 'pruned', 'blocked', 'reopened'
        )),
        parent_node_id            TEXT,
        premises_json             TEXT NOT NULL DEFAULT '[]',
        invalidated_premises_json TEXT NOT NULL DEFAULT '[]',
        metric_value              REAL,
        prune_reason              TEXT,
        note                      TEXT NOT NULL DEFAULT '',
        created_at_utc            TEXT NOT NULL,
        updated_at_utc            TEXT NOT NULL,
        metric_name               TEXT,
        metric_unit               TEXT,
        metric_direction          TEXT CHECK (
            metric_direction IS NULL OR metric_direction IN ('maximize', 'minimize')
        ),
        workload_tag              TEXT,
        evidence_scope            TEXT CHECK (
            evidence_scope IS NULL OR evidence_scope IN (
                'compile_only', 'unit_op', 'min_group_serving', 'full_target_serving'
            )
        ),
        promotion_stage           TEXT CHECK (
            promotion_stage IS NULL OR promotion_stage IN (
                'none', 'candidate_stackable', 'scale_up_justified', 'goal_converged'
            )
        ),
        owner_role                TEXT CHECK (
            owner_role IS NULL OR owner_role IN (
                'fast_track', 'core_codesign', 'infra', 'unspecified'
            )
        ),
        evidence_run_id           TEXT,
        updated_rev               INTEGER CHECK (updated_rev IS NULL OR updated_rev >= 0),
        CHECK (
            evidence_scope IS NOT 'compile_only'
            OR promotion_stage IS NULL
            OR promotion_stage = 'none'
        ),
        PRIMARY KEY (campaign_id, node_id)
    )
"""


def _create_critics_sql(table_name: str = "search_journal_critics") -> str:
    return f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            campaign_id               TEXT NOT NULL,
            review_id                 TEXT NOT NULL,
            verdict                   TEXT NOT NULL CHECK (verdict IN (
                'continue', 'stop_converged', 'stop_budget', 'stop_interrupted'
            )),
            summary                   TEXT NOT NULL,
            gaps_json                 TEXT NOT NULL DEFAULT '[]',
            created_at_utc            TEXT NOT NULL,
            achieved_ceiling_ratio    REAL,
            profile_wave              INTEGER,
            goal_mode                 TEXT NOT NULL DEFAULT 'ceiling_ratio' CHECK (goal_mode IN (
                'ceiling_ratio', 'explicit_target', 'exploratory'
            )),
            reviewed_journal_rev      INTEGER CHECK (
                reviewed_journal_rev IS NULL OR reviewed_journal_rev >= 0
            ),
            interrupted_node_ids_json TEXT,
            ceiling_target_ratio      REAL CHECK (
                ceiling_target_ratio IS NULL
                OR (ceiling_target_ratio > 0.0 AND ceiling_target_ratio <= 1.0)
            ),
            target_metric_name        TEXT,
            target_metric_unit        TEXT,
            target_metric_direction   TEXT CHECK (
                target_metric_direction IS NULL
                OR target_metric_direction IN ('maximize', 'minimize')
            ),
            target_threshold          REAL,
            target_workload_tag       TEXT,
            target_evidence_scope     TEXT CHECK (
                target_evidence_scope IS NULL
                OR target_evidence_scope IN ('min_group_serving', 'full_target_serving')
            ),
            PRIMARY KEY (campaign_id, review_id)
        )
    """


_EXPLORED_STATUSES: frozenset[str] = frozenset({"supported", "pruned"})
_OPEN_TRACK_STATUSES: frozenset[str] = frozenset({"open", "active", "reopened"})
_SERVING_EVIDENCE_SCOPES: frozenset[JournalEvidenceScope] = frozenset(JOURNAL_SERVING_EVIDENCE_SCOPES)
_SERVING_SCOPE_STRICTNESS: dict[JournalEvidenceScope, int] = {
    "min_group_serving": 1,
    "full_target_serving": 2,
}
_GOAL_MODE_STRICTNESS: dict[GoalMode, int] = {
    "exploratory": 0,
    "explicit_target": 1,
    "ceiling_ratio": 2,
}
_PROMOTION_STAGE_RANK: dict[JournalPromotionStage, int] = {
    "none": 0,
    "candidate_stackable": 1,
    "scale_up_justified": 2,
    "goal_converged": 3,
}
_TUNNEL_VISION_WINDOW = 3
_ComparableKey = tuple[
    str | None,
    str,
    MetricDirection,
    str | None,
    JournalEvidenceScope | None,
]
_TargetSpec = tuple[
    str | None,
    str | None,
    MetricDirection | None,
    float | None,
    str | None,
    JournalEvidenceScope | None,
]


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _clean_label(value: str, field: str) -> str:
    text = value.strip()
    if not text or not text.isprintable() or len(text) > 128:
        raise ValueError(f"{field} must be 1..128 printable characters")
    return text


def _clean_optional_label(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    return _clean_label(value, field)


def _clean_texts(values: Sequence[str], field: str) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        text = raw.strip()
        if not text:
            raise ValueError(f"{field} entries must be non-empty")
        if text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


def _validate_optional_finite_float(value: float | None, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


def _validate_optional_serving_scope(
    value: JournalEvidenceScope | None,
) -> JournalEvidenceScope | None:
    if value is None:
        return None
    if value not in JOURNAL_SERVING_EVIDENCE_SCOPES:
        raise ValueError(
            "target_evidence_scope must be a serving scope "
            f"({', '.join(JOURNAL_SERVING_EVIDENCE_SCOPES)}), got {value!r}"
        )
    return value


def _validate_optional_nonneg_int(value: int | None, field: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _validate_optional_ceiling_target(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
        or value > 1.0
    ):
        raise ValueError("ceiling_target_ratio must be finite in (0, 1]")
    return float(value)


def _coerce_layer(raw: object) -> JournalLayer:
    text = str(raw)
    if text == "framework":
        return "framework"
    if text == "kernel":
        return "kernel"
    if text == "lower_layer":
        return "lower_layer"
    raise ValueError(f"Unsupported journal layer in SQLite row: {text!r}")


def _coerce_status(raw: object) -> JournalNodeStatus:
    text = str(raw)
    if text == "open":
        return "open"
    if text == "active":
        return "active"
    if text == "supported":
        return "supported"
    if text == "pruned":
        return "pruned"
    if text == "blocked":
        return "blocked"
    if text == "reopened":
        return "reopened"
    raise ValueError(f"Unsupported journal node status in SQLite row: {text!r}")


def _coerce_verdict(raw: object) -> CriticVerdict:
    text = str(raw)
    if text == "continue":
        return "continue"
    if text == "stop_converged":
        return "stop_converged"
    if text == "stop_budget":
        return "stop_budget"
    if text == "stop_interrupted":
        return "stop_interrupted"
    raise ValueError(f"Unsupported critic verdict in SQLite row: {text!r}")


def _coerce_goal_mode(raw: object) -> GoalMode:
    if raw is None:
        return "ceiling_ratio"
    text = str(raw)
    if text == "ceiling_ratio":
        return "ceiling_ratio"
    if text == "explicit_target":
        return "explicit_target"
    if text == "exploratory":
        return "exploratory"
    raise ValueError(f"Unsupported goal mode in SQLite row: {text!r}")


def _coerce_optional_direction(raw: object) -> MetricDirection | None:
    if raw is None:
        return None
    text = str(raw)
    if text == "maximize":
        return "maximize"
    if text == "minimize":
        return "minimize"
    raise ValueError(f"Unsupported metric_direction in SQLite row: {text!r}")


def _coerce_optional_evidence_scope(raw: object) -> JournalEvidenceScope | None:
    if raw is None:
        return None
    text = str(raw)
    if text == "compile_only":
        return "compile_only"
    if text == "unit_op":
        return "unit_op"
    if text == "min_group_serving":
        return "min_group_serving"
    if text == "full_target_serving":
        return "full_target_serving"
    raise ValueError(f"Unsupported evidence_scope in SQLite row: {text!r}")


def _coerce_optional_serving_scope(raw: object) -> JournalEvidenceScope | None:
    scope = _coerce_optional_evidence_scope(raw)
    if scope is not None and scope not in JOURNAL_SERVING_EVIDENCE_SCOPES:
        raise ValueError(f"Unsupported serving target_evidence_scope in SQLite row: {scope!r}")
    return scope


def _coerce_optional_promotion_stage(raw: object) -> JournalPromotionStage | None:
    if raw is None:
        return None
    text = str(raw)
    if text == "none":
        return "none"
    if text == "candidate_stackable":
        return "candidate_stackable"
    if text == "scale_up_justified":
        return "scale_up_justified"
    if text == "goal_converged":
        return "goal_converged"
    raise ValueError(f"Unsupported promotion_stage in SQLite row: {text!r}")


def _coerce_optional_owner_role(raw: object) -> JournalOwnerRole | None:
    if raw is None:
        return None
    text = str(raw)
    if text == "fast_track":
        return "fast_track"
    if text == "core_codesign":
        return "core_codesign"
    if text == "infra":
        return "infra"
    if text == "unspecified":
        return "unspecified"
    raise ValueError(f"Unsupported owner_role in SQLite row: {text!r}")


def _coerce_optional_float(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return float(str(raw))


def _coerce_optional_int(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return int(str(raw))


def _row_to_node(row: tuple[object, ...]) -> SearchJournalNode:
    (
        campaign_id,
        node_id,
        island,
        layer,
        hypothesis,
        status,
        parent_node_id,
        premises_json,
        invalidated_json,
        metric_value,
        prune_reason,
        note,
        created_at_utc,
        updated_at_utc,
        metric_name,
        metric_unit,
        metric_direction,
        workload_tag,
        evidence_scope,
        promotion_stage,
        owner_role,
        evidence_run_id,
        updated_rev,
    ) = row
    decoded_scope = _coerce_optional_evidence_scope(evidence_scope)
    decoded_stage = _coerce_optional_promotion_stage(promotion_stage)
    quarantined_stage: JournalPromotionStage | None = None
    if decoded_scope == "compile_only" and decoded_stage in JOURNAL_EMPIRICAL_PROMOTION_STAGES:
        quarantined_stage = decoded_stage
        decoded_stage = None
    return SearchJournalNode(
        campaign_id=str(campaign_id),
        node_id=str(node_id),
        island=str(island),
        layer=_coerce_layer(layer),
        hypothesis=str(hypothesis),
        status=_coerce_status(status),
        parent_node_id=None if parent_node_id is None else str(parent_node_id),
        premises=tuple(str(item) for item in json.loads(str(premises_json))),
        invalidated_premises=tuple(str(item) for item in json.loads(str(invalidated_json))),
        metric_value=_coerce_optional_float(metric_value),
        prune_reason=None if prune_reason is None else str(prune_reason),
        note=str(note),
        created_at_utc=str(created_at_utc),
        updated_at_utc=str(updated_at_utc),
        metric_name=None if metric_name is None else str(metric_name),
        metric_unit=None if metric_unit is None else str(metric_unit),
        metric_direction=_coerce_optional_direction(metric_direction),
        workload_tag=None if workload_tag is None else str(workload_tag),
        evidence_scope=decoded_scope,
        promotion_stage=decoded_stage,
        owner_role=_coerce_optional_owner_role(owner_role),
        evidence_run_id=None if evidence_run_id is None else str(evidence_run_id),
        updated_rev=_coerce_optional_int(updated_rev),
        quarantined_promotion_stage=quarantined_stage,
    )


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def _table_ddl(conn: sqlite3.Connection, table_name: str) -> str:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else ""


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _node_select_columns(conn: sqlite3.Connection) -> str:
    cols = _table_columns(conn, "search_journal_nodes")
    base = (
        "campaign_id, node_id, island, layer, hypothesis, status, "
        "parent_node_id, premises_json, invalidated_premises_json, "
        "metric_value, prune_reason, note, created_at_utc, updated_at_utc"
    )
    optional = ", ".join(
        col_name if col_name in cols else "NULL"
        for col_name, _ in _NODE_OPTIONAL_COLUMN_DEFS
    )
    return f"{base}, {optional}"


def _has_empirical_measurement(node: SearchJournalNode) -> bool:
    return (
        node.quarantined_promotion_stage is None
        and node.evidence_scope != "compile_only"
        and (node.metric_value is not None or node.evidence_run_id is not None)
    )


def _has_empirical_layer_coverage(node: SearchJournalNode) -> bool:
    return node.status in _EXPLORED_STATUSES and _has_empirical_measurement(node)


def _is_open_core_codesign(node: SearchJournalNode) -> bool:
    if node.owner_role != "core_codesign":
        return False
    if node.status in _OPEN_TRACK_STATUSES:
        return True
    return node.status == "supported" and not _has_empirical_measurement(node)


def _resolve_node_direction(
    node: SearchJournalNode,
    *,
    campaign_metric_name: str | None,
    campaign_unit: str | None,
    campaign_direction: MetricDirection | None,
) -> MetricDirection | None:
    if node.metric_direction is not None:
        return node.metric_direction
    if (
        campaign_direction is not None
        and campaign_unit is not None
        and node.metric_unit == campaign_unit
        and (
            campaign_metric_name is None
            or node.metric_name is None
            or node.metric_name == campaign_metric_name
        )
    ):
        return campaign_direction
    return None


def _summarize_island_metrics(
    group: Sequence[SearchJournalNode],
    *,
    primary_metric_name: str | None,
    primary_metric_unit: str | None,
    primary_workload_tag: str | None,
    primary_evidence_scope: JournalEvidenceScope | None,
    campaign_metric_name: str | None,
    campaign_unit: str | None,
    campaign_direction: MetricDirection | None,
) -> tuple[
    float | None,
    str | None,
    str | None,
    str | None,
    MetricDirection | None,
    str | None,
    JournalEvidenceScope | None,
    tuple[str, ...],
    int,
]:
    candidates = [
        node
        for node in group
        if node.status == "supported"
        and node.metric_value is not None
        and node.evidence_scope != "compile_only"
        and node.quarantined_promotion_stage is None
    ]
    if not candidates:
        return (None, None, None, None, None, None, None, (), 0)

    untyped_nodes: list[SearchJournalNode] = []
    untyped_direction_nodes: list[SearchJournalNode] = []
    grouped: dict[_ComparableKey, list[SearchJournalNode]] = {}
    for node in candidates:
        if node.metric_unit is None:
            untyped_nodes.append(node)
            continue
        eff_dir = _resolve_node_direction(
            node,
            campaign_metric_name=campaign_metric_name,
            campaign_unit=campaign_unit,
            campaign_direction=campaign_direction,
        )
        if eff_dir is None:
            untyped_direction_nodes.append(node)
            continue
        key: _ComparableKey = (
            node.metric_name,
            node.metric_unit,
            eff_dir,
            node.workload_tag,
            node.evidence_scope,
        )
        grouped.setdefault(key, []).append(node)

    comparable_groups_count = len(grouped)
    distinct_unit_labels: set[str] = {
        node.metric_unit for node in candidates if node.metric_unit is not None
    }
    if untyped_nodes:
        distinct_unit_labels.add("untyped_legacy")
    if untyped_direction_nodes:
        distinct_unit_labels.add("untyped_direction")
    mixed_metric_units: tuple[str, ...] = (
        tuple(sorted(distinct_unit_labels))
        if untyped_nodes or untyped_direction_nodes or len(distinct_unit_labels) > 1
        else ()
    )

    has_explicit_filter = (
        primary_metric_name is not None
        or primary_metric_unit is not None
        or primary_workload_tag is not None
        or primary_evidence_scope is not None
    )
    selected_key: _ComparableKey | None = None
    if has_explicit_filter:
        matched_keys = [
            key
            for key in grouped
            if (primary_metric_name is None or key[0] == primary_metric_name)
            and (primary_metric_unit is None or key[1] == primary_metric_unit)
            and (primary_workload_tag is None or key[3] == primary_workload_tag)
            and (primary_evidence_scope is None or key[4] == primary_evidence_scope)
        ]
        if len(matched_keys) == 1:
            selected_key = matched_keys[0]
    elif comparable_groups_count == 1 and not untyped_nodes and not untyped_direction_nodes:
        selected_key = next(iter(grouped))
    elif campaign_unit is not None:
        unit_dir_keys = [
            key
            for key in grouped
            if key[1] == campaign_unit
            and (campaign_direction is None or key[2] == campaign_direction)
        ]
        if len(unit_dir_keys) == 1:
            selected_key = unit_dir_keys[0]
        elif len(unit_dir_keys) > 1 and campaign_metric_name is not None:
            name_keys = [key for key in unit_dir_keys if key[0] == campaign_metric_name]
            if len(name_keys) == 1:
                selected_key = name_keys[0]

    if selected_key is None:
        return (None, None, None, None, None, None, None, mixed_metric_units, comparable_groups_count)

    sel_name, sel_unit, sel_dir, sel_wl, sel_scope = selected_key
    best_metric: float | None = None
    best_node_id: str | None = None
    for node in grouped[selected_key]:
        assert node.metric_value is not None
        if best_metric is None or (
            node.metric_value > best_metric
            if sel_dir == "maximize"
            else node.metric_value < best_metric
        ):
            best_metric = node.metric_value
            best_node_id = node.node_id

    return (
        best_metric,
        best_node_id,
        sel_name,
        sel_unit,
        sel_dir,
        sel_wl,
        sel_scope,
        mixed_metric_units,
        comparable_groups_count,
    )


def _highest_promotion_stage(group: Sequence[SearchJournalNode]) -> JournalPromotionStage | None:
    best: JournalPromotionStage | None = None
    best_rank = -1
    for node in group:
        if (
            node.status in ("pruned", "blocked")
            or node.promotion_stage is None
            or node.evidence_scope == "compile_only"
            or node.quarantined_promotion_stage is not None
        ):
            continue
        rank = _PROMOTION_STAGE_RANK[node.promotion_stage]
        if rank > best_rank:
            best_rank = rank
            best = node.promotion_stage
    return best


def _resolve_target_spec_for_frontier(
    *,
    recorded: _TargetSpec,
    requested: _TargetSpec,
    has_critic: bool,
) -> tuple[_TargetSpec, list[str]]:
    rec_name, rec_unit, rec_dir, rec_thresh, rec_wl, rec_scope = recorded
    req_name, req_unit, req_dir, req_thresh, req_wl, req_scope = requested
    blockers: list[str] = []

    if not has_critic:
        eff_spec: _TargetSpec = (
            req_name if req_name is not None else rec_name,
            req_unit if req_unit is not None else rec_unit,
            req_dir if req_dir is not None else rec_dir,
            req_thresh if req_thresh is not None else rec_thresh,
            req_wl if req_wl is not None else rec_wl,
            req_scope if req_scope is not None else rec_scope,
        )
        return eff_spec, blockers

    if rec_name is not None and req_name is not None and req_name != rec_name:
        eff_name: str | None = rec_name
        blockers.append(
            f"explicit_target_weakening_requires_fresh_critic:metric_name:{rec_name}->{req_name}"
        )
    else:
        eff_name = req_name if req_name is not None else rec_name

    if rec_unit is not None and req_unit is not None and req_unit != rec_unit:
        eff_unit: str | None = rec_unit
        blockers.append(
            f"explicit_target_weakening_requires_fresh_critic:unit:{rec_unit}->{req_unit}"
        )
    else:
        eff_unit = req_unit if req_unit is not None else rec_unit

    if rec_dir is not None and req_dir is not None and req_dir != rec_dir:
        eff_dir: MetricDirection | None = rec_dir
        blockers.append(
            f"explicit_target_weakening_requires_fresh_critic:direction:{rec_dir}->{req_dir}"
        )
    else:
        eff_dir = req_dir if req_dir is not None else rec_dir

    if rec_wl is not None and req_wl is not None and req_wl != rec_wl:
        eff_wl: str | None = rec_wl
        blockers.append(
            f"explicit_target_weakening_requires_fresh_critic:workload_tag:{rec_wl}->{req_wl}"
        )
    else:
        eff_wl = req_wl if req_wl is not None else rec_wl

    if rec_scope is not None and req_scope is not None:
        if _SERVING_SCOPE_STRICTNESS[req_scope] < _SERVING_SCOPE_STRICTNESS[rec_scope]:
            eff_scope: JournalEvidenceScope | None = rec_scope
            blockers.append(
                f"explicit_target_weakening_requires_fresh_critic:"
                f"evidence_scope:{rec_scope}->{req_scope}"
            )
        else:
            eff_scope = req_scope
    else:
        eff_scope = req_scope if req_scope is not None else rec_scope

    if rec_thresh is not None and req_thresh is not None:
        weakened = (
            (eff_dir == "minimize" and req_thresh > rec_thresh + 1e-12)
            or (eff_dir == "maximize" and req_thresh < rec_thresh - 1e-12)
            or (eff_dir is None and abs(req_thresh - rec_thresh) > 1e-12)
        )
        if weakened:
            eff_thresh: float | None = rec_thresh
            blockers.append(
                f"explicit_target_weakening_requires_fresh_critic:"
                f"threshold:{rec_thresh}->{req_thresh}"
            )
        else:
            eff_thresh = req_thresh
    else:
        eff_thresh = req_thresh if req_thresh is not None else rec_thresh

    return (eff_name, eff_unit, eff_dir, eff_thresh, eff_wl, eff_scope), blockers


def _evaluate_explicit_target_blocker(
    nodes: Sequence[SearchJournalNode],
    *,
    effective_spec: _TargetSpec,
    recorded_spec: _TargetSpec,
    critic_goal_mode: GoalMode,
    campaign_metric_name: str | None,
    campaign_unit: str | None,
    campaign_direction: MetricDirection | None,
) -> str | None:
    eff_name, eff_unit, eff_dir, eff_thresh, eff_wl, eff_scope = effective_spec
    _, rec_unit, rec_dir, rec_thresh, _, _ = recorded_spec
    critic_spec_complete = (
        rec_thresh is not None and rec_unit is not None and rec_dir is not None
    )
    eff_spec_complete = (
        eff_thresh is not None and eff_unit is not None and eff_dir is not None
    )
    if (critic_goal_mode == "explicit_target" and not critic_spec_complete) or not eff_spec_complete:
        return "missing_explicit_target_spec"
    assert eff_unit is not None and eff_dir is not None and eff_thresh is not None

    matching_values: list[float] = []
    for node in nodes:
        if node.quarantined_promotion_stage is not None:
            continue
        if node.status != "supported":
            continue
        if node.evidence_scope not in _SERVING_EVIDENCE_SCOPES:
            continue
        if eff_scope is not None and node.evidence_scope != eff_scope:
            continue
        if node.metric_value is None or not math.isfinite(node.metric_value):
            continue
        if node.metric_unit != eff_unit:
            continue
        node_dir = _resolve_node_direction(
            node,
            campaign_metric_name=campaign_metric_name,
            campaign_unit=campaign_unit,
            campaign_direction=campaign_direction,
        )
        if node_dir != eff_dir:
            continue
        if eff_name is not None and node.metric_name != eff_name:
            continue
        if eff_wl is not None and node.workload_tag != eff_wl:
            continue
        matching_values.append(node.metric_value)

    if not matching_values:
        return "missing_explicit_target_evidence"

    best = min(matching_values) if eff_dir == "minimize" else max(matching_values)
    met = best <= eff_thresh if eff_dir == "minimize" else best >= eff_thresh
    if not met:
        return f"explicit_target_not_met:{best}vs{eff_thresh}"
    return None


class SearchJournal:
    """Campaign-scoped multi-island hypothesis & critic journal in SQLite."""

    def __init__(self, ledger: ExperimentLedger, campaign_id: str) -> None:
        self.ledger = ledger
        self.campaign_id = validate_artifact_id(campaign_id)

    def _ensure_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(_CREATE_JOURNAL_META)
        meta_cols = _table_columns(conn, "search_journal_meta")
        for col_name, col_def in _META_OPTIONAL_COLUMN_DEFS:
            if col_name not in meta_cols:
                conn.execute(f"ALTER TABLE search_journal_meta ADD COLUMN {col_def}")

        conn.execute(_CREATE_JOURNAL_NODES)
        node_cols = _table_columns(conn, "search_journal_nodes")
        for col_name, col_def in _NODE_OPTIONAL_COLUMN_DEFS:
            if col_name not in node_cols:
                conn.execute(f"ALTER TABLE search_journal_nodes ADD COLUMN {col_def}")

        conn.execute(_create_critics_sql("search_journal_critics"))
        critic_cols = _table_columns(conn, "search_journal_critics")
        critic_ddl = _table_ddl(conn, "search_journal_critics")
        if "stop_interrupted" not in critic_ddl or "goal_mode" not in critic_cols:
            ratio_expr = "achieved_ceiling_ratio" if "achieved_ceiling_ratio" in critic_cols else "NULL"
            wave_expr = "profile_wave" if "profile_wave" in critic_cols else "NULL"
            goal_expr = "COALESCE(goal_mode, 'ceiling_ratio')" if "goal_mode" in critic_cols else "'ceiling_ratio'"
            rev_expr = "reviewed_journal_rev" if "reviewed_journal_rev" in critic_cols else "NULL"
            int_expr = "interrupted_node_ids_json" if "interrupted_node_ids_json" in critic_cols else "NULL"
            target_expr = "ceiling_target_ratio" if "ceiling_target_ratio" in critic_cols else "NULL"
            t_name_expr = "target_metric_name" if "target_metric_name" in critic_cols else "NULL"
            t_unit_expr = "target_metric_unit" if "target_metric_unit" in critic_cols else "NULL"
            t_dir_expr = "target_metric_direction" if "target_metric_direction" in critic_cols else "NULL"
            t_thresh_expr = "target_threshold" if "target_threshold" in critic_cols else "NULL"
            t_wl_expr = "target_workload_tag" if "target_workload_tag" in critic_cols else "NULL"
            t_scope_expr = "target_evidence_scope" if "target_evidence_scope" in critic_cols else "NULL"
            conn.execute("DROP TABLE IF EXISTS search_journal_critics__migrating")
            conn.execute(_create_critics_sql("search_journal_critics__migrating"))
            conn.execute(
                f"""
                INSERT INTO search_journal_critics__migrating (
                    campaign_id, review_id, verdict, summary, gaps_json,
                    created_at_utc, achieved_ceiling_ratio, profile_wave, goal_mode,
                    reviewed_journal_rev, interrupted_node_ids_json, ceiling_target_ratio,
                    target_metric_name, target_metric_unit, target_metric_direction,
                    target_threshold, target_workload_tag, target_evidence_scope
                )
                SELECT campaign_id, review_id, verdict, summary, gaps_json,
                       created_at_utc, {ratio_expr}, {wave_expr}, {goal_expr},
                       {rev_expr}, {int_expr}, {target_expr},
                       {t_name_expr}, {t_unit_expr}, {t_dir_expr},
                       {t_thresh_expr}, {t_wl_expr}, {t_scope_expr}
                FROM search_journal_critics
                ORDER BY rowid
                """
            )
            conn.execute("DROP TABLE search_journal_critics")
            conn.execute("ALTER TABLE search_journal_critics__migrating RENAME TO search_journal_critics")
        else:
            for col_name, col_def in _CRITIC_OPTIONAL_COLUMN_DEFS:
                if col_name not in critic_cols:
                    conn.execute(f"ALTER TABLE search_journal_critics ADD COLUMN {col_def}")

    def _current_journal_rev(self, conn: sqlite3.Connection) -> int:
        meta_rev = 0
        if _table_exists(conn, "search_journal_meta"):
            meta_cols = _table_columns(conn, "search_journal_meta")
            if "journal_rev" in meta_cols:
                row = conn.execute(
                    "SELECT journal_rev FROM search_journal_meta WHERE campaign_id = ?",
                    (self.campaign_id,),
                ).fetchone()
                if row is not None and row[0] is not None:
                    meta_rev = int(row[0])
        node_max = 0
        if _table_exists(conn, "search_journal_nodes"):
            node_cols = _table_columns(conn, "search_journal_nodes")
            if "updated_rev" in node_cols:
                node_max_row = conn.execute(
                    "SELECT MAX(updated_rev) FROM search_journal_nodes WHERE campaign_id = ?",
                    (self.campaign_id,),
                ).fetchone()
                if node_max_row is not None and node_max_row[0] is not None:
                    node_max = int(node_max_row[0])
        critic_max = 0
        if _table_exists(conn, "search_journal_critics"):
            critic_cols = _table_columns(conn, "search_journal_critics")
            if "reviewed_journal_rev" in critic_cols:
                critic_max_row = conn.execute(
                    "SELECT MAX(reviewed_journal_rev) FROM search_journal_critics WHERE campaign_id = ?",
                    (self.campaign_id,),
                ).fetchone()
                if critic_max_row is not None and critic_max_row[0] is not None:
                    critic_max = int(critic_max_row[0])
        contrast_max = 0
        for extra_table in ("factor_contrasts", "serving_ab_rollbacks"):
            if _table_exists(conn, extra_table):
                extra_cols = _table_columns(conn, extra_table)
                if "bound_journal_rev" in extra_cols:
                    extra_row = conn.execute(
                        f"SELECT MAX(bound_journal_rev) FROM {extra_table} WHERE campaign_id = ?",
                        (self.campaign_id,),
                    ).fetchone()
                    if extra_row is not None and extra_row[0] is not None:
                        contrast_max = max(contrast_max, int(extra_row[0]))
        return max(0, meta_rev, node_max, critic_max, contrast_max)

    def _next_journal_rev(self, conn: sqlite3.Connection) -> int:
        new_rev = self._current_journal_rev(conn) + 1
        existing = conn.execute(
            "SELECT 1 FROM search_journal_meta WHERE campaign_id = ?",
            (self.campaign_id,),
        ).fetchone()
        if existing is not None:
            conn.execute(
                "UPDATE search_journal_meta SET journal_rev = ? WHERE campaign_id = ?",
                (new_rev, self.campaign_id),
            )
        else:
            conn.execute(
                "INSERT INTO search_journal_meta (campaign_id, journal_rev) VALUES (?, ?)",
                (self.campaign_id, new_rev),
            )
        return new_rev

    def add_node(
        self,
        *,
        node_id: str,
        island: str,
        layer: JournalLayer,
        hypothesis: str,
        status: JournalNodeStatus = "open",
        parent_node_id: str | None = None,
        premises: Sequence[str] = (),
        metric_value: float | None = None,
        prune_reason: str | None = None,
        note: str = "",
        metric_name: str | None = None,
        metric_unit: str | None = None,
        metric_direction: MetricDirection | None = None,
        workload_tag: str | None = None,
        evidence_scope: JournalEvidenceScope | None = None,
        promotion_stage: JournalPromotionStage | None = None,
        owner_role: JournalOwnerRole | None = None,
        evidence_run_id: str | None = None,
    ) -> SearchJournalNode:
        clean_node = validate_artifact_id(node_id)
        clean_island = _clean_label(island, "island")
        clean_parent = None if parent_node_id is None else validate_artifact_id(parent_node_id)
        if clean_parent == clean_node:
            raise ValueError("parent_node_id cannot equal node_id")
        clean_premises = _clean_texts(premises, "premise")
        clean_metric = _validate_optional_finite_float(metric_value, "metric_value")
        draft = SearchJournalNode(
            campaign_id=self.campaign_id,
            node_id=clean_node,
            island=clean_island,
            layer=layer,
            hypothesis=hypothesis.strip(),
            status=status,
            parent_node_id=clean_parent,
            premises=clean_premises,
            invalidated_premises=(),
            metric_value=clean_metric,
            prune_reason=prune_reason.strip() if prune_reason else None,
            note=note.strip(),
            created_at_utc="",
            updated_at_utc="",
            metric_name=_clean_optional_label(metric_name, "metric_name"),
            metric_unit=_clean_optional_label(metric_unit, "metric_unit"),
            metric_direction=metric_direction,
            workload_tag=_clean_optional_label(workload_tag, "workload_tag"),
            evidence_scope=evidence_scope,
            promotion_stage=promotion_stage,
            owner_role=owner_role,
            evidence_run_id=_clean_optional_label(evidence_run_id, "evidence_run_id"),
            updated_rev=None,
        )
        with self.ledger._connect(create=True, readonly=False) as conn:
            assert conn is not None
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                existing = conn.execute(
                    "SELECT 1 FROM search_journal_nodes WHERE campaign_id = ? AND node_id = ?",
                    (self.campaign_id, clean_node),
                ).fetchone()
                if existing is not None:
                    raise PreconditionError(
                        "JOURNAL_NODE_EXISTS",
                        f"Journal node {clean_node!r} already exists in campaign {self.campaign_id!r}.",
                        "Use `mindie-agent exp journal update` to modify an existing node.",
                    )
                if clean_parent is not None:
                    parent_row = conn.execute(
                        "SELECT 1 FROM search_journal_nodes WHERE campaign_id = ? AND node_id = ?",
                        (self.campaign_id, clean_parent),
                    ).fetchone()
                    if parent_row is None:
                        raise PreconditionError(
                            "JOURNAL_PARENT_NOT_FOUND",
                            f"Parent node {clean_parent!r} does not exist in campaign {self.campaign_id!r}.",
                            "Add the parent node first or omit --parent.",
                        )
                now = _utc_now()
                rev = self._next_journal_rev(conn)
                node = replace(draft, created_at_utc=now, updated_at_utc=now, updated_rev=rev)
                conn.execute(
                    """
                    INSERT INTO search_journal_nodes (
                        campaign_id, node_id, island, layer, hypothesis, status,
                        parent_node_id, premises_json, invalidated_premises_json,
                        metric_value, prune_reason, note, created_at_utc, updated_at_utc,
                        metric_name, metric_unit, metric_direction, workload_tag,
                        evidence_scope, promotion_stage, owner_role, evidence_run_id,
                        updated_rev
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node.campaign_id,
                        node.node_id,
                        node.island,
                        node.layer,
                        node.hypothesis,
                        node.status,
                        node.parent_node_id,
                        json.dumps(list(node.premises)),
                        json.dumps(list(node.invalidated_premises)),
                        node.metric_value,
                        node.prune_reason,
                        node.note,
                        node.created_at_utc,
                        node.updated_at_utc,
                        node.metric_name,
                        node.metric_unit,
                        node.metric_direction,
                        node.workload_tag,
                        node.evidence_scope,
                        node.promotion_stage,
                        node.owner_role,
                        node.evidence_run_id,
                        node.updated_rev,
                    ),
                )
        return node

    def update_node(
        self,
        *,
        node_id: str,
        status: JournalNodeStatus | None = None,
        metric_value: float | None = None,
        premises: Sequence[str] | None = None,
        prune_reason: str | None = None,
        note: str | None = None,
        metric_name: str | None = None,
        metric_unit: str | None = None,
        metric_direction: MetricDirection | None = None,
        workload_tag: str | None = None,
        evidence_scope: JournalEvidenceScope | None = None,
        promotion_stage: JournalPromotionStage | None = None,
        owner_role: JournalOwnerRole | None = None,
        evidence_run_id: str | None = None,
        expected_journal_rev: int | None = None,
    ) -> SearchJournalNode:
        clean_node = validate_artifact_id(node_id)
        clean_metric = _validate_optional_finite_float(metric_value, "metric_value")
        clean_metric_name = _clean_optional_label(metric_name, "metric_name")
        clean_metric_unit = _clean_optional_label(metric_unit, "metric_unit")
        clean_workload_tag = _clean_optional_label(workload_tag, "workload_tag")
        clean_evidence_run_id = _clean_optional_label(evidence_run_id, "evidence_run_id")
        clean_expected_rev = _validate_optional_nonneg_int(
            expected_journal_rev, "expected_journal_rev"
        )
        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                current_rev = self._current_journal_rev(conn)
                if clean_expected_rev is not None and current_rev != clean_expected_rev:
                    raise PreconditionError(
                        "STALE_JOURNAL_REVISION",
                        f"stale_journal_rev: expected {clean_expected_rev}, current {current_rev}",
                        "Refresh journal_rev from `mindie exp journal frontier` and retry.",
                    )
                select_cols = _node_select_columns(conn)
                row = conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM search_journal_nodes
                    WHERE campaign_id = ? AND node_id = ?
                    """,
                    (self.campaign_id, clean_node),
                ).fetchone()
                if row is None:
                    raise PreconditionError(
                        "JOURNAL_NODE_NOT_FOUND",
                        f"Journal node {clean_node!r} not found in campaign {self.campaign_id!r}.",
                        "Inspect nodes with `mindie-agent exp journal list`.",
                    )
                prev = _row_to_node(row)
                merged_premises = (
                    _clean_texts((*prev.premises, *premises), "premise")
                    if premises
                    else prev.premises
                )
                metric_meaning_changed = (
                    (clean_metric_name is not None and clean_metric_name != prev.metric_name)
                    or (clean_metric_unit is not None and clean_metric_unit != prev.metric_unit)
                    or (metric_direction is not None and metric_direction != prev.metric_direction)
                    or (clean_workload_tag is not None and clean_workload_tag != prev.workload_tag)
                    or (evidence_scope is not None and evidence_scope != prev.evidence_scope)
                )
                has_fresh_measurement = (
                    clean_metric is not None or clean_evidence_run_id is not None
                )
                resolved_scope = prev.evidence_scope if evidence_scope is None else evidence_scope
                resolved_metric = (
                    clean_metric
                    if clean_metric is not None
                    else (None if metric_meaning_changed else prev.metric_value)
                )
                resolved_run_id = (
                    clean_evidence_run_id
                    if clean_evidence_run_id is not None
                    else (None if metric_meaning_changed else prev.evidence_run_id)
                )
                is_repairing_quarantine = (
                    prev.quarantined_promotion_stage is not None
                    and (promotion_stage is not None or evidence_scope is not None)
                )
                resolved_quarantined: JournalPromotionStage | None = (
                    None if is_repairing_quarantine else prev.quarantined_promotion_stage
                )
                if promotion_stage is not None:
                    if (
                        metric_meaning_changed
                        and promotion_stage in JOURNAL_EMPIRICAL_PROMOTION_STAGES
                        and not has_fresh_measurement
                    ):
                        raise ValueError(
                            f"Cannot claim empirical promotion_stage={promotion_stage!r} when "
                            "changing evidence meaning without fresh metric_value or evidence_run_id"
                        )
                    resolved_promotion_stage: JournalPromotionStage | None = promotion_stage
                elif (
                    resolved_scope == "compile_only"
                    and prev.promotion_stage in JOURNAL_EMPIRICAL_PROMOTION_STAGES
                ):
                    resolved_promotion_stage = prev.promotion_stage
                elif metric_meaning_changed:
                    resolved_promotion_stage = None
                else:
                    resolved_promotion_stage = prev.promotion_stage
                now = _utc_now()
                candidate_updated = replace(
                    prev,
                    status=prev.status if status is None else status,
                    premises=merged_premises,
                    metric_value=resolved_metric,
                    prune_reason=prev.prune_reason if prune_reason is None else prune_reason.strip(),
                    note=prev.note if note is None else note.strip(),
                    updated_at_utc=now,
                    metric_name=prev.metric_name if clean_metric_name is None else clean_metric_name,
                    metric_unit=prev.metric_unit if clean_metric_unit is None else clean_metric_unit,
                    metric_direction=(
                        prev.metric_direction if metric_direction is None else metric_direction
                    ),
                    workload_tag=(
                        prev.workload_tag if clean_workload_tag is None else clean_workload_tag
                    ),
                    evidence_scope=resolved_scope,
                    promotion_stage=resolved_promotion_stage,
                    owner_role=prev.owner_role if owner_role is None else owner_role,
                    evidence_run_id=resolved_run_id,
                    quarantined_promotion_stage=resolved_quarantined,
                )
                rev = self._next_journal_rev(conn)
                updated = replace(candidate_updated, updated_rev=rev)
                db_promotion_stage = (
                    updated.quarantined_promotion_stage
                    if updated.quarantined_promotion_stage is not None
                    else updated.promotion_stage
                )
                conn.execute(
                    """
                    UPDATE search_journal_nodes
                    SET status = ?, premises_json = ?, metric_value = ?,
                        prune_reason = ?, note = ?, updated_at_utc = ?,
                        metric_name = ?, metric_unit = ?, metric_direction = ?,
                        workload_tag = ?, evidence_scope = ?, promotion_stage = ?,
                        owner_role = ?, evidence_run_id = ?, updated_rev = ?
                    WHERE campaign_id = ? AND node_id = ?
                    """,
                    (
                        updated.status,
                        json.dumps(list(updated.premises)),
                        updated.metric_value,
                        updated.prune_reason,
                        updated.note,
                        updated.updated_at_utc,
                        updated.metric_name,
                        updated.metric_unit,
                        updated.metric_direction,
                        updated.workload_tag,
                        updated.evidence_scope,
                        db_promotion_stage,
                        updated.owner_role,
                        updated.evidence_run_id,
                        updated.updated_rev,
                        self.campaign_id,
                        clean_node,
                    ),
                )
        return updated

    def invalidate_premise(self, *, premise_query: str, reason: str) -> PremiseInvalidationReceipt:
        query = premise_query.strip()
        clean_reason = reason.strip()
        if not query or not clean_reason:
            raise ValueError("Both --premise and --reason must be non-empty")
        needle = query.lower()
        reopened: list[SearchJournalNode] = []
        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                now = _utc_now()
                select_cols = _node_select_columns(conn)
                rows = conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM search_journal_nodes
                    WHERE campaign_id = ? AND status IN ('pruned', 'blocked')
                    ORDER BY created_at_utc, node_id
                    """,
                    (self.campaign_id,),
                ).fetchall()
                matched_updates: list[tuple[SearchJournalNode, tuple[str, ...], str]] = []
                for row in rows:
                    node = _row_to_node(row)
                    matched = [p for p in node.premises if needle in p.lower()]
                    reason_hit = node.prune_reason is not None and needle in node.prune_reason.lower()
                    if not matched and not reason_hit:
                        continue
                    record_entry = f"{query} -> {clean_reason}"
                    inv = _clean_texts((*node.invalidated_premises, *matched, record_entry), "invalidated")
                    new_note = f"{node.note} | Reopened: {clean_reason}".strip(" |")
                    matched_updates.append((node, inv, new_note))
                if matched_updates:
                    rev = self._next_journal_rev(conn)
                    for node, inv, new_note in matched_updates:
                        revived = replace(
                            node,
                            status="reopened",
                            invalidated_premises=inv,
                            note=new_note,
                            updated_at_utc=now,
                            updated_rev=rev,
                        )
                        conn.execute(
                            """
                            UPDATE search_journal_nodes
                            SET status = ?, invalidated_premises_json = ?, note = ?,
                                updated_at_utc = ?, updated_rev = ?
                            WHERE campaign_id = ? AND node_id = ?
                            """,
                            (
                                revived.status,
                                json.dumps(list(revived.invalidated_premises)),
                                revived.note,
                                revived.updated_at_utc,
                                revived.updated_rev,
                                self.campaign_id,
                                revived.node_id,
                            ),
                        )
                        reopened.append(revived)
        islands = tuple(sorted({node.island for node in reopened}))
        return PremiseInvalidationReceipt(
            campaign_id=self.campaign_id,
            premise_query=query,
            reason=clean_reason,
            reopened_nodes=tuple(reopened),
            reopened_islands=islands,
        )

    def record_critic(
        self,
        *,
        verdict: CriticVerdict,
        summary: str,
        gaps: Sequence[str] = (),
        achieved_ceiling_ratio: float | None = None,
        profile_wave: int | None = None,
        goal_mode: GoalMode = "ceiling_ratio",
        ceiling_target_ratio: float | None = None,
        target_metric_name: str | None = None,
        target_metric_unit: str | None = None,
        target_metric_direction: MetricDirection | None = None,
        target_threshold: float | None = None,
        target_workload_tag: str | None = None,
        target_evidence_scope: JournalEvidenceScope | None = None,
        expected_journal_rev: int | None = None,
    ) -> CriticReview:
        clean_gaps = _clean_texts(gaps, "gap")
        clean_target = _validate_optional_ceiling_target(ceiling_target_ratio)
        clean_t_name = _clean_optional_label(target_metric_name, "target_metric_name")
        clean_t_unit = _clean_optional_label(target_metric_unit, "target_metric_unit")
        clean_t_wl = _clean_optional_label(target_workload_tag, "target_workload_tag")
        clean_t_thresh = _validate_optional_finite_float(target_threshold, "target_threshold")
        clean_t_scope = _validate_optional_serving_scope(target_evidence_scope)
        clean_expected_rev = _validate_optional_nonneg_int(
            expected_journal_rev, "expected_journal_rev"
        )
        draft = CriticReview(
            campaign_id=self.campaign_id,
            review_id=f"critic-{uuid.uuid4().hex[:12]}",
            verdict=verdict,
            summary=summary.strip(),
            gaps=clean_gaps,
            created_at_utc="",
            achieved_ceiling_ratio=achieved_ceiling_ratio,
            profile_wave=profile_wave,
            goal_mode=goal_mode,
            reviewed_journal_rev=None,
            interrupted_node_ids=(),
            ceiling_target_ratio=clean_target,
            target_metric_name=clean_t_name,
            target_metric_unit=clean_t_unit,
            target_metric_direction=target_metric_direction,
            target_threshold=clean_t_thresh,
            target_workload_tag=clean_t_wl,
            target_evidence_scope=clean_t_scope,
        )
        with self.ledger._connect(create=True, readonly=False) as conn:
            assert conn is not None
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                current_rev = self._current_journal_rev(conn)
                if clean_expected_rev is not None and current_rev != clean_expected_rev:
                    raise ValueError(
                        f"stale_critic_revision: expected {clean_expected_rev}, current {current_rev}"
                    )
                now = _utc_now()
                meta_row = conn.execute(
                    """
                    SELECT ceiling_target_ratio, target_metric_name, target_metric_unit,
                           target_metric_direction, target_threshold, target_workload_tag,
                           target_evidence_scope
                    FROM search_journal_meta
                    WHERE campaign_id = ?
                    """,
                    (self.campaign_id,),
                ).fetchone()
                meta_target = _coerce_optional_float(meta_row[0]) if meta_row is not None else None
                meta_t_name = (
                    None if meta_row is None or meta_row[1] is None else str(meta_row[1])
                )
                meta_t_unit = (
                    None if meta_row is None or meta_row[2] is None else str(meta_row[2])
                )
                meta_t_dir = (
                    _coerce_optional_direction(meta_row[3]) if meta_row is not None else None
                )
                meta_t_thresh = (
                    _coerce_optional_float(meta_row[4]) if meta_row is not None else None
                )
                meta_t_wl = (
                    None if meta_row is None or meta_row[5] is None else str(meta_row[5])
                )
                meta_t_scope = (
                    _coerce_optional_serving_scope(meta_row[6]) if meta_row is not None else None
                )
                resolved_target = (
                    clean_target
                    if clean_target is not None
                    else (meta_target if meta_target is not None else DEFAULT_CEILING_CONVERGENCE_RATIO)
                )
                any_target_supplied = any(
                    val is not None
                    for val in (
                        clean_t_name,
                        clean_t_unit,
                        target_metric_direction,
                        clean_t_thresh,
                        clean_t_wl,
                        clean_t_scope,
                    )
                )
                if any_target_supplied:
                    switched_metric = (
                        (clean_t_unit is not None and meta_t_unit is not None and clean_t_unit != meta_t_unit)
                        or (
                            target_metric_direction is not None
                            and meta_t_dir is not None
                            and target_metric_direction != meta_t_dir
                        )
                        or (
                            clean_t_name is not None
                            and meta_t_name is not None
                            and clean_t_name != meta_t_name
                        )
                    )
                    if switched_metric:
                        res_t_name = clean_t_name
                        res_t_unit = clean_t_unit
                        res_t_dir = target_metric_direction
                        res_t_thresh = clean_t_thresh
                        res_t_wl = clean_t_wl
                        res_t_scope = clean_t_scope
                    else:
                        res_t_name = clean_t_name if clean_t_name is not None else meta_t_name
                        res_t_unit = clean_t_unit if clean_t_unit is not None else meta_t_unit
                        res_t_dir = (
                            target_metric_direction
                            if target_metric_direction is not None
                            else meta_t_dir
                        )
                        res_t_thresh = (
                            clean_t_thresh if clean_t_thresh is not None else meta_t_thresh
                        )
                        res_t_wl = clean_t_wl if clean_t_wl is not None else meta_t_wl
                        res_t_scope = clean_t_scope if clean_t_scope is not None else meta_t_scope
                    next_meta_target: _TargetSpec = (
                        res_t_name,
                        res_t_unit,
                        res_t_dir,
                        res_t_thresh,
                        res_t_wl,
                        res_t_scope,
                    )
                elif draft.goal_mode == "explicit_target":
                    res_t_name = meta_t_name
                    res_t_unit = meta_t_unit
                    res_t_dir = meta_t_dir
                    res_t_thresh = meta_t_thresh
                    res_t_wl = meta_t_wl
                    res_t_scope = meta_t_scope
                    next_meta_target = (
                        meta_t_name,
                        meta_t_unit,
                        meta_t_dir,
                        meta_t_thresh,
                        meta_t_wl,
                        meta_t_scope,
                    )
                else:
                    res_t_name = None
                    res_t_unit = None
                    res_t_dir = None
                    res_t_thresh = None
                    res_t_wl = None
                    res_t_scope = None
                    next_meta_target = (
                        meta_t_name,
                        meta_t_unit,
                        meta_t_dir,
                        meta_t_thresh,
                        meta_t_wl,
                        meta_t_scope,
                    )

                if meta_row is not None:
                    conn.execute(
                        """
                        UPDATE search_journal_meta
                        SET journal_rev = ?, goal_mode = ?, ceiling_target_ratio = ?,
                            target_metric_name = ?, target_metric_unit = ?,
                            target_metric_direction = ?, target_threshold = ?,
                            target_workload_tag = ?, target_evidence_scope = ?
                        WHERE campaign_id = ?
                        """,
                        (
                            current_rev,
                            draft.goal_mode,
                            resolved_target,
                            next_meta_target[0],
                            next_meta_target[1],
                            next_meta_target[2],
                            next_meta_target[3],
                            next_meta_target[4],
                            next_meta_target[5],
                            self.campaign_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO search_journal_meta (
                            campaign_id, journal_rev, goal_mode, ceiling_target_ratio,
                            target_metric_name, target_metric_unit, target_metric_direction,
                            target_threshold, target_workload_tag, target_evidence_scope
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            self.campaign_id,
                            current_rev,
                            draft.goal_mode,
                            resolved_target,
                            next_meta_target[0],
                            next_meta_target[1],
                            next_meta_target[2],
                            next_meta_target[3],
                            next_meta_target[4],
                            next_meta_target[5],
                        ),
                    )
                interrupted_ids: tuple[str, ...] = ()
                interrupted_json: str | None = None
                if verdict == "stop_interrupted":
                    active_rows = conn.execute(
                        """
                        SELECT node_id
                        FROM search_journal_nodes
                        WHERE campaign_id = ? AND status = 'active'
                        ORDER BY created_at_utc, node_id
                        """,
                        (self.campaign_id,),
                    ).fetchall()
                    interrupted_ids = tuple(str(r[0]) for r in active_rows)
                    interrupted_json = json.dumps(list(interrupted_ids))
                review = replace(
                    draft,
                    created_at_utc=now,
                    reviewed_journal_rev=current_rev,
                    interrupted_node_ids=interrupted_ids,
                    ceiling_target_ratio=resolved_target,
                    target_metric_name=res_t_name,
                    target_metric_unit=res_t_unit,
                    target_metric_direction=res_t_dir,
                    target_threshold=res_t_thresh,
                    target_workload_tag=res_t_wl,
                    target_evidence_scope=res_t_scope,
                )
                conn.execute(
                    """
                    INSERT INTO search_journal_critics (
                        campaign_id, review_id, verdict, summary, gaps_json,
                        created_at_utc, achieved_ceiling_ratio, profile_wave, goal_mode,
                        reviewed_journal_rev, interrupted_node_ids_json, ceiling_target_ratio,
                        target_metric_name, target_metric_unit, target_metric_direction,
                        target_threshold, target_workload_tag, target_evidence_scope
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        review.campaign_id,
                        review.review_id,
                        review.verdict,
                        review.summary,
                        json.dumps(list(review.gaps)),
                        review.created_at_utc,
                        review.achieved_ceiling_ratio,
                        review.profile_wave,
                        review.goal_mode,
                        review.reviewed_journal_rev,
                        interrupted_json,
                        review.ceiling_target_ratio,
                        review.target_metric_name,
                        review.target_metric_unit,
                        review.target_metric_direction,
                        review.target_threshold,
                        review.target_workload_tag,
                        review.target_evidence_scope,
                    ),
                )
        return review

    def list_nodes(
        self, *, island: str | None = None, status: JournalNodeStatus | None = None,
    ) -> tuple[SearchJournalNode, ...]:
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None or not _table_exists(conn, "search_journal_nodes"):
                return ()
            select_cols = _node_select_columns(conn)
            clauses = ["campaign_id = ?"]
            params: list[object] = [self.campaign_id]
            if island is not None:
                clauses.append("island = ?")
                params.append(island.strip())
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            rows = conn.execute(
                f"""
                SELECT {select_cols}
                FROM search_journal_nodes
                WHERE {' AND '.join(clauses)}
                ORDER BY created_at_utc, node_id
                """,
                params,
            ).fetchall()
            return tuple(_row_to_node(r) for r in rows)

    def frontier(
        self,
        *,
        direction: MetricDirection = "maximize",
        ceiling_target_ratio: float | None = None,
        primary_metric_unit: str | None = None,
        primary_workload_tag: str | None = None,
        primary_metric_name: str | None = None,
        primary_evidence_scope: JournalEvidenceScope | None = None,
        goal_mode: GoalMode | None = None,
        target_metric_name: str | None = None,
        target_metric_unit: str | None = None,
        target_metric_direction: MetricDirection | None = None,
        target_threshold: float | None = None,
        target_workload_tag: str | None = None,
        target_evidence_scope: JournalEvidenceScope | None = None,
    ) -> SearchFrontier:
        if direction not in METRIC_DIRECTIONS:
            raise ValueError(f"Unknown metric direction: {direction!r}")
        clean_requested_target = _validate_optional_ceiling_target(ceiling_target_ratio)
        if goal_mode is not None and goal_mode not in GOAL_MODES:
            raise ValueError(f"Unknown goal mode: {goal_mode!r}")
        if (
            primary_evidence_scope is not None
            and primary_evidence_scope not in JOURNAL_EVIDENCE_SCOPES
        ):
            raise ValueError(f"Unknown evidence scope: {primary_evidence_scope!r}")
        if (
            target_metric_direction is not None
            and target_metric_direction not in METRIC_DIRECTIONS
        ):
            raise ValueError(f"Unknown target_metric_direction: {target_metric_direction!r}")
        clean_primary_name = _clean_optional_label(primary_metric_name, "primary_metric_name")
        clean_primary_unit = _clean_optional_label(primary_metric_unit, "primary_metric_unit")
        clean_primary_workload = _clean_optional_label(primary_workload_tag, "primary_workload_tag")
        clean_req_t_name = _clean_optional_label(target_metric_name, "target_metric_name")
        clean_req_t_unit = _clean_optional_label(target_metric_unit, "target_metric_unit")
        clean_req_t_wl = _clean_optional_label(target_workload_tag, "target_workload_tag")
        clean_req_t_thresh = _validate_optional_finite_float(target_threshold, "target_threshold")
        clean_req_t_scope = _validate_optional_serving_scope(target_evidence_scope)

        nodes: tuple[SearchJournalNode, ...] = ()
        latest_critic: CriticReview | None = None
        has_persisted_interrupted = False
        snapshot_journal_rev = 0
        campaign_metric_name: str | None = None
        campaign_unit: str | None = None
        campaign_direction: MetricDirection | None = None
        meta_goal_mode: GoalMode | None = None
        meta_ceiling_target: float | None = None
        meta_target_spec: _TargetSpec = (None, None, None, None, None, None)
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is not None:
                with transaction(conn, mode="DEFERRED"):
                    snapshot_journal_rev = self._current_journal_rev(conn)
                    if _table_exists(conn, "campaigns"):
                        camp_cols = _table_columns(conn, "campaigns")
                        if "unit" in camp_cols and "direction" in camp_cols:
                            name_expr = "metric_name" if "metric_name" in camp_cols else "NULL"
                            camp_row = conn.execute(
                                f"SELECT {name_expr}, unit, direction FROM campaigns WHERE campaign_id = ?",
                                (self.campaign_id,),
                            ).fetchone()
                            if camp_row is not None:
                                if camp_row[0] is not None:
                                    raw_name = str(camp_row[0]).strip()
                                    if raw_name:
                                        campaign_metric_name = raw_name
                                if camp_row[1] is not None:
                                    raw_unit = str(camp_row[1]).strip()
                                    if raw_unit and raw_unit != "unspecified":
                                        campaign_unit = raw_unit
                                campaign_direction = _coerce_optional_direction(camp_row[2])
                    if _table_exists(conn, "search_journal_meta"):
                        meta_cols = _table_columns(conn, "search_journal_meta")
                        goal_sel = "goal_mode" if "goal_mode" in meta_cols else "NULL"
                        target_sel = (
                            "ceiling_target_ratio" if "ceiling_target_ratio" in meta_cols else "NULL"
                        )
                        mt_name_sel = (
                            "target_metric_name" if "target_metric_name" in meta_cols else "NULL"
                        )
                        mt_unit_sel = (
                            "target_metric_unit" if "target_metric_unit" in meta_cols else "NULL"
                        )
                        mt_dir_sel = (
                            "target_metric_direction"
                            if "target_metric_direction" in meta_cols
                            else "NULL"
                        )
                        mt_thresh_sel = (
                            "target_threshold" if "target_threshold" in meta_cols else "NULL"
                        )
                        mt_wl_sel = (
                            "target_workload_tag" if "target_workload_tag" in meta_cols else "NULL"
                        )
                        mt_scope_sel = (
                            "target_evidence_scope"
                            if "target_evidence_scope" in meta_cols
                            else "NULL"
                        )
                        meta_row = conn.execute(
                            f"""
                            SELECT {goal_sel}, {target_sel}, {mt_name_sel}, {mt_unit_sel},
                                   {mt_dir_sel}, {mt_thresh_sel}, {mt_wl_sel}, {mt_scope_sel}
                            FROM search_journal_meta
                            WHERE campaign_id = ?
                            """,
                            (self.campaign_id,),
                        ).fetchone()
                        if meta_row is not None:
                            if meta_row[0] is not None:
                                meta_goal_mode = _coerce_goal_mode(meta_row[0])
                            meta_ceiling_target = _coerce_optional_float(meta_row[1])
                            meta_target_spec = (
                                None if meta_row[2] is None else str(meta_row[2]),
                                None if meta_row[3] is None else str(meta_row[3]),
                                _coerce_optional_direction(meta_row[4]),
                                _coerce_optional_float(meta_row[5]),
                                None if meta_row[6] is None else str(meta_row[6]),
                                _coerce_optional_serving_scope(meta_row[7]),
                            )
                    if _table_exists(conn, "search_journal_nodes"):
                        select_cols = _node_select_columns(conn)
                        rows = conn.execute(
                            f"""
                            SELECT {select_cols}
                            FROM search_journal_nodes
                            WHERE campaign_id = ?
                            ORDER BY created_at_utc, node_id
                            """,
                            (self.campaign_id,),
                        ).fetchall()
                        nodes = tuple(_row_to_node(r) for r in rows)
                    if _table_exists(conn, "search_journal_critics"):
                        critic_cols = _table_columns(conn, "search_journal_critics")
                        ratio_expr = (
                            "achieved_ceiling_ratio" if "achieved_ceiling_ratio" in critic_cols else "NULL"
                        )
                        wave_expr = "profile_wave" if "profile_wave" in critic_cols else "NULL"
                        goal_expr = "goal_mode" if "goal_mode" in critic_cols else "'ceiling_ratio'"
                        rev_expr = (
                            "reviewed_journal_rev" if "reviewed_journal_rev" in critic_cols else "NULL"
                        )
                        int_expr = (
                            "interrupted_node_ids_json"
                            if "interrupted_node_ids_json" in critic_cols
                            else "NULL"
                        )
                        target_expr = (
                            "ceiling_target_ratio" if "ceiling_target_ratio" in critic_cols else "NULL"
                        )
                        t_name_expr = (
                            "target_metric_name" if "target_metric_name" in critic_cols else "NULL"
                        )
                        t_unit_expr = (
                            "target_metric_unit" if "target_metric_unit" in critic_cols else "NULL"
                        )
                        t_dir_expr = (
                            "target_metric_direction"
                            if "target_metric_direction" in critic_cols
                            else "NULL"
                        )
                        t_thresh_expr = (
                            "target_threshold" if "target_threshold" in critic_cols else "NULL"
                        )
                        t_wl_expr = (
                            "target_workload_tag" if "target_workload_tag" in critic_cols else "NULL"
                        )
                        t_scope_expr = (
                            "target_evidence_scope"
                            if "target_evidence_scope" in critic_cols
                            else "NULL"
                        )
                        order_clause = (
                            "COALESCE(reviewed_journal_rev, -1) DESC, rowid DESC"
                            if "reviewed_journal_rev" in critic_cols
                            else "created_at_utc DESC, rowid DESC"
                        )
                        crow = conn.execute(
                            f"""
                            SELECT campaign_id, review_id, verdict, summary, gaps_json,
                                   created_at_utc, {ratio_expr}, {wave_expr}, {goal_expr},
                                   {rev_expr}, {int_expr}, {target_expr},
                                   {t_name_expr}, {t_unit_expr}, {t_dir_expr},
                                   {t_thresh_expr}, {t_wl_expr}, {t_scope_expr}
                            FROM search_journal_critics
                            WHERE campaign_id = ?
                            ORDER BY {order_clause}
                            LIMIT 1
                            """,
                            (self.campaign_id,),
                        ).fetchone()
                        if crow is not None:
                            raw_interrupted = crow[10]
                            has_persisted_interrupted = raw_interrupted is not None
                            interrupted_tuple = (
                                tuple(str(item) for item in json.loads(str(raw_interrupted)))
                                if raw_interrupted is not None
                                else ()
                            )
                            latest_critic = CriticReview(
                                campaign_id=str(crow[0]),
                                review_id=str(crow[1]),
                                verdict=_coerce_verdict(crow[2]),
                                summary=str(crow[3]),
                                gaps=tuple(str(g) for g in json.loads(str(crow[4]))),
                                created_at_utc=str(crow[5]),
                                achieved_ceiling_ratio=_coerce_optional_float(crow[6]),
                                profile_wave=_coerce_optional_int(crow[7]),
                                goal_mode=_coerce_goal_mode(crow[8]),
                                reviewed_journal_rev=_coerce_optional_int(crow[9]),
                                interrupted_node_ids=interrupted_tuple,
                                ceiling_target_ratio=_coerce_optional_float(crow[11]),
                                target_metric_name=None if crow[12] is None else str(crow[12]),
                                target_metric_unit=None if crow[13] is None else str(crow[13]),
                                target_metric_direction=_coerce_optional_direction(crow[14]),
                                target_threshold=_coerce_optional_float(crow[15]),
                                target_workload_tag=None if crow[16] is None else str(crow[16]),
                                target_evidence_scope=_coerce_optional_serving_scope(crow[17]),
                            )

        by_island: dict[str, list[SearchJournalNode]] = {}
        layer_explored: dict[JournalLayer, int] = {layer: 0 for layer in JOURNAL_LAYERS}
        reopened_ids: list[str] = []
        active_ids: list[str] = []
        open_core_codesign_ids: list[str] = []
        quarantined_ids: list[str] = []
        for node in nodes:
            by_island.setdefault(node.island, []).append(node)
            if node.quarantined_promotion_stage is not None:
                quarantined_ids.append(node.node_id)
            if _has_empirical_layer_coverage(node):
                layer_explored[node.layer] += 1
            if node.status == "reopened":
                reopened_ids.append(node.node_id)
            if node.status == "active":
                active_ids.append(node.node_id)
            if _is_open_core_codesign(node):
                open_core_codesign_ids.append(node.node_id)

        islands: list[IslandSummary] = []
        for island_name in sorted(by_island):
            group = by_island[island_name]
            (
                best_metric,
                best_node_id,
                sel_name,
                sel_unit,
                sel_dir,
                sel_wl,
                sel_scope,
                mixed_units,
                comparable_groups_count,
            ) = _summarize_island_metrics(
                group,
                primary_metric_name=clean_primary_name,
                primary_metric_unit=clean_primary_unit,
                primary_workload_tag=clean_primary_workload,
                primary_evidence_scope=primary_evidence_scope,
                campaign_metric_name=campaign_metric_name,
                campaign_unit=campaign_unit,
                campaign_direction=campaign_direction,
            )
            island_layers = tuple(layer for layer in JOURNAL_LAYERS if any(n.layer == layer for n in group))
            open_core_count = sum(1 for n in group if _is_open_core_codesign(n))
            islands.append(IslandSummary(
                island=island_name,
                total=len(group),
                open_count=sum(1 for n in group if n.status == "open"),
                active_count=sum(1 for n in group if n.status == "active"),
                supported_count=sum(1 for n in group if n.status == "supported"),
                pruned_count=sum(1 for n in group if n.status == "pruned"),
                blocked_count=sum(1 for n in group if n.status == "blocked"),
                reopened_count=sum(1 for n in group if n.status == "reopened"),
                best_metric=best_metric,
                best_node_id=best_node_id,
                layers=island_layers,
                metric_unit=sel_unit,
                metric_direction=sel_dir,
                workload_tag=sel_wl,
                mixed_metric_units=mixed_units,
                comparable_groups_count=comparable_groups_count,
                open_core_codesign_count=open_core_count,
                highest_promotion_stage=_highest_promotion_stage(group),
                metric_name=sel_name,
                evidence_scope=sel_scope,
            ))

        untouched_layers = tuple(layer for layer in JOURNAL_LAYERS if layer_explored[layer] == 0)

        explored_ordered = sorted(
            (n for n in nodes if n.status in ("active", "supported", "pruned")),
            key=lambda n: (n.updated_rev if n.updated_rev is not None else -1, n.updated_at_utc, n.node_id),
        )
        tunnel_vision = False
        tunnel_island: str | None = None
        if len(explored_ordered) >= _TUNNEL_VISION_WINDOW:
            tail = explored_ordered[-_TUNNEL_VISION_WINDOW:]
            tail_islands = {n.island for n in tail}
            if len(tail_islands) == 1:
                dominant = next(iter(tail_islands))
                other_pending = any(
                    n.island != dominant and n.status in ("open", "reopened") for n in nodes
                )
                if other_pending or bool(untouched_layers):
                    tunnel_vision = True
                    tunnel_island = dominant

        goal_weakening_blocker: str | None = None
        if latest_critic is not None:
            recorded_goal_mode: GoalMode = latest_critic.goal_mode
            if goal_mode is not None:
                if _GOAL_MODE_STRICTNESS[goal_mode] < _GOAL_MODE_STRICTNESS[recorded_goal_mode]:
                    effective_goal_mode: GoalMode = recorded_goal_mode
                    goal_weakening_blocker = (
                        f"goal_mode_weakening_requires_fresh_critic:{recorded_goal_mode}->{goal_mode}"
                    )
                else:
                    effective_goal_mode = goal_mode
            else:
                effective_goal_mode = recorded_goal_mode
        elif goal_mode is not None:
            effective_goal_mode = goal_mode
        elif meta_goal_mode is not None:
            effective_goal_mode = meta_goal_mode
        else:
            effective_goal_mode = "ceiling_ratio"

        recorded_ceiling_target = (
            latest_critic.ceiling_target_ratio
            if latest_critic is not None and latest_critic.ceiling_target_ratio is not None
            else (
                meta_ceiling_target
                if meta_ceiling_target is not None
                else DEFAULT_CEILING_CONVERGENCE_RATIO
            )
        )
        ceiling_weakening_blocker: str | None = None
        if latest_critic is not None and clean_requested_target is not None:
            if clean_requested_target < recorded_ceiling_target - 1e-12:
                effective_ceiling_target = recorded_ceiling_target
                ceiling_weakening_blocker = (
                    f"ceiling_target_weakening_requires_fresh_critic:"
                    f"{recorded_ceiling_target:.2f}->{clean_requested_target:.2f}"
                )
            else:
                effective_ceiling_target = clean_requested_target
        elif clean_requested_target is not None:
            effective_ceiling_target = clean_requested_target
        else:
            effective_ceiling_target = recorded_ceiling_target

        critic_target_spec: _TargetSpec = (
            (
                latest_critic.target_metric_name,
                latest_critic.target_metric_unit,
                latest_critic.target_metric_direction,
                latest_critic.target_threshold,
                latest_critic.target_workload_tag,
                latest_critic.target_evidence_scope,
            )
            if latest_critic is not None
            else (None, None, None, None, None, None)
        )
        has_critic_target = any(val is not None for val in critic_target_spec)
        recorded_target_spec: _TargetSpec = (
            critic_target_spec
            if has_critic_target
            else (
                meta_target_spec
                if latest_critic is None or latest_critic.goal_mode == "explicit_target"
                else (None, None, None, None, None, None)
            )
        )
        requested_target_spec: _TargetSpec = (
            clean_req_t_name,
            clean_req_t_unit,
            target_metric_direction,
            clean_req_t_thresh,
            clean_req_t_wl,
            clean_req_t_scope,
        )
        effective_target_spec, target_weakening_blockers = _resolve_target_spec_for_frontier(
            recorded=recorded_target_spec,
            requested=requested_target_spec,
            has_critic=latest_critic is not None,
        )

        is_interrupted = latest_critic is not None and latest_critic.verdict == "stop_interrupted"
        if is_interrupted:
            assert latest_critic is not None
            interrupted_node_ids = (
                latest_critic.interrupted_node_ids if has_persisted_interrupted else tuple(active_ids)
            )
        else:
            interrupted_node_ids = ()

        blockers: list[str] = []
        if goal_weakening_blocker is not None:
            blockers.append(goal_weakening_blocker)
        if ceiling_weakening_blocker is not None:
            blockers.append(ceiling_weakening_blocker)
        blockers.extend(target_weakening_blockers)
        if quarantined_ids:
            blockers.append(f"legacy_contradictory_promotion_nodes:{','.join(quarantined_ids)}")
        if reopened_ids and not is_interrupted:
            blockers.append(f"reopened_nodes_pending:{','.join(reopened_ids)}")
        if latest_critic is None:
            blockers.append("missing_critic_review")
        else:
            if latest_critic.verdict == "continue":
                blockers.append("critic_advised_continue")
            if latest_critic.reviewed_journal_rev is not None:
                max_node_rev = max((n.updated_rev for n in nodes if n.updated_rev is not None), default=0)
                critic_stale = (
                    max_node_rev > latest_critic.reviewed_journal_rev
                    or snapshot_journal_rev > latest_critic.reviewed_journal_rev
                )
            else:
                latest_node_ts = max((n.updated_at_utc for n in nodes), default="")
                critic_stale = bool(latest_node_ts and latest_node_ts > latest_critic.created_at_utc)
            if critic_stale:
                blockers.append("critic_review_stale")
            if untouched_layers and latest_critic.verdict not in ("stop_budget", "stop_interrupted"):
                blockers.append(f"untouched_stack_layers:{','.join(untouched_layers)}")
            if latest_critic.verdict == "stop_converged":
                if effective_goal_mode == "ceiling_ratio":
                    if latest_critic.achieved_ceiling_ratio is None:
                        blockers.append("missing_achieved_ceiling_ratio")
                    elif latest_critic.achieved_ceiling_ratio < effective_ceiling_target:
                        blockers.append(
                            f"below_ceiling_convergence_ratio:"
                            f"{latest_critic.achieved_ceiling_ratio:.2f}<{effective_ceiling_target:.2f}"
                        )
                elif effective_goal_mode == "explicit_target":
                    explicit_blocker = _evaluate_explicit_target_blocker(
                        nodes,
                        effective_spec=effective_target_spec,
                        recorded_spec=recorded_target_spec,
                        critic_goal_mode=latest_critic.goal_mode,
                        campaign_metric_name=campaign_metric_name,
                        campaign_unit=campaign_unit,
                        campaign_direction=campaign_direction,
                    )
                    if explicit_blocker is not None:
                        blockers.append(explicit_blocker)
                if active_ids:
                    blockers.append(f"active_nodes_pending:{','.join(active_ids)}")
                if open_core_codesign_ids:
                    blockers.append(f"open_core_codesign_tracks:{','.join(open_core_codesign_ids)}")
                if latest_critic.gaps:
                    blockers.append("unresolved_critic_gaps")
        if latest_critic is None and untouched_layers:
            blockers.append(f"untouched_stack_layers:{','.join(untouched_layers)}")

        return SearchFrontier(
            campaign_id=self.campaign_id,
            direction=direction,
            total_nodes=len(nodes),
            islands=tuple(islands),
            layer_explored_counts=tuple((layer, layer_explored[layer]) for layer in JOURNAL_LAYERS),
            untouched_layers=untouched_layers,
            reopened_node_ids=tuple(reopened_ids),
            single_island_tunnel_vision=tunnel_vision,
            tunnel_vision_island=tunnel_island,
            latest_critic=latest_critic,
            ready_to_stop=len(blockers) == 0,
            stop_blockers=tuple(blockers),
            ceiling_target_ratio=effective_ceiling_target,
            latest_ceiling_ratio=latest_critic.achieved_ceiling_ratio if latest_critic is not None else None,
            latest_profile_wave=latest_critic.profile_wave if latest_critic is not None else None,
            goal_mode=effective_goal_mode,
            active_node_ids=tuple(active_ids),
            open_core_codesign_node_ids=tuple(open_core_codesign_ids),
            interrupted_node_ids=interrupted_node_ids,
            snapshot_journal_rev=snapshot_journal_rev,
            quarantined_node_ids=tuple(quarantined_ids),
            target_metric_name=effective_target_spec[0],
            target_metric_unit=effective_target_spec[1],
            target_metric_direction=effective_target_spec[2],
            target_threshold=effective_target_spec[3],
            target_workload_tag=effective_target_spec[4],
            target_evidence_scope=effective_target_spec[5],
        )
