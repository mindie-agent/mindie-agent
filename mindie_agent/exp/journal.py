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
3-layer stack coverage (`framework`, `kernel`, `lower_layer`), premise-invalidation
re-opening, and independent Red-Team Critic checkpoints before campaign termination.
[Invariants]
- All SQLite access routes through `ExperimentLedger._connect` + `core.sqlite.transaction`.
- Stopping readiness combines empirical 3-layer coverage, zero pending reopened nodes,
  an up-to-date Critic verdict, and (when reported) a configurable hardware-ceiling
  convergence floor (`0.65x` default) for `stop_converged` without hardcoding model-specific
  or mandatory-fusion dogma.
- Every pruned/blocked node whose stored premises or prune_reason match an invalidated
  empirical fact is deterministically reopened in one atomic transaction.
[Timeouts & Locks] Uses ledger's WAL + busy_timeout transaction semantics.
[Side-Effect Policy] Only mutates `search_journal_nodes` and `search_journal_critics`
tables in the configured SQLite ledger DB.
"""
from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from mindie_agent.core.artifacts import validate_artifact_id
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.core.sqlite import transaction
from mindie_agent.exp.api import (
    DEFAULT_CEILING_CONVERGENCE_RATIO,
    JOURNAL_LAYERS,
    CriticReview,
    CriticVerdict,
    IslandSummary,
    JournalLayer,
    JournalNodeStatus,
    MetricDirection,
    PremiseInvalidationReceipt,
    SearchFrontier,
    SearchJournalNode,
)
from mindie_agent.exp.ledger import ExperimentLedger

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
        PRIMARY KEY (campaign_id, node_id)
    )
"""

_CREATE_JOURNAL_CRITICS = """
    CREATE TABLE IF NOT EXISTS search_journal_critics (
        campaign_id            TEXT NOT NULL,
        review_id              TEXT NOT NULL,
        verdict                TEXT NOT NULL CHECK (verdict IN ('continue', 'stop_converged', 'stop_budget')),
        summary                TEXT NOT NULL,
        gaps_json              TEXT NOT NULL DEFAULT '[]',
        created_at_utc         TEXT NOT NULL,
        achieved_ceiling_ratio REAL,
        profile_wave           INTEGER,
        PRIMARY KEY (campaign_id, review_id)
    )
"""

_EXPLORED_STATUSES: frozenset[str] = frozenset({"supported", "pruned"})
_TUNNEL_VISION_WINDOW = 3


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _clean_label(value: str, field: str) -> str:
    text = value.strip()
    if not text or not text.isprintable() or len(text) > 128:
        raise ValueError(f"{field} must be 1..128 printable characters")
    return text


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
    raise ValueError(f"Unsupported critic verdict in SQLite row: {text!r}")


def _coerce_optional_float(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return float(str(raw))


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
    ) = row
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
    )


def _coerce_optional_int(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return int(str(raw))


def _critic_columns(conn: sqlite3.Connection) -> set[str]:
    return {str(row[1]) for row in conn.execute("PRAGMA table_info(search_journal_critics)").fetchall()}


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


class SearchJournal:
    """Campaign-scoped multi-island hypothesis & critic journal in SQLite."""

    def __init__(self, ledger: ExperimentLedger, campaign_id: str) -> None:
        self.ledger = ledger
        self.campaign_id = validate_artifact_id(campaign_id)

    def _ensure_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(_CREATE_JOURNAL_NODES)
        conn.execute(_CREATE_JOURNAL_CRITICS)
        cols = _critic_columns(conn)
        if "achieved_ceiling_ratio" not in cols:
            conn.execute("ALTER TABLE search_journal_critics ADD COLUMN achieved_ceiling_ratio REAL")
        if "profile_wave" not in cols:
            conn.execute("ALTER TABLE search_journal_critics ADD COLUMN profile_wave INTEGER")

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
    ) -> SearchJournalNode:
        clean_node = validate_artifact_id(node_id)
        clean_island = _clean_label(island, "island")
        clean_parent = None if parent_node_id is None else validate_artifact_id(parent_node_id)
        if clean_parent == clean_node:
            raise ValueError("parent_node_id cannot equal node_id")
        clean_premises = _clean_texts(premises, "premise")
        if metric_value is not None and not math.isfinite(metric_value):
            raise ValueError("metric_value must be finite")
        now = _utc_now()
        node = SearchJournalNode(
            campaign_id=self.campaign_id,
            node_id=clean_node,
            island=clean_island,
            layer=layer,
            hypothesis=hypothesis.strip(),
            status=status,
            parent_node_id=clean_parent,
            premises=clean_premises,
            invalidated_premises=(),
            metric_value=metric_value,
            prune_reason=prune_reason.strip() if prune_reason else None,
            note=note.strip(),
            created_at_utc=now,
            updated_at_utc=now,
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
                conn.execute(
                    """
                    INSERT INTO search_journal_nodes (
                        campaign_id, node_id, island, layer, hypothesis, status,
                        parent_node_id, premises_json, invalidated_premises_json,
                        metric_value, prune_reason, note, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
    ) -> SearchJournalNode:
        clean_node = validate_artifact_id(node_id)
        if metric_value is not None and not math.isfinite(metric_value):
            raise ValueError("metric_value must be finite")
        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                row = conn.execute(
                    """
                    SELECT campaign_id, node_id, island, layer, hypothesis, status,
                           parent_node_id, premises_json, invalidated_premises_json,
                           metric_value, prune_reason, note, created_at_utc, updated_at_utc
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
                now = _utc_now()
                updated = SearchJournalNode(
                    campaign_id=prev.campaign_id,
                    node_id=prev.node_id,
                    island=prev.island,
                    layer=prev.layer,
                    hypothesis=prev.hypothesis,
                    status=prev.status if status is None else status,
                    parent_node_id=prev.parent_node_id,
                    premises=merged_premises,
                    invalidated_premises=prev.invalidated_premises,
                    metric_value=prev.metric_value if metric_value is None else metric_value,
                    prune_reason=prev.prune_reason if prune_reason is None else prune_reason.strip(),
                    note=prev.note if note is None else note.strip(),
                    created_at_utc=prev.created_at_utc,
                    updated_at_utc=now,
                )
                conn.execute(
                    """
                    UPDATE search_journal_nodes
                    SET status = ?, premises_json = ?, metric_value = ?,
                        prune_reason = ?, note = ?, updated_at_utc = ?
                    WHERE campaign_id = ? AND node_id = ?
                    """,
                    (
                        updated.status,
                        json.dumps(list(updated.premises)),
                        updated.metric_value,
                        updated.prune_reason,
                        updated.note,
                        updated.updated_at_utc,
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
        now = _utc_now()
        reopened: list[SearchJournalNode] = []
        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                rows = conn.execute(
                    """
                    SELECT campaign_id, node_id, island, layer, hypothesis, status,
                           parent_node_id, premises_json, invalidated_premises_json,
                           metric_value, prune_reason, note, created_at_utc, updated_at_utc
                    FROM search_journal_nodes
                    WHERE campaign_id = ? AND status IN ('pruned', 'blocked')
                    ORDER BY created_at_utc, node_id
                    """,
                    (self.campaign_id,),
                ).fetchall()
                for row in rows:
                    node = _row_to_node(row)
                    matched = [p for p in node.premises if needle in p.lower()]
                    reason_hit = node.prune_reason is not None and needle in node.prune_reason.lower()
                    if not matched and not reason_hit:
                        continue
                    record_entry = f"{query} -> {clean_reason}"
                    inv = _clean_texts((*node.invalidated_premises, *matched, record_entry), "invalidated")
                    new_note = f"{node.note} | Reopened: {clean_reason}".strip(" |")
                    revived = SearchJournalNode(
                        campaign_id=node.campaign_id,
                        node_id=node.node_id,
                        island=node.island,
                        layer=node.layer,
                        hypothesis=node.hypothesis,
                        status="reopened",
                        parent_node_id=node.parent_node_id,
                        premises=node.premises,
                        invalidated_premises=inv,
                        metric_value=node.metric_value,
                        prune_reason=node.prune_reason,
                        note=new_note,
                        created_at_utc=node.created_at_utc,
                        updated_at_utc=now,
                    )
                    conn.execute(
                        """
                        UPDATE search_journal_nodes
                        SET status = ?, invalidated_premises_json = ?, note = ?, updated_at_utc = ?
                        WHERE campaign_id = ? AND node_id = ?
                        """,
                        (
                            revived.status,
                            json.dumps(list(revived.invalidated_premises)),
                            revived.note,
                            revived.updated_at_utc,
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
    ) -> CriticReview:
        clean_gaps = _clean_texts(gaps, "gap")
        review = CriticReview(
            campaign_id=self.campaign_id,
            review_id=f"critic-{uuid.uuid4().hex[:12]}",
            verdict=verdict,
            summary=summary.strip(),
            gaps=clean_gaps,
            created_at_utc=_utc_now(),
            achieved_ceiling_ratio=achieved_ceiling_ratio,
            profile_wave=profile_wave,
        )
        with self.ledger._connect(create=True, readonly=False) as conn:
            assert conn is not None
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                conn.execute(
                    """
                    INSERT INTO search_journal_critics (
                        campaign_id, review_id, verdict, summary, gaps_json,
                        created_at_utc, achieved_ceiling_ratio, profile_wave
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
                    ),
                )
        return review

    def list_nodes(
        self, *, island: str | None = None, status: JournalNodeStatus | None = None,
    ) -> tuple[SearchJournalNode, ...]:
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None or not _table_exists(conn, "search_journal_nodes"):
                return ()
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
                SELECT campaign_id, node_id, island, layer, hypothesis, status,
                       parent_node_id, premises_json, invalidated_premises_json,
                       metric_value, prune_reason, note, created_at_utc, updated_at_utc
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
        ceiling_target_ratio: float = DEFAULT_CEILING_CONVERGENCE_RATIO,
    ) -> SearchFrontier:
        if not math.isfinite(ceiling_target_ratio) or ceiling_target_ratio <= 0.0 or ceiling_target_ratio > 1.0:
            raise ValueError("ceiling_target_ratio must be finite in (0, 1]")
        nodes: tuple[SearchJournalNode, ...] = ()
        latest_critic: CriticReview | None = None
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is not None:
                if _table_exists(conn, "search_journal_nodes"):
                    rows = conn.execute(
                        """
                        SELECT campaign_id, node_id, island, layer, hypothesis, status,
                               parent_node_id, premises_json, invalidated_premises_json,
                               metric_value, prune_reason, note, created_at_utc, updated_at_utc
                        FROM search_journal_nodes
                        WHERE campaign_id = ?
                        ORDER BY created_at_utc, node_id
                        """,
                        (self.campaign_id,),
                    ).fetchall()
                    nodes = tuple(_row_to_node(r) for r in rows)
                if _table_exists(conn, "search_journal_critics"):
                    critic_cols = _critic_columns(conn)
                    has_ceiling = "achieved_ceiling_ratio" in critic_cols
                    has_wave = "profile_wave" in critic_cols
                    ratio_expr = "achieved_ceiling_ratio" if has_ceiling else "NULL"
                    wave_expr = "profile_wave" if has_wave else "NULL"
                    crow = conn.execute(
                        f"""
                        SELECT campaign_id, review_id, verdict, summary, gaps_json,
                               created_at_utc, {ratio_expr}, {wave_expr}
                        FROM search_journal_critics
                        WHERE campaign_id = ?
                        ORDER BY created_at_utc DESC, rowid DESC
                        LIMIT 1
                        """,
                        (self.campaign_id,),
                    ).fetchone()
                    if crow is not None:
                        latest_critic = CriticReview(
                            campaign_id=str(crow[0]),
                            review_id=str(crow[1]),
                            verdict=_coerce_verdict(crow[2]),
                            summary=str(crow[3]),
                            gaps=tuple(str(g) for g in json.loads(str(crow[4]))),
                            created_at_utc=str(crow[5]),
                            achieved_ceiling_ratio=_coerce_optional_float(crow[6]),
                            profile_wave=_coerce_optional_int(crow[7]),
                        )

        by_island: dict[str, list[SearchJournalNode]] = {}
        layer_explored: dict[JournalLayer, int] = {layer: 0 for layer in JOURNAL_LAYERS}
        reopened_ids: list[str] = []
        for node in nodes:
            by_island.setdefault(node.island, []).append(node)
            if node.status in _EXPLORED_STATUSES:
                layer_explored[node.layer] += 1
            if node.status == "reopened":
                reopened_ids.append(node.node_id)

        islands: list[IslandSummary] = []
        for island_name in sorted(by_island):
            group = by_island[island_name]
            best_metric: float | None = None
            best_node_id: str | None = None
            for node in group:
                if node.metric_value is None or node.status not in ("supported", "active"):
                    continue
                if best_metric is None or (
                    node.metric_value > best_metric
                    if direction == "maximize"
                    else node.metric_value < best_metric
                ):
                    best_metric = node.metric_value
                    best_node_id = node.node_id
            island_layers = tuple(layer for layer in JOURNAL_LAYERS if any(n.layer == layer for n in group))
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
            ))

        untouched_layers = tuple(layer for layer in JOURNAL_LAYERS if layer_explored[layer] == 0)

        explored_ordered = sorted(
            (n for n in nodes if n.status in ("active", "supported", "pruned")),
            key=lambda n: (n.updated_at_utc, n.node_id),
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

        blockers: list[str] = []
        if reopened_ids:
            blockers.append(f"reopened_nodes_pending:{','.join(reopened_ids)}")
        if latest_critic is None:
            blockers.append("missing_critic_review")
        else:
            if latest_critic.verdict == "continue":
                blockers.append("critic_advised_continue")
            latest_node_ts = max((n.updated_at_utc for n in nodes), default="")
            if latest_node_ts and latest_node_ts > latest_critic.created_at_utc:
                blockers.append("critic_review_stale")
            if untouched_layers and latest_critic.verdict != "stop_budget":
                blockers.append(f"untouched_stack_layers:{','.join(untouched_layers)}")
            if (
                latest_critic.verdict == "stop_converged"
                and latest_critic.achieved_ceiling_ratio is not None
                and latest_critic.achieved_ceiling_ratio < ceiling_target_ratio
            ):
                blockers.append(
                    f"below_ceiling_convergence_ratio:"
                    f"{latest_critic.achieved_ceiling_ratio:.2f}<{ceiling_target_ratio:.2f}"
                )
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
            ceiling_target_ratio=ceiling_target_ratio,
            latest_ceiling_ratio=latest_critic.achieved_ceiling_ratio if latest_critic is not None else None,
            latest_profile_wave=latest_critic.profile_wave if latest_critic is not None else None,
        )
