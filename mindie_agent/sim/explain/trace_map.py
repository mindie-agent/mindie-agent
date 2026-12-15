# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent 1:N / N:1 bidirectional causal explain index.

[Role] Maintain a pure side-table mapping
  SpecField -> PolicyDecision -> LogicalOp -> PhysicalKernel -> EngineEvent -> Bottleneck
  completely detached from LogicalOpNode.provenance so explanation prose never
  perturbs canonical IR hashes.
[Invariants] Every link moves strictly forward along CAUSAL_STAGE_ORDER; 1:N
  expansions and N:1 fusions never double-count kernel duration in forward queries.
[Timeouts & Locks] Pure in-memory immutable graph queries; no I/O or locks.
[Side-Effect Policy] Read-only immutable maps and explicit builder; never mutates IR.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from mindie_agent.sim.schema.json_wire import PlainJsonValue

CausalStage = Literal[
    "spec_field",
    "policy_decision",
    "logical_op",
    "physical_kernel",
    "engine_event",
    "bottleneck",
]
CausalRelation = Literal[
    "triggers",
    "lowers_to",
    "fuses_into",
    "expands_to",
    "emits_event",
    "attributes_to",
]

CAUSAL_STAGE_ORDER: Final[tuple[CausalStage, ...]] = (
    "spec_field",
    "policy_decision",
    "logical_op",
    "physical_kernel",
    "engine_event",
    "bottleneck",
)
_STAGE_RANK: Final[dict[CausalStage, int]] = {
    stage: idx for idx, stage in enumerate(CAUSAL_STAGE_ORDER)
}
_VALID_RELATIONS: Final[frozenset[str]] = frozenset({
    "triggers",
    "lowers_to",
    "fuses_into",
    "expands_to",
    "emits_event",
    "attributes_to",
})
NodeKey = tuple[CausalStage, str]
_PERCENT_SCALE: Final[float] = 100.0
_MAX_EXPLAIN_PATHS: Final[int] = 64


@dataclass(frozen=True, slots=True)
class CausalNode:
    """One immutable node in the detached causal explain graph."""

    stage: CausalStage
    node_id: str
    label: str = ""
    source_ref: str = ""
    duration_ns: int = 0
    stream_id: int | None = None
    kernel_symbol: str = ""
    tags: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> NodeKey:
        return (self.stage, self.node_id)

    def __post_init__(self) -> None:
        if self.stage not in _STAGE_RANK:
            raise ValueError(f"explain_invalid_stage:{self.stage}")
        if not self.node_id.strip():
            raise ValueError("explain_empty_node_id")
        if type(self.duration_ns) is not int or self.duration_ns < 0:
            raise ValueError(f"explain_invalid_duration_ns:{self.duration_ns}")
        if self.stream_id is not None and (type(self.stream_id) is not int or self.stream_id < 0):
            raise ValueError(f"explain_invalid_stream_id:{self.stream_id}")


@dataclass(frozen=True, slots=True)
class CausalLink:
    """One strictly forward directed link supporting 1:N expansion and N:1 fusion."""

    src_stage: CausalStage
    src_id: str
    dst_stage: CausalStage
    dst_id: str
    relation: CausalRelation = "triggers"
    note: str = ""

    @property
    def src_key(self) -> NodeKey:
        return (self.src_stage, self.src_id)

    @property
    def dst_key(self) -> NodeKey:
        return (self.dst_stage, self.dst_id)

    def __post_init__(self) -> None:
        if self.src_stage not in _STAGE_RANK or self.dst_stage not in _STAGE_RANK:
            raise ValueError(f"explain_invalid_link_stages:{self.src_stage}->{self.dst_stage}")
        if _STAGE_RANK[self.src_stage] >= _STAGE_RANK[self.dst_stage]:
            raise ValueError(
                f"explain_link_must_move_forward:{self.src_stage}->{self.dst_stage}"
            )
        if not self.src_id.strip() or not self.dst_id.strip():
            raise ValueError("explain_empty_link_endpoint")
        if self.relation not in _VALID_RELATIONS:
            raise ValueError(f"explain_invalid_relation:{self.relation}")


@dataclass(frozen=True, slots=True)
class KernelImpactEntry:
    """One physical kernel impacted by a Spec field or upstream decision."""

    kernel_id: str
    kernel_symbol: str
    duration_ns: int
    share_of_total_pct: float
    bottlenecks: tuple[str, ...]
    explanation: str


@dataclass(frozen=True, slots=True)
class ForwardImpactResult:
    """Forward reachability and duration attribution from a Spec field."""

    spec_field: str
    policy_decisions: tuple[CausalNode, ...]
    logical_ops: tuple[CausalNode, ...]
    physical_kernels: tuple[KernelImpactEntry, ...]
    engine_events: tuple[CausalNode, ...]
    bottlenecks: tuple[CausalNode, ...]
    total_affected_ns: int
    total_step_ns: int
    affected_share_pct: float


@dataclass(frozen=True, slots=True)
class BackwardCauseResult:
    """Backward causal trace from a physical kernel, event, or bottleneck."""

    target_stage: CausalStage
    target_id: str
    spec_fields: tuple[CausalNode, ...]
    policy_decisions: tuple[CausalNode, ...]
    logical_ops: tuple[CausalNode, ...]
    physical_kernels: tuple[CausalNode, ...]
    engine_events: tuple[CausalNode, ...]
    causal_paths: tuple[tuple[NodeKey, ...], ...]


def _compute_share_pct(part_ns: int, total_ns: int) -> float:
    if total_ns <= 0 or part_ns <= 0:
        return 0.0
    return round((part_ns * _PERCENT_SCALE) / total_ns, 4)


@dataclass(frozen=True, slots=True)
class CausalExplainMap:
    """Detached immutable causal index independent of IR provenance."""

    nodes: tuple[CausalNode, ...] = ()
    links: tuple[CausalLink, ...] = ()
    total_step_ns: int = 0

    def __post_init__(self) -> None:
        if type(self.total_step_ns) is not int or self.total_step_ns < 0:
            raise ValueError(f"explain_invalid_total_step_ns:{self.total_step_ns}")
        node_keys = {node.key for node in self.nodes}
        if len(node_keys) != len(self.nodes):
            raise ValueError("explain_duplicate_node_key")
        for link in self.links:
            if link.src_key not in node_keys or link.dst_key not in node_keys:
                raise ValueError(f"explain_dangling_link:{link.src_key}->{link.dst_key}")

    @classmethod
    def empty(cls, *, total_step_ns: int = 0) -> CausalExplainMap:
        return cls(nodes=(), links=(), total_step_ns=total_step_ns)

    def _node_index(self) -> dict[NodeKey, CausalNode]:
        return {node.key: node for node in self.nodes}

    def _forward_adj(self) -> dict[NodeKey, tuple[CausalLink, ...]]:
        grouped: dict[NodeKey, list[CausalLink]] = {}
        for link in self.links:
            grouped.setdefault(link.src_key, []).append(link)
        return {key: tuple(items) for key, items in grouped.items()}

    def _backward_adj(self) -> dict[NodeKey, tuple[CausalLink, ...]]:
        grouped: dict[NodeKey, list[CausalLink]] = {}
        for link in self.links:
            grouped.setdefault(link.dst_key, []).append(link)
        return {key: tuple(items) for key, items in grouped.items()}

    def get_node(self, stage: CausalStage, node_id: str) -> CausalNode | None:
        return self._node_index().get((stage, node_id))

    def with_node(self, node: CausalNode) -> CausalExplainMap:
        existing = self._node_index()
        if node.key in existing:
            updated = tuple(node if item.key == node.key else item for item in self.nodes)
            return CausalExplainMap(nodes=updated, links=self.links, total_step_ns=self.total_step_ns)
        return CausalExplainMap(
            nodes=(*self.nodes, node), links=self.links, total_step_ns=self.total_step_ns,
        )

    def with_link(self, link: CausalLink) -> CausalExplainMap:
        if link in self.links:
            return self
        return CausalExplainMap(
            nodes=self.nodes, links=(*self.links, link), total_step_ns=self.total_step_ns,
        )

    def with_updated_label(
        self, stage: CausalStage, node_id: str, new_label: str,
    ) -> CausalExplainMap:
        """Update human explanation text without touching any IR node or hash."""
        target_key = (stage, node_id)
        found = False
        updated: list[CausalNode] = []
        for node in self.nodes:
            if node.key == target_key:
                updated.append(replace(node, label=new_label))
                found = True
            else:
                updated.append(node)
        if not found:
            raise KeyError(f"explain_node_not_found:{stage}:{node_id}")
        return CausalExplainMap(
            nodes=tuple(updated), links=self.links, total_step_ns=self.total_step_ns,
        )

    def effective_total_step_ns(self) -> int:
        if self.total_step_ns > 0:
            return self.total_step_ns
        return sum(
            node.duration_ns for node in self.nodes if node.stage == "physical_kernel"
        )

    def kernels_for_logical_op(self, op_id: str) -> tuple[CausalNode, ...]:
        """Direct 1:N expansion lookup from one logical op to its physical kernels."""
        nodes_by_key = self._node_index()
        out: list[CausalNode] = []
        seen: set[str] = set()
        for link in self.links:
            if (
                link.src_key == ("logical_op", op_id)
                and link.dst_stage == "physical_kernel"
                and link.dst_id not in seen
            ):
                seen.add(link.dst_id)
                out.append(nodes_by_key[link.dst_key])
        return tuple(out)

    def logical_ops_for_kernel(self, kernel_id: str) -> tuple[CausalNode, ...]:
        """Direct N:1 fusion lookup from one physical kernel to its source logical ops."""
        nodes_by_key = self._node_index()
        out: list[CausalNode] = []
        seen: set[str] = set()
        for link in self.links:
            if (
                link.dst_key == ("physical_kernel", kernel_id)
                and link.src_stage == "logical_op"
                and link.src_id not in seen
            ):
                seen.add(link.src_id)
                out.append(nodes_by_key[link.src_key])
        return tuple(out)

    def forward(self, stage: CausalStage, node_id: str) -> dict[CausalStage, tuple[CausalNode, ...]]:
        """BFS forward reachability grouped by stage from an arbitrary node."""
        nodes_by_key = self._node_index()
        start = (stage, node_id)
        if start not in nodes_by_key:
            return {st: () for st in CAUSAL_STAGE_ORDER}
        adj = self._forward_adj()
        visited: set[NodeKey] = {start}
        queue: deque[NodeKey] = deque([start])
        by_stage: dict[CausalStage, list[CausalNode]] = {st: [] for st in CAUSAL_STAGE_ORDER}
        while queue:
            current = queue.popleft()
            for link in adj.get(current, ()):
                nxt = link.dst_key
                if nxt not in visited:
                    visited.add(nxt)
                    by_stage[nxt[0]].append(nodes_by_key[nxt])
                    queue.append(nxt)
        return {st: tuple(items) for st, items in by_stage.items()}

    def forward_from_spec(self, spec_field: str) -> ForwardImpactResult:
        """Query all downstream decisions, kernels, duration share, and bottlenecks of a Spec field."""
        reached = self.forward("spec_field", spec_field)
        adj = self._forward_adj()
        nodes_by_key = self._node_index()
        denom = self.effective_total_step_ns()
        kernel_entries: list[KernelImpactEntry] = []
        total_affected_ns = 0
        for kern in reached["physical_kernel"]:
            total_affected_ns += kern.duration_ns
            kern_bottlenecks = self._downstream_bottlenecks(kern.key, adj, nodes_by_key)
            kernel_entries.append(
                KernelImpactEntry(
                    kernel_id=kern.node_id,
                    kernel_symbol=kern.kernel_symbol or kern.node_id,
                    duration_ns=kern.duration_ns,
                    share_of_total_pct=_compute_share_pct(kern.duration_ns, denom),
                    bottlenecks=kern_bottlenecks,
                    explanation=kern.label,
                )
            )
        kernel_entries.sort(key=lambda item: (-item.duration_ns, item.kernel_id))
        return ForwardImpactResult(
            spec_field=spec_field,
            policy_decisions=reached["policy_decision"],
            logical_ops=reached["logical_op"],
            physical_kernels=tuple(kernel_entries),
            engine_events=reached["engine_event"],
            bottlenecks=reached["bottleneck"],
            total_affected_ns=total_affected_ns,
            total_step_ns=denom,
            affected_share_pct=_compute_share_pct(total_affected_ns, denom),
        )

    def _downstream_bottlenecks(
        self,
        start: NodeKey,
        adj: dict[NodeKey, tuple[CausalLink, ...]],
        nodes_by_key: dict[NodeKey, CausalNode],
    ) -> tuple[str, ...]:
        visited: set[NodeKey] = {start}
        queue: deque[NodeKey] = deque([start])
        found: list[str] = []
        while queue:
            current = queue.popleft()
            for link in adj.get(current, ()):
                nxt = link.dst_key
                if nxt in visited:
                    continue
                visited.add(nxt)
                if nxt[0] == "bottleneck":
                    found.append(nodes_by_key[nxt].node_id)
                queue.append(nxt)
        return tuple(sorted(found))

    def backward(self, stage: CausalStage, node_id: str) -> BackwardCauseResult:
        """BFS backward reachability plus rooted causal paths to triggering Spec/policy nodes."""
        nodes_by_key = self._node_index()
        start = (stage, node_id)
        if start not in nodes_by_key:
            return BackwardCauseResult(
                target_stage=stage,
                target_id=node_id,
                spec_fields=(),
                policy_decisions=(),
                logical_ops=(),
                physical_kernels=(),
                engine_events=(),
                causal_paths=(),
            )
        rev = self._backward_adj()
        visited: set[NodeKey] = {start}
        queue: deque[NodeKey] = deque([start])
        by_stage: dict[CausalStage, list[CausalNode]] = {st: [] for st in CAUSAL_STAGE_ORDER}
        while queue:
            current = queue.popleft()
            links = rev.get(current)
            for link in (links if links is not None else ()):
                prev = link.src_key
                if prev not in visited:
                    visited.add(prev)
                    by_stage[prev[0]].append(nodes_by_key[prev])
                    queue.append(prev)
        paths = self._collect_causal_paths(start, rev)
        return BackwardCauseResult(
            target_stage=stage,
            target_id=node_id,
            spec_fields=tuple(by_stage["spec_field"]),
            policy_decisions=tuple(by_stage["policy_decision"]),
            logical_ops=tuple(by_stage["logical_op"]),
            physical_kernels=tuple(by_stage["physical_kernel"]),
            engine_events=tuple(by_stage["engine_event"]),
            causal_paths=paths,
        )

    def _collect_causal_paths(
        self, start: NodeKey, rev: dict[NodeKey, tuple[CausalLink, ...]],
    ) -> tuple[tuple[NodeKey, ...], ...]:
        paths: list[tuple[NodeKey, ...]] = []
        stack: list[tuple[NodeKey, tuple[NodeKey, ...]]] = [(start, (start,))]
        while stack and len(paths) < _MAX_EXPLAIN_PATHS:
            current, trail = stack.pop()
            parents = rev.get(current)
            if not parents:
                if len(trail) > 1:
                    paths.append(tuple(reversed(trail)))
                continue
            for link in reversed(parents):
                if link.src_key not in trail:
                    stack.append((link.src_key, (*trail, link.src_key)))
        return tuple(paths)

    def backward_from_kernel(self, kernel_id: str) -> BackwardCauseResult:
        """Trace a physical kernel back to its logical ops, stack rules, and Spec fields."""
        return self.backward("physical_kernel", kernel_id)

    def backward_from_bottleneck(self, bottleneck_id: str) -> BackwardCauseResult:
        """Trace a bottleneck back through engine events and kernels to Spec fields and rules."""
        return self.backward("bottleneck", bottleneck_id)

    def to_dict(self) -> dict[str, PlainJsonValue]:
        """Serialize the detached explain graph to a deterministic JSON-compatible dict."""
        return {
            "total_step_ns": self.effective_total_step_ns(),
            "nodes": [
                {
                    "stage": node.stage,
                    "node_id": node.node_id,
                    "label": node.label,
                    "source_ref": node.source_ref,
                    "duration_ns": node.duration_ns,
                    "stream_id": node.stream_id,
                    "kernel_symbol": node.kernel_symbol,
                    "tags": dict(node.tags),
                }
                for node in self.nodes
            ],
            "links": [
                {
                    "src_stage": link.src_stage,
                    "src_id": link.src_id,
                    "dst_stage": link.dst_stage,
                    "dst_id": link.dst_id,
                    "relation": link.relation,
                    "note": link.note,
                }
                for link in self.links
            ],
        }


class CausalExplainMapBuilder:
    """Ergonomic builder for assembling an immutable CausalExplainMap."""

    def __init__(self, *, total_step_ns: int = 0) -> None:
        self._total_step_ns = total_step_ns
        self._nodes: dict[NodeKey, CausalNode] = {}
        self._links: list[CausalLink] = []
        self._seen_links: set[tuple[CausalStage, str, CausalStage, str, CausalRelation]] = set()

    def _put_node(self, node: CausalNode) -> CausalNode:
        self._nodes[node.key] = node
        return node

    def _add_link(self, link: CausalLink) -> None:
        sig = (link.src_stage, link.src_id, link.dst_stage, link.dst_id, link.relation)
        if sig not in self._seen_links:
            self._seen_links.add(sig)
            self._links.append(link)

    def add_spec_field(
        self,
        field_path: str,
        *,
        label: str = "",
        source_ref: str = "",
        tags: Sequence[tuple[str, str]] = (),
    ) -> CausalExplainMapBuilder:
        self._put_node(
            CausalNode("spec_field", field_path, label=label, source_ref=source_ref, tags=tuple(tags))
        )
        return self

    def add_policy_decision(
        self,
        rule_id: str,
        *,
        label: str = "",
        source_ref: str = "",
        from_spec_fields: Sequence[str] = (),
        note: str = "",
        tags: Sequence[tuple[str, str]] = (),
    ) -> CausalExplainMapBuilder:
        self._put_node(
            CausalNode(
                "policy_decision", rule_id, label=label, source_ref=source_ref, tags=tuple(tags),
            )
        )
        for field_path in from_spec_fields:
            if ("spec_field", field_path) not in self._nodes:
                self.add_spec_field(field_path)
            self._add_link(
                CausalLink("spec_field", field_path, "policy_decision", rule_id, "triggers", note)
            )
        return self

    def add_logical_op(
        self,
        op_id: str,
        *,
        label: str = "",
        source_ref: str = "",
        from_decisions: Sequence[str] = (),
        from_spec_fields: Sequence[str] = (),
        note: str = "",
    ) -> CausalExplainMapBuilder:
        self._put_node(CausalNode("logical_op", op_id, label=label, source_ref=source_ref))
        for rule_id in from_decisions:
            if ("policy_decision", rule_id) not in self._nodes:
                self.add_policy_decision(rule_id)
            self._add_link(
                CausalLink("policy_decision", rule_id, "logical_op", op_id, "triggers", note)
            )
        for field_path in from_spec_fields:
            if ("spec_field", field_path) not in self._nodes:
                self.add_spec_field(field_path)
            self._add_link(
                CausalLink("spec_field", field_path, "logical_op", op_id, "triggers", note)
            )
        return self

    def add_physical_kernel(
        self,
        kernel_id: str,
        *,
        symbol: str = "",
        duration_ns: int = 0,
        stream_id: int | None = None,
        label: str = "",
        source_ref: str = "",
        from_logical_ops: Sequence[str] = (),
        from_decisions: Sequence[str] = (),
        relation: CausalRelation = "expands_to",
        note: str = "",
    ) -> CausalExplainMapBuilder:
        self._put_node(
            CausalNode(
                "physical_kernel",
                kernel_id,
                label=label,
                source_ref=source_ref,
                duration_ns=duration_ns,
                stream_id=stream_id,
                kernel_symbol=symbol or kernel_id,
            )
        )
        effective_rel: CausalRelation = "fuses_into" if len(from_logical_ops) > 1 else relation
        for op_id in from_logical_ops:
            if ("logical_op", op_id) not in self._nodes:
                self.add_logical_op(op_id)
            self._add_link(
                CausalLink("logical_op", op_id, "physical_kernel", kernel_id, effective_rel, note)
            )
        for rule_id in from_decisions:
            if ("policy_decision", rule_id) not in self._nodes:
                self.add_policy_decision(rule_id)
            self._add_link(
                CausalLink("policy_decision", rule_id, "physical_kernel", kernel_id, "lowers_to", note)
            )
        return self

    def add_engine_event(
        self,
        event_id: str,
        *,
        duration_ns: int = 0,
        stream_id: int | None = None,
        label: str = "",
        from_kernels: Sequence[str] = (),
        note: str = "",
    ) -> CausalExplainMapBuilder:
        self._put_node(
            CausalNode(
                "engine_event", event_id, label=label, duration_ns=duration_ns, stream_id=stream_id,
            )
        )
        for kernel_id in from_kernels:
            if ("physical_kernel", kernel_id) not in self._nodes:
                self.add_physical_kernel(kernel_id)
            self._add_link(
                CausalLink("physical_kernel", kernel_id, "engine_event", event_id, "emits_event", note)
            )
        return self

    def add_bottleneck(
        self,
        bottleneck_id: str,
        *,
        duration_ns: int = 0,
        label: str = "",
        from_events: Sequence[str] = (),
        from_kernels: Sequence[str] = (),
        note: str = "",
    ) -> CausalExplainMapBuilder:
        self._put_node(
            CausalNode("bottleneck", bottleneck_id, label=label, duration_ns=duration_ns)
        )
        for event_id in from_events:
            if ("engine_event", event_id) not in self._nodes:
                self.add_engine_event(event_id)
            self._add_link(
                CausalLink("engine_event", event_id, "bottleneck", bottleneck_id, "attributes_to", note)
            )
        for kernel_id in from_kernels:
            if ("physical_kernel", kernel_id) not in self._nodes:
                self.add_physical_kernel(kernel_id)
            self._add_link(
                CausalLink("physical_kernel", kernel_id, "bottleneck", bottleneck_id, "attributes_to", note)
            )
        return self

    def build(self) -> CausalExplainMap:
        return CausalExplainMap(
            nodes=tuple(self._nodes.values()),
            links=tuple(self._links),
            total_step_ns=self._total_step_ns,
        )
