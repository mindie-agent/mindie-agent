# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validated stream/event DAG and critical-path accounting.

[Role]
Reconstruct stream program order, node dependencies and event record/wait
edges, then solve earliest starts and whole-graph wall time topologically.
[Invariants]
Node/event IDs are unique; every wait has exactly one producer and every
record has a consumer. Edge cost is charged only along the critical path.
Explicit start times are release lower bounds, not permission to violate edges.
[Timeouts & Locks]
At most 10000 nodes and 100000 edges; finite traversal and sorting; no locks or I/O.
[Side-Effect Policy]
Pure in-memory records; no capture, replay or filesystem operations.
"""

import csv
import gzip
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from mindie_agent.core.ascend_communication import collective_kind, vendor_operation

from ..sources.events import Event, ProfilerUsageError, Window
from ..sources.profiler_configs import DEFAULT_ACLGRAPH_LAUNCH_CONFIG
from ..sources.sources_csv import CsvSource, probe_csv
from ..sources.sources_db import DbSource, probe_db
from .accounting import merge_intervals, union_length
from .aclgraph_schema import ACLGraphModelError, StreamInterval, _num
from .segment import RankSource, chrome_event, iter_chrome_rows

EVENT_US = DEFAULT_ACLGRAPH_LAUNCH_CONFIG.event_sync_us


def _mapping(value, allowed, required=()):
    if not isinstance(value, Mapping):
        raise ACLGraphModelError("graph record must be a mapping")
    if set(value) - set(allowed) or set(required) - set(value):
        raise ACLGraphModelError("unknown or missing graph record fields")
    return dict(value)


def _ident(value):
    if not isinstance(value, str) or not value:
        raise ACLGraphModelError("node/event ID must be a nonempty string")
    return value


def _sequence(value):
    if not isinstance(value, (list, tuple)):
        raise ACLGraphModelError("graph records must be a list or tuple")
    return value


def _ids(value):
    return (_ident(value),) if isinstance(value, str) else tuple(map(_ident, _sequence(value)))


@dataclass(frozen=True)
class DAGNode:
    id: str
    interval: StreamInterval
    dependencies: tuple = ()
    records: tuple = ()
    waits: tuple = ()

    @classmethod
    def from_mapping(cls, payload):
        keys = set(StreamInterval.__dataclass_fields__) | {"id", "duration_us", "dependencies", "records", "waits"}
        data = _mapping(payload, keys, ("id", "stream_id"))
        ident = _ident(data.pop("id"))
        deps, records, waits = (_ids(data.pop(key, ())) for key in ("dependencies", "records", "waits"))
        duration = data.pop("duration_us", None)
        if duration is None and not {"start_us", "end_us"} <= data.keys():
            raise ACLGraphModelError("node requires duration_us or start_us/end_us")
        data.setdefault("start_us", 0)
        if duration is not None:
            duration = _num("duration_us", duration)
            end = data["start_us"] + duration
            if "end_us" in data and data["end_us"] != end:
                raise ACLGraphModelError("node duration conflicts with interval")
            data["end_us"] = end
        data.setdefault("op", ident)
        # Explicit graphs prove fork/join by edges unless a caller declares flags.
        data.setdefault("waits_on_capture_root", False)
        data.setdefault("joined_at_exit", False)
        return cls(ident, StreamInterval.from_mapping(data), deps, records, waits)


@dataclass(frozen=True)
class DAGResult:
    nodes: tuple
    order: tuple
    edges: tuple
    starts: Mapping
    finishes: Mapping
    critical_path_us: float
    event_wall_us: float
    serial_us: float
    overlap_us: float
    overlap_pct: float
    event_cost_us: float
    event_count: int
    capture_hazards: tuple
    explicit: bool
    event_delays_us: Mapping
    without_cross_events_us: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.explicit, bool):
            raise ACLGraphModelError("explicit must be bool")

    def details(self):
        return {"node_count": len(self.nodes), "edge_count": len(self.edges),
                "topological_order": self.order, "edges": self.edges,
                "starts_us": dict(self.starts), "finishes_us": dict(self.finishes),
                "critical_path_us": self.critical_path_us, "event_wall_us": self.event_wall_us,
                "serial_work_us": self.serial_us, "overlap_us": self.overlap_us,
                "event_us": self.event_cost_us, "event_count": self.event_count,
                "cross_stream_event_delays_us": dict(self.event_delays_us),
                "capture_hazards": self.capture_hazards, "accounting": "validated_stream_event_dag"}


def reconstruct_dag(region):
    """Accept one graph vocabulary; list order establishes per-stream order.

    nodes/intervals contain {id, stream_id, duration_us} or timestamp intervals.
    dependencies are [producer, consumer] pairs (or {source,target}). Events
    are {id,record,wait}; wait may be one ID or a list. Equivalently records and
    waits contain {id,node}, or node-local records/waits list event IDs.
    """
    if region.nodes and region.intervals:
        raise ACLGraphModelError("use either nodes or intervals")
    raw = _sequence(region.nodes or region.intervals)
    if not raw:
        raise ACLGraphModelError("explicit nodes or intervals are required")
    if len(raw) > DEFAULT_ACLGRAPH_LAUNCH_CONFIG.max_dag_nodes:
        raise ACLGraphModelError("graph node budget exceeded")
    nodes = tuple(DAGNode.from_mapping(row) for row in raw)
    by_id = {node.id: node for node in nodes}
    if len(by_id) != len(nodes) or not nodes:
        raise ACLGraphModelError("duplicate or empty node graph")
    edges, event_edges = set(), set()

    def edge(source, target, event=False):
        if source not in by_id or target not in by_id or source == target:
            raise ACLGraphModelError("dangling or self-dependent graph edge")
        edges.add((source, target))
        if len(edges) > DEFAULT_ACLGRAPH_LAUNCH_CONFIG.max_dag_edges:
            raise ACLGraphModelError("graph edge budget exceeded")
        if event:
            event_edges.add((source, target))

    last = {}
    for node in nodes:
        stream = node.interval.stream_id
        if stream in last:
            edge(last[stream], node.id)
        last[stream] = node.id
        for dep in node.dependencies:
            edge(dep, node.id)
    if region.piece_boundary_between and region.graph_mode in ("piecewise", "full_and_piecewise"):
        raise ACLGraphModelError("multi-node piece boundaries require explicit dependency edges")
    for dep in _sequence(region.dependencies):
        if isinstance(dep, Mapping):
            row = _mapping(dep, ("source", "target"), ("source", "target"))
            edge(_ident(row["source"]), _ident(row["target"]))
        else:
            if len(_sequence(dep)) != 2:
                raise ACLGraphModelError("dependency requires two node IDs")
            edge(*map(_ident, dep))
    producers, consumers = {}, defaultdict(set)

    def record(ident, node):
        ident, node = _ident(ident), _ident(node)
        if ident in producers or node not in by_id:
            raise ACLGraphModelError("duplicate or dangling event record")
        producers[ident] = node

    def wait(ident, node):
        ident, node = _ident(ident), _ident(node)
        if node not in by_id or node in consumers[ident]:
            raise ACLGraphModelError("duplicate or dangling event wait")
        consumers[ident].add(node)

    for node in nodes:
        for ident in node.records:
            record(ident, node.id)
        for ident in node.waits:
            wait(ident, node.id)
    for row in _sequence(region.events):
        row = _mapping(row, ("id", "record", "wait"), ("id", "record", "wait"))
        record(row["id"], row["record"])
        for node in _ids(row["wait"]):
            wait(row["id"], node)
    for key, fn in (("records", record), ("waits", wait)):
        for row in _sequence(getattr(region, key)):
            row = _mapping(row, ("id", "node"), ("id", "node"))
            fn(row["id"], row["node"])
    if set(producers) != set(consumers):
        raise ACLGraphModelError("event requires a recorded producer and at least one wait")
    ordinary_edges = set(edges)
    for ident, source in producers.items():
        for target in consumers[ident]:
            edge(source, target, True)
    cross_events = {(s, t) for s, t in event_edges
                    if by_id[s].interval.stream_id != by_id[t].interval.stream_id}
    preds, succs = defaultdict(set), defaultdict(set)
    for source, target in edges:
        preds[target].add(source)
        succs[source].add(target)
    degrees = {key: len(preds[key]) for key in by_id}
    ready = deque(node.id for node in nodes if not degrees[node.id])
    order = []
    while ready:
        key = ready.popleft()
        order.append(key)
        for child in sorted(succs[key]):
            degrees[child] -= 1
            if degrees[child] == 0:
                ready.append(child)
    if len(order) != len(nodes):
        raise ACLGraphModelError("dependency cycle in stream/event DAG")
    origin = min(node.interval.start_us for node in nodes)

    def solve(with_events, *, without_cross_events=False):
        starts, finishes = {}, {}
        for key in order:
            interval = by_id[key].interval
            arrivals = [interval.start_us - origin]
            for p in preds[key]:
                removed = without_cross_events and (p, key) in cross_events
                if removed and (p, key) not in ordinary_edges:
                    continue
                delay = EVENT_US if with_events and (p, key) in event_edges and not removed else 0
                arrivals.append(finishes[p] + delay)
            start = max(arrivals)
            starts[key], finishes[key] = start, start + interval.duration_us
        return starts, finishes, max(finishes.values())

    _, _, critical = solve(False)
    starts, finishes, wall = solve(True)
    # Remove cross-stream events, retaining independent dependencies and stream
    # order. Consumer delays also detect binding events off the critical path.
    event_delays = {}
    without_cross_wall = critical
    if cross_events:
        without, _, without_cross_wall = solve(True, without_cross_events=True)
        event_delays = {t: starts[t] - without[t] for _, t in sorted(cross_events)
                        if starts[t] > without[t]}
    busy = sum(node.interval.duration_us for node in nodes)
    stream_busy = defaultdict(float)
    for node in nodes:
        stream_busy[node.interval.stream_id] += node.interval.duration_us
    # Overlap is concurrent positive-duration work.  Trailing zero-duration
    # joins and idle gaps must not turn real overlap into a false A2 diagnosis;
    # ``critical``/``wall`` remain the elapsed span used for speedup.
    positive = [(starts[node.id], finishes[node.id]) for node in nodes
                if finishes[node.id] > starts[node.id]]
    busy_union = union_length(positive)
    saved = max(0.0, busy - busy_union)
    possible = busy - max(stream_busy.values())
    pct = 100 * saved / possible if possible > 0 else 0.0
    root = region.capture_root_stream_id
    root_nodes = [node.id for node in nodes if node.interval.stream_id == root]
    if root is not None and not root_nodes:
        raise ACLGraphModelError("capture root stream is absent from graph")
    entered, joined = set(), set()
    if root_nodes:
        for key in order:
            if key == root_nodes[0] or preds[key] & entered:
                entered.add(key)
        for key in reversed(order):
            if key == root_nodes[-1] or succs[key] & joined:
                joined.add(key)
    hazards = []
    for node in nodes:
        x = node.interval
        check_root = root is not None and x.stream_id != root
        # ABI: ACLGraph capture records tasks for replay; cross-stream dependencies and capture boundaries must survive partitioning or fusion.
        if check_root and (not (x.waits_on_capture_root or node.id in entered)
                           or not (x.joined_at_exit or node.id in joined)) or x.aliases_buffer and not x.events_ordered:
            hazards.append(node.id)
    return DAGResult(nodes, tuple(order), tuple(sorted(edges)), starts, finishes,
                     critical, wall, busy, saved, pct, wall-critical,
                     len(producers), tuple(hazards), True,
                     event_delays, without_cross_wall)


def peak_resources(dag):
    """Concurrent resource demand on the solved timeline, not sum of all nodes."""
    changes = defaultdict(lambda: [0, 0])
    for node in dag.nodes:
        start, end = dag.starts[node.id], dag.finishes[node.id]
        if start == end:
            continue
        for j, count in enumerate((node.interval.aic_blocks, node.interval.aiv_blocks)):
            changes[start][j] += count
            changes[end][j] -= count
    peak, current = [0, 0], [0, 0]
    for time in sorted(changes):
        for j in range(2):
            current[j] += changes[time][j]
            peak[j] = max(peak[j], current[j])
    return tuple(peak)


@dataclass(frozen=True, slots=True)
class GraphOccurrence:
    model_id: str
    row_count: int
    start_ns: int
    end_ns: int

    @property
    def span_us(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000


@dataclass(frozen=True, slots=True)
class GraphCapture:
    rows: int
    wall_ns: int | None
    multistream_overlap_ns: int | None
    stream_count: int
    occurrences: tuple[GraphOccurrence, ...]
    incomplete_occurrences: int


def _graph_rows(
    source: RankSource, *, max_rows: int, timeout_s: float,
) -> Iterator[tuple[str | None, Event]]:
    if source.kind == "csv" and source.csv_path:
        path = Path(source.csv_path)
        csv_source = CsvSource(probe_csv(path), rank_id=source.rank_id, rank_index=source.rank_index)
        opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            column = next((i for i, name in enumerate(header) if name.strip().casefold() in
                           {"model id", "graph id", "graph_id", "model_id"}), None)
            raw_index = -1
            model_id = None
            for event in csv_source.iter_events(max_rows=max_rows, timeout_s=timeout_s, strict=True):
                if column is not None:
                    while raw_index < event.locator["row_index"]:
                        row = next(reader)
                        raw_index += 1
                    value = row[column].strip()
                    model_id = value if value.isdecimal() and int(value) != 2**32 - 1 else None
                yield model_id, event
    elif source.kind == "trace" and source.trace_path:
        for index, row in iter_chrome_rows(source.trace_path, timeout_s=timeout_s, max_rows=max_rows):
            event = chrome_event(source, index, row)
            if event is not None:
                yield None, event
    elif source.kind == "db" and source.db_path:
        db = DbSource(probe_db(source.db_path, timeout_s=timeout_s))
        bounds = db.capture_range_ns(timeout_s=timeout_s)
        if bounds is not None:
            events, _ = db.iter_window(Window(*bounds), max_rows=max_rows, timeout_s=timeout_s)
            for event in events:
                yield None, event
    else:
        raise ProfilerUsageError("ACLGraph diagnosis requires device intervals")


def _graph_occurrences(
    model_id: str, events: Sequence[Event],
) -> tuple[list[GraphOccurrence], int]:
    def identity(event: Event) -> tuple[str, str, str]:
        name = collective_kind(event.name) if vendor_operation(event.name) else event.name
        return event.stream_id, event.task_id, name

    ordered = sorted(events, key=lambda event: event.start_ns)
    anchor = identity(ordered[0])
    if not anchor[0].isdecimal() or not anchor[1].isdecimal():
        return [], 1
    boundaries = [i for i, event in enumerate(ordered) if identity(event) == anchor] + [len(ordered)]
    signature = Counter(map(identity, ordered[boundaries[0]:boundaries[1]]))
    occurrences = []
    incomplete = 0
    for first, end in pairwise(boundaries):
        rows = ordered[first:end]
        if Counter(map(identity, rows)) != signature:
            incomplete += 1
            continue
        occurrences.append(GraphOccurrence(
            model_id, len(rows), rows[0].start_ns, max(event.end_ns for event in rows),
        ))
    return occurrences, incomplete


def _stream_overlap(streams: Mapping[str, list[tuple[int, int]]]) -> int | None:
    if not streams:
        return None
    differences: dict[int, int] = defaultdict(int)
    for intervals in streams.values():
        for start, end in merge_intervals(intervals):
            differences[start] += 1
            differences[end] -= 1
    active, previous, overlap = 0, 0, 0
    for timestamp, delta in sorted(differences.items()):
        if active >= 2:
            overlap += timestamp - previous
        active += delta
        previous = timestamp
    return overlap


def scan_rank_graph(source: RankSource, *, max_rows: int, timeout_s: float) -> GraphCapture:
    """Measure device overlap and identify repeated graph entries by exported task identity."""
    streams: dict[str, list[tuple[int, int]]] = defaultdict(list)
    graph_rows: dict[str, list[Event]] = defaultdict(list)
    count = 0
    first = last = None
    for model_id, event in _graph_rows(source, max_rows=max_rows, timeout_s=timeout_s):
        count += 1
        first = event.start_ns if first is None else min(first, event.start_ns)
        last = event.end_ns if last is None else max(last, event.end_ns)
        if event.stream_id.isdecimal():
            streams[event.stream_id].append((event.start_ns, event.end_ns))
        if model_id is not None:
            graph_rows[model_id].append(event)
    occurrences, incomplete = [], 0
    for model_id, rows in graph_rows.items():
        items, skipped = _graph_occurrences(model_id, rows)
        occurrences.extend(items)
        incomplete += skipped
    return GraphCapture(
        count, last - first if first is not None else None, _stream_overlap(streams), len(streams),
        tuple(sorted(occurrences, key=lambda row: row.start_ns)), incomplete,
    )
