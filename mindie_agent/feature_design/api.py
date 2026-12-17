# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public request and finite-domain decision API. No framework initialization."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import Executor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import groupby
from typing import Literal, cast

from .calibration import (
    CalibrationOverlay,
    discover_calibration_overlays,
    load_calibration_overlay,
    parse_calibration_overlay,
)
from .calibration_bench import summarize_calibration
from .catalog import catalog, launch_extensions, recommend
from .certificate import emit_lean_certificate, verify_with_lean
from .choices import Atom as _Atom
from .choices import Cost as _Cost
from .choices import Sets as _Sets
from .choices import axes as _axes
from .choices import frontier as _frontier
from .choices import marginals as _marginals
from .cross_gen_bench import verify_cross_gen_calibration
from .decision import LANES, Engine, Phase, Plan, fraction, worst
from .domain import (
    NS,
    Choice,
    Grid,
    Hardware,
    Mesh,
    Packing,
    Policy,
    Precision,
    Problem,
    Search,
    Slo,
    Work,
    ceil,
    mapping,
)
from .graph import MLA, Edge, Graph, Layer, Matrix, Record, read_graph
from .hardware import MODES, envelope, primitive_metrics, quantile_envelope
from .intervals import solve_envelope, summarize_envelope
from .quantization import checkpoint_names, checkpoints_for, default_checkpoint, descriptor, recipe
from .tails import Acceptance, RoutingLaw, binomial_upper, commits, rank_tail
from .topology import Topology, meshes, partition, topologies
from .topology import restrict as _restrict
from .uncertainty import requested
from .workorders import CalibrationQueue, calibration_workorders, workorders_markdown

__all__ = [
    "CalibrationOverlay",
    "discover_calibration_overlays",
    "load_calibration_overlay",
    "parse_calibration_overlay",
    "MLA",
    "Edge",
    "Graph",
    "Grid",
    "Hardware",
    "Layer",
    "Matrix",
    "Mesh",
    "Packing",
    "Policy",
    "Precision",
    "Problem",
    "Search",
    "Slo",
    "Work",
    "CalibrationQueue",
    "calibration_workorders",
    "summarize_calibration",
    "workorders_markdown",
    "catalog",
    "envelope",
    "checkpoint_names",
    "checkpoints_for",
    "default_checkpoint",
    "descriptor",
    "recipe",
    "emit_lean_certificate",
    "meshes",
    "partition",
    "read_graph",
    "recommend",
    "solve",
    "solve_summary",
    "solve_envelope",
    "primitive_metrics",
    "quantile_envelope",
    "Acceptance",
    "RoutingLaw",
    "binomial_upper",
    "commits",
    "rank_tail",
    "verify_cross_gen_calibration",
    "verify_with_lean",
]


def _mesh(m: Mesh) -> Record:
    return asdict(m) | {"cuts": list(m.cuts)}


def _mapping(row: Plan, engine: Engine) -> Record:
    result: Record = {"plan": row.id, "can": row.status}
    for side, mesh, phase in (
        ("prefill", row.mesh.prefill, row.value.prefill),
        ("decode", row.mesh.decode, row.value.decode),
    ):
        if not phase.stages:
            continue
        options = row.changes | {k: v for k, v in _mesh(mesh).items() if type(v) is int}
        if "shared" in engine.traits:
            options.setdefault("shared_tp", 1)
        if options.get("lookup") == "shard" and options.get("lookup_tp", 1) == 1:
            options["lookup_tp"] = mesh.dp
        sizes = tuple(s.stop - s.start for s in phase.stages)
        pool: Literal["prefill", "decode", "both"] = (
            ("prefill" if side == "prefill" else "decode") if row.mesh.split else "both"
        )
        base = recommend(options, engine.traits, stage_sizes=sizes, pool=pool)
        spec = next(
            x for x in engine.q.recipes if x.name == row.features.get("quantization", "explicit")
        )
        result[pool] = launch_extensions(
            base,
            engine.q.graph,
            engine.q.hw,
            spec,
            options,
            pool,
            derive_draft=engine.q.derive_draft,
        )
        if not row.mesh.split:
            break
    return result


def _targets(row: Plan, engine: Engine) -> Record:
    dag = engine.dag

    def bottlenecks(phase: Phase) -> Record:
        totals: Counter[str] = Counter()
        term_counts: Counter[tuple[str, int]] = Counter()

        def visit(idx: int, copies: int = 1) -> None:
            j = dag.jobs[idx]
            if j.op == "serial":
                for child, n in Counter(j.children).items():
                    visit(child, copies * n)
            elif j.op == "parallel":
                critical = max(j.children, key=lambda i: dag.jobs[i].ns)
                if j.ns > dag.jobs[critical].ns:
                    totals["shared_ports"] += copies * j.ns
                else:
                    visit(critical, copies)
            else:
                totals[j.op] += copies * j.ns
                for term in j.terms:
                    term_counts[j.op, term] += copies

        visit(phase.job)
        load = phase.result.load
        rates = {
            k: ceil(amount * NS, phase.limit)
            for k, amount in zip(LANES, load[:4], strict=True)
            if amount and phase.limit
        }
        port_ns: dict[str, int] = {}
        lanes = dag.rates
        for port, amount, rate in (
            ("hbm", load.hbm, lanes[1]),
            ("fabric", load.fabric, lanes[2]),
            ("ingress", load.ingress, lanes[3]),
            ("egress", load.egress, lanes[11]),
            ("vector_cast", load.dequant_bytes, lanes[6]),
            ("mte1_a", load.mte1_input_bytes, lanes[12]),
            ("mte1_b", load.mte1_bytes, lanes[7]),
            ("mte2_aic", load.mte2_bytes, lanes[8]),
            ("mte2_aiv", load.mte2_vector_bytes, lanes[13]),
            ("mte3", load.mte3_bytes, lanes[9]),
            ("fixpipe_out", load.fixpipe_bytes, lanes[10]),
            ("fixpipe_in", load.fixpipe_input_bytes, lanes[14]),
        ):
            if amount and rate:
                port_ns[port] = ceil(amount * NS, rate)
                if phase.limit:
                    rates[port] = ceil(amount * NS, phase.limit)
        if load.rounds:
            port_ns["fabric"] = port_ns.get("fabric", 0) + load.rounds * lanes[4]
        if load.cube_ticks:
            port_ns["cube"] = ceil(load.cube_ticks * NS, lanes[5])
        elif load.mac:
            port_ns["mac"] = ceil(load.mac * NS, lanes[0])
        hot: list[tuple[int, Record]] = []
        if dag.lanes:
            for (op, tid), count in term_counts.items():
                t = dag.terms[tid]
                if not t.effective_cube_ops:
                    continue
                lane = dag.lanes[t.mode]
                service = ceil(count * t.effective_cube_ops * NS, lane.ops_per_s)
                cast_ns = ceil(count * t.dequant_bytes * NS, lanes[6])
                traffic = ceil(count * t.block * t.reads * NS, lanes[1])
                floor = max(service, cast_ns, traffic)
                hot.append(
                    (
                        floor,
                        {
                            "op": op,
                            "term": tid,
                            "mode": MODES[t.mode],
                            "invocations": count,
                            "rows": t.rows,
                            "cols": t.cols,
                            "copies": t.copies,
                            "calls": t.calls,
                            "weight_reads": t.reads,
                            "storage_bits": t.bits,
                            "cube_k": lane.cube_k,
                            "raw_mac": count * t.mac,
                            "effective_cube_ops": count * t.effective_cube_ops,
                            "hbm_bytes": count * t.block * t.reads,
                            "cube_ns": service,
                            "weight_read_ns": traffic,
                            "vector_cast_ns": cast_ns,
                            "tile_fill_per_mille": 2000 * t.mac // t.effective_cube_ops,
                            "dequant_bytes": count * t.dequant_bytes,
                        },
                    )
                )
        hot.sort(key=lambda x: -x[0])
        return {
            "critical_path_ns": dict(totals.most_common()),
            "necessary_rates_per_s": rates,
            "port_floor_ns": port_ns,
            "critical_matrix_terms": [x for _, x in hot[:8]],
        }

    t = row.value
    return {
        "plan": row.id,
        "window_capacity_tps": t.window_capacity(engine.q),
        "prefill": bottlenecks(t.prefill),
        "decode": bottlenecks(t.decode),
        "minimum_bandwidths": dict(row.bandwidths),
        "max_collective_round_ns": row.round_limit,
        "violations": [g.report() for g in t.gaps],
    }


_Changes = dict[frozenset[tuple[str, _Atom]], tuple[bool, int]]


def _minimal(changes: _Changes) -> _Changes:
    # Strict subsets only. A tie keeps the first witness, then the first open row.
    kept: _Changes = {}
    for edit in sorted(changes, key=len):
        if not any(b < edit for b in kept):
            kept[edit] = changes[edit]
    return kept


def _edits(changes: _Changes) -> list[Record]:
    return [
        {"changes": dict(sorted(edit)), "plan": rank[1]}
        for edit, rank in sorted(_minimal(changes).items(), key=lambda item: item[1])
    ]


def _record_change(changes: _Changes, row: Plan, baseline: Choice) -> None:
    edit = frozenset((k, v) for k, v in row.changes.items() if v != baseline[k])
    rank = (row.status != "witness", row.id)
    if edit not in changes or rank < changes[edit]:
        changes[edit] = rank


def _worth(rows: list[Plan], engine: Engine) -> Record:
    # Strict dominance. Keep all ties. Group equal objective vectors before
    # comparison, so repeated topologies do not incur a quadratic penalty.
    feasible = [r for r in rows if r.status == "witness"]
    by_cost: dict[tuple[int, int, int, Fraction], list[int]] = {}
    for r in feasible:
        by_cost.setdefault(r.cost, []).append(r.id)
    front = _frontier(by_cost)
    eligible = [
        r
        for r in rows
        if r.trial and not r.missing and all(g.resource == "hbm_bytes" for g in r.value.gaps)
    ]
    curve: list[Record] = []
    best: Fraction | None = None
    for cap, group in groupby(sorted(eligible, key=lambda r: r.cost[0]), key=lambda r: r.cost[0]):
        options = list(group)

        def score(x: Plan) -> Fraction:
            return x.cost[3] if x.value.decode.tokens_milli else Fraction(x.cost[2])

        speed = min(map(score, options))
        if best is None or speed < best:
            best = speed
            curve.append(
                {
                    "hbm_bytes": cap,
                    "latency_ns": fraction(best),
                    "plans": [x.id for x in options if score(x) == best],
                }
            )
    return {
        "pareto": sorted(i for k in front for i in by_cost[k]),
        "quality_equivalence_assumed": len(engine.q.recipes) > 1,
        "pending": [r.id for r in rows if r.status == "open"],
        "threshold_scope": "evaluated_legal_plans"
        if any(r.screen for r in rows)
        else "legal_plans",
        "switching_thresholds": {
            "hbm_bytes": curve,
            "bandwidth_bytes_per_s": {
                k: [{"plan": r.id, "at": v} for r in rows for key, v in r.bandwidths if k == key]
                for k in engine.q.search.bandwidths
            },
            "mtp": [
                {"plan": r.id, **r.speculation(engine.dag)} for r in rows if r.trial and r.baseline
            ],
        },
    }


def _domain(rows: list[Plan], engine: Engine) -> Record:
    live = [r for r in rows if r.status != "excluded"]
    witnesses = [r.id for r in live if r.status == "witness"]
    known = [r for r in rows if r.trial]
    # Every surviving assignment is a leaf with siblings represented by
    # either another leaf or the root of an excluded suffix.
    full_sets: _Sets = defaultdict(set)
    live_sets: _Sets = defaultdict(set)
    if live:
        for row in rows:
            available = row.status != "excluded"
            for key, value in _axes(row).items():
                full_sets[key].add(value)
                if available:
                    live_sets[key].add(value)
    forced, minima, alternatives = _marginals(full_sets, live_sets)
    baseline = rows[0].features | {
        "disaggregate": engine.q.search.deployments[0] == "disaggregated"
    }
    changes: _Changes = {}
    for r in live:
        _record_change(changes, r, baseline)
        if changes.get(frozenset()) == (False, r.id):
            break
    minimal = _edits(changes)
    reductions: list[Record] = []
    uniform: Record = {}
    targets: list[Record] = []
    worth = _worth(rows, engine)
    ids = {cast(int, x["plan"]) for x in minimal} | set(cast(list[int], worth["pareto"]))
    if live:
        leader = min(live, key=lambda r: (r.status != "witness", r.cost[3], r.cost[2], r.id))
        targets.append(_targets(leader, engine))
    elif known:
        gaps = [{g.resource: g for g in r.value.gaps} for r in known]
        for key in sorted(set.intersection(*(set(x) for x in gaps))):
            reductions.append(min((x[key] for x in gaps), key=lambda g: g.reduction).report())
        leader, limit = worst(known)
        uniform = {"plan": leader.id, **limit.report()}
        targets.append(_targets(leader, engine))
        ids.add(leader.id)
    return {
        "plans": [r.id for r in rows],
        "can": {
            "status": "witness" if witnesses else "open" if live else "excluded",
            "witnesses": witnesses,
            "open": [r.id for r in live if r.status == "open"],
            "excluded": [r.id for r in rows if r.status == "excluded"],
        },
        "must": {
            "forced_mechanisms": forced,
            "minimum_values": minima,
            "remaining_alternatives": alternatives,
            "conditional": bool(live and not witnesses),
            "minimal_feature_sets": minimal,
            "vllm_feature_mapping": [_mapping(r, engine) for r in rows if r.id in ids],
            "operator_and_system_targets": targets,
            "reduction_scope": "evaluated_legal_plans"
            if any(r.screen for r in rows)
            else "legal_plans",
            "common_reductions": reductions,
            "minimum_bottleneck_reduction": uniform,
        },
        "worth": worth,
    }


def solve(request: Record | Problem) -> Record:
    """Enumerate the complete declared domain. Feature axis order defines the baseline."""
    if isinstance(request, dict) and requested(request):
        return solve_envelope(request)
    q = request if isinstance(request, Problem) else Problem.parse(mapping(request, "request"))
    engine = Engine(q)
    rows: list[Plan] = []
    fixed = []
    topologies = []
    for group in engine.enumerate():
        mesh = group[0].mesh
        topologies.append(
            {"mode": mesh.mode, "prefill": _mesh(mesh.prefill), "decode": _mesh(mesh.decode)}
        )
        fixed.append(_domain(group, engine))
        rows.extend(group)
    search = q.search
    joint = fixed[0] if len(fixed) == 1 else _domain(rows, engine)
    worth = cast(Record, joint["worth"])
    witnesses = sum(r.status == "witness" for r in rows)
    stats = engine.stats()
    stats["dominance_pruned"] = witnesses - len(cast(list[int], worth["pareto"]))
    stats["surviving_witnesses"] = witnesses
    stats["pareto_plans"] = len(cast(list[int], worth["pareto"]))
    space = {
        "auto": q.auto,
        "prune": q.prune,
        "dominance_stage": "after_exact_cost",
        "raw_axes": [[k, list(v)] for k, v in q.raw_axes.items()],
        "collapsed_axes": [key for key in q.raw_axes if key not in q.axes],
        "statistics": stats,
        "axes": [[k, list(v)] for k, v in q.axes.items()],
        "deployments": list(search.deployments),
        "prefill_devices": list(search.prefill_devices),
        "bandwidths": list(search.bandwidths),
        **{
            k: {a: list(b) for a, b in asdict(g).items()}
            for k, g in (
                ("mesh", search.mesh),
                ("prefill", search.prefill),
                ("decode", search.decode),
            )
        },
    }
    return {
        "schema": "feature-design/2",
        "space": space,
        "graph": q.graph.summary()
        | {
            "exact_source_bounds": engine.links.exact,
            "inline": {} if q.graph.identifier else json.loads(json.dumps(asdict(q.graph))),
            "effective_fanout": next(
                (
                    layer.routed
                    for layer in q.graph.layers
                    if layer.zero_experts and layer.routed_known
                ),
                None,
            ),
        },
        "hardware": q.hw.report(),
        "quantization": [x.report() for x in q.recipes],
        "selection_source": q.selection,
        "derived_draft": q.derive_draft,
        "proposal_positions": q.proposed,
        "workload": asdict(q.work),
        "slo": asdict(q.slo),
        "precision": asdict(q.precision),
        "assume": sorted(q.assume),
        "baseline": {k: v[0] for k, v in q.axes.items()}
        | {"disaggregate": q.search.deployments[0] == "disaggregated"},
        "topologies": topologies,
        "plans": [r.report(engine.dag, q) for r in rows],
        "fixed": fixed,
        "joint": joint,
        "ledger": engine.ledger(),
    }


@dataclass(frozen=True, slots=True)
class _Point:
    plan: int
    topology: int
    choices: Choice
    cost: _Cost
    pending: bool

    @property
    def rank(self) -> tuple[bool, Fraction, int, int, int, int]:
        hbm, host, prefill, tpot = self.cost
        return self.pending, tpot, prefill, hbm, host, self.plan

    def report(self) -> Record:
        hbm, host, prefill, tpot = self.cost
        return {
            "plan": self.plan,
            "topology": self.topology,
            "features": self.choices,
            "hbm_bytes": hbm,
            "host_bytes": host,
            "prefill_ns": prefill,
            "tpot_ns": fraction(tpot),
        }


@dataclass(frozen=True, slots=True)
class _Group:
    counts: Counter[str]
    statistics: Counter[str]
    universe: _Sets
    survivors: _Sets
    changes: _Changes
    frontier: tuple[_Point, ...]
    best: _Point | None


def _group(job: tuple[Problem, int, Topology]) -> _Group:
    q, index, mesh = job
    engine = Engine(_restrict(q, mesh))
    (rows,) = engine.enumerate()
    if rows[0].mesh != mesh:
        raise ValueError("fixed grid changed the topology")
    # Use the global baseline even in a group with the other deployment mode.
    baseline = engine.base | {"disaggregate": q.search.deployments[0] == "disaggregated"}
    counts: Counter[str] = Counter()
    prices: dict[_Cost, list[_Point]] = defaultdict(list)
    changes: _Changes = {}
    universe: _Sets = defaultdict(set)
    survivors: _Sets = defaultdict(set)
    best: _Point | None = None
    for row in rows:
        status = row.status
        counts[status] += 1
        for key, value in _axes(row).items():
            universe[key].add(value)
            if status != "excluded":
                survivors[key].add(value)
        if status == "excluded":
            continue
        _record_change(changes, row, baseline)
        p = _Point(row.id, index, row.features, row.cost, status == "open")
        if status == "witness":
            prices[p.cost].append(p)
        if best is None or p.rank < best.rank:
            best = p
    stats = Counter({k: cast(int, v) for k, v in engine.stats().items()})
    return _Group(
        counts,
        stats,
        universe,
        survivors,
        _minimal(changes),
        tuple(p for cost in _frontier(prices) for p in prices[cost]),
        best,
    )


def _selected(q: Problem, mesh: Topology, p: _Point) -> Record:
    spec = next(r for r in q.recipes if r.name == p.choices.get("quantization", "explicit"))
    axes: dict[str, tuple[_Atom, ...]] = {k: (v,) for k, v in p.choices.items()}
    locked = replace(
        _restrict(q, mesh),
        recipes=(spec,),
        precision=spec.fmt,
        raw_axes=axes,
        axes=axes,
        auto=False,
        prune=False,
    )
    report = solve(locked)
    (row,) = cast(list[Record], report["plans"])
    h, b, t, d = p.cost
    if (
        row["can"] != ("open" if p.pending else "witness")
        or row["hbm_bytes"] != h
        or row["host_bytes"] != b
        or row["tpot_ns"] != fraction(d)
        or cast(Record, row["prefill"])["time_ns"] != t
    ):
        raise ValueError("selected point changed during ledger reconstruction")
    return {"plan": p.plan, "topology": p.topology, "report": report}


def solve_summary(request: Record | Problem, *, executor: Executor | None = None) -> Record:
    """Exact Can, Must and Worth without retaining every candidate ledger.

    Each worker reduces a complete topology. Merge in enumeration order to
    preserve row IDs. The optional executor and its lifetime belong to the
    caller. Only selected.report is a single-plan Lean certificate input.
    """
    if isinstance(request, dict) and requested(request):
        return summarize_envelope(request, executor)
    q = request if isinstance(request, Problem) else Problem.parse(mapping(request, "request"))
    grids = list(topologies(q))
    if not grids:
        raise ValueError("no topology satisfies the specified grid and pool constraints")
    jobs = ((q, i, t) for i, t in enumerate(grids))
    results = map(_group, jobs) if executor is None else executor.map(_group, jobs)
    counts: Counter[str] = Counter()
    statistics: Counter[str] = Counter()
    universe: _Sets = defaultdict(set)
    survivors: _Sets = defaultdict(set)
    prices: dict[_Cost, list[_Point]] = defaultdict(list)
    changes: _Changes = {}
    best: _Point | None = None
    for group in results:
        offset = statistics["certificate_rows"]
        statistics.update(group.statistics)
        counts.update(group.counts)
        for k, values in group.universe.items():
            universe[k].update(values)
        for k, values in group.survivors.items():
            survivors[k].update(values)
        for edit, (pending, j) in group.changes.items():
            rank = pending, j + offset
            if edit not in changes or rank < changes[edit]:
                changes[edit] = rank
        for point in group.frontier:
            prices[point.cost].append(replace(point, plan=offset + point.plan))
        if group.best is not None:
            p = replace(group.best, plan=offset + group.best.plan)
            if best is None or p.rank < best.rank:
                best = p
    forced, minima, options = _marginals(universe, survivors)
    front = sorted((p for key in _frontier(prices) for p in prices[key]), key=lambda p: p.plan)
    statistics["surviving_witnesses"] = counts["witness"]
    statistics["pareto_plans"] = len(front)
    statistics["dominance_pruned"] = counts["witness"] - len(front)
    status = "excluded" if best is None else "open" if best.pending else "witness"
    return {
        "schema": "feature-design/summary/1",
        "statistics": dict(statistics),
        "topologies": [
            {"mode": t.mode, "prefill": _mesh(t.prefill), "decode": _mesh(t.decode)} for t in grids
        ],
        "can": {
            "status": status,
            "counts": {s: counts[s] for s in ("witness", "open", "excluded")},
        },
        "must": {
            "forced_mechanisms": forced,
            "minimum_values": minima,
            "remaining_alternatives": options,
            "minimal_feature_sets": _edits(changes),
            "conditional": status == "open",
        },
        "worth": {
            "pareto": [p.report() for p in front],
            "quality_equivalence_assumed": len(q.recipes) > 1,
        },
        "selected": _selected(q, grids[best.topology], best) if best is not None else {},
    }
