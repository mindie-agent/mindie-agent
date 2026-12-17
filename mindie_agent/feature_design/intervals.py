# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Distribution-aware Can / Must / Worth over a common finite candidate domain."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import Executor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import groupby
from typing import cast

from .assessment import VERDICTS, Assessment, Point, Verdict, evaluate, thresholds
from .choices import Cost, Sets, axes, frontier, marginals
from .decision import Engine, Plan
from .domain import Choice, Mesh, mapping
from .graph import Record
from .hardware import primitive_metrics
from .service import Schedule
from .tails import TIERS
from .topology import Topology, restrict, topologies
from .uncertainty import Scenarios, parse_scenarios


def _mesh(mesh: Mesh) -> Record:
    return asdict(mesh) | {"cuts": list(mesh.cuts)}


class _Domain:
    def __init__(self) -> None:
        self.plans: list[int] = []
        self.by_status: dict[Verdict, list[int]] = {key: [] for key in VERDICTS}
        self.all: Sets = defaultdict(set)
        self.possible: Sets = defaultdict(set)
        self.robust: Sets = defaultdict(set)
        self.prices: dict[Cost, list[int]] = defaultdict(list)
        self.optimistic: dict[Cost, list[int]] = defaultdict(list)

    def add(self, row: Plan, assessment: Assessment | None) -> None:
        self.plans.append(row.id)
        status = assessment.status if assessment else "excluded"
        self.by_status[status].append(row.id)
        for key, value in axes(row).items():
            self.all[key].add(value)
            if status != "excluded":
                self.possible[key].add(value)
            if status == "robust_witness":
                self.robust[key].add(value)
        if assessment and status != "excluded":
            self.optimistic[assessment.points[0].cost].append(row.id)
            if status == "robust_witness":
                self.prices[assessment.points[2].cost].append(row.id)

    def merge(self, part: _Domain) -> None:
        offset = len(self.plans)
        self.plans.extend(offset + i for i in part.plans)
        for key, ids in part.by_status.items():
            self.by_status[key].extend(offset + i for i in ids)
        for src, dst in (
            (part.possible, self.possible),
            (part.robust, self.robust),
            (part.all, self.all),
        ):
            for axis, values in src.items():
                dst[axis].update(values)
        for costs, combined in ((part.optimistic, self.optimistic), (part.prices, self.prices)):
            for price in frontier(costs):
                combined[price].extend(offset + i for i in costs[price])

    def _must(self, subset: Sets) -> Record:
        forced, minima, alternatives = marginals(self.all, subset)
        return {
            "forced_mechanisms": forced,
            "minimum_values": minima,
            "remaining_alternatives": alternatives,
        }

    def report(self) -> Record:
        verdict = next(k for k, v in self.by_status.items() if v)

        def pareto(costs: dict[Cost, list[int]]) -> list[int]:
            return sorted(i for cost in frontier(costs) for i in costs[cost])

        can: Record = {"status": verdict, "counts": {k: len(v) for k, v in self.by_status.items()}}
        can.update((key, ids) for key, ids in self.by_status.items())
        return {
            "plans": self.plans,
            "can": can,
            "must": self._must(self.possible) | {"for_robust": self._must(self.robust)},
            "worth": {"pareto": pareto(self.prices), "optimistic_pareto": pareto(self.optimistic)},
        }


class _LedgerExport:
    def __init__(self, dag: Schedule) -> None:
        self.dag = dag
        self.paths: list[Record] = []
        self.ids: dict[tuple[Engine, tuple[int, ...]], int] = {}
        self.tails: list[Record] = []
        self.tail_ids: dict[str, int] = {}

    def path(self, engine: Engine, body: tuple[int, ...]) -> int:
        """Preserve layer ranges and every routed microbatch without expanding repeated layers."""
        key = engine, body
        if key not in self.ids:
            runs: list[Record] = []
            for cell, items in groupby(body):
                bill = engine.dag.cells[cell]
                count = sum(1 for _ in items)
                routes = []
                for part in (bill, *(bill.draft_layers[k] for k in bill.draft_order)):
                    if not part.rank_tails:
                        continue
                    cursor = 0
                    for _, inputs in part.routes:
                        _, suffix = divmod(inputs[7], inputs[8])
                        size = 1 + int(bool(suffix))
                        indices = []
                        for repeats, proof in part.rank_tails[cursor : cursor + size]:
                            record = proof.report()
                            encoded = json.dumps(record, separators=(",", ":"))
                            if encoded not in self.tail_ids:
                                self.tail_ids[encoded] = len(self.tails)
                                self.tails.append(record)
                            indices.append([repeats, self.tail_ids[encoded]])
                        routes.append(
                            {
                                "geometry": list(inputs[:10]),
                                "rank_tails": indices,
                                "iterations": part.iterations,
                            }
                        )
                        cursor += size
                    if cursor != len(part.rank_tails):
                        raise ValueError("missing route witness for a microbatch")
                runs.append(
                    {
                        "count": count,
                        "job": self.dag.project(engine.dag, bill.job),
                        "routes": routes,
                    }
                )
            self.ids[key] = len(self.paths)
            self.paths.append({"layers": runs})
        return self.ids[key]

    def point(self, engine: Engine, point: Point) -> Record:
        report = point.report(self.dag)
        report["paths"] = [
            self.path(engine, phase.body) for phase in (point.trial.prefill, point.trial.decode)
        ]
        return report

    def report(self) -> Record:
        return {
            "jobs": [x.report() for x in self.dag.nodes],
            "paths": self.paths,
            "rank_tails": self.tails,
        }


def _identity(s: Scenarios) -> str:
    q = s.physical
    data = [
        q.graph.identifier or asdict(q.graph),
        q.hw.sku,
        q.hw.devices,
        q.hw.hbm_bytes,
        q.hw.host_bytes,
        asdict(q.work),
        asdict(q.slo),
        sorted(q.assume),
        [r.report() for r in q.recipes],
        q.hw.vector_cast_bytes_per_s,
        s.hardware.rate_quantile,
        s.hardware.latency_quantile,
        s.hardware.fabric_scope,
        s.report(),
    ]
    if s.hardware.calibration:
        data.append(s.hardware.calibration.sha256)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]


def solve_envelope(request: Record) -> Record:
    """Export a replayable three-tier schedule. Point inputs keep their Phase 2 meaning."""
    return _solve(parse_scenarios(mapping(request, "request")))


def _before(value: Assessment, dag: Schedule) -> Verdict:
    if not value.points[0].fits:
        return "excluded"
    active = value.points[0].mask | value.points[1].mask | value.points[2].mask
    if value.missing or any(
        active & (1 << i) and b.conservative is None for i, b in enumerate(dag.original.lanes)
    ):
        return "open"
    tail = value.points[2]
    pre, dec = (dag.nodes[j].before[2] for j in tail.roots)
    return (
        "robust_witness"
        if tail.fits_capacity and tail.limits.fits(pre, dec)
        else "quantile_sensitive"
    )


def _solve(s: Scenarios) -> Record:
    q = s.physical
    engines = s.engines()
    dag = Schedule(s.hardware)
    ledger = _LedgerExport(dag)
    identifier = _identity(s)
    joint = _Domain()
    fixed = []
    topologies = []
    plans = []
    before: list[Verdict] = []
    for group in engines[0].enumerate():
        local = _Domain()
        mesh = group[0].mesh
        layout = {"mode": mesh.mode, "prefill": _mesh(mesh.prefill), "decode": _mesh(mesh.decode)}
        topologies.append(layout)
        for row in group:
            value = evaluate(s, engines, dag, row) if row.trial else None
            before.append(_before(value, dag) if value else "excluded")
            joint.add(row, value)
            local.add(row, value)
            rec: Record = {
                "id": row.id,
                "topology": row.topology,
                "features": row.features,
                "quantization": row.features.get("quantization", "explicit"),
                "conflict": row.conflict,
                "unsupported_modes": list(row.rejected),
                "multiplicity": row.factor,
                "screen": list(row.screen),
                "prefix_length": row.depth,
                "quantized": row.projections,
                "exclusion": (
                    ""
                    if value and value.status != "excluded"
                    else "physical"
                    if value
                    else "screen"
                    if row.screen
                    else "unsupported"
                    if row.rejected
                    else "structural"
                ),
                "can": value.status if value else "excluded",
            }
            if value:
                rec.update(
                    {
                        "missing": list(value.missing),
                        "uncalibrated_lanes": list(value.lanes),
                        "commits": value.accepted.report(),
                        "cuts": [list(row.value.prefill.cuts), list(row.value.decode.cuts)],
                        "points": {
                            name: ledger.point(engine, point)
                            for name, engine, point in zip(
                                TIERS, engines, value.points, strict=True
                            )
                        },
                        "thresholds": thresholds(s, value, dag),
                        "physical_violation_probability": [1, 1]
                        if not value.points[0].fits
                        else None,
                    }
                )
            key = json.dumps([layout, row.features, rec.get("cuts", [])], sort_keys=True)
            rec["decision_id"] = identifier + "-" + hashlib.sha256(key.encode()).hexdigest()[:16]
            plans.append(rec)
        fixed.append(local.report())
    outstanding = [
        m.key
        for m in primitive_metrics(q.hw.sku, overlay="base")
        if not m.complete and m.status != "unsupported"
    ]
    done = {m.key for m in s.hardware.calibration.supplements} if s.hardware.calibration else set()
    return {
        "schema": "feature-design/3",
        "graph": q.graph.summary(),
        "hardware": s.hardware.report()
        | {"devices": q.hw.devices, "hbm_bytes": q.hw.hbm_bytes, "host_bytes": q.hw.host_bytes},
        "workload": asdict(q.work),
        "slo": asdict(q.slo),
        "proposal_positions": q.proposed,
        "assume": sorted(q.assume),
        "distribution": s.report(),
        "quantization": [r.report() for r in q.recipes],
        "space": {
            "statistics": engines[0].stats(),
            "axes": [[k, list(v)] for k, v in q.axes.items()],
            "quality_equivalence_assumed": len(q.recipes) > 1,
        },
        "topologies": topologies,
        "plans": plans,
        "closure": {
            "before": before,
            "open_before": before.count("open"),
            "open_after": len(joint.by_status["open"]),
            "resolved": [
                i for i, v in enumerate(before) if v == "open" and plans[i]["can"] != "open"
            ],
            "excluded_before": [i for i, v in enumerate(before) if v == "excluded"],
            "pending_before": outstanding,
            "pending_after": [k for k in outstanding if k not in done],
        },
        "ledger": ledger.report(),
        "fixed": fixed,
        "joint": joint.report(),
    }


@dataclass(frozen=True, slots=True)
class _Selection:
    status: Verdict
    cost: Cost
    topology: int
    features: Choice
    plan: int

    @property
    def rank(self) -> tuple[int, Fraction, int, int, int, int]:
        h, b, p, d = self.cost
        return VERDICTS.index(self.status), d, p, h, b, self.plan


def _summary_part(
    job: tuple[Scenarios, int, Topology],
) -> tuple[_Domain, Record, _Selection | None]:
    s, index, mesh = job
    restricted = replace(s, physical=restrict(s.physical, mesh))
    engines = restricted.engines()
    dag = Schedule(s.hardware)
    domain = _Domain()
    best = None
    (rows,) = engines[0].enumerate()
    for row in rows:
        value = evaluate(restricted, engines, dag, row) if row.trial else None
        domain.add(row, value)
        if not value or value.status == "excluded":
            continue
        cost = value.points[0 if value.status == "open" else 2].cost
        current = _Selection(value.status, cost, index, row.features, row.id)
        if best is None or current.rank < best.rank:
            best = current
    for costs in (domain.prices, domain.optimistic):
        remaining = set(frontier(costs))
        for key in list(costs):
            if key not in remaining:
                del costs[key]
    return domain, engines[0].stats(), best


def summarize_envelope(request: Record, executor: Executor | None) -> Record:
    """Reduce fixed grids independently and rebuild the highest-ranked point with its full proof."""
    s = parse_scenarios(request)
    q = s.physical
    grids = list(topologies(q))
    if not grids:
        raise ValueError("no topology satisfies the specified grid and pool constraints")
    jobs = ((s, i, t) for i, t in enumerate(grids))
    parts = map(_summary_part, jobs) if executor is None else executor.map(_summary_part, jobs)
    global_domain = _Domain()
    stats: Counter[str] = Counter()
    best = None
    for domain, counts, pick in parts:
        if pick:
            pick = replace(pick, plan=pick.plan + len(global_domain.plans))
            if best is None or pick.rank < best.rank:
                best = pick
        global_domain.merge(domain)
        stats.update(cast(dict[str, int], counts))
    selected: Record = {}
    if best:
        axes: dict[str, tuple[int | bool | str, ...]] = {k: (v,) for k, v in best.features.items()}
        restricted = replace(
            restrict(q, grids[best.topology]), axes=axes, raw_axes=axes, auto=False, prune=False
        )
        locked = _solve(replace(s, physical=restricted))
        if mapping(mapping(locked["joint"], "joint")["can"], "can")["status"] != best.status:
            raise ValueError("fixed selection changed interval status")
        selected = {"plan": best.plan, "topology": best.topology, "report": locked}
    return {
        "schema": "feature-design/summary/3",
        "statistics": dict(stats),
        "topologies": [
            {"mode": t.mode, "prefill": _mesh(t.prefill), "decode": _mesh(t.decode)} for t in grids
        ],
        **global_domain.report(),
        "selected": selected,
    }
