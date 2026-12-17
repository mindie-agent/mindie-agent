# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose common placement, serial stage schedules and the service inequalities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from math import prod
from typing import Literal

from .algebra import Job, LayerBill, Ledger, Load, PrefixRange, layout_error, profile, spans
from .catalog import conflict
from .domain import NS, Choice, Mesh, PhaseName, Policy, Problem
from .graph import Record
from .planner import BOUND_AXES, REASONS, Screen
from .tails import RoutingLaw
from .topology import (
    Links,
    Span,
    Topology,
    boundaries,
    dependencies,
    partition,
    topologies,
)

Status = Literal["excluded", "open", "witness"]
LANES = ("mac", "hbm", "fabric", "ingress")
SCALE = NS // 1000


def fraction(x: Fraction) -> list[int]:
    return [x.numerator, x.denominator]


@dataclass(frozen=True, slots=True)
class Gap:
    resource: str
    demand: int
    limit: int

    @property
    def reduction(self) -> Fraction:
        return Fraction(self.demand - self.limit, self.demand)

    def report(self) -> Record:
        return {
            "resource": self.resource,
            "demand": self.demand,
            "limit": self.limit,
            "reduce_by": fraction(self.reduction),
        }


@dataclass(frozen=True, slots=True)
class Stage:
    start: int
    stop: int
    hbm_bytes: int
    host_bytes: int
    state_bytes: int
    prompt_state_bytes: int
    boundary_bytes: int
    job: int

    def report(self, ledger: Ledger) -> Record:
        return {
            "start": self.start,
            "stop": self.stop,
            "hbm_bytes": self.hbm_bytes,
            "host_bytes": self.host_bytes,
            "state_bytes": self.state_bytes,
            "prompt_state_bytes": self.prompt_state_bytes,
            "boundary_bytes": self.boundary_bytes,
            "job": self.job,
            "duration_ns": ledger.jobs[self.job].ns,
        }


@dataclass(frozen=True, slots=True)
class Phase:
    body: tuple[int, ...]
    stages: tuple[Stage, ...]
    residual: int
    edges: tuple[tuple[Span, int], ...]
    job: int
    result: Job
    tokens_milli: int
    limit: int
    handoff: int = 0

    @property
    def cuts(self) -> tuple[int, ...]:
        return tuple(x.start for x in self.stages[1:])

    @property
    def ns(self) -> int:
        return self.result.ns

    @property
    def boundary(self) -> int:
        return sum(s.boundary_bytes for s in self.stages)

    @property
    def host(self) -> int:
        return sum(s.host_bytes for s in self.stages)

    def report(self, dag: Ledger) -> Record:
        return {
            "layers": [[i, len(list(v))] for i, v in groupby(self.body)],
            "cuts": list(self.cuts),
            "residual_bytes": self.residual,
            "crossings": [[e.owner, e.last, e.kind, size] for e, size in self.edges],
            "boundary_bytes": self.boundary,
            "handoff_bytes": self.handoff,
            "job": self.job,
            "time_ns": self.ns,
            "limit_ns": self.limit,
            "work": dict(self.result.load._asdict()) | {"raw_mac": self.result.load.mac},
            "tokens_milli": self.tokens_milli,
            "tps_upper": [self.tokens_milli * SCALE, self.ns] if self.ns else None,
            "stages": [s.report(dag) for s in self.stages],
        }


@dataclass(frozen=True, slots=True)
class Trial:
    prefill: Phase
    decode: Phase
    split: bool
    commits: int  # milli-tokens per request, including the target model's token
    gaps: tuple[Gap, ...] = ()

    @property
    def hbm(self) -> int:
        return max(s.hbm_bytes for s in (*self.prefill.stages, *self.decode.stages))

    @property
    def host(self) -> int:
        return (
            self.prefill.host + self.decode.host
            if self.split
            else max(self.prefill.host, self.decode.host)
        )

    @property
    def objectives(self) -> tuple[int, int, int, Fraction]:
        return self.hbm, self.host, self.prefill.ns, Fraction(self.decode.ns * 1000, self.commits)

    def contention(self, q: Problem) -> tuple[int, int, int]:
        # Fractions of one second consumed by the two classes of batches.
        # Independent pools must each fit, colocated work shares the second.
        if self.split or not q.slo.simultaneous or not self.decode.tokens_milli:
            return 0, 0, 0
        p, d = self.prefill.tokens_milli, self.decode.tokens_milli
        return q.slo.prefill_tps * d, q.slo.decode_tps * p, p * d * SCALE

    def checked(self, q: Problem) -> Trial:
        p, d = self.prefill, self.decode
        a, b, limit = self.contention(q)
        checks = [
            ("hbm_bytes", self.hbm, q.hw.hbm_bytes),
            ("host_bytes", self.host, q.hw.host_bytes),
            ("prefill_ns", p.ns, p.limit),
            ("decode_ns", d.ns, d.limit),
            ("shared_window", a * p.ns + b * d.ns, limit),
        ]
        for name, phase in (("prefill", p), ("decode", d)):
            for lane, amount, rate in zip(
                LANES, phase.result.load[:4], q.hw.rates[:4], strict=True
            ):
                if rate:
                    checks.append((name + "." + lane, amount, phase.limit * rate // NS))
        return replace(
            self, gaps=tuple(Gap(k, x, y) for k, x, y in checks if y is not None and x > y)
        )

    def window_capacity(self, q: Problem) -> dict[str, int]:
        """Rate ceiling holding the other target fixed, before capacity and latency tests."""
        p, d = self.prefill, self.decode

        def upper(x: Phase, y: Phase, other: int) -> int:
            if not x.ns:
                return 0
            if self.split or not q.slo.simultaneous or not y.ns:
                return x.tokens_milli * SCALE // x.ns
            room = max(0, y.tokens_milli * SCALE - y.ns * other)
            return x.tokens_milli * room // (x.ns * y.tokens_milli)

        return {"prefill": upper(p, d, q.slo.decode_tps), "decode": upper(d, p, q.slo.prefill_tps)}

    def maximum_round(self, q: Problem, dag: Ledger, parallel: bool) -> int | None:
        p, d = self.prefill, self.decode
        u, v = p.result.load.rounds, d.result.load.rounds
        if not (u or v):
            return None
        a, b, total = self.contention(q)
        if not parallel:
            p0 = p.ns - u * dag.rates[4]
            d0 = d.ns - v * dag.rates[4]
            lines = ((p.limit - p0, u), (d.limit - d0, v), (total - a * p0 - b * d0, a * u + b * v))
            if any(left < 0 for left, _ in lines):
                return -1
            return min(left // slope for left, slope in lines if slope)

        # Every pair of affine paths imposes a necessary and sufficient
        # inequality on the same latency. No numerical threshold search.
        xs, ys = dag.round_lines(p.job), dag.round_lines(d.job)
        bounds = [(p.limit - y, s) for s, y in xs] + [(d.limit - y, s) for s, y in ys]
        if a or b:
            bounds.extend((total - a * y - b * v0, a * s + b * t) for s, y in xs for t, v0 in ys)
        if any(left < 0 for left, _ in bounds):
            return -1
        return min(left // s for left, s in bounds if s)

    def minimum_rate(self, q: Problem, dag: Ledger, lane: int) -> int | None:
        """Exact byte/s threshold for this construction with fixed cuts.

        -1 records a deadline impossible even at one nanosecond per
        nonempty DMA. Zero traffic has no sensitivity and returns None.
        """
        p, d = self.prefill, self.decode
        total_work = p.result.load[lane] + d.result.load[lane]
        if not total_work:
            return None
        a, b, limit = self.contention(q)

        def fits(rate: int) -> bool:
            mac, hbm, fabric, ingress, latency = dag.rates[:5]
            rates = (
                mac,
                rate if lane == 1 else hbm,
                rate if lane == 2 else fabric,
                rate if lane == 3 else ingress,
                latency,
                *dag.rates[5:],
            )
            memo: dict[int, int] = {}
            x, y = dag.at(p.job, rates, memo), dag.at(d.job, rates, memo)
            return x <= p.limit and y <= d.limit and a * x + b * y <= limit

        low, high = 0, total_work * NS
        if not fits(high):
            return -1
        while low + 1 < high:
            mid = (low + high) // 2
            if fits(mid):
                high = mid
            else:
                low = mid
        return high


@dataclass(frozen=True, slots=True)
class Plan:
    id: int
    topology: int
    mesh: Topology
    features: Choice
    conflict: str = ""
    trial: Trial | None = None
    missing: tuple[str, ...] = ()
    robust: Trial | None = None
    baseline: int = 0
    round_limit: int | None = None
    bandwidths: tuple[tuple[str, int], ...] = ()
    quantized: tuple[bool, bool] = (False, False)
    rejected: tuple[str, ...] = ()
    screen: tuple[int, ...] = ()
    factor: int = 1
    depth: int = 0

    @property
    def projections(self) -> Choice:
        return {"weight_quantized": self.quantized[0], "kv_quantized": self.quantized[1]}

    @property
    def status(self) -> Status:
        if self.trial is None or self.trial.gaps:
            return "excluded"
        return "open" if self.missing else "witness"

    @property
    def changes(self) -> Choice:
        return {**self.features, "disaggregate": self.mesh.split}

    @property
    def value(self) -> Trial:
        if self.trial is None:
            raise ValueError("structurally excluded rows have no resource bill")
        return self.trial

    @property
    def cost(self) -> tuple[int, int, int, Fraction]:
        return self.value.objectives

    def speculation(self, ledger: Ledger) -> Record:
        count = int(self.features.get("drafts", 0))
        base = ledger.jobs[self.baseline].ns
        if not count or not base:
            return {}
        t = self.value.decode.ns
        # Strict gain, t/(1+accepted) < base. Values above the draft
        # count / 1000 per mille are retained as impossibility witnesses.
        return {
            "baseline_job": self.baseline,
            "baseline_ns": base,
            "drafts": count,
            "minimum_accepted": t // base,
            "minimum_per_mille": max(0, (t - base) * 1000 // (count * base) + 1),
            "possible": t < (count + 1) * base,
        }

    def report(self, dag: Ledger, problem: Problem) -> Record:
        out: Record = {
            "id": self.id,
            "topology": self.topology,
            "features": self.features,
            "can": self.status,
            "conflict": self.conflict,
            "missing": list(self.missing),
            "quantization": self.features.get("quantization", "explicit"),
            "quantized": self.projections,
            "unsupported_modes": list(self.rejected),
            "screen": list(self.screen),
            "multiplicity": self.factor,
            "prefix_length": self.depth,
        }
        if self.trial:
            t = self.trial
            out.update(
                hbm_bytes=t.hbm,
                host_bytes=t.host,
                commits_milli=t.commits,
                window_capacity_tps=t.window_capacity(problem),
                tpot_ns=fraction(t.objectives[3]),
                prefill=t.prefill.report(dag),
                decode=t.decode.report(dag),
                violations=[g.report() for g in t.gaps],
                max_collective_round_ns=self.round_limit,
                minimum_bandwidths=dict(self.bandwidths),
                mtp=self.speculation(dag),
            )
            if problem.graph.prediction != "none":
                phase = t.decode if t.decode.body else t.prefill
                out["prediction"] = {
                    "job": phase.job,
                    "kind": problem.graph.prediction,
                    "parallel_positions": problem.proposed
                    if t.decode.body
                    else problem.work.input_tokens,
                    "resident_bytes": sum(dag.cells[i].weights for i in phase.body),
                    "cache_bytes": sum(dag.cells[i].cache for i in phase.body),
                    "serial_steps": 1,
                    "serial_ns": phase.ns,
                    "work": dict(phase.result.load._asdict()),
                }
            if self.baseline and problem.derive_draft:
                tail = dag.cells[t.decode.body[-1]]
                step = dag.jobs[tail.draft_job]
                predictor = next(
                    r for r in problem.recipes if r.name == out["quantization"]
                ).predictor
                if not predictor:
                    raise ValueError("prediction ledger requires a predictor")
                out["prediction"] = {
                    "job": tail.draft_job,
                    "kind": predictor.prediction,
                    "parallel_positions": int(self.features["drafts"])
                    if predictor.prediction == "dspark"
                    else 1,
                    "step_jobs": [tail.draft_job]
                    if predictor.prediction == "dspark"
                    else [tail.draft_layers[j].job for j in tail.draft_order],
                    "resident_bytes": tail.draft,
                    "cache_bytes": sum(x.cache for x in tail.draft_layers),
                    "serial_steps": tail.draft_repeats,
                    "serial_ns": step.ns,
                    "work": dict(step.load._asdict()),
                    "feature_bytes": dag.jobs[tail.feature_job].load.hbm // 2,
                    "feedback_bytes": dag.jobs[tail.feedback_job].load.fabric,
                }
            if self.robust:
                r = self.robust
                out["source_bounds"] = {
                    "optimistic_bytes": t.prefill.boundary + t.decode.boundary,
                    "robust_bytes": r.prefill.boundary + r.decode.boundary,
                    "robust_prefill": r.prefill.report(dag),
                    "robust_decode": r.decode.report(dag),
                    "robust_violations": [x.report() for x in r.gaps],
                }
        return out


@dataclass(frozen=True, slots=True)
class Allocation:
    cuts: tuple[int, ...]
    sizes: tuple[tuple[int, int], ...]


# Device bytes, peak workspace, host bytes for one layer.
_Footprint = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Profile:
    layers: tuple[LayerBill, ...]
    ids: tuple[int, ...]
    residual: int
    edges: tuple[tuple[Span, int], ...]
    wires: tuple[int, ...]
    memory: tuple[_Footprint, ...]
    jobs: tuple[int, ...]


class Engine:
    def __init__(
        self,
        problem: Problem,
        routing_law: RoutingLaw | None = None,
        *,
        distinguish_collectives: bool = False,
        prefix_range: PrefixRange | None = None,
    ) -> None:
        self.q = problem
        self.links: Links = dependencies(problem.graph, problem.assume)
        self.traits = problem.graph.traits
        self.dag = Ledger(
            problem.hw,
            routing_law,
            distinguish_collectives=distinguish_collectives,
            prefix_range=prefix_range,
        )
        self.bodies: dict[LayerBill, int] = {}
        self._cell_ids: dict[int, int] = {}
        self._memory: list[_Footprint] = []
        self._allocations = lru_cache(maxsize=1024)(self._allocation)
        # P/D cross products reuse phase projections. Cache lifetime is one request.
        self._cached = lru_cache(maxsize=512)(self._project)
        self._layouts = lru_cache(maxsize=4096)(self._layout)
        self.screen = Screen(problem)
        self.base = {k: vs[0] for k, vs in problem.axes.items()}
        self._policies: dict[tuple[int | bool | str, ...], Policy] = {}
        self._topo_count = 0
        self._kept = 0
        self._structural = 0
        self._lower = 0
        self._modes = 0
        self._compressed = 0

    def stats(self) -> Record:
        raw = prod(map(len, self.q.raw_axes.values())) * self._topo_count
        folded = self.screen.sizes[0] * self._topo_count
        cache = self._cached.cache_info()
        if folded != self._kept + self._structural + self._lower + self._modes:
            raise ValueError("search accounting does not cover all assignments")
        return {
            "raw_combinations": raw,
            "structurally_folded": folded,
            "collapsed": raw - folded,
            "illegal": self._structural,
            "hardware_excluded": self._modes,
            "lower_bound_pruned": self._lower,
            "exact_candidates": self._kept,
            "certificate_rows": self._compressed,
            "phase_evaluations": cache.misses,
            "phase_reuses": cache.hits,
            "layer_reuses": self.dag.cache_hits,
            "dominated_clock_lines": self.dag.lines_pruned,
        }

    def project(self, m: Mesh, p: Policy, phase: PhaseName, both: bool, robust: bool) -> Profile:
        # Factor the two phases only when the dropped coordinate cannot occur in
        # the phase's equations. Joint placement, handoff and commits remain per row.
        draft = p.drafts
        if phase == "prefill" and draft:
            if not self.q.derive_draft:
                draft = 0
            elif (predictor := self.q.binding(p).predictor) and predictor.prediction == "dspark":
                draft = 1
        if (
            p.local_tp == m.tp
            or p.output_tp == m.tp
            or p.vocab_tp == m.tp
            or p.lookup_tp == m.dp > 1
            or m.ep == 1
            and p.comm_overlap
            or draft != p.drafts
            or phase == "decode"
            and (p.chunk or p.reuse)
        ):
            p = replace(
                p,
                local_tp=0 if p.local_tp == m.tp else p.local_tp,
                output_tp=0 if p.output_tp == m.tp else p.output_tp,
                vocab_tp=0 if p.vocab_tp == m.tp else p.vocab_tp,
                lookup_tp=1 if p.lookup_tp == m.dp else p.lookup_tp,
                comm_overlap=p.comm_overlap and m.ep > 1,
                drafts=draft,
                chunk=0 if phase == "decode" else p.chunk,
                reuse=phase != "decode" and p.reuse,
            )
        return self._cached(m, p, phase, both, robust)

    def _layout(self, mesh: Topology, p: Policy) -> str:
        error = layout_error(self.dag, self.q.graph, mesh.prefill, p, "prefill")
        if self.q.work.output_tokens > 1:
            error = error or layout_error(self.dag, self.q.graph, mesh.decode, p, "decode")
        predictor = self.q.binding(p).predictor
        if self.q.derive_draft and p.drafts and predictor:
            for m in (mesh.prefill, mesh.decode):
                error = error or layout_error(self.dag, predictor, m, p, "decode")
        return error

    def ledger(self) -> Record:
        return self.dag.report() | {
            "lower_bounds": {k: v.report() for k, v in self.screen.bases.items()},
            "layers": [
                [
                    b.weights,
                    b.cache,
                    b.host_weights,
                    b.host_cache,
                    b.scratch,
                    b.state,
                    b.prompt_state,
                    b.job,
                ]
                for b in self.bodies
            ],
            "storage": [
                {
                    "terms": [list(t) for t in b.storage],
                    "host_copies": b.host_copies,
                    "draft": b.draft,
                    "bindings": list(b.bindings),
                    "banks": [list(x) for x in b.cache_terms],
                    "nonbank": list(b.nonbank),
                    "other_traffic": list(b.other_traffic),
                    "tables": [list(x) for x in b.tables],
                    "draft_layers": [self.bodies[d] for d in b.draft_layers],
                    "main_job": b.main_job,
                    "feature_job": b.feature_job,
                    "feedback_job": b.feedback_job,
                    "draft_job": b.draft_job,
                    "draft_order": list(b.draft_order),
                    "iterations": b.iterations,
                }
                for b in self.bodies
            ],
            "routing": [
                [[list(stats), list(inputs)] for stats, inputs in b.routes] for b in self.bodies
            ],
        }

    def _cell(self, b: LayerBill) -> int:
        key = id(b)
        if key in self._cell_ids:
            return self._cell_ids[key]
        idx = self.bodies.setdefault(b, len(self.bodies))
        if idx == len(self.dag.cells):
            self.dag.cells.append(b)
            self._cell_ids[key] = idx
            self._memory.append((b.resident, b.scratch, b.host_weights + b.host_cache))
        return idx

    def _project(
        self, m: Mesh, policy: Policy, phase: PhaseName, both: bool, robust: bool
    ) -> Profile:
        q = self.q
        links = self.links.robust if robust else self.links.optimistic
        rows = profile(self.dag, q, m, policy, phase, both)
        for part in rows[-1].draft_layers:
            self._cell(part)
        ids = tuple(self._cell(b) for b in rows)
        residual, edges = spans(q, m, policy, phase, links if m.pp > 1 else ())
        return Profile(
            rows,
            ids,
            residual,
            edges,
            boundaries(len(rows), residual, edges),
            tuple(map(self._memory.__getitem__, ids)),
            tuple(b.job for b in rows),
        )

    def _allocation(
        self,
        pp: int,
        cuts: tuple[int, ...],
        left: tuple[_Footprint, ...],
        right: tuple[_Footprint, ...],
        a: tuple[int, ...],
        b: tuple[int, ...],
    ) -> Allocation:
        """Schedules with equal layer footprints and transfers share an exact partition."""
        if right:
            memory = tuple(
                (max(x[0], y[0]), max(x[1], y[1]), max(x[2], y[2]))
                for x, y in zip(left, right, strict=True)
            )
        else:
            memory = left
        resident, scratch, host = zip(*memory, strict=True)
        if pp > 1:
            wires = tuple(x + y for x, y in zip(a, b, strict=True)) if b else a
            cuts = partition(resident, scratch, wires, pp, self.q.hw.hbm_bytes, cuts).cuts
        ends = (0, *cuts, len(left))
        sizes = tuple(
            (sum(resident[i:j]) + max(scratch[i:j]), sum(host[i:j]))
            for i, j in zip(ends[:-1], ends[1:], strict=True)
        )
        return Allocation(cuts, sizes)

    def _partition(self, mesh: Mesh, one: Profile, other: Profile | None = None) -> Allocation:
        return self._allocations(
            mesh.pp,
            mesh.cuts,
            one.memory,
            other.memory if other else (),
            one.wires if mesh.pp > 1 else (),
            other.wires if mesh.pp > 1 and other else (),
        )

    def _stage(self, x: Profile, start: int, end: int) -> tuple[int, int]:
        wire = x.wires[end - 1] if end < len(x.layers) else 0
        transfer = self.dag.leaf("pipeline", Load(fabric=wire)) if wire else 0
        return wire, self.dag.join(*x.jobs[start:end], transfer)

    def _phase(
        self,
        x: Profile,
        path: Allocation,
        tokens: int,
        target: int,
        limit: int,
        handoff: int = 0,
    ) -> Phase:
        if target:
            limit = min(limit, tokens * SCALE // target)
        stages = []
        start = 0
        for end, (hbm, host) in zip((*path.cuts, len(x.layers)), path.sizes, strict=True):
            rows = x.layers[start:end]
            wire, job = self._stage(x, start, end)
            stages.append(
                Stage(
                    start,
                    end,
                    hbm,
                    host,
                    sum(b.state for b in rows),
                    sum(b.prompt_state for b in rows),
                    wire,
                    job,
                )
            )
            start = end
        link = self.dag.leaf("handoff", Load(hbm=handoff, fabric=handoff)) if handoff else 0
        root = self.dag.join(*(s.job for s in stages), link)
        return Phase(
            x.ids,
            tuple(stages),
            x.residual,
            x.edges,
            root,
            self.dag.jobs[root],
            tokens,
            limit,
            handoff,
        )

    def trial(self, mesh: Topology, policy: Policy, robust: bool) -> tuple[Trial, int]:
        w, slo = self.q.work, self.q.slo
        both = not mesh.split and w.output_tokens > 1
        p = self.project(mesh.prefill, policy, "prefill", both, robust)
        handoff = baseline = 0
        tokens = w.batch * w.input_tokens * 1000
        if w.output_tokens == 1:
            path = self._partition(mesh.prefill, p)
            prefill = self._phase(p, path, tokens, slo.prefill_tps, slo.ttft_ns)
            empty = Phase((), (), 0, (), 0, self.dag.jobs[0], 0, 0)
            return Trial(prefill, empty, False, 1000).checked(self.q), 0
        d = self.project(mesh.decode, policy, "decode", both, robust)
        if mesh.split:
            pc, dc = self._partition(mesh.prefill, p), self._partition(mesh.decode, d)
            # Transfer only prompt state. Size both endpoint layouts at that
            # position, including different PP cuts and history striping.
            for proj, path in ((p, pc), (d, dc)):
                bounds = (0, *path.cuts, len(proj.layers))
                handoff = max(
                    handoff,
                    max(
                        sum(b.prompt_state for b in proj.layers[a:z])
                        for a, z in zip(bounds[:-1], bounds[1:], strict=True)
                    ),
                )
        else:
            pc = dc = self._partition(mesh.prefill, p, d)
        prefill = self._phase(p, pc, tokens, slo.prefill_tps, slo.ttft_ns, handoff)
        accepted = 1000 if w.accepted_per_mille is None else w.accepted_per_mille
        commits = 1000 * self.q.proposed + policy.drafts * accepted
        decode = self._phase(
            d,
            dc,
            w.batch * commits,
            slo.decode_tps,
            slo.tpot_ns * commits // 1000,
        )
        if policy.drafts:
            ref = self.project(mesh.decode, replace(policy, drafts=0), "decode", both, robust)
            ends = (0, *dc.cuts, len(ref.layers))
            baseline = self.dag.join(
                *(self._stage(ref, i, j)[1] for i, j in zip(ends[:-1], ends[1:], strict=True))
            )
        return Trial(prefill, decode, mesh.split, commits).checked(self.q), baseline

    def missing(self, t: Trial, p: Policy, uncertain: bool) -> tuple[str, ...]:
        q = self.q
        needs = set(q.graph.assumptions)
        spec = q.binding(p)
        if any(note.endswith("_geometry_projected") for note in spec.notes):
            needs.add("project_checkpoint_geometry")
        if p.overlap:
            needs.add("independent_shared")
        if p.comm_overlap:
            needs.add("independent_tiles")
        if p.dual_batch:
            needs.add("dual_batch_service")
        formats = {"c1": spec.fmt.c1, "c2": spec.fmt.c2, "default": spec.fmt.kv}
        if (
            p.expert_bits not in (0, spec.fmt.expert.bits)
            or p.kv_bits
            and any(
                formats[e.format].bits != p.kv_bits
                for layer in q.graph.layers
                for e in layer.edges
                if e.kind in {"kv", "window"} and e.format in formats
            )
        ):
            needs.add("equivalent_precision")
        pending = {"assume." + x for x in needs - q.assume}
        if "effective_routing" in q.graph.assumptions:
            pending.discard("assume.effective_routing")
            pending.add("model.routed")
        if uncertain:
            cuts = (*t.prefill.cuts, *t.decode.cuts)
            affected = [
                i
                for i in self.links.uncertain
                if any(
                    min(e.owner, *e.owners) < cut <= i
                    for e in q.graph.layers[i].edges
                    if e.owners
                    for cut in cuts
                )
            ]
            if affected:
                pending.add("graph.sources:" + ",".join(map(str, affected)))
        if t.host and q.hw.host_bytes is None:
            pending.add("hardware.host_bytes")
        for phase in (t.prefill, t.decode):
            load = phase.result.load
            if load.fabric and not q.hw.fabric_bytes_per_s:
                pending.add("hardware.fabric_bytes_per_s")
            if load.ingress and not q.hw.ingress_bytes_per_s:
                pending.add("hardware.ingress_bytes_per_s")
            if load.rounds and q.hw.collective_round_ns is None:
                pending.add("hardware.collective_round_ns")
        if p.drafts:
            if q.work.accepted_per_mille is None:
                pending.add("workload.accepted_per_mille")
            if not q.derive_draft and q.work.draft_weight_bytes is None:
                pending.add("workload.draft_weight_bytes")
            if not (q.derive_draft or q.work.draft_step_ns or q.work.draft_mac_per_token):
                pending.add("workload.draft_step_ns")
        return tuple(sorted(pending))

    def candidate(self, row: Plan, policy: Policy) -> Plan:
        mesh, w = row.mesh, self.q.work
        spec = self.q.binding(policy)
        modes = set(spec.modes)
        if policy.drafts and self.q.derive_draft:
            modes.update(spec.draft_modes)
        rejected = tuple(sorted(modes.intersection(self.q.hw.unsupported_modes)))
        row = replace(
            row, quantized=spec.projection(policy.expert_bits, policy.kv_bits), rejected=rejected
        )
        if rejected:
            return replace(
                row,
                conflict=f"{self.q.hw.sku} unsupported native Cube modes: {', '.join(rejected)}",
            )
        error = conflict(row.features, self.traits)
        if (
            policy.drafts
            and self.q.derive_draft
            and spec.predictor
            and spec.predictor.prediction == "dspark"
            and policy.drafts > spec.predictor.block_size
        ):
            error = "draft count exceeds parallel block_size"

        if policy.dual_batch and w.batch < 2:
            error = "dual batch needs two requests"
        if policy.drafts and policy.drafts + 1 > w.output_tokens - 1:
            error = "not enough output positions for the verification block"
        if policy.reuse and not w.reusable_prefix:
            error = "prefix reuse needs a cache hit"
        error = error or self._layouts(
            mesh,
            Policy(
                quantization=policy.quantization,
                shared_tp=policy.shared_tp,
                local_tp=policy.local_tp,
                output_tp=policy.output_tp,
                vocab_tp=policy.vocab_tp,
                lookup=policy.lookup,
                lookup_tp=policy.lookup_tp,
                hot_copies=policy.hot_copies,
                mla=policy.mla,
                drafts=int(bool(policy.drafts)),
                context=policy.context,
                kv=policy.kv,
                chunk=int(bool(policy.chunk)),
                reuse=policy.reuse,
            ),
        )
        if error:
            return replace(row, conflict=error)
        t, baseline = self.trial(mesh, policy, False)
        uncertain = bool(self.links.uncertain and (mesh.prefill.pp > 1 or mesh.decode.pp > 1))
        robust = self.trial(mesh, policy, True)[0] if uncertain else None
        parallel = policy.comm_overlap or policy.overlap or policy.dual_batch
        bandwidths = tuple(
            (k, need)
            for k in self.q.search.bandwidths
            if (need := t.minimum_rate(self.q, self.dag, LANES.index(k))) is not None
        )
        return replace(
            row,
            trial=t,
            robust=robust,
            missing=self.missing(t, policy, uncertain),
            baseline=baseline,
            round_limit=t.maximum_round(self.q, self.dag, parallel),
            bandwidths=bandwidths,
        )

    def _options(
        self, mesh: Topology
    ) -> Iterator[tuple[Choice, Policy, int, int, tuple[int, ...], str]]:
        axes = self.screen.axes
        q = self.q
        n = len(axes)

        def policy(row: Choice) -> Policy:
            key = tuple(row.values())
            if key not in self._policies:
                self._policies[key] = Policy.from_validated_axes(row)
            return self._policies[key]

        def visit(
            prefix: Choice,
        ) -> Iterator[tuple[Choice, Policy, int, int, tuple[int, ...], str]]:
            depth = len(prefix)
            if q.prune and ("quantization" not in q.axes or "quantization" in prefix):
                k = axes[depth - 1] if depth else ""
                # These are logical conflicts only once both coordinates
                # are fixed. An unresolved requirement may still be supplied.
                conflict = ""
                if prefix.get("mega_moe") and prefix.get("overlap"):
                    conflict = "mega_moe conflicts with overlap"
                if (
                    int(prefix.get("lookup_tp", 1)) > 1
                    and prefix.get("lookup", "hbm") != "shard"
                    and ("lookup" in prefix or "lookup" not in q.axes)
                ):
                    conflict = "lookup_tp requires lookup=shard"
                if conflict:
                    flags = self.base | prefix
                    yield flags, policy(flags), depth, self.screen.sizes[depth], (), conflict
                    return
                if not k or k in BOUND_AXES or k == "lookup_tp":
                    spec = q.binding(policy(self.base | prefix))
                    conflict = ""
                    if set(spec.modes).intersection(q.hw.unsupported_modes):
                        # Hardware rejection applies to every descendant, including
                        # the baseline with speculative decoding disabled.
                        conflict = "unsupported"
                    if not conflict and k in (
                        "shared_tp",
                        "local_tp",
                        "output_tp",
                        "vocab_tp",
                        "lookup_tp",
                    ):
                        width = int(prefix[k])
                        if width and any(m.width % width for m in (mesh.prefill, mesh.decode)):
                            conflict = f"{k} does not divide the stage width"
                    if (
                        not conflict
                        and k == "lookup"
                        and prefix[k] == "shard"
                        and min(mesh.prefill.dp, mesh.decode.dp) == 1
                    ):
                        conflict = "lookup sharding needs a nontrivial subgroup of DP"
                    bound = () if conflict else self.screen.exclude(mesh, prefix, spec)
                    if bound or conflict:
                        flags = self.base | prefix
                        yield flags, policy(flags), depth, self.screen.sizes[depth], bound, conflict
                        return
            if depth == n:
                yield prefix, policy(prefix), depth, 1, (), ""
                return
            k = axes[depth]
            for v in q.axes[k]:
                yield from visit(prefix | {k: v})

        yield from visit({})

    def enumerate(self) -> Iterator[list[Plan]]:
        idx = 0
        for topo, mesh in enumerate(topologies(self.q)):
            group = []
            for flags, policy, depth, factor, bound, invalid in self._options(mesh):
                spec = self.q.binding(policy)
                row = Plan(
                    idx,
                    topo,
                    mesh,
                    flags,
                    screen=bound,
                    factor=factor,
                    depth=depth,
                    quantized=spec.projection(policy.expert_bits, policy.kv_bits),
                )
                if bound:
                    self._lower += factor
                    result = replace(row, conflict="necessary lower bound: " + REASONS[bound[1]])
                elif invalid and invalid != "unsupported":
                    self._structural += factor
                    result = replace(row, conflict=invalid)
                else:
                    result = self.candidate(row, policy)
                    if result.trial:
                        self._kept += 1
                    elif result.rejected:
                        self._modes += factor
                    else:
                        self._structural += factor
                group.append(result)
                idx += 1
            self._compressed += len(group)
            self._topo_count += 1
            yield group
        if not idx:
            raise ValueError("no topology satisfies the specified grid and pool constraints")


def worst(rows: Iterable[Plan]) -> tuple[Plan, Gap]:
    """Minimum uniform reduction of every violated demand, over legal rows."""
    choices = ((r, max(r.value.gaps, key=lambda g: g.reduction)) for r in rows if r.trial)
    return min(choices, key=lambda pair: (pair[1].reduction, pair[0].id))
