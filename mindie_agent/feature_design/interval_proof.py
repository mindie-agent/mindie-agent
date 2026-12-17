# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lean replay of exact calibrated rates, schedules, statistical bounds and decisions."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from .calibration_proof import band_source, coupled_job, inventory, reference
from .graph import Record
from .hardware import baseline
from .lean import Writer, _bool, _fields, _list, _nat, _nums, _record, _rows, _source, _tuple, _vec
from .routing_proof import PathProof
from .selection_proof import SelectionProof
from .tails import TIERS, Acceptance, commits

_STATUS = ("excluded", "open", "quantile_sensitive", "robust_witness")


def _rat(value: object) -> str:
    xs = _list(value)
    if len(xs) != 2:
        raise ValueError("expected a numerator and denominator")
    return _tuple(xs)


def _bound(b: Record) -> str:
    return (
        f"⟨{_nat(b['trials'])},{_rat(b['probability'])},{_rat(b['risk'])},"
        f"{_nat(b['upper'])},{_nat(b['order'])}⟩"
    )


def _samples(metric: Record) -> str:
    fields = ("certified_upper_capacity", "p05", "p50", "p95", "p99", "cv_pct")
    entries = [v for name in fields for v in _list(metric.get(name) or [0, 0])]
    return _nums([*entries, metric["n_samples"]])


def _missing(names: object, keys: list[str]) -> str:
    return _nums([keys.index(str(v)) for v in _list(names)])


def _imports(module: str) -> str:
    return (
        "\n".join(
            line
            for line in _source(module).splitlines()
            if not line.startswith("import FeatureDesign.")
        )
        + "\n"
    )


class IntervalProof(Writer):
    def __init__(self, report: Record) -> None:
        super().__init__()
        self.data = report
        self.table = _record(report["hardware"])
        self.ref = reference(self.table)
        self.closure = _record(report["closure"])
        self.previous = [_STATUS.index(str(v)) for v in _list(self.closure["before"])]
        self.coupled: set[int] = set()
        self.dist = _record(report["distribution"])
        self.ledger = _record(report["ledger"])
        self.jobs = _rows(self.ledger["jobs"])
        self.lanes = _rows(self.table["lanes"])
        self.labels = [str(x["name"]) for x in self.lanes]
        self.plans = _rows(report["plans"])
        self.layouts = _rows(report["topologies"])
        self.runners: set[int] = set()
        self.lines = [
            "namespace IntervalReplay",
            "open FeatureDesign.Tails FeatureDesign.Interval FeatureDesign.Selection FeatureDesign.Routing FeatureDesign.Calibration",
            "set_option maxRecDepth 65536",
            "set_option maxHeartbeats 40000000",
        ]

    def silicon(self) -> None:
        raw = self.table
        ref = self.ref
        rate, latency = ref.rate_quantile, ref.latency_quantile
        original = baseline(ref)
        inventory(self, ref, self.closure)
        if raw["sha256"] != ref.sha256 or self.labels != [b.name for b in ref.lanes]:
            raise ValueError("primitive digest or lane identity mismatch")
        bands = []
        for i, (b, ref_band) in enumerate(zip(_rows(raw["lanes"]), ref.lanes, strict=True)):
            metric = _record(b["source"])
            sealed = ref_band.source.report()
            if any(metric[k] != sealed[k] for k in ("primitive", "metric", "status", "bound_kind")):
                raise ValueError("wrong primitive identity or status")
            self.check(f"({_samples(metric)} : List Nat) == {_samples(sealed)}")
            self.check(f"({_nat(b['scale'])} : Nat) == {ref_band.scale}")
            self.check(f"{_bool(metric['complete'])} == {_bool(ref_band.source.complete)}")
            peak = _nat(b["optimistic"])
            measured = b["median"] is not None
            if (b["conservative"] is not None) != measured:
                raise ValueError("incomplete empirical service band")
            rates = _tuple([peak, b["median"], b["conservative"]] if measured else [peak] * 3)
            self.define(f"band{i}", "Band", f"⟨{rates},{_bool(measured)}⟩")
            bands.append(f"band{i}")
            base = original.lanes[i]
            self.define(f"baseBand{i}", "Band", band_source(base))
            patch = (
                f"(some ({ref_band.median},{ref_band.conservative}))"
                if base.median is None and ref_band.median is not None
                else "none"
            )
            self.check(f"filled baseBand{i} band{i} {i} {patch}")
            q = latency if ref_band.source.latency else rate
            mid, tail = (_rat(metric.get(k, [0, 1])) for k in ("p50", q))
            self.check(
                f"calibrated band{i} {i} {ref_band.scale} {ref_band.optimistic} "
                f"{mid} {tail} {_bool(ref_band.source.complete)}"
            )
        self.define("silicon", "List Band", _vec(bands))
        self.define("original", "List Band", _vec(f"baseBand{i}" for i in range(len(bands))))
        self.define("oldPrices", "List Rates", "[0,1,2].map (clock original)")
        self.check("clock original 0 == clock silicon 0")
        prices = _vec(
            _nums([b[k] if b[k] is not None else b["optimistic"] for b in _rows(raw["lanes"])])
            for k in TIERS
        )
        self.define("prices", "List Rates", prices)
        self.check("prices == [0,1,2].map (clock silicon)")
        self.check(
            f"({_missing(raw['uncalibrated_lanes'], self.labels)} : List Nat) == "
            f"{_missing(list(ref.uncalibrated_lanes), self.labels)}"
        )
        self.flush()

    def inputs(self) -> None:
        w, h, s = (_record(self.data[k]) for k in ("workload", "hardware", "slo"))
        p = _fields(w, ("batch", "input_tokens"))
        d = _bool(_nat(w["output_tokens"]) > 1)
        service = _fields(s, ("ttft_ns", "tpot_ns", "prefill_tps", "decode_tps"))
        host = "none" if h["host_bytes"] is None else f"some {_nat(h['host_bytes'])}"
        self.define(
            "demand",
            "Demand",
            f"⟨{p},{d},{service},{_bool(s['simultaneous'])},{_nat(h['hbm_bytes'])},{host}⟩",
        )
        acceptance = _record(self.dist["acceptance"])
        routing = _record(self.dist["routing"])
        self.define("risk", "FeatureDesign.Tails.Rat", _rat(self.dist["tail_risk"]))
        self.check("0 < risk.num && risk.num < risk.den")
        count = int(bool(acceptance)) + int(bool(routing))
        if acceptance:
            params = f"true,{_fields(acceptance, ('low', 'high'))},{_rat(acceptance['risk'])}"
            self.check(f"acceptance.risk.share risk {count}")
        else:
            raw = self.dist["fixed_accepted_per_mille"]
            fixed = 1000 if raw is None else _nat(raw)
            params = f"false,{fixed},{fixed},⟨0,1⟩"
        self.define("acceptance", "Acceptance", f"⟨{params}⟩")
        if routing:
            self.define("routeRisk", "FeatureDesign.Tails.Rat", _rat(routing["risk"]))
            self.check(f"routeRisk.share risk {count}")
        lo, hi = map(_nat, _list(self.dist["sparse_union_per_mille"]))
        self.check(
            f"({_nat(w['sparse_union_per_mille'])} : Nat) == {lo} && {lo} ≤ {hi} && {hi} ≤ 1000"
        )
        low, high = map(_nat, _list(self.dist["prefix_hit_per_mille"]))
        prefix = _nums(self.dist["reusable_prefix_tokens"])
        if high:
            self.check(
                f"{low} ≤ {high} && {high} ≤ 1000 && ({prefix} : List Nat) == "
                f"[{high * 2},{high + low},{low * 2}].map (fun p => min (demand.prompt-1) (demand.prompt*p/2000))"
            )
        else:
            self.check(f"({prefix} : List Nat) == List.replicate 3 {_nat(w['reusable_prefix'])}")
        for i, item in enumerate(_rows(self.ledger["rank_tails"])):
            if not routing:
                raise ValueError("missing multinomial premise")
            fields = _fields(item, ("jobs", "ep", "replicas"))
            rest = _fields(item, ("hot_per_mille", "banks", "chunks", "events"))
            self.define(
                f"route{i}",
                "Rank",
                f"⟨{fields},{_bool(item['eplb'])},{rest},"
                f"{_nums(item['peak_hits'])},{_bound(_record(item['bound']))}⟩",
            )
            self.check(
                f"route{i}.check {_nat(routing['waves'])} {_nat(routing['hot_per_mille'])} routeRisk"
            )
        self.flush()

    def _children(self, i: int) -> tuple[int, int, Counter[int]]:
        job = self.jobs[i]
        kind = {"serial": 1, "parallel": 2}.get(str(job["op"]), 0)
        counts = Counter(_nat(x) for x in _list(job["children"]))
        if any(k >= i for k in counts):
            raise ValueError("expected a topological DAG")
        return kind, _nat(job["fixed_ns"]), counts

    def schedule(self) -> None:
        for i, j in enumerate(self.jobs):
            kind, fixed, counts = self._children(i)
            load = _vec(_tuple(_list(x)) for x in _list(j["work"]))
            self.define(f"job{i}", "Job", f"⟨{load},{_tuple(_list(j['scenario_ns']))}⟩")
            args = _vec(f"(job{k},{n})" for k, n in counts.items())
            self.define(f"baseJob{i}", "Job", f"⟨job{i}.work,{_tuple(_list(j['before_ns']))}⟩")
            if self.ref.calibration:
                old_args = _vec(f"(baseJob{k},{n})" for k, n in counts.items())
                self.check(f"checkJob oldPrices {kind} {fixed} baseJob{i} {old_args}")
                self.check(f"dominates baseJob{i}.time job{i}.time")
            else:
                self.check(f"baseJob{i}.time == job{i}.time")
            if coupled_job(self, self.ref, self.jobs, i, kind, fixed, args):
                self.coupled.add(i)
        self.flush()

    def runner(self, i: int) -> str:
        if i not in self.runners:
            kind, fixed, counts = self._children(i)
            args = _vec(f"({self.runner(k)} r,{n})" for k, n in counts.items())
            run = f"r {kind} {fixed} job{i}.work {args}"
            body = f"evalCal {run} effect{i} 2" if i in self.coupled else f"eval {run}"
            self.lines.append(f"def run{i} (r : Rates) : Nat := {body}")
            self.runners.add(i)
        return f"run{i}"

    def _point(self, name: str, point: Record) -> None:
        p, d = map(_nat, _list(point["roots"]))
        partial = point["timing"] is None
        if partial == (point["conditional_at_missing_floors"] is None):
            raise ValueError("need exactly one conditional or calibrated timing")
        t = _record(point["conditional_at_missing_floors"] if partial else point["timing"])
        memory = _fields(point, ("hbm_bytes", "host_bytes"))
        times = _fields(t, ("prefill_ns", "decode_ns"))
        self.define(
            name,
            "Point",
            f"⟨job{p},job{d},{_rat(point['commits'])},{memory},"
            f"{_bool(point['capacity_ok'])},{times},{_rat(t['tpot_ns'])},"
            f"{_bool(t['fits'])},{_bool(partial)}⟩",
        )

    def switches(self, i: int, plan: Record, points: Record, split: str) -> None:
        targets = _record(plan["thresholds"])
        draft = _record(plan["commits"])
        count = _nat(draft["drafts"])
        law = _record(self.dist["acceptance"])
        mtp = _rows(targets.get("mtp", []))
        if count and plan["can"] != "excluded" and len(mtp) != 3:
            raise ValueError("incomplete MTP break-even checks")
        for j, entry in enumerate(mtp):
            if entry["tier"] != TIERS[j]:
                raise ValueError("unexpected MTP tier")
            raw = _record(points[TIERS[j]])
            job = _nat(raw["baseline_job"])
            base = _nat(entry["baseline_ns"])
            self.check(f"job{job}.time.get {j} == {base}")
            self.check(
                f"decide ({_nat(entry['minimum_per_mille'])} ≤ 1000) == {_bool(entry['possible'])}"
            )
            self.check(
                f"decide (case{i}_{j}.d * case{i}_{j}.tokens.den < "
                f"{base} * case{i}_{j}.tokens.num) == {_bool(entry['positive_gain'])}"
            )
            for key in ("minimum_per_mille", "minimum_slo_per_mille"):
                value = _nat(entry[key])
                adjacent = []
                for p in (value, value - 1):
                    bounds = "[]"
                    if j == 2 and law and 0 <= p <= 1000:
                        num, den = map(_nat, _list(law["risk"]))
                        point = commits(
                            _nat(draft["base"]),
                            count,
                            _nat(draft["batch"]),
                            0,
                            Acceptance(p, p, Fraction(num, den)),
                        )
                        bounds = _vec(_bound(b.report()) for b in point.failures)
                    adjacent.append(bounds)
                self.check(
                    f"mtpBoundary demand {split} case{i}_{j} {base} acceptance commits{i} "
                    f"{_bool(j == 2)} {_bool(key == 'minimum_per_mille')} {value} "
                    f"{adjacent[0]} {adjacent[1]}"
                )
        if "joint_recovery_per_mille" not in targets:
            if (
                plan["can"] == "quantile_sensitive"
                or "single_lane" in targets
                or "joint_lanes" in targets
            ):
                raise ValueError("missing recovery threshold")
            return
        name = f"case{i}_2"
        p, d = map(_nat, _list(_record(points["conservative"])["roots"]))
        pre, dec = f"{self.runner(p)} r", f"{self.runner(d)} r"
        extra = _list(_record(points["conservative"]).get("envelope_roots", []))
        if extra:
            left, right = map(_nat, extra)
            pre, dec = (
                f"max ({pre}) ({self.runner(left)} r)",
                f"max ({dec}) ({self.runner(right)} r)",
            )
        run = f"(fun r => ({pre},{dec}))"
        pct = _nat(targets["joint_recovery_per_mille"])
        self.check(
            f"recovery demand {split} {name} {pct} (clock silicon 0) (clock silicon 2) {run}"
        )
        single = _rows(targets["single_lane"])
        joint = _rows(targets.get("joint_lanes", []))
        if joint or (plan["can"] == "quantile_sensitive" and not single and 0 < pct <= 1000):
            values = _vec(
                f"({self.labels.index(str(x['lane']))},{_nat(x['target'])})" for x in joint
            )
            self.check(
                f"cohort demand {split} {name} {pct} (clock silicon 0) (clock silicon 2) {run} {values}"
            )
        seen = set()
        for row in single + joint:
            k = self.labels.index(str(row["lane"]))
            metric = _record(self.lanes[k]["source"])
            direction = (
                "at_most_ns" if metric["bound_kind"] == "latency_lower" else "at_least_per_s"
            )
            if (
                k in seen
                or row["direction"] != direction
                or row["primitive"] != str(metric["primitive"])[:3] + "." + str(metric["metric"])
                or row["observed_quantile"] != self.lanes[k]["conservative"]
            ):
                raise ValueError("inconsistent recovery lane")
            seen.add(k)
        for row in single:
            k = self.labels.index(str(row["lane"]))
            self.check(f"({k} < 12 || 15 ≤ {k}) == {_bool(row['percent_of_peak'] is not None)}")
            self.check(f"(({name}.missing silicon).any (· != {k})) == {_bool(row['conditional'])}")
            threshold = _nat(row["threshold"])
            self.check(f"rateTest demand {split} {name} {k} {threshold} (clock silicon 2) {run}")
            if row["percent_of_peak"] is not None:
                self.check(
                    f"({_rat(row['percent_of_peak'])} : FeatureDesign.Tails.Rat).same "
                    f"⟨100*{threshold},band{k}.rates.opt⟩"
                )

    def plan(self, i: int, plan: Record) -> None:
        if _nat(plan["id"]) != i:
            raise ValueError("plan index mismatch")
        self.define(f"status{i}", "Nat", str(_STATUS.index(str(plan["can"]))))
        if "points" not in plan:
            if not plan["conflict"]:
                raise ValueError("missing legal plan schedule")
            self.check(f"status{i} == 0 && status{i} == {self.previous[i]}")
            bounds = _list(plan["screen"])
            unsupported = _list(plan["unsupported_modes"])
            if bounds:
                side, reason, weights, state, reads, rounds, limit = map(_nat, bounds[:7])
                m = self.layouts[_nat(plan["topology"])]
                pp = _nat(_record(m[("prefill", "decode")[side]])["pp"])
                self.check(
                    f"screen demand (clock silicon 0) {pp} {reason} {weights} {state} "
                    f"{reads} {rounds} {limit}"
                )
            expected = "screen" if bounds else "unsupported" if unsupported else "structural"
            if plan["exclusion"] != expected:
                raise ValueError("inconsistent exclusion reason")
            return
        if plan["conflict"]:
            raise ValueError("inconsistent structural conflict")
        values = _record(plan["commits"])
        pre = _fields(values, ("base", "drafts", "batch"))
        amounts = ",".join(
            _rat(x) for k in ("expected", "tokens_per_request") for x in _list(values[k])
        )
        failures = _vec(_bound(b) for b in _rows(values["failed_prefixes"]))
        self.define(f"commits{i}", "Commits", f"⟨{pre},{amounts},{failures}⟩")
        self.check(
            f"commits{i}.check acceptance && commits{i}.batch == demand.batch && "
            f"commits{i}.base == {_nat(self.data['proposal_positions'])} && "
            f"commits{i}.drafts == {_nat(_record(plan['features']).get('drafts', 0))}"
        )
        points = _record(plan["points"])
        for j, tier in enumerate(TIERS):
            self._point(f"case{i}_{j}", _record(points[tier]))
        split = _bool(self.layouts[_nat(plan["topology"])]["mode"] == "disaggregated")
        pending = _bool(bool(_list(plan["missing"])))
        missing = _missing(plan["uncalibrated_lanes"], self.labels)
        mid = _list(_record(points["median"])["roots"])
        tail = _record(points["conservative"])
        hull = bool(self.ref.calibration and mid != tail["roots"])
        self.check(
            f"({_nums(tail.get('envelope_roots', []))} : List Nat) == {_nums(mid if hull else [])}"
        )
        self.check(
            f"checkPlan demand silicon {split} {pending} {_bool(hull)} {missing} commits{i} "
            f"case{i}_0 case{i}_1 case{i}_2 status{i}"
        )
        p, d = map(_nat, _list(_record(points["conservative"])["roots"]))
        self.check(
            f"transition demand original {split} {pending} case{i}_0 case{i}_1 case{i}_2 "
            f"baseJob{p} baseJob{d} {self.previous[i]} status{i}"
        )
        hard = plan["physical_violation_probability"]
        if plan["exclusion"] != ("physical" if hard is not None else ""):
            raise ValueError("inconsistent physical exclusion")
        self.check(f"(status{i} == 0) == {_bool(hard is not None)}")
        if hard is not None:
            self.check(f"({_rat(hard)} : FeatureDesign.Tails.Rat).same ⟨1,1⟩")
        self.flush()
        self.switches(i, plan, points, split)
        self.flush()

    def domain(self, domain: Record, ids: list[int], selection: SelectionProof) -> None:
        can = _record(domain["can"])
        self.check(f"({_nums(domain['plans'])} : List Nat) == {_nums(ids)}")
        pairs = _vec(f"({i},status{i})" for i in ids)
        sets = _vec(_nums(can[k]) for k in _STATUS)
        verdict = _STATUS.index(str(can["status"]))
        self.check(f"checkStatus {pairs} {verdict} {sets}")
        totals = _nums([_record(can["counts"])[k] for k in _STATUS])
        self.check(f"({totals} : List Nat) == ({sets} : List (List Nat)).map List.length")
        selection.projections(domain, ids)
        self.flush()

    def emit(self) -> str:
        self.silicon()
        self.inputs()
        self.schedule()
        paths = PathProof(self, self.data)
        if self.dist["routing"]:
            self.define("noFlow", "Flow", "⟨0,0,0,0⟩")
        groups: list[list[int]] = [[] for _ in self.layouts]
        for i, plan in enumerate(self.plans):
            self.plan(i, plan)
            if "points" in plan:
                paths.plan(plan)
            groups[_nat(plan["topology"])].append(i)
        selection = SelectionProof(self, self.data)
        for domain, ids in zip(_rows(self.data["fixed"]), groups, strict=True):
            selection.coverage(ids)
            self.domain(domain, ids, selection)
        self.domain(_record(self.data["joint"]), list(range(len(self.plans))), selection)
        after = _vec(f"status{i}" for i in range(len(self.plans)))
        c = self.closure
        self.check(
            f"closure {_nums(self.previous)} {after} {_nat(c['open_before'])} "
            f"{_nat(c['open_after'])} {_nums(c['resolved'])} {_nums(c['excluded_before'])}"
        )
        self.flush()
        self.lines.append("end IntervalReplay")
        return (
            _imports("Tails")
            + _imports("Interval")
            + _imports("Selection")
            + _imports("Routing")
            + "\n".join(self.lines)
            + "\n"
        )
