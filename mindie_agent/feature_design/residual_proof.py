# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Connect a normalized trace certificate to the exact exported interval DAG."""

from __future__ import annotations

from collections import Counter
from typing import cast, get_args

from .alignment import Category, align, project
from .domain import PhaseName
from .graph import Record
from .interval_proof import IntervalProof, _imports, _missing
from .lean import Writer, _bool, _fields, _list, _nat, _nums, _record, _rows, _vec
from .reconciliation import ALERT, DEGRADATION, FUSION

_REASONS = (
    "clipped",
    "unmapped",
    "partial",
    ALERT,
    "uncalibrated_lane",
    "within_envelope",
    "implementation_fusion_tax",
    "uncalibrated_hardware_degradation",
    "unresolved_group_excess",
)
_ALIGN = ("occurrence", "category", "fragment", "unmapped", "partial")
_CATEGORIES = get_args(Category)


def _price(group: object, prefix: str = "job") -> str:
    counts = Counter(_nat(x) for x in _list(group))
    return _vec(f"({prefix}{k},{n})" for k, n in counts.items())


def _opt(x: object, *, signed: bool = False) -> str:
    if x is None:
        return "none"
    if signed and type(x) is int:
        return f"some ({x})"
    return f"some {_nat(x)}"


def _amount(data: Record) -> str:
    numbers = _fields(
        data,
        ("activity_ns", "busy_ns", FUSION, DEGRADATION, "premise_deficit_ns", "remaining_busy_ns"),
    )
    return f"⟨{numbers},{_bool(data[ALERT])}⟩"


def _delta(data: Record) -> str:
    return "⟨" + _fields(data, ("unexplained_before_ns", "unexplained_ns", "resolved_ns")) + "⟩"


def _ref(prefix: str, ids: list[int]) -> str:
    return _vec(prefix + str(i) for i in ids)


class ResidualProof(Writer):
    def __init__(self, data: Record) -> None:
        super().__init__("accounted")
        self.data = data
        self.events = _rows(data["events"])
        self.charges = _rows(data["charges"])
        self.design = _record(data["design"])
        self.labels = [str(b["name"]) for b in _rows(_record(self.design["hardware"])["lanes"])]
        self.plan = _rows(self.design["plans"])[_nat(data["plan"])]
        if self.plan["decision_id"] != data["decision_id"]:
            raise ValueError("window references a different decision")
        self.window = _record(_record(data["source"])["window"])
        self.lines = [
            "namespace TraceReplay",
            "open FeatureDesign.Residual FeatureDesign.Calibration IntervalReplay",
            "set_option maxRecDepth 65536",
            "set_option maxHeartbeats 40000000",
        ]

    def price(
        self, name: str, x: Record, obs: int, *, before: bool = False, amounts: tuple[int, ...] = ()
    ) -> None:
        raw = _record(x["baseline_theory" if before else "theory"])
        prefix, table = ("baseJob", "original") if before else ("job", "silicon")
        groups = " ".join(_price(v, prefix) for v in _list(raw["jobs"]))
        calibrated = "calibration" in _record(self.design["hardware"]) and not before
        value = (
            f"pricesOf {_ref('estimate', list(amounts))}"
            if amounts
            else f"quote {table} {groups} {_bool(calibrated)}"
        )
        self.define(name, "Price", value)
        delta = _vec(_opt(v, signed=True) for v in _list(raw["delta_ns"]))
        median, tail = _opt(raw["median_ns"]), _opt(raw["conservative_ns"])
        self.check(f"priceOK {name} {obs} {_nat(raw['optimistic_ns'])} ({median}) ({tail}) {delta}")
        missing = _list(raw["uncalibrated_lanes"])
        self.check(f"{name}.missing == {_bool(bool(missing))}")
        self.check(f"missingLanes {table} {groups} == {_missing(missing, self.labels)}")

    def slices(self, x: Record, indices: list[int]) -> None:
        actual = _list(_record(x["theory"])["jobs"])
        groups = [_list(_record(self.charges[i]["theory"])["jobs"]) for i in indices]
        expected = _vec(
            _nums([k for group in groups for k in _list(group[level])]) for level in range(3)
        )
        self.check(f"({_vec(_nums(xs) for xs in actual)} : List (List Nat)) == {expected}")

    def trace(self) -> None:
        win = self.window
        phase = cast(PhaseName, win["phase"])
        if phase not in ("prefill", "decode") or win["scope"] not in ("excerpt", "layers", "phase"):
            raise ValueError("unknown phase or trace scope")
        first, stop = _nat(win["layer_start"]), _nat(win["layer_stop"])
        if (
            (first and not stop)
            or (stop and first >= stop)
            or (win["scope"] == "phase" and stop)
            or (win["scope"] == "layers" and not stop)
        ):
            raise ValueError("invalid source layer range")
        steps = win["unit"] == "steps"
        a, z = _nat(win["start"]), _nat(win["stop"])
        repeats = _nat(self.data["repeats"])
        self.check(f"({a} : Nat) < {z} && {repeats} == {z - a if steps else 1}")
        projection = project(self.design, self.plan, phase, first, stop, repeats)
        source = _record(self.data["source"])
        actual_device = _nat(source["device_id"])
        requested = win["device_id"]
        if requested != -1:
            self.check(f"({_nat(requested)} : Nat) == {actual_device}")
        self.check(f"({len(self.events)} : Nat) ≤ {_nat(source['selected_rows'])}")
        buckets = tuple(cast(Category, x["category"]) for x in self.events)
        matches = align(projection, buckets, win["scope"] == "excerpt")
        for i, event in enumerate(self.events):
            lo, hi = map(_nat, _list(event["raw_interval_ns"]))
            xy = _fields(event, ("start_ns", "end_ns"))
            cost = _fields(event, ("observed_ns", "exposed_ns", "gap_before_ns"))
            category = _CATEGORIES.index(event["category"])
            self.check(f"({_nat(event['device'])} : Nat) == {actual_device}")
            if steps:
                self.check(f"!{_bool(event['step_inferred'])}")
            if win["unit"] == "rows" or steps:
                index = int(str(event["step_id"])) if steps else _nat(event["source_row"])
                self.check(f"({a} : Nat) ≤ {_nat(index)} && {index} < {z}")
            elif win["unit"] != "time_ns":
                raise ValueError("unknown trace window unit")
            self.define(
                f"event{i}",
                "Event",
                f"⟨{xy},{lo},{hi},{cost},{_bool(event['clipped'])},{category}⟩",
            )
        if steps:
            ids_by_step = sorted({int(str(e["step_id"])) for e in self.events})
            self.check(f"({_nums(ids_by_step)} : List Nat) == (List.range {repeats}).map (· + {a})")
        self.define("events", "List Event", _ref("event", list(range(len(self.events)))))
        covered = []
        for i, (charge, matched) in enumerate(zip(self.charges, matches, strict=True)):
            rows = [_nat(j) for j in _list(charge["events"])]
            covered.extend(rows)
            tag = _REASONS.index(charge["reason"])
            kind = _CATEGORIES.index(charge["category"])
            mode = _ALIGN.index(charge["alignment"])
            extra = _bool(
                charge["category"] in ("vector", "extra_copy")
                or (charge["category"] == "host_dma" and len(rows) > 1)
            )
            self.check(
                f"({_nums(rows)} : List Nat) == {_nums(list(matched.events))} && "
                f"{mode} == {_ALIGN.index(matched.alignment)} && "
                f"{kind} == {_CATEGORIES.index(matched.category)}"
            )
            actual = _vec(_nums(xs) for xs in _list(_record(charge["theory"])["jobs"]))
            expected = _vec(_nums(list(xs)) for xs in matched.jobs)
            self.check(f"({actual} : List (List Nat)) == {expected}")
            self.price(f"estimate{i}", charge, _nat(charge["observed_ns"]))
            prior = _REASONS.index(charge["baseline_reason"])
            self.price(f"prior{i}", charge, _nat(charge["observed_ns"]), before=True)
            old_jobs = _vec(_nums(xs) for xs in _list(_record(charge["baseline_theory"])["jobs"]))
            self.check(f"({old_jobs} : List (List Nat)) == {actual}")
            self.define(f"delta{i}", "Delta", _delta(charge))
            self.check(
                f"contraction {_ref('event', rows)} prior{i} estimate{i} "
                f"{mode} {extra} {prior} {tag} delta{i}"
            )
            amount = charge | {
                "activity_ns": charge["observed_ns"],
                "busy_ns": charge["exposed_ns"],
            }
            amount["remaining_busy_ns"] = (
                _nat(charge["exposed_ns"]) - _nat(charge[FUSION]) - _nat(charge[DEGRADATION])
            )
            self.define(f"residual{i}", "Amount", _amount(amount))
            self.check(
                f"chargeOK {_ref('event', rows)} estimate{i} {kind} {mode} {tag} {extra} residual{i}"
            )
        self.check(f"partitionOK {len(self.events)} {_nums(covered)}")
        alerts = _rows(self.data["alerts"])
        ids = [_nat(a["charge"]) for a in alerts]
        checks = _vec(f"residual{i}.alert" for i in range(len(self.charges)))
        self.check(
            f"({_nums(ids)} : List Nat) == (List.range {len(self.charges)}).filter "
            f"(fun i => {checks}.getD i false)"
        )
        for alert in alerts:
            self.check(f"residual{_nat(alert['charge'])}.deficit == {_nat(alert['deficit_ns'])}")
        self.flush()

    def categories(self) -> None:
        covered = []
        for i, category in enumerate(_rows(self.data["categories"])):
            ids = [_nat(k) for k in _list(category["charges"])]
            actual = [
                k for k, x in enumerate(self.charges) if x["category"] == category["category"]
            ]
            self.check(f"({_nums(ids)} : List Nat) == {_nums(actual)}")
            covered.extend(ids)
            self.slices(category, ids)
            self.price(f"category{i}", category, _nat(category["activity_ns"]), amounts=tuple(ids))
            self.check(f"sum {_ref('residual', ids)} == {_amount(category)}")
            self.check(f"totalDelta {_ref('delta', ids)} == {_delta(category)}")
        self.check(f"partitionOK {len(self.charges)} {_nums(covered)}")
        self.flush()

    def summary(self) -> None:
        result = _record(self.data["end_to_end"])
        source = _record(self.data["source"])
        window = _record(source["window"])
        start, end = map(_nat, _list(self.data["interval_ns"]))
        excerpt = window["scope"] == "excerpt"
        numbers = _fields(
            result,
            (
                "wall_ns",
                "overlap_ns",
                "internal_gap_ns",
                "host_launch_bubble_ns",
                "unobserved_ns",
                "observed_ns",
            ),
        )
        self.define(
            "window",
            "Window",
            f"⟨{start},{end},{numbers},{_bool(excerpt)},{_bool(result['window_below_floor'])}⟩",
        )
        if result["basis"] != ("matched_serial_excerpt" if excerpt else window["scope"]):
            raise ValueError("incorrect scope for end-to-end comparison")
        self.check(_bool(result["device_gap_only"]))
        self.price(
            "windowPrice",
            result,
            _nat(result["observed_ns"]),
            amounts=tuple(range(len(self.charges))) if excerpt else (),
        )
        self.define("amount", "Amount", _amount(result))
        ids = list(range(len(self.charges)))
        if excerpt:
            self.slices(result, ids)
        else:
            side = 0 if window["phase"] == "prefill" else 1
            lo, hi = _nat(window["layer_start"]), _nat(window["layer_stop"])
            paths = _rows(_record(self.design["ledger"])["paths"])
            expected: list[str] = []
            for key in ("optimistic", "median", "conservative"):
                point = _record(_record(self.plan["points"])[key])
                if hi:
                    path = paths[_nat(_list(point["paths"])[side])]
                    selected = [
                        _nat(x["job"])
                        for x in _rows(path["layers"])
                        for _ in range(_nat(x["count"]))
                    ][lo:hi]
                else:
                    selected = [_nat(_list(point["roots"])[side])]
                selected = selected * _nat(self.data["repeats"])
                groups = _list(_record(result["theory"])["jobs"])
                self.check(f"({_nums(groups[len(expected)])} : List Nat) == {_nums(selected)}")
                expected.append(_price(selected))
            hull = _bool("calibration" in _record(self.design["hardware"]))
            self.check(f"windowPrice == quote silicon {' '.join(expected)} {hull}")
        self.check(f"sum {_ref('residual', ids)} == amount")
        self.check(f"totalDelta {_ref('delta', ids)} == {_delta(result)}")
        self.check("windowOK window events windowPrice amount")
        host = _record(self.data["host_bubble"])
        entries = []
        for span in _list(host["candidate_intervals_ns"]):
            a, b = map(_nat, _list(span))
            entries.append(f"({a},{b})")
        self.check(f"bubbles window events {_vec(entries)} {_nat(host['observed_ns'])}")
        alerts = _nums([x["deficit_ns"] for x in _rows(self.data["window_alerts"])])
        self.check(
            f"({alerts} : List Nat) == (if window.below then "
            "[windowPrice.ns.opt-window.comparison] else [])"
        )
        if window["unit"] == "time_ns":
            self.check(
                f"window.lo == {_nat(window['start'])} && window.hi == {_nat(window['stop'])}"
            )
        else:
            self.check(
                "window.lo == (events.head?.map Event.left).getD 0 && "
                "window.hi == (events.map Event.right).foldl max 0"
            )
        self.check(f"({_nat(source['normalized_device_rows'])} : Nat) == events.length")
        self.flush()

    def emit(self) -> str:
        design = IntervalProof(self.design).emit()
        self.trace()
        self.categories()
        self.summary()
        self.lines.append("end TraceReplay")
        return design + _imports("Residual") + "\n".join(self.lines) + "\n"
