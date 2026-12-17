# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind binomial rank witnesses to grouped MMAD launches and the routed wire traffic."""

from __future__ import annotations

from collections import Counter

from .graph import Record
from .hardware import envelope
from .lean import Writer, _bool, _list, _nat, _record, _rows, _tuple, _vec
from .tails import TIERS


class PathProof:
    def __init__(self, writer: Writer, data: Record) -> None:
        self.w = writer
        self.ledger = _record(data["ledger"])
        self.jobs = _rows(self.ledger["jobs"])
        self.paths = _rows(self.ledger["paths"])
        self.routing = _record(_record(data["distribution"])["routing"])
        self.layouts = _rows(data["topologies"])
        self.layers = sum(_nat(n) for n in _record(_record(data["graph"])["layers"]).values())
        self.generate = _nat(_record(data["workload"])["output_tokens"]) > 1
        table = envelope(str(_record(data["hardware"])["sku"]))
        self.widths = {15 + k: b.cube_k for k, b in enumerate(table.lanes)}
        self.done: set[tuple[int, int]] = set()
        self.flows: dict[int, str] = {}
        self.issued: set[tuple[int, bool]] = set()

    def _attach(self, root: int, layers: list[Record]) -> None:
        pending = [
            _nat(layer["job"]) for layer in reversed(layers) for _ in range(_nat(layer["count"]))
        ]
        stack = [root]
        while stack:
            k = stack.pop()
            if pending and k == pending[-1]:
                pending.pop()
                continue
            job = self.jobs[k]
            if job["op"] == "serial":
                stack.extend(_nat(i) for i in reversed(_list(job["children"])))
            elif job["op"] not in ("pipeline", "handoff"):
                raise ValueError("layer path does not match the priced phase")
        if pending:
            raise ValueError("unbilled layer or wrong ordering")

    def _flow(self, i: int, ragged: bool) -> str:
        if (i, ragged) in self.issued:
            return self.flows[i]
        self.issued.add((i, ragged))
        job = self.jobs[i]
        op = job["op"]
        if op == "routed":
            terms = []
            shapes = _list(job["matrices_mnk"])
            issues = _list(job["expert_issues"])
            for shape, issue in zip(shapes, issues, strict=True):
                row = _list(issue)
                terms.append(_tuple([*_list(shape), *row, self.widths[_nat(row[4])]]))
            m = _nat(_list(shapes[0])[0])
            reads = _nat(_list(issues[0])[1])
            value = f"⟨{m},{reads},0,0⟩"
            self.w.check(
                f"issued job{i} {_vec(terms)} {value} {_bool(ragged)} {15 + len(self.widths)}"
            )
        elif op == "dispatch":
            value = f"⟨0,0,exchanged job{i},0⟩"
        elif op == "combine":
            value = f"⟨0,0,0,exchanged job{i}⟩"
        else:
            children = Counter(_nat(x) for x in _list(job["children"]))
            parts = [(self._flow(j, ragged), n) for j, n in children.items()]
            combined = _vec(f"({flow},{mult})" for flow, mult in parts if flow != "noFlow")
            if combined == "[]":
                self.flows[i] = "noFlow"
                return "noFlow"
            value = "combineFlows " + combined
        if i not in self.flows:
            self.flows[i] = f"flow{i}"
            self.w.define(f"flow{i}", "Flow", value)
        return self.flows[i]

    def _routes(self, layers: list[Record], tier: int, flags: Record, mesh: Record) -> None:
        ep = _nat(mesh["ep"])
        banks = _nat(mesh["tp"]) * _nat(mesh["dp"]) * _nat(mesh["pcp"]) // (ep * _nat(mesh["etp"]))
        copies = _nat(flags.get("hot_copies", 1))
        eplb = _bool(flags.get("eplb", False))
        waves = 0
        for layer in layers:
            routes = []
            for route in _rows(layer["routes"]):
                values = list(map(_nat, _list(route["geometry"])))
                fields = ",".join(map(str, values[:4]))
                rest = ",".join(map(str, values[5:]))
                ids = []
                for pair in _list(route["rank_tails"]):
                    repeats, k = map(_nat, _list(pair))
                    ids.append(f"({repeats},route{k})")
                args = f"⟨{fields},{_bool(values[4] == 1)},{rest},{_vec(ids)}⟩"
                self.w.check(
                    f"({values[2]} : Nat) == {ep} && {values[3]} == {copies} && "
                    f"{values[9]} == {banks} && {values[4]} == (if {eplb} then 1 else 0)"
                )
                iterations = _nat(route["iterations"])
                if not iterations:
                    raise ValueError("empty routing wave")
                waves += iterations * _nat(layer["count"])
                routes.extend([args] * iterations)
            flow = self._flow(_nat(layer["job"]), tier == 2)
            if routes or flow != "noFlow":
                self.w.check(f"consistent {_vec(routes)} {tier} {flow}")
        self.w.check(f"({waves} : Nat) ≤ {_nat(self.routing['waves'])}")

    def plan(self, plan: Record) -> None:
        layout = self.layouts[_nat(plan["topology"])]
        for tier, key in enumerate(TIERS):
            point = _record(_record(plan["points"])[key])
            roots = _list(point["roots"])
            paths = _list(point["paths"])
            for side, phase in enumerate(("prefill", "decode")):
                root, path = _nat(roots[side]), _nat(paths[side])
                layers = _rows(self.paths[path]["layers"])
                if (path, root) not in self.done:
                    self._attach(root, layers)
                    self.done.add((path, root))
                count = sum(_nat(x["count"]) for x in layers)
                expected = self.layers if side == 0 or self.generate else 0
                if count != expected:
                    raise ValueError("phase layer count differs from graph")
                if self.routing:
                    self._routes(layers, tier, _record(plan["features"]), _record(layout[phase]))
        self.w.flush()
