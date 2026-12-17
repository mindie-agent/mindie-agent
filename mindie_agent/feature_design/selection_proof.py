# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit finite-domain checks using numeric encodings local to each feature axis."""

from __future__ import annotations

from typing import cast

from .choices import dimensions
from .domain import Choice, Mesh, mechanisms
from .graph import Record
from .lean import Writer, _bool, _list, _nat, _nums, _record, _rows, _vec


def _mesh(row: Record) -> Mesh:
    return Mesh(
        _nat(row["tp"]),
        _nat(row["dp"]),
        _nat(row["pcp"]),
        _nat(row["dcp"]),
        _nat(row["ep"]),
        _nat(row["etp"]),
        _nat(row["pp"]),
    )


def _axes(plan: Record, layouts: list[Record]) -> Choice:
    layout = layouts[_nat(plan["topology"])]
    flags = cast(Choice, _record(plan["features"]))
    quant = cast(Choice, _record(plan["quantized"]))
    widths = dimensions(_mesh(_record(layout["prefill"])), _mesh(_record(layout["decode"])))
    return (
        flags
        | {"disaggregate": layout["mode"] == "disaggregated"}
        | mechanisms(flags)
        | quant
        | widths
    )


def _code(value: object) -> int:
    if type(value) is bool:
        return int(value)
    if isinstance(value, str):
        return int.from_bytes(b"\x01" + value.encode())
    return _nat(value)


def _restriction(row: Record, key: str) -> str:
    a, b, c = (
        _record(row[field])
        for field in ("forced_mechanisms", "minimum_values", "remaining_alternatives")
    )
    forced = f"some {_code(a[key])}" if key in a else "none"
    limit = f"some {_nat(b[key])}" if key in b else "none"
    choices = _nums([_code(v) for v in _list(c.get(key, []))])
    return f"⟨{forced},{limit},{choices}⟩"


class SelectionProof:
    def __init__(self, writer: Writer, data: Record) -> None:
        self.writer = writer
        self.rows = _rows(data["plans"])
        layouts = _rows(data["topologies"])
        self.coordinates = [_axes(plan, layouts) for plan in self.rows]
        self.axes = {}
        for item in _list(_record(data["space"])["axes"]):
            key, values = _list(item)
            self.axes[str(key)] = [_code(x) for x in _list(values)]
        self.writer.define("axes", "List (List Nat)", _vec(_nums(v) for v in self.axes.values()))

    def coverage(self, ids: list[int]) -> None:
        blocks = []
        for i in ids:
            plan = self.rows[i]
            flags = _record(plan["features"])
            if flags.keys() != self.axes.keys():
                raise ValueError("candidate feature axes do not match the domain")
            values = _nums([_code(flags[k]) for k in self.axes])
            depth = _nat(plan["prefix_length"])
            count = _nat(plan["multiplicity"])
            blocks.append(f"⟨{values},{depth},{count},status{i}⟩")
        self.writer.check(f"covers axes {_vec(blocks)}")

    def projections(self, domain: Record, ids: list[int]) -> None:
        must = _record(domain["must"])
        robust = _record(must["for_robust"])
        keys = self.coordinates[ids[0]].keys()
        if any(self.coordinates[i].keys() != keys for i in ids):
            raise ValueError("incomplete feature projections")
        for group in (must, robust):
            for field in ("forced_mechanisms", "minimum_values", "remaining_alternatives"):
                if _record(group[field]).keys() - keys:
                    raise ValueError("unknown feature in Must")
        statuses = _vec(f"status{i}" for i in ids)
        for k in keys:
            xs = [self.coordinates[i][k] for i in ids]
            if any(type(x) is not type(xs[0]) for x in xs):
                raise ValueError("mixed coordinate types")
            if all(x == xs[0] for x in xs) and all(
                k not in _record(g[f])
                for g in (must, robust)
                for f in ("forced_mechanisms", "minimum_values", "remaining_alternatives")
            ):
                continue
            values = _nums([_code(x) for x in xs])
            self.writer.check(
                f"checkAxis {values} {statuses} {_bool(type(xs[0]) is int)} "
                f"{_restriction(must, k)} {_restriction(robust, k)}"
            )
        worth = _record(domain["worth"])
        for field, tier, status in (("pareto", 2, 3), ("optimistic_pareto", 0, 1)):
            entries = _vec(
                f"({i},status{i},case{i}_{tier})" for i in ids if "points" in self.rows[i]
            )
            self.writer.check(f"frontier {entries} {status} == {_nums(worth[field])}")
