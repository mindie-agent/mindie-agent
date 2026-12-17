# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Translate sealed calibration facts and their independently replayed matches to Lean."""

from __future__ import annotations

from typing import cast

from .calibration import replay_overlay
from .coupling import EMPTY, Site, SparseRead, match, pipe
from .graph import Record
from .hardware import (
    FabricScope,
    LatencyQuantile,
    QuantileEnvelope,
    RateQuantile,
    ServiceBand,
    primitive_metrics,
    quantile_envelope,
)
from .lean import Writer, _bool, _list, _nat, _nums, _record, _tuple, _vec


def reference(raw: Record) -> QuantileEnvelope:
    return quantile_envelope(
        str(raw["sku"]),
        cast(RateQuantile, raw["rate_quantile"]),
        cast(LatencyQuantile, raw["latency_quantile"]),
        active_cast_aivs=_nat(raw["active_cast_aivs"]),
        fabric_scope=cast(FabricScope, raw["fabric_scope"]),
        overlay=replay_overlay(raw) or "base",
    )


def band_source(b: ServiceBand) -> str:
    values = (
        [b.optimistic, b.median, b.conservative] if b.median is not None else [b.optimistic] * 3
    )
    return f"⟨{_tuple(values)},{_bool(b.median is not None)}⟩"


def inventory(w: Writer, table: QuantileEnvelope, closure: Record) -> None:
    ref = primitive_metrics(table.sku, overlay="base")
    keys = [m.key for m in ref]
    todo = [i for i, m in enumerate(ref) if not m.complete and m.status != "unsupported"]
    done = [keys.index(m.key) for m in table.calibration.supplements] if table.calibration else []
    before, after = (
        _nums([keys.index(str(v)) for v in _list(closure[key])])
        for key in ("pending_before", "pending_after")
    )
    w.check(f"({before} : List Nat) == {_nums(todo)} && pending {before} {_nums(done)} == {after}")


def _work(x: Record) -> tuple[tuple[int, int], ...]:
    return tuple((_nat(a), _nat(b)) for a, b in (_list(v) for v in _list(x["work"])))


def _site(x: Record) -> Site:
    if "site" not in x:
        return Site()
    raw = _record(x["site"])
    reads = tuple(
        SparseRead(_nat(a), _nat(b), _nat(c)) for a, b, c in (_list(v) for v in _list(raw["reads"]))
    )
    site = Site(
        reads,
        _nat(raw["ranks"]),
        _nat(raw["calls"]),
        _nat(raw["groups"]),
        _nat(raw["tokens"]),
        tuple(str(x) for x in _list(raw["pipes"])),
        _nat(raw["solo_ns"]),
    )
    if not site.calls or raw != site.report() or any(min(read) <= 0 for read in reads):
        raise ValueError("invalid calibration geometry")
    return site


def _effect(x: Record) -> str:
    reads = _vec(_tuple(_list(v)) for v in _list(x["reads"]))
    slow = _tuple([x["slowdown_vs_max_per_mille_p50"], x["slowdown_vs_max_per_mille_tail"]])
    more = ",".join(
        _tuple(_list(x[k]))
        for k in ("network_bytes_per_s", "startup_ns", "inclusive_ns", "dispatch_ns")
    )
    return f"⟨{reads},{slow},{more}⟩"


def coupled_job(
    w: Writer, table: QuantileEnvelope, jobs: list[Record], i: int, kind: int, fixed: int, args: str
) -> bool:
    job = jobs[i]
    ref = EMPTY
    if table.calibration:
        site = _site(job)
        if kind == 2:
            children = [jobs[_nat(j)] for j in _list(job["children"])]
            end = len(table.lanes) - 3
            pipes = tuple(sorted(pipe(_work(child), end) for child in children))
            solo = max(_nat(_list(child["scenario_ns"])[0]) for child in children)
            if site != Site(pipes=pipes, solo_ns=solo):
                raise ValueError("incorrect parallel service geometry")
        shapes = tuple(
            (_nat(a), _nat(b), _nat(c))
            for a, b, c in (_list(row) for row in _list(job["matrices_mnk"]))
        )
        ref = match(table, str(job["op"]), site, _work(job), shapes)
    if not ref.matched and "coupling" not in job:
        w.check(f"checkJob prices {kind} {fixed} job{i} {args}")
        return False
    data = _record(job["coupling"])
    if data["matched"] != ref.report()["matched"]:
        raise ValueError("inconsistent calibration regime identity")
    w.define(f"effect{i}", "Effect", _effect(data))
    w.check(f"checkCalJob prices {kind} {fixed} job{i} {args} effect{i} {_effect(ref.report())}")
    return True
