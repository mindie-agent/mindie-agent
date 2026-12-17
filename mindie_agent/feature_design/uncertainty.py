# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parse the optional distributional extension without changing point requests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import cast, get_args

from .algebra import PrefixRange
from .calibration import CalibrationOverlay, OverlaySource
from .decision import Engine
from .domain import Problem, mapping
from .graph import Record
from .hardware import (
    FabricScope,
    LatencyQuantile,
    QuantileEnvelope,
    RateQuantile,
    envelope,
    quantile_envelope,
)
from .tails import TIERS, Acceptance, RoutingLaw, ratio

Interval = tuple[int, int]


def _interval(value: object, label: str) -> Interval:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(v) is not int for v in value)
        or not 0 <= value[0] <= value[1] <= 1000
    ):
        raise ValueError(f"{label} needs [low,high] in integer per mille")
    return value[0], value[1]


def _risk(config: Record) -> Fraction:
    if "tail_risk" in config:
        raw = config["tail_risk"]
        if "tail_risk_per_mille" in config or type(raw) not in (str, float):
            raise ValueError("specify one exact decimal or fractional tail_risk")
        try:
            risk = Fraction(str(raw))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid tail_risk") from exc
    else:
        r = config.get("tail_risk_per_mille", 10)
        if type(r) is not int:
            raise ValueError("tail_risk_per_mille must be an integer")
        risk = Fraction(r, 1000)
    if not 0 < risk < 1:
        raise ValueError("tail risk must be strictly between zero and one")
    return risk


def requested(request: Record) -> bool:
    if request.get("schema") == "feature-design/3" or "envelope" in request:
        return True
    w = request.get("workload")
    return isinstance(w, dict) and (
        bool({"routing", "prefix_hit_per_mille", "acceptance_per_mille"} & w.keys())
        or any(isinstance(w.get(k), list) for k in ("accepted_per_mille", "sparse_union_per_mille"))
    )


@dataclass(frozen=True, slots=True)
class Scenarios:
    physical: Problem
    hardware: QuantileEnvelope
    risk: Fraction
    routing: RoutingLaw | None
    acceptance: Acceptance | None
    sparse: Interval
    prefix: Interval
    prefix_tokens: tuple[int, int, int]

    @property
    def fixed_work(self) -> bool:
        return (
            not self.routing
            and self.sparse[0] == self.sparse[1]
            and self.prefix_tokens[0] == self.prefix_tokens[2]
        )

    def engines(self) -> tuple[Engine, Engine, Engine]:
        def span(tier: int) -> PrefixRange | None:
            if self.prefix_tokens[0] == self.prefix_tokens[2] or tier == 1:
                return None
            return PrefixRange(*self.prefix, upper=tier == 2)

        opt = Engine(
            self.physical, self.routing, distinguish_collectives=True, prefix_range=span(0)
        )
        if self.fixed_work:
            return opt, opt, opt
        lo, hi = self.sparse
        other = []
        for i, union in ((1, (lo + hi) // 2), (2, hi)):
            law = replace(self.routing, tier=TIERS[i]) if self.routing else None
            work = replace(
                self.physical.work,
                reusable_prefix=self.prefix_tokens[i],
                sparse_union_per_mille=union,
            )
            other.append(
                Engine(
                    replace(self.physical, work=work),
                    law,
                    distinguish_collectives=True,
                    prefix_range=span(i),
                )
            )
        return opt, other[0], other[1]

    def report(self) -> Record:
        w = self.physical.work
        return {
            "tail_risk": ratio(self.risk),
            "routing": (
                {
                    "model": "hotspot" if self.routing.hot_per_mille else "uniform",
                    "hot_per_mille": self.routing.hot_per_mille,
                    "waves": self.routing.waves,
                    "risk": ratio(self.routing.risk),
                }
                if self.routing
                else {}
            ),
            "acceptance": (
                {
                    "low": self.acceptance.low,
                    "high": self.acceptance.high,
                    "risk": ratio(self.acceptance.risk),
                }
                if self.acceptance
                else {}
            ),
            "sparse_union_per_mille": list(self.sparse),
            "prefix_hit_per_mille": list(self.prefix),
            "reusable_prefix_tokens": list(self.prefix_tokens),
            "prefix_extrema": "integer_per_mille_including_query_tile_and_chunk_boundaries",
            "fixed_accepted_per_mille": w.accepted_per_mille if not self.acceptance else None,
            "hardware_scope": "marginal_quantiles_conditional_on_joint_service",
            "round_model": "P18.startup_ns_per_ordered_round",
            "matrix_barrier": "one_per_cube_leaf",
            "writeback_sync": "one_per_d2h_leaf",
        }


def parse_scenarios(request: Record) -> Scenarios:
    if request.get("schema", "feature-design/3") not in ("feature-design/2", "feature-design/3"):
        raise ValueError("expected feature-design/3")
    raw = request.copy()
    config = mapping(raw.pop("envelope", {}), "envelope").copy()
    if extra := config.keys() - {
        "rate_quantile",
        "latency_quantile",
        "tail_risk_per_mille",
        "tail_risk",
        "active_cast_aivs",
        "fabric_scope",
        "calibration_overlay",
    }:
        raise ValueError(f"unknown envelope fields {sorted(extra)}")
    rate, latency = config.get("rate_quantile", "p05"), config.get("latency_quantile", "p95")
    if rate not in get_args(RateQuantile) or latency not in get_args(LatencyQuantile):
        raise ValueError("invalid rate_quantile or latency_quantile")
    w = mapping(raw.get("workload"), "workload").copy()
    hot = 0
    routed = "routing" in w
    if routed:
        routing = mapping(w.pop("routing"), "routing")
        if (
            routing.keys() - {"model", "hot_per_mille", "tail_risk_per_mille", "tail_risk"}
            or {"hot_jobs", "hot_per_mille"} & w.keys()
        ):
            raise ValueError("choose one routing law or deterministic hot workload")
        for key in ("tail_risk_per_mille", "tail_risk"):
            if key in routing:
                if key in config:
                    raise ValueError("duplicate tail risk")
                config[key] = routing[key]
        model = routing.get("model")
        weight = routing.get("hot_per_mille", 0)
        if type(weight) is not int or not (
            (model == "uniform" and weight == 0) or (model == "hotspot" and 0 < weight <= 1000)
        ):
            raise ValueError("expected uniform routing or hotspot with a positive mixture weight")
        hot = weight
        w["hot_per_mille"] = hot
    risk = _risk(config)
    if "acceptance_per_mille" in w:
        if "accepted_per_mille" in w:
            raise ValueError("choose one acceptance model")
        w["accepted_per_mille"] = list(_interval(w.pop("acceptance_per_mille"), "acceptance"))
    acceptance = None
    if isinstance(w.get("accepted_per_mille"), list):
        low, high = _interval(w["accepted_per_mille"], "acceptance")
        acceptance = Acceptance(low, high, risk / 2 if routed else risk)
        w["accepted_per_mille"] = 1000 if high else 0
    sparse = None
    if isinstance(w.get("sparse_union_per_mille"), list):
        sparse = _interval(w["sparse_union_per_mille"], "sparse_union_per_mille")
        w["sparse_union_per_mille"] = sparse[0]
    prefix = (0, 0)
    if "prefix_hit_per_mille" in w:
        value = w.pop("prefix_hit_per_mille")
        prefix = _interval([value, value] if type(value) is int else value, "prefix_hit_per_mille")
        n = w.get("input_tokens")
        if type(n) is not int or n < 1 or "reusable_prefix" in w:
            raise ValueError("prefix hits need input_tokens and replace reusable_prefix")
        # The final prompt token must still produce logits even on a full cache hit.
        w["reusable_prefix"] = min(n - 1, n * prefix[1] // 1000)
    raw["workload"] = w
    raw["schema"] = "feature-design/2"
    q = Problem.parse(raw)
    if not q.hw.sku:
        raise ValueError("empirical envelopes require hardware.sku")
    hw = q.hw.report()
    if hw["overrides"] or any(k != "hbm_bytes" for k in mapping(hw["counterfactual"], "ports")):
        raise ValueError("changed peak rates cannot reuse a sealed empirical distribution")
    if q.hw.hbm_bytes > envelope(q.hw.sku).hbm_bytes:
        raise ValueError("HBM budget exceeds the physical SKU")
    active = config.get("active_cast_aivs", envelope(q.hw.sku).aiv)
    if type(active) is not int:
        raise ValueError("active_cast_aivs must be an integer")
    source = config.get("calibration_overlay", "auto")
    overlay: OverlaySource
    if isinstance(source, str):
        if source == "base":
            overlay = "base"
        elif source == "auto":
            overlay = "auto"
        elif source.strip():
            overlay = Path(source)
        else:
            raise ValueError("calibration_overlay must identify a file, auto or base")
    elif isinstance(source, (CalibrationOverlay, Path)):
        overlay = source
    else:
        raise ValueError("calibration_overlay must identify a file, auto or base")
    table = quantile_envelope(
        q.hw.sku,
        cast(RateQuantile, rate),
        cast(LatencyQuantile, latency),
        active_cast_aivs=active,
        fabric_scope=cast(FabricScope, config.get("fabric_scope", "table")),
        overlay=overlay,
    )
    if active != envelope(q.hw.sku).aiv:
        limit = next(b.optimistic for b in table.lanes if b.name == "cast")
        q = replace(q, hw=replace(q.hw, vector_cast_bytes_per_s=limit))
    law = None
    if routed:
        if "moe" not in q.graph.traits:
            raise ValueError("routing distribution requires an MoE graph")
        main = sum(bool(layer.experts) for layer in q.graph.layers)
        draft = q.graph.draft if q.derive_draft else None
        repeats = max(int(v) for v in q.axes.get("drafts", (0,)))
        draft_count = max(len(draft.layers), repeats) if draft and repeats else 0
        waves = (
            main * (2 if True in q.axes.get("dual_batch", ()) else 1) + draft_count
        ) * q.work.steps
        law = RoutingLaw(hot, risk / 2 if acceptance else risk, waves, "optimistic")
    hit = q.work.reusable_prefix
    n = q.work.input_tokens
    hits = (
        (hit, min(n - 1, n * sum(prefix) // 2000), min(n - 1, n * prefix[0] // 1000))
        if prefix[1]
        else (hit, hit, hit)
    )
    union = q.work.sparse_union_per_mille
    return Scenarios(q, table, risk, law, acceptance, sparse or (union, union), prefix, hits)
