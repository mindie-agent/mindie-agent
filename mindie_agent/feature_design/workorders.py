# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic L0 measurement requests from trace residuals and design decisions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, cast

from .alignment import Node
from .calibration import (
    CONTENTION,
    GATHER,
    RAGGED,
    SEGMENTS,
    CalibrationOverlay,
    OverlaySource,
    replay_overlay,
    resolve_overlay,
)
from .domain import mapping
from .graph import Record
from .hardware import PrimitiveMetric, envelope, primitive_metrics
from .reconciliation import DEGRADATION
from .reconciliation import SCHEMA as TRACE_SCHEMA
from .tails import ratio

SCHEMA = "mindie-calibration-workorder/1"
_STATS = ("certified_upper_capacity", "p05", "p50", "p95", "p99", "cv_pct", "n_samples")
Trigger = Literal["missing_distribution", "critical_threshold", "joint_threshold", "trace_excess"]


def _canonical(x: object) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rows(data: Record, field_name: str) -> list[Record]:
    rows = data[field_name]
    if not isinstance(rows, list):
        raise ValueError(f"expected an array of {field_name}")
    return [mapping(row, field_name) for row in rows]


@dataclass(frozen=True, slots=True, order=True)
class _Target:
    sku: str
    primitive: str
    metric: str
    bound: str

    @property
    def unit(self) -> str:
        if self.metric.endswith("_ns"):
            return "ns"
        if self.metric.endswith("_cycles"):
            return "cycles"
        if self.primitive.startswith("P06_"):
            return "ops/s/AIC"
        if self.metric in ("l2_effective_fraction", "hbm_rw_alpha"):
            return "dimensionless"
        if self.metric.endswith("per_core"):
            core = "/AIC" if "_aic_" in self.metric else "/AIV"
        else:
            core = (
                "/AIC"
                if self.metric.endswith("per_aic")
                else "/AIV"
                if self.metric.endswith("per_aiv")
                else ""
            )
        for kind, unit in (
            ("bytes", "B"),
            ("ops", "ops"),
            ("instructions", "instructions"),
            ("elems", "elements"),
        ):
            if kind + "_per_s" in self.metric:
                return unit + "/s" + core
        raise ValueError(f"unknown measurement unit for {self.metric}")

    @property
    def identifier(self) -> str:
        key = _canonical([SCHEMA, self.sku, self.primitive, self.metric, self.bound])
        return self.primitive[:3] + "-" + hashlib.sha256(key.encode()).hexdigest()[:20]


def _target(sku: str, metric: PrimitiveMetric) -> _Target:
    return _Target(
        sku, metric.primitive, metric.metric, "latency_lower" if metric.latency else "rate_upper"
    )


def _probe(sku: str, category: str) -> _Target:
    if category in ("attention", "selection", "mla_expand", "lookup"):
        return _Target(sku, GATHER, "gather_bytes_per_s", "rate_upper")
    if category in ("all_reduce", "all_to_all", "reduce_scatter", "all_gather", "link"):
        return _Target(sku, SEGMENTS, category + "_elapsed_ns", "latency_lower")
    if category in ("grouped_matmul", "fused_moe", "shared_expert"):
        return _Target(sku, RAGGED, category + "_elapsed_ns", "latency_lower")
    return _Target(sku, CONTENTION, category + "_elapsed_ns", "latency_lower")


@dataclass(slots=True)
class _Grid:
    matrices: set[tuple[int, ...]] = field(default_factory=set)
    tensors: set[tuple[int, ...]] = field(default_factory=set)
    messages: set[int] = field(default_factory=set)
    blocks: set[int] = field(default_factory=set)
    groups: set[int] = field(default_factory=set)
    dtypes: set[str] = field(default_factory=set)
    cast_aivs: set[int] = field(default_factory=set)
    experts: set[int] = field(default_factory=set)
    sizes: set[int] = field(default_factory=set)
    operations: set[str] = field(default_factory=set)

    def ingest(self, job: Node) -> None:
        self.operations.add(job["op"])
        self.matrices.update(tuple(v) for v in job["matrices_mnk"])
        traffic = {k: v for k, v in job["work"]}
        if 1 in traffic:
            self.messages.add(traffic[1])
        self.sizes.update(v for k, v in traffic.items() if k < 12 and k != 1)
        self.messages.update(v for k, v in traffic.items() if k in (2, 3))

    def observed(self, event: Record) -> None:
        self.tensors.update(
            tuple(x) for x in cast(list[list[int]], event["input_shapes"]) if x and min(x) > 0
        )
        self.dtypes.update(x for x in cast(list[str], event["input_dtypes"]) if x)
        if event["category"] in ("fused_moe", "grouped_matmul"):
            self.experts.update(
                x[0]
                for x in cast(list[list[int]], event["input_shapes"])
                if len(x) == 3 and x[0] > 0
            )
        for key, dst in (
            ("wire_bytes", self.messages),
            ("payload_bytes", self.messages),
            ("group_size", self.groups),
            ("blocks", self.blocks),
        ):
            value = event[key]
            if type(value) is int and value > 0:
                dst.add(value)

    def report(self, t: _Target) -> Record:
        key = t.primitive[:3]
        network = key in ("P18", "P19", "P23")
        dma = key == "P20"
        gather = key == "P21"
        ragged = key == "P24"
        if network:
            pipes = ["HCCL", "AIC+HCCL", "AIV+HCCL", "AIC+AIV+HCCL"]
        elif key == "P22":
            pipes = ["AIC", "AIV", "AIC+AIV", "AIC+AIV+HCCL"]
        elif dma:
            pipes = ["DMA", "DMA+AIC", "DMA+HCCL"]
        elif ragged:
            pipes = ["AIC", "AIC+AIV", "AIC+AIV+HCCL"]
        elif key in ("P02", "P03", "P06"):
            pipes = ["AIC"]
        elif key in ("P04", "P07", "P08", "P09", "P10", "P11"):
            pipes = ["AIV"]
        else:
            pipes = ["AIC", "AIV", "AIC+AIV"]
        messages = set(self.messages)
        if network or dma:
            messages.update((4096, 65536, 1048576, 16777216))
            for n in self.messages:
                messages.update((max(1, n // 2), n * 2))
        sku = envelope(t.sku)
        blocks = set(self.blocks) | {1}
        if any("AIC" in p for p in pipes):
            blocks.add(sku.aic)
        if any("AIV" in p for p in pipes):
            blocks.update({sku.aiv, *self.cast_aivs})
        grid: Record = {
            "operations": sorted(self.operations),
            "transfer_bytes": sorted(self.sizes),
            "matrix_mnk": [list(x) for x in sorted(self.matrices)],
            "input_shapes": [list(x) for x in sorted(self.tensors)],
            "input_dtypes": sorted(self.dtypes),
            "stride_bytes": [32, 128, 512, 4096, 65536] if gather else [32, 256],
            "block_size_bytes": [32, 256, 4096, 65536],
            "message_bytes": sorted(messages),
            "concurrent_pipes": pipes,
            "group_size": sorted(self.groups | ({2, 4, 8} if network else set())),
            "launch_blocks": sorted(blocks),
            "active_cast_aivs": sorted(self.cast_aivs),
        }
        if not self.matrices and not self.tensors:
            if key == "P06":
                grid["matrix_mnk"] = [[16, 256, 256], [128, 1024, 1024], [512, 2048, 4096]]
            else:
                grid["input_shapes"] = [[128, 128], [1024, 1024], [4096, 4096]]
        if ragged:
            grid.update(
                experts_per_rank=sorted(self.experts | {1, 4, 8, 16, 32}),
                tokens_per_expert=[1, 3, 8, 15, 16, 17, 32, 128],
                routing=["balanced", "single_hot", "empty_groups"],
            )
        if gather:
            grid.update(
                block_tokens=[16, 32, 64, 128],
                access=["contiguous", "strided", "random"],
                cache_state=["cold", "warm"],
            )
        if network:
            grid["rank_skew_us"] = [0, 10, 100]
        if dma:
            grid["host_memory"] = ["pinned", "pageable"]
        return grid


@dataclass(slots=True)
class _Order:
    target: _Target
    grid: _Grid = field(default_factory=_Grid)
    evidence: dict[str, Record] = field(default_factory=dict)
    decisions: set[str] = field(default_factory=set)
    triggers: set[Trigger] = field(default_factory=set)

    def add(self, trigger: Trigger, decision: str, evidence: Record) -> None:
        self.triggers.add(trigger)
        if decision:
            self.decisions.add(decision)
        row = {"trigger": trigger, "decision_id": decision, **evidence}
        self.evidence[_canonical(row)] = row

    def report(self) -> Record:
        t = self.target
        priority = 0 if "trace_excess" in self.triggers else 1 if self.decisions else 2
        return {
            "schema": SCHEMA,
            "workorder_id": t.identifier,
            "target_sku": t.sku,
            "proposed_primitive_id": t.primitive,
            "target_metric": t.metric,
            "bound_kind": t.bound,
            "priority": priority,
            "triggers": sorted(self.triggers),
            "unit": t.unit,
            "table_sha256": envelope(t.sku).sha256,
            "target_statistics": list(_STATS),
            "proposed_grid": self.grid.report(t),
            "decision_ids": sorted(self.decisions),
            "evidence": [self.evidence[k] for k in sorted(self.evidence)],
        }


def _lane_jobs(design: Record, plan: Record) -> dict[int, list[Node]]:
    jobs = cast(list[Node], mapping(design["ledger"], "ledger")["jobs"])
    needed = set()
    for point in mapping(plan["points"], "points").values():
        needed.update(cast(list[int], mapping(point, "point")["roots"]))
    result: dict[int, list[Node]] = {}
    seen = set()
    while needed:
        i = needed.pop()
        if i in seen:
            continue
        seen.add(i)
        job = jobs[i]
        if job["children"]:
            needed.update(job["children"])
        else:
            for lane, _ in job["work"]:
                result.setdefault(lane, []).append(job)
    return result


class CalibrationQueue:
    """Merge evidence by SKU, primitive and measurement, independent of ingestion order."""

    def __init__(self) -> None:
        self._orders: dict[_Target, _Order] = {}
        self._decisions: dict[str, Record] = {}
        self._completed: set[_Target] = set()

    def _complete(self, overlay: CalibrationOverlay | None) -> None:
        if overlay:
            self._completed.update(_target(overlay.sku, m) for m in overlay.supplements)

    def _order(self, target: _Target) -> _Order:
        if target not in self._orders:
            self._orders[target] = _Order(target)
        return self._orders[target]

    def inventory(self, sku: str, *, overlay: OverlaySource = "auto") -> None:
        """Request explicit gaps even if no currently priced decision uses that metric."""
        sku = envelope(sku).sku
        self._complete(resolve_overlay(sku, overlay))
        for metric in primitive_metrics(sku, overlay="base"):
            if not metric.complete and metric.status != "unsupported":
                self._order(_target(sku, metric)).add(
                    "missing_distribution",
                    "",
                    {
                        "status": metric.status,
                        "available": [q for q, _ in metric.quantiles],
                        "n_samples": metric.n_samples,
                    },
                )

    def _register(self, design: Record, plan: Record) -> str:
        key = str(plan["decision_id"])
        entry: Record = {
            "model": mapping(design["graph"], "graph")["identifier"],
            "sku": mapping(design["hardware"], "hardware")["sku"],
            "mesh": _rows(design, "topologies")[cast(int, plan["topology"])],
            "cuts": plan["cuts"],
            "policy": plan["features"],
            "quantization": plan["quantization"],
            "workload": design["workload"],
            "distribution": design["distribution"],
            "slo": design["slo"],
            **{
                k: mapping(design["hardware"], "hardware")[k]
                for k in (
                    "active_cast_aivs",
                    "fabric_scope",
                    "rate_quantile",
                    "latency_quantile",
                    "hbm_bytes",
                    "host_bytes",
                )
            },
            "can": plan["can"],
            "missing": plan["missing"],
            "uncalibrated_lanes": plan["uncalibrated_lanes"],
        }
        if self._decisions.setdefault(key, entry) != entry:
            raise ValueError("decision identity collision in calibration queue")
        return key

    def _design(self, design: Record, plans: list[Record]) -> None:
        hw = mapping(design["hardware"], "hardware")
        sku = str(hw["sku"])
        if hw["sha256"] != envelope(sku).sha256:
            raise ValueError("inconsistent primitive table digest")
        self._complete(replay_overlay(hw))
        metrics = {(m.primitive, m.metric): m for m in primitive_metrics(sku, overlay="base")}
        lanes = {str(row["name"]): (k, row) for k, row in enumerate(_rows(hw, "lanes"))}
        for plan in plans:
            if plan["can"] not in ("open", "quantile_sensitive"):
                continue
            gaps = cast(list[str], plan["uncalibrated_lanes"])
            thresholds = mapping(plan["thresholds"], "thresholds")
            switches = (
                {str(x["lane"]): x for x in _rows(thresholds, "single_lane")}
                if "single_lane" in thresholds
                else {}
            )
            joint = (
                {str(x["lane"]): x for x in _rows(thresholds, "joint_lanes")}
                if "joint_lanes" in thresholds
                else {}
            )
            names = set(gaps)
            if plan["can"] == "quantile_sensitive":
                names.update(switches)
                names.update(joint)
            if not names:
                continue
            decision = self._register(design, plan)
            jobs = _lane_jobs(design, plan)
            for name in sorted(names):
                index, lane = lanes[name]
                source = mapping(lane["source"], "source")
                metric = metrics[str(source["primitive"]), str(source["metric"])]
                order = self._order(_target(sku, metric))
                evidence: Record = {"lane": name, "status": metric.status, "scale": lane["scale"]}
                if name in switches:
                    switch = switches[name]
                    evidence["boundary"] = switch
                    evidence["per_unit_boundary"] = ratio(
                        Fraction(cast(int, switch["threshold"]), cast(int, lane["scale"]))
                    )
                trigger: Trigger = "missing_distribution" if name in gaps else "critical_threshold"
                if name in joint:
                    trigger = "joint_threshold"
                    evidence.update(
                        joint_target=joint[name],
                        required_together=sorted(joint),
                        joint_recovery_per_mille=thresholds["joint_recovery_per_mille"],
                        per_unit_target=ratio(
                            Fraction(cast(int, joint[name]["target"]), cast(int, lane["scale"]))
                        ),
                    )
                order.add(trigger, decision, evidence)
                if name in ("fabric", "startup_ns"):
                    mesh = _rows(design, "topologies")[cast(int, plan["topology"])]
                    for side in ("prefill", "decode"):
                        axes = mapping(mesh[side], side)
                        order.grid.groups.update(
                            cast(int, axes[k])
                            for k in ("tp", "ep", "etp", "pcp", "dcp")
                            if cast(int, axes[k]) > 1
                        )
                for job in jobs[index]:
                    order.grid.ingest(job)
                if name == "cast":
                    order.grid.cast_aivs.add(cast(int, lane["scale"]))

    def _trace(self, report: Record, design: Record, plan: Record) -> None:
        source = mapping(report["source"], "source")
        jobs = cast(list[Node], mapping(design["ledger"], "ledger")["jobs"])
        events = _rows(report, "events")
        sku = str(mapping(design["hardware"], "hardware")["sku"])
        for charge in _rows(report, "charges"):
            if charge["reason"] != "uncalibrated_hardware_degradation":
                continue
            decision = self._register(design, plan)
            (index,) = cast(list[int], charge["events"])
            event = events[index]
            estimate = mapping(charge["theory"], "theory")
            excess = cast(int, charge["observed_ns"]) - cast(int, estimate["conservative_ns"])
            if excess <= 0 or estimate["uncalibrated_lanes"] or event["clipped"]:
                raise ValueError("invalid or uncalibrated degradation trigger")
            target = _probe(sku, str(charge["category"]))
            ids = cast(list[list[int]], estimate["jobs"])[2]
            # A probe covers the matched work only. Do not silence a different
            # message size, rank count or group geometry on the same SKU.
            if any(
                primitive == target.primitive
                for j in ids
                for primitive, _ in cast(
                    list[tuple[str, int]], jobs[j].get("coupling", {}).get("matched", [])
                )
            ):
                continue
            order = self._order(target)
            order.grid.observed(event)
            for j in ids:
                order.grid.ingest(jobs[j])
            order.add(
                "trace_excess",
                decision,
                {
                    "file": source["file"],
                    "sha256": source["sha256"],
                    "window": source["window"],
                    "source_row": event["source_row"],
                    "kernel": event["name"],
                    "category": event["category"],
                    "observed_ns": charge["observed_ns"],
                    "conservative_ns": estimate["conservative_ns"],
                    "inclusive_excess_ns": excess,
                    "exposed_excess_ns": charge[DEGRADATION],
                    "input_shapes": event["input_shapes"],
                    "input_dtypes": event["input_dtypes"],
                    "input_formats": event["input_formats"],
                    "blocks": event["blocks"],
                    "wire_bytes": event["wire_bytes"],
                    "payload_bytes": event["payload_bytes"],
                    "theoretical_fabric_bytes": sum(
                        v for j in ids for k, v in jobs[j]["work"] if k == 1
                    ),
                },
            )

    def ingest(self, report: Mapping[str, object]) -> None:
        if report["schema"] == TRACE_SCHEMA:
            design = mapping(report["design"], "design")
            plan = _rows(design, "plans")[cast(int, report["plan"])]
            if plan["decision_id"] != report["decision_id"]:
                raise ValueError("trace and decision do not match")
            self._design(design, [plan])
            self._trace(dict(report), design, plan)
        elif report["schema"] == "feature-design/3":
            design = dict(report)
            self._design(design, _rows(design, "plans"))
        else:
            raise ValueError("expected a feature-design/3 or trace reconciliation report")

    def report(self) -> Record:
        tasks = [
            order.report() for t, order in sorted(self._orders.items()) if t not in self._completed
        ]
        linked = {k for task in tasks for k in cast(list[str], task["decision_ids"])}
        return {
            "schema": SCHEMA,
            "protocol": {
                "grid": "proposed_sweep_with_matched_isolated_controls",
                "samples": "keep_raw_repetitions_per_cell_and_device",
                "capacity": "require_independent_physical_bound_never_fit_to_sample_extrema",
                "interpretation": "test_hypotheses_then_replay_linked_decisions",
                "joint_threshold": "restore_all_required_together_for_the_same_decision",
                "units": "per_service_unit_before_scaling_cv_in_percent_n_is_a_count",
            },
            "counts": dict(sorted(Counter(str(x["target_sku"]) for x in tasks).items())),
            "workorders": sorted(tasks, key=lambda x: cast(int, x["priority"])),
            "decisions": {k: self._decisions[k] for k in sorted(linked)},
        }


def calibration_workorders(
    reports: Iterable[Mapping[str, object]],
    *,
    inventory_skus: Iterable[str] = (),
    overlay: OverlaySource = "auto",
) -> Record:
    queue = CalibrationQueue()
    for sku in inventory_skus:
        queue.inventory(sku, overlay=overlay)
    for report in reports:
        queue.ingest(report)
    return queue.report()


def workorders_markdown(bundle: Record) -> str:
    if bundle["schema"] != SCHEMA:
        raise ValueError("unexpected workorder schema")
    tasks = _rows(bundle, "workorders")
    lines = [
        "# Stage 4 L0 calibration queue",
        "",
        f"{len(tasks)} workorders for {len(mapping(bundle['decisions'], 'decisions'))} linked decisions.",
        "Each row identifies a measurement hypothesis. The JSON includes the proposed scan grid, "
        "observed shapes, per-unit thresholds and decision IDs. Empty links denote inventory gaps.",
        "Keep independent physical bounds and raw per-device samples for p05, p50, p95, p99, CV and n.",
        "",
        "Joint thresholds require every indicated lane for the same decision. A target is a test condition, "
        "not a measured value.",
        "",
        "| Priority | Workorder | SKU | Primitive | Metric | Unit | Trigger | Decisions |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for task in tasks:
        triggers = ", ".join(cast(list[str], task["triggers"]))
        size = len(cast(list[str], task["decision_ids"]))
        lines.append(
            f"| {task['priority']} | {task['workorder_id']} | {task['target_sku']} | "
            f"{task['proposed_primitive_id']} | {task['target_metric']} | {task['unit']} | {triggers} | {size} |"
        )
    return "\n".join(lines) + "\n"
