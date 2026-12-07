# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Versioned simulator screening batch shared by the simulator and ledger."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

SCREEN_RESULT_SCHEMA: Literal["sim-screen-result/1"] = "sim-screen-result/1"
MetricDirection = Literal["maximize", "minimize"]
ScreenStatus = Literal["pass", "queued", "screened_out", "pending"]


def metric_unit(metric: str) -> str:
    name = metric.strip().lower()
    if name.endswith("_ms") or name in {"ttft", "tpot"}:
        return "ms"
    if name.endswith("_per_die"):
        return "tok/s/die"
    if name in {"throughput_tok_s", "tps", "goodput_tps", "tok_s", "throughput"}:
        return "tok/s"
    return "unspecified"


def _number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if (type(value) is not int and type(value) is not float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number or null")
    return float(value)


@dataclass(frozen=True, slots=True)
class SimScreenEntry:
    candidate_id: str
    status: ScreenStatus
    hbm_feasible: bool | None
    predicted_metric: float | None
    baseline_metric: float | None = None
    predicted_ratio: float | None = None
    hbm_used_gib: float | None = None
    hbm_budget_gib: float | None = None
    reject_reason: str | None = None
    infra_error_reason: str | None = None
    target_knobs: tuple[tuple[str, str], ...] = ()
    sim_headroom_ratio: float | None = None
    source_digest: str | None = None
    config_key: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if self.status not in ("pass", "queued", "screened_out", "pending"):
            raise ValueError(f"Invalid candidate status: {self.status!r}")
        if self.hbm_feasible is not None and type(self.hbm_feasible) is not bool:
            raise ValueError("hbm_feasible must be a boolean or null")
        if self.status == "screened_out" and (self.infra_error_reason or self.hbm_feasible is not False):
            raise ValueError("screened_out requires proved infeasibility; infra error must stay pending")
        if self.status == "pending" and not self.infra_error_reason:
            raise ValueError("pending screen entry must explain infra_error_reason")
        if self.status in ("pass", "queued") and (self.hbm_feasible is False or self.infra_error_reason):
            raise ValueError("a queued candidate cannot be infeasible or have a screening error")
        for name, value in (
            ("predicted_metric", self.predicted_metric),
            ("baseline_metric", self.baseline_metric),
            ("predicted_ratio", self.predicted_ratio),
            ("hbm_used_gib", self.hbm_used_gib),
            ("hbm_budget_gib", self.hbm_budget_gib),
            ("sim_headroom_ratio", self.sim_headroom_ratio),
        ):
            _number(value, name)
        if self.sim_headroom_ratio is not None and self.sim_headroom_ratio <= 0:
            raise ValueError("sim_headroom_ratio must be positive")
        if self.source_digest is not None and (
            not re.fullmatch(r"sha256:[0-9a-f]{64}", self.source_digest)
            or self.source_digest == "sha256:" + "0" * 64
        ):
            raise ValueError("invalid candidate source_digest")


@dataclass(frozen=True, slots=True)
class SimScreenResult:
    schema_version: Literal["sim-screen-result/1"] = SCREEN_RESULT_SCHEMA
    metric_name: str = "throughput_tok_s"
    direction: MetricDirection = "maximize"
    baseline_metric: float | None = None
    execution_backend: str = "canonical_origin"
    candidates: tuple[SimScreenEntry, ...] = ()
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCREEN_RESULT_SCHEMA:
            raise ValueError(f"Unsupported sim screen schema_version: {self.schema_version!r}")
        if not self.metric_name.strip() or self.direction not in ("minimize", "maximize"):
            raise ValueError("sim screening requires a metric and direction")
        expected_unit = metric_unit(self.metric_name)
        if self.unit is not None and (
            not self.unit.strip() or (expected_unit != "unspecified" and self.unit != expected_unit)
        ):
            raise ValueError("sim screening unit conflicts with its metric")
        _number(self.baseline_metric, "baseline_metric")
        if len({row.candidate_id for row in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate screening candidate_id")

    @property
    def metric_unit(self) -> str:
        return self.unit if self.unit is not None else metric_unit(self.metric_name)


def _text(raw: Mapping[str, object], key: str, default: str | None = None) -> str | None:
    value = raw.get(key, default)
    if value is not None and (type(value) is not str or not value.strip()):
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _entry(raw: object) -> SimScreenEntry:
    if not isinstance(raw, Mapping):
        raise ValueError("screen candidate must be an object")
    candidate = cast(Mapping[str, object], raw)
    knobs = cast(Mapping[object, object] | Iterable[tuple[object, object]], candidate.get("target_knobs", {}))
    return SimScreenEntry(
        candidate_id=_text(candidate, "candidate_id") or "",
        status=cast(ScreenStatus, _text(candidate, "status")),
        hbm_feasible=cast(bool | None, candidate.get("hbm_feasible")),
        predicted_metric=_number(candidate.get("predicted_metric"), "predicted_metric"),
        baseline_metric=_number(candidate.get("baseline_metric"), "baseline_metric"),
        predicted_ratio=_number(candidate.get("predicted_ratio"), "predicted_ratio"),
        hbm_used_gib=_number(candidate.get("hbm_used_gib"), "hbm_used_gib"),
        hbm_budget_gib=_number(candidate.get("hbm_budget_gib"), "hbm_budget_gib"),
        reject_reason=_text(candidate, "reject_reason"),
        infra_error_reason=_text(candidate, "infra_error_reason"),
        target_knobs=tuple(sorted((str(k), str(v)) for k, v in dict(knobs).items())),
        sim_headroom_ratio=_number(candidate.get("sim_headroom_ratio"), "sim_headroom_ratio"),
        source_digest=_text(candidate, "source_digest"),
        config_key=_text(candidate, "config_key"),
    )


def decode_sim_screen(raw: Mapping[str, object]) -> SimScreenResult:
    """Decode the canonical batch wire representation."""
    candidates = raw.get("candidates")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("screen result requires a candidates list")
    return SimScreenResult(
        schema_version=cast(Literal["sim-screen-result/1"], raw.get("schema_version")),
        metric_name=_text(raw, "metric_name", "throughput_tok_s") or "",
        direction=cast(MetricDirection, _text(raw, "direction", "maximize")),
        baseline_metric=_number(raw.get("baseline_metric"), "baseline_metric"),
        execution_backend=_text(raw, "execution_backend", "canonical_origin") or "",
        candidates=tuple(_entry(item) for item in cast(Iterable[object], candidates)),
        unit=_text(raw, "unit"),
    )
