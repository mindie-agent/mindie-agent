# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real workload declarations and machine-readable pytest diagnostics."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal

import pytest

PERF_ROOT = Path(__file__).resolve().parent
ROOT = PERF_ROOT.parents[1]
SUBSYSTEMS = {
    "L0": "contracts",
    "L1": "sim.formula",
    "L2": "sim.topology",
    "L3": "sim.export",
    "L4": "cli",
    "P7": "sim.network",
}
LEVELS = tuple(SUBSYSTEMS)


@dataclass(frozen=True, slots=True)
class Workload:
    model: str
    chip: str
    tp: int = 2
    ep: int = 1
    dp: int = 1
    batch: int = 2
    seq_len: int = 256
    layers: int = 2

    def to_spec(self, **overrides):
        from mindie_agent.sim.spec import (
            UNSET,
            ExpertOverrides,
            HardwareTarget,
            OptimizationSpec,
            ParallelSpec,
            SimulationSpec,
            WorkloadSpec,
        )

        tp = int(overrides.pop("tp", self.tp))
        ep = int(overrides.pop("ep", self.ep))
        dp = int(overrides.pop("dp", self.dp))
        pp = int(overrides.pop("pp", 1))
        num_devices = int(overrides.pop("num_devices", tp * dp * pp))
        layers = int(overrides.pop("layers", self.layers))
        quant = overrides.pop("quant", "bf16")
        kv_cache_dtype = overrides.pop("kv_cache_dtype", UNSET)
        prompt_tokens = int(overrides.pop("prompt_tokens", self.seq_len))
        output_tokens = int(overrides.pop("output_tokens", 4))
        concurrency = int(overrides.pop("concurrency", self.batch))
        role = overrides.pop("role", "colocated")
        ttft_slo_ms = overrides.pop("ttft_slo_ms", UNSET)
        tpot_slo_ms = overrides.pop("tpot_slo_ms", UNSET)
        exclude_opts = tuple(overrides.pop("exclude_optimizations", ()))
        mlapo = False if "mla_prolog_fusion" in exclude_opts else UNSET
        return SimulationSpec(
            model=self.model,
            hardware=HardwareTarget(sku=self.chip, num_devices=num_devices),
            parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp),
            opt=OptimizationSpec(
                quant=quant,
                kv_cache_dtype=kv_cache_dtype,
                mlapo=mlapo,
            ),
            workload=WorkloadSpec(
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                concurrency=concurrency,
                role=role,
                ttft_slo_ms=ttft_slo_ms,
                tpot_slo_ms=tpot_slo_ms,
            ),
            expert=ExpertOverrides(layers=layers),
            admission_tier="structural_probe",
        )

    def compose(self, **overrides):
        from mindie_agent.sim.resolve import resolve_scenario
        from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts

        scenario = resolve_scenario(self.to_spec(**overrides))
        case, _, _, _ = bridge_scenario_to_contracts(scenario)
        return case

    def evaluate_step(
        self,
        *,
        phase: str = "decode",
        tokens: int = 1,
        context: int | None = None,
        sequences: int | None = None,
        **overrides,
    ):
        from mindie_agent.sim.export.bundle import project_sealed_winner
        from mindie_agent.sim.frontend import admit_and_compile_step
        from mindie_agent.sim.resolve import resolve_scenario, resolve_step
        from mindie_agent.sim.schema.step import StepRequest
        from mindie_agent.sim.spec import DecodeRequest, PrefillRequest

        ctx = self.seq_len if context is None else context
        bs = self.batch if sequences is None else sequences
        scenario = resolve_scenario(self.to_spec(**overrides))
        req_spec = (
            PrefillRequest(bs=bs, prompt_len=tokens + ctx, prefix_len=ctx)
            if phase == "prefill"
            else DecodeRequest(bs=bs, ctx=ctx)
        )
        step = resolve_step(scenario, req_spec)
        compiled = admit_and_compile_step(step, evaluate=True)
        case = compiled.build_result.bridge.case
        receipt = compiled.evaluated_origin.value
        step_req = StepRequest(phase, tokens=tokens, context=ctx, sequences=bs, scope="model")
        bundle = project_sealed_winner(
            receipt,
            compiled.physical_plan,
            step_req,
            prompt_tokens=self.seq_len,
            output_tokens=4,
            model_name=self.model,
        )
        return case, step_req, compiled, receipt, bundle


QWEN_DENSE = Workload("qwen3-32b", "Ascend910B4-1")
QWEN_MOE = Workload("qwen3-30b-a3b", "Ascend910_9362", tp=4, ep=2)
DEEPSEEK = Workload("deepseek-v3", "Ascend910_9362", tp=4, ep=2, layers=4)
KIMI = Workload("kimi-k3", "Ascend950DT_9582", tp=4, ep=2)
GDN = Workload("qwen3.6-35b-a3b", "Ascend950DT_9582")


def _delta(expected, actual) -> float | str | None:
    if (type(expected) in (int, float) and type(actual) in (int, float)
            and math.isfinite(expected) and math.isfinite(actual)):
        if expected != 0:
            return 100 * (actual - expected) / abs(expected)
        return 0.0 if actual == 0 else ("+inf" if actual > 0 else "-inf")
    return None


def _json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@dataclass(frozen=True, slots=True)
class PerfDiagnosis:
    level: str
    subsystem: str
    workload: Workload
    stage: str
    metric: str
    expected: object
    actual: object
    suspected_culprit: str
    status: str
    details: object = None

    def record(self) -> dict:
        delta = _delta(self.expected, self.actual)
        return {
            "level": self.level, "subsystem": self.subsystem, "workload": asdict(self.workload),
            "stage": self.stage, "metric": self.metric, "status": self.status,
            "expected_vs_actual": {
                "expected": _json_value(self.expected), "actual": _json_value(self.actual),
                "delta_pct": delta,
                "signed_delta": f"{delta:+.6g}%" if isinstance(delta, float) else delta,
            },
            "suspected_culprit": self.suspected_culprit, "details": self.details,
        }

    def __str__(self) -> str:
        return "PerfDiagnosis " + json.dumps(self.record(), sort_keys=True, default=str)


@dataclass(slots=True)
class PerformanceCase:
    level: str
    subsystem: str
    workload: Workload = QWEN_DENSE
    current_stage: str = "setup"
    records: list[dict] = field(default_factory=list)

    def scenario(self, workload: Workload, subsystem: str | None = None) -> None:
        self.workload = workload
        if subsystem is not None:
            self.subsystem = subsystem

    def _record(self, metric, expected, actual, culprit, status, details=None) -> PerfDiagnosis:
        result = PerfDiagnosis(self.level, self.subsystem, self.workload, self.current_stage,
                               metric, expected, actual, culprit, status, details)
        self.records.append(result.record())
        return result

    def check(self, metric, expected, actual, *, culprit, relation: Literal[
        "eq", "lt", "le", "gt", "ge", "close"
    ] = "eq", rel=1e-9, abs_tol=0.0, details=None) -> None:
        match relation:
            case "eq":
                passed = expected == actual
            case "lt":
                passed = actual < expected
            case "le":
                passed = actual <= expected
            case "gt":
                passed = actual > expected
            case "ge":
                passed = actual >= expected
            case "close":
                passed = math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol)
        result = self._record(metric, expected, actual, culprit,
                              "passed" if passed else "failed", details)
        assert passed, str(result)

    def observe(self, metric, actual, *, culprit, details=None) -> None:
        self._record(metric, None, actual, culprit, "observed", details)

    @contextmanager
    def stage(self, name: str, *, budget_ms: float | None = None) -> Iterator[None]:
        self.current_stage = name
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = (perf_counter() - start) * 1000
            self.observe("stage_ms", elapsed, culprit=name)
        if budget_ms is not None:
            self.check("stage_budget_ms", budget_ms, elapsed, culprit=name, relation="lt")


_CASE = pytest.StashKey[PerformanceCase]()


def pytest_addoption(parser):
    group = parser.getgroup("perf-regression")
    group.addoption("--perf-events", type=Path, help="Write structured per-test performance events.")
    group.addoption("--strict-cli-budget", action="store_true", default=True,
                    help="Enforce the 150 ms CLI gates (always enabled).")


def _level(item) -> str:
    return item.path.stem.split("_")[1].upper()


def _publish(config, event) -> None:
    path = config.getoption("perf_events")
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, default=str, allow_nan=False) + "\n")


def pytest_collection_finish(session):
    path = session.config.getoption("perf_events")
    if path is not None:
        path.write_text("", encoding="utf-8")
        _publish(session.config, {"phase": "collection", "levels": {
            level: [item.nodeid for item in session.items if item.path.parent == PERF_ROOT and _level(item) == level]
            for level in LEVELS
        }})


@pytest.fixture(autouse=True)
def perf(request) -> PerformanceCase:
    level = _level(request.node)
    case = PerformanceCase(level, SUBSYSTEMS[level])
    request.node.stash[_CASE] = case
    return case


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if item.path.parent != PERF_ROOT:
        return report
    level = _level(item)
    case = item.stash.get(_CASE, None)
    if case is None:
        case = PerformanceCase(level, SUBSYSTEMS[level], current_stage=report.when)
    if report.failed and not any(record["status"] == "failed" for record in case.records):
        exception = call.excinfo.value
        diagnosis = case._record("execution", "completed", type(exception).__name__,
                                 case.current_stage, "failed", str(exception))
        report.sections.append(("Performance diagnosis", str(diagnosis)))
    _publish(item.config, {"nodeid": report.nodeid, "level": level, "phase": report.when,
                           "status": report.outcome, "duration_ms": report.duration * 1000,
                           "diagnostics": list(case.records)})
    case.records.clear()
    return report
