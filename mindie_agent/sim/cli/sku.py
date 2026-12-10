# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-SKU comparison and runtime-readiness CLI surface.

[Role] Register and dispatch the ``compare-skus``, ``doctor`` and
  ``remote-guide`` commands on the shared argument parser.
[Invariants] Comparison evaluates every SKU under one model/deployment config;
  the readiness probe never starts simulation or a device context.  Defaults are
  named here so the main CLI stays a thin command router.
[Timeouts & Locks] Argument construction is inert; dispatch delegates all
  bounded work to :mod:`mindie_agent.sim.sku_comparison` or
  :mod:`mindie_agent.sim.runtime_advisor`.
[Side-Effect Policy] Writes only the explicitly requested ``--output`` path via
  the caller's emitter; no other filesystem or device effects.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import isfinite
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TypeVar

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import ExitCode
from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .options import add_admission_mode

if TYPE_CHECKING:
    from .options import _RuntimeAdvisorJobs

#: Default latency budget of a multi-SKU comparison (ms).
DEFAULT_COMPARE_SLA_MS = 50.0
_COMPARE_BUDGET_ENV = "MINDIE_SIM_BUDGET_S"

_ParserT = TypeVar("_ParserT", bound=argparse.ArgumentParser)

#: Commands owned by this module.
SKU_COMMANDS = frozenset({"compare-skus", "doctor", "remote-guide"})


def _positive_budget(raw: str) -> float:
    try:
        seconds = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("budget must be a positive finite number of seconds") from exc
    if not isfinite(seconds) or seconds <= 0.0:
        raise argparse.ArgumentTypeError("budget must be a positive finite number of seconds")
    return seconds


def add_sku_commands(subparsers: argparse._SubParsersAction[_ParserT]) -> None:
    """Register ``compare-skus`` and the two readiness-probe aliases."""
    compare = subparsers.add_parser(
        "compare-skus",
        help="compare two or more hardware SKUs under one model/deployment config")
    add_admission_mode(compare)
    compare.add_argument("--model", required=True)
    compare.add_argument("--skus", nargs="+", required=True,
                         help="SKU names (a3, a5, ...) or custom hardware JSON paths")
    for flag in ("--tp", "--dp", "--ep", "--pp", "--pcp", "--num-devices",
                 "--layers"):
        compare.add_argument(flag, type=int, default=None)
    compare.add_argument("--sla-ms", type=float,
                         default=DEFAULT_COMPARE_SLA_MS)
    compare.add_argument("--no-sla", dest="run_sla", action="store_false",
                         help="skip the SLA search and compare efficiency only")
    compare.add_argument("--max-batch", type=int, default=None)
    compare.add_argument("--output-budget", type=int, default=None,
                         help="number of output tokens to budget for each sequence")
    compare.add_argument("--sensitivity", choices=("baseline", "full"),
                         default="baseline")
    compare.add_argument("--scope", choices=("body", "model"), default="body")
    compare.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    compare.add_argument("--context", type=int, default=None)
    compare.add_argument("--query-tokens", type=int, default=None)
    compare.add_argument("--quant", default=None,
                         help="explicit quantization override for every SKU")
    compare.add_argument("--jobs", default="auto")
    compare.add_argument("--budget-s", type=_positive_budget,
                         help="wall-clock budget in seconds")
    compare.add_argument("--allow-slow-local", action="store_true",
                         help="acknowledge a slow or memory-constrained local run")
    compare.add_argument("--quiet", action="store_true", help="disable progress heartbeats and advisory")
    compare.add_argument("--no-advisory", dest="emit_advisory",
                         action="store_false")
    compare.add_argument("--output", "-o")
    doctor = subparsers.add_parser(
        "doctor", help="probe CPU/RAM/C11 readiness and print agent offload guidance")
    guide = subparsers.add_parser(
        "remote-guide", help="alias of `doctor` for agent offload")
    for parser in (doctor, guide):
        parser.add_argument(
            "--no-compile", dest="compile_accel", action="store_false",
            help="Skip compiling the C11 simulator accelerator and report current readiness only",
        )
        parser.add_argument("--output", "-o", help="Write the readiness report JSON to this path")


class _SlaDefaults(Protocol):
    DEFAULT_MAX_SEQUENCES: int
    DEFAULT_OUTPUT_BUDGET: int


class _SkuArguments(Protocol):
    """Fields supplied by the comparison and readiness parsers."""

    command: str
    admission_mode: SimulationAdmissionMode
    skus: list[str]
    budget_s: float | None
    max_batch: int | None
    output_budget: int | None
    sla_ms: float
    run_sla: bool
    sensitivity: str
    jobs: str
    allow_slow_local: bool
    quiet: bool
    model: str
    scope: str
    phase: str
    context: int | None
    query_tokens: int | None
    quant: str | None
    emit_advisory: bool
    compile_accel: bool
    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    pcp: int | None
    num_devices: int | None
    layers: int | None


def run_sku_command(args: argparse.Namespace) -> dict[str, PlainJsonValue]:
    """Execute one command owned by this module."""
    options: _SkuArguments = args
    if options.command == "compare-skus":
        from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
        from mindie_agent.sim import runtime_advisor
        from mindie_agent.sim.prediction.network import sla
        from mindie_agent.sim.sku_comparison import (
            MIN_SKU_COUNT,
            compare_skus,
            comparison_candidate_count,
        )

        if len(options.skus) < MIN_SKU_COUNT:
            raise ValueError("compare_skus requires at least two SKUs")
        env_budget = os.environ.get(_COMPARE_BUDGET_ENV)
        try:
            fallback_budget = _positive_budget(env_budget) if env_budget is not None else None
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"{_COMPARE_BUDGET_ENV} {exc}") from exc
        explicit_budget = options.budget_s if options.budget_s is not None else fallback_budget
        sla_module: ModuleType = sla
        defaults: _SlaDefaults = sla_module
        max_batch = defaults.DEFAULT_MAX_SEQUENCES if options.max_batch is None else options.max_batch
        output_budget = defaults.DEFAULT_OUTPUT_BUDGET if options.output_budget is None else options.output_budget
        sla_ms = options.sla_ms if options.run_sla else None
        work_units = comparison_candidate_count(len(options.skus), sla_ms, options.sensitivity)
        c11_active = runtime_advisor.probe_preflight_c11()
        advisor_module: ModuleType = runtime_advisor
        job_advisor: _RuntimeAdvisorJobs = advisor_module
        workers = job_advisor.resolve_jobs(options.jobs, task_count=work_units, c11_active=c11_active)
        admission = runtime_advisor.evaluate_preflight_admission(
            options.command, candidate_count=work_units, safe_workers=workers, c11_active=c11_active,
            allow_slow_local=options.allow_slow_local, budget_s=explicit_budget,
        )
        if not admission.ok:
            receipt: dict[str, PlainJsonValue] = admission.to_dict()
            print(json.dumps(receipt, allow_nan=False))
            print(
                f"Local compute insufficient for {admission.command} "
                f"({admission.estimated_local_eta_s:g}s estimated). Use --target auto to offload.",
                file=sys.stderr,
            )
            raise SystemExit(ExitCode.DOMAIN_GATE_3)
        if workers > 1 and sys.platform.startswith("linux"):
            from multiprocessing import set_forkserver_preload

            set_forkserver_preload(["__main__", compare_skus.__module__])
        with SimHeartbeatEmitter(
            options.command, total=work_units, active_workers=0, c11_active=c11_active, quiet=options.quiet,
        ) as progress:
            comparison: dict[str, PlainJsonValue] = compare_skus(
                options.model, options.skus, admission_mode=options.admission_mode, sla_ms=sla_ms, max_batch=max_batch,
                output_budget=output_budget,
                sensitivity=options.sensitivity, scope=options.scope, phase=options.phase,
                context=options.context, query_tokens_per_sequence=options.query_tokens,
                quant=options.quant, jobs=workers, budget_s=explicit_budget, c11_active=c11_active,
                progress_cb=progress.update, emit_advisory=bool(options.emit_advisory and not options.quiet),
                tp=options.tp if "tp" in args else None,
                dp=options.dp if "dp" in args else None,
                ep=options.ep if "ep" in args else None,
                pp=options.pp if "pp" in args else None,
                pcp=options.pcp if "pcp" in args else None,
                num_devices=options.num_devices if "num_devices" in args else None,
                layers=options.layers if "layers" in args else None,
            )
            if comparison.get("budget_exceeded"):
                progress.fail("partial_budget_exceeded")
            return comparison
    if options.command in {"doctor", "remote-guide"}:
        from mindie_agent.sim.runtime_advisor import doctor_report
        report: dict[str, PlainJsonValue] = doctor_report(compile_accel=bool(options.compile_accel))
        report["command"] = options.command
        return report
    raise ValueError(f"not_a_sku_command:{options.command}")
