# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical CLI argument registration and explicit case overrides.

[Role]
  Register runtime/parallel/prefix/reuse/hardware-derivation flags once and
  apply explicit values to an existing Case without overwriting declarations
  that the user omitted.

[Invariants]
  * argparse defaults are ``None`` for case-reading commands, so an omitted
    flag cannot reset a case declaration.
  * Scalar hardware flags and a JSON derivation declaration must agree when
    both specify the same field; ``--memory-gib`` is exactly ``2**30`` bytes.
  * No flag registers a second conflicting skew redundant-expert option.

[Timeouts & Locks]
  Pure argparse/JSON metadata work; bounded local file read only for the
  declared derivation document.

[Side-Effect Policy]
  Mutates only the supplied parser and returns replacement Cases.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from threading import current_thread, main_thread
from time import monotonic
from types import ModuleType
from typing import TYPE_CHECKING, Never, Protocol, TypedDict, TypeVar, Unpack

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.json_wire import PlainJsonValue

if TYPE_CHECKING:
    from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.parallel import ParallelSpec

GIB_BYTES = 2 ** 30
CLI_ONE = 1
CLI_ZERO = 0
SINGLE_RECORD = 1
DEFAULT_SKU = "derived-sku"
FEATURE_KEYS = (
    "redundant_experts_per_rank",
    "collective_startup_mode", "matrix_compute_policy", "recover_ssm",
    "prefix_cache_mode", "prefix_read_mode", "prefix_cache_key",
    "homogeneous_graph_reuse",
)
HARDWARE_KEYS = (
    "aic_count", "aiv_count", "memory_bytes", "hbm_peak_bytes_per_s",
    "hbm_efficiency", "mte2_ceiling_bytes_per_s", "mte2_efficiency",
)
CASE_COMMANDS = frozenset({"sweep", "sla", "efficiency"})
STEP_PHASES = ("prefill", "decode", "denoise_step")
SIM_BUDGET_ENV = "MINDIE_SIM_BUDGET_S"
_DEFAULT_BUDGETS = {
    "solve": (900.0, 180.0),
    "sweep": (1800.0, 300.0),
    "sla": (900.0, 180.0),
    "matrix": (1800.0, 300.0),
    "export": (300.0, 120.0),
}


class CliSyntaxError(ValueError):
    """Syntax failure before dispatch or input loading."""


class CliUsageError(RuntimeError):
    """Invalid arguments or input documents at the CLI boundary."""


class _HelpFormatterFactory(Protocol):
    def __call__(self, *, prog: str) -> argparse.HelpFormatter: ...


if sys.version_info >= (3, 14):
    class _ArgumentParserOptions(TypedDict, total=False):
        exit_on_error: bool
        suggest_on_error: bool
        color: bool
else:
    class _ArgumentParserOptions(TypedDict, total=False):
        exit_on_error: bool


class SimArgumentParser(argparse.ArgumentParser):
    def __init__(
        self,
        prog: str | None = None,
        usage: str | None = None,
        description: str | None = None,
        epilog: str | None = None,
        parents: Iterable[argparse.ArgumentParser] = (),
        formatter_class: _HelpFormatterFactory = argparse.HelpFormatter,
        prefix_chars: str = "-",
        fromfile_prefix_chars: str | None = None,
        argument_default: object = None,
        conflict_handler: str = "error",
        add_help: bool = True,
        **kwargs: Unpack[_ArgumentParserOptions],
    ) -> None:
        super().__init__(
            prog=prog, usage=usage, description=description, epilog=epilog,
            parents=parents, formatter_class=formatter_class, prefix_chars=prefix_chars,
            fromfile_prefix_chars=fromfile_prefix_chars, argument_default=argument_default,
            conflict_handler=conflict_handler, add_help=add_help, allow_abbrev=False, **kwargs,
        )

    def error(self, message: str) -> Never:
        from mindie_agent.core.cli_kit import sanitize_argument_error

        raise CliSyntaxError(sanitize_argument_error(message))


MTP_ACCEPT_HELP = "mean committed tokens per verification step, including the base token (finite in [1, K+1]; 1 when K=0)"


def parse_mtp_accept(raw: str) -> float:
    value = float(raw)
    if not isfinite(value) or value < 1:
        raise argparse.ArgumentTypeError(MTP_ACCEPT_HELP)
    return value


def validate_mtp_arguments(args: argparse.Namespace) -> None:
    from mindie_agent.sim.schema.case import validate_speculative_acceptance

    command: str = args.command
    if command in {"report", "export"}:
        spec_tokens: int | None = args.spec_tokens
        accept_len: float | None = args.accept_len
        proposals, accepted = spec_tokens, accept_len
    elif command in {"compose", "feature-tracks", "matrix", "solve"}:
        mtp_tokens: int | None = args.mtp_tokens
        mtp_accept: float | None = args.mtp_accept
        proposals, accepted = mtp_tokens, mtp_accept
    else:
        return
    if proposals is not None and accepted is not None:
        validate_speculative_acceptance(proposals, accepted)


def positive_budget(raw: str) -> float:
    """Parse a wall-clock budget at the CLI boundary."""
    try:
        budget = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("budget must be positive and finite") from exc
    if not isfinite(budget) or budget <= 0:
        raise argparse.ArgumentTypeError("budget must be positive and finite")
    return budget


def add_stdout_only_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stdout-only", action="store_true", help="emit an inline JSON result without writing artifacts")


def add_admission_mode(parser: argparse.ArgumentParser, *, default: SimulationAdmissionMode | None = SimulationAdmissionMode.CERTIFIED_SHIPPING) -> None:
    parser.add_argument(
        "--admission-mode", type=SimulationAdmissionMode, choices=(SimulationAdmissionMode.CERTIFIED_SHIPPING, SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE),
        default=default,
        help="require sealed shipping evidence or explicitly request an uncertified structural probe",
    )

def add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    add_stdout_only_argument(parser)
    parser.add_argument("--budget-s", type=positive_budget, help=f"wall-clock budget in seconds ({SIM_BUDGET_ENV})")
    parser.add_argument("--allow-slow-local", action="store_true", help="allow local execution after a slow-host estimate")
    parser.add_argument("--quiet", action="store_true", help="disable progress heartbeats")


def explicit_budget(args: argparse.Namespace) -> float | None:
    env = os.environ.get(SIM_BUDGET_ENV)
    try:
        fallback = positive_budget(env) if env is not None else None
    except argparse.ArgumentTypeError as exc:
        from mindie_agent.sim.schema.common import ModelingError

        raise ModelingError(f"{SIM_BUDGET_ENV} {exc}") from None
    budget: float | None = args.budget_s
    return budget if budget is not None else fallback


@contextmanager
def temporary_environment(**overrides: str | None) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in overrides}
    for key, value in overrides.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def execution_environment(*, stdout_only: bool, quiet: bool) -> Iterator[None]:
    settings: dict[str, str | None] = {}
    previous_bytecode = sys.dont_write_bytecode
    if stdout_only:
        settings.update(MINDIE_SIM_ACCEL_READ_ONLY="1", MINDIE_DFX_DIR="", PYTHONDONTWRITEBYTECODE="1")
        sys.dont_write_bytecode = True
    if quiet:
        settings["MINDIE_DFX_HEARTBEAT"] = "0"
    previous_term = signal.getsignal(signal.SIGTERM)
    handle_term = current_thread() is main_thread() and previous_term == signal.SIG_DFL
    if handle_term:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with temporary_environment(**settings):
            yield
    finally:
        if handle_term:
            signal.signal(signal.SIGTERM, previous_term)
        sys.dont_write_bytecode = previous_bytecode


class _OutputPaths(Protocol):
    """File destinations that vary by command."""

    output: str | Path | None
    xlsx: str | Path | None
    trace: str | Path | None
    xlsx_output: str | Path | None
    trace_output: str | Path | None
    html_output: str | Path | None
    export_output: str | Path | None
    output_jsonl: str | Path | None
    checkpoint_jsonl: str | Path | None
    export_structure: str | Path | None


def disable_output_paths(args: argparse.Namespace) -> None:
    if "output" in args:
        args.output = None
    if "xlsx" in args:
        args.xlsx = None
    if "trace" in args:
        args.trace = None
    if "xlsx_output" in args:
        args.xlsx_output = None
    if "trace_output" in args:
        args.trace_output = None
    if "html_output" in args:
        args.html_output = None
    if "export_output" in args:
        args.export_output = None
    if "output_jsonl" in args:
        args.output_jsonl = None
    if "checkpoint_jsonl" in args:
        args.checkpoint_jsonl = None
    if "export_structure" in args:
        args.export_structure = None
    if "out_dir" in args:
        args.out_dir = None
    if "emit_bench_plan" in args:
        args.emit_bench_plan = None


def validate_output_paths(args: argparse.Namespace) -> None:
    from mindie_agent.core.cli_kit import guard_cli_deliverable_path

    paths: _OutputPaths = args
    if "output" in args and paths.output:
        guard_cli_deliverable_path(paths.output)
    if "xlsx" in args and paths.xlsx:
        guard_cli_deliverable_path(paths.xlsx)
    if "trace" in args and paths.trace:
        guard_cli_deliverable_path(paths.trace)
    if "xlsx_output" in args and paths.xlsx_output:
        guard_cli_deliverable_path(paths.xlsx_output)
    if "trace_output" in args and paths.trace_output:
        guard_cli_deliverable_path(paths.trace_output)
    if "html_output" in args and paths.html_output:
        guard_cli_deliverable_path(paths.html_output)
    if "export_output" in args and paths.export_output:
        guard_cli_deliverable_path(paths.export_output)
    if "output_jsonl" in args and paths.output_jsonl:
        guard_cli_deliverable_path(paths.output_jsonl)
    if "checkpoint_jsonl" in args and paths.checkpoint_jsonl:
        guard_cli_deliverable_path(paths.checkpoint_jsonl)
    if "export_structure" in args and paths.export_structure:
        guard_cli_deliverable_path(paths.export_structure)


class SimulationStop(Exception):
    """An admission or budget receipt that stops CLI execution."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        super().__init__(payload["status"])


@dataclass(frozen=True, slots=True)
class SimulationRun:
    started: float
    deadline: float
    budget_s: float
    candidate_count: int
    workers: int
    c11_active: bool
    heartbeat: SimHeartbeatEmitter

    def partial(self, completed: int, best: object = None) -> dict[str, object]:
        return {
            "status": "partial_budget_exceeded",
            "domain_outcome": "partial",
            "error_code": "SIM_BUDGET_EXHAUSTED",
            "coverage_receipt": {
                "status": "partial_budget_exceeded",
                "budget_exceeded": True,
                "completed_candidates": completed,
                "total_candidates": max(completed, self.candidate_count),
                "budget_s": self.budget_s,
                "elapsed_s": monotonic() - self.started,
                "c11_active": self.c11_active,
                "best_feasible_so_far": best,
                "remediation": "Increase --budget-s or narrow the candidate search.",
            },
        }


class _RuntimeAdvisorJobs(Protocol):
    SMALL_RAM_HOST_GIB: float

    def resolve_jobs(
        self, requested: int | str | None, *, task_count: int, c11_active: bool,
    ) -> int: ...


class _ExecutionArguments(Protocol):
    command: str
    jobs: int | str | None
    allow_slow_local: bool
    placement_target: str | None
    quiet: bool


@contextmanager
def simulation_run(
    args: argparse.Namespace, candidate_count: int, *, heartbeat: bool = True, serial: bool = False,
) -> Iterator[SimulationRun]:
    from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
    from mindie_agent.sim import runtime_advisor

    budget = explicit_budget(args)
    c11 = runtime_advisor.probe_preflight_c11()
    options: _ExecutionArguments = args
    jobs = CLI_ONE if serial or "jobs" not in args else options.jobs
    advisor_module: ModuleType = runtime_advisor
    job_advisor: _RuntimeAdvisorJobs = advisor_module
    workers = job_advisor.resolve_jobs(jobs, task_count=candidate_count, c11_active=c11)
    admission = runtime_advisor.evaluate_preflight_admission(
        options.command, candidate_count=candidate_count, safe_workers=workers,
        c11_active=c11, allow_slow_local=options.allow_slow_local, budget_s=budget,
        target=options.placement_target if "placement_target" in args else None,
    )
    if not admission.ok:
        receipt: dict[str, object] = admission.to_dict()
        raise SimulationStop(receipt)

    from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO

    native_budget, fallback_budget = _DEFAULT_BUDGETS[options.command]
    if budget is None:
        native_host = c11 and admission.pressure_level == "ok" and admission.total_ram_gib > job_advisor.SMALL_RAM_HOST_GIB
        budget = native_budget if native_host else fallback_budget
    started = monotonic()
    active = ACTIVE_DEADLINE_MONO
    previous = active.get()
    deadline = min(started + budget, previous.value) if previous.present else started + budget
    emitter = SimHeartbeatEmitter(
        options.command, total=candidate_count, active_workers=workers, c11_active=c11,
        quiet=options.quiet or not heartbeat,
    )
    run = SimulationRun(started, deadline, budget, candidate_count, workers, c11, emitter)
    token = active.set(Slot.of(deadline))
    try:
        with emitter:
            yield run
    except TimeoutError:
        if monotonic() < deadline:
            raise
        raise SimulationStop(run.partial(0)) from None
    finally:
        active.reset(token)


def add_runtime_arguments(parser: argparse.ArgumentParser, *, command: str) -> None:
    """Register the canonical Issue #34 flags on one command parser."""
    if command != "skew":
        parser.add_argument("--redundant-experts-per-rank", type=int, default=None)
    parser.add_argument("--collective-startup-mode", default=None,
                        choices=("concurrent", "direct", "legacy", "log2", "ring", "topology"))
    parser.add_argument("--matrix-compute-policy", default=None,
                        choices=("auto", "declared"))
    parser.add_argument("--recover-ssm", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--prefix-cache-mode", default=None,
                        choices=("private", "shared"))
    parser.add_argument("--prefix-read-mode", default=None,
                        choices=("auto", "batch_shared", "per_sequence"))
    parser.add_argument("--prefix-cache-key", default=None)
    parser.add_argument("--homogeneous-graph-reuse", default=None,
                        choices=("auto", "off", "require"))
    if command in {"compose", "sweep"}:
        _add_hardware_arguments(parser)


def _add_hardware_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--aic-count", type=int, default=None)
    parser.add_argument("--aiv-count", type=int, default=None)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument("--memory-bytes", type=int, default=None)
    memory.add_argument("--memory-gib", type=float, default=None)
    parser.add_argument("--hbm-peak-bytes-per-s", type=float, default=None)
    parser.add_argument("--hbm-efficiency", default=None)
    parser.add_argument("--mte2-ceiling-bytes-per-s", type=float, default=None)
    parser.add_argument("--mte2-efficiency", default=None)
    parser.add_argument("--hardware-derivation", default=None,
                        help="JSON file with one derivation declaration")


def _curve(value: object, name: str) -> float | dict[str, PlainJsonValue] | None:
    from mindie_agent.sim.schema.common import ModelingError

    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        parsed: PlainJsonValue = json.loads(str(value))
    except (TypeError, ValueError) as exc:
        raise ModelingError(f"{name}_invalid:{value}") from exc
    match parsed:
        case bool():
            pass
        case int() | float():
            return float(parsed)
        case dict():
            return parsed
    raise ModelingError(f"{name}_invalid:{value}")


def load_hardware_derivation(path: str | Path) -> dict[str, PlainJsonValue]:
    """Read one declared derivation mapping from an explicit JSON file."""
    from mindie_agent.sim.schema.common import ModelingError

    document: PlainJsonValue = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ModelingError("hardware_derivation_document_invalid")
    for key in ("derivations", "skus", "records"):
        records = document.get(key)
        if isinstance(records, dict) and len(records) == SINGLE_RECORD:
            document = next(iter(records.values()))
            break
        if isinstance(records, list) and len(records) == SINGLE_RECORD:
            document = records[0]
            break
    if not isinstance(document, dict):
        raise ModelingError("hardware_derivation_document_invalid")
    return dict(document)


_DerivationRecord = Mapping[str, PlainJsonValue] | Iterable[tuple[str, PlainJsonValue]]
_DerivationRecords = dict[str, _DerivationRecord] | list[PlainJsonValue] | None


class _DerivationDocument(TypedDict, total=False):
    derivations: _DerivationRecords
    skus: _DerivationRecords


def load_hardware_derivations(path: str | Path) -> list[dict[str, object]]:
    """Read a named derivation list for a sweep product."""
    from mindie_agent.sim.schema.common import ModelingError

    document: _DerivationDocument | list[PlainJsonValue] | str | float | None = json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )
    if isinstance(document, dict):
        records = document.get("derivations", document.get("skus"))
        if isinstance(records, dict):
            return [dict(record) for record in records.values()]
        if records is None:
            return [dict(document)]
        document = records
    if not isinstance(document, list) or not document:
        raise ModelingError("hardware_derivations_document_invalid")
    return [dict(record) for record in document if isinstance(record, dict)]


class _CaseArguments(Protocol):
    """Values shared by the compose and case-override parsers."""

    aic_count: int | None
    aiv_count: int | None
    async_scheduling: bool | None
    block_size: int | None
    collective_startup_mode: str | None
    concurrency: int | None
    dcp: int | None
    deployment: str | None
    disable_opt: Sequence[str] | None
    dp: int | None
    enable_opt: Sequence[str] | None
    enable_shared_expert_dp: bool | None
    engram_cpu_offload: bool | None
    ep: int | None
    experts: int | None
    feature_track: str | None
    graph_mode: str | None
    hardware_derivation: str | Path | None
    hbm_efficiency: str | float | None
    hbm_peak_bytes_per_s: float | None
    homogeneous_graph_reuse: str | None
    indexer_kv_dtype: str | None
    kv_cache_dtype: str | None
    layers: int | None
    matrix_compute_policy: str | None
    max_model_len: int | None
    max_num_batched_tokens: int | None
    max_num_seqs: int | None
    memory_bytes: int | None
    memory_gib: str | float | None
    mte2_ceiling_bytes_per_s: float | None
    mte2_efficiency: str | float | None
    mtp_accept: float | None
    mtp_tokens: int | None
    multistream_overlap_shared_expert: bool | None
    num_devices: int | None
    output_tokens: int | None
    parallel: str | None
    pcp: int | None
    pp: int | None
    prefix_cache_key: str | None
    prefix_cache_mode: str | None
    prefix_read_mode: str | None
    prefix_tokens: int | None
    prompt_tokens: int | None
    quant: str | None
    ranks_per_node: int | None
    raw_eager: bool | None
    recover_ssm: bool | None
    redundant_experts_per_rank: int | None
    role: str | None
    sp: bool | None
    spec_method: str | None
    stack: str | None
    stack_manifest: str | None
    structure_only: bool | None
    top_k: int | None
    topology_preset: str | None
    tp: int | None
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    va_recommended: bool | None


def compose_case_kwargs(namespace: argparse.Namespace) -> dict[str, object]:
    """Build the complete compose_case keyword set from CLI arguments.

    Preserves ``None`` for omitted parallel, scenario, and Domain-2 flags so
    ``compose_case`` enforces Domain-1 fail-fast, Domain-2 optimal defaults,
    and Domain-3 auto-optimal search without CLI-layer constant guessing.
    """
    fields: _CaseArguments = namespace
    prefix_tokens = fields.prefix_tokens if "prefix_tokens" in namespace else None
    async_scheduling = fields.async_scheduling if "async_scheduling" in namespace else None
    redundant_experts = fields.redundant_experts_per_rank if "redundant_experts_per_rank" in namespace else None

    return {
        "tp": fields.tp if "tp" in namespace else None,
        "dp": fields.dp if "dp" in namespace else None,
        "ep": fields.ep if "ep" in namespace else None,
        "pp": fields.pp if "pp" in namespace else None,
        "pcp": fields.pcp if "pcp" in namespace else None,
        "dcp": fields.dcp if "dcp" in namespace else None,
        "sp": fields.sp if "sp" in namespace else None,
        "num_devices": fields.num_devices if "num_devices" in namespace else None,
        "ranks_per_node": fields.ranks_per_node if "ranks_per_node" in namespace else None,
        "quant": fields.quant if "quant" in namespace else None,
        "layers": fields.layers if "layers" in namespace else None,
        "n_routed_experts": fields.experts if "experts" in namespace else None,
        "num_experts_per_tok": fields.top_k if "top_k" in namespace else None,
        "prompt_tokens": fields.prompt_tokens if "prompt_tokens" in namespace else None,
        "output_tokens": fields.output_tokens if "output_tokens" in namespace else None,
        "concurrency": fields.concurrency if "concurrency" in namespace else None,
        "prefix_tokens": CLI_ZERO if prefix_tokens is None else prefix_tokens,
        "max_num_seqs": fields.max_num_seqs if "max_num_seqs" in namespace else None,
        "max_num_batched_tokens": fields.max_num_batched_tokens if "max_num_batched_tokens" in namespace else None,
        "max_model_len": fields.max_model_len if "max_model_len" in namespace else None,
        "async_scheduling": False if async_scheduling is None else async_scheduling,
        "graph_capture_mode": fields.graph_mode if "graph_mode" in namespace else None,
        "mtp_proposal_tokens": fields.mtp_tokens if "mtp_tokens" in namespace else None,
        "mtp_acceptance_length": fields.mtp_accept if "mtp_accept" in namespace else None,
        "spec_method": fields.spec_method,
        "ttft_slo_ms": fields.ttft_slo_ms if "ttft_slo_ms" in namespace else None,
        "tpot_slo_ms": fields.tpot_slo_ms if "tpot_slo_ms" in namespace else None,
        "va_recommended": fields.va_recommended if "va_recommended" in namespace else None,
        "raw_eager": "raw_eager" in namespace and bool(fields.raw_eager),
        "engram_cpu_offload": fields.engram_cpu_offload if "engram_cpu_offload" in namespace else None,
        "multistream_overlap_shared_expert": fields.multistream_overlap_shared_expert if "multistream_overlap_shared_expert" in namespace else None,
        "enable_shared_expert_dp": fields.enable_shared_expert_dp if "enable_shared_expert_dp" in namespace else None,
        "parallel": fields.parallel if "parallel" in namespace else None,
        "deployment": fields.deployment if "deployment" in namespace else None,
        "role": fields.role if "role" in namespace else None,
        "topology_preset": fields.topology_preset if "topology_preset" in namespace else None,
        "kv_cache_dtype": fields.kv_cache_dtype if "kv_cache_dtype" in namespace else None,
        "indexer_kv_dtype": fields.indexer_kv_dtype if "indexer_kv_dtype" in namespace else None,
        "require_scenario": "structure_only" not in namespace or not bool(fields.structure_only),
        "redundant_experts_per_rank": CLI_ZERO if redundant_experts is None else redundant_experts,
        "collective_startup_mode": fields.collective_startup_mode if "collective_startup_mode" in namespace else None,
        "matrix_compute_policy": (fields.matrix_compute_policy if "matrix_compute_policy" in namespace else None) or "auto",
        "recover_ssm": fields.recover_ssm if "recover_ssm" in namespace else None,
        "prefix_cache_mode": (fields.prefix_cache_mode if "prefix_cache_mode" in namespace else None) or "private",
        "prefix_read_mode": (fields.prefix_read_mode if "prefix_read_mode" in namespace else None) or "auto",
        "homogeneous_graph_reuse": (fields.homogeneous_graph_reuse if "homogeneous_graph_reuse" in namespace else None) or "off",
        "prefix_cache_key": (fields.prefix_cache_key if "prefix_cache_key" in namespace else None) or "",
        "hardware_derivation": _derivation_file(namespace),
        "aic_count": fields.aic_count if "aic_count" in namespace else None,
        "aiv_count": fields.aiv_count if "aiv_count" in namespace else None,
        "memory_bytes": _memory_bytes(namespace),
        "hbm_peak_bytes_per_s": fields.hbm_peak_bytes_per_s if "hbm_peak_bytes_per_s" in namespace else None,
        "hbm_efficiency": fields.hbm_efficiency if "hbm_efficiency" in namespace else None,
        "mte2_ceiling_bytes_per_s": fields.mte2_ceiling_bytes_per_s if "mte2_ceiling_bytes_per_s" in namespace else None,
        "mte2_efficiency": fields.mte2_efficiency if "mte2_efficiency" in namespace else None,
        "block_size": fields.block_size if "block_size" in namespace else None,
        "runtime_stack": ((fields.stack_manifest if "stack_manifest" in namespace else None)
                          or (fields.stack if "stack" in namespace else None)),
        "feature_track": (fields.feature_track if "feature_track" in namespace else None) or "shipping",
        "optimizations": tuple(fields.enable_opt or ()) if "enable_opt" in namespace else (),
        "exclude_optimizations": tuple(fields.disable_opt or ()) if "disable_opt" in namespace else (),
    }


def _memory_bytes(namespace: argparse.Namespace) -> int | None:
    fields: _CaseArguments = namespace
    gib = fields.memory_gib if "memory_gib" in namespace else None
    return int(round(float(gib) * GIB_BYTES)) if gib is not None else fields.memory_bytes


def _derivation_file(namespace: argparse.Namespace) -> dict[str, PlainJsonValue] | None:
    fields: _CaseArguments = namespace
    path = fields.hardware_derivation if "hardware_derivation" in namespace else None
    return load_hardware_derivation(path) if path else None


def case_overrides(namespace: argparse.Namespace) -> dict[str, object]:
    """Return only explicitly supplied feature/hardware values."""
    from mindie_agent.sim.schema.common import ModelingError

    fields: _CaseArguments = namespace
    overrides: dict[str, object] = {}
    for key, value in (
        ("redundant_experts_per_rank", fields.redundant_experts_per_rank if "redundant_experts_per_rank" in namespace else None),
        ("collective_startup_mode", fields.collective_startup_mode if "collective_startup_mode" in namespace else None),
        ("matrix_compute_policy", fields.matrix_compute_policy if "matrix_compute_policy" in namespace else None),
        ("recover_ssm", fields.recover_ssm if "recover_ssm" in namespace else None),
        ("prefix_cache_mode", fields.prefix_cache_mode if "prefix_cache_mode" in namespace else None),
        ("prefix_read_mode", fields.prefix_read_mode if "prefix_read_mode" in namespace else None),
        ("prefix_cache_key", fields.prefix_cache_key if "prefix_cache_key" in namespace else None),
        ("homogeneous_graph_reuse", fields.homogeneous_graph_reuse if "homogeneous_graph_reuse" in namespace else None),
    ):
        if value is not None:
            overrides[key] = value
    memory_bytes = fields.memory_bytes if "memory_bytes" in namespace else None
    memory_gib = fields.memory_gib if "memory_gib" in namespace else None
    if memory_bytes is not None and memory_gib is not None:
        raise ModelingError("hardware_derivation_memory_conflict")
    if memory_gib is not None:
        overrides["memory_bytes"] = int(round(float(memory_gib) * GIB_BYTES))
    elif memory_bytes is not None:
        overrides["memory_bytes"] = int(memory_bytes)
    for key, hardware_value in (
        ("aic_count", fields.aic_count if "aic_count" in namespace else None),
        ("aiv_count", fields.aiv_count if "aiv_count" in namespace else None),
        ("memory_bytes", fields.memory_bytes if "memory_bytes" in namespace else None),
        ("hbm_peak_bytes_per_s", fields.hbm_peak_bytes_per_s if "hbm_peak_bytes_per_s" in namespace else None),
        ("hbm_efficiency", fields.hbm_efficiency if "hbm_efficiency" in namespace else None),
        ("mte2_ceiling_bytes_per_s", fields.mte2_ceiling_bytes_per_s if "mte2_ceiling_bytes_per_s" in namespace else None),
        ("mte2_efficiency", fields.mte2_efficiency if "mte2_efficiency" in namespace else None),
    ):
        if hardware_value is not None:
            overrides[key] = hardware_value
    for key in ("hbm_efficiency", "mte2_efficiency"):
        if key in overrides:
            overrides[key] = _curve(overrides[key], key)
    document = _derivation_file(namespace)
    if document is not None:
        for key, declared_value in document.items():
            if key in overrides and overrides[key] != declared_value:
                raise ModelingError(f"hardware_derivation_conflict:{key}")
            overrides[key] = declared_value
    return overrides


if TYPE_CHECKING:
    _Replaceable = TypeVar("_Replaceable", ParallelSpec, Software)

    class _ReplaceCaseFields(Protocol):
        def __call__(self, value: _Replaceable, /, **changes: object) -> _Replaceable: ...


# The schema constructors and runtime validator check dynamically supplied overrides.
_replace_case_fields: _ReplaceCaseFields = replace


def apply_case_overrides(case: Case, overrides: Mapping[str, object]) -> Case:
    """Apply explicit canonical overrides to one parsed Case."""
    from mindie_agent.sim.schema.json_wire import normalize_json
    from mindie_agent.sim.schema.runtime_features import (
        normalize_prefix_cache_key,
        validate_runtime_features,
    )

    parallel = case.runtime.parallel
    if "redundant_experts_per_rank" in overrides:
        parallel = _replace_case_fields(parallel, cp=Slot.of(parallel.cp), redundant_experts_per_rank=overrides["redundant_experts_per_rank"])
    runtime_values = {
        key: overrides[key] for key in (
            "collective_startup_mode", "matrix_compute_policy", "recover_ssm",
            "prefix_cache_mode", "prefix_read_mode", "homogeneous_graph_reuse")
        if key in overrides
    }
    runtime = _replace_case_fields(case.runtime, parallel=parallel, **runtime_values)
    if "prefix_cache_key" in overrides:
        key = normalize_prefix_cache_key(normalize_json(overrides["prefix_cache_key"]))
        case = replace(case, workload=replace(
            case.workload,
            requests=tuple(replace(request, prefix_cache_key=key)
                           for request in case.workload.requests)))
    validate_runtime_features(runtime)
    from mindie_agent.sim.hardware_derivation import HARDWARE_KEYS, EfficiencyCurve, derived_machine

    hardware_fields = {
        key: value if isinstance(value, EfficiencyCurve) or value is None else normalize_json(value)
        for key, value in overrides.items() if key in HARDWARE_KEYS or key == "sku"
    }
    machine: Hardware = derived_machine(case.machine, hardware_fields)
    return replace(case, runtime=runtime, machine=machine)


def apply_case_mapping_overrides(
    value: Mapping[str, object], overrides: Mapping[str, object],
) -> dict[str, object]:
    """Apply overrides to a raw case mapping while preserving provenance."""
    if not overrides:
        return dict(value)
    from mindie_agent.sim.prediction.structure import parse_case

    return dict(apply_case_overrides(parse_case(value), overrides).to_dict())
