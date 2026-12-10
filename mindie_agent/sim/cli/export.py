# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Evaluate export cases and publish their requested artifacts in one generation."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict, Unpack

from mindie_agent.contracts.ir.types import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.defaults import (
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
)
from mindie_agent.sim.schema.export_format import (
    ArtifactDescriptor,
    ArtifactRole,
    ArtifactSetReceipt,
    TraceFormat,
    plan_artifact_set,
    resolve_dual_output_paths,
)
from mindie_agent.sim.schema.json_codec import json_payload
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    normalize_json_object,
    plain_json_object,
)
from mindie_agent.sim.schema.overrides import Override

from .delegated_schema import _ParserFactory, _PlainRecord, _require_record, run_standalone
from .options import (
    STEP_PHASES,
    CliSyntaxError,
    SimArgumentParser,
    SimulationRun,
    add_admission_mode,
    add_execution_arguments,
    simulation_run,
)

if TYPE_CHECKING:
    from mindie_agent.sim.export.bundle import ExportBundle
    from mindie_agent.sim.schema.step import ReplayOptions, Scope, StepEvaluation, StepRequest

from .report_arguments import (
    REPORT_BOOLEAN_FLAGS,
    REPORT_COMMANDS,
    TOKEN_SHORTHAND_RE,
    add_report_commands,
    parse_token_shorthand,
)

#: Commands owned by this CLI module.
EXPORT_COMMANDS = frozenset({"export", "export-trace", "export-xlsx"}) | REPORT_COMMANDS
#: Boolean flags registered by this module for route-resolution token counting.
EXPORT_BOOLEAN_FLAGS = frozenset({
    "--no-pipe-lanes",
    "--no-counters",
    "--no-overlap",
    "--engram-offload",
    "--no-engram-offload",
    "--stdout-only",
}) | REPORT_BOOLEAN_FLAGS
#: Bounded metadata JSON size ceiling (50 MiB) matching main CLI policy.
MAX_EXPORT_CASE_JSON_BYTES = 50 * 1024 * 1024
#: Standard CLI error exit code.
def _read_bounded_json_object(path: str | Path, label: str) -> JsonObject:
    from mindie_agent.sim.schema.common import ModelingError

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"{label}_file_not_found:{target}")
    if target.stat().st_size > MAX_EXPORT_CASE_JSON_BYTES:
        raise ModelingError(f"{label}_json_exceeds_50_mib_limit")
    data: JsonValue = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ModelingError(f"{label}_json_must_be_object")
    return data


def _parse_nonneg_token_shorthand(raw: str | int) -> int:
    """Parse non-negative token shorthand (allowing ``0`` for cold prefill context)."""
    if isinstance(raw, bool):
        raise argparse.ArgumentTypeError("token_shorthand_invalid_bool")
    text = str(raw).strip().lower().replace("_", "").replace(",", "")
    if text.startswith("-"):
        raise argparse.ArgumentTypeError(f"token_shorthand_must_be_non_negative:{raw}")
    match = TOKEN_SHORTHAND_RE.fullmatch(text)
    if match and float(match[1]) == 0.0:
        return 0
    try:
        return parse_token_shorthand(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class _DestinationArguments(Protocol):
    stdout_only: bool
    export_output: str | Path | None
    xlsx_output: str | Path | None
    html_output: str | Path | None
    trace_output: str | Path | None
    brief_output: str | Path | None
    output: str | Path | None


class _Destination(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: str | Sequence[str] | None, option_string: str | None = None,
    ) -> None:
        destinations: _DestinationArguments = namespace
        if "stdout_only" in namespace and destinations.stdout_only:
            parser.error(f"{option_string} cannot be combined with --stdout-only")
        if values is not None and not isinstance(values, str):
            raise TypeError("expected a single export destination")
        match self.dest:
            case "export_output":
                destinations.export_output = values
            case "xlsx_output":
                destinations.xlsx_output = values
            case "html_output":
                destinations.html_output = values
            case "trace_output":
                destinations.trace_output = values
            case "brief_output":
                destinations.brief_output = values
            case "output":
                destinations.output = values
            case _:
                raise ValueError(f"unknown export destination: {self.dest}")


class _StdoutOnly(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: Sequence[str] | None, option_string: str | None = None,
    ) -> None:
        destinations: _DestinationArguments = namespace
        if (
            ("export_output" in namespace and destinations.export_output is not None)
            or ("xlsx_output" in namespace and destinations.xlsx_output is not None)
            or ("html_output" in namespace and destinations.html_output is not None)
            or ("trace_output" in namespace and destinations.trace_output is not None)
            or ("brief_output" in namespace and destinations.brief_output is not None)
            or ("output" in namespace and destinations.output is not None)
        ):
            parser.error("--stdout-only cannot be combined with an artifact destination")
        destinations.stdout_only = True


def _add_export_output_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--stdout-only", nargs=0, default=False, action=_StdoutOnly,
                     help="emit a bounded JSON summary without writing artifacts")
    cmd.add_argument("--brief", dest="brief_output", action=_Destination,
                     help="destination for the agent brief JSON")
    cmd.add_argument("--receipt", dest="output", action=_Destination,
                     help="destination for the structured export receipt")


def _add_observation_args(cmd: argparse.ArgumentParser, *, comparison: bool = False) -> None:
    cmd.add_argument(
        "--observations", "--observations-before", "--kernel-csv", dest="observations",
        help="msprof kernel CSV or digest-bound capture manifest for the initial case",
    )
    if comparison:
        cmd.add_argument("--observations-after", help="msprof kernel CSV or capture manifest for the comparison case")


def _add_trace_args(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--no-pipe-lanes", dest="include_pipe_lanes", action="store_false")
    cmd.add_argument("--no-counters", dest="include_counters", action="store_false")
    cmd.add_argument("--no-overlap", dest="include_overlap", action="store_false")
    cmd.add_argument("--trace-format", choices=("msprof", "perfetto"), default="msprof",
                     help="bare msprof event array or a Perfetto traceEvents envelope")


def _add_common_export_args(cmd: argparse.ArgumentParser, *, comparison: bool = False) -> None:
    add_admission_mode(cmd)
    cmd.add_argument("case", help="path to MindIE-Sim case JSON file")
    cmd.add_argument(
        "--out", "--output", "-o", dest="export_output", action=_Destination,
        help="destination file path for exported artifact",
    )
    cmd.add_argument("--phase", choices=STEP_PHASES, default="decode")
    cmd.add_argument("--tokens", type=int, default=1)
    cmd.add_argument("--context", type=_parse_nonneg_token_shorthand, default=None)
    cmd.add_argument("--sequences", type=int, default=1)
    cmd.add_argument("--scope", choices=("body", "model"), default="model")
    _add_observation_args(cmd, comparison=comparison)
    _add_export_output_args(cmd)


class _ExportSubparsers(Protocol):
    def add_parser(
        self, name: str, /, *, help: str, conflict_handler: str = ...,
    ) -> argparse.ArgumentParser: ...


def _add_oneshot_export_command(subparsers: _ExportSubparsers) -> None:
    cmd = subparsers.add_parser(
        "export",
        help="one-shot scenario export generating human-native comparison .xlsx and/or msprof trace_view.json",
        conflict_handler="resolve",
    )
    add_admission_mode(cmd)
    cmd.add_argument("--model", required=True, help="catalog model, alias, HF config.json, or model directory")
    cmd.add_argument("--hardware", required=True, help="hardware SKU or alias (e.g. 950dt, a5-pod, a3, a2)")
    cmd.add_argument("--topology-preset", default=None, help="optional topology preset override (e.g. a5_pod, a3_16p)")
    cmd.add_argument("--phase", choices=STEP_PHASES, default=None)
    cmd.add_argument("--dp", type=int, default=1)
    cmd.add_argument("--tp", type=int, default=1)
    cmd.add_argument("--dcp", type=int, default=1)
    cmd.add_argument("--ep", type=int, default=1)
    cmd.add_argument("--pp", type=int, default=1)
    cmd.add_argument("--pcp", type=int, default=1)
    cmd.add_argument(
        "--prompt-tokens", "--context", dest="prompt_tokens",
        type=parse_token_shorthand, default=DEFAULT_SCENARIO_PROMPT_TOKENS,
    )
    cmd.add_argument("--output-tokens", type=parse_token_shorthand, default=DEFAULT_SCENARIO_OUTPUT_TOKENS)
    cmd.add_argument("--concurrency", type=int, default=1)
    cmd.add_argument("--tpot-ms", type=float, default=None)
    cmd.add_argument("--ttft-ms", type=float, default=None)
    cmd.add_argument("--spec-tokens", "--mtp", dest="spec_tokens", type=int, default=0)
    cmd.add_argument("--spec-method", help="speculative method for the initial case")
    cmd.add_argument("--accept-len", type=float, default=1.0)
    cmd.add_argument("--stack", default=None, help="registered runtime stack or path to a manifest")
    cmd.add_argument(
        "--compare-track",
        choices=("eager", "shipping", "proposed", "target"),
        default="shipping",
        help="baseline ('Before') stack track (default: shipping)",
    )
    comparison = cmd.add_mutually_exclusive_group()
    comparison.add_argument(
        "--target-track",
        choices=("eager", "shipping", "proposed", "target"),
        default=None,
        help="optional candidate ('After') stack track (e.g. target)",
    )
    comparison.add_argument("--compare-case", help="case JSON to evaluate independently as the comparison case")
    cmd.add_argument("--html-output", "--html", action=_Destination, help="destination path for the HTML workbench")
    cmd.add_argument("--xlsx", dest="xlsx_output", action=_Destination, help="destination path for comparison .xlsx workbook")
    cmd.add_argument("--lang", choices=("both", "en", "zh"), default="both")
    add_execution_arguments(cmd)
    _add_export_output_args(cmd)
    cmd.add_argument("--trace", dest="trace_output", action=_Destination, help="destination path for trace_view.json")
    cmd.add_argument("--trace-side", choices=("before", "after"), default="after", help="which track to emit into --trace when comparing")
    cmd.add_argument("--weight-quant", default="auto_va", help="weight quant (default: auto_va; or checkpoint/bf16/w4a8/mxfp4)")
    cmd.add_argument("--cache-dtype", default=None)
    cmd.add_argument("--engram-offload", dest="engram_offload", action="store_true", default=None)
    cmd.add_argument("--no-engram-offload", dest="engram_offload", action="store_false")
    cmd.add_argument(
        "--deployment-mode",
        choices=("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"),
        default=None,
        help="explicit deployment mode label for Summary Block 1",
    )
    _add_observation_args(cmd, comparison=True)
    _add_trace_args(cmd)


def add_export_commands(subparsers: _ExportSubparsers) -> None:
    """Register ``report``, ``quickstart``, ``export``, ``export-trace``, and ``export-xlsx``."""
    add_report_commands(subparsers)
    _add_oneshot_export_command(subparsers)

    trace_cmd = subparsers.add_parser(
        "export-trace",
        help="stream 1:1 Ascend msprof trace_view.json opening natively in MindStudio Insight",
    )
    _add_common_export_args(trace_cmd)
    _add_trace_args(trace_cmd)
    trace_cmd.add_argument("--lang", choices=("en", "zh"), default="en")

    xlsx_cmd = subparsers.add_parser(
        "export-xlsx",
        help="export human-native Before-vs-After comparison & Memory/Quant/PP .xlsx workbook",
    )
    _add_common_export_args(xlsx_cmd, comparison=True)
    xlsx_cmd.add_argument("--compare-case", default=None, help="optional candidate ('After') case JSON")
    xlsx_cmd.add_argument("--lang", choices=("both", "en", "zh"), default="both")
    xlsx_cmd.add_argument("--weight-quant", default=None)
    xlsx_cmd.add_argument("--cache-dtype", default=None)
    xlsx_cmd.add_argument("--engram-offload", dest="engram_offload", action="store_true", default=None)
    xlsx_cmd.add_argument("--no-engram-offload", dest="engram_offload", action="store_false")


@dataclass(frozen=True, slots=True)
class _PdExportEvidence:
    prefill: ExportBundle
    decode: ExportBundle
    handoff: _PlainRecord
    prefill_baseline: StepEvaluation | None = None
    decode_baseline: StepEvaluation | None = None


def _evaluate_export_baseline(
    case: Mapping[str, JsonTree], request: StepRequest, *, replay: ReplayOptions,
) -> StepEvaluation:
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.public.reporting import _evaluate_step_via_spine

    evaluated = _evaluate_step_via_spine(
        parse_case(case), request, replay=replay, primitive_table=None, streams=(),
    )
    return evaluated[0]


class _EvaluationOptions(TypedDict, total=False):
    step_eval: StepEvaluation | None
    replay: ReplayOptions
    weight_quant: str | None
    cache_dtype: str | None
    engram_host_offload: bool | None
    apply_target_envelope: bool
    comparison_baseline: StepEvaluation | None


def _evaluate_export_arm(
    case: Mapping[str, JsonTree], request: StepRequest, observation_path: str | None, **options: Unpack[_EvaluationOptions],
) -> ExportBundle:
    from mindie_agent.contracts.digest import canonical_sha256
    from mindie_agent.sim.export.public_view import project_export_surface
    from mindie_agent.sim.public.reporting import build_export_bundle, evaluate_origin
    from mindie_agent.sim.reporting import bind_export_observation, read_export_observation

    capture = read_export_observation(observation_path) if observation_path is not None else None
    origin = evaluate_origin(normalize_json_object(case), request=request, observations_path=capture.path if capture else None, **options)
    bundle = project_export_surface(build_export_bundle(origin))
    checkpoint_digest = ""
    match case:
        case {"runtime": {"metadata": {"single_spine": {"checkpoint_digest": str() as digest}}}}:
            checkpoint_digest = digest
    origin_digest = bundle.origin_receipt_sha256
    if not origin_digest and origin.evaluation.present:
        origin_digest = canonical_sha256(json_payload(origin.evaluation))
    bundle = replace(
        bundle, origin_receipt_sha256=origin_digest,
        model_binding_sha256=canonical_sha256(case["model"]),
        checkpoint_sha256=checkpoint_digest,
    )
    if capture is not None:
        bundle = bind_export_observation(bundle, capture)
    return bundle


_ExportReceipt: TypeAlias = dict[str, JsonTree]


class _ExportArguments(_DestinationArguments, Protocol):
    admission_mode: SimulationAdmissionMode
    command: str
    trace_side: str
    lang: Literal["en", "zh", "both"]
    target_track: str | None
    include_pipe_lanes: bool
    include_counters: bool
    include_overlap: bool
    trace_format: TraceFormat
    observations: str | None
    observations_after: str | None
    compare_case: str | Path | None
    deployment_mode: str | None
    phase: Phase | None
    weight_quant: str | None
    cache_dtype: str | None
    engram_offload: bool | None


class _OneShotArguments(_ExportArguments, Protocol):
    model: str | Path
    hardware: str
    topology_preset: str | None
    dp: int
    tp: int
    dcp: int
    ep: int
    pp: int
    pcp: int
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    ttft_ms: float | None
    tpot_ms: float | None
    spec_tokens: int
    accept_len: float
    spec_method: str | None
    stack: str | Path | None
    compare_track: str


class _CaseArguments(Protocol):
    case: str | Path
    context: int | None
    phase: Phase
    tokens: int
    sequences: int
    scope: Scope


def _publish_exports(
    args: argparse.Namespace, before: ExportBundle, after: ExportBundle | None, plan: ArtifactSetReceipt,
    pd: _PdExportEvidence | None = None,
) -> _ExportReceipt:
    from mindie_agent.contracts.digest import canonical_bytes
    from mindie_agent.core.io import atomic_write_bytes, sha256_file_with_size
    from mindie_agent.sim.export import publish_artifact_set
    from mindie_agent.sim.export.action_plan import build_comparison_plan
    from mindie_agent.sim.export.agent_brief import build_agent_brief, encode_agent_brief
    from mindie_agent.sim.export.html_report import export_html_workbench
    from mindie_agent.sim.export.public_view import (
        project_delivery_comparison,
        project_export_summary,
    )
    from mindie_agent.sim.export.trace_exporter import export_msprof_trace, trace_ledger_artifact
    from mindie_agent.sim.export.xlsx_exporter import (
        export_comparison_xlsx,
        prepare_comparison_xlsx,
    )
    from mindie_agent.sim.reporting import export_observation_identity, prepare_msprof_trace

    options: _ExportArguments = args
    target = after or before
    sides = {"before": before, **({"after": after} if after is not None else {})}
    side_summaries: _PlainRecord = {}
    failures: list[_PlainRecord] = []
    for role, bundle in sides.items():
        side = project_export_summary(bundle)
        identity = _require_record(export_observation_identity(bundle))
        summary = plain_json_object(normalize_json_object({**side, "observation_identity": identity}))
        side_summaries[role] = summary
        if summary["hbm_feasible"] is False:
            failures.append(summary)
    target_summary = project_export_summary(target)
    result: _ExportReceipt = {
        "ok": not failures, "command": options.command, **target_summary, "sides": side_summaries,
    }
    if pd is not None:
        prefill_summary = plain_json_object(normalize_json_object(project_export_summary(pd.prefill)))
        decode_summary = plain_json_object(normalize_json_object(project_export_summary(pd.decode)))
        roles: _PlainRecord = {"prefill": prefill_summary, "decode": decode_summary}
        result["roles"] = roles
        result["handoff_status"] = pd.handoff["status"]
    if failures:
        assert target.delivery is not None
        if target.delivery.hbm_feasible:
            # The side verdicts stay independent. The command reports any requested side that failed.
            result["requested_arms_feasible"] = False
        result.update(
            domain_outcome="infeasible", error_code="SIM_INFEASIBLE_HBM_OOM",
            infeasible_receipt={"reason": "hbm_capacity_oom", "failed_arms": len(failures),
                                "capacity_failures": failures[0]["capacity_failures"]},
        )
    if after is not None:
        comparison: _PlainRecord = project_delivery_comparison(before, after)
        result["comparison"] = comparison
    elif options.command == "export" and options.target_track:
        equivalent: _PlainRecord = {"status": "equivalent_plan", "reason": "identical_requested_track"}
        result["comparison"] = equivalent
    if options.stdout_only:
        result["artifact_availability"] = "not_published_stdout_only"
        return result

    lang: Literal["en", "zh"] = "zh" if options.lang == "zh" else "en"
    destinations = dict(plan.destinations)
    direct_trace = destinations.pop("trace_view") if "trace_output" in args and options.trace_output else None
    workbook_roles: Mapping[str, ArtifactRole] = {"en": "xlsx_en", "zh": "xlsx_zh", "both": "xlsx_compat"}
    workbook_role = workbook_roles[options.lang]
    comparison_plan = (
        build_comparison_plan(before, after, lang=lang)
        if "agent_brief" in destinations or workbook_role in destinations else None
    )
    direct_artifacts: list[ArtifactDescriptor] = []

    def write_trace(path: Path, *, direct: bool = False) -> ArtifactDescriptor | None:
        trace_bundle = before if "trace_side" in args and options.trace_side == "before" else target
        projection = prepare_msprof_trace(
            trace_bundle, include_pipe_lanes=options.include_pipe_lanes, include_counters=options.include_counters,
            include_overlap=options.include_overlap, trace_format=options.trace_format,
        )
        ledger = trace_ledger_artifact(projection, path)
        if direct and ledger is not None:
            plan_artifact_set({**dict(plan.destinations), ledger.role: ledger.path},
                              out_dir=Override(plan.out_dir.entries))
        summary = export_msprof_trace(projection, path)
        result["trace"] = replace(summary, output_path=str(path if direct else destinations["trace_view"])).to_dict()
        if direct:
            digest, size = sha256_file_with_size(path)
            direct_artifacts.append(ArtifactDescriptor(
                "trace_view", "neutral", str(path), path.name, f"sha256:{digest}", "", size, digest,
            ))
            if ledger is not None:
                direct_artifacts.append(ledger)
        return ledger

    def render(staging: Path) -> dict[ArtifactRole, Path]:
        files = {role: staging / path.name for role, path in destinations.items()}
        if "html_workbench" in files:
            export_html_workbench(target, files["html_workbench"], lang=lang,
                                  comparison_before=before if after is not None else None)
            html: _PlainRecord = {"output_path": str(destinations["html_workbench"])}
            result["html"] = html
        if workbook_role in files:
            projection = prepare_comparison_xlsx(before, after_bundle=after, comparison_plan=comparison_plan, lang=options.lang)
            summary = export_comparison_xlsx(projection, files[workbook_role], lang=options.lang)
            result["xlsx"] = replace(summary, output_path=str(destinations[workbook_role])).to_dict()
        if "trace_view" in files:
            ledger = write_trace(files["trace_view"])
            if ledger is not None:
                files[ledger.role] = Path(ledger.path)
        if "agent_brief" in files:
            brief: _PlainRecord = build_agent_brief(before, after, lang=lang, comparison_plan=comparison_plan)
            atomic_write_bytes(files["agent_brief"], encode_agent_brief(brief))
            result["agent_brief_path"] = str(destinations["agent_brief"])
        if direct_trace is not None:
            write_trace(direct_trace, direct=True)
        if pd is not None:
            asset_payloads: dict[ArtifactRole, _PlainRecord] = {
                "prefill_role_json": prefill_summary,
                "decode_role_json": decode_summary,
                "handoff_json": pd.handoff,
            }
            for role, document in asset_payloads.items():
                atomic_write_bytes(files[role], canonical_bytes(json_payload(document)) + b"\n")
        if "report_json" in files:
            atomic_write_bytes(files["report_json"], canonical_bytes(json_payload(result)) + b"\n")
        return files

    if destinations:
        generation_plan = replace(plan, destinations=tuple(destinations.items()))
        receipt = publish_artifact_set(generation_plan, render, lang=lang)
    else:
        assert direct_trace is not None
        write_trace(direct_trace, direct=True)
        receipt = ArtifactSetReceipt()
    if direct_artifacts:
        receipt = replace(receipt, atomicity_scope="per_file_only", artifacts=(*receipt.artifacts, *direct_artifacts))
    artifact_set: _PlainRecord = asdict(receipt)
    result["artifact_set"] = artifact_set
    if receipt.status != "published":
        result.update(domain_outcome="partial", error_code="SIM_EXPORT_PUBLICATION_PARTIAL")
    # This receipt was staged alongside the data. The outer emitter prints the result.
    options.output = None
    return result


def _export_destinations(args: argparse.Namespace) -> ArtifactSetReceipt:
    from mindie_agent.core.cli_kit import guard_cli_deliverable_path

    options: _ExportArguments = args
    workbook_path = (
        options.export_output if options.command == "export-xlsx"
        else options.xlsx_output if "xlsx_output" in args else None
    )
    trace_path = (
        options.export_output if options.command == "export-trace"
        else options.trace_output if "trace_output" in args else None
    )
    destinations = dict(resolve_dual_output_paths(Path(workbook_path), options.lang)) if workbook_path else {}
    requested: tuple[tuple[ArtifactRole, str | Path | None], ...] = (
        ("trace_view", trace_path), ("html_workbench", options.html_output if "html_output" in args else None),
        ("agent_brief", options.brief_output), ("report_json", options.output),
    )
    for role, path in requested:
        if path:
            guard_cli_deliverable_path(path)
            destinations[role] = Path(path)
    if not destinations and not options.stdout_only:
        raise CliSyntaxError("export requires an artifact destination or --stdout-only")
    if options.stdout_only and destinations:
        raise CliSyntaxError("--stdout-only cannot be combined with an artifact destination")
    if destinations and "deployment_mode" in args and options.deployment_mode == "pd_disaggregated":
        anchor = next(iter(destinations.values()))
        destinations.update({
            "prefill_role_json": anchor.with_name(f"{anchor.stem}_prefill_role.json"),
            "decode_role_json": anchor.with_name(f"{anchor.stem}_decode_role.json"),
            "handoff_json": anchor.with_name(f"{anchor.stem}_handoff.json"),
        })
    if len({path.name for path in destinations.values()}) != len(destinations):
        raise CliSyntaxError("artifact filenames must be unique within an export")
    directory = Override.of(next(iter(destinations.values())).parent) if destinations else Override()
    return plan_artifact_set(destinations, out_dir=directory)


def _stdout_resident_weight_failure(
    raw_case: Mapping[str, JsonTree], request: StepRequest, command: str,
) -> _ExportReceipt | None:
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.public.workflow_screen import check_resident_weights

    phase = request.phase
    if phase != "prefill" and phase != "decode":
        return None
    case = parse_case(raw_case)
    memory = check_resident_weights(case, phase)
    if memory is None:
        return None
    return {
        "ok": False, "command": command, "model_name": case.model.name,
        "hardware_sku": case.machine.sku, "domain_outcome": "infeasible",
        "error_code": "SIM_INFEASIBLE_HBM_OOM",
        "artifact_availability": "not_published_stdout_only",
        "infeasible_receipt": {
            "reason": "hbm_capacity_oom", "failed_arms": 1,
            "required_hbm_bytes": memory.weights_bytes, "usable_hbm_bytes": memory.usable_hbm_budget_bytes,
        },
    }


class _ComposeOptions(TypedDict):
    admission_mode: SimulationAdmissionMode
    topology_preset: str | None
    dp: int
    tp: int
    dcp: int
    ep: int
    pp: int
    pcp: int
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    mtp_proposal_tokens: int
    mtp_acceptance_length: float
    spec_method: str | None
    quant: str | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    deployment_mode: str | None
    runtime_stack: str | Path | None
    phase: Phase | None


class _ReplayOptions(TypedDict):
    replay: ReplayOptions
    cache_dtype: str | None
    engram_host_offload: bool | None


def _evaluate_pd_export(
    args: _OneShotArguments, track: str, observation_path: str | None,
    compose_options: _ComposeOptions, evaluation_options: _ReplayOptions,
    *, guard_target: bool = False, baseline: _PdExportEvidence | None = None,
) -> tuple[ExportBundle, _PdExportEvidence]:
    from mindie_agent.sim.export.bundle import compose_export_case, seal_pd_delivery
    from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan

    from .report import _report_execution_track

    execution_track = _report_execution_track(track)
    prefill_options: _ComposeOptions = {
        **compose_options, "deployment_mode": "pd_prefill", "phase": "prefill", "tpot_slo_ms": None,
    }
    decode_options: _ComposeOptions = {
        **compose_options, "deployment_mode": "pd_decode", "phase": "decode", "ttft_slo_ms": None,
    }
    composed_prefill = compose_export_case(
        args.model, args.hardware, feature_track=execution_track, **prefill_options,
    )
    composed_decode = compose_export_case(
        args.model, args.hardware, feature_track=execution_track, **decode_options,
    )
    prefill_case, prefill_request = composed_prefill
    decode_case, decode_request = composed_decode
    prefill_detail = args.phase == "prefill" or (args.phase is None and args.output_tokens == 1)
    prefill_eval = decode_eval = None
    if guard_target:
        replay = evaluation_options["replay"]
        prefill_eval = _evaluate_export_baseline(prefill_case, prefill_request, replay=replay)
        decode_eval = _evaluate_export_baseline(decode_case, decode_request, replay=replay)
    apply_target = track == "target"
    prefill = _evaluate_export_arm(
        prefill_case, prefill_request, observation_path if prefill_detail else None,
        step_eval=prefill_eval, comparison_baseline=baseline.prefill_baseline if baseline else None,
        apply_target_envelope=apply_target, **evaluation_options,
    )
    decode = _evaluate_export_arm(
        decode_case, decode_request, observation_path if not prefill_detail else None,
        step_eval=decode_eval, comparison_baseline=baseline.decode_baseline if baseline else None,
        apply_target_envelope=apply_target, **evaluation_options,
    )
    assert prefill.delivery is not None and decode.delivery is not None
    selected = prefill if prefill_detail else decode
    if prefill.delivery.hbm_feasible and decode.delivery.hbm_feasible:
        plan: _PlainRecord = compute_pd_handoff_plan(
            prefill_case, decode_case, tokens=args.prompt_tokens, strict_connector=True,
        )
        transfer = _require_record(json_payload(plan))
        handoff: _PlainRecord = {"status": "modeled_transfer_plan", **transfer}
    else:
        handoff = {"status": "unavailable", "reason": "hbm_capacity_oom"}
    selected = seal_pd_delivery(selected, prefill, decode)
    return selected, _PdExportEvidence(prefill, decode, handoff, prefill_eval, decode_eval)


def _run_oneshot_export(args: argparse.Namespace, execution: SimulationRun) -> _ExportReceipt:
    from mindie_agent.sim.export import compose_export_case
    from mindie_agent.sim.prediction.runtime.engine import check_active_deadline
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.step import ReplayOptions

    from .report import _project_comparison_floor, _report_execution_track, resolve_auto_va_policy

    project_floor: Callable[[ExportBundle, ExportBundle], ExportBundle] = _project_comparison_floor
    flags: _OneShotArguments = args
    plan = _export_destinations(args)
    dep_mode = flags.deployment_mode
    if dep_mode == "pd_decode" and flags.ttft_ms is not None:
        raise ModelingError(
            "pd_decode_ttft_unavailable: --ttft-ms is unavailable in pd_decode mode (must be omitted/None)"
        )
    policy = resolve_auto_va_policy(
        flags.model,
        flags.hardware,
        context_tokens=int(flags.prompt_tokens),
        weight_quant=flags.weight_quant,
        cache_dtype=flags.cache_dtype,
    )
    eff_quant = policy["compose_quant"]
    eff_cache = policy["kv_cache_dtype"]
    eff_idx = policy["indexer_kv_dtype"]
    replay = ReplayOptions(deadline_mono=EMPTY_SLOT if execution.deadline is None else Slot.of(execution.deadline))
    common_kw: _ComposeOptions = dict(
        admission_mode=flags.admission_mode,
        topology_preset=flags.topology_preset,
        dp=int(flags.dp), tp=int(flags.tp), dcp=int(flags.dcp),
        ep=int(flags.ep), pp=int(flags.pp), pcp=int(flags.pcp),
        prompt_tokens=int(flags.prompt_tokens), output_tokens=int(flags.output_tokens),
        concurrency=int(flags.concurrency),
        tpot_slo_ms=flags.tpot_ms,
        ttft_slo_ms=flags.ttft_ms,
        mtp_proposal_tokens=int(flags.spec_tokens),
        mtp_acceptance_length=float(flags.accept_len),
        spec_method=flags.spec_method,
        quant=eff_quant,
        kv_cache_dtype=eff_cache,
        indexer_kv_dtype=eff_idx,
        deployment_mode=dep_mode,
        runtime_stack=flags.stack,
        phase=flags.phase,
    )
    options: _ReplayOptions = {
        "replay": replay, "cache_dtype": eff_cache, "engram_host_offload": flags.engram_offload,
    }
    guard_target = flags.target_track == "target" and flags.compare_track != "target"
    if dep_mode == "pd_disaggregated":
        before, pd = _evaluate_pd_export(
            flags, flags.compare_track, flags.observations, common_kw, options, guard_target=guard_target,
        )
        execution.heartbeat.update(2, execution.candidate_count, execution.workers)
        after = None
        if flags.target_track and (flags.target_track != flags.compare_track or flags.observations_after):
            after, pd = _evaluate_pd_export(
                flags, flags.target_track, flags.observations_after, common_kw, options, baseline=pd,
            )
            before = project_floor(before, after)
            execution.heartbeat.update(execution.candidate_count, execution.candidate_count, execution.workers)
        check_active_deadline()
        return _publish_exports(args, before, after, plan, pd)
    composed_before = compose_export_case(
        flags.model, flags.hardware, feature_track=_report_execution_track(flags.compare_track), **common_kw,
    )
    raw_before, step_req = composed_before
    if (flags.stdout_only and not (flags.compare_case or flags.target_track or flags.observations)
            and (failure := _stdout_resident_weight_failure(raw_before, step_req, flags.command)) is not None):
        return failure
    before_eval = _evaluate_export_baseline(raw_before, step_req, replay=replay) if guard_target else None
    before = _evaluate_export_arm(
        raw_before, step_req, flags.observations, step_eval=before_eval,
        apply_target_envelope=flags.compare_track == "target", **options,
    )
    execution.heartbeat.update(1, execution.candidate_count, execution.workers)
    after = None
    if flags.compare_case:
        supplied_after = _read_bounded_json_object(flags.compare_case, "compare_case")
        after = _evaluate_export_arm(
            supplied_after, step_req, flags.observations_after, replay=replay, engram_host_offload=flags.engram_offload,
        )
    elif flags.target_track and (flags.target_track != flags.compare_track or flags.observations_after):
        composed_after = compose_export_case(
            flags.model, flags.hardware, feature_track=_report_execution_track(flags.target_track), **common_kw,
        )
        raw_after, after_req = composed_after
        after = _evaluate_export_arm(
            raw_after, after_req, flags.observations_after, apply_target_envelope=flags.target_track == "target",
            comparison_baseline=before_eval, **options,
        )
        before = project_floor(before, after)
    if after is not None:
        execution.heartbeat.update(execution.candidate_count, execution.candidate_count, execution.workers)
    check_active_deadline()
    return _publish_exports(args, before, after, plan)


def run_export_command(args: argparse.Namespace) -> _ExportReceipt:
    """Execute ``report``, ``quickstart``, ``export``, ``export-trace``, or ``export-xlsx``."""
    flags: _ExportArguments = args
    if flags.command in REPORT_COMMANDS:
        from .report import run_quickstart_command, run_report_command

        if flags.command == "report":
            report: _ExportReceipt = run_report_command(args)
            return report
        quickstart: _ExportReceipt = run_quickstart_command(args)
        return quickstart
    plan = _export_destinations(args)
    if "observations_after" in args and flags.observations_after and not (
        flags.compare_case or ("target_track" in args and flags.target_track)
    ):
        raise CliSyntaxError("--observations-after requires --compare-case or --target-track")
    if flags.command == "export":
        pd = flags.deployment_mode == "pd_disaggregated"
        if pd and (flags.compare_case or flags.phase == "denoise_step"):
            raise CliSyntaxError("PD export requires a serving track with Prefill or Decode detail")
        with simulation_run(args, (2 if pd else 1) * (1 + bool(flags.target_track or flags.compare_case))) as execution:
            return _run_oneshot_export(args, execution)

    from mindie_agent.sim.schema.step import StepRequest

    case_args: _CaseArguments = args
    if case_args.context is None:
        raise CliSyntaxError("export requires explicit --context")
    case_data = _read_bounded_json_object(case_args.case, "case")
    request = StepRequest(
        phase=case_args.phase, tokens=case_args.tokens, context=case_args.context,
        sequences=case_args.sequences, scope=case_args.scope, admission_mode=flags.admission_mode,
    )
    options: _EvaluationOptions = {}
    after = None
    if flags.command == "export-xlsx":
        options = {
            "weight_quant": flags.weight_quant, "cache_dtype": flags.cache_dtype,
            "engram_host_offload": flags.engram_offload,
        }
        if flags.compare_case:
            compare_data = _read_bounded_json_object(flags.compare_case, "compare_case")
            after = _evaluate_export_arm(compare_data, request, flags.observations_after, **options)
    before = _evaluate_export_arm(case_data, request, flags.observations, **options)
    return _publish_exports(args, before, after, plan)


def main(argv: Sequence[str] | None = None) -> int:
    'Standalone CLI entrypoint (``python -m mindie_agent.sim.cli.export``).'
    make_parser: _ParserFactory = SimArgumentParser
    root = make_parser(prog="python -m mindie_agent.sim.cli.export")
    add_export_commands(root.add_subparsers(dest="command", required=True))
    return run_standalone(root, sys.argv[1:] if argv is None else argv, run_export_command)


__all__ = [
    "EXPORT_BOOLEAN_FLAGS",
    "EXPORT_COMMANDS",
    "add_export_commands",
    "main",
    "run_export_command",
]

if __name__ == "__main__":
    raise SystemExit(main())
