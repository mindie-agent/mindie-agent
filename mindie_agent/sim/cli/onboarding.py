# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI parsers and dispatchers for ``onboard-sku`` and ``onboard-operator``.

[Role] Register ``onboard-sku`` and ``onboard-operator`` subcommands on the
  shared ``mindie sim`` argument parser and provide standalone CLI entrypoints
  reused by ``tools/onboard_sku.py`` and ``tools/onboard_operator.py``.
[Invariants] Both ``mindie sim onboard-sku`` / ``tools/onboard_sku.py`` and
  ``mindie sim onboard-operator`` / ``tools/onboard_operator.py`` share one
  authoritative flag grammar and return exit code ``2`` whenever any gate,
  contract check, ``calibrated_count == 0``, or ``plan_only`` fails
  (``ok is False``). ``TimeoutError`` propagates cleanly.
[Timeouts & Locks] Pure argument construction; delegates bounded execution to
  ``mindie_agent.sim.onboarding``.
[Side-Effect Policy] Writes only caller-requested output paths via the
  onboarding pipelines or CLI emitter.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, TypeVar

from mindie_agent.sim.schema.defaults import (
    CONTEXT_MAX_TOKENS,
    CONTEXT_MIN_TOKENS,
    DEFAULT_CLEANUP_GRACE_S,
    DEFAULT_FABRIC_BUDGET_S,
    DEFAULT_HELDOUT_APE_THRESHOLD_PCT,
    DEFAULT_L0_BUDGET_S,
    DEFAULT_PROBE_TIMEOUT_S,
)
from mindie_agent.sim.schema.json_wire import PlainJsonValue

if TYPE_CHECKING:
    from mindie_agent.sim.onboarding.contracts import _DocumentDict, _DocumentValue

_ParserT = TypeVar("_ParserT", bound=argparse.ArgumentParser)

ONBOARDING_COMMANDS = frozenset({"onboard", "onboard-sku", "onboard-operator", "probe-soc"})
_OPERATOR_TARGET_STAGES = frozenset({"validate-contract", "run-all"})


def onboarding_owns_target(command: str, arguments: Sequence[str]) -> bool:
    """Identify the operator leaves whose target is a source path."""
    return command == "onboard-operator" and bool(arguments) and arguments[0] in _OPERATOR_TARGET_STAGES

ONBOARDING_BOOLEAN_FLAGS = frozenset({
    "--allow-scaffold",
    "--live-bench",
    "--live-profiler",
    "--skip-repo-gates",
    "--overwrite",
    "--no-scaffold-test",
    "--no-require-sim-owner",
    "--no-require-taxonomy",
    "--no-require-profiler-builder",
    "--no-require-tiling-axes",
    "--require-mounted-refs",
})
DEFAULT_TILE_DIM = 128
CLI_FAILURE_EXIT = 2


def _parse_repo_map(entries: Sequence[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for raw in entries or ():
        name, sep, path_str = raw.partition("=")
        name, path_str = name.strip(), path_str.strip()
        if not sep or not name or not path_str:
            raise ValueError(f"invalid_repo_map_entry:{raw}")
        mapping[name] = Path(path_str)
    return mapping


def _configure_probe_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the common SoC probe inputs."""
    parser.add_argument("--endpoint-alias", default="")
    parser.add_argument("--probe-json", default=None)
    parser.add_argument("--profiles-path", default=None)
    parser.add_argument("--scaffold-out", default=None, help="write the profile after validating the template ABI")
    parser.add_argument("--allow-scaffold", action="store_true")
    parser.add_argument("--base-template-sku", default="")
    parser.add_argument("--container", default="")
    parser.add_argument("--npu-id", type=int, default=0)
    parser.add_argument("--campaign-id", default="camp-probe-soc")
    parser.add_argument("--timeout-s", type=int, default=DEFAULT_PROBE_TIMEOUT_S)
    parser.add_argument("--output", "-o", default=None)


def _configure_sku_stages(parser: argparse.ArgumentParser) -> None:
    stages = parser.add_subparsers(dest="stage", required=True)
    probe = stages.add_parser("probe-soc", help="probe SoC truth and validate or scaffold a SKU")
    _configure_probe_arguments(probe)

    p2 = stages.add_parser("calibrate-l0-and-fabric", help="calibrate P01..P20 L0 + fabric/DMA via canonical sealer")
    p2.add_argument("--sku", required=True)
    p2.add_argument("--profiles-path")
    p2.add_argument("--endpoint-alias", default="")
    p2.add_argument("--raw-l0-json", default=None)
    p2.add_argument("--raw-fabric-json", default=None)
    p2.add_argument("--out-primitives", default=None)
    p2.add_argument("--manifest", default=None)
    p2.add_argument("--train-manifest-out", default=None)
    p2.add_argument("--campaign-id", default="camp-onboard-l0")
    p2.add_argument("--cann-version", default="unmeasured")
    p2.add_argument("--l0-budget-s", type=int, default=DEFAULT_L0_BUDGET_S)
    p2.add_argument("--fabric-budget-s", type=int, default=DEFAULT_FABRIC_BUDGET_S)
    p2.add_argument("--cleanup-grace-s", type=int, default=DEFAULT_CLEANUP_GRACE_S)
    p2.add_argument("--outer-timeout-s", type=int, default=None)
    p2.add_argument("--live-bench", action="store_true")
    p2.add_argument("--repo-root", default=None)
    p2.add_argument("--profiler-root", default=None)
    p2.add_argument("--coordinator-bin", default="")
    p2.add_argument("--output", "-o", default=None)

    p3 = stages.add_parser("validate-512-400k", help="score disjoint 2D 512..400K Anchor + Cliff + L1/L2/L3")
    p3.add_argument("--sku", required=True)
    p3.add_argument("--observations-json", default=None)
    p3.add_argument("--capture-root", default=None)
    p3.add_argument("--train-manifest-json", default=None)
    p3.add_argument("--primitives-json", default=None)
    p3.add_argument("--plan-out", default=None)
    p3.add_argument("--report-out", default=None)
    p3.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    p3.add_argument("--campaign-id", default="camp-onboard-512-400k")
    p3.add_argument("--live-profiler", action="store_true")
    p3.add_argument("--endpoint-alias", default="")
    p3.add_argument("--profiler-root", default=None)
    p3.add_argument("--coordinator-bin", default="")
    p3.add_argument("--output", "-o", default=None)

    p4 = stages.add_parser("verify-gates", help="verify pointwise multilevel, witnessed Lean, governance, orthogonality")
    p4.add_argument("--sku", required=True)
    p4.add_argument("--validation-report-json", default=None)
    p4.add_argument("--multilevel-manifest-json", default=None)
    p4.add_argument("--capture-root", default=None)
    p4.add_argument("--fits-json", default=None)
    p4.add_argument("--lean-bounds-json", default=None)
    p4.add_argument("--primitives-json", default=None)
    p4.add_argument("--expected-cann-version", default="")
    p4.add_argument("--repo-root", default=None)
    p4.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    p4.add_argument("--skip-repo-gates", action="store_true")
    p4.add_argument("--orthogonality-base", default=None)
    p4.add_argument("--out-receipt", default=None)
    p4.add_argument("--diagnosis-out", default=None)
    p4.add_argument("--output", "-o", default=None)

    pa = stages.add_parser("run-all", help="execute all 4 SKU onboarding stages end-to-end")
    pa.add_argument("--sku", default=None)
    pa.add_argument("--profiles-path")
    pa.add_argument("--endpoint-alias", default="")
    pa.add_argument("--probe-json", default=None)
    pa.add_argument("--raw-l0-json", default=None)
    pa.add_argument("--raw-fabric-json", default=None)
    pa.add_argument("--observations-json", default=None)
    pa.add_argument("--capture-root", default=None)
    pa.add_argument("--lean-bounds-json", default=None)
    pa.add_argument("--out-dir", default=None)
    pa.add_argument("--repo-root", default=None)
    pa.add_argument("--profiler-root", default=None)
    pa.add_argument("--coordinator-bin", default="")
    pa.add_argument("--allow-scaffold", action="store_true")
    pa.add_argument("--base-template-sku", default="")
    pa.add_argument("--live-bench", action="store_true")
    pa.add_argument("--live-profiler", action="store_true")
    pa.add_argument("--skip-repo-gates", action="store_true")
    pa.add_argument("--orthogonality-base", default=None)
    pa.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    pa.add_argument("--cann-version", default="unmeasured")
    pa.add_argument("--output", "-o", default=None)


def _configure_operator_stages(parser: argparse.ArgumentParser) -> None:
    stages = parser.add_subparsers(dest="stage", required=True)

    p1a = stages.add_parser("scaffold", help="scaffold a governed operator with tiling axes and a canonical ABI binder")
    p1a.add_argument("--family", required=True)
    p1a.add_argument("--upstream-abi-arch22", required=True)
    p1a.add_argument("--upstream-abi-arch35", required=True)
    p1a.add_argument("--source-refs-json", required=True)
    p1a.add_argument("--target-root", default=".")
    p1a.add_argument("--target-kind", choices=("operator_family", "template"), default="operator_family")
    p1a.add_argument("--profiler-builder", default="")
    p1a.add_argument("--tile-dim", type=int, default=DEFAULT_TILE_DIM)
    p1a.add_argument("--overwrite", action="store_true")
    p1a.add_argument("--no-scaffold-test", dest="scaffold_test", action="store_false")
    p1a.add_argument("--output", "-o", default=None)

    p1b = stages.add_parser("validate-contract", help="validate ABI, SourceRef, real Sim & Profiler owners, taxonomy")
    p1b.add_argument("--target", required=True)
    p1b.add_argument("--repo-root", default=None)
    p1b.add_argument("--refs-root", default=None)
    contract_repo_map: list[str] = []
    p1b.add_argument("--repo-map", action="append", default=contract_repo_map)
    p1b.add_argument("--profiler-root", default=None)
    p1b.add_argument("--profiler-family", default="")
    p1b.add_argument("--profiler-recipe", default="")
    p1b.add_argument("--profiler-impl", default="")
    p1b.add_argument("--template-id", default="")
    p1b.add_argument("--no-require-sim-owner", dest="require_sim_owner", action="store_false")
    p1b.add_argument("--no-require-taxonomy", dest="require_taxonomy", action="store_false")
    p1b.add_argument("--no-require-profiler-builder", dest="require_profiler_builder", action="store_false")
    p1b.add_argument("--no-require-tiling-axes", dest="require_tiling_axes", action="store_false")
    p1b.add_argument("--require-mounted-refs", action="store_true")
    p1b.add_argument("--output", "-o", default=None)

    p2 = stages.add_parser("generate-cliff-plan", help="synthesize disjoint 2D cliff + ABI-rejection plan")
    p2.add_argument("--operator-id", required=True)
    p2.add_argument("--family", required=True)
    p2.add_argument("--sku", required=True)
    p2.add_argument("--tile-dim", type=int, required=True)
    p2.add_argument("--core-count", type=int, required=True)
    p2.add_argument("--l2-bytes", type=int, required=True)
    p2.add_argument("--bytes-per-token", type=int, default=0)
    p2.add_argument("--topk-threshold", type=int, default=None)
    p2.add_argument("--context-min", type=int, default=CONTEXT_MIN_TOKENS)
    p2.add_argument("--context-max", type=int, default=CONTEXT_MAX_TOKENS)
    p2.add_argument("--campaign-id", default="onboard-op")
    p2.add_argument("--plan-out", default=None)
    p2.add_argument("--output", "-o", default=None)

    p3 = stages.add_parser("bench-and-score", help="score sealed white-box Engine predictions vs silicon p50")
    p3.add_argument("--cliff-plan-json", required=True)
    p3.add_argument("--sku", required=True)
    p3.add_argument("--captured-json", default=None)
    p3.add_argument("--live-profiler", action="store_true")
    p3.add_argument("--endpoint-alias", default="")
    p3.add_argument("--profiler-root", default=None)
    p3.add_argument("--coordinator-bin", default="")
    p3.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    p3.add_argument("--out-score", default=None)
    p3.add_argument("--capture-root", default=None)
    p3.add_argument("--output", "-o", default=None)

    p4 = stages.add_parser("certify", help="certify pointwise <10%% cliff APE, witnessed Lean, strict gates")
    p4.add_argument("--operator-id", required=True)
    p4.add_argument("--sku", required=True)
    p4.add_argument("--contract-report-json", required=True)
    p4.add_argument("--score-report-json", required=True)
    p4.add_argument("--lean-bounds-json", required=True)
    p4.add_argument("--capture-root", default=None)
    p4.add_argument("--repo-root", default=None)
    p4.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    p4.add_argument("--skip-repo-gates", action="store_true")
    p4.add_argument("--orthogonality-base", default=None)
    p4.add_argument("--out-receipt", default=None)
    p4.add_argument("--diagnosis-out", default=None)
    p4.add_argument("--output", "-o", default=None)

    pa = stages.add_parser("run-all", help="execute all 4 operator onboarding stages end-to-end")
    pa.add_argument("--operator-id", required=True)
    pa.add_argument("--family", default="")
    pa.add_argument("--target", required=True)
    pa.add_argument("--sku", required=True)
    pa.add_argument("--tile-dim", type=int, required=True)
    pa.add_argument("--core-count", type=int, required=True)
    pa.add_argument("--l2-bytes", type=int, required=True)
    pa.add_argument("--bytes-per-token", type=int, default=0)
    pa.add_argument("--topk-threshold", type=int, default=None)
    pa.add_argument("--captured-json", default=None)
    pa.add_argument("--lean-bounds-json", default=None)
    pa.add_argument("--repo-root", default=None)
    pa.add_argument("--refs-root", default=None)
    run_all_repo_map: list[str] = []
    pa.add_argument("--repo-map", action="append", default=run_all_repo_map)
    pa.add_argument("--profiler-root", default=None)
    pa.add_argument("--profiler-family", default="")
    pa.add_argument("--profiler-recipe", default="")
    pa.add_argument("--profiler-impl", default="")
    pa.add_argument("--template-id", default="")
    pa.add_argument("--endpoint-alias", default="")
    pa.add_argument("--coordinator-bin", default="")
    pa.add_argument("--live-profiler", action="store_true")
    pa.add_argument("--no-require-sim-owner", dest="require_sim_owner", action="store_false")
    pa.add_argument("--no-require-taxonomy", dest="require_taxonomy", action="store_false")
    pa.add_argument("--no-require-profiler-builder", dest="require_profiler_builder", action="store_false")
    pa.add_argument("--no-require-tiling-axes", dest="require_tiling_axes", action="store_false")
    pa.add_argument("--require-mounted-refs", action="store_true")
    pa.add_argument("--out-dir", default=None)
    pa.add_argument("--capture-root", default=None)
    pa.add_argument("--skip-repo-gates", action="store_true")
    pa.add_argument("--orthogonality-base", default=None)
    pa.add_argument("--threshold-pct", type=float, default=DEFAULT_HELDOUT_APE_THRESHOLD_PCT)
    pa.add_argument("--output", "-o", default=None)


def add_onboarding_commands(subparsers: argparse._SubParsersAction[_ParserT]) -> None:
    """Register model, SKU and operator onboarding commands."""
    model = subparsers.add_parser("onboard", help="inspect a local model declaration or probe a SKU")
    model.add_argument("--model", help="model catalog key, local Hugging Face config, or model directory")
    _configure_probe_arguments(model)
    stages = model.add_subparsers(dest="stage")
    _configure_probe_arguments(stages.add_parser("probe-soc", help="probe SoC evidence"))
    probe = subparsers.add_parser("probe-soc", help="probe SoC evidence")
    probe.set_defaults(stage="probe-soc")
    _configure_probe_arguments(probe)
    sku_parser = subparsers.add_parser(
        "onboard-sku",
        help="standardized 4-stage turnkey New-SKU onboarding pipeline",
    )
    _configure_sku_stages(sku_parser)
    op_parser = subparsers.add_parser(
        "onboard-operator",
        help="standardized 4-stage turnkey New-Operator onboarding pipeline",
    )
    _configure_operator_stages(op_parser)


class _SkuStageArguments(Protocol):
    """Fields registered by the parser for the selected stage."""

    stage: str | None
    allow_scaffold: bool
    base_template_sku: str
    campaign_id: str
    cann_version: str
    capture_root: str | None
    cleanup_grace_s: int
    container: str
    coordinator_bin: str
    diagnosis_out: str | None
    endpoint_alias: str
    expected_cann_version: str
    fabric_budget_s: int
    fits_json: str | None
    l0_budget_s: int
    lean_bounds_json: str | None
    live_bench: bool
    live_profiler: bool
    manifest: str | None
    multilevel_manifest_json: str | None
    npu_id: int
    observations_json: str | None
    orthogonality_base: str | None
    out_dir: str | None
    out_primitives: str | None
    out_receipt: str | None
    outer_timeout_s: int | None
    plan_out: str | None
    primitives_json: str | None
    probe_json: str | None
    profiler_root: str | None
    profiles_path: str | None
    raw_fabric_json: str | None
    raw_l0_json: str | None
    repo_root: str | None
    report_out: str | None
    scaffold_out: str | None
    skip_repo_gates: bool
    sku: str | None
    threshold_pct: float
    timeout_s: int
    train_manifest_json: str | None
    train_manifest_out: str | None
    validation_report_json: str | None


def _run_sku_stage(namespace: argparse.Namespace) -> _DocumentDict:
    from mindie_agent.sim.onboarding import (
        calibrate_l0_and_fabric,
        probe_soc,
        run_sku_onboarding,
        validate_512_400k,
        verify_sku_gates,
    )

    args: _SkuStageArguments = namespace
    stage = args.stage
    sku: str
    if stage == "probe-soc":
        return probe_soc(
            endpoint_alias=args.endpoint_alias,
            probe_json=args.probe_json,
            profiles_path=args.profiles_path,
            scaffold_out=args.scaffold_out,
            allow_scaffold=bool(args.allow_scaffold),
            base_template_sku=args.base_template_sku,
            container=args.container,
            npu_id=args.npu_id,
            campaign_id=args.campaign_id,
            timeout_s=args.timeout_s,
        )
    if stage == "calibrate-l0-and-fabric":
        sku = namespace.sku
        return calibrate_l0_and_fabric(
            sku=sku,
            profiles_path=args.profiles_path,
            endpoint_alias=args.endpoint_alias,
            raw_l0_json=args.raw_l0_json,
            raw_fabric_json=args.raw_fabric_json,
            out_primitives=args.out_primitives,
            manifest_path=args.manifest,
            train_manifest_out=args.train_manifest_out,
            campaign_id=args.campaign_id,
            cann_version=args.cann_version,
            l0_budget_s=args.l0_budget_s,
            fabric_budget_s=args.fabric_budget_s,
            cleanup_grace_s=args.cleanup_grace_s,
            outer_timeout_s=args.outer_timeout_s,
            live_bench=bool(args.live_bench),
            repo_root=args.repo_root,
            profiler_root=args.profiler_root,
            coordinator_bin=args.coordinator_bin,
        )
    if stage == "validate-512-400k":
        sku = namespace.sku
        return validate_512_400k(
            sku=sku,
            observations_json=args.observations_json,
            train_manifest_json=args.train_manifest_json,
            primitives_json=args.primitives_json,
            plan_out=args.plan_out,
            report_out=args.report_out,
            threshold_pct=args.threshold_pct,
            campaign_id=args.campaign_id,
            live_profiler=bool(args.live_profiler),
            endpoint_alias=args.endpoint_alias,
            profiler_root=args.profiler_root,
            coordinator_bin=args.coordinator_bin,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
        )
    if stage == "verify-gates":
        sku = namespace.sku
        return verify_sku_gates(
            sku=sku,
            validation_report_json=args.validation_report_json,
            multilevel_manifest_json=args.multilevel_manifest_json,
            fits_json=args.fits_json,
            lean_bounds_json=args.lean_bounds_json,
            primitives_json=args.primitives_json,
            expected_cann_version=args.expected_cann_version,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
            repo_root=args.repo_root,
            threshold_pct=args.threshold_pct,
            run_repo_gates=not bool(args.skip_repo_gates),
            orthogonality_base=args.orthogonality_base,
            out_receipt=args.out_receipt,
            diagnosis_out=args.diagnosis_out,
        )
    if stage == "run-all":
        return run_sku_onboarding(
            sku=args.sku,
            profiles_path=args.profiles_path,
            endpoint_alias=args.endpoint_alias,
            probe_json=args.probe_json,
            raw_l0_json=args.raw_l0_json,
            raw_fabric_json=args.raw_fabric_json,
            observations_json=args.observations_json,
            lean_bounds_json=args.lean_bounds_json,
            out_dir=args.out_dir,
            repo_root=args.repo_root,
            allow_scaffold=bool(args.allow_scaffold),
            base_template_sku=args.base_template_sku,
            run_repo_gates=not bool(args.skip_repo_gates),
            orthogonality_base=args.orthogonality_base,
            threshold_pct=args.threshold_pct,
            cann_version=args.cann_version,
            live_bench=bool(args.live_bench),
            live_profiler=bool(args.live_profiler),
            profiler_root=args.profiler_root,
            coordinator_bin=args.coordinator_bin,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
        )
    raise ValueError(f"unknown_sku_stage:{stage}")


def _is_source_refs(value: PlainJsonValue) -> TypeGuard[Sequence[Mapping[str, PlainJsonValue]]]:
    return isinstance(value, list) and all(isinstance(ref, Mapping) for ref in value)


class _OperatorStageArguments(Protocol):
    """Fields registered by the parser for the selected stage."""

    stage: str | None
    bytes_per_token: int
    campaign_id: str
    capture_root: str | None
    captured_json: str | None
    cliff_plan_json: str
    context_max: int
    context_min: int
    contract_report_json: str
    coordinator_bin: str
    core_count: int
    diagnosis_out: str | None
    endpoint_alias: str
    family: str
    l2_bytes: int
    lean_bounds_json: str | None
    live_profiler: bool
    operator_id: str
    orthogonality_base: str | None
    out_dir: str | None
    out_receipt: str | None
    out_score: str | None
    overwrite: bool
    plan_out: str | None
    profiler_builder: str
    profiler_family: str
    profiler_impl: str
    profiler_recipe: str
    profiler_root: str | None
    refs_root: str | None
    repo_map: Sequence[str]
    repo_root: str | None
    require_mounted_refs: bool
    require_profiler_builder: bool
    require_sim_owner: bool
    require_taxonomy: bool
    require_tiling_axes: bool
    scaffold_test: bool
    score_report_json: str
    skip_repo_gates: bool
    sku: str
    source_refs_json: str
    target: str
    target_kind: Literal["operator_family", "template"]
    target_root: str
    template_id: str
    threshold_pct: float
    tile_dim: int
    topk_threshold: int | None
    upstream_abi_arch22: str
    upstream_abi_arch35: str


def _run_operator_stage(args: _OperatorStageArguments) -> _DocumentDict:
    import mindie_agent.sim.onboarding as onboarding

    stage = args.stage
    if stage == "scaffold":
        raw_refs = onboarding.contracts.read_bounded_json(args.source_refs_json)
        refs = raw_refs.get("source_refs") if isinstance(raw_refs, Mapping) else raw_refs
        if not _is_source_refs(refs):
            raise ValueError("operator_scaffold_source_refs_must_be_array_of_objects")
        return onboarding.scaffold_operator(
            family=args.family,
            upstream_abi_arch22=args.upstream_abi_arch22,
            upstream_abi_arch35=args.upstream_abi_arch35,
            source_refs=refs,
            target_root=args.target_root,
            target_kind=args.target_kind,
            profiler_builder=args.profiler_builder,
            tile_dim=args.tile_dim,
            overwrite=bool(args.overwrite),
            scaffold_test=bool(args.scaffold_test),
        )
    if stage == "validate-contract":
        return onboarding.validate_operator_contract(
            target_path=args.target,
            repo_root=args.repo_root,
            refs_root=args.refs_root,
            repo_map=_parse_repo_map(args.repo_map) or None,
            profiler_root=args.profiler_root,
            profiler_family=args.profiler_family,
            profiler_recipe=args.profiler_recipe,
            profiler_impl=args.profiler_impl,
            template_id=args.template_id,
            require_sim_owner=bool(args.require_sim_owner),
            require_taxonomy=bool(args.require_taxonomy),
            require_profiler_builder=bool(args.require_profiler_builder),
            require_tiling_axes=bool(args.require_tiling_axes),
            require_mounted_refs=bool(args.require_mounted_refs),
        )
    if stage == "generate-cliff-plan":
        return onboarding.generate_operator_cliff_plan(
            operator_id=args.operator_id,
            family=args.family,
            sku=args.sku,
            tile_dim=args.tile_dim,
            core_count=args.core_count,
            l2_bytes=args.l2_bytes,
            bytes_per_token=args.bytes_per_token,
            topk_threshold=args.topk_threshold,
            context_min=args.context_min,
            context_max=args.context_max,
            campaign_id=args.campaign_id,
            plan_out=args.plan_out,
        )
    if stage == "bench-and-score":
        return onboarding.bench_and_score_operator(
            cliff_plan=args.cliff_plan_json,
            sku=args.sku,
            captured_json=args.captured_json,
            live_profiler=bool(args.live_profiler),
            endpoint_alias=args.endpoint_alias,
            profiler_root=args.profiler_root,
            coordinator_bin=args.coordinator_bin,
            threshold_pct=args.threshold_pct,
            out_score=args.out_score,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
        )
    if stage == "certify":
        return onboarding.certify_operator(
            operator_id=args.operator_id,
            sku=args.sku,
            contract_report=args.contract_report_json,
            score_report=args.score_report_json,
            lean_bounds_json=args.lean_bounds_json,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
            repo_root=args.repo_root,
            threshold_pct=args.threshold_pct,
            run_repo_gates=not bool(args.skip_repo_gates),
            orthogonality_base=args.orthogonality_base,
            out_receipt=args.out_receipt,
            diagnosis_out=args.diagnosis_out,
        )
    if stage == "run-all":
        inferred_family = args.family or Path(args.target).stem.removesuffix("_spec")
        return onboarding.run_operator_onboarding(
            operator_id=args.operator_id,
            family=inferred_family,
            target_path=args.target,
            sku=args.sku,
            tile_dim=args.tile_dim,
            core_count=args.core_count,
            l2_bytes=args.l2_bytes,
            bytes_per_token=args.bytes_per_token,
            topk_threshold=args.topk_threshold,
            captured_json=args.captured_json,
            lean_bounds_json=args.lean_bounds_json,
            repo_root=args.repo_root,
            refs_root=args.refs_root,
            repo_map=_parse_repo_map(args.repo_map) or None,
            profiler_root=args.profiler_root,
            profiler_family=args.profiler_family,
            profiler_recipe=args.profiler_recipe,
            profiler_impl=args.profiler_impl,
            template_id=args.template_id,
            require_sim_owner=bool(args.require_sim_owner),
            require_taxonomy=bool(args.require_taxonomy),
            require_profiler_builder=bool(args.require_profiler_builder),
            require_tiling_axes=bool(args.require_tiling_axes),
            require_mounted_refs=bool(args.require_mounted_refs),
            out_dir=args.out_dir,
            run_repo_gates=not bool(args.skip_repo_gates),
            orthogonality_base=args.orthogonality_base,
            threshold_pct=args.threshold_pct,
            live_profiler=bool(args.live_profiler),
            endpoint_alias=args.endpoint_alias,
            coordinator_bin=args.coordinator_bin,
            capture_root=args.capture_root,
            require_capture_files=bool(args.capture_root),
        )
    raise ValueError(f"unknown_operator_stage:{stage}")


def _model_field(
    fields: Sequence[tuple[str, _DocumentValue]], name: str, default: _DocumentValue = None,
) -> _DocumentValue:
    for key, value in reversed(fields):
        if key == name:
            return value
    return default


def _inspect_model_declaration(key: str) -> _DocumentDict:
    """Report the model's executable catalog components and known coverage gaps."""
    from mindie_agent.sim.model_catalog import load_model

    model = load_model(key)
    components: dict[str, _DocumentValue] = {
        "text_attention": all(plan.attention not in {"unmodeled", "projection_only"} for plan in model.layer_plans),
        "text_feed_forward": all(plan.ffn in {"dense", "moe"} for plan in model.layer_plans),
    }
    vision = model.vision
    if vision.present:
        components.update(vision_encoder=True, vision_projector=True, media_token_geometry=True)
    gaps = _model_field(model.metadata, "unmodeled_features", ())
    if not isinstance(gaps, (Sequence, Mapping)):
        raise TypeError(f"'{type(gaps).__name__}' object is not iterable")
    for gap in gaps:
        if not isinstance(gap, str):
            raise AttributeError(f"'{type(gap).__name__}' object has no attribute 'startswith'")
        if gap.startswith("vision_encoder_and_projector:"):
            components.update(vision_encoder=False, vision_projector=False, media_token_geometry=False)
            break
    model_type = _model_field(model.metadata, "source_model_type", _model_field(model.catalog_facts, "model_type"))
    result: _DocumentDict = {
        "stage": "model-intake", "ok": all(components.values()),
        "status": "partial" if gaps or not all(components.values()) else "pass",
        "model_type": model_type,
        "components": components, "coverage_gaps": list(gaps),
    }
    if vision.present:
        result["vision"] = vision.value.to_dict()
    return result


def run_onboarding_command(args: argparse.Namespace) -> _DocumentDict:
    """Dispatch the selected model, SKU or operator intake."""
    command: str = args.command
    if command == "onboard":
        options: _SkuStageArguments = args
        probe_requested = options.stage == "probe-soc" or options.probe_json or options.endpoint_alias
        model: str | None = args.model
        if model:
            if probe_requested:
                raise ValueError("onboard_model_and_probe_soc_are_mutually_exclusive")
            return _inspect_model_declaration(model)
        if not probe_requested:
            raise ValueError("onboard_requires_model_or_probe_soc")
        args.stage = "probe-soc"
    if command == "onboard-operator":
        return _run_operator_stage(args)
    if command in ONBOARDING_COMMANDS:
        return _run_sku_stage(args)
    raise ValueError(f"not_an_onboarding_command:{command}")


def _write_standalone_result(result: Mapping[str, _DocumentValue], output: str | None) -> None:
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output:
        Path(output).write_bytes(rendered.encode("utf-8"))
    else:
        sys.stdout.write(rendered)


def _standalone_main(
    command: str, argv: Sequence[str] | None, *, prog: str
) -> int:
    parser = argparse.ArgumentParser(prog=prog)
    if command == "onboard-sku":
        _configure_sku_stages(parser)
    else:
        _configure_operator_stages(parser)
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    args.command = command
    try:
        result = run_onboarding_command(args)
        output: str | None = None
        if "output" in args:
            output = args.output
        _write_standalone_result(result, output)
    except TimeoutError:
        raise
    except (ValueError, TypeError, OSError) as exc:
        error: _DocumentDict = {"status": "failed", "ok": False, "error": str(exc)}
        sys.stderr.write(json.dumps(error) + "\n")
        return CLI_FAILURE_EXIT
    return 0 if result.get("ok") is True else CLI_FAILURE_EXIT


def sku_main(argv: Sequence[str] | None = None) -> int:
    """Standalone entrypoint for ``tools/onboard_sku.py``."""
    return _standalone_main("onboard-sku", argv, prog="onboard_sku.py")


def operator_main(argv: Sequence[str] | None = None) -> int:
    """Standalone entrypoint for ``tools/onboard_operator.py``."""
    return _standalone_main("onboard-operator", argv, prog="onboard_operator.py")


__all__ = [
    "ONBOARDING_BOOLEAN_FLAGS",
    "ONBOARDING_COMMANDS",
    "add_onboarding_commands",
    "operator_main",
    "run_onboarding_command",
    "sku_main",
]
