# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI entrypoint for ``mindie sim matrix`` multi-model operator matrix & bench-plan export.

[Role] Parse CLI arguments for ``mindie sim matrix`` (catalog models, local HF
  ``config.json`` paths, Ascend SKUs, phases, sequence ranges with physics
  cliffs, concurrency ladders, parallel-arm presets, optional campaign
  reconciliation, ``--plan-only``, ``--emit-bench-plan``, and
  ``--tar-gz``) and dispatch cleanly to ``export_operator_matrix``.
[Invariants]
  * ``TimeoutError`` propagates before ``OSError``.
  * Separate internal ``--emit-bench-plan <dir>`` is enforced outside
    ``--out-dir``; outward bundles are always checked by
    ``assert_zero_internal_jargon``.
[Timeouts & Locks] Delegates bounded execution to ``export.operator_matrix`` and
  ``export.matrix_writer``; no locks or device contexts.
[Side-Effect Policy] Writes exclusively into ``--out-dir``, optional
  ``<out_dir>.tar.gz``, and optional ``--emit-bench-plan <dir>``.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.ir.types import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.schema.bench_matrix import DEFAULT_SEQ_MIN
from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .delegated_schema import _ParserFactory, run_standalone
from .options import SimArgumentParser, add_admission_mode, add_execution_arguments, simulation_run

if TYPE_CHECKING:
    from mindie_agent.sim.schema.bench_matrix import (
        CachePartition,
        HardwareNominalSpec,
        HbmAdmissibilityReceipt,
        MatrixCellDisposition,
        MatrixSpec,
        OperatorMatrixManifest,
        ParallelArmSpec,
        SeqCliffPoint,
    )
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.model import ModelSpec


def enumerate_parallel_arms(
    model: ModelSpec, sku: str, requested_arms: Sequence[ParallelArmSpec | str] = (), *,
    model_ref: str | Mapping[str, PlainJsonValue] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    deployment_mode: str = "colocated", ttft_slo_ms: float | None = None, tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN, layers: int | None = None, feature_track: str = "shipping",
) -> tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, str], ...]]:
    """Expose the reporting arm planner without importing the engine at CLI startup."""
    from mindie_agent.sim.public.reporting import enumerate_parallel_arms as plan_arms

    result: tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, str], ...]] = plan_arms(
        model, sku, requested_arms, model_ref=model_ref, deployment_mode=deployment_mode, admission_mode=admission_mode,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms, seq_len=seq_len, layers=layers, feature_track=feature_track,
    )
    return result


def _split_csv_tokens(values: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in values:
        for part in str(raw or "").split(","):
            tok = part.strip()
            if tok and tok not in out:
                out.append(tok)
    return tuple(out)


def _expand_models(raw_models: Sequence[str]) -> tuple[str, ...]:
    from mindie_agent.sim.catalog import fleet
    from mindie_agent.sim.schema.common import ModelingError

    tokens = _split_csv_tokens(raw_models)
    expanded: list[str] = []
    for tok in tokens:
        if tok.lower() == "all":
            for mid in sorted(fleet.CORE_CATALOG_ENTRIES):
                if mid not in expanded:
                    expanded.append(mid)
        elif tok not in expanded:
            expanded.append(tok)
    if not expanded:
        raise ModelingError("matrix_cli_models_required")
    return tuple(expanded)


def _parse_concurrencies(raw_values: Sequence[str]) -> tuple[int | Literal["auto_max"], ...]:
    from mindie_agent.sim.schema.common import ModelingError

    tokens = _split_csv_tokens(raw_values)
    out: list[int | Literal["auto_max"]] = []
    for tok in tokens:
        if tok.lower() == "auto_max":
            if "auto_max" not in out:
                out.append("auto_max")
            continue
        val = int(tok)
        if val < 1:
            raise ModelingError(f"matrix_cli_concurrency_invalid:{tok!r}")
        if val not in out:
            out.append(val)
    return tuple(out or (1,))


def _single_arm_spec(low: str, *, deployment_mode: str) -> ParallelArmSpec:
    from mindie_agent.sim.schema.bench_matrix import ParallelArmSpec
    from mindie_agent.sim.schema.common import ModelingError

    presets: dict[str, ParallelArmSpec] = {
        "auto_production": ParallelArmSpec.create(arm_id="auto_production", deployment_mode=deployment_mode),
        "auto_sla": ParallelArmSpec.create(arm_id="auto_sla", auto_sla=True, deployment_mode=deployment_mode),
        "tp1": ParallelArmSpec.create(arm_id="tp1", dp=1, tp=1, ep=1, num_devices=Slot.of(1), deployment_mode=deployment_mode),
        "hisparse": ParallelArmSpec.create(arm_id="hisparse_tp8_ep8", dp=1, tp=8, ep=8, sparse_kv_offload=True, num_devices=Slot.of(8), deployment_mode=deployment_mode),
        "dp_x_dcp": ParallelArmSpec.create(arm_id="dp_dcp2_tp8_ep8", dp=1, tp=8, ep=8, dcp=2, num_devices=Slot.of(8), deployment_mode=deployment_mode),
        "dp_dcp": ParallelArmSpec.create(arm_id="dp_dcp2_tp8_ep8", dp=1, tp=8, ep=8, dcp=2, num_devices=Slot.of(8), deployment_mode=deployment_mode),
        "pcp_x_dcp": ParallelArmSpec.create(arm_id="pcp2_dcp2_tp4", dp=1, tp=4, ep=8, pcp=2, dcp=2, num_devices=Slot.of(8), deployment_mode=deployment_mode),
        "tp_x_ep": ParallelArmSpec.create(arm_id="tp8_ep8", dp=1, tp=8, ep=8, num_devices=Slot.of(8), deployment_mode=deployment_mode),
        "dp_x_ep": ParallelArmSpec.create(arm_id="dp8_ep8", dp=8, tp=1, ep=8, num_devices=Slot.of(8), deployment_mode=deployment_mode),
    }
    if low in presets:
        return presets[low]
    if low.startswith("tp") and low[2:].isdigit():
        t = int(low[2:])
        return ParallelArmSpec.create(arm_id=f"tp{t}", dp=1, tp=t, ep=1, num_devices=Slot.of(t), deployment_mode=deployment_mode)
    raise ModelingError(f"matrix_cli_unknown_parallel_arm:{low!r}")


def _build_arm_specs(arm_tokens: Sequence[str], *, deployment_mode: str) -> tuple[ParallelArmSpec, ...]:
    from mindie_agent.sim.export.matrix_projection import parse_parallel_arm_tokens

    parsed = parse_parallel_arm_tokens(arm_tokens, deduplicate=False)
    return tuple(_single_arm_spec(tok.lower(), deployment_mode=deployment_mode) for tok in parsed)


def build_matrix_parser(*, prog: str = "mindie sim matrix") -> argparse.ArgumentParser:
    """Create the argument parser for ``mindie sim matrix``."""
    make_parser: _ParserFactory = SimArgumentParser
    parser = make_parser(
        prog=prog,
        description="Multi-model operator matrix, msprof trace bundle & deduplicated benchmark plan",
    )
    add_matrix_arguments(parser)
    parser.set_defaults(command="matrix")
    return parser


def add_matrix_arguments(parser: argparse.ArgumentParser) -> None:
    add_execution_arguments(parser)
    add_admission_mode(parser)
    parser.add_argument("--models", nargs="+", required=True, help="Catalog model IDs, 'all', or local HF config.json paths")
    parser.add_argument("--skus", nargs="+", default=list[str](("a5",)), help="Target Ascend SKUs or aliases (e.g. a2,a3,a5)")
    parser.add_argument("--phases", nargs="+", default=list[str](("prefill,decode",)), help="Execution phases: prefill, decode")
    parser.add_argument("--seq-range", default="512..400k", help="Sequence length range, e.g. 512..400k or 2048")
    parser.add_argument(
        "--auto-cliffs", dest="auto_cliffs", action="store_true", default=True,
        help="Automatically insert sequence-length cliff points where operator regimes change",
    )
    parser.add_argument("--no-auto-cliffs", dest="auto_cliffs", action="store_false",
                        help="Disable automatic sequence-length cliff insertion")
    parser.add_argument("--cliff-budget", type=int,
                        help="Maximum number of auto-detected cliff points to add per model")
    parser.add_argument("--concurrencies", nargs="+", default=list[str](("1",)), help="Comma-separated per-DP concurrencies or auto_max for the HBM bound")
    parser.add_argument("--parallel-arms", nargs="+", default=list[str](("auto_production",)), help="Parallel arm presets (auto_production,auto_sla,tp_x_ep,dp_x_dcp,pcp_x_dcp,hisparse,tp1)")
    parser.add_argument("--stages", nargs="+", default=list[str](("before",)), help="Stages to evaluate (before,after)")
    parser.add_argument("--quant", default="auto_va", help="Quantization policy (auto_va|checkpoint|<preset>)")
    parser.add_argument("--mtp-tokens", type=int, default=0,
                        help="Number of speculative Multi-Token Prediction (MTP) draft tokens per step")
    parser.add_argument("--mtp-accept", type=float, default=None,
                        help="Expected MTP draft-token acceptance rate (0.0–1.0)")
    parser.add_argument(
        "--deployment-mode", default="colocated",
        choices=("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"),
        help="Serving topology: colocated, pd_disaggregated, pd_prefill, or pd_decode",
    )
    parser.add_argument("--ttft-slo-ms", "--ttft-ms", dest="ttft_slo_ms", type=float, default=None,
                        help="Time-to-first-token (TTFT) latency target in milliseconds")
    parser.add_argument("--tpot-slo-ms", "--tpot-ms", dest="tpot_slo_ms", type=float, default=None,
                        help="Time-per-output-token (TPOT) latency target in milliseconds")
    parser.add_argument("--layers", type=int, default=None, help="Optional layer depth override for fast local probes")
    parser.add_argument("--feature-track", default="shipping", choices=("eager", "shipping", "proposed", "target"),
                        help="Kernel and runtime feature track: eager, shipping, proposed, or target")
    parser.add_argument("--campaign", default=None, help="Optional mindie-bench-campaign/1 manifest JSON to attach silicon timings")
    parser.add_argument("--plan-only", action="store_true",
                        help="Emit only deduplicated benchmark plan JSON files without running full exports")
    parser.add_argument("--emit-bench-plan", dest="emit_bench_plan", default=None,
                        help="Output directory for deduplicated benchmark plan JSON files (must differ from --out-dir)")
    parser.add_argument("--no-fabric", dest="include_fabric", action="store_false", default=True,
                        help="Omit the standalone fabric ladder")
    parser.add_argument("--tar-gz", dest="tar_gz", action="store_true", default=False,
                        help="Package the generated matrix output directory into a .tar.gz archive")
    parser.add_argument("--cache-partition", default="shared", choices=("shared", "train", "heldout"),
                        help="Dataset partition label for calibration hygiene: shared, train, or heldout")
    parser.add_argument("--out-dir", "--out", dest="out_dir", help="Output directory (defaults to matrix-plan with --plan-only)")



@dataclass(frozen=True, slots=True)
class _MatrixCell:
    request: MatrixCellDisposition
    model_ref: str
    arm: ParallelArmSpec
    cliff: SeqCliffPoint
    topology_preset: str | None


def _plan_grid(
    spec: MatrixSpec, *, layers: int | None, feature_track: str, admission_mode: SimulationAdmissionMode,
) -> tuple[list[_MatrixCell], dict[str, HardwareNominalSpec]]:
    from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
    from mindie_agent.sim.compose.inputs import matrix_machine
    from mindie_agent.sim.export.bundle import resolve_hardware_alias
    from mindie_agent.sim.export.matrix_projection import (
        DEFAULT_HISPARSE_TOPK_BUFFER,
        DEFAULT_TP,
        _default_production_arms_for_model,
        _effective_arm_model,
        _resolve_local_kv_abi_divisor,
        _resolve_model_label,
        _short_digest,
        _validate_arm_for_model,
        derive_physical_seq_cliffs,
        resolve_model_spec_public,
    )
    from mindie_agent.sim.schema.bench_matrix import (
        HardwareNominalSpec,
        MatrixCellDisposition,
        ParallelArmSpec,
        SeqCliffPoint,
    )
    from mindie_agent.sim.schema.common import ModelingError

    profiles = ascend_profiles()
    cells = []
    nominal = {}
    anchors = sorted({spec.seq_min, spec.seq_max, *(n for n in spec.anchor_ladder if spec.seq_min <= n <= spec.seq_max)})

    def auto_max_last(concurrency: int | Literal["auto_max"]) -> bool:
        return concurrency == "auto_max"

    concurrencies = sorted(spec.concurrencies, key=auto_max_last)
    requested_arms = spec.parallel_arms or (ParallelArmSpec.create("auto_production"),)
    for model_ref in spec.models:
        model = resolve_model_spec_public(model_ref)
        model_id = _resolve_model_label(model_ref, model)
        effective_model = _effective_arm_model(model, layers)
        requested = [expanded for arm in requested_arms for expanded in (
            _default_production_arms_for_model(
                effective_model, feature_track=feature_track, deployment_mode=spec.deployment_mode,
            ) if arm.arm_id == "auto_production" else (arm,)
        )]
        for raw_sku in spec.skus:
            sku, preset = resolve_hardware_alias(raw_sku)
            if sku not in profiles:
                raise ModelingError(f"matrix_unknown_sku:{raw_sku}")
            if sku not in nominal:
                nominal[sku] = HardwareNominalSpec.from_ascend_profile(sku, profiles[sku])
            device = matrix_machine(sku, packages_per_node=DEFAULT_TP).dies[0]
            for arm_index, arm in enumerate(requested):
                def cell_request(
                    conc: int | Literal["auto_max"], phase: Phase, stage: str, context: int, *,
                    model_id: str = model_id, sku: str = sku, arm_id: str = arm.arm_id,
                    identity: tuple[str, str, str, int] = (model_ref, raw_sku, arm.arm_id, arm_index),
                ) -> MatrixCellDisposition:
                    coordinates = (*identity, phase, stage, context, conc)
                    return MatrixCellDisposition(
                        _short_digest(coordinates, "c-"), model_id, sku, phase, context, conc, arm_id,
                        stage, "admitted", "ADMISSIBLE",
                    )

                by_request = {point: cell_request(*point)
                              for point in product(concurrencies, spec.phases, spec.stages, anchors)}
                resolved_arm = arm
                if arm.auto_sla:
                    solved, rejected = enumerate_parallel_arms(
                        model, raw_sku, (arm,), model_ref=model_ref, deployment_mode=spec.deployment_mode,
                        ttft_slo_ms=spec.ttft_slo_ms.value if spec.ttft_slo_ms.present else None,
                        tpot_slo_ms=spec.tpot_slo_ms.value if spec.tpot_slo_ms.present else None,
                        seq_len=spec.seq_min, layers=layers, feature_track=feature_track, admission_mode=admission_mode,
                    )
                    ok, reason = (True, "ok") if solved else (False, rejected[0]["reason"])
                    if solved:
                        resolved_arm = solved[0]
                else:
                    ok, reason = _validate_arm_for_model(effective_model, arm, feature_track=feature_track)
                for conc in concurrencies:
                    derived = derive_physical_seq_cliffs(
                        effective_model, device, resolved_arm, seq_min=spec.seq_min, seq_max=spec.seq_max,
                        anchor_ladder=anchors, concurrency=1 if conc == "auto_max" else conc,
                        cliff_budget_per_arm=spec.cliff_budget_per_arm,
                        auto_physical_cliffs=spec.auto_physical_cliffs,
                        local_kv_abi_divisor=_resolve_local_kv_abi_divisor(effective_model, resolved_arm),
                        sparse_topk_buffer_size=DEFAULT_HISPARSE_TOPK_BUFFER if resolved_arm.sparse_kv_offload else None,
                    ) if ok else ()
                    cliffs = {cliff.seq_len: cliff for cliff in derived}
                    for phase, stage, context in product(spec.phases, spec.stages, sorted(set(anchors) | cliffs.keys())):
                        point = (conc, phase, stage, context)
                        request = by_request[point] if context in anchors else cell_request(*point)
                        cliff = cliffs.get(context)
                        if cliff is None:
                            cliff = SeqCliffPoint.create(context, "anchor", "train", 0, "requested_anchor")
                            request = replace(request, disposition="topology_rejected",
                                              reason="context_not_divisible" if ok else reason)
                        cells.append(_MatrixCell(request, model_ref, resolved_arm, cliff, preset))
    return cells, nominal


def _resolve_cell_capacity(
    case: Case, cell: MatrixCellDisposition,
) -> tuple[int | None, HbmAdmissibilityReceipt]:
    from mindie_agent.sim.prediction.memory_accounting import evaluate_hbm_admissibility

    def check(concurrency: int) -> HbmAdmissibilityReceipt:
        receipt, _ = evaluate_hbm_admissibility(
            case, phase=cell.phase, seq_len=cell.seq_len, concurrency=concurrency, cell_id=cell.cell_id,
        )
        return receipt

    requested = cell.requested_concurrency
    if requested != "auto_max":
        return requested, check(requested)
    baseline = check(1)
    if not baseline.admissible:
        return None, baseline

    # The per-rank bound excludes additional decode workspace at higher batches.
    # Recheck each probe against both memory peaks before using the batch.
    low, best = 1, baseline
    high = baseline.max_admissible_concurrency
    while low < high:
        mid = (low + high + 1) // 2
        receipt = check(mid)
        if receipt.admissible:
            low, best = mid, receipt
        else:
            high = mid - 1
    return low, best


def _evaluate_grid(
    spec: MatrixSpec, cells: Sequence[_MatrixCell], nominal: dict[str, HardwareNominalSpec], *,
    layers: int | None, feature_track: str, admission_mode: SimulationAdmissionMode, progress: Callable[[int], None],
) -> OperatorMatrixManifest:
    from mindie_agent.sim.export.matrix_projection import (
        finalize_operator_matrix_manifest,
        project_matrix_cell,
    )
    from mindie_agent.sim.prediction.runtime.engine import check_active_deadline
    from mindie_agent.sim.public.reporting import (
        _compose_cell_case,
        _MatrixCaseTopology,
        evaluate_origin,
    )
    from mindie_agent.sim.schema.bench_matrix import StepSummary

    dispositions, steps, receipts, rows = [], [], [], []
    evaluated: dict[tuple[str, str, str | None, Phase, int, int | None, str, ParallelArmSpec], str] = {}
    reverse_index = defaultdict(list)
    keys = {}
    for index, planned in enumerate(cells, 1):
        check_active_deadline()
        cell = planned.request
        if cell.disposition == "topology_rejected":
            dispositions.append(cell)
            progress(index)
            continue
        arm = planned.arm
        requested = cell.requested_concurrency
        case, request = _compose_cell_case(
            planned.model_ref, cell.sku, arm=arm, phase=cell.phase, seq_len=cell.seq_len,
            concurrency=1 if requested == "auto_max" else requested, spec=spec, layers=layers,
            feature_track=feature_track, topology_preset_override=planned.topology_preset, admission_mode=admission_mode,
        )
        conc, memory = _resolve_cell_capacity(case, cell)
        signature = (
            planned.model_ref, cell.sku, planned.topology_preset, cell.phase, cell.seq_len, conc, cell.stage,
            replace(arm, arm_id="resolved"),
        )
        if signature in evaluated:
            dispositions.append(replace(
                cell, disposition="coalesced", reason="equivalent_resolved_cell",
                resolved_concurrency=Slot.of(conc) if conc is not None else EMPTY_SLOT,
                equivalent_cell_id=Slot.of(evaluated[signature]),
            ))
            progress(index)
            continue
        evaluated[signature] = cell.cell_id
        receipts.append(memory)
        if conc is not None and memory.admissible:
            request = replace(request, sequences=conc)
            bundle = evaluate_origin(case, request=request, apply_target_envelope=(cell.stage == "after")).bundle
            operators, reverse, canonical_keys, step, _ = project_matrix_cell(
                bundle, parsed_case=case, topology=_MatrixCaseTopology(case.machine, case.runtime.parallel), step_req=request,
                cell_id=cell.cell_id, model_id=cell.model_id, sku=cell.sku, nominal_spec=nominal[cell.sku],
                phase=cell.phase, seq_len=cell.seq_len, cliff_kind=planned.cliff.cliff_kind, concurrency=conc,
                arm=arm, arm_display_id=cell.parallel_arm, stage=cell.stage,
            )
            rows.extend(operators)
            keys.update(canonical_keys)
            for case_id, entries in reverse.items():
                reverse_index[case_id].extend(entries)
            dispositions.append(replace(cell, resolved_concurrency=Slot.of(conc)))
        else:
            step = StepSummary(
                cell_id=cell.cell_id, model_id=cell.model_id, sku=cell.sku, soc_arch=nominal[cell.sku].soc_arch,
                phase=cell.phase, seq_len=cell.seq_len, concurrency=memory.evaluated_concurrency, parallel_arm=cell.parallel_arm,
                num_dies=case.runtime.parallel.world_size, admissible=False, sim_step_us=Metric.not_applicable(), l_star_step_us=Metric.not_applicable(),
                active_weight_bytes=0, kv_read_bytes=0, new_kv_write_bytes=0,
                total_step_hbm_rw_bytes=0, total_step_cube_flops=0,
                model_mbu_pct=0.0, hbm_bus_util_pct=0.0, step_sim_mfu_pct=0.0,
            )
            dispositions.append(replace(
                cell, disposition="capacity_rejected", reason=memory.reason,
                resolved_concurrency=Slot.of(conc) if conc is not None else EMPTY_SLOT,
            ))
        steps.append(step)
        progress(index)
    return finalize_operator_matrix_manifest(
        spec=spec, nominal_specs=nominal, cliffs=tuple(cell.cliff for cell in cells),
        hbm_receipts=receipts, rows=rows, step_summaries=steps, reverse_index=reverse_index,
        canonical_keys=keys, cell_dispositions=dispositions,
    )


class _MatrixArguments(Protocol):
    admission_mode: SimulationAdmissionMode
    stdout_only: bool
    out_dir: str | Path | None
    plan_only: bool
    models: Sequence[str]
    skus: Sequence[str]
    phases: Sequence[str]
    seq_range: str
    concurrencies: Sequence[str]
    stages: Sequence[str]
    parallel_arms: Sequence[str]
    deployment_mode: str
    cliff_budget: int | None
    auto_cliffs: bool
    quant: str
    mtp_tokens: int
    mtp_accept: float | None
    ttft_slo_ms: float | None
    tpot_slo_ms: float | None
    cache_partition: CachePartition
    layers: int | None
    feature_track: str
    campaign: str | Path | None
    emit_bench_plan: str | Path | None
    include_fabric: bool
    tar_gz: bool


def _matrix_phase(value: str) -> Phase:
    from mindie_agent.sim.schema.common import ModelingError

    match value:
        case "prefill" | "decode" | "denoise_step" | "text_encode" | "vae_decode" | "vision_encode":
            return value
    raise ModelingError(f"phase_invalid:{value!r}")


def run_matrix_command(args: argparse.Namespace) -> dict[str, PlainJsonValue]:
    from mindie_agent.sim.schema.common import ModelingError

    options: _MatrixArguments = args
    stdout_only = options.stdout_only if "stdout_only" in args else False
    if options.out_dir is None and not (options.plan_only or stdout_only):
        raise ModelingError("--out-dir is required unless --plan-only is set")
    from mindie_agent.sim.export.matrix_projection import parse_seq_range
    from mindie_agent.sim.schema.bench_matrix import (
        DEFAULT_ANCHOR_LADDER,
        DEFAULT_CLIFF_BUDGET_PER_ARM,
        MatrixSpec,
    )

    models = _expand_models(options.models)
    skus = _split_csv_tokens(options.skus)
    phases = tuple(p.lower() for p in _split_csv_tokens(options.phases))
    seq_min, seq_max = parse_seq_range(options.seq_range)
    concurrencies = _parse_concurrencies(options.concurrencies)
    stages = _split_csv_tokens(options.stages) or ("before",)
    arms = _build_arm_specs(options.parallel_arms, deployment_mode=options.deployment_mode)
    cliff_budget = DEFAULT_CLIFF_BUDGET_PER_ARM if options.cliff_budget is None else options.cliff_budget
    if not skus:
        raise ModelingError("matrix_spec_models_and_skus_required")
    spec = MatrixSpec.create(
        models=models,
        skus=skus,
        phases=tuple(_matrix_phase(phase) for phase in phases),
        seq_min=seq_min,
        seq_max=seq_max,
        anchor_ladder=DEFAULT_ANCHOR_LADDER,
        auto_physical_cliffs=bool(options.auto_cliffs),
        cliff_budget_per_arm=int(cliff_budget),
        concurrencies=concurrencies,
        parallel_arms=arms,
        stages=stages,
        quant_policy=str(options.quant),
        mtp_proposal_tokens=int(options.mtp_tokens),
        mtp_acceptance_length=Slot.of(options.mtp_accept) if options.mtp_accept is not None else EMPTY_SLOT,
        deployment_mode=str(options.deployment_mode),
        ttft_slo_ms=Slot.of(options.ttft_slo_ms) if options.ttft_slo_ms is not None else EMPTY_SLOT,
        tpot_slo_ms=Slot.of(options.tpot_slo_ms) if options.tpot_slo_ms is not None else EMPTY_SLOT,
        cache_partition=options.cache_partition,
    )
    points = len({seq_min, seq_max, *(n for n in DEFAULT_ANCHOR_LADDER if seq_min <= n <= seq_max)})
    if options.auto_cliffs and seq_min < seq_max:
        points += cliff_budget
    count = len(models) * len(skus) * len(phases) * len(concurrencies) * len(stages) * max(1, len(arms)) * points
    with simulation_run(args, count, serial=True) as execution:
        from mindie_agent.sim.prediction.runtime.engine import check_active_deadline
        from mindie_agent.sim.public.reporting import (
            export_operator_matrix,
            prepare_operator_matrix_export,
        )

        cells, nominal = _plan_grid(
            spec, layers=options.layers, feature_track=options.feature_track, admission_mode=options.admission_mode,
        )
        count = len(cells)
        execution.heartbeat.update(0, count, execution.workers)
        manifest = _evaluate_grid(
            spec, cells, nominal, layers=options.layers, feature_track=options.feature_track, admission_mode=options.admission_mode,
            progress=lambda completed: execution.heartbeat.update(completed, count, execution.workers),
        )
        admitted = any(step.admissible for step in manifest.step_summaries)
        projection = prepare_operator_matrix_export(
            manifest,
            campaign=options.campaign,
            plan_only=bool(options.plan_only and admitted),
            emit_bench_plan=admitted and not stdout_only and options.emit_bench_plan is not None,
            include_fabric=bool(options.include_fabric and admitted),
            layers=options.layers,
            feature_track=str(options.feature_track), admission_mode=options.admission_mode,
        )
        check_active_deadline()
        if stdout_only:
            summary = replace(
                projection.summary, operator_curves_xlsx_path=None,
                operator_curves_csv_path=None, manifest_json_path=None,
            )
        else:
            summary = export_operator_matrix(
                projection, Path(options.out_dir or "matrix-plan"),
                emit_bench_plan_dir=options.emit_bench_plan, tar_gz=bool(options.tar_gz),
            )
    wire_summary = summary.to_dict()
    result: dict[str, PlainJsonValue] = {"status": "ok", **wire_summary}
    if not stdout_only:
        result["artifact_retention_class"] = "user_deliverable_immutable"
    if not admitted:
        result["status"] = "infeasible"
        result["hbm_feasible"] = False if summary.hbm_receipts else None
    return result


def matrix_main(argv: Sequence[str] | None = None, *, prog: str = "mindie sim matrix") -> int:
    """CLI process entrypoint for the operator matrix."""
    options = sys.argv[1:] if argv is None else argv
    return run_standalone(build_matrix_parser(prog=prog), options, run_matrix_command)


__all__ = [
    "build_matrix_parser",
    "enumerate_parallel_arms",
    "matrix_main",
]
