# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scenario composition and read-only projection of evaluated Sim reporting rows."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from sys import float_info
from typing import Protocol, TypeAlias, TypeGuard, get_args

from mindie_agent.contracts.ir.spine import Mode, Presence
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, scalar_present
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import HbmCapacityFailure, ServingDeliveryReceipt
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    JsonValue,
    WireEncoder,
    is_json_record,
    project_json,
)
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, StageBudgetRow
from mindie_agent.sim.schema.report import (
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
    DEPLOYMENT_MODE_LABELS,
    EXPORT_BUNDLE_V3_SCHEMA,
    NS_PER_MS,
    OperatorExportRow,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.report import (
    ExportBundle as ReportExportBundle,
)
from mindie_agent.sim.schema.scenario_contracts import (
    READY_STATE_SOURCES,
    ReadyStateSource,
)
from mindie_agent.sim.schema.stack_contracts import StackTrackSpec
from mindie_agent.sim.schema.step import NS_PER_SECOND, OpOccurrence, StepRequest

_CaseValue: TypeAlias = JsonTree
_CaseRecord: TypeAlias = dict[str, _CaseValue]


class _ExportPhase(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"
    DENOISE = "denoise_step"


class _Scope(StrEnum):
    BODY = "body"
    MODEL = "model"


class _SpecMethod(StrEnum):
    NONE = "none"
    EAGLE = "eagle"
    EAGLE3 = "eagle3"


class _ShippingBasis(StrEnum):
    VERIFIED = "verified_shipping"
    RANGE_INFERRED = "range_inferred_shipping"


class _SlaExemption(StrEnum):
    INAPPLICABLE = "INAPPLICABLE"
    UNCONSTRAINED = "UNCONSTRAINED"


def _is_ready_state_source(value: str) -> TypeGuard[ReadyStateSource]:
    return value in READY_STATE_SOURCES


@dataclass(frozen=True, slots=True)
class ExportBundle(ReportExportBundle):
    """Export wire projection with the sealed winner and challenger origins."""

    winner_origin_sha256: str = ""
    challenger_origin_sha256: str = ""
    resident_memory_ledger: ResidentMemoryLedger | None = None
    delivery: ServingDeliveryReceipt | None = None
    model_binding_sha256: str = ""
    checkpoint_sha256: str = ""
    evaluated_origins: tuple[EvaluatedOriginReceipt, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            **ReportExportBundle.wire_fields(self, encode),
            "winner_origin_sha256": encode(self.winner_origin_sha256),
            "challenger_origin_sha256": encode(self.challenger_origin_sha256),
            "resident_memory_ledger": encode(self.resident_memory_ledger),
            "delivery": encode(self.delivery),
            "model_binding_sha256": encode(self.model_binding_sha256),
            "checkpoint_sha256": encode(self.checkpoint_sha256),
        }


class _BundleReceipt(Protocol):
    @property
    def bundle(self) -> ReportExportBundle: ...


def project_feature_track_report(
    report: Mapping[str, _CaseValue], track: StackTrackSpec,
) -> _CaseRecord:
    """Preserve existing report evidence and fill gaps from active contract bindings."""
    active: dict[Hashable, _CaseRecord] = {}
    entries: _CaseValue = ()
    if "active_mechanisms" in report:
        entries = report["active_mechanisms"] or ()
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise TypeError("active_mechanisms: expected a sequence")
    for entry in entries:
        if not is_json_record(entry):
            raise TypeError("active_mechanisms: expected a mechanism record")
        mechanism_id = entry["id"]
        if not isinstance(mechanism_id, Hashable):
            raise TypeError("active_mechanisms: expected a hashable id")
        active[mechanism_id] = dict(entry)
    for binding in track.active_bindings:
        if binding.mechanism_id not in active:
            active[binding.mechanism_id] = {
                **binding.to_dict(), "id": binding.mechanism_id,
            }
    return {**report, "active_mechanisms": list(active.values())}


def resolve_hardware_alias(
    hardware: str, topology_preset: str | None = None,
) -> tuple[str, str | None]:
    """Expand CLI hardware/pod aliases via ``backends.ascend.resolve_ascend_sku``."""
    from mindie_agent.sim.backends.ascend import resolve_ascend_sku

    raw = str(hardware or "").strip()
    sku, preset_slot = resolve_ascend_sku(raw)
    resolved_preset = topology_preset if topology_preset is not None else (
        preset_slot.value if preset_slot.present else None
    )
    return sku, resolved_preset


def _resolve_export_phase(
    phase: str | None, mode: str | None, *,
    ttft_slo_ms: float | None, tpot_slo_ms: float | None,
) -> _ExportPhase:
    label = str(phase or "").strip().lower()
    try:
        requested = _ExportPhase(label) if label else None
    except ValueError as exc:
        raise ModelingError(f"invalid_export_phase:{phase!r}") from exc
    if requested is _ExportPhase.DENOISE and mode not in (None, Mode.COLOCATED.value):
        raise ModelingError(f"denoise_step_requires_colocated_export:{mode}")
    if mode == Mode.DECODE.value:
        if ttft_slo_ms is not None:
            raise ModelingError("pd_decode_forbids_ttft_slo_ms")
        if requested is _ExportPhase.PREFILL:
            raise ModelingError("pd_decode_forbids_prefill_phase")
        return _ExportPhase.DECODE
    if mode == Mode.PREFILL.value:
        if tpot_slo_ms is not None:
            raise ModelingError("pd_prefill_forbids_tpot_slo_ms")
        if requested is _ExportPhase.DECODE:
            raise ModelingError("pd_prefill_forbids_decode_phase")
        return _ExportPhase.PREFILL
    return requested or _ExportPhase.DECODE


def compose_export_case(
    model: str | Path | Mapping[str, _CaseValue],
    hardware: str,
    *,
    topology_preset: str | None = None,
    dp: int = 1,
    tp: int = 1,
    dcp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    prompt_tokens: int = DEFAULT_SCENARIO_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_SCENARIO_OUTPUT_TOKENS,
    concurrency: int = 1,
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    mtp_proposal_tokens: int = 0,
    mtp_acceptance_length: float = 1.0,
    spec_method: str | None = None,
    feature_track: str = "shipping",
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    engram_cpu_offload: bool | None = None,
    deployment_mode: str | None = None,
    runtime_stack: str | Path | Mapping[str, _CaseValue] | None = None,
    phase: str | None = None,
    ready_state_source: str = "pre_populated_hbm",
    exclude_optimizations: Sequence[str] = (),
    role: str | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    enable_chunked_prefill: bool | None = None,
    max_model_len: int | None = None,
    prefix_tokens: int | None = None,
    local_tp_axes: Mapping[str, int] | None = None,
    diffusion_options: Mapping[str, _CaseValue] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> tuple[_CaseRecord, StepRequest]:
    """Compose a 4-mode validated scenario returning ``(case_dict, StepRequest)``."""
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.spec import (
        UNSET,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        RuntimeEnv,
        SimulationSpec,
        SpeculationSpec,
        WorkloadSpec,
    )
    from mindie_agent.sim.spec.overrides import Maybe
    from mindie_agent.sim.spec.types import (
        FeatureTrackKind,
        InlineModelConfig,
        SpeculationMethod,
        WorkloadRole,
    )

    del exclude_optimizations, diffusion_options
    if not _is_ready_state_source(ready_state_source):
        raise ModelingError(f"invalid_ready_state_source:{ready_state_source!r}")
    sku, resolved_preset = resolve_hardware_alias(hardware, topology_preset)
    eff_mode = deployment_mode or role or "colocated"
    resolved_phase = _resolve_export_phase(
        phase, eff_mode if eff_mode in {Mode.COLOCATED, Mode.PREFILL, Mode.DECODE} else None,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
    )
    inline_model: Maybe[InlineModelConfig] = UNSET
    if isinstance(model, (str, Path)):
        model_key = str(model)
    else:
        reference = next((model[key] for key in ("catalog_key", "model") if key in model), None)
        if isinstance(reference, str) and reference:
            model_key = reference
        else:
            payload: _CaseValue = model
            if "hf_config" in model:
                payload = model["hf_config"]
            if not is_json_record(payload):
                raise ModelingError("export_requires_model_config")
            inline_model = InlineModelConfig.from_mapping(payload)
            model_key = inline_model.name
    # EP and DCP are communicator subgroups of the TP/DP/PCP world.
    num_devices = dp * tp * pp * pcp
    methods: tuple[SpeculationMethod, ...] = get_args(SpeculationMethod)
    tracks: tuple[FeatureTrackKind, ...] = get_args(FeatureTrackKind)
    method = _SpecMethod.EAGLE3 if spec_method == _SpecMethod.EAGLE else spec_method
    spec_method_norm: SpeculationMethod = next((item for item in methods if item == method), "none")
    track_norm: FeatureTrackKind = next((item for item in tracks if item == feature_track), "shipping")
    wl_role: WorkloadRole = next((item.value for item in Mode if item == eff_mode), "colocated")
    stack_str = runtime_stack if isinstance(runtime_stack, str) else UNSET
    scoped = tuple(sorted((k, int(v)) for k, v in local_tp_axes.items())) if local_tp_axes else UNSET
    spec = SimulationSpec(
        model=model_key, model_config=inline_model,
        hardware=HardwareTarget(
            sku=sku,
            num_devices=num_devices,
            topology_preset=resolved_preset if resolved_preset is not None else UNSET,
        ),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp, scoped_tp=scoped),
        env=RuntimeEnv(stack=stack_str),
        opt=OptimizationSpec(
            quant=quant if quant is not None else UNSET,
            kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
            indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
            engram_cpu_offload=engram_cpu_offload if engram_cpu_offload is not None else UNSET,
            feature_track=track_norm,
        ),
        speculation=SpeculationSpec(
            method=spec_method_norm,
            proposal_tokens=mtp_proposal_tokens if mtp_proposal_tokens > 0 else UNSET,
            acceptance_length=mtp_acceptance_length if mtp_proposal_tokens > 0 else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            ttft_slo_ms=ttft_slo_ms if ttft_slo_ms is not None else UNSET,
            tpot_slo_ms=tpot_slo_ms if tpot_slo_ms is not None else UNSET,
            role=wl_role,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
            max_num_batched_tokens=max_num_batched_tokens if max_num_batched_tokens is not None else UNSET,
            chunked_prefill=enable_chunked_prefill if enable_chunked_prefill is not None else UNSET,
            max_model_len=max_model_len if max_model_len is not None else UNSET,
            prefix_tokens=prefix_tokens if prefix_tokens is not None else UNSET,
        ),
        admission_tier=(
            "certified_shipping"
            if admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
            else "structural_probe"
        ),
    )
    scenario = resolve_scenario(
        spec,
        enforce_production_admission=(admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING),
    )
    tokens = prompt_tokens if resolved_phase is _ExportPhase.PREFILL else 1
    context = 0 if resolved_phase is _ExportPhase.PREFILL else prompt_tokens
    step_req = StepRequest(
        phase=resolved_phase.value,
        tokens=tokens,
        context=context,
        sequences=concurrency,
        scope="model",
        admission_mode=admission_mode,
    )
    case_record: _CaseRecord = {
        "model": scenario.model_spec.name,
        "hardware": sku,
        "deployment_mode": eff_mode,
        "ready_state_source": ready_state_source,
        "spec_digest": scenario.spec_digest,
        "resolved_digest": scenario.resolved_digest,
        "parallel": {"dp": dp, "tp": tp, "ep": ep, "pp": pp, "pcp": pcp, "dcp": dcp},
        "workload": {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "concurrency": concurrency,
        },
    }
    return case_record, step_req


def _memory_ledger_from_origin(
    receipt: EvaluatedOriginReceipt,
    request: StepRequest,
    *,
    model_name: str,
    sku: str,
) -> MemoryCalculatorLedger:
    mem = receipt.memory
    total_dies = max(1, receipt.summary.allocated_dies or receipt.summary.used_dies or 1)
    seqs = request.sequences if isinstance(request.sequences, int) else sum(request.sequences)
    stage_row = StageBudgetRow(
        stage=0,
        owned_layers=1,
        weight_payload_bytes=float(mem.weights_bytes),
        weight_scale_aux_bytes=0.0,
        engram_ple_hbm_bytes=0.0,
        engram_ple_host_bytes=float(mem.engram_host_dram_bytes),
        cache_bytes=float(mem.kv_cache_bytes),
        workspace_peak_bytes=float(mem.workspace_bytes),
        reserve_bytes=float(mem.persistent_buffers_bytes),
        total_hbm_bytes=float(mem.total_used_bytes),
        usable_hbm_budget_bytes=float(mem.usable_hbm_budget_bytes),
        headroom_bytes=float(mem.headroom_bytes),
        fits_hbm=mem.fits_hbm,
        comm_buffer_bytes=mem.comm_buffer_bytes,
        allocator_fragmentation_bytes=mem.allocator_fragmentation_bytes,
        load_peak_hbm_bytes=mem.load_peak_hbm_bytes,
        offload_ssd_bytes=mem.offload_ssd_bytes,
        recurrent_snapshot_hbm_bytes=mem.recurrent_and_spec_state_bytes,
    )
    util = (
        mem.usable_hbm_budget_bytes / mem.installed_hbm_bytes
        if mem.installed_hbm_bytes > 0
        else 0.9
    )
    return MemoryCalculatorLedger(
        model_name=model_name,
        hardware_sku=sku,
        phase=request.phase,
        weight_quant=receipt.five_tuple_key.value.effective_quant_class if receipt.five_tuple_key.present else "bf16",
        cache_dtype="bf16",
        engram_host_offload=mem.engram_host_dram_bytes > 0,
        dp=1, tp=total_dies, ep=1, pp=1, dcp=1, pcp=1, local_tp=total_dies, shared_tp=total_dies,
        total_dies=total_dies,
        seq_len=max(1, request.context + request.tokens),
        concurrency=max(1, seqs),
        block_size=128,
        spec_tokens=0,
        local_cache_tokens=max(1, request.context + request.tokens),
        die_hbm_capacity_bytes=float(mem.installed_hbm_bytes),
        gpu_memory_utilization=util,
        usable_hbm_bytes=float(mem.usable_hbm_budget_bytes),
        weight_rows=(),
        cache_rows=(),
        stage_budgets=(stage_row,),
        max_stage_hbm_bytes=float(mem.total_used_bytes),
        max_stage_host_offload_bytes=float(mem.engram_host_dram_bytes + mem.offload_host_dram_bytes),
        fits_hbm=mem.fits_hbm,
        sim_memory_weight_bytes_by_stage=(float(mem.weights_bytes),),
        sim_memory_cache_bytes_by_stage=(float(mem.kv_cache_bytes),),
        weight_footprint_per_die_bytes=float(mem.weights_bytes),
    )


def _origin_winner_key(receipt: EvaluatedOriginReceipt) -> tuple[int, str]:
    return (receipt.summary.step_span_ns, receipt.physical_plan_sha256)


def _operator_rows(winner: EvaluatedOriginReceipt, plan: PhysicalKernelPlan) -> tuple[OperatorExportRow, ...]:
    """Join port and ABI evidence only within one replica, stage, rank and operator."""
    by_key = {op.occurrence_key: op for _, group in plan.kernels_by_rank for op in group}
    if len(by_key) != sum(len(group) for _, group in plan.kernels_by_rank):
        raise ModelingError("export_plan_duplicate_occurrence")
    rows: list[OperatorExportRow] = []
    for idx, k in enumerate(winner.kernels):
        physical = by_key.pop(k.occurrence_key, None)
        if physical is None:
            raise ModelingError(f"export_winner_unmatched_occurrence:{k.occurrence_key}")
        port = physical.output_ports[0] if physical.output_ports else None
        work = k.issued_work.value if k.issued_work.present else None
        rows.append(OperatorExportRow(
            ordinal=idx,
            occurrence=OpOccurrence.from_rank_key(k.occurrence_key),
            op_id=k.occurrence_key[-1],
            layer=EMPTY_SLOT,
            layer_label=f"s{k.occurrence_key[1]}",
            submodule=k.family,
            family=k.family,
            recipe=k.implementation_id or k.aclnn_symbol,
            implementation=k.aclnn_symbol,
            stream=f"stream_{k.stream_id}",
            stream_index=k.stream_id,
            task_type=k.core_type,
            shape=port.logical_shape if port is not None else (),
            dtype=port.dtype.value if port is not None else "",
            physical_kernel=Slot.of(physical),
            abi_invocation=k.abi_invocation,
            microarch=k.microarch,
            pipeline_schedule=k.pipeline_schedule,
            is_shipping_abi=bool(
                physical.abi_binding.abi_available
                and physical.abi_binding.abi_verification_basis in tuple(_ShippingBasis)
            ),
            dur_ns=k.duration_ns,
            exposed_ns=k.exposed_ns,
            exposed_dur_us=k.exposed_us,
            l_star_ns=round(k.l_star_us * 1_000),
            predecessors=(),
            start_us=k.start_us,
            end_us=k.start_us + k.duration_us,
            dur_us=k.duration_us,
            flops=k.compute_ops,
            vector_ops=k.vector_ops,
            hbm_read_bytes=float(k.hbm_read_bytes),
            hbm_write_bytes=float(k.hbm_write_bytes),
            hbm_total_bytes=float(k.hbm_total_bytes),
            mte2_bytes=work.mte2_aic_bytes + work.mte2_aiv_bytes if work is not None else 0.0,
            mte3_bytes=work.mte3_bytes if work is not None else 0.0,
            fixpipe_bytes=work.fixpipe_bytes if work is not None else 0.0,
            link_bytes=float(k.link_bytes),
            l2_hit_pct=(
                100.0 * k.l2_hit_bytes / k.hbm_total_bytes if k.hbm_total_bytes > 0 else 0.0
            ),
            dominant_bound=k.bound_type,
            l_star_lean_us=k.l_star_us,
            gap_us=k.gap_vs_l_star_us,
            gap_ratio=k.gap_ratio,
            gap_radar_rank=0,
            roofline_efficiency=Metric.present(k.roofline_efficiency),
            absorbed_source_ops=(),
        ))
    if winner.scope == _Scope.MODEL.value and by_key:
        raise ModelingError(f"export_winner_missing_occurrence:{next(iter(by_key))}")
    return tuple(rows)


def _checked_sequences(winner: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, request: StepRequest) -> int:
    """Reject labels or placement from another step before projecting the sealed costs."""
    if winner.scope != request.scope or winner.admission_mode != request.admission_mode:
        raise ModelingError("export_winner_request_scope_or_admission_mismatch")
    if not plan.replay_context.present:
        raise ModelingError("export_winner_replay_context_required")
    replay = plan.replay_context.value
    sequences = request.sequences
    count = sequences if isinstance(sequences, int) else sum(sequences)
    if (request.phase, request.tokens, request.context, count) != (
        replay.logical_phase, replay.prompt_tokens, replay.context_tokens, replay.batch_size,
    ):
        raise ModelingError("export_winner_request_geometry_mismatch")
    if isinstance(sequences, tuple) and sequences != tuple(len(views) for _, views in plan.requests_by_replica):
        raise ModelingError("export_winner_replica_counts_mismatch")

    # RequestView and ReplayRequestView have distinct types but identical wire fields.
    # Placement is ordered per replica. The global list can be interleaved across replicas.
    if request.requests_by_replica or request.requests:
        planned = tuple(
            (replica, tuple(canonical_sha256(view.canonical_fields(project_json)) for view in views))
            for replica, views in plan.requests_by_replica
        )
        if request.requests_by_replica:
            supplied = tuple(
                (replica, tuple(canonical_sha256(view.canonical_fields(project_json)) for view in views))
                for replica, views in request.requests_by_replica
            )
            if supplied != planned:
                raise ModelingError("export_winner_request_placement_mismatch")
        if request.requests and Counter(
            canonical_sha256(view.canonical_fields(project_json)) for view in request.requests
        ) != Counter(key for _, keys in planned for key in keys):
            raise ModelingError("export_winner_request_views_mismatch")
    return count


def project_sealed_winner(
    receipt: EvaluatedOriginReceipt,
    plan: PhysicalKernelPlan,
    request: StepRequest,
    *,
    origins: tuple[EvaluatedOriginReceipt, ...] = (),
    deployment_mode: str = "colocated",
    prompt_tokens: int | None = None,
    output_tokens: int = DEFAULT_SCENARIO_OUTPUT_TOKENS,
    model_name: str = "",
) -> ExportBundle:
    """Project a sealed ``ExportBundle`` directly from evaluated origin receipt(s) (read-only L6)."""
    candidates = origins if origins else (receipt,)
    winner = min(candidates, key=_origin_winner_key)
    if winner.physical_plan_sha256 != plan.physical_plan_sha256:
        raise ModelingError("export_winner_physical_plan_mismatch")
    if winner.resolved_deployment_sha256 != plan.resolved_deployment_sha256:
        raise ModelingError("export_winner_deployment_mismatch")
    if winner.workload_binding_sha256 != plan.workload_binding_sha256:
        raise ModelingError("export_winner_workload_mismatch")
    summary = winner.summary
    ns_per_us = 1_000
    step_span_ns = summary.step_span_ns if summary.step_span_ns > 0 else round(summary.step_span_us * ns_per_us)
    step_span_us = step_span_ns / ns_per_us
    step_ms = step_span_ns / NS_PER_MS
    l_star_ns = round(summary.l_star_step_us * ns_per_us)
    allocated = summary.allocated_dies
    used = summary.used_dies
    cluster = summary.effective_tokens_per_step / (step_span_ns / NS_PER_SECOND) if step_span_ns else 0.0
    per_die = cluster / allocated if allocated else 0.0
    per_used = cluster / used if used else 0.0
    resolved_model = (
        winner.five_tuple_key.value.family
        if winner.five_tuple_key.present
        else (model_name or plan.logical_graph_sha256)
    )
    sku = winner.hardware_env.canonical_sku
    seqs = _checked_sequences(winner, plan, request)
    exp_cube_ns = round(summary.exposed_cube_us * ns_per_us)
    exp_vec_ns = round(summary.exposed_vector_us * ns_per_us)
    exp_hbm_ns = round(summary.exposed_hbm_us * ns_per_us)
    exp_comm_ns = round(summary.exposed_comm_us * ns_per_us)
    exp_aicpu_ns = round(summary.exposed_aicpu_us * ns_per_us)
    exp_host_ns = round(summary.exposed_host_bubble_us * ns_per_us)
    kpis = StepKpiReceipt(
        step_span_ns=step_span_ns,
        idle_or_wait_ns=summary.idle_or_wait_ns,
        step_l_star_ns=l_star_ns,
        step_conservation_err_ns=summary.step_conservation_err_ns,
        waterfall_residual_ns=Metric.present(0),
        allocated_dies=allocated,
        used_dies=used,
        exposed_cube_ns=exp_cube_ns,
        exposed_vector_ns=exp_vec_ns,
        exposed_hbm_ns=exp_hbm_ns,
        exposed_comm_ns=exp_comm_ns,
        exposed_aicpu_ns=exp_aicpu_ns,
        exposed_host_bubble_ns=exp_host_ns,
        goodput_cluster_tps=Metric.present(cluster),
        goodput_tps_per_allocated_die=Metric.present(per_die) if allocated else Metric.unobserved(),
        goodput_tps_per_used_die=Metric.present(per_used) if used else Metric.unobserved(),
        step_latency_ms=Metric.present(step_ms),
        tpot_mean_ctx_ms=summary.tpot_ms,
        ttft_p50_ms=summary.ttft_ms,
        ttft_p95_ms=summary.ttft_ms,
        ttft_p99_ms=summary.ttft_ms,
        cube_mfu_pct=Metric.present(summary.mfu * 100.0),
        vec_mfu_pct=Metric.present(summary.vec_mfu * 100.0),
        hbm_mbu_pct=Metric.present(summary.mbu * 100.0),
        hbm_read_mbu_pct=Metric.present(summary.read_mbu * 100.0),
        hbm_write_mbu_pct=Metric.present(summary.write_mbu * 100.0),
        active_span_us=Metric.present(summary.active_span_us),
        bubble_ratio=Metric.present(summary.bubble_ratio),
        obs_wall=summary.obs_wall,
    )
    rows = _operator_rows(winner, plan)
    mem_ledger = _memory_ledger_from_origin(winner, request, model_name=resolved_model, sku=sku)
    eff_config: dict[str, JsonValue] = {
        "provenance_tier": winner.provenance_tier.value,
        "admission_mode": winner.admission_mode.value,
        "scope_sha256": winner.scope_sha256,
        "ledger_sha256": winner.ledger_sha256,
    }
    cap_mode = (
        winner.step_capture_summary.value.capture_mode
        if winner.step_capture_summary.present
        else "full"
    )
    spec_method = ""
    spec_proposals = 0
    avg_accepted = 1.0
    if plan.replay_context.present and plan.replay_context.value.speculative.method != _SpecMethod.NONE.value:
        sp = plan.replay_context.value.speculative
        spec_method = sp.method
        spec_proposals = sp.num_speculative_tokens
        avg_accepted = float(sp.accepted_tokens_expected)
    elif plan.feature_plan.present and plan.feature_plan.value.speculative.method not in {"", _SpecMethod.NONE.value}:
        sf = plan.feature_plan.value.speculative
        spec_method = sf.method
        spec_proposals = sf.num_speculative_tokens
    mode_label = deployment_mode
    if deployment_mode in DEPLOYMENT_MODE_LABELS:
        mode_label = DEPLOYMENT_MODE_LABELS[deployment_mode]
    bundle = ExportBundle(
        schema=EXPORT_BUNDLE_V3_SCHEMA,
        model_name=resolved_model,
        hardware_sku=sku,
        phase=request.phase,
        scope=request.scope,
        graph_id=winner.physical_plan_sha256,
        tokens_per_seq=int(request.tokens),
        context_tokens=int(request.context),
        sequences=seqs,
        step_span_us=step_span_us,
        operator_sum_us=sum(k.duration_us for k in winner.kernels),
        step_l_star_lean_us=summary.l_star_step_us,
        step_certificate_valid=True,
        step_tight_resources=(),
        throughput_tokens_per_s=cluster,
        throughput_per_die_tokens_per_s=per_die,
        network_cube_mfu=summary.mfu * 100.0,
        network_vec_mfu=summary.vec_mfu * 100.0,
        network_mbu=summary.mbu * 100.0,
        network_link_util=summary.link_util * 100.0,
        network_roofline_efficiency=summary.overlap_efficiency * 100.0,
        exposed_breakdown_us={
            "cube": summary.exposed_cube_us,
            "vector": summary.exposed_vector_us,
            "hbm": summary.exposed_hbm_us,
            "comm": summary.exposed_comm_us,
            "aicpu": summary.exposed_aicpu_us,
            "host_bubble": summary.exposed_host_bubble_us,
        },
        bottleneck_mix={},
        hardware_peaks={"hbm_peak_gbps": winner.hardware_env.hbm_peak_gbps},
        operators=rows,
        pipelines=(),
        gap_radar=(),
        memory_ledger=mem_ledger,
        graph_capture_mode=cap_mode,
        deployment_mode=mode_label,
        prompt_tokens=prompt_tokens if prompt_tokens is not None else max(1, request.context + request.tokens),
        output_tokens=output_tokens,
        deployment_total_dies=allocated,
        spec_method=spec_method,
        spec_proposals=spec_proposals,
        avg_accepted_tokens=avg_accepted,
        effective_config=eff_config,
        step_span_ns=step_span_ns,
        idle_or_wait_ns=summary.idle_or_wait_ns,
        step_l_star_ns=l_star_ns,
        stack_label=plan.stack_id,
        origin_receipt_sha256=winner.receipt_sha256,
        resolved_deployment_sha256=winner.resolved_deployment_sha256,
        workload_binding_sha256=winner.workload_binding_sha256,
        kpi_receipt=Slot.of(kpis),
        stream_sync_edges=winner.stream_sync_edges,
        layer_deltas=winner.layer_occurrence_deltas,
        per_die_metrics=summary.per_die,
        step_capture_summary=winner.step_capture_summary,
        non_kernel_ledger=winner.non_kernel_ledger,
        accuracy_verdict=winner.accuracy_verdict,
        feature_receipt=winner.feature_receipt,
        subgraph_conservation=winner.subgraph_conservation,
        winner_origin_sha256=winner.receipt_sha256,
        resident_memory_ledger=winner.memory.ledger.value if winner.memory.ledger.present else None,
        evaluated_origins=candidates,
    )
    return seal_delivery(bundle)


def project_bundle(receipt: _BundleReceipt) -> ReportExportBundle:
    """Project v3 provenance from the sealed export rows."""
    bundle = receipt.bundle
    if isinstance(bundle, ExportBundle):
        return seal_delivery(bundle)
    if not bundle.kpi_receipt.present:
        return bundle
    decision = bundle.comparison_decision
    return seal_delivery(_surface_bundle(
        bundle, schema=EXPORT_BUNDLE_V3_SCHEMA,
        winner_origin_sha256=decision.value.winner_origin_sha256 if decision.present else bundle.origin_receipt_sha256,
        challenger_origin_sha256=decision.value.challenger_origin_sha256 if decision.present else "",
    ))


def _surface_bundle(
    bundle: ReportExportBundle, *, schema: str, winner_origin_sha256: str = "", challenger_origin_sha256: str = "",
) -> ExportBundle:
    """Promote a report bundle without serializing or copying its evidence."""
    return ExportBundle(
        schema=schema,
        model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku,
        phase=bundle.phase,
        scope=bundle.scope,
        graph_id=bundle.graph_id,
        tokens_per_seq=bundle.tokens_per_seq,
        context_tokens=bundle.context_tokens,
        sequences=bundle.sequences,
        step_span_us=bundle.step_span_us,
        operator_sum_us=bundle.operator_sum_us,
        step_l_star_lean_us=bundle.step_l_star_lean_us,
        step_certificate_valid=bundle.step_certificate_valid,
        step_tight_resources=bundle.step_tight_resources,
        throughput_tokens_per_s=bundle.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=bundle.throughput_per_die_tokens_per_s,
        network_cube_mfu=bundle.network_cube_mfu,
        network_vec_mfu=bundle.network_vec_mfu,
        network_mbu=bundle.network_mbu,
        network_link_util=bundle.network_link_util,
        network_roofline_efficiency=bundle.network_roofline_efficiency,
        exposed_breakdown_us=bundle.exposed_breakdown_us,
        bottleneck_mix=bundle.bottleneck_mix,
        hardware_peaks=bundle.hardware_peaks,
        operators=bundle.operators,
        pipelines=bundle.pipelines,
        gap_radar=bundle.gap_radar,
        memory_ledger=bundle.memory_ledger,
        reconciliation=bundle.reconciliation,
        archetypes=bundle.archetypes,
        full_trace_schedule=bundle.full_trace_schedule,
        total_target_layers=bundle.total_target_layers,
        total_draft_layers=bundle.total_draft_layers,
        graph_capture_mode=bundle.graph_capture_mode,
        feature_track=bundle.feature_track,
        hardware_die_summary=bundle.hardware_die_summary,
        topology_preset=bundle.topology_preset,
        deployment_mode=bundle.deployment_mode,
        prompt_tokens=bundle.prompt_tokens,
        output_tokens=bundle.output_tokens,
        tpot_slo_ms=bundle.tpot_slo_ms,
        ttft_slo_ms=bundle.ttft_slo_ms,
        spec_method=bundle.spec_method,
        spec_proposals=bundle.spec_proposals,
        avg_accepted_tokens=bundle.avg_accepted_tokens,
        sequence_parallel=bundle.sequence_parallel,
        target_envelope_applied=bundle.target_envelope_applied,
        parallelism_codesign_note=bundle.parallelism_codesign_note,
        n_tok_per_die=bundle.n_tok_per_die,
        us_per_tok_die=bundle.us_per_tok_die,
        sla_regime=bundle.sla_regime,
        sla_slack_ms=bundle.sla_slack_ms,
        semantic_audit_triggers=bundle.semantic_audit_triggers,
        macro_wall_trigger=bundle.macro_wall_trigger,
        recommended_checkpoint=bundle.recommended_checkpoint,
        va_serving_rules_summary=bundle.va_serving_rules_summary,
        analysis_mode=bundle.analysis_mode,
        binding_state=bundle.binding_state,
        has_unbound_formula_ops=bundle.has_unbound_formula_ops,
        handoff_tpot_ms=bundle.handoff_tpot_ms,
        cluster_concurrency=bundle.cluster_concurrency,
        deployment_total_dies=bundle.deployment_total_dies,
        pd_pool_summary=bundle.pd_pool_summary,
        calibration_basis=bundle.calibration_basis,
        applied_edit_receipts=bundle.applied_edit_receipts,
        effective_config=bundle.effective_config,
        serve_script_supplied=bundle.serve_script_supplied,
        per_layer_timings=bundle.per_layer_timings,
        stage_waterfall=bundle.stage_waterfall,
        step_span_ns=bundle.step_span_ns,
        modeling_report=bundle.modeling_report,
        idle_or_wait_ns=bundle.idle_or_wait_ns,
        step_l_star_ns=bundle.step_l_star_ns,
        case_digest=bundle.case_digest,
        execution_key_sha256=bundle.execution_key_sha256,
        engine_step_receipt=bundle.engine_step_receipt,
        reverted_to_native_baseline=bundle.reverted_to_native_baseline,
        host_launch_us=bundle.host_launch_us,
        graph_launch_us=bundle.graph_launch_us,
        h2d_startup_us=bundle.h2d_startup_us,
        dual_track_bounds=bundle.dual_track_bounds,
        stack_label=bundle.stack_label,
        origin_receipt_sha256=bundle.origin_receipt_sha256,
        resolved_deployment_sha256=bundle.resolved_deployment_sha256,
        workload_binding_sha256=bundle.workload_binding_sha256,
        representative_detail_ref=bundle.representative_detail_ref,
        kpi_receipt=bundle.kpi_receipt,
        sla_ramp=bundle.sla_ramp,
        workload_distribution=bundle.workload_distribution,
        variable_length_tax=bundle.variable_length_tax,
        feature_viabilities=bundle.feature_viabilities,
        framework_capability_gaps=bundle.framework_capability_gaps,
        kernel_design_cards=bundle.kernel_design_cards,
        graph_segments=bundle.graph_segments,
        subgraph_region_summaries=bundle.subgraph_region_summaries,
        stream_tracks=bundle.stream_tracks,
        stream_sync_edges=bundle.stream_sync_edges,
        layer_deltas=bundle.layer_deltas,
        per_die_metrics=bundle.per_die_metrics,
        step_capture_summary=bundle.step_capture_summary,
        non_kernel_ledger=bundle.non_kernel_ledger,
        non_kernel_ledger_ref=bundle.non_kernel_ledger_ref,
        accuracy_verdict=bundle.accuracy_verdict,
        dit_schedule_summary=bundle.dit_schedule_summary,
        comparison_decision=bundle.comparison_decision,
        infeasible_receipt=bundle.infeasible_receipt,
        repro_argv=bundle.repro_argv,
        repro_cmd=bundle.repro_cmd,
        repro_status=bundle.repro_status,
        trace_pipe_detail_mode=bundle.trace_pipe_detail_mode,
        sharding_summary=bundle.sharding_summary,
        cache_abi_summary=bundle.cache_abi_summary,
        feature_receipt=bundle.feature_receipt,
        subgraph_conservation=bundle.subgraph_conservation,
        winner_origin_sha256=winner_origin_sha256,
        challenger_origin_sha256=challenger_origin_sha256,
    )


def capacity_failures(bundle: ReportExportBundle, role: str) -> tuple[HbmCapacityFailure, ...]:
    memory = bundle.memory_ledger
    if isinstance(bundle, ExportBundle) and bundle.resident_memory_ledger is not None:
        rank_failures = tuple(HbmCapacityFailure(
            role, Slot.of(die.rank), die.stage, die.installed_hbm_bytes, die.usable_hbm_budget_bytes,
            die.total_used_bytes, die.load_peak_bytes,
        ) for die in bundle.resident_memory_ledger.dies if not die.fits_hbm)
        if rank_failures:
            return rank_failures
    return tuple(HbmCapacityFailure(
        role, EMPTY_SLOT, stage.stage, round(memory.die_hbm_capacity_bytes), round(stage.usable_hbm_budget_bytes),
        round(stage.total_hbm_bytes), round(stage.load_peak_hbm_bytes),
    ) for stage in memory.stage_budgets if not stage.fits_hbm
        or max(stage.total_hbm_bytes, stage.load_peak_hbm_bytes) > stage.usable_hbm_budget_bytes)


def seal_delivery(bundle: ExportBundle) -> ExportBundle:
    """Project generated-token delivery and HBM admission over the evaluated step."""
    if bundle.delivery is not None or not bundle.kpi_receipt.present:
        return bundle
    kpis = bundle.kpi_receipt.value
    role = bundle.representative_detail_ref.value.role if bundle.representative_detail_ref.present else next(
        (mode.value for mode in (Mode.PREFILL, Mode.DECODE) if DEPLOYMENT_MODE_LABELS[mode.value] == bundle.deployment_mode),
        Mode.COLOCATED.value,
    )
    if role == Mode.PREFILL.value and bundle.ttft_slo_ms.present and bundle.ttft_slo_ms.value == float_info.max:
        kpis = _without_sla(kpis)
        bundle = replace(bundle, ttft_slo_ms=EMPTY_SLOT)
    failures = capacity_failures(bundle, role)
    feasible = bundle.memory_ledger.fits_hbm and not failures
    prefill = bundle.phase == _ExportPhase.PREFILL.value
    input_tps = (kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == Presence.PRESENT.value else None) if prefill else None
    goodput = kpis.goodput_cluster_tps
    window_scope = "evaluated_step"
    if prefill and goodput.status == Presence.PRESENT.value and bundle.tokens_per_seq > 0:
        # The evaluator counts processed prefill tokens. A completed prefill can commit
        # only the first generated token per sequence within this window.
        completes_prompt = bundle.context_tokens + bundle.tokens_per_seq >= bundle.prompt_tokens
        goodput = Metric.present(
            goodput.value / bundle.tokens_per_seq if completes_prompt and bundle.scope == _Scope.MODEL.value else 0.0
        )
        if completes_prompt and bundle.output_tokens == 1 and role == Mode.COLOCATED.value:
            window_scope = "one_token_completion"
    inapplicable_tpot = bundle.output_tokens == 1 and role not in {_ExportPhase.DECODE.value, Mode.DECODE.value}
    if not feasible:
        kpis = _gate_hbm_delivery(kpis)
        goodput = kpis.goodput_cluster_tps
        window_scope = "counterfactual_diagnostic"
    if inapplicable_tpot:
        kpis = replace(
            kpis, tpot_mean_ctx_ms=Metric.not_applicable(), tpot_tail_ctx_ms=Metric.not_applicable(),
            first_itl_ms=Metric.not_applicable(),
        )
    cluster = goodput.value if goodput.status == Presence.PRESENT.value else None
    per_die = kpis.goodput_tps_per_allocated_die.value if kpis.goodput_tps_per_allocated_die.status == Presence.PRESENT.value else None
    per_used = kpis.goodput_tps_per_used_die.value if kpis.goodput_tps_per_used_die.status == Presence.PRESENT.value else None
    if cluster is not None:
        per_die = cluster / kpis.allocated_dies if kpis.allocated_dies else None
        per_used = cluster / kpis.used_dies if kpis.used_dies else None
    original = kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == Presence.PRESENT.value else None
    per_node = kpis.goodput_tps_per_node.value if kpis.goodput_tps_per_node.status == Presence.PRESENT.value else None
    if per_node is not None and original and cluster is not None:
        per_node *= cluster / original
    kpis = replace(
        kpis,
        goodput_cluster_tps=goodput,
        goodput_tps_per_allocated_die=Metric.present(per_die) if per_die is not None else kpis.goodput_tps_per_allocated_die,
        goodput_tps_per_used_die=Metric.present(per_used) if per_used is not None else kpis.goodput_tps_per_used_die,
        goodput_tps_per_node=Metric.present(per_node) if per_node is not None else kpis.goodput_tps_per_node,
    )
    input_rate = (scalar_present(input_tps) if input_tps is not None
                  else Metric.unobserved() if prefill else Metric.not_applicable())
    serving_rate = (scalar_present(per_die) if per_die is not None
                    else Metric.unobserved() if kpis.allocated_dies else Metric.not_applicable())
    passing_tps = kpis.passing_output_tps_per_allocated_die.value if kpis.passing_output_tps_per_allocated_die.status == Presence.PRESENT.value else None
    if passing_tps is not None:
        passing_rate = scalar_present(passing_tps)
    elif not feasible or kpis.sla_verdict in tuple(_SlaExemption):
        passing_rate = Metric.not_applicable()
    else:
        passing_rate = Metric.unobserved()
    return replace(
        bundle, kpi_receipt=Slot.of(kpis),
        throughput_tokens_per_s=cluster if cluster is not None else bundle.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=per_die if per_die is not None else bundle.throughput_per_die_tokens_per_s,
        delivery=ServingDeliveryReceipt(
            role, kpis.step_span_ns, window_scope, kpis.allocated_dies, kpis.used_dies, input_rate,
            serving_rate, passing_rate, feasible,
            kpis.sla_verdict if feasible else "INAPPLICABLE", failures,
        ),
    )


def _without_sla(kpis: StepKpiReceipt) -> StepKpiReceipt:
    return replace(
        kpis, passing_output_tps_per_allocated_die=Metric.unobserved(),
        sla_dimensions=(), sla_verdict="UNCONSTRAINED", tail_status="not_applicable",
        sla_metric=EMPTY_SLOT, sla_target_ms=EMPTY_SLOT, sla_margin_pct=Metric.unobserved(), sla_margin_ms=Metric.unobserved(), step_budget_ms=Metric.unobserved(),
    )


def _gate_hbm_delivery(kpis: StepKpiReceipt) -> StepKpiReceipt:
    return replace(
        _without_sla(kpis), goodput_cluster_tps=Metric.present(0.0), goodput_tps_per_allocated_die=Metric.present(0.0),
        goodput_tps_per_used_die=Metric.present(0.0), goodput_tps_per_node=Metric.present(0.0), decode_only_tps_per_decode_die=Metric.present(0.0), qps=Metric.present(0.0),
        b_sla_max=Metric.unobserved(), b_sla_certified_global=False, b_goodput_opt=Metric.unobserved(), first_wall_hit=Metric.present("hbm_capacity"),
    )


def seal_pd_delivery(selected: ExportBundle, prefill: ExportBundle, decode: ExportBundle) -> ExportBundle:
    p, d = prefill.delivery, decode.delivery
    delivery = selected.delivery
    assert p is not None and d is not None and delivery is not None and selected.kpi_receipt.present
    kpis = selected.kpi_receipt.value
    feasible = p.hbm_feasible and d.hbm_feasible
    allocated = p.allocated_dies + d.allocated_dies
    used = p.used_dies + d.used_dies
    if not feasible:
        kpis = _gate_hbm_delivery(kpis)
    cluster = kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == Presence.PRESENT.value else None
    per_die = cluster / allocated if cluster is not None else None
    per_used = cluster / used if cluster is not None and used else None
    return replace(
        selected, deployment_mode=DEPLOYMENT_MODE_LABELS[Mode.PD.value], deployment_total_dies=allocated,
        kpi_receipt=Slot.of(replace(kpis, allocated_dies=allocated, used_dies=used,
                            goodput_tps_per_allocated_die=Metric.present(per_die) if per_die is not None else Metric.unobserved(),
                            goodput_tps_per_used_die=Metric.present(per_used) if per_used is not None else Metric.unobserved(),
                            passing_output_tps_per_allocated_die=Metric.not_applicable())),
        throughput_tokens_per_s=cluster if cluster is not None else selected.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=per_die if per_die is not None else selected.throughput_per_die_tokens_per_s,
        delivery=replace(
            delivery, role="pd_disaggregated",
            service_window_scope=f"{selected.phase}_role_step" if feasible else "counterfactual_diagnostic",
            allocated_dies=allocated, used_dies=used,
            serving_output_tps_per_die=scalar_present(per_die) if per_die is not None else Metric.unobserved(),
            passing_output_tps_per_allocated_die=Metric.not_applicable(), hbm_feasible=feasible,
            sla_verdict=delivery.sla_verdict if feasible else "INAPPLICABLE",
            capacity_failures=p.capacity_failures + d.capacity_failures,
        ),
    )
