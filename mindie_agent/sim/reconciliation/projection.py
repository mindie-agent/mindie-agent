# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project evaluated receipts and profiler captures into shared reconciliation contracts."""

from enum import StrEnum
from math import isfinite

from mindie_agent.contracts import reconciliation as shared
from mindie_agent.contracts.capture_evidence import CaptureEvidence
from mindie_agent.contracts.ir.hardware import MAX_HBM_RW_ALPHA
from mindie_agent.contracts.reconciliation import is_clock_sensitive_pipe
from mindie_agent.sim.hub.abi_resolver import SuperKernelAbiBinding
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv, canonical_sha256
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec,
    AttentionKernelSpec,
    CollectiveKernelSpec,
    MatrixKernelSpec,
)
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    NonKernelRecord,
    ReceiptScope,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan, SemanticRegion
from mindie_agent.sim.ir.pipeline_schedule import PipeName

from .campaign_integrity import nominal_spec_for_sku
from .contracts import CapturePair, ProfilerCapture, StepSelection


class _PagedKvLayout(StrEnum):
    BSND = "PA_BSND"
    BBND = "PA_BBND"
    BNBD = "PA_BNBD"
    NZ = "PA_NZ"


_FACTORY_NOMINAL_MHZ = {"Ascend910B4": 1500, "Ascend910_9362": 1500}


def _is_hccl_aicpu_schedule_companion(op: PhysicalKernelOp) -> bool:
    if op.family != "aicpu_comm" or not isinstance(op.spec, AicpuCommKernelSpec) or op.spec.transfers:
        return False
    return shared.classify_observed_kernel_signature(op.abi_binding.aclnn_symbol, "AI_CPU")[0] == "hccl_aicpu_schedule"


def _in_scope(
    region: SemanticRegion | None, scope: ReceiptScope, subgraph_ids: tuple[str, ...], family: str | None,
) -> bool:
    if scope == "subgraph":
        return region is not None and region.region_id in subgraph_ids
    if scope == "body":
        if region is not None and region.layer >= 0:
            return True
        return (family not in {"embedding", "logits", "sampling"}
                and (region is None or region.kind not in {"embedding_table", "embedding_logits"}))
    return True


def index_regions(regions: tuple[SemanticRegion, ...]) -> dict[tuple[int, str], SemanticRegion]:
    return {(region.stage, key): region for region in regions for key in region.op_ids}


def region_for(op: PhysicalKernelOp, by_op: dict[tuple[int, str], SemanticRegion]) -> SemanticRegion | None:
    _, stage, _, key = op.occurrence_key
    direct = by_op.get((stage, key))
    if direct is not None:
        return direct
    sources = {by_op[stage, source] for source in op.source_logical_ids if (stage, source) in by_op}
    return next(iter(sources)) if len(sources) == 1 else None


def scoped_step_phase(receipt: EvaluatedOriginReceipt, physical: tuple[PhysicalKernelOp, ...]) -> StepPhase | None:
    if receipt.feature_receipt.present:
        return receipt.feature_receipt.value.phase
    phases = {op.spec.phase for op in physical if isinstance(op.spec, AttentionKernelSpec)
              and op.spec.phase in ("prefill", "decode", "mixed")}
    return "mixed" if len(phases) > 1 else next(iter(phases), None)


def scoped_summary(receipt: EvaluatedOriginReceipt,
                   kernels: tuple[EvaluatedKernelReceipt, ...]) -> StepSummaryMetrics:
    """Use the evaluated summary of a receipt whose occurrences span this boundary."""
    if len(kernels) != len(receipt.kernels):
        # Shared host launches and step resource cuts cannot be attributed to a kernel subset.
        raise ValueError("reconciliation_scoped_host_metrics_unavailable")
    return receipt.summary


def _project_hardware(hw: ResolvedHardwareEnv) -> shared.ExpectedHardwareProfile:
    arch = hw.microarch.value if hw.microarch.present else None
    clock = hw.observed_clock.value if hw.observed_clock.present else None
    raw_nominal = clock.nominal_clock_mhz if clock is not None else (
        arch.nominal_clock_hz / 1_000_000 if arch is not None else 0.0
    )
    if raw_nominal <= 0:
        raw_nominal = nominal_spec_for_sku(hw.canonical_sku).nominal_clock_mhz

    read = write = alpha = None
    if arch is not None and (
        isfinite(arch.hbm_read_gbps) and arch.hbm_read_gbps > 0
        and isfinite(arch.hbm_write_gbps) and arch.hbm_write_gbps > 0
        and isfinite(arch.hbm_rw_alpha) and 0 <= arch.hbm_rw_alpha <= MAX_HBM_RW_ALPHA
    ):
        read, write, alpha = arch.hbm_read_gbps, arch.hbm_write_gbps, arch.hbm_rw_alpha

    links: dict[str, float] = {}
    for link in hw.links:
        if isfinite(link.bw_gbps) and link.bw_gbps > 0:
            links.setdefault(link.fabric_tier, link.bw_gbps)

    return shared.ExpectedHardwareProfile(
        sku_id=hw.canonical_sku,
        hardware_env_sha256=canonical_sha256(hw),
        aic_count=arch.aic_count if arch is not None else 0,
        aiv_count=arch.aiv_count if arch is not None else 0,
        nominal_clock_mhz=float(_FACTORY_NOMINAL_MHZ.get(hw.canonical_sku, raw_nominal)),
        calibration_clock_mhz=float(clock.calibration_clock_mhz if clock is not None else raw_nominal),
        observed_clock_mhz=float(clock.observed_clock_mhz) if clock is not None else None,
        hbm_read_gbps=read,
        hbm_write_gbps=write,
        hbm_rw_alpha=alpha,
        link_bw_gbps_by_tier=tuple(links.items()),
    )


def _clock_sensitivity(row: EvaluatedKernelReceipt) -> tuple[float, str | None]:
    def busy_ns(item: tuple[PipeName, int]) -> int:
        return item[1]

    if row.pipeline_schedule.present:
        positive_pipes = tuple((pipe, ns) for pipe, ns in row.pipeline_schedule.value.pipe_busy_ns if ns > 0)
        if positive_pipes:
            dominant_pipe = max(positive_pipes, key=busy_ns)[0]
            # DRAM bandwidth governs the duration even when the MTE queues stay busy.
            if row.bound_type == "hbm":
                return 0.0, dominant_pipe
            total = sum(ns for _, ns in positive_pipes)
            sensitive_ns = sum(ns for pipe, ns in positive_pipes if is_clock_sensitive_pipe(pipe))
            return max(0.0, min(1.0, sensitive_ns / total)), dominant_pipe
    return (1.0 if row.bound_type in {"aic", "aiv", "l2"} else 0.0), row.bound_type


def _project_phase(phase: str | None) -> shared.ReconciliationStepPhase | None:
    match phase:
        case None | "prefill" | "decode" | "mixed" | "draft" | "verify" | "denoise" | "text_encode" | "vae_decode" | "vision_encode":
            return phase
    raise ValueError(f"reconciliation_unsupported_phase:{phase}")


def _project_collective(row: EvaluatedKernelReceipt, op: PhysicalKernelOp) -> shared.ExpectedCollectiveGeometry | None:
    spec = op.spec
    group = op.hccl_group.value if op.hccl_group.present else None
    tier = group.fabric_tier if group is not None and group.fabric_tier != "infer" else row.fabric_tier
    group_size = len(group.ranks) if group is not None else 0
    if isinstance(spec, CollectiveKernelSpec):
        return shared.ExpectedCollectiveGeometry(
            collective=spec.collective, comm_axis=spec.comm_axis, fabric_tier=tier, group_size=group_size,
        )
    if group is None or (row.core_type != "HCCL" and row.link_bytes <= 0):
        return None
    return shared.ExpectedCollectiveGeometry(
        collective=row.aclnn_symbol, comm_axis="", fabric_tier=tier, group_size=group_size,
    )


def project_expected_kernel(
    row: EvaluatedKernelReceipt, op: PhysicalKernelOp, *,
    causal_predecessors: tuple[shared.OccurrenceKey, ...] = (),
) -> shared.ExpectedKernelSpec:
    """Project an evaluated occurrence and its physical geometry into the shared contract."""
    spec = op.spec
    matrix = None
    attention = None
    if isinstance(spec, MatrixKernelSpec):
        matrix = shared.ExpectedMatrixGeometry(
            spec.variant, spec.m, spec.n, spec.k, spec.padded_m, spec.dtype_a, spec.dtype_b, spec.transpose_a,
            is_grouped=spec.grouped.present or spec.variant in {"grouped_gemm", "grouped_swiglu_quant", "dual_batch_moe"},
        )
    elif isinstance(spec, AttentionKernelSpec):
        mla = spec.mla.value if spec.mla.present else None
        attention = shared.ExpectedAttentionGeometry(
            spec.variant, spec.phase, spec.query_tokens, spec.num_q_heads, spec.num_kv_heads, spec.head_dim,
            kv_lora_rank=mla.kv_lora_rank if mla is not None else None,
            qk_nope_head_dim=mla.qk_nope_head_dim if mla is not None else None,
            qk_rope_head_dim=mla.qk_rope_head_dim if mla is not None else None,
            paged_kv=spec.paged.present or spec.kv_layout in tuple(_PagedKvLayout),
        )
    ratio, dominant_pipe = _clock_sensitivity(row)
    telemetry = row.microarch.value if row.microarch.present else None
    abi = op.abi_binding
    admission = None
    if isinstance(abi, SuperKernelAbiBinding):
        region = abi.region
        admission = shared.SuperKernelAdmissionEvidence(
            region.region_id, abi.aclnn_symbol, region.compiler_revision, region.compiler_receipt_sha256.value,
            region.dcci_after_kernel_end.value,
        )
    return shared.ExpectedKernelSpec(
        occurrence_key=row.occurrence_key,
        aclnn_symbol=row.aclnn_symbol,
        family=row.family,
        core_type=row.core_type,
        start_us=row.start_us,
        duration_us=row.duration_us,
        l_star_us=row.l_star_us,
        start_ns=row.start_ns,
        end_ns=row.end_ns,
        duration_ns=row.duration_ns,
        mfu=row.mfu,
        mbu=row.mbu,
        bound_type=row.bound_type,
        hbm_read_bytes=row.hbm_read_bytes,
        hbm_write_bytes=row.hbm_write_bytes,
        link_bytes=row.link_bytes,
        fabric_tier=row.fabric_tier,
        traffic_basis=row.traffic_basis,
        spec_kind=spec.kind,
        source_logical_ids=op.source_logical_ids,
        device_kernel_expansion=op.abi_binding.device_kernel_expansion,
        inputs=tuple(
            shared.ExpectedTensorLayout(layout.logical_shape, layout.physical_shape, layout.storage_format, layout.dtype)
            for layout in op.inputs
        ),
        matrix=matrix,
        attention=attention,
        collective=_project_collective(row, op),
        clock_sensitive_ratio=ratio,
        dominant_pipe=dominant_pipe,
        pred_block_num=telemetry.block_dim if telemetry is not None and telemetry.block_dim > 0 else None,
        pred_mix_block_num=telemetry.mix_block_dim if telemetry is not None and telemetry.mix_block_dim > 0 else None,
        causal_predecessors=causal_predecessors,
        superkernel_admission=admission,
    )


def project_expected_step_plan(
    receipt: EvaluatedOriginReceipt,
    plan: PhysicalKernelPlan,
    *,
    rank: int,
    scope: ReceiptScope,
    subgraph_ids: tuple[str, ...] = (),
    fit_capture_uris: tuple[str, ...] = (),
) -> shared.ExpectedStepPlan:
    """Project one rank's evaluated kernels and their scoped step summary."""
    plan_hash = plan.physical_plan_sha256
    if receipt.physical_plan_sha256 != plan_hash or plan.hardware_env != receipt.hardware_env:
        raise ValueError("reconciliation_receipt_plan_mismatch")
    if scope not in {"model", "body", "subgraph"} or receipt.scope != scope:
        raise ValueError("reconciliation_scope_mismatch")
    if bool(subgraph_ids) != (scope == "subgraph"):
        raise ValueError("reconciliation_subgraph_ids_mismatch")
    planned = dict(plan.kernels_by_rank)
    if rank not in planned:
        raise ValueError(f"reconciliation_unknown_rank:{rank}")
    regions_by_id = {region.region_id: region for region in plan.semantic_regions}
    if set(subgraph_ids) - regions_by_id.keys():
        raise ValueError("reconciliation_unknown_subgraph_id")

    physical = {op.occurrence_key: op for op in planned[rank]}
    by_op = index_regions(plan.semantic_regions)
    schedule_companions = {key for key, op in physical.items() if _is_hccl_aicpu_schedule_companion(op)}
    in_scope = {key for key, op in physical.items() if _in_scope(region_for(op, by_op), scope, subgraph_ids, op.family)}
    allowed = in_scope - schedule_companions
    allowed_by_op = {(key[0], key[1], key[-1]): key for key in allowed}

    def project_kernel(row: EvaluatedKernelReceipt) -> shared.ExpectedKernelSpec:
        op = physical[row.occurrence_key]
        replica, stage, _, _ = op.occurrence_key
        dependencies = {dep: None for dep in (*op.data_deps, *op.control_deps)}
        predecessors = tuple(
            key for dep in dependencies
            if (key := allowed_by_op.get((replica, stage, dep))) is not None
        )
        return project_expected_kernel(row, op, causal_predecessors=predecessors)

    def start_us(row: EvaluatedKernelReceipt) -> float:
        return row.start_us

    predicted = tuple(sorted(
        (row for row in receipt.kernels if row.occurrence_key in allowed), key=start_us,
    ))
    in_scope_companions = {
        key for key in schedule_companions
        if key in in_scope or (key[0], key[1], key[2], key[3].removesuffix(".aicpu_comm")) in allowed
    }
    in_scope_rows = tuple(
        row for row in receipt.kernels if row.occurrence_key in allowed or row.occurrence_key in in_scope_companions
    )
    summary = receipt.summary if scope == "model" else scoped_summary(receipt, in_scope_rows)
    step_capture = receipt.step_capture_summary
    return shared.ExpectedStepPlan(
        receipt_sha256=receipt.receipt_sha256,
        physical_plan_sha256=plan_hash,
        scope=scope,
        rank=rank,
        hardware=_project_hardware(receipt.hardware_env),
        summary=shared.ExpectedStepSummary(
            step_span_us=summary.step_span_us,
            step_span_ns=summary.step_span_ns,
            idle_or_wait_ns=summary.idle_or_wait_ns,
            step_conservation_err_ns=summary.step_conservation_err_ns,
            host_dispatch_work_us=summary.host_dispatch_work_us,
            exposed_host_bubble_us=summary.exposed_host_bubble_us,
            exposed_cube_us=summary.exposed_cube_us,
            exposed_vector_us=summary.exposed_vector_us,
            exposed_hbm_us=summary.exposed_hbm_us,
            exposed_comm_us=summary.exposed_comm_us,
            exposed_aicpu_us=summary.exposed_aicpu_us,
        ),
        kernels=tuple(project_kernel(row) for row in predicted),
        regions=tuple(
            shared.ExpectedRegionSpec(region.region_id, region.kind, region.stage, region.layer, region.op_ids)
            for region in plan.semantic_regions
        ),
        capture_mode=step_capture.value.capture_mode if step_capture.present else None,
        phase=_project_phase(scoped_step_phase(receipt, tuple(physical.values()))),
        subgraph_ids=subgraph_ids,
        fit_capture_uris=fit_capture_uris,
    )


def _project_non_kernel(row: NonKernelRecord) -> shared.ObservedNonKernelRecord:
    return shared.ObservedNonKernelRecord(
        row.record_kind, row.op_or_event_name, row.capture_window_id, row.rank, row.device_id,
        row.stream_id, row.task_id, row.event_gen, row.parent_edge_id, row.start_ns, row.duration_ns, row.join_status,
    )


def project_observed_step_bundle(
    capture: ProfilerCapture,
    *,
    step_selection: StepSelection | None = None,
    capture_evidence: CaptureEvidence | None = None,
) -> shared.ObservedStepBundle:
    """Preserve the capture's recorded values and any caller-supplied evidence."""
    for row in capture.kernels:
        if row.step is not None:
            _project_phase(row.step.phase)
    return shared.ObservedStepBundle(
        capture_uri=capture.capture_uri,
        capture_sha256=capture.capture_sha256,
        scope=capture.scope,
        rank=capture.rank,
        capture_mode=capture.capture_mode,
        kernels=capture.kernels,
        accounting=capture.accounting,
        driver_version=capture.driver_version,
        subgraph_ids=capture.subgraph_ids,
        clock_samples=capture.clock_samples,
        non_kernel_records=tuple(map(_project_non_kernel, capture.non_kernel_ledger.records)),
        trace_origin_ns=capture.trace_origin_ns,
        exposed_buckets_us=capture.exposed_buckets_us,
        step_selection=step_selection,
        capture_evidence=capture_evidence,
    )


def project_observed_capture_pair(pair: CapturePair) -> shared.ObservedCapturePair:
    """Preserve the eager and graph captures alongside their predicted step times."""
    return shared.ObservedCapturePair(
        eager=project_observed_step_bundle(pair.eager),
        aclgraph=project_observed_step_bundle(pair.aclgraph),
        pred_eager_step_us=pair.pred_eager_step_us,
        pred_aclgraph_step_us=pair.pred_aclgraph_step_us,
    )
