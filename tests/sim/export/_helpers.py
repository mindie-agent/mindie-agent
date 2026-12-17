# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet construction and projection helpers for ``tests/sim/export``."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Literal

from _support.kernel_invocation import probe_admission
from mindie_agent.contracts.stage_e_admission import CertificationScope, SimulationAdmissionMode
from mindie_agent.sim.export.bundle import (
    ExportBundle as SurfaceExportBundle,
)
from mindie_agent.sim.export.bundle import (
    project_sealed_winner,
    seal_delivery,
)
from mindie_agent.sim.export.kernel_catalog import classify_macro_module, classify_submodule
from mindie_agent.sim.frontend import FrontendCompiledStep, admit_and_compile_step
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.pipeline_schedule import KernelMicroarchTelemetry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Metric, Slot
from mindie_agent.sim.modeling.contracts import OptimizationKind
from mindie_agent.sim.modeling.opportunity_engine import ModelingReplay, OptimizationTrial
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.prediction.runtime.exposed_clocks import (
    AdditiveClocks,
    ClockInterval,
    ExposedClocks,
)
from mindie_agent.sim.resolve import ResolvedScenario, ResolvedStep, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.datapath import SourceRef, datapath_for_die
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.memory import WeightLedgerRow
from mindie_agent.sim.schema.report import (
    NS_PER_US,
    ExportBundle,
    KernelBinding,
    OperatorExportRow,
)
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.scenario_contracts import (
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
)
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    NS_PER_SECOND,
    StepRequest,
    resolve_arch_family_tag,
)
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    FeatureTrackKind,
    GraphCaptureMode,
    SpeculationMethod,
    WorkloadRole,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@dataclass(frozen=True, slots=True)
class CleanStepResult:
    """Real clean-sheet compiled and Engine-evaluated step with its sealed ExportBundle."""

    spec: SimulationSpec
    scenario: ResolvedScenario
    step: ResolvedStep
    compiled: FrontendCompiledStep
    case: Case
    request: StepRequest
    physical_plan: PhysicalKernelPlan
    evaluated_origin: EvaluatedOriginReceipt
    bundle: SurfaceExportBundle
    modeling_report: Slot[ModelingReport] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class CleanOriginReplay:
    """Real additive exposed-clock replay projection over an evaluated origin step."""

    receipt_sha256: str
    physical_plan_sha256: str
    clocks: AdditiveClocks
    kv_cache_dtypes: tuple[str, ...]
    kv_cache_bytes: int
    kv_allocation_sha256: str
    index_cache_dtypes: tuple[str, ...]
    exposed_ns_by_occurrence: Mapping[str, int]
    exposed_ns_by_category: Mapping[str, int]

    def to_dict(self) -> JsonObject:
        return {
            "receipt_sha256": self.receipt_sha256,
            "physical_plan_sha256": self.physical_plan_sha256,
            "wall_ns": self.clocks.wall_ns,
            "kv_cache_dtypes": list(self.kv_cache_dtypes),
            "kv_cache_bytes": self.kv_cache_bytes,
            "kv_allocation_sha256": self.kv_allocation_sha256,
            "index_cache_dtypes": list(self.index_cache_dtypes),
            "exposed_ns_by_category": dict(self.exposed_ns_by_category),
        }


@dataclass(frozen=True, slots=True)
class ReplayExportBundle(SurfaceExportBundle):
    """Surface ExportBundle carrying additive origin replay clocks for A/B counterfactual plans."""

    replay_clocks: CleanOriginReplay | None = None


def _kernel_clock_category(kernel: EvaluatedKernelReceipt) -> str:
    bound = (kernel.bound_type or "").lower()
    if kernel.link_bytes > 0 or "link" in bound or "comm" in bound:
        return "comm"
    if kernel.host_dma_bytes > 0 or "host" in bound or "h2d" in bound:
        return "host_dma"
    if "cube" in bound or "compute" in bound:
        return "cube"
    if "vec" in bound:
        return "vector"
    if "hbm" in bound or "mem" in bound:
        return "hbm"
    return "other"


def build_origin_replay_clocks(
    compiled: FrontendCompiledStep,
) -> CleanOriginReplay:
    """Compute exact additive exposed clocks from a real Engine-evaluated step."""
    receipt = compiled.evaluated_origin.value
    span_ns = receipt.summary.step_span_ns or round(receipt.summary.step_span_us * NS_PER_US)
    intervals: list[ClockInterval] = []
    for idx, k in enumerate(receipt.kernels):
        start_ns = k.start_ns if k.start_ns > 0 or k.end_ns > 0 else round(k.start_us * NS_PER_US)
        end_ns = k.end_ns if k.end_ns > start_ns else start_ns + max(0, k.duration_ns or round(k.duration_us * NS_PER_US))
        if end_ns <= start_ns:
            continue
        lane = f"d{k.occurrence_key[2]}:s{k.stream_id}"
        occ_key = f"kernel:{k.occurrence_key[0]}:{k.occurrence_key[1]}:{k.occurrence_key[2]}:{k.occurrence_key[3]}"
        seen = {iv.occurrence for iv in intervals}
        intervals.append(ClockInterval(
            occurrence=f"{occ_key}#{idx}" if occ_key in seen else occ_key,
            lane=lane,
            category=_kernel_clock_category(k),
            start_ns=min(start_ns, span_ns),
            end_ns=min(end_ns, span_ns),
        ))
    clocks = ExposedClocks.attribute(tuple(intervals), start_ns=0, terminal_ns=span_ns)
    by_occ: dict[str, int] = defaultdict(int)
    for row in clocks.occurrences:
        if row.interval.lane:
            base_id = row.interval.occurrence.split("#", 1)[0]
            by_occ[base_id] += row.exposed_ns
    for k in receipt.kernels:
        occ_key = f"kernel:{k.occurrence_key[0]}:{k.occurrence_key[1]}:{k.occurrence_key[2]}:{k.occurrence_key[3]}"
        by_occ.setdefault(occ_key, 0)
    by_cat = {item.category: item.duration_ns for item in clocks.exposed_ns_by_category}
    scen = compiled.build_result.step.scenario
    kv_dt = scen.quant.kv_cache_dtype or "bf16"
    idx_dt = scen.quant.indexer_kv_dtype or kv_dt
    kv_bytes = int(receipt.memory.kv_cache_bytes)
    alloc_sha = canonical_sha256((kv_dt, idx_dt, kv_bytes, receipt.physical_plan_sha256))
    return CleanOriginReplay(
        receipt_sha256=receipt.receipt_sha256,
        physical_plan_sha256=receipt.physical_plan_sha256,
        clocks=clocks,
        kv_cache_dtypes=(kv_dt,),
        kv_cache_bytes=kv_bytes,
        kv_allocation_sha256=alloc_sha,
        index_cache_dtypes=(idx_dt,),
        exposed_ns_by_occurrence=dict(by_occ),
        exposed_ns_by_category=by_cat,
    )


def with_replay_clocks(bundle: SurfaceExportBundle, compiled: FrontendCompiledStep) -> ReplayExportBundle:
    """Attach additive origin replay clocks to a sealed SurfaceExportBundle."""
    replay = build_origin_replay_clocks(compiled)
    workload_sha = canonical_sha256((
        bundle.model_name,
        bundle.phase,
        bundle.scope,
        bundle.tokens_per_seq,
        bundle.context_tokens,
        bundle.sequences,
        bundle.prompt_tokens,
        bundle.output_tokens,
    ))
    vals = {f.name: getattr(bundle, f.name) for f in fields(SurfaceExportBundle)}
    vals["workload_binding_sha256"] = workload_sha
    return ReplayExportBundle(**vals, replay_clocks=replay)


def build_simulation_spec(
    model: str,
    sku: str,
    *,
    layers: int | None = None,
    dp: int = 1,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    num_devices: int | None = None,
    quant: str = "bf16",
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    graph_capture: GraphCaptureMode = "eager",
    feature_track: FeatureTrackKind = "shipping",
    stack: str = "vllm_ascend",
    stack_pin: str = "rc1",
    prompt_tokens: int = 64,
    output_tokens: int = 16,
    concurrency: int = 1,
    role: WorkloadRole = "colocated",
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    spec_method: SpeculationMethod = "none",
    mtp_proposal_tokens: int = 0,
    mtp_acceptance_length: float = 1.0,
    admission_tier: AdmissionTier = "structural_probe",
) -> SimulationSpec:
    """Build a canonical clean-sheet ``SimulationSpec``."""
    total_devices = num_devices if num_devices is not None else max(dp * tp * pp * pcp * dcp, ep * pp, 1)
    return SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=total_devices),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp),
        env=RuntimeEnv(stack=stack, stack_pin=stack_pin),
        opt=OptimizationSpec(
            quant=quant,
            kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
            indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
            graph_capture=graph_capture,
            feature_track=feature_track,
        ),
        speculation=SpeculationSpec(
            method=spec_method,
            proposal_tokens=mtp_proposal_tokens if mtp_proposal_tokens > 0 else UNSET,
            acceptance_length=mtp_acceptance_length if mtp_proposal_tokens > 0 else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            role=role,
            tpot_slo_ms=tpot_slo_ms if tpot_slo_ms is not None else UNSET,
            ttft_slo_ms=ttft_slo_ms if ttft_slo_ms is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=layers) if layers is not None else ExpertOverrides(),
        admission_tier=admission_tier,
    )


def compose_clean_case(
    model: str,
    sku: str,
    *,
    phase: Literal["decode", "prefill"] = "decode",
    layers: int | None = 1,
    dp: int = 1,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    num_devices: int | None = None,
    quant: str = "bf16",
    kv_cache_dtype: str | None = None,
    graph_capture: GraphCaptureMode = "eager",
    feature_track: FeatureTrackKind = "shipping",
    stack: str = "vllm_ascend",
    stack_pin: str = "rc1",
    prompt_tokens: int = 64,
    output_tokens: int = 16,
    concurrency: int = 1,
    role: WorkloadRole = "colocated",
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    admission_tier: AdmissionTier = "structural_probe",
) -> tuple[Case, ResolvedScenario, StepRequest]:
    """Compose a typed backend ``Case``, ``ResolvedScenario``, and ``StepRequest`` via L0/L2."""
    spec = build_simulation_spec(
        model, sku, layers=layers, dp=dp, tp=tp, ep=ep, pp=pp, pcp=pcp, dcp=dcp,
        num_devices=num_devices, quant=quant, kv_cache_dtype=kv_cache_dtype,
        graph_capture=graph_capture, feature_track=feature_track, stack=stack,
        stack_pin=stack_pin, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        concurrency=concurrency, role=role, tpot_slo_ms=tpot_slo_ms, ttft_slo_ms=ttft_slo_ms,
        admission_tier=admission_tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=(admission_tier == "certified_shipping"))
    case = resolve_deployment(scenario).as_case()
    admission_mode = (
        SimulationAdmissionMode.CERTIFIED_SHIPPING
        if admission_tier == "certified_shipping"
        else SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    )
    req = StepRequest(
        phase=phase,
        tokens=prompt_tokens if phase == "prefill" else 1,
        context=0 if phase == "prefill" else prompt_tokens,
        sequences=concurrency,
        scope="model",
        admission_mode=admission_mode,
    )
    return case, scenario, req


def _compute_model_traffic_kpis(
    case: Case,
    receipt: EvaluatedOriginReceipt,
    request: StepRequest,
) -> tuple[int, int, int, float, float, tuple[int, ...]]:
    """Compute exact directional model HBM traffic and MBU for matrix/receipt verification."""
    ranks = (0,)
    active_weights = int(receipt.memory.weights_bytes)
    seqs = request.sequences if isinstance(request.sequences, int) else sum(request.sequences)
    kv_per_tok = sum(
        2 * max(1, lp.num_kv_heads) * max(1, lp.head_dim) * 2
        for lp in case.model.layer_plans
        if lp.attention in {"gqa", "mha", "mqa"}
    )
    if kv_per_tok == 0:
        kv_per_tok = int(receipt.memory.kv_cache_bytes // max(1, seqs * max(1, request.context + request.tokens)))
    kv_read = seqs * max(0, request.context) * kv_per_tok if request.phase == "decode" else 0
    kv_write = seqs * max(1, request.tokens) * kv_per_tok
    dpath = datapath_for_die(case.machine.dies[0])
    read_rate = float(dpath.require_hbm_read_bytes_per_s())
    write_rate = float(dpath.require_hbm_write_bytes_per_s())
    alpha = float(dpath.hbm_rw_alpha)
    read_s = (active_weights + kv_read) / max(1.0, len(ranks) * read_rate)
    write_s = kv_write / max(1.0, len(ranks) * write_rate)
    bus_s = max(read_s + alpha * write_s, write_s + alpha * read_s)
    span_ns = receipt.summary.step_span_ns or round(receipt.summary.step_span_us * NS_PER_US)
    total_bytes = active_weights + kv_read + kv_write
    if bus_s > 0 and span_ns > 0:
        model_mbu_pct = 100.0 * bus_s * NS_PER_SECOND / span_ns
        eff_peak = total_bytes / bus_s
    else:
        model_mbu_pct = 0.0
        eff_peak = read_rate
    return active_weights, kv_read, kv_write, model_mbu_pct, eff_peak, ranks


def enrich_bundle_from_compiled(
    bundle: SurfaceExportBundle,
    compiled: FrontendCompiledStep,
    *,
    modeling_report: Slot[ModelingReport] = EMPTY_SLOT,
    dual_track_bounds: Slot[DualTrackBoundSummary] = EMPTY_SLOT,
) -> SurfaceExportBundle:
    """Attach exact evaluated kernel telemetry, logical/physical slots, and weight rows to a sealed bundle."""
    receipt = compiled.evaluated_origin.value
    built_graph = compiled.build_result
    phys_by_key: dict[tuple[int, int, int, str], PhysicalKernelOp] = {
        k.occurrence_key: k
        for _, kernels in compiled.physical_plan.kernels_by_rank
        for k in kernels
    }
    logical_by_id = {
        (replica, node.op_id): node
        for replica, nodes in compiled.verified_program.graph.nodes_by_rank
        for node in nodes
    }
    arch_family = resolve_arch_family_tag(built_graph.deployment.as_case())

    enriched_ops: list[OperatorExportRow] = []
    for row, kernel in zip(bundle.operators, receipt.kernels, strict=True):
        phys = phys_by_key.get(kernel.occurrence_key)
        replica = kernel.occurrence_key[0]
        logical = logical_by_id.get((replica, kernel.occurrence_key[-1]))
        dur_ns = kernel.duration_ns if kernel.duration_ns > 0 else round(kernel.duration_us * NS_PER_US)
        start_ns = kernel.start_ns if kernel.start_ns > 0 or kernel.end_ns > 0 else round(kernel.start_us * NS_PER_US)
        end_ns = kernel.end_ns if kernel.end_ns > start_ns else start_ns + dur_ns
        exposed_ns = kernel.exposed_ns if kernel.exposed_ns > 0 else round(kernel.exposed_us * NS_PER_US)
        l_star_ns = min(dur_ns, max(0, round(kernel.l_star_us * NS_PER_US)))
        submod = classify_submodule(row.op_id, row.family)
        macro_mod = classify_macro_module(replace(row, submodule=submod))
        binding: Slot[KernelBinding] = EMPTY_SLOT
        shape = row.shape
        dtype = row.dtype
        is_shipping = False
        if phys is not None:
            abi = phys.abi_binding
            is_shipping = bool(
                abi.abi_available and abi.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
            )
            raw_backend = (abi.launch_path or abi.l1_backend or "cann").lower()
            kb_backend: Literal[
                "CANN", "AscendC", "Triton", "TileLang", "Catlass", "HCCL/MC2", "PyTorch-NPU", "Custom-Ops", "Host", "Logical"
            ] = (
                "HCCL/MC2" if any(t in raw_backend for t in ("hccl", "mc2"))
                else "Triton" if "triton" in raw_backend
                else "TileLang" if "tilelang" in raw_backend
                else "Catlass" if "catlass" in raw_backend
                else "AscendC" if "ascendc" in raw_backend
                else "PyTorch-NPU" if "torch" in raw_backend
                else "Host" if "host" in raw_backend
                else "CANN"
            )
            binding = Slot.of(KernelBinding(
                kernel_id=abi.aclnn_symbol or abi.abi_id or row.implementation,
                backend=kb_backend,
                arch_family=arch_family,
                submodule=submod,
                macro_module=macro_mod,
                readiness="shipping" if is_shipping else "proposed_pr",
                source_ref=Slot.of(SourceRef(
                    repository="cann",
                    revision="rc1",
                    relative_path=abi.abi_id or abi.aclnn_symbol or row.implementation,
                    source_sha256=canonical_sha256((abi.abi_id, abi.aclnn_symbol)),
                )),
                recipe_id=row.recipe,
            ))
            if phys.output_ports:
                shape = tuple(int(d) for d in phys.output_ports[0].logical_shape)
                dtype = phys.output_ports[0].dtype.value
        elif logical is not None and logical.logical_outputs:
            shape = tuple(int(d) for d in logical.logical_outputs[0].shape)
            dtype = logical.logical_outputs[0].dtype.value

        bw_bytes = float(kernel.link_bytes if kernel.link_bytes > 0 else kernel.hbm_total_bytes)
        ach_bw = (bw_bytes / (kernel.duration_us * 1e-6)) / 1e9 if kernel.duration_us > 0 and bw_bytes > 0 else 0.0
        ach_tflops = (
            (float(kernel.compute_ops) / (kernel.duration_us * 1e-6)) / 1e12
            if kernel.duration_us > 0 and kernel.compute_ops > 0
            else 0.0
        )
        arith_intensity = (
            float(kernel.compute_ops) / float(kernel.hbm_total_bytes)
            if kernel.hbm_total_bytes > 0 and kernel.compute_ops > 0
            else 0.0
        )
        microarch = (
            kernel.microarch
            if kernel.microarch.present
            else Slot.of(KernelMicroarchTelemetry(
                achieved_tflops=ach_tflops,
                achieved_bw_gbps=ach_bw,
                arithmetic_intensity=arith_intensity,
                roofline_ceiling_us=kernel.l_star_us,
            ))
        )

        raw_bound = (row.dominant_bound or "").strip().lower()
        norm_bound = {
            "hbm": "memory_bound",
            "memory": "memory_bound",
            "memory_bound": "memory_bound",
            "cube": "cube_bound",
            "compute": "cube_bound",
            "cube_bound": "cube_bound",
            "vector": "vector_bound",
            "vector_bound": "vector_bound",
            "link": "link_bound",
            "comm": "link_bound",
            "link_bound": "link_bound",
            "host_h2d": "host_h2d_bound",
            "host_dma": "host_h2d_bound",
            "host_h2d_bound": "host_h2d_bound",
            "launch": "launch_bound",
            "launch_bound": "launch_bound",
        }.get(raw_bound, "launch_bound")

        enriched_ops.append(replace(
            row,
            submodule=submod,
            shape=shape,
            dtype=dtype,
            dominant_bound=norm_bound,
            ascend_kernel=kernel.aclnn_symbol or row.implementation,
            is_shipping_abi=is_shipping,
            capture_mode=(
                "aclgraph"
                if (phys is not None and phys.capture_mode and phys.capture_mode != "eager")
                else "eager"
            ),
            dur_ns=dur_ns,
            start_ns=start_ns,
            end_ns=end_ns,
            exposed_ns=exposed_ns,
            exposed_dur_us=exposed_ns / NS_PER_US,
            l_star_ns=l_star_ns,
            host_submit_ns=kernel.host_submit_ns,
            descriptor_issue_ns=kernel.descriptor_issue_ns,
            abi_invocation=kernel.abi_invocation,
            microarch=microarch,
            pipeline_schedule=kernel.pipeline_schedule,
            mfu_pct=Metric.present(kernel.mfu * 100.0),
            vec_mfu_pct=Metric.present(kernel.vec_mfu * 100.0),
            mbu_pct=Metric.present(kernel.mbu * 100.0),
            read_mbu_pct=Metric.present(kernel.read_mbu * 100.0),
            write_mbu_pct=Metric.present(kernel.write_mbu * 100.0),
            link_util_pct=Metric.present(kernel.link_util * 100.0),
            logical_op=Slot.of(logical) if logical is not None else EMPTY_SLOT,
            physical_kernel=Slot.of(phys) if phys is not None else EMPTY_SLOT,
            kernel_binding=binding,
        ))

    mem = bundle.memory_ledger
    if not mem.weight_rows and receipt.memory.weights_bytes > 0:
        w_bytes = float(receipt.memory.weights_bytes)
        hidden_dim = built_graph.deployment.contract.model.hidden_size
        mem = replace(
            mem,
            weight_rows=(WeightLedgerRow(
                group="model",
                name="resident_weights",
                category="linear",
                global_rows=hidden_dim,
                global_cols=hidden_dim,
                shard_rule="tp",
                shard_axis="tp",
                local_rows=hidden_dim,
                local_cols=hidden_dim,
                stage_repeats=built_graph.deployment.contract.model.layers,
                max_stage_repeats=built_graph.deployment.contract.model.layers,
                quant_format=mem.weight_quant,
                payload_bytes=w_bytes,
                scale_bytes=0.0,
                aux_bytes=0.0,
                per_die_bytes=w_bytes,
                is_engram_or_ple=False,
                hbm_resident_bytes=w_bytes,
                host_offload_bytes=0.0,
            ),),
        )

    active_w, kv_r, kv_w, model_mbu, eff_peak, traffic_ranks = _compute_model_traffic_kpis(
        built_graph.deployment.as_case(), receipt, built_graph.request,
    )
    kpis = replace(
        bundle.kpi_receipt.value,
        active_weight_bytes=Metric.present(active_w),
        kv_read_bytes=Metric.present(kv_r),
        kv_write_bytes=Metric.present(kv_w),
        model_mbu_pct=Metric.present(model_mbu),
        model_hbm_peak_bytes_per_s=Metric.present(eff_peak),
        model_traffic_ranks=traffic_ranks,
        link_util_pct=Metric.present(receipt.summary.link_util * 100.0),
        l_star_attainment_pct=Metric.present(receipt.summary.overlap_efficiency * 100.0),
    )

    updated = replace(
        bundle,
        operators=tuple(enriched_ops),
        memory_ledger=mem,
        kpi_receipt=Slot.of(kpis),
        graph_capture_mode=built_graph.deployment.runtime.graph_capture_mode,
        case_digest=compiled.resolved_digest,
        total_target_layers=built_graph.deployment.contract.model.layers,
        modeling_report=modeling_report,
        dual_track_bounds=dual_track_bounds,
    )
    return seal_delivery(updated) if updated.delivery is None else updated


def build_clean_modeling_report(
    compiled: FrontendCompiledStep,
    *,
    search: bool = False,
    max_trials: int = 1,
    alternative_steps: Sequence[tuple[OptimizationKind, FrontendCompiledStep]] = (),
) -> tuple[EvaluatedOriginReceipt, ModelingReport]:
    """Record one real Engine execution and build its verified ``ModelingReport``."""
    scope = compiled.build_result.request.scope
    receipt, execution = record_plan_execution(compiled.physical_plan, scope)
    if not search and not alternative_steps:
        return receipt, build_modeling_report(execution)

    trials: list[OptimizationTrial] = [
        OptimizationTrial(kind, alt.physical_plan, alt.verified_program.graph)
        for kind, alt in alternative_steps
    ]
    if search and not trials:
        spec = compiled.build_result.step.scenario.spec
        if spec.opt.graph_capture == "eager":
            alt_spec = spec.with_opt(graph_capture="full_decode_only")
            alt_scen = resolve_scenario(
                alt_spec,
                enforce_production_admission=(spec.admission_tier == "certified_shipping"),
            )
            req = compiled.build_result.request
            wl_req = (
                PrefillRequest(bs=int(req.sequences) if isinstance(req.sequences, int) else 1, prompt_len=req.tokens)
                if req.phase == "prefill"
                else DecodeRequest(bs=int(req.sequences) if isinstance(req.sequences, int) else 1, ctx=req.context)
            )
            alt_step = resolve_step(alt_scen, wl_req)
            alt_compiled = admit_and_compile_step(alt_step, evaluate=False)
            trials.append(OptimizationTrial(
                OptimizationKind.ACL_GRAPH,
                alt_compiled.physical_plan,
                alt_compiled.verified_program.graph,
            ))

    replay = ModelingReplay(
        compiled.physical_plan,
        compiled.verified_program.graph,
        scope,
        alternatives=tuple(trials),
        max_trials=max_trials,
    )
    return receipt, build_modeling_report(execution, replay=Slot.of(replay))


def dual_track_summary_from_modeling(
    report: ModelingReport,
    *,
    t_obs_ns: int | None = None,
) -> DualTrackBoundSummary:
    """Derive a conserved ``DualTrackBoundSummary`` directly from a real ``ModelingReport``."""
    t_sim = report.t_sim_ns
    l_global = report.bounds.l_hw_global_ns
    l_arch = report.bounds.l_arch_practical_ns
    best_gain = sum(op.before_ns - op.after_ns for op in report.optimization_opportunities[:1])
    u_fused = max(l_arch, t_sim - best_gain)
    gap_witness = max(0, t_sim - u_fused)
    attributions: tuple[EngineeringAttributionRecord, ...] = ()
    if gap_witness > 0:
        attributions = (EngineeringAttributionRecord(
            region_id="modeling_replay_0",
            category="framework_integration",
            attributed_gain_ns=gap_witness,
            abi_query_key="aclgraph_full",
            detail="Independent Engine replay gain from ModelingReport",
        ),)
    return DualTrackBoundSummary(
        t_sim_ns=t_sim,
        l_global_ns=l_global,
        l_cur_ship_ns=l_arch,
        l_cur_fused_ns=l_arch,
        u_cur_ns=t_sim,
        u_fused_ns=u_fused,
        t_obs_ns=Metric.present(t_obs_ns) if t_obs_ns is not None else Metric.unobserved(),
        bound_scope="global_pre_lowering",
        attributions=attributions,
    )


def evaluate_clean_step(
    model: str,
    sku: str,
    *,
    phase: Literal["decode", "prefill"] = "decode",
    layers: int | None = 1,
    dp: int = 1,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    num_devices: int | None = None,
    quant: str = "bf16",
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    graph_capture: GraphCaptureMode = "eager",
    feature_track: FeatureTrackKind = "shipping",
    stack: str = "vllm_ascend",
    stack_pin: str = "rc1",
    prompt_tokens: int = 64,
    output_tokens: int = 16,
    concurrency: int = 1,
    role: WorkloadRole = "colocated",
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    spec_method: SpeculationMethod = "none",
    mtp_proposal_tokens: int = 0,
    mtp_acceptance_length: float = 1.0,
    admission_tier: AdmissionTier = "structural_probe",
    enrich: bool = True,
    include_modeling: bool = False,
    search_modeling: bool = False,
    max_trials: int = 1,
    include_dual_track_bounds: bool = False,
) -> CleanStepResult:
    """Run clean-sheet spec -> resolve -> frontend -> Engine -> sealed ExportBundle."""
    spec = build_simulation_spec(
        model, sku, layers=layers, dp=dp, tp=tp, ep=ep, pp=pp, pcp=pcp, dcp=dcp,
        num_devices=num_devices, quant=quant, kv_cache_dtype=kv_cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype, graph_capture=graph_capture,
        feature_track=feature_track, stack=stack, stack_pin=stack_pin,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        concurrency=concurrency, role=role, tpot_slo_ms=tpot_slo_ms, ttft_slo_ms=ttft_slo_ms,
        spec_method=spec_method, mtp_proposal_tokens=mtp_proposal_tokens,
        mtp_acceptance_length=mtp_acceptance_length, admission_tier=admission_tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=(admission_tier == "certified_shipping"))
    wl_req = (
        PrefillRequest(bs=concurrency, prompt_len=prompt_tokens)
        if phase == "prefill"
        else DecodeRequest(bs=concurrency, ctx=prompt_tokens)
    )
    step = resolve_step(scenario, wl_req)
    compiled = admit_and_compile_step(step, evaluate=True)
    receipt = compiled.evaluated_origin.value
    built_graph = compiled.build_result

    m_slot: Slot[ModelingReport] = EMPTY_SLOT
    dt_slot: Slot[DualTrackBoundSummary] = EMPTY_SLOT
    if include_modeling or search_modeling or include_dual_track_bounds:
        receipt, m_report = build_clean_modeling_report(
            compiled, search=search_modeling, max_trials=max_trials,
        )
        m_slot = Slot.of(m_report)
        if include_dual_track_bounds:
            dt_slot = Slot.of(dual_track_summary_from_modeling(m_report))

    bundle = project_sealed_winner(
        receipt,
        compiled.physical_plan,
        built_graph.request,
        deployment_mode=role,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        model_name=built_graph.deployment.contract.model.name,
    )
    if enrich:
        bundle = enrich_bundle_from_compiled(
            bundle, compiled, modeling_report=m_slot, dual_track_bounds=dt_slot,
        )
    elif m_slot.present or dt_slot.present:
        bundle = replace(
            bundle, modeling_report=m_slot, dual_track_bounds=dt_slot,
        )
    return CleanStepResult(
        spec=spec,
        scenario=scenario,
        step=step,
        compiled=compiled,
        case=built_graph.deployment.as_case(),
        request=built_graph.request,
        physical_plan=compiled.physical_plan,
        evaluated_origin=receipt,
        bundle=bundle,
        modeling_report=m_slot,
    )


def seal_synthetic_bundle(bundle: ExportBundle) -> SurfaceExportBundle:
    """Back synthetic operator rows and KPI claims with a consistent sealed receipt."""
    kpis = bundle.kpi_receipt.value
    span_ns = kpis.step_span_ns
    tokens = bundle.tokens_per_seq * bundle.sequences
    cluster_tps = tokens / (span_ns / NS_PER_SECOND)
    per_die_tps = cluster_tps / kpis.allocated_dies
    summary = StepSummaryMetrics(
        step_span_us=span_ns / NS_PER_US,
        l_star_step_us=kpis.step_l_star_ns / NS_PER_US,
        overlap_efficiency=0,
        mfu=0,
        mbu=0,
        link_util=0,
        effective_tokens_per_step=tokens,
        tpot_ms=Metric.unobserved(),
        ttft_ms=Metric.not_applicable(),
        goodput_prefill_tps_per_die=0,
        goodput_decode_tps_per_die=per_die_tps,
        step_span_ns=span_ns,
        idle_or_wait_ns=kpis.idle_or_wait_ns,
        exposed_cube_us=kpis.exposed_cube_ns / NS_PER_US,
        exposed_vector_us=kpis.exposed_vector_ns / NS_PER_US,
        exposed_hbm_us=kpis.exposed_hbm_ns / NS_PER_US,
        exposed_comm_us=kpis.exposed_comm_ns / NS_PER_US,
        exposed_aicpu_us=kpis.exposed_aicpu_ns / NS_PER_US,
        exposed_host_bubble_us=kpis.exposed_host_bubble_ns / NS_PER_US,
        allocated_dies=kpis.allocated_dies,
        used_dies=kpis.used_dies,
        goodput_cluster_tps=cluster_tps,
        goodput_tps_per_allocated_die=per_die_tps,
        goodput_tps_per_used_die=cluster_tps / kpis.used_dies,
    )
    sku = "Ascend910_9362" if bundle.hardware_sku.upper() == "A3" else bundle.hardware_sku
    case, _, _ = compose_clean_case("qwen3-8b", sku, tp=kpis.allocated_dies, layers=1)
    hardware = resolve_hardware_env(case.machine)
    graph_id = canonical_sha256(project_json(bundle.operators))
    phase: Literal["prefill", "decode"] = "prefill" if bundle.phase == "prefill" else "decode"
    width = (bundle.tokens_per_seq, bundle.tokens_per_seq)
    scope = CertificationScope(
        f"tp={kpis.allocated_dies}", phase, "eager", (), 1, (bundle.sequences, bundle.sequences),
        (bundle.context_tokens, bundle.context_tokens), width if phase == "decode" else (0, 0),
        width if phase == "prefill" else (0, 0),
    )
    admission = probe_admission(bundle.model_name, graph_id, hardware.canonical_sku, scope)
    memory = bundle.memory_ledger
    receipt = EvaluatedOriginReceipt(
        graph_id, hardware, "model", (),
        MemoryCapacityReceipt(
            memory.die_hbm_capacity_bytes, memory.usable_hbm_bytes, 0, 0, 0, memory.max_stage_hbm_bytes,
            memory.max_stage_hbm_bytes, memory.usable_hbm_bytes - memory.max_stage_hbm_bytes, memory.fits_hbm,
        ),
        summary, Metric.unobserved(),
        admission_mode=admission.admission_mode, provenance_tier=admission.provenance_tier,
        five_tuple_key=Slot.of(admission.five_tuple_key), scope_sha256=admission.scope_sha256,
        ledger_sha256=admission.ledger_sha256,
    )
    kpis = replace(
        kpis,
        step_latency_ms=Metric.present(span_ns / NS_PER_MS),
        goodput_cluster_tps=Metric.present(cluster_tps),
        goodput_tps_per_allocated_die=Metric.present(per_die_tps),
        goodput_tps_per_used_die=Metric.present(summary.goodput_tps_per_used_die),
    )
    values = {field.name: getattr(bundle, field.name) for field in fields(ExportBundle)}
    values.update(
        graph_id=graph_id,
        step_span_ns=span_ns,
        step_span_us=summary.step_span_us,
        throughput_tokens_per_s=cluster_tps,
        throughput_per_die_tokens_per_s=per_die_tps,
        kpi_receipt=Slot.of(kpis),
        origin_receipt_sha256=receipt.receipt_sha256,
        effective_config={
            **bundle.effective_config,
            "provenance_tier": receipt.provenance_tier.value,
            "admission_mode": receipt.admission_mode.value,
            "scope_sha256": receipt.scope_sha256,
            "ledger_sha256": receipt.ledger_sha256,
        },
    )
    return seal_delivery(SurfaceExportBundle(
        **values,
        winner_origin_sha256=receipt.receipt_sha256,
        evaluated_origins=(receipt,),
    ))
