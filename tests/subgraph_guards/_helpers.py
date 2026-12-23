# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet Spec -> Resolve -> Frontend -> Engine helpers for ``tests/subgraph_guards/``."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from mindie_agent.sim.frontend import (
    FrontendBuildResult,
    FrontendCompiledStep,
    admit_and_compile_step,
    build_logical_graph,
)
from mindie_agent.sim.frontend.diffusion import (
    build_diffusion_graph,
    compile_diffusion_step,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan
from mindie_agent.sim.resolve import ResolvedScenario, ResolvedStep, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import Deployment, resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.scenario_contracts import ScenarioContract
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
)
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    FeatureTrackKind,
    GraphCaptureMode,
    MoeCommModeKind,
    SpeculationMethod,
    WorkloadRole,
)

# Canonical SKUs backed by sealed L0 primitive tables in _data/primitives/manifest.json.
SKU_A2: Final[str] = "Ascend910B4"
SKU_A3_9362: Final[str] = "Ascend910_9362"
SKU_A3_9382: Final[str] = "Ascend910_9382"
SKU_A5_DT_9572: Final[str] = "Ascend950DT_9572"
SKU_A5_DT: Final[str] = "Ascend950DT_9582"
SKU_A5_PR: Final[str] = "Ascend950PR_9579"

MANIFEST_SKUS: Final[tuple[tuple[str, str], ...]] = (
    (SKU_A3_9362, "A3"),
    (SKU_A3_9382, "A3"),
    (SKU_A5_DT_9572, "A5"),
    (SKU_A5_DT, "A5"),
    (SKU_A5_PR, "A5"),
    (SKU_A2, "A2"),
)

_SKU_TO_MANIFEST: Final[dict[str, str]] = {
    "Ascend910B4-1": SKU_A2,
    "Ascend910B4/Ascend910B4-1": SKU_A2,
    "Ascend950DT": SKU_A5_DT,
    "Ascend950DT_9581": SKU_A5_DT,
    "Ascend950DT_tilelang": SKU_A5_DT,
    "Ascend950PR": SKU_A5_PR,
    "Ascend950PR_958b": SKU_A5_PR,
}

_CAPTURE_MAP: Final[dict[str, GraphCaptureMode]] = {
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
}

_MOE_COMM_MAP: Final[dict[str, MoeCommModeKind]] = {
    "auto": "auto",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "alltoallv": "alltoallv",
    "mc2": "mc2",
    "always_mc2": "mc2",
    "dynamic": "dynamic",
    "ep_alltoall": "ep_alltoall",
}

_STACK_MAP: Final[dict[str, str]] = {
    "vllm-ascend": "vllm_ascend",
    "vllm_ascend": "vllm_ascend",
    "diffusion-native": "diffusion_native",
    "diffusion_native": "diffusion_native",
    "ideal-target": "ideal_target",
    "ideal_target": "ideal_target",
    "mindie": "mindie_llm",
    "mindie-llm": "mindie_llm",
    "mindie_llm": "mindie_llm",
    "sglang": "sglang",
}


@dataclass(frozen=True, slots=True)
class ResolvedContracts:
    """Static L2 scenario paired with bridged backend contracts."""

    spec: SimulationSpec
    scenario: ResolvedScenario
    case: Case
    scenario_contract: ScenarioContract
    quant_plan: RuntimeQuantPlan
    lowering_plan: StackLoweringPlan


def canonical_manifest_sku(sku: str) -> str:
    """Resolve hardware alias/variant to its sealed L0 primitive-table SKU."""
    return _SKU_TO_MANIFEST.get(sku, sku)


def build_spec(
    model: str,
    sku: str = SKU_A5_DT,
    *,
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    sp: bool | None = None,
    num_devices: int | None = None,
    ranks_per_node: int | None = None,
    linear_sharding: Sequence[tuple[str, int]] | None = None,
    pcp_o_proj_weight_sharding: bool | None = None,
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    graph_capture: str | None = None,
    feature_track: FeatureTrackKind | None = None,
    moe_comm_mode: str | None = None,
    fused_mc2: int | None = None,
    force_eplb: bool | None = None,
    multistream_shared_expert: bool | None = None,
    sfa_dcp_sharded_indexer: bool | None = None,
    stack: str | None = None,
    stack_pin: str | None = None,
    installed_providers: frozenset[str] | None = None,
    spec_method: SpeculationMethod | None = None,
    proposal_tokens: int | None = None,
    acceptance_length: float | None = None,
    recover_ssm: bool | None = None,
    allow_synthetic_gqa_draft: bool | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    concurrency: int | None = None,
    block_size: int | None = None,
    max_num_seqs: int | None = None,
    role: WorkloadRole | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    layers: int | None = None,
    diffusion_options: Mapping[str, object] | Sequence[tuple[str, str]] | None = None,
    admission_tier: AdmissionTier = "structural_probe",
) -> SimulationSpec:
    """Construct a typed L0 ``SimulationSpec`` without legacy dict round-trips."""
    resolved_sku = canonical_manifest_sku(sku)
    total_devices = num_devices if num_devices is not None else max(dp * tp * pp * pcp, ep * pp, 1)
    cap_mode = _CAPTURE_MAP[graph_capture] if graph_capture is not None else UNSET
    comm_mode = _MOE_COMM_MAP[moe_comm_mode] if moe_comm_mode is not None else UNSET
    norm_stack = _STACK_MAP.get(stack, stack) if stack is not None else UNSET
    diff_pairs: tuple[tuple[str, str], ...] | None = None
    if diffusion_options is not None:
        if isinstance(diffusion_options, Mapping):
            diff_pairs = tuple((str(k), str(v)) for k, v in diffusion_options.items())
        else:
            diff_pairs = tuple((str(k), str(v)) for k, v in diffusion_options)

    return SimulationSpec(
        model=model,
        hardware=HardwareTarget(
            sku=resolved_sku,
            num_devices=total_devices,
            ranks_per_node=ranks_per_node if ranks_per_node is not None else UNSET,
        ),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pp=pp,
            pcp=pcp,
            dcp=dcp,
            sp=sp if sp is not None else UNSET,
            linear_sharding=tuple(linear_sharding) if linear_sharding is not None else UNSET,
            pcp_o_proj_weight_sharding=(
                pcp_o_proj_weight_sharding if pcp_o_proj_weight_sharding is not None else UNSET
            ),
        ),
        env=RuntimeEnv(
            stack=norm_stack,
            stack_pin=stack_pin if stack_pin is not None else UNSET,
            installed_providers=installed_providers if installed_providers is not None else UNSET,
        ),
        opt=OptimizationSpec(
            quant=quant if quant is not None else UNSET,
            kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
            indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
            graph_capture=cap_mode,
            feature_track=feature_track if feature_track is not None else UNSET,
            moe_comm_mode=comm_mode,
            fused_mc2=fused_mc2 if fused_mc2 is not None else UNSET,
            force_eplb=force_eplb if force_eplb is not None else UNSET,
            multistream_shared_expert=(
                multistream_shared_expert if multistream_shared_expert is not None else UNSET
            ),
            sfa_dcp_sharded_indexer=(
                sfa_dcp_sharded_indexer if sfa_dcp_sharded_indexer is not None else UNSET
            ),
        ),
        speculation=SpeculationSpec(
            method=spec_method if spec_method is not None else UNSET,
            proposal_tokens=proposal_tokens if proposal_tokens is not None else UNSET,
            acceptance_length=acceptance_length if acceptance_length is not None else UNSET,
            recover_ssm=recover_ssm if recover_ssm is not None else UNSET,
            allow_synthetic_gqa_draft=(
                allow_synthetic_gqa_draft if allow_synthetic_gqa_draft is not None else UNSET
            ),
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens if prompt_tokens is not None else UNSET,
            output_tokens=output_tokens if output_tokens is not None else UNSET,
            concurrency=concurrency if concurrency is not None else UNSET,
            block_size=block_size if block_size is not None else UNSET,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
            role=role if role is not None else UNSET,
            ttft_slo_ms=ttft_slo_ms if ttft_slo_ms is not None else UNSET,
            tpot_slo_ms=tpot_slo_ms if tpot_slo_ms is not None else UNSET,
        ),
        expert=ExpertOverrides(
            layers=layers if layers is not None else UNSET,
            diffusion_options=diff_pairs if diff_pairs else UNSET,
        ),
        admission_tier=admission_tier,
    )


def resolve_contracts(
    spec: SimulationSpec,
    *,
    enforce_production_admission: bool = False,
) -> ResolvedContracts:
    """Resolve static L2 scenario and deployment it to typed backend contracts."""
    scenario = resolve_scenario(spec, enforce_production_admission=enforce_production_admission)
    deployment = resolve_deployment(scenario)
    case = deployment.as_case()
    sc = deployment.contract
    qp = deployment.contract.quant_plan
    lp = deployment.contract.lowering_plan
    return ResolvedContracts(
        spec=spec,
        scenario=scenario,
        case=case,
        scenario_contract=sc,
        quant_plan=qp,
        lowering_plan=lp,
    )


def _scope_dit_deployment(step: ResolvedStep, deployment: Deployment) -> Deployment:
    """Align ``dit_config`` stream counts when ``expert.layers`` slices a DiT model."""
    model = deployment.contract.model
    if not model.lowering_hints.dit_config.present:
        return deployment
    dit = model.lowering_hints.dit_config.value
    total = dit.double_stream_layers + dit.single_stream_layers
    if total == model.layers:
        return deployment
    dual = min(dit.double_stream_layers, model.layers)
    single = max(0, model.layers - dual)
    scoped_dit = replace(dit, double_stream_layers=dual, single_stream_layers=single)
    scoped_model = replace(
        model,
        lowering_hints=replace(model.lowering_hints, dit_config=Slot.of(scoped_dit)),
    )
    cleared_adm = replace(
        deployment.runtime.admission,
        model_checkpoint_fingerprint="",
        effective_quant_class="",
    )
    return replace(
        deployment,
        contract=replace(deployment.contract, model=scoped_model),
        runtime=replace(deployment.runtime, admission=cleared_adm),
    )


def build_clean_graph(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    enforce_production_admission: bool = False,
) -> FrontendBuildResult:
    """Build a clean-sheet L5 logical graph without legacy lowering paths."""
    scenario = resolve_scenario(spec, enforce_production_admission=enforce_production_admission)
    step = resolve_step(scenario, request)
    if step.phase == "denoise" or scenario.model_spec.lowering_hints.dit_config.present:
        deployment = _scope_dit_deployment(step, resolve_deployment(step.scenario))
        return build_diffusion_graph(step, deployment, resolve_step_request(step))
    return build_logical_graph(step)


def compile_clean_step(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    evaluate: bool = True,
    enforce_production_admission: bool = False,
) -> FrontendCompiledStep:
    """Compile and optionally Engine-evaluate a clean-sheet step."""
    scenario = resolve_scenario(spec, enforce_production_admission=enforce_production_admission)
    step = resolve_step(scenario, request)
    if step.phase == "denoise" or scenario.model_spec.lowering_hints.dit_config.present:
        deployment = _scope_dit_deployment(step, resolve_deployment(step.scenario))
        return compile_diffusion_step(step, deployment, evaluate=evaluate)
    return admit_and_compile_step(step, evaluate=evaluate)


def evaluate_clean_modeling(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
) -> tuple[FrontendCompiledStep, EvaluatedOriginReceipt, ModelingReport]:
    """Compile a step, record one real Engine execution, and derive its ``ModelingReport``."""
    compiled = compile_clean_step(spec, request, evaluate=False)
    scope = compiled.build_result.request.scope
    receipt, execution = record_plan_execution(compiled.physical_plan, scope)
    report = build_modeling_report(execution)
    return replace(compiled, evaluated_origin=Slot.of(receipt)), receipt, report


def rank_nodes(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    replica: int = 0,
) -> tuple[LogicalOpNode, ...]:
    """Return logical nodes for one replica."""
    for r, nodes in nodes_by_rank:
        if r == replica:
            return nodes
    raise KeyError(f"replica {replica} not found in nodes_by_rank")


def flat_nodes(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
) -> tuple[LogicalOpNode, ...]:
    """Flatten logical nodes across all replicas."""
    return tuple(n for _, nodes in nodes_by_rank for n in nodes)


def flat_kernels(plan: PhysicalKernelPlan) -> tuple[PhysicalKernelOp, ...]:
    """Flatten physical kernels across all ranks."""
    return tuple(k for _, ks in plan.kernels_by_rank for k in ks)


def find_op(nodes: Sequence[LogicalOpNode], op_id: str) -> LogicalOpNode:
    """Return the unique logical node matching ``op_id``."""
    matches = [n for n in nodes if n.op_id == op_id]
    assert len(matches) == 1, f"expected 1 node for {op_id}, found {len(matches)}"
    return matches[0]


def find_op_suffix(
    nodes: Sequence[LogicalOpNode],
    suffix: str,
    *,
    layer: int | None = None,
) -> LogicalOpNode:
    """Return the first logical node matching ``suffix`` (and optional ``layer``)."""
    for n in nodes:
        if (layer is None or n.layer_idx == layer) and n.op_id.endswith(suffix):
            return n
    raise AssertionError(f"no node matching suffix={suffix!r} layer={layer!r}")


def pd_handoff_plan(prefill: Case, decode: Case, *, tokens: int) -> Mapping[str, object]:
    """Compute exact disaggregated PD KV/state handoff plan between clean-sheet cases."""
    return compute_pd_handoff_plan(prefill, decode, tokens=tokens)


def assert_conserved_report(receipt: EvaluatedOriginReceipt, report: ModelingReport) -> None:
    """Assert exact resource-attribution and lower-bound conservation."""
    assert report.t_sim_ns == receipt.summary.step_span_ns > 0
    assert sum(ns for _, ns in report.attribution.by_resource_ns) == report.t_sim_ns
    bounds = report.bounds
    assert 0 < bounds.l_hw_global_ns <= bounds.l_arch_practical_ns <= report.t_sim_ns
    assert bounds.gaps.total_ns == report.t_sim_ns - bounds.l_hw_global_ns


__all__ = [
    "MANIFEST_SKUS",
    "SKU_A2",
    "SKU_A3_9362",
    "SKU_A3_9382",
    "SKU_A5_DT",
    "SKU_A5_PR",
    "DecodeRequest",
    "DenoiseRequest",
    "PrefillRequest",
    "ResolvedContracts",
    "VerifyRequest",
    "assert_conserved_report",
    "build_clean_graph",
    "build_spec",
    "canonical_manifest_sku",
    "compile_clean_step",
    "evaluate_clean_modeling",
    "find_op",
    "find_op_suffix",
    "flat_kernels",
    "flat_nodes",
    "pd_handoff_plan",
    "rank_nodes",
    "resolve_contracts",
]
