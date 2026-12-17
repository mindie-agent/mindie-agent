# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet spec/resolve/frontend helpers shared by tests/sim/modeling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
    build_logical_graph,
    evaluate_compiled_step,
)
from mindie_agent.sim.frontend.driver import (
    _build_parallel_topology,
    _compute_realized_execution_sha256,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.conservation import (
    StepBoundary,
    VerifiedLogicalProgram,
    admit_logical_graph,
)
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, SpeculativeContract
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling.comparison import compare_plans
from mindie_agent.sim.modeling.opportunity_engine import ModelingReplay
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.resolve import ResolvedScenario, ResolvedStep, resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import ReplayOptions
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
    WorkloadSpec,
)
from mindie_agent.sim.spec.overrides import UnsetType
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    GraphCaptureMode,
    MoeCommModeKind,
    StepWorkloadRequest,
)

_CAPTURE_ALIAS: dict[str, GraphCaptureMode] = {
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
}

_MOE_COMM_ALIAS: dict[str, MoeCommModeKind] = {
    "auto": "auto",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "alltoallv": "alltoallv",
    "mc2": "mc2",
    "dynamic": "dynamic",
    "ep_alltoall": "ep_alltoall",
}


@dataclass(frozen=True, slots=True)
class CompiledModelingStep:
    """Typed clean-sheet compilation result for modeling tests."""

    spec: SimulationSpec
    scenario: ResolvedScenario
    step: ResolvedStep
    case: Case
    verified_program: VerifiedLogicalProgram
    logical_graph: LogicalModelGraph
    physical_plan: PhysicalKernelPlan
    evaluated_origin: Slot[EvaluatedOriginReceipt]
    compiled: FrontendCompiledStep


def admission_tier_for(mode: SimulationAdmissionMode) -> AdmissionTier:
    """Map Stage-E admission enum to L0 SimulationSpec admission_tier."""
    if mode == SimulationAdmissionMode.CERTIFIED_SHIPPING:
        return "certified_shipping"
    return "structural_probe"


def build_modeling_spec(
    model: str,
    sku: str,
    *,
    layers: int | None = None,
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    pp: int = 1,
    sp: bool | None = None,
    shared_expert_dp: bool | None = None,
    quant: str | None = None,
    capture: str | None = None,
    moe_comm_mode: str | None = None,
    fused_mc2: int | None = None,
    multistream_shared_expert: bool | None = None,
    force_eplb: bool | None = None,
    stack: str = "vllm_ascend",
    stack_pin: str | None = None,
    installed_providers: Sequence[str] | None = None,
    concurrency: int | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    num_devices: int | None = None,
) -> SimulationSpec:
    """Build a canonical L0 SimulationSpec from modeling test parameters."""
    devices = num_devices if num_devices is not None else max(tp * dp * pp, ep * pp, 1)
    cap_mode: GraphCaptureMode | UnsetType = _CAPTURE_ALIAS[capture] if capture is not None else UNSET
    comm_mode: MoeCommModeKind | UnsetType = _MOE_COMM_ALIAS[moe_comm_mode] if moe_comm_mode is not None else UNSET
    return SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=devices),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pp=pp,
            sp=sp if sp is not None else UNSET,
            shared_expert_dp=shared_expert_dp if shared_expert_dp is not None else UNSET,
        ),
        env=RuntimeEnv(
            stack=stack,
            stack_pin=stack_pin if stack_pin is not None else UNSET,
            installed_providers=frozenset(installed_providers) if installed_providers is not None else UNSET,
        ),
        opt=OptimizationSpec(
            quant=quant if quant is not None else UNSET,
            graph_capture=cap_mode,
            moe_comm_mode=comm_mode,
            fused_mc2=fused_mc2 if fused_mc2 is not None else UNSET,
            multistream_shared_expert=(
                multistream_shared_expert if multistream_shared_expert is not None else UNSET
            ),
            force_eplb=force_eplb if force_eplb is not None else UNSET,
        ),
        workload=WorkloadSpec(
            concurrency=concurrency if concurrency is not None else UNSET,
            prompt_tokens=prompt_tokens if prompt_tokens is not None else UNSET,
            output_tokens=output_tokens if output_tokens is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if layers is not None else UNSET),
        admission_tier=admission_tier_for(admission_mode),
    )


def make_step_workload(
    phase: Literal["decode", "prefill"],
    *,
    batch: int = 1,
    tokens: int = 1,
    context: int = 16,
) -> StepWorkloadRequest:
    """Create a dynamic DecodeRequest or PrefillRequest for resolve_step."""
    if phase == "prefill":
        return PrefillRequest(bs=batch, prompt_len=tokens, prefix_len=0)
    return DecodeRequest(bs=batch, ctx=context)


def _compile_with_table_slot(
    step: ResolvedStep,
    table_slot: Slot[PrimitiveTable],
    *,
    evaluate: bool,
) -> FrontendCompiledStep:
    build_res = build_logical_graph(step)
    built_graph = build_res
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=table_slot, resource_fusion=False)
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    req = built_graph.request
    count = req.sequences if isinstance(req.sequences, int) else sum(req.sequences)
    batch = sum(len(g) for g in dict(built_graph.request.requests_by_replica).values()) or count
    parallel_topo = _build_parallel_topology(built_graph.deployment, env)
    role_raw = env.stack_policy.role
    dep_role: Literal["colocated", "pd_prefill", "pd_decode"] = (
        "pd_prefill" if role_raw == "pd_prefill" else "pd_decode" if role_raw == "pd_decode" else "colocated"
    )
    sp = step.scenario.speculation
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = (
        "eagle3" if sp.method == "eagle" else sp.method
    )
    spec_contract = (
        SpeculativeContract(spec_method, sp.proposal_tokens, sp.expected_acceptance_length)
        if spec_method != "none" and sp.proposal_tokens > 0
        else SpeculativeContract("none", 0, 1.0)
    )
    graph_phase: StepPhase = "prefill" if req.phase == "prefill" else "decode"
    raw_graph = LogicalModelGraph(
        model_id=built_graph.deployment.contract.model.name,
        checkpoint_quant=env.checkpoint_quant,
        parallel=parallel_topo,
        phase=graph_phase,
        role=dep_role,
        batch_size=batch,
        prompt_tokens=req.tokens,
        context_tokens=req.context,
        speculative=spec_contract,
        nodes_by_rank=build_res.nodes_by_rank,
        lowering_binding_sha256=canonical_sha256((
            req,
            env.quant_plan_digest,
            env.lowering_plan_digest,
            env.feature_plan,
        )),
    )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, count, req.scope)
    src_ctx = replace(
        ObligationDerivationContext.from_runtime(built_graph.deployment.runtime),
        folded_mqsmla=env.feature_plan.fusions.mqsmla_dsl_544_320,
        sample_prefill_logits=True,
    )
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(dict(built_graph.request.requests_by_replica).items())))
    source_ledger = derive_source_ledger(
        built_graph.deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary,
    )
    packed = {
        (replica, node.op_id): tuple(p.port for p in node.ports.packed_projection_slices)
        for replica, nodes in raw_graph.nodes_by_rank
        for node in nodes
        if node.ports.packed_projection_slices
    }
    bound_graph = bind_logical_boundary(
        raw_graph,
        built_graph.deployment.contract.model,
        src_ctx,
        ledger_req,
        src_boundary,
        packed_projection_ports=packed,
    )
    verified_program = admit_logical_graph(bound_graph, source_ledger, materialized_boundary=True)
    physical_plan = spine.compile_logical_program(
        verified_program,
        environment=env,
        request=req,
        request_views=dict(built_graph.request.requests_by_replica),
        resource_fusion=False,
    )
    eff_sha = (
        table_slot.value.canonical_envelope_sha256()
        if table_slot.present
        else step.effective_table_sha256
    )
    realized_sha = _compute_realized_execution_sha256(physical_plan, eff_sha)
    evaluated: Slot[EvaluatedOriginReceipt] = (
        Slot.of(spine.evaluate(physical_plan, scope=req.scope)) if evaluate else EMPTY_SLOT
    )
    return FrontendCompiledStep(
        build_result=build_res,
        environment=env,
        source_ledger=source_ledger,
        verified_program=verified_program,
        physical_plan=physical_plan,
        evaluated_origin=evaluated,
        realized_execution_sha256=realized_sha,
    )


def compile_modeling_step(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    primitive_table: PrimitiveTable | None = None,
    use_default_spine_table: bool = False,
    evaluate: bool = False,
    enforce_production_admission: bool = False,
) -> CompiledModelingStep:
    """Compile a SimulationSpec + StepWorkloadRequest via resolve -> frontend -> spine."""
    scenario = resolve_scenario(spec, enforce_production_admission=enforce_production_admission)
    step = resolve_step(scenario, request)
    needs_spine_table = (
        primitive_table is not None
        or use_default_spine_table
        or scenario.hardware.primitive_table.sku != scenario.hardware.sku
        or not scenario.hardware.primitive_table.provenance.calibrated
    )
    if not needs_spine_table:
        compiled = admit_and_compile_step(step, evaluate=evaluate)
    else:
        table_slot: Slot[PrimitiveTable] = (
            Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT
        )
        compiled = _compile_with_table_slot(step, table_slot, evaluate=evaluate)
    built_graph = compiled.build_result
    return CompiledModelingStep(
        spec=spec,
        scenario=scenario,
        step=step,
        case=built_graph.deployment.as_case(),
        verified_program=compiled.verified_program,
        logical_graph=compiled.verified_program.graph,
        physical_plan=compiled.physical_plan,
        evaluated_origin=compiled.evaluated_origin,
        compiled=compiled,
    )


def evaluate_modeling_spec(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    primitive_table: PrimitiveTable | None = None,
    use_default_spine_table: bool = False,
) -> ModelingReport:
    """Compile and build a conserved ModelingReport without legacy SDK wrappers."""
    compiled = compile_modeling_step(
        spec,
        request,
        primitive_table=primitive_table,
        use_default_spine_table=use_default_spine_table,
        evaluate=False,
    )
    _, execution = record_plan_execution(compiled.physical_plan, compiled.compiled.build_result.request.scope)
    return build_modeling_report(execution)


def evaluate_step_spec(
    spec: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    primitive_table: PrimitiveTable | None = None,
    use_default_spine_table: bool = False,
) -> CompiledModelingStep:
    """Compile and evaluate a step on the real Engine via clean-sheet frontend."""
    compiled = compile_modeling_step(
        spec,
        request,
        primitive_table=primitive_table,
        use_default_spine_table=use_default_spine_table,
        evaluate=True,
    )
    if not compiled.evaluated_origin.present:
        evaluated = evaluate_compiled_step(compiled.compiled)
        return replace(compiled, evaluated_origin=evaluated.evaluated_origin, compiled=evaluated)
    return compiled


def compare_modeling_specs(
    baseline: SimulationSpec,
    request: StepWorkloadRequest,
    *,
    alternatives: Iterable[tuple[str, SimulationSpec]] = (),
    target_reduction_pct: int = 10,
    local_fusion: bool = True,
    local_trials: bool = False,
    primitive_table: PrimitiveTable | None = None,
    use_default_spine_table: bool = False,
    replay: ReplayOptions | None = None,
) -> ModelingComparison:
    """Compile baseline and alternative specs and compare via modeling.comparison.compare_plans."""
    if replay is not None and replay.event_limit is not None:
        raise ModelingError("comparison_complete_step_required")
    if type(target_reduction_pct) is not int or not 0 < target_reduction_pct < 100:
        raise ModelingError("comparison_invalid_target_reduction")
    alt_items = tuple(alternatives)
    seen_names: set[str] = {"baseline"}
    for name, alt_spec in alt_items:
        if not name.strip() or name in seen_names:
            raise ModelingError("comparison_ambiguous_trial")
        seen_names.add(name)
        if (
            alt_spec.model != baseline.model
            or alt_spec.hardware.sku != baseline.hardware.sku
            or alt_spec.hardware.num_devices != baseline.hardware.num_devices
            or alt_spec.env.stack != baseline.env.stack
            or alt_spec.workload != baseline.workload
        ):
            raise ModelingError("comparison_changed_workload_or_stack")
    base = compile_modeling_step(
        baseline,
        request,
        primitive_table=primitive_table,
        use_default_spine_table=use_default_spine_table,
        evaluate=False,
    )
    base_replay = ModelingReplay(base.physical_plan, base.logical_graph, base.compiled.build_result.request.scope)
    alt_replays: list[tuple[str, ModelingReplay]] = []
    for name, alt_spec in alt_items:
        alt = compile_modeling_step(
            alt_spec,
            request,
            primitive_table=primitive_table,
            use_default_spine_table=use_default_spine_table,
            evaluate=False,
        )
        alt_replays.append((name, ModelingReplay(alt.physical_plan, alt.logical_graph, alt.compiled.build_result.request.scope)))
    return compare_plans(
        base_replay,
        tuple(alt_replays),
        target_reduction_pct=target_reduction_pct,
        local_fusion=local_fusion,
        local_trials=local_trials,
    )
