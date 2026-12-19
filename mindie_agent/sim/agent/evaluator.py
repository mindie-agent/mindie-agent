# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-frontend 3-layer counterfactual evaluator (config / logical_graph / physical_plan / combine).

[Role] Compile, screen via ``modeling.decision.screen_regions``, deduplicate via
  ``realized_execution_sha256``, and replay counterfactual interventions across
  all three intervention layers plus ``combine`` on the real Engine.
[Invariants]
  * All prepared arms and evaluation results carry
    ``admission_tier="counterfactual_hypothesis"``.
  * Hard lower bounds ``L_hard`` and conditional bounds ``L_cond`` come directly
    from ``modeling.decision.screen_regions`` (0% false pruning).
  * Modifying leaf work/stream/capture on physical/graph arms always seals a
    canonical ``PhysicalKernelPlan`` and executes on ``CanonicalOriginSpine.evaluate``.
[Timeouts & Locks] Pure in-memory compilation and Engine replay; no locks.
[Side-Effect Policy] Read-only over baseline state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, TypeVar, get_args

from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
)
from mindie_agent.sim.frontend.driver import _compute_realized_execution_sha256
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, evaluate_physical_plan
from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey, canonical_sha256
from mindie_agent.sim.ir.comparison import COUNTERFACTUAL_ADMISSION_TIER
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.origin_receipt import ReceiptScope
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.resolve import (
    ResolvedStep,
    compute_resident_memory,
    resolve_scenario,
    resolve_step,
)
from mindie_agent.sim.spec.override_codec import GRAPH_MODE_ALIASES
from mindie_agent.sim.spec.overrides import UNSET, Maybe
from mindie_agent.sim.spec.types import (
    CollectiveStartupMode,
    FeatureTrackKind,
    GraphCaptureMode,
    HcclExpansionMode,
    MatrixComputePolicy,
    MoeCommModeKind,
    SimulationSpec,
    SpeculationMethod,
    TaskQueueLevelSpec,
    WorkloadRole,
)

from .analysis import match_scope_occurrences, screen_scope_bounds
from .intervene import (
    ConfigValue,
    InterventionSpec,
    PlanIntervention,
    decode_config_changes,
    decode_plan_intervention,
)

_NS_PER_US_INT: Final[int] = 1_000
_LitT = TypeVar("_LitT", bound=str)

_MOE_MODES: tuple[MoeCommModeKind, ...] = get_args(MoeCommModeKind)
_FEATURE_TRACKS: tuple[FeatureTrackKind, ...] = get_args(FeatureTrackKind)
_HCCL_MODES: tuple[HcclExpansionMode, ...] = get_args(HcclExpansionMode)
_SPEC_METHODS: tuple[SpeculationMethod, ...] = get_args(SpeculationMethod)
_WORKLOAD_ROLES: tuple[WorkloadRole, ...] = ("colocated", "pd_prefill", "pd_decode", "pd_disaggregated", "diffusion")
_COLLECTIVE_STARTUPS: tuple[CollectiveStartupMode, ...] = get_args(CollectiveStartupMode)
_MATRIX_POLICIES: tuple[MatrixComputePolicy, ...] = get_args(MatrixComputePolicy)
_QUEUE_LEVELS: tuple[TaskQueueLevelSpec, ...] = get_args(TaskQueueLevelSpec)


def _maybe_int(val: ConfigValue, key: str) -> Maybe[int]:
    if val is UNSET:
        return UNSET
    if type(val) is int:
        return val
    raise ModelingError(f"config_intervention_expected_int:{key}:{val!r}")


def _maybe_bool(val: ConfigValue, key: str) -> Maybe[bool]:
    if val is UNSET:
        return UNSET
    if type(val) is bool:
        return val
    raise ModelingError(f"config_intervention_expected_bool:{key}:{val!r}")


def _maybe_str(val: ConfigValue, key: str) -> Maybe[str]:
    if val is UNSET:
        return UNSET
    if isinstance(val, str):
        return val
    raise ModelingError(f"config_intervention_expected_str:{key}:{val!r}")


def _maybe_float(val: ConfigValue, key: str) -> Maybe[float]:
    if val is UNSET:
        return UNSET
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            return float(val)
        except OverflowError as exc:
            raise ModelingError(f"config_intervention_expected_float:{key}") from exc
    raise ModelingError(f"config_intervention_expected_float:{key}:{val!r}")


def _maybe_lit(val: ConfigValue, choices: tuple[_LitT, ...], key: str) -> Maybe[_LitT]:
    if val is UNSET:
        return UNSET
    for item in choices:
        if val == item:
            return item
    raise ModelingError(f"config_intervention_invalid_literal:{key}:{val!r}")


def _maybe_graph(val: ConfigValue, key: str) -> Maybe[GraphCaptureMode]:
    if val is UNSET:
        return UNSET
    if isinstance(val, str) and val in GRAPH_MODE_ALIASES:
        return GRAPH_MODE_ALIASES[val]
    raise ModelingError(f"config_intervention_invalid_literal:{key}:{val!r}")


def _maybe_tq(val: ConfigValue, key: str) -> Maybe[TaskQueueLevelSpec]:
    if val is UNSET:
        return UNSET
    for level in _QUEUE_LEVELS:
        if type(val) is int and val == level:
            return level
    raise ModelingError(f"config_intervention_invalid_task_queue_level:{key}:{val!r}")


def _req_str(val: ConfigValue, key: str) -> str:
    if isinstance(val, str):
        return val
    raise ModelingError(f"config_intervention_expected_str:{key}:{val!r}")


def _req_int(val: ConfigValue, key: str) -> int:
    if type(val) is int:
        return val
    raise ModelingError(f"config_intervention_expected_int:{key}:{val!r}")


_SpecUpdater = Callable[[SimulationSpec, ConfigValue, str], SimulationSpec]
_SPEC_FIELD_UPDATERS: Final[MappingProxyType[str, _SpecUpdater]] = MappingProxyType({
    "opt.quant": lambda s, v, k: s.with_opt(quant=_maybe_str(v, k)),
    "opt.kv_cache_dtype": lambda s, v, k: s.with_opt(kv_cache_dtype=_maybe_str(v, k)),
    "opt.indexer_kv_dtype": lambda s, v, k: s.with_opt(indexer_kv_dtype=_maybe_str(v, k)),
    "opt.graph_capture": lambda s, v, k: s.with_opt(graph_capture=_maybe_graph(v, k)),
    "opt.torch_compile": lambda s, v, k: s.with_opt(torch_compile=_maybe_bool(v, k)),
    "opt.npugraph_ex": lambda s, v, k: s.with_opt(npugraph_ex=_maybe_bool(v, k)),
    "opt.flashcomm1": lambda s, v, k: s.with_opt(flashcomm1=_maybe_bool(v, k)),
    "opt.fused_mc2": lambda s, v, k: s.with_opt(fused_mc2=_maybe_int(v, k)),
    "opt.prefill_mc2": lambda s, v, k: s.with_opt(prefill_mc2=_maybe_bool(v, k)),
    "opt.force_eplb": lambda s, v, k: s.with_opt(force_eplb=_maybe_bool(v, k)),
    "opt.mlapo": lambda s, v, k: s.with_opt(mlapo=_maybe_bool(v, k)),
    "opt.multistream_shared_expert": lambda s, v, k: s.with_opt(multistream_shared_expert=_maybe_bool(v, k)),
    "opt.sfa_dcp_sharded_indexer": lambda s, v, k: s.with_opt(sfa_dcp_sharded_indexer=_maybe_bool(v, k)),
    "opt.moe_comm_mode": lambda s, v, k: s.with_opt(moe_comm_mode=_maybe_lit(v, _MOE_MODES, k)),
    "opt.engram_cpu_offload": lambda s, v, k: s.with_opt(engram_cpu_offload=_maybe_bool(v, k)),
    "opt.sparse_kv_offload": lambda s, v, k: s.with_opt(sparse_kv_offload=_maybe_bool(v, k)),
    "opt.feature_track": lambda s, v, k: s.with_opt(feature_track=_maybe_lit(v, _FEATURE_TRACKS, k)),
    "parallel.tp": lambda s, v, k: s.with_parallel(tp=_maybe_int(v, k)),
    "parallel.dp": lambda s, v, k: s.with_parallel(dp=_maybe_int(v, k)),
    "parallel.ep": lambda s, v, k: s.with_parallel(ep=_maybe_int(v, k)),
    "parallel.pp": lambda s, v, k: s.with_parallel(pp=_maybe_int(v, k)),
    "parallel.pcp": lambda s, v, k: s.with_parallel(pcp=_maybe_int(v, k)),
    "parallel.dcp": lambda s, v, k: s.with_parallel(dcp=_maybe_int(v, k)),
    "parallel.sp": lambda s, v, k: s.with_parallel(sp=_maybe_bool(v, k)),
    "parallel.shared_expert_dp": lambda s, v, k: s.with_parallel(shared_expert_dp=_maybe_bool(v, k)),
    "parallel.redundant_experts_per_rank": lambda s, v, k: s.with_parallel(redundant_experts_per_rank=_maybe_int(v, k)),
    "env.stack": lambda s, v, k: s.with_env(stack=_maybe_str(v, k)),
    "env.stack_pin": lambda s, v, k: s.with_env(stack_pin=_maybe_str(v, k)),
    "env.cann_version": lambda s, v, k: s.with_env(cann_version=_maybe_str(v, k)),
    "env.hccl_op_expansion_mode": lambda s, v, k: s.with_env(hccl_op_expansion_mode=_maybe_lit(v, _HCCL_MODES, k)),
    "env.hccl_buffsize_mib": lambda s, v, k: s.with_env(hccl_buffsize_mib=_maybe_int(v, k)),
    "env.hccl_buffsize_ep_mib": lambda s, v, k: s.with_env(hccl_buffsize_ep_mib=_maybe_int(v, k)),
    "env.task_queue_level": lambda s, v, k: s.with_env(task_queue_level=_maybe_tq(v, k)),
    "speculation.method": lambda s, v, k: s.with_speculation(method=_maybe_lit(v, _SPEC_METHODS, k)),
    "speculation.proposal_tokens": lambda s, v, k: s.with_speculation(proposal_tokens=_maybe_int(v, k)),
    "speculation.acceptance_length": lambda s, v, k: s.with_speculation(acceptance_length=_maybe_float(v, k)),
    "speculation.recover_ssm": lambda s, v, k: s.with_speculation(recover_ssm=_maybe_bool(v, k)),
    "workload.block_size": lambda s, v, k: s.with_workload(block_size=_maybe_int(v, k)),
    "workload.max_model_len": lambda s, v, k: s.with_workload(max_model_len=_maybe_int(v, k)),
    "workload.max_num_seqs": lambda s, v, k: s.with_workload(max_num_seqs=_maybe_int(v, k)),
    "workload.max_num_batched_tokens": lambda s, v, k: s.with_workload(max_num_batched_tokens=_maybe_int(v, k)),
    "workload.role": lambda s, v, k: s.with_workload(role=_maybe_lit(v, _WORKLOAD_ROLES, k)),
    "hardware.sku": lambda s, v, k: s.with_hardware(sku=_req_str(v, k)),
    "hardware.num_devices": lambda s, v, k: s.with_hardware(num_devices=_req_int(v, k)),
    "hardware.ranks_per_node": lambda s, v, k: s.with_hardware(ranks_per_node=_maybe_int(v, k)),
    "expert.layers": lambda s, v, k: s.with_expert(layers=_maybe_int(v, k)),
    "expert.n_routed_experts": lambda s, v, k: s.with_expert(n_routed_experts=_maybe_int(v, k)),
    "expert.num_experts_per_tok": lambda s, v, k: s.with_expert(num_experts_per_tok=_maybe_int(v, k)),
    "expert.collective_startup_mode": lambda s, v, k: s.with_expert(
        collective_startup_mode=_maybe_lit(v, _COLLECTIVE_STARTUPS, k),
    ),
    "expert.matrix_compute_policy": lambda s, v, k: s.with_expert(
        matrix_compute_policy=_maybe_lit(v, _MATRIX_POLICIES, k),
    ),
})


_CONFIG_NAMES: Final[MappingProxyType[str, str]] = MappingProxyType({
    **{name: name for name in _SPEC_FIELD_UPDATERS},
    **{name.split(".")[1]: name for name in _SPEC_FIELD_UPDATERS if name.startswith(("opt.", "parallel."))},
    "parallel.cp": "parallel.dcp", "cp": "parallel.dcp",
})


def flatten_interventions(intervention: InterventionSpec) -> tuple[InterventionSpec, ...]:
    if intervention.layer != "combined":
        return (intervention,)
    out: list[InterventionSpec] = []
    for sub in intervention.constituents:
        out.extend(flatten_interventions(sub))
    return tuple(out)


def _scale_work_terms(
    work: ResourceWorkTerms,
    *,
    hbm_scale: float,
    compute_scale: float,
    comm_scale: float,
) -> ResourceWorkTerms:
    return replace(
        work,
        aic_flops=tuple((prec, flops * compute_scale) for prec, flops in work.aic_flops),
        aiv_ops=work.aiv_ops * compute_scale,
        aiv_ops_by_dtype=tuple((prec, ops * compute_scale) for prec, ops in work.aiv_ops_by_dtype),
        hbm_read_bytes=max(0.0, work.hbm_read_bytes * hbm_scale),
        hbm_write_bytes=max(0.0, work.hbm_write_bytes * hbm_scale),
        mte2_aic_bytes=max(0.0, work.mte2_aic_bytes * hbm_scale),
        mte2_aiv_bytes=max(0.0, work.mte2_aiv_bytes * hbm_scale),
        mte3_bytes=max(0.0, work.mte3_bytes * hbm_scale),
        hccl_bytes=max(0.0, work.hccl_bytes * comm_scale),
    )


def _scale_stage(
    stage: LeafStageSpec,
    *,
    hbm_scale: float,
    compute_scale: float,
    comm_scale: float,
) -> LeafStageSpec:
    scaled_accesses = tuple(
        replace(
            acc,
            logical_bytes=max(0, round(acc.logical_bytes * hbm_scale)),
            aligned_bytes=max(0, round(acc.aligned_bytes * hbm_scale)),
            miss_bytes=max(0, round(acc.miss_bytes * hbm_scale)),
            hit_bytes=max(0, round(acc.hit_bytes * hbm_scale)),
            dram_service_bytes=max(0.0, acc.dram_service_bytes * hbm_scale),
        )
        for acc in stage.hbm_accesses
    )
    return replace(
        stage,
        work=_scale_work_terms(stage.work, hbm_scale=hbm_scale, compute_scale=compute_scale, comm_scale=comm_scale),
        hbm_accesses=scaled_accesses,
    )


def _scale_leaf_program(
    program: LeafExecutionProgram,
    *,
    hbm_scale: float,
    compute_scale: float,
    comm_scale: float,
    floor_scale: float,
) -> LeafExecutionProgram:
    stages = tuple(
        _scale_stage(st, hbm_scale=hbm_scale, compute_scale=compute_scale, comm_scale=comm_scale)
        for st in program.stages
    )
    waves = tuple(
        replace(
            wave,
            phases=tuple(
                WavePhaseSpec(
                    ph.phase_id,
                    tuple(
                        _scale_stage(st, hbm_scale=hbm_scale, compute_scale=compute_scale, comm_scale=comm_scale)
                        for st in ph.stages
                    ),
                    repeat_count=ph.repeat_count,
                )
                for ph in wave.phases
            ),
        )
        for wave in program.tile_waves
    )
    total = _scale_work_terms(
        program.total_work, hbm_scale=hbm_scale, compute_scale=compute_scale, comm_scale=comm_scale,
    )
    floor = replace(program.floor, minimum_ms=program.floor.minimum_ms * floor_scale)
    return replace(program, stages=stages, tile_waves=waves, total_work=total, floor=floor)


def _sealed_item_key(item: tuple[OccurrenceKey, LeafExecutionProgram]) -> OccurrenceKey:
    return item[0]


def apply_plan_intervention(
    compiled: EvaluatedCounterfactualPlan,
    intervention: PlanIntervention,
) -> tuple[EvaluatedCounterfactualPlan, tuple[str, ...]]:
    """Apply a ``logical_graph`` or ``physical_plan`` intervention onto a sealed ``PhysicalKernelPlan``."""
    plan = compiled.physical_plan
    matched = set(match_scope_occurrences(plan, intervention.target_scope))
    if not matched:
        raise ModelingError(f"counterfactual_scope_matched_zero_ops:{intervention.arm_id}:{intervention.target_scope}")
    hbm_scale = intervention.hbm_scale
    compute_scale = intervention.compute_scale
    comm_scale = intervention.comm_scale
    floor_scale = intervention.floor_scale

    from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment

    scenario = compiled.step.scenario
    spine = CanonicalOriginSpine.from_deployment(
        resolve_deployment(scenario), deployment_primitives(scenario), resource_fusion=False,
    )
    sealed_map: dict[OccurrenceKey, LeafExecutionProgram] = dict(plan.sealed_leaf_programs)
    need_leaf_scale = any(abs(s - 1.0) > 1e-12 for s in (hbm_scale, compute_scale, comm_scale, floor_scale))
    new_kbr: list[tuple[int, tuple[PhysicalKernelOp, ...]]] = []
    for rank, ops in plan.kernels_by_rank:
        updated_ops: list[PhysicalKernelOp] = []
        for op in ops:
            if op.occurrence_key not in matched:
                updated_ops.append(op)
                continue
            new_op = op
            if intervention.stream_id.present:
                new_op = replace(new_op, stream_id=intervention.stream_id.value)
            if intervention.capture_mode.present:
                new_op = replace(new_op, capture_mode=intervention.capture_mode.value)
            if need_leaf_scale:
                base_prog = (
                    sealed_map[op.occurrence_key] if op.occurrence_key in sealed_map
                    else spine.lower_kernel(new_op, plan.hardware_env).source
                )
                sealed_map[op.occurrence_key] = _scale_leaf_program(
                    base_prog,
                    hbm_scale=hbm_scale,
                    compute_scale=compute_scale,
                    comm_scale=comm_scale,
                    floor_scale=floor_scale,
                )
            updated_ops.append(new_op)
        new_kbr.append((rank, tuple(updated_ops)))

    sealed_items = tuple(sorted(sealed_map.items(), key=_sealed_item_key))
    updated_plan = replace(
        plan,
        kernels_by_rank=tuple(new_kbr),
        sealed_leaf_programs=sealed_items,
    )
    base_sha = _compute_realized_execution_sha256(updated_plan, compiled.step.effective_table_sha256)
    realized_sha = (
        canonical_sha256((base_sha, sealed_items)) if sealed_items else base_sha
    )
    extra_assumptions: list[str] = []
    if intervention.layer == "logical_graph":
        extra_assumptions.append(f"logical_graph_hypothesis_unverified_on_silicon:{intervention.arm_id}")
    elif intervention.layer == "physical_plan":
        extra_assumptions.append(f"physical_plan_hypothesis_unverified_on_silicon:{intervention.arm_id}")
    return (
        replace(
            compiled,
            physical_plan=updated_plan,
            realized_execution_sha256=realized_sha,
        ),
        tuple(extra_assumptions),
    )


@dataclass(frozen=True, slots=True)
class EvaluatedCounterfactualPlan:
    """Internal compiled payload handed from ``prepare()`` to ``replay()``."""

    step: ResolvedStep
    physical_plan: PhysicalKernelPlan
    scope: ReceiptScope
    realized_execution_sha256: str

    @classmethod
    def from_compiled(cls, compiled: FrontendCompiledStep) -> EvaluatedCounterfactualPlan:
        built = compiled.build_result
        return cls(built.step, compiled.physical_plan, built.request.scope, compiled.realized_execution_sha256)


def compile_base_and_record(
    step: ResolvedStep,
    *,
    kv_pool_num_blocks: int | None,
) -> tuple[FrontendCompiledStep, ModelingExecution]:
    compiled = admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)
    receipt, execution = record_plan_execution(compiled.physical_plan, compiled.build_result.request.scope)
    return replace(compiled, evaluated_origin=Slot.of(receipt)), execution


def compile_three_layer_intervention(
    base_step: ResolvedStep,
    intervention: InterventionSpec,
    *,
    record_baseline: Callable[[ResolvedStep], tuple[EvaluatedCounterfactualPlan, ModelingExecution]],
    kv_pool_num_blocks: int | None,
    target_ns: int | None,
) -> tuple[
    bool,
    str,
    str,
    str,
    str,
    int | None,
    str,
    int | None,
    str,
    tuple[str, ...],
    EvaluatedCounterfactualPlan | None,
]:
    """Compile config/logical_graph/physical_plan/combined arm and compute proven bounds."""
    atoms = flatten_interventions(intervention)
    cfg_atoms = tuple(decode_config_changes(a.changes, _CONFIG_NAMES) for a in atoms if a.layer == "config")
    plan_atoms = tuple(decode_plan_intervention(a) for a in atoms if a.layer in {"logical_graph", "physical_plan"})

    hard_ns: int | None = None
    hard_ref = ""
    cond_ns: int | None = None
    cond_ref = ""
    extra_assumptions: list[str] = []

    if not cfg_atoms and plan_atoms:
        # Config arms compile their own plan, including mixed config/plan arms.
        base_compiled, base_execution = record_baseline(base_step)
        # Pure localized logical_graph/physical_plan intervention on baseline plan:
        # screen_regions gives mathematically proven L_hard and L_cond (0% false pruning).
        combined_scope = tuple(tok for atom in plan_atoms for tok in atom.target_scope)
        if target_ns is not None and target_ns > 0:
            hard_ns, hard_ref, cond_ns, cond_ref, _ = screen_scope_bounds(
                base_execution,
                base_compiled.physical_plan,
                arm_id=intervention.arm_id,
                target_scope=combined_scope,
                target_ns=target_ns,
            )
        working = base_compiled
        spec_digest = base_step.spec_digest
        resolved_digest = base_step.resolved_digest
    else:
        cand_spec = base_step.scenario.spec
        for cfg in cfg_atoms:
            for change in cfg:
                update = _SPEC_FIELD_UPDATERS[change.field]
                cand_spec = update(cand_spec, change.value, change.field)
        cand_spec = replace(cand_spec, admission_tier=COUNTERFACTUAL_ADMISSION_TIER)
        cand_scenario = resolve_scenario(cand_spec, enforce_production_admission=False)
        mem = compute_resident_memory(cand_scenario)
        if mem.is_oom:
            return (
                False,
                mem.oom_reason,
                cand_scenario.spec_digest,
                cand_scenario.resolved_digest,
                "",
                None,
                "",
                None,
                "",
                (),
                None,
            )
        cand_step = resolve_step(cand_scenario, base_step.request)
        working = EvaluatedCounterfactualPlan.from_compiled(
            admit_and_compile_step(cand_step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False),
        )
        spec_digest = cand_step.spec_digest
        resolved_digest = cand_step.resolved_digest

    for atom in plan_atoms:
        working, atom_assumptions = apply_plan_intervention(working, atom)
        extra_assumptions.extend(atom_assumptions)

    return (
        True,
        "",
        spec_digest,
        resolved_digest,
        working.realized_execution_sha256,
        hard_ns,
        hard_ref,
        cond_ns,
        cond_ref,
        tuple(extra_assumptions),
        working,
    )


def replay_counterfactual_plan(payload: EvaluatedCounterfactualPlan) -> int:
    receipt = evaluate_physical_plan(payload.physical_plan, scope=payload.scope)
    s = receipt.summary
    span_ns = s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
    return span_ns
