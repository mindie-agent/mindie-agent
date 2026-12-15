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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Final, Literal, TypeVar

from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
    evaluate_compiled_step,
)
from mindie_agent.sim.frontend.driver import _compute_realized_execution_sha256
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey, canonical_sha256
from mindie_agent.sim.ir.comparison import COUNTERFACTUAL_ADMISSION_TIER
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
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
    HcclExpansionMode,
    MatrixComputePolicy,
    MoeCommModeKind,
    SimulationSpec,
    SpeculationMethod,
    TaskQueueLevelSpec,
    WorkloadRole,
)

from .analysis import match_scope_occurrences, screen_scope_bounds
from .intervene import InterventionSpec, InterventionValue

_NS_PER_US_INT: Final[int] = 1_000
_LitT = TypeVar("_LitT", bound=str)

_GRAPH_CAPTURE_MAP = GRAPH_MODE_ALIASES
_MOE_COMM_MAP: Final[Mapping[str, MoeCommModeKind]] = {
    "auto": "auto",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "alltoallv": "alltoallv",
    "mc2": "mc2",
    "dynamic": "dynamic",
    "ep_alltoall": "ep_alltoall",
}
_FEATURE_TRACK_MAP: Final[Mapping[str, FeatureTrackKind]] = {
    "shipping": "shipping",
    "proposed": "proposed",
    "target": "target",
    "eager": "eager",
}
_HCCL_MODE_MAP: Final[Mapping[str, HcclExpansionMode]] = {
    "AIV": "AIV",
    "AI_CPU": "AI_CPU",
    "CCU_SCHED": "CCU_SCHED",
    "CCU_MS": "CCU_MS",
    "SDMA": "SDMA",
    "HOST": "HOST",
    "HOST_TS": "HOST_TS",
}
_SPEC_METHOD_MAP: Final[Mapping[str, SpeculationMethod]] = {
    "none": "none",
    "mtp": "mtp",
    "eagle": "eagle",
    "eagle3": "eagle3",
    "dflash": "dflash",
    "dflash2": "dflash2",
    "dspark": "dspark",
    "ngram": "ngram",
    "draft_model": "draft_model",
}
_WORKLOAD_ROLE_MAP: Final[Mapping[str, WorkloadRole]] = {
    "colocated": "colocated",
    "pd_prefill": "pd_prefill",
    "pd_decode": "pd_decode",
    "pd_disaggregated": "pd_disaggregated",
    "diffusion": "diffusion",
}
_COLLECTIVE_STARTUP_MAP: Final[Mapping[str, CollectiveStartupMode]] = {
    "calibrated": "calibrated",
    "zero": "zero",
    "nominal": "nominal",
}
_MATRIX_POLICY_MAP: Final[Mapping[str, MatrixComputePolicy]] = {
    "native": "native",
    "fallback_bf16": "fallback_bf16",
    "strict": "strict",
}
_TQ_LEVEL_MAP: Final[Mapping[int, TaskQueueLevelSpec]] = {0: 0, 1: 1, 2: 2}
PhysicalCaptureMode = Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
_PHYS_CAPTURE_MAP: Final[Mapping[str, PhysicalCaptureMode]] = {
    "eager": "eager",
    "none": "eager",
    "aclgraph_piecewise": "aclgraph_piecewise",
    "piecewise": "aclgraph_piecewise",
    "aclgraph_full": "aclgraph_full",
    "full": "aclgraph_full",
}


def _maybe_int(val: InterventionValue, key: str) -> Maybe[int]:
    if val is UNSET:
        return UNSET
    if type(val) is int:
        return val
    raise ModelingError(f"config_intervention_expected_int:{key}:{val!r}")


def _maybe_bool(val: InterventionValue, key: str) -> Maybe[bool]:
    if val is UNSET:
        return UNSET
    if type(val) is bool:
        return val
    raise ModelingError(f"config_intervention_expected_bool:{key}:{val!r}")


def _maybe_str(val: InterventionValue, key: str) -> Maybe[str]:
    if val is UNSET:
        return UNSET
    if isinstance(val, str):
        return val
    raise ModelingError(f"config_intervention_expected_str:{key}:{val!r}")


def _maybe_float(val: InterventionValue, key: str) -> Maybe[float]:
    if val is UNSET:
        return UNSET
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    raise ModelingError(f"config_intervention_expected_float:{key}:{val!r}")


def _maybe_lit(val: InterventionValue, table: Mapping[str, _LitT], key: str) -> Maybe[_LitT]:
    if val is UNSET:
        return UNSET
    if isinstance(val, str) and val in table:
        return table[val]
    raise ModelingError(f"config_intervention_invalid_literal:{key}:{val!r}")


def _maybe_tq(val: InterventionValue, key: str) -> Maybe[TaskQueueLevelSpec]:
    if val is UNSET:
        return UNSET
    if type(val) is int and val in _TQ_LEVEL_MAP:
        return _TQ_LEVEL_MAP[val]
    raise ModelingError(f"config_intervention_invalid_task_queue_level:{key}:{val!r}")


def _req_str(val: InterventionValue, key: str) -> str:
    if isinstance(val, str):
        return val
    raise ModelingError(f"config_intervention_expected_str:{key}:{val!r}")


def _req_int(val: InterventionValue, key: str) -> int:
    if type(val) is int:
        return val
    raise ModelingError(f"config_intervention_expected_int:{key}:{val!r}")


_SpecUpdater = Callable[[SimulationSpec, InterventionValue, str], SimulationSpec]
_SPEC_FIELD_UPDATERS: Final[Mapping[str, _SpecUpdater]] = {
    "opt.quant": lambda s, v, k: s.with_opt(quant=_maybe_str(v, k)),
    "opt.kv_cache_dtype": lambda s, v, k: s.with_opt(kv_cache_dtype=_maybe_str(v, k)),
    "opt.indexer_kv_dtype": lambda s, v, k: s.with_opt(indexer_kv_dtype=_maybe_str(v, k)),
    "opt.graph_capture": lambda s, v, k: s.with_opt(graph_capture=_maybe_lit(v, _GRAPH_CAPTURE_MAP, k)),
    "opt.torch_compile": lambda s, v, k: s.with_opt(torch_compile=_maybe_bool(v, k)),
    "opt.npugraph_ex": lambda s, v, k: s.with_opt(npugraph_ex=_maybe_bool(v, k)),
    "opt.flashcomm1": lambda s, v, k: s.with_opt(flashcomm1=_maybe_bool(v, k)),
    "opt.fused_mc2": lambda s, v, k: s.with_opt(fused_mc2=_maybe_int(v, k)),
    "opt.prefill_mc2": lambda s, v, k: s.with_opt(prefill_mc2=_maybe_bool(v, k)),
    "opt.force_eplb": lambda s, v, k: s.with_opt(force_eplb=_maybe_bool(v, k)),
    "opt.mlapo": lambda s, v, k: s.with_opt(mlapo=_maybe_bool(v, k)),
    "opt.multistream_shared_expert": lambda s, v, k: s.with_opt(multistream_shared_expert=_maybe_bool(v, k)),
    "opt.sfa_dcp_sharded_indexer": lambda s, v, k: s.with_opt(sfa_dcp_sharded_indexer=_maybe_bool(v, k)),
    "opt.moe_comm_mode": lambda s, v, k: s.with_opt(moe_comm_mode=_maybe_lit(v, _MOE_COMM_MAP, k)),
    "opt.engram_cpu_offload": lambda s, v, k: s.with_opt(engram_cpu_offload=_maybe_bool(v, k)),
    "opt.sparse_kv_offload": lambda s, v, k: s.with_opt(sparse_kv_offload=_maybe_bool(v, k)),
    "opt.feature_track": lambda s, v, k: s.with_opt(feature_track=_maybe_lit(v, _FEATURE_TRACK_MAP, k)),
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
    "env.hccl_op_expansion_mode": lambda s, v, k: s.with_env(hccl_op_expansion_mode=_maybe_lit(v, _HCCL_MODE_MAP, k)),
    "env.hccl_buffsize_mib": lambda s, v, k: s.with_env(hccl_buffsize_mib=_maybe_int(v, k)),
    "env.hccl_buffsize_ep_mib": lambda s, v, k: s.with_env(hccl_buffsize_ep_mib=_maybe_int(v, k)),
    "env.task_queue_level": lambda s, v, k: s.with_env(task_queue_level=_maybe_tq(v, k)),
    "speculation.method": lambda s, v, k: s.with_speculation(method=_maybe_lit(v, _SPEC_METHOD_MAP, k)),
    "speculation.proposal_tokens": lambda s, v, k: s.with_speculation(proposal_tokens=_maybe_int(v, k)),
    "speculation.acceptance_length": lambda s, v, k: s.with_speculation(acceptance_length=_maybe_float(v, k)),
    "speculation.recover_ssm": lambda s, v, k: s.with_speculation(recover_ssm=_maybe_bool(v, k)),
    "workload.block_size": lambda s, v, k: s.with_workload(block_size=_maybe_int(v, k)),
    "workload.max_model_len": lambda s, v, k: s.with_workload(max_model_len=_maybe_int(v, k)),
    "workload.max_num_seqs": lambda s, v, k: s.with_workload(max_num_seqs=_maybe_int(v, k)),
    "workload.max_num_batched_tokens": lambda s, v, k: s.with_workload(max_num_batched_tokens=_maybe_int(v, k)),
    "workload.role": lambda s, v, k: s.with_workload(role=_maybe_lit(v, _WORKLOAD_ROLE_MAP, k)),
    "hardware.sku": lambda s, v, k: s.with_hardware(sku=_req_str(v, k)),
    "hardware.num_devices": lambda s, v, k: s.with_hardware(num_devices=_req_int(v, k)),
    "hardware.ranks_per_node": lambda s, v, k: s.with_hardware(ranks_per_node=_maybe_int(v, k)),
    "expert.layers": lambda s, v, k: s.with_expert(layers=_maybe_int(v, k)),
    "expert.n_routed_experts": lambda s, v, k: s.with_expert(n_routed_experts=_maybe_int(v, k)),
    "expert.num_experts_per_tok": lambda s, v, k: s.with_expert(num_experts_per_tok=_maybe_int(v, k)),
    "expert.collective_startup_mode": lambda s, v, k: s.with_expert(
        collective_startup_mode=_maybe_lit(v, _COLLECTIVE_STARTUP_MAP, k),
    ),
    "expert.matrix_compute_policy": lambda s, v, k: s.with_expert(
        matrix_compute_policy=_maybe_lit(v, _MATRIX_POLICY_MAP, k),
    ),
}


def apply_spec_change(spec: SimulationSpec, key: str, val: InterventionValue) -> SimulationSpec:
    if isinstance(val, Mapping):
        updated = spec
        for sub_key, sub_val in val.items():
            updated = apply_spec_change(updated, f"{key}.{sub_key}", sub_val)
        return updated
    updater = _SPEC_FIELD_UPDATERS.get(key)
    if updater is None and "." not in key:
        updater = _SPEC_FIELD_UPDATERS.get(f"opt.{key}") or _SPEC_FIELD_UPDATERS.get(f"parallel.{key}")
    if updater is None:
        raise ModelingError(f"unsupported_config_intervention_field:{key}")
    return updater(spec, val, key)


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


def _extract_scale(changes: Mapping[str, InterventionValue], key: str, default: float) -> float:
    raw = changes.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw < 0.0:
        raise ModelingError(f"counterfactual_invalid_scale:{key}:{raw!r}")
    return float(raw)


def apply_plan_intervention(
    compiled: FrontendCompiledStep,
    intervention: InterventionSpec,
) -> tuple[FrontendCompiledStep, tuple[str, ...]]:
    """Apply a ``logical_graph`` or ``physical_plan`` intervention onto a sealed ``PhysicalKernelPlan``."""
    plan = compiled.physical_plan
    matched = set(match_scope_occurrences(plan, intervention.target_scope))
    if not matched:
        raise ModelingError(f"counterfactual_scope_matched_zero_ops:{intervention.arm_id}:{intervention.target_scope}")
    changes = dict(intervention.changes)
    work_scale = _extract_scale(changes, "work_scale", 1.0)
    hbm_scale = _extract_scale(changes, "hbm_scale", work_scale)
    compute_scale = _extract_scale(changes, "compute_scale", work_scale)
    comm_scale = _extract_scale(changes, "comm_scale", work_scale)
    floor_scale = _extract_scale(changes, "floor_scale", min(hbm_scale, compute_scale, comm_scale))
    if (
        (changes.get("fuse_hbm_traffic") is True or changes.get("fusion") is not None)
        and "hbm_scale" not in changes
        and "work_scale" not in changes
    ):
        hbm_scale = 0.5
    stream_override = changes.get("stream_id")
    if stream_override is not None and (type(stream_override) is not int or stream_override < 0):
        raise ModelingError(f"counterfactual_invalid_stream_id:{stream_override!r}")
    cap_raw = changes.get("capture_mode")
    cap_override: PhysicalCaptureMode | None = None
    if cap_raw is not None:
        if not isinstance(cap_raw, str) or cap_raw not in _PHYS_CAPTURE_MAP:
            raise ModelingError(f"counterfactual_invalid_capture_mode:{cap_raw!r}")
        cap_override = _PHYS_CAPTURE_MAP[cap_raw]

    bridge = compiled.build_result.bridge
    spine = CanonicalOriginSpine(
        bridge.case, primitive_table=Slot.of(bridge.primitive_table), resource_fusion=False,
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
            if isinstance(stream_override, int):
                new_op = replace(new_op, stream_id=stream_override)
            if cap_override is not None:
                new_op = replace(new_op, capture_mode=cap_override)
            if need_leaf_scale:
                base_prog = sealed_map.get(op.occurrence_key)
                if base_prog is None:
                    base_prog = spine.lower_kernel(new_op, plan.hardware_env).source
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
    base_sha = _compute_realized_execution_sha256(updated_plan, compiled.effective_table_sha256)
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
            evaluated_origin=Slot(),
            realized_execution_sha256=realized_sha,
        ),
        tuple(extra_assumptions),
    )


@dataclass(frozen=True, slots=True)
class EvaluatedCounterfactualPlan:
    """Internal compiled payload handed from ``prepare()`` to ``replay()``."""

    compiled: FrontendCompiledStep
    spec_digest: str
    resolved_digest: str


def compile_base_and_record(
    step: ResolvedStep,
    *,
    kv_pool_num_blocks: int | None,
) -> tuple[FrontendCompiledStep, ModelingExecution]:
    compiled = admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)
    _, execution = record_plan_execution(compiled.physical_plan, compiled.build_result.bridge.request.scope)
    return compiled, execution


def compile_three_layer_intervention(
    base_step: ResolvedStep,
    base_compiled: FrontendCompiledStep,
    base_execution: ModelingExecution,
    intervention: InterventionSpec,
    *,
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
    cfg_atoms = tuple(a for a in atoms if a.layer == "config")
    plan_atoms = tuple(a for a in atoms if a.layer in {"logical_graph", "physical_plan"})

    hard_ns: int | None = None
    hard_ref = ""
    cond_ns: int | None = None
    cond_ref = ""
    extra_assumptions: list[str] = []

    if not cfg_atoms and plan_atoms:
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
            for key, val in cfg.changes:
                cand_spec = apply_spec_change(cand_spec, key, val)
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
        working = admit_and_compile_step(cand_step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)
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
        EvaluatedCounterfactualPlan(working, spec_digest, resolved_digest),
    )


def replay_counterfactual_plan(payload: EvaluatedCounterfactualPlan) -> tuple[FrontendCompiledStep, int]:
    evaluated = evaluate_compiled_step(payload.compiled)
    receipt = evaluated.evaluated_origin.value
    s = receipt.summary
    span_ns = s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
    return evaluated, span_ns
