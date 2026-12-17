# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run comparable, compiled alternatives through the same physical evaluator.

[Role] Guard scenario identity before reporting measured simulation deltas.
[Invariants] A proposal is a plan and logical graph, never a caller-supplied time.
[Timeouts & Locks] One replay per distinct alternative under the active deadline.
[Side-Effect Policy] Does not edit the baseline graph, sealed plan or runtime.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import HcclOpExpansionMode, KernelId, ModelingError, OccurrenceKey
from mindie_agent.sim.ir.comparison import LocalIntervention
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import DEFAULT_MODELING_TRIALS
from mindie_agent.sim.ir.op_semantics import (
    LinearSemantics,
    RoundingMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.origin_receipt import ReceiptScope
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.step import MS_PER_SECOND
from mindie_agent.sim.sweep.mapreduce import (
    MIN_GRANTED_WORKERS,
    map_ordered,
    resolve_parallel_workers,
)

from .attribution import capture_execution, physical_pipe
from .contracts import (
    ModelingExecution,
    OptimizationKind,
    OptimizationOpportunity,
    same_placement_allocation,
    same_replay_workload,
)

# Both Cube output dimensions are tiled in 16-element fractals.
_CUBE_FRACTAL = 16


@dataclass(frozen=True, slots=True)
class OptimizationTrial:
    kind: OptimizationKind
    plan: PhysicalKernelPlan
    logical_graph: LogicalModelGraph

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OptimizationKind):
            raise ModelingError("modeling_unknown_trial_kind")
        if self.plan.logical_graph_sha256 != self.logical_graph.logical_graph_sha256:
            raise ModelingError("modeling_trial_graph_mismatch")


@dataclass(frozen=True, slots=True)
class ModelingReplay:
    plan: PhysicalKernelPlan
    logical_graph: LogicalModelGraph
    scope: ReceiptScope
    alternatives: tuple[OptimizationTrial, ...] = ()
    max_trials: int | Literal["unlimited"] = DEFAULT_MODELING_TRIALS
    discover: bool = True
    jobs: int | str | None = None

    def __post_init__(self) -> None:
        if self.max_trials != "unlimited" and (type(self.max_trials) is not int or self.max_trials <= 0):
            raise ModelingError("modeling_positive_trial_budget_required")
        if self.plan.logical_graph_sha256 != self.logical_graph.logical_graph_sha256:
            raise ModelingError("modeling_baseline_graph_mismatch")
        if not self.plan.execution_envelope.present or self.plan.execution_envelope.value.replay_scope.step_scope != self.scope:
            raise ModelingError("modeling_baseline_scope_mismatch")
        keys = {
            (trial.kind, trial.logical_graph.logical_graph_sha256,
             trial.plan.resolved_deployment_sha256, trial.plan.physical_plan_sha256)
            for trial in self.alternatives
        }
        if len(keys) != len(self.alternatives):
            raise ModelingError("modeling_duplicate_alternative")

    def validate(self, execution: ModelingExecution) -> None:
        if (execution.trace.physical_plan_sha256 != self.plan.physical_plan_sha256
                or execution.trace.primitive_table_sha256 != self.plan.execution_envelope.value.primitive_supply.primitive_table_sha256):
            raise ModelingError("modeling_baseline_execution_mismatch")


def kernel_id(op: PhysicalKernelOp) -> KernelId:
    replica, stage, die, name = op.occurrence_key
    if name.startswith("hex.") or not all(c.isascii() and (c.isalnum() or c in "_.:/@+-") for c in name):
        name = "hex." + name.encode("utf-8").hex()
    return KernelId(f"{replica}:{stage}:{die}:{name}")


def _published_totals(graph: LogicalModelGraph) -> Counter[tuple[str, tuple[int, ...]]]:
    dp_world = graph.parallel.dp * graph.parallel.external_dp
    materialized = len(graph.nodes_by_rank)
    scale = dp_world if materialized == 1 and dp_world > 1 else 1
    totals: Counter[tuple[str, tuple[int, ...]]] = Counter()
    for _, _, _, kind, shape in graph.published_outputs:
        rows = shape[0] if shape else 1
        totals[kind, shape[1:]] += rows * scale
    return totals


def _state_planes(graph: LogicalModelGraph) -> set[tuple[int, str]]:
    return {(layer_idx, plane) for _, layer_idx, plane, _, _, _, _ in graph.state_effects}


def _global_batch(graph: LogicalModelGraph) -> int:
    dp_world = graph.parallel.dp * graph.parallel.external_dp
    materialized = len(graph.nodes_by_rank)
    scale = dp_world if materialized == 1 and dp_world > 1 else 1
    return graph.batch_size * scale


def validate_replay_pair(replay: ModelingReplay, other: PhysicalKernelPlan, alternative: LogicalModelGraph) -> None:
    """Require the same workload, execution scope and source of calibration."""
    original, graph = replay.plan, replay.logical_graph
    if other.logical_graph_sha256 != alternative.logical_graph_sha256:
        raise ModelingError("modeling_trial_graph_mismatch")
    envelope, candidate = original.execution_envelope.value, other.execution_envelope.value
    if (original.hardware_env != other.hardware_env or original.stack_id != other.stack_id
            or not same_placement_allocation(envelope.placement_physics, candidate.placement_physics)
            or envelope.primitive_supply.primitive_table_sha256 != candidate.primitive_supply.primitive_table_sha256
            or envelope.admission_mode != candidate.admission_mode or envelope.provenance_tier != candidate.provenance_tier
            or envelope.replay_scope != candidate.replay_scope):
        raise ModelingError("modeling_trial_environment_mismatch")
    same_topo = graph.parallel == alternative.parallel
    if (graph.model_id != alternative.model_id or graph.phase != alternative.phase or graph.role != alternative.role
            or _global_batch(graph) != _global_batch(alternative)
            or graph.prompt_tokens != alternative.prompt_tokens
            or graph.context_tokens != alternative.context_tokens or graph.speculative != alternative.speculative):
        raise ModelingError("modeling_trial_workload_mismatch")
    if same_topo:
        if graph.published_outputs != alternative.published_outputs or graph.state_effects != alternative.state_effects:
            raise ModelingError("modeling_trial_workload_mismatch")
        if _layers(graph) != _layers(alternative):
            raise ModelingError("modeling_trial_layer_mismatch")
    else:
        if (_published_totals(graph) != _published_totals(alternative)
                or _state_planes(graph) != _state_planes(alternative)):
            raise ModelingError("modeling_trial_workload_mismatch")
        if _model_layers(graph) != _model_layers(alternative):
            raise ModelingError("modeling_trial_layer_mismatch")
    if not same_replay_workload(original, other):
        raise ModelingError("modeling_trial_request_mismatch")


def _compatible(replay: ModelingReplay, trial: OptimizationTrial) -> None:
    validate_replay_pair(replay, trial.plan, trial.logical_graph)
    graph, alternative = replay.logical_graph, trial.logical_graph
    baseline, variant = _kernels(replay.plan), _kernels(trial.plan)
    if trial.kind == OptimizationKind.ACL_GRAPH and not (
        any(op.capture_mode == "eager" for op in baseline)
        and sum(op.capture_mode != "eager" for op in variant) > sum(op.capture_mode != "eager" for op in baseline)
    ):
        raise ModelingError("modeling_trial_capture_unchanged")
    if trial.kind == OptimizationKind.QUANTIZATION and (
        graph.checkpoint_quant.layer_bindings == alternative.checkpoint_quant.layer_bindings
        and graph.checkpoint_quant.post_load_weight_abi == alternative.checkpoint_quant.post_load_weight_abi
    ):
        raise ModelingError("modeling_trial_quantization_unchanged")


def _layers(graph: LogicalModelGraph) -> set[tuple[int, int]]:
    return {(replica, node.layer_idx) for replica, nodes in graph.nodes_by_rank for node in nodes if node.layer_idx >= 0}


def _model_layers(graph: LogicalModelGraph) -> set[int]:
    return {node.layer_idx for _, nodes in graph.nodes_by_rank for node in nodes if node.layer_idx >= 0}


def _kernels(plan: PhysicalKernelPlan) -> tuple[PhysicalKernelOp, ...]:
    return tuple(op for _, rank in plan.kernels_by_rank for op in rank)


def _offload_rows(execution: ModelingExecution) -> Counter[str]:
    """Require actual shared-RC grants charged against a measured P20 rate."""
    totals: Counter[str] = Counter()
    capacities = {row.name: row.rate for row in execution.trace.resources}
    for task in execution.tasks:
        for row, amount in task.demand:
            if physical_pipe(row) not in {"host_rc", "pcie_rc"} or amount <= 0:
                continue
            direction = row.rsplit(":", 1)[-1]
            if direction not in {"h2d", "d2h"}:
                raise ModelingError("modeling_offload_direction_required")
            band = execution.primitive_table.cell("P20_host_dma_sync").band(f"host_rc_{direction}_bytes_per_s")
            if not band.p50.present or not band.n_samples or capacities[row] > band.p50.value / MS_PER_SECOND:
                raise ModelingError("modeling_offload_measured_rc_required")
            totals[direction] += round(amount)
    return totals


def _cube_owners(execution: ModelingExecution) -> dict[OccurrenceKey, int]:
    """Count distinct physical owners of productive Cube grants per invocation."""
    owners: defaultdict[OccurrenceKey, set[int]] = defaultdict(set)
    for task in execution.tasks:
        if not task.occurrence.present:
            continue
        key = task.occurrence.value
        row = f"die:{key[2]}:cube"
        if any(name == row and amount > 0 for name, amount in task.demand):
            for placed, units in task.placement:
                if placed == row:
                    owners[key].update(units)
    return {key: len(ids) for key, ids in owners.items()}


def _retile_preserved(before: LeafExecutionProgram, after: LeafExecutionProgram) -> bool:
    if not before.shipping_tiling.present or not after.shipping_tiling.present:
        return False
    old, new = before.shipping_tiling.value, after.shipping_tiling.value
    return (
        old.tile_k == new.tile_k and old.split_k == new.split_k == 1
        and old.layout_a == new.layout_a and old.layout_b == new.layout_b
        and before.useful_flops.status == "present" and before.useful_flops == after.useful_flops
        and before.stream_overlap == after.stream_overlap and before.emitted_ports == after.emitted_ports
        and before.implementation_id == after.implementation_id
    )


def _increased_cores(baseline: ModelingExecution, observed: ModelingExecution) -> set[OccurrenceKey]:
    """Owner renumbering, a deleted launch or new arithmetic cannot prove a gain."""
    observed_leaves = {entry.program.occurrence_key: entry.program for entry in observed.trace.leaves}
    return _increased_cores_from_observed(baseline, observed_leaves, _cube_owners(observed))


def _transport(plan: PhysicalKernelPlan) -> set[tuple[str, ...]]:
    modes: set[tuple[str, ...]] = set()
    for op in _kernels(plan):
        spec = op.spec
        if spec.kind == "moe_dispatch":
            modes.add((spec.variant, spec.mc2_comm_alg, op.abi_binding.implementation_id))
        elif spec.kind == "collective":
            modes.add((spec.collective, spec.algorithm, op.abi_binding.implementation_id))
        elif spec.kind == "aicpu_comm":
            modes.add((spec.stream_kind, op.abi_binding.implementation_id))
    return modes


def _evidence(
    baseline: ModelingExecution, observed: ModelingExecution, replay: ModelingReplay, trial: OptimizationTrial,
) -> bool:
    """Prevent a faster unrelated variant from being relabelled as an intervention."""
    kind = trial.kind
    before, after = _kernels(replay.plan), _kernels(trial.plan)
    if kind in {OptimizationKind.QUANTIZATION, OptimizationKind.ACL_GRAPH}:
        # Already verified against graph bindings and capture occurrences.
        return True
    if kind == OptimizationKind.COMMUNICATION_MODE:
        left, right = replay.plan.feature_plan, trial.plan.feature_plan
        return (_transport(replay.plan) != _transport(trial.plan)
                or (left.present and right.present and left.value.moe != right.value.moe))
    if kind == OptimizationKind.L2_WEIGHT_CACHE:
        old_policy = {op.occurrence_key: op.spec.l2_weight_cache_disable for op in before if op.spec.kind == "matrix"}
        return any(
            op.spec.kind == "matrix" and op.occurrence_key in old_policy
            and op.spec.l2_weight_cache_disable != old_policy[op.occurrence_key] for op in after
        )
    if kind == OptimizationKind.AICPU:
        return sum(leaf.program.total_work.aicpu_ms for leaf in observed.trace.leaves) < sum(
            leaf.program.total_work.aicpu_ms for leaf in baseline.trace.leaves
        )
    if kind == OptimizationKind.CORE_UTILIZATION:
        return bool(_increased_cores(baseline, observed))
    if kind == OptimizationKind.LAYOUT:
        old_layouts = {op.occurrence_key: tuple(p.storage_format for p in op.inputs) for op in before}
        return any(
            op.occurrence_key in old_layouts and tuple(p.storage_format for p in op.inputs) != old_layouts[op.occurrence_key]
            for op in after
        ) or sum(op.family == "Copy_Layout" for op in before) > sum(op.family == "Copy_Layout" for op in after)
    if kind == OptimizationKind.CAST:
        return sum(op.family == "cast" for op in before) > sum(op.family == "cast" for op in after)
    if kind == OptimizationKind.KV_COMPRESSION:
        return (
            replay.logical_graph.checkpoint_quant.cache_state_abi != trial.logical_graph.checkpoint_quant.cache_state_abi
            or {op.spec.kv_dtype for op in before if op.spec.kind == "attention"}
            != {op.spec.kv_dtype for op in after if op.spec.kind == "attention"}
        )
    if kind == OptimizationKind.MLA_ABSORPTION:
        return (
            any(op.spec.kind == "attention" and op.spec.mla.present and not op.spec.mla.value.absorbed for op in before)
            and any(op.spec.kind == "attention" and op.spec.mla.present and op.spec.mla.value.absorbed for op in after)
        )
    if kind == OptimizationKind.CROSS_HW_OFFLOAD:
        return _offload_rows(baseline) != _offload_rows(observed)
    raise ModelingError("modeling_unknown_trial_kind")


def _explicit_trials(
    execution: ModelingExecution, replay: ModelingReplay,
) -> tuple[list[OptimizationOpportunity], int, set[str]]:
    replay.validate(execution)
    result: list[OptimizationOpportunity] = []
    seen_plans: set[str] = {replay.plan.realized_execution_sha256}
    evaluated = 0
    before = execution.trace.span_ns
    for trial in replay.alternatives:
        _compatible(replay, trial)
        realized_sha = trial.plan.realized_execution_sha256
        if realized_sha in seen_plans:
            continue
        seen_plans.add(realized_sha)
        evaluated += 1
        receipt, engine, table = CanonicalOriginSpine.evaluate_recorded_plan(trial.plan, scope=replay.scope)
        try:
            observed = capture_execution(engine, primitive_table=table)
        finally:
            engine.close()
        after = observed.trace.span_ns
        if after != receipt.summary.step_span_ns or observed.trace.physical_plan_sha256 != trial.plan.physical_plan_sha256:
            raise ModelingError("modeling_alternative_execution_mismatch")
        if after >= before:
            continue
        if not _evidence(execution, observed, replay, trial):
            raise ModelingError(f"modeling_trial_kind_mismatch:{trial.kind}")
        candidate_ops = {op.occurrence_key: op for op in _kernels(trial.plan)}
        changed = tuple(
            kernel_id(op) for op in _kernels(replay.plan)
            if op != candidate_ops.get(op.occurrence_key)
        )
        result.append(OptimizationOpportunity(trial.kind, changed, before, after))
    return result, evaluated, seen_plans


@dataclass(frozen=True, slots=True)
class OptimizationSearch:
    opportunities: tuple[OptimizationOpportunity, ...]
    candidates: int
    evaluated: int


@dataclass(frozen=True, slots=True)
class LocalOptimizationTrial:
    """A concrete provider transformation, scoped to its original physical plan."""

    kind: OptimizationKind
    intervention: LocalIntervention
    kernels: tuple[PhysicalKernelOp, ...]
    source_plan_sha256: str

    def apply(self, plan: PhysicalKernelPlan) -> PhysicalKernelPlan:
        if plan.physical_plan_sha256 != self.source_plan_sha256:
            raise ModelingError("modeling_trial_source_plan_mismatch")
        overrides = {op.occurrence_key: op for op in self.kernels}
        selected = {op.occurrence_key: op for op in _kernels(plan)}
        if not overrides or len(overrides) != len(self.kernels) or not overrides.keys() <= selected.keys():
            raise ModelingError("modeling_trial_invalid_overrides")
        selected.update(overrides)
        return replace(plan, kernels_by_rank=tuple(
            (rank, tuple(selected[op.occurrence_key] for op in ops))
            for rank, ops in plan.kernels_by_rank
        ))


def _share_conversions(semantics: VectorSemantics, *, cast: bool) -> VectorSemantics:
    """Eliminate only identical, deterministic internal SSA definitions.

    No narrowing/widening cancellation, output aliasing, index reordering, or
    movement across a state boundary. The leaf compiler still issues every
    declared input and output transfer and allocates the surviving temporaries.
    """
    external = {name.value for name, _ in semantics.outputs}
    seen: dict[VectorTermBinding, str] = {}
    canonical: dict[str, str] = {}
    retained: list[VectorTermBinding] = []
    for term in semantics.terms:
        operands = tuple(canonical[arg] if isinstance(arg, str) and arg in canonical else arg for arg in term.operands)
        current = replace(term, operands=operands) if operands != term.operands else term
        eligible = (
            current.kind == "cast" and current.conversion.value.rounding_mode != RoundingMode.RDNA_STOCHASTIC
            if cast else (current.kind == "indexed_move" and current.operation == "copy"
                          and not current.source_index.present and not current.destination_index.present)
        )
        # Python treats -0.0 and +0.0 as equal and conflates bool with int.
        # Restrict this pass to real SSA references with no index redirection.
        if (eligible and term.result not in external and isinstance(current.operands[0], str)
                and not current.source_index.present and not current.destination_index.present):
            key = replace(current, result="_common")
            if key in seen:
                canonical[current.result] = seen[key]
                continue
            seen[key] = current.result
        retained.append(current)
    return replace(semantics, terms=tuple(retained)) if canonical else semantics


def _retile(
    op: PhysicalKernelOp, source: LeafExecutionProgram, installed: int, observed: int,
) -> PhysicalKernelOp:
    """Partition independent output rectangles. Leave K and reduction order fixed."""
    spec = op.spec
    if (spec.kind != "matrix" or spec.variant != "dense_gemm" or spec.split_k != 1 or spec.batch_groups != 1
            or spec.grouped.present or source.family != "matrix" or source.useful_flops.status != "present"
            or not source.shipping_tiling.present or not min(spec.m, spec.n, spec.k) > 0):
        return op
    if op.semantics.present and isinstance(op.semantics.value, LinearSemantics):
        semantics = op.semantics.value
        if semantics.rounding_mode == RoundingMode.RDNA_STOCHASTIC or semantics.group_mode != "none":
            return op
    tiling = source.shipping_tiling.value
    available = len(source.stream_overlap.aic_core_partition) or installed
    if source.double_buffer.present:
        usage = source.double_buffer.value
        if usage.active_cores != tiling.active_cores:
            return op
        available = min(available, usage.total_cores)
    if (observed != tiling.active_cores or observed >= available or tiling.split_k != 1
            or not tiling.evidence_ref):
        return op
    # One Cube M/N fractal is 16 elements. Underfilled dimensions that
    # already use one fractal cannot expose more independent rectangles.
    def per_core(extent: int) -> int:
        stripe = available * _CUBE_FRACTAL
        return ((extent + stripe - 1) // stripe) * _CUBE_FRACTAL

    n_per_core, m_per_core = per_core(spec.n), per_core(spec.m)
    if spec.n >= spec.m and n_per_core < tiling.tile_n:
        alternate = replace(spec, tile_n=n_per_core, tile_m=tiling.tile_m, tile_k=tiling.tile_k)
    elif m_per_core < tiling.tile_m:
        alternate = replace(spec, tile_m=m_per_core, tile_n=tiling.tile_n, tile_k=tiling.tile_k)
    else:
        return op
    return replace(op, spec=alternate) if spec != alternate else op


def _collective_group_complete(
    operations: list[PhysicalKernelOp], ranks: tuple[int, ...], represented: set[int], tp: int,
) -> bool:
    """Require identical ordered collective semantics across all expanded peers."""
    members = set(ranks)
    if not operations or len(members) != len(ranks) or len(members) < 2:
        return False
    peers: defaultdict[int, list[PhysicalKernelOp]] = defaultdict(list)
    for op in operations:
        rank = op.occurrence_key[2]
        if rank not in members or not op.hccl_group.present or op.hccl_group.value.ranks != ranks:
            return False
        if op.spec.kind != "collective" or op.hccl_group != operations[0].hccl_group:
            return False
        peers[rank].append(op)
    if len(peers) == 1:
        return (
            peers.keys() == represented.intersection(members) and tp == len(members)
            and all(op.spec.kind == "collective" and op.spec.comm_axis == "tp" for op in operations)
        )
    if peers.keys() != members:
        return False
    reference = tuple(op.spec for op in peers[ranks[0]])
    return all(tuple(op.spec for op in peers[rank]) == reference for rank in ranks[1:])


def local_optimization_trials(
    execution: ModelingExecution, plan: PhysicalKernelPlan,
) -> tuple[LocalOptimizationTrial, ...]:
    """Materialize legal alternatives that still require a same-scope replay."""
    digest = plan.physical_plan_sha256
    if digest != execution.trace.physical_plan_sha256:
        raise ModelingError("modeling_baseline_execution_mismatch")
    installed = plan.hardware_env.microarch.value.aic_count if plan.hardware_env.microarch.present else 0
    owners = _cube_owners(execution)
    leaves = {entry.program.occurrence_key: entry.program for entry in execution.trace.leaves}
    pinned = {key for key, _ in plan.sealed_leaf_programs} | {key for key, _ in plan.sealed_region_programs}
    matrices: list[PhysicalKernelOp] = []
    casts: list[PhysicalKernelOp] = []
    copies: list[PhysicalKernelOp] = []
    groups: defaultdict[tuple[str, tuple[int, ...]], list[PhysicalKernelOp]] = defaultdict(list)
    represented = {op.occurrence_key[2] for op in _kernels(plan)}
    eligible: set[OccurrenceKey] = set()
    for op in _kernels(plan):
        key, spec = op.occurrence_key, op.spec
        if spec.kind == "collective" and op.hccl_group.present:
            group = op.hccl_group.value
            groups[group.group_id, group.ranks].append(op)
        if key in pinned or key not in leaves or op.region_members:
            continue
        source = leaves[key]
        if spec.kind == "matrix":
            if key in owners and (alternate := _retile(op, source, installed, owners[key])) is not op:
                matrices.append(alternate)
        elif (spec.kind == "vector_norm" and spec.vector_terms.present and source.family == "vector"
              and not spec.triton_program.present and not spec.affine_transfer.present
              and op.abi_binding.launch_path != "triton" and not spec.vector_terms.value.situ.present):
            for cast, proposals in ((True, casts), (False, copies)):
                terms = _share_conversions(spec.vector_terms.value, cast=cast)
                if terms is not spec.vector_terms.value:
                    proposals.append(replace(op, spec=replace(spec, vector_terms=Slot.of(terms))))
        elif (spec.kind == "collective" and op.hccl_group.present and not spec.aicpu_launch_externalized
              and source.total_work.aicpu_ms > 0 and spec.collective in {"allreduce", "allgather", "reduce_scatter"}):
            group = op.hccl_group.value
            if group.transport == "HCCS" and len(group.ranks) > 1:
                eligible.add(key)
    variants: list[LocalOptimizationTrial] = []
    # Apply an executor substitution to every participant of the same
    # collective. Partial groups and external AICPU companion launches require
    # a full stack recompile and cannot be changed by a leaf replacement.
    collective: list[PhysicalKernelOp] = []
    for (_, ranks), ops in groups.items():
        if any(op.occurrence_key not in eligible for op in ops):
            continue
        tp = plan.replay_context.value.parallel.tp if plan.replay_context.present else 0
        if _collective_group_complete(ops, ranks, represented, tp):
            collective.extend(ops)
    if collective:
        modes: tuple[HcclOpExpansionMode, ...] = ("CCU_MS", "AIV") if plan.hardware_env.soc_arch == "A5" else ("AIV",)
        for mode in modes:
            overrides = tuple(replace(
                op, abi_binding=replace(op.abi_binding, hccl_expansion_mode=Slot.of(mode)),
            ) for op in collective)
            if overrides != tuple(collective):
                variants.append(LocalOptimizationTrial(
                    OptimizationKind.AICPU, "hccl_ccu_ms" if mode == "CCU_MS" else "hccl_aiv", overrides, digest,
                ))
    if matrices:
        variants.append(LocalOptimizationTrial(OptimizationKind.CORE_UTILIZATION, "retile_mn", tuple(matrices), digest))
    if casts:
        variants.append(LocalOptimizationTrial(OptimizationKind.CAST, "share_cast", tuple(casts), digest))
    if copies:
        variants.append(LocalOptimizationTrial(OptimizationKind.LAYOUT, "share_copy", tuple(copies), digest))
    return tuple(variants)


def _cast_saving(original: PhysicalKernelOp, rewritten: PhysicalKernelOp) -> int:
    """Count only casts removed by deterministic SSA reuse, preserving every other term."""
    old, new = original.spec, rewritten.spec
    if (old.kind != "vector_norm" or new.kind != "vector_norm"
            or not old.vector_terms.present or not new.vector_terms.present):
        return 0
    if _share_conversions(old.vector_terms.value, cast=True) != new.vector_terms.value:
        return 0
    live = {term.result for term in new.vector_terms.value.terms}
    return sum(
        term.operations for term in old.vector_terms.value.terms
        if term.kind == "cast" and term.result not in live
    )


def _improved(
    variant: LocalOptimizationTrial, baseline: dict[OccurrenceKey, LeafExecutionProgram],
    observed: dict[OccurrenceKey, LeafExecutionProgram], originals: dict[OccurrenceKey, PhysicalKernelOp],
) -> bool:
    changed = False
    for op in variant.kernels:
        key = op.occurrence_key
        before, after = baseline[key], observed[key]
        if (before.emitted_ports != after.emitted_ports or before.stream_overlap != after.stream_overlap
                or before.lineage.source_logical_ids != after.lineage.source_logical_ids):
            raise ModelingError("modeling_automatic_abi_changed")
        if variant.kind == OptimizationKind.CORE_UTILIZATION:
            if not _retile_preserved(before, after):
                return False
            if before.shipping_tiling.value.active_cores >= after.shipping_tiling.value.active_cores:
                return False
            changed = True
        elif variant.kind == OptimizationKind.AICPU:
            if (after.total_work.aicpu_ms > before.total_work.aicpu_ms
                    or (before.total_work.hccl_bytes and not after.total_work.hccl_bytes)):
                return False
            changed |= after.total_work.aicpu_ms < before.total_work.aicpu_ms
        elif variant.intervention == "share_copy":
            # An indexed move charges no arithmetic. Reuse has to reduce
            # actual UB pressure or the number of issued DMA/compute stages.
            if before.total_work != after.total_work:
                return False
            before_count = sum(count for _, count in before.stage_runs())
            after_count = sum(count for _, count in after.stage_runs())
            changed |= (
                after.memory_delta.ub_peak_bytes < before.memory_delta.ub_peak_bytes or after_count < before_count
            )
        else:
            saving = _cast_saving(originals[key], op)
            old_work, new_work = before.total_work, after.total_work
            # Confirm the provider actually consumes SSA. An unrelated vector
            # rewrite, new transfer or incomplete lowering cannot prove reuse.
            if (not saving or before.implementation_id != after.implementation_id
                    or old_work.total_aiv_ops - new_work.total_aiv_ops != saving
                    or replace(old_work, aiv_ops=new_work.aiv_ops,
                               aiv_ops_by_dtype=new_work.aiv_ops_by_dtype) != new_work):
                return False
            changed = True
    return changed


def _increased_cores_from_observed(
    baseline: ModelingExecution,
    observed: dict[OccurrenceKey, LeafExecutionProgram],
    observed_cube_owners: dict[OccurrenceKey, int],
) -> set[OccurrenceKey]:
    """Owner renumbering, a deleted launch or new arithmetic cannot prove a gain."""
    old, new = _cube_owners(baseline), observed_cube_owners
    source = {entry.program.occurrence_key: entry.program for entry in baseline.trace.leaves}
    result: set[OccurrenceKey] = set()
    for key, current in observed.items():
        if key not in old or key not in new or new[key] <= old[key] or key not in source:
            continue
        previous = source[key]
        if (_retile_preserved(previous, current) and previous.shipping_tiling.value.active_cores == old[key]
                and current.shipping_tiling.value.active_cores == new[key]):
            result.add(key)
    return result


def _replay_local_plan(
    task: tuple[PhysicalKernelPlan, ReceiptScope],
) -> tuple[str, int, int, dict[OccurrenceKey, LeafExecutionProgram], dict[OccurrenceKey, int]]:
    plan, scope = task
    receipt, engine, table = CanonicalOriginSpine.evaluate_recorded_plan(plan, scope=scope)
    try:
        recorded = capture_execution(engine, primitive_table=table)
    finally:
        engine.close()
    observed = {entry.program.occurrence_key: entry.program for entry in recorded.trace.leaves}
    return (
        recorded.trace.physical_plan_sha256,
        recorded.trace.span_ns,
        receipt.summary.step_span_ns,
        observed,
        _cube_owners(recorded),
    )


def search_optimizations(execution: ModelingExecution, replay: ModelingReplay) -> OptimizationSearch:
    result, explicit_evaluated, seen_plans = _explicit_trials(execution, replay)
    candidates = local_optimization_trials(execution, replay.plan) if replay.discover else ()
    selected = candidates if replay.max_trials == "unlimited" else candidates[:replay.max_trials]
    original = {entry.program.occurrence_key: entry.program for entry in execution.trace.leaves}
    originals = {op.occurrence_key: op for op in _kernels(replay.plan)}
    pending: list[tuple[LocalOptimizationTrial, PhysicalKernelPlan]] = []
    for variant in selected:
        plan = variant.apply(replay.plan)
        validate_replay_pair(replay, plan, replay.logical_graph)
        realized_sha = plan.realized_execution_sha256
        if realized_sha in seen_plans:
            continue
        seen_plans.add(realized_sha)
        pending.append((variant, plan))
    auto_evaluated = len(pending)
    workers = resolve_parallel_workers(replay.jobs, task_count=len(pending)) if len(pending) > 1 else MIN_GRANTED_WORKERS
    if workers > MIN_GRANTED_WORKERS:
        replayed = map_ordered(
            _replay_local_plan,
            tuple((plan, replay.scope) for _, plan in pending),
            granted_workers=workers,
        )
    else:
        replayed = [_replay_local_plan((plan, replay.scope)) for _, plan in pending]
    for (variant, plan), (plan_sha, span_ns, receipt_span_ns, observed, cube_owners) in zip(
        pending, replayed, strict=True,
    ):
        if plan_sha != plan.physical_plan_sha256 or span_ns != receipt_span_ns:
            raise ModelingError("modeling_automatic_execution_mismatch")
        if span_ns >= execution.trace.span_ns:
            continue
        if (variant.kind == OptimizationKind.CORE_UTILIZATION
                and _increased_cores_from_observed(execution, observed, cube_owners)
                != {op.occurrence_key for op in variant.kernels}):
            continue
        if _improved(variant, original, observed, originals):
            result.append(OptimizationOpportunity(
                variant.kind, tuple(kernel_id(op) for op in variant.kernels),
                execution.trace.span_ns, span_ns, variant.intervention,
            ))

    def priority(item: OptimizationOpportunity) -> tuple[int, OptimizationKind]:
        return item.after_ns, item.kind

    explicit = len(replay.alternatives)
    return OptimizationSearch(
        tuple(sorted(result, key=priority)),
        explicit + len(candidates),
        explicit_evaluated + auto_evaluated,
    )
