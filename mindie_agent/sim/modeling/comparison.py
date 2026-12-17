# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Controlled multi-variant replay without retaining multiple engines.

[Role] Compare entire plans at identical inputs and summarize where their
critical service occurs. Every row carries its own execution identity.
[Invariants] Regions come from the logical graph. Hotspots partition the
critical chain. Overlapping region relaxations are never added together.
[Timeouts & Locks] Check the active caller deadline between replays.
[Side-Effect Policy] No mutation of plans, executions or calibration data.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import fsum

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey, canonical_sha256
from mindie_agent.sim.ir.comparison import (
    ComparedStep,
    ComparedTrial,
    Hotspot,
    LocalChange,
    MatchedIncrement,
    ModelingComparison,
    ResidentReplay,
    WorkClass,
    resident_increment,
)
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import Bottleneck
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf

from .attribution import critical_by_occurrence
from .bounds import build_bounds
from .contracts import ModelingExecution
from .decision import assess_candidate, screen_regions
from .fusion_finder import replay_disjoint_fusions
from .opportunity_engine import (
    LocalOptimizationTrial,
    ModelingReplay,
    local_optimization_trials,
    validate_replay_pair,
)
from .report_builder import record_plan_execution


@dataclass(frozen=True, slots=True)
class _Area:
    region: str
    shared: bool


def _regions(graph: LogicalModelGraph) -> dict[tuple[int, str], _Area]:
    result: dict[tuple[int, str], _Area] = {}
    for replica, nodes in graph.nodes_by_rank:
        moe = {node.layer_idx for node in nodes if (
            node.execution.moe.num_experts.present or node.execution.moe.moe_route.present
            or node.execution.moe.megamoe_geometry.present or node.semantic_kind in {"grouped_gemm", "moe_gating_topk"}
        )}
        linear = {node.layer_idx for node in nodes if node.semantic_kind in {"gdn", "kda"}}
        for node in nodes:
            block = node.execution.lowering.structure_block.text_or("")
            if block == "ffn" and node.layer_idx in moe:
                block = "moe"
            elif block == "attention" and node.layer_idx in linear:
                block = "linear_attention"
            result[replica, node.op_id] = _Area(
                block or ("outside_layers" if node.layer_idx < 0 else "unspecified"),
                node.execution.moe.ffn_category.text_or("") == "shared_expert",
            )
    return result


def _area(regions: Mapping[tuple[int, str], _Area], op: PhysicalKernelOp) -> _Area:
    owners = tuple(regions[op.occurrence_key[0], name] for name in op.source_logical_ids
                   if (op.occurrence_key[0], name) in regions)
    groups = {owner.region for owner in owners}
    if len(groups) != 1 or len(owners) != len(op.source_logical_ids):
        return _Area("mixed" if owners else "unassigned", False)
    return _Area(owners[0].region, all(owner.shared for owner in owners))


def _class(leaf: RecordedLeaf, transport: bool) -> WorkClass:
    work = leaf.program.total_work
    vector = work.total_aiv_ops > 0 or any(
        term.pipe in {"pipe_v_lanes", "pipe_v_issue", "simt_ops"} and term.amount > 0 for term in work.extended
    )
    if any(ops > 0 for _, ops in work.aic_flops):
        return WorkClass.CUBE_VECTOR if vector else WorkClass.CUBE
    if transport:
        return WorkClass.TRANSPORT
    return WorkClass.VECTOR if vector else WorkClass.OTHER


def _kernels(plan: PhysicalKernelPlan) -> dict[OccurrenceKey, PhysicalKernelOp]:
    return {op.occurrence_key: op for _, rank in plan.kernels_by_rank for op in rank}


@dataclass(frozen=True, slots=True)
class _Partition:
    hotspots: tuple[Hotspot, ...]
    candidates: tuple[DecisionCandidate, ...]
    resources: tuple[tuple[Bottleneck, int], ...]
    unassigned_ns: int


def _partition(execution: ModelingExecution, replay: ModelingReplay) -> _Partition:
    ops = _kernels(replay.plan)
    areas = _regions(replay.logical_graph)
    leaves = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    groups: defaultdict[tuple[str, WorkClass, KernelFamily, str], list[RecordedLeaf]] = defaultdict(list)
    scopes: defaultdict[str, list[OccurrenceKey]] = defaultdict(list)
    for key, leaf in leaves.items():
        op = ops[key]
        owner = _area(areas, op)
        transport = bool(leaf.program.total_work.hccl_bytes or op.hccl_group.present
                         or op.spec.kind in {"collective", "moe_dispatch"})
        work_class = _class(leaf, transport)
        symbol = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
        groups[owner.region, work_class, op.family, symbol].append(leaf)
        scopes[f"region/{owner.region}"].append(key)
        if owner.region in {"linear_attention", "attention"}:
            scopes["combined/attention"].append(key)
        if owner.shared:
            scopes["component/shared_expert"].append(key)
        if work_class in {WorkClass.VECTOR, WorkClass.CUBE_VECTOR}:
            scopes[f"work/{work_class.value}"].append(key)
            scopes[f"operator/{op.family}/{symbol}"].append(key)
        if transport:
            scopes["component/transport"].append(key)

    resource_totals: Counter[Bottleneck] = Counter()
    critical: dict[OccurrenceKey, tuple[tuple[Bottleneck, int], ...]] = {}
    unassigned = 0
    for row in critical_by_occurrence(execution):
        resource_totals.update(dict(row.by_resource_ns))
        if row.occurrence.present and row.occurrence.value in leaves:
            critical[row.occurrence.value] = row.by_resource_ns
        else:
            unassigned += row.critical_ns
    hotspots: list[Hotspot] = []
    for (region, kind, family, abi), items in groups.items():
        counts: Counter[Bottleneck] = Counter()
        for item in items:
            if (service := critical.get(item.program.occurrence_key)) is not None:
                counts.update(dict(service))
        work = tuple(item.program.total_work for item in items)
        hotspots.append(Hotspot(
            region, kind, family, abi, len(items), counts.total(),
            sum(item.dram_read_bytes for item in items), sum(item.dram_write_bytes for item in items),
            round(fsum(n for w in work for _, n in w.aic_flops)), round(fsum(w.total_aiv_ops for w in work)),
            round(fsum(w.hccl_bytes for w in work)), tuple(sorted(counts.items())),
        ))
    candidates = tuple(DecisionCandidate(name, tuple(keys)) for name, keys in sorted(scopes.items()))
    def priority(row: Hotspot) -> int:
        return -row.critical_ns

    return _Partition(tuple(sorted(hotspots, key=priority)),
                      candidates, tuple(sorted(resource_totals.items())), unassigned)


def _summarize(
    name: str, execution: ModelingExecution, replay: ModelingReplay, partition: _Partition,
    *, changed: int, local_fusion: bool, resident_cache: dict[str, Slot[ResidentReplay]] | None = None,
) -> ComparedStep:
    table = execution.primitive_table
    hw = replay.plan.hardware_env
    exact_sku = table.sku == hw.canonical_sku and not any(
        w.startswith("analytical_primitive_transfer:")
        for r in hw.calibration_receipt.entries for w in r.warnings
    )
    calibrated = sum(cell.status == "calibrated" for cell in table.primitives.values()) if exact_sku else 0
    bounds = build_bounds(execution)
    ops = _kernels(replay.plan).values()
    capture = Counter(op.capture_mode for op in ops)
    streams = Counter(op.stream_id for op in ops)
    levels = Counter(op.spec.fused_mc2_mode for op in ops if op.spec.kind == "moe_dispatch")
    resident: Slot[ResidentReplay] = EMPTY_SLOT
    if local_fusion:
        plan_key = replay.plan.realized_execution_sha256
        if resident_cache is not None and plan_key in resident_cache:
            resident = resident_cache[plan_key]
        else:
            resident = replay_disjoint_fusions(execution, replay)
            if resident_cache is not None:
                resident_cache[plan_key] = resident
    CanonicalOriginSpine.check_active_deadline()
    return ComparedStep(
        name, execution.trace.physical_plan_sha256, execution.trace.origin_receipt_sha256,
        table.envelope_sha256, table.canonical_envelope_sha256(), table.sku,
        calibrated, len(table.primitives),
        bounds.t_sim_ns, bounds.l_hw_global_ns, bounds.l_arch_practical_ns, bounds.critical_path_ns, bounds.gaps,
        partition.resources, partition.hotspots, partition.unassigned_ns,
        tuple(sorted(capture.items())), tuple(sorted(streams.items())), tuple(sorted(levels.items())),
        changed, resident,
    )


def _evaluate(
    replay: ModelingReplay, execution_cache: dict[str, ModelingExecution] | None = None,
) -> ModelingExecution:
    plan_key = replay.plan.realized_execution_sha256
    if execution_cache is not None and plan_key in execution_cache:
        cached = execution_cache[plan_key]
        replay.validate(cached)
        return cached
    receipt, execution = record_plan_execution(replay.plan, replay.scope)
    if not receipt.memory.fits_hbm:
        raise ModelingError("comparison_memory_capacity_exceeded")
    replay.validate(execution)
    if execution_cache is not None:
        execution_cache[plan_key] = execution
    return execution


def _compare_trial(
    baseline: ModelingReplay, base: ModelingExecution, reference: ComparedStep,
    name: str, candidate: ModelingReplay, target_ns: int, *, local_fusion: bool, local_trials: bool,
    execution_cache: dict[str, ModelingExecution], resident_cache: dict[str, Slot[ResidentReplay]],
) -> tuple[ComparedTrial, tuple[LocalOptimizationTrial, ...]]:
    validate_replay_pair(baseline, candidate.plan, candidate.logical_graph)
    before = _kernels(baseline.plan)
    after = _kernels(candidate.plan)
    affected = tuple(key for key, op in before.items() if op != after.get(key))
    changed = len(affected) + len(after.keys() - before.keys())
    trial = _evaluate(candidate, execution_cache)
    observed = _summarize(
        name, trial, candidate, _partition(trial, candidate),
        changed=changed, local_fusion=local_fusion, resident_cache=resident_cache,
    )
    decision = assess_candidate(
        base, DecisionCandidate(name, affected), target_ns=target_ns, baseline_plan=Slot.of(baseline.plan),
        trial=Slot.of(trial), trial_plan=Slot.of(candidate.plan),
    )
    proposals = local_optimization_trials(trial, candidate.plan) if local_trials else ()
    return ComparedTrial(observed, decision, resident_increment(reference, observed)), proposals


def _substitution_inputs(op: PhysicalKernelOp) -> tuple[PhysicalTensorLayout, ...]:
    """Compare the matrix operand by position and source, independent of its upstream result label."""
    if op.spec.kind != "matrix" or not op.input_ports or not op.inputs:
        return op.inputs
    activation = op.input_ports[0]
    # A fused norm may name the same native activation "payload" instead
    # of "output". Preserve all storage, scale, dtype and affine fields.
    if (activation.producer_kind != "op" or not activation.producer_op_id
            or activation.producer_port_name not in {"payload", "output"}
            or activation.quant_already_materialized or activation.scale_bytes
            or op.inputs[0].name != f"{activation.producer_op_id}.{activation.producer_port_name}"):
        return op.inputs
    source = f"{activation.producer_rank}:{activation.producer_op_id}"
    return (replace(op.inputs[0], name=source), *op.inputs[1:])


def _change(parent: str, replay: ModelingReplay, proposal: LocalOptimizationTrial) -> LocalChange:
    # Compare the actual substitution, including original and replacement
    # payloads. A common intervention label alone cannot establish a match.
    ops = _kernels(replay.plan)
    payload = tuple(
        (
            op.occurrence_key, orig.spec, op.spec, orig.abi_binding, op.abi_binding,
            orig.hccl_group, op.hccl_group, _substitution_inputs(orig), _substitution_inputs(op),
            orig.outputs, op.outputs,
            orig.stream_overlap, op.stream_overlap,
        )
        for op in proposal.kernels for orig in (ops[op.occurrence_key],)
    )
    return LocalChange(parent, proposal.intervention, len(payload), canonical_sha256(payload))


def compare_plans(
    baseline: ModelingReplay, alternatives: Iterable[tuple[str, ModelingReplay]], *,
    target_reduction_pct: int, local_fusion: bool, local_trials: bool = False,
) -> ModelingComparison:
    """Screen disjoint or overlapping regions and keep every controlled trial."""
    if type(target_reduction_pct) is not int or not 0 < target_reduction_pct < 100:
        raise ModelingError("comparison_invalid_target_reduction")
    CanonicalOriginSpine.check_active_deadline()
    execution_cache: dict[str, ModelingExecution] = {}
    resident_cache: dict[str, Slot[ResidentReplay]] = {}
    execution = _evaluate(baseline, execution_cache)
    partition = _partition(execution, baseline)
    reference = _summarize(
        "baseline", execution, baseline, partition,
        changed=0, local_fusion=local_fusion, resident_cache=resident_cache,
    )
    target_ns = reference.span_ns * (100 - target_reduction_pct) // 100
    screens = screen_regions(execution, partition.candidates, target_ns=target_ns, baseline_plan=baseline.plan)
    trials: list[ComparedTrial] = []
    names = {reference.name}
    controls: dict[LocalChange, ComparedStep] = {}

    def add_local(parent: str, replay: ModelingReplay, proposals: tuple[LocalOptimizationTrial, ...]) -> None:
        for proposal in proposals:
            CanonicalOriginSpine.check_active_deadline()
            label = f"{parent}+{proposal.intervention}"
            if label in names:
                raise ModelingError("comparison_ambiguous_trial")
            names.add(label)
            change = _change(parent, replay, proposal)
            candidate = replace(replay, plan=proposal.apply(replay.plan))
            row, _ = _compare_trial(
                baseline, execution, reference, label, candidate, target_ns, local_fusion=local_fusion,
                local_trials=False, execution_cache=execution_cache, resident_cache=resident_cache,
            )
            delta: Slot[MatchedIncrement] = EMPTY_SLOT
            if parent == reference.name:
                controls[change] = row.step
            elif (control := controls.get(replace(change, parent=reference.name))) is not None:
                delta = Slot.of(MatchedIncrement(
                    control.name, control.span_ns - row.step.span_ns, resident_increment(control, row.step),
                ))
            trials.append(replace(row, local=Slot.of(change), incremental_after_local=delta))

    if local_trials:
        add_local(reference.name, baseline, local_optimization_trials(execution, baseline.plan))
    for name, candidate in alternatives:
        CanonicalOriginSpine.check_active_deadline()
        if name in names or not name.strip():
            raise ModelingError("comparison_ambiguous_trial")
        names.add(name)
        primary, proposals = _compare_trial(
            baseline, execution, reference, name, candidate, target_ns, local_fusion=local_fusion,
            local_trials=local_trials, execution_cache=execution_cache, resident_cache=resident_cache,
        )
        trials.append(primary)
        add_local(name, candidate, proposals)
    return ModelingComparison(reference, target_ns, screens, tuple(trials))
