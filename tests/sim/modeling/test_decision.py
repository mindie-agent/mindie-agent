# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Adversarial target screening with real Engine service and white-box A5 plans."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate, DecisionLimit
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.attribution import capture_execution
from mindie_agent.sim.modeling.contracts import Bottleneck, ModelingExecution
from mindie_agent.sim.modeling.decision import (
    assess_candidate,
    critical_by_occurrence,
    rank_candidates,
    screen_regions,
)
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.prediction.runtime import Engine, Resource
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedPlacement
from mindie_agent.sim.primitives import load_primitives
from mindie_agent.sim.public import sdk
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.schema.step import StepRequest

_LEFT = (0, 0, 0, "identical")
_RIGHT = (1, 0, 1, "identical")


def _diamond(work: int) -> ModelingExecution:
    """Two ranks share an identical stage and event label. Only owner tokens differ."""
    table = load_primitives("Ascend950DT_9582")
    engine = Engine((Resource("cube", 1), Resource("vector", 1)), backend=Slot.of("python"), record_execution=True)
    try:
        engine.bind_execution_owners((("owner-a", _LEFT), ("owner-b", _RIGHT)))
        stage = LeafStageSpec("identical")
        left = engine.submit("identical", {"cube": 2}, owner="owner-a", execution_origin=stage)
        right = engine.submit("identical", {"vector": work}, release=1, owner="owner-b", execution_origin=stage)
        done = engine.submit("identical", after=(left, right), latency=0.5, execution_origin=StageRole.SYNC)
        engine.set_execution_terminals((done,))
        engine.advance()
        return capture_execution(engine, primitive_table=table)
    finally:
        engine.close()


def test_exact_owner_no_stage_identity_no_overlap_double_count() -> None:
    base = _diamond(3)
    rows = critical_by_occurrence(base)
    assert sum(row.critical_ns for row in rows) == 4_500_000
    attributed, shared = rows
    assert attributed.occurrence.value == _RIGHT and attributed.critical_ns == 3_000_000
    assert not shared.occurrence.present
    assert dict(shared.by_resource_ns) == {
        Bottleneck.SYNC: 500_000, Bottleneck.STREAM_WAIT_BUBBLE: 1_000_000,
    }
    region = DecisionCandidate("both", (_LEFT, _RIGHT), added_cost_ns=200_000)
    result = assess_candidate(base, region, target_ns=3_500_000)
    assert result.affected_service_ns == 4_000_000
    assert result.affected_critical_ns == 3_000_000 and result.unattributed_ns == 1_500_000
    assert result.required_reduction_ns == 1_200_000 and result.required_region_reduction.value == 0.3
    assert [point.net_gain_ns for point in result.sensitivity] == [800_000, 1_800_000, 2_800_000, 3_800_000]
    assert not result.replay_ns.present and not result.net_gain_ns.present
    assert not result.hard_lower_ns.present and not result.fixed_environment_lower_ns.present
    assert not result.prunable and not result.conditionally_prunable
    assert DecisionLimit.NO_BASELINE_PLAN in result.limitations
    # An operator off the critical path can still influence contention.
    hidden = assess_candidate(base, DecisionCandidate("off-path", (_LEFT,)), target_ns=1)
    assert hidden.affected_service_ns == 2_000_000 and hidden.affected_critical_ns == 0
    assert hidden.required_region_reduction.value > 1 and not hidden.prunable


def test_signed_economics_and_direction_without_inventing_pending_gains() -> None:
    base, faster, slower = _diamond(3), _diamond(2), _diamond(4)
    fast = DecisionCandidate("fast", (_RIGHT,), Slot.of(faster.trace.span_ns), 100_000)
    slow = DecisionCandidate("slow", (_RIGHT,), Slot.of(slower.trace.span_ns))
    zero = replace(fast, name="break even", added_cost_ns=1_000_000)
    pending = DecisionCandidate("pending", (_LEFT,))
    rows = rank_candidates(tuple(
        assess_candidate(base, candidate, target_ns=3_750_000) for candidate in (pending, slow, zero, fast)
    ))
    assert [item.name for item in rows] == ["fast", "break even", "slow", "pending"]
    winner, tie, loss, unknown = rows
    assert winner.break_even_ns.value == 1_000_000 and winner.net_gain_ns.value == 900_000
    assert winner.target_margin_ns.value == 150_000
    assert tie.net_gain_ns.value == 0 and tie.target_margin_ns.value == -750_000
    assert loss.break_even_ns.value == loss.net_gain_ns.value == -1_000_000
    assert not unknown.net_gain_ns.present
    assert DecisionLimit.EMPIRICAL_ONLY in winner.limitations and not winner.prunable
    with pytest.raises(ModelingError, match="replay_span_mismatch"):
        assess_candidate(base, fast, target_ns=1, trial=Slot.of(slower))
    with pytest.raises(ModelingError, match="invalid_candidate_names"):
        rank_candidates((winner, winner))
    with pytest.raises(ModelingError, match="incomparable_scenarios"):
        rank_candidates((winner, assess_candidate(base, pending, target_ns=1)))
    with pytest.raises(ModelingError, match="duplicate_occurrence"):
        DecisionCandidate("duplicate", (_LEFT, _LEFT))
    with pytest.raises(ModelingError, match="unknown_occurrence"):
        assess_candidate(base, DecisionCandidate("unknown", ((1, 1, 1, "identical"),)), target_ns=1)
    with pytest.raises(ModelingError, match="positive_target"):
        assess_candidate(base, fast, target_ns=0)


@lru_cache(maxsize=2)
def _compile_a5(batch: int) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = sdk.compose_case("qwen3.6-35b-a3b", "A5", options={
        "admission_mode": mode, "layers": 1, "tp": 1, "dp": 2, "ep": 2, "quant": "w8a8_mxfp8",
        "runtime_stack": "vllm_ascend", "moe_comm_mode": "dynamic", "installed_providers": ["cann_ops_transformer"],
    })
    request = StepRequest("decode", sequences=batch, context=4096, scope="model", admission_mode=mode)
    _, _, graph, plan = compile_origin_step(case, request)
    return graph, plan


@lru_cache(maxsize=2)
def _a5(batch: int) -> tuple[PhysicalKernelPlan, ModelingExecution]:
    _, plan = _compile_a5(batch)
    _, execution = record_plan_execution(plan, "model")
    return plan, execution


def _grouped(execution: ModelingExecution) -> tuple[OccurrenceKey, ...]:
    return tuple(
        leaf.program.occurrence_key for leaf in execution.trace.leaves if leaf.program.family == "grouped_moe"
    )


@pytest.mark.parametrize("batch", [1, 16])
def test_a5_local_relaxation_ceiling_is_per_die_and_not_a_percentile(batch: int) -> None:
    plan, base = _a5(batch)
    region = _grouped(base)
    assert {key[2] for key in region} == {0, 1}
    candidate = DecisionCandidate("grouped", region)
    target = base.trace.span_ns * 9 // 10
    item, = screen_regions(base, (candidate,), target_ns=target, baseline_plan=plan)
    assert item.screen_only and not item.replay_ns.present
    assert not item.net_gain_ns.present and not item.target_margin_ns.present
    proof = item.hard_evidence.value
    assert not proof.trial_sha256.present and proof.baseline_sha256 == plan.physical_plan_sha256
    assert proof.retained_count == len(base.trace.leaves) - len(region)
    assert not set(proof.path).intersection(region)
    assert proof.lower_ns == max(proof.path_ns, max(row.lower_ns for row in proof.cuts))
    assert item.required_efficiency.value == proof.lower_ns / target
    assert item.gain_upper_ns.value == base.trace.span_ns - proof.lower_ns
    assert all(row.upper_evidence_ref.startswith("sku:") for row in proof.cuts)
    copy = [row for row in proof.cuts if row.resource.value == "mte2_aic"]
    assert {row.die for row in copy} == {0, 1}
    arch = plan.hardware_env.microarch.value
    sku = arch.pipe_rate_contract("mte2_aic").value
    for cut in copy:
        expected_work = sum(
            leaf.program.total_work.mte2_aic_bytes for leaf in base.trace.leaves
            if leaf.program.occurrence_key[2] == cut.die and leaf.program.occurrence_key not in region
        )
        assert cut.work <= expected_work
        assert expected_work - cut.work < len(base.tasks)
        assert cut.units_per_s == sku.physical_upper_rate * arch.aic_count
        assert cut.lower_ns == cut.work * 10**9 // int(cut.units_per_s)
    assert sum(row.lower_ns for row in copy) > proof.certificate.farkas.lower_bound_ns
    conditional = item.fixed_environment_evidence.value
    assert not conditional.trial_origin_sha256.present
    assert conditional.lower_ns == sum(conditional.node_ns) <= base.trace.span_ns
    assert not set(conditional.path).intersection(region)
    assert all(a[2] == b[2] for a, b in zip(conditional.path, conditional.path[1:], strict=False))
    assert item.empirical
    for quantiles in item.empirical:
        assert quantiles.n_samples > 0
        assert quantiles.at_p05_ns.value >= quantiles.at_p50_ns.value >= quantiles.at_p95_ns.value
        assert quantiles.at_p95_ns.value >= quantiles.at_p99_ns.value
    assert not item.prunable
    assert item.conditionally_prunable == (conditional.lower_ns > target)


def test_strict_threshold_no_baseline_lp_pruning_after_work_removal() -> None:
    plan, base = _a5(1)
    selected = DecisionCandidate("grouped", _grouped(base))
    full = DecisionCandidate("fusion", tuple(leaf.program.occurrence_key for leaf in base.trace.leaves))

    def screen(target: int):
        item, = screen_regions(base, (selected,), target_ns=target, baseline_plan=plan)
        return item

    case = screen(base.trace.span_ns)
    threshold, conditional = case.hard_lower_ns.value, case.fixed_environment_lower_ns.value
    assert screen(threshold - 1).prunable and not screen(threshold).prunable
    assert screen(conditional - 1).conditionally_prunable and not screen(conditional).conditionally_prunable
    # At a target below the full baseline LP all changed work could nevertheless
    # disappear. The relaxed problem has no certified fixed work.
    changed, = screen_regions(base, (full,), target_ns=1, baseline_plan=plan)
    assert DecisionLimit.NO_RETAINED_WORK in changed.limitations
    assert not changed.hard_lower_ns.present and not changed.fixed_environment_lower_ns.present
    assert not changed.prunable and not changed.conditionally_prunable
    pending = assess_candidate(base, selected, target_ns=1, baseline_plan=Slot.of(plan))
    assert DecisionLimit.NO_TRIAL_PLAN in pending.limitations and not pending.prunable
    assert not pending.gain_upper_ns.present
    with pytest.raises(ModelingError, match="screen_cannot_consume_replay"):
        screen_regions(base, (replace(selected, replay_ns=Slot.of(base.trace.span_ns)),), target_ns=1, baseline_plan=plan)


def test_real_retile_trial_detects_changes_outside_the_claimed_region() -> None:
    plan, base = _a5(1)
    region = tuple(
        op.occurrence_key for _, ops in plan.kernels_by_rank for op in ops
        if op.spec.kind == "matrix" and any(p.physical_bytes > (1 << 29) for p in op.input_ports)
    )
    assert len(region) == 2

    def retile(op: PhysicalKernelOp) -> PhysicalKernelOp:
        if op.occurrence_key not in region:
            return op
        assert op.spec.kind == "matrix"
        return replace(op, spec=replace(op.spec, tile_n=1024, tile_k=64))

    variant = replace(plan, kernels_by_rank=tuple(
        (rank, tuple(map(retile, ops))) for rank, ops in plan.kernels_by_rank
    ))
    _, trial = record_plan_execution(variant, "model")
    fast = DecisionCandidate("retile", region)
    incomplete = DecisionCandidate("missing-rank", region[:1])
    rows = rank_candidates(tuple(
        assess_candidate(trial, candidate, target_ns=base.trace.span_ns, baseline_plan=Slot.of(variant),
                         trial=Slot.of(base), trial_plan=Slot.of(plan))
        for candidate in (fast, incomplete)
    ))
    by_name = {row.name: row for row in rows}
    result = by_name["retile"]
    assert result.net_gain_ns.value == trial.trace.span_ns - base.trace.span_ns > 0
    assert result.target_margin_ns.value == 0
    assert not result.screen_only and result.hard_evidence.value.trial_sha256.value == plan.physical_plan_sha256
    assert result.fixed_environment_evidence.value.trial_origin_sha256.value == base.trace.origin_receipt_sha256
    assert result.hard_lower_ns.value <= base.trace.span_ns
    assert result.fixed_environment_lower_ns.value <= base.trace.span_ns
    assert not result.prunable and not result.conditionally_prunable
    wrong = by_name["missing-rank"]
    assert DecisionLimit.CHANGED_OUTSIDE_REGION in wrong.limitations
    assert not wrong.prunable and not wrong.conditionally_prunable
    with pytest.raises(ModelingError, match="plan_execution_mismatch"):
        assess_candidate(base, fast, target_ns=1, baseline_plan=Slot.of(variant))
    other_plan, other = _a5(16)
    with pytest.raises(ModelingError, match="decision_trial_(workload|environment)_mismatch"):
        assess_candidate(base, fast, target_ns=1, baseline_plan=Slot.of(plan),
                         trial=Slot.of(other), trial_plan=Slot.of(other_plan))


@pytest.mark.parametrize("batch", [1, 16])
def test_a5_router_replay_changes_mn_ownership_and_preserves_reduction(batch: int) -> None:
    from mindie_agent.sim.modeling.fusion_finder import replay_disjoint_fusions
    from mindie_agent.sim.modeling.opportunity_engine import (
        ModelingReplay,
        _increased_cores,
        _retile,
        local_optimization_trials,
        validate_replay_pair,
    )

    graph, plan = _compile_a5(batch)
    _, base = _a5(batch)
    variant, = local_optimization_trials(base, plan)
    assert variant.intervention == "retile_mn" and len(variant.kernels) == 2
    proposed = variant.apply(plan)
    validate_replay_pair(ModelingReplay(plan, graph, "model"), proposed, graph)
    assert proposed.logical_graph_sha256 == plan.logical_graph_sha256
    with pytest.raises(ModelingError, match="trial_source_plan_mismatch"):
        variant.apply(proposed)
    with pytest.raises(ModelingError, match="baseline_execution_mismatch"):
        local_optimization_trials(base, proposed)

    receipt, trial = record_plan_execution(proposed, "model")
    assert receipt.summary.step_span_ns == trial.trace.span_ns < base.trace.span_ns
    keys = {op.occurrence_key for op in variant.kernels}
    assert _increased_cores(base, trial) == keys
    assert not _increased_cores(trial, base)
    assert not local_optimization_trials(trial, proposed)
    installed = plan.hardware_env.microarch.value.aic_count
    originals = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    for new in variant.kernels:
        key = new.occurrence_key
        old = originals[key]
        assert old.spec.kind == new.spec.kind == "matrix"
        assert (new.spec.m, new.spec.n, new.spec.k) == (batch, 256, 2048)
        before = next(row.program for row in base.trace.leaves if row.program.occurrence_key == key)
        after = next(row.program for row in trial.trace.leaves if row.program.occurrence_key == key)
        assert before.useful_flops == after.useful_flops
        assert before.emitted_ports == after.emitted_ports
        assert before.shipping_tiling.value.tile_k == after.shipping_tiling.value.tile_k == 128
        assert before.shipping_tiling.value.active_cores == 4
        assert after.shipping_tiling.value.active_cores == 16
        # Reject missing placement, saturated partitions and split reductions.
        assert _retile(old, before, installed, 0) is old
        limited = replace(before, stream_overlap=replace(before.stream_overlap, aic_core_partition=(4, 5, 6, 7)))
        assert _retile(old, limited, installed, 4) is old
        split = replace(old, spec=replace(old.spec, split_k=2))
        assert _retile(split, before, installed, 4) is split
    # Renumbering active owners cannot create additional parallelism.
    remapped = replace(base, trace=replace(base.trace, tasks=tuple(
        replace(task, placement=tuple(
            RecordedPlacement(row, tuple((unit + 5) % installed for unit in ids) if row.endswith(":cube") else ids)
            for row, ids in task.placement
        ))
        for task in base.tasks
    )))
    assert any(a.placement != b.placement for a, b in zip(base.tasks, remapped.tasks, strict=True))
    assert not _increased_cores(base, remapped)
    resident_slot = replay_disjoint_fusions(trial, ModelingReplay(proposed, graph, "model"))
    if batch == 1:
        resident = resident_slot.value
        assert resident.before_ns == trial.trace.span_ns and resident.pairs and resident.after_ns > 0
    else:
        # At B=16, AddRmsNorm spans 16 AIV row-owners that each reload gamma (16x broadcast),
        # so single-copy UB residency without recompute is physically inadmissible.
        assert not resident_slot.present
        for _, ops in proposed.kernels_by_rank:
            norm2 = next(op for op in ops if op.occurrence_key[-1] == "s0.l0.norm2")
            leaf = next(row.program for row in trial.trace.leaves if row.program.occurrence_key == norm2.occurrence_key)
            gamma_loads = sum(
                a.logical_bytes * count
                for stage, count in leaf.stage_runs()
                for a in stage.hbm_accesses
                if a.direction == "read" and a.operand_port.present and a.operand_port.value.value == "gamma"
            )
            assert gamma_loads == batch * next(p.physical_bytes for p in norm2.input_ports if p.port_name == "gamma")


def test_nominal_ceilings_reject_bad_ownership_overlay_and_derated_peaks() -> None:
    from mindie_agent.sim.hub.hardware_env import sku_capacity_contracts
    from mindie_agent.sim.primitives.loader import CalibratedRateOverlay

    plan, _ = _a5(1)
    hw = plan.hardware_env
    arch = hw.microarch.value
    ceilings = {c.pipe.value: c for c in sku_capacity_contracts(hw)}
    # The A5 MTE3 UB->L1 route can outpace the generic UB->GM service.
    assert ceilings["mte3"].physical_upper_rate == dict(arch.service_mode_rates_per_s)["mte3_ub_l1"]
    assert ceilings["mte3"].physical_upper_rate > arch.chip_physical_upper_rate("mte3")
    assert ceilings["vector"].physical_upper_rate >= max(rate for _, rate in hw.vector_peaks_tflops) * 10**12
    assert ceilings["cube.bf16"].physical_upper_rate == dict(hw.cube_peaks_tflops)["bf16"] * 10**12
    assert "compute_peaks:bf16" in ceilings["cube.bf16"].upper_evidence_ref
    shifted = replace(hw, cube_peak_entries=tuple(
        replace(row, tflops=row.tflops / 2) for row in hw.cube_peak_entries
    ))
    slowed = {c.pipe.value: c for c in sku_capacity_contracts(shifted)}
    assert slowed["cube.bf16"].physical_upper_rate == ceilings["cube.bf16"].physical_upper_rate
    assert slowed["cube.bf16"].replay_rate == ceilings["cube.bf16"].replay_rate / 2
    assert not sku_capacity_contracts(replace(hw, microarch=Slot.of(replace(arch, aic_count=arch.aic_count - 1))))
    assert not sku_capacity_contracts(replace(hw, soc_arch="A3"))
    # An overlay above the nominal physical ceiling is an inconsistency.
    # A high measured rate must not become the new certified ceiling.
    overlay = hw.rate_overlay.value
    high = CalibratedRateOverlay(
        overlay.sku, overlay.cann_version, overlay.envelope_sha256,
        (("mte2_aic", ceilings["mte2_aic"].physical_upper_rate * 2),),
    )
    contradicted = {c.pipe.value for c in sku_capacity_contracts(replace(hw, rate_overlay=Slot.of(high)))}
    assert "mte2_aic" not in contradicted and "mte2_aiv" in contradicted


def test_missing_sku_rates_allow_only_conditional_exclusion_on_real_replay() -> None:
    plan, _ = _a5(1)
    hw = plan.hardware_env
    unverified = replace(hw.microarch.value, pipe_rate_contracts=())
    bare = replace(plan, hardware_env=replace(hw, microarch=Slot.of(unverified)))
    receipt, observed = record_plan_execution(bare, "model")
    removed = tuple(row.program.occurrence_key for row in observed.trace.leaves if row.program.family != "vector")
    item, = screen_regions(observed, (DecisionCandidate("non-vector", removed),), target_ns=1, baseline_plan=bare)
    assert DecisionLimit.NO_HARD_CAPACITY in item.limitations
    assert not item.hard_evidence.present and not item.prunable
    assert not item.required_efficiency.present and not item.gain_upper_ns.present
    assert item.empirical and item.conditionally_prunable
    conditional = item.fixed_environment_evidence.value
    assert conditional.baseline_origin_sha256 == receipt.receipt_sha256
    assert 0 < conditional.lower_ns <= receipt.summary.step_span_ns


def test_state_and_speculative_acceptance_cannot_change_during_replay() -> None:
    from mindie_agent.sim.modeling.decision_bounds import validate_comparable
    from mindie_agent.sim.modeling.opportunity_engine import ModelingReplay, validate_replay_pair

    graph, plan = _compile_a5(1)
    replay = ModelingReplay(plan, graph, "model")
    (replica, requests), *tail = plan.requests_by_replica
    item, *rest = requests
    changed = (
        replace(item, draft_accepted_tokens=item.draft_accepted_tokens + 1),
        replace(item, state_generation=item.state_generation + 1),
        replace(item, prefix_identity=replace(item.prefix_identity, generation=item.prefix_identity.generation + 1)),
    )
    for altered in changed:
        other = replace(plan, requests_by_replica=((replica, (altered, *rest)), *tail))
        with pytest.raises(ModelingError, match="decision_trial_workload_mismatch"):
            validate_comparable(plan, other)
        with pytest.raises(ModelingError, match="trial_request_mismatch"):
            validate_replay_pair(replay, other, graph)


@pytest.mark.parametrize("batch", [1, 16])
def test_shared_gate_is_not_a_direct_cube_vector_handoff(batch: int) -> None:
    from mindie_agent.sim.modeling.fusion_finder import _fixpipe_handoff, _pair, _transfer

    plan, execution = _a5(batch)
    arch = plan.hardware_env.microarch.value
    records = {row.program.occurrence_key: row for row in execution.trace.leaves}
    for _, ops in plan.kernels_by_rank:
        writer, reader = next(
            (a, b) for a, b in zip(ops, ops[1:], strict=False) if a.family == "router" and b.family == "sigmoid"
        )
        output, = writer.output_ports
        operand, = reader.input_ports
        assert operand.producer_op_id == writer.occurrence_key[-1]
        left, right = records[writer.occurrence_key], records[reader.occurrence_key]
        assert left.dram_write_bytes == right.dram_read_bytes == 0
        store = _transfer(left.program, output, "write", arch)
        load = _transfer(right.program, operand, "read", arch)
        assert store and load and store.explicit_owners and load.explicit_owners
        assert store.pipe == "fixpipe" and load.pipe == "mte2_aiv"
        assert left.program.shipping_tiling.value.tile_n == 16
        assert not _fixpipe_handoff(writer, left.program, right.program, store, load, arch)
        assert not _pair(execution, arch, records, writer, reader, output, operand)
        # Even granting both AIVs would not validate a 16-column tile.
        paired = replace(load, owners=(0, 1))
        assert not _fixpipe_handoff(writer, left.program, right.program, store, paired, arch)


def test_issued_hardware_proof_does_not_create_obligations_from_empty_work() -> None:
    from mindie_agent.sim.modeling.bounds import build_bounds, check_bounds

    _, base = _a5(1)
    confirmed = build_bounds(base)
    assert confirmed.scope == "fixed_issued_work" and confirmed.l_hw_global_ns > 0
    assert all(not row.hardware_ns or row.upper_evidence_ref.startswith("sku:") for row in confirmed.resources)
    # A receipt with no physical leaves has installed Engine service only.
    empty = replace(base, trace=replace(base.trace, leaves=()))
    result = build_bounds(empty)
    assert result.l_hw_global_ns == 0 and all(not row.hardware_ns for row in result.resources)
    assert not check_bounds(empty, confirmed)
    assert result.l_arch_practical_ns == confirmed.l_arch_practical_ns
