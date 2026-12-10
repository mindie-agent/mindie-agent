# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SuperKernel admission and speculative state coverage through canonical receipts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import SuperKernelAdmissionEvidence
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    project_origin_step,
)
from mindie_agent.sim.ir.bindings import L2AccessIdentity, PortName, ValidatedDomainId
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.optimization import (
    ElimWitness,
    SuperKernelCandidate,
    SuperKernelRegionSpec,
    collect_codesign_opportunities,
    solve_target_step_receipt,
)
from mindie_agent.sim.optimization import ladder as ladder_module
from mindie_agent.sim.optimization.codesign import (
    _is_recover_ssm_commit_node,
    _min_emitted_decode_tokens_per_seq,
    _resolve_recover_ssm_k_buckets_by_replica,
    _snapshot_ring_case,
)
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.public import sdk
from mindie_agent.sim.public.origin import origin_exposed_clocks
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_COMPILER_DIGEST = "a" * 64


@pytest.fixture(scope="module")
def decode():
    case = sdk.compose_case("qwen3-32b", "A5", options={"layers": 1, "tp": 1, "quant": "bf16", "admission_mode": _PROBE})
    request = StepRequest("decode", context=16, scope="model", admission_mode=_PROBE)
    table = load_primitives(case.machine.sku)
    spine = CanonicalOriginSpine(case, primitive_table=Slot.of(table))
    invocation = spine.resolve_invocation(request)
    compiled = spine.compile_invocation(invocation.program, invocation)
    plan = compiled.physical_plan
    receipt = spine.evaluate(plan, request.scope)
    step = project_origin_step(
        case, request, invocation.environment, plan, receipt,
        executable=compiled.executable, primitive_table=table,
    )
    return case, request, spine, table, step


def _candidate(step, *, dcci=None):
    (rank, kernels), = step.physical_plan.kernels_by_rank
    members = tuple((op.occurrence_key[0], op.occurrence_key[-1]) for op in kernels[1:3])
    dcci_policy = (".*",) if dcci is not None else ()
    spec = SuperKernelRegionSpec(
        "decode-prefix", members, "test-compiler", "test-superkernel",
        dcci_after_kernel_end=Slot.of(dcci_policy), compiler_receipt_sha256=Slot.of(_COMPILER_DIGEST),
    )
    admission = SuperKernelAdmissionEvidence(
        spec.region_id, spec.abi_symbol, spec.compiler_revision, _COMPILER_DIGEST, dcci_policy,
    )
    return SuperKernelCandidate(spec, admission, rank, Slot.of(dcci) if dcci is not None else Slot.empty())


def test_l2_superkernel_rejects_unbound_evidence_and_unpriced_ub(decode):
    *_, step = decode
    candidate = _candidate(step)
    bad_compiler = replace(candidate, admission=replace(candidate.admission, compiler_revision="other-revision"))
    wrong_order = replace(candidate, region=replace(candidate.region, members=tuple(reversed(candidate.region.members))))
    for value, reason in (
        (bad_compiler, "superkernel_compiler_receipt_mismatch"),
        (wrong_order, "superkernel_region_order_or_placement_invalid"),
        (candidate, "fuse_region_ub_liveness_missing"),
    ):
        with pytest.raises(ModelingError, match=reason):
            ladder_module._lower_superkernel_candidate(step, value)


def test_removed_transaction_requires_a_placed_elimination_witness(decode):
    case, _, spine, _, step = decode
    (rank, kernels), = step.physical_plan.kernels_by_rank
    producer, consumer = kernels[1:3]
    output, = producer.output_ports
    size = output.physical_bytes
    identity = L2AccessIdentity(rank, PortName(output.port_name), producer.outputs[0].name, 0, size,
                                version=0, access_kind="write")
    write = DirectionalHbmAccess(rank, "write", size, size, 0, size, 128, size, "mte3",
                                 access_identity=Slot.of(identity))
    read = replace(write, direction="read", copy_pipe="mte2_aiv",
                   access_identity=Slot.of(replace(identity, access_kind="read")))
    members = (producer, consumer)
    traffic = (ResourceWorkTerms(hbm_write_bytes=size, aiv_ops=1), ResourceWorkTerms(hbm_read_bytes=size, aiv_ops=1))
    original = tuple(
        replace(
            spine.lower_kernel(kernel, step.physical_plan.hardware_env).source,
            execution_kind="dag", total_work=work,
            memory_delta=MemoryFootprintDelta(ub_peak_bytes=size),
            stages=(LeafStageSpec("transfer", work=work, hbm_accesses=(access,)),), sync_edges=(),
            branches=(), tile_waves=(), use_c11_wave_accel=False,
        )
        for kernel, access, work in zip(members, (write, read), traffic, strict=True)
    )
    producer_id, consumer_id = (member.occurrence_key[-1] for member in members)
    users = defaultdict(list)
    users[producer_id, output.port_name].extend(
        (consumer_id, port) for port in consumer.input_ports if port.producer_op_id == producer_id
    )
    leaves = dict(zip(members, original, strict=True))
    contraction = ladder_module.contract_physical_region(
        members, users, leaves.__getitem__, step.physical_plan.hardware_env, datapath_for_die(case.machine.dies[0]),
        active_parallelism="TP1", boundaries=(), layouts=("bound_tensor_ports",),
    )
    assert contraction.program.proof.pipeline_sram_fits
    assert size <= contraction.program.proof.ub_peak_bytes <= contraction.program.proof.ub_budget_bytes
    assert len(contraction.program.phases) == len(original)
    assert len(contraction.program.handoff_ms) == len(original)
    assert contraction.program.handoff_ms[0] == 0
    assert contraction.program.handoff_ms[1] > 0
    assert all(leaf.total_work.total_hbm_bytes == 0 for leaf in contraction.program.phases)
    assert all(leaf.total_work.total_aiv_ops == 1 for leaf in contraction.program.phases)
    stale = replace(read, access_identity=Slot.of(replace(read.access_identity.value, version=1)))
    stale_consumer = replace(original[1], stages=(replace(original[1].stages[0], hbm_accesses=(stale,)),))
    with pytest.raises(ModelingError, match="fuse_region_private_version_unproven"):
        ladder_module.contract_physical_region(
            members, users, {producer: original[0], consumer: stale_consumer}.__getitem__,
            step.physical_plan.hardware_env, datapath_for_die(case.machine.dies[0]),
            active_parallelism="TP1", boundaries=(), layouts=("bound_tensor_ports",),
        )
    candidate = _candidate(step)
    region = replace(candidate.region, members=((0, producer_id), (0, consumer_id)))
    witness = ElimWitness(
        f"{producer_id}:{output.port_name}", "ub", 0, 1, size, contraction.program.proof.ub_budget_bytes,
        producer=Slot.of((0, producer_id)), consumers=((0, consumer_id),),
        coherence_domain=Slot.of(ValidatedDomainId(f"die:{rank}")),
    )
    verify = ladder_module._verify_superkernel_eliminations
    verify(replace(candidate, region=replace(region, eliminations=(witness,))), members, users, original, contraction)
    with pytest.raises(ModelingError, match="superkernel_elimination_inventory_mismatch"):
        verify(replace(candidate, region=region), members, users, original, contraction)
    with pytest.raises(ModelingError, match="superkernel_elimination_residency_mismatch"):
        bad_witness = replace(witness, life_hi=0)
        verify(replace(candidate, region=replace(region, eliminations=(bad_witness,))), members, users, original, contraction)


def test_dcci_program_is_required_and_cannot_substitute_for_ub_evidence(decode):
    _, _, spine, _, step = decode
    (_, kernels), = step.physical_plan.kernels_by_rank
    source = spine.lower_kernel(kernels[1], step.physical_plan.hardware_env).source
    overhead_ms = 0.01
    dcci = replace(
        source, execution_kind="dag", total_work=ResourceWorkTerms(),
        stages=(LeafStageSpec("dcci_after_kernel_end", latency_ms=overhead_ms, keep_empty=True),),
        sync_edges=(), branches=(), tile_waves=(), emitted_ports=(),
        memory_delta=MemoryFootprintDelta(), useful_flops=Metric.unobserved(), use_c11_wave_accel=False,
    )
    candidate = _candidate(step, dcci=dcci)
    with pytest.raises(ModelingError, match="superkernel_compiler_receipt_mismatch"):
        ladder_module._lower_superkernel_candidate(step, replace(candidate, dcci_program=Slot.empty()))

    with pytest.raises(ModelingError, match="fuse_region_ub_liveness_missing"):
        ladder_module._lower_superkernel_candidate(step, candidate)


def test_canonical_target_receipt_conserves_step_and_exposure(decode):
    case, request, _, table, _ = decode
    receipt = solve_target_step_receipt(
        case, request, primitive_table=table, max_trials=0, comparison_policy="simulation_only",
    )
    assert receipt.primitive_table_digest == table.canonical_envelope_sha256()
    assert tuple(stage.status for stage in receipt.stages) == ("committed", "committed", "committed", "skipped")
    assert all(delta == 0 for delta in receipt.telescoping_deltas_ns)
    for stage in receipt.stages:
        assert stage.step_eval.present and stage.memory_receipt.present
        assert stage.step_eval.value.primitive_table_digest == receipt.primitive_table_digest
        assert stage.idle_or_wait_ns + sum(ns for _, ns in stage.exposed_ns_by_occ) == stage.span_ns
        step = stage.step_eval.value
        assert isinstance(step, OriginStepEvaluation)
        assert step.evaluated_origin.physical_plan_sha256 == step.physical_plan.physical_plan_sha256
        clocks = origin_exposed_clocks(step)
        assert clocks.wall_ns == stage.span_ns
        assert sum(row.exposed_ns for row in clocks.occurrences) == stage.span_ns
        assert sum(row.exclusive_ns for row in clocks.occurrences) == sum(lane.busy_ns for lane in clocks.lane_busy_ns)
    receipt.assert_zero_ns_empty_identity()


def test_codesign_uses_placed_verify_rows_and_explicit_state_commit(decode):
    case, *_ = decode
    parallel = ParallelSpec(dp=2)
    case = replace(case, runtime=replace(case.runtime, parallel=parallel, mtp_acceptance_length=Slot.of(1.5)))
    verify = RequestView.create("verify", 1, 16, True, "decode", draft_proposal_tokens=2)
    committed = replace(
        verify, request_id="committed", draft_proposal_tokens=1, draft_advanced_tokens=2,
        draft_acceptance_resolved=True, state_version=7, state_slot=Slot.of(3),
    )
    retired = replace(verify, request_id="retired", draft_acceptance_resolved=True, draft_advanced_tokens=0)
    padded = replace(verify, request_id="padding", padding=True)
    request = StepRequest(
        "decode", scope="model", admission_mode=_PROBE, requests_by_replica=((0, (verify, padded)), (1, (committed, retired))),
    )
    assert _resolve_recover_ssm_k_buckets_by_replica(case, request) == ({0: {2: 1}, 1: {1: 1, 2: 1}}, 2, 2)
    assert _min_emitted_decode_tokens_per_seq(case, request) == 0.0
    assert _min_emitted_decode_tokens_per_seq(
        case, replace(request, requests_by_replica=((0, (verify, padded)), (1, (committed,)))),
    ) == 1.5

    verify_op = OpSpec("recurrent_verify", "recover_ssm_commit", "decode", 0, 0, (), (1,), (1,), (1,), (1,))
    recurrent = verify_op.execution.recurrent
    verify_op = replace(verify_op, execution=replace(
        verify_op.execution, recurrent=replace(recurrent, state_contract=Slot.of("compact_record")),
    ))
    commit_op = replace(verify_op, execution=replace(
        verify_op.execution, recurrent=replace(recurrent, state_contract=Slot.of("commit")),
    ))
    assert not _is_recover_ssm_commit_node(verify_op)
    assert _is_recover_ssm_commit_node(commit_op)


def test_unpriced_recover_ssm_opportunity_requires_receipt_for_feasibility():
    case = sdk.compose_case(
        "kimi-k3", "Ascend950DT_9582",
        options={"admission_mode": _PROBE, "layers": 1, "tp": 1, "ep": 1, "mtp_proposal_tokens": 2, "recover_ssm": True},
    )
    view = RequestView.create("speculate", 1, 16, True, "decode", draft_proposal_tokens=2)
    request = StepRequest("decode", scope="model", admission_mode=_PROBE, requests=(view,))
    options = collect_codesign_opportunities(case, step_request=request)
    ring, = [item for item in options if item.opportunity_id == "space_time_recover_ssm_snapshot_ring"]
    assert ring.space_time.value.delta_hbm_bytes > 0
    assert ring.space_time.value.delta_step_ms == 0.0
    assert not ring.space_time.value.feasible_under_hbm_and_sla
    alt = _snapshot_ring_case(case)
    assert not alt.runtime.recover_ssm
    assert not any(
        item.opportunity_id == ring.opportunity_id
        for item in collect_codesign_opportunities(alt, step_request=request)
    )
