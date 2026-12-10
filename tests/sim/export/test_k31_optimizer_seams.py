# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Require replay, versioned traffic and typed algebra for K3.1 optimization."""

from dataclasses import replace

import pytest
from mindie_agent.sim.export.action_plan import _is_verified_new_fusion, build_comparison_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.optimization.fusion_witness import _local_region_buffers, _vector_region_leaf
from mindie_agent.sim.public.origin import origin_exposed_clocks
from mindie_agent.sim.public.reporting import build_export_bundle
from mindie_agent.sim.rewrite.dual_cert import _semantic_vector_operations
from mindie_agent.sim.rewrite.verify import AlgebraicTrait, classify_op_traits
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.report import AlignedComparisonRow
from mindie_agent.sim.templates.fuse_region import ResidentTransfer, compile_resident_region
from scripts.dev.kimi_k31_ordered_oracle import _ORACLE
from tests.sim.runtime.test_k31_exposed_clocks import (
    BF16_CASE,
    MXFP_CASE,
    archive_entries,
    assert_additive,
    evaluate_capture,
)

_GAIN_BASELINE = "V4C-A3-9382-KIMIK31-13L-BF16-SWEEP-RC1-BS1-CTX4K"
_GAIN_CANDIDATE = "V4C-A3-9382-KIMIK31-13L-BF16-KVC8-TP4EP4-DCP4-MSO-FC1-RC1-BSPD1-CTX4K"

pytestmark = [
    pytest.mark.case_timeout(120),
    pytest.mark.skipif(not _ORACLE.is_file(), reason="requires the sealed U133 archive"),
]


@pytest.fixture(scope="module")
def baseline():
    return evaluate_capture(BF16_CASE)


def test_family_and_opaque_work_cannot_supply_algebra_or_dual_work(baseline):
    _, step = baseline
    vector = next(row.op_spec.value for row in step.operators if row.op_spec.present
                  and row.op_spec.value.semantics.present
                  and isinstance(row.op_spec.value.semantics.value, VectorSemantics)
                  and _semantic_vector_operations(row.op_spec.value) > 0)
    assert classify_op_traits(vector).trait != AlgebraicTrait.CONTROL_BARRIER
    opaque = replace(vector, semantics=EMPTY_SLOT, family="rmsnorm", vector_ops=100_000_000)
    assert classify_op_traits(opaque).trait == AlgebraicTrait.CONTROL_BARRIER
    assert _semantic_vector_operations(opaque) == 0
    masquerading = replace(vector, family="allreduce", vector_ops=100_000_000)
    assert classify_op_traits(masquerading) == classify_op_traits(vector)
    assert _semantic_vector_operations(masquerading) == _semantic_vector_operations(vector)


def test_vector_region_rejects_untyped_or_observed_state(baseline):
    _, step = baseline
    row = next(row for row in step.operators if isinstance(row.physical_kernel.spec, VectorNormKernelSpec)
               and row.physical_kernel.spec.vector_terms.present and row.op_spec.present)
    op, kernel = row.op_spec.value, row.physical_kernel
    assert not _vector_region_leaf(replace(kernel, spec=replace(kernel.spec, vector_terms=EMPTY_SLOT)), op)
    observed = replace(op.execution.attention, cache_visible=Slot.of(True))
    assert not _local_region_buffers(kernel, replace(op, execution=replace(op.execution, attention=observed)))


def test_fusion_rejects_zero_ub_and_size_only_private_edges():
    case, step = evaluate_capture(MXFP_CASE)
    common = step.physical_plan.hardware_env
    spine = CanonicalOriginSpine(case)
    first_rank, kernels = step.physical_plan.kernels_by_rank[0]
    leaf = next(leaf for kernel in kernels
                if (leaf := spine.lower_kernel(kernel, common).source).memory_delta.ub_peak_bytes > 0
                and not leaf.stream_overlap.wait_events and not leaf.stream_overlap.signal_events
                and not leaf.total_work.hccl_bytes and not leaf.total_work.aicpu_ms
                and not leaf.memory_delta.persistent_delta_bytes
                and any(stage.hbm_accesses for stage, _ in leaf.stage_runs()))
    die = next(die for die in case.machine.dies if die.rank == first_rank)
    datapath = datapath_for_die(die)
    options = dict(envelope=common.dispatch_envelope.value, active_parallelism="single_owner", boundaries=(), layouts=())
    zero_ub = replace(leaf, memory_delta=replace(leaf.memory_delta, ub_peak_bytes=0))
    with pytest.raises(ModelingError, match="fuse_region_ub_liveness_missing"):
        compile_resident_region(datapath, (zero_ub,), (), **options)
    size = next(access.logical_bytes for stage, _ in leaf.stage_runs() for access in stage.hbm_accesses)
    with pytest.raises(ModelingError, match="fuse_region_private_version_unproven"):
        compile_resident_region(datapath, (leaf, leaf), (ResidentTransfer(0, (1,), "unrelated", size, "bf16"),), **options)


def test_abi_extension_text_cannot_verify_an_action(baseline):
    case, step = baseline
    bundle = build_export_bundle(case, step_eval=step)
    first, second = bundle.operators[:2]
    unverified = replace(first, needs_new_kernel=True, is_shipping_abi=False, new_kernel_spec="abi_variant_extension")
    row = AlignedComparisonRow(first.archetype_id, first.layer_label, 1, first.submodule,
                               (first, second), (unverified,), "N->1", "")
    assert not _is_verified_new_fusion(row, fuse_outputs=set())
    assert not _is_verified_new_fusion(row, fuse_outputs={unverified.op_id})
    assert not _is_verified_new_fusion(row, fuse_outputs={second.op_id}, rewrite_verified=True)


def test_bf16_to_c8_action_is_a_pair_of_independent_origin_replays(baseline):
    case, step = baseline
    candidate_case, candidate_step = evaluate_capture(BF16_CASE, c8_counterfactual=True)
    before = build_export_bundle(case, step_eval=step)
    after = build_export_bundle(candidate_case, step_eval=candidate_step)
    plan = build_comparison_plan(before, after)
    replay = plan.counterfactual
    assert replay is not None
    assert replay.baseline.receipt_sha256 == step.evaluated_origin.receipt_sha256
    assert replay.candidate.receipt_sha256 == candidate_step.evaluated_origin.receipt_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)
    assert replay.candidate.kv_cache_bytes < replay.baseline.kv_cache_bytes
    assert replay.saved_ns == replay.baseline.clocks.wall_ns - replay.candidate.clocks.wall_ns
    assert replay.saved_ns == sum(amount for _, amount in replay.saved_ns_by_category)
    assert plan.waterfall.before_step_ns - plan.waterfall.after_step_ns == replay.saved_ns
    assert plan.waterfall.reconciliation_error_ns == 0
    cache_action, = plan.verified_actions
    assert cache_action.action_id == "kv_cache"
    assert cache_action.replays == replay
    assert cache_action.saved_ns == replay.saved_ns


def test_bf16_to_c8_archived_deployment_gain():
    baseline_case, baseline = evaluate_capture(_GAIN_BASELINE)
    candidate_case, candidate = evaluate_capture(_GAIN_CANDIDATE)
    plan = build_comparison_plan(
        build_export_bundle(baseline_case, step_eval=baseline),
        build_export_bundle(candidate_case, step_eval=candidate),
    )
    replay = plan.counterfactual
    assert replay is not None
    for side, step in ((replay.baseline, baseline), (replay.candidate, candidate)):
        clocks = origin_exposed_clocks(step)
        assert_additive(clocks)
        assert side.clocks.wall_ns == clocks.wall_ns == step.evaluated_origin.summary.step_span_ns
        assert side.receipt_sha256 == step.evaluated_origin.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.saved_ns == sum(saved for _, saved in replay.saved_ns_by_category)
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)

    entries = archive_entries()
    before_observed = entries[_GAIN_BASELINE]["receipt_timing"]["obs_fwd_ms"]
    after_observed = entries[_GAIN_CANDIDATE]["receipt_timing"]["obs_fwd_ms"]
    observed_saved_ms = before_observed - after_observed
    predicted_saved_ms = replay.saved_ns / 1_000_000
    assert observed_saved_ms > 0
    relative_error = abs(predicted_saved_ms - observed_saved_ms) / observed_saved_ms
    assert relative_error <= 0.02, (
        f"replay {predicted_saved_ms:.6f} ms, silicon {observed_saved_ms:.6f} ms, "
        f"relative gain error {relative_error:.4%}"
    )
