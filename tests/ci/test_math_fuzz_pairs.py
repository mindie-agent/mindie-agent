# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the math catalog and shrink real artifacts without test doubles."""

import ast
from dataclasses import replace

import pytest
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation
from scripts.ci.fuzz_sim_conservation import Config, assess
from scripts.ci.sim.math_fuzz_pairs import (
    CONSERVATION_PAIRS,
    MATH_FUZZ_LAWS,
    MATH_FUZZ_WITNESS_SCHEMA,
    METAMORPHIC_PAIRS,
    STAGE_E_PAIRS,
    PairMetrics,
    check_comm_group_algebra,
    check_spec_bounds,
    check_subgraph_conservation,
    check_zero_leak,
    compare_pair_metrics,
    evaluate_pair,
    evaluate_pair_arm,
    shrink_pair_failure,
)

pytestmark = pytest.mark.tier0

_KIMI = Config("kimi-k3", "Ascend910_9362", layers=2, batch=2, tp=2, ep=2)
_MXFP = Config("qwen3-32b", "Ascend950DT_9582", quant="w8a8_mxfp8")


def test_catalog() -> None:
    assert {pair.pair_id for pair in CONSERVATION_PAIRS} == {
        "operator-floor", "stage-resident-hbm", "export-step-span", "dp-local-batch",
    }
    assert {pair.pair_id for pair in STAGE_E_PAIRS} == {"collective-payload", "leaf-resource-floor"}
    assert {law.law_id: law.name for law in MATH_FUZZ_LAWS} == {
        "6": "subgraph-conservation", "7": "comm-group-algebra", "8": "zero-leak-and-spec-bounds",
    }
    pair, = METAMORPHIC_PAIRS
    assert (pair.pair_id, pair.relation) == ("pair-1", "equal")
    assert MATH_FUZZ_WITNESS_SCHEMA == "mindie-sim.math-fuzz-witness/1"


@pytest.fixture(scope="module")
def kimi() -> OriginStepEvaluation:
    return evaluate_pair_arm(_KIMI, poisoned=False)


def _with_kernel(plan: PhysicalKernelPlan, replacement: PhysicalKernelOp) -> PhysicalKernelPlan:
    return replace(plan, kernels_by_rank=tuple(
        (rank, tuple(replacement if item.occurrence_key == replacement.occurrence_key else item for item in kernels))
        for rank, kernels in plan.kernels_by_rank
    ))


def test_law_six_checks_live_supply_and_rejects_erased_mxfp_scale() -> None:
    step = evaluate_pair_arm(_MXFP, poisoned=False)
    plan, receipt = step.physical_plan, step.evaluated_origin
    assert not tuple(check_subgraph_conservation(plan, receipt))
    kernel, ports, index = next(
        (kernel, kernel.input_ports, index)
        for _, kernels in plan.kernels_by_rank for kernel in kernels
        for index, port in enumerate(kernel.input_ports)
        if port.scale_dtype == "fp8_e8m0" and port.scale_bytes > 0
    )
    port = ports[index]
    broken_ports = (*ports[:index], replace(port, scales=replace(port.scales, byte_count=0)), *ports[index + 1:])
    broken_plan = _with_kernel(plan, replace(kernel, input_ports=broken_ports))
    finding, = check_subgraph_conservation(broken_plan, receipt)
    assert finding.law_id == "6" and "zero_or_underdeclared_scale_bytes" in finding.detail


def test_law_seven_checks_ordered_fibers_and_rejects_malformed_group(kimi: OriginStepEvaluation) -> None:
    plan = kimi.physical_plan
    lattice = RankLatticeSpec(tp=2, dp=1, pp=1, ep=2)
    assert not tuple(check_comm_group_algebra(lattice, plan))
    kernel = next(kernel for _, kernels in plan.kernels_by_rank for kernel in kernels if kernel.hccl_group.present)
    peer = next(rank for rank in kernel.hccl_group.value.ranks if rank != kernel.occurrence_key[2])
    broken = replace(kernel, hccl_group=Slot.of(replace(kernel.hccl_group.value, ranks=(peer, peer))))
    findings = check_comm_group_algebra(lattice, _with_kernel(plan, broken))
    assert [(item.law_id, item.root_signature) for item in findings] == [("7", "invalid-hccl-group-membership")]
    for ranks in (tuple(reversed(kernel.hccl_group.value.ranks)), (kernel.occurrence_key[2], peer + 2)):
        broken = replace(kernel, hccl_group=Slot.of(replace(kernel.hccl_group.value, ranks=ranks)))
        assert [item.root_signature for item in check_comm_group_algebra(lattice, _with_kernel(plan, broken))] == [
            "hccl-group-fiber-mismatch",
        ]
    noncanonical = replace(lattice, rank_grid_order=("tp", "pcp", "dp", "pp"))
    assert next(check_comm_group_algebra(noncanonical, plan)).root_signature == "noncanonical-rank-grid-order"


def test_law_eight_checks_pmf_and_flags_disabled_lineage(kimi: OriginStepEvaluation) -> None:
    spec = SpeculativeSpec(2, accepted_distribution=Slot.of((0.0, 5e-9, 1.0)))
    assert 1.0 <= spec.expected_committed_tokens() < 3.0
    assert not tuple(check_spec_bounds(spec))
    plan, receipt = kimi.physical_plan, kimi.evaluated_origin
    assert not tuple(check_zero_leak(plan, receipt))
    feature = "shared_expert_multistream_overlap"
    assert feature in plan.feature_plan.value.disabled_feature_ids
    kernel = plan.kernels_by_rank[0][1][0]
    broken = _with_kernel(plan, replace(kernel, feature_lineage_ids=(*kernel.feature_lineage_ids, feature)))
    findings = check_zero_leak(broken, receipt)
    assert [(item.law_id, item.root_signature) for item in findings] == [("8", f"disabled-feature-leak/{feature}")]


def test_assess_runs_new_laws() -> None:
    result = assess(_MXFP)
    assert {"6", "7", "8"} <= set(result.checked)
    assert not result.violations


def test_pair_one_exact_delta_and_synthetic_mismatch() -> None:
    result = evaluate_pair(_KIMI, _KIMI)
    assert result.delta == PairMetrics(0, 0, 0)
    assert not result.violations
    mismatch = compare_pair_metrics(PairMetrics(10, 20, 30), PairMetrics(11, 18, 33))
    assert mismatch.delta == PairMetrics(1, -2, 3)
    assert [finding.signature for finding in mismatch.violations] == [
        ("pair-1", "delta/step_span_ns"), ("pair-1", "delta/link_bytes"), ("pair-1", "delta/hbm_bytes"),
    ]


def test_joint_shrinker_preserves_real_failure_and_emits_runnable_reproducer() -> None:
    config = Config("qwen3-8b", "Ascend910_9362", layers=2)
    other = replace(config, batch=2)
    violation = next(finding for finding in evaluate_pair(config, other).violations
                     if finding.root_signature == "delta/hbm_bytes")
    witness = shrink_pair_failure(config, other, violation)
    assert witness == shrink_pair_failure(config, other, violation)
    assert witness.schema == MATH_FUZZ_WITNESS_SCHEMA
    assert (witness.original_left, witness.original_right) == (config, other)
    assert (witness.minimized_left, witness.minimized_right) == (
        replace(config, layers=1), replace(other, layers=1),
    )
    tree = ast.parse(witness.reproducer)
    exec(compile(tree, "<pair witness>", "exec"), {})
