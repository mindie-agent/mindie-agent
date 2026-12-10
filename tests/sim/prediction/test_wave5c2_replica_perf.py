# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bit-exact comparison of replica reuse with independent rank compilation."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub import lowering, spine
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.parametrize("counts", [(2, 2, 2, 2), (1, 1, 2, 2), (1, 2, 1, 2)])
@pytest.mark.parametrize("spec_k", [0, 7])
@pytest.mark.parametrize("force_eplb", [False, True])
@pytest.mark.case_timeout(90)  # Compile, replay and hash both full DP cohorts.
def test_replica_graph_plan_and_receipt_equivalence(counts, spec_k, force_eplb):
    options = {
        "quant": "w8a8", "layers": 4, "dp": len(counts), "tp": 1, "ep": len(counts), "pp": 1,
        "prompt_tokens": 512, "output_tokens": 32, "concurrency": sum(counts),
        "enable_force_eplb": force_eplb, "graph_capture_mode": "decode_only_graph_capture",
    }
    if spec_k:
        options.update(spec_method="mtp", mtp_proposal_tokens=spec_k, mtp_acceptance_length=4.0)
    case = api.compose_case("glm-5.3-flash", "Ascend910_9362", options={"admission_mode": _PROBE, **options})
    step = StepRequest("decode", spec_k + 1, 512, counts, admission_mode=_PROBE, scope="model")
    shared_spine = spine.CanonicalOriginSpine(case)
    env = shared_spine.resolve_environment(step)
    shared = shared_spine.resolve_invocation(step, environment=env)
    shared_plan = shared_spine.compile_physical_plan(shared.program, shared)

    resolved_case = spine.consume_target_declaration(shared.base.case, shared.graphs)
    fusion = shared_spine.resource_fusion and env.feature_plan.fusions.resource_fusion
    rules = (*shared_spine._prediction.rewrite.rules,)
    if fusion:
        rules = (spine._ResourceFusion(resolved_case, env.feature_plan), *rules)
    pipeline = spine.RewritePipeline(rules)
    rewritten = pipeline.rewrite_step_graphs(shared.base, shared.graphs, resource_fusion=False)
    executable = []
    for entry in rewritten.executable:
        ops = spine.expand_source_calls(entry.ops, resolved_case.runtime.kernels)
        if env.requested_essence.specified:
            ops = shared_spine.bind_capture_regions(
                ops, rewritten.request_views.get(entry.replica, ()), resolved_case.runtime,
            )
        executable.append(replace(entry, ops=ops))
    rewritten = replace(rewritten, executable=tuple(executable))
    base_resolver = (
        spine._IterationAbiResolver() if env.feature_plan.moe.force_eplb_mode != "off"
        else DefaultAbiCapabilityResolver()
    )
    independent_plan = lowering.compile_plan(
        shared.program, rewritten, resolved_case, env.hardware, env.stack_policy,
        env.abi_snapshot, spine._CompileAbiResolver(base_resolver),
        resource_fusion=fusion,
        rewrite_names=tuple(rule.name for rule in pipeline.rules),
        feature_plan=Slot.of(env.feature_plan),
        reuse_ranks=False,
        rank_invariant_ep_owner=True,
        primitive_table=shared_spine.primitive_table,
    )
    kernels_by_rank, _ = shared_spine.project_capture_regions(
        independent_plan.kernels_by_rank, rewritten.executable,
    )
    independent_plan = replace(independent_plan, kernels_by_rank=kernels_by_rank)

    assert shared_plan.kernels_by_rank == independent_plan.kernels_by_rank
    assert shared_plan.subgraph_demand == independent_plan.subgraph_demand
    assert shared_plan.pre_contraction_demand == independent_plan.pre_contraction_demand
    assert {entry.replica for entry in shared_plan.pre_contraction_demand.value.entries
            if entry.has_positive_work_demand} == set(range(len(counts)))
    sealed_independent = replace(
        shared_plan, kernels_by_rank=independent_plan.kernels_by_rank,
        pre_contraction_demand=independent_plan.pre_contraction_demand, subgraph_demand=independent_plan.subgraph_demand,
    )
    assert shared_plan.verify_work_conservation() == sealed_independent.verify_work_conservation()
    shared_receipt = shared_spine.evaluate(shared_plan, step.scope)
    independent_receipt = shared_spine.evaluate(sealed_independent, step.scope)
    for replica, views in shared.graphs.request_views.items():
        assert tuple(view.request_id for view in views) == tuple(f"analysis{replica}:{i}" for i in range(counts[replica]))
        assert tuple(view.state_slot.value for view in views) == tuple(range(counts[replica]))
    assert shared_receipt == independent_receipt
    assert shared_receipt.kernels == independent_receipt.kernels
    assert shared_receipt.receipt_sha256 == independent_receipt.receipt_sha256
