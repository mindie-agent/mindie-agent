# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the typed capture, sharding, and origin replay boundaries."""

from dataclasses import replace
from pickle import dumps, loads
from typing import get_args

import pytest
from mindie_agent.contracts.ir.types import Phase
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.ascend import profile_spec
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub import spine as origin
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions, resolve_force_eplb_mode
from mindie_agent.sim.ir import origin_receipt
from mindie_agent.sim.ir.feature_plan import (
    CaptureBoundaryPolicy,
    CaptureBucketSet,
    EngineFeatureEssenceIR,
    MicrobatchSchedulePolicy,
)
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    ParameterNodeSelector,
    ParameterShardingRule,
    PerLinearShardingPolicy,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution.dispatch import _partition_microbatches
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("phase", get_args(Phase))
@pytest.mark.parametrize(("mode", "selected"), [
    ("eager", (None, "none")), ("full", (8, "full")),
    ("piecewise", (8, "piecewise")), ("mixed", (8, "full")),
])
def test_capture_bucket_mode_is_phase_unrestricted(phase, mode, selected):
    policy = CaptureBoundaryPolicy(
        mode_by_phase=((phase, mode),), bucket_sets=(CaptureBucketSet("rows", "tokens", (8, 16)),),
    )
    assert GraphPolicy().select_boundary((RequestView.create("r", 7, 0, False, phase),), policy) == selected


@pytest.mark.parametrize("lengths", [(100, 50), (100, 100)])
def test_request_buckets_enforce_token_and_slot_capacity(lengths):
    views = tuple(RequestView.create(str(i), length, 0, False, "decode") for i, length in enumerate(lengths))
    buckets = CaptureBucketSet("decode_requests", "requests", (2,), max_slots=16, allow_ragged=True)
    policy = CaptureBoundaryPolicy(mode="full", bucket_sets=(buckets,))
    graph = GraphPolicy()
    assert graph.select_boundary(views, policy) == (None, "none")
    assert graph.select_boundary(views, replace(policy, fallback_mode="piecewise")) == (None, "none")
    larger = replace(policy, bucket_sets=(replace(buckets, max_slots=200),))
    assert graph.select_boundary(views, larger) == (200, "full")


def test_a2_dp_ep_force_eplb():
    assert resolve_force_eplb_mode(
        arch="A2", has_moe=True, sp_enabled=False, tp=1, dp=4, ep=4, dcp=1,
    ) == "dp_ep"
    case = parse_case(compose_case(
        "qwen3-30b-a3b", "A2", admission_mode=_PROBE, dp=4, ep=4, layers=1, prompt_tokens=16, output_tokens=2,
        enable_force_eplb=True,
    ))
    spine = origin.CanonicalOriginSpine(case)
    env = spine.resolve_environment(StepRequest("decode", admission_mode=_PROBE, context=16, scope="model"))
    assert env.feature_plan.moe.force_eplb_mode == "dp_ep"


def test_a2_dense_sequence_parallel_is_admitted():
    case = parse_case(compose_case("qwen3-8b", "A2", admission_mode=_PROBE, tp=2, layers=1, prompt_tokens=16, output_tokens=2))
    spine = origin.CanonicalOriginSpine(case, feature_options=Slot.of(FeatureRequestOptions(sp=Override.of(True))))
    environment = spine.resolve_environment(StepRequest("decode", admission_mode=_PROBE, context=16, scope="model"))
    assert environment.feature_plan.parallel.sp_enabled


def test_dense_typed_local_tp_cohort():
    case = parse_case(compose_case("qwen3-8b", "A3", admission_mode=_PROBE, dp=2, layers=1, prompt_tokens=16, output_tokens=2))
    sharding = PerLinearShardingPolicy((
        ParameterShardingRule(
            ParameterNodeSelector("gqa.o_proj", "body"), (AxisPartition(1, "local_tp", 2),),
        ),
    ), strict_total_coverage=False)
    essence = EngineFeatureEssenceIR(sharding=sharding)
    case = replace(case, runtime=replace(case.runtime, engine_feature_essence=Slot.of(essence)))
    body_request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=16, sequences=(2, 1), scope="body")
    body_invocation = origin.CanonicalOriginSpine(case).resolve_invocation(body_request)
    graphs = dict(body_invocation.logical_graph.nodes_by_rank)
    assert tuple(graphs) == (0, 1)
    assert all(any((node.sharding.group_axis.value.value if node.sharding.group_axis.present else None) == "local_tp" for node in graph)
               for graph in graphs.values()), [
        (
            node.op_id,
            node.execution.lowering.linear_role.value_or(None),
            node.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category.value_or(None),
        )
        for node in graphs[0] if node.semantic_kind == "output_projection"
    ]

    spine = origin.CanonicalOriginSpine(case)
    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    environment = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=environment)
    physical = spine.compile_physical_plan(invocation.program, invocation)
    assert spine.evaluate(physical).receipt_sha256


def test_lpt_partitions_preserve_rows_and_balance_query_work():
    requests = tuple(RequestView.create(str(i), size, 0, False, "prefill")
                     for i, size in enumerate((32, 1, 32, 1, 1, 1)))
    policy = MicrobatchSchedulePolicy(pp_microbatches=2)
    partitions = _partition_microbatches(requests, 2, policy)
    assert sorted(slot for partition in partitions for slot in partition) == list(range(len(requests)))
    assert [sum(requests[slot].q_len for slot in partition) for partition in partitions] == [34, 34]


@pytest.mark.parametrize("partition_policy", ["lpt_balanced", "chunk_split"])
def test_microbatch_ratio_mismatch_uses_equal_weights(partition_policy):
    requests = tuple(RequestView.create(str(i), 1, 0, False, "prefill") for i in range(3))
    policy = MicrobatchSchedulePolicy(
        pp_microbatches=2, pp_partition_policy=partition_policy, pp_microbatch_token_ratios=(1.0, 0.0),
    )
    assert _partition_microbatches(requests, 3, policy) == ((0,), (1,), (2,))
    if partition_policy == "lpt_balanced":
        assert _partition_microbatches(requests, 2, policy) == ((0, 1, 2), ())


def test_origin_plan_replays_after_transport():
    case = parse_case(compose_case("qwen3-8b", "A3", admission_mode=_PROBE, tp=1, layers=1, prompt_tokens=16, output_tokens=2))
    essence = EngineFeatureEssenceIR(
        capture=CaptureBoundaryPolicy(mode="piecewise"),
        microbatch=MicrobatchSchedulePolicy(pp_microbatches=2),
    )
    spine = origin.CanonicalOriginSpine(case, feature_options=Slot.of(FeatureRequestOptions(essence=Override.of(essence))))
    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    env = spine.resolve_environment(request)
    assert env.feature_plan.essence == essence
    invocation = spine.resolve_invocation(request, environment=env)
    graph = invocation.logical_graph
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.logical_graph_sha256 == graph.logical_graph_sha256
    assert all(len(getattr(plan, name)) == 64 for name in (
        "resolved_deployment_sha256", "rewrite_plan_digest", "abi_snapshot_digest",
        "workload_binding_sha256", "memory_bindings_sha256", "sparse_span_digest",
    ))
    assert plan.resolved_scheduling.present
    assert plan.capture_segments
    transported = loads(dumps(plan))
    fresh = origin.CanonicalOriginSpine(case)
    assert transported.physical_plan_sha256 == plan.physical_plan_sha256
    expected = spine.evaluate(plan).receipt_sha256
    assert fresh.evaluate(transported).receipt_sha256 == expected

    assert origin.CohortIterationPlan is origin_receipt.CohortIterationPlan
    assert origin.MemoryBindings is origin_receipt.MemoryBindings
    assert origin.IterationEvents is origin_receipt.IterationEvents


def test_sku_profile_lookup_is_recursively_read_only():
    sku = "Ascend910_9391"
    profile = profile_spec(sku)
    assert profile.present and profile_spec(sku) is profile
    with pytest.raises(TypeError):
        profile.value["device"]["rates"]["hbm"] = 1
