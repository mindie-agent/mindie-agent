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
from mindie_agent.sim.hub import spine as origin
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions, resolve_force_eplb_mode
from mindie_agent.sim.ir import origin_receipt
from mindie_agent.sim.ir.feature_plan import (
    CaptureBoundaryPolicy,
    CaptureBucketSet,
    EngineFeatureEssenceIR,
    MicrobatchSchedulePolicy,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    ParameterNodeSelector,
    ParameterShardingRule,
    PerLinearShardingPolicy,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution.dispatch import _partition_microbatches
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from tests.sim.hub._fixtures import compile_hub_step, compose_hub_case, resolve_hub_environment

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
    case = compose_hub_case(
        "qwen3-30b-a3b", "A2", admission_mode=_PROBE, dp=4, ep=4, layers=1, prompt_tokens=16, output_tokens=2,
        enable_force_eplb=True,
    )
    env = resolve_hub_environment(case, StepRequest("decode", admission_mode=_PROBE, context=16, scope="model"))
    assert env.feature_plan.moe.force_eplb_mode == "dp_ep"


def test_a2_dense_sequence_parallel_is_admitted():
    case = compose_hub_case("qwen3-8b", "A2", admission_mode=_PROBE, tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    environment = resolve_hub_environment(
        case,
        StepRequest("decode", admission_mode=_PROBE, context=16, scope="model"),
        feature_options=Slot.of(FeatureRequestOptions(sp=Override.of(True))),
    )
    assert environment.feature_plan.parallel.sp_enabled


def test_dense_typed_local_tp_cohort():
    case = compose_hub_case("qwen3-8b", "A3", admission_mode=_PROBE, dp=2, layers=1, prompt_tokens=16, output_tokens=2)
    sharding = PerLinearShardingPolicy((
        ParameterShardingRule(
            ParameterNodeSelector("gqa.o_proj", "body"), (AxisPartition(1, "local_tp", 2),),
        ),
    ), strict_total_coverage=False)
    essence = EngineFeatureEssenceIR(sharding=sharding)
    case = replace(case, runtime=replace(case.runtime, engine_feature_essence=Slot.of(essence)))
    body_request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=16, sequences=(2, 1), scope="body")
    _, _, body_graph, body_plan = compile_hub_step(case, body_request)
    # The verified source stays replicated. The sharding policy is
    # applied to physical plans by the local TP cohort rewrite.
    assert tuple(rank for rank, _ in body_graph.nodes_by_rank) == (0, 1)
    assert len(body_plan.kernels_by_rank) == 2
    for _, kernels in body_plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        exchange, scatter = (op for op in kernels if isinstance(op.spec, CollectiveKernelSpec)
                             and op.spec.comm_axis == "local_tp")
        assert exchange.hccl_group.value.ranks == scatter.hccl_group.value.ranks == (0, 1)
        assert exchange.abi_binding.aclnn_symbol == "HcclAlltoAll"
        assert scatter.abi_binding.aclnn_symbol == "HcclReduceScatter"
        matrix = by_id[scatter.input_ports[0].producer_op_id]
        assert matrix.input_ports[0].producer_op_id == exchange.occurrence_key[-1]
        assert exchange.input_ports[0].producer_op_id in by_id
        assert matrix.input_ports[0].logical_shape == exchange.output_ports[0].logical_shape
        rows, hidden = scatter.output_ports[0].logical_shape
        assert matrix.input_ports[0].logical_shape == (rows * 2, hidden // 2)
        assert matrix.output_ports[0].logical_shape == (rows * 2, hidden)
        assert exchange.input_ports[0].payload_bytes == exchange.output_ports[0].payload_bytes
    assert body_plan.verify_work_conservation().value.is_clean

    wrong_axis = ParameterShardingRule(
        ParameterNodeSelector("gqa.o_proj", "body"), (AxisPartition(0, "local_tp", 2),),
    )
    invalid = replace(essence, sharding=replace(sharding, rules=(wrong_axis,)))
    with pytest.raises(ModelingError, match="local_tp_partition_dimension_mismatch"):
        compile_hub_step(replace(case, runtime=replace(case.runtime, engine_feature_essence=Slot.of(invalid))), body_request)

    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    spine, _, _, physical = compile_hub_step(case, request)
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
    case = compose_hub_case("qwen3-8b", "A3", admission_mode=_PROBE, tp=1, layers=1, prompt_tokens=16, output_tokens=2)
    essence = EngineFeatureEssenceIR(
        capture=CaptureBoundaryPolicy(mode="piecewise"),
        microbatch=MicrobatchSchedulePolicy(pp_microbatches=2),
    )
    request = StepRequest("decode", admission_mode=_PROBE, context=16, scope="model")
    spine, env, graph, plan = compile_hub_step(
        case,
        request,
        feature_options=Slot.of(FeatureRequestOptions(essence=Override.of(essence))),
    )
    assert env.feature_plan.essence == essence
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
