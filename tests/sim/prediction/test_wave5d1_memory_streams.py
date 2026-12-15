# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.ops import _vector_logical
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.workload_distribution import PrefixLineage
from mindie_agent.sim.prediction.cache_path import CacheGeometry, CacheState
from mindie_agent.sim.prediction.cache_representation import load, store
from mindie_agent.sim.prediction.engine import Allocation, Engine, Resource
from mindie_agent.sim.prediction.lowering import LogicalBuilder
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.memory_accounting import (
    compute_memory_quant_ledger,
    evaluate_hbm_admissibility,
)
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
    require_machine_memory_hierarchy,
)
from mindie_agent.sim.prediction.prefix_reads import CacheAccess, plan_prefix_reads
from mindie_agent.sim.prediction.program.invocation import InvocationProgram
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
from mindie_agent.sim.prediction.projections import _representation, gdn_input_projections_logical
from mindie_agent.sim.prediction.streams import (
    StreamCoreBudget,
    StreamEvent,
    StreamLane,
    StreamPlan,
    apply_stream_owners_to_program,
    bind_stream_owners,
    lower_stream_edges,
    proportional_coupled_placement,
    stream_quota_resources,
    validate_program_owners,
)
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.prediction.transactions import QueuedStore
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import ArchId, ComputeArchIdentity, DatapathCapabilitySpec
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
from mindie_agent.sim.schema.runtime_contracts import Case
from tests.sim.hub._fixtures import compose_hub_case

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def case() -> Case:
    return compose_hub_case("qwen3-32b", "Ascend910_9362", options={
        "layers": 2, "quant": "bf16",
        "prompt_tokens": 32, "output_tokens": 8, "concurrency": 1,
    })


@pytest.fixture
def datapath() -> DatapathCapabilitySpec:
    return DatapathCapabilitySpec(
        ComputeArchIdentity(ArchId("test"), EMPTY_SLOT), 2, 4,
        ((0, (0, 1)), (1, (2, 3))), (), frozenset(), (),
    )


def test_cache_store_and_load_share_attached_residency(case: Case) -> None:
    class CacheBuilder(LogicalBuilder):
        cache_state: CacheState

    builder = CacheBuilder("cache", case.model.layer_plans[0], 0, (), case.model, "decode")
    builder.cache_state = CacheState(CacheGeometry(128, 32, 32))
    written = store(
        builder, "write", (), 1, 8, "gqa_kv",
        identity="request", write_policy="write_back", source_residency="on_chip",
    )
    read = load(builder, "read", (written,), 1, 8, "gqa_kv", identity="request")

    assert (written, read) == ("cache.write", "cache.read")
    assert builder.nodes[-1].data_deps == (written,)
    assert builder.nodes[-1].execution.lowering.resource_work.value.total_hbm_bytes == 0.0
    assert builder.cache_state.counters["hits"] == 1


def test_memory_ledger_uses_case_geometry_and_requested_cache_dtype(case: Case) -> None:
    receipt, ledger = evaluate_hbm_admissibility(case, phase="decode", seq_len=32, concurrency=1)
    assert ledger.seq_len == 40
    assert ledger.cache_dtype == "BF16"
    assert receipt.evaluated_concurrency == 1
    assert require_machine_memory_hierarchy(case.machine) is case.machine.dies[0].physical_mechanisms.memory_hierarchy

    c8 = compute_memory_quant_ledger(case, seq_len=40, concurrency=1, cache_dtype="C8")
    assert c8.cache_dtype == "C8"
    assert c8.block_size == ledger.block_size
    assert c8.weight_rows == ledger.weight_rows


def test_selector_freezes_addresses_and_proves_topk_sector_floor() -> None:
    hierarchy = MemoryHierarchySpec(256, 1.0, 32, True)
    access = AttentionAccessSpec(
        (1, 1), (1, 1), row_bytes=32, topk=1, block_size=2, sector_bytes=32,
        block_table=[[0], [1]], selection_identities=[["kv", 2, 0, "step"]] * 2,
    )
    assert access.block_table == ((0,), (1,))
    assert access.selection_identities == (("kv", 2, 0, "step"),) * 2

    separate = plan_attention_traffic(access, hierarchy, AttentionSchedule())
    shared = plan_attention_traffic(replace(access, block_table=((0,), (0,))), hierarchy, AttentionSchedule())
    assert separate.hbm_read_bytes == shared.hbm_read_bytes == 64
    assert separate.cert_hbm_read_bytes == 64
    assert shared.to_dict()["cert_hbm_read_bytes"] == 32


def test_prefix_reuse_intersects_versioned_pages_with_materialized_spans() -> None:
    lineage = PrefixLineage(("block",), 4, "model", "position", 4, generation=2)
    first = CacheAccess("a", 4, prefix_tokens=4, row_bytes=8, lineage=lineage)
    accesses = (first, replace(first, request_id="b"))
    state = {first.page_key("block"): {"materialized_intervals": ((0, 2),)}}
    kwargs = {"mode": "auto", "kernel_reuse": "paged_l2", "cache_state": state}

    partial = plan_prefix_reads(accesses, **kwargs, geometry=MemoryHierarchySpec(64, 1.0, 32, True))
    assert partial.logical_query_bytes == 80
    assert partial.unique_hbm_bytes == 64
    assert partial.read_reuse_applied
    assert plan_prefix_reads(accesses, **kwargs, geometry=Geometry(2)) == partial
    full_spill = plan_prefix_reads(accesses, **kwargs, geometry={"effective_l2_bytes": 0})
    assert full_spill.unique_hbm_bytes == partial.logical_query_bytes


def test_homogeneous_gdn_projection_preserves_packed_tensor_views(case: Case) -> None:
    builder = LogicalBuilder("gdn", case.model.layer_plans[0], 0, (), case.model, "decode")
    tensors = LogicalTensorLowering(
        builder.nodes, prefix=builder.prefix, common=builder.common,
        activation_dtype=case.model.activation_dtype,
    )
    assert _representation(builder.quant, "gdn.qkv") == _representation(builder.quant, "gdn.z")
    conv, z, (beta, alpha) = gdn_input_projections_logical(
        builder, builder.nodes, tensors, deps="input", tokens=2, hidden=16,
        conv_width=12, value_width=4, heads=2,
    )
    assert conv.producer == z.producer == "gdn.linear_qkvz"
    assert beta.producer == alpha.producer == "gdn.linear_beta_alpha"
    assert z.layout.offset == 12
    assert z.layout.strides == (16, 1)


def test_stream_edges_require_and_lower_cross_lane_events() -> None:
    producer = _vector_logical(
        op_id="producer", deps=(), requests=(), dtype="bf16", family="elementwise",
        shape=(4,), phase="decode", stage=0, layer=0,
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("producer"))),
    )
    consumer = replace(producer, op_id="consumer", data_deps=("producer",))
    lanes = (StreamLane("main"), StreamLane("aux"))
    plan = StreamPlan(0, lanes, (("consumer", "aux"),))
    with pytest.raises(ModelingError, match="stream_cross_dependency_missing_event"):
        lower_stream_edges((producer, consumer), plan)

    plan = replace(plan, events=(StreamEvent("ready", "main", "producer", "aux", ("consumer",)),))
    lowered = lower_stream_edges((consumer, producer), plan)
    assert [(node.op_id, node.stream, node.data_deps) for node in lowered] == [
        ("producer", "main", ()), ("consumer", "aux", ("producer",)),
    ]


def test_disjoint_binding_reaches_wrapped_stages_and_queued_stores(datapath: DatapathCapabilitySpec) -> None:
    lanes = (StreamLane("main", StreamCoreBudget(Slot.of(1), Slot.of(2))), StreamLane("aux"))
    owners = bind_stream_owners(StreamPlan(0, lanes), datapath)["aux"]
    assert proportional_coupled_placement(owners, datapath) == ((1,), (2, 3))

    alloc = Allocation("scratch", "ub", 32, (0, 1))
    stages = (
        Stage("acquire", {"vector": 8.0}, acquire=(alloc,)),
        Stage("release", after=("acquire",), free=(alloc,)),
    )
    wrapper = InvocationProgram(KernelProgram(stages), InvocationTiming())
    options = dict(resource_names={"vector": "vector"}, resource_units={"vector": 4})
    bound = apply_stream_owners_to_program(wrapper, owners, datapath, **options, rates={"vector": 8.0})
    assert isinstance(bound, InvocationProgram)
    assert isinstance(bound.body, KernelProgram)
    acquire, release = bound.body.stages
    assert acquire.placement["vector"] == acquire.acquire[0].units == release.free[0].units == (2, 3)
    validate_program_owners(bound, datapath, **options, owners=owners)

    queued = QueuedStore(1, 2, 8, 4, 0, 1, "vector", 8.0, "hbm", 32, 1, 0.0,
                         issue_placement=(0, 1, 2, 3))
    bound_store = apply_stream_owners_to_program(queued, owners, datapath, **options, rates={"vector": 8.0})
    assert isinstance(bound_store, QueuedStore)
    assert bound_store.issue_placement == (2, 3)
    assert bound_store.issue_rate == 4.0
    validate_program_owners(bound_store, datapath, **options, owners=owners)


def test_shared_quota_split_retains_first_service_latency(datapath: DatapathCapabilitySpec) -> None:
    lane = StreamLane("main", StreamCoreBudget(Slot.of(1), Slot.of(2), "shared_cap"))
    bound_owners = bind_stream_owners(StreamPlan(0, (lane,)), datapath)
    names, rates = {"cube": "cube", "vector": "vector"}, {"cube": 4.0, "vector": 8.0}
    quotas, quota_by_lane = stream_quota_resources(bound_owners, datapath, resource_names=names, rates=rates)
    program = KernelProgram((Stage(
        "work", {"cube": 4.0, "vector": 1.0}, latency=5.0, latency_from_first_service=True,
    ),))
    options = dict(resource_names=names, resource_units={"cube": 2, "vector": 4})
    bound = apply_stream_owners_to_program(
        program, bound_owners["main"], datapath, **options, rates=rates,
        quota_resources={name: quota_by_lane["main", name] for name in names},
    )
    validate_program_owners(bound, datapath, **options, owners=bound_owners["main"])
    engine = Engine((Resource("cube", 4.0, units=2), Resource("vector", 8.0, units=4), *quotas),
                    backend=Slot.of("python"))
    ready = engine.submit("ready", latency=2.0)
    done = bound.start(engine, "split", ready)
    engine.advance(until=(done,))
    assert done.time == pytest.approx(7.0)


def test_stream_edges_pure_ssa_logical_nodes_and_control_deps() -> None:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    producer = LogicalOpNode(
        op_id="producer", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="none", stage=0,
    )
    consumer = LogicalOpNode(
        op_id="consumer", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=("producer",), control_deps=(), quant_role="none", stage=0,
    )
    lanes = (StreamLane("main"), StreamLane("aux"))
    plan = StreamPlan(0, lanes, (("consumer", "aux"),))
    with pytest.raises(ModelingError, match="stream_cross_dependency_missing_event"):
        lower_stream_edges((producer, consumer), plan)

    plan_with_event = replace(plan, events=(StreamEvent("ready", "main", "producer", "aux", ("consumer",)),))
    lowered = lower_stream_edges((consumer, producer), plan_with_event)
    assert [(n.op_id, n.stream, n.data_deps, n.control_deps) for n in lowered] == [
        ("producer", "main", (), ()),
        ("consumer", "aux", ("producer",), ("producer",)),
    ]
