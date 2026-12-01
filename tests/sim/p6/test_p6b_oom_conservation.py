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
from _support.memory_cases import case, draft_case
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_quant
from mindie_agent.sim.ir import (
    AllocatorConfSemantics,
    CacheStateABI,
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    LeafExecutionProgram,
    LogicalModelGraph,
    MemoryFootprintDelta,
    ParallelTopology,
    PersistentBufferSpec,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    ResourceWorkTerms,
    RuntimeEnvSemantics,
    SpeculativeContract,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.prediction.capacity import (
    Memory,
    ScheduledLeafMemory,
    project_memory_capacity,
)
from mindie_agent.sim.prediction.capacity.ledger import transient_workspace_peak
from mindie_agent.sim.prediction.runtime.leaf_lowering import LeafCapacityError
from mindie_agent.sim.prediction.structure import parse_case

pytestmark = pytest.mark.tier0
MIB = 1024**2


def _graph_and_plan(parsed, *, phase="decode", method="none", env=None):
    hw = resolve_hardware_env("a3-8p", runtime_env=env)
    quant = resolve_checkpoint_quant(parsed.model, hw=hw)
    p = parsed.runtime.parallel
    graph = LogicalModelGraph(
        "geometry", quant, ParallelTopology(p.tp, p.dp, p.ep, p.pp, False), phase,
        "colocated", 1, 128, 0, SpeculativeContract(method, 0, 0), (),
    )
    return graph, PhysicalKernelPlan(graph.logical_graph_sha256, hw, "vllm_ascend", "", (), (), ())


def _scheduled(op_id, start, end, size, *, l0a=0):
    occurrence = (0, 0, 0, op_id)
    lineage = CaptureAndCalibrationLineage(
        occurrence, (), "matrix", "test", "", "aic", CaptureEligibility(False, "eager", "per_op"),
        TheoreticalLowerBound(0, 0, 0),
    )
    leaf = LeafExecutionProgram(
        occurrence, "matrix", "test", "dag", ResourceWorkTerms(), lineage,
        StreamOverlapContract(0, "compute_main"),
        memory_delta=MemoryFootprintDelta(workspace_peak_bytes=size, l0a_peak_bytes=l0a),
    )
    return ScheduledLeafMemory(leaf, start, end)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_resident_ledger_conserves_bytes_and_charges_active_hccl_domains(phase):
    parsed = parse_case(case(tp=2, pp=2))
    env = RuntimeEnvSemantics(parse_cann_version("26.2.rc1"), hccl_buffsize_mib=512)
    graph, plan = _graph_and_plan(parsed, phase=phase, method="ngram", env=env)
    shape = (32, 12, 128, 128)
    checkpoint_bytes = 24 * MIB
    layout = PhysicalTensorLayout("gdn", shape, shape, "ND", "fp32", checkpoint_bytes, checkpoint_bytes)
    plan = replace(plan, persistent_buffers=(
        PersistentBufferSpec("gdn", "gdn_prefill_checkpoint_workspace", 0, layout),
    ))
    ledger = Memory(parsed).resident_memory_ledger(graph, plan, {})
    summary = project_memory_capacity(ledger)
    assert len(ledger.dies) == 4
    assert [die.persistent_buffers.gdn_prefill_checkpoint_workspace_bytes for die in ledger.dies] == [
        checkpoint_bytes, 0, 0, 0,
    ]
    for die in ledger.dies:
        assert die.persistent_buffers.hccl_active_domains == ("pp", "tp")
        assert die.persistent_buffers.hccl_comm_buffer_bytes == 2048 * MIB
        assert die.persistent_buffers.ngram_history_bytes == 32 * MIB
        assert die.headroom_bytes == die.usable_hbm_budget_bytes - die.total_used_bytes
    assert summary.total_used_bytes == sum((summary.weights_bytes, summary.kv_cache_bytes,
                                           summary.recurrent_and_spec_state_bytes,
                                           summary.workspace_bytes, summary.persistent_buffers_bytes))
    assert summary.fits_hbm is False
    assert ledger.unresolved_buffer_warnings == ("aclgraph_pool_unresolved",)


def test_explicit_communication_and_capture_pool_overrides():
    raw = case(tp=2)
    raw["runtime"]["memory"] = {"communication_buffer_bytes": 0, "graph_pool_bytes": 4096}
    parsed = parse_case(raw)
    graph, plan = _graph_and_plan(parsed)
    ledger = Memory(parsed).resident_memory_ledger(graph, plan, {}, observed_graph_pool_bytes={0: 8192})
    assert ledger.unresolved_buffer_warnings == ()
    for die in ledger.dies:
        assert die.persistent_buffers.hccl_comm_buffer_bytes == 0
        assert die.persistent_buffers.aclgraph_pool_bytes == 4096
        assert die.persistent_buffers.aclgraph_pool_provenance == "explicit_override"


def test_typed_workspace_uses_half_open_lifetimes_and_checks_on_chip_capacity():
    parsed = parse_case(case())
    graph, plan = _graph_and_plan(parsed, env=RuntimeEnvSemantics(
        parse_cann_version("26.2.rc1"),
        allocator_conf=AllocatorConfSemantics(expandable_segments=False),
    ))
    intervals = (_scheduled("a", 0, 3, 64), _scheduled("b", 1, 2, 128), _scheduled("c", 2, 4, 96))
    hw = plan.hardware_env
    peak = transient_workspace_peak(hw, intervals)
    assert (peak.peak_hbm_bytes, peak.peak_source_op_ids) == (192, ("a", "b"))
    die = Memory(parsed).resident_memory_ledger(graph, plan, {}, scheduled_by_die={0: intervals}).bottleneck_die
    assert die.transient_workspace == peak
    assert die.persistent_buffers.allocator_fragmentation_bytes == 64
    with pytest.raises(LeafCapacityError, match="leaf_capacity_exceeded:overflow:l0a"):
        transient_workspace_peak(hw, (_scheduled("overflow", 0, 1, 0, l0a=hw.microarch.l0a_bytes + 1),))


def test_kvpp_charges_owned_layers_and_shared_scratch_once_per_rank():
    parsed = parse_case(case(tp=2))
    abi = CacheStateABI("bf16", None, None, "fp32", "bf16", False, "ND", "none")
    split = replace(abi, kvpp_layer_owner_rank=(0, 1), kvpp_scratch_slots_per_rank=2)
    base = Memory(parsed).resident_memory_receipt(sequence_tokens=128, batch_per_dp=1)
    placed = Memory(parsed, cache_state_abi=split).resident_memory_receipt(sequence_tokens=128, batch_per_dp=1)
    for replicated, resident in zip(base.dies, placed.dies, strict=True):
        assert resident.kv_cache_allocated_bytes == 3 * replicated.kv_cache_allocated_bytes // 2
        assert resident.kv_cache_valid_bytes == replicated.kv_cache_valid_bytes // 2


def test_synchronous_lookahead_reserves_a_page_without_increasing_valid_tokens():
    memory = Memory(draft_case())
    args = {"phase": "decode", "batch_per_dp": 1, "query_tokens": 3}
    below = memory.resident_memory_receipt(sequence_tokens=126, **args).dies[0]
    above = memory.resident_memory_receipt(sequence_tokens=127, **args).dies[0]
    assert above.kv_cache_allocated_bytes == 2 * below.kv_cache_allocated_bytes
    assert above.kv_cache_valid_bytes * 126 == below.kv_cache_valid_bytes * 127
