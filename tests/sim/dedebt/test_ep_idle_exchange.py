# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AllToAll EP has distinct source rows, actual receive rows and slowest-rank bounds."""

import pytest
from mindie_agent import sim
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.ir.leaf_linkage import uniform_incoming_rows


@pytest.mark.parametrize("counts", [(8,) + (0,) * 15, (7, 0, 34, 5), (0, 0)])
def test_cyclic_ep_column_sums_conserve_each_source(counts: tuple[int, ...]) -> None:
    peers = len(counts)
    expected = [[0] * peers for _ in counts]
    for source, slots in enumerate(counts):
        for choice in range(slots):
            expected[(source + choice) % peers][source] += 1
    actual = [uniform_incoming_rows(counts, rank) for rank in range(peers)]
    assert actual == [tuple(column) for column in expected]
    assert tuple(map(sum, zip(*actual, strict=True))) == counts


@pytest.mark.case_timeout(45)
def test_one_token_alltoall_has_no_phantom_expert_rows_or_scales() -> None:
    spec = sim.SimulationSpec(
        model="deepseek-v3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=sim.ParallelSpec(tp=8, dp=2, ep=16),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(moe_comm_mode="alltoall", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec)
    views = sim.resolve_step(scenario, sim.DecodeRequest(bs=1, ctx=64)).request_views
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=1, ctx=64, request_views=views))
    compiled = admit_and_compile_step(step, evaluate=True)
    ranks = dict(compiled.physical_plan.kernels_by_rank)
    assert set(ranks) == {0, 8}
    for rank, expected in ((0, 1), (8, 0)):
        exchange = [op for op in ranks[rank] if op.family == "alltoall"]
        assert len(exchange) == 2
        dispatch, combine = exchange
        route = dispatch.spec.routing.value
        assert combine.spec.routing.value == route
        assert route.source_valid_slots == (8,) + (0,) * 15
        assert route.valid_slots == 8
        assert route.local_received_tokens == expected
        assert route.max_rank_received_tokens == 1
        assert sum(route.straggler_rank_token_counts) == 1
        payload, scales = dispatch.output_ports
        assert payload.logical_shape == (expected, 7168)
        assert scales.logical_shape == (expected, 7168 // 128)
        assert payload.scales.byte_count == expected * (7168 // 128) * 4
        experts = [op for op in ranks[rank] if op.family == "grouped_gemm"]
        assert len(experts) == 2
        assert all(op.output_ports[0].logical_shape[0] == expected for op in experts)
