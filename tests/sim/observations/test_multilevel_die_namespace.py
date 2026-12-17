# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resource attribution across canonical die and legacy resource names."""

import pytest
from mindie_agent.sim.cohort_accuracy import _normalize_serviced_resources, _predict
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.observations.multilevel import (
    _demand_ranks,
    _is_host_resource,
    _rank_clock_metrics_ns,
    _replica_stage_maps,
)
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("name", "is_host"),
    [
        ("die:0:host_dispatch", True),
        ("host_dispatch", True),
        ("die:1:framework_dispatch", True),
        ("die:1:framework_dispatch@0", True),
        ("die:0:host_dispatch@1", True),
        ("host@r0:s0", True),
        ("die:0:cube", False),
        ("die:0:hbm_read", False),
        ("die:0:aicpu", False),
        ("die:0:mte2_aic", False),
    ],
)
def test_host_resource_classification(name: str, is_host: bool) -> None:
    assert _is_host_resource(name) is is_host


@pytest.mark.parametrize(
    ("demand", "expected"),
    [
        ({"die:0:cube": 1.0}, {0}),
        ({"die:1:vector": 1.0}, {1}),
        ({"die:0:hbm_read": 1.0, "die:2:hbm_write": 2.0}, {0, 2}),
        ({"iteration:die:1:aicpu": 1.0, "die:3:mte2_aic": 0.0}, {1}),
        ({"die:4:mte2_aic": 1.0}, set()),
    ],
)
def test_die_demands_are_scoped_to_their_participating_ranks(
    demand: dict[str, float], expected: set[int],
) -> None:
    participating = (0, 1, 2, 3)
    stage_map, replica_map, tagged = _replica_stage_maps(demand, set(), participating)
    assert tagged
    assert stage_map == replica_map == {}
    for tagged_only in (False, True):
        assert _demand_ranks(
            demand, set(), stage_map, replica_map, tagged, set(participating),
            tagged_only=tagged_only,
        ) == expected


def test_host_dispatch_is_excluded_from_rank_attribution() -> None:
    host_resources = {"die:0:host_dispatch"}
    participating = (0, 1, 2)
    host_demand = {"die:0:host_dispatch": 1.0}
    stage_map, replica_map, tagged = _replica_stage_maps(host_demand, host_resources, participating)
    assert not tagged
    assert not _demand_ranks(host_demand, host_resources, stage_map, replica_map, tagged, set(participating))
    assert _demand_ranks(
        {**host_demand, "die:2:vector": 1.0}, host_resources, stage_map, replica_map, True,
        set(participating),
    ) == {2}


@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        ("matrix@r0:s0", {0}),
        ("memory@d1", {1}),
        ("link:pair0->1", {0, 1}),
        ("memory@r0.p0.d2", {2}),
        ("vector@die2", {2}),
        ("vector@rank2", {2}),
        ("link:die2", {2}),
        ("link:port2", {2}),
        ("vector@r1:s0:d1", {1}),
        ("vector@r2", {2}),
    ],
)
def test_legacy_rank_tags_still_resolve(resource: str, expected: set[int]) -> None:
    participating = (0, 1, 2)
    stage_map, replica_map, tagged = _replica_stage_maps(
        ("matrix@r0:s0", "matrix@r1:s0", "matrix@r2:s0", resource), set(), participating,
    )
    assert tagged
    assert _demand_ranks(
        {resource: 1.0}, set(), stage_map, replica_map, tagged, set(participating),
        tagged_only=True,
    ) == expected


def test_rank_clock_metrics_use_per_die_boundaries_and_exclude_host_dispatch() -> None:
    engine = Engine(
        tuple(Resource(name, 1.0) for name in ("die:0:cube", "die:1:vector", "die:1:host_dispatch")),
        backend=Slot.of("python"), trace_limit=8,
    )
    try:
        first = engine.submit("rank0", {"die:0:cube": 2.0})
        dispatch = engine.submit("host", {"die:1:host_dispatch": 5.0}, after=(first,))
        engine.submit("rank1", {"die:1:vector": 3.0}, after=(dispatch,))
        engine.advance()

        assert _rank_clock_metrics_ns(
            engine, 0.0, 10.0, (0, 1), start_event_name="rank0:start", end_event_name="rank1",
        ) == (3_000_000, 3_000_000)
    finally:
        engine.close()


def test_cohort_normalization_preserves_service_and_respects_physical_placement() -> None:
    stages = {(1, 2): (7,), (2, 0): (9, 4)}

    def stage_ranks(replica: int, stage: int) -> tuple[int, ...]:
        return stages[replica, stage]

    service = {
        "matrix@r1:s2": 1.0,
        "host@r1:s2": 2.0,
        "memory@d1": 3.0,
        "die:1:hbm_read": 4.0,
        "die:7:mte2_aic": 5.0,
        "matrix@r2:s0": 6.0,
        "link:pair0->1": 7.0,
        "offload_ssd@r1:s2": 8.0,
    }
    expected = {
        "die:7:cube": 1.0,
        "die:7:host_dispatch": 2.0,
        "die:1:hbm": 3.0,
        "die:1:hbm_read": 4.0,
        "die:7:mte2_aic": 5.0,
        "matrix@r2:s0": 6.0,
        "link:pair0->1": 7.0,
        "offload_ssd@r1:s2": 8.0,
    }
    normalized = _normalize_serviced_resources(service.items(), stage_ranks)
    assert normalized == expected
    assert _normalize_serviced_resources(normalized.items(), stage_ranks) == expected


def test_cohort_normalization_rejects_colliding_resource_keys() -> None:
    with pytest.raises(ValueError, match="^cohort_duplicate_serviced_resource:die:2:cube$"):
        _normalize_serviced_resources(
            (("matrix@r0:s0", 1.0), ("die:2:cube", 2.0)), lambda _replica, _stage: (2,),
        )


@pytest.mark.parametrize("kind", ["node", "subgraph"])
@pytest.mark.parametrize("replica", [0, 1])
def test_cohort_prediction_reports_normalized_resources_from_both_replay_paths(kind: str, replica: int) -> None:
    from mindie_agent.sim.frontend.driver import build_logical_graph
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import (
        ExpertOverrides,
        HardwareTarget,
        ParallelSpec,
        PrefillRequest,
        SimulationSpec,
    )

    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=ParallelSpec(dp=2, tp=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec), PrefillRequest(bs=2, prompt_len=4))
    build = build_logical_graph(step)
    case = build.deployment.as_case()
    placement = case.machine.validate_placement(case.runtime.parallel)
    ops = dict(build.nodes_by_rank)[replica]
    op = next(op for op in ops if op.op_id.endswith(".qkv"))
    identifier = f"rank:{replica}/{op.op_id}"
    target = {
        "node_id": identifier, "subgraph_id": f"rank:{replica}/subgraph", "node_ids": [identifier],
        "replica": replica, "physical_work": {"launches": 1},
    }
    prediction = _predict(case, target, kind, {identifier: op}, stage_ranks=placement.stage_ranks)
    assert prediction["per_call_ms"] > 0
    assert prediction["serviced"][f"die:{replica}:cube"] > 0
    assert f"matrix@r{replica}:s0" not in prediction["serviced"]


@pytest.mark.parametrize("kind", ["node", "subgraph"])
def test_cohort_prediction_accepts_pure_logical_op_node_and_backfills_work(kind: str) -> None:
    from dataclasses import replace

    from mindie_agent.sim.cohort_accuracy import _cohort_op_deps
    from mindie_agent.sim.frontend.driver import build_logical_graph
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import (
        ExpertOverrides,
        HardwareTarget,
        ParallelSpec,
        PrefillRequest,
        SimulationSpec,
    )

    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=ParallelSpec(dp=2, tp=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec), PrefillRequest(bs=2, prompt_len=4))
    build = build_logical_graph(step)
    case = build.deployment.as_case()
    placement = case.machine.validate_placement(case.runtime.parallel)
    rank0_nodes = build.nodes_by_rank[0][1]
    base_node = next(
        item for item in rank0_nodes
        if item.op_id.endswith(".qkv")
    )
    base_flops = (
        base_node.execution.lowering.resource_work.value.total_aic_flops
        if base_node.execution.lowering.resource_work.present else 0.0
    )
    base_impl = base_node.execution.lowering.implementation.value_or("steady_matmul") or "steady_matmul"
    rw = ResourceWorkTerms(
        aic_flops=(("bf16", max(float(base_flops), 1024.0)),),
        aiv_ops=64.0,
        mte1_bytes=128.0,
        mte2_aic_bytes=256.0,
        mte3_bytes=512.0,
        fixpipe_bytes=192.0,
        hbm_read_bytes=256.0,
        hbm_write_bytes=512.0,
        hccl_bytes=320.0,
    )
    exec_with_rw = replace(
        base_node.execution,
        lowering=replace(
            base_node.execution.lowering,
            resource_work=Slot.of(rw),
            implementation=Slot.of(base_impl),
        ),
    )
    node_with_wire = replace(
        base_node,
        control_deps=("ctrl_dep_0",),
        sharding=OpShardingContract(wire_bytes=Slot.of(384.0)),
        execution=exec_with_rw,
    )
    deps_with_wire = _cohort_op_deps(node_with_wire)
    assert "ctrl_dep_0" in deps_with_wire
    node_rw = node_with_wire.execution.lowering.resource_work.value
    assert node_rw.total_aic_flops == rw.total_aic_flops
    assert node_rw.total_aiv_ops == 64.0
    assert node_rw.total_hbm_bytes == 768.0
    assert node_rw.mte2_aic_bytes == 256.0
    assert node_rw.mte3_bytes == 512.0
    assert node_with_wire.sharding.wire_bytes.value == 384.0
    assert node_rw.mte1_bytes == 128.0
    assert node_rw.fixpipe_bytes == 192.0
    assert "ctrl_dep_0" in node_with_wire.control_deps
    assert node_with_wire.execution.lowering.implementation.value == base_impl

    local_rw = replace(rw, hccl_bytes=0.0)
    node = replace(
        base_node,
        control_deps=("ctrl_dep_0",),
        execution=replace(
            base_node.execution,
            lowering=replace(
                base_node.execution.lowering,
                resource_work=Slot.of(local_rw),
                implementation=Slot.of(base_impl),
            ),
        ),
    )
    identifier = f"rank:0/{node.op_id}"
    target: dict[str, str | int | list[str] | dict[str, int]] = {
        "node_id": identifier, "subgraph_id": "rank:0/subgraph", "node_ids": [identifier],
        "replica": 0, "physical_work": {"launches": 1},
    }
    prediction = _predict(case, target, kind, {identifier: node}, stage_ranks=placement.stage_ranks)
    per_call_ms = prediction["per_call_ms"]
    serviced = prediction["serviced"]
    assert isinstance(per_call_ms, (int, float)) and per_call_ms > 0
    assert isinstance(serviced, dict) and isinstance(serviced["die:0:cube"], (int, float))
    assert serviced["die:0:cube"] > 0
    assert "matrix@r0:s0" not in serviced
