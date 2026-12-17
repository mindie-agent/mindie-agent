# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Subgraph plan, measurement, and observation contracts."""

from __future__ import annotations

import json
import sys
from datetime import timedelta

import pytest
from mindie_agent.profiler.abi.native_abi_model import NativeCallPlan
from mindie_agent.profiler.bench import (
    campaign_runner,
    operators,
    planner,
    subgraph_runtime,
    timing,
)
from mindie_agent.profiler.bench.campaign_store import seal_payload
from mindie_agent.profiler.bench.observations import ObservationJournal, _emit_case_observations
from mindie_agent.profiler.sim_export.sim_native_bridge import (
    _canonical_result,
    _request_abi_lowered,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_operator_executor,
    require_live_npu,
    seal_raw_bench_plan,
)


@pytest.fixture
def cpu_torch(monkeypatch, tmp_path_factory):
    monkeypatch.setenv(
        "TORCHINDUCTOR_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "torchinductor")
    )
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    return pytest.importorskip("torch")


@pytest.fixture
def live(monkeypatch, tmp_path_factory):
    monkeypatch.setenv(
        "TORCHINDUCTOR_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "torchinductor")
    )
    from tests.profiler.live_npu_bench_support import visible_live_phy_ids

    torch, ctx, executor = live_operator_executor(
        allocate=False, allowed_phy_ids=(visible_live_phy_ids()[0],),
    )
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=1, trials=1, repeats=2)
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    try:
        yield torch, ctx, executor, protocol, runtime
    finally:
        executor.reset()
        runtime.close()
        timing.close_context(ctx)


def _group_worker(rank, root, world, parallel, cases):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=8),
    )
    runtime = subgraph_runtime.TorchJointRuntime(
        None, rank=rank, world_size=world, parallel=parallel, cases=cases
    )
    runtime.dist = dist
    runtime.initialized = True
    try:
        runtime._create_groups()
        groups = {
            name: dist.get_process_group_ranks(group) for name, group in runtime.groups.items()
        }
        handles = {name: int(group.group_name) for name, group in runtime.groups.items()}
        (root / f"rank-{rank}.json").write_text(json.dumps((groups, handles)))
    finally:
        runtime.close()
    assert not dist.is_initialized()


def _create_cpu_groups(torch, root, *, world=8, parallel=None, cases=()):
    torch.multiprocessing.start_processes(
        _group_worker,
        args=(root, world, parallel, cases),
        nprocs=world,
        start_method="fork",
        join=True,
    )
    return [json.loads((root / f"rank-{rank}.json").read_text()) for rank in range(world)]


def _compute(node_id):
    return dict(
        _node(node_id, op="rms_norm", builder="rms_norm"), shape={"tokens": 4, "width": 128}
    )


def _compile(case, world):
    return planner.compile_wire_case(
        {**case, "canonical_key": {}}, world, stage="s1_joint", caps=planner.BackendCapabilities()
    )


def _node(node_id, *, kind="operator", op="add", builder="empty_event_pair"):
    return {
        "schema": campaign_runner.SUBGRAPH_NODE_SCHEMA,
        "node_id": node_id,
        "kind": kind,
        "op": op,
        "builder": builder,
        "dtype": "bf16",
        "binding": {"builder": builder},
    }


def _case(
    case_id="case-1", *, nodes=None, edges=None, boundary=None, archetype=None, stage_nodes=True
):
    nodes = nodes or [_node("a"), _node("b")]
    edges = edges if edges is not None else [{"from": "a", "to": "b", "kind": "stream"}]
    return {
        "case_id": case_id,
        "kind": "subgraph",
        "phase": "decode",
        "nodes": nodes,
        "edges": edges,
        "archetype": archetype,
        "timed_boundary": boundary or {},
        "split": "heldout",
        "parallel": {"tp": 8, "ep": 8, "sp": False, "mc2": True},
    }


def _plan(cases=None, *, stage="s0_local", modes=("eager", "aclgraph")):
    return {
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "plan_id": "plan-1",
        "stage": stage,
        "rank": 0,
        "world_size": 8,
        "execution_modes": list(modes),
        "cases": cases or [_case()],
    }


def test_validate_plan_accepts_a_minimal_plan():
    plan = campaign_runner.validate_subgraph_plan(_plan())
    assert plan["stage"] == "s0_local"
    assert plan["cases"][0]["case_id"] == "case-1"


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"schema": "other"}, "bench_subgraph_plan_schema"),
        ({"stage": "s2"}, "bench_subgraph_stage_invalid"),
        ({"rank": 4096}, "bench_subgraph_rank_invalid"),
        ({"world_size": 0}, "bench_subgraph_world_invalid"),
        ({"execution_modes": ["lazy"]}, "bench_subgraph_execution_mode_invalid"),
        ({"cases": []}, "bench_subgraph_cases_missing"),
    ],
)
def test_validate_plan_rejects_bad_headers(mutation, match):
    plan = _plan()
    plan.update(mutation)
    with pytest.raises(ProfilerUsageError, match=match):
        campaign_runner.validate_subgraph_plan(plan)


def test_validate_plan_rejects_bad_nodes_and_edges():
    node_case = _case(nodes=[_node("a", kind="kernel")])
    with pytest.raises(ProfilerUsageError, match="node_kind_invalid"):
        campaign_runner.validate_subgraph_plan(_plan([node_case]))
    edge_case = _case(edges=[{"from": "a", "to": "b", "kind": "dma"}])
    with pytest.raises(ProfilerUsageError, match="edge_kind_invalid"):
        campaign_runner.validate_subgraph_plan(_plan([edge_case]))
    unknown = _case(edges=[{"from": "a", "to": "zzz", "kind": "data"}])
    with pytest.raises(ProfilerUsageError, match="edge_unknown_node"):
        subgraph_runtime.topological_order(unknown)


def test_topological_order_and_cycle_detection():
    case = _case(
        nodes=[_node("c"), _node("a"), _node("b")],
        edges=[{"from": "a", "to": "b"}, {"from": "b", "to": "c"}],
    )
    assert [node["node_id"] for node in subgraph_runtime.topological_order(case)] == ["a", "b", "c"]
    cyclic = _case(
        nodes=[_node("a"), _node("b")], edges=[{"from": "a", "to": "b"}, {"from": "b", "to": "a"}]
    )
    with pytest.raises(ProfilerUsageError, match="cycle"):
        subgraph_runtime.topological_order(cyclic)


def test_leading_and_trailing_collectives_are_cut_around_the_window():
    case = _case(
        nodes=[
            _node("head", kind="collective", op="all_reduce"),
            _node("t1"),
            _node("t2"),
            _node("tail", kind="collective", op="all_reduce"),
        ],
        edges=[
            {"from": "head", "to": "t1"},
            {"from": "t1", "to": "t2"},
            {"from": "t2", "to": "tail"},
        ],
    )
    ordered = subgraph_runtime.topological_order(case)
    cut = subgraph_runtime.plan_timed_cut(case, ordered)
    assert [node["node_id"] for node in cut["pre"]] == ["head"]
    assert [node["node_id"] for node in cut["timed"]] == ["t1", "t2"]
    assert [node["node_id"] for node in cut["post"]] == ["tail"]
    pre, timed = subgraph_runtime.split_timed(case, ordered)
    assert [node["node_id"] for node in pre] == ["head"]
    assert [node["node_id"] for node in timed] == ["t1", "t2"]


def test_a_collective_between_timed_producers_is_refused():
    case = _case(
        nodes=[_node("x"), _node("comm", kind="collective", op="all_reduce"), _node("y")],
        edges=[{"from": "x", "to": "comm"}, {"from": "comm", "to": "y"}],
    )
    with pytest.raises(ProfilerUsageError, match="bench_collective_splits_local_chain"):
        subgraph_runtime.plan_timed_cut(case, subgraph_runtime.topological_order(case))


def test_a_collective_inside_the_declared_window_is_refused():
    case = _case(
        nodes=[_node("comm", kind="collective", op="all_reduce"), _node("t1")],
        edges=[{"from": "comm", "to": "t1"}],
        boundary={"include": ["comm"]},
    )
    with pytest.raises(ProfilerUsageError, match="collective_inside_timed_window"):
        subgraph_runtime.split_timed(case, subgraph_runtime.topological_order(case))


def test_a_window_with_only_collectives_is_refused():
    case = _case(nodes=[_node("comm", kind="collective", op="all_reduce")], edges=[])
    with pytest.raises(ProfilerUsageError, match="timed_window_empty"):
        subgraph_runtime.split_timed(case, subgraph_runtime.topological_order(case))


def test_dispatch_uses_the_declared_builder_and_never_the_archetype():
    node = _node("n1", op="npu_fusion_attention", builder="empty_event_pair")
    assert operators.resolve_builder(node) == "empty_event_pair"
    label_only = dict(node, case_id="dense_gqa_archetype", archetype="1 · Dense GQA")
    assert operators.resolve_builder(label_only) == "empty_event_pair"
    with pytest.raises(ProfilerUsageError, match="bench_builder_unknown"):
        operators.resolve_builder(_node("n2", builder="not_a_builder"))


@pytest.mark.live_npu
def test_execute_local_case_times_only_the_local_chain(live):
    torch, ctx, executor, protocol, _ = live
    comm = dict(
        _node("comm", kind="collective", op="all_reduce"), shape={"tokens": 4, "width": 128}
    )
    case = _case(nodes=[comm, _compute("t1")], edges=[{"from": "comm", "to": "t1"}])
    record = subgraph_runtime.execute_local_case(
        executor, case, protocol, execution_modes=["eager"]
    )
    assert record["status"] == "ok"
    assert record["cut_nodes"] == ["comm"]
    assert record["timed_nodes"] == ["t1"]
    assert set(executor.built) == {("t1", False)}
    assert executor.outputs["comm"].shape == (4, 128)
    assert record["single_rank_boundary_tensors"] is True
    assert record["timing"]["case_id"] == "case-1"
    assert record["startup_ms"] == 0.0
    assert record["split"] == "heldout"
    assert executor.outputs["t1"][0].device == torch.device(f"npu:{ctx['device']['ordinal']}")


@pytest.mark.live_npu
def test_execute_joint_case_compares_eager_and_captured_outputs(live):
    torch, _, executor, protocol, runtime = live
    case = _case(nodes=[_compute("a"), _compute("t1")], edges=[{"from": "a", "to": "t1"}])
    record = subgraph_runtime.execute_joint_case(executor, case, protocol, runtime)
    assert record["outputs_agree"] is True
    assert record["qualified"] is True
    assert record["environment_mode"] == "separate_contexts"
    assert runtime._graph_captures == 1
    assert record["aclgraph"] is not None
    assert record["aclgraph"]["modes"]
    assert record["eager"]["qualified"] is False
    assert record["aclgraph"]["minimum_ms"] == record["minimum_ms"]
    value = torch.ones(4, device="npu")

    def changed_value():
        return [value + 1, value + (3 if torch.npu.is_current_stream_capturing() else 2)]

    def truncated_result():
        first = value + 1
        if torch.npu.is_current_stream_capturing():
            return [first]
        return [first, value + 2]

    for launch in (changed_value, truncated_result):
        graph, receipt, agreement, qualified = subgraph_runtime._capture_and_time_graph(
            executor,
            runtime,
            protocol,
            case,
            case["nodes"],
            launch,
            {},
        )
        assert receipt["status"] == "captured"
        assert graph["minimum_ms"] > 0
        assert agreement is False
        assert qualified is False


@pytest.mark.live_npu
def test_torch_joint_runtime_captures_and_replays_a_graph():
    torch, _ = require_live_npu()
    runtime = subgraph_runtime.TorchJointRuntime(torch)
    source = torch.ones(16, device="npu")
    captured, receipt = runtime.capture(lambda: source * 2, "case")
    assert receipt["status"] == "captured"
    try:
        source.fill_(3)
        result = runtime.replay(captured)
        runtime.synchronize()
        assert torch.equal(result, torch.full_like(source, 6))
        assert runtime._graph_captures == 1
        del result
    finally:
        runtime.release_graph(captured)


@pytest.mark.live_npu
def test_run_plan_dispatches_by_stage_and_keeps_failures_explicit(live):
    _, _, executor, protocol, runtime = live
    case = _case(nodes=[_compute("a")], edges=[])
    opts = {"executor": executor, "protocol": protocol, "runtime": runtime}
    stage0 = campaign_runner.run_subgraph_plan(_plan([case], modes=("eager",)), **opts)
    assert stage0["status"] == "ok"
    assert stage0["records"][0]["status"] == "ok"
    stage1 = campaign_runner.run_subgraph_plan(_plan([case], stage="s1_joint"), **opts)
    assert stage1["status"] == "ok"
    assert stage1["records"][0]["qualified"] is True
    broken_node = {
        **_node("n", builder="not_a_builder"),
        "shape": {"tokens": 1, "heads": 8, "head_dim": 128, "seq_len": 4096, "top_k": 2049},
    }
    result = campaign_runner.run_subgraph_plan(
        _plan([_case(nodes=[broken_node], edges=[])]), **opts
    )
    assert result["status"] == "partial"
    assert result["records"][0]["status"] == "unsupported_binding"
    assert "actual_shape" not in result["records"][0]


def test_load_plan_reads_and_validates_a_file(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(seal_payload(_plan(), "plan_sha256")))
    assert campaign_runner.load_subgraph_plan(path)["plan_id"] == "plan-1"
    path.write_text("{}")
    with pytest.raises(ProfilerUsageError, match="bench_plan_schema_invalid"):
        campaign_runner.load_subgraph_plan(path)
    path.write_text("[1, 2]")
    with pytest.raises(ProfilerUsageError, match="expected an object"):
        campaign_runner.load_subgraph_plan(path)


def test_cli_dry_run_summarizes_the_plan_without_torch(tmp_path, capsys):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(seal_payload(_plan(), "plan_sha256")))
    assert campaign_runner.main_subgraph(["--plan", str(path), "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["case_count"] == 1
    assert payload["cases"][0]["nodes"] == ["a", "b"]
    assert payload["cases"][0]["split"] == "heldout"


def test_cli_dry_run_writes_an_atomic_out_file(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(seal_payload(_plan(), "plan_sha256")))
    out = tmp_path / "json"
    assert campaign_runner.main_subgraph(["--plan", str(path), "--dry-run", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "dry_run"
    assert not list(tmp_path.glob("*.tmp"))


def test_collective_builders_use_the_declared_group_and_splits():
    from mindie_agent.profiler.bench.operators_moe_comm import _group_for

    case = _case(
        nodes=[
            dict(
                _node("comm", kind="collective", op="all_to_all_v", builder="all_to_all_v"),
                group="tp",
                group_ranks=[1, 3],
                shape={"bytes": 4096, "group_size": 2},
                send_counts=[600, 424],
                recv_counts=[512, 512],
            )
        ],
        edges=[],
    )
    node = case["nodes"][0]
    plan = _compile(case, 4)
    leaf = planner.timed_leaf_for_rank(plan, 1)
    assert leaf.member_ranks == (1, 3)
    assert planner.node_group_for_rank(plan, "comm", 3) == leaf.group_id
    handle = next(group for group in plan.create_order if group.id == leaf.group_id)
    assert _group_for(node, {"groups": {"tp@1,3": handle}}) is handle
    assert sum(node["send_counts"]) == sum(node["recv_counts"]) == 1024
    with pytest.raises(ProfilerUsageError, match="bench_collective_unsupported"):
        operators._bind_collective(None, {"op": "barrier"}, {}, "barrier")


@pytest.mark.skipif(sys.platform != "linux", reason="Uses Gloo worker processes started with fork")
def test_joint_runtime_creates_axis_groups_in_declared_order(cpu_torch, tmp_path):
    sizes = subgraph_runtime._axis_group_sizes({"tp": 4, "ep": 2, "sp": False, "mc2": True})
    assert sorted(sizes.items()) == [("ep", 2), ("mc2", 4), ("tp", 4)]
    chunks = {
        name: subgraph_runtime._partition_chunks(8, size) for name, size in sorted(sizes.items())
    }
    assert chunks["ep"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert chunks["mc2"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert chunks["tp"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert [name for name, groups in chunks.items() if 0 in groups[0]] == ["ep", "mc2", "tp"]
    assert sum(map(len, chunks.values())) == 8
    assert subgraph_runtime._axis_group_sizes({"tp": 1}) == {}
    assert subgraph_runtime._partition_chunks(1, 1) == [[0]]
    assert subgraph_runtime.TorchJointRuntime(None).initialized is False
    launched = _create_cpu_groups(cpu_torch, tmp_path, parallel={"tp": 4, "ep": 2, "mc2": True})
    for rank, (groups, handles) in enumerate(launched):
        assert sorted(groups) == ["ep", "ep:2", "mc2", "mc2:4", "tp", "tp:4"]
        for axis in ("ep", "mc2", "tp"):
            assert groups[axis] == next(group for group in chunks[axis] if rank in group)
        assert handles["ep"] < handles["mc2"] < handles["tp"]


def test_eight_rank_tp4_binds_the_contiguous_chunk_for_this_rank():
    node = dict(
        _node("comm", kind="collective", op="all_reduce", builder="all_reduce"),
        group="tp",
        shape={"bytes": 4096, "group_size": 4},
    )
    case = dict(_case(nodes=[node], edges=[]), parallel={"tp": 4})
    plan = _compile(case, 8)
    assert [group.ordered_ranks for group in plan.create_order] == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert planner.timed_leaf_for_rank(plan, 5).member_ranks == (4, 5, 6, 7)


def test_subgroup_failure_destroys_the_process_group(cpu_torch, monkeypatch):
    torch = cpu_torch
    dist = torch.distributed
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    runtime = subgraph_runtime.TorchJointRuntime(torch, rank=8, world_size=8, parallel={"tp": 4})
    # The invalid world rank cannot create a communicator.
    with pytest.raises(ValueError, match="MASTER_ADDR|MASTER_PORT|rank"):
        runtime.init_process_group()
    assert dist.is_initialized() is False
    assert runtime.initialized is False


def test_case_declared_collective_groups_are_partitioned():
    case = {
        "case_id": "joint",
        "parallel": {"tp": 8},
        "nodes": [
            {"kind": "collective", "group": "dp", "group_size": 2},
            {"kind": "collective", "route": "intra_package_die"},
            {"kind": "collective", "route": "intra_node_hccs"},
        ],
    }
    sizes = subgraph_runtime._case_group_sizes([case], 8)
    groups = {name: subgraph_runtime._partition_chunks(8, size) for name, size in sizes}
    assert groups["tp"] == [list(range(8))]
    assert groups["dp"][0] == [0, 1]
    assert groups["intra_package_die"][0] == [0, 1]
    assert groups["intra_node_hccs"][0] == [0, 1, 2, 3]
    assert groups["intra_node_hccs"][1] == [4, 5, 6, 7]


@pytest.mark.skipif(sys.platform != "linux", reason="Uses Gloo worker processes started with fork")
def test_explicit_group_ranks_are_created_on_every_rank(cpu_torch, tmp_path):
    case = {"case_id": "joint", "group_ranks": [6, 2, 4], "nodes": [_node("a")]}
    assert subgraph_runtime._explicit_group_specs([case]) == [("joint", (2, 4, 6), False)]
    plan = _compile(case, 8)
    assert plan.case_ranks == (6, 2, 4)
    assert planner.timed_leaf_for_rank(plan, 4).member_ranks == (6, 2, 4)
    assert planner.timed_leaf_for_rank(plan, 0) is None
    launched = _create_cpu_groups(cpu_torch, tmp_path, cases=[case])
    assert [rank for rank, (groups, _) in enumerate(launched) if "joint" in groups] == [2, 4, 6]
    assert launched[4][0]["joint"] == [2, 4, 6]


def test_cli_rejects_a_plan_rank_that_disagrees_with_torchrun(tmp_path, capsys, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(seal_payload(_plan(), "plan_sha256")))
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert campaign_runner.main_subgraph(["--plan", str(path), "--dry-run"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "rank_mismatch"
    assert payload["plan"] == [0, 8]
    assert payload["environment"] == [1, 8]
    monkeypatch.setenv("RANK", "0")
    assert campaign_runner.main_subgraph(["--plan", str(path), "--dry-run"]) == 0


def test_plan_limit_is_128_mib():
    assert campaign_runner.MAX_PLAN_BYTES == 128 * 1024 * 1024


def test_rank_neutral_plans_are_accepted_and_stage_override_runs_first(
    tmp_path, capsys, monkeypatch
):
    path = tmp_path / "plan.json"
    plan = _plan(stage="s1_joint")
    plan["rank"] = None
    path.write_text(json.dumps(seal_payload(plan, "plan_sha256")))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.delenv("RANK", raising=False)
    assert campaign_runner.main_subgraph(["--plan", str(path), "--dry-run"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "rank_mismatch"
    assert (
        campaign_runner.main_subgraph(["--plan", str(path), "--dry-run", "--stage", "s0_local"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["stage"] == "s0_local"


def test_s0_local_skips_joint_and_fabric_cases():
    fabric = dict(_case("fabric-case"), kind="fabric")
    joint = dict(_case("joint-case"), stage="s1_joint")
    result = campaign_runner.run_subgraph_plan(_plan([joint, fabric]))
    assert {record["case_id"]: record["status"] for record in result["records"]} == {
        "joint-case": "skipped_stage",
        "fabric-case": "skipped_stage",
    }
    assert result["status"] == "ok"


def test_joint_cases_keep_collectives_inside_the_timed_graph():
    comm = dict(
        _node("comm", kind="collective", op="all_reduce", builder="all_reduce"),
        group="tp",
        group_ranks=[0, 1],
        shape={"bytes": 4096, "group_size": 2},
    )
    case = _case(
        nodes=[_node("a"), comm, _node("t1")],
        edges=[{"from": "a", "to": "comm"}, {"from": "comm", "to": "t1"}],
    )
    pre, timed, post = subgraph_runtime._joint_split(case, subgraph_runtime.topological_order(case))
    assert [node["node_id"] for node in timed] == ["a", "comm", "t1"]
    assert pre == []
    assert post == []
    plan = _compile(case, 2)
    assert plan.case_ranks == (0, 1)
    assert planner.node_group_for_rank(plan, "comm", 0) == planner.node_group_for_rank(
        plan, "comm", 1
    )


def test_aclgraph_unqualified_status_when_capture_is_unavailable():
    runtime = subgraph_runtime.TorchJointRuntime(None)
    captured, receipt = runtime.capture(
        lambda: pytest.fail("capture requires an NPU graph"), "case-1"
    )
    assert captured is None
    assert runtime.graph_available is False
    assert receipt == {"status": "unsupported_binding", "reason": "torch.npu.NPUGraph unavailable"}


def _plan_identities():
    return {
        "primitive_key": {
            "hardware": {"sku": "Ascend910B4", "architecture": "A2"},
            "implementation": "empty_event_pair",
            "kernel": "empty_event_pair",
            "dtype": "bf16",
            "shape": {"m": 1},
            "scope": "device_kernel",
        },
        "accuracy_identity": {
            "level": "operator",
            "boundary": "device_kernel",
            "hardware": "Ascend910B4",
            "implementation": "empty_event_pair",
            "phase": "decode",
            "shape": {"m": 1},
            "dtype": "bf16",
            "layout": "contiguous",
            "execution": {"mode": "eager", "stage": "s0_local"},
        },
        "service": {
            "resource": "hbm",
            "work_unit": "bytes",
            "work": 4096,
            "active_units": 1,
            "boundary": "device_kernel",
            "identity": {"hardware": {"key": "Ascend910B4"}, "kernel": "empty_event_pair"},
        },
    }


def test_subgraph_observations_use_plan_identities_for_key_and_service(tmp_path):
    journal = ObservationJournal(tmp_path / "subgraph.jsonl")
    case = _case()
    case["identities"] = _plan_identities()
    record = {
        "status": "ok",
        "validated": True,
        "qualified": True,
        "timed_nodes": ["a", "b"],
        "timing": {
            "modes": {"aclgraph": {"trials": [{"trial": 0, "repeats_us": [1000.0, 2000.0]}]}}
        },
    }
    _emit_case_observations(journal, _plan(), case, record, "run-1", "s0_local")
    rows = [json.loads(line) for line in (tmp_path / "subgraph.jsonl").read_text().splitlines()]
    identities = case["identities"]
    assert rows[0]["key"] == identities["primitive_key"]
    assert rows[0]["service_identity"] == identities["service"]["identity"]
    assert rows[0]["identity"] == {
        **identities["accuracy_identity"],
        "execution": {"mode": "aclgraph", "stage": "s0_local"},
    }
    assert rows[0]["work"] == 4096 and rows[0]["resource"] == "hbm"
    assert rows[0]["active_units"] == 1


@pytest.mark.live_npu
def test_run_plan_coerces_observations_path_or_journal(tmp_path, live):
    _, _, executor, protocol, _ = live
    plan = _plan([_case(nodes=[_compute("a")], edges=[])], modes=("eager",))
    path = tmp_path / "observations.jsonl"
    result = campaign_runner.run_subgraph_plan(
        plan, protocol=protocol, executor=executor, observations=path
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert result["status"] == "ok"
    assert {row["record_type"] for row in rows} == {"observation", "case_complete"}
    journal = ObservationJournal(tmp_path / "journal.jsonl")
    campaign_runner.run_subgraph_plan(
        plan, protocol=protocol, executor=executor, observations=journal
    )
    assert journal.path.exists()


def test_subgraph_observations_emit_repeat_rows_and_case_complete(tmp_path):
    journal = ObservationJournal(tmp_path / "subgraph.jsonl")
    case = _case()
    record = {
        "status": "ok",
        "validated": True,
        "qualified": True,
        "timed_nodes": ["a", "b"],
        "timing": {"modes": {"eager": {"trials": [{"trial": 0, "repeats_us": [1000.0, 2000.0]}]}}},
    }
    _emit_case_observations(journal, _plan(), case, record, "run-1", "s0_local")
    rows = [json.loads(line) for line in (tmp_path / "subgraph.jsonl").read_text().splitlines()]
    assert [row["record_type"] for row in rows] == ["observation", "observation", "case_complete"]
    assert rows[0]["duration_ms"] == pytest.approx(1.0)
    assert rows[0]["source"].startswith("capture://bench-subgraph/")
    assert rows[0]["identity"]["execution"] == {"mode": "eager", "stage": "s0_local"}
    assert set(rows[0]["key"]) == {
        "hardware",
        "implementation",
        "kernel",
        "dtype",
        "shape",
        "scope",
    }


@pytest.mark.live_npu
def test_operator_executor_reads_live_upstream_without_rebuild(live):
    torch, _, executor, _, _ = live
    node = _compute("consumer")
    first = torch.ones((4, 128), dtype=torch.bfloat16, device="npu")
    second = first.clone()
    second[:, ::2] = 2
    out1 = executor.launch(node, [first])[0]
    enqueue = executor.built["consumer", False]
    out2 = executor.launch(node, [second])[0]
    out3 = executor.launch(node, [second])[0]
    assert not torch.equal(out1, out2)
    assert torch.equal(out2, out3)
    assert executor.built["consumer", False] is enqueue
    assert list(executor.built) == [("consumer", False)]


def test_boundary_nodes_pass_upstream_through_without_a_builder():
    executor = subgraph_runtime.OperatorExecutor(None, {})
    upstream = {"source": "boundary producer"}
    node = {"node_id": "edge", "kind": "boundary", "builder": "graph_boundary"}
    assert executor.launch(node, [upstream]) is upstream
    assert executor.outputs["edge"] is upstream
    assert subgraph_runtime._cold_ring_capable(node) is False
    assert executor.built == {}


def test_same_outputs_compares_tuples_and_never_agrees_on_all_none(cpu_torch):
    torch = cpu_torch
    a, b, c = (torch.tensor(v) for v in (1.0, 2.0, 3.0))
    assert subgraph_runtime._same_outputs((a, b), (a, b), torch) is True
    assert subgraph_runtime._same_outputs([a, b], [a, c], torch) is False
    assert subgraph_runtime._same_outputs((a, (b, c)), (a, (b, c)), torch) is True
    assert subgraph_runtime._same_outputs((a, b), (a, b, c), torch) is False
    assert subgraph_runtime._same_outputs(None, None, torch) is None
    assert subgraph_runtime._same_outputs([None], [None], torch) is None
    assert subgraph_runtime._same_outputs(None, a, torch) is False


def test_request_abi_lowered_rejects_a_slot_count_mismatch():
    slot = {"present": True, "shape": [2, 3], "dtype": "bf16"}
    request_abi = {
        "status": "complete",
        "digest": "declared",
        "verified": True,
        "inputs": [slot],
        "outputs": [slot],
    }
    plan = NativeCallPlan(
        operator="aclnnRelu",
        family="activation",
        pipe="vector",
        api={},
        version={},
        tensors={"input": {**slot, "role": "input"}, "output": {**slot, "role": "output"}},
        attrs={},
        conditions={},
        ops=(),
        work={},
    )
    result = _canonical_result(plan, None, duration=None, execute=False)
    assert _request_abi_lowered(result, request_abi) is True
    del result.invocation["tensors"]["output"]
    assert _request_abi_lowered(result, request_abi) is False


def test_joint_split_posts_downstream_excluded_nodes():
    case = _case(
        nodes=[
            _node("head", kind="collective", op="all_reduce"),
            _node("t1"),
            _node("tail", kind="collective", op="all_reduce"),
            _node("after"),
        ],
        edges=[
            {"from": "head", "to": "t1", "kind": "data"},
            {"from": "t1", "to": "tail", "kind": "data"},
            {"from": "tail", "to": "after", "kind": "data"},
        ],
        boundary={"include": ["t1"]},
    )
    pre, timed, post = subgraph_runtime._joint_split(case, subgraph_runtime.topological_order(case))
    assert [node["node_id"] for node in pre] == ["head"]
    assert [node["node_id"] for node in timed] == ["t1"]
    assert [node["node_id"] for node in post] == ["tail", "after"]


@pytest.mark.live_npu
def test_execute_joint_case_launches_post_nodes_only_after_timing(live):
    _, _, executor, protocol, runtime = live
    case = _case(
        nodes=[_compute("head"), _compute("t1"), _compute("tail"), _compute("after")],
        edges=[
            {"from": "head", "to": "t1", "kind": "data"},
            {"from": "t1", "to": "tail", "kind": "data"},
            {"from": "tail", "to": "after", "kind": "data"},
        ],
        boundary={"include": ["t1"]},
    )
    record = subgraph_runtime.execute_joint_case(
        executor, case, protocol, runtime, execution_modes=["eager"]
    )
    assert list(executor.outputs) == ["head", "t1", "tail", "after"]
    assert list(executor.outputs)[-2:] == ["tail", "after"]
    assert record["pre_nodes"] == ["head"]
    assert record["post_nodes"] == ["tail", "after"]
    assert record["cut_nodes"] == ["head", "tail", "after"]
    assert record["timed_nodes"] == ["t1"]


def test_run_plan_records_a_generic_runtime_failure():
    case = _case(nodes=[_node("a")], edges=[])
    case["timed_boundary"] = {"include": ["a"]}
    result = campaign_runner.run_subgraph_plan(_plan([case]))
    assert result["status"] == "partial"
    assert result["records"][0]["status"] == "failed"
    assert "NoneType" in result["records"][0]["reason"]


def test_s1_cases_outside_the_participant_set_are_skipped():
    case = dict(_case("participant"), group_ranks=[2, 3])
    executor = subgraph_runtime.OperatorExecutor(None, {"rank": 0})
    result = campaign_runner.run_subgraph_plan(_plan([case], stage="s1_joint"), executor=executor)
    assert result["status"] == "ok"
    assert result["records"][0]["status"] == "skipped_non_participant"


def _qualified_timing():
    return {
        "timer_source": "torch.npu.Event(enable_timing=True)",
        "modes": {"eager": {"qualified": True, "trials": [{"trial": 0, "repeats_us": [1000.0]}]}},
    }


def test_s1_observations_emit_eager_and_aclgraph_arms(tmp_path):
    journal = ObservationJournal(tmp_path / "subgraph.jsonl")
    case = _case()
    case["identities"] = _plan_identities()
    record = {
        "status": "ok",
        "validated": True,
        "qualified": True,
        "outputs_agree": True,
        "timed_nodes": ["a", "b"],
        "eager": _qualified_timing(),
        "aclgraph": _qualified_timing(),
    }
    _emit_case_observations(journal, _plan(), case, record, "run-1", "s1_joint", rank=3)
    rows = [json.loads(line) for line in (tmp_path / "subgraph.jsonl").read_text().splitlines()]
    observations = [row for row in rows if row["record_type"] == "observation"]
    assert len(observations) == 2
    assert {
        (row["identity"]["execution"]["graph"], row["identity"]["execution"]["mode"])
        for row in observations
    } == {("eager", "eager"), ("aclgraph", "eager")}
    assert all(row["identity"]["execution"]["stage"] == "s1_joint" for row in observations)
    assert all(row["rank"] == 3 for row in observations)
    assert all(row["qualified"] is True for row in observations)
    assert observations[0]["run_id"] != observations[1]["run_id"]
    assert observations[0]["sample_id"] != observations[1]["sample_id"]


def test_observation_boundary_always_matches_identity_boundary(tmp_path):
    journal = ObservationJournal(tmp_path / "subgraph.jsonl")
    case = _case()
    case["identities"] = _plan_identities()
    case["boundary"] = "resource_phase"
    record = {"status": "ok", "validated": True, "qualified": True, "timing": _qualified_timing()}
    _emit_case_observations(journal, _plan(), case, record, "run-1", "s0_local")
    rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert rows[0]["boundary"] == "device_kernel"
    assert rows[0]["boundary"] == rows[0]["identity"]["boundary"]

    plain = _case("plain")
    plain["timing"] = {"boundary": "resource_phase"}
    _emit_case_observations(journal, _plan(), plain, record, "run-2", "s0_local")
    rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert rows[-2]["boundary"] == "resource_phase"
    assert rows[-2]["boundary"] == rows[-2]["identity"]["boundary"]


def _bench_packets():
    return pytest.importorskip("mindie_agent.sim.observations.bench_packets")


@pytest.mark.live_npu
def test_two_reruns_of_a_subgraph_plan_pass_without_packet_conflict(tmp_path, live):
    _, _, executor, protocol, _ = live
    bench_packets = _bench_packets()
    path = tmp_path / "observations.jsonl"
    case = dict(_case(nodes=[_compute("a")], edges=[]), split="train")
    plan = seal_raw_bench_plan(_plan([case], modes=("eager",)))
    results = [
        campaign_runner.run_subgraph_plan(
            plan, protocol=protocol, executor=executor, observations=path
        )
        for _ in range(2)
    ]
    assert results[0]["run_id"] != results[1]["run_id"]
    bundle = bench_packets.build_packets(bench_packets.iter_receipts([path]))
    assert bundle["manifest"]["observations"] == 2 * protocol.repeats
    assert bundle["manifest"]["calibrate_samples"] == 2 * protocol.repeats


def test_l2_resolution_prefers_cli_then_plan_then_sku_table():
    from mindie_agent.profiler.bench.timing import MIB

    parser = campaign_runner._subgraph_parser()
    override = parser.parse_args(["--plan", "plan.json", "--l2-mib", "96"])
    assert campaign_runner._resolve_l2_bytes(override, {"sku": "Ascend910B4"}) == 96 * MIB
    plain = parser.parse_args(["--plan", "plan.json"])
    assert campaign_runner._resolve_l2_bytes(plain, {"l2_bytes": 123}) == 123
    assert campaign_runner._resolve_l2_bytes(plain, {"hardware_meta": {"l2_bytes": 456}}) == 456
    assert campaign_runner._resolve_l2_bytes(plain, {"sku": "Ascend910B4"}) == 100663296
    assert campaign_runner._resolve_l2_bytes(plain, {"hardware": "Ascend910_9362"}) == 168 * MIB
    assert campaign_runner._resolve_l2_bytes(plain, {"sku": "unknown"}) is None


@pytest.mark.live_npu
def test_typed_boundary_supply_uses_declared_dtype_and_shape(live):
    torch, ctx, executor, _, _ = live
    shaped = {
        "node_id": "b",
        "kind": "boundary",
        "dtype": "bf16",
        "shape": {"tokens": 8, "width": 16},
    }
    b = executor.supply_boundary(shaped)
    assert b.shape == (8, 16)
    assert b.dtype == torch.bfloat16 and b.device.index == ctx["device"]["ordinal"]
    raw = executor.supply_boundary(
        {"node_id": "bytes", "kind": "boundary", "dtype": "fp32", "nbytes": 128}
    )
    assert raw.shape == (32,)
    assert raw.dtype == torch.float32 and raw.device.index == ctx["device"]["ordinal"]


def test_joint_split_rejects_a_non_convex_timed_cut():
    case = _case(
        nodes=[_node("a"), _node("b"), _node("c")],
        edges=[{"from": "a", "to": "b"}, {"from": "b", "to": "c"}],
        boundary={"include": ["a", "c"]},
    )
    with pytest.raises(ProfilerUsageError, match="bench_subgraph_non_convex_cut:b"):
        subgraph_runtime._joint_split(case, subgraph_runtime.topological_order(case))


def test_detach_recurses_into_tuples_and_lists(cpu_torch):
    torch = cpu_torch
    leaf = torch.ones(1)
    snapshot = subgraph_runtime._detach((leaf, [leaf]))
    leaf.add_(1)
    assert snapshot[0].data_ptr() != leaf.data_ptr() and snapshot[0].tolist() == [1]
    assert snapshot[1][0].data_ptr() != leaf.data_ptr() and snapshot[1][0].tolist() == [1]


def test_same_outputs_rejects_shape_mismatch_and_allclose_errors(cpu_torch):
    from tests.gates.isolated_python import check_in_fresh_python

    # Torch initializes a process-lifetime compilation workspace on meta dispatch.
    check_in_fresh_python(
        "from tests.profiler.test_bench_archetype_subgraphs import _check_outputs; _check_outputs()"
    )


def _check_outputs():
    import torch
    assert (
        subgraph_runtime._same_outputs(
            (torch.zeros(1), torch.zeros(2)), (torch.zeros(1), torch.zeros(3)), torch
        )
        is False
    )
    assert subgraph_runtime._same_outputs(torch.zeros(1), torch.zeros(2), torch) is False
    assert (
        subgraph_runtime._same_outputs(torch.zeros(1), torch.zeros(1, dtype=torch.int32), torch)
        is False
    )
    assert subgraph_runtime._same_outputs(torch.zeros(1), torch.ones(1), torch) is False
    with pytest.raises(RuntimeError, match="device|cpu|meta"):
        subgraph_runtime._same_outputs(torch.zeros(1), torch.ones(1, device="meta"), torch)
    assert subgraph_runtime._same_outputs(None, None, torch) is None
    assert subgraph_runtime._same_outputs(None, torch.zeros(1), torch) is False


def test_ep8_and_ep64_groups_resolve_by_declared_size_on_64_ranks():
    from mindie_agent.profiler.bench.operators_moe_comm import _group_for

    world = 64
    rank = 9
    partitions = subgraph_runtime._partition_chunks(world, 8)
    entire = subgraph_runtime._partition_chunks(world, 64)
    groups = {"ep": entire[0], "ep:64": entire[0], "ep:8": next(c for c in partitions if rank in c)}
    assert len(partitions) == 8
    assert partitions[0] == list(range(8))
    assert partitions[-1] == list(range(56, 64))
    assert _group_for({"group": "ep", "group_size": 8}, {"groups": groups}) == list(range(8, 16))
    assert _group_for({"group": "ep", "group_size": 64}, {"groups": groups}) == list(range(64))


def test_execute_joint_case_passes_static_collective_modes():
    comm = dict(
        _node("comm", kind="collective", op="all_reduce", builder="all_reduce"),
        group="tp",
        group_ranks=[0, 1],
        shape={"bytes": 4096, "group_size": 2},
    )
    case = _case(nodes=[_node("a"), comm], edges=[], boundary={"include": ["a", "comm"]})
    assert subgraph_runtime.resolve_case_execution_modes(case, ["eager", "aclgraph"]) == [
        "eager",
        "aclgraph",
    ]
    plan = _compile(case, 2)
    assert planner.timed_leaf_for_rank(plan, 0).member_ranks == (0, 1)


@pytest.mark.live_npu
def test_execute_local_case_rejects_a_missing_data_upstream_producer(live):
    _, _, executor, protocol, _ = live
    source = _node("a")
    case = _case(
        nodes=[source, _compute("b")],
        edges=[{"from": "a", "to": "b", "kind": "data"}],
        boundary={"include": ["b"]},
    )
    with pytest.raises(ProfilerUsageError, match="bench_subgraph_missing_upstream:b"):
        subgraph_runtime.execute_local_case(executor, case, protocol, execution_modes=["eager"])


@pytest.mark.live_npu
def test_subgraph_calibrates_and_forwards_stream_blocker_for_small_s0_cases(live):
    _, ctx, executor, protocol, _ = live
    case = _case(nodes=[_compute("n0")], edges=[], boundary={"include": ["n0"]})
    result = campaign_runner.run_subgraph_plan(
        _plan([case], modes=("eager",)), protocol=protocol, executor=executor
    )
    record = result["records"][0]
    assert record["status"] == "ok"
    assert record["qualified"] is True
    assert ctx["blocker"] is not None
    assert record["timing"]["stream_saturated_available"] is True
    assert record["timing"]["modes"]["stream_saturated"]["qualified"] is True


@pytest.mark.live_npu
def test_subgraph_full_decode_only_policy_runs_prefill_eager_and_decode_aclgraph(tmp_path, live):
    _, _, executor, protocol, runtime = live
    prefill = dict(_case("prefill-s0", nodes=[_compute("p0")], edges=[]), phase="prefill")
    decode = _case("decode-s0", nodes=[_compute("d0")], edges=[])
    path = tmp_path / "full_decode_only.jsonl"
    result = campaign_runner.run_subgraph_plan(
        _plan([prefill, decode]),
        runtime=runtime,
        protocol=protocol,
        executor=executor,
        observations=path,
    )
    assert result["status"] == "ok"
    pf_rec, dec_rec = result["records"]
    assert pf_rec["execution_modes"] == ["eager"]
    assert pf_rec["graph_policy"] == "FULL_DECODE_ONLY"
    assert "aclgraph" not in pf_rec
    assert dec_rec["execution_modes"] == ["eager", "aclgraph"]
    assert dec_rec["graph_policy"] == "FULL_DECODE_ONLY"
    assert dec_rec["outputs_agree"] is True
    assert dec_rec["aclgraph"]["modes"]["stream_saturated"]["qualified"] is True
    assert runtime._graph_captures == 1
    s1 = subgraph_runtime.execute_joint_case(executor, prefill, protocol, runtime)
    assert s1["execution_modes"] == ["eager"]
    assert s1["aclgraph"] is None
    assert runtime._graph_captures == 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    measured = [row for row in rows if row["record_type"] == "observation"]
    assert measured
    assert {row["identity"]["phase"] for row in measured} == {"prefill", "decode"}


def test_non_contiguous_multi_axis_group_ranks_form_exact_hccs_sw_cosets():
    dcp = subgraph_runtime._cosets_for_ranks((0, 2), 8, spmd=True)
    pcp = subgraph_runtime._cosets_for_ranks((0, 4), 8, spmd=True)
    roce = subgraph_runtime._cosets_for_ranks((0, 1, 2, 3, 8, 9, 10, 11), 8, spmd=False)
    assert dcp == [[0, 2], [1, 3], [4, 6], [5, 7]]
    assert pcp == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert roce == []
    for rank, expected_dcp, expected_pcp in (
        (0, [0, 2], [0, 4]),
        (1, [1, 3], [1, 5]),
        (5, [5, 7], [1, 5]),
    ):
        assert [group for group in dcp if rank in group] == [expected_dcp]
        assert [group for group in pcp if rank in group] == [expected_pcp]
    from mindie_agent.profiler.bench.operators_moe_comm import _group_for

    with pytest.raises(ProfilerUsageError, match="bench_collective_group_missing"):
        _group_for(
            {"group": "inter_node_roce", "group_ranks": [0, 1, 2, 3, 8, 9, 10, 11]}, {"groups": {}}
        )


def test_mixed_domains_and_work_bytes_forward_and_roundtrip_sim_packets(tmp_path):
    obs_path = tmp_path / "multi_domain_and_fabric.jsonl"
    journal = ObservationJournal(obs_path)
    plan = seal_payload(_plan(), "plan_sha256")

    for idx, (work, wb, dur_us) in enumerate(((4096, 8192, 1200.0), (8192, 16384, 2100.0))):
        case = _case(f"mixed-sub-{idx}")
        case["split"] = "train"
        ident = _plan_identities()
        ident["service"].pop("identity", None)
        ident["service"]["work"] = work
        ident["service"]["mixed_domains"] = True
        ident["primitive_key"]["shape"] = {"m": idx + 1}
        ident["accuracy_identity"]["shape"] = {"m": idx + 1}
        case["identities"] = ident
        case["work_bytes"] = wb
        rec = {
            "status": "ok",
            "validated": True,
            "qualified": True,
            "timed_nodes": ["a", "b"],
            "outputs_agree": True,
            "timing": {
                "modes": {
                    "aclgraph": {
                        "qualified": True,
                        "trials": [{"trial": 0, "repeats_us": [dur_us]}],
                    }
                }
            },
        }
        _emit_case_observations(journal, plan, case, rec, f"run-m{idx}", "s0_local")

    for idx, (payload, dur_us) in enumerate(((4096, 500.0), (16384, 900.0))):
        fab = _case(
            f"fabric-hccs-{idx}",
            nodes=[
                {
                    "node_id": "fab0",
                    "kind": "collective",
                    "op": "all_reduce",
                    "builder": "all_reduce",
                    "dtype": "fp32",
                    "implementation": "all_reduce",
                    "kernel": "all_reduce",
                    "shape": {"bytes": payload, "group_size": 4},
                }
            ],
            edges=[],
            boundary={"include": ["fab0"]},
        )
        fab.update(
            {
                "split": "train",
                "kind": "fabric",
                "phase": "fabric",
                "route": "intra_node_hccs",
                "group_ranks": [0, 2, 4, 6],
                "work_bytes": payload,
                "fabric_bytes": payload,
                "identities": {
                    "primitive_key": {
                        "hardware": {"sku": "Ascend910_9382", "architecture": "A3"},
                        "implementation": "all_reduce",
                        "kernel": "all_reduce",
                        "dtype": "fp32",
                        "shape": {"bytes": payload, "group_size": 4},
                        "scope": "device_kernel",
                    },
                    "accuracy_identity": {
                        "level": "operator",
                        "boundary": "device_kernel",
                        "hardware": "Ascend910_9382",
                        "phase": "fabric",
                        "implementation": "all_reduce",
                        "shape": {"bytes": payload, "group_size": 4},
                        "dtype": "fp32",
                        "layout": "contiguous",
                        "execution": {"mode": "eager", "stage": "s1_joint"},
                    },
                    "service": {
                        "resource": "latency",
                        "work_unit": "launches",
                        "work": 1,
                        "active_units": 1,
                        "boundary": "device_kernel",
                        "mixed_domains": False,
                    },
                },
            }
        )
        rec = {
            "status": "ok",
            "validated": True,
            "qualified": True,
            "timed_nodes": ["fab0"],
            "outputs_agree": None,
            "eager": {
                "modes": {
                    "eager": {"qualified": True, "trials": [{"trial": 0, "repeats_us": [dur_us]}]}
                }
            },
        }
        _emit_case_observations(journal, plan, fab, rec, f"run-f{idx}", "s1_joint")

    rows = [json.loads(line) for line in obs_path.read_text().splitlines()]
    obs_rows = [r for r in rows if r["record_type"] == "observation"]
    done_rows = [r for r in rows if r["record_type"] == "case_complete"]
    mixed_obs = [r for r in obs_rows if r["case_id"].startswith("mixed-sub-")]
    fab_obs = [r for r in obs_rows if r["case_id"].startswith("fabric-hccs-")]

    assert all(r["mixed_domains"] is True for r in mixed_obs)
    assert [r["work_bytes"] for r in mixed_obs] == [8192, 16384]
    assert done_rows[0]["summary"]["mixed_domains"] is True
    assert done_rows[0]["summary"]["work_bytes"] == 8192
    assert all(r["mixed_domains"] is False and r["route"] == "intra_node_hccs" for r in fab_obs)
    assert [r["work_bytes"] for r in fab_obs] == [4096, 16384]

    bench_packets = _bench_packets()
    bundle = bench_packets.build_packets(
        dict(row, timer_source="device_event") for row in bench_packets.iter_receipts([obs_path])
    )
    # mixed_domains=True rows are excluded from fit-service, while rate & calibrate packets round-trip!
    assert bundle["fit-service"] == []
    assert len(bundle["fit-rate"]) == 2
    routes = {cond["route"] for cond in bundle["rate_conditions"]}
    assert "intra_node_hccs" in routes
    assert len(bundle["calibrate"]) == 4
