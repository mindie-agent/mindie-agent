# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C regressions for rank exclusion, merge, and absorbed MLA shapes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from mindie_agent.profiler.bench import (
    campaign_runner,
    campaign_store,
    planner,
    subgraph_runtime,
    timing,
)
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    seal_raw_bench_plan,
)


@pytest.fixture
def cpu_dist(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    return pytest.importorskip("torch.distributed")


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


def _make_v2_case(
    *,
    acq: str,
    builder: str = "rms_norm",
    shape: dict | None = None,
    dtype: str = "bf16",
    capture_mode: str = "eager",
    residency: str = "cold_hbm",
    split: str = "train",
    strides: dict | None = None,
    storage_offsets: dict | None = None,
    kind: str = "operator",
    ordered_rank_placement: list[int] | None = None,
    link_tiers: list[str] | None = None,
    upstream_abi: str = "aclnnRmsNorm",
    abi_backend: str = "cann_aclnn",
) -> dict:
    shp = dict(shape or {"tokens": 16, "width": 64})
    raw_key = {
        "sig_version": 2,
        "kind": kind,
        "sku": "Ascend950DT_9582",
        "soc_arch": "A5",
        "abi_backend": abi_backend,
        "upstream_abi": upstream_abi,
        "bench_builder": builder,
        "canonical_shapes": shp,
        "strides": strides if strides is not None else {},
        "storage_offsets": storage_offsets if storage_offsets is not None else {},
        "dtypes": {"input": dtype, "output": dtype},
        "layouts": {"input": "ND", "output": "ND"},
        "kv_allocator_block_size": None,
        "kv_kernel_block_size": None,
        "cp_kv_cache_interleave_size": None,
        "page_geometry": None,
        "per_expert_token_counts": None,
        "per_rank_token_counts": None,
        "capture_mode": capture_mode,
        "aclgraph_padded_bucket": None,
        "workspace_policy": "default",
        "stream_dependencies": [],
        "residency": residency,
        "quant_meta": {},
        "op_attrs": {},
        "ordered_rank_placement": ordered_rank_placement,
        "link_tiers": link_tiers,
        "collective_algorithm": "ring" if kind == "collective" else None,
        "split_sizes": None,
        "timed_nodes": None,
        "edges": None,
    }
    key = campaign_store.normalize_canonical_key(raw_key)
    digest = campaign_store.canonical_key_digest(key)
    return {
        "acquisition_uid": acq,
        "case_id": f"k2-{digest}",
        "canonical_key_digest": digest,
        "canonical_key": key,
        "kind": kind,
        "level": "L1",
        "boundary": "device_kernel",
        "split": split,
        "phase": "decode",
        "stage": "s0_local",
        "capture_mode": capture_mode,
        "residency": residency,
        "clock_operator": "elapsed_span",
        "work_flops": 0,
        "work_bytes": 4096,
        "nodes": [
            {
                "node_id": "n0",
                "kind": kind,
                "builder": builder,
                "op": builder,
                "dtype": dtype,
                "shape": shp,
                "upstream_abi": upstream_abi,
                "abi_backend": abi_backend,
            }
        ],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
        "identities": {},
    }


def _make_v2_plan(
    cases: list[dict], *, plan_id: str = "plan-test", reverse_index: dict | None = None
) -> dict:
    return seal_raw_bench_plan(
        {
            "schema": campaign_store.PLAN_V2_SCHEMA,
            "plan_id": plan_id,
            "plan_kind": "model_matrix",
            "sku": "Ascend950DT_9582",
            "soc_arch": "A5",
            "stage": "s0_local",
            "cache_partition": "shared",
            "world_size": 1,
            "training_manifest_sha256": None,
            "cases": cases,
            "reverse_index": reverse_index or {},
        }
    )


def _compile_case(case, world_size, *, stage="s1_joint"):
    from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_wire_case

    return compile_wire_case(case, world_size, stage=stage, caps=BackendCapabilities())


def test_p10_non_participating_rank_returns_skipped_never_non_positive_duration() -> None:
    """P10: Non-participant rank in strided [0, 4] or non-zero [4, 12] never fails with 0.0ms error."""
    case_04 = _make_v2_case(
        acq="acq-p10-04",
        builder="all_to_all_v",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[0, 4],
        link_tiers=["intra_node"],
        upstream_abi="HcclAlltoAll",
        abi_backend="hccl_mc2",
    )
    case_412 = _make_v2_case(
        acq="acq-p10-412",
        builder="all_gather",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[4, 12],
        link_tiers=["intra_node"],
        upstream_abi="HcclAllGather",
        abi_backend="hccl_mc2",
    )

    # 1. Direct execute_joint_case on rank 1 for [0, 4] -> skipped_non_participant, qualified=True.
    ctx_r1 = {"rank": 1, "world_size": 8}
    ex_r1 = subgraph_runtime.OperatorExecutor(None, ctx_r1)
    rt_r1 = subgraph_runtime.TorchJointRuntime(None, rank=1, world_size=8)
    rec = subgraph_runtime.execute_joint_case(ex_r1, case_04, None, rt_r1)
    assert rec["status"] == "skipped_non_participant"
    assert rec["non_participant"] is True
    assert rec["participating_ranks"] == [0, 4]
    assert rec["qualified"] is True
    assert rec["minimum_ms"] == 0.0

    # 2. _execute_measured_case on rank 1 for [0, 4] -> skipped_non_participant, NOT failed!
    entry_r1, rows_r1, dest_r1 = campaign_runner._execute_measured_case(
        case_04,
        execution_plan=_compile_case(case_04, 8),
        executor=ex_r1,
        protocol=None,
        runtime=rt_r1,
        stage="s1_joint",
        soc_arch="A3",
        rank=1,
        world_size=8,
        campaign_id="camp-p10",
        run_id="run-p10",
        env_id="env-p10",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest_r1 == "skipped"
    assert rows_r1 == []
    assert entry_r1["status"] == "skipped_non_participant"
    assert entry_r1["qualified"] is True
    assert entry_r1["reason"] is None
    assert entry_r1["participating_ranks"] == [0, 4]

    # 3. _execute_measured_case on rank 0 for [4, 12] -> skipped_non_participant, NOT failed!
    ctx_r0 = {"rank": 0, "world_size": 16}
    ex_r0 = subgraph_runtime.OperatorExecutor(None, ctx_r0)
    rt_r0 = subgraph_runtime.TorchJointRuntime(None, rank=0, world_size=16)
    entry_r0, rows_r0, dest_r0 = campaign_runner._execute_measured_case(
        case_412,
        execution_plan=_compile_case(case_412, 16),
        executor=ex_r0,
        protocol=None,
        runtime=rt_r0,
        stage="s1_joint",
        soc_arch="A3",
        rank=0,
        world_size=16,
        campaign_id="camp-p10",
        run_id="run-p10",
        env_id="env-p10",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest_r0 == "skipped"
    assert rows_r0 == []
    assert entry_r0["status"] == "skipped_non_participant"
    assert entry_r0["reason"] is None


def test_p10_multirank_campaign_strided_and_nonzero_subgroups_commit_cleanly(
    tmp_path, cpu_dist
) -> None:
    """P10: 4-rank campaign with [0, 2] and [2, 3] (rank 0 non-participant!) commits both ok."""
    c_02 = _make_v2_case(
        acq="acq-02",
        builder="all_reduce",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[0, 2],
        link_tiers=["intra_node"],
        upstream_abi="hcclAllReduce",
        abi_backend="hccl_mc2",
    )
    c_23 = _make_v2_case(
        acq="acq-23",
        builder="all_reduce",
        shape={"bytes": 4096, "group_size": 2},
        kind="collective",
        ordered_rank_placement=[2, 3],
        link_tiers=["intra_node"],
        upstream_abi="hcclAllReduce",
        abi_backend="hccl_mc2",
    )

    raw = seal_raw_bench_plan(
        {**_make_v2_plan([c_02, c_23], plan_id="p10-w4"), "stage": "s1_joint", "world_size": 4}
    )
    gang = campaign_runner._compile_campaign(campaign_runner.normalize_plan(raw), "s1_joint", 4)
    shared = cpu_dist.HashStore()

    def gather(rank):
        runtime = subgraph_runtime.TorchJointRuntime(None, rank=rank, world_size=4, gang=gang)
        runtime.dist = cpu_dist
        runtime.control = subgraph_runtime.ControlChannel(shared, rank, 2.0)
        records = {}
        for idx, (case, execution) in enumerate(zip((c_02, c_23), gang.case_plans, strict=True)):
            leaf = planner.timed_leaf_for_rank(execution, rank)
            entry = {
                **case,
                "leaf_id": execution.timed_leaves[0].id,
                "rank": rank,
                "status": "ok" if leaf else "skipped_non_participant",
                "participating_ranks": list(execution.case_ranks),
            }
            records[idx] = {
                "dest": "cases" if leaf else "skipped",
                "entry": entry,
                "rows": [],
                "index_entry": entry,
                "hit": False,
                "executed": bool(leaf),
            }
        return campaign_runner._merge_world_case_records(
            records,
            plan_case_count=2,
            rank=rank,
            world_size=4,
            runtime=runtime,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(gather, gang.world_ranks))
    rows, blocked, _, _, indexes, hits, executed, is_writer = results[0]
    assert is_writer is True
    assert all(not result[-1] for result in results[1:])
    assert blocked == []
    assert len(rows) == len(indexes) == executed == 2
    assert hits == 0
    by_acq = {row["acquisition_uid"]: row for row in rows}
    assert by_acq["acq-02"]["status"] == "ok"
    assert by_acq["acq-02"]["participating_ranks"] == [0, 2]
    assert by_acq["acq-02"]["rank"] == 0
    assert by_acq["acq-23"]["status"] == "ok"
    assert by_acq["acq-23"]["participating_ranks"] == [2, 3]
    assert by_acq["acq-23"]["rank"] == 2
    campaign = campaign_store.CampaignStore(tmp_path / "p10-camp")
    env = live_env_fingerprint()
    campaign.commit_run(env, run_id="p10", observation_rows=[], case_entries=indexes)
    assert len(campaign.load_index(env["env_fingerprint_id"])["entries"]) == 2

    # Node-level non-SPMD subset [2, 3] vs SPMD [0, 1] detection.
    node_non_spmd = {
        "nodes": [
            {"node_id": "c0", "kind": "collective", "op": "all_reduce", "group_ranks": [2, 3]}
        ]
    }
    assert subgraph_runtime._case_participating_ranks(node_non_spmd, world_size=4) == (2, 3)
    node_spmd = {
        "nodes": [
            {"node_id": "c0", "kind": "collective", "op": "all_reduce", "group_ranks": [0, 1]}
        ]
    }
    assert subgraph_runtime._case_participating_ranks(node_spmd, world_size=4) == ()


@pytest.mark.live_npu
def test_p14_n1_absorbed_mla_subgraph_actual_shape_and_propagation(live) -> None:
    """P14: n1_absorbed_mla with logical kv_heads=8/32, head_dim=128/512/576, and ragged q_len qualifies."""
    torch, ctx, executor, protocol, runtime = live

    # Exact k2-0377d85f091aa354 motif: n0_add_rms_norm -> n1_absorbed_mla (kv_heads=8) -> n2_matmul
    case = {
        "case_id": "k2-0377d85f091aa354",
        "phase": "decode",
        "execution_modes": ["aclgraph"],
        "work_flops": 11_416_895_488,  # Subgraph total; must NOT pollute n1 _case_meta!
        "work_bytes": 425_196_544,
        "nodes": [
            {
                "node_id": "n0_add_rms_norm",
                "kind": "operator",
                "builder": "add_rms_norm",
                "dtype": "bf16",
                "shape": {"tokens": 4, "width": 4096},
            },
            {
                "node_id": "n1_absorbed_mla",
                "kind": "operator",
                "builder": "absorbed_mla",
                "dtype": "bf16",
                "layout": "TND",
                "shape": {
                    "head_dim": 512,
                    "heads": 1,
                    "is_prefill": 0,
                    "kv_heads": 8,
                    "kv_len": 8,
                    "q_len": 1,
                    "sequences": 4,
                    "tokens": 4,
                },
            },
            {
                "node_id": "n2_matmul",
                "kind": "operator",
                "builder": "matmul",
                "dtype": "bf16",
                "shape": {"m": 4, "k": 512, "n": 128},
            },
        ],
        "edges": [
            {"from": "n0_add_rms_norm", "to": "n1_absorbed_mla", "kind": "stream"},
            {"from": "n1_absorbed_mla", "to": "n2_matmul", "kind": "stream"},
        ],
        "timed_boundary": {"include": ["n0_add_rms_norm", "n1_absorbed_mla", "n2_matmul"]},
    }
    record = subgraph_runtime.execute_local_case(
        executor,
        case,
        protocol,
        runtime=runtime,
        execution_modes=["aclgraph"],
    )
    # Multi-node subgraph work_flops/work_bytes must NOT leak into per-node _case_meta.
    assert ctx["_case_meta"]["work_flops"] is None
    assert ctx["_case_meta"]["work_bytes"] is None
    assert record["status"] == "ok"
    assert record["qualified"] is True
    assert record.get("shape_qualified", True) is True
    assert "n1_absorbed_mla" in record["node_shapes"]
    assert record["node_shapes"]["n1_absorbed_mla"]["kv_heads"] == 1
    assert record["node_shapes"]["n1_absorbed_mla"]["kv_len"] == 8

    # Also verify _node_shape_problem directly across all absorbed_mla invariants + strict rejections.
    mla_node_hd128 = {
        "node_id": "n1_absorbed_mla",
        "builder": "absorbed_mla",
        "shape": {
            "tokens": 784,
            "sequences": 112,
            "q_len": 8,
            "heads": 64,
            "kv_heads": 32,
            "head_dim": 128,
            "kv_len": 135,
        },
    }
    actual_valid = {
        "tokens": 784,
        "sequences": 112,
        "q_len": 8,  # The ragged query distribution preserves the requested maximum.
        "heads": 64,
        "kv_heads": 1,
        "head_dim": 512,
        "latent": 512,
        "rope": 64,
        "kv_len": 135,
        "single_backing": True,
    }
    assert subgraph_runtime._node_shape_problem(mla_node_hd128, actual_valid) is None
    # Genuine divergences MUST still fail strictly!
    assert (
        subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "heads": 32})
        == "mismatch"
    )
    assert (
        subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "tokens": 512})
        == "mismatch"
    )
    assert (
        subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "q_len": 7})
        == "mismatch"
    )
    assert (
        subgraph_runtime._node_shape_problem(mla_node_hd128, {**actual_valid, "kv_len": 64})
        == "mismatch"
    )
    assert (
        subgraph_runtime._node_shape_problem(
            {**mla_node_hd128, "shape": {**mla_node_hd128["shape"], "head_dim": 999}}, actual_valid
        )
        == "mismatch"
    )


@pytest.mark.live_npu
def test_p14_capture_failure_reason_not_masked_by_secondary_shape_reason(live) -> None:
    torch, _, executor, protocol, runtime = live
    source = torch.ones(4, device="npu")
    node = {
        "node_id": "n0",
        "builder": "rms_norm",
        "shape": {"tokens": 1, "width": 4},
        "dtype": "bf16",
    }
    case = {"case_id": "capture-host-read", "nodes": [node]}

    def read_scalar():
        # A real device-to-host read is forbidden during graph capture.
        return [source[0].item() * source]

    graph, capture, agree, qualified = subgraph_runtime._capture_and_time_graph(
        executor,
        runtime,
        protocol,
        case,
        [node],
        read_scalar,
        {},
    )
    assert graph is None
    assert qualified is False and agree is False
    assert capture["status"] == "capture_failed"
    assert "LocalScalarDenseNpu.cpp" in capture["reason"]
    assert "107027" in capture["reason"]
    record = subgraph_runtime._with_node_shapes(
        executor,
        [node],
        {
            "status": "unqualified",
            "qualified": False,
            "capture": capture,
            "timed_nodes": ["n0"],
        },
    )
    assert record["shape_qualified"] is False
    assert record["capture"]["reason"] == capture["reason"]
