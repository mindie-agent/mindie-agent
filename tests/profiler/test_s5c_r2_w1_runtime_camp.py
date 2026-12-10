# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C runtime, receipt, and campaign store regressions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any

import pytest
from mindie_agent.contracts.codec import CODEC
from mindie_agent.profiler.bench import (
    campaign_runner,
    campaign_store,
    env_fingerprint,
    subgraph_runtime,
    timing,
)
from mindie_agent.profiler.bench.observations import (
    ObservationJournal,
    _emit_case_observations,
    completion_key,
)
from mindie_agent.profiler.bench.operators_moe_comm import _case_dtypes_map
from mindie_agent.profiler.bench.planner import node_group_for_rank, timed_leaf_for_rank
from mindie_agent.profiler.bench.timing import (
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    MIB,
    ColdRing,
    cold_ring_plan,
    estimate_working_set_bytes,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import (
    live_env_fingerprint,
    live_operator_executor,
    seal_raw_bench_plan,
    visible_live_phy_ids,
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
    torch, ctx, executor = live_operator_executor(
        allocate=False, allowed_phy_ids=(visible_live_phy_ids()[0],),
    )
    protocol = timing.MeasurementProtocol(ctx["runtime"], warmups=0, trials=1, repeats=2)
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


def _make_comm_v2_case(
    *,
    acq: str,
    builder: str = "all_reduce",
    bytes_val: int = 4096,
    group_size: int = 2,
    ordered_rank_placement: list[int] | None = None,
    node_group: str | None = None,
    node_group_ranks: list[int] | None = None,
    dtype: str = "bf16",
    upstream_abi: str = "hcclAllReduce",
    abi_backend: str = "hccl_mc2",
    tier: str = "intra_node",
) -> dict[str, Any]:
    case = _make_v2_case(
        acq=acq,
        builder=builder,
        shape={"bytes": bytes_val, "group_size": group_size},
        dtype=dtype,
        kind="collective",
        ordered_rank_placement=ordered_rank_placement,
        link_tiers=["intra_node"],
        upstream_abi=upstream_abi,
        abi_backend=abi_backend,
    )
    case["work_bytes"] = bytes_val
    case["tier"] = tier
    case["canonical_key"]["op_attrs"] = {"tier": tier, "op": builder}
    digest = campaign_store.canonical_key_digest(case["canonical_key"])
    case["canonical_key_digest"] = digest
    case["case_id"] = f"k2-{digest}"
    node = case["nodes"][0]
    node["nbytes"] = bytes_val
    if node_group is not None:
        node["group"] = node_group
    if node_group_ranks is not None:
        node["group_ranks"] = list(node_group_ranks)
    return case


def test_a1_mixed_rank_groups_fail_closed_before_dispatch(tmp_path) -> None:
    """A1: 4-rank s1_joint mixing [0,1,2,3] and [2,3] must reject fail-closed before dispatch."""
    mixed_case = {
        "case_id": "a1-mixed-groups",
        "phase": "prefill",
        "nodes": [
            {
                "node_id": "ar_world",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "group": "world",
                "group_ranks": [0, 1, 2, 3],
                "dtype": "bf16",
                "shape": {"bytes": 4096, "group_size": 4},
            },
            {
                "node_id": "ar_sub",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "group": "ep",
                "group_ranks": [2, 3],
                "dtype": "bf16",
                "shape": {"bytes": 4096, "group_size": 2},
            },
        ],
        "edges": [{"from": "ar_world", "to": "ar_sub", "kind": "stream"}],
        "timed_boundary": {"include": ["ar_world", "ar_sub"]},
    }
    with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
        _compile_case(mixed_case, 4)

    for rank in range(4):
        executor = subgraph_runtime.OperatorExecutor(None, {"rank": rank, "world_size": 4})
        runtime = subgraph_runtime.TorchJointRuntime(None, rank=rank, world_size=4)
        with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
            subgraph_runtime.execute_joint_case(executor, mixed_case, None, runtime)
        assert executor.outputs == {}
        assert executor.built == {}

    # The campaign compiler rejects the same cut before dispatch or publication.
    v1_plan = {
        "schema": campaign_runner.PLAN_V1_SCHEMA,
        "plan_id": "a1-plan",
        "sku": "Ascend910_9362",
        "stage": "s1_joint",
        "world_size": 4,
        "execution_modes": ["eager"],
        "cases": [mixed_case],
    }
    with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
        campaign_runner.run_campaign(
            seal_raw_bench_plan(v1_plan),
            campaign_dir=tmp_path / "a1-camp",
            env_fingerprint={},
            world_size=4,
            stage="s1_joint",
        )
    assert not list((tmp_path / "a1-camp").rglob("campaign_manifest.json"))


def test_a2_rendezvous_synchronizes_timed_collective_peers_not_pre_node() -> None:
    """A2: Untimed TP [0,1] pre-node followed by timed world [0,1,2,3] must rendezvous on world, never TP."""
    case = {
        "case_id": "a2-tp-then-world",
        "phase": "prefill",
        "nodes": [
            {
                "node_id": "pre_tp",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "group": "tp",
                "group_ranks": [0, 1],
                "dtype": "bf16",
                "nbytes": 4096,
                "shape": {"bytes": 4096, "group_size": 2},
            },
            {
                "node_id": "timed_world",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "group": "world",
                "group_ranks": [0, 1, 2, 3],
                "dtype": "bf16",
                "nbytes": 4096,
                "shape": {"bytes": 4096, "group_size": 4},
            },
        ],
        "edges": [{"from": "pre_tp", "to": "timed_world", "kind": "stream"}],
        "timed_boundary": {"include": ["timed_world"]},
    }
    compiled = _compile_case(case, 4)
    for rk in range(4):
        leaf = timed_leaf_for_rank(compiled, rk)
        assert leaf.member_ranks == (0, 1, 2, 3)
        assert leaf.group_id == "hccl@0,1,2,3"
        assert leaf.rendezvous == "same_stream_all_reduce"
        assert leaf.timed_op_ids == ("timed_world",)
        assert node_group_for_rank(compiled, "pre_tp", rk) != leaf.group_id

    implicit_world_case = {
        **case,
        "nodes": [
            case["nodes"][0],
            {
                key: value
                for key, value in case["nodes"][1].items()
                if key not in {"group", "group_ranks"}
            },
        ],
    }
    implicit = _compile_case(implicit_world_case, 4)
    assert implicit.timed_leaves == compiled.timed_leaves

    both_timed = {**case, "timed_boundary": {"include": ["pre_tp", "timed_world"]}}
    with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
        _compile_case(both_timed, 4)


def test_a3_complete_subgroup_without_canonical_placement_qualifies(cpu_dist) -> None:
    """A3: V2 world_size=4 named EP AllReduce with node group_ranks=[2,3] and no ordered_rank_placement qualifies."""
    ep_case = _make_comm_v2_case(
        acq="acq-a3-ep23",
        builder="all_reduce",
        bytes_val=4096,
        group_size=2,
        ordered_rank_placement=None,
        node_group="ep",
        node_group_ranks=[2, 3],
    )
    assert ep_case["canonical_key"]["ordered_rank_placement"] is None
    raw = seal_raw_bench_plan(
        {**_make_v2_plan([ep_case], plan_id="a3-w4-ep23"), "stage": "s1_joint", "world_size": 4}
    )
    compiled = campaign_runner._compile_campaign(
        campaign_runner.normalize_plan(raw), "s1_joint", 4
    ).case_plans[0]
    assert compiled.case_ranks == (2, 3)
    assert timed_leaf_for_rank(compiled, 0) is None
    assert timed_leaf_for_rank(compiled, 1) is None
    leaf = timed_leaf_for_rank(compiled, 2)
    assert leaf.member_ranks == (2, 3)
    assert timed_leaf_for_rank(compiled, 3) == leaf
    shared = cpu_dist.HashStore()

    def reduce(rank):
        runtime = subgraph_runtime.TorchJointRuntime(None, rank=rank, world_size=4)
        runtime.control = subgraph_runtime.ControlChannel(shared, rank, 2.0)
        repeats = [("eager", True, 0, i, us) for i, us in enumerate((31.0 + rank, 33.0 + rank))]
        return campaign_runner._reduce_collective_repeats(
            repeats,
            rank=rank,
            part_ranks=leaf.member_ranks,
            world_size=4,
            runtime=runtime,
            case_group=None,
            group_id=leaf.group_id,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        reduced = list(pool.map(reduce, leaf.member_ranks))
    assert reduced[0] == reduced[1]
    rows, medians, incomplete = reduced[0]
    assert incomplete is False
    assert medians == {"2": 34.0, "3": 35.0}
    assert all(row[1] is True for row in rows)
    assert [row[4] for row in rows] == [34.0, 36.0]
    assert rows[0][5] == {"2": 33.0, "3": 34.0}


def test_a6_campaign_cache_rejects_pre_rendezvous_entries_and_bumps_protocol_id(tmp_path) -> None:
    """A6: Default protocol ID advances past origin/main AND collective lookup requires rendezvous provenance."""
    assert env_fingerprint.DEFAULT_TIMING_PROTOCOL_ID != "certified_5w_3t_20r_3xl2_2p5ms"

    # Even if an old bucket with the same env_fingerprint_id is reused directly, a pre-Stage-5C
    # collective entry lacking collective_rendezvous must MISS and be re-measured.
    ar_case = _make_comm_v2_case(
        acq="acq-a6-ar",
        builder="all_reduce",
        bytes_val=4096,
        group_size=2,
        ordered_rank_placement=[0, 1],
    )
    plan = campaign_store.seal_payload(
        {**_make_v2_plan([ar_case], plan_id="a6-plan"), "stage": "s1_joint", "world_size": 2},
        "plan_sha256",
    )
    old_env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend910_9362",
        soc_arch="A3",
        timing_protocol_id="certified_5w_3t_20r_3xl2_2p5ms",
        observed_clock_mhz=1650.0,
        clock_source="test",
        environ={},
    )
    current_env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend910_9362",
        soc_arch="A3",
        observed_clock_mhz=1650.0,
        clock_source="test",
        environ={},
    )
    assert current_env_fp["env_fingerprint_id"] != old_env_fp["env_fingerprint_id"]
    normalized = campaign_runner.normalize_plan(plan)
    compiled = campaign_runner._compile_campaign(normalized, "s1_joint", 2).case_plans[0]
    leaf = timed_leaf_for_rank(compiled, 0)
    assert leaf is not None
    camp_dir = tmp_path / "a6-camp"
    store = campaign_store.CampaignStore(camp_dir)
    stale_entry = {
        "acquisition_uid": ar_case["acquisition_uid"],
        "case_id": ar_case["case_id"],
        "canonical_key_digest": ar_case["canonical_key_digest"],
        "boundary": "device_kernel",
        "split": "train",
        "capture_mode": "eager",
        "residency": "cold_hbm",
        "status": "ok",
        "qualified": True,
        "observed_clock_mhz": 1650.0,
        "clock_operator": "elapsed_span",
        "measured_in_run_id": "run-origin-main",
        "p50_us": 199.0,
        "min_us": 199.0,
        "rank": 0,
    }
    store.commit_run(
        old_env_fp,
        run_id="run-origin-main",
        observation_rows=[],
        case_entries=[stale_entry],
        nominal_clock_mhz=1650.0,
    )
    current_entry = {
        **stale_entry,
        "measured_in_run_id": "run-missing-rendezvous",
        "execution_sha256": CODEC.digest("profiler-execution-plan", compiled),
        "leaf_id": leaf.id,
        "participating_ranks": list(leaf.member_ranks),
    }
    store.commit_run(
        current_env_fp,
        run_id="run-missing-rendezvous",
        observation_rows=[],
        case_entries=[current_entry],
        nominal_clock_mhz=1650.0,
    )
    env_id = current_env_fp["env_fingerprint_id"]
    lookup_options = {
        "execution_sha256": current_entry["execution_sha256"],
        "leaf_id": leaf.id,
        "participating_ranks": leaf.member_ranks,
    }
    assert (
        store.lookup(env_id, ar_case["canonical_key_digest"], "eager", "cold_hbm", **lookup_options)
        is not None
    )
    assert (
        store.lookup(
            env_id,
            ar_case["canonical_key_digest"],
            "eager",
            "cold_hbm",
            required_collective_rendezvous=COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
            **lookup_options,
        )
        is None
    )

    upgraded = {
        **current_entry,
        "collective_rendezvous": COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
        "measured_in_run_id": "run-s5c-1",
        "p50_us": 18.0,
        "min_us": 18.0,
    }
    store.commit_run(
        current_env_fp,
        run_id="run-s5c-1",
        observation_rows=[],
        case_entries=[upgraded],
        nominal_clock_mhz=1650.0,
    )
    for _ in range(2):
        hit = store.lookup(
            env_id,
            ar_case["canonical_key_digest"],
            "eager",
            "cold_hbm",
            required_collective_rendezvous=COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
            **lookup_options,
        )
        assert hit["cache_status"] == "hit"
        assert hit["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        assert hit["p50_us"] == pytest.approx(18.0)
        assert hit["min_us"] == pytest.approx(18.0)
        assert hit["measured_in_run_id"] == "run-s5c-1"
        assert hit["participating_ranks"] == [0, 1]
        assert campaign_store.verify_case_raw_sha256(hit)
        assert hit["execution_sha256"] == lookup_options["execution_sha256"]
        assert hit["leaf_id"] == lookup_options["leaf_id"]
    old_id = old_env_fp["env_fingerprint_id"]
    original = store.lookup(old_id, ar_case["canonical_key_digest"], "eager", "cold_hbm")
    assert original["measured_in_run_id"] == "run-origin-main"
    assert original["p50_us"] == pytest.approx(199.0)
    assert "collective_rendezvous" not in original
    assert store.load_env(old_id)["timing_protocol_id"] == old_env_fp["timing_protocol_id"]
    assert (
        store.load_env(env_id)["timing_protocol_id"] == env_fingerprint.DEFAULT_TIMING_PROTOCOL_ID
    )
    assert store.load_index(old_id)["run_shards"] != store.load_index(env_id)["run_shards"]
    assert (
        store.lookup(
            env_id,
            ar_case["canonical_key_digest"],
            "eager",
            "cold_hbm",
            **{**lookup_options, "participating_ranks": (0, 2)},
        )
        is None
    )
    assert (
        store.lookup(
            env_id,
            ar_case["canonical_key_digest"],
            "eager",
            "cold_hbm",
            **{**lookup_options, "leaf_id": "hccl@2,3"},
        )
        is None
    )
    assert (
        store.lookup(
            env_id, ar_case["canonical_key_digest"], "aclgraph", "cold_hbm", **lookup_options
        )
        is None
    )


def test_a7_standalone_subgraph_journal_preserves_rendezvous_provenance(tmp_path) -> None:
    """A7: Standalone bench subgraph --observations rows retain collective_rendezvous top-level & in identity.execution."""
    case = {
        "case_id": "v1-ar-2r",
        "phase": "prefill",
        "split": "train",
        "work_bytes": 4096,
        "identities": {
            "accuracy_identity": {
                "level": "operator",
                "boundary": "device_kernel",
                "hardware": "Ascend910_9362",
                "implementation": "all_reduce",
                "phase": "prefill",
                "shape": {"bytes": 4096, "group_size": 2},
                "dtype": "bf16",
                "layout": "ND",
                "execution": {"mode": "eager", "stage": "s1_joint"},
            }
        },
        "nodes": [
            {
                "node_id": "n0",
                "kind": "collective",
                "op": "all_reduce",
                "builder": "all_reduce",
                "group": "tp",
                "group_ranks": [0, 1],
                "dtype": "bf16",
                "nbytes": 4096,
                "shape": {"bytes": 4096, "group_size": 2},
            }
        ],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
    }
    plan = {
        "schema": campaign_runner.SUBGRAPH_PLAN_SCHEMA,
        "plan_id": "a7-standalone",
        "stage": "s1_joint",
        "world_size": 2,
        "execution_modes": ["eager"],
        "cases": [case],
    }
    obs_path = tmp_path / "rows.jsonl"
    execution = _compile_case(case, 2)
    assert execution.timed_leaves[0].rendezvous == "same_stream_all_reduce"
    journal = ObservationJournal(obs_path)
    receipt = {
        "status": "ok",
        "qualified": True,
        "validated": True,
        "timed_nodes": ["n0"],
        "collective_rendezvous": COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
        "eager": {
            "timer_source": "torch.npu.Event(enable_timing=True)",
            "collective_rendezvous": COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
            "modes": {
                "eager": {"qualified": True, "trials": [{"trial": 0, "repeats_us": [15.0, 16.0]}]}
            },
        },
    }
    _emit_case_observations(journal, plan, case, receipt, "a7", "s1_joint", rank=0)
    assert obs_path.is_file()

    rows = [
        json.loads(line)
        for line in obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    obs_rows = [r for r in rows if r["record_type"] == "observation"]
    done_rows = [r for r in rows if r["record_type"] == "case_complete"]
    assert len(obs_rows) == 2
    for row in obs_rows:
        assert row["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        assert (
            row["identity"]["execution"]["collective_rendezvous"]
            == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        )
    assert (
        done_rows[0]["summary"]["collective_rendezvous"]
        == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    )

    # A marker written before physical completion keys can be recovered from
    # its same-plan arm observations.
    [marker] = done_rows
    expected_key = completion_key(marker)
    assert expected_key is not None
    legacy = ObservationJournal(tmp_path / "legacy.jsonl")
    for row in obs_rows:
        legacy.append(row)
    legacy.append({**marker, "summary": {"stage": "s1_joint"}})
    assert legacy.completed_keys() == {expected_key}


def test_a10_norm_preserves_quant_matmul_operand_dtypes_and_layouts() -> None:
    """A10-norm: Node-less & single-node v2 quant_matmul preserve full dtypes/layouts through normalize_plan & begin_case."""
    raw_key = campaign_store.normalize_canonical_key(
        {
            "sig_version": 2,
            "kind": "operator",
            "sku": "Ascend910_9362",
            "soc_arch": "A3",
            "abi_backend": "cann_aclnn",
            "upstream_abi": "aclnnQuantMatmulWeightNz",
            "bench_builder": "quant_matmul",
            "canonical_shapes": {"m": 12, "k": 1536, "n": 65536},
            "dtypes": {
                "input": "int8",
                "weight": "int8",
                "act_scale": "fp32",
                "weight_scale": "bf16",
                "output": "bf16",
            },
            "layouts": {"input": "ND", "weight": "FRACTAL_NZ", "output": "ND"},
            "capture_mode": "eager",
            "residency": "cold_hbm",
        }
    )
    digest = campaign_store.canonical_key_digest(raw_key)
    nodeless_case = {
        "acquisition_uid": "acq-a10-nodeless",
        "case_id": f"k2-{digest}",
        "canonical_key_digest": digest,
        "canonical_key": raw_key,
    }
    single_override_case = {
        "acquisition_uid": "acq-a10-override",
        "case_id": f"k2-{digest}",
        "canonical_key_digest": digest,
        "canonical_key": raw_key,
        "nodes": [
            {"node_id": "n0", "dtypes": {"weight_scale": "bf16"}, "layouts": {"input": "ND"}}
        ],
    }
    mismatched_case = {
        **single_override_case,
        "nodes": [
            {
                **single_override_case["nodes"][0],
                "dtypes": {"weight_scale": "fp16"},
            }
        ],
    }
    with pytest.raises(ProfilerUsageError, match="bench_effective_key_mismatch: dtypes"):
        campaign_runner.normalize_plan(_make_v2_plan([mismatched_case]))
    plan = _make_v2_plan([nodeless_case, single_override_case], plan_id="a10-plan")
    norm = campaign_runner.normalize_plan(plan)

    n0 = norm["cases"][0]["nodes"][0]
    assert n0["dtype"] == "int8"
    assert n0["dtypes"] == raw_key["dtypes"]
    assert n0["layouts"] == raw_key["layouts"]

    # Explicit node overrides are preserved while missing entries are filled from canonical_key.
    n1 = norm["cases"][1]["nodes"][0]
    assert n1["dtypes"]["weight_scale"] == "bf16"
    assert n1["dtypes"]["act_scale"] == "fp32"
    assert n1["dtypes"]["weight"] == "int8"
    assert n1["layouts"] == raw_key["layouts"]

    ctx = {}
    executor = subgraph_runtime.OperatorExecutor(None, ctx)
    executor.begin_case(norm["cases"][0])
    assert ctx["_case_meta"]["dtypes"] == raw_key["dtypes"]
    forwarded = _case_dtypes_map(n0, ctx)
    assert forwarded["input"] == "int8"
    assert forwarded["weight"] == "int8"
    assert forwarded["weight_scale"] == "bf16"
    assert forwarded["act_scale"] == "fp32"

    # Multi-node case must NOT leak case-level dtypes into _case_meta.
    multi_case = {**norm["cases"][0], "nodes": [n0, {**n0, "node_id": "n1"}]}
    executor.begin_case(multi_case)
    assert "dtypes" not in ctx["_case_meta"]


def test_a12_absorbed_mla_rejects_shorter_physical_q_len() -> None:
    """A12-runtime: BNSD decode tokens=4, sequences=2, requested q_len=3 must reject actual q_len=2."""
    node = {
        "node_id": "n1_absorbed_mla",
        "builder": "absorbed_mla",
        "shape": {
            "tokens": 4,
            "sequences": 2,
            "q_len": 3,
            "heads": 16,
            "kv_heads": 1,
            "head_dim": 512,
            "kv_len": 128,
        },
    }
    actual_shorter = {
        "tokens": 4,
        "sequences": 2,
        "q_len": 2,  # ceil(4 / 2) == 2 < 3 -> shorter physical Q extent!
        "heads": 16,
        "kv_heads": 1,
        "head_dim": 512,
        "latent": 512,
        "rope": 64,
        "kv_len": 128,
        "single_backing": True,
    }
    assert subgraph_runtime._node_shape_problem(node, actual_shorter) == "mismatch"
    assert subgraph_runtime._node_shape_problem(node, {**actual_shorter, "q_len": 3}) is None


@pytest.mark.parametrize(
    ("builder", "dtype", "req_bytes", "actual_shape_override", "expected_bytes"),
    [
        ("all_to_all", "bf16", 2056, {"bytes": 2056, "actual_bytes": 2064, "group_size": 8}, 2064),
        ("all_to_all", "bf16", 2056, {"bytes": 2064, "actual_bytes": 2064, "group_size": 8}, 2064),
        ("mc2_dispatch", "int8", 448, {"bytes": 448, "actual_bytes": 1024, "group_size": 8}, 1024),
        ("mc2_dispatch", "int8", 448, {"bytes": 1024, "actual_bytes": 1024, "group_size": 8}, 1024),
    ],
)
def test_a13_fabric_payload_bytes_uses_actual_bytes_and_disqualifies_mismatch(
    builder: str,
    dtype: str,
    req_bytes: int,
    actual_shape_override: dict[str, Any],
    expected_bytes: int,
) -> None:
    """A13-camp: Fabric rows record true executed bytes and disqualify drifted payloads."""
    case = _make_comm_v2_case(
        acq=f"acq-a13-{builder}-{req_bytes}",
        builder=builder,
        bytes_val=req_bytes,
        group_size=8,
        ordered_rank_placement=list(range(8)),
        dtype=dtype,
    )

    compiled = _compile_case(case, 8)
    node = case["nodes"][0]
    assert compiled.timed_leaves[0].member_ranks == tuple(range(8))
    assert campaign_runner._link_payload_bytes(case, node) == req_bytes
    assert actual_shape_override["actual_bytes"] == expected_bytes
    assert subgraph_runtime._node_shape_problem(node, actual_shape_override) == "mismatch"
    matched = {**actual_shape_override, "actual_bytes": req_bytes}
    assert subgraph_runtime._node_shape_problem(node, matched) is None


@pytest.mark.live_npu
def test_single_die_fabric_receipt_reports_executed_payload_bytes(live, tmp_path):
    torch, context, executor, protocol, runtime = live
    dist = torch.distributed
    dist.init_process_group(
        "hccl",
        init_method=(tmp_path / "hccl-rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=4),
    )
    runtime.dist = dist
    runtime.initialized = True
    runtime.groups["hccl@0"] = dist.group.WORLD
    context.update(dist=dist, dist_initialized=True, groups=runtime.groups, world_size=1, rank=0)
    case = _make_comm_v2_case(
        acq="measured-byte-mismatch",
        group_size=1,
        ordered_rank_placement=[0],
        node_group="world",
        node_group_ranks=[0],
    )
    case["link_payload_bytes"] = 2048
    case["residency"] = case["canonical_key"]["residency"] = "warm_l2"
    key = case["canonical_key"]
    case.update(
        canonical_key_digest=campaign_store.canonical_key_digest(key),
        case_id=campaign_store.canonical_case_id(key),
    )
    raw = seal_raw_bench_plan(
        {
            **_make_v2_plan([case]),
            "stage": "s1_joint",
            "timing_protocol": {
                "warmups": 0,
                "trials": 1,
                "repeats_per_trial": 2,
                "timing_modes": ["eager"],
            },
        }
    )
    env = live_env_fingerprint()
    directory = tmp_path / "campaign"
    manifest = campaign_runner.run_campaign(
        raw,
        campaign_dir=directory,
        env_fingerprint=env,
        executor=executor,
        protocol=protocol,
        runtime=runtime,
    )
    assert manifest["blocked_cases"] == []
    [entry] = manifest["cases"]
    assert entry["qualified"] is False
    assert "payload_bytes_mismatch" in entry["unqualified_reasons"]
    assert entry["link_payload_bytes"] == 4096
    path = directory / "buckets" / env["env_fingerprint_id"] / manifest["observations_jsonl"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    samples = [row for row in rows if row["record_type"] == "observation"]
    assert len(samples) == 2
    assert {sample["bytes"] for sample in samples} == {4096}
    assert all(sample["qualified"] is False for sample in samples)


def test_a17_v1_normalization_preserves_resident_hbm_bytes() -> None:
    """A17-camp: Normalized v1 plans retain declared hbm_bytes as resident_hbm_bytes without polluting v2."""
    declared = 194 * MIB
    v1_plan = {
        "schema": campaign_runner.PLAN_V1_SCHEMA,
        "plan_id": "a17-v1-logits",
        "sku": "Ascend910_9362",
        "execution_modes": ["eager"],
        "cases": [
            {
                "case_id": "bf16.logits",
                "builder": "matmul",
                "op": "matmul",
                "dtype": "bf16",
                "hbm_bytes": declared,
                "shape": {"m": 8, "n": 18992, "k": 5120},
                "nodes": [
                    {
                        "node_id": "n0",
                        "kind": "operator",
                        "builder": "matmul",
                        "op": "matmul",
                        "dtype": "bf16",
                        "shape": {"m": 8, "n": 18992, "k": 5120},
                    }
                ],
                "edges": [],
            }
        ],
    }
    norm_v1 = campaign_runner.normalize_plan(seal_raw_bench_plan(v1_plan))
    c1 = norm_v1["cases"][0]
    assert c1["resident_hbm_bytes"] == declared
    assert "hbm_bytes" not in c1

    # V2 plans carrying work_bytes (traffic) must NOT get resident_hbm_bytes fabricated.
    v2_case = _make_v2_case(
        acq="acq-a17-v2", builder="matmul", shape={"m": 8, "n": 18992, "k": 5120}
    )
    norm_v2 = campaign_runner.normalize_plan(_make_v2_plan([v2_case], plan_id="a17-v2"))
    assert "resident_hbm_bytes" not in norm_v2["cases"][0]


@pytest.mark.live_npu
def test_a18_graph_capture_oom_classified_as_over_budget(live):
    torch, ctx, executor, protocol, runtime = live
    device = ctx["device"]["ordinal"]
    source = torch.ones((1, 128), device="npu")
    node = {"node_id": "large", "builder": "rms_norm"}
    allocation_limit = torch.npu.memory_reserved(device) + 32 * MIB
    total = torch.npu.get_device_properties(device).total_memory

    def launch():
        if torch.npu.is_current_stream_capturing():
            return [torch.empty(allocation_limit + MIB, dtype=torch.uint8, device=f"npu:{device}")]
        return [source + 1]

    old_fraction = torch.npu.get_per_process_memory_fraction(device)
    torch.npu.set_per_process_memory_fraction(allocation_limit / total, device)
    try:
        graph, receipt, agree, qualified = subgraph_runtime._capture_and_time_graph(
            executor,
            runtime,
            protocol,
            {"case_id": "a18"},
            [node],
            launch,
            {},
        )
    finally:
        torch.npu.set_per_process_memory_fraction(old_fraction, device)
    assert graph is None
    assert receipt["status"] == "capture_failed"
    assert receipt["over_budget"] is True
    assert receipt["capture_oom"] is True
    assert receipt["status_hint"] == "over_budget"
    assert "out of memory" in receipt["reason"].lower()
    assert agree is False
    assert qualified is False
    assert torch.npu.get_per_process_memory_fraction(device) == old_fraction


@pytest.mark.live_npu
def test_a20_single_slot_and_dynamic_disallow_omit_fake_hot_control(live):
    torch, ctx, executor, protocol, _ = live
    single = cold_ring_plan(1024, slot_bytes=2560, cap_bytes=4800)
    multi = cold_ring_plan(1024, slot_bytes=1024, cap_bytes=32768)
    assert single["single_slot_fallback"] is True
    assert multi["single_slot_fallback"] is False
    case = {
        "case_id": "a20-vadd",
        "phase": "prefill",
        "nodes": [
            {
                "node_id": "n0",
                "kind": "operator",
                "builder": "vector_add",
                "dtype": "bf16",
                "shape": {"tokens": 1, "width": 128},
            }
        ],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
    }
    ws_bytes = estimate_working_set_bytes(case)
    for plan, expected in ((single, False), (multi, True)):
        ring = ColdRing(torch, plan, ordinal=ctx["device"]["ordinal"]).allocate()
        try:
            ctx.update(ring=ring, ring_plan=plan, l2_bytes=1024, budget={"cap_bytes": 64 * MIB})
            assert (
                subgraph_runtime._allow_hot_control(
                    ctx, 64 * MIB, ws_bytes, plan["single_slot_fallback"]
                )
                is expected
            )
            receipt = subgraph_runtime.execute_local_case(
                executor, case, protocol, execution_modes=["eager"]
            )
            assert receipt["status"] == "ok"
            assert ("hot_control" in receipt["timing"]) is expected
            assert (("n0", True) in executor.built) is expected
            assert ("n0", False) in executor.built
        finally:
            executor.reset()
            ring.close()
    ctx["_single_slot_l2_flush_required"] = True
    assert subgraph_runtime._allow_hot_control(ctx, 64 * MIB, ws_bytes, False) is False
    ctx["_single_slot_l2_flush_required"] = False
    assert subgraph_runtime._allow_hot_control(ctx, 64 * MIB, ws_bytes, False) is True
    assert subgraph_runtime._allow_hot_control(ctx, ws_bytes - 1, ws_bytes, False) is False


@pytest.mark.live_npu
def test_b1_typeerror_inside_timed_op_never_strips_sync_and_replays(live):
    torch, ctx, _, protocol, _ = live
    source = torch.ones(128, device="npu")
    destination = torch.zeros_like(source)
    adapter = campaign_runner._ProtocolAdapter(protocol, warmups=0, trials=1, repeats=2)

    def enqueue():
        destination.add_(source)
        return torch.add(source, "invalid operand")

    def rendezvous():
        destination.add_(2)

    def flush():
        destination.add_(4)

    with pytest.raises(TypeError, match="add"):
        subgraph_runtime._run_protocol(
            adapter,
            enqueue,
            case_id="bad-kernel",
            run_kwargs={
                "kind": "collective",
                "nbytes": 4096,
                "pre_repeat": flush,
                "collective_rendezvous": rendezvous,
                "collective_rendezvous_kind": COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
                "timing_modes": ("eager",),
            },
        )
    torch.npu.synchronize()
    assert torch.equal(destination, torch.full_like(source, 7))
    assert ctx["timer_source"] == "torch.npu.Event(enable_timing=True)"
    assert protocol.repeats == 2


def test_b2_merge_world_case_records_selects_lowest_participating_rank(cpu_dist):
    shared = cpu_dist.HashStore()

    def merge(rank):
        runtime = subgraph_runtime.TorchJointRuntime(None, rank=rank, world_size=4)
        runtime.dist = cpu_dist
        runtime.control = subgraph_runtime.ControlChannel(shared, rank, 2.0)
        row = {"rank": rank}
        records = (
            {
                0: {
                    "dest": "cases",
                    "entry": row,
                    "rows": [row],
                    "index_entry": row,
                    "hit": False,
                    "executed": True,
                }
            }
            if rank in {2, 3}
            else {}
        )
        return campaign_runner._merge_world_case_records(
            records,
            plan_case_count=1,
            rank=rank,
            world_size=4,
            runtime=runtime,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(merge, range(4)))
    cases, blocked, diag, obs, indexes, hits, executed, is_writer = results[0]
    assert is_writer is True
    assert all(item[-1] is False for item in results[1:])
    assert blocked == [] and diag == []
    assert hits == 0 and executed == 1
    assert cases == [{"rank": 2}]
    assert obs == [{"rank": 2}]
    assert indexes == [{"rank": 2}]
