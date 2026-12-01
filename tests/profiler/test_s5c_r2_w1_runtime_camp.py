# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R2 W1 regression tests for runtime collectives, receipts, and campaign store.

[Role]
  Verify all Stage 5C R2 W1 Bucket A fixes (A1, A2, A3, A6, A7, A10-norm,
  A12-runtime, A13-camp, A17-camp, A18, A20-runtime) and Bucket B trims
  (B1 TypeError retry deletion, B2 dead skipped-record ordering removal)
  against exact review counterexamples.

[Invariants]
  * Pure CPU (DEV-ZERO-CTX); zero torch_npu imports or live NPU allocations.
  * Every test writes only inside pytest tmp_path.

[Timeouts & Locks]
  Deterministic in-memory and bounded multi-thread sync (<3s total).

[Side-Effect Policy]
  Writes only under pytest tmp_path.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from mindie_agent.profiler.bench import (
    campaign_runner,
    campaign_store,
    env_fingerprint,
    subgraph_runtime,
)
from mindie_agent.profiler.bench.observations import ObservationJournal, completion_key
from mindie_agent.profiler.bench.planner import timed_leaf_for_rank
from mindie_agent.profiler.bench.timing import (
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    MIB,
    ColdRing,
    cold_ring_plan,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_FP32,
    _DT_INT8,
    _make_context,
    _StubTorch,
)
from tests.profiler.test_bench_campaign_spine import (
    _CampaignProtocol, _compile_case, _group_handles, _make_v2_case, _make_v2_plan,
)
from tests.profiler.test_bench_operators import FakeBackend
from tests.profiler.test_subgraph_runtime_s5c import _MultiRankBroker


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

    # Direct execute_joint_case fails closed BEFORE dispatching any collective on every rank.
    for rk in range(4):
        be = FakeBackend()
        dispatched: list[str] = []
        fd = SimpleNamespace(
            is_initialized=lambda: True,
            all_reduce=lambda tensor, op=None, group=None, calls=dispatched: calls.append("all_reduce"),
            ReduceOp=SimpleNamespace(MAX="MAX"),
        )
        ctx = be.context(dist=fd, dist_initialized=True, rank=rk, world_size=4, groups={})
        ex = subgraph_runtime.OperatorExecutor(be.torch, ctx)
        rt = SimpleNamespace(dist=fd, initialized=True, rank=rk, world_size=4, groups={}, synchronize=lambda: None)
        with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
            subgraph_runtime.execute_joint_case(ex, mixed_case, _CampaignProtocol(), rt)
        assert dispatched == []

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
        campaign_runner.run_campaign(v1_plan, campaign_dir=tmp_path / "a1-camp",
                                     env_fingerprint={}, world_size=4, stage="s1_joint")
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
        groups = _group_handles([compiled], rk)
        leaf = timed_leaf_for_rank(compiled, rk)
        assert leaf is not None
        assert leaf.member_ranks == (0, 1, 2, 3)
        world_grp = groups[leaf.group_id]
        rdzv_groups: list[Any] = []
        be = FakeBackend()

        def _all_reduce(tensor: Any, op: Any = None, group: Any = None, _rg=rdzv_groups) -> Any:
            if op is None and getattr(tensor, "numel", lambda: 0)() == 1:
                _rg.append(group)
            return tensor

        fd = SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda g=None: len(g) if isinstance(g, tuple) else 4,
            all_reduce=_all_reduce,
            ReduceOp=SimpleNamespace(MAX="MAX"),
        )
        ctx = be.context(dist=fd, dist_initialized=True, groups=groups, rank=rk, world_size=4)
        ex = subgraph_runtime.OperatorExecutor(be.torch, ctx)
        rt = SimpleNamespace(dist=fd, initialized=True, rank=rk, world_size=4, groups=groups, synchronize=lambda: None)

        rec = subgraph_runtime.execute_joint_case(ex, case, _CampaignProtocol(), rt, execution_modes=["eager"])
        assert rec["status"] == "ok"
        assert rec["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        assert rdzv_groups == [world_grp]

    implicit_world_case = {
        **case,
        "nodes": [case["nodes"][0], {
            key: value for key, value in case["nodes"][1].items()
            if key not in {"group", "group_ranks"}
        }],
    }
    implicit = _compile_case(implicit_world_case, 4)
    assert implicit.timed_leaves == compiled.timed_leaves

    both_timed = {**case, "timed_boundary": {"include": ["pre_tp", "timed_world"]}}
    with pytest.raises(ProfilerUsageError, match="bench_mixed_collective_rank_groups"):
        _compile_case(both_timed, 4)


def test_a3_complete_subgroup_without_canonical_placement_qualifies(tmp_path) -> None:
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
    plan = campaign_store.seal_payload(
        {**_make_v2_plan([ep_case], plan_id="a3-w4-ep23"), "stage": "s1_joint", "world_size": 4},
        "plan_sha256",
    )
    env_fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend910_9362", soc_arch="A3", observed_clock_mhz=1650.0, clock_source="test", environ={},
    )
    broker = _MultiRankBroker(world_size=4)
    results: dict[int, dict[str, Any]] = {}
    errors: list[BaseException] = []
    camp_dir = tmp_path / "a3-camp"
    compiled = _compile_case(ep_case, 4)

    def _worker(rk: int) -> None:
        try:
            be = FakeBackend()
            fd = SimpleNamespace(
                is_initialized=lambda: True,
                get_world_size=lambda g=None: len(g) if isinstance(g, tuple) else 4,
                all_reduce=lambda tensor, op=None, group=None: tensor,
                all_gather_object=broker.all_gather_object,
                ReduceOp=SimpleNamespace(MAX="MAX"),
            )
            groups = _group_handles([compiled], rk)
            rt = SimpleNamespace(
                dist=fd, initialized=True, rank=rk, world_size=4, groups=groups, synchronize=lambda: None,
            )
            ctx = be.context(dist=fd, dist_initialized=True, groups=groups, rank=rk, world_size=4)
            results[rk] = campaign_runner.run_campaign(
                plan,
                campaign_dir=camp_dir,
                env_fingerprint=env_fp,
                executor=subgraph_runtime.OperatorExecutor(be.torch, ctx),
                protocol=_CampaignProtocol(repeat_us=30.0 + rk),
                runtime=rt,
                stage="s1_joint",
                rank=rk,
                world_size=4,
                l2_bytes=1024,
                nominal_clock_mhz=1650.0,
                run_id="run-a3-ep23",
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,), name=f"rank-{r}") for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, errors
    manifest = results[0]
    assert manifest["blocked_cases"] == []
    assert len(manifest["cases"]) == 1
    entry = manifest["cases"][0]
    assert entry["status"] == "ok"
    assert entry["qualified"] is True
    assert "incomplete_rank_set" not in entry["unqualified_reasons"]
    assert entry["participating_ranks"] == [2, 3]
    assert entry["rank"] == 2
    assert set(entry["rank_latencies_us"].keys()) == {"2", "3"}
    assert entry["min_us"] == pytest.approx(33.0)
    assert entry["p50_us"] == pytest.approx(34.0)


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
        sku="Ascend910_9362", soc_arch="A3", observed_clock_mhz=1650.0,
        clock_source="test", environ={},
    )
    assert current_env_fp["env_fingerprint_id"] != old_env_fp["env_fingerprint_id"]
    normalized = campaign_runner.normalize_plan(plan)
    compiled = campaign_runner._compile_campaign(normalized, "s1_joint", 2).case_plans[0]
    leaf = timed_leaf_for_rank(compiled, 0)
    assert leaf is not None
    from mindie_agent.contracts.codec import CODEC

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
    store.commit_run(current_env_fp, run_id="run-missing-rendezvous", observation_rows=[],
                     case_entries=[current_entry], nominal_clock_mhz=1650.0)
    env_id = current_env_fp["env_fingerprint_id"]
    lookup_options = {
        "execution_sha256": current_entry["execution_sha256"],
        "leaf_id": leaf.id,
        "participating_ranks": leaf.member_ranks,
    }
    assert store.lookup(env_id, ar_case["canonical_key_digest"], "eager", "cold_hbm", **lookup_options) is not None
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

    def _run_two_rank(run_id: str, lat: float) -> tuple[dict[str, Any], dict[int, _CampaignProtocol]]:
        broker = _MultiRankBroker(world_size=2)
        out: dict[int, dict[str, Any]] = {}
        protos: dict[int, _CampaignProtocol] = {}
        errs: list[BaseException] = []

        def _w(rk: int) -> None:
            try:
                be = FakeBackend()
                fd = SimpleNamespace(
                    is_initialized=lambda: True,
                    get_world_size=lambda g=None: 2,
                    all_reduce=lambda tensor, op=None, group=None: tensor,
                    all_gather_object=broker.all_gather_object,
                    ReduceOp=SimpleNamespace(MAX="MAX"),
                )
                groups = _group_handles([compiled], rk)
                rt = SimpleNamespace(
                    dist=fd, initialized=True, rank=rk, world_size=2, groups=groups, synchronize=lambda: None,
                )
                ctx = be.context(dist=fd, dist_initialized=True, groups=groups, rank=rk, world_size=2)
                p = _CampaignProtocol(repeat_us=lat)
                protos[rk] = p
                out[rk] = campaign_runner.run_campaign(
                    plan,
                    campaign_dir=camp_dir,
                    env_fingerprint=current_env_fp,
                    executor=subgraph_runtime.OperatorExecutor(be.torch, ctx),
                    protocol=p,
                    runtime=rt,
                    stage="s1_joint",
                    rank=rk,
                    world_size=2,
                    l2_bytes=1024,
                    nominal_clock_mhz=1650.0,
                    run_id=run_id,
                )
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_w, args=(r,), name=f"rank-{r}") for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        assert not errs, errs
        return out[0], protos

    # First run at Stage 5C MUST miss the pre-rendezvous cache and re-measure with rendezvous provenance.
    m1, p1 = _run_two_rank("run-s5c-1", 18.0)
    assert m1["cache_hit_count"] == 0 and m1["executed_case_count"] == 1
    assert len(p1[0].calls) == 1 and len(p1[1].calls) == 1
    assert m1["cases"][0]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    assert m1["cases"][0]["min_us"] == pytest.approx(18.0)

    # Second run with the upgraded entry hits the cache cleanly on both ranks!
    m2, p2 = _run_two_rank("run-s5c-2", 99.0)
    assert m2["cache_hit_count"] == 1 and m2["executed_case_count"] == 0
    assert p2[0].calls == [] and p2[1].calls == []
    assert m2["cases"][0]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE


def test_a7_standalone_subgraph_journal_preserves_rendezvous_provenance(tmp_path) -> None:
    """A7: Standalone bench subgraph --observations rows retain collective_rendezvous top-level & in identity.execution."""
    be = FakeBackend()
    fd = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda _g=None: 2,
        all_reduce=lambda tensor, op=None, group=None: tensor,
        ReduceOp=SimpleNamespace(MAX="MAX"),
    )
    groups = {"hccl@0,1": (0, 1)}
    ctx = be.context(dist=fd, dist_initialized=True, groups=groups, rank=0, world_size=2)
    ex = subgraph_runtime.OperatorExecutor(be.torch, ctx)
    rt = SimpleNamespace(
        dist=fd, initialized=True, rank=0, world_size=2, groups=groups, synchronize=lambda: None,
    )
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
        "nodes": [{
            "node_id": "n0",
            "kind": "collective",
            "op": "all_reduce",
            "builder": "all_reduce",
            "group": "tp",
            "group_ranks": [0, 1],
            "dtype": "bf16",
            "nbytes": 4096,
            "shape": {"bytes": 4096, "group_size": 2},
        }],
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
    res = campaign_runner.run_subgraph_plan(
        plan, runtime=rt, protocol=_CampaignProtocol(repeat_us=15.0), executor=ex, observations=obs_path,
    )
    assert res["status"] == "ok"
    assert res["records"][0]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE

    rows = [json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    obs_rows = [r for r in rows if r["record_type"] == "observation"]
    done_rows = [r for r in rows if r["record_type"] == "case_complete"]
    assert len(obs_rows) == 2
    for row in obs_rows:
        assert row["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
        assert row["identity"]["execution"]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    assert done_rows[0]["summary"]["collective_rendezvous"] == COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE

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
    raw_key = campaign_store.normalize_canonical_key({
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
    })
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
        "nodes": [{"node_id": "n0", "dtypes": {"weight_scale": "bf16"}, "layouts": {"input": "ND"}}],
    }
    mismatched_case = {**single_override_case, "nodes": [{
        **single_override_case["nodes"][0], "dtypes": {"weight_scale": "fp16"},
    }]}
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

    # OperatorExecutor.begin_case populates _case_meta["dtypes"] on single-node cases and passes real quant_matmul args.
    torch = _StubTorch()
    ctx = _make_context(torch, arch="A3")
    ctx["allow_cpu_smoke"] = True
    ex = subgraph_runtime.OperatorExecutor(torch, ctx)
    ex.begin_case(norm["cases"][0])
    assert ctx["_case_meta"]["dtypes"] == raw_key["dtypes"]

    ex.launch(n0)
    qmm_calls = [c for c in torch.calls if c[0] == "npu_quant_matmul"]
    assert len(qmm_calls) == 1
    _name, args, kw = qmm_calls[0]
    assert args[0].dtype == _DT_INT8
    assert args[1].dtype == _DT_INT8
    assert args[2].dtype == _DT_BF16  # BF16 weight_scale preserved!
    assert "pertoken_scale" in kw and kw["pertoken_scale"].dtype == _DT_FP32

    # Multi-node case must NOT leak case-level dtypes into _case_meta.
    multi_case = {**norm["cases"][0], "nodes": [n0, {**n0, "node_id": "n1"}]}
    ex.begin_case(multi_case)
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
    groups = _group_handles([compiled], 0)

    class _StubExec:
        def __init__(self) -> None:
            self.torch = FakeBackend().torch
            self.context: dict[str, Any] = {
                "rank": 0,
                "world_size": 8,
                "groups": groups,
                "device": {"ordinal": 0},
                "_actual_shape": {},
            }
            self.outputs: dict[str, Any] = {}

        def begin_case(self, _c: Any) -> None:
            self.context["_actual_shape"] = {}

        def launch(self, node: Any, _up: Any = (), *, hot: bool = False) -> Any:
            del hot
            nid = str(node.get("node_id") or "n0")
            self.context["_actual_shape"] = {
                **actual_shape_override,
                "node_shapes": {nid: dict(actual_shape_override)},
            }
            return None

        def reset(self) -> None:
            return None

    entry, rows, dest = campaign_runner._execute_measured_case(
        case,
        execution_plan=compiled,
        executor=_StubExec(),
        protocol=_CampaignProtocol(repeat_us=25.0),
        runtime=SimpleNamespace(rank=0, world_size=8, synchronize=lambda: None, groups=groups),
        stage="s1_joint",
        soc_arch="A3",
        rank=0,
        world_size=8,
        campaign_id="camp-a13",
        run_id="run-a13",
        env_id="env-a13",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest == "cases"
    assert entry["qualified"] is False
    assert "payload_bytes_mismatch" in entry["unqualified_reasons"]
    assert rows and all(r["bytes"] == expected_bytes for r in rows)
    assert all(r["qualified"] is False for r in rows)


def test_a17_v1_normalization_preserves_resident_hbm_bytes() -> None:
    """A17-camp: Normalized v1 plans retain declared hbm_bytes as resident_hbm_bytes without polluting v2."""
    declared = 194 * MIB
    v1_plan = {
        "schema": campaign_runner.PLAN_V1_SCHEMA,
        "plan_id": "a17-v1-logits",
        "sku": "Ascend910_9362",
        "execution_modes": ["eager"],
        "cases": [{
            "case_id": "bf16.logits",
            "builder": "matmul",
            "op": "matmul",
            "dtype": "bf16",
            "hbm_bytes": declared,
            "shape": {"m": 8, "n": 18992, "k": 5120},
            "nodes": [{
                "node_id": "n0",
                "kind": "operator",
                "builder": "matmul",
                "op": "matmul",
                "dtype": "bf16",
                "shape": {"m": 8, "n": 18992, "k": 5120},
            }],
            "edges": [],
        }],
    }
    norm_v1 = campaign_runner.normalize_plan(v1_plan)
    c1 = norm_v1["cases"][0]
    assert c1["resident_hbm_bytes"] == declared
    assert "hbm_bytes" not in c1

    # V2 plans carrying work_bytes (traffic) must NOT get resident_hbm_bytes fabricated.
    v2_case = _make_v2_case(acq="acq-a17-v2", builder="matmul", shape={"m": 8, "n": 18992, "k": 5120})
    norm_v2 = campaign_runner.normalize_plan(_make_v2_plan([v2_case], plan_id="a17-v2"))
    assert "resident_hbm_bytes" not in norm_v2["cases"][0]


def test_a18_graph_capture_oom_classified_as_over_budget() -> None:
    """A18: ACLGraph capture OOM preserves OOM classification and becomes status='over_budget', not 'failed'."""
    torch = _StubTorch()

    class _FakeGraph:
        def reset(self) -> None:
            return None

    class _OomGraphCtx:
        def __init__(self, _graph: Any, pool: Any = None) -> None:
            del pool

        def __enter__(self) -> None:
            raise RuntimeError("NPU out of memory allocating ACLGraph memory pool")

        def __exit__(self, *_exc: Any) -> bool:
            return False

    torch.npu.NPUGraph = _FakeGraph
    torch.npu.graph = _OomGraphCtx
    torch.npu.graph_pool_handle = lambda: (0, 1)
    torch.npu.empty_cache = lambda: None
    torch.npu.empty_virt_addr_cache = lambda: None

    rt = subgraph_runtime.TorchJointRuntime(torch)
    cap, receipt = rt.capture(lambda: None, "c-oom.aclgraph")
    assert cap is None
    assert receipt["status"] == "capture_failed"
    assert receipt["over_budget"] is True
    assert receipt["capture_oom"] is True
    assert receipt["status_hint"] == "over_budget"
    assert "out of memory" in receipt["reason"].lower()

    # End-to-end through _execute_measured_case: ACLGraph-only decode OOM -> status="over_budget".
    case = _make_v2_case(
        acq="acq-a18-oom",
        builder="rms_norm",
        shape={"tokens": 16, "width": 64},
        capture_mode="aclgraph",
    )
    ctx = _make_context(torch, arch="A3")
    ex = subgraph_runtime.OperatorExecutor(torch, ctx)
    entry, rows, dest = campaign_runner._execute_measured_case(
        case,
        execution_plan=_compile_case(case, 1, stage="s0_local"),
        executor=ex,
        protocol=_CampaignProtocol(),
        runtime=rt,
        stage="s0_local",
        soc_arch="A3",
        rank=0,
        world_size=1,
        campaign_id="camp-a18",
        run_id="run-a18",
        env_id="env-a18",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=1024,
    )
    assert dest == "blocked"
    assert entry["status"] == "over_budget"
    assert "out of memory" in str(entry["reason"]).lower()
    assert rows and rows[0]["status"] == "over_budget"


def test_a20_single_slot_and_dynamic_disallow_omit_fake_hot_control() -> None:
    """A20-runtime: Single-slot fallback omits hot_enqueue/hot_control_allowed; dynamic disallow skips hot_control."""
    be = FakeBackend()
    # Exact counterexample: L2=128 MiB, slot=320 MiB, cap=600 MiB -> ring falls back to 1 slot.
    plan_single = cold_ring_plan(128 * MIB, slot_bytes=320 * MIB, cap_bytes=600 * MIB)
    assert plan_single["single_slot_fallback"] is True
    ring_single = ColdRing(be.torch, plan_single, ordinal=0).allocate()
    ctx_single = be.context(
        ring=ring_single,
        ring_plan=plan_single,
        budget={"cap_bytes": 600 * MIB},
        l2_bytes=128 * MIB,
    )
    ex_single = subgraph_runtime.OperatorExecutor(be.torch, ctx_single)
    hot_launches: list[bool] = []
    orig_launch = ex_single.launch

    def _rec_launch(node: Any, up: Any = (), *, hot: bool = False) -> Any:
        hot_launches.append(bool(hot))
        return orig_launch(node, up, hot=hot)

    ex_single.launch = _rec_launch  # type: ignore[method-assign]
    seen_kw: dict[str, Any] = {}

    class _W2ContractProtocol:
        def run(self, enqueue: Any, **kwargs: Any) -> dict[str, Any]:
            seen_kw.clear()
            seen_kw.update(kwargs)
            enqueue()
            hot_fn = kwargs.get("hot_enqueue")
            hot_allow = kwargs.get("hot_control_allowed")
            payload: dict[str, Any] = {
                "minimum_ms": 0.02,
                "qualified": True,
                "timer_source": "torch.npu.Event(enable_timing=True)",
                "modes": {"eager": {"qualified": True, "p50_us": 20.0}},
            }
            if callable(hot_fn) and (hot_allow is None or hot_allow()):
                hot_fn()
                payload["hot_control"] = {"kind": "hot_control", "offset_bytes": 0, "median_us": 10.0}
            return payload

    small_case = {
        "case_id": "a20-vadd",
        "phase": "prefill",
        "execution_modes": ["eager"],
        "nodes": [{
            "node_id": "n0",
            "kind": "operator",
            "builder": "vector_add",
            "op": "vector_add",
            "dtype": "bf16",
            "shape": {"tokens": 1, "width": 128},
        }],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
    }
    rec = subgraph_runtime.execute_local_case(
        ex_single, small_case, _W2ContractProtocol(), execution_modes=["eager"]
    )
    assert rec["status"] == "ok"
    assert "hot_enqueue" not in seen_kw
    assert "hot_control_allowed" not in seen_kw
    assert "hot_control" not in rec["timing"]
    assert hot_launches == [False]
    ring_single.close()

    # Dynamic disallow: allow_hot() True pre-call, but cold pass sets _single_slot_l2_flush_required=True.
    plan_multi = cold_ring_plan(1024, slot_bytes=1024, cap_bytes=64 * MIB)
    assert plan_multi["single_slot_fallback"] is False
    ring_multi = ColdRing(be.torch, plan_multi, ordinal=0).allocate()
    ctx_dyn = be.context(
        ring=ring_multi,
        ring_plan=plan_multi,
        budget={"cap_bytes": 64 * MIB},
        l2_bytes=1024,
    )
    ex_dyn = subgraph_runtime.OperatorExecutor(be.torch, ctx_dyn)
    dyn_launches: list[bool] = []
    orig_dyn_launch = ex_dyn.launch

    def _flip_during_cold(node: Any, up: Any = (), *, hot: bool = False) -> Any:
        dyn_launches.append(bool(hot))
        out = orig_dyn_launch(node, up, hot=hot)
        ctx_dyn["_single_slot_l2_flush_required"] = True
        return out

    ex_dyn.launch = _flip_during_cold  # type: ignore[method-assign]
    rec_dyn = subgraph_runtime.execute_local_case(
        ex_dyn, small_case, _W2ContractProtocol(), execution_modes=["eager"]
    )
    assert callable(seen_kw.get("hot_enqueue"))
    assert callable(seen_kw.get("hot_control_allowed"))
    assert seen_kw["hot_control_allowed"]() is False
    assert "hot_control" not in rec_dyn["timing"]
    assert dyn_launches == [False]

    # When allow_hot() stays True, hot_enqueue strictly launches with hot=True!
    ctx_ok = be.context(
        ring=ring_multi,
        ring_plan=plan_multi,
        budget={"cap_bytes": 64 * MIB},
        l2_bytes=1024,
    )
    ex_ok = subgraph_runtime.OperatorExecutor(be.torch, ctx_ok)
    ok_launches: list[bool] = []
    orig_ok_launch = ex_ok.launch

    def _track_ok(node: Any, up: Any = (), *, hot: bool = False) -> Any:
        ok_launches.append(bool(hot))
        return orig_ok_launch(node, up, hot=hot)

    ex_ok.launch = _track_ok  # type: ignore[method-assign]
    rec_ok = subgraph_runtime.execute_local_case(
        ex_ok, small_case, _W2ContractProtocol(), execution_modes=["eager"]
    )
    assert seen_kw["hot_control_allowed"]() is True
    assert "hot_control" in rec_ok["timing"]
    assert ok_launches == [False, True]
    ring_multi.close()


def test_b1_typeerror_inside_timed_op_never_strips_sync_and_replays() -> None:
    """Bucket B1: Genuine TypeError inside timed op propagates once without stripping rendezvous or pre_repeat."""
    # 1. execute_joint_case: TypeError inside collective op propagates immediately (1 protocol.run call).
    be = FakeBackend()
    fd = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda _g=None: 2,
        all_reduce=lambda tensor, op=None, group=None: (
            tensor if (op == "MAX" or getattr(tensor, "numel", lambda: 0)() == 1)
            else (_ for _ in ()).throw(TypeError("real_op_type_error"))
        ),
        ReduceOp=SimpleNamespace(MAX="MAX"),
    )
    groups = {"hccl@0,1": (0, 1)}
    ctx = be.context(dist=fd, dist_initialized=True, groups=groups, rank=0, world_size=2)
    ex = subgraph_runtime.OperatorExecutor(be.torch, ctx)
    rt = SimpleNamespace(dist=fd, initialized=True, rank=0, world_size=2, groups=groups, synchronize=lambda: None)
    coll_case = {
        "case_id": "b1-joint-typeerror",
        "phase": "prefill",
        "nodes": [{
            "node_id": "n0",
            "kind": "collective",
            "op": "all_reduce",
            "builder": "all_reduce",
            "group": "tp",
            "group_ranks": [0, 1],
            "dtype": "bf16",
            "nbytes": 4096,
            "shape": {"bytes": 4096, "group_size": 2},
        }],
        "edges": [],
        "timed_boundary": {"include": ["n0"]},
    }
    proto = _CampaignProtocol()
    with pytest.raises(TypeError, match="real_op_type_error"):
        subgraph_runtime.execute_joint_case(ex, coll_case, proto, rt, execution_modes=["eager"])
    assert len(proto.calls) == 1

    # 2. _execute_measured_case single-node collective path: TypeError never strips rendezvous and replays.
    v2_coll = _make_comm_v2_case(
        acq="acq-b1-single",
        builder="all_reduce",
        bytes_val=4096,
        group_size=2,
        ordered_rank_placement=[0, 1],
        node_group="tp",
        node_group_ranks=[0, 1],
    )
    proto2 = _CampaignProtocol()
    entry, _rows, dest = campaign_runner._execute_measured_case(
        v2_coll,
        execution_plan=_compile_case(v2_coll, 2),
        executor=subgraph_runtime.OperatorExecutor(be.torch, ctx),
        protocol=proto2,
        runtime=rt,
        stage="s1_joint",
        soc_arch="A3",
        rank=0,
        world_size=2,
        campaign_id="camp-b1",
        run_id="run-b1",
        env_id="env-b1",
        observed_clock_mhz=1650.0,
        clock_source="test",
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
        l2_bytes=None,
    )
    assert dest == "blocked"
    assert entry["status"] == "failed"
    assert "real_op_type_error" in str(entry["reason"])
    assert len(proto2.calls) == 1

    # 3. execute_local_case with local_flush_op: TypeError never strips pre_repeat and replays.
    be_loc = FakeBackend()
    plan_s = cold_ring_plan(1024, slot_bytes=2560, cap_bytes=4800)
    ring_s = ColdRing(be_loc.torch, plan_s, ordinal=0).allocate()
    ctx_loc = be_loc.context(
        ring=ring_s,
        ring_plan=plan_s,
        budget={"cap_bytes": 64 * MIB},
        l2_bytes=1024,
        op_overrides={"rms_norm": lambda *_a, **_k: (_ for _ in ()).throw(TypeError("local_op_type_error"))},
    )
    ex_loc = subgraph_runtime.OperatorExecutor(be_loc.torch, ctx_loc)
    loc_case = _make_v2_case(acq="acq-b1-loc", builder="rms_norm", shape={"tokens": 16, "width": 64})
    proto3 = _CampaignProtocol()
    with pytest.raises(TypeError, match="local_op_type_error"):
        subgraph_runtime.execute_local_case(ex_loc, loc_case, proto3, execution_modes=["eager"])
    assert len(proto3.calls) == 1
    assert proto3.pre_repeat_calls == 1
    ring_s.close()


def test_b2_merge_world_case_records_selects_lowest_participating_rank() -> None:
    """Bucket B2: _merge_world_case_records directly selects the lowest participating rank."""
    gathered_payloads = [
        (0, {}),
        (1, {}),
        (3, {0: {"dest": "cases", "entry": {"rank": 3}, "rows": [{"rank": 3}], "index_entry": {"rank": 3}, "hit": False, "executed": True}}),
        (2, {0: {"dest": "cases", "entry": {"rank": 2}, "rows": [{"rank": 2}], "index_entry": {"rank": 2}, "hit": False, "executed": True}}),
    ]
    fake_dist = SimpleNamespace(
        all_gather_object=lambda out, _obj, group=None: out.__setitem__(slice(None), gathered_payloads)
    )
    rt = SimpleNamespace(dist=fake_dist)
    cases_out, blocked, diag, obs, idx_entries, hits, executed, is_writer = (
        campaign_runner._merge_world_case_records({}, plan_case_count=1, rank=0, world_size=4, runtime=rt)
    )
    assert is_writer is True
    assert blocked == [] and diag == []
    assert hits == 0 and executed == 1
    assert cases_out == [{"rank": 2}]
    assert obs == [{"rank": 2}]
    assert idx_entries == [{"rank": 2}]
