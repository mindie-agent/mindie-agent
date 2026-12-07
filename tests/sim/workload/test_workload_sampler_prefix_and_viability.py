# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import ast
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.ir.feature_plan import (
    CaptureBoundaryPolicy,
    CaptureBucketSet,
    EngineFeatureEssenceIR,
)
from mindie_agent.sim.ir.workload_distribution import (
    CacheOwnershipSpec,
    PrefixLevelSpec,
    PrefixLineage,
    PrefixWorkingSetSpec,
    RecurrentStateSnapshot,
    SessionTurnTemplate,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.workload import prefix_cache, sampler, viability
from mindie_agent.sim.workload.dataset_loader import (
    load_builtin_workload_profile,
    load_user_workload_dataset,
)
from mindie_agent.sim.workload.prefix_cache import PrefixCacheModel
from mindie_agent.sim.workload.sampler import (
    expected_decode_visits,
    sample_arrival_stream,
    sample_prefill_snapshot,
    sample_steady_decode_snapshot,
)
from mindie_agent.sim.workload.viability import evaluate_feature_production_viability

pytestmark = pytest.mark.tier0


def _bucket(bucket_id, weight, prompt, output, **kwargs):
    return WorkloadQuantileBucket(bucket_id, weight, (SessionTurnTemplate(0, prompt, output),), **kwargs)


def _lineage(*hashes, page_size=128):
    return PrefixLineage(hashes, page_size, "model+adapter", "position", len(hashes) * page_size)


def _owner(*, capacity=2, **kwargs):
    return replace(CacheOwnershipSpec("colocated", 0, 0, (0,), (0, 8), "tp", capacity, 128), **kwargs)


@pytest.mark.parametrize("policy,history,expected", [
    ("append", "unbounded", (128, 180, 218)),
    ("sliding_window", 170, (128, 170, 170)),
    ("reset", "unbounded", (128, 32, 8)),
])
def test_joint_session_context_and_prefix_lineage(policy, history, expected):
    turns = (
        SessionTurnTemplate(0, 128, 20, shared_prefix_group="system"),
        SessionTurnTemplate(1, 32, 30, 10, "tool_return", "system"),
        SessionTurnTemplate(2, 8, 40, 5),
    )
    tree = PrefixWorkingSetSpec((PrefixLevelSpec("system", 64, 1), PrefixLevelSpec("tool", 64, 1)))
    bucket = WorkloadQuantileBucket("joint", 1.0, turns, policy, history, tree, arrival_delta_ms=3)
    arrivals = sample_arrival_stream(WorkloadDistributionSpec(buckets=(bucket,)), max_model_len=1024)
    assert [(row.view.q_len, row.osl_tokens, row.turn_index) for row in arrivals] == list(
        zip(expected, (20, 30, 40), (0, 1, 2), strict=True)
    )
    assert [row.arrival_ms for row in arrivals] == [3, 13, 18]
    assert arrivals[1].event_kind == "tool_return"
    assert all(row.session_id == arrivals[0].session_id for row in arrivals)
    assert len(arrivals[0].prefix_lineage.block_hashes) == 1
    expected_second_hashes = arrivals[0].prefix_lineage.block_hashes if policy == "append" else ()
    assert arrivals[1].prefix_lineage.block_hashes == expected_second_hashes
    assert arrivals[1].prefix_lineage.parent_request_id == (
        "" if policy == "reset" else arrivals[0].view.request_id
    )
    assert arrivals[2].prefix_lineage.block_hashes == ()
    assert arrivals[2].view.prefix_cache_key == ""


def test_shared_ancestors_deduplicate_and_private_prefix_is_never_synthesized():
    tree = PrefixWorkingSetSpec((
        PrefixLevelSpec("system", 128, 1),
        PrefixLevelSpec("document", 128, 8, 1.1),
        PrefixLevelSpec("history", 128, 1, reuse_scope="session"),
    ))
    public = WorkloadQuantileBucket("public", .5, (SessionTurnTemplate(0, 384, 2, shared_prefix_group="system"),),
                                    prefix_working_set=tree, arrival_batch_size=8)
    private = replace(public, bucket_id="private", session_turns=(SessionTurnTemplate(0, 384, 1000),),
                      prefix_working_set=PrefixWorkingSetSpec(), arrival_batch_size=2)
    spec = WorkloadDistributionSpec(buckets=(public, private), seed=112)
    rng_state = random.getstate()
    arrivals = sample_arrival_stream(spec, max_model_len=2048)
    assert arrivals == sample_arrival_stream(spec, max_model_len=2048, seed=112)
    assert arrivals != sample_arrival_stream(spec, max_model_len=2048, seed=321)
    assert random.getstate() == rng_state
    lineages = [row.prefix_lineage for row in arrivals if row.bucket_id == "public"]
    assert len({lineage.block_hashes[0] for lineage in lineages}) == 1
    assert len({lineage.block_hashes[1] for lineage in lineages}) > 1
    assert len({lineage.block_hashes[2] for lineage in lineages}) == len(lineages)
    assert all(not row.prefix_lineage.block_hashes for row in arrivals if row.bucket_id == "private")
    counts = Counter(row.bucket_id for row in sample_arrival_stream(spec, max_model_len=2048, session_count=800))
    assert 340 <= counts["public"] <= 460


def test_arrivals_merge_overlapping_batches_and_keep_dataset_order(tmp_path):
    first = WorkloadQuantileBucket("first", .8, (SessionTurnTemplate(0, 5, 2), SessionTurnTemplate(1, 6, 3, 50)),
                                   arrival_delta_ms=3, arrival_batch_size=2, arrival_batch_id="batch-a")
    second = _bucket("second", .2, 8, 45, arrival_delta_ms=1, arrival_batch_id="batch-b")
    samples = sample_arrival_stream(WorkloadDistributionSpec(buckets=(first, second)), max_model_len=128)
    assert [(row.arrival_ms, row.session_id, row.turn_index, row.arrival_weight) for row in samples] == [
        (3, "s0", 0, .8), (3, "s1", 0, .8), (4, "s2", 0, .2), (53, "s0", 1, .8), (53, "s1", 1, .8),
    ]
    assert [row.arrival_batch_id for row in samples] == ["batch-a", "batch-a", "batch-b", "batch-a", "batch-a"]
    trace = tmp_path / "trace.csv"
    trace.write_text("isl_tokens,osl_tokens,arrival_delta_ms\n10,90,1\n30,1,2\n20,10,3\n", encoding="utf-8")
    spec, _ = load_user_workload_dataset(trace)
    rows = sample_arrival_stream(spec, max_model_len=128, session_count=4)
    assert [(row.arrival_ms, row.view.prompt_tokens, row.osl_tokens) for row in rows] == [
        (1, 10, 90), (3, 30, 1), (6, 20, 10), (7, 10, 90),
    ]


def test_zero_output_admission_truncation_and_empty_decode_population():
    spec = WorkloadDistributionSpec(buckets=(
        _bucket("zero", .4, 4, 0), _bucket("one", .3, 5, 1), _bucket("truncated", .3, 9, 90),
    ))
    rows = sample_arrival_stream(spec, max_model_len=10)
    assert [row.effective_osl_tokens for row in rows] == [0, 1, 1]
    assert [row.view.samples for row in rows] == [False, True, True]
    assert sample_steady_decode_snapshot(spec, max_model_len=10) == ()
    assert len(sample_steady_decode_snapshot(spec, max_model_len=10, prefill_commit_tokens=0)) == 5
    rejected = replace(spec, admission_policy="reject")
    assert [row.bucket_id for row in sample_arrival_stream(rejected, max_model_len=10)] == ["zero", "one"]
    assert sample_steady_decode_snapshot(rejected, max_model_len=10) == ()
    assert len(sample_prefill_snapshot(spec, max_model_len=10)) == 3
    two_turns = WorkloadQuantileBucket("truncate-history", 1, (
        SessionTurnTemplate(0, 9, 90), SessionTurnTemplate(1, 1, 5),
    ))
    assert [row.view.prompt_tokens for row in sample_arrival_stream(replace(spec, buckets=(two_turns,)),
                                                                  max_model_len=10)] == [9, 10]
    oversized = WorkloadQuantileBucket("long", 1.0, (SessionTurnTemplate(0, 20000, 128),))
    trunc_rows = sample_arrival_stream(replace(spec, buckets=(oversized,)), max_model_len=8192)
    assert trunc_rows[0].view.prompt_tokens == 8192 and trunc_rows[0].effective_osl_tokens == 0
    reject_two = WorkloadQuantileBucket(
        "reject-leak", 1.0, (SessionTurnTemplate(0, 80, 30), SessionTurnTemplate(1, 5, 5)),
        history_policy="sliding_window", max_history_tokens=80,
    )
    rej_rows = sample_arrival_stream(replace(rejected, buckets=(reject_two,)), max_model_len=100)
    assert [row.view.prompt_tokens for row in rej_rows] == [5]


def test_stationary_weights_use_exact_conditional_acceptance_and_eos():
    probabilities = (.8, .975)
    assert [expected_decode_visits(left, probabilities) for left in (0, 1, 2, 4)] == pytest.approx(
        (0, 1, 1.2, 2.056)
    )
    spec = WorkloadDistributionSpec(buckets=(
        _bucket("two", .4, 15, 2, speculative_accept_probs=probabilities),
        _bucket("three", .3, 20, 3, speculative_accept_probs=probabilities),
        _bucket("five", .3, 36, 5, speculative_accept_probs=probabilities),
    ), seed=14)
    snapshot = sample_steady_decode_snapshot(spec, max_model_len=128)
    assert snapshot == sample_steady_decode_snapshot(spec, max_model_len=128)
    assert [sample.quantile for sample in snapshot] == [.10, .35, .65, .90, .98]
    assert [sample.arrival.bucket_id for sample in snapshot] == ["two", "three", "five", "five", "five"]
    normalizer = .4 + .3 * 1.2 + .3 * 2.056
    assert [sample.stationary_weight for sample in snapshot[:3]] == pytest.approx(
        [.4 / normalizer, .36 / normalizer, .6168 / normalizer]
    )
    for sample in snapshot:
        generated = sample.view.context - sample.view.prompt_tokens + 1
        assert sample.view.phase == "decode"
        assert sample.view.draft_advanced_tokens <= sample.arrival.effective_osl_tokens - generated
    assert snapshot[0].view.q_len == 1


@pytest.mark.parametrize("profile_id", ("agentx", "code_agent", "long_context_rag", "reasoning_r1", "sharegpt"))
def test_sealed_profiles_sample_without_rebuilding_the_joint_distribution(profile_id):
    spec = load_builtin_workload_profile(profile_id)
    arrivals = sample_arrival_stream(spec, max_model_len=1_000_000)
    assert len(arrivals) == sum(len(bucket.session_turns) * bucket.arrival_batch_size for bucket in spec.buckets)
    if profile_id in {"agentx", "code_agent", "long_context_rag"}:
        assert any(row.prefix_lineage.block_hashes for row in arrivals)
    else:
        assert all(not row.prefix_lineage.block_hashes for row in arrivals)
    assert len(sample_steady_decode_snapshot(spec, max_model_len=1_000_000)) == 5


@pytest.mark.parametrize("pattern,hits", [("ABC" * 6, 0), ("AABBCC" * 3, 9)])
def test_wl1_emergent_cache_hits(pattern, hits):
    model = PrefixCacheModel(_owner(), bytes_per_page=4096)
    for position, key in enumerate(pattern):
        admission = model.admit(str(position), _lineage(key), 128, now_ms=position)
        assert admission.leases[0].total_hbm_bytes == 4096
        model.release(str(position), now_ms=position)
    table = model.lease_table()
    assert table.hit_pages_per_rank == hits
    assert table.hit_rate == hits / 18
    assert table.generation > 0


@pytest.mark.parametrize("policy,evicted", [("lru", "B"), ("fifo", "A")])
def test_eviction_order_and_shared_page_pinning(policy, evicted):
    model = PrefixCacheModel(_owner(eviction_policy=policy))
    for key in "ABA":
        model.admit(key, _lineage(key), 128)
        model.release(key)
    result = model.admit("C", _lineage("C"), 128)
    assert [item.block_hash for item in result.evictions] == [evicted]
    model.admit("C-again", _lineage("C"), 128)
    model.release("C")
    other = "A" if evicted == "B" else "B"
    model.admit(other, _lineage(other), 128)
    generation = model.lease_table().generation
    rejected = model.admit("D", _lineage("D"), 128)
    assert rejected.rejection_reason == "insufficient_unpinned_capacity"
    assert model.lease_table().generation == generation
    assert model.lookup(_lineage("C"), 128).hit_pages == 1


def test_custody_isolated_across_pool_instance_and_replica_and_private_pages_release():
    custodies = [("colocated", 0, 0), ("colocated", 1, 0), ("colocated", 0, 1), ("pd_decode", 0, 0)]
    model = PrefixCacheModel(_owner(pool_id=pool, instance_id=instance, dp_replica=replica)
                             for pool, instance, replica in custodies)
    for custody in custodies:
        assert model.admit("shared", _lineage("A"), 128, custody=custody, now_ms=1).lookup.hit_pages == 0
        model.release("shared", custody=custody, now_ms=3)
        assert model.lookup(_lineage("A"), 128, custody=custody).hit_pages == 1
    first = custodies[0]
    for now_ms, request in enumerate(("private-1", "private-2"), start=4):
        admission = model.admit(request, _lineage(), 128, custody=first, now_ms=now_ms)
        assert admission.lookup.hit_pages == 0
        assert admission.leases[0].private_page_count == 1
        assert admission.lease_generation > admission.lookup.generation
        model.release(request, custody=first, now_ms=now_ms + 1)
    table = model.lease_table(custody=first, now_ms=7)
    assert table.page_time.active_page_ms_per_rank == 4
    assert table.page_time.inactive_page_ms_per_rank == 4
    assert table.page_time.resident_page_ms_per_rank == 8
    assert table.active_leases == ()
    assert table.inactive_shared_pages_per_rank == 1


def test_hybrid_checkpoint_custody_and_final_token_guard():
    owner = _owner(page_size_tokens=64, max_recurrent_snapshots_per_rank=1, recurrent_snapshot_hbm_bytes=1024)
    model = PrefixCacheModel(owner)
    prefix = _lineage("A", "B", page_size=64)
    requirement = (("hybrid-group", "mesh-a"),)
    assert model.admit("prefill", prefix, 128, recurrent_requirements=requirement).lookup.hit_pages == 0
    absent = model.lookup(prefix, 128, recurrent_requirements=requirement)
    assert (absent.hit_pages, absent.rejection_reason) == (0, "recurrent_snapshot_missing")
    snapshot = RecurrentStateSnapshot("terminal", "hybrid-group", "mesh-a", 128, 64, 512)
    assert model.store_recurrent_snapshot("prefill", snapshot).accepted
    assert model.lookup(prefix, 128, recurrent_requirements=requirement) == absent
    checkpoint = replace(snapshot, snapshot_key="before-final", token_boundary=127)
    assert model.store_recurrent_snapshot("prefill", checkpoint).evicted_snapshot_keys == ("terminal",)
    lookup = model.lookup(prefix, 128, recurrent_requirements=requirement)
    assert (lookup.hit_pages, lookup.first_replayed_token, lookup.recurrent_snapshots) == (2, 127, (checkpoint,))
    assert model.lookup(prefix, 128, recurrent_requirements=(("hybrid-group", "mesh-b"),)).hit_pages == 0
    assert model.lookup(prefix, 128, recurrent_requirements=(("another-group", "mesh-a"),)).hit_pages == 0
    assert model.lease_table().recurrent_snapshot_hbm_bytes_per_rank == 1024
    model.release("prefill")
    model.admit("evict", _lineage("X", "Y", page_size=64), 128)
    assert model.lease_table().recurrent_snapshots_per_rank == 0
    disabled = PrefixCacheModel(replace(owner, max_recurrent_snapshots_per_rank=0))
    disabled.admit("prefill", prefix, 128)
    assert disabled.store_recurrent_snapshot("prefill", checkpoint).rejection_reason == "capacity_zero"
    assert disabled.lookup(prefix, 128, recurrent_requirements=requirement).rejection_reason == (
        "recurrent_snapshot_capacity_zero"
    )


def test_handoff_conserves_sparse_destination_coverage_and_terminal_state():
    source = ("pd_prefill", 1, 0)
    dest = ("pd_decode", 2, 0)
    model = PrefixCacheModel((
        _owner(pool_id=source[0], instance_id=source[1], producer_ranks=(0, 1), capacity=3),
        _owner(pool_id=dest[0], instance_id=dest[1], producer_ranks=(2, 3)),
    ), bytes_per_page=4096)
    lineage = _lineage("A", "B")
    model.admit("full-hit", lineage, 256, hybrid=True, custody=source)
    model.admit("warm", lineage, 256, custody=dest)
    model.release("warm", custody=dest)
    full_hit = model.handoff("full-hit", source_custody=source, destination_custody=dest,
                             ssm_state_bytes=512, conv_ring_bytes=64)
    assert full_hit.demand.kv_transfer_bytes == 0
    assert full_hit.demand.mandatory_terminal_state_bytes == 576
    assert model.handoff("full-hit", source_custody=source, destination_custody=dest).rejection_reason == (
        "terminal_state_missing"
    )
    model.release("full-hit", custody=source)
    model.admit("partial-hit", lineage, 384, hybrid=True, custody=source)
    model.admit("evict", _lineage("C"), 128, custody=dest)
    result = model.handoff("partial-hit", source_custody=source, destination_custody=dest,
                           ssm_state_bytes=512, conv_ring_bytes=64)
    assert result.demand.kv_missing_page_spans == ((0, 1), (2, 3))
    assert result.demand.kv_transfer_bytes == 2 * 4096 * 2
    assert result.demand.mandatory_terminal_state_bytes == 576
    assert result.demand.kv_dest_materialized_spans == ((dest[0], 2, 1, 2), (dest[0], 3, 1, 2))
    assert result.demand.kv_source_available_spans == ((source[0], 0, 0, 3), (source[0], 1, 0, 3))
    uncovered = model.handoff("partial-hit", source_custody=source, destination_custody=dest, required_pages=4,
                              ssm_state_bytes=512, conv_ring_bytes=64)
    assert uncovered.demand is None and uncovered.uncovered_page_spans == ((3, 4),)
    model.release("partial-hit", custody=source)
    assert model.handoff("partial-hit", source_custody=source, destination_custody=dest).rejection_reason == (
        "source_not_pinned"
    )


def test_viability_uses_phase_geometry_and_physical_constraints():
    capture = CaptureBoundaryPolicy(mode="full", bucket_sets=(
        CaptureBucketSet("prompt", "tokens", (4096, 16384), padding="fixed_bucket_list"),
        CaptureBucketSet("decode", "requests", (8, 16, 32)),
    ))
    engine = EngineFeatureEssenceIR(capture=capture)
    prefill = evaluate_feature_production_viability(
        "capture", workload_mode="variable_length", phase="prefill", capture=engine,
        aclgraph_pad_waste_pct=45, graph_fallback_rate_pct=20, shape_variance_cv=.8,
    )
    assert prefill.viability == "fixed_length_benchmark_only"
    assert "capture_padding_waste" in prefill.reason and "capture_fallback_rate" in prefill.reason
    decode = evaluate_feature_production_viability(
        "capture", workload_mode="variable_length", phase="decode", capture=engine,
        aclgraph_pad_waste_pct=3, graph_fallback_rate_pct=0, shape_variance_cv=.8, hbm_headroom_bytes=2048,
    )
    assert decode.viability == "production_ready"
    constrained = evaluate_feature_production_viability(
        "test-feature", workload_mode="variable_length", phase="decode", capture=engine,
        moe_routing_skew=1.9, dcp_topk_recall=.97, hbm_headroom_bytes=0, hybrid_prefix_reuse=True,
    )
    assert constrained.viability == "conditional_variable_length"
    assert set(constrained.reason.split(", ")) == {
        "moe_routing_skew", "sparse_indexer_recall_below_floor", "hbm_headroom_exhausted",
        "hybrid_prefix_recurrent_snapshot_unavailable",
    }
    fixed = evaluate_feature_production_viability("capture", workload_mode="ideal_fixed", phase="decode")
    assert fixed.viability == "fixed_length_benchmark_only"
    model = PrefixCacheModel(_owner(max_recurrent_snapshots_per_rank=1, recurrent_snapshot_hbm_bytes=64))
    lineage = _lineage("A")
    model.admit("sample", lineage, 128)
    model.store_recurrent_snapshot("sample", RecurrentStateSnapshot("state", "group", "mesh", 127, 16, 48))
    lookup = model.lookup(lineage, 128, recurrent_requirements=(("group", "mesh"),))
    usable = evaluate_feature_production_viability(
        "hybrid-prefix", workload_mode="variable_length", phase="prefill", hybrid_prefix_reuse=True,
        prefix_lookup=lookup,
    )
    assert usable.viability == "production_ready"


def test_workload_modules_only_import_pure_l1_dependencies():
    allowed = ("mindie_agent.contracts.", "mindie_agent.sim.ir.", "mindie_agent.sim.schema.",
               "mindie_agent.sim.workload.")
    for module in (sampler, prefix_cache, viability):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0
                imports = [node.module]
            else:
                continue
            assert all(name.split(".")[0] in sys.stdlib_module_names or name.startswith(allowed)
                       for name in imports)


def test_prefix_cache_custody_preserves_snapshots_rejects_zero_bytes_and_bounds_hits():
    owner = _owner(capacity=4, max_recurrent_snapshots_per_rank=2, recurrent_snapshot_hbm_bytes=1024)
    model = PrefixCacheModel(owner, bytes_per_page=4096)
    lineage = _lineage("h0", "h1")
    r1 = model.admit("r1", lineage, 256, now_ms=0, hybrid=True, recurrent_requirements=(("gdn", "tp2"),))
    assert r1.rejection_reason is None and r1.leases
    zero_snap = RecurrentStateSnapshot("zero", "gdn", "tp2", 128, 0, 0)
    assert not model.store_recurrent_snapshot("r1", zero_snap).accepted
    valid_snap = RecurrentStateSnapshot("s1", "gdn", "tp2", 255, 256, 512)
    assert model.store_recurrent_snapshot("r1", valid_snap).accepted
    model.release("r1", now_ms=1)

    r2 = model.admit("r2", lineage, 256, now_ms=2, hybrid=True, recurrent_requirements=(("gdn", "tp4"),))
    assert r2.rejection_reason is None and r2.lookup.hit_pages == 0 and r2.evictions == ()
    model.release("r2", now_ms=3)

    r3 = model.lookup(lineage, 256, hybrid=True, recurrent_requirements=(("gdn", "tp2"),))
    assert r3.hit_pages == 2 and r3.first_replayed_token == 255 and len(r3.recurrent_snapshots) == 1

    zero_reuse = model.lookup(lineage, 256, final_replay_tokens=256)
    assert zero_reuse.hit_pages == 0 and zero_reuse.first_replayed_token == 0


def test_cache_ownership_to_prefix_cache_recurrent_snapshot_hbm_no_cap_squared():
    from mindie_agent.sim.catalog import load_model
    from mindie_agent.sim.catalog.cache_ownership import derive_cache_ownership_spec
    from mindie_agent.sim.schema.parallel import ParallelSpec

    model_spec = load_model("qwen3.8-flash-next")
    own = derive_cache_ownership_spec(
        model_spec, ParallelSpec(tp=2),
        capacity_pages_per_rank=64,
        max_recurrent_snapshots_per_rank=4,
    )
    assert own.recurrent_snapshot_hbm_bytes > 0
    cache = PrefixCacheModel(own)
    assert cache.lease_table().recurrent_snapshot_hbm_bytes_per_rank == own.recurrent_snapshot_hbm_bytes
    # Total resident snapshot bytes never exceed recurrent_snapshot_hbm_bytes
    budget_owner = _owner(capacity=4, max_recurrent_snapshots_per_rank=2, recurrent_snapshot_hbm_bytes=1024)
    budget_cache = PrefixCacheModel(budget_owner)
    lineage = _lineage("k0", "k1")
    budget_cache.admit("r1", lineage, 256, now_ms=0)
    assert budget_cache.store_recurrent_snapshot("r1", RecurrentStateSnapshot("s1", "gdn", "tp2", 128, 256, 512)).accepted
    admit2 = budget_cache.store_recurrent_snapshot("r1", RecurrentStateSnapshot("s2", "gdn", "tp2", 255, 256, 512))
    assert admit2.accepted and admit2.evicted_snapshot_keys == ("s1",)
    assert budget_cache.lease_table().recurrent_snapshots_per_rank == 1
    assert budget_cache.lease_table().recurrent_snapshot_hbm_bytes_per_rank == 1024
