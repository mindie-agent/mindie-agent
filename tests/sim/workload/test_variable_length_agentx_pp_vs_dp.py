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
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan, MemoryBindings
from mindie_agent.sim.ir.workload_distribution import CacheOwnershipSpec, PrefixLineage
from mindie_agent.sim.prediction.engine import Engine
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.sweep.workload_eval import (
    DECODE_QUANTILES,
    StratifiedWorkloadEvaluator,
    upper_tail_mean,
)
from mindie_agent.sim.workload.dataset_loader import load_builtin_workload_profile
from mindie_agent.sim.workload.prefix_cache import PrefixCacheModel
from mindie_agent.sim.workload.sampler import sample_arrival_stream, sample_steady_decode_snapshot

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _case(**parallel):
    return parse_case(compose_case(
        "qwen3-32b", "A5", layers=2, raw_eager=True, prompt_tokens=32, output_tokens=2, admission_mode=_PROBE, **parallel,
    ))


def test_agentx_sampling_keeps_order_and_five_decode_strata():
    distribution = load_builtin_workload_profile("agentx")
    ordered = sample_arrival_stream(distribution, max_model_len=131_072)
    assert [sample.arrival_ms for sample in ordered] == sorted(sample.arrival_ms for sample in ordered)
    assert len({sample.view.prompt_tokens for sample in ordered}) > 1
    samples = sample_steady_decode_snapshot(distribution, max_model_len=131_072)
    assert tuple(sample.quantile for sample in samples) == DECODE_QUANTILES
    assert upper_tail_mean((1.0, 2.0, 3.0), (0.9, 0.09, 0.01)) == pytest.approx(2.2)


def test_independent_ragged_dp_keeps_earlier_replica_completion():
    case = _case(dp=2, tp=1)
    evaluator = StratifiedWorkloadEvaluator(case, admission_mode=_PROBE)
    view = RequestView.create("short", 1, 32, True, "decode", draft_verify=False)
    long_views = tuple(replace(view, request_id=f"long:{index}", context=256) for index in range(8))
    plans = ((0, IterationPlan((view,))), (1, IterationPlan(long_views)))
    cohort = CohortIterationPlan("test", 0, plans, ((0, 0), (1, 1)))
    engine = Engine(())
    events = evaluator.submit(engine, cohort, MemoryBindings("placement", "initial"), {})
    engine.advance()
    completions = dict(events.replica_completions)
    assert completions[0].time < completions[1].time
    assert {commit.request_id for commit in events.request_commits} == {"short", *(item.request_id for item in long_views)}


@pytest.mark.parametrize(("dp", "tp"), [(2, 1), (1, 2)])
def test_mixed_iteration_uses_global_dies_and_shared_predecessors(dp, tp):
    evaluator = StratifiedWorkloadEvaluator(_case(dp=dp, tp=tp), admission_mode=_PROBE)
    plans = tuple((replica, IterationPlan((
        RequestView.create(f"prefill:{replica}", 8, 0, True, "prefill"),
        RequestView.create(f"decode:{replica}", 1, 32, True, "decode"),
    ))) for replica in range(dp))
    cohort = CohortIterationPlan("mixed", 0, plans, ((0, 4), (1, 5)))
    engine = Engine(())
    predecessor = engine.submit("prev", release=5.0)
    participant = engine.submit("participant", after=(predecessor,), latency=2.0)
    events = evaluator.submit(engine, cohort, MemoryBindings("placement", "initial"),
                              {0: participant}, predecessor_events=(predecessor,))
    engine.advance()
    assert predecessor.time == 5.0
    assert set(dict(events.replica_completions)) == set(range(dp))
    assert set(dict(events.rank_device_complete)) == {4, 5}
    assert {commit.request_id for commit in events.request_commits} == {
        view.request_id for _, plan in plans for view in plan.requests
    }
    assert all(commit.event.time > participant.time for commit in events.request_commits)
    assert all(event.time > participant.time for _, event in events.rank_device_complete)
    assert {"die:4:cube", "die:5:cube"} <= engine.resources.keys()


def test_stratified_probe_measures_canonical_pp():
    case = _case(dp=1, tp=1, pp=2)
    evaluator = StratifiedWorkloadEvaluator(case, admission_mode=_PROBE)
    view = RequestView.create("request", 1, 32, True, "decode", draft_verify=False)
    assert evaluator.measure(((0, (view,)),)) > 0


def test_hybrid_prefix_hit_fails_closed_without_aligned_snapshot():
    owner = CacheOwnershipSpec("colocated", 0, 0, (0,), (0, 8), "tp", 2, 128,
                               max_recurrent_snapshots_per_rank=1)
    lineage = PrefixLineage(("system-block",), 128, "model", "position", 128)
    cache = PrefixCacheModel(owner, bytes_per_page=4096)
    cache.admit("seed", lineage, 128)
    cache.release("seed")
    assert cache.lookup(lineage, 128).first_replayed_token == 127
    result = cache.lookup(lineage, 128, hybrid=True)
    assert result.rejection_reason == "recurrent_snapshot_missing"
    assert result.hit_pages == 0


@pytest.mark.case_timeout(45)
def test_agentx_chunk_skew_preserves_ep_participation_and_pipeline_transfers():
    arrivals = sample_arrival_stream(load_builtin_workload_profile("agentx"), max_model_len=131_072)
    short, long = arrivals[0], next(sample for sample in arrivals if sample.bucket_id == "long_session")
    # Exercise the same workload and chips under both placements. The crossover
    # depends on the admitted supply rates and is not a hardware invariant.
    options = dict(raw_eager=True, layers=2, prompt_tokens=32, output_tokens=2, tp=1, admission_mode=_PROBE)
    dp = parse_case(compose_case("qwen3-30b-a3b", "A5", dp=2, ep=2, **options))
    pp = parse_case(compose_case("qwen3-30b-a3b", "A5", pp=2, **options))
    pp = replace(pp, runtime=replace(pp.runtime, pp_microbatches=2))
    synchronized = StratifiedWorkloadEvaluator(dp, admission_mode=_PROBE)
    pipeline = StratifiedWorkloadEvaluator(pp, admission_mode=_PROBE)
    # Price two ready chunks from the ordered sessions, before and after one
    # rank reaches a longer prefill chunk while its peer has only a short suffix.
    left = replace(short.view, q_len=64, context=0, prefix_tokens=0, query_ranges=(), global_q_len=0)
    right = replace(long.view, q_len=64, context=0, prefix_tokens=0, query_ranges=(), global_q_len=0)
    skewed = replace(right, q_len=3072)
    for evaluator, balanced, ragged, cross_stage in (
        (synchronized, ((0, (left,)), (1, (right,))), ((0, (left,)), (1, (skewed,))), False),
        (pipeline, ((0, (left, right)),), ((0, (left, skewed)),), True),
    ):
        engine = Engine(())
        cohort = CohortIterationPlan(
            "agentx", 0, tuple((replica, IterationPlan(views)) for replica, views in ragged), ((0, 0), (1, 1)),
        )
        events = evaluator.submit(engine, cohort, MemoryBindings("placement", "initial"), {})
        engine.advance()
        completions = dict(events.rank_device_complete)
        assert set(completions) == {0, 1}
        assert len(events.replica_completions) == len(ragged)
        assert {commit.request_id for commit in events.request_commits} == {left.request_id, skewed.request_id}
        assert bool(events.stage_p2p_events) is cross_stage
        span = max(event.time for _, event in events.replica_completions)
        assert span > evaluator.measure(balanced)
        assert evaluator.measure(ragged) == pytest.approx(span)
