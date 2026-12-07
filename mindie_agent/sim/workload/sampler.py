# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Joint session sampling and finite-horizon decode renewal."""

from __future__ import annotations

import json
import math
import random
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import accumulate, cycle
from typing import NamedTuple

from mindie_agent.sim.ir.workload_distribution import (
    PrefixLevelSpec,
    PrefixLineage,
    SessionTurnTemplate,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.schema.workload_validation import validate_workload_distribution

__all__ = [
    "ArrivalSample", "DecodeSample", "expected_decode_visits", "sample_arrival_stream",
    "sample_prefill_snapshot", "sample_steady_decode_snapshot",
]


class ArrivalSample(NamedTuple):
    arrival_ms: float
    session_id: str
    turn_index: int
    view: RequestView
    prefix_lineage: PrefixLineage
    bucket_id: str
    arrival_weight: float
    osl_tokens: int
    effective_osl_tokens: int
    event_kind: str
    arrival_batch_id: str
    expert_load_profile: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class DecodeSample:
    arrival: ArrivalSample
    view: RequestView
    quantile: float
    expected_visits: float
    stationary_weight: float


@dataclass(frozen=True, slots=True)
class _ExpandedTurn:
    template: SessionTurnTemplate
    isl: int
    effective_osl: int
    admitted: bool
    dropped_history: bool


@dataclass(frozen=True, slots=True)
class _PrefixGeometry:
    page_size: int
    model_signature: str
    position_signature: str
    tenant_id: str


def _expand_turns(
    spec: WorkloadDistributionSpec, bucket: WorkloadQuantileBucket, max_model_len: int,
) -> Iterator[_ExpandedTurn]:
    previous_prompt = previous_output = 0
    for turn in bucket.session_turns:
        prompt = turn.isl_new_tokens
        if bucket.history_policy != "reset":
            prompt += previous_prompt + previous_output
        raw_prompt = prompt
        if bucket.history_policy == "sliding_window" and bucket.max_history_tokens != "unbounded":
            prompt = min(prompt, bucket.max_history_tokens)
        if spec.admission_policy == "reject":
            admitted = prompt + turn.osl_tokens <= max_model_len
            effective_osl = turn.osl_tokens if admitted else 0
        else:
            prompt = min(prompt, max_model_len)
            admitted = True
            effective_osl = min(turn.osl_tokens, max(0, max_model_len - prompt))
        yield _ExpandedTurn(turn, prompt, effective_osl, admitted, prompt < raw_prompt)
        if admitted:
            previous_prompt, previous_output = prompt, effective_osl


def _prefix_blocks(
    profile_id: str, turn: _ExpandedTurn, bucket: WorkloadQuantileBucket, session_id: str,
    geometry: _PrefixGeometry, rng: random.Random, items: dict[tuple[str, PrefixLevelSpec], int],
) -> tuple[str, ...]:
    if turn.dropped_history:
        return ()
    group = turn.template.shared_prefix_group
    if not group:
        has_explicit_group = any(t.shared_prefix_group for t in bucket.session_turns)
        if has_explicit_group or not bucket.prefix_working_set.tree_levels:
            return ()
        group = f"profile:{profile_id}"
    page_size = geometry.page_size
    levels = bucket.prefix_working_set.tree_levels or (PrefixLevelSpec("", turn.isl, 1),)
    remaining = turn.isl // page_size * page_size
    parts: list[tuple[str, str, int, int, int]] = []
    hashes: list[str] = []
    previous = b""
    filled = 0
    for level in levels:
        if not remaining:
            break
        scope = {"global": "", "tenant": geometry.tenant_id, "session": session_id}[level.reuse_scope]
        item_key = (group, level)
        if item_key not in items:
            if level.zipf_s:
                ranks: Sequence[int] = range(1, level.cardinality_m + 1)
                weights: list[float] = []
                for rank in ranks:
                    weight: float = rank ** -level.zipf_s
                    weights.append(weight)
                selected: list[int] = rng.choices(ranks, weights=weights)
                items[item_key] = selected[0]
            else:
                items[item_key] = rng.randint(1, level.cardinality_m)
        offset = 0
        while offset < level.token_length and remaining:
            length = min(page_size - filled, level.token_length - offset, remaining)
            parts.append((level.level_id, scope, items[item_key], offset, length))
            offset += length
            filled += length
            remaining -= length
            if filled == page_size:
                block = json.dumps((group, parts), separators=(",", ":")).encode()
                previous = sha256(previous + block).digest()
                hashes.append(previous.hex())
                parts.clear()
                filled = 0
    return tuple(hashes)


def _session(
    spec: WorkloadDistributionSpec, bucket: WorkloadQuantileBucket, session_id: str,
    start_ms: float, max_model_len: int, prefill_commit_tokens: int,
    geometry: _PrefixGeometry, rng: random.Random,
) -> Iterator[ArrivalSample]:
    arrival_ms = start_ms
    parent_request_id = ""
    items: dict[tuple[str, PrefixLevelSpec], int] = {}
    dropped_history = False
    for turn in _expand_turns(spec, bucket, max_model_len):
        template = turn.template
        arrival_ms += template.inter_turn_gap_ms
        dropped_history |= turn.dropped_history
        if not turn.admitted:
            continue
        request_id = f"{session_id}:{template.turn_index}"
        hashes = () if dropped_history else _prefix_blocks(spec.profile_id, turn, bucket, session_id, geometry, rng, items)
        lineage = PrefixLineage(
            hashes, geometry.page_size, geometry.model_signature, geometry.position_signature,
            len(hashes) * geometry.page_size, session_id, template.turn_index,
            "" if bucket.history_policy == "reset" else parent_request_id,
        )
        yield ArrivalSample(
            arrival_ms, session_id, template.turn_index,
            RequestView.create(
                request_id, turn.isl, 0, bool(prefill_commit_tokens and turn.effective_osl), "prefill",
                draft_verify=False, draft_prepare=False, prompt_tokens=turn.isl,
                prefix_cache_key=hashes[-1] if hashes else "",
            ),
            lineage, bucket.bucket_id, bucket.weight, template.osl_tokens, turn.effective_osl,
            template.event_kind, bucket.arrival_batch_id, bucket.expert_load_profile,
        )
        parent_request_id = request_id


def _validate_sampling(
    spec: WorkloadDistributionSpec, max_model_len: int, page_size_tokens: int, prefill_commit_tokens: int,
) -> None:
    validate_workload_distribution(spec)
    if min(max_model_len, page_size_tokens) <= 0 or prefill_commit_tokens < 0:
        raise ValueError("invalid_workload_sampling_geometry")


def sample_arrival_stream(
    spec: WorkloadDistributionSpec, *, max_model_len: int, session_count: int | None = None,
    seed: int | None = None, page_size_tokens: int = 128, prefill_commit_tokens: int = 1,
    model_adapter_signature: str = "", position_encoding_signature: str = "", tenant_id: str = "",
) -> tuple[ArrivalSample, ...]:
    """Replay one batch per declared bucket by default, or sample a specified session count.

    Ordered traces cycle in source order. Other distributions draw whole batches with
    probabilities adjusted to preserve per-session arrival weights. The final batch may
    be partial, and turns are merged on their timestamps.
    """
    _validate_sampling(spec, max_model_len, page_size_tokens, prefill_commit_tokens)
    rng = random.Random(spec.seed if seed is None else seed)
    geometry = _PrefixGeometry(page_size_tokens, model_adapter_signature, position_encoding_signature, tenant_id)
    ordered = session_count is None or spec.ordered_trace_ref or spec.source_kind == "user_dataset"
    remaining = sum(bucket.arrival_batch_size for bucket in spec.buckets) if session_count is None else session_count
    if remaining < 0:
        raise ValueError("invalid_workload_session_count")
    weights = tuple(accumulate(bucket.weight / bucket.arrival_batch_size for bucket in spec.buckets))
    buckets = cycle(spec.buckets)
    arrival_ms = 0.0
    next_session = 0
    arrivals: list[ArrivalSample] = []
    while remaining:
        bucket = next(buckets) if ordered else rng.choices(spec.buckets, cum_weights=weights)[0]
        arrival_ms += bucket.arrival_delta_ms
        batch_size = min(remaining, bucket.arrival_batch_size)
        for session_index in range(next_session, next_session + batch_size):
            arrivals.extend(_session(
                spec, bucket, f"s{session_index}", arrival_ms, max_model_len, prefill_commit_tokens, geometry, rng,
            ))
        next_session += batch_size
        remaining -= batch_size
    def arrival_time(sample: ArrivalSample) -> float:
        return sample.arrival_ms

    return tuple(sorted(arrivals, key=arrival_time))


def _commit_distribution(probabilities: tuple[float, ...]) -> tuple[float, ...]:
    return SpeculativeSpec(len(probabilities), probabilities, "conditional").acceptance_distribution()


def expected_decode_visits(remaining_tokens: int, speculative_accept_probs: tuple[float, ...] = ()) -> float:
    """Return the expected visits until EOS, starting after prefill commits."""
    if remaining_tokens <= 0 or not speculative_accept_probs:
        return float(max(0, remaining_tokens))
    commits = _commit_distribution(speculative_accept_probs)
    visits = [0.0]
    for remaining in range(1, remaining_tokens + 1):
        visits.append(1 + math.fsum(
            commits[advance - 1] * visits[remaining - advance]
            for advance in range(1, min(remaining, len(commits) + 1))
        ))
    return visits[-1]


def _quantiles(count: int) -> tuple[float, ...]:
    if count < 0:
        raise ValueError("invalid_workload_strata_count")
    if count == 5:
        return (.10, .35, .65, .90, .98)
    return tuple((index + .5) / count for index in range(count))


def _strata_indices(weights: tuple[float, ...], quantiles: tuple[float, ...]) -> Iterator[int]:
    cumulative = tuple(accumulate(weights))
    if cumulative:
        for quantile in quantiles:
            yield bisect_left(cumulative, quantile * cumulative[-1])


def _representative_turns(
    spec: WorkloadDistributionSpec, max_model_len: int, prefill_commit_tokens: int,
    geometry: _PrefixGeometry, rng: random.Random,
) -> tuple[ArrivalSample, ...]:
    def turn_lengths(turn: ArrivalSample) -> tuple[int, int]:
        return turn.view.prompt_tokens, turn.effective_osl_tokens

    return tuple(sorted(
        (turn for index, bucket in enumerate(spec.buckets) for turn in _session(
            spec, bucket, f"b{index}", 0.0, max_model_len, prefill_commit_tokens, geometry, rng,
        )),
        key=turn_lengths,
    ))


def sample_prefill_snapshot(
    spec: WorkloadDistributionSpec, *, max_model_len: int, k_prefill: int = 3,
    seed: int | None = None, page_size_tokens: int = 128, prefill_commit_tokens: int = 1,
    model_adapter_signature: str = "", position_encoding_signature: str = "", tenant_id: str = "",
) -> tuple[ArrivalSample, ...]:
    """Select admitted joint turns at arrival-weighted prompt length quantiles."""
    _validate_sampling(spec, max_model_len, page_size_tokens, prefill_commit_tokens)
    rng = random.Random(spec.seed if seed is None else seed)
    geometry = _PrefixGeometry(page_size_tokens, model_adapter_signature, position_encoding_signature, tenant_id)
    turns = _representative_turns(spec, max_model_len, prefill_commit_tokens, geometry, rng)
    return tuple(turns[index] for index in _strata_indices(
        tuple(turn.arrival_weight for turn in turns), _quantiles(k_prefill),
    ))


def _decode_view(
    arrival: ArrivalSample, request_id: str, remaining: int,
    probabilities: tuple[float, ...], rng: random.Random,
) -> RequestView:
    commits = _commit_distribution(probabilities)
    if not probabilities:
        state = rng.randint(1, remaining)
    else:
        occupancy = [0.0] * remaining + [1.0]
        for state in range(remaining, 0, -1):
            for advance, probability in enumerate(commits[:state - 1], 1):
                occupancy[state - advance] += occupancy[state] * probability
        state = rng.choices(range(1, remaining + 1), weights=occupancy[1:])[0]
    proposal = min(len(probabilities), state - 1)
    advanced = min(state, rng.choices(range(1, len(commits) + 1), weights=commits)[0])
    generated = arrival.effective_osl_tokens - state
    return replace(
        arrival.view, request_id=request_id, phase="decode", execution_mode="decode", semantic_phase="decode",
        context=arrival.view.prompt_tokens + max(0, generated - 1), q_len=1 + proposal,
        samples=True, draft_verify=bool(proposal), draft_proposal_tokens=proposal,
        draft_advanced_tokens=advanced, draft_accepted_tokens=advanced - 1,
    )


def sample_steady_decode_snapshot(
    spec: WorkloadDistributionSpec, *, max_model_len: int, k_decode: int = 5,
    seed: int | None = None, page_size_tokens: int = 128, prefill_commit_tokens: int = 1,
    model_adapter_signature: str = "", position_encoding_signature: str = "", tenant_id: str = "",
) -> tuple[DecodeSample, ...]:
    """Select joint turns by stationary visit mass, then sample an occupied decode state."""
    _validate_sampling(spec, max_model_len, page_size_tokens, prefill_commit_tokens)
    quantiles = _quantiles(k_decode)
    rng = random.Random(spec.seed if seed is None else seed)
    geometry = _PrefixGeometry(page_size_tokens, model_adapter_signature, position_encoding_signature, tenant_id)
    turns = _representative_turns(spec, max_model_len, prefill_commit_tokens, geometry, rng)
    active = tuple(turn for turn in turns if turn.effective_osl_tokens > prefill_commit_tokens)
    acceptance = {bucket.bucket_id: bucket.speculative_accept_probs for bucket in spec.buckets}
    remaining = tuple(turn.effective_osl_tokens - prefill_commit_tokens for turn in active)
    visits = tuple(expected_decode_visits(left, acceptance[turn.bucket_id])
                   for turn, left in zip(active, remaining, strict=True))
    masses = tuple(turn.arrival_weight * count for turn, count in zip(active, visits, strict=True))
    total = math.fsum(masses)
    if not total:
        return ()
    result: list[DecodeSample] = []
    for stratum, index in enumerate(_strata_indices(masses, quantiles)):
        turn = active[index]
        view = _decode_view(turn, f"decode:{stratum}:{turn.view.request_id}", remaining[index],
                            acceptance[turn.bucket_id], rng)
        result.append(DecodeSample(turn, view, quantiles[stratum], visits[index], masses[index] / total))
    return tuple(result)
