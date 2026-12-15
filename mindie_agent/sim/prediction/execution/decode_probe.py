# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit decode windows and resident capacity for device-body probes.

[Role] Preserve actual KV progress, DP population and resource feasibility.
[Invariants] Verification rows are not accepted output tokens. A sample window
  is not an autoregressive trajectory. Capacity never replaces analytical cost
  or silently reduces the declared batch. Dummy graph rows own no request KV.
[Timeouts & Locks] O(layers + participants + sampled windows), no I/O or locks.
[Side-Effect Policy] Read-only input metadata; no device or request execution.
"""
from collections.abc import Callable, Iterable, Mapping
from typing import TypeVar

from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.execution.dispatch import cohorts
from mindie_agent.sim.prediction.graph import GraphPolicy, _check_geometry
from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
from mindie_agent.sim.prediction.sharding.routing import cohort_padded_tokens
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.workload import RequestView

_CaseField = TypeVar("_CaseField")
_SequenceCounts = Callable[[int | list[int] | tuple[int, ...], tuple[int, ...]], dict[int, int]]
_ProbeValue = (
    str | bool | int | list[int] | dict[int, int] | dict[int, str]
    | tuple[float, ...] | list[dict[str, int | float]] | list[dict[str, int | float | str]] | list[str]
)


def decode_windows(
    prompt_tokens: int, output_tokens: int, *, query_tokens: int = 1,
    output_offsets: Iterable[int] | None = None,
) -> tuple[dict[str, int], ...]:
    """Sample complete verification windows inside an explicit output horizon.

    ``generated_before`` is a declared cursor, not an acceptance estimate. For
    q=4 and output=3000 the final full window starts at cursor2996. No accepted
    token multiplier changes its four target rows. An actual replay should pass
    its observed cursors through ``output_offsets``.
    """
    if any(type(v) is not int or v < 1 for v in (prompt_tokens, output_tokens, query_tokens)):
        raise ValueError("decode_window_lengths_require_positive_integers")
    if query_tokens > output_tokens:
        raise ValueError("decode_query_exceeds_output_horizon")
    last = output_tokens - query_tokens
    unique_offsets: dict[int, None] = dict.fromkeys(
        (0, last // 2, last) if output_offsets is None else output_offsets)
    offsets = tuple(unique_offsets)
    if not offsets or any(type(v) is not int or not 0 <= v <= last for v in offsets):
        raise ValueError("decode_window_cursor_outside_output_horizon")
    return tuple({"generated_before": offset, "context": prompt_tokens + offset,
                  "tokens": query_tokens, "kv_length": prompt_tokens + offset + query_tokens}
                 for offset in offsets)


def _limiting_pair_key(pair: tuple[float, float]) -> tuple[float, float]:
    return pair[1] - pair[0], -pair[0]


def probe_capacity(
    case: Case | Mapping[str, _CaseField], *, context: int, tokens: int,
    sequences: int | list[int] | tuple[int, ...] = 1, phase: str = "decode",
    padded_idle: bool = False,
) -> dict[str, _ProbeValue]:
    """Price resident weights/cache without running or gating a target graph.

    Like target_graphs, scalar sequences means *each* member of the first EP/DP
    cohort. A vector explicitly retains idle peers. Other independent cohorts
    are not projected into a global request count. Per-stage capacity uses the
    limiting physical rank, including declared reserved pools and draft state.
    """
    case = parse_case(case)
    _check_geometry(phase, tokens, 1, context, "body")
    participants = cohorts(case.runtime.parallel, case.machine)[0]
    sequence_counts: _SequenceCounts = cohort_sequence_counts
    counts = sequence_counts(sequences, participants)
    if not padded_idle:
        from mindie_agent.sim.prediction.graph import graph_padded_idle
        padded_idle = graph_padded_idle(case, phase, counts)
    from mindie_agent.sim.prediction.execution.cohort_traffic import (
        synchronize_moe_allgather_cohort,
    )

    logical_views = {
        replica: tuple(
            RequestView.create(f"capacity{replica}:{i}", tokens, context, False, phase)
            for i in range(count))
        for replica, count in counts.items()
    }
    views, _ = synchronize_moe_allgather_cohort(
        case, phase, logical_views, pad_idle=padded_idle,
        default_context=context, prefix="capacity")
    selections = {r: GraphPolicy().select(group, case.runtime) if group else (None, "none")
                  for r, group in views.items()}
    graph_rows = {
        r: max(sum(v.q_len + v.draft_proposal_tokens for v in views[r]), bucket or 0)
        for r, (bucket, _) in selections.items()
    }
    padded = {r: cohort_padded_tokens((group,), case.runtime) for r, group in views.items()}
    # Body queries, not the case's potentially 126K prefill request, determine
    # live activation workspace. KV grows with valid contexts, not padding.
    memory = Memory(case, workspace_tokens=max(padded.values(), default=0))
    cache_query_tokens = 1 if phase == "prefill" else tokens
    cache = memory.cache_bytes(context + tokens, query_tokens=cache_query_tokens)
    receipt = memory.resident_memory_receipt(
        phase=phase,
        sequence_tokens=context + tokens,
        batch_per_dp=tuple(counts.get(r, 0) for r in range(case.runtime.parallel.dp)),
        query_tokens=tokens,
    )
    stage_die_pairs: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for die in receipt.dies:
        die_cache = float(
            die.kv_cache_allocated_bytes
            + die.index_cache_allocated_bytes
            + die.recurrent_state_bytes
            + die.draft_cache_bytes
            + die.staging_bytes
        )
        rep_i, stg_i = int(die.replica), int(die.stage)
        # Derive available cache headroom directly from the same DieResidentReceipt
        # so fixed resident terms (including C8 static scales) are never subtracted twice.
        fixed_non_cache = float(die.simultaneous_live_hbm_bytes) - die_cache
        die_cap = float(die.usable_hbm_bytes) - fixed_non_cache
        stage_die_pairs.setdefault((rep_i, stg_i), []).append((die_cache, die_cap))
    violations: list[dict[str, int | float | str]] = []
    rows: list[dict[str, int | float]] = []
    runtime = case.runtime
    weights: list[float] = memory.weights
    capacity: list[list[float]] = memory.capacity
    workspace: list[float] = memory.workspace
    if context + tokens > runtime.max_model_len:
        violations.append({"constraint": "max_model_len", "required": context + tokens,
                           "available": runtime.max_model_len})
    for replica, count in counts.items():
        for constraint, required_count, available_count in (
                ("max_num_seqs", count, runtime.max_num_seqs),
                ("max_num_batched_tokens", count * tokens, runtime.max_num_batched_tokens)):
            if required_count > available_count:
                violations.append({"constraint": constraint, "replica": replica,
                                   "required": required_count, "available": available_count})
        for stage, per_request in enumerate(cache):
            pairs = stage_die_pairs.get((replica, stage))
            if pairs:
                required, available = min(pairs, key=_limiting_pair_key)
            else:
                required = per_request * count
                available = capacity[replica][stage]
            resident = (weights[stage] + workspace[stage]
                        + memory.policy.reserved + required)
            row: dict[str, int | float] = {"replica": replica, "stage": stage, "sequences": count,
                   "cache_bytes": required, "cache_capacity_bytes": available,
                   "headroom_bytes": available - required,
                   "resident_bytes": resident,
                   "weights_bytes": weights[stage],
                   "workspace_bytes": workspace[stage],
                   "reserved_bytes": memory.policy.reserved}
            rows.append(row)
            if required > available:
                violations.append({"constraint": "resident_memory", "replica": replica,
                                   "stage": stage, "required": required, "available": available})
    return {"status": "outside_declared_capacity" if violations else "within_declared_capacity",
            "basis": "declared_resident_geometry_not_serving_admission",
            "padded_idle": bool(padded_idle),
            "context_tokens": context, "query_tokens_per_sequence": tokens,
            "kv_length": context + tokens, "sequences_by_replica": counts,
            "sequences_in_cohort": sum(counts.values()),
            "deployment_dp": runtime.parallel.dp,
            "participating_replicas": list(participants),
            "unprobed_replicas": [r for r in range(runtime.parallel.dp) if r not in counts],
            "padded_query_tokens_by_replica": padded,
            "graph_query_tokens_by_replica": graph_rows,
            "graph_replay_scope_by_replica": {r: scope for r, (_, scope) in selections.items()},
            "cache_bytes_per_sequence_stage": cache, "ranks": rows,
            "violations": violations,
            "assumptions": ["KV prefixes are private per request; ready prefix KV is not free memory",
                            "Workspace uses the maximum padded query rows in this cohort",
                            "Declared graph/runtime/communication reserves remain included",
                            "Analytical body execution remains available outside this capacity"]}
