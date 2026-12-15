# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-rank HBM capacity and service lifecycle windows.

[Role] Project KV lifetimes against the allocation ledger, resolve draft
  geometry and select jointly feasible SLA candidates.
[Invariants] Capacity is checked against simultaneous per-rank occupancy,
  including delayed release and shared prefix ownership when configured.
[Timeouts & Locks] In-memory projections and finite concurrency searches.
[Side-Effect Policy] Cases and allocation ledgers are read-only. Baseline gain
  calculation updates the supplied result rows.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TypedDict, TypeVar

from mindie_agent.sim.schema.json_wire import JsonTree, wire_array, wire_mapping, wire_number
from mindie_agent.sim.schema.memory import ResidentMemoryReceipt
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.workload import (
    RequestView,
    resolve_prefix_split,
)
from mindie_agent.sim.schema.workload import (
    _prefill_step_token_budget as _token_budget,
)

from ..capacity import Memory
from ..structure import parse_case
from .peaks import (
    DEFAULT_CONTEXT,
    DEFAULT_OUTPUT_BUDGET,
    _integer,
    _number,
    scale_case_hardware,
)

HBM_BYTES_PRECISION_DIGITS = 3
HBM_UTILIZATION_PRECISION_DIGITS = 9


def _hbm_fit_tolerance(supply: float) -> float:
    return max(1e-9, abs(supply) * 1e-12)


def _prefill_step_token_budget(case: CaseSpec) -> int:
    """Effective per-step prefill token ceiling honoring both batch and input budgets."""
    return _token_budget(case.runtime.max_num_batched_tokens, case.runtime.max_num_input_tokens)


def _workspace_tokens_for_window(
    case: CaseSpec, *, phase: str, q_tokens: int, sequences: int,
) -> int:
    """Compute peak single-step activation workspace tokens for one capacity window."""
    raw_tokens = max(1, int(sequences) * max(1, int(q_tokens)))
    if phase == "prefill" and bool(case.runtime.enable_chunked_prefill):
        return min(raw_tokens, _prefill_step_token_budget(case))
    return raw_tokens


class _StageRankCapacity(TypedDict):
    replica: int
    stage: int
    rank: int
    basis: str
    capacity_bytes: float
    fixed_bytes: float
    external_held_bytes: float
    supply_bytes: float
    workspace_bytes: float
    fixed_allocations: dict[str, float]
    hbm_bytes_per_die: float


class _StageRankWindow(_StageRankCapacity):
    active_kv_bytes: float
    retiring_kv_bytes: float
    batch_wave_kv_bytes: float
    wave_retiring_kv_bytes: float
    staging_bytes: float
    peak_kv_bytes: float
    headroom_bytes: float
    active_headroom_bytes: float
    used_bytes: float
    hbm_utilization_ratio: float


class CapacityTotals(TypedDict):
    supply_bytes: float
    workspace_bytes: float
    active_kv_bytes: float
    retiring_kv_bytes: float
    peak_bytes: float
    headroom_bytes: float
    fits: bool


def _stage_rank_capacity_facts(memory: Memory) -> list[_StageRankCapacity]:
    """Read the T08 per-rank supply from ``rank_capacity_plans``/``to_dict``.

    ``headroom_bytes`` is the AllocationPlan supply after resident weights,
    workspace, temporary representation, reserves and any live selected/shared/
    grant allocations.  It is therefore the same bound the T08 admission ledger
    checks, not a second private allocator.
    """
    case, p = memory.case, memory.case.runtime.parallel
    placement = case.machine.validate_placement(p)
    dp_inner = int(p.dp)
    ext_dp = max(1, int(p.external_dp or 1))
    util = float(case.runtime.gpu_memory_utilization)
    rows: list[_StageRankCapacity] = []
    for ext_idx in range(ext_dp):
        for replica in range(dp_inner):
            physical = memory.physical_usage(replica)["hbm_bytes_per_stage_rank"]
            phys_replica = ext_idx * dp_inner + replica
            for stage in range(int(p.pp)):
                stage_ranks = placement.stage_ranks(phys_replica, stage)
                for rank, plan in enumerate(memory.rank_capacity_plans(
                        replica, stage, include_cache=False)):
                    report = plan.to_dict()
                    allocations = {
                        str(item["name"]): wire_number(item["bytes"], "allocation_bytes_invalid")
                        for raw in wire_array(report["allocations"], "allocations_invalid")
                        for item in (wire_mapping(raw, "allocation_invalid"),)
                    }
                    in_plan = (allocations.get("selected_plan", 0.0)
                               + allocations.get("shared_pages", 0.0)
                               + allocations.get("grants", 0.0)
                               + allocations.get("grant_readers", 0.0))
                    occupied = (float(physical[stage][rank])
                                if ext_idx == 0 and rank < len(physical[stage]) else 0.0)
                    external_held = max(0.0, occupied - in_plan)
                    fixed_bytes = wire_number(report["peak_bytes"], "allocation_peak_invalid")
                    die_hbm = (
                        float(placement.die_for_rank(stage_ranks[rank]).hbm_bytes)
                        if rank < len(stage_ranks) else 0.0
                    )
                    if ext_idx == 0:
                        cap_bytes = plan.capacity_bytes.value_or(0.0)
                        headroom = cap_bytes - fixed_bytes if plan.capacity_bytes.present else 0.0
                    else:
                        cap_bytes = die_hbm * util
                        headroom = cap_bytes - fixed_bytes
                    rows.append({
                        "replica": phys_replica, "stage": stage, "rank": rank,
                        "basis": str(report.get("basis", "per_rank_stage_physical_allocations")),
                        "capacity_bytes": cap_bytes,
                        "fixed_bytes": fixed_bytes,
                        "external_held_bytes": round(external_held, HBM_BYTES_PRECISION_DIGITS),
                        "supply_bytes": round(headroom - external_held, HBM_BYTES_PRECISION_DIGITS),
                        "workspace_bytes": allocations.get("activation_workspace", 0.0),
                        "fixed_allocations": allocations,
                        "hbm_bytes_per_die": die_hbm,
                    })
    return rows


class CapacityWindow(CapacityTotals):
    schema: str
    phase: str
    context_tokens: int
    query_tokens_per_sequence: int
    emitted_tokens_per_sequence: float
    output_budget: int
    sequences: int
    async_scheduling: bool
    hbm_capacity_scale: float
    window: dict[str, int]
    fixed_bytes: float
    external_held_bytes: float
    weight_bytes_per_die: float
    batch_wave_kv_bytes: float
    wave_retiring_kv_bytes: float
    staging_bytes: float
    active_headroom_bytes: float
    stages: list[dict[str, float]]
    stage_rank: list[_StageRankWindow]


def capacity_window(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode",
    context: int = DEFAULT_CONTEXT,
    tokens_per_seq: int = 1, sequences: int = 1,
    output_budget: int = DEFAULT_OUTPUT_BUDGET,
    emitted_tokens_per_seq: float | None = None, async_scheduling: bool | None = None,
    hbm_capacity_scale: float = 1.0, memory: Memory | None = None,
) -> CapacityWindow:
    """Project one candidate B onto T08's per-rank supply and the real KV windows.

    The returned record binds the stage context/query/emitted facts used by the
    latency, SLA, capacity, counterfactual, advise, guardrail, topology and PD
    consumers.  ``supply_bytes`` is already net of weights, workspace and fixed
    reserve; ``active_kv_bytes`` is the executing window, ``retiring_kv_bytes``
    the delayed-release hold, and ``peak_bytes`` the largest simultaneous
    occupancy.  ``active_headroom_bytes`` is retained only as an explicitly
    labelled active-window value, never as the complete-service headroom.
    """
    if phase not in {"decode", "prefill"}:
        raise ValueError(f"capacity_window_phase_invalid:{phase}")
    if isinstance(context, bool) or not isinstance(context, int) or context < 0:
        raise ValueError(f"capacity_window_context_invalid:{context}")
    if isinstance(tokens_per_seq, bool) or not isinstance(tokens_per_seq, int) or tokens_per_seq < 1:
        raise ValueError(f"capacity_window_tokens_per_seq_invalid:{tokens_per_seq}")
    if isinstance(sequences, bool) or not isinstance(sequences, int) or sequences < 1:
        raise ValueError(f"capacity_window_sequences_invalid:{sequences}")
    if isinstance(output_budget, bool) or not isinstance(output_budget, int) or output_budget < 0:
        raise ValueError(f"capacity_window_output_budget_invalid:{output_budget}")
    base_case = case if isinstance(case, CaseSpec) else parse_case(case)
    if async_scheduling is not None:
        base_case = replace(base_case, runtime=replace(
            base_case.runtime, async_scheduling=bool(async_scheduling)))
    scaled = (scale_case_hardware(base_case, hbm_capacity_scale=hbm_capacity_scale)
              if hbm_capacity_scale != 1.0 else base_case)
    q_tokens, b = max(1, int(tokens_per_seq)), int(sequences)
    workspace_tokens = _workspace_tokens_for_window(scaled, phase=phase, q_tokens=q_tokens, sequences=b)
    ledger = memory if memory is not None else Memory(scaled, workspace_tokens=workspace_tokens)
    if memory is not None and memory.case != scaled:
        raise ValueError("capacity_window_ledger_case_mismatch")
    prefill = phase == "prefill"
    output_eff = 0 if prefill else max(0, int(output_budget))
    if prefill:
        emit_tokens = float(q_tokens)
        delayed_steps = 0
        lookahead_tokens = 0
        steps_per_wave = 1
        retiring_waves = 0
        staggered_delayed_b = 0
        wave_delayed_b = 0
        active_tokens = context + q_tokens
        retiring_tokens = active_tokens
        wave_tokens = active_tokens
    else:
        emit_tokens = (float(q_tokens) if emitted_tokens_per_seq is None
                       else max(1e-6, float(emitted_tokens_per_seq)))
        delayed_steps = max(0, int(ledger.async_delayed_release_steps))
        raw_lookahead = max(0, int(ledger.async_in_flight_lookahead_steps)) * q_tokens
        max_span_tokens = max(q_tokens, output_eff)
        lookahead_tokens = min(raw_lookahead, max(0, max_span_tokens - q_tokens))
        steps_per_wave = max(1, math.ceil(max(1, output_eff) / emit_tokens))
        retiring_waves = (max(1, math.ceil(delayed_steps / steps_per_wave))
                          if delayed_steps > 0 else 0)
        active_tokens = max(1, context + max_span_tokens)
        retiring_tokens = max(1, context + max_span_tokens)
        wave_tokens = max(1, context + min(
            max_span_tokens, max(1, delayed_steps) * q_tokens + lookahead_tokens))
        staggered_delayed_b = 0
        wave_delayed_b = 0
        if b >= 2 and delayed_steps > 0 and output_eff > 0:
            staggered_delayed_b = max(1, math.ceil(b * delayed_steps / steps_per_wave))
            wave_delayed_b = retiring_waves * b
    rows = _capacity_window_rank_rows(
        scaled, ledger, phase, context, q_tokens, b, delayed_steps,
        active_tokens, retiring_tokens, wave_tokens,
        staggered_delayed_b, wave_delayed_b)
    stages: list[dict[str, float]] = []
    for stage_index in range(int(scaled.runtime.parallel.pp)):
        stage_rows = [row for row in rows if int(row["stage"]) == stage_index]
        if not stage_rows:
            continue
        active = max(float(row["active_kv_bytes"]) for row in stage_rows)
        retiring = max(float(row["retiring_kv_bytes"]) for row in stage_rows)
        batch_wave = max(float(row["batch_wave_kv_bytes"]) for row in stage_rows)
        wave_retiring = max(float(row["wave_retiring_kv_bytes"]) for row in stage_rows)
        staging = max(float(row["staging_bytes"]) for row in stage_rows)
        peak = max(float(row["peak_kv_bytes"]) for row in stage_rows)
        supply = min(float(row["supply_bytes"]) for row in stage_rows)
        headroom = min(float(row["headroom_bytes"]) for row in stage_rows)
        stages.append({
            "stage": stage_index,
            "supply_bytes": round(supply, HBM_BYTES_PRECISION_DIGITS),
            "capacity_bytes": round(max(float(row["capacity_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "fixed_bytes": round(max(float(row["fixed_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "external_held_bytes": round(max(float(row["external_held_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "workspace_bytes": round(max(float(row["workspace_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "active_kv_bytes": round(active, HBM_BYTES_PRECISION_DIGITS),
            "retiring_kv_bytes": round(retiring, HBM_BYTES_PRECISION_DIGITS),
            "batch_wave_kv_bytes": round(batch_wave, HBM_BYTES_PRECISION_DIGITS),
            "wave_retiring_kv_bytes": round(wave_retiring, HBM_BYTES_PRECISION_DIGITS),
            "staging_bytes": round(staging, HBM_BYTES_PRECISION_DIGITS),
            "peak_bytes": round(peak, HBM_BYTES_PRECISION_DIGITS),
            "used_bytes": round(max(float(row["used_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "headroom_bytes": round(headroom, HBM_BYTES_PRECISION_DIGITS),
            "active_headroom_bytes": round(min(float(row["active_headroom_bytes"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "hbm_bytes_per_die": round(min(float(row["hbm_bytes_per_die"]) for row in stage_rows), HBM_BYTES_PRECISION_DIGITS),
            "hbm_utilization_ratio": round(max(float(row["hbm_utilization_ratio"]) for row in stage_rows), HBM_UTILIZATION_PRECISION_DIGITS),
        })
    fits = bool(rows) and all(float(row["peak_kv_bytes"]) <=
                              float(row["supply_bytes"]) + _hbm_fit_tolerance(float(row["supply_bytes"]))
                              for row in rows)
    return {
        "schema": "mindie-sim.capacity-window/1",
        "phase": phase, "context_tokens": int(context),
        "query_tokens_per_sequence": q_tokens, "emitted_tokens_per_sequence": emit_tokens,
        "output_budget": int(output_budget), "sequences": b,
        "async_scheduling": bool(scaled.runtime.async_scheduling),
        "hbm_capacity_scale": float(hbm_capacity_scale),
        "window": {
            "active_tokens_per_sequence": int(active_tokens),
            "retiring_tokens_per_sequence": int(retiring_tokens),
            "wave_tokens_per_sequence": int(wave_tokens),
            "lookahead_tokens": int(lookahead_tokens),
            "delayed_release_steps": int(delayed_steps),
            "steps_per_wave": int(steps_per_wave),
            "retiring_waves": int(retiring_waves),
            "staggered_delayed_sequences": int(staggered_delayed_b),
            "wave_delayed_sequences": int(wave_delayed_b),
        },
        "supply_bytes": round(min((float(row["supply_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "fixed_bytes": round(max((float(row["fixed_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "external_held_bytes": round(max((float(row["external_held_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "workspace_bytes": round(max((float(row["workspace_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "weight_bytes_per_die": round(max((
            float(row["fixed_allocations"].get("weights", 0.0)) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "active_kv_bytes": round(max((float(row["active_kv_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "retiring_kv_bytes": round(max((float(row["retiring_kv_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "batch_wave_kv_bytes": round(max((float(row["batch_wave_kv_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "wave_retiring_kv_bytes": round(max((float(row["wave_retiring_kv_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "staging_bytes": round(max((float(row["staging_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "peak_bytes": round(max((float(row["peak_kv_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "headroom_bytes": round(min((float(row["headroom_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "active_headroom_bytes": round(min((float(row["active_headroom_bytes"]) for row in rows), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "stages": stages, "stage_rank": rows, "fits": fits,
    }


def _window_request_views(
    scaled: CaseSpec,
    sequences: int,
    tokens: int,
    *,
    phase: str,
    context: int,
    q_tokens: int,
    id_prefix: str,
    start_offset: int = 0,
) -> tuple[RequestView, ...]:
    """Build per-sequence ``RequestView`` objects preserving workload prefix keys."""
    if sequences <= 0:
        return ()
    if phase == "decode":
        seq_q = max(1, int(q_tokens))
        seq_ctx = max(0, int(tokens) - seq_q)
    else:
        seq_q = max(1, int(tokens) - int(context))
        seq_ctx = int(context)
    reqs = scaled.workload.requests
    views: list[RequestView] = []
    for index in range(int(sequences)):
        src = reqs[(int(start_offset) + index) % len(reqs)] if reqs else None
        if src is None:
            pfx_tok, pfx_key = 0, ""
        else:
            hits, _ = resolve_prefix_split(src.prompt_tokens, src.prefix_tokens)
            pfx_tok, pfx_key = min(hits, seq_ctx), src.prefix_cache_key
        views.append(RequestView.create(
            request_id=f"{id_prefix}{index}",
            q_len=seq_q,
            context=seq_ctx,
            samples=True,
            phase=phase,
            prefix_tokens=pfx_tok,
            prefix_cache_key=pfx_key,
        ))
    return tuple(views)


def _receipt_dynamic_by_rank(
    receipt: ResidentMemoryReceipt,
    *,
    include_staging: bool,
    c8_by_key: Mapping[tuple[int, int, int], float],
) -> dict[tuple[int, int, int], tuple[float, float]]:
    """Extract per-``(replica, stage, rank)`` projected ``(cache_bytes, staging_bytes)``."""
    out: dict[tuple[int, int, int], tuple[float, float]] = {}
    for die in receipt.dies:
        key = (int(die.replica), int(die.stage), int(die.rank))
        c8_b = c8_by_key.get(key, 0.0)
        cache_b = (
            max(0.0, float(die.kv_cache_allocated_bytes) - c8_b)
            + float(die.index_cache_allocated_bytes)
            + float(die.recurrent_state_bytes)
            + float(die.draft_cache_bytes)
        )
        staging_b = float(die.staging_bytes) if include_staging else 0.0
        out[key] = (cache_b, staging_b)
    return out


def _capacity_window_rank_rows(
    scaled: CaseSpec, ledger: Memory, phase: str, context: int, q_tokens: int,
    b: int, delayed_steps: int, active_tokens: int, retiring_tokens: int,
    wave_tokens: int, staggered_delayed_b: int, wave_delayed_b: int,
) -> list[_StageRankWindow]:
    rows = _stage_rank_capacity_facts(ledger)
    dp_inner = max(1, int(scaled.runtime.parallel.dp))
    c8_by_key = {
        (int(row["replica"]) % dp_inner, int(row["stage"]), int(row["rank"])): float(
            row["fixed_allocations"].get("c8_static_channel_scale", 0.0)
        )
        for row in rows
    }
    include_staging = ledger.kvc_hbm_ratio < 1.0
    shared_prefix = scaled.runtime.prefix_cache_mode == "shared"
    zero_map: dict[tuple[int, int, int], tuple[float, float]] = {}

    def _project_views(views: tuple[RequestView, ...]) -> dict[tuple[int, int, int], tuple[float, float]]:
        if not views:
            return zero_map
        return _receipt_dynamic_by_rank(
            ledger.resident_memory_receipt(phase=phase, request_views=views),
            include_staging=include_staging,
            c8_by_key=c8_by_key,
        )

    def _project_uniform(tokens: int, sequences: int) -> dict[tuple[int, int, int], tuple[float, float]]:
        if sequences <= 0:
            return zero_map
        width = q_tokens if phase == "decode" else None
        return _receipt_dynamic_by_rank(
            ledger.resident_memory_receipt(
                phase=phase, sequence_tokens=int(tokens),
                batch_per_dp=int(sequences), query_tokens=width,
            ),
            include_staging=include_staging,
            c8_by_key=c8_by_key,
        )

    if shared_prefix:
        act_views = _window_request_views(
            scaled, b, active_tokens, phase=phase, context=context,
            q_tokens=q_tokens, id_prefix="act", start_offset=0)
        act_map = _project_views(act_views)
        if delayed_steps > 0:
            ret_views = _window_request_views(
                scaled, staggered_delayed_b, retiring_tokens, phase=phase,
                context=context, q_tokens=q_tokens, id_prefix="ret",
                start_offset=b)
            wav_views = _window_request_views(
                scaled, b, wave_tokens, phase=phase, context=context,
                q_tokens=q_tokens, id_prefix="wav", start_offset=0)
            wret_views = _window_request_views(
                scaled, wave_delayed_b, retiring_tokens, phase=phase,
                context=context, q_tokens=q_tokens, id_prefix="wret",
                start_offset=b)
            ret_map = _project_views(ret_views)
            wav_map = _project_views(wav_views)
            wret_map = _project_views(wret_views)
            stag_union = _project_views(act_views + ret_views) if ret_views else act_map
            wave_union = _project_views(wav_views + wret_views) if wret_views else wav_map
        else:
            ret_map, wav_map, wret_map = zero_map, act_map, zero_map
            stag_union, wave_union = act_map, act_map
    else:
        act_map = _project_uniform(active_tokens, b)
        if delayed_steps > 0:
            ret_map = _project_uniform(retiring_tokens, staggered_delayed_b)
            wav_map = _project_uniform(wave_tokens, b)
            wret_map = _project_uniform(retiring_tokens, wave_delayed_b)
        else:
            ret_map, wav_map, wret_map = zero_map, act_map, zero_map
        stag_union, wave_union = None, None

    windows: list[_StageRankWindow] = []
    for row in rows:
        key = (int(row["replica"]) % dp_inner, int(row["stage"]), int(row["rank"]))
        active, active_stg = act_map.get(key, (0.0, 0.0))
        retiring, _ = ret_map.get(key, (0.0, 0.0))
        batch_wave, wave_stg = wav_map.get(key, (0.0, 0.0))
        wave_retiring, _ = wret_map.get(key, (0.0, 0.0))
        if stag_union is not None and wave_union is not None:
            stag_cache, _ = stag_union.get(key, (0.0, 0.0))
            wave_cache, _ = wave_union.get(key, (0.0, 0.0))
            stag_total = stag_cache + active_stg
            wave_total = wave_cache + wave_stg
        else:
            stag_total = active + retiring + active_stg
            wave_total = batch_wave + wave_retiring + wave_stg
        if wave_total > stag_total:
            peak, staging = wave_total, wave_stg
        else:
            peak, staging = stag_total, active_stg
        used = float(row["fixed_bytes"]) + float(row["external_held_bytes"]) + peak
        windows.append({
            **row,
            "active_kv_bytes": round(active, HBM_BYTES_PRECISION_DIGITS),
            "retiring_kv_bytes": round(retiring, HBM_BYTES_PRECISION_DIGITS),
            "batch_wave_kv_bytes": round(batch_wave, HBM_BYTES_PRECISION_DIGITS),
            "wave_retiring_kv_bytes": round(wave_retiring, HBM_BYTES_PRECISION_DIGITS),
            "staging_bytes": round(staging, HBM_BYTES_PRECISION_DIGITS),
            "peak_kv_bytes": round(peak, HBM_BYTES_PRECISION_DIGITS),
            "headroom_bytes": round(float(row["supply_bytes"]) - peak, HBM_BYTES_PRECISION_DIGITS),
            "active_headroom_bytes": round(float(row["supply_bytes"]) - active - active_stg, HBM_BYTES_PRECISION_DIGITS),
            "used_bytes": round(used, HBM_BYTES_PRECISION_DIGITS),
            "hbm_utilization_ratio": round(max(0.0, min(1.0, (
                used) / max(float(row["hbm_bytes_per_die"]), 1e-12))), HBM_UTILIZATION_PRECISION_DIGITS),
        })
    return windows


_RankBytes = tuple[float, float, float]
_CapacityProbe = tuple[bool, tuple[_RankBytes, ...]]


def _capacity_probe_bytes(window: CapacityWindow) -> tuple[_RankBytes, ...]:
    """Keep peak, supply and workspace from the same rank for each bound."""
    # Legacy aggregate windows omit per-rank rows.
    window_fields = window.keys()
    if "stage_rank" not in window_fields:
        fields = ("peak_bytes", "supply_bytes", "workspace_bytes")
        if any(field not in window_fields for field in fields):
            return ()
        return ((window["peak_bytes"], window["supply_bytes"], window["workspace_bytes"]),)
    rows = window["stage_rank"]
    fields = ("peak_kv_bytes", "supply_bytes", "workspace_bytes")
    if any(field not in row for row in rows for field in fields):
        return ()
    return tuple((row["peak_kv_bytes"], row["supply_bytes"], row["workspace_bytes"]) for row in rows)


def _vram_max_sequences_per_dp(
    case: CaseSpec, *, context: int, tokens_per_seq: int, output_budget: int,
    hbm_capacity_scale: float = 1.0, emitted_tokens_per_seq: float | None = None,
    async_scheduling: bool | None = None, phase: str = "decode",
    memory: Memory | None = None,
) -> int:
    """Solve max concurrent sequences per DP replica with the shared capacity window."""
    base_case = replace(case, runtime=replace(case.runtime, async_scheduling=bool(async_scheduling))) if async_scheduling is not None else case
    scaled = scale_case_hardware(base_case, hbm_capacity_scale=hbm_capacity_scale) if hbm_capacity_scale != 1.0 else base_case
    q_tokens = max(1, int(tokens_per_seq))
    step_budget = (
        _prefill_step_token_budget(scaled)
        if phase == "prefill"
        else max(1, int(scaled.runtime.max_num_batched_tokens))
    )
    chunkable = phase == "prefill" and bool(scaled.runtime.enable_chunked_prefill)
    rt_cap = (
        int(scaled.runtime.max_num_seqs)
        if chunkable
        else min(int(scaled.runtime.max_num_seqs), step_budget // q_tokens)
    )
    if rt_cap < 1:
        return 0

    cap_ws = _workspace_tokens_for_window(scaled, phase=phase, q_tokens=q_tokens, sequences=rt_cap)
    base_memory = (
        memory if (memory is not None and memory.case == scaled)
        else Memory(scaled, workspace_tokens=cap_ws)
    )
    memory_by_ws = {base_memory.workspace_tokens: base_memory}

    probes: dict[int, _CapacityProbe] = {}

    def probe(b: int) -> _CapacityProbe:
        cached = probes.get(b)
        if cached is not None:
            return cached
        expected_ws = _workspace_tokens_for_window(scaled, phase=phase, q_tokens=q_tokens, sequences=b)
        if expected_ws not in memory_by_ws:
            memory_by_ws[expected_ws] = base_memory.with_workspace_tokens(expected_ws)
        window = capacity_window(
            scaled, phase=phase, context=context, tokens_per_seq=q_tokens,
            sequences=b, output_budget=output_budget,
            emitted_tokens_per_seq=emitted_tokens_per_seq,
            async_scheduling=None, memory=memory_by_ws[expected_ws],
        )
        result = window["fits"], _capacity_probe_bytes(window)
        probes[b] = result
        return result

    def scan(lo: int, hi: int) -> int:
        return next((b for b in range(hi, lo - 1, -1) if probe(b)[0]), 0)

    def workspace_free_oom(facts: tuple[_RankBytes, ...]) -> bool:
        return any(peak > supply + workspace + _hbm_fit_tolerance(supply + workspace)
                   for peak, supply, workspace in facts)

    def search(lo: int, hi: int, low: _CapacityProbe, high: _CapacityProbe) -> int:
        # hi is a known OOM. Keep it as the right bracket when pruning so
        # the next probe bisects the interval instead of checking hi - 1.
        low_fits, low_facts = low
        if lo + 1 == hi:
            return lo if low_fits else 0
        plateau = (
            _workspace_tokens_for_window(scaled, phase=phase, q_tokens=q_tokens, sequences=lo)
            == _workspace_tokens_for_window(scaled, phase=phase, q_tokens=q_tokens, sequences=hi)
        )
        if plateau and not low_fits:
            return 0

        mid = (lo + hi) // 2
        middle = probe(mid)
        mid_fits, mid_facts = middle
        if not mid_facts:
            return scan(lo, hi - 1)
        if mid_fits:
            return search(mid, hi, middle, high)
        # KV demand is nondecreasing. A constant workspace or failure even
        # with workspace removed certifies the entire right interval.
        if plateau or workspace_free_oom(mid_facts):
            return search(lo, mid, low, middle)
        return search(mid, hi, middle, high) or search(lo, mid, low, middle)

    high = probe(rt_cap)
    high_fits, high_facts = high
    if high_fits:
        return rt_cap
    if rt_cap == 1:
        return 0
    if not high_facts:
        return scan(1, rt_cap - 1)
    # Fixed allocations alone can exceed HBM at every batch size.
    if any(supply + workspace < -_hbm_fit_tolerance(supply + workspace)
           for _, supply, workspace in high_facts):
        return 0
    low = probe(1)
    low_fits, low_facts = low
    if not low_facts:
        return scan(1, rt_cap - 1)
    if not low_fits and workspace_free_oom(low_facts):
        return 0
    return search(1, rt_cap, low, high)


_Candidate = TypeVar("_Candidate", bound=Mapping[str, JsonTree])


def select_jointly_feasible_candidate(records: Sequence[_Candidate]) -> _Candidate | None:
    """Return the throughput-maximizing candidate that passed both SLA and capacity."""
    feasible = [record for record in records if record and bool(record.get("feasible"))]
    if not feasible:
        return None

    def _objective(record: Mapping[str, JsonTree]) -> tuple[float, int]:
        b_value, step_value = record["b"], record.get("step_ms") or 0.0
        if not isinstance(b_value, (int, float, str)) or not isinstance(step_value, (int, float, str)):
            raise TypeError("candidate_batch_or_step_ms_invalid")
        b, step_ms = int(b_value), float(step_value)
        tps = (float(b) / step_ms) if step_ms > 0.0 else math.inf
        return (tps, b)

    return max(feasible, key=_objective)


def apply_sla_baseline_gains(results: Sequence[dict[str, JsonTree]],
                            base_r: Mapping[str, JsonTree]) -> None:
    """Populate baseline-relative throughput gains in place.

    Extracted so a caller that evaluates each counterfactual in its own worker
    (one flat pool over ``(sku, scenario)``) reproduces exactly the fields a
    single-call solve publishes. Each throughput gain requires a positive
    baseline throughput at the same boundary.
    """
    base_tps = _number(base_r["tps_at_sla"])
    base_feas_tps = _number(base_r["tps_feasible"])
    base_sla_batch = _integer(base_r["b_sla"])
    base_b = max(1, base_sla_batch)
    for row in results:
        step_ms = _number(row["step_ms_at_b1"])
        row["tps_gain_vs_baseline"] = (
            _number(row["tps_at_sla"]) / base_tps if base_tps > 0 else None)
        row["tps_feasible_gain_vs_baseline"] = (
            _number(row["tps_feasible"]) / base_feas_tps if base_feas_tps > 0 else None)
        row["concurrency_gain_vs_baseline"] = (
            (_integer(row["b_sla"]) / base_b) if base_sla_batch > 0
            else ((_number(base_r["step_ms_at_b1"]) / step_ms)
                  if step_ms > 0.0 else 0.0))
