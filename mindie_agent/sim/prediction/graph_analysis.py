# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execution graph lowering, caching, verification and cost analysis.

[Role] Parse analysis inputs, cache/project execution graphs, verify physical
  work conservation, and evaluate graph costs on the canonical Engine.
[Invariants] Exact work/byte conservation and deterministic graph caching.
[Timeouts & Locks] Honors ReplayOptions.deadline_mono; no locks.
[Side-Effect Policy] Pure simulation."""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from typing import Any

from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.schema.operators import IterationWork
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .execution.cohort_traffic import bind_cohort_traffic
from .execution.dispatch import cohorts
from .mechanism import PlannedRecipe
from .native_binding import bind_native_call
from .network.exposed_breakdown import (
    CLOCK_GAP_ABS_FLOOR_MS,
    CLOCK_GAP_LIMIT_FRACTION,
    ExposedClocks,
    advance_clocks,
    communication_clocks,
    control_clocks,
    cube_clocks,
    finish_breakdown,
    memory_clocks,
    unavailable_breakdown,
    vector_clocks,
)
from .network.resource_attribution import realized_clock_dag
from .structure import parse_case

NO_PROPOSALS = 0
DECODE_BASE_ROWS = 1
FIRST_PARTICIPANT = 0
UNIFORM_COUNT_CARDINALITY = 1


def analysis_view(case, request_id, tokens, context, scope, phase, *,
                  index=0, samples=None, remaining_output_tokens=None, **fields):
    """Represent verification rows and committed tokens as separate fields."""
    proposal = NO_PROPOSALS
    advanced = NO_PROPOSALS
    next_proposal = 0 if remaining_output_tokens == 1 else None
    if scope == "model" and phase == "decode" and tokens > DECODE_BASE_ROWS:
        from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens

        requests = case.workload.requests
        spec = requests[index % len(requests)] if requests else None
        configured, policy_mean = _resolve_speculative_tokens(
            case, output_budget=None, tokens_per_seq=None,
            emitted_tokens_per_seq=None, request_id=spec.request_id if spec else request_id,
        )
        if tokens <= configured:
            proposal = tokens - DECODE_BASE_ROWS
            mean = min(float(tokens), max(1.0, float(policy_mean)))
            remaining = remaining_output_tokens
            if remaining is None and spec is not None and spec.request_id != "__structure_probe__":
                generated = max(1, context - spec.prompt_tokens + 1)
                remaining = max(tokens, spec.output_tokens - generated)
            if remaining is not None:
                _, mean = _resolve_speculative_tokens(
                    case, output_budget=remaining, tokens_per_seq=tokens,
                    emitted_tokens_per_seq=None, request_id=spec.request_id if spec else request_id,
                )
                next_proposal = remaining
            advanced = (math.floor((index + DECODE_BASE_ROWS) * mean)
                        - math.floor(index * mean))
            if next_proposal is not None:
                next_proposal = min(configured - 1, max(0, next_proposal - advanced - 1))
    return RequestView(
        request_id, tokens - proposal, context,
        (scope == "model") if samples is None else bool(samples), phase,
        draft_proposal_tokens=fields.pop("draft_proposal_tokens", proposal),
        draft_advanced_tokens=fields.pop("draft_advanced_tokens", advanced),
        draft_accepted_tokens=fields.pop("draft_accepted_tokens", max(0, advanced - 1)),
        next_draft_proposal_tokens=fields.pop("next_draft_proposal_tokens", next_proposal),
        **fields)


_REBIND_ATOMIC_TYPES = (int, float, bool, type(None))


def _longest_common_prefix(keys: Sequence[str]) -> str:
    prefix = keys[0]
    for key in keys[1:]:
        while prefix and not key.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _scan_prefix_presence(root: Any, prefix: str, dc_fields: dict[type, tuple[str, ...]]) -> dict[int, bool]:
    """Memoize which subtrees contain ``prefix`` so untouched branches skip traversal."""
    has_pfx: dict[int, bool] = {}

    def scan(item: Any) -> bool:
        t = type(item)
        if t in _REBIND_ATOMIC_TYPES:
            return False
        if t is str:
            return prefix in item
        oid = id(item)
        cached = has_pfx.get(oid)
        if cached is not None:
            return cached
        found = False
        if t is tuple or t is list:
            for part in item:
                pt = type(part)
                if pt is str:
                    if prefix in part:
                        found = True
                elif pt not in _REBIND_ATOMIC_TYPES and scan(part):
                    found = True
        elif t is dict:
            for k, v in item.items():
                kt, vt = type(k), type(v)
                if (kt is str and prefix in k) or (vt is str and prefix in v):
                    found = True
                if kt not in _REBIND_ATOMIC_TYPES and kt is not str and scan(k):
                    found = True
                if vt not in _REBIND_ATOMIC_TYPES and vt is not str and scan(v):
                    found = True
        elif is_dataclass(item) and not isinstance(item, type):
            fnames = dc_fields.get(t)
            if fnames is None:
                fnames = tuple(f.name for f in fields(t) if f.init)
                dc_fields[t] = fnames
            for name in fnames:
                val = getattr(item, name)
                vt = type(val)
                if vt is str:
                    if prefix in val:
                        found = True
                elif vt not in _REBIND_ATOMIC_TYPES and scan(val):
                    found = True
        elif isinstance(item, str):
            found = prefix in item
        elif isinstance(item, (tuple, list)):
            for part in item:
                if scan(part):
                    found = True
        elif isinstance(item, dict):
            for k, v in item.items():
                if scan(k) or scan(v):
                    found = True
        has_pfx[oid] = found
        return found

    scan(root)
    return has_pfx


def _rebind_with_binding(
    value: Any,
    binding: Mapping[str, str],
    prefix: str,
    pattern: re.Pattern[str],
    dc_fields: dict[type, tuple[str, ...]],
    has_pfx: Mapping[int, bool] | None = None,
) -> Any:
    memo: dict[int, Any] = {}

    def _sub(match: re.Match[str]) -> str:
        return binding[match.group()]

    def visit(item: Any) -> Any:
        t = type(item)
        if t in _REBIND_ATOMIC_TYPES:
            return item
        if t is str:
            if prefix and prefix not in item:
                return item
            return pattern.sub(_sub, item)
        oid = id(item)
        if has_pfx is not None and not has_pfx.get(oid, True):
            return item
        if oid in memo:
            return memo[oid]
        out = transform(item, t)
        memo[oid] = out
        return out

    def transform(item: Any, t: type) -> Any:
        if isinstance(item, str):
            if prefix and prefix not in item:
                return item
            return pattern.sub(_sub, item)
        if t is tuple:
            changed = False
            out_list = []
            for part in item:
                pt = type(part)
                if pt in _REBIND_ATOMIC_TYPES:
                    after = part
                elif pt is str:
                    after = pattern.sub(_sub, part) if (not prefix or prefix in part) else part
                elif has_pfx is not None and not has_pfx.get(id(part), True):
                    after = part
                else:
                    after = visit(part)
                if after is not part:
                    changed = True
                out_list.append(after)
            return tuple(out_list) if changed else item
        if t is list:
            return [visit(part) for part in item]
        if t is dict:
            changed = False
            out_dict = {}
            for k, v in item.items():
                nk = visit(k)
                nv = visit(v)
                if nk is not k or nv is not v:
                    changed = True
                out_dict[nk] = nv
            return out_dict if changed else item
        if is_dataclass(item) and not isinstance(item, type):
            fnames = dc_fields.get(t)
            if fnames is None:
                fnames = tuple(f.name for f in fields(t) if f.init)
                dc_fields[t] = fnames
            updates = {}
            for name in fnames:
                before = getattr(item, name)
                bt = type(before)
                if bt in _REBIND_ATOMIC_TYPES:
                    continue
                if bt is str:
                    if prefix and prefix not in before:
                        continue
                    after = pattern.sub(_sub, before)
                elif has_pfx is not None and not has_pfx.get(id(before), True):
                    continue
                else:
                    after = visit(before)
                if after is not before:
                    updates[name] = after
            return replace(item, **updates) if updates else item
        if isinstance(item, tuple):
            result = tuple(visit(part) for part in item)
            return item if all(a is b for a, b in zip(item, result, strict=False)) else result
        if isinstance(item, list):
            return [visit(part) for part in item]
        if isinstance(item, dict):
            return {visit(key): visit(part) for key, part in item.items()}
        return item

    return visit(value)


def rebind_analysis_requests(value, source_views, target_views):
    """Rename every complete program record from one replica to another.

    The immutable records carry nested request subsets, draft-row maps, ports
    and typed metadata, so a string rewrite is bounded by the exact declared
    request identities of both replicas.
    """
    binding = {source.request_id: target.request_id
               for source, target in zip(source_views, target_views, strict=True)}
    if not binding:
        return value
    pattern = re.compile(
        r"(?<![\w@])(?:" + "|".join(
            re.escape(key) for key in sorted(binding, key=len, reverse=True))
        + r")(?![\w@])")
    prefix = _longest_common_prefix(tuple(binding))
    return _rebind_with_binding(value, binding, prefix, pattern, {})


def rebind_analysis_requests_many(value, source_views, target_views_by_key):
    """Rebind one canonical replica graph to many target replicas sharing one prefix scan."""
    source_ids = tuple(v.request_id for v in source_views)
    if not source_ids or not target_views_by_key:
        return {k: value for k in target_views_by_key}
    prefix = _longest_common_prefix(source_ids)
    pattern = re.compile(
        r"(?<![\w@])(?:" + "|".join(
            re.escape(key) for key in sorted(set(source_ids), key=len, reverse=True))
        + r")(?![\w@])")
    dc_fields: dict[type, tuple[str, ...]] = {}
    has_pfx = _scan_prefix_presence(value, prefix, dc_fields) if prefix else None
    out = {}
    for replica_key, target_views in target_views_by_key.items():
        binding = {
            src: tgt.request_id
            for src, tgt in zip(source_ids, target_views, strict=True)
        }
        out[replica_key] = _rebind_with_binding(
            value, binding, prefix, pattern, dc_fields, has_pfx=has_pfx,
        )
    return out





def bounded_event_profile(engine) -> dict:
    """Separate completed physical events from optional debug-trace retention."""
    retained = len(engine.trace)
    return {
        "completed_physical_events": engine.completed_count,
        "completed_tasks": engine.completed_count,
        "trace_retained": retained,
        "trace_dropped": engine.trace_dropped,
        "trace_events": retained + engine.trace_dropped,
    }


def matrix_wrapper_projection(metadata) -> dict:
    """Publish only the selected wrapper's semantic kind/source role.

    The nested metadata is the explicit source-selection result; absent it the
    ordinary matrix row keeps no kind. This is attribution, not a second op.
    """
    wrapper = metadata.get("matrix_wrapper")
    if not isinstance(wrapper, Mapping):
        return {}
    native = wrapper.get("native_kind")
    if not isinstance(native, str) or not native:
        return {}
    result = {"native_kind": native}
    role = wrapper.get("source_role")
    if isinstance(role, str) and role:
        result["source_role"] = role
    source = wrapper.get("source")
    basis = (wrapper.get("source_basis")
             or (source.get("basis") if isinstance(source, Mapping) else None))
    if isinstance(basis, str) and basis:
        result["source_basis"] = basis
    return result


def accel_status(view) -> dict:
    """Stable compact subset of ``Engine.accel_status()`` for graph output."""
    return {
        "accel_backend": view.get("accel_backend"),
        "native_steps": int(view.get("native_steps") or 0),
        "python_steps": int(view.get("python_steps") or 0),
        "fallback_reason": view.get("fallback_reason"),
        "mode": view.get("mode"),
        "enabled": bool(view.get("enabled")),
    }




def _check_row(row, rel_tol):
    declared, serviced = row["declared_service"], row["serviced"]
    mismatches = {
        name: {"declared": declared.get(name, 0), "executed": serviced.get(name, 0)}
        for name in declared.keys() | serviced.keys()
        if not math.isclose(declared.get(name, 0), serviced.get(name, 0),
                            rel_tol=rel_tol, abs_tol=1e-12)
    }
    finite = math.isfinite(row["duration_ms"]) and row["duration_ms"] >= 0
    released = not any(row["remaining_buffers"].values()) and row["live_tasks"] == 0
    ready_obeyed = not any(row["service_before_input"].values())
    return {"finite_completion": finite, "buffers_released": released,
            "input_dependency_obeyed": ready_obeyed, "work_mismatches": mismatches}


def verify_operator(case, op, build, *, kernels=None, rel_tol=1e-9, input_ready_ms=0):
    """Check the actual public isolated-cost path, not a second recipe executor."""
    from .execution.operator_replay import operator_costs
    from .operators.recipe_book import build_recipe_book
    recipes = build_recipe_book(recipes={op.recipe: PlannedRecipe(build, kernels)})
    rows = operator_costs(case, (op,), recipes=recipes,
                          input_ready_ms=input_ready_ms)["operators"]
    checks = [_check_row(item, rel_tol) for item in rows]
    if kernels is None:
        row = rows[0]
        mismatches = checks[0]["work_mismatches"]
    else:
        def total(field):
            keys = {key for item in rows for key in item[field]}
            return {key: sum(item[field].get(key, 0) * item["occurrences"] for item in rows)
                    for key in keys}
        row = {
            "operator": op.to_dict(), "kernels": rows,
            "duration_ms": sum(item["total_ms"] for item in rows),
            "declared_service": total("declared_service"), "serviced": total("serviced"),
            "remaining_buffers": total("remaining_buffers"),
            "service_before_input": total("service_before_input"),
            "live_tasks": sum(item["live_tasks"] for item in rows),
        }
        # Opposite errors in two kernels must not cancel in the display total.
        mismatches = {item["operator"]["op_id"]: check["work_mismatches"]
                      for item, check in zip(rows, checks, strict=False) if check["work_mismatches"]}
    finite = all(check["finite_completion"] for check in checks)
    released = all(check["buffers_released"] for check in checks)
    ready_obeyed = all(check["input_dependency_obeyed"] for check in checks)
    return {"status": "passed" if finite and released and ready_obeyed and not mismatches else "failed",
            "scope": "resource_contract_only", "finite_completion": finite,
            "buffers_released": released,
            "input_dependency_obeyed": ready_obeyed,
            "kernel_checks": [{"operator_id": item["operator"]["op_id"], **check}
                              for item, check in zip(rows, checks, strict=False)],
            "work_mismatches": mismatches, "result": row}




#: A multi-layer graph that amortizes eager callback-free native adoption.
EAGER_GRAPH_MIN_OPS = 16

RECONCILE_FRACTION = 1e-3
RECONCILE_MIN_MS = 1.0
ROLE_CUBE = "cube"
ROLE_VECTOR = "vector"
ROLE_MEMORY = "memory"
ROLE_COMMUNICATION = "communication"
ROLE_CONTROL = "control"


_DTYPE_PEAK_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def _cube_service_seconds(
    op, flops: float, metadata: Mapping[str, Any], peaks: Mapping[str, float],
) -> float:
    dtype = str(getattr(op, "dtype", "") or "bf16").strip().lower()
    dtype = _DTYPE_PEAK_ALIASES.get(dtype, dtype)
    fallback_rate = float(peaks.get(dtype) or peaks.get("bf16") or peaks.get("fp16") or 0.0)
    raw_phases = getattr(op, "matrix_flops", None) or metadata.get("matrix_flops") or ()
    phases = raw_phases.items() if isinstance(raw_phases, Mapping) else raw_phases
    total_sec = 0.0
    accounted_flops = 0.0
    for pair in phases:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            continue
        fmt_raw, amount_raw = pair
        amount = float(amount_raw or 0.0)
        if amount <= 0.0:
            continue
        fmt = str(fmt_raw or "").strip().lower()
        fmt = _DTYPE_PEAK_ALIASES.get(fmt, fmt)
        rate = float(peaks.get(fmt) or fallback_rate)
        if rate > 0.0:
            total_sec += amount / rate
            accounted_flops += amount
    residual = max(0.0, flops - accounted_flops)
    if residual > 0.0 and fallback_rate > 0.0:
        total_sec += residual / fallback_rate
    return total_sec


def _dominant_role(op, *, stage_rates: Mapping[str, Any] | None = None) -> str:
    """Dominant physical service role of one executed occurrence by roofline argmax."""
    link = float(getattr(op, "link_bytes", 0) or 0)
    flops = float(getattr(op, "flops", 0) or 0)
    vec = float(getattr(op, "vector_ops", 0) or 0)
    metadata = dict(getattr(op, "metadata", ()) or ())
    hbm = float(getattr(op, "hbm_bytes", 0) or 0)
    if hbm <= 0.0:
        hbm = sum(float(getattr(op, field, 0) or 0) for field in ("mte2_bytes", "mte3_bytes"))
        hbm += float(metadata.get("mte1_bytes", 0) or 0)
        hbm += float(metadata.get("fixpipe_bytes", 0) or 0)
    if stage_rates:
        peaks = stage_rates.get("compute_peaks") or {}
        cube_time = _cube_service_seconds(op, flops, metadata, peaks)
        vec_rate = float(stage_rates.get("vector") or 0.0)
        hbm_rate = float(stage_rates.get("hbm") or 0.0)
        link_rate = float(stage_rates.get("link") or 0.0)
        times = (
            (ROLE_COMMUNICATION, (link / link_rate) if (link > 0.0 and link_rate > 0.0) else (float("inf") if link > 0.0 else 0.0)),
            (ROLE_CUBE, cube_time),
            (ROLE_VECTOR, (vec / vec_rate) if (vec > 0.0 and vec_rate > 0.0) else 0.0),
            (ROLE_MEMORY, (hbm / hbm_rate) if (hbm > 0.0 and hbm_rate > 0.0) else 0.0),
        )
        best_role, best_time = max(times, key=lambda pair: pair[1])
        if best_time > 0.0:
            return best_role
    if link > 0:
        return ROLE_COMMUNICATION
    if flops > 0 or bool(getattr(op, "matrix_flops", None) or metadata.get("matrix_flops")):
        return ROLE_CUBE
    if vec > 0:
        return ROLE_VECTOR
    return ROLE_MEMORY if hbm > 0 else ROLE_CONTROL


def _stage_role_rates(execution) -> dict[tuple[int, int], dict[str, Any]]:
    """Extract per-(replica, stage) physical peak rates for dominant-role classification."""
    out: dict[tuple[int, int], dict[str, Any]] = {}
    link_rates = [
        float(res.rate) * 1000.0
        for name, res in execution.engine.resources.items()
        if str(name).startswith("link") and float(res.rate) > 0.0
    ]
    link_rate = max(link_rates, default=0.0)
    for (replica, stage), profile in getattr(execution, "stage_profiles", {}).items():
        hbm_rate = float(profile.rates.get("hbm", (0.0,))[0]) * 1000.0
        vec_rate = float(profile.rates.get("vector", (0.0,))[0]) * 1000.0
        peaks = {str(k).lower(): float(v) for k, v in dict(profile.compute_peaks).items()}
        out[(int(replica), int(stage))] = {
            "hbm": hbm_rate, "vector": vec_rate,
            "link": link_rate, "compute_peaks": peaks,
        }
    return out


def _exposed_breakdown(records, duration_ms, input_ready_ms, replica,
                       service_clocks_by_id=None, stage_rates_by_key=None):
    """Reduce executed occurrence service clocks onto the device-step boundary.

    Intervals are the actual ``[ready, complete]`` spans of one replica's
    executed operators.  Each occurrence contributes its executed service
    interval to its declared dominant physical stage; no byte/FLOP proportion
    is fabricated and no clock is rescaled to the graph span.  The clocks are
    propagated through the realized causal DAG (data, stream, state and
    collective-rendezvous predecessors).  A missing periodic cross-stage wait
    or an unreconciled boundary makes the report explicitly unavailable.
    """
    intervals = []
    for record in records:
        if record["replica"] != replica:
            continue
        ready = record.get("collective_ready_ms", record["ready"].time)
        start = max(0.0, float(ready) - float(input_ready_ms))
        end = max(start, float(record["complete"].time) - float(input_ready_ms))
        intervals.append((start, end, record))
    if not any(record["op"].family != "barrier" for _start, _end, record in intervals):
        return unavailable_breakdown(
            "exposed_operator_intervals_missing", boundary="device_step")
    first_start = min(start for start, _end, _record in intervals)
    span_end = max(end for _start, end, _record in intervals)
    tolerance = RECONCILE_FRACTION * max(RECONCILE_MIN_MS, float(duration_ms))
    if abs(span_end - float(duration_ms)) > tolerance:
        return unavailable_breakdown(
            "unreconciled_execution_boundary", boundary="device_step")

    def service_role(op):
        if op.family == "barrier":
            return ROLE_CONTROL
        stage_rates = (
            (stage_rates_by_key or {}).get((int(replica), int(getattr(op, "stage", 0) or 0)))
            if stage_rates_by_key else None
        )
        return _dominant_role(op, stage_rates=stage_rates)

    def record_id(record, ordinal):
        return str(record.get("id") or f"record{ordinal}")

    identifiers = [record_id(record, ordinal)
                   for ordinal, (_start, _end, record) in enumerate(intervals)]
    if len(set(identifiers)) != len(identifiers):
        return unavailable_breakdown(
            "exposed_occurrence_identity_duplicate", boundary="device_step")
    has_dependency_identity = all(
        "predecessors" in record for _start, _end, record in intervals)
    dependencies = (
        {identifiers[ordinal]: tuple(record["predecessors"])
         for ordinal, (_start, _end, record) in enumerate(intervals)}
        if has_dependency_identity else _serial_dependencies(intervals, identifiers))
    local, waits = {}, {ROLE_COMMUNICATION: 0.0, ROLE_CONTROL: 0.0}
    for (_start, _end, record), node, (wait, elapsed) in zip(
            intervals, identifiers, _causal_wait_ms(intervals, identifiers, dependencies), strict=False):
        role = service_role(record["op"])
        supplied = (service_clocks_by_id or {}).get(node)
        service = (supplied if isinstance(supplied, ExposedClocks)
                   else _ROLE_CLOCKS[role](elapsed))
        # Causal wait between the latest in-DAG predecessor and this occurrence's
        # readiness is real exposed time: peer skew for a collective, dispatch /
        # launch / stream gating otherwise.  It is attributed, never stuffed.
        wait_role = ROLE_COMMUNICATION if role == ROLE_COMMUNICATION else ROLE_CONTROL
        waits[wait_role] += wait
        local[node] = advance_clocks((_ROLE_CLOCKS[wait_role](wait),), service)
    _clocks, terminal = realized_clock_dag(
        local, dependencies, allow_external_predecessors=True)
    expected = float(duration_ms)
    if terminal.all_ms <= 0.0 and expected > 0.0:
        return unavailable_breakdown(
            "service_clocks_missing", boundary="device_step")
    gap_limit = max(expected * CLOCK_GAP_LIMIT_FRACTION,
                    CLOCK_GAP_ABS_FLOOR_MS)
    if abs(expected - terminal.all_ms) > gap_limit:
        return unavailable_breakdown(
            "unreconciled_service_clock_boundary", boundary="device_step")
    result = finish_breakdown(
        terminal, duration_ms=expected, boundary="device_step",
        control_ms=waits[ROLE_CONTROL])
    basis = result["exposed_breakdown_basis"]
    basis["replica"] = int(replica)
    basis["operator_intervals"] = sum(
        record["op"].family != "barrier" for _start, _end, record in intervals)
    basis["host_launch_ms"] = float(first_start)
    basis["causal_wait_ms"] = {
        "communication_rendezvous": float(waits[ROLE_COMMUNICATION]),
        "control_dispatch": float(waits[ROLE_CONTROL]),
    }
    basis["method"] = "four_clock_service_attribution_v3"
    basis["service_basis"] = (
        "executed_interval_assigned_to_declared_dominant_physical_class_"
        "plus_attributed_causal_wait")
    basis["declared_edges"] = bool(has_dependency_identity)
    basis["realized_edges"] = sum(
        len(predecessors) for predecessors in dependencies.values())
    return result


_ROLE_CLOCKS = {
    ROLE_COMMUNICATION: communication_clocks, ROLE_CUBE: cube_clocks,
    ROLE_VECTOR: vector_clocks, ROLE_MEMORY: memory_clocks,
    ROLE_CONTROL: control_clocks,
}


def _serial_dependencies(intervals, identifiers):
    """No declared edges: keep observed intervals serial in execution order."""
    ordered = [identifier for _interval, identifier in sorted(
        zip(intervals, identifiers, strict=False), key=lambda pair: (pair[0][0], pair[0][1]))]
    return {node: (() if index == 0 else (ordered[index - 1],))
            for index, node in enumerate(ordered)}


def _causal_wait_ms(intervals, identifiers, dependencies):
    """Per-occurrence ``(causal wait, executed service)`` split of its span.

    The wait runs from the latest in-DAG predecessor completion (roots: the
    replica's input boundary, i.e. host launch) to readiness; service runs from
    the later of readiness and that floor to completion.  With this split the
    realized ``all`` clock of every node equals its completion, so the terminal
    telescopes exactly to the executed device-step boundary.
    """
    complete = {node: end for (_start, end, _record), node in zip(intervals, identifiers, strict=False)}
    split = []
    for (start, end, _record), node in zip(intervals, identifiers, strict=False):
        floor = max((complete[pred] for pred in dependencies.get(node, ()) if pred in complete),
                    default=0.0)
        split.append((max(0.0, start - floor), max(0.0, end - max(start, floor))))
    return split


def _name(replica, identifier):
    return f"r{replica}:{identifier}"


def _validate_graph(ops, external):
    available = set(external)
    for op in ops:
        if op.op_id in available:
            raise ValueError(f"graph_duplicate_node_or_input:{op.op_id}")
        missing = set(op.deps) - available
        if missing:
            raise ValueError(f"graph_dependency_unavailable:{op.op_id}:{','.join(sorted(missing))}")
        available.add(op.op_id)


def _precedence_bound(rows, external, start):
    """Longest admissible path over realized finish-to-start dependencies."""
    ends = {key: max(0, value - start) for key, value in external.items()}
    parents, waiting, successors = {}, {}, {}
    indexed = {row["id"]: row for row in rows}
    readiness = {row["id"]: row.get("collective_ready_ms", row["ready"].time) for row in rows}
    dependencies = {
        key: tuple(dep for dep in row["predecessors"]
                   if dep not in indexed or indexed[dep]["complete"].time <= readiness[key])
        for key, row in indexed.items()
    }
    for key, deps in dependencies.items():
        waiting[key] = sum(dep not in ends for dep in deps)
        for dep in deps:
            successors.setdefault(dep, []).append(key)
    ready = deque(key for key, count in waiting.items() if not count)
    while ready:
        key = ready.popleft()
        row = indexed[key]
        predecessor = max(dependencies[key], key=ends.__getitem__, default=None)
        parents[key] = predecessor
        # A cold or independently warmed replay can miss reuse observed in the actual run.
        realized_ms = row["complete"].time - readiness[key]
        admissible_ms = min(row.get("precedence_ms", row["isolated_ms"]), realized_ms)
        ends[key] = (ends[predecessor] if predecessor is not None else 0) + admissible_ms
        for successor in successors.get(key, ()):
            waiting[successor] -= 1
            if not waiting[successor]:
                ready.append(successor)
    if len(parents) != len(rows):
        raise ValueError("graph_stream_or_collective_dependency_cycle")
    leaf = max(indexed, key=ends.__getitem__, default=None)
    path, cursor = [], leaf
    while cursor in parents:
        path.append(cursor)
        cursor = parents[cursor]
    return {
        "duration_ms": ends[leaf] if leaf is not None else 0,
        "operators": list(reversed(path)),
        "basis": "admissible_costs_on_realized_finish_to_start_dependencies",
    }


def _merge_replica_groups(
    groups: Sequence[tuple[int, ...]],
    extra_groups: Sequence[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Merge replica groups into connected components closed under ``extra_groups``."""
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        ra, rb = find(left), find(right)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for grp in (*groups, *extra_groups):
        if not grp:
            continue
        first = int(grp[0])
        parent.setdefault(first, first)
        for member in grp[1:]:
            node = int(member)
            parent.setdefault(node, node)
            union(first, node)
    buckets: dict[int, list[int]] = {}
    for node in sorted(parent):
        buckets.setdefault(find(node), []).append(node)
    return [tuple(members) for members in buckets.values()]


def _prepare_graphs(case, ops, book, replay_scope, external, *, expanded=False):
    from .execution.operator_replay import _collective_participant_replicas, _replay_scope
    from .topology import Topology

    graphs = {r: tuple(items) if expanded else tuple(book.expand(items)) for r, items in
              (ops.items() if isinstance(ops, Mapping) else ((0, ops),))}
    graphs = bind_cohort_traffic(case, graphs)
    from .sharding.local_tp import lower_local_projection_tp_cohort
    if len(graphs) > 1:
        graphs = lower_local_projection_tp_cohort(
            graphs, model=case.model, runtime=case.runtime, machine=case.machine)
    scopes = {r: _replay_scope(items, replay_scope) for r, items in graphs.items()}
    if any(value not in {"none", "full", "piecewise"} for value in scopes.values()):
        raise ValueError("graph_replay_scope_invalid")
    replay_scope = next(iter(set(scopes.values()))) if len(set(scopes.values())) == 1 else "mixed"
    if any(r not in range(case.runtime.parallel.dp) for r in graphs):
        raise ValueError("graph_replica_outside_declared_placement")
    # Effective lowered operators: no timing may price an unmodeled core.
    from .network.unmodeled_gate import assert_timing_supported
    for items in graphs.values():
        assert_timing_supported(case, items, entry="graph_costs")
    for items in graphs.values():
        _validate_graph(items, external)
    groups = cohorts(case.runtime.parallel, case.machine)
    topology = Topology(case.machine, case.runtime.parallel)
    cross_dp_links: list[tuple[int, ...]] = []
    for r, items in graphs.items():
        for op in items:
            if not op.metadata:
                continue
            axis = dict(op.metadata).get("group_axis")
            if not axis:
                continue
            participants = _collective_participant_replicas(topology, op, r)
            if len(participants) <= 1:
                continue
            if set(participants) - graphs.keys():
                if axis == "ep":
                    raise ValueError("graph_expert_collective_requires_complete_cohort")
                if axis == "local_tp":
                    raise ValueError("graph_local_tp_collective_requires_complete_cohort")
                if axis in {"cp", "dcp_dp", "dcp_a2a"}:
                    raise ValueError("graph_cp_collective_requires_complete_cohort")
                raise ValueError("graph_collective_requires_complete_cohort")
            cross_dp_links.append(participants)
    if cross_dp_links:
        groups = _merge_replica_groups(groups, cross_dp_links)
    group_for = {r: group for group in groups for r in group}
    return graphs, scopes, replay_scope, groups, group_for


def _make_fast_layer_observer(
    body_key_by_op: Mapping[str, Any],
    track_op_ids: Sequence[str] | set[str] | frozenset[str] = (),
) -> tuple[
    Callable[..., None],
    dict[int, dict[Any, list[tuple[int, Any, Any]]]],
    dict[int, list[tuple[Any, Any]]],
    dict[tuple[int, str], tuple[Any, Any]],
]:
    events_by_replica: dict[int, dict[Any, list[tuple[int, Any, Any]]]] = {}
    non_body_by_replica: dict[int, list[tuple[Any, Any]]] = {}
    tracked = frozenset(track_op_ids) if track_op_ids else frozenset()
    tracked_by_replica: dict[tuple[int, str], tuple[Any, Any]] = {}

    def _observe(op, replica, _program, ready, complete):
        rep_i = int(replica)
        key = body_key_by_op.get(op.op_id)
        if key is not None:
            events_by_replica.setdefault(rep_i, {}).setdefault(key, []).append(
                (int(op.stage), ready, complete),
            )
        else:
            non_body_by_replica.setdefault(rep_i, []).append((ready, complete))
        if tracked and op.op_id in tracked:
            tracked_by_replica[(rep_i, op.op_id)] = (ready, complete)

    return _observe, events_by_replica, non_body_by_replica, tracked_by_replica


def _l2_residency_digest(engine) -> str:
    view = getattr(engine, "admission_memory_view", None)
    fn = getattr(view, "residency_fingerprint", None)
    return str(fn()) if callable(fn) else ""


def _replica_l2_digest(engine, die_ids: Sequence[int]) -> str:
    view = getattr(engine, "admission_memory_view", None)
    fn = getattr(view, "residency_fingerprint", None)
    if not callable(fn):
        return ""
    if not die_ids:
        return str(fn())
    return "|".join(f"{int(d)}:{fn(int(d))}" for d in sorted(set(die_ids)))


def _stars_boundary_state(engine, execution=None) -> tuple[bool, tuple]:
    """Capture STARS descriptor queue state and whether timed STARS issue is active."""
    queues_map = getattr(execution, "stars_queues", None) if execution is not None else None
    if not queues_map:
        return False, ()
    seen: set[int] = set()
    entries: list[tuple] = []
    timing_active = False
    allocated = getattr(engine, "allocated", None) or {}
    busy_ms = getattr(engine, "busy_ms", None) or {}
    for stage_entries in queues_map.values():
        for _die_rank, queue in stage_entries:
            qid = id(queue)
            if qid in seen:
                continue
            seen.add(qid)
            spec = queue.spec
            q_timed = (
                float(spec.issue_interval_us) > 0.0
                or float(spec.first_issue_us) > 0.0
                or str(spec.release_policy) != "descriptor_ready"
            )
            if q_timed:
                timing_active = True
            credits_used = round(float(allocated.get(queue.credit_pool, 0.0)), 6)
            lane_busy = tuple(
                round(float(busy_ms.get(lane, 0.0)), 9)
                for lane in queue.lane_names
            )
            active_recs = len(getattr(queue, "_active_records", ()) or ())
            first_charged = len(getattr(queue, "_replay_first_charged", ()) or ())
            entries.append((
                str(queue.scope_key), active_recs, credits_used,
                first_charged, lane_busy, q_timed,
            ))
    entries.sort(key=lambda item: item[0])
    return timing_active, tuple(entries)


def _capture_engine_snapshot(engine, execution=None) -> dict[str, Any]:
    stars_timing_active, stars_state = _stars_boundary_state(engine, execution)
    return {
        "l2_fp": _l2_residency_digest(engine),
        "stars_timing_active": stars_timing_active,
        "stars_state": stars_state,
        "serviced": dict(engine.serviced),
        "busy_ms": dict(engine.busy_ms),
        "completed_tasks": int(getattr(engine, "completed_count", 0) or 0),
        "work": dict(getattr(execution, "work", {}) or {}) if execution is not None else {},
        "recipes": dict(getattr(execution, "recipes_used", {}) or {}) if execution is not None else {},
    }


def _layer_op_accounting_delta(
    execution,
    layer_ops: Sequence[tuple[int, str, Any, str]],
    dedup_mult: Mapping[int, int],
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute exact per-layer work and recipe totals from executed operators."""
    op_acct = getattr(execution, "_op_accounting", None) or {}
    prep_ops = getattr(execution, "prepared_ops", None) or {}
    work_acc = {"flops": 0.0, "vector_ops": 0.0, "hbm_bytes": 0.0, "link_bytes": 0.0}
    recipes_acc: dict[str, int] = {}
    for rep_i, op_id, orig_op, prog_name in layer_ops:
        mult = int(dedup_mult.get(rep_i, 1))
        acct = op_acct.get((rep_i, op_id))
        if acct is not None:
            rec_name, fl, vo, hb, lb = acct
        else:
            p_op = prep_ops.get((rep_i, op_id), orig_op)
            rec_name = str(getattr(p_op, "recipe", "") or prog_name)
            fl = float(getattr(p_op, "flops", 0.0))
            vo = float(getattr(p_op, "vector_ops", 0.0))
            hb = float(getattr(p_op, "hbm_bytes", 0.0))
            lb = float(getattr(p_op, "link_bytes", 0.0))
        recipes_acc[rec_name] = recipes_acc.get(rec_name, 0) + mult
        work_acc["flops"] += fl * mult
        work_acc["vector_ops"] += vo * mult
        work_acc["hbm_bytes"] += hb * mult
        work_acc["link_bytes"] += lb * mult
    return (
        {k: v for k, v in work_acc.items() if v},
        {k: v for k, v in recipes_acc.items() if v},
    )


def _finalize_cohort_layer_deltas(
    execution,
    engine,
    cohort_probe_order: Sequence[tuple[Any, Any | None]],
    replica_snaps: Mapping[tuple[int, Any], Mapping[str, Any]],
    global_snaps: Mapping[Any, Mapping[str, Any]],
    initial_snap: Mapping[str, Any],
    observed_reps: Sequence[int],
    *,
    fast_span_only: bool,
    layer_ops_seen: Mapping[Any, Sequence[tuple[int, str, Any, str]]] | None = None,
) -> dict[Any, dict[str, Any]]:
    """Build per-representative-layer L2/STARS invariance and work deltas from boundary probes."""
    if not cohort_probe_order:
        return {}
    dedup_meta = getattr(execution, "_dedup_cohorts", None) or ()
    dedup_mult = {
        int(entry["canonical"]): 1 + len(entry["peers"])
        for entry in dedup_meta
    }
    has_eager_acct = bool(getattr(execution, "_op_accounting", None))
    deltas: dict[Any, dict[str, Any]] = {}
    eps = 1e-9
    for rep_key, prev_key in cohort_probe_order:
        if prev_key is None:
            continue
        rep_present = [r for r in observed_reps if (r, rep_key) in replica_snaps and (r, prev_key) in replica_snaps]
        if not rep_present:
            continue
        prev_times = [float(replica_snaps[(r, prev_key)]["now"]) for r in rep_present]
        rep_times = [float(replica_snaps[(r, rep_key)]["now"]) for r in rep_present]
        aligned = (
            len(rep_present) <= 1
            or (
                (max(prev_times) - min(prev_times)) <= eps
                and (max(rep_times) - min(rep_times)) <= eps
            )
        )
        after_g = global_snaps.get(rep_key)
        before_g = global_snaps.get(prev_key)
        if aligned and after_g is not None and before_g is not None:
            fp_before = str(before_g["l2_fp"])
            fp_after = str(after_g["l2_fp"])
            l2_steady = bool(fp_before) and fp_before == fp_after
            stars_steady = (
                not bool(before_g.get("stars_timing_active"))
                and not bool(after_g.get("stars_timing_active"))
                and before_g.get("stars_state") == after_g.get("stars_state")
            )
        else:
            per_rep_ok = all(
                bool(replica_snaps[(r, prev_key)]["die_l2_fp"])
                and replica_snaps[(r, prev_key)]["die_l2_fp"] == replica_snaps[(r, rep_key)]["die_l2_fp"]
                for r in rep_present
            )
            fp_before = "|".join(str(replica_snaps[(r, prev_key)]["die_l2_fp"]) for r in rep_present)
            fp_after = "|".join(str(replica_snaps[(r, rep_key)]["die_l2_fp"]) for r in rep_present)
            l2_steady = bool(per_rep_ok)
            stars_timing_active, _ = _stars_boundary_state(engine, execution)
            stars_steady = not stars_timing_active
        serviced_delta: dict[str, float] = {}
        busy_delta: dict[str, float] = {}
        work_delta: dict[str, float] = {}
        recipes_delta: dict[str, int] = {}
        completed_delta = 0
        if aligned and after_g is not None and before_g is not None:
            serviced_delta = {
                k: float(after_g["serviced"][k]) - float(before_g["serviced"].get(k, 0.0))
                for k in after_g["serviced"]
                if float(after_g["serviced"][k]) != float(before_g["serviced"].get(k, 0.0))
            }
            busy_delta = {
                k: float(after_g["busy_ms"][k]) - float(before_g["busy_ms"].get(k, 0.0))
                for k in after_g["busy_ms"]
                if float(after_g["busy_ms"][k]) != float(before_g["busy_ms"].get(k, 0.0))
            }
            work_delta = {
                k: float(after_g["work"][k]) - float(before_g["work"].get(k, 0.0))
                for k in after_g["work"]
                if float(after_g["work"][k]) != float(before_g["work"].get(k, 0.0))
            }
            recipes_delta = {
                k: int(after_g["recipes"][k]) - int(before_g["recipes"].get(k, 0))
                for k in after_g["recipes"]
                if int(after_g["recipes"][k]) != int(before_g["recipes"].get(k, 0))
            }
            layer_ops = (layer_ops_seen or {}).get(rep_key, ())
            if layer_ops and (has_eager_acct or (not work_delta and not recipes_delta)):
                op_work_d, op_rec_d = _layer_op_accounting_delta(
                    execution, layer_ops, dedup_mult,
                )
                if op_work_d or not work_delta:
                    work_delta = op_work_d
                if op_rec_d or not recipes_delta:
                    recipes_delta = op_rec_d
            completed_delta = int(after_g["completed_tasks"]) - int(before_g["completed_tasks"])
            if not fast_span_only and dedup_meta:
                from types import SimpleNamespace

                from .runtime.dp_cohort_dedup import _mirror_replica_resources
                pp = max(1, int(execution.case.runtime.parallel.pp))
                proxy = SimpleNamespace(
                    serviced={k: float(serviced_delta.get(k, 0.0)) for k in engine.serviced},
                    busy_ms={k: float(busy_delta.get(k, 0.0)) for k in engine.busy_ms},
                    resources=engine.resources,
                )
                for entry in dedup_meta:
                    _mirror_replica_resources(
                        proxy, execution.topology, entry["canonical"], entry["peers"], pp,
                        mirror_links=entry["mirror_links"],
                    )
                serviced_delta = {k: v for k, v in proxy.serviced.items() if v}
                busy_delta = {k: v for k, v in proxy.busy_ms.items() if v}
        else:
            layer_ops = (layer_ops_seen or {}).get(rep_key, ())
            if layer_ops:
                work_delta, recipes_delta = _layer_op_accounting_delta(
                    execution, layer_ops, dedup_mult,
                )
        deltas[rep_key] = {
            "prev_key": prev_key,
            "fp_before": fp_before,
            "fp_after": fp_after,
            "l2_steady": l2_steady,
            "stars_steady": stars_steady,
            "aligned": aligned,
            "active_rep_count": len(rep_present),
            "serviced": serviced_delta,
            "busy_ms": busy_delta,
            "work": work_delta,
            "recipes": recipes_delta,
            "completed_tasks": completed_delta,
        }
    return deltas


def _build_cohort_probe_observer(
    base_observer: Callable[..., None] | None,
    body_id_map: Mapping[str, Any],
    cohort_probe_order: Sequence[tuple[Any, Any | None]],
    cohort_probe_sinks: Mapping[Any, frozenset[str]] | None = None,
) -> tuple[
    Callable[..., None],
    list[Any],
    dict[tuple[int, Any], dict[str, Any]],
    dict[Any, dict[str, Any]],
    dict[Any, list[tuple[int, str, Any, str]]],
]:
    """Wrap ``on_operator`` to snapshot L2, STARS & work counters at exact layer exit boundaries."""
    probe_keys = {k for pair in cohort_probe_order for k in pair if k is not None}
    ctx_ref: list[Any] = [None, None, False]
    pending_rep: dict[tuple[int, Any], int] = {}
    pending_global: dict[Any, int] = {}
    replica_die_ids: dict[int, set[int]] = {}
    replica_snaps: dict[tuple[int, Any], dict[str, Any]] = {}
    global_snaps: dict[Any, dict[str, Any]] = {}
    layer_ops_seen: dict[Any, list[tuple[int, str, Any, str]]] = {}

    def _on_op(op, replica, program, ready, complete):
        if base_observer is not None:
            base_observer(op, replica, program, ready, complete)
        lk = body_id_map.get(op.op_id)
        if lk not in probe_keys:
            return
        rep_i = int(replica)
        layer_ops_seen.setdefault(lk, []).append((rep_i, str(op.op_id), op, str(program)))
        execution, engine = ctx_ref[0], ctx_ref[1]
        if engine is None:
            return
        die_set = replica_die_ids.setdefault(rep_i, set())
        if execution is not None and hasattr(execution, "topology"):
            die_set.update(int(d) for d in execution.topology.ranks(rep_i, int(op.stage)))
        sink_ids = cohort_probe_sinks.get(lk) if cohort_probe_sinks is not None else None
        if sink_ids is not None and op.op_id not in sink_ids:
            return
        rk = (rep_i, lk)
        pending_rep[rk] = pending_rep.get(rk, 0) + 1
        pending_global[lk] = pending_global.get(lk, 0) + 1

        def _on_done(_ev, _rep_i=rep_i, _lk=lk, _rk=rk):
            pending_rep[_rk] -= 1
            if pending_rep[_rk] == 0 and ctx_ref[2]:
                replica_snaps[_rk] = {
                    "now": float(engine.now),
                    "die_l2_fp": _replica_l2_digest(engine, tuple(replica_die_ids.get(_rep_i, ()))),
                }
            pending_global[_lk] -= 1
            if pending_global[_lk] == 0 and ctx_ref[2]:
                global_snaps[_lk] = _capture_engine_snapshot(engine, execution)

        engine.on_complete(complete, _on_done, native_hook=True)

    return _on_op, ctx_ref, replica_snaps, global_snaps, layer_ops_seen


def _finalize_run_graph_artifacts(
    execution, engine, records, graphs, *, fast_span_only, timeline_replicas,
    layer_events_by_replica, non_body_by_replica, tracked_by_replica,
    cohort_probe_order, replica_snaps, global_snaps, initial_snap,
    cohort_layer_deltas_out, layer_ops_seen=None,
):
    skipped_occurrences = 0
    dedup_cohorts = getattr(execution, "_dedup_cohorts", None)
    if not fast_span_only and dedup_cohorts:
        from .runtime.dp_cohort_dedup import expand_dedup_graph_artifacts
        skipped_occurrences += expand_dedup_graph_artifacts(
            execution, records, graphs, timeline_replicas=timeline_replicas,
        )
    if dedup_cohorts and layer_events_by_replica is not None:
        for entry in dedup_cohorts:
            r0 = int(entry["canonical"])
            r0_layers = layer_events_by_replica.get(r0)
            r0_nb = non_body_by_replica.get(r0) if non_body_by_replica is not None else None
            r0_tracked = (
                {oid: pair for (rep_k, oid), pair in tracked_by_replica.items() if rep_k == r0}
                if tracked_by_replica else {}
            )
            for peer in entry["peers"]:
                peer_i = int(peer)
                if r0_layers is not None and peer_i not in layer_events_by_replica:
                    layer_events_by_replica[peer_i] = r0_layers
                if non_body_by_replica is not None and r0_nb is not None and peer_i not in non_body_by_replica:
                    non_body_by_replica[peer_i] = r0_nb
                if tracked_by_replica is not None and r0_tracked:
                    for oid, pair in r0_tracked.items():
                        tracked_by_replica.setdefault((peer_i, oid), pair)
    if cohort_probe_order and cohort_layer_deltas_out is not None:
        obs_reps = sorted({r for r, _ in replica_snaps})
        cohort_layer_deltas_out.update(_finalize_cohort_layer_deltas(
            execution, engine, cohort_probe_order, replica_snaps, global_snaps,
            initial_snap, obs_reps, fast_span_only=fast_span_only,
            layer_ops_seen=layer_ops_seen,
        ))
    return skipped_occurrences


def _submit_graph_steps(execution, works, groups, input_ready_ms, inputs):
    steps = {}
    if len(works) > 1 and len(groups) > 1:
        from .runtime.dp_cohort_dedup import is_symmetric_dp_cohort
        if is_symmetric_dp_cohort(execution, works, external_inputs=inputs):
            steps.update(execution.add_group(works, input_ready_ms, external_inputs=inputs))
    if not steps:
        for group in groups:
            selected = {r: works[r] for r in group if r in works}
            if len(selected) > 1:
                steps.update(execution.add_group(selected, input_ready_ms, external_inputs=inputs))
            elif selected:
                r, work = next(iter(selected.items()))
                steps[r] = execution.add(work, r, input_ready_ms, external_inputs=inputs[r])
    return steps


def _run_graph(
    case, ops, graphs, scopes, groups, ctx, book, external, input_ready_ms, *,
    include_submission, trace_limit, fast_span_only, stream_plans, request_views,
    padded_tokens, sequence_layout, timeline_replicas=None, compact=False,
    isolated=False, group_for=None, fast_observer=None,
    l2_fingerprints: dict[str, str] | None = None,
    cohort_probe_order: Sequence[tuple[Any, Any | None]] = (),
    cohort_probe_sinks: Mapping[Any, frozenset[str]] | None = None,
    body_id_map: Mapping[str, Any] | None = None,
    layer_events_by_replica: dict[int, dict[Any, list[tuple[int, Any, Any]]]] | None = None,
    non_body_by_replica: dict[int, list[tuple[Any, Any]]] | None = None,
    tracked_by_replica: dict[tuple[int, str], tuple[Any, Any]] | None = None,
    cohort_layer_deltas_out: dict[Any, dict[str, Any]] | None = None,
):
    from .runtime.exposed_observer import ExposedObserver

    records, streams = [], {}
    # Retain all executed replicas in internal records so asymmetric critical-path
    # attribution stays independent of display timeline_replicas; symmetric DP
    # cohorts still skip peer expansion in expand_dedup_graph_artifacts.
    replica_observer = ExposedObserver(observed_replicas=None)

    def observe(op, replica, program, ready, complete):
        key = _name(replica, op.op_id)
        stream = replica, op.stage, op.stream or "main"
        predecessors = [_name(replica, dep) for dep in op.deps]
        if stream in streams:
            predecessors.append(streams[stream])
        streams[stream] = key
        records.append({
            "id": key, "op": op, "replica": replica, "program": program,
            "predecessors": tuple(dict.fromkeys(predecessors)),
            "ready": ready, "complete": complete,
            "collective_algorithm": getattr(book.select(op), "algorithm", None),
        })

    if stream_plans:
        from .streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(stream_plans, set(graphs))
    from .implementation_selection import graph_selections
    from .network.cost import CostLedger
    op_count = (sum(len(group) for group in ops.values())
                if isinstance(ops, Mapping) else len(ops))
    if fast_span_only:
        on_op = fast_observer
    elif fast_observer is not None:
        def on_op(op, replica, program, ready, complete):
            fast_observer(op, replica, program, ready, complete)
            observe(op, replica, program, ready, complete)
    else:
        on_op = observe
    probe_ctx_ref, replica_snaps, global_snaps, layer_ops_seen = None, {}, {}, {}
    if cohort_probe_order and body_id_map is not None:
        on_op, probe_ctx_ref, replica_snaps, global_snaps, layer_ops_seen = _build_cohort_probe_observer(
            on_op, body_id_map, cohort_probe_order, cohort_probe_sinks=cohort_probe_sinks,
        )
    execution = Execution(case, ctx.cost, recipes=book, bindings=ctx.bindings,
                          ledger=CostLedger(), include_submission=include_submission,
                          on_operator=on_op, trace_limit=trace_limit, evaluation=ctx,
                          accel_eager_attach=op_count >= EAGER_GRAPH_MIN_OPS,
                          stream_plans=stream_plans)
    execution._compact_step = execution.engine._compact_step = not execution.legacy_diagnostics
    execution._fast_span_only = bool(fast_span_only)
    views_source = request_views if request_views is not None else getattr(ops, "request_views", None)
    eff_padded = int(padded_tokens or getattr(ops, "padded_tokens", 0) or 0)
    execution._active_padded_tokens = eff_padded
    execution._active_layout = str(sequence_layout or getattr(ops, "sequence_layout", "") or "")
    engine = execution.engine
    if probe_ctx_ref is not None:
        probe_ctx_ref[0], probe_ctx_ref[1] = execution, engine
    initial_snap = _capture_engine_snapshot(engine, execution) if cohort_probe_order else {}
    if l2_fingerprints is not None:
        l2_fingerprints["before"] = _l2_residency_digest(engine)
    engine.now = input_ready_ms
    inputs = {r: {key: engine.submit(
        _name(r, "input:" + key), release=max(value, input_ready_ms),
    ) for key, value in external.items()
        if any(key in op.deps for op in items)} for r, items in graphs.items()}

    def _views_for(replica: int) -> tuple:
        if isinstance(views_source, Mapping):
            return tuple(views_source.get(replica, ()))
        return tuple(views_source) if views_source else ()

    works = {r: IterationWork(
        items, IterationPlan(_views_for(r)), case.runtime.parallel.pp,
        sum(v.logical_q_len for v in _views_for(r)),
        eff_padded or sum(v.q_len for v in _views_for(r)),
        None,
        "graph", "declared_graph", replay_scope=scopes[r],
        implementation_selections=graph_selections(items),
    ) for r, items in graphs.items()}
    steps = _submit_graph_steps(execution, works, groups, input_ready_ms, inputs)
    if probe_ctx_ref is not None:
        probe_ctx_ref[2] = True
    unique_completions = tuple(dict.fromkeys(step.completion for step in steps.values()))
    engine.advance(until=unique_completions, first=False)
    if l2_fingerprints is not None:
        l2_fingerprints["after"] = _l2_residency_digest(engine)
    skipped_occurrences = _finalize_run_graph_artifacts(
        execution, engine, records, graphs, fast_span_only=fast_span_only,
        timeline_replicas=(None if isolated else timeline_replicas),
        layer_events_by_replica=layer_events_by_replica,
        non_body_by_replica=non_body_by_replica,
        tracked_by_replica=tracked_by_replica,
        cohort_probe_order=cohort_probe_order, replica_snaps=replica_snaps,
        global_snaps=global_snaps, initial_snap=initial_snap,
        cohort_layer_deltas_out=cohort_layer_deltas_out,
        layer_ops_seen=layer_ops_seen,
    )
    return execution, engine, records, steps, stream_plans, skipped_occurrences, replica_observer


def _bind_collective_readiness(case, records, group_for, execution, replica_observer=None):
    from .execution.operator_replay import _collective_participant_replicas
    from .topology import Topology

    # Aggregate recipes retain their rendezvous. Causal transport plans retain
    # rank entry and round dependencies instead of one all-cohort ready gate.
    joins = {}
    topology = getattr(execution, "topology", None)
    for record in records:
        op, r = record["op"], record["replica"]
        if not op.metadata:
            continue
        meta = dict(op.metadata)
        axis = meta.get("group_axis")
        if not axis:
            continue
        if topology is None:
            topology = Topology(case.machine, case.runtime.parallel)
        participants = _collective_participant_replicas(topology, op, r)
        if len(participants) <= 1:
            continue
        grp = (
            tuple(meta["group_ranks"])
            if axis == "local_tp" and meta.get("group_ranks")
            else participants
        )
        joins.setdefault((grp, op.op_id), []).append(record)
    for join_key, participants in joins.items():
        if all(item["collective_algorithm"] for item in participants):
            for item in participants:
                item["joint_collective"] = True
            continue
        # A real native cohort owns its own launch-local readiness. Use the
        # actual launch record, not a family label: a plan that merely emits a
        # native-looking op is not evidence that peer work ran.
        if execution.native_group_launches.get(participants[0]["op"].op_id):
            for item in participants:
                item["native_local_ready"] = True
            continue
        dependencies = tuple(dict.fromkeys(dep for item in participants for dep in item["predecessors"]))
        ready_ms = max(item["ready"].time for item in participants)
        if replica_observer is not None:
            peer_ready = replica_observer.collective_peer_ready_ms(join_key)
            if peer_ready is not None and peer_ready > ready_ms:
                ready_ms = peer_ready
        for item in participants:
            item["predecessors"] = dependencies
            item["collective_ready_ms"] = ready_ms

    return joins


def _price_isolated_graph(case, graphs, joins, scopes, book, primitives, ctx, stream_plans):
    from .execution.operator_replay import cohort_operator_costs, operator_costs, physical_id
    costs, durations, warm_durations, cohort_cache = [], {}, {}, {}
    for participants in joins.values():
        if not participants[0].get("joint_collective"):
            continue
        signature = tuple((item["replica"], item["op"].stage, physical_id(item["op"]))
                          for item in participants)
        if signature not in cohort_cache:
            report = cohort_operator_costs(
                case, {item["replica"]: item["op"] for item in participants},
                recipes=book, primitives=primitives, replay_scope=scopes,
                evaluation=ctx, stream_plans=stream_plans)
            report["id"] = f"cohort{len(cohort_cache)}"
            report["occurrences"] = 0
            for row in report["operators"]:
                row.update(cohort_id=report["id"], occurrences=0, total_ms=0)
                costs.append(row)
            cohort_cache[signature] = report
        report = cohort_cache[signature]
        report["occurrences"] += 1
        for item, row in zip(participants, report["operators"], strict=False):
            row["occurrences"] += 1
            row["total_ms"] += row["duration_ms"]
            item["joint_isolated_ms"] = row["duration_ms"]
            item["cohort_id"] = report["id"]
    joint_nodes = {(item["replica"], item["op"].op_id)
                   for members in joins.values() for item in members
                   if item.get("joint_collective")}
    for r, items in graphs.items():
        local = tuple(op for op in items if (r, op.op_id) not in joint_nodes)
        report = operator_costs(case, local, recipes=book, primitives=primitives,
                                replay_scope=scopes[r], replica=r,
                                evaluation=ctx, stream_plans=stream_plans,
                                _compute_warm=True)
        for row in report["operators"]:
            costs.append({"replica": r, **row})
            row_stream = (row["operator"].get("stream") or "main") if stream_plans else ""
            key = (r, row["operator"]["stage"], row["physical_id"], row_stream)
            cold_ms = float(row["duration_ms"])
            durations[key] = cold_ms
            warm_durations[key] = float(row.get("warm_duration_ms", cold_ms))
    isolated_sum = sum(row["total_ms"] for row in costs)
    return costs, durations, warm_durations, isolated_sum, cohort_cache


def _compulsory_cold_roots(records: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """Return IDs of records guaranteed to start with cold die-local L2 cache."""
    by_stage: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    for rec in records:
        if rec.get("_peer_only"):
            continue
        by_stage.setdefault((int(rec["replica"]), int(rec["op"].stage)), []).append(rec)
    cold_roots: set[str] = set()
    for group in by_stage.values():
        ids = {rec["id"] for rec in group}
        succ: dict[str, list[str]] = {rid: [] for rid in ids}
        roots: list[str] = []
        for rec in group:
            rid = rec["id"]
            preds = [p for p in rec["predecessors"] if p in ids]
            if not preds:
                roots.append(rid)
            for p in preds:
                succ[p].append(rid)
        if len(roots) != 1:
            continue
        root = roots[0]
        seen = {root}
        queue = deque([root])
        while queue:
            cur = queue.popleft()
            for nxt in succ.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        if len(seen) == len(ids):
            cold_roots.add(root)
    return frozenset(cold_roots)


def _accumulate_compact_record(profile, record, ready_ms, complete_ms, elapsed,
                               metadata, boundary, native_payload,
                               isolated, durations, warm_durations, cold_roots,
                               stream_plans, physical_id):
    op, r = record["op"], record["replica"]
    profile["operator_events"] += 1
    family = profile["by_family"].setdefault(
        op.family, {"operator_events": 0, "elapsed_ms": 0.0, "replicas": {}})
    family["operator_events"] += 1
    family["elapsed_ms"] += elapsed
    rank_totals = profile["by_rank"].setdefault(
        r, {"operator_events": 0, "elapsed_ms": 0.0,
            "ready_ms": ready_ms, "complete_ms": complete_ms})
    rank_totals["operator_events"] += 1
    rank_totals["elapsed_ms"] += elapsed
    rank_totals["ready_ms"] = min(rank_totals["ready_ms"], ready_ms)
    rank_totals["complete_ms"] = max(rank_totals["complete_ms"], complete_ms)
    layer_totals = profile["by_layer"].setdefault(
        op.layer, {"operator_events": 0, "elapsed_ms": 0.0})
    layer_totals["operator_events"] += 1
    layer_totals["elapsed_ms"] += elapsed
    # One canonical operator entry, with each replica's actual declared
    # identity and source boundaries retained below it. No synthetic
    # histogram and no first-rank label leaking onto another rank.
    identity = f"s{op.stage}:{op.op_id}"
    stats = profile["by_operator"].get(identity)
    if stats is None:
        stats = {
            "op_id": op.op_id, "stage": op.stage,
            "operator_events": 0, "ready_ms": ready_ms,
            "complete_ms": complete_ms, "elapsed_ms": 0.0,
            "replicas": {},
        }
        profile["by_operator"][identity] = stats
    stats["operator_events"] += 1
    stats["ready_ms"] = min(stats["ready_ms"], ready_ms)
    stats["complete_ms"] = max(stats["complete_ms"], complete_ms)
    stats["elapsed_sum_ms"] = stats.get("elapsed_sum_ms", 0.0) + elapsed
    stats["elapsed_ms"] = max(stats.get("elapsed_ms", 0.0), elapsed)
    rank = stats["replicas"].get(r)
    if rank is None:
        rank = {
            "operator_events": 0, "ready_ms": ready_ms,
            "complete_ms": complete_ms, "elapsed_ms": 0.0,
            "family": op.family, "layer": op.layer,
            "stream": op.stream or "main",
            "phase": op.phase, "recipe": op.recipe,
            "program": record["program"],
            "source_boundary": op.source_boundary,
        }
        stats["replicas"][r] = rank
    if native_payload is not None:
        rank["native_call"] = native_payload
    rank["operator_events"] += 1
    rank["ready_ms"] = min(rank["ready_ms"], ready_ms)
    rank["complete_ms"] = max(rank["complete_ms"], complete_ms)
    rank["elapsed_ms"] += elapsed
    for key in ("fusion_role", "fusion_group_key", "native_kind"):
        if key in metadata:
            rank[key] = metadata[key]
    rank.update(matrix_wrapper_projection(metadata))
    if boundary:
        rank["native_implementation"] = boundary.get("native")
        rank["physical_source_program"] = (
            metadata.get("fusion_program_profile")
            or metadata.get("fusion_source_profile")
            or boundary.get("program_profile") or boundary.get("traffic_profile"))
    if record.get("joint_collective"):
        rank["collective_algorithm"] = record["collective_algorithm"]
    if record.get("native_local_ready"):
        rank["native_local_ready_ms"] = record["ready"].time
    if "collective_ready_ms" in record:
        wait = ready_ms - record["ready"].time
        rank["local_ready_ms"] = record["ready"].time
        rank["rendezvous_wait_ms"] = max(rank.get("rendezvous_wait_ms", 0.0), wait)
        rank["rendezvous_events"] = rank.get("rendezvous_events", 0) + 1
    if isolated:
        if record.get("joint_collective"):
            iso = record["joint_isolated_ms"]
            record["isolated_ms"] = iso
            record["precedence_ms"] = 0
            rank.update(cohort_id=record["cohort_id"],
                        isolation_boundary="complete_collective_cohort")
        else:
            op_stream = (op.stream or "main") if stream_plans else ""
            key = (r, op.stage, physical_id(op), op_stream)
            iso = 0 if op.family == "barrier" else durations[key]
            record["isolated_ms"] = iso
            if op.family != "barrier" and record["id"] not in cold_roots:
                warm_ms = warm_durations.get(key, iso)
                if warm_ms + 1e-12 < iso:
                    record["precedence_ms"] = warm_ms
        rank["isolated_ms"] = rank.get("isolated_ms", 0.0) + iso
        stats["isolated_ms"] = stats.get("isolated_ms", 0.0) + iso
        family["isolated_ms"] = family.get("isolated_ms", 0.0) + iso
    family_rank = family["replicas"].setdefault(
        r, {"operator_events": 0, "elapsed_ms": 0.0,
            "ready_ms": ready_ms, "complete_ms": complete_ms})
    family_rank["operator_events"] += 1
    family_rank["elapsed_ms"] += elapsed
    family_rank["ready_ms"] = min(family_rank["ready_ms"], ready_ms)
    family_rank["complete_ms"] = max(family_rank["complete_ms"], complete_ms)


def _annotate_isolated_precedence(records, durations, warm_durations, stream_plans):
    """Populate isolated and warm-admissible precedence times on every DAG record."""
    from .execution.operator_replay import physical_id

    cold_roots = _compulsory_cold_roots(records)
    for record in records:
        op, r = record["op"], record["replica"]
        if record.get("joint_collective"):
            record["isolated_ms"] = record["joint_isolated_ms"]
            record["precedence_ms"] = 0
            continue
        op_stream = (op.stream or "main") if stream_plans else ""
        key = (r, op.stage, physical_id(op), op_stream)
        cold_ms = 0 if op.family == "barrier" else durations[key]
        record["isolated_ms"] = cold_ms
        if op.family != "barrier" and record["id"] not in cold_roots:
            warm_ms = warm_durations.get(key, cold_ms)
            if warm_ms + 1e-12 < cold_ms:
                record["precedence_ms"] = warm_ms
    return cold_roots


def _graph_operator_rows(
    records, duration, compact, isolated, durations, warm_durations, stream_plans,
    *, cold_roots=None,
):
    from .execution.operator_replay import physical_id
    if cold_roots is None:
        cold_roots = _compulsory_cold_roots(records) if isolated else frozenset()
    profile = None
    if compact:
        profile = {
            "duration_ms": duration, "operator_events": 0,
            "by_family": {}, "by_operator": {},
            "by_rank": {}, "by_layer": {},
        }
    rows = []
    for record in records:
        op, r = record["op"], record["replica"]
        ready_ms = record.get("collective_ready_ms", record["ready"].time)
        complete_ms = record["complete"].time
        elapsed = complete_ms - ready_ms
        # Copy declared identities, not nested phase DAGs or guessed name roles.
        metadata = dict(op.metadata)
        boundary = metadata.get("fusion_boundary", {})
        # One normalized actual-invocation descriptor for the per-event row and
        # the compact per-rank projection. It is metadata, never priced work.
        native_call = bind_native_call(op)
        native_payload = native_call.to_dict() if native_call is not None else None
        if compact:
            _accumulate_compact_record(
                profile, record, ready_ms, complete_ms, elapsed,
                metadata, boundary, native_payload,
                isolated, durations, warm_durations, cold_roots,
                stream_plans, physical_id)
            continue
        phys_id = physical_id(op)
        row = {
            "id": record["id"], "replica": r, "op_id": op.op_id, "family": op.family,
            "recipe": op.recipe, "program": record["program"], "stage": op.stage,
            "layer": op.layer, "stream": op.stream or "main", "phase": op.phase,
            "physical_id": phys_id,
            "source_boundary": op.source_boundary, "predecessors": list(record["predecessors"]),
            "ready_ms": ready_ms, "complete_ms": record["complete"].time,
            "elapsed_ms": record["complete"].time - ready_ms,
        }
        for key in ("fusion_role", "fusion_group_key", "native_kind"):
            if key in metadata:
                row[key] = metadata[key]
        row.update(matrix_wrapper_projection(metadata))
        if native_payload is not None:
            row["native_call"] = native_payload
        if boundary:
            row["native_implementation"] = boundary.get("native")
            row["physical_source_program"] = (
                metadata.get("fusion_program_profile") or metadata.get("fusion_source_profile")
                or boundary.get("program_profile") or boundary.get("traffic_profile"))
        if record.get("joint_collective"):
            row["collective_algorithm"] = record["collective_algorithm"]
        if "collective_ready_ms" in record:
            row["local_ready_ms"] = record["ready"].time
            row["rendezvous_wait_ms"] = ready_ms - record["ready"].time
        if isolated:
            if record.get("joint_collective"):
                row.update(
                    isolated_ms=record["joint_isolated_ms"],
                    precedence_ms=0, cohort_id=record["cohort_id"],
                    isolation_boundary="complete_collective_cohort")
            else:
                op_stream = (op.stream or "main") if stream_plans else ""
                key = (r, op.stage, phys_id, op_stream)
                cold_ms = 0 if op.family == "barrier" else durations[key]
                row["isolated_ms"] = cold_ms
                if op.family != "barrier" and record["id"] not in cold_roots:
                    warm_ms = warm_durations.get(key, cold_ms)
                    if warm_ms + 1e-12 < cold_ms:
                        row["precedence_ms"] = warm_ms
        rows.append(row)
    return rows, profile


def _isolated_operator_profile(costs, isolated_sum):
    isolated_profile = {
        "operator_sum_ms": isolated_sum,
        "by_family": {}, "by_operator": {},
    }
    for row in costs:
        operator = row["operator"]
        replica = row.get("replica")
        key = (f"r{replica}:{operator['op_id']}" if replica is not None
               else f"{row.get('cohort_id', 'cohort')}:{operator['op_id']}")
        item = isolated_profile["by_operator"].setdefault(key, {
            "replica": replica, "op_id": operator["op_id"],
            "family": operator["family"], "stage": operator["stage"],
            "layer": operator["layer"], "physical_id": row["physical_id"],
            "occurrences": 0, "total_ms": 0.0,
        })
        item["occurrences"] += row["occurrences"]
        item["total_ms"] += row["total_ms"]
        family = isolated_profile["by_family"].setdefault(
            operator["family"], {"occurrences": 0, "total_ms": 0.0})
        family["occurrences"] += row["occurrences"]
        family["total_ms"] += row["total_ms"]
    return isolated_profile


def _record_native_bridge(case, records, execution_summary, profile):
    native_records = [
        record for record in records
        if (record["op"].family in {"mc2_transport", "mc2_protocol"}
            or "mc2_phase" in dict(record["op"].metadata))
    ]
    native_groups = list(execution_summary.get("native_groups", ()) or ())
    if native_records:
        launched_ids = {group["op_id"] for group in native_groups}
        launched = [record for record in native_records
                    if record["op"].op_id in launched_ids]
        protocol = [record for record in native_records
                    if record["op"].op_id not in launched_ids]
        bases = sorted({
            str(basis) for group in native_groups
            for basis in (group.get("payload_basis") or {}).values()})
        source_basis = next(
            (basis for basis in bases if "source_force_eplb" in basis),
            next((basis for basis in bases if basis != "actual_zero"),
                 bases[0] if bases else "unknown"))
        for record in native_records:
            if source_basis != "unknown":
                break
            meta = dict(record["op"].metadata)
            for key in ("source_force_eplb", "source_token_mask"):
                source = meta.get(key)
                if isinstance(source, Mapping) and source.get("basis"):
                    source_basis = str(source["basis"])
                    break
        exact = bool(native_groups) and all(
            basis.startswith("source_force_eplb") or basis == "actual_zero"
            for group in native_groups
            for basis in (group.get("payload_basis") or {}).values())
        expectation = any(
            basis not in {"actual_zero"} and
            not basis.startswith("source_force_eplb")
            for group in native_groups
            for basis in (group.get("payload_basis") or {}).values())
        directed = sum(int(group.get("directed_edges", 0))
                       for group in native_groups)
        tp = int(case.runtime.parallel.tp)
        bridge_status = "actual" if launched else "partial"
        bridge_reason = ("" if launched else
                         "ordinary_frontend_native_group_not_materialized")
        profile["native_bridge"] = {
            "status": bridge_status,
            "reason": bridge_reason,
            "source_basis": source_basis,
            "known_vs_expected": (
                "not_materialized" if not launched else
                "declared_destination_expectation" if expectation else
                "exact_directed_source_frames" if exact and directed else
                "exact_zero_source_frames" if exact else "unknown"),
            "physical_tp_scope": ("resolved" if tp == 1 else
                                  "unresolved_tp_rank_mapping"),
            "native_operators": len(launched),
            "native_launch_groups": len(native_groups),
            "native_kernel_calls": len(native_groups),
            "launch_modes": sorted({
                str(group.get("launch_mode", ""))
                for group in native_groups if group.get("launch_mode")}),
            "protocol_operators": len(protocol),
            "directed_edges": directed,
            "directed_frames": sum(int(group.get("directed_frames", 0))
                                   for group in native_groups),
            "transport_tx_bytes": sum(float(group.get(
                "transport_tx_bytes", 0.0)) for group in native_groups),
            "transport_rx_bytes": sum(float(group.get(
                "transport_rx_bytes", 0.0)) for group in native_groups),
            "transport_frames": sum(int(group.get(
                "transport_frames", 0)) for group in native_groups),
            "transport_edges": sum(int(group.get(
                "transport_edges", 0)) for group in native_groups),
            "total_edges": sum(int(group.get(
                "total_edges", 0)) for group in native_groups),
            "payload_edges": sum(int(group.get(
                "payload_edges", 0)) for group in native_groups),
            "count_edges": sum(int(group.get(
                "count_edges", 0)) for group in native_groups),
            "operators": native_groups,
        }


def _critical_exposed_replica(graphs, records, steps) -> int:
    """Select the latest-completing observed replica (lowest ID on ties)."""
    observed_end: dict[int, float] = {}
    non_barrier: set[int] = set()
    for record in records:
        if record.get("_peer_only"):
            continue
        rep = int(record["replica"])
        end_ms = float(record["complete"].time)
        prev = observed_end.get(rep)
        if prev is None or end_ms > prev:
            observed_end[rep] = end_ms
        if record["op"].family != "barrier":
            non_barrier.add(rep)
    candidates = non_barrier or set(observed_end)
    if not candidates:
        return min(graphs)

    def _rank_key(rep: int) -> tuple[float, int]:
        step = steps.get(rep) if steps else None
        end_ms = float(step.completion.time) if step is not None else observed_end[rep]
        return (end_ms, -rep)

    return max(candidates, key=_rank_key)


def _assemble_graph_result(
    case, graphs, records, steps, execution, engine, rows, profile,
    resources, head, *, compact, isolated, costs, isolated_sum,
    isolated_profile, cohort_cache, external_times, input_ready_ms,
    duration, audit_allocations,
):
    execution_summary = execution.summary()
    parameter_summary = execution.cost.summary()
    if compact:
        result = {
            **head, "resources": resources,
            "execution": execution_summary, "parameters": parameter_summary,
        }
        profile["steps_by_replica"] = {
            replica: {
                "start_ms": step.start_ms,
                "device_end_ms": step.device_complete.time,
                "end_ms": step.completion.time,
            }
            for replica, step in steps.items()
        }
        _record_native_bridge(case, records, execution_summary, profile)
        result.update(
            result_mode="compact", profile=profile,
            event_profile=bounded_event_profile(engine),
            timeline_omitted=True, events_omitted=True,
        )
    else:
        # Keep the historical detailed key order byte-for-byte.
        result = {
            **head, "timeline": rows, "resources": resources,
            "execution": execution_summary, "parameters": parameter_summary,
            "events": list(engine.trace),
        }
        evicted_spans = getattr(engine, "_evicted_service_spans", None)
        if evicted_spans:
            result["evicted_service_spans"] = {
                key: tuple(spans) for key, spans in evicted_spans.items()
            }
    if graphs:
        exposed_rep = _critical_exposed_replica(graphs, records, steps)
        result.update(_exposed_breakdown(
            records, duration, input_ready_ms, exposed_rep,
            stage_rates_by_key=_stage_role_rates(execution)))
    else:
        result.update(unavailable_breakdown(
            "exposed_operator_intervals_missing", boundary="device_step"))
    if isolated:
        path = _precedence_bound(records, external_times, input_ready_ms)
        capacity_bound = max((row["capacity_bound_ms"] for row in resources), default=0)
        result["isolated"] = {
            "boundary": "sum_of_isolated_device_programs",
            "operator_sum_ms": isolated_sum,
            **({"by_family": isolated_profile["by_family"],
                "by_operator": isolated_profile["by_operator"],
                "operators_omitted": True}
               if compact else {"operators": costs}),
            **({"collective_cohorts": [
                {key: value for key, value in report.items() if key != "operators"}
                for report in cohort_cache.values()
            ], "sum_interpretation": "sum_of_replica_representative_completion_spans"}
               if cohort_cache else {}),
        }
        result["bounds"] = {
            "precedence": path, "resource_capacity_ms": capacity_bound,
            "combined_ms": max(path["duration_ms"], capacity_bound),
            "interpretation": "lower_bounds_for_this_declared_graph_not_optimization_savings",
        }
    if audit_allocations:
        # Bounded real grant/release evidence for shared-pool admission.
        result["allocation_trace"] = tuple(getattr(engine, "allocation_trace", ()))
    return result


def _cohort_step_context(execution, graphs, steps):
    dedup_meta = getattr(execution, "_dedup_cohorts", None) or ()
    dedup_peers = {int(peer) for entry in dedup_meta for peer in entry.get("peers", ())}
    recorded = [int(r) for r in graphs if int(r) not in dedup_peers]
    windows = {}
    for rep_i, step in (steps or {}).items():
        commits = {
            str(req): float(ev.time)
            for req, ev in (getattr(step, "declared_commits", None) or {}).items()
            if getattr(ev, "time", None) is not None
        }
        deliveries = {
            str(req): float(ev.time)
            for req, ev in (getattr(step, "client_deliveries", None) or {}).items()
            if getattr(ev, "time", None) is not None
        }
        if commits or deliveries:
            windows[int(rep_i)] = {"commits": commits, "deliveries": deliveries}
    return recorded, windows


def _build_fast_span_result(
    case, execution, engine, graphs, replay_scope, *,
    scopes=None, steps=None,
    include_submission, input_ready_ms, end, duration,
    replica_bounds_map, replica_non_body_map, replica_complete_map,
    tracked_by_rep, l2_fingerprints, cohort_layer_deltas,
):
    summary = execution.summary()
    out_fast = {
        "schema": "mindie-sim.graph/1", **model_coverage(case.model),
        "boundary": ("submitted_device_graph" if include_submission else "device_graph"),
        "input_ready_ms": input_ready_ms, "complete_ms": end,
        "duration_ms": duration, "replicas": list(graphs),
        "replay_scope": replay_scope,
        **({"replay_scope_by_replica": scopes} if scopes is not None else {}),
        "operator_occurrences": 0, "resources": [],
        "execution": summary,
        "engine_backend": summary.get("accel_backend"),
        "accel_status": accel_status(engine.accel_status()),
        "fast_span_only": True,
    }
    if replica_bounds_map is not None:
        r0 = min(replica_bounds_map, default=0)
        out_fast["layer_bounds"] = replica_bounds_map.get(r0, {})
        out_fast["replica_layer_bounds"] = replica_bounds_map
        out_fast["non_body_bounds"] = (replica_non_body_map or {}).get(r0, [])
        out_fast["replica_non_body_bounds"] = replica_non_body_map or {}
        out_fast["replica_complete_ms"] = replica_complete_map
        recorded, windows = _cohort_step_context(execution, graphs, steps)
        out_fast["_dedup_recorded_replicas"] = recorded
        if windows:
            out_fast["_replica_step_windows"] = windows
        if tracked_by_rep:
            out_fast["tracked_op_elapsed_ms"] = {
                oid: float(c.time) - float(r.time)
                for (rep_i, oid), (r, c) in tracked_by_rep.items()
                if rep_i == r0
            }
            out_fast["replica_tracked_op_elapsed_ms"] = {
                (rep_i, oid): float(c.time) - float(r.time)
                for (rep_i, oid), (r, c) in tracked_by_rep.items()
            }
    if l2_fingerprints is not None:
        out_fast["l2_residency_fingerprints"] = (
            l2_fingerprints.get("before", ""),
            l2_fingerprints.get("after", ""),
        )
    if cohort_layer_deltas:
        out_fast["cohort_layer_deltas"] = cohort_layer_deltas
    return out_fast


def _attach_cohort_graph_metadata(
    assembled, graphs, records, execution, body_id_map,
    l2_fingerprints, replica_bounds_map, replica_non_body_map,
    replica_complete_map, cohort_layer_deltas,
    tracked_by_rep=None, steps=None,
):
    if l2_fingerprints is not None:
        assembled["l2_residency_fingerprints"] = (
            l2_fingerprints.get("before", ""),
            l2_fingerprints.get("after", ""),
        )
    if replica_bounds_map is not None:
        assembled["replica_layer_bounds"] = replica_bounds_map
        assembled["replica_non_body_bounds"] = replica_non_body_map or {}
        assembled["replica_complete_ms"] = replica_complete_map
        recorded, windows = _cohort_step_context(execution, graphs, steps)
        assembled["_dedup_recorded_replicas"] = recorded
        if windows:
            assembled["_replica_step_windows"] = windows
    if tracked_by_rep:
        r0 = min(replica_bounds_map, default=0) if replica_bounds_map else min(graphs, default=0)
        assembled["tracked_op_elapsed_ms"] = {
            oid: float(c.time) - float(r.time)
            for (rep_i, oid), (r, c) in tracked_by_rep.items()
            if rep_i == r0
        }
        assembled["replica_tracked_op_elapsed_ms"] = {
            (rep_i, oid): float(c.time) - float(r.time)
            for (rep_i, oid), (r, c) in tracked_by_rep.items()
        }
    if not cohort_layer_deltas:
        return assembled
    exposed_rep = _critical_exposed_replica(graphs, records, steps)
    stage_rates = _stage_role_rates(execution)
    for rep_key, delta_info in cohort_layer_deltas.items():
        rep_recs = [
            rec for rec in records
            if rec["replica"] == exposed_rep and not rec.get("_peer_only")
            and body_id_map is not None and body_id_map.get(rec["op"].op_id) == rep_key
        ]
        if rep_recs:
            r_lo = min(float(rec.get("collective_ready_ms", rec["ready"].time)) for rec in rep_recs)
            r_hi = max(float(rec["complete"].time) for rec in rep_recs)
            eb = _exposed_breakdown(
                rep_recs, max(0.0, r_hi - r_lo), r_lo, exposed_rep,
                stage_rates_by_key=stage_rates,
            )
            delta_info["exposed_breakdown_ms"] = dict(eb.get("exposed_breakdown_ms") or {})
            delta_info["exposed_breakdown_basis"] = dict(eb.get("exposed_breakdown_basis") or {})
            delta_info["exposed_available"] = bool((eb.get("exposed_breakdown_basis") or {}).get("available"))
    assembled["cohort_layer_deltas"] = cohort_layer_deltas
    return assembled


def _replica_graph_times(steps, layer_events_by_rep, non_body_by_rep):
    replica_bounds_map = (
        {
            rep_i: {
                lyr: (evs[0][0], min(float(r.time) for _, r, _ in evs), max(float(c.time) for _, _, c in evs))
                for lyr, evs in rep_map.items() if evs
            }
            for rep_i, rep_map in layer_events_by_rep.items()
        }
        if layer_events_by_rep is not None else None
    )
    replica_non_body_map = (
        {rep_i: [(float(r.time), float(c.time)) for r, c in evs]
         for rep_i, evs in non_body_by_rep.items()}
        if non_body_by_rep is not None else None
    )
    replica_complete_map = {int(r): float(step.completion.time) for r, step in steps.items()}
    return replica_bounds_map, replica_non_body_map, replica_complete_map


def _graph_result_summary(
    case, graphs, records, engine, replay_scope, scopes, skipped_occurrences,
    *, include_submission, input_ready_ms, end, duration,
):
    resources = [{
        "resource": name, "work": amount, "unit": engine.resources[name].unit,
        "capacity_per_ms": engine.resources[name].rate,
        "capacity_bound_ms": amount / engine.resources[name].rate,
        "busy_ms": engine.busy_ms[name],
    } for name, amount in engine.serviced.items() if amount and "stream_quota@" not in name]
    resources.sort(key=lambda row: row["capacity_bound_ms"], reverse=True)
    accel_view = engine.accel_status()
    head = {
        "schema": "mindie-sim.graph/1", **model_coverage(case.model),
        "engine_backend": accel_view.get("accel_backend"),
        "accel_status": accel_status(accel_view),
        "boundary": "submitted_device_graph" if include_submission else "device_graph",
        "input_ready_ms": input_ready_ms, "complete_ms": end, "duration_ms": duration,
        "replicas": list(graphs), "replay_scope": replay_scope, "replay_scope_by_replica": scopes,
        "operator_occurrences": sum(
            record["op"].family != "barrier" and not record.get("_peer_only") for record in records
        ) + skipped_occurrences,
    }
    return resources, head


def graph_costs(case, ops, *, recipes=None, primitives=None, external_inputs=None,
                input_ready_ms=0, include_submission=False, replay_scope=None,
                isolated=True, trace_limit=0, compact=False,
                audit_allocations=False, evaluation=None,
                fast_span_only=False, stream_plans=None,
                request_views=None, padded_tokens=0, sequence_layout="",
                timeline_replicas=None, layer_span_body_ids=None,
                fast_track_op_ids=(), cohort_probe_order=(),
                cohort_probe_sinks=None, expanded=False):
    """Run a declared DAG or replica->DAG mapping without a request scheduler."""
    from .body_defaults import consume_target_declaration
    from .operators.diffusion.dit import DenoisingGraphs
    case = consume_target_declaration(parse_case(case), ops)
    if input_ready_ms < 0 or not math.isfinite(input_ready_ms):
        raise ValueError("graph_input_ready_time_must_be_finite_and_nonnegative")
    external = {} if external_inputs is None else dict(external_inputs)
    if any(value < 0 or not math.isfinite(value) for value in external.values()):
        raise ValueError("graph_external_input_time_must_be_finite_and_nonnegative")
    from .evaluation import EvaluationContext, context_for
    ctx = (context_for(case, evaluation, recipes) if evaluation is not None
           else EvaluationContext.create(case, recipes, primitives))
    from .operators.recipe_book import recipe_book_from_mapping
    book = recipes or recipe_book_from_mapping(case.runtime.kernels)
    graphs, scopes, replay_scope, groups, group_for = _prepare_graphs(
        case, ops, book, replay_scope, external, expanded=expanded)
    external_times = {_name(r, key): max(value, input_ready_ms)
                      for r in graphs for key, value in external.items()}
    keep_replicas = (
        frozenset(int(r) for r in timeline_replicas)
        if timeline_replicas is not None else None
    )
    body_id_map = (
        (layer_span_body_ids if isinstance(layer_span_body_ids, Mapping)
         else {oid: ("target", -1) for oid in layer_span_body_ids})
        if layer_span_body_ids is not None else None
    )
    fast_observer, layer_events_by_rep, non_body_by_rep, tracked_by_rep = (
        _make_fast_layer_observer(body_id_map, track_op_ids=fast_track_op_ids)
        if body_id_map is not None else (None, None, None, None)
    )
    l2_fingerprints = {} if layer_span_body_ids is not None else None
    cohort_layer_deltas: dict[Any, dict[str, Any]] = {}
    execution, engine, records, steps, stream_plans, skipped_occurrences, replica_observer = _run_graph(
        case, ops, graphs, scopes, groups, ctx, book, external, input_ready_ms,
        include_submission=include_submission, trace_limit=trace_limit,
        fast_span_only=fast_span_only, stream_plans=stream_plans,
        request_views=request_views, padded_tokens=padded_tokens, sequence_layout=sequence_layout,
        timeline_replicas=keep_replicas, compact=compact, isolated=isolated,
        group_for=group_for, fast_observer=fast_observer,
        l2_fingerprints=l2_fingerprints,
        cohort_probe_order=cohort_probe_order,
        cohort_probe_sinks=cohort_probe_sinks,
        body_id_map=body_id_map,
        layer_events_by_replica=layer_events_by_rep,
        non_body_by_replica=non_body_by_rep,
        tracked_by_replica=tracked_by_rep,
        cohort_layer_deltas_out=cohort_layer_deltas)
    try:
        end = max((step.completion.time for step in steps.values()), default=input_ready_ms)
        duration = end - input_ready_ms
        replica_bounds_map, replica_non_body_map, replica_complete_map = _replica_graph_times(
            steps, layer_events_by_rep, non_body_by_rep,
        )
        if fast_span_only:
            return _build_fast_span_result(
                case, execution, engine, graphs, replay_scope,
                scopes=scopes, steps=steps,
                include_submission=include_submission, input_ready_ms=input_ready_ms,
                end=end, duration=duration, replica_bounds_map=replica_bounds_map,
                replica_non_body_map=replica_non_body_map, replica_complete_map=replica_complete_map,
                tracked_by_rep=tracked_by_rep, l2_fingerprints=l2_fingerprints,
                cohort_layer_deltas=cohort_layer_deltas,
            )
        joins = _bind_collective_readiness(case, records, group_for, execution, replica_observer=replica_observer)
        costs, durations, warm_durations, isolated_sum, cohort_cache = [], {}, {}, 0.0, {}
        if isolated:
            costs, durations, warm_durations, isolated_sum, cohort_cache = _price_isolated_graph(
                case, graphs, joins, scopes, book, primitives, ctx, stream_plans)
        cold_roots = (
            _annotate_isolated_precedence(records, durations, warm_durations, stream_plans)
            if isolated else frozenset()
        )
        row_records = (
            [record for record in records if not record.get("_peer_only") and record["replica"] in keep_replicas]
            if (keep_replicas is not None and not compact) else records
        )
        rows, profile = _graph_operator_rows(
            row_records, duration, compact, isolated, durations, warm_durations, stream_plans,
            cold_roots=cold_roots,
        )
        isolated_profile = None
        if compact and isolated:
            isolated_profile = _isolated_operator_profile(costs, isolated_sum)
            costs = []
        resources, head = _graph_result_summary(
            case, graphs, records, engine, replay_scope, scopes, skipped_occurrences,
            include_submission=include_submission, input_ready_ms=input_ready_ms, end=end, duration=duration,
        )
        if isinstance(ops, DenoisingGraphs):
            head["denoising"] = ops.cost_summary(case, graphs, duration)
        assembled = _assemble_graph_result(
            case, graphs, records, steps, execution, engine, rows, profile,
            resources, head, compact=compact, isolated=isolated, costs=costs,
            isolated_sum=isolated_sum, isolated_profile=isolated_profile,
            cohort_cache=cohort_cache, external_times=external_times,
            input_ready_ms=input_ready_ms, duration=duration, audit_allocations=audit_allocations,
        )
        return _attach_cohort_graph_metadata(
            assembled, graphs, records, execution, body_id_map,
            l2_fingerprints, replica_bounds_map, replica_non_body_map,
            replica_complete_map, cohort_layer_deltas,
            tracked_by_rep=tracked_by_rep, steps=steps,
        )
    finally:
        if hasattr(engine, "close"):
            engine.close()
