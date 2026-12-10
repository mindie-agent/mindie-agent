# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C7 rank-local collective readiness and observed context.

[Role]
  Read real Ascend profiler DB rows for HCCL ``COMMUNICATION_OP`` calls inside
  explicit time windows and expose per-rank entry/completion, actual typed
  operation bytes, causally joined unambiguous native children, observed waits,
  and recorded same-stream order.

[Invariants]
  * ``TASK.taskId`` is a task ordinal, never a ``STRING_IDS`` key.  Native
    names come from ``COMPUTE_TASK_INFO`` / ``COMMUNICATION_TASK_INFO`` /
    ``COMMUNICATION_SCHEDULE_TASK_INFO`` via unambiguous ``globalTaskId``;
    repeated ``globalTaskId`` occurrences across ``TASK`` or child tables stay
    unjoined and emit ``ambiguous_global_task_id``.
  * Disjoint windows are queried as disjoint intervals, never collapsed into a
    single ``[min(start), max(end)]`` span.
  * SQLite failures and shared wall-clock deadline expiries across SQLite and
    Python loops raise ``ProfilerQueryError`` rather than returning ``[]``.

[Timeouts & Locks]
  Read-only SQLite via ``sql.open_readonly`` plus shared monotonic deadline and
  ``O(log N + K)`` interval indexing with bounded detail caps; zero held locks.

[Side-Effect Policy]
  Reads selected source DBs and returns plain records; writes nothing.
"""

from __future__ import annotations

import re
import sqlite3
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from mindie_agent.contracts.capture_evidence import CaptureReference
from mindie_agent.contracts.communication import (
    CollectiveKind,
    CollectiveMeasurement,
    RankPlacement,
    SampledLink,
)
from mindie_agent.core.ascend_communication import (
    COLLECTIVE_MATCH_NS,
    collective_kind,
    matching_intervals,
    read_communication,
    read_sampled_links,
    trace_communication,
)
from mindie_agent.core.io import sha256_file_with_size

from ..sources.capture_bundle import capture_reference, read_capture_evidence
from ..sources.comm_normalize import (
    CollectiveCallIdentity,
    classify_comm_event_role,
    collective_call_identity,
)
from ..sources.events import (
    Event,
    Observation,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
)
from ..sources.sources_csv import CsvSource, probe_csv
from ..sources.sources_trace_stream import iter_trace_events
from ..sources.sql import open_readonly
from .accounting import merge_intervals, subtract_length, union_length
from .analyze_windows import parallel_map
from .classify import collective_event_binding, event_comm_role
from .collective_readiness_db import (
    MAX_CALLS,
    MAX_CHILDREN,
    MAX_NS,
    MAX_TASKS,
    MAX_TOTAL_CALLS,
    MIN_SQLITE_LOCK_BUDGET_S,
    SQLITE_CLEANUP_GRACE_S,
    StreamOrderIndex,
    TaskGroupIndex,
    check_deadline,
    column_names,
    enum_map,
    find_ambiguous_task_globals,
    index_call_ownership,
    int_id,
    load_raw_children,
    normalize_intervals,
    query_windowed_calls,
    query_windowed_tasks,
    reserve_sqlite_lock_budget,
    resolve_stream_predecessor,
    resolve_strings,
    table_names,
)
from .cross_rank_span import _extract_collective_groups_from_observations, collective_entry_skew
from .segment import (
    WORKER_SUMMARY,
    RankSource,
    chrome_event,
    discover_rank_sources,
    iter_chrome_rows,
    resolve_ranks,
)

SCHEMA = "mindie-profiler/collective-readiness/1"
MAX_OVERLAPS_PER_CALL = 32
MAX_TOTAL_OVERLAPS = 2_000
MAX_TOTAL_CHILDREN = 2_000
MAX_TOTAL_WAITS = 2_000
_DTYPE_WIDTHS = {
    "BFP16": 2,
    "BF16": 2,
    "FP16": 2,
    "FP32": 4,
    "FP64": 8,
    "INT8": 1,
    "UINT8": 1,
    "HIF8": 1,
    "INT16": 2,
    "UINT16": 2,
    "INT32": 4,
    "UINT32": 4,
    "INT64": 8,
    "UINT64": 8,
    "INT128": 16,
    "FP8E4M3": 1,
    "FP8E5M2": 1,
    "FP8E8M0": 1,
}


def _text(strings: dict[str, str], value: Any) -> str | None:
    return None if value is None else strings.get(str(value))


def _bound_task(related: Sequence[sqlite3.Row], op_start: int, op_end: int) -> sqlite3.Row | None:
    containing = [
        task
        for task in related
        if int(task["startNs"]) <= op_start and int(task["endNs"]) >= op_end
    ]
    exact = [
        task
        for task in containing
        if int(task["startNs"]) == op_start and int(task["endNs"]) == op_end
    ]
    chosen = exact or containing
    return chosen[0] if len(chosen) == 1 else None


_ALLTOALLV_RE = re.compile(r"[aA]ll_?[tT]o_?[aA]ll_?[vV][cC]?(?:(?![a-zA-Z])|(?=[A-Z][a-z]))")


def _collective_kind(op_name: str | None) -> str | None:
    raw = op_name or ""
    folded = raw.lower().replace("_", "").replace("-", "")
    if "allgather" in folded:
        return "all_gather"
    if "reducescatter" in folded:
        return "reduce_scatter"
    if _ALLTOALLV_RE.search(raw):
        return "all_to_allv"
    if "alltoall" in folded:
        return "all_to_all"
    if "allreduce" in folded:
        return "all_reduce"
    return None


def _prior_task_causal_status(pred_type: str | None) -> str:
    upper = (pred_type or "").upper()
    if "WAIT" in upper:
        return "wait_prior_not_data"
    if "RECORD" in upper or "EVENT" in upper:
        return "event_order_candidate"
    return "same_stream_order_only"


def _call_rows(
    source: RankSource,
    *,
    intervals: Sequence[tuple[int, int]],
    deadline: float,
    timeout_s: float,
    limitations: set[str],
    budgets: dict[str, int],
) -> list[dict[str, Any]]:
    if not intervals:
        return []
    assert source.db_path is not None
    db_label = Path(source.db_path).name
    effective_timeout = max(0.1, float(timeout_s))
    reserve_sqlite_lock_budget(deadline, db_label, effective_timeout)
    db = open_readonly(
        source.db_path, timeout_s=MIN_SQLITE_LOCK_BUDGET_S, allow_pragma=True
    )
    db.row_factory = sqlite3.Row
    db.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5_000)
    try:
        tables = table_names(db, db_label, deadline=deadline, timeout_s=effective_timeout)
        if "COMMUNICATION_OP" not in tables:
            limitations.add("missing_communication_op_table")
            return []
        cols = column_names(
            db, db_label, tables, "COMMUNICATION_OP", deadline=deadline, timeout_s=effective_timeout
        )
        if not {"startNs", "endNs", "connectionId", "deviceId"} <= cols:
            limitations.add("incomplete_communication_op_schema")
            return []

        data_types = enum_map(
            db, db_label, tables, "ENUM_HCCL_DATA_TYPE", deadline=deadline, timeout_s=effective_timeout
        )
        transports = enum_map(
            db, db_label, tables, "ENUM_HCCL_TRANSPORT_TYPE", deadline=deadline, timeout_s=effective_timeout
        )

        has_op_id_col = "opId" in cols
        op_id_expr = "opId" if has_op_id_col else "rowid AS opId"
        order_col = "opId" if has_op_id_col else "rowid"
        selected = ["startNs", "endNs", "connectionId", "deviceId", op_id_expr]
        for optional in ("opName", "groupName", "dataType", "algType", "count", "rankSize", "transportType"):
            if optional in cols:
                selected.append(optional)
        call_budget = max(0, MAX_TOTAL_CALLS - int(budgets.setdefault("calls", 0)))
        calls_lims: set[str] = set()
        calls = query_windowed_calls(
            db, db_label, selected, order_col, intervals, calls_lims,
            deadline=deadline, timeout_s=effective_timeout, max_calls=min(MAX_CALLS, call_budget),
        )
        limitations.update(calls_lims)
        if not calls:
            return []

        task_cols = column_names(
            db, db_label, tables, "TASK", deadline=deadline, timeout_s=effective_timeout
        )
        can_query_task = {
            "startNs", "endNs", "connectionId", "deviceId",
            "globalTaskId", "streamId", "taskId", "taskType",
        } <= task_cols
        windowed = list(intervals) != [(0, MAX_NS)]
        call_envelopes = [
            (int(item["startNs"]), int(item["endNs"]))
            for item in calls
            if item["startNs"] is not None
            and item["endNs"] is not None
            and int(item["endNs"]) > int(item["startNs"])
        ]
        task_lims: set[str] = set()
        task_intervals: list[tuple[int, int]] = []
        task_rows: list[sqlite3.Row] = []
        if can_query_task:
            devices = sorted(
                {str(item["deviceId"]) for item in calls if item["deviceId"] is not None}
            )
            task_intervals = merge_intervals([*intervals, *call_envelopes])
            task_rows = query_windowed_tasks(
                db, db_label, devices, task_intervals, task_lims,
                deadline=deadline, timeout_s=effective_timeout,
            )
            limitations.update(task_lims)
        task_envelopes = [
            (int(t["startNs"]), int(t["endNs"]))
            for t in task_rows
            if t["connectionId"] is not None
            and t["startNs"] is not None
            and t["endNs"] is not None
            and int(t["endNs"]) > int(t["startNs"])
        ]
        envelope_lims: set[str] = set()
        envelope_spans = merge_intervals([*call_envelopes, *task_envelopes])
        envelope_calls = (
            query_windowed_calls(
                db, db_label, ["startNs", "endNs", "connectionId", "deviceId", op_id_expr],
                order_col, envelope_spans, envelope_lims,
                deadline=deadline, timeout_s=effective_timeout, max_calls=MAX_TOTAL_CALLS * 2,
            )
            if (windowed or "call_row_budget_reached" in calls_lims) and envelope_spans
            else calls
        )

        grouped_rows: dict[tuple[str, str], list[sqlite3.Row]] = {}
        global_ids: set[Any] = set()
        referenced_string_ids: set[int] = set()
        for call in calls:
            for col in ("opName", "groupName"):
                if col in cols and (sid := int_id(call[col])) is not None:
                    referenced_string_ids.add(sid)
        for task in task_rows:
            if (sid := int_id(task["taskType"])) is not None:
                referenced_string_ids.add(sid)
            if task["globalTaskId"] is not None:
                global_ids.add(task["globalTaskId"])
            if task["connectionId"] is None or task["deviceId"] is None:
                continue
            grouped_rows.setdefault((str(task["connectionId"]), str(task["deviceId"])), []).append(
                task
            )

        checked_globals = {str(x) for x in global_ids}
        ambig_scan_cache: list[set[str]] = []
        ambiguous_globals = (
            find_ambiguous_task_globals(
                db, db_label, global_ids,
                deadline=deadline, timeout_s=effective_timeout, scan_cache=ambig_scan_cache,
            )
            if can_query_task and global_ids
            else set()
        )
        if ambiguous_globals:
            limitations.add("ambiguous_global_task_id")

        task_index: dict[tuple[str, str], TaskGroupIndex] = {}
        for key, rows in grouped_rows.items():
            check_deadline(deadline, db_label, effective_timeout)
            task_index[key] = TaskGroupIndex(rows)
        stream_index = StreamOrderIndex(
            task_rows, deadline=deadline, db_label=db_label, timeout_s=effective_timeout
        )

        task_by_global: dict[str, sqlite3.Row] = {}
        for task in task_rows:
            if task["globalTaskId"] is None:
                continue
            gid = str(task["globalTaskId"])
            if gid not in ambiguous_globals:
                task_by_global[gid] = task

        child_lims: set[str] = set()
        compute_raw, comm_raw, sched_raw, child_string_ids = load_raw_children(
            db, db_label, tables, global_ids, ambiguous_globals, child_lims,
            deadline=deadline, timeout_s=effective_timeout,
        )
        limitations.update(child_lims)
        referenced_string_ids.update(child_string_ids)
        incomplete_tasks = "task_row_budget_reached" in task_lims
        incomplete_children = "child_row_budget_reached" in child_lims
        incomplete_candidates = incomplete_tasks or incomplete_children
        claimed_globals, tasks_by_op_id, shared_conn_ops = index_call_ownership(
            calls,
            has_op_id_col=has_op_id_col,
            task_by_global=task_by_global,
            compute_raw=compute_raw,
            comm_raw=comm_raw,
            sched_raw=sched_raw,
            ambiguous_globals=ambiguous_globals,
            limitations=limitations,
            concurrency_calls=envelope_calls,
            deadline=deadline,
            timeout_s=effective_timeout,
            db_label=db_label,
        )
        if "call_row_budget_reached" in envelope_lims:
            limitations.add("call_row_budget_reached")
            shared_conn_ops.update(str(item["opId"]) for item in calls)
        contested_unkeyed: set[str] = set()
        unkeyed_owners: dict[str, set[str]] = {}
        for ec_idx, ec in enumerate(envelope_calls):
            if (ec_idx & 255) == 0:
                check_deadline(deadline, db_label, effective_timeout)
            if ec["connectionId"] is None or ec["startNs"] is None or ec["endNs"] is None:
                continue
            ec_s, ec_e = int(ec["startNs"]), int(ec["endNs"])
            if ec_e <= ec_s:
                continue
            ec_dev = str(ec["deviceId"]) if ec["deviceId"] is not None else ""
            ec_group = task_index.get((str(ec["connectionId"]), ec_dev))
            if ec_group is None:
                continue
            ec_rel, ec_cap = ec_group.overlapping(ec_s, ec_e)
            if ec_cap:
                limitations.add("overlap_scan_budget_reached")
                shared_conn_ops.add(str(ec["opId"]))
                continue
            ec_tok = f"r:{ec['_rowid']}" if "_rowid" in set(ec.keys()) else f"op:{ec['opId']}:{ec_idx}"
            for t in ec_rel:
                gid = str(t["globalTaskId"])
                if gid in claimed_globals or gid in contested_unkeyed:
                    continue
                ts, te = int(t["startNs"]), int(t["endNs"])
                if (ts <= ec_s and te >= ec_e) or (ec_s <= ts and te <= ec_e):
                    owners = unkeyed_owners.setdefault(gid, set())
                    owners.add(ec_tok)
                    if len(owners) > 1:
                        contested_unkeyed.add(gid)

        prepared_calls: list[tuple[Any, ...]] = []
        for call in calls:
            check_deadline(deadline, db_label, effective_timeout)
            if call["startNs"] is None or call["endNs"] is None:
                limitations.add("invalid_communication_op_span")
                continue
            op_start, op_end = int(call["startNs"]), int(call["endNs"])
            if op_end <= op_start:
                limitations.add("invalid_communication_op_span")
                continue
            call_op_id = str(call["opId"])
            dev_str = str(call["deviceId"]) if call["deviceId"] is not None else ""
            explicit_owned = (
                [] if incomplete_candidates else list(tasks_by_op_id.get((call_op_id, dev_str), ()))
            )
            if call["connectionId"] is None:
                limitations.add("null_connection_id")
                bound_null = (
                    None if incomplete_candidates else _bound_task(explicit_owned, op_start, op_end)
                )
                pred_null = (
                    resolve_stream_predecessor(
                        db, db_label, bound_null, op_start, explicit_owned, stream_index,
                        task_intervals, ambiguous_globals, checked_globals, limitations,
                        can_query_task=can_query_task, deadline=deadline, timeout_s=effective_timeout,
                    )
                    if bound_null is not None
                    else None
                )
                if pred_null is not None and (sid := int_id(pred_null["taskType"])) is not None:
                    referenced_string_ids.add(sid)
                prepared_calls.append((call, [], explicit_owned, False, bound_null, pred_null))
                continue
            conn_key = (str(call["connectionId"]), dev_str)
            group = task_index.get(conn_key)
            scan_capped = False
            if group is not None:
                related, scan_capped = group.overlapping(op_start, op_end)
                if scan_capped:
                    limitations.add("overlap_scan_budget_reached")
            else:
                related = []
            if incomplete_candidates:
                owned_tasks = []
                bound = None
                pred = None
            else:
                seen_owned = {str(t["globalTaskId"]) for t in explicit_owned}
                owned_tasks = list(explicit_owned)
                raw_unkeyed = [t for t in related if str(t["globalTaskId"]) not in claimed_globals]
                if any(str(t["globalTaskId"]) in contested_unkeyed for t in raw_unkeyed):
                    limitations.add("shared_connection_without_op_id")
                unkeyed_related = [
                    t for t in raw_unkeyed if str(t["globalTaskId"]) not in contested_unkeyed
                ]
                if call_op_id in shared_conn_ops:
                    if unkeyed_related:
                        limitations.add("shared_connection_without_op_id")
                    bound = _bound_task(owned_tasks, op_start, op_end)
                else:
                    candidates = list(explicit_owned)
                    for t in unkeyed_related:
                        if str(t["globalTaskId"]) not in seen_owned:
                            candidates.append(t)
                    bound = None if scan_capped else _bound_task(candidates, op_start, op_end)
                    bound_gid = str(bound["globalTaskId"]) if bound is not None else None
                    if not scan_capped:
                        for t in unkeyed_related:
                            gid = str(t["globalTaskId"])
                            if gid in seen_owned:
                                continue
                            if gid == bound_gid or (
                                op_start <= int(t["startNs"]) and int(t["endNs"]) <= op_end
                            ):
                                seen_owned.add(gid)
                                owned_tasks.append(t)
                owned_tasks.sort(
                    key=lambda r: (int(r["startNs"]), int(r["endNs"]), str(r["globalTaskId"]))
                )
                pred = (
                    resolve_stream_predecessor(
                        db, db_label, bound, op_start, owned_tasks, stream_index,
                        task_intervals, ambiguous_globals, checked_globals, limitations,
                        can_query_task=can_query_task, deadline=deadline,
                        timeout_s=effective_timeout, scan_cache=ambig_scan_cache,
                    )
                    if bound is not None
                    else None
                )
                if pred is not None and (sid := int_id(pred["taskType"])) is not None:
                    referenced_string_ids.add(sid)
            prepared_calls.append((call, related, owned_tasks, scan_capped, bound, pred))

        strings = resolve_strings(
            db, db_label, tables, referenced_string_ids, limitations,
            deadline=deadline, timeout_s=effective_timeout,
        )

        result: list[dict[str, Any]] = []
        for call, related, owned_tasks, scan_capped, bound, pred in prepared_calls:
            check_deadline(deadline, db_label, effective_timeout)
            op_name = _text(strings, call["opName"]) if "opName" in cols else None
            if op_name and classify_comm_event_role(name=op_name, table="COMMUNICATION_OP") != "physical_comm":
                continue
            op_start, op_end = int(call["startNs"]), int(call["endNs"])
            call_op_id = str(call["opId"])
            device = str(call["deviceId"]) if call["deviceId"] is not None else None
            conn_str = str(call["connectionId"]) if call["connectionId"] is not None else None
            if bound is not None:
                participants = [bound]
            elif owned_tasks:
                participants = [
                    task
                    for task in owned_tasks
                    if int(task["startNs"]) == op_start or int(task["endNs"]) == op_end
                ] or list(owned_tasks)
            else:
                participants = []
            participant_globals = {str(task["globalTaskId"]) for task in participants}
            service: list[dict[str, Any]] = []
            waits: list[dict[str, Any]] = []
            deps: list[dict[str, Any]] = []
            seen_children: set[tuple[str, str]] = set()
            had_ambiguous_child = any(
                str(t["globalTaskId"]) in ambiguous_globals for t in (*owned_tasks, *related)
            )

            for task in owned_tasks:
                global_id = str(task["globalTaskId"])
                task_type = _text(strings, task["taskType"])
                if global_id in ambiguous_globals:
                    had_ambiguous_child = True
                else:
                    for raw_child in (
                        compute_raw.get(global_id),
                        comm_raw.get(global_id),
                        sched_raw.get(global_id),
                    ):
                        if not raw_child:
                            continue
                        if (
                            has_op_id_col
                            and raw_child.get("_op_id") is not None
                            and raw_child["_op_id"] != call_op_id
                        ):
                            continue
                        key = (raw_child["source_table"], global_id)
                        if key in seen_children:
                            continue
                        seen_children.add(key)
                        if budgets["children"] >= MAX_TOTAL_CHILDREN:
                            limitations.add("child_detail_capped")
                            continue
                        budgets["children"] += 1
                        child_entry: dict[str, Any] = {
                            "source_table": raw_child["source_table"],
                            "global_task_id": global_id,
                            "name": _text(strings, raw_child.get("_name_id")),
                            "task_type": raw_child["task_type"],
                            "task_type_name": task_type,
                        }
                        if "_op_type_id" in raw_child:
                            child_entry["op_type"] = _text(strings, raw_child["_op_type_id"])
                        if "timestamp_ns" in raw_child:
                            child_entry["timestamp_ns"] = raw_child["timestamp_ns"]
                        service.append(child_entry)
                upper_name = (task_type or "").upper()
                if "WAIT" in upper_name or "SYNC" in upper_name:
                    if budgets["waits"] >= MAX_TOTAL_WAITS:
                        limitations.add("wait_detail_capped")
                    else:
                        budgets["waits"] += 1
                        waits.append(
                            {
                                "source_table": "TASK",
                                "global_task_id": global_id,
                                "stream_id": str(task["streamId"]),
                                "task_id": str(task["taskId"]),
                                "task_type": str(task["taskType"]),
                                "task_type_name": task_type,
                                "start_ns": int(task["startNs"]),
                                "end_ns": int(task["endNs"]),
                                "duration_ns": max(0, int(task["endNs"]) - int(task["startNs"])),
                            }
                        )

            if pred is not None:
                pred_type = _text(strings, pred["taskType"])
                deps.append(
                    {
                        "kind": "same_stream_prior_task",
                        "relation": "recorded_same_stream_order",
                        "causal_status": _prior_task_causal_status(pred_type),
                        "global_task_id": str(pred["globalTaskId"]),
                        "stream_id": str(pred["streamId"]),
                        "task_id": str(pred["taskId"]),
                        "task_type": str(pred["taskType"]),
                        "task_type_name": pred_type,
                        "end_ns": int(pred["endNs"]),
                        "source_table": "TASK",
                    }
                )

            overlaps: list[dict[str, Any]] = []
            if len(related) > MAX_OVERLAPS_PER_CALL:
                limitations.add("overlap_detail_capped")
            for task in related[:MAX_OVERLAPS_PER_CALL]:
                if budgets["overlaps"] >= MAX_TOTAL_OVERLAPS:
                    limitations.add("overlap_detail_capped")
                    break
                budgets["overlaps"] += 1
                overlaps.append(
                    {
                        "source_table": "TASK",
                        "global_task_id": str(task["globalTaskId"]),
                        "stream_id": str(task["streamId"]),
                        "task_id": str(task["taskId"]),
                        "task_type": str(task["taskType"]),
                        "task_type_name": _text(strings, task["taskType"]),
                        "start_ns": int(task["startNs"]),
                        "end_ns": int(task["endNs"]),
                        "causal_join": False,
                    }
                )

            service_ns: list[int] = []
            for child in service:
                service_task = task_by_global.get(str(child.get("global_task_id")))
                if service_task is not None:
                    child["start_ns"] = int(service_task["startNs"])
                    child["end_ns"] = int(service_task["endNs"])
                    child["duration_ns"] = max(0, int(service_task["endNs"]) - int(service_task["startNs"]))
                    child["interval_kind"] = "task_interval"
                    service_ns.append(child["duration_ns"])

            collective = _collective_kind(op_name)
            dtype = data_types.get(str(call["dataType"])) if "dataType" in cols else None
            elements = call["count"] if "count" in cols else None
            width = _DTYPE_WIDTHS.get(dtype or "")
            communicator = _text(strings, call["groupName"]) if "groupName" in cols else None
            unknowns = (
                ([] if bound is not None else ["call_bound_task_unresolved"])
                + ([] if deps else ["causal_predecessor_not_joined"])
                + ([] if service else ["native_child_not_joined"])
                + (["native_child_global_task_ambiguous"] if had_ambiguous_child else [])
                + (["task_row_budget_reached"] if incomplete_tasks else [])
                + (["child_row_budget_reached"] if incomplete_children else [])
                + (["overlap_scan_budget_reached"] if scan_capped else [])
                + ["cross_rank_clock_not_established"]
            )
            result.append(
                {
                    "rank_id": source.rank_id,
                    "rank_index": source.rank_index,
                    "device_id": device,
                    "connection_id": conn_str,
                    "op_id": str(call["opId"]),
                    "operation": {
                        "op_name": op_name,
                        "collective": collective,
                        "group_name": communicator,
                        "communicator": communicator,
                        "count": elements,
                        "data_type": call["dataType"] if "dataType" in cols else None,
                        "dtype": dtype,
                        "typed_bytes": (
                            int(elements) * width
                            if elements is not None and width is not None
                            else None
                        ),
                        "alg_type": call["algType"] if "algType" in cols else None,
                        "rank_size": call["rankSize"] if "rankSize" in cols else None,
                        "transport": (
                            transports.get(str(call["transportType"]))
                            if "transportType" in cols
                            else None
                        ),
                    },
                    "entry": {
                        "start_ns": op_start,
                        "source_table": "COMMUNICATION_OP",
                        "op_id": str(call["opId"]),
                    },
                    "completion": {
                        "end_ns": op_end,
                        "source_table": "COMMUNICATION_OP",
                        "op_id": str(call["opId"]),
                    },
                    "service_children": service,
                    "service": {
                        "envelope_ns": max(0, op_end - op_start),
                        "child_durations_ns": service_ns,
                        "wait_durations_ns": [w["duration_ns"] for w in waits],
                        "active_service_ns": None,
                        "accounting_basis": "parent_envelope_not_sum_of_children_or_waits",
                    },
                    "waits": waits,
                    "dependencies": deps,
                    "observed_overlaps": overlaps,
                    "observed_context": {
                        "entry_ns": op_start,
                        "completion_ns": op_end,
                        "entry_domain": "rank_local",
                        "cross_rank_aligned": False,
                        "bound_task_global_id": (
                            str(bound["globalTaskId"]) if bound is not None else None
                        ),
                        "participant_global_ids": sorted(participant_globals),
                    },
                    "clock": {
                        "domain": "rank_local",
                        "cross_rank_aligned": False,
                        "basis": (
                            "native TASK/COMMUNICATION_OP timestamps on one rank; "
                            "no runtime clock correlation supplied"
                        ),
                    },
                    "unknowns": unknowns,
                    "provenance": {
                        "source": source.db_path,
                        "rank_id": source.rank_id,
                        "device_id": device,
                        "query_tables": [
                            "COMMUNICATION_OP", "TASK", "STRING_IDS", "COMPUTE_TASK_INFO",
                            "COMMUNICATION_TASK_INFO", "COMMUNICATION_SCHEDULE_TASK_INFO",
                        ],
                        "accounting_basis": (
                            "one_rank_local_semantic_call; children joined by "
                            "unambiguous globalTaskId/connection, not summed"
                        ),
                    },
                }
            )
        counts: Counter[tuple[str, object, object]] = Counter()
        for item in result:
            op_meta = item["operation"]
            comm_key = op_meta.get("communicator") or op_meta.get("group_name") or op_meta.get("op_name")
            ordinal_key = (item["rank_id"], comm_key, op_meta.get("collective"))
            item["call_ordinal"] = counts[ordinal_key]
            counts[ordinal_key] += 1
        budgets["calls"] = int(budgets.get("calls", 0)) + len(result)
        return result
    finally:
        db.set_progress_handler(None, 0)
        db.close()


@dataclass(frozen=True, slots=True)
class _RankCommunication:
    operations: tuple[CollectiveMeasurement, ...]
    links: tuple[SampledLink, ...]
    comm_union_ns: int | None
    exposed_comm_union_ns: int | None
    matches: Counter[str]
    sources: tuple[CaptureReference, ...]


def _time_remaining(deadline: float) -> float:
    remainder = deadline - time.monotonic()
    if remainder <= 0:
        raise ProfilerQueryError("communication evidence deadline exceeded")
    return remainder


def _trace_rank(
    item: RankSource, path: Path, deadline: float, max_rows: int, measurements: list[CollectiveMeasurement],
) -> Iterator[Event]:
    trace_source = replace(item, trace_path=str(path))
    for index, row in iter_chrome_rows(path, timeout_s=_time_remaining(deadline), max_rows=max_rows):
        measurements.extend(trace_communication((row,)))
        event = chrome_event(trace_source, index, row)
        if event is not None:
            yield event


def _merge_measurements(
    primary: list[CollectiveMeasurement], evidence: Sequence[CollectiveMeasurement],
    windows: Sequence[tuple[int, int]], coverage: Counter[str], *, basis: str,
) -> None:
    indexed: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, event in enumerate(primary):
        indexed[event.kind, event.operation.casefold()].append(index)
    for indices in indexed.values():
        indices.sort(key=lambda i: primary[i].start_ns)

    def time_at(index: int) -> int:
        return primary[index].start_ns

    targets: dict[int, list[CollectiveMeasurement]] = defaultdict(list)
    for event in evidence:
        if windows and not any(matching_intervals(event.start_ns, event.end_ns, windows)):
            coverage[f"{basis}_out_of_window"] += 1
            continue
        indices = indexed.get((event.kind, event.operation.casefold()), [])
        first = bisect_left(indices, event.start_ns - COLLECTIVE_MATCH_NS, key=time_at)
        last = bisect_right(indices, event.start_ns + COLLECTIVE_MATCH_NS, key=time_at)
        matches = [i for i in indices[first:last]
                   if not event.communicator or not primary[i].communicator
                   or event.communicator == primary[i].communicator]
        if len(matches) == 1:
            target, = matches
            targets[target].append(event)
        else:
            classification = "ambiguous" if matches else "unmatched"
            coverage[f"{basis}_{classification}"] += 1
    for index, candidates in targets.items():
        unique = set(candidates)
        coverage[f"{basis}_duplicates"] += len(candidates) - len(unique)
        if len(unique) != 1:
            coverage[f"{basis}_ambiguous"] += len(unique)
            continue
        event, = unique
        base = primary[index]
        primary[index] = replace(
            base, communicator=event.communicator or base.communicator, scope=event.scope or base.scope,
            wait_ns=event.wait_ns if event.wait_ns is not None else base.wait_ns,
            transits=event.transits or base.transits,
            payload_bytes=event.payload_bytes if event.payload_bytes is not None else base.payload_bytes,
            payload_is_shard=event.payload_is_shard if event.payload_bytes is not None else base.payload_is_shard,
            wire_bytes=event.wire_bytes if event.wire_bytes is not None else base.wire_bytes,
        )
        coverage[f"{basis}_matched"] += 1


def _bind_launch_children(
    operations: list[CollectiveMeasurement], children: list[tuple[int, int, CollectiveKind | None]],
    coverage: Counter[str],
) -> None:
    starts = sorted(range(len(operations)), key=lambda index: operations[index].start_ns)
    active = []
    cursor = 0
    for child_start, child_end, child_kind in sorted(children, key=lambda child: child[:2]):
        while cursor < len(starts) and operations[starts[cursor]].start_ns < child_end:
            active.append(starts[cursor])
            cursor += 1
        active = [index for index in active if operations[index].end_ns > child_start]
        compatible = [index for index in active
                      if operations[index].start_ns < child_end
                      and (child_kind is None or operations[index].kind == child_kind)]
        contained = [index for index in compatible
                     if operations[index].start_ns <= child_start and operations[index].end_ns >= child_end]
        candidates = contained or compatible
        if len(candidates) == 1:
            index, = candidates
            parent = operations[index]
            operations[index] = replace(parent, launch_child_count=parent.launch_child_count + 1)
            coverage["launch_children_joined"] += 1
        else:
            label = "ambiguous" if candidates else "unmatched"
            coverage[f"launch_children_{label}"] += 1


@dataclass(slots=True)
class CsvCommStreamFacts:
    """Pre-collected CSV rank communication facts from a primary analysis pass."""

    operations: list[CollectiveMeasurement] = field(default_factory=list)
    comm: list[tuple[int, int]] = field(default_factory=list)
    compute: list[tuple[int, int]] = field(default_factory=list)
    children: list[tuple[int, int, CollectiveKind | None]] = field(default_factory=list)
    invalid: bool = False


def collect_csv_comm_event(
    facts: CsvCommStreamFacts,
    event: Event,
    *,
    physical_device: int | None,
    source_name: str,
    windows: Sequence[tuple[int, int]],
    record_operations: bool = True,
) -> None:
    if physical_device is not None and event.device_id.isdecimal() and int(event.device_id) != physical_device:
        raise ProfilerSchemaError(f"{source_name}: conflicting device IDs in rank stream")
    selected = tuple(matching_intervals(event.start_ns, event.end_ns, windows))
    if not selected:
        return
    role = event_comm_role(event)
    if role == "hccl_aicpu_schedule_shadow":
        facts.children.append((event.start_ns, event.end_ns, collective_kind(event.name)))
        return
    if role == "non_comm":
        facts.compute.extend(selected)
        return
    facts.comm.extend(selected)
    name, group, sequence = collective_event_binding(event)
    kind = collective_kind(name) or collective_kind(event.op_type)
    if name.casefold() == "aivkernel":
        facts.children.append((event.start_ns, event.end_ns, kind))
    elif kind is not None and record_operations:
        facts.operations.append(CollectiveMeasurement(
            kind, name, group, None,
            event.start_ns, event.duration_ns, event.wait_ns,
            launch_child_count=int("hccl_wrapper" in event.locator),
            hccl_op_seq=sequence,
        ))


def _read_rank_communication(
    item: RankSource, calls: list[dict], windows: Sequence[tuple[int, int]], deadline: float, max_rows: int, root: Path,
    *, precomputed_csv: CsvCommStreamFacts | None = None,
) -> _RankCommunication:
    facts = CsvCommStreamFacts()
    coverage: Counter[str] = Counter()
    measurements: list[CollectiveMeasurement] = []
    source_path = Path(item.path) if item.path else Path(item.rank_dir)
    worker_summary = WORKER_SUMMARY.fullmatch(source_path.name) is not None
    trace_paths = list(dict.fromkeys(
        path for path in (item.trace_path, *item.trace_candidates) if path and not worker_summary
    ))
    if item.kind == "csv" and precomputed_csv is not None and not precomputed_csv.invalid:
        facts = CsvCommStreamFacts(
            operations=list(precomputed_csv.operations),
            comm=list(precomputed_csv.comm),
            compute=list(precomputed_csv.compute),
            children=list(precomputed_csv.children),
        )
    else:
        from .analyze import _normalize_hccl_stream

        events: Iterable[Event] = ()
        if item.kind == "csv" and item.csv_path:
            csv = CsvSource(probe_csv(item.csv_path), rank_id=item.rank_id, rank_index=item.rank_index)
            events = csv.iter_events(timeout_s=_time_remaining(deadline), max_rows=max_rows, strict=True)
        elif item.kind == "trace" and trace_paths:
            events = _trace_rank(item, source_path, deadline, max_rows, measurements)
        for event in _normalize_hccl_stream(events):
            collect_csv_comm_event(
                facts,
                event,
                physical_device=item.physical_device,
                source_name=source_path.name,
                windows=windows,
            )
    operations, comm, compute, children = facts.operations, facts.comm, facts.compute, facts.children
    if item.kind == "db":
        for call in calls:
            operation = call["operation"]
            name = operation["op_name"]
            kind = collective_kind(name or operation["collective"] or "")
            if kind is not None:
                start, end = call["entry"]["start_ns"], call["completion"]["end_ns"]
                operations.append(CollectiveMeasurement(
                    kind, name or kind, operation["communicator"], None, start, end - start,
                    payload_bytes=operation["typed_bytes"],
                ))
    source_refs = [capture_reference(source_path, root)] if item.path else []
    owners = tuple(dict.fromkeys((source_path.parent, Path(item.rank_dir))))

    def sidecar_path(name: str) -> Path | None:
        paths = [directory / name for directory in owners if (directory / name).is_file()]
        if len(paths) > 1:
            digests = {sha256_file_with_size(candidate) for candidate in paths}
            if len(digests) > 1:
                raise ProfilerSchemaError(f"{source_path.name}: conflicting {name} sidecars for one rank")
        if not paths:
            return None
        path = paths[0]
        source_refs.append(capture_reference(path, root))
        return path

    summary_path = sidecar_path("communication.json")
    matrix_path = sidecar_path("communication_matrix.json")
    try:
        sidecar = read_communication(summary_path) if summary_path is not None else ()
    except (ValueError, UnicodeError) as exc:
        raise ProfilerSchemaError(f"communication.json: {exc}") from exc
    try:
        links = read_sampled_links(matrix_path) if matrix_path is not None else ()
    except (ValueError, UnicodeError) as exc:
        raise ProfilerSchemaError(f"communication_matrix.json: {exc}") from exc
    if item.kind == "trace":
        operations = list(dict.fromkeys(operations))
        _merge_measurements(operations, measurements, windows, coverage, basis="trace")
    else:
        for raw_path in trace_paths:
            path = Path(raw_path)
            try:
                measurements = list(trace_communication(
                    iter_trace_events(path, timeout_s=_time_remaining(deadline), max_rows=max_rows)
                ))
            except (ValueError, UnicodeError) as exc:
                raise ProfilerSchemaError(f"{path.name}: {exc}") from exc
            _merge_measurements(operations, measurements, windows, coverage, basis="trace")
            source_refs.append(capture_reference(path, root))
    _merge_measurements(operations, sidecar, windows, coverage, basis="sidecar")
    coverage["launch_children_joined"] += sum(operation.launch_child_count for operation in operations)
    _bind_launch_children(operations, children, coverage)
    has_intervals = item.kind in {"csv", "trace"} and not worker_summary
    return _RankCommunication(
        tuple(sorted(operations, key=lambda row: row.start_ns)), links, union_length(comm) if has_intervals else None,
        subtract_length(comm, compute) if has_intervals else None, coverage, tuple(source_refs),
    )


def _placements(
    sources: Sequence[RankSource], evidence: Sequence[_RankCommunication],
    rank_map: Sequence[RankPlacement], tp: int | None, limitations: set[str],
) -> list[RankPlacement]:
    if rank_map:
        mapped = {row.rank_id: row for row in rank_map}
        if {row.rank_id for row in sources} - mapped.keys() or len(mapped) != len(rank_map):
            raise ProfilerUsageError("--rank-map must contain one entry for each selected rank_id")
        slots = {(row.replica, row.local_rank) for row in rank_map}
        if len(slots) != len(rank_map):
            raise ProfilerUsageError("--rank-map contains repeated replica/local_rank coordinates")
        for source in sources:
            row = mapped[source.rank_id]
            if row.device is not None and source.physical_device is not None and row.device != source.physical_device:
                raise ProfilerUsageError(f"--rank-map device disagrees with {source.rank_id}")
        return [mapped[source.rank_id] for source in sources]

    result = [RankPlacement(row.rank_id, row.physical_device, row.local_rank, row.replica,
                            "recorded_rank_coordinates" if row.replica is not None else "unresolved")
              for row in sources]
    if all(row.replica is not None for row in result):
        if len({(row.replica, row.local_rank) for row in result}) != len(result):
            raise ProfilerSchemaError("recorded replica membership contains duplicate local ranks")
        return result

    observed = [row.local_rank for row in result]
    if any(rank is None for rank in observed):
        limitations.add("replica_membership_unavailable")
        return result
    local = set(observed)
    if len(local) == len(result) and local == set(range(tp or len(result))):
        return [replace(row, replica=0, basis="complete_local_rank_range") for row in result]
    devices = {row.device for row in result}
    if None not in devices and len(devices) == len(result) and not any(row.replica is not None for row in result):
        groups = defaultdict(list)
        for row, facts in zip(result, evidence, strict=True):
            peers = {link.peer_rank for link in facts.links if link.source_rank == row.local_rank}
            if row.device is None or row.local_rank is None or not peers or peers | {row.local_rank} != local:
                break
            groups[row.device - row.local_rank].append(row)
        if (sum(map(len, groups.values())) == len(result) and len(groups) > 1
                and local == set(range(tp or len(local)))
                and all({row.local_rank for row in rows} == local and len(rows) == len(local)
                        for rows in groups.values())):
            return [replace(row, replica=replica, basis="device_local_rank_pairs_and_matrix_peers")
                    for replica, offset in enumerate(sorted(groups)) for row in groups[offset]]
    limitations.add("replica_membership_unavailable_supply_rank_map")
    return result


def _operation_receipt(row: CollectiveMeasurement) -> dict:
    return {
        **asdict(row),
        "transits": [{**asdict(transit), "duration_ms": transit.duration_ns / 1_000_000,
                      "gb_s": transit.gb_s} for transit in row.transits],
    }


def _replica_peer_calls(
    members: Mapping[str, Mapping[tuple[str | None, CollectiveCallIdentity], list[CollectiveMeasurement]]],
) -> Iterator[dict[str, Any]]:
    if len(members) < 2:
        return
    first, *peers = members.values()
    for key, operations in first.items():
        if len(operations) != 1 or any(key not in table or len(table[key]) != 1 for table in peers):
            continue
        scope, (kind, communicator, _, _) = key
        yield {
            "collective_op": kind, "vendor_operation": operations[0].operation,
            "scope": scope, "communicator": communicator,
            "ranks": [
                {"rank_id": rank, "start_ns": table[key][0].start_ns, "end_ns": table[key][0].end_ns}
                for rank, table in members.items()
            ],
        }


def _communication_report(
    root, sources, calls, intervals, windows_by_rank, deadline, max_rows, rank_map, limitations,
    *, jobs: int | None = None, precomputed_csv_comm: Mapping[str, CsvCommStreamFacts] | None = None,
    peer_windows: Sequence[tuple[int, int]],
    observations: Sequence[Observation] | None = None,
):
    capture = read_capture_evidence(root)
    calls_by_rank = defaultdict(list)
    for call in calls:
        calls_by_rank[call["rank_id"]].append(call)
    ranks = {}

    def _rank_communication(item: RankSource) -> tuple[_RankCommunication, set[str]]:
        _time_remaining(deadline)
        windows = intervals if windows_by_rank is None else merge_intervals(windows_by_rank[item.rank_id])
        try:
            rank = _read_rank_communication(
                item, calls_by_rank.get(item.rank_id, []), windows, deadline, max_rows, capture.root,
                precomputed_csv=precomputed_csv_comm.get(item.rank_id) if precomputed_csv_comm else None,
            )
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            raise ProfilerSchemaError(f"{item.rank_id}: invalid communication evidence: {exc}") from exc
        _time_remaining(deadline)
        local_limits = set()
        if any(not row.transits and row.wire_bytes is None for row in rank.operations):
            local_limits.add("communication_transit_coverage_incomplete")
        return rank, local_limits

    facts = []
    unavailable = False
    for rank, local_limits in parallel_map(sources, _rank_communication, jobs=jobs):
        facts.append(rank)
        limitations.update(local_limits)
        unavailable |= bool(local_limits)
    tp = capture.launch.tp if capture.launch else None
    dp = capture.launch.dp if capture.launch else None
    placements = _placements(sources, facts, rank_map, tp, limitations)
    placement_by_rank = {row.rank_id: row for row in placements}
    replicas: dict[int, dict[str, dict[tuple[str | None, CollectiveCallIdentity], list[CollectiveMeasurement]]]] = (
        defaultdict(dict)
    )
    for item, rank in zip(sources, facts, strict=True):
        placement = placement_by_rank[item.rank_id]
        counts = Counter(row.kind for row in rank.operations)
        transport_bytes: Counter[str] = Counter()
        transit_ns: Counter[str] = Counter()
        for row in rank.operations:
            for transit in row.transits:
                transport_bytes[transit.transport] += transit.bytes
                transit_ns[transit.transport] += transit.duration_ns
        if placement.replica is not None:
            operation_keys: dict[tuple[str | None, CollectiveCallIdentity], list[CollectiveMeasurement]] = defaultdict(list)
            if observations is None:
                windows = peer_windows if windows_by_rank is None else windows_by_rank[item.rank_id]
                for row in rank.operations:
                    identity = collective_call_identity(row.operation, row.kind, row.communicator, row.hccl_op_seq)
                    if identity is not None and any(start <= row.start_ns and row.end_ns <= end for start, end in windows):
                        operation_keys[(row.scope, identity)].append(row)
            replicas[placement.replica][item.rank_id] = operation_keys
        first = {}
        for operation in rank.operations:
            if operation.kind not in first:
                first[operation.kind] = _operation_receipt(operation)
        measured = sum(bool(row.transits) or row.wire_bytes is not None for row in rank.operations)
        ranks[item.rank_id] = {
            **asdict(placement), "collective_counts": dict(counts),
            "operation_count": len(rank.operations), "operations_with_transit": measured,
            "comm_union_ns": rank.comm_union_ns, "exposed_comm_union_ns": rank.exposed_comm_union_ns,
            "overlap_fraction": (1 - rank.exposed_comm_union_ns / rank.comm_union_ns
                                 if rank.comm_union_ns and rank.exposed_comm_union_ns is not None else None),
            "transit_bytes_by_transport": dict(transport_bytes), "transit_ns_by_transport": dict(transit_ns),
            "wait_ns_sum": sum(row.wait_ns for row in rank.operations if row.wait_ns is not None)
            if any(row.wait_ns is not None for row in rank.operations) else None,
            "first_by_kind": first, "coverage": dict(rank.matches),
            "sampled_links": [asdict(link) for link in rank.links],
            "sources": [asdict(reference) for reference in rank.sources],
        }
    peer_calls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if observations is not None:
        for call in _extract_collective_groups_from_observations(observations):
            placed_replicas = {placement_by_rank[row["rank_id"]].replica for row in call["ranks"]}
            if len(placed_replicas) == 1:
                replica_id, = placed_replicas
                if replica_id is not None:
                    peer_calls[replica_id].append(call)
    groups = []
    for replica, members in sorted(replicas.items()):
        matched: Counter[CollectiveKind] = Counter()
        stragglers: dict[CollectiveKind, dict] = {}
        first_spread: dict[CollectiveKind, dict] = {}
        candidates = _replica_peer_calls(members) if observations is None else peer_calls[replica]
        for call in candidates:
            kind = call["collective_op"]
            matched[kind] += 1
            durations = {
                row["rank_id"]: row["end_ns"] - row["start_ns"]
                for row in sorted(call["ranks"], key=lambda row: row["rank_id"])
            }
            fastest, slowest = min(durations, key=durations.__getitem__), max(durations, key=durations.__getitem__)
            if durations[fastest] <= 0:
                continue
            spread = {
                "operation": call["vendor_operation"], "scope": call.get("scope"), "communicator": call["communicator"],
                "fastest_rank": fastest, "slowest_rank": slowest,
                "duration_ns_by_rank": durations, "duration_ratio": durations[slowest] / durations[fastest],
                "duration_spread_ns": durations[slowest] - durations[fastest],
                **collective_entry_skew(call),
            }
            first_spread.setdefault(kind, spread)
            if kind not in stragglers or spread["duration_spread_ns"] > stragglers[kind]["duration_spread_ns"]:
                stragglers[kind] = spread
        groups.append({
            "replica": replica, "rank_ids": sorted(members), "participant_count": len(members),
            "matched_collective_counts": dict(matched) if len(members) > 1 else None,
            "straggler": {
                "basis": "rank_local_elapsed_duration",
                "first_by_kind": first_spread,
                "max_spread_by_kind": stragglers,
                "unavailable_reason": None if stragglers else (
                    "single_participant" if len(members) == 1 else "no_matched_positive_duration"
                ),
            },
        })
    traffic = any(rank.operations for rank in facts)
    status = "observed" if traffic else ("not_applicable" if tp == 1 and dp == 1 else "unavailable")
    if "call_row_budget_reached" in limitations:
        limitations.add("communication_operation_coverage_incomplete")
    return {"status": status, "ranks": ranks, "replicas": groups,
            "transport_coverage": ("partial" if unavailable else "complete") if traffic else "unavailable",
            "capture_id": capture.capture_id, "cross_rank_clock_aligned": False,
            "limitations": sorted(limitations)}


def read_collective_readiness(
    root: str | Path,
    *,
    source: str = "auto",
    ranks: Iterable[str] | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    windows: Sequence[tuple[int, int]] | None = None,
    windows_by_rank: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    timeout_s: float = 20.0,
    resolved_sources: Sequence[RankSource] | None = None,
    rank_map: Sequence[RankPlacement] = (),
    max_rows: int = 5_000_000,
    jobs: int | None = None,
    precomputed_csv_comm: Mapping[str, CsvCommStreamFacts] | None = None,
    observations: Sequence[Observation] | None = None,
) -> dict[str, Any]:
    """Return the public C7 readiness report for a captured bundle."""
    effective_timeout = max(0.1, float(timeout_s))
    deadline = time.monotonic() + effective_timeout
    intervals = normalize_intervals(start_ns, end_ns, windows)
    sources = (
        list(resolved_sources)
        if resolved_sources is not None
        else resolve_ranks(discover_rank_sources(root, source=source), ranks)
    )
    if windows_by_rank is not None:
        uncovered = [item.rank_id for item in sources if item.rank_id not in windows_by_rank]
        if uncovered:
            raise ProfilerUsageError(
                "collective readiness windows_by_rank is missing ranks: " + ",".join(uncovered))
    calls: list[dict[str, Any]] = []
    limitations: set[str] = set()
    budgets = {"calls": 0, "overlaps": 0, "children": 0, "waits": 0}
    db_sources = 0
    for item in sources:
        if item.db_path and source != "csv":
            db_sources += 1
            calls.extend(
                _call_rows(
                    item,
                    intervals=(
                        intervals if windows_by_rank is None
                        else normalize_intervals(None, None, windows_by_rank[item.rank_id])
                    ),
                    deadline=deadline,
                    timeout_s=effective_timeout,
                    limitations=limitations,
                    budgets=budgets,
                )
            )
    communication = _communication_report(
        root, sources, calls, intervals, windows_by_rank, deadline, max_rows, rank_map, limitations,
        jobs=jobs,
        precomputed_csv_comm=precomputed_csv_comm,
        peer_windows=intervals if windows is None else windows,
        observations=observations,
    )
    ordered_limitations: list[str] = []
    if db_sources == 0:
        ordered_limitations.append("no_db_source")
    if not calls:
        ordered_limitations.append("no_communication_op_rows")
    for code in sorted(limitations):
        if code not in ordered_limitations:
            ordered_limitations.append(code)
    return {
        "schema": SCHEMA,
        "status": "observed" if calls or communication["status"] == "observed" else communication["status"],
        "calls": calls,
        "rank_count": len(sources),
        "clock": {
            "cross_rank_aligned": False,
            "basis": "rank-local DB timestamps; no runtime clock correlation",
        },
        "limitations": ordered_limitations,
        "communication": communication,
    }


def attach_to_report(
    report: dict[str, Any],
    root: str | Path,
    *,
    source: str = "auto",
    ranks: Iterable[str] | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    windows: Sequence[tuple[int, int]] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Attach a readiness document beside an existing C7 report."""
    report["collective_readiness"] = read_collective_readiness(
        root,
        source=source,
        ranks=ranks,
        start_ns=start_ns,
        end_ns=end_ns,
        windows=windows,
        timeout_s=timeout_s,
    )
    return report


__all__ = [
    "MAX_CALLS",
    "MAX_CHILDREN",
    "MAX_OVERLAPS_PER_CALL",
    "MAX_TASKS",
    "MAX_TOTAL_CALLS",
    "MAX_TOTAL_CHILDREN",
    "MAX_TOTAL_OVERLAPS",
    "MAX_TOTAL_WAITS",
    "MIN_SQLITE_LOCK_BUDGET_S",
    "SCHEMA",
    "SQLITE_CLEANUP_GRACE_S",
    "attach_to_report",
    "read_collective_readiness",
]
