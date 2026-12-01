# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bridge measured MindIE profiler captures into schema-valid mindie-sim Cases.

[Role] Deterministically normalize a benchmark cell capture, a profiler capture,
  a C7 summary/attribution report, or an archived case record into the five-key
  ``mindie-sim`` Case contract with post-simulation observed metadata.  The same
  reader also exports complete native events and timing-free prediction requests.
[Invariants] Top-level keys are ``machine``, ``model``, ``workload``, ``runtime``
  and ``slo``; observed timings stay in ``runtime.metadata.observed_profile``;
  missing measurements stay ``None``; extraction is order-independent.
[Timeouts & Locks] Bounded metadata reads and streaming CSV scans; no locks/I/O side effects.
[Side-Effect Policy] Export helpers read only; callers write the requested JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ...contracts.digest import canonical_sha256
from ...core.io import sha256_file
from ..analyze.segment import RankSource, discover_rank_sources, resolve_ranks
from ..sources.events import ProfilerError, ProfilerUsageError, remote_guide_hint
from ..sources.profiler_configs import (
    DEFAULT_SIM_BRIDGE_POLICY as DEFAULT_SIM_BRIDGE_POLICY,
)
from ..sources.profiler_configs import (
    SimBridgeBottleneckPolicy as SimBridgeBottleneckPolicy,
)
from .sim_bridge_catalog import (
    _CSV_NAMES,
    _JSON_NAMES,
    _METADATA_BYTES,
    _SKIP_DIRS,
    BRIDGE_SCHEMA,
    _case_request_gaps,
    _decode_metadata_json,
    _diagnostic_filled_values,
    _empty_bundle,
    _extract_facts,
    _mapping,
    _parse_env,
    _read_json,
    _read_metadata,
    _read_text,
    _walk_err,
)
from .sim_bridge_catalog import (
    _attach_metadata as _attach_metadata,
)
from .sim_bridge_catalog import (
    _candidate_strings as _candidate_strings,
)
from .sim_bridge_catalog import (
    _complete_model_config as _complete_model_config,
)
from .sim_bridge_catalog import (
    _complete_sim_model as _complete_sim_model,
)
from .sim_bridge_catalog import (
    _config_identity as _config_identity,
)
from .sim_bridge_catalog import (
    _detect_hardware as _detect_hardware,
)
from .sim_bridge_catalog import (
    _detect_model as _detect_model,
)
from .sim_bridge_catalog import (
    _empty_observed as _empty_observed,
)
from .sim_bridge_catalog import (
    _first_float as _first_float,
)
from .sim_bridge_catalog import (
    _first_int as _first_int,
)
from .sim_bridge_catalog import (
    _first_string as _first_string,
)
from .sim_bridge_catalog import (
    _flatten_record as _flatten_record,
)
from .sim_bridge_catalog import (
    _graph_mode as _graph_mode,
)
from .sim_bridge_catalog import (
    _has_explicit_config as _has_explicit_config,
)
from .sim_bridge_catalog import (
    _hccl_mode as _hccl_mode,
)
from .sim_bridge_catalog import (
    _merge_observed as _merge_observed,
)
from .sim_bridge_catalog import (
    _model_production_gap as _model_production_gap,
)
from .sim_bridge_catalog import (
    _normalize_quant as _normalize_quant,
)
from .sim_bridge_catalog import (
    _parallel_overrides as _parallel_overrides,
)
from .sim_bridge_catalog import (
    _quant_from_operators as _quant_from_operators,
)
from .sim_bridge_catalog import (
    _quantization as _quantization,
)
from .sim_bridge_catalog import (
    _request_gaps as _request_gaps,
)
from .sim_bridge_catalog import (
    _request_records as _request_records,
)
from .sim_bridge_catalog import (
    _resolve_hw_token as _resolve_hw_token,
)
from .sim_bridge_catalog import (
    _runtime_bool as _runtime_bool,
)
from .sim_bridge_catalog import (
    _runtime_facts as _runtime_facts,
)
from .sim_bridge_catalog import (
    _strip_spec_cmd as _strip_spec_cmd,
)
from .sim_bridge_catalog import (
    _strip_timings as _strip_timings,
)
from .sim_bridge_catalog import (
    _structural_overrides as _structural_overrides,
)
from .sim_bridge_catalog import (
    _validate_case as _validate_case,
)
from .sim_bridge_catalog import (
    _workload as _workload,
)
from .sim_bridge_catalog import (
    resolve_sim_model_key as resolve_sim_model_key,
)
from .sim_bridge_catalog import (
    supported_hardware_skus as supported_hardware_skus,
)
from .sim_bridge_observed import (
    _NATIVE_TIMING_KEYS as _NATIVE_TIMING_KEYS,
)
from .sim_bridge_observed import (
    _RUNTIME_FACT_KEYS as _RUNTIME_FACT_KEYS,
)
from .sim_bridge_observed import (
    NATIVE_OBSERVATION_SCHEMA,
    _build_case,
    _bundle_from_mapping,
    _extract_observed,
    _find_case_record,
    _is_c7_report,
    _production_gaps,
    _source_observed_profile,
)
from .sim_bridge_observed import (
    NATIVE_REQUEST_SCHEMA as NATIVE_REQUEST_SCHEMA,
)
from .sim_bridge_observed import (
    _csv_path as _csv_path,
)
from .sim_bridge_observed import (
    _finalize_observed as _finalize_observed,
)
from .sim_bridge_observed import (
    _find_kv_ratio as _find_kv_ratio,
)
from .sim_bridge_observed import (
    _full_explicit_case as _full_explicit_case,
)
from .sim_bridge_observed import (
    _is_attention as _is_attention,
)
from .sim_bridge_observed import (
    _is_comm as _is_comm,
)
from .sim_bridge_observed import (
    _is_moe as _is_moe,
)
from .sim_bridge_observed import (
    _iter_csv as _iter_csv,
)
from .sim_bridge_observed import (
    _looks_like_case_record as _looks_like_case_record,
)
from .sim_bridge_observed import (
    _native_timing_path as _native_timing_path,
)
from .sim_bridge_observed import (
    _normalize_operators as _normalize_operators,
)
from .sim_bridge_observed import (
    _observed_from_api as _observed_from_api,
)
from .sim_bridge_observed import (
    _observed_from_benchmark as _observed_from_benchmark,
)
from .sim_bridge_observed import (
    _observed_from_op_csv as _observed_from_op_csv,
)
from .sim_bridge_observed import (
    _observed_from_report as _observed_from_report,
)
from .sim_bridge_observed import (
    _observed_from_step_trace as _observed_from_step_trace,
)
from .sim_bridge_observed import (
    _pct as _pct,
)
from .sim_bridge_observed import (
    _quant_from_kernel_file as _quant_from_kernel_file,
)
from .sim_bridge_observed import (
    _ratio as _ratio,
)
from .sim_bridge_observed import (
    _row_duration_us as _row_duration_us,
)
from .sim_bridge_observed import (
    _row_text as _row_text,
)
from .sim_bridge_observed import (
    _share_from_names as _share_from_names,
)
from .sim_bridge_observed import (
    _stat_median as _stat_median,
)
from .sim_native_bridge import (
    _DTYPE_STORAGE_ALIASES as _DTYPE_STORAGE_ALIASES,
)
from .sim_native_bridge import (
    _NATIVE_EXECUTION_CORES as _NATIVE_EXECUTION_CORES,
)
from .sim_native_bridge import (
    _T12_CONDITION_KEYS as _T12_CONDITION_KEYS,
)
from .sim_native_bridge import (
    _declared_slot_signature as _declared_slot_signature,
)
from .sim_native_bridge import (
    _dtype_identity as _dtype_identity,
)
from .sim_native_bridge import (
    _invocation_slots as _invocation_slots,
)
from .sim_native_bridge import (
    _native_api_mapping as _native_api_mapping,
)
from .sim_native_bridge import (
    _native_capture_selection,
    _native_conditions,
    _native_operator_identity,
    _native_request_identity,
    _native_row_abi_deriver,
)
from .sim_native_bridge import (
    _native_json_safe as _native_json_safe,
)
from .sim_native_bridge import (
    _native_merge_explicit_invocation as _native_merge_explicit_invocation,
)
from .sim_native_bridge import (
    _native_prediction_request_fields as _native_prediction_request_fields,
)
from .sim_native_bridge import (
    _native_request_condition_parts as _native_request_condition_parts,
)
from .sim_native_bridge import (
    _qbmm_t12_invocation as _qbmm_t12_invocation,
)
from .sim_native_bridge import (
    _request_abi_lowered as _request_abi_lowered,
)
from .sim_native_bridge import (
    _slot_shape_equivalent as _slot_shape_equivalent,
)
from .sim_native_bridge import (
    _slots_equivalent as _slots_equivalent,
)
from .sim_native_bridge import (
    _t12_abi as _t12_abi,
)
from .sim_native_bridge import (
    _t12_duration_ms as _t12_duration_ms,
)
from .sim_native_bridge import (
    _t12_invocation_from_request as _t12_invocation_from_request,
)
from .sim_native_bridge import (
    native_prediction_requests as native_prediction_requests,
)
from .sim_native_bridge import (
    predict_native_requests as predict_native_requests,
)


def export_native_observations(
    input_path: str | Path,
    *,
    conditions: Mapping[str, Any] | None = None,
    hardware: str | None = None,
    phase: str | None = None,
    model: str | None = None,
    quant: str | None = None,
    deployment_image_id: str | None = None,
    execution: Mapping[str, Any] | None = None,
    rank: str | int | None = None,
    max_events: int = 100_000,
    timeout_s: float = 30.0,
    include_hash: bool = False,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Export complete native events from one real ``kernel_details.csv``.

    The event tensor ABI, raw task/stream locator, local duration and causal
    stream order are retained.  The API-call expansion, cross-domain clock
    mapping and fused semantic membership are *not* invented: each remains an
    explicit missing/undeclared field.  Conditions come only from the caller.

    A request identity excludes every timing field.  Repeated events with the
    same ABI/conditions share a ``request_id`` and can be priced once by an
    independent native entry; their individual durations remain observations.
    """
    if not isinstance(max_events, int) or isinstance(max_events, bool) or max_events < 1:
        raise ProfilerUsageError("native max_events must be a positive integer")
    from ..sources.normalized import kernel_rows
    from ..sources.sources_csv import probe_csv

    rank_value_arg = (None if rank is None or not str(rank).strip()
                      else str(rank).strip())
    path, source_discovery = _native_capture_selection(
        input_path, rank=rank_value_arg)
    schema = probe_csv(path)
    condition_values, condition_sources, condition_gaps, condition_conflicts = (
        _native_conditions(
            conditions, hardware=hardware, phase=phase, model=model, quant=quant,
            deployment_image_id=deployment_image_id, execution=execution))
    rank_value = source_discovery["selected_rank"] or rank_value_arg
    from ..abi.native_tensor_abi import (
        native_abi_from_slots,
        native_abi_record,
        native_tensor_contract,
    )
    source_identity = {
        "kind": "kernel_details_csv", "path": str(path), "basename": path.name,
        "schema_version": schema.schema_version,
        "size_bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": sha256_file(path) if include_hash else None,
        "sha256_scope": "raw_file_bytes" if include_hash else None,
        "source_discovery": source_discovery,
    }
    rows = []
    truncated = False
    for index, row in enumerate(kernel_rows(
        path, rank_id=rank_value or "", rank_index=source_discovery["selected_rank_index"],
        max_rows=max_events + 2, timeout_s=timeout_s,
    )):
        if index >= max_events:
            truncated = True
            break
        event = row.event
        locator = dict(event.locator or {})
        operator, type_issue = _native_operator_identity(row, event)
        contract = native_tensor_contract(row)
        if operator is not None:
            abi = native_abi_record(row, kind=operator)
        elif contract is not None:
            abi = native_abi_from_slots(
                None, contract[2], contract[3], strict_operator=False)
        else:
            abi = native_abi_record(row)
        if type_issue:
            abi = {
                **abi, "native_operator": None,
                "issues": [
                    *abi.get("issues", ()),
                    {"slot": "native_operator", "reason": type_issue},
                ],
            }
        device = str(event.device_id or "").strip()
        stream = str(event.stream_id or "").strip()
        stream_missing = not stream
        stream_key = stream or f"missing-stream@{locator.get('row_index')}"
        device_missing = not device
        device_key = device or f"missing-device@{locator.get('row_index')}"
        clock_domain = (
            f"rank:{rank_value}/" if rank_value is not None else ""
        ) + f"device:{device_key}:stream:{stream_key}"
        clock = {
            "domain": clock_domain, "unit": "ns", "source_unit": "us",
            "scale_ns": 1000, "reference_domain": None, "offset_ns": None,
            "comparable": False,
            "source": "kernel_details.csv start/duration converted to ns once; "
                      "no cross-domain synchronization anchor retained",
        }
        ambiguity = []
        if type_issue:
            ambiguity.append({"slot": "native_operator", "reason": type_issue})
        if device_missing:
            ambiguity.append({"slot": "occurrence.device_id",
                              "reason": "missing_device_id"})
        ambiguity.extend(abi.get("issues", ()))
        if operator is None:
            status = ("candidate" if abi.get("inputs") or abi.get("outputs")
                      else "unidentified")
            basis = ("native_type_unresolved_slots_preserved"
                     if abi.get("inputs") or abi.get("outputs")
                     else "no_native_tensor_abi")
        elif device_missing:
            status, basis = "candidate", "device_scope_not_declared"
        elif abi.get("status") == "complete" and abi.get("verified"):
            status, basis = "confirmed", "complete_ordered_tensor_slots_and_device"
        else:
            status, basis = "candidate", "partial_native_tensor_abi"
        boundary = {
            "kind": "kernel",
            "native_operator": operator,
            "raw_kind": str(row.kind or ""),
            "raw_core": str(row.core or event.core or ""),
            "scope": ("one_complete_kernel_event" if status == "confirmed"
                      else "local_kernel_event_scope_incomplete"),
            "expansion": "single_kernel_row",
            "expansion_status": "api_call_not_retained_in_kernel_details_csv",
            "raw_kernel_name": row.name,
            "raw_task_type": event.task_type,
            "occurrence_scope": {
                "rank_declared": rank_value is not None,
                "device_declared": not device_missing,
                "stream_declared": not stream_missing,
                "native_type_declared": operator is not None,
            },
            "fusion": {
                "status": "not_evidenced", "members": [], "member_count": 1,
                "allocation": "none",
                "basis": "kernel_details_csv_has_no_semantic_subgraph_membership",
            },
        }
        occurrence = {
            "event_id": event.event_id,
            "rank": rank_value,
            "device_id": device or None,
            "stream_id": stream or None,
            "task_id": str(event.task_id or ""),
            "start_ns": int(row.start_ns),
            "end_ns": int(row.end_ns),
            "locator": locator,
            "core": event.core,
            "task_type": event.task_type,
            "op_state": event.op_state,
        }
        duration_ns = int(row.duration_ns)
        counters = {
            str(key): float(value) for key, value in dict(row.counters_us).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        rows.append({
            "row": row,
            "domain_key": (rank_value, device_key, stream_key, clock_domain),
            "stream_missing": stream_missing,
            "boundary": boundary, "abi": abi, "occurrence": occurrence,
            "clock": clock,
            "timing": {
                "duration_ns": duration_ns,
                "duration_ms": duration_ns / 1_000_000.0,
                "source_field": "Duration(us)", "source_unit": "us",
                "canonical_unit": "ns", "complete_in_window": True,
                "window_id": None,
            },
            "structure": {"status": status, "basis": basis,
                          "ambiguity": ambiguity},
            "evidence": {
                "pipe_times_us": counters,
                "block_num": row.blocks,
                "mix_block_num": event.mix_block_dim,
                "pmu_status": event.pmu_status,
                "wait_status": event.wait_status,
            },
            "source": {
                "path": str(path), "row_index": locator.get("row_index"),
                "source_discovery": source_discovery,
                "csv_line": locator.get("csv_line"),
                "schema_version": schema.schema_version,
            },
        })
    if not rows:
        return {
            "schema": NATIVE_OBSERVATION_SCHEMA, "source_identity": source_identity,
            "source_discovery": source_discovery,
            "conditions": {
                "declared": condition_values,
                "sources": condition_sources,
                "gaps": condition_gaps,
                "conflicts": condition_conflicts,
            },
            "window": {"kind": "per_domain", "count": 0,
                       "clock_comparable_across_domains": False},
            "windows": [], "observations": [], "truncated": truncated,
            "counts": {"events": 0, "confirmed": 0, "candidate": 0,
                       "unidentified": 0, "requests": 0, "windows": 0,
                       "devices": 0, "missing_device_id": 0,
                       "missing_native_type": 0, "missing_stream_id": 0},
            "limitations": ["no_complete_kernel_event_in_input"],
        }
    rows.sort(key=lambda item: (
        str(item["domain_key"][0]), str(item["domain_key"][1]),
        str(item["domain_key"][2]), item["occurrence"]["start_ns"],
        item["occurrence"]["end_ns"], item["occurrence"]["task_id"],
    ))
    domain_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in rows:
        domain_groups.setdefault(item["domain_key"], []).append(item)
    windows = []
    observations = []
    for domain_key, group in domain_groups.items():
        group.sort(key=lambda item: (
            item["occurrence"]["start_ns"], item["occurrence"]["end_ns"],
            item["occurrence"]["task_id"], item["occurrence"]["event_id"]))
        start_ns = min(item["occurrence"]["start_ns"] for item in group)
        end_ns = max(item["occurrence"]["end_ns"] for item in group)
        seed = {
            "source": source_identity["path"],
            "size_bytes": source_identity["size_bytes"],
            "mtime_ns": source_identity["mtime_ns"],
            "domain_key": [str(value) for value in domain_key],
            "start_ns": start_ns, "end_ns": end_ns, "count": len(group),
        }
        window_id = "window:" + canonical_sha256(seed)[:24]
        window = {
            "id": window_id,
            "kind": ("truncated_local_domain_range" if truncated
                     else "local_domain_range"),
            "rank": domain_key[0], "device_id": (
                None if str(domain_key[1]).startswith("missing-device@")
                else domain_key[1]),
            "stream_id": (None if str(domain_key[2]).startswith("missing-stream@")
                          else domain_key[2]),
            "clock_domain": domain_key[3],
            "start_ns": start_ns, "end_ns": end_ns,
            "duration_ms": (end_ns - start_ns) / 1_000_000.0,
            "event_count": len(group),
            "clock_comparable_across_domains": False,
            "source": "kernel_details.csv local clock/device/stream range",
        }
        if str(domain_key[1]).startswith("missing-device@"):
            window["device_scope"] = "not_declared"
        if str(domain_key[2]).startswith("missing-stream@"):
            window["stream_scope"] = "not_declared"
            window["window_scope"] = "event_local_no_stream"
        windows.append(window)
        for ordinal, item in enumerate(group):
            occurrence = item["occurrence"]
            timing = item["timing"]
            timing["window_id"] = window_id
            timing["window"] = {
                "id": window_id, "clock_domain": domain_key[3],
                "start_ns": start_ns, "end_ns": end_ns,
                "duration_ms": window["duration_ms"],
                "local_event_start_ns": occurrence["start_ns"],
                "local_event_end_ns": occurrence["end_ns"],
            }
            if item["stream_missing"]:
                item["causality"] = {
                    "domain_key": [str(value) for value in domain_key],
                    "stream_ordinal": None,
                    "basis": "stream_identity_missing_no_causal_edge",
                    "dependencies_established": False,
                    "predecessor_event_id": None,
                    "successor_event_id": None,
                }
            else:
                item["causality"] = {
                    "domain_key": [str(value) for value in domain_key],
                    "stream_ordinal": ordinal,
                    "basis": "same_rank_device_stream_clock_start_end_order",
                    "dependencies_established": True,
                    "predecessor_event_id": (
                        group[ordinal - 1]["occurrence"]["event_id"]
                        if ordinal else None),
                    "successor_event_id": (
                        group[ordinal + 1]["occurrence"]["event_id"]
                        if ordinal + 1 < len(group) else None),
                }
        observations.extend(group)
    derive_row_abi_invocation = _native_row_abi_deriver()
    for item in observations:
        request_identity = _native_request_identity(
            item["boundary"], item["abi"], condition_values,
            item["occurrence"], item["clock"], item["timing"]["window_id"],
            condition_gaps=condition_gaps,
            condition_conflicts=condition_conflicts)
        request_id = "request:" + canonical_sha256(request_identity)[:24]
        observation_id = "observation:" + canonical_sha256({
            "request_id": request_id, "event_id": item["occurrence"]["event_id"],
            "start_ns": item["occurrence"]["start_ns"],
            "end_ns": item["occurrence"]["end_ns"],
            "locator": item["occurrence"]["locator"],
        })[:24]
        event = item["row"].event
        item["abi_invocation"] = derive_row_abi_invocation(
            {
                "op_type": item["boundary"]["native_operator"],
                "name": event.name,
                "task_type": event.task_type,
                "input_shapes": event.input_shapes,
                "input_dtypes": event.input_dtypes,
                "input_formats": event.input_formats,
                "output_shapes": event.output_shapes,
                "output_dtypes": event.output_dtypes,
                "output_formats": event.output_formats,
            },
            source_origin="captured_csv",
        ).to_compact_dict()
        item.pop("row", None)
        item.update({
            "schema": "mindie-profiler-native-observation/1",
            "observation_id": observation_id, "request_id": request_id,
            "request_identity": request_identity,
            "conditions": condition_values,
            "condition_sources": condition_sources,
            "condition_gaps": condition_gaps,
            "condition_conflicts": condition_conflicts,
            "fusion": item["boundary"]["fusion"],
        })
    observations.sort(key=lambda item: (
        str(item["occurrence"].get("rank")), str(item["domain_key"][1]),
        str(item["occurrence"].get("stream_id")),
        item["occurrence"]["start_ns"], item["occurrence"]["end_ns"],
        item["occurrence"]["task_id"], item["observation_id"],
    ))
    id_by_event = {
        item["occurrence"]["event_id"]: item["observation_id"]
        for item in observations
    }
    for item in observations:
        causality = item["causality"]
        causality["stream_predecessor"] = id_by_event.get(
            causality.pop("predecessor_event_id", None))
        causality["stream_successor"] = id_by_event.get(
            causality.pop("successor_event_id", None))
    statuses = [item["structure"]["status"] for item in observations]
    missing_device_id = sum(
        1 for item in observations if item["occurrence"]["device_id"] is None)
    missing_native_type = sum(
        1 for item in observations if item["boundary"]["native_operator"] is None)
    missing_stream_id = sum(
        1 for item in observations if item["occurrence"]["stream_id"] is None)
    devices = sorted({
        item["occurrence"]["device_id"] for item in observations
        if item["occurrence"]["device_id"] is not None
    })
    report = {
        "schema": NATIVE_OBSERVATION_SCHEMA,
        "source_identity": source_identity,
        "source_discovery": source_discovery,
        "conditions": {
            "declared": condition_values,
            "sources": condition_sources,
            "gaps": condition_gaps,
            "conflicts": condition_conflicts,
        },
        "window": {
            "kind": "per_domain", "count": len(windows),
            "clock_comparable_across_domains": False,
            "windows": windows,
        },
        "windows": windows,
        "observations": observations,
        "truncated": truncated,
        "counts": {
            "events": len(observations),
            "confirmed": statuses.count("confirmed"),
            "candidate": statuses.count("candidate"),
            "unidentified": statuses.count("unidentified"),
            "requests": len({item["request_id"] for item in observations}),
            "windows": len(windows),
            "devices": len(devices),
            "missing_device_id": missing_device_id,
            "missing_native_type": missing_native_type,
            "missing_stream_id": missing_stream_id,
        },
        "limitations": [
            "api_call_expansion_not_retained_in_kernel_details_csv",
            "cross_domain_clock_not_mapped",
            "per_domain_local_windows_not_a_global_span",
            "causality_within_same_rank_device_stream_clock_only",
            "fusion_membership_not_declared_by_capture",
            *([] if not missing_device_id else [
                "missing_device_id_preserved_as_candidate_scope"]),
            *([] if not missing_native_type else [
                "native_type_missing_preserved_as_candidate"]),
            *([] if not missing_stream_id else [
                "missing_stream_id_no_causal_edges"]),
            *([] if not truncated else ["event_budget_truncated"]),
        ],
    }
    if output is not None:
        from ..analyze.report import write_report
        write_report(report, output)
    return report

def _attach_rank_selection(case: dict[str, Any], bundle: Mapping[str, Any]) -> None:
    selection = bundle.get("rank_selection")
    if not isinstance(selection, Mapping):
        return
    runtime = case.get("runtime")
    if not isinstance(runtime, dict):
        return
    metadata = runtime.get("metadata")
    if not isinstance(metadata, dict):
        metadata = runtime["metadata"] = {}
    provenance = metadata.get("profiler_provenance")
    if not isinstance(provenance, dict):
        provenance = metadata["profiler_provenance"] = {}
    provenance["rank_selection"] = dict(selection)
    if error := bundle.get("db_observed_error"):
        provenance["db_observed_error"] = error


def select_case_rank(root: str | Path, rank: str | int = "auto") -> tuple[RankSource, dict[str, Any]]:
    """Select one Case measurement rank without changing native-export strictness."""
    path = Path(root).expanduser()
    if path.is_file() and path.name.lower().startswith("trace_view") and path.suffix.lower() == ".json":
        sources = discover_rank_sources(path, source="trace")
    else:
        try:
            sources = discover_rank_sources(path, source="auto")
        except ProfilerUsageError as exc:
            if not path.is_dir() or not str(exc).startswith("no kernel_details.csv,"):
                raise
            sources = discover_rank_sources(path, source="trace")
    ordered = sorted(
        sources,
        key=lambda item: (
            item.rank_index is None,
            item.rank_index if item.rank_index is not None else 0,
            item.rank_id,
        ),
    )
    selected = ordered[0] if str(rank) == "auto" else resolve_ranks(sources, [rank])[0]
    return selected, {
        "selected_rank": selected.rank_id,
        "available_ranks": [item.rank_id for item in ordered],
        "selection_basis": "auto_lowest_numeric_rank" if str(rank) == "auto" else "explicit",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mindie-profiler export-sim-case", description="Export a measured capture/report as a mindie-sim Case with observed profile metadata.", allow_abbrev=False)
    parser.add_argument("input_path", nargs="?", default=None, help="capture directory, report JSON, or metadata JSON")
    parser.add_argument("--capture-dir", "--input", "--root", "--remote-root", dest="input_option", default=None, help="capture directory or JSON input")
    parser.add_argument("--chip", "--hardware", dest="chip", default=None, help="explicit Ascend SKU override (e.g. Ascend910B4, Ascend910_9392)")
    for flag in ("tp", "dp", "ep", "pp"):
        parser.add_argument(f"--{flag}", type=int, default=None, help=f"explicit {flag.upper()} parallelism degree override")
    for flags, dest, label in ((("--batch-size", "--concurrency"), "batch_size", "batch size / concurrency"), (("--seq-len", "--prompt-tokens"), "seq_len", "input sequence / prompt token length"), (("--decode-steps", "--output-tokens"), "decode_steps", "decode step / output token count")):
        parser.add_argument(*flags, dest=dest, type=int, default=None, help=f"explicit {label} override")
    for flag in ("model", "phase", "quant", "graph-mode", "hccl-expansion-mode"):
        parser.add_argument(f"--{flag}", default=None, help=f"explicit {flag.replace('-', ' ')} override")
    parser.add_argument("--observation-csv", type=Path, help="explicit step, API, or operator summary CSV within the capture")
    parser.add_argument("--prefix-len", type=int, help="explicit reused prompt token count")
    parser.add_argument("--rank", default="auto",
                        help="rank id/index for Case measurement files, or 'auto' (lowest numeric rank)")
    parser.add_argument("--max-num-seqs", type=int, default=None, help="runtime.max_num_seqs")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="runtime.max_num_batched_tokens")
    parser.add_argument("--max-model-len", type=int, default=None, help="runtime.max_model_len")
    parser.add_argument("--kv-block-size", type=int, default=None, help="runtime.kv_block_size")
    parser.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction,
                        default=None, help="runtime.enable_chunked_prefill")
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction,
                        default=None, help="runtime.async_scheduling")
    parser.add_argument("--kv-cache-dtype", default=None, help="KV cache storage dtype override (e.g. bf16, int8, fp8_e4m3)")
    parser.add_argument("--draft-max-model-len", type=int, default=None, help="runtime.metadata.draft_max_model_len")
    parser.add_argument("--cp", type=int, default=None, help="context-parallel degree override")
    parser.add_argument("--pcp", type=int, default=None, help="prefill-context-parallel degree override")
    parser.add_argument("--model-config", dest="model_config", default=None, help="explicit model config.json path (HuggingFace config)")
    parser.add_argument("--diagnostic", action="store_true",
                        help="legacy descriptive export; fills defaults only when explicitly requested")
    parser.add_argument("--output", "-o", default=None, help="write exported mindie-sim Case JSON to path (prints summary receipt)")
    return parser

def _iter_files(root: Path, max_depth: int = 4, max_files: int = 4096) -> list[Path]:
    found: list[Path] = []
    for current, dirs, names in os.walk(root, onerror=_walk_err):
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and depth < max_depth)
        for name in sorted(names):
            found.append(Path(current) / name)
            if len(found) >= max_files:
                return found
    return sorted(found, key=lambda item: (len(item.relative_to(root).parts), str(item)))

def _report_matches_source(report: Mapping[str, Any], rank_id: str, path: str) -> bool:
    accounting = _mapping(report.get("accounting")) or report
    windows = accounting.get("window_accounting") or ()
    if not isinstance(windows, Sequence) or {_mapping(row).get("rank_id") for row in windows} != {rank_id}:
        return False
    sources = _mapping(report.get("source_identity")).get("sources")
    if not isinstance(sources, list) or len(sources) != 1:
        return False
    row = _mapping(sources[0])
    if row.get("rank_id") != rank_id or not isinstance(row.get("path"), str):
        return False
    target = Path(path).resolve()
    if Path(row["path"]).resolve() != target:
        return False
    stat = target.stat()
    return row.get("size_bytes") == stat.st_size and row.get("mtime_ns") == stat.st_mtime_ns



def _observe_selected_source(
    bundle: dict[str, Any], selected: RankSource, selection: dict[str, Any], *,
    diagnostic: bool = False,
) -> None:
    bundle["rank_selection"] = selection
    bundle["selected_rank"] = selected.rank_id
    if selected.kind not in {"csv", "db", "trace"} or (diagnostic and bundle["report"] is not None):
        return
    try:
        bundle["source_observed"] = _source_observed_profile(selected)
    except ProfilerError as exc:
        if selected.kind != "db":
            raise
        if not diagnostic:
            raise ProfilerUsageError(
                f"selected DB observation failed for rank {selected.rank_id} ({selected.path}): {exc}"
            ) from exc
        bundle["db_observed_error"] = str(exc)


_SUMMARY_CSV_NAMES = {"step_trace_time.csv", "op_statistic.csv", "api_statistic.csv"}


def _select_summary(path: Path, rank: str | int) -> tuple[RankSource, dict[str, Any]]:
    if path.name not in _SUMMARY_CSV_NAMES or not path.is_file():
        raise ProfilerUsageError(f"expected an existing exporter summary CSV: {path}")
    selected, selection = select_case_rank(path, rank)
    return selected, {**selection, "selection_basis": "explicit_summary_csv"}


def _bundle_from_dir(root: Path, *, rank: str | int = "auto", diagnostic: bool = False,
                     observation_csv: Path | None = None) -> dict[str, Any]:
    bundle = {**_empty_bundle(root), "source_path": str(root)}
    selected = None
    selection = None
    if observation_csv is not None:
        summary = (root / observation_csv).resolve()
        if not summary.is_relative_to(root):
            raise ProfilerUsageError(f"summary CSV must be within the capture: {summary}")
        selected, selection = _select_summary(summary, rank)
        bundle["summary_csv"] = summary
    elif root.is_dir():
        try:
            selected, selection = select_case_rank(root, rank)
        except ProfilerUsageError as exc:
            if str(rank) != "auto" or not str(exc).startswith("no "):
                raise
            selected, selection = None, None
    if selected is not None:
        measurement_root = Path(selected.rank_dir).resolve()
        source_path = selected.path
    else:
        measurement_root = root.resolve()
        source_path = None
    files = _iter_files(root)
    metadata_bytes = 0
    metadata_limit = _METADATA_BYTES
    for path in files:
        name = path.name.lower()
        resolved = path.resolve()
        measurement_file = (
            name in _CSV_NAMES
            or (name.startswith(("ascend_pytorch_profiler", "msprof")) and name.endswith(".db"))
            or (name.startswith("trace_view") and name.endswith(".json"))
        )
        if measurement_file and measurement_root not in resolved.parents and resolved != measurement_root:
            continue
        if name in _JSON_NAMES:
            key = _JSON_NAMES[name]
            if key == "report" and bundle["report"] is not None:
                continue
            if key != "report" and key in bundle["json"]:
                continue
            file_size = path.stat().st_size
            if metadata_bytes + file_size > metadata_limit:
                if key == "report" and selected is not None:
                    continue
                raise ProfilerUsageError(f"sim capture metadata exceeds 16 MiB: {path}")
            raw = _read_metadata(path, root=root, limit=metadata_limit - metadata_bytes, kind="JSON")
            metadata_bytes += len(raw)
            payload = _decode_metadata_json(raw, path)
            if key != "report" and key not in bundle["json"]:
                bundle["json"][key] = payload
            if _is_c7_report(payload) and bundle["report"] is None and (
                selected is None or (source_path is not None
                                     and _report_matches_source(payload, selected.rank_id, source_path))
            ):
                bundle["report"] = payload
            if key == "run_meta" and isinstance(payload, Mapping) and isinstance(payload.get("env"), Mapping):
                bundle["env"].update({str(k): str(v) for k, v in payload["env"].items()})
        elif name == "profiler_metadata.json" and "profiler_metadata" not in bundle["json"]:
            if resolved.parent != root and measurement_root not in resolved.parents:
                continue
            file_size = path.stat().st_size
            if metadata_bytes + file_size > metadata_limit:
                raise ProfilerUsageError(f"sim capture metadata exceeds 16 MiB: {path}")
            raw = _read_metadata(path, root=root, limit=metadata_limit - metadata_bytes, kind="JSON")
            metadata_bytes += len(raw)
            payload = _decode_metadata_json(raw, path)
            bundle["json"]["profiler_metadata"] = payload
            if isinstance(payload, Mapping) and isinstance(payload.get("ENV_VARIABLES"), Mapping):
                for ek, ev in payload["ENV_VARIABLES"].items():
                    if isinstance(ev, str) and ev.strip():
                        bundle["env"].setdefault(str(ek), ev.strip())
        elif name in {"meta.env", "cmd.sh"}:
            file_size = path.stat().st_size
            if metadata_bytes + file_size > metadata_limit:
                raise ProfilerUsageError(f"sim capture metadata exceeds 16 MiB: {path}")
            raw = _read_metadata(path, root=root, limit=metadata_limit - metadata_bytes, kind="text")
            metadata_bytes += len(raw)
            text = raw.decode("utf-8", errors="replace")
            if name == "meta.env":
                bundle["env"].update(_parse_env(text))
            elif not bundle["cmd"]:
                bundle["cmd"] = text
        elif name in _CSV_NAMES and name not in bundle["csv"]:
            bundle["csv"][name] = path
    if observation_csv is not None:
        bundle["rank_selection"] = selection
        bundle["selected_rank"] = selected.rank_id
    elif selected is not None:
        _observe_selected_source(bundle, selected, selection, diagnostic=diagnostic)
    has_wave = bool({"run_meta", "benchmark_summary", "client_cell"} & bundle["json"].keys() or bundle["env"] or bundle["cmd"] or {"op_statistic.csv", "step_trace_time.csv", "api_statistic.csv"} & bundle["csv"].keys())
    has_prof = selected is not None or bool({"capture", "provenance"} & bundle["json"].keys() or "kernel_details.csv" in bundle["csv"] or any(("ascend_pytorch_profiler" in p.name and p.suffix == ".db") or any(part.startswith("rank_") for part in p.parts) for p in files))
    bundle["source_kind"] = ("capture_directory" if (has_wave and has_prof) else "wave5_capture" if has_wave else "profiler_capture" if has_prof else "directory")
    bundle["case_record"] = _find_case_record(bundle)
    return bundle

def _load_input(source: str | Path | Mapping[str, Any], *, rank: str | int = "auto",
                diagnostic: bool = False, observation_csv: Path | None = None) -> dict[str, Any]:
    if isinstance(source, Mapping):
        if observation_csv is not None:
            raise ProfilerUsageError("observation_csv requires a capture directory")
        return _bundle_from_mapping(dict(source), None)
    try:
        path = Path(source).expanduser().resolve()
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot resolve input: {exc}") from exc
    if path.is_dir():
        return _bundle_from_dir(path, rank=rank, diagnostic=diagnostic, observation_csv=observation_csv)
    if observation_csv is not None:
        raise ProfilerUsageError("observation_csv requires a capture directory")
    if not path.is_file():
        raise ProfilerUsageError(f"input does not exist: {path}")
    suffix = path.suffix.lower()
    is_trace = suffix == ".json" and path.name.lower().startswith("trace_view")
    if suffix == ".json" and not is_trace:
        return _bundle_from_mapping(_read_json(path), path)
    if is_trace or suffix in {".db", ".csv", ".gz"}:
        bundle = {**_empty_bundle(path.parent), "source_path": str(path),
                  "source_kind": "profiler_capture"}
        is_csv = suffix in {".csv", ".gz"}
        if is_csv:
            bundle["csv"][path.name] = path
        if path.name in _SUMMARY_CSV_NAMES:
            selected, selection = _select_summary(path, rank)
            bundle.update(summary_csv=path, selected_rank=selected.rank_id, rank_selection=selection)
        if not is_csv or path.name.startswith(("kernel_details.", "op_summary_", "task_time")):
            selected, selection = select_case_rank(path, rank)
            _observe_selected_source(bundle, selected, selection, diagnostic=diagnostic)
        return bundle
    if suffix in {".env", ".sh", ".txt"}:
        text, bundle = _read_text(path), {**_empty_bundle(path.parent), "source_kind": "metadata_file"}
        if suffix == ".env":
            bundle.update(env=_parse_env(text), text=text)
        else:
            bundle["cmd"] = text
        return bundle
    raise ProfilerUsageError(f"unsupported input file type: {path.suffix or path.name}")

def export_sim_case(input_path: str | Path | Mapping[str, Any], *, chip: str | None = None, model: str | None = None, tp: int | None = None, dp: int | None = None, ep: int | None = None, pp: int | None = None, cp: int | None = None, pcp: int | None = None, batch_size: int | None = None, seq_len: int | None = None, prefix_len: int | None = None, decode_steps: int | None = None, phase: str | None = None, quant: str | None = None, graph_mode: str | None = None, hccl_expansion_mode: str | None = None, rank: str | int = "auto", observation_csv: str | Path | None = None, runtime_overrides: Mapping[str, Any] | None = None, model_config: str | Path | Mapping[str, Any] | None = None, output: str | Path | None = None, diagnostic: bool = False) -> dict[str, Any]:
    """Export a production simulation Case only from complete request facts.

    ``diagnostic=True`` is the explicit legacy/descriptive mode: it preserves
    the old defaulted Case, lists every filled default and sets
    ``production_prediction=false``.  The ordinary path raises a concrete gap
    instead of emitting a schema-valid guess.
    """
    overrides = {"chip": chip, "model": model, "tp": tp, "dp": dp, "ep": ep, "pp": pp, "cp": cp, "pcp": pcp, "batch_size": batch_size, "seq_len": seq_len, "prefix_len": prefix_len, "decode_steps": decode_steps, "phase": phase, "quant": quant, "graph_mode": graph_mode, "hccl_expansion_mode": hccl_expansion_mode}
    from .sim_bridge_observed import _RUNTIME_OVERRIDE_KEYS

    runtime_values = {
        key: value for key, value in (runtime_overrides or {}).items()
        if key in _RUNTIME_OVERRIDE_KEYS and value is not None
    }
    applied = sorted(k for k, v in overrides.items() if v is not None and v != "")
    applied.extend(f"runtime.{key}" for key in sorted(runtime_values))
    bundle = _load_input(input_path, rank=rank, diagnostic=diagnostic,
                         observation_csv=Path(observation_csv) if observation_csv is not None else None)
    if model_config is not None:
        cfg_obj = _read_json(Path(model_config).expanduser().resolve()) if isinstance(model_config, (str, Path)) else dict(model_config)
        if isinstance(cfg_obj, Mapping):
            bundle.setdefault("json", {})["model_config"] = dict(cfg_obj)
            overrides["explicit_model_config"] = True
    explicit = bundle.get("explicit_case")
    precomposed = isinstance(explicit, Mapping) and not applied and model_config is None
    if precomposed:
        case = json.loads(json.dumps(explicit))
    else:
        candidate = bundle.get("explicit_case_candidate")
        candidate_gaps = _case_request_gaps(candidate) if isinstance(candidate, Mapping) else []
        if candidate_gaps and not diagnostic:
            error = ProfilerUsageError("sim_case_incomplete:" + ";".join(candidate_gaps))
            error.gaps = candidate_gaps
            raise error
        facts = _extract_facts(bundle, overrides, diagnostic=diagnostic)
        facts["runtime_facts"].update(runtime_values)
        gaps = _production_gaps(facts)
        if gaps and not diagnostic:
            error = ProfilerUsageError("sim_case_incomplete:" + ";".join(gaps))
            error.gaps = gaps
            raise error
        observed = _extract_observed(bundle, facts, diagnostic=diagnostic)
        case = _build_case(facts, observed, applied, diagnostic=diagnostic)
        if diagnostic:
            metadata = case["runtime"].setdefault("metadata", {})
            metadata.update(
                production_prediction=False, diagnostic_mode=True, diagnostic_gaps=list(gaps),
                diagnostic_filled_values=_diagnostic_filled_values(facts, case, gaps),
            )
            aggregate = _mapping(_mapping(facts.get("workload")).get("_aggregate"))
            if aggregate.get("out_tokens") is not None or aggregate.get("n_ok") is not None:
                metadata["diagnostic_aggregate"] = dict(aggregate)
    _validate_case(case, precomposed=precomposed, diagnostic=diagnostic)
    _attach_rank_selection(case, bundle)
    if output is not None:
        from ..analyze.report import write_report
        write_report(case, output)
    return case

def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw[1:] if (raw and raw[0] == "export-sim-case") else raw)
    if not (source := args.input_option or args.input_path):
        print("mindie-profiler export-sim-case: an input path or --capture-dir is required", file=sys.stderr)
        return 2
    runtime_overrides = {
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_model_len": args.max_model_len,
        "kv_block_size": args.kv_block_size,
        "enable_chunked_prefill": args.enable_chunked_prefill,
        "async_scheduling": args.async_scheduling,
        "kv_cache_dtype": args.kv_cache_dtype,
        "draft_max_model_len": args.draft_max_model_len,
    }
    try:
        case = export_sim_case(source, chip=args.chip, model=args.model, tp=args.tp, dp=args.dp, ep=args.ep, pp=args.pp, cp=args.cp, pcp=args.pcp, batch_size=args.batch_size, seq_len=args.seq_len, prefix_len=args.prefix_len, decode_steps=args.decode_steps, phase=args.phase, quant=args.quant, graph_mode=args.graph_mode, hccl_expansion_mode=args.hccl_expansion_mode, rank=args.rank, observation_csv=args.observation_csv, runtime_overrides=runtime_overrides, model_config=args.model_config, output=args.output, diagnostic=args.diagnostic)
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie-profiler export-sim-case: {remote_guide_hint(exc)}", file=sys.stderr)
        return 2
    metadata = _mapping(_mapping(case.get("runtime")).get("metadata"))
    prov = _mapping(metadata.get("profiler_provenance"))
    summary = {"output": args.output, "schema_version": BRIDGE_SCHEMA,
               "source_kind": prov.get("source_kind"), "cell_tag": prov.get("cell_tag"),
               "hardware": prov.get("extracted_hardware"), "model": prov.get("extracted_model"),
               "production_prediction": metadata.get("production_prediction", True)}
    if metadata.get("diagnostic_gaps"):
        summary["diagnostic_gaps"] = metadata["diagnostic_gaps"]
    print(json.dumps(summary if args.output else case, ensure_ascii=False, indent=None if args.output else 2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
