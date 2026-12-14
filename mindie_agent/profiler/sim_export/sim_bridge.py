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
  and ``slo``; observed timings stay in ``runtime.profiler_provenance.observed_profile``;
  missing measurements stay ``None``; extraction is order-independent.
[Timeouts & Locks] Bounded metadata reads and streaming CSV scans; no locks/I/O side effects.
[Side-Effect Policy] Export helpers read only; callers write the requested JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from ...contracts.digest import canonical_sha256
from ...contracts.stage_e_admission import SimulationAdmissionMode
from ...contracts.wire import SIM_CASE
from ...core.io import atomic_write_text, sha256_file
from ..analyze.segment import RankSource, discover_rank_sources, resolve_ranks
from ..sources.capture_bundle import kernel_csv_candidates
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
    JsonObject,
    JsonValue,
    _case_request_gaps,
    _decode_metadata_json,
    _empty_bundle,
    _extract_facts,
    _mapping,
    _parse_env,
    _read_json,
    _read_metadata,
    _read_text,
    _validate_export_admission,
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
    _declared_profile_step,
    _extract_observed,
    _find_case_record,
    _is_c7_report,
    _production_gaps,
    _profile_step_gaps,
    _require_measured_lineage,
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
    targets: list[JsonObject] = []
    if isinstance(typed_prov := runtime.get("profiler_provenance"), dict):
        targets.append(typed_prov)
    # JSON wire input for Software.from_mapping (and exported case wire contract).
    if isinstance(legacy_meta := runtime.get("metadata"), dict):
        legacy_prov = legacy_meta.get("profiler_provenance")
        if not isinstance(legacy_prov, dict):
            legacy_prov = legacy_meta["profiler_provenance"] = {}
        targets.append(legacy_prov)
    elif not targets:
        typed_prov = runtime["profiler_provenance"] = {}
        targets.append(typed_prov)
    error = bundle.get("db_observed_error")
    for provenance in targets:
        provenance["rank_selection"] = dict(selection)
        if error:
            provenance["db_observed_error"] = error


def _apply_runtime_admission(
    runtime: JsonObject, *, production_prediction: bool, diagnostic_mode: bool,
) -> None:
    admission = runtime.get("admission")
    if not isinstance(admission, dict):
        admission = runtime["admission"] = {}
    # JSON wire input for Software.from_mapping: carry composed wire admission fields into top-level admission.
    legacy_meta = _mapping(runtime.get("metadata"))
    for key in (
        "stage_e_admission_mode", "provenance_tier",
        "model_checkpoint_fingerprint", "effective_quant_class",
    ):
        if key not in admission and key in legacy_meta:
            admission[key] = legacy_meta[key]
    admission["production_prediction"] = production_prediction
    admission["diagnostic_mode"] = diagnostic_mode
    # JSON wire input for Software.from_mapping (and exported case wire contract).
    meta_out = runtime.setdefault("metadata", {})
    if isinstance(meta_out, dict):
        meta_out["production_prediction"] = production_prediction
        if diagnostic_mode:
            meta_out["diagnostic_mode"] = True


_NUMBERED_KERNEL = re.compile(r"kernel_details_rank(\d+)\.csv(?:\.gz)?", re.IGNORECASE)
_CAPTURE_DECLARATIONS = ("capture_meta.json", "capture_manifest.json")


def _numbered_rank(path: Path) -> int | None:
    match = _NUMBERED_KERNEL.fullmatch(path.name)
    return int(match[1]) if match else None


def select_case_rank(root: str | Path, rank: str | int = "auto") -> tuple[RankSource, dict[str, Any]]:
    """Select one Case measurement rank from either archive or canonical sources."""
    path = Path(root).expanduser()
    if path.is_dir():
        candidates = kernel_csv_candidates(path)
        flat = [item for item in candidates if _numbered_rank(item) is not None]
    else:
        flat = [path] if _numbered_rank(path) is not None else []
    if (path.is_dir() and str(rank) == "auto" and candidates
            and candidates[0].name in {"kernel_details.csv", "kernel_details.csv.gz"}):
        sources = discover_rank_sources(candidates[0], source="csv")
    elif flat:
        sources = []
        for item in flat:
            source, = discover_rank_sources(item, source="csv")
            index = _numbered_rank(item)
            sources.append(replace(source, rank_id=f"rank{index}", rank_index=index))
        if len({source.rank_index for source in sources}) != len(sources):
            raise ProfilerUsageError(f"duplicate numbered kernel CSVs under {path}; select a file explicitly")
    elif path.is_file() and path.name.lower().startswith("trace_view") and path.suffix.lower() == ".json":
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
    parser = argparse.ArgumentParser(prog="mindie profiler export-sim-case", description="Export a measured capture/report as a mindie sim Case with observed profile metadata.", allow_abbrev=False)
    parser.add_argument("input_path", nargs="?", default=None, help="capture directory, report JSON, or metadata JSON")
    parser.add_argument("--capture-dir", "--input", "--root", "--remote-root", dest="input_option", default=None, help="capture directory or JSON input")
    parser.add_argument("--chip", "--hardware", dest="chip", default=None, help="explicit Ascend SKU override (e.g. Ascend910B4, Ascend910_9392)")
    for flag in ("tp", "dp", "ep", "pp"):
        parser.add_argument(f"--{flag}", type=int, default=None, help=f"explicit {flag.upper()} parallelism degree override")
    for flags, dest, label in ((("--batch", "--batch-size", "--concurrency"), "batch_size", "batch size / concurrency"), (("--prompt-len", "--seq-len", "--prompt-tokens"), "seq_len", "input sequence / prompt token length"), (("--output-len", "--decode-steps", "--output-tokens"), "decode_steps", "decode step / output token count")):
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
    parser.add_argument("--draft-max-model-len", type=int, default=None, help="runtime.speculative_input.draft_max_model_len")
    parser.add_argument("--cp", "--dcp", type=int, default=None, help="decode context-parallel degree override")
    parser.add_argument("--sp", action=argparse.BooleanOptionalAction, default=None,
                        help="sequence parallelism override")
    parser.add_argument("--pcp", type=int, default=None, help="prefill-context-parallel degree override")
    parser.add_argument("--model-config", dest="model_config", default=None, help="explicit model config.json path (HuggingFace config)")
    parser.add_argument("--diagnostic", action="store_true",
                        help="mark a complete export as diagnostic")
    parser.add_argument("--output", "-o", default=None, help="write exported mindie sim Case JSON to path (prints summary receipt)")
    return parser

def _iter_files(root: Path, max_depth: int = 4, max_files: int = 4096) -> list[Path]:
    found: list[Path] = []
    for current, dirs, names in os.walk(root, onerror=_walk_err):
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and depth < max_depth)
        for name in sorted(names):
            found.append(Path(current) / name)
            if len(found) > max_files:
                raise ProfilerUsageError(f"capture metadata discovery exceeded {max_files} files under {root}")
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
    if selected.kind not in {"csv", "db", "trace"}:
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


_REQUEST_LOG = re.compile(r"(?:bench(?:mark)?|profiled|request)(?:[_-](?:results?|requests?|log))?s?\.jsonl$")
_LAUNCH_LOG = re.compile(r"(?i)(?:^|\s)(?:(?:[^\s]+/)?vllm\s+serve|"
                         r"python\S*\s+-m\s+(?:vllm\.entrypoints\.openai\.api_server|sglang\.launch_server)|"
                         r"(?:[^\s]+/)?mindie(?:-service|service_daemon|serv_daemon|\s+serve))(?=\s|$)")


def _bundle_from_dir(root: Path, *, rank: str | int = "auto", diagnostic: bool = False,
                     observation_csv: Path | None = None,
                     selected_file: Path | None = None, rank_root: Path | None = None,
                     manifest_path: Path | None = None) -> dict[str, Any]:
    bundle = {**_empty_bundle(root), "source_path": str(selected_file or rank_root or root)}
    if manifest_path is None and selected_file is None:
        csvs = kernel_csv_candidates(rank_root or root)
        if len(csvs) == 1:
            manifest_path = _subcapture_manifest(csvs[0])
    files = _iter_files(root)
    reports = []
    deferred = []
    metadata_bytes = 0
    for path in files:
        name = path.name.lower()
        if name in _CSV_NAMES or name == "profiler_metadata.json" or _JSON_NAMES.get(name) == "report":
            deferred.append(path)
            continue
        key = "capture_archive" if path == manifest_path else _JSON_NAMES.get(name)
        if key == "capture_archive" and path != manifest_path and (manifest_path is not None or path.parent != root):
            continue
        request_log = _REQUEST_LOG.fullmatch(name)
        launch_log = name in {"server.log", "launch.log", "launch.sh", "serve.sh"}
        if not key and not request_log and not launch_log and name not in {"meta.env", "cmd.sh"}:
            continue
        if key in bundle["json"] and key != "capture_archive":
            continue
        raw = _read_metadata(path, root=root, limit=_METADATA_BYTES - metadata_bytes, kind="capture")
        metadata_bytes += len(raw)
        if key:
            payload = _decode_metadata_json(raw, path)
            if key == "capture_archive":
                if isinstance(payload, list):
                    payload = {"kernel_csvs": payload}
                prior = _mapping(bundle["json"].get(key))
                current = _mapping(payload)
                _validate_export_admission(current, diagnostic=diagnostic)
                _validate_export_admission(_mapping(current.get("result")), diagnostic=diagnostic)
                if name == "capture_meta.json":
                    current, prior = prior, current
                bundle["json"][key] = {
                    **current, **prior,
                    "result": {**_mapping(current.get("result")), **_mapping(prior.get("result"))},
                }
            else:
                bundle["json"][key] = payload
        elif request_log:
            rows = [_decode_metadata_json(line, path) for line in raw.splitlines() if line.strip()]
            if any(not isinstance(row, Mapping) for row in rows):
                raise ProfilerUsageError(f"{path.name}: expected request records")
            bundle.setdefault("request_log", []).extend(rows)
        elif launch_log:
            if not bundle["cmd"]:
                for line in raw.decode("utf-8").splitlines():
                    if match := _LAUNCH_LOG.search(line):
                        bundle["cmd"] = line[match.start():].strip()
                        break
        elif name == "meta.env":
            bundle["env"].update(_parse_env(raw.decode("utf-8")))
        elif not bundle["cmd"]:
            bundle["cmd"] = raw.decode("utf-8")

    run_meta = _mapping(bundle["json"].get("run_meta"))
    archive = _mapping(bundle["json"].get("capture_archive"))
    selected_file, archive = _select_archived_measurement(root, selected_file, archive)
    if archive:
        bundle["json"]["capture_archive"] = archive
    saved = {**run_meta, **archive, **_mapping(archive.get("result"))}
    bundle["env"] = {**{key: str(value) for key, value in _mapping(saved.get("env")).items()
                       if value is not None}, **bundle["env"]}
    argv = saved.get("serve_argv") or saved.get("argv") or saved.get("launch_argv")
    if argv and not bundle["cmd"]:
        if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
            raise ProfilerUsageError("capture launch argv must be an array of strings")
        bundle["cmd"] = shlex.join(argv)

    if not bundle["cmd"]:
        command = _first_string(saved.get("launch_command"), saved.get("command"))
        if command:
            bundle["cmd"] = command

    selected = None
    selection = None
    if observation_csv is not None:
        summary = (root / observation_csv).resolve()
        if not summary.is_relative_to(root):
            raise ProfilerUsageError(f"summary CSV must be within the capture: {summary}")
        selected, selection = _select_summary(summary, rank)
        bundle["summary_csv"] = summary
    elif selected_file is not None and selected_file.name in _SUMMARY_CSV_NAMES:
        selected, selection = _select_summary(selected_file, rank)
        bundle["summary_csv"] = selected_file
    else:
        try:
            selected, selection = select_case_rank(selected_file or rank_root or root, rank)
        except ProfilerUsageError as exc:
            if selected_file is not None or str(rank) != "auto" or not str(exc).startswith("no "):
                raise

    measurement_root = Path(selected.rank_dir).resolve() if selected else root
    for path in deferred:
        name = path.name.lower()
        if path.parent != root and not path.resolve().is_relative_to(measurement_root):
            continue
        if name in _CSV_NAMES:
            bundle["csv"].setdefault(name, path)
            continue
        if name == "profiler_metadata.json" and "profiler_metadata" in bundle["json"]:
            continue
        if _JSON_NAMES.get(name) == "report" and selected and path.stat().st_size > _METADATA_BYTES - metadata_bytes:
            continue
        raw = _read_metadata(path, root=root, limit=_METADATA_BYTES - metadata_bytes, kind="JSON")
        metadata_bytes += len(raw)
        payload = _decode_metadata_json(raw, path)
        if name == "profiler_metadata.json":
            bundle["json"]["profiler_metadata"] = payload
            for key, value in _mapping(_mapping(payload).get("ENV_VARIABLES")).items():
                if isinstance(value, str) and value.strip():
                    bundle["env"].setdefault(key, value.strip())
        elif _is_c7_report(payload):
            reports.append(payload)
    bundle["report"] = next((report for report in reports if selected is None or (
        selected.path is not None and _report_matches_source(report, selected.rank_id, selected.path)
    )), None)
    if bundle["report"] is not None:
        _require_measured_lineage(bundle["report"])
        _validate_export_admission(bundle["report"], diagnostic=diagnostic)

    if bundle.get("summary_csv") is not None:
        bundle["rank_selection"] = selection
        bundle["selected_rank"] = selected.rank_id
    elif selected is not None:
        _observe_selected_source(bundle, selected, selection, diagnostic=diagnostic)
        _verify_archive_rank(selected, archive, _mapping(bundle.get("source_observed")), root=root)
    from ..analyze.analyze import _capture_provenance

    bundle["capture_provenance"] = _capture_provenance(root, (selected,) if selected is not None else ())
    bundle["source_kind"] = "capture_directory" if selected or archive else "directory"
    bundle["case_record"] = _find_case_record(bundle)
    return bundle


def _select_archived_measurement(
    root: Path, selected_file: Path | None, archive: dict[str, Any],
) -> tuple[Path | None, dict[str, Any]]:
    """Bind a multi-arm manifest to one explicit measurement before rank resolution."""
    arms = {row["kernel_csv"]: row for raw in archive.get("subcaptures", ())
            if (row := _mapping(raw)).get("kernel_csv") and row.get("status") == "ok"}
    if not arms:
        return selected_file, archive
    if selected_file is None:
        if len(arms) != 1:
            raise ProfilerUsageError(
                "capture has multiple measurement arms; pass one of the kernel CSVs explicitly: "
                + ", ".join(sorted(arms))
            )
        selected_file = root / next(iter(arms))
    if selected_file.name not in arms:
        raise ProfilerUsageError(f"{selected_file.name}: file not declared in capture measurement arms")
    resolved = selected_file.resolve()
    if not resolved.is_relative_to(root):
        raise ProfilerUsageError(f"{selected_file.name}: kernel CSV is outside the capture directory")
    return resolved, {**archive, **arms[selected_file.name]}


def _verify_archive_rank(
    source: RankSource, archive: Mapping[str, Any], observed: Mapping[str, Any], *, root: Path,
) -> None:
    if not archive or source.csv_path is None:
        return
    path = Path(source.csv_path)
    resolved_root, resolved_path = root.resolve(), path.resolve()
    rel = resolved_path.relative_to(resolved_root).as_posix() if resolved_path.is_relative_to(resolved_root) else path.name
    saved = {**archive, **_mapping(archive.get("result"))}
    rows_by_field_and_path: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for field in ("kernel_csvs", "exported_rank_coordinates"):
        rows = saved.get(field, ())
        field_entries: list[dict[str, Any]] = []
        match rows:
            case Mapping():
                field_entries.extend({**_mapping(value), "file": key} for key, value in rows.items())
            case str() | bytes():
                continue
            case Sequence():
                field_entries.extend({"file": row} if isinstance(row, str) else dict(row)
                                     for row in rows if isinstance(row, (str, Mapping)))
        by_path = rows_by_field_and_path.setdefault(field, {})
        for row in field_entries:
            norm = PurePosixPath(str(row.get("file") or row.get("relative_path") or "")).as_posix()
            normalized = {**row, "file": norm}
            matches = by_path.setdefault(norm, [])
            if normalized not in matches:
                matches.append(normalized)
    matched: list[dict[str, Any]] = []
    for by_path in rows_by_field_and_path.values():
        matched.extend(by_path.get(rel, ()))
    if not matched:
        for by_path in rows_by_field_and_path.values():
            flat = by_path.get(path.name, ())
            if len(flat) > 1:
                raise ProfilerUsageError(f"{path.name}: ambiguous rank entry in capture metadata")
            matched.extend(flat)

    expected_ids: set[str] | None = None
    digest = None
    for row in matched:
        ids = row.get("physical_device_ids")
        if ids is not None:
            declared_ids = set(map(str, ids))
            if expected_ids is not None and expected_ids != declared_ids:
                raise ProfilerUsageError(f"{path.name}: conflicting physical_device_ids in capture metadata")
            expected_ids = declared_ids
        for key in ("sha256", "source_sha256"):
            value = row.get(key)
            if value is not None:
                if digest is not None and value != digest:
                    raise ProfilerUsageError(f"{path.name}: conflicting sha256 in capture metadata")
                digest = value
    if expected_ids:
        actual_ids = set(observed.get("device_ids", ()))
        if difference := actual_ids - expected_ids:
            raise ProfilerUsageError(f"{path.name}: CSV device IDs {sorted(difference)} disagree with capture metadata")
    if digest is not None and sha256_file(path) != digest:
        raise ProfilerUsageError(f"{path.name}: kernel CSV digest disagrees with capture metadata")


def _subcapture_manifest(path: Path) -> Path | None:
    match = re.fullmatch(r"kernel_details_(.+)\.csv(?:\.gz)?", path.name)
    if match is None:
        return None
    candidate = path.with_name(f"sub_{match[1]}_manifest.json")
    return candidate if candidate.is_file() else None


def _capture_root(path: Path) -> Path:
    """Find nearby capture declarations for a rank directory or direct source."""
    directory = path if path.is_dir() else path.parent
    candidates = (directory, *directory.parents[:4])
    return next((parent for parent in candidates
                 if any((parent / name).is_file() for name in _CAPTURE_DECLARATIONS)
                 or any((parent / name).is_file() for name in ("run_meta.json", "capture.json"))), directory)


def _load_input(source: str | Path | Mapping[str, Any], *, rank: str | int = "auto",
                diagnostic: bool = False, observation_csv: Path | None = None) -> dict[str, Any]:
    if isinstance(source, Mapping):
        if observation_csv is not None:
            raise ProfilerUsageError("observation_csv requires a capture directory")
        return _bundle_from_mapping(dict(source), None, diagnostic=diagnostic)
    try:
        path = Path(source).expanduser().resolve()
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot resolve input: {exc}") from exc
    if path.is_dir():
        root = _capture_root(path)
        return _bundle_from_dir(root, rank=rank, diagnostic=diagnostic,
                                observation_csv=observation_csv, rank_root=path)
    if observation_csv is not None:
        raise ProfilerUsageError("observation_csv requires a capture directory")
    if not path.is_file():
        raise ProfilerUsageError(f"input does not exist: {path}")
    suffix = path.suffix.lower()
    is_trace = suffix == ".json" and path.name.lower().startswith("trace_view")
    if path.name in _CAPTURE_DECLARATIONS:
        return _bundle_from_dir(path.parent, rank=rank, diagnostic=diagnostic)
    if suffix == ".json" and not is_trace:
        return _bundle_from_mapping(_read_json(path), path, diagnostic=diagnostic)
    if is_trace or suffix in {".db", ".sqlite", ".csv", ".gz"}:
        return _bundle_from_dir(_capture_root(path), rank=rank, diagnostic=diagnostic,
                                selected_file=path, manifest_path=_subcapture_manifest(path))
    if suffix in {".env", ".sh", ".txt"}:
        text, bundle = _read_text(path), {**_empty_bundle(path.parent), "source_kind": "metadata_file"}
        if suffix == ".env":
            bundle.update(env=_parse_env(text), text=text)
        else:
            bundle["cmd"] = text
        return bundle
    raise ProfilerUsageError(f"unsupported input file type: {path.suffix or path.name}")

_OVERRIDE_FLAGS = {
    "machine.hardware": "--hardware",
    "model.missing": "--model",
    "model.generic_geometry": "--model-config",
    "workload.batch_size": "--batch",
    "workload.seq_len": "--prompt-len",
    "workload.decode_steps": "--output-len",
    "workload.decode_steps.aggregate_only": "--output-len",
    "workload.prefix_len": "--prefix-len",
    "workload.phase": "--phase",
    "runtime.graph_capture_mode": "--graph-mode",
    "runtime.sequence_parallel": "--sp",
    **{f"runtime.parallel.{axis}": f"--{axis}" for axis in ("tp", "dp", "ep", "pp", "cp", "pcp")},
    **{f"runtime.{key}": f"--{key.replace('_', '-')}" for key in _RUNTIME_FACT_KEYS},
    "runtime.kv_cache_dtype": "--kv-cache-dtype",
}


class _IncompleteExport(ProfilerUsageError):
    def __init__(self, missing_fields: list[str]) -> None:
        self.export_status = "incomplete"
        self.missing_fields = self.gaps = missing_fields
        self.override_flags = {}
        for field in missing_fields:
            request_field = re.sub(r"workload\.requests\[\d+\]\.", "", field)
            flag = _OVERRIDE_FLAGS.get(field) or {
                "prompt_tokens": "--prompt-len",
                "output_tokens": "--output-len",
                "prefix_tokens": "--prefix-len",
            }.get(request_field)
            if flag:
                self.override_flags[field] = flag
        super().__init__("sim_case_incomplete:" + ";".join(missing_fields))

    def as_dict(self) -> dict[str, Any]:
        return {
            "export_status": self.export_status,
            "missing_fields": self.missing_fields,
            "override_flags": self.override_flags,
            "message": str(self),
        }


def export_sim_case(input_path: str | Path | Mapping[str, Any], *, chip: str | None = None, model: str | None = None, tp: int | None = None, dp: int | None = None, ep: int | None = None, pp: int | None = None, cp: int | None = None, pcp: int | None = None, sp: bool | None = None, batch_size: int | None = None, seq_len: int | None = None, prefix_len: int | None = None, decode_steps: int | None = None, phase: str | None = None, quant: str | None = None, graph_mode: str | None = None, hccl_expansion_mode: str | None = None, rank: str | int = "auto", observation_csv: str | Path | None = None, runtime_overrides: Mapping[str, Any] | None = None, model_config: str | Path | Mapping[str, Any] | None = None, output: str | Path | None = None, diagnostic: bool = False) -> dict[str, Any]:
    """Export a simulation Case from declared or measured capture facts."""
    overrides = {"chip": chip, "model": model, "tp": tp, "dp": dp, "ep": ep, "pp": pp, "cp": cp, "pcp": pcp, "sp": sp, "batch_size": batch_size, "seq_len": seq_len, "prefix_len": prefix_len, "decode_steps": decode_steps, "phase": phase, "quant": quant, "graph_mode": graph_mode, "hccl_expansion_mode": hccl_expansion_mode}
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
            applied.append("model_config")
    explicit = bundle.get("explicit_case")
    precomposed = isinstance(explicit, Mapping) and not applied and model_config is None
    if precomposed:
        case = json.loads(json.dumps(explicit))
    else:
        candidate = bundle.get("explicit_case_candidate")
        candidate_gaps = _case_request_gaps(candidate) if isinstance(candidate, Mapping) else []
        if candidate_gaps:
            raise _IncompleteExport(candidate_gaps)
        facts = _extract_facts(bundle, overrides, diagnostic=diagnostic, runtime_overrides=runtime_values)
        gaps = _production_gaps(facts)
        # Scalar workloads and existing Cases can declare multi-DP without captured routing.
        if (
            facts["profile_step"] is not None or facts["parallel"].get("dp") == 1
            or (explicit is None and facts["workload"]["_requests"])
        ):
            if facts["profile_step"] is None or {"phase", "batch_size", "seq_len", "prefix_len", "decode_steps"} & set(applied):
                facts["profile_step"] = _declared_profile_step(facts)
            step_gaps = _profile_step_gaps(facts)
            if not gaps or step_gaps != ["runtime.profiler_provenance.profile_step"]:
                gaps.extend(step_gaps)
        if gaps:
            raise _IncompleteExport(list(dict.fromkeys(gaps)))
        observed = _extract_observed(bundle, facts, diagnostic=diagnostic)
        case = _build_case(facts, observed, applied)
        _apply_runtime_admission(
            case["runtime"], production_prediction=not diagnostic, diagnostic_mode=diagnostic,
        )
    if precomposed and diagnostic:
        _apply_runtime_admission(
            case["runtime"], production_prediction=False, diagnostic_mode=True,
        )
    _validate_case(case, precomposed=precomposed, diagnostic=diagnostic)
    _attach_rank_selection(case, bundle)
    if output is not None:
        from ..sources.assets import guard_packaged_resource_write

        atomic_write_text(guard_packaged_resource_write(output), _case_json(case))
    return case


def _trim_provenance_section(
    section: Mapping[str, JsonValue], *, drop_dvfs_samples: bool, drop_config_and_ops: bool,
) -> JsonObject:
    out = dict(section)
    if observed := _mapping(out.get("observed_profile")):
        trimmed = {
            key: value for key, value in observed.items()
            if key not in {"advisor_findings", "anomaly_summary", "pmu_summary", "summary_steps"}
        }
        if drop_dvfs_samples:
            dvfs = _mapping(trimmed.get("dvfs"))
            if "samples" in dvfs:
                dvfs.pop("samples")
                trimmed["dvfs"] = dvfs
        if drop_config_and_ops:
            trimmed.pop("top_operators", None)
        out["observed_profile"] = trimmed
    if drop_config_and_ops:
        out.pop("capture_model_config", None)
    return out


def _case_json(case: Mapping[str, JsonValue]) -> str:
    base_case = {key: case[key] for key in ("machine", "model", "runtime", "slo", "workload")}
    raw_runtime = _mapping(base_case["runtime"])
    for drop_dvfs_samples, drop_config_and_ops in ((False, False), (True, False), (True, True)):
        runtime = dict(raw_runtime)
        if isinstance(raw_runtime.get("profiler_provenance"), Mapping):
            runtime["profiler_provenance"] = _trim_provenance_section(
                raw_runtime["profiler_provenance"],
                drop_dvfs_samples=drop_dvfs_samples,
                drop_config_and_ops=drop_config_and_ops,
            )
        # JSON wire input for Software.from_mapping: trim exported wire metadata payload.
        if isinstance(raw_runtime.get("metadata"), Mapping):
            runtime["metadata"] = _trim_provenance_section(
                raw_runtime["metadata"],
                drop_dvfs_samples=drop_dvfs_samples,
                drop_config_and_ops=drop_config_and_ops,
            )
        candidate = {**base_case, "runtime": runtime}
        payload = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
        if len(payload.encode("utf-8")) < SIM_CASE.max_bytes:
            return payload
    raise ProfilerUsageError(f"Sim Case must be smaller than {SIM_CASE.max_bytes} bytes")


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
        case = export_sim_case(source, chip=args.chip, model=args.model, tp=args.tp, dp=args.dp, ep=args.ep, pp=args.pp, cp=args.cp, pcp=args.pcp, sp=args.sp, batch_size=args.batch_size, seq_len=args.seq_len, prefix_len=args.prefix_len, decode_steps=args.decode_steps, phase=args.phase, quant=args.quant, graph_mode=args.graph_mode, hccl_expansion_mode=args.hccl_expansion_mode, rank=args.rank, observation_csv=args.observation_csv, runtime_overrides=runtime_overrides, model_config=args.model_config, output=args.output, diagnostic=args.diagnostic)
        if not args.output:
            sys.stdout.write(_case_json(case))
            return 0
    except _IncompleteExport as exc:
        print(json.dumps(exc.as_dict(), sort_keys=True), file=sys.stderr)
        return 2
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie-profiler export-sim-case: {remote_guide_hint(exc)}", file=sys.stderr)
        return 2
    runtime = _mapping(case.get("runtime"))
    admission = _mapping(runtime.get("admission"))
    prov = _mapping(runtime.get("profiler_provenance"))
    if not prov:
        # JSON wire input for Software.from_mapping: read provenance from wire metadata if top-level is absent.
        prov = _mapping(_mapping(runtime.get("metadata")).get("profiler_provenance"))
    production_flag = not args.diagnostic
    if "production_prediction" in admission:
        production_flag = bool(admission["production_prediction"])
    summary = {"output": args.output, "schema_version": BRIDGE_SCHEMA,
               "source_kind": prov.get("source_kind"), "cell_tag": prov.get("cell_tag"),
               "hardware": prov.get("extracted_hardware"), "model": prov.get("extracted_model"),
               "production_prediction": production_flag}
    mode = admission.get("stage_e_admission_mode")
    summary["stage_e_admission_mode"] = mode
    if production_flag and mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value:
        summary["predict_step_args"] = ["--admission-mode", mode]
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
