# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Link declared inventory dispositions and source records.

[Role] Resolve source edges and report record linkage for acceptance rows.
[Invariants] Treat ambiguous links as unresolved and preserve source identities.
[Timeouts & Locks] Bounded source reads and linkage processing. No waits or locks.
[Side-Effect Policy] Reads declared inputs and returns linkage evidence.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TypeAlias, TypedDict, TypeGuard

from mindie_agent.sim.schema.json_wire import JsonNull, parse_json, plain_json_value

from .inventory import (
    _csv_records,
    _int_field,
    _read_object,
    _Report,
    _ReportInput,
    _ReportMapping,
    _ReportValue,
    _SourceIdentity,
)

_PathInput: TypeAlias = str | Path
_SourceId: TypeAlias = str | int | float | JsonNull | None
_DeclaredEdges: TypeAlias = dict[str, list[_Report]]
_Sources: TypeAlias = dict[str, _SourceIdentity | None]


class _Edge(TypedDict):
    source_id: str
    event_source_id: _ReportValue
    capture_id: str
    event_source: _ReportValue
    raw_path: _ReportValue
    status: _ReportValue
    exists: _ReportValue


class _Disposition(TypedDict):
    audit_id: str
    hardware_tier: str | None
    suite: str | None
    phase: str | None
    record_grain: str | None
    primary_raw_source: str | None
    primary_source_id: str | None
    source_ids: list[_ReportValue]
    event_source_ids: list[_ReportValue]
    capture_ids: list[_ReportValue]
    source_edges: list[_Edge]
    edges_by_source: dict[str, set[str]]
    edge_conflict: str | None
    derived: bool
    derived_key: str | None
    source_set_group_id: str | None
    source_set_group_size: int
    source_set_role: str | None
    native_case_id: str | None


def _is_list(value: _ReportValue) -> TypeGuard[list[_ReportValue]]:
    return isinstance(value, list)


def _json_list(value: _ReportValue, name: str) -> list[_ReportValue]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        parsed = plain_json_value(parse_json(value)) if isinstance(value, (str, bytes)) else None
    except ValueError as exc:
        raise ValueError(f"{name}_must_be_json_list") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{name}_must_be_json_list")
    return list(parsed)


def _path_key(value: _ReportValue) -> str:
    return os.path.realpath(str(value)) if value else ""


def _edge_list(row: Mapping[str, _ReportValue], name: str) -> list[_Edge]:
    values = _json_list(row.get("source_statuses"), name)
    edges: list[_Edge] = []
    seen: set[tuple[str, str, str]] = set()
    for value in values:
        if not isinstance(value, Mapping):
            raise ValueError(f"{name}_requires_edge_objects")
        source_id = value.get("source_id")
        capture_id = value.get("capture_id")
        event_source = value.get("event_source")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError(f"{name}_edge_requires_source_id")
        if not isinstance(capture_id, str) or not capture_id:
            raise ValueError(f"{name}_edge_requires_capture_id")
        key = (source_id, capture_id, _path_key(event_source or value.get("raw_path")))
        if key in seen:
            continue
        seen.add(key)
        edges.append({
            "source_id": source_id,
            "event_source_id": value.get("event_source_id"),
            "capture_id": capture_id,
            "event_source": event_source,
            "raw_path": value.get("raw_path"),
            "status": value.get("status"),
            "exists": value.get("exists"),
        })
    if not edges:
        raise ValueError(f"{name}_requires_source_status_edges")
    return edges


def _parse_declared_source_edges(value: _ReportValue) -> dict[tuple[str, str], list[_Report]]:
    if value is None:
        return {}
    rows: list[tuple[str | None, _ReportValue, _ReportValue]]
    if isinstance(value, Mapping):
        value = value.get("source_edges", value)
    if isinstance(value, Mapping):
        rows = [("any", item_id, edge)
                for item_id, edges in value.items()
                for edge in (edges if _is_list(edges) else [edges])]
    elif isinstance(value, (list, tuple)):
        rows = [(None, None, row) for row in value]
    else:
        raise ValueError("source_edges_requires_object_or_list")
    by_ref: dict[tuple[str, str], list[_Report]] = {}
    for ref_kind, ref_id, row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("source_edge_requires_object")
        if ref_kind is None:
            if row.get("item_id"):
                ref_kind, ref_id = "item", row["item_id"]
            elif row.get("sample_id") or row.get("observation_id"):
                ref_kind = "observation"
                ref_id = row.get("sample_id") or row.get("observation_id")
            elif row.get("window_id"):
                ref_kind, ref_id = "window", row["window_id"]
            else:
                ref_id = None
        if ref_kind is None or not isinstance(ref_id, str) or not ref_id:
            raise ValueError("source_edge_requires_item_id")
        source_id = row.get("source_id")
        source_path = row.get("source_path")
        capture_id = row.get("capture_id")
        if not source_id and not source_path:
            raise ValueError("source_edge_requires_source_id_or_path")
        by_ref.setdefault((ref_kind, ref_id), []).append({
            "source_id": source_id,
            "source_path": _path_key(source_path) if source_path else None,
            "capture_id": capture_id,
        })
    return by_ref


def _declared_source_edges(value: _ReportValue) -> _DeclaredEdges:
    by_item: _DeclaredEdges = {}
    for (_ref_kind, ref_id), edges in _parse_declared_source_edges(value).items():
        by_item.setdefault(ref_id, []).extend(edges)
    return by_item


def _read_disposition_records(
    dispositions: _PathInput,
) -> tuple[dict[str, _Disposition], _SourceIdentity]:
    disposition_rows, disposition_source = _csv_records(
        dispositions, "record_dispositions",
        {"audit_id", "hardware_tier", "suite", "phase", "primary_raw_source",
         "primary_source_id", "source_ids", "event_source_ids",
         "evidence_capture_ids", "source_statuses", "derived", "derived_key",
         "source_set_group_id",
         "source_set_group_size", "source_set_role", "native_case_id"})
    records: dict[str, _Disposition] = {}
    for row in disposition_rows:
        audit_id = row.get("audit_id")
        if not audit_id or audit_id in records:
            raise ValueError("record_linkage_duplicate_or_missing_audit_id")
        edges = _edge_list(row, f"record_statuses[{audit_id}]")
        capture_ids = _json_list(row.get("evidence_capture_ids"),
                                 "record_capture_ids")
        edge_captures = {edge["capture_id"] for edge in edges}
        declared_captures = {str(value) for value in capture_ids}
        conflict = None
        if declared_captures != edge_captures:
            conflict = "evidence_capture_ids_mismatch"
        by_source: dict[str, set[str]] = {}
        for edge in edges:
            by_source.setdefault(edge["source_id"], set()).add(edge["capture_id"])
        if any(len(values) > 1 for values in by_source.values()):
            conflict = conflict or "same_source_conflicting_capture"
        records[audit_id] = {
            "audit_id": audit_id,
            "hardware_tier": row.get("hardware_tier"),
            "suite": row.get("suite"),
            "phase": row.get("phase"),
            "record_grain": row.get("record_grain"),
            "primary_raw_source": row.get("primary_raw_source"),
            "primary_source_id": row.get("primary_source_id") or None,
            "source_ids": _json_list(row.get("source_ids"), "record_source_ids"),
            "event_source_ids": _json_list(
                row.get("event_source_ids"), "record_event_source_ids"),
            "capture_ids": capture_ids,
            "source_edges": edges,
            "edges_by_source": by_source,
            "edge_conflict": conflict,
            "derived": str(row.get("derived", "")).strip().lower() in {
                "true", "1", "yes"},
            "derived_key": row.get("derived_key") or None,
            "source_set_group_id": row.get("source_set_group_id") or None,
            "source_set_group_size": int(row.get("source_set_group_size") or 1),
            "source_set_role": row.get("source_set_role") or None,
            "native_case_id": row.get("native_case_id") or None,
        }

    return records, disposition_source


def _index_source_paths(
    records: Mapping[str, _Disposition], record_sources: _PathInput | None,
    source_registry: _PathInput | None, sources: _Sources,
) -> dict[str, set[str | None]]:
    path_to_sources: dict[str, set[str | None]] = {}
    for record in records.values():
        for edge in record["source_edges"]:
            source_id = edge["source_id"]
            for value in (edge["event_source"], edge["raw_path"]):
                path = _path_key(value)
                if path:
                    path_to_sources.setdefault(path, set()).add(source_id)
        primary_path = _path_key(record.get("primary_raw_source"))
        if primary_path:
            primary_source_id = record.get("primary_source_id")
            if primary_source_id and primary_source_id in record["edges_by_source"]:
                path_to_sources.setdefault(primary_path, set()).add(primary_source_id)
            elif not primary_source_id:
                matches = {edge["source_id"] for edge in record["source_edges"]
                           if _path_key(edge["event_source"]) == primary_path
                           or _path_key(edge["raw_path"]) == primary_path}
                if len(matches) == 1:
                    only = next(iter(matches))
                    path_to_sources.setdefault(primary_path, set()).add(only)

    if record_sources is not None:
        rows, source = _csv_records(
            record_sources, "record_sources",
            {"audit_id", "source_id", "raw_path", "canonical_path",
             "event_source"})
        sources["record_sources"] = source
        for row in rows:
            audit_id = row["audit_id"]
            if audit_id not in records:
                continue
            for key in (row.get("canonical_path"), row.get("event_source"),
                        row.get("raw_path")):
                path = _path_key(key)
                if path:
                    alias_source_id = row.get("source_id")
                    if alias_source_id:
                        path_to_sources.setdefault(path, set()).add(alias_source_id)
    if source_registry is not None:
        rows, source = _csv_records(
            source_registry, "source_registry",
            {"source_id", "canonical_path", "event_sources", "record_ids"})
        sources["source_registry"] = source
        for row in rows:
            registry_source_id = row["source_id"]
            paths = {_path_key(row.get("canonical_path"))}
            paths.update(_path_key(value) for value in _json_list(
                row.get("event_sources"), "source_event_sources"))
            for path in paths:
                if path:
                    path_to_sources.setdefault(path, set()).add(registry_source_id)

    return path_to_sources


def _index_captures(
    captures_index: _PathInput | None, captures_manifest: _ReportInput | None, sources: _Sources,
) -> tuple[dict[str | None, _Report], dict[str, str | None], _Report | None]:
    capture_by_id: dict[str | None, _Report] = {}
    capture_by_path: dict[str, str | None] = {}
    if captures_index is not None:
        rows, source = _csv_records(
            captures_index, "captures_index",
            {"capture_id", "event_source", "tiers", "record_count"})
        sources["captures_index"] = source
        for row in rows:
            capture_id = row["capture_id"]
            if capture_id in capture_by_id:
                raise ValueError("record_linkage_duplicate_capture_id")
            capture_by_id[capture_id] = {
                "capture_id": capture_id,
                "event_source": row.get("event_source"),
                "tiers": _json_list(row.get("tiers"), "capture_tiers"),
                "record_count": int(row.get("record_count") or 0),
            }
            path = _path_key(row.get("event_source"))
            if path:
                capture_by_path[path] = capture_id
    manifest: _Report | None = None
    if captures_manifest is not None:
        manifest_doc, manifest_source = _read_object(
            captures_manifest, "captures_manifest")
        manifest_count = _int_field(manifest_doc, "capture_count", required=True)
        if capture_by_id and len(capture_by_id) != manifest_count:
            raise ValueError("record_linkage_capture_index_manifest_mismatch")
        manifest = {"capture_count": manifest_count, "source": manifest_source}
        sources["captures_manifest"] = manifest_source

    return capture_by_id, capture_by_path, manifest


def _sorted_source_ids(values: set[str | None]) -> list[str | None]:
    if None in values:
        if len(values) == 1:
            return [None]
        first = next(iter(values))
        left, right = ("str", "NoneType") if first is None else ("NoneType", "str")
        raise TypeError(f"'<' not supported between instances of '{left}' and '{right}'")
    return [source_id for source_id in sorted(value for value in values if value is not None)]


def _scalar_source_id(value: _ReportValue) -> _SourceId:
    if isinstance(value, str):
        return value
    if isinstance(value, (Sequence, Mapping)):
        raise TypeError(f"unhashable type: '{type(value).__name__}'")
    return value


def _resolve_source_reference(
    reference: Mapping[str, _ReportValue], path_to_sources: Mapping[str, set[str | None]],
    capture_by_path: Mapping[str, str | None], source_captures: Mapping[str, set[str]],
) -> tuple[Sequence[_SourceId], str | None]:
    source_id = reference.get("source_id")
    source_path = reference.get("source_path")
    capture_id = reference.get("capture_id")
    candidates: set[str | None] = set()
    if source_id:
        if not isinstance(source_id, str):
            return [_scalar_source_id(source_id)], "declared_capture_conflicts_with_source" if capture_id else None
        candidates.add(source_id)
    elif isinstance(source_path, str) and source_path:
        candidates.update(path_to_sources.get(source_path, ()))
        if not candidates and source_path in capture_by_path:
            capture = capture_by_path[source_path]
            candidates.update(
                sid for sid, captures in source_captures.items()
                if capture in captures)
    else:
        return [], "source_edge_unresolved"
    if capture_id:
        filtered: set[str | None] = {sid for sid in candidates
                    if sid is not None and capture_id in source_captures.get(sid, set())}
        if not filtered:
            return _sorted_source_ids(candidates), "declared_capture_conflicts_with_source"
        candidates = filtered
    if not candidates:
        return [], "source_not_in_ledger"
    if len(candidates) > 1:
        capture_sets = {
            tuple(sorted(source_captures.get(sid, ()))) if sid is not None else ()
            for sid in candidates}
        if len(capture_sets) != 1:
            return _sorted_source_ids(candidates), "ambiguous_source_alias"
    return _sorted_source_ids(candidates), None


def _rows(value: _ReportValue) -> Iterator[_ReportMapping]:
    if not isinstance(value, (Sequence, Mapping)):
        raise TypeError(f"'{type(value).__name__}' object is not iterable")
    for row in value:
        if not isinstance(row, Mapping):
            raise AttributeError(f"'{type(row).__name__}' object has no attribute 'get'")
        yield row


def _mapping(value: _ReportValue) -> _ReportMapping:
    if not isinstance(value, Mapping):
        raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")
    return value


def _values(value: _ReportValue) -> Sequence[_ReportValue]:
    if not value:
        return ()
    if not isinstance(value, (Sequence, Mapping)):
        raise TypeError(f"'{type(value).__name__}' object is not iterable")
    return tuple(value) if isinstance(value, Mapping) else value


def _count(value: _ReportValue) -> int:
    if not value:
        return 0
    if isinstance(value, (str, int, float)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _resolve_declared_edges(
    acceptance: Mapping[str, _ReportValue], source_edges: _ReportValue,
) -> _DeclaredEdges:
    raw_declared = _parse_declared_source_edges(source_edges)
    items = list(_rows(acceptance.get("items", ())))
    item_ids = {item_id for item in items if isinstance(item_id := item.get("item_id"), str) and item_id}
    observation_to_items: dict[str, set[str]] = {}
    window_to_items: dict[str, set[str]] = {}
    for item in items:
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            continue
        for observation_id in _values(item.get("observation_ids")):
            if isinstance(observation_id, str):
                observation_to_items.setdefault(observation_id, set()).add(item_id)
        for window_id in _values(item.get("observation_window_ids")):
            if isinstance(window_id, str):
                window_to_items.setdefault(window_id, set()).add(item_id)
        for sample in _rows(item.get("samples", ())):
            observation_ref = sample.get("observation_id")
            if isinstance(observation_ref, str) and observation_ref:
                observation_to_items.setdefault(observation_ref, set()).add(item_id)
            window_ref = sample.get("window_id")
            if isinstance(window_ref, str) and window_ref:
                window_to_items.setdefault(window_ref, set()).add(item_id)
    declared_edges: _DeclaredEdges = {}
    for (ref_kind, key), edges in raw_declared.items():
        targets: tuple[str, ...]
        if ref_kind == "item":
            targets = (key,) if key in item_ids else ()
        elif ref_kind == "observation":
            targets = tuple(sorted(observation_to_items.get(key) or ()))
        elif ref_kind == "window":
            targets = tuple(sorted(window_to_items.get(key) or ()))
        elif key in item_ids:
            targets = (key,)
        else:
            targets = tuple(sorted(
                observation_to_items.get(key) or window_to_items.get(key) or ()
            ))
        if not targets:
            raise ValueError(f"source_edge_unknown_item_reference:{key}")
        for target in targets:
            declared_edges.setdefault(target, []).extend(edges)

    return declared_edges


def _item_actual_edges(
    item: _ReportMapping, acceptance: Mapping[str, _ReportValue],
    declared_edges: Mapping[str, list[_Report]], path_to_sources: Mapping[str, set[str | None]],
    capture_by_path: Mapping[str, str | None], source_captures: Mapping[str, set[str]],
) -> tuple[list[tuple[_SourceId, _ReportValue]], list[str], bool]:
    item_id = item.get("item_id")
    declared = declared_edges.get(item_id) if isinstance(item_id, str) else None
    references: list[_Report]
    if declared:
        references = list(declared)
    else:
        identity = _mapping(acceptance.get("source_identity") or {})
        source_path = _path_key(identity.get("path"))
        if not source_path:
            return [], ["no_source_identity"], False
        references = [{"source_path": source_path}]
    raw: list[tuple[_SourceId, _ReportValue]] = []
    errors: list[str] = []
    ambiguous = False
    for reference in references:
        source_ids, error = _resolve_source_reference(
            reference, path_to_sources, capture_by_path, source_captures)
        if error == "ambiguous_source_alias":
            ambiguous = True
            errors.append(error)
        elif error:
            errors.append(error)
        for source_id in source_ids:
            raw.append((source_id, reference.get("capture_id")))
    return raw, errors, ambiguous


def _link_items(
    acceptance: Mapping[str, _ReportValue], records: Mapping[str, _Disposition],
    declared_edges: Mapping[str, list[_Report]], path_to_sources: Mapping[str, set[str | None]],
    capture_by_path: Mapping[str, str | None], source_records: Mapping[str, set[str]],
    source_captures: Mapping[str, set[str]],
) -> tuple[list[_Report], set[str], set[str], set[str], set[str], set[str], set[str]]:
    items: list[_Report] = []
    matched_audits: set[str] = set()
    matched_captures: set[str] = set()
    matched_source_sets: set[str] = set()
    duplicate_records: set[str] = set()
    derived_records: set[str] = set()
    native_cases: set[str] = set()
    for item in _rows(acceptance.get("items", ())):
        source_path = _path_key(
            _mapping(acceptance.get("source_identity") or {}).get("path"))
        sample_ids = list(_values(item.get("observation_ids")))
        window_ids = list(_values(item.get("observation_window_ids")))
        for sample in _rows(item.get("samples", ())):
            if sample.get("window_id") and sample["window_id"] not in window_ids:
                window_ids.append(sample["window_id"])
        if not sample_ids:
            sample_ids = [sample.get("observation_id")
                          for sample in _rows(item.get("samples", ()))
                          if sample.get("observation_id")]
        row: _Report = {
            "item_id": item.get("item_id"),
            "request_id": item.get("request_id"),
            "prediction_id": item.get("prediction_id"),
            "source_path": source_path or None,
            "source_capture_id": None,
            "observation_ids": sample_ids,
            "observation_window_ids": window_ids,
            "observation_samples": len(sample_ids),
            "selected_source_edges": [],
            "candidate_audit_ids": [],
            "candidate_capture_ids": [],
            "candidate_source_set_ids": [],
            "matched_audit_ids": [],
            "matched_record_count": 0,
            "independent_capture_count": 0,
            "independent_source_set_count": 0,
            "duplicate_reference_audit_ids": [],
            "derived_audit_ids": [],
            "native_case_ids": [],
            "status": "unmatched",
            "reason": None,
        }
        actual, reasons, ambiguous = _item_actual_edges(
            item, acceptance, declared_edges, path_to_sources, capture_by_path, source_captures)
        if ambiguous:
            row.update(status="ambiguous",
                       reason=",".join(sorted(set(reasons))) or "ambiguous_source_alias",
                       source_candidates=[value[0] for value in actual])
            items.append(row)
            continue
        if not actual:
            row["reason"] = reasons[0] if reasons else "no_source_identity"
            if "declared_capture_conflicts_with_source" in reasons:
                row["status"] = "conflict"
            items.append(row)
            continue
        selected_audits: set[str] = set()
        selected_captures: set[str] = set()
        selected_conflicts = list(reasons)
        selected_edges: list[_Report] = []
        for source_id, expected_capture in actual:
            if not isinstance(source_id, str):
                selected_conflicts.append("source_edge_has_no_capture")
                continue
            captures = source_captures.get(source_id, set())
            if not captures:
                selected_conflicts.append("source_edge_has_no_capture")
                continue
            if len(captures) > 1:
                selected_conflicts.append("same_source_multiple_captures")
            capture = sorted(captures)[0]
            if expected_capture and expected_capture not in captures:
                selected_conflicts.append("declared_capture_conflicts_with_source")
            for audit_id in source_records.get(source_id, ()):
                record = records[audit_id]
                if record["edge_conflict"]:
                    selected_conflicts.append(
                        f"record_capture_declaration_conflict:{audit_id}")
                    continue
                if capture not in record["edges_by_source"].get(source_id, set()):
                    selected_conflicts.append(
                        f"record_missing_actual_source_edge:{audit_id}")
                    continue
                selected_audits.add(audit_id)
                selected_captures.add(capture)
            selected_edges.append({"source_id": source_id, "capture_id": capture})
        if not selected_edges and not selected_audits:
            row["reason"] = (selected_conflicts[0] if selected_conflicts
                             else "source_not_in_ledger")
            items.append(row)
            continue
        selected = [records[audit_id] for audit_id in sorted(selected_audits)]
        source_sets = sorted({group for record in selected if (group := record["source_set_group_id"])})
        phases = sorted({phase for record in selected if (phase := record["phase"])})
        identity_phase = _mapping(item.get("identity", {})).get("phase")
        if identity_phase and phases and identity_phase not in phases:
            selected_conflicts.append("phase_conflict")
        candidate_audits = [record["audit_id"] for record in selected]
        row.update({
            "selected_source_edges": selected_edges,
            "candidate_audit_ids": candidate_audits,
            "candidate_capture_ids": sorted(selected_captures),
            "candidate_source_set_ids": source_sets,
            "phase_values": phases,
        })
        if selected_conflicts:
            row.update(status="conflict",
                       reason=",".join(sorted(set(selected_conflicts))))
        else:
            duplicate_ids = [
                record["audit_id"] for record in selected
                if record["source_set_role"] and record["source_set_role"] != "first_reference"
            ]
            derived_ids = [record["audit_id"] for record in selected if record["derived"]]
            case_ids = sorted({case for record in selected if (case := record["native_case_id"])})
            row.update({
                "status": "matched",
                "matched_audit_ids": candidate_audits,
                "matched_record_count": len(selected),
                "independent_capture_count": len(selected_captures),
                "independent_source_set_count": len(source_sets),
                "duplicate_reference_audit_ids": duplicate_ids,
                "derived_audit_ids": derived_ids,
                "native_case_ids": case_ids,
            })
            matched_audits.update(candidate_audits)
            matched_captures.update(selected_captures)
            matched_source_sets.update(source_sets)
            duplicate_records.update(duplicate_ids)
            derived_records.update(derived_ids)
            native_cases.update(case_ids)
        items.append(row)

    return (items, matched_audits, matched_captures, matched_source_sets,
            duplicate_records, derived_records, native_cases)


def record_linkage(
    acceptance: Mapping[str, _ReportValue], *, dispositions: _PathInput,
    record_sources: _PathInput | None = None, source_registry: _PathInput | None = None,
    captures_index: _PathInput | None = None, captures_manifest: _ReportInput | None = None,
    source_edges: _ReportValue = None,
) -> _Report:
    """Link T16 sample/window/request facts to actual T03 source edges.

    A record may declare several sources and a source may be shared by direct
    and derived records.  Only the source edge actually selected by the
    comparison participates in capture/audit accounting; the complete source
    set stays for inventory traceability.  This is identity linkage, not
    per-call certification.
    """
    if not isinstance(acceptance, Mapping):
        raise ValueError("record_linkage_requires_acceptance")
    records, disposition_source = _read_disposition_records(dispositions)
    sources: _Sources = {"record_dispositions": disposition_source}
    path_to_sources = _index_source_paths(records, record_sources, source_registry, sources)
    capture_by_id, capture_by_path, manifest = _index_captures(
        captures_index, captures_manifest, sources)

    source_records: dict[str, set[str]] = {}
    source_captures: dict[str, set[str]] = {}
    for audit_id, record in records.items():
        for edge in record["source_edges"]:
            source_records.setdefault(edge["source_id"], set()).add(audit_id)
            source_captures.setdefault(edge["source_id"], set()).add(
                edge["capture_id"])

    declared_edges = _resolve_declared_edges(acceptance, source_edges)
    (items, matched_audits, matched_captures, matched_source_sets,
     duplicate_records, derived_records, native_cases) = _link_items(
        acceptance, records, declared_edges, path_to_sources, capture_by_path,
        source_records, source_captures)

    counts = _mapping(acceptance.get("counts") or {})
    paired = _count(counts.get("paired_items"))
    within = _count(counts.get("within"))
    outside = _count(counts.get("outside"))
    duration_denominator = _count(counts.get("duration_denominator_items", within + outside))
    work_only = _count(counts.get("work_only"))
    matched_items = sum(row["status"] == "matched" for row in items)
    unmatched_items = sum(row["status"] == "unmatched" for row in items)
    conflict_items = sum(row["status"] == "conflict" for row in items)
    ambiguous_items = sum(row["status"] == "ambiguous" for row in items)
    status = ("all_paired_items_linked"
              if items and matched_items == len(items) == paired
              else "empty" if not items else "partial")
    return {
        "schema": "mindie-sim.record-linkage/1",
        "status": status,
        "ledger": {
            "records": len(records),
            "a5_records": sum(1 for record in records.values()
                              if record["hardware_tier"] == "A5"),
            "captures_manifest": manifest,
            "captures_index": len(capture_by_id) if capture_by_id else None,
        },
        "comparison": {
            "paired_items": paired,
            "duration_denominator_items": duration_denominator,
            "work_only_items": work_only,
            "matched_items": matched_items,
            "unmatched_items": unmatched_items,
            "conflict_items": conflict_items,
            "ambiguous_items": ambiguous_items,
            "observation_samples": sum(_count(row["observation_samples"]) for row in items),
            "matched_observation_samples": sum(
                _count(row["observation_samples"]) for row in items
                if row["status"] == "matched"),
        },
        "independent_evidence": {
            "precision_denominator_paired_items": duration_denominator,
            "duration_denominator_items": duration_denominator,
            "paired_items_retained": paired,
            "work_only_items_retained": work_only,
            "record_match_changes_precision_denominator": False,
            "matched_audit_records": len(matched_audits),
            "independent_capture_count": len(matched_captures),
            "independent_source_set_count": len(matched_source_sets),
            "duplicate_reference_records": len(duplicate_records),
            "derived_records": len(derived_records),
            "native_case_ids": sorted(native_cases),
            "statement": (
                "Ledger record matching follows the actual source/capture edge "
                "selected by the comparison. It is identity/coverage linkage, not "
                "per-call certification. Complete source sets and shared sources "
                "are inventory facts; duplicate source-set references and derived "
                "rows do not increase the paired-item precision denominator. The "
                "precision denominator is the real duration denominator "
                "(within+outside); work-only ABI pairs remain associated but add "
                "no duration score."),
        },
        "items": items,
        "unmatched_item_ids": [row["item_id"] for row in items
                               if row["status"] == "unmatched"],
        "conflict_item_ids": [row["item_id"] for row in items
                              if row["status"] == "conflict"],
        "ambiguous_item_ids": [row["item_id"] for row in items
                               if row["status"] == "ambiguous"],
        "sources": sources,
    }
