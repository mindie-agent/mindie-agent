# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded debug-trace buffer decoder, inspector, and source guard for ``--debug-trace``.

[Role]
  Provide a pure-stdlib bounded buffer codec & inspector for ``BuildPurpose.DEBUG_TRACE``
  kernel diagnostic dumps (24-byte ``MDBG`` binary ring, JSON, or ``[MDBG]`` text markers),
  plus a static source audit confirming production bounds checks do not depend on
  ``MINDIE_DEBUG_TRACE`` or ``assert``.

[Invariants]
  * Pure Python control plane: zero ``torch``/``torch_npu`` imports, bounded reads only.
  * Strictly enforces ``buffer_budget_bytes`` and ``sample_limit``; overflow or missing
    emitted markers fail closed (``Verdict.FAIL``) instead of silently passing.
  * ``BuildPurpose.DEBUG_TRACE`` artifacts are NEVER release-eligible and NEVER enter
    serving promotion selectors.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.kernel import Verdict, require_sha256
from mindie_agent.core.io import safe_read_bounded

__all__ = (
    "DEBUG_TRACE_FLAG_ARTIFACT_SHA256",
    "DEBUG_TRACE_HEADER_BYTES",
    "DEBUG_TRACE_HEADER_STRUCT",
    "DEBUG_TRACE_MAGIC",
    "DEBUG_TRACE_RECORD_BYTES",
    "DEBUG_TRACE_RECORD_STRUCT",
    "DEBUG_TRACE_SCHEMA",
    "DEBUG_TRACE_SHA256_TRAILER_BYTES",
    "DEBUG_TRACE_VERSION",
    "DEFAULT_DEBUG_TRACE_BUDGET_BYTES",
    "DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT",
    "DebugTraceRecord",
    "DebugTraceRecordKind",
    "DebugTraceReport",
    "DebugTraceSourceAudit",
    "audit_debug_trace_source",
    "encode_debug_trace_binary",
    "inspect_debug_trace_artifact",
    "parse_debug_trace_binary",
    "parse_debug_trace_json",
    "parse_debug_trace_text",
)

DEBUG_TRACE_SCHEMA = "mindie-debug-trace/1"
DEBUG_TRACE_MAGIC = b"MDBG"
DEBUG_TRACE_VERSION = 1
DEBUG_TRACE_FLAG_ARTIFACT_SHA256 = 0x0002
DEBUG_TRACE_SHA256_TRAILER_BYTES = 32
DEFAULT_DEBUG_TRACE_BUDGET_BYTES = 1 * 1024 * 1024
DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT = 4096

# 32-byte header: magic[4], version, record_size, capacity, written, dropped, flags, budget_bytes
DEBUG_TRACE_HEADER_STRUCT = struct.Struct("<4sIIIIIIQ")
DEBUG_TRACE_HEADER_BYTES = DEBUG_TRACE_HEADER_STRUCT.size

# 24-byte record: tick(u64), block_id(u32), marker_id(u32), kind(u16), core_type(u16), value_bits(u32)
DEBUG_TRACE_RECORD_STRUCT = struct.Struct("<QIIHHI")
DEBUG_TRACE_RECORD_BYTES = DEBUG_TRACE_RECORD_STRUCT.size

DebugTraceRecordKind = Literal["marker", "scalar_i32", "scalar_f32", "bounds_event"]

_KIND_TO_ID: Mapping[DebugTraceRecordKind, int] = {
    "marker": 0,
    "scalar_i32": 1,
    "scalar_f32": 2,
    "bounds_event": 3,
}
_ID_TO_KIND: Mapping[int, DebugTraceRecordKind] = {v: k for k, v in _KIND_TO_ID.items()}

_CORE_TO_ID: Mapping[str, int] = {"unknown": 0, "AIC": 1, "AIV": 2, "MIX": 3}
_ID_TO_CORE: Mapping[int, str] = {v: k for k, v in _CORE_TO_ID.items()}

_TEXT_MARKER_RE = re.compile(
    r"^\[MDBG\]\s+"
    r"(?:tick=(?P<tick>\d+)\s+)?"
    r"block=(?P<block>\d+)\s+"
    r"(?:core=(?P<core>AIC|AIV|MIX|unknown)\s+)?"
    r"marker=(?P<marker>\d+)"
    r"(?:\s+kind=(?P<kind>marker|scalar_i32|scalar_f32|bounds_event))?"
    r"(?:\s+val=(?P<val>0x[0-9a-fA-F]+|-?\d+(?:\.\d+)?))?"
    r"(?:\s+label=(?P<label>\S+))?\s*$"
)
_TEXT_META_RE = re.compile(
    r"^\[MDBG_META\]\s+(?P<kvs>.+)$"
)
_KV_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
_IFDEF_DEBUG_RE = re.compile(
    r"^\s*#\s*(?:ifdef\s+(?:MINDIE_DEBUG_TRACE|MINDIE_DEBUG_DUMP)|"
    r"if\s+.*(?:MINDIE_DEBUG_TRACE|MINDIE_DEBUG_DUMP))"
)
_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
_ELSE_RE = re.compile(r"^\s*#\s*(?:else|elif)\b")
_IF_DIRECTIVE_RE = re.compile(r"^\s*#\s*if(?:def|ndef)?\b")
_BOUNDS_RETURN_RE = re.compile(
    r"\bif\s*\([^)]*(?:>=|>|<|<=)\s*[^)]*(?:len|size|limit|bound|alloc|total|nbytes|num_elems|capacity)"
    r"[^)]*\)\s*(?:\{[^}]*)?\breturn\b",
    re.IGNORECASE,
)
_ASSERT_BOUNDS_RE = re.compile(
    r"\bassert\s*\([^)]*(?:<|<=|>|>=)[^)]*(?:len|size|limit|bound|alloc|total|nbytes|num_elems|capacity)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DebugTraceRecord:
    """One decoded bounded debug-trace entry emitted by a ``--debug-trace`` kernel."""

    tick: int
    block_id: int
    marker_id: int
    kind: DebugTraceRecordKind
    core_type: str
    value_bits: int
    value_float: float | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class DebugTraceReport:
    """Bounded inspection report for a ``--debug-trace`` kernel trace artifact."""

    schema: str
    format_kind: Literal["binary_mdbg", "json", "text"]
    verdict: Verdict
    status: str
    buffer_budget_bytes: int
    observed_bytes: int
    capacity: int
    total_written: int
    dropped_count: int
    overflow_detected: bool
    sample_limit: int
    records_parsed: int
    truncated_by_sample_limit: bool
    markers_emitted: bool
    available_features: tuple[str, ...]
    effective_macros: tuple[str, ...]
    records: tuple[DebugTraceRecord, ...]
    warnings: tuple[str, ...] = ()
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    artifact_sha_verified: bool | None = None


@dataclass(frozen=True, slots=True)
class DebugTraceSourceAudit:
    """Static check verifying ``MINDIE_DEBUG_TRACE`` usage and production bounds independence."""

    passed: bool
    uses_debug_trace_macro: bool
    production_bounds_independent: bool
    guarded_bounds_violations: tuple[str, ...]
    assert_bounds_violations: tuple[str, ...]


def _parse_record_kind(raw: str) -> DebugTraceRecordKind:
    if raw == "marker":
        return "marker"
    if raw == "scalar_i32":
        return "scalar_i32"
    if raw == "scalar_f32":
        return "scalar_f32"
    if raw == "bounds_event":
        return "bounds_event"
    raise ValueError(f"unsupported debug trace record kind: {raw!r}")


def _decode_f32(bits: int) -> float | None:
    raw = struct.pack("<I", bits & 0xFFFFFFFF)
    val = struct.unpack("<f", raw)[0]
    return float(val) if math.isfinite(val) else None


def encode_debug_trace_binary(
    records: Sequence[DebugTraceRecord],
    *,
    capacity: int | None = None,
    dropped_count: int = 0,
    buffer_budget_bytes: int = DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    flags: int = 0,
    artifact_sha256: str | None = None,
) -> bytes:
    """Encode ``DebugTraceRecord`` items into the bounded 32B-header + 24B-record ``MDBG`` wire format."""
    if buffer_budget_bytes <= DEBUG_TRACE_HEADER_BYTES:
        raise ValueError("buffer_budget_bytes must exceed header size")
    if dropped_count < 0:
        raise ValueError("dropped_count must be non-negative")
    eff_capacity = len(records) if capacity is None else capacity
    if eff_capacity < len(records):
        raise ValueError("capacity must be >= len(records)")
    sha_trailer = b""
    eff_flags = flags
    if artifact_sha256 is not None:
        norm_sha = artifact_sha256.strip().lower()
        require_sha256(norm_sha)
        sha_trailer = bytes.fromhex(norm_sha)
        eff_flags = flags | DEBUG_TRACE_FLAG_ARTIFACT_SHA256
    elif flags & DEBUG_TRACE_FLAG_ARTIFACT_SHA256:
        raise ValueError("DEBUG_TRACE_FLAG_ARTIFACT_SHA256 flag requires artifact_sha256")
    if DEBUG_TRACE_HEADER_BYTES + len(records) * DEBUG_TRACE_RECORD_BYTES + len(sha_trailer) > buffer_budget_bytes:
        raise ValueError("encoded debug trace exceeds buffer_budget_bytes")

    buf = bytearray()
    buf.extend(
        DEBUG_TRACE_HEADER_STRUCT.pack(
            DEBUG_TRACE_MAGIC,
            DEBUG_TRACE_VERSION,
            DEBUG_TRACE_RECORD_BYTES,
            eff_capacity,
            len(records),
            dropped_count,
            eff_flags,
            buffer_budget_bytes,
        )
    )
    for rec in records:
        kind_id = _KIND_TO_ID[rec.kind]
        core_id = _CORE_TO_ID.get(rec.core_type, 0)
        buf.extend(
            DEBUG_TRACE_RECORD_STRUCT.pack(
                rec.tick,
                rec.block_id,
                rec.marker_id,
                kind_id,
                core_id,
                rec.value_bits & 0xFFFFFFFF,
            )
        )
    if sha_trailer:
        buf.extend(sha_trailer)
    return bytes(buf)


def parse_debug_trace_binary(
    raw: bytes,
    *,
    max_budget_bytes: int = DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    sample_limit: int = DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT,
    effective_macros: Sequence[str] = ("MINDIE_DEBUG_TRACE=1",),
) -> DebugTraceReport:
    """Strictly decode a bounded ``MDBG`` binary debug-trace buffer."""
    if max_budget_bytes <= 0 or sample_limit <= 0:
        raise ValueError("max_budget_bytes and sample_limit must be positive")
    macros = tuple(effective_macros)
    features = ("bounded_binary_ring", "overflow_tracking", "marker_verification")

    def _fail(status: str, warning: str, *, capacity: int = 0, written: int = 0, dropped: int = 0, overflow: bool = False) -> DebugTraceReport:
        return DebugTraceReport(
            schema=DEBUG_TRACE_SCHEMA,
            format_kind="binary_mdbg",
            verdict=Verdict.FAIL,
            status=status,
            buffer_budget_bytes=max_budget_bytes,
            observed_bytes=len(raw),
            capacity=capacity,
            total_written=written,
            dropped_count=dropped,
            overflow_detected=overflow,
            sample_limit=sample_limit,
            records_parsed=0,
            truncated_by_sample_limit=False,
            markers_emitted=False,
            available_features=features,
            effective_macros=macros,
            records=(),
            warnings=(warning,),
        )

    if len(raw) > max_budget_bytes:
        return _fail(
            "buffer_budget_exceeded",
            f"debug trace payload ({len(raw)}B) exceeds bounded budget ({max_budget_bytes}B)",
            overflow=True,
        )
    if len(raw) < DEBUG_TRACE_HEADER_BYTES:
        return _fail("truncated_header", f"payload too short for 32B MDBG header ({len(raw)}B)")

    magic, version, rec_size, capacity, written, dropped, flags, declared_budget = (
        DEBUG_TRACE_HEADER_STRUCT.unpack_from(raw, 0)
    )
    if magic != DEBUG_TRACE_MAGIC:
        return _fail("invalid_magic", f"expected MDBG magic, got {magic!r}")
    if version != DEBUG_TRACE_VERSION:
        return _fail("unsupported_version", f"unsupported MDBG version {version}")
    if rec_size != DEBUG_TRACE_RECORD_BYTES:
        return _fail("invalid_record_size", f"expected 24B record_size, got {rec_size}")
    if declared_budget > max_budget_bytes:
        return _fail(
            "declared_budget_exceeded",
            f"header buffer_budget_bytes ({declared_budget}B) exceeds allowed cap ({max_budget_bytes}B)",
            capacity=capacity,
            written=written,
            dropped=dropped,
            overflow=True,
        )

    embedded_sha: str | None = None
    records_end = len(raw)
    if flags & DEBUG_TRACE_FLAG_ARTIFACT_SHA256:
        if len(raw) < DEBUG_TRACE_HEADER_BYTES + DEBUG_TRACE_SHA256_TRAILER_BYTES:
            return _fail(
                "truncated_artifact_sha256_trailer",
                f"payload too short for 32B embedded artifact SHA-256 trailer ({len(raw)}B)",
                capacity=capacity,
                written=written,
                dropped=dropped,
            )
        records_end = len(raw) - DEBUG_TRACE_SHA256_TRAILER_BYTES
        embedded_sha = raw[records_end:].hex()

    payload_bytes = records_end - DEBUG_TRACE_HEADER_BYTES
    if payload_bytes % DEBUG_TRACE_RECORD_BYTES != 0:
        return _fail(
            "truncated_record",
            f"payload size {payload_bytes}B is not a multiple of {DEBUG_TRACE_RECORD_BYTES}B",
            capacity=capacity,
            written=written,
            dropped=dropped,
        )
    available_slots = payload_bytes // DEBUG_TRACE_RECORD_BYTES
    records_to_read = min(written, available_slots)
    overflow = dropped > 0 or written > capacity or written > available_slots
    truncated_by_limit = records_to_read > sample_limit
    read_count = min(records_to_read, sample_limit)

    records: list[DebugTraceRecord] = []
    warnings: list[str] = []
    for idx in range(read_count):
        off = DEBUG_TRACE_HEADER_BYTES + idx * DEBUG_TRACE_RECORD_BYTES
        tick, block_id, marker_id, kind_id, core_id, value_bits = DEBUG_TRACE_RECORD_STRUCT.unpack_from(raw, off)
        kind = _ID_TO_KIND.get(kind_id)
        if kind is None:
            return _fail(
                "invalid_record_kind",
                f"unknown record kind_id={kind_id} at slot {idx}",
                capacity=capacity,
                written=written,
                dropped=dropped,
            )
        core_type = _ID_TO_CORE.get(core_id, "unknown")
        val_f = _decode_f32(value_bits) if kind == "scalar_f32" else None
        records.append(
            DebugTraceRecord(
                tick=tick,
                block_id=block_id,
                marker_id=marker_id,
                kind=kind,
                core_type=core_type,
                value_bits=value_bits,
                value_float=val_f,
            )
        )

    if overflow:
        warnings.append(f"debug_trace_buffer_overflow: written={written} capacity={capacity} dropped={dropped}")
    if truncated_by_limit:
        warnings.append(f"truncated_to_sample_limit:{sample_limit}")
    if not records:
        warnings.append("zero_debug_trace_markers_emitted")

    if overflow:
        verdict = Verdict.FAIL
        status = "buffer_overflow"
    elif not records:
        verdict = Verdict.FAIL
        status = "no_markers_emitted"
    else:
        verdict = Verdict.PASS
        status = "parsed"

    return DebugTraceReport(
        schema=DEBUG_TRACE_SCHEMA,
        format_kind="binary_mdbg",
        verdict=verdict,
        status=status,
        buffer_budget_bytes=declared_budget or max_budget_bytes,
        observed_bytes=len(raw),
        capacity=capacity,
        total_written=written,
        dropped_count=dropped,
        overflow_detected=overflow,
        sample_limit=sample_limit,
        records_parsed=len(records),
        truncated_by_sample_limit=truncated_by_limit,
        markers_emitted=len(records) > 0,
        available_features=features,
        effective_macros=macros,
        records=tuple(records),
        warnings=tuple(warnings),
        artifact_sha256=embedded_sha,
    )


def parse_debug_trace_json(
    raw_or_doc: bytes | str | Mapping[str, object],
    *,
    max_budget_bytes: int = DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    sample_limit: int = DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT,
    effective_macros: Sequence[str] = ("MINDIE_DEBUG_TRACE=1",),
) -> DebugTraceReport:
    """Parse a bounded JSON debug-trace artifact."""
    if max_budget_bytes <= 0 or sample_limit <= 0:
        raise ValueError("max_budget_bytes and sample_limit must be positive")
    macros = tuple(effective_macros)
    features = ("bounded_json_trace", "overflow_tracking", "marker_verification")

    if isinstance(raw_or_doc, bytes):
        obs_bytes = len(raw_or_doc)
        if obs_bytes > max_budget_bytes:
            return DebugTraceReport(
                schema=DEBUG_TRACE_SCHEMA,
                format_kind="json",
                verdict=Verdict.FAIL,
                status="buffer_budget_exceeded",
                buffer_budget_bytes=max_budget_bytes,
                observed_bytes=obs_bytes,
                capacity=0,
                total_written=0,
                dropped_count=0,
                overflow_detected=True,
                sample_limit=sample_limit,
                records_parsed=0,
                truncated_by_sample_limit=False,
                markers_emitted=False,
                available_features=features,
                effective_macros=macros,
                records=(),
                warnings=(f"JSON trace ({obs_bytes}B) exceeds budget ({max_budget_bytes}B)",),
            )
        doc = json.loads(raw_or_doc.decode("utf-8"))
    elif isinstance(raw_or_doc, str):
        encoded = raw_or_doc.encode("utf-8")
        obs_bytes = len(encoded)
        doc = json.loads(raw_or_doc)
    else:
        obs_bytes = len(json.dumps(raw_or_doc).encode("utf-8"))
        doc = raw_or_doc

    if not isinstance(doc, Mapping):
        raise ValueError("debug trace JSON must be an object")

    raw_recs = doc.get("records")
    if not isinstance(raw_recs, list):
        raise ValueError("debug trace JSON requires a 'records' list")
    capacity = int(doc.get("capacity", len(raw_recs)))
    written = int(doc.get("total_written", len(raw_recs)))
    dropped = int(doc.get("dropped_count", 0))
    declared_budget = int(doc.get("buffer_budget_bytes", max_budget_bytes))
    overflow = dropped > 0 or written > capacity or obs_bytes > max_budget_bytes or declared_budget > max_budget_bytes
    truncated_by_limit = len(raw_recs) > sample_limit

    records: list[DebugTraceRecord] = []
    for item in raw_recs[:sample_limit]:
        if not isinstance(item, Mapping):
            raise ValueError("debug trace JSON record must be an object")
        raw_kind = str(item.get("kind", "marker"))
        kind = _parse_record_kind(raw_kind)
        val_bits = int(item.get("value_bits", 0)) & 0xFFFFFFFF
        raw_f = item.get("value_float")
        val_f = float(raw_f) if isinstance(raw_f, (int, float)) and not isinstance(raw_f, bool) else (
            _decode_f32(val_bits) if kind == "scalar_f32" else None
        )
        records.append(
            DebugTraceRecord(
                tick=int(item.get("tick", 0)),
                block_id=int(item.get("block_id", 0)),
                marker_id=int(item.get("marker_id", 0)),
                kind=kind,
                core_type=str(item.get("core_type", "unknown")),
                value_bits=val_bits,
                value_float=val_f,
                label=str(item["label"]) if isinstance(item.get("label"), str) else None,
            )
        )

    warnings: list[str] = []
    if overflow:
        warnings.append(f"debug_trace_buffer_overflow: written={written} capacity={capacity} dropped={dropped}")
    if truncated_by_limit:
        warnings.append(f"truncated_to_sample_limit:{sample_limit}")
    if not records:
        warnings.append("zero_debug_trace_markers_emitted")

    embedded_sha_raw = doc.get("artifact_sha256")
    embedded_sha: str | None = None
    if embedded_sha_raw is not None:
        if not isinstance(embedded_sha_raw, str) or not embedded_sha_raw.strip():
            raise ValueError("debug trace JSON artifact_sha256 must be a non-empty SHA-256 hex string")
        embedded_sha = embedded_sha_raw.strip().lower()
        require_sha256(embedded_sha)

    verdict = Verdict.FAIL if (overflow or not records) else Verdict.PASS
    status = "buffer_overflow" if overflow else ("no_markers_emitted" if not records else "parsed")
    return DebugTraceReport(
        schema=DEBUG_TRACE_SCHEMA,
        format_kind="json",
        verdict=verdict,
        status=status,
        buffer_budget_bytes=declared_budget,
        observed_bytes=obs_bytes,
        capacity=capacity,
        total_written=written,
        dropped_count=dropped,
        overflow_detected=overflow,
        sample_limit=sample_limit,
        records_parsed=len(records),
        truncated_by_sample_limit=truncated_by_limit,
        markers_emitted=len(records) > 0,
        available_features=features,
        effective_macros=macros,
        records=tuple(records),
        warnings=tuple(warnings),
        artifact_sha256=embedded_sha,
    )


def parse_debug_trace_text(
    text: str,
    *,
    max_budget_bytes: int = DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    sample_limit: int = DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT,
    effective_macros: Sequence[str] = ("MINDIE_DEBUG_TRACE=1",),
) -> DebugTraceReport:
    """Parse structured ``[MDBG]`` marker lines emitted by a ``--debug-trace`` kernel run."""
    if max_budget_bytes <= 0 or sample_limit <= 0:
        raise ValueError("max_budget_bytes and sample_limit must be positive")
    macros = tuple(effective_macros)
    features = ("bounded_text_markers", "overflow_tracking", "marker_verification")
    obs_bytes = len(text.encode("utf-8"))

    meta_kv: dict[str, str] = {}
    records: list[DebugTraceRecord] = []
    total_seen = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        meta_m = _TEXT_META_RE.match(line)
        if meta_m is not None:
            for k, v in _KV_RE.findall(meta_m.group("kvs")):
                meta_kv[k.lower()] = v
            continue
        rec_m = _TEXT_MARKER_RE.match(line)
        if rec_m is None:
            continue
        total_seen += 1
        if len(records) >= sample_limit:
            continue
        raw_kind = rec_m.group("kind") or "marker"
        kind = _parse_record_kind(raw_kind)
        raw_val = rec_m.group("val")
        val_bits = 0
        val_f: float | None = None
        if raw_val is not None:
            if "." in raw_val and not raw_val.lower().startswith("0x"):
                val_f = float(raw_val)
                val_bits = struct.unpack("<I", struct.pack("<f", val_f))[0]
            else:
                val_bits = int(raw_val, 0) & 0xFFFFFFFF
                if kind == "scalar_f32":
                    val_f = _decode_f32(val_bits)
        records.append(
            DebugTraceRecord(
                tick=int(rec_m.group("tick") or 0),
                block_id=int(rec_m.group("block")),
                marker_id=int(rec_m.group("marker")),
                kind=kind,
                core_type=rec_m.group("core") or "unknown",
                value_bits=val_bits,
                value_float=val_f,
                label=rec_m.group("label"),
            )
        )

    capacity = int(meta_kv.get("capacity", str(max(total_seen, len(records)))))
    written = int(meta_kv.get("written", str(total_seen)))
    dropped = int(meta_kv.get("dropped", "0"))
    overflow = dropped > 0 or written > capacity or obs_bytes > max_budget_bytes
    truncated_by_limit = total_seen > sample_limit

    warnings: list[str] = []
    if overflow:
        warnings.append(f"debug_trace_buffer_overflow: written={written} capacity={capacity} dropped={dropped}")
    if truncated_by_limit:
        warnings.append(f"truncated_to_sample_limit:{sample_limit}")
    if not records:
        warnings.append("zero_debug_trace_markers_emitted")

    embedded_sha: str | None = None
    if "artifact_sha256" in meta_kv:
        embedded_sha = meta_kv["artifact_sha256"].strip().lower()
        require_sha256(embedded_sha)

    verdict = Verdict.FAIL if (overflow or not records) else Verdict.PASS
    status = "buffer_overflow" if overflow else ("no_markers_emitted" if not records else "parsed")
    return DebugTraceReport(
        schema=DEBUG_TRACE_SCHEMA,
        format_kind="text",
        verdict=verdict,
        status=status,
        buffer_budget_bytes=max_budget_bytes,
        observed_bytes=obs_bytes,
        capacity=capacity,
        total_written=written,
        dropped_count=dropped,
        overflow_detected=overflow,
        sample_limit=sample_limit,
        records_parsed=len(records),
        truncated_by_sample_limit=truncated_by_limit,
        markers_emitted=len(records) > 0,
        available_features=features,
        effective_macros=macros,
        records=tuple(records),
        warnings=tuple(warnings),
        artifact_sha256=embedded_sha,
    )


def _bind_trace_artifact_sha256(
    report: DebugTraceReport,
    *,
    artifact_path: Path | None,
    expected_artifact_sha256: str | None,
) -> DebugTraceReport:
    """Measure the exact executed CLI-built artifact SHA-256 and bind it to the parsed debug trace."""
    expected_norm: str | None = None
    if expected_artifact_sha256 is not None:
        expected_norm = expected_artifact_sha256.strip().lower()
        require_sha256(expected_norm)

    if artifact_path is None and expected_norm is None:
        return report

    embedded_sha = report.artifact_sha256
    measured_sha: str | None = None
    art_str: str | None = str(artifact_path) if artifact_path is not None else None
    if artifact_path is not None:
        art = Path(artifact_path)
        art_str = str(art)
        if not art.is_file():
            return replace(
                report,
                verdict=Verdict.FAIL,
                status="missing_bound_artifact",
                artifact_path=art_str,
                artifact_sha256=None,
                artifact_sha_verified=False,
                warnings=(*report.warnings, f"bound debug-trace artifact not found: {art}"),
            )
        bounded_art = safe_read_bounded(
            art,
            root=art.absolute().parent,
            max_bytes=256 * 1024 * 1024,
            compute_sha256=True,
        )
        if bounded_art.truncated or bounded_art.sha256 is None:
            return replace(
                report,
                verdict=Verdict.FAIL,
                status="artifact_identity_unverifiable",
                artifact_path=art_str,
                artifact_sha256=None,
                artifact_sha_verified=False,
                warnings=(*report.warnings, f"failed to measure complete SHA-256 of artifact: {art}"),
            )
        measured_sha = bounded_art.sha256.lower()

    if measured_sha is not None and embedded_sha is not None and measured_sha != embedded_sha:
        return replace(
            report,
            verdict=Verdict.FAIL,
            status="artifact_sha256_mismatch",
            artifact_path=art_str,
            artifact_sha256=measured_sha,
            artifact_sha_verified=False,
            warnings=(
                *report.warnings,
                f"measured artifact sha256 ({measured_sha}) != trace embedded sha256 ({embedded_sha})",
            ),
        )

    if expected_norm is not None:
        if embedded_sha is None:
            return replace(
                report,
                verdict=Verdict.FAIL,
                status="missing_embedded_artifact_sha256",
                artifact_path=art_str,
                artifact_sha256=measured_sha,
                artifact_sha_verified=False,
                warnings=(
                    *report.warnings,
                    "expected_artifact_sha256 requires an embedded artifact_sha256 inside the parsed trace stream",
                ),
            )
        if embedded_sha != expected_norm:
            return replace(
                report,
                verdict=Verdict.FAIL,
                status="artifact_sha256_mismatch",
                artifact_path=art_str,
                artifact_sha256=embedded_sha,
                artifact_sha_verified=False,
                warnings=(
                    *report.warnings,
                    f"trace embedded artifact sha256 ({embedded_sha}) != expected ({expected_norm})",
                ),
            )
        if measured_sha is not None and measured_sha != expected_norm:
            return replace(
                report,
                verdict=Verdict.FAIL,
                status="artifact_sha256_mismatch",
                artifact_path=art_str,
                artifact_sha256=measured_sha,
                artifact_sha_verified=False,
                warnings=(
                    *report.warnings,
                    f"measured artifact sha256 ({measured_sha}) != expected ({expected_norm})",
                ),
            )
        return replace(
            report,
            artifact_path=art_str,
            artifact_sha256=embedded_sha,
            artifact_sha_verified=True,
        )

    effective_sha = measured_sha if measured_sha is not None else embedded_sha
    return replace(
        report,
        artifact_path=art_str,
        artifact_sha256=effective_sha,
        artifact_sha_verified=bool(embedded_sha is not None and measured_sha == embedded_sha),
    )


def inspect_debug_trace_artifact(
    path: Path,
    *,
    max_budget_bytes: int = DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    sample_limit: int = DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT,
    effective_macros: Sequence[str] = ("MINDIE_DEBUG_TRACE=1",),
    artifact_path: Path | None = None,
    expected_artifact_sha256: str | None = None,
) -> DebugTraceReport:
    """Read and inspect a bounded debug-trace file (binary ``MDBG``, JSON, or ``[MDBG]`` text)."""
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"debug trace artifact not found: {artifact}")
    bounded = safe_read_bounded(artifact, root=artifact.absolute().parent, max_bytes=max_budget_bytes)
    if bounded.truncated:
        trunc_report = DebugTraceReport(
            schema=DEBUG_TRACE_SCHEMA,
            format_kind="binary_mdbg",
            verdict=Verdict.FAIL,
            status="buffer_budget_exceeded",
            buffer_budget_bytes=max_budget_bytes,
            observed_bytes=max_budget_bytes + 1,
            capacity=0,
            total_written=0,
            dropped_count=0,
            overflow_detected=True,
            sample_limit=sample_limit,
            records_parsed=0,
            truncated_by_sample_limit=False,
            markers_emitted=False,
            available_features=("bounded_binary_ring", "overflow_tracking", "marker_verification"),
            effective_macros=tuple(effective_macros),
            records=(),
            warnings=(f"artifact {artifact.name} exceeds bounded budget ({max_budget_bytes}B)",),
        )
        return _bind_trace_artifact_sha256(
            trunc_report,
            artifact_path=artifact_path,
            expected_artifact_sha256=expected_artifact_sha256,
        )
    data = bounded.data
    if data[:4] == DEBUG_TRACE_MAGIC:
        parsed = parse_debug_trace_binary(
            data,
            max_budget_bytes=max_budget_bytes,
            sample_limit=sample_limit,
            effective_macros=effective_macros,
        )
    elif data.lstrip().startswith(b"{"):
        parsed = parse_debug_trace_json(
            data,
            max_budget_bytes=max_budget_bytes,
            sample_limit=sample_limit,
            effective_macros=effective_macros,
        )
    else:
        parsed = parse_debug_trace_text(
            data.decode("utf-8", errors="replace"),
            max_budget_bytes=max_budget_bytes,
            sample_limit=sample_limit,
            effective_macros=effective_macros,
        )
    return _bind_trace_artifact_sha256(
        parsed,
        artifact_path=artifact_path,
        expected_artifact_sha256=expected_artifact_sha256,
    )


def audit_debug_trace_source(source_text: str) -> DebugTraceSourceAudit:
    """Verify production bounds checks never depend on ``MINDIE_DEBUG_TRACE`` or ``assert``."""
    uses_macro = "MINDIE_DEBUG_TRACE" in source_text or "MINDIE_DEBUG_DUMP" in source_text
    guarded_violations: list[str] = []
    assert_violations: list[str] = []
    debug_block_stack: list[bool] = []

    for lineno, raw_line in enumerate(source_text.splitlines(), start=1):
        line = raw_line.strip()
        if _IFDEF_DEBUG_RE.match(line):
            debug_block_stack.append(True)
            continue
        if _IF_DIRECTIVE_RE.match(line):
            debug_block_stack.append(False)
            continue
        if _ELSE_RE.match(line):
            if debug_block_stack:
                debug_block_stack[-1] = False
            continue
        if _ENDIF_RE.match(line):
            if debug_block_stack:
                debug_block_stack.pop()
            continue

        in_debug_block = any(debug_block_stack)
        if in_debug_block and _BOUNDS_RETURN_RE.search(line):
            guarded_violations.append(f"line {lineno}: bounds-check return guarded inside MINDIE_DEBUG_TRACE")
        if _ASSERT_BOUNDS_RE.search(line):
            assert_violations.append(f"line {lineno}: bounds check relies on assert() instead of production guard")

    independent = not guarded_violations and not assert_violations
    return DebugTraceSourceAudit(
        passed=independent,
        uses_debug_trace_macro=uses_macro,
        production_bounds_independent=independent,
        guarded_bounds_violations=tuple(guarded_violations),
        assert_bounds_violations=tuple(assert_violations),
    )
