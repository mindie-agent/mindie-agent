# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded <=50 MiB single-read numerical trace comparator (`debug compare-traces` & `debug watch`).

[Role] Compare baseline and target numerical trace JSON artifacts in pure stdlib using
`core.io.safe_read_bounded(..., max_bytes=50 MiB)` to eliminate TOCTOU races and classify
divergences in strict priority order:
`target_nan` > `target_inf` > `target_zero_norm` > `nonfinite_mismatch` > `value_diverged`.
[Invariants]
- Strictly zero `torch` / `torch_npu` / `numpy` imports.
- Bounded reads capped at 50 MiB combined for comparison (`MAX_TRACE_BYTES = 50 * 1024 * 1024`).
- Raises `TraceSizeLimitExceededError` when the input exceeds the cap.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure bounded in-memory analysis; zero locks.
[Side-Effect Policy] Strictly read-only (optional caller-requested report write is atomic).
"""

from __future__ import annotations

import ast
import json
import math
import statistics
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.io import safe_read_bounded
from mindie_agent.debugger.api import NumericIssueKind, UnusedSlotStatus
from mindie_agent.debugger.capsule import iter_capsule_tensor_views, load_capsule
from mindie_agent.debugger.storage_graph import ArchivedTensor

__all__ = (
    "MAX_TRACE_BYTES",
    "TraceCompareReport",
    "TraceEntryDiff",
    "TraceSizeLimitExceededError",
    "WatchSummaryReport",
    "compare_traces_json",
    "summarize_watch_json",
)

MAX_TRACE_BYTES: int = 50 * 1024 * 1024


class TraceSizeLimitExceededError(ValueError):
    """Raised when the combined trace input or watch JSON exceeds the bounded-read cap."""


@dataclass(frozen=True, slots=True)
class TraceEntryDiff:
    """Per-layer / per-record numerical divergence summary."""

    name: str
    ordinal: int
    status: Literal["ok", "diverged", "missing_in_baseline", "missing_in_target"]
    numeric_issue: NumericIssueKind
    max_delta: float | None
    median_delta: float | None
    rel_l2_err: float | None
    cosine_sim: float | None
    nonfinite_mismatch_count: int
    baseline_dtype: str | None = None
    target_dtype: str | None = None
    baseline_shape: tuple[int, ...] | None = None
    target_shape: tuple[int, ...] | None = None
    representation: Literal["numeric_values", "summary"] = "numeric_values"
    unused_slot_status: UnusedSlotStatus = "not_applicable"


@dataclass(frozen=True, slots=True)
class TraceCompareReport:
    """Frozen report emitted by `compare_traces_json`."""

    schema: Literal["mindie-trace-compare/1"]
    status: Literal["ok", "diverged"]
    baseline_path: str
    target_path: str
    baseline_bytes: int
    target_bytes: int
    total_compared: int
    diverged_count: int
    first_divergent_name: str | None
    first_divergent_issue: NumericIssueKind
    max_delta: float | None
    median_delta: float | None
    missing_in_baseline: tuple[str, ...]
    missing_in_target: tuple[str, ...]
    diffs: tuple[TraceEntryDiff, ...]
    comparison_dtype: str = "binary64 with exact integer deltas"


@dataclass(frozen=True, slots=True)
class WatchSummaryReport:
    """Frozen summary emitted by `summarize_watch_json` (`debug watch`)."""

    schema: Literal["mindie-watch-summary/1"]
    source_path: str
    bytes_read: int
    total_records: int
    nonfinite_records: int
    first_bad_name: str | None
    first_bad_step: int | None
    first_bad_issue: NumericIssueKind
    latched: bool


@dataclass(frozen=True, slots=True)
class TensorInput:
    path: Path
    member: str | None = None
    phase: Literal["pre", "post"] = "pre"


@dataclass(frozen=True, slots=True)
class _Vector:
    shape: tuple[int, ...]
    dtype: str | None
    inline_values: Sequence[int | float] = ()
    encoded: ArchivedTensor | None = None
    valid_length: int | None = None

    @property
    def values(self) -> Sequence[int | float]:
        return self.encoded.values() if self.encoded is not None else self.inline_values


def _read_bounded_artifact(path: Path, root: Path | str | None, max_bytes: int) -> bytes:
    allowed_root = root if root is not None else path.resolve().parent
    result = safe_read_bounded(path, root=allowed_root, max_bytes=max_bytes)
    if result.truncated:
        raise TraceSizeLimitExceededError(f"Artifact {path} exceeds the remaining {max_bytes} byte limit. Trim the input before comparing.")
    return result.data


def read_evidence_json(path: Path | str) -> object:
    """Read a bounded local evidence artifact."""
    return _read_bounded_json(path)[0]


def read_evidence_text(path: Path) -> str:
    """Read a caller-supplied UTF-8 log within the debugger artifact budget."""
    return _read_bounded_artifact(path, None, MAX_TRACE_BYTES).decode("utf-8-sig")


def _read_bounded_json(
    path: Path | str,
    *,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
    bytes_already_read: int = 0,
) -> tuple[Any, int]:
    data = _read_bounded_artifact(Path(path), root, max_bytes - bytes_already_read)
    try:
        return json.loads(data.decode("utf-8-sig")), len(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON trace file {path}: {exc}") from exc


def _flatten_numbers(obj: Any) -> list[float] | None:
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, list):
        out: list[float] = []
        stack: list[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, list):
                for item in reversed(cur):
                    stack.append(item)
            elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
                out.append(float(cur))
            elif isinstance(cur, str) and cur.strip().lower() in {"nan", "inf", "+inf", "-inf"}:
                out.append(float(cur.strip()))
            else:
                return None
        return out
    return None


def _normalize_trace_records(payload: Any) -> Iterator[tuple[str, int, Mapping[str, Any]]]:
    raw_items: Sequence[Any]
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping):
        for key in ("records", "layers", "traces", "events"):
            if isinstance(payload.get(key), list):
                raw_items = payload[key]
                break
        else:
            for k, v in payload.items():
                yield str(k), 0, v if isinstance(v, Mapping) else {"values": v}
            return
    else:
        raise ValueError("Trace JSON root must be a JSON object or array of records.")

    ordinals: dict[str, int] = {}
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Trace record at index {idx} must be a JSON object.")
        name = (
            entry.get("canonical_path")
            or entry.get("name")
            or entry.get("module")
            or entry.get("layer")
            or entry.get("op")
            or f"record_{idx}"
        )
        name_str = str(name)
        explicit_ord = entry.get("ordinal")
        if explicit_ord is None:
            explicit_ord = entry.get("invocation_ordinal")
        if isinstance(explicit_ord, int) and not isinstance(explicit_ord, bool):
            ordinal = explicit_ord
        else:
            ordinal = ordinals.get(name_str, 0)
            ordinals[name_str] = ordinal + 1
        yield name_str, ordinal, entry


_SAFE_DTYPES = dict(zip(
    ("BOOL", "U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64", "F16", "BF16", "F32", "F64"),
    ("bool", "uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
     "float16", "bfloat16", "float32", "float64"),
    strict=True,
))
_NUMPY_DTYPES = dict(zip(
    ("b1", "u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8"),
    ("bool", "uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
     "float16", "float32", "float64"),
    strict=True,
))


def _shape(value: object) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) > 64 or any(type(d) is not int or d < 0 for d in value):
        raise ValueError("Tensor shape must be a sequence of non-negative integers with at most 64 dimensions.")
    return tuple(value)


def _safetensors(data: bytes, member: str | None) -> dict[str, ArchivedTensor]:
    size = int.from_bytes(data[:8], "little")
    if len(data) < 8 or not 0 < size <= len(data) - 8:
        raise ValueError("Invalid safetensors header size.")
    header = json.loads(data[8:8 + size].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object.")
    tensors = {}
    spans = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid safetensors entry {name!r}.")
        offsets = entry.get("data_offsets")
        if type(offsets) is not list or len(offsets) != 2 or any(type(n) is not int for n in offsets):
            raise ValueError(f"Invalid safetensors offsets for {name!r}.")
        lo, hi = offsets
        if not 0 <= lo <= hi <= len(data) - 8 - size:
            raise ValueError(f"Out-of-range safetensors offsets for {name!r}.")
        spans.append((lo, hi))
        if member is None or name == member:
            tag = entry.get("dtype")
            dtype = _SAFE_DTYPES.get(tag) if type(tag) is str else None
            if dtype is None:
                raise ValueError(f"Unsupported safetensors dtype {entry.get('dtype')!r}.")
            tensors[name] = ArchivedTensor(dtype, _shape(entry.get("shape")), data[8 + size + lo:8 + size + hi])
    cursor = 0
    for lo, hi in sorted(spans):
        if lo != cursor:
            raise ValueError("Safetensors offsets overlap or leave gaps.")
        cursor = hi
    if cursor != len(data) - 8 - size:
        raise ValueError("Safetensors payload is not fully indexed.")
    return tensors


def _numpy_tensor(data: bytes) -> ArchivedTensor:
    if data[:6] != b"\x93NUMPY" or data[6:8] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError("Expected a NumPy .npy file (format 1.0, 2.0 or 3.0).")
    start = 10 if data[6] == 1 else 12
    end = start + int.from_bytes(data[8:start], "little")
    if not start < end <= min(len(data), 64 * 1024):
        raise ValueError("Invalid NumPy tensor header length.")
    try:
        header = ast.literal_eval(data[start:end].decode("utf-8").strip())
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid NumPy tensor header.") from exc
    if type(header) is not dict or set(header) != {"descr", "shape", "fortran_order"}:
        raise ValueError("Invalid NumPy tensor header fields.")
    descr = header["descr"]
    shape = _shape(header["shape"])
    if type(descr) is not str or type(header["fortran_order"]) is not bool:
        raise ValueError("NumPy structured, object and non-numeric tensors are unsupported.")
    dtype = _NUMPY_DTYPES.get(descr[1:])
    if dtype is None or descr[0] not in "<>|=":
        raise ValueError(f"Unsupported NumPy dtype {descr!r}.")
    payload = data[end:]
    item_size = int(descr[-1])
    if item_size > 1 and (descr[0] == ">" or (descr[0] == "=" and sys.byteorder == "big")):
        payload = b"".join(payload[i:i + item_size][::-1] for i in range(0, len(payload), item_size))
    tensor = ArchivedTensor(dtype, shape, payload)
    if header["fortran_order"]:
        stride = tuple(reversed(ArchivedTensor._stride_for_shape(tuple(reversed(shape)))))
        return ArchivedTensor.from_storage(
            dtype, shape, stride, 0, ((0, len(payload)),), payload, max_bytes=MAX_TRACE_BYTES,
        )
    return tensor


def _capsule_tensors(
    source: TensorInput, max_bytes: int, root: Path | str | None,
) -> tuple[dict[str, ArchivedTensor], int]:
    path = source.path.resolve(strict=True)
    if root is not None and not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Capsule path is outside the authorized root.")
    loaded = load_capsule(path, max_uncompressed_bytes=max_bytes, allow_unregistered_dataclass_namespace=True)
    if source.phase == "pre":
        tree, index, blocks = loaded.manifest.pre_tree_json, loaded.manifest.pre_storage_index, loaded.pre_blocks
    else:
        tree, index, blocks = loaded.manifest.post_tree_json, loaded.manifest.post_storage_index, loaded.post_blocks
    if tree is None:
        raise ValueError("The requested capsule has no post snapshot.")
    entries = {entry.storage_key: entry for entry in index}
    remaining = max_bytes
    tensors = {}
    for name, node in iter_capsule_tensor_views(tree):
        if source.member is not None and source.member != name:
            continue
        if name in tensors:
            raise ValueError(f"Duplicate tensor path {name!r} in the capsule tree.")
        if node["is_neg"] or node["is_conj"]:
            raise ValueError("Archived tensor comparison requires a materialized negated or conjugated view.")
        key = node["storage_key"]
        tensor = ArchivedTensor.from_storage(
            node["dtype"], _shape(node["shape"]), _shape(node["stride"]), node["offset"],
            entries[key].active_runs, blocks[key], max_bytes=remaining,
        )
        tensors[name] = tensor
        remaining -= len(tensor.data)
    return tensors, max_bytes - remaining


_VALUE_FIELDS = ("values", "tensor", "output", "data")
_SUMMARY_METRICS = ("l2_norm", "max_abs", "mean", "std")


def _extract_values(record: Mapping[str, Any]) -> list[float] | None:
    fields = [key for key in _VALUE_FIELDS if key in record]
    if len(fields) != 1:
        return None
    return _flatten_numbers(record[fields[0]])


def _flat_values(value: object, depth: int = 0) -> tuple[tuple[int, ...], list[int | float]]:
    if depth > 64:
        raise ValueError("Tensor arrays exceed 64 dimensions.")
    if type(value) is int and not -(2**63) <= value < 2**64:
        raise ValueError("Tensor integers must fit in int64 or uint64.")
    if type(value) in (int, float, bool):
        return (), [value]
    if type(value) is str and value.lower() in ("nan", "inf", "+inf", "-inf"):
        return (), [float(value)]
    if type(value) is not list:
        raise ValueError("Tensor values must be numbers or rectangular arrays.")
    if not value:
        return (0,), []
    inner_shape, flattened = _flat_values(value[0], depth + 1)
    for item in value[1:]:
        shape, elements = _flat_values(item, depth + 1)
        if shape != inner_shape:
            raise ValueError("Tensor values must be rectangular.")
        flattened.extend(elements)
    return (len(value), *inner_shape), flattened


def _trace_vector(record: Mapping[str, Any], label: str) -> _Vector | None:
    representation = record.get("representation", "vector")
    fields = [key for key in _VALUE_FIELDS if key in record]
    if representation == "summary":
        if fields:
            raise ValueError(f"{label} declares a summary but supplies vector fields.")
        if not any(type(record.get(key)) in (int, float) for key in _SUMMARY_METRICS):
            raise ValueError(f"{label} has no numerical summary metrics.")
        return None
    if representation != "vector" or len(fields) != 1:
        raise ValueError(f"{label} requires a valid value vector or representation='summary'.")
    try:
        actual_shape, values = _flat_values(record[fields[0]])
        shape = _shape(record["shape"]) if "shape" in record else actual_shape
        if math.prod(shape) != len(values) or (len(actual_shape) > 1 and actual_shape != shape):
            raise ValueError("Declared shape disagrees with tensor values.")
        valid_length = record.get("valid_length")
        if valid_length is not None and (type(valid_length) is not int or not 0 <= valid_length <= len(values)):
            raise ValueError("valid_length must be an integer within the flattened tensor length.")
        dtype = record.get("dtype")
        if dtype is not None:
            if type(dtype) is not str:
                raise ValueError("Tensor dtype must be text.")
            dtype = dtype.removeprefix("torch.")
            tensor = ArchivedTensor.from_values(dtype, shape, values)
            return _Vector(shape, dtype, encoded=tensor, valid_length=valid_length)
        if any(type(v) is bool for v in values):
            raise ValueError("Boolean tensor values require dtype='bool'.")
        return _Vector(shape, None, values, valid_length=valid_length)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} requires a valid value vector: {exc}") from exc


def _absolute_delta(baseline: int | float, target: int | float) -> float:
    if type(baseline) is type(target):
        return float(abs(target - baseline))
    integer = baseline if type(baseline) is int else target
    if abs(integer) > 2**53:
        return float(abs(Fraction(target) - Fraction(baseline)))
    return abs(target - baseline)


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _compare_vector_records(
    name: str,
    ordinal: int,
    baseline: _Vector,
    target: _Vector,
    *,
    atol: float,
    rtol: float,
) -> TraceEntryDiff:
    diff = TraceEntryDiff(
        name, ordinal, "diverged", "shape_or_dtype_mismatch", None, None, None, None, 0,
        baseline_dtype=baseline.dtype, target_dtype=target.dtype,
        baseline_shape=baseline.shape, target_shape=target.shape,
    )
    if baseline.shape != target.shape:
        return diff
    if baseline.valid_length is not None and target.valid_length is not None and baseline.valid_length != target.valid_length:
        return diff

    baseline_values, target_values = baseline.values, target.values
    active_length = target.valid_length if target.valid_length is not None else baseline.valid_length
    unused_slot_status: UnusedSlotStatus = "not_applicable"
    if active_length is not None and active_length < len(target_values):
        tail = target_values[active_length:]
        if any(not math.isfinite(value) for value in tail):
            unused_slot_status = "nonfinite_pollution"
        else:
            unused_slot_status = "finite_dirty" if any(tail) else "clean_zero"
        baseline_values = baseline_values[:active_length]
        target_values = target_values[:active_length]

    deltas = []
    pairs = []
    nonfinite_mismatch = 0
    diverged = False
    tgt_nan = tgt_inf = False
    magnitude = 0.0
    for b, t in zip(baseline_values, target_values, strict=True):
        tgt_nan |= math.isnan(t)
        tgt_inf |= math.isinf(t)
        if not (math.isfinite(b) and math.isfinite(t)):
            nonfinite_mismatch += int(b != t and not (math.isnan(b) and math.isnan(t)))
            continue
        delta = _absolute_delta(b, t)
        pairs.append((b, t))
        deltas.append(delta)
        magnitude = max(magnitude, abs(b), abs(t))
        diverged |= (
            delta > atol + rtol * abs(b)
            if math.isfinite(delta)
            else abs(t / magnitude - b / magnitude) > atol / magnitude + rtol * (abs(b) / magnitude)
        )

    rel_l2 = cosine = None
    base_norm = tgt_norm = 0.0
    if pairs:
        scale = magnitude or 1.0
        base_norm = math.sqrt(math.fsum((b / scale) ** 2 for b, _ in pairs))
        tgt_norm = math.sqrt(math.fsum((t / scale) ** 2 for _, t in pairs))
        delta_norm = math.sqrt(math.fsum(
            (d / scale if math.isfinite(d) else abs(t / scale - b / scale)) ** 2
            for (b, t), d in zip(pairs, deltas, strict=True)
        ))
        rel_l2 = _finite(delta_norm / base_norm) if base_norm else _finite(delta_norm * scale)
        if base_norm and tgt_norm:
            cosine = math.fsum((b / scale / base_norm) * (t / scale / tgt_norm) for b, t in pairs)
            cosine = max(-1.0, min(1.0, cosine))

    issue: NumericIssueKind = "none"
    if tgt_nan:
        issue = "target_nan"
    elif tgt_inf:
        issue = "target_inf"
    elif nonfinite_mismatch:
        issue = "nonfinite_mismatch"
    elif diverged and base_norm and not tgt_norm:
        issue = "target_zero_norm"
    elif diverged:
        issue = "value_diverged"

    deltas.sort()
    middle = len(deltas) // 2
    median = None
    if deltas:
        median = deltas[middle] if len(deltas) % 2 else deltas[middle - 1] / 2 + deltas[middle] / 2
    return replace(
        diff, status="ok" if issue == "none" else "diverged", numeric_issue=issue,
        max_delta=_finite(deltas[-1]) if deltas else None,
        median_delta=_finite(median) if median is not None else None, rel_l2_err=rel_l2,
        cosine_sim=cosine, nonfinite_mismatch_count=nonfinite_mismatch,
        unused_slot_status=unused_slot_status,
    )


def _compare_summary_records(
    name: str,
    ordinal: int,
    base_rec: Mapping[str, Any],
    tgt_rec: Mapping[str, Any],
    *,
    atol: float,
    rtol: float,
) -> TraceEntryDiff:
    tgt_nan = bool(tgt_rec.get("has_nan", False)) or (
        isinstance(tgt_rec.get("l2_norm"), float) and math.isnan(tgt_rec["l2_norm"])
    )
    tgt_inf = bool(tgt_rec.get("has_inf", False)) or (
        isinstance(tgt_rec.get("l2_norm"), float) and math.isinf(tgt_rec["l2_norm"])
    )
    base_nan = bool(base_rec.get("has_nan", False))
    base_inf = bool(base_rec.get("has_inf", False))

    deltas: list[float] = []
    base_norm_val = base_rec.get("l2_norm")
    tgt_norm_val = tgt_rec.get("l2_norm")

    for mk in _SUMMARY_METRICS:
        bv = base_rec.get(mk)
        tv = tgt_rec.get(mk)
        if (
            isinstance(bv, (int, float))
            and not isinstance(bv, bool)
            and isinstance(tv, (int, float))
            and not isinstance(tv, bool)
            and math.isfinite(float(bv))
            and math.isfinite(float(tv))
        ):
            deltas.append(abs(float(tv) - float(bv)))

    max_delta = max(deltas) if deltas else None
    median_delta = statistics.median(deltas) if deltas else None
    rel_l2 = None
    if (
        isinstance(base_norm_val, (int, float))
        and isinstance(tgt_norm_val, (int, float))
        and math.isfinite(float(base_norm_val))
        and math.isfinite(float(tgt_norm_val))
    ):
        bn = abs(float(base_norm_val))
        tn = abs(float(tgt_norm_val))
        rel_l2 = abs(tn - bn) / bn if bn > 0.0 else abs(tn - bn)

    nonfinite_mm = int((base_nan != tgt_nan) or (base_inf != tgt_inf))
    zero_norm = (
        isinstance(base_norm_val, (int, float))
        and isinstance(tgt_norm_val, (int, float))
        and float(base_norm_val) > atol
        and float(tgt_norm_val) == 0.0
    )

    base_shape = base_rec.get("shape")
    tgt_shape = tgt_rec.get("shape")
    base_shape = _shape(base_shape) if base_shape is not None else None
    tgt_shape = _shape(tgt_shape) if tgt_shape is not None else None
    if base_shape is not None and tgt_shape is not None and base_shape != tgt_shape:
        issue: NumericIssueKind = "shape_or_dtype_mismatch"
    elif tgt_nan:
        issue = "target_nan"
    elif tgt_inf:
        issue = "target_inf"
    elif zero_norm:
        issue = "target_zero_norm"
    elif nonfinite_mm > 0:
        issue = "nonfinite_mismatch"
    elif not deltas:
        issue = "shape_or_dtype_mismatch"
    elif any(
        abs(float(tgt_rec[key]) - float(base_rec[key])) > atol + rtol * abs(float(base_rec[key]))
        for key in _SUMMARY_METRICS
        if type(base_rec.get(key)) in (int, float) and type(tgt_rec.get(key)) in (int, float)
        and math.isfinite(base_rec[key]) and math.isfinite(tgt_rec[key])
    ):
        issue = "value_diverged"
    else:
        issue = "none"

    return TraceEntryDiff(
        name=name,
        ordinal=ordinal,
        status="ok" if issue == "none" else "diverged",
        numeric_issue=issue,
        max_delta=_finite(max_delta) if max_delta is not None else None,
        median_delta=_finite(median_delta) if median_delta is not None else None,
        rel_l2_err=_finite(rel_l2) if rel_l2 is not None else None,
        cosine_sim=None,
        nonfinite_mismatch_count=nonfinite_mm,
        baseline_dtype=base_rec.get("dtype"),
        target_dtype=tgt_rec.get("dtype"),
        baseline_shape=base_shape,
        target_shape=tgt_shape,
        representation="summary",
    )


@dataclass(frozen=True, slots=True)
class _TraceRecord:
    vector: _Vector | None
    summary: Mapping[str, Any] | None


def _artifact_records(
    source: TensorInput, root: Path | str | None, max_bytes: int,
) -> tuple[dict[tuple[str, int], _TraceRecord], int]:
    path = source.path
    suffix = path.suffix.lower()
    if max_bytes <= 0:
        raise TraceSizeLimitExceededError("No bytes remain in the shared trace budget.")
    is_capsule = path.is_dir() or suffix in {".tar", ".mcap", ".gz"}
    if source.phase != "pre" and not is_capsule:
        raise ValueError("Tensor phase selection requires a Safe Capsule.")
    if is_capsule:
        tensors, byte_count = _capsule_tensors(source, max_bytes, root)
    elif suffix in {".safetensors", ".npy"}:
        data = _read_bounded_artifact(path, root, max_bytes)
        byte_count = len(data)
        tensors = _safetensors(data, source.member) if suffix == ".safetensors" else {"$": _numpy_tensor(data)}
    elif suffix == ".json":
        payload, byte_count = _read_bounded_json(path, root=root, max_bytes=max_bytes)
        if isinstance(payload, Mapping) and any(field in payload for field in _VALUE_FIELDS):
            records = [("$", 0, payload)]
        elif isinstance(payload, list) and payload and not isinstance(payload[0], Mapping):
            records = [("$", 0, {"values": payload})]
        else:
            records = _normalize_trace_records(payload)
        result = {}
        for name, ordinal, record in records:
            if source.member is not None and name != source.member:
                continue
            key = (name, ordinal)
            if key in result:
                raise ValueError(f"Duplicate trace record {name!r} ordinal {ordinal}.")
            vector = _trace_vector(record, f"Trace record {name!r} ordinal {ordinal}")
            result[key] = _TraceRecord(vector, record if vector is None else None)
        return result, byte_count
    else:
        raise ValueError("Supported debugger inputs are JSON, NumPy .npy, safetensors and Safe Capsules.")

    return {
        (name, 0): _TraceRecord(_Vector(tensor.shape, tensor.dtype, encoded=tensor), None)
        for name, tensor in tensors.items()
        if source.member is None or name == source.member
    }, byte_count


def read_tensors(source: TensorInput) -> dict[str, ArchivedTensor]:
    """Load named numeric tensors for capsule creation."""
    records, _ = _artifact_records(source, None, MAX_TRACE_BYTES)
    result = {}
    for (name, ordinal), record in records.items():
        if record.vector is None or ordinal or name in result:
            raise ValueError("Capsule creation requires uniquely named tensor value records.")
        tensor = record.vector.encoded
        if tensor is None:
            raise ValueError(f"Capsule tensor {name!r} requires an explicit dtype.")
        result[name] = tensor
    if not result:
        raise ValueError(f"No tensors selected from {source.path}.")
    return result


def compare_traces_json(
    baseline_path: Path | str,
    target_path: Path | str,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
) -> TraceCompareReport:
    """Compare JSON traces within a shared bounded read budget."""
    return compare_artifacts(
        TensorInput(Path(baseline_path)), TensorInput(Path(target_path)),
        atol=atol, rtol=rtol, root=root, max_bytes=max_bytes,
    )


def compare_artifacts(
    baseline: TensorInput, target: TensorInput, *,
    atol: float = 1e-3, rtol: float = 1e-2, root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES, precision: bool = False,
) -> TraceCompareReport:
    """Compare aligned tensor or trace records using abs(target - baseline) <= atol + rtol * abs(baseline)."""
    if not all(math.isfinite(value) and value >= 0 for value in (atol, rtol)):
        raise ValueError("atol and rtol must be finite and non-negative.")
    base_map, base_bytes = _artifact_records(baseline, root, max_bytes)
    tgt_map, tgt_bytes = _artifact_records(target, root, max_bytes - base_bytes)
    if not base_map or not tgt_map:
        raise ValueError("Cannot compare empty traces or missing tensor selections.")
    if precision and any(r.vector is None for r in (*base_map.values(), *tgt_map.values())):
        raise ValueError("Precision requires tensor values. Use compare-traces for summary metrics.")
    if (precision or baseline.member is not None or target.member is not None) and len(base_map) == len(tgt_map) == 1:
        (key,) = base_map
        tgt_map = {key: next(iter(tgt_map.values()))}

    diffs: list[TraceEntryDiff] = []
    for name, ordinal in dict.fromkeys((*base_map, *tgt_map)):
        key = (name, ordinal)
        b_rec, t_rec = base_map.get(key), tgt_map.get(key)
        if b_rec is None or t_rec is None:
            present = b_rec if b_rec is not None else t_rec
            assert present is not None
            vector = present.vector
            diffs.append(TraceEntryDiff(
                name, ordinal, "missing_in_baseline" if b_rec is None else "missing_in_target",
                "none", None, None, None, None, 0,
                baseline_dtype=vector.dtype if vector and b_rec else None,
                target_dtype=vector.dtype if vector and t_rec else None,
                baseline_shape=vector.shape if vector and b_rec else None,
                target_shape=vector.shape if vector and t_rec else None,
            ))
        elif b_rec.vector is not None and t_rec.vector is not None:
            diffs.append(_compare_vector_records(name, ordinal, b_rec.vector, t_rec.vector, atol=atol, rtol=rtol))
        elif b_rec.summary is not None and t_rec.summary is not None and not precision:
            diffs.append(_compare_summary_records(name, ordinal, b_rec.summary, t_rec.summary, atol=atol, rtol=rtol))
        else:
            raise ValueError(f"Trace record {name!r} has mismatched baseline and target representations or is a summary in precision mode.")

    diverged = [d for d in diffs if d.status != "ok"]
    first = diverged[0] if diverged else None
    finite_deltas = [d.max_delta for d in diffs if d.max_delta is not None]
    return TraceCompareReport(
        schema="mindie-trace-compare/1", status="diverged" if diverged else "ok",
        baseline_path=str(baseline.path), target_path=str(target.path),
        baseline_bytes=base_bytes, target_bytes=tgt_bytes,
        total_compared=sum(d.status in {"ok", "diverged"} for d in diffs), diverged_count=len(diverged),
        first_divergent_name=first.name if first else None, first_divergent_issue=first.numeric_issue if first else "none",
        max_delta=max(finite_deltas) if finite_deltas else None,
        median_delta=statistics.median(finite_deltas) if finite_deltas else None,
        missing_in_baseline=tuple(d.name for d in diffs if d.status == "missing_in_baseline"),
        missing_in_target=tuple(d.name for d in diffs if d.status == "missing_in_target"),
        diffs=tuple(diffs),
    )


def summarize_watch_json(
    records_path: Path | str,
    *,
    latch: bool = False,
    root: Path | str | None = None,
    max_bytes: int = MAX_TRACE_BYTES,
) -> WatchSummaryReport:
    """Summarize watch-ring JSON records with a strict <=50 MiB single-read cap."""
    raw, nbytes = _read_bounded_json(records_path, root=root, max_bytes=max_bytes)
    records = list(_normalize_trace_records(raw))
    if not records:
        raise ValueError("Watch input contains no observation records.")

    nonfinite_count = 0
    first_bad_name: str | None = None
    first_bad_step: int | None = None
    first_bad_issue: NumericIssueKind = "none"

    for name, ordinal, rec in records:
        vals = _extract_values(rec)
        nan_flag, inf_flag = rec.get("has_nan"), rec.get("has_inf")
        if not vals and (type(nan_flag) is not bool or type(inf_flag) is not bool):
            raise ValueError(
                f"Invalid watch record {name!r} ordinal {ordinal}: "
                "expected boolean has_nan and has_inf flags or a valid value vector."
            )
        has_nan = nan_flag is True or (vals is not None and any(math.isnan(v) for v in vals))
        has_inf = inf_flag is True or (vals is not None and any(math.isinf(v) for v in vals))
        if latch and first_bad_name is not None:
            continue
        issue: NumericIssueKind = (
            "target_nan" if has_nan else ("target_inf" if has_inf else "none")
        )
        if issue != "none":
            nonfinite_count += 1
            if first_bad_name is None:
                first_bad_name = name
                step_val = rec.get("step")
                first_bad_step = (
                    step_val
                    if isinstance(step_val, int) and not isinstance(step_val, bool)
                    else ordinal
                )
                first_bad_issue = issue

    return WatchSummaryReport(
        schema="mindie-watch-summary/1",
        source_path=str(records_path),
        bytes_read=nbytes,
        total_records=len(records),
        nonfinite_records=nonfinite_count,
        first_bad_name=first_bad_name,
        first_bad_step=first_bad_step,
        first_bad_issue=first_bad_issue,
        latched=latch and first_bad_name is not None,
    )
