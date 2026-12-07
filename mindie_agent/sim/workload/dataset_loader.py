# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Load sealed workload profiles and admit bounded token-count datasets."""
from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import fmean, pvariance
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

from mindie_agent.sim.ir.workload_distribution import (
    PrefixLevelSpec,
    PrefixWorkingSetSpec,
    SessionTurnTemplate,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload_validation import (
    _request_int,
    _request_number,
    validate_workload_distribution,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.json_wire import PlainJsonValue

_BUILTINS = ("agentx", "sharegpt", "reasoning_r1", "code_agent", "long_context_rag")
_MAX_DATASET_BYTES = 8 * 1024 * 1024
_MIN_P99_ROWS = 1000
_SKIP_INVALID_PERCENT = 1
_TOKEN_FIELDS = frozenset({"isl_tokens", "osl_tokens", "prefix_tokens"})
_DATASET_FIELDS = _TOKEN_FIELDS | {"arrival_delta_ms", "prefix_block_hashes"}
_ERROR = "SIM_WORKLOAD_DATASET_REJECTED"


@dataclass(frozen=True, slots=True)
class DatasetRow:
    """One accepted token-count observation in original arrival order."""

    isl_tokens: int
    osl_tokens: int
    prefix_tokens: int | None
    arrival_delta_ms: float
    prefix_block_hashes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetIngressReport:
    accepted: int
    rejected: int
    outliers: int
    discard_ratio: float
    error_code_counts: tuple[tuple[str, int], ...]
    insufficient_p99_support: bool
    rows: tuple[DatasetRow, ...]


def _quantiles(values: list[tuple[int, float]]) -> tuple[int, int, int]:
    ordered = sorted(values)
    thresholds = (.5, .9, .99)
    quantiles: list[int] = []
    mass = 0.0
    for tokens, weight in ordered:
        mass += weight
        while len(quantiles) < len(thresholds) and mass >= thresholds[len(quantiles)] - 1e-12:
            quantiles.append(tokens)
    p50, p90, p99 = quantiles
    return p50, p90, p99


class _BuiltinTurn(TypedDict):
    turn_index: int
    isl_new_tokens: int
    osl_tokens: int
    inter_turn_gap_ms: NotRequired[float]
    event_kind: NotRequired[Literal["request", "tool_return", "fork", "compact", "cancel", "preempt"]]
    shared_prefix_group: NotRequired[str]


class _BuiltinPrefixLevel(TypedDict):
    level_id: str
    token_length: int
    cardinality_m: int
    zipf_s: NotRequired[float]
    reuse_scope: NotRequired[Literal["global", "tenant", "session"]]


class _BuiltinPrefix(TypedDict, total=False):
    tree_levels: list[_BuiltinPrefixLevel]


class _BuiltinBucketFields(TypedDict):
    bucket_id: str
    weight: float
    history_policy: NotRequired[Literal["append", "sliding_window", "reset"]]
    max_history_tokens: NotRequired[int | Literal["unbounded"]]
    arrival_delta_ms: NotRequired[float]
    arrival_batch_size: NotRequired[int]
    arrival_batch_id: NotRequired[str]
    speculative_accept_probs: NotRequired[tuple[float, ...]]
    expert_load_profile: NotRequired[tuple[float, ...]]


class _BuiltinBucket(_BuiltinBucketFields):
    session_turns: NotRequired[list[_BuiltinTurn]]
    prefix_working_set: NotRequired[_BuiltinPrefix]


class _BuiltinProfile(TypedDict):
    profile_id: str
    schema_version: str
    arrival_scv: float
    buckets: list[_BuiltinBucket]


def _builtin_bucket(raw: _BuiltinBucket) -> WorkloadQuantileBucket:
    raw_fields = raw.copy()
    prefix = raw_fields.pop("prefix_working_set", {})
    if raw_fields.get("max_history_tokens") is None:
        raw_fields.pop("max_history_tokens", None)
    turns = tuple(SessionTurnTemplate(**turn) for turn in raw_fields.pop("session_turns"))
    fields: _BuiltinBucketFields = raw_fields
    return WorkloadQuantileBucket(
        **fields,
        session_turns=turns,
        prefix_working_set=PrefixWorkingSetSpec(
            tuple(PrefixLevelSpec(**level) for level in prefix.get("tree_levels", ())),
        ),
    )


def _builtin_prompt_lengths(bucket: WorkloadQuantileBucket) -> Iterator[int]:
    prompt = previous_output = 0
    for turn in bucket.session_turns:
        prompt = turn.isl_new_tokens if bucket.history_policy == "reset" else (
            prompt + previous_output + turn.isl_new_tokens
        )
        if bucket.max_history_tokens != "unbounded":
            prompt = min(prompt, bucket.max_history_tokens)
        yield prompt
        previous_output = turn.osl_tokens


class _ProfileLoader(Protocol):
    def __call__(self, profile_id: str = "agentx") -> WorkloadDistributionSpec: ...


_cache_profile: Callable[[_ProfileLoader], _ProfileLoader] = cache


@_cache_profile
def load_builtin_workload_profile(profile_id: str = "agentx") -> WorkloadDistributionSpec:
    """Load a packaged joint session profile (the default is agentx)."""
    if profile_id not in _BUILTINS:
        raise ModelingError(f"workload_profile_unknown:{profile_id}")
    encoded = (Path(__file__).resolve().parents[1] / "_data" / "workloads" / f"{profile_id}.json").read_bytes()
    raw: _BuiltinProfile = json.loads(encoded)
    if raw["profile_id"] != profile_id or raw["schema_version"] != "sim.workload_dist/2":
        raise ModelingError(f"workload_profile_identity_mismatch:{profile_id}")
    buckets = tuple(_builtin_bucket(bucket) for bucket in raw["buckets"])
    isl = _quantiles([
        (length, bucket.weight / len(bucket.session_turns))
        for bucket in buckets for length in _builtin_prompt_lengths(bucket)
    ])
    osl = _quantiles([
        (turn.osl_tokens, bucket.weight / len(bucket.session_turns))
        for bucket in buckets for turn in bucket.session_turns
    ])
    spec = WorkloadDistributionSpec(
        profile_id=profile_id, buckets=buckets, arrival_scv=raw["arrival_scv"],
        isl_p50=isl[0], isl_p90=isl[1], isl_p99=isl[2],
        osl_p50=osl[0], osl_p90=osl[1], osl_p99=osl[2],
        dataset_fingerprint_sha256=sha256(encoded).hexdigest(),
    )
    validate_workload_distribution(spec)
    return spec


def _dataset_numeric_field(name: str, value: PlainJsonValue) -> bool | int | float | str:
    if not isinstance(value, (int, float, str)):
        raise ModelingError(f"dataset_{name}_invalid:type={type(value).__name__}")
    return value


def _dataset_row(raw: Mapping[str, PlainJsonValue]) -> DatasetRow:
    if not {"isl_tokens", "osl_tokens"} <= raw.keys():
        raise ModelingError("required_columns")
    isl = _request_int("isl_tokens", _dataset_numeric_field("isl_tokens", raw["isl_tokens"]), minimum=1, reason="dataset")
    osl = _request_int("osl_tokens", _dataset_numeric_field("osl_tokens", raw["osl_tokens"]), reason="dataset")
    prefix = (_request_int("prefix_tokens", _dataset_numeric_field("prefix_tokens", raw["prefix_tokens"]), reason="dataset")
              if "prefix_tokens" in raw else None)
    if prefix is not None and prefix > isl:
        raise ModelingError("prefix_exceeds_isl")
    delta = _request_number("arrival_delta_ms", _dataset_numeric_field("arrival_delta_ms", raw.get("arrival_delta_ms", 0)), reason="dataset")
    hashes = raw.get("prefix_block_hashes", [])
    block_hashes: list[str] = []
    if not isinstance(hashes, list):
        raise ModelingError("prefix_block_hashes_invalid")
    for item in hashes:
        if not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdef" for c in item):
            raise ModelingError("prefix_block_hashes_invalid")
        block_hashes.append(item)
    return DatasetRow(isl, osl, prefix, delta, tuple(block_hashes))


def _csv_records(stream: StringIO) -> Iterator[tuple[int, dict[str, str]]]:
    reader = csv.reader(stream, strict=True)
    columns = next(reader, [])
    if len(set(columns)) != len(columns) or not {"isl_tokens", "osl_tokens"} <= set(columns):
        raise ModelingError(f"{_ERROR}:invalid_csv_header")
    for row in reader:
        yield reader.line_num, dict(zip(columns, row, strict=True)) if len(columns) == len(row) else {}


def _csv_values(raw: dict[str, str]) -> dict[str, PlainJsonValue]:
    fields = {key: value for key, value in raw.items() if key in _DATASET_FIELDS}
    values: dict[str, PlainJsonValue] = dict(fields)
    for key in _TOKEN_FIELDS & fields.keys():
        values[key] = int(fields[key])
    if "arrival_delta_ms" in fields:
        values["arrival_delta_ms"] = float(fields["arrival_delta_ms"])
    if "prefix_block_hashes" in fields:
        hashes: PlainJsonValue = json.loads(fields["prefix_block_hashes"])
        values["prefix_block_hashes"] = hashes
    return values


def _json_object(pairs: list[tuple[str, PlainJsonValue]]) -> dict[str, PlainJsonValue]:
    record: dict[str, PlainJsonValue] = {}
    for key, value in pairs:
        if key in record:
            raise ModelingError("duplicate_json_field")
        if key in _DATASET_FIELDS:
            record[key] = value
    return record


def _admit_rows(content: str, *, is_csv: bool, skip_invalid: bool) -> tuple[list[DatasetRow], Counter[str]]:
    stream = StringIO(content, newline="")
    records = _csv_records(stream) if is_csv else enumerate(stream, 1)
    rows: list[DatasetRow] = []
    errors: Counter[str] = Counter()
    try:
        for line, raw in records:
            if isinstance(raw, str) and not raw.strip():
                continue
            try:
                if isinstance(raw, str):
                    decoded: PlainJsonValue = json.loads(raw, object_pairs_hook=_json_object)
                    if not isinstance(decoded, dict):
                        raise ModelingError("row_requires_object")
                    values = decoded
                else:
                    values = _csv_values(raw)
                rows.append(_dataset_row(values))
            except ModelingError as exc:
                errors[exc.reason.split(":", 1)[0]] += 1
            except (ValueError, RecursionError):
                errors["invalid_row_encoding"] += 1
            else:
                continue
            if not skip_invalid:
                raise ModelingError(f"{_ERROR}:invalid_row:line={line}")
    except csv.Error:
        raise ModelingError(f"{_ERROR}:malformed_csv") from None
    return rows, errors


def load_user_workload_dataset(
    path: str | Path, *, skip_invalid: bool = False,
) -> tuple[WorkloadDistributionSpec, DatasetIngressReport]:
    """Admit ordered JSONL/CSV rows with token counts and optional millisecond deltas."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in {".csv", ".jsonl"}:
        raise ModelingError(f"{_ERROR}:expected_csv_or_jsonl")
    try:
        with source.open("rb") as stream:
            encoded = stream.read(_MAX_DATASET_BYTES + 1)
    except TimeoutError:
        raise
    except OSError:
        raise ModelingError(f"{_ERROR}:read_failed") from None
    if len(encoded) > _MAX_DATASET_BYTES:
        raise ModelingError(f"{_ERROR}:byte_limit_exceeded")
    try:
        content = encoded.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ModelingError(f"{_ERROR}:utf8_required") from None
    rows, errors = _admit_rows(content, is_csv=suffix == ".csv", skip_invalid=skip_invalid)
    accepted, rejected = len(rows), errors.total()
    if not accepted or 100 * rejected > _SKIP_INVALID_PERCENT * (accepted + rejected):
        raise ModelingError(f"{_ERROR}:accepted={accepted}:rejected={rejected}")
    weight = 1 / accepted
    isl = _quantiles([(row.isl_tokens, weight) for row in rows])
    osl = _quantiles([(row.osl_tokens, weight) for row in rows])
    arrivals = [row.arrival_delta_ms for row in rows]
    max_gap = max(arrivals)
    normalized_gaps = [gap / max_gap for gap in arrivals] if max_gap else []
    mean_gap = fmean(normalized_gaps) if normalized_gaps else 0.0
    fingerprint = sha256(encoded).hexdigest()
    spec = WorkloadDistributionSpec(
        source_kind="user_dataset", profile_id="custom", ordered_trace_ref=f"sha256:{fingerprint}",
        dataset_fingerprint_sha256=fingerprint, admission_policy="reject",
        isl_p50=isl[0], isl_p90=isl[1], isl_p99=isl[2],
        osl_p50=osl[0], osl_p90=osl[1], osl_p99=osl[2],
        arrival_scv=pvariance(gap / mean_gap for gap in normalized_gaps) if mean_gap else 0.0,
        buckets=tuple(
            WorkloadQuantileBucket(
                bucket_id=str(index), weight=weight,
                session_turns=(SessionTurnTemplate(0, row.isl_tokens, row.osl_tokens),),
                arrival_delta_ms=row.arrival_delta_ms,
                prefix_working_set=PrefixWorkingSetSpec(reuse_assumption="explicit_trace_prefix_tokens")
                if row.prefix_tokens is not None and not row.prefix_block_hashes else PrefixWorkingSetSpec(),
            )
            for index, row in enumerate(rows)
        ),
    )
    validate_workload_distribution(spec)
    return spec, DatasetIngressReport(
        accepted, rejected, sum(row.isl_tokens > isl[2] or row.osl_tokens > osl[2] for row in rows),
        rejected / (accepted + rejected), tuple(sorted(errors.items())), accepted < _MIN_P99_ROWS,
        tuple(rows),
    )
