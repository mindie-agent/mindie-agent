# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit request/workload value contracts before hashing or coercion.

[Role]
  Validate one request or workload snapshot without reflection: exact scalar
  types, finite times, non-negative counts, media/prefix consistency, unique
  hashable ids and immutable sequence snapshots.

[Invariants]
  * ``prompt_tokens``/``output_tokens`` are at least one; the remaining counts
    are non-negative and bounded to finite binary64 arithmetic.
  * ``arrival_ms``/``gap_ms`` are finite non-negative numbers returned as
    floats; booleans and numeric strings never coerce.
  * ``prefix_tokens`` and ``media_tokens`` never exceed ``prompt_tokens``;
    ``text_prompt_tokens`` plus media must equal the prompt when declared.
  * Request ids are nonempty, hashable and unique inside one workload.
  * The returned request/metadata sequences are fresh tuples.

[Timeouts & Locks]
  Pure bounded in-memory validation; no I/O, locks or device work.

[Side-Effect Policy]
  Never mutates the supplied record; returns normalized immutable snapshots.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, TypeVar

from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.ir.workload_distribution import (
    PrefixWorkingSetSpec,
    SessionTurnTemplate,
    WorkloadDistributionSpec,
)
from mindie_agent.sim.schema.common import ModelingError

T = TypeVar("T")
_MAX_NUMBER = (1 << 1024) - (1 << 971)

_METADATA_PAIR_SIZE = 2


def _request_int(name: str, value: JsonValue, *, minimum: int = 0, reason: str = "workload") -> int:
    """Require one exact bounded integer and return it without coercion."""
    if type(value) is not int or value < minimum or abs(value) > _MAX_NUMBER:
        raise ModelingError(
            f"{reason}_{name}_invalid:type={type(value).__name__}")
    return value


def _request_number(name: str, value: JsonValue, *, minimum: float = 0.0, reason: str = "workload") -> float:
    """Require one finite non-negative number, returned as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(
            f"{reason}_{name}_invalid:type={type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as error:
        raise ModelingError(f"{reason}_{name}_invalid:overflow") from error
    if not math.isfinite(number) or number < minimum:
        raise ModelingError(f"{reason}_{name}_invalid:type={type(value).__name__}")
    return number


def _validate_request_id(request_id: JsonValue) -> None:
    if not isinstance(request_id, str):
        raise ModelingError(
            f"workload_request_id_invalid:type={type(request_id).__name__}")
    if not request_id.strip():
        raise ModelingError("workload.request_id_invalid:empty")
    try:
        hash(request_id)
    except TypeError as error:
        raise ModelingError("workload.request_id_invalid:unhashable") from error


def _validate_request_flags(media_encoded: JsonValue, prefix_cache_key: JsonValue) -> None:
    if type(media_encoded) is not bool:
        raise ModelingError(
            f"workload_media_encoded_invalid:type={type(media_encoded).__name__}")
    if type(prefix_cache_key) is not str:
        raise ModelingError(
            f"workload_prefix_cache_key_invalid:type={type(prefix_cache_key).__name__}")


class _RequestLike(Protocol):
    @property
    def request_id(self) -> str: ...

    @property
    def prompt_tokens(self) -> int: ...

    @property
    def output_tokens(self) -> int: ...

    @property
    def prefix_tokens(self) -> int: ...

    @property
    def priority(self) -> int: ...

    @property
    def text_prompt_tokens(self) -> int: ...

    @property
    def media_tokens(self) -> int: ...

    @property
    def chain_id(self) -> int: ...

    @property
    def media_encoded(self) -> bool: ...

    @property
    def prefix_cache_key(self) -> str: ...

    @property
    def arrival_ms(self) -> float: ...

    @property
    def gap_ms(self) -> float: ...


_ReqT = TypeVar("_ReqT", bound=_RequestLike)
_ReqT_co = TypeVar("_ReqT_co", bound=_RequestLike, covariant=True)


class _WorkloadLike(Protocol[_ReqT_co]):
    @property
    def requests(self) -> Sequence[_ReqT_co]: ...

    @property
    def synthetic(self) -> bool: ...

    @property
    def metadata(self) -> Sequence[tuple[str, str]]: ...


def _validate_request(value: _RequestLike) -> tuple[float, float]:
    """Validate one request before numerical use or hashing."""
    _validate_request_id(value.request_id)
    for name, count, minimum in (
        ("prompt_tokens", value.prompt_tokens, 1), ("output_tokens", value.output_tokens, 1),
        ("prefix_tokens", value.prefix_tokens, 0), ("priority", value.priority, 0),
        ("text_prompt_tokens", value.text_prompt_tokens, 0), ("media_tokens", value.media_tokens, 0),
        ("chain_id", value.chain_id, 0),
    ):
        _request_int(name, count, minimum=minimum)
    _validate_request_flags(value.media_encoded, value.prefix_cache_key)
    times = (_request_number("arrival_ms", value.arrival_ms), _request_number("gap_ms", value.gap_ms))
    if value.prefix_tokens > value.prompt_tokens:
        raise ModelingError("workload.prefix_exceeds_prompt")
    if value.media_tokens > value.prompt_tokens:
        raise ModelingError("workload.media_exceeds_prompt")
    if (value.text_prompt_tokens > 0
            and value.text_prompt_tokens + value.media_tokens != value.prompt_tokens):
        raise ModelingError("workload.text_media_prompt_mismatch")
    return times


def _sequence_snapshot(values: Sequence[T], reason: str) -> tuple[T, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ModelingError(reason)
    return tuple(values)


def _validate_workload(
    value: _WorkloadLike[_ReqT], request_type: type[_ReqT],
) -> tuple[tuple[_ReqT, ...], tuple[tuple[str, str], ...]]:
    """Validate before hashing ids; snapshot public sequence inputs immutably."""
    requests = _sequence_snapshot(value.requests, "workload.requests_invalid")
    if not requests or any(not isinstance(item, request_type) for item in requests):
        raise ModelingError("workload.requests_invalid")
    for request in requests:
        _validate_request(request)
    if type(value.synthetic) is not bool:
        raise ModelingError("workload.synthetic_invalid")
    ids = [request.request_id for request in requests]
    try:
        unique = set(ids)
    except TypeError as error:
        raise ModelingError("workload.request_id_invalid:unhashable") from error
    if len(ids) != len(unique):
        raise ModelingError("workload.request_id_duplicate")
    pairs: list[tuple[str, str]] = []
    for pair in _sequence_snapshot(value.metadata, "workload.metadata_invalid"):
        entries = _sequence_snapshot(pair, "workload.metadata_invalid")
        if len(entries) != _METADATA_PAIR_SIZE or any(not isinstance(item, str) for item in entries):
            raise ModelingError("workload.metadata_invalid")
        pairs.append((entries[0], entries[1]))
    return requests, tuple(pairs)


def validate_session_turn(turn: SessionTurnTemplate) -> None:
    if min(turn.turn_index, turn.isl_new_tokens, turn.osl_tokens) < 0:
        raise ModelingError("workload_turn_counts_must_be_nonnegative")
    if not math.isfinite(turn.inter_turn_gap_ms) or turn.inter_turn_gap_ms < 0:
        raise ModelingError("workload_inter_turn_gap_must_be_finite_and_nonnegative")


def validate_prefix_working_set(prefix: PrefixWorkingSetSpec) -> None:
    ids: set[str] = set()
    for level in prefix.tree_levels:
        if not level.level_id.strip() or level.level_id in ids:
            raise ModelingError("workload_prefix_level_ids_must_be_nonempty_and_unique")
        ids.add(level.level_id)
        if level.token_length < 1 or level.cardinality_m < 1:
            raise ModelingError("workload_prefix_length_and_cardinality_must_be_positive")
        if not math.isfinite(level.zipf_s) or level.zipf_s < 0:
            raise ModelingError("workload_prefix_zipf_s_must_be_finite_and_nonnegative")


def validate_workload_distribution(workload: WorkloadDistributionSpec) -> None:
    """Validate the nested sampler descriptors after L0 validates probability mass."""
    ids: set[str] = set()
    for bucket in workload.buckets:
        if not bucket.bucket_id.strip() or bucket.bucket_id in ids:
            raise ModelingError("workload_bucket_ids_must_be_nonempty_and_unique")
        ids.add(bucket.bucket_id)
        if bucket.arrival_batch_size < 1:
            raise ModelingError("workload_arrival_batch_size_must_be_positive")
        if not math.isfinite(bucket.arrival_delta_ms) or bucket.arrival_delta_ms < 0:
            raise ModelingError("workload_arrival_delta_must_be_finite_and_nonnegative")
        if bucket.history_policy == "sliding_window" and (
            bucket.max_history_tokens == "unbounded" or bucket.max_history_tokens < 1
        ):
            raise ModelingError("workload_sliding_window_requires_positive_max_history_tokens")
        for index, turn in enumerate(bucket.session_turns):
            validate_session_turn(turn)
            if turn.turn_index != index:
                raise ModelingError("workload_turn_indices_must_be_contiguous_from_zero")
        validate_prefix_working_set(bucket.prefix_working_set)
        if any(not 0.0 <= prob <= 1.0 for prob in bucket.speculative_accept_probs):
            raise ModelingError("workload_speculative_accept_probs_must_be_in_0_1")
        if any(not math.isfinite(load) or load < 0 for load in bucket.expert_load_profile):
            raise ModelingError("workload_expert_load_must_be_finite_and_nonnegative")
    if not (0 <= workload.isl_p50 <= workload.isl_p90 <= workload.isl_p99
            and 0 <= workload.osl_p50 <= workload.osl_p90 <= workload.osl_p99):
        raise ModelingError("workload_quantiles_must_be_nonnegative_and_ordered")


__all__ = [
    "_request_int", "_validate_request", "_validate_workload",
    "validate_prefix_working_set", "validate_session_turn", "validate_workload_distribution",
]
