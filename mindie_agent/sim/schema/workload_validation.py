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

from collections.abc import Sequence
import math
from typing import Any

from mindie_agent.sim.schema.common import ModelingError

_MAX_NUMBER = (1 << 1024) - (1 << 971)

_METADATA_PAIR_SIZE = 2


def _request_int(name, value, *, minimum=0, reason="workload"):
    """Require one exact bounded integer and return it without coercion."""
    if type(value) is not int or value < minimum or abs(value) > _MAX_NUMBER:
        raise ModelingError(
            f"{reason}_{name}_invalid:type={type(value).__name__}")
    return value


def _request_number(name, value, *, minimum=0.0, reason="workload"):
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


def _validate_request(value):
    """One explicit request contract for construction and raw consumers."""
    request_id = getattr(value, "request_id", None)
    if not isinstance(request_id, str):
        raise ModelingError(
            f"workload_request_id_invalid:type={type(request_id).__name__}")
    if not request_id.strip():
        raise ModelingError("workload.request_id_invalid:empty")
    try:
        hash(request_id)
    except TypeError as error:
        raise ModelingError("workload.request_id_invalid:unhashable") from error
    for name, minimum in (
            ("prompt_tokens", 1), ("output_tokens", 1),
            ("prefix_tokens", 0), ("priority", 0),
            ("text_prompt_tokens", 0), ("media_tokens", 0),
            ("chain_id", 0)):
        _request_int(name, getattr(value, name, None), minimum=minimum)
    media_encoded = getattr(value, "media_encoded", None)
    if type(media_encoded) is not bool:
        raise ModelingError(
            f"workload_media_encoded_invalid:type={type(media_encoded).__name__}")
    prefix_cache_key = getattr(value, "prefix_cache_key", None)
    if type(prefix_cache_key) is not str:
        raise ModelingError(
            f"workload_prefix_cache_key_invalid:type={type(prefix_cache_key).__name__}")
    times = tuple(
        _request_number(name, getattr(value, name, None), reason="workload")
        for name in ("arrival_ms", "gap_ms"))
    if value.prefix_tokens > value.prompt_tokens:
        raise ModelingError("workload.prefix_exceeds_prompt")
    if value.media_tokens > value.prompt_tokens:
        raise ModelingError("workload.media_exceeds_prompt")
    if (value.text_prompt_tokens > 0
            and value.text_prompt_tokens + value.media_tokens != value.prompt_tokens):
        raise ModelingError("workload.text_media_prompt_mismatch")
    return times


def _validate_workload(value, request_type: type | None = None):
    """Validate before hashing ids; snapshot public sequence inputs immutably."""
    requests = getattr(value, "requests", None)
    if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes, bytearray)):
        raise ModelingError("workload.requests_invalid")
    requests = tuple(requests)
    if not requests or (
        request_type is not None and any(not isinstance(item, request_type) for item in requests)
    ):
        raise ModelingError("workload.requests_invalid")
    for request in requests:
        _validate_request(request)
    if not isinstance(getattr(value, "synthetic", None), bool):
        raise ModelingError("workload.synthetic_invalid")
    ids = [request.request_id for request in requests]
    try:
        unique = set(ids)
    except TypeError as error:
        raise ModelingError("workload.request_id_invalid:unhashable") from error
    if len(ids) != len(unique):
        raise ModelingError("workload.request_id_duplicate")
    metadata = getattr(value, "metadata", None)
    if not isinstance(metadata, Sequence) or isinstance(metadata, (str, bytes, bytearray)):
        raise ModelingError("workload.metadata_invalid")
    pairs = []
    for pair in metadata:
        if (not isinstance(pair, Sequence) or isinstance(pair, (str, bytes, bytearray))
                or len(pair) != _METADATA_PAIR_SIZE
                or any(not isinstance(item, str) for item in pair)):
            raise ModelingError("workload.metadata_invalid")
        pairs.append(tuple(pair))
    return requests, tuple(pairs)


__all__ = ["_request_int", "_validate_request", "_validate_workload"]
