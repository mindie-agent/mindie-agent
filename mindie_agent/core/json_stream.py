# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded JSON and JSONL readers for public wire ingress."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import BinaryIO, Literal

from mindie_agent.contracts.errors import CodecError

MAX_JSONL_BYTES = 512 << 20
MAX_JSONL_ROW_BYTES = 4 << 20


def iter_records(
    source: BinaryIO,
    *,
    max_bytes: int = MAX_JSONL_BYTES,
    max_row_bytes: int = MAX_JSONL_ROW_BYTES,
) -> Iterator[bytes]:
    for record in iter_binary_jsonl_records(
        source, max_bytes=max_bytes, max_row_bytes=max_row_bytes, require_newline=False,
    ):
        yield record.raw


@dataclass(frozen=True, slots=True)
class JsonlRecord:
    offset: int
    raw: bytes


def iter_binary_jsonl_records(
    source: BinaryIO,
    *,
    max_bytes: int = MAX_JSONL_BYTES,
    max_row_bytes: int = MAX_JSONL_ROW_BYTES,
    start_offset: int = 0,
    require_newline: bool = True,
    on_invalid: Callable[[int, Literal["blank", "torn"]], None] | None = None,
) -> Iterator[JsonlRecord]:
    """Yield bounded nonblank rows with byte offsets and optional framing diagnostics."""
    if max_bytes < 0 or max_row_bytes < 1 or start_offset < 0:
        raise ValueError("Invalid JSONL byte limit or start offset")
    offset = start_offset
    remaining = max_bytes
    while row := source.readline(min(remaining, max_row_bytes) + 1):
        if len(row) > remaining or len(row) > max_row_bytes:
            raise CodecError("$", "wire_size")
        if require_newline and not row.endswith(b"\n"):
            if on_invalid is None:
                raise CodecError("$", "torn_jsonl_record")
            on_invalid(offset, "torn")
        elif row.strip():
            yield JsonlRecord(offset, row)
        elif on_invalid is not None:
            on_invalid(offset, "blank")
        offset += len(row)
        remaining -= len(row)
