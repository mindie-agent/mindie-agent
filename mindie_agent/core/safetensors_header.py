# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 stdlib-only 8-byte zero-weight-I/O safetensors header parser.

[Role] Pure leaf primitive reading only the 8-byte header length prefix and JSON header.
[Invariants]
- Zero internal core imports, zero torch/safetensors dependencies.
- Never reads weight payload bytes beyond 8 + header_bytes.
- Enforces max_header_bytes (default 64 MiB) and validates tensor offset bounds against file size.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import cast

__all__ = (
    "SafetensorsHeaderInfo",
    "TensorMeta",
    "read_safetensors_header",
)


@dataclass(frozen=True, slots=True)
class TensorMeta:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


@dataclass(frozen=True, slots=True)
class SafetensorsHeaderInfo:
    path: str
    header_bytes: int
    file_bytes: int
    metadata: tuple[tuple[str, str], ...]
    tensors: tuple[TensorMeta, ...]
    total_tensor_bytes: int


def _parse_int_not_bool(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {field_name}, got {type(value).__name__}")
    return value


def read_safetensors_header(
    path: Path | str,
    *,
    max_header_bytes: int = 64 * 1024 * 1024,
) -> SafetensorsHeaderInfo:
    """Parse a .safetensors header reading only 8 + header_bytes (zero weight I/O)."""
    if max_header_bytes <= 0:
        raise ValueError(f"max_header_bytes must be > 0, got {max_header_bytes}")

    file_path = Path(path)
    with open(file_path, "rb") as fh:
        file_bytes = os.fstat(fh.fileno()).st_size
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError(f"Truncated safetensors file (expected 8-byte prefix): {file_path}")
        (header_len,) = cast(tuple[int], struct.unpack("<Q", prefix))
        if header_len == 0:
            raise ValueError(f"Invalid safetensors header length 0: {file_path}")
        if header_len > max_header_bytes:
            raise ValueError(
                f"Safetensors header length {header_len} exceeds max_header_bytes "
                f"{max_header_bytes}: {file_path}"
            )
        if 8 + header_len > file_bytes:
            raise ValueError(
                f"Safetensors header length {header_len} exceeds file size {file_bytes}: {file_path}"
            )
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(
                f"Truncated safetensors header (read {len(raw_header)} of {header_len} bytes): "
                f"{file_path}"
            )

    try:
        parsed: object = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON safetensors header in {file_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {file_path}")
    header = cast(dict[str, object], parsed)

    metadata_items: list[tuple[str, str]] = []
    raw_meta = header.get("__metadata__")
    if raw_meta is not None:
        if not isinstance(raw_meta, dict):
            raise ValueError(f"__metadata__ must be a JSON object: {file_path}")
        for k, v in cast(dict[str, object], raw_meta).items():
            metadata_items.append((str(k), str(v)))

    data_region_bytes = file_bytes - (8 + header_len)
    tensors: list[TensorMeta] = []
    total_tensor_bytes = 0

    for name, raw_entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Tensor entry {name!r} must be a JSON object: {file_path}")
        entry = cast(dict[str, object], raw_entry)
        dtype = entry.get("dtype")
        raw_shape = entry.get("shape")
        raw_offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"Tensor {name!r} has invalid dtype: {dtype!r}")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Tensor {name!r} shape must be a list")
        shape = tuple(_parse_int_not_bool(dim, f"{name}.shape") for dim in cast(list[object], raw_shape))
        if any(dim < 0 for dim in shape):
            raise ValueError(f"Tensor {name!r} contains negative dimension in shape {shape}")
        if not isinstance(raw_offsets, list) or len(cast(list[object], raw_offsets)) != 2:
            raise ValueError(f"Tensor {name!r} data_offsets must be a 2-element list")
        offsets = cast(list[object], raw_offsets)
        start = _parse_int_not_bool(offsets[0], f"{name}.data_offsets[0]")
        end = _parse_int_not_bool(offsets[1], f"{name}.data_offsets[1]")
        if start < 0 or end < start or end > data_region_bytes:
            raise ValueError(
                f"Tensor {name!r} data_offsets {(start, end)} out of bounds "
                f"(data region {data_region_bytes} bytes): {file_path}"
            )
        tensors.append(
            TensorMeta(
                name=str(name),
                dtype=dtype,
                shape=shape,
                data_offsets=(start, end),
            )
        )
        total_tensor_bytes += end - start

    return SafetensorsHeaderInfo(
        path=str(file_path),
        header_bytes=header_len,
        file_bytes=file_bytes,
        metadata=tuple(metadata_items),
        tensors=tuple(tensors),
        total_tensor_bytes=total_tensor_bytes,
    )
