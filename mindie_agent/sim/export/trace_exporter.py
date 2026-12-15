# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stream a sealed Ascend trace and publish its verified ledger sidecar."""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import IO, TypedDict, TypeGuard

from mindie_agent.sim.export.trace_projection import (
    _LEDGER_CLOSE,
    _LEDGER_HEADER_KEY,
    _LEDGER_RECORD_KEY,
    _ledger_filename,
    _ledger_header,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import ArtifactDescriptor
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.schema.report import TraceExportSummary, TraceProjection
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger

_TRACE_MAX_BYTES = 25_000_000
_HEADER_PREFIX = f'{{"{_LEDGER_HEADER_KEY}":'.encode()
_RECORD_PREFIX = f'{{"{_LEDGER_RECORD_KEY}":'.encode()


@contextmanager
def _atomic_output(target: Path) -> Iterator[IO[bytes]]:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            yield handle.file
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _chunk_lines(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Read private records from the same LF-delimited chunks as trace events."""
    tail = b""
    for chunk in chunks:
        *lines, tail = (tail + chunk).split(b"\n")
        for line in lines:
            yield line + b"\n"
    if tail:
        yield tail


def _ledger_records(lines: Iterator[bytes], sidecar: IO[bytes], schema: str) -> tuple[str, int, bytes]:
    header = _ledger_header(schema)
    digest = sha256(header)
    sidecar.write(header)
    for count, line in enumerate(lines):
        if not line.startswith(_RECORD_PREFIX):
            sidecar.write(_LEDGER_CLOSE)
            digest.update(_LEDGER_CLOSE)
            return digest.hexdigest(), count, line
        if not line.endswith(b"}},\n"):
            raise ValueError("invalid non-kernel ledger record frame")
        row = line[len(_RECORD_PREFIX):-3]
        if count:
            row = b",\n" + row
        sidecar.write(row)
        digest.update(row)
    raise ValueError("trace metadata missing after non-kernel ledger records")


def _write_trace(handle: IO[bytes], chunks: Iterator[bytes]) -> int:
    size = 0
    for chunk in chunks:
        size += len(chunk)
        if size >= _TRACE_MAX_BYTES:
            raise ValueError("trace_view.json must be smaller than 25 MB")
        handle.write(chunk)
    return size


class _LedgerReference(TypedDict):
    role: str
    sha256: str
    rel_path: str
    schema: str
    bytes_written: int


def _is_ledger_reference(value: PlainJsonValue) -> TypeGuard[_LedgerReference]:
    return (
        isinstance(value, dict)
        and all(isinstance(value.get(key), str) for key in ("role", "sha256", "rel_path", "schema"))
        and isinstance(value.get("bytes_written"), int)
    )


def _json_record(line: bytes) -> dict[str, PlainJsonValue]:
    value: PlainJsonValue = json.loads(line.removesuffix(b",\n"))
    if not isinstance(value, dict):
        raise ValueError("expected a trace record")
    return value


def _ledger_reference(line: bytes) -> _LedgerReference:
    ref = _json_record(line)[_LEDGER_HEADER_KEY]
    if not _is_ledger_reference(ref):
        raise ValueError("invalid non-kernel ledger reference")
    return ref


def _write_trace_and_ledger(
    handle: IO[bytes], target: Path, opening: bytes, lines: Iterator[bytes],
) -> tuple[int, int]:
    ref = _ledger_reference(next(lines))
    expected = ref["sha256"]
    if (ref["role"] != "non_kernel_ledger_json" or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
            or ref["rel_path"] != _ledger_filename(expected) or ref["rel_path"] == target.name):
        raise ValueError("invalid non-kernel ledger reference")
    with _atomic_output(target.with_name(ref["rel_path"])) as sidecar:
        digest, count, metadata = _ledger_records(lines, sidecar, ref["schema"])
        if (digest != expected or sidecar.tell() != ref["bytes_written"]):
            raise ValueError("non-kernel ledger digest or size mismatch")
        root = _json_record(metadata)
        if (root["name"] != "mindie_sim_run_metadata" or not isinstance(args := root["args"], dict)
                or args["non_kernel_ledger_ref"] != ref
                or not isinstance(summary := args["non_kernel_ledger_summary"], dict)
                or summary["record_count"] != count):
            raise ValueError("trace metadata disagrees with sealed non-kernel ledger")
        size = _write_trace(handle, _trace_lines(opening, metadata, lines))
    return size, count + 1


def _trace_lines(opening: bytes, metadata: bytes, lines: Iterator[bytes]) -> Iterator[bytes]:
    yield opening
    yield metadata
    yield from lines


def trace_ledger_artifact(projection: TraceProjection, output_path: Path) -> ArtifactDescriptor | None:
    """Describe the digest-addressed sidecar reserved by the sealed trace."""
    chunks = projection.chunks
    if len(chunks) < 2 or not chunks[1].startswith(_HEADER_PREFIX):
        return None
    ref = _ledger_reference(next(_chunk_lines(iter(chunks[1:]))))
    name = ref["rel_path"]
    return ArtifactDescriptor(
        "non_kernel_ledger_json", "neutral", str(output_path.with_name(name)), name,
        f"sha256:{ref['sha256']}", ref["schema"], ref["bytes_written"], ref["sha256"],
    )


def export_msprof_trace(projection: TraceProjection, output_path: str | Path) -> TraceExportSummary:
    """Publish referenced ledger content before atomically publishing the trace."""
    if not str(output_path):
        raise ValueError("export_msprof_trace_requires_output_path")
    if projection.ledger_sha256 != load_five_tuple_ledger().ledger_sha256:
        raise ModelingError("export_receipt_admission_mismatch:ledger_sha256")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    chunks = projection.chunks
    internal_events = 0
    with _atomic_output(target) as handle:
        if len(chunks) >= 2 and chunks[1].startswith(_HEADER_PREFIX):
            size, internal_events = _write_trace_and_ledger(handle, target, chunks[0], _chunk_lines(iter(chunks[1:])))
        else:
            size = _write_trace(handle, iter(chunks))
    return replace(projection.summary, output_path=str(target), bytes_written=size,
                   total_events=projection.summary.total_events - internal_events)
