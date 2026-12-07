# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Safe Capsule v2 (`mindie-capsule/2`) — strictly ZERO-Pickle verified replay archive.

[Role] Captures, verifies, inspects, and replays function/module call state using pure-stdlib
U8 Safetensors + streaming zstd/zlib compression, `pre`/`post_delta` block-level deduplication,
a strict 12-type allowlist JSON tree codec, and verify-first `SHA256SUMS` integrity checks.
[Invariants]
- STRICTLY ZERO `pickle`, `dill`, `cloudpickle`, `torch.save`, or `torch.load`.
- STRICTLY ZERO top-level `torch` / `torch_npu` imports; CPU capture/load never touches
  `torch_npu` or `get_rng_state_all()` (DEV-ZERO-CTX).
- STRICTLY ZERO `sys.setprofile` or `torch.distributed` global monkey-patching.
- `verify_capsule_checksums` ALWAYS executes BEFORE parsing `manifest.json` or any blob.
- Out-of-allowlist objects ALWAYS raise `UnsupportedContainerTypeError` (never fall back).
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] CLI `zstd` fallback (when used) runs via `core.process.run_owned` with
bounded `Deadline`; archive extraction uses `core.io.safe_extract_archive` + `try/finally`.
[Side-Effect Policy] Writes only to caller-specified capsule directory or `.mcap.tar` archive;
temporary extraction directories are always cleaned up.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import dataclasses
import hashlib
import importlib
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import time
import types
import uuid
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent.contracts.digest import parse_sha256sums
from mindie_agent.core.io import (
    atomic_write_bytes,
    safe_extract_archive,
    safe_read_bounded,
    sha256_file,
    staged_atomic_publish,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.platform import which_native
from mindie_agent.core.process import Deadline, ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.redact import (
    redact_absolute_paths,
    redact_env_assignment,
    redact_text_local,
)
from mindie_agent.core.safetensors_header import read_safetensors_header
from mindie_agent.debugger.api import (
    CapsuleBlobKind,
    CapsuleBlobRef,
    CapsuleCompression,
    CapsuleTensorEntry,
    SafeCapsuleManifest,
)
from mindie_agent.debugger.storage_graph import (
    DEFAULT_GAP_MERGE_BYTES,
    DEFAULT_MAX_SNAPSHOT_BYTES,
    MAX_TREE_DEPTH,
    ArchivedTensor,
    SnapshotBudgetExceededError,
    StorageBlockRecord,
    StorageGraph,
    compare_tensors,
    copy_u8_to_bytes_zero_copy,
    format_tree_path,
    is_tensor_like,
    lazy_import_torch,
)

__all__ = (
    "ALLOWED_TREE_NODE_TYPES",
    "CAPSULE_SCHEMA_VERSION",
    "LARGE_BYTES_BLOB_THRESHOLD",
    "MAX_ARCHIVE_UNCOMPRESSED_BYTES",
    "MAX_MANIFEST_BYTES",
    "MAX_SHA256SUMS_BYTES",
    "STREAM_CHUNK_BYTES",
    "CapsuleError",
    "CapsuleIntegrityError",
    "DistributedTraceScope",
    "LoadedCapsule",
    "MissingCompressionBackendError",
    "UnsupportedContainerTypeError",
    "decode_safe_tree",
    "encode_safe_tree",
    "inspect_capsule",
    "load_capsule",
    "read_u8_safetensors_blocks",
    "redact_capsule",
    "register_safe_dataclass",
    "replay_capsule_call",
    "resolve_compression_backend",
    "save_capsule",
    "verify_capsule_checksums",
    "write_u8_safetensors_bytes",
)

CAPSULE_SCHEMA_VERSION: Literal["mindie-capsule/2"] = "mindie-capsule/2"
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunk
LARGE_BYTES_BLOB_THRESHOLD = 64 * 1024  # Externalize raw bytes > 64 KiB out of manifest.json
MAX_SHA256SUMS_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB default hard cap
_ZSTD_CLI_TIMEOUT_S = 120.0

ALLOWED_TREE_NODE_TYPES: frozenset[str] = frozenset(
    {
        "null",
        "bool",
        "int",
        "float",
        "str",
        "bytes",
        "list",
        "tuple",
        "namedtuple",
        "dict",
        "tensor_view",
        "safe_dataclass",
    }
)

_ALLOWED_DTYPES: frozenset[str] = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "complex32",
        "complex64",
        "complex128",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    }
)

_DEVICE_RE = re.compile(r"[a-z][a-z0-9_]*(?::[0-9]+)?")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

# Explicit static registry for allowlisted safe dataclasses (ZERO dynamic module imports).
_SAFE_DATACLASS_REGISTRY: dict[str, type[Any]] = {}


class CapsuleError(RuntimeError):
    """Base error for Safe Capsule v2 operations."""

    def __init__(self, message: str, *, code: str = "capsule_error") -> None:
        self.code = code
        super().__init__(message)


class UnsupportedContainerTypeError(CapsuleError, TypeError):
    """Raised when encountering any object outside the 12-type Safe Capsule allowlist."""

    def __init__(self, *, path: str, type_name: str, detail: str = "") -> None:
        self.path = path
        self.type_name = type_name
        suffix = f" ({detail})" if detail else ""
        super().__init__(
            f"unsupported_container_type at {path}: {type_name}{suffix}",
            code="unsupported_container_type",
        )


class CapsuleIntegrityError(CapsuleError, ValueError):
    """Raised when SHA256SUMS verification, schema check, or block integrity fails."""

    def __init__(self, message: str) -> None:
        super().__init__(f"capsule_integrity_error: {message}", code="capsule_integrity_error")


class MissingCompressionBackendError(CapsuleError):
    """Raised when zstd compression/decompression is required but no zstd backend exists."""

    def __init__(self, message: str) -> None:
        super().__init__(
            f"missing_compression_backend: {message}", code="missing_compression_backend"
        )


@dataclass(frozen=True, slots=True)
class LoadedCapsule:
    """Verified Safe Capsule v2 payload loaded into memory."""

    manifest: SafeCapsuleManifest
    pre_tree: Any
    post_tree: Any | None
    pre_blocks: Mapping[str, bytes]
    post_blocks: Mapping[str, bytes]
    verified_files: tuple[str, ...]


def register_safe_dataclass(cls_key: str, cls: type[Any]) -> None:
    """Register an allowlisted dataclass under a deterministic key for Safe Capsule v2."""
    if not isinstance(cls_key, str) or not cls_key.strip():
        raise ValueError("cls_key must be a non-empty string")
    if not dataclasses.is_dataclass(cls) or not isinstance(cls, type):
        raise TypeError(f"Expected a dataclass type, got {cls!r}")
    _SAFE_DATACLASS_REGISTRY[cls_key] = cls


def _find_registered_dataclass_key(cls: type[Any]) -> str | None:
    for key, registered in _SAFE_DATACLASS_REGISTRY.items():
        if registered is cls:
            return key
    return None


class DistributedTraceScope:
    """Context-local collective tracer that NEVER monkey-patches `torch.distributed` globals."""

    def __init__(self, *, trace_distributed: bool = False, torch_mod: Any | None = None) -> None:
        self.trace_distributed = bool(trace_distributed)
        self._torch_mod = torch_mod
        self.initialized = False
        self.rank = 0
        self.world_size = 1
        self._collectives: list[str] = []

    @property
    def collectives(self) -> tuple[str, ...]:
        return tuple(self._collectives)

    def __enter__(self) -> DistributedTraceScope:
        t_mod = self._torch_mod if self._torch_mod is not None else sys.modules.get("torch")
        dist_mod = getattr(t_mod, "distributed", None) if t_mod is not None else None
        is_avail = getattr(dist_mod, "is_available", None)
        is_init = getattr(dist_mod, "is_initialized", None)
        if callable(is_avail) and is_avail() and callable(is_init) and is_init():
            self.initialized = True
            get_rank = getattr(dist_mod, "get_rank", None)
            get_world = getattr(dist_mod, "get_world_size", None)
            if callable(get_rank):
                self.rank = int(get_rank())
            if callable(get_world):
                self.world_size = int(get_world())
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> Literal[False]:
        return False

    def wrap_collective(self, op_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Return a local scoped wrapper recording collective metadata without mutating globals."""
        if not (self.trace_distributed and self.initialized):
            return fn

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self._collectives.append(str(op_name))
            return fn(*args, **kwargs)

        return _wrapped


def _probe_zstd_backend(*, allow_cli: bool = True) -> str | None:
    try:
        importlib.import_module("compression.zstd")
        return "stdlib_zstd"
    except ModuleNotFoundError:
        pass
    try:
        importlib.import_module("zstandard")
        return "zstandard"
    except ModuleNotFoundError:
        pass
    if allow_cli and which_native("zstd") is not None:
        return "cli_zstd"
    return None


def resolve_compression_backend(
    requested: Literal["auto", "zstd", "zlib", "none"] = "auto",
    *,
    allow_cli_zstd: bool = True,
) -> tuple[CapsuleCompression, str]:
    """Deterministically resolve compression mode and concrete backend implementation."""
    if requested == "none":
        return ("none", "none")
    if requested == "zlib":
        return ("zlib", "zlib")
    if requested == "zstd":
        backend = _probe_zstd_backend(allow_cli=allow_cli_zstd)
        if backend is None:
            raise MissingCompressionBackendError(
                "Requested zstd compression but neither compression.zstd, zstandard, nor native zstd CLI is available"
            )
        return ("zstd", backend)
    if requested == "auto":
        backend = _probe_zstd_backend(allow_cli=allow_cli_zstd)
        if backend is not None:
            return ("zstd", backend)
        return ("zlib", "zlib")
    raise ValueError(f"Unsupported compression mode: {requested!r}")


def _blob_suffix(compression: CapsuleCompression) -> str:
    if compression == "zstd":
        return ".safetensors.zst"
    if compression == "zlib":
        return ".safetensors.zlib"
    if compression == "none":
        return ".safetensors"
    raise ValueError(f"Unsupported compression: {compression!r}")


def write_u8_safetensors_bytes(
    blocks: Sequence[tuple[str, bytes | memoryview]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Build a pure-stdlib U8 Safetensors byte payload (0 third-party `safetensors` dep)."""
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "mindie-capsule-storage/2",
            **({str(k): str(v) for k, v in metadata.items()} if metadata else {}),
        }
    }
    offset = 0
    views: list[memoryview] = []
    for tensor_name, raw in blocks:
        mv = memoryview(raw)
        n = len(mv)
        header[str(tensor_name)] = {
            "dtype": "U8",
            "shape": [n],
            "data_offsets": [offset, offset + n],
        }
        offset += n
        views.append(mv)

    header_bytes = json.dumps(
        header, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    out = io.BytesIO()
    out.write(struct.pack("<Q", len(header_bytes)))
    out.write(header_bytes)
    for mv in views:
        for pos in range(0, len(mv), STREAM_CHUNK_BYTES):
            out.write(mv[pos : pos + STREAM_CHUNK_BYTES])
    return out.getvalue()


def _iter_u8_safetensors_chunks(
    blocks: Sequence[tuple[str, bytes | bytearray | memoryview]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> tuple[int, Iterator[bytes | memoryview]]:
    """Yield U8 Safetensors framing + chunked tensor slices with O(chunk) RAM (`PERF-024`)."""
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "mindie-capsule-storage/2",
            **({str(k): str(v) for k, v in metadata.items()} if metadata else {}),
        }
    }
    offset = 0
    views: list[memoryview] = []
    for tensor_name, raw in blocks:
        mv = memoryview(raw)
        n = len(mv)
        header[str(tensor_name)] = {
            "dtype": "U8",
            "shape": [n],
            "data_offsets": [offset, offset + n],
        }
        offset += n
        views.append(mv)

    header_bytes = json.dumps(
        header, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    total_raw_bytes = 8 + len(header_bytes) + offset

    def _gen() -> Iterator[bytes | memoryview]:
        yield struct.pack("<Q", len(header_bytes))
        yield header_bytes
        for mv in views:
            for pos in range(0, len(mv), STREAM_CHUNK_BYTES):
                yield mv[pos : pos + STREAM_CHUNK_BYTES]

    return total_raw_bytes, _gen()


def _iter_source_chunks(
    raw_source: bytes | bytearray | memoryview | Iterable[bytes | bytearray | memoryview],
) -> Iterator[bytes | memoryview]:
    if isinstance(raw_source, (bytes, bytearray, memoryview)):
        mv = memoryview(raw_source)
        for pos in range(0, len(mv), STREAM_CHUNK_BYTES):
            yield mv[pos : pos + STREAM_CHUNK_BYTES]
    else:
        for part in raw_source:
            mv = memoryview(part)
            for pos in range(0, len(mv), STREAM_CHUNK_BYTES):
                yield mv[pos : pos + STREAM_CHUNK_BYTES]


def _compress_stream_to_file(
    raw_bytes: bytes | bytearray | memoryview | Iterable[bytes | bytearray | memoryview],
    dest_path: Path,
    compression: CapsuleCompression,
    backend: str,
) -> tuple[int, str]:
    """Stream-compress `raw_bytes` into `dest_path` in O(chunk) RAM (`PERF-024`)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if compression == "zstd" and backend == "cli_zstd":
        zstd_bin = which_native("zstd")
        if zstd_bin is None:
            raise MissingCompressionBackendError("native zstd binary disappeared")
        tmp_in = dest_path.parent / f".{dest_path.name}.raw.tmp"
        tmp_out = dest_path.parent / f".{dest_path.name}.zst.tmp"
        try:
            with open(tmp_in, "wb") as fin_tmp:
                for chunk in _iter_source_chunks(raw_bytes):
                    fin_tmp.write(chunk)
            spec = ProcessSpec(
                argv=(str(zstd_bin), "-q", "-3", "-f", str(tmp_in), "-o", str(tmp_out)),
                deadline=Deadline(time.monotonic() + _ZSTD_CLI_TIMEOUT_S),
                cwd=dest_path.parent,
            )
            outcome = run_owned(spec)
            if outcome.exit_code != 0 or not tmp_out.exists():
                raise CapsuleError(
                    f"zstd CLI compression failed (exit={outcome.exit_code})",
                    code="zstd_cli_compress_failed",
                )
            with tmp_out.open("rb") as source:
                digest, size = staged_atomic_publish(dest_path, source, win32_backoff=True)
        except TimeoutError:
            raise
        except OSError as exc:
            raise CapsuleError(f"zstd CLI I/O error: {exc}", code="zstd_cli_io_error") from exc
        finally:
            for p in (tmp_in, tmp_out):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()
        return size, digest

    if compression not in ("none", "zlib", "zstd"):
        raise ValueError(f"Unsupported compression {compression!r}")
    if compression == "zstd" and backend not in ("stdlib_zstd", "zstandard"):
        raise MissingCompressionBackendError(f"Unsupported zstd backend {backend!r}")

    def write_compressed(sink: BinaryIO) -> None:
        if compression == "none":
            for chunk in _iter_source_chunks(raw_bytes):
                sink.write(chunk)
        elif compression == "zlib":
            comp = zlib.compressobj(level=6)
            for chunk in _iter_source_chunks(raw_bytes):
                out_chunk = comp.compress(chunk)
                if out_chunk:
                    sink.write(out_chunk)
            tail = comp.flush()
            if tail:
                sink.write(tail)
        elif backend == "stdlib_zstd":
            zstd_mod = importlib.import_module("compression.zstd")
            comp = zstd_mod.ZstdCompressor(level=3)
            for chunk in _iter_source_chunks(raw_bytes):
                out_chunk = comp.compress(chunk)
                if out_chunk:
                    sink.write(out_chunk)
            tail = comp.flush()
            if tail:
                sink.write(tail)
        else:  # backend == "zstandard"
            zstd_pkg = importlib.import_module("zstandard")
            cctx = zstd_pkg.ZstdCompressor(level=3)
            with cctx.stream_writer(sink, closefd=False) as writer:
                for chunk in _iter_source_chunks(raw_bytes):
                    writer.write(chunk)

    digest, size = staged_atomic_publish(dest_path, write_compressed, win32_backoff=True)
    return size, digest


def _decompress_file_to_safetensors(
    src_path: Path,
    dest_path: Path,
    compression: CapsuleCompression,
    *,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    allow_cli_zstd: bool = True,
) -> int:
    """Decompress `src_path` strictly per `compression` into `dest_path` with size cap."""
    if compression == "none":
        total = 0
        try:
            with open(src_path, "rb") as fin, open(dest_path, "wb") as fout:
                while True:
                    chunk = fin.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_uncompressed_bytes:
                        raise CapsuleIntegrityError("decompressed blob exceeds max_uncompressed_bytes")
                    fout.write(chunk)
        except TimeoutError:
            raise
        except OSError as exc:
            raise CapsuleIntegrityError(f"failed reading raw blob: {exc}") from exc
        return total

    if compression == "zlib":
        decomp = zlib.decompressobj()
        total = 0
        try:
            with open(src_path, "rb") as fin, open(dest_path, "wb") as fout:
                while True:
                    chunk = fin.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    out = decomp.decompress(chunk, max_uncompressed_bytes - total + 1)
                    total += len(out)
                    if total > max_uncompressed_bytes or decomp.unconsumed_tail:
                        raise CapsuleIntegrityError("zlib decompressed blob exceeds limit")
                    if out:
                        fout.write(out)
                tail = decomp.flush(max_uncompressed_bytes - total + 1)
                total += len(tail)
                if total > max_uncompressed_bytes:
                    raise CapsuleIntegrityError("zlib decompressed blob exceeds limit")
                if not decomp.eof or decomp.unused_data:
                    raise CapsuleIntegrityError("truncated or trailing data in zlib blob")
                if tail:
                    fout.write(tail)
        except TimeoutError:
            raise
        except zlib.error as exc:
            raise CapsuleIntegrityError(f"corrupted zlib blob: {exc}") from exc
        except OSError as exc:
            raise CapsuleIntegrityError(f"failed decompressing zlib blob: {exc}") from exc
        return total

    if compression == "zstd":
        backend = _probe_zstd_backend(allow_cli=allow_cli_zstd)
        if backend is None:
            raise MissingCompressionBackendError(
                "Capsule requires zstd decompression, but no zstd backend is available"
            )
        if backend == "stdlib_zstd":
            zstd_mod = importlib.import_module("compression.zstd")
            zstd_err = getattr(zstd_mod, "ZstdError", ValueError)
            decomp = zstd_mod.ZstdDecompressor()
            total = 0
            try:
                with open(src_path, "rb") as fin, open(dest_path, "wb") as fout:
                    while True:
                        chunk = fin.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        data_in: bytes = chunk
                        while True:
                            remaining = max_uncompressed_bytes - total + 1
                            out = decomp.decompress(data_in, max_length=remaining)
                            if out:
                                total += len(out)
                                if total > max_uncompressed_bytes:
                                    raise CapsuleIntegrityError("zstd decompressed blob exceeds limit")
                                fout.write(out)
                            if decomp.eof or getattr(decomp, "needs_input", True):
                                break
                            data_in = b""
                    while not decomp.eof:
                        remaining = max_uncompressed_bytes - total + 1
                        out = decomp.decompress(b"", max_length=remaining)
                        if not out:
                            break
                        total += len(out)
                        if total > max_uncompressed_bytes:
                            raise CapsuleIntegrityError("zstd decompressed blob exceeds limit")
                        fout.write(out)
                    if not decomp.eof or getattr(decomp, "unused_data", b""):
                        raise CapsuleIntegrityError("truncated or trailing data in zstd blob")
            except TimeoutError:
                raise
            except CapsuleError:
                raise
            except (zstd_err, OSError, ValueError) as exc:
                raise CapsuleIntegrityError(f"corrupted zstd blob: {exc}") from exc
            return total
        if backend == "zstandard":
            zstd_pkg = importlib.import_module("zstandard")
            dctx = zstd_pkg.ZstdDecompressor()
            total = 0
            try:
                with (
                    open(src_path, "rb") as fin,
                    open(dest_path, "wb") as fout,
                    dctx.stream_reader(fin) as reader,
                ):
                    while True:
                        chunk = reader.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_uncompressed_bytes:
                            raise CapsuleIntegrityError("zstd decompressed blob exceeds limit")
                        fout.write(chunk)
            except TimeoutError:
                raise
            except Exception as exc:
                if isinstance(exc, CapsuleError):
                    raise
                raise CapsuleIntegrityError(f"corrupted zstd blob: {exc}") from exc
            return total
        if backend == "cli_zstd":
            zstd_bin = which_native("zstd")
            if zstd_bin is None:
                raise MissingCompressionBackendError("native zstd binary unavailable")
            proc = spawn_owned(
                SpawnSpec(
                    argv=(str(zstd_bin), "-d", "-q", "-c", str(src_path)),
                    cwd=dest_path.parent,
                    stdout_pipe=True,
                    stderr_pipe=True,
                    start_new_session=True,
                    kill_tree=True,
                )
            )
            total = 0
            try:
                assert proc.stdout is not None
                with open(dest_path, "wb") as fout:
                    while True:
                        chunk = proc.stdout.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_uncompressed_bytes:
                            proc.terminate_tree(grace_s=0.2)
                            raise CapsuleIntegrityError("zstd decompressed blob exceeds limit")
                        fout.write(chunk)
                rc = proc.wait(timeout=_ZSTD_CLI_TIMEOUT_S)
                if rc != 0:
                    raise CapsuleIntegrityError(f"zstd CLI decompression failed (exit={rc})")
                return total
            except TimeoutError:
                proc.terminate_tree(grace_s=0.2)
                raise
            finally:
                proc.close()

    raise CapsuleIntegrityError(f"Unsupported compression {compression!r}")


def read_u8_safetensors_blocks(
    safetensors_path: Path | str,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> dict[str, bytes]:
    """Parse and read all U8 storage blocks from a Safetensors file using `core.safetensors_header`."""
    path = Path(safetensors_path)
    try:
        header_info = read_safetensors_header(path, max_header_bytes=max_header_bytes)
    except TimeoutError:
        raise
    except (ValueError, OSError) as exc:
        raise CapsuleIntegrityError(f"Invalid safetensors header in {path.name}: {exc}") from exc

    data_base = 8 + header_info.header_bytes
    blocks: dict[str, bytes] = {}
    try:
        with open(path, "rb") as fh:
            for meta in header_info.tensors:
                if meta.dtype != "U8":
                    raise CapsuleIntegrityError(
                        f"Capsule storage block {meta.name!r} must have dtype U8, got {meta.dtype!r}"
                    )
                if len(meta.shape) != 1:
                    raise CapsuleIntegrityError(
                        f"Capsule storage block {meta.name!r} must be 1-D, got {meta.shape}"
                    )
                start, end = meta.data_offsets
                if end - start != meta.shape[0]:
                    raise CapsuleIntegrityError(
                        f"Capsule storage block {meta.name!r} span {end - start} != shape {meta.shape[0]}"
                    )
                fh.seek(data_base + start)
                payload = fh.read(end - start)
                if len(payload) != end - start:
                    raise CapsuleIntegrityError(f"Truncated payload for block {meta.name!r}")
                blocks[meta.name] = payload
    except TimeoutError:
        raise
    except OSError as exc:
        raise CapsuleIntegrityError(f"I/O failure reading {path.name}: {exc}") from exc
    return blocks


def encode_safe_tree(
    obj: Any,
    *,
    tensor_encoder: Callable[[Any, str], dict[str, Any]] | None = None,
    bytes_encoder: Callable[[bytes, bool, str], dict[str, Any]] | None = None,
    large_bytes_threshold: int = LARGE_BYTES_BLOB_THRESHOLD,
    max_depth: int = MAX_TREE_DEPTH,
    torch_mod: Any | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Encode an object strictly into the 12-type allowlisted Safe Capsule JSON AST.

    Raises `UnsupportedContainerTypeError` immediately for any object outside the 12 types.
    """
    active_ids: set[int] = set()

    def _enc(node: Any, path: str, depth: int) -> dict[str, Any]:
        if depth > max_depth:
            raise UnsupportedContainerTypeError(
                path=path, type_name=type(node).__qualname__, detail=f"max_depth>{max_depth}"
            )
        if node is None:
            return {"t": "null"}
        if type(node) is bool:
            return {"t": "bool", "v": node}
        if type(node) is int:
            return {"t": "int", "v": node}
        if type(node) is float:
            if math.isnan(node):
                return {"t": "float", "special": "nan"}
            if math.isinf(node):
                return {"t": "float", "special": "inf" if node > 0 else "-inf"}
            return {"t": "float", "v": node}
        if type(node) is str:
            return {"t": "str", "v": node}
        if type(node) in (bytes, bytearray):
            is_mut = type(node) is bytearray
            raw = bytes(node) if is_mut else node
            if bytes_encoder is not None and len(raw) > large_bytes_threshold:
                encoded_bytes = bytes_encoder(raw, is_mut, path)
                encoded_bytes["t"] = "bytes"
                encoded_bytes["mut"] = is_mut
                return encoded_bytes
            return {
                "t": "bytes",
                "b64": base64.b64encode(raw).decode("ascii"),
                "mut": is_mut,
            }
        if type(node) is ArchivedTensor or is_tensor_like(node, torch_mod=torch_mod):
            if tensor_encoder is None:
                raise UnsupportedContainerTypeError(
                    path=path,
                    type_name=type(node).__qualname__,
                    detail="tensor_view requires tensor_encoder",
                )
            encoded = tensor_encoder(node, path)
            encoded["t"] = "tensor_view"
            return encoded

        if type(node) is list:
            nid = id(node)
            if nid in active_ids:
                raise UnsupportedContainerTypeError(path=path, type_name="list", detail="cycle")
            active_ids.add(nid)
            try:
                return {
                    "t": "list",
                    "items": [_enc(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(node)],
                }
            finally:
                active_ids.remove(nid)

        if isinstance(node, tuple) and hasattr(type(node), "_fields"):
            cls = type(node)
            name = cls.__name__
            fields = list(cls._fields)
            if not _IDENT_RE.match(name) or not all(
                isinstance(f, str) and _IDENT_RE.match(f) for f in fields
            ):
                raise UnsupportedContainerTypeError(
                    path=path, type_name=cls.__qualname__, detail="invalid_namedtuple_identifier"
                )
            nid = id(node)
            if nid in active_ids:
                raise UnsupportedContainerTypeError(path=path, type_name=name, detail="cycle")
            active_ids.add(nid)
            try:
                return {
                    "t": "namedtuple",
                    "name": name,
                    "fields": fields,
                    "items": [
                        _enc(getattr(node, fname), f"{path}.{fname}", depth + 1)
                        for fname in fields
                    ],
                }
            finally:
                active_ids.remove(nid)

        if type(node) is tuple:
            nid = id(node)
            if nid in active_ids:
                raise UnsupportedContainerTypeError(path=path, type_name="tuple", detail="cycle")
            active_ids.add(nid)
            try:
                return {
                    "t": "tuple",
                    "items": [_enc(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(node)],
                }
            finally:
                active_ids.remove(nid)

        if type(node) is dict:
            nid = id(node)
            if nid in active_ids:
                raise UnsupportedContainerTypeError(path=path, type_name="dict", detail="cycle")
            active_ids.add(nid)
            try:
                entries: list[list[dict[str, Any]]] = []
                for k, v in node.items():
                    if type(k) not in (str, int):
                        raise UnsupportedContainerTypeError(
                            path=f"{path}[key={k!r}]",
                            type_name=type(k).__qualname__,
                            detail="dict keys must be str or int",
                        )
                    k_node = _enc(k, f"{path}.<key>", depth + 1)
                    v_node = _enc(v, f"{path}[{k!r}]", depth + 1)
                    entries.append([k_node, v_node])
                return {"t": "dict", "entries": entries}
            finally:
                active_ids.remove(nid)

        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            cls = type(node)
            cls_key = _find_registered_dataclass_key(cls)
            if cls_key is None:
                raise UnsupportedContainerTypeError(
                    path=path,
                    type_name=cls.__qualname__,
                    detail="dataclass not registered in _SAFE_DATACLASS_REGISTRY",
                )
            nid = id(node)
            if nid in active_ids:
                raise UnsupportedContainerTypeError(path=path, type_name=cls_key, detail="cycle")
            active_ids.add(nid)
            try:
                encoded_fields = {
                    f.name: _enc(getattr(node, f.name), f"{path}.{f.name}", depth + 1)
                    for f in dataclasses.fields(node)
                }
                return {"t": "safe_dataclass", "cls_key": cls_key, "fields": encoded_fields}
            finally:
                active_ids.remove(nid)

        raise UnsupportedContainerTypeError(
            path=path,
            type_name=f"{type(node).__module__}.{type(node).__qualname__}",
            detail="not in 12-type Safe Capsule v2 allowlist",
        )

    return _enc(obj, "$", 0)


def decode_safe_tree(
    node: Mapping[str, Any],
    *,
    tensor_decoder: Callable[[Mapping[str, Any], str], Any] | None = None,
    bytes_decoder: Callable[[Mapping[str, Any], str], bytes] | None = None,
    allow_unregistered_dataclass_namespace: bool = False,
    max_depth: int = MAX_TREE_DEPTH,
) -> Any:
    """Decode a Safe Capsule v2 JSON AST strictly validating the 12 allowed node types."""

    def _dec(cur: Any, path: str, depth: int) -> Any:
        if depth > max_depth:
            raise UnsupportedContainerTypeError(
                path=path, type_name="depth_limit", detail=f"max_depth>{max_depth}"
            )
        if not isinstance(cur, Mapping):
            raise CapsuleIntegrityError(f"Expected JSON object node at {path}")
        tag = cur.get("t")
        if not isinstance(tag, str) or tag not in ALLOWED_TREE_NODE_TYPES:
            raise UnsupportedContainerTypeError(
                path=path, type_name=str(tag), detail="disallowed_node_tag"
            )

        if tag == "null":
            return None
        if tag == "bool":
            val = cur.get("v")
            if type(val) is not bool:
                raise CapsuleIntegrityError(f"Invalid bool node at {path}")
            return val
        if tag == "int":
            val = cur.get("v")
            if type(val) is not int:
                raise CapsuleIntegrityError(f"Invalid int node at {path}")
            return val
        if tag == "float":
            if "special" in cur:
                sp = cur["special"]
                if sp == "nan":
                    return float("nan")
                if sp == "inf":
                    return float("inf")
                if sp == "-inf":
                    return float("-inf")
                raise CapsuleIntegrityError(f"Invalid special float {sp!r} at {path}")
            val = cur.get("v")
            if type(val) not in (int, float) or type(val) is bool:
                raise CapsuleIntegrityError(f"Invalid float value at {path}")
            return float(val)
        if tag == "str":
            val = cur.get("v")
            if type(val) is not str:
                raise CapsuleIntegrityError(f"Invalid str node at {path}")
            return val
        if tag == "bytes":
            mut = cur.get("mut", False)
            if type(mut) is not bool:
                raise CapsuleIntegrityError(f"Invalid bytes node at {path}")
            if "blob_file" in cur:
                if bytes_decoder is None:
                    raise CapsuleIntegrityError(
                        f"External bytes blob at {path} requires bytes_decoder"
                    )
                raw = bytes_decoder(cur, path)
                return bytearray(raw) if mut else raw
            b64 = cur.get("b64")
            if type(b64) is not str:
                raise CapsuleIntegrityError(f"Invalid bytes node at {path}")
            try:
                raw = base64.b64decode(b64.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError) as exc:
                raise CapsuleIntegrityError(f"Invalid base64 bytes at {path}: {exc}") from exc
            return bytearray(raw) if mut else raw
        if tag == "list":
            items = cur.get("items")
            if not isinstance(items, list):
                raise CapsuleIntegrityError(f"Invalid list items at {path}")
            return [_dec(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(items)]
        if tag == "tuple":
            items = cur.get("items")
            if not isinstance(items, list):
                raise CapsuleIntegrityError(f"Invalid tuple items at {path}")
            return tuple(_dec(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(items))
        if tag == "namedtuple":
            name = cur.get("name")
            fields = cur.get("fields")
            items = cur.get("items")
            if (
                not isinstance(name, str)
                or not _IDENT_RE.match(name)
                or not isinstance(fields, list)
                or not all(isinstance(f, str) and _IDENT_RE.match(f) for f in fields)
                or not isinstance(items, list)
                or len(items) != len(fields)
            ):
                raise CapsuleIntegrityError(f"Invalid namedtuple node at {path}")
            nt_cls = collections.namedtuple(name, fields)
            decoded_items = [
                _dec(item, f"{path}.{fname}", depth + 1)
                for fname, item in zip(fields, items, strict=True)
            ]
            return nt_cls(*decoded_items)
        if tag == "dict":
            entries = cur.get("entries")
            if not isinstance(entries, list):
                raise CapsuleIntegrityError(f"Invalid dict entries at {path}")
            out: dict[str | int, Any] = {}
            for idx, pair in enumerate(entries):
                if not isinstance(pair, list) or len(pair) != 2:
                    raise CapsuleIntegrityError(f"Invalid dict entry #{idx} at {path}")
                k_node, v_node = pair
                if not isinstance(k_node, Mapping) or k_node.get("t") not in ("str", "int"):
                    raise UnsupportedContainerTypeError(
                        path=f"{path}[entry={idx}]",
                        type_name=str(k_node.get("t") if isinstance(k_node, Mapping) else type(k_node)),
                        detail="dict key tag must be str or int",
                    )
                k = _dec(k_node, f"{path}.<key:{idx}>", depth + 1)
                out[k] = _dec(v_node, f"{path}[{k!r}]", depth + 1)
            return out
        if tag == "tensor_view":
            dtype_name = cur.get("dtype")
            if not isinstance(dtype_name, str) or dtype_name not in _ALLOWED_DTYPES:
                raise CapsuleIntegrityError(f"Disallowed tensor_view dtype {dtype_name!r} at {path}")
            if tensor_decoder is None:
                return dict(cur)
            return tensor_decoder(cur, path)
        if tag == "safe_dataclass":
            cls_key = cur.get("cls_key")
            raw_fields = cur.get("fields")
            if not isinstance(cls_key, str) or not isinstance(raw_fields, Mapping):
                raise CapsuleIntegrityError(f"Invalid safe_dataclass node at {path}")
            decoded_fields = {
                str(k): _dec(v, f"{path}.{k}", depth + 1) for k, v in raw_fields.items()
            }
            cls = _SAFE_DATACLASS_REGISTRY.get(cls_key)
            if cls is not None:
                return cls(**decoded_fields)
            if allow_unregistered_dataclass_namespace:
                return types.SimpleNamespace(**decoded_fields)
            raise UnsupportedContainerTypeError(
                path=path,
                type_name=cls_key,
                detail="unregistered safe_dataclass (importlib forbidden)",
            )
        raise UnsupportedContainerTypeError(path=path, type_name=tag)

    return _dec(node, "$", 0)


def verify_capsule_checksums(capsule_dir: Path | str) -> dict[str, str]:
    """Verify `SHA256SUMS` FIRST against every listed file before parsing ANY JSON or blob."""
    root = Path(capsule_dir)
    sums_path = root / "SHA256SUMS"
    if not sums_path.exists() or sums_path.is_symlink():
        raise CapsuleIntegrityError("Missing or symlinked SHA256SUMS")

    try:
        res = safe_read_bounded(sums_path, root=root, max_bytes=MAX_SHA256SUMS_BYTES)
    except TimeoutError:
        raise
    except (ValueError, OSError) as exc:
        raise CapsuleIntegrityError(f"Failed reading SHA256SUMS: {exc}") from exc
    if res.truncated:
        raise CapsuleIntegrityError("SHA256SUMS exceeds 64 KiB limit")

    try:
        text = res.data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CapsuleIntegrityError(f"SHA256SUMS is not valid UTF-8: {exc}") from exc

    try:
        expected = parse_sha256sums(text)
    except ValueError as exc:
        raise CapsuleIntegrityError(str(exc)) from exc
    for filename in expected:
        if (
            ".." in filename or filename in (".", "SHA256SUMS")
            or "/" in filename or "\\" in filename or ":" in filename or "\x00" in filename
        ):
            raise CapsuleIntegrityError(f"Unsafe filename in SHA256SUMS: {filename!r}")

    if "manifest.json" not in expected:
        raise CapsuleIntegrityError("SHA256SUMS does not cover manifest.json")

    for filename, exp_sha in expected.items():
        target = root / filename
        if not target.exists() or target.is_symlink() or not target.is_file():
            raise CapsuleIntegrityError(f"Missing or invalid artifact listed in SHA256SUMS: {filename}")
        try:
            actual_sha = sha256_file(target)
        except TimeoutError:
            raise
        except OSError as exc:
            raise CapsuleIntegrityError(f"Cannot read {filename}: {exc}") from exc
        if actual_sha != exp_sha:
            raise CapsuleIntegrityError(
                f"SHA-256 mismatch for {filename}: expected {exp_sha}, got {actual_sha}"
            )
    return expected


def _capture_rng_and_flags(
    pre_devices: set[str],
    *,
    det_lock: bool,
    torch_mod: Any | None,
) -> tuple[str, tuple[tuple[str, str], ...], tuple[tuple[str, str | int | float | bool | None], ...], bool, str | None]:
    """Capture CPU RNG + strictly active NPU device RNG without touching `get_rng_state_all()`."""
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    cpu_rng_b64 = ""
    device_rng_refs: list[tuple[str, str]] = []
    runtime_flags: list[tuple[str, str | int | float | bool | None]] = [
        ("python_version", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"),
        ("torch_loaded", t_mod is not None),
        ("torch_npu_loaded", "torch_npu" in sys.modules),
    ]
    det_effective = False
    det_warning: str | None = None

    failures: list[str] = []

    def capture(device: str, get_rng_state: Any, *args: Any) -> str:
        try:
            if not callable(get_rng_state):
                raise TypeError("get_rng_state is unavailable")
            rng = get_rng_state(*args)
            if str(rng.dtype) not in {"torch.uint8", "uint8"} or rng.ndim != 1:
                raise TypeError("RNG state must be a one-dimensional uint8 tensor")
            raw = copy_u8_to_bytes_zero_copy(rng.detach().to("cpu").contiguous())
            if not raw:
                raise ValueError("RNG state is empty")
            return base64.b64encode(raw).decode("ascii")
        except TimeoutError:
            raise
        except Exception as exc:
            detail = f"{device} RNG state unavailable ({type(exc).__name__})"
            if det_lock:
                raise CapsuleError(detail, code="capsule_rng_capture_failed") from exc
            failures.append(detail)
            record_degraded("CAPSULE_RNG_CAPTURE_FAILED", detail)
            return ""

    if t_mod is None and not pre_devices and not det_lock:
        runtime_flags.append(("rng_capture_status", "torch_unavailable"))
    else:
        cpu_rng_b64 = capture("cpu", getattr(t_mod, "get_rng_state", None))
        # Query only the devices represented by captured inputs, never get_rng_state_all().
        for dev in sorted(pre_devices):
            device_type, _, device_index = dev.partition(":")
            if device_type == "cpu":
                continue
            backend = getattr(t_mod, device_type, None)
            if device_type == "npu" and "torch_npu" not in sys.modules:
                backend = None
            state = capture(dev, getattr(backend, "get_rng_state", None), int(device_index or "0"))
            if state:
                device_rng_refs.append((dev, state))
        runtime_flags.append(("rng_capture_status", "incomplete" if failures else "complete"))
        if failures:
            runtime_flags.append(("rng_capture_issue", "; ".join(failures)))

    if det_lock and t_mod is not None:
        dist_mod = getattr(t_mod, "distributed", None)
        dist_init = bool(callable(getattr(dist_mod, "is_initialized", None)) and dist_mod.is_initialized())
        are_det_fn = getattr(t_mod, "are_deterministic_algorithms_enabled", None)
        are_det = bool(are_det_fn()) if callable(are_det_fn) else False
        if dist_init:
            det_effective = False
            det_warning = (
                "det_lock_partial: torch.distributed was already initialized prior to capture; "
                "collective determinism cannot be guaranteed retroactively"
            )
        elif are_det:
            det_effective = True
        else:
            det_effective = False
            det_warning = (
                "det_lock_inactive: torch deterministic algorithms are not enabled on active backend"
            )

    return (
        cpu_rng_b64,
        tuple(device_rng_refs),
        tuple(runtime_flags),
        det_effective,
        det_warning,
    )


def _capture_tree_and_blocks(
    tree: Any,
    *,
    max_snapshot_bytes: int,
    gap_merge_bytes: int,
    torch_mod: Any | None,
    external_blobs: dict[str, tuple[str, bytes]] | None = None,
) -> tuple[dict[str, Any], list[tuple[str, Any]], set[str]]:
    """Validate 12-type allowlist FIRST, then capture deduplicated tensor storages via `StorageGraph`."""
    collected_tensors: list[Any] = []
    tensor_view_nodes: list[dict[str, Any]] = []
    artifact_blocks: list[tuple[str, StorageBlockRecord]] = []
    artifact_bytes = 0

    def _collect_tensor(tensor: Any, _path: str) -> dict[str, Any]:
        nonlocal artifact_bytes
        if type(tensor) is ArchivedTensor:
            size = len(tensor.data)
            artifact_bytes += size
            if artifact_bytes > max_snapshot_bytes:
                raise SnapshotBudgetExceededError(required_bytes=artifact_bytes, budget_bytes=max_snapshot_bytes)
            key = f"artifact_{len(artifact_blocks)}"
            block = StorageBlockRecord(
                key, "cpu", 0, size, ((0, size),) if size else (), size, tensor.data,
                hashlib.sha256(tensor.data).hexdigest(), True,
            )
            artifact_blocks.append((key, block))
            return {
                "storage_key": key, "dtype": tensor.dtype, "shape": list(tensor.shape),
                "stride": list(tensor.stride), "offset": 0, "is_conj": False,
                "is_neg": False, "requires_grad": False, "device": "cpu",
            }
        node: dict[str, Any] = {"t": "tensor_view", "_idx": len(collected_tensors)}
        collected_tensors.append(tensor)
        tensor_view_nodes.append(node)
        return node

    def _collect_large_bytes(raw: bytes, is_mut: bool, _path: str) -> dict[str, Any]:
        assert external_blobs is not None
        sha_hex = hashlib.sha256(raw).hexdigest()
        blob_name = f"bytes_{sha_hex[:16]}.bin"
        if blob_name in external_blobs and external_blobs[blob_name][0] != sha_hex:
            blob_name = f"bytes_{sha_hex}.bin"
        external_blobs.setdefault(blob_name, (sha_hex, raw))
        return {
            "t": "bytes",
            "blob_file": blob_name,
            "sha256": sha_hex,
            "nbytes": len(raw),
            "mut": is_mut,
        }

    # Pass 1: Strict 12-type allowlist & cycle validation BEFORE copying any tensor bytes.
    encoded_tree = encode_safe_tree(
        tree,
        tensor_encoder=_collect_tensor,
        bytes_encoder=_collect_large_bytes if external_blobs is not None else None,
        torch_mod=torch_mod,
    )

    if not collected_tensors:
        return encoded_tree, artifact_blocks, set()

    # Pass 2: Capture active-span deduplicated storages for collected tensors in exact order.
    snap = StorageGraph.capture(
        collected_tensors,
        capture_full_storage=False,
        max_snapshot_bytes=max_snapshot_bytes - artifact_bytes,
        gap_merge_bytes=gap_merge_bytes,
        include_payload=True,
        torch_mod=torch_mod,
    )
    devices = {b.device for b in snap.blocks}

    for node, view in zip(tensor_view_nodes, snap.views, strict=True):
        node.clear()
        node.update(
            {
                "t": "tensor_view",
                "storage_key": view.storage_key,
                "dtype": view.dtype_name,
                "shape": list(view.shape),
                "stride": list(view.stride),
                "offset": view.storage_offset,
                "is_conj": view.is_conj,
                "is_neg": view.is_neg,
                "requires_grad": view.requires_grad,
                "device": view.device,
            }
        )

    return encoded_tree, artifact_blocks + [(b.storage_key, b) for b in snap.blocks], devices


def save_capsule(
    output_path: Path | str,
    pre_tree: Any,
    *,
    post_tree: Any | None = None,
    compression: Literal["auto", "zstd", "zlib", "none"] = "auto",
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    gap_merge_bytes: int = DEFAULT_GAP_MERGE_BYTES,
    det_lock: bool = False,
    distributed_scope: DistributedTraceScope | None = None,
    allow_cli_zstd: bool = True,
    torch_mod: Any | None = None,
) -> SafeCapsuleManifest:
    """Save a verified capsule directory or archive.

    A determinism lock requires CPU and active input-device RNG states before publication.
    Other captures record incomplete RNG evidence in the manifest runtime flags.
    """
    comp_mode, backend = resolve_compression_backend(compression, allow_cli_zstd=allow_cli_zstd)
    suffix = _blob_suffix(comp_mode)

    external_blobs: dict[str, tuple[str, bytes]] = {}
    pre_ast, pre_blocks_list, pre_devices = _capture_tree_and_blocks(
        pre_tree,
        max_snapshot_bytes=max_snapshot_bytes,
        gap_merge_bytes=gap_merge_bytes,
        torch_mod=torch_mod,
        external_blobs=external_blobs,
    )
    pre_tree_json = json.dumps(
        pre_ast, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )

    pre_entries: list[CapsuleTensorEntry] = []
    pre_safetensors_blocks: list[tuple[str, bytes]] = []
    pre_sha_map: dict[tuple[int, str], CapsuleTensorEntry] = {}

    for idx, (_skey, block) in enumerate(pre_blocks_list):
        tname = f"s{idx}"
        payload = block.payload or b""
        entry = CapsuleTensorEntry(
            storage_key=block.storage_key,
            blob="pre",
            tensor_name=tname,
            nbytes=len(payload),
            orig_storage_nbytes=block.orig_storage_nbytes,
            active_runs=block.active_runs,
            sha256=block.sha256,
            device_type=block.device.split(":", 1)[0],
            dedup_ref_storage_key=None,
        )
        pre_entries.append(entry)
        pre_safetensors_blocks.append((tname, payload))
        pre_sha_map.setdefault((entry.nbytes, entry.sha256), entry)

    post_tree_json: str | None = None
    post_entries: list[CapsuleTensorEntry] = []
    post_delta_blocks: list[tuple[str, bytes]] = []

    if post_tree is not None:
        post_ast, post_blocks_list, _post_devices = _capture_tree_and_blocks(
            post_tree,
            max_snapshot_bytes=max_snapshot_bytes,
            gap_merge_bytes=gap_merge_bytes,
            torch_mod=torch_mod,
            external_blobs=external_blobs,
        )
        post_tree_json = json.dumps(
            post_ast, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
        for _skey, block in post_blocks_list:
            payload = block.payload or b""
            dedup_key = (len(payload), block.sha256)
            matched_pre = pre_sha_map.get(dedup_key)
            if matched_pre is not None:
                # 100% block-level dedup: 0 bytes written to post_delta!
                post_entries.append(
                    CapsuleTensorEntry(
                        storage_key=block.storage_key,
                        blob="pre",
                        tensor_name=matched_pre.tensor_name,
                        nbytes=len(payload),
                        orig_storage_nbytes=block.orig_storage_nbytes,
                        active_runs=block.active_runs,
                        sha256=block.sha256,
                        device_type=block.device.split(":", 1)[0],
                        dedup_ref_storage_key=matched_pre.storage_key,
                    )
                )
            else:
                tname = f"p{len(post_delta_blocks)}"
                post_delta_blocks.append((tname, payload))
                post_entries.append(
                    CapsuleTensorEntry(
                        storage_key=block.storage_key,
                        blob="post_delta",
                        tensor_name=tname,
                        nbytes=len(payload),
                        orig_storage_nbytes=block.orig_storage_nbytes,
                        active_runs=block.active_runs,
                        sha256=block.sha256,
                        device_type=block.device.split(":", 1)[0],
                        dedup_ref_storage_key=None,
                    )
                )

    cpu_rng_b64, dev_rng_refs, flags, det_eff, det_warn = _capture_rng_and_flags(
        pre_devices, det_lock=det_lock, torch_mod=torch_mod
    )

    out_target = Path(output_path)
    as_tar = out_target.name.endswith(".mcap.tar") or out_target.suffix == ".tar"
    out_target.parent.mkdir(parents=True, exist_ok=True)
    stage_parent = out_target.parent if not as_tar else None
    stage_prefix = f".{out_target.name}_stage_" if not as_tar else "mindie_capsule_build_"

    with tempfile.TemporaryDirectory(prefix=stage_prefix, dir=str(stage_parent) if stage_parent else None) as work_dir_str:
        work_dir = Path(work_dir_str)

        pre_filename = f"pre{suffix}"
        pre_raw_len, pre_chunks = _iter_u8_safetensors_chunks(
            pre_safetensors_blocks, metadata={"kind": "pre"}
        )
        pre_comp_bytes, pre_comp_sha = _compress_stream_to_file(
            pre_chunks, work_dir / pre_filename, comp_mode, backend
        )
        pre_blob_ref = CapsuleBlobRef(
            file=pre_filename,
            sha256=pre_comp_sha,
            compressed_bytes=pre_comp_bytes,
            raw_safetensors_bytes=pre_raw_len,
            dedup_against_pre=False,
        )

        post_delta_ref: CapsuleBlobRef | None = None
        checksums: dict[str, str] = {pre_filename: pre_comp_sha}
        if post_delta_blocks:
            post_filename = f"post_delta{suffix}"
            post_raw_len, post_chunks = _iter_u8_safetensors_chunks(
                post_delta_blocks, metadata={"kind": "post_delta"}
            )
            post_comp_bytes, post_comp_sha = _compress_stream_to_file(
                post_chunks, work_dir / post_filename, comp_mode, backend
            )
            post_delta_ref = CapsuleBlobRef(
                file=post_filename,
                sha256=post_comp_sha,
                compressed_bytes=post_comp_bytes,
                raw_safetensors_bytes=post_raw_len,
                dedup_against_pre=True,
            )
            checksums[post_filename] = post_comp_sha

        for blob_name in sorted(external_blobs):
            blob_sha, blob_raw = external_blobs[blob_name]
            atomic_write_bytes(work_dir / blob_name, blob_raw)
            checksums[blob_name] = blob_sha

        dist_init = distributed_scope.initialized if distributed_scope is not None else False
        dist_rank = distributed_scope.rank if distributed_scope is not None else 0
        dist_world = distributed_scope.world_size if distributed_scope is not None else 1
        dist_colls = distributed_scope.collectives if distributed_scope is not None else ()

        manifest = SafeCapsuleManifest(
            schema=CAPSULE_SCHEMA_VERSION,
            created_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            compression=comp_mode,
            pre_blob=pre_blob_ref,
            post_delta_blob=post_delta_ref,
            pre_storage_index=tuple(pre_entries),
            post_storage_index=tuple(post_entries),
            pre_tree_json=pre_tree_json,
            post_tree_json=post_tree_json,
            cpu_rng_b64=cpu_rng_b64,
            device_rng_refs=dev_rng_refs,
            runtime_flags=flags,
            distributed_initialized=dist_init,
            distributed_rank=dist_rank,
            distributed_world_size=dist_world,
            distributed_collectives=dist_colls,
            det_lock_effective=det_eff,
            det_lock_warning=det_warn,
        )

        manifest = _scrub_capsule_manifest(manifest)
        _seal_capsule(work_dir, out_target, manifest, checksums, as_tar=as_tar)

    return manifest


def _seal_capsule(
    work_dir: Path,
    output: Path,
    manifest: SafeCapsuleManifest,
    checksums: Mapping[str, str],
    *,
    as_tar: bool,
) -> None:
    manifest_bytes = (
        json.dumps(dataclasses.asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise CapsuleIntegrityError("Encoded manifest exceeds the capsule size limit.")
    members = {**checksums, "manifest.json": hashlib.sha256(manifest_bytes).hexdigest()}
    sums = "".join(f"{members[name]}  {name}\n" for name in sorted(members)).encode("utf-8")
    if len(sums) > MAX_SHA256SUMS_BYTES:
        raise CapsuleIntegrityError("Encoded checksums exceed the capsule index size limit.")
    atomic_write_bytes(work_dir / "manifest.json", manifest_bytes)
    atomic_write_bytes(work_dir / "SHA256SUMS", sums)

    if as_tar:
        def write_tar(sink: BinaryIO) -> None:
            with tarfile.open(fileobj=sink, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name in ("SHA256SUMS", *sorted(members)):
                    member = tarfile.TarInfo(name)
                    member.mode = 0o600
                    with (work_dir / name).open("rb") as source:
                        member.size = os.fstat(source.fileno()).st_size
                        archive.addfile(member, source)

        staged_atomic_publish(output, write_tar, win32_backoff=True)
        return

    if not output.exists():
        os.replace(work_dir, output)
        return
    if not output.is_dir() or output.is_symlink():
        raise CapsuleError("Capsule directory output must be a directory.")
    backup = output.parent / f".{output.name}.bak.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    os.replace(output, backup)
    try:
        os.replace(work_dir, output)
    finally:
        if work_dir.exists() and not output.exists():
            os.replace(backup, output)
    shutil.rmtree(backup)


_CAPSULE_PRIVATE_ID = re.compile(
    r"(?i)(?<![\w.%+-])[\w.%+-]+@(?:[a-z0-9-]+\.)+[a-z0-9-]+"
    r"|(?<![\w.-])(?:[a-z0-9-]+\.)+(?:private|internal|intranet|corp|lan|local)"
    r"(?:\.[a-z0-9-]+)*(?![\w.-])"
)
_CAPSULE_ID_FIELDS = frozenset({"host", "hostname", "host_name", "email", "e_mail"})
_CAPSULE_PATH_MASK = "[REDACTED:PATH]"


def _clean_capsule_text(text: str, *, field: str = "") -> str:
    if field.casefold() in _CAPSULE_ID_FIELDS:
        return "[REDACTED:IDENTIFIER]"
    if field:
        # A path used as a dictionary key must not become part of its value when scanned as an assignment.
        field = redact_absolute_paths(field, _CAPSULE_PATH_MASK, whole_value=True)
        text = redact_env_assignment(field, text)
    text = redact_absolute_paths(text, _CAPSULE_PATH_MASK, whole_value=True)
    return _CAPSULE_PRIVATE_ID.sub("[REDACTED:IDENTIFIER]", redact_text_local(text))


_TREE_NODE_FIELDS = {
    "null": (),
    "bool": ("v",),
    "int": ("v",),
    "float": ("v", "special"),
    "str": ("v",),
    "bytes": ("mut", "b64", "blob_file", "sha256", "nbytes"),
    "list": ("items",),
    "tuple": ("items",),
    "namedtuple": ("name", "fields", "items"),
    "dict": ("entries",),
    "safe_dataclass": ("cls_key", "fields"),
    "tensor_view": ("storage_key", "dtype", "shape", "stride", "offset", "is_conj", "is_neg", "requires_grad", "device"),
}


def iter_capsule_tensor_views(tree_json: str) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Enumerate canonical tensor paths from a verified capsule tree."""
    pending = [((), json.loads(tree_json))]
    while pending:
        path, node = pending.pop()
        match node["t"]:
            case "tensor_view":
                yield format_tree_path(path), node
            case "dict":
                pending.extend(((*path, key["v"]), value) for key, value in reversed(node["entries"]))
            case "list" | "tuple":
                pending.extend(((*path, i), node["items"][i]) for i in reversed(range(len(node["items"]))))
            case "namedtuple":
                pending.extend(
                    ((*path, field), value)
                    for field, value in zip(reversed(node["fields"]), reversed(node["items"]), strict=True)
                )
            case "safe_dataclass":
                pending.extend(((*path, field), value) for field, value in reversed(tuple(node["fields"].items())))


def _redact_capsule_tree(tree_json: str, storage_keys: Mapping[str, str] | None) -> str:
    tree = json.loads(tree_json)
    pending = [(tree, "")]
    while pending:
        node, field_name = pending.pop()
        kind = node["t"]
        fields = _TREE_NODE_FIELDS[kind]
        for key in tuple(node):
            if key != "t" and key not in fields:
                del node[key]
        match kind:
            case "str":
                node["v"] = _clean_capsule_text(node["v"], field=field_name)
            case "bytes" if storage_keys is not None:
                # Opaque auxiliary bytes may hold credentials, even when they are encoded or external.
                mutable = node.get("mut", False)
                node.clear()
                node.update(t="bytes", b64="", mut=mutable)
            case "dict":
                for key, value in node["entries"]:
                    raw_key = ""
                    if key["t"] == "str":
                        raw_key = key["v"]
                        key["v"] = _clean_capsule_text(raw_key)
                    pending.append((value, raw_key))
                reserved = {key["v"] for key, _ in node["entries"]}
                seen = set()
                suffix = 2
                for key, _ in node["entries"]:
                    name = key["v"]
                    if name in seen:
                        while name in reserved:
                            name = f"{key['v']}#{suffix}"
                            suffix += 1
                        key["v"] = name
                        reserved.add(name)
                    seen.add(name)
            case "tuple" | "list":
                pending.extend((item, "") for item in node["items"])
            case "namedtuple":
                pending.extend(zip(node["items"], node["fields"], strict=True))
            case "safe_dataclass":
                node["cls_key"] = _clean_capsule_text(node["cls_key"])
                pending.extend((value, key) for key, value in node["fields"].items())
            case "tensor_view" if storage_keys is not None:
                node["storage_key"] = storage_keys[node["storage_key"]]
    return json.dumps(tree, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _scrub_capsule_manifest(
    manifest: SafeCapsuleManifest,
    pre_keys: Mapping[str, str] | None = None,
    post_keys: Mapping[str, str] | None = None,
) -> SafeCapsuleManifest:
    return dataclasses.replace(
        manifest,
        pre_tree_json=_redact_capsule_tree(manifest.pre_tree_json, pre_keys),
        post_tree_json=(
            _redact_capsule_tree(manifest.post_tree_json, post_keys) if manifest.post_tree_json is not None else None
        ),
        runtime_flags=tuple(
            (_clean_capsule_text(k), _clean_capsule_text(v, field=k) if isinstance(v, str) else v)
            for k, v in manifest.runtime_flags
        ),
        created_at_utc=_clean_capsule_text(manifest.created_at_utc),
        distributed_collectives=tuple(_clean_capsule_text(op) for op in manifest.distributed_collectives),
        det_lock_warning=(
            _clean_capsule_text(manifest.det_lock_warning) if manifest.det_lock_warning is not None else None
        ),
    )


def redact_capsule(source: Path | str, output: Path | str) -> SafeCapsuleManifest:
    """Reseal a verified capsule with scrubbed metadata and its indexed tensor bytes."""
    loaded = load_capsule(source, allow_unregistered_dataclass_namespace=True)
    manifest = loaded.manifest
    output = Path(output)
    as_tar = output.suffix == ".tar"
    output.parent.mkdir(parents=True, exist_ok=True)
    compression, backend = resolve_compression_backend(manifest.compression)
    suffix = _blob_suffix(compression)
    pre_keys = {entry.storage_key: f"st_{i:04d}" for i, entry in enumerate(manifest.pre_storage_index)}
    pre_by_key = {entry.storage_key: entry for entry in manifest.pre_storage_index}
    for entry in manifest.post_storage_index:
        if entry.blob != "pre":
            continue
        original = pre_by_key.get(entry.dedup_ref_storage_key)
        if original is None or (entry.tensor_name, entry.sha256) != (original.tensor_name, original.sha256):
            raise CapsuleIntegrityError("Invalid post storage deduplication reference.")
    post_keys = {entry.storage_key: f"st_{i:04d}" for i, entry in enumerate(manifest.post_storage_index)}
    pre_names = {entry.tensor_name: f"s{i}" for i, entry in enumerate(manifest.pre_storage_index)}
    post_entries = tuple(entry for entry in manifest.post_storage_index if entry.blob == "post_delta")
    post_names = {entry.tensor_name: f"p{i}" for i, entry in enumerate(post_entries)}

    with tempfile.TemporaryDirectory(prefix=".mindie-capsule-", dir=output.parent) as stage:
        work_dir = Path(stage)

        def write_blob(
            kind: CapsuleBlobKind,
            entries: tuple[CapsuleTensorEntry, ...],
            names: Mapping[str, str],
            blocks: Mapping[str, bytes],
        ) -> CapsuleBlobRef:
            filename = f"{kind}{suffix}"
            size, chunks = _iter_u8_safetensors_chunks(
                [(names[entry.tensor_name], blocks[entry.storage_key]) for entry in entries],
                metadata={"kind": kind},
            )
            compressed, digest = _compress_stream_to_file(chunks, work_dir / filename, compression, backend)
            return CapsuleBlobRef(filename, digest, compressed, size, kind == "post_delta")

        pre_blob = write_blob("pre", manifest.pre_storage_index, pre_names, loaded.pre_blocks)
        post_blob = write_blob("post_delta", post_entries, post_names, loaded.post_blocks) if post_entries else None
        clean = dataclasses.replace(
            manifest,
            pre_blob=pre_blob,
            post_delta_blob=post_blob,
            pre_storage_index=tuple(
                dataclasses.replace(e, storage_key=pre_keys[e.storage_key], tensor_name=pre_names[e.tensor_name])
                for e in manifest.pre_storage_index
            ),
            post_storage_index=tuple(
                dataclasses.replace(
                    e, storage_key=post_keys[e.storage_key],
                    tensor_name=(pre_names if e.blob == "pre" else post_names)[e.tensor_name],
                    dedup_ref_storage_key=(
                        pre_keys[e.dedup_ref_storage_key] if e.dedup_ref_storage_key is not None else None
                    ),
                )
                for e in manifest.post_storage_index
            ),
            cpu_rng_b64="",
            device_rng_refs=(),
            det_lock_effective=False,
            det_lock_warning="Archived RNG states were removed during redaction.",
        )
        clean = _scrub_capsule_manifest(clean, pre_keys, post_keys)
        checksums = {pre_blob.file: pre_blob.sha256}
        if post_blob is not None:
            checksums[post_blob.file] = post_blob.sha256
        _seal_capsule(work_dir, output, clean, checksums, as_tar=as_tar)
    return clean


def _parse_manifest_dict(raw: Mapping[str, Any]) -> SafeCapsuleManifest:
    schema = raw.get("schema")
    if schema != CAPSULE_SCHEMA_VERSION:
        raise CapsuleIntegrityError(
            f"Unsupported capsule schema {schema!r}, expected {CAPSULE_SCHEMA_VERSION!r}"
        )
    compression = raw.get("compression")
    if compression not in ("zstd", "zlib", "none"):
        raise CapsuleIntegrityError(f"Invalid compression mode {compression!r}")

    def _parse_blob_ref(obj: Any, label: str) -> CapsuleBlobRef:
        if not isinstance(obj, Mapping):
            raise CapsuleIntegrityError(f"Invalid {label} blob reference")
        return CapsuleBlobRef(
            file=str(obj["file"]),
            sha256=str(obj["sha256"]),
            compressed_bytes=int(obj["compressed_bytes"]),
            raw_safetensors_bytes=int(obj["raw_safetensors_bytes"]),
            dedup_against_pre=bool(obj.get("dedup_against_pre", False)),
        )

    def _parse_entry(obj: Any) -> CapsuleTensorEntry:
        if not isinstance(obj, Mapping):
            raise CapsuleIntegrityError("Invalid storage_index entry")
        blob = obj.get("blob")
        if blob not in ("pre", "post_delta"):
            raise CapsuleIntegrityError(f"Invalid storage entry blob {blob!r}")
        blob_kind: CapsuleBlobKind = blob
        raw_runs = obj.get("active_runs", ())
        runs = tuple((int(r[0]), int(r[1])) for r in raw_runs)
        nbytes = int(obj["nbytes"])
        orig_nbytes = int(obj["orig_storage_nbytes"])
        if nbytes < 0 or orig_nbytes < 0:
            raise CapsuleIntegrityError(
                f"Negative storage byte size: nbytes={nbytes}, orig_storage_nbytes={orig_nbytes}"
            )
        for run_start, run_end in runs:
            if run_start < 0 or run_end < run_start or run_end > orig_nbytes:
                raise CapsuleIntegrityError(
                    f"Out-of-range active_run ({run_start}, {run_end}) for orig_storage_nbytes={orig_nbytes}"
                )
        dedup_ref = obj.get("dedup_ref_storage_key")
        return CapsuleTensorEntry(
            storage_key=str(obj["storage_key"]),
            blob=blob_kind,
            tensor_name=str(obj["tensor_name"]),
            nbytes=nbytes,
            orig_storage_nbytes=orig_nbytes,
            active_runs=runs,
            sha256=str(obj["sha256"]),
            device_type=str(obj["device_type"]),
            dedup_ref_storage_key=None if dedup_ref is None else str(dedup_ref),
        )

    pre_blob = _parse_blob_ref(raw.get("pre_blob"), "pre_blob")
    raw_post_blob = raw.get("post_delta_blob")
    post_delta_blob = (
        None if raw_post_blob is None else _parse_blob_ref(raw_post_blob, "post_delta_blob")
    )
    pre_index = tuple(_parse_entry(e) for e in raw.get("pre_storage_index", ()))
    post_index = tuple(_parse_entry(e) for e in raw.get("post_storage_index", ()))
    pre_tree_json = raw.get("pre_tree_json")
    if not isinstance(pre_tree_json, str):
        raise CapsuleIntegrityError("manifest.pre_tree_json must be a string")
    post_tree_json = raw.get("post_tree_json")
    if post_tree_json is not None and not isinstance(post_tree_json, str):
        raise CapsuleIntegrityError("manifest.post_tree_json must be string or null")

    return SafeCapsuleManifest(
        schema=CAPSULE_SCHEMA_VERSION,
        created_at_utc=str(raw.get("created_at_utc", "")),
        compression=compression,
        pre_blob=pre_blob,
        post_delta_blob=post_delta_blob,
        pre_storage_index=pre_index,
        post_storage_index=post_index,
        pre_tree_json=pre_tree_json,
        post_tree_json=post_tree_json,
        cpu_rng_b64=str(raw.get("cpu_rng_b64", "")),
        device_rng_refs=tuple((str(a), str(b)) for a, b in raw.get("device_rng_refs", ())),
        runtime_flags=tuple((str(k), v) for k, v in raw.get("runtime_flags", ())),
        distributed_initialized=bool(raw.get("distributed_initialized", False)),
        distributed_rank=int(raw.get("distributed_rank", 0)),
        distributed_world_size=int(raw.get("distributed_world_size", 1)),
        distributed_collectives=tuple(str(c) for c in raw.get("distributed_collectives", ())),
        det_lock_effective=bool(raw.get("det_lock_effective", False)),
        det_lock_warning=(
            None if raw.get("det_lock_warning") is None else str(raw["det_lock_warning"])
        ),
    )


def _open_capsule_dir(
    path: Path | str,
    *,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
) -> contextlib.AbstractContextManager[Path]:
    src = Path(path)

    @contextlib.contextmanager
    def _mgr() -> Any:
        if src.is_dir():
            yield src
            return
        if not src.exists():
            raise CapsuleIntegrityError(f"Capsule path does not exist: {src}")
        with tempfile.TemporaryDirectory(prefix="mindie_capsule_extract_") as tmp_str:
            tmp_dir = Path(tmp_str)
            try:
                safe_extract_archive(
                    src, tmp_dir, max_uncompressed_bytes=max_uncompressed_bytes
                )
            except TimeoutError:
                raise
            except (ValueError, OSError, tarfile.TarError) as exc:
                raise CapsuleIntegrityError(f"Unsafe or corrupted capsule archive: {exc}") from exc
            yield tmp_dir

    return _mgr()


def inspect_capsule(
    path: Path | str,
    *,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
) -> SafeCapsuleManifest:
    """Verify `SHA256SUMS` first and return the validated `SafeCapsuleManifest` (0 torch)."""
    with _open_capsule_dir(path, max_uncompressed_bytes=max_uncompressed_bytes) as root:
        # Step 1: Verify SHA256SUMS FIRST before parsing ANY JSON!
        verified = verify_capsule_checksums(root)
        # Step 2: Bounded read + parse manifest.json
        try:
            res = safe_read_bounded(root / "manifest.json", root=root, max_bytes=MAX_MANIFEST_BYTES)
        except TimeoutError:
            raise
        except (ValueError, OSError) as exc:
            raise CapsuleIntegrityError(f"Failed reading manifest.json: {exc}") from exc
        if res.truncated:
            raise CapsuleIntegrityError("manifest.json exceeds 32 MiB limit")
        try:
            raw_manifest = json.loads(res.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CapsuleIntegrityError(f"Invalid manifest JSON: {exc}") from exc
        if not isinstance(raw_manifest, Mapping):
            raise CapsuleIntegrityError("manifest.json must be a JSON object")
        manifest = _parse_manifest_dict(raw_manifest)

        # Cross-check manifest blob hashes against verified SHA256SUMS.
        if manifest.pre_blob.file not in verified:
            raise CapsuleIntegrityError(f"pre_blob {manifest.pre_blob.file!r} missing from SHA256SUMS")
        if verified[manifest.pre_blob.file] != manifest.pre_blob.sha256:
            raise CapsuleIntegrityError("manifest.pre_blob.sha256 mismatches SHA256SUMS")
        if manifest.post_delta_blob is not None:
            if manifest.post_delta_blob.file not in verified:
                raise CapsuleIntegrityError(
                    f"post_delta_blob {manifest.post_delta_blob.file!r} missing from SHA256SUMS"
                )
            if verified[manifest.post_delta_blob.file] != manifest.post_delta_blob.sha256:
                raise CapsuleIntegrityError("manifest.post_delta_blob.sha256 mismatches SHA256SUMS")
        return manifest


def load_capsule(
    path: Path | str,
    *,
    reconstruct_tensors: bool = False,
    target_device: str | None = None,
    allow_unregistered_dataclass_namespace: bool = False,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    allow_cli_zstd: bool = True,
    tensor_factory: Callable[[Mapping[str, Any], CapsuleTensorEntry, bytes], Any] | None = None,
    torch_mod: Any | None = None,
) -> LoadedCapsule:
    """[Cohesive-Pipeline] Verify `SHA256SUMS`, decompress verified blobs, check block SHA-256, and decode trees."""
    with _open_capsule_dir(path, max_uncompressed_bytes=max_uncompressed_bytes) as root:
        verified = verify_capsule_checksums(root)
        try:
            res = safe_read_bounded(root / "manifest.json", root=root, max_bytes=MAX_MANIFEST_BYTES)
        except TimeoutError:
            raise
        except (ValueError, OSError) as exc:
            raise CapsuleIntegrityError(f"Failed reading manifest.json: {exc}") from exc
        if res.truncated:
            raise CapsuleIntegrityError("manifest.json exceeds 32 MiB limit")
        try:
            raw_manifest = json.loads(res.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CapsuleIntegrityError(f"Invalid manifest JSON: {exc}") from exc
        manifest = _parse_manifest_dict(raw_manifest)

        if verified.get(manifest.pre_blob.file) != manifest.pre_blob.sha256:
            raise CapsuleIntegrityError("pre_blob sha256 mismatch against SHA256SUMS")
        if manifest.post_delta_blob is not None and (
            verified.get(manifest.post_delta_blob.file) != manifest.post_delta_blob.sha256
        ):
            raise CapsuleIntegrityError("post_delta_blob sha256 mismatch against SHA256SUMS")

        with tempfile.TemporaryDirectory(prefix="mindie_capsule_dec_") as dec_str:
            dec_dir = Path(dec_str)
            pre_st_path = dec_dir / "pre.safetensors"
            _decompress_file_to_safetensors(
                root / manifest.pre_blob.file,
                pre_st_path,
                manifest.compression,
                max_uncompressed_bytes=max_uncompressed_bytes,
                allow_cli_zstd=allow_cli_zstd,
            )
            raw_pre_tensors = read_u8_safetensors_blocks(pre_st_path)

            raw_post_tensors: dict[str, bytes] = {}
            if manifest.post_delta_blob is not None:
                post_st_path = dec_dir / "post_delta.safetensors"
                _decompress_file_to_safetensors(
                    root / manifest.post_delta_blob.file,
                    post_st_path,
                    manifest.compression,
                    max_uncompressed_bytes=max_uncompressed_bytes,
                    allow_cli_zstd=allow_cli_zstd,
                )
                raw_post_tensors = read_u8_safetensors_blocks(post_st_path)

        pre_entries_by_key: dict[str, CapsuleTensorEntry] = {}
        pre_blocks: dict[str, bytes] = {}
        for entry in manifest.pre_storage_index:
            if entry.storage_key in pre_entries_by_key:
                raise CapsuleIntegrityError(f"Duplicate pre storage key {entry.storage_key!r}")
            if entry.blob != "pre" or entry.tensor_name not in raw_pre_tensors:
                raise CapsuleIntegrityError(
                    f"Missing pre storage block {entry.tensor_name!r} for {entry.storage_key!r}"
                )
            payload = raw_pre_tensors[entry.tensor_name]
            if len(payload) != entry.nbytes or hashlib.sha256(payload).hexdigest() != entry.sha256:
                raise CapsuleIntegrityError(f"Block checksum mismatch for {entry.storage_key!r}")
            pre_entries_by_key[entry.storage_key] = entry
            pre_blocks[entry.storage_key] = payload

        post_entries_by_key: dict[str, CapsuleTensorEntry] = {}
        post_blocks: dict[str, bytes] = {}
        for entry in manifest.post_storage_index:
            if entry.storage_key in post_entries_by_key:
                raise CapsuleIntegrityError(f"Duplicate post storage key {entry.storage_key!r}")
            source_map = raw_pre_tensors if entry.blob == "pre" else raw_post_tensors
            if entry.tensor_name not in source_map:
                raise CapsuleIntegrityError(
                    f"Missing {entry.blob} block {entry.tensor_name!r} for {entry.storage_key!r}"
                )
            payload = source_map[entry.tensor_name]
            if len(payload) != entry.nbytes or hashlib.sha256(payload).hexdigest() != entry.sha256:
                raise CapsuleIntegrityError(f"Post block checksum mismatch for {entry.storage_key!r}")
            post_entries_by_key[entry.storage_key] = entry
            post_blocks[entry.storage_key] = payload

        def _make_tensor_decoder(
            entries_map: Mapping[str, CapsuleTensorEntry],
            blocks_map: Mapping[str, bytes],
        ) -> Callable[[Mapping[str, Any], str], Any]:
            shared_storages: dict[str, Any] = {}

            def _dec_view(view_node: Mapping[str, Any], node_path: str) -> Any:
                skey = view_node.get("storage_key")
                if not isinstance(skey, str) or skey not in entries_map:
                    raise CapsuleIntegrityError(
                        f"Unknown storage_key {skey!r} at {node_path}"
                    )
                entry = entries_map[skey]
                payload = blocks_map[skey]
                dev = target_device if target_device is not None else view_node.get("device")
                if (
                    not isinstance(dev, str) or _DEVICE_RE.fullmatch(dev) is None
                    or (target_device is None and dev.partition(":")[0] != entry.device_type)
                ):
                    raise CapsuleIntegrityError(f"Invalid tensor device {dev!r} at {node_path}")
                if tensor_factory is not None:
                    effective_view = {**view_node, "device": dev}
                    return tensor_factory(effective_view, entry, payload)
                if not reconstruct_tensors:
                    return dict(view_node)

                t_mod = lazy_import_torch(torch_mod)
                try:
                    t_mod.device(dev)
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise CapsuleIntegrityError(f"Invalid tensor device {dev!r} at {node_path}") from exc
                if skey not in shared_storages:
                    from mindie_agent.debugger.storage_graph import _write_storage_runs_bytes

                    u8 = t_mod.zeros((entry.orig_storage_nbytes,), dtype=t_mod.uint8, device=dev)
                    st = u8.untyped_storage()
                    _write_storage_runs_bytes(
                        st, dev.split(":", 1)[0], entry.active_runs, payload, torch_mod=t_mod
                    )
                    shared_storages[skey] = st
                dtype_obj = getattr(t_mod, str(view_node["dtype"]))
                tensor = t_mod.empty((0,), dtype=dtype_obj, device=dev).set_(
                    shared_storages[skey],
                    int(view_node["offset"]),
                    tuple(int(d) for d in view_node["shape"]),
                    tuple(int(s) for s in view_node["stride"]),
                )
                if view_node.get("is_neg"):
                    tensor = tensor.neg()
                if view_node.get("is_conj"):
                    tensor = tensor.conj()
                if view_node.get("requires_grad") and hasattr(tensor, "requires_grad_"):
                    tensor.requires_grad_(True)
                return tensor

            return _dec_view

        def _decode_external_bytes(node: Mapping[str, Any], node_path: str) -> bytes:
            blob_file = node.get("blob_file")
            expected_sha = node.get("sha256")
            expected_nbytes = node.get("nbytes")
            if (
                not isinstance(blob_file, str)
                or not blob_file
                or "/" in blob_file
                or "\\" in blob_file
                or ".." in blob_file
                or blob_file not in verified
            ):
                raise CapsuleIntegrityError(
                    f"Missing or unsafe external bytes blob {blob_file!r} at {node_path}"
                )
            if not isinstance(expected_sha, str) or verified[blob_file] != expected_sha:
                raise CapsuleIntegrityError(
                    f"External bytes blob sha256 mismatch for {blob_file!r} at {node_path}"
                )
            if (
                type(expected_nbytes) is not int
                or expected_nbytes < 0
                or expected_nbytes > max_uncompressed_bytes
            ):
                raise CapsuleIntegrityError(
                    f"Invalid external bytes blob nbytes {expected_nbytes!r} at {node_path}"
                )
            try:
                blob_res = safe_read_bounded(
                    root / blob_file, root=root, max_bytes=max_uncompressed_bytes
                )
            except TimeoutError:
                raise
            except (ValueError, OSError) as exc:
                raise CapsuleIntegrityError(
                    f"Failed reading external bytes blob {blob_file!r}: {exc}"
                ) from exc
            if blob_res.truncated or len(blob_res.data) != expected_nbytes:
                raise CapsuleIntegrityError(
                    f"External bytes blob size mismatch for {blob_file!r} at {node_path}"
                )
            if hashlib.sha256(blob_res.data).hexdigest() != expected_sha:
                raise CapsuleIntegrityError(
                    f"External bytes blob content checksum mismatch for {blob_file!r} at {node_path}"
                )
            return blob_res.data

        try:
            pre_ast = json.loads(manifest.pre_tree_json)
        except json.JSONDecodeError as exc:
            raise CapsuleIntegrityError(f"Invalid pre_tree_json: {exc}") from exc
        pre_tree = decode_safe_tree(
            pre_ast,
            tensor_decoder=_make_tensor_decoder(pre_entries_by_key, pre_blocks),
            bytes_decoder=_decode_external_bytes,
            allow_unregistered_dataclass_namespace=allow_unregistered_dataclass_namespace,
        )

        post_tree: Any | None = None
        if manifest.post_tree_json is not None:
            try:
                post_ast = json.loads(manifest.post_tree_json)
            except json.JSONDecodeError as exc:
                raise CapsuleIntegrityError(f"Invalid post_tree_json: {exc}") from exc
            post_tree = decode_safe_tree(
                post_ast,
                tensor_decoder=_make_tensor_decoder(post_entries_by_key, post_blocks),
                bytes_decoder=_decode_external_bytes,
                allow_unregistered_dataclass_namespace=allow_unregistered_dataclass_namespace,
            )

        return LoadedCapsule(
            manifest=manifest,
            pre_tree=pre_tree,
            post_tree=post_tree,
            pre_blocks=pre_blocks,
            post_blocks=post_blocks,
            verified_files=tuple(sorted(verified)),
        )


def replay_capsule_call(
    capsule_path: Path | str,
    target_callable: Callable[..., Any],
    *,
    repeat: int = 1,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    reconstruct_tensors: bool = True,
    target_device: str | None = None,
    tensor_factory: Callable[[Mapping[str, Any], CapsuleTensorEntry, bytes], Any] | None = None,
    torch_mod: Any | None = None,
) -> dict[str, Any]:
    """Load a verified Safe Capsule v2 and replay `target_callable` without global monkey-patching."""
    if repeat <= 0:
        raise ValueError(f"repeat must be > 0, got {repeat}")
    loaded = load_capsule(
        capsule_path,
        reconstruct_tensors=reconstruct_tensors,
        target_device=target_device,
        tensor_factory=tensor_factory,
        torch_mod=torch_mod,
    )
    outputs: list[Any] = []
    for rep_idx in range(repeat):
        cur = (
            loaded
            if rep_idx == 0
            else load_capsule(
                capsule_path,
                reconstruct_tensors=reconstruct_tensors,
                target_device=target_device,
                tensor_factory=tensor_factory,
                torch_mod=torch_mod,
            )
        )
        pre = cur.pre_tree
        if isinstance(pre, Mapping) and "args" in pre and "kwargs" in pre:
            out = target_callable(*pre["args"], **pre["kwargs"])
        elif isinstance(pre, tuple):
            out = target_callable(*pre)
        else:
            out = target_callable(pre)
        outputs.append(out)

    comparison: dict[str, Any] | None = None
    if loaded.post_tree is not None and is_tensor_like(loaded.post_tree, torch_mod=torch_mod) and is_tensor_like(outputs[-1], torch_mod=torch_mod):
        m = compare_tensors(loaded.post_tree, outputs[-1], atol=atol, rtol=rtol, torch_mod=torch_mod)
        comparison = dataclasses.asdict(m)

    return {
        "schema": CAPSULE_SCHEMA_VERSION,
        "repeat": repeat,
        "output": outputs[-1],
        "comparison": comparison,
        "det_lock_effective": loaded.manifest.det_lock_effective,
        "det_lock_warning": loaded.manifest.det_lock_warning,
    }
