# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""StorageGraph active-span pruning, merged tree utilities, and vectorized metrics kernel.

[Role] Cohesive precision substrate combining tree flattening/unflattening (`tree_utils` merged),
iterative physical byte-run computation, `views_overlap`, active-span `StorageGraph` capture/restore
with `max_snapshot_bytes` budget enforcement, and vectorized FP64/int64 ULP/error metrics.
[Invariants]
- Strictly zero top-level `torch` or `torch_npu` imports; `torch` is imported lazily inside runtime
  helpers or accepted via explicit `torch_mod` injection.
- Default `capture_full_storage=False` prunes unreferenced storage gaps so a small slice never
  triggers full-storage D2H copies.
- Hard `max_snapshot_bytes` check runs BEFORE copying any storage bytes.
- Strictly zero `bytes(...tolist())` heap amplification; CPU reads use zero-copy `ctypes`/`memoryview`.
- Never uses `object.__setattr__` on arbitrary third-party objects.
[Timeouts & Locks] Pure in-memory/device tensor operations; no filesystem locks or subprocesses.
[Side-Effect Policy] Read-only during capture/compare; `restore_in_place` mutates only explicit
active byte spans on caller-supplied target storages.
"""

from __future__ import annotations

import collections
import ctypes
import dataclasses
import hashlib
import math
import re
import struct
import sys
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal

from mindie_agent.debugger.api import NumericIssueKind

__all__ = (
    "DEFAULT_GAP_MERGE_BYTES",
    "DEFAULT_MAX_SNAPSHOT_BYTES",
    "MAX_SELECTED_BYTE_RUNS",
    "MAX_TREE_DEPTH",
    "SnapshotBudgetExceededError",
    "StorageBlockRecord",
    "StorageGraph",
    "StorageSnapshot",
    "TensorComparisonMetrics",
    "TensorViewRecord",
    "TreeSpec",
    "UnsupportedTensorLayoutError",
    "compare_tensors",
    "copy_u8_to_bytes_zero_copy",
    "flatten_tree_with_paths",
    "format_tree_path",
    "is_tensor_like",
    "lazy_import_torch",
    "map_tree",
    "merge_byte_runs",
    "selected_byte_runs",
    "storage_identity",
    "unflatten_tree",
    "views_overlap",
)

DEFAULT_MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_GAP_MERGE_BYTES = 4096
MAX_SELECTED_BYTE_RUNS = 1_000_000
MAX_TREE_DEPTH = 64

# Ascend ACL formats considered standard strided layouts: NCHW=0, NHWC=1, ND=2.
_ALLOWED_NPU_FORMATS: frozenset[int | str] = frozenset({0, 1, 2, "NCHW", "NHWC", "ND"})
_DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "complex32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
    "complex64": 8,
    "complex128": 16,
}


_TENSOR_FORMATS = {
    "bool": "?", "uint8": "B", "int8": "b", "int16": "h", "uint16": "H",
    "int32": "i", "uint32": "I", "int64": "q", "uint64": "Q",
    "float16": "e", "bfloat16": "H", "float32": "f", "float64": "d",
}


@dataclass(frozen=True, slots=True)
class ArchivedTensor:
    """A dense, row-major tensor with its original dtype and little-endian element bytes."""

    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def __post_init__(self) -> None:
        if self.dtype not in _TENSOR_FORMATS:
            raise ValueError(f"Unsupported archived tensor dtype {self.dtype!r}.")
        if len(self.shape) > MAX_TREE_DEPTH or any(type(dim) is not int or dim < 0 for dim in self.shape):
            raise ValueError(f"Invalid archived tensor shape {self.shape!r}.")
        if len(self.data) != math.prod(self.shape) * _DTYPE_ELEMENT_BYTES[self.dtype]:
            raise ValueError(f"Tensor byte length does not match {self.dtype} {self.shape}.")

    @property
    def stride(self) -> tuple[int, ...]:
        return self._stride_for_shape(self.shape)

    def values(self) -> tuple[int | float, ...]:
        words = struct.iter_unpack("<" + _TENSOR_FORMATS[self.dtype], self.data)
        if self.dtype == "bfloat16":
            return tuple(struct.unpack("<f", struct.pack("<I", word << 16))[0] for (word,) in words)
        return tuple(value for (value,) in words)

    @classmethod
    def from_values(cls, dtype: str, shape: tuple[int, ...], values: Sequence[int | float]) -> ArchivedTensor:
        if dtype not in _TENSOR_FORMATS:
            raise ValueError(f"Unsupported archived tensor dtype {dtype!r}.")
        try:
            if dtype == "bfloat16":
                # Round the binary32 mantissa to nearest even and preserve NaN as NaN.
                words = []
                for value in values:
                    bits, = struct.unpack("<I", struct.pack("<f", value))
                    words.append((bits >> 16) | 0x40 if math.isnan(value) else (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)
                data = struct.pack(f"<{len(words)}H", *words)
            else:
                data = struct.pack(f"<{len(values)}{_TENSOR_FORMATS[dtype]}", *values)
        except (struct.error, OverflowError) as exc:
            raise ValueError(f"Tensor values cannot be encoded as {dtype}: {exc}") from exc
        return cls(dtype, shape, data)

    @classmethod
    def from_storage(
        cls,
        dtype: str,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        offset: int,
        active_runs: tuple[tuple[int, int], ...],
        payload: bytes,
        *,
        max_bytes: int,
    ) -> ArchivedTensor:
        if dtype not in _TENSOR_FORMATS:
            raise ValueError(f"Unsupported archived tensor dtype {dtype!r}.")
        if (
            len(shape) > MAX_TREE_DEPTH or len(shape) != len(stride)
            or any(type(x) is not int or x < 0 for x in (*shape, *stride, offset))
        ):
            raise ValueError("Invalid archived tensor shape, stride or storage offset.")
        item_size = _DTYPE_ELEMENT_BYTES[dtype]
        byte_count = math.prod(shape) * item_size
        if byte_count > max_bytes:
            raise ValueError(f"Tensor view needs {byte_count} bytes, above the {max_bytes} byte limit.")
        if not byte_count:
            return cls(dtype, shape, b"")
        packed_offset = 0
        starts = []
        runs = []
        for start, end in active_runs:
            if runs and start < runs[-1][0]:
                raise ValueError("Tensor storage runs overlap or are out of order.")
            starts.append(start)
            runs.append((end, packed_offset))
            packed_offset += end - start
        if packed_offset != len(payload):
            raise ValueError("Tensor storage runs do not cover the verified payload length.")

        def read(start: int, count: int) -> bytes:
            index = bisect_right(starts, start) - 1
            if index < 0 or start + count > runs[index][0]:
                raise ValueError("Tensor view accesses bytes outside its captured storage runs.")
            packed = runs[index][1] + start - starts[index]
            return payload[packed:packed + count]

        start = offset * item_size
        dense = all(actual == expected or dim <= 1 for actual, expected, dim in zip(
            stride, cls._stride_for_shape(shape), shape, strict=True,
        ))
        if dense:
            return cls(dtype, shape, read(start, byte_count))
        data = bytearray()
        for indices in product(*(range(dim) for dim in shape)):
            position = start + item_size * sum(i * step for i, step in zip(indices, stride, strict=True))
            data.extend(read(position, item_size))
        return cls(dtype, shape, bytes(data))

    @staticmethod
    def _stride_for_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
        stride = 1
        sizes = []
        for dim in reversed(shape):
            sizes.append(stride)
            stride *= max(dim, 1)
        return tuple(reversed(sizes))


class SnapshotBudgetExceededError(RuntimeError):
    """Raised before copying bytes when active snapshot size exceeds `max_snapshot_bytes`."""

    def __init__(self, *, required_bytes: int, budget_bytes: int) -> None:
        self.code = "snapshot_budget_exceeded"
        self.required_bytes = int(required_bytes)
        self.budget_bytes = int(budget_bytes)
        super().__init__(
            f"snapshot_budget_exceeded: required {self.required_bytes} bytes > "
            f"budget {self.budget_bytes} bytes"
        )


class UnsupportedTensorLayoutError(ValueError):
    """Raised when encountering non-strided, meta, quantized, or private NPU format tensors."""

    def __init__(self, detail: str, *, code: str = "unsupported_tensor_layout") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True, slots=True)
class TreeSpec:
    """Immutable structural descriptor returned by `flatten_tree_with_paths`."""

    kind: Literal["leaf", "list", "tuple", "namedtuple", "dict", "dataclass"]
    children: tuple[TreeSpec, ...] = ()
    keys: tuple[Any, ...] = ()
    container_type: type[Any] | None = None
    leaf_count: int = 1


@dataclass(frozen=True, slots=True)
class StorageBlockRecord:
    """Captured physical byte spans for one unique underlying storage."""

    storage_key: str
    device: str
    data_ptr: int
    orig_storage_nbytes: int
    active_runs: tuple[tuple[int, int], ...]
    captured_nbytes: int
    payload: bytes | None
    sha256: str
    full_storage_captured: bool


@dataclass(frozen=True, slots=True)
class TensorViewRecord:
    """Strided tensor view topology bound to a `StorageBlockRecord`."""

    path: str
    storage_key: str
    dtype_name: str
    element_size: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    is_conj: bool
    is_neg: bool
    requires_grad: bool
    device: str
    npu_format: int | str | None = None


@dataclass(frozen=True, slots=True)
class StorageSnapshot:
    """Complete active-span storage graph capture for a Python/tensor tree."""

    blocks: tuple[StorageBlockRecord, ...]
    views: tuple[TensorViewRecord, ...]
    non_tensor_leaves: tuple[tuple[int, Any], ...]
    view_leaf_indices: tuple[tuple[int, str], ...]
    tree_spec: TreeSpec
    total_captured_bytes: int
    total_orig_storage_bytes: int
    capture_full_storage: bool


@dataclass(frozen=True, slots=True)
class TensorComparisonMetrics:
    """Vectorized numerical discrepancy metrics between reference and target tensors."""

    numeric_issue: NumericIssueKind
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float | None
    ulp_max: int
    nonfinite_mismatch_count: int
    mismatch_count: int


def lazy_import_torch(torch_mod: Any | None = None) -> Any:
    """Use the tensor backend supplied or loaded by the device process."""
    if torch_mod is not None:
        return torch_mod
    existing = sys.modules.get("torch")
    if existing is not None:
        return existing
    raise ImportError("Load torch in the device process or pass torch_mod before using tensor storage.")


def is_tensor_like(obj: Any, *, torch_mod: Any | None = None) -> bool:
    """Recognize torch tensors and objects exposing the strided storage interface."""
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if t_mod is not None:
        tensor_cls = getattr(t_mod, "Tensor", None)
        if isinstance(tensor_cls, type) and isinstance(obj, tensor_cls):
            return True
    if isinstance(obj, type | bytes | bytearray | memoryview | str | int | float):
        return False
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "dtype")
        and hasattr(obj, "device")
        and callable(getattr(obj, "stride", None))
        and callable(getattr(obj, "storage_offset", None))
        and callable(getattr(obj, "untyped_storage", None))
    )


def format_tree_path(segments: Sequence[str | int]) -> str:
    """Format a canonical dotted/indexed path string from path segments."""
    if not segments:
        return "$"
    out: list[str] = ["$"]
    for seg in segments:
        if isinstance(seg, int):
            out.append(f"[{seg}]")
        elif seg.isidentifier():
            out.append(f".{seg}")
        else:
            out.append(f"[{seg!r}]")
    return "".join(out)


def _is_namedtuple_instance(obj: Any) -> bool:
    return isinstance(obj, tuple) and hasattr(type(obj), "_fields")


def flatten_tree_with_paths(
    tree: Any,
    *,
    max_depth: int = MAX_TREE_DEPTH,
    leaf_predicate: Callable[[Any], bool] | None = None,
) -> tuple[list[tuple[str, Any]], TreeSpec]:
    """Flatten nested containers into `(canonical_path, leaf)` pairs and a `TreeSpec`.

    Supports `list`, `tuple`, `namedtuple`, `dict`, and `dataclass` instances. Detects
    reference cycles and enforces `max_depth`.
    """
    if max_depth <= 0:
        raise ValueError(f"max_depth must be > 0, got {max_depth}")

    leaves: list[tuple[str, Any]] = []
    active_ids: set[int] = set()

    def _walk(node: Any, path: list[str | int], depth: int) -> TreeSpec:
        if depth > max_depth:
            raise ValueError(f"tree_max_depth_exceeded at {format_tree_path(path)} (>{max_depth})")
        if leaf_predicate is not None and leaf_predicate(node):
            leaves.append((format_tree_path(path), node))
            return TreeSpec(kind="leaf", leaf_count=1)

        if isinstance(node, list):
            node_id = id(node)
            if node_id in active_ids:
                raise ValueError(f"tree_cycle_detected at {format_tree_path(path)}")
            active_ids.add(node_id)
            try:
                child_specs = tuple(
                    _walk(item, [*path, idx], depth + 1) for idx, item in enumerate(node)
                )
            finally:
                active_ids.remove(node_id)
            return TreeSpec(
                kind="list",
                children=child_specs,
                leaf_count=sum(c.leaf_count for c in child_specs),
            )

        if _is_namedtuple_instance(node):
            node_id = id(node)
            if node_id in active_ids:
                raise ValueError(f"tree_cycle_detected at {format_tree_path(path)}")
            active_ids.add(node_id)
            fields = tuple(type(node)._fields)
            try:
                child_specs = tuple(
                    _walk(getattr(node, fname), [*path, fname], depth + 1) for fname in fields
                )
            finally:
                active_ids.remove(node_id)
            return TreeSpec(
                kind="namedtuple",
                children=child_specs,
                keys=fields,
                container_type=type(node),
                leaf_count=sum(c.leaf_count for c in child_specs),
            )

        if type(node) is tuple:
            node_id = id(node)
            if node_id in active_ids:
                raise ValueError(f"tree_cycle_detected at {format_tree_path(path)}")
            active_ids.add(node_id)
            try:
                child_specs = tuple(
                    _walk(item, [*path, idx], depth + 1) for idx, item in enumerate(node)
                )
            finally:
                active_ids.remove(node_id)
            return TreeSpec(
                kind="tuple",
                children=child_specs,
                leaf_count=sum(c.leaf_count for c in child_specs),
            )

        if type(node) is dict:
            node_id = id(node)
            if node_id in active_ids:
                raise ValueError(f"tree_cycle_detected at {format_tree_path(path)}")
            active_ids.add(node_id)
            keys = tuple(node.keys())
            try:
                child_specs = tuple(
                    _walk(node[k], [*path, k if isinstance(k, str | int) else repr(k)], depth + 1)
                    for k in keys
                )
            finally:
                active_ids.remove(node_id)
            return TreeSpec(
                kind="dict",
                children=child_specs,
                keys=keys,
                leaf_count=sum(c.leaf_count for c in child_specs),
            )

        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            node_id = id(node)
            if node_id in active_ids:
                raise ValueError(f"tree_cycle_detected at {format_tree_path(path)}")
            active_ids.add(node_id)
            field_names = tuple(f.name for f in dataclasses.fields(node))
            try:
                child_specs = tuple(
                    _walk(getattr(node, fname), [*path, fname], depth + 1) for fname in field_names
                )
            finally:
                active_ids.remove(node_id)
            return TreeSpec(
                kind="dataclass",
                children=child_specs,
                keys=field_names,
                container_type=type(node),
                leaf_count=sum(c.leaf_count for c in child_specs),
            )

        leaves.append((format_tree_path(path), node))
        return TreeSpec(kind="leaf", leaf_count=1)

    spec = _walk(tree, [], 0)
    return leaves, spec


def unflatten_tree(leaves: Sequence[Any], spec: TreeSpec) -> Any:
    """Reconstruct a nested container from flat `leaves` and its `TreeSpec`."""
    if len(leaves) != spec.leaf_count:
        raise ValueError(f"Expected {spec.leaf_count} leaves for TreeSpec, got {len(leaves)}")
    cursor = 0

    def _rebuild(node_spec: TreeSpec) -> Any:
        nonlocal cursor
        if node_spec.kind == "leaf":
            val = leaves[cursor]
            cursor += 1
            return val
        built_children = [_rebuild(c) for c in node_spec.children]
        if node_spec.kind == "list":
            return built_children
        if node_spec.kind == "tuple":
            return tuple(built_children)
        if node_spec.kind == "namedtuple":
            if node_spec.container_type is None:
                return tuple(built_children)
            return node_spec.container_type(*built_children)
        if node_spec.kind == "dict":
            return dict(zip(node_spec.keys, built_children, strict=True))
        if node_spec.kind == "dataclass":
            if node_spec.container_type is None:
                return dict(zip(node_spec.keys, built_children, strict=True))
            return node_spec.container_type(**dict(zip(node_spec.keys, built_children, strict=True)))
        raise ValueError(f"Unknown TreeSpec kind: {node_spec.kind!r}")

    return _rebuild(spec)


def map_tree(
    fn: Callable[[str, Any], Any],
    tree: Any,
    *,
    max_depth: int = MAX_TREE_DEPTH,
    leaf_predicate: Callable[[Any], bool] | None = None,
) -> Any:
    """Apply `fn(path, leaf)` to every leaf in `tree` and rebuild the container."""
    leaves, spec = flatten_tree_with_paths(tree, max_depth=max_depth, leaf_predicate=leaf_predicate)
    mapped = [fn(path, val) for path, val in leaves]
    return unflatten_tree(mapped, spec)


def merge_byte_runs(
    runs: Sequence[tuple[int, int]],
    *,
    max_gap_bytes: int = 0,
    upper_bound: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Sort and coalesce byte intervals `[start, end)` (merging gaps `<= max_gap_bytes`)."""
    if max_gap_bytes < 0:
        raise ValueError(f"max_gap_bytes must be >= 0, got {max_gap_bytes}")
    normalized: list[tuple[int, int]] = []
    for raw_start, raw_end in runs:
        start = int(raw_start)
        end = int(raw_end)
        if start < 0 or end < start:
            raise ValueError(f"Invalid byte run {(start, end)}")
        if upper_bound is not None:
            start = min(start, upper_bound)
            end = min(end, upper_bound)
        if end > start:
            normalized.append((start, end))
    if not normalized:
        return ()
    normalized.sort()
    merged: list[tuple[int, int]] = [normalized[0]]
    for start, end in normalized[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + max_gap_bytes:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return tuple(merged)


def selected_byte_runs(
    shape: Sequence[int],
    stride: Sequence[int],
    storage_offset: int,
    element_size: int,
    *,
    max_runs: int = MAX_SELECTED_BYTE_RUNS,
) -> tuple[tuple[int, int], ...]:
    """Iteratively compute merged physical byte spans `[start, end)` touched by a strided view.

    Uses an explicit iterative odometer with innermost-contiguous collapsing (zero recursion)
    and enforces `max_runs` to guard against pathological strided views.
    """
    if element_size <= 0:
        raise ValueError(f"element_size must be > 0, got {element_size}")
    if len(shape) != len(stride):
        raise ValueError(f"shape length {len(shape)} != stride length {len(stride)}")
    if max_runs <= 0:
        raise ValueError(f"max_runs must be > 0, got {max_runs}")

    dims = [int(d) for d in shape]
    strides = [int(s) for s in stride]
    if any(d < 0 for d in dims):
        raise ValueError(f"Negative dimension in shape {dims}")
    if any(d == 0 for d in dims):
        return ()

    base_byte = int(storage_offset) * int(element_size)
    # Collapse singleton dims and broadcast (zero-stride) dims, normalize negative strides.
    active_dims: list[tuple[int, int]] = []
    for dim, st in zip(dims, strides, strict=True):
        if dim == 1 or st == 0:
            continue
        if st < 0:
            base_byte += (dim - 1) * st * element_size
            st = -st
        active_dims.append((dim, st))

    if not active_dims:
        if base_byte < 0:
            raise ValueError(f"Negative physical byte offset {base_byte}")
        return ((base_byte, base_byte + element_size),)

    # Sort dimensions by ascending stride to coalesce contiguous innermost dimensions.
    active_dims.sort(key=lambda pair: pair[1])
    contig_elems = 1
    outer_dims: list[tuple[int, int]] = []
    for dim, st in active_dims:
        if st == contig_elems and not outer_dims:
            contig_elems *= dim
        else:
            outer_dims.append((dim, st * element_size))

    run_len = contig_elems * element_size
    if not outer_dims:
        if base_byte < 0:
            raise ValueError(f"Negative physical byte offset {base_byte}")
        return ((base_byte, base_byte + run_len),)

    total_outer = 1
    for dim, _ in outer_dims:
        total_outer *= dim
        if total_outer > max_runs:
            raise ValueError(
                f"selected_byte_runs_limit_exceeded: outer iteration count exceeds {max_runs}"
            )

    # Explicit iterative odometer (strictly zero recursion).
    outer_dims_desc = list(reversed(outer_dims))
    n_outer = len(outer_dims_desc)
    counters = [0] * n_outer
    cur_offset = base_byte
    raw_runs: list[tuple[int, int]] = []

    while True:
        if cur_offset < 0:
            raise ValueError(f"Negative physical byte offset {cur_offset}")
        raw_runs.append((cur_offset, cur_offset + run_len))
        if len(raw_runs) > max_runs:
            raise ValueError(f"selected_byte_runs_limit_exceeded: > {max_runs} runs")

        axis = n_outer - 1
        while axis >= 0:
            dim_size, byte_step = outer_dims_desc[axis]
            counters[axis] += 1
            cur_offset += byte_step
            if counters[axis] < dim_size:
                break
            cur_offset -= dim_size * byte_step
            counters[axis] = 0
            axis -= 1
        if axis < 0:
            break

    return merge_byte_runs(raw_runs, max_gap_bytes=0)


def _device_type_and_str(device: Any) -> tuple[str, str]:
    dev_str = str(device)
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str) and dev_type:
        return dev_type, dev_str
    return dev_str.split(":", 1)[0], dev_str


def _dtype_name(dtype: Any) -> str:
    raw = str(dtype)
    if raw.startswith("torch."):
        return raw[len("torch.") :]
    return raw


def _verify_restore_view(view: TensorViewRecord, tensor: Any) -> None:
    if (
        tuple(tensor.shape) != view.shape
        or tuple(tensor.stride()) != view.stride
        or tensor.storage_offset() != view.storage_offset
        or _dtype_name(tensor.dtype) != view.dtype_name
    ):
        raise UnsupportedTensorLayoutError(
            f"Live tensor layout differs from the captured view at {view.path}",
            code="storage_view_layout_mismatch",
        )


def _element_size(tensor: Any) -> int:
    fn = getattr(tensor, "element_size", None)
    if callable(fn):
        return int(fn())
    name = _dtype_name(tensor.dtype)
    if name in _DTYPE_ELEMENT_BYTES:
        return _DTYPE_ELEMENT_BYTES[name]
    raise UnsupportedTensorLayoutError(f"Cannot determine element_size for dtype {name!r}")


def _storage_info(tensor: Any) -> tuple[str, int, int, Any]:
    storage = tensor.untyped_storage()
    dev_type, dev_str = _device_type_and_str(tensor.device)
    _ = dev_type
    ptr = int(storage.data_ptr())
    nbytes = int(storage.nbytes())
    return dev_str, ptr, nbytes, storage


def storage_identity(tensor: Any) -> tuple[str, int, int]:
    """Return `(device_str, storage_data_ptr, storage_nbytes)` for deduplication."""
    dev_str, ptr, nbytes, _ = _storage_info(tensor)
    return (dev_str, ptr, nbytes)


def views_overlap(a: Any, b: Any) -> bool:
    """Exact physical byte-interval overlap test between two strided tensor views."""
    dev_a, ptr_a, nbytes_a, _ = _storage_info(a)
    dev_b, ptr_b, nbytes_b, _ = _storage_info(b)
    if dev_a != dev_b or nbytes_a == 0 or nbytes_b == 0:
        return False
    # Fast reject if storage address ranges are completely disjoint.
    if ptr_a + nbytes_a <= ptr_b or ptr_b + nbytes_b <= ptr_a:
        return False

    runs_a = selected_byte_runs(
        tuple(int(d) for d in a.shape),
        tuple(int(s) for s in a.stride()),
        int(a.storage_offset()),
        _element_size(a),
    )
    runs_b = selected_byte_runs(
        tuple(int(d) for d in b.shape),
        tuple(int(s) for s in b.stride()),
        int(b.storage_offset()),
        _element_size(b),
    )
    if not runs_a or not runs_b:
        return False

    # Shift to absolute pointer coordinates and run O(M + N) two-pointer intersection.
    ia = 0
    ib = 0
    len_a = len(runs_a)
    len_b = len(runs_b)
    while ia < len_a and ib < len_b:
        a_start = ptr_a + runs_a[ia][0]
        a_end = ptr_a + runs_a[ia][1]
        b_start = ptr_b + runs_b[ib][0]
        b_end = ptr_b + runs_b[ib][1]
        if a_start < b_end and b_start < a_end:
            return True
        if a_end <= b_start:
            ia += 1
        else:
            ib += 1
    return False


def copy_u8_to_bytes_zero_copy(cpu_u8_contig: Any) -> bytes:
    """Extract bytes from a contiguous CPU uint8 tensor without `.tolist()` heap blowup."""
    n = int(cpu_u8_contig.numel())
    if n == 0:
        return b""
    ptr = int(cpu_u8_contig.data_ptr())
    if ptr == 0:
        raise ValueError("Nonempty CPU uint8 tensor has no data pointer")
    return bytes(memoryview((ctypes.c_uint8 * n).from_address(ptr)))


def _validate_tensor_for_storage_graph(tensor: Any, path: str) -> int | str | None:
    dev_type, dev_str = _device_type_and_str(tensor.device)
    if dev_type == "meta":
        raise UnsupportedTensorLayoutError(
            f"meta tensor at {path} has no physical storage", code="meta_tensor_unsupported"
        )
    if getattr(tensor, "is_quantized", False):
        raise UnsupportedTensorLayoutError(
            f"quantized tensor at {path} is unsupported", code="quantized_tensor_unsupported"
        )
    layout = getattr(tensor, "layout", None)
    if layout is not None and "strided" not in str(layout).lower():
        raise UnsupportedTensorLayoutError(
            f"non-strided layout {layout!r} at {path}", code="non_strided_layout_unsupported"
        )
    npu_format: int | str | None = None
    if dev_type == "npu":
        fmt_attr = getattr(tensor, "npu_format", None)
        if callable(fmt_attr):
            npu_format = fmt_attr()
        elif fmt_attr is not None:
            npu_format = fmt_attr
        elif "torch_npu" in sys.modules:
            torch_npu_mod = sys.modules["torch_npu"]
            get_fmt = getattr(torch_npu_mod, "get_npu_format", None)
            if callable(get_fmt):
                npu_format = get_fmt(tensor)
        if npu_format is not None and npu_format not in _ALLOWED_NPU_FORMATS:
            raise UnsupportedTensorLayoutError(
                f"private NPU format {npu_format!r} on {dev_str} at {path}; only ND/NCHW/NHWC supported",
                code="private_npu_format_unsupported",
            )
    return npu_format


def _read_storage_runs_bytes(
    storage: Any,
    runs: Sequence[tuple[int, int]],
    *,
    device_type: str | None = None,
    torch_mod: Any | None = None,
) -> bytes:
    """Copy ONLY the specified physical byte runs `[start, end)` out of `storage`."""
    if not runs:
        return b""
    dev_obj = getattr(storage, "device", None)
    is_cpu = dev_obj.type == "cpu" if hasattr(dev_obj, "type") else (device_type == "cpu")
    if is_cpu:
        ptr = int(storage.data_ptr())
        if ptr == 0:
            raise ValueError("Nonempty CPU storage has no data pointer")
        return b"".join(
            bytes(memoryview((ctypes.c_uint8 * (end - start)).from_address(ptr + start)))
            for start, end in runs
            if end > start
        )

    # Real torch device storage: view as flat uint8 tensor and transfer ONLY active runs.
    t_mod = lazy_import_torch(torch_mod)
    u8_view = t_mod.empty((0,), dtype=t_mod.uint8, device=storage.device).set_(
        storage, 0, (int(storage.nbytes()),), (1,)
    )
    chunks = []
    for start, end in runs:
        if end <= start:
            continue
        cpu_slice = u8_view[start:end].detach().to(device="cpu", copy=True).contiguous()
        chunks.append(copy_u8_to_bytes_zero_copy(cpu_slice))
    return b"".join(chunks)


def _write_storage_runs_bytes(
    storage: Any,
    device_type: str,
    runs: Sequence[tuple[int, int]],
    payload: bytes,
    *,
    torch_mod: Any | None = None,
) -> int:
    """Write packed `payload` back into exact `runs` byte spans on `storage`."""
    expected = sum(end - start for start, end in runs)
    if len(payload) != expected:
        raise ValueError(f"Payload length {len(payload)} != expected active spans {expected}")
    if expected == 0:
        return 0

    if device_type == "cpu":
        ptr = int(storage.data_ptr())
        if ptr != 0:
            offset = 0
            for start, end in runs:
                span = end - start
                if span <= 0:
                    continue
                dst = (ctypes.c_uint8 * span).from_address(ptr + start)
                ctypes.memmove(dst, payload[offset : offset + span], span)
                offset += span
            return expected

    t_mod = lazy_import_torch(torch_mod)
    u8_view = t_mod.empty((0,), dtype=t_mod.uint8, device=storage.device).set_(
        storage, 0, (int(storage.nbytes()),), (1,)
    )
    offset = 0
    for start, end in runs:
        span = end - start
        if span <= 0:
            continue
        src_cpu = t_mod.frombuffer(bytearray(payload[offset : offset + span]), dtype=t_mod.uint8)
        u8_view[start:end].copy_(src_cpu.to(device=storage.device))
        offset += span
    return expected


class StorageGraph:
    """Deduplicated strided storage graph with active-span pruning and budget enforcement."""

    @classmethod
    def capture(
        cls,
        tree: Any,
        *,
        capture_full_storage: bool = False,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        gap_merge_bytes: int = DEFAULT_GAP_MERGE_BYTES,
        include_payload: bool = True,
        skip_predicate: Callable[[str, Any], bool] | None = None,
        torch_mod: Any | None = None,
    ) -> StorageSnapshot:
        """Capture a deduplicated `StorageSnapshot` pruning unreferenced storage gaps."""
        if max_snapshot_bytes < 0:
            raise ValueError(f"max_snapshot_bytes must be >= 0, got {max_snapshot_bytes}")
        if gap_merge_bytes < 0:
            raise ValueError(f"gap_merge_bytes must be >= 0, got {gap_merge_bytes}")

        leaves, tree_spec = flatten_tree_with_paths(
            tree, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=torch_mod)
        )

        # Map storage identity -> (storage_key, storage_obj, device_str, dev_type, ptr, orig_nbytes, raw_runs)
        storage_map: dict[tuple[str, int, int], dict[str, Any]] = {}
        views: list[TensorViewRecord] = []
        non_tensor_leaves: list[tuple[int, Any]] = []
        view_leaf_indices: list[tuple[int, str]] = []

        for leaf_idx, (path, val) in enumerate(leaves):
            if not is_tensor_like(val, torch_mod=torch_mod):
                non_tensor_leaves.append((leaf_idx, val))
                continue
            if skip_predicate is not None and skip_predicate(path, val):
                non_tensor_leaves.append((leaf_idx, val))
                continue

            npu_format = _validate_tensor_for_storage_graph(val, path)
            dev_str, ptr, orig_nbytes, storage_obj = _storage_info(val)
            ident = (dev_str, ptr, orig_nbytes)
            if ident not in storage_map:
                storage_key = f"st_{len(storage_map):04d}"
                storage_map[ident] = {
                    "storage_key": storage_key,
                    "storage": storage_obj,
                    "device": dev_str,
                    "data_ptr": ptr,
                    "orig_nbytes": orig_nbytes,
                    "raw_runs": [],
                }
            entry = storage_map[ident]

            shape = tuple(int(d) for d in val.shape)
            stride = tuple(int(s) for s in val.stride())
            storage_offset = int(val.storage_offset())
            elem_size = _element_size(val)
            view_runs = selected_byte_runs(shape, stride, storage_offset, elem_size)
            entry["raw_runs"].extend(view_runs)

            is_conj_fn = getattr(val, "is_conj", None)
            is_neg_fn = getattr(val, "is_neg", None)
            view_record = TensorViewRecord(
                path=path,
                storage_key=entry["storage_key"],
                dtype_name=_dtype_name(val.dtype),
                element_size=elem_size,
                shape=shape,
                stride=stride,
                storage_offset=storage_offset,
                is_conj=bool(is_conj_fn()) if callable(is_conj_fn) else bool(is_conj_fn),
                is_neg=bool(is_neg_fn()) if callable(is_neg_fn) else bool(is_neg_fn),
                requires_grad=bool(getattr(val, "requires_grad", False)),
                device=dev_str,
                npu_format=npu_format,
            )
            views.append(view_record)
            view_leaf_indices.append((leaf_idx, entry["storage_key"]))

        # Finalize active runs and enforce max_snapshot_bytes BEFORE copying any storage bytes.
        planned: list[tuple[dict[str, Any], tuple[tuple[int, int], ...], int]] = []
        total_captured = 0
        total_orig = 0
        for entry in storage_map.values():
            orig_nbytes = int(entry["orig_nbytes"])
            total_orig += orig_nbytes
            if capture_full_storage:
                active_runs = ((0, orig_nbytes),) if orig_nbytes > 0 else ()
            else:
                active_runs = merge_byte_runs(
                    entry["raw_runs"],
                    max_gap_bytes=gap_merge_bytes,
                    upper_bound=orig_nbytes,
                )
            captured_nbytes = sum(end - start for start, end in active_runs)
            total_captured += captured_nbytes
            planned.append((entry, active_runs, captured_nbytes))

        if total_captured > max_snapshot_bytes:
            raise SnapshotBudgetExceededError(
                required_bytes=total_captured, budget_bytes=max_snapshot_bytes
            )

        blocks: list[StorageBlockRecord] = []
        for entry, active_runs, captured_nbytes in planned:
            if include_payload:
                raw_bytes = _read_storage_runs_bytes(
                    entry["storage"],
                    active_runs,
                    device_type=str(entry["device"]).split(":", 1)[0],
                    torch_mod=torch_mod,
                )
                digest = hashlib.sha256(raw_bytes).hexdigest()
                payload: bytes | None = raw_bytes
            else:
                digest = hashlib.sha256(b"").hexdigest()
                payload = None
            blocks.append(
                StorageBlockRecord(
                    storage_key=entry["storage_key"],
                    device=entry["device"],
                    data_ptr=entry["data_ptr"],
                    orig_storage_nbytes=entry["orig_nbytes"],
                    active_runs=active_runs,
                    captured_nbytes=captured_nbytes,
                    payload=payload,
                    sha256=digest,
                    full_storage_captured=capture_full_storage,
                )
            )

        return StorageSnapshot(
            blocks=tuple(blocks),
            views=tuple(views),
            non_tensor_leaves=tuple(non_tensor_leaves),
            view_leaf_indices=tuple(view_leaf_indices),
            tree_spec=tree_spec,
            total_captured_bytes=total_captured,
            total_orig_storage_bytes=total_orig,
            capture_full_storage=capture_full_storage,
        )

    @classmethod
    def restore_in_place(
        cls,
        snapshot: StorageSnapshot,
        live_targets: Mapping[str, Any] | Any,
        *,
        torch_mod: Any | None = None,
    ) -> int:
        """Restore captured active byte runs in-place without touching unreferenced spans."""
        block_by_key = {b.storage_key: b for b in snapshot.blocks}
        storage_by_key: dict[str, tuple[Any, str]] = {}

        if isinstance(live_targets, Mapping) and all(k in live_targets for k in block_by_key):
            for key, obj in live_targets.items():
                if is_tensor_like(obj, torch_mod=torch_mod):
                    for view in (v for v in snapshot.views if v.storage_key == key):
                        _verify_restore_view(view, obj)
                    dev_type, _ = _device_type_and_str(obj.device)
                    storage_by_key[str(key)] = (obj.untyped_storage(), dev_type)
                else:
                    dev_type, _ = _device_type_and_str(getattr(obj, "device", "cpu"))
                    storage_by_key[str(key)] = (obj, dev_type)
        else:
            leaves, _ = flatten_tree_with_paths(
                live_targets, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=torch_mod)
            )
            for (leaf_idx, storage_key), view in zip(snapshot.view_leaf_indices, snapshot.views, strict=True):
                if leaf_idx >= len(leaves):
                    raise ValueError(f"Live target leaf index {leaf_idx} out of range")
                tensor_obj = leaves[leaf_idx][1]
                if not is_tensor_like(tensor_obj, torch_mod=torch_mod):
                    raise TypeError(f"Expected tensor at leaf index {leaf_idx} for {storage_key}")
                _verify_restore_view(view, tensor_obj)
                dev_type, _ = _device_type_and_str(tensor_obj.device)
                storage_by_key[storage_key] = (tensor_obj.untyped_storage(), dev_type)

        for key, block in block_by_key.items():
            if block.payload is None:
                raise ValueError(f"StorageBlockRecord {key!r} has no payload to restore")
            if key not in storage_by_key:
                raise KeyError(f"Missing live target storage for key {key!r}")
            storage_obj, _ = storage_by_key[key]
            if block.active_runs and block.active_runs[-1][1] > storage_obj.nbytes():
                raise UnsupportedTensorLayoutError(
                    f"Live storage {key!r} is smaller than the captured byte range",
                    code="storage_view_layout_mismatch",
                )

        restored_total = 0
        for key, block in block_by_key.items():
            assert block.payload is not None
            storage_obj, dev_type = storage_by_key[key]
            restored_total += _write_storage_runs_bytes(
                storage_obj,
                dev_type,
                block.active_runs,
                block.payload,
                torch_mod=torch_mod,
            )
        return restored_total

    @classmethod
    def reconstruct_tree(
        cls,
        snapshot: StorageSnapshot,
        *,
        target_device: str | None = None,
        torch_mod: Any | None = None,
    ) -> Any:
        """Reconstruct a live tensor tree sharing freshly allocated storages bit-for-bit."""
        t_mod = lazy_import_torch(torch_mod)
        storages: dict[str, Any] = {}
        for block in snapshot.blocks:
            if block.payload is None:
                raise ValueError(f"StorageBlockRecord {block.storage_key!r} has no payload")
            dev = target_device or block.device
            dev_type = dev.split(":", 1)[0]
            u8_buf = t_mod.zeros((block.orig_storage_nbytes,), dtype=t_mod.uint8, device=dev)
            storage = u8_buf.untyped_storage()
            _write_storage_runs_bytes(
                storage, dev_type, block.active_runs, block.payload, torch_mod=t_mod
            )
            storages[block.storage_key] = storage

        total_leaves = snapshot.tree_spec.leaf_count
        rebuilt: list[Any] = [None] * total_leaves
        for idx, val in snapshot.non_tensor_leaves:
            rebuilt[idx] = val

        for (leaf_idx, _), view in zip(snapshot.view_leaf_indices, snapshot.views, strict=True):
            dtype_obj = getattr(t_mod, view.dtype_name)
            dev = target_device or view.device
            tensor = t_mod.empty((0,), dtype=dtype_obj, device=dev).set_(
                storages[view.storage_key],
                view.storage_offset,
                view.shape,
                view.stride,
            )
            if view.is_neg and hasattr(tensor, "neg_"):
                tensor = tensor.neg()
            if view.is_conj and hasattr(tensor, "conj"):
                tensor = tensor.conj()
            if view.requires_grad and hasattr(tensor, "requires_grad_"):
                tensor.requires_grad_(True)
            rebuilt[leaf_idx] = tensor

        return unflatten_tree(rebuilt, snapshot.tree_spec)


def _vectorized_ulp_diff_f64(a_f64: Any, b_f64: Any, torch_mod: Any) -> Any:
    """Fully vectorized IEEE-754 float64 ULP distance using signed int64 order bijection.

    Avoids int64 subtraction overflow across zero by splitting high/low halves safely
    and saturating at int64 max without any Python element loop.
    """
    ia = a_f64.contiguous().view(torch_mod.int64)
    ib = b_f64.contiguous().view(torch_mod.int64)
    sign_mask = -(1 << 63)
    oa = torch_mod.where(ia < 0, sign_mask - ia, ia)
    ob = torch_mod.where(ib < 0, sign_mask - ib, ib)
    hi = torch_mod.maximum(oa, ob)
    lo = torch_mod.minimum(oa, ob)
    # Prevent signed int64 overflow when hi >= 0 and lo < 0 by halving before subtracting.
    int64_max = (1 << 63) - 1
    cross_zero = (hi >= 0) & (lo < 0)
    # For same-sign values hi - lo is always in [0, int64_max].
    same_sign_diff = torch_mod.where(cross_zero, torch_mod.zeros_like(hi), hi - lo)
    # For cross-zero values, exact distance is hi + (-lo); check if hi > int64_max + lo.
    neg_lo = torch_mod.where(
        cross_zero,
        torch_mod.where(lo == sign_mask, torch_mod.full_like(lo, int64_max), -lo),
        torch_mod.zeros_like(lo),
    )
    overflow = cross_zero & (hi > (int64_max - neg_lo))
    cross_diff = torch_mod.where(
        overflow,
        torch_mod.full_like(hi, int64_max),
        hi + neg_lo,
    )
    return torch_mod.where(cross_zero, cross_diff, same_sign_diff)


def require_torch_tensor(tensor: Any, torch_mod: Any) -> None:
    """Validate the numeric debugger's tensor protocol before inspecting evidence."""
    tensor_type = getattr(torch_mod, "Tensor", None)
    if not isinstance(tensor_type, type) or not isinstance(tensor, tensor_type):
        raise TypeError(f"Numerical debugger operations require a torch.Tensor, got {type(tensor).__name__}.")


def compare_tensors(
    reference: Any,
    target: Any,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    torch_mod: Any | None = None,
) -> TensorComparisonMetrics:
    """Compute vectorized discrepancy metrics for two `torch.Tensor` observations."""
    t_mod = lazy_import_torch(torch_mod)
    require_torch_tensor(reference, t_mod)
    require_torch_tensor(target, t_mod)
    ref_shape = tuple(int(d) for d in reference.shape)
    tgt_shape = tuple(int(d) for d in target.shape)
    ref_dtype = _dtype_name(reference.dtype)
    tgt_dtype = _dtype_name(target.dtype)
    if ref_shape != tgt_shape or ref_dtype != tgt_dtype:
        return TensorComparisonMetrics(
            numeric_issue="shape_or_dtype_mismatch",
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=None,
            ulp_max=0,
            nonfinite_mismatch_count=0,
            mismatch_count=1,
        )

    return _compare_torch_tensors(reference, target, atol=atol, rtol=rtol, torch_mod=t_mod)


def _classify_numeric_issue(
    *,
    target_has_nan: bool,
    target_has_inf: bool,
    nonfinite_mismatch_count: int,
    ref_l2: float,
    tgt_l2: float,
    max_abs_err: float,
    rel_l2_err: float,
    mismatch_count: int,
    atol: float,
    rtol: float,
) -> NumericIssueKind:
    if target_has_nan and nonfinite_mismatch_count > 0:
        return "target_nan"
    if target_has_inf and nonfinite_mismatch_count > 0:
        return "target_inf"
    if nonfinite_mismatch_count > 0:
        return "nonfinite_mismatch"
    if ref_l2 > 0.0 and tgt_l2 == 0.0:
        return "target_zero_norm"
    if mismatch_count > 0 or (max_abs_err > atol and rel_l2_err > rtol):
        return "value_diverged"
    return "none"


def _compare_torch_tensors(
    reference: Any,
    target: Any,
    *,
    atol: float,
    rtol: float,
    torch_mod: Any,
) -> TensorComparisonMetrics:
    if int(reference.numel()) == 0:
        return TensorComparisonMetrics(
            numeric_issue="none",
            max_abs_err=0.0,
            rel_l2_err=0.0,
            cosine_sim=1.0,
            ulp_max=0,
            nonfinite_mismatch_count=0,
            mismatch_count=0,
        )

    if reference.is_complex():
        reference = torch_mod.view_as_real(reference.detach().to("cpu").resolve_conj())
        target = torch_mod.view_as_real(target.detach().to("cpu").resolve_conj())

    ref_f64 = reference.detach().to(device="cpu", dtype=torch_mod.float64).reshape(-1)
    tgt_f64 = target.detach().to(device="cpu", dtype=torch_mod.float64).reshape(-1)

    ref_nan = torch_mod.isnan(ref_f64)
    tgt_nan = torch_mod.isnan(tgt_f64)
    ref_posinf = torch_mod.isposinf(ref_f64)
    tgt_posinf = torch_mod.isposinf(tgt_f64)
    ref_neginf = torch_mod.isneginf(ref_f64)
    tgt_neginf = torch_mod.isneginf(tgt_f64)

    nf_mismatch = (ref_nan != tgt_nan) | (ref_posinf != tgt_posinf) | (ref_neginf != tgt_neginf)
    nonfinite_mismatch_count = int(nf_mismatch.sum().item())
    target_has_nan = bool((tgt_nan & (~ref_nan)).any().item())
    target_has_inf = bool(((tgt_posinf | tgt_neginf) & (~(ref_posinf | ref_neginf))).any().item())

    both_finite = torch_mod.isfinite(ref_f64) & torch_mod.isfinite(tgt_f64)
    if bool(both_finite.any().item()):
        rf = ref_f64[both_finite]
        tf = tgt_f64[both_finite]
        diff = (rf - tf).abs()
        max_abs_err = float(diff.max().item())
        ref_l2 = float(torch_mod.linalg.vector_norm(rf, ord=2).item())
        tgt_l2 = float(torch_mod.linalg.vector_norm(tf, ord=2).item())
        diff_l2 = float(torch_mod.linalg.vector_norm(rf - tf, ord=2).item())
        rel_l2_err = 0.0 if ref_l2 == 0.0 and diff_l2 == 0.0 else (diff_l2 / max(ref_l2, 1e-12))
        if ref_l2 > 0.0 and tgt_l2 > 0.0:
            cosine_sim: float | None = float(torch_mod.dot(rf, tf).item() / (ref_l2 * tgt_l2))
        else:
            cosine_sim = 1.0 if (ref_l2 == 0.0 and tgt_l2 == 0.0) else None
        ulps = _vectorized_ulp_diff_f64(rf, tf, torch_mod)
        ulp_max = int(ulps.max().item())
        mismatch_mask = diff > (atol + rtol * rf.abs())
        mismatch_count = int(mismatch_mask.sum().item()) + nonfinite_mismatch_count
    else:
        max_abs_err = float("inf") if nonfinite_mismatch_count > 0 else 0.0
        rel_l2_err = float("inf") if nonfinite_mismatch_count > 0 else 0.0
        ref_l2 = 0.0
        tgt_l2 = 0.0
        cosine_sim = None
        ulp_max = 0
        mismatch_count = nonfinite_mismatch_count

    issue = _classify_numeric_issue(
        target_has_nan=target_has_nan,
        target_has_inf=target_has_inf,
        nonfinite_mismatch_count=nonfinite_mismatch_count,
        ref_l2=ref_l2,
        tgt_l2=tgt_l2,
        max_abs_err=max_abs_err,
        rel_l2_err=rel_l2_err,
        mismatch_count=mismatch_count,
        atol=atol,
        rtol=rtol,
    )
    return TensorComparisonMetrics(
        numeric_issue=issue,
        max_abs_err=max_abs_err,
        rel_l2_err=rel_l2_err,
        cosine_sim=cosine_sim,
        ulp_max=ulp_max,
        nonfinite_mismatch_count=nonfinite_mismatch_count,
        mismatch_count=mismatch_count,
    )


# Convenience alias so callers migrating from `collections.namedtuple` checks remain readable.
_ = collections.namedtuple


@dataclass(frozen=True, slots=True)
class StorageObservation:
    """One tensor's recorded allocation and optional observed byte digest."""

    name: str
    device: str
    data_ptr: int
    nbytes: int
    allocation_id: str | None
    sha256: str | None

    @property
    def address(self) -> tuple[str, int]:
        return self.device, self.data_ptr


@dataclass(frozen=True, slots=True)
class StorageEvidence:
    """Storage observations from a single address space identified by a capture scope."""

    scope: str
    tensors: tuple[StorageObservation, ...]


@dataclass(frozen=True, slots=True)
class StorageChange:
    name: str
    identity: Literal["same_allocation", "rebound", "same_address", "unavailable"]
    bytes_changed: bool | None


@dataclass(frozen=True, slots=True)
class StorageInventory:
    tensors: int
    storages: int
    observed_bytes: int
    alias_groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class MemoryEvidenceReport:
    before: StorageInventory
    after: StorageInventory | None
    changes: tuple[StorageChange, ...]


def parse_storage_evidence(value: object) -> StorageEvidence:
    """Validate debugger storage snapshot JSON at ingress."""
    if not isinstance(value, Mapping) or not isinstance(value.get("tensors"), list):
        raise ValueError("Storage evidence requires an object with a tensors array.")
    scope = value.get("scope")
    if type(scope) is not str or not scope.strip():
        raise ValueError("Storage evidence requires a nonempty address-space scope.")
    entries = {}
    for entry in value["tensors"]:
        if not isinstance(entry, Mapping):
            raise ValueError("Each storage observation must be an object.")
        name, device = entry.get("name"), entry.get("device")
        ptr, nbytes = entry.get("data_ptr"), entry.get("nbytes")
        allocation, digest = entry.get("allocation_id"), entry.get("sha256")
        if (
            type(name) is not str or not name or name in entries
            or type(device) is not str or not device
            or type(ptr) is not int or ptr <= 0
            or type(nbytes) is not int or nbytes < 0
            or (allocation is not None and (type(allocation) is not str or not allocation))
            or (digest is not None and (type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest)))
        ):
            raise ValueError("Storage evidence has an invalid or duplicate tensor observation.")
        entries[name] = StorageObservation(name, device, ptr, nbytes, allocation, digest)
    if not entries:
        raise ValueError("Storage evidence requires at least one observation.")
    return StorageEvidence(scope, tuple(entries.values()))


def compare_storage_evidence(before: StorageEvidence, after: StorageEvidence) -> tuple[StorageChange, ...]:
    """Compare observed addresses and byte digests from comparable capture scopes."""
    left = {record.name: record for record in before.tensors}
    right = {record.name: record for record in after.tensors}
    changes = []
    for name in dict.fromkeys((*left, *right)):
        a, b = left.get(name), right.get(name)
        if a is None or b is None or before.scope != after.scope:
            changes.append(StorageChange(name, "unavailable", None))
            continue
        identity: Literal["same_allocation", "rebound", "same_address", "unavailable"]
        if a.address != b.address or (a.allocation_id and b.allocation_id and a.allocation_id != b.allocation_id):
            identity = "rebound"
        elif a.allocation_id and a.allocation_id == b.allocation_id:
            identity = "same_allocation"
        else:
            identity = "same_address"
        comparable = a.nbytes == b.nbytes and a.sha256 is not None and b.sha256 is not None
        changes.append(StorageChange(name, identity, a.sha256 != b.sha256 if comparable else None))
    return tuple(changes)


def _storage_inventory(snapshot: StorageEvidence) -> StorageInventory:
    groups: dict[tuple[str, int], list[StorageObservation]] = {}
    for item in snapshot.tensors:
        groups.setdefault(item.address, []).append(item)
    if any(len({item.nbytes for item in group}) != 1 for group in groups.values()):
        raise ValueError("Aliased storage observations disagree on allocation size.")
    return StorageInventory(
        len(snapshot.tensors), len(groups), sum(group[0].nbytes for group in groups.values()),
        tuple(tuple(item.name for item in group) for group in groups.values() if len(group) > 1),
    )


def inspect_memory_evidence(before: StorageEvidence, after: StorageEvidence | None) -> MemoryEvidenceReport:
    return MemoryEvidenceReport(
        _storage_inventory(before), _storage_inventory(after) if after is not None else None,
        compare_storage_evidence(before, after) if after is not None else (),
    )


@dataclass(frozen=True, slots=True)
class ArchivedTensorMemory:
    name: str
    dtype: str
    shape: tuple[int, ...]
    logical_bytes: int


@dataclass(frozen=True, slots=True)
class ArchivedMemoryReport:
    before: tuple[ArchivedTensorMemory, ...]
    after: tuple[ArchivedTensorMemory, ...] | None
    storage_identity: None = None


def inspect_archived_memory(
    before: Mapping[str, ArchivedTensor], after: Mapping[str, ArchivedTensor] | None,
) -> ArchivedMemoryReport:
    """Report logical tensor sizes for files without runtime storage addresses."""
    def inventory(tensors: Mapping[str, ArchivedTensor]) -> tuple[ArchivedTensorMemory, ...]:
        return tuple(
            ArchivedTensorMemory(name, tensor.dtype, tensor.shape, len(tensor.data))
            for name, tensor in tensors.items()
        )

    return ArchivedMemoryReport(inventory(before), inventory(after) if after is not None else None)
