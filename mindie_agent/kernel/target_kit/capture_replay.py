# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Framework-agnostic layer input capture/replay, MoE routing histogram analyzer, and Schulman k3 KL logits verifier."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from mindie_agent.contracts.kernel import require_sha256

CAPTURE_MANIFEST_SCHEMA: str = "mindie-capture-manifest/1"
HBM_TRAFFIC_MISPREDICTION_RATIO: float = 1.25
RoutingRegime = Literal["uniform", "moderately_skewed", "highly_concentrated"]

_TENSOR_TAG_KEY: str = "__mindie_captured_tensor__"
_OPAQUE_TAG_KEY: str = "__mindie_captured_opaque__"
_ADAPTER_TAG_KEY: str = "__mindie_captured_adapter__"
_DEFAULT_LOGITS_CHUNK_POSITIONS: int = 128
_SAFE_PRIMITIVE_TYPES: tuple[type[object], ...] = (bool, int, float, str, bytes)
_SHA256_CHUNK_BYTES: int = 1 << 20


@runtime_checkable
class CaptureAdapter(Protocol):
    """Protocol for serializing and reconstructing engine-specific objects without engine imports."""

    def can_handle(self, obj: Any) -> bool: ...

    def to_payload(self, obj: Any) -> Mapping[str, Any]: ...

    def from_payload(self, payload: Mapping[str, Any]) -> Any: ...


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_real(value: object) -> bool:
    return (type(value) is int or type(value) is float) and math.isfinite(float(value))


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _sha256_file_bytes(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = rank - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


# ---------------------------------------------------------------------------
# 1. Real Layer Input Capture, Manifest Integrity & Stride-Exact NPU Replay
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TensorMeta:
    """Exact tensor geometry, layout stride, and memory footprint metadata."""

    name: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str
    is_contiguous: bool
    numel: int
    nbytes: int
    storage_offset: int = 0

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError(f"TensorMeta.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.shape, tuple) or not all(_is_int(d) and d >= 0 for d in self.shape):
            raise ValueError(f"TensorMeta.shape must be a tuple of non-negative ints, got {self.shape!r}")
        if not isinstance(self.stride, tuple) or not all(_is_int(s) and s >= 0 for s in self.stride):
            raise ValueError(f"TensorMeta.stride must be a tuple of non-negative ints, got {self.stride!r}")
        if len(self.shape) != len(self.stride):
            raise ValueError(
                f"TensorMeta shape/stride rank mismatch: shape={self.shape!r}, stride={self.stride!r}"
            )
        if type(self.dtype) is not str or not self.dtype.strip():
            raise ValueError(f"TensorMeta.dtype must be a non-empty string, got {self.dtype!r}")
        if type(self.device) is not str or not self.device.strip():
            raise ValueError(f"TensorMeta.device must be a non-empty string, got {self.device!r}")
        if type(self.is_contiguous) is not bool:
            raise ValueError(f"TensorMeta.is_contiguous must be a bool, got {self.is_contiguous!r}")
        if not _is_int(self.numel) or self.numel < 0:
            raise ValueError(f"TensorMeta.numel must be a non-negative int, got {self.numel!r}")
        if not _is_int(self.nbytes) or self.nbytes < 0:
            raise ValueError(f"TensorMeta.nbytes must be a non-negative int, got {self.nbytes!r}")
        if not _is_int(self.storage_offset) or self.storage_offset < 0:
            raise ValueError(
                f"TensorMeta.storage_offset must be a non-negative int, got {self.storage_offset!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "stride": list(self.stride),
            "dtype": self.dtype,
            "device": self.device,
            "is_contiguous": self.is_contiguous,
            "numel": self.numel,
            "nbytes": self.nbytes,
            "storage_offset": self.storage_offset,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TensorMeta:
        if not isinstance(raw, Mapping):
            raise ValueError(f"TensorMeta payload must be a mapping, got {type(raw).__name__}")
        required = ("name", "shape", "stride", "dtype", "device", "is_contiguous", "numel", "nbytes")
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"TensorMeta missing required keys: {missing}")
        shape_raw = raw["shape"]
        stride_raw = raw["stride"]
        if not isinstance(shape_raw, (list, tuple)) or not isinstance(stride_raw, (list, tuple)):
            raise ValueError("TensorMeta shape and stride must be sequences of ints")
        storage_offset = raw.get("storage_offset", 0)
        return cls(
            name=raw["name"],
            shape=tuple(shape_raw),
            stride=tuple(stride_raw),
            dtype=raw["dtype"],
            device=raw["device"],
            is_contiguous=raw["is_contiguous"],
            numel=raw["numel"],
            nbytes=raw["nbytes"],
            storage_offset=storage_offset,
        )


@dataclass(frozen=True, slots=True)
class CapturedCallRecord:
    """Immutable manifest entry for a single captured module forward invocation."""

    call_index: int
    module_name: str
    inputs: tuple[TensorMeta, ...]
    kwargs_meta: tuple[TensorMeta, ...]
    outputs: tuple[TensorMeta, ...]
    payload_file: str | None
    payload_sha256: str | None

    def __post_init__(self) -> None:
        if not _is_int(self.call_index) or self.call_index < 0:
            raise ValueError(f"call_index must be a non-negative int, got {self.call_index!r}")
        if type(self.module_name) is not str or not self.module_name.strip():
            raise ValueError(f"module_name must be a non-empty string, got {self.module_name!r}")
        for field_name, items in (
            ("inputs", self.inputs),
            ("kwargs_meta", self.kwargs_meta),
            ("outputs", self.outputs),
        ):
            if not isinstance(items, tuple) or not all(isinstance(m, TensorMeta) for m in items):
                raise ValueError(f"{field_name} must be a tuple of TensorMeta")
        if (self.payload_file is None) != (self.payload_sha256 is None):
            raise ValueError("payload_file and payload_sha256 must either both be None or both be set")
        if self.payload_file is not None:
            if type(self.payload_file) is not str or not self.payload_file.strip():
                raise ValueError(f"invalid payload_file: {self.payload_file!r}")
            assert self.payload_sha256 is not None
            require_sha256(self.payload_sha256)

    def to_dict(self) -> dict[str, object]:
        return {
            "call_index": self.call_index,
            "module_name": self.module_name,
            "inputs": [m.to_dict() for m in self.inputs],
            "kwargs_meta": [m.to_dict() for m in self.kwargs_meta],
            "outputs": [m.to_dict() for m in self.outputs],
            "payload_file": self.payload_file,
            "payload_sha256": self.payload_sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CapturedCallRecord:
        if not isinstance(raw, Mapping):
            raise ValueError(f"CapturedCallRecord payload must be a mapping, got {type(raw).__name__}")
        required = (
            "call_index",
            "module_name",
            "inputs",
            "kwargs_meta",
            "outputs",
            "payload_file",
            "payload_sha256",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"CapturedCallRecord missing required keys: {missing}")
        return cls(
            call_index=raw["call_index"],
            module_name=raw["module_name"],
            inputs=tuple(TensorMeta.from_dict(item) for item in raw["inputs"]),
            kwargs_meta=tuple(TensorMeta.from_dict(item) for item in raw["kwargs_meta"]),
            outputs=tuple(TensorMeta.from_dict(item) for item in raw["outputs"]),
            payload_file=raw["payload_file"],
            payload_sha256=raw["payload_sha256"],
        )


@dataclass(frozen=True, slots=True)
class CaptureManifest:
    """Validated top-level capture manifest loaded from manifest.json."""

    schema_version: str
    name: str
    module_class: str
    calls: tuple[CapturedCallRecord, ...]
    manifest_path: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CAPTURE_MANIFEST_SCHEMA:
            raise ValueError(
                f"unsupported capture manifest schema_version {self.schema_version!r}; "
                f"expected {CAPTURE_MANIFEST_SCHEMA!r}"
            )
        if type(self.name) is not str or not self.name.strip():
            raise ValueError(f"manifest name must be a non-empty string, got {self.name!r}")
        if type(self.module_class) is not str or not self.module_class.strip():
            raise ValueError(f"manifest module_class must be a non-empty string, got {self.module_class!r}")
        if not isinstance(self.calls, tuple) or not all(isinstance(c, CapturedCallRecord) for c in self.calls):
            raise ValueError("manifest calls must be a tuple of CapturedCallRecord")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "module_class": self.module_class,
            "calls": [c.to_dict() for c in self.calls],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, manifest_path: Path | None = None) -> CaptureManifest:
        if not isinstance(raw, Mapping):
            raise ValueError(f"manifest JSON root must be an object, got {type(raw).__name__}")
        required = ("schema_version", "name", "module_class", "calls")
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"capture manifest missing required keys: {missing}")
        if not isinstance(raw["calls"], list):
            raise ValueError("capture manifest 'calls' must be a list")
        return cls(
            schema_version=raw["schema_version"],
            name=raw["name"],
            module_class=raw["module_class"],
            calls=tuple(CapturedCallRecord.from_dict(item) for item in raw["calls"]),
            manifest_path=str(manifest_path) if manifest_path is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ReplayParityReport:
    """Structured parity and stride-preservation report from replaying a captured call."""

    call_index: int
    module_name: str
    device: str
    input_metas: tuple[TensorMeta, ...]
    kwargs_metas: tuple[TensorMeta, ...]
    strides_preserved: bool
    output_count: int
    rel_l2: float
    cosine: float
    max_abs: float
    nan_or_inf_count: int
    rel_l2_tol: float
    cosine_tol: float
    passed: bool
    failure_reasons: tuple[str, ...]
    baseline_verified: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "call_index": self.call_index,
            "module_name": self.module_name,
            "device": self.device,
            "input_metas": [m.to_dict() for m in self.input_metas],
            "kwargs_metas": [m.to_dict() for m in self.kwargs_metas],
            "strides_preserved": self.strides_preserved,
            "output_count": self.output_count,
            "rel_l2": self.rel_l2,
            "cosine": self.cosine,
            "max_abs": self.max_abs,
            "nan_or_inf_count": self.nan_or_inf_count,
            "rel_l2_tol": self.rel_l2_tol,
            "cosine_tol": self.cosine_tol,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "baseline_verified": self.baseline_verified,
        }


def _adapter_type_id(adapter: CaptureAdapter) -> str:
    cls = type(adapter)
    return f"{cls.__module__}.{cls.__qualname__}"


def _validate_adapters(adapters: Sequence[CaptureAdapter]) -> tuple[CaptureAdapter, ...]:
    if isinstance(adapters, (str, bytes)) or not isinstance(adapters, Sequence):
        raise TypeError(f"adapters must be a sequence of CaptureAdapter, got {type(adapters).__name__}")
    validated: list[CaptureAdapter] = []
    seen_types: set[str] = set()
    for adapter in adapters:
        if not isinstance(adapter, CaptureAdapter):
            raise TypeError(
                f"adapter {type(adapter).__name__} does not implement CaptureAdapter "
                "(can_handle, to_payload, from_payload)"
            )
        if not (callable(adapter.can_handle) and callable(adapter.to_payload) and callable(adapter.from_payload)):
            raise TypeError(f"adapter {type(adapter).__name__} methods must be callable")
        type_id = _adapter_type_id(adapter)
        if type_id in seen_types:
            raise ValueError(f"duplicate CaptureAdapter type {type_id!r} in adapters sequence")
        seen_types.add(type_id)
        validated.append(adapter)
    return tuple(validated)


def _match_adapter(obj: Any, adapters: Sequence[CaptureAdapter]) -> CaptureAdapter | None:
    for adapter in adapters:
        if adapter.can_handle(obj):
            return adapter
    return None


def _resolve_torch_dtype(torch_mod: Any, dtype_str: str) -> Any:
    dtype_map: dict[str, Any] = {
        "torch.float32": torch_mod.float32,
        "torch.float16": torch_mod.float16,
        "torch.bfloat16": torch_mod.bfloat16,
        "torch.float64": torch_mod.float64,
        "torch.int8": torch_mod.int8,
        "torch.uint8": torch_mod.uint8,
        "torch.int16": torch_mod.int16,
        "torch.int32": torch_mod.int32,
        "torch.int64": torch_mod.int64,
        "torch.bool": torch_mod.bool,
        "torch.complex64": torch_mod.complex64,
        "torch.complex128": torch_mod.complex128,
    }
    if dtype_str in dtype_map:
        return dtype_map[dtype_str]
    mod_vars = vars(torch_mod)
    if dtype_str == "torch.float8_e4m3fn" and "float8_e4m3fn" in mod_vars:
        return mod_vars["float8_e4m3fn"]
    if dtype_str == "torch.float8_e5m2" and "float8_e5m2" in mod_vars:
        return mod_vars["float8_e5m2"]
    raise ValueError(f"unsupported captured tensor dtype {dtype_str!r}")


def _tensor_to_meta(tensor: Any, name: str) -> TensorMeta:
    shape = tuple(int(d) for d in tensor.shape)
    stride = tuple(int(s) for s in tensor.stride())
    numel = int(tensor.numel())
    nbytes = int(numel * tensor.element_size())
    storage_offset = int(tensor.storage_offset())
    return TensorMeta(
        name=name,
        shape=shape,
        stride=stride,
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        is_contiguous=bool(tensor.is_contiguous()),
        numel=numel,
        nbytes=nbytes,
        storage_offset=storage_offset,
    )


def _extract_tensor_metas(
    obj: Any,
    prefix: str,
    out: list[TensorMeta],
    *,
    adapters: Sequence[CaptureAdapter] = (),
) -> None:
    if _is_torch_tensor(obj):
        out.append(_tensor_to_meta(obj, prefix))
        return
    adapter = _match_adapter(obj, adapters)
    if adapter is not None:
        adapted = adapter.to_payload(obj)
        if not isinstance(adapted, Mapping):
            raise TypeError(
                f"CaptureAdapter {_adapter_type_id(adapter)}.to_payload() must return a Mapping, "
                f"got {type(adapted).__name__}"
            )
        _extract_tensor_metas(adapted, prefix, out, adapters=adapters)
        return
    if isinstance(obj, Mapping):
        for key in sorted(obj.keys(), key=str):
            child_name = f"{prefix}.{key}" if prefix else str(key)
            _extract_tensor_metas(obj[key], child_name, out, adapters=adapters)
        return
    if isinstance(obj, (tuple, list)):
        for idx, item in enumerate(obj):
            child_name = f"{prefix}_{idx}" if prefix == "arg" else f"{prefix}[{idx}]"
            _extract_tensor_metas(item, child_name, out, adapters=adapters)


class _StorageCaptureTable:
    """Clones each backing tensor storage once per alias group into 1D CPU uint8 bytes."""

    __slots__ = ("_index_by_key", "storages")

    def __init__(self) -> None:
        self._index_by_key: dict[tuple[int, int, str], int] = {}
        self.storages: list[Any] = []

    def capture_tensor(self, tensor: Any) -> dict[str, Any]:
        untyped = tensor.untyped_storage()
        nbytes = int(untyped.nbytes())
        device_str = str(tensor.device)
        storage_id: int | None
        if nbytes == 0:
            storage_id = None
            storage_offset = 0
        else:
            key = (int(untyped.data_ptr()), nbytes, device_str)
            existing = self._index_by_key.get(key)
            if existing is None:
                torch_mod = sys.modules["torch"]
                raw_view = torch_mod.empty(0, dtype=torch_mod.uint8, device=tensor.device)
                raw_view.set_(untyped, 0, (nbytes,), (1,))
                storage_cpu_u8 = raw_view.detach().to(device="cpu", copy=True)
                existing = len(self.storages)
                self.storages.append(storage_cpu_u8)
                self._index_by_key[key] = existing
            storage_id = existing
            storage_offset = int(tensor.storage_offset())

        return {
            _TENSOR_TAG_KEY: True,
            "storage_id": storage_id,
            "storage_offset": storage_offset,
            "shape": [int(d) for d in tensor.shape],
            "stride": [int(s) for s in tensor.stride()],
            "dtype": str(tensor.dtype),
            "device": device_str,
            "is_contiguous": bool(tensor.is_contiguous()),
        }


def _snapshot_for_payload(
    obj: Any,
    storage_table: _StorageCaptureTable,
    adapters: Sequence[CaptureAdapter],
) -> Any:
    """Serialize tensors, primitives, containers, and adapted objects into a weights_only=True payload."""
    if _is_torch_tensor(obj):
        return storage_table.capture_tensor(obj)
    adapter = _match_adapter(obj, adapters)
    if adapter is not None:
        adapted = adapter.to_payload(obj)
        if not isinstance(adapted, Mapping):
            raise TypeError(
                f"CaptureAdapter {_adapter_type_id(adapter)}.to_payload() must return a Mapping, "
                f"got {type(adapted).__name__}"
            )
        return {
            _ADAPTER_TAG_KEY: True,
            "adapter_type": _adapter_type_id(adapter),
            "object_type": f"{type(obj).__module__}.{type(obj).__qualname__}",
            "payload": _snapshot_for_payload(dict(adapted), storage_table, adapters),
        }
    obj_type = type(obj)
    if obj is None or obj_type in _SAFE_PRIMITIVE_TYPES:
        return obj
    if obj_type is tuple:
        return tuple(_snapshot_for_payload(item, storage_table, adapters) for item in obj)
    if obj_type is list:
        return [_snapshot_for_payload(item, storage_table, adapters) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[Any, Any] = {}
        for key, value in obj.items():
            if key is not None and type(key) not in _SAFE_PRIMITIVE_TYPES:
                raise TypeError(
                    f"captured mapping keys must be safe primitives, got {type(key).__name__}"
                )
            out[key] = _snapshot_for_payload(value, storage_table, adapters)
        return out
    return {
        _OPAQUE_TAG_KEY: True,
        "type": f"{obj_type.__module__}.{obj_type.__qualname__}",
    }


def _validate_storage_list(torch_mod: Any, raw_storages: Any, label: str) -> list[Any]:
    if type(raw_storages) is not list:
        raise ValueError(f"captured payload {label!r} must be a list of 1D uint8 CPU tensors")
    for idx, item in enumerate(raw_storages):
        if not isinstance(item, torch_mod.Tensor):
            raise ValueError(f"captured payload {label}[{idx}] must be a torch.Tensor")
        if item.ndim != 1 or item.dtype != torch_mod.uint8 or item.device.type != "cpu":
            raise ValueError(
                f"captured payload {label}[{idx}] must be a 1D CPU uint8 tensor, "
                f"got shape={tuple(item.shape)} dtype={item.dtype} device={item.device}"
            )
    return raw_storages


def _validate_payload_node(torch_mod: Any, node: Any, num_storages: int, path: str) -> None:
    node_type = type(node)
    if node is None or node_type in _SAFE_PRIMITIVE_TYPES:
        return
    if node_type is tuple or node_type is list:
        for idx, item in enumerate(node):
            _validate_payload_node(torch_mod, item, num_storages, f"{path}[{idx}]")
        return
    if node_type is not dict:
        raise ValueError(f"disallowed object type {node_type.__name__} at {path} in captured payload")

    if _TENSOR_TAG_KEY in node:
        if node[_TENSOR_TAG_KEY] is not True:
            raise ValueError(f"malformed tensor tag at {path}")
        required = ("storage_id", "storage_offset", "shape", "stride", "dtype", "device", "is_contiguous")
        missing = [k for k in required if k not in node]
        if missing:
            raise ValueError(f"captured tensor entry at {path} missing keys: {missing}")
        sid = node["storage_id"]
        if sid is not None and (not _is_int(sid) or not 0 <= sid < num_storages):
            raise ValueError(f"invalid storage_id {sid!r} at {path} (num_storages={num_storages})")
        offset = node["storage_offset"]
        if not _is_int(offset) or offset < 0:
            raise ValueError(f"invalid storage_offset {offset!r} at {path}")
        shape = node["shape"]
        stride = node["stride"]
        if type(shape) not in (list, tuple) or type(stride) not in (list, tuple):
            raise ValueError(f"invalid shape/stride container at {path}")
        if len(shape) != len(stride) or not all(_is_int(d) and d >= 0 for d in shape) or not all(
            _is_int(s) and s >= 0 for s in stride
        ):
            raise ValueError(f"invalid shape={shape!r} or stride={stride!r} at {path}")
        dtype_str = node["dtype"]
        if type(dtype_str) is not str or not dtype_str.strip():
            raise ValueError(f"invalid dtype {dtype_str!r} at {path}")
        _resolve_torch_dtype(torch_mod, dtype_str)
        if type(node["device"]) is not str or not node["device"].strip():
            raise ValueError(f"invalid device {node['device']!r} at {path}")
        if type(node["is_contiguous"]) is not bool:
            raise ValueError(f"invalid is_contiguous {node['is_contiguous']!r} at {path}")
        return

    if _ADAPTER_TAG_KEY in node:
        if node[_ADAPTER_TAG_KEY] is not True:
            raise ValueError(f"malformed adapter tag at {path}")
        if type(node.get("adapter_type")) is not str or not node["adapter_type"].strip():
            raise ValueError(f"adapter entry at {path} missing valid adapter_type")
        if type(node.get("object_type")) is not str or not node["object_type"].strip():
            raise ValueError(f"adapter entry at {path} missing valid object_type")
        if type(node.get("payload")) is not dict:
            raise ValueError(f"adapter entry at {path} payload must be a dict")
        _validate_payload_node(torch_mod, node["payload"], num_storages, f"{path}.payload")
        return

    if _OPAQUE_TAG_KEY in node:
        if node[_OPAQUE_TAG_KEY] is not True or type(node.get("type")) is not str or not node["type"].strip():
            raise ValueError(f"malformed opaque entry at {path}")
        return

    for key, value in node.items():
        if key is not None and type(key) not in _SAFE_PRIMITIVE_TYPES:
            raise ValueError(f"disallowed mapping key type {type(key).__name__} at {path}")
        _validate_payload_node(torch_mod, value, num_storages, f"{path}.{key}")


def _validate_captured_payload(torch_mod: Any, payload: Any, payload_path: Path) -> Mapping[str, Any]:
    if type(payload) is not dict:
        raise ValueError(f"invalid captured call payload root in {payload_path}: expected dict")
    required = (
        "schema_version",
        "call_index",
        "module_name",
        "storages",
        "output_storages",
        "args",
        "kwargs",
        "outputs",
    )
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"invalid captured call payload in {payload_path}: missing keys {missing}")
    if payload["schema_version"] != CAPTURE_MANIFEST_SCHEMA:
        raise ValueError(
            f"unsupported captured payload schema_version {payload['schema_version']!r} in {payload_path}"
        )
    if not _is_int(payload["call_index"]) or payload["call_index"] < 0:
        raise ValueError(f"invalid call_index in {payload_path}")
    if type(payload["module_name"]) is not str or not payload["module_name"].strip():
        raise ValueError(f"invalid module_name in {payload_path}")

    storages = _validate_storage_list(torch_mod, payload["storages"], "storages")
    output_storages = _validate_storage_list(torch_mod, payload["output_storages"], "output_storages")
    if type(payload["args"]) not in (tuple, list):
        raise ValueError(f"captured payload 'args' must be a tuple or list in {payload_path}")
    if type(payload["kwargs"]) is not dict or not all(type(k) is str for k in payload["kwargs"]):
        raise ValueError(f"captured payload 'kwargs' must be a str-keyed dict in {payload_path}")

    _validate_payload_node(torch_mod, payload["args"], len(storages), "args")
    _validate_payload_node(torch_mod, payload["kwargs"], len(storages), "kwargs")
    _validate_payload_node(torch_mod, payload["outputs"], len(output_storages), "outputs")
    return payload


def _validate_safe_artifact_tree(torch_mod: Any, node: Any, path: str = "root") -> None:
    if isinstance(node, torch_mod.Tensor):
        return
    node_type = type(node)
    if node is None or node_type in _SAFE_PRIMITIVE_TYPES:
        return
    if node_type is tuple or node_type is list:
        for idx, item in enumerate(node):
            _validate_safe_artifact_tree(torch_mod, item, f"{path}[{idx}]")
        return
    if node_type is dict:
        for key, value in node.items():
            if key is not None and type(key) not in _SAFE_PRIMITIVE_TYPES:
                raise ValueError(f"unsafe artifact mapping key type {type(key).__name__} at {path}")
            _validate_safe_artifact_tree(torch_mod, value, f"{path}.{key}")
        return
    raise ValueError(f"disallowed object type {node_type.__name__} at {path} in tensor artifact")


def _reconstruct_tensor_from_storage(
    torch_mod: Any,
    entry: Mapping[str, Any],
    storages: Sequence[Any],
    device: str,
    storage_cache: dict[int, Any],
) -> Any:
    """Reconstruct a view on target device preserving exact (shape, stride, storage_offset) and aliases."""
    shape = tuple(int(d) for d in entry["shape"])
    stride = tuple(int(s) for s in entry["stride"])
    storage_offset = int(entry["storage_offset"])
    tdtype = _resolve_torch_dtype(torch_mod, str(entry["dtype"]))
    storage_id = entry["storage_id"]

    if storage_id is None:
        empty = torch_mod.empty(0, dtype=tdtype, device=device)
        empty.set_(empty.untyped_storage(), 0, shape, stride)
        return empty

    if storage_id not in storage_cache:
        # copy=True guarantees an independent backing storage copy on BOTH CPU and NPU.
        storage_cache[storage_id] = storages[storage_id].to(device=device, copy=True)
    buf_u8 = storage_cache[storage_id]

    view = torch_mod.empty(0, dtype=tdtype, device=device)
    elem_size = int(view.element_size())
    numel = math.prod(shape) if shape else 1
    if numel > 0:
        max_elem = storage_offset + sum((sz - 1) * st for sz, st in zip(shape, stride, strict=True))
        required_bytes = (max_elem + 1) * elem_size
    else:
        required_bytes = storage_offset * elem_size
    if required_bytes > int(buf_u8.numel()):
        raise ValueError(
            f"corrupt captured tensor view exceeds backing storage size: "
            f"required_bytes={required_bytes}, storage_nbytes={int(buf_u8.numel())}, "
            f"shape={shape}, stride={stride}, storage_offset={storage_offset}"
        )
    view.set_(buf_u8.untyped_storage(), storage_offset, shape, stride)
    return view


def _restore_payload_tree(
    torch_mod: Any,
    obj: Any,
    storages: Sequence[Any],
    device: str,
    *,
    storage_cache: dict[int, Any],
    adapters_by_type: Mapping[str, CaptureAdapter],
) -> Any:
    obj_type = type(obj)
    if obj is None or obj_type in _SAFE_PRIMITIVE_TYPES:
        return obj
    if obj_type is tuple:
        return tuple(
            _restore_payload_tree(
                torch_mod,
                item,
                storages,
                device,
                storage_cache=storage_cache,
                adapters_by_type=adapters_by_type,
            )
            for item in obj
        )
    if obj_type is list:
        return [
            _restore_payload_tree(
                torch_mod,
                item,
                storages,
                device,
                storage_cache=storage_cache,
                adapters_by_type=adapters_by_type,
            )
            for item in obj
        ]
    if isinstance(obj, Mapping):
        if obj.get(_TENSOR_TAG_KEY) is True:
            return _reconstruct_tensor_from_storage(torch_mod, obj, storages, device, storage_cache)
        if obj.get(_ADAPTER_TAG_KEY) is True:
            adapter_type = str(obj["adapter_type"])
            adapter = adapters_by_type.get(adapter_type)
            if adapter is None:
                raise ValueError(
                    f"captured call requires CaptureAdapter {adapter_type!r} for object "
                    f"{obj['object_type']!r}; pass matching adapter in adapters="
                )
            restored_payload = _restore_payload_tree(
                torch_mod,
                obj["payload"],
                storages,
                device,
                storage_cache=storage_cache,
                adapters_by_type=adapters_by_type,
            )
            return adapter.from_payload(restored_payload)
        if obj.get(_OPAQUE_TAG_KEY) is True:
            raise ValueError(
                f"captured call contains non-serializable opaque object of type {obj.get('type')!r}; "
                "cannot replay without explicit CaptureAdapter"
            )
        return {
            k: _restore_payload_tree(
                torch_mod,
                v,
                storages,
                device,
                storage_cache=storage_cache,
                adapters_by_type=adapters_by_type,
            )
            for k, v in obj.items()
        }
    raise ValueError(f"unsupported payload object type {obj_type.__name__}")


def _collect_tensors_ordered(
    obj: Any,
    torch_mod: Any,
    *,
    adapters: Sequence[CaptureAdapter] = (),
) -> list[Any]:
    if _is_torch_tensor(obj):
        return [obj]
    adapter = _match_adapter(obj, adapters)
    if adapter is not None:
        adapted = adapter.to_payload(obj)
        if not isinstance(adapted, Mapping):
            raise TypeError(
                f"CaptureAdapter {_adapter_type_id(adapter)}.to_payload() must return a Mapping, "
                f"got {type(adapted).__name__}"
            )
        return _collect_tensors_ordered(adapted, torch_mod, adapters=adapters)
    if isinstance(obj, Mapping):
        out: list[Any] = []
        for key in sorted(obj.keys(), key=str):
            out.extend(_collect_tensors_ordered(obj[key], torch_mod, adapters=adapters))
        return out
    if type(obj) in (tuple, list):
        out = []
        for item in obj:
            out.extend(_collect_tensors_ordered(item, torch_mod, adapters=adapters))
        return out
    return []


def _compute_torch_parity(
    base_tensors: Sequence[Any],
    cand_tensors: Sequence[Any],
    torch_mod: Any,
) -> tuple[float, float, float, int]:
    """Compute (rel_l2, cosine, max_abs, nan_or_inf_count) over output tensors in FP32."""
    if len(base_tensors) != len(cand_tensors) or not base_tensors:
        raise ValueError(
            f"output tensor count mismatch: baseline={len(base_tensors)}, candidate={len(cand_tensors)}"
        )
    nonfinite = 0
    sq_diff = 0.0
    sq_base = 0.0
    sq_cand = 0.0
    dot_val = 0.0
    max_abs = 0.0

    for bt, ct in zip(base_tensors, cand_tensors, strict=True):
        if tuple(bt.shape) != tuple(ct.shape):
            raise ValueError(f"output shape mismatch: baseline={tuple(bt.shape)}, candidate={tuple(ct.shape)}")
        bf = bt.detach().to(dtype=torch_mod.float32).reshape(-1)
        cf = ct.detach().to(dtype=torch_mod.float32).reshape(-1)
        b_nf = int((~torch_mod.isfinite(bf)).sum().item())
        c_nf = int((~torch_mod.isfinite(cf)).sum().item())
        nonfinite += b_nf + c_nf
        if b_nf > 0 or c_nf > 0:
            continue
        diff = cf - bf
        if diff.numel() > 0:
            cur_max = float(diff.abs().max().item())
            if cur_max > max_abs:
                max_abs = cur_max
            sq_diff += float(torch_mod.dot(diff, diff).item())
            sq_base += float(torch_mod.dot(bf, bf).item())
            sq_cand += float(torch_mod.dot(cf, cf).item())
            dot_val += float(torch_mod.dot(bf, cf).item())

    if nonfinite > 0:
        return float("nan"), float("nan"), float("nan"), nonfinite
    if sq_base == 0.0 and sq_cand == 0.0:
        return 0.0, 1.0, max_abs, 0
    if sq_base == 0.0 or sq_cand == 0.0:
        return float("inf") if sq_diff > 0.0 else 0.0, 0.0, max_abs, 0
    if sq_diff == 0.0 and max_abs == 0.0:
        return 0.0, 1.0, 0.0, 0
    rel_l2 = math.sqrt(max(0.0, sq_diff)) / math.sqrt(sq_base)
    cosine = dot_val / (math.sqrt(sq_base) * math.sqrt(sq_cand))
    cosine = max(-1.0, min(1.0, cosine))
    return rel_l2, cosine, max_abs, 0


@contextmanager
def capture_module_calls(
    module: Any,
    out_dir: Path | str,
    *,
    max_calls: int = 4,
    save_tensors: bool = True,
    name: str = "target",
    adapters: Sequence[CaptureAdapter] = (),
) -> Iterator[list[CapturedCallRecord]]:
    """Attach paired pre/post forward hooks to capture pre-mutation inputs, storage aliases, and post-forward outputs."""
    if not _is_int(max_calls) or max_calls < 1:
        raise ValueError(f"max_calls must be a positive int, got {max_calls!r}")
    if type(save_tensors) is not bool:
        raise ValueError(f"save_tensors must be a bool, got {save_tensors!r}")
    if type(name) is not str or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    validated_adapters = _validate_adapters(adapters)

    try:
        register_pre_fn = module.register_forward_pre_hook
    except AttributeError as exc:
        raise TypeError(
            f"module {type(module).__name__} does not provide callable register_forward_pre_hook"
        ) from exc
    if not callable(register_pre_fn):
        raise TypeError(f"module {type(module).__name__} does not provide callable register_forward_pre_hook")

    try:
        register_post_fn = module.register_forward_hook
    except AttributeError as exc:
        raise TypeError(
            f"module {type(module).__name__} does not provide callable register_forward_hook"
        ) from exc
    if not callable(register_post_fn):
        raise TypeError(f"module {type(module).__name__} does not provide callable register_forward_hook")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    records: list[CapturedCallRecord] = []
    pending_inputs: list[
        tuple[list[TensorMeta], list[TensorMeta], Any, Any, list[Any] | None]
    ] = []
    module_class = f"{type(module).__module__}.{type(module).__qualname__}"

    def _capture_pre(args: Any, kwargs: Mapping[str, Any]) -> None:
        if len(records) >= max_calls:
            return
        input_metas: list[TensorMeta] = []
        kwargs_metas: list[TensorMeta] = []
        _extract_tensor_metas(args, "arg", input_metas, adapters=validated_adapters)
        if kwargs:
            _extract_tensor_metas(dict(kwargs), "", kwargs_metas, adapters=validated_adapters)

        args_snap: Any = None
        kwargs_snap: Any = None
        in_storages: list[Any] | None = None
        if save_tensors:
            in_table = _StorageCaptureTable()
            args_snap = _snapshot_for_payload(args, in_table, validated_adapters)
            kwargs_snap = _snapshot_for_payload(dict(kwargs), in_table, validated_adapters)
            in_storages = in_table.storages

        pending_inputs.append((input_metas, kwargs_metas, args_snap, kwargs_snap, in_storages))

    def _capture_post(output: Any) -> None:
        if not pending_inputs:
            return
        input_metas, kwargs_metas, args_snap, kwargs_snap, in_storages = pending_inputs.pop()
        if len(records) >= max_calls:
            return
        call_index = len(records)
        output_metas: list[TensorMeta] = []
        _extract_tensor_metas(output, "out", output_metas, adapters=validated_adapters)

        payload_file: str | None = None
        payload_sha256: str | None = None
        if save_tensors:
            import torch

            out_table = _StorageCaptureTable()
            outputs_snap = _snapshot_for_payload(output, out_table, validated_adapters)
            filename = f"call_{call_index:03d}.pt"
            payload_path = target_dir / filename
            payload = {
                "schema_version": CAPTURE_MANIFEST_SCHEMA,
                "call_index": call_index,
                "module_name": name,
                "storages": in_storages if in_storages is not None else [],
                "output_storages": out_table.storages,
                "args": args_snap,
                "kwargs": kwargs_snap,
                "outputs": outputs_snap,
            }
            torch.save(payload, payload_path)
            payload_file = filename
            payload_sha256 = _sha256_file_bytes(payload_path)

        records.append(
            CapturedCallRecord(
                call_index=call_index,
                module_name=name,
                inputs=tuple(input_metas),
                kwargs_meta=tuple(kwargs_metas),
                outputs=tuple(output_metas),
                payload_file=payload_file,
                payload_sha256=payload_sha256,
            )
        )

    pre_sig = inspect.signature(register_pre_fn)
    if "with_kwargs" in pre_sig.parameters:

        def _pre_hook_with_kwargs(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            _capture_pre(args, kwargs)

        pre_handle = register_pre_fn(_pre_hook_with_kwargs, with_kwargs=True)
    else:

        def _pre_hook_args_only(_mod: Any, args: tuple[Any, ...]) -> None:
            _capture_pre(args, {})

        pre_handle = register_pre_fn(_pre_hook_args_only)

    post_sig = inspect.signature(register_post_fn)
    try:
        if "with_kwargs" in post_sig.parameters:

            def _post_hook_with_kwargs(
                _mod: Any, _args: tuple[Any, ...], _kwargs: dict[str, Any], output: Any
            ) -> None:
                _capture_post(output)

            post_handle = register_post_fn(_post_hook_with_kwargs, with_kwargs=True)
        else:

            def _post_hook_args_only(_mod: Any, _args: tuple[Any, ...], output: Any) -> None:
                _capture_post(output)

            post_handle = register_post_fn(_post_hook_args_only)
    except BaseException:
        pre_handle.remove()
        raise

    try:
        yield records
    finally:
        pre_handle.remove()
        post_handle.remove()
        manifest = CaptureManifest(
            schema_version=CAPTURE_MANIFEST_SCHEMA,
            name=name,
            module_class=module_class,
            calls=tuple(records),
            manifest_path=str(target_dir / "manifest.json"),
        )
        _atomic_write_json(target_dir / "manifest.json", manifest.to_dict())


def load_captured_manifest(
    manifest_path: Path | str,
    *,
    verify_sha256: bool = True,
) -> CaptureManifest:
    """Load and optionally SHA-256-verify a captured call manifest from disk."""
    path = Path(manifest_path)
    if path.is_dir():
        path = path / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"capture manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    manifest = CaptureManifest.from_dict(raw, manifest_path=path.resolve())

    if verify_sha256:
        manifest_dir = path.resolve().parent
        for record in manifest.calls:
            if record.payload_file is None:
                continue
            payload_rel = Path(record.payload_file)
            if payload_rel.is_absolute() or ".." in payload_rel.parts:
                raise ValueError(f"unsafe payload_file path in manifest: {record.payload_file!r}")
            payload_path = (manifest_dir / payload_rel).resolve()
            if not payload_path.is_relative_to(manifest_dir):
                raise ValueError(f"payload_file escapes manifest directory: {record.payload_file!r}")
            if not payload_path.is_file():
                raise FileNotFoundError(
                    f"captured payload missing for call {record.call_index}: {payload_path}"
                )
            actual_sha256 = _sha256_file_bytes(payload_path)
            if actual_sha256 != record.payload_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {record.payload_file}: "
                    f"expected {record.payload_sha256}, got {actual_sha256}"
                )

    return manifest


def replay_captured_call(
    manifest_path: Path | str,
    call_index: int,
    baseline_fn: Callable[..., Any],
    candidate_fn: Callable[..., Any],
    *,
    device: str = "npu",
    rel_l2_tol: float = 5e-3,
    cosine_tol: float = 0.9999,
    adapters: Sequence[CaptureAdapter] = (),
) -> ReplayParityReport:
    """Reload captured tensors onto target device preserving exact strides/aliases and verify baseline and candidate."""
    if not _is_int(call_index) or call_index < 0:
        raise ValueError(f"call_index must be a non-negative int, got {call_index!r}")
    if not callable(baseline_fn) or not callable(candidate_fn):
        raise TypeError("baseline_fn and candidate_fn must be callable")
    if type(device) is not str or not device.strip():
        raise ValueError(f"device must be a non-empty string, got {device!r}")
    if not _is_finite_real(rel_l2_tol) or rel_l2_tol < 0.0:
        raise ValueError(f"rel_l2_tol must be finite and >= 0, got {rel_l2_tol!r}")
    if not _is_finite_real(cosine_tol) or not -1.0 <= cosine_tol <= 1.0:
        raise ValueError(f"cosine_tol must be finite in [-1, 1], got {cosine_tol!r}")
    validated_adapters = _validate_adapters(adapters)
    adapters_by_type = {_adapter_type_id(adapter): adapter for adapter in validated_adapters}

    manifest = load_captured_manifest(manifest_path, verify_sha256=True)
    matching = [c for c in manifest.calls if c.call_index == call_index]
    if not matching:
        raise KeyError(f"call_index {call_index} not found in manifest {manifest.manifest_path}")
    record = matching[0]
    if record.payload_file is None:
        raise ValueError(f"call_index {call_index} was captured with save_tensors=False; no payload to replay")

    import torch

    use_npu = device.strip().lower().startswith("npu")
    npu_backend: Any = None
    if use_npu:
        import torch_npu  # noqa: F401

        npu_backend = vars(torch).get("npu")
        if npu_backend is None or not npu_backend.is_available():
            raise RuntimeError("Ascend NPU device is not available in current torch_npu runtime")

    assert manifest.manifest_path is not None
    payload_path = Path(manifest.manifest_path).parent / record.payload_file
    raw_payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    payload = _validate_captured_payload(torch, raw_payload, payload_path)

    # Reconstruct strictly independent storage copies for baseline and candidate (CPU and NPU)
    # while preserving storage alias relationships within each invocation.
    in_storages = payload["storages"]
    base_storage_cache: dict[int, Any] = {}
    base_args = _restore_payload_tree(
        torch,
        payload["args"],
        in_storages,
        device,
        storage_cache=base_storage_cache,
        adapters_by_type=adapters_by_type,
    )
    base_kwargs = _restore_payload_tree(
        torch,
        payload["kwargs"],
        in_storages,
        device,
        storage_cache=base_storage_cache,
        adapters_by_type=adapters_by_type,
    )

    cand_storage_cache: dict[int, Any] = {}
    cand_args = _restore_payload_tree(
        torch,
        payload["args"],
        in_storages,
        device,
        storage_cache=cand_storage_cache,
        adapters_by_type=adapters_by_type,
    )
    cand_kwargs = _restore_payload_tree(
        torch,
        payload["kwargs"],
        in_storages,
        device,
        storage_cache=cand_storage_cache,
        adapters_by_type=adapters_by_type,
    )

    captured_out = _restore_payload_tree(
        torch,
        payload["outputs"],
        payload["output_storages"],
        device,
        storage_cache={},
        adapters_by_type=adapters_by_type,
    )
    captured_tensors = _collect_tensors_ordered(captured_out, torch, adapters=validated_adapters)

    replayed_input_metas: list[TensorMeta] = []
    replayed_kwargs_metas: list[TensorMeta] = []
    _extract_tensor_metas(base_args, "arg", replayed_input_metas, adapters=validated_adapters)
    if base_kwargs:
        _extract_tensor_metas(base_kwargs, "", replayed_kwargs_metas, adapters=validated_adapters)

    failure_reasons: list[str] = []
    strides_preserved = True
    if len(replayed_input_metas) != len(record.inputs) or len(replayed_kwargs_metas) != len(record.kwargs_meta):
        strides_preserved = False
        failure_reasons.append("replayed input tensor count differs from captured manifest")
    else:
        for expected, observed in zip(record.inputs, replayed_input_metas, strict=True):
            if (
                expected.shape != observed.shape
                or expected.stride != observed.stride
                or expected.is_contiguous != observed.is_contiguous
                or expected.storage_offset != observed.storage_offset
            ):
                strides_preserved = False
                failure_reasons.append(
                    f"input {expected.name} layout drift: expected shape={expected.shape} stride={expected.stride} "
                    f"offset={expected.storage_offset} contig={expected.is_contiguous}, "
                    f"got shape={observed.shape} stride={observed.stride} "
                    f"offset={observed.storage_offset} contig={observed.is_contiguous}"
                )
        for expected, observed in zip(record.kwargs_meta, replayed_kwargs_metas, strict=True):
            if (
                expected.shape != observed.shape
                or expected.stride != observed.stride
                or expected.is_contiguous != observed.is_contiguous
                or expected.storage_offset != observed.storage_offset
            ):
                strides_preserved = False
                failure_reasons.append(
                    f"kwarg {expected.name} layout drift: expected shape={expected.shape} stride={expected.stride} "
                    f"offset={expected.storage_offset} contig={expected.is_contiguous}, "
                    f"got shape={observed.shape} stride={observed.stride} "
                    f"offset={observed.storage_offset} contig={observed.is_contiguous}"
                )

    with torch.no_grad():
        base_out = baseline_fn(*base_args, **base_kwargs)
        if npu_backend is not None:
            npu_backend.synchronize()

    base_tensors = _collect_tensors_ordered(base_out, torch, adapters=validated_adapters)

    # Verify baseline_fn reproduces the captured reference output BEFORE certifying candidate_fn.
    baseline_verified: bool | None = None
    if captured_tensors or record.outputs:
        baseline_failures: list[str] = []
        base_rel_l2 = float("nan")
        base_cosine = float("nan")
        base_max_abs = float("nan")
        base_nf = 0
        if len(captured_tensors) != len(base_tensors):
            baseline_failures.append(
                "baseline output does not reproduce captured reference output: "
                f"tensor count mismatch (captured={len(captured_tensors)}, baseline={len(base_tensors)})"
            )
        elif any(tuple(ct.shape) != tuple(bt.shape) for ct, bt in zip(captured_tensors, base_tensors, strict=True)):
            cap_shapes = [tuple(int(d) for d in ct.shape) for ct in captured_tensors]
            base_shapes = [tuple(int(d) for d in bt.shape) for bt in base_tensors]
            baseline_failures.append(
                "baseline output does not reproduce captured reference output: "
                f"shape mismatch (captured={cap_shapes}, baseline={base_shapes})"
            )
        else:
            base_rel_l2, base_cosine, base_max_abs, base_nf = _compute_torch_parity(
                captured_tensors, base_tensors, torch
            )
            if base_nf > 0:
                baseline_failures.append(
                    "baseline output does not reproduce captured reference output: "
                    f"non-finite values detected (count={base_nf})"
                )
            else:
                if not math.isfinite(base_rel_l2) or base_rel_l2 > rel_l2_tol:
                    baseline_failures.append(
                        "baseline output does not reproduce captured reference output: "
                        f"rel_l2={base_rel_l2:.6g} exceeds tolerance {rel_l2_tol:.6g}"
                    )
                if not math.isfinite(base_cosine) or base_cosine < cosine_tol:
                    baseline_failures.append(
                        "baseline output does not reproduce captured reference output: "
                        f"cosine={base_cosine:.8f} below tolerance {cosine_tol:.8f}"
                    )

        if baseline_failures:
            failure_reasons.extend(baseline_failures)
            return ReplayParityReport(
                call_index=call_index,
                module_name=record.module_name,
                device=device,
                input_metas=tuple(replayed_input_metas),
                kwargs_metas=tuple(replayed_kwargs_metas),
                strides_preserved=strides_preserved,
                output_count=len(base_tensors),
                rel_l2=base_rel_l2,
                cosine=base_cosine,
                max_abs=base_max_abs,
                nan_or_inf_count=base_nf,
                rel_l2_tol=float(rel_l2_tol),
                cosine_tol=float(cosine_tol),
                passed=False,
                failure_reasons=tuple(failure_reasons),
                baseline_verified=False,
            )
        baseline_verified = True

    with torch.no_grad():
        cand_out = candidate_fn(*cand_args, **cand_kwargs)
        if npu_backend is not None:
            npu_backend.synchronize()

    cand_tensors = _collect_tensors_ordered(cand_out, torch, adapters=validated_adapters)
    rel_l2, cosine, max_abs, nan_or_inf_count = _compute_torch_parity(base_tensors, cand_tensors, torch)

    if nan_or_inf_count > 0:
        failure_reasons.append(f"non-finite output values detected (count={nan_or_inf_count})")
    else:
        if not math.isfinite(rel_l2) or rel_l2 > rel_l2_tol:
            failure_reasons.append(f"rel_l2={rel_l2:.6g} exceeds tolerance {rel_l2_tol:.6g}")
        if not math.isfinite(cosine) or cosine < cosine_tol:
            failure_reasons.append(f"cosine={cosine:.8f} below tolerance {cosine_tol:.8f}")

    return ReplayParityReport(
        call_index=call_index,
        module_name=record.module_name,
        device=device,
        input_metas=tuple(replayed_input_metas),
        kwargs_metas=tuple(replayed_kwargs_metas),
        strides_preserved=strides_preserved,
        output_count=len(base_tensors),
        rel_l2=rel_l2,
        cosine=cosine,
        max_abs=max_abs,
        nan_or_inf_count=nan_or_inf_count,
        rel_l2_tol=float(rel_l2_tol),
        cosine_tol=float(cosine_tol),
        passed=len(failure_reasons) == 0,
        failure_reasons=tuple(failure_reasons),
        baseline_verified=baseline_verified,
    )


# ---------------------------------------------------------------------------
# 2. Real MoE Routing Histogram & Concentration Analyzer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RoutingHistogramReport:
    """Observed MoE routing concentration vs uniform synthetic and scaffold-ceiling baselines."""

    num_tokens: int
    top_k: int
    num_experts: int
    total_assignments: int
    active_experts: int
    uniform_expected_active_experts: float
    active_ratio_vs_uniform: float
    scaffold_ceiling_active_experts: int
    active_ratio_vs_scaffold_ceiling: float
    max_tokens_per_expert: int
    mean_tokens_per_active_expert: float
    gini_skew: float
    top10_expert_share: float
    hot_experts: tuple[tuple[int, int], ...]
    routing_regime: RoutingRegime
    weight_read_scale_vs_uniform: float
    weight_read_scale_vs_scaffold_ceiling: float
    hbm_traffic_warning: str | None = None

    @property
    def uniform_expected_active(self) -> float:
        return self.uniform_expected_active_experts

    @property
    def scaffold_ceiling_active(self) -> int:
        return self.scaffold_ceiling_active_experts

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["hot_experts"] = [[eid, cnt] for eid, cnt in self.hot_experts]
        return data


def _normalize_topk_ids(
    topk_ids: Any,
    *,
    num_experts: int,
    top_k: int | None,
) -> tuple[int, int, list[int]]:
    """Normalize a 2D [T, k] or 1D [T*k] sequence or torch.Tensor into (num_tokens, top_k, counts).

    Enforces without-replacement distinct expert IDs within every token's top-k row.
    """
    if not _is_int(num_experts) or num_experts < 1:
        raise ValueError(f"num_experts must be a positive int, got {num_experts!r}")
    if top_k is not None and (not _is_int(top_k) or top_k < 1 or top_k > num_experts):
        raise ValueError(f"top_k must be an int in [1, {num_experts}], got {top_k!r}")

    raw_data: Any = topk_ids
    if _is_torch_tensor(topk_ids):
        if topk_ids.is_floating_point() or topk_ids.is_complex() or str(topk_ids.dtype) == "torch.bool":
            raise TypeError(f"topk_ids tensor must have integer dtype, got {topk_ids.dtype}")
        if topk_ids.ndim not in (1, 2):
            raise ValueError(f"topk_ids tensor must be 1D or 2D, got ndim={topk_ids.ndim}")
        raw_data = topk_ids.detach().to("cpu").tolist()

    if isinstance(raw_data, (str, bytes)) or not isinstance(raw_data, Sequence):
        raise TypeError(f"topk_ids must be a 1D/2D sequence or integer torch.Tensor, got {type(topk_ids).__name__}")
    if len(raw_data) == 0:
        raise ValueError("topk_ids must be non-empty")

    counts = [0] * num_experts
    first = raw_data[0]
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
        inferred_k = len(first)
        if inferred_k < 1:
            raise ValueError("topk_ids rows must be non-empty")
        if top_k is not None and top_k != inferred_k:
            raise ValueError(f"top_k={top_k} does not match 2D topk_ids width {inferred_k}")
        if inferred_k > num_experts:
            raise ValueError(f"top_k ({inferred_k}) cannot exceed num_experts ({num_experts})")
        for row_idx, row in enumerate(raw_data):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != inferred_k:
                raise ValueError(f"ragged topk_ids row at index {row_idx}: expected width {inferred_k}")
            seen_in_token: set[int] = set()
            for eid in row:
                if not _is_int(eid) or not 0 <= eid < num_experts:
                    raise ValueError(f"invalid expert id {eid!r} at row {row_idx}; expected int in [0, {num_experts})")
                if eid in seen_in_token:
                    raise ValueError(
                        f"duplicate expert id {eid} in token row {row_idx}; "
                        "without-replacement top-k routing requires distinct expert IDs per token"
                    )
                seen_in_token.add(eid)
                counts[eid] += 1
        return len(raw_data), inferred_k, counts

    resolved_k = top_k if top_k is not None else 1
    if len(raw_data) % resolved_k != 0:
        raise ValueError(f"1D topk_ids length ({len(raw_data)}) is not divisible by top_k ({resolved_k})")
    num_tokens = len(raw_data) // resolved_k
    for token_idx in range(num_tokens):
        seen_in_token = set()
        base = token_idx * resolved_k
        for offset in range(resolved_k):
            idx = base + offset
            eid = raw_data[idx]
            if not _is_int(eid) or not 0 <= eid < num_experts:
                raise ValueError(f"invalid expert id {eid!r} at index {idx}; expected int in [0, {num_experts})")
            if eid in seen_in_token:
                raise ValueError(
                    f"duplicate expert id {eid} in token row {token_idx}; "
                    "without-replacement top-k routing requires distinct expert IDs per token"
                )
            seen_in_token.add(eid)
            counts[eid] += 1
    return num_tokens, resolved_k, counts


def _compute_gini(counts: Sequence[int]) -> float:
    n = len(counts)
    total = sum(counts)
    if n <= 1 or total <= 0:
        return 0.0
    ordered = sorted(counts)
    weighted_sum = 0
    for rank_1based, value in enumerate(ordered, start=1):
        weighted_sum += (2 * rank_1based - n - 1) * value
    gini = weighted_sum / (n * total)
    return max(0.0, min(1.0, float(gini)))


def analyze_routing_histogram(
    topk_ids: Any,
    num_experts: int,
    *,
    top_k: int | None = None,
    hot_top_n: int = 10,
    misprediction_threshold: float = HBM_TRAFFIC_MISPREDICTION_RATIO,
) -> RoutingHistogramReport:
    """Analyze real MoE top-k routing concentration vs uniform synthetic expectations."""
    if not _is_int(hot_top_n) or hot_top_n < 1:
        raise ValueError(f"hot_top_n must be a positive int, got {hot_top_n!r}")
    if not _is_finite_real(misprediction_threshold) or misprediction_threshold <= 1.0:
        raise ValueError(f"misprediction_threshold must be finite and > 1.0, got {misprediction_threshold!r}")

    num_tokens, resolved_k, counts = _normalize_topk_ids(topk_ids, num_experts=num_experts, top_k=top_k)
    total_assignments = num_tokens * resolved_k
    active_experts = sum(1 for c in counts if c > 0)

    # Exact expectation under uniform without-replacement top-k selection per token: E * (1 - (1 - k/E)^T),
    # alongside the deterministic scaffold ceiling min(E, T * k).
    p_not_picked = 1.0 - (resolved_k / float(num_experts))
    uniform_expected = float(num_experts) * (1.0 - (p_not_picked**num_tokens))
    active_ratio = float(active_experts) / uniform_expected
    scaffold_ceiling = min(num_experts, total_assignments)
    active_ratio_vs_ceiling = float(active_experts) / float(scaffold_ceiling)

    max_tokens = max(counts)
    mean_per_active = float(total_assignments) / float(active_experts)
    gini_skew = _compute_gini(counts)

    ranked_active = sorted(
        ((eid, cnt) for eid, cnt in enumerate(counts) if cnt > 0),
        key=lambda pair: (-pair[1], pair[0]),
    )
    top10_n = min(10, num_experts)
    top10_sum = sum(cnt for _eid, cnt in ranked_active[:top10_n])
    top10_share = float(top10_sum) / float(total_assignments)
    hot_experts = tuple(ranked_active[:hot_top_n])

    # In memory-bound MoE decode, HBM weight reads scale with the count of active experts loaded per step.
    weight_read_scale = active_ratio
    weight_read_scale_vs_ceiling = active_ratio_vs_ceiling

    mean_per_expert = float(total_assignments) / float(num_experts)
    uniform_top10_baseline = float(top10_n) / float(num_experts)
    if (
        active_ratio <= 0.65
        or (gini_skew >= 0.65 and active_ratio <= 0.85)
        or (
            num_experts > 10
            and mean_per_expert >= 2.0
            and top10_share >= max(0.50, 4.0 * uniform_top10_baseline)
            and gini_skew >= 0.60
        )
    ):
        regime: RoutingRegime = "highly_concentrated"
    elif (
        active_ratio <= 0.85
        or (gini_skew >= 0.45 and mean_per_expert >= 2.0)
        or (
            num_experts > 10
            and top10_share >= max(0.25, 2.5 * uniform_top10_baseline)
            and mean_per_expert >= 1.5
        )
    ):
        regime = "moderately_skewed"
    else:
        regime = "uniform"

    warning: str | None = None
    if weight_read_scale <= (1.0 / misprediction_threshold):
        overestimate_x = 1.0 / weight_read_scale
        warning = (
            f"uniform synthetic benchmark overestimates real MoE HBM weight-read traffic by {overestimate_x:.2f}x "
            f"(active_experts={active_experts} vs uniform_expected={uniform_expected:.2f}, "
            f"scaffold_ceiling={scaffold_ceiling}; "
            f"scale_vs_uniform={weight_read_scale:.3f}, scale_vs_ceiling={weight_read_scale_vs_ceiling:.3f})"
        )
    elif weight_read_scale >= misprediction_threshold:
        warning = (
            f"uniform synthetic benchmark underestimates real MoE HBM weight-read traffic by {weight_read_scale:.2f}x "
            f"(active_experts={active_experts} vs uniform_expected={uniform_expected:.2f}, "
            f"scaffold_ceiling={scaffold_ceiling}; "
            f"scale_vs_uniform={weight_read_scale:.3f}, scale_vs_ceiling={weight_read_scale_vs_ceiling:.3f})"
        )

    return RoutingHistogramReport(
        num_tokens=num_tokens,
        top_k=resolved_k,
        num_experts=num_experts,
        total_assignments=total_assignments,
        active_experts=active_experts,
        uniform_expected_active_experts=uniform_expected,
        active_ratio_vs_uniform=active_ratio,
        scaffold_ceiling_active_experts=scaffold_ceiling,
        active_ratio_vs_scaffold_ceiling=active_ratio_vs_ceiling,
        max_tokens_per_expert=max_tokens,
        mean_tokens_per_active_expert=mean_per_active,
        gini_skew=gini_skew,
        top10_expert_share=top10_share,
        hot_experts=hot_experts,
        routing_regime=regime,
        weight_read_scale_vs_uniform=weight_read_scale,
        weight_read_scale_vs_scaffold_ceiling=weight_read_scale_vs_ceiling,
        hbm_traffic_warning=warning,
    )


# ---------------------------------------------------------------------------
# 3. Model-Agnostic Pre-Sampler Logits & Schulman k3 KL Quality Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LogitsK3Report:
    """Distribution-aware logits quality report using exact Schulman k3 KL divergence."""

    num_positions: int
    vocab_size: int
    temperature: float
    k3_kl_mean: float
    k3_kl_max: float
    k3_kl_p95: float
    forward_kl_mean: float
    forward_kl_max: float
    top1_agreement: float
    top5_overlap: float
    rel_l2: float
    cosine: float
    max_abs: float
    nan_or_inf_count: int
    k3_kl_tol: float
    k3_kl_max_tol: float
    passed: bool
    failure_reasons: tuple[str, ...]

    @property
    def k3_kl(self) -> float:
        return self.k3_kl_mean

    @property
    def forward_kl(self) -> float:
        return self.forward_kl_mean

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["failure_reasons"] = list(self.failure_reasons)
        return data


@dataclass(frozen=True, slots=True)
class PrefillVsDecodeK3Report:
    """Self-consistent Prefill-vs-Decode k3 KL verification report without external FP32 reference."""

    overall: LogitsK3Report
    num_steps: int
    per_step_k3_kl: tuple[float, ...]
    max_step_k3_kl: float
    drift_slope: float
    passed: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "overall": self.overall.to_dict(),
            "num_steps": self.num_steps,
            "per_step_k3_kl": list(self.per_step_k3_kl),
            "max_step_k3_kl": self.max_step_k3_kl,
            "drift_slope": self.drift_slope,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
        }


def _validate_k3_thresholds(
    *,
    k3_kl_tol: float,
    k3_kl_max_tol: float,
    top1_agreement_tol: float | None,
    top5_overlap_tol: float | None,
    rel_l2_tol: float | None,
    cosine_tol: float | None,
    temperature: float,
) -> None:
    if not _is_finite_real(k3_kl_tol) or k3_kl_tol < 0.0:
        raise ValueError(f"k3_kl_tol must be finite and >= 0, got {k3_kl_tol!r}")
    if not _is_finite_real(k3_kl_max_tol) or k3_kl_max_tol < 0.0:
        raise ValueError(f"k3_kl_max_tol must be finite and >= 0, got {k3_kl_max_tol!r}")
    if top1_agreement_tol is not None and (not _is_finite_real(top1_agreement_tol) or not 0.0 <= top1_agreement_tol <= 1.0):
        raise ValueError(f"top1_agreement_tol must be in [0, 1], got {top1_agreement_tol!r}")
    if top5_overlap_tol is not None and (not _is_finite_real(top5_overlap_tol) or not 0.0 <= top5_overlap_tol <= 1.0):
        raise ValueError(f"top5_overlap_tol must be in [0, 1], got {top5_overlap_tol!r}")
    if rel_l2_tol is not None and (not _is_finite_real(rel_l2_tol) or rel_l2_tol < 0.0):
        raise ValueError(f"rel_l2_tol must be finite and >= 0, got {rel_l2_tol!r}")
    if cosine_tol is not None and (not _is_finite_real(cosine_tol) or not -1.0 <= cosine_tol <= 1.0):
        raise ValueError(f"cosine_tol must be in [-1, 1], got {cosine_tol!r}")
    if not _is_finite_real(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")


def _extract_python_logits_rows(obj: Any, label: str) -> tuple[tuple[int, ...], list[list[float]]]:
    """Validate a nested rectangular numeric sequence and flatten leading dims into [N, V] float64 rows."""
    if isinstance(obj, (str, bytes)) or not isinstance(obj, Sequence):
        raise TypeError(f"{label} must be a non-empty numeric sequence or torch.Tensor, got {type(obj).__name__}")
    if len(obj) == 0:
        raise ValueError(f"{label} must be non-empty")

    def _infer_shape_and_rows(node: Any) -> tuple[tuple[int, ...], list[list[float]]]:
        if isinstance(node, (str, bytes)) or not isinstance(node, Sequence):
            raise TypeError(f"{label} contains invalid element type {type(node).__name__}")
        if len(node) == 0:
            raise ValueError(f"{label} contains an empty dimension")
        first = node[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            child_shape: tuple[int, ...] | None = None
            rows: list[list[float]] = []
            for idx, sub in enumerate(node):
                sub_shape, sub_rows = _infer_shape_and_rows(sub)
                if child_shape is None:
                    child_shape = sub_shape
                elif sub_shape != child_shape:
                    raise ValueError(
                        f"{label} is ragged at index {idx}: expected sub-shape {child_shape}, got {sub_shape}"
                    )
                rows.extend(sub_rows)
            assert child_shape is not None
            return (len(node), *child_shape), rows

        row: list[float] = []
        for idx, val in enumerate(node):
            if type(val) is bool or not isinstance(val, (int, float)):
                raise TypeError(f"{label} expects numeric logits, got {type(val).__name__} at index {idx}")
            row.append(float(val))
        return (len(row),), [row]

    return _infer_shape_and_rows(obj)


def _python_log_softmax(row: Sequence[float], temperature: float) -> list[float]:
    inv_temp = 1.0 / temperature
    scaled = [x * inv_temp for x in row]
    max_val = max(scaled)
    exp_sum = math.fsum(math.exp(x - max_val) for x in scaled)
    log_z = max_val + math.log(exp_sum)
    return [x - log_z for x in scaled]


def _python_k3_row(log_p: Sequence[float], log_q: Sequence[float]) -> tuple[float, float]:
    """Compute exact (k3_kl, forward_kl) for one vocabulary distribution in numerically stable FP64."""
    k3_terms: list[float] = []
    fwd_terms: list[float] = []
    for lp, lq in zip(log_p, log_q, strict=True):
        p = math.exp(lp)
        u = lq - lp
        abs_u = abs(u)
        if abs_u <= 1e-4:
            # 5th-order Taylor of exp(u) - 1 - u avoids catastrophic cancellation near u = 0.
            term = p * (u * u) * (0.5 + u * ((1.0 / 6.0) + u * ((1.0 / 24.0) + u * (1.0 / 120.0))))
        elif abs_u <= 40.0:
            term = p * (math.expm1(u) - u)
        else:
            q = math.exp(lq)
            term = q - p * (1.0 + u)
        k3_terms.append(term if term > 0.0 else 0.0)
        if p > 0.0:
            fwd_terms.append(p * (lp - lq))
    return float(math.fsum(k3_terms)), float(math.fsum(fwd_terms))


def _evaluate_logits_gate(
    *,
    num_positions: int,
    vocab_size: int,
    temperature: float,
    k3_per_pos: Sequence[float],
    fwd_per_pos: Sequence[float],
    top1_agreement: float,
    top5_overlap: float,
    rel_l2: float,
    cosine: float,
    max_abs: float,
    nan_or_inf_count: int,
    k3_kl_tol: float,
    k3_kl_max_tol: float,
    top1_agreement_tol: float | None,
    top5_overlap_tol: float | None,
    rel_l2_tol: float | None,
    cosine_tol: float | None,
) -> LogitsK3Report:
    if nan_or_inf_count > 0:
        return LogitsK3Report(
            num_positions=num_positions,
            vocab_size=vocab_size,
            temperature=float(temperature),
            k3_kl_mean=float("nan"),
            k3_kl_max=float("nan"),
            k3_kl_p95=float("nan"),
            forward_kl_mean=float("nan"),
            forward_kl_max=float("nan"),
            top1_agreement=0.0,
            top5_overlap=0.0,
            rel_l2=float("nan"),
            cosine=float("nan"),
            max_abs=float("nan"),
            nan_or_inf_count=nan_or_inf_count,
            k3_kl_tol=float(k3_kl_tol),
            k3_kl_max_tol=float(k3_kl_max_tol),
            passed=False,
            failure_reasons=(f"non-finite logits detected (nan_or_inf_count={nan_or_inf_count})",),
        )

    k3_sorted = sorted(k3_per_pos)
    k3_mean = float(math.fsum(k3_per_pos) / len(k3_per_pos))
    k3_max = float(k3_sorted[-1])
    k3_p95 = _percentile(k3_sorted, 95.0)
    fwd_mean = float(math.fsum(fwd_per_pos) / len(fwd_per_pos))
    fwd_max = float(max(fwd_per_pos))

    failures: list[str] = []
    if not math.isfinite(k3_mean) or k3_mean > k3_kl_tol:
        failures.append(f"k3_kl_mean={k3_mean:.6g} exceeds tolerance {k3_kl_tol:.6g}")
    if not math.isfinite(k3_max) or k3_max > k3_kl_max_tol:
        failures.append(f"k3_kl_max={k3_max:.6g} exceeds tolerance {k3_kl_max_tol:.6g}")
    if top1_agreement_tol is not None and top1_agreement < top1_agreement_tol:
        failures.append(f"top1_agreement={top1_agreement:.6f} below tolerance {top1_agreement_tol:.6f}")
    if top5_overlap_tol is not None and top5_overlap < top5_overlap_tol:
        failures.append(f"top5_overlap={top5_overlap:.6f} below tolerance {top5_overlap_tol:.6f}")
    if rel_l2_tol is not None and (not math.isfinite(rel_l2) or rel_l2 > rel_l2_tol):
        failures.append(f"rel_l2={rel_l2:.6g} exceeds tolerance {rel_l2_tol:.6g}")
    if cosine_tol is not None and (not math.isfinite(cosine) or cosine < cosine_tol):
        failures.append(f"cosine={cosine:.8f} below tolerance {cosine_tol:.8f}")

    return LogitsK3Report(
        num_positions=num_positions,
        vocab_size=vocab_size,
        temperature=float(temperature),
        k3_kl_mean=k3_mean,
        k3_kl_max=k3_max,
        k3_kl_p95=k3_p95,
        forward_kl_mean=fwd_mean,
        forward_kl_max=fwd_max,
        top1_agreement=float(top1_agreement),
        top5_overlap=float(top5_overlap),
        rel_l2=float(rel_l2),
        cosine=float(cosine),
        max_abs=float(max_abs),
        nan_or_inf_count=0,
        k3_kl_tol=float(k3_kl_tol),
        k3_kl_max_tol=float(k3_kl_max_tol),
        passed=len(failures) == 0,
        failure_reasons=tuple(failures),
    )


def _iter_logit_chunks(
    p_tensor: Any,
    q_tensor: Any,
    chunk_positions: int,
) -> Iterator[tuple[Any, Any]]:
    """Yield bounded 2D [C, V] logit views without materializing full FP32 [B, S, V] copies."""
    if p_tensor.ndim == 1:
        yield p_tensor.unsqueeze(0), q_tensor.unsqueeze(0)
        return
    if p_tensor.is_contiguous() and q_tensor.is_contiguous():
        vocab_size = int(p_tensor.shape[-1])
        total_positions = int(p_tensor.numel() // vocab_size)
        p_2d = p_tensor.view(total_positions, vocab_size)
        q_2d = q_tensor.view(total_positions, vocab_size)
        for start in range(0, total_positions, chunk_positions):
            end = min(total_positions, start + chunk_positions)
            yield p_2d[start:end], q_2d[start:end]
        return
    if p_tensor.ndim == 2:
        total_positions = int(p_tensor.shape[0])
        for start in range(0, total_positions, chunk_positions):
            end = min(total_positions, start + chunk_positions)
            yield p_tensor[start:end], q_tensor[start:end]
        return
    for idx in range(int(p_tensor.shape[0])):
        yield from _iter_logit_chunks(p_tensor[idx], q_tensor[idx], chunk_positions)


def _compare_logits_k3_detailed(
    p_logits: Any,
    q_logits: Any,
    *,
    k3_kl_tol: float,
    k3_kl_max_tol: float,
    top1_agreement_tol: float | None,
    top5_overlap_tol: float | None,
    rel_l2_tol: float | None,
    cosine_tol: float | None,
    temperature: float,
    chunk_positions: int = _DEFAULT_LOGITS_CHUNK_POSITIONS,
) -> tuple[LogitsK3Report, tuple[int, ...], list[float]]:
    _validate_k3_thresholds(
        k3_kl_tol=k3_kl_tol,
        k3_kl_max_tol=k3_kl_max_tol,
        top1_agreement_tol=top1_agreement_tol,
        top5_overlap_tol=top5_overlap_tol,
        rel_l2_tol=rel_l2_tol,
        cosine_tol=cosine_tol,
        temperature=temperature,
    )
    if not _is_int(chunk_positions) or chunk_positions < 1:
        raise ValueError(f"chunk_positions must be a positive int, got {chunk_positions!r}")

    p_is_tensor = _is_torch_tensor(p_logits)
    q_is_tensor = _is_torch_tensor(q_logits)
    if p_is_tensor != q_is_tensor:
        raise TypeError("p_logits and q_logits must either both be torch.Tensor or both be Python sequences")

    if p_is_tensor:
        torch_mod = sys.modules["torch"]
        if p_logits.ndim < 1 or q_logits.ndim < 1:
            raise ValueError("logits tensors must have rank >= 1")
        if tuple(p_logits.shape) != tuple(q_logits.shape):
            raise ValueError(
                f"logits shape mismatch: p_logits={tuple(p_logits.shape)}, q_logits={tuple(q_logits.shape)}"
            )
        if p_logits.numel() == 0:
            raise ValueError("logits tensors must be non-empty")
        if p_logits.device != q_logits.device:
            raise ValueError(f"logits device mismatch: p_logits={p_logits.device}, q_logits={q_logits.device}")

        shape = tuple(int(d) for d in p_logits.shape)
        vocab_size = shape[-1]
        num_positions = int(p_logits.numel() // vocab_size)
        k_top = min(5, vocab_size)

        nan_or_inf = 0
        max_abs = 0.0
        sq_diff = 0.0
        sq_p = 0.0
        sq_q = 0.0
        dot_pq = 0.0
        top1_hits = 0
        top5_hits = 0
        k3_per_pos: list[float] = []
        fwd_per_pos: list[float] = []

        with torch_mod.no_grad():
            p_detached = p_logits.detach()
            q_detached = q_logits.detach()
            for p_chunk, q_chunk in _iter_logit_chunks(p_detached, q_detached, chunk_positions):
                pf = p_chunk.to(dtype=torch_mod.float32)
                qf = q_chunk.to(dtype=torch_mod.float32)
                p_nf = int((~torch_mod.isfinite(pf)).sum().item())
                q_nf = int((~torch_mod.isfinite(qf)).sum().item())
                nan_or_inf += p_nf + q_nf
                if nan_or_inf > 0:
                    continue

                pf_flat = pf.reshape(-1)
                qf_flat = qf.reshape(-1)
                diff = qf_flat - pf_flat
                cur_max = float(diff.abs().max().item())
                if cur_max > max_abs:
                    max_abs = cur_max
                sq_diff += float(torch_mod.dot(diff, diff).item())
                sq_p += float(torch_mod.dot(pf_flat, pf_flat).item())
                sq_q += float(torch_mod.dot(qf_flat, qf_flat).item())
                dot_pq += float(torch_mod.dot(pf_flat, qf_flat).item())
                del diff, pf_flat, qf_flat

                pf_scaled = pf / float(temperature) if temperature != 1.0 else pf
                qf_scaled = qf / float(temperature) if temperature != 1.0 else qf
                log_p = torch_mod.log_softmax(pf_scaled, dim=-1)
                log_q = torch_mod.log_softmax(qf_scaled, dim=-1)
                p_prob = torch_mod.exp(log_p)
                q_prob = torch_mod.exp(log_q)
                log_r = log_q - log_p

                # Piecewise numerically-stable Schulman k3: p * (exp(u) - 1 - u), zero cancellation & zero overflow.
                u_clamped = log_r.clamp(min=-20.0, max=20.0)
                taylor_term = (
                    p_prob
                    * (u_clamped * u_clamped)
                    * (0.5 + u_clamped * ((1.0 / 6.0) + u_clamped * ((1.0 / 24.0) + u_clamped * (1.0 / 120.0))))
                )
                mid_term = p_prob * (torch_mod.expm1(u_clamped) - u_clamped)
                tail_term = q_prob - p_prob * (1.0 + log_r)
                abs_u = log_r.abs()
                k3_elem = torch_mod.where(
                    abs_u <= 1e-2,
                    taylor_term,
                    torch_mod.where(abs_u <= 20.0, mid_term, tail_term),
                )
                k3_elem = torch_mod.clamp(k3_elem, min=0.0)
                k3_per_pos.extend(float(v) for v in k3_elem.sum(dim=-1).to("cpu").tolist())
                fwd_per_pos.extend(float(v) for v in (p_prob * (log_p - log_q)).sum(dim=-1).to("cpu").tolist())

                top1_hits += int((pf.argmax(dim=-1) == qf.argmax(dim=-1)).sum().item())
                p_topk = torch_mod.topk(pf, k=k_top, dim=-1).indices
                q_topk = torch_mod.topk(qf, k=k_top, dim=-1).indices
                top5_hits += int((p_topk.unsqueeze(-1) == q_topk.unsqueeze(-2)).any(dim=-1).sum().item())

        if nan_or_inf > 0:
            report = _evaluate_logits_gate(
                num_positions=num_positions,
                vocab_size=vocab_size,
                temperature=temperature,
                k3_per_pos=(),
                fwd_per_pos=(),
                top1_agreement=0.0,
                top5_overlap=0.0,
                rel_l2=float("nan"),
                cosine=float("nan"),
                max_abs=float("nan"),
                nan_or_inf_count=nan_or_inf,
                k3_kl_tol=k3_kl_tol,
                k3_kl_max_tol=k3_kl_max_tol,
                top1_agreement_tol=top1_agreement_tol,
                top5_overlap_tol=top5_overlap_tol,
                rel_l2_tol=rel_l2_tol,
                cosine_tol=cosine_tol,
            )
            return report, shape, []

        if sq_p == 0.0 and sq_q == 0.0:
            rel_l2, cosine = 0.0, 1.0
        elif sq_p == 0.0 or sq_q == 0.0:
            rel_l2 = float("inf") if sq_diff > 0.0 else 0.0
            cosine = 0.0
        elif sq_diff == 0.0 and max_abs == 0.0:
            rel_l2, cosine = 0.0, 1.0
        else:
            rel_l2 = math.sqrt(max(0.0, sq_diff)) / math.sqrt(sq_p)
            cosine = max(-1.0, min(1.0, dot_pq / (math.sqrt(sq_p) * math.sqrt(sq_q))))

        report = _evaluate_logits_gate(
            num_positions=num_positions,
            vocab_size=vocab_size,
            temperature=temperature,
            k3_per_pos=k3_per_pos,
            fwd_per_pos=fwd_per_pos,
            top1_agreement=top1_hits / float(num_positions),
            top5_overlap=top5_hits / float(num_positions * k_top),
            rel_l2=rel_l2,
            cosine=cosine,
            max_abs=max_abs,
            nan_or_inf_count=0,
            k3_kl_tol=k3_kl_tol,
            k3_kl_max_tol=k3_kl_max_tol,
            top1_agreement_tol=top1_agreement_tol,
            top5_overlap_tol=top5_overlap_tol,
            rel_l2_tol=rel_l2_tol,
            cosine_tol=cosine_tol,
        )
        return report, shape, k3_per_pos

    # Pure-Python FP64 path (100% torch-free).
    p_shape, p_rows = _extract_python_logits_rows(p_logits, "p_logits")
    q_shape, q_rows = _extract_python_logits_rows(q_logits, "q_logits")
    if p_shape != q_shape:
        raise ValueError(f"logits shape mismatch: p_logits={p_shape}, q_logits={q_shape}")

    vocab_size = p_shape[-1]
    num_positions = len(p_rows)
    nan_or_inf = 0
    for p_row, q_row in zip(p_rows, q_rows, strict=True):
        for pv, qv in zip(p_row, q_row, strict=True):
            if not math.isfinite(pv):
                nan_or_inf += 1
            if not math.isfinite(qv):
                nan_or_inf += 1

    if nan_or_inf > 0:
        report = _evaluate_logits_gate(
            num_positions=num_positions,
            vocab_size=vocab_size,
            temperature=temperature,
            k3_per_pos=(),
            fwd_per_pos=(),
            top1_agreement=0.0,
            top5_overlap=0.0,
            rel_l2=float("nan"),
            cosine=float("nan"),
            max_abs=float("nan"),
            nan_or_inf_count=nan_or_inf,
            k3_kl_tol=k3_kl_tol,
            k3_kl_max_tol=k3_kl_max_tol,
            top1_agreement_tol=top1_agreement_tol,
            top5_overlap_tol=top5_overlap_tol,
            rel_l2_tol=rel_l2_tol,
            cosine_tol=cosine_tol,
        )
        return report, p_shape, []

    k3_per_pos_py: list[float] = []
    fwd_per_pos_py: list[float] = []
    top1_hits = 0
    top5_sum = 0.0
    sq_diff = 0.0
    sq_p = 0.0
    sq_q = 0.0
    dot_pq = 0.0
    max_abs = 0.0
    k_top = min(5, vocab_size)

    for p_row, q_row in zip(p_rows, q_rows, strict=True):
        for pv, qv in zip(p_row, q_row, strict=True):
            d = qv - pv
            ad = abs(d)
            if ad > max_abs:
                max_abs = ad
            sq_diff += d * d
            sq_p += pv * pv
            sq_q += qv * qv
            dot_pq += pv * qv

        log_p = _python_log_softmax(p_row, temperature)
        log_q = _python_log_softmax(q_row, temperature)
        k3_val, fwd_val = _python_k3_row(log_p, log_q)
        k3_per_pos_py.append(k3_val)
        fwd_per_pos_py.append(fwd_val)

        p_ranked = sorted(range(vocab_size), key=lambda idx: (-p_row[idx], idx))
        q_ranked = sorted(range(vocab_size), key=lambda idx: (-q_row[idx], idx))
        if p_ranked[0] == q_ranked[0]:
            top1_hits += 1
        top5_sum += len(set(p_ranked[:k_top]) & set(q_ranked[:k_top])) / float(k_top)

    if sq_p == 0.0 and sq_q == 0.0:
        rel_l2, cosine = 0.0, 1.0
    elif sq_p == 0.0 or sq_q == 0.0:
        rel_l2 = float("inf") if sq_diff > 0.0 else 0.0
        cosine = 0.0
    elif sq_diff == 0.0 and max_abs == 0.0:
        rel_l2, cosine = 0.0, 1.0
    else:
        rel_l2 = math.sqrt(max(0.0, sq_diff)) / math.sqrt(sq_p)
        cosine = max(-1.0, min(1.0, dot_pq / (math.sqrt(sq_p) * math.sqrt(sq_q))))

    report = _evaluate_logits_gate(
        num_positions=num_positions,
        vocab_size=vocab_size,
        temperature=temperature,
        k3_per_pos=k3_per_pos_py,
        fwd_per_pos=fwd_per_pos_py,
        top1_agreement=top1_hits / float(num_positions),
        top5_overlap=top5_sum / float(num_positions),
        rel_l2=rel_l2,
        cosine=cosine,
        max_abs=max_abs,
        nan_or_inf_count=0,
        k3_kl_tol=k3_kl_tol,
        k3_kl_max_tol=k3_kl_max_tol,
        top1_agreement_tol=top1_agreement_tol,
        top5_overlap_tol=top5_overlap_tol,
        rel_l2_tol=rel_l2_tol,
        cosine_tol=cosine_tol,
    )
    return report, p_shape, k3_per_pos_py


def compare_logits_k3(
    p_logits: Any,
    q_logits: Any,
    *,
    k3_kl_tol: float = 1e-3,
    k3_kl_max_tol: float = 1e-2,
    top1_agreement_tol: float | None = None,
    top5_overlap_tol: float | None = None,
    rel_l2_tol: float | None = None,
    cosine_tol: float | None = None,
    temperature: float = 1.0,
    chunk_positions: int = _DEFAULT_LOGITS_CHUNK_POSITIONS,
) -> LogitsK3Report:
    """Compare reference logits p_logits against candidate q_logits via exact Schulman k3 KL divergence."""
    report, _shape, _per_pos = _compare_logits_k3_detailed(
        p_logits,
        q_logits,
        k3_kl_tol=k3_kl_tol,
        k3_kl_max_tol=k3_kl_max_tol,
        top1_agreement_tol=top1_agreement_tol,
        top5_overlap_tol=top5_overlap_tol,
        rel_l2_tol=rel_l2_tol,
        cosine_tol=cosine_tol,
        temperature=temperature,
        chunk_positions=chunk_positions,
    )
    return report


def _slice_prefill_steps(prefill_logits: Any, offset: int, length: int) -> Any:
    if not _is_int(offset) or offset < 0:
        raise ValueError(f"prefill_offset must be a non-negative int, got {offset!r}")
    if _is_torch_tensor(prefill_logits):
        if prefill_logits.ndim < 2:
            raise ValueError(f"prefill_offset requires rank >= 2 logits, got shape {tuple(prefill_logits.shape)}")
        total_steps = int(prefill_logits.shape[-2])
        if offset + length > total_steps:
            raise ValueError(
                f"prefill slice [{offset}:{offset + length}] exceeds prefill sequence length {total_steps}"
            )
        return prefill_logits[..., offset : offset + length, :]

    shape, _rows = _extract_python_logits_rows(prefill_logits, "prefill_logits")
    if len(shape) < 2:
        raise ValueError(f"prefill_offset requires rank >= 2 logits, got shape {shape}")
    total_steps = shape[-2]
    if offset + length > total_steps:
        raise ValueError(f"prefill slice [{offset}:{offset + length}] exceeds prefill sequence length {total_steps}")

    def _slice_recursive(node: Any, remaining_rank: int) -> Any:
        if remaining_rank == 2:
            return node[offset : offset + length]
        return [_slice_recursive(sub, remaining_rank - 1) for sub in node]

    return _slice_recursive(prefill_logits, len(shape))


def _ols_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2 or any(not math.isfinite(v) for v in values):
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = math.fsum(values) / n
    num = math.fsum((idx - mean_x) * (val - mean_y) for idx, val in enumerate(values))
    den = math.fsum((idx - mean_x) ** 2 for idx in range(n))
    return float(num / den) if den > 0.0 else 0.0


def evaluate_prefill_vs_decode_k3_kl(
    prefill_logits: Any,
    decode_logits: Any,
    *,
    prefill_offset: int | None = None,
    k3_kl_tol: float = 1e-3,
    k3_kl_max_tol: float = 1e-2,
    top1_agreement_tol: float | None = None,
    top5_overlap_tol: float | None = None,
    rel_l2_tol: float | None = None,
    cosine_tol: float | None = None,
    temperature: float = 1.0,
    max_drift_slope: float | None = None,
    chunk_positions: int = _DEFAULT_LOGITS_CHUNK_POSITIONS,
) -> PrefillVsDecodeK3Report:
    """Compare Prefill vs teacher-forced Decode pre-sampler logits with per-step k3 KL drift tracking."""
    if max_drift_slope is not None and (not _is_finite_real(max_drift_slope) or max_drift_slope < 0.0):
        raise ValueError(f"max_drift_slope must be finite and >= 0, got {max_drift_slope!r}")

    aligned_prefill = prefill_logits
    if prefill_offset is not None:
        if _is_torch_tensor(decode_logits):
            if decode_logits.ndim < 2:
                raise ValueError("prefill_offset requires decode_logits with rank >= 2")
            decode_steps = int(decode_logits.shape[-2])
        else:
            d_shape, _ = _extract_python_logits_rows(decode_logits, "decode_logits")
            if len(d_shape) < 2:
                raise ValueError("prefill_offset requires decode_logits with rank >= 2")
            decode_steps = d_shape[-2]
        aligned_prefill = _slice_prefill_steps(prefill_logits, prefill_offset, decode_steps)

    overall, shape, k3_per_pos = _compare_logits_k3_detailed(
        aligned_prefill,
        decode_logits,
        k3_kl_tol=k3_kl_tol,
        k3_kl_max_tol=k3_kl_max_tol,
        top1_agreement_tol=top1_agreement_tol,
        top5_overlap_tol=top5_overlap_tol,
        rel_l2_tol=rel_l2_tol,
        cosine_tol=cosine_tol,
        temperature=temperature,
        chunk_positions=chunk_positions,
    )

    num_steps = 1 if len(shape) == 1 else shape[-2]
    if overall.nan_or_inf_count > 0 or not k3_per_pos:
        return PrefillVsDecodeK3Report(
            overall=overall,
            num_steps=num_steps,
            per_step_k3_kl=(),
            max_step_k3_kl=float("nan"),
            drift_slope=float("nan"),
            passed=False,
            failure_reasons=overall.failure_reasons,
        )

    batch_count = len(k3_per_pos) // num_steps
    per_step: list[float] = []
    for step_idx in range(num_steps):
        step_vals = [k3_per_pos[b * num_steps + step_idx] for b in range(batch_count)]
        per_step.append(float(math.fsum(step_vals) / len(step_vals)))

    max_step = max(per_step)
    slope = _ols_slope(per_step)
    failures = list(overall.failure_reasons)
    if max_drift_slope is not None and slope > max_drift_slope:
        failures.append(f"drift_slope={slope:.6g} exceeds tolerance {max_drift_slope:.6g}")

    return PrefillVsDecodeK3Report(
        overall=overall,
        num_steps=num_steps,
        per_step_k3_kl=tuple(per_step),
        max_step_k3_kl=float(max_step),
        drift_slope=slope,
        passed=len(failures) == 0,
        failure_reasons=tuple(failures),
    )


# ---------------------------------------------------------------------------
# 4. Offline CLI for Manifest, MoE Routing Histogram, and Logits Inspection
# ---------------------------------------------------------------------------


def _load_artifact_data(path: Path, key: str | None = None) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"artifact file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        obj: Any = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in (".pt", ".pth", ".bin"):
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=True)
        _validate_safe_artifact_tree(torch, obj)
    else:
        raise ValueError(f"unsupported artifact extension {path.suffix!r}; expected .json or .pt")

    if key is not None:
        if not isinstance(obj, Mapping) or key not in obj:
            raise KeyError(f"key {key!r} not found in {path}")
        return obj[key]
    return obj


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.kernel.target_kit.capture_replay",
        description="Inspect captured layer manifests, MoE routing histograms, and pre-sampler logits k3 KL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="Inspect and SHA-256 verify a capture manifest.json")
    p_manifest.add_argument("path", type=Path, help="Path to manifest.json or capture directory")
    p_manifest.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification of .pt payloads")
    p_manifest.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_hist = sub.add_parser("histogram", help="Analyze MoE top-k routing skew from a .json or .pt file")
    p_hist.add_argument("path", type=Path, help="Path to .json or .pt containing topk_ids")
    p_hist.add_argument("--num-experts", type=int, required=True, help="Total routed expert count E")
    p_hist.add_argument("--key", type=str, default=None, help="Optional dict key inside .json/.pt payload")
    p_hist.add_argument("--top-k", type=int, default=None, help="Optional top-k width for 1D inputs")
    p_hist.add_argument("--hot-top-n", type=int, default=10, help="Number of hot experts to list")
    p_hist.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_logits = sub.add_parser("logits", help="Compare reference vs candidate logits via Schulman k3 KL")
    p_logits.add_argument("ref_path", type=Path, help="Reference logits (.json/.pt) or paired dict artifact")
    p_logits.add_argument(
        "cand_path",
        type=Path,
        nargs="?",
        default=None,
        help="Candidate logits (.json/.pt); omit when ref_path is a paired dict with --ref-key and --cand-key",
    )
    p_logits.add_argument("--ref-key", type=str, default=None, help="Optional key for reference logits")
    p_logits.add_argument("--cand-key", type=str, default=None, help="Optional key for candidate logits")
    p_logits.add_argument(
        "--k3-tol",
        "--max-k3",
        dest="k3_tol",
        type=float,
        default=1e-3,
        help="Mean k3 KL pass threshold",
    )
    p_logits.add_argument("--k3-max-tol", type=float, default=1e-2, help="Max per-position k3 KL pass threshold")
    p_logits.add_argument(
        "--max-rel-l2",
        "--rel-l2-tol",
        dest="rel_l2_tol",
        type=float,
        default=None,
        help="Optional maximum relative L2 logit error threshold (catches saturated-logit scale bugs)",
    )
    p_logits.add_argument(
        "--chunk-positions",
        type=int,
        default=_DEFAULT_LOGITS_CHUNK_POSITIONS,
        help="Bounded position chunk size for tensor logit reductions (default: 128)",
    )
    p_logits.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature (> 0)")
    p_logits.add_argument(
        "--prefill-vs-decode",
        action="store_true",
        help="Track per-step k3 KL drift for Prefill vs teacher-forced Decode logits",
    )
    p_logits.add_argument("--prefill-offset", type=int, default=None, help="Optional step offset into prefill logits")
    p_logits.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)

    if args.command == "manifest":
        manifest = load_captured_manifest(args.path, verify_sha256=not args.no_verify)
        if args.as_json:
            print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
        else:
            print(
                f"manifest={manifest.name} class={manifest.module_class} "
                f"calls={len(manifest.calls)} sha256_verified={not args.no_verify}"
            )
            for call in manifest.calls:
                shapes = ", ".join(f"{m.name}:shape={m.shape}:stride={m.stride}:contig={m.is_contiguous}" for m in call.inputs)
                print(f"  call[{call.call_index}] inputs=[{shapes}] payload={call.payload_file}")
        return 0

    if args.command == "histogram":
        raw_ids = _load_artifact_data(args.path, key=args.key)
        if args.key is None and isinstance(raw_ids, Mapping) and "topk_ids" in raw_ids:
            raw_ids = raw_ids["topk_ids"]
        report = analyze_routing_histogram(
            raw_ids,
            num_experts=args.num_experts,
            top_k=args.top_k,
            hot_top_n=args.hot_top_n,
        )
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(
                f"regime={report.routing_regime} tokens={report.num_tokens} top_k={report.top_k} "
                f"E={report.num_experts} active={report.active_experts}/{report.uniform_expected_active_experts:.1f} "
                f"ceiling={report.scaffold_ceiling_active_experts} "
                f"ratio_vs_uniform={report.active_ratio_vs_uniform:.3f} "
                f"ratio_vs_ceiling={report.active_ratio_vs_scaffold_ceiling:.3f} "
                f"gini={report.gini_skew:.4f} top10_share={report.top10_expert_share:.3f} "
                f"weight_read_scale_vs_uniform={report.weight_read_scale_vs_uniform:.3f} "
                f"weight_read_scale_vs_ceiling={report.weight_read_scale_vs_scaffold_ceiling:.3f}"
            )
            if report.hbm_traffic_warning:
                print(f"WARNING: {report.hbm_traffic_warning}")
        return 0

    if args.command == "logits":
        if args.cand_path is None:
            if args.ref_key is None or args.cand_key is None:
                raise ValueError("when cand_path is omitted, both --ref-key and --cand-key are required")
            ref_logits = _load_artifact_data(args.ref_path, key=args.ref_key)
            cand_logits = _load_artifact_data(args.ref_path, key=args.cand_key)
        else:
            ref_logits = _load_artifact_data(args.ref_path, key=args.ref_key)
            cand_logits = _load_artifact_data(args.cand_path, key=args.cand_key)

        if args.prefill_vs_decode:
            pvd = evaluate_prefill_vs_decode_k3_kl(
                ref_logits,
                cand_logits,
                prefill_offset=args.prefill_offset,
                k3_kl_tol=args.k3_tol,
                k3_kl_max_tol=args.k3_max_tol,
                rel_l2_tol=args.rel_l2_tol,
                temperature=args.temperature,
                chunk_positions=args.chunk_positions,
            )
            if args.as_json:
                print(json.dumps(pvd.to_dict(), indent=2, sort_keys=True))
            else:
                print(
                    f"passed={pvd.passed} steps={pvd.num_steps} k3_mean={pvd.overall.k3_kl_mean:.6g} "
                    f"k3_max={pvd.overall.k3_kl_max:.6g} drift_slope={pvd.drift_slope:.6g} "
                    f"top1={pvd.overall.top1_agreement:.4f} top5={pvd.overall.top5_overlap:.4f}"
                )
            return 0 if pvd.passed else 1

        k3_rep = compare_logits_k3(
            ref_logits,
            cand_logits,
            k3_kl_tol=args.k3_tol,
            k3_kl_max_tol=args.k3_max_tol,
            rel_l2_tol=args.rel_l2_tol,
            temperature=args.temperature,
            chunk_positions=args.chunk_positions,
        )
        if args.as_json:
            print(json.dumps(k3_rep.to_dict(), indent=2, sort_keys=True))
        else:
            print(
                f"passed={k3_rep.passed} positions={k3_rep.num_positions} vocab={k3_rep.vocab_size} "
                f"k3_mean={k3_rep.k3_kl_mean:.6g} k3_max={k3_rep.k3_kl_max:.6g} "
                f"fwd_mean={k3_rep.forward_kl_mean:.6g} top1={k3_rep.top1_agreement:.4f} "
                f"top5={k3_rep.top5_overlap:.4f} rel_l2={k3_rep.rel_l2:.6g} cosine={k3_rep.cosine:.6f}"
            )
        return 0 if k3_rep.passed else 1

    raise ValueError(f"unsupported subcommand: {args.command!r}")


__all__ = (
    "CAPTURE_MANIFEST_SCHEMA",
    "HBM_TRAFFIC_MISPREDICTION_RATIO",
    "CaptureAdapter",
    "CaptureManifest",
    "CapturedCallRecord",
    "LogitsK3Report",
    "PrefillVsDecodeK3Report",
    "ReplayParityReport",
    "RoutingHistogramReport",
    "RoutingRegime",
    "TensorMeta",
    "analyze_routing_histogram",
    "capture_module_calls",
    "compare_logits_k3",
    "evaluate_prefill_vs_decode_k3_kl",
    "load_captured_manifest",
    "main",
    "replay_captured_call",
)


if __name__ == "__main__":
    raise SystemExit(main())
