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
import io
import json
import math
import os
import pickle
import sys
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from mindie_agent.contracts.kernel import require_sha256

CAPTURE_MANIFEST_SCHEMA: str = "mindie-capture-manifest/1"
HBM_TRAFFIC_MISPREDICTION_RATIO: float = 1.25
RoutingRegime = Literal["uniform", "moderately_skewed", "highly_concentrated"]
CapturePhase = Literal["decode", "prefill", "mixed"]

_VALID_CAPTURE_PHASES: frozenset[str] = frozenset({"decode", "prefill", "mixed"})

_TENSOR_TAG_KEY: str = "__mindie_captured_tensor__"
_OPAQUE_TAG_KEY: str = "__mindie_captured_opaque__"
_ADAPTER_TAG_KEY: str = "__mindie_captured_adapter__"
_DEFAULT_LOGITS_CHUNK_POSITIONS: int = 128
_SAFE_PRIMITIVE_TYPES: tuple[type[object], ...] = (bool, int, float, str, bytes)
_SHA256_CHUNK_BYTES: int = 1 << 20
_DTYPE_ELEMENT_SIZES: dict[str, int] = {
    "torch.float32": 4,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.float64": 8,
    "torch.int8": 1,
    "torch.uint8": 1,
    "torch.int16": 2,
    "torch.int32": 4,
    "torch.int64": 8,
    "torch.bool": 1,
    "torch.complex64": 8,
    "torch.complex128": 16,
    "torch.float8_e4m3fn": 1,
    "torch.float8_e5m2": 1,
}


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


def _is_usable_metadata_value(value: Any) -> bool:
    """Return True iff value is a concrete, non-null, non-empty metadata value."""
    if value is None:
        return False
    val_type = type(value)
    if val_type is bool or val_type is int:
        return True
    if val_type is float:
        return math.isfinite(value)
    if val_type is str:
        return bool(value.strip())
    if val_type is bytes:
        return len(value) > 0
    if isinstance(value, (tuple, list)):
        return len(value) > 0 and all(_is_usable_metadata_value(item) for item in value)
    if isinstance(value, Mapping):
        return len(value) > 0 and all(_is_usable_metadata_value(item) for item in value.values())
    return False


def _collect_manifest_metadata_map(
    raw_map: Mapping[str, Any],
    prefix: str,
    usable_out: list[str],
    unusable_out: list[str],
) -> None:
    """Partition mapping metadata entries into usable non-null/non-empty keys vs unusable keys."""
    for key in sorted(raw_map.keys(), key=str):
        child = f"{prefix}.{key}" if prefix else str(key)
        val = raw_map[key]
        if isinstance(val, Mapping):
            if not val:
                if child not in unusable_out:
                    unusable_out.append(child)
            else:
                _collect_manifest_metadata_map(val, child, usable_out, unusable_out)
        elif _is_usable_metadata_value(val):
            if child not in usable_out:
                usable_out.append(child)
        else:
            if child not in unusable_out:
                unusable_out.append(child)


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
    phase: CapturePhase | None = None
    metadata_keys: tuple[str, ...] = ()
    opaque_fields: tuple[str, ...] = ()
    capture_group_id: str | None = None
    step_id: int | str | None = None
    unusable_metadata_keys: tuple[str, ...] = ()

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
        if self.phase is not None and (type(self.phase) is not str or self.phase not in _VALID_CAPTURE_PHASES):
            raise ValueError(
                f"invalid capture phase {self.phase!r}; expected one of {sorted(_VALID_CAPTURE_PHASES)}"
            )
        if not isinstance(self.metadata_keys, tuple) or not all(
            type(k) is str and bool(k.strip()) for k in self.metadata_keys
        ):
            raise ValueError("metadata_keys must be a tuple of non-empty strings")
        if not isinstance(self.opaque_fields, tuple) or not all(
            type(k) is str and bool(k.strip()) for k in self.opaque_fields
        ):
            raise ValueError("opaque_fields must be a tuple of non-empty strings")
        if self.capture_group_id is not None and (
            type(self.capture_group_id) is not str or not self.capture_group_id.strip()
        ):
            raise ValueError(
                f"capture_group_id must be a non-empty string when provided, got {self.capture_group_id!r}"
            )
        if self.step_id is not None:
            if type(self.step_id) is int:
                if self.step_id < 0:
                    raise ValueError(f"step_id must be a non-negative int, got {self.step_id!r}")
            elif type(self.step_id) is str:
                if not self.step_id.strip():
                    raise ValueError(f"step_id must be a non-empty string, got {self.step_id!r}")
            else:
                raise ValueError(f"step_id must be int or str when provided, got {self.step_id!r}")
        if not isinstance(self.unusable_metadata_keys, tuple) or not all(
            type(k) is str and bool(k.strip()) for k in self.unusable_metadata_keys
        ):
            raise ValueError("unusable_metadata_keys must be a tuple of non-empty strings")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "call_index": self.call_index,
            "module_name": self.module_name,
            "inputs": [m.to_dict() for m in self.inputs],
            "kwargs_meta": [m.to_dict() for m in self.kwargs_meta],
            "outputs": [m.to_dict() for m in self.outputs],
            "payload_file": self.payload_file,
            "payload_sha256": self.payload_sha256,
        }
        if self.phase is not None:
            out["phase"] = self.phase
        if self.metadata_keys:
            out["metadata_keys"] = list(self.metadata_keys)
        if self.opaque_fields:
            out["opaque_fields"] = list(self.opaque_fields)
        if self.capture_group_id is not None:
            out["capture_group_id"] = self.capture_group_id
        if self.step_id is not None:
            out["step_id"] = self.step_id
        if self.unusable_metadata_keys:
            out["unusable_metadata_keys"] = list(self.unusable_metadata_keys)
        return out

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
        meta_keys: list[str] = []
        unusable_meta_keys: list[str] = []
        if "metadata_keys" in raw and raw["metadata_keys"] is not None:
            raw_meta_keys = raw["metadata_keys"]
            if not isinstance(raw_meta_keys, (list, tuple)):
                raise ValueError("CapturedCallRecord 'metadata_keys' must be a sequence of strings")
            meta_keys.extend(raw_meta_keys)
        if "unusable_metadata_keys" in raw and raw["unusable_metadata_keys"] is not None:
            raw_unusable = raw["unusable_metadata_keys"]
            if not isinstance(raw_unusable, (list, tuple)):
                raise ValueError("CapturedCallRecord 'unusable_metadata_keys' must be a sequence of strings")
            for item in raw_unusable:
                if item not in unusable_meta_keys:
                    unusable_meta_keys.append(item)
        if "metadata" in raw and raw["metadata"] is not None:
            raw_meta_map = raw["metadata"]
            if not isinstance(raw_meta_map, Mapping):
                raise ValueError("CapturedCallRecord 'metadata' must be a mapping")
            _collect_manifest_metadata_map(raw_meta_map, "", meta_keys, unusable_meta_keys)
        if unusable_meta_keys:
            unusable_set = set(unusable_meta_keys)
            meta_keys = [k for k in meta_keys if k not in unusable_set]
        opaque_raw: Any = None
        if "opaque_fields" in raw and raw["opaque_fields"] is not None:
            opaque_raw = raw["opaque_fields"]
        elif "opaque_inputs" in raw and raw["opaque_inputs"] is not None:
            opaque_raw = raw["opaque_inputs"]
        opaque_fields: tuple[str, ...] = ()
        if opaque_raw is not None:
            if not isinstance(opaque_raw, (list, tuple)):
                raise ValueError("CapturedCallRecord 'opaque_fields' must be a sequence of strings")
            opaque_fields = tuple(opaque_raw)
        phase_val = raw.get("phase")
        group_id_val = raw.get("capture_group_id")
        step_id_val = raw.get("step_id")
        return cls(
            call_index=raw["call_index"],
            module_name=raw["module_name"],
            inputs=tuple(TensorMeta.from_dict(item) for item in raw["inputs"]),
            kwargs_meta=tuple(TensorMeta.from_dict(item) for item in raw["kwargs_meta"]),
            outputs=tuple(TensorMeta.from_dict(item) for item in raw["outputs"]),
            payload_file=raw["payload_file"],
            payload_sha256=raw["payload_sha256"],
            phase=phase_val,
            metadata_keys=tuple(meta_keys),
            opaque_fields=opaque_fields,
            capture_group_id=group_id_val,
            step_id=step_id_val,
            unusable_metadata_keys=tuple(unusable_meta_keys),
        )


@dataclass(frozen=True, slots=True)
class CaptureManifest:
    """Validated top-level capture manifest loaded from manifest.json."""

    schema_version: str
    name: str
    module_class: str
    calls: tuple[CapturedCallRecord, ...]
    manifest_path: str | None = None
    captured_phases: tuple[CapturePhase, ...] = ()
    metadata_keys: tuple[str, ...] = ()
    unusable_metadata_keys: tuple[str, ...] = ()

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
        if not isinstance(self.captured_phases, tuple) or not all(
            type(p) is str and p in _VALID_CAPTURE_PHASES for p in self.captured_phases
        ):
            raise ValueError(
                f"manifest captured_phases must contain only {sorted(_VALID_CAPTURE_PHASES)}"
            )
        if not isinstance(self.metadata_keys, tuple) or not all(
            type(k) is str and bool(k.strip()) for k in self.metadata_keys
        ):
            raise ValueError("manifest metadata_keys must be a tuple of non-empty strings")
        if not isinstance(self.unusable_metadata_keys, tuple) or not all(
            type(k) is str and bool(k.strip()) for k in self.unusable_metadata_keys
        ):
            raise ValueError("manifest unusable_metadata_keys must be a tuple of non-empty strings")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "name": self.name,
            "module_class": self.module_class,
            "calls": [c.to_dict() for c in self.calls],
        }
        if self.captured_phases:
            out["captured_phases"] = list(self.captured_phases)
        if self.metadata_keys:
            out["metadata_keys"] = list(self.metadata_keys)
        if self.unusable_metadata_keys:
            out["unusable_metadata_keys"] = list(self.unusable_metadata_keys)
        return out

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
        phases_raw: list[Any] = []
        if "captured_phases" in raw and raw["captured_phases"] is not None:
            if not isinstance(raw["captured_phases"], (list, tuple)):
                raise ValueError("capture manifest 'captured_phases' must be a sequence")
            phases_raw.extend(raw["captured_phases"])
        elif "phases" in raw and raw["phases"] is not None:
            if not isinstance(raw["phases"], (list, tuple)):
                raise ValueError("capture manifest 'phases' must be a sequence")
            phases_raw.extend(raw["phases"])
        elif "phase" in raw and raw["phase"] is not None:
            phases_raw.append(raw["phase"])
        meta_keys: list[str] = []
        unusable_meta_keys: list[str] = []
        if "metadata_keys" in raw and raw["metadata_keys"] is not None:
            if not isinstance(raw["metadata_keys"], (list, tuple)):
                raise ValueError("capture manifest 'metadata_keys' must be a sequence")
            meta_keys.extend(raw["metadata_keys"])
        if "unusable_metadata_keys" in raw and raw["unusable_metadata_keys"] is not None:
            if not isinstance(raw["unusable_metadata_keys"], (list, tuple)):
                raise ValueError("capture manifest 'unusable_metadata_keys' must be a sequence")
            for item in raw["unusable_metadata_keys"]:
                if item not in unusable_meta_keys:
                    unusable_meta_keys.append(item)
        if "metadata" in raw and raw["metadata"] is not None:
            if not isinstance(raw["metadata"], Mapping):
                raise ValueError("capture manifest 'metadata' must be a mapping")
            _collect_manifest_metadata_map(raw["metadata"], "", meta_keys, unusable_meta_keys)
        if unusable_meta_keys:
            unusable_set = set(unusable_meta_keys)
            meta_keys = [k for k in meta_keys if k not in unusable_set]
        return cls(
            schema_version=raw["schema_version"],
            name=raw["name"],
            module_class=raw["module_class"],
            calls=tuple(CapturedCallRecord.from_dict(item) for item in raw["calls"]),
            manifest_path=str(manifest_path) if manifest_path is not None else None,
            captured_phases=tuple(phases_raw),
            metadata_keys=tuple(meta_keys),
            unusable_metadata_keys=tuple(unusable_meta_keys),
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


def _extract_metadata_and_opaque(
    obj: Any,
    prefix: str,
    metadata_out: list[str],
    opaque_out: list[str],
    *,
    adapters: Sequence[CaptureAdapter] = (),
    unusable_metadata_out: list[str] | None = None,
) -> None:
    """Record usable non-null/non-empty metadata keys, unusable keys, and opaque field paths."""
    if _is_torch_tensor(obj):
        return
    adapter = _match_adapter(obj, adapters)
    if adapter is not None:
        adapted = adapter.to_payload(obj)
        if not isinstance(adapted, Mapping):
            raise TypeError(
                f"CaptureAdapter {_adapter_type_id(adapter)}.to_payload() must return a Mapping, "
                f"got {type(adapted).__name__}"
            )
        _extract_metadata_and_opaque(
            adapted,
            prefix,
            metadata_out,
            opaque_out,
            adapters=adapters,
            unusable_metadata_out=unusable_metadata_out,
        )
        return
    if isinstance(obj, Mapping):
        if not obj:
            if prefix and prefix != "arg" and unusable_metadata_out is not None and prefix not in unusable_metadata_out:
                unusable_metadata_out.append(prefix)
            return
        for key in sorted(obj.keys(), key=str):
            child_name = f"{prefix}.{key}" if prefix else str(key)
            _extract_metadata_and_opaque(
                obj[key],
                child_name,
                metadata_out,
                opaque_out,
                adapters=adapters,
                unusable_metadata_out=unusable_metadata_out,
            )
        return
    if isinstance(obj, (tuple, list)):
        if prefix and prefix != "arg" and all(item is None or type(item) in _SAFE_PRIMITIVE_TYPES for item in obj):
            if _is_usable_metadata_value(obj):
                if prefix not in metadata_out:
                    metadata_out.append(prefix)
            elif unusable_metadata_out is not None and prefix not in unusable_metadata_out:
                unusable_metadata_out.append(prefix)
            return
        for idx, item in enumerate(obj):
            child_name = f"{prefix}_{idx}" if prefix == "arg" else f"{prefix}[{idx}]"
            _extract_metadata_and_opaque(
                item,
                child_name,
                metadata_out,
                opaque_out,
                adapters=adapters,
                unusable_metadata_out=unusable_metadata_out,
            )
        return
    if obj is None or type(obj) in _SAFE_PRIMITIVE_TYPES:
        if prefix and prefix != "arg":
            if _is_usable_metadata_value(obj):
                if prefix not in metadata_out:
                    metadata_out.append(prefix)
            elif unusable_metadata_out is not None and prefix not in unusable_metadata_out:
                unusable_metadata_out.append(prefix)
        return
    label = prefix or f"{type(obj).__module__}.{type(obj).__qualname__}"
    if label not in opaque_out:
        opaque_out.append(label)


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
    phase: CapturePhase | None = None,
    capture_group_id: str | None = None,
    step_id: int | str | None = None,
) -> Iterator[list[CapturedCallRecord]]:
    """Attach paired pre/post forward hooks to capture pre-mutation inputs, storage aliases, and post-forward outputs."""
    if not _is_int(max_calls) or max_calls < 1:
        raise ValueError(f"max_calls must be a positive int, got {max_calls!r}")
    if type(save_tensors) is not bool:
        raise ValueError(f"save_tensors must be a bool, got {save_tensors!r}")
    if type(name) is not str or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if phase is not None and (type(phase) is not str or phase not in _VALID_CAPTURE_PHASES):
        raise ValueError(f"invalid capture phase {phase!r}; expected one of {sorted(_VALID_CAPTURE_PHASES)}")
    if capture_group_id is not None and (type(capture_group_id) is not str or not capture_group_id.strip()):
        raise ValueError(f"capture_group_id must be a non-empty string when provided, got {capture_group_id!r}")
    if step_id is not None:
        if type(step_id) is int:
            if step_id < 0:
                raise ValueError(f"step_id must be a non-negative int, got {step_id!r}")
        elif type(step_id) is str:
            if not step_id.strip():
                raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
        else:
            raise ValueError(f"step_id must be int or str when provided, got {step_id!r}")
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
        tuple[list[TensorMeta], list[TensorMeta], list[str], list[str], list[str], Any, Any, list[Any] | None]
    ] = []
    module_class = f"{type(module).__module__}.{type(module).__qualname__}"

    def _capture_pre(args: Any, kwargs: Mapping[str, Any]) -> None:
        if len(records) >= max_calls:
            return
        input_metas: list[TensorMeta] = []
        kwargs_metas: list[TensorMeta] = []
        metadata_keys: list[str] = []
        unusable_metadata_keys: list[str] = []
        opaque_fields: list[str] = []
        _extract_tensor_metas(args, "arg", input_metas, adapters=validated_adapters)
        _extract_metadata_and_opaque(
            args,
            "arg",
            metadata_keys,
            opaque_fields,
            adapters=validated_adapters,
            unusable_metadata_out=unusable_metadata_keys,
        )
        if kwargs:
            kwargs_dict = dict(kwargs)
            _extract_tensor_metas(kwargs_dict, "", kwargs_metas, adapters=validated_adapters)
            _extract_metadata_and_opaque(
                kwargs_dict,
                "",
                metadata_keys,
                opaque_fields,
                adapters=validated_adapters,
                unusable_metadata_out=unusable_metadata_keys,
            )

        args_snap: Any = None
        kwargs_snap: Any = None
        in_storages: list[Any] | None = None
        if save_tensors:
            in_table = _StorageCaptureTable()
            args_snap = _snapshot_for_payload(args, in_table, validated_adapters)
            kwargs_snap = _snapshot_for_payload(dict(kwargs), in_table, validated_adapters)
            in_storages = in_table.storages

        pending_inputs.append(
            (
                input_metas,
                kwargs_metas,
                metadata_keys,
                unusable_metadata_keys,
                opaque_fields,
                args_snap,
                kwargs_snap,
                in_storages,
            )
        )

    def _capture_post(output: Any) -> None:
        if not pending_inputs:
            return
        (
            input_metas,
            kwargs_metas,
            metadata_keys,
            unusable_metadata_keys,
            opaque_fields,
            args_snap,
            kwargs_snap,
            in_storages,
        ) = pending_inputs.pop()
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
                phase=phase,
                metadata_keys=tuple(metadata_keys),
                opaque_fields=tuple(opaque_fields),
                capture_group_id=capture_group_id,
                step_id=step_id,
                unusable_metadata_keys=tuple(unusable_metadata_keys),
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
            captured_phases=(phase,) if phase is not None else (),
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
# 1b. Subgraph Capture Completeness Contract & Preset Archetype Factories
# ---------------------------------------------------------------------------


def _validate_unique_nonempty_names(values: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a sequence of strings, got {type(values).__name__}")
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if type(item) is not str or not item.strip():
            raise ValueError(f"{label} entries must be non-empty strings, got {item!r}")
        cleaned = item.strip()
        if cleaned in seen:
            raise ValueError(f"duplicate entry {cleaned!r} in {label}")
        seen.add(cleaned)
        out.append(cleaned)
    return tuple(out)


def _validate_capture_phases(values: Sequence[str], label: str) -> tuple[CapturePhase, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a sequence of capture phases, got {type(values).__name__}")
    out: list[CapturePhase] = []
    seen: set[str] = set()
    for item in values:
        if type(item) is not str or item not in _VALID_CAPTURE_PHASES:
            raise ValueError(
                f"invalid phase {item!r} in {label}; expected one of {sorted(_VALID_CAPTURE_PHASES)}"
            )
        if item not in seen:
            seen.add(item)
            if item == "decode":
                out.append("decode")
            elif item == "prefill":
                out.append("prefill")
            else:
                out.append("mixed")
    return tuple(out)


@dataclass(frozen=True, slots=True)
class SubgraphCaptureContract:
    """Declarative completeness contract for end-to-end replayable subgraph captures."""

    name: str
    required_inputs: tuple[str, ...]
    required_metadata: tuple[str, ...] = ()
    expected_phases: tuple[CapturePhase, ...] = ("decode",)
    allow_opaque_required: bool = False

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError(f"SubgraphCaptureContract.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.required_inputs, tuple):
            raise ValueError("SubgraphCaptureContract.required_inputs must be a tuple of strings")
        _validate_unique_nonempty_names(self.required_inputs, "required_inputs")
        if not isinstance(self.required_metadata, tuple):
            raise ValueError("SubgraphCaptureContract.required_metadata must be a tuple of strings")
        _validate_unique_nonempty_names(self.required_metadata, "required_metadata")
        if not isinstance(self.expected_phases, tuple):
            raise ValueError("SubgraphCaptureContract.expected_phases must be a tuple of phases")
        _validate_capture_phases(self.expected_phases, "expected_phases")
        if type(self.allow_opaque_required) is not bool:
            raise ValueError(
                f"SubgraphCaptureContract.allow_opaque_required must be a bool, got {self.allow_opaque_required!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "required_inputs": list(self.required_inputs),
            "required_metadata": list(self.required_metadata),
            "expected_phases": list(self.expected_phases),
            "allow_opaque_required": self.allow_opaque_required,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SubgraphCaptureContract:
        if not isinstance(raw, Mapping):
            raise ValueError(f"SubgraphCaptureContract payload must be a mapping, got {type(raw).__name__}")
        if "name" not in raw or "required_inputs" not in raw:
            raise ValueError("SubgraphCaptureContract missing required keys: name, required_inputs")
        return cls(
            name=raw["name"],
            required_inputs=_validate_unique_nonempty_names(raw["required_inputs"], "required_inputs"),
            required_metadata=_validate_unique_nonempty_names(
                raw.get("required_metadata", ()), "required_metadata"
            ),
            expected_phases=_validate_capture_phases(raw.get("expected_phases", ("decode",)), "expected_phases"),
            allow_opaque_required=raw.get("allow_opaque_required", False),
        )


@dataclass(frozen=True, slots=True)
class CaptureCompletenessReport:
    """Explicit completeness and replay-readiness audit of a capture manifest against a contract."""

    contract_name: str
    complete: bool
    present_inputs: tuple[str, ...]
    missing_inputs: tuple[str, ...]
    missing_metadata: tuple[str, ...]
    covered_phases: tuple[str, ...]
    missing_phases: tuple[str, ...]
    opaque_blockers: tuple[str, ...]
    remediation: tuple[str, ...]
    inventory_complete: bool = False
    replay_ready: bool = False
    replayable_phases: tuple[str, ...] = ()
    unreplayable_phases: tuple[str, ...] = ()
    payload_blockers: tuple[str, ...] = ()
    replayable_call_indices: tuple[int, ...] = ()
    payload_schema_verified: bool = False
    torch_restore_verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_name": self.contract_name,
            "complete": self.complete,
            "inventory_complete": self.inventory_complete,
            "replay_ready": self.replay_ready,
            "payload_schema_verified": self.payload_schema_verified,
            "torch_restore_verified": self.torch_restore_verified,
            "present_inputs": list(self.present_inputs),
            "missing_inputs": list(self.missing_inputs),
            "missing_metadata": list(self.missing_metadata),
            "covered_phases": list(self.covered_phases),
            "missing_phases": list(self.missing_phases),
            "replayable_phases": list(self.replayable_phases),
            "unreplayable_phases": list(self.unreplayable_phases),
            "opaque_blockers": list(self.opaque_blockers),
            "payload_blockers": list(self.payload_blockers),
            "replayable_call_indices": list(self.replayable_call_indices),
            "remediation": list(self.remediation),
        }


@dataclass(frozen=True, slots=True)
class _OfflineStorageDescriptor:
    nbytes: int
    device: str
    dtype: str


@dataclass(frozen=True, slots=True)
class _OfflineStorageTensor:
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str
    nbytes: int


@dataclass(frozen=True, slots=True)
class _PayloadTensorSpec:
    name: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    storage_offset: int
    is_contiguous: bool
    numel: int


@dataclass(frozen=True, slots=True)
class _CallPayloadCheck:
    replayable: bool
    blockers: tuple[str, ...]
    schema_verified: bool
    torch_verified: bool


class _PayloadCheckError(ValueError):
    """Structured failure raised during capture payload archive/schema validation."""


def _rebuild_offline_u8_storage(
    storage: object,
    storage_offset: object,
    size: object,
    stride: object,
    *_extra: object,
) -> _OfflineStorageTensor:
    if not isinstance(storage, _OfflineStorageDescriptor):
        raise pickle.UnpicklingError(f"expected storage descriptor, got {type(storage).__name__}")
    if not _is_int(storage_offset) or storage_offset != 0:
        raise pickle.UnpicklingError(f"captured storage tensor must have storage_offset=0, got {storage_offset!r}")
    if not isinstance(size, (tuple, list)) or len(size) != 1 or not _is_int(size[0]) or size[0] < 0:
        raise pickle.UnpicklingError(f"captured storage tensor must be 1D uint8, got size={size!r}")
    if not isinstance(stride, (tuple, list)) or len(stride) != 1 or stride[0] != 1:
        raise pickle.UnpicklingError(f"captured storage tensor must have unit stride, got stride={stride!r}")
    nbytes = int(size[0])
    if nbytes > storage.nbytes:
        raise pickle.UnpicklingError(
            f"captured storage tensor size {nbytes} exceeds archive storage bytes {storage.nbytes}"
        )
    return _OfflineStorageTensor(
        shape=(nbytes,),
        stride=(1,),
        dtype=storage.dtype,
        device=storage.device,
        nbytes=nbytes,
    )


_ALLOWED_OFFLINE_GLOBALS: dict[tuple[str, str], object] = {
    ("collections", "OrderedDict"): OrderedDict,
    ("torch", "ByteStorage"): "torch.ByteStorage",
    ("torch", "UntypedStorage"): "torch.UntypedStorage",
    ("torch", "Size"): tuple,
    ("torch", "uint8"): "torch.uint8",
    ("torch.storage", "UntypedStorage"): "torch.UntypedStorage",
    ("torch.storage", "TypedStorage"): "torch.storage.TypedStorage",
    ("torch._utils", "_rebuild_tensor"): _rebuild_offline_u8_storage,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_offline_u8_storage,
    ("torch._utils", "_rebuild_tensor_v3"): _rebuild_offline_u8_storage,
}


class _RestrictedTorchCaptureUnpickler(pickle.Unpickler):
    """Restricted stdlib unpickler for PyTorch ZIP capture payloads (zero arbitrary execution)."""

    def __init__(self, stream: io.BytesIO, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(stream)
        self._prefix = prefix
        self._member_sizes = {info.filename: info.file_size for info in zf.infolist()}

    def find_class(self, module: str, name: str) -> Any:
        allowed = _ALLOWED_OFFLINE_GLOBALS.get((module, name))
        if allowed is None:
            raise pickle.UnpicklingError(f"disallowed global {module}.{name} in capture payload")
        return allowed

    def persistent_load(self, pid: Any) -> _OfflineStorageDescriptor:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"unsupported persistent_id in capture payload: {pid!r}")
        storage_type, key, location, size = pid[1], pid[2], pid[3], pid[4]
        if storage_type not in ("torch.ByteStorage", "torch.UntypedStorage"):
            raise pickle.UnpicklingError(
                f"captured backing storage must be uint8 ByteStorage/UntypedStorage, got {storage_type!r}"
            )
        if type(key) is not str or not key or "/" in key or "\\" in key or ".." in key:
            raise pickle.UnpicklingError(f"unsafe storage key in capture payload: {key!r}")
        if location != "cpu":
            raise pickle.UnpicklingError(f"captured backing storage must reside on cpu, got {location!r}")
        if not _is_int(size) or size < 0:
            raise pickle.UnpicklingError(f"invalid storage size in capture payload: {size!r}")
        member_name = f"{self._prefix}data/{key}"
        member_size = self._member_sizes.get(member_name)
        if member_size is None:
            raise pickle.UnpicklingError(f"missing storage blob {member_name!r} in capture archive")
        if member_size < size:
            raise pickle.UnpicklingError(
                f"truncated storage blob {member_name!r}: expected >= {size} bytes, got {member_size}"
            )
        return _OfflineStorageDescriptor(nbytes=int(size), device="cpu", dtype="torch.uint8")


def _load_captured_payload_zip_offline(payload_path: Path) -> Mapping[str, Any]:
    """Decode and structure-check a PyTorch ZIP .pt capture archive without importing torch."""
    try:
        zf_ctx = zipfile.ZipFile(payload_path, "r")
    except TimeoutError:
        raise
    except (zipfile.BadZipFile, OSError) as exc:
        raise _PayloadCheckError(f"not a valid PyTorch zip archive: {exc}") from exc
    with zf_ctx as zf:
        data_pkl_members = [
            name
            for name in zf.namelist()
            if (name == "data.pkl" or (name.endswith("/data.pkl") and name.count("/") == 1))
            and ".." not in Path(name).parts
        ]
        if len(data_pkl_members) != 1:
            raise _PayloadCheckError(
                f"PyTorch zip archive must contain exactly one top-level data.pkl member, found {data_pkl_members!r}"
            )
        data_pkl_name = data_pkl_members[0]
        prefix = data_pkl_name[: -len("data.pkl")]
        try:
            pkl_bytes = zf.read(data_pkl_name)
        except TimeoutError:
            raise
        except (zipfile.BadZipFile, OSError, KeyError) as exc:
            raise _PayloadCheckError(f"unable to read {data_pkl_name}: {exc}") from exc
        try:
            payload = _RestrictedTorchCaptureUnpickler(io.BytesIO(pkl_bytes), zf, prefix).load()
        except (
            pickle.UnpicklingError,
            EOFError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
        ) as exc:
            raise _PayloadCheckError(f"failed safe deserialization of {data_pkl_name}: {exc}") from exc
    if type(payload) is not dict:
        raise _PayloadCheckError(f"expected dict root in capture payload, got {type(payload).__name__}")
    return payload


def _validate_offline_storage_list(raw_storages: Any, label: str) -> list[int]:
    if type(raw_storages) is not list:
        raise _PayloadCheckError(f"captured payload {label!r} must be a list of 1D uint8 CPU storages")
    nbytes_list: list[int] = []
    for idx, item in enumerate(raw_storages):
        if not isinstance(item, _OfflineStorageTensor):
            raise _PayloadCheckError(f"captured payload {label}[{idx}] must be a 1D uint8 CPU tensor")
        if item.dtype != "torch.uint8" or item.device != "cpu" or len(item.shape) != 1:
            raise _PayloadCheckError(
                f"captured payload {label}[{idx}] must be 1D CPU uint8, "
                f"got shape={item.shape} dtype={item.dtype} device={item.device}"
            )
        nbytes_list.append(item.nbytes)
    return nbytes_list


def _validate_offline_payload_node(
    node: Any,
    storage_nbytes: Sequence[int],
    path: str,
    *,
    call_index: int,
    adapters_by_type: Mapping[str, CaptureAdapter],
) -> None:
    node_type = type(node)
    if node is None or node_type in _SAFE_PRIMITIVE_TYPES:
        return
    if node_type is tuple or node_type is list:
        for idx, item in enumerate(node):
            _validate_offline_payload_node(
                item,
                storage_nbytes,
                f"{path}[{idx}]",
                call_index=call_index,
                adapters_by_type=adapters_by_type,
            )
        return
    if node_type is not dict:
        raise _PayloadCheckError(f"disallowed object type {node_type.__name__} at {path}")

    if _TENSOR_TAG_KEY in node:
        if node[_TENSOR_TAG_KEY] is not True:
            raise _PayloadCheckError(f"malformed tensor tag at {path}")
        required = ("storage_id", "storage_offset", "shape", "stride", "dtype", "device", "is_contiguous")
        missing = [k for k in required if k not in node]
        if missing:
            raise _PayloadCheckError(f"captured tensor entry at {path} missing keys: {missing}")
        sid = node["storage_id"]
        if sid is not None and (not _is_int(sid) or not 0 <= sid < len(storage_nbytes)):
            raise _PayloadCheckError(f"invalid storage_id {sid!r} at {path} (num_storages={len(storage_nbytes)})")
        offset = node["storage_offset"]
        if not _is_int(offset) or offset < 0:
            raise _PayloadCheckError(f"invalid storage_offset {offset!r} at {path}")
        shape = node["shape"]
        stride = node["stride"]
        if type(shape) not in (list, tuple) or type(stride) not in (list, tuple):
            raise _PayloadCheckError(f"invalid shape/stride container at {path}")
        if len(shape) != len(stride) or not all(_is_int(d) and d >= 0 for d in shape) or not all(
            _is_int(s) and s >= 0 for s in stride
        ):
            raise _PayloadCheckError(f"invalid shape={shape!r} or stride={stride!r} at {path}")
        dtype_str = node["dtype"]
        if type(dtype_str) is not str or dtype_str not in _DTYPE_ELEMENT_SIZES:
            raise _PayloadCheckError(f"unsupported tensor dtype {dtype_str!r} at {path}")
        if type(node["device"]) is not str or not node["device"].strip():
            raise _PayloadCheckError(f"invalid device {node['device']!r} at {path}")
        if type(node["is_contiguous"]) is not bool:
            raise _PayloadCheckError(f"invalid is_contiguous {node['is_contiguous']!r} at {path}")
        elem_size = _DTYPE_ELEMENT_SIZES[dtype_str]
        numel = math.prod(shape) if shape else 1
        if sid is None:
            if numel > 0:
                raise _PayloadCheckError(f"non-empty tensor at {path} has storage_id=None")
            return
        if numel > 0:
            max_elem = offset + sum((sz - 1) * st for sz, st in zip(shape, stride, strict=True))
            required_bytes = (max_elem + 1) * elem_size
        else:
            required_bytes = offset * elem_size
        if required_bytes > storage_nbytes[sid]:
            raise _PayloadCheckError(
                f"tensor view at {path} requires {required_bytes} bytes > backing storage {storage_nbytes[sid]} bytes"
            )
        return

    if _ADAPTER_TAG_KEY in node:
        if node[_ADAPTER_TAG_KEY] is not True:
            raise _PayloadCheckError(f"malformed adapter tag at {path}")
        adapter_type = node.get("adapter_type")
        if type(adapter_type) is not str or not adapter_type.strip():
            raise _PayloadCheckError(f"adapter entry at {path} missing valid adapter_type")
        if type(node.get("object_type")) is not str or not node["object_type"].strip():
            raise _PayloadCheckError(f"adapter entry at {path} missing valid object_type")
        if type(node.get("payload")) is not dict:
            raise _PayloadCheckError(f"adapter entry at {path} payload must be a dict")
        if adapter_type not in adapters_by_type:
            raise _PayloadCheckError(f"missing_capture_adapter:{adapter_type}")
        _validate_offline_payload_node(
            node["payload"],
            storage_nbytes,
            f"{path}.payload",
            call_index=call_index,
            adapters_by_type=adapters_by_type,
        )
        return

    if _OPAQUE_TAG_KEY in node:
        opaque_type = node.get("type")
        if node[_OPAQUE_TAG_KEY] is not True or type(opaque_type) is not str or not opaque_type.strip():
            raise _PayloadCheckError(f"malformed opaque entry at {path}")
        raise _PayloadCheckError(f"unrestorable_opaque_fields:call[{call_index}]:{path}({opaque_type})")

    for key, value in node.items():
        if key is not None and type(key) not in _SAFE_PRIMITIVE_TYPES:
            raise _PayloadCheckError(f"disallowed mapping key type {type(key).__name__} at {path}")
        _validate_offline_payload_node(
            value,
            storage_nbytes,
            f"{path}.{key}",
            call_index=call_index,
            adapters_by_type=adapters_by_type,
        )


def _extract_payload_tensor_specs(node: Any, prefix: str, out: list[_PayloadTensorSpec]) -> None:
    if isinstance(node, Mapping):
        if node.get(_TENSOR_TAG_KEY) is True:
            shape = tuple(int(d) for d in node["shape"])
            stride = tuple(int(s) for s in node["stride"])
            numel = math.prod(shape) if shape else 1
            out.append(
                _PayloadTensorSpec(
                    name=prefix,
                    shape=shape,
                    stride=stride,
                    dtype=str(node["dtype"]),
                    storage_offset=int(node["storage_offset"]),
                    is_contiguous=bool(node["is_contiguous"]),
                    numel=numel,
                )
            )
            return
        if node.get(_ADAPTER_TAG_KEY) is True:
            _extract_payload_tensor_specs(node["payload"], prefix, out)
            return
        if node.get(_OPAQUE_TAG_KEY) is True:
            return
        for key in sorted(node.keys(), key=str):
            child_name = f"{prefix}.{key}" if prefix else str(key)
            _extract_payload_tensor_specs(node[key], child_name, out)
        return
    if isinstance(node, (tuple, list)):
        for idx, item in enumerate(node):
            child_name = f"{prefix}_{idx}" if prefix == "arg" else f"{prefix}[{idx}]"
            _extract_payload_tensor_specs(item, child_name, out)


def _extract_payload_metadata_keys(
    node: Any,
    prefix: str,
    usable_out: list[str],
    unusable_out: list[str],
) -> None:
    if isinstance(node, Mapping):
        if node.get(_TENSOR_TAG_KEY) is True or node.get(_OPAQUE_TAG_KEY) is True:
            return
        if node.get(_ADAPTER_TAG_KEY) is True:
            _extract_payload_metadata_keys(node["payload"], prefix, usable_out, unusable_out)
            return
        if not node:
            if prefix and prefix != "arg" and prefix not in unusable_out:
                unusable_out.append(prefix)
            return
        for key in sorted(node.keys(), key=str):
            child_name = f"{prefix}.{key}" if prefix else str(key)
            _extract_payload_metadata_keys(node[key], child_name, usable_out, unusable_out)
        return
    if isinstance(node, (tuple, list)):
        if prefix and prefix != "arg" and all(item is None or type(item) in _SAFE_PRIMITIVE_TYPES for item in node):
            if _is_usable_metadata_value(node):
                if prefix not in usable_out:
                    usable_out.append(prefix)
            elif prefix not in unusable_out:
                unusable_out.append(prefix)
            return
        for idx, item in enumerate(node):
            child_name = f"{prefix}_{idx}" if prefix == "arg" else f"{prefix}[{idx}]"
            _extract_payload_metadata_keys(item, child_name, usable_out, unusable_out)
        return
    if (node is None or type(node) in _SAFE_PRIMITIVE_TYPES) and prefix and prefix != "arg":
        if _is_usable_metadata_value(node):
            if prefix not in usable_out:
                usable_out.append(prefix)
        elif prefix not in unusable_out:
            unusable_out.append(prefix)


def _check_tensor_meta_list_match(
    expected_metas: Sequence[TensorMeta],
    observed_specs: Sequence[_PayloadTensorSpec],
    section: str,
) -> None:
    if len(expected_metas) != len(observed_specs):
        raise _PayloadCheckError(
            f"payload {section} tensor count mismatch: manifest={len(expected_metas)}, payload={len(observed_specs)}"
        )
    for expected, observed in zip(expected_metas, observed_specs, strict=True):
        if (
            expected.name != observed.name
            or expected.shape != observed.shape
            or expected.stride != observed.stride
            or expected.dtype != observed.dtype
            or expected.storage_offset != observed.storage_offset
            or expected.is_contiguous != observed.is_contiguous
        ):
            raise _PayloadCheckError(
                f"payload {section} tensor mismatch for {expected.name!r}: "
                f"manifest=(shape={expected.shape}, stride={expected.stride}, dtype={expected.dtype}, "
                f"offset={expected.storage_offset}, contig={expected.is_contiguous}), "
                f"payload=(name={observed.name!r}, shape={observed.shape}, stride={observed.stride}, "
                f"dtype={observed.dtype}, offset={observed.storage_offset}, contig={observed.is_contiguous})"
            )


def _validate_offline_payload_for_call(
    payload: Mapping[str, Any],
    call: CapturedCallRecord,
    *,
    adapters_by_type: Mapping[str, CaptureAdapter],
) -> None:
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
        raise _PayloadCheckError(f"missing required payload keys: {missing}")
    if payload["schema_version"] != CAPTURE_MANIFEST_SCHEMA:
        raise _PayloadCheckError(f"unsupported schema_version {payload['schema_version']!r}")
    if payload["call_index"] != call.call_index:
        raise _PayloadCheckError(
            f"payload call_index {payload['call_index']!r} != manifest call_index {call.call_index}"
        )
    if payload["module_name"] != call.module_name:
        raise _PayloadCheckError(
            f"payload module_name {payload['module_name']!r} != manifest module_name {call.module_name!r}"
        )

    in_storage_nbytes = _validate_offline_storage_list(payload["storages"], "storages")
    out_storage_nbytes = _validate_offline_storage_list(payload["output_storages"], "output_storages")
    if type(payload["args"]) not in (tuple, list):
        raise _PayloadCheckError("captured payload 'args' must be a tuple or list")
    if type(payload["kwargs"]) is not dict or not all(type(k) is str for k in payload["kwargs"]):
        raise _PayloadCheckError("captured payload 'kwargs' must be a str-keyed dict")

    _validate_offline_payload_node(
        payload["args"],
        in_storage_nbytes,
        "args",
        call_index=call.call_index,
        adapters_by_type=adapters_by_type,
    )
    _validate_offline_payload_node(
        payload["kwargs"],
        in_storage_nbytes,
        "kwargs",
        call_index=call.call_index,
        adapters_by_type=adapters_by_type,
    )
    _validate_offline_payload_node(
        payload["outputs"],
        out_storage_nbytes,
        "outputs",
        call_index=call.call_index,
        adapters_by_type=adapters_by_type,
    )

    in_specs: list[_PayloadTensorSpec] = []
    kw_specs: list[_PayloadTensorSpec] = []
    out_specs: list[_PayloadTensorSpec] = []
    _extract_payload_tensor_specs(payload["args"], "arg", in_specs)
    _extract_payload_tensor_specs(payload["kwargs"], "", kw_specs)
    _extract_payload_tensor_specs(payload["outputs"], "out", out_specs)
    _check_tensor_meta_list_match(call.inputs, in_specs, "inputs")
    _check_tensor_meta_list_match(call.kwargs_meta, kw_specs, "kwargs_meta")
    _check_tensor_meta_list_match(call.outputs, out_specs, "outputs")

    usable_meta: list[str] = []
    unusable_meta: list[str] = []
    _extract_payload_metadata_keys(payload["args"], "arg", usable_meta, unusable_meta)
    _extract_payload_metadata_keys(payload["kwargs"], "", usable_meta, unusable_meta)
    nonempty_tensor_names = {spec.name for spec in (*in_specs, *kw_specs) if spec.numel > 0}
    usable_set = set(usable_meta) | nonempty_tensor_names
    unusable_set = set(unusable_meta)
    for key in call.metadata_keys:
        if key in unusable_set:
            raise _PayloadCheckError(f"metadata key {key!r} is null/empty inside payload")
        if key not in usable_set:
            raise _PayloadCheckError(f"metadata key {key!r} declared in manifest is absent from payload")


def _dry_run_torch_payload_restore(
    torch_mod: Any,
    payload_path: Path,
    *,
    adapters_by_type: Mapping[str, CaptureAdapter],
) -> None:
    try:
        raw_payload = torch_mod.load(payload_path, map_location="cpu", weights_only=True)
        payload = _validate_captured_payload(torch_mod, raw_payload, payload_path)
        in_storages = payload["storages"]
        storage_cache: dict[int, Any] = {}
        _restore_payload_tree(
            torch_mod,
            payload["args"],
            in_storages,
            "cpu",
            storage_cache=storage_cache,
            adapters_by_type=adapters_by_type,
        )
        _restore_payload_tree(
            torch_mod,
            payload["kwargs"],
            in_storages,
            "cpu",
            storage_cache=storage_cache,
            adapters_by_type=adapters_by_type,
        )
        _restore_payload_tree(
            torch_mod,
            payload["outputs"],
            payload["output_storages"],
            "cpu",
            storage_cache={},
            adapters_by_type=adapters_by_type,
        )
    except TimeoutError:
        raise
    except (pickle.UnpicklingError, RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        raise _PayloadCheckError(f"torch weights_only restore failed: {exc}") from exc


def _name_matches_requirement(observed: str, requirement: str) -> bool:
    clean_obs = observed.strip()
    clean_req = requirement.strip()
    return clean_obs == clean_req or clean_obs.endswith(f".{clean_req}")


def _resolve_manifest_for_completeness(
    manifest_or_path: CaptureManifest | Mapping[str, Any] | Path | str,
    *,
    verify_sha256: bool = True,
) -> CaptureManifest:
    match manifest_or_path:
        case CaptureManifest():
            return manifest_or_path
        case Mapping():
            return CaptureManifest.from_dict(manifest_or_path)
        case Path() | str():
            path = Path(manifest_or_path)
            if path.is_dir():
                preferred = path / "manifest.json"
                alt = path / "capture_manifest.json"
                path = preferred if preferred.is_file() else alt
            return load_captured_manifest(path, verify_sha256=verify_sha256)
        case _:
            raise TypeError(
                "manifest_or_path must be a CaptureManifest, mapping, Path, or str, "
                f"got {type(manifest_or_path).__name__}"
            )


def _check_call_payload_replayable(
    call: CapturedCallRecord,
    manifest_dir: Path | None,
    *,
    verify_sha256: bool,
    adapters_by_type: Mapping[str, CaptureAdapter],
    verify_torch_load: bool,
) -> _CallPayloadCheck:
    blockers: list[str] = []
    if call.opaque_fields:
        blockers.append(f"unrestorable_opaque_fields:call[{call.call_index}]:{','.join(call.opaque_fields)}")
    if call.payload_file is None or call.payload_sha256 is None:
        blockers.append(f"call[{call.call_index}] has payload_file=None (captured with save_tensors=False)")
        if not verify_sha256:
            blockers.append("sha256_verification_disabled")
        return _CallPayloadCheck(False, tuple(blockers), False, False)
    if manifest_dir is None:
        blockers.append(
            f"call[{call.call_index}] payload {call.payload_file!r} cannot be verified on disk without "
            "manifest_path or manifest_dir"
        )
        if not verify_sha256:
            blockers.append("sha256_verification_disabled")
        return _CallPayloadCheck(False, tuple(blockers), False, False)
    payload_rel = Path(call.payload_file)
    if payload_rel.is_absolute() or ".." in payload_rel.parts:
        raise ValueError(f"unsafe payload_file path in manifest: {call.payload_file!r}")
    payload_path = (manifest_dir / payload_rel).resolve()
    if not payload_path.is_relative_to(manifest_dir):
        raise ValueError(f"payload_file escapes manifest directory: {call.payload_file!r}")
    if not payload_path.is_file():
        blockers.append(f"call[{call.call_index}] payload file missing on disk: {call.payload_file!r}")
        if not verify_sha256:
            blockers.append("sha256_verification_disabled")
        return _CallPayloadCheck(False, tuple(blockers), False, False)
    if not verify_sha256:
        blockers.append("sha256_verification_disabled")
    else:
        actual_sha256 = _sha256_file_bytes(payload_path)
        if actual_sha256 != call.payload_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {call.payload_file}: "
                f"expected {call.payload_sha256}, got {actual_sha256}"
            )

    schema_verified = False
    torch_verified = False
    try:
        offline_payload = _load_captured_payload_zip_offline(payload_path)
        _validate_offline_payload_for_call(offline_payload, call, adapters_by_type=adapters_by_type)
        schema_verified = True
    except _PayloadCheckError as exc:
        err_msg = str(exc)
        if err_msg.startswith(("unrestorable_opaque_fields:", "missing_capture_adapter:")):
            blockers.append(err_msg)
        else:
            blockers.append(f"invalid_payload_format:{call.payload_file}: {err_msg}")

    if schema_verified:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None and verify_torch_load:
            try:
                import torch as imported_torch

                torch_mod = imported_torch
            except ImportError:
                blockers.append("torch_unavailable_for_payload_deserialization")
        if torch_mod is not None:
            try:
                _dry_run_torch_payload_restore(torch_mod, payload_path, adapters_by_type=adapters_by_type)
                torch_verified = True
            except _PayloadCheckError as exc:
                blockers.append(f"invalid_payload_format:{call.payload_file}: {exc}")

    return _CallPayloadCheck(
        replayable=not blockers and schema_verified,
        blockers=tuple(blockers),
        schema_verified=schema_verified,
        torch_verified=torch_verified,
    )


@dataclass(frozen=True, slots=True)
class _EvaluatedCallGroup:
    phase: str | None
    call_indices: tuple[int, ...]
    present_inputs: tuple[str, ...]
    missing_inputs: tuple[str, ...]
    missing_metadata: tuple[str, ...]
    opaque_blockers: tuple[str, ...]
    payload_blockers: tuple[str, ...]
    inventory_ok: bool
    replay_ready: bool
    payload_schema_verified: bool
    torch_restore_verified: bool


def _evaluate_call_group(
    group_calls: Sequence[tuple[int, CapturedCallRecord]],
    manifest: CaptureManifest,
    contract: SubgraphCaptureContract,
    call_payload_status: Mapping[int, _CallPayloadCheck],
    eff_phase: str | None,
) -> _EvaluatedCallGroup:
    tensor_names: list[str] = []
    meta_names: list[str] = list(manifest.metadata_keys)
    opaque_names: list[str] = []
    call_indices: list[int] = []
    payload_blockers: list[str] = []
    all_schema_verified = bool(group_calls)
    all_torch_verified = bool(group_calls)

    for rec_pos, call in group_calls:
        call_indices.append(call.call_index)
        check = call_payload_status[rec_pos]
        if not check.schema_verified:
            all_schema_verified = False
        if not check.torch_verified:
            all_torch_verified = False
        for payload_err in check.blockers:
            if payload_err not in payload_blockers:
                payload_blockers.append(payload_err)
        for tensor_meta in (*call.inputs, *call.kwargs_meta):
            if tensor_meta.name not in tensor_names:
                tensor_names.append(tensor_meta.name)
            if tensor_meta.numel > 0 and tensor_meta.name not in meta_names:
                meta_names.append(tensor_meta.name)
        for key in call.metadata_keys:
            if key not in meta_names:
                meta_names.append(key)
        for opaque in call.opaque_fields:
            if opaque not in opaque_names:
                opaque_names.append(opaque)

    present_inputs: list[str] = []
    missing_inputs: list[str] = []
    missing_metadata: list[str] = []
    opaque_blockers: list[str] = []

    def _find_opaque_match(req: str) -> str | None:
        for item in opaque_names:
            if _name_matches_requirement(item, req):
                return item
        return None

    for req in contract.required_inputs:
        if any(_name_matches_requirement(obs, req) for obs in tensor_names):
            present_inputs.append(req)
        else:
            opaque_hit = _find_opaque_match(req)
            if opaque_hit is not None and contract.allow_opaque_required:
                present_inputs.append(req)
            else:
                missing_inputs.append(req)
                if opaque_hit is not None and opaque_hit not in opaque_blockers:
                    opaque_blockers.append(opaque_hit)

    for req in contract.required_metadata:
        if any(_name_matches_requirement(obs, req) for obs in meta_names):
            continue
        opaque_hit = _find_opaque_match(req)
        if opaque_hit is not None and contract.allow_opaque_required:
            continue
        missing_metadata.append(req)
        if opaque_hit is not None and opaque_hit not in opaque_blockers:
            opaque_blockers.append(opaque_hit)

    if not contract.allow_opaque_required and opaque_names:
        for item in opaque_names:
            if item not in opaque_blockers:
                opaque_blockers.append(item)

    inventory_ok = not missing_inputs and not missing_metadata and not opaque_blockers
    replay_ready = inventory_ok and not payload_blockers and all_schema_verified
    return _EvaluatedCallGroup(
        phase=eff_phase,
        call_indices=tuple(call_indices),
        present_inputs=tuple(present_inputs),
        missing_inputs=tuple(missing_inputs),
        missing_metadata=tuple(missing_metadata),
        opaque_blockers=tuple(opaque_blockers),
        payload_blockers=tuple(payload_blockers),
        inventory_ok=inventory_ok,
        replay_ready=replay_ready,
        payload_schema_verified=all_schema_verified,
        torch_restore_verified=all_torch_verified,
    )


def _group_rank_key(group: _EvaluatedCallGroup) -> tuple[int, int, int, int, int, int]:
    return (
        0 if group.replay_ready else 1,
        0 if group.inventory_ok else 1,
        len(group.missing_inputs),
        len(group.missing_metadata),
        len(group.opaque_blockers),
        len(group.payload_blockers),
    )


def verify_capture_completeness(
    manifest_or_path: CaptureManifest | Mapping[str, Any] | Path | str,
    contract: SubgraphCaptureContract,
    *,
    captured_phases: Sequence[str] = (),
    require_payloads: bool = True,
    verify_sha256: bool = True,
    manifest_dir: Path | str | None = None,
    adapters: Sequence[CaptureAdapter] = (),
    verify_torch_load: bool = False,
) -> CaptureCompletenessReport:
    """Audit a capture manifest per phase and linked call group for inventory completeness and replay readiness."""
    if not isinstance(contract, SubgraphCaptureContract):
        raise TypeError(f"contract must be a SubgraphCaptureContract, got {type(contract).__name__}")
    if type(require_payloads) is not bool:
        raise TypeError(f"require_payloads must be a bool, got {require_payloads!r}")
    if type(verify_sha256) is not bool:
        raise TypeError(f"verify_sha256 must be a bool, got {verify_sha256!r}")
    if type(verify_torch_load) is not bool:
        raise TypeError(f"verify_torch_load must be a bool, got {verify_torch_load!r}")

    validated_adapters = _validate_adapters(adapters)
    adapters_by_type = {_adapter_type_id(adapter): adapter for adapter in validated_adapters}

    manifest = _resolve_manifest_for_completeness(manifest_or_path, verify_sha256=verify_sha256)
    _validate_capture_phases(captured_phases, "captured_phases")

    resolved_dir: Path | None = None
    if manifest.manifest_path is not None:
        resolved_dir = Path(manifest.manifest_path).resolve().parent
    elif manifest_dir is not None:
        resolved_dir = Path(manifest_dir).resolve()

    call_payload_status: dict[int, _CallPayloadCheck] = {}
    for rec_pos, call in enumerate(manifest.calls):
        call_payload_status[rec_pos] = _check_call_payload_replayable(
            call,
            resolved_dir,
            verify_sha256=verify_sha256,
            adapters_by_type=adapters_by_type,
            verify_torch_load=verify_torch_load,
        )

    def _effective_call_phase(call: CapturedCallRecord) -> str | None:
        # Phase coverage comes strictly from the authoritative phase recorded on each call at capture time.
        # Never allow caller-supplied captured_phases/--phase or manifest-level tags to relabel untagged records.
        return call.phase

    def _call_group_key(call: CapturedCallRecord, eff_phase: str | None) -> tuple[str, str | None, str]:
        if call.capture_group_id is not None:
            return ("group", eff_phase, call.capture_group_id)
        if call.step_id is not None:
            return ("step", eff_phase, str(call.step_id))
        return ("call", eff_phase, str(call.call_index))

    grouped_calls: dict[tuple[str, str | None, str], list[tuple[int, CapturedCallRecord]]] = {}
    for rec_pos, call in enumerate(manifest.calls):
        eff_phase = _effective_call_phase(call)
        gkey = _call_group_key(call, eff_phase)
        if gkey not in grouped_calls:
            grouped_calls[gkey] = []
        grouped_calls[gkey].append((rec_pos, call))

    evaluated_groups: list[_EvaluatedCallGroup] = []
    groups_by_phase: dict[str | None, list[_EvaluatedCallGroup]] = {}
    for (_kind, eff_phase, _gid), members in grouped_calls.items():
        ev = _evaluate_call_group(members, manifest, contract, call_payload_status, eff_phase)
        evaluated_groups.append(ev)
        if eff_phase not in groups_by_phase:
            groups_by_phase[eff_phase] = []
        groups_by_phase[eff_phase].append(ev)

    observed_phase_set = {p for p in groups_by_phase if p is not None}
    covered_phases = tuple(
        [p for p in contract.expected_phases if p in observed_phase_set]
        + sorted(p for p in observed_phase_set if p not in contract.expected_phases)
    )
    missing_phases = tuple(p for p in contract.expected_phases if p not in observed_phase_set)

    replayable_phase_set: set[str] = set()
    inventory_phase_set: set[str] = set()
    replayable_call_indices: list[int] = []
    selected_ready_groups: list[_EvaluatedCallGroup] = []
    for phase_name, phase_groups in groups_by_phase.items():
        if phase_name is None:
            continue
        if any(g.inventory_ok for g in phase_groups):
            inventory_phase_set.add(phase_name)
        ready_groups = [g for g in phase_groups if g.replay_ready]
        if ready_groups:
            replayable_phase_set.add(phase_name)
            selected_ready_groups.append(ready_groups[0])
            for idx in ready_groups[0].call_indices:
                if idx not in replayable_call_indices:
                    replayable_call_indices.append(idx)

    replayable_phases = tuple(
        [p for p in contract.expected_phases if p in replayable_phase_set]
        + sorted(p for p in replayable_phase_set if p not in contract.expected_phases)
    )
    unreplayable_phases = tuple(p for p in contract.expected_phases if p not in replayable_phase_set)

    # Report gaps per required phase without falsely unioning tensors across unrelated calls or phases.
    best_groups: list[_EvaluatedCallGroup] = []
    if contract.expected_phases:
        for req_phase in contract.expected_phases:
            if req_phase in groups_by_phase:
                best_groups.append(min(groups_by_phase[req_phase], key=_group_rank_key))
        if not best_groups and evaluated_groups:
            best_groups.append(min(evaluated_groups, key=_group_rank_key))
    elif evaluated_groups:
        best_groups.append(min(evaluated_groups, key=_group_rank_key))

    if not best_groups:
        present_inputs: tuple[str, ...] = ()
        missing_inputs: tuple[str, ...] = contract.required_inputs
        missing_metadata: tuple[str, ...] = contract.required_metadata
        opaque_blockers: tuple[str, ...] = ()
        payload_blockers: tuple[str, ...] = ("sha256_verification_disabled",) if not verify_sha256 else ()
    else:
        missing_input_set = {req for g in best_groups for req in g.missing_inputs}
        missing_meta_set = {req for g in best_groups for req in g.missing_metadata}
        present_inputs = tuple(req for req in contract.required_inputs if req not in missing_input_set)
        missing_inputs = tuple(req for req in contract.required_inputs if req in missing_input_set)
        missing_metadata = tuple(req for req in contract.required_metadata if req in missing_meta_set)

        opaque_acc: list[str] = []
        payload_acc: list[str] = []
        for g in best_groups:
            for item in g.opaque_blockers:
                if item not in opaque_acc:
                    opaque_acc.append(item)
            for err in g.payload_blockers:
                if err not in payload_acc:
                    payload_acc.append(err)
        if not verify_sha256 and "sha256_verification_disabled" not in payload_acc:
            payload_acc.append("sha256_verification_disabled")
        opaque_blockers = tuple(opaque_acc)
        payload_blockers = tuple(payload_acc)

    if contract.expected_phases:
        inventory_complete = len(manifest.calls) > 0 and all(
            p in inventory_phase_set for p in contract.expected_phases
        )
        replay_ready = (
            verify_sha256
            and len(manifest.calls) > 0
            and all(p in replayable_phase_set for p in contract.expected_phases)
        )
    else:
        inventory_complete = len(manifest.calls) > 0 and any(g.inventory_ok for g in evaluated_groups)
        replay_ready = verify_sha256 and len(manifest.calls) > 0 and any(g.replay_ready for g in evaluated_groups)
        if replay_ready and not replayable_call_indices:
            first_ready = next(g for g in evaluated_groups if g.replay_ready)
            selected_ready_groups.append(first_ready)
            replayable_call_indices.extend(first_ready.call_indices)

    payload_schema_verified = (
        replay_ready
        and bool(selected_ready_groups)
        and all(g.payload_schema_verified for g in selected_ready_groups)
    )
    torch_restore_verified = (
        payload_schema_verified
        and bool(selected_ready_groups)
        and all(g.torch_restore_verified for g in selected_ready_groups)
    )

    complete = replay_ready if require_payloads else inventory_complete

    remediation: list[str] = []
    if not manifest.calls:
        remediation.append(
            f"Capture manifest {manifest.name!r} contains 0 recorded calls; capture live invocations "
            "via capture_module_calls() before claiming subgraph replayability."
        )
    if missing_inputs:
        remediation.append(
            f"Capture missing required input tensor(s) for contract '{contract.name}': "
            f"{', '.join(missing_inputs)}. Hook the full subgraph boundary within one invocation or "
            "explicitly linked capture_group_id/step_id per phase so downstream workers can replay end-to-end."
        )
    if missing_metadata:
        remediation.append(
            f"Capture missing required usable metadata/tiling field(s) for contract '{contract.name}': "
            f"{', '.join(missing_metadata)}. Expose non-null, non-empty values as explicit tensors/kwargs "
            "or serialize via CaptureAdapter."
        )
    if opaque_blockers or any(err.startswith("unrestorable_opaque_fields:") for err in payload_blockers):
        opaque_desc = ", ".join(opaque_blockers) if opaque_blockers else "; ".join(
            err for err in payload_blockers if err.startswith("unrestorable_opaque_fields:")
        )
        remediation.append(
            f"Replace opaque capture field(s) ({opaque_desc}) with a CaptureAdapter "
            "so nested engine tensors and tiling metadata are serialized and replayable."
        )
    if missing_phases:
        remediation.append(
            f"Capture missing workload phase(s) ({', '.join(missing_phases)}) with "
            "capture_module_calls(..., phase=...) before assuming cross-phase coverage."
        )
    if require_payloads and not replay_ready and payload_blockers:
        remediation.append(
            "Re-capture with save_tensors=True, keep SHA-256 verification enabled, and preserve valid "
            f"PyTorch capture .pt archives alongside manifest.json ({'; '.join(payload_blockers)})."
        )

    return CaptureCompletenessReport(
        contract_name=contract.name,
        complete=complete,
        present_inputs=present_inputs,
        missing_inputs=missing_inputs,
        missing_metadata=missing_metadata,
        covered_phases=covered_phases,
        missing_phases=missing_phases,
        opaque_blockers=opaque_blockers,
        remediation=tuple(remediation),
        inventory_complete=inventory_complete,
        replay_ready=replay_ready,
        replayable_phases=replayable_phases,
        unreplayable_phases=unreplayable_phases,
        payload_blockers=payload_blockers,
        replayable_call_indices=tuple(replayable_call_indices),
        payload_schema_verified=payload_schema_verified,
        torch_restore_verified=torch_restore_verified,
    )


def _merge_contract_names(base: tuple[str, ...], extra: Sequence[str], label: str) -> tuple[str, ...]:
    extra_validated = _validate_unique_nonempty_names(extra, label)
    merged = list(base)
    for item in extra_validated:
        if item not in merged:
            merged.append(item)
    return tuple(merged)


def indexed_sparse_attention_contract(
    *,
    expected_phases: Sequence[str] = ("decode", "prefill"),
    extra_inputs: Sequence[str] = (),
    extra_metadata: Sequence[str] = (),
    allow_opaque_required: bool = False,
) -> SubgraphCaptureContract:
    """Generic subgraph capture contract covering upstream indexing/scoring + downstream paged attention."""
    return SubgraphCaptureContract(
        name="indexed_sparse_attention",
        required_inputs=_merge_contract_names(
            ("q", "k", "v", "page_table", "index_q", "index_k_compressed", "index_scales"),
            extra_inputs,
            "extra_inputs",
        ),
        required_metadata=_merge_contract_names(
            ("seq_lens", "block_size", "topk"),
            extra_metadata,
            "extra_metadata",
        ),
        expected_phases=_validate_capture_phases(expected_phases, "expected_phases"),
        allow_opaque_required=allow_opaque_required,
    )


def grouped_moe_contract(
    *,
    expected_phases: Sequence[str] = ("decode", "prefill"),
    extra_inputs: Sequence[str] = (),
    extra_metadata: Sequence[str] = (),
    allow_opaque_required: bool = False,
) -> SubgraphCaptureContract:
    """Generic subgraph capture contract covering MoE routing, dispatch/group indices, and grouped GEMM weights."""
    return SubgraphCaptureContract(
        name="grouped_moe",
        required_inputs=_merge_contract_names(
            ("hidden_states", "router_logits", "topk_ids", "topk_weights", "gate_up_weight", "down_weight"),
            extra_inputs,
            "extra_inputs",
        ),
        required_metadata=_merge_contract_names(
            ("num_experts", "top_k", "group_list"),
            extra_metadata,
            "extra_metadata",
        ),
        expected_phases=_validate_capture_phases(expected_phases, "expected_phases"),
        allow_opaque_required=allow_opaque_required,
    )


def stateful_recurrence_contract(
    *,
    expected_phases: Sequence[str] = ("decode", "prefill"),
    extra_inputs: Sequence[str] = (),
    extra_metadata: Sequence[str] = (),
    allow_opaque_required: bool = False,
) -> SubgraphCaptureContract:
    """Generic subgraph capture contract covering stateful recurrence, conv history, and speculative accept metadata."""
    return SubgraphCaptureContract(
        name="stateful_recurrence",
        required_inputs=_merge_contract_names(
            ("q", "k", "v", "state_pool", "conv_state", "slot_ids", "decay"),
            extra_inputs,
            "extra_inputs",
        ),
        required_metadata=_merge_contract_names(
            ("accept_lens", "seq_lens", "num_candidates"),
            extra_metadata,
            "extra_metadata",
        ),
        expected_phases=_validate_capture_phases(expected_phases, "expected_phases"),
        allow_opaque_required=allow_opaque_required,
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

    # Exact expectation under uniform without-replacement top-k selection per token is E * (1 - (1 - k/E)^T),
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
    p_manifest.add_argument(
        "--contract",
        choices=("indexed_sparse_attention", "grouped_moe", "stateful_recurrence"),
        default=None,
        help="Optional preset subgraph completeness contract to verify against this manifest",
    )
    p_manifest.add_argument(
        "--phase",
        action="append",
        choices=("decode", "prefill", "mixed"),
        default=None,
        help="Optional captured phase tag(s) to supply when auditing a contract",
    )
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
        completeness_report: CaptureCompletenessReport | None = None
        if args.contract is not None:
            preset_factories = {
                "indexed_sparse_attention": indexed_sparse_attention_contract,
                "grouped_moe": grouped_moe_contract,
                "stateful_recurrence": stateful_recurrence_contract,
            }
            contract = preset_factories[args.contract]()
            completeness_report = verify_capture_completeness(
                manifest,
                contract,
                captured_phases=tuple(args.phase) if args.phase is not None else (),
                verify_sha256=not args.no_verify,
            )
        if args.as_json:
            payload = manifest.to_dict()
            if completeness_report is not None:
                payload["completeness"] = completeness_report.to_dict()
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"manifest={manifest.name} class={manifest.module_class} "
                f"calls={len(manifest.calls)} sha256_verified={not args.no_verify}"
            )
            for call in manifest.calls:
                shapes = ", ".join(f"{m.name}:shape={m.shape}:stride={m.stride}:contig={m.is_contiguous}" for m in call.inputs)
                print(f"  call[{call.call_index}] inputs=[{shapes}] payload={call.payload_file}")
            if completeness_report is not None:
                print(
                    f"completeness contract={completeness_report.contract_name} "
                    f"complete={completeness_report.complete} "
                    f"inventory_complete={completeness_report.inventory_complete} "
                    f"replay_ready={completeness_report.replay_ready} "
                    f"missing_inputs={list(completeness_report.missing_inputs)} "
                    f"missing_metadata={list(completeness_report.missing_metadata)} "
                    f"missing_phases={list(completeness_report.missing_phases)}"
                )
        return 0 if (completeness_report is None or completeness_report.complete) else 1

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
    "CaptureCompletenessReport",
    "CaptureManifest",
    "CapturePhase",
    "CapturedCallRecord",
    "LogitsK3Report",
    "PrefillVsDecodeK3Report",
    "ReplayParityReport",
    "RoutingHistogramReport",
    "RoutingRegime",
    "SubgraphCaptureContract",
    "TensorMeta",
    "analyze_routing_histogram",
    "capture_module_calls",
    "compare_logits_k3",
    "evaluate_prefill_vs_decode_k3_kl",
    "grouped_moe_contract",
    "indexed_sparse_attention_contract",
    "load_captured_manifest",
    "main",
    "replay_captured_call",
    "stateful_recurrence_contract",
    "verify_capture_completeness",
)


if __name__ == "__main__":
    raise SystemExit(main())
