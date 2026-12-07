# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Small JSON/shape helpers shared by the public extension surface.

[Role] Convert public declaration data into deterministic, immutable values.
[Invariants] Only finite JSON values are accepted; mapping keys become strings.
  Unknown objects are rejected instead of being stringified into unstable code.
[Timeouts & Locks] Pure in-memory conversion; no I/O or locks.
[Side-Effect Policy] No persistent state and no mutation of caller values.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import SupportsFloat, SupportsIndex, TypeAlias, TypeGuard

from mindie_agent.sim.schema.json_wire import JsonTree, PlainJsonValue

from .errors import ExtensionError

_Scalar: TypeAlias = str | int | float | bool | None
DeclarationValue: TypeAlias = _Scalar | Mapping[str, "DeclarationValue"] | Sequence["DeclarationValue"]
FrozenMapping: TypeAlias = MappingProxyType[str, "FrozenValue"]
FrozenValue: TypeAlias = _Scalar | FrozenMapping | tuple["FrozenValue", ...]
NumberInput: TypeAlias = str | bytes | bytearray | SupportsFloat | SupportsIndex


def _is_mapping(value: DeclarationValue | Path) -> TypeGuard[Mapping[str, DeclarationValue]]:
    return isinstance(value, Mapping)


def _is_array(value: DeclarationValue) -> TypeGuard[Sequence[DeclarationValue]]:
    return isinstance(value, (list, tuple))


def text(value: DeclarationValue, reason: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExtensionError(reason)
    return value.strip()


def name(value: DeclarationValue, reason: str) -> str:
    value = text(value, reason)
    if not all(ch.isalnum() or ch in "_.:-" for ch in value):
        raise ExtensionError(reason + ":invalid_characters")
    return value


def finite_number(value: NumberInput, reason: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise ExtensionError(reason)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ExtensionError(reason) from exc
    if not math.isfinite(result) or result < minimum:
        raise ExtensionError(reason)
    return result


def json_value(value: DeclarationValue, reason: str) -> PlainJsonValue:
    """Return a private JSON-compatible copy; reject non-finite/unknown values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExtensionError(reason + ":non_finite_number")
        return value
    if _is_mapping(value):
        return {str(key): json_value(item, reason) for key, item in value.items()}
    if _is_array(value):
        return [json_value(item, reason) for item in value]
    raise ExtensionError(reason + ":unsupported_type:" + type(value).__name__)


def canonical_json(value: DeclarationValue, reason: str) -> str:
    try:
        return json.dumps(json_value(value, reason), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExtensionError(reason + ":not_serializable") from exc


def digest(value: DeclarationValue, reason: str) -> str:
    return digest_bytes(canonical_json(value, reason).encode("utf-8"))


def digest_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def _freeze(value: DeclarationValue, reason: str) -> FrozenValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExtensionError(reason + ":non_finite_number")
        return value
    if _is_mapping(value):
        return MappingProxyType({str(key): _freeze(item, reason)
                                 for key, item in value.items()})
    if _is_array(value):
        return tuple(_freeze(item, reason) for item in value)
    raise ExtensionError(reason + ":unsupported_type:" + type(value).__name__)


def frozen_mapping(value: DeclarationValue, reason: str) -> FrozenMapping:
    if value is None:
        return MappingProxyType({})
    if not _is_mapping(value):
        raise ExtensionError(reason)
    return MappingProxyType({str(key): _freeze(item, reason) for key, item in value.items()})


def frozen_tuple(value: DeclarationValue, reason: str) -> tuple[FrozenValue, ...]:
    if value is None:
        return ()
    if not _is_array(value):
        raise ExtensionError(reason)
    return tuple(_freeze(item, reason) for item in value)


def _safe_float(value: NumberInput | JsonTree) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _unwrap_model_input(model_spec_or_id: JsonTree | Path) -> JsonTree | Path:
    """Accept catalog strings, HF config mappings, or ModelBlueprint projections."""
    if isinstance(model_spec_or_id, Mapping):
        proj = model_spec_or_id.get("sim_config_projection")
        if isinstance(proj, Mapping):
            config = proj.get("hf_config")
            if isinstance(config, Mapping):
                return deepcopy(dict(config))
        return deepcopy(dict(model_spec_or_id))
    return model_spec_or_id
