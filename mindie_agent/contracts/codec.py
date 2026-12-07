# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import Field, fields
from enum import Enum
from types import UnionType
from typing import Protocol, TypeGuard, TypeVar, Union, cast, get_args, get_origin, get_type_hints

from .digest import canonical_bytes, canonical_digest, verify_digest
from .errors import CodecError
from .ir import (
    RECORDS,
    BenchCaseSpec,
    SealedBenchCase,
    SealedCalibrationBundle,
    SealedCalibrationOverlay,
)

SCHEMA = "mindie-ir/1.0"
_Record = TypeVar("_Record", covariant=True)


class _RecordConstructor(Protocol[_Record]):
    def __call__(self, **fields: object) -> _Record: ...


class _SealedRecord(Protocol):
    @property
    def body(self) -> object: ...


def _is_json_object(value: object) -> TypeGuard[dict[str, object]]:
    return type(value) is dict


def _is_json_array(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """JSON object-pairs hook that rejects repeated keys at any depth."""
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise CodecError("$", f"duplicate_key:{key}")
        out[key] = val
    return out


def _nonfinite(token: str) -> None:
    raise CodecError("$", f"nonfinite:{token}")


def _float_number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise CodecError("$", "nonfinite_float")
    return value


def _check_nesting(root: object) -> None:
    pending = [(root, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > 64:
            raise CodecError("$", "nesting_limit")
        if _is_json_object(item):
            pending.extend((value, depth + 1) for value in item.values())
        elif _is_json_array(item):
            pending.extend((value, depth + 1) for value in item)


def load_json(raw: str | bytes, *, max_bytes: int) -> object:
    try:
        data = raw.encode("utf-8") if type(raw) is str else cast(bytes, raw)
        if len(data) > max_bytes:
            raise CodecError("$", "wire_size")
        parsed: object = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=_nonfinite,
            parse_float=_float_number,
        )
        _check_nesting(parsed)
        return parsed
    except CodecError:
        raise
    except (ValueError, RecursionError) as exc:
        raise CodecError("$", "invalid_json") from exc


class IRCodec:
    def __init__(self, records: tuple[type[object], ...], sealed: dict[type[object], str]) -> None:
        self._types = {cls.__name__: cls for cls in records}
        if len(self._types) != len(records):
            raise ValueError("duplicate_type_tag")
        self._hints = {cls: cast(dict[str, object], get_type_hints(cls)) for cls in records}
        record_fields = cast(Callable[[type[object]], tuple[Field[object], ...]], fields)
        self._fields = {cls: tuple(f.name for f in record_fields(cls)) for cls in records}
        self._sealed = dict(sealed)
        for cls in self._sealed:
            if self._fields[cls] != ("body", "sha256") or self._hints[cls]["sha256"] is not str:
                raise ValueError("invalid_sealed_schema")

    def _value(self, t: object, v: object, p: str, *, encode: bool) -> object:
        origin: object = get_origin(t)
        args: tuple[object, ...] = get_args(t)
        if origin in (UnionType, Union):
            for arm in args:
                # A dataclass discriminator is decisive once matched. Preserve its failure path.
                if arm in self._fields and (
                    type(v) is arm
                    if encode
                    else _is_json_object(v) and v.get("__type__") == arm.__name__
                ):
                    return self._value(arm, v, p, encode=encode)
            for arm in args:
                try:
                    return self._value(arm, v, p, encode=encode)
                except CodecError:
                    continue
            raise CodecError(p, "union_no_match")
        if origin is tuple:
            if type(v) is not (tuple if encode else list):
                raise CodecError(p, "tuple_wire_type")
            seq = cast(tuple[object, ...] | list[object], v)
            schema: Iterator[object]
            if len(args) == 2 and args[1] is Ellipsis:
                schema = (args[0] for _ in seq)
            else:
                if len(seq) != len(args):
                    raise CodecError(p, "tuple_arity")
                schema = iter(args)
            items = [
                self._value(a, x, f"{p}[{i}]", encode=encode)
                for i, (a, x) in enumerate(zip(schema, seq, strict=True))
            ]
            return items if encode else tuple(items)
        if isinstance(t, cast(type[object], type)) and issubclass(cast(type[object], t), Enum):
            enum_type = cast(type[Enum], t)
            if encode and type(v) is t:
                value: object = cast(Enum, v).value
                return value
            if not encode and type(v) in (str, int):
                try:
                    member = enum_type(v)
                except ValueError as exc:
                    raise CodecError(p, "enum_value") from exc
                member_value: object = member.value
                if type(member_value) is type(v):
                    return member
            raise CodecError(p, "enum_type")
        if t in self._fields:
            return self._record(t, v, p, encode=encode)
        if t not in (str, int, float, bool, type(None)) or type(v) is not t:
            raise CodecError(p, "scalar_type")
        if t is float and not math.isfinite(cast(float, v)):
            raise CodecError(p, "nonfinite_float")
        return v

    def _record(self, cls: type[object], v: object, p: str, *, encode: bool) -> object:
        names = self._fields[cls]
        if encode:
            if type(v) is not cls:
                raise CodecError(p, "record_type")
            values: dict[str, object] = {}
            for name in names:
                value: object = getattr(v, name)  # ALLOWED_REFLECT: fields come from the registered dataclass schema.
                values[name] = value
        else:
            if not _is_json_object(v) or v.get("__type__") != cls.__name__:
                raise CodecError(p, "record_tag")
            if set(v) != {*names, "__type__"}:
                raise CodecError(p, "record_fields")
            values = v
        data = {
            name: self._value(self._hints[cls][name], values[name], f"{p}.{name}", encode=encode)
            for name in names
        }
        if cls in self._sealed:
            body = cast(_SealedRecord, v).body if encode else data["body"]
            expected = self.digest(self._sealed[cls], body)
            if not verify_digest(cast(str, data["sha256"]), expected):
                raise CodecError(f"{p}.sha256", "seal_mismatch")
        if encode:
            return {"__type__": cls.__name__, **data}
        try:
            return cast(_RecordConstructor[object], cls)(**data)
        except ValueError as exc:
            raise CodecError(p, str(exc)) from exc

    def encode(self, body: object) -> dict[str, object]:
        cls = type(body)
        if cls not in self._fields:
            raise CodecError("$", "unregistered_type")
        record = cast(dict[str, object], self._record(cls, body, "$", encode=True))
        return {"__schema__": SCHEMA, **record}

    def decode(self, raw: object, *, expect: type[object] | None = None) -> object:
        if not _is_json_object(raw) or raw.get("__schema__") != SCHEMA:
            raise CodecError("$", "schema_version")
        tag = raw.get("__type__")
        cls = self._types.get(tag) if type(tag) is str else None
        if cls is None or (expect is not None and cls is not expect):
            raise CodecError("$", "record_tag")
        payload = {k: v for k, v in raw.items() if k != "__schema__"}
        try:
            return self._record(cls, payload, "$", encode=False)
        except RecursionError as exc:
            raise CodecError("$", "nesting_limit") from exc

    def dumps(self, body: object) -> bytes:
        return canonical_bytes(self.encode(body))

    def loads(
        self, raw: str | bytes, *, expect: type[object] | None = None, max_bytes: int = 128 * 1024 * 1024
    ) -> object:
        return self.decode(load_json(raw, max_bytes=max_bytes), expect=expect)

    def digest(self, domain: str, body: object) -> str:
        return canonical_digest(domain, self.encode(body))

    def seal(self, wrapper: type[_Record], body: object) -> _Record:
        if type(body) is not self._hints[wrapper]["body"]:
            raise CodecError("$.body", "seal_body_type")
        constructor = cast(_RecordConstructor[_Record], wrapper)
        return constructor(body=body, sha256=self.digest(self._sealed[wrapper], body))


CODEC = IRCodec(
    RECORDS,
    {
        SealedBenchCase: "bench-case/1",
        SealedCalibrationOverlay: "calibration-overlay/1",
        SealedCalibrationBundle: "calibration-bundle/1",
    },
)
encode = CODEC.encode
decode = CODEC.decode
dumps = CODEC.dumps
loads = CODEC.loads


def seal_case(body: BenchCaseSpec) -> SealedBenchCase:
    return CODEC.seal(SealedBenchCase, body)
