# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded Chrome trace streaming for array and object roots.

Ignored object fields are validated and skipped in chunks. Event values are
decoded once, with a size bound and deadline checks. A parse error invalidates
the read, including any prefix already yielded to the caller.

[Timeouts & Locks]
  Optional wall-clock deadline only; no locks, SQL or background threads.
[Side-Effect Policy]
  Reads one trace file; never writes or mutates the capture.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from . import _dfx_trace
from .events import ProfilerQueryError, ProfilerSchemaError

_DEFAULT_CHUNK = 1024 * 1024
_DEADLINE_EVERY = 4096
_STRING_SPECIAL = re.compile(r'["\\\x00-\x1f]')
_DIGITS = re.compile(r"[0-9]+")
_HEX = "0123456789abcdefABCDEF"
_LITERALS = {"t": "true", "f": "false", "n": "null", "N": "NaN", "I": "Infinity"}


def _check_deadline(path: Path, deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise ProfilerQueryError(f"{path.name}: trace stream deadline exceeded")


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            number = Decimal(value.strip())
        except (InvalidOperation, ValueError):
            return None
        if not number.is_finite():
            return None
        return float(number)
    return None


def _ns_from_us(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
        if not number.is_finite():
            return None
        return int((number * Decimal(1000)).to_integral_value())
    except (InvalidOperation, ValueError, OverflowError) as exc:
        _dfx_trace.record_degraded("trace_timestamp_invalid", str(exc))
        return None


def _json_number(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"unsupported trace argument type: {type(value).__name__}")


_MAX_VALUE_BYTES = 4 * 1024 * 1024
_NUMBER_TOKEN = re.compile(r"[0-9.eE+-]+")


class _JsonStream:
    """Small incremental JSON reader; only one value is materialised at a time."""

    def __init__(
        self, path: Path, *, chunk_bytes: int = _DEFAULT_CHUNK,
        deadline: float | None = None, max_value_bytes: int | None = None,
    ) -> None:
        self.path = path
        self.chunk_bytes = min(_DEFAULT_CHUNK * 4, max(4096, int(chunk_bytes)))
        self.max_value_bytes = _MAX_VALUE_BYTES if max_value_bytes is None else max(1, int(max_value_bytes))
        self._handle = path.open("r", encoding="utf-8-sig", newline="")
        self._buffer = ""
        self._pos = 0
        self._eof = False
        self._decoder = json.JSONDecoder(parse_float=Decimal)
        self._consumed_chars = 0
        self._deadline = deadline

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> _JsonStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _fill(self, minimum: int | None = None, *, limit: int | None = None) -> bool:
        _check_deadline(self.path, self._deadline)
        if self._eof:
            return False
        size = self.chunk_bytes if minimum is None else max(self.chunk_bytes, int(minimum))
        chunk = self._handle.read(size if limit is None else min(size, limit))
        if not chunk:
            self._eof = True
            return False
        if self._pos:
            self._consumed_chars += self._pos
            self._buffer = self._buffer[self._pos:]
            self._pos = 0
        # Exponential refill bounds total buffer copying for multi-chunk values.
        self._buffer += chunk
        return True

    def _compact(self) -> None:
        if self._pos > 65536 or self._pos == len(self._buffer):
            self._consumed_chars += self._pos
            self._buffer = self._buffer[self._pos:]
            self._pos = 0

    def peek(self) -> str:
        self._skip_ws()
        return self._peek_raw()

    def _peek_raw(self) -> str:
        if self._pos == len(self._buffer) and not self._fill():
            return ""
        return self._buffer[self._pos]

    def _skip_ws(self) -> None:
        while True:
            size = len(self._buffer)
            while self._pos < size and self._buffer[self._pos] in " \t\r\n":
                self._pos += 1
            if self._pos < size or not self._fill():
                return

    def expect(self, char: str) -> None:
        if self.peek() != char:
            raise self._error(f"expected {char!r}")
        self._pos += 1

    def _error(self, detail: str) -> ProfilerSchemaError:
        offset = self._consumed_chars + self._pos
        return ProfilerSchemaError(f"{self.path.name}: invalid JSON trace at char {offset}: {detail}")

    def _value_too_large(self, bound: int) -> None:
        _dfx_trace.record_integrity(dropped_records=1, dropped_reasons=["trace_value_too_large"])
        raise ProfilerQueryError(
            f"{self.path.name}: single JSON value exceeds {bound} byte bound"
        )

    def _fill_value(self, bound: int) -> bool:
        retained = len(self._buffer) - self._pos
        if retained > bound:
            self._value_too_large(bound)
        return self._fill(max(retained, self.chunk_bytes), limit=bound + 1 - retained)

    def value(self, *, max_value_bytes: int | None = None) -> Any:
        bound = self.max_value_bytes if max_value_bytes is None else max_value_bytes
        char = self.peek()
        if not char or char not in '[{"-0123456789tfnNI':
            raise self._error("expected JSON value")
        while True:
            # A numeric token can be split inside its fraction or exponent.
            token = _NUMBER_TOKEN.match(self._buffer, self._pos)
            if token is not None and token.end() == len(self._buffer) and self._fill_value(bound):
                continue
            try:
                value, end = self._decoder.raw_decode(self._buffer, self._pos)
            except json.JSONDecodeError as exc:
                if self._fill_value(bound):
                    continue
                raise self._error(exc.msg) from exc
            if end - self._pos > bound:
                self._value_too_large(bound)
            raw = self._buffer[self._pos:end]
            if not raw.isascii() and len(raw.encode("utf-8")) > bound:
                self._value_too_large(bound)
            self._pos = end
            self._compact()
            return value

    def _skip_string(self) -> None:
        self.expect('"')
        while self._peek_raw():
            match = _STRING_SPECIAL.search(self._buffer, self._pos)
            if match is None:
                self._pos = len(self._buffer)
                continue
            self._pos = match.end()
            if match[0] == '"':
                return
            if match[0] != "\\":
                raise self._error("unescaped control character in string")
            escape = self._peek_raw()
            if not escape or escape not in '"\\/bfnrtu':
                raise self._error("invalid string escape")
            self._pos += 1
            if escape == "u":
                for _ in range(4):
                    digit = self._peek_raw()
                    if not digit or digit not in _HEX:
                        raise self._error("invalid Unicode escape")
                    self._pos += 1
        raise self._error("unterminated string")

    def _skip_digits(self) -> None:
        if not ("0" <= self._peek_raw() <= "9"):
            raise self._error("expected decimal digit")
        while match := _DIGITS.match(self._buffer, self._pos):
            self._pos = match.end()
            self._peek_raw()

    def _skip_literal(self, text: str) -> None:
        for char in text:
            if self._peek_raw() != char:
                raise self._error(f"expected {text!r}")
            self._pos += 1

    def _skip_container(self, closing: str) -> None:
        self._pos += 1
        if self.peek() != closing:
            while True:
                if closing == "}":
                    self._skip_string()
                    self.expect(":")
                self.skip_value()
                if self.peek() != ",":
                    break
                self._pos += 1
        self.expect(closing)

    def _skip_number(self) -> None:
        if self._peek_raw() == "-":
            self._pos += 1
            if self._peek_raw() == "I":
                self._skip_literal("Infinity")
                return
        if self._peek_raw() == "0":
            self._pos += 1
        else:
            self._skip_digits()
        if self._peek_raw() == ".":
            self._pos += 1
            self._skip_digits()
        if self._peek_raw() in ("e", "E"):
            self._pos += 1
            if self._peek_raw() in ("+", "-"):
                self._pos += 1
            self._skip_digits()

    def skip_value(self, *, deadline: float | None = None) -> None:
        """Validate and discard a JSON value without retaining its contents."""
        if deadline is not None:
            self._deadline = deadline if self._deadline is None else min(self._deadline, deadline)
        _check_deadline(self.path, self._deadline)
        char = self.peek()
        if char == '"':
            self._skip_string()
        elif char in ("[", "{"):
            self._skip_container("]" if char == "[" else "}")
        elif char in _LITERALS:
            self._skip_literal(_LITERALS[char])
        else:
            self._skip_number()

    def expect_eof(self) -> None:
        if self.peek():
            raise self._error("trailing data after root JSON value")

    def iter_array(self) -> Iterator[Any]:
        self.expect("[")
        if self.peek() == "]":
            self._pos += 1
            self._compact()
            return
        while True:
            yield self.value()
            self._compact()
            char = self.peek()
            if char == ",":
                self._pos += 1
                continue
            if char == "]":
                self._pos += 1
                self._compact()
                return
            raise self._error("expected ',' or ']' in trace array")


def iter_trace_events(
    trace_path: str | Path, *, chunk_bytes: int = _DEFAULT_CHUNK,
    timeout_s: float | None = None, max_value_bytes: int | None = None, max_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield events from either supported root. Discard the prefix on failure."""
    path = Path(trace_path)
    if not path.is_file():
        raise ProfilerSchemaError(f"trace file not found: {path}")
    deadline = None if timeout_s is None else time.perf_counter() + max(0.1, float(timeout_s))
    try:
        yield from _iter_document(path, chunk_bytes, deadline, max_value_bytes, max_rows)
    except (ProfilerSchemaError, ValueError, RecursionError, InvalidOperation) as exc:
        _dfx_trace.record_integrity(skipped_corrupt_lines=1)
        if isinstance(exc, ProfilerSchemaError):
            raise
        raise ProfilerSchemaError(f"{path.name}: invalid JSON trace: {exc}") from exc


def _iter_document(
    path: Path, chunk_bytes: int, deadline: float | None, max_value_bytes: int | None, max_rows: int | None,
) -> Iterator[dict[str, Any]]:
    with _JsonStream(
        path, chunk_bytes=chunk_bytes, deadline=deadline, max_value_bytes=max_value_bytes,
    ) as stream:
        def events() -> Iterator[dict[str, Any]]:
            for count, item in enumerate(stream.iter_array(), 1):
                if max_rows is not None and count > max_rows:
                    raise ProfilerQueryError(f"{path.name}: Chrome trace row budget {max_rows} exceeded")
                if count % _DEADLINE_EVERY == 0:
                    _check_deadline(path, deadline)
                if isinstance(item, dict):
                    yield item
                else:
                    _dfx_trace.record_degraded("non_object_trace_event", type(item).__name__)
                    _dfx_trace.record_integrity(
                        dropped_records=1,
                        dropped_reasons=[f"non_object_trace_event:{type(item).__name__}"],
                    )

        char = stream.peek()
        if char == "[":
            yield from events()
            stream.expect_eof()
            return
        if char != "{":
            raise stream._error("root must be an array or an object with traceEvents")
        stream.expect("{")
        found = False
        if stream.peek() == "}":
            stream._pos += 1
            stream.expect_eof()
            raise ProfilerSchemaError(f"{path.name}: object root has no traceEvents array")
        while True:
            if stream.peek() != '"':
                raise stream._error("expected string key in trace object")
            key = stream.value(max_value_bytes=_MAX_VALUE_BYTES)
            stream.expect(":")
            if key == "traceEvents":
                if found:
                    raise stream._error("duplicate traceEvents field")
                found = True
                if stream.peek() != "[":
                    raise stream._error("traceEvents must be an array")
                yield from events()
            elif key == "profilingType":
                if stream.value() == "op":
                    raise ProfilerSchemaError(f"{path.name}: pipe timeline; supply an exported native device trace")
            else:
                stream.skip_value(deadline=deadline)
            char = stream.peek()
            if char == ",":
                stream._pos += 1
                continue
            if char == "}":
                stream._pos += 1
                break
            raise stream._error("expected ',' or '}' in trace object")
        stream.expect_eof()
        if not found:
            raise ProfilerSchemaError(f"{path.name}: object root has no traceEvents array")



__all__ = ["_JsonStream", "_json_number", "_ns_from_us", "_number", "iter_trace_events"]
