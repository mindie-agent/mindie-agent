# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Invocation timing and execution-occurrence identity declarations.

[Role] Parse declared startup/completion constraints and bind an occurrence to
  its real invocation/batch/request/rank scope.
[Invariants] Nonnegative milliseconds; provenance is retained, never a proof
  of universality. Empty declarations introduce no inferred device overhead.
  An occurrence is an identity, not a duration and not a semantic owner.
[Timeouts & Locks] Pure finite metadata; no I/O or locks.
[Side-Effect Policy] Copies caller-owned provenance.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .json_wire import normalize_json

#: Occurrences name what actually executes.  Model/subgraph membership lives
#: in nullable semantic references and never replaces this identity.
OCCURRENCE_KINDS = frozenset({
    "call", "kernel", "phase", "stage", "task", "replay", "request", "batch",
})


@dataclass(frozen=True)
class Occurrence:
    """The real execution identity of one call/kernel/phase/stage.

    ``serial``/``phase``/``generation`` distinguish repeated executions.
    ``request_ids``/``batch_ids``/``rank``/``stream`` bind the occurrence to
    the scope it actually serves.  An empty scope is valid for a standalone
    operator/subgraph fixture.
    """

    kind: str
    name: str
    invocation: str = ""
    phase: str = ""
    serial: int = 0
    request_ids: tuple[str, ...] = ()
    batch_ids: tuple[str, ...] = ()
    rank: Slot[int] = EMPTY_SLOT
    stream: str = ""
    generation: Slot[int] = EMPTY_SLOT

    @classmethod
    def create(
        cls, kind: str, name: str, *, invocation: str = "", phase: str = "", serial: int = 0,
        request_ids: Sequence[str] = (), batch_ids: Sequence[str] = (), rank: Slot[int] = EMPTY_SLOT,
        stream: str = "", generation: Slot[int] = EMPTY_SLOT,
    ) -> Occurrence:
        if isinstance(request_ids, str) or isinstance(batch_ids, str):
            raise TypeError("occurrence_scope_ids_require_sequence")
        return cls(kind, name, invocation, phase, serial, tuple(request_ids), tuple(batch_ids),
                   rank, stream, generation)

    def __post_init__(self) -> None:
        if self.kind not in OCCURRENCE_KINDS:
            raise ValueError(f"occurrence_kind_unknown:{self.kind}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("occurrence_name_invalid")
        for name, value in (("invocation", self.invocation), ("phase", self.phase), ("stream", self.stream)):
            if type(value) is not str:
                raise TypeError(f"occurrence_{name}_requires_string")
        if type(self.serial) is not int or self.serial < 0:
            raise ValueError("occurrence_serial_requires_nonnegative_int")
        for name, values in (("request_ids", self.request_ids), ("batch_ids", self.batch_ids)):
            if not isinstance(values, tuple):
                raise TypeError("occurrence_scope_ids_require_tuple")
            if not all(isinstance(value, str) and value for value in values):
                raise ValueError(f"occurrence_{name}_invalid")
            if len(set(values)) != len(values):
                raise ValueError(f"occurrence_{name}_duplicate")
        for name, slot in (("rank", self.rank), ("generation", self.generation)):
            if slot.present and (type(slot.value) is not int or slot.value < 0):
                raise ValueError(f"occurrence_{name}_requires_nonnegative_int")

    def to_dict(self) -> JsonObject:
        return {
            "kind": self.kind, "name": self.name,
            "invocation": self.invocation, "phase": self.phase,
            "serial": self.serial, "request_ids": list(self.request_ids),
            "batch_ids": list(self.batch_ids), "rank": self.rank.value if self.rank.present else JsonNull.NULL,
            "stream": self.stream, "generation": self.generation.value if self.generation.present else JsonNull.NULL,
        }

    @property
    def key(self) -> tuple[str, str, str, str, int, tuple[str, ...], tuple[str, ...], Slot[int], str, Slot[int]]:
        return (self.kind, self.name, self.invocation, self.phase, self.serial,
                self.request_ids, self.batch_ids, self.rank, self.stream,
                self.generation)


def _wire_null(value: JsonNull) -> None:
    if value is not JsonNull.NULL:
        raise TypeError(f"invocation_provenance_not_json:{value!r}")


def invocation_wire_json(payload: JsonObject) -> str:
    """Keep the v1 JSON byte sequence used for invocation cache signatures."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_wire_null)


_EMPTY_PROVENANCE: Mapping[str, JsonValue] = MappingProxyType({})


class InvocationProvenance(Mapping[str, JsonValue]):
    __slots__ = ("_entries", "_signature")

    def __init__(self, values: Mapping[str, JsonValue] = _EMPTY_PROVENANCE) -> None:
        if not isinstance(values, Mapping):
            raise TypeError("invocation_provenance_requires_mapping")
        entries = normalize_json(dict(values))
        if not isinstance(entries, dict):
            raise TypeError("invocation_provenance_requires_mapping")
        self._entries = entries
        self._signature = invocation_wire_json(entries)

    @property
    def signature(self) -> str:
        return self._signature

    @classmethod
    def from_mapping(cls, values: Mapping[str, JsonValue]) -> InvocationProvenance:
        if isinstance(values, cls):
            return values
        return cls(values)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, key: str) -> JsonValue:
        return deepcopy(self._entries[key])


def _declared_ms(name: str, value: JsonValue | Real) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Real)):
        raise ValueError(f"invocation_{name}_requires_finite_nonnegative_number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"invocation_{name}_requires_finite_nonnegative_number")
    return number


@dataclass(frozen=True)
class FloorConstraint:
    """One independently provenanced startup/completion floor contribution.

    ``_FloorJoinProgram``/`InvocationProgram` keep every merged source separate
    so physical admission can accept one constraint while the Engine still
    honors the maximum over all of them.
    """

    startup_ms: float = 0.0
    minimum_ms: float = 0.0
    provenance: InvocationProvenance = field(default_factory=InvocationProvenance)
    source_kind: str = "invocation"

    @classmethod
    def create(
        cls, startup_ms: float, minimum_ms: float, provenance: Mapping[str, JsonValue],
        source_kind: str = "invocation",
    ) -> FloorConstraint:
        return cls(_declared_ms("startup_ms", startup_ms), _declared_ms("minimum_ms", minimum_ms),
                   InvocationProvenance.from_mapping(provenance), source_kind)

    def __post_init__(self) -> None:
        _declared_ms("startup_ms", self.startup_ms)
        _declared_ms("minimum_ms", self.minimum_ms)
        if not isinstance(self.source_kind, str) or not self.source_kind:
            raise ValueError("floor_constraint_requires_source_kind")

    @property
    def _cache_sig(self) -> tuple[float, float, str, str]:
        return (self.startup_ms, self.minimum_ms, self.provenance.signature, self.source_kind)

    def to_dict(self) -> JsonObject:
        return {
            "startup_ms": float(self.startup_ms),
            "minimum_ms": float(self.minimum_ms),
            "provenance": dict(self.provenance),
            "source_kind": self.source_kind,
        }


@dataclass(frozen=True)
class InvocationTiming:
    startup_ms: float = 0.0
    minimum_ms: float = 0.0
    provenance: InvocationProvenance = field(default_factory=InvocationProvenance)

    @classmethod
    def create(
        cls, *, provenance: Mapping[str, JsonValue], startup_ms: float = 0.0, minimum_ms: float = 0.0,
    ) -> InvocationTiming:
        return cls(_declared_ms("startup_ms", startup_ms), _declared_ms("minimum_ms", minimum_ms),
                   InvocationProvenance.from_mapping(provenance))

    def __post_init__(self) -> None:
        _declared_ms("startup_ms", self.startup_ms)
        _declared_ms("minimum_ms", self.minimum_ms)

    @property
    def _cache_sig(self) -> tuple[float, float, str]:
        return (self.startup_ms, self.minimum_ms, self.provenance.signature)

    @classmethod
    def from_mapping(cls, data: Mapping[str, JsonValue]) -> InvocationTiming:
        if not isinstance(data, Mapping):
            raise TypeError("invocation_timing_requires_mapping")
        unknown = set(data) - {"startup_ms", "minimum_ms", "provenance"}
        if unknown:
            raise ValueError("invocation_timing_unknown_fields:" + ",".join(sorted(unknown)))
        provenance = data.get("provenance", {})
        if not isinstance(provenance, dict):
            raise TypeError("invocation_provenance_requires_mapping")
        return cls.create(
            startup_ms=_declared_ms("startup_ms", data.get("startup_ms", 0.0)),
            minimum_ms=_declared_ms("minimum_ms", data.get("minimum_ms", 0.0)),
            provenance=provenance,
        )

    def to_dict(self) -> JsonObject:
        return {
            "startup_ms": float(self.startup_ms),
            "minimum_ms": float(self.minimum_ms),
            "provenance": dict(self.provenance),
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "minimum_ms": encode(float(self.minimum_ms)),
            "provenance": encode(self.provenance),
            "startup_ms": encode(float(self.startup_ms)),
        }


__all__ = ["FloorConstraint", "InvocationTiming", "OCCURRENCE_KINDS", "Occurrence"]


