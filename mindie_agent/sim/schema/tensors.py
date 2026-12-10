# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strided tensor views without storage allocation.

[Role] Describe address maps and decide whether a reshape can share storage.
[Invariants] Views preserve addresses; only materialization changes storage.
  Strides and offsets count elements, independently of the payload dtype.
[Timeouts & Locks] O(rank) metadata operations, no device contexts or locks.
[Side-Effect Policy] Immutable metadata only; never allocates tensor payloads.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from math import prod
from typing import Literal, TypedDict

from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.op_enums import OperandLayoutKind
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, LookupResult, Slot
from mindie_agent.sim.schema.overrides import Override

#: How a value obtains its execution-time binding.  ``static`` means the
#: declaration is already complete; the other kinds name the symbol, event or
#: external input that supplies the value.  A dynamic binding is never silently
#: replaced by a default.
TensorBindingKind = Literal["static", "symbolic", "event", "external"]
TENSOR_BINDINGS: frozenset[TensorBindingKind] = frozenset({"static", "symbolic", "event", "external"})
_TENSOR_BINDING_MAP: dict[str, TensorBindingKind] = {
    "static": "static",
    "symbolic": "symbolic",
    "event": "event",
    "external": "external",
}


def parse_tensor_binding_kind(raw: str) -> TensorBindingKind:
    if raw in _TENSOR_BINDING_MAP:
        return _TENSOR_BINDING_MAP[raw]
    raise ValueError(f"tensor_value_binding_unknown:{raw}")


class TensorLayoutFields(TypedDict):
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    storage_shape: tuple[int, ...]


class TensorValueFields(TypedDict):
    producer: str
    dtype: DTypeCode
    layout: TensorLayoutFields
    output: str | int
    quant: str
    layout_kind: str
    storage: str
    alias_of: str
    state_version: int | JsonNull
    binding: str
    binding_name: str


@dataclass(frozen=True)
class TensorLayout:
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int = 0
    storage_shape: tuple[int, ...] = field(default_factory=tuple)

    @classmethod
    def contiguous(cls, shape: Iterable[int]) -> TensorLayout:
        shape = tuple(shape)
        stride, strides = 1, []
        for size in reversed(shape):
            strides.append(stride)
            stride *= max(1, size)
        return cls(shape, tuple(reversed(strides)), storage_shape=shape)

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def is_contiguous(self) -> bool:
        if not self.elements:
            return True
        stride = 1
        for size, actual in zip(reversed(self.shape), reversed(self.strides), strict=True):
            if size != 1 and actual != stride:
                return False
            stride *= size
        return True

    def narrow(self, axis: int, start: int, length: int) -> TensorLayout:
        axis %= len(self.shape)
        if start < 0 or length < 0 or start + length > self.shape[axis]:
            raise ValueError("tensor_slice_exceeds_dimension")
        shape = list(self.shape)
        shape[axis] = length
        return replace(self, shape=tuple(shape), offset=self.offset + start * self.strides[axis])

    def permute(self, axes: Iterable[int]) -> TensorLayout:
        axes = tuple(axes)
        if sorted(axes) != list(range(len(self.shape))):
            raise ValueError("tensor_permutation_requires_each_axis")
        return replace(self, shape=tuple(self.shape[i] for i in axes),
                       strides=tuple(self.strides[i] for i in axes))

    def reshape_view(self, shape: Iterable[int]) -> LookupResult[TensorLayout]:
        """Find a layout with the same address sequence in a new shape."""
        shape = tuple(shape)
        if any(size < 0 for size in shape) or prod(shape) != self.elements:
            raise ValueError("reshape_requires_same_element_count")
        if not self.elements:
            return LookupResult.hit(replace(TensorLayout.contiguous(shape), offset=self.offset,
                                            storage_shape=self.storage_shape))
        # A contiguous chunk can be split into arbitrary dimensions. Crossing
        # a gap between chunks would change addresses and requires a copy.
        chunks: list[tuple[int, int]] = []
        for size, stride in zip(reversed(self.shape), reversed(self.strides), strict=True):
            if size == 1:
                continue
            if chunks and stride == chunks[-1][0] * chunks[-1][1]:
                chunks[-1] = chunks[-1][0] * size, chunks[-1][1]
            else:
                chunks.append((size, stride))
        index, strides = len(shape) - 1, [0] * len(shape)
        for count, stride in chunks or [(1, 1)]:
            consumed = 1
            while index >= 0 and (consumed < count or shape[index] == 1):
                strides[index] = consumed * stride
                consumed *= shape[index]
                index -= 1
            if consumed != count:
                return LookupResult.miss()
        if index >= 0:
            return LookupResult.miss()
        return LookupResult.hit(replace(self, shape=shape, strides=tuple(strides)))

    def to_dict(self) -> TensorLayoutFields:
        # Direct projection: ``dataclasses.asdict`` recurses through every
        # declared field (53k calls for one 92-layer model) only to copy tuple
        # values verbatim.  The layout is two tuples and two integers.
        return {"shape": self.shape, "strides": self.strides,
                "offset": self.offset, "storage_shape": self.storage_shape}


_UNSPECIFIED_STATE_VERSION: Override[int] = Override()


@dataclass(frozen=True)
class TensorValue:
    """One typed logical value with its own representation and binding.

    ``dtype`` describes the payload.  A quantisation scheme, physical layout
    family, storage identity, state version and execution binding are separate
    fields: a model-level activation dtype must not stand in for all of them.
    ``alias_of`` and ``storage`` are identities, not allocations; buffer
    lifetime belongs to the program's allocation effects.
    """

    producer: str
    dtype: DTypeCode
    layout: TensorLayout
    output: str | int = 0
    #: Payload quantisation scheme (e.g. ``w8a8``/``mxfp4``).  Scale and
    #: zero-point are independent associated values, never folded in here.
    quant: str = ""
    #: Storage layout family (``strided``/``nz``/``fractal``), distinct from
    #: the element strides carried by ``layout``.
    layout_kind: OperandLayoutKind = "strided"
    #: Physical buffer identity when the value is materialised; empty for an
    #: abstract value that has no allocation at this layer.
    storage: str = ""
    #: Logical value identity this value aliases; empty means no alias.
    alias_of: str = ""
    #: State generation this value reads or writes, when it is state.
    state_version: Slot[int] = EMPTY_SLOT
    #: ``static``/``symbolic``/``event``/``external`` binding source.
    binding: TensorBindingKind = "static"
    #: Symbol, event or external input that supplies a dynamic binding.
    binding_name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DTypeCode):
            raise ModelingError(f"tensor_value_dtype_requires_dtype_code:{self.dtype!r}")
        if not isinstance(self.layout, TensorLayout):
            raise TypeError("tensor_value_layout_requires_tensor_layout")
        if not isinstance(self.output, (str, int)) or isinstance(self.output, bool):
            raise TypeError("tensor_value_output_requires_string_or_int")
        for name, value in (
            ("producer", self.producer), ("quant", self.quant), ("layout_kind", self.layout_kind),
            ("storage", self.storage), ("alias_of", self.alias_of), ("binding", self.binding),
            ("binding_name", self.binding_name),
        ):
            if not isinstance(value, str):
                raise TypeError(f"tensor_value_{name}_requires_string")
        if not self.layout_kind:
            raise ValueError("tensor_value_layout_kind_requires_nonempty_string")
        if self.binding not in TENSOR_BINDINGS:
            raise ValueError(f"tensor_value_binding_unknown:{self.binding}")
        if self.binding != "static" and not self.binding_name:
            raise ValueError(f"tensor_value_binding_name_required:{self.binding}")
        if self.state_version.present and (
                not isinstance(self.state_version.value, int) or isinstance(self.state_version.value, bool)
                or self.state_version.value < 0):
            raise ValueError("tensor_value_state_version_requires_nonnegative_int")

    def narrow(self, axis: int, start: int, length: int) -> TensorValue:
        return replace(self, layout=self.layout.narrow(axis, start, length))

    def permute(self, axes: Iterable[int]) -> TensorValue:
        return replace(self, layout=self.layout.permute(axes))

    def with_binding(self, binding: TensorBindingKind, name: str = "",
                     *, state_version: Override[int] = _UNSPECIFIED_STATE_VERSION) -> TensorValue:
        """Return the same representation bound to another execution source."""
        return replace(self, binding=binding, binding_name=name,
                       state_version=Slot.of(state_version.value) if state_version.specified else self.state_version)

    @property
    def key(self) -> tuple[str, DTypeCode, TensorLayout, str | int, str, str, str, str, Slot[int], str, str]:
        return (self.producer, self.dtype, self.layout, self.output, self.quant,
                self.layout_kind, self.storage, self.alias_of,
                self.state_version, self.binding, self.binding_name)

    def to_dict(self) -> TensorValueFields:
        return {
            "producer": self.producer, "dtype": self.dtype,
            "layout": self.layout.to_dict(), "output": self.output,
            "quant": self.quant, "layout_kind": self.layout_kind,
            "storage": self.storage, "alias_of": self.alias_of,
            "state_version": self.state_version.value if self.state_version.present else JsonNull.NULL, "binding": self.binding,
            "binding_name": self.binding_name,
        }


__all__ = ["TENSOR_BINDINGS", "TensorBindingKind", "TensorLayout", "TensorValue", "parse_tensor_binding_kind"]
