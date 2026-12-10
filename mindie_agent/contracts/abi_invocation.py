# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical shared ABI invocation IR across modeled (sim) and captured (profiler) paths.

[Role]
  Publish the single stdlib-only immutable contract ``AbiInvocationSpec``
  (``schema_version="mindie.abi_invocation/1"``) binding named C-ABI input/output
  tensors (logical + physical shapes, dtypes, storage formats) and provenance-
  tagged scalar/array attributes across all 10 Ascend operator ecosystems.

[Invariants]
  * Pure stdlib + relative ``.contracts`` imports; zero I/O, zero device context.
  * Every container field is an immutable ``tuple`` inside ``@dataclass(frozen=True, slots=True)``.
  * ``AbiAttrArg`` forbids ``provenance="unobserved"`` with non-``None`` value,
    forbids non-``unobserved`` provenance with ``None`` value, forbids ``NaN``/``Inf``
    floats, forbids ``bool`` for ``"int"``, and requires non-empty ``source_ref``
    when ``provenance="derived_from_callsite_source"``.
  * ``AbiInvocationSpec`` enforces fail-closed ``status="complete"`` invariants:
    non-empty ``abi_id``, empty ``missing_required_inputs``, and exact parity
    between ``missing_required_attrs`` and unobserved required attrs.

[Timeouts & Locks]
  Pure in-memory validation and formatting; no waits, timers, or locks.

[Side-Effect Policy]
  Pure data structures; no filesystem or global state mutation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, TypeAlias, TypeVar, cast

from .cann_op_taxonomy import CannOpFamily, classify_cann_op
from .digest import canonical_sha256
from .vocabulary import _norm_dtype

_CanonicalValue = TypeVar("_CanonicalValue")

AbiEcosystem = Literal[
    "cann_aclnn",
    "torch_npu",
    "vllm_ascend_csrc",
    "triton",
    "tilelang",
    "pto",
    "catlass",
    "fla_npu",
    "hccl",
    "ascendc",
    "unknown",
]

ABI_ECOSYSTEMS: tuple[AbiEcosystem, ...] = (
    "cann_aclnn",
    "torch_npu",
    "vllm_ascend_csrc",
    "triton",
    "tilelang",
    "pto",
    "catlass",
    "fla_npu",
    "hccl",
    "ascendc",
)


class L1BackendKind(StrEnum):
    CANN_ACLNN = "cann_aclnn"
    CUSTOM_CSRC = ABI_ECOSYSTEMS[2]
    TRITON_ASCEND = "triton_ascend"
    TILELANG_PTO = "tilelang_pto"
    COMM_FABRIC_OFFLOAD = "comm_fabric_offload"


L1_BACKEND_KINDS: frozenset[L1BackendKind] = frozenset(L1BackendKind)

AbiSourceOrigin = Literal[
    "modeled_sim",
    "captured_csv",
    "captured_db",
    "captured_json",
]

AbiValueProvenance = Literal[
    "observed",
    "modeled",
    "derived_from_shapes",
    "derived_from_context",
    "derived_from_callsite_source",
    "unobserved",
]

AbiProvenance = AbiValueProvenance

AbiTensorState = Literal[
    "tensor",
    "scalar",
    "null",
    "absent",
    "missing",
    "invalid",
    "tensor_list",
]

AbiDerivationStatus = Literal[
    "complete",
    "partial_missing_attrs",
    "partial_missing_shapes",
    "unknown_abi",
]

AbiAttrKind = Literal[
    "int",
    "float",
    "bool",
    "str",
    "int_array",
    "float_array",
    "str_array",
]

AbiScalarValue = (
    int
    | float
    | bool
    | str
    | tuple[int, ...]
    | tuple[float, ...]
    | tuple[str, ...]
    | None
)

_CompactValue: TypeAlias = (
    None | bool | int | float | str | Sequence["_CompactValue"] | Mapping[str, "_CompactValue"]
)
_AdditionalValue = TypeVar("_AdditionalValue")

_VALID_DIRECTIONS = frozenset({"input", "output"})
_VALID_TENSOR_STATES = frozenset(
    {"tensor", "scalar", "null", "absent", "missing", "invalid", "tensor_list"}
)
_VALID_PROVENANCES = frozenset(
    {
        "observed",
        "modeled",
        "derived_from_shapes",
        "derived_from_context",
        "derived_from_callsite_source",
        "unobserved",
    }
)
_VALID_STATUSES = frozenset(
    {"complete", "partial_missing_attrs", "partial_missing_shapes", "unknown_abi"}
)
_VALID_SOURCE_ORIGINS = frozenset(
    {"modeled_sim", "captured_csv", "captured_db", "captured_json"}
)
_VALID_ECOSYSTEMS = frozenset((*ABI_ECOSYSTEMS, "unknown"))


def _validate_nonneg_shape(dims: tuple[int, ...] | None, label: str) -> None:
    if dims is None:
        return
    if not isinstance(dims, tuple):
        raise ValueError(f"{label} must be a tuple of ints, got {type(dims).__name__}")
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"{label} contains invalid dimension {dim!r}")


def validate_attr_value(name: str, value_kind: AbiAttrKind, value: AbiScalarValue) -> None:
    """Validate an attribute value against its declared ``AbiAttrKind``."""
    if value is None:
        return
    if value_kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"attr {name!r} expects int, got {value!r}")
    elif value_kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"attr {name!r} expects finite float, got {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"attr {name!r} rejects non-finite float {value!r}")
    elif value_kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"attr {name!r} expects bool, got {value!r}")
    elif value_kind == "str":
        if not isinstance(value, str):
            raise ValueError(f"attr {name!r} expects str, got {value!r}")
    elif value_kind == "int_array":
        if not isinstance(value, tuple) or any(
            isinstance(item, bool) or not isinstance(item, int) for item in value
        ):
            raise ValueError(f"attr {name!r} expects tuple[int, ...], got {value!r}")
    elif value_kind == "float_array":
        if not isinstance(value, tuple) or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            for item in value
        ):
            raise ValueError(f"attr {name!r} expects tuple[finite float, ...], got {value!r}")
    elif value_kind == "str_array":
        if not isinstance(value, tuple) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"attr {name!r} expects tuple[str, ...], got {value!r}")
    else:
        raise ValueError(f"unknown value_kind {value_kind!r} for attr {name!r}")


def normalize_abi_dtype(raw_dtype: str | None) -> str | None:
    """Normalize a captured/modeled dtype token using canonical contracts vocabulary."""
    if raw_dtype is None:
        return None
    norm = cast(Callable[[str], str | None], _norm_dtype)(raw_dtype)
    if norm is None:
        return None
    if isinstance(norm, str) and norm.upper() in {"NULL", "NONE", "UNDEFINED", "DT_UNDEFINED", "N/A", "NA", ""}:
        return None
    return norm


@dataclass(frozen=True, slots=True)
class AbiTensorArg:
    """Single bound ABI tensor or tensor_list argument with physical and logical shape."""

    abi_index: int
    name: str
    direction: Literal["input", "output"]
    role: str
    state: AbiTensorState
    c_name: str = ""
    optional: bool = False
    shape: tuple[int, ...] | None = None
    physical_shape: tuple[int, ...] | None = None
    dtype: str | None = None
    storage_format: str | None = None
    provenance: AbiValueProvenance = "unobserved"
    raw_dtype: str = ""
    raw_format: str = ""
    list_items: tuple[AbiTensorArg, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.abi_index, bool) or not isinstance(self.abi_index, int) or self.abi_index < 0:
            raise ValueError(f"abi_index must be >= 0, got {self.abi_index!r}")
        if not self.name:
            raise ValueError("AbiTensorArg.name must be non-empty")
        if self.direction not in _VALID_DIRECTIONS:
            raise ValueError(f"invalid direction {self.direction!r}")
        if self.state not in _VALID_TENSOR_STATES:
            raise ValueError(f"invalid tensor state {self.state!r}")
        if self.provenance not in _VALID_PROVENANCES:
            raise ValueError(f"invalid provenance {self.provenance!r}")
        if not isinstance(self.list_items, tuple):
            raise ValueError("list_items must be a tuple[AbiTensorArg, ...]")

        _validate_nonneg_shape(self.shape, f"{self.name}.shape")
        _validate_nonneg_shape(self.physical_shape, f"{self.name}.physical_shape")

        if self.state == "tensor":
            if self.shape is None or len(self.shape) < 1:
                raise ValueError(f"tensor arg {self.name!r} requires non-empty shape, got {self.shape!r}")
        elif self.state == "scalar":
            if self.shape != ():
                raise ValueError(f"scalar arg {self.name!r} requires shape == (), got {self.shape!r}")
        elif self.state == "tensor_list":
            if self.shape == ():
                raise ValueError(f"tensor_list arg {self.name!r} forbids scalar shape ()")
        elif self.shape is not None:
            raise ValueError(f"non-concrete tensor state {self.state!r} on {self.name!r} must have shape=None")

    def render_arg(self) -> str:
        """Render human- and agent-readable ``name: dtype[shape|phys=...]@format`` string."""
        if self.state == "tensor_list":
            if self.list_items:
                rendered_items = ", ".join(item.render_arg() for item in self.list_items)
                return f"{self.name}: [{rendered_items}]"
            return f"{self.name}: []"
        if self.state in {"null", "absent", "missing", "invalid"}:
            return f"{self.name}: <{self.state}>"
        dt = self.dtype or self.raw_dtype or "?"
        fmt = self.storage_format or self.raw_format or "ND"
        if self.state == "scalar":
            return f"{self.name}: {dt}[]@{fmt}"
        assert self.shape is not None
        logical_s = ",".join(str(d) for d in self.shape)
        if self.physical_shape is not None and self.physical_shape != self.shape:
            phys_s = ",".join(str(d) for d in self.physical_shape)
            shape_part = f"[{logical_s}|phys={phys_s}]"
        else:
            shape_part = f"[{logical_s}]"
        return f"{self.name}: {dt}{shape_part}@{fmt}"

    def canonical_key(self) -> tuple[object, ...]:
        """Return timing-free canonical tuple for SHA-256 signature hashing."""
        return (
            self.name,
            self.direction,
            self.state,
            self.shape,
            self.physical_shape,
            self.dtype,
            self.storage_format,
            tuple(item.canonical_key() for item in self.list_items),
        )

    def to_compact_dict(self) -> dict[str, _CompactValue]:
        payload: dict[str, _CompactValue] = {
            "abi_index": self.abi_index,
            "name": self.name,
            "direction": self.direction,
            "role": self.role,
            "state": self.state,
            "provenance": self.provenance,
        }
        if self.c_name and self.c_name != self.name:
            payload["c_name"] = self.c_name
        if self.optional:
            payload["optional"] = True
        if self.shape is not None:
            payload["shape"] = list(self.shape)
        if self.physical_shape is not None and self.physical_shape != self.shape:
            payload["physical_shape"] = list(self.physical_shape)
        if self.dtype is not None:
            payload["dtype"] = self.dtype
        if self.storage_format is not None:
            payload["storage_format"] = self.storage_format
        if self.raw_dtype and self.raw_dtype != (self.dtype or ""):
            payload["raw_dtype"] = self.raw_dtype
        if self.raw_format and self.raw_format != (self.storage_format or ""):
            payload["raw_format"] = self.raw_format
        if self.list_items:
            payload["list_items"] = [item.to_compact_dict() for item in self.list_items]
        return payload

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "abi_index": encode(self.abi_index),
            "c_name": encode(self.c_name),
            "direction": encode(self.direction),
            "dtype": encode(self.dtype),
            "list_items": encode(self.list_items),
            "name": encode(self.name),
            "optional": encode(self.optional),
            "physical_shape": encode(self.physical_shape),
            "provenance": encode(self.provenance),
            "raw_dtype": encode(self.raw_dtype),
            "raw_format": encode(self.raw_format),
            "role": encode(self.role),
            "shape": encode(self.shape),
            "state": encode(self.state),
            "storage_format": encode(self.storage_format),
        }


@dataclass(frozen=True, slots=True)
class AbiAttrArg:
    """Single scalar or array ABI attribute with explicit provenance and source citation."""

    name: str
    value: AbiScalarValue
    value_kind: AbiAttrKind
    required: bool
    provenance: AbiValueProvenance
    derivation_rule: str = ""
    source_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AbiAttrArg.name must be non-empty")
        if self.provenance not in _VALID_PROVENANCES:
            raise ValueError(f"invalid provenance {self.provenance!r}")
        if self.provenance == "unobserved" and self.value is not None:
            raise ValueError(
                f"unobserved attr {self.name!r} must have value=None, got {self.value!r}"
            )
        if self.provenance != "unobserved" and self.value is None:
            raise ValueError(
                f"non-unobserved attr {self.name!r} ({self.provenance}) cannot have value=None"
            )
        if self.provenance == "derived_from_callsite_source" and not (
            self.source_ref and self.source_ref.strip()
        ):
            raise ValueError(
                f"attr {self.name!r} with provenance='derived_from_callsite_source' requires non-empty source_ref"
            )
        validate_attr_value(self.name, self.value_kind, self.value)

    def render_attr(self) -> str:
        prov_tag = {
            "observed": "observed",
            "modeled": "modeled",
            "derived_from_shapes": "shapes",
            "derived_from_context": "context",
            "derived_from_callsite_source": "callsite_src",
            "unobserved": "unobserved",
        }[self.provenance]
        if self.provenance == "unobserved":
            return f"{self.name}=?[unobserved]"
        if isinstance(self.value, tuple):
            val_s = "[" + ",".join(str(v) for v in self.value) + "]"
        else:
            val_s = str(self.value)
        return f"{self.name}={val_s}[{prov_tag}]"

    def to_compact_dict(self) -> dict[str, _CompactValue]:
        payload: dict[str, _CompactValue] = {
            "name": self.name,
            "value": list(self.value) if isinstance(self.value, tuple) else self.value,
            "value_kind": self.value_kind,
            "required": self.required,
            "provenance": self.provenance,
        }
        if self.derivation_rule:
            payload["derivation_rule"] = self.derivation_rule
        if self.source_ref:
            payload["source_ref"] = self.source_ref
        return payload

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "derivation_rule": encode(self.derivation_rule),
            "name": encode(self.name),
            "provenance": encode(self.provenance),
            "required": encode(self.required),
            "source_ref": encode(self.source_ref),
            "value": encode(self.value),
            "value_kind": encode(self.value_kind),
        }


def _attr_name(attr: AbiAttrArg) -> str:
    return attr.name


@dataclass(frozen=True, slots=True)
class AbiInvocationSpec:
    """Canonical unified ABI invocation IR shared across sim and profiler."""

    abi_id: str
    symbol: str
    ecosystem: AbiEcosystem
    family: str
    source_origin: AbiSourceOrigin
    status: AbiDerivationStatus
    inputs: tuple[AbiTensorArg, ...]
    outputs: tuple[AbiTensorArg, ...]
    attrs: tuple[AbiAttrArg, ...]
    missing_required_inputs: tuple[str, ...] = ()
    missing_required_attrs: tuple[str, ...] = ()
    extra_unmatched_inputs: tuple[AbiTensorArg, ...] = ()
    extra_unmatched_outputs: tuple[AbiTensorArg, ...] = ()
    notes: tuple[str, ...] = ()
    schema_version: Literal["mindie.abi_invocation/1"] = "mindie.abi_invocation/1"

    @property
    def cann_op_family(self) -> CannOpFamily | None:
        """Canonical family, independent of whether an exact ABI was bound."""
        return classify_cann_op(self.symbol, self.family).family

    def __post_init__(self) -> None:
        if self.schema_version != "mindie.abi_invocation/1":
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        if self.ecosystem not in _VALID_ECOSYSTEMS:
            raise ValueError(f"invalid ecosystem {self.ecosystem!r}")
        if self.source_origin not in _VALID_SOURCE_ORIGINS:
            raise ValueError(f"invalid source_origin {self.source_origin!r}")
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"invalid status {self.status!r}")
        for seq_name, sequence in (
            ("inputs", self.inputs),
            ("outputs", self.outputs),
            ("attrs", self.attrs),
            ("missing_required_inputs", self.missing_required_inputs),
            ("missing_required_attrs", self.missing_required_attrs),
            ("extra_unmatched_inputs", self.extra_unmatched_inputs),
            ("extra_unmatched_outputs", self.extra_unmatched_outputs),
            ("notes", self.notes),
        ):
            if not isinstance(sequence, tuple):
                raise ValueError(f"{seq_name} must be a tuple")

        in_names = [arg.name for arg in self.inputs]
        if len(in_names) != len(set(in_names)):
            raise ValueError("duplicate input arg names are forbidden on AbiInvocationSpec")
        out_names = [arg.name for arg in self.outputs]
        if len(out_names) != len(set(out_names)):
            raise ValueError("duplicate output arg names are forbidden on AbiInvocationSpec")
        attr_names = [attr.name for attr in self.attrs]
        if len(attr_names) != len(set(attr_names)):
            raise ValueError("duplicate attr names are forbidden on AbiInvocationSpec")

        expected_missing_inputs = tuple(
            arg.name
            for arg in (*self.inputs, *self.outputs)
            if not arg.optional
            and (
                arg.state in {"null", "absent", "missing", "invalid"}
                or (
                    arg.state == "tensor_list"
                    and (
                        not arg.list_items
                        or any(
                            item.state in {"null", "absent", "missing", "invalid"}
                            for item in arg.list_items
                        )
                    )
                )
            )
        )
        if self.missing_required_inputs != expected_missing_inputs:
            raise ValueError(
                f"missing_required_inputs mismatch: got {self.missing_required_inputs!r}, "
                f"expected {expected_missing_inputs!r}"
            )

        expected_missing_attrs = tuple(
            sorted(a.name for a in self.attrs if a.required and a.provenance == "unobserved")
        )
        if self.missing_required_attrs != expected_missing_attrs:
            raise ValueError(
                f"missing_required_attrs mismatch: got {self.missing_required_attrs!r}, "
                f"expected {expected_missing_attrs!r}"
            )

        if self.status != "unknown_abi" and not self.abi_id:
            raise ValueError(f"status={self.status!r} requires non-empty abi_id")

        if self.status == "complete":
            if self.missing_required_inputs:
                raise ValueError(
                    f"status='complete' forbids missing_required_inputs={self.missing_required_inputs!r}"
                )
            if self.missing_required_attrs:
                raise ValueError(
                    f"status='complete' forbids missing_required_attrs={self.missing_required_attrs!r}"
                )

    def attr_map(self) -> dict[str, AbiAttrArg]:
        return {attr.name: attr for attr in self.attrs}

    def input_map(self) -> dict[str, AbiTensorArg]:
        return {arg.name: arg for arg in self.inputs}

    def output_map(self) -> dict[str, AbiTensorArg]:
        return {arg.name: arg for arg in self.outputs}

    @staticmethod
    def _canonical_attr_value(value_kind: AbiAttrKind, value: AbiScalarValue) -> object:
        if value_kind == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
            fval = float(value)
            return 0.0 if fval == 0.0 else fval
        if value_kind == "float_array" and isinstance(value, tuple):
            return [0.0 if float(v) == 0.0 else float(v) for v in value]
        if isinstance(value, tuple):
            return list(value)
        return value

    def signature_digest(self) -> str:
        """Compute strictly timing-free canonical SHA-256 over resolved ABI shape/dtype/format/attrs."""
        payload = {
            "schema_version": self.schema_version,
            "abi_id": self.abi_id or self.symbol,
            "ecosystem": self.ecosystem,
            "inputs": [arg.canonical_key() for arg in self.inputs],
            "outputs": [arg.canonical_key() for arg in self.outputs],
            "extra_unmatched_inputs": [arg.canonical_key() for arg in self.extra_unmatched_inputs],
            "extra_unmatched_outputs": [arg.canonical_key() for arg in self.extra_unmatched_outputs],
            "attrs": [
                (
                    attr.name,
                    attr.value_kind,
                    self._canonical_attr_value(attr.value_kind, attr.value),
                )
                for attr in sorted(self.attrs, key=_attr_name)
                if attr.provenance != "unobserved"
            ],
        }
        return canonical_sha256(payload)

    def render_call_signature(self, compact: bool = True, include_nulls: bool = False) -> str:
        """Render unified human- and agent-readable call signature."""
        head = f"{self.abi_id or self.symbol}[{self.ecosystem}]"
        visible_inputs = [
            arg
            for arg in self.inputs
            if include_nulls or arg.state not in {"null", "absent"}
        ]
        visible_outputs = [
            arg
            for arg in self.outputs
            if include_nulls or arg.state not in {"null", "absent"}
        ]
        if self.extra_unmatched_inputs:
            visible_inputs.extend(self.extra_unmatched_inputs)
        if self.extra_unmatched_outputs:
            visible_outputs.extend(self.extra_unmatched_outputs)

        if compact and len(visible_inputs) <= 2:
            in_str = ", ".join(arg.render_arg() for arg in visible_inputs)
            sig_line = f"{head}({in_str})"
        elif visible_inputs:
            joined = ",\n  ".join(arg.render_arg() for arg in visible_inputs)
            sig_line = f"{head}(\n  {joined}\n)"
        else:
            sig_line = f"{head}()"

        out_str = ", ".join(arg.render_arg() for arg in visible_outputs)
        sig_line = f"{sig_line} -> ({out_str})"

        visible_attrs = [
            attr
            for attr in self.attrs
            if not compact or attr.required or attr.provenance != "unobserved"
        ]
        attr_str = ", ".join(attr.render_attr() for attr in visible_attrs)
        status_parts = [f"status={self.status}"]
        if self.missing_required_inputs:
            status_parts.append("missing_inputs=[" + ",".join(self.missing_required_inputs) + "]")
        if self.missing_required_attrs:
            status_parts.append("missing=[" + ",".join(self.missing_required_attrs) + "]")
        lines = [sig_line, f"attrs{{{attr_str}}}", " ".join(status_parts)]
        if not compact and self.notes:
            lines.append("notes=[" + "; ".join(self.notes) + "]")
        return "\n".join(lines)

    def to_compact_dict(self) -> dict[str, _CompactValue | _AdditionalValue]:
        # Callers can widen the value type of this freshly allocated dictionary.
        payload: dict[str, _CompactValue | _AdditionalValue] = {
            "schema_version": self.schema_version,
            "abi_id": self.abi_id,
            "symbol": self.symbol,
            "ecosystem": self.ecosystem,
            "family": self.family,
            "source_origin": self.source_origin,
            "status": self.status,
            "signature_digest": self.signature_digest(),
            "call_signature": self.render_call_signature(),
            "inputs": [arg.to_compact_dict() for arg in self.inputs],
            "outputs": [arg.to_compact_dict() for arg in self.outputs],
            "attrs": [attr.to_compact_dict() for attr in self.attrs],
        }
        if self.missing_required_inputs:
            payload["missing_required_inputs"] = list(self.missing_required_inputs)
        if self.missing_required_attrs:
            payload["missing_required_attrs"] = list(self.missing_required_attrs)
        if self.extra_unmatched_inputs:
            payload["extra_unmatched_inputs"] = [
                arg.to_compact_dict() for arg in self.extra_unmatched_inputs
            ]
        if self.extra_unmatched_outputs:
            payload["extra_unmatched_outputs"] = [
                arg.to_compact_dict() for arg in self.extra_unmatched_outputs
            ]
        if self.notes:
            payload["notes"] = list(self.notes)
        return payload

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "abi_id": encode(self.abi_id),
            "attrs": encode(self.attrs),
            "ecosystem": encode(self.ecosystem),
            "extra_unmatched_inputs": encode(self.extra_unmatched_inputs),
            "extra_unmatched_outputs": encode(self.extra_unmatched_outputs),
            "family": encode(self.family),
            "inputs": encode(self.inputs),
            "missing_required_attrs": encode(self.missing_required_attrs),
            "missing_required_inputs": encode(self.missing_required_inputs),
            "notes": encode(self.notes),
            "outputs": encode(self.outputs),
            "schema_version": encode(self.schema_version),
            "source_origin": encode(self.source_origin),
            "status": encode(self.status),
            "symbol": encode(self.symbol),
        }


__all__ = [
    "ABI_ECOSYSTEMS",
    "AbiAttrArg",
    "AbiAttrKind",
    "AbiDerivationStatus",
    "AbiEcosystem",
    "AbiInvocationSpec",
    "AbiProvenance",
    "AbiScalarValue",
    "AbiSourceOrigin",
    "AbiTensorArg",
    "AbiTensorState",
    "AbiValueProvenance",
    "L1_BACKEND_KINDS",
    "L1BackendKind",
    "normalize_abi_dtype",
    "validate_attr_value",
]
