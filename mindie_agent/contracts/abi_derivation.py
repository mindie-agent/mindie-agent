# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic 2-stage captured ABI slot binding and zero-fabrication attr derivation.

[Role]
  Shared pure-stdlib derivation engine consumed by both ``profiler`` and
  ``sim/reconciliation`` to lift raw trace columns (``kernel_details.csv``,
  ``analysis.db``, occurrence JSON) into canonical ``AbiInvocationSpec`` records.

[Invariants]
  * Pure stdlib + relative ``.contracts`` imports; zero I/O, zero silent fallbacks.
  * Stage 1 parses semicolon/pipe-delimited slots losslessly, preserving empty
    middle slots, distinguishing ``tensor`` / ``scalar`` / ``null`` / ``absent`` /
    ``missing`` / ``invalid`` / ``tensor_list``, and rejecting execution-core
    stand-ins (``AI_CORE``, ``MIX_AIC``, etc.).
  * Stage 2 strictly respects provenance precedence:
    ``observed`` > ``derived_from_shapes`` > ``derived_from_context`` >
    ``derived_from_callsite_source`` > ``unobserved``.
  * Anti-fabrication guards never guess square MatMul ``transpose_b`` (``K == N``),
    ambiguous ``FRACTAL_NZ`` axes, 4D FIA ``BSND`` vs ``BNSD`` when ``D1 == D2``,
    ``group_list_type`` / ``split_item``, ``sparse_mode``, or ``AllReduce`` ``world_size``.

[Timeouts & Locks]
  Pure in-memory derivation; no waits, timers, or locks.

[Side-Effect Policy]
  No filesystem I/O, device access, or global state mutation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeGuard, cast

from .abi_invocation import (
    AbiAttrArg,
    AbiAttrKind,
    AbiInvocationSpec,
    AbiScalarValue,
    AbiSourceOrigin,
    AbiTensorArg,
    AbiTensorState,
    AbiValueProvenance,
    normalize_abi_dtype,
    validate_attr_value,
)
from .abi_signatures import (
    DEFAULT_ABI_REGISTRY,
    AbiAttrTemplate,
    AbiSignatureRegistry,
    AbiSignatureTemplate,
    AbiSlotTemplate,
)
from .signatures import (
    CAUSAL_CONV_KERNEL_WIDTHS,
    MOE_INIT_SCALE_GROUP,
    MX_SCALE_BLOCK_ELEMENTS,
)

_UNDEFINED_TOKENS: frozenset[str] = frozenset(
    {"", "NULL", "NONE", "UNDEFINED", "DT_UNDEFINED", "N/A", "NA"}
)

_PROV_RANK: dict[AbiValueProvenance, int] = {
    "observed": 5,
    "derived_from_shapes": 4,
    "derived_from_context": 3,
    "derived_from_callsite_source": 2,
    "modeled": 1,
    "unobserved": 0,
}

_ATTR_INPUT_ALIASES: dict[str, tuple[str, ...]] = {
    "num_heads": ("head_num", "num_query_heads"),
    "head_num": ("num_heads", "num_query_heads"),
    "num_key_value_heads": ("num_kv_heads",),
    "scale_value": ("scale", "softmax_scale"),
    "scale": ("scale_value", "softmax_scale"),
    "softmax_scale": ("scale_value", "scale"),
    "epsilon": ("eps", "rms_norm_eps"),
    "num_experts": ("expert_num", "num_routed_experts", "moe_expert_num"),
    "top_k": ("k", "num_experts_per_tok"),
    "world_size": ("ep_world_size", "tp_world_size"),
}

_DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "fp32": 4,
    "int32": 4,
    "uint32": 4,
    "fp64": 8,
    "int64": 8,
    "uint64": 8,
    "fp16": 2,
    "bf16": 2,
    "int16": 2,
    "uint16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "fp8_e8m0": 1,
    "hif8": 1,
}

_NZ_LAYOUTS = frozenset({
    "FRACTAL_NZ", "FRACTAL_NZ_C0_16", "FRACTAL_NZ_C0_32", "FRACTAL_NZ_C0_64",
})
KERNEL_DEFINING_ATTRS = frozenset({
    "m", "n", "k", "transpose_b", "comm_turn", "stream_mode", "reduce_op",
    "gather_index", "actual_seq_lengths_kv", "inner_precise", "quant_mode", "group_list_type",
})


@dataclass(frozen=True, slots=True)
class CaptureContext:
    """Immutable sibling capture metadata for deterministic context attr completion."""

    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None
    qk_nope_head_dim: int | None = None
    rms_norm_eps: float | None = None
    num_routed_experts: int | None = None
    num_experts_per_tok: int | None = None
    block_size: int | None = None
    tp_size: int | None = None
    dp_size: int | None = None
    ep_size: int | None = None
    world_size: int | None = None
    softmax_scale: float | None = None
    cann_version: str | None = None
    framework: str | None = None

    @classmethod
    def from_model_config(
        cls,
        model_config: Mapping[str, object] | None = None,
        *,
        world_size: int | None = None,
        tp_size: int | None = None,
        dp_size: int | None = None,
        ep_size: int | None = None,
        block_size: int | None = None,
        softmax_scale: float | None = None,
        cann_version: str | None = None,
        framework: str | None = None,
    ) -> CaptureContext:
        cfg = model_config or {}
        n_heads = _opt_pos_int(cfg.get("num_attention_heads"))
        n_kv = _opt_pos_int(cfg.get("num_key_value_heads"))
        h_dim = _opt_pos_int(cfg.get("head_dim"))
        if h_dim is None and n_heads is not None:
            hidden = _opt_pos_int(cfg.get("hidden_size"))
            if hidden is not None and hidden % n_heads == 0:
                h_dim = hidden // n_heads
        n_experts = _opt_pos_int(
            cfg.get("num_routed_experts")
            if cfg.get("num_routed_experts") is not None
            else (
                cfg.get("n_routed_experts")
                if cfg.get("n_routed_experts") is not None
                else cfg.get("num_experts")
            )
        )
        return cls(
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=h_dim,
            kv_lora_rank=_opt_pos_int(cfg.get("kv_lora_rank")),
            qk_rope_head_dim=_opt_pos_int(cfg.get("qk_rope_head_dim")),
            qk_nope_head_dim=_opt_pos_int(cfg.get("qk_nope_head_dim")),
            rms_norm_eps=_opt_pos_float(cfg.get("rms_norm_eps")),
            num_routed_experts=n_experts,
            num_experts_per_tok=_opt_pos_int(cfg.get("num_experts_per_tok")),
            block_size=block_size,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
            world_size=world_size,
            softmax_scale=softmax_scale,
            cann_version=cann_version,
            framework=framework,
        )


def _is_integer(value: object) -> TypeGuard[int]:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_extent(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _opt_pos_int(val: object) -> int | None:
    if not _is_integer(val) or val <= 0:
        return None
    return val


def _opt_pos_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _split_column(value: object) -> tuple[list[object] | None, bool]:
    """Split ``;``/``|`` capture columns without collapsing empty middle positions."""
    if value is None:
        return None, False
    if isinstance(value, str):
        text = value.strip()
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            text = text[1:-1].strip()
        if not text:
            return [], True
        if text.upper() in {"N/A", "NA"}:
            return None, False
        if ";" in text or "|" in text:
            parts: list[str] = re.split(r"[;|]", text)
            return [part.strip() for part in parts], False
        return [text], False
    if isinstance(value, Mapping):
        return [value], False
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(cast(Sequence[object], value)), False
    return [value], False


def _parse_int_dims(token: str) -> tuple[tuple[int, ...] | None, bool]:
    parts = [p.strip() for p in token.split(",")]
    if not parts or any(not p for p in parts):
        return None, False
    dims: list[int] = []
    for p in parts:
        if p.startswith("+"):
            p = p[1:]
        if not (p.isascii() and p.isdigit()):
            return None, False
        dims.append(int(p))
    return tuple(dims), True


def _parse_slot(
    index: int,
    direction: Literal["input", "output"],
    shape_tok: object,
    dtype_tok: object,
    fmt_tok: object,
    notes: list[str],
) -> AbiTensorArg:
    phys_shape: tuple[int, ...] | None = None
    if isinstance(shape_tok, Mapping):
        descriptor = cast(Mapping[str, object], shape_tok)
        raw_shape_val = descriptor.get("shape")
        if descriptor.get("physical_shape") is not None:
            raw_phys = descriptor["physical_shape"]
            if isinstance(raw_phys, (list, tuple)) and all(
                _is_extent(d) for d in cast(Sequence[object], raw_phys)
            ):
                phys_shape = tuple(cast(Sequence[int], raw_phys))
        if dtype_tok is None and "dtype" in descriptor:
            dtype_tok = descriptor.get("dtype")
        if fmt_tok is None:
            fmt_tok = descriptor.get("layout", descriptor.get("format"))
        shape_tok = raw_shape_val

    raw_dtype = "" if dtype_tok is None else str(dtype_tok).strip().strip('"')
    raw_format = "" if fmt_tok is None else str(fmt_tok).strip().strip('"')
    norm_dtype = normalize_abi_dtype(raw_dtype)
    fmt_upper = raw_format.upper()
    norm_format = None if fmt_upper in _UNDEFINED_TOKENS else fmt_upper

    state: AbiTensorState
    shape: tuple[int, ...] | None = None

    if shape_tok is None:
        state = "null" if norm_dtype is None and norm_format is None else "missing"
    elif isinstance(shape_tok, str):
        s_clean = shape_tok.strip().strip('"')
        if s_clean.startswith("[") and s_clean.endswith("]"):
            s_clean = s_clean[1:-1].strip()
        if s_clean == "":
            if norm_dtype is not None and fmt_upper != "NULL":
                state = "scalar"
                shape = ()
            else:
                state = "null"
        elif s_clean.upper() in _UNDEFINED_TOKENS:
            state = "null"
        else:
            parsed_dims, ok = _parse_int_dims(s_clean)
            if ok and parsed_dims is not None:
                state = "tensor"
                shape = parsed_dims
            else:
                state = "invalid"
                notes.append(f"{direction}[{index}]_invalid_shape:{s_clean}")
    elif isinstance(shape_tok, (list, tuple)):
        dims = cast(Sequence[object], shape_tok)
        if len(dims) == 0:
            state = "scalar"
            shape = ()
        elif any(not _is_integer(d) or d < 0 for d in dims):
            state = "invalid"
            notes.append(f"{direction}[{index}]_invalid_shape_sequence")
        else:
            state = "tensor"
            shape = tuple(cast(Sequence[int], dims))
    else:
        state = "invalid"
        notes.append(f"{direction}[{index}]_unrecognized_shape_token")

    if state == "tensor" and norm_dtype is None and raw_dtype:
        notes.append(f"{direction}[{index}]_unnormalized_dtype:{raw_dtype}")

    return canonicalize_matrix_storage(AbiTensorArg(
        abi_index=index,
        name=f"{direction}_{index}",
        direction=direction,
        role="activation",
        state=state,
        shape=shape,
        physical_shape=phys_shape,
        dtype=norm_dtype,
        storage_format=norm_format,
        provenance="observed",
        raw_dtype=raw_dtype,
        raw_format=raw_format,
    ))


def _parse_direction_slots(
    direction: Literal["input", "output"],
    shapes: object,
    dtypes: object,
    formats: object,
    notes: list[str],
) -> tuple[AbiTensorArg, ...]:
    s_list, s_empty = _split_column(shapes)
    d_list, d_empty = _split_column(dtypes)
    f_list, f_empty = _split_column(formats)

    if s_list is None and d_list is None and f_list is None:
        return ()

    lengths = [
        len(lst)
        for lst, is_empty in ((s_list, s_empty), (d_list, d_empty), (f_list, f_empty))
        if lst is not None and not is_empty
    ]
    if not lengths:
        return ()
    max_len = max(lengths)
    if len(set(lengths)) > 1:
        notes.append(f"{direction}_descriptor_column_count_mismatch")

    def _pad(lst: list[object] | None) -> list[object]:
        if lst is None:
            return [None] * max_len
        if len(lst) < max_len:
            return [*lst, *([None] * (max_len - len(lst)))]
        return lst

    s_pad = _pad(s_list)
    d_pad = _pad(d_list)
    f_pad = _pad(f_list)
    return tuple(
        _parse_slot(idx, direction, s_tok, d_tok, f_tok, notes)
        for idx, (s_tok, d_tok, f_tok) in enumerate(zip(s_pad, d_pad, f_pad, strict=True))
    )


def _rebind_arg(
    raw_arg: AbiTensorArg,
    *,
    abi_index: int,
    slot: AbiSlotTemplate,
) -> AbiTensorArg:
    return AbiTensorArg(
        abi_index=abi_index,
        name=slot.name,
        direction=slot.direction,
        role=slot.role,
        state=raw_arg.state,
        c_name=slot.c_name,
        optional=slot.optional,
        shape=raw_arg.shape,
        physical_shape=raw_arg.physical_shape,
        dtype=raw_arg.dtype,
        storage_format=raw_arg.storage_format,
        provenance=raw_arg.provenance,
        raw_dtype=raw_arg.raw_dtype,
        raw_format=raw_arg.raw_format,
        list_items=raw_arg.list_items,
    )


_FIA_MASK_DTYPES = frozenset({"bool", "int8", "uint8", "fp16", "bf16"})
_SCALE_DTYPES = frozenset({"fp16", "bf16", "fp32", "int64", "uint64", "fp8_e8m0", "uint8"})
_FIA_OPTIONAL_SIGNATURES = {
    "pse_shift": (frozenset({"fp16", "bf16", "fp32"}), {2, 3, 4}),
    "atten_mask": (_FIA_MASK_DTYPES, {2, 3, 4}),
    "attention_mask": (_FIA_MASK_DTYPES, {2, 3, 4}),
    "block_table": (frozenset({"int32"}), {2}),
    "query_padding_size": (frozenset({"int64"}), {1}),
    "kv_padding_size": (frozenset({"int64"}), {1}),
    "key_shared_prefix": (frozenset({"fp16", "bf16", "int8"}), {3, 4}),
    "value_shared_prefix": (frozenset({"fp16", "bf16", "int8"}), {3, 4}),
    "query_rope": (frozenset({"fp16", "bf16"}), {3, 4}),
    "key_rope": (frozenset({"fp16", "bf16"}), {3, 4}),
}


def bind_sparse_optional_slots(
    raw_args: Sequence[AbiTensorArg],
    slots: Sequence[AbiSlotTemplate],
    *,
    symbol: str = "",
    list_lengths: Mapping[str, int] | None = None,
    names: Sequence[str] = (),
    matrix_axes: tuple[int | None, int | None] = (None, None),
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Return capture ordinals per ABI slot and retain all unassigned ordinals."""
    op = re.sub(r"[^a-z0-9]", "", symbol.lower()).removeprefix("aclnn")
    fia = op == "fusedinferattentionscorev3"
    quant = op in {
        "quantbatchmatmulv3", "quantbatchmatmulv5", "quantmatmulv5",
        "allgathermatmulv2", "matmulreducescatterv2", "matmulallreduce",
    }
    grouped = op in {"groupedmatmulv4", "groupedmatmulv5"}
    experts = None
    if grouped and len(raw_args) >= 2:
        weight = raw_args[1].shape
        if weight is not None and len(weight) == 3:
            experts = weight[0]
    m, n = matrix_axes
    scale_axes = {"x1_scale": m, "pertoken_scale": m, "x2_scale": n, "scale": n}

    def matches(slot: AbiSlotTemplate, arg: AbiTensorArg, *, sparse: bool) -> bool:
        if arg.state in {"null", "absent"}:
            return slot.optional or not sparse
        rank = len(arg.shape) if arg.shape is not None else -1
        if grouped and slot.name == "group_list":
            return arg.dtype == "int64" and rank == 1 and (
                experts is None or arg.shape == (experts,)
            )
        if quant and slot.name in scale_axes:
            axis = scale_axes[slot.name]
            shape = arg.shape
            if shape is None or arg.dtype not in _SCALE_DTYPES or axis is None:
                return False
            if rank <= 1:
                return shape == (axis,)
            return (
                rank == 2 and (shape[-1] == axis if slot.name in {"x2_scale", "scale"}
                               else shape[0] == axis)
                or rank == 3 and shape[0] == axis and shape[-1] == 2
            )
        if sparse and fia and slot.optional:
            signature = _FIA_OPTIONAL_SIGNATURES.get(slot.name)
            if signature is None and slot.role == "scale":
                signature = (_SCALE_DTYPES, {0, 1, 2, 3, 4})
            return signature is not None and arg.dtype in signature[0] and rank in signature[1]
        return True

    lengths = list_lengths or {}
    spans = tuple(lengths.get(slot.name, 1) if slot.is_list else 1 for slot in slots)
    if names:
        by_name: dict[str, list[int]] = {}
        for index, name in enumerate(names[:len(raw_args)]):
            by_name.setdefault(name, []).append(index)
        groups = tuple(
            tuple(index for index in by_name.get(slot.name, ())
                  if matches(slot, raw_args[index], sparse=False))[
                      :None if slot.is_list else 1]
            for slot in slots
        )
    elif len(raw_args) < sum(spans) and (fia or quant or grouped) and any(
        slot.optional for slot in slots
    ):
        # Retain the assignments shared by all best ordered alignments.
        # Required operands outrank optional matches. Decisive slot signatures
        # outrank unconstrained candidates such as bias or an auxiliary tensor.
        priority = 2 * len(raw_args) + 1
        fixed_prefix = next(
            i for i, slot in enumerate(slots)
            if slot.optional or (quant and slot.name in scale_axes)
        )
        scores = [[0] * (len(raw_args) + 1) for _ in range(len(slots) + 1)]

        def choices(position: int, cursor: int) -> Iterator[tuple[int, int, int]]:
            slot, span = slots[position], spans[position]
            end = cursor + span
            next_row = scores[position + 1]
            if position < fixed_prefix:
                end = min(end, len(raw_args))
                yield position + 1, end, next_row[end]
                return
            yield position + 1, cursor, next_row[cursor]
            if cursor < len(raw_args):
                yield position, cursor + 1, scores[position][cursor + 1]
            if span and end <= len(raw_args) and all(
                matches(slot, arg, sparse=True) for arg in raw_args[cursor:end]
            ):
                typed = (grouped and slot.name == "group_list") or (quant and slot.name in scale_axes)
                yield position + 1, end, next_row[end] + span + typed + (
                    0 if slot.optional else priority
                )

        for position in reversed(range(len(slots))):
            for cursor in reversed(range(len(raw_args) + 1)):
                scores[position][cursor] = max(value for _, _, value in choices(position, cursor))

        assignments: list[set[tuple[int, ...]]] = [set() for _ in slots]
        pending = [(0, 0)]
        seen = set(pending)
        while pending:
            position, cursor = pending.pop()
            if position == len(slots):
                continue
            best = scores[position][cursor]
            for next_position, end, value in choices(position, cursor):
                if value != best:
                    continue
                if next_position != position:
                    assignments[position].add(tuple(range(cursor, end)))
                state = (next_position, end)
                if state not in seen:
                    seen.add(state)
                    pending.append(state)
        groups = tuple(next(iter(options)) if len(options) == 1 else () for options in assignments)
    else:
        cursor = 0
        positional = []
        for slot, span in zip(slots, spans, strict=True):
            end = min(cursor + span, len(raw_args))
            indices = tuple(range(cursor, end))
            positional.append(
                indices if all(matches(slot, raw_args[index], sparse=False) for index in indices)
                else ()
            )
            cursor = end
        groups = tuple(positional)
    used = {index for group in groups for index in group}
    return groups, tuple(index for index in range(len(raw_args)) if index not in used)


def _bind_direction_slots(
    raw_args: tuple[AbiTensorArg, ...],
    slots: tuple[AbiSlotTemplate, ...],
    direction: Literal["input", "output"],
    list_lengths: Mapping[str, int] | Sequence[int] | None,
    *,
    symbol: str,
    names: Sequence[str] = (),
    matrix_axes: tuple[int | None, int | None] = (None, None),
) -> tuple[tuple[AbiTensorArg, ...], tuple[str, ...], tuple[AbiTensorArg, ...]]:
    lengths: Mapping[str, int]
    if isinstance(list_lengths, Mapping):
        lengths = list_lengths
    else:
        positional_lengths = list_lengths or ()
        if len(positional_lengths) > len(slots):
            raise ValueError("tensor list lengths exceed ABI slot count")
        lengths = {
            slots[index].name: length for index, length in enumerate(positional_lengths)
            if slots[index].is_list
        }
    if any(length < 0 for length in lengths.values()):
        raise ValueError("tensor list lengths must be non-negative")
    list_slots = {slot.name for slot in slots if slot.is_list}
    unknown = lengths.keys() - list_slots
    if unknown:
        raise ValueError(f"unknown tensor list slots: {', '.join(sorted(unknown))}")
    groups, extra = bind_sparse_optional_slots(
        raw_args, slots, symbol=symbol, list_lengths=lengths, names=names, matrix_axes=matrix_axes,
    )
    bound: list[AbiTensorArg] = []
    missing: list[str] = []
    unmatched = list(extra)
    for index, (slot, group) in enumerate(zip(slots, groups, strict=True)):
        members = tuple(raw_args[i] for i in group)
        if slot.name in lengths and len(members) != lengths[slot.name]:
            unmatched.extend(group)
            raw = AbiTensorArg(index, slot.name, direction, slot.role, "missing")
        elif not members:
            raw = AbiTensorArg(index, slot.name, direction, slot.role, "absent")
        elif slot.is_list:
            if all(item.state == "null" for item in members):
                raw = members[0]
            else:
                raw = AbiTensorArg(
                    index, slot.name, direction, slot.role, "tensor_list", provenance="observed",
                    list_items=tuple(
                        replace(_rebind_arg(item, abi_index=i, slot=slot), name=f"{slot.name}[{i}]")
                        for i, item in enumerate(members)
                    ),
                )
        else:
            raw = members[0]
        arg = _rebind_arg(raw, abi_index=index, slot=slot)
        bound.append(arg)
        if not slot.optional and (
            arg.state in {"null", "absent", "missing", "invalid"}
            or any(item.state in {"null", "absent", "missing", "invalid"} for item in arg.list_items)
        ):
            missing.append(slot.name)
    return tuple(bound), tuple(missing), tuple(
        replace(raw_args[i], name=f"extra_{direction}_{i}") for i in sorted(unmatched)
    )


def canonicalize_matrix_storage(arg: AbiTensorArg) -> AbiTensorArg:
    """Expose logical matrix axes and retain the observed NZ tile geometry."""
    if arg.storage_format not in _NZ_LAYOUTS:
        return arg
    physical = arg.physical_shape if arg.physical_shape is not None else arg.shape
    if physical is None or len(physical) != 4 or physical[-1] not in {16, 32, 64}:
        return arg
    n1, m1, m0, n0 = physical
    logical = (m1 * m0, n1 * n0) if arg.shape == physical else arg.shape
    return replace(
        arg, shape=logical, physical_shape=physical,
        storage_format=f"FRACTAL_NZ(C0={n0}, phys={list(physical)})",
    )


def matrix_binding_axes(
    inputs: Sequence[AbiTensorArg], outputs: Sequence[AbiTensorArg],
) -> tuple[int | None, int | None]:
    x_shape = inputs[0].shape if inputs else None
    y_shape = outputs[0].shape if outputs else None
    return math.prod(x_shape[:-1]) if x_shape and len(x_shape) >= 2 else None, (
        y_shape[-1] if y_shape and len(y_shape) >= 2 else None
    )


class _AttrResolver:
    """Precedence-enforcing attribute accumulator for Stage 2 derivation."""

    def __init__(self, declared: tuple[AbiAttrTemplate, ...], notes: list[str]) -> None:
        self.declared = declared
        self.declared_map: dict[str, AbiAttrTemplate] = {item.name: item for item in declared}
        self.notes = notes
        self._resolved: dict[
            str, tuple[AbiScalarValue, AbiValueProvenance, str, str | None, AbiAttrKind]
        ] = {}

    def put(
        self,
        name: str,
        value: object,
        provenance: AbiValueProvenance,
        rule: str = "",
        source_ref: str | None = None,
        value_kind: AbiAttrKind | None = None,
    ) -> None:
        if value is None or provenance == "unobserved":
            return
        tmpl = self.declared_map.get(name)
        kind: AbiAttrKind = (
            tmpl.value_kind
            if tmpl is not None
            else (value_kind if value_kind is not None else _infer_kind(value))
        )
        if isinstance(value, list):
            value = tuple(cast(list[object], value))
        if kind == "float" and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        # Validation handles raw capture values, including values outside the ABI union.
        scalar = cast(AbiScalarValue, value)
        try:
            validate_attr_value(name, kind, scalar)
        except ValueError as exc:
            self.notes.append(f"rejected_attr_{name}:{exc}")
            return
        existing = self._resolved.get(name)
        if existing is not None and _PROV_RANK[existing[1]] > _PROV_RANK[provenance]:
            return
        self._resolved[name] = (scalar, provenance, rule, source_ref, kind)

    def has(self, name: str) -> bool:
        return name in self._resolved

    def get_entry(self, name: str) -> tuple[AbiScalarValue, AbiValueProvenance] | None:
        entry = self._resolved.get(name)
        if entry is None:
            return None
        return entry[0], entry[1]

    def build_attrs(self) -> tuple[AbiAttrArg, ...]:
        result: list[AbiAttrArg] = []
        seen: set[str] = set()
        for tmpl in self.declared:
            seen.add(tmpl.name)
            entry = self._resolved.get(tmpl.name)
            if entry is None:
                result.append(
                    AbiAttrArg(
                        name=tmpl.name,
                        value=None,
                        value_kind=tmpl.value_kind,
                        required=tmpl.required,
                        provenance="unobserved",
                    )
                )
            else:
                val, prov, rule, src_ref, _ = entry
                result.append(
                    AbiAttrArg(
                        name=tmpl.name,
                        value=val,
                        value_kind=tmpl.value_kind,
                        required=tmpl.required,
                        provenance=prov,
                        derivation_rule=rule,
                        source_ref=src_ref,
                    )
                )
        for name, (val, prov, rule, src_ref, kind) in sorted(self._resolved.items()):
            if name in seen:
                continue
            result.append(
                AbiAttrArg(
                    name=name,
                    value=val,
                    value_kind=kind,
                    required=False,
                    provenance=prov,
                    derivation_rule=rule,
                    source_ref=src_ref,
                )
            )
        return tuple(result)


def _infer_kind(value: object) -> AbiAttrKind:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (tuple, list)):
        items = cast(Sequence[object], value)
        if all(_is_integer(v) for v in items):
            return "int_array"
        if all(not isinstance(v, bool) and isinstance(v, (int, float)) for v in items):
            return "float_array"
        return "str_array"
    return "str"


def _first_concrete(arg: AbiTensorArg | None) -> AbiTensorArg | None:
    if arg is None:
        return None
    if arg.state == "tensor" and arg.shape is not None:
        return arg
    if arg.state == "tensor_list" and arg.list_items:
        for item in arg.list_items:
            if item.state == "tensor" and item.shape is not None:
                return item
    return None


def _derive_transpose_b(
    x2: AbiTensorArg,
    k: int,
    n: int,
    notes: list[str],
) -> tuple[bool | None, str]:
    """Derive MatMul ``transpose_b`` strictly without square or NZ fabrication."""
    if k == n:
        notes.append("square_weight_transpose_ambiguous")
        return None, ""
    shape = x2.shape
    phys = x2.physical_shape
    fmt = x2.storage_format or ""
    if shape is not None and len(shape) == 2 and (
        fmt not in _NZ_LAYOUTS and not fmt.startswith("FRACTAL_NZ(")
        or phys is not None and len(phys) == 2
    ):
        if shape == (k, n):
            return False, "nd_weight_shape_k_n"
        if shape == (n, k):
            return True, "nd_weight_shape_n_k"
    if shape is not None and len(shape) == 3:
        tail: tuple[int, ...] = shape[1:]
        if tail == (k, n):
            return False, "batched_weight_shape_e_k_n"
        if tail == (n, k):
            return True, "batched_weight_shape_e_n_k"
    if fmt in _NZ_LAYOUTS or (phys is not None and len(phys) == 4):
        nz = phys if phys is not None and len(phys) == 4 else shape
        if nz is not None and len(nz) == 4:
            d0, d1, d2, d3 = nz
            match_kn = d0 * d3 == n and d1 * d2 == k
            match_nk = d0 * d3 == k and d1 * d2 == n
            if d2 == d3:
                if match_kn and not match_nk:
                    return False, "fractal_nz_axes_k_n"
                if match_nk and not match_kn:
                    return True, "fractal_nz_axes_n_k"
            else:
                if match_kn and not match_nk and not (d0 * d2 == n and d1 * d3 == k):
                    return False, "fractal_nz_axes_k_n"
                if match_nk and not match_kn and not (d0 * d2 == k and d1 * d3 == n):
                    return True, "fractal_nz_axes_n_k"
        notes.append("fractal_nz_transpose_ambiguous")
        return None, ""
    return None, ""


def _derive_matrix_and_quant_attrs(
    tmpl: AbiSignatureTemplate,
    inputs: dict[str, AbiTensorArg],
    outputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    notes: list[str],
) -> None:
    x1 = _first_concrete(inputs.get("x1") or inputs.get("x") or inputs.get("input"))
    x2 = _first_concrete(inputs.get("x2") or inputs.get("weight"))
    out = _first_concrete(outputs.get("out") or outputs.get("y") or outputs.get("output"))

    if x1 is not None and x1.shape is not None and len(x1.shape) >= 2:
        m_val = math.prod(x1.shape[:-1])
        k_val = x1.shape[-1]
        res.put("m", m_val, "derived_from_shapes", "x1_leading_prod")
        res.put("k", k_val, "derived_from_shapes", "x1_last_dim")
        if x1.dtype:
            res.put("dtype_a", x1.dtype, "derived_from_shapes", "x1_dtype")
    else:
        k_val = None
        m_val = None

    if out is not None and out.shape is not None and len(out.shape) >= 2:
        n_val = out.shape[-1]
        res.put("n", n_val, "derived_from_shapes", "out_last_dim")
        if out.dtype:
            res.put("output_dtype", out.dtype, "derived_from_shapes", "out_dtype")
        if m_val is None:
            m_val = math.prod(out.shape[:-1])
            res.put("m", m_val, "derived_from_shapes", "out_leading_prod")
    else:
        n_val = None

    if x2 is not None:
        if x2.dtype:
            res.put("dtype_b", x2.dtype, "derived_from_shapes", "x2_dtype")
        if k_val is not None and n_val is not None:
            tb, tb_rule = _derive_transpose_b(x2, k_val, n_val, notes)
            if tb is not None:
                res.put("transpose_b", tb, "derived_from_shapes", tb_rule)

    if "Quant" in tmpl.abi_id or "quant" in tmpl.abi_id.lower() or "mx" in tmpl.abi_id.lower():
        bias_arg = inputs.get("bias")
        if bias_arg is not None:
            res.put(
                "has_bias",
                bias_arg.state in {"tensor", "tensor_list"},
                "derived_from_shapes",
                "bias_slot_presence",
            )
        offset_arg = inputs.get("offset")
        if offset_arg is not None:
            res.put(
                "has_offset",
                offset_arg.state in {"tensor", "tensor_list"},
                "derived_from_shapes",
                "offset_slot_presence",
            )
        scale_arg = _first_concrete(inputs.get("scale") or inputs.get("scale_b") or inputs.get("x2_scale"))
        pt_scale = _first_concrete(inputs.get("pertoken_scale") or inputs.get("x1_scale"))
        if scale_arg is not None and scale_arg.shape is not None:
            sc_shape = scale_arg.shape
            if pt_scale is not None and pt_scale.shape is not None and n_val is not None and sc_shape == (n_val,):
                res.put("quant_mode", "pertoken_perchannel", "derived_from_shapes", "pertoken_plus_channel_scale")
            elif sc_shape == (1,):
                res.put("quant_mode", "pertensor", "derived_from_shapes", "scalar_1_scale")
            elif scale_arg.dtype in {"fp8_e8m0", "uint8"} and k_val is not None:
                if m_val is not None and sc_shape in {
                    (m_val, k_val // 32),
                    (m_val, (k_val + MX_SCALE_BLOCK_ELEMENTS - 1) // MX_SCALE_BLOCK_ELEMENTS, 2),
                }:
                    res.put("quant_mode", "mx_microscale", "derived_from_shapes", "e8m0_mx_scale_shape")
                    res.put("group_size", 32, "derived_from_shapes", "mx_group_32")
                else:
                    notes.append("scale_group_size_ambiguous")
            elif len(sc_shape) == 2 and k_val is not None and n_val is not None:
                groups: int | None = None
                if sc_shape[1] == n_val and sc_shape[0] > 0 and k_val % sc_shape[0] == 0:
                    groups = k_val // sc_shape[0]
                elif sc_shape[0] == n_val and sc_shape[1] > 0 and k_val % sc_shape[1] == 0:
                    groups = k_val // sc_shape[1]
                if groups is not None and groups > 1:
                    res.put("quant_mode", "pergroup", "derived_from_shapes", "2d_group_scale_shape")
                    res.put("group_size", groups, "derived_from_shapes", "k_div_scale_groups")
                else:
                    notes.append("scale_group_size_ambiguous")
            elif n_val is not None and sc_shape == (n_val,):
                res.put("quant_mode", "perchannel", "derived_from_shapes", "channel_scale_shape")
            else:
                notes.append("scale_group_size_ambiguous")


def _derive_grouped_moe_attrs(
    inputs: dict[str, AbiTensorArg],
    outputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
    notes: list[str],
) -> None:
    x = _first_concrete(inputs.get("x"))
    w = _first_concrete(inputs.get("weight"))
    gl = _first_concrete(inputs.get("group_list"))
    y = _first_concrete(outputs.get("out") or outputs.get("y") or outputs.get("output"))

    k_val: int | None = None
    n_val: int | None = None
    if x is not None and x.shape is not None and len(x.shape) >= 2:
        res.put("tokens", math.prod(x.shape[:-1]), "derived_from_shapes", "x_leading_tokens")
        k_val = x.shape[-1]
        res.put("k", k_val, "derived_from_shapes", "x_last_dim")

    if gl is not None and gl.shape is not None and len(gl.shape) == 1:
        res.put("num_experts", gl.shape[0], "derived_from_shapes", "group_list_len")
    elif w is not None and w.shape is not None and len(w.shape) == 3:
        res.put("num_experts", w.shape[0], "derived_from_shapes", "weight_expert_dim")
    elif ctx is not None and ctx.num_routed_experts is not None:
        res.put("num_experts", ctx.num_routed_experts, "derived_from_context", "model_config_num_experts")

    if w is not None and w.shape is not None and len(w.shape) == 3 and k_val is not None:
        _, d1, d2 = w.shape
        if d1 == k_val and d2 != k_val:
            n_val = d2
        elif d2 == k_val and d1 != k_val:
            n_val = d1
        elif d1 == k_val and d2 == k_val:
            n_val = d2
        if n_val is not None:
            res.put("n", n_val, "derived_from_shapes", "weight_n_dim")
            tb, tb_rule = _derive_transpose_b(w, k_val, n_val, notes)
            if tb is not None:
                res.put("transpose_b", tb, "derived_from_shapes", tb_rule)
    if y is not None and y.shape is not None and len(y.shape) >= 2:
        y_last = y.shape[-1]
        if n_val is not None and 2 * y_last == n_val:
            res.put("epilogue_activation", "swiglu", "derived_from_shapes", "swiglu_halved_output")
        elif n_val is None:
            res.put("n", y_last, "derived_from_shapes", "y_last_dim")
            if w is not None and w.shape is not None and k_val is not None:
                tb, tb_rule = _derive_transpose_b(w, k_val, y_last, notes)
                if tb is not None:
                    res.put("transpose_b", tb, "derived_from_shapes", tb_rule)


def _derive_moe_routing_attrs(
    inputs: dict[str, AbiTensorArg],
    outputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
) -> None:
    x = _first_concrete(inputs.get("x") or inputs.get("expanded_x") or inputs.get("tokens"))
    idx = _first_concrete(inputs.get("expert_idx") or inputs.get("indices"))
    counts = _first_concrete(
        outputs.get("expert_tokens_count_or_cumsum")
        or outputs.get("expert_tokens_count_or_cumsum_out")
    )
    scale = _first_concrete(inputs.get("scale") or inputs.get("scales"))

    if x is not None and x.shape is not None and len(x.shape) >= 2:
        res.put("tokens", math.prod(x.shape[:-1]), "derived_from_shapes", "x_leading_tokens")
        h_dim = x.shape[-1]
        res.put("hidden_dim", h_dim, "derived_from_shapes", "x_last_dim")
        if scale is not None and scale.shape and scale.shape[-1] > 0 and h_dim % scale.shape[-1] == 0:
            gs = h_dim // scale.shape[-1]
            if gs == MOE_INIT_SCALE_GROUP or gs > 1:
                res.put("scale_group_size", gs, "derived_from_shapes", "hidden_div_scale_dim")
    if idx is not None and idx.shape is not None and len(idx.shape) >= 2:
        res.put("top_k", idx.shape[-1], "derived_from_shapes", "expert_idx_topk")
    elif ctx is not None and ctx.num_experts_per_tok is not None:
        res.put("top_k", ctx.num_experts_per_tok, "derived_from_context", "model_config_topk")

    if counts is not None and counts.shape is not None and len(counts.shape) == 1:
        res.put("num_experts", counts.shape[0], "derived_from_shapes", "counts_len")
    elif ctx is not None and ctx.num_routed_experts is not None:
        res.put("num_experts", ctx.num_routed_experts, "derived_from_context", "model_config_num_experts")


def _infer_kv_heads_from_layout(
    shape: tuple[int, ...], layout: AbiScalarValue, head_dim: AbiScalarValue,
) -> int | None:
    if len(shape) == 4:
        if layout in {"BNSD", "PA_BNSD"}:
            return shape[1]
        if layout in {"BSND", "PA_BSND"}:
            return shape[2]
    if len(shape) == 3:
        if layout == "TND":
            return shape[1]
        if layout == "BSH" and isinstance(head_dim, int) and head_dim > 0 and shape[2] % head_dim == 0:
            return shape[2] // head_dim
    return None


def _derive_attention_attrs(
    inputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
    notes: list[str],
) -> None:
    q = _first_concrete(inputs.get("query"))
    k = _first_concrete(inputs.get("key") or inputs.get("key_cache"))
    bt = _first_concrete(inputs.get("block_table"))
    idx = _first_concrete(inputs.get("sparse_indices") or inputs.get("topk_indices"))

    if q is not None and q.shape is not None:
        shape = q.shape
        layout_entry = res.get_entry("input_layout")
        layout = layout_entry[0] if layout_entry is not None else q.storage_format
        provenance: AbiValueProvenance = "derived_from_shapes" if layout_entry is None else layout_entry[1]
        if layout in {"TND", "BSH", "BSND", "BNSD"} and layout_entry is None:
            res.put("input_layout", layout, "observed", "query_storage_format")
        elif layout_entry is None and len(shape) == 3:
            layout = "TND"
            res.put("input_layout", layout, "derived_from_shapes", "3d_query_tnd")
        elif layout_entry is None and len(shape) == 4:
            heads = ctx.num_attention_heads if ctx is not None else None
            if heads is not None and (shape[1] == heads) != (shape[2] == heads):
                layout = "BNSD" if shape[1] == heads else "BSND"
                provenance = "derived_from_context"
                res.put("input_layout", layout, provenance, "model_config_query_heads")
            else:
                notes.append("4d_qkv_layout_ambiguous_bsnd_vs_bnsd")
        head_dim: int | None
        if layout in {"TND", "BSH"} and len(shape) == 3:
            if layout == "TND":
                tokens, heads, head_dim = shape
            else:
                batch, length, hidden = shape
                res.put("batch_size", batch, "derived_from_shapes", "bsh_batch")
                tokens = batch * length
                heads_entry = res.get_entry("num_heads")
                heads = cast(int | None, heads_entry[0]) if heads_entry is not None else (
                    ctx.num_attention_heads if ctx is not None else None
                )
                head_dim = hidden // heads if heads and hidden % heads == 0 else None
                if heads_entry is None:
                    res.put("num_heads", heads, "derived_from_context", "model_config_query_heads")
            if layout == "TND":
                res.put("num_heads", heads, provenance, "tnd_heads")
            res.put("tokens", tokens, "derived_from_shapes", "query_tokens")
            res.put("head_dim", head_dim, provenance, "query_head_dim")
        elif len(shape) == 4:
            batch, d1, d2, head_dim = shape
            res.put("batch_size", batch, "derived_from_shapes", "4d_query_batch")
            res.put("head_dim", head_dim, "derived_from_shapes", "4d_query_head_dim")
            if layout in {"BSND", "BNSD"}:
                heads, length = (d1, d2) if layout == "BNSD" else (d2, d1)
                res.put("num_heads", heads, provenance, "query_head_axis")
                res.put("tokens", batch * length, provenance, "query_tokens")

    if k is not None and k.shape is not None:
        layout_entry = res.get_entry("input_layout")
        key_layout = res.get_entry("layout_key")
        head_dim_entry = res.get_entry("head_dim")
        key_head_dim = head_dim_entry[0] if head_dim_entry is not None else None
        layout = key_layout[0] if key_layout is not None else k.storage_format
        if layout not in {"TND", "BSH", "BSND", "BNSD", "PA_BSND", "PA_BNSD"}:
            if len(k.shape) == 4 and (bt is not None or k.name.startswith("key_cache")):
                layout = "PA_BSND"
            elif layout_entry is not None:
                layout = layout_entry[0]
        if layout in {"PA_BSND", "PA_BNSD"} and len(k.shape) == 4:
            block_axis = 1 if layout == "PA_BSND" else 2
            res.put("block_size", k.shape[block_axis], "derived_from_shapes", "paged_key_block_axis")
        kv_heads = _infer_kv_heads_from_layout(k.shape, layout, key_head_dim)
        if kv_heads is not None:
            kv_prov: AbiValueProvenance = "derived_from_context" if (
                layout_entry is not None and layout_entry[1] == "derived_from_context"
                or layout == "BSH" and head_dim_entry is not None
                and head_dim_entry[1] == "derived_from_context"
            ) else "derived_from_shapes"
            res.put("num_kv_heads", kv_heads, kv_prov, "key_layout_head_axis")

    if bt is not None and bt.shape is not None and len(bt.shape) >= 2:
        res.put("batch_size", bt.shape[0], "derived_from_shapes", "block_table_batch")

    if idx is not None and idx.shape is not None and len(idx.shape) >= 1:
        res.put("top_k", idx.shape[-1], "derived_from_shapes", "sparse_indices_last_dim")

    if ctx is not None:
        if ctx.num_key_value_heads is not None:
            res.put("num_kv_heads", ctx.num_key_value_heads, "derived_from_context", "model_config_kv_heads")
        if ctx.block_size is not None:
            res.put("block_size", ctx.block_size, "derived_from_context", "capture_context_block_size")
        if ctx.softmax_scale is not None:
            res.put("scale_value", ctx.softmax_scale, "derived_from_context", "capture_context_softmax_scale")


def _derive_mla_and_indexer_attrs(
    tmpl: AbiSignatureTemplate,
    inputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
) -> None:
    if tmpl.family == "mla_prolog":
        tx = _first_concrete(inputs.get("token_x") or inputs.get("query"))
        wdq = _first_concrete(inputs.get("weight_dq"))
        wdkv = _first_concrete(inputs.get("weight_dkv_kr"))
        if tx is not None and tx.shape is not None and len(tx.shape) >= 2:
            res.put("tokens", math.prod(tx.shape[:-1]), "derived_from_shapes", "token_x_tokens")
            res.put("hidden_dim", tx.shape[-1], "derived_from_shapes", "token_x_hidden")
        if wdq is not None and wdq.shape is not None and len(wdq.shape) == 2:
            res.put("q_lora_rank", wdq.shape[-1], "derived_from_shapes", "weight_dq_out")
        if (
            wdkv is not None and wdkv.shape is not None and len(wdkv.shape) == 2
            and ctx is not None and ctx.qk_rope_head_dim is not None and wdkv.shape[-1] > ctx.qk_rope_head_dim
        ):
            res.put(
                "kv_lora_rank",
                wdkv.shape[-1] - ctx.qk_rope_head_dim,
                "derived_from_context",
                "weight_dkv_minus_rope",
            )
        if ctx is not None:
            if ctx.kv_lora_rank is not None:
                res.put("kv_lora_rank", ctx.kv_lora_rank, "derived_from_context", "model_config_kv_lora_rank")
            if ctx.qk_rope_head_dim is not None:
                res.put("qk_rope_head_dim", ctx.qk_rope_head_dim, "derived_from_context", "model_config_rope_dim")
            if ctx.rms_norm_eps is not None:
                res.put("rmsnorm_epsilon_cq", ctx.rms_norm_eps, "derived_from_context", "model_config_eps")
                res.put("rmsnorm_epsilon_ckv", ctx.rms_norm_eps, "derived_from_context", "model_config_eps")
        return

    q = _first_concrete(inputs.get("query"))
    kv = _first_concrete(inputs.get("kv_cache") or inputs.get("key") or inputs.get("original_kv_cache"))
    topk = _first_concrete(inputs.get("topk_indices") or inputs.get("sparse_indices"))
    if q is not None and q.shape is not None and len(q.shape) == 3:
        t_val, n_h, d_val = q.shape
        res.put("tokens", t_val, "derived_from_shapes", "query_tokens")
        if tmpl.family == "sparse_indexer":
            res.put("indexer_heads", n_h, "derived_from_shapes", "query_indexer_heads")
            res.put("indexer_head_dim", d_val, "derived_from_shapes", "query_indexer_head_dim")
        else:
            res.put("num_heads", n_h, "derived_from_shapes", "query_num_heads")
            res.put("head_dim", d_val, "derived_from_shapes", "query_head_dim")
    if kv is not None and kv.shape is not None and len(kv.shape) == 4:
        res.put("block_size", kv.shape[1], "derived_from_shapes", "kv_4d_block_size")
        if tmpl.family == "mla":
            res.put("kv_lora_rank", kv.shape[-1], "derived_from_shapes", "kv_4d_lora_rank")
    if topk is not None and topk.shape is not None and len(topk.shape) >= 1:
        res.put("top_k", topk.shape[-1], "derived_from_shapes", "topk_indices_last_dim")
    if ctx is not None:
        if ctx.kv_lora_rank is not None:
            res.put("kv_lora_rank", ctx.kv_lora_rank, "derived_from_context", "model_config_kv_lora_rank")
        if ctx.qk_rope_head_dim is not None:
            res.put("qk_rope_head_dim", ctx.qk_rope_head_dim, "derived_from_context", "model_config_rope_dim")


def _derive_linear_and_recurrent_attrs(
    tmpl: AbiSignatureTemplate,
    inputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    notes: list[str],
) -> None:
    if tmpl.abi_id == "CausalConv1d" or "CausalConv" in tmpl.abi_id:
        x = _first_concrete(inputs.get("x"))
        w = _first_concrete(inputs.get("weight"))
        bias = inputs.get("bias")
        qsl = _first_concrete(inputs.get("query_start_loc"))
        if bias is not None:
            res.put("has_bias", bias.state == "tensor", "derived_from_shapes", "bias_presence")
        if qsl is not None and qsl.shape is not None and len(qsl.shape) == 1:
            res.put("is_varlen", True, "derived_from_shapes", "query_start_loc_present")
            if qsl.shape[0] > 1:
                res.put("batch_size", qsl.shape[0] - 1, "derived_from_shapes", "cu_seqlens_len_minus_1")
        if x is not None and x.shape is not None:
            channels = x.shape[-1]
            res.put("channels", channels, "derived_from_shapes", "x_channels")
            if len(x.shape) == 3 and qsl is None:
                res.put("batch_size", x.shape[0], "derived_from_shapes", "x_3d_batch")
                res.put("is_varlen", False, "derived_from_shapes", "x_3d_padded")
            if w is not None and w.shape is not None and len(w.shape) == 2:
                w0, w1 = w.shape
                width: int | None = None
                if w1 == channels and w0 in CAUSAL_CONV_KERNEL_WIDTHS:
                    width = w0
                elif w0 == channels and w1 in CAUSAL_CONV_KERNEL_WIDTHS:
                    width = w1
                elif w1 == channels:
                    width = w0
                    notes.append(f"unusual_causal_conv_width:{width}")
                if width is not None:
                    res.put("kernel_width", width, "derived_from_shapes", "conv_weight_width")
        return

    q = _first_concrete(inputs.get("q") or inputs.get("query"))
    v = _first_concrete(inputs.get("v") or inputs.get("value"))
    if q is not None and q.shape is not None and len(q.shape) >= 2:
        res.put("num_k_heads", q.shape[-2], "derived_from_shapes", "q_heads_dim")
        res.put("head_k_dim", q.shape[-1], "derived_from_shapes", "q_head_dim")
    if v is not None and v.shape is not None and len(v.shape) >= 2:
        res.put("num_v_heads", v.shape[-2], "derived_from_shapes", "v_heads_dim")
        res.put("head_v_dim", v.shape[-1], "derived_from_shapes", "v_head_dim")


def _derive_norm_quant_vector_rotary_attrs(
    tmpl: AbiSignatureTemplate,
    inputs: dict[str, AbiTensorArg],
    outputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
    notes: list[str],
) -> None:
    if tmpl.family == "rotary":
        q = _first_concrete(inputs.get("query_ref") or inputs.get("x"))
        if q is not None and q.shape is not None and len(q.shape) >= 1:
            res.put("head_dim", q.shape[-1], "derived_from_shapes", "rotary_last_dim")
        return

    if "SwiGlu" in tmpl.abi_id or tmpl.abi_id == "triton::swiglu":
        x = _first_concrete(inputs.get("x"))
        y = _first_concrete(outputs.get("y"))
        if x is not None and x.shape is not None and len(x.shape) >= 2:
            res.put("rows", math.prod(x.shape[:-1]), "derived_from_shapes", "swiglu_rows")
            res.put("dim", -1, "derived_from_shapes", "swiglu_last_axis")
            if y is not None and y.shape is not None and len(y.shape) >= 2:
                if x.shape[-1] == 2 * y.shape[-1]:
                    res.put("intermediate_dim", y.shape[-1], "derived_from_shapes", "swiglu_halved_dim")
                else:
                    notes.append("cross_axis_swiglu_shape_mismatch")
        return

    x = _first_concrete(inputs.get("x") or inputs.get("x1"))
    x2 = inputs.get("x2") or inputs.get("residual")
    if x is not None and x.shape is not None and len(x.shape) >= 2:
        res.put("rows", math.prod(x.shape[:-1]), "derived_from_shapes", "norm_leading_rows")
        res.put("hidden_dim", x.shape[-1], "derived_from_shapes", "norm_hidden_dim")
    if x2 is not None:
        res.put("has_residual", x2.state == "tensor", "derived_from_shapes", "residual_slot_presence")
    elif tmpl.family == "norm":
        res.put("has_residual", False, "derived_from_shapes", "no_residual_slot")
    if ctx is not None and ctx.rms_norm_eps is not None:
        res.put("epsilon", ctx.rms_norm_eps, "derived_from_context", "model_config_rms_norm_eps")


def _derive_collective_attrs(
    tmpl: AbiSignatureTemplate,
    inputs: dict[str, AbiTensorArg],
    outputs: dict[str, AbiTensorArg],
    res: _AttrResolver,
    ctx: CaptureContext | None,
    notes: list[str],
) -> None:
    if tmpl.family == "moe_transport":
        x = _first_concrete(inputs.get("x") or inputs.get("expand_x"))
        eids = _first_concrete(inputs.get("expert_ids"))
        res.put("comm_op", tmpl.abi_id, "derived_from_shapes", "abi_comm_op")
        if x is not None and x.shape is not None and len(x.shape) >= 2:
            res.put("tokens", math.prod(x.shape[:-1]), "derived_from_shapes", "mc2_x_tokens")
            res.put("hidden_dim", x.shape[-1], "derived_from_shapes", "mc2_x_hidden")
            if x.dtype in {"int8", "fp8_e4m3", "fp8_e5m2", "hif8"}:
                res.put("comm_quant_mode", x.dtype, "derived_from_shapes", "mc2_quant_dtype")
            elif x.dtype is not None:
                expanded = _first_concrete(outputs.get("expand_x_out"))
                scales = _first_concrete(outputs.get("dynamic_scales_out"))
                if x.dtype == "bf16" and expanded is not None and expanded.dtype == "int8" and scales is not None:
                    res.put("quant_mode", 2, "derived_from_shapes", "mc2_dispatch_dynamic_scales")
                    res.put("comm_quant_mode", "int8", "derived_from_shapes", "mc2_dispatch_output_dtype")
                elif expanded is not None and expanded.dtype == x.dtype:
                    res.put("comm_quant_mode", "none", "derived_from_shapes", "mc2_unquantized_dtype")
        if eids is not None and eids.shape is not None and len(eids.shape) >= 2:
            res.put("top_k", eids.shape[-1], "derived_from_shapes", "expert_ids_topk")
        if ctx is not None:
            ws = ctx.ep_size if ctx.ep_size is not None else ctx.world_size
            if ws is not None:
                res.put("world_size", ws, "derived_from_context", "capture_context_ep_world_size")
        return

    res.put("comm_op", tmpl.abi_id, "derived_from_shapes", "hccl_comm_op")
    if tmpl.abi_id in {"HcclSend", "HcclRecv"}:
        res.put("transport", "pp_p2p", "derived_from_shapes", "hccl_point_to_point")
    inp = _first_concrete(inputs.get("input") or inputs.get("tensor"))
    if tmpl.abi_id == "HcclRecv":
        inp = _first_concrete(outputs.get("output"))
    out = _first_concrete(outputs.get("output"))
    if inp is not None and inp.shape is not None:
        in_numel = math.prod(inp.shape)
        if inp.dtype:
            res.put("dtype", inp.dtype, "derived_from_shapes", "hccl_input_dtype")
            bpe = _DTYPE_ELEMENT_BYTES.get(inp.dtype)
            if bpe is not None:
                res.put("payload_bytes", in_numel * bpe, "derived_from_shapes", "numel_times_bpe")
        if out is not None and out.shape is not None:
            out_numel = math.prod(out.shape)
            if tmpl.abi_id == "HcclAllGather" and in_numel > 0 and out_numel % in_numel == 0:
                res.put("world_size", out_numel // in_numel, "derived_from_shapes", "allgather_out_div_in")
            elif tmpl.abi_id == "HcclReduceScatter" and out_numel > 0 and in_numel % out_numel == 0:
                res.put("world_size", in_numel // out_numel, "derived_from_shapes", "reducescatter_in_div_out")

    if not res.has("world_size"):
        if ctx is not None:
            ws = ctx.world_size if ctx.world_size is not None else ctx.tp_size
            if ws is not None:
                res.put("world_size", ws, "derived_from_context", "capture_context_world_size")
        if not res.has("world_size") and tmpl.abi_id == "HcclAllReduce":
            notes.append("allreduce_world_size_not_shape_observable")


def _ingest_explicit_attrs(
    explicit_attrs: Mapping[str, object] | None,
    tmpl: AbiSignatureTemplate | None,
    res: _AttrResolver,
) -> None:
    if not explicit_attrs:
        return
    declared_names = set(res.declared_map) if tmpl is not None else set()
    for raw_key, raw_val in explicit_attrs.items():
        if raw_val is None or raw_val == "?[unobserved]":
            continue
        target_key = raw_key
        if target_key not in declared_names:
            for cand in _ATTR_INPUT_ALIASES.get(raw_key, ()):
                if cand in declared_names:
                    target_key = cand
                    break
        if target_key != raw_key and explicit_attrs.get(target_key) is not None:
            continue
        res.put(target_key, raw_val, "observed", "explicit_captured_attr")


def derive_captured_abi_invocation(
    *,
    op_type: str | None = None,
    name: str | None = None,
    task_type: str | None = None,
    input_shapes: object = None,
    input_dtypes: object = None,
    input_formats: object = None,
    output_shapes: object = None,
    output_dtypes: object = None,
    output_formats: object = None,
    source_origin: AbiSourceOrigin = "captured_csv",
    explicit_attrs: Mapping[str, object] | None = None,
    context: CaptureContext | None = None,
    input_tensor_list_lengths: Mapping[str, int] | Sequence[int] | None = None,
    output_tensor_list_lengths: Mapping[str, int] | None = None,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    registry: AbiSignatureRegistry | None = None,
    framework: str | None = None,
) -> AbiInvocationSpec:
    """Run Stage 1 slot binding and Stage 2 algebraic/context/callsite derivation."""
    from .abi_registry import resolve_captured_signature

    notes: list[str] = []
    reg = DEFAULT_ABI_REGISTRY if registry is None else registry
    raw_inputs = _parse_direction_slots("input", input_shapes, input_dtypes, input_formats, notes)
    raw_outputs = _parse_direction_slots("output", output_shapes, output_dtypes, output_formats, notes)

    tmpl = resolve_captured_signature(reg, op_type=op_type, name=name, task_type=task_type)
    symbol_display = (name or op_type or task_type or "").strip()
    if symbol_display.lower() in {"aivkernel", "aiv_kernel"} and op_type:
        symbol_display = op_type.strip()

    if tmpl is None or tmpl.family == "super_kernel":
        unk_resolver = _AttrResolver((), notes)
        _ingest_explicit_attrs(explicit_attrs, None, unk_resolver)
        unk_missing = tuple(
            arg.name
            for arg in (*raw_inputs, *raw_outputs)
            if not arg.optional and arg.state in {"null", "absent", "missing", "invalid"}
        )
        return AbiInvocationSpec(
            abi_id=tmpl.abi_id if tmpl else "",
            symbol=symbol_display,
            ecosystem=tmpl.ecosystem if tmpl else "unknown",
            family=tmpl.family if tmpl else "unknown",
            source_origin=source_origin,
            status="unknown_abi",
            inputs=raw_inputs,
            outputs=raw_outputs,
            attrs=unk_resolver.build_attrs(),
            missing_required_inputs=unk_missing,
            notes=tuple(cast(dict[str, None], dict.fromkeys((*notes, tmpl.notes) if tmpl else notes))),
        )

    in_slots = tmpl.input_slots_for_arity(len(raw_inputs), len(raw_outputs))
    mc2_matrix = tmpl.family == "collectives" and any(slot.name == "weight" for slot in tmpl.inputs)
    mc2 = tmpl.family == "moe_transport" or mc2_matrix
    if mc2_matrix and any(
        arg.dtype in {"int8", "fp8_e4m3", "fp8_e5m2", "hif8"} for arg in raw_inputs[:2]
    ):
        in_slots = tuple(
            replace(slot, optional=False) if slot.name in {"x1_scale", "x2_scale"} else slot
            for slot in tmpl.inputs
        )
    out_slots = tmpl.output_slots_for_arity(len(raw_inputs), len(raw_outputs))
    bound_inputs, missing_in, extra_in = _bind_direction_slots(
        raw_inputs, in_slots, "input", input_tensor_list_lengths,
        symbol=tmpl.abi_id, names=input_names, matrix_axes=matrix_binding_axes(raw_inputs, raw_outputs),
    )
    bound_outputs, missing_out, extra_out = _bind_direction_slots(
        raw_outputs, out_slots, "output", output_tensor_list_lengths, symbol=tmpl.abi_id, names=output_names,
    )
    missing_req_inputs = tuple((*missing_in, *missing_out))

    in_map = {arg.name: arg for arg in bound_inputs}
    out_map = {arg.name: arg for arg in bound_outputs}

    declared = tmpl.attrs
    if any(attr.name == "num_kv_heads" for attr in declared):
        declared = tuple(attr for attr in declared if attr.name != "num_key_value_heads")
    resolver = _AttrResolver(declared, notes)
    _ingest_explicit_attrs(explicit_attrs, tmpl, resolver)

    if tmpl.ecosystem == "catlass" and "<" in symbol_display and symbol_display.endswith(">"):
        resolver.put("template_params", symbol_display.partition("<")[2][:-1],
                     "observed", "catlass_template_symbol")
    if mc2:
        resolver.put("abi_backend", "hccl_mc2", "derived_from_shapes", "registered_mc2_abi")
    if tmpl.family == "matrix" or mc2_matrix:
        _derive_matrix_and_quant_attrs(tmpl, in_map, out_map, resolver, notes)
    elif tmpl.family == "grouped_moe":
        _derive_grouped_moe_attrs(in_map, out_map, resolver, context, notes)
    elif tmpl.family == "moe_routing":
        _derive_moe_routing_attrs(in_map, out_map, resolver, context)
    elif tmpl.family in {"attention", "sharedkv"}:
        _derive_attention_attrs(in_map, resolver, context, notes)
    elif tmpl.family in {"mla", "mla_prolog", "sparse_indexer"}:
        _derive_mla_and_indexer_attrs(tmpl, in_map, resolver, context)
    elif tmpl.family in {"linear_attention", "recurrent"}:
        _derive_linear_and_recurrent_attrs(tmpl, in_map, resolver, notes)
    elif tmpl.family in {"norm", "quant", "vector", "rotary"}:
        _derive_norm_quant_vector_rotary_attrs(tmpl, in_map, out_map, resolver, context, notes)
    if tmpl.family in {"collectives", "moe_transport"}:
        _derive_collective_attrs(tmpl, in_map, out_map, resolver, context, notes)

    eff_framework = framework if framework is not None else (context.framework if context is not None else None)
    for fixed in tmpl.callsite_attrs_for(eff_framework):
        resolver.put(
            fixed.attr_name,
            fixed.value,
            "derived_from_callsite_source",
            f"callsite_fixed:{fixed.framework}",
            source_ref=fixed.source_ref,
            value_kind=fixed.value_kind,
        )

    attrs = resolver.build_attrs()
    missing_req_attrs = tuple(
        sorted(a.name for a in attrs if a.required and a.provenance == "unobserved")
    )

    descriptors_invalid = any(
        arg.state in {"missing", "invalid"}
        or any(item.state in {"missing", "invalid"} for item in arg.list_items)
        for arg in (*bound_inputs, *bound_outputs)
    )
    # Standalone AllReduce has a complete collective projection without a reduction kind.
    kernel_attrs = KERNEL_DEFINING_ATTRS - {"reduce_op"} if tmpl.abi_id == "HcclAllReduce" else KERNEL_DEFINING_ATTRS
    if missing_req_inputs or extra_in or extra_out or descriptors_invalid:
        status: Literal[
            "complete", "partial_missing_attrs", "partial_missing_shapes"
        ] = "partial_missing_shapes"
    elif missing_req_attrs or any(
        attr.name in kernel_attrs and attr.provenance == "unobserved" for attr in attrs
    ):
        status = "partial_missing_attrs"
    else:
        status = "complete"

    return AbiInvocationSpec(
        abi_id=tmpl.abi_id,
        symbol=symbol_display or tmpl.abi_id,
        ecosystem=tmpl.ecosystem,
        family=tmpl.family,
        source_origin=source_origin,
        status=status,
        inputs=bound_inputs,
        outputs=bound_outputs,
        attrs=attrs,
        missing_required_inputs=missing_req_inputs,
        missing_required_attrs=missing_req_attrs,
        extra_unmatched_inputs=extra_in,
        extra_unmatched_outputs=extra_out,
        notes=tuple(cast(dict[str, None], dict.fromkeys(notes))),
    )


__all__ = [
    "CaptureContext",
    "bind_sparse_optional_slots",
    "derive_captured_abi_invocation",
]
