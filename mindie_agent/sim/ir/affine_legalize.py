# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Producer authorization and consumer ABI checks for bit-addressed tensor views."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from math import prod
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.cann_op_taxonomy import (
    extract_cann_compound_api_stem,
    strip_cann_host_api_prefix,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CanonicalValueEncoder,
    DTypeCode,
    _require_dtype_code,
    _require_optional_dtype_code,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

_ELEMENT_WIDTHS = frozenset({1, 2, 4, 8, 16, 32, 64})
BITS_PER_BYTE = 8
GlueKind = Literal["Slice", "AsStrided", "Transpose", "ViewCopy", "TensorMove", "Cast"]
BitGeometry = tuple[int, tuple[int, ...], tuple[int, ...], int]


class GlueInitRole(StrEnum):
    """Canonical role of a tensor view-materialization glue or tensor-initialization kernel."""

    SLICE = "slice"
    VIEW_COPY = "view_copy"
    TENSOR_MOVE = "tensor_move"
    INPLACE_COPY = "inplace_copy"
    MEMSET = "memset"
    FILL = "fill"


@dataclass(frozen=True, slots=True)
class GlueInitClassification:
    """Typed classification result for a glue or tensor-initialization kernel label."""

    role: GlueInitRole
    canonical_name: str
    is_glue: bool
    is_init: bool


_GLUE_INIT_CORE_SUFFIXES: Final[tuple[str, ...]] = ("aicore", "aicpu", "kernel")

_GLUE_INIT_ROLE_SPECS: Final[tuple[tuple[GlueInitRole, str, bool, bool, frozenset[str]], ...]] = (
    (
        GlueInitRole.SLICE,
        "Slice",
        True,
        False,
        frozenset({"slice", "slicev2", "stridedslice", strip_cann_host_api_prefix(cann_symbols.Slice).casefold()}),
    ),
    (
        GlueInitRole.VIEW_COPY,
        "ViewCopy",
        True,
        False,
        frozenset({"viewcopy", strip_cann_host_api_prefix(cann_symbols.ViewCopy).casefold()}),
    ),
    (
        GlueInitRole.TENSOR_MOVE,
        "TensorMove",
        True,
        False,
        frozenset({"tensormove", "contiguoustensormove"}),
    ),
    (
        GlueInitRole.MEMSET,
        "MemSet",
        False,
        True,
        frozenset({"memset", "inplacezero", "zeroslike", strip_cann_host_api_prefix(cann_symbols.InplaceZero).casefold()}),
    ),
    (
        GlueInitRole.FILL,
        "Fill",
        False,
        True,
        frozenset({"fill", "fillv2", "inplacefillscalar", strip_cann_host_api_prefix(cann_symbols.InplaceFillScalar).casefold()}),
    ),
    (
        GlueInitRole.INPLACE_COPY,
        "InplaceCopy",
        True,
        False,
        frozenset({"inplacecopy", strip_cann_host_api_prefix(cann_symbols.InplaceCopy).casefold()}),
    ),
)

_AFFINE_GLUE_PARENT_APIS: Final[frozenset[str]] = frozenset({
    strip_cann_host_api_prefix(cann_symbols.Contiguous).casefold(),
    "contiguous",
    strip_cann_host_api_prefix(cann_symbols.InplaceCopy).casefold(),
    strip_cann_host_api_prefix(cann_symbols.Slice).casefold(),
    strip_cann_host_api_prefix(cann_symbols.ViewCopy).casefold(),
    strip_cann_host_api_prefix(cann_symbols.InplaceZero).casefold(),
    strip_cann_host_api_prefix(cann_symbols.InplaceFillScalar).casefold(),
    "fill",
    "memset",
    "tensormove",
})


def _glue_init_tokens(label: str) -> tuple[str, ...]:
    cleaned = label.strip()
    if not cleaned:
        return ()
    parts: list[str] = []
    start: int | None = None
    for i, ch in enumerate(cleaned):
        if ch.isalnum():
            if start is None:
                start = i
        elif start is not None:
            parts.append(cleaned[start:i])
            start = None
    if start is not None:
        parts.append(cleaned[start:])

    tokens: list[str] = []
    for raw in parts:
        stripped = strip_cann_host_api_prefix(raw).casefold()
        for candidate in (raw.casefold(), stripped):
            if not candidate or candidate.isdigit():
                continue
            if candidate not in tokens:
                tokens.append(candidate)
            for suffix in _GLUE_INIT_CORE_SUFFIXES:
                if candidate.endswith(suffix) and len(candidate) > len(suffix):
                    base = candidate[: -len(suffix)]
                    if base not in tokens:
                        tokens.append(base)
    return tuple(tokens)


def classify_glue_or_init_symbol(
    symbol: str, *, kernel_type: str = "",
) -> GlueInitClassification | None:
    """Classify a trace/plan kernel symbol as a glue or initialization kernel if applicable."""
    type_tokens = set(_glue_init_tokens(kernel_type))
    stem = extract_cann_compound_api_stem(symbol)
    suffix_label = symbol[len(stem) + 1 :] if stem is not None and len(symbol.strip()) > len(stem) + 1 else ""
    suffix_tokens = set(_glue_init_tokens(suffix_label))
    sym_tokens = set(_glue_init_tokens(symbol))

    for candidate_tokens in (type_tokens, suffix_tokens, sym_tokens):
        if not candidate_tokens:
            continue
        for role, canonical_name, is_glue, is_init, match_set in _GLUE_INIT_ROLE_SPECS:
            if candidate_tokens & match_set:
                return GlueInitClassification(
                    role=role,
                    canonical_name=canonical_name,
                    is_glue=is_glue,
                    is_init=is_init,
                )
    return None


def is_affine_glue_parent_api(symbol: str) -> bool:
    """Return True if ``symbol`` is an API-level parent call that expands to glue/init kernels."""
    cleaned = symbol.strip()
    if not cleaned:
        return False
    stem = extract_cann_compound_api_stem(cleaned)
    low = strip_cann_host_api_prefix(stem or cleaned).casefold()
    return low in _AFFINE_GLUE_PARENT_APIS


def requires_device_kernel_expansion(launch_path: str) -> bool:
    """Return True when a launch path must declare explicit device_kernel_expansion entries."""
    return launch_path in {cann_symbols.CANN_CALL_NAMESPACE, "torch_composite"}


def _validate_geometry(shape: tuple[int, ...], strides_bits: tuple[int, ...], elem_bits: int) -> None:
    if len(shape) != len(strides_bits) or any(size < 0 for size in shape) or elem_bits <= 0:
        raise ValueError("invalid_bit_affine_geometry")


@dataclass(frozen=True, slots=True)
class BitAffineLayout:
    alloc_id: str
    alloc_bits: int
    alloc_align_bits: int
    offset_bits: int
    shape: tuple[int, ...]
    strides_bits: tuple[int, ...]
    elem_bits: int
    dtype: DTypeCode

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "bit_affine_layout_dtype")
        _validate_geometry(self.shape, self.strides_bits, self.elem_bits)
        if self.elem_bits not in _ELEMENT_WIDTHS:
            raise ValueError("unsupported_bit_affine_element_width")
        if self.alloc_bits < 0 or self.alloc_align_bits <= 0:
            raise ValueError("invalid_bit_affine_allocation")

    def bit_offset(self, indices: tuple[int, ...]) -> int:
        return self.offset_bits + sum(
            index * stride for index, stride in zip(indices, self.strides_bits, strict=True)
        )

    @property
    def payload_bytes(self) -> int:
        return (prod(self.shape) * self.elem_bits + BITS_PER_BYTE - 1) // BITS_PER_BYTE

    @property
    def dense(self) -> bool:
        return is_dense_bits(self.shape, self.strides_bits, self.elem_bits)

    @property
    def geometry(self) -> BitGeometry:
        return self.offset_bits, self.shape, self.strides_bits, self.elem_bits

    def bounds(self) -> tuple[int, int]:
        deltas = tuple((size - 1) * stride for size, stride in zip(self.shape, self.strides_bits, strict=True))
        if 0 in self.shape:
            return self.offset_bits, self.offset_bits
        return (self.offset_bits + sum(min(0, delta) for delta in deltas),
                self.offset_bits + sum(max(0, delta) for delta in deltas) + self.elem_bits)

    def accessed_bytes(self, granule_bytes: int) -> int:
        """Count the union of physical granules touched by this view."""
        return sum(rows * row_bytes for _, _, rows, row_bytes in self.byte_runs(granule_bytes))

    def byte_runs(self, granule_bytes: int) -> tuple[tuple[int, int, int, int], ...]:
        """Return start, stride, row count, and row width for disjoint byte ranges."""
        if granule_bytes <= 0:
            raise ValueError("invalid_affine_access_granule")
        if 0 in self.shape:
            return ()
        granule = granule_bytes * BITS_PER_BYTE
        origin, width, pending = self._runs()
        if len(pending) == 1:
            stride, extent = pending[0]
            first, last = origin // granule, (origin + width - 1) // granule
            if stride % granule == 0:
                stride_granules = stride // granule
                row_granules = last - first + 1
                if stride_granules > row_granules:
                    return ((first * granule_bytes, stride_granules * granule_bytes, extent, row_granules * granule_bytes),)
                end = last + 1 + (extent - 1) * stride_granules
                return ((first * granule_bytes, 0, 1, (end - first) * granule_bytes),)
        spans = _bit_spans(origin, width, pending)
        sectors = _merge_spans((first // granule, (end - 1) // granule + 1) for first, end in spans)
        return tuple((first * granule_bytes, 0, 1, (end - first) * granule_bytes) for first, end in sectors)

    def _runs(self) -> tuple[int, int, list[tuple[int, int]]]:
        origin, _ = self.bounds()
        if 0 in self.shape:
            return origin, 0, []
        axes = sorted((abs(stride), size) for stride, size in zip(self.strides_bits, self.shape, strict=True)
                      if stride and size > 1)
        width = self.elem_bits
        for axis, (stride, extent) in enumerate(axes):
            if stride > width:
                return origin, width, axes[axis:]
            width += stride * (extent - 1)
        return origin, width, []

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"alloc_id": encode(self.alloc_id), "alloc_bits": encode(self.alloc_bits),
                "alloc_align_bits": encode(self.alloc_align_bits), "offset_bits": encode(self.offset_bits),
                "shape": encode(self.shape), "strides_bits": encode(self.strides_bits),
                "elem_bits": encode(self.elem_bits), "dtype": encode(self.dtype)}


def _merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for first, end in sorted(spans):
        if merged and first <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((first, end))
    return merged


def _bit_spans(origin: int, width: int, axes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans = [(origin, origin + width)] if width else []
    for stride, extent in axes:
        spans = _merge_spans((first + index * stride, end + index * stride)
                             for index in range(extent) for first, end in spans)
    return spans


def _covers_view(producer: BitAffineLayout, view: BitAffineLayout) -> bool:
    if producer == view or 0 in view.shape:
        return True
    origin, width, axes = producer._runs()
    if not axes:
        first, end = view.bounds()
        return origin <= first and end <= origin + width
    available = iter(_bit_spans(origin, width, axes))
    span = next(available, None)
    for first, end in _bit_spans(*view._runs()):
        while span is not None and span[1] <= first:
            span = next(available, None)
        if span is None or first < span[0] or end > span[1]:
            return False
    return True


@dataclass(frozen=True, slots=True)
class AffinePortReference:
    producer_op_id: str
    producer_port_name: str
    version: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"producer_op_id": encode(self.producer_op_id), "producer_port_name": encode(self.producer_port_name),
                "version": encode(self.version)}


@dataclass(frozen=True, slots=True)
class AffinePortRealization:
    """Admissible geometry and realization intent for one named consumer operand."""

    port_name: str
    source: Slot[BitAffineIndexMap] = EMPTY_SLOT
    destination: Slot[BitAffineIndexMap] = EMPTY_SLOT
    required_dtype: DTypeCode | Literal[""] = ""
    required_align_bits: int = BITS_PER_BYTE
    accepts_strided: bool = False
    intent: Literal["auto", "dense_copy", "slice", "copy_into", "view_write"] = "auto"
    write_target: Slot[AffinePortReference] = EMPTY_SLOT
    fused_abi: str = ""
    materialize_as_strided: bool = False
    shared_temporary: str = ""
    operand_port: str = ""

    def __post_init__(self) -> None:
        _require_optional_dtype_code(self.required_dtype, "affine_port_realization_required_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"port_name": encode(self.port_name), "source": encode(self.source),
                "destination": encode(self.destination), "required_dtype": encode(self.required_dtype),
                "required_align_bits": encode(self.required_align_bits), "accepts_strided": encode(self.accepts_strided),
                "intent": encode(self.intent), "write_target": encode(self.write_target),
                "fused_abi": encode(self.fused_abi), "materialize_as_strided": encode(self.materialize_as_strided),
                "shared_temporary": encode(self.shared_temporary), "operand_port": encode(self.operand_port)}


@dataclass(frozen=True, slots=True)
class AuthorizedBitRegion:
    producer_op_id: str
    producer_port_name: str
    version: int
    start_bits: int
    end_bits: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "producer_op_id": encode(self.producer_op_id), "producer_port_name": encode(self.producer_port_name),
            "version": encode(self.version), "start_bits": encode(self.start_bits), "end_bits": encode(self.end_bits),
        }


@dataclass(frozen=True, slots=True)
class AffineTransfer:
    """One device kernel with its exact read and write views."""

    kind: GlueKind
    source: BitAffineLayout
    destination: BitAffineLayout
    aclnn_symbol: str
    source_version: int = 0
    destination_version: int = 0
    consumer_op_id: str = ""
    source_auth: Slot[AuthorizedBitRegion] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"kind": encode(self.kind), "source": encode(self.source), "destination": encode(self.destination),
                "aclnn_symbol": encode(self.aclnn_symbol), "source_version": encode(self.source_version),
                "destination_version": encode(self.destination_version), "consumer_op_id": encode(self.consumer_op_id),
                "source_auth": encode(self.source_auth)}


@dataclass(frozen=True, slots=True)
class ConsumerPortContract:
    consumer_op_id: str
    port_name: str
    required_dtype: DTypeCode
    required_align_bits: int
    accepts_strided: bool = False
    writable: bool = False
    absorbed_by_fused_op_id: str = ""
    absorbed_conversion: str = ""
    abi_supported: bool = True
    realization: Slot[AffinePortRealization] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_dtype_code(self.required_dtype, "consumer_port_contract_required_dtype")


def is_dense_bits(shape: tuple[int, ...], strides_bits: tuple[int, ...], elem_bits: int) -> bool:
    """Test tight row-major storage, ignoring singleton axes."""
    _validate_geometry(shape, strides_bits, elem_bits)
    if 0 in shape:
        return True
    expected = elem_bits
    for size, stride in zip(reversed(shape), reversed(strides_bits), strict=True):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def is_dense_bit_affine_map(index: BitAffineIndexMap) -> bool:
    return is_dense_bits(index.domain_shape, index.stride_bits, index.elem_bits)


def check_authorized_bit_region(layout: BitAffineLayout, auth: AuthorizedBitRegion) -> bool:
    if not 0 <= auth.start_bits <= auth.end_bits <= layout.alloc_bits:
        return False
    if 0 in layout.shape:
        return True
    first, end = layout.bounds()
    return first >= auth.start_bits and end <= auth.end_bits


def check_alignment_bits(layout: BitAffineLayout, required_align_bits: int) -> bool:
    if (required_align_bits <= 0 or layout.alloc_align_bits % required_align_bits
            or layout.offset_bits % required_align_bits):
        return False
    return 0 in layout.shape or all(
        abs(stride) % required_align_bits == 0
        for size, stride in zip(layout.shape, layout.strides_bits, strict=True) if size > 1
    )


def _has_write_collision(strides: tuple[tuple[int, int], ...], elem_bits: int) -> bool:
    """Search bounded index differences whose bit intervals intersect."""
    tolerance = elem_bits - 1
    spans = [0]
    for stride, limit in strides:
        spans.append(spans[-1] + stride * limit)

    def reaches_overlap(axis: int, delta: int, first_nonzero: bool) -> bool:
        stride, limit = strides[axis]
        remaining = spans[axis] + tolerance
        lower = max(1 if first_nonzero else -limit, -((remaining + delta) // stride))
        upper = min(limit, (remaining - delta) // stride)
        if axis == 0:
            return lower <= upper
        return any(reaches_overlap(axis - 1, delta + step * stride, False)
                   for step in range(lower, upper + 1))

    # Every nonzero difference has a unique highest active axis. By symmetry
    # its coefficient can be taken positive, excluding the all-zero difference.
    return any(strides[axis][0] < spans[axis] + elem_bits and reaches_overlap(axis, 0, True)
               for axis in range(len(strides)))


def check_write_injective(layout: BitAffineLayout) -> bool:
    """Test disjoint element intervals, including non-monotone and negative strides."""
    if 0 in layout.shape:
        return True
    strides = tuple(sorted(
        (abs(stride), size - 1)
        for size, stride in zip(layout.shape, layout.strides_bits, strict=True) if size > 1
    ))
    if strides and strides[0][0] == 0:
        return False
    if not strides:
        return True
    if strides[0][0] < layout.elem_bits:
        return False
    span = layout.elem_bits + sum(stride * limit for stride, limit in strides)
    if prod(layout.shape) * layout.elem_bits > span:
        return False
    return not _has_write_collision(strides, layout.elem_bits)


@dataclass(frozen=True, slots=True)
class AliasZeroCopyWitness:
    layout: BitAffineLayout
    auth: AuthorizedBitRegion
    reason: str


@dataclass(frozen=True, slots=True)
class AbsorbedByFusedKernelWitness:
    fused_op_id: str
    absorbed_conversion: str
    abi_symbol: str = ""
    port_name: str = ""
    source: Slot[BitAffineLayout] = EMPTY_SLOT
    auth: Slot[AuthorizedBitRegion] = EMPTY_SLOT
    operand_geometry: Slot[BitGeometry] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MaterializeGlueOpWitness:
    kind: GlueKind | Literal["ContiguousTensorMove"]
    src_dtype: DTypeCode
    dst_dtype: DTypeCode
    reason: str
    before_stages: tuple[AffineTransfer, ...] = ()
    after_stages: tuple[AffineTransfer, ...] = ()

    def __post_init__(self) -> None:
        _require_dtype_code(self.src_dtype, "materialize_glue_op_witness_src_dtype")
        _require_dtype_code(self.dst_dtype, "materialize_glue_op_witness_dst_dtype")


@dataclass(frozen=True, slots=True)
class ExplicitCapabilityGap:
    reason: str
    cann_version: str = ""
    sku: str = ""


LegalizationVerdict = (
    AliasZeroCopyWitness | AbsorbedByFusedKernelWitness | MaterializeGlueOpWitness | ExplicitCapabilityGap
)


def legalize_affine_edge(
    layout: BitAffineLayout, auth: AuthorizedBitRegion, consumer: ConsumerPortContract, *,
    cann_version: str = "", sku: str = "",
    producer_layout: Slot[BitAffineLayout] = EMPTY_SLOT,
    write_layout: Slot[BitAffineLayout] = EMPTY_SLOT,
    write_auth: Slot[AuthorizedBitRegion] = EMPTY_SLOT,
) -> LegalizationVerdict:
    """Choose one representation after enforcing the producer and write-port laws."""
    if not consumer.abi_supported:
        return ExplicitCapabilityGap("unsupported_consumer_abi", cann_version, sku)
    producer = producer_layout.value_or(layout)
    if consumer.realization.present and consumer.realization.value.source.present:
        index = consumer.realization.value.source.value
        if index.elem_bits != layout.elem_bits:
            return ExplicitCapabilityGap("affine_source_element_width_mismatch", cann_version, sku)
        layout = _with_index(layout, index)
    if not check_authorized_bit_region(layout, auth):
        return ExplicitCapabilityGap("out_of_authorized_bit_region", cann_version, sku)
    if consumer.writable and not check_write_injective(layout):
        return ExplicitCapabilityGap("non_injective_write_broadcast", cann_version, sku)
    if consumer.realization.present:
        if not _covers_view(producer, layout):
            return ExplicitCapabilityGap("out_of_authorized_bit_region", cann_version, sku)
        verdict = _legalize_realization(layout, auth, consumer, producer, write_layout, write_auth)
        return replace(verdict, cann_version=cann_version, sku=sku) if isinstance(verdict, ExplicitCapabilityGap) else verdict
    if consumer.absorbed_by_fused_op_id:
        return AbsorbedByFusedKernelWitness(consumer.absorbed_by_fused_op_id, consumer.absorbed_conversion)
    src, dst = layout.dtype, consumer.required_dtype
    if src != dst:
        return MaterializeGlueOpWitness("Cast", src, dst, "dtype_conversion")
    dense = is_dense_bits(layout.shape, layout.strides_bits, layout.elem_bits)
    if not check_alignment_bits(layout, consumer.required_align_bits):
        return MaterializeGlueOpWitness(
            "ContiguousTensorMove" if dense else "Slice", src, dst, "unaligned_bit_offset",
        )
    if not consumer.accepts_strided and not dense:
        return MaterializeGlueOpWitness("Slice", src, dst, "non_dense_strided_view")
    return AliasZeroCopyWitness(layout, auth, "producer_authorized_affine_view")


def _with_index(layout: BitAffineLayout, index: BitAffineIndexMap) -> BitAffineLayout:
    return replace(layout, offset_bits=index.base_offset_bits, shape=index.domain_shape,
                   strides_bits=index.stride_bits, elem_bits=index.elem_bits)


def _dense_destination(shape: tuple[int, ...], width: int, dtype: DTypeCode, alignment: int) -> BitAffineLayout:
    return BitAffineLayout("", prod(shape) * width, alignment, 0, shape,
                           BitAffineIndexMap.dense_strides(shape, width), width, dtype)


def _rectangular_order(source: BitAffineLayout, producer: BitAffineLayout) -> tuple[int, ...] | None:
    """Prove a same-rank unit-step rectangle in dense storage, possibly permuted."""
    if not producer.dense or len(source.shape) != len(producer.shape) or 0 in producer.shape:
        return None
    offset = source.offset_bits - producer.offset_bits
    if offset < 0 or offset % source.elem_bits:
        return None
    available = {stride: axis for axis, (extent, stride) in enumerate(
        zip(producer.shape, producer.strides_bits, strict=True)) if extent > 1}
    active: dict[int, int] = {}
    for axis, (extent, stride) in enumerate(zip(source.shape, source.strides_bits, strict=True)):
        if extent <= 1:
            continue
        parent = available.pop(stride, None)
        if parent is None or (offset // stride) % producer.shape[parent] + extent > producer.shape[parent]:
            return None
        active[parent] = axis
    singleton = iter(axis for axis, extent in enumerate(source.shape) if extent == 1)
    return tuple(active[parent] if parent in active else next(singleton) for parent in range(len(source.shape)))


def is_contiguous_slice(
    shape: tuple[int, ...], strides: tuple[int, ...], offset: int, storage_size: int, element_size: int,
) -> bool:
    """Prove that CANN Contiguous can express the view as one unit-step Slice."""
    axes = [(extent, stride) for extent, stride in zip(shape, strides, strict=True) if extent > 1]
    if not axes or axes[-1][1] != element_size or any(stride <= 0 for _, stride in axes):
        return False
    outer = storage_size
    for extent, stride in axes:
        if outer % stride and outer != storage_size:
            return False
        start, offset = divmod(offset, stride)
        if start + extent > outer // stride:
            return False
        outer = stride
    return offset == 0


def _rectangular_transfers(
    source: BitAffineLayout, producer: BitAffineLayout, destination: BitAffineLayout, *, explicit_slice: bool,
) -> tuple[AffineTransfer, ...]:
    order = _rectangular_order(source, producer)
    if order is None:
        if not explicit_slice and is_contiguous_slice(
            source.shape, source.strides_bits, source.offset_bits, source.alloc_bits, source.elem_bits,
        ):
            return (AffineTransfer("Slice", source, destination, cann_symbols.Contiguous),)
        return ()
    shape = tuple(source.shape[axis] for axis in order)
    permutation = tuple(axis for axis in order if source.shape[axis] > 1) != tuple(
        axis for axis, extent in enumerate(source.shape) if extent > 1
    )
    sliced = source.offset_bits != producer.offset_bits or shape != producer.shape or explicit_slice
    epilog = explicit_slice and (
        not destination.dense or destination.offset_bits != 0
        or destination.alloc_bits != prod(destination.shape) * destination.elem_bits
    )
    stages = []
    if sliced:
        selection = replace(source, shape=shape, strides_bits=tuple(source.strides_bits[axis] for axis in order))
        intermediate = _dense_destination(shape, source.elem_bits, source.dtype, destination.alloc_align_bits)
        target = intermediate if permutation or epilog else destination
        stages.append(AffineTransfer("Slice", selection, target, cann_symbols.Slice if explicit_slice else cann_symbols.Contiguous))
        source = replace(target, shape=source.shape, strides_bits=tuple(
            target.strides_bits[order.index(axis)] for axis in range(len(order))
        ))
    if permutation:
        target = _dense_destination(source.shape, source.elem_bits, source.dtype,
                                    destination.alloc_align_bits) if epilog else destination
        stages.append(AffineTransfer("Transpose", source, target, cann_symbols.Contiguous))
        source = target
    if epilog:
        stages.append(AffineTransfer("ViewCopy", source, destination, cann_symbols.Slice))
    return tuple(stages)


def _legalize_realization(
    source: BitAffineLayout, auth: AuthorizedBitRegion, consumer: ConsumerPortContract, producer: BitAffineLayout,
    write_layout: Slot[BitAffineLayout], write_auth: Slot[AuthorizedBitRegion],
) -> LegalizationVerdict:
    realization = consumer.realization.value
    dtype = consumer.required_dtype
    cast = dtype != source.dtype
    explicit_slice = realization.intent == "slice"
    if consumer.required_align_bits <= 0:
        return ExplicitCapabilityGap("invalid_affine_alignment")
    if realization.intent in {"copy_into", "view_write"} or (explicit_slice and realization.write_target.present):
        if not write_layout.present or not write_auth.present:
            return ExplicitCapabilityGap("missing_affine_write_target")
        target_producer, target_auth = write_layout.value, write_auth.value
        target = target_producer
        if realization.destination.present:
            target = _with_index(target, realization.destination.value)
        if cast or target.dtype != dtype or target.shape != source.shape or target.elem_bits != source.elem_bits:
            return ExplicitCapabilityGap("incompatible_affine_write_geometry")
        if (not check_authorized_bit_region(target, target_auth) or not _covers_view(target_producer, target)
                or not check_write_injective(target)):
            return ExplicitCapabilityGap("invalid_affine_write_region")
        first, end = source.bounds()
        target_first, target_end = target.bounds()
        same_view = source == target
        if source.alloc_id == target.alloc_id and first < target_end and target_first < end and (
            realization.intent != "view_write" or not same_view
        ):
            return ExplicitCapabilityGap("overlapping_affine_copy_allocations")
        if explicit_slice:
            stages = _rectangular_transfers(source, producer, target, explicit_slice=True)
            if not stages:
                return ExplicitCapabilityGap("unproved_affine_slice_or_permutation")
        elif realization.intent == "copy_into":
            prefix: tuple[AffineTransfer, ...] = ()
            if not source.dense:
                packed = _dense_destination(source.shape, source.elem_bits, source.dtype, target.alloc_align_bits)
                prefix = _rectangular_transfers(source, producer, packed, explicit_slice=False)
                if not prefix:
                    return ExplicitCapabilityGap("unproved_affine_slice_or_permutation")
                source = packed
            stages = (*prefix, AffineTransfer("ViewCopy", source, target, cann_symbols.InplaceCopy))
        else:
            if same_view and (source.dense or consumer.accepts_strided) and check_alignment_bits(
                source, consumer.required_align_bits,
            ):
                return AliasZeroCopyWitness(source, auth, "producer_authorized_affine_write")
            packed = _dense_destination(source.shape, source.elem_bits, source.dtype, consumer.required_align_bits)
            prefix = (
                (AffineTransfer("TensorMove", source, packed, cann_symbols.InplaceCopy),) if source.dense
                else _rectangular_transfers(source, producer, packed, explicit_slice=False)
            )
            if not prefix:
                return ExplicitCapabilityGap("unproved_affine_slice_or_permutation")
            before = (replace(prefix[0], source_version=auth.version, source_auth=Slot.of(auth)), *prefix[1:])
            after = AffineTransfer("ViewCopy", packed, target, cann_symbols.InplaceCopy,
                                   source_version=1, destination_version=target_auth.version + 1)
            return MaterializeGlueOpWitness(before[0].kind, source.dtype, target.dtype,
                                            "typed_affine_realization", before, (after,))
        stages = (*stages[:-1], replace(stages[-1], destination_version=target_auth.version + 1))
    else:
        index = realization.destination
        width = int(BITS_PER_BYTE * dtype_bytes(dtype)) if cast else source.elem_bits
        target = _dense_destination(source.shape, width, consumer.required_dtype, consumer.required_align_bits)
        if index.present:
            target = _with_index(target, index.value)
        if target.shape != source.shape or target.offset_bits or not target.dense or target.elem_bits != width:
            return ExplicitCapabilityGap("unsupported_affine_destination_geometry")
        if (realization.intent == "auto" and not cast
                and (not index.present or (source.offset_bits, source.strides_bits) == (target.offset_bits, target.strides_bits))
                and source.alloc_align_bits % consumer.required_align_bits == 0
                and source.offset_bits % consumer.required_align_bits == 0
                and (source.dense or consumer.accepts_strided)):
            return AliasZeroCopyWitness(source, auth, "producer_authorized_affine_view")
        if cast:
            if explicit_slice:
                return ExplicitCapabilityGap("unsupported_affine_strided_cast")
            if not source.dense:
                packed = _dense_destination(source.shape, source.elem_bits, source.dtype, source.alloc_align_bits)
                prefix = _rectangular_transfers(source, producer, packed, explicit_slice=False)
                if not prefix:
                    return ExplicitCapabilityGap("unproved_affine_strided_cast")
                stages = (*prefix, AffineTransfer("Cast", packed, target, cann_symbols.Cast))
            else:
                stages = (AffineTransfer("Cast", source, target, cann_symbols.Cast),)
        elif source.dense and not explicit_slice:
            stages = (AffineTransfer("TensorMove", source, target, cann_symbols.InplaceCopy),)
        elif realization.materialize_as_strided and not explicit_slice:
            stages = (AffineTransfer("AsStrided", source, target, cann_symbols.Contiguous),)
        else:
            stages = _rectangular_transfers(source, producer, target, explicit_slice=explicit_slice)
            if not stages:
                return ExplicitCapabilityGap("unproved_affine_slice_or_permutation")
        if realization.fused_abi:
            if len(stages) != 1 or stages[0].kind not in {"Slice", "Cast"}:
                return ExplicitCapabilityGap("unsupported_affine_fused_conversion")
            return AbsorbedByFusedKernelWitness(consumer.consumer_op_id, stages[0].kind, realization.fused_abi,
                                                consumer.port_name, Slot.of(source), Slot.of(auth))
    stages = (replace(stages[0], source_version=auth.version, source_auth=Slot.of(auth)), *stages[1:])
    return MaterializeGlueOpWitness(stages[0].kind, stages[0].source.dtype, target.dtype, "typed_affine_realization", stages)
