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

from dataclasses import dataclass
from math import prod
from typing import Literal

from mindie_agent.sim.ir.bindings import BitAffineIndexMap

_ELEMENT_WIDTHS = frozenset({1, 2, 4, 8, 16, 32, 64})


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
    dtype: str

    def __post_init__(self) -> None:
        _validate_geometry(self.shape, self.strides_bits, self.elem_bits)
        if self.elem_bits not in _ELEMENT_WIDTHS:
            raise ValueError("unsupported_bit_affine_element_width")

    def bit_offset(self, indices: tuple[int, ...]) -> int:
        return self.offset_bits + sum(
            index * stride for index, stride in zip(indices, self.strides_bits, strict=True)
        )


@dataclass(frozen=True, slots=True)
class AuthorizedBitRegion:
    producer_op_id: str
    producer_port_name: str
    version: int
    start_bits: int
    end_bits: int


@dataclass(frozen=True, slots=True)
class ConsumerPortContract:
    consumer_op_id: str
    port_name: str
    required_dtype: str
    required_align_bits: int
    accepts_strided: bool = False
    writable: bool = False
    absorbed_by_fused_op_id: str = ""
    absorbed_conversion: str = ""
    abi_supported: bool = True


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
    displacements = tuple(
        (size - 1) * stride for size, stride in zip(layout.shape, layout.strides_bits, strict=True)
    )
    first = layout.offset_bits + sum(min(0, delta) for delta in displacements)
    last = layout.offset_bits + sum(max(0, delta) for delta in displacements)
    return first >= auth.start_bits and last + layout.elem_bits <= auth.end_bits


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


@dataclass(frozen=True, slots=True)
class MaterializeGlueOpWitness:
    kind: Literal["Slice", "Cast", "ContiguousTensorMove", "Transpose"]
    src_dtype: str
    dst_dtype: str
    reason: str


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
) -> LegalizationVerdict:
    """Choose one representation after enforcing the producer and write-port laws."""
    if not consumer.abi_supported:
        return ExplicitCapabilityGap("unsupported_consumer_abi", cann_version, sku)
    if not check_authorized_bit_region(layout, auth):
        return ExplicitCapabilityGap("out_of_authorized_bit_region", cann_version, sku)
    if consumer.writable and not check_write_injective(layout):
        return ExplicitCapabilityGap("non_injective_write_broadcast", cann_version, sku)
    if consumer.absorbed_by_fused_op_id:
        return AbsorbedByFusedKernelWitness(consumer.absorbed_by_fused_op_id, consumer.absorbed_conversion)
    src, dst = layout.dtype, consumer.required_dtype
    if src.casefold() != dst.casefold():
        return MaterializeGlueOpWitness("Cast", src, dst, "dtype_conversion")
    dense = is_dense_bits(layout.shape, layout.strides_bits, layout.elem_bits)
    if not check_alignment_bits(layout, consumer.required_align_bits):
        return MaterializeGlueOpWitness(
            "ContiguousTensorMove" if dense else "Slice", src, dst, "unaligned_bit_offset",
        )
    if not consumer.accepts_strided and not dense:
        return MaterializeGlueOpWitness("Slice", src, dst, "non_dense_strided_view")
    return AliasZeroCopyWitness(layout, auth, "producer_authorized_affine_view")
