# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Four-layer orthogonal tensor geometry and explicit padding contracts.

[Role] Separate mathematical logical compute geometry, allocated resident memory
  storage pools, CANN ``aclnn`` ABI physical parameter views, and per-step
  indexed access footprints into orthogonal frozen IR records, plus explicit
  padding plans for non-divisible sequence-parallel / collective partitioning.
[Invariants]
  * ``StepAccessFootprint`` is expressed purely in logical dimensions, token
    counts, block/tile counts, and ``DTypeCode`` — zero pre-baked cost scalars
    (``AG024``) and zero parallel hand-stitched shape fields (``AG025``).
  * Full-pool ABI aliases (e.g. paged ``kv_cache``) must declare an indexed
    footprint (never ``dense_contiguous`` over the full pool) whose accessed
    extent stays bounded by the allocated storage pool.
  * Every record is a flat ``@dataclass(frozen=True, slots=True)`` implementing
    ``canonical_fields`` and ``canonical_slots`` for ``sim.canonical_wire/2``.
[Timeouts & Locks] Pure metadata validation; no I/O or locks.
[Side-Effect Policy] Strictly immutable records.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

from . import op_enums
from .bindings import (
    AxisName,
    BufferName,
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    ModelingError,
    PortName,
    _require_dtype_code,
)
from .total_values import EMPTY_SLOT, JsonObject, Slot

StoragePoolScope: TypeAlias = Literal[
    "resident_pool",
    "transient_activation",
    "weight_bank",
    "recurrent_state_pool",
    "scratch_workspace",
]
AccessModeKind: TypeAlias = Literal["read", "write", "read_write"]
FootprintIndexingKind: TypeAlias = Literal[
    "dense_contiguous",
    "paged_block_table",
    "recurrent_slot_table",
    "sparse_topk",
    "strided_view",
    "broadcast_table",
]
PortGeometryDirection: TypeAlias = Literal["input", "output", "inout"]

_STORAGE_POOL_SCOPES: frozenset[str] = frozenset({
    "resident_pool",
    "transient_activation",
    "weight_bank",
    "recurrent_state_pool",
    "scratch_workspace",
})
_RESIDENT_POOL_SCOPES: frozenset[str] = frozenset({
    "resident_pool",
    "recurrent_state_pool",
    "weight_bank",
})
_ACCESS_MODES: frozenset[str] = frozenset({"read", "write", "read_write"})
_FOOTPRINT_INDEXING_KINDS: frozenset[str] = frozenset({
    "dense_contiguous",
    "paged_block_table",
    "recurrent_slot_table",
    "sparse_topk",
    "strided_view",
    "broadcast_table",
})
_BOUNDED_BY_POOL_INDEXING_KINDS: frozenset[str] = frozenset({
    "dense_contiguous",
    "paged_block_table",
    "recurrent_slot_table",
})
_PORT_DIRECTIONS: frozenset[str] = frozenset({"input", "output", "inout"})
_ROPE_ABI_UNIT_DIM = 1


def _require_nonneg_int(value: int, tag: str) -> None:
    if type(value) is not int or value < 0:
        raise ModelingError(f"{tag}:{value!r}")


def _require_pos_int(value: int, tag: str) -> None:
    if type(value) is not int or value < 1:
        raise ModelingError(f"{tag}:{value!r}")


def _require_nonneg_dims(dims: tuple[int, ...], tag: str) -> None:
    if type(dims) is not tuple or any(type(d) is not int or d < 0 for d in dims):
        raise ModelingError(f"{tag}:{dims!r}")


@dataclass(frozen=True, slots=True)
class LogicalTensorGeom:
    """Hardware- and ABI-agnostic mathematical tensor geometry."""

    dims: tuple[int, ...]
    dtype: DTypeCode
    valid_tokens: Slot[int] = EMPTY_SLOT
    axis_names: tuple[AxisName, ...] = ()

    def __post_init__(self) -> None:
        _require_nonneg_dims(self.dims, "logical_tensor_geom_invalid_dims")
        _require_dtype_code(self.dtype, "logical_tensor_geom_dtype")
        if self.valid_tokens.present:
            _require_nonneg_int(self.valid_tokens.value, "logical_tensor_geom_invalid_valid_tokens")
            if self.dims and self.valid_tokens.value > self.dims[0]:
                raise ModelingError(
                    f"logical_tensor_geom_valid_tokens_exceeds_dim0:{self.valid_tokens.value}>{self.dims[0]}"
                )
        if self.axis_names and len(self.axis_names) != len(self.dims):
            raise ModelingError(
                f"logical_tensor_geom_axis_names_rank_mismatch:{len(self.axis_names)}!={len(self.dims)}"
            )

    @property
    def rank(self) -> int:
        return len(self.dims)

    @property
    def logical_elements(self) -> int:
        return math.prod(self.dims)

    @property
    def effective_tokens(self) -> int:
        if self.valid_tokens.present:
            return self.valid_tokens.value
        return self.dims[0] if self.dims else 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dims": encode(self.dims),
            "dtype": encode(self.dtype),
            "valid_tokens": encode(self.valid_tokens),
            "axis_names": encode(self.axis_names),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.dims),
            wire(self.dtype),
            wire(self.valid_tokens),
            wire(self.axis_names),
        )


@dataclass(frozen=True, slots=True)
class AllocatedStorageGeom:
    """Resident memory pool backing one tensor or paged cache bank."""

    pool_dims: tuple[int, ...]
    dtype: DTypeCode
    layout: op_enums.TensorLayout = "ND"
    block_size: Slot[int] = EMPTY_SLOT
    num_blocks: Slot[int] = EMPTY_SLOT
    storage_scope: StoragePoolScope = "transient_activation"
    pool_id: Slot[BufferName] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_nonneg_dims(self.pool_dims, "allocated_storage_geom_invalid_dims")
        _require_dtype_code(self.dtype, "allocated_storage_geom_dtype")
        op_enums.parse_tensor_layout(self.layout)
        if self.block_size.present:
            _require_pos_int(self.block_size.value, "allocated_storage_geom_invalid_block_size")
        if self.num_blocks.present:
            _require_nonneg_int(self.num_blocks.value, "allocated_storage_geom_invalid_num_blocks")
        if self.storage_scope not in _STORAGE_POOL_SCOPES:
            raise ModelingError(f"allocated_storage_geom_invalid_scope:{self.storage_scope!r}")

    @property
    def rank(self) -> int:
        return len(self.pool_dims)

    @property
    def allocated_elements(self) -> int:
        return math.prod(self.pool_dims)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pool_dims": encode(self.pool_dims),
            "dtype": encode(self.dtype),
            "layout": encode(self.layout),
            "block_size": encode(self.block_size),
            "num_blocks": encode(self.num_blocks),
            "storage_scope": encode(self.storage_scope),
            "pool_id": encode(self.pool_id),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.pool_dims),
            wire(self.dtype),
            wire(self.layout),
            wire(self.block_size),
            wire(self.num_blocks),
            wire(self.storage_scope),
            wire(self.pool_id),
        )


@dataclass(frozen=True, slots=True)
class AbiPhysicalViewGeom:
    """Exact tensor dimensions and layout seen across the CANN ``aclnn`` ABI boundary."""

    view_dims: tuple[int, ...]
    dtype: DTypeCode
    layout: op_enums.TensorLayout = "ND"
    strides: tuple[int, ...] = ()
    element_offset: int = 0
    aliases_full_pool: bool = False

    def __post_init__(self) -> None:
        _require_nonneg_dims(self.view_dims, "abi_physical_view_invalid_dims")
        _require_dtype_code(self.dtype, "abi_physical_view_dtype")
        op_enums.parse_tensor_layout(self.layout)
        _require_nonneg_dims(self.strides, "abi_physical_view_invalid_strides")
        if self.strides and len(self.strides) != len(self.view_dims):
            raise ModelingError(
                f"abi_physical_view_strides_rank_mismatch:{len(self.strides)}!={len(self.view_dims)}"
            )
        _require_nonneg_int(self.element_offset, "abi_physical_view_invalid_offset")
        if type(self.aliases_full_pool) is not bool:
            raise ModelingError("abi_physical_view_aliases_full_pool_requires_bool")

    @property
    def rank(self) -> int:
        return len(self.view_dims)

    @property
    def view_elements(self) -> int:
        return math.prod(self.view_dims)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "view_dims": encode(self.view_dims),
            "dtype": encode(self.dtype),
            "layout": encode(self.layout),
            "strides": encode(self.strides),
            "element_offset": encode(self.element_offset),
            "aliases_full_pool": encode(self.aliases_full_pool),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.view_dims),
            wire(self.dtype),
            wire(self.layout),
            wire(self.strides),
            wire(self.element_offset),
            wire(self.aliases_full_pool),
        )


@dataclass(frozen=True, slots=True)
class StepAccessFootprint:
    """Actual per-step logical elements, tokens, and blocks/tiles touched."""

    accessed_dims: tuple[int, ...]
    dtype: DTypeCode
    access_mode: AccessModeKind
    indexing_kind: FootprintIndexingKind = "dense_contiguous"
    active_tokens: int = 0
    per_sequence_tokens: tuple[int, ...] = ()
    active_blocks: Slot[int] = EMPTY_SLOT
    block_size: Slot[int] = EMPTY_SLOT
    active_tiles: Slot[int] = EMPTY_SLOT
    read_write_passes: int = 1

    def __post_init__(self) -> None:
        _require_nonneg_dims(self.accessed_dims, "step_access_footprint_invalid_dims")
        _require_dtype_code(self.dtype, "step_access_footprint_dtype")
        if self.access_mode not in _ACCESS_MODES:
            raise ModelingError(f"step_access_footprint_invalid_access_mode:{self.access_mode!r}")
        if self.indexing_kind not in _FOOTPRINT_INDEXING_KINDS:
            raise ModelingError(f"step_access_footprint_invalid_indexing:{self.indexing_kind!r}")
        _require_nonneg_int(self.active_tokens, "step_access_footprint_invalid_active_tokens")
        _require_nonneg_dims(self.per_sequence_tokens, "step_access_footprint_invalid_per_sequence_tokens")
        if self.per_sequence_tokens and sum(self.per_sequence_tokens) != self.active_tokens:
            raise ModelingError(
                f"step_access_footprint_token_sum_mismatch:{sum(self.per_sequence_tokens)}!={self.active_tokens}"
            )
        if self.active_blocks.present:
            _require_nonneg_int(self.active_blocks.value, "step_access_footprint_invalid_active_blocks")
        if self.block_size.present:
            _require_pos_int(self.block_size.value, "step_access_footprint_invalid_block_size")
        if self.active_tiles.present:
            _require_nonneg_int(self.active_tiles.value, "step_access_footprint_invalid_active_tiles")
        _require_pos_int(self.read_write_passes, "step_access_footprint_invalid_passes")

    @property
    def accessed_elements(self) -> int:
        return math.prod(self.accessed_dims)

    @property
    def per_token_elements(self) -> int:
        if not self.accessed_dims:
            return 0
        return math.prod(self.accessed_dims[1:])

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accessed_dims": encode(self.accessed_dims),
            "dtype": encode(self.dtype),
            "access_mode": encode(self.access_mode),
            "indexing_kind": encode(self.indexing_kind),
            "active_tokens": encode(self.active_tokens),
            "per_sequence_tokens": encode(self.per_sequence_tokens),
            "active_blocks": encode(self.active_blocks),
            "block_size": encode(self.block_size),
            "active_tiles": encode(self.active_tiles),
            "read_write_passes": encode(self.read_write_passes),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.accessed_dims),
            wire(self.dtype),
            wire(self.access_mode),
            wire(self.indexing_kind),
            wire(self.active_tokens),
            wire(self.per_sequence_tokens),
            wire(self.active_blocks),
            wire(self.block_size),
            wire(self.active_tiles),
            wire(self.read_write_passes),
        )


@dataclass(frozen=True, slots=True)
class FourLayerTensorGeometry:
    """Orthogonal four-layer tensor geometry bundle for one operand or output."""

    logical: LogicalTensorGeom
    allocated_storage: AllocatedStorageGeom
    abi_physical_view: AbiPhysicalViewGeom
    step_access_footprint: StepAccessFootprint

    def __post_init__(self) -> None:
        footprint = self.step_access_footprint
        storage = self.allocated_storage
        abi = self.abi_physical_view
        if (
            footprint.active_blocks.present
            and storage.num_blocks.present
            and footprint.active_blocks.value > storage.num_blocks.value
        ):
            raise ModelingError(
                f"four_layer_active_blocks_exceed_pool:{footprint.active_blocks.value}>{storage.num_blocks.value}"
            )
        if (
            footprint.indexing_kind in _BOUNDED_BY_POOL_INDEXING_KINDS
            and storage.allocated_elements > 0
            and footprint.accessed_elements > storage.allocated_elements
        ):
            raise ModelingError(
                f"four_layer_step_footprint_exceeds_storage:{footprint.accessed_elements}>{storage.allocated_elements}"
            )
        if abi.aliases_full_pool:
            if storage.storage_scope not in _RESIDENT_POOL_SCOPES:
                raise ModelingError(f"four_layer_full_pool_alias_requires_resident_scope:{storage.storage_scope}")
            if storage.allocated_elements > 0 and abi.view_elements > storage.allocated_elements:
                raise ModelingError(
                    f"four_layer_abi_view_exceeds_storage:{abi.view_elements}>{storage.allocated_elements}"
                )
            if footprint.indexing_kind == "dense_contiguous":
                raise ModelingError("four_layer_full_pool_alias_forbids_dense_full_pool_footprint")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "logical": encode(self.logical),
            "allocated_storage": encode(self.allocated_storage),
            "abi_physical_view": encode(self.abi_physical_view),
            "step_access_footprint": encode(self.step_access_footprint),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.logical),
            wire(self.allocated_storage),
            wire(self.abi_physical_view),
            wire(self.step_access_footprint),
        )


@dataclass(frozen=True, slots=True)
class PortFourLayerGeometry:
    """Bind one typed operator port to its four-layer tensor geometry."""

    port: PortName
    direction: PortGeometryDirection
    geometry: FourLayerTensorGeometry

    def __post_init__(self) -> None:
        if not isinstance(self.port, PortName):
            raise ModelingError(f"port_four_layer_geometry_invalid_port:{self.port!r}")
        if self.direction not in _PORT_DIRECTIONS:
            raise ModelingError(f"port_four_layer_geometry_invalid_direction:{self.direction!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port": encode(self.port),
            "direction": encode(self.direction),
            "geometry": encode(self.geometry),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.port),
            wire(self.direction),
            wire(self.geometry),
        )


@dataclass(frozen=True, slots=True)
class ExplicitPaddingPlan:
    """Explicit padding geometry for non-divisible SP / ReduceScatter partitioning."""

    axis: int
    valid_extent: int
    padded_extent: int
    pad_after: int
    pad_before: int = 0
    alignment: int = 1
    local_padded_extent: Slot[int] = EMPTY_SLOT
    local_valid_extent: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_nonneg_int(self.axis, "explicit_padding_invalid_axis")
        _require_nonneg_int(self.valid_extent, "explicit_padding_invalid_valid_extent")
        _require_nonneg_int(self.padded_extent, "explicit_padding_invalid_padded_extent")
        _require_nonneg_int(self.pad_after, "explicit_padding_invalid_pad_after")
        _require_nonneg_int(self.pad_before, "explicit_padding_invalid_pad_before")
        _require_pos_int(self.alignment, "explicit_padding_invalid_alignment")
        if self.padded_extent != self.valid_extent + self.pad_before + self.pad_after:
            raise ModelingError(
                f"explicit_padding_extent_sum_mismatch:{self.padded_extent}!={self.valid_extent}+{self.pad_before}+{self.pad_after}"
            )
        if self.padded_extent % self.alignment != 0:
            raise ModelingError(
                f"explicit_padding_not_aligned:{self.padded_extent}%{self.alignment}!=0"
            )
        if self.local_padded_extent.present:
            _require_nonneg_int(self.local_padded_extent.value, "explicit_padding_invalid_local_padded")
            if self.local_padded_extent.value * self.alignment != self.padded_extent:
                raise ModelingError(
                    f"explicit_padding_local_extent_mismatch:{self.local_padded_extent.value}*{self.alignment}!={self.padded_extent}"
                )
        if self.local_valid_extent.present:
            _require_nonneg_int(self.local_valid_extent.value, "explicit_padding_invalid_local_valid")
            if self.local_padded_extent.present and self.local_valid_extent.value > self.local_padded_extent.value:
                raise ModelingError(
                    f"explicit_padding_local_valid_exceeds_padded:{self.local_valid_extent.value}>{self.local_padded_extent.value}"
                )

    @property
    def has_padding(self) -> bool:
        return self.pad_before > 0 or self.pad_after > 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "axis": encode(self.axis),
            "valid_extent": encode(self.valid_extent),
            "padded_extent": encode(self.padded_extent),
            "pad_after": encode(self.pad_after),
            "pad_before": encode(self.pad_before),
            "alignment": encode(self.alignment),
            "local_padded_extent": encode(self.local_padded_extent),
            "local_valid_extent": encode(self.local_valid_extent),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.axis),
            wire(self.valid_extent),
            wire(self.padded_extent),
            wire(self.pad_after),
            wire(self.pad_before),
            wire(self.alignment),
            wire(self.local_padded_extent),
            wire(self.local_valid_extent),
        )


def derive_divisible_padding(
    valid_extent: int,
    divisor: int,
    *,
    axis: int = 0,
    local_valid_extent: Slot[int] = EMPTY_SLOT,
) -> ExplicitPaddingPlan:
    """Derive exact right-padding and per-rank local extent for non-divisible partitioning."""
    _require_nonneg_int(valid_extent, "derive_divisible_padding_invalid_valid_extent")
    _require_pos_int(divisor, "derive_divisible_padding_invalid_divisor")
    _require_nonneg_int(axis, "derive_divisible_padding_invalid_axis")
    padded = ((valid_extent + divisor - 1) // divisor) * divisor if valid_extent > 0 else 0
    return ExplicitPaddingPlan(
        axis=axis,
        valid_extent=valid_extent,
        padded_extent=padded,
        pad_after=padded - valid_extent,
        alignment=divisor,
        local_padded_extent=Slot.of(padded // divisor),
        local_valid_extent=local_valid_extent,
    )


def dense_four_layer_geometry(
    dims: tuple[int, ...],
    dtype: DTypeCode,
    *,
    layout: op_enums.TensorLayout = "ND",
    abi_view_dims: Slot[tuple[int, ...]] = EMPTY_SLOT,
    abi_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT,
    access_mode: AccessModeKind = "read",
    valid_tokens: Slot[int] = EMPTY_SLOT,
    pool_dims: Slot[tuple[int, ...]] = EMPTY_SLOT,
    pool_id: Slot[BufferName] = EMPTY_SLOT,
    storage_scope: StoragePoolScope = "transient_activation",
) -> FourLayerTensorGeometry:
    """Construct a four-layer geometry bundle for a dense tensor with optional ABI view reshaping."""
    eff_pool = pool_dims.value_or(dims)
    eff_abi_dims = abi_view_dims.value_or(dims)
    eff_abi_layout = abi_layout.value_or(layout)
    eff_tokens = valid_tokens.value_or(dims[0] if dims else 0)
    return FourLayerTensorGeometry(
        logical=LogicalTensorGeom(dims=dims, dtype=dtype, valid_tokens=valid_tokens),
        allocated_storage=AllocatedStorageGeom(
            pool_dims=eff_pool,
            dtype=dtype,
            layout=layout,
            storage_scope=storage_scope,
            pool_id=pool_id,
        ),
        abi_physical_view=AbiPhysicalViewGeom(
            view_dims=eff_abi_dims,
            dtype=dtype,
            layout=eff_abi_layout,
            aliases_full_pool=False,
        ),
        step_access_footprint=StepAccessFootprint(
            accessed_dims=(eff_tokens, *dims[1:]) if dims else (),
            dtype=dtype,
            access_mode=access_mode,
            indexing_kind="dense_contiguous",
            active_tokens=eff_tokens,
        ),
    )


def paged_kv_four_layer_geometry(
    *,
    seq_lens: tuple[int, ...],
    num_blocks: int,
    block_size: int,
    kv_heads: int,
    head_dim: int,
    dtype: DTypeCode,
    storage_layout: op_enums.TensorLayout = "PA_BBND",
    abi_layout: op_enums.TensorLayout = "PA_BBND",
    access_mode: AccessModeKind = "read",
    pool_id: Slot[BufferName] = EMPTY_SLOT,
) -> FourLayerTensorGeometry:
    """Construct four-layer geometry for 4D paged KV cache where step footprint tracks ``seq_lens``."""
    _require_nonneg_dims(seq_lens, "paged_kv_invalid_seq_lens")
    _require_nonneg_int(num_blocks, "paged_kv_invalid_num_blocks")
    _require_pos_int(block_size, "paged_kv_invalid_block_size")
    _require_pos_int(kv_heads, "paged_kv_invalid_kv_heads")
    _require_pos_int(head_dim, "paged_kv_invalid_head_dim")
    total_tokens = sum(seq_lens)
    active_blocks = sum((length + block_size - 1) // block_size for length in seq_lens if length > 0)
    pool_dims = (num_blocks, block_size, kv_heads, head_dim)
    logical_dims = (total_tokens, kv_heads, head_dim)
    return FourLayerTensorGeometry(
        logical=LogicalTensorGeom(dims=logical_dims, dtype=dtype, valid_tokens=Slot.of(total_tokens)),
        allocated_storage=AllocatedStorageGeom(
            pool_dims=pool_dims,
            dtype=dtype,
            layout=storage_layout,
            block_size=Slot.of(block_size),
            num_blocks=Slot.of(num_blocks),
            storage_scope="resident_pool",
            pool_id=pool_id,
        ),
        abi_physical_view=AbiPhysicalViewGeom(
            view_dims=pool_dims,
            dtype=dtype,
            layout=abi_layout,
            aliases_full_pool=True,
        ),
        step_access_footprint=StepAccessFootprint(
            accessed_dims=logical_dims,
            dtype=dtype,
            access_mode=access_mode,
            indexing_kind="paged_block_table",
            active_tokens=total_tokens,
            per_sequence_tokens=seq_lens,
            active_blocks=Slot.of(active_blocks),
            block_size=Slot.of(block_size),
        ),
    )


def rotary_sincos_four_layer_geometry(
    *,
    tokens: int,
    rope_dim: int,
    dtype: DTypeCode,
    max_positions: Slot[int] = EMPTY_SLOT,
    abi_layout: op_enums.TensorLayout = "ND",
    pool_id: Slot[BufferName] = EMPTY_SLOT,
) -> FourLayerTensorGeometry:
    """Construct four-layer geometry for 4D CANN ``sin/cos`` ``(T, 1, 1, D_rope)`` views."""
    _require_nonneg_int(tokens, "rotary_sincos_invalid_tokens")
    _require_pos_int(rope_dim, "rotary_sincos_invalid_rope_dim")
    if max_positions.present:
        _require_nonneg_int(max_positions.value, "rotary_sincos_invalid_max_positions")
    pool_rows = max_positions.value_or(tokens)
    return FourLayerTensorGeometry(
        logical=LogicalTensorGeom(dims=(tokens, rope_dim), dtype=dtype, valid_tokens=Slot.of(tokens)),
        allocated_storage=AllocatedStorageGeom(
            pool_dims=(pool_rows, rope_dim),
            dtype=dtype,
            layout="ND",
            storage_scope="resident_pool" if max_positions.present else "transient_activation",
            pool_id=pool_id,
        ),
        abi_physical_view=AbiPhysicalViewGeom(
            view_dims=(tokens, _ROPE_ABI_UNIT_DIM, _ROPE_ABI_UNIT_DIM, rope_dim),
            dtype=dtype,
            layout=abi_layout,
            aliases_full_pool=False,
        ),
        step_access_footprint=StepAccessFootprint(
            accessed_dims=(tokens, rope_dim),
            dtype=dtype,
            access_mode="read",
            indexing_kind="broadcast_table" if max_positions.present else "dense_contiguous",
            active_tokens=tokens,
        ),
    )


__all__ = (
    "AbiPhysicalViewGeom",
    "AccessModeKind",
    "AllocatedStorageGeom",
    "ExplicitPaddingPlan",
    "FootprintIndexingKind",
    "FourLayerTensorGeometry",
    "LogicalTensorGeom",
    "PortFourLayerGeometry",
    "PortGeometryDirection",
    "StepAccessFootprint",
    "StoragePoolScope",
    "dense_four_layer_geometry",
    "derive_divisible_padding",
    "paged_kv_four_layer_geometry",
    "rotary_sincos_four_layer_geometry",
)
