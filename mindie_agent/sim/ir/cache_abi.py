# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache storage, layout and state-effect contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, TypeVar, get_args

from mindie_agent.contracts.ir.types import DeploymentRole, MeshAxisName
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder

from .bindings import CacheDtypeBinding as CacheDtypeBinding
from .bindings import (
    CachePoolRegion,
    DTypeCode,
    ModelingError,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from .bindings import CacheStorageBinding as CacheStorageBinding
from .leaf_linkage import StorageFormat
from .op_enums import ExecutionPhase
from .total_values import JsonNull, JsonObject, JsonValue, Slot

CachePlaneLayout = StorageFormat | Literal["PA_NZ_SCALE", "packed_row"]
CACHE_PLANE_LAYOUTS: tuple[CachePlaneLayout, ...] = (*get_args(StorageFormat), "PA_NZ_SCALE", "packed_row")

PAIRED_SFA_FLOAT_RECIPE = "paired_mla_attention_analytic"
KvPointwiseKind = Literal["mul_inverse_scale", "add_offset", "round", "clamp", "cast_int8"]
_WireLabel = TypeVar("_WireLabel", bound=str)


def _wire_text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"cache_wire_expected_text:{field}")
    return value.strip()


def _wire_label(value: JsonValue, field: str, allowed: Iterable[_WireLabel]) -> _WireLabel:
    label = _wire_text(value, field)
    for candidate in allowed:
        if candidate == label:
            return candidate
    raise ModelingError(f"cache_wire_invalid_label:{field}:{label}")


def _wire_int(value: JsonValue, field: str) -> int:
    if type(value) is not int:
        raise ModelingError(f"cache_wire_expected_int:{field}")
    return value


def _wire_array(value: JsonValue, field: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ModelingError(f"cache_wire_expected_array:{field}")
    return value


@dataclass(frozen=True, slots=True)
class KvChannelQuantization:
    """Persistent affine coefficients and compute format for one K or V plane."""

    parameter_shape: tuple[int, ...]
    compute_dtype: DTypeCode
    recipe: Literal["affine_round_clamp_cast"] = "affine_round_clamp_cast"

    @classmethod
    def from_dict(cls, row: JsonObject) -> KvChannelQuantization:
        shape = _wire_array(row["parameter_shape"], "parameter_shape")
        if row.get("recipe", "affine_round_clamp_cast") != "affine_round_clamp_cast":
            raise ModelingError("kv_quant_recipe_invalid")
        return cls(
            tuple(_wire_int(dim, "parameter_shape") for dim in shape),
            parse_dtype_code(_wire_text(row["compute_dtype"], "compute_dtype")),
        )

    def __post_init__(self) -> None:
        _int_tuple(self.parameter_shape, "kv_quant_parameter_shape_invalid", minimum=1)
        if not isinstance(self.compute_dtype, DTypeCode):
            raise ModelingError(f"kv_quant_compute_dtype_requires_dtype_code:{self.compute_dtype!r}")

    def to_dict(self) -> JsonObject:
        return {
            "parameter_shape": list(self.parameter_shape),
            "compute_dtype": self.compute_dtype.value,
            "recipe": self.recipe,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "compute_dtype": encode(self.compute_dtype),
            "parameter_shape": encode(self.parameter_shape),
            "recipe": encode(self.recipe),
        }


CacheScope = Literal["target", "draft"]
CACHE_SCOPES = frozenset({"target", "draft"})

CacheComponentRole = Literal[
    "kv_k",
    "kv_v",
    "kv_combined",
    "mla_latent",
    "mla_rotary",
    "window_kv",
    "compressed_kv",
    "index_k",
    "index_scale",
    "index_tail",
    "compressor_state",
    "conv_history",
    "recurrent_state",
    "recurrent_checkpoint",
    "replay_record",
    "transient_state",
    "engram_table",
    "ple_conv_state",
]
CACHE_COMPONENT_ROLES = frozenset({
    "kv_k", "kv_v", "kv_combined", "mla_latent", "mla_rotary",
    "window_kv", "compressed_kv", "index_k", "index_scale", "index_tail",
    "compressor_state", "conv_history", "recurrent_state",
    "recurrent_checkpoint", "replay_record", "transient_state",
    "engram_table", "ple_conv_state",
})

CachePlaneKind = Literal["payload", "scale", "offset", "suffix", "padding", "page_table"]
CACHE_PLANE_KINDS: frozenset[CachePlaneKind] = frozenset({
    "payload", "scale", "offset", "suffix", "padding", "page_table",
})

AllocationFrequency = Literal[
    "checkpoint", "layer", "page", "token_group", "token", "request_slot",
]
ALLOCATION_FREQUENCIES: frozenset[AllocationFrequency] = frozenset({
    "checkpoint", "layer", "page", "token_group", "token", "request_slot",
})

WriteTrigger = Literal[
    "load", "page_assign", "page_reassign", "append", "verify", "accepted_commit",
]
WRITE_TRIGGERS: frozenset[WriteTrigger] = frozenset({
    "load", "page_assign", "page_reassign", "append", "verify", "accepted_commit",
})

MemoryTier = Literal["hbm", "dram", "ssd"]
MEMORY_TIERS = frozenset({"hbm", "dram", "ssd"})

TokenOwnershipAxis = Literal["replicated", "cp_striped", "cp_contiguous", "dcp_head", "none"]
TOKEN_OWNERSHIP_AXES = frozenset({"replicated", "cp_striped", "cp_contiguous", "dcp_head", "none"})


_DTYPE_BYTES = MappingProxyType({
    "fp32": 4.0, "float32": 4.0, "hf32": 4.0, "bf16": 2.0, "bfloat16": 2.0, "fp16": 2.0,
    "float16": 2.0, "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "uint8": 1.0, "w8a8": 1.0, "int4": 0.5, "w4a8": 0.5, "fp4": 0.5,
    "fp4_e2m1": 0.5, "int32": 4.0, "int64": 8.0,
    "hifloat8": 1.0, "hif8": 1.0, "bool": 1.0, "fp8_e8m0": 1.0, "e8m0": 1.0,
    # MXFP8 transports 32 E4M3 elements plus one E8M0 block scale byte:
    # 32 payload bytes + 1 scale byte per 32 elements = 33/32 B per element.
    "mxfp8": 33.0 / 32.0, "mx_fp8": 33.0 / 32.0, "mxfp8_e4m3": 33.0 / 32.0,
    # MXFP4 transports 32 E2M1 elements (16 B) plus one E8M0 scale byte (1 B):
    "mxfp4": 17.0 / 32.0, "mx_fp4": 17.0 / 32.0, "mxfp4_e2m1": 17.0 / 32.0,
})


def dtype_bytes(dtype: str) -> float:
    if dtype not in _DTYPE_BYTES:
        raise ModelingError(f"unknown_dtype:{dtype}")
    return _DTYPE_BYTES[dtype]


def _req_str(value: str, code: str) -> str:
    value = value.strip()
    if not value:
        raise ModelingError(code)
    return value


def _nonneg_int(value: int, code: str) -> int:
    if value < 0:
        raise ModelingError(f"{code}:{value}")
    return value


def _pos_int(value: int, code: str) -> int:
    if value < 1:
        raise ModelingError(f"{code}:{value}")
    return value


def _int_tuple(values: Sequence[int], code: str, *, minimum: int = 0) -> tuple[int, ...]:
    if any(value < minimum for value in values):
        raise ModelingError(code)
    return tuple(values)


def _encode_null(value: JsonNull) -> None:
    if value is not JsonNull.NULL:
        raise TypeError(f"invalid_cache_json_null:{value!r}")


def _sha256_payload(payload: JsonObject) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_encode_null)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CachePlaneABI:
    """Physical layout and lifecycle of one cache or state storage plane."""

    plane_id: str
    plane_kind: CachePlaneKind
    logical_axes: tuple[str, ...]
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    dtype: DTypeCode
    packed_elements: int = 1
    layout: CachePlaneLayout = "ND"
    byte_strides: tuple[int, ...] = ()
    group_axes: tuple[int, ...] = ()
    group_extents: tuple[int, ...] = ()
    scale_dtype: DTypeCode | Literal[""] = ""
    offset_dtype: DTypeCode | Literal[""] = ""
    suffix_shape: tuple[int, ...] = field(default_factory=tuple)
    suffix_dtype: DTypeCode | Literal[""] = ""
    offset_in_page: int = 0
    alignment: int = 1
    page_pitch: int = 0
    allocation_frequency: AllocationFrequency = "page"
    write_trigger: WriteTrigger = "append"
    bytes_per_unit: int = 0
    # CacheStateABI.digest includes the optional wire field when present.
    channel_quantization: Slot[KvChannelQuantization] = Slot()

    @classmethod
    def from_dict(cls, row: JsonObject) -> CachePlaneABI:
        """Normalize the legacy cache-plane wire fields before validating them."""
        def dimensions(name: str) -> tuple[int, ...]:
            return tuple(_wire_int(dim, name) for dim in _wire_array(row.get(name, []), name))

        coefficients = row.get("channel_quantization", JsonNull.NULL)
        channel_quantization: Slot[KvChannelQuantization] = Slot()
        if isinstance(coefficients, dict):
            channel_quantization = Slot.of(KvChannelQuantization.from_dict(coefficients))
        elif coefficients is not JsonNull.NULL:
            raise ModelingError("cache_wire_invalid_channel_quantization")
        return cls(
            plane_id=_wire_text(row["plane_id"], "plane_id"),
            plane_kind=_wire_label(row["plane_kind"], "plane_kind", CACHE_PLANE_KINDS),
            logical_axes=tuple(_wire_text(axis, "logical_axes") for axis in _wire_array(row["logical_axes"], "logical_axes")),
            logical_shape=dimensions("logical_shape"),
            physical_shape=dimensions("physical_shape"),
            dtype=parse_dtype_code(_wire_text(row["dtype"], "dtype")),
            packed_elements=_wire_int(row.get("packed_elements", 1), "packed_elements"),
            layout=_wire_label(row.get("layout", "ND"), "layout", CACHE_PLANE_LAYOUTS),
            byte_strides=dimensions("byte_strides"),
            group_axes=dimensions("group_axes"),
            group_extents=dimensions("group_extents"),
            scale_dtype=parse_optional_dtype_code(
                _wire_text(row["scale_dtype"], "scale_dtype") if "scale_dtype" in row else ""
            ),
            offset_dtype=parse_optional_dtype_code(
                _wire_text(row["offset_dtype"], "offset_dtype") if "offset_dtype" in row else ""
            ),
            suffix_shape=dimensions("suffix_shape"),
            suffix_dtype=parse_optional_dtype_code(
                _wire_text(row["suffix_dtype"], "suffix_dtype") if "suffix_dtype" in row else ""
            ),
            offset_in_page=_wire_int(row.get("offset_in_page", 0), "offset_in_page"),
            alignment=_wire_int(row.get("alignment", 1), "alignment"),
            page_pitch=_wire_int(row.get("page_pitch", 0), "page_pitch"),
            allocation_frequency=_wire_label(row.get("allocation_frequency", "page"), "allocation_frequency", ALLOCATION_FREQUENCIES),
            write_trigger=_wire_label(row.get("write_trigger", "append"), "write_trigger", WRITE_TRIGGERS),
            bytes_per_unit=_wire_int(row.get("bytes_per_unit", 0), "bytes_per_unit"),
            channel_quantization=channel_quantization,
        )

    def __post_init__(self) -> None:
        if self.plane_id != _req_str(self.plane_id, "cache_plane_id_required"):
            raise ModelingError("cache_plane_id_not_normalized")
        if self.plane_kind not in CACHE_PLANE_KINDS:
            raise ModelingError(f"cache_plane_kind_invalid:{self.plane_kind!r}")
        if self.allocation_frequency not in ALLOCATION_FREQUENCIES:
            raise ModelingError(f"cache_plane_frequency_invalid:{self.allocation_frequency!r}")
        if self.write_trigger not in WRITE_TRIGGERS:
            raise ModelingError(f"cache_plane_trigger_invalid:{self.write_trigger!r}")
        axes = tuple(self.logical_axes)
        lshape = _int_tuple(self.logical_shape, "cache_plane_logical_shape_invalid", minimum=0)
        pshape = _int_tuple(self.physical_shape, "cache_plane_physical_shape_invalid", minimum=0)
        if axes and lshape and len(axes) != len(lshape):
            raise ModelingError(f"cache_plane_axes_shape_mismatch:{self.plane_id}")
        gaxes = _int_tuple(self.group_axes, "cache_plane_group_axes_invalid", minimum=0)
        gext = _int_tuple(self.group_extents, "cache_plane_group_extents_invalid", minimum=1)
        if len(gaxes) != len(gext):
            raise ModelingError(f"cache_plane_group_mismatch:{self.plane_id}")
        if not isinstance(self.dtype, DTypeCode):
            raise ModelingError(f"cache_plane_dtype_requires_dtype_code:{self.dtype!r}")
        for field_name, opt_dtype in (
            ("scale_dtype", self.scale_dtype),
            ("offset_dtype", self.offset_dtype),
            ("suffix_dtype", self.suffix_dtype),
        ):
            if not (isinstance(opt_dtype, DTypeCode) or (type(opt_dtype) is str and opt_dtype == "")):
                raise ModelingError(f"cache_plane_{field_name}_requires_optional_dtype_code:{opt_dtype!r}")
        _pos_int(self.packed_elements, "cache_plane_packed_invalid")
        if self.layout != _req_str(self.layout, "cache_plane_layout_required"):
            raise ModelingError("cache_layout_not_normalized")
        _int_tuple(self.byte_strides, "cache_plane_strides_invalid")
        _int_tuple(self.suffix_shape, "cache_plane_suffix_shape_invalid")
        _nonneg_int(self.offset_in_page, "cache_plane_offset_invalid")
        _pos_int(self.alignment, "cache_plane_alignment_invalid")
        _nonneg_int(self.page_pitch, "cache_plane_pitch_invalid")
        _nonneg_int(self.bytes_per_unit, "cache_plane_bytes_invalid")

        if self.packed_elements != 1 and dtype_bytes(self.dtype) != 1:
            raise ModelingError("cache_packed_elements_requires_byte_container")
        if self.byte_strides and len(self.byte_strides) != len(pshape):
            raise ModelingError(f"cache_plane_stride_rank_mismatch:{self.plane_id}")
        if self.byte_strides and self.bytes_per_unit and self.bytes_per_unit < self._backing_span():
            raise ModelingError(f"cache_plane_allocation_too_small:{self.plane_id}")

    def _backing_span(self) -> int:
        shape = self.physical_shape
        if not shape or 0 in shape:
            return 0
        numerator, denominator = dtype_bytes(self.dtype).as_integer_ratio()
        if self.byte_strides:
            # The innermost packed axis addresses byte containers.
            containers = (shape[-1] + self.packed_elements - 1) // self.packed_elements
            extents = (*shape[:-1], containers)
            last = sum((n - 1) * stride for n, stride in zip(extents, self.byte_strides, strict=True))
            return last + (numerator + denominator - 1) // denominator
        denominator *= self.packed_elements
        return (math.prod(shape) * numerator + denominator - 1) // denominator

    def exact_bytes(self) -> int:
        """Backing span of one allocation unit, including declared strided gaps."""
        return self.bytes_per_unit or self._backing_span()

    def to_dict(self) -> JsonObject:
        payload: JsonObject = {
            "plane_id": self.plane_id,
            "plane_kind": self.plane_kind,
            "logical_axes": list(self.logical_axes),
            "logical_shape": list(self.logical_shape),
            "physical_shape": list(self.physical_shape),
            "dtype": self.dtype.value,
            "packed_elements": self.packed_elements,
            "layout": self.layout,
            "byte_strides": list(self.byte_strides),
            "group_axes": list(self.group_axes),
            "group_extents": list(self.group_extents),
            "scale_dtype": self.scale_dtype.value if isinstance(self.scale_dtype, DTypeCode) else "",
            "offset_dtype": self.offset_dtype.value if isinstance(self.offset_dtype, DTypeCode) else "",
            "suffix_shape": list(self.suffix_shape),
            "suffix_dtype": self.suffix_dtype.value if isinstance(self.suffix_dtype, DTypeCode) else "",
            "offset_in_page": self.offset_in_page,
            "alignment": self.alignment,
            "page_pitch": self.page_pitch,
            "allocation_frequency": self.allocation_frequency,
            "write_trigger": self.write_trigger,
            "bytes_per_unit": self.exact_bytes(),
        }
        if self.channel_quantization.present:
            payload["channel_quantization"] = self.channel_quantization.value.to_dict()
        return payload

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alignment": encode(self.alignment),
            "allocation_frequency": encode(self.allocation_frequency),
            "byte_strides": encode(self.byte_strides),
            "bytes_per_unit": encode(self.bytes_per_unit),
            "channel_quantization": encode(self.channel_quantization),
            "dtype": encode(self.dtype),
            "group_axes": encode(self.group_axes),
            "group_extents": encode(self.group_extents),
            "layout": encode(self.layout),
            "logical_axes": encode(self.logical_axes),
            "logical_shape": encode(self.logical_shape),
            "offset_dtype": encode(self.offset_dtype),
            "offset_in_page": encode(self.offset_in_page),
            "packed_elements": encode(self.packed_elements),
            "page_pitch": encode(self.page_pitch),
            "physical_shape": encode(self.physical_shape),
            "plane_id": encode(self.plane_id),
            "plane_kind": encode(self.plane_kind),
            "scale_dtype": encode(self.scale_dtype),
            "suffix_dtype": encode(self.suffix_dtype),
            "suffix_shape": encode(self.suffix_shape),
            "write_trigger": encode(self.write_trigger),
        }


@dataclass(frozen=True, slots=True)
class CachePlacementRule:
    """Per-component physical placement, head range, token ownership, and replication."""

    pp_stage: int = 0
    rank_ids: tuple[int, ...] = ()
    die_ids: tuple[int, ...] = ()
    memory_tier: MemoryTier = "hbm"
    head_range: Slot[tuple[int, int]] = Slot()
    token_ownership_axis: TokenOwnershipAxis = "replicated"
    replica_group: tuple[int, ...] = field(default_factory=tuple)
    replication_factor: int = 1
    state_shard_axis: str = ""

    def __post_init__(self) -> None:
        if self.memory_tier not in MEMORY_TIERS:
            raise ModelingError(f"cache_placement_tier_invalid:{self.memory_tier!r}")
        if self.token_ownership_axis not in TOKEN_OWNERSHIP_AXES:
            raise ModelingError(f"cache_placement_token_axis_invalid:{self.token_ownership_axis!r}")
        _nonneg_int(self.pp_stage, "cache_placement_pp_stage_invalid")
        _int_tuple(self.rank_ids, "cache_placement_ranks_invalid")
        _int_tuple(self.die_ids, "cache_placement_dies_invalid")
        _int_tuple(self.replica_group, "cache_placement_replica_invalid")
        _pos_int(self.replication_factor, "cache_placement_replication_invalid")
        if self.head_range.present:
            hr = _int_tuple(self.head_range.value, "cache_placement_head_range_invalid")
            if len(hr) != 2 or hr[1] < hr[0]:
                raise ModelingError(f"cache_placement_head_range_bounds_invalid:{hr!r}")

    def to_dict(self) -> JsonObject:
        return {
            "pp_stage": self.pp_stage,
            "rank_ids": list(self.rank_ids),
            "die_ids": list(self.die_ids),
            "memory_tier": self.memory_tier,
            "head_range": list(self.head_range.value) if self.head_range.present else JsonNull.NULL,
            "token_ownership_axis": self.token_ownership_axis,
            "replica_group": list(self.replica_group),
            "replication_factor": self.replication_factor,
            "state_shard_axis": self.state_shard_axis,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "die_ids": encode(self.die_ids),
            "head_range": encode(self.head_range),
            "memory_tier": encode(self.memory_tier),
            "pp_stage": encode(self.pp_stage),
            "rank_ids": encode(self.rank_ids),
            "replica_group": encode(self.replica_group),
            "replication_factor": encode(self.replication_factor),
            "state_shard_axis": encode(self.state_shard_axis),
            "token_ownership_axis": encode(self.token_ownership_axis),
        }


@dataclass(frozen=True, slots=True)
class CacheStateABI:
    """Per-native-layer physical storage ABI for KV, Indexer, and recurrent state."""

    scope: CacheScope
    native_layer: int
    component_role: CacheComponentRole
    producer_key: str
    planes: tuple[CachePlaneABI, ...]
    consumer_keys: tuple[str, ...] = ()
    phase: ExecutionPhase = "decode"
    deployment_role: DeploymentRole = "colocated"
    checkpoint_digest: str = ""
    recipe_abi_id: str = ""
    source_revision: str = ""
    kv_block_size: int = 0
    kernel_block_size: int = 0
    cp_interleave_size: int = 0
    window: Slot[int] = Slot()
    compression_ratio: int = 1
    pooling_ratio: int = 1
    tail_slots: int = 0
    draft_context_cap: Slot[int] = Slot()
    history_slots: int = 0
    rollback_slots: int = 0
    checkpoint_slots: int = 0
    record_shape: tuple[int, ...] = field(default_factory=tuple)
    record_dtype: DTypeCode | Literal[""] = ""
    page_group: str = ""
    overlay_region: str = ""
    alias_of: str = ""
    placement: CachePlacementRule = field(default_factory=CachePlacementRule)
    kv_pool_num_blocks: Slot[int] = Slot()
    pool_region: Slot[CachePoolRegion] = Slot()

    def __post_init__(self) -> None:
        if self.scope not in CACHE_SCOPES:
            raise ModelingError(f"cache_state_scope_invalid:{self.scope!r}")
        if self.component_role not in CACHE_COMPONENT_ROLES:
            raise ModelingError(f"cache_state_role_invalid:{self.component_role!r}")
        _nonneg_int(self.native_layer, "cache_state_native_layer_invalid")
        if self.producer_key != _req_str(self.producer_key, "cache_state_producer_key_required"):
            raise ModelingError("cache_producer_key_not_normalized")
        planes = self.planes
        if not planes:
            raise ModelingError(f"cache_state_planes_invalid:{self.producer_key}")
        if len({plane.plane_id for plane in planes}) != len(planes):
            raise ModelingError(f"cache_state_duplicate_plane_id:{self.producer_key}")
        if any(not key or key != key.strip() for key in self.consumer_keys):
            raise ModelingError("cache_state_consumer_key_not_normalized")
        _nonneg_int(self.kv_block_size, "cache_state_kv_block_invalid")
        _nonneg_int(self.kernel_block_size, "cache_state_kernel_block_invalid")
        if self.pool_region.present != self.kv_pool_num_blocks.present:
            raise ModelingError("cache_state_incomplete_pool_binding")
        if self.kv_pool_num_blocks.present:
            _nonneg_int(self.kv_pool_num_blocks.value, "cache_state_manager_blocks_invalid")
        if (
            self.kv_block_size > 0
            and self.kernel_block_size > 0
            and self.kv_block_size % self.kernel_block_size != 0
        ):
            raise ModelingError(
                f"cache_state_kv_block_not_divisible_by_kernel_block:{self.kv_block_size}%{self.kernel_block_size}"
            )
        _nonneg_int(self.cp_interleave_size, "cache_state_cp_interleave_invalid")
        if self.window.present:
            _pos_int(self.window.value, "cache_state_window_invalid")
        _pos_int(self.compression_ratio, "cache_state_compression_invalid")
        _pos_int(self.pooling_ratio, "cache_state_pooling_invalid")
        _nonneg_int(self.tail_slots, "cache_state_tail_slots_invalid")
        if self.draft_context_cap.present:
            _pos_int(self.draft_context_cap.value, "cache_state_draft_cap_invalid")
        _nonneg_int(self.history_slots, "cache_state_history_invalid")
        _nonneg_int(self.rollback_slots, "cache_state_rollback_invalid")
        _nonneg_int(self.checkpoint_slots, "cache_state_checkpoint_slots_invalid")
        _int_tuple(self.record_shape, "cache_state_record_shape_invalid")
        if not (isinstance(self.record_dtype, DTypeCode) or (type(self.record_dtype) is str and self.record_dtype == "")):
            raise ModelingError(f"cache_state_record_dtype_requires_optional_dtype_code:{self.record_dtype!r}")

    def total_plane_bytes(self, *, include_padding: bool = True) -> int:
        """Exact integer bytes summed across declared planes."""
        return sum(
            plane.exact_bytes()
            for plane in self.planes
            if include_padding or plane.plane_kind != "padding"
        )

    def compressed_append_units(self, context_tokens: int, query_tokens: int) -> int:
        """Exact integer compressed/pooled append count: floor((c+q)/r) - floor(c/r)."""
        ctx = _nonneg_int(context_tokens, "cache_state_context_invalid")
        qry = _nonneg_int(query_tokens, "cache_state_query_invalid")
        factor = max(self.compression_ratio, self.pooling_ratio)
        return ((ctx + qry) // factor) - (ctx // factor)

    @property
    def effective_kernel_block_size(self) -> int:
        """Backend-selected kernel page size, falling back to ``kv_block_size`` when unset."""
        return self.kernel_block_size or self.kv_block_size

    @property
    def pages_per_manager_block(self) -> int:
        """Exact physical kernel pages contained in one allocator/manager block."""
        eff = self.effective_kernel_block_size
        if self.kv_block_size <= 0 or eff <= 0:
            return 1
        return self.kv_block_size // eff

    def expand_manager_blocks(self, manager_block_ids: Sequence[int]) -> tuple[int, ...]:
        """Expand allocator manager block IDs into physical kernel-page IDs."""
        if self.kv_block_size <= 0:
            raise ModelingError("index_manager_block_size_invalid")
        pages = self.pages_per_manager_block
        physical_pages: list[int] = []
        for block in manager_block_ids:
            base = _nonneg_int(block, "index_manager_block_id_invalid") * pages
            physical_pages.extend(range(base, base + pages))
        return tuple(physical_pages)

    def physical_key_view_pages(self, manager_blocks: int) -> int:
        """Total physical kernel pages spanned by ``manager_blocks`` manager blocks."""
        blocks = _nonneg_int(manager_blocks, "cache_state_manager_blocks_invalid")
        return blocks * self.pages_per_manager_block

    def manager_page_bytes(self) -> int:
        """Bytes occupied by page and token planes in one manager block."""
        return sum(
            plane.exact_bytes() * (
                self.kv_block_size if plane.allocation_frequency == "token"
                else self.pages_per_manager_block if plane.allocation_frequency == "page"
                else 0
            )
            for plane in self.planes
        )

    def with_pool_region(self, region: CachePoolRegion, blocks: int) -> CacheStateABI:
        if region.producer_key != self.producer_key:
            raise ModelingError("cache_state_pool_owner_mismatch")
        return replace(self, kv_pool_num_blocks=Slot.of(blocks), pool_region=Slot.of(region))

    def to_dict(self) -> JsonObject:
        return {
            "scope": self.scope,
            "native_layer": self.native_layer,
            "component_role": self.component_role,
            "producer_key": self.producer_key,
            "consumer_keys": list(self.consumer_keys),
            "phase": self.phase,
            "deployment_role": self.deployment_role,
            "checkpoint_digest": self.checkpoint_digest,
            "recipe_abi_id": self.recipe_abi_id,
            "source_revision": self.source_revision,
            "planes": [plane.to_dict() for plane in self.planes],
            "kv_block_size": self.kv_block_size,
            "kernel_block_size": self.kernel_block_size,
            "cp_interleave_size": self.cp_interleave_size,
            "window": self.window.value if self.window.present else JsonNull.NULL,
            "compression_ratio": self.compression_ratio,
            "pooling_ratio": self.pooling_ratio,
            "tail_slots": self.tail_slots,
            "draft_context_cap": self.draft_context_cap.value if self.draft_context_cap.present else JsonNull.NULL,
            "history_slots": self.history_slots,
            "rollback_slots": self.rollback_slots,
            "checkpoint_slots": self.checkpoint_slots,
            "record_shape": list(self.record_shape),
            "record_dtype": self.record_dtype.value if isinstance(self.record_dtype, DTypeCode) else "",
            "page_group": self.page_group,
            "overlay_region": self.overlay_region,
            "alias_of": self.alias_of,
            "placement": self.placement.to_dict(),
            **({"kv_pool_num_blocks": self.kv_pool_num_blocks.value,
                "pool_region": self.pool_region.value.to_dict()} if self.pool_region.present else {}),
        }

    def digest(self) -> str:
        return _sha256_payload(self.to_dict())

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alias_of": encode(self.alias_of),
            "checkpoint_digest": encode(self.checkpoint_digest),
            "checkpoint_slots": encode(self.checkpoint_slots),
            "component_role": encode(self.component_role),
            "compression_ratio": encode(self.compression_ratio),
            "consumer_keys": encode(self.consumer_keys),
            "cp_interleave_size": encode(self.cp_interleave_size),
            "deployment_role": encode(self.deployment_role),
            "draft_context_cap": encode(self.draft_context_cap),
            "history_slots": encode(self.history_slots),
            "kernel_block_size": encode(self.kernel_block_size),
            "kv_block_size": encode(self.kv_block_size),
            "native_layer": encode(self.native_layer),
            "overlay_region": encode(self.overlay_region),
            "page_group": encode(self.page_group),
            "phase": encode(self.phase),
            "placement": encode(self.placement),
            "planes": encode(self.planes),
            "pooling_ratio": encode(self.pooling_ratio),
            "producer_key": encode(self.producer_key),
            "recipe_abi_id": encode(self.recipe_abi_id),
            "record_dtype": encode(self.record_dtype),
            "record_shape": encode(self.record_shape),
            "rollback_slots": encode(self.rollback_slots),
            "scope": encode(self.scope),
            "source_revision": encode(self.source_revision),
            "tail_slots": encode(self.tail_slots),
            "window": encode(self.window),
            "kv_pool_num_blocks": encode(self.kv_pool_num_blocks),
            "pool_region": encode(self.pool_region),
        }


StateEffectAction = Literal["read", "write", "commit", "rollback"]
StatePlaneKind = Literal["kv", "sparse_index", "ssm", "conv", "host_table"]


@dataclass(frozen=True, slots=True)
class StateEffect:
    """Unified state read/write/commit/rollback (superset of live schema/operators.py:482)."""

    target: str
    action: StateEffectAction
    version: Slot[int] = Slot()
    condition: str = ""
    arbiter: str = ""
    plane: StatePlaneKind = "kv"
    owner_ranks: tuple[int, ...] = ()
    branch_id: str = "main"
    valid_token_range: tuple[int, int] = (0, 0)
    state_shard_axis: MeshAxisName = "replicated"
    byte_extent: int = 0

    def __post_init__(self) -> None:
        if not self.target.strip():
            raise ValueError("StateEffect.target must be non-empty")
        if self.action in ("commit", "rollback") and not self.version.present:
            raise ValueError(f"StateEffect action={self.action} requires non-None version")
        if self.version.present and self.version.value < 0:
            raise ValueError("StateEffect.version must be >= 0")

    def to_dict(self) -> JsonObject:
        """Serialize the state effect with the live five-field wire shape."""
        return {
            "target": self.target,
            "action": self.action,
            "version": self.version.value if self.version.present else JsonNull.NULL,
            "condition": self.condition,
            "arbiter": self.arbiter,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "action": encode(self.action),
            "arbiter": encode(self.arbiter),
            "branch_id": encode(self.branch_id),
            "byte_extent": encode(self.byte_extent),
            "condition": encode(self.condition),
            "owner_ranks": encode(self.owner_ranks),
            "plane": encode(self.plane),
            "state_shard_axis": encode(self.state_shard_axis),
            "target": encode(self.target),
            "valid_token_range": encode(self.valid_token_range),
            "version": encode(self.version),
        }
