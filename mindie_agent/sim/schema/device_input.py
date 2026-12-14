# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Normalize explicit device declarations and Vol-2 hardware capability specs.

[Role] Merge profile, machine and per-device inputs in physical resource units,
  resolve explicit placement tuples, and parse typed ``SubtileWaveSpec``,
  ``StarsSpec``, ``DispatchSyncSpec`` and ``MemoryAccessSpec`` records.
[Invariants] A later declaration overrides an inherited value. Within one
  declaration, neutral fields override native aliases. Partial resource maps
  and typed physical-mechanism sections preserve inherited siblings; rates
  never scale with a model label. All capability dimensions, queue depths and
  bandwidths are strictly validated against finite physical domains.
[Timeouts & Locks] Bounded metadata arithmetic; no waits or locks.
[Side-Effect Policy] Returns new mappings and frozen dataclasses without
  mutating caller inputs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TypeAlias

from mindie_agent.contracts.ir.hardware import MAX_HBM_RW_ALPHA
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .common import ModelingError, _positive_float, align_up
from .json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    decode_slot,
    is_wire_null,
    slot_wire_value,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)

Placement: TypeAlias = tuple[int, int, int]
TransferChannels: TypeAlias = tuple[tuple[str, tuple[tuple[str, JsonValue], ...]], ...]

HBM_CACHELINE_SERVICE = "gm_hbm_cacheline_128b"
HBM_CACHELINE_BYTES = 128
BYTES_PER_GIB = 1024 * 1024 * 1024
ASCEND_SECTOR_BYTES = 32
DEFAULT_L2_LINE_BYTES = 512
DEFAULT_L2_SECTOR_BYTES = 128
DEFAULT_HBM_BURST_GRANULE_BYTES = HBM_CACHELINE_BYTES

AIC_OWNER_UNITS = frozenset({"cube", "mte1", "mte2_aic", "fixpipe"})
AIV_OWNER_UNITS = frozenset({
    "vector", "mte2_aiv", "mte3", "pipe_s_issue", "pipe_v_issue",
    "pipe_v_lanes", "reg_alu_lanes", "reg_data_writes", "reg_reduce_lanes",
    "reg_shuffle_lanes", "reg_special_lanes", "reg_ub_accesses",
    "reg_ub_stores", "scalar_store_issue", "ub_read_bytes", "ub_write_bytes",
    HBM_CACHELINE_SERVICE,
})
AIC_RATE_KEYS = frozenset({"mte1", "mte2_aic", "fixpipe"})
AIV_RATE_KEYS = frozenset({
    "vector", "mte2_aiv", "mte3", "pipe_s_issue", "pipe_v_issue",
    "pipe_v_lanes", "reg_alu_lanes", "reg_data_writes", "reg_reduce_lanes",
    "reg_shuffle_lanes", "reg_special_lanes", "reg_ub_accesses",
    "reg_ub_stores", "scalar_store_issue", "ub_read_bytes", "ub_write_bytes",
})
#: Service modes whose declared rate is one HBM read stream.  They scale with
#: ``hbm_peak_bytes_per_s`` even though their resource name is not ``hbm``.
DRAM_BOUND_MODES = frozenset({"mte2_aic_dram", "mte2_aiv_dram"})
AIC_BUFFER_UNITS = frozenset({"l1", "l0a", "l0b", "l0c"})
AIV_BUFFER_UNITS = frozenset({"ub"})

STARS_RELEASE_POLICIES = frozenset({
    "descriptor_ready",
    "stream_predecessor_done",
})

_MAP_FIELDS = (
    "compute_peaks", "rates", "buffers", "resource_units", "buffer_units",
    "work_units", "kernel_invocations", "store_queues",
)
_PHYSICAL_MECHANISM_SECTIONS = (
    "memory_hierarchy", "matrix", "attention", "indexer", "vector", "collective",
)
_ARCH_FIELDS = ("architecture", "arch_family")
_RATE_FIELDS = {
    "hbm_bw_bytes_per_s": ("hbm",),
    "vector_ops_per_s": ("vector",),
    "mte_bw_bytes_per_s": ("mte2", "mte2_aic", "mte2_aiv", "mte3"),
    "mte1_bw_bytes_per_s": ("mte1",),
    "mte2_bw_bytes_per_s": ("mte2",),
    "mte2_aic_bw_bytes_per_s": ("mte2_aic",),
    "mte2_aiv_bw_bytes_per_s": ("mte2_aiv",),
    "mte3_bw_bytes_per_s": ("mte3",),
    "fixpipe_bw_bytes_per_s": ("fixpipe",),
}
_RATE_ALIASES = {"memory": "hbm", "read": "mte2", "write": "mte3"}
_POOLS = ("l1", "l0a", "l0b", "l0c", "ub")
_CAPABILITY_MAP_FIELDS = (
    "instruction_services", "representations", "native_compute", "casts",
    "paths", "runtimes",
)
_DATAPATH_DEVICE_FIELDS = (
    "simt_ub_carveout_bytes", "subtile_wave", "dispatch_sync",
    "hbm_rw_alpha", "hbm_read_bytes_per_s", "hbm_write_bytes_per_s",
    "memory_access", "root_complex_id", "observed_aicore_freq_mhz",
)


def _req_pos_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{label}_positive_int_required:{value}")
    return int(value)


def _req_nonneg_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{label}_nonneg_int_required:{value}")
    return int(value)


def _req_nonneg_float(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(f"{label}_nonneg_float_required:{value}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ModelingError(f"{label}_nonneg_float_required:{value}")
    return parsed


def _req_nonempty_str(value: JsonValue, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(f"{label}_nonempty_str_required:{value}")
    return value.strip()


@dataclass(frozen=True, slots=True)
class SubtileWaveSpec:
    """Declared sub-tile wave quantization geometry for one native mode."""

    native_mode: str
    tile_m: int
    tile_n: int
    tile_k: int
    independently_issuable_m: int
    owner_groups: int
    cube_k: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _req_nonempty_str(self.native_mode, "subtile_wave.native_mode")
        _req_pos_int(self.tile_m, "subtile_wave.tile_m")
        _req_pos_int(self.tile_n, "subtile_wave.tile_n")
        _req_pos_int(self.tile_k, "subtile_wave.tile_k")
        _req_pos_int(self.independently_issuable_m, "subtile_wave.independently_issuable_m")
        _req_pos_int(self.owner_groups, "subtile_wave.owner_groups")
        if self.cube_k.present:
            cube_k = _req_pos_int(self.cube_k.value, "subtile_wave.cube_k")
            if self.tile_k % cube_k:
                raise ModelingError("subtile_wave_cube_k_must_divide_tile_k")

    def issued_shape(self, m: int, n: int, k: int) -> tuple[int, int, int]:
        """Round one independently issued tile to its physical wave extents."""
        if min(m, n, k) < 0:
            raise ModelingError("subtile_wave_negative_extent")
        return (align_up(m, self.independently_issuable_m),
                align_up(n, self.tile_n), align_up(k, self.tile_k))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> SubtileWaveSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("subtile_wave_mapping_required")
        return cls(
            native_mode=_req_nonempty_str(raw.get("native_mode", ""), "subtile_wave.native_mode"),
            tile_m=_req_pos_int(raw.get("tile_m", JsonNull.NULL), "subtile_wave.tile_m"),
            tile_n=_req_pos_int(raw.get("tile_n", JsonNull.NULL), "subtile_wave.tile_n"),
            tile_k=_req_pos_int(raw.get("tile_k", JsonNull.NULL), "subtile_wave.tile_k"),
            independently_issuable_m=_req_pos_int(raw.get("independently_issuable_m", JsonNull.NULL), "subtile_wave.independently_issuable_m"),
            owner_groups=_req_pos_int(raw.get("owner_groups", JsonNull.NULL), "subtile_wave.owner_groups"),
            cube_k=decode_slot(raw.get("cube_k", JsonNull.NULL), _req_pos_int, "cube_k"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "native_mode": self.native_mode,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "independently_issuable_m": self.independently_issuable_m,
            "owner_groups": self.owner_groups,
            **({"cube_k": self.cube_k.value} if self.cube_k.present else {}),
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cube_k": encode(self.cube_k),
            "independently_issuable_m": encode(self.independently_issuable_m),
            "native_mode": encode(self.native_mode),
            "owner_groups": encode(self.owner_groups),
            "tile_k": encode(self.tile_k),
            "tile_m": encode(self.tile_m),
            "tile_n": encode(self.tile_n),
        }


@dataclass(frozen=True, slots=True)
class StarsSpec:
    """Device STARS hardware descriptor-issue FIFO queue specification."""

    queue_scope: str
    queue_depth: int
    lanes: int
    issue_interval_us: float
    first_issue_us: float
    release_policy: str
    evidence_id: str

    def __post_init__(self) -> None:
        _req_nonempty_str(self.queue_scope, "stars.queue_scope")
        _req_pos_int(self.queue_depth, "stars.queue_depth")
        _req_pos_int(self.lanes, "stars.lanes")
        _req_nonneg_float(self.issue_interval_us, "stars.issue_interval_us")
        _req_nonneg_float(self.first_issue_us, "stars.first_issue_us")
        policy = _req_nonempty_str(self.release_policy, "stars.release_policy")
        if policy not in STARS_RELEASE_POLICIES:
            raise ModelingError(f"stars_release_policy_unsupported:{policy}")
        _req_nonempty_str(self.evidence_id, "stars.evidence_id")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> StarsSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("stars_spec_mapping_required")
        return cls(
            queue_scope=_req_nonempty_str(raw.get("queue_scope", "die"), "stars.queue_scope"),
            queue_depth=_req_pos_int(raw.get("queue_depth", JsonNull.NULL), "stars.queue_depth"),
            lanes=_req_pos_int(raw.get("lanes", JsonNull.NULL), "stars.lanes"),
            issue_interval_us=_req_nonneg_float(raw.get("issue_interval_us", 0.0), "stars.issue_interval_us"),
            first_issue_us=_req_nonneg_float(raw.get("first_issue_us", 0.0), "stars.first_issue_us"),
            release_policy=_req_nonempty_str(raw.get("release_policy", "descriptor_ready"), "stars.release_policy"),
            evidence_id=_req_nonempty_str(raw.get("evidence_id", "undeclared"), "stars.evidence_id"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "queue_scope": self.queue_scope,
            "queue_depth": self.queue_depth,
            "lanes": self.lanes,
            "issue_interval_us": self.issue_interval_us,
            "first_issue_us": self.first_issue_us,
            "release_policy": self.release_policy,
            "evidence_id": self.evidence_id,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "evidence_id": encode(self.evidence_id),
            "first_issue_us": encode(self.first_issue_us),
            "issue_interval_us": encode(self.issue_interval_us),
            "lanes": encode(self.lanes),
            "queue_depth": encode(self.queue_depth),
            "queue_scope": encode(self.queue_scope),
            "release_policy": encode(self.release_policy),
        }


@dataclass(frozen=True, slots=True)
class DispatchSyncSpec:
    """Device STARS descriptor queue and host D2H/submission sync bindings."""

    stars: StarsSpec
    host_submit_service: str
    d2h_channel: str
    split_host_service: str

    def __post_init__(self) -> None:
        _req_nonempty_str(self.host_submit_service, "dispatch_sync.host_submit_service")
        _req_nonempty_str(self.d2h_channel, "dispatch_sync.d2h_channel")
        _req_nonempty_str(self.split_host_service, "dispatch_sync.split_host_service")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> DispatchSyncSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("dispatch_sync_mapping_required")
        stars = StarsSpec.from_mapping(wire_mapping(raw.get("stars", JsonNull.NULL), "stars_spec_mapping_required"))
        return cls(
            stars=stars,
            host_submit_service=_req_nonempty_str(raw.get("host_submit_service", "host"), "dispatch_sync.host_submit_service"),
            d2h_channel=_req_nonempty_str(raw.get("d2h_channel", "d2h"), "dispatch_sync.d2h_channel"),
            split_host_service=_req_nonempty_str(raw.get("split_host_service", "host"), "dispatch_sync.split_host_service"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "stars": self.stars.to_dict(),
            "host_submit_service": self.host_submit_service,
            "d2h_channel": self.d2h_channel,
            "split_host_service": self.split_host_service,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "d2h_channel": encode(self.d2h_channel),
            "host_submit_service": encode(self.host_submit_service),
            "split_host_service": encode(self.split_host_service),
            "stars": encode(self.stars),
        }


@dataclass(frozen=True, slots=True)
class MemoryAccessBurstPenalty:
    """Burst-turnaround byte penalty for one mutually exclusive stride domain."""

    domain: str
    min_stride_bytes: int
    max_stride_bytes: Slot[int]
    penalty_bytes: float
    evidence_id: str

    def __post_init__(self) -> None:
        _req_nonempty_str(self.domain, "burst_turn_penalty.domain")
        min_s = _req_nonneg_int(self.min_stride_bytes, "burst_turn_penalty.min_stride_bytes")
        if self.max_stride_bytes.present:
            max_s = _req_pos_int(self.max_stride_bytes.value, "burst_turn_penalty.max_stride_bytes")
            if max_s <= min_s:
                raise ModelingError(f"burst_turn_penalty_stride_range_invalid:{min_s}:{max_s}")
        _req_nonneg_float(self.penalty_bytes, "burst_turn_penalty.penalty_bytes")
        _req_nonempty_str(self.evidence_id, "burst_turn_penalty.evidence_id")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> MemoryAccessBurstPenalty:
        if not isinstance(raw, Mapping):
            raise ModelingError("burst_turn_penalty_mapping_required")
        return cls(
            domain=_req_nonempty_str(raw.get("domain", "contiguous"), "burst_turn_penalty.domain"),
            min_stride_bytes=_req_nonneg_int(raw.get("min_stride_bytes", 0), "burst_turn_penalty.min_stride_bytes"),
            max_stride_bytes=decode_slot(raw.get("max_stride_bytes", JsonNull.NULL), _req_pos_int, "max_stride_bytes"),
            penalty_bytes=_req_nonneg_float(raw.get("penalty_bytes", 0.0), "burst_turn_penalty.penalty_bytes"),
            evidence_id=_req_nonempty_str(raw.get("evidence_id", "undeclared"), "burst_turn_penalty.evidence_id"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "domain": self.domain,
            "min_stride_bytes": self.min_stride_bytes,
            "max_stride_bytes": slot_wire_value(self.max_stride_bytes),
            "penalty_bytes": self.penalty_bytes,
            "evidence_id": self.evidence_id,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "domain": encode(self.domain),
            "evidence_id": encode(self.evidence_id),
            "max_stride_bytes": encode(self.max_stride_bytes),
            "min_stride_bytes": encode(self.min_stride_bytes),
            "penalty_bytes": encode(self.penalty_bytes),
        }


def _burst_order(penalty: MemoryAccessBurstPenalty) -> tuple[int, str]:
    return penalty.min_stride_bytes, penalty.domain


@dataclass(frozen=True, slots=True)
class MemoryAccessSpec:
    """DMA granularity, L2 geometry and HBM burst/row-open parameters."""

    sector_bytes: int = ASCEND_SECTOR_BYTES
    burst_turn_penalty: tuple[MemoryAccessBurstPenalty, ...] = ()
    l2_line_bytes: int = DEFAULT_L2_LINE_BYTES
    l2_sector_bytes: int = DEFAULT_L2_SECTOR_BYTES
    hbm_burst_granule_bytes: int = DEFAULT_HBM_BURST_GRANULE_BYTES
    hbm_scatter_row_open_bytes: int = 0

    def __post_init__(self) -> None:
        _req_pos_int(self.sector_bytes, "memory_access.sector_bytes")
        _req_pos_int(self.l2_line_bytes, "memory_access.l2_line_bytes")
        _req_pos_int(self.l2_sector_bytes, "memory_access.l2_sector_bytes")
        _req_pos_int(self.hbm_burst_granule_bytes, "memory_access.hbm_burst_granule_bytes")
        _req_nonneg_int(self.hbm_scatter_row_open_bytes, "memory_access.hbm_scatter_row_open_bytes")
        if self.l2_line_bytes % self.l2_sector_bytes:
            raise ModelingError("memory_access_l2_sector_must_divide_line")
        ordered = sorted(self.burst_turn_penalty, key=_burst_order)
        for left, right in pairwise(ordered):
            if not left.max_stride_bytes.present or right.min_stride_bytes < left.max_stride_bytes.value:
                raise ModelingError(
                    f"burst_turn_penalty_domains_overlap:{left.domain}:{right.domain}"
                )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> MemoryAccessSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("memory_access_mapping_required")
        penalties = raw.get("burst_turn_penalty", JsonNull.NULL)
        decoded = (
            MemoryAccessBurstPenalty.from_mapping(wire_mapping(item, "burst_turn_penalty_mapping_required"))
            for item in (() if is_wire_null(penalties) else wire_array(penalties, "burst_turn_penalty_sequence_required"))
        )
        return cls(
            sector_bytes=_req_pos_int(raw.get("sector_bytes", ASCEND_SECTOR_BYTES), "memory_access.sector_bytes"),
            burst_turn_penalty=tuple(sorted(decoded, key=_burst_order)),
            l2_line_bytes=_req_pos_int(raw.get("l2_line_bytes", DEFAULT_L2_LINE_BYTES), "memory_access.l2_line_bytes"),
            l2_sector_bytes=_req_pos_int(raw.get("l2_sector_bytes", DEFAULT_L2_SECTOR_BYTES), "memory_access.l2_sector_bytes"),
            hbm_burst_granule_bytes=_req_pos_int(raw.get("hbm_burst_granule_bytes", DEFAULT_HBM_BURST_GRANULE_BYTES), "memory_access.hbm_burst_granule_bytes"),
            hbm_scatter_row_open_bytes=_req_nonneg_int(raw.get("hbm_scatter_row_open_bytes", 0), "memory_access.hbm_scatter_row_open_bytes"),
        )

    def to_dict(self) -> JsonObject:
        return {
            "sector_bytes": self.sector_bytes,
            "burst_turn_penalty": [item.to_dict() for item in self.burst_turn_penalty],
            "l2_line_bytes": self.l2_line_bytes,
            "l2_sector_bytes": self.l2_sector_bytes,
            "hbm_burst_granule_bytes": self.hbm_burst_granule_bytes,
            "hbm_scatter_row_open_bytes": self.hbm_scatter_row_open_bytes,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "burst_turn_penalty": encode(self.burst_turn_penalty),
            "hbm_burst_granule_bytes": encode(self.hbm_burst_granule_bytes),
            "hbm_scatter_row_open_bytes": encode(self.hbm_scatter_row_open_bytes),
            "l2_line_bytes": encode(self.l2_line_bytes),
            "l2_sector_bytes": encode(self.l2_sector_bytes),
            "sector_bytes": encode(self.sector_bytes),
        }


def parse_subtile_waves(raw: JsonValue | Sequence[SubtileWaveSpec | JsonValue]) -> tuple[SubtileWaveSpec, ...]:
    """Parse and verify unique native_mode sub-tile wave declarations."""
    if raw is None or raw is JsonNull.NULL:
        return ()
    if not isinstance(raw, (tuple, list)):
        raise ModelingError("subtile_wave_sequence_required")
    specs = tuple(
        item if isinstance(item, SubtileWaveSpec) else
        SubtileWaveSpec.from_mapping(wire_mapping(item, "subtile_wave_mapping_required"))
        for item in raw
    )
    seen: set[str] = set()
    for spec in specs:
        if spec.native_mode in seen:
            raise ModelingError(f"subtile_wave_duplicate_native_mode:{spec.native_mode}")
        seen.add(spec.native_mode)
    return specs


def parse_dispatch_sync(raw: JsonValue | DispatchSyncSpec) -> Slot[DispatchSyncSpec]:
    """Parse an optional device dispatch declaration."""
    if isinstance(raw, DispatchSyncSpec):
        return Slot.of(raw)
    if is_wire_null(raw):
        return EMPTY_SLOT
    return Slot.of(DispatchSyncSpec.from_mapping(wire_mapping(raw, "dispatch_sync_mapping_required")))


def parse_memory_access(raw: JsonValue | MemoryAccessSpec) -> Slot[MemoryAccessSpec]:
    """Parse an optional device memory access declaration."""
    if isinstance(raw, MemoryAccessSpec):
        return Slot.of(raw)
    if is_wire_null(raw):
        return EMPTY_SLOT
    return Slot.of(MemoryAccessSpec.from_mapping(wire_mapping(raw, "memory_access_mapping_required")))


def validate_hbm_rw_alpha(value: JsonValue) -> float:
    """Validate the measured HBM turnaround multiplier."""
    alpha = _req_nonneg_float(value, "hbm_rw_alpha")
    if alpha > MAX_HBM_RW_ALPHA:
        raise ModelingError(f"hbm_rw_alpha_out_of_range:{alpha}")
    return alpha


def machine_device_defaults(raw: Mapping[str, JsonValue]) -> JsonObject:
    """Extract common device supply; rank/node/package remain placement fields."""
    fields = {
        *_MAP_FIELDS, *_ARCH_FIELDS, "service_modes", "compute_arch",
        "physical_mechanisms", *_RATE_FIELDS, *_DATAPATH_DEVICE_FIELDS,
        "memory_bytes", "hbm_gib", "hbm_bytes", "cube_flops_per_s", "compute_peak_aliases",
        "compute_units", "aic_count", "aiv_count", "launch_us",
        *(pool + "_bytes" for pool in _POOLS),
    }
    return {key: value for key, value in raw.items() if key in fields}


def _record_field(raw: Mapping[str, JsonValue], name: str) -> JsonObject:
    return wire_mapping(raw.get(name, {}), f"device_{name}_requires_mapping")


def _normalize(raw: Mapping[str, JsonValue]) -> JsonObject:
    data = dict(raw)
    if "architecture" in data:
        architecture = data.pop("architecture")
        if not is_wire_null(architecture):
            data["arch_family"] = architecture
    rates: JsonObject = {}
    for field_name, roles in _RATE_FIELDS.items():
        if field_name in data:
            value = data.pop(field_name)
            rates.update((role, value) for role in roles)
    explicit = _record_field(data, "rates")
    rates.update((_RATE_ALIASES[key], value) for key, value in explicit.items()
                 if key in _RATE_ALIASES)
    rates.update((key, value) for key, value in explicit.items()
                 if key not in _RATE_ALIASES)
    if rates or "rates" in data:
        data["rates"] = rates

    if "cube_flops_per_s" in data:
        value = data.pop("cube_flops_per_s")
        data["compute_peaks"] = {
            "bf16": value, "fp16": value, **_record_field(data, "compute_peaks"),
        }
    memory: JsonObject = {}
    if "hbm_gib" in data:
        memory["memory_bytes"] = wire_number(data.pop("hbm_gib"), "hbm_gib_invalid") * BYTES_PER_GIB
    if "hbm_bytes" in data:
        memory["memory_bytes"] = data.pop("hbm_bytes")
    data = {**memory, **data}
    if "aic_count" in data:
        count = data.pop("aic_count")
        data.setdefault("compute_units", count)
    if "num_cores" in data or "cores" in data:
        count = data.pop("num_cores", JsonNull.NULL)
        cores = data.pop("cores", JsonNull.NULL)
        count = cores if is_wire_null(count) else count
        if not is_wire_null(count):
            data.setdefault("compute_units", count)
    if "aiv_count" in data:
        count = data.pop("aiv_count")
        data["resource_units"] = {"vector": count, **_record_field(data, "resource_units")}
    buffers = {pool: data.pop(pool + "_bytes")
               for pool in _POOLS if pool + "_bytes" in data}
    if buffers:
        data["buffers"] = {**buffers, **_record_field(data, "buffers")}
    return data


def _normalize_l2(data: JsonObject, inherited_buffers: JsonObject) -> None:
    buffers = _record_field(data, "buffers")
    raw = data.get("physical_mechanisms", JsonNull.NULL)
    mechanisms = {} if is_wire_null(raw) else wire_mapping(raw, "device_physical_mechanisms_requires_mapping")
    hierarchy = wire_mapping(mechanisms.get("memory_hierarchy", {}),
                             "device_physical_mechanisms_sections_require_mapping")
    if "l2" not in buffers and "l2_capacity_bytes" not in hierarchy:
        return
    capacity = hierarchy.get("l2_capacity_bytes", buffers.get("l2", JsonNull.NULL))
    if "l2" in buffers and buffers["l2"] != capacity:
        raise ModelingError("device_l2_capacity_conflict")
    if (not is_wire_null(capacity) and capacity) or "l2" in buffers or "l2" in inherited_buffers:
        data["buffers"] = {**buffers, "l2": capacity}
    data["physical_mechanisms"] = {
        **mechanisms, "memory_hierarchy": {**hierarchy, "l2_capacity_bytes": capacity},
    }


def _deep_merge(base: JsonValue, patch: Mapping[str, JsonValue]) -> JsonObject:
    """Merge nested mappings recursively; lists and scalars replace."""
    result = dict(base) if isinstance(base, dict) else {}
    for key, value in dict(patch).items():
        previous = result.get(key)
        result[key] = (_deep_merge(previous, value)
                       if isinstance(previous, dict) and isinstance(value, dict)
                       else value)
    return result


def _merge_physical_mechanisms(base: JsonValue, declared: JsonValue) -> JsonValue:
    """Merge one typed-mechanism patch section-wise over the inherited record."""
    if not isinstance(declared, dict):
        return declared
    inherited = base if isinstance(base, dict) else {}
    merged = dict(inherited)
    for section in _PHYSICAL_MECHANISM_SECTIONS:
        if section not in declared:
            continue
        patch = declared[section]
        if is_wire_null(patch):
            merged[section] = patch
        elif section == "matrix":
            merged[section] = _merge_matrix(inherited.get(section, JsonNull.NULL), patch)
        else:
            merged[section] = _deep_merge(inherited.get(section, {}),
                                          wire_mapping(patch, f"device_{section}_requires_mapping"))
    for key, value in declared.items():
        if key not in _PHYSICAL_MECHANISM_SECTIONS:
            merged[key] = value
    return merged


def _merge_matrix(inherited: JsonValue, declared: JsonValue) -> JsonValue:
    """Merge matrix fields, replacing the dtype schedule as one declaration."""
    if not isinstance(declared, dict):
        return declared
    merged = dict(inherited) if isinstance(inherited, dict) else {}
    for key, value in declared.items():
        if key == "micro_tiles_by_dtype" and isinstance(value, dict):
            merged[key] = dict(value)
        else:
            merged[key] = value
    return merged


def _merge_service_modes(base: JsonObject, declared: JsonValue, ratios: Mapping[str, float]) -> JsonObject:
    """Keep inherited mode/base supply ratios under explicit rate overrides."""
    merged: JsonObject = {}
    for name, value in base.items():
        mode = wire_mapping(value, f"device_service_mode_invalid:{name}")
        resource = mode.get("resource", JsonNull.NULL)
        if "rate" in mode and isinstance(resource, str) and resource in ratios:
            rate = wire_number(mode["rate"], f"device_service_rate_invalid:{name}")
            mode = {**mode, "rate": rate * ratios[resource]}
        merged[name] = dict(mode)
    if not is_wire_null(declared):
        for name, mode_patch in wire_mapping(declared, "device_service_modes_requires_mapping").items():
            merged[name] = {
                **_record_field(merged, name),
                **wire_mapping(mode_patch, f"device_service_mode_invalid:{name}"),
            }
    return merged


def _update_cacheline_supply(device: JsonObject) -> None:
    """Redistribute the inherited HBM line service when its bus or owner count changes."""
    arch = _record_field(device, "compute_arch")
    services = _record_field(arch, "instruction_services")
    service = _record_field(services, HBM_CACHELINE_SERVICE)
    if "per_owner_rate" not in service:
        return
    axis = _req_nonempty_str(service["owner_axis"], "instruction_service.owner_axis")
    units = _record_field(device, "resource_units")
    owners = _req_pos_int(units.get(axis, device.get("compute_units", 1)), "resource_units")
    rate = wire_number(_record_field(device, "rates")["hbm"], "device_hbm_rate_invalid")
    device["compute_arch"] = {**arch, "instruction_services": {
        **services, HBM_CACHELINE_SERVICE: {
            **service, "per_owner_rate": rate / (HBM_CACHELINE_BYTES * owners),
        },
    }}


def _scale_units(
    units: JsonObject, aic_scale: float, aiv_scale: float,
    aic_units: frozenset[str], aiv_units: frozenset[str],
) -> JsonObject:
    result = dict(units)
    for name, value in units.items():
        if name in aic_units:
            result[name] = max(1, round(wire_integer(value, name) * aic_scale))
        elif name in aiv_units:
            result[name] = max(1, round(wire_integer(value, name) * aiv_scale))
    return result


def _scale_owner_units(units: JsonObject, s_c: float, s_v: float) -> JsonObject:
    return _scale_units(units, s_c, s_v, AIC_OWNER_UNITS, AIV_OWNER_UNITS)


def _scale_buffer_units(units: JsonObject, s_c: float, s_v: float) -> JsonObject:
    return _scale_units(units, s_c, s_v, AIC_BUFFER_UNITS, AIV_BUFFER_UNITS)


def _scale_rates(rates: JsonObject, s_c: float, s_v: float) -> JsonObject:
    result = dict(rates)
    for name, value in rates.items():
        if name in AIC_RATE_KEYS:
            result[name] = wire_number(value, name) * s_c
        elif name in AIV_RATE_KEYS:
            result[name] = wire_number(value, name) * s_v
    return result


def scale_explicit_placement_device(
    data: JsonObject, explicit_decl: Mapping[str, JsonValue],
    new_aic: int, rec_base_aic: int, rec_base_aiv: int,
) -> None:
    """Scale inherited die supplies by owner count and retain explicit overrides."""
    s_c = new_aic / rec_base_aic
    units = _record_field(data, "resource_units")
    s_v = wire_integer(units.get("vector", rec_base_aiv), "vector") / rec_base_aiv
    if s_c == s_v == 1.0:
        return
    peaks: JsonObject = {
        name: wire_number(value, name) * s_c
        for name, value in _record_field(data, "compute_peaks").items()
    }
    data["compute_peaks"] = peaks | _record_field(explicit_decl, "compute_peaks")
    data["resource_units"] = (
        _scale_owner_units(units, s_c, s_v)
        | _record_field(explicit_decl, "resource_units")
    )
    data["buffer_units"] = (
        _scale_buffer_units(_record_field(data, "buffer_units"), s_c, s_v)
        | _record_field(explicit_decl, "buffer_units")
    )
    explicit_rates = _record_field(explicit_decl, "rates")
    rates = _scale_rates(_record_field(data, "rates"), s_c, s_v) | explicit_rates
    if "mte2" in rates and "mte2" not in explicit_rates:
        if "mte2_aic" in rates and "mte2_aiv" in rates:
            rates["mte2"] = min(wire_number(rates["mte2_aic"], "mte2_aic"),
                                wire_number(rates["mte2_aiv"], "mte2_aiv"))
        else:
            rates["mte2"] = wire_number(rates["mte2"], "mte2") * min(s_c, s_v)
    data["rates"] = rates
    explicit_modes = _record_field(explicit_decl, "service_modes")
    for name, raw_mode in _record_field(data, "service_modes").items():
        mode = wire_mapping(raw_mode, f"device_service_mode_invalid:{name}")
        resource = _req_nonempty_str(mode["resource"], f"device_service_resource_invalid:{name}")
        if (name in DRAM_BOUND_MODES or resource in explicit_rates
                or "rate" in _record_field(explicit_modes, name)):
            continue
        if resource in AIC_RATE_KEYS:
            mode["rate"] = wire_number(mode["rate"], name) * s_c
        elif resource in AIV_RATE_KEYS:
            mode["rate"] = wire_number(mode["rate"], name) * s_v
    explicit_services = _record_field(_record_field(explicit_decl, "compute_arch"), "instruction_services")
    if HBM_CACHELINE_SERVICE not in explicit_services:
        _update_cacheline_supply(data)


def merge_device_inputs(*declarations: Mapping[str, JsonValue]) -> JsonObject:
    """Canonicalize each layer before later aliases override earlier defaults."""
    result: JsonObject = {}
    for raw in declarations:
        data = _normalize(raw)
        _normalize_l2(data, _record_field(result, "buffers"))
        resync_cacheline = (
            ("hbm" in _record_field(data, "rates") or "resource_units" in data or "compute_units" in data)
            and HBM_CACHELINE_SERVICE not in _record_field(_record_field(data, "compute_arch"), "instruction_services")
        )
        changed_preset = False
        if "compute_arch" in data:
            previous_arch = _record_field(result, "compute_arch")
            current_arch = _record_field(data, "compute_arch")
            changed_preset = bool(current_arch.get("preset")
                                  and previous_arch.get("preset")
                                  and current_arch["preset"]
                                  != previous_arch["preset"])
            base = {} if changed_preset else previous_arch
            merged_arch = {**base, **current_arch}
            for field_name in _CAPABILITY_MAP_FIELDS:
                if field_name in base and field_name in current_arch:
                    merged_arch[field_name] = {**_record_field(base, field_name), **_record_field(current_arch, field_name)}
                elif field_name in base and field_name not in current_arch:
                    merged_arch[field_name] = base[field_name]
            data["compute_arch"] = merged_arch
        inherited_mechanisms = result.get("physical_mechanisms", JsonNull.NULL)
        if changed_preset and isinstance(inherited_mechanisms, dict):
            inherited = {key: value for key, value in inherited_mechanisms.items() if key != "matrix"}
            result["physical_mechanisms"] = inherited
        if (
            "physical_mechanisms" in data and is_wire_null(data["physical_mechanisms"])
            and not is_wire_null(inherited_mechanisms)
        ):
            data.pop("physical_mechanisms")
        for field_name in ("dispatch_sync", "memory_access"):
            patch = data.get(field_name, JsonNull.NULL)
            base_field = result.get(field_name, JsonNull.NULL)
            if isinstance(patch, dict) and isinstance(base_field, dict):
                data[field_name] = _deep_merge(base_field, patch)
        previous = _record_field(result, "rates")
        ratios = {}
        for role, new_rate in _record_field(data, "rates").items():
            old_rate = previous.get(role)
            if (isinstance(old_rate, (int, float)) and isinstance(new_rate, (int, float))
                    and not isinstance(old_rate, bool) and not isinstance(new_rate, bool)
                    and old_rate > 0 and new_rate > 0):
                ratios[role] = new_rate / old_rate
        if ratios or "service_modes" in data:
            data["service_modes"] = _merge_service_modes(
                _record_field(result, "service_modes"), data.get("service_modes", JsonNull.NULL), ratios)
        for field_name in _MAP_FIELDS:
            if field_name in data:
                base_records = _record_field(result, field_name)
                patch_records = _record_field(data, field_name)
                if field_name == "store_queues":
                    data[field_name] = {**base_records, **{
                        name: {**_record_field(base_records, name), **_record_field(patch_records, name)}
                        for name in patch_records}}
                else:
                    data[field_name] = {**base_records, **patch_records}
        if "physical_mechanisms" in data:
            data["physical_mechanisms"] = _merge_physical_mechanisms(
                result.get("physical_mechanisms", JsonNull.NULL), data["physical_mechanisms"])
        result.update(data)
        if resync_cacheline:
            _update_cacheline_supply(result)
    return result


def resolve_device_placements(
    records: Sequence[JsonValue], count: int, ranks_per_node: int, dies_per_package: int,
) -> tuple[Placement, ...]:
    """Resolve one ``(rank, node, package)`` fact for every placement index."""
    records = list(records or ())
    width = max(1, int(ranks_per_node))
    per_package = max(1, int(dies_per_package))
    packages_per_node = max(1, math.ceil(width / per_package))
    next_package: dict[int, int] = {}
    occupancy: dict[tuple[int, int], int] = {}
    slots: list[tuple[int, int, Slot[int]]] = []
    for index in range(int(count)):
        item = records[index] if index < len(records) else JsonNull.NULL
        record = item if isinstance(item, dict) else {}
        rank = wire_integer(record.get("rank", index), "device_rank_invalid")
        node = wire_integer(record.get("node", index // width), "device_node_invalid")
        next_package.setdefault(node, len(next_package) * packages_per_node)
        declared = decode_slot(record.get("package", JsonNull.NULL), wire_integer, "device_package_invalid")
        if declared.present:
            package = declared.value
            key = (node, package)
            occupancy[key] = occupancy.get(key, 0) + 1
            if occupancy[key] > per_package:
                raise ModelingError(f"package_die_limit_exceeded:{node}:{package}")
        slots.append((rank, node, declared))
    placements = []
    for rank, node, declared in slots:
        if declared.present:
            package = declared.value
        else:
            package = next_package[node]
            while occupancy.get((node, package), 0) == per_package:
                package += 1
            next_package[node] = package
            key = (node, package)
            occupancy[key] = occupancy.get(key, 0) + 1
        placements.append((rank, node, package))
    return tuple(placements)


def placement_package_groups(placements: Sequence[Placement]) -> list[tuple[int, list[int]]]:
    """Actual rank groups sharing one ``(node, package)``."""
    groups: list[tuple[int, list[int]]] = []
    positions: dict[tuple[int, int], int] = {}
    for first, (rank, node, package) in enumerate(placements):
        key = (node, package)
        if key not in positions:
            positions[key] = len(groups)
            groups.append((first, []))
        groups[positions[key]][1].append(rank)
    return [(first, members) for first, members in groups]


def placement_node_groups(
    placements: Sequence[Placement], width: Slot[int] = EMPTY_SLOT,
) -> list[tuple[int, list[int]]]:
    """Actual ranks per node, optionally chunked into structural tiers."""
    nodes: dict[int, list[tuple[int, int]]] = {}
    groups: list[tuple[int, list[int]]] = []
    for first, (rank, node, _package) in enumerate(placements):
        nodes.setdefault(node, []).append((first, rank))
    for members in nodes.values():
        step = max(1, width.value) if width.present else len(members)
        for start in range(0, len(members), step):
            chunk = members[start:start + step]
            groups.append((chunk[0][0], [rank for _, rank in chunk]))
    return groups


def placement_node_order(placements: Sequence[Placement]) -> list[tuple[int, int]]:
    """``(index, rank)`` pairs grouped by node, preserving explicit rank order."""
    ordered: list[list[tuple[int, int]]] = []
    nodes: dict[int, int] = {}
    for first, (rank, node, _package) in enumerate(placements):
        if node not in nodes:
            nodes[node] = len(ordered)
            ordered.append([])
        ordered[nodes[node]].append((first, rank))
    return [item for group in ordered for item in group]


def placement_node_order_groups(
    placements: Sequence[Placement], size: Slot[int] = EMPTY_SLOT,
) -> list[tuple[int, list[int]]]:
    """Actual ranks grouped by node, optionally chunked into SuperPod domains."""
    ordered = placement_node_order(placements)
    if not size.present:
        return [(0, [rank for _, rank in ordered])] if ordered else []
    return [(ordered[start][0], [rank for _, rank in ordered[start:start + size.value]])
            for start in range(0, len(ordered), size.value)]


def resolve_same_pod_latency(
    raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue],
    declared: Mapping[str, set[str]], fallback: float,
) -> float:
    """Latency precedence independent of the same-pod bandwidth declaration."""
    if {"latency_us", "alpha_us"} & declared.get("d2d_inter_node", set()):
        return fallback
    for source in (raw, preset):
        for key in ("superpod_latency_us", "inter_node_latency_us"):
            if not is_wire_null(source.get(key, JsonNull.NULL)):
                return _positive_float(source[key], f"{key}_invalid", allow_zero=True)
    return fallback


def resolve_same_pod_tier(
    combined: Mapping[str, JsonValue], raw: Mapping[str, JsonValue],
    preset: Mapping[str, JsonValue], declared: Mapping[str, set[str]], explicit: bool,
    caller_overrides_bandwidth: bool, inter_tier: tuple[float, float, float], inter_latency: float,
) -> tuple[float, float, float, float]:
    """Same-pod peak/util/capacity/latency, independent of any link cut."""
    peak, util, effective = inter_tier
    if not explicit:
        if not is_wire_null(raw.get("superpod_bw_gbps", JsonNull.NULL)):
            peak = _positive_float(raw["superpod_bw_gbps"],
                                   "superpod_bw_gbps_invalid", allow_zero=True)
            effective = peak * util
        elif (not caller_overrides_bandwidth
              and not is_wire_null(combined.get("superpod_bw_gbps", JsonNull.NULL))):
            peak = _positive_float(combined["superpod_bw_gbps"],
                                   "superpod_bw_gbps_invalid", allow_zero=True)
            effective = peak * util
    return (peak, util, effective,
            resolve_same_pod_latency(raw, preset, declared, inter_latency))


__all__ = [
    "ASCEND_SECTOR_BYTES",
    "BYTES_PER_GIB",
    "DispatchSyncSpec",
    "MemoryAccessBurstPenalty",
    "MemoryAccessSpec",
    "STARS_RELEASE_POLICIES",
    "StarsSpec",
    "SubtileWaveSpec",
    "_deep_merge",
    "machine_device_defaults",
    "merge_device_inputs",
    "parse_dispatch_sync",
    "parse_memory_access",
    "parse_subtile_waves",
    "placement_node_groups",
    "placement_node_order",
    "placement_node_order_groups",
    "placement_package_groups",
    "resolve_device_placements",
    "resolve_same_pod_latency",
    "resolve_same_pod_tier",
    "validate_hbm_rw_alpha",
]
