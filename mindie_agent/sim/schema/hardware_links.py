# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Link, protocol-band and transfer-channel schema helpers for ``Hardware``.

[Role] Parse, validate and serialize physical interconnect ``Link`` records,
  piecewise ``CollectiveBandSpec`` tables, machine bandwidth/latency overrides,
  transfer-channel projections, and collective startup protocol maps.
[Invariants] A link's effective capacity is always ``peak_capacity * bw_utilization``.
  Serialized links omit optional utilization/rail/band/scope keys at default values
  so historical calibration identities remain byte-for-byte stable. Explicit link
  scopes are validated against ``VALID_LINK_SCOPES``; piecewise protocol bands
  under a fixed selector are mutually exclusive over ``[payload_min_inclusive,
  payload_max_exclusive)``.
[Timeouts & Locks] Pure in-memory metadata validation; no I/O, driver calls, or locks.
[Side-Effect Policy] Returns immutable ``Link`` and ``CollectiveBandSpec`` records.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .common import ModelingError, _positive_float, _unknown
from .device_input import Placement, placement_node_groups, placement_package_groups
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

RailId: TypeAlias = int | str

GBPS_TO_BYTES_PER_MS = 1_000_000.0
BYTES_PER_S_TO_BYTES_PER_MS = 1.0 / 1000.0

VALID_LINK_SCOPES = frozenset({"package", "node", "cross_node", "host"})
VALID_BAND_STARTUP_SCOPES = frozenset({"collective", "phase", "hop"})
DEFAULT_SHORT_FINAL_FRAME_POLICY = "exact_plus_header"
VALID_SHORT_FINAL_FRAME_POLICIES = frozenset({"exact_plus_header", "pad_full_frame"})

_NETWORK_OVERRIDE_CHANNELS = {
    "inter_node": frozenset({"d2d_inter_node", "inter_node"}),
    "intra_node": frozenset({"d2d_intra_node", "intra_node"}),
    "intra_package": frozenset({"d2d_intra_package", "intra_package"}),
}
_NETWORK_OVERRIDE_SUFFIXES = ("bw_gbps", "bw_bytes_per_s", "bw_util", "latency_us")
_PRESERVED_TOPOLOGY_KEYS = (
    "intra_bw_4p_gbps", "intra_bw_8p_gbps", "superpod_size", "max_dies",
    "superpod_bw_gbps", "inter_pod_bw_gbps", "superpod_latency_us",
    "inter_pod_latency_us", "topology_preset", "physical_ranks_per_node",
    "ranks_per_node_explicit",
)
_BAND_WILDCARDS = frozenset({"*", "any", "all"})
_BAND_STACK_WILDCARDS = frozenset({"*", "default"})

COLLECTIVE_PROTOCOL_KEYS = frozenset({"alltoall", "alltoallv"})
COLLECTIVE_PROTOCOL_VALUES = frozenset({"ring", "log2", "concurrent"})
UNCALIBRATED_SKU_WARNING = "uncalibrated_physics_scaled_sku"


def _band_pos_int(value: JsonValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"collective_band_invalid:{name}:{value}")
    return int(value)


def _band_nonneg_int(value: JsonValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"collective_band_invalid:{name}:{value}")
    return int(value)


def _band_str(value: JsonValue, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(f"collective_band_invalid:{name}:{value}")
    return value.strip()


@dataclass(frozen=True, slots=True)
class CollectiveBandSpec:
    """Piecewise HCCL collective protocol/framing/startup band specification."""

    collective: str
    stack_id: str
    topology_scope: str
    group_min: int
    group_max: int
    expansion_mode: str
    payload_min_inclusive: int
    payload_max_exclusive: Slot[int]
    algorithm: str
    protocol: str
    startup_scope: str
    startup_us: float
    payload_bytes_per_frame: int
    wire_bytes_per_frame: int
    credit_bytes: int
    evidence_id: str
    short_final_frame_policy: str = DEFAULT_SHORT_FINAL_FRAME_POLICY

    def __post_init__(self) -> None:
        if self.topology_scope not in VALID_LINK_SCOPES and self.topology_scope != "any":
            raise ModelingError(f"collective_band_topology_scope_unknown:{self.topology_scope}")
        gmin = _band_pos_int(self.group_min, "group_min")
        gmax = _band_pos_int(self.group_max, "group_max")
        if gmax < gmin:
            raise ModelingError(f"collective_band_group_range_invalid:{gmin}:{gmax}")
        pmin = _band_nonneg_int(self.payload_min_inclusive, "payload_min_inclusive")
        if self.payload_max_exclusive.present:
            pmax = _band_pos_int(self.payload_max_exclusive.value, "payload_max_exclusive")
            if pmax <= pmin:
                raise ModelingError(f"collective_band_payload_range_invalid:{pmin}:{pmax}")
        if self.startup_scope not in VALID_BAND_STARTUP_SCOPES:
            raise ModelingError(f"collective_band_startup_scope_unknown:{self.startup_scope}")
        _positive_float(self.startup_us, "collective_band_startup_invalid", allow_zero=True)
        pframe = _band_pos_int(self.payload_bytes_per_frame, "payload_bytes_per_frame")
        wframe = _band_pos_int(self.wire_bytes_per_frame, "wire_bytes_per_frame")
        if wframe < pframe:
            raise ModelingError(f"collective_band_wire_frame_smaller_than_payload:{wframe}<{pframe}")
        _band_nonneg_int(self.credit_bytes, "credit_bytes")
        if self.short_final_frame_policy not in VALID_SHORT_FINAL_FRAME_POLICIES:
            raise ModelingError(f"collective_band_short_final_frame_policy_invalid:{self.short_final_frame_policy}")
        _band_str(self.collective, "collective")
        _band_str(self.stack_id, "stack_id")
        _band_str(self.expansion_mode, "expansion_mode")
        _band_str(self.algorithm, "algorithm")
        _band_str(self.protocol, "protocol")
        _band_str(self.evidence_id, "evidence_id")

    @property
    def selector_key(self) -> tuple[str, str, str, int, int, str]:
        return (
            self.collective, self.stack_id, self.topology_scope,
            self.group_min, self.group_max, self.expansion_mode,
        )

    def matches_payload(self, api_bytes_per_rank: int) -> bool:
        if api_bytes_per_rank < self.payload_min_inclusive:
            return False
        return not (self.payload_max_exclusive.present and api_bytes_per_rank >= self.payload_max_exclusive.value)

    def wire_bytes_for(self, payload_bytes: float) -> tuple[float, int]:
        """Frame ``payload_bytes`` into exact protocol frames and wire bytes."""
        if type(payload_bytes) is int:
            if payload_bytes <= 0:
                return 0.0, 0
            frames = (payload_bytes + self.payload_bytes_per_frame - 1) // self.payload_bytes_per_frame
            if self.short_final_frame_policy == "pad_full_frame":
                return float(frames * self.wire_bytes_per_frame), frames
            header_per_frame = self.wire_bytes_per_frame - self.payload_bytes_per_frame
            return float(payload_bytes + frames * header_per_frame), frames
        payload = float(payload_bytes)
        if payload <= 0.0:
            return 0.0, 0
        if payload.is_integer():
            exact = int(payload)
            frames = (exact + self.payload_bytes_per_frame - 1) // self.payload_bytes_per_frame
        else:
            frames = max(1, math.ceil(payload / float(self.payload_bytes_per_frame) - 1e-12))
        if self.short_final_frame_policy == "pad_full_frame":
            return float(frames * self.wire_bytes_per_frame), frames
        header_per_frame = self.wire_bytes_per_frame - self.payload_bytes_per_frame
        return float(payload + frames * header_per_frame), frames

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> CollectiveBandSpec:
        if not isinstance(raw, Mapping):
            raise ModelingError("collective_band_mapping_required")
        collective = _band_str(raw.get("collective", "all"), "collective").lower()
        stack = _band_str(raw.get("stack_id", "default"), "stack_id")
        scope = _band_str(raw.get("topology_scope", "any"), "topology_scope").lower()
        expansion = _band_str(raw.get("expansion_mode", "*"), "expansion_mode").lower()
        return cls(
            collective="all" if collective in _BAND_WILDCARDS else collective,
            stack_id="default" if stack.lower() in _BAND_STACK_WILDCARDS else stack,
            topology_scope="any" if scope in _BAND_WILDCARDS else scope,
            group_min=_band_pos_int(raw.get("group_min", 2), "group_min"),
            group_max=_band_pos_int(raw.get("group_max", 1024), "group_max"),
            expansion_mode="*" if expansion in _BAND_WILDCARDS else expansion,
            payload_min_inclusive=_band_nonneg_int(raw.get("payload_min_inclusive", 0), "payload_min_inclusive"),
            payload_max_exclusive=decode_slot(raw.get("payload_max_exclusive", JsonNull.NULL), _band_pos_int, "payload_max_exclusive"),
            algorithm=_band_str(raw.get("algorithm", "ring"), "algorithm").lower(),
            protocol=_band_str(raw.get("protocol", "standard"), "protocol"),
            startup_scope=_band_str(raw.get("startup_scope", "collective"), "startup_scope").lower(),
            startup_us=_positive_float(raw.get("startup_us", 0.0), "collective_band_startup_invalid", allow_zero=True),
            payload_bytes_per_frame=_band_pos_int(raw.get("payload_bytes_per_frame", 1024), "payload_bytes_per_frame"),
            wire_bytes_per_frame=_band_pos_int(raw.get("wire_bytes_per_frame", 1024), "wire_bytes_per_frame"),
            credit_bytes=_band_nonneg_int(raw.get("credit_bytes", 0), "credit_bytes"),
            evidence_id=_band_str(raw.get("evidence_id", "undeclared"), "evidence_id"),
            short_final_frame_policy=_band_str(raw.get("short_final_frame_policy", DEFAULT_SHORT_FINAL_FRAME_POLICY), "short_final_frame_policy").lower(),
        )

    def to_dict(self) -> JsonObject:
        result: JsonObject = {
            "collective": self.collective,
            "stack_id": self.stack_id,
            "topology_scope": self.topology_scope,
            "group_min": self.group_min,
            "group_max": self.group_max,
            "expansion_mode": self.expansion_mode,
            "payload_min_inclusive": self.payload_min_inclusive,
            "payload_max_exclusive": slot_wire_value(self.payload_max_exclusive),
            "algorithm": self.algorithm,
            "protocol": self.protocol,
            "startup_scope": self.startup_scope,
            "startup_us": self.startup_us,
            "payload_bytes_per_frame": self.payload_bytes_per_frame,
            "wire_bytes_per_frame": self.wire_bytes_per_frame,
            "credit_bytes": self.credit_bytes,
            "evidence_id": self.evidence_id,
        }
        if self.short_final_frame_policy != DEFAULT_SHORT_FINAL_FRAME_POLICY:
            result["short_final_frame_policy"] = self.short_final_frame_policy
        return result

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "algorithm": encode(self.algorithm),
            "collective": encode(self.collective),
            "credit_bytes": encode(self.credit_bytes),
            "evidence_id": encode(self.evidence_id),
            "expansion_mode": encode(self.expansion_mode),
            "group_max": encode(self.group_max),
            "group_min": encode(self.group_min),
            "payload_bytes_per_frame": encode(self.payload_bytes_per_frame),
            "payload_max_exclusive": encode(self.payload_max_exclusive),
            "payload_min_inclusive": encode(self.payload_min_inclusive),
            "protocol": encode(self.protocol),
            "short_final_frame_policy": encode(self.short_final_frame_policy),
            "stack_id": encode(self.stack_id),
            "startup_scope": encode(self.startup_scope),
            "startup_us": encode(self.startup_us),
            "topology_scope": encode(self.topology_scope),
            "wire_bytes_per_frame": encode(self.wire_bytes_per_frame),
        }


def validate_protocol_bands(bands: Sequence[CollectiveBandSpec]) -> tuple[CollectiveBandSpec, ...]:
    """Validate that piecewise payload intervals under each selector are disjoint."""
    grouped: dict[tuple[str, str, str, int, int, str], list[CollectiveBandSpec]] = {}
    parsed = tuple(bands)
    for band in parsed:
        grouped.setdefault(band.selector_key, []).append(band)
    for key, items in grouped.items():
        ordered = sorted(items, key=_payload_minimum)
        for left, right in zip(ordered[:-1], ordered[1:], strict=True):
            if not left.payload_max_exclusive.present or right.payload_min_inclusive < left.payload_max_exclusive.value:
                raise ModelingError(
                    f"collective_band_payload_intervals_overlap:{key[0]}:"
                    f"{left.payload_min_inclusive}:{left.payload_max_exclusive}:"
                    f"{right.payload_min_inclusive}"
                )
    return parsed


def _payload_minimum(band: CollectiveBandSpec) -> int:
    return band.payload_min_inclusive


def normalize_link_scope(scope: JsonValue, name: str = "") -> str:
    """Validate and normalize a declared link/channel scope."""
    normalized = str(scope).strip().lower()
    if normalized not in VALID_LINK_SCOPES:
        prefix = f"{name}:" if name else ""
        raise ModelingError(f"link_scope_unknown:{prefix}{scope}")
    return normalized


def disjoint_destination_rank_offset(source_ranks: Sequence[int], destination_ranks: Sequence[int]) -> int:
    """Shift role-local destination ranks above source ranks when they collide."""
    if set(source_ranks).isdisjoint(destination_ranks):
        return 0
    return max(source_ranks) + 1 - min(destination_ranks)


def parse_collective_bands(
    raw: JsonValue | Sequence[CollectiveBandSpec | JsonValue],
) -> tuple[CollectiveBandSpec, ...]:
    """Decode and validate a sequence of collective band records."""
    if raw is None or raw is JsonNull.NULL:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ModelingError("collective_bands_sequence_required")
    return validate_protocol_bands(tuple(
        item if isinstance(item, CollectiveBandSpec) else
        CollectiveBandSpec.from_mapping(wire_mapping(item, "collective_band_mapping_required"))
        for item in raw
    ))


def _link_int(value: JsonValue, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ModelingError(label)
    return value


def _link_text(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(label)
    return value


def _rail_id(value: JsonValue, label: str) -> RailId:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise ModelingError(f"{label}:{value!r}")


def parse_rail_id(value: JsonValue) -> Slot[RailId]:
    """Decode an optionally specified transport rail."""
    return decode_slot(value, _rail_id, "transport_rail_id_invalid")


def _rank_items(value: JsonValue, label: str) -> tuple[tuple[JsonValue, JsonValue], ...]:
    if isinstance(value, dict):
        return tuple(value.items())
    items: list[tuple[JsonValue, JsonValue]] = []
    for item in wire_array(value, label):
        if not isinstance(item, list) or len(item) != 2:
            raise ModelingError(label)
        items.append((item[0], item[1]))
    return tuple(items)


@dataclass(frozen=True, slots=True)
class Link:
    name: str
    capacity_bytes_per_ms: float
    members: tuple[int, ...]
    latency_us: float = 0
    channel: str = "fabric"
    semantics: str = "shared"
    transaction_bytes: Slot[int] = EMPTY_SLOT
    alignment_bytes: int = 1
    protocol_overhead_bytes: int = 0
    switch_hops: int = 0
    switch_hop_latency_us: Slot[float] = EMPTY_SLOT
    switch_capacity_bytes_per_ms: Slot[float] = EMPTY_SLOT
    bw_utilization: float = 1.0
    peak_capacity_bytes_per_ms: Slot[float] = EMPTY_SLOT
    endpoint_rates: tuple[tuple[int, float], ...] = ()
    scope: Slot[str] = EMPTY_SLOT
    rail_id: RailId = 0
    switch_id: str = ""
    root_complex_id: str = ""
    endpoint_ids: tuple[tuple[int, str], ...] = ()
    protocol_bands: tuple[CollectiveBandSpec, ...] = ()
    protocol: str = ""

    def __post_init__(self) -> None:
        for field_name, value, minimum in (
            ("alignment_bytes", self.alignment_bytes, 1),
            ("protocol_overhead_bytes", self.protocol_overhead_bytes, 0),
        ):
            if _link_int(value, f"link_{field_name}_invalid:{self.name}") < minimum:
                raise ModelingError(f"link_{field_name}_invalid:{self.name}")
        if self.transaction_bytes.present:
            if _link_int(self.transaction_bytes.value, f"link_transaction_bytes_invalid:{self.name}") < 1:
                raise ModelingError(f"link_transaction_bytes_invalid:{self.name}")
        elif self.alignment_bytes != 1 or self.protocol_overhead_bytes:
            raise ModelingError(f"link_framing_requires_transaction_bytes:{self.name}")
        if (not isinstance(self.switch_hops, int) or isinstance(self.switch_hops, bool)
                or self.switch_hops < 0):
            raise ModelingError(f"link_switch_latency_invalid:{self.name}")
        if self.switch_hop_latency_us.present:
            _positive_float(self.switch_hop_latency_us.value, f"link_switch_latency_invalid:{self.name}",
                            allow_zero=True)
        if self.switch_capacity_bytes_per_ms.present:
            _positive_float(self.switch_capacity_bytes_per_ms.value, f"link_switch_capacity_invalid:{self.name}")
        if _positive_float(self.bw_utilization, f"link_bw_utilization_invalid:{self.name}") > 1.0:
            raise ModelingError("link_bw_utilization_exceeds_unity")
        _positive_float(self.capacity_bytes_per_ms, f"link_rate_invalid:{self.name}")
        if self.peak_capacity_bytes_per_ms.present:
            peak = _positive_float(self.peak_capacity_bytes_per_ms.value, f"link_peak_capacity_invalid:{self.name}")
            if self.capacity_bytes_per_ms > peak:
                raise ModelingError(f"link_effective_capacity_exceeds_peak:{self.name}")
        if self.scope.present and self.scope.value not in VALID_LINK_SCOPES:
            raise ModelingError(f"link_scope_unknown:{self.name}:{self.scope.value}")
        _rail_id(self.rail_id, f"link_rail_id_invalid:{self.name}")
        seen = set()
        for rank, rate in self.endpoint_rates:
            if (isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
                    or rank in seen):
                raise ModelingError(f"link_endpoint_rank_invalid:{self.name}")
            _positive_float(rate, f"link_endpoint_rate_invalid:{self.name}")
            seen.add(rank)
        if seen and not seen <= set(self.members):
            raise ModelingError(f"link_endpoint_member_unknown:{self.name}")
        if self.protocol_bands:
            validate_protocol_bands(self.protocol_bands)

    @property
    def propagation_us(self) -> float:
        return self.latency_us + self.additional_switch_propagation_us

    @property
    def additional_switch_propagation_us(self) -> float:
        """Contribution beyond the base link latency from separately declared switch hops."""
        return self.switch_hops * sum(self.switch_hop_latency_us.entries, 0.0)

    @property
    def effective_peak_capacity_bytes_per_ms(self) -> float:
        if self.peak_capacity_bytes_per_ms.present:
            return self.peak_capacity_bytes_per_ms.value
        return float(self.capacity_bytes_per_ms)

    def endpoint_capacity_bytes_per_ms(self, rank: int) -> Slot[float]:
        """Declared receive/send service of one placement's endpoint port."""
        rates = dict(self.endpoint_rates)
        return Slot.of(rates[rank]) if rank in rates else EMPTY_SLOT

    def physical_endpoint_id(self, rank: int) -> str:
        """Declared physical endpoint ID for ``rank``, defaulting to rank port."""
        endpoints = dict(self.endpoint_ids)
        return endpoints.get(rank, f"rank{rank}")

    def capacity_at(self, rank: int) -> float:
        """Bottleneck service when one placement uses this link."""
        endpoint = self.endpoint_capacity_bytes_per_ms(rank)
        if not endpoint.present:
            return float(self.capacity_bytes_per_ms)
        return min(self.capacity_bytes_per_ms, endpoint.value)

    def for_pd_connector(
        self, *, capacity_bytes_per_ms: float, latency_us: float, switch_capacity_bytes_per_ms: Slot[float],
    ) -> Link:
        """Project the selected physical fabric onto the two connector pool endpoints."""
        peak = max(capacity_bytes_per_ms, self.effective_peak_capacity_bytes_per_ms)
        return replace(
            self, members=(0, 1), capacity_bytes_per_ms=capacity_bytes_per_ms,
            peak_capacity_bytes_per_ms=Slot.of(peak), bw_utilization=capacity_bytes_per_ms / peak,
            latency_us=latency_us, switch_capacity_bytes_per_ms=switch_capacity_bytes_per_ms,
            endpoint_rates=(), endpoint_ids=(),
        )

    def to_dict(self) -> JsonObject:
        # The legacy wire format records a zero increment with a hop count
        # when no separate per-hop latency was declared.
        result: JsonObject = {"name": self.name, "capacity_bytes_per_ms": self.capacity_bytes_per_ms,
                  "members": list(self.members), "latency_us": self.latency_us,
                  "channel": self.channel, "semantics": self.semantics,
                  **({"switch_hops": self.switch_hops,
                      "switch_hop_latency_us": self.switch_hop_latency_us.value_or(0)}
                     if self.switch_hops or (
                         self.switch_hop_latency_us.present and self.switch_hop_latency_us.value
                     ) else {}),
                  **({"switch_capacity_bytes_per_ms": self.switch_capacity_bytes_per_ms.value}
                     if self.switch_capacity_bytes_per_ms.present else {}),
                  **({"endpoint_rates": {str(rank): rate
                                         for rank, rate in self.endpoint_rates}}
                     if self.endpoint_rates else {}),
                  **({"transaction_bytes": self.transaction_bytes.value,
                      "alignment_bytes": self.alignment_bytes,
                      "protocol_overhead_bytes": self.protocol_overhead_bytes}
                     if self.transaction_bytes.present else {})}
        if not math.isclose(self.bw_utilization, 1.0):
            result["bw_utilization"] = self.bw_utilization
        if self.peak_capacity_bytes_per_ms.present:
            result["peak_capacity_bytes_per_ms"] = self.peak_capacity_bytes_per_ms.value
        if self.scope.present:
            result["scope"] = self.scope.value
        if self.rail_id:
            result["rail_id"] = self.rail_id
        if self.switch_id:
            result["switch_id"] = self.switch_id
        if self.root_complex_id:
            result["root_complex_id"] = self.root_complex_id
        if self.endpoint_ids:
            result["endpoint_ids"] = {str(rank): ep for rank, ep in self.endpoint_ids}
        if self.protocol:
            result["protocol"] = self.protocol
        if self.protocol_bands:
            result["protocol_bands"] = [band.to_dict() for band in self.protocol_bands]
        return result

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, JsonValue], *, default_members: Sequence[int] = (),
    ) -> Link:
        if not isinstance(value, Mapping):
            raise ModelingError("link_mapping_required")
        allowed = {
            "name", "capacity_bytes_per_ms", "capacity_gbps", "gbps", "members",
            "latency_us", "channel", "semantics", "transport_semantics",
            "transaction_bytes", "alignment_bytes", "protocol_overhead_bytes",
            "switch_hops", "switch_hop_latency_us", "switch_capacity_bytes_per_ms",
            "bw_utilization", "bw_ratio", "utilization",
            "peak_capacity_bytes_per_ms", "protocol", "transport_mode", "notes",
            "bandwidth_provenance", "channel_semantics", "alpha_us",
            "uni_peak_bw_gbps", "bi_peak_bw_gbps", "calibrated_uni_bw_gbps",
            "calibrated_bi_bw_gbps", "derived_uni_bw_gbps", "derived_bi_bw_gbps",
            "effective_uni_bw_gbps", "effective_bi_bw_gbps",
            "pageable_uni_bw_gbps", "node_peak_bw_gbps", "solo_effective_uni_bw_gbps",
            "endpoint_rates", "scope", "rail_id", "switch_id", "root_complex_id",
            "endpoint_ids", "protocol_bands", "solo_uni_bw_gbps", "fabric",
        }
        _unknown(value, allowed, "link")
        name = value.get("name", "link")
        if not isinstance(name, str) or not name:
            raise ModelingError(f"link_name_invalid:{name}")
        peak, capacity, utilization = _link_bandwidth(value, name)
        endpoint_rates = tuple(sorted(
            (wire_integer(rank, f"link_endpoint_rank_invalid:{name}"),
             wire_number(rate, f"link_endpoint_rate_invalid:{name}"))
            for rank, rate in _rank_items(value["endpoint_rates"], f"link_endpoint_rates_invalid:{name}")
        )) if "endpoint_rates" in value else ()
        ep_ids = tuple(sorted(
            (wire_integer(rank, f"link_endpoint_rank_invalid:{name}"), str(endpoint_id))
            for rank, endpoint_id in _rank_items(value["endpoint_ids"], f"link_endpoint_ids_invalid:{name}")
        )) if "endpoint_ids" in value else ()
        raw_semantics = value.get("semantics", value.get("channel_semantics", value.get("transport_semantics", "shared")))
        semantics = _link_text(raw_semantics, f"link_semantics_invalid:{name}")
        members = tuple(
            wire_integer(rank, f"link_member_invalid:{name}")
            for rank in wire_array(value["members"], f"link_members_invalid:{name}")
        ) if "members" in value else tuple(default_members)
        bands = parse_collective_bands(value.get("protocol_bands", JsonNull.NULL))
        rail = value.get("rail_id", JsonNull.NULL)
        rail_id = 0 if is_wire_null(rail) or isinstance(rail, str) and not rail.strip() else _rail_id(
            rail, f"link_rail_id_invalid:{name}")
        return cls(
            name=name, capacity_bytes_per_ms=capacity,
            members=members,
            latency_us=wire_number(value.get("latency_us", value.get("alpha_us", 0)), f"link_latency_invalid:{name}"),
            channel=_link_text(value.get("channel", "fabric"), f"link_channel_invalid:{name}"),
            semantics="per_port" if semantics == "switched" else semantics,
            transaction_bytes=decode_slot(value.get("transaction_bytes", JsonNull.NULL), _link_int, f"link_transaction_bytes_invalid:{name}"),
            alignment_bytes=_link_int(value.get("alignment_bytes", 1), f"link_alignment_bytes_invalid:{name}"),
            protocol_overhead_bytes=_link_int(value.get("protocol_overhead_bytes", 0), f"link_protocol_overhead_bytes_invalid:{name}"),
            switch_hops=_link_int(value.get("switch_hops", 0), f"link_switch_hops_invalid:{name}"),
            switch_hop_latency_us=_rate_field(value, "switch_hop_latency_us",
                                              f"link_switch_latency_invalid:{name}", allow_zero=True),
            switch_capacity_bytes_per_ms=decode_slot(value.get("switch_capacity_bytes_per_ms", JsonNull.NULL), _positive_float, f"link_switch_capacity_bytes_per_ms_invalid:{name}"),
            bw_utilization=utilization,
            peak_capacity_bytes_per_ms=peak,
            endpoint_rates=endpoint_rates,
            scope=decode_slot(value.get("scope", JsonNull.NULL), normalize_link_scope, f"link_scope_invalid:{name}"),
            rail_id=rail_id,
            switch_id=_string_field(value, "switch_id"),
            root_complex_id=_string_field(value, "root_complex_id"),
            endpoint_ids=ep_ids,
            protocol_bands=bands, protocol=_string_field(value, "protocol"),
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alignment_bytes": encode(self.alignment_bytes),
            "bw_utilization": encode(self.bw_utilization),
            "capacity_bytes_per_ms": encode(self.capacity_bytes_per_ms),
            "channel": encode(self.channel),
            "endpoint_ids": encode(self.endpoint_ids),
            "endpoint_rates": encode(self.endpoint_rates),
            "latency_us": encode(self.latency_us),
            "members": encode(self.members),
            "name": encode(self.name),
            "peak_capacity_bytes_per_ms": encode(self.peak_capacity_bytes_per_ms),
            "protocol": encode(self.protocol),
            "protocol_bands": encode(self.protocol_bands),
            "protocol_overhead_bytes": encode(self.protocol_overhead_bytes),
            "rail_id": encode(self.rail_id),
            "root_complex_id": encode(self.root_complex_id),
            "scope": encode(self.scope),
            "semantics": encode(self.semantics),
            "switch_capacity_bytes_per_ms": encode(self.switch_capacity_bytes_per_ms),
            "switch_hop_latency_us": encode(self.switch_hop_latency_us.value_or(0)),
            "switch_hops": encode(self.switch_hops),
            "switch_id": encode(self.switch_id),
            "transaction_bytes": encode(self.transaction_bytes),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {**self.canonical_fields(encode), "switch_hop_latency_us": encode(self.switch_hop_latency_us)}


def _network_override_keys(raw: Mapping[str, JsonValue]) -> set[str]:
    return {f"{kind}_{suffix}" for kind in _NETWORK_OVERRIDE_CHANNELS
            for suffix in _NETWORK_OVERRIDE_SUFFIXES if f"{kind}_{suffix}" in raw}


def _string_field(record: Mapping[str, JsonValue], key: str) -> str:
    value = record.get(key, JsonNull.NULL)
    return "" if is_wire_null(value) or not value else str(value)


def _rate_field(
    record: Mapping[str, JsonValue], key: str, label: str, *, allow_zero: bool = False,
) -> Slot[float]:
    value = record.get(key, JsonNull.NULL)
    if is_wire_null(value):
        return EMPTY_SLOT
    return Slot.of(_positive_float(value, label, allow_zero=allow_zero))


def apply_network_overrides(
    links: Sequence[Link], raw: Mapping[str, JsonValue], *,
    gbps_to_bytes_per_ms: float = GBPS_TO_BYTES_PER_MS,
) -> tuple[Link, ...]:
    """Apply machine-level bandwidth, utilization and latency overrides."""
    if not _network_override_keys(raw):
        return tuple(links)
    result = list(links)
    for kind, channels in _NETWORK_OVERRIDE_CHANNELS.items():
        bw_key, bytes_key, util_key, latency_key = (
            f"{kind}_{suffix}" for suffix in _NETWORK_OVERRIDE_SUFFIXES
        )
        if not any(key in raw for key in (bw_key, bytes_key, util_key, latency_key)):
            continue
        rate_bytes = _rate_field(raw, bytes_key, f"{bytes_key}_invalid")
        if rate_bytes.present:
            bandwidth = Slot.of(rate_bytes.value * BYTES_PER_S_TO_BYTES_PER_MS)
        else:
            rate_gbps = _rate_field(raw, bw_key, f"{bw_key}_invalid")
            kind_scale = GBPS_TO_BYTES_PER_MS if kind == "intra_package" else gbps_to_bytes_per_ms
            bandwidth = Slot.of(rate_gbps.value * kind_scale) if rate_gbps.present else EMPTY_SLOT
        utilization = _rate_field(raw, util_key, f"{util_key}_invalid")
        if utilization.present and utilization.value > 1.0:
            raise ModelingError("link_bw_utilization_exceeds_unity")
        latency = _rate_field(raw, latency_key, f"{latency_key}_invalid", allow_zero=True)
        for index, link in enumerate(result):
            if link.channel not in channels:
                continue
            link_util = utilization.value if utilization.present else link.bw_utilization
            peak = bandwidth.value if bandwidth.present else link.effective_peak_capacity_bytes_per_ms
            capacity = peak * link_util
            link_latency = latency.value if latency.present else link.latency_us
            result[index] = replace(
                link, capacity_bytes_per_ms=capacity, latency_us=link_latency,
                bw_utilization=link_util,
                peak_capacity_bytes_per_ms=EMPTY_SLOT if math.isclose(link_util, 1.0) else Slot.of(peak),
            )
    return tuple(result)


_CHANNEL_SERVICE_TIERS = ("effective_uni_bw_gbps", "calibrated_uni_bw_gbps", "derived_uni_bw_gbps")
_CHANNEL_BANDWIDTH_TIERS = (*_CHANNEL_SERVICE_TIERS, "uni_peak_bw_gbps")
_LINK_BANDWIDTH_KEYS = (
    *_CHANNEL_BANDWIDTH_TIERS, "gbps", "capacity_gbps",
    "capacity_bytes_per_ms", "peak_capacity_bytes_per_ms",
)


def _channel_rate_gbps(record: Mapping[str, JsonValue], name: str) -> Slot[float]:
    """Effective/calibrated/derived service is already derated; only a peak needs utilization."""
    for key in _CHANNEL_SERVICE_TIERS:
        if (rate := _rate_field(record, key, f"link_rate_invalid:{name}")).present:
            return rate
    return EMPTY_SLOT


def _link_bandwidth(record: Mapping[str, JsonValue], name: str) -> tuple[Slot[float], float, float]:
    util: Slot[float] = EMPTY_SLOT
    for key in ("bw_utilization", "bw_ratio", "utilization"):
        if key in record:
            util = _rate_field(record, key, "link_bw_utilization_invalid")
            break
    utilization = util.value if util.present else 1.0
    if utilization > 1:
        raise ModelingError("link_bw_utilization_exceeds_unity")
    peak_label = f"link_peak_capacity_invalid:{name}"
    peak = _rate_field(record, "peak_capacity_bytes_per_ms", peak_label)
    for key in ("capacity_gbps", "gbps", "uni_peak_bw_gbps"):
        rate = _rate_field(record, key, peak_label)
        if rate.present:
            declared = rate.value * GBPS_TO_BYTES_PER_MS
            if peak.present and not math.isclose(peak.value, declared):
                raise ModelingError(f"link_bandwidth_declarations_conflict:{name}")
            peak = Slot.of(declared)
            break
    capacity = _rate_field(record, "capacity_bytes_per_ms", f"link_rate_invalid:{name}")
    effective = _channel_rate_gbps(record, name)
    if not capacity.present and effective.present:
        capacity = Slot.of(effective.value * GBPS_TO_BYTES_PER_MS)
    if not capacity.present:
        if not peak.present or ("effective_uni_bw_gbps" in record and not effective.present):
            raise ModelingError(f"link_rate_invalid:{name}")
        return peak, peak.value * utilization, utilization
    if not peak.present:
        if util.present or effective.present:
            peak = Slot.of(capacity.value / utilization)
    else:
        if capacity.value > peak.value:
            raise ModelingError(f"link_effective_capacity_exceeds_peak:{name}")
        if util.present and not math.isclose(capacity.value, peak.value * utilization):
            raise ModelingError(f"link_bandwidth_declarations_conflict:{name}")
        utilization = capacity.value / peak.value
    return peak, capacity.value, utilization


def _collective_protocols(value: JsonValue | tuple[()]) -> tuple[tuple[str, str], ...]:
    """Validate a hardware-declared AllToAll startup protocol map."""
    if value is None or value is JsonNull.NULL or value == ():
        return ()
    if not isinstance(value, dict):
        raise ModelingError("collective_protocols_mapping_required")
    result = {}
    for key, item in value.items():
        name = str(key).strip().lower()
        mode = str(item).strip().lower() if isinstance(item, str) else ""
        if name not in COLLECTIVE_PROTOCOL_KEYS:
            raise ModelingError(f"collective_protocol_unknown:{name}")
        if mode not in COLLECTIVE_PROTOCOL_VALUES:
            raise ModelingError(f"collective_protocol_unsupported:{name}:{item}")
        result[name] = mode
    return tuple(sorted(result.items()))


def group_link_record(
    name: str, members: Sequence[int], channel: str, semantics: str,
    peak_gbps: float, service_gbps: float, latency_us: float, **wire_fields: JsonValue,
) -> JsonObject:
    """Encode a group link with an independently resolved peak and service rate."""
    record: JsonObject = {
        "name": name, "members": list(members), "channel": channel, "semantics": semantics,
        "capacity_bytes_per_ms": service_gbps * GBPS_TO_BYTES_PER_MS, "latency_us": latency_us,
        **wire_fields,
    }
    if peak_gbps != service_gbps:
        record["bw_utilization"] = service_gbps / peak_gbps
        record["peak_capacity_bytes_per_ms"] = peak_gbps * GBPS_TO_BYTES_PER_MS
    return record


def links_from_transfer_channels(
    raw: Mapping[str, JsonValue], placements: Sequence[Placement],
) -> tuple[Link, ...]:
    """Generate only physical D2D links, respecting package/node membership."""
    raw_channels = raw.get("transfer_channels", JsonNull.NULL)
    channels = {} if is_wire_null(raw_channels) else wire_mapping(raw_channels, "transfer_channels_invalid")
    nodes = placement_node_groups(placements)
    groups = {
        "d2d_intra_package": placement_package_groups(placements),
        "d2d_intra_node": nodes,
        "d2d_inter_node": [(0, [rank for rank, _, _ in placements])] if len(nodes) > 1 else [],
    }
    links = []
    for name, domains in groups.items():
        if name not in channels:
            continue
        channel = channels[name]
        if not isinstance(channel, dict):
            raise ModelingError(f"transfer_channel_record_invalid:{name}")
        if ("effective_uni_bw_gbps" in channel and is_wire_null(channel["effective_uni_bw_gbps"])
                or any(key in channel for key in _CHANNEL_BANDWIDTH_TIERS)
                and all(is_wire_null(channel.get(key, JsonNull.NULL)) for key in _CHANNEL_BANDWIDTH_TIERS)):
            continue
        kind = name.removeprefix("d2d_")
        record = dict(channel)
        if not {"latency_us", "alpha_us"} & record.keys() and not is_wire_null(raw.get(f"{kind}_latency_us", JsonNull.NULL)):
            record["latency_us"] = raw[f"{kind}_latency_us"]
        if not set(_LINK_BANDWIDTH_KEYS) & record.keys():
            if not is_wire_null(raw.get(f"{kind}_bw_bytes_per_s", JsonNull.NULL)):
                record["peak_capacity_bytes_per_ms"] = wire_number(raw[f"{kind}_bw_bytes_per_s"], "link_rate_invalid") * BYTES_PER_S_TO_BYTES_PER_MS
            elif not is_wire_null(raw.get(f"{kind}_bw_gbps", JsonNull.NULL)):
                record["capacity_gbps"] = raw[f"{kind}_bw_gbps"]
        if (not {"bw_utilization", "bw_ratio", "utilization"} & record.keys()
                and not _channel_rate_gbps(record, name).present and not is_wire_null(raw.get(f"{kind}_bw_util", JsonNull.NULL))):
            record["bw_utilization"] = raw[f"{kind}_bw_util"]
        channel_name = record.pop("channel_name", name)
        record.setdefault("channel", channel_name)
        ranks = tuple(rank for rank, _, _ in placements)
        link = Link.from_mapping({**record, "name": name}, default_members=ranks)
        if not set(link.members).issubset(ranks):
            raise ModelingError(f"link_member_unknown:{name}")
        for index, domain in domains:
            local = set(domain)
            members = tuple(rank for rank in link.members if rank in local)
            if len(members) < 2:
                continue
            label = name if len(domains) == 1 else f"{name}:{index}"
            links.append(replace(link, name=label, members=members,
                                 endpoint_ids=tuple(x for x in link.endpoint_ids if x[0] in local),
                                 endpoint_rates=tuple(x for x in link.endpoint_rates if x[0] in local)))
    return tuple(links)


__all__ = [
    "BYTES_PER_S_TO_BYTES_PER_MS",
    "COLLECTIVE_PROTOCOL_KEYS",
    "COLLECTIVE_PROTOCOL_VALUES",
    "CollectiveBandSpec",
    "DEFAULT_SHORT_FINAL_FRAME_POLICY",
    "GBPS_TO_BYTES_PER_MS",
    "Link",
    "UNCALIBRATED_SKU_WARNING",
    "VALID_BAND_STARTUP_SCOPES",
    "VALID_LINK_SCOPES",
    "VALID_SHORT_FINAL_FRAME_POLICIES",
    "_PRESERVED_TOPOLOGY_KEYS",
    "_collective_protocols",
    "_network_override_keys",
    "links_from_transfer_channels",
    "apply_network_overrides",
    "parse_collective_bands",
    "validate_protocol_bands",
]


@dataclass(frozen=True, slots=True)
class MessageFlow:
    source: int
    destination: int
    payload_bytes: float
    messages: int = 1
    rail_id: Slot[RailId] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.rail_id.present:
            _rail_id(self.rail_id.value, "message_flow_rail_id_invalid")

    @property
    def useful_bytes(self) -> float:
        return self.payload_bytes * self.messages

    def on_link(self, link: Link) -> tuple[float, Slot[int]]:
        """Return (wire bytes, transactions) for this link's framing contract."""
        if not self.payload_bytes:
            return 0.0, Slot.of(0)
        if not link.transaction_bytes.present:
            return self.useful_bytes, EMPTY_SLOT
        aligned = math.ceil(self.payload_bytes / link.alignment_bytes) * link.alignment_bytes
        transactions = math.ceil(aligned / link.transaction_bytes.value) * self.messages
        wire = transactions * (link.transaction_bytes.value + link.protocol_overhead_bytes)
        return wire, Slot.of(transactions)


def _snap_integral(value: float) -> float:
    nearest = round(value)
    if math.isclose(value, nearest, rel_tol=1e-12, abs_tol=1e-9):
        return float(nearest)
    return float(value)


def api_bytes_from_link_volume(
    family: str, group_size: int, link_bytes: float, api_bytes: Slot[float] = EMPTY_SLOT
) -> float:
    """Invert per-rank wire volume ``link_bytes`` to caller API bytes/rank."""
    if api_bytes.present:
        return api_bytes.value
    vol = float(link_bytes)
    if vol <= 0.0 or group_size <= 1:
        return 0.0
    if family == "allreduce":
        return _snap_integral(vol * float(group_size) / float(2 * (group_size - 1)))
    if family in {"reduce_scatter", "alltoall"}:
        return _snap_integral(vol * float(group_size) / float(group_size - 1))
    if family == "allgather":
        return _snap_integral(vol / float(group_size - 1))
    return vol


DEFAULT_MAX_PHYSICAL_CHUNKS = 64

@dataclass(frozen=True, slots=True)
class TransportOptions:
    """One resolved transport option set shared by execution and the ledger."""

    chunk_bytes: Slot[float] = EMPTY_SLOT
    hop_startup_us: float = 0.0
    receive_capacity_bytes: tuple[tuple[int, float], ...] = ()
    receive_buffer_ids: tuple[tuple[int, str], ...] = ()
    receive_capacity_bytes_per_peer: Slot[float] = EMPTY_SLOT
    receive_buffer_id: Slot[str] = EMPTY_SLOT
    max_inflight_per_rank: Slot[int] = EMPTY_SLOT
    max_physical_chunks: Slot[int] = Slot.of(DEFAULT_MAX_PHYSICAL_CHUNKS)
    rail_id: Slot[RailId] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.rail_id.present:
            _rail_id(self.rail_id.value, "transport_rail_id_invalid")
        if self.chunk_bytes.present:
            if isinstance(self.chunk_bytes.value, bool):
                raise ModelingError("transport_chunk_bytes_invalid")
            value = float(self.chunk_bytes.value)
            if not math.isfinite(value) or value <= 0:
                raise ModelingError(f"transport_chunk_bytes_invalid:{self.chunk_bytes.value}")
        if (not isinstance(self.hop_startup_us, (int, float))
                or isinstance(self.hop_startup_us, bool)
                or not math.isfinite(float(self.hop_startup_us))
                or float(self.hop_startup_us) < 0):
            raise ModelingError(
                f"transport_hop_startup_invalid:{self.hop_startup_us}")
        if self.receive_capacity_bytes_per_peer.present:
            if isinstance(self.receive_capacity_bytes_per_peer.value, bool):
                raise ModelingError(
                    "direct_peer_receive_capacity_requires_positive_number")
            value = float(self.receive_capacity_bytes_per_peer.value)
            if not math.isfinite(value) or value <= 0:
                raise ModelingError(
                    "direct_peer_receive_capacity_requires_positive_number")
        if self.receive_buffer_id.present and not str(
                self.receive_buffer_id.value):
            raise ModelingError("transport_receive_buffer_id_invalid")
        if self.max_inflight_per_rank.present and (
            isinstance(self.max_inflight_per_rank.value, bool)
            or not isinstance(self.max_inflight_per_rank.value, int)
            or self.max_inflight_per_rank.value < 1
        ):
            raise ModelingError("direct_peer_window_requires_positive_integer")
        if self.max_physical_chunks.present and (
                isinstance(self.max_physical_chunks.value, bool)
                or not isinstance(self.max_physical_chunks.value, int)
                or self.max_physical_chunks.value < 1):
            raise ModelingError(
                f"transport_max_physical_chunks_invalid:{self.max_physical_chunks.value}")

    @classmethod
    def from_mapping(cls, raw: JsonValue | TransportOptions) -> TransportOptions:
        if isinstance(raw, TransportOptions):
            return raw
        if is_wire_null(raw):
            return cls()
        record = wire_mapping(raw, "transport_options_must_be_mapping")
        allowed = {"chunk_bytes", "hop_startup_us", "receive_capacity_bytes",
                   "receive_buffer_ids", "receive_capacity_bytes_per_peer",
                   "receive_buffer_id", "max_physical_chunks",
                   "max_inflight_per_rank", "rail_id"}
        unknown = set(record) - allowed
        if unknown:
            raise ModelingError(f"transport_option_unknown:{sorted(unknown)[0]}")
        capacity = tuple(sorted(
            (wire_integer(rank, "transport_rank_invalid"), wire_number(value, "transport_capacity_invalid"))
            for rank, value in _rank_items(record.get("receive_capacity_bytes", []), "transport_capacity_invalid")
        ))
        buffers = tuple(sorted(
            (wire_integer(rank, "transport_rank_invalid"), str(value))
            for rank, value in _rank_items(record.get("receive_buffer_ids", []), "transport_buffer_invalid")
        ))
        return cls(
            chunk_bytes=_rate_field(record, "chunk_bytes", "transport_chunk_bytes_invalid"),
            hop_startup_us=_positive_float(record.get("hop_startup_us", 0.0), "transport_hop_startup_invalid",
                                           allow_zero=True),
            receive_capacity_bytes=capacity,
            receive_buffer_ids=buffers,
            receive_capacity_bytes_per_peer=_rate_field(
                record, "receive_capacity_bytes_per_peer", "direct_peer_receive_capacity_requires_positive_number",
            ),
            receive_buffer_id=decode_slot(record.get("receive_buffer_id", JsonNull.NULL),
                                          _link_text, "transport_receive_buffer_id_invalid"),
            max_inflight_per_rank=decode_slot(record.get("max_inflight_per_rank", JsonNull.NULL),
                                              _link_int, "direct_peer_window_requires_positive_integer"),
            max_physical_chunks=decode_slot(record.get("max_physical_chunks", DEFAULT_MAX_PHYSICAL_CHUNKS),
                                             _link_int, "transport_max_physical_chunks_invalid"),
            rail_id=decode_slot(record.get("rail_id", JsonNull.NULL), _rail_id, "transport_rail_id_invalid"),
        )
