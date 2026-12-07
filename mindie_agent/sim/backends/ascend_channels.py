# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transfer-channel merging and multi-tier link generation for Ascend SKUs.

[Role]
  Merge caller ``transfer_channels`` and convenience bandwidth overrides over a
  registered Ascend profile, resolve effective utilization once per channel, and
  emit intra-package, 4P/8P, intra-node, SuperPoD, and inter-pod ``Link`` dicts
  with explicit scope, rail/switch/root-complex, and piecewise protocol bands.

[Invariants]
  * Explicit caller channel rates resolve service capacity once without double
    derating by preset utilization.
  * Nodes wider than ``DIRECT_MESH_RANKS`` default ``d2d_intra_node`` to
    ``per_port`` unless the caller explicitly declares channel semantics.
  * Optional ``node_peak_bw_gbps``, ``solo_effective_uni_bw_gbps``, explicit
    ``scope``, and ``protocol_bands`` metadata are preserved across merges.

[Timeouts & Locks]
  Bounded in-memory dictionary merges and group generation; no I/O or locks.

[Side-Effect Policy]
  Mutates only fresh deep-copied channel dictionaries returned to ``materialize``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.device_input import (
    Placement,
    placement_node_groups,
    placement_node_order_groups,
    placement_package_groups,
    resolve_device_placements,
    resolve_same_pod_tier,
)
from mindie_agent.sim.schema.hardware_links import GBPS_TO_BYTES_PER_MS, group_link_record
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array, wire_integer, wire_mapping

DIRECT_MESH_RANKS = 8
A3_COMPACT_NODE_RANKS = 8
A3_FULL_NODE_RANKS = 16
SUBGROUP_QUAD_DIE_RANKS = 4
SUBGROUP_OCTA_DIE_RANKS = 8
BITS_PER_BYTE = 8
BYTES_PER_S_TO_GBPS = 1_000_000_000.0
_COMPACT_A3_SKUS = frozenset({"Ascend910_9381", "Ascend910_9382"})



_CHANNEL_TIERS = frozenset({
    "d2d_intra_package", "d2d_intra_4p", "d2d_intra_8p", "d2d_intra_node",
    "d2d_superpod", "d2d_inter_node", "d2d_inter_pod", "host_h2d", "host_d2h",
})
_FABRIC_TIER_CHANNELS = {
    "sio": "d2d_intra_package",
    "hccs": "d2d_intra_node",
    "hccs_sw": "d2d_intra_node",
    "ub_k8": "d2d_intra_node",
    "ub_superpod": "d2d_superpod",
    "roce": "d2d_inter_node",
    "rdma": "d2d_inter_node",
    "pcie": "host_h2d",
    "pcie_h2d": "host_h2d",
    "pcie_d2h": "host_d2h",
    "h2d": "host_h2d",
    "d2h": "host_d2h",
}


def canonical_fabric_tier(name: str) -> str:
    """Map a physical fabric label to its default topology tier."""
    label = name.strip().lower().replace("-", "_")
    if label in _CHANNEL_TIERS:
        return label
    if label in _FABRIC_TIER_CHANNELS:
        return _FABRIC_TIER_CHANNELS[label]
    raise ModelingError(f"unknown_fabric_tier:{name}")


def is_ub_direct_protocol(protocol: str) -> bool:
    return protocol.upper().startswith("UB_DIRECT")


def default_ranks_per_node(sku: str) -> int:
    """Return canonical physical dies-per-node for an Ascend SKU."""
    name = str(sku or "").strip()
    if name in _COMPACT_A3_SKUS:
        return A3_COMPACT_NODE_RANKS
    return A3_FULL_NODE_RANKS if name.startswith("Ascend910_93") else DIRECT_MESH_RANKS

_LINK_FIELDS = (
    "transaction_bytes", "alignment_bytes", "protocol_overhead_bytes",
    "latency_us", "semantics", "switch_hops", "switch_hop_latency_us",
    "switch_capacity_bytes_per_ms",
    "scope", "rail_id", "switch_id", "root_complex_id", "endpoint_ids",
    "protocol_bands",
)
_DERIVED_SERVICE_FIELDS = ("calibrated_uni_bw_gbps", "derived_uni_bw_gbps")
_SERVICE_RATE_FIELDS = ("effective_uni_bw_gbps", *_DERIVED_SERVICE_FIELDS)
_BW_FIELDS = (*_SERVICE_RATE_FIELDS, "uni_peak_bw_gbps")
_UTIL_FIELDS = ("bw_utilization", "bw_ratio", "utilization")
_GENERATED_CHANNELS = {"d2d_intra_4p", "d2d_intra_8p", "d2d_inter_pod"}
_TIER_OVERRIDE_FIELDS = frozenset({
    *_BW_FIELDS, *_UTIL_FIELDS, "peak_capacity_bytes_per_ms",
    "latency_us", "alpha_us",
})
_TIER_SEEDS = {
    "d2d_intra_4p": "d2d_intra_node",
    "d2d_intra_8p": "d2d_intra_node",
    "d2d_inter_pod": "d2d_inter_node",
}
_LINK_SEMANTICS = {"shared", "per_port", "per_pair", "direct", "fully_connected",
                   "mesh", "switched"}
_CONVENIENCE = {
    "inter_node": ("d2d_inter_node", "inter_node_bw_bytes_per_s",
                   "inter_node_bw_gbps", "inter_node_bw_util",
                   "inter_node_latency_us"),
    "intra_node": ("d2d_intra_node", "intra_node_bw_bytes_per_s",
                   "intra_node_bw_gbps", "intra_node_bw_util",
                   "intra_node_latency_us"),
    "intra_package": ("d2d_intra_package", "intra_package_bw_bytes_per_s",
                      "intra_package_bw_gbps", "intra_package_bw_util",
                      "intra_package_latency_us"),
}
_CONVENIENCE_FIELDS = {
    "inter_node_bw_gbps", "intra_node_bw_gbps", "intra_package_bw_gbps",
    "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
    "inter_node_latency_us", "intra_node_latency_us", "intra_package_latency_us",
    "inter_node_bw_bytes_per_s", "intra_node_bw_bytes_per_s",
    "intra_package_bw_bytes_per_s",
}
_PASSTHROUGH_LINK_FIELDS = (
    "transaction_bytes", "alignment_bytes", "protocol_overhead_bytes",
    "switch_hops", "switch_hop_latency_us", "switch_capacity_bytes_per_ms",
    "scope", "rail_id", "switch_id", "root_complex_id", "endpoint_ids", "protocol_bands", "protocol",
)


_ChannelRates = tuple[float, float, float]
_SubgroupRates = tuple[float, float, float, float]
_Channels = dict[str, JsonObject]
_Groups = Sequence[tuple[int, list[int]]]


def _field(record: Mapping[str, JsonValue], key: str) -> JsonValue:
    return record.get(key, JsonNull.NULL)


def _declared(record: Mapping[str, JsonValue], key: str) -> bool:
    return not is_wire_null(_field(record, key))


def _first_declared(*values: JsonValue) -> JsonValue:
    return next((value for value in values if value and not is_wire_null(value)), JsonNull.NULL)


def _number(name: str, value: JsonValue) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0):
        raise ModelingError(f"transfer_bandwidth_invalid:{name}:{value}")
    return float(value)


def _merge_mapping(base: Mapping[str, JsonValue], patch: Mapping[str, JsonValue]) -> JsonObject:
    result = deepcopy(dict(base))
    for key, value in patch.items():
        prior = result.get(key)
        result[key] = _merge_mapping(prior, value) if isinstance(prior, dict) and isinstance(value, dict) else deepcopy(value)
    return result


def _channel_entries(raw: Mapping[str, JsonValue]) -> list[tuple[str, JsonObject]]:
    declaration = _field(raw, "transfer_channels")
    if is_wire_null(declaration):
        return []
    if isinstance(declaration, dict):
        return [(name, wire_mapping(patch, f"transfer_channel_record_invalid:{name}"))
                for name, patch in declaration.items()]
    if not isinstance(declaration, list):
        raise ModelingError("transfer_channels_requires_mapping_or_list")
    entries: list[tuple[str, JsonObject]] = []
    seen: set[str] = set()
    for item in declaration:
        if not isinstance(item, dict) or "channel" not in item:
            raise ModelingError("transfer_channel_record_requires_channel")
        name = item["channel"]
        if not isinstance(name, str):
            raise ModelingError(f"transfer_channel_name_invalid:{name}")
        if name in seen:
            raise ModelingError(f"transfer_channel_duplicate:{name}")
        seen.add(name)
        entries.append((name, {key: value for key, value in item.items() if key != "channel"}))
    return entries


def _channel_util(declaration: Mapping[str, JsonValue]) -> float:
    for alias in _UTIL_FIELDS:
        if _declared(declaration, alias):
            util = _positive_float(declaration[alias],
                                   "transfer_channel_bw_utilization_invalid",
                                   allow_zero=False)
            if util > 1.0:
                raise ModelingError("transfer_channel_bw_utilization_invalid")
            return util
    return 1.0


def _clear_utilization(declaration: JsonObject) -> None:
    for alias in _UTIL_FIELDS:
        declaration.pop(alias, None)
    declaration.pop("peak_capacity_bytes_per_ms", None)


def _merge_channels(
    raw: Mapping[str, JsonValue], profile: Mapping[str, JsonValue],
) -> tuple[_Channels, set[str], dict[str, set[str]]]:
    base = {name: deepcopy(declaration) for name, declaration in _channel_entries(profile)}
    allowed = {"channel", *_LINK_FIELDS, *_UTIL_FIELDS,
               "peak_capacity_bytes_per_ms", "channel_semantics",
               "node_peak_bw_gbps", "solo_effective_uni_bw_gbps",
               "fabric"}
    for channel in base.values():
        allowed.update(channel)
    patches: list[tuple[str, JsonObject]] = []
    explicit: set[str] = set()
    declared: dict[str, set[str]] = {}
    for name, declaration in _channel_entries(raw):
        patch = dict(declaration)
        if name not in base:
            original = name
            name = canonical_fabric_tier(name)
            if name == patch.get("channel") or original == patch.get("channel"):
                patch["channel"] = name
            if name in {"host_h2d", "host_d2h"} and name.removeprefix("host_") in base:
                name = name.removeprefix("host_")
                if "channel" in patch:
                    patch["channel"] = name
        if name in declared:
            raise ModelingError(f"transfer_channel_duplicate:{name}")
        if name not in base and name in _GENERATED_CHANNELS:
            if not (set(patch) & _TIER_OVERRIDE_FIELDS):
                continue
            base[name] = deepcopy(base[_TIER_SEEDS[name]])
            base[name]["channel"] = name
        if name not in base:
            raise ModelingError(f"transfer_channel_unknown:{name}")
        if name in _GENERATED_CHANNELS and patch.get("channel") == _TIER_SEEDS[name]:
            patch["channel"] = name
        if "channel" in patch and patch["channel"] != name:
            raise ModelingError(f"transfer_channel_name_mismatch:{name}")
        unknown = set(patch) - allowed
        if unknown:
            field_name = sorted(unknown)[0]
            raise ModelingError(f"transfer_channel_field_unknown:{name}:{field_name}")
        for field_name in ("channel_semantics", "semantics"):
            if patch.get(field_name) in ("unknown", "none"):
                patch.pop(field_name)
            elif field_name in patch and (not isinstance(patch[field_name], str) or patch[field_name] not in _LINK_SEMANTICS):
                raise ModelingError(
                    f"transfer_channel_semantics_unsupported:{name}:{patch[field_name]}")
        if (any(_declared(patch, field_name) for field_name in _BW_FIELDS)
                or _declared(patch, "peak_capacity_bytes_per_ms")):
            explicit.add(name)
        declared[name] = set(patch)
        patches.append((name, patch))

    channels = deepcopy(base)
    for declaration in channels.values():
        profile_sem = _first_declared(_field(declaration, "semantics"), _field(declaration, "channel_semantics"))
        declaration["semantics"] = ("per_pair" if profile_sem == "per_pair"
                                    else "per_port")
    for name, patch in patches:
        channels[name] = _merge_mapping(channels[name], patch)
        if "alpha_us" in patch and "latency_us" not in patch:
            channels[name].pop("latency_us", None)
        if "semantics" in patch or "channel_semantics" in patch:
            channels[name]["semantics"] = patch.get("semantics", _field(patch, "channel_semantics"))
        if name in explicit:
            channel = channels[name]
            _clear_utilization(channel)
            channel.update({key: patch[key] for key in _UTIL_FIELDS if key in patch})
            service_key = next((key for key in _SERVICE_RATE_FIELDS if _declared(patch, key)), None)
            if service_key is not None:
                channel["effective_uni_bw_gbps"] = _number(f"{name}:{service_key}", patch[service_key])
                channel["bandwidth_provenance"] = f"explicit_{service_key.split('_', 1)[0]}"
            else:
                peak = _field(patch, "uni_peak_bw_gbps")
                if _declared(patch, "peak_capacity_bytes_per_ms"):
                    peak = _number(name, patch["peak_capacity_bytes_per_ms"]) / GBPS_TO_BYTES_PER_MS
                channel["uni_peak_bw_gbps"] = _number(name, peak)
                channel["effective_uni_bw_gbps"] = JsonNull.NULL
                channel["bandwidth_provenance"] = "explicit_peak"
            for key in _DERIVED_SERVICE_FIELDS:
                channel[key] = _field(patch, key)
    node_ranks = wire_integer(_first_declared(
        _field(raw, "physical_ranks_per_node"), _field(raw, "ranks_per_node"),
        _field(profile, "physical_ranks_per_node"), _field(profile, "ranks_per_node"),
        default_ranks_per_node(str(raw.get("sku", ""))),
    ), "transfer_channel_node_ranks_invalid")
    if node_ranks > DIRECT_MESH_RANKS:
        declared_semantics = declared.get("d2d_intra_node", set())
        if not ({"semantics", "channel_semantics"} & declared_semantics):
            channels["d2d_intra_node"].update(
                channel_semantics="per_port", semantics="per_port")
    return channels, explicit, declared


def _service_rate(declaration: Mapping[str, JsonValue]) -> Slot[float]:
    provenance = declaration.get("bandwidth_provenance")
    if provenance == "explicit_peak":
        return EMPTY_SLOT
    if isinstance(provenance, str) and provenance.startswith("explicit_"):
        return _optional_rate(declaration, "effective_uni_bw_gbps")
    for key in _DERIVED_SERVICE_FIELDS:
        if _declared(declaration, key):
            return Slot.of(_number(key, declaration[key]))
    if _field(declaration, "effective_uni_bw_gbps") != _field(declaration, "uni_peak_bw_gbps"):
        return _optional_rate(declaration, "effective_uni_bw_gbps")
    return EMPTY_SLOT


def _optional_rate(record: Mapping[str, JsonValue], key: str) -> Slot[float]:
    return Slot.of(_number(key, record[key])) if _declared(record, key) else EMPTY_SLOT


def _finalize_channel_utilization(channels: _Channels) -> None:
    for name, declaration in channels.items():
        declared_peak = _optional_rate(declaration, "uni_peak_bw_gbps")
        declared_service = _service_rate(declaration)
        utilization = _channel_util(declaration)
        if declared_peak.present:
            peak = declared_peak.value
            service = declared_service.value_or(peak * utilization)
        elif declared_service.present:
            peak = service = declared_service.value
        else:
            continue
        if service > peak:
            raise ModelingError(f"transfer_channel_service_exceeds_peak:{name}")
        if service > 0:
            parent = channels.get(_TIER_SEEDS.get(name, name), {}) if name in _TIER_SEEDS else {}
            parent_value = parent.get("latency_us", _field(parent, "alpha_us"))
            parent_latency = (
                Slot.of(_positive_float(parent_value, "transfer_channel_parent_latency_invalid", allow_zero=True))
                if not is_wire_null(parent_value) else EMPTY_SLOT
            )
            _sync_tier_channel(
                declaration, peak, service / peak, service, _declaration_latency(declaration, parent_latency),
            )
        else:
            declaration.update(uni_peak_bw_gbps=peak, effective_uni_bw_gbps=service)


def _topology_bandwidth(
    raw: Mapping[str, JsonValue], kind: str,
) -> tuple[Slot[float], Slot[float], Slot[float]]:
    _, bytes_field, gbps_field, util_field, latency_field = _CONVENIENCE[kind]
    peak = (
        Slot.of(_number(bytes_field, raw[bytes_field]) / BYTES_PER_S_TO_GBPS)
        if _declared(raw, bytes_field) else _optional_rate(raw, gbps_field)
    )
    util: Slot[float] = EMPTY_SLOT
    if _declared(raw, util_field):
        value = _positive_float(raw[util_field], f"{util_field}_invalid", allow_zero=False)
        if value > 1.0:
            raise ModelingError("link_bw_utilization_exceeds_unity")
        util = Slot.of(value)
    latency = (
        Slot.of(_positive_float(raw[latency_field], f"{latency_field}_invalid", allow_zero=True))
        if _declared(raw, latency_field) else EMPTY_SLOT
    )
    return peak, util, latency


def _convenience_values(
    raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue], kind: str,
) -> tuple[Slot[float], Slot[float], Slot[float]]:
    raw_peak, raw_util, raw_latency = _topology_bandwidth(raw, kind)
    preset_peak, preset_util, preset_latency = _topology_bandwidth(preset, kind)
    return (
        raw_peak if raw_peak.present else preset_peak,
        raw_util if raw_util.present else preset_util,
        raw_latency if raw_latency.present else preset_latency,
    )


def _caller_bandwidth_channels(raw: Mapping[str, JsonValue]) -> set[str]:
    bw_fields = {*_BW_FIELDS, "peak_capacity_bytes_per_ms"}
    channels = {name for name, patch in _channel_entries(raw)
                if set(patch) & bw_fields}
    for channel, *fields in _CONVENIENCE.values():
        if any(_declared(raw, field_name) for field_name in fields[:2]):
            channels.add(channel)
    return channels


def _apply_convenience(
    raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue], channels: _Channels,
    explicit: set[str], declared: Mapping[str, set[str]],
) -> None:
    for kind in _CONVENIENCE:
        channel, bytes_field, gbps_field, _, _ = _CONVENIENCE[kind]
        peak, util, latency = _convenience_values(raw, preset, kind)
        declaration = channels[channel]
        fields = declared.get(channel, set())
        caller_peak = _declared(raw, bytes_field) or _declared(raw, gbps_field)
        # A topology with a different declared peak describes a different fabric.
        if peak.present and channel not in explicit and (
                caller_peak or peak.value != declaration.get("uni_peak_bw_gbps")):
            declaration["uni_peak_bw_gbps"] = peak.value
            for field in _SERVICE_RATE_FIELDS:
                declaration[field] = JsonNull.NULL
            declaration["bandwidth_provenance"] = "explicit_peak" if caller_peak else "declared_peak"
        if util.present and not (set(_UTIL_FIELDS) & fields):
            declaration["bw_utilization"] = util.value
        if latency.present and "latency_us" not in fields and "alpha_us" not in fields:
            declaration["latency_us"] = latency.value
    _finalize_channel_utilization(channels)


def _tier_bandwidth(channels: _Channels, channel: str) -> Slot[_ChannelRates]:
    declaration = channels[channel]
    util = _channel_util(declaration)
    capacity = _optional_rate(declaration, "effective_uni_bw_gbps")
    if not capacity.present or not capacity.value:
        return EMPTY_SLOT
    peak = _optional_rate(declaration, "uni_peak_bw_gbps")
    if peak.present:
        return Slot.of((peak.value, util, capacity.value))
    direct = _optional_rate(declaration, "peak_capacity_bytes_per_ms")
    nominal = direct.value / GBPS_TO_BYTES_PER_MS if direct.present else capacity.value / util
    return Slot.of((nominal, util, capacity.value))


def _declaration_latency(declaration: Mapping[str, JsonValue], parent_latency: Slot[float] = EMPTY_SLOT) -> float:
    latency = declaration.get("latency_us", declaration.get("alpha_us", parent_latency.value if parent_latency.present else JsonNull.NULL))
    return _positive_float(
        latency, f"transfer_channel_latency_required:{declaration.get('channel', 'unknown')}", allow_zero=True,
    )


def _group_links(
    channels: _Channels, channel: str, groups: _Groups, *,
    tier: Slot[_ChannelRates] = EMPTY_SLOT, latency: Slot[float] = EMPTY_SLOT,
) -> list[JsonObject]:
    declaration = channels[channel]
    resolved_tier = tier if tier.present else _tier_bandwidth(channels, channel)
    if not resolved_tier.present:
        return []
    peak, _, capacity = resolved_tier.value
    links: list[JsonObject] = []
    for first, members in groups:
        if len(members) <= 1:
            continue
        delay = _positive_float(
            latency.value, f"transfer_channel_latency_required:{channel}", allow_zero=True,
        ) if latency.present else _declaration_latency(declaration)
        framing = {key: declaration[key] for key in _PASSTHROUGH_LINK_FIELDS if _declared(declaration, key)}
        semantics = declaration["semantics"]
        if not isinstance(semantics, str):
            raise ModelingError(f"transfer_channel_semantics_unsupported:{channel}:{semantics}")
        links.append(group_link_record(
            f"{channel}:{first}", members, channel, semantics, peak, capacity, delay, **framing,
        ))
    return links


def _sync_tier_channel(declaration: JsonObject, peak: float, util: float, effective: float, latency: float) -> None:
    declaration["uni_peak_bw_gbps"] = float(peak)
    declaration["effective_uni_bw_gbps"] = float(effective)
    declaration["latency_us"] = float(latency)
    _clear_utilization(declaration)
    if util != 1.0:
        declaration["bw_utilization"] = float(util)
        declaration["peak_capacity_bytes_per_ms"] = float(peak) * GBPS_TO_BYTES_PER_MS


def _subgroup_tier(
    channels: _Channels, raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue],
    declared: Mapping[str, set[str]], explicit: set[str], name: str, key: str,
    node_tier: _ChannelRates, node_latency: float, node_caller: bool,
) -> Slot[_SubgroupRates]:
    node_peak, node_util, node_effective = node_tier
    fields = declared.get(name, set())
    latency = (
        _declaration_latency(channels[name], Slot.of(node_latency))
        if {"latency_us", "alpha_us"} & fields else node_latency
    )
    if name in explicit:
        resolved_tier = _tier_bandwidth(channels, name)
        if not resolved_tier.present:
            raise ModelingError(f"transfer_channel_service_required:{name}")
        peak, util, effective = resolved_tier.value
        return Slot.of((peak, util, effective, latency))
    util_declared = bool(set(_UTIL_FIELDS) & fields)
    tier_util = _channel_util(channels[name]) if util_declared else node_util
    if _declared(raw, key):
        peak = _number(key, raw[key])
        return Slot.of((peak, tier_util, peak * tier_util, latency))
    if node_caller:
        effective = node_peak * tier_util if util_declared else node_effective
        return Slot.of((node_peak, tier_util, effective, latency))
    if _declared(preset, key):
        peak = _number(key, preset[key])
        return Slot.of((peak, tier_util, peak * tier_util, latency))
    if name in declared:
        return Slot.of((node_peak, tier_util, node_peak * tier_util, latency))
    return EMPTY_SLOT


OPTICAL_SMALL_FRAME_BYTES = 4096
OPTICAL_MID_FRAME_BYTES = 65536
OPTICAL_LARGE_FRAME_BYTES = 262144
OPTICAL_SMALL_MAX_EXCLUSIVE = 65537
OPTICAL_MID_MAX_EXCLUSIVE = 2097152
OPTICAL_MID_CREDIT_BYTES = 524288
OPTICAL_LARGE_CREDIT_BYTES = 2097152
OPTICAL_MIN_GROUP = 2
# CloudMatrix SuperPoD optical HCCS is a 1-hop switched fabric: every ring step crosses the
# optical switch once, so the declared alpha is paid once per phase, never per ring hop.
OPTICAL_STARTUP_SCOPE = "phase"
OPTICAL_SUPERPOD_EVIDENCE_ID = (
    "campaign-202611-a2-a3/fabric_and_host_bus_train_summary.json#a3_superpod_optical_hccs"
)
A5_SUPERPOD_UB_EVIDENCE_ID = "a5-cann93/ub_superpod_optical"
A5_PCIE_GEN5_EVIDENCE_ID = "a5-cann93/pcie_gen5_16p"
_PROTOCOL_PIN_FIELDS = frozenset({"protocol", "protocol_bands", "transport_mode"})
_BAND_TIERS = (
    ("small", 0, OPTICAL_SMALL_MAX_EXCLUSIVE, OPTICAL_SMALL_FRAME_BYTES, OPTICAL_MID_FRAME_BYTES),
    ("mid", OPTICAL_SMALL_MAX_EXCLUSIVE, OPTICAL_MID_MAX_EXCLUSIVE, OPTICAL_MID_FRAME_BYTES, OPTICAL_MID_CREDIT_BYTES),
    ("large", OPTICAL_MID_MAX_EXCLUSIVE, JsonNull.NULL, OPTICAL_LARGE_FRAME_BYTES, OPTICAL_LARGE_CREDIT_BYTES),
)


def _a5_superpod_ub_bands(superpod_size: int, latency_us: float) -> list[JsonObject]:
    max_group = max(OPTICAL_MIN_GROUP, int(superpod_size))
    return [
        {
            "collective": "all",
            "stack_id": "default",
            "topology_scope": "cross_node",
            "group_min": OPTICAL_MIN_GROUP,
            "group_max": max_group,
            "expansion_mode": "concurrent",
            "payload_min_inclusive": lo,
            "payload_max_exclusive": hi,
            "algorithm": "ring",
            "protocol": f"ub_superpod_{tier}",
            "startup_scope": OPTICAL_STARTUP_SCOPE,
            "startup_us": float(latency_us),
            "payload_bytes_per_frame": frame_bytes,
            "wire_bytes_per_frame": frame_bytes,
            "credit_bytes": credit_bytes,
            "evidence_id": A5_SUPERPOD_UB_EVIDENCE_ID,
        }
        for tier, lo, hi, frame_bytes, credit_bytes in _BAND_TIERS
    ]


def _a5_pcie_bands(per_node: int, latency_us: float) -> list[JsonObject]:
    max_group = max(OPTICAL_MIN_GROUP, int(per_node))
    return [
        {
            "collective": "all",
            "stack_id": "default",
            "topology_scope": "node",
            "group_min": OPTICAL_MIN_GROUP,
            "group_max": max_group,
            "expansion_mode": "ring",
            "payload_min_inclusive": lo,
            "payload_max_exclusive": hi,
            "algorithm": "ring",
            "protocol": f"pcie_gen5_{tier}",
            "startup_scope": "hop",
            "startup_us": float(latency_us),
            "payload_bytes_per_frame": frame_bytes,
            "wire_bytes_per_frame": frame_bytes,
            "credit_bytes": credit_bytes,
            "evidence_id": A5_PCIE_GEN5_EVIDENCE_ID,
        }
        for tier, lo, hi, frame_bytes, credit_bytes in _BAND_TIERS
    ]


def _a3_superpod_optical_bands(superpod_size: int, latency_us: float) -> list[JsonObject]:
    max_group = max(OPTICAL_MIN_GROUP, int(superpod_size))
    tiers = (
        ("small", 0, OPTICAL_SMALL_MAX_EXCLUSIVE, OPTICAL_SMALL_FRAME_BYTES, OPTICAL_MID_FRAME_BYTES),
        ("mid", OPTICAL_SMALL_MAX_EXCLUSIVE, OPTICAL_MID_MAX_EXCLUSIVE, OPTICAL_MID_FRAME_BYTES, OPTICAL_MID_CREDIT_BYTES),
        ("large", OPTICAL_MID_MAX_EXCLUSIVE, JsonNull.NULL, OPTICAL_LARGE_FRAME_BYTES, OPTICAL_LARGE_CREDIT_BYTES),
    )
    bands: list[JsonObject] = []
    for tier, lo, hi, frame_bytes, credit_bytes in tiers:
        common: JsonObject = {
            "stack_id": "default",
            "topology_scope": "cross_node",
            "group_min": OPTICAL_MIN_GROUP,
            "group_max": max_group,
            "payload_min_inclusive": lo,
            "payload_max_exclusive": hi,
            "protocol": f"hccs_optical_{tier}",
            "startup_scope": OPTICAL_STARTUP_SCOPE,
            "startup_us": float(latency_us),
            "payload_bytes_per_frame": frame_bytes,
            "wire_bytes_per_frame": frame_bytes,
            "credit_bytes": credit_bytes,
            "evidence_id": OPTICAL_SUPERPOD_EVIDENCE_ID,
        }
        bands.append({
            "collective": "all",
            "expansion_mode": "ring",
            "algorithm": "ring",
            **common,
        })
        for coll in ("alltoall", "alltoallv"):
            bands.append({
                "collective": coll,
                "expansion_mode": "aiv",
                "algorithm": "direct_mesh",
                **common,
            })
    return bands


def _apply_superpod_inter_node_protocol(
    combined: Mapping[str, JsonValue], raw: Mapping[str, JsonValue], channels: _Channels,
    declared: Mapping[str, set[str]], superpod_size: int, same_latency: float,
) -> None:
    preset_name = _field(raw, "topology_preset")
    sku_name = str(combined.get("sku", ""))
    is_a3_superpod = (
        preset_name == "a3_superpod"
        or (sku_name.startswith("Ascend910_93") and is_wire_null(preset_name) and _declared(combined, "superpod_size"))
    )
    is_a5_pod = (
        preset_name == "a5_pod"
        or (sku_name.startswith("Ascend950") and is_wire_null(preset_name) and _declared(raw, "superpod_size"))
    )
    if _PROTOCOL_PIN_FIELDS & declared.get("d2d_inter_node", set()):
        return
    if is_a3_superpod:
        channels["d2d_inter_node"].update(
            protocol="HCCS_OPTICAL_SUPERPOD", transport_mode="optical_hccs",
            rail_id="hccs_optical_r0", switch_id="superpod_sw0",
            scope="cross_node", alpha_us=same_latency,
            protocol_bands=[band for band in _a3_superpod_optical_bands(superpod_size, same_latency)],
        )
    elif is_a5_pod:
        channels["d2d_inter_node"].update(
            protocol="UB_SUPERPOD", transport_mode="ub_optical",
            rail_id="ub_pod_r0", switch_id="ub_pod_sw0",
            scope="cross_node", alpha_us=same_latency,
            protocol_bands=[band for band in _a5_superpod_ub_bands(superpod_size, same_latency)],
        )


def _pod_node_width(
    combined: Mapping[str, JsonValue], raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue], per_node: int,
) -> int:
    """Resolve physical node die capacity for SuperPoD node-count grouping."""
    if _declared(raw, "ranks_per_node"):
        return per_node
    phys_rpn = wire_integer(_first_declared(
        _field(raw, "physical_ranks_per_node"), _field(preset, "ranks_per_node"),
        _field(combined, "physical_ranks_per_node"), default_ranks_per_node(str(combined.get("sku", ""))),
    ), "superpod_node_width_invalid")
    return max(phys_rpn, per_node)


def _superpod_groups(placements: Sequence[Placement], node_width: int, superpod_size: int) -> list[tuple[int, list[int]]]:
    """Group nodes into SuperPoD domains while preserving sparse multi-node boundaries."""
    if node_width > 0 and superpod_size >= node_width and superpod_size % node_width == 0:
        nodes_per_pod = max(1, superpod_size // node_width)
        node_groups = placement_node_groups(placements)
        if all(len(members) <= node_width for _, members in node_groups):
            return [
                (
                    node_groups[start][0],
                    [rank for _, members in node_groups[start:start + nodes_per_pod]
                     for rank in members],
                )
                for start in range(0, len(node_groups), nodes_per_pod)
            ]
    return placement_node_order_groups(placements, Slot.of(superpod_size))


def _inter_node_links(
    combined: Mapping[str, JsonValue], raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue],
    channels: _Channels, placements: Sequence[Placement], per_node: int,
    explicit: set[str], bw_caller: set[str], declared: Mapping[str, set[str]],
) -> list[JsonObject]:
    size_declaration = combined.get("superpod_size", _field(combined, "max_dies"))
    superpod_size: Slot[int] = EMPTY_SLOT
    if not is_wire_null(size_declaration):
        if isinstance(size_declaration, bool):
            raise ModelingError("ascend_superpod_size_invalid")
        size = wire_integer(size_declaration, "ascend_superpod_size_invalid")
        if size <= 0:
            raise ModelingError("ascend_superpod_size_invalid")
        if size < per_node:
            raise ModelingError("ascend_superpod_size_smaller_than_node")
        superpod_size = Slot.of(size)
    inter_tier = _tier_bandwidth(channels, "d2d_inter_node") if "d2d_inter_node" in channels else EMPTY_SLOT
    if not inter_tier.present:
        return []
    inter_decl = deepcopy(channels["d2d_inter_node"])
    same_pod: Slot[_SubgroupRates] = EMPTY_SLOT
    if superpod_size.present:
        same_peak, same_util, same_capacity, same_latency = resolve_same_pod_tier(
            combined, raw, preset, declared, "d2d_inter_node" in explicit,
            "d2d_inter_node" in bw_caller, inter_tier.value,
            _declaration_latency(channels["d2d_inter_node"]),
        )
        same_pod = Slot.of((same_peak, same_util, same_capacity, same_latency))
        channels["d2d_inter_node"].update(
            uni_peak_bw_gbps=same_peak, bw_utilization=same_util, effective_uni_bw_gbps=same_capacity,
            peak_capacity_bytes_per_ms=same_peak * GBPS_TO_BYTES_PER_MS, latency_us=same_latency,
        )
        _apply_superpod_inter_node_protocol(combined, raw, channels, declared, superpod_size.value, same_latency)
    spans_nodes = len({node for _, node, _ in placements}) > 1
    if not (per_node > 0 and spans_nodes):
        return []
    links: list[JsonObject] = []
    inter_peak, _, _ = inter_tier.value
    inter_latency = _declaration_latency(inter_decl)
    if same_pod.present:
        same_peak, same_util, same_capacity, same_latency = same_pod.value
        pod_groups = _superpod_groups(
            placements, _pod_node_width(combined, raw, preset, per_node), superpod_size.value,
        )
        links.extend(_group_links(
            channels, "d2d_inter_node", pod_groups,
            tier=Slot.of((same_peak, same_util, same_capacity)), latency=Slot.of(same_latency)))
        if len(pod_groups) > 1:
            pod_fields = declared.get("d2d_inter_pod", set())
            if "d2d_inter_pod" in explicit:
                pod_tier = _tier_bandwidth(channels, "d2d_inter_pod")
                if not pod_tier.present:
                    raise ModelingError("transfer_channel_service_required:d2d_inter_pod")
                pod_peak, pod_util, pod_effective = pod_tier.value
            else:
                pod_peak = _number("inter_pod_bw_gbps", raw.get(
                    "inter_pod_bw_gbps", preset.get("inter_pod_bw_gbps", inter_peak)))
                if set(_UTIL_FIELDS) & pod_fields:
                    pod_util = _channel_util(channels["d2d_inter_pod"])
                else:
                    pod_util = _positive_float(
                        raw.get("inter_node_bw_util", preset.get("inter_node_bw_util", 1.0)),
                        "inter_node_bw_util_invalid", allow_zero=False)
                pod_effective = pod_peak * pod_util
            if {"latency_us", "alpha_us"} & pod_fields:
                pod_latency = _declaration_latency(channels["d2d_inter_pod"], Slot.of(inter_latency))
            else:
                pod_latency = _positive_float(
                    raw.get("inter_pod_latency_us", preset.get("inter_pod_latency_us", inter_latency)),
                    "inter_pod_latency_us_invalid", allow_zero=True)
            pod_decl = {**inter_decl, "channel": "d2d_inter_pod"}
            if pod_decl.get("rail_id"):
                pod_decl["rail_id"] = f"{pod_decl['rail_id']}_pod"
            channels.setdefault("d2d_inter_pod", pod_decl)
            _sync_tier_channel(channels["d2d_inter_pod"], pod_peak, pod_util, pod_effective, pod_latency)
            links.extend(_group_links(
                channels, "d2d_inter_pod", placement_node_order_groups(placements),
                tier=Slot.of((pod_peak, pod_util, pod_effective)), latency=Slot.of(pod_latency)))
    else:
        links.extend(_group_links(
            channels, "d2d_inter_node", placement_node_order_groups(placements),
            tier=inter_tier, latency=Slot.of(inter_latency)))
    return links


def _generated_links(
    combined: Mapping[str, JsonValue], raw: Mapping[str, JsonValue], preset: Mapping[str, JsonValue],
    channels: _Channels, count: int, per_package: int, per_node: int,
    explicit: set[str], bw_caller: set[str], declared: Mapping[str, set[str]],
) -> list[JsonObject]:
    records = raw.get("devices", raw.get("dies", []))
    placements = resolve_device_placements(
        wire_array(records, "ascend_device_records_invalid") if not is_wire_null(records) else (),
        count, per_node, per_package,
    )
    links: list[JsonObject] = []
    if per_package > 1 and count > 1:
        links.extend(_group_links(
            channels, "d2d_intra_package",
            placement_package_groups(placements)))

    node_tier = (_tier_bandwidth(channels, "d2d_intra_node")
                 if "d2d_intra_node" in channels else EMPTY_SLOT)
    node_groups = placement_node_groups(placements)
    has_shared_node = any(len(members) > 1 for _, members in node_groups)
    if (per_node > 1 or has_shared_node) and node_tier.present:
        node_peak, node_util, node_effective = node_tier.value
        node_decl = channels["d2d_intra_node"]
        node_latency = _declaration_latency(node_decl)
        if (raw.get("topology_preset") == "a5_pcie_16p"
                and not (_PROTOCOL_PIN_FIELDS & declared.get("d2d_intra_node", set()))):
            node_decl.update(
                protocol="PCIe_Gen5", transport_mode="pcie_p2p", rail_id="pcie_r0",
                scope="node", alpha_us=node_latency,
                protocol_bands=[band for band in _a5_pcie_bands(per_node, node_latency)],
            )
        node_caller = "d2d_intra_node" in bw_caller
        quad = _subgroup_tier(
            channels, raw, preset, declared, explicit, "d2d_intra_4p",
            "intra_bw_4p_gbps", node_tier.value, node_latency, node_caller)
        octa = _subgroup_tier(
            channels, raw, preset, declared, explicit, "d2d_intra_8p",
            "intra_bw_8p_gbps", node_tier.value, node_latency, node_caller)
        if quad.present and per_node > SUBGROUP_QUAD_DIE_RANKS:
            quad_decl = {**node_decl, "channel": "d2d_intra_4p"}
            if quad_decl.get("rail_id"):
                quad_decl["rail_id"] = f"{quad_decl['rail_id']}_4p"
            channels.setdefault("d2d_intra_4p", quad_decl)
            peak, util, effective, latency = quad.value
            _sync_tier_channel(channels["d2d_intra_4p"], peak, util, effective, latency)
            links.extend(_group_links(
                channels, "d2d_intra_4p",
                placement_node_groups(placements, Slot.of(SUBGROUP_QUAD_DIE_RANKS)),
                tier=Slot.of((peak, util, effective)), latency=Slot.of(latency)))
        if octa.present and per_node > SUBGROUP_OCTA_DIE_RANKS:
            octa_decl = {**node_decl, "channel": "d2d_intra_8p"}
            if octa_decl.get("rail_id"):
                octa_decl["rail_id"] = f"{octa_decl['rail_id']}_8p"
            channels.setdefault("d2d_intra_8p", octa_decl)
            peak, util, effective, latency = octa.value
            _sync_tier_channel(channels["d2d_intra_8p"], peak, util, effective, latency)
            links.extend(_group_links(
                channels, "d2d_intra_8p",
                placement_node_groups(placements, Slot.of(SUBGROUP_OCTA_DIE_RANKS)),
                tier=Slot.of((peak, util, effective)), latency=Slot.of(latency)))
        node_peak_eff, node_util_eff, node_capacity = node_peak, node_util, node_effective
        if per_node <= SUBGROUP_QUAD_DIE_RANKS and quad.present:
            node_peak_eff, node_util_eff, node_capacity, node_latency = quad.value
        elif per_node <= SUBGROUP_OCTA_DIE_RANKS and octa.present:
            node_peak_eff, node_util_eff, node_capacity, node_latency = octa.value
        links.extend(_group_links(
            channels, "d2d_intra_node", node_groups,
            tier=Slot.of((node_peak_eff, node_util_eff, node_capacity)), latency=Slot.of(node_latency)))

    links.extend(_inter_node_links(
        combined, raw, preset, channels, placements, per_node, explicit, bw_caller, declared,
    ))
    return links
