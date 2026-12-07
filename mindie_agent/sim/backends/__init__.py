# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Translate native hardware metadata into frozen neutral ``Hardware`` records.

[Role] Materialize backend SKU metadata and parse neutral or backend-backed
  machine declarations into frozen ``Hardware`` / ``Device`` / ``Link`` graphs.
[Invariants] Importing this package performs no simulation or device work.
  Precision peaks require a declared native compute mode; shared L2 enforces
  ``buffer_units.l2 == 1``.
[Timeouts & Locks] No waits or locks.
[Side-Effect Policy] No external I/O beyond reading bundled profile JSON.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import lru_cache

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
from mindie_agent.sim.schema.compute_peak_aliases import validate_compute_peak_aliases
from mindie_agent.sim.schema.device_input import (
    machine_device_defaults,
    merge_device_inputs,
    parse_dispatch_sync,
    parse_memory_access,
    parse_subtile_waves,
    resolve_device_placements,
    scale_explicit_placement_device,
    validate_hbm_rw_alpha,
)
from mindie_agent.sim.schema.hardware import (
    DEFAULT_ROOT_COMPLEX_ID,
    NATIVE_WORK_UNITS,
    Device,
    Hardware,
)
from mindie_agent.sim.schema.hardware_links import (
    _PRESERVED_TOPOLOGY_KEYS,
    GBPS_TO_BYTES_PER_MS,
    Link,
    _collective_protocols,
    _network_override_keys,
    apply_network_overrides,
    links_from_transfer_channels,
    normalize_link_scope,
)
from mindie_agent.sim.schema.json_wire import (
    is_wire_null, normalize_json_object, wire_array, wire_integer, wire_mapping, wire_number,
)
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.physical_mechanisms import parse_physical_mechanisms

from .ascend import (
    _profiles,
    _section,
    _text,
    apply_observed_aicore_clock,
    normalize_ascend_machine,
    registered_matrix_capability,
    resolve_ascend_sku,
)
from .ascend import (
    materialize as ascend,
)
from .ascend import (
    profiles as ascend_profiles,
)

ADAPTERS: dict[str, Callable[[Mapping[str, JsonValue]], JsonObject]] = {"ascend": normalize_ascend_machine}
_PRESET_CACHE_MAXSIZE = 64
_CAPABILITY_REQUIRED_FAMILIES = frozenset({"A2", "A3", "A5"})


_cache_preset: Callable[
    [Callable[[str, str], Slot[str]]], Callable[[str, str], Slot[str]],
] = lru_cache(maxsize=_PRESET_CACHE_MAXSIZE)


@_cache_preset
def _registered_preset(sku: str, arch_family: str) -> Slot[str]:
    profile = _profiles().get(sku)
    if profile is None or profile.get("architecture") != arch_family:
        return EMPTY_SLOT
    declared = _section(_section(profile, "device"), "compute_arch")
    preset = declared.get("preset")
    return Slot.of(preset) if isinstance(preset, str) and preset else EMPTY_SLOT


def registered_capability(sku: str, arch_family: str) -> Slot[dict[str, str]]:
    """Return the architecture capability declared by a registered SKU."""
    if not sku or not arch_family:
        return EMPTY_SLOT
    preset = _registered_preset(sku, arch_family)
    return Slot.of({"preset": preset.value}) if preset.present else EMPTY_SLOT


def materialize(raw: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    backend = raw.get("backend", JsonNull.NULL)
    if is_wire_null(backend) or not backend:
        return raw
    if not isinstance(backend, str) or backend not in ADAPTERS:
        raise ModelingError(f"hardware_backend_unknown:{backend}:declare_neutral_resources")
    return ADAPTERS[backend](raw)


def _optional_pos_rate(value: JsonValue, label: str) -> Slot[float]:
    if is_wire_null(value):
        return Slot()
    return Slot.of(_positive_float(value, f"{label}_invalid"))


def _alias_cores(mapping: Mapping[str, JsonValue]) -> JsonObject:
    out = dict(mapping)
    if "compute_units" not in out and "aic_count" not in out:
        for key in ("num_cores", "cores"):
            if not is_wire_null(out.get(key, JsonNull.NULL)):
                out["compute_units"] = wire_integer(out[key], "compute_units_invalid")
                break
    return out


def _normalize_core_aliases(raw: Mapping[str, JsonValue]) -> JsonObject:
    out = _alias_cores(raw)
    device = out.get("device")
    if isinstance(device, dict):
        out["device"] = _alias_cores(device)
    for key in ("devices", "dies"):
        records = out.get(key)
        if isinstance(records, list):
            items: list[JsonValue] = []
            for item in records:
                if not isinstance(item, dict):
                    items.append(item)
                    continue
                record = _alias_cores(item)
                declared = record.get("device")
                if isinstance(declared, dict):
                    record["device"] = _alias_cores(declared)
                items.append(record)
            out[key] = items
    return out


def _resolve_device_compute_arch(data: JsonObject, raw: Mapping[str, JsonValue], arch_family: str) -> ComputeArchSpec:
    declaration = data.get("compute_arch", {})
    arch = ComputeArchSpec.from_mapping(declaration, source=f"compute_arch:{data.get('sku', arch_family)}")
    if arch_family in _CAPABILITY_REQUIRED_FAMILIES and not arch.has_native_modes():
        sku = data.get("sku") or raw.get("sku") or ""
        resolved = registered_capability(str(sku), arch_family)
        if not resolved.present:
            raise ModelingError(f"hardware_native_capability_required:{arch_family}:{data.get('sku', '')}")
        existing = declaration if isinstance(declaration, dict) else {}
        merged: JsonObject = {**existing, **resolved.value}
        arch = ComputeArchSpec.from_mapping(merged, source=f"registered_capability:{arch_family}")
    return arch


def _transfer_channels(raw: Mapping[str, JsonValue]) -> JsonObject:
    channels = raw.get("transfer_channels", JsonNull.NULL)
    return {} if is_wire_null(channels) else wire_mapping(channels, "transfer_channels_mapping_required")


def _validate_transfer_channels(raw: Mapping[str, JsonValue]) -> None:
    allowed_semantics = {
        "shared", "per_port", "per_pair", "direct", "fully_connected",
        "mesh", "switched", "unknown", "none",
    }
    for name, channel in _transfer_channels(raw).items():
        if not isinstance(channel, dict):
            continue
        solo = _optional_pos_rate(channel.get("solo_effective_uni_bw_gbps", JsonNull.NULL),
                                  f"transfer_channel_solo_bw:{name}")
        if solo.present:
            peak = _optional_pos_rate(channel.get("uni_peak_bw_gbps", JsonNull.NULL),
                                      f"transfer_channel_uni_peak_bw:{name}")
            if peak.present and solo.value > peak.value:
                raise ModelingError(f"transfer_channel_solo_exceeds_uni_peak:{name}")
        for field_name in ("channel_semantics", "semantics"):
            if field_name in channel and (not isinstance(channel[field_name], str) or channel[field_name] not in allowed_semantics):
                raise ModelingError(
                    f"transfer_channel_semantics_unsupported:{name}:{channel[field_name]}")
        if "scope" in channel and not is_wire_null(channel["scope"]):
            normalize_link_scope(channel["scope"])


def _materialize_placement_device(
    raw: Mapping[str, JsonValue],
    backend: Slot[str],
    machine_explicit: Mapping[str, JsonValue],
    explicit_record: Mapping[str, JsonValue],
) -> tuple[JsonObject, str]:
    record_fields = {
        key: value for key, value in explicit_record.items()
        if key not in ("rank", "node", "package", "devices", "dies", "sku", "backend")
    }
    record_device = wire_mapping(record_fields.pop("device", {}), "placement_device_mapping_required")
    explicit_decl = merge_device_inputs(machine_explicit, record_fields, record_device)
    record_backend = explicit_record.get("backend", backend.value if backend.present else JsonNull.NULL)
    declared_sku = explicit_record.get("sku", JsonNull.NULL)
    record_sku = declared_sku if declared_sku and not is_wire_null(declared_sku) else raw.get("sku", "")
    if backend.present:
        local = raw
        if record_fields or record_device or record_sku != raw["sku"] or record_backend != backend.value:
            local = materialize({
                "backend": record_backend, "sku": record_sku,
                "num_devices": 1, "device": explicit_decl,
            })
        data = dict(_section(local, "device"))
        arch_family_local = str(local["architecture"])
        record_sku = local["sku"]
    else:
        data = dict(explicit_decl)
        arch_family_local = str(data.get("arch_family") or "generic")
        observed = data.get("observed_aicore_freq_mhz", JsonNull.NULL)
        if not is_wire_null(observed) and observed != data.get("aicore_freq_mhz"):
            profile = _profiles().get(record_sku) if isinstance(record_sku, str) else None
            if not is_wire_null(data.get("aicore_freq_mhz", JsonNull.NULL)) or profile is not None:
                data = apply_observed_aicore_clock(data, profile if profile is not None else {})
    if not is_wire_null(explicit_record.get("root_complex_id", JsonNull.NULL)):
        data["root_complex_id"] = explicit_record["root_complex_id"]
    data["sku"] = str(record_sku or data.get("sku", ""))
    data["arch_family"] = arch_family_local
    raw_cu = data.get("compute_units", JsonNull.NULL)
    if not is_wire_null(raw_cu) and (isinstance(raw_cu, bool) or wire_integer(raw_cu, "compute_units_invalid") < 1):
        raise ModelingError("compute_units_must_be_positive")
    arch_family = str(data.get("arch_family") or raw.get("architecture") or "generic")
    arch_input = _section(data, "compute_arch")
    if (not backend.present and arch_family == "A5"
            and not arch_input.get("native_compute")):
        capability = registered_matrix_capability(str(record_sku), arch_family, arch_input)
        if capability:
            data = merge_device_inputs({"compute_arch": capability}, data)
    return data, arch_family


def _parse_placement_device(
    raw: Mapping[str, JsonValue],
    backend: Slot[str],
    machine_explicit: Mapping[str, JsonValue],
    explicit_record: Mapping[str, JsonValue],
    placement: tuple[int, int, int],
) -> Device:
    data, arch_family = _materialize_placement_device(
        raw, backend, machine_explicit, explicit_record)
    arch = _resolve_device_compute_arch(data, raw, arch_family)
    peaks = {
        name: wire_number(value, f"device_compute_peak_invalid:{name}")
        for name, value in _section(data, "compute_peaks").items()
    }
    if arch.has_capabilities() and peaks and not arch.has_native_modes():
        raise ModelingError(f"compute_peaks_without_native_capability:{data.get('sku', arch_family)}")
    aliases = {
        name: _text(value, name) for name, value in _section(data, "compute_peak_aliases").items()
    }
    if arch.has_native_modes():
        arch.validate_peaks(peaks, aliases=aliases)
    else:
        validate_compute_peak_aliases(peaks, aliases, Slot.of(arch))
    compute_units = wire_integer(data.get("compute_units", 1), "compute_units_invalid")
    declared_units = {name: wire_integer(value, name) for name, value in _section(data, "resource_units").items()}
    declared_rates = {name: wire_number(value, name) for name, value in _section(data, "rates").items()}
    arch_rates, arch_units, arch_work_units, arch_modes = arch.supplies(
        compute_units, declared_units, declared_rates,
    )
    memory = wire_integer(data.get("memory_bytes", 0), "memory_bytes_invalid")
    rates = {**arch_rates, **declared_rates}
    if memory <= 0 or not peaks or "hbm" not in rates or "vector" not in rates:
        raise ModelingError("device_requires_memory_compute_vector_and_memory_rates")
    if any(not math.isfinite(value) or value <= 0 for value in (*peaks.values(), *rates.values())):
        raise ModelingError("device_rates_must_be_positive")
    buffers = {name: wire_integer(value, name) for name, value in _section(data, "buffers").items()}
    units = {**arch_units, **declared_units}
    if any(value < 1 for value in units.values()):
        raise ModelingError("resource_units_must_be_positive")
    buffer_units = {name: wire_integer(value, name) for name, value in _section(data, "buffer_units").items()}
    if "l2" in buffers:
        declared_l2_units = buffer_units.get("l2")
        if declared_l2_units is not None and int(declared_l2_units) != 1:
            raise ModelingError("shared_l2_buffer_requires_one_die_owner")
        buffer_units["l2"] = 1
    modes = {name: (mode["resource"], mode["rate"]) for name, mode in arch_modes.items()}
    explicit_modes = _section(data, "service_modes")
    for name, value in explicit_modes.items():
        mode = wire_mapping(value, f"invalid_physical_service_mode:{name}")
        if name in modes:
            default_resource, default_rate = modes[name]
            resource = _text(mode.get("resource", default_resource), name)
            rate = wire_number(mode.get("rate", default_rate), name)
        else:
            resource = _text(mode["resource"], name)
            rate = wire_number(mode["rate"], name)
        modes[name] = (resource, rate)
    for name, (resource, rate) in modes.items():
        if name in rates or resource not in rates or not math.isfinite(rate) or rate <= 0:
            raise ModelingError(f"invalid_physical_service_mode:{name}")
    work_units = {
        **arch_work_units,
        **{name: _text(value, name) for name, value in _section(data, "work_units").items()},
    }
    for role, unit in work_units.items():
        if role in NATIVE_WORK_UNITS and unit != NATIVE_WORK_UNITS[role]:
            raise ModelingError(f"native_work_unit_conflict:{role}")
    mechanisms = parse_physical_mechanisms(
        data.get("physical_mechanisms", JsonNull.NULL),
        fallback_l2_bytes=int(buffers.get("l2", 0)),
        compute_arch=Slot.of(arch), buffer_units=buffer_units)
    simt_carveout = wire_integer(data.get("simt_ub_carveout_bytes", 0), "simt_ub_carveout_bytes_invalid")
    if simt_carveout < 0:
        raise ModelingError(f"simt_ub_carveout_bytes_negative:{simt_carveout}")
    subtile_wave = parse_subtile_waves(data.get("subtile_wave", JsonNull.NULL))
    dispatch_sync = parse_dispatch_sync(data.get("dispatch_sync", JsonNull.NULL))
    hbm_rw_alpha = validate_hbm_rw_alpha(data.get("hbm_rw_alpha", 0.0))
    hbm_read = _optional_pos_rate(data.get("hbm_read_bytes_per_s", JsonNull.NULL), "hbm_read_bytes_per_s")
    hbm_write = _optional_pos_rate(data.get("hbm_write_bytes_per_s", JsonNull.NULL), "hbm_write_bytes_per_s")
    memory_access = parse_memory_access(data.get("memory_access", JsonNull.NULL))
    observed_freq = _optional_pos_rate(data.get("observed_aicore_freq_mhz", JsonNull.NULL), "observed_aicore_freq_mhz")
    rank, node, package_id = placement
    return Device(
        rank=rank, memory_bytes=memory,
        compute_peaks=tuple(sorted(peaks.items())),
        rates=tuple(sorted(rates.items())),
        buffers=tuple(sorted(buffers.items())),
        compute_units=compute_units,
        launch_us=wire_number(data.get("launch_us", 0), "launch_us_invalid"),
        node=node, package=package_id,
        resource_units=tuple(sorted(units.items())),
        buffer_units=tuple(sorted(buffer_units.items())),
        service_modes=tuple(sorted(modes.items())),
        work_units=tuple(sorted(work_units.items())),
        kernel_invocations=tuple(sorted(
            (key, InvocationTiming.from_mapping(wire_mapping(value, "kernel_invocation_invalid")))
            for key, value in _section(data, "kernel_invocations").items())),
        store_queues=_store_queues(data),
        compute_arch=arch,
        compute_peak_aliases=tuple(sorted(aliases.items())),
        linked_rate_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.has_linked_supply and s.name in declared_rates)),
        instruction_mode_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.resource.present and "rate" in _section(explicit_modes, s.name))),
        instruction_unit_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.has_linked_supply and s.name in declared_units)),
        sku=str(data.get("sku", "")),
        arch_family=arch_family,
        physical_mechanisms=mechanisms,
        root_complex_id=str(data.get("root_complex_id") or DEFAULT_ROOT_COMPLEX_ID),
        simt_ub_carveout_bytes=simt_carveout,
        subtile_wave=subtile_wave,
        dispatch_sync=dispatch_sync,
        hbm_rw_alpha=hbm_rw_alpha,
        hbm_read_bytes_per_s=hbm_read,
        hbm_write_bytes_per_s=hbm_write,
        memory_access=memory_access,
        observed_aicore_freq_mhz=observed_freq,
    )


def _store_queues(data: Mapping[str, JsonValue]) -> tuple[tuple[str, tuple[tuple[str, float | str], ...]], ...]:
    queues: list[tuple[str, tuple[tuple[str, float | str], ...]]] = []
    for name, value in _section(data, "store_queues").items():
        props: list[tuple[str, float | str]] = []
        for key, prop in wire_mapping(value, f"store_queue_invalid:{name}").items():
            if not isinstance(prop, (int, float, str)):
                raise ModelingError(f"store_queue_attribute_invalid:{name}:{key}")
            props.append((key, prop))
        queues.append((name, tuple(sorted(props))))
    return tuple(sorted(queues))


def _placement_record(records: Sequence[JsonValue], index: int) -> JsonObject:
    if index >= len(records):
        return {}
    record = records[index]
    return record if isinstance(record, dict) else {}


def parse_hardware(raw: Mapping[str, JsonValue]) -> Hardware:
    """Parse a neutral or backend-backed hardware declaration into a frozen ``Hardware``."""
    raw_in = _normalize_core_aliases(normalize_json_object(raw))
    backend_value = raw_in.get("backend")
    backend = Slot.of(backend_value) if isinstance(backend_value, str) and backend_value else EMPTY_SLOT
    requested_records = raw_in.get("devices", raw_in.get("dies", []))
    raw_records = wire_array(requested_records, "hardware_devices_invalid") if not is_wire_null(requested_records) else ()
    raw = materialize(raw_in)
    _validate_transfer_channels(raw)
    record_list = raw.get("devices", raw.get("dies", []))
    declared_count = len(wire_array(record_list, "hardware_devices_invalid"))
    count = wire_integer(raw.get("num_devices", declared_count or 1), "num_devices_invalid")
    ranks_per_node = wire_integer(raw.get("ranks_per_node", count), "ranks_per_node_invalid")
    package = wire_integer(raw.get("dies_per_package", 1), "dies_per_package_invalid")
    default_records: list[JsonValue] = [{} for _ in range(count)]
    records = wire_array(raw.get("devices", raw.get("dies", default_records)), "hardware_devices_invalid")
    if len(records) != count or (raw_records and len(raw_records) > count):
        raise ModelingError("num_devices_differs_from_explicit_device_records")
    placements = resolve_device_placements(raw_records or records, count, ranks_per_node, package)
    machine_explicit = merge_device_inputs(machine_device_defaults(raw_in), _section(raw_in, "device"))
    devices = [
        _parse_placement_device(
            raw, backend, machine_explicit,
            _placement_record(raw_records, index),
            placements[index],
        )
        for index in range(count)
    ]
    ranks = tuple(device.rank for device in devices)
    if len(set(ranks)) != count:
        raise ModelingError("device_rank_duplicate")
    if "links" in raw:
        raw_links = [wire_mapping(link, "hardware_link_invalid") for link in wire_array(raw["links"], "hardware_links_invalid")]
        links = tuple(Link.from_mapping(link, default_members=ranks) for link in raw_links)
        override_keys = _network_override_keys(raw) if "links" in raw_in else set()
        if override_keys:
            updated_links = []
            for raw_link, link in zip(raw_links, links):
                link_keys = set(raw_link)
                filtered: JsonObject = {}
                for key in override_keys:
                    if key.endswith("_bw_util"):
                        if not ({"bw_utilization", "bw_ratio", "utilization", "capacity_bytes_per_ms",
                                 "effective_uni_bw_gbps", "calibrated_uni_bw_gbps",
                                 "derived_uni_bw_gbps"} & link_keys):
                            filtered[key] = raw[key]
                    elif key.endswith("_latency_us"):
                        if not ({"latency_us", "alpha_us"} & link_keys):
                            filtered[key] = raw[key]
                updated_links.append(
                    apply_network_overrides(
                        (link,), filtered, gbps_to_bytes_per_ms=GBPS_TO_BYTES_PER_MS,
                    )[0]
                    if filtered else link
                )
            links = tuple(updated_links)
    else:
        links = links_from_transfer_channels(raw, placements)
    for link in links:
        if link.semantics not in {"shared", "per_port", "per_pair", "direct", "fully_connected", "mesh"}:
            raise ModelingError(f"link_semantics_unknown:{link.semantics}")
        if not set(link.members).issubset(ranks):
            raise ModelingError(f"link_member_unknown:{link.name}")
    device_families = {device.arch_family for device in devices}
    machine_family = device_families.pop() if len(device_families) == 1 else "mixed"
    device_skus = {device.sku for device in devices if device.sku}
    machine_sku = device_skus.pop() if len(device_skus) == 1 else ("mixed" if device_skus else _text(raw.get("sku", ""), "sku"))
    return Hardware(
        name=_text(raw.get("name", raw.get("sku", "declared")), "name"),
        dies=tuple(devices), links=links,
        arch_family=machine_family,
        hardware_key=_text(raw.get("hardware_key", raw.get("name", "")), "hardware_key"),
        ranks_per_node=ranks_per_node, dies_per_package=package,
        sku=machine_sku,
        assumptions=tuple(sorted((name, _text(value, name)) for name, value in _section(raw, "assumptions").items())),
        transfer_channels=tuple(sorted(
            (str(k), tuple(sorted(v.items())))
            for k, v in _transfer_channels(raw).items()
            if isinstance(v, dict)
        )),
        topology_options=tuple(sorted(
            (str(k), raw[k]) for k in _PRESERVED_TOPOLOGY_KEYS if not is_wire_null(raw.get(k, JsonNull.NULL))
        )),
        source=deepcopy(_section(raw, "source")),
        collective_protocols=_collective_protocols(raw.get("collective_protocols", {})),
    )


__all__ = [
    "ADAPTERS",
    "ascend",
    "ascend_profiles",
    "materialize",
    "normalize_ascend_machine",
    "parse_hardware",
    "registered_capability",
    "resolve_ascend_sku",
    "scale_explicit_placement_device",
]
