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
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import Any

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
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.physical_mechanisms import parse_physical_mechanisms

from .ascend import (
    _profiles,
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

ADAPTERS = {"ascend": normalize_ascend_machine}
_PRESET_CACHE_MAXSIZE = 64
_CAPABILITY_REQUIRED_FAMILIES = frozenset({"A2", "A3", "A5"})


@lru_cache(maxsize=_PRESET_CACHE_MAXSIZE)
def _registered_preset(sku: str, arch_family: str) -> str | None:
    try:
        profile = _profiles().get(sku)
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError):
        return None
    if not isinstance(profile, dict) or profile.get("architecture") != arch_family:
        return None
    declared = (profile.get("device") or {}).get("compute_arch") or {}
    preset = declared.get("preset") if isinstance(declared, dict) else None
    return str(preset) if preset else None


def registered_capability(sku: str, arch_family: str) -> dict[str, str] | None:
    """Return the architecture capability declared by a registered SKU."""
    if not sku or not arch_family:
        return None
    preset = _registered_preset(sku, arch_family)
    return {"preset": preset} if preset else None


def materialize(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    backend = raw.get("backend")
    if not backend:
        return raw
    try:
        adapter = ADAPTERS[backend]
    except KeyError as exc:
        raise ModelingError(f"hardware_backend_unknown:{backend}:declare_neutral_resources") from exc
    return adapter(raw)


def _optional_pos_rate(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _positive_float(value, f"{label}_invalid", allow_zero=False)


def _alias_cores(mapping: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(mapping)
    if "compute_units" not in out and "aic_count" not in out:
        for key in ("num_cores", "cores"):
            if out.get(key) is not None:
                out["compute_units"] = int(out[key])
                break
    return out


def _normalize_core_aliases(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = _alias_cores(raw)
    if isinstance(out.get("device"), Mapping):
        out["device"] = _alias_cores(out["device"])
    for key in ("devices", "dies"):
        if isinstance(out.get(key), (list, tuple)):
            items = []
            for item in out[key]:
                if isinstance(item, Mapping):
                    rec = _alias_cores(item)
                    if isinstance(rec.get("device"), Mapping):
                        rec["device"] = _alias_cores(rec["device"])
                    items.append(rec)
                else:
                    items.append(item)
            out[key] = items
    return out


def _resolve_device_compute_arch(data: dict[str, Any], raw: Mapping[str, Any], arch_family: str) -> ComputeArchSpec:
    arch = ComputeArchSpec.from_mapping(
        data.get("compute_arch", {}),
        source=f"compute_arch:{data.get('sku', arch_family)}")
    if arch_family in _CAPABILITY_REQUIRED_FAMILIES and not arch.has_native_modes():
        resolved = registered_capability(str(data.get("sku") or raw.get("sku") or ""), arch_family)
        if resolved is None:
            raise ModelingError(f"hardware_native_capability_required:{arch_family}:{data.get('sku', '')}")
        existing = data.get("compute_arch") or {}
        if not isinstance(existing, Mapping):
            existing = {}
        merged = {**existing, **resolved}
        merged["preset"] = resolved["preset"]
        for field_name in ("instruction_services", "representations",
                           "native_compute", "casts", "paths", "runtimes"):
            if field_name in existing and field_name in resolved:
                merged[field_name] = {**resolved[field_name], **existing[field_name]}
        arch = ComputeArchSpec.from_mapping(merged, source=f"registered_capability:{arch_family}")
    return arch


def _validate_transfer_channels(raw: Mapping[str, Any]) -> None:
    allowed_semantics = {
        "shared", "per_port", "per_pair", "direct", "fully_connected",
        "mesh", "switched", "unknown", "none",
    }
    for name, channel in (raw.get("transfer_channels") or {}).items():
        if not isinstance(channel, Mapping):
            continue
        solo = _optional_pos_rate(channel.get("solo_effective_uni_bw_gbps"),
                                  f"transfer_channel_solo_bw:{name}")
        if solo is not None:
            peak = _optional_pos_rate(channel.get("uni_peak_bw_gbps"),
                                      f"transfer_channel_uni_peak_bw:{name}")
            if peak is not None and solo > peak:
                raise ModelingError(f"transfer_channel_solo_exceeds_uni_peak:{name}")
        for field_name in ("channel_semantics", "semantics"):
            if field_name in channel and channel[field_name] not in allowed_semantics:
                raise ModelingError(
                    f"transfer_channel_semantics_unsupported:{name}:{channel[field_name]}")
        if "scope" in channel and channel["scope"] is not None:
            normalize_link_scope(channel["scope"])


def _materialize_placement_device(
    raw: Mapping[str, Any],
    backend: Any,
    machine_explicit: Mapping[str, Any],
    explicit_record: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    record_fields = {
        key: value for key, value in explicit_record.items()
        if key not in ("rank", "node", "package", "devices", "dies", "sku", "backend")
    }
    record_device = record_fields.pop("device", {})
    explicit_decl = merge_device_inputs(machine_explicit, record_fields, record_device)
    record_backend = explicit_record.get("backend", backend)
    record_sku = explicit_record.get("sku") or raw.get("sku", "")
    if backend:
        local = raw
        if record_fields or record_device or record_sku != raw["sku"] or record_backend != backend:
            local = materialize({
                "backend": record_backend, "sku": record_sku,
                "num_devices": 1, "device": explicit_decl,
            })
        data = dict(local["device"])
        arch_family_local = str(local["architecture"])
        record_sku = local["sku"]
    else:
        data = dict(explicit_decl)
        arch_family_local = str(data.get("arch_family") or "generic")
        observed = data.get("observed_aicore_freq_mhz")
        if observed is not None and observed != data.get("aicore_freq_mhz"):
            profile = _profiles().get(record_sku)
            if data.get("aicore_freq_mhz") is not None or profile is not None:
                data = apply_observed_aicore_clock(data, profile)
    if explicit_record.get("root_complex_id") is not None:
        data["root_complex_id"] = explicit_record["root_complex_id"]
    data["sku"] = str(record_sku or data.get("sku", ""))
    data["arch_family"] = arch_family_local
    raw_cu = data.get("compute_units")
    if raw_cu is not None and (isinstance(raw_cu, bool) or int(raw_cu) < 1):
        raise ModelingError("compute_units_must_be_positive")
    arch_family = str(data.get("arch_family") or raw.get("architecture") or "generic")
    arch_input = data.get("compute_arch") or {}
    if (not backend and arch_family == "A5" and isinstance(arch_input, Mapping)
            and not arch_input.get("native_compute")):
        capability = registered_matrix_capability(record_sku, arch_family, arch_input)
        if capability:
            data = merge_device_inputs({"compute_arch": capability}, data)
    return data, arch_family


def _parse_placement_device(
    raw: Mapping[str, Any],
    backend: Any,
    machine_explicit: Mapping[str, Any],
    explicit_record: Mapping[str, Any],
    placement: tuple[int, int, int],
) -> Device:
    data, arch_family = _materialize_placement_device(
        raw, backend, machine_explicit, explicit_record)
    arch = _resolve_device_compute_arch(data, raw, arch_family)
    peaks = dict(data.get("compute_peaks", {}))
    if arch.has_capabilities() and peaks and not arch.has_native_modes():
        raise ModelingError(f"compute_peaks_without_native_capability:{data.get('sku', arch_family)}")
    aliases = data.get("compute_peak_aliases") or {}
    if arch.has_native_modes():
        arch.validate_peaks(peaks, aliases=aliases)
    else:
        validate_compute_peak_aliases(peaks, aliases, arch)
    arch_rates, arch_units, arch_work_units, arch_modes = arch.supplies(
        int(data.get("compute_units", 1)), data.get("resource_units", {}),
        data.get("rates", {}))
    memory = int(data.get("memory_bytes", 0))
    rates = {key: float(value)
             for key, value in {**arch_rates, **data.get("rates", {})}.items()}
    if memory <= 0 or not peaks or "hbm" not in rates or "vector" not in rates:
        raise ModelingError("device_requires_memory_compute_vector_and_memory_rates")
    if any(not math.isfinite(value) or value <= 0 for value in (*peaks.values(), *rates.values())):
        raise ModelingError("device_rates_must_be_positive")
    buffers = dict(data.get("buffers", {}))
    units = {**arch_units, **data.get("resource_units", {})}
    if any(value < 1 for value in units.values()):
        raise ModelingError("resource_units_must_be_positive")
    buffer_units = dict(data.get("buffer_units", {}))
    if "l2" in buffers:
        declared_l2_units = buffer_units.get("l2")
        if declared_l2_units is not None and int(declared_l2_units) != 1:
            raise ModelingError("shared_l2_buffer_requires_one_die_owner")
        buffer_units["l2"] = 1
    modes = {**arch_modes, **{
        name: {**arch_modes.get(name, {}), **mode}
        for name, mode in data.get("service_modes", {}).items()}}
    for name, mode in modes.items():
        if (name in rates or mode["resource"] not in rates
                or not math.isfinite(mode["rate"]) or mode["rate"] <= 0):
            raise ModelingError(f"invalid_physical_service_mode:{name}")
    work_units = {**arch_work_units, **data.get("work_units", {})}
    for role, unit in work_units.items():
        if role in NATIVE_WORK_UNITS and unit != NATIVE_WORK_UNITS[role]:
            raise ModelingError(f"native_work_unit_conflict:{role}")
    mechanisms = parse_physical_mechanisms(
        data.get("physical_mechanisms"),
        fallback_l2_bytes=int(buffers.get("l2", 0)),
        compute_arch=arch, buffer_units=buffer_units)
    simt_carveout = int(data.get("simt_ub_carveout_bytes", 0) or 0)
    if simt_carveout < 0:
        raise ModelingError(f"simt_ub_carveout_bytes_negative:{simt_carveout}")
    subtile_wave = parse_subtile_waves(data.get("subtile_wave"))
    dispatch_sync = parse_dispatch_sync(data.get("dispatch_sync"))
    hbm_rw_alpha = validate_hbm_rw_alpha(data.get("hbm_rw_alpha", 0.0))
    hbm_read = _optional_pos_rate(data.get("hbm_read_bytes_per_s"), "hbm_read_bytes_per_s")
    hbm_write = _optional_pos_rate(data.get("hbm_write_bytes_per_s"), "hbm_write_bytes_per_s")
    memory_access = parse_memory_access(data.get("memory_access"))
    observed_freq = _optional_pos_rate(data.get("observed_aicore_freq_mhz"), "observed_aicore_freq_mhz")
    rank, node, package_id = placement
    return Device(
        rank=rank, memory_bytes=memory,
        compute_peaks=tuple(sorted(peaks.items())),
        rates=tuple(sorted(rates.items())),
        buffers=tuple(sorted(buffers.items())),
        compute_units=int(data.get("compute_units", 1) or 1),
        launch_us=float(data.get("launch_us", 0)),
        node=node, package=package_id,
        resource_units=tuple(sorted(units.items())),
        buffer_units=tuple(sorted(buffer_units.items())),
        service_modes=tuple(sorted((name, (mode["resource"], float(mode["rate"])))
                                   for name, mode in modes.items())),
        work_units=tuple(sorted(work_units.items())),
        kernel_invocations=tuple(sorted(
            (key, InvocationTiming.from_mapping(value))
            for key, value in data.get("kernel_invocations", {}).items())),
        store_queues=tuple(sorted((name, tuple(sorted(queue.items())))
                                  for name, queue in data.get("store_queues", {}).items())),
        compute_arch=arch,
        compute_peak_aliases=tuple(sorted(dict(aliases).items())),
        linked_rate_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.has_linked_supply and s.name in data.get("rates", {}))),
        instruction_mode_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.resource and "rate" in data.get("service_modes", {}).get(s.name, {}))),
        instruction_unit_overrides=tuple(sorted(
            s.name for s in arch.instruction_services
            if s.has_linked_supply and s.name in data.get("resource_units", {}))),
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


def parse_hardware(raw: Mapping[str, Any]) -> Hardware:
    """Parse a neutral or backend-backed hardware declaration into a frozen ``Hardware``."""
    if not isinstance(raw, Mapping):
        raise ModelingError("hardware_mapping_required")
    raw_in = _normalize_core_aliases(raw)
    backend = raw_in.get("backend")
    raw_records = list(raw_in.get("devices", raw_in.get("dies", ())) or ())
    raw = materialize(raw_in)
    _validate_transfer_channels(raw)
    count = int(raw.get("num_devices", len(raw.get("devices", raw.get("dies", ()))) or 1))
    ranks_per_node = int(raw.get("ranks_per_node", count))
    package = int(raw.get("dies_per_package", 1))
    records = list(raw.get("devices", raw.get("dies", ({},) * count)))
    if len(records) != count or (raw_records and len(raw_records) > count):
        raise ModelingError("num_devices_differs_from_explicit_device_records")
    placements = resolve_device_placements(raw_records or records, count, ranks_per_node, package)
    machine_explicit = merge_device_inputs(machine_device_defaults(raw_in), raw_in.get("device", {}))
    devices = [
        _parse_placement_device(
            raw, backend, machine_explicit,
            raw_records[index] if index < len(raw_records) and isinstance(raw_records[index], Mapping) else {},
            placements[index],
        )
        for index in range(count)
    ]
    ranks = tuple(device.rank for device in devices)
    if len(set(ranks)) != count:
        raise ModelingError("device_rank_duplicate")
    if "links" in raw:
        raw_links = list(raw["links"])
        links = tuple(Link.from_mapping(link, default_members=ranks) for link in raw_links)
        override_keys = _network_override_keys(raw) if "links" in raw_in else set()
        if override_keys:
            updated_links = []
            for raw_link, link in zip(raw_links, links):
                link_keys = set(raw_link.keys()) if isinstance(raw_link, Mapping) else set()
                filtered: dict[str, Any] = {}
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
    machine_sku = device_skus.pop() if len(device_skus) == 1 else ("mixed" if device_skus else raw.get("sku", ""))
    return Hardware(
        name=raw.get("name", raw.get("sku", "declared")),
        dies=tuple(devices), links=links,
        arch_family=machine_family,
        hardware_key=raw.get("hardware_key", raw.get("name", "")),
        ranks_per_node=ranks_per_node, dies_per_package=package,
        sku=machine_sku,
        assumptions=tuple(sorted(raw.get("assumptions", {}).items())),
        transfer_channels=tuple(sorted(
            (str(k), tuple(sorted(v.items())))
            for k, v in (raw.get("transfer_channels") or {}).items()
            if isinstance(v, Mapping)
        )),
        topology_options=tuple(sorted(
            (str(k), raw[k]) for k in _PRESERVED_TOPOLOGY_KEYS if raw.get(k) is not None
        )),
        source=deepcopy(dict(raw.get("source") or {})),
        collective_protocols=_collective_protocols(raw.get("collective_protocols", ())),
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
