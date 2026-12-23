# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical Ascend family labels for catalog metadata."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import lru_cache

from mindie_agent.sim.backends.ascend import ascend_base_sku
from mindie_agent.sim.backends.ascend import profile_spec as ascend_profile_spec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import is_wire_null, normalize_json, wire_number

_SUPPORTED_HW_FAMILIES = frozenset({"a2", "a3", "a5"})


_A5_FAMILY_TOKENS = (
    "arch35", "dav_3510", "3510", "950", "a5", "910_95",
    "9582", "9581", "9572", "9579", "958b", "9599",
    "425-96", "486-96", "547-96", "547-144",
    "425_96", "486_96", "547_96", "547_144",
)


_A3_FAMILY_TOKENS = (
    "arch22", "910_93", "910c", "a3",
    "9391", "9392", "9381", "9382", "9372", "9362",
)


_A2_FAMILY_TOKENS = ("arch20", "910b", "a2", "310p", "300i")


def normalize_hw_family(hardware_or_family: str) -> str:
    """Normalize an Ascend SKU, topology alias, or arch token to ``a2``/``a3``/``a5``/``other``."""
    raw = str(hardware_or_family or "").strip().lower()
    if not raw:
        return "other"
    if raw in _SUPPORTED_HW_FAMILIES:
        return raw
    if any(tok in raw for tok in _A5_FAMILY_TOKENS):
        return "a5"
    if any(tok in raw for tok in _A3_FAMILY_TOKENS):
        return "a3"
    if any(tok in raw for tok in _A2_FAMILY_TOKENS):
        return "a2"
    return "other"


BYTES_PER_GB = 1_000_000_000.0
NS_PER_US = 1000.0
HOST_BF16_BYTES = 2.0
P20_CACHE_MAXSIZE = 64


def _read_p20_metrics(sku: str) -> dict[str, float]:
    """Read calibrated L0 ``P20_host_dma_sync`` rates for one SKU if registered."""
    if not sku:
        return {}
    from mindie_agent.sim.primitives.loader import (
        _manifest_entries,
        _sku_entries,
        load_manifest,
        load_primitives,
    )

    primitive_id = "P20_host_dma_sync"
    try:
        if not _sku_entries(_manifest_entries(load_manifest()), sku):
            return {}
        table = load_primitives(sku)
        cell = table.cell(primitive_id)
        out: dict[str, float] = {}
        for direction in ("h2d", "d2h"):
            channel = cell.band(f"host_{direction}_bytes_per_s")
            root = cell.band(f"host_rc_{direction}_bytes_per_s")
            startup = cell.band(f"pinned_{direction}_startup_ns")
            if channel.p50.present:
                out[f"{direction}_bps"] = channel.p50.value
            out[f"{direction}_physical_ceiling_bps"] = channel.certified_upper_capacity
            ceiling = root.certified_upper_capacity
            out[f"host_rc_{direction}_bps"] = root.p50.value_or(ceiling) or ceiling
            out[f"host_rc_{direction}_physical_ceiling_bps"] = root.certified_upper_capacity
            if startup.p50.present:
                out[f"{direction}_startup_ns"] = startup.p50.value
        return out
    except TimeoutError:
        raise
    except (ModelingError, OSError, KeyError, ValueError) as exc:
        raise ModelingError(f"host_dma_calibration_invalid:{sku}:{primitive_id}:{exc}") from exc


_cached_p20_metrics: Callable[[str], dict[str, float]] = lru_cache(P20_CACHE_MAXSIZE)(_read_p20_metrics)


_HOST_CHANNEL_BW_KEYS = (
    ("solo_uni_bw_gbps", True),
    ("solo_effective_uni_bw_gbps", True),
    ("calibrated_uni_bw_gbps", True),
    ("effective_uni_bw_gbps", True),
    ("derived_uni_bw_gbps", True),
    ("uni_peak_bw_gbps", False),
)


def _pos_bw_gbps(value: JsonValue) -> Slot[float]:
    if is_wire_null(value) or isinstance(value, bool):
        return EMPTY_SLOT
    parsed = wire_number(value, "invalid_hardware_bandwidth")
    return Slot.of(parsed) if parsed > 0.0 else EMPTY_SLOT


def _channel_bw_gbps(channel: Mapping[str, JsonValue]) -> tuple[Slot[float], bool]:
    """Extract (bandwidth_gbps, is_effective) matching Hardware.host_solo_bw_gbps."""
    if not channel:
        return EMPTY_SLOT, False
    if "effective_uni_bw_gbps" in channel and is_wire_null(channel["effective_uni_bw_gbps"]):
        return EMPTY_SLOT, False
    limits = [
        val.value for key in ("solo_uni_bw_gbps", "solo_effective_uni_bw_gbps")
        if (val := _pos_bw_gbps(channel.get(key, JsonNull.NULL))).present
    ]
    channel_eff: Slot[float] = EMPTY_SLOT
    for key in ("effective_uni_bw_gbps", "calibrated_uni_bw_gbps", "derived_uni_bw_gbps"):
        channel_eff = _pos_bw_gbps(channel.get(key, JsonNull.NULL))
        if channel_eff.present:
            break
    if channel_eff.present:
        limits.append(channel_eff.value)
    if limits:
        return Slot.of(min(limits)), True
    peak = _pos_bw_gbps(channel.get("uni_peak_bw_gbps", JsonNull.NULL))
    if peak.present:
        return peak, False
    return EMPTY_SLOT, False


def _profile_channel(sku: str, channel_name: str) -> Mapping[str, JsonValue]:
    """Return the registered Ascend profile's baseline transfer-channel mapping."""
    if not sku:
        return {}
    profile = ascend_profile_spec(sku)
    if not profile.present:
        return {}
    channels = normalize_json(profile.value.get("transfer_channels", JsonNull.NULL))
    channel = channels.get(channel_name) if isinstance(channels, dict) else None
    return channel if isinstance(channel, dict) else {}

def _as_channel_dict(raw: JsonValue) -> dict[str, JsonValue]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        channel: dict[str, JsonValue] = {}
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ModelingError("hardware_transfer_channel_entries_invalid")
            key, value = entry
            channel[str(key)] = normalize_json(value)
        return channel
    return {}


def _extract_machine_host_fields(
    machine: Hardware | Mapping[str, JsonValue],
) -> tuple[str, dict[str, float], dict[str, dict[str, JsonValue]]]:
    """Extract ``(sku, device_rates, transfer_channels)`` from Hardware or dict."""
    if isinstance(machine, Hardware):
        channels = {key: dict(value) for key, value in machine.transfer_channels}
        return machine.sku, dict(machine.dies[0].rates) if machine.dies else {}, channels
    sku = str(machine.get("sku") or "")
    dev = machine.get("device")
    devices = machine.get("devices")
    if not isinstance(dev, dict) and isinstance(devices, list) and devices:
        dev = devices[0]
    raw_rates = dev.get("rates") if isinstance(dev, dict) else None
    rates = {
        key: wire_number(value, f"invalid_hardware_rate:{key}")
        for key, value in raw_rates.items()
        if not is_wire_null(value) and not isinstance(value, bool)
    } if isinstance(raw_rates, dict) else {}
    raw_channels = machine.get("transfer_channels")
    channels = {
        key: _as_channel_dict(value) for key, value in raw_channels.items()
    } if isinstance(raw_channels, dict) else {}
    return sku, rates, channels


def _channel_is_caller_override(sku: str, ch_name: str, ch: Mapping[str, JsonValue]) -> bool:
    """True when the machine's transfer channel differs from the registered profile default."""
    if not ch or not _channel_bw_gbps(ch)[0].present:
        return False
    prof_ch = _profile_channel(sku, ch_name)
    if not prof_ch:
        return True
    for key, _is_eff in _HOST_CHANNEL_BW_KEYS:
        val = _pos_bw_gbps(ch.get(key, JsonNull.NULL))
        if not val.present:
            continue
        default_val = _pos_bw_gbps(prof_ch.get(key, JsonNull.NULL))
        if not default_val.present or not math.isclose(val.value, default_val.value, rel_tol=1e-6, abs_tol=1e-6):
            return True
    return False


def _channel_key_is_caller_override(
    sku: str, ch_name: str, ch: Mapping[str, JsonValue], key: str,
) -> bool:
    """True when ``ch[key]`` is a positive bandwidth overriding the registered SKU default."""
    if not ch:
        return False
    val = _pos_bw_gbps(ch.get(key, JsonNull.NULL))
    if not val.present:
        return False
    prof_ch = _profile_channel(sku, ch_name)
    if not prof_ch:
        return True
    default_val = _pos_bw_gbps(prof_ch.get(key, JsonNull.NULL))
    return not default_val.present or not math.isclose(val.value, default_val.value, rel_tol=1e-6, abs_tol=1e-6)


def _resolve_directional_host_rates(
    direction: str,
    channel_sku: str,
    dev_rates: Mapping[str, float],
    ch: Mapping[str, JsonValue],
    p20: Mapping[str, float],
) -> tuple[Slot[float], str, bool, Slot[float], str, Slot[float], str]:
    """Resolve ``(service_bps, service_source, is_eff, phys_bps, phys_source, rc_phys_bps, rc_phys_source)``."""
    p20_svc = p20.get(f"{direction}_bps")
    p20_phys = p20.get(f"{direction}_physical_ceiling_bps")
    p20_rc_phys = p20.get(f"host_rc_{direction}_physical_ceiling_bps")
    dev_val = float(dev_rates.get(direction, 0.0) or 0.0)

    service_bps: Slot[float] = EMPTY_SLOT
    service_source = "missing"
    service_eff = False
    if dev_val > 0.0:
        if p20_svc and math.isclose(dev_val, float(p20_svc), rel_tol=1e-6, abs_tol=1e-6):
            service_bps, service_source, service_eff = Slot.of(float(p20_svc)), "l0_p20_calibrated", True
        else:
            service_bps, service_source, service_eff = Slot.of(dev_val), "explicit_device", True
    elif _channel_is_caller_override(channel_sku, direction, ch):
        bw, eff = _channel_bw_gbps(ch)
        if bw.present:
            service_bps, service_source, service_eff = Slot.of(bw.value * BYTES_PER_GB), "explicit_transfer_channel", eff
    elif p20_svc:
        service_bps, service_source, service_eff = Slot.of(float(p20_svc)), "l0_p20_calibrated", True
    else:
        bw, eff = _channel_bw_gbps(ch)
        if bw.present:
            service_bps, service_source, service_eff = Slot.of(bw.value * BYTES_PER_GB), "sku_transfer_channel", eff

    ch_peak = _pos_bw_gbps((ch or {}).get("uni_peak_bw_gbps", JsonNull.NULL)) if isinstance(ch, Mapping) else EMPTY_SLOT
    phys_bps: Slot[float] = EMPTY_SLOT
    phys_source = "missing"
    if _channel_key_is_caller_override(channel_sku, direction, ch, "uni_peak_bw_gbps") and ch_peak.present:
        phys_bps, phys_source = Slot.of(ch_peak.value * BYTES_PER_GB), "explicit_transfer_channel_peak"
    elif p20_phys:
        phys_bps, phys_source = Slot.of(float(p20_phys)), "l0_p20_certified_upper"
    elif ch_peak.present:
        phys_bps, phys_source = Slot.of(ch_peak.value * BYTES_PER_GB), "sku_transfer_channel_peak"
    elif service_bps.present:
        phys_bps, phys_source = service_bps, service_source
    if service_bps.present and (not phys_bps.present or service_bps.value > phys_bps.value):
        phys_bps, phys_source = service_bps, service_source

    ch_node_peak = _pos_bw_gbps((ch or {}).get("node_peak_bw_gbps", JsonNull.NULL)) if isinstance(ch, Mapping) else EMPTY_SLOT
    rc_phys_bps: Slot[float] = EMPTY_SLOT
    rc_phys_source = "missing"
    if _channel_key_is_caller_override(channel_sku, direction, ch, "node_peak_bw_gbps") and ch_node_peak.present:
        rc_phys_bps, rc_phys_source = Slot.of(ch_node_peak.value * BYTES_PER_GB), "explicit_transfer_channel_node_peak"
    elif p20_rc_phys:
        rc_phys_bps, rc_phys_source = Slot.of(float(p20_rc_phys)), "l0_p20_rc_certified_upper"
    elif ch_node_peak.present:
        rc_phys_bps, rc_phys_source = Slot.of(ch_node_peak.value * BYTES_PER_GB), "sku_transfer_channel_node_peak"

    return service_bps, service_source, service_eff, phys_bps, phys_source, rc_phys_bps, rc_phys_source


def resolve_sku_host_dma_rates(machine: Hardware | Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Resolve SKU-bound PCIe H2D/D2H service rates and physical ceilings separately.

    Precedence (service rate):
      1. Explicit ``device.rates`` (``h2d``, ``d2h``, ``host_memory``, ``host_vector``)
      2. Caller-overridden ``transfer_channels["h2d"|"d2h"]``
      3. Calibrated L0 ``P20_host_dma_sync`` (``host_h2d_bytes_per_s``, ``host_d2h_bytes_per_s``,
         ``host_rc_h2d_bytes_per_s``, ``pinned_*_startup_ns``)
      4. Registered SKU ``transfer_channels["h2d"|"d2h"]`` (PCIe Gen4/Gen5 & ``node_peak_bw_gbps``)

    Physical die and shared root-complex ceilings are published separately under
    ``*_physical_ceiling_bps`` / ``*_rc_physical_ceiling_bps`` with explicit provenance.
    """
    sku, dev_rates, tc = _extract_machine_host_fields(machine)
    # Derived SKUs inherit their base host channel and P20 calibration; price them identically.
    channel_sku = ascend_base_sku(sku)
    p20 = _cached_p20_metrics(channel_sku)
    h2d_ch = tc.get("h2d", {})
    d2h_ch = tc.get("d2h", {})

    (
        h2d_bps, h2d_source, h2d_effective,
        h2d_phys_bps, h2d_phys_source,
        h2d_rc_phys_bps, h2d_rc_phys_source,
    ) = _resolve_directional_host_rates("h2d", channel_sku, dev_rates, h2d_ch, p20)
    (
        d2h_bps, d2h_source, d2h_effective,
        d2h_phys_bps, d2h_phys_source,
        d2h_rc_phys_bps, d2h_rc_phys_source,
    ) = _resolve_directional_host_rates("d2h", channel_sku, dev_rates, d2h_ch, p20)

    host_mem_bps: Slot[float] = EMPTY_SLOT
    host_mem_source = "missing"
    if dev_rates.get("host_memory", 0.0) > 0.0:
        if p20.get("host_rc_h2d_bps") and math.isclose(
            dev_rates["host_memory"], float(p20["host_rc_h2d_bps"]), rel_tol=1e-6, abs_tol=1e-6,
        ):
            host_mem_bps, host_mem_source = Slot.of(float(p20["host_rc_h2d_bps"])), "l0_p20_rc"
        else:
            host_mem_bps, host_mem_source = Slot.of(dev_rates["host_memory"]), "explicit_device"
    elif p20.get("host_rc_h2d_bps"):
        host_mem_bps, host_mem_source = Slot.of(float(p20["host_rc_h2d_bps"])), "l0_p20_rc"
    else:
        for ch in (h2d_ch, d2h_ch):
            node_peak = (ch or {}).get("node_peak_bw_gbps") if isinstance(ch, Mapping) else None
            if node_peak is not None and not isinstance(node_peak, bool) and wire_number(node_peak, "catalog_numeric_value_invalid") > 0.0:
                host_mem_bps, host_mem_source = Slot.of(wire_number(node_peak, "catalog_numeric_value_invalid") * BYTES_PER_GB), "sku_transfer_channel"
                break

    host_vec_ops: Slot[float] = EMPTY_SLOT
    if dev_rates.get("host_vector", 0.0) > 0.0:
        host_vec_ops = Slot.of(dev_rates["host_vector"])
    elif host_mem_bps.present:
        host_vec_ops = Slot.of(host_mem_bps.value / HOST_BF16_BYTES)

    h2d_lat_us: Slot[float] = EMPTY_SLOT
    if p20.get("h2d_startup_ns"):
        h2d_lat_us = Slot.of(float(p20["h2d_startup_ns"]) / NS_PER_US)
    elif isinstance(h2d_ch, Mapping) and h2d_ch.get("alpha_us") is not None:
        h2d_lat_us = Slot.of(wire_number(h2d_ch["alpha_us"], "invalid_alpha_us"))

    d2h_lat_us: Slot[float] = EMPTY_SLOT
    if p20.get("d2h_startup_ns"):
        d2h_lat_us = Slot.of(float(p20["d2h_startup_ns"]) / NS_PER_US)
    elif isinstance(d2h_ch, Mapping) and d2h_ch.get("alpha_us") is not None:
        d2h_lat_us = Slot.of(wire_number(d2h_ch["alpha_us"], "invalid_alpha_us"))

    d2h_host_mem_bps: Slot[float] = EMPTY_SLOT
    if dev_rates.get("host_memory", 0.0) > 0.0:
        d2h_host_mem_bps = Slot.of(dev_rates["host_memory"])
    elif p20.get("host_rc_d2h_bps"):
        d2h_host_mem_bps = Slot.of(float(p20["host_rc_d2h_bps"]))
    elif isinstance(d2h_ch, Mapping):
        node_peak = d2h_ch.get("node_peak_bw_gbps")
        if node_peak is not None and not isinstance(node_peak, bool) and wire_number(node_peak, "catalog_numeric_value_invalid") > 0.0:
            d2h_host_mem_bps = Slot.of(wire_number(node_peak, "catalog_numeric_value_invalid") * BYTES_PER_GB)
    if not d2h_host_mem_bps.present:
        d2h_host_mem_bps = host_mem_bps

    ddr_candidates = [v.value for v in (h2d_bps, host_mem_bps) if v.present and v.value > 0.0]
    ddr_eff_gbps = (min(ddr_candidates) / BYTES_PER_GB) if ddr_candidates else JsonNull.NULL
    d2h_candidates = [v.value for v in (d2h_bps, d2h_host_mem_bps) if v.present and v.value > 0.0]
    ddr_d2h_eff_gbps = (min(d2h_candidates) / BYTES_PER_GB) if d2h_candidates else JsonNull.NULL
    return {
        "sku": sku,
        "h2d_bps": h2d_bps.value if h2d_bps.present else JsonNull.NULL,
        "d2h_bps": d2h_bps.value if d2h_bps.present else JsonNull.NULL,
        "h2d_service_bps": h2d_bps.value if h2d_bps.present else JsonNull.NULL,
        "d2h_service_bps": d2h_bps.value if d2h_bps.present else JsonNull.NULL,
        "h2d_service_source": h2d_source,
        "d2h_service_source": d2h_source,
        "h2d_physical_ceiling_bps": h2d_phys_bps.value if h2d_phys_bps.present else JsonNull.NULL,
        "d2h_physical_ceiling_bps": d2h_phys_bps.value if d2h_phys_bps.present else JsonNull.NULL,
        "h2d_physical_ceiling_source": h2d_phys_source,
        "d2h_physical_ceiling_source": d2h_phys_source,
        "h2d_rc_physical_ceiling_bps": h2d_rc_phys_bps.value if h2d_rc_phys_bps.present else JsonNull.NULL,
        "d2h_rc_physical_ceiling_bps": d2h_rc_phys_bps.value if d2h_rc_phys_bps.present else JsonNull.NULL,
        "h2d_rc_physical_ceiling_source": h2d_rc_phys_source,
        "d2h_rc_physical_ceiling_source": d2h_rc_phys_source,
        "host_memory_bps": host_mem_bps.value if host_mem_bps.present else JsonNull.NULL,
        "host_vector_ops_per_s": host_vec_ops.value if host_vec_ops.present else JsonNull.NULL,
        "h2d_latency_us": h2d_lat_us.value if h2d_lat_us.present else JsonNull.NULL,
        "d2h_latency_us": d2h_lat_us.value if d2h_lat_us.present else JsonNull.NULL,
        "h2d_source": h2d_source,
        "d2h_source": d2h_source,
        "host_memory_source": host_mem_source,
        "h2d_is_effective": h2d_effective,
        "d2h_is_effective": d2h_effective,
        "ddr_effective_bw_gbps": ddr_eff_gbps,
        "ddr_d2h_effective_bw_gbps": ddr_d2h_eff_gbps,
    }
