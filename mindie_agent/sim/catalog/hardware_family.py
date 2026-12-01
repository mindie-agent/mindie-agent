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
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.schema.common import ModelingError

_SUPPORTED_HW_FAMILIES = frozenset({"a2", "a3", "a5"})


_A5_FAMILY_TOKENS = (
    "arch35", "dav_3510", "3510", "950", "a5", "910_95",
    "9582", "9581", "9579", "958b", "9599",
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


@lru_cache(maxsize=P20_CACHE_MAXSIZE)
def _cached_p20_metrics(sku: str) -> dict[str, float | None]:
    """Read calibrated L0 ``P20_host_dma_sync`` rates for one SKU if registered."""
    if not sku:
        return {}
    try:
        from mindie_agent.sim.primitives.loader import load_primitives
        table = load_primitives(sku)
        cell = table.cell("P20_host_dma_sync")
    except TimeoutError:
        raise
    except (ModelingError, OSError, KeyError, ValueError):
        return {}
    out: dict[str, float | None] = {}
    for metric, key, phys_key in (
        ("host_h2d_bytes_per_s", "h2d_bps", "h2d_physical_ceiling_bps"),
        ("host_d2h_bytes_per_s", "d2h_bps", "d2h_physical_ceiling_bps"),
    ):
        try:
            band = cell.band(metric)
            if band.p50 is not None and float(band.p50) > 0.0:
                out[key] = float(band.p50)
            if band.certified_upper_capacity is not None and float(band.certified_upper_capacity) > 0.0:
                out[phys_key] = float(band.certified_upper_capacity)
        except ModelingError:
            continue
    for metric, key in (
        ("pinned_h2d_startup_ns", "h2d_startup_ns"),
        ("pinned_d2h_startup_ns", "d2h_startup_ns"),
    ):
        try:
            band = cell.band(metric)
            if band.p50 is not None and float(band.p50) > 0.0:
                out[key] = float(band.p50)
        except ModelingError:
            continue
    for metric, key, phys_key in (
        ("host_rc_h2d_bytes_per_s", "host_rc_h2d_bps", "host_rc_h2d_physical_ceiling_bps"),
        ("host_rc_d2h_bytes_per_s", "host_rc_d2h_bps", "host_rc_d2h_physical_ceiling_bps"),
    ):
        try:
            band = cell.band(metric)
            val = band.p50 if (band.p50 is not None and float(band.p50) > 0.0) else band.certified_upper_capacity
            if val is not None and float(val) > 0.0:
                out[key] = float(val)
            if band.certified_upper_capacity is not None and float(band.certified_upper_capacity) > 0.0:
                out[phys_key] = float(band.certified_upper_capacity)
        except ModelingError:
            continue
    return out


_HOST_CHANNEL_BW_KEYS = (
    ("solo_uni_bw_gbps", True),
    ("solo_effective_uni_bw_gbps", True),
    ("calibrated_uni_bw_gbps", True),
    ("effective_uni_bw_gbps", True),
    ("derived_uni_bw_gbps", True),
    ("uni_peak_bw_gbps", False),
)


def _pos_bw_gbps(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    parsed = float(value)
    return parsed if parsed > 0.0 else None


def _channel_bw_gbps(channel: Mapping[str, Any] | None) -> tuple[float | None, bool]:
    """Extract (bandwidth_gbps, is_effective) matching Hardware.host_solo_bw_gbps."""
    if not isinstance(channel, Mapping):
        return None, False
    if "effective_uni_bw_gbps" in channel and channel["effective_uni_bw_gbps"] is None:
        return None, False
    limits = [
        val for key in ("solo_uni_bw_gbps", "solo_effective_uni_bw_gbps")
        if (val := _pos_bw_gbps(channel.get(key))) is not None
    ]
    channel_eff = None
    for key in ("effective_uni_bw_gbps", "calibrated_uni_bw_gbps", "derived_uni_bw_gbps"):
        channel_eff = _pos_bw_gbps(channel.get(key))
        if channel_eff is not None:
            break
    if channel_eff is not None:
        limits.append(channel_eff)
    if limits:
        return min(limits), True
    peak = _pos_bw_gbps(channel.get("uni_peak_bw_gbps"))
    if peak is not None:
        return peak, False
    return None, False


def _profile_channel(sku: str, channel_name: str) -> Mapping[str, Any] | None:
    """Return the registered Ascend profile's baseline transfer-channel mapping."""
    if not sku:
        return None
    try:
        from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
        prof = ascend_profiles().get(sku)
    except TimeoutError:
        raise
    except (ImportError, OSError, KeyError, ValueError):
        return None
    if not isinstance(prof, Mapping):
        return None
    ch = (prof.get("transfer_channels") or {}).get(channel_name)
    return ch if isinstance(ch, Mapping) else None


def _as_channel_dict(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        try:
            return {str(k): v for k, v in dict(raw).items()}
        except (TypeError, ValueError):
            return None
    return None


def _extract_machine_host_fields(
    machine: Any,
) -> tuple[str, dict[str, float], dict[str, dict[str, Any]]]:
    """Extract ``(sku, device_rates, transfer_channels)`` from Hardware or dict."""
    if isinstance(machine, Mapping):
        sku = str(machine.get("sku") or "")
        dev = machine.get("device") if isinstance(machine.get("device"), Mapping) else {}
        if not dev and isinstance(machine.get("devices"), Sequence) and machine["devices"]:
            first = machine["devices"][0]
            dev = first if isinstance(first, Mapping) else {}
        rates = {
            str(k): float(v)
            for k, v in dict(dev.get("rates") or {}).items()
            if v is not None and not isinstance(v, bool)
        }
        raw_tc = machine.get("transfer_channels") or {}
        tc: dict[str, dict[str, Any]] = {}
        for k, v in dict(raw_tc).items():
            parsed = _as_channel_dict(v)
            if parsed is not None:
                tc[str(k)] = parsed
        return sku, rates, tc
    sku = str(getattr(machine, "sku", "") or "")
    dies = tuple(getattr(machine, "dies", ()) or ())
    rates = {
        str(k): float(v)
        for k, v in dict(getattr(dies[0], "rates", ()) or ()).items()
        if v is not None and not isinstance(v, bool)
    } if dies else {}
    raw_tc = getattr(machine, "transfer_channels", ()) or ()
    tc = {}
    for k, v in dict(raw_tc).items():
        parsed = _as_channel_dict(v)
        if parsed is not None:
            tc[str(k)] = parsed
    return sku, rates, tc


def _channel_is_caller_override(sku: str, ch_name: str, ch: Mapping[str, Any] | None) -> bool:
    """True when the machine's transfer channel differs from the registered profile default."""
    if not isinstance(ch, Mapping) or _channel_bw_gbps(ch)[0] is None:
        return False
    prof_ch = _profile_channel(sku, ch_name)
    if prof_ch is None:
        return True
    for key, _is_eff in _HOST_CHANNEL_BW_KEYS:
        val = _pos_bw_gbps(ch.get(key))
        if val is None:
            continue
        default_val = _pos_bw_gbps(prof_ch.get(key))
        if default_val is None or not math.isclose(val, default_val, rel_tol=1e-6, abs_tol=1e-6):
            return True
    return False


def _channel_key_is_caller_override(
    sku: str, ch_name: str, ch: Mapping[str, Any] | None, key: str,
) -> bool:
    """True when ``ch[key]`` is a positive bandwidth overriding the registered SKU default."""
    if not isinstance(ch, Mapping):
        return False
    val = _pos_bw_gbps(ch.get(key))
    if val is None:
        return False
    prof_ch = _profile_channel(sku, ch_name)
    if prof_ch is None:
        return True
    default_val = _pos_bw_gbps(prof_ch.get(key))
    return default_val is None or not math.isclose(val, default_val, rel_tol=1e-6, abs_tol=1e-6)


def _resolve_directional_host_rates(
    direction: str,
    channel_sku: str,
    dev_rates: Mapping[str, float],
    ch: Mapping[str, Any] | None,
    p20: Mapping[str, float | None],
) -> tuple[float | None, str, bool, float | None, str, float | None, str]:
    """Resolve ``(service_bps, service_source, is_eff, phys_bps, phys_source, rc_phys_bps, rc_phys_source)``."""
    p20_svc = p20.get(f"{direction}_bps")
    p20_phys = p20.get(f"{direction}_physical_ceiling_bps")
    p20_rc_phys = p20.get(f"host_rc_{direction}_physical_ceiling_bps")
    dev_val = float(dev_rates.get(direction, 0.0) or 0.0)

    service_bps: float | None = None
    service_source = "missing"
    service_eff = False
    if dev_val > 0.0:
        if p20_svc and math.isclose(dev_val, float(p20_svc), rel_tol=1e-6, abs_tol=1e-6):
            service_bps, service_source, service_eff = float(p20_svc), "l0_p20_calibrated", True
        else:
            service_bps, service_source, service_eff = dev_val, "explicit_device", True
    elif _channel_is_caller_override(channel_sku, direction, ch):
        bw, eff = _channel_bw_gbps(ch)
        if bw is not None:
            service_bps, service_source, service_eff = bw * BYTES_PER_GB, "explicit_transfer_channel", eff
    elif p20_svc:
        service_bps, service_source, service_eff = float(p20_svc), "l0_p20_calibrated", True
    else:
        bw, eff = _channel_bw_gbps(ch)
        if bw is not None:
            service_bps, service_source, service_eff = bw * BYTES_PER_GB, "sku_transfer_channel", eff

    ch_peak = _pos_bw_gbps((ch or {}).get("uni_peak_bw_gbps")) if isinstance(ch, Mapping) else None
    phys_bps: float | None = None
    phys_source = "missing"
    if _channel_key_is_caller_override(channel_sku, direction, ch, "uni_peak_bw_gbps") and ch_peak is not None:
        phys_bps, phys_source = ch_peak * BYTES_PER_GB, "explicit_transfer_channel_peak"
    elif p20_phys:
        phys_bps, phys_source = float(p20_phys), "l0_p20_certified_upper"
    elif ch_peak is not None:
        phys_bps, phys_source = ch_peak * BYTES_PER_GB, "sku_transfer_channel_peak"
    elif service_bps is not None:
        phys_bps, phys_source = service_bps, service_source
    if service_bps is not None and (phys_bps is None or service_bps > phys_bps):
        phys_bps, phys_source = service_bps, service_source

    ch_node_peak = _pos_bw_gbps((ch or {}).get("node_peak_bw_gbps")) if isinstance(ch, Mapping) else None
    rc_phys_bps: float | None = None
    rc_phys_source = "missing"
    if _channel_key_is_caller_override(channel_sku, direction, ch, "node_peak_bw_gbps") and ch_node_peak is not None:
        rc_phys_bps, rc_phys_source = ch_node_peak * BYTES_PER_GB, "explicit_transfer_channel_node_peak"
    elif p20_rc_phys:
        rc_phys_bps, rc_phys_source = float(p20_rc_phys), "l0_p20_rc_certified_upper"
    elif ch_node_peak is not None:
        rc_phys_bps, rc_phys_source = ch_node_peak * BYTES_PER_GB, "sku_transfer_channel_node_peak"

    return service_bps, service_source, service_eff, phys_bps, phys_source, rc_phys_bps, rc_phys_source


def resolve_sku_host_dma_rates(machine: Any) -> dict[str, Any]:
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
    channel_sku = str(DERIVED_ASCEND_SKUS.get(sku, {}).get("base", sku))
    p20 = _cached_p20_metrics(channel_sku)
    h2d_ch = tc.get("h2d")
    d2h_ch = tc.get("d2h")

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

    host_mem_bps: float | None = None
    host_mem_source = "missing"
    if dev_rates.get("host_memory", 0.0) > 0.0:
        if p20.get("host_rc_h2d_bps") and math.isclose(
            dev_rates["host_memory"], float(p20["host_rc_h2d_bps"]), rel_tol=1e-6, abs_tol=1e-6,
        ):
            host_mem_bps, host_mem_source = float(p20["host_rc_h2d_bps"]), "l0_p20_rc"
        else:
            host_mem_bps, host_mem_source = dev_rates["host_memory"], "explicit_device"
    elif p20.get("host_rc_h2d_bps"):
        host_mem_bps, host_mem_source = float(p20["host_rc_h2d_bps"]), "l0_p20_rc"
    else:
        for ch in (h2d_ch, d2h_ch):
            node_peak = (ch or {}).get("node_peak_bw_gbps") if isinstance(ch, Mapping) else None
            if node_peak is not None and not isinstance(node_peak, bool) and float(node_peak) > 0.0:
                host_mem_bps, host_mem_source = float(node_peak) * BYTES_PER_GB, "sku_transfer_channel"
                break

    host_vec_ops: float | None = None
    if dev_rates.get("host_vector", 0.0) > 0.0:
        host_vec_ops = dev_rates["host_vector"]
    elif host_mem_bps is not None:
        host_vec_ops = host_mem_bps / HOST_BF16_BYTES

    h2d_lat_us: float | None = None
    if p20.get("h2d_startup_ns"):
        h2d_lat_us = float(p20["h2d_startup_ns"]) / NS_PER_US
    elif isinstance(h2d_ch, Mapping) and h2d_ch.get("alpha_us") is not None:
        h2d_lat_us = float(h2d_ch["alpha_us"])

    d2h_lat_us: float | None = None
    if p20.get("d2h_startup_ns"):
        d2h_lat_us = float(p20["d2h_startup_ns"]) / NS_PER_US
    elif isinstance(d2h_ch, Mapping) and d2h_ch.get("alpha_us") is not None:
        d2h_lat_us = float(d2h_ch["alpha_us"])

    d2h_host_mem_bps: float | None = None
    if dev_rates.get("host_memory", 0.0) > 0.0:
        d2h_host_mem_bps = dev_rates["host_memory"]
    elif p20.get("host_rc_d2h_bps"):
        d2h_host_mem_bps = float(p20["host_rc_d2h_bps"])
    elif isinstance(d2h_ch, Mapping):
        node_peak = d2h_ch.get("node_peak_bw_gbps")
        if node_peak is not None and not isinstance(node_peak, bool) and float(node_peak) > 0.0:
            d2h_host_mem_bps = float(node_peak) * BYTES_PER_GB
    if d2h_host_mem_bps is None:
        d2h_host_mem_bps = host_mem_bps

    ddr_candidates = [v for v in (h2d_bps, host_mem_bps) if v is not None and v > 0.0]
    ddr_eff_gbps = (min(ddr_candidates) / BYTES_PER_GB) if ddr_candidates else None
    d2h_candidates = [v for v in (d2h_bps, d2h_host_mem_bps) if v is not None and v > 0.0]
    ddr_d2h_eff_gbps = (min(d2h_candidates) / BYTES_PER_GB) if d2h_candidates else None
    return {
        "sku": sku,
        "h2d_bps": h2d_bps,
        "d2h_bps": d2h_bps,
        "h2d_service_bps": h2d_bps,
        "d2h_service_bps": d2h_bps,
        "h2d_service_source": h2d_source,
        "d2h_service_source": d2h_source,
        "h2d_physical_ceiling_bps": h2d_phys_bps,
        "d2h_physical_ceiling_bps": d2h_phys_bps,
        "h2d_physical_ceiling_source": h2d_phys_source,
        "d2h_physical_ceiling_source": d2h_phys_source,
        "h2d_rc_physical_ceiling_bps": h2d_rc_phys_bps,
        "d2h_rc_physical_ceiling_bps": d2h_rc_phys_bps,
        "h2d_rc_physical_ceiling_source": h2d_rc_phys_source,
        "d2h_rc_physical_ceiling_source": d2h_rc_phys_source,
        "host_memory_bps": host_mem_bps,
        "host_vector_ops_per_s": host_vec_ops,
        "h2d_latency_us": h2d_lat_us,
        "d2h_latency_us": d2h_lat_us,
        "h2d_source": h2d_source,
        "d2h_source": d2h_source,
        "host_memory_source": host_mem_source,
        "h2d_is_effective": h2d_effective,
        "d2h_is_effective": d2h_effective,
        "ddr_effective_bw_gbps": ddr_eff_gbps,
        "ddr_d2h_effective_bw_gbps": ddr_d2h_eff_gbps,
    }
