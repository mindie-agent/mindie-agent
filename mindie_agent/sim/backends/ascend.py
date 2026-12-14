# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend capability input adapter.

[Role] Materialize SKU metadata into neutral devices, buffers and links.
[Invariants] The simulator sees explicit rates. Nominal vector issue and launch
  assumptions are exposed and can be overridden; they are never measurements.
  Machine transfer declarations merge by channel over the registered profile;
  explicit machine links replace generated links. Transfer-channel ``*_bw_gbps``
  and convenience ``inter_node_bw_gbps``/``intra_node_bw_gbps`` fields use a
  single canonical GB/s unit regardless of whether a ``topology_preset`` is set.
  Multi-tier 4P/8P and SuperPod links preserve every declared boundary; a
  measured channel rate resolves each generated tier once and a unity
  bandwidth utilization emits exactly the historical link key set.
[Timeouts & Locks] Bounded local metadata reads; no device context.
[Side-Effect Policy] No external writes or probes.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import cache, lru_cache
from math import isfinite
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import ClassVar, TypedDict

from mindie_agent.contracts.ascend_identity import resolve_ascend_sku as resolve_ascend_identity
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.device_input import (
    AIC_RATE_KEYS,
    AIV_RATE_KEYS,
    machine_device_defaults,
    merge_device_inputs,
    scale_explicit_placement_device,
)
from mindie_agent.sim.schema.device_input import (
    _deep_merge as _merge_nested,
)
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json
from mindie_agent.sim.schema.json_wire import (
    decode_json_object,
    encode_json,
    is_wire_null,
    normalize_json_object,
    parse_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)

from .ascend_channels import (
    _CONVENIENCE_FIELDS,
    A3_COMPACT_NODE_RANKS,
    A3_FULL_NODE_RANKS,
    DIRECT_MESH_RANKS,
    _apply_convenience,
    _caller_bandwidth_channels,
    _declared,
    _field,
    _first_declared,
    _generated_links,
    _merge_channels,
    _merge_mapping,
    default_ranks_per_node,
)
from .instruction_presets import expand_instruction_presets

# Named topology preset constants (preserving public preset contract).
# Utilization factors below are explicit nominal preset deratings applied ONLY
# to uncalibrated nominal peaks when no effective/calibrated channel bandwidth
# is supplied in ``profiles/ascend.json`` or L0 ``P18_hccl_collective_band``
# (see ``_ASSUMPTIONS["transfer_bandwidth_precedence"]``).
A2_STD_RANKS_PER_NODE = 8
A2_ROCE_PEAK_GBPS = 25.0
#: Nominal 200GbE RoCE wire-framing derating when uncalibrated (profiles/ascend.json).
A2_ROCE_UTIL = 0.80
A2_INTER_LATENCY_US = 10.0

A3_DIES_PER_PACKAGE = 2
A3_NODE_RANKS_COMPACT = A3_COMPACT_NODE_RANKS
A3_NODE_RANKS_FULL = A3_FULL_NODE_RANKS
A3_SUPERPOD_PACKAGES = 384
A3_SUPERPOD_RANKS = A3_SUPERPOD_PACKAGES * A3_DIES_PER_PACKAGE
A3_INTRA_PEAK_GBPS = 196.0
A3_INTRA_BI_PEAK_GBPS = 2 * A3_INTRA_PEAK_GBPS
#: Nominal A3 intra-node HCCS protocol framing derating when uncalibrated.
A3_INTRA_UTIL = 0.80
#: Nominal A3 multi-tier SuperPod UB/HCCS fabric derating when uncalibrated.
A3_SUPERPOD_UTIL = 0.70
A3_ROCE_PEAK_GBPS = 25.0
#: Nominal A3 inter-node RoCE wire-framing derating when uncalibrated.
A3_ROCE_UTIL = 0.80
A3_INTRA_LATENCY_US = 1.5
A3_INTER_NODE_LATENCY_US = 5.0
A3_SUPERPOD_LATENCY_US = 3.5
A3_INTER_POD_LATENCY_US = 10.0

A5_POD_RANKS_PER_NODE = 64
A5_POD_SUPERPOD_RANKS = 8192
A5_POD_INTRA_BW_GBPS = 800.0
#: Nominal A5 Pod intra-domain UB-Direct framing derating when uncalibrated.
A5_POD_INTRA_UTIL = 0.85
A5_POD_INTER_POD_BW_GBPS = 100.0
#: Nominal A5 inter-pod fabric derating when uncalibrated.
A5_POD_INTER_UTIL = 0.80
A5_POD_INTER_LATENCY_US = 4.5

A5_SERVER_RANKS_PER_NODE = 8
A5_SERVER_SUBGROUP_BW_GBPS = 560.0
A5_SERVER_NODE_BW_GBPS = 640.0
#: Nominal A5 Server intra-node UB-Direct framing derating when uncalibrated.
A5_SERVER_INTRA_UTIL = 0.85
A5_SERVER_INTER_BW_GBPS = 200.0
#: Nominal A5 Server inter-node RoCE/UB derating when uncalibrated.
A5_SERVER_INTER_UTIL = 0.80

A5_PCIE_RANKS_PER_NODE = 16
A5_PCIE_QUAD_BW_GBPS = 288.0
A5_PCIE_OCTA_BW_GBPS = 128.0

_BYTES_PER_GIB = 1024 ** 3
A5_DT_425_AIC_CORES = 28
A5_DT_486_AIC_CORES = 32
A5_DT_547_AIC_CORES = 36
A5_DT_96_GIB = 96
A5_DT_144_GIB = 144

class _DerivedSku(TypedDict):
    base: str
    aic_count: int
    memory_bytes: int


DERIVED_ASCEND_SKUS: dict[str, _DerivedSku] = {
    "Ascend950DT_425_96": {
        "base": "Ascend950DT_9582",
        "aic_count": A5_DT_425_AIC_CORES,
        "memory_bytes": A5_DT_96_GIB * _BYTES_PER_GIB,
    },
    "Ascend950DT_486_96": {
        "base": "Ascend950DT_9582",
        "aic_count": A5_DT_486_AIC_CORES,
        "memory_bytes": A5_DT_96_GIB * _BYTES_PER_GIB,
    },
    "Ascend950DT_547_96": {
        "base": "Ascend950DT_9582",
        "aic_count": A5_DT_547_AIC_CORES,
        "memory_bytes": A5_DT_96_GIB * _BYTES_PER_GIB,
    },
    "Ascend950DT_547_144": {
        "base": "Ascend950DT_9582",
        "aic_count": A5_DT_547_AIC_CORES,
        "memory_bytes": A5_DT_144_GIB * _BYTES_PER_GIB,
    },
}
A5_PCIE_NODE_BW_GBPS = 116.0
A5_PCIE_ROCE_PEAK_GBPS = 50.0
A5_PCIE_INTRA_LATENCY_US = 2.0
A5_PCIE_INTER_LATENCY_US = 8.0

_PRESERVED_TOPOLOGY_FIELDS = (
    "intra_bw_4p_gbps", "intra_bw_8p_gbps", "superpod_size", "max_dies",
    "superpod_bw_gbps", "inter_pod_bw_gbps", "superpod_latency_us",
    "inter_pod_latency_us", "topology_preset",
)
_TOPOLOGY_FIELDS = _CONVENIENCE_FIELDS | set(_PRESERVED_TOPOLOGY_FIELDS)
_PRESET_ARCH_PREFIXES = {"a2": "a2_", "a3": "a3_", "a5": "a5_"}


_ASSUMPTIONS = {
    "transfer_bandwidth_units": (
        "All *_bw_gbps convenience, preset, transfer_channels, and "
        "Link.capacity_gbps fields use canonical GB/s; *_bw_bytes_per_s fields "
        "use B/s and win over same-layer GB/s"
    ),
    "transfer_bandwidth_precedence": (
        "explicit machine.links > explicit transfer_channels channel bandwidth > "
        "convenience bytes_per_s > same-layer Gb/s > profile effective; within a "
        "channel explicit effective > explicit calibrated > explicit derived > "
        "explicit uni_peak, and null preserves unknown/disabled semantics. An "
        "effective/calibrated value resolves the tier's service capacity once: "
        "preset utilization derates only a nominal peak, and 4P/8P links inherit "
        "the measured node capacity"
    ),
    "transfer_channel_scope": (
        "Only d2d_intra_package, d2d_intra_node and d2d_inter_node generate "
        "device graph links. Other registered channels remain metadata; they "
        "do not override host/offload services or the P/D connector. Generated "
        "links retain per_port capacity unless semantics is explicitly declared."
    ),
    "topology_tiers": (
        "topology_preset supplies defaults only for fields not set explicitly; "
        "4P/8P subgroups and SuperPod domains are structural link boundaries, "
        "and bandwidth utilization scales the declared peak into service capacity"
    ),
}

ASCEND_TOPOLOGY_PRESETS: dict[str, JsonObject] = {
    "a2_standard": {
        "ranks_per_node": A2_STD_RANKS_PER_NODE, "dies_per_package": 1,
        "inter_node_bw_gbps": A2_ROCE_PEAK_GBPS,
        "inter_node_bw_util": A2_ROCE_UTIL,
        "inter_node_latency_us": A2_INTER_LATENCY_US,
    },
    "a3_8p": {
        "ranks_per_node": A3_NODE_RANKS_COMPACT,
        "dies_per_package": A3_DIES_PER_PACKAGE,
        "intra_bw_4p_gbps": A3_INTRA_PEAK_GBPS,
        "intra_node_bw_gbps": A3_INTRA_PEAK_GBPS,
        "intra_node_bw_util": A3_INTRA_UTIL,
        "inter_node_bw_gbps": A3_ROCE_PEAK_GBPS,
        "inter_node_bw_util": A3_ROCE_UTIL,
        "intra_node_latency_us": A3_INTRA_LATENCY_US,
        "inter_node_latency_us": A3_INTER_NODE_LATENCY_US,
    },
    "a3_16p": {
        "ranks_per_node": A3_NODE_RANKS_FULL,
        "dies_per_package": A3_DIES_PER_PACKAGE,
        "intra_bw_4p_gbps": A3_INTRA_PEAK_GBPS,
        "intra_bw_8p_gbps": A3_INTRA_PEAK_GBPS,
        "intra_node_bw_gbps": A3_INTRA_PEAK_GBPS,
        "intra_node_bw_util": A3_INTRA_UTIL,
        "inter_node_bw_gbps": A3_ROCE_PEAK_GBPS,
        "inter_node_bw_util": A3_ROCE_UTIL,
        "intra_node_latency_us": A3_INTRA_LATENCY_US,
        "inter_node_latency_us": A3_INTER_NODE_LATENCY_US,
    },
    "a3_superpod": {
        "ranks_per_node": A3_NODE_RANKS_FULL,
        "dies_per_package": A3_DIES_PER_PACKAGE,
        "superpod_size": A3_SUPERPOD_RANKS,
        "intra_node_bw_gbps": A3_INTRA_PEAK_GBPS,
        "intra_node_bw_util": A3_INTRA_UTIL,
        "superpod_bw_gbps": A3_INTRA_PEAK_GBPS,
        "inter_pod_bw_gbps": A3_ROCE_PEAK_GBPS,
        "inter_node_bw_util": A3_SUPERPOD_UTIL,
        "intra_node_latency_us": A3_INTRA_LATENCY_US,
        "inter_node_latency_us": A3_SUPERPOD_LATENCY_US,
        "inter_pod_latency_us": A3_INTER_POD_LATENCY_US,
    },
    "a5_pod": {
        "collective_protocols": {"alltoall": "concurrent", "alltoallv": "concurrent"},
        "ranks_per_node": A5_POD_RANKS_PER_NODE, "dies_per_package": 1,
        "superpod_size": A5_POD_SUPERPOD_RANKS,
        "intra_node_bw_gbps": A5_POD_INTRA_BW_GBPS,
        "intra_node_bw_util": A5_POD_INTRA_UTIL,
        "superpod_bw_gbps": A5_POD_INTRA_BW_GBPS,
        "inter_pod_bw_gbps": A5_POD_INTER_POD_BW_GBPS,
        "inter_node_bw_util": A5_POD_INTER_UTIL,
        "intra_node_latency_us": A3_INTRA_LATENCY_US,
        "inter_node_latency_us": A5_POD_INTER_LATENCY_US,
        "inter_pod_latency_us": A3_INTER_POD_LATENCY_US,
    },
    "a5_server": {
        "ranks_per_node": A5_SERVER_RANKS_PER_NODE, "dies_per_package": 1,
        "intra_bw_4p_gbps": A5_SERVER_SUBGROUP_BW_GBPS,
        "intra_bw_8p_gbps": A5_SERVER_NODE_BW_GBPS,
        "intra_node_bw_gbps": A5_SERVER_NODE_BW_GBPS,
        "intra_node_bw_util": A5_SERVER_INTRA_UTIL,
        "inter_node_bw_gbps": A5_SERVER_INTER_BW_GBPS,
        "inter_node_bw_util": A5_SERVER_INTER_UTIL,
        "intra_node_latency_us": A3_INTRA_LATENCY_US,
        "inter_node_latency_us": A3_INTER_NODE_LATENCY_US,
    },
    "a5_pcie_16p": {
        "ranks_per_node": A5_PCIE_RANKS_PER_NODE, "dies_per_package": 1,
        "intra_bw_4p_gbps": A5_PCIE_QUAD_BW_GBPS,
        "intra_bw_8p_gbps": A5_PCIE_OCTA_BW_GBPS,
        "intra_node_bw_gbps": A5_PCIE_NODE_BW_GBPS,
        "intra_node_bw_util": A5_SERVER_INTRA_UTIL,
        "inter_node_bw_gbps": A5_PCIE_ROCE_PEAK_GBPS,
        "inter_node_bw_util": A3_ROCE_UTIL,
        "intra_node_latency_us": A5_PCIE_INTRA_LATENCY_US,
        "inter_node_latency_us": A5_PCIE_INTER_LATENCY_US,
    },
}


_cache_profiles: Callable[[Callable[[], dict[str, JsonObject]]], Callable[[], dict[str, JsonObject]]] = cache


@_cache_profiles
def _profiles() -> dict[str, JsonObject]:
    path = Path(__file__).resolve().parents[1] / "_data" / "profiles" / "ascend.json"
    document = decode_json_object(path.read_text(encoding="utf-8"))
    return {sku: wire_mapping(value, f"ascend_profile_invalid:{sku}") for sku, value in document.items()}


def _section(record: Mapping[str, JsonValue], key: str) -> JsonObject:
    return wire_mapping(record.get(key, {}), f"ascend_profile_section_invalid:{key}")


def _text(value: JsonValue, key: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"ascend_profile_text_invalid:{key}")
    return value


@dataclass(frozen=True, slots=True)
class ResolvedSkuProfile:
    """An immutable hardware declaration with a separate ABI template identity."""

    schema: ClassVar[str] = "mindie-sim.resolved-sku-profile/1"
    sku: str
    abi_template_sku: str
    _declaration_json: str

    @classmethod
    def from_declaration(
        cls, sku: str, declaration: Mapping[str, JsonValue], *, abi_template_sku: str,
    ) -> ResolvedSkuProfile:
        return cls(sku, abi_template_sku, encode_json(normalize_json_object(declaration), compact=False, ensure_ascii=True))

    @classmethod
    def from_dict(cls, sku: str, raw: Mapping[str, JsonValue]) -> ResolvedSkuProfile:
        if raw.get("schema") != cls.schema:
            raise ModelingError(f"resolved_sku_profile_schema_unknown:{sku}:{raw.get('schema')}")
        if set(raw) - {"schema", "sku", "abi_template_sku", "profile", "aliases"}:
            raise ModelingError(f"resolved_sku_profile_mixed_schema:{sku}")
        template, profile = raw.get("abi_template_sku"), raw.get("profile")
        if raw.get("sku") != sku or not isinstance(template, str) or not template:
            raise ModelingError(f"resolved_sku_profile_identity_invalid:{sku}")
        if not isinstance(profile, dict):
            raise ModelingError(f"resolved_sku_profile_declaration_invalid:{sku}")
        allowed = {"architecture", "assumptions", "device", "dies_per_package", "num_nics",
                   "source", "transfer_channels", "physical_ranks_per_node", "ranks_per_node"}
        if set(profile) - allowed:
            raise ModelingError(f"resolved_sku_profile_mixed_schema:{sku}")
        anchor = _profiles().get(template)
        if anchor is None:
            raise ModelingError(f"resolved_sku_profile_abi_template_unknown:{sku}:{template}")
        try:
            device = _section(profile, "device")
            source = _section(profile, "source")
            calibration = _section(source, "calibration")
            architecture = profile["architecture"]
            arch = _section(device, "compute_arch")["preset"]
            core_counts = (device["compute_units"], _section(device, "resource_units")["vector"])
            clock = _section(source, "declaration")["configured_clock_mhz"]
            geometry = (*core_counts, device["memory_bytes"], profile["dies_per_package"],
                        profile["physical_ranks_per_node"])
            rates = _section(device, "rates")
            buffers = _section(device, "buffers")
            peaks = _section(device, "compute_peaks")
            channels = _section(profile, "transfer_channels")
            capture_uri = calibration["capture_uri"]
            hbm_rate = rates["hbm"]
            if (
                (architecture, arch) != (anchor["architecture"], _section(_section(anchor, "device"), "compute_arch")["preset"])
                or any(type(count) is not int or count <= 0 for count in geometry)
                or isinstance(clock, bool) or not isinstance(clock, (int, float)) or not isfinite(clock) or clock <= 0
                or isinstance(hbm_rate, bool) or not isinstance(hbm_rate, (int, float)) or not isfinite(hbm_rate) or hbm_rate <= 0
                or not peaks or not buffers or not channels
                or not capture_uri or is_wire_null(capture_uri) or type(calibration["calibrated"]) is not bool
                or calibration["source_sku"] != sku or calibration["anchor_sku"] != template
            ):
                raise ModelingError(f"resolved_sku_profile_declaration_invalid:{sku}")
        except (KeyError, TypeError) as exc:
            raise ModelingError(f"resolved_sku_profile_declaration_invalid:{sku}:{exc}") from exc
        return cls.from_declaration(sku, profile, abi_template_sku=template)

    @property
    def declaration(self) -> JsonObject:
        return decode_json_object(self._declaration_json)

    def to_dict(self) -> JsonObject:
        return {"schema": self.schema, "sku": self.sku, "abi_template_sku": self.abi_template_sku,
                "profile": self.declaration}


_SCOPED_PROFILES: ContextVar[tuple[ResolvedSkuProfile, ...]] = ContextVar("onboarding_profiles", default=())
_REGISTERED_PROFILES: dict[str, ResolvedSkuProfile] = {}
_SKU_REGISTRY_LOCK = RLock()
_MAX_SKU_PROFILE_BYTES = 50 * 1024**2
_SKU_FILE_CACHE_MAXSIZE = 8


def read_sku_profile_file(path: str | Path) -> dict[str, JsonObject]:
    target = Path(path)
    try:
        if not target.is_file():
            raise ModelingError(f"custom_hardware_sku_file_not_found:{target}")
        if target.stat().st_size > _MAX_SKU_PROFILE_BYTES:
            raise ModelingError(f"custom_hardware_sku_file_too_large:{target}")
        with target.open(encoding="utf-8") as stream:
            data = parse_json(stream.read())
    except TimeoutError:
        raise
    except (OSError, UnicodeError, ValueError) as error:
        raise ModelingError(f"custom_hardware_sku_file_unreadable:{target}:{error}") from error
    if not isinstance(data, dict):
        raise ModelingError(f"custom_hardware_sku_file_must_be_mapping:{target}")
    if "skus" in data and any(not key.startswith("_") and key != "skus" for key in data):
        raise ModelingError(f"custom_hardware_sku_file_mixed_schema:{target}")
    entries = data.get("skus", data)
    if not isinstance(entries, dict):
        raise ModelingError(f"custom_hardware_skus_record_must_be_mapping:{target}")
    result: dict[str, JsonObject] = {}
    for name, raw in entries.items():
        if str(name).startswith("_"):
            continue
        if not name.strip():
            raise ModelingError(f"custom_hardware_sku_name_invalid:{name}")
        if not isinstance(raw, dict):
            raise ModelingError(f"custom_hardware_sku_spec_invalid:{name}")
        result[name.strip()] = raw
    return result


def parse_resolved_sku_profile(
    sku: str, raw: Mapping[str, JsonValue],
) -> tuple[ResolvedSkuProfile, tuple[str, ...]]:
    resolved = ResolvedSkuProfile.from_dict(sku, raw)
    aliases = wire_array(raw.get("aliases", []), f"resolved_sku_profile_aliases_invalid:{sku}")
    names: list[str] = []
    for alias in aliases:
        if not isinstance(alias, str) or not alias.strip():
            raise ModelingError(f"resolved_sku_profile_aliases_invalid:{sku}")
        names.append(alias.strip())
    return resolved, tuple(names)


_cache_file_profiles: Callable[
    [Callable[[str, int, int], dict[str, ResolvedSkuProfile]]], Callable[[str, int, int], dict[str, ResolvedSkuProfile]],
] = lru_cache(maxsize=_SKU_FILE_CACHE_MAXSIZE)


@_cache_file_profiles
def _file_sku_profiles(path: str, _mtime_ns: int, _size: int) -> dict[str, ResolvedSkuProfile]:
    registry: dict[str, ResolvedSkuProfile] = {}
    for sku, raw in read_sku_profile_file(path).items():
        if "schema" not in raw:
            continue
        resolved, aliases = parse_resolved_sku_profile(sku, raw)
        for name in (sku, *aliases):
            for key in (name, name.lower()):
                if key in registry and registry[key] != resolved:
                    raise ModelingError(f"resolved_sku_profile_alias_collision:{key}")
                registry[key] = resolved
    return registry


def resolved_custom_sku_profiles() -> dict[str, ResolvedSkuProfile]:
    """Read versioned profiles and aliases from the registry, file and active scope."""
    with _SKU_REGISTRY_LOCK:
        records = _REGISTERED_PROFILES.copy()
    path = os.environ.get("MINDIE_SIM_CUSTOM_SKUS")
    if path:
        try:
            stat = Path(path).stat()
        except TimeoutError:
            raise
        except FileNotFoundError as exc:
            raise ModelingError(f"custom_hardware_sku_file_not_found:{path}") from exc
        except OSError as exc:
            raise ModelingError(f"custom_hardware_sku_file_unreadable:{path}:{exc}") from exc
        records.update(_file_sku_profiles(path, stat.st_mtime_ns, stat.st_size))
    for profile in _SCOPED_PROFILES.get():
        records[profile.sku] = records[profile.sku.lower()] = profile
    return records


def resolved_custom_sku_profile(sku: str) -> Slot[ResolvedSkuProfile]:
    custom = resolved_custom_sku_profiles().get(sku.strip().lower())
    return Slot.of(custom) if custom is not None else EMPTY_SLOT


def profiles() -> dict[str, JsonObject]:
    """Return independent declarations for the registered Ascend SKUs."""
    return {
        **deepcopy(_profiles()),
        **{sku: row.declaration for sku, row in resolved_custom_sku_profiles().items()
           if sku == row.sku and sku not in _profiles()},
    }


def profile(sku: str) -> Slot[JsonObject]:
    """Return an independent declaration for a registered Ascend SKU."""
    entry = _profiles().get(sku)
    if entry is not None:
        return Slot.of(deepcopy(entry))
    custom = resolved_custom_sku_profile(sku)
    return Slot.of(custom.value.declaration) if custom.present else EMPTY_SLOT


def _freeze_profile(profile: JsonObject) -> FrozenJsonMapping:
    record = freeze_json(profile)
    if not isinstance(record, FrozenJsonMapping):
        raise ModelingError("ascend_profile_mapping_required")
    return record


_SKU_CACHE_MAXSIZE = 64
_cache_profile: Callable[
    [Callable[[str], Slot[FrozenJsonMapping]]], Callable[[str], Slot[FrozenJsonMapping]],
] = lru_cache(maxsize=_SKU_CACHE_MAXSIZE)


@_cache_profile
def _builtin_profile_spec(sku: str) -> Slot[FrozenJsonMapping]:
    profile = _profiles().get(sku)
    return Slot.of(_freeze_profile(profile)) if profile is not None else EMPTY_SLOT


def profile_spec(sku: str) -> Slot[FrozenJsonMapping]:
    """Return a read-only declaration for a registered Ascend SKU."""
    builtin = _builtin_profile_spec(sku)
    if builtin.present:
        return builtin
    custom = resolved_custom_sku_profile(sku)
    return Slot.of(_freeze_profile(custom.value.declaration)) if custom.present else EMPTY_SLOT


_RatesAndModes = tuple[Mapping[str, float], Mapping[str, tuple[str, float]]]
_cache_rates: Callable[
    [Callable[[str], _RatesAndModes]], Callable[[str], _RatesAndModes],
] = lru_cache(maxsize=_SKU_CACHE_MAXSIZE)


@_cache_rates
def _builtin_device_rates_and_modes(sku: str) -> _RatesAndModes:
    return _device_rates_and_modes(_profiles()[sku])


def profile_device_rates_and_modes(sku: str) -> _RatesAndModes:
    """Return read-only registry rates and service modes for a SKU."""
    if sku in _profiles():
        return _builtin_device_rates_and_modes(sku)
    return _device_rates_and_modes(profile(sku).value_or({}))


def _device_rates_and_modes(profile: Mapping[str, JsonValue]) -> _RatesAndModes:
    device = _section(profile, "device")
    rates = MappingProxyType({
        key: wire_number(value, f"ascend_profile_rate_invalid:{key}")
        for key, value in _section(device, "rates").items()
    })
    modes: dict[str, tuple[str, float]] = {}
    for name, value in _section(device, "service_modes").items():
        mode = wire_mapping(value, f"ascend_profile_mode_invalid:{name}")
        modes[name] = (_text(mode["resource"], name), wire_number(mode["rate"], name))
    return rates, MappingProxyType(modes)


def resolve_ascend_sku(hardware: str) -> tuple[str, Slot[str]]:
    """Resolve a case-insensitive Ascend SKU or alias and its topology preset."""
    name = hardware.strip().lower()
    identity = resolve_ascend_identity(name)
    if identity is not None and identity[0] in _profiles():
        sku, preset = identity
        return sku, Slot.of(preset) if preset is not None else EMPTY_SLOT
    for sku in (*_profiles(), *DERIVED_ASCEND_SKUS):
        canonical = sku.lower()
        if name in (canonical, canonical.removeprefix("ascend")):
            return sku, EMPTY_SLOT
        if sku in DERIVED_ASCEND_SKUS:
            compact = canonical.removeprefix("ascend950dt_")
            if name.replace("-", "_").removeprefix("ascend") in (compact, f"950dt_{compact}"):
                return sku, EMPTY_SLOT
    custom = resolved_custom_sku_profile(name)
    if custom.present:
        return custom.value.sku, EMPTY_SLOT
    raise ModelingError(f"unknown_hardware_sku:{hardware}")


def ascend_base_sku(sku: str) -> str:
    derivation = DERIVED_ASCEND_SKUS.get(sku)
    return derivation["base"] if derivation is not None else sku


def ascend_ranks_per_node(sku: str, topology_preset: Slot[str] = EMPTY_SLOT) -> int:
    """Return physical node width independent of the number of requested ranks."""
    declaration = profile(sku)
    if not declaration.present:
        raise ModelingError(f"sku_not_registered:{sku}:declare_device_geometry")
    return _profile_ranks_per_node(sku, topology_preset, declaration.value)


def _profile_ranks_per_node(sku: str, topology_preset: Slot[str], declaration: Mapping[str, JsonValue]) -> int:
    sku_width = default_ranks_per_node(sku)
    wide_preset = sku == "Ascend910_9382" and topology_preset.value_or("") in {"a3_16p", "a3_superpod"}
    if not wide_preset and sku in _profiles() and sku.startswith("Ascend910_93") and sku_width == A3_COMPACT_NODE_RANKS:
        return sku_width
    preset = ASCEND_TOPOLOGY_PRESETS.get(topology_preset.value, {}) if topology_preset.present else {}
    return wire_integer(_first_declared(
        _field(preset, "ranks_per_node"), _field(declaration, "physical_ranks_per_node"),
        _field(declaration, "ranks_per_node"), default_ranks_per_node(sku),
    ), "ascend_ranks_per_node_invalid")


def registered_matrix_capability(
    sku: str, arch_family: str, declared: Mapping[str, JsonValue],
) -> JsonObject:
    """Recover SKU-specific matrix modes for a neutral profile declaration."""
    profile = _profiles().get(sku)
    if profile is None or profile["architecture"] != arch_family:
        return {}
    arch = _section(_section(profile, "device"), "compute_arch")
    if _field(declared, "preset") not in (JsonNull.NULL, "", arch["preset"]):
        return {}
    return {key: arch[key] for key in ("preset", "representations", "native_compute")
            if key in arch}


def _preset(raw: Mapping[str, JsonValue]) -> tuple[JsonObject, JsonObject]:
    name = _field(raw, "topology_preset")
    if is_wire_null(name):
        return dict(raw), {}
    if not isinstance(name, str) or name not in ASCEND_TOPOLOGY_PRESETS:
        raise ModelingError(f"ascend_topology_preset_unknown:{name}")
    preset = deepcopy(ASCEND_TOPOLOGY_PRESETS[name])
    merged = {**preset, **{key: value for key, value in raw.items()
                          if key != "topology_preset"}}
    merged["topology_preset"] = name
    return merged, preset


_MHZ_TO_HZ = 1_000_000.0


_EMPTY_RECORD: Mapping[str, JsonValue] = MappingProxyType({})


def apply_observed_aicore_clock(
    device: JsonObject, profile: Mapping[str, JsonValue], *,
    reference_mhz: Slot[float] = EMPTY_SLOT, explicit: Mapping[str, JsonValue] = _EMPTY_RECORD,
) -> JsonObject:
    """Convert clock-bound rates from their declared clock to an observed clock."""
    observed_value = _field(device, "observed_aicore_freq_mhz")
    if is_wire_null(observed_value):
        return device
    observed = _positive_float(observed_value, "observed_aicore_freq_mhz_invalid")
    reference_value = device.get("aicore_freq_mhz", reference_mhz.value if reference_mhz.present else JsonNull.NULL)
    if is_wire_null(reference_value):
        reference_value = _section(_section(profile, "source"), "declaration")["configured_clock_mhz"]
    reference = _positive_float(reference_value, "aicore_freq_mhz_invalid")
    ratio = observed / reference
    clock: JsonObject = {"observed_aicore_freq_mhz": observed, "aicore_freq_mhz": observed}
    explicit_arch = _section(explicit, "compute_arch")
    if ratio == 1 and "clock_hz" in explicit_arch:
        return {**device, **clock}
    data = deepcopy(device)
    data.update(clock)
    if "clock_hz" not in explicit_arch:
        arch = wire_mapping(data.setdefault("compute_arch", {}), "ascend_compute_arch_invalid")
        arch["clock_hz"] = observed * _MHZ_TO_HZ
    if ratio == 1:
        return data
    explicit_rates = _section(explicit, "rates")
    explicit_peaks = _section(explicit, "compute_peaks")
    explicit_modes = _section(explicit, "service_modes")
    clock_rates = (AIC_RATE_KEYS | AIV_RATE_KEYS | {"mte2"}) - {"scalar_store_issue"}
    peaks = _section(data, "compute_peaks")
    for name, peak in peaks.items():
        if name not in explicit_peaks:
            peaks[name] = wire_number(peak, name) * ratio
    rates = _section(data, "rates")
    for name, rate in rates.items():
        if name in clock_rates and name not in explicit_rates:
            rates[name] = wire_number(rate, name) * ratio
    for name, value in _section(data, "service_modes").items():
        mode = wire_mapping(value, f"ascend_service_mode_invalid:{name}")
        resource = mode.get("resource")
        if (isinstance(resource, str) and resource in clock_rates and resource not in explicit_rates
                and name not in {"mte2_aic_dram", "mte2_aiv_dram"}
                and "rate" not in _section(explicit_modes, name)):
            mode["rate"] = wire_number(mode["rate"], name) * ratio
    explicit_services = _section(explicit_arch, "instruction_services")
    for name, value in _section(_section(data, "compute_arch"), "instruction_services").items():
        if name == "gm_hbm_cacheline_128b" or (name == "vbitsort32" and "clock_hz" in explicit_arch):
            continue
        service = wire_mapping(value, f"ascend_instruction_service_invalid:{name}")
        declared = explicit_services.get(name)
        explicit_service = declared if isinstance(declared, dict) else {}
        if "per_owner_rate" in explicit_service or "issue_ns" in explicit_service:
            continue
        if "clock_hz" in service:
            if "clock_hz" not in explicit_service:
                service["clock_hz"] = wire_number(service["clock_hz"], name) * ratio
        elif "per_owner_rate" in service and "scale_with" not in service:
            service["per_owner_rate"] = wire_number(service["per_owner_rate"], name) * ratio
    return data


def _materialize_device(
    device: JsonObject, profile: Mapping[str, JsonValue], sku: str, explicit: Mapping[str, JsonValue],
) -> JsonObject:
    base = _section(profile, "device")
    if "compute_units" in explicit or "resource_units" in explicit:
        base_aic = wire_integer(base["compute_units"], "ascend_profile_aic_invalid")
        base_aiv = wire_integer(_section(base, "resource_units")["vector"], "ascend_profile_aiv_invalid")
        new_aic = wire_integer(device["compute_units"], "compute_units_must_be_positive")
        if new_aic < 1:
            raise ModelingError("compute_units_must_be_positive")
        device = deepcopy(device)
        scale_explicit_placement_device(device, explicit, new_aic, base_aic, base_aiv)
    materialized = expand_instruction_presets(device, profile, sku)
    decl_mhz = _field(_section(_section(profile, "source"), "declaration"), "configured_clock_mhz")
    if not is_wire_null(decl_mhz):
        materialized = deepcopy(materialized)
        arch = wire_mapping(materialized.setdefault("compute_arch", {}), "ascend_compute_arch_invalid")
        if not _declared(arch, "clock_hz"):
            arch["clock_hz"] = wire_number(decl_mhz, "configured_clock_mhz") * _MHZ_TO_HZ
    return apply_observed_aicore_clock(materialized, profile, explicit=explicit)


def materialize(
    raw: Mapping[str, JsonValue], *, resolved_profile: Slot[ResolvedSkuProfile] = EMPTY_SLOT,
) -> JsonObject:
    raw = normalize_json_object(raw)
    if _first_declared(_field(raw, "sku_profile")) is not JsonNull.NULL:
        raise ModelingError("sku_profile_unsupported:declare_device_rates_peaks_and_buffers")
    requested = _text(raw["sku"], "sku")
    if resolved_profile.present:
        sku = resolved_profile.value.sku
        alias_preset: Slot[str] = EMPTY_SLOT
        if requested != sku:
            raise ModelingError(f"resolved_sku_profile_sku_mismatch:{requested}:{sku}")
        declaration = resolved_profile.value.declaration
    else:
        sku, alias_preset = resolve_ascend_sku(requested)
        found = profile(sku)
        if not found.present:
            raise ModelingError(f"sku_not_registered:{sku}:declare_device_geometry")
        declaration = found.value
    raw = {**raw, "sku": sku, "topology_preset": _first_declared(
        _field(raw, "topology_preset"), alias_preset.value if alias_preset.present else JsonNull.NULL,
    )}
    merged, preset = _preset(raw)
    preset_active = bool(preset)
    arch_low = str(declaration.get("architecture") or "").strip().lower()
    preset_name = _field(merged, "topology_preset")
    if (isinstance(preset_name, str) and preset_name and arch_low in _PRESET_ARCH_PREFIXES
            and not preset_name.startswith(_PRESET_ARCH_PREFIXES[arch_low])):
        raise ModelingError(f"ascend_topology_preset_incompatible:{raw['sku']}:{preset_name}")
    explicit_device = merge_device_inputs(machine_device_defaults(merged), _section(merged, "device"))
    device = merge_device_inputs(_section(declaration, "device"), explicit_device)
    canonical_width = _profile_ranks_per_node(sku, Slot.of(preset_name) if isinstance(preset_name, str) else EMPTY_SLOT, declaration)
    ranks_explicit = bool(raw.get("ranks_per_node_explicit", "ranks_per_node" in raw))
    compact_a3 = arch_low == "a3" and canonical_width == A3_COMPACT_NODE_RANKS
    phys_rpn = (canonical_width if compact_a3 else
                wire_integer(_first_declared(_field(raw, "physical_ranks_per_node"), canonical_width), "ascend_physical_width_invalid"))
    if preset_active and not ranks_explicit:
        merged["ranks_per_node"] = phys_rpn
    channels, explicit, declared = _merge_channels(merged, declaration)
    bw_caller = _caller_bandwidth_channels(raw)
    _apply_convenience(raw, preset, channels, explicit, declared)
    data: JsonObject = {
        **merged, "device": _materialize_device(device, declaration, sku, explicit_device),
        "architecture": declaration["architecture"],
    }
    for field_name in ("devices", "dies"):
        if field_name in merged:
            records = [
                wire_mapping(record, f"ascend_placement_invalid:{field_name}")
                for record in wire_array(merged[field_name], f"ascend_placements_invalid:{field_name}")
            ]
            data[field_name] = [
                _materialize_device(
                    merge_device_inputs(device, record), declaration, sku,
                    merge_device_inputs(explicit_device, record),
                ) for record in records
            ]
    records_value = merged.get("devices", merged.get("dies", []))
    records_count = len(wire_array(records_value, "ascend_device_records_invalid"))
    count = wire_integer(merged.get("num_devices", records_count or 1), "num_devices_invalid")
    per_node = wire_integer(merged.get("ranks_per_node", min(count, phys_rpn)), "ranks_per_node_invalid")
    phys_rpn = max(phys_rpn, per_node)
    per_package = wire_integer(
        merged.get("dies_per_package", declaration["dies_per_package"]), "dies_per_package_invalid",
    )
    data.update(
        ranks_per_node=per_node,
        physical_ranks_per_node=phys_rpn,
        ranks_per_node_explicit=ranks_explicit,
        dies_per_package=per_package,
    )
    if "collective_protocols" not in raw:
        is_ub_domain = (
            preset_name == "a5_pod"
            or (not preset and per_node <= DIRECT_MESH_RANKS and count <= per_node)
        )
        if "links" in raw or not is_ub_domain:
            data.pop("collective_protocols", None)
        elif sku.startswith("Ascend950"):
            data["collective_protocols"] = {
                "alltoall": "concurrent", "alltoallv": "concurrent"}
    if "links" not in raw:
        data["links"] = [link for link in _generated_links(
            merged, raw, preset, channels, count, per_package, per_node, explicit, bw_caller, declared,
        )]
        optical = channels["d2d_inter_node"]
        if (merged.get("topology_preset") == "a3_superpod"
                and optical["protocol"] == "HCCS_OPTICAL_SUPERPOD"
                and "bi_peak_bw_gbps" not in declared.get("d2d_inter_node", set())):
            bi_peak = max(A3_INTRA_BI_PEAK_GBPS, wire_number(optical["uni_peak_bw_gbps"], "uni_peak_bw_gbps"))
            optical["bi_peak_bw_gbps"] = bi_peak
            optical["effective_bi_bw_gbps"] = bi_peak * wire_number(optical["bw_utilization"], "bw_utilization")
        for tier, key in (("d2d_intra_4p", "intra_bw_4p_gbps"),
                          ("d2d_intra_8p", "intra_bw_8p_gbps")):
            if tier in explicit and not _declared(raw, key):
                data[key] = _field(channels[tier], "uni_peak_bw_gbps")
    data["transfer_channels"] = {name: channel for name, channel in channels.items()}
    profile_source = deepcopy(_section(declaration, "source"))
    caller_source = _section(raw, "source")
    caller_cal = _section(caller_source, "calibration")
    calibration = _section(profile_source, "calibration")
    calibrated = bool(calibration.get("calibrated", False))
    rate_provenance = _first_declared(_field(calibration, "rate_provenance"),
        "silicon_calibrated" if calibrated else "declared_nominal")
    source_sku = str(_first_declared(_field(calibration, "source_sku"), sku))
    anchor_sku = str(_first_declared(_field(calibration, "anchor_sku"), source_sku))
    calibration.update(calibrated=bool(calibrated),
                       rate_provenance=rate_provenance,
                       source_sku=source_sku,
                       anchor_sku=anchor_sku)
    calibration = _merge_nested(calibration, caller_cal)
    if (_declared(caller_cal, "calibrated")
            and "rate_provenance" not in caller_cal):
        calibration["rate_provenance"] = (
            "silicon_calibrated" if bool(caller_cal["calibrated"])
            else "declared_nominal")
    if "anchor_sku" not in caller_cal and "source_sku" in caller_cal:
        calibration["anchor_sku"] = str(caller_cal["source_sku"])
    data["source"] = _merge_mapping(
        profile_source, {**caller_source, "calibration": calibration})
    data["assumptions"] = {
        **_section(declaration, "assumptions"), **_section(raw, "assumptions"), **_ASSUMPTIONS}
    for field_name in _CONVENIENCE_FIELDS:
        if "links" not in raw or field_name not in raw:
            data.pop(field_name, None)
    return data


def normalize_ascend_machine(raw: Mapping[str, JsonValue]) -> JsonObject:
    """Public adapter entry point for an Ascend machine declaration."""
    return materialize(raw)
