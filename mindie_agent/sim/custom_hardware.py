# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Custom hardware SKU registry, archetype templates and machine construction.

[Role] Declare hardware archetype templates and register/resolve/build custom
  Ascend/NPU hardware SKU definitions for what-if simulations.
[Invariants] Registry updates remain process-local and reversible via clear/unregister.
[Timeouts & Locks] Pure in-memory registry and JSON file loading.
[Side-Effect Policy] Mutates only the in-memory custom SKU registry."""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from mindie_agent.sim.backends import parse_hardware as _parse_hardware
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
from mindie_agent.sim.schema.device_input import (
    placement_node_groups,
    placement_node_order_groups,
    placement_package_groups,
)
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import group_link_record

_DEFAULT_ARCHETYPE = "ascend_dual_die_ub"
_TEMPLATE_SKU = "CUSTOM_SKU_TEMPLATE"


HARDWARE_ARCHETYPE_TEMPLATES: dict[str, dict[str, Any]] = {
    "ascend_dual_die_ub": {
        "arch_family": "Custom_Ascend_UB", "dies_per_package": 2, "ranks_per_node": 64,
        "superpod_size": 8192, "hbm_gb": 144.0, "hbm_bw_gbps": 4000.0,
        "cube_fp16_tflops": 600.0, "cube_fp8_tflops": 1200.0, "vector_fp32_tflops": 28.0,
        "aic_count": 32, "aiv_count": 64, "l2_mb": 192.0, "ub_kb": 256.0,
        "l1_kb": 1024.0, "l0a_kb": 64.0, "l0b_kb": 64.0, "l0c_kb": 256.0,
        "intra_package_bw_gbps": 800.0, "intra_node_bw_gbps": 800.0,
        "superpod_bw_gbps": 800.0, "inter_node_bw_gbps": 800.0,
        "inter_pod_bw_gbps": 100.0, "intra_node_bw_util": 0.85,
        "inter_node_bw_util": 0.80, "intra_package_latency_us": 0.9,
        "intra_node_latency_us": 1.5, "inter_node_latency_us": 4.5,
        "inter_pod_latency_us": 10.0, "launch_us": 4.0, "clock_mhz": 1650.0,
    },
    "ascend_dual_die_server": {
        "arch_family": "Custom_Ascend_Server", "dies_per_package": 2, "ranks_per_node": 16,
        "hbm_gb": 64.0, "hbm_bw_gbps": 1600.0, "cube_fp16_tflops": 376.0,
        "cube_fp8_tflops": 752.0, "vector_fp32_tflops": 23.5, "aic_count": 24,
        "aiv_count": 48, "l2_mb": 192.0, "ub_kb": 192.0, "l1_kb": 512.0,
        "l0a_kb": 64.0, "l0b_kb": 64.0, "l0c_kb": 128.0,
        "intra_package_bw_gbps": 392.0, "intra_bw_4p_gbps": 392.0,
        "intra_bw_8p_gbps": 392.0, "intra_node_bw_gbps": 392.0,
        "inter_node_bw_gbps": 50.0, "intra_node_bw_util": 0.80,
        "inter_node_bw_util": 0.80, "intra_package_latency_us": 1.0,
        "intra_node_latency_us": 1.5, "inter_node_latency_us": 5.0,
        "launch_us": 4.0, "clock_mhz": 1800.0,
    },
    "ascend_single_die": {
        "arch_family": "Custom_Ascend_SingleDie", "dies_per_package": 1,
        "ranks_per_node": 8, "hbm_gb": 64.0, "hbm_bw_gbps": 1600.0,
        "cube_fp16_tflops": 313.0, "cube_fp8_tflops": 626.0,
        "vector_fp32_tflops": 19.5, "aic_count": 24, "aiv_count": 48,
        "l2_mb": 192.0, "ub_kb": 192.0, "l1_kb": 512.0, "l0a_kb": 64.0,
        "l0b_kb": 64.0, "l0c_kb": 128.0, "intra_node_bw_gbps": 196.0,
        "inter_node_bw_gbps": 25.0, "intra_node_bw_util": 0.70,
        "inter_node_bw_util": 0.80, "intra_node_latency_us": 2.0,
        "inter_node_latency_us": 10.0, "launch_us": 4.5, "clock_mhz": 1800.0,
    },
    "generic_accelerator": {
        "arch_family": "Custom_Accelerator", "dies_per_package": 1,
        "ranks_per_node": 8, "hbm_gb": 80.0, "hbm_bw_gbps": 2000.0,
        "cube_fp16_tflops": 500.0, "cube_fp8_tflops": 1000.0,
        "vector_fp32_tflops": 32.0, "aic_count": 32, "aiv_count": 64,
        "l2_mb": 64.0, "ub_kb": 192.0, "l1_kb": 512.0, "l0a_kb": 64.0,
        "l0b_kb": 64.0, "l0c_kb": 128.0, "intra_node_bw_gbps": 300.0,
        "inter_node_bw_gbps": 50.0, "intra_node_bw_util": 0.80,
        "inter_node_bw_util": 0.80, "intra_node_latency_us": 2.0,
        "inter_node_latency_us": 5.0, "launch_us": 4.0, "clock_mhz": 1650.0,
    },
}


_FIELD_DOCS: dict[str, str] = {
    "sku": "Stable custom identifier; arbitrary private text, no vendor name required.",
    "archetype": "Structural template key from HARDWARE_ARCHETYPE_TEMPLATES.",
    "arch_family": "Neutral architecture label used only as provenance.",
    "dies_per_package": "Integer dies (simulated devices) in one physical package.",
    "ranks_per_node": "Integer dies (ranks) sharing one node fabric.",
    "superpod_size": "Maximum dies in one declared superpod fabric.",
    "max_dies": "Alias for superpod_size when declaring the largest fabric group.",
    "hbm_gb": "HBM capacity per die in decimal GB (10^9 bytes).",
    "hbm_bw_gbps": "Aggregate HBM bandwidth per die in decimal GB/s (10^9 bytes/s).",
    "cube_fp16_tflops": "FP16/BF16 matrix throughput in TFLOPS (10^12 FLOP/s).",
    "cube_fp8_tflops": "FP8 matrix throughput in TFLOPS; omitted means twice cube_fp16_tflops.",
    "cube_int4_tflops": "Optional INT4 matrix throughput in TFLOPS; sets the int4 peak.",
    "fp4_tflops": "Alias for cube_int4_tflops for agents that label the format FP4.",
    "vector_fp32_tflops": "Declared FP32 vector throughput in 10^12 elementary ops/s.",
    "clock_mhz": "Core clock frequency in MHz (materialized onto compute_arch.clock_hz).",
    "aic_count": "Matrix compute units per die (cube scheduling owners).",
    "aiv_count": "Vector compute units per die (vector scheduling owners).",
    "l2_mb": "Shared L2 capacity per die in MiB (2^20 bytes).",
    "ub_kb": "Unified-buffer capacity per vector unit in KiB (2^10 bytes).",
    "l1_kb": "L1 capacity per matrix unit in KiB.",
    "l0a_kb": "L0A operand-buffer capacity per matrix unit in KiB.",
    "l0b_kb": "L0B operand-buffer capacity per matrix unit in KiB.",
    "l0c_kb": "L0C accumulator capacity per matrix unit in KiB.",
    "mte1_bw_gbps": "Optional L1-to-L0 bandwidth in GB/s; omitted scales from HBM.",
    "mte2_bw_gbps": "Optional read bandwidth in GB/s; sets both AIC and AIV supplies.",
    "mte3_bw_gbps": "Optional write bandwidth in GB/s; omitted scales from HBM.",
    "fixpipe_bw_gbps": "Optional accumulator write-out bandwidth in GB/s.",
    "intra_package_bw_gbps": "Peak die-to-die package bandwidth in decimal GB/s.",
    "intra_bw_4p_gbps": "Four-package group bandwidth in decimal GB/s.",
    "intra_bw_8p_gbps": "Eight-package group bandwidth in decimal GB/s.",
    "intra_node_bw_gbps": "Peak node-fabric bandwidth in GB/s before intra_node_bw_util.",
    "superpod_bw_gbps": "Superpod-fabric bandwidth in GB/s before inter_node_bw_util.",
    "inter_node_bw_gbps": "Peak inter-node bandwidth in GB/s before inter_node_bw_util.",
    "inter_pod_bw_gbps": "Peak inter-pod bandwidth in GB/s before inter_node_bw_util.",
    "intra_node_bw_util": "Usable fraction in (0, 1] of node-fabric bandwidth.",
    "inter_node_bw_util": "Usable fraction in (0, 1] of inter-node and pod fabric.",
    "intra_package_latency_us": "Per-hop package-fabric latency in microseconds.",
    "intra_node_latency_us": "Per-hop node-fabric latency in microseconds.",
    "inter_node_latency_us": "Per-hop inter-node fabric latency in microseconds.",
    "inter_pod_latency_us": "Per-hop inter-pod fabric latency in microseconds.",
    "launch_us": "Host submission service per ordinary kernel in microseconds.",
    "capability": (
        "Optional representation/native-compute/cast/path declaration, or a "
        "mapping with an architecture preset. Omitted means the builder derives "
        "only the native modes implied by the synthetic peaks; no data path is "
        "invented."
    ),
}


_AGENT_USAGE_HINT = (
    "Copy this template, change 'sku' and only the key specs you know, remove keys "
    "beginning with '_', then call register_custom_hardware_sku(sku, spec) or pass "
    "the dictionary as hardware to compose_case. An untracked "
    "private file can be loaded by setting MINDIE_SIM_CUSTOM_SKUS to its JSON path."
)


def _plain_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ModelingError(f"custom_hardware_mapping_required:{context}")
    return {key: item for key, item in value.items()
            if not str(key).startswith("_")}


def _resolve_archetype(
    spec: Mapping[str, Any], archetype: str | None,
    *, prefer_spec_archetype: bool = False,
) -> str:
    templates = HARDWARE_ARCHETYPE_TEMPLATES
    declared = spec.get("archetype")
    if archetype is None:
        chosen = declared or _DEFAULT_ARCHETYPE
    elif (prefer_spec_archetype and archetype == _DEFAULT_ARCHETYPE
          and declared in templates):
        chosen = declared
    else:
        chosen = archetype
    if chosen not in templates:
        raise ModelingError(f"unknown_hardware_archetype:{chosen}")
    return str(chosen)


def _canonicalize_aliases(mapping: dict[str, Any]) -> dict[str, Any]:
    result = dict(mapping)
    if "max_dies" in result:
        max_dies = result.pop("max_dies")
        if result.get("superpod_size") is None:
            result["superpod_size"] = max_dies
        elif max_dies is not None and result["superpod_size"] != max_dies:
            raise ModelingError(
                f"custom_hardware_superpod_size_conflict:{result['superpod_size']}:{max_dies}"
            )
    return result


def _merge_inputs(
    spec: Mapping[str, Any], archetype: str | None, overrides: Mapping[str, Any],
    *, prefer_spec_archetype: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if not isinstance(spec, Mapping):
        raise ModelingError("custom_hardware_spec_must_be_mapping")
    explicit = _canonicalize_aliases(_plain_mapping(spec, "spec"))
    explicit.update(_canonicalize_aliases(_plain_mapping(overrides, "overrides")))
    resolved = _resolve_archetype(
        spec, archetype, prefer_spec_archetype=prefer_spec_archetype,
    )
    merged = deepcopy(HARDWARE_ARCHETYPE_TEMPLATES[resolved])
    merged.update(explicit)
    merged["archetype"] = resolved
    return resolved, merged, explicit


def export_hardware_sku_template(
    archetype: str = "ascend_dual_die_ub", *, include_schema_docs: bool = True,
) -> dict[str, Any]:
    """Return a fresh, agent-editable template for one structural archetype."""
    templates = HARDWARE_ARCHETYPE_TEMPLATES
    if archetype not in templates:
        raise ModelingError(f"unknown_hardware_archetype:{archetype}")
    template: dict[str, Any] = {
        "sku": _TEMPLATE_SKU,
        "archetype": archetype,
        **deepcopy(templates[archetype]),
    }
    if include_schema_docs:
        template["_field_docs"] = dict(_FIELD_DOCS)
        template["_agent_usage_hint"] = _AGENT_USAGE_HINT
    return template


_MAX_METADATA_BYTES = 50 * 1024**2


_CUSTOM_SKU_REGISTRY: dict[str, dict[str, Any]] = {}
_CUSTOM_SKU_CANONICAL: dict[str, str] = {}


def _positive_float(value: Any, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or float(value) <= 0.0):
        raise ModelingError(f"custom_hardware_positive_required:{name}:{value}")
    return float(value)


def _nonnegative_float(value: Any, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or float(value) < 0.0):
        raise ModelingError(f"custom_hardware_nonnegative_required:{name}:{value}")
    return float(value)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"custom_hardware_positive_integer_required:{name}:{value}")
    return int(value)


def _utilization(value: Any, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not 0.0 < float(value) <= 1.0):
        raise ModelingError(f"custom_hardware_utilization_out_of_range:{name}:{value}")
    return float(value)


def _rate_from(
    explicit: Mapping[str, Any], merged: Mapping[str, Any], gbps_key: str,
    bytes_key: str, fallback: float,
) -> float:
    if gbps_key in explicit and explicit[gbps_key] is not None:
        return _positive_float(explicit[gbps_key], gbps_key) * 1e9
    if bytes_key in explicit and explicit[bytes_key] is not None:
        return _positive_float(explicit[bytes_key], bytes_key)
    return fallback


_FORMAT_BITS = {
    "bf16": 16, "fp16": 16, "fp32": 32, "hf32": 32, "fp8": 8,
    "fp8_e4m3": 8, "fp8_e5m2": 8, "int8": 8, "int4": 4,
}


def _neutral_capability(peaks: Mapping[str, Any]) -> dict[str, Any]:
    """Declare exactly the synthetic native modes this template's peaks imply.

    A neutral template is not a vendor SKU. It gets native modes for the
    formats it already prices, plus payload representations; it gets no cast
    rules, data paths or runtime implementations unless the caller declares
    them explicitly.
    """
    representations: dict[str, Any] = {}
    native_compute: dict[str, Any] = {}
    def provenance() -> dict[str, Any]:
        return {
            "kind": "neutral_custom_template",
            "basis": "synthetic rates declared by this template; no vendor SKU, "
                     "measured capability or runtime implementation is implied",
        }
    needs_int_accumulator = False
    for name in sorted(peaks):
        bits = _FORMAT_BITS.get(name)
        if bits is None:
            raise ModelingError(f"custom_hardware_unknown_peak_format:{name}")
        integer = name.startswith("int")
        accumulator = "int32" if integer else "fp32"
        needs_int_accumulator = needs_int_accumulator or integer
        roles = ["storage", "transfer", "operand"]
        if not integer:
            roles.append("accumulator")
        representations[name] = {
            "bits": bits, "roles": roles,
            "alignment_bytes": max(1, bits // 8),
            "provenance": provenance(),
        }
        native_compute[f"{name}_x_{name}_acc_{accumulator}"] = {
            "kind": "matrix", "operands": [name],
            "accumulators": [accumulator], "unit": "cube",
            "provenance": provenance(),
        }
    if needs_int_accumulator:
        representations.setdefault("int32", {
            "bits": 32, "roles": ["storage", "transfer", "accumulator"],
            "alignment_bytes": 4, "provenance": provenance(),
        })
    return {"representations": representations, "native_compute": native_compute}


def _validate_fields(merged: Mapping[str, Any], explicit: Mapping[str, Any]) -> None:
    for key in ("hbm_gb", "hbm_bw_gbps", "cube_fp16_tflops", "vector_fp32_tflops"):
        _positive_float(merged.get(key), key)
    for key in ("cube_fp8_tflops", "cube_int4_tflops", "fp4_tflops",
                "mte1_bw_gbps", "mte2_bw_gbps", "mte2_aic_bw_gbps",
                "mte2_aiv_bw_gbps", "mte3_bw_gbps", "fixpipe_bw_gbps"):
        if explicit.get(key) is not None:
            _positive_float(explicit[key], key)
    for key in ("aic_count", "aiv_count", "dies_per_package", "ranks_per_node"):
        _positive_int(merged.get(key), key)
    for key in ("l2_mb", "ub_kb", "l1_kb", "l0a_kb", "l0b_kb", "l0c_kb"):
        _positive_float(merged.get(key), key)
    for key in ("intra_package_latency_us", "intra_node_latency_us",
                "inter_node_latency_us", "inter_pod_latency_us", "launch_us"):
        if merged.get(key) is not None:
            _nonnegative_float(merged[key], key)
    for key in ("intra_package_bw_util", "intra_node_bw_util", "inter_node_bw_util"):
        if key != "intra_package_bw_util" or merged.get(key) is not None:
            _utilization(merged.get(key), key)
    superpod = merged.get("superpod_size", merged.get("max_dies"))
    if superpod is not None:
        _positive_int(superpod, "superpod_size")
    for key in ("intra_package_bw_gbps", "intra_bw_4p_gbps", "intra_bw_8p_gbps",
                "intra_node_bw_gbps", "superpod_bw_gbps", "inter_node_bw_gbps",
                "inter_pod_bw_gbps"):
        value = merged.get(key)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))
                                  or not math.isfinite(float(value))
                                  or float(value) < 0.0):
            raise ModelingError(f"custom_hardware_bandwidth_invalid:{key}:{value}")
    capability = explicit.get("capability")
    if capability is not None:
        if not isinstance(capability, Mapping):
            raise ModelingError("custom_hardware_capability_must_be_mapping")
        ComputeArchSpec.from_mapping(dict(capability),
                                     source="custom_hardware_capability")


def _derived_device_fields(
    merged: Mapping[str, Any], explicit: Mapping[str, Any],
) -> dict[str, Any]:
    hbm_bytes_per_s = float(merged["hbm_bw_gbps"]) * 1e9
    fp16_flops = float(merged["cube_fp16_tflops"]) * 1e12
    fp8_explicit = explicit.get("cube_fp8_tflops")
    fp8_flops = (float(fp8_explicit) * 1e12 if fp8_explicit is not None
                 else 2.0 * fp16_flops)
    int4_tflops = next((float(explicit[key]) for key in
                        ("cube_int4_tflops", "fp4_tflops")
                        if explicit.get(key) is not None), None)
    peaks = {
        "bf16": fp16_flops, "fp16": fp16_flops,
        "fp32": fp16_flops / 4.0, "hf32": fp16_flops / 2.0,
        "fp8": fp8_flops, "fp8_e4m3": fp8_flops, "fp8_e5m2": fp8_flops,
        "int8": fp8_flops,
    }
    if int4_tflops is not None:
        peaks["int4"] = int4_tflops * 1e12
    mte1 = _rate_from(explicit, merged, "mte1_bw_gbps", "mte1_bw_bytes_per_s", 2.0 * hbm_bytes_per_s)
    mte2_common = (float(explicit["mte2_bw_gbps"]) * 1e9 if explicit.get("mte2_bw_gbps") is not None
                   else explicit.get("mte2_bw_bytes_per_s"))
    mte2_aic = _rate_from(explicit, merged, "mte2_aic_bw_gbps", "mte2_aic_bw_bytes_per_s",
                          float(mte2_common) if mte2_common is not None else hbm_bytes_per_s)
    mte2_aiv = _rate_from(explicit, merged, "mte2_aiv_bw_gbps", "mte2_aiv_bw_bytes_per_s",
                          float(mte2_common) if mte2_common is not None else 2.0 * hbm_bytes_per_s)
    return {
        "compute_peaks": peaks,
        "rates": {
            "hbm": hbm_bytes_per_s, "vector": float(merged["vector_fp32_tflops"]) * 1e12,
            "mte1": mte1, "mte2": float(mte2_common) if mte2_common is not None else mte2_aic,
            "mte2_aic": mte2_aic, "mte2_aiv": mte2_aiv,
            "mte3": _rate_from(explicit, merged, "mte3_bw_gbps", "mte3_bw_bytes_per_s", 2.0 * hbm_bytes_per_s),
            "fixpipe": _rate_from(explicit, merged, "fixpipe_bw_gbps", "fixpipe_bw_bytes_per_s",
                                  2.0 * hbm_bytes_per_s),
        },
    }


_CHANNEL_SCOPES: dict[str, str] = {
    "intra_package": "package",
    "intra_4p": "node",
    "intra_8p": "node",
    "intra_node": "node",
    "superpod": "cross_node",
    "inter_pod": "cross_node",
    "inter_node": "cross_node",
}


def _fabric_links(merged: Mapping[str, Any], placements) -> list[dict[str, Any]]:
    intra_util = float(merged["intra_node_bw_util"])
    inter_util = float(merged["inter_node_bw_util"])
    intra_latency = float(merged.get("intra_node_latency_us", 0.0))
    node_latency = float(merged.get("inter_node_latency_us", 0.0))
    dies_per_package = int(merged["dies_per_package"])
    superpod_size = int(merged.get("superpod_size", merged.get("max_dies")) or 0)
    superpod_bw = float(merged.get("superpod_bw_gbps") or 0.0)
    inter_bw = float(merged.get("inter_node_bw_gbps") or 0.0)
    tiers = [
        ("intra_package", placement_package_groups(placements), merged.get("intra_package_bw_gbps"),
         1.0, float(merged.get("intra_package_latency_us", intra_latency))),
        ("intra_4p", placement_node_groups(placements, 4 * dies_per_package),
         merged.get("intra_bw_4p_gbps"), intra_util, intra_latency),
        ("intra_8p", placement_node_groups(placements, 8 * dies_per_package),
         merged.get("intra_bw_8p_gbps"), intra_util, intra_latency),
        ("intra_node", placement_node_groups(placements), merged.get("intra_node_bw_gbps"),
         intra_util, intra_latency),
    ]
    if superpod_size:
        pods = placement_node_order_groups(placements, superpod_size)
        tiers.append(("superpod", pods, superpod_bw, inter_util, node_latency))
        if len(pods) > 1:
            if not superpod_bw:
                tiers.append(("inter_node", pods, inter_bw, inter_util, node_latency))
            tiers.append(("inter_pod", placement_node_order_groups(placements),
                          merged.get("inter_pod_bw_gbps"), inter_util,
                          float(merged.get("inter_pod_latency_us", node_latency))))
        else:
            tiers.append(("inter_node", pods, min(inter_bw, superpod_bw) if superpod_bw else inter_bw,
                          inter_util, node_latency))
    else:
        tiers.append(("inter_node", placement_node_order_groups(placements), inter_bw,
                      inter_util, node_latency))
    return [
        group_link_record(f"{prefix}:{members[0]}", members, f"d2d_{channel}",
                          "direct" if channel == "intra_package" else "shared",
                          float(peak), float(peak) * util, latency, scope=_CHANNEL_SCOPES[channel])
        for channel, domains, peak, util, latency in tiers if peak and float(peak) > 0.0
        for prefix in ["z_fallback:inter_node" if channel == "inter_node" else channel]
        for _, members in domains if len(members) > 1
    ]


def _device_mapping(
    merged: Mapping[str, Any], explicit: Mapping[str, Any],
) -> dict[str, Any]:
    derived = _derived_device_fields(merged, explicit)
    capability = explicit.get("capability")
    if capability is None:
        capability = merged.get("capability")
    if capability is None:
        compute_arch = _neutral_capability(derived["compute_peaks"])
    elif not isinstance(capability, Mapping):
        raise ModelingError("custom_hardware_capability_must_be_mapping")
    else:
        compute_arch = dict(capability)
    if compute_arch.get("clock_hz") is None:
        if explicit.get("clock_hz") is not None:
            compute_arch["clock_hz"] = _positive_float(explicit["clock_hz"], "clock_hz")
        elif explicit.get("clock_mhz") is not None:
            compute_arch["clock_hz"] = _positive_float(explicit["clock_mhz"], "clock_mhz") * 1e6
        elif merged.get("clock_hz") is not None:
            compute_arch["clock_hz"] = _positive_float(merged["clock_hz"], "clock_hz")
        elif merged.get("clock_mhz") is not None:
            compute_arch["clock_hz"] = _positive_float(merged["clock_mhz"], "clock_mhz") * 1e6
    aiv = int(merged["aiv_count"])
    aic = int(merged["aic_count"])
    buffers = {
        "l2": int(round(float(merged["l2_mb"]) * 1024**2)),
        "l1": int(round(float(merged["l1_kb"]) * 1024)),
        "l0a": int(round(float(merged["l0a_kb"]) * 1024)),
        "l0b": int(round(float(merged["l0b_kb"]) * 1024)),
        "l0c": int(round(float(merged["l0c_kb"]) * 1024)),
        "ub": int(round(float(merged["ub_kb"]) * 1024)),
    }
    return {
        "memory_bytes": int(round(float(merged["hbm_gb"]) * 1e9)),
        "compute_peaks": derived["compute_peaks"],
        "rates": derived["rates"],
        "buffers": buffers,
        "compute_units": aic,
        "resource_units": {"vector": aiv, "mte1": aic, "mte2": aic,
                           "mte2_aic": aic, "mte2_aiv": aiv, "mte3": aiv,
                           "fixpipe": aic},
        "buffer_units": {"l2": 1, "l1": aic, "l0a": aic, "l0b": aic,
                         "l0c": aic, "ub": aiv},
        "launch_us": float(merged.get("launch_us", 0.0) or 0.0),
        "compute_arch": compute_arch,
    }


def parse_hardware(machine: Mapping[str, Any]) -> Hardware:
    """Parse a materialized machine mapping through the neutral schema."""
    if not isinstance(machine, Mapping):
        raise ModelingError("custom_hardware_machine_must_be_mapping")
    return _parse_hardware(machine)


def build_custom_hardware_machine(
    spec: Mapping[str, Any], *, num_devices: int = 8,
    archetype: str | None = None, **overrides: Any,
) -> dict[str, Any]:
    """Materialize a complete neutral machine mapping from partial key specs."""
    resolved, merged, explicit = _merge_inputs(spec, archetype, overrides)
    _positive_int(num_devices, "num_devices")
    _validate_fields(merged, explicit)
    count = int(num_devices)
    dies_per_package = int(merged["dies_per_package"])
    ranks_per_node = int(merged["ranks_per_node"])
    launched = float(merged.get("launch_us", 0.0) or 0.0)
    device = _device_mapping(merged, explicit)
    device["launch_us"] = launched
    placements = [(rank, rank // ranks_per_node, rank // dies_per_package) for rank in range(count)]
    dies = [{"rank": rank, "node": node, "package": package} for rank, node, package in placements]
    links = _fabric_links(merged, placements)
    sku = str(merged.get("sku") or _TEMPLATE_SKU)
    hardware_key = str(merged.get("hardware_key") or sku)
    assumptions = {
        "custom_hardware": f"neutral structural template {resolved}",
        "units": "hbm_gb is decimal GB; *_bw_gbps is decimal GB/s; "
                 "*_tflops is 10^12 FLOP/s; latencies are microseconds",
        "derived": "cube_fp8 defaults to twice cube_fp16; MTE supplies scale "
                   "with HBM when omitted",
        "capability": "native modes cover exactly the synthetic peaks unless "
                      "the caller supplies an explicit capability",
        "topology": "links are declared shared group capacities; equal-member "
                    "routing prefers intra-node before inter-node",
    }
    declared_assumptions = merged.get("assumptions")
    if isinstance(declared_assumptions, Mapping):
        assumptions.update({str(key): str(value)
                            for key, value in declared_assumptions.items()})
    machine: dict[str, Any] = {
        "name": sku,
        "sku": sku,
        "hardware_key": hardware_key,
        "arch_family": str(merged["arch_family"]),
        "architecture": str(merged["arch_family"]),
        "archetype": resolved,
        "num_devices": count,
        "ranks_per_node": ranks_per_node,
        "dies_per_package": dies_per_package,
        "device": device,
        "dies": dies,
        "links": links,
        "assumptions": assumptions,
    }
    superpod = merged.get("superpod_size", merged.get("max_dies"))
    if superpod is not None:
        machine["superpod_size"] = int(superpod)
        machine["max_dies"] = int(superpod)
    parse_hardware(machine)
    return machine


def _canonical_for(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    stripped = name.strip()
    for key in (stripped, stripped.lower()):
        canonical = _CUSTOM_SKU_CANONICAL.get(key)
        if canonical is not None:
            return canonical
    return None


def _remove_canonical(canonical: str) -> bool:
    removed = False
    for key, mapped in list(_CUSTOM_SKU_CANONICAL.items()):
        if mapped == canonical:
            _CUSTOM_SKU_CANONICAL.pop(key, None)
            _CUSTOM_SKU_REGISTRY.pop(key, None)
            removed = True
    if _CUSTOM_SKU_REGISTRY.pop(canonical, None) is not None:
        removed = True
    _CUSTOM_SKU_CANONICAL.pop(canonical, None)
    return removed


def _extract_aliases(spec: Mapping[str, Any], aliases: Sequence[str]) -> tuple[str, ...]:
    declared = spec.get("aliases", ())
    if declared is None:
        declared = ()
    if isinstance(declared, str) or not isinstance(declared, Sequence):
        raise ModelingError(f"custom_hardware_aliases_invalid:{declared}")
    combined = list(aliases or ()) + list(declared)
    result, seen = [], set()
    for alias in combined:
        if not isinstance(alias, str) or not alias.strip():
            raise ModelingError(f"custom_hardware_alias_invalid:{alias}")
        value = alias.strip()
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _normalize_profile(
    sku: str, spec: Mapping[str, Any], *, archetype: str | None,
    aliases: Sequence[str],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if not isinstance(sku, str) or not sku.strip():
        raise ModelingError(f"custom_hardware_sku_invalid:{sku}")
    if not isinstance(spec, Mapping):
        raise ModelingError(f"custom_hardware_spec_must_be_mapping:{sku}")
    raw = _plain_mapping(spec, f"spec:{sku}")
    raw.pop("aliases", None)
    resolved, merged, explicit = _merge_inputs(
        raw, archetype, {}, prefer_spec_archetype=True,
    )
    _validate_fields(merged, explicit)
    profile = dict(raw)
    profile["sku"] = sku.strip()
    profile["archetype"] = resolved
    return profile, _extract_aliases(spec, aliases)


def _store_profile(profile: Mapping[str, Any], aliases: Sequence[str]) -> None:
    canonical = str(profile["sku"])
    _remove_canonical(canonical)
    stored = deepcopy(dict(profile))
    _CUSTOM_SKU_REGISTRY[canonical] = stored
    _CUSTOM_SKU_CANONICAL[canonical] = canonical
    keys = {canonical, canonical.lower()}
    for alias in aliases:
        keys.add(str(alias))
        keys.add(str(alias).lower())
    for key in keys:
        if key:
            _CUSTOM_SKU_REGISTRY[key] = stored
            _CUSTOM_SKU_CANONICAL[key] = canonical


def register_custom_hardware_sku(
    sku: str, spec: Mapping[str, Any], *,
    archetype: str = "ascend_dual_die_ub", aliases: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate, normalize, and register one private custom SKU."""
    profile, all_aliases = _normalize_profile(
        sku, spec, archetype=archetype, aliases=aliases,
    )
    _store_profile(profile, all_aliases)
    return deepcopy(profile)


def unregister_custom_hardware_sku(sku: str) -> bool:
    """Remove one canonical SKU and every alias registered for it."""
    canonical = _canonical_for(sku)
    if canonical is None:
        return False
    return _remove_canonical(canonical)


def clear_custom_hardware_skus() -> None:
    """Drop every in-memory custom SKU (environment files remain untouched)."""
    _CUSTOM_SKU_REGISTRY.clear()
    _CUSTOM_SKU_CANONICAL.clear()


def _read_sku_file(path: str | Path) -> dict[str, Mapping[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise ModelingError(f"custom_hardware_sku_file_not_found:{target}")
    if target.stat().st_size > _MAX_METADATA_BYTES:
        raise ModelingError(f"custom_hardware_sku_file_too_large:{target}")
    try:
        with target.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except TimeoutError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelingError(f"custom_hardware_sku_file_unreadable:{target}:{error}") from error
    if not isinstance(data, Mapping):
        raise ModelingError(f"custom_hardware_sku_file_must_be_mapping:{target}")
    entries: Any = data.get("skus", data)
    if not isinstance(entries, Mapping):
        raise ModelingError(f"custom_hardware_skus_record_must_be_mapping:{target}")
    result: dict[str, Mapping[str, Any]] = {}
    for name, raw in entries.items():
        if str(name).startswith("_"):
            continue
        if not isinstance(name, str) or not name.strip():
            raise ModelingError(f"custom_hardware_sku_name_invalid:{name}")
        if not isinstance(raw, Mapping):
            raise ModelingError(f"custom_hardware_sku_spec_invalid:{name}")
        result[name.strip()] = raw
    return result


def _load_file(
    path: str | Path, *, overwrite: bool,
) -> dict[str, dict[str, Any]]:
    entries = _read_sku_file(path)
    loaded: dict[str, dict[str, Any]] = {}
    for name, raw in entries.items():
        if not overwrite and _canonical_for(name) is not None:
            continue
        profile, all_aliases = _normalize_profile(
            name, raw, archetype=None, aliases=(),
        )
        _store_profile(profile, all_aliases)
        loaded[name] = deepcopy(profile)
    return loaded


def load_custom_hardware_skus_from_file(path: str | Path) -> dict[str, dict[str, Any]]:
    """Register every SKU in a private JSON file and return the loaded map."""
    return _load_file(path, overwrite=True)


def _maybe_load_environment_skus() -> None:
    path = os.environ.get("MINDIE_SIM_CUSTOM_SKUS")
    if not path:
        return
    try:
        _load_file(path, overwrite=False)
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError):
        # A missing or malformed optional environment file must not break an explicit registry lookup.
        return


def list_custom_hardware_skus() -> dict[str, dict[str, Any]]:
    """Return all registered names and aliases, including env-file discovery."""
    _maybe_load_environment_skus()
    return deepcopy(_CUSTOM_SKU_REGISTRY)


def resolve_custom_hardware_sku(
    sku_or_alias: str,
) -> dict[str, Any] | None:
    """Resolve a private SKU name or alias, including env-file discovery."""
    if not isinstance(sku_or_alias, str) or not sku_or_alias.strip():
        return None
    _maybe_load_environment_skus()
    canonical = _canonical_for(sku_or_alias)
    if canonical is None:
        return None
    profile = _CUSTOM_SKU_REGISTRY.get(canonical)
    return deepcopy(profile) if profile is not None else None


__all__ = [
    "HARDWARE_ARCHETYPE_TEMPLATES",
    "export_hardware_sku_template",
    "build_custom_hardware_machine",
    "parse_hardware",
    "register_custom_hardware_sku",
    "unregister_custom_hardware_sku",
    "clear_custom_hardware_skus",
    "list_custom_hardware_skus",
    "load_custom_hardware_skus_from_file",
    "resolve_custom_hardware_sku",
    "derive_hardware_sku",
]
