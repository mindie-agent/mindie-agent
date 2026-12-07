# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project catalog and installed hardware facts for workflow consumers."""
from __future__ import annotations

import re
from collections.abc import Sequence
from copy import deepcopy
from typing import Literal, TypedDict

from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
    DERIVED_ASCEND_SKUS,
    resolve_ascend_sku,
    resolved_custom_sku_profile,
    resolved_custom_sku_profiles,
)
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.compose.inputs import HARDWARE_ALIASES, HARDWARE_TOPOLOGY_ALIASES
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.algebraic_traits import AlgebraicOpTraits as AlgebraicOpTraits
from mindie_agent.sim.ir.step_plan import StepPlan as StepPlan
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives import load_manifest
from mindie_agent.sim.schema.common import CapabilityGap, ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_value, wire_mapping
from mindie_agent.sim.workload import (
    load_builtin_workload_profile as load_builtin_workload_profile,
)
from mindie_agent.sim.workload import (
    load_user_workload_dataset as load_user_workload_dataset,
)
from mindie_agent.sim.workload.prefix_cache import PrefixCacheModel as PrefixCacheModel
from mindie_agent.sim.workload.viability import (
    evaluate_feature_production_viability as evaluate_feature_production_viability,
)

from .version import __version__

BYTES_PER_GIB = 1024 ** 3
PUBLIC_CAPABILITIES_SCHEMA = "mindie-sim.public-capabilities/1"
_COMPACT_RE = re.compile(r"[\s_.-]+")


WORKFLOW_FACADE_HOOKS: tuple[str, ...] = (
    "load_calibration_bundle",
    "reconcile_calibration_bundle",
    "export_one_layer_probe_plan",
    "solve_deployment_public",
    "analyze_efficiency_4d",
    "compare_skus_public",
    "render_stack_launch_config",
    "list_catalog_models",
    "list_hardware_skus",
    "normalize_hardware_probe",
    "screen_candidate_public",
    "formulate_rsi_targets",
    "reconcile_service_observation",
)

class _ModelCatalog(TypedDict):
    models: list[dict[str, JsonValue | Sequence[JsonValue]]]
    catalog_keys: list[str]
    preset_keys: list[str]
    aliases: dict[str, str]


class _HardwareProbe(TypedDict):
    sku: str
    arch: str
    chip_family: str
    topology_preset: str | None
    dies_per_package: JsonValue
    hbm_gib: float | None
    warnings: list[str]


class _UnsupportedHardware(_HardwareProbe):
    supported: Literal[False]
    capability_gap: dict[str, PlainJsonValue]


class _SupportedHardware(_HardwareProbe):
    supported: Literal[True]
    capability_gap: None
    die_count_per_node: int


def _compact_token(value: str) -> str:
    return _COMPACT_RE.sub("", value.casefold())


def list_model_catalog() -> _ModelCatalog:
    """Return read-only catalog keys, preset keys, aliases, and model summaries."""
    from mindie_agent.sim.model_catalog import (
        ARCHITECTURE_PRESET_ALIASES,
        ARCHITECTURE_PRESET_CATALOG,
        CATALOG_MODEL_KEYS,
        MODEL_ALIASES,
        list_models,
    )

    return {
        "models": [deepcopy(row) for row in list_models()],
        "catalog_keys": sorted(CATALOG_MODEL_KEYS),
        "preset_keys": sorted(str(k) for k in ARCHITECTURE_PRESET_CATALOG),
        "aliases": {
            **{str(k): str(v) for k, v in ARCHITECTURE_PRESET_ALIASES.items()},
            **{str(k): str(v) for k, v in MODEL_ALIASES.items()},
        },
    }


def resolve_model_catalog_key(raw: str) -> str | None:
    """Resolve one raw model spelling to a canonical ``mindie_sim`` catalog key."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    info = list_model_catalog()
    lookup: dict[str, str] = {}
    for alias, target in info["aliases"].items():
        lookup[_compact_token(alias)] = target
    for key in (*info["catalog_keys"], *info["preset_keys"]):
        lookup[_compact_token(key)] = key
    cleaned = raw.strip().rstrip("/").rsplit("/", 1)[-1]
    return lookup.get(_compact_token(cleaned))


def list_ascend_profiles() -> dict[str, dict[str, PlainJsonValue]]:
    """Return copies of the registered Ascend SKU profiles."""
    return {
        sku: {key: plain_json_value(value) for key, value in profile.items()}
        for sku, profile in ascend_profiles().items()
    }


def probe_public_capabilities() -> dict[str, PlainJsonValue]:
    """Return read-only public SDK capability flags for ``mindie_profiler`` and bridges."""
    return {
        "schema": PUBLIC_CAPABILITIES_SCHEMA,
        "installed": True,
        "version": __version__,
        "structure_api_ready": True,
        "cohort_comparison_ready": True,
        "compose_ready": True,
        "workflow_facade_ready": True,
        "hardware_sku_count": len(ascend_profiles()),
        "hooks": list(WORKFLOW_FACADE_HOOKS),
    }


def list_catalog_models() -> list[dict[str, JsonValue | Sequence[JsonValue]]]:
    """Return defensive copies of all registered model catalog entries."""
    from mindie_agent.sim.model_catalog import list_models

    return [deepcopy(dict(item)) for item in list_models()]


def _infer_family_from_token(token_lower: str, chip_family: str | None) -> str | None:
    if "310p" in token_lower or (chip_family and chip_family.strip().upper() == "310P"):
        return "310P"
    if any(marker in token_lower for marker in ("910_95", "9599", "950dt", "950pr", "ascend950", "a5")):
        return "A5"
    if token_lower in {"950"}:
        return "A5"
    if any(marker in token_lower for marker in ("910_93", "910c", "a3")):
        return "A3"
    if any(marker in token_lower for marker in ("910b", "a2")):
        return "A2"
    if chip_family:
        norm = chip_family.strip().upper()
        if norm in {"A2", "A3", "A5", "310P"}:
            return norm
    return None


def _disambiguate_sku(
    sku: str,
    *,
    hbm_per_die_mb: int | None,
    raw_lower: str,
) -> str:
    if (
        sku == "Ascend910B4"
        and raw_lower in {"a2", "910b", "ascend910b", "910b4", "ascend910b4", "800i-a2", "a2-8p"}
        and hbm_per_die_mb is not None
        and hbm_per_die_mb >= 60_000
    ):
        return "Ascend910B4-1"
    if (
        sku == "Ascend950DT_9582"
        and raw_lower in {"", "a5", "ascend950", "950", "950dt", "ascend950dt"}
        and hbm_per_die_mb is not None
        and hbm_per_die_mb >= 130_000
    ):
        return "Ascend950DT_9581"
    return sku



def _hardware_identity(
    name: str, memory_mb: int | None = None,
) -> tuple[str, Slot[str]]:
    sku, preset = resolve_ascend_sku(name)
    return _disambiguate_sku(sku, hbm_per_die_mb=memory_mb, raw_lower=name), preset


def normalize_hardware_probe(
    soc_name: str,
    *,
    chip_family: str | None = None,
    hbm_per_die_mb: int | None = None,
    die_count: int | None = None,
    topo_hint: str | None = None,
    topology_observation: str | None = None,
) -> _SupportedHardware | _UnsupportedHardware:
    """Resolve a hardware probe through the canonical Ascend resolver."""
    raw = soc_name.strip()
    name = re.sub(r"\s+", "", raw).lower()
    hint = topo_hint.strip().lower() if topo_hint is not None else None
    if hint is not None and hint not in ASCEND_TOPOLOGY_PRESETS:
        raise ModelingError(f"unknown_ascend_topology_preset:{topo_hint}")
    family = _infer_family_from_token(name, chip_family)
    warnings = []
    try:
        sku, alias_preset = _hardware_identity(name, hbm_per_die_mb)
    except ModelingError:
        if family in {"A2", "A3", "A5"}:
            sku, alias_preset = _hardware_identity(family.lower(), hbm_per_die_mb)
            warnings.append(f"family_default_sku:{family}->{sku}")
        else:
            sku = "Ascend310P" if family == "310P" else raw or "unknown"
            code = f"unmodeled_hardware_sku:{sku}" if family == "310P" else f"unknown_hardware_sku:{raw or 'empty'}"
            gap = CapabilityGap(capability="hardware", entry="normalize_hardware_probe",
                                kind="unmodeled_capability", code=code,
                                message=f"Unsupported Ascend hardware probe {raw!r}")
            return {
                "sku": sku, "arch": family or "unknown", "chip_family": family or "unknown",
                "topology_preset": None, "dies_per_package": 1, "supported": False,
                "hbm_gib": hbm_per_die_mb / 1024 if hbm_per_die_mb else None,
                "capability_gap": {key: plain_json_value(value) for key, value in gap.to_dict().items()},
                "warnings": [f"unknown_hardware_probe:{raw or 'empty'}"],
            }
    observation = (topology_observation or "").strip().lower()
    resolved_observation = any(marker in observation for marker in ("superpod", "8p", "pcie", "server"))
    if observation and not resolved_observation:
        warnings.append(f"unresolved_topology_observation:{topology_observation}")
    preset = hint or (alias_preset.value if alias_preset.present else None)
    env = resolve_hardware_env(sku, topology_preset=preset or "", mode="disabled")
    if preset is None and not resolved_custom_sku_profile(sku).present:
        preset = _default_probe_preset(env.soc_arch, env.die_count_per_node, sku, observation, die_count)
        env = resolve_hardware_env(sku, topology_preset=preset or "", mode="disabled")
    derived = DERIVED_ASCEND_SKUS.get(sku)
    profile = ascend_profiles()[derived["base"] if derived is not None else sku]
    if name == sku.lower() and hbm_per_die_mb is not None:
        installed_mb = env.installed_hbm_bytes / (BYTES_PER_GIB / 1024)
        if abs(hbm_per_die_mb - installed_mb) / installed_mb > 0.1:
            warnings.append(f"hardware_probe_hbm_conflict:{sku}:{hbm_per_die_mb}:{installed_mb:g}")
    return {
        "sku": env.canonical_sku, "arch": env.soc_arch, "chip_family": env.soc_arch,
        "topology_preset": preset, "dies_per_package": profile["dies_per_package"],
        "die_count_per_node": env.die_count_per_node,
        "hbm_gib": round(env.installed_hbm_bytes / BYTES_PER_GIB, 2),
        "supported": True, "capability_gap": None, "warnings": warnings,
    }


def _default_probe_preset(arch: str, width: int, sku: str, hint: str, die_count: int | None) -> str:
    if arch == "A2":
        return "a2_standard"
    if arch == "A3":
        if "superpod" in hint or (die_count is not None and die_count > 16):
            return "a3_superpod"
        return "a3_8p" if width == 8 or "8p" in hint or die_count == 8 else "a3_16p"
    if "pcie" in hint:
        return "a5_pcie_16p"
    if "server" in hint or "950PR" in sku:
        return "a5_server"
    return "a5_pod"


def require_hardware(sku: str, entry: str) -> _SupportedHardware:
    hardware = normalize_hardware_probe(sku)
    if not hardware["supported"]:
        gap = hardware["capability_gap"]
        raise CapabilityGap(capability="hardware", entry=entry, kind="unmodeled_capability",
                            code=str(gap["code"]), message=str(gap["message"]))
    return hardware


def list_hardware_skus(*, include_derived: bool = False) -> list[dict[str, JsonValue | list[str] | None]]:
    """List registered physical SKUs and optionally include derived configurations."""
    profiles = ascend_profiles()
    calibrated = wire_mapping(load_manifest()["tables"], "hardware_catalog_tables_invalid")
    aliases: dict[str, dict[str, str]] = {}
    for alias, sku in sorted(HARDWARE_ALIASES.items()):
        aliases.setdefault(sku, {})[alias.lower()] = alias
    for alias, (sku, alias_preset) in sorted(HARDWARE_TOPOLOGY_ALIASES.items()):
        label = f"{alias} ({alias_preset})"
        aliases.setdefault(sku, {})[label.lower()] = label
    for alias, profile in resolved_custom_sku_profiles().items():
        if alias.lower() != profile.sku.lower():
            aliases.setdefault(profile.sku, {}).setdefault(alias.lower(), alias)

    result = []
    skus = profiles.keys() | DERIVED_ASCEND_SKUS.keys() if include_derived else profiles.keys()
    for sku in sorted(skus):
        derived = DERIVED_ASCEND_SKUS.get(sku) if include_derived else None
        base = derived["base"] if derived is not None else sku
        row = profiles[base]
        dev = wire_mapping(row["device"], "hardware_catalog_device_invalid")
        preset = normalize_hardware_probe(sku)["topology_preset"]
        env = resolve_hardware_env(sku, topology_preset=preset or "", mode="disabled")
        arch = env.microarch.value
        hbm_bw = (
            wire_mapping(dev["rates"], "hardware_catalog_device_rates_invalid")["hbm"]
            if derived is None else env.hbm_peak_gbps * 1e9
        )
        if not isinstance(hbm_bw, (int, float)):
            raise ModelingError("hardware_catalog_hbm_rate_invalid")
        source = wire_mapping(row["source"], "hardware_catalog_source_invalid")
        calibration = source.get("calibration")
        basis = "derived" if derived else "declared"
        evidence_basis = (
            wire_mapping(calibration, "hardware_catalog_calibration_invalid").get("rate_provenance", basis)
            if calibration is not None else basis
        )
        compute_peaks: JsonObject = (
            dict(wire_mapping(dev["compute_peaks"], "hardware_catalog_compute_peaks_invalid"))
            if derived is None else {dtype: rate * 1e12 for dtype, rate in env.cube_peaks_tflops}
        )
        record: dict[str, JsonValue | list[str] | None] = {
            "sku": sku, "architecture": env.soc_arch,
            "aliases": sorted(aliases.get(sku, {}).values()),
            "dies_per_package": row["dies_per_package"],
            "memory_bytes": env.installed_hbm_bytes,
            "memory_gib": env.installed_hbm_bytes / BYTES_PER_GIB,
            "hbm_gib": env.installed_hbm_bytes / BYTES_PER_GIB,
            "hbm_bytes_per_s": hbm_bw, "hbm_bw_tbps": hbm_bw / 1e12,
            "compute_peaks": compute_peaks,
            "matrix_peaks_tflops": {dtype: rate for dtype, rate in env.cube_peaks_tflops},
            "vector_peaks_tops": {dtype: rate for dtype, rate in env.vector_peaks_tflops},
            "default_topology_preset": preset, "num_nics": row["num_nics"],
            "aicpu_count": dev["aicpu_count"], "aic_count": arch.aic_count,
            "aiv_count": arch.aiv_count, "l2_bytes": wire_mapping(dev["buffers"], "hardware_catalog_buffers_invalid")["l2"],
            "l0_calibrated": sku in calibrated,
            "evidence_basis": evidence_basis,
        }
        if derived is not None:
            record["base_sku"] = base
        result.append(record)
    return result
