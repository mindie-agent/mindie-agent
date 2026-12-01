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
from copy import deepcopy
from typing import Any

from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
    DERIVED_ASCEND_SKUS,
    resolve_ascend_sku,
)
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.schema.common import CapabilityGap, ModelingError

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

def _compact_token(value: Any) -> str:
    return _COMPACT_RE.sub("", str(value).casefold())


def list_model_catalog() -> dict[str, Any]:
    """Return read-only catalog keys, preset keys, aliases, and model summaries."""
    from mindie_agent.sim.model_catalog import (
        ARCHITECTURE_PRESET_ALIASES,
        ARCHITECTURE_PRESET_CATALOG,
        CATALOG,
        MODEL_ALIASES,
        list_models,
    )

    return {
        "models": [deepcopy(row) for row in list_models()],
        "catalog_keys": sorted(str(k) for k in CATALOG),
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


def list_ascend_profiles() -> dict[str, dict[str, Any]]:
    """Return a defensive deep copy of all 16 canonical Ascend SKU profiles."""
    return deepcopy(dict(ascend_profiles()))


def probe_public_capabilities() -> dict[str, Any]:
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


def list_catalog_models() -> list[dict[str, Any]]:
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
    if sku == "Ascend910B4" and hbm_per_die_mb is not None and hbm_per_die_mb >= 60_000:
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
) -> tuple[str, str | None]:
    sku, preset = resolve_ascend_sku(name)
    return _disambiguate_sku(sku, hbm_per_die_mb=memory_mb, raw_lower=name), preset


def normalize_hardware_probe(
    soc_name: str,
    *,
    chip_family: str | None = None,
    hbm_per_die_mb: int | None = None,
    die_count: int | None = None,
    topo_hint: str | None = None,
) -> dict[str, Any]:
    """Resolve a hardware probe through the canonical Ascend resolver."""
    raw = soc_name.strip()
    name = re.sub(r"\s+", "", raw).lower()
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
                "capability_gap": gap.to_dict(), "warnings": [f"unknown_hardware_probe:{raw or 'empty'}"],
            }
    hint = (topo_hint or "").strip().lower()
    preset = hint if hint in ASCEND_TOPOLOGY_PRESETS else alias_preset
    env = resolve_hardware_env(sku, topology_preset=preset, mode="disabled")
    if preset is None:
        preset = _default_probe_preset(env.soc_arch, env.die_count_per_node, sku, hint, die_count)
        env = resolve_hardware_env(sku, topology_preset=preset, mode="disabled")
    profile = ascend_profiles()[DERIVED_ASCEND_SKUS.get(sku, {}).get("base", sku)]
    return {
        "sku": env.canonical_sku, "arch": env.soc_arch, "chip_family": env.soc_arch,
        "topology_preset": preset, "dies_per_package": profile["dies_per_package"],
        "die_count_per_node": env.die_count_per_node,
        "hbm_gib": round(env.installed_hbm_bytes / BYTES_PER_GIB, 2),
        "supported": True, "capability_gap": None, "warnings": warnings,
    }


def _default_probe_preset(arch, width, sku, hint, die_count):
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


def require_hardware(sku: str, entry: str) -> dict[str, Any]:
    hardware = normalize_hardware_probe(sku)
    if not hardware["supported"]:
        gap = hardware["capability_gap"]
        raise CapabilityGap(capability="hardware", entry=entry, kind="unmodeled_capability",
                            code=gap["code"], message=gap["message"])
    return hardware


def list_hardware_skus() -> list[dict[str, Any]]:
    """Project the registered physical SKU inventory."""
    return [
        {
            "sku": sku, "architecture": row["architecture"],
            "dies_per_package": row["dies_per_package"], "memory_bytes": row["device"]["memory_bytes"],
            "memory_gib": row["device"]["memory_bytes"] / BYTES_PER_GIB,
            "hbm_bytes_per_s": row["device"]["rates"]["hbm"],
            "compute_peaks": dict(row["device"]["compute_peaks"]),
            "default_topology_preset": normalize_hardware_probe(sku)["topology_preset"],
            **{name: row["device"].get(name) for name in ("aic_count", "aiv_count", "l2_bytes")},
        }
        for sku, row in sorted(ascend_profiles().items())
    ]
