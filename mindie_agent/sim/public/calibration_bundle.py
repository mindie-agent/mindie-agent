# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify and project user calibration bundles onto simulation inputs."""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import TypeAlias, TypedDict

from mindie_agent.contracts.calibration_custody import (
    CALIBRATION_BUNDLE_SCHEMAS,
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
)
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives.loader import VerifiedCalibrationBundle, verify_calibration_bundle
from mindie_agent.sim.primitives.schema import PrimitiveTable, PrimitiveTableSource
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import merge_device_inputs
from mindie_agent.sim.schema.json_wire import JsonTree, PlainJsonValue

from .values import _safe_float
from .workflow_catalog import _hardware_identity, _infer_family_from_token

MAX_BUNDLE_FILE_BYTES = 50 * 1024 * 1024
CALIBRATION_BUNDLE_SCHEMA = "mindie-calibration-bundle/1"
PERCENT_SCALE = 100.0
STANDARD_CALIBRATION_FAMILIES: tuple[str, ...] = (
    "matmul",
    "gmm",
    "mla",
    "fia",
    "moe",
    "norm",
    "quant",
    "recurrent",
    "dma",
    "hccl",
)

_FAMILY_TO_RESOURCE: Mapping[str, str] = {
    "matmul": "cube",
    "gemm": "cube",
    "gmm": "cube",
    "grouped_gemm": "cube",
    "moe": "cube",
    "mla": "cube",
    "fia": "hbm",
    "dma": "hbm",
    "kv": "hbm",
    "norm": "vector",
    "quant": "vector",
    "recurrent": "vector",
    "hccl": "hccl",
}


_BundleValue: TypeAlias = JsonTree
_BundleDocument: TypeAlias = dict[str, _BundleValue]
_BundleInput: TypeAlias = PathLike[str] | str | Mapping[str, _BundleValue | PathLike[str]]


class _MemoryCapBundle(TypedDict):
    device_memory_cap_bytes: int
    calibration_bundle: _BundleInput | None


CalibrationBundleInput: TypeAlias = _BundleInput | _MemoryCapBundle


def _read_bounded_json(path: Path) -> _BundleDocument:
    try:
        if not path.is_file():
            raise ValueError(f"calibration_file_not_found:{path}")
        size = path.stat().st_size
        if size > MAX_BUNDLE_FILE_BYTES:
            raise ValueError(f"calibration_file_too_large:{path}:{size}")
        raw = path.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except OSError as exc:
        raise ValueError(f"calibration_file_read_failed:{path}:{exc}") from exc
    try:
        parsed: _BundleDocument | list[PlainJsonValue] | str | int | float | None = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"calibration_json_invalid:{path}:{exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"calibration_json_object_required:{path}")
    return parsed


def _bundle_input(value: _BundleInput | _BundleValue) -> _BundleInput:
    if isinstance(value, (PathLike, str, Mapping)):
        return value
    raise TypeError(f"expected str, bytes or os.PathLike object, not {type(value).__name__}")


def _family_list(value: _BundleValue) -> list[_BundleValue]:
    if not value:
        return []
    if isinstance(value, (list, tuple, dict, str)):
        return list(value)
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _machine_count(value: JsonValue | None) -> int:
    if not value:
        return 1
    if isinstance(value, (str, float, int)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _extract_bundle_doc_and_dir(
    bundle_path_or_dict: _BundleInput,
) -> tuple[_BundleDocument, Path | None, Path | None]:
    if isinstance(bundle_path_or_dict, Mapping):
        return {
            key: str(value) if isinstance(value, PathLike) else deepcopy(value)
            for key, value in bundle_path_or_dict.items()
        }, None, None
    path = Path(bundle_path_or_dict).expanduser()
    if path.is_dir():
        latest = path / "calibration_bundle.v2.json"
        bundle_file = latest if latest.is_file() else path / "calibration_bundle.v1.json"
        bundle_dir = path
    else:
        bundle_file = path
        bundle_dir = path.parent
    return _read_bounded_json(bundle_file), bundle_file, bundle_dir


def _resolve_exact_known_sku(
    raw: str, *, hbm_per_die_mb: float | None = None,
) -> tuple[str | None, str | None, bool]:
    name = "".join(raw.lower().split())
    try:
        sku, _ = _hardware_identity(name, int(hbm_per_die_mb) if hbm_per_die_mb is not None else None)
    except ModelingError:
        return None, _infer_family_from_token(name, None), False
    architecture = ascend_profiles()[sku]["architecture"]
    assert isinstance(architecture, str)
    return sku, architecture, True


def _record(value: _BundleValue) -> Mapping[str, _BundleValue]:
    if not value:
        return {}
    if not isinstance(value, Mapping):
        raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")
    return value


def _extract_bundle_sku_info(doc: Mapping[str, _BundleValue]) -> tuple[str | None, str | None, bool]:
    target_stack = _record(doc.get("target_stack"))
    target = _record(doc.get("target"))
    raw_sku = target_stack.get("sku") or target.get("sku") or doc.get("sku")
    raw_arch = target_stack.get("soc_arch") or target.get("arch") or doc.get("soc_arch") or doc.get("arch")
    hbm = _safe_float(target_stack.get("hbm_per_die_mb") or target.get("hbm_per_die_mb"))
    arch_hint = None
    if raw_arch:
        if not isinstance(raw_arch, str):
            raise AttributeError(f"'{type(raw_arch).__name__}' object has no attribute 'strip'")
        arch_hint = raw_arch.strip().upper()
    if raw_sku:
        if not isinstance(raw_sku, str):
            raise AttributeError(f"'{type(raw_sku).__name__}' object has no attribute 'lower'")
        sku, arch, exact = _resolve_exact_known_sku(raw_sku, hbm_per_die_mb=hbm)
        return (sku, arch, True) if exact else (raw_sku.strip(), arch_hint or arch, False)
    return None, arch_hint, False


class CalibrationBundleInfo(TypedDict):
    schema: str
    bundle_tier: str
    phase: str
    provenance: str
    stack_fingerprint: _BundleValue
    env_fingerprint_id: _BundleValue
    bundle_sha256: str | None
    bundle_path: str | None
    bundle_sku: str | None
    bundle_arch: str | None
    target_sku: str | None
    cross_sku_overlay: bool
    covered_families: list[_BundleValue]
    baseline_fallback_families: list[_BundleValue]
    fabric_profile: JsonObject | None
    primitives_overlay_dir: str | None
    warnings: list[str]
    raw_bundle: _BundleDocument
    device_memory_cap_bytes: int | None


def load_calibration_bundle(
    bundle_path_or_dict: CalibrationBundleInput,
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> CalibrationBundleInfo:
    """Load and validate a user-space ``calibration_bundle/1`` read-only without mutating ``_data/``."""
    memory_cap: int | None = None
    if isinstance(bundle_path_or_dict, Mapping) and "device_memory_cap_bytes" in bundle_path_or_dict:
        cap = bundle_path_or_dict["device_memory_cap_bytes"]
        if not isinstance(cap, int) or type(cap) is not int or cap <= 0 or not target_sku:
            raise ValueError("invalid_device_memory_cap")
        memory_cap = cap
        wrapped = bundle_path_or_dict["calibration_bundle"]
        bundle_path_or_dict = {"sku": target_sku} if wrapped is None else _bundle_input(wrapped)
    doc, bundle_file, _ = _extract_bundle_doc_and_dir(_bundle_input(bundle_path_or_dict))
    assert_no_blackbox_luts(doc)
    schema = doc.get("schema_version") or doc.get("schema")
    if schema and schema not in CALIBRATION_BUNDLE_SCHEMAS:
        raise ValueError(f"unsupported_calibration_bundle_schema:{schema}")

    alignment, empirical = doc.get("sim_alignment"), doc.get("empirical_summary")
    sim_align = alignment if isinstance(alignment, Mapping) else {}
    emp_summary = empirical if isinstance(empirical, Mapping) else {}
    raw_tier = str(doc.get("bundle_tier") or doc.get("phase") or sim_align.get("phase") or "").strip()
    if raw_tier not in {"phase_a_empirical", "phase_b_sim_aligned"}:
        raw_tier = "phase_b_sim_aligned" if sim_align.get("present") else "phase_a_empirical"

    bundle_sku, bundle_arch, bundle_sku_exact = _extract_bundle_sku_info(doc)
    norm_target_sku: str | None = None
    if target_sku is not None and str(target_sku).strip():
        exact_t_sku, _, target_is_exact = _resolve_exact_known_sku(str(target_sku).strip())
        if not target_is_exact or exact_t_sku is None:
            raise ValueError(f"CALIBRATION_TARGET_SKU_UNSUPPORTED:{target_sku}")
        norm_target_sku = exact_t_sku

    warnings = _sku_warnings(bundle_sku, bundle_sku_exact, norm_target_sku, allow_cross_sku_overlay)
    cross_sku = bool(warnings and norm_target_sku is not None)

    covered = _family_list(sim_align.get("covered_families"))
    if not covered:
        l0_fams = emp_summary.get("l0_families")
        if isinstance(l0_fams, Mapping):
            covered.extend(sorted(str(key) for key in l0_fams))
        if (emp_summary.get("hccl_summary") or doc.get("fabric_profile")) and "hccl" not in covered:
            covered.append("hccl")
    fallback_fams = _family_list(sim_align.get("baseline_fallback_families"))
    if not fallback_fams:
        covered_set = set(covered)
        fallback_fams = [f for f in STANDARD_CALIBRATION_FAMILIES if f not in covered_set]

    bundle_sha, fabric, primitives = _overlay_members(
        doc, bundle_file, cross_sku, warnings,
    )
    if bundle_sha is None and memory_cap is None:
        provenance = "user-calibration-diagnostic"
    elif cross_sku:
        provenance = "user-calibrated-bundle-cross-sku-warning"
    else:
        provenance = "user-calibrated-bundle"
    return {
        "schema": schema if isinstance(schema, str) and schema else CALIBRATION_BUNDLE_SCHEMA,
        "bundle_tier": raw_tier,
        "phase": raw_tier,
        "provenance": provenance,
        "stack_fingerprint": doc.get("stack_fingerprint"),
        "env_fingerprint_id": doc.get("env_fingerprint_id"),
        "bundle_sha256": bundle_sha,
        "bundle_path": str(bundle_file) if bundle_file is not None else None,
        "bundle_sku": bundle_sku,
        "bundle_arch": bundle_arch,
        "target_sku": norm_target_sku or bundle_sku,
        "cross_sku_overlay": cross_sku,
        "covered_families": covered,
        "baseline_fallback_families": fallback_fams,
        "fabric_profile": fabric,
        "primitives_overlay_dir": primitives,
        "warnings": warnings,
        "raw_bundle": doc,
        "device_memory_cap_bytes": memory_cap,
    }


def _sku_warnings(
    source: str | None, exact: bool, target: str | None, allow_cross_sku_overlay: bool,
) -> list[str]:
    if target is None:
        return [f"unrecognized_bundle_sku:{source}"] if source and not exact else []
    if source == target and exact:
        return []
    if not allow_cross_sku_overlay:
        raise ModelingError(
            f"CALIBRATION_SKU_MISMATCH: source SKU {source!r} cannot bind to {target!r}. "
            "Pass allow_cross_sku_overlay=True to apply compatible empirical scales."
        )
    reason = ("missing_bundle_sku_cross_sku_overlay" if not source else
              "unrecognized_bundle_sku_cross_sku_overlay" if not exact else "cross_sku_calibration_overlay")
    return [f"{reason}:{source or 'missing'}->{target}"]


def _verify_manifest(doc: Mapping[str, _BundleValue], path: Path | None) -> VerifiedCalibrationBundle | None:
    if path is None or not ("artifacts" in doc or "bundle_sha256" in doc):
        return None
    digest = doc.get("bundle_sha256")
    if not digest:
        raise ModelingError("calibration_bundle_sha256_required")
    verified = verify_calibration_bundle(path)
    if digest != canonical_bundle_sha256(doc) or verified.manifest_sha256 != digest:
        raise ModelingError("calibration_bundle_sha256_mismatch")
    return verified


def _overlay_members(
    doc: Mapping[str, _BundleValue], bundle_file: Path | None, cross_sku: bool, warnings: list[str],
) -> tuple[str | None, JsonObject | None, str | None]:
    overlay_refs = _record(_record(doc.get("sim_alignment")).get("overlay_refs"))
    verified = _verify_manifest(doc, bundle_file)
    if "bundle_sha256" in doc and doc["bundle_sha256"] != canonical_bundle_sha256(doc):
        raise ModelingError("calibration_bundle_sha256_mismatch")

    if verified is None and any(overlay_refs.values()):
        raise ModelingError("calibration_bundle_overlay_refs_require_verified_manifest")
    fabric = verified.read_fabric_profile() if verified is not None and not cross_sku else EMPTY_SLOT
    if not fabric.present:
        inline = doc.get("fabric_profile")
        if overlay_refs.get("fabric_profile"):
            warnings.append("fabric_fit_diagnostic_only")
        elif inline:
            qualified = (isinstance(inline, Mapping) and inline.get("status") == "calibrated"
                         and inline.get("usable_for_link_override") is True)
            warnings.append("fabric_fit_diagnostic_only" if qualified else "fabric_fit_unqualified")
    primitives = verified.primitives_overlay_dir if verified is not None and not cross_sku else EMPTY_SLOT
    return (
        verified.manifest_sha256 if verified is not None else None,
        fabric.value if fabric.present else None,
        str(primitives.value) if primitives.present else None,
    )

def _link_overrides(sku: str, profile: Mapping[str, JsonValue] | None) -> dict[str, dict[str, float]]:
    if not profile:
        return {}
    env = resolve_hardware_env(sku, fabric_profile=Slot.of(profile), mode="disabled")
    return {
        link.fabric_tier: {"effective_uni_bw_gbps": link.bw_gbps, "latency_us": link.latency_us}
        for link in env.links if link.usable_for_link_override
    }


def _build_calibrated_solver_hardware(
    sku: str,
    bundle_info: CalibrationBundleInfo,
    *,
    deployment_mode: str = "colocated",
    caller_kv_bw_gbps: float | None = None,
) -> tuple[JsonObject | None, float | None, list[str], list[str]]:
    """Construct an in-memory calibrated hardware mapping from a validated bundle (zero disk writes)."""
    base_profile = ascend_profiles().get(sku)
    if base_profile is None:
        return None, None, [], ["calibration_overlay_sku_profile_missing"]

    ch_overrides = _link_overrides(sku, bundle_info["fabric_profile"]) if bundle_info["bundle_sha256"] else {}
    applied_keys: list[str] = []
    applied_keys.extend(f"fabric.{channel}.bw_gbps" for channel in ch_overrides)
    derived_kv_bw = None
    if deployment_mode == "pd_disaggregated" and caller_kv_bw_gbps is None:
        link = ch_overrides.get("d2d_inter_node") or ch_overrides.get("d2d_intra_node")
        derived_kv_bw = link["effective_uni_bw_gbps"] if link else None
    cap = bundle_info.get("device_memory_cap_bytes")
    if cap is not None:
        device = _record(base_profile["device"])
        capacity = device["memory_bytes"]
        assert isinstance(capacity, (int, float))
        if cap > capacity:
            raise ValueError("device_memory_cap_exceeds_catalog_capacity")
    if not ch_overrides and cap is None:
        return None, None, [], ["calibration_overlay_no_applicable_parameters"]

    hw_override: JsonObject = {
        "sku": sku,
        "source": {
            "calibration": {
                "calibrated": True,
                "rate_provenance": "user_calibrated_bundle",
                "source_sku": str(bundle_info.get("bundle_sku") or sku),
            }
        },
    }
    if cap is not None:
        hw_override["device"] = {"memory_bytes": cap}
    if ch_overrides:
        hw_override["transfer_channels"] = {channel: dict(fields) for channel, fields in ch_overrides.items()}
    else:
        hw_override.pop("source")
    return hw_override, derived_kv_bw, sorted(set(applied_keys)), []


def _apply_hw_override_to_machine(machine: JsonObject, sku: str, hw_ov: Mapping[str, JsonValue]) -> None:
    dev_ov = hw_ov.get("device")
    if dev_ov:
        device = machine.get("device", {})
        if not isinstance(device, Mapping) or not isinstance(dev_ov, Mapping):
            invalid = device if not isinstance(device, Mapping) else dev_ov
            raise TypeError(f"'{type(invalid).__name__}' object is not iterable")
        machine["device"] = merge_device_inputs(device, dev_ov)
        for key in ("devices", "dies"):
            if key in machine:
                dies = machine[key]
                if not isinstance(dies, (list, tuple)):
                    raise TypeError(f"'{type(dies).__name__}' object is not iterable")
                merged: list[JsonValue] = []
                for die in dies:
                    if not isinstance(die, Mapping):
                        raise TypeError(f"'{type(die).__name__}' object is not iterable")
                    merged.append(merge_device_inputs(die, dev_ov))
                machine[key] = merged
    channels = hw_ov.get("transfer_channels")
    tc_ov = channels if isinstance(channels, Mapping) else {}
    if not tc_ov:
        return
    from mindie_agent.sim.backends.ascend import normalize_ascend_machine

    remat_raw: JsonObject = {
        "sku": sku,
        "num_devices": _machine_count(machine.get("num_devices")),
        "ranks_per_node": _machine_count(machine.get("ranks_per_node")),
        "transfer_channels": deepcopy(dict(tc_ov)),
    }
    if machine.get("topology_preset"):
        remat_raw["topology_preset"] = machine["topology_preset"]
    existing_device = machine.get("device")
    if isinstance(existing_device, Mapping):
        remat_raw["device"] = deepcopy(dict(existing_device))
    remat = normalize_ascend_machine(remat_raw)
    machine["transfer_channels"] = remat["transfer_channels"]
    machine["links"] = remat["links"]


def _apply_calibration_overlay_to_case(
    case_doc: Mapping[str, JsonValue],
    bundle_info: CalibrationBundleInfo | None,
) -> tuple[JsonObject, bool, list[str]]:
    """Attach qualified fabric overrides onto a cloned case."""
    cloned = deepcopy(dict(case_doc))
    if bundle_info is None:
        return cloned, False, []

    machine = cloned["machine"]
    if not isinstance(machine, dict):
        raise AttributeError(f"'{type(machine).__name__}' object has no attribute 'get'")
    keys: list[str] = []
    if sku := machine.get("sku"):
        if isinstance(sku, str):
            hardware, _, keys, _ = _build_calibrated_solver_hardware(sku, bundle_info)
            if hardware is not None:
                _apply_hw_override_to_machine(machine, sku, hardware)
        else:
            # The catalog lookup rejects unhashable SKU declarations.
            hash(sku)

    return cloned, bool(keys), keys


def load_bound_primitives(bundle: CalibrationBundleInfo | None) -> PrimitiveTable | None:
    if bundle is None or not (directory := bundle["primitives_overlay_dir"]):
        return None
    from mindie_agent.sim.primitives.loader import (
        _decode_json,
        _manifest_entries,
        _verify_primitive_members,
    )

    bundle_path = bundle["bundle_path"]
    assert bundle_path is not None
    verified = verify_calibration_bundle(bundle_path)
    if verified.manifest_sha256 != bundle["bundle_sha256"]:
        raise ModelingError("calibration_bundle_sha256_mismatch")
    overlay_dir = Path(directory)
    manifest = verified.read_member(overlay_dir / "manifest.json", "manifest")
    target_sku = bundle["target_sku"]
    assert target_sku is not None
    table, _ = _verify_primitive_members(
        overlay_dir, _manifest_entries(_decode_json(manifest, "manifest")),
        target_sku, "sealed_overlay", Slot.of(verified),
    )
    return replace(table, source=Slot.of(PrimitiveTableSource(
        "sealed_overlay", verified.manifest_sha256, verified.member_hashes,
    )))
