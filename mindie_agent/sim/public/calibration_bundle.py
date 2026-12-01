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
from pathlib import Path
from typing import Any

from mindie_agent.contracts.calibration_custody import (
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
)
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.primitives.loader import VerifiedCalibrationBundle, verify_calibration_bundle
from mindie_agent.sim.primitives.schema import PrimitiveTable, PrimitiveTableSource
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import merge_device_inputs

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


def _read_bounded_json(path: Path) -> dict[str, Any]:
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
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"calibration_json_invalid:{path}:{exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"calibration_json_object_required:{path}")
    return parsed


def _extract_bundle_doc_and_dir(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
) -> tuple[dict[str, Any], Path | None, Path | None]:
    if isinstance(bundle_path_or_dict, Mapping):
        return deepcopy(dict(bundle_path_or_dict)), None, None
    path = Path(bundle_path_or_dict).expanduser()
    if path.is_dir():
        bundle_file = path / "calibration_bundle.v1.json"
        bundle_dir = path
    else:
        bundle_file = path
        bundle_dir = path.parent
    return _read_bounded_json(bundle_file), bundle_file, bundle_dir


def _resolve_exact_known_sku(raw: str, *, hbm_per_die_mb: int | None = None):
    name = "".join(raw.lower().split())
    try:
        sku, _ = _hardware_identity(name, hbm_per_die_mb)
    except ModelingError:
        return None, _infer_family_from_token(name, None), False
    return sku, ascend_profiles()[sku]["architecture"], True


def _extract_bundle_sku_info(doc: Mapping[str, Any]) -> tuple[str | None, str | None, bool]:
    target_stack = doc.get("target_stack") or {}
    target = doc.get("target") or {}
    raw_sku = target_stack.get("sku") or target.get("sku") or doc.get("sku")
    raw_arch = target_stack.get("soc_arch") or target.get("arch") or doc.get("soc_arch") or doc.get("arch")
    hbm = _safe_float(target_stack.get("hbm_per_die_mb") or target.get("hbm_per_die_mb"))
    arch_hint = raw_arch.strip().upper() if raw_arch else None
    if raw_sku:
        sku, arch, exact = _resolve_exact_known_sku(raw_sku, hbm_per_die_mb=hbm)
        return (sku, arch, True) if exact else (raw_sku.strip(), arch_hint or arch, False)
    return None, arch_hint, False


def load_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> dict[str, Any]:
    """Load and validate a user-space ``calibration_bundle/1`` read-only without mutating ``_data/``."""
    doc, bundle_file, _ = _extract_bundle_doc_and_dir(bundle_path_or_dict)
    assert_no_blackbox_luts(doc)
    schema = doc.get("schema_version") or doc.get("schema")
    if schema and schema != CALIBRATION_BUNDLE_SCHEMA:
        raise ValueError(f"unsupported_calibration_bundle_schema:{schema}")

    sim_align = doc.get("sim_alignment") if isinstance(doc.get("sim_alignment"), Mapping) else {}
    emp_summary = doc.get("empirical_summary") if isinstance(doc.get("empirical_summary"), Mapping) else {}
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

    provenance = (
        "user-calibrated-bundle-cross-sku-warning"
        if cross_sku
        else "user-calibrated-bundle"
    )

    covered = list(sim_align.get("covered_families") or ())
    if not covered:
        l0_fams = emp_summary.get("l0_families")
        if isinstance(l0_fams, Mapping):
            covered = sorted(str(k) for k in l0_fams)
        if (emp_summary.get("hccl_summary") or doc.get("fabric_profile")) and "hccl" not in covered:
            covered.append("hccl")
    fallback_fams = list(sim_align.get("baseline_fallback_families") or ())
    if not fallback_fams:
        covered_set = set(covered)
        fallback_fams = [f for f in STANDARD_CALIBRATION_FAMILIES if f not in covered_set]

    bundle_sha, fabric, primitives = _overlay_members(
        doc, bundle_file, cross_sku, warnings,
    )
    return {
        "schema": CALIBRATION_BUNDLE_SCHEMA,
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
    }


def _sku_warnings(source, exact, target, allow_cross_sku_overlay) -> list[str]:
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


def _verify_manifest(doc: Mapping[str, Any], path: Path | None) -> VerifiedCalibrationBundle | None:
    if path is not None and ("artifacts" in doc or "bundle_sha256" in doc):
        return verify_calibration_bundle(path)
    return None


def _overlay_members(doc, bundle_file, cross_sku, warnings):
    overlay_refs = (doc.get("sim_alignment") or {}).get("overlay_refs") or {}
    verified = _verify_manifest(doc, bundle_file)
    bundle_sha = canonical_bundle_sha256(doc)
    if (doc.get("bundle_sha256", bundle_sha) != bundle_sha
            or (verified is not None and verified.manifest_sha256 != bundle_sha)):
        raise ModelingError("calibration_bundle_sha256_mismatch")

    fabric_profile_dict = doc.get("fabric_profile")
    prim_overlay_dir = None
    if verified is not None:
        if overlay_refs.get("fabric_profile"):
            fabric_profile_dict = verified.read_fabric_profile()
            if fabric_profile_dict is None:
                warnings.append("fabric_fit_diagnostic_only")
        if verified.primitives_overlay_dir is not None and not cross_sku:
            prim_overlay_dir = str(verified.primitives_overlay_dir)
    elif any(overlay_refs.values()):
        raise ModelingError("calibration_bundle_overlay_refs_require_verified_manifest")
    if fabric_profile_dict and (
        fabric_profile_dict.get("usable_for_link_override") is not True
        or fabric_profile_dict.get("status") != "calibrated"
    ):
        warnings.append("fabric_fit_unqualified")
        fabric_profile_dict = None
    return bundle_sha, fabric_profile_dict, prim_overlay_dir






def _link_overrides(sku: str, profile: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    if not profile:
        return {}
    env = resolve_hardware_env(sku, fabric_profile=profile, mode="disabled")
    return {
        link.fabric_tier: {"effective_uni_bw_gbps": link.bw_gbps, "latency_us": link.latency_us}
        for link in env.links if link.usable_for_link_override
    }


def _build_calibrated_solver_hardware(
    sku: str,
    bundle_info: Mapping[str, Any],
    *,
    deployment_mode: str = "colocated",
    caller_kv_bw_gbps: float | None = None,
) -> tuple[dict[str, Any] | None, float | None, list[str], list[str]]:
    """Construct an in-memory calibrated hardware mapping from a validated bundle (zero disk writes)."""
    base_profile = ascend_profiles().get(sku)
    if base_profile is None:
        return None, None, [], ["calibration_overlay_sku_profile_missing"]

    ch_overrides = _link_overrides(sku, bundle_info["fabric_profile"])
    applied_keys: list[str] = []
    applied_keys.extend(f"fabric.{channel}.bw_gbps" for channel in ch_overrides)
    derived_kv_bw = None
    if deployment_mode == "pd_disaggregated" and caller_kv_bw_gbps is None:
        link = ch_overrides.get("d2d_inter_node") or ch_overrides.get("d2d_intra_node")
        derived_kv_bw = link["effective_uni_bw_gbps"] if link else None
    if not ch_overrides:
        return None, None, [], ["calibration_overlay_no_applicable_parameters"]

    hw_override: dict[str, Any] = {
        "sku": sku,
        "source": {
            "calibration": {
                "calibrated": True,
                "rate_provenance": "user_calibrated_bundle",
                "source_sku": str(bundle_info.get("bundle_sku") or sku),
            }
        },
    }
    if ch_overrides:
        hw_override["transfer_channels"] = ch_overrides
    return hw_override, derived_kv_bw, sorted(set(applied_keys)), []


def _apply_hw_override_to_machine(machine: dict[str, Any], sku: str, hw_ov: Mapping[str, Any]) -> None:
    dev_ov = hw_ov.get("device")
    if dev_ov:
        machine["device"] = merge_device_inputs(machine.get("device", {}), dev_ov)
        for key in ("devices", "dies"):
            if key in machine:
                machine[key] = [merge_device_inputs(die, dev_ov) for die in machine[key]]
    tc_ov = hw_ov.get("transfer_channels") if isinstance(hw_ov.get("transfer_channels"), Mapping) else {}
    if not tc_ov:
        return
    from mindie_agent.sim.backends.ascend import normalize_ascend_machine

    remat_raw: dict[str, Any] = {
        "sku": sku,
        "num_devices": int(machine.get("num_devices") or 1),
        "ranks_per_node": int(machine.get("ranks_per_node") or 1),
        "transfer_channels": deepcopy(dict(tc_ov)),
    }
    if machine.get("topology_preset"):
        remat_raw["topology_preset"] = machine["topology_preset"]
    if isinstance(machine.get("device"), Mapping):
        remat_raw["device"] = deepcopy(dict(machine["device"]))
    remat = normalize_ascend_machine(remat_raw)
    machine["transfer_channels"] = remat["transfer_channels"]
    machine["links"] = remat["links"]


def _apply_calibration_overlay_to_case(
    case_doc: Mapping[str, Any],
    bundle_info: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], bool, list[str]]:
    """Attach qualified fabric overrides onto a cloned case."""
    cloned = deepcopy(dict(case_doc))
    if bundle_info is None:
        return cloned, False, []

    machine = cloned["machine"]
    keys = []
    if sku := machine.get("sku"):
        hardware, _, keys, _ = _build_calibrated_solver_hardware(sku, bundle_info)
        if hardware is not None:
            _apply_hw_override_to_machine(machine, sku, hardware)

    return cloned, bool(keys), keys


def load_bound_primitives(bundle: Mapping[str, Any] | None) -> PrimitiveTable | None:
    if bundle is None or not (directory := bundle["primitives_overlay_dir"]):
        return None
    from mindie_agent.sim.primitives.loader import _verify_primitive_members

    verified = verify_calibration_bundle(bundle["bundle_path"])
    if verified.manifest_sha256 != bundle["bundle_sha256"]:
        raise ModelingError("calibration_bundle_sha256_mismatch")
    directory = Path(directory)
    manifest = verified.read_member(directory / "manifest.json", "manifest")
    table, _ = _verify_primitive_members(
        directory, json.loads(manifest)["tables"], bundle["target_sku"], "sealed_overlay", verified,
    )
    return replace(table, source=PrimitiveTableSource(
        "sealed_overlay", verified.manifest_sha256, verified.member_hashes,
    ))
