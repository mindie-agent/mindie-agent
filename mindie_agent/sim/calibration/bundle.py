# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verified read-only solver inputs.

[Role] Validate bundle identity and bind artifact-backed primitive and fabric overlays.
[Invariants] No inferred calibration, no cross-SKU substitution, no mutation of profiles.
[Timeouts & Locks] Local bounded file reads under the existing custody contract.
[Side-Effect Policy] No writes. In-memory observations cannot claim manifest custody.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import StrEnum
from os import PathLike
from pathlib import Path
from typing import TypeAlias, TypedDict

from mindie_agent.contracts.ascend_identity import resolve_ascend_sku
from mindie_agent.contracts.calibration_custody import (
    CALIBRATION_BUNDLE_SCHEMAS,
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
)
from mindie_agent.contracts.ir.spine import Mode
from mindie_agent.sim.backends.ascend import profile as ascend_profile
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import LinkCalibrationOverlay
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives.loader import VerifiedCalibrationBundle, verify_calibration_bundle
from mindie_agent.sim.primitives.schema import PrimitiveTable, PrimitiveTableSource
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    WireFields,
    is_json_object,
    is_json_record,
    is_wire_null,
    normalize_json_object,
    parse_json,
    plain_json_object,
    plain_json_value,
)

MAX_BUNDLE_FILE_BYTES = 50 * 1024 * 1024
CALIBRATION_BUNDLE_SCHEMA = "mindie-calibration-bundle/1"
PERCENT_SCALE = 100.0


class CalibrationFamily(StrEnum):
    MATMUL = "matmul"
    GMM = "gmm"
    MLA = "mla"
    FIA = "fia"
    MOE = "moe"
    NORM = "norm"
    QUANT = "quant"
    RECURRENT = "recurrent"
    DMA = "dma"
    HCCL = "hccl"


STANDARD_CALIBRATION_FAMILIES: tuple[str, ...] = tuple(family.value for family in CalibrationFamily)

_BundleValue: TypeAlias = JsonTree
_BundleDocument: TypeAlias = dict[str, _BundleValue]
_BundleInput: TypeAlias = PathLike[str] | str | Mapping[str, _BundleValue | PathLike[str]]


class _MemoryCapBundle(TypedDict):
    device_memory_cap_bytes: int
    calibration_bundle: _BundleInput | None


CalibrationBundleInput: TypeAlias = _BundleInput | _MemoryCapBundle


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


class CalibrationBundleTier(StrEnum):
    EMPIRICAL = "phase_a_empirical"
    SIM_ALIGNED = "phase_b_sim_aligned"


class CalibrationProvenance(StrEnum):
    DIAGNOSTIC = "user-calibration-diagnostic"
    CROSS_SKU = "user-calibrated-bundle-cross-sku-warning"
    CALIBRATED = "user-calibrated-bundle"


class _FabricStatus(StrEnum):
    CALIBRATED = "calibrated"
    UNQUALIFIED = "unqualified"


class _LinkTier(StrEnum):
    INTER_NODE = "d2d_inter_node"
    INTRA_NODE = "d2d_intra_node"


@dataclass(frozen=True, slots=True)
class _BundleTarget:
    sku: Slot[str]
    architecture: Slot[str]
    exact: bool


@dataclass(frozen=True, slots=True)
class _OverlayDeclaration:
    has_references: bool
    references_fabric: bool
    inline_fabric: Slot[_FabricStatus]
    digest: Slot[str]
    artifacts_declared: bool


@dataclass(frozen=True, slots=True)
class _BundleDeclaration:
    schema: str
    tier: CalibrationBundleTier
    source: _BundleTarget
    requested_sku: Slot[str]
    warnings: tuple[str, ...]
    covered_families: tuple[str, ...]
    fallback_families: tuple[str, ...]
    overlays: _OverlayDeclaration
    stack_fingerprint: Slot[JsonValue]
    env_fingerprint_id: Slot[JsonValue]

    @property
    def cross_sku(self) -> bool:
        return self.requested_sku.present and (
            not self.source.exact or self.source.sku != self.requested_sku
        )


def _read_bounded_json(path: Path) -> JsonObject:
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
        parsed = parse_json(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"calibration_json_invalid:{path}:{exc}") from exc
    if not is_json_object(parsed):
        raise ValueError(f"calibration_json_object_required:{path}")
    return parsed


def _read_source(
    source: _BundleInput | _BundleValue,
) -> tuple[_BundleDocument, WireFields, Slot[Path]]:
    if isinstance(source, (PathLike, str)):
        path = Path(source).expanduser()
        if path.is_dir():
            latest = path / "calibration_bundle.v2.json"
            path = latest if latest.is_file() else path / "calibration_bundle.v1.json"
        parsed = _read_bounded_json(path)
        return dict(plain_json_object(parsed)), WireFields(parsed, "bundle"), Slot.of(path)
    if not is_json_record(source):
        raise TypeError(f"expected str, bytes or os.PathLike object, not {type(source).__name__}")
    # Keep the detached Python representation for custody hashing and public round trips.
    doc = {key: str(value) if isinstance(value, PathLike) else deepcopy(value) for key, value in source.items()}
    return doc, WireFields(normalize_json_object(doc), "bundle"), EMPTY_SLOT


def _content(*tokens: Slot[JsonValue]) -> Slot[JsonValue]:
    """Legacy aliases choose the first nonempty spelling, including across v1 and v2 sections."""
    return next((token for token in tokens if token.present and not is_wire_null(token.value) and token.value), EMPTY_SLOT)


def _section(row: WireFields, name: str, *, tolerant: bool = False) -> WireFields:
    token = _content(row.declared(name))
    path = f"{row.path}.{name}"
    if token.present:
        value = token.value
        if is_json_object(value):
            return WireFields(value, path)
        if not tolerant:
            raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")
    return WireFields({}, path)


def _family_names(token: Slot[JsonValue]) -> tuple[str, ...]:
    if not token.present or is_wire_null(token.value) or not token.value:
        return ()
    value = token.value
    if isinstance(value, list):
        names = tuple(item for item in value if isinstance(item, str))
        if len(names) == len(value):
            return names
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _resolve_sku(raw: str, *, hbm_mb: int | None = None, hint: Slot[str] = EMPTY_SLOT) -> _BundleTarget:
    resolved = resolve_ascend_sku(raw, hbm_mb=hbm_mb)
    name = resolved[0] if resolved else raw.strip()
    profile = ascend_profile(name)
    if not profile.present:
        return _BundleTarget(Slot.of(raw.strip()), hint if hint.text_or() else EMPTY_SLOT, False)
    architecture = profile.value["architecture"]
    if not isinstance(architecture, str):
        raise ModelingError("calibration_profile_architecture_invalid")
    return _BundleTarget(Slot.of(name), Slot.of(architecture), True)


def _decode_target(root: WireFields) -> _BundleTarget:
    stack, target = _section(root, "target_stack"), _section(root, "target")
    sku = _content(stack.declared("sku"), target.declared("sku"), root.declared("sku_id"), root.declared("sku"))
    arch = _content(stack.declared("soc_arch"), target.declared("arch"), root.declared("soc_arch"), root.declared("arch"))
    memory = _content(stack.declared("hbm_per_die_mb"), target.declared("hbm_per_die_mb"))
    hbm = int(memory.value) if memory.present and isinstance(memory.value, (int, float)) and memory.value > 0 else None
    hint: Slot[str] = EMPTY_SLOT
    if arch.present:
        if not isinstance(arch.value, str):
            raise AttributeError(f"'{type(arch.value).__name__}' object has no attribute 'strip'")
        hint = Slot.of(arch.value.strip().upper())
    if not sku.present:
        return _BundleTarget(EMPTY_SLOT, hint, False)
    if not isinstance(sku.value, str):
        raise AttributeError(f"'{type(sku.value).__name__}' object has no attribute 'lower'")
    return _resolve_sku(sku.value, hbm_mb=hbm, hint=hint)


def _decode_overlays(root: WireFields, alignment: WireFields, inline: Slot[JsonValue]) -> _OverlayDeclaration:
    references = _section(alignment, "overlay_refs")
    status: Slot[_FabricStatus] = EMPTY_SLOT
    if inline.present:
        fabric = inline.value
        qualified = False
        if is_json_object(fabric):
            row = WireFields(fabric, "fabric_profile")
            qualified = (row.declared("status") == Slot.of(_FabricStatus.CALIBRATED)
                         and row.declared("usable_for_link_override").value_or(False) is True)
        status = Slot.of(_FabricStatus.CALIBRATED if qualified else _FabricStatus.UNQUALIFIED)
    digest = root.declared("bundle_sha256")
    return _OverlayDeclaration(
        has_references=any(not is_wire_null(value) and value for value in references.data.values()),
        references_fabric=_content(references.declared("fabric_profile")).present,
        inline_fabric=status,
        digest=digest.map(lambda value: "" if is_wire_null(value) or not value else str(value)),
        artifacts_declared=root.declared("artifacts").present,
    )


def _decode_bundle(
    root: WireFields, target_sku: str | None, allow_cross_sku_overlay: bool,
) -> _BundleDeclaration:
    version = _content(root.declared("schema_version"), root.declared("schema"))
    if version.present and version.value not in CALIBRATION_BUNDLE_SCHEMAS:
        raise ValueError(f"unsupported_calibration_bundle_schema:{version.value}")
    # Identity errors take precedence over malformed optional evidence in both schemas.
    source = _decode_target(root)
    target: Slot[str] = EMPTY_SLOT
    if target_sku is not None and str(target_sku).strip():
        requested = _resolve_sku(str(target_sku).strip())
        if not requested.exact:
            raise ValueError(f"CALIBRATION_TARGET_SKU_UNSUPPORTED:{target_sku}")
        target = requested.sku
    warnings = _sku_warnings(
        source.sku.value if source.sku.present else None, source.exact,
        target.value if target.present else None, allow_cross_sku_overlay,
    )
    alignment = _section(root, "sim_alignment")
    tier_token = _content(root.declared("bundle_tier"), root.declared("phase"), alignment.declared("phase"))
    label = str(tier_token.value).strip() if tier_token.present else ""
    try:
        tier = CalibrationBundleTier(label)
    except ValueError:
        tier = (CalibrationBundleTier.SIM_ALIGNED if _content(alignment.declared("present")).present
                else CalibrationBundleTier.EMPIRICAL)

    inline = _content(root.declared("fabric_profile"))
    covered = _family_names(alignment.declared("covered_families"))
    if not covered:
        summary = _section(root, "empirical_summary", tolerant=True)
        families = _section(summary, "l0_families", tolerant=True)
        covered = tuple(sorted(families.data))
        if (_content(summary.declared("hccl_summary")).present or inline.present) and CalibrationFamily.HCCL not in covered:
            covered += (CalibrationFamily.HCCL.value,)
    fallback = _family_names(alignment.declared("baseline_fallback_families"))
    return _BundleDeclaration(
        schema=str(version.value) if version.present else CALIBRATION_BUNDLE_SCHEMA,
        tier=tier, source=source, requested_sku=target, warnings=tuple(warnings),
        covered_families=covered,
        fallback_families=fallback or tuple(name for name in STANDARD_CALIBRATION_FAMILIES if name not in covered),
        overlays=_decode_overlays(root, alignment, inline),
        stack_fingerprint=root.declared("stack_fingerprint"),
        env_fingerprint_id=root.declared("env_fingerprint_id"),
    )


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


def _verify_manifest(
    declaration: _OverlayDeclaration, doc: _BundleDocument, path: Slot[Path],
) -> Slot[VerifiedCalibrationBundle]:
    digest = declaration.digest
    verified: Slot[VerifiedCalibrationBundle] = EMPTY_SLOT
    if path.present and (declaration.artifacts_declared or digest.present):
        if not digest.text_or():
            raise ModelingError("calibration_bundle_sha256_required")
        verified = Slot.of(verify_calibration_bundle(path.value))
    if digest.present and (digest.value != canonical_bundle_sha256(doc)
                           or verified.present and verified.value.manifest_sha256 != digest.value):
        raise ModelingError("calibration_bundle_sha256_mismatch")
    if not verified.present and declaration.has_references:
        raise ModelingError("calibration_bundle_overlay_refs_require_verified_manifest")
    return verified


def load_calibration_bundle(
    bundle_path_or_dict: CalibrationBundleInput,
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> CalibrationBundleInfo:
    """Validate a detached v1/v2 calibration and admit only manifest-backed overlays."""
    memory_cap: Slot[int] = EMPTY_SLOT
    if not isinstance(bundle_path_or_dict, (str, PathLike)) and not is_json_record(bundle_path_or_dict):
        raise TypeError(f"expected str, bytes or os.PathLike object, not {type(bundle_path_or_dict).__name__}")
    if not isinstance(bundle_path_or_dict, (str, PathLike)) and "device_memory_cap_bytes" in bundle_path_or_dict:
        cap = bundle_path_or_dict["device_memory_cap_bytes"]
        if type(cap) is not int or cap <= 0 or not target_sku:
            raise ValueError("invalid_device_memory_cap")
        memory_cap = Slot.of(cap)
        wrapped = bundle_path_or_dict["calibration_bundle"]
        doc, wire, path = _read_source({"sku": target_sku} if wrapped is None else wrapped)
    else:
        doc, wire, path = _read_source(bundle_path_or_dict)
    assert_no_blackbox_luts(doc)
    bundle = _decode_bundle(wire, target_sku, allow_cross_sku_overlay)
    source = bundle.source
    sku = source.sku.value if source.sku.present else None
    warnings = list(bundle.warnings)
    cross_sku = bundle.cross_sku

    overlays = bundle.overlays
    verified = _verify_manifest(overlays, doc, path)
    applicable = verified.present and not cross_sku
    fabric = verified.value.read_fabric_profile() if applicable else EMPTY_SLOT
    primitives = verified.value.primitives_overlay_dir if applicable else EMPTY_SLOT
    if not fabric.present:
        if overlays.references_fabric or overlays.inline_fabric == Slot.of(_FabricStatus.CALIBRATED):
            warnings.append("fabric_fit_diagnostic_only")
        elif overlays.inline_fabric.present:
            warnings.append("fabric_fit_unqualified")
    if not verified.present and not memory_cap.present:
        provenance = CalibrationProvenance.DIAGNOSTIC
    elif cross_sku:
        provenance = CalibrationProvenance.CROSS_SKU
    else:
        provenance = CalibrationProvenance.CALIBRATED
    return {
        "schema": bundle.schema,
        "bundle_tier": bundle.tier.value,
        "phase": bundle.tier.value,
        "provenance": provenance.value,
        "stack_fingerprint": plain_json_value(bundle.stack_fingerprint.value) if bundle.stack_fingerprint.present else None,
        "env_fingerprint_id": plain_json_value(bundle.env_fingerprint_id.value) if bundle.env_fingerprint_id.present else None,
        "bundle_sha256": verified.value.manifest_sha256 if verified.present else None,
        "bundle_path": str(path.value) if path.present else None,
        "bundle_sku": sku,
        "bundle_arch": source.architecture.value if source.architecture.present else None,
        "target_sku": bundle.requested_sku.value if bundle.requested_sku.present else sku,
        "cross_sku_overlay": cross_sku,
        "covered_families": list(bundle.covered_families),
        "baseline_fallback_families": list(bundle.fallback_families),
        "fabric_profile": fabric.value if fabric.present else None,
        "primitives_overlay_dir": str(primitives.value) if primitives.present else None,
        "warnings": warnings,
        "raw_bundle": doc,
        "device_memory_cap_bytes": memory_cap.value if memory_cap.present else None,
    }


def _link_overrides(sku: str, profile: JsonObject | None) -> tuple[LinkCalibrationOverlay, ...]:
    if not profile:
        return ()
    env = resolve_hardware_env(sku, fabric_profile=Slot.of(profile), mode="disabled")
    return tuple(link for link in env.links if link.usable_for_link_override)


def calibrated_solver_hardware(
    sku: str,
    bundle_info: CalibrationBundleInfo,
    *,
    deployment_mode: str = "colocated",
    caller_kv_bw_gbps: float | None = None,
) -> tuple[JsonObject | None, float | None, list[str], list[str]]:
    """Project admitted typed link rates and the optional memory cap to solver hardware."""
    profile = ascend_profile(sku)
    if not profile.present:
        return None, None, [], ["calibration_overlay_sku_profile_missing"]
    links = _link_overrides(sku, bundle_info["fabric_profile"]) if bundle_info["bundle_sha256"] else ()
    derived_kv_bw = None
    if deployment_mode == Mode.PD.value and caller_kv_bw_gbps is None:
        derived_kv_bw = next((link.bw_gbps for tier in _LinkTier for link in links if link.fabric_tier == tier), None)
    cap = None
    if "device_memory_cap_bytes" in bundle_info:
        cap = bundle_info["device_memory_cap_bytes"]
    if cap is not None:
        device = WireFields(profile.value, "hardware").section("device")
        capacity = device["memory_bytes"]
        assert isinstance(capacity, (int, float))
        if cap > capacity:
            raise ValueError("device_memory_cap_exceeds_catalog_capacity")
    if not links and cap is None:
        return None, None, [], ["calibration_overlay_no_applicable_parameters"]

    hw_override: JsonObject = {"sku": sku}
    if cap is not None:
        hw_override["device"] = {"memory_bytes": cap}
    if links:
        source_sku = sku
        if "bundle_sku" in bundle_info:
            source_sku = bundle_info["bundle_sku"] or sku
        hw_override["source"] = {"calibration": {
            "calibrated": True, "rate_provenance": "user_calibrated_bundle", "source_sku": source_sku,
        }}
        hw_override["transfer_channels"] = {
            link.fabric_tier: {"effective_uni_bw_gbps": link.bw_gbps, "latency_us": link.latency_us} for link in links
        }
    return hw_override, derived_kv_bw, sorted({f"fabric.{link.fabric_tier}.bw_gbps" for link in links}), []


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
