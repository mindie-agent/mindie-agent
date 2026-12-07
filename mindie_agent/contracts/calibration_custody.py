# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared verification of offline primitive and fabric calibration bundles."""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict, TypeGuard, TypeVar, cast

from .codec import _is_json_object, reject_duplicate_keys
from .digest import canonical_sha256
from .errors import CodecError

_CanonicalValue = TypeVar("_CanonicalValue")

CALIBRATION_BUNDLE_SCHEMAS = frozenset({"mindie-calibration-bundle/1", "mindie-calibration-bundle/2"})
_ASCEND_SKU_ARCH = {"Ascend910B": "A2", "Ascend910_": "A3", "Ascend950DT_": "A5", "Ascend950PR_": "A5"}
_MAX_MEMBER_BYTES = 50 * 1024 * 1024
QUARANTINED_DRIVER_RULES = (
    (
        "A3", re.compile(r"(?<![\w.])(?:26\.1\.1|V100R001C10SPC009B220)(?![\w.])", re.IGNORECASE),
        "A3 driver 26.1.1 / V100R001C10SPC009B220 injects +284 us ACLGraph Task Wait Time bias.",
    ),
)
FORBIDDEN_BLACKBOX_BUNDLE_KEYS = frozenset({
    "resource_service_profile", "resource_services_profile", "resource_services", "service_regimes",
    "response_functions", "resource_scales", "scale_factors", "empirical_factors", "per_op_lut", "operator_scales",
})


@dataclass(frozen=True, slots=True)
class VerifiedOverlayMember:
    role: Literal["primitives_manifest", "primitives_table", "fabric_profile", "l0_observations", "artifact"]
    relative_path: str
    resolved_path: Path
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class CalibrationBundleCustody:
    schema_version: str
    bundle_sha256: str
    sku_id: str
    soc_arch: str
    cann_version: str
    driver_version: str
    env_fingerprint_id: str
    stack_fingerprint: str
    primitives_overlay_dir: Path | None
    primitives_envelope_sha256: str | None
    fabric_profile_path: Path | None
    verified_members: tuple[VerifiedOverlayMember, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CalibrationReceipt:
    bundle_admitted: bool
    bundle_sha256: str | None
    primitives_applied: bool
    primitives_envelope_sha256: str | None
    fabric_tiers_applied: tuple[str, ...]
    driver_version: str | None
    warnings: tuple[str, ...]

    @property
    def applied(self) -> bool:
        return self.primitives_applied or bool(self.fabric_tiers_applied)

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "bundle_admitted": encode(self.bundle_admitted),
            "bundle_sha256": encode(self.bundle_sha256),
            "driver_version": encode(self.driver_version),
            "fabric_tiers_applied": encode(self.fabric_tiers_applied),
            "primitives_applied": encode(self.primitives_applied),
            "primitives_envelope_sha256": encode(self.primitives_envelope_sha256),
            "warnings": encode(self.warnings),
        }


def canonical_bundle_sha256(doc: Mapping[str, object]) -> str:
    return canonical_sha256({key: value for key, value in doc.items() if key != "bundle_sha256"})


def check_driver_quarantine(soc_arch: str, driver_version: str | None) -> None:
    arch = soc_arch.strip().upper()
    driver = (driver_version or "").strip()
    for rule_arch, pattern, reason in QUARANTINED_DRIVER_RULES:
        if arch == rule_arch and pattern.search(driver):
            raise ValueError(f"CALIBRATION_DRIVER_QUARANTINED:{arch}:{driver}:{reason}")


def assert_no_blackbox_luts(doc: object, *, path: str = "bundle") -> None:
    match doc:
        case Mapping():
            for key, value in cast(Mapping[object, object], doc).items():
                if key in FORBIDDEN_BLACKBOX_BUNDLE_KEYS and value not in (None, {}, [], ""):
                    raise ValueError(f"CALIBRATION_FIREWALL_BLACKBOX_REJECTED:{path}.{key}")
                assert_no_blackbox_luts(value, path=f"{path}.{key}")
        case list() | tuple():
            for index, value in enumerate(cast(list[object] | tuple[object, ...], doc)):
                assert_no_blackbox_luts(value, path=f"{path}[{index}]")


def _is_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


class _PrimitiveTableRef(TypedDict):
    file: str
    envelope_sha256: str


def _read_member(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(_MAX_MEMBER_BYTES + 1)
    if len(data) > _MAX_MEMBER_BYTES:
        raise ValueError(f"calibration_bundle_member_too_large:{path.name}")
    return data


def _document(data: bytes, label: str) -> Mapping[str, object]:
    try:
        doc: object = json.loads(data, object_pairs_hook=reject_duplicate_keys)
    except CodecError as exc:
        key = exc.code.removeprefix("duplicate_key:")
        raise ValueError(f"calibration_bundle_duplicate_json_key:{key}") from exc
    if not _is_json_object(doc):
        raise ValueError(f"calibration_bundle_document_not_object:{label}")
    assert_no_blackbox_luts(doc, path=label)
    return doc


def _contained(root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    path = (root / relative_path).resolve()
    if relative_path.is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError(f"calibration_bundle_member_path_invalid:{relative}")
    return path


def _verify_member(path: Path, expected: str, relative: str) -> bytes:
    data = _read_member(path)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"calibration_bundle_member_sha256_mismatch:{relative}")
    return data


def _require_continuity(
    doc: Mapping[str, object], target: Mapping[str, object], fingerprint: str, *, path: str,
) -> None:
    observed_fingerprint = doc.get("env_fingerprint_id")
    keys = ("sku", "cann_version", "driver_version")
    matches_fingerprint = bool(fingerprint and observed_fingerprint == fingerprint)
    matches_stack = all(doc.get(key) == target[key] for key in keys)
    if (
        (observed_fingerprint and fingerprint and not matches_fingerprint)
        or any(key in doc and doc[key] != target[key] for key in keys)
        or not (matches_fingerprint or matches_stack)
    ):
        raise CodecError(path, "CALIBRATION_ENVIRONMENT_CHANGED")


def _sealed_manifest(path: Path) -> tuple[bytes, Mapping[str, object], str, str]:
    raw = _read_member(path)
    doc = _document(raw, "bundle")
    schema = doc.get("schema_version", doc.get("schema"))
    if not isinstance(schema, str) or schema not in CALIBRATION_BUNDLE_SCHEMAS or (
        "schema" in doc and doc["schema"] != schema
    ):
        raise ValueError("calibration_bundle_schema_invalid")
    digest = canonical_bundle_sha256(doc)
    if digest != doc.get("bundle_sha256"):
        raise ValueError("calibration_bundle_sha256_mismatch")
    return raw, doc, schema, digest


def read_archived_calibration_manifest(manifest_path: str | Path) -> bytes:
    """Read a sealed v1 manifest for diagnostics without admitting its artifacts as overlays."""
    raw, _, schema, _ = _sealed_manifest(Path(manifest_path))
    if schema != "mindie-calibration-bundle/1":
        raise ValueError("calibration_bundle_archive_requires_v1")
    return raw


def _extract_target_cann_version(target: Mapping[str, object]) -> str:
    raw_cann_ver = target.get("cann_version")
    if isinstance(raw_cann_ver, str) and raw_cann_ver.strip():
        return raw_cann_ver.strip()
    raw_cann = target.get("cann")
    if isinstance(raw_cann, str) and raw_cann.strip():
        return raw_cann.strip()
    if _is_mapping(raw_cann):
        nested_ver = raw_cann.get("version")
        if isinstance(nested_ver, str) and nested_ver.strip():
            return nested_ver.strip()
    return ""


def verify_calibration_bundle(manifest_path: str | Path) -> CalibrationBundleCustody:
    """Verify the bundle seal and admit only custody-checked primitive and fabric overlays."""
    path = Path(manifest_path).resolve()
    root = path.parent
    _, doc, schema, digest = _sealed_manifest(path)

    target = doc.get("target_stack")
    if not _is_json_object(target):
        raise ValueError("calibration_bundle_target_stack_invalid")
    sku = target.get("sku")
    inferred = next(
        (family for prefix, family in _ASCEND_SKU_ARCH.items() if isinstance(sku, str) and sku.startswith(prefix)),
        None,
    )
    raw_sim_alignment = doc.get("sim_alignment")
    refs: object = raw_sim_alignment.get("overlay_refs", {}) if _is_mapping(raw_sim_alignment) else {}
    if not _is_mapping(refs):
        raise ValueError("calibration_bundle_overlay_refs_invalid")
    metadata_only_v1 = schema == "mindie-calibration-bundle/1" and doc.get("artifacts") == [] and not any(refs.values())
    arch = target.get("soc_arch", inferred if metadata_only_v1 else None)
    if arch not in ("A2", "A3", "A5"):
        raise ValueError(f"calibration_bundle_soc_arch_invalid:{arch}")
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:sku")
    driver = target.get("driver_version", "" if metadata_only_v1 else None)
    if not isinstance(driver, str) or ("driver_version" in target or not metadata_only_v1) and not driver.strip():
        raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:driver_version")
    cann = _extract_target_cann_version(target)
    raw_cann = target.get("cann_version")
    if schema == "mindie-calibration-bundle/2" and not (
        isinstance(raw_cann, str) and raw_cann.strip()
    ):
        raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:cann_version")
    if inferred is not None and arch != inferred:
        raise ValueError(f"calibration_bundle_soc_arch_mismatch:{sku}:{arch}")
    check_driver_quarantine(arch, driver)
    fingerprints = [
        row["env_fingerprint_id"] for row in (doc, target) if "env_fingerprint_id" in row
    ]
    if any(not isinstance(value, str) or not value.strip() for value in fingerprints):
        raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:env_fingerprint_id")
    if len(fingerprints) == 2 and fingerprints[0] != fingerprints[1]:
        raise ValueError("CALIBRATION_ENVIRONMENT_CHANGED")
    fingerprint = cast(str, fingerprints[0]) if fingerprints else ""
    if any(refs.get(name) for name in ("primitives_overlay_dir", "fabric_profile", "l0_observations")) and not cann:
        raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:cann_version")
    continuity_target = {**target, "driver_version": driver, "cann_version": cann}
    raw_artifacts = doc.get("artifacts")
    if not isinstance(raw_artifacts, list):
        raise ValueError("calibration_bundle_artifacts_invalid")
    members: dict[Path, VerifiedOverlayMember] = {}
    for artifact in cast(list[Mapping[str, object]], raw_artifacts):
        if artifact.get("location_type") == "remote_ref":
            continue
        artifact_path = _contained(root, cast(str, artifact["path"]))
        if artifact_path in members:
            raise ValueError(f"calibration_bundle_member_duplicate:{artifact['path']}")
        relative = artifact_path.relative_to(root).as_posix()
        checksum = cast(str, artifact["sha256"])
        contents = _verify_member(artifact_path, checksum, relative)
        members[artifact_path] = VerifiedOverlayMember(
            "artifact", relative, artifact_path, checksum, len(contents),
        )

    def read_overlay(
        overlay: Path, role: Literal["primitives_manifest", "primitives_table", "fabric_profile", "l0_observations"],
    ) -> bytes:
        if overlay not in members:
            raise ValueError(f"calibration_bundle_member_unsealed:{overlay.name}")
        member = members[overlay]
        contents = _verify_member(overlay, member.sha256, member.relative_path)
        members[overlay] = VerifiedOverlayMember(role, member.relative_path, overlay, member.sha256, len(contents))
        return contents

    primitive_dir = None
    envelope = None
    if primitive_ref := refs.get("primitives_overlay_dir"):
        primitive_dir = _contained(root, cast(str, primitive_ref))
        manifest = _document(read_overlay(primitive_dir / "manifest.json", "primitives_manifest"), "primitives_manifest")
        tables = cast(Mapping[str, _PrimitiveTableRef], manifest["tables"])
        entry = tables[sku]
        table_path = _contained(primitive_dir, entry["file"])
        table = _document(read_overlay(table_path, "primitives_table"), "primitives_table")
        envelope = canonical_sha256({key: value for key, value in table.items() if key != "envelope_sha256"})
        if envelope != entry["envelope_sha256"] or envelope != table.get("envelope_sha256"):
            raise ValueError("calibration_bundle_primitive_envelope_sha256_mismatch")
        if table.get("sku") != sku:
            raise ValueError("calibration_bundle_primitive_sku_mismatch")
        provenance = table.get("provenance")
        if not _is_json_object(provenance):
            raise ValueError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:primitive_provenance")
        _require_continuity(
            {**provenance, "sku": table["sku"], "cann_version": table.get("cann_version")},
            continuity_target, fingerprint, path="$.primitives.provenance",
        )

    fabric_path = None
    warnings: tuple[str, ...] = ()
    if fabric_ref := refs.get("fabric_profile"):
        candidate = _contained(root, cast(str, fabric_ref))
        fabric = _document(read_overlay(candidate, "fabric_profile"), "fabric_profile")
        tiers = cast(Mapping[str, Mapping[str, object]], fabric.get("tiers", {}))
        rows = [
            row
            for tier in tiers.values()
            for row in cast(Mapping[str, Mapping[str, object]], tier.get("operations", {})).values()
        ]
        if (fabric.get("status") == "calibrated" and fabric.get("usable_for_link_override") is True
                and rows and all(row.get("qualified") is True and row.get("timing_mode") not in (None, "", "host_fallback")
                                 for row in rows)):
            _require_continuity(fabric, continuity_target, fingerprint, path="$.fabric_profile")
            fabric_path = candidate
        else:
            warnings = ("fabric_fit_diagnostic_only",)

    for name, reference in refs.items():
        if not reference or name in {"primitives_overlay_dir", "fabric_profile"}:
            continue
        member = _contained(root, cast(str, reference))
        if name == "l0_observations":
            projection = _document(read_overlay(member, "l0_observations"), name)
            _require_continuity(projection, continuity_target, fingerprint, path="$.l0_observations")
        elif member not in members:
            raise ValueError(f"calibration_bundle_member_unsealed:{reference}")

    def member_path(member: VerifiedOverlayMember) -> str:
        return member.relative_path

    return CalibrationBundleCustody(
        schema, digest, sku, arch, cann, driver, fingerprint, cast(str, doc.get("stack_fingerprint", "")),
        primitive_dir, envelope, fabric_path, tuple(sorted(members.values(), key=member_path)),
        warnings,
    )
