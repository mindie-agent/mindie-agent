# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read L0 primitive declarations and select certified or simulation rates.

[Role] Resolve SKU aliases, verify trusted envelopes and check die capabilities.
[Invariants] A trusted manifest digest covers the original full table document.
[Timeouts & Locks] Bounded local file reads with no locks or background work.
[Side-Effect Policy] Read local JSON and return immutable modeling inputs.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from mindie_agent.sim.ir import (
    DispatchEnvelopeSpec,
    GatherColdSurfacePoint,
    PrimitiveTableBinding,
    StridedColdSurfacePoint,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import GENERIC_ARCH_ID, DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware_links import UNCALIBRATED_SKU_WARNING

from .custody import verify_calibration_bundle as verify_bundle_custody
from .schema import (
    PRIMITIVE_SCHEMA_VERSION,
    PrimitiveCell,
    PrimitiveTable,
    PrimitiveTableSource,
    compute_envelope_sha256,
    parse_primitive_table,
)

_MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
P12_FLAG_CYCLES = 4.0
AIV_MIN_TILE_BYTES = 2048
MIX_AIC_AIV_BARRIER_ROUNDS = 6.0
MIX_AIC_AIC_BARRIER_ROUNDS = 2.0
MIX_AIC_PAIRED_SYNC_ROUNDS = 5.0
RateRole = Literal["sim", "dual"]
PrimitiveMode = Literal["bundled", "sealed_overlay", "disabled"]
ANALYTICAL_TRANSFER_SOURCES = {
    "Ascend910B4-1": "Ascend910B4",
    "Ascend950PR_9579": "Ascend950DT_9582",
}


def default_primitives_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "_data" / "primitives"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ModelingError(f"primitive_json_duplicate_key:{key}")
        result[key] = value
    return result


def _read_document(path: Path, kind: str) -> bytes:
    try:
        with path.open("rb") as stream:
            encoded = stream.read(_MAX_DOCUMENT_BYTES + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"primitive_{kind}_read_failed") from exc
    if len(encoded) > _MAX_DOCUMENT_BYTES:
        raise ModelingError(f"primitive_{kind}_too_large")
    return encoded


def _decode_json(encoded: bytes, kind: str) -> dict[str, Any]:
    try:
        raw = json.loads(encoded, object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ModelingError(f"primitive_{kind}_json_invalid") from exc
    if not isinstance(raw, dict):
        raise ModelingError(f"primitive_{kind}_mapping_required")
    return raw


def _read_json(path: Path, kind: str) -> dict[str, Any]:
    return _decode_json(_read_document(path, kind), kind)


def load_manifest(primitives_dir: Path | None = None) -> dict[str, Any]:
    directory = default_primitives_dir() if primitives_dir is None else Path(primitives_dir)
    return _parse_manifest(_read_json(directory / "manifest.json", "manifest"))


def _parse_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != PRIMITIVE_SCHEMA_VERSION or not isinstance(manifest.get("tables"), dict):
        raise ModelingError("primitive_manifest_schema_invalid")
    for entry in manifest["tables"].values():
        _validate_manifest_entry(entry)
    return manifest


def _validate_manifest_entry(entry: object) -> None:
    if not isinstance(entry, dict):
        raise ModelingError("primitive_manifest_entry_invalid")
    filename = entry.get("file")
    aliases = entry.get("compatible_skus", [])
    if (not isinstance(filename, str) or Path(filename).name != filename
            or Path(filename).suffix != ".json" or not isinstance(aliases, list)
            or any(not isinstance(alias, str) for alias in aliases)):
        raise ModelingError("primitive_manifest_entry_invalid")


def resolve_primitive_rate(
    table: PrimitiveTable, primitive_id: str, metric: str, *,
    mode: str | None = None, role: RateRole = "sim",
    allow_uncalibrated_declaration: bool = False,
) -> tuple[float, tuple[str, ...]]:
    cell = table.cell(primitive_id)
    if role == "dual":
        return cell.certified_upper_capacity(metric, mode=mode), ()
    if role != "sim":
        raise ModelingError(f"primitive_rate_role_invalid:{role}")
    band = cell.band(metric, mode=mode)
    warnings = _simulation_warnings(cell, mode, role, allow_uncalibrated_declaration, band_measured=band.p50 is not None)
    return band.resolved_sim_rate(allow_uncalibrated_declaration=allow_uncalibrated_declaration), warnings


def _nonnegative_int(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"primitive_integer_invalid:{label}")
    return value


def _declared_mode(cell: PrimitiveCell, mode: Any) -> str | None:
    return mode if isinstance(mode, str) and mode in cell.modes else None


def _optional_rate(table, primitive_id, metric, mode, role, allow, default):
    if default is not None:
        try:
            table.cell(primitive_id).band(metric, mode=mode)
        except ModelingError as exc:
            if exc.reason.startswith("primitive_metric_unknown:"):
                return default, ()
            raise
    return resolve_primitive_rate(table, primitive_id, metric, mode=mode, role=role,
                                  allow_uncalibrated_declaration=allow)


def _simulation_warnings(
    cell: PrimitiveCell, mode: str | None, role: RateRole, allow: bool, *, band_measured: bool = True,
) -> tuple[str, ...]:
    status = cell.mode_status(mode) if cell.supported else "unsupported"
    if status == "unsupported":
        raise ModelingError(f"primitive_unsupported:{cell.primitive_id}")
    if role == "sim" and (status == "unmeasured" or not band_measured):
        if not allow:
            raise ModelingError(f"primitive_unmeasured_requires_declaration:{cell.primitive_id}")
        return (UNCALIBRATED_SKU_WARNING,)
    return ()

def _check_datapath(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec, *, check_geometry: bool = True,
) -> None:
    if datapath.arch_id != GENERIC_ARCH_ID and table.arch_preset != str(datapath.arch_id):
        raise ModelingError("primitive_table_arch_mismatch")
    if not check_geometry:
        return  # Unmeasured aliases share an architecture declaration without sharing measurements.
    silicon = table.provenance.silicon_fingerprint
    geometry = {
        "l1": silicon.l1_bytes, "l0a": silicon.l0a_bytes, "l0b": silicon.l0b_bytes,
        "l0c": silicon.l0c_bytes, "ub": silicon.ub_bytes, "l2": silicon.l2_bytes,
    }
    simt = table.cell("P11_simt")
    if (
        (silicon.aic_count, silicon.aiv_count) != (datapath.aic_count, datapath.aiv_count)
        or any(geometry[pool] != size for pool, size in datapath.buffers if pool in geometry)
        or (simt.status != "unmeasured" and simt.supported != (datapath.simt_ub_carveout_bytes > 0))
    ):
        raise ModelingError("primitive_table_arch_mismatch")


def _unique_entry(matches: list[Mapping[str, Any]], reason: str) -> Mapping[str, Any]:
    if len(matches) != 1:
        raise ModelingError(reason)
    return matches[0]


def _sku_entries(entries: Mapping[str, Any], sku: str) -> list[Mapping[str, Any]]:
    return [
        value for key, value in entries.items()
        if sku in (value.get("sku", key), *value.get("compatible_skus", ()))
    ]


def load_primitives(
    sku_or_path: str | Path, *, datapath: DatapathCapabilitySpec | None = None,
    primitives_dir: Path | None = None, allow_uncalibrated_declaration: bool = False,
    require_calibrated: bool = False,
) -> PrimitiveTable:
    """Read a SKU or a table path, always verifying against the trusted manifest."""
    del allow_uncalibrated_declaration
    path = Path(sku_or_path)
    direct = isinstance(sku_or_path, Path) or path.suffix == ".json" or path.parent != Path(".") or path.is_file()
    directory = default_primitives_dir() if primitives_dir is None else Path(primitives_dir)
    manifest_blob = _read_document(directory / "manifest.json", "manifest")
    entries = _parse_manifest(_decode_json(manifest_blob, "manifest"))["tables"]
    entry = None
    if not direct:
        sku = str(sku_or_path)
        entry = _unique_entry(_sku_entries(entries, sku), f"primitive_table_sku_unknown_or_ambiguous:{sku}")
        path = directory / entry["file"]
    blob = _read_document(path, "table")
    raw = _decode_json(blob, "table")
    if direct:
        entry = _unique_entry([
            value for key, value in entries.items()
            if value["file"] == path.name or raw.get("sku") == value.get("sku", key)
        ], "primitive_table_sha256_mismatch")
    file_hash = _verify_primitive_blob(path.name, blob, entry)
    table = _table_from_entry(raw, entry)
    if datapath is not None:
        _check_datapath(table, datapath, check_geometry=direct or table.sku == sku or table.provenance.calibrated)
    if require_calibrated and not table.provenance.calibrated:
        raise ModelingError("primitive_table_uncalibrated")
    source = PrimitiveTableSource("bundled", sha256(manifest_blob).hexdigest(), ((path.name, file_hash),))
    return replace(table, source=source)


def _table_from_entry(raw: Mapping[str, Any], entry: Mapping[str, Any]) -> PrimitiveTable:
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
    if (
        raw.get("envelope_sha256") != entry.get("envelope_sha256")
        or compute_envelope_sha256(raw) != entry.get("envelope_sha256")
        or raw.get("sku") != entry.get("sku", raw.get("sku"))
        or raw.get("arch_preset") != entry.get("arch_preset", raw.get("arch_preset"))
        or raw.get("cann_version") != entry.get("cann_version", raw.get("cann_version"))
        or prov.get("calibrated") != entry.get("calibrated", prov.get("calibrated"))
        or prov.get("capture_uri") != entry.get("capture_uri", prov.get("capture_uri"))
    ):
        raise ModelingError("primitive_table_sha256_mismatch")
    warnings = () if prov.get("calibrated") else (UNCALIBRATED_SKU_WARNING,)
    return parse_primitive_table(raw, verify_envelope=False, warnings=warnings)


def _verify_primitive_blob(name: str, blob: bytes, entry: Mapping[str, Any]) -> str:
    digest = sha256(blob).hexdigest()
    if digest != entry.get("sha256", digest):
        raise ModelingError(f"primitive_member_sha256_mismatch:{name}")
    return digest


def _contained_path(root: Path, name: str) -> Path:
    relative = Path(name)
    if not name or relative.is_absolute() or ".." in relative.parts:
        raise ModelingError(f"calibration_bundle_member_path_invalid:{name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ModelingError(f"calibration_bundle_member_path_invalid:{name}")
    return path


@dataclass(frozen=True, slots=True)
class VerifiedCalibrationBundle:
    root: Path
    sku_id: str
    manifest_sha256: str
    member_hashes: tuple[tuple[str, str], ...]
    primitives_overlay_dir: Path | None
    fabric_profile: Path | None

    def read_member(self, path: Path, kind: str) -> bytes:
        """Verify the bytes that will actually be parsed against the bundle receipt."""
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ModelingError(f"calibration_bundle_member_path_invalid:{path}")
        name = path.relative_to(self.root).as_posix()
        expected = dict(self.member_hashes).get(name)
        if expected is None:
            raise ModelingError(f"calibration_bundle_member_unsealed:{name}")
        encoded = _read_document(path, kind)
        if sha256(encoded).hexdigest() != expected:
            raise ModelingError(f"calibration_bundle_member_sha256_mismatch:{name}")
        return encoded

    def read_fabric_profile(self) -> Mapping[str, Any] | None:
        if self.fabric_profile is None:
            return None
        return _decode_json(self.read_member(self.fabric_profile, "fabric_profile"), "fabric_profile")


def verify_calibration_bundle(manifest_path: str | Path) -> VerifiedCalibrationBundle:
    """Project shared custody into the simulator's existing read-only binding API."""
    try:
        custody = verify_bundle_custody(manifest_path)
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"calibration_bundle_member_read_failed:{exc.filename}") from exc
    return VerifiedCalibrationBundle(
        Path(manifest_path).resolve().parent, custody.sku_id, custody.bundle_sha256,
        tuple((member.relative_path, member.sha256) for member in custody.verified_members),
        custody.primitives_overlay_dir, custody.fabric_profile_path,
    )


def _primitive_document(path: Path, kind: str, bundle: VerifiedCalibrationBundle | None) -> bytes:
    return _read_document(path, kind) if bundle is None else bundle.read_member(path, kind)


def bind_loaded_primitive_table(
    sku: str, table: PrimitiveTable, datapath: DatapathCapabilitySpec,
) -> PrimitiveTableBinding:
    source = table.source
    if table.sku != sku:
        raise ModelingError(f"primitive_table_sku_mismatch:{table.sku}:{sku}")
    if source is None:
        raise ModelingError("primitive_table_binding_source_missing")
    _check_datapath(table, datapath)
    return PrimitiveTableBinding(
        source.mode, sku, source.manifest_sha256, source.member_hashes, table.binding_bands(),
        _gather_cold_surface(table), _dispatch_envelope_spec(table, datapath), _strided_cold_surface(table),
    )


def bind_primitive_table(
    sku: str, *, mode: PrimitiveMode, primitives_overlay_dir: str | Path | None = None,
    bundle: VerifiedCalibrationBundle | None = None, datapath: DatapathCapabilitySpec | None = None,
) -> PrimitiveTableBinding:
    """Bind an exact staged SKU or an explicitly compatible bundled table."""
    if mode == "disabled":
        return PrimitiveTableBinding("disabled", sku, "", (), ())
    if mode == "bundled":
        directory = default_primitives_dir()
    elif mode == "sealed_overlay" and primitives_overlay_dir is not None:
        directory = Path(primitives_overlay_dir).resolve()
    else:
        raise ModelingError(f"primitive_binding_mode_or_directory_invalid:{mode}")
    manifest_blob = _primitive_document(directory / "manifest.json", "manifest", bundle)
    manifest = _parse_manifest(_decode_json(manifest_blob, "manifest"))
    entries = manifest["tables"]
    if mode == "bundled":
        matches = _sku_entries(entries, sku)
        if not matches:
            return PrimitiveTableBinding("disabled", sku, "", (), ())
        selected = _unique_entry(matches, f"primitive_table_sku_unknown_or_ambiguous:{sku}")
        entries = {selected.get("sku", sku): selected}
    table, hashes = _verify_primitive_members(directory, entries, sku, mode, bundle)
    if datapath is not None:
        _check_datapath(table, datapath, check_geometry=table.sku == sku or table.provenance.calibrated)
    digest = bundle.manifest_sha256 if bundle else sha256(manifest_blob).hexdigest()
    envelope = _dispatch_envelope_spec(table, datapath) if datapath is not None else None
    return PrimitiveTableBinding(
        mode, sku, digest, bundle.member_hashes if bundle else hashes, table.binding_bands(),
        _gather_cold_surface(table), envelope, _strided_cold_surface(table),
    )


def _verify_primitive_members(
    directory: Path, entries: Mapping[str, Any], sku: str, mode: PrimitiveMode,
    bundle: VerifiedCalibrationBundle | None,
) -> tuple[PrimitiveTable, tuple[tuple[str, str], ...]]:
    selected = None
    hashes: dict[str, str] = {}
    for key, entry in entries.items():
        name = entry["file"]
        if name in hashes:
            raise ModelingError(f"primitive_manifest_member_duplicate:{name}")
        blob = _primitive_document(_contained_path(directory, name), "table", bundle)
        hashes[name] = _verify_primitive_blob(name, blob, entry)
        table = _table_from_entry(_decode_json(blob, "table"), entry)
        if table.sku != entry.get("sku", key):
            raise ModelingError(f"primitive_table_sku_mismatch:{table.sku}:{key}")
        if table.sku == sku or mode == "bundled":
            if selected is not None:
                raise ModelingError(f"primitive_table_sku_unknown_or_ambiguous:{sku}")
            selected = table
    if selected is None:
        raise ModelingError(f"primitive_table_sku_mismatch:{sku}")
    return selected, tuple(sorted(hashes.items()))


_SIM_RATE_METRICS: tuple[tuple[str, str, str, str | None], ...] = (
    ("mte2_aic", "P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", "aic_count"),
    ("mte2_aiv", "P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", "aiv_count"),
    ("fixpipe", "P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic", "aic_count"),
    ("mte3", "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", "aiv_count"),
    ("l2", "P05_l2_residency_reuse", "l2_die_bytes_per_s", None),
    ("vector", "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", "aiv_count"),
    ("simt", "P11_simt", "simt_ops_per_s_per_aiv", "aiv_count"),
)
_MMAD_MODE_DTYPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bf16", ("bf16", "bfloat16")),
    ("fp16", ("fp16", "float16")),
    ("fp32", ("fp32", "float32")),
    ("int8", ("int8",)),
    ("fp8_e4m3", ("fp8_e4m3", "fp8")),
    ("fp8_e5m2", ("fp8_e5m2",)),
    ("mxfp8", ("mxfp8",)),
    ("mxfp4", ("mxfp4",)),
)


@dataclass(frozen=True, slots=True)
class CalibratedRateOverlay:
    """Resolved per-die ``sim_rate_p50`` production pricing view from one PrimitiveTable."""

    sku: str
    cann_version: str
    envelope_sha256: str
    rates: tuple[tuple[str, float], ...] = ()
    compute_peaks: tuple[tuple[str, float], ...] = ()
    hbm_read_bytes_per_s: float | None = None
    hbm_write_bytes_per_s: float | None = None
    hbm_rw11_bytes_per_s: float | None = None
    hbm_rw21_bytes_per_s: float | None = None
    hbm_rw_alpha: float | None = None
    l2_die_bytes_per_s: float | None = None
    l2_contiguous_bytes_per_s: float | None = None
    coverage_gaps: tuple[str, ...] = ()

    @property
    def identity(self) -> tuple:
        return (
            self.sku, self.cann_version, self.envelope_sha256,
            self.rates, self.compute_peaks,
            self.hbm_read_bytes_per_s, self.hbm_write_bytes_per_s,
            self.hbm_rw11_bytes_per_s, self.hbm_rw21_bytes_per_s,
            self.hbm_rw_alpha, self.l2_die_bytes_per_s,
            self.l2_contiguous_bytes_per_s,
        )


def _table_band_p50(table: PrimitiveTable, primitive_id: str, metric: str, *, mode: str | None = None) -> float | None:
    try:
        cell = table.cell(primitive_id)
    except ModelingError:
        return None
    if not cell.supported or (mode is not None and mode not in cell.modes) or cell.mode_status(mode) == "unsupported":
        return None
    try:
        band = cell.band(metric, mode=mode)
    except ModelingError:
        return None
    return float(band.p50) if (band.p50 is not None and band.p50 > 0.0) else None


def _cap_cube_peak(datapath: DatapathCapabilitySpec, dtype: str, peak: float) -> float:
    arch_peak = datapath.cube_peak(dtype)
    return min(peak, arch_peak) if arch_peak > 0.0 else peak


def is_sku_compatible_with_table(
    table: Any, sku: str, *, primitives_dir: Path | None = None,
) -> bool:
    """True when ``sku`` is explicitly compatible with ``table`` per shipped manifest."""
    table_sku = str(getattr(table, "sku", "") or "")
    target_sku = str(sku or "")
    if not table_sku or not target_sku:
        return False
    if table_sku == target_sku:
        return True
    try:
        entries = load_manifest(default_primitives_dir() if primitives_dir is None else Path(primitives_dir))["tables"]
    except ModelingError:
        return False
    entry = entries.get(table_sku) or next(
        (v for v in entries.values() if v.get("sku") == table_sku), None,
    )
    if entry is None:
        return False
    allowed = (table_sku, *entry.get("compatible_skus", ()))
    if target_sku in allowed:
        return True
    transfer_sku = ANALYTICAL_TRANSFER_SOURCES.get(target_sku)
    return target_sku in entry.get("analytical_transfer_skus", ()) or transfer_sku in allowed


def validate_table_sku_compatibility(
    table: Any, sku: str, *, primitives_dir: Path | None = None,
) -> None:
    """Fail closed when ``table`` is not manifest-compatible with ``sku``."""
    if not is_sku_compatible_with_table(table, sku, primitives_dir=primitives_dir):
        raise ModelingError(f"primitive_table_sku_mismatch:{getattr(table, 'sku', '')}:{sku}")


def resolve_sim_rate_overlay(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec, *, sku: str = "",
) -> CalibratedRateOverlay:
    """Bind calibrated ``sim_rate_p50`` supply from canonical ``PrimitiveTable`` for one die."""
    if not isinstance(table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(table).__name__}")
    if sku:
        validate_table_sku_compatibility(table, sku)
    if datapath.arch_id != GENERIC_ARCH_ID and table.arch_preset != str(datapath.arch_id):
        raise ModelingError("primitive_table_arch_mismatch")
    if sku and table.sku and sku != table.sku:
        # Compatible SKUs within the same arch_preset are permitted when datapath matches.
        _check_datapath(table, datapath)
    rates_map: dict[str, float] = {}
    peaks_map: dict[str, float] = {}
    gaps: list[str] = []
    def cap_bw(value, limit):
        return min(value, limit) if value is not None and limit > 0.0 else value

    hbm_r = cap_bw(_table_band_p50(table, "P01_datacopy", "hbm_read_bytes_per_s"), datapath.hbm_read_bytes_per_s)
    hbm_w = cap_bw(_table_band_p50(table, "P01_datacopy", "hbm_write_bytes_per_s"), datapath.hbm_write_bytes_per_s)
    hbm_rw11 = cap_bw(_table_band_p50(table, "P01_datacopy", "hbm_rw11_bytes_per_s"), datapath.hbm_read_bytes_per_s)
    hbm_rw21 = cap_bw(_table_band_p50(table, "P01_datacopy", "hbm_rw21_bytes_per_s"), datapath.hbm_read_bytes_per_s)
    l2_die = _table_band_p50(table, "P05_l2_residency_reuse", "l2_die_bytes_per_s")
    l2_contiguous = None
    try:
        p05_params = table.cell("P05_l2_residency_reuse").parameters or {}
        for entry in p05_params.get("l2_stride_conflict") or ():
            if isinstance(entry, Mapping) and entry.get("kind") == "contiguous":
                val = entry.get("bps_p50")
                if isinstance(val, (int, float)) and float(val) > 0.0:
                    l2_contiguous = float(val)
                    break
    except ModelingError:
        pass
    hbm_alpha_val = None
    try:
        alpha_band = table.cell("P01_datacopy").band("hbm_rw_alpha")
        if alpha_band.p50 is not None and alpha_band.p50 >= 0.0:
            hbm_alpha_val = float(alpha_band.p50)
    except ModelingError:
        pass
    if hbm_r is None:
        gaps.append("P01_datacopy:hbm_read_bytes_per_s")
    if hbm_w is None:
        gaps.append("P01_datacopy:hbm_write_bytes_per_s")
    if hbm_r is not None or hbm_w is not None:
        rates_map["hbm"] = min(v for v in (hbm_r, hbm_w) if v is not None)
    for role, pid, metric, owner_attr in _SIM_RATE_METRICS:
        per_unit = _table_band_p50(table, pid, metric)
        if per_unit is None:
            gaps.append(f"{pid}:{metric}")
            continue
        scale = int(getattr(datapath, owner_attr)) if owner_attr else 1
        if scale > 0:
            rates_map[role] = per_unit * scale
    aic = int(datapath.aic_count)
    if aic > 0:
        for mode, dtypes in _MMAD_MODE_DTYPES:
            per_aic = _table_band_p50(table, "P06_mmad", "cube_only_rate", mode=mode)
            if per_aic is None:
                gaps.append(f"P06_mmad:{mode}")
                continue
            peak = _cap_cube_peak(datapath, mode, per_aic * aic)
            for dt in dtypes:
                peaks_map[dt] = peak
    return CalibratedRateOverlay(
        sku=table.sku,
        cann_version=table.cann_version,
        envelope_sha256=table.canonical_envelope_sha256(),
        rates=tuple(sorted(rates_map.items())),
        compute_peaks=tuple(sorted(peaks_map.items())),
        hbm_read_bytes_per_s=hbm_r,
        hbm_write_bytes_per_s=hbm_w,
        hbm_rw11_bytes_per_s=hbm_rw11,
        hbm_rw21_bytes_per_s=hbm_rw21,
        hbm_rw_alpha=hbm_alpha_val,
        l2_die_bytes_per_s=l2_die,
        l2_contiguous_bytes_per_s=l2_contiguous,
        coverage_gaps=tuple(sorted(dict.fromkeys(gaps))),
    )


@dataclass(frozen=True, slots=True)
class CalibratedDispatchEnvelope(DispatchEnvelopeSpec):
    """Calibrated hardware kernel-launch and cross-core block-dispatch envelope."""

    sku: str
    envelope_sha256: str

    def mix_aic_floor_ms(self, cube_floor_ms: float) -> float:
        """Inclusive coupled MIX_AIC kernel completion floor (AIC + AIV + FFTS+ sync)."""
        return DispatchEnvelopeSpec.mix_aic_floor_ms(
            self,
            cube_floor_ms,
            aiv_barrier_rounds=MIX_AIC_AIV_BARRIER_ROUNDS,
            aic_barrier_rounds=MIX_AIC_AIC_BARRIER_ROUNDS,
            paired_sync_rounds=MIX_AIC_PAIRED_SYNC_ROUNDS,
        )


def resolve_dispatch_envelope(
    table: Any, datapath: DatapathCapabilitySpec,
) -> CalibratedDispatchEnvelope | None:
    """Derive a physical dispatch/block-startup envelope from calibrated P12/P13/P15/P16."""
    if not isinstance(table, PrimitiveTable) or not table.provenance.calibrated:
        return None
    envelope = _dispatch_envelope_spec(table, datapath)
    if envelope is None:
        return None
    return CalibratedDispatchEnvelope(
        **asdict(envelope), sku=table.sku, envelope_sha256=table.canonical_envelope_sha256(),
    )


def _dispatch_envelope_spec(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec,
) -> DispatchEnvelopeSpec | None:
    if not table.provenance.calibrated:
        return None
    issue_ns = _table_band_p50(table, "P15_rts_stars", "issue_interval_ns")
    aiv_first_ns = _table_band_p50(table, "P15_rts_stars", "aiv_first_issue_ns")
    aiv_bar_ns = _table_band_p50(table, "P13_crosscore_sync", "mode0_aiv_barrier_ns")
    paired_ns = _table_band_p50(table, "P13_crosscore_sync", "mode2_paired_ns")
    if issue_ns is None or aiv_bar_ns is None or paired_ns is None:
        return None
    aic_bar_ns = _table_band_p50(table, "P13_crosscore_sync", "mode0_aic_barrier_ns")
    event_ns = _table_band_p50(table, "P16_multistream_core_control", "stream_event_ns") or 0.0
    flag_ns = _table_band_p50(table, "P12_intracore_flag", "flag_ns")
    if flag_ns is not None and flag_ns > 0.0:
        clock_period_ms = (flag_ns / P12_FLAG_CYCLES) / NS_PER_MS
    else:
        clock_hz = datapath.clock_hz
        if clock_hz is None or not math.isfinite(clock_hz) or clock_hz <= 0.0:
            raise ModelingError("dispatch_envelope_clock_hz_missing")
        clock_period_ms = MS_PER_SECOND / clock_hz
    stars = table.cell("P15_rts_stars")

    def stars_ms(metric: str) -> float:
        return (_table_band_p50(table, "P15_rts_stars", metric) or 0.0) / NS_PER_MS

    p13_params = table.cell("P13_crosscore_sync").parameters or {}
    issue_ms = issue_ns / NS_PER_MS
    first_issue_ms = (
        (aiv_first_ns / NS_PER_MS) if (aiv_first_ns is not None and aiv_first_ns > 0.0) else issue_ms
    )
    aiv_bar_ms = aiv_bar_ns / NS_PER_MS
    aic_bar_ms = (aic_bar_ns if aic_bar_ns is not None else aiv_bar_ns) / NS_PER_MS
    paired_ms = paired_ns / NS_PER_MS
    event_ms = event_ns / NS_PER_MS
    # Ordinary independent-block AIV kernels pay only P15 RTS/STARS dispatch (no SyncAll / paired sync).
    aiv_min_ms = issue_ms
    aiv_full_ms = max(first_issue_ms, issue_ms) + issue_ms
    return DispatchEnvelopeSpec(
        aiv_count=max(1, int(datapath.aiv_count)),
        aic_count=max(1, int(datapath.aic_count)),
        mode4_supported=bool(p13_params.get("mode4_supported", False)),
        issue_interval_ms=issue_ms,
        aiv_barrier_ms=aiv_bar_ms,
        aic_barrier_ms=aic_bar_ms,
        paired_sync_ms=paired_ms,
        stream_event_ms=event_ms,
        clock_period_ms=clock_period_ms,
        aiv_min_block_floor_ms=aiv_min_ms,
        aiv_full_die_floor_ms=aiv_full_ms,
        host_submit_ms=stars_ms("host_submit_ns"),
        host_submit_burst_ms=stars_ms("host_submit_burst_ns"),
        npugraph_issue_ms=stars_ms("npugraph_issue_ns"),
        issue_interval_includes_min_kernel=stars.parameters.get("issue_interval_includes_min_kernel", False),
        min_kernel_floor_ms=stars_ms("min_kernel_floor_ns"),
        aic_first_issue_ms=stars_ms("aic_first_issue_ns"),
        aiv_first_issue_ms=stars_ms("aiv_first_issue_ns"),
        stars_queue_depth=_nonnegative_int(stars.parameters.get("queue_depth", 64), "queue_depth", 1),
        graph_task_update_ms=stars_ms("graph_task_update_ns"),
        aicpu_launch_floor_ms=(_table_band_p50(table, "P17_aicpu_metadata_launch", "aicpu_base_ns") or 0.0) / NS_PER_MS,
        provenance=table.provenance.capture_uri,
    )


def _strided_cold_surface(table: PrimitiveTable) -> tuple[StridedColdSurfacePoint, ...]:
    params = table.cell("P01_datacopy").parameters
    return tuple(
        StridedColdSurfacePoint(point["row_bytes"], point["stride_bytes"], point["bps_p50"], point.get("l2_cached", True))
        for key in ("strided_cold_surface", "strided_cold_bypass_surface")
        for point in params.get(key, ())
    )


def resolve_gather_cold_bw(
    table: Any,
    row_bytes: int | float,
    *,
    scatter: bool = True,
) -> float | None:
    """Interpolate sealed ``P01_datacopy.parameters.gather_v2_cold_surface`` (bytes/s)."""
    if isinstance(row_bytes, bool) or not isinstance(row_bytes, (int, float)):
        raise ModelingError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
    target = float(row_bytes)
    if not math.isfinite(target) or target <= 0.0:
        raise ModelingError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
    if not isinstance(table, PrimitiveTable):
        return None
    binding = PrimitiveTableBinding("bundled", table.sku, "", (), (), _gather_cold_surface(table))
    return binding.gather_cold_bw(target, scatter=scatter)


def _gather_cold_surface(table: PrimitiveTable) -> tuple[GatherColdSurfacePoint, ...]:
    cell = table.cell("P01_datacopy")
    surface = (cell.parameters or {}).get("gather_v2_cold_surface")
    if not isinstance(surface, Mapping):
        return ()
    points_by_row: dict[float, dict[str, float]] = {}
    for label, entry in surface.items():
        if not isinstance(entry, Mapping):
            continue
        raw_row = entry.get("row_bytes")
        if isinstance(raw_row, bool) or not isinstance(raw_row, (int, float)):
            stripped = str(label).strip().rstrip("Bb")
            try:
                raw_row = float(stripped)
            except ValueError:
                continue
        row = float(raw_row)
        if not math.isfinite(row) or row <= 0.0:
            continue
        for metric in ("random_scatter_rw_bps", "sequential_rw_bps"):
            bps = entry.get(metric)
            if type(bps) in (int, float) and math.isfinite(bps) and bps > 0.0:
                points_by_row.setdefault(row, {})[metric] = float(bps)
    return tuple(
        GatherColdSurfacePoint(row, modes.get("random_scatter_rw_bps", 0.0),
                               modes.get("sequential_rw_bps", 0.0))
        for row, modes in sorted(points_by_row.items())
    )


__all__ = [
    "AIV_MIN_TILE_BYTES", "CalibratedDispatchEnvelope", "CalibratedRateOverlay",
    "RateRole", "default_primitives_dir", "is_sku_compatible_with_table",
    "load_manifest", "load_primitives", "resolve_dispatch_envelope",
    "resolve_gather_cold_bw", "resolve_primitive_rate", "resolve_sim_rate_overlay",
    "validate_table_sku_compatibility",
]
