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

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir import (
    DispatchEnvelopeSpec,
    GatherColdSurfacePoint,
    PrimitiveTableBinding,
    StridedColdSurfacePoint,
)
from mindie_agent.sim.ir.bindings import (
    CalibratedRateEntry,
    CanonicalValueEncoder,
    PhysicalRateOverlay,
    PrimitiveBandEntry,
    ResourceKey,
    VerifiedMemberHash,
)
from mindie_agent.sim.ir.op_contracts import CaptureMode
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import GENERIC_ARCH_ID, DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware_links import UNCALIBRATED_SKU_WARNING
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue
from mindie_agent.sim.schema.json_wire import (
    decode_json_object,
    encode_json,
    parse_json,
    wire_array,
)

from .custody import verify_calibration_bundle as verify_bundle_custody
from .schema import (
    PRIMITIVE_SCHEMA_VERSION,
    PrimitiveCell,
    PrimitiveTable,
    PrimitiveTableSource,
    TaskQueueLevel,
    UncertaintyBand,
    compute_envelope_sha256,
    execution_band_mode,
    parse_primitive_table,
)

_STARS_PRIMITIVE_TABLE: ContextVar[Slot[PrimitiveTable]] = ContextVar("sim_stars_primitive_table", default=EMPTY_SLOT)


@contextmanager
def bind_stars_primitive_table(table: Slot[PrimitiveTable]) -> Iterator[Slot[PrimitiveTable]]:
    token = _STARS_PRIMITIVE_TABLE.set(table)
    try:
        yield table
    finally:
        _STARS_PRIMITIVE_TABLE.reset(token)


def active_stars_primitive_table() -> Slot[PrimitiveTable]:
    return _STARS_PRIMITIVE_TABLE.get()


_MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
_MAX_CACHED_PRIMITIVE_DOCUMENTS = 16
_DEFAULT_STARS_QUEUE_DEPTH = 64
MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
P12_FLAG_CYCLES = 4.0
AIV_MIN_TILE_BYTES = 2048
MIX_AIC_AIV_BARRIER_ROUNDS = 6
MIX_AIC_AIC_BARRIER_ROUNDS = 2
MIX_AIC_PAIRED_SYNC_ROUNDS = 5
RateRole = Literal["sim", "dual"]
PrimitiveMode = Literal["bundled", "sealed_overlay", "disabled"]
DispatchCost = Literal[
    "issue_interval_ms", "aiv_barrier_ms", "aic_barrier_ms", "paired_sync_ms",
    "stream_event_ms", "host_submit_ms", "host_submit_burst_ms", "npugraph_issue_ms",
    "min_kernel_floor_ms", "aic_first_issue_ms", "aiv_first_issue_ms",
    "graph_task_update_ms", "aicpu_launch_floor_ms",
]
_P13 = "P13_crosscore_sync"
_P15 = "P15_rts_stars"
_DISPATCH_METRICS: dict[DispatchCost, tuple[str, str]] = {
    "issue_interval_ms": (_P15, "issue_interval_ns"),
    "aiv_barrier_ms": (_P13, "mode0_aiv_barrier_ns"),
    "aic_barrier_ms": (_P13, "mode0_aic_barrier_ns"),
    "paired_sync_ms": (_P13, "mode2_paired_ns"),
    "stream_event_ms": ("P16_multistream_core_control", "stream_event_ns"),
    "host_submit_ms": (_P15, "host_submit_ns"),
    "host_submit_burst_ms": (_P15, "host_submit_burst_ns"),
    "npugraph_issue_ms": (_P15, "npugraph_issue_ns"),
    "min_kernel_floor_ms": (_P15, "min_kernel_floor_ns"),
    "aic_first_issue_ms": (_P15, "aic_first_issue_ns"),
    "aiv_first_issue_ms": (_P15, "aiv_first_issue_ns"),
    "graph_task_update_ms": (_P15, "graph_task_update_ns"),
    "aicpu_launch_floor_ms": ("P17_aicpu_metadata_launch", "aicpu_base_ns"),
}
_BASE_DISPATCH_COSTS: tuple[DispatchCost, ...] = ("issue_interval_ms", "aiv_barrier_ms", "paired_sync_ms")
ANALYTICAL_TRANSFER_SOURCES = {
    "Ascend910B4-1": "Ascend910B4",
    "Ascend950PR_9579": "Ascend950DT_9582",
}
# Arch22 A2/A3 SKUs share core-local geometry and may differ in core counts and L2 size.
_BUNDLED_CALIBRATION_TRANSFERS = {
    "Ascend910B1": "Ascend910B4",
    "Ascend910B2": "Ascend910B4",
    "Ascend910B2C": "Ascend910B4",
    "Ascend910B3": "Ascend910B4",
    "Ascend910B4-1": "Ascend910B4",
    "Ascend910_9372": "Ascend910_9362",
}
# Exact per-die geometry aliases preserve the measured SKU and calibration clock.
_BUNDLED_CALIBRATION_ALIASES = {
    "Ascend910_9381": "Ascend910_9382",
    "Ascend910_9391": "Ascend910_9382",
    "Ascend910_9392": "Ascend910_9382",
    "Ascend950DT_9581": "Ascend950DT_9582",
    **_BUNDLED_CALIBRATION_TRANSFERS,
}


def default_primitives_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "_data" / "primitives"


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


def _decode_json(encoded: bytes, kind: str) -> JsonObject:
    try:
        raw = parse_json(encoded)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ModelingError(f"primitive_{kind}_json_invalid") from exc
    if not isinstance(raw, dict):
        raise ModelingError(f"primitive_{kind}_mapping_required")
    return raw


def _read_json(path: Path, kind: str) -> JsonObject:
    return _decode_json(_read_document(path, kind), kind)


def load_manifest(primitives_dir: Slot[Path] = EMPTY_SLOT) -> JsonObject:
    directory = primitives_dir.value_or(default_primitives_dir())
    return _parse_manifest(_read_json(directory / "manifest.json", "manifest"))


def _parse_manifest(manifest: JsonObject) -> JsonObject:
    if manifest.get("schema_version") != PRIMITIVE_SCHEMA_VERSION:
        raise ModelingError("primitive_manifest_schema_invalid")
    _manifest_entries(manifest)
    return manifest


def _manifest_entries(manifest: Mapping[str, JsonValue]) -> dict[str, JsonObject]:
    tables = manifest.get("tables")
    if not isinstance(tables, dict):
        raise ModelingError("primitive_manifest_schema_invalid")
    return {key: _validate_manifest_entry(entry) for key, entry in tables.items()}


def _entry_filename(entry: Mapping[str, JsonValue]) -> str:
    filename = entry.get("file")
    if not isinstance(filename, str) or Path(filename).name != filename or Path(filename).suffix != ".json":
        raise ModelingError("primitive_manifest_entry_invalid")
    return filename


def _validate_manifest_entry(entry: JsonValue) -> JsonObject:
    if not isinstance(entry, dict):
        raise ModelingError("primitive_manifest_entry_invalid")
    _entry_filename(entry)
    aliases = entry.get("compatible_skus", [])
    if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
        raise ModelingError("primitive_manifest_entry_invalid")
    return entry


def resolve_primitive_rate(
    table: PrimitiveTable, primitive_id: str, metric: str, *,
    mode: Slot[str] = EMPTY_SLOT, role: RateRole = "sim",
    allow_uncalibrated_declaration: bool = False,
) -> tuple[float, tuple[str, ...]]:
    cell = table.cell(primitive_id)
    if role == "dual":
        return cell.certified_upper_capacity(metric, mode=mode), ()
    if role != "sim":
        raise ModelingError(f"primitive_rate_role_invalid:{role}")
    cell.require_sim_mode(metric, mode)
    band = cell.band(metric, mode=mode)
    if metric in cell.execution_metrics:
        allow_uncalibrated_declaration = False
    warnings = _simulation_warnings(
        cell, mode, role, allow_uncalibrated_declaration,
        band_measured=band.p50.present, point_observed=band.observation_id.present,
    )
    return band.resolved_sim_rate(allow_uncalibrated_declaration=allow_uncalibrated_declaration), warnings


def _nonnegative_int(value: JsonValue | FrozenJsonValue, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"primitive_integer_invalid:{label}")
    return value


def _declared_mode(cell: PrimitiveCell, mode: JsonValue | FrozenJsonValue) -> Slot[str]:
    return Slot.of(mode) if isinstance(mode, str) and mode in cell.modes else EMPTY_SLOT


def _optional_rate(
    table: PrimitiveTable, primitive_id: str, metric: str, mode: Slot[str],
    role: RateRole, allow: bool, default: Slot[float],
) -> tuple[float, tuple[str, ...]]:
    if default.present:
        try:
            table.cell(primitive_id).band(metric, mode=mode)
        except ModelingError as exc:
            if exc.reason.startswith("primitive_metric_unknown:"):
                return default.value, ()
            raise
    return resolve_primitive_rate(table, primitive_id, metric, mode=mode, role=role,
                                  allow_uncalibrated_declaration=allow)


def _simulation_warnings(
    cell: PrimitiveCell, mode: Slot[str], role: RateRole, allow: bool, *,
    band_measured: bool = True, point_observed: bool = False,
) -> tuple[str, ...]:
    status = cell.mode_status(mode) if cell.supported else "unsupported"
    if status == "unsupported":
        raise ModelingError(f"primitive_unsupported:{cell.primitive_id}")
    if role == "sim" and not point_observed and (status == "unmeasured" or not band_measured):
        if not allow:
            raise ModelingError(f"primitive_unmeasured_requires_declaration:{cell.primitive_id}")
        return (UNCALIBRATED_SKU_WARNING,)
    return ()

def _check_datapath(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec, *, check_geometry: bool = True,
    calibration_core_counts: Slot[tuple[int, int]] = EMPTY_SLOT,
    sku: str = "",
) -> None:
    if datapath.arch_id != GENERIC_ARCH_ID and table.arch_preset != str(datapath.arch_id):
        raise ModelingError("primitive_table_arch_mismatch")
    if not check_geometry:
        return  # Unmeasured aliases share an architecture declaration without sharing measurements.
    silicon = table.provenance.silicon_fingerprint
    # The transferable Arch22 calibration shares core-local storage and
    # instructions. The target supplies its own enabled cores and L2 size.
    transferred = _BUNDLED_CALIBRATION_TRANSFERS.get(sku) == table.sku
    geometry = {
        "l1": silicon.l1_bytes, "l0a": silicon.l0a_bytes, "l0b": silicon.l0b_bytes,
        "l0c": silicon.l0c_bytes, "ub": silicon.ub_bytes,
    }
    if not transferred:
        geometry["l2"] = silicon.l2_bytes
    simt = table.cell("P11_simt")
    if (
        (not transferred and (silicon.aic_count, silicon.aiv_count)
         != (calibration_core_counts.value_or((datapath.aic_count, datapath.aiv_count))))
        or any(geometry[pool] != size for pool, size in datapath.buffers if pool in geometry)
        or (simt.status != "unmeasured" and simt.supported != (datapath.simt_ub_carveout_bytes > 0))
    ):
        raise ModelingError("primitive_table_arch_mismatch")


def _unique_entry(matches: list[JsonObject], reason: str) -> JsonObject:
    if len(matches) != 1:
        raise ModelingError(reason)
    return matches[0]


def _sku_entries(entries: Mapping[str, JsonObject], sku: str) -> list[JsonObject]:
    return [
        value for key, value in entries.items()
        if sku == value.get("sku", key) or sku in wire_array(value.get("compatible_skus", []), "primitive_manifest_aliases_invalid")
    ]


def _bundled_sku_entries(entries: Mapping[str, JsonObject], sku: str) -> list[JsonObject]:
    return _sku_entries(entries, sku) or _sku_entries(entries, _BUNDLED_CALIBRATION_ALIASES.get(sku, sku))


class PrimitiveSkuLookupError(ModelingError):
    """The manifest has no unique table for the requested SKU."""


def load_primitives(
    sku_or_path: str | Path, *, datapath: Slot[DatapathCapabilitySpec] = EMPTY_SLOT,
    primitives_dir: Slot[Path] = EMPTY_SLOT, allow_uncalibrated_declaration: bool = False,
    require_calibrated: bool = False,
) -> PrimitiveTable:
    """Read a SKU or a table path, always verifying against the trusted manifest."""
    del allow_uncalibrated_declaration
    path = Path(sku_or_path)
    direct = not isinstance(sku_or_path, str) or path.suffix == ".json" or path.parent != Path(".") or path.is_file()
    directory = primitives_dir.value_or(default_primitives_dir())
    manifest_blob = _read_document(directory / "manifest.json", "manifest")
    sku = "" if direct else str(sku_or_path)
    bundled = not primitives_dir.present
    if not direct:
        path = directory / _primitive_filename(manifest_blob, sku, bundled)
    blob = _read_document(path, "table")
    table = _load_primitive_documents(manifest_blob, blob, path.name, sku, bundled, direct)
    if datapath.present:
        _check_datapath(
            table, datapath.value, check_geometry=direct or table.sku == sku or table.provenance.calibrated,
            sku=sku if not primitives_dir.present else "",
        )
    if require_calibrated and not table.provenance.calibrated:
        raise ModelingError("primitive_table_uncalibrated")
    return table


def _sku_entry(entries: Mapping[str, JsonObject], sku: str, bundled: bool) -> JsonObject:
    matches = _bundled_sku_entries(entries, sku) if bundled else _sku_entries(entries, sku)
    if len(matches) != 1:
        raise PrimitiveSkuLookupError(f"primitive_table_sku_unknown_or_ambiguous:{sku}")
    return matches[0]


@_bounded_lru_cache(maxsize=_MAX_CACHED_PRIMITIVE_DOCUMENTS)
def _primitive_filename(manifest_blob: bytes, sku: str, bundled: bool) -> str:
    entries = _manifest_entries(_parse_manifest(_decode_json(manifest_blob, "manifest")))
    return _entry_filename(_sku_entry(entries, sku, bundled))


@_bounded_lru_cache(maxsize=_MAX_CACHED_PRIMITIVE_DOCUMENTS)
def _load_primitive_documents(
    manifest_blob: bytes, blob: bytes, name: str, sku: str, bundled: bool, direct: bool,
) -> PrimitiveTable:
    """Cache verified immutable tables by content so changed files are revalidated."""
    entries = _manifest_entries(_parse_manifest(_decode_json(manifest_blob, "manifest")))
    if direct:
        raw = _decode_json(blob, "table")
        entry = _unique_entry([
            value for key, value in entries.items()
            if value["file"] == name or raw.get("sku") == value.get("sku", key)
        ], "primitive_table_sha256_mismatch")
    else:
        entry = _sku_entry(entries, sku, bundled)
    file_hash = _verify_primitive_blob(name, blob, entry)
    table = _parse_verified_table(blob, encode_json(entry))
    source = PrimitiveTableSource("bundled", sha256(manifest_blob).hexdigest(), ((name, file_hash),))
    return replace(table, source=Slot.of(source))


@_bounded_lru_cache(maxsize=_MAX_CACHED_PRIMITIVE_DOCUMENTS)
def _parse_verified_table(blob: bytes, entry_json: str) -> PrimitiveTable:
    return _table_from_entry(_decode_json(blob, "table"), decode_json_object(entry_json))


def _table_from_entry(raw: Mapping[str, JsonValue], entry: Mapping[str, JsonValue]) -> PrimitiveTable:
    provenance = raw.get("provenance")
    prov = provenance if isinstance(provenance, dict) else {}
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


def _verify_primitive_blob(name: str, blob: bytes, entry: Mapping[str, JsonValue]) -> str:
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
    primitives_overlay_dir: Slot[Path]
    fabric_profile: Slot[Path]

    def read_member(self, path: Path, kind: str) -> bytes:
        """Verify the bytes that will actually be parsed against the bundle receipt."""
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ModelingError(f"calibration_bundle_member_path_invalid:{path}")
        name = path.relative_to(self.root).as_posix()
        expected = next((digest for member, digest in self.member_hashes if member == name), None)
        if expected is None:
            raise ModelingError(f"calibration_bundle_member_unsealed:{name}")
        encoded = _read_document(path, kind)
        if sha256(encoded).hexdigest() != expected:
            raise ModelingError(f"calibration_bundle_member_sha256_mismatch:{name}")
        return encoded

    def read_fabric_profile(self) -> Slot[JsonObject]:
        if not self.fabric_profile.present:
            return EMPTY_SLOT
        return Slot.of(_decode_json(self.read_member(self.fabric_profile.value, "fabric_profile"), "fabric_profile"))


def verify_calibration_bundle(manifest_path: str | Path) -> VerifiedCalibrationBundle:
    """Project shared custody into the simulator's existing read-only binding API."""
    try:
        custody = verify_bundle_custody(manifest_path)
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise ModelingError(f"calibration_bundle_manifest_invalid:{exc}") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"calibration_bundle_member_read_failed:{Path(manifest_path).name}") from exc
    return VerifiedCalibrationBundle(
        Path(manifest_path).resolve().parent, custody.sku_id, custody.bundle_sha256,
        tuple((member.relative_path, member.sha256) for member in custody.verified_members),
        Slot.of(custody.primitives_overlay_dir) if custody.primitives_overlay_dir is not None else EMPTY_SLOT,
        Slot.of(custody.fabric_profile_path) if custody.fabric_profile_path is not None else EMPTY_SLOT,
    )


def _primitive_document(path: Path, kind: str, bundle: Slot[VerifiedCalibrationBundle]) -> bytes:
    return bundle.value.read_member(path, kind) if bundle.present else _read_document(path, kind)


def _rate_binding_bands(table: PrimitiveTable, *, execution_mode: Slot[str] = EMPTY_SLOT) -> tuple[PrimitiveBandEntry, ...]:
    bands = table.binding_bands(execution_mode=execution_mode)
    cell = table.cell("P05_l2_residency_reuse")
    rows = cell.parameters.get("l2_stride_conflict", ())
    if isinstance(rows, tuple):
        for row in rows:
            if isinstance(row, FrozenJsonMapping) and row.get("kind") == "contiguous":
                rate = _frozen_number(row["bps_p50"], "l2_stride_conflict")
                bands = tuple(sorted((*bands, (_L2_CONTIGUOUS, rate))))
                break
    return tuple(PrimitiveBandEntry(ResourceKey(name), rate) for name, rate in bands)


def bind_loaded_primitive_table(
    sku: str, table: PrimitiveTable, datapath: DatapathCapabilitySpec,
    *, required_dispatch_costs: tuple[DispatchCost, ...] = (),
    calibration_core_counts: Slot[tuple[int, int]] = EMPTY_SLOT,
    capture_mode: CaptureMode = "eager", task_queue_level: TaskQueueLevel = 2,
) -> PrimitiveTableBinding:
    source = table.source
    if table.sku != sku:
        aliases = (_bundled_sku_entries(_manifest_entries(load_manifest()), sku)
                   if calibration_core_counts.present or sku in _BUNDLED_CALIBRATION_ALIASES else ())
        if not any(entry.get("sku") == table.sku for entry in aliases):
            raise ModelingError(f"primitive_table_sku_mismatch:{table.sku}:{sku}")
    if not source.present:
        raise ModelingError("primitive_table_binding_source_missing")
    _check_datapath(table, datapath, calibration_core_counts=calibration_core_counts, sku=sku)
    return PrimitiveTableBinding(
        source.value.mode, sku, source.value.manifest_sha256, tuple(VerifiedMemberHash(*entry) for entry in source.value.member_hashes),
        _rate_binding_bands(table, execution_mode=Slot.of(execution_band_mode(capture_mode, task_queue_level))),
        _gather_cold_surface(table), _dispatch_envelope_spec(
            table, datapath, required_costs=required_dispatch_costs,
            capture_mode=capture_mode, task_queue_level=task_queue_level,
        ),
        _strided_cold_surface(table),
        mte2_aic_cold_scaling_bps=_aic_read_curve(table, warm=False),
        mte2_aic_warm_scaling_bps=_aic_read_curve(table, warm=True),
    )


def bind_primitive_table(
    sku: str, *, mode: PrimitiveMode, primitives_overlay_dir: Slot[Path] = EMPTY_SLOT,
    bundle: Slot[VerifiedCalibrationBundle] = EMPTY_SLOT, datapath: Slot[DatapathCapabilitySpec] = EMPTY_SLOT,
    required_dispatch_costs: tuple[DispatchCost, ...] = (),
    calibration_core_counts: Slot[tuple[int, int]] = EMPTY_SLOT,
    capture_mode: CaptureMode = "eager", task_queue_level: TaskQueueLevel = 2,
) -> PrimitiveTableBinding:
    """Bind an exact staged SKU or an explicitly compatible bundled table."""
    if mode == "disabled":
        require_dispatch_costs(EMPTY_SLOT, required_dispatch_costs)
        return PrimitiveTableBinding("disabled", sku, "", (), ())
    if mode == "bundled":
        directory = default_primitives_dir()
    elif mode == "sealed_overlay" and primitives_overlay_dir.present:
        directory = primitives_overlay_dir.value.resolve()
    else:
        raise ModelingError(f"primitive_binding_mode_or_directory_invalid:{mode}")
    manifest_blob = _primitive_document(directory / "manifest.json", "manifest", bundle)
    manifest = _parse_manifest(_decode_json(manifest_blob, "manifest"))
    entries = _manifest_entries(manifest)
    if mode == "bundled":
        matches = _bundled_sku_entries(entries, sku)
        if not matches:
            require_dispatch_costs(EMPTY_SLOT, required_dispatch_costs)
            return PrimitiveTableBinding("disabled", sku, "", (), ())
        selected = _unique_entry(matches, f"primitive_table_sku_unknown_or_ambiguous:{sku}")
        selected_sku = selected.get("sku", sku)
        if not isinstance(selected_sku, str):
            raise ModelingError("primitive_manifest_entry_invalid")
        entries = {selected_sku: selected}
    table, hashes = _verify_primitive_members(directory, entries, sku, mode, bundle)
    if datapath.present:
        _check_datapath(
            table, datapath.value, check_geometry=table.sku == sku or table.provenance.calibrated,
            calibration_core_counts=calibration_core_counts, sku=sku if mode == "bundled" else "",
        )
    digest = bundle.value.manifest_sha256 if bundle.present else sha256(manifest_blob).hexdigest()
    envelope = (
        _dispatch_envelope_spec(
            table, datapath.value, required_costs=required_dispatch_costs,
            capture_mode=capture_mode, task_queue_level=task_queue_level,
        )
        if datapath.present else EMPTY_SLOT
    )
    if not datapath.present:
        require_dispatch_costs(EMPTY_SLOT, required_dispatch_costs)
    return PrimitiveTableBinding(
        mode, sku, digest, tuple(VerifiedMemberHash(*entry) for entry in (bundle.value.member_hashes if bundle.present else hashes)),
        _rate_binding_bands(table, execution_mode=Slot.of(execution_band_mode(capture_mode, task_queue_level))),
        _gather_cold_surface(table), envelope, _strided_cold_surface(table),
        mte2_aic_cold_scaling_bps=_aic_read_curve(table, warm=False),
        mte2_aic_warm_scaling_bps=_aic_read_curve(table, warm=True),
    )


def _verify_primitive_members(
    directory: Path, entries: Mapping[str, JsonObject], sku: str, mode: PrimitiveMode,
    bundle: Slot[VerifiedCalibrationBundle],
) -> tuple[PrimitiveTable, tuple[tuple[str, str], ...]]:
    selected = None
    hashes: dict[str, str] = {}
    for key, entry in entries.items():
        name = _entry_filename(entry)
        if name in hashes:
            raise ModelingError(f"primitive_manifest_member_duplicate:{name}")
        blob = _primitive_document(_contained_path(directory, name), "table", bundle)
        hashes[name] = _verify_primitive_blob(name, blob, entry)
        table = _parse_verified_table(blob, encode_json(entry))
        if table.sku != entry.get("sku", key):
            raise ModelingError(f"primitive_table_sku_mismatch:{table.sku}:{key}")
        if table.sku == sku or mode == "bundled":
            if selected is not None:
                raise ModelingError(f"primitive_table_sku_unknown_or_ambiguous:{sku}")
            selected = table
    if selected is None:
        raise ModelingError(f"primitive_table_sku_mismatch:{sku}")
    return selected, tuple(sorted(hashes.items()))


_L2_CONTIGUOUS = "P05_l2_residency_reuse.l2_contiguous_bytes_per_s.p50"
_CLOCK_SENSITIVE_RATES = frozenset({
    "vector", "mte1", "mte1_l0a", "mte1_l0b", "mte1_l0b_transpose", "mte2_aic", "mte2_aiv",
    "mte3", "fixpipe", "fixpipe_in", "fixpipe_out", "l2", "simt", "reg_alu_lanes",
    "reg_special_lanes", "reg_reduce_lanes",
})
_SIM_RATE_METRICS: tuple[tuple[str, str, str, Literal["aic_count", "aiv_count", "die"]], ...] = (
    ("mte1", "P02_load_data", "l1_to_l0a_bytes_per_s_per_aic", "aic_count"),
    ("mte1_l0a", "P02_load_data", "l1_to_l0a_bytes_per_s_per_aic", "aic_count"),
    ("mte1_l0b", "P02_load_data", "l1_to_l0b_bytes_per_s_per_aic", "aic_count"),
    ("mte1_l0b_transpose", "P02_load_data", "l1_to_l0b_transpose_bytes_per_s_per_aic", "aic_count"),
    ("mte2_aic", "P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", "aic_count"),
    ("mte2_aiv", "P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", "aiv_count"),
    ("fixpipe", "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", "aic_count"),
    ("fixpipe_in", "P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic", "aic_count"),
    ("fixpipe_out", "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", "aic_count"),
    ("mte3", "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", "aiv_count"),
    ("hbm_atomic_rmw", "P04_mte3_store", "atomic_rmw_bytes_per_s", "die"),
    ("l2", "P05_l2_residency_reuse", "l2_die_bytes_per_s", "die"),
    ("vector", "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", "aiv_count"),
    ("simt", "P11_simt", "simt_ops_per_s_per_aiv", "aiv_count"),
    ("reg_alu_lanes", "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", "aiv_count"),
    ("reg_special_lanes", "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", "aiv_count"),
    ("reg_reduce_lanes", "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", "aiv_count"),
)
_MMAD_MODE_DTYPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bf16", ("bf16", "bfloat16")),
    ("fp16", ("fp16", "float16")),
    ("fp32", ("fp32", "float32")),
    ("hf32", ("hf32",)),
    ("int8", ("int8",)),
    ("int4", ("int4",)),
    ("hifloat8", ("hifloat8", "hif8")),
    ("fp8_e4m3", ("fp8_e4m3", "fp8")),
    ("fp8_e5m2", ("fp8_e5m2",)),
    ("mxfp8", ("mxfp8",)),
    ("mxfp4", ("mxfp4", "mxfp4_e2m1", "fp4_e2m1")),
)


class CalibratedRateOverlay(PhysicalRateOverlay):
    """Build the sealed per-die rate overlay from calibration rate pairs."""

    __slots__ = ()

    def __init__(
        self, sku: str, cann_version: str, envelope_sha256: str,
        rates: tuple[tuple[str, float], ...] = (),
        compute_peaks: tuple[tuple[str, float], ...] = (),
        hbm_read_bytes_per_s: Slot[float] = EMPTY_SLOT,
        hbm_write_bytes_per_s: Slot[float] = EMPTY_SLOT,
        hbm_rw11_bytes_per_s: Slot[float] = EMPTY_SLOT,
        hbm_rw21_bytes_per_s: Slot[float] = EMPTY_SLOT,
        hbm_rw_alpha: Slot[float] = EMPTY_SLOT,
        l2_die_bytes_per_s: Slot[float] = EMPTY_SLOT,
        l2_contiguous_bytes_per_s: Slot[float] = EMPTY_SLOT,
        coverage_gaps: tuple[str, ...] = (),
        *,
        rate_entries: tuple[CalibratedRateEntry, ...] = (),
        compute_peak_entries: tuple[CalibratedRateEntry, ...] = (),
    ) -> None:
        super().__init__(
            sku=sku, cann_version=cann_version, envelope_sha256=envelope_sha256,
            rate_entries=rate_entries or tuple(CalibratedRateEntry(name, rate) for name, rate in rates),
            compute_peak_entries=compute_peak_entries or tuple(CalibratedRateEntry(name, rate) for name, rate in compute_peaks),
            hbm_read_bytes_per_s=hbm_read_bytes_per_s, hbm_write_bytes_per_s=hbm_write_bytes_per_s,
            hbm_rw11_bytes_per_s=hbm_rw11_bytes_per_s, hbm_rw21_bytes_per_s=hbm_rw21_bytes_per_s,
            hbm_rw_alpha=hbm_rw_alpha, l2_die_bytes_per_s=l2_die_bytes_per_s,
            l2_contiguous_bytes_per_s=l2_contiguous_bytes_per_s, coverage_gaps=coverage_gaps,
        )


def _table_band(
    table: PrimitiveTable, primitive_id: str, metric: str, mode: Slot[str],
) -> Slot[UncertaintyBand]:
    cell = table.primitives.get(primitive_id)
    if cell is None or not cell.supported:
        return EMPTY_SLOT
    if mode.present and (mode.value not in cell.modes or cell.mode_status(mode) == "unsupported"):
        return EMPTY_SLOT
    try:
        return Slot.of(cell.band(metric, mode=mode))
    except ModelingError as exc:
        if not exc.reason.startswith("primitive_metric_unknown:"):
            raise
        return EMPTY_SLOT


def _table_band_p50(table: PrimitiveTable, primitive_id: str, metric: str, *, mode: Slot[str] = EMPTY_SLOT) -> Slot[float]:
    band = _table_band(table, primitive_id, metric, mode)
    if not band.present or not band.value.p50.present or band.value.p50.value <= 0.0:
        return EMPTY_SLOT
    return band.value.p50


def _cap_cube_peak(datapath: DatapathCapabilitySpec, dtype: str, peak: float) -> float:
    arch_peak = datapath.cube_peak(dtype)
    return min(peak, arch_peak) if arch_peak > 0.0 else peak


def is_sku_compatible_with_table(
    table: PrimitiveTable, sku: str, *, primitives_dir: Slot[Path] = EMPTY_SLOT,
) -> bool:
    """True when ``sku`` is explicitly compatible with ``table`` per shipped manifest."""
    table_sku = table.sku
    target_sku = str(sku or "")
    if not table_sku or not target_sku:
        return False
    if table_sku == target_sku:
        return True
    entries = _manifest_entries(load_manifest(primitives_dir))
    entry = entries.get(table_sku) or next(
        (v for v in entries.values() if v.get("sku") == table_sku), None,
    )
    if entry is None:
        return False
    allowed = (table_sku, *wire_array(entry.get("compatible_skus", []), "primitive_manifest_aliases_invalid"))
    if target_sku in allowed:
        return True
    if not primitives_dir.present and _BUNDLED_CALIBRATION_ALIASES.get(target_sku) == table_sku:
        return True
    transfer_sku = ANALYTICAL_TRANSFER_SOURCES.get(target_sku)
    return target_sku in wire_array(entry.get("analytical_transfer_skus", []), "primitive_manifest_analytical_aliases_invalid") or transfer_sku in allowed


def validate_table_sku_compatibility(
    table: PrimitiveTable, sku: str, *, primitives_dir: Slot[Path] = EMPTY_SLOT,
) -> None:
    """Fail closed when ``table`` is not manifest-compatible with ``sku``."""
    if not is_sku_compatible_with_table(table, sku, primitives_dir=primitives_dir):
        raise ModelingError(f"primitive_table_sku_mismatch:{table.sku}:{sku}")


def resolve_sim_rate_overlay(
    table_or_binding: PrimitiveTable | PrimitiveTableBinding, datapath: DatapathCapabilitySpec,
    *, clock_ratio: float = 1.0, sku: str = "", hbm_rate_ratio: float = 1.0, l2_rate_ratio: float = 1.0,
) -> CalibratedRateOverlay:
    """Bind per-die service rates at the observed clock from unscaled primitive bands."""
    if not math.isfinite(clock_ratio) or clock_ratio <= 0.0:
        raise ModelingError("primitive_clock_ratio_invalid")
    if not math.isfinite(hbm_rate_ratio) or hbm_rate_ratio <= 0.0:
        raise ModelingError("primitive_hbm_rate_ratio_invalid")
    if not math.isfinite(l2_rate_ratio) or l2_rate_ratio <= 0.0:
        raise ModelingError("primitive_l2_rate_ratio_invalid")
    if isinstance(table_or_binding, PrimitiveTable):
        table = table_or_binding
        if sku:
            validate_table_sku_compatibility(table, sku)
        if datapath.arch_id != GENERIC_ARCH_ID and table.arch_preset != str(datapath.arch_id):
            raise ModelingError("primitive_table_arch_mismatch")
        if sku and table.sku != sku:
            _check_datapath(table, datapath, check_geometry=table.provenance.calibrated, sku=sku)
        bound_sku = table.sku
        cann_version = table.cann_version
        digest = table.canonical_envelope_sha256()
        bands = {entry.band.value: entry.value for entry in _rate_binding_bands(table)}
    else:
        binding = table_or_binding
        if binding.mode == "disabled":
            raise ModelingError("primitive_rate_binding_disabled")
        if sku and sku != binding.sku_id:
            raise ModelingError(f"primitive_table_sku_mismatch:{binding.sku_id}:{sku}")
        bound_sku = binding.sku_id
        cann_version = ""
        digest = binding.manifest_sha256
        bands = dict(binding.bands)

    def rate(primitive: str, metric: str, mode: str = "") -> Slot[float]:
        prefix = f"{primitive}.{mode}" if mode else primitive
        value = bands.get(f"{prefix}.{metric}.p50")
        return Slot.of(value) if value is not None and value > 0.0 else EMPTY_SLOT

    rates_map: dict[str, float] = {}
    peaks_map: dict[str, float] = {}
    gaps: list[str] = []
    def hbm_bw(metric: str, limit: Slot[float]) -> Slot[float]:
        value = rate("P01_datacopy", metric)
        if not value.present:
            return EMPTY_SLOT
        scaled = value.value * hbm_rate_ratio
        return Slot.of(min(scaled, limit.value) if limit.present else scaled)

    hbm_r = hbm_bw("hbm_read_bytes_per_s", datapath.hbm_read_bytes_per_s)
    hbm_w = hbm_bw("hbm_write_bytes_per_s", datapath.hbm_write_bytes_per_s)
    hbm_rw11 = hbm_bw("hbm_rw11_bytes_per_s", datapath.hbm_read_bytes_per_s)
    hbm_rw21 = hbm_bw("hbm_rw21_bytes_per_s", datapath.hbm_read_bytes_per_s)
    l2_contiguous = bands.get(_L2_CONTIGUOUS)
    hbm_alpha_val = bands.get("P01_datacopy.hbm_rw_alpha.p50")
    if not hbm_r.present:
        gaps.append("P01_datacopy:hbm_read_bytes_per_s")
    if not hbm_w.present:
        gaps.append("P01_datacopy:hbm_write_bytes_per_s")
    if hbm_r.present or hbm_w.present:
        rates_map["hbm"] = min(v.value for v in (hbm_r, hbm_w) if v.present)
    for role, pid, metric, owner_attr in _SIM_RATE_METRICS:
        if role.startswith("reg_") and not datapath.simt_ub_carveout_bytes:
            continue
        per_unit = rate(pid, metric)
        if not per_unit.present:
            gaps.append(f"{pid}:{metric}")
            continue
        scale = {"aic_count": datapath.aic_count, "aiv_count": datapath.aiv_count, "die": 1}[owner_attr]
        if scale > 0:
            rates_map[role] = per_unit.value * scale * (clock_ratio if role in _CLOCK_SENSITIVE_RATES else 1.0)
    if "hbm_atomic_rmw" in rates_map:
        rates_map["hbm_atomic_rmw"] *= hbm_rate_ratio
    if "l2" in rates_map:
        rates_map["l2"] *= l2_rate_ratio
    aic = int(datapath.aic_count)
    if aic > 0:
        for mode, dtypes in _MMAD_MODE_DTYPES:
            per_aic = rate("P06_mmad", "cube_only_rate", mode)
            if not per_aic.present:
                gaps.append(f"P06_mmad:{mode}")
                continue
            peak = _cap_cube_peak(datapath, mode, per_aic.value * aic) * clock_ratio
            for dt in dtypes:
                peaks_map[dt] = peak
    return CalibratedRateOverlay(
        sku=bound_sku,
        cann_version=cann_version,
        envelope_sha256=digest,
        rates=tuple(sorted(rates_map.items())),
        compute_peaks=tuple(sorted(peaks_map.items())),
        hbm_read_bytes_per_s=hbm_r,
        hbm_write_bytes_per_s=hbm_w,
        hbm_rw11_bytes_per_s=hbm_rw11,
        hbm_rw21_bytes_per_s=hbm_rw21,
        hbm_rw_alpha=Slot.of(hbm_alpha_val) if hbm_alpha_val is not None else EMPTY_SLOT,
        l2_die_bytes_per_s=Slot.of(rates_map["l2"]) if "l2" in rates_map else EMPTY_SLOT,
        l2_contiguous_bytes_per_s=Slot.of(l2_contiguous * clock_ratio * l2_rate_ratio) if l2_contiguous is not None else EMPTY_SLOT,
        coverage_gaps=tuple(sorted(dict.fromkeys(gaps, False))),
    )


@dataclass(frozen=True, slots=True)
class CalibratedDispatchEnvelope(DispatchEnvelopeSpec):
    """Calibrated hardware kernel-launch and cross-core block-dispatch envelope."""

    sku: str
    envelope_sha256: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = DispatchEnvelopeSpec.canonical_fields(self, encode)
        fields["sku"] = encode(self.sku)
        fields["envelope_sha256"] = encode(self.envelope_sha256)
        return fields

    def mix_aic_floor_ms(
        self, cube_floor_ms: float, *, aiv_barrier_rounds: int = MIX_AIC_AIV_BARRIER_ROUNDS,
        aic_barrier_rounds: int = MIX_AIC_AIC_BARRIER_ROUNDS,
        paired_sync_rounds: int = MIX_AIC_PAIRED_SYNC_ROUNDS,
    ) -> float:
        """Inclusive coupled MIX_AIC kernel completion floor (AIC + AIV + FFTS+ sync)."""
        return DispatchEnvelopeSpec.mix_aic_floor_ms(
            self,
            cube_floor_ms,
            aiv_barrier_rounds=aiv_barrier_rounds,
            aic_barrier_rounds=aic_barrier_rounds,
            paired_sync_rounds=paired_sync_rounds,
        )


def resolve_dispatch_envelope(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec, *, required_costs: tuple[DispatchCost, ...] = (),
    capture_mode: CaptureMode = "eager", task_queue_level: TaskQueueLevel = 2,
) -> Slot[CalibratedDispatchEnvelope]:
    """Bind dispatch evidence and validate the additional costs an execution consumes."""
    result = _dispatch_envelope_spec(
        table, datapath, required_costs=required_costs, capture_mode=capture_mode, task_queue_level=task_queue_level,
    )
    if not result.present:
        return EMPTY_SLOT
    envelope = result.value
    return Slot.of(CalibratedDispatchEnvelope(
        aiv_count=envelope.aiv_count,
        aic_count=envelope.aic_count,
        mode4_supported=envelope.mode4_supported,
        issue_interval_ms=envelope.issue_interval_ms,
        aiv_barrier_ms=envelope.aiv_barrier_ms,
        aic_barrier_ms=envelope.aic_barrier_ms,
        paired_sync_ms=envelope.paired_sync_ms,
        stream_event_ms=envelope.stream_event_ms,
        clock_period_ms=envelope.clock_period_ms,
        aiv_min_block_floor_ms=envelope.aiv_min_block_floor_ms,
        aiv_full_die_floor_ms=envelope.aiv_full_die_floor_ms,
        host_submit_ms=envelope.host_submit_ms,
        host_submit_burst_ms=envelope.host_submit_burst_ms,
        npugraph_issue_ms=envelope.npugraph_issue_ms,
        issue_interval_includes_min_kernel=envelope.issue_interval_includes_min_kernel,
        min_kernel_floor_ms=envelope.min_kernel_floor_ms,
        aic_first_issue_ms=envelope.aic_first_issue_ms,
        aiv_first_issue_ms=envelope.aiv_first_issue_ms,
        stars_queue_depth=envelope.stars_queue_depth,
        graph_task_update_ms=envelope.graph_task_update_ms,
        graph_task_issue_ms=envelope.graph_task_issue_ms,
        aicpu_launch_floor_ms=envelope.aicpu_launch_floor_ms,
        task_queue_level=envelope.task_queue_level,
        provenance=envelope.provenance,
        sku=table.sku, envelope_sha256=table.canonical_envelope_sha256(),
    ))


def _raise_missing_dispatch_costs(missing: tuple[DispatchCost, ...]) -> None:
    if missing:
        metrics = ",".join(":".join(_DISPATCH_METRICS[cost]) for cost in missing)
        raise ModelingError(f"dispatch_envelope_metrics_required:{metrics}")


def require_dispatch_costs(envelope: Slot[DispatchEnvelopeSpec], costs: tuple[DispatchCost, ...]) -> None:
    """Reject unavailable costs when reading a frozen envelope for an active execution."""
    if not envelope.present:
        _raise_missing_dispatch_costs(tuple(dict.fromkeys(costs, False)))
        return
    value = envelope.value
    available: dict[DispatchCost, float] = {
        "issue_interval_ms": value.issue_interval_ms,
        "aiv_barrier_ms": value.aiv_barrier_ms,
        "aic_barrier_ms": value.aic_barrier_ms,
        "paired_sync_ms": value.paired_sync_ms,
        "stream_event_ms": value.stream_event_ms,
        "host_submit_ms": value.host_submit_ms,
        "host_submit_burst_ms": value.host_submit_burst_ms,
        "npugraph_issue_ms": value.npugraph_issue_ms,
        "min_kernel_floor_ms": value.min_kernel_floor_ms,
        "aic_first_issue_ms": value.aic_first_issue_ms,
        "aiv_first_issue_ms": value.aiv_first_issue_ms,
        "graph_task_update_ms": value.graph_task_update_ms,
        "aicpu_launch_floor_ms": value.aicpu_launch_floor_ms,
    }
    _raise_missing_dispatch_costs(tuple(dict.fromkeys(
        (cost for cost in costs if not math.isfinite(available[cost]) or available[cost] <= 0.0),
        False,
    )))


def _dispatch_envelope_spec(
    table: PrimitiveTable, datapath: DatapathCapabilitySpec, *, required_costs: tuple[DispatchCost, ...] = (),
    capture_mode: CaptureMode, task_queue_level: TaskQueueLevel,
) -> Slot[DispatchEnvelopeSpec]:
    if not table.provenance.calibrated:
        require_dispatch_costs(EMPTY_SLOT, required_costs)
        return EMPTY_SLOT
    stars = table.cell(_P15)
    execution_mode = execution_band_mode(capture_mode, task_queue_level)
    issue_cost: DispatchCost = "issue_interval_ms"
    issue_metric = _DISPATCH_METRICS[issue_cost][1]
    scoped = issue_metric in stars.execution_metrics
    measured = {
        cost: _table_band_p50(table, *metric)
        for cost, metric in _DISPATCH_METRICS.items()
        if cost != issue_cost
    }
    measured[issue_cost] = _table_band_p50(
        table, _P15, issue_metric, mode=Slot.of(execution_mode) if scoped else EMPTY_SLOT,
    )
    if scoped and not measured[issue_cost].present:
        raise ModelingError(f"dispatch_envelope_execution_band_required:{table.sku}:{execution_mode}:{issue_metric}")
    if scoped and task_queue_level == 0:
        measured["host_submit_ms"] = measured[issue_cost]
        measured["host_submit_burst_ms"] = EMPTY_SLOT
    pacing_cost: tuple[DispatchCost, ...] = ()
    if not scoped and task_queue_level != 2:
        dispatch_cost: DispatchCost = "host_submit_burst_ms" if task_queue_level == 1 else "host_submit_ms"
        pacing_cost = (dispatch_cost,)
    _raise_missing_dispatch_costs(tuple(
        cost for cost in dict.fromkeys((*_BASE_DISPATCH_COSTS, *required_costs, *pacing_cost), False)
        if not measured[cost].present
    ))
    # The frozen numeric fields encode unavailable optional costs as zero.
    # A plan declares its required costs before those fields can price an execution.
    costs_ms = {cost: value.value / NS_PER_MS for cost, value in measured.items() if value.present}
    flag_ns = _table_band_p50(table, "P12_intracore_flag", "flag_ns")
    if flag_ns.present and flag_ns.value > 0.0:
        clock_period_ms = (flag_ns.value / P12_FLAG_CYCLES) / NS_PER_MS
    else:
        clock_hz = datapath.clock_hz.value if datapath.clock_hz.present else None
        if clock_hz is None or not math.isfinite(clock_hz) or clock_hz <= 0.0:
            raise ModelingError("dispatch_envelope_clock_hz_missing")
        clock_period_ms = MS_PER_SECOND / clock_hz
    p13_params = table.cell(_P13).parameters
    queue_depth = _DEFAULT_STARS_QUEUE_DEPTH
    if "queue_depth" in stars.parameters:
        queue_depth = _nonnegative_int(stars.parameters["queue_depth"], "queue_depth", 1)
    issue_ms = max(costs_ms[cost] for cost in (issue_cost, *pacing_cost))
    first_issue_ms = costs_ms.get("aiv_first_issue_ms")
    aiv_full_ms = max(first_issue_ms, issue_ms) + issue_ms if first_issue_ms is not None else issue_ms
    graph_issue_ns = (
        _frozen_number(stars.parameters["aclgraph_replay_issue_ns"], "aclgraph_replay_issue_ns")
        if "aclgraph_replay_issue_ns" in stars.parameters else 0.0
    )
    return Slot.of(DispatchEnvelopeSpec(
        aiv_count=max(1, int(datapath.aiv_count)),
        aic_count=max(1, int(datapath.aic_count)),
        mode4_supported=bool(p13_params.get("mode4_supported", False)),
        stream_event_ms=costs_ms.pop("stream_event_ms", 0.0),
        aic_barrier_ms=costs_ms.pop("aic_barrier_ms", 0.0),
        clock_period_ms=clock_period_ms,
        aiv_min_block_floor_ms=issue_ms,
        aiv_full_die_floor_ms=aiv_full_ms,
        issue_interval_includes_min_kernel=bool(stars.parameters.get("issue_interval_includes_min_kernel", False)),
        stars_queue_depth=queue_depth,
        provenance=table.provenance.capture_uri,
        issue_interval_ms=issue_ms,
        aiv_barrier_ms=costs_ms["aiv_barrier_ms"],
        paired_sync_ms=costs_ms["paired_sync_ms"],
        host_submit_ms=costs_ms.get("host_submit_ms", 0.0),
        host_submit_burst_ms=costs_ms.get("host_submit_burst_ms", 0.0),
        npugraph_issue_ms=costs_ms.get("npugraph_issue_ms", 0.0),
        min_kernel_floor_ms=costs_ms.get("min_kernel_floor_ms", 0.0),
        aic_first_issue_ms=costs_ms.get("aic_first_issue_ms", 0.0),
        aiv_first_issue_ms=costs_ms.get("aiv_first_issue_ms", 0.0),
        graph_task_update_ms=costs_ms.get("graph_task_update_ms", 0.0),
        graph_task_issue_ms=graph_issue_ns / NS_PER_MS,
        aicpu_launch_floor_ms=costs_ms.get("aicpu_launch_floor_ms", 0.0),
        task_queue_level=task_queue_level,
    ))


def _frozen_number(value: FrozenJsonValue, name: str) -> float:
    if not isinstance(value, (int, float, str)):
        raise ModelingError(f"primitive_number_invalid:{name}")
    return float(value)


def _aic_read_curve(table: PrimitiveTable, *, warm: bool) -> tuple[tuple[int, float], ...]:
    cell = table.cell("P01_datacopy")
    key = "mte2_aic_warm_scaling_bps" if warm else "mte2_aic_cold_scaling_bps"
    if not cell.supported or key not in cell.parameters:
        return ()
    curve = cell.parameters[key]
    if not isinstance(curve, FrozenJsonMapping):
        raise ModelingError(f"primitive_aic_curve_invalid:{key}")
    points: list[tuple[int, float]] = []
    max_cores = table.provenance.silicon_fingerprint.aic_count
    for label, value in curve.items():
        if (not label.isascii() or not label.isdecimal() or label.startswith("0")
                or len(label) > len(str(max_cores)) or int(label) > max_cores
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0.0):
            raise ModelingError(f"primitive_aic_curve_point_invalid:{key}:{label}")
        points.append((int(label), float(value)))
    return tuple(sorted(points))


def _strided_cold_surface(table: PrimitiveTable) -> tuple[StridedColdSurfacePoint, ...]:
    params = table.cell("P01_datacopy").parameters
    points: list[StridedColdSurfacePoint] = []
    for key in ("strided_cold_surface", "strided_cold_bypass_surface"):
        rows = params.get(key, ())
        if not isinstance(rows, tuple):
            raise ModelingError(f"primitive_strided_surface_invalid:{key}")
        for point in rows:
            if not isinstance(point, FrozenJsonMapping):
                raise ModelingError(f"primitive_strided_surface_point_invalid:{key}")
            points.append(StridedColdSurfacePoint(
                _nonnegative_int(point["row_bytes"], "row_bytes"),
                _nonnegative_int(point["stride_bytes"], "stride_bytes"),
                _frozen_number(point["bps_p50"], "bps_p50"),
                bool(point.get("l2_cached", True)),
            ))
    return tuple(points)


def resolve_gather_cold_bw(
    table: Slot[PrimitiveTable],
    row_bytes: int | float,
    *,
    scatter: bool = True,
) -> LookupResult[float]:
    """Interpolate sealed P01 cold gather rates in bytes per second."""
    if isinstance(row_bytes, bool) or not isinstance(row_bytes, (int, float)):
        raise ModelingError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
    target = float(row_bytes)
    if not math.isfinite(target) or target <= 0.0:
        raise ModelingError(f"gather_cold_bw_row_bytes_invalid:{row_bytes!r}")
    if not table.present:
        return LookupResult.miss()
    value = table.value
    binding = PrimitiveTableBinding("bundled", value.sku, "", (), (), _gather_cold_surface(value))
    return binding.gather_cold_bw(target, scatter=scatter)


def _gather_cold_surface(table: PrimitiveTable) -> tuple[GatherColdSurfacePoint, ...]:
    cell = table.cell("P01_datacopy")
    surface = cell.parameters.get("gather_v2_cold_surface")
    if not isinstance(surface, FrozenJsonMapping):
        return ()
    points_by_row: dict[float, dict[str, float]] = {}
    for label, entry in surface.items():
        if not isinstance(entry, FrozenJsonMapping):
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
            if isinstance(bps, (int, float)) and not isinstance(bps, bool) and math.isfinite(bps) and bps > 0.0:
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
