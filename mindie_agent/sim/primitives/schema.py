# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable L0 primitive calibration tables.

[Role] Validate measurement bands, capture provenance and sealed JSON envelopes.
[Invariants] Simulation medians and certified bounds retain their distinct meanings.
[Timeouts & Locks] No I/O or locking.
[Side-Effect Policy] Freeze independent copies of caller-supplied records.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Literal, get_args

from mindie_agent.sim.ir import FabricTier
from mindie_agent.sim.schema.common import ModelingError

PRIMITIVE_SCHEMA_VERSION = "mindie-l0-primitives/1"
CellStatus = Literal["calibrated", "unmeasured", "unsupported"]
BoundKind = Literal["rate_upper", "latency_lower"]
MAX_CALIBRATED_CV_PCT = 5.0
PRIMITIVE_IDS = (
    "P01_datacopy", "P02_load_data", "P03_fixpipe", "P04_mte3_store",
    "P05_l2_residency_reuse", "P06_mmad", "P07_vec_alu", "P08_vec_sfu",
    "P09_vec_reduce_cast", "P10_sort_topk", "P11_simt", "P12_intracore_flag",
    "P13_crosscore_sync", "P14_mutex_block_mmad", "P15_rts_stars",
    "P16_multistream_core_control", "P17_aicpu_metadata_launch",
    "P18_hccl_collective_band", "P19_direct_peer_window", "P20_host_dma_sync",
)
_STATUSES = frozenset({"calibrated", "unmeasured", "unsupported"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CAPTURE = re.compile(r"capture://[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*/[0-9a-f]{64}")
_PRIVATE = re.compile(r"/(?:Users|home|root)/|@|(?<!\d)\d{1,3}(?:[._-]\d{1,3}){3}(?!\d)")
_LOWER_BOUND_METRICS = frozenset({"hbm_rw_alpha", "kappa_trans", "transpose_factor"})


def _mapping(raw: Any, reason: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or any(type(key) is not str for key in raw):
        raise ModelingError(reason)
    return raw


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return tuple(map(_freeze, value)) if isinstance(value, (tuple, list)) else value


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return list(map(_json_value, value))
    if isinstance(value, UncertaintyBand):
        return value.to_dict()
    return value


def _record(record: Any) -> dict[str, Any]:
    return {item.name: getattr(record, item.name) for item in fields(record)}


def _require_capture(uri: str, reason: str) -> None:
    if not isinstance(uri, str) or not _CAPTURE.fullmatch(uri) or "pending" in uri:
        raise ModelingError(reason)


@dataclass(frozen=True, slots=True)
class UncertaintyBand:
    certified_upper_capacity: float
    p05: float | None = None
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    trimmed_mean: float | None = None
    cv_pct: float | None = None
    n_samples: int = 0
    bound_kind: BoundKind = "rate_upper"

    def __post_init__(self) -> None:
        if self.bound_kind not in ("rate_upper", "latency_lower"):
            raise ModelingError("uncertainty_band_bound_kind_invalid")
        if type(self.n_samples) is not int or self.n_samples < 0:
            raise ModelingError("uncertainty_band_n_samples_invalid")
        for name in ("certified_upper_capacity", "p05", "p50", "p95", "p99", "trimmed_mean", "cv_pct"):
            value = getattr(self, name)
            if value is None and name != "certified_upper_capacity":
                continue
            try:
                valid = type(value) in (int, float) and value >= 0 and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ModelingError(f"uncertainty_band_number_invalid:{name}")
        quantiles = [value for value in (self.p05, self.p50, self.p95, self.p99) if value is not None]
        if quantiles != sorted(quantiles):
            raise ModelingError("uncertainty_band_quantile_order_invalid")
        has_any_sample_stat = any(v is not None for v in (self.p05, self.p50, self.p95, self.p99, self.cv_pct)) or self.n_samples > 0
        if has_any_sample_stat:
            if self.n_samples < 1:
                raise ModelingError("uncertainty_band_samples_required")
            if any(v is None for v in (self.p05, self.p50, self.p95, self.p99, self.cv_pct)):
                raise ModelingError("uncertainty_band_quantiles_required")
            if self.bound_kind == "rate_upper":
                if self.p05 <= 0 or self.p50 <= 0:
                    raise ModelingError("uncertainty_band_rate_nonpositive")
                if self.certified_upper_capacity < self.p50:
                    raise ModelingError("uncertainty_band_upper_below_p50")
                if self.certified_upper_capacity < self.p99:
                    raise ModelingError("uncertainty_band_upper_below_p99")
            else:
                if self.certified_upper_capacity > self.p50:
                    raise ModelingError("uncertainty_band_lower_above_p50")
                if self.certified_upper_capacity > self.p05:
                    raise ModelingError("uncertainty_band_lower_above_p05")

    @property
    def sim_rate_p50(self) -> float:
        if self.p50 is None:
            raise ModelingError("primitive_unmeasured_requires_declaration")
        return self.p50

    def resolved_sim_rate(self, *, allow_uncalibrated_declaration: bool = False) -> float:
        if self.p50 is not None:
            return self.p50
        if not allow_uncalibrated_declaration:
            raise ModelingError("primitive_unmeasured_requires_declaration")
        return self.certified_upper_capacity

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, bound_kind: BoundKind = "rate_upper") -> UncertaintyBand:
        raw = _mapping(raw, "uncertainty_band_mapping_required")
        if "certified_upper_capacity" not in raw:
            raise ModelingError("uncertainty_band_capacity_required")
        values = {item.name: raw[item.name] for item in fields(cls) if item.name in raw}
        values.setdefault("bound_kind", bound_kind)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {name: value for name, value in _record(self).items() if value is not None}


@dataclass(frozen=True, slots=True)
class SiliconFingerprint:
    aic_count: int
    aiv_count: int
    hbm_gib: int
    l2_bytes: int
    ub_bytes: int
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    calibration_clock_mhz: int | None = None

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if type(value) is not int or value <= 0:
                raise ModelingError(f"primitive_silicon_fingerprint_invalid:{name}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SiliconFingerprint:
        raw = _mapping(raw, "primitive_silicon_fingerprint_mapping_required")
        clock = raw.get("calibration_clock_mhz")
        if "calibration_clock_mhz" in raw and (type(clock) is not int or clock <= 0):
            raise ModelingError("primitive_silicon_fingerprint_invalid:calibration_clock_mhz")
        return cls(**{item.name: raw.get(item.name) for item in fields(cls)})

    def to_dict(self) -> dict[str, int]:
        return {name: value for name, value in _record(self).items()
                if name != "calibration_clock_mhz" or value is not None}


@dataclass(frozen=True, slots=True)
class PrimitiveProvenance:
    campaign_id: str
    endpoint_alias: str
    capture_uri: str
    calibrated: bool
    collected_utc: str
    silicon_fingerprint: SiliconFingerprint

    def __post_init__(self) -> None:
        for name in ("campaign_id", "endpoint_alias", "capture_uri", "collected_utc"):
            if not isinstance(value := getattr(self, name), str):
                raise ModelingError(f"primitive_provenance_invalid:{name}")
            if name in {"endpoint_alias", "capture_uri"} and _PRIVATE.search(value):
                raise ModelingError("primitive_provenance_secret_leak")
        if type(self.calibrated) is not bool or not isinstance(self.silicon_fingerprint, SiliconFingerprint):
            raise ModelingError("primitive_provenance_invalid")
        if self.calibrated:
            _require_capture(self.capture_uri, "primitive_provenance_capture_invalid")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PrimitiveProvenance:
        raw = _mapping(raw, "primitive_provenance_mapping_required")
        values = {item.name: raw.get(item.name) for item in fields(cls)}
        values["silicon_fingerprint"] = SiliconFingerprint.from_mapping(values["silicon_fingerprint"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {**_record(self), "silicon_fingerprint": self.silicon_fingerprint.to_dict()}


def _is_band(value: Any) -> bool:
    return isinstance(value, UncertaintyBand) or (
        isinstance(value, Mapping) and not {"certified_upper_capacity", "p05", "p50", "p95", "p99", "cv_pct"}.isdisjoint(value)
    )


def _band(metric: str, value: Any) -> UncertaintyBand:
    is_rate = ("_per_s" in metric or "_per_ms" in metric or metric.endswith("_rate"))
    kind = "latency_lower" if (
        metric.endswith(("_ns", "_us", "_ms", "_cycles")) or metric in _LOWER_BOUND_METRICS
    ) and not is_rate else "rate_upper"
    band = value if isinstance(value, UncertaintyBand) else UncertaintyBand.from_mapping(value, bound_kind=kind)
    if is_rate and band.bound_kind != "rate_upper":
        raise ModelingError(f"primitive_metric_rate_upper_required:{metric}")
    return band


def _mode_value(key: str, value: Any) -> Any:
    if _is_band(value):
        return _band(key, value)
    if isinstance(value, Mapping):
        return {name: _mode_value(name, item) for name, item in value.items()}
    return value


def _check_calibrated(values: Mapping[str, Any], primitive_id: str) -> int:
    measured = 0
    for name, value in values.items():
        if isinstance(value, UncertaintyBand):
            has_meas = value.p50 is not None or value.cv_pct is not None or value.n_samples > 0
            if not has_meas:
                continue
            if value.p50 is None or value.cv_pct is None or value.cv_pct > MAX_CALIBRATED_CV_PCT:
                raise ModelingError(f"primitive_metric_calibration_invalid:{primitive_id}:{name}")
            measured += 1
        elif isinstance(value, Mapping):
            measured += _check_calibrated(value, primitive_id)
    return measured


@dataclass(frozen=True, slots=True)
class PrimitiveCell:
    primitive_id: str
    status: CellStatus
    units: Mapping[str, str]
    metrics: Mapping[str, UncertaintyBand]
    modes: Mapping[str, Mapping[str, Any]]
    parameters: Mapping[str, Any]
    evidence_id: str

    def __post_init__(self) -> None:
        if self.primitive_id not in PRIMITIVE_IDS:
            raise ModelingError(f"primitive_id_unknown:{self.primitive_id}")
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise ModelingError(f"primitive_status_invalid:{self.primitive_id}")
        if not isinstance(self.evidence_id, str):
            raise ModelingError(f"primitive_evidence_invalid:{self.primitive_id}")
        units = _mapping(self.units, "primitive_units_mapping_required")
        if any(not isinstance(unit, str) or not unit for unit in units.values()):
            raise ModelingError(f"primitive_units_invalid:{self.primitive_id}")
        metrics = {name: _band(name, value) for name, value in
                   _mapping(self.metrics, "primitive_metrics_mapping_required").items()}
        calibrated_bands = 0
        if self.status == "calibrated":
            _require_capture(self.evidence_id, f"primitive_evidence_invalid:{self.primitive_id}")
            calibrated_bands += _check_calibrated(metrics, self.primitive_id)
        modes = {}
        for name, value in _mapping(self.modes, "primitive_modes_mapping_required").items():
            if self.primitive_id == "P18_hccl_collective_band" and name not in get_args(FabricTier):
                raise ModelingError(f"primitive_fabric_tier_invalid:{name}")
            mode = _mode_value(name, _mapping(value, f"primitive_mode_mapping_required:{name}"))
            status = mode.get("status", self.status)
            if not isinstance(status, str) or status not in _STATUSES:
                raise ModelingError(f"primitive_mode_status_invalid:{self.primitive_id}:{name}")
            if status == "calibrated":
                _require_capture(mode.get("evidence_id", self.evidence_id),
                                 f"primitive_evidence_invalid:{self.primitive_id}:{name}")
                mode_measured = _check_calibrated(mode, self.primitive_id)
                if mode_measured < 1:
                    raise ModelingError(f"primitive_metric_calibration_invalid:{self.primitive_id}:{name}")
                calibrated_bands += mode_measured
            modes[name] = mode
        if self.status == "calibrated" and calibrated_bands < 1:
            raise ModelingError(f"primitive_metric_calibration_invalid:{self.primitive_id}:empty")
        parameters = _mapping(self.parameters, "primitive_parameters_mapping_required")
        for key, value in (("units", units), ("metrics", metrics), ("modes", modes), ("parameters", parameters)):
            object.__setattr__(self, key, _freeze(value))

    @property
    def supported(self) -> bool:
        return self.status != "unsupported"

    def mode_status(self, mode: str | None) -> CellStatus:
        if mode is not None and mode not in self.modes:
            raise ModelingError(f"primitive_mode_unknown:{self.primitive_id}:{mode}")
        return self.modes[mode].get("status", self.status) if mode is not None and self.supported else self.status

    def band(self, metric: str, *, mode: str | None = None) -> UncertaintyBand:
        if mode is not None:
            self.mode_status(mode)
            entry = self.modes.get(mode, {})
            nested = entry.get("metrics", {})
            value = entry.get(metric, nested.get(metric) if isinstance(nested, Mapping) else None)
            if isinstance(value, UncertaintyBand):
                return value
            if self.primitive_id == "P18_hccl_collective_band":
                raise ModelingError(f"primitive_metric_unknown:{self.primitive_id}:{mode}:{metric}")
        try:
            return self.metrics[metric]
        except KeyError:
            raise ModelingError(f"primitive_metric_unknown:{self.primitive_id}:{metric}") from None

    @classmethod
    def from_mapping(cls, primitive_id: str, raw: Mapping[str, Any]) -> PrimitiveCell:
        raw = _mapping(raw, f"primitive_cell_mapping_required:{primitive_id}")
        metrics = dict(_mapping(raw.get("metrics", {}), "primitive_metrics_mapping_required"))
        parameters = dict(_mapping(raw.get("parameters", {}), "primitive_parameters_mapping_required"))
        for key, value in raw.items():
            if key not in {"status", "units", "modes", "evidence_id", "metrics", "parameters"}:
                (metrics if _is_band(value) else parameters)[key] = value
        return cls(primitive_id, raw.get("status"), raw.get("units", {}), metrics,
                   raw.get("modes", {}), parameters, raw.get("evidence_id", ""))

    def sim_rate_p50(self, metric: str, *, mode: str | None = None,
                     allow_uncalibrated_declaration: bool = False) -> float:
        return self.band(metric, mode=mode).resolved_sim_rate(
            allow_uncalibrated_declaration=allow_uncalibrated_declaration,
        )

    def certified_upper_capacity(self, metric: str, *, mode: str | None = None) -> float:
        return self.band(metric, mode=mode).certified_upper_capacity

    def to_dict(self) -> dict[str, Any]:
        return {key: _json_value(value) for key, value in _record(self).items()
                if key != "primitive_id"}


def compute_envelope_sha256(payload: Mapping[str, Any]) -> str:
    """Hash all envelope fields other than the envelope's own digest."""
    body = {key: _json_value(value) for key, value in payload.items() if key != "envelope_sha256"}
    try:
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ModelingError("primitive_table_json_invalid") from exc
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _band_values(prefix: str, metrics: Mapping[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for metric, band in metrics.items():
        key = f"{prefix}.{metric}"
        if isinstance(band, UncertaintyBand):
            values.update(
                (f"{key}.{stat}", float(value))
                for stat, value in band.to_dict().items() if stat != "bound_kind"
            )
        elif isinstance(band, Mapping):
            values.update(_band_values(prefix if metric == "metrics" else key, band))
    return values


@dataclass(frozen=True, slots=True)
class PrimitiveTableSource:
    mode: Literal["bundled", "sealed_overlay"]
    manifest_sha256: str
    member_hashes: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class PrimitiveTable:
    schema_version: str
    arch_preset: str
    sku: str
    cann_version: str
    envelope_sha256: str
    provenance: PrimitiveProvenance
    primitives: Mapping[str, PrimitiveCell]
    warnings: tuple[str, ...] = ()
    source: PrimitiveTableSource | None = field(default=None, kw_only=True, repr=False, compare=False)
    _envelope: Mapping[str, Any] | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.schema_version != PRIMITIVE_SCHEMA_VERSION:
            raise ModelingError("primitive_table_schema_version_invalid")
        if not isinstance(self.envelope_sha256, str) or not _SHA256.fullmatch(self.envelope_sha256):
            raise ModelingError("primitive_table_sha256_invalid")
        for name in ("arch_preset", "sku", "cann_version"):
            if not isinstance(value := getattr(self, name), str) or not value:
                raise ModelingError(f"primitive_table_field_invalid:{name}")
        if not isinstance(self.provenance, PrimitiveProvenance):
            raise ModelingError("primitive_table_provenance_invalid")
        cells = _mapping(self.primitives, "primitive_table_cells_mapping_required")
        if set(cells) != set(PRIMITIVE_IDS):
            raise ModelingError("primitive_table_ids_invalid")
        if any(not isinstance(cell, PrimitiveCell) or cell.primitive_id != key for key, cell in cells.items()):
            raise ModelingError("primitive_table_cell_id_mismatch")
        object.__setattr__(self, "primitives", _freeze(cells))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def __reduce__(self):
        return _restore_primitive_table, (self.to_envelope_dict(), self.warnings, self.source)

    def cell(self, primitive_id: str) -> PrimitiveCell:
        try:
            return self.primitives[primitive_id]
        except KeyError:
            raise ModelingError(f"primitive_id_unknown:{primitive_id}") from None

    def sim_rate_p50(self, primitive_id: str, metric: str, *, mode: str | None = None,
                     allow_uncalibrated_declaration: bool = False) -> float:
        return self.cell(primitive_id).sim_rate_p50(
            metric, mode=mode, allow_uncalibrated_declaration=allow_uncalibrated_declaration,
        )

    def certified_upper_capacity(self, primitive_id: str, metric: str, *, mode: str | None = None) -> float:
        return self.cell(primitive_id).certified_upper_capacity(metric, mode=mode)

    def binding_bands(self) -> tuple[tuple[str, float], ...]:
        """Flatten band statistics and measured working-set rates into sorted pairs."""
        values: dict[str, float] = {}
        for primitive_id, cell in self.primitives.items():
            if not cell.supported:
                continue
            values.update(_band_values(primitive_id, cell.metrics))
            for mode, metrics in cell.modes.items():
                if cell.mode_status(mode) != "unsupported":
                    values.update(_band_values(f"{primitive_id}.{mode}", metrics))
        sweep = self.cell("P05_l2_residency_reuse")
        if sweep.supported:
            values.update(
                (f"{sweep.primitive_id}.ws_sweep_bytes_per_s.{size}", float(rate))
                for size, rate in sweep.parameters.get("ws_sweep_bytes_per_s", {}).items()
            )
        return tuple(sorted(values.items()))

    def to_envelope_dict(self) -> dict[str, Any]:
        if self._envelope is not None:
            return _json_value(self._envelope)
        return {
            "schema_version": self.schema_version, "arch_preset": self.arch_preset,
            "sku": self.sku, "cann_version": self.cann_version, "envelope_sha256": self.envelope_sha256,
            "provenance": self.provenance.to_dict(),
            "primitives": {key: cell.to_dict() for key, cell in self.primitives.items()},
        }

    def canonical_envelope_sha256(self) -> str:
        base = _json_value(self._envelope) if self._envelope is not None else {}
        base.update({
            "schema_version": self.schema_version,
            "arch_preset": self.arch_preset,
            "sku": self.sku,
            "cann_version": self.cann_version,
            "provenance": self.provenance.to_dict(),
            "primitives": {key: cell.to_dict() for key, cell in self.primitives.items()},
        })
        return compute_envelope_sha256(base)


def parse_primitive_table(
    raw: Mapping[str, Any], *, verify_envelope: bool = True, warnings: tuple[str, ...] = (),
    source: PrimitiveTableSource | None = None,
) -> PrimitiveTable:
    raw = _mapping(raw, "primitive_table_mapping_required")
    if verify_envelope and raw.get("envelope_sha256") != compute_envelope_sha256(raw):
        raise ModelingError("primitive_table_sha256_mismatch")
    cells = _mapping(raw.get("primitives"), "primitive_table_cells_mapping_required")
    return PrimitiveTable(
        raw.get("schema_version"), raw.get("arch_preset"), raw.get("sku"),
        raw.get("cann_version"), raw.get("envelope_sha256"),
        PrimitiveProvenance.from_mapping(raw.get("provenance")),
        {key: PrimitiveCell.from_mapping(key, cell) for key, cell in cells.items()}, warnings,
        source=source, _envelope=_freeze(raw),
    )


__all__ = [
    "PRIMITIVE_SCHEMA_VERSION", "PRIMITIVE_IDS", "MAX_CALIBRATED_CV_PCT", "CellStatus",
    "BoundKind", "UncertaintyBand", "SiliconFingerprint", "PrimitiveProvenance",
    "PrimitiveCell", "PrimitiveTable", "compute_envelope_sha256", "parse_primitive_table",
]


def _restore_primitive_table(
    envelope: Mapping[str, Any], warnings: tuple[str, ...], source: PrimitiveTableSource | None,
) -> PrimitiveTable:
    return parse_primitive_table(envelope, verify_envelope=False, warnings=warnings, source=source)
