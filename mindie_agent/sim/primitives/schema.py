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
import math
import re
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, TypeAlias

from mindie_agent.contracts.ir.hardware import MAX_HBM_RW_ALPHA
from mindie_agent.sim.ir import FabricTier, PrimitiveId
from mindie_agent.sim.ir.op_contracts import CaptureMode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue, freeze_json
from mindie_agent.sim.schema.json_wire import (
    encode_json,
    is_wire_null,
    literal_names,
    normalize_json_object,
    wire_mapping,
)

PRIMITIVE_SCHEMA_VERSION = "mindie-l0-primitives/1"
CellStatus = Literal["calibrated", "unmeasured", "unsupported"]
BoundKind = Literal["rate_upper", "latency_lower"]
TaskQueueLevel = Literal[0, 1, 2]
MAX_CALIBRATED_CV_PCT = 5.0
PRIMITIVE_IDS: tuple[PrimitiveId, ...] = (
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
_OBSERVATION_ID = re.compile(r"[A-Z0-9][A-Z0-9-]*/[A-Za-z][A-Za-z0-9_]*")
_EXECUTION_METRICS = {
    "P15_rts_stars": frozenset({"issue_interval_ns"}),
    "P20_host_dma_sync": frozenset({"host_h2d_bytes_per_s", "host_d2h_bytes_per_s"}),
}


def execution_band_mode(capture_mode: CaptureMode, task_queue_level: TaskQueueLevel) -> str:
    if capture_mode not in literal_names(CaptureMode) or task_queue_level not in (0, 1, 2):
        raise ModelingError(f"primitive_execution_mode_invalid:{capture_mode}:{task_queue_level}")
    queue = "async" if task_queue_level else "sync_queue"
    return queue if capture_mode == "eager" else f"{capture_mode}.{queue}"


def _text(value: JsonValue, reason: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(reason)
    return value


def _integer(value: JsonValue, reason: str) -> int:
    if type(value) is not int:
        raise ModelingError(reason)
    return value


def _number(value: JsonValue, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(reason)
    return value


def _optional_stat(raw: Mapping[str, JsonValue], key: str) -> Slot[float]:
    value = raw.get(key, JsonNull.NULL)
    return EMPTY_SLOT if is_wire_null(value) else Slot.of(_number(value, f"uncertainty_band_number_invalid:{key}"))


def _status(value: JsonValue, reason: str) -> CellStatus:
    if value == "calibrated":
        return "calibrated"
    if value == "unmeasured":
        return "unmeasured"
    if value == "unsupported":
        return "unsupported"
    raise ModelingError(reason)


def _thaw(value: FrozenJsonValue) -> JsonValue:
    if isinstance(value, FrozenJsonMapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _freeze_record(value: Mapping[str, JsonValue]) -> FrozenJsonMapping:
    return FrozenJsonMapping(tuple((key, freeze_json(item)) for key, item in value.items()))


def _require_capture(uri: str, reason: str) -> None:
    if not isinstance(uri, str) or not _CAPTURE.fullmatch(uri) or "pending" in uri:
        raise ModelingError(reason)


@dataclass(frozen=True, slots=True)
class UncertaintyBand:
    certified_upper_capacity: float
    p05: Slot[float] = EMPTY_SLOT
    p50: Slot[float] = EMPTY_SLOT
    p95: Slot[float] = EMPTY_SLOT
    p99: Slot[float] = EMPTY_SLOT
    trimmed_mean: Slot[float] = EMPTY_SLOT
    cv_pct: Slot[float] = EMPTY_SLOT
    n_samples: int = 0
    bound_kind: BoundKind = "rate_upper"
    observation_id: Slot[str] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.bound_kind not in ("rate_upper", "latency_lower"):
            raise ModelingError("uncertainty_band_bound_kind_invalid")
        if type(self.n_samples) is not int or self.n_samples < 0:
            raise ModelingError("uncertainty_band_n_samples_invalid")
        for name, slot in (
            ("certified_upper_capacity", Slot.of(self.certified_upper_capacity)),
            *self._sample_stats(),
        ):
            for value in slot.entries:
                try:
                    valid = type(value) in (int, float) and value >= 0 and math.isfinite(value)
                except OverflowError:
                    valid = False
                if not valid:
                    raise ModelingError(f"uncertainty_band_number_invalid:{name}")
        quantiles = [stat.value for stat in (self.p05, self.p50, self.p95, self.p99) if stat.present]
        if quantiles != sorted(quantiles):
            raise ModelingError("uncertainty_band_quantile_order_invalid")
        has_any_sample_stat = any(stat.present for stat in (self.p05, self.p50, self.p95, self.p99, self.cv_pct)) or self.n_samples > 0
        if self.observation_id.present:
            if (
                not _OBSERVATION_ID.fullmatch(self.observation_id.value)
                or not self.p50.present
                or self.p50.value <= 0
                or self.n_samples
                # Some captures retain only a median and its untrimmed CV.
                # Missing quantiles and sample counts must remain absent.
                or (self.cv_pct.present and self.cv_pct.value > MAX_CALIBRATED_CV_PCT)
                or any(stat.present for name, stat in self._sample_stats() if name not in {"p50", "cv_pct"})
            ):
                raise ModelingError("uncertainty_band_point_observation_invalid")
            if self.bound_kind == "rate_upper" and self.certified_upper_capacity < self.p50.value:
                raise ModelingError("uncertainty_band_upper_below_p50")
            if self.bound_kind == "latency_lower" and self.certified_upper_capacity > self.p50.value:
                raise ModelingError("uncertainty_band_lower_above_p50")
        elif has_any_sample_stat:
            if self.n_samples < 1:
                raise ModelingError("uncertainty_band_samples_required")
            if any(not stat.present for stat in (self.p05, self.p50, self.p95, self.p99, self.cv_pct)):
                raise ModelingError("uncertainty_band_quantiles_required")
            if self.bound_kind == "rate_upper":
                if self.p05.value <= 0 or self.p50.value <= 0:
                    raise ModelingError("uncertainty_band_rate_nonpositive")
                if self.certified_upper_capacity < self.p50.value:
                    raise ModelingError("uncertainty_band_upper_below_p50")
                if self.certified_upper_capacity < self.p99.value:
                    raise ModelingError("uncertainty_band_upper_below_p99")
            else:
                if self.certified_upper_capacity > self.p50.value:
                    raise ModelingError("uncertainty_band_lower_above_p50")
                if self.certified_upper_capacity > self.p05.value:
                    raise ModelingError("uncertainty_band_lower_above_p05")

    @property
    def sim_rate_p50(self) -> float:
        if not self.p50.present:
            raise ModelingError("primitive_unmeasured_requires_declaration")
        return self.p50.value

    def resolved_sim_rate(self, *, allow_uncalibrated_declaration: bool = False) -> float:
        if self.p50.present:
            return self.p50.value
        if not allow_uncalibrated_declaration:
            raise ModelingError("primitive_unmeasured_requires_declaration")
        return self.certified_upper_capacity

    def _sample_stats(self) -> tuple[tuple[str, Slot[float]], ...]:
        return (
            ("p05", self.p05), ("p50", self.p50), ("p95", self.p95),
            ("p99", self.p99), ("trimmed_mean", self.trimmed_mean), ("cv_pct", self.cv_pct),
        )

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, JsonValue], *, bound_kind: BoundKind = "rate_upper",
    ) -> UncertaintyBand:
        if "certified_upper_capacity" not in raw:
            raise ModelingError("uncertainty_band_capacity_required")
        kind = raw.get("bound_kind", bound_kind)
        if kind not in ("rate_upper", "latency_lower"):
            raise ModelingError("uncertainty_band_bound_kind_invalid")
        return cls(
            certified_upper_capacity=_number(raw["certified_upper_capacity"], "uncertainty_band_number_invalid:certified_upper_capacity"),
            p05=_optional_stat(raw, "p05"),
            p50=_optional_stat(raw, "p50"),
            p95=_optional_stat(raw, "p95"),
            p99=_optional_stat(raw, "p99"),
            trimmed_mean=_optional_stat(raw, "trimmed_mean"),
            cv_pct=_optional_stat(raw, "cv_pct"),
            n_samples=_integer(raw.get("n_samples", 0), "uncertainty_band_n_samples_invalid"),
            bound_kind="rate_upper" if kind == "rate_upper" else "latency_lower",
            observation_id=Slot.of(_text(raw["observation_id"], "uncertainty_band_point_observation_invalid"))
            if "observation_id" in raw else EMPTY_SLOT,
        )

    def to_dict(self) -> JsonObject:
        return {
            "certified_upper_capacity": self.certified_upper_capacity,
            **{name: stat.value for name, stat in self._sample_stats() if stat.present},
            "n_samples": self.n_samples,
            "bound_kind": self.bound_kind,
            **({"observation_id": self.observation_id.value} if self.observation_id.present else {}),
        }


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
    calibration_clock_mhz: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if type(value) is not int or value <= 0:
                raise ModelingError(f"primitive_silicon_fingerprint_invalid:{name}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> SiliconFingerprint:
        def required(field: str) -> int:
            return _integer(raw.get(field, JsonNull.NULL), f"primitive_silicon_fingerprint_invalid:{field}")

        return cls(
            required("aic_count"), required("aiv_count"), required("hbm_gib"), required("l2_bytes"),
            required("ub_bytes"), required("l1_bytes"), required("l0a_bytes"), required("l0b_bytes"),
            required("l0c_bytes"),
            calibration_clock_mhz=Slot.of(required("calibration_clock_mhz")) if "calibration_clock_mhz" in raw else EMPTY_SLOT,
        )

    def to_dict(self) -> dict[str, int]:
        result = {
            "aic_count": self.aic_count, "aiv_count": self.aiv_count, "hbm_gib": self.hbm_gib,
            "l2_bytes": self.l2_bytes, "ub_bytes": self.ub_bytes, "l1_bytes": self.l1_bytes,
            "l0a_bytes": self.l0a_bytes, "l0b_bytes": self.l0b_bytes, "l0c_bytes": self.l0c_bytes,
        }
        if self.calibration_clock_mhz.present:
            result["calibration_clock_mhz"] = self.calibration_clock_mhz.value
        return result


@dataclass(frozen=True, slots=True)
class PrimitiveProvenance:
    campaign_id: str
    endpoint_alias: str
    capture_uri: str
    calibrated: bool
    collected_utc: str
    silicon_fingerprint: SiliconFingerprint

    def __post_init__(self) -> None:
        for name, value in (
            ("campaign_id", self.campaign_id), ("endpoint_alias", self.endpoint_alias),
            ("capture_uri", self.capture_uri), ("collected_utc", self.collected_utc),
        ):
            if not isinstance(value, str):
                raise ModelingError(f"primitive_provenance_invalid:{name}")
            if name in {"endpoint_alias", "capture_uri"} and _PRIVATE.search(value):
                raise ModelingError("primitive_provenance_secret_leak")
        if type(self.calibrated) is not bool or not isinstance(self.silicon_fingerprint, SiliconFingerprint):
            raise ModelingError("primitive_provenance_invalid")
        if self.calibrated:
            _require_capture(self.capture_uri, "primitive_provenance_capture_invalid")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> PrimitiveProvenance:
        calibrated = raw.get("calibrated")
        if not isinstance(calibrated, bool):
            raise ModelingError("primitive_provenance_invalid")

        def text(name: str) -> str:
            return _text(raw.get(name, JsonNull.NULL), f"primitive_provenance_invalid:{name}")

        return cls(
            text("campaign_id"), text("endpoint_alias"), text("capture_uri"), calibrated, text("collected_utc"),
            SiliconFingerprint.from_mapping(wire_mapping(
                raw.get("silicon_fingerprint", JsonNull.NULL), "primitive_silicon_fingerprint_mapping_required",
            )),
        )

    def to_dict(self) -> JsonObject:
        return {
            "campaign_id": self.campaign_id, "endpoint_alias": self.endpoint_alias,
            "capture_uri": self.capture_uri, "calibrated": self.calibrated, "collected_utc": self.collected_utc,
            "silicon_fingerprint": {name: value for name, value in self.silicon_fingerprint.to_dict().items()},
        }


def _is_band(value: JsonValue) -> bool:
    return isinstance(value, dict) and not {
        "certified_upper_capacity", "p05", "p50", "p95", "p99", "cv_pct",
    }.isdisjoint(value)


def _band(metric: str, value: JsonValue) -> UncertaintyBand:
    is_rate = ("_per_s" in metric or "_per_ms" in metric or metric.endswith("_rate"))
    kind: BoundKind = "latency_lower" if (
        metric.endswith(("_ns", "_us", "_ms", "_cycles")) or metric in _LOWER_BOUND_METRICS
    ) and not is_rate else "rate_upper"
    band = UncertaintyBand.from_mapping(wire_mapping(value, "uncertainty_band_mapping_required"), bound_kind=kind)
    if metric == "hbm_rw_alpha" and (
        band.bound_kind != "latency_lower" or any(
            value > MAX_HBM_RW_ALPHA
            for stat in (band.p50, band.p99) for value in stat.entries
        )
    ):
        raise ModelingError("primitive_hbm_rw_alpha_invalid")
    if metric == "l2_effective_fraction" and (
        band.bound_kind != "rate_upper" or band.certified_upper_capacity > 1.0
    ):
        raise ModelingError("primitive_l2_fraction_invalid")
    if band.cv_pct.present and band.cv_pct.value > MAX_CALIBRATED_CV_PCT:
        raise ModelingError(f"primitive_metric_calibration_invalid:{metric}")
    if is_rate and band.bound_kind != "rate_upper":
        raise ModelingError(f"primitive_metric_rate_upper_required:{metric}")
    return band


PrimitiveModeValue: TypeAlias = "FrozenJsonValue | UncertaintyBand | Mapping[str, PrimitiveModeValue]"


def _mode_value(key: str, value: JsonValue) -> PrimitiveModeValue:
    if _is_band(value):
        return _band(key, value)
    if isinstance(value, dict):
        return MappingProxyType({name: _mode_value(name, item) for name, item in value.items()})
    return freeze_json(value)


def _mode_json(value: PrimitiveModeValue) -> JsonValue:
    if isinstance(value, UncertaintyBand):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {name: _mode_json(item) for name, item in value.items()}
    return _thaw(value)


def _check_calibrated(values: Mapping[str, PrimitiveModeValue], primitive_id: str) -> int:
    measured = 0
    for name, value in values.items():
        if isinstance(value, UncertaintyBand):
            if value.observation_id.present:
                measured += 1
                continue
            has_meas = value.p50.present or value.cv_pct.present or value.n_samples > 0
            if not has_meas:
                continue
            if not value.p50.present or not value.cv_pct.present or value.cv_pct.value > MAX_CALIBRATED_CV_PCT:
                raise ModelingError(f"primitive_metric_calibration_invalid:{primitive_id}:{name}")
            measured += 1
        elif isinstance(value, Mapping):
            measured += _check_calibrated(value, primitive_id)
    return measured


@dataclass(frozen=True, slots=True)
class _PrimitiveCellFields:
    primitive_id: str
    status: CellStatus
    units: Mapping[str, str]
    metrics: Mapping[str, UncertaintyBand]
    modes: Mapping[str, Mapping[str, PrimitiveModeValue]]
    parameters: FrozenJsonMapping
    evidence_id: str


class PrimitiveCell(_PrimitiveCellFields):
    __slots__ = ()

    def __init__(
        self, primitive_id: str, status: CellStatus, units: Mapping[str, str],
        metrics: Mapping[str, UncertaintyBand], modes: Mapping[str, Mapping[str, PrimitiveModeValue]],
        parameters: FrozenJsonMapping, evidence_id: str,
    ) -> None:
        if primitive_id not in PRIMITIVE_IDS:
            raise ModelingError(f"primitive_id_unknown:{primitive_id}")
        if status not in _STATUSES:
            raise ModelingError(f"primitive_status_invalid:{primitive_id}")
        if not isinstance(evidence_id, str):
            raise ModelingError(f"primitive_evidence_invalid:{primitive_id}")
        if any(not isinstance(unit, str) or not unit for unit in units.values()):
            raise ModelingError(f"primitive_units_invalid:{primitive_id}")
        calibrated_bands = 0
        if "execution_mode_scoped" in parameters and (
            type(parameters["execution_mode_scoped"]) is not bool or primitive_id not in _EXECUTION_METRICS
        ):
            raise ModelingError(f"primitive_execution_scope_invalid:{primitive_id}")
        if status == "calibrated":
            _require_capture(evidence_id, f"primitive_evidence_invalid:{primitive_id}")
            calibrated_bands += _check_calibrated(metrics, primitive_id)
            if primitive_id == "P18_hccl_collective_band":
                _collective_bands(parameters)
        for name, mode in modes.items():
            if primitive_id == "P18_hccl_collective_band" and name not in literal_names(FabricTier):
                raise ModelingError(f"primitive_fabric_tier_invalid:{name}")
            mode_status = mode.get("status", status)
            if not isinstance(mode_status, str) or mode_status not in _STATUSES:
                raise ModelingError(f"primitive_mode_status_invalid:{primitive_id}:{name}")
            if mode_status == "calibrated":
                uri = mode.get("evidence_id", evidence_id)
                error = f"primitive_evidence_invalid:{primitive_id}:{name}"
                if not isinstance(uri, str):
                    raise ModelingError(error)
                _require_capture(uri, error)
                mode_measured = _check_calibrated(mode, primitive_id)
                if mode_measured < 1:
                    raise ModelingError(f"primitive_metric_calibration_invalid:{primitive_id}:{name}")
                calibrated_bands += mode_measured
        if status == "calibrated" and calibrated_bands < 1:
            raise ModelingError(f"primitive_metric_calibration_invalid:{primitive_id}:empty")
        super().__init__(
            primitive_id, status, MappingProxyType(dict(units)), MappingProxyType(dict(metrics)),
            MappingProxyType({name: MappingProxyType(dict(mode)) for name, mode in modes.items()}),
            parameters, evidence_id,
        )

    @property
    def supported(self) -> bool:
        return self.status != "unsupported"

    @property
    def execution_metrics(self) -> frozenset[str]:
        if self.parameters.get("execution_mode_scoped") is True:
            return _EXECUTION_METRICS[self.primitive_id]
        return frozenset()

    def require_sim_mode(self, metric: str, mode: Slot[str]) -> None:
        if metric in self.execution_metrics and not mode.present:
            raise ModelingError(f"primitive_execution_mode_required:{self.primitive_id}:{metric}")

    def mode_status(self, mode: Slot[str]) -> CellStatus:
        if not mode.present:
            return self.status
        name = mode.value
        if name not in self.modes:
            raise ModelingError(f"primitive_mode_unknown:{self.primitive_id}:{name}")
        if not self.supported:
            return self.status
        status = self.modes[name].get("status", self.status)
        if isinstance(status, str):
            return _status(status, f"primitive_mode_status_invalid:{self.primitive_id}:{name}")
        raise ModelingError(f"primitive_mode_status_invalid:{self.primitive_id}:{name}")

    def _mode_band(self, metric: str, name: str) -> Slot[UncertaintyBand]:
        entry = self.modes[name]
        nested = entry.get("metrics")
        value = entry[metric] if metric in entry else nested.get(metric) if isinstance(nested, Mapping) else None
        return Slot.of(value) if isinstance(value, UncertaintyBand) else EMPTY_SLOT

    def band(self, metric: str, *, mode: Slot[str] = EMPTY_SLOT) -> UncertaintyBand:
        if mode.present:
            name = mode.value
            status = self.mode_status(mode)
            if metric in self.execution_metrics and status == "unsupported":
                raise ModelingError(f"primitive_unsupported:{self.primitive_id}:{name}")
            band = self._mode_band(metric, name)
            if band.present:
                return band.value
            if self.primitive_id == "P18_hccl_collective_band" or metric in self.execution_metrics:
                raise ModelingError(f"primitive_metric_unknown:{self.primitive_id}:{name}:{metric}")
        try:
            return self.metrics[metric]
        except KeyError:
            raise ModelingError(f"primitive_metric_unknown:{self.primitive_id}:{metric}") from None

    @classmethod
    def from_mapping(cls, primitive_id: str, raw: Mapping[str, JsonValue]) -> PrimitiveCell:
        raw_metrics = dict(wire_mapping(raw.get("metrics", {}), "primitive_metrics_mapping_required"))
        parameters = dict(wire_mapping(raw.get("parameters", {}), "primitive_parameters_mapping_required"))
        for key, value in raw.items():
            if key not in {"status", "units", "modes", "evidence_id", "metrics", "parameters"}:
                (raw_metrics if _is_band(value) else parameters)[key] = value
        units = wire_mapping(raw.get("units", {}), "primitive_units_mapping_required")
        modes = wire_mapping(raw.get("modes", {}), "primitive_modes_mapping_required")
        evidence_id = _text(raw["evidence_id"], f"primitive_evidence_invalid:{primitive_id}") if "evidence_id" in raw else ""
        return cls(
            primitive_id,
            _status(raw.get("status", JsonNull.NULL), f"primitive_status_invalid:{primitive_id}"),
            {name: _text(value, f"primitive_units_invalid:{primitive_id}") for name, value in units.items()},
            {name: _band(name, value) for name, value in raw_metrics.items()},
            {name: {key: _mode_value(key, item) for key, item in wire_mapping(
                value, f"primitive_mode_mapping_required:{name}",
            ).items()} for name, value in modes.items()},
            _freeze_record(parameters),
            evidence_id,
        )

    def sim_rate_p50(self, metric: str, *, mode: Slot[str] = EMPTY_SLOT,
                     allow_uncalibrated_declaration: bool = False) -> float:
        self.require_sim_mode(metric, mode)
        return self.band(metric, mode=mode).resolved_sim_rate(
            allow_uncalibrated_declaration=allow_uncalibrated_declaration and metric not in self.execution_metrics,
        )

    def certified_upper_capacity(self, metric: str, *, mode: Slot[str] = EMPTY_SLOT) -> float:
        return self.band(metric, mode=mode).certified_upper_capacity

    def to_dict(self) -> JsonObject:
        return {
            "status": self.status,
            "units": {name: unit for name, unit in self.units.items()},
            "metrics": {name: band.to_dict() for name, band in self.metrics.items()},
            "modes": {name: {key: _mode_json(value) for key, value in mode.items()} for name, mode in self.modes.items()},
            "parameters": _thaw(self.parameters),
            "evidence_id": self.evidence_id,
        }


def compute_envelope_sha256(payload: Mapping[str, JsonValue]) -> str:
    """Hash all envelope fields other than the envelope's own digest."""
    try:
        body = normalize_json_object({key: value for key, value in payload.items() if key != "envelope_sha256"})
        canonical = encode_json(body, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise ModelingError("primitive_table_json_invalid") from exc
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


_COLLECTIVE_PROBES = frozenset({
    "npugraph_startup_ns", "bus_64m_bytes_per_s", "bus_128m_bytes_per_s",
    "batched_bus_64m_bytes_per_s", "batched_bus_128m_bytes_per_s",
    "unblocked_bus_64m_bytes_per_s", "unblocked_bus_128m_bytes_per_s",
})


_AIV_GRID_SCHEMA_VERSION = "p18-aiv-grid/2"
_AIV_GRID_CAPTURES = frozenset({"aclgraph_full", "aclgraph_env", "queued_device", "eager"})
_AIV_GRID_OPS = frozenset({"allreduce", "allgather", "reduce_scatter"})
_AIV_GRID_WORLDS = frozenset({2, 4, 8, 16})
_BYTES_PER_GB = 1_000_000_000.0


def _curve_record(value: FrozenJsonValue | None) -> FrozenJsonMapping:
    if not isinstance(value, FrozenJsonMapping):
        raise ModelingError("primitive_collective_curve_invalid")
    return value


def _strict_cv(value: FrozenJsonValue | None, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ModelingError(reason)
    if not 0.0 <= float(value) <= MAX_CALIBRATED_CV_PCT:
        raise ModelingError(reason)
    return float(value)


def _strict_pos(value: FrozenJsonValue | None, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ModelingError(reason)
    return float(value)


def validate_strict_calibrated_band(metric: str, band: UncertaintyBand) -> None:
    """Enforce full untrimmed sample stats and CV <= 5% with zero observation_id downgrade."""
    if band.observation_id.present:
        raise ModelingError(f"primitive_observation_id_downgrade_forbidden:{metric}")
    if band.n_samples < 1 or any(not stat.present for stat in (band.p05, band.p50, band.p95, band.p99, band.cv_pct)):
        raise ModelingError(f"primitive_full_stats_required:{metric}")
    if band.cv_pct.value > MAX_CALIBRATED_CV_PCT:
        raise ModelingError(f"primitive_metric_calibration_invalid:{metric}")


def _validate_aiv_grid_point(
    pt: FrozenJsonMapping, prefix: str, *, expect_aiv: bool,
) -> tuple[float, float]:
    n_samples = pt.get("n")
    if type(n_samples) is not int or n_samples < 1:
        raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:n")
    _strict_cv(pt.get("time_cv_pct"), f"primitive_collective_aiv_grid_invalid:{prefix}:time_cv_pct")
    _strict_cv(pt.get("bus_cv_pct"), f"primitive_collective_aiv_grid_invalid:{prefix}:bus_cv_pct")
    lat_ns = _strict_pos(pt.get("p50_ns"), f"primitive_collective_aiv_grid_invalid:{prefix}:p50_ns")
    bus_bps = _strict_pos(pt.get("bus_p50_Bps"), f"primitive_collective_aiv_grid_invalid:{prefix}:bus_p50_Bps")
    selector, engine = pt.get("selector"), pt.get("engine")
    if not isinstance(selector, str) or not selector or not isinstance(engine, str) or not engine:
        raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:provenance")
    if expect_aiv and engine != "AIV":
        raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:engine")
    if not expect_aiv and engine == "AIV":
        raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:fallback_engine")
    return lat_ns, bus_bps


def _validate_aiv_expansion_grid(parameters: FrozenJsonMapping) -> dict[str, float]:
    if "aiv_expansion_grid" not in parameters:
        return {}
    grid = _curve_record(parameters["aiv_expansion_grid"])
    if not grid:
        return {}
    schema_ver = grid.get("schema_version")
    if schema_ver != _AIV_GRID_SCHEMA_VERSION:
        if schema_ver is not None or "points" in grid:
            raise ModelingError("primitive_collective_aiv_grid_invalid:schema_version")
        return {}
    if grid.get("allow_arch_default") is not False:
        raise ModelingError("primitive_collective_aiv_grid_invalid:allow_arch_default")
    evidence = _curve_record(parameters.get("curve_evidence"))
    tiers = _curve_record(grid.get("tiers"))
    if not tiers:
        raise ModelingError("primitive_collective_aiv_grid_invalid:tiers")
    values: dict[str, float] = {}
    for tier_name, tier_raw in tiers.items():
        tier = _curve_record(tier_raw)
        world = tier.get("world_size")
        if type(world) is not int or world not in _AIV_GRID_WORLDS:
            raise ModelingError(f"primitive_collective_aiv_grid_invalid:{tier_name}:world_size")
        ops = _curve_record(tier.get("ops"))
        for op_name, op_raw in ops.items():
            if op_name not in _AIV_GRID_OPS:
                raise ModelingError(f"primitive_collective_aiv_grid_invalid:{tier_name}:{op_name}")
            for cap_name, cap_raw in _curve_record(op_raw).items():
                if cap_name not in _AIV_GRID_CAPTURES:
                    raise ModelingError(f"primitive_collective_aiv_grid_invalid:{tier_name}:{op_name}:{cap_name}")
                cell = _curve_record(cap_raw)
                prefix = f"P18_hccl_collective_band.d2d_intra_node.aiv_grid.{world}.{op_name}.{cap_name}"
                source = cell.get("source")
                if not isinstance(source, str) or not source:
                    raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:source")
                uri = _curve_record(evidence.get(source)).get("capture_uri")
                if not isinstance(uri, str):
                    raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:evidence")
                _require_capture(uri, f"primitive_collective_aiv_grid_invalid:{prefix}:evidence")
                n_cell = cell.get("n_samples")
                if type(n_cell) is not int or n_cell < 1:
                    raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:n_samples")
                _strict_cv(cell.get("max_cv_pct"), f"primitive_collective_aiv_grid_invalid:{prefix}:max_cv_pct")
                startup = _strict_pos(cell.get("startup_4kb_ns"), f"primitive_collective_aiv_grid_invalid:{prefix}:startup")
                _strict_cv(cell.get("startup_4kb_cv_pct"), f"primitive_collective_aiv_grid_invalid:{prefix}:startup_cv")
                values[f"{prefix}.startup_4kb_ns.p50"] = startup
                points = _curve_record(cell.get("points"))
                if not points:
                    raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:points")
                for b_key, pt_raw in points.items():
                    if not b_key.isdecimal() or int(b_key) <= 0:
                        raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:bytes:{b_key}")
                    lat_ns, bus_bps = _validate_aiv_grid_point(
                        _curve_record(pt_raw), f"{prefix}.{b_key}", expect_aiv=True,
                    )
                    values[f"{prefix}.lat_ns.{b_key}.p50"] = lat_ns
                    values[f"{prefix}.busbw_gbps.{b_key}.p50"] = bus_bps / _BYTES_PER_GB
                if "non_aiv_fallbacks" in cell:
                    for b_key, fb_raw in _curve_record(cell.get("non_aiv_fallbacks")).items():
                        if not b_key.isdecimal() or int(b_key) <= 0:
                            raise ModelingError(f"primitive_collective_aiv_grid_invalid:{prefix}:fallback:{b_key}")
                        _validate_aiv_grid_point(
                            _curve_record(fb_raw), f"{prefix}.fallback.{b_key}", expect_aiv=False,
                        )
    return values


def _collective_bands(parameters: FrozenJsonMapping) -> dict[str, float]:
    """Retain executor, tier, group and collective boundaries on measured bus samples."""
    values: dict[str, float] = {}
    if "curves_by_topology" in parameters:
        curves = _curve_record(parameters["curves_by_topology"])
        if curves:
            evidence = _curve_record(parameters.get("curve_evidence"))
            for engine, tiers in curves.items():
                if engine not in {"SDMA", "AICPU_TS", "AIV", "CCU_MS", "CCU_SCHED"}:
                    raise ModelingError(f"primitive_collective_executor_invalid:{engine}")
                for tier, groups in _curve_record(tiers).items():
                    if tier not in {"d2d_intra_node", "d2d_intra_package"}:
                        raise ModelingError(f"primitive_collective_tier_invalid:{tier}")
                    for group, collectives in _curve_record(groups).items():
                        if group not in {"2", "4", "8", "16"} or (tier == "d2d_intra_package" and group != "2"):
                            raise ModelingError(f"primitive_collective_group_invalid:{tier}:{group}")
                        for collective, metrics in _curve_record(collectives).items():
                            if collective not in {"allreduce", "allgather", "reduce_scatter", "alltoall"}:
                                raise ModelingError(f"primitive_collective_kind_invalid:{collective}")
                            prefix = f"P18_hccl_collective_band.{tier}.{engine}.{group}.{collective}"
                            for name, raw in _curve_record(metrics).items():
                                record = _curve_record(raw)
                                cv, p50, source = record.get("cv_pct"), record.get("p50"), record.get("source")
                                if (name not in _COLLECTIVE_PROBES or not isinstance(source, str)
                                        or record.get("cv_basis") not in ("event_time", "bus_bandwidth")
                                        or isinstance(cv, bool) or not isinstance(cv, (int, float))
                                        or not 0 <= cv <= MAX_CALIBRATED_CV_PCT
                                        or isinstance(p50, bool) or not isinstance(p50, (int, float))
                                        or not math.isfinite(p50) or p50 <= 0):
                                    raise ModelingError(f"primitive_collective_point_invalid:{prefix}:{name}")
                                uri = _curve_record(evidence.get(source)).get("capture_uri")
                                if not isinstance(uri, str):
                                    raise ModelingError(f"primitive_collective_evidence_invalid:{prefix}")
                                _require_capture(uri, f"primitive_collective_evidence_invalid:{prefix}")
                                values[f"{prefix}.{name}.p50"] = p50
    values.update(_validate_aiv_expansion_grid(parameters))
    return values


def _band_values(prefix: str, metrics: Mapping[str, PrimitiveModeValue]) -> dict[str, float]:
    values: dict[str, float] = {}
    for metric, band in metrics.items():
        key = f"{prefix}.{metric}"
        if isinstance(band, UncertaintyBand):
            values.update(
                (f"{key}.{stat}", float(value))
                for stat, value in band.to_dict().items() if isinstance(value, (int, float)) and not isinstance(value, bool)
            )
        elif isinstance(band, Mapping):
            values.update(_band_values(prefix if metric == "metrics" else key, band))
    return values


@dataclass(frozen=True, slots=True)
class PrimitiveTableSource:
    mode: Literal["bundled", "sealed_overlay"]
    manifest_sha256: str
    member_hashes: tuple[tuple[str, str], ...]


_EMPTY_ENVELOPE = FrozenJsonMapping()
_CANONICAL_ENVELOPE_DIGESTS: dict[int, tuple[weakref.ReferenceType[PrimitiveTable], str]] = {}


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _PrimitiveTableFields:
    schema_version: str
    arch_preset: str
    sku: str
    cann_version: str
    envelope_sha256: str
    provenance: PrimitiveProvenance
    primitives: Mapping[str, PrimitiveCell]
    warnings: tuple[str, ...] = ()
    source: Slot[PrimitiveTableSource] = field(default=EMPTY_SLOT, kw_only=True, repr=False)
    _envelope: FrozenJsonMapping = field(default_factory=FrozenJsonMapping, kw_only=True, repr=False)
    _envelope_canonical_sha256: str = field(default="", kw_only=True, repr=False)


class PrimitiveTable(_PrimitiveTableFields):
    __slots__ = ()

    def __init__(
        self, schema_version: str, arch_preset: str, sku: str, cann_version: str,
        envelope_sha256: str, provenance: PrimitiveProvenance, primitives: Mapping[str, PrimitiveCell],
        warnings: tuple[str, ...] = (), *, source: Slot[PrimitiveTableSource] = EMPTY_SLOT,
        _envelope: FrozenJsonMapping = _EMPTY_ENVELOPE, _envelope_canonical_sha256: str = "",
    ) -> None:
        if schema_version != PRIMITIVE_SCHEMA_VERSION:
            raise ModelingError("primitive_table_schema_version_invalid")
        if not isinstance(envelope_sha256, str) or not _SHA256.fullmatch(envelope_sha256):
            raise ModelingError("primitive_table_sha256_invalid")
        for name, value in (("arch_preset", arch_preset), ("sku", sku), ("cann_version", cann_version)):
            if not isinstance(value, str) or not value:
                raise ModelingError(f"primitive_table_field_invalid:{name}")
        if not isinstance(provenance, PrimitiveProvenance):
            raise ModelingError("primitive_table_provenance_invalid")
        if set(primitives) != set(PRIMITIVE_IDS):
            raise ModelingError("primitive_table_ids_invalid")
        if any(not isinstance(cell, PrimitiveCell) or cell.primitive_id != key for key, cell in primitives.items()):
            raise ModelingError("primitive_table_cell_id_mismatch")
        super().__init__(
            schema_version, arch_preset, sku, cann_version, envelope_sha256, provenance,
            MappingProxyType(dict(primitives)), tuple(warnings), source=source, _envelope=_envelope,
            _envelope_canonical_sha256=_envelope_canonical_sha256,
        )

    def __reduce__(self) -> tuple[
        Callable[[JsonObject, tuple[str, ...], Slot[PrimitiveTableSource]], PrimitiveTable],
        tuple[JsonObject, tuple[str, ...], Slot[PrimitiveTableSource]],
    ]:
        return _restore_primitive_table, (self.to_envelope_dict(), self.warnings, self.source)

    def cell(self, primitive_id: str) -> PrimitiveCell:
        try:
            return self.primitives[primitive_id]
        except KeyError:
            raise ModelingError(f"primitive_id_unknown:{primitive_id}") from None

    def sim_rate_p50(self, primitive_id: str, metric: str, *, mode: Slot[str] = EMPTY_SLOT,
                     allow_uncalibrated_declaration: bool = False) -> float:
        return self.cell(primitive_id).sim_rate_p50(
            metric, mode=mode, allow_uncalibrated_declaration=allow_uncalibrated_declaration,
        )

    def certified_upper_capacity(self, primitive_id: str, metric: str, *, mode: Slot[str] = EMPTY_SLOT) -> float:
        return self.cell(primitive_id).certified_upper_capacity(metric, mode=mode)

    def binding_bands(self, *, execution_mode: Slot[str] = EMPTY_SLOT) -> tuple[tuple[str, float], ...]:
        """Flatten band statistics and measured working-set rates into sorted pairs."""
        values: dict[str, float] = {}
        for primitive_id, cell in self.primitives.items():
            if not cell.supported:
                continue
            scoped = cell.execution_metrics
            values.update(_band_values(primitive_id, {name: band for name, band in cell.metrics.items() if name not in scoped}))
            for metric in scoped:
                if metric in cell.metrics:
                    values[f"{primitive_id}.{metric}.certified_upper_capacity"] = cell.metrics[metric].certified_upper_capacity
                if (
                    execution_mode.present
                    and execution_mode.value in cell.modes
                    and cell.mode_status(execution_mode) != "unsupported"
                ):
                    band = cell._mode_band(metric, execution_mode.value)
                    if band.present:
                        values.update(_band_values(primitive_id, {metric: band.value}))
            for mode, metrics in cell.modes.items():
                if cell.mode_status(Slot.of(mode)) != "unsupported":
                    values.update(_band_values(f"{primitive_id}.{mode}", metrics))
        fabric = self.cell("P18_hccl_collective_band")
        if fabric.status == "calibrated":
            values.update(_collective_bands(fabric.parameters))
        for pid, fields in (
            ("P04_mte3_store", ("atomic_contention_ns_per_core_1kib", "atomic_rmw_warm_l2_bytes_per_s")),
            ("P15_rts_stars", ("aclgraph_replay_issue_ns", "min_kernel_floor_aic_ns", "min_kernel_floor_aiv_ns",
                               "min_kernel_floor_mix_ns", "min_kernel_floor_allcore_ns")),
        ):
            params = self.cell(pid).parameters
            for field_name in fields:
                if field_name not in params:
                    continue
                value = params[field_name]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value <= 0):
                    raise ModelingError(f"primitive_parameter_invalid:{pid}:{field_name}")
                values[f"{pid}.{field_name}.p50"] = value
        sweep = self.cell("P05_l2_residency_reuse")
        if sweep.supported:
            rates = sweep.parameters.get("ws_sweep_bytes_per_s")
            if isinstance(rates, FrozenJsonMapping):
                values.update(
                    (f"{sweep.primitive_id}.ws_sweep_bytes_per_s.{size}", float(rate))
                    for size, rate in rates.items() if isinstance(rate, (int, float, str))
                )
        return tuple(sorted(values.items()))

    def to_envelope_dict(self) -> JsonObject:
        if (
            self._envelope
            and self._envelope_canonical_sha256
            and self._envelope.get("envelope_sha256") == self.envelope_sha256
            and self._envelope_canonical_sha256 == self.canonical_envelope_sha256()
        ):
            return {key: _thaw(value) for key, value in self._envelope.items()}
        base: JsonObject = {key: _thaw(value) for key, value in self._envelope.items()}
        base.update({
            "schema_version": self.schema_version, "arch_preset": self.arch_preset,
            "sku": self.sku, "cann_version": self.cann_version, "envelope_sha256": self.envelope_sha256,
            "provenance": self.provenance.to_dict(),
            "primitives": {key: cell.to_dict() for key, cell in self.primitives.items()},
        })
        return base

    def canonical_envelope_sha256(self) -> str:
        key = id(self)
        cached = _CANONICAL_ENVELOPE_DIGESTS.get(key)
        if cached is not None and cached[0]() is self:
            return cached[1]

        base: JsonObject = {key: _thaw(value) for key, value in self._envelope.items()}
        base.update({
            "schema_version": self.schema_version,
            "arch_preset": self.arch_preset,
            "sku": self.sku,
            "cann_version": self.cann_version,
            "provenance": self.provenance.to_dict(),
            "primitives": {key: cell.to_dict() for key, cell in self.primitives.items()},
        })
        digest = compute_envelope_sha256(base)

        def discard(table_ref: weakref.ReferenceType[PrimitiveTable]) -> None:
            entry = _CANONICAL_ENVELOPE_DIGESTS.get(key)
            if entry is not None and entry[0] is table_ref:
                del _CANONICAL_ENVELOPE_DIGESTS[key]

        _CANONICAL_ENVELOPE_DIGESTS[key] = (weakref.ref(self, discard), digest)
        return digest


def parse_primitive_table(
    raw: Mapping[str, JsonValue], *, verify_envelope: bool = True, warnings: tuple[str, ...] = (),
    source: Slot[PrimitiveTableSource] = EMPTY_SLOT,
) -> PrimitiveTable:
    if verify_envelope and raw.get("envelope_sha256") != compute_envelope_sha256(raw):
        raise ModelingError("primitive_table_sha256_mismatch")
    record = normalize_json_object(raw)
    cells = wire_mapping(record.get("primitives", JsonNull.NULL), "primitive_table_cells_mapping_required")

    def text(name: str) -> str:
        return _text(record.get(name, JsonNull.NULL), f"primitive_table_field_invalid:{name}")

    table = PrimitiveTable(
        text("schema_version"), text("arch_preset"), text("sku"), text("cann_version"), text("envelope_sha256"),
        PrimitiveProvenance.from_mapping(wire_mapping(record.get("provenance", JsonNull.NULL), "primitive_provenance_mapping_required")),
        {key: PrimitiveCell.from_mapping(key, wire_mapping(cell, f"primitive_cell_mapping_required:{key}"))
         for key, cell in cells.items()},
        warnings,
        source=source, _envelope=_freeze_record(record),
    )
    return PrimitiveTable(
        table.schema_version, table.arch_preset, table.sku, table.cann_version, table.envelope_sha256,
        table.provenance, table.primitives, table.warnings,
        source=table.source, _envelope=table._envelope,
        _envelope_canonical_sha256=table.canonical_envelope_sha256(),
    )


__all__ = [
    "PRIMITIVE_SCHEMA_VERSION", "PRIMITIVE_IDS", "MAX_CALIBRATED_CV_PCT", "CellStatus",
    "BoundKind", "UncertaintyBand", "SiliconFingerprint", "PrimitiveProvenance",
    "PrimitiveCell", "PrimitiveTable", "compute_envelope_sha256", "parse_primitive_table",
    "validate_strict_calibrated_band",
]


def _restore_primitive_table(
    envelope: Mapping[str, JsonValue], warnings: tuple[str, ...], source: Slot[PrimitiveTableSource],
) -> PrimitiveTable:
    return parse_primitive_table(envelope, verify_envelope=False, warnings=warnings, source=source)
