# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import cast

from ._validate import (
    require_finite_nonneg,
    require_finite_pos,
    require_nonempty_str,
    require_nonneg_int,
    require_pos_int,
    require_sha256_hex,
)
from .hardware import ChipArch
from .spine import OpEvalMetrics
from .types import BoundRegime


@dataclass(frozen=True, slots=True)
class RealizedMetrics:
    """Compute-once-at-origin realized utilization computed from measured silicon duration."""

    measured_duration_us: float
    flops: float
    hbm_bytes: int
    link_payload_bytes: int
    realized_mfu: (
        float  # Non-negative finite ratio vs nominal peak (may exceed 1.0 under boost clock)
    )
    realized_mbu: float  # Non-negative finite ratio vs HBM peak (may exceed 1.0 under L2 residency)
    realized_link_util: float  # Non-negative finite ratio vs nominal fabric link peak
    bound_regime: BoundRegime

    def __post_init__(self) -> None:
        require_finite_pos(self.measured_duration_us, "measured_duration_us")
        require_finite_nonneg(self.flops, "flops")
        require_nonneg_int(self.hbm_bytes, "hbm_bytes")
        require_nonneg_int(self.link_payload_bytes, "link_payload_bytes")
        require_finite_nonneg(self.realized_mfu, "realized_mfu")
        require_finite_nonneg(self.realized_mbu, "realized_mbu")
        require_finite_nonneg(self.realized_link_util, "realized_link_util")


@dataclass(frozen=True, slots=True)
class CalibrationComparison:
    """Compute-once-at-origin Sim vs Realized silicon accuracy comparison."""

    op_spec_digest: str
    measurement_digest: str
    sim_metrics: OpEvalMetrics
    realized_metrics: RealizedMetrics
    measured_duration_us: float
    predicted_duration_us: float
    sim_vs_measured_ratio: float
    sim_vs_measured_error_pct: float
    abs_error_pct: float

    def __post_init__(self) -> None:
        require_sha256_hex(self.op_spec_digest, "op_spec_digest")
        require_sha256_hex(self.measurement_digest, "measurement_digest")
        require_finite_pos(self.measured_duration_us, "measured_duration_us")
        require_finite_nonneg(self.predicted_duration_us, "predicted_duration_us")
        if not math.isclose(
            self.measured_duration_us, self.realized_metrics.measured_duration_us, rel_tol=1e-9
        ):
            raise ValueError(
                "measured_duration_us must equal realized_metrics.measured_duration_us"
            )
        if not math.isclose(
            self.predicted_duration_us, self.sim_metrics.duration_ns / 1000, rel_tol=1e-9
        ):
            raise ValueError("predicted_duration_us must equal sim_metrics.predicted_duration_us")


# Keep the enum-qualified string representation of these public types.
class CalibrationScope(str, Enum):  # noqa: UP042
    OP_EXACT = "op_exact"
    OP_FAMILY_CURVE = "op_family_curve"
    FABRIC_LINK_BAND = "fabric_link_band"
    LAUNCH_OVERHEAD = "launch_overhead"
    HARDWARE_EFFICIENCY = "hardware_efficiency"


class CalibrationSplit(str, Enum):  # noqa: UP042
    TRAIN = "train"
    HELDOUT = "heldout"
    VERIFICATION_ONLY = "verification_only"


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    record_id: str
    scope: CalibrationScope
    sku: str
    chip_arch: ChipArch
    op_family: str
    op_spec_digest: str | None
    env_static_digest: str
    timing_protocol_digest: str
    split: CalibrationSplit
    measured_duration_us: float
    predicted_baseline_us: float
    scale_factor: float
    residual_us: float
    sample_count: int
    source_measurement_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("record_id", self.record_id),
            ("sku", self.sku),
            ("op_family", self.op_family),
        ):
            require_nonempty_str(value, name)
        if self.scope is CalibrationScope.OP_EXACT:
            if self.op_spec_digest is None:
                raise ValueError("scope=OP_EXACT requires non-None op_spec_digest")
            require_sha256_hex(self.op_spec_digest, "op_spec_digest")
        elif self.op_spec_digest is not None:
            require_sha256_hex(self.op_spec_digest, "op_spec_digest")
        require_sha256_hex(self.env_static_digest, "env_static_digest")
        require_sha256_hex(self.timing_protocol_digest, "timing_protocol_digest")
        require_finite_pos(self.measured_duration_us, "measured_duration_us")
        require_finite_pos(self.predicted_baseline_us, "predicted_baseline_us")
        require_finite_pos(self.scale_factor, "scale_factor")
        if not math.isfinite(self.residual_us):
            raise ValueError("residual_us must be finite")
        require_pos_int(self.sample_count, "sample_count")
        if not self.source_measurement_digests:
            raise ValueError("source_measurement_digests: must be non-empty")
        for i, d in enumerate(self.source_measurement_digests):
            require_sha256_hex(d, f"source_measurement_digests[{i}]")
        if list(self.source_measurement_digests) != sorted(set(self.source_measurement_digests)):
            raise ValueError("source_measurement_digests must be unique and sorted")


@dataclass(frozen=True, slots=True)
class CalibrationOverlay:
    """Active fit overlay for one (sku, env_static_digest); structurally rejects HELDOUT records."""

    overlay_id: str
    sku: str
    chip_arch: ChipArch
    env_static_digest: str
    records: tuple[CalibrationRecord, ...]
    empty_graph_controls_by_env: tuple[
        tuple[str, float], ...
    ]  # Sorted (env_static_digest, empty_graph_us) — Astra #5
    primitive_overrides: tuple[
        tuple[str, float], ...
    ]  # Sorted (primitive_id P01..P20, calibrated_value)

    def __post_init__(self) -> None:
        require_nonempty_str(self.overlay_id, "overlay_id")
        require_nonempty_str(self.sku, "sku")
        require_sha256_hex(self.env_static_digest, "env_static_digest")
        if not self.records:
            raise ValueError("records: must be non-empty")
        rids = [r.record_id for r in self.records]
        if len(set(rids)) != len(rids) or rids != sorted(rids):
            raise ValueError("records must have unique record_id sorted lexicographically")
        for r in self.records:
            if r.split is not CalibrationSplit.TRAIN:
                raise ValueError(
                    f"CalibrationOverlay forbids non-TRAIN record {r.record_id!r} (split={cast(str, r.split.value)})"
                )
            if (
                r.sku != self.sku
                or r.chip_arch is not self.chip_arch
                or r.env_static_digest != self.env_static_digest
            ):
                raise ValueError(
                    f"record {r.record_id!r} sku/arch/env does not match CalibrationOverlay"
                )
        eg_keys = [k for k, _ in self.empty_graph_controls_by_env]
        if len(set(eg_keys)) != len(eg_keys) or eg_keys != sorted(eg_keys):
            raise ValueError(
                "empty_graph_controls_by_env must have unique sorted env_static_digest keys"
            )
        for k, v in self.empty_graph_controls_by_env:
            require_sha256_hex(k, "empty_graph_controls_by_env.key")
            require_finite_nonneg(v, "empty_graph_controls_by_env.value")
        po_keys = [k for k, _ in self.primitive_overrides]
        if len(set(po_keys)) != len(po_keys) or po_keys != sorted(po_keys):
            raise ValueError("primitive_overrides must have unique sorted primitive_id keys")
        for k, v in self.primitive_overrides:
            require_nonempty_str(k, "primitive_overrides.key")
            require_finite_pos(v, "primitive_overrides.value")


@dataclass(frozen=True, slots=True)
class CalibrationBundle:
    bundle_id: str
    schema_version: str
    overlays: tuple[CalibrationOverlay, ...]
    heldout_comparisons: tuple[CalibrationComparison, ...]
    heldout_mape_pct: float | None
    created_utc_iso: str

    def __post_init__(self) -> None:
        for name, value in (
            ("bundle_id", self.bundle_id),
            ("schema_version", self.schema_version),
            ("created_utc_iso", self.created_utc_iso),
        ):
            require_nonempty_str(value, name)
        if not self.overlays:
            raise ValueError("overlays: must be non-empty")
        if self.heldout_comparisons:
            if self.heldout_mape_pct is None:
                raise ValueError("heldout_comparisons present requires heldout_mape_pct")
            require_finite_nonneg(self.heldout_mape_pct, "heldout_mape_pct")
        elif self.heldout_mape_pct is not None:
            raise ValueError("heldout_mape_pct must be None when heldout_comparisons is empty")


@dataclass(frozen=True, slots=True)
class SealedCalibrationOverlay:
    body: CalibrationOverlay
    sha256: str


@dataclass(frozen=True, slots=True)
class SealedCalibrationBundle:
    body: CalibrationBundle
    sha256: str
