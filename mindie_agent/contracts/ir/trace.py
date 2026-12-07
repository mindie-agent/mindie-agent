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
from typing import Literal

from ._validate import (
    require_finite_nonneg,
    require_finite_pos,
    require_nonempty_str,
    require_nonneg_int,
    require_pos_int,
    require_sha256_hex,
    require_sorted_unique_nonneg_ints,
)
from .hardware import ChipArch
from .spine import Group
from .types import CollectiveKind, DType, StageKind


@dataclass(frozen=True, slots=True)
class ClockDomainSpec:
    domain: str
    unit: str
    scale_ns: float
    offset_ns: int
    reference_domain: str | None

    def __post_init__(self) -> None:
        require_nonempty_str(self.domain, "domain")
        require_nonempty_str(self.unit, "unit")
        require_finite_pos(self.scale_ns, "scale_ns")
        if isinstance(self.offset_ns, bool):
            raise ValueError("offset_ns must be int")
        if self.reference_domain is not None:
            require_nonempty_str(self.reference_domain, "reference_domain")


@dataclass(frozen=True, slots=True)
class TraceWindowSpec:
    label: str
    step: int | None
    start_ns: int
    end_ns: int
    clock: ClockDomainSpec

    def __post_init__(self) -> None:
        require_nonempty_str(self.label, "label")
        if self.step is not None:
            require_nonneg_int(self.step, "step")
        require_nonneg_int(self.start_ns, "start_ns")
        require_nonneg_int(self.end_ns, "end_ns")
        if self.end_ns < self.start_ns:
            raise ValueError(f"end_ns ({self.end_ns}) < start_ns ({self.start_ns})")


@dataclass(frozen=True, slots=True)
class KernelRecord:
    rank_id: int
    stream_id: int
    task_id: int
    name: str
    op_type: str
    accelerator_core: str
    start_ns: int
    end_ns: int
    duration_ns: int
    wait_ns: int
    block_dim: int | None
    input_shapes: tuple[tuple[int, ...], ...]
    input_dtypes: tuple[DType, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    output_dtypes: tuple[DType, ...]
    is_aicpu: bool
    step: int | None
    layer_index: int | None
    block_name: str | None

    def __post_init__(self) -> None:
        for name, value in (
            ("rank_id", self.rank_id),
            ("stream_id", self.stream_id),
            ("task_id", self.task_id),
            ("start_ns", self.start_ns),
            ("end_ns", self.end_ns),
            ("duration_ns", self.duration_ns),
            ("wait_ns", self.wait_ns),
        ):
            require_nonneg_int(value, name)
        for name, label in (
            ("name", self.name),
            ("op_type", self.op_type),
            ("accelerator_core", self.accelerator_core),
        ):
            require_nonempty_str(label, name)
        if self.end_ns < self.start_ns or self.duration_ns != (self.end_ns - self.start_ns):
            raise ValueError(
                f"duration_ns ({self.duration_ns}) != end_ns - start_ns ({self.end_ns - self.start_ns})"
            )
        if self.block_dim is not None:
            require_pos_int(self.block_dim, "block_dim")
        if self.step is not None:
            require_nonneg_int(self.step, "step")
        if self.layer_index is not None:
            require_nonneg_int(self.layer_index, "layer_index")


@dataclass(frozen=True, slots=True)
class CommEventRecord:
    rank_id: int
    stream_id: int
    name: str
    collective: CollectiveKind
    comm_group: Group | None
    start_ns: int
    end_ns: int
    duration_ns: int
    wait_ns: int
    payload_bytes: int
    exposed_ns: int
    hidden_ns: int
    achieved_bw_gbps: float
    step: int | None

    def __post_init__(self) -> None:
        for name, value in (
            ("rank_id", self.rank_id),
            ("stream_id", self.stream_id),
            ("start_ns", self.start_ns),
            ("end_ns", self.end_ns),
            ("duration_ns", self.duration_ns),
            ("wait_ns", self.wait_ns),
            ("payload_bytes", self.payload_bytes),
            ("exposed_ns", self.exposed_ns),
            ("hidden_ns", self.hidden_ns),
        ):
            require_nonneg_int(value, name)
        require_nonempty_str(self.name, "name")
        if self.end_ns < self.start_ns or self.duration_ns != (self.end_ns - self.start_ns):
            raise ValueError("duration_ns != end_ns - start_ns")
        if self.exposed_ns + self.hidden_ns != self.duration_ns:
            raise ValueError("exposed_ns + hidden_ns must equal duration_ns")
        require_finite_nonneg(self.achieved_bw_gbps, "achieved_bw_gbps")
        if self.step is not None:
            require_nonneg_int(self.step, "step")


@dataclass(frozen=True, slots=True)
class LayerDecompositionRow:
    layer_index: int
    block_name: str
    kernel_count: int
    compute_us: float
    comm_us: float
    exposed_comm_us: float
    aicpu_us: float
    bubble_us: float
    duration_us: float

    def __post_init__(self) -> None:
        require_nonneg_int(self.layer_index, "layer_index")
        require_nonempty_str(self.block_name, "block_name")
        require_nonneg_int(self.kernel_count, "kernel_count")
        for name, value in (
            ("compute_us", self.compute_us),
            ("comm_us", self.comm_us),
            ("exposed_comm_us", self.exposed_comm_us),
            ("aicpu_us", self.aicpu_us),
            ("bubble_us", self.bubble_us),
            ("duration_us", self.duration_us),
        ):
            require_finite_nonneg(value, name)
        if self.exposed_comm_us > self.comm_us + 1e-6:
            raise ValueError("exposed_comm_us must be <= comm_us")


@dataclass(frozen=True, slots=True)
class StepDecomposition:
    rank_id: int
    step: int
    window: TraceWindowSpec
    wall_us: float
    busy_union_us: float
    compute_us: float
    comm_total_us: float
    exposed_comm_us: float
    exposed_aicpu_us: float
    host_dispatch_gap_us: float
    internal_bubble_us: float
    largest_bubble_us: float
    kernel_count: int
    comm_event_count: int
    aicpu_event_count: int
    layers: tuple[LayerDecompositionRow, ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("rank_id", self.rank_id),
            ("step", self.step),
            ("kernel_count", self.kernel_count),
            ("comm_event_count", self.comm_event_count),
            ("aicpu_event_count", self.aicpu_event_count),
        ):
            require_nonneg_int(value, name)
        for name, duration in (
            ("wall_us", self.wall_us),
            ("busy_union_us", self.busy_union_us),
            ("compute_us", self.compute_us),
            ("comm_total_us", self.comm_total_us),
            ("exposed_comm_us", self.exposed_comm_us),
            ("exposed_aicpu_us", self.exposed_aicpu_us),
            ("host_dispatch_gap_us", self.host_dispatch_gap_us),
            ("internal_bubble_us", self.internal_bubble_us),
            ("largest_bubble_us", self.largest_bubble_us),
        ):
            require_finite_nonneg(duration, name)
        if self.wall_us > 0 and self.busy_union_us > self.wall_us + 1e-6:
            raise ValueError("busy_union_us must be <= wall_us")
        if self.exposed_comm_us > self.comm_total_us + 1e-6:
            raise ValueError("exposed_comm_us must be <= comm_total_us")
        if self.largest_bubble_us > self.internal_bubble_us + 1e-6:
            raise ValueError("largest_bubble_us must be <= internal_bubble_us")


@dataclass(frozen=True, slots=True)
class TraceSummary:
    capture_id: str
    source_uri: str
    source_sha256: str
    sku: str | None
    chip_arch: ChipArch | None
    stage: StageKind | None
    ranks: tuple[int, ...]
    steady_steps: tuple[int, ...]
    step_decompositions: tuple[StepDecomposition, ...]
    median_step_wall_us: float | None
    median_busy_union_us: float | None
    median_exposed_comm_us: float | None
    median_host_gap_us: float | None
    median_aicpu_us: float | None
    median_underfeed_ratio: float | None
    median_aicpu_exposed_ratio: float | None
    top_kernels: tuple[KernelRecord, ...]
    comm_events: tuple[CommEventRecord, ...]
    summary_digest: str
    observed_aicore_freq_mhz: float | None = None
    dvfs_status: Literal["observed", "unobserved"] | None = None
    dvfs_source: str | None = None
    capture_mode: str | None = None
    pipe_utilization_present: bool | None = None

    def __post_init__(self) -> None:
        require_nonempty_str(self.capture_id, "capture_id")
        require_nonempty_str(self.source_uri, "source_uri")
        require_sha256_hex(self.source_sha256, "source_sha256")
        require_sorted_unique_nonneg_ints(self.ranks, "ranks", nonempty=True)
        require_sorted_unique_nonneg_ints(self.steady_steps, "steady_steps", nonempty=False)
        for name, value in (
            ("median_step_wall_us", self.median_step_wall_us),
            ("median_busy_union_us", self.median_busy_union_us),
            ("median_exposed_comm_us", self.median_exposed_comm_us),
            ("median_host_gap_us", self.median_host_gap_us),
            ("median_aicpu_us", self.median_aicpu_us),
            ("median_underfeed_ratio", self.median_underfeed_ratio),
            ("median_aicpu_exposed_ratio", self.median_aicpu_exposed_ratio),
        ):
            if value is not None:
                require_finite_nonneg(value, name)
        require_sha256_hex(self.summary_digest, "summary_digest")
        if self.observed_aicore_freq_mhz is not None:
            require_finite_pos(self.observed_aicore_freq_mhz, "observed_aicore_freq_mhz")
            if self.dvfs_status == "unobserved":
                raise ValueError("unobserved DVFS status cannot carry a frequency")
        elif self.dvfs_status == "observed":
            raise ValueError("observed DVFS status requires a frequency")


@dataclass(frozen=True, slots=True)
class CompareMetricDelta:
    metric_name: str
    baseline_value: float
    candidate_value: float
    delta: float
    delta_pct: float
    unit: str

    def __post_init__(self) -> None:
        require_nonempty_str(self.metric_name, "metric_name")
        require_nonempty_str(self.unit, "unit")
        for name, value in (
            ("baseline_value", self.baseline_value),
            ("candidate_value", self.candidate_value),
            ("delta", self.delta),
            ("delta_pct", self.delta_pct),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not math.isclose(
            self.delta, self.candidate_value - self.baseline_value, rel_tol=1e-5, abs_tol=1e-9
        ):
            raise ValueError("delta must equal candidate_value - baseline_value")


@dataclass(frozen=True, slots=True)
class ProfileCompareResult:
    baseline_capture_id: str
    candidate_capture_id: str
    baseline_digest: str
    candidate_digest: str
    common_ranks: tuple[int, ...]
    common_steps: tuple[int, ...]
    timeline_aligned: bool
    alignment_basis_or_reason: str
    metric_deltas: tuple[CompareMetricDelta, ...]
    verdict: str
    report_integrity: Literal["consistent", "incomplete", "failed", "not_checked"] | None = None
    integrity_violations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_nonempty_str(self.baseline_capture_id, "baseline_capture_id")
        require_nonempty_str(self.candidate_capture_id, "candidate_capture_id")
        require_sha256_hex(self.baseline_digest, "baseline_digest")
        require_sha256_hex(self.candidate_digest, "candidate_digest")
        require_sorted_unique_nonneg_ints(self.common_ranks, "common_ranks", nonempty=False)
        require_sorted_unique_nonneg_ints(self.common_steps, "common_steps", nonempty=False)
        require_nonempty_str(self.alignment_basis_or_reason, "alignment_basis_or_reason")
        require_nonempty_str(self.verdict, "verdict")
        if self.report_integrity not in (None, "consistent", "incomplete", "failed", "not_checked"):
            raise ValueError("invalid report_integrity")


@dataclass(frozen=True, slots=True)
class DeviceMemoryAttribution:
    device_id: int
    hbm_capacity_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    weight_bytes: int
    kv_cache_bytes: int
    activation_bytes: int
    workspace_bytes: int
    residual_bytes: int
    residual_target_met: bool
    leak_detected: bool

    def __post_init__(self) -> None:
        require_nonneg_int(self.device_id, "device_id")
        require_pos_int(self.hbm_capacity_bytes, "hbm_capacity_bytes")
        for name, value in (
            ("peak_allocated_bytes", self.peak_allocated_bytes),
            ("peak_reserved_bytes", self.peak_reserved_bytes),
            ("weight_bytes", self.weight_bytes),
            ("kv_cache_bytes", self.kv_cache_bytes),
            ("activation_bytes", self.activation_bytes),
            ("workspace_bytes", self.workspace_bytes),
        ):
            require_nonneg_int(value, name)
        if isinstance(self.residual_bytes, bool):
            raise ValueError("residual_bytes must be int (may be negative for over-attribution)")
        if self.peak_reserved_bytes < self.peak_allocated_bytes:
            raise ValueError("peak_reserved_bytes must be >= peak_allocated_bytes")


@dataclass(frozen=True, slots=True)
class MemoryProfileSummary:
    capture_id: str
    source_sha256: str
    tp: int
    dp: int
    ep: int
    residual_target_bytes: int
    devices: tuple[DeviceMemoryAttribution, ...]
    all_targets_met: bool
    any_leak_detected: bool
    summary_digest: str

    def __post_init__(self) -> None:
        require_nonempty_str(self.capture_id, "capture_id")
        require_sha256_hex(self.source_sha256, "source_sha256")
        for name, value in (
            ("tp", self.tp),
            ("dp", self.dp),
            ("ep", self.ep),
        ):
            require_pos_int(value, name)
        require_nonneg_int(self.residual_target_bytes, "residual_target_bytes")
        if not self.devices:
            raise ValueError("devices: must be non-empty")
        if self.all_targets_met != all(d.residual_target_met for d in self.devices):
            raise ValueError("all_targets_met inconsistent with devices")
        if self.any_leak_detected != any(d.leak_detected for d in self.devices):
            raise ValueError("any_leak_detected inconsistent with devices")
        require_sha256_hex(self.summary_digest, "summary_digest")
