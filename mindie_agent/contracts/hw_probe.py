# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib contracts for pulled-forward minimal NPU hardware observation.

[Role]
  Define immutable, self-describing records for hardware counter probing
  (``npu-compute`` / ``msprof`` / ``npu-smi`` / ELF disassembly), independent
  timing checks, 5-PIPE true hardware ablation verification, and falsifiable
  hardware-path execution verdicts consumed by ``mindie_agent.kernel`` without
  introducing any dependency on ``mindie_agent.profiler``.

[Invariants]
  * Pure Python stdlib + relative sibling ``contracts`` imports only.
  * Reuses ``MetricValue`` from ``contracts/op_pipe.py`` so every metric
    explicitly distinguishes ``value | measured_zero | unobserved |
    not_applicable``.
  * Counter capture runs and uninstrumented timing runs MUST NOT share the same
    raw execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .op_pipe import MetricValue

HW_PROBE_CAPABILITIES_SCHEMA = "mindie-hw-probe-capabilities/1"
HW_COUNTER_CAPTURE_SCHEMA = "mindie-hw-counter-capture/1"
HW_INDEPENDENT_TIMING_SCHEMA = "mindie-independent-timing-check/1"
HW_PIPE_ABLATION_VERIFY_SCHEMA = "mindie-pipe-ablation-verify/1"
HW_PATH_VERIFICATION_SCHEMA = "mindie-hw-path-verification/1"

HwPathVerdict = Literal[
    "verified",
    "math_only_unverified_hw",
    "static_only_unverified_runtime",
    "failed",
]

_VALID_VERDICTS: frozenset[str] = frozenset(
    {
        "verified",
        "math_only_unverified_hw",
        "static_only_unverified_runtime",
        "failed",
    }
)


def _require_nonempty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_finite_nonneg(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite non-negative number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class HwToolProbeResult:
    """Availability and version probe for one target hardware observation binary."""

    tool_name: str
    available: bool
    path: str | None = None
    version: str | None = None
    supported_sections: tuple[str, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        _require_nonempty(self.tool_name, "tool_name")
        if type(self.available) is not bool:
            raise ValueError("available must be a boolean")
        if self.path is not None and not isinstance(self.path, str):
            raise ValueError("path must be a string or None")
        if self.version is not None and not isinstance(self.version, str):
            raise ValueError("version must be a string or None")
        if not isinstance(self.detail, str):
            raise ValueError("detail must be a string")


@dataclass(frozen=True, slots=True)
class HwObservationCapabilities:
    """Pulled-forward target hardware observation capability inventory."""

    detected_sku: str | None
    npu_compute: HwToolProbeResult
    msprof: HwToolProbeResult
    npu_smi: HwToolProbeResult
    objdump: HwToolProbeResult
    can_capture_pipe_counters: bool
    can_capture_smi_usage: bool
    can_disassemble: bool
    schema: str = HW_PROBE_CAPABILITIES_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HW_PROBE_CAPABILITIES_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        for name, flag in (
            ("can_capture_pipe_counters", self.can_capture_pipe_counters),
            ("can_capture_smi_usage", self.can_capture_smi_usage),
            ("can_disassemble", self.can_disassemble),
        ):
            if type(flag) is not bool:
                raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class NpuSmiUsageSnapshot:
    """One raw ``npu-smi info -t usages -i <dev>`` hardware utilization snapshot."""

    device_id: int
    aicore_pct: float | None
    aivector_pct: float | None
    aicube_pct: float | None
    hbm_usage_pct: float | None
    hbm_bandwidth_pct: float | None
    aicpu_pct: float | None
    ctrlcpu_pct: float | None
    timestamp_ns: int
    raw_source: str = "npu-smi info -t usages"

    def __post_init__(self) -> None:
        if type(self.device_id) is not int or self.device_id < 0:
            raise ValueError(f"device_id must be non-negative int, got {self.device_id!r}")
        if type(self.timestamp_ns) is not int or self.timestamp_ns < 0:
            raise ValueError(f"timestamp_ns must be non-negative int, got {self.timestamp_ns!r}")
        for name, val in (
            ("aicore_pct", self.aicore_pct),
            ("aivector_pct", self.aivector_pct),
            ("aicube_pct", self.aicube_pct),
            ("hbm_usage_pct", self.hbm_usage_pct),
            ("hbm_bandwidth_pct", self.hbm_bandwidth_pct),
            ("aicpu_pct", self.aicpu_pct),
            ("ctrlcpu_pct", self.ctrlcpu_pct),
        ):
            if val is not None:
                _require_finite_nonneg(val, name)


@dataclass(frozen=True, slots=True)
class HwCounterCaptureReport:
    """Structured capture output from ``npu-compute``, ``msprof``, or ``npu-smi``."""

    source: str
    tool_version: str
    command: tuple[str, ...]
    exit_code: int
    device_id: int | None
    kernel_filter: str
    sections_requested: tuple[str, ...]
    sections_observed: tuple[str, ...]
    metrics: tuple[MetricValue, ...]
    raw_artifact_paths: tuple[str, ...]
    elapsed_wall_ms: float
    passed: bool
    failure_reason: str = ""
    schema: str = HW_COUNTER_CAPTURE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HW_COUNTER_CAPTURE_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_nonempty(self.source, "source")
        _require_nonempty(self.tool_version, "tool_version")
        if type(self.exit_code) is not int:
            raise ValueError("exit_code must be an int")
        if self.device_id is not None and (type(self.device_id) is not int or self.device_id < 0):
            raise ValueError("device_id must be a non-negative int or None")
        _require_finite_nonneg(self.elapsed_wall_ms, "elapsed_wall_ms")
        if type(self.passed) is not bool:
            raise ValueError("passed must be a boolean")


@dataclass(frozen=True, slots=True)
class IndependentTimingCheck:
    """Verifies uninstrumented timing is strictly isolated from counter capture runs."""

    uninstrumented_p50_us: float
    uninstrumented_p95_us: float
    counter_run_us: float | None
    shares_raw_run: bool
    sample_count: int
    min_samples: int
    clock_domain: str
    timing_valid: bool
    reason: str
    schema: str = HW_INDEPENDENT_TIMING_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HW_INDEPENDENT_TIMING_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_finite_nonneg(self.uninstrumented_p50_us, "uninstrumented_p50_us")
        _require_finite_nonneg(self.uninstrumented_p95_us, "uninstrumented_p95_us")
        if self.counter_run_us is not None:
            _require_finite_nonneg(self.counter_run_us, "counter_run_us")
        if type(self.shares_raw_run) is not bool or type(self.timing_valid) is not bool:
            raise ValueError("shares_raw_run and timing_valid must be booleans")
        if type(self.sample_count) is not int or self.sample_count < 0:
            raise ValueError("sample_count must be non-negative int")
        if type(self.min_samples) is not int or self.min_samples <= 0:
            raise ValueError("min_samples must be positive int")
        _require_nonempty(self.clock_domain, "clock_domain")
        _require_nonempty(self.reason, "reason")
        if self.shares_raw_run and self.timing_valid:
            raise ValueError("timing_valid cannot be True when shares_raw_run is True")


@dataclass(frozen=True, slots=True)
class ElfDisassemblyDiff:
    """Static proof that an ablated or specialized binary differs in generated instructions."""

    baseline_sha256: str
    candidate_sha256: str
    binaries_distinct: bool
    disassembly_available: bool
    baseline_instruction_count: int
    candidate_instruction_count: int
    changed_line_count: int
    detail: str = ""

    def __post_init__(self) -> None:
        _require_nonempty(self.baseline_sha256, "baseline_sha256")
        _require_nonempty(self.candidate_sha256, "candidate_sha256")
        if type(self.binaries_distinct) is not bool or type(self.disassembly_available) is not bool:
            raise ValueError("binaries_distinct and disassembly_available must be booleans")


@dataclass(frozen=True, slots=True)
class PipeAblationVerification:
    """Falsifiable verification result for one 5-PIPE hardware ablation pair."""

    variant_name: str
    dropped_pipe: str
    declared_droppable_pipes: tuple[str, ...]
    pipe_declared_droppable: bool
    elf_diff: ElfDisassemblyDiff
    target_counter_changed: bool
    downstream_preserved: bool
    downstream_initialized_verified: bool
    target_metrics_baseline: tuple[MetricValue, ...]
    target_metrics_ablated: tuple[MetricValue, ...]
    passed: bool
    failure_reasons: tuple[str, ...]
    schema: str = HW_PIPE_ABLATION_VERIFY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HW_PIPE_ABLATION_VERIFY_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_nonempty(self.variant_name, "variant_name")
        _require_nonempty(self.dropped_pipe, "dropped_pipe")
        if type(self.passed) is not bool:
            raise ValueError("passed must be a boolean")


@dataclass(frozen=True, slots=True)
class HardwarePathVerification:
    """Separates math correctness, static target generation, and runtime counter proof."""

    target_path: str
    math_parity_ok: bool
    static_evidence_ok: bool
    runtime_counter_ok: bool
    end_to_end_measured: bool
    verdict: HwPathVerdict
    required_counters: tuple[str, ...]
    observed_metrics: tuple[MetricValue, ...]
    static_findings: tuple[str, ...]
    timing_check: IndependentTimingCheck | None
    reason: str
    schema: str = HW_PATH_VERIFICATION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HW_PATH_VERIFICATION_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_nonempty(self.target_path, "target_path")
        if self.verdict not in _VALID_VERDICTS:
            raise ValueError(f"unsupported hardware path verdict: {self.verdict!r}")
        _require_nonempty(self.reason, "reason")
        if self.verdict == "verified" and not (
            self.math_parity_ok and self.static_evidence_ok and self.runtime_counter_ok
        ):
            raise ValueError(
                "verdict='verified' requires math_parity_ok, static_evidence_ok, and runtime_counter_ok"
            )


__all__ = (
    "HW_COUNTER_CAPTURE_SCHEMA",
    "HW_INDEPENDENT_TIMING_SCHEMA",
    "HW_PATH_VERIFICATION_SCHEMA",
    "HW_PIPE_ABLATION_VERIFY_SCHEMA",
    "HW_PROBE_CAPABILITIES_SCHEMA",
    "ElfDisassemblyDiff",
    "HardwarePathVerification",
    "HwCounterCaptureReport",
    "HwObservationCapabilities",
    "HwPathVerdict",
    "HwToolProbeResult",
    "IndependentTimingCheck",
    "NpuSmiUsageSnapshot",
    "PipeAblationVerification",
)
