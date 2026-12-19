# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-die distributed comm+compute microbench and alpha-beta decomposition harness.

Pure-Python analytical contracts and linear-regression/overlap decomposition stay
100% torch/torch_npu-free at import time. Real multi-rank HCCL execution lazily loads
torch and torch_npu only inside NPU worker entrypoints.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import statistics
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.kernel.target_kit.direct_elf_harness import _require_npu_runtime

_LOGGER = logging.getLogger(__name__)

CollectiveOp = Literal["allgather", "reduce_scatter", "allreduce", "alltoall"]
OverlapMode = Literal["independent_stream_potential", "ep_gathered_consumer"]

SUPPORTED_COLLECTIVE_OPS: tuple[CollectiveOp, ...] = (
    "allgather",
    "reduce_scatter",
    "allreduce",
    "alltoall",
)
SUPPORTED_OVERLAP_MODES: tuple[OverlapMode, ...] = (
    "independent_stream_potential",
    "ep_gathered_consumer",
)
_REDUCTION_COLLECTIVE_OPS: frozenset[CollectiveOp] = frozenset(("allreduce", "reduce_scatter"))

DEFAULT_ALLGATHER_ROW_THRESHOLD: int = 128
MIN_ALPHA_BETA_R_SQUARED: float = 0.75
MAX_FLAT_FLOOR_REL_RMSE: float = 0.03
MAX_FLAT_FLOOR_REL_SPAN: float = 0.05

# Maps normalized dtype name -> (torch tensor attr for HCCL wire payload, bytes per element, wire_transport_proxy).
# 1-byte FP8 payloads travel as int8 raw bytes on HCCL when native fp8 collectives are absent;
# wire_transport_proxy=True marks byte-width proxies so invalid integer reductions are rejected.
_DTYPE_WIRE_SPEC: dict[str, tuple[str, int, bool]] = {
    "bf16": ("bfloat16", 2, False),
    "bfloat16": ("bfloat16", 2, False),
    "fp16": ("float16", 2, False),
    "float16": ("float16", 2, False),
    "fp32": ("float32", 4, False),
    "float32": ("float32", 4, False),
    "int8": ("int8", 1, False),
    "uint8": ("uint8", 1, False),
    "fp8": ("int8", 1, True),
    "fp8_e4m3": ("int8", 1, True),
    "float8_e4m3fn": ("int8", 1, True),
    "fp8_e5m2": ("int8", 1, True),
    "float8_e5m2": ("int8", 1, True),
}

_FLOAT_COMPUTE_DTYPES: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
}


def _require_pos_int(name: str, value: int, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_pos_finite(name: str, value: float, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return val


_COLLECTIVE_OP_MAP: dict[str, CollectiveOp] = {
    "allgather": "allgather",
    "allreduce": "allreduce",
    "reduce_scatter": "reduce_scatter",
    "alltoall": "alltoall",
}


def _validate_collective_op(op: str) -> CollectiveOp:
    if not isinstance(op, str):
        raise ValueError(f"collective op must be a string, got {op!r}")
    normalized = op.strip().lower()
    if normalized not in _COLLECTIVE_OP_MAP:
        raise ValueError(
            f"unsupported collective op {op!r}; supported: {list(SUPPORTED_COLLECTIVE_OPS)}"
        )
    return _COLLECTIVE_OP_MAP[normalized]


_OVERLAP_MODE_MAP: dict[str, OverlapMode] = {
    "independent_stream_potential": "independent_stream_potential",
    "ep_gathered_consumer": "ep_gathered_consumer",
}


def _validate_overlap_mode(mode: str) -> OverlapMode:
    if not isinstance(mode, str):
        raise ValueError(f"overlap_mode must be a string, got {mode!r}")
    normalized = mode.strip().lower()
    if normalized not in _OVERLAP_MODE_MAP:
        raise ValueError(
            f"unsupported overlap_mode {mode!r}; supported: {list(SUPPORTED_OVERLAP_MODES)}"
        )
    return _OVERLAP_MODE_MAP[normalized]


def dtype_element_bytes(dtype: str) -> int:
    """Return byte width of a supported collective element dtype."""
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    key = dtype.strip().lower()
    if key not in _DTYPE_WIRE_SPEC:
        raise ValueError(f"unsupported dtype {dtype!r}; supported: {sorted(_DTYPE_WIRE_SPEC)}")
    return _DTYPE_WIRE_SPEC[key][1]


def is_wire_transport_proxy_dtype(dtype: str) -> bool:
    """Return True when a 1-byte FP8 dtype is carried over an int8 wire-transport proxy buffer."""
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    key = dtype.strip().lower()
    if key not in _DTYPE_WIRE_SPEC:
        raise ValueError(f"unsupported dtype {dtype!r}; supported: {sorted(_DTYPE_WIRE_SPEC)}")
    return _DTYPE_WIRE_SPEC[key][2]


def _validate_op_dtype_semantics(op: CollectiveOp, dtype: str) -> bool:
    """Validate op/dtype combination and return whether dtype uses a wire-transport proxy."""
    proxy = is_wire_transport_proxy_dtype(dtype)
    if proxy and op in _REDUCTION_COLLECTIVE_OPS:
        raise ValueError(
            f"collective op {op!r} is mathematically invalid for 1-byte FP8 wire-transport proxy "
            f"dtype {dtype!r} (int8 integer reduction over FP8 bit patterns is unsupported); "
            "use 'allgather' or 'alltoall' for byte-width wire transport proxies"
        )
    return proxy


def collective_busbw_factor(op: CollectiveOp, world_size: int) -> float:
    """Return the exact NCCL/HCCL bus-bandwidth scaling factor for an op and world size.

    - ``allgather`` / ``reduce_scatter`` / ``alltoall``: ``(W - 1) / W``
    - ``allreduce``: ``2 * (W - 1) / W``
    """
    validated_op = _validate_collective_op(op)
    ws = _require_pos_int("world_size", world_size, minimum=2)
    base = (ws - 1) / ws
    return 2.0 * base if validated_op == "allreduce" else base


def collective_payload_bytes_per_rank(
    op: CollectiveOp,
    world_size: int,
    rows_per_rank: int,
    hidden_dim: int,
    dtype: str,
) -> int:
    """Compute the canonical NCCL/HCCL per-rank logical buffer size in bytes.

    - ``allgather``: gathered output buffer per rank (``W * rows_per_rank * hidden_dim * B``),
      so physical wire bytes sent per rank are ``payload * (W - 1) / W = (W - 1) * local_bytes``.
    - ``reduce_scatter``: full pre-scatter input buffer per rank (``W * rows_per_rank * hidden_dim * B``).
    - ``alltoall`` / ``allreduce``: per-rank tensor buffer (``rows_per_rank * hidden_dim * B``).
    """
    validated_op = _validate_collective_op(op)
    ws = _require_pos_int("world_size", world_size, minimum=2)
    rows = _require_pos_int("rows_per_rank", rows_per_rank, minimum=1)
    hidden = _require_pos_int("hidden_dim", hidden_dim, minimum=1)
    elem_bytes = dtype_element_bytes(dtype)
    local_bytes = rows * hidden * elem_bytes
    if validated_op in ("allgather", "reduce_scatter"):
        return ws * local_bytes
    return local_bytes


@dataclass(frozen=True, slots=True)
class CollectivePoint:
    """Single measured collective operating point with algbw/busbw and rank-skew metrics."""

    op: CollectiveOp
    world_size: int
    payload_bytes_per_rank: int
    dtype: str
    worst_rank_us: float
    mean_rank_us: float
    algbw_gbps: float
    busbw_gbps: float
    wire_transport_proxy: bool = False

    def __post_init__(self) -> None:
        validated_op = _validate_collective_op(self.op)
        _require_pos_int("world_size", self.world_size, minimum=2)
        _require_pos_int("payload_bytes_per_rank", self.payload_bytes_per_rank, minimum=1)
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError(f"dtype must be a non-empty string, got {self.dtype!r}")
        if type(self.wire_transport_proxy) is not bool:
            raise ValueError(f"wire_transport_proxy must be a bool, got {self.wire_transport_proxy!r}")
        if self.wire_transport_proxy and validated_op in _REDUCTION_COLLECTIVE_OPS:
            raise ValueError(
                f"collective op {validated_op!r} is invalid on wire-transport proxy dtype {self.dtype!r}"
            )
        worst = _require_pos_finite("worst_rank_us", self.worst_rank_us)
        mean = _require_pos_finite("mean_rank_us", self.mean_rank_us)
        if worst + 1e-6 < mean:
            raise ValueError(
                f"worst_rank_us ({worst}) cannot be smaller than mean_rank_us ({mean})"
            )
        _require_pos_finite("algbw_gbps", self.algbw_gbps)
        _require_pos_finite("busbw_gbps", self.busbw_gbps)

    @property
    def bus_bytes_per_rank(self) -> float:
        """Actual wire-level bytes transmitted per rank for this collective."""
        return float(self.payload_bytes_per_rank) * collective_busbw_factor(self.op, self.world_size)

    @property
    def rank_skew_ratio(self) -> float:
        """Ratio of worst-rank to mean-rank latency (1.0 = zero skew)."""
        return self.worst_rank_us / self.mean_rank_us

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_collective_point(
    *,
    op: CollectiveOp,
    world_size: int,
    payload_bytes_per_rank: int,
    dtype: str,
    rank_times_us: Sequence[float] | None = None,
    worst_rank_us: float | None = None,
    mean_rank_us: float | None = None,
) -> CollectivePoint:
    """Construct a CollectivePoint with canonical NCCL/HCCL algbw and busbw calculations."""
    validated_op = _validate_collective_op(op)
    ws = _require_pos_int("world_size", world_size, minimum=2)
    payload = _require_pos_int("payload_bytes_per_rank", payload_bytes_per_rank, minimum=1)
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    norm_dtype = dtype.strip().lower()
    wire_transport_proxy = (
        _validate_op_dtype_semantics(validated_op, norm_dtype)
        if norm_dtype in _DTYPE_WIRE_SPEC
        else False
    )

    if rank_times_us is not None:
        if len(rank_times_us) != ws:
            raise ValueError(
                f"rank_times_us length ({len(rank_times_us)}) must equal world_size ({ws})"
            )
        validated_times = [_require_pos_finite("rank_time_us", t) for t in rank_times_us]
        resolved_worst = max(validated_times)
        resolved_mean = sum(validated_times) / len(validated_times)
    else:
        if worst_rank_us is None:
            raise ValueError("provide either rank_times_us or worst_rank_us")
        resolved_worst = _require_pos_finite("worst_rank_us", worst_rank_us)
        resolved_mean = (
            resolved_worst
            if mean_rank_us is None
            else _require_pos_finite("mean_rank_us", mean_rank_us)
        )

    # Decimal GB/s: bytes / (us * 1e-6 s) / 1e9 = bytes / (us * 1e3).
    algbw_gbps = payload / (resolved_worst * 1e3)
    busbw_gbps = algbw_gbps * collective_busbw_factor(validated_op, ws)
    return CollectivePoint(
        op=validated_op,
        world_size=ws,
        payload_bytes_per_rank=payload,
        dtype=norm_dtype,
        worst_rank_us=resolved_worst,
        mean_rank_us=resolved_mean,
        algbw_gbps=algbw_gbps,
        busbw_gbps=busbw_gbps,
        wire_transport_proxy=wire_transport_proxy,
    )


@dataclass(frozen=True, slots=True)
class AlphaBetaFit:
    """Linear alpha-beta collective model fit: t(B_bus) = fixed_launch_us + B_bus / effective_busbw."""

    op: str
    world_size: int
    fixed_launch_us: float
    effective_busbw_gbps: float
    r_squared: float
    regime_hint: str

    def __post_init__(self) -> None:
        _validate_collective_op(self.op)
        _require_pos_int("world_size", self.world_size, minimum=2)
        _require_pos_finite("fixed_launch_us", self.fixed_launch_us, allow_zero=True)
        _require_pos_finite("effective_busbw_gbps", self.effective_busbw_gbps, allow_zero=True)
        r2 = _require_pos_finite("r_squared", self.r_squared, allow_zero=True)
        if r2 > 1.0 + 1e-9:
            raise ValueError(f"r_squared must be in [0, 1], got {self.r_squared!r}")
        if not isinstance(self.regime_hint, str) or not self.regime_hint.strip():
            raise ValueError("regime_hint must be a non-empty string")

    @property
    def crossover_bus_bytes(self) -> float | None:
        """Bus payload size (bytes) where transfer time equals fixed launch latency."""
        if self.effective_busbw_gbps <= 0.0:
            return None
        return self.fixed_launch_us * self.effective_busbw_gbps * 1e3

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def fit_collective_alpha_beta(points: Sequence[CollectivePoint]) -> AlphaBetaFit:
    """Fit t(B_bus) = alpha_launch_us + (B_bus / 1e3) / effective_busbw_gbps via non-negative OLS.

    Distinguishes AICPU launch-bound collectives (fixed alpha dominates across swept sizes),
    link bandwidth-bound collectives (transfer slope dominates), and mixed crossover sweeps.
    """
    if len(points) < 2:
        raise ValueError("fit_collective_alpha_beta requires at least 2 CollectivePoint entries")

    ops = {p.op for p in points}
    if len(ops) != 1:
        raise ValueError(f"all points must share a single op, got {sorted(ops)}")
    world_sizes = {p.world_size for p in points}
    if len(world_sizes) != 1:
        raise ValueError(f"all points must share a single world_size, got {sorted(world_sizes)}")

    op = points[0].op
    world_size = points[0].world_size

    # x_i = B_bus / 1e3 so slope m = us / (B_bus / 1e3) = 1 / beta_gbps.
    xs = [p.bus_bytes_per_rank / 1e3 for p in points]
    ys = [p.worst_rank_us for p in points]

    n = len(xs)
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    s_xx = sum((x - x_bar) ** 2 for x in xs)
    if s_xx <= 0.0:
        raise ValueError("fit_collective_alpha_beta requires at least two distinct payload sizes")
    s_xy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys, strict=True))
    slope = s_xy / s_xx
    intercept = y_bar - slope * x_bar

    # Enforce physical non-negativity (alpha >= 0, slope >= 0) via exact 2-var NNLS boundary check.
    if slope <= 0.0:
        alpha = max(0.0, y_bar)
        effective_busbw_gbps = 0.0
        preds = [alpha for _ in xs]
    elif intercept < 0.0:
        alpha = 0.0
        slope = sum(x * y for x, y in zip(xs, ys, strict=True)) / sum(x * x for x in xs)
        effective_busbw_gbps = 1.0 / slope if slope > 0.0 else 0.0
        preds = [slope * x for x in xs]
    else:
        alpha = intercept
        effective_busbw_gbps = 1.0 / slope
        preds = [alpha + slope * x for x in xs]

    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    ss_res = sum((y - y_hat) ** 2 for y, y_hat in zip(ys, preds, strict=True))
    if ss_tot <= 1e-15:
        r_squared = 1.0 if ss_res <= 1e-15 else 0.0
    else:
        r_squared = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))

    max_payload_point = max(points, key=lambda p: p.bus_bytes_per_rank)
    median_y = float(statistics.median(ys))
    max_payload_launch_share = alpha / max_payload_point.worst_rank_us
    median_launch_share = alpha / median_y

    if effective_busbw_gbps <= 0.0:
        rel_rmse = math.sqrt(ss_res / n) / y_bar
        rel_span = (max(ys) - min(ys)) / y_bar
        if rel_rmse <= MAX_FLAT_FLOOR_REL_RMSE and rel_span <= MAX_FLAT_FLOOR_REL_SPAN:
            regime_hint = "AICPU_LAUNCH_BOUND"
        else:
            regime_hint = "INSUFFICIENT_FIT_QUALITY"
    elif r_squared < MIN_ALPHA_BETA_R_SQUARED:
        regime_hint = "INSUFFICIENT_FIT_QUALITY"
    elif max_payload_launch_share >= 0.50:
        regime_hint = "AICPU_LAUNCH_BOUND"
    elif median_launch_share <= 0.35 and max_payload_launch_share <= 0.25:
        regime_hint = "LINK_BANDWIDTH_BOUND"
    else:
        regime_hint = "MIXED_LAUNCH_AND_BANDWIDTH"

    return AlphaBetaFit(
        op=op,
        world_size=world_size,
        fixed_launch_us=alpha,
        effective_busbw_gbps=effective_busbw_gbps,
        r_squared=r_squared,
        regime_hint=regime_hint,
    )


@dataclass(frozen=True, slots=True)
class PreQuantComparison:
    """Matched-shape comparison between higher-precision (e.g. BF16) and quantized (e.g. INT8/FP8) wire payloads."""

    op: CollectiveOp
    world_size: int
    baseline_dtype: str
    quantized_dtype: str
    baseline_payload_bytes: int
    quantized_payload_bytes: int
    baseline_us: float
    quantized_us: float
    speedup_x: float
    latency_saved_us: float
    payload_reduction_x: float
    quant_overhead_us: float = 0.0
    effective_quantized_us: float = 0.0
    wire_transport_proxy: bool = False

    def __post_init__(self) -> None:
        if self.effective_quantized_us == 0.0:
            object.__setattr__(self, "effective_quantized_us", self.quantized_us + self.quant_overhead_us)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compare_pre_comm_quantization(
    points: Sequence[CollectivePoint],
    *,
    baseline_dtype: str = "bf16",
    quantized_dtype: str = "int8",
    quant_overhead_us: float = 0.0,
) -> tuple[PreQuantComparison, ...]:
    """Pair matched element-count points across two dtypes, optionally accounting for quant_overhead_us."""
    base_key = baseline_dtype.strip().lower()
    quant_key = quantized_dtype.strip().lower()
    base_eb = dtype_element_bytes(base_key)
    quant_eb = dtype_element_bytes(quant_key)
    overhead_us = _require_pos_finite("quant_overhead_us", quant_overhead_us, allow_zero=True)
    is_proxy = is_wire_transport_proxy_dtype(base_key) or is_wire_transport_proxy_dtype(quant_key)

    base_map: dict[tuple[CollectiveOp, int, int], CollectivePoint] = {}
    quant_map: dict[tuple[CollectiveOp, int, int], CollectivePoint] = {}
    for pt in points:
        pt_dtype = pt.dtype.strip().lower()
        if pt_dtype == base_key and pt.payload_bytes_per_rank % base_eb == 0:
            elems = pt.payload_bytes_per_rank // base_eb
            base_map[(pt.op, pt.world_size, elems)] = pt
        elif pt_dtype == quant_key and pt.payload_bytes_per_rank % quant_eb == 0:
            elems = pt.payload_bytes_per_rank // quant_eb
            quant_map[(pt.op, pt.world_size, elems)] = pt

    comparisons: list[PreQuantComparison] = []
    for key in sorted(base_map.keys() & quant_map.keys()):
        bp = base_map[key]
        qp = quant_map[key]
        effective_quant_us = qp.worst_rank_us + overhead_us
        comparisons.append(
            PreQuantComparison(
                op=bp.op,
                world_size=bp.world_size,
                baseline_dtype=base_key,
                quantized_dtype=quant_key,
                baseline_payload_bytes=bp.payload_bytes_per_rank,
                quantized_payload_bytes=qp.payload_bytes_per_rank,
                baseline_us=bp.worst_rank_us,
                quantized_us=qp.worst_rank_us,
                speedup_x=bp.worst_rank_us / effective_quant_us,
                latency_saved_us=bp.worst_rank_us - effective_quant_us,
                payload_reduction_x=bp.payload_bytes_per_rank / qp.payload_bytes_per_rank,
                quant_overhead_us=overhead_us,
                effective_quantized_us=effective_quant_us,
                wire_transport_proxy=is_proxy or bp.wire_transport_proxy or qp.wire_transport_proxy,
            )
        )
    return tuple(comparisons)


@dataclass(frozen=True, slots=True)
class CommComputeDecomposition:
    """Dual-stream comm||compute overlap decomposition and actionable bottleneck diagnosis."""

    world_size: int
    rows_per_rank: int
    hidden_dim: int
    isolated_comm_us: float
    isolated_compute_us: float
    overlapped_us: float
    comm_phase_share: float
    overlap_ratio: float
    raw_overlap_ratio: float
    exposed_comm_us: float
    row_amplification_factor: float
    diagnosis: str
    suggested_action: str
    timing_anomaly: bool = False
    timing_anomaly_reason: str | None = None
    overlap_mode: OverlapMode = "independent_stream_potential"
    compute_rows: int = 1

    def __post_init__(self) -> None:
        _require_pos_int("world_size", self.world_size, minimum=2)
        _require_pos_int("rows_per_rank", self.rows_per_rank, minimum=1)
        _require_pos_int("hidden_dim", self.hidden_dim, minimum=1)
        _require_pos_finite("isolated_comm_us", self.isolated_comm_us)
        _require_pos_finite("isolated_compute_us", self.isolated_compute_us)
        _require_pos_finite("overlapped_us", self.overlapped_us)
        share = _require_pos_finite("comm_phase_share", self.comm_phase_share, allow_zero=True)
        if share > 1.0 + 1e-9:
            raise ValueError(f"comm_phase_share must be in [0, 1], got {self.comm_phase_share!r}")
        ratio = _require_pos_finite("overlap_ratio", self.overlap_ratio, allow_zero=True)
        if ratio > 1.0 + 1e-9:
            raise ValueError(f"overlap_ratio must be in [0, 1], got {self.overlap_ratio!r}")
        if isinstance(self.raw_overlap_ratio, bool) or not isinstance(self.raw_overlap_ratio, (int, float)) or not math.isfinite(float(self.raw_overlap_ratio)):
            raise ValueError(f"raw_overlap_ratio must be finite, got {self.raw_overlap_ratio!r}")
        _require_pos_finite("exposed_comm_us", self.exposed_comm_us, allow_zero=True)
        amp = _require_pos_finite("row_amplification_factor", self.row_amplification_factor)
        if amp < 1.0 - 1e-9:
            raise ValueError(
                f"row_amplification_factor must be >= 1.0, got {self.row_amplification_factor!r}"
            )
        if not isinstance(self.diagnosis, str) or not self.diagnosis.strip():
            raise ValueError("diagnosis must be a non-empty string")
        if not isinstance(self.suggested_action, str) or not self.suggested_action.strip():
            raise ValueError("suggested_action must be a non-empty string")
        if type(self.timing_anomaly) is not bool:
            raise ValueError(f"timing_anomaly must be a bool, got {self.timing_anomaly!r}")
        if self.timing_anomaly_reason is not None and (
            type(self.timing_anomaly_reason) is not str or not self.timing_anomaly_reason.strip()
        ):
            raise ValueError("timing_anomaly_reason must be None or a non-empty string")
        _validate_overlap_mode(self.overlap_mode)
        _require_pos_int("compute_rows", self.compute_rows, minimum=1)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def decompose_comm_compute(
    *,
    world_size: int,
    rows_per_rank: int,
    hidden_dim: int,
    isolated_comm_us: float,
    isolated_compute_us: float,
    overlapped_us: float,
    collective_op: CollectiveOp = "allgather",
    dtype: str = "bf16",
    fixed_launch_us: float | None = None,
    row_amplification_factor: float | None = None,
    allgather_row_threshold: int = DEFAULT_ALLGATHER_ROW_THRESHOLD,
    overlap_mode: OverlapMode = "independent_stream_potential",
    compute_rows: int | None = None,
) -> CommComputeDecomposition:
    """Decompose isolated comm, isolated compute, and overlapped comm||compute latency into a diagnosis."""
    ws = _require_pos_int("world_size", world_size, minimum=2)
    rows = _require_pos_int("rows_per_rank", rows_per_rank, minimum=1)
    hidden = _require_pos_int("hidden_dim", hidden_dim, minimum=1)
    comm_us = _require_pos_finite("isolated_comm_us", isolated_comm_us)
    comp_us = _require_pos_finite("isolated_compute_us", isolated_compute_us)
    ovl_us = _require_pos_finite("overlapped_us", overlapped_us)
    op = _validate_collective_op(collective_op)
    elem_bytes = dtype_element_bytes(dtype)
    threshold = _require_pos_int("allgather_row_threshold", allgather_row_threshold, minimum=1)
    validated_mode = _validate_overlap_mode(overlap_mode)
    if compute_rows is not None:
        resolved_compute_rows = _require_pos_int("compute_rows", compute_rows, minimum=1)
    elif validated_mode == "ep_gathered_consumer":
        resolved_compute_rows = ws * rows
    else:
        resolved_compute_rows = rows

    launch_us = (
        None
        if fixed_launch_us is None
        else _require_pos_finite("fixed_launch_us", fixed_launch_us, allow_zero=True)
    )
    if row_amplification_factor is not None:
        amp = _require_pos_finite("row_amplification_factor", row_amplification_factor)
        if amp < 1.0:
            raise ValueError(f"row_amplification_factor must be >= 1.0, got {amp!r}")
    elif op in ("allgather", "reduce_scatter"):
        amp = float(ws)
    else:
        amp = 1.0

    comm_phase_share = comm_us / (comm_us + comp_us)
    min_phase_us = min(comm_us, comp_us)
    raw_overlap = (comm_us + comp_us - ovl_us) / min_phase_us
    overlap_ratio = max(0.0, min(1.0, raw_overlap))
    exposed_comm_us = max(0.0, ovl_us - comp_us)

    anomaly_reasons: list[str] = []
    if ovl_us < min_phase_us * 0.90:
        anomaly_reasons.append(
            f"overlapped_us ({ovl_us:.2f}) < 0.90 * min(comm, comp) ({min_phase_us * 0.90:.2f})"
        )
    if raw_overlap > 1.10:
        anomaly_reasons.append(f"raw_overlap_ratio ({raw_overlap:.3f}) > 1.10")
    timing_anomaly = bool(anomaly_reasons)
    timing_anomaly_reason = "; ".join(anomaly_reasons) if anomaly_reasons else None

    if timing_anomaly:
        diagnosis = "ANOMALOUS_OVERLAP_TIMING_RECHECK_MEASUREMENT"
        suggested_action = (
            f"Physically anomalous overlap timing ({timing_anomaly_reason}); "
            "recheck stream synchronization, warmup, and clock stability before acting on overlap."
        )
    elif op == "allgather" and amp >= 2.0 and rows > threshold and (exposed_comm_us > 0.0 or comm_phase_share >= 0.20):
        diagnosis = "ALLGATHER_ROW_AMPLIFICATION_TRY_PREQUANT_OR_ALLTOALL"
        quant_note = (
            "Quantize activations from 2-byte to FP8/INT8 before communication (2x smaller payload) and "
            if elem_bytes >= 2
            else ""
        )
        suggested_action = (
            f"AllGather amplifies {rows} -> {int(round(rows * amp))} rows ({amp:.1f}x) above threshold "
            f"{threshold}. {quant_note}replace AllGather+ReduceScatter fallback with ragged AllToAll or MC2 fused dispatch."
        )
    elif launch_us is not None and launch_us >= 0.50 * comm_us and exposed_comm_us > 0.0:
        diagnosis = "AICPU_LAUNCH_BOUND_FUSE_COLLECTIVE"
        suggested_action = (
            f"Fixed AICPU/HCCL launch overhead ({launch_us:.1f} us = {100.0 * launch_us / comm_us:.0f}% of comm) "
            "dominates collective latency; fuse collective launch via MC2 / ACLGraph or coalesce small collectives."
        )
    elif overlap_ratio < 0.50 and exposed_comm_us > 0.10 * ovl_us:
        diagnosis = "POOR_COMM_COMPUTE_OVERLAP"
        suggested_action = (
            f"Dual-stream overlap ratio is only {overlap_ratio:.2f} with {exposed_comm_us:.1f} us exposed comm; "
            "decouple HCCL and Cube stream dependencies, remove host barriers, and pipeline micro-batches."
        )
    elif comm_phase_share >= 0.35 and exposed_comm_us > 0.0:
        diagnosis = "LINK_BANDWIDTH_BOUND_QUANTIZE_PAYLOAD"
        suggested_action = (
            f"Comm accounts for {100.0 * comm_phase_share:.1f}% of un-overlapped step with {exposed_comm_us:.1f} us "
            "still exposed; quantize wire payload to FP8/INT8 or reduce communicated hidden/token volume."
        )
    else:
        diagnosis = "COMPUTE_BOUND_COMM_WELL_HIDDEN"
        suggested_action = (
            f"Communication is well hidden (overlap={overlap_ratio:.2f}, exposed={exposed_comm_us:.1f} us); "
            "prioritize local Cube/Vector compute optimization."
        )

    return CommComputeDecomposition(
        world_size=ws,
        rows_per_rank=rows,
        hidden_dim=hidden,
        isolated_comm_us=comm_us,
        isolated_compute_us=comp_us,
        overlapped_us=ovl_us,
        comm_phase_share=comm_phase_share,
        overlap_ratio=overlap_ratio,
        raw_overlap_ratio=raw_overlap,
        exposed_comm_us=exposed_comm_us,
        row_amplification_factor=amp,
        diagnosis=diagnosis,
        suggested_action=suggested_action,
        timing_anomaly=timing_anomaly,
        timing_anomaly_reason=timing_anomaly_reason,
        overlap_mode=validated_mode,
        compute_rows=resolved_compute_rows,
    )


@dataclass(frozen=True, slots=True)
class CollectiveSweepResult:
    """Full multi-rank collective sweep result including alpha-beta fits and pre-quant comparisons."""

    world_size: int
    hidden_dim: int
    rows_list: tuple[int, ...]
    ops: tuple[CollectiveOp, ...]
    dtypes: tuple[str, ...]
    points: tuple[CollectivePoint, ...]
    alpha_beta_fits: tuple[AlphaBetaFit, ...]
    per_dtype_fits: tuple[tuple[str, AlphaBetaFit], ...]
    quant_comparisons: tuple[PreQuantComparison, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "world_size": self.world_size,
            "hidden_dim": self.hidden_dim,
            "rows_list": list(self.rows_list),
            "ops": list(self.ops),
            "dtypes": list(self.dtypes),
            "points": [p.to_dict() for p in self.points],
            "alpha_beta_fits": [f.to_dict() for f in self.alpha_beta_fits],
            "per_dtype_fits": [
                {"dtype": dt, **fit.to_dict()} for dt, fit in self.per_dtype_fits
            ],
            "quant_comparisons": [c.to_dict() for c in self.quant_comparisons],
        }


def select_alpha_beta_fit(
    sweep: CollectiveSweepResult,
    op: CollectiveOp,
    dtype: str,
) -> AlphaBetaFit | None:
    """Select the exact per-dtype AlphaBetaFit matching (op, dtype); never falls back to pooled fits."""
    validated_op = _validate_collective_op(op)
    norm_dtype = dtype.strip().lower()
    for fit_dtype, fit in sweep.per_dtype_fits:
        if fit.op == validated_op and fit_dtype.strip().lower() == norm_dtype:
            return fit
    return None


# ---------------------------------------------------------------------------
# Multi-rank Ascend NPU (torch.distributed / hccl) runtime helpers
# ---------------------------------------------------------------------------


def _resolve_init_method(master_port: int | None, tmpdir: str | Path) -> tuple[str, int | None]:
    """Build a unique local file:// rendezvous store by default, or explicit tcp:// when master_port is set."""
    if master_port is None:
        store_path = Path(tmpdir) / "hccl_rendezvous.store"
        return f"file://{store_path}", None
    if type(master_port) is not int or not (1 <= master_port <= 65535):
        raise ValueError(f"master_port must be an integer in 1..65535, got {master_port!r}")
    return f"tcp://127.0.0.1:{master_port}", master_port


def _terminate_and_join_processes(processes: Sequence[Any], *, grace_s: float = 2.0) -> None:
    """Terminate, kill if needed, and join all child worker processes without leaving orphans."""
    for proc in processes:
        if proc.is_alive():
            try:
                proc.terminate()
            except TimeoutError:
                raise
            except OSError as exc:
                _LOGGER.warning("worker process %s terminate skipped: %s", proc.pid, exc)
    grace_deadline = time.monotonic() + max(0.0, grace_s)
    for proc in processes:
        remaining = max(0.0, grace_deadline - time.monotonic())
        proc.join(timeout=remaining)
    for proc in processes:
        if proc.is_alive():
            try:
                proc.kill()
            except TimeoutError:
                raise
            except OSError as exc:
                _LOGGER.warning("worker process %s kill skipped: %s", proc.pid, exc)
    for proc in processes:
        proc.join(timeout=5.0)


def _join_spawn_context_with_deadline(
    ctx: Any,
    *,
    timeout_s: float,
    label: str,
    poll_interval_s: float = 0.5,
) -> None:
    """Poll a non-blocking mp.spawn ProcessContext under a parent wall-clock deadline and reap on failure."""
    deadline = time.monotonic() + float(timeout_s)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"{label} exceeded parent wall-clock deadline ({timeout_s}s); terminating worker ranks"
                )
            wait_s = min(poll_interval_s, remaining)
            if ctx.join(timeout=wait_s):
                return
    except BaseException:
        _terminate_and_join_processes(ctx.processes)
        raise


def _torch_dtype_by_name(torch_mod: Any, attr: str) -> Any:
    dtype_table: dict[str, Any] = {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
        "int8": torch_mod.int8,
        "uint8": torch_mod.uint8,
    }
    if attr not in dtype_table:
        raise ValueError(f"unsupported torch dtype attribute {attr!r}")
    return dtype_table[attr]


def _resolve_wire_dtype(torch_mod: Any, dtype_name: str) -> tuple[Any, int, bool]:
    key = dtype_name.strip().lower()
    if key not in _DTYPE_WIRE_SPEC:
        raise ValueError(f"unsupported dtype {dtype_name!r}")
    attr, elem_bytes, is_proxy = _DTYPE_WIRE_SPEC[key]
    return _torch_dtype_by_name(torch_mod, attr), elem_bytes, is_proxy


def _resolve_compute_dtype(torch_mod: Any, dtype_name: str) -> Any:
    key = dtype_name.strip().lower()
    if key in _FLOAT_COMPUTE_DTYPES:
        return _torch_dtype_by_name(torch_mod, _FLOAT_COMPUTE_DTYPES[key])
    # 1-byte quantized wire payloads pair with BF16 Cube matmul in dual-stream overlap benchmarks.
    return torch_mod.bfloat16


def _init_hccl_rank(
    rank: int,
    world_size: int,
    init_method: str,
    master_port: int | None,
    timeout_s: int,
) -> tuple[Any, Any]:
    """Lazily initialize torch_npu and HCCL process group for a spawned worker rank."""
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    if master_port is not None:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)

    torch_mod, _torch_npu = _require_npu_runtime()
    device_count = int(torch_mod.npu.device_count())
    if device_count < world_size:
        raise RuntimeError(
            f"world_size={world_size} requires at least {world_size} visible Ascend NPU dies, "
            f"but torch.npu.device_count()={device_count} "
            f"(ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '<unset>')!r})"
        )

    torch_mod.npu.set_device(rank)
    dist = torch_mod.distributed
    dist.init_process_group(
        backend="hccl",
        init_method=init_method,
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=timeout_s),
    )
    return torch_mod, dist


def _gather_rank_scalar_us(torch_mod: Any, dist: Any, rank: int, world_size: int, value_us: float) -> list[float]:
    """Gather one scalar microsecond measurement from every rank via HCCL."""
    local = torch_mod.tensor([float(value_us)], device=f"npu:{rank}", dtype=torch_mod.float32)
    gathered = torch_mod.empty((world_size,), device=f"npu:{rank}", dtype=torch_mod.float32)
    dist.all_gather_into_tensor(gathered, local)
    torch_mod.npu.synchronize()
    return [float(v) for v in gathered.cpu().tolist()]


# Public reusable HCCL rendezvous, deadline-join, and dtype helpers shared by target_kit/comm_fusion_bench.py.
resolve_hccl_init_method = _resolve_init_method
terminate_and_join_processes = _terminate_and_join_processes
join_spawn_context_with_deadline = _join_spawn_context_with_deadline
resolve_wire_dtype = _resolve_wire_dtype
resolve_compute_dtype = _resolve_compute_dtype
init_hccl_rank = _init_hccl_rank
gather_rank_scalar_us = _gather_rank_scalar_us


def _rank_fill_value(torch_mod: Any, tdtype: Any, rank: int) -> int | float:
    if tdtype in (torch_mod.int8, torch_mod.uint8):
        return (rank % 7) + 1
    return 0.01 * (rank + 1)


def _allocate_collective_buffers(
    torch_mod: Any,
    op: CollectiveOp,
    rank: int,
    world_size: int,
    rows_per_rank: int,
    hidden_dim: int,
    tdtype: Any,
) -> tuple[Any, Any]:
    """Allocate NPU send/recv tensors for one collective op on the specified rank."""
    dev = f"npu:{rank}"
    fill_val = _rank_fill_value(torch_mod, tdtype, rank)
    if op == "allgather":
        send = torch_mod.empty((rows_per_rank, hidden_dim), device=dev, dtype=tdtype)
        send.fill_(fill_val)
        recv = torch_mod.empty((world_size * rows_per_rank, hidden_dim), device=dev, dtype=tdtype)
        return send, recv
    if op == "reduce_scatter":
        send = torch_mod.empty((world_size * rows_per_rank, hidden_dim), device=dev, dtype=tdtype)
        send.fill_(1)
        recv = torch_mod.empty((rows_per_rank, hidden_dim), device=dev, dtype=tdtype)
        return send, recv
    if op == "allreduce":
        buf = torch_mod.empty((rows_per_rank, hidden_dim), device=dev, dtype=tdtype)
        buf.fill_(1)
        return buf, buf
    # alltoall: split per-rank buffer evenly across world_size ranks.
    total_elems = rows_per_rank * hidden_dim
    if total_elems % world_size != 0:
        raise ValueError(
            f"alltoall requires rows_per_rank * hidden_dim ({total_elems}) divisible by world_size ({world_size})"
        )
    if rows_per_rank % world_size == 0:
        shape: tuple[int, ...] = (rows_per_rank, hidden_dim)
    else:
        shape = (world_size, total_elems // world_size)
    send = torch_mod.empty(shape, device=dev, dtype=tdtype)
    send.fill_(fill_val)
    recv = torch_mod.empty(shape, device=dev, dtype=tdtype)
    return send, recv


def _launch_collective(dist: Any, op: CollectiveOp, send: Any, recv: Any) -> None:
    if op == "allgather":
        dist.all_gather_into_tensor(recv, send)
    elif op == "reduce_scatter":
        dist.reduce_scatter_tensor(recv, send)
    elif op == "allreduce":
        dist.all_reduce(send)
    else:
        dist.all_to_all_single(recv, send)


def _sweep_worker(
    rank: int,
    world_size: int,
    ops: tuple[CollectiveOp, ...],
    rows_list: tuple[int, ...],
    hidden_dim: int,
    dtypes: tuple[str, ...],
    warmup: int,
    iters: int,
    init_method: str,
    master_port: int | None,
    timeout_s: int,
    result_file: str,
) -> None:
    torch_mod, dist = _init_hccl_rank(rank, world_size, init_method, master_port, timeout_s)
    records: list[dict[str, object]] = []
    try:
        for dtype_name in dtypes:
            tdtype, _elem_bytes, _is_proxy = _resolve_wire_dtype(torch_mod, dtype_name)
            for op in ops:
                _validate_op_dtype_semantics(op, dtype_name)
                for rows in rows_list:
                    send, recv = _allocate_collective_buffers(
                        torch_mod, op, rank, world_size, rows, hidden_dim, tdtype
                    )
                    try:
                        torch_mod.npu.synchronize()
                        dist.barrier()
                        for _ in range(warmup):
                            _launch_collective(dist, op, send, recv)
                        torch_mod.npu.synchronize()

                        # Device-aligned burst trials: 2 un-timed pre-align collectives synchronize
                        # ranks on the HCCS wire immediately before start_ev without CPU wake skew.
                        trials = 5
                        pre_align = 2
                        samples_us: list[float] = []
                        for _ in range(trials):
                            for _ in range(pre_align):
                                _launch_collective(dist, op, send, recv)
                            start_ev = torch_mod.npu.Event(enable_timing=True)
                            end_ev = torch_mod.npu.Event(enable_timing=True)
                            start_ev.record()
                            for _ in range(iters):
                                _launch_collective(dist, op, send, recv)
                            end_ev.record()
                            end_ev.synchronize()
                            samples_us.append(float(start_ev.elapsed_time(end_ev)) * 1000.0 / iters)

                        rank_median = float(statistics.median(samples_us))
                        all_rank_medians = _gather_rank_scalar_us(
                            torch_mod, dist, rank, world_size, rank_median
                        )
                        if rank == 0:
                            payload_bytes = collective_payload_bytes_per_rank(
                                op, world_size, rows, hidden_dim, dtype_name
                            )
                            records.append(
                                {
                                    "op": op,
                                    "world_size": world_size,
                                    "rows_per_rank": rows,
                                    "hidden_dim": hidden_dim,
                                    "payload_bytes_per_rank": payload_bytes,
                                    "dtype": dtype_name,
                                    "rank_times_us": all_rank_medians,
                                }
                            )
                    finally:
                        del send, recv
                        torch_mod.npu.empty_cache()

        dist.barrier()
        if rank == 0:
            out_path = Path(result_file)
            tmp_path = out_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps({"records": records}), encoding="utf-8")
            tmp_path.replace(out_path)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        torch_mod.npu.empty_cache()


def _overlap_worker(
    rank: int,
    world_size: int,
    rows_per_rank: int,
    hidden_dim: int,
    ffn_dim: int,
    dtype_name: str,
    collective_op: CollectiveOp,
    overlap_mode: OverlapMode,
    warmup: int,
    iters: int,
    init_method: str,
    master_port: int | None,
    timeout_s: int,
    result_file: str,
) -> None:
    torch_mod, dist = _init_hccl_rank(rank, world_size, init_method, master_port, timeout_s)
    try:
        _validate_op_dtype_semantics(collective_op, dtype_name)
        comm_tdtype, _elem_bytes, _is_proxy = _resolve_wire_dtype(torch_mod, dtype_name)
        comp_tdtype = _resolve_compute_dtype(torch_mod, dtype_name)
        dev = f"npu:{rank}"
        consume_gathered = overlap_mode == "ep_gathered_consumer"
        compute_rows = world_size * rows_per_rank if consume_gathered else rows_per_rank

        send, recv = _allocate_collective_buffers(
            torch_mod, collective_op, rank, world_size, rows_per_rank, hidden_dim, comm_tdtype
        )
        recv_alt = torch_mod.empty_like(recv) if consume_gathered else None
        mat_x = (
            None
            if consume_gathered
            else torch_mod.empty((rows_per_rank, hidden_dim), device=dev, dtype=comp_tdtype)
        )
        if mat_x is not None:
            mat_x.fill_(0.01)
        mat_w = torch_mod.empty((hidden_dim, ffn_dim), device=dev, dtype=comp_tdtype)
        mat_w.fill_(0.01)
        mat_out = torch_mod.empty((compute_rows, ffn_dim), device=dev, dtype=comp_tdtype)

        comm_stream = torch_mod.npu.Stream()
        compute_stream = torch_mod.npu.Stream()
        join_stream = torch_mod.npu.current_stream()

        def _run_consumer_matmul(buf: Any) -> None:
            src = buf if comm_tdtype == comp_tdtype else buf.to(comp_tdtype)
            torch_mod.matmul(src, mat_w, out=mat_out)

        def _measure_isolated_comm(burst: int) -> float:
            with torch_mod.npu.stream(comm_stream):
                for _ in range(2):
                    _launch_collective(dist, collective_op, send, recv)
            s_ev = torch_mod.npu.Event(enable_timing=True)
            e_ev = torch_mod.npu.Event(enable_timing=True)
            s_ev.record(comm_stream)
            with torch_mod.npu.stream(comm_stream):
                for _ in range(burst):
                    _launch_collective(dist, collective_op, send, recv)
            e_ev.record(comm_stream)
            e_ev.synchronize()
            return float(s_ev.elapsed_time(e_ev)) * 1000.0 / burst

        def _measure_isolated_compute(burst: int) -> float:
            with torch_mod.npu.stream(compute_stream):
                for _ in range(2):
                    if consume_gathered:
                        _run_consumer_matmul(recv)
                    else:
                        torch_mod.matmul(mat_x, mat_w, out=mat_out)
            s_ev = torch_mod.npu.Event(enable_timing=True)
            e_ev = torch_mod.npu.Event(enable_timing=True)
            s_ev.record(compute_stream)
            with torch_mod.npu.stream(compute_stream):
                for _ in range(burst):
                    if consume_gathered:
                        _run_consumer_matmul(recv)
                    else:
                        torch_mod.matmul(mat_x, mat_w, out=mat_out)
            e_ev.record(compute_stream)
            e_ev.synchronize()
            return float(s_ev.elapsed_time(e_ev)) * 1000.0 / burst

        def _measure_overlapped(burst: int) -> float:
            if consume_gathered:
                assert recv_alt is not None
                recv_bufs = (recv, recv_alt)
                pre_comm = torch_mod.npu.Event(enable_timing=False)
                pre_comp = torch_mod.npu.Event(enable_timing=False)
                with torch_mod.npu.stream(comm_stream):
                    for _ in range(4):
                        dist.all_gather_into_tensor(recv_bufs[0], send)
                    pre_comm.record(comm_stream)
                compute_stream.wait_event(pre_comm)
                with torch_mod.npu.stream(compute_stream):
                    for _ in range(2):
                        _run_consumer_matmul(recv_bufs[0])
                    pre_comp.record(compute_stream)
                join_stream.wait_event(pre_comm)
                join_stream.wait_event(pre_comp)

                start_ev = torch_mod.npu.Event(enable_timing=True)
                end_ev = torch_mod.npu.Event(enable_timing=True)
                start_ev.record(join_stream)
                comm_stream.wait_event(start_ev)
                compute_stream.wait_event(start_ev)

                # Double-buffered producer-consumer pipeline: comm gathers into recv_bufs[(i+1)&1]
                # while compute consumes the genuinely gathered W * rows_per_rank buffer recv_bufs[i&1].
                prev_gather_ready = [start_ev, start_ev]
                prev_consume_done = [start_ev, start_ev]
                for step_idx in range(burst):
                    gather_slot = (step_idx + 1) & 1
                    consume_slot = step_idx & 1
                    comm_stream.wait_event(prev_consume_done[gather_slot])
                    g_ev = torch_mod.npu.Event(enable_timing=False)
                    with torch_mod.npu.stream(comm_stream):
                        dist.all_gather_into_tensor(recv_bufs[gather_slot], send)
                        g_ev.record(comm_stream)
                    prev_gather_ready[gather_slot] = g_ev

                    compute_stream.wait_event(prev_gather_ready[consume_slot])
                    c_ev = torch_mod.npu.Event(enable_timing=False)
                    with torch_mod.npu.stream(compute_stream):
                        _run_consumer_matmul(recv_bufs[consume_slot])
                        c_ev.record(compute_stream)
                    prev_consume_done[consume_slot] = c_ev

                final_comm = torch_mod.npu.Event(enable_timing=False)
                final_comp = torch_mod.npu.Event(enable_timing=False)
                final_comm.record(comm_stream)
                final_comp.record(compute_stream)
                join_stream.wait_event(final_comm)
                join_stream.wait_event(final_comp)
                end_ev.record(join_stream)
                end_ev.synchronize()
                return float(start_ev.elapsed_time(end_ev)) * 1000.0 / burst

            # Pre-align both ranks and keep device busy with 4 un-timed pre-align collectives so
            # both async queues are fully enqueued before start_ev triggers on device.
            pre_comm = torch_mod.npu.Event(enable_timing=False)
            pre_comp = torch_mod.npu.Event(enable_timing=False)
            with torch_mod.npu.stream(comm_stream):
                for _ in range(4):
                    _launch_collective(dist, collective_op, send, recv)
                pre_comm.record(comm_stream)
            with torch_mod.npu.stream(compute_stream):
                for _ in range(4):
                    torch_mod.matmul(mat_x, mat_w, out=mat_out)
                pre_comp.record(compute_stream)
            join_stream.wait_event(pre_comm)
            join_stream.wait_event(pre_comp)

            start_ev = torch_mod.npu.Event(enable_timing=True)
            comm_done = torch_mod.npu.Event(enable_timing=False)
            comp_done = torch_mod.npu.Event(enable_timing=False)
            end_ev = torch_mod.npu.Event(enable_timing=True)

            start_ev.record(join_stream)
            comm_stream.wait_event(start_ev)
            compute_stream.wait_event(start_ev)
            with torch_mod.npu.stream(comm_stream):
                for _ in range(burst):
                    _launch_collective(dist, collective_op, send, recv)
                comm_done.record(comm_stream)
            with torch_mod.npu.stream(compute_stream):
                for _ in range(burst):
                    torch_mod.matmul(mat_x, mat_w, out=mat_out)
                comp_done.record(compute_stream)
            join_stream.wait_event(comm_done)
            join_stream.wait_event(comp_done)
            end_ev.record(join_stream)
            end_ev.synchronize()
            return float(start_ev.elapsed_time(end_ev)) * 1000.0 / burst

        try:
            torch_mod.npu.synchronize()
            dist.barrier()
            if collective_op == "allgather":
                dist.all_gather_into_tensor(recv, send)
                torch_mod.npu.synchronize()
                for src_rank in range(world_size):
                    expected_val = float(_rank_fill_value(torch_mod, comm_tdtype, src_rank))
                    observed_val = float(recv[src_rank * rows_per_rank, 0].item())
                    if not math.isclose(observed_val, expected_val, rel_tol=2e-2, abs_tol=1e-3):
                        raise RuntimeError(
                            f"allgather content verification failed on rank {rank} for source rank {src_rank}: "
                            f"expected {expected_val}, got {observed_val}"
                        )
            if warmup > 0:
                _measure_isolated_comm(warmup)
                _measure_isolated_compute(warmup)
                _measure_overlapped(warmup)
                torch_mod.npu.synchronize()
                dist.barrier()

            trials = 5
            samples: dict[str, list[float]] = {"comm": [], "compute": [], "overlapped": []}
            orders = (
                ("comm", "compute", "overlapped"),
                ("overlapped", "compute", "comm"),
                ("compute", "overlapped", "comm"),
            )
            fns = {
                "comm": _measure_isolated_comm,
                "compute": _measure_isolated_compute,
                "overlapped": _measure_overlapped,
            }
            for step in range(trials):
                for key in orders[step % len(orders)]:
                    samples[key].append(fns[key](iters))

            comm_ranks = _gather_rank_scalar_us(
                torch_mod, dist, rank, world_size, float(statistics.median(samples["comm"]))
            )
            comp_ranks = _gather_rank_scalar_us(
                torch_mod, dist, rank, world_size, float(statistics.median(samples["compute"]))
            )
            ovl_ranks = _gather_rank_scalar_us(
                torch_mod, dist, rank, world_size, float(statistics.median(samples["overlapped"]))
            )

            dist.barrier()
            if rank == 0:
                payload = {
                    "isolated_comm_ranks_us": comm_ranks,
                    "isolated_compute_ranks_us": comp_ranks,
                    "overlapped_ranks_us": ovl_ranks,
                    "isolated_comm_us": max(comm_ranks),
                    "isolated_compute_us": max(comp_ranks),
                    "overlapped_us": max(ovl_ranks),
                    "overlap_mode": overlap_mode,
                    "compute_rows": compute_rows,
                }
                out_path = Path(result_file)
                tmp_path = out_path.with_suffix(".tmp")
                tmp_path.write_text(json.dumps(payload), encoding="utf-8")
                tmp_path.replace(out_path)
        finally:
            torch_mod.npu.empty_cache()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        torch_mod.npu.empty_cache()


def run_distributed_collective_sweep(
    *,
    world_size: int = 2,
    ops: Sequence[str] = ("allgather", "reduce_scatter", "allreduce", "alltoall"),
    rows_list: Sequence[int] = (32, 128, 512, 4608),
    hidden_dim: int = 2048,
    dtypes: Sequence[str] = ("bf16", "int8"),
    warmup: int = 5,
    iters: int = 25,
    master_port: int | None = None,
    timeout_s: int = 120,
) -> CollectiveSweepResult:
    """Run a live multi-rank HCCL collective sweep across ops, row counts, and dtypes on real Ascend dies."""
    ws = _require_pos_int("world_size", world_size, minimum=2)
    hidden = _require_pos_int("hidden_dim", hidden_dim, minimum=1)
    _require_pos_int("warmup", warmup, minimum=0)
    _require_pos_int("iters", iters, minimum=1)
    _require_pos_int("timeout_s", timeout_s, minimum=5)
    if not ops:
        raise ValueError("ops must be non-empty")
    if not rows_list:
        raise ValueError("rows_list must be non-empty")
    if not dtypes:
        raise ValueError("dtypes must be non-empty")

    norm_ops = tuple(_validate_collective_op(op) for op in ops)
    norm_rows = tuple(_require_pos_int("rows", r, minimum=1) for r in rows_list)
    norm_dtypes = tuple(d.strip().lower() for d in dtypes)
    for dt in norm_dtypes:
        dtype_element_bytes(dt)
        for op in norm_ops:
            _validate_op_dtype_semantics(op, dt)
    if "alltoall" in norm_ops:
        for r in norm_rows:
            if (r * hidden) % ws != 0:
                raise ValueError(
                    f"alltoall requires rows * hidden_dim ({r * hidden}) divisible by world_size ({ws})"
                )
    if master_port is not None and (type(master_port) is not int or not (1 <= master_port <= 65535)):
        raise ValueError(f"master_port must be an integer in 1..65535, got {master_port!r}")

    torch_mod, _torch_npu = _require_npu_runtime()
    mp = torch_mod.multiprocessing

    with tempfile.TemporaryDirectory(prefix="mindie_dist_sweep_") as tmpdir:
        init_method, resolved_port = _resolve_init_method(master_port, tmpdir)
        result_file = str(Path(tmpdir) / "sweep.json")
        ctx = mp.spawn(
            _sweep_worker,
            args=(
                ws,
                norm_ops,
                norm_rows,
                hidden,
                norm_dtypes,
                warmup,
                iters,
                init_method,
                resolved_port,
                timeout_s,
                result_file,
            ),
            nprocs=ws,
            join=False,
        )
        _join_spawn_context_with_deadline(
            ctx,
            timeout_s=timeout_s,
            label=f"distributed collective sweep (world_size={ws})",
        )
        raw = json.loads(Path(result_file).read_text(encoding="utf-8"))

    points = tuple(
        build_collective_point(
            op=rec["op"],
            world_size=int(rec["world_size"]),
            payload_bytes_per_rank=int(rec["payload_bytes_per_rank"]),
            dtype=str(rec["dtype"]),
            rank_times_us=[float(v) for v in rec["rank_times_us"]],
        )
        for rec in raw["records"]
    )

    alpha_beta_fits: list[AlphaBetaFit] = []
    for op in norm_ops:
        op_pts = [p for p in points if p.op == op]
        if len({p.bus_bytes_per_rank for p in op_pts}) >= 2:
            alpha_beta_fits.append(fit_collective_alpha_beta(op_pts))

    per_dtype_fits: list[tuple[str, AlphaBetaFit]] = []
    for dt in norm_dtypes:
        for op in norm_ops:
            dt_op_pts = [p for p in points if p.op == op and p.dtype == dt]
            if len({p.bus_bytes_per_rank for p in dt_op_pts}) >= 2:
                per_dtype_fits.append((dt, fit_collective_alpha_beta(dt_op_pts)))

    quant_comparisons: tuple[PreQuantComparison, ...] = ()
    two_byte = [dt for dt in norm_dtypes if dtype_element_bytes(dt) == 2]
    one_byte = [dt for dt in norm_dtypes if dtype_element_bytes(dt) == 1]
    if two_byte and one_byte:
        quant_comparisons = compare_pre_comm_quantization(
            points, baseline_dtype=two_byte[0], quantized_dtype=one_byte[0]
        )

    return CollectiveSweepResult(
        world_size=ws,
        hidden_dim=hidden,
        rows_list=norm_rows,
        ops=norm_ops,
        dtypes=norm_dtypes,
        points=points,
        alpha_beta_fits=tuple(alpha_beta_fits),
        per_dtype_fits=tuple(per_dtype_fits),
        quant_comparisons=quant_comparisons,
    )


def run_comm_compute_overlap_bench(
    *,
    world_size: int = 2,
    rows_per_rank: int = 128,
    hidden_dim: int = 2048,
    ffn_dim: int = 1024,
    dtype: str = "bf16",
    collective_op: CollectiveOp = "allgather",
    consume_gathered: bool = False,
    mode: OverlapMode | None = None,
    warmup: int = 5,
    iters: int = 25,
    master_port: int | None = None,
    fixed_launch_us: float | None = None,
    timeout_s: int = 120,
) -> CommComputeDecomposition:
    """Measure isolated comm, isolated matmul compute, and dual-stream overlapped comm||compute on real Ascend dies."""
    ws = _require_pos_int("world_size", world_size, minimum=2)
    rows = _require_pos_int("rows_per_rank", rows_per_rank, minimum=1)
    hidden = _require_pos_int("hidden_dim", hidden_dim, minimum=1)
    ffn = _require_pos_int("ffn_dim", ffn_dim, minimum=1)
    op = _validate_collective_op(collective_op)
    dtype_element_bytes(dtype)
    norm_dtype = dtype.strip().lower()
    _validate_op_dtype_semantics(op, norm_dtype)
    if type(consume_gathered) is not bool:
        raise ValueError(f"consume_gathered must be a bool, got {consume_gathered!r}")
    if mode is not None:
        resolved_mode = _validate_overlap_mode(mode)
        if consume_gathered and resolved_mode != "ep_gathered_consumer":
            raise ValueError(
                "conflicting options: consume_gathered=True cannot be combined with mode='independent_stream_potential'"
            )
    else:
        resolved_mode = "ep_gathered_consumer" if consume_gathered else "independent_stream_potential"
    if resolved_mode == "ep_gathered_consumer" and op != "allgather":
        raise ValueError(
            f"ep_gathered_consumer / consume_gathered=True requires collective_op='allgather', got {op!r}"
        )
    _require_pos_int("warmup", warmup, minimum=0)
    _require_pos_int("iters", iters, minimum=1)
    _require_pos_int("timeout_s", timeout_s, minimum=5)
    if op == "alltoall" and (rows * hidden) % ws != 0:
        raise ValueError(
            f"alltoall requires rows_per_rank * hidden_dim ({rows * hidden}) divisible by world_size ({ws})"
        )
    if master_port is not None and (type(master_port) is not int or not (1 <= master_port <= 65535)):
        raise ValueError(f"master_port must be an integer in 1..65535, got {master_port!r}")

    torch_mod, _torch_npu = _require_npu_runtime()
    mp = torch_mod.multiprocessing

    with tempfile.TemporaryDirectory(prefix="mindie_dist_overlap_") as tmpdir:
        init_method, resolved_port = _resolve_init_method(master_port, tmpdir)
        result_file = str(Path(tmpdir) / "overlap.json")
        ctx = mp.spawn(
            _overlap_worker,
            args=(
                ws,
                rows,
                hidden,
                ffn,
                norm_dtype,
                op,
                resolved_mode,
                warmup,
                iters,
                init_method,
                resolved_port,
                timeout_s,
                result_file,
            ),
            nprocs=ws,
            join=False,
        )
        _join_spawn_context_with_deadline(
            ctx,
            timeout_s=timeout_s,
            label=f"comm||compute overlap bench (world_size={ws}, mode={resolved_mode})",
        )
        raw = json.loads(Path(result_file).read_text(encoding="utf-8"))

    return decompose_comm_compute(
        world_size=ws,
        rows_per_rank=rows,
        hidden_dim=hidden,
        isolated_comm_us=float(raw["isolated_comm_us"]),
        isolated_compute_us=float(raw["isolated_compute_us"]),
        overlapped_us=float(raw["overlapped_us"]),
        collective_op=op,
        dtype=norm_dtype,
        fixed_launch_us=fixed_launch_us,
        overlap_mode=resolved_mode,
        compute_rows=int(raw["compute_rows"]),
    )


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.kernel.target_kit.distributed_bench",
        description=(
            "Multi-die Ascend HCCL collective sweep (alpha-beta fit + BF16 vs 1B pre-quant delta) "
            "and dual-stream comm||compute overlap decomposition."
        ),
    )
    parser.add_argument("--world-size", type=int, default=2, help="Number of Ascend NPU dies / HCCL ranks")
    parser.add_argument(
        "--ops",
        nargs="+",
        default=list(SUPPORTED_COLLECTIVE_OPS),
        help="Collectives to sweep (allgather, reduce_scatter, allreduce, alltoall)",
    )
    parser.add_argument(
        "--rows",
        nargs="+",
        type=int,
        default=[32, 128, 512, 4608],
        help="Rows per rank to sweep",
    )
    parser.add_argument("--hidden", "--hidden-dim", dest="hidden_dim", type=int, default=2048, help="Hidden dimension")
    parser.add_argument("--ffn-dim", type=int, default=1024, help="FFN projection dimension for overlap compute matmul")
    parser.add_argument(
        "--dtypes",
        nargs="+",
        default=["bf16", "int8"],
        help="Payload dtypes to sweep (e.g. bf16 int8)",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per point")
    parser.add_argument("--iters", type=int, default=25, help="Timed iterations per point")
    parser.add_argument("--timeout", type=int, default=120, help="Parent wall-clock timeout in seconds")
    parser.add_argument("--master-port", type=int, default=None, help="Optional localhost TCP port for HCCL rendezvous")
    parser.add_argument(
        "--overlap-rows",
        nargs="*",
        type=int,
        default=None,
        help="Optional row counts for dual-stream comm||compute overlap decomposition",
    )
    parser.add_argument(
        "--overlap-op",
        type=str,
        default="allgather",
        help="Collective op used for overlap decomposition (default: allgather)",
    )
    parser.add_argument(
        "--overlap-dtype",
        type=str,
        default="bf16",
        help="Collective dtype used for overlap decomposition (default: bf16)",
    )
    parser.add_argument(
        "--consume-gathered",
        action="store_true",
        help="Use ep_gathered_consumer mode where downstream GEMM consumes all W*rows gathered rows",
    )
    parser.add_argument(
        "--overlap-only",
        action="store_true",
        help="Run only comm||compute overlap decomposition (skip collective sweep)",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    output: dict[str, object] = {}
    sweep: CollectiveSweepResult | None = None
    decomps: list[CommComputeDecomposition] = []

    if not args.overlap_only:
        sweep = run_distributed_collective_sweep(
            world_size=args.world_size,
            ops=args.ops,
            rows_list=args.rows,
            hidden_dim=args.hidden_dim,
            dtypes=args.dtypes,
            warmup=args.warmup,
            iters=args.iters,
            master_port=args.master_port,
            timeout_s=args.timeout,
        )
        output["sweep"] = sweep.to_dict()

    overlap_rows = args.overlap_rows
    if args.overlap_only and not overlap_rows:
        overlap_rows = list(args.rows)

    if overlap_rows:
        overlap_op = _validate_collective_op(args.overlap_op)
        fixed_launch: float | None = None
        if sweep is not None:
            matched_fit = select_alpha_beta_fit(sweep, overlap_op, args.overlap_dtype)
            if matched_fit is not None and matched_fit.regime_hint != "INSUFFICIENT_FIT_QUALITY":
                fixed_launch = matched_fit.fixed_launch_us
        decomps = [
            run_comm_compute_overlap_bench(
                world_size=args.world_size,
                rows_per_rank=r,
                hidden_dim=args.hidden_dim,
                ffn_dim=args.ffn_dim,
                dtype=args.overlap_dtype,
                collective_op=overlap_op,
                consume_gathered=args.consume_gathered,
                warmup=args.warmup,
                iters=args.iters,
                master_port=args.master_port,
                fixed_launch_us=fixed_launch,
                timeout_s=args.timeout,
            )
            for r in overlap_rows
        ]
        output["overlap"] = [d.to_dict() for d in decomps]

    if args.as_json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        if sweep is not None:
            for dt, fit in sweep.per_dtype_fits:
                print(
                    f"[alpha-beta] op={fit.op:14s} dtype={dt:6s} W={fit.world_size} "
                    f"alpha={fit.fixed_launch_us:.2f}us "
                    f"busbw={fit.effective_busbw_gbps:.2f}GB/s "
                    f"R2={fit.r_squared:.4f} regime={fit.regime_hint}"
                )
            for cmp in sweep.quant_comparisons:
                proxy_tag = " [proxy]" if cmp.wire_transport_proxy else ""
                print(
                    f"[pre-quant]  op={cmp.op:14s} {cmp.baseline_dtype}->{cmp.quantized_dtype}{proxy_tag} "
                    f"bytes={cmp.baseline_payload_bytes}->{cmp.quantized_payload_bytes} "
                    f"us={cmp.baseline_us:.2f}->{cmp.effective_quantized_us:.2f} "
                    f"speedup={cmp.speedup_x:.2f}x"
                )
        for d in decomps:
            print(
                f"[overlap]    mode={d.overlap_mode} W={d.world_size} rows={d.rows_per_rank} "
                f"comp_rows={d.compute_rows} H={d.hidden_dim} "
                f"comm={d.isolated_comm_us:.2f}us comp={d.isolated_compute_us:.2f}us "
                f"ovl={d.overlapped_us:.2f}us ratio={d.overlap_ratio:.2f} raw={d.raw_overlap_ratio:.2f} "
                f"exposed={d.exposed_comm_us:.2f}us amp={d.row_amplification_factor:.1f}x "
                f"anomaly={d.timing_anomaly} diag={d.diagnosis}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
