# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""3-Way Sim stride diagnostic harness separating framework layout penalties from kernel headroom."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from mindie_agent.contracts.kernel import StrideDiagnosticReport
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    DEFAULT_A5_HBM_PEAK_GBPS,
    DEFAULT_A5_L2_BYTES,
    _evict_l2_cache,
    _make_l2_eviction_pair,
    _require_npu_runtime,
    _try_acl_l2_flush,
    resolve_hardware_ceilings,
)

StridePhase = Literal["decode", "prefill", "mixed", "unspecified"]
_VALID_STRIDE_PHASES: frozenset[str] = frozenset({"decode", "prefill", "mixed", "unspecified"})
RepackScope = Literal["selected_blocks", "full_pool"]
_VALID_REPACK_SCOPES: frozenset[str] = frozenset({"selected_blocks", "full_pool"})

_DTYPE_ELEMENT_BYTES: dict[str, tuple[str, int]] = {
    "bf16": ("bfloat16", 2),
    "bfloat16": ("bfloat16", 2),
    "fp16": ("float16", 2),
    "float16": ("float16", 2),
    "fp32": ("float32", 4),
    "float32": ("float32", 4),
    "fp8": ("uint8", 1),
    "fp8_e4m3": ("uint8", 1),
    "fp8_e5m2": ("uint8", 1),
    "float8_e4m3fn": ("uint8", 1),
    "int8": ("int8", 1),
    "uint8": ("uint8", 1),
}


@dataclass(frozen=True, slots=True)
class StrideBenchmarkInputs:
    region: str
    real_stride_us: float
    contiguous_us: float
    l_star_us: float
    layout_penalty_threshold: float = 1.25
    kernel_headroom_threshold: float = 1.35
    phase: StridePhase = "unspecified"
    runtime_copy_us: float | None = None


@dataclass(frozen=True, slots=True)
class LayoutTradeoffAdvice:
    """Phase-aware separation of pre-allocated contiguous layout vs runtime repack copy cost."""

    phase: StridePhase
    real_stride_us: float
    pre_contiguous_us: float
    pre_contiguous_speedup_x: float
    runtime_copy_us: float | None
    runtime_copy_speedup_x: float | None
    recommendation: str
    phase_note: str
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalize_stride_phase(phase: str) -> StridePhase:
    if type(phase) is not str or phase not in _VALID_STRIDE_PHASES:
        raise ValueError(
            f"invalid phase {phase!r}; expected one of {sorted(_VALID_STRIDE_PHASES)}"
        )
    if phase == "decode":
        return "decode"
    if phase == "prefill":
        return "prefill"
    if phase == "mixed":
        return "mixed"
    return "unspecified"


def _normalize_repack_scope(repack_scope: str) -> RepackScope:
    if type(repack_scope) is not str or repack_scope not in _VALID_REPACK_SCOPES:
        raise ValueError(
            f"invalid repack_scope {repack_scope!r}; expected one of {sorted(_VALID_REPACK_SCOPES)}"
        )
    if repack_scope == "selected_blocks":
        return "selected_blocks"
    return "full_pool"


def _validate_custom_consumer_contract(
    consumer_fn: Callable[..., Any],
    *,
    indices_provided: bool,
    include_repack_arm: bool,
    repack_scope: RepackScope,
) -> bool:
    """Validate custom consumer_fn signature and return True iff it accepts (k_view, v_view, indices)."""
    if not callable(consumer_fn):
        raise TypeError("consumer_fn must be callable when provided")
    sig = inspect.signature(consumer_fn)
    positional_cap = 0
    required_positional = 0
    has_var_positional = False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            has_var_positional = True
        elif param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional_cap += 1
            if param.default is inspect.Parameter.empty:
                required_positional += 1
    if not has_var_positional and positional_cap < 2:
        raise TypeError(
            "consumer_fn must accept (k_view, v_view) or (k_view, v_view, indices); "
            f"got signature {sig}"
        )
    if required_positional > 3:
        raise TypeError(
            "consumer_fn requires more than 3 positional arguments; expected "
            f"(k_view, v_view) or (k_view, v_view, indices), got signature {sig}"
        )
    accepts_indices = has_var_positional or positional_cap >= 3
    if indices_provided and not accepts_indices:
        raise TypeError(
            "indices was supplied, but consumer_fn does not accept a 3rd 'indices' argument; "
            "update consumer_fn(k_view, v_view, indices) or omit indices"
        )
    if include_repack_arm and repack_scope == "selected_blocks" and not accepts_indices:
        raise ValueError(
            "repack_scope='selected_blocks' with a custom consumer_fn requires "
            "consumer_fn(k_view, v_view, indices) so repacked selected indices can be rebound cleanly; "
            "accept indices or pass repack_scope='full_pool'"
        )
    return accepts_indices


def _invoke_custom_consumer(
    consumer_fn: Callable[..., Any],
    k_view: Any,
    v_view: Any,
    idx: Any,
    *,
    accepts_indices: bool,
) -> Any:
    if accepts_indices:
        return consumer_fn(k_view, v_view, idx)
    return consumer_fn(k_view, v_view)


def _require_positive_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    return fval


def classify_stride_layout_recommendation(
    real_stride_us: float,
    pre_contiguous_us: float,
    *,
    runtime_copy_us: float | None = None,
    phase: StridePhase = "unspecified",
    layout_penalty_threshold: float = 1.25,
    runtime_copy_min_speedup: float = 1.05,
    layout_insensitive_threshold: float = 1.15,
) -> LayoutTradeoffAdvice:
    """Separate pre-allocated contiguous layout gain from runtime repack copy cost with phase-aware guidance."""
    real_us = _require_positive_finite(real_stride_us, "real_stride_us")
    pre_us = _require_positive_finite(pre_contiguous_us, "pre_contiguous_us")
    rt_us = _require_positive_finite(runtime_copy_us, "runtime_copy_us") if runtime_copy_us is not None else None
    norm_phase = _normalize_stride_phase(phase)
    pen_thresh = _require_positive_finite(layout_penalty_threshold, "layout_penalty_threshold")
    rt_min = _require_positive_finite(runtime_copy_min_speedup, "runtime_copy_min_speedup")
    insens_thresh = _require_positive_finite(layout_insensitive_threshold, "layout_insensitive_threshold")

    pre_speedup = real_us / pre_us
    rt_speedup = (real_us / rt_us) if rt_us is not None else None
    other_phase_hint = "prefill/mixed" if norm_phase == "decode" else "decode"

    if pre_speedup >= pen_thresh:
        if rt_speedup is not None and rt_speedup < rt_min:
            assert rt_us is not None
            recommendation = "change_persistent_allocator_or_write_end"
            phase_note = (
                f"phase={norm_phase}; persistent layout change helps {norm_phase} "
                f"({pre_speedup:.2f}x pre-contiguous vs {rt_speedup:.2f}x runtime repack); "
                f"verify write+read ends and {other_phase_hint} separately"
            )
            rationale = (
                f"Pre-allocated contiguous layout is {pre_speedup:.2f}x faster ({real_us:.2f}us -> {pre_us:.2f}us), "
                f"but including runtime repack copy drops speedup to {rt_speedup:.2f}x ({rt_us:.2f}us < {rt_min:.2f}x). "
                "Do NOT insert per-layer runtime repack copies; change the persistent allocator/write+read ends or "
                "support the native interleaved stride directly in the kernel."
            )
        elif rt_speedup is not None:
            assert rt_us is not None
            recommendation = "runtime_repack_viable"
            phase_note = (
                f"phase={norm_phase}; both pre-contiguous ({pre_speedup:.2f}x) and runtime repack "
                f"({rt_speedup:.2f}x) improve latency; persistent layout change remains preferred"
            )
            rationale = (
                f"Both pre-allocated contiguous ({pre_speedup:.2f}x, {pre_us:.2f}us) and runtime repack "
                f"({rt_speedup:.2f}x, {rt_us:.2f}us) outperform real stride ({real_us:.2f}us); "
                "runtime repack is viable as a bridge while persistent layout change captures full headroom."
            )
        else:
            recommendation = "pre_contiguous_beneficial_verify_repack"
            phase_note = (
                f"phase={norm_phase}; pre-contiguous is {pre_speedup:.2f}x faster; measure runtime_copy_us "
                "(include_repack_arm=True) before choosing runtime repack vs persistent layout change"
            )
            rationale = (
                f"Pre-allocated contiguous layout is {pre_speedup:.2f}x faster ({real_us:.2f}us -> {pre_us:.2f}us), "
                "but runtime repack cost was not measured; verify runtime_copy_us before adding any copy."
            )
    elif pre_speedup < insens_thresh:
        recommendation = "attack_core_algorithm_or_reuse"
        phase_note = (
            f"layout_insensitive_in_phase:{norm_phase}; verify other phases (e.g. {other_phase_hint}) "
            "separately and attack core algorithm/reuse"
        )
        rt_clause = (
            f" Runtime repack yields {rt_speedup:.2f}x ({rt_us:.2f}us)."
            if rt_speedup is not None and rt_us is not None
            else ""
        )
        rationale = (
            f"Pre-allocated contiguous layout yields only {pre_speedup:.2f}x ({real_us:.2f}us -> {pre_us:.2f}us) "
            f"in phase '{norm_phase}' (< {insens_thresh:.2f}x threshold).{rt_clause} "
            f"Verify other phases (e.g. {other_phase_hint}) separately and attack core algorithm/data reuse."
        )
    elif rt_speedup is not None and rt_speedup < rt_min:
        assert rt_us is not None
        recommendation = "avoid_runtime_repack_prefer_persistent_or_core"
        phase_note = (
            f"marginal_layout_sensitivity_in_phase:{norm_phase}; pre-contiguous={pre_speedup:.2f}x "
            f"but runtime_copy={rt_speedup:.2f}x — do not repack per layer; verify other phases "
            f"(e.g. {other_phase_hint}) separately"
        )
        rationale = (
            f"Pre-allocated contiguous layout shows modest {pre_speedup:.2f}x gain ({real_us:.2f}us -> {pre_us:.2f}us), "
            f"while runtime repack regresses to {rt_speedup:.2f}x ({rt_us:.2f}us). Do NOT do per-layer runtime repack; "
            "either change persistent layout/support native stride or attack core algorithm/reuse."
        )
    else:
        recommendation = "layout_moderate_verify_repack_and_other_phases"
        phase_note = (
            f"marginal_layout_sensitivity_in_phase:{norm_phase}; pre-contiguous={pre_speedup:.2f}x; "
            f"verify other phases (e.g. {other_phase_hint}) separately"
        )
        rationale = (
            f"Pre-allocated contiguous layout shows modest {pre_speedup:.2f}x gain ({real_us:.2f}us -> {pre_us:.2f}us) "
            f"in phase '{norm_phase}'; verify other phases and compare against core algorithm headroom."
        )

    return LayoutTradeoffAdvice(
        phase=norm_phase,
        real_stride_us=real_us,
        pre_contiguous_us=pre_us,
        pre_contiguous_speedup_x=pre_speedup,
        runtime_copy_us=rt_us,
        runtime_copy_speedup_x=rt_speedup,
        recommendation=recommendation,
        phase_note=phase_note,
        rationale=rationale,
    )


def run_three_way_stride_diagnostic(inputs: StrideBenchmarkInputs) -> StrideDiagnosticReport:
    """Classify Real-Framework-Stride vs Contiguous vs Sim-L* and emit CoDesignOrder when layout-bound."""
    from mindie_agent.kernel.evaluate import evaluate_stride_diagnostic

    return evaluate_stride_diagnostic(
        inputs.real_stride_us,
        inputs.contiguous_us,
        inputs.l_star_us,
        region=inputs.region,
        layout_penalty_threshold=inputs.layout_penalty_threshold,
        kernel_headroom_threshold=inputs.kernel_headroom_threshold,
    )


@dataclass(frozen=True, slots=True)
class NpuStrideProbeConfig:
    """Configuration for live Ascend NPU 3-way KV stride bandwidth probing."""

    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    selected_blocks: int
    dtype: str
    swizzle_pad_elems: int = 0
    iters: int = 30
    warmup: int = 5
    flush_l2: bool = True
    use_npu_graph: bool = False
    measure_fused_gather: bool = False
    phase: StridePhase = "unspecified"
    include_repack_arm: bool = True
    repack_scope: RepackScope = "selected_blocks"

    def __post_init__(self) -> None:
        for name, val in (
            ("num_blocks", self.num_blocks),
            ("block_size", self.block_size),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("selected_blocks", self.selected_blocks),
            ("iters", self.iters),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.selected_blocks > self.num_blocks:
            raise ValueError(
                f"selected_blocks ({self.selected_blocks}) cannot exceed num_blocks ({self.num_blocks})"
            )
        if type(self.swizzle_pad_elems) is not int or self.swizzle_pad_elems < 0:
            raise ValueError(f"swizzle_pad_elems must be a non-negative integer, got {self.swizzle_pad_elems!r}")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError(f"warmup must be a non-negative integer, got {self.warmup!r}")
        if type(self.flush_l2) is not bool:
            raise ValueError(f"flush_l2 must be a boolean, got {self.flush_l2!r}")
        if type(self.use_npu_graph) is not bool:
            raise ValueError(f"use_npu_graph must be a boolean, got {self.use_npu_graph!r}")
        if type(self.measure_fused_gather) is not bool:
            raise ValueError(f"measure_fused_gather must be a boolean, got {self.measure_fused_gather!r}")
        _normalize_stride_phase(self.phase)
        if type(self.include_repack_arm) is not bool:
            raise ValueError(f"include_repack_arm must be a boolean, got {self.include_repack_arm!r}")
        _normalize_repack_scope(self.repack_scope)
        if not isinstance(self.dtype, str) or self.dtype.strip().lower() not in _DTYPE_ELEMENT_BYTES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; supported: {sorted(_DTYPE_ELEMENT_BYTES)}"
            )


@dataclass(frozen=True, slots=True)
class NpuStrideProbeResult:
    """Live Ascend NPU 3-way layout bandwidth probe result and CoDesignOrder classification."""

    real_stride_us: float
    swizzled_stride_us: float
    contiguous_us: float
    real_bandwidth_gbps: float | None
    swizzled_bandwidth_gbps: float | None
    contiguous_bandwidth_gbps: float | None
    bytes_moved: int | None
    real_layout_stride: int
    contiguous_layout_stride: int
    diagnostic: StrideDiagnosticReport | None
    swizzled_layout_stride: int = 0
    gather_count: int | None = 2
    execution_mode: str = "eager"
    flush_l2: bool = True
    fused_swizzled_us: float | None = None
    fused_swizzled_bandwidth_gbps: float | None = None
    fused_bytes_moved: int | None = None
    phase: StridePhase = "unspecified"
    consumer_mode: str = "synthetic_index_select"
    pre_contiguous_us: float | None = None
    pre_contiguous_speedup_x: float | None = None
    runtime_copy_us: float | None = None
    runtime_copy_speedup_x: float | None = None
    recommendation: str = ""
    phase_note: str = ""
    l_star_us: float | None = None
    repack_scope: RepackScope | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _assemble_stride_probe_result(
    *,
    region: str,
    eff_phase: StridePhase,
    consumer_mode: str,
    execution_mode: str,
    flush_l2: bool,
    real_us: float,
    swiz_us: float,
    contig_us: float,
    runtime_copy_us: float | None,
    real_layout_stride: int,
    swizzled_layout_stride: int,
    contiguous_layout_stride: int,
    selected_count: int,
    plane_bytes: int,
    eff_hbm_gbps: float,
    sim_l_star_us: float | None,
    bytes_transferred: int | None,
    repack_scope: RepackScope | None,
    fused_us: float | None = None,
) -> NpuStrideProbeResult:
    """Assemble probe timings, honest bandwidth/L* accounting, and layout recommendation."""
    if consumer_mode == "custom_consumer":
        bytes_moved: int | None = bytes_transferred
        gather_count: int | None = None
    else:
        bytes_moved = (
            bytes_transferred if bytes_transferred is not None else (4 * selected_count * plane_bytes)
        )
        gather_count = 2

    if bytes_moved is not None:
        real_gbps: float | None = bytes_moved / (real_us * 1e3)
        swiz_gbps: float | None = bytes_moved / (swiz_us * 1e3)
        contig_gbps: float | None = bytes_moved / (contig_us * 1e3)
        l_star_us: float | None = (
            sim_l_star_us if sim_l_star_us is not None else bytes_moved / (eff_hbm_gbps * 1e3)
        )
    else:
        # Custom consumer without explicit bytes_transferred: suppress fabricated bandwidth and floor.
        real_gbps = None
        swiz_gbps = None
        contig_gbps = None
        l_star_us = sim_l_star_us

    fused_gbps: float | None = None
    fused_bytes_moved: int | None = None
    if fused_us is not None:
        fused_bytes_moved = 2 * selected_count * swizzled_layout_stride
        fused_gbps = fused_bytes_moved / (fused_us * 1e3)

    diagnostic: StrideDiagnosticReport | None = None
    if l_star_us is not None:
        diagnostic = run_three_way_stride_diagnostic(
            StrideBenchmarkInputs(
                region=region,
                real_stride_us=real_us,
                contiguous_us=contig_us,
                l_star_us=l_star_us,
                phase=eff_phase,
                runtime_copy_us=runtime_copy_us,
            )
        )

    advice = classify_stride_layout_recommendation(
        real_us,
        contig_us,
        runtime_copy_us=runtime_copy_us,
        phase=eff_phase,
    )
    return NpuStrideProbeResult(
        real_stride_us=real_us,
        swizzled_stride_us=swiz_us,
        contiguous_us=contig_us,
        real_bandwidth_gbps=real_gbps,
        swizzled_bandwidth_gbps=swiz_gbps,
        contiguous_bandwidth_gbps=contig_gbps,
        bytes_moved=bytes_moved,
        real_layout_stride=real_layout_stride,
        contiguous_layout_stride=contiguous_layout_stride,
        diagnostic=diagnostic,
        swizzled_layout_stride=swizzled_layout_stride,
        gather_count=gather_count,
        execution_mode=execution_mode,
        flush_l2=flush_l2,
        fused_swizzled_us=fused_us,
        fused_swizzled_bandwidth_gbps=fused_gbps,
        fused_bytes_moved=fused_bytes_moved,
        phase=eff_phase,
        consumer_mode=consumer_mode,
        pre_contiguous_us=advice.pre_contiguous_us,
        pre_contiguous_speedup_x=advice.pre_contiguous_speedup_x,
        runtime_copy_us=advice.runtime_copy_us,
        runtime_copy_speedup_x=advice.runtime_copy_speedup_x,
        recommendation=advice.recommendation,
        phase_note=advice.phase_note,
        l_star_us=l_star_us,
        repack_scope=repack_scope,
    )


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> tuple[Any, int]:
    key = dtype_name.strip().lower()
    mapping: dict[str, tuple[Any, int]] = {
        "bf16": (torch_mod.bfloat16, 2),
        "bfloat16": (torch_mod.bfloat16, 2),
        "fp16": (torch_mod.float16, 2),
        "float16": (torch_mod.float16, 2),
        "fp32": (torch_mod.float32, 4),
        "float32": (torch_mod.float32, 4),
        "fp8": (torch_mod.uint8, 1),
        "fp8_e4m3": (torch_mod.uint8, 1),
        "fp8_e5m2": (torch_mod.uint8, 1),
        "float8_e4m3fn": (torch_mod.uint8, 1),
        "int8": (torch_mod.int8, 1),
        "uint8": (torch_mod.uint8, 1),
    }
    if key not in mapping:
        raise ValueError(f"unsupported dtype {dtype_name!r}")
    return mapping[key]


def _capture_gather_graph(torch_mod: Any, fn: Any, warmup: int) -> Any:
    stream = torch_mod.npu.Stream()
    with torch_mod.npu.stream(stream):
        for _ in range(max(2, warmup)):
            fn()
    stream.synchronize()
    graph = torch_mod.npu.NPUGraph()
    with torch_mod.npu.graph(graph, stream=stream):
        fn()
    torch_mod.npu.synchronize()
    return graph


def _time_single_call_us(
    torch_mod: Any,
    fn: Any,
    *,
    flush_l2: bool,
    eviction_pair: tuple[Any, Any] | None,
    use_acl_flush: bool,
) -> float:
    """Measure one eager or graph call with optional out-of-timing L2 eviction and zero hidden prefix copy."""
    if flush_l2:
        _evict_l2_cache(torch_mod, eviction_pair, use_acl_flush=use_acl_flush, sync_after=True)
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0


def _time_warm_graph_batch_us(torch_mod: Any, graph: Any, replays: int) -> float:
    """Measure per-replay warm NPUGraph latency without issuing any prefix eviction copy."""
    start = torch_mod.npu.Event(enable_timing=True)
    end = torch_mod.npu.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch_mod.npu.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(replays)


def probe_npu_stride_bandwidth(
    config: NpuStrideProbeConfig,
    *,
    sim_l_star_us: float | None = None,
    hbm_peak_gbps: float | None = None,
    region: str = "qsa_kv",
    l2_bytes: int | None = None,
    sku: str | None = None,
    phase: StridePhase | None = None,
    consumer_fn: Callable[..., Any] | None = None,
    include_repack_arm: bool | None = None,
    indices: Any = None,
    bytes_transferred: int | None = None,
    repack_scope: RepackScope | None = None,
) -> NpuStrideProbeResult:
    """Measure real Ascend NPU stride bandwidth separating pre-allocated contiguous vs runtime repack copy.

    Custom consumer contract:
    - Recommended signature: `consumer_fn(k_view, v_view, indices)` (receives the active block indices;
      supports both `repack_scope="selected_blocks"` and `repack_scope="full_pool"`).
    - Legacy 2-arg signature: `consumer_fn(k_view, v_view)` is only accepted when `indices is None` and
      either `include_repack_arm=False` or `repack_scope="full_pool"`.
    - When `consumer_fn` is custom and `bytes_transferred` is omitted (`None`), `bytes_moved`,
      `*_bandwidth_gbps`, and auto-derived `l_star_us` / `diagnostic` are set to `None` rather than
      fabricating bandwidth from `indices.numel()`.
    """
    if sku is not None:
        profile = resolve_hardware_ceilings(sku)
        eff_hbm_gbps = profile.hbm_peak_gbps if hbm_peak_gbps is None else hbm_peak_gbps
        eff_l2_bytes = profile.l2_bytes if l2_bytes is None else l2_bytes
    else:
        eff_hbm_gbps = DEFAULT_A5_HBM_PEAK_GBPS if hbm_peak_gbps is None else hbm_peak_gbps
        eff_l2_bytes = DEFAULT_A5_L2_BYTES if l2_bytes is None else l2_bytes

    if not math.isfinite(eff_hbm_gbps) or eff_hbm_gbps <= 0:
        raise ValueError("hbm_peak_gbps must be positive and finite")
    if type(eff_l2_bytes) is not int or eff_l2_bytes < 1:
        raise ValueError("l2_bytes must be a positive integer")
    if sim_l_star_us is not None and (not math.isfinite(sim_l_star_us) or sim_l_star_us <= 0):
        raise ValueError("sim_l_star_us must be positive and finite when provided")
    if not isinstance(region, str) or not region.strip():
        raise ValueError("region must be a non-empty string")
    if bytes_transferred is not None and (type(bytes_transferred) is not int or bytes_transferred < 1):
        raise ValueError(f"bytes_transferred must be a positive integer when provided, got {bytes_transferred!r}")
    eff_phase = _normalize_stride_phase(config.phase if phase is None else phase)
    eff_include_repack = config.include_repack_arm if include_repack_arm is None else include_repack_arm
    if type(eff_include_repack) is not bool:
        raise ValueError(f"include_repack_arm must be a boolean, got {eff_include_repack!r}")
    eff_repack_scope = _normalize_repack_scope(config.repack_scope if repack_scope is None else repack_scope)
    consumer_accepts_indices = False
    if consumer_fn is not None:
        consumer_accepts_indices = _validate_custom_consumer_contract(
            consumer_fn,
            indices_provided=indices is not None,
            include_repack_arm=eff_include_repack,
            repack_scope=eff_repack_scope,
        )

    torch_mod, _torch_npu = _require_npu_runtime()
    tdtype, elem_bytes = _resolve_torch_dtype(torch_mod, config.dtype)

    width = config.num_kv_heads * config.head_dim
    plane_elems = config.block_size * width
    plane_bytes = plane_elems * elem_bytes
    # Default non-power-of-2 bank-breaking outer-stride pad (512 B aligned) when swizzle_pad_elems == 0.
    pad_elems = config.swizzle_pad_elems if config.swizzle_pad_elems > 0 else max(64, 512 // elem_bytes)
    swiz_outer_elems = 2 * plane_elems + pad_elems
    swizzled_layout_stride = int(swiz_outer_elems * elem_bytes)

    if indices is not None:
        idx = indices.to(device="npu", dtype=torch_mod.int64)
        selected_count = int(idx.numel())
    else:
        # Strided pseudo-random permutation of block indices spanning the entire KV pool.
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(20260401)
        idx = torch_mod.randperm(config.num_blocks, generator=gen, dtype=torch_mod.int64)[: config.selected_blocks].to("npu")
        selected_count = config.selected_blocks

    # 1. Real interleaved framework layout: [num_blocks, 2, block_size, width] -> outer stride = 2 * plane_bytes.
    pool_real = torch_mod.empty((config.num_blocks, 2, config.block_size, width), device="npu", dtype=tdtype)
    pool_real.fill_(1)
    real_layout_stride = int(pool_real.stride(0) * elem_bytes)
    k_real_view = pool_real[:, 0]
    v_real_view = pool_real[:, 1]

    # 2. Bank-swizzled layout: [num_blocks, 2 * plane_elems + pad_elems], viewed as two exact [num_blocks, block_size, width]
    # planes with outer stride = (2 * plane_elems + pad_elems) * elem_bytes so gather count & payload match 1:1.
    pool_swizzled = torch_mod.empty((config.num_blocks, swiz_outer_elems), device="npu", dtype=tdtype)
    pool_swizzled.fill_(1)
    k_swiz_view = torch_mod.as_strided(
        pool_swizzled,
        size=(config.num_blocks, config.block_size, width),
        stride=(swiz_outer_elems, width, 1),
        storage_offset=0,
    )
    v_swiz_view = torch_mod.as_strided(
        pool_swizzled,
        size=(config.num_blocks, config.block_size, width),
        stride=(swiz_outer_elems, width, 1),
        storage_offset=plane_elems,
    )

    # 3. Contiguous / split-plane K/V layout: [2, num_blocks, block_size, width] -> outer stride = plane_bytes.
    pool_contig = torch_mod.empty((2, config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)
    pool_contig.fill_(1)
    contiguous_layout_stride = int(pool_contig.stride(1) * elem_bytes)
    k_contig = pool_contig[0]
    v_contig = pool_contig[1]

    out_k: Any = None
    out_v: Any = None
    out_swiz: Any = None
    repack_k: Any = None
    repack_v: Any = None
    stage_idx: Any = None
    runners: dict[str, Any] = {}
    consumer_mode = "custom_consumer" if consumer_fn is not None else "synthetic_index_select"

    if consumer_fn is not None:
        custom_consumer = consumer_fn

        def _run_custom_real() -> None:
            _invoke_custom_consumer(
                custom_consumer, k_real_view, v_real_view, idx, accepts_indices=consumer_accepts_indices
            )

        def _run_custom_swizzled() -> None:
            _invoke_custom_consumer(
                custom_consumer, k_swiz_view, v_swiz_view, idx, accepts_indices=consumer_accepts_indices
            )

        def _run_custom_contiguous() -> None:
            _invoke_custom_consumer(
                custom_consumer, k_contig, v_contig, idx, accepts_indices=consumer_accepts_indices
            )

        runners["real"] = _run_custom_real
        runners["swizzled"] = _run_custom_swizzled
        runners["contiguous"] = _run_custom_contiguous

        if eff_include_repack:
            if eff_repack_scope == "selected_blocks":
                repack_k = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
                repack_v = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
                stage_idx = torch_mod.arange(selected_count, device="npu", dtype=torch_mod.int64)

                def _run_custom_selected_repack() -> None:
                    torch_mod.index_select(k_real_view, 0, idx, out=repack_k)
                    torch_mod.index_select(v_real_view, 0, idx, out=repack_v)
                    _invoke_custom_consumer(
                        custom_consumer, repack_k, repack_v, stage_idx, accepts_indices=True
                    )

                runners["runtime_copy"] = _run_custom_selected_repack
            else:
                repack_k = torch_mod.empty((config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)
                repack_v = torch_mod.empty((config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)

                def _run_custom_full_pool_repack() -> None:
                    repack_k.copy_(k_real_view)
                    repack_v.copy_(v_real_view)
                    _invoke_custom_consumer(
                        custom_consumer, repack_k, repack_v, idx, accepts_indices=consumer_accepts_indices
                    )

                runners["runtime_copy"] = _run_custom_full_pool_repack
    else:
        out_k = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
        out_v = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
        out_swiz = (
            torch_mod.empty((selected_count, swiz_outer_elems), device="npu", dtype=tdtype)
            if config.measure_fused_gather
            else None
        )

        # All 3 primary layouts execute exactly 2 matched gathers transferring identical bytes.
        def _run_real() -> None:
            torch_mod.index_select(k_real_view, 0, idx, out=out_k)
            torch_mod.index_select(v_real_view, 0, idx, out=out_v)

        def _run_swizzled() -> None:
            torch_mod.index_select(k_swiz_view, 0, idx, out=out_k)
            torch_mod.index_select(v_swiz_view, 0, idx, out=out_v)

        def _run_contiguous() -> None:
            torch_mod.index_select(k_contig, 0, idx, out=out_k)
            torch_mod.index_select(v_contig, 0, idx, out=out_v)

        runners["real"] = _run_real
        runners["swizzled"] = _run_swizzled
        runners["contiguous"] = _run_contiguous

        if eff_include_repack:
            if eff_repack_scope == "selected_blocks":
                repack_k = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
                repack_v = torch_mod.empty((selected_count, config.block_size, width), device="npu", dtype=tdtype)
                stage_idx = torch_mod.arange(selected_count, device="npu", dtype=torch_mod.int64)

                def _run_synthetic_selected_repack() -> None:
                    torch_mod.index_select(k_real_view, 0, idx, out=repack_k)
                    torch_mod.index_select(v_real_view, 0, idx, out=repack_v)
                    torch_mod.index_select(repack_k, 0, stage_idx, out=out_k)
                    torch_mod.index_select(repack_v, 0, stage_idx, out=out_v)

                runners["runtime_copy"] = _run_synthetic_selected_repack
            else:
                repack_k = torch_mod.empty((config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)
                repack_v = torch_mod.empty((config.num_blocks, config.block_size, width), device="npu", dtype=tdtype)

                def _run_synthetic_full_pool_repack() -> None:
                    repack_k.copy_(k_real_view)
                    repack_v.copy_(v_real_view)
                    torch_mod.index_select(repack_k, 0, idx, out=out_k)
                    torch_mod.index_select(repack_v, 0, idx, out=out_v)

                runners["runtime_copy"] = _run_synthetic_full_pool_repack

        if config.measure_fused_gather and out_swiz is not None:
            def _run_fused_swizzled() -> None:
                torch_mod.index_select(pool_swizzled, 0, idx, out=out_swiz)

            runners["fused_swizzled"] = _run_fused_swizzled

    torch_mod.npu.synchronize()

    eviction_pair: tuple[Any, Any] | None = None
    graphs: dict[str, Any] = {}
    execution_mode = "graph" if config.use_npu_graph else "eager"
    try:
        samples: dict[str, list[float]] = {k: [] for k in runners}
        keys = tuple(runners.keys())
        orders = tuple(
            keys[rot:] + keys[:rot] if rot % 2 == 0 else tuple(reversed(keys[rot:] + keys[:rot]))
            for rot in range(len(keys) * 2)
        )

        acl_ok = False
        if config.flush_l2:
            acl_ok, _rc, _err = _try_acl_l2_flush()
            eviction_pair = _make_l2_eviction_pair(torch_mod, eff_l2_bytes)

        if config.use_npu_graph:
            graphs = {
                key: _capture_gather_graph(torch_mod, fn, config.warmup)
                for key, fn in runners.items()
            }
            if config.flush_l2:
                for step in range(config.iters):
                    for key in orders[step % len(orders)]:
                        g = graphs[key]
                        samples[key].append(
                            _time_single_call_us(
                                torch_mod,
                                g.replay,
                                flush_l2=True,
                                eviction_pair=eviction_pair,
                                use_acl_flush=acl_ok,
                            )
                        )
            else:
                blocks = max(4, min(config.iters, 8))
                replays_per_block = max(5, config.iters // blocks)
                for step in range(blocks):
                    for key in orders[step % len(orders)]:
                        samples[key].append(
                            _time_warm_graph_batch_us(torch_mod, graphs[key], replays_per_block)
                        )
        else:
            for _ in range(max(2, config.warmup)):
                for fn in runners.values():
                    fn()
            torch_mod.npu.synchronize()
            for step in range(config.iters):
                for key in orders[step % len(orders)]:
                    samples[key].append(
                        _time_single_call_us(
                            torch_mod,
                            runners[key],
                            flush_l2=config.flush_l2,
                            eviction_pair=eviction_pair,
                            use_acl_flush=acl_ok,
                        )
                    )

        real_us = float(statistics.median(samples["real"]))
        swiz_us = float(statistics.median(samples["swizzled"]))
        contig_us = float(statistics.median(samples["contiguous"]))
        runtime_copy_us: float | None = (
            float(statistics.median(samples["runtime_copy"])) if "runtime_copy" in samples else None
        )
        fused_us: float | None = (
            float(statistics.median(samples["fused_swizzled"])) if "fused_swizzled" in samples else None
        )
        return _assemble_stride_probe_result(
            region=region,
            eff_phase=eff_phase,
            consumer_mode=consumer_mode,
            execution_mode=execution_mode,
            flush_l2=config.flush_l2,
            real_us=real_us,
            swiz_us=swiz_us,
            contig_us=contig_us,
            runtime_copy_us=runtime_copy_us,
            real_layout_stride=real_layout_stride,
            swizzled_layout_stride=swizzled_layout_stride,
            contiguous_layout_stride=contiguous_layout_stride,
            selected_count=selected_count,
            plane_bytes=plane_bytes,
            eff_hbm_gbps=eff_hbm_gbps,
            sim_l_star_us=sim_l_star_us,
            bytes_transferred=bytes_transferred,
            repack_scope=eff_repack_scope if eff_include_repack else None,
            fused_us=fused_us,
        )
    finally:
        graphs.clear()
        eviction_pair = None
        repack_k = None
        repack_v = None
        stage_idx = None
        torch_mod.npu.empty_cache()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.kernel.target_kit.stride_diagnostic",
        description="Run live Ascend NPU 3-way KV stride bandwidth diagnostic (interleaved vs swizzled vs contiguous).",
    )
    parser.add_argument("--num-blocks", type=int, default=4096, help="Total KV pool blocks")
    parser.add_argument("--block-size", type=int, default=128, help="Tokens per KV block")
    parser.add_argument("--num-kv-heads", type=int, default=1, help="KV heads per block")
    parser.add_argument("--head-dim", type=int, default=256, help="Head dimension")
    parser.add_argument("--selected", "--selected-blocks", dest="selected_blocks", type=int, default=512,
                        help="Selected blocks gathered per step")
    parser.add_argument("--dtype", type=str, default="bf16", help="Element dtype (bf16, fp16, fp8_e4m3, fp32)")
    parser.add_argument("--swizzle-pad-elems", type=int, default=0,
                        help="Bank-swizzle pad elements per block (0 = auto 512 B pad)")
    parser.add_argument("--iters", type=int, default=30, help="Interleaved timed iterations per layout")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations prior to timing/capture")
    parser.add_argument("--no-flush-l2", action="store_true", help="Disable cold-L2 eviction between replays")
    parser.add_argument("--use-npu-graph", action="store_true", help="Measure all layouts inside NPUGraph replay")
    parser.add_argument("--measure-fused-gather", action="store_true",
                        help="Also report a separate 1-gather fused padded swizzled experiment")
    parser.add_argument(
        "--phase",
        choices=("decode", "prefill", "mixed", "unspecified"),
        default="unspecified",
        help="Workload phase tag for phase-aware layout sensitivity guidance",
    )
    parser.add_argument(
        "--no-repack-arm",
        action="store_true",
        help="Skip measuring interleaved->contiguous runtime repack copy + consumer arm",
    )
    parser.add_argument(
        "--repack-scope",
        choices=("selected_blocks", "full_pool"),
        default="selected_blocks",
        help="Extent repacked in runtime_copy arm (default: selected_blocks)",
    )
    parser.add_argument("--sku", type=str, default=None, help="Optional SKU/alias (A5, A3, Ascend910_9362, ...)")
    parser.add_argument("--sim-l-star-us", type=float, default=None, help="Optional Sim L* floor in microseconds")
    parser.add_argument("--hbm-peak-gbps", type=float, default=None,
                        help="Peak HBM bandwidth (GB/s) for automatic L* computation (default from SKU/A5=4000)")
    parser.add_argument("--region", type=str, default="qsa_kv", help="Region name for CoDesignOrder reporting")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    cfg = NpuStrideProbeConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        selected_blocks=args.selected_blocks,
        dtype=args.dtype,
        swizzle_pad_elems=args.swizzle_pad_elems,
        iters=args.iters,
        warmup=args.warmup,
        flush_l2=not args.no_flush_l2,
        use_npu_graph=args.use_npu_graph,
        measure_fused_gather=args.measure_fused_gather,
        phase=args.phase,
        include_repack_arm=not args.no_repack_arm,
        repack_scope=args.repack_scope,
    )
    result = probe_npu_stride_bandwidth(
        cfg,
        sim_l_star_us=args.sim_l_star_us,
        hbm_peak_gbps=args.hbm_peak_gbps,
        region=args.region,
        sku=args.sku,
    )
    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        repack_str = (
            f" runtime_copy={result.runtime_copy_us:.2f}us ({result.runtime_copy_speedup_x:.2f}x, scope={result.repack_scope})"
            if result.runtime_copy_us is not None and result.runtime_copy_speedup_x is not None
            else ""
        )
        real_bw_str = f"{result.real_bandwidth_gbps:.1f} GB/s" if result.real_bandwidth_gbps is not None else "n/a"
        swiz_bw_str = (
            f"{result.swizzled_bandwidth_gbps:.1f} GB/s" if result.swizzled_bandwidth_gbps is not None else "n/a"
        )
        contig_bw_str = (
            f"{result.contiguous_bandwidth_gbps:.1f} GB/s" if result.contiguous_bandwidth_gbps is not None else "n/a"
        )
        diag_region = result.diagnostic.region if result.diagnostic is not None else args.region
        diag_cls = result.diagnostic.classification if result.diagnostic is not None else "unclassified"
        diag_pen = (
            f"{result.diagnostic.layout_penalty_x:.2f}x"
            if result.diagnostic is not None
            else f"{result.real_stride_us / result.contiguous_us:.2f}x"
        )
        l_star_str = f"{result.l_star_us:.2f}us" if result.l_star_us is not None else "n/a"
        print(
            f"region={diag_region} phase={result.phase} mode={result.execution_mode} "
            f"consumer={result.consumer_mode} flush_l2={result.flush_l2} "
            f"gathers={result.gather_count} classification={diag_cls} "
            f"real={result.real_stride_us:.2f}us ({real_bw_str}, stride={result.real_layout_stride}B) "
            f"swizzled={result.swizzled_stride_us:.2f}us ({swiz_bw_str}, stride={result.swizzled_layout_stride}B) "
            f"pre_contiguous={result.contiguous_us:.2f}us ({contig_bw_str}, stride={result.contiguous_layout_stride}B){repack_str} "
            f"penalty={diag_pen} l_star={l_star_str} "
            f"recommendation={result.recommendation}"
        )
    return 0


__all__ = (
    "LayoutTradeoffAdvice",
    "NpuStrideProbeConfig",
    "NpuStrideProbeResult",
    "RepackScope",
    "StrideBenchmarkInputs",
    "StridePhase",
    "classify_stride_layout_recommendation",
    "main",
    "probe_npu_stride_bandwidth",
    "run_three_way_stride_diagnostic",
)


if __name__ == "__main__":
    raise SystemExit(main())
