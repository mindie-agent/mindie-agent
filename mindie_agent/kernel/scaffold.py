# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile a Hugging Face text config into independent, hardware-bounded work orders."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.kernel import (
    ABLATION_PIPES,
    NATIVE_ALL_ASSET_PATHS,
    NATIVE_BASE_ASSET_PATHS,
    BuildPurpose,
    KernelBackend,
    MicrokernelKind,
    Regime,
    ResolvedRuntimeSpec,
    RuntimeRole,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconPeaks,
    SiliconTier,
    StageTiming,
    StrategyKind,
    SublayerBudgetSpec,
    resolve_exact_sku_profile,
    sublayer_budget_spec,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.kernel.evaluate import (
    LAUNCH_CUT_US,
    MICROKERNEL_BARS,
    MIN_OVERLAP,
    ONE_SIDED_OVERLAP_CEILING,
    effective_min_overlap,
    shared_resource_overlap_ceiling,
    silicon_bar,
)
from mindie_agent.kernel.model_config import (
    Architecture,
    Attention,
    CacheType,
    FeedForward,
    LayerGroup,
    RegionKind,
    StateAttention,
    WeightType,
    inspect_model,
)
from mindie_agent.kernel.region_math import Workload, WorkTerm, parse_state_dtype, region_terms

DslTier = Literal["direct_elf_c_api", "tilelang_or_triton"]
RecoverableBasis = Literal[
    "matched_boundary_headroom",
    "wall_union_occupancy",
    "total_summed_kernel_us",
    "observed_pipe_headroom",
    "heuristic_priority_only",
]
SCAFFOLD_SCHEMA = "mindie-kernel-scaffold/1"
SCAFFOLD_BATCH_SCHEMA = "mindie-kernel-scaffold-batch/1"
SCAFFOLD_OWNERSHIP_MANIFEST = ".mindie_scaffold_manifest.json"
SCHEDULE_REJECT_MIN_REL_DIFF = 0.10
SCHEDULE_REJECT_MIN_ABS_US = 1.0


@dataclass(frozen=True, slots=True)
class GateTargets:
    regime: Regime
    metric: str
    required_pct: float
    max_measured_us: float
    microkernel: MicrokernelKind
    standalone_min: float
    sublayer_budget: SublayerBudgetSpec
    min_overlap_ratio: float = MIN_OVERLAP
    producer_consumer_global_barriers: int = 0
    min_schedules: int = 2
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT
    ideal_overlap_ratio: float = 0.0
    overlap_waived: bool = False


@dataclass(frozen=True, slots=True)
class PipelineBudget:
    """Trial ordering at calibrated p50 rates. None of these values are evidence."""
    read_us: float
    cube_us: float
    write_us: float
    ideal_overlap_ratio: float
    wall_limit_for_overlap_us: float
    next_step: Literal["review_fusion_boundary", "review_tile_schedule", "benchmark_tiles"]
    effective_min_overlap_ratio: float = MIN_OVERLAP
    overlap_waived: bool = False


@dataclass(frozen=True, slots=True)
class TraceHotspotOp:
    op_type: str
    kernel_name: str
    calls: int
    total_us: float
    mean_us: float
    dominant_core: str
    peak_pipe_util: float | None = None


@dataclass(frozen=True, slots=True)
class TraceHotspotTrack:
    """Model-agnostic trace-discovered hotspot family ranked by overlapping wall occupancy (or summed duration without timestamps)."""

    track_id: str
    family: str
    label: str
    total_us: float
    call_count: int
    mean_us: float
    kernel_time_share_pct: float
    wall_occupancy_pct: float | None
    recoverable_us_est: float | None
    recoverable_basis: RecoverableBasis
    peak_pipe_util: float | None
    dominant_core: str
    core_mix: dict[str, int]
    matched_config_region: str
    unmodeled: bool
    dsl_tier: DslTier
    dsl_rationale: str
    top_ops: tuple[TraceHotspotOp, ...]
    rank: int
    ambiguous: bool = False
    matched_boundary_l_star_us: float | None = None
    headroom_us_est: float | None = None
    wall_union_us: float | None = None
    boundary_coverage_note: str | None = None


@dataclass(frozen=True, slots=True)
class TraceSummary:
    trace_path: str
    trace_sha256: str
    kernel_rows: int
    total_kernel_us: float
    step_wall_us: float | None
    hotspots: tuple[TraceHotspotTrack, ...]
    unmodeled_hotspots: tuple[str, ...]
    timestamp_coverage_complete: bool = False
    kernel_union_us: float | None = None
    step_wall_span_us: float | None = None
    uncovered_gap_us: float | None = None


@dataclass(frozen=True, slots=True)
class RegionTrack:
    region: str
    kind: RegionKind
    layer_ids: tuple[int, ...]
    geometry: FeedForward | StateAttention | Attention
    weight_dtypes: dict[str, str]
    kv_dtype: str
    indexer_dtype: str
    fa_quant_type: str
    terms: tuple[WorkTerm, ...]
    total_flops: int
    compulsory_hbm_bytes: int
    arithmetic_intensity_flops_per_byte: float
    ridge_point_flops_per_byte: float
    theoretical_max_mfu: float
    cube_floor_us: float
    hbm_floor_us: float
    l_star_us: float
    projected_us: float
    regime: Regime
    dominant_pipe: str
    gate_targets: GateTargets
    pipeline: PipelineBudget
    shared_assets: tuple[str, ...]
    schedules: tuple[ScheduleCandidate, ...]
    dsl_tier: DslTier = "direct_elf_c_api"
    dsl_rationale: str = ""
    trace_total_us: float | None = None
    trace_wall_union_us: float | None = None
    trace_kernel_time_share_pct: float | None = None
    trace_wall_occupancy_pct: float | None = None
    trace_recoverable_us_est: float | None = None
    trace_rank: int | None = None


@dataclass(frozen=True, slots=True)
class ScaffoldPlan:
    schema: str
    model: str
    architecture: str
    hidden_size: int
    num_hidden_layers: int
    sku: str
    peaks: SiliconPeaks
    workload: Workload
    checkpoint: dict[str, str]
    assumptions: tuple[str, ...]
    tracks: tuple[RegionTrack, ...]
    trace: TraceSummary | None = None
    trace_tracks: tuple[TraceHotspotTrack, ...] = ()
    runtime_spec: ResolvedRuntimeSpec | None = None
    assumption_mismatch_warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScaffoldResult:
    model: str
    sku: str
    plan: str
    briefs: tuple[str, ...]
    manifest_schema: str


@dataclass(frozen=True, slots=True)
class ScaffoldBatch:
    sku: str
    index: str
    models: tuple[ScaffoldResult, ...]


def recommended_general_templates(kind: RegionKind, sku: str) -> tuple[str, ...]:
    """Return verified general motif templates registered in the (motif, backend, sku) table."""
    from mindie_agent.kernel.motif_generator import MotifKind, lookup_motif_capability

    candidates: list[MotifKind] = [MotifKind.FUSED_TRANSFORM, MotifKind.MULTI_STREAM_RESIDUAL]
    if kind is RegionKind.MOE:
        candidates.append(MotifKind.MOE_ROUTE_PERMUTE)
    if kind in (RegionKind.MLA, RegionKind.SPARSE_MLA, RegionKind.FULL, RegionKind.SPARSE, RegionKind.MOE):
        candidates.append(MotifKind.STREAMING_TOPK)
    supported: list[str] = []
    for motif in candidates:
        cap = lookup_motif_capability(motif, KernelBackend.DIRECT_ELF, sku)
        if cap.supported:
            supported.append(motif.value)
    return tuple(supported)


def _assets(kind: RegionKind, sku: str) -> tuple[str, ...]:
    prof = resolve_exact_sku_profile(sku)
    native_assets = NATIVE_ALL_ASSET_PATHS if prof.npu_arch == "dav-3510" else NATIVE_BASE_ASSET_PATHS
    assets = [
        *native_assets,
        "kernel/target_kit/direct_elf_harness.py",
        "kernel/target_kit/hw_probe.py",
        "kernel/target_kit/linearity_sweeper.py",
        "kernel/target_kit/stride_diagnostic.py",
    ]
    if kind in (RegionKind.GDN, RegionKind.KDA):
        assets.append("kernel/target_kit/stateful_verify.py")
    return tuple(dict.fromkeys(assets))


def _schedule_archetype(shape: FeedForward | StateAttention | Attention, work: Workload) -> str:
    if isinstance(shape, StateAttention):
        return "Recurrence (request-owned SSM/Conv state; 1 owner per (req, v-head), 64-bit slot pitch, single commit)"
    if isinstance(shape, FeedForward):
        if work.phase == "decode" and work.tokens <= 256:
            return "MoE-Small (HBM-bound persistent/pipelined weight streaming; hide SwiGLU/quant behind GMM load)"
        return "MoE-Large (Cube-bound 1C2V ping-pong; zero producer-consumer global barriers; >=85% MFU)"
    if shape.budget:
        return "Score/Select + Paged-Attn (split scoring vs paged gather; preserve outer-stride/plane compatibility; optional Partial(O, LSE) epilogue for DCP)"
    return "Paged-Attn (block prefetch + online softmax; optional Partial(O, LSE) epilogue for CP/DCP co-design)"


def _strategies(shape: FeedForward | StateAttention | Attention) -> tuple[tuple[StrategyKind, int, str], ...]:
    if isinstance(shape, StateAttention):
        return (
            (StrategyKind.TRIPLET, 32, "Keep state slices in UB across the triplet and commit each slot once"),
            (StrategyKind.PIPELINE, 16, "Ping-pong QKV tiles into independent value heads using local flags"),
            (StrategyKind.PERSISTENT, 8, "Queue disjoint (slot, value-head) pairs, preserving token order per slot"),
        )
    if isinstance(shape, FeedForward):
        up = "gate/up tiles to SwiGLU" if shape.gated else "up tiles to the activation"
        return (
            (StrategyKind.PIPELINE, 64, f"Stream {up} and down projection via local ready flags"),
            (StrategyKind.TRIPLET, 32, "Keep intermediate tiles in UB until the down projection consumes them"),
            (StrategyKind.PERSISTENT, 16, "Claim independent output tiles from row bins and combine after projection"),
        )
    return (
        (StrategyKind.PIPELINE, 128, "Prefetch the next KV block while running QK and online softmax"),
        (StrategyKind.SPLIT_KV, 64, "Split KV ranges and merge local (max, sum, weighted V) triples"),
        (StrategyKind.PERSISTENT, 32, "Queue query-head tiles by selected KV length and reuse shared K/V rows"),
    )


def _discriminating_probe(shape: FeedForward | StateAttention | Attention) -> str:
    if isinstance(shape, Attention):
        return (
            "distinguish via real-input micro-probe measuring KV page reuse, L2 hit rate, "
            "and split-KV reduction/work-stealing overhead"
        )
    if isinstance(shape, StateAttention):
        return (
            "distinguish via real-input micro-probe measuring UB state residency, local flag handoff latency, "
            "and per-slot work-stealing overhead"
        )
    return (
        "distinguish via real-input micro-probe measuring expert tile load balance, UB intermediate residency, "
        "and reduction/work-stealing overhead"
    )


def _schedules(
    shape: FeedForward | StateAttention | Attention, work: Workload, peaks: SiliconPeaks,
    floor: float, read: float, cube: float, write: float,
) -> tuple[ScheduleCandidate, ...]:
    """Three-stage pipeline fill and drain with reads and writes sharing one HBM bus."""
    if isinstance(shape, Attention):
        extent = work.context + work.max_queries_per_sequence
        streams = work.sequences * shape.heads
    elif isinstance(shape, StateAttention):
        extent, streams = shape.value_dim, work.sequences * shape.value_heads
    else:
        extent, streams = shape.width, work.tokens * max(1, shape.top_k)
    serial = read + cube + write
    bottleneck = max(read + write, cube, floor)
    candidates = []
    for strategy, tile, action in _strategies(shape):
        tiles = streams * math.ceil(extent / tile)
        waves = math.ceil(tiles / peaks.aic_count)
        # A partial final wave takes a full tile slot. No queue or barrier credit.
        scheduled = (bottleneck + (serial - bottleneck) / waves) * (waves * peaks.aic_count / tiles)
        projected = max(floor, scheduled, peaks.mix_launch_us)
        candidates.append(ScheduleCandidate(
            f"{strategy}-{tile}", strategy, floor, projected, max(0.0, 1 - projected / serial),
            ScheduleStatus.CANDIDATE, f"{action}. Tile {tile}, {tiles} tiles in {waves} waves.",
        ))
    best = min(range(len(candidates)), key=lambda i: candidates[i].predicted_projected_us)
    best_us = candidates[best].predicted_projected_us
    probe = _discriminating_probe(shape)
    resolved: list[ScheduleCandidate] = []
    for i, c in enumerate(candidates):
        if i == best:
            resolved.append(replace(
                c, status=ScheduleStatus.SELECTED,
                reason=c.reason + " Lowest projected time, benchmark first.",
            ))
            continue
        abs_diff = c.predicted_projected_us - best_us
        rel_diff = (abs_diff / best_us) if best_us > 0.0 else 0.0
        if rel_diff >= SCHEDULE_REJECT_MIN_REL_DIFF and abs_diff >= SCHEDULE_REJECT_MIN_ABS_US:
            resolved.append(replace(
                c, status=ScheduleStatus.REJECTED,
                reason=(
                    f"{c.reason} Dominated by {rel_diff:.1%} (+{abs_diff:.3f} us) in simplified pipeline model. "
                    "Revisit after measuring fill and drain."
                ),
            ))
        else:
            resolved.append(replace(
                c, status=ScheduleStatus.CANDIDATE,
                reason=(
                    f"{c.reason} Within simplified model resolution (delta +{abs_diff:.4f} us, {rel_diff:.2%}); "
                    f"discriminating_probe: {probe}."
                ),
            ))
    return tuple(resolved)


_CUBE_MODE = {
    WeightType.BF16: "bf16", WeightType.FP16: "fp16", WeightType.FP32: "fp32",
    WeightType.MX4: "mxfp8", WeightType.MX8: "mxfp8", WeightType.FP8: "fp8_e4m3",
    WeightType.INT4: "int8", WeightType.INT8: "int8", WeightType.INT4_FLOAT: "bf16",
    WeightType.MX4_FLOAT: "bf16",
}


_TRACE_FAMILY_SPECS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "collectives",
        "Collectives / HCCL / MC2",
        re.compile(
            r"hcom|hccl|mc2|all.?reduce|all.?gather|reduce.?scatter|all.?to.?all|"
            r"distribute.?(?:dispatch|combine)|moe.?(?:dispatch|combine)|p2p.?comm|shmem|deepep",
            re.IGNORECASE,
        ),
    ),
    (
        "moe_routing_quant_glue",
        "MoE Routing / Quant / SwiGLU Glue",
        re.compile(
            r"moe.?(?:init|finalize).?routing|moe.?token.?(?:un)?permute|moe.?gating|moe.?topk|moe.?routing|"
            r"dynamic.*quant|swiglu.*quant|group.?quant|ascend.?quant|swiglu|geglu|silu.?mul|shared.?expert.?gate|"
            r"quantize|dequant",
            re.IGNORECASE,
        ),
    ),
    (
        "recurrence",
        "Recurrence / Linear-Attn / Mamba / Conv",
        re.compile(
            r"recurrent|gated.?delta|delta.?rule|chunk.?gated|(?<![a-z])(?:gdn|kda|ssm)(?![a-z])|"
            r"mamba|causal.?conv|conv1d(?:.?update)?|short.?conv|linear.?att(?:n|ention)",
            re.IGNORECASE,
        ),
    ),
    (
        "attention",
        "Attention / SparseAttn / Indexer",
        re.compile(
            r"flash.?attn|paged.?attn|sparse.?attn|block.?sparse|attention|"
            r"(?<![a-z])(?:mla|gqa|mqa|swa|qsa|dsa)(?![a-z])|"
            r"indexer|lightning.?index|mrope|(?<![a-z])rope(?![a-z])|rotary|kv.?cache|reshape.?and.?cache",
            re.IGNORECASE,
        ),
    ),
    (
        "moe_gemm",
        "GroupedMatmul / MoE Compute",
        re.compile(
            r"grouped.?matmul|(?<![a-z])gmm(?![a-z])|moe.?gemm|moe.?ffn|moe.?mlp|fused.?moe",
            re.IGNORECASE,
        ),
    ),
    (
        "residual_hc_norm",
        "Residual / Hyper-Connection / Norm",
        re.compile(
            r"gated.?residual|hyper.?conn|(?:^|_)hc_|residual|rms.?norm|layer.?norm|add.?rms|skip.?norm|norm_fwd",
            re.IGNORECASE,
        ),
    ),
    (
        "dense_gemm",
        "Dense GEMM / Projections / LM-Head",
        re.compile(
            r"matmul|(?<![a-z])(?:gemm|bmm|mm)(?![a-z])|linear.?proj|lm.?head|vocab.?proj",
            re.IGNORECASE,
        ),
    ),
)

_OTHER_FAMILY_LABEL = "Other Vector / Memory / Indexing"
_PIPE_RATIO_COLUMNS: tuple[str, ...] = (
    "aic_mac_ratio", "aic_mte2_ratio", "aic_mte3_ratio", "aic_fixpipe_ratio",
    "aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio",
)


def _recommend_config_dsl(shape: FeedForward | StateAttention | Attention) -> tuple[DslTier, str]:
    if isinstance(shape, FeedForward):
        return (
            "direct_elf_c_api",
            "Cube / 1C2V grouped GEMM & optional MC2 comm fusion; use TileLang/Triton only for detached vector/routing/quant glue",
        )
    if isinstance(shape, Attention):
        return (
            "direct_elf_c_api",
            "Cube + online-softmax 1C2V pipelining and paged KV/indexer gather",
        )
    return (
        "tilelang_or_triton",
        "Vector/SIMT recurrent state update & short conv (escalate to direct_elf_c_api for fused 1C2V QKV+Conv+Recurrence MegaKernel)",
    )


def _recommend_trace_dsl(
    family: str, core_dur: Mapping[str, float],
) -> tuple[DslTier, str]:
    total = math.fsum(core_dur.values())
    cube_share = (
        (core_dur.get("AI_CORE", 0.0) + core_dur.get("MIX_AIC", 0.0)) / total
        if total > 0 else 0.0
    )
    if family == "collectives":
        return (
            "direct_elf_c_api",
            "Device-initiated MC2 / SHMEM / comm-compute fusion on AIC/AIV",
        )
    if family in ("moe_gemm", "attention", "dense_gemm"):
        return (
            "direct_elf_c_api",
            "Cube / 1C2V GEMM or Attention pipelining (Direct-ELF / AscendC C-API)",
        )
    if family == "moe_routing_quant_glue":
        return (
            "tilelang_or_triton",
            "Vector/SIMT routing, dynamic quant, SwiGLU & permute glue (TileLang/Triton-Ascend first; absorb into MegaKernel in Wave k+1)",
        )
    if family == "residual_hc_norm":
        if cube_share >= 0.40:
            return (
                "direct_elf_c_api",
                "MIX_AIC / Cube-bearing residual or Hyper-Connection fusion (allow 1 compact Split-K cut on small-M tall-K shapes; TileLang/Triton for pure-AIV combine glue)",
            )
        return (
            "tilelang_or_triton",
            "Vector/SIMT norm & residual stream fusion in TileLang/Triton-Ascend",
        )
    if family == "recurrence":
        if cube_share >= 0.40:
            return (
                "direct_elf_c_api",
                "MIX_AIC / Cube-bearing recurrence & projection fusion",
            )
        return (
            "tilelang_or_triton",
            "AIV-dominant recurrent state update & causal conv (TileLang/Triton-Ascend; escalate to direct_elf_c_api for 1C2V projection+state MegaKernel)",
        )
    if cube_share >= 0.40:
        return ("direct_elf_c_api", "AIC/MIX_AIC-dominant custom kernel hotspot")
    return ("tilelang_or_triton", "Vector/SIMT elementwise, indexing & memory-move fusion in TileLang/Triton-Ascend")


def _classify_trace_kernel(op_type: str, kernel_name: str) -> tuple[str, str]:
    haystack = f"{op_type} {kernel_name}"
    for family, label, pattern in _TRACE_FAMILY_SPECS:
        if pattern.search(haystack):
            return family, label
    return "other_vector_memory", _OTHER_FAMILY_LABEL


def _resolve_trace_csv(trace_path: Path) -> Path:
    if trace_path.is_file():
        return trace_path
    if trace_path.is_dir():
        for rel in (
            Path("kernel_details.csv"),
            Path("op_summary.csv"),
            Path("ASCEND_PROFILER_OUTPUT") / "kernel_details.csv",
            Path("ASCEND_PROFILER_OUTPUT") / "op_summary.csv",
        ):
            candidate = trace_path / rel
            if candidate.is_file():
                return candidate
        raise ValueError(f"trace directory missing kernel_details.csv or op_summary.csv: {trace_path}")
    raise ValueError(f"trace path does not exist: {trace_path}")


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.upper() == "N/A":
        return None
    val = float(text)
    if not math.isfinite(val):
        return None
    return val


def _parse_optional_decimal(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.upper() in {"N/A", "-"}:
        return None
    val = Decimal(text)
    if not val.is_finite():
        return None
    return val


def _union_decimal_intervals_us(intervals: list[tuple[Decimal, Decimal]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = Decimal(0)
    for lo, hi in ordered[1:]:
        if lo > end:
            total += end - start
            start = lo
        if hi > end:
            end = hi
    return float(total + (end - start))


def _match_family_to_region(family: str, tracks: Sequence[RegionTrack]) -> tuple[str, bool]:
    """Return ``(matched_region, ambiguous)``. Only bind when the mapping is unambiguous."""
    if family == "moe_gemm":
        matches = [t.region for t in tracks if t.kind is RegionKind.MOE]
    elif family == "dense_gemm":
        matches = [t.region for t in tracks if t.kind is RegionKind.DENSE]
    elif family == "attention":
        attn_kinds = {
            RegionKind.QSA, RegionKind.MLA, RegionKind.SPARSE_MLA,
            RegionKind.FULL, RegionKind.SPARSE, RegionKind.SLIDING,
        }
        matches = [t.region for t in tracks if t.kind in attn_kinds]
    elif family == "recurrence":
        matches = [t.region for t in tracks if t.kind in (RegionKind.GDN, RegionKind.KDA)]
    else:
        return "", False
    if len(matches) == 1:
        return matches[0], False
    if len(matches) > 1:
        return "", True
    return "", False


_FULL_REGION_OP_RE = re.compile(
    r"full.?region|megakernel|fused.?sublayer|complete.?region", re.IGNORECASE,
)
_LAYER_ID_OP_RE = re.compile(
    r"(?:layers?[._-]|(?:^|[._-])layer[._-]?|(?:^|_)l)(\d+)(?:$|[._-])", re.IGNORECASE,
)
_BOUNDARY_GROUP_PATTERNS: dict[str, re.Pattern[str]] = {
    "attention_core": re.compile(
        r"flash.?attn|paged.?attn|sparse.?attn|block.?sparse|attention|(?<![a-z])(?:mla|gqa|mqa|swa|qsa|dsa)(?![a-z])",
        re.IGNORECASE,
    ),
    "projections": re.compile(
        r"(?:q|k|v|o|qkv|kv_a|kv_b|in|out|g)_?proj|matmul|(?<![a-z])(?:gemm|bmm|mm)(?![a-z])",
        re.IGNORECASE,
    ),
    "indexer": re.compile(r"indexer|index.?score|lightning.?index", re.IGNORECASE),
    "recurrence_core": re.compile(
        r"recurrent|gated.?delta|delta.?rule|(?<![a-z])(?:gdn|kda|ssm)(?![a-z])|linear.?att",
        re.IGNORECASE,
    ),
    "causal_conv": re.compile(r"causal.?conv|conv1d|short.?conv", re.IGNORECASE),
    "routed_ffn": re.compile(
        r"grouped.?matmul|(?<![a-z])gmm(?![a-z])|moe.?ffn|moe.?mlp|fused.?moe",
        re.IGNORECASE,
    ),
    "router": re.compile(r"router|moe.?gating|moe.?topk|moe.?routing", re.IGNORECASE),
    "shared_expert": re.compile(r"shared.?expert", re.IGNORECASE),
    "dense_ffn": re.compile(r"(?:ffn|mlp|dense).*(?:proj|gemm|matmul|fused)", re.IGNORECASE),
}
_TRACE_STEP_COLS = ("Step ID", "Iteration ID", "Step", "step_id")
_TRACE_DEVICE_COLS = ("Device_id", "Device ID", "device_id")
_TRACE_PHASE_COLS = ("Step Phase", "Phase", "step_phase")
_TRACE_TOKENS_COLS = ("Query Tokens", "Tokens", "query_tokens")
_TRACE_INVALID_META = frozenset({"", "N/A", "NULL", "-1"})


@dataclass(slots=True)
class _TraceOpAccum:
    calls: int
    dur_us: float
    core_dur: dict[str, float]
    pipe_num: float
    pipe_den: float


def _required_region_groups(track: RegionTrack) -> tuple[str, ...]:
    geom = track.geometry
    groups: list[str] = []
    if isinstance(geom, Attention):
        groups.append("attention_core")
        if any(t.component.startswith("attention.") and "proj" in t.component and "indexer" not in t.component for t in track.terms):
            groups.append("projections")
        if geom.budget > 0 and geom.index_owner:
            groups.append("indexer")
    elif isinstance(geom, StateAttention):
        groups.append("recurrence_core")
        if any(t.component.startswith("linear.") for t in track.terms):
            groups.append("projections")
        if geom.convolution > 1:
            groups.append("causal_conv")
    elif geom.kind is RegionKind.MOE:
        groups.append("routed_ffn")
        if any(t.component.startswith("router.") for t in track.terms):
            groups.append("router")
        if geom.shared_width > 0:
            groups.append("shared_expert")
    else:
        groups.append("dense_ffn")
    return tuple(groups)


def _check_region_boundary_coverage(
    track: RegionTrack,
    op_calls: Mapping[tuple[str, str], _TraceOpAccum],
    calls: int,
    *,
    observed_steps: int | None,
    observed_devices: frozenset[str] = frozenset(),
    observed_phases: frozenset[str] = frozenset(),
    observed_tokens: frozenset[str] = frozenset(),
    has_phase_col: bool = False,
    has_tokens_col: bool = False,
    workload: Workload | None = None,
) -> tuple[bool, str | None]:
    """Require positive step, layer, workload, and operation coverage before subtracting L*."""
    issues: list[str] = []
    if observed_steps is None:
        issues.append(
            "unverified_step_geometry: trace lacks complete Step ID/Iteration ID column; "
            "cannot verify single-step boundary for L* subtraction"
        )
    elif observed_steps != 1:
        issues.append(
            f"multi_step_trace: trace spans {observed_steps} steps while modeled {track.region} L* is per-step"
        )
    if len(observed_devices) > 1:
        issues.append(
            f"multi_device_trace: trace mixes multiple devices ({sorted(observed_devices)}); "
            "cannot subtract single-device L*"
        )
    if has_phase_col and workload is not None and observed_phases != {workload.phase}:
        issues.append(
            f"workload_phase_mismatch: trace phase {sorted(observed_phases)} does not match "
            f"modeled phase {workload.phase!r}"
        )
    if has_tokens_col and workload is not None and observed_tokens != {str(workload.tokens)}:
        issues.append(
            f"workload_tokens_mismatch: trace query tokens {sorted(observed_tokens)} do not match "
            f"modeled tokens={workload.tokens}"
        )

    expected_layers = set(track.layer_ids)
    layer_count = len(track.layer_ids)
    per_layer_calls: dict[int, int] = defaultdict(int)
    per_layer_texts: dict[int, list[str]] = defaultdict(list)
    unlabeled_ops = 0
    ambiguous_layer_ops = 0
    all_op_texts: list[str] = []
    for (op_type, k_name), stats in op_calls.items():
        text = f"{op_type} {k_name}"
        all_op_texts.append(text)
        matched_ids = {int(match.group(1)) for match in _LAYER_ID_OP_RE.finditer(text)}
        if not matched_ids:
            unlabeled_ops += stats.calls
        elif len(matched_ids) > 1:
            ambiguous_layer_ops += stats.calls
        else:
            layer_id = next(iter(matched_ids))
            per_layer_calls[layer_id] += stats.calls
            per_layer_texts[layer_id].append(text)

    extracted_layers = set(per_layer_calls)
    if not extracted_layers:
        issues.append(
            f"missing_layer_identity: observed {track.region} op names carry no layer indices "
            f"matching modeled layers {list(track.layer_ids)}"
        )
    elif unlabeled_ops > 0 or ambiguous_layer_ops > 0:
        issues.append(
            f"incomplete_layer_identity: {unlabeled_ops} unlabeled and {ambiguous_layer_ops} multi-layer "
            f"{track.region} launch(es) cannot be mapped 1:1 to modeled layers {list(track.layer_ids)}"
        )
    elif extracted_layers != expected_layers:
        issues.append(
            f"layer_identity_mismatch: observed layers {sorted(extracted_layers)} do not match "
            f"modeled {track.region} layers {list(track.layer_ids)}"
        )

    all_full_region = bool(all_op_texts) and all(_FULL_REGION_OP_RE.search(text) is not None for text in all_op_texts)
    if all_full_region:
        if calls != layer_count:
            issues.append(
                f"call_count_boundary_mismatch: observed {calls} full-region call(s) vs {layer_count} "
                f"modeled {track.region} layer(s)"
            )
        elif extracted_layers == expected_layers and any(per_layer_calls[lid] != 1 for lid in expected_layers):
            issues.append(
                f"per_layer_call_count_mismatch: full-region calls are not 1 per modeled {track.region} layer"
            )
    else:
        required_groups = _required_region_groups(track)
        missing = [
            grp for grp in required_groups
            if not any(_BOUNDARY_GROUP_PATTERNS[grp].search(text) is not None for text in all_op_texts)
        ]
        if missing:
            issues.append(
                f"partial_region_coverage: observed {track.region} hotspot ops do not cover modeled region "
                f"boundary (missing: {', '.join(missing)})"
            )
        else:
            expected_calls = layer_count * len(required_groups)
            if calls != expected_calls:
                issues.append(
                    f"call_count_boundary_mismatch: observed {calls} call(s) vs {expected_calls} expected "
                    f"({layer_count} {track.region} layer(s) x {len(required_groups)} component group(s))"
                )
            elif extracted_layers == expected_layers:
                incomplete_layers = [
                    lid for lid in track.layer_ids
                    if any(
                        not any(_BOUNDARY_GROUP_PATTERNS[grp].search(t) is not None for t in per_layer_texts[lid])
                        for grp in required_groups
                    )
                ]
                if incomplete_layers:
                    issues.append(
                        f"partial_per_layer_coverage: layers {incomplete_layers} do not each cover all "
                        f"required {track.region} groups ({', '.join(required_groups)})"
                    )

    if issues:
        return False, "; ".join(issues)
    return True, None


def analyze_trace_hotspots(
    trace_path: Path,
    tracks: Sequence[RegionTrack] = (),
    *,
    quant_desc_loaded: bool = False,
    sharded: bool = False,
    workload: Workload | None = None,
) -> TraceSummary:
    """Parse an Ascend kernel_details.csv or op_summary.csv and rank model-agnostic hotspot families."""
    csv_path = _resolve_trace_csv(trace_path)
    hasher = hashlib.sha256()
    with csv_path.open("rb") as raw_fp:
        while chunk := raw_fp.read(1 << 20):
            hasher.update(chunk)
    trace_sha = hasher.hexdigest()

    family_label: dict[str, str] = {}
    family_dur: dict[str, float] = defaultdict(float)
    family_calls: dict[str, int] = defaultdict(int)
    family_cores: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    family_core_dur: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    family_pipe_num: dict[str, float] = defaultdict(float)
    family_pipe_den: dict[str, float] = defaultdict(float)
    family_ops: dict[str, dict[tuple[str, str], _TraceOpAccum]] = defaultdict(dict)
    family_intervals: dict[str, list[tuple[Decimal, Decimal]]] = defaultdict(list)

    intervals: list[tuple[Decimal, Decimal]] = []
    observed_step_ids: set[str] = set()
    observed_devices: set[str] = set()
    observed_phases: set[str] = set()
    observed_tokens: set[str] = set()
    step_tagged_rows = 0
    phase_tagged_rows = 0
    tokens_tagged_rows = 0
    timestamped_rows = 0
    total_rows = 0
    total_kernel_us = 0.0
    step_col = ""
    phase_col = ""
    tokens_col = ""

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        cols = tuple(reader.fieldnames or ())
        if not cols:
            raise ValueError(f"empty trace CSV: {csv_path}")
        name_col = "Name" if "Name" in cols else ("Op Name" if "Op Name" in cols else "")
        type_col = "Type" if "Type" in cols else ("OP Type" if "OP Type" in cols else "")
        dur_col = "Duration(us)" if "Duration(us)" in cols else ("Task Duration(us)" if "Task Duration(us)" in cols else "")
        start_col = "Start Time(us)" if "Start Time(us)" in cols else ("Task Start Time(us)" if "Task Start Time(us)" in cols else "")
        core_col = "Accelerator Core" if "Accelerator Core" in cols else ("Task Type" if "Task Type" in cols else "")
        step_col = next((col for col in _TRACE_STEP_COLS if col in cols), "")
        device_col = next((col for col in _TRACE_DEVICE_COLS if col in cols), "")
        phase_col = next((col for col in _TRACE_PHASE_COLS if col in cols), "")
        tokens_col = next((col for col in _TRACE_TOKENS_COLS if col in cols), "")
        if not dur_col or not (name_col or type_col):
            raise ValueError(
                f"unsupported Ascend trace CSV columns in {csv_path.name}; "
                "expected Duration(us)/Task Duration(us) and Name/Op Name or Type/OP Type"
            )
        present_pipe_cols = tuple(c for c in _PIPE_RATIO_COLUMNS if c in cols)

        for row in reader:
            dur_dec = _parse_optional_decimal(row.get(dur_col))
            if dur_dec is None or dur_dec <= 0:
                continue
            dur = float(dur_dec)
            k_name = (row.get(name_col) or "").strip() if name_col else ""
            k_type = (row.get(type_col) or "").strip() if type_col else ""
            if not k_name and not k_type:
                continue
            core = ((row.get(core_col) or "").strip() if core_col else "") or "UNKNOWN"
            if step_col:
                raw_step = (row.get(step_col) or "").strip()
                if raw_step.upper() not in _TRACE_INVALID_META:
                    observed_step_ids.add(raw_step)
                    step_tagged_rows += 1
            if device_col:
                raw_dev = (row.get(device_col) or "").strip()
                if raw_dev.upper() not in _TRACE_INVALID_META:
                    observed_devices.add(raw_dev)
            if phase_col:
                raw_phase = (row.get(phase_col) or "").strip()
                if raw_phase.upper() not in _TRACE_INVALID_META:
                    observed_phases.add(raw_phase.lower())
                    phase_tagged_rows += 1
            if tokens_col:
                raw_tok = (row.get(tokens_col) or "").strip()
                if raw_tok.upper() not in _TRACE_INVALID_META:
                    observed_tokens.add(raw_tok)
                    tokens_tagged_rows += 1
            start_dec = _parse_optional_decimal(row.get(start_col)) if start_col else None
            interval: tuple[Decimal, Decimal] | None = None
            if start_dec is not None and start_dec >= 0:
                interval = (start_dec, start_dec + dur_dec)
                intervals.append(interval)
                timestamped_rows += 1

            peak_pipe: float | None = None
            if present_pipe_cols:
                ratios: list[float] = []
                for col in present_pipe_cols:
                    val = _parse_optional_float(row.get(col))
                    if val is not None and val >= 0.0:
                        ratios.append(min(1.0, val))
                if ratios:
                    peak_pipe = max(ratios)

            family, label = _classify_trace_kernel(k_type, k_name)
            family_label[family] = label
            family_dur[family] += dur
            family_calls[family] += 1
            family_cores[family][core] += 1
            family_core_dur[family][core] += dur
            if interval is not None:
                family_intervals[family].append(interval)
            if peak_pipe is not None:
                family_pipe_num[family] += dur * peak_pipe
                family_pipe_den[family] += dur

            op_key = (k_type or k_name, k_name or k_type)
            entry = family_ops[family].get(op_key)
            if entry is None:
                family_ops[family][op_key] = _TraceOpAccum(
                    calls=1,
                    dur_us=dur,
                    core_dur={core: dur},
                    pipe_num=dur * peak_pipe if peak_pipe is not None else 0.0,
                    pipe_den=dur if peak_pipe is not None else 0.0,
                )
            else:
                entry.calls += 1
                entry.dur_us += dur
                entry.core_dur[core] = entry.core_dur.get(core, 0.0) + dur
                if peak_pipe is not None:
                    entry.pipe_num += dur * peak_pipe
                    entry.pipe_den += dur

            total_rows += 1
            total_kernel_us += dur

    if total_rows == 0 or total_kernel_us <= 0.0:
        raise ValueError(f"trace CSV contains no positive-duration kernel records: {csv_path}")

    complete_timestamps = timestamped_rows == total_rows
    has_complete_step_ids = bool(step_col) and step_tagged_rows == total_rows and bool(observed_step_ids)
    observed_steps: int | None = len(observed_step_ids) if has_complete_step_ids else None
    complete_phases = frozenset(observed_phases) if (bool(phase_col) and phase_tagged_rows == total_rows) else frozenset()
    complete_tokens = frozenset(observed_tokens) if (bool(tokens_col) and tokens_tagged_rows == total_rows) else frozenset()
    kernel_union_us: float | None = None
    step_wall_span_us: float | None = None
    uncovered_gap_us: float | None = None
    if complete_timestamps and intervals:
        kernel_union_us = _union_decimal_intervals_us(intervals)
        span_dec = max(hi for _, hi in intervals) - min(lo for lo, _ in intervals)
        step_wall_span_us = float(span_dec)
        uncovered_gap_us = max(0.0, step_wall_span_us - kernel_union_us)
    step_wall_us: float | None = kernel_union_us

    track_by_region = {t.region: t for t in tracks}
    unsorted_tracks: list[TraceHotspotTrack] = []
    for family, dur in family_dur.items():
        calls = family_calls[family]
        mean_us = dur / calls
        kernel_share = dur / total_kernel_us * 100.0
        fam_wall_union_us: float | None = (
            _union_decimal_intervals_us(family_intervals[family])
            if complete_timestamps and family_intervals[family]
            else None
        )
        wall_occ: float | None = (
            fam_wall_union_us / kernel_union_us * 100.0
            if fam_wall_union_us is not None and kernel_union_us is not None and kernel_union_us > 0.0
            else None
        )
        pipe_den = family_pipe_den.get(family, 0.0)
        peak_util = (family_pipe_num[family] / pipe_den) if pipe_den > 0.0 else None

        core_durs = family_core_dur[family]
        dom_core = max(core_durs, key=core_durs.__getitem__)
        dsl_tier, dsl_rationale = _recommend_trace_dsl(family, core_durs)
        matched_region, is_ambiguous = _match_family_to_region(family, tracks)

        # Compute matched boundary L* and headroom ONLY when operation coverage, positive layer identity,
        # explicit single-step geometry, precision (quant_desc_loaded), unsharded placement, and complete
        # timestamps all match the modeled RegionTrack — never subtract a full composite region floor from
        # partial-boundary or unverified-identity launches.
        matched_boundary_l_star: float | None = None
        headroom_us: float | None = None
        boundary_note: str | None = None
        if not complete_timestamps or fam_wall_union_us is None:
            boundary_note = (
                "incomplete_timestamps: wall_union_us unavailable; ranked by total_summed_kernel_us "
                "and recoverable headroom left unknown"
            )
        elif not matched_region:
            boundary_note = (
                "ambiguous_region_mapping: multiple modeled regions match this family"
                if is_ambiguous
                else "unmodeled_hotspot: no modeled config region floor for this family"
            )
        elif not quant_desc_loaded:
            boundary_note = (
                "unverified_precision: quant_desc_loaded is False; static native L* must not be "
                "subtracted from trace timings"
            )
        elif sharded:
            boundary_note = (
                "sharded_runtime_mismatch: static L* assumes TP=EP=PP=1; cannot subtract unsharded floor"
            )
        else:
            matched_track = track_by_region.get(matched_region)
            if matched_track is not None:
                covered, reason = _check_region_boundary_coverage(
                    matched_track,
                    family_ops[family],
                    calls,
                    observed_steps=observed_steps,
                    observed_devices=frozenset(observed_devices),
                    observed_phases=complete_phases,
                    observed_tokens=complete_tokens,
                    has_phase_col=bool(phase_col),
                    has_tokens_col=bool(tokens_col),
                    workload=workload,
                )
                if not covered:
                    boundary_note = reason
                else:
                    candidate_l_star = matched_track.l_star_us * len(matched_track.layer_ids)
                    if fam_wall_union_us >= candidate_l_star:
                        matched_boundary_l_star = candidate_l_star
                        headroom_us = max(0.0, fam_wall_union_us - candidate_l_star)
                    else:
                        boundary_note = (
                            f"observed_below_static_floor: wall_union_us ({fam_wall_union_us:.2f} us) < "
                            f"modeled {matched_region} L* ({candidate_l_star:.2f} us); check step geometry or sharding"
                        )

        recoverable: float | None
        if headroom_us is not None:
            recoverable = headroom_us
            basis: RecoverableBasis = "matched_boundary_headroom"
        elif fam_wall_union_us is not None:
            recoverable = None
            basis = "wall_union_occupancy"
        else:
            recoverable = None
            basis = "total_summed_kernel_us"

        op_rows: list[TraceHotspotOp] = []
        for (op_type, k_name), stats in sorted(
            family_ops[family].items(), key=lambda kv: (-kv[1].dur_us, kv[0][0], kv[0][1]),
        )[:5]:
            op_dom_core = max(stats.core_dur, key=stats.core_dur.__getitem__)
            op_peak = (stats.pipe_num / stats.pipe_den) if stats.pipe_den > 0.0 else None
            op_rows.append(TraceHotspotOp(
                op_type, k_name, stats.calls, stats.dur_us, stats.dur_us / stats.calls, op_dom_core, op_peak,
            ))

        unsorted_tracks.append(TraceHotspotTrack(
            track_id=matched_region or family,
            family=family,
            label=family_label[family],
            total_us=dur,
            call_count=calls,
            mean_us=mean_us,
            kernel_time_share_pct=kernel_share,
            wall_occupancy_pct=wall_occ,
            recoverable_us_est=recoverable,
            recoverable_basis=basis,
            peak_pipe_util=peak_util,
            dominant_core=dom_core,
            core_mix=dict(sorted(family_cores[family].items())),
            matched_config_region=matched_region,
            unmodeled=not bool(matched_region),
            dsl_tier=dsl_tier,
            dsl_rationale=dsl_rationale,
            top_ops=tuple(op_rows),
            rank=0,
            ambiguous=is_ambiguous,
            matched_boundary_l_star_us=matched_boundary_l_star,
            headroom_us_est=headroom_us,
            wall_union_us=fam_wall_union_us,
            boundary_coverage_note=boundary_note,
        ))

    def _is_tail_catchall(h: TraceHotspotTrack) -> bool:
        if h.family != "other_vector_memory":
            return False
        top_single_share = (h.top_ops[0].total_us / total_kernel_us * 100.0) if h.top_ops else 0.0
        return not (h.kernel_time_share_pct >= 25.0 or top_single_share >= 5.0)

    def _rank_key(h: TraceHotspotTrack) -> tuple[bool, float, float, str]:
        primary = -(h.wall_union_us if h.wall_union_us is not None else h.total_us)
        return (_is_tail_catchall(h), primary, -h.total_us, h.family)

    ranked = tuple(
        replace(item, rank=idx)
        for idx, item in enumerate(sorted(unsorted_tracks, key=_rank_key), start=1)
    )
    unmodeled_ids: list[str] = []
    for item in ranked:
        if not item.unmodeled:
            continue
        if item.family == "other_vector_memory":
            if not _is_tail_catchall(item):
                unmodeled_ids.append(item.track_id)
        elif item.kernel_time_share_pct >= 3.0 or item.total_us >= 100.0:
            unmodeled_ids.append(item.track_id)
    return TraceSummary(
        trace_path=str(csv_path),
        trace_sha256=trace_sha,
        kernel_rows=total_rows,
        total_kernel_us=total_kernel_us,
        step_wall_us=step_wall_us,
        hotspots=ranked,
        unmodeled_hotspots=tuple(unmodeled_ids),
        timestamp_coverage_complete=complete_timestamps,
        kernel_union_us=kernel_union_us,
        step_wall_span_us=step_wall_span_us,
        uncovered_gap_us=uncovered_gap_us,
    )


def _track(
    name: str, hidden: int, group: LayerGroup, work: Workload, peaks: SiliconPeaks,
) -> RegionTrack:
    terms = region_terms(hidden, group, work)
    rates = {r.precision: r for r in peaks.cube}
    by_mode: dict[str, int] = defaultdict(int)
    for term in terms:
        if term.flops:
            mode = _CUBE_MODE[WeightType(term.dtype)]
            if mode not in rates and mode in ("mxfp8", "fp8_e4m3"):
                mode = "bf16"  # Explicit A3 storage-to-compute conversion in the plan.
            by_mode[mode] += term.flops
    flops = sum(by_mode.values())
    read = sum(t.read_bytes for t in terms)
    write = sum(t.write_bytes for t in terms)
    traffic = read + write
    cube = math.fsum(amount * 1e6 / rates[m].peak_flops_per_s for m, amount in by_mode.items())
    projected_cube = math.fsum(amount * 1e6 / rates[m].measured_flops_per_s for m, amount in by_mode.items())
    hbm = traffic * 1e6 / peaks.hbm_bytes_per_s
    floor = max(cube, hbm)
    pipe, regime, micro = (("cube", Regime.COMPUTE, MicrokernelKind.CUBE) if cube >= hbm
                           else ("hbm", Regime.HBM, MicrokernelKind.GATHER))
    ai = flops / traffic
    ridge = (flops * 1e6 / cube) / peaks.hbm_bytes_per_s
    read_us = read * 1e6 / peaks.measured_read_bytes_per_s
    write_us = write * 1e6 / peaks.measured_write_bytes_per_s
    schedules = _schedules(group.shape, work, peaks, floor, read_us, projected_cube, write_us)
    projected = min(c.predicted_projected_us for c in schedules)
    gate_regime = Regime.LAUNCH if floor < LAUNCH_CUT_US else regime
    metric, bar = silicon_bar(gate_regime, SiliconTier.DEEPSEEK_STRICT, pipe, compulsory_hbm_bytes=traffic)
    if metric == "vs_projected_ratio":
        deadline = projected * bar
    elif gate_regime is Regime.HBM:
        deadline = min(floor / bar, projected * 1.25)
    else:
        deadline = floor / bar
    match group.shape:
        case FeedForward():
            budget = sublayer_budget_spec("token_parallel")
        case Attention(budget=sel_budget) if sel_budget > 0:
            budget = sublayer_budget_spec("sequence_mixing", modeled_cores=2)
        case _:
            budget = sublayer_budget_spec("sequence_mixing", modeled_cores=1)
    modeled_stages = tuple(
        StageTiming(stage_name, stage_dur, resource_group=grp)
        for stage_name, stage_dur, grp in (
            ("hbm_read", read_us, "hbm"),
            ("cube", projected_cube, "cube"),
            ("hbm_write", write_us, "hbm"),
        )
        if stage_dur > 0.0
    )
    serial, ideal, ideal_overlap = shared_resource_overlap_ceiling(
        modeled_stages,
        l_star_us=floor,
        launch_floor_us=peaks.mix_launch_us,
    )
    eff_min_overlap, overlap_waived = effective_min_overlap(ideal_overlap, MIN_OVERLAP)
    overlap_limit = serial if overlap_waived else serial * (1.0 - eff_min_overlap)
    targets = GateTargets(
        gate_regime, metric, round(bar * 100), deadline, micro, MICROKERNEL_BARS[micro], budget,
        min_overlap_ratio=eff_min_overlap,
        ideal_overlap_ratio=ideal_overlap,
        overlap_waived=overlap_waived,
    )
    next_step: Literal["review_fusion_boundary", "review_tile_schedule", "benchmark_tiles"] = (
        "review_fusion_boundary" if (not overlap_waived and ideal > overlap_limit) else
        "review_tile_schedule" if projected > min(overlap_limit, deadline) else "benchmark_tiles"
    )
    pipeline = PipelineBudget(
        read_us, projected_cube, write_us, ideal_overlap, overlap_limit, next_step,
        effective_min_overlap_ratio=eff_min_overlap,
        overlap_waived=overlap_waived,
    )
    dsl_tier, dsl_rationale = _recommend_config_dsl(group.shape)
    attn = group.shape if isinstance(group.shape, Attention) else None
    return RegionTrack(
        name, group.shape.kind, group.layer_ids, group.shape,
        {t.component: t.dtype for t in terms if "." in t.component},
        group.precision.kv if attn else "", group.precision.indexer if attn and attn.budget else "",
        group.precision.fa_quant_type if attn else "", terms, flops, traffic, ai, ridge,
        min(1.0, ai / ridge), cube, hbm, floor, projected, regime, pipe, targets,
        pipeline, _assets(group.shape.kind, peaks.sku), schedules,
        dsl_tier=dsl_tier, dsl_rationale=dsl_rationale,
    )


_CACHE_DTYPE_ALIASES: dict[str, CacheType] = {
    "BF16": CacheType.BF16,
    "BFLOAT16": CacheType.BF16,
    "FP16": CacheType.FP16,
    "FLOAT16": CacheType.FP16,
    "FP32": CacheType.FP32,
    "FLOAT32": CacheType.FP32,
    "FP8": CacheType.FP8,
    "FP8_DYNAMIC": CacheType.FP8,
    "QK_FP8_DYNAMIC": CacheType.FP8,
    "MXFP8": CacheType.MX8,
    "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL": CacheType.MX8,
    "INT8": CacheType.INT8,
    "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL": CacheType.INT8,
    "QK_INT8_DYNAMIC": CacheType.INDEX_INT8,
    "FAKQUANT": CacheType.FAK,
    "FAQUANT": CacheType.FA,
    "C8": CacheType.C8,
}


def _parse_cache_dtype(raw: str) -> CacheType:
    key = raw.strip().removeprefix("torch.").upper()
    resolved = _CACHE_DTYPE_ALIASES.get(key)
    if resolved is None:
        raise ValueError(f"unsupported kv_cache_dtype_override {raw!r}")
    return resolved


def _load_runtime_spec_file(path: Path) -> ResolvedRuntimeSpec:
    doc, _ = _input(path, 1 << 20)
    return ResolvedRuntimeSpec.from_mapping(doc)


def build_plan(
    model: str, architecture: Architecture, peaks: SiliconPeaks, work: Workload, checkpoint: dict[str, str],
    *,
    trace_path: Path | None = None,
    quant_desc_loaded: bool = False,
    role: RuntimeRole | None = None,
    runtime_spec: ResolvedRuntimeSpec | None = None,
    assumption_mismatch_warnings: Sequence[str] = (),
) -> ScaffoldPlan:
    if (architecture.max_position_embeddings and
            work.context + work.max_queries_per_sequence > architecture.max_position_embeddings):
        raise ValueError("workload exceeds max_position_embeddings")
    if role is not None and role not in ("main", "draft"):
        raise ValueError(f"unsupported scaffold role: {role!r}")
    if role is not None and runtime_spec is not None and role != runtime_spec.role:
        raise ValueError(
            f"explicit scaffold role ({role!r}) contradicts runtime_spec role ({runtime_spec.role!r})"
        )
    resolved_role: RuntimeRole = role if role is not None else (runtime_spec.role if runtime_spec is not None else "main")
    warnings_dedup: list[str] = list(dict.fromkeys((
        *(runtime_spec.mismatch_warnings if runtime_spec is not None else ()),
        *assumption_mismatch_warnings,
    )))
    resolved_spec = ResolvedRuntimeSpec(
        phase=work.phase,
        tokens=work.tokens,
        context=work.context,
        num_sequences=work.sequences,
        state_dtype_override=work.state_dtype_override.value if work.state_dtype_override is not None else None,
        state_writes_per_step=work.state_writes_per_step,
        kv_cache_dtype_override=runtime_spec.kv_cache_dtype_override if runtime_spec is not None else None,
        quant_desc_loaded=quant_desc_loaded,
        tp=runtime_spec.tp if runtime_spec is not None else 1,
        dp=runtime_spec.dp if runtime_spec is not None else 1,
        ep=runtime_spec.ep if runtime_spec is not None else 1,
        mismatch_warnings=tuple(warnings_dedup),
        role=resolved_role,
    )
    sharded = resolved_spec.tp > 1 or resolved_spec.ep > 1

    tracks = []
    seen: set[RegionKind] = set()
    for group in architecture.groups:
        kind = group.shape.kind
        name = f"{kind}_l{group.layer_ids[0]}" if kind in seen else kind.value
        seen.add(kind)
        tracks.append(_track(name, architecture.hidden_size, group, work, peaks))

    trace_summary: TraceSummary | None = None
    trace_tracks: tuple[TraceHotspotTrack, ...] = ()
    if trace_path is not None:
        trace_summary = analyze_trace_hotspots(
            trace_path, tracks, quant_desc_loaded=quant_desc_loaded, sharded=sharded, workload=work,
        )
        trace_tracks = trace_summary.hotspots
        by_region = {h.matched_config_region: h for h in trace_summary.hotspots if h.matched_config_region}
        annotated: list[RegionTrack] = []
        for track in tracks:
            hit = by_region.get(track.region)
            if hit is not None:
                annotated.append(replace(
                    track,
                    dsl_tier=hit.dsl_tier,
                    dsl_rationale=hit.dsl_rationale,
                    trace_total_us=hit.total_us,
                    trace_wall_union_us=hit.wall_union_us,
                    trace_kernel_time_share_pct=hit.kernel_time_share_pct,
                    trace_wall_occupancy_pct=hit.wall_occupancy_pct,
                    trace_recoverable_us_est=hit.recoverable_us_est,
                    trace_rank=hit.rank,
                ))
            else:
                annotated.append(track)
        tracks = annotated

    seq_note = (
        f"Resolved runtime geometry: {work.tokens} token rows across {work.sequences} active sequence(s) "
        f"(state_dtype_override={work.state_dtype_override.value if work.state_dtype_override else 'checkpoint_default'}, "
        f"state_writes_per_step={work.state_writes_per_step})."
        if (work.sequences_override is not None or work.state_dtype_override is not None
            or work.state_writes_per_step != 1)
        else "Decode uses one query per sequence. Prefill uses one causal sequence."
    )
    role_scope = (
        "Per draft text layer, TP=EP=PP=1."
        if resolved_role == "draft"
        else "Per main text layer, TP=EP=PP=1. Exclude draft and vision."
    )
    assumptions = [
        f"{role_scope} {seq_note} "
        "Context counts previously cached tokens.",
        "Balanced top-k routing touches min(experts, tokens × top_k) distinct experts. "
        "Cold weights and unique selected prefix rows are read once. Only final outputs and state reach HBM.",
        "Useful contractions count two FLOPs per MAC. Exclude pointwise work, alignment, spills and communication. "
        "Absorbed MLA and compressed attention use the listed layer ownership and selection budget.",
        "Causal windows include the current token. Maximize reuse of selected prefix rows. "
        "Use declared QK precision, native PV and one static V scale per channel for per-channel C8.",
        "Serialize mixed Cube modes at their own peaks. W4A8 consumes the A8 Cube rate. "
        "The ridge uses the resulting work-weighted effective peak.",
        "Projection uses measured p50 pipe rates, equal tiles and one wave of fill/drain. "
        "Overlap thresholds scale to the physically achievable ideal_overlap_ratio (waived below 15% one-sided share; "
        "never requiring wall time < L*). Benchmark standalone and stage timings before promotion.",
    ]
    if any(g.precision.offsets or g.precision.scale_biases for g in architecture.groups):
        assumptions.append("Dynamic quantization counts declared FP32 offsets and scales. "
                           "TP1 reduces scale_bias partitions to one FP32 value per output before launch.")
    if peaks.sku != "Ascend950DT_9582":
        assumptions.append("A3 requires dequantization of floating 8-bit storage to BF16. "
                           "The lower bound excludes conversion work. Verify a compatible implementation first.")
    if trace_summary is not None:
        if (trace_summary.kernel_union_us is not None
                and trace_summary.step_wall_span_us is not None
                and trace_summary.uncovered_gap_us is not None):
            wall_note = (
                f"{trace_summary.kernel_union_us:.1f} us kernel union, "
                f"{trace_summary.step_wall_span_us:.1f} us wall span, "
                f"{trace_summary.uncovered_gap_us:.1f} us uncovered inter-kernel gap"
            )
        else:
            wall_note = "union wall and span unavailable (incomplete timestamps)"
        assumptions.append(
            f"Trace-driven hotspot discovery ingested {trace_summary.kernel_rows} kernels "
            f"({trace_summary.total_kernel_us:.1f} us sum, {wall_note}) "
            f"and surfaced {len(trace_summary.unmodeled_hotspots)} unmodeled hotspot track(s): "
            f"{', '.join(trace_summary.unmodeled_hotspots) or 'none'}."
        )
    return ScaffoldPlan(
        SCAFFOLD_SCHEMA, model, architecture.model_type, architecture.hidden_size,
        architecture.num_hidden_layers, peaks.sku, peaks, work, checkpoint, tuple(assumptions), tuple(tracks),
        trace=trace_summary, trace_tracks=trace_tracks,
        runtime_spec=resolved_spec,
        assumption_mismatch_warnings=tuple(warnings_dedup),
    )


def _sublayer_budget_note(budget: SublayerBudgetSpec) -> str:
    if budget.sublayer_kind == "token_parallel":
        return (
            "Sublayer dispatch budget (`Residual_in -> Residual_out`, `token_parallel`): "
            "strictly <= 2 kernels total (max_prolog=0, max_core=1, max_postlog=0, max_residual=1, "
            "standalone_glue_count=0; <= 1 total when the core writes back the residual directly). "
            "Matmul-adjacent collectives (`AllToAllV+GMM`, `AllGather+Matmul`, `Matmul+ReduceScatter/AllReduce`) "
            "MUST fuse inside the core slot (`+0` extra kernels, `comm_fused=True` -> >=60% MBU + overlap; "
            "zero 'MC2 slower than dual-stream' fallback exemption; only probe-verified `hardware_no_device_launch` "
            "may split comm). No detached RMSNorm, Quant, Permute/Unpermute, SwiGLU, or Pack glue launches."
        )
    tp1_hint = (
        " (at TP=1, prefer absorbing Residual into Postlog to compress further to 4 kernels)"
        if budget.modeled_cores >= 2 else ""
    )
    return (
        f"Sublayer dispatch budget (`Residual_in -> Residual_out`, `sequence_mixing`): "
        f"Prolog (<= 1) + Sequence Core(s) (modeled N_core={budget.modeled_cores}, dynamically priced from "
        f"validated physical cuts) + Postlog (<= 1) + Residual (<= 1) => <= {budget.max_total} kernels total"
        f"{tp1_hint}, standalone_glue_count=0. "
        "Matmul-adjacent collectives MUST fuse (`+0` extra kernels, `comm_fused=True` -> >=60% MBU + overlap, "
        "no slow-MC2 fallback): `AllGather+Matmul` -> Prolog, `Matmul+AllReduce/ReduceScatter` -> Postlog "
        "(absorbing Residual where `MatmulAllReduceAddRmsNorm` is supported). "
        "Allowed physical cuts only: `axis_flip` ([T,D] <-> [B,H,S] at Prolog->Core / Core->Postlog), "
        "`global_barrier` (full-sequence selection/reduction with compact handoff_bytes/stage_hbm_bytes <= 0.05), "
        "or `inter_device_collective` strictly restricted to (1) `non_matmul_sequence_collective` (DCP/PCP/Ring "
        "KV/LSE/Indexer exchange) or (2) probe-verified `hardware_no_device_launch`. "
        "Prolog absorbs pre-core projections+Norm+RoPE+Quant+KV/Idx Store; each Selector core absorbs post-TopK "
        "map/pack; zero standalone glue/vector kernels."
    )


def _campaign_procedure_md(plan: ScaffoldPlan) -> str:
    pipe_list = " / ".join(f"`{p}`" for p in ABLATION_PIPES)
    return "\n".join((
        f"# {plan.model} — Shared Campaign Procedure ({plan.sku})",
        "",
        "Common 3-Phase execution, diagnostics, and two-tier verification discipline referenced by every track brief.",
        "",
        "## Phase 0 — Real-NPU Stride Diagnostic, Schedule Math & DSL Selection",
        "1. Run real-NPU 3-Way Stride Diagnostic (`stride_diagnostic.py`: Real Framework Stride vs Contiguous vs Sim L*). "
        "If `real_stride / contiguous >= 1.25x`, emit a paired `CoDesignOrder` (fix framework KV/tensor layout AND "
        "support native stride in kernel) — never prune a Sim-proven feature solely because the framework rejects it.",
        "2. Compare >= 2 distinct schedules mathematically before fusion (keep near-tied `candidate` schedules within "
        "simplified model resolution for micro-probe comparison rather than rejecting sub-us ties; admit MegaKernel "
        "when recoverable fusion dividend `(T_best_unfused - T_proj_mega) / T_best_unfused >= 10%`, and NEVER block "
        "MegaKernel kickoff on static scaffold overlap < 15% when an op runs >= 2x above physical floor or carries "
        "high launch/glue/comm overhead) and lock the recommended DSL tier.",
        "",
        "## Phase 1 — Standalone Primitive Saturation vs Co-Design / Byte-Reduction Kickoff",
        "3. Standalone microkernel saturation (Cube MFU >= 80% or HBM Gather/Vector MBU >= 60% on exact geometry) "
        "applies to standalone compute/gather primitives BEFORE cross-op fusion, and MUST NOT block co-design, layout, "
        "or byte-reduction prototypes whose primary win comes from eliminating redundant GM traffic, intermediate "
        "tensors, or launch/glue overhead (aligned with `mindie-swarm` kickoff rules). For small-M tall-K shapes that "
        "cannot saturate AIC/AIV cores without splitting K, use a validated `SplitKReductionSpec` (`split_k_reduction` "
        "with explicit `partial_stage` + `reduce_stage` and `handoff_bytes / stage_hbm_bytes <= 0.05`, waiving only "
        "the single reduction barrier).",
        "",
        "## Phase 2 — Pipelined Fusion, 5-PIPE Ablation, PcSourceMapper & Verification",
        f"4. Fuse without serial multi-barrier wrappers. Run **5-PIPE ablation** ({pipe_list}) via "
        "`mindie-agent kernel build --ablate-all` and `mindie-agent profiler op-pipe --ablation-json` to isolate pipe stalls, "
        "and use **`PcSourceMapper`** (`mindie-agent dbg exception --fault-log`) on any device/AICORE fault.",
        "5. Verify numerical parity (`rel_l2/cosine`, zero NaN/Inf on both baseline and candidate, `checked_outputs >= 1` — "
        "never split kernels for engineering convenience or rigid bit-exact FP reassociation), deterministic eager-vs-graph "
        "replay, sublayer dispatch/cut contract (`Residual_in -> Residual_out`, `standalone_glue_count=0`), and 2D "
        "`(context x batch)` linearity (`>= 0.75` adjacent efficiency along every swept axis, matched baseline, zero fallback).",
        "",
        "## Two-Tier Acceptance (Decoupled Promotion vs Silicon Ceiling)",
        "- **Tier-A Promotion Readiness (`promotion_verdict == PASS`)**: execution identity + >= 4 balanced AB/BA blocks "
        "(speedup >= 1.15x, or strict wall+launch reduction >= 1.02x, order effect <= 10%) + measured numerical parity + "
        "verified eager-vs-graph replay + physically consistent scorecard/sublayer/overlap (attach `--baseline-trace` "
        "and `--candidate-trace` to upgrade `evaluation_scope` from `unit_op_only` to `service_trace_verified`). "
        "Promote and compound verified wins even when Generation-1 sits below Tier-B (`EVOLVE_HEADROOM`); revert only "
        "on failed Promotion Gate.",
        "- **Tier-B Silicon Ceiling (`silicon_verdict == CONVERGED` vs `EVOLVE_HEADROOM`)**: score via "
        "`mindie-agent kernel verify` (Direct-ELF bundle) or `evaluate_universal_bench()` (`mindie-universal-bench/1` for "
        "Direct-ELF, `bisheng .so`, Triton-Ascend, TileLang-Ascend, or aclnn). Recompute L*, regime and projection with "
        "`mindie-agent sim formula-score` if Fixpipe or Vector changes the bound.",
        "",
    ))


def _brief(plan: ScaffoldPlan, t: RegionTrack) -> str:
    gate = t.gate_targets
    work = plan.workload
    comparator = "<=" if gate.regime is Regime.LAUNCH else ">="
    pipe_list = " / ".join(f"`{p}`" for p in ABLATION_PIPES)
    if t.pipeline.overlap_waived:
        overlap_budget_line = (
            f"At p50 rates, read {t.pipeline.read_us:.4f} µs, Cube {t.pipeline.cube_us:.4f} µs, "
            f"write {t.pipeline.write_us:.4f} µs. With a shared HBM bus and ideal pipelining, "
            f"modeled overlap ceiling is {t.pipeline.ideal_overlap_ratio:.2%} "
            f"(< {ONE_SIDED_OVERLAP_CEILING:.0%} one-sided {t.regime} regime): "
            f"the 35% overlap floor is waived (no wall time < L* required); "
            f"keep exposed non-dominant share minimal and forbid serial multi-barrier wrappers."
        )
        overlap_accept_line = (
            f"One-sided {t.regime} regime (ideal overlap ceiling {t.pipeline.ideal_overlap_ratio:.2%} < 15%): "
            "overlap_ratio floor waived (never require wall time < L*); still enforce fusion dividend capture >= 65% "
            "vs strong unfused and zero serial multi-barrier wrappers."
        )
    else:
        overlap_budget_line = (
            f"At p50 rates, read {t.pipeline.read_us:.4f} µs, Cube {t.pipeline.cube_us:.4f} µs, "
            f"write {t.pipeline.write_us:.4f} µs. With a shared HBM bus and ideal pipelining, "
            f"modeled overlap ceiling is {t.pipeline.ideal_overlap_ratio:.2%}. "
            f"Effective overlap gate is {gate.min_overlap_ratio:.2%} "
            f"(wall time <= {t.pipeline.wall_limit_for_overlap_us:.4f} µs >= L* {t.l_star_us:.4f} µs)."
        )
        overlap_accept_line = (
            f"Require overlap_ratio >= {gate.min_overlap_ratio:.2f} "
            f"(scaled to <= 50% of ideal ceiling {t.pipeline.ideal_overlap_ratio:.2%} when asymmetric) "
            "and fusion dividend capture >= 65% vs strong unfused."
        )

    trace_lines: list[str] = []
    if t.trace_total_us is not None and t.trace_kernel_time_share_pct is not None:
        rec_note = (
            f"estimated matched-boundary headroom {t.trace_recoverable_us_est:.2f} µs"
            if t.trace_recoverable_us_est is not None
            else "recoverable headroom unknown (composite boundary coverage unverified)"
        )
        union_note = (
            f", {t.trace_wall_union_us:.2f} µs wall union"
            if t.trace_wall_union_us is not None
            else ""
        )
        occ_note = (
            f", {t.trace_wall_occupancy_pct:.2f}% union wall occupancy"
            if t.trace_wall_occupancy_pct is not None
            else ""
        )
        trace_lines.extend((
            "", "## Observed trace telemetry", "",
            f"Rank #{t.trace_rank} in trace: {t.trace_total_us:.2f} µs summed ({t.trace_kernel_time_share_pct:.2f}% kernel share{union_note}{occ_note}), "
            f"{rec_note}.",
        ))
        if plan.trace and plan.trace.unmodeled_hotspots:
            trace_lines.append(
                f"Also surfaced unmodeled hotspot track(s) from the same trace: "
                f"{', '.join(plan.trace.unmodeled_hotspots)} (see `tracks/hotspot_ranking.md`)."
            )

    warning_lines: list[str] = []
    if plan.assumption_mismatch_warnings:
        warning_lines.extend((
            "", "## Assumption mismatch warnings", "",
            *(f"- WARNING: {w}" for w in plan.assumption_mismatch_warnings),
        ))
    plan_role: RuntimeRole = plan.runtime_spec.role if plan.runtime_spec is not None else "main"
    role_extra = f" · role={plan_role}" if plan_role != "main" else ""
    runtime_extra = (
        f" · {work.sequences} sequences"
        + (f" · state {work.state_dtype_override}" if work.state_dtype_override is not None else "")
        + (f" · {work.state_writes_per_step}W state/step" if work.state_writes_per_step != 1 else "")
        if (work.sequences_override is not None or work.state_dtype_override is not None
            or work.state_writes_per_step != 1)
        else ""
    )

    rows = [
        f"# {plan.model} / {t.region}", "",
        f"{plan.sku} · {work.phase} · {work.tokens} tokens · {work.context} cached tokens per sequence{role_extra}{runtime_extra}",
        f"{plan_role.capitalize()} layers (zero-based) {', '.join(map(str, t.layer_ids))}. Keep the input layout and precision fixed.",
        f"Recommended DSL tier: `{t.dsl_tier}` — {t.dsl_rationale}.",
        *warning_lines,
        *trace_lines,
        "", "## Per-layer budget", "",
        f"{t.total_flops:,} useful FLOPs, {t.compulsory_hbm_bytes:,} compulsory HBM bytes. "
        f"AI {t.arithmetic_intensity_flops_per_byte:.3f} FLOP/B, ridge {t.ridge_point_flops_per_byte:.3f}.",
        f"Cube {t.cube_floor_us:.4f} µs, HBM {t.hbm_floor_us:.4f} µs. "
        f"L* {t.l_star_us:.4f} µs ({t.regime}), MFU ceiling {t.theoretical_max_mfu:.2%}.",
        overlap_budget_line,
        f"Schedule archetype: {_schedule_archetype(t.geometry, work)}.",
        _sublayer_budget_note(gate.sublayer_budget),
        "",
        "| Component | Dtype | FLOPs | Read B | Write B |",
        "| --- | --- | ---: | ---: | ---: |",
        *(f"| {w.component} | {w.dtype} | {w.flops} | {w.read_bytes} | {w.write_bytes} |" for w in t.terms),
        "", "## Track work orders (see [CAMPAIGN_PROCEDURE.md](CAMPAIGN_PROCEDURE.md))", "",
        f"- **Phase 0**: Run 3-Way Stride Diagnostic (`stride_diagnostic.py`, emit `CoDesignOrder` if >= 1.25x), "
        f"compare >= 2 schedules below, and lock `{t.dsl_tier}`.",
        f"- **Phase 1**: Saturate standalone {gate.microkernel} "
        f"({'MFU' if gate.microkernel is MicrokernelKind.CUBE else 'MBU'} >= {gate.standalone_min:.0%}) first.",
        f"- **Phase 2**: Fuse with No serial multi-barrier wrappers, run **5-PIPE ablation** ({pipe_list}) and "
        f"**`PcSourceMapper`**, and verify `rel_l2/cosine` parity, graph replay, 2D linearity, and "
        f"`Residual_in -> Residual_out` (`{gate.sublayer_budget.sublayer_kind}`, <= {gate.sublayer_budget.max_total}, `standalone_glue_count=0`).",
        "",
        *(f"- **{c.schedule_id}** ({c.status}) {c.reason} "
          f"Projected {c.predicted_projected_us:.4f} µs, overlap {c.predicted_overlap_ratio:.2%}."
          for c in t.schedules),
    ]
    if t.pipeline.next_step == "review_fusion_boundary":
        if isinstance(t.geometry, StateAttention):
            probe = "Isolate the projections. Test one state update and readout per slot with a single commit."
        elif isinstance(t.geometry, FeedForward):
            probe = "Time the input projection and activation together, then add the down projection tile by tile."
        else:
            probe = "Time KV selection separately. Test block prefetch with online softmax and local PV accumulation."
        rows.extend(("", "**Overlap risk.** Modeled schedules miss the achievable overlap target. "
                         "Verify omitted stages and the fusion boundary first. " + probe))
    elif t.pipeline.next_step == "review_tile_schedule":
        rows.extend(("", "**Schedule risk.** The fastest trial misses a modeled threshold. "
                         "Measure the last partial wave and tile handoffs before scaling out."))
    rows.extend((
        "", "## Acceptance", "",
        "- **Tier-A Promotion Readiness (`promotion_verdict == PASS`)**: see [CAMPAIGN_PROCEDURE.md](CAMPAIGN_PROCEDURE.md) "
        "(balanced >= 4 AB/BA blocks, measured parity, verified graph replay, execution identity).",
        "- **Tier-B Silicon Ceiling (`CONVERGED` vs `EVOLVE_HEADROOM`)**: "
        f"DeepSeek strict {gate.regime} targets {gate.metric} {comparator} {gate.required_pct:.2f}% "
        f"and measured time <= {gate.max_measured_us:.4f} µs (plus <= 1.25x projected_us on HBM decode). "
        f"{overlap_accept_line}",
        f"- **Templates & verification**: copy [{t.region}_physics.template.json]({t.region}_physics.template.json) to `$PHYSICS` "
        "for Direct-ELF bundles, or score a `mindie-universal-bench/1` receipt via `evaluate_universal_bench()`.",
        "", "```sh",
        "mindie-agent kernel verify --bundle \"$BUNDLE\" --bench-mode steady --timings \"$TIMINGS\" "
        "--physics \"$PHYSICS\" --json", "```", "",
        "## Packaged target kit & native templates", "",
        "All templates are self-contained inside `mindie_agent/` (compile on target; no binaries bundled).",
        f"- Recommended general motif templates (`mindie-agent kernel init --motif <name> --sku {plan.sku}`): "
        + ", ".join(f"`{m}`" for m in recommended_general_templates(t.kind, plan.sku)),
        *(f"- `mindie_agent/{path}`" for path in t.shared_assets), "",
    ))
    return "\n".join(rows)


def _trace_hotspot_brief(plan: ScaffoldPlan, h: TraceHotspotTrack) -> str:
    work = plan.workload
    pipe_str = f"{h.peak_pipe_util:.1%}" if h.peak_pipe_util is not None else "unobserved"
    core_str = ", ".join(f"{k}:{v}" for k, v in h.core_mix.items())
    occ_str = f"{h.wall_occupancy_pct:.2f}% union wall occupancy" if h.wall_occupancy_pct is not None else "wall occupancy n/a (incomplete timestamps)"
    pipe_list = " / ".join(f"`{p}`" for p in ABLATION_PIPES)
    ambig_note = " (ambiguous across multiple modeled config tracks — bind manually by shape/layer)" if h.ambiguous else ""
    union_str = f"{h.wall_union_us:.2f} µs wall union" if h.wall_union_us is not None else "wall union n/a (incomplete timestamps)"
    rec_str = f"**{h.recoverable_us_est:.2f} µs**" if h.recoverable_us_est is not None else "**unknown**"
    boundary_extra = f"; {h.boundary_coverage_note}" if h.boundary_coverage_note else ""
    rows = [
        f"# {plan.model} / {h.track_id} (Trace-Discovered Hotspot)", "",
        f"{plan.sku} · {work.phase} · {work.tokens} tokens · {work.context} cached tokens per sequence",
        f"Semantic family: **{h.label}** (`{h.family}`) · Priority rank: **#{h.rank}**{ambig_note} · "
        f"Recommended DSL tier: `{h.dsl_tier}` — {h.dsl_rationale}.",
        "", "## Observed trace profile", "",
        f"- Total summed kernel time: **{h.total_us:.2f} µs** ({h.kernel_time_share_pct:.2f}% kernel share; {union_str}; {occ_str}), "
        f"{h.call_count} calls (mean {h.mean_us:.2f} µs/call).",
        f"- Dominant hardware core: `{h.dominant_core}` (mix: {core_str}); diagnostic peak pipe util: {pipe_str} "
        "(attribution clue only — busy pipes can still carry redundant GM traffic).",
        f"- Recoverable headroom estimate: {rec_str} (basis: `{h.recoverable_basis}`"
        + (
            f", matched boundary L* {h.matched_boundary_l_star_us:.2f} µs"
            if h.matched_boundary_l_star_us is not None
            else ""
        )
        + f"{boundary_extra}).",
        "",
        "| Op Type | Kernel Name | Calls | Total µs | Mean µs | Core | Peak Pipe |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        *(
            f"| {op.op_type} | {op.kernel_name} | {op.calls} | {op.total_us:.2f} | {op.mean_us:.2f} | "
            f"{op.dominant_core} | {f'{op.peak_pipe_util:.1%}' if op.peak_pipe_util is not None else 'n/a'} |"
            for op in h.top_ops
        ),
        "", "## Track work orders (see [CAMPAIGN_PROCEDURE.md](CAMPAIGN_PROCEDURE.md))", "",
        f"- **Phase 0**: Run `stride_diagnostic.py` on exact trace shapes, compute compulsory bytes/FLOPs via "
        f"`mindie-agent sim formula-score`, and implement in `{h.dsl_tier}`.",
        "- **Phase 1**: Saturate standalone compute/gather primitives (Cube MFU >= 80% or HBM Gather/Vector MBU >= 60%) "
        "before cross-op fusion (do not block co-design/layout/byte-reduction prototypes eliminating redundant GM traffic).",
        f"- **Phase 2**: Fuse without serial multi-barrier wrappers, run **5-PIPE ablation** ({pipe_list}) and "
        "**`PcSourceMapper`**, and verify via `mindie-universal-bench/1` (`evaluate_universal_bench()`).",
        "",
    ]
    return "\n".join(rows)


def _hotspot_ranking_md(plan: ScaffoldPlan) -> str:
    assert plan.trace is not None
    t = plan.trace
    if t.kernel_union_us is not None and t.step_wall_span_us is not None and t.uncovered_gap_us is not None:
        wall_str = (
            f"{t.kernel_union_us:.2f} µs kernel union / "
            f"{t.step_wall_span_us:.2f} µs wall span / "
            f"{t.uncovered_gap_us:.2f} µs uncovered inter-kernel gap"
        )
    else:
        wall_str = "kernel union & wall span n/a (incomplete timestamps)"
    warning_block = (
        ["", *(f"> WARNING: {w}" for w in plan.assumption_mismatch_warnings)]
        if plan.assumption_mismatch_warnings
        else []
    )
    rows = [
        f"# {plan.model} — Trace-Driven Hotspot Ranking", "",
        f"SKU: `{plan.sku}` · Phase: `{plan.workload.phase}` · Trace: `{Path(t.trace_path).name}` "
        f"(sha256 `{t.trace_sha256[:16]}...`, {t.kernel_rows} kernels, "
        f"{t.total_kernel_us:.2f} µs sum / {wall_str}).",
        *warning_block,
        "",
        "| Rank | Track | Family | Modeled? | Summed µs | Wall Union µs | Kernel Share | Wall Occupancy | Peak Pipe (Diag) | Matched L* µs | Recoverable µs | Basis | Recommended DSL | Top Op |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        *(
            f"| {h.rank} | `{h.track_id}` | {h.label} | "
            f"{'config:' + h.matched_config_region if not h.unmodeled else ('AMBIGUOUS' if h.ambiguous else 'UNMODELED')} "
            f"| {h.total_us:.2f} | {f'{h.wall_union_us:.2f}' if h.wall_union_us is not None else 'n/a'} "
            f"| {h.kernel_time_share_pct:.2f}% | "
            f"{f'{h.wall_occupancy_pct:.2f}%' if h.wall_occupancy_pct is not None else 'n/a'} | "
            f"{f'{h.peak_pipe_util:.1%}' if h.peak_pipe_util is not None else 'n/a'} | "
            f"{f'{h.matched_boundary_l_star_us:.2f}' if h.matched_boundary_l_star_us is not None else 'n/a'} "
            f"| {f'{h.recoverable_us_est:.2f}' if h.recoverable_us_est is not None else 'unknown'} "
            f"| `{h.recoverable_basis}` | `{h.dsl_tier}` | "
            f"{h.top_ops[0].op_type if h.top_ops else 'n/a'} |"
            for h in t.hotspots
        ),
        "",
    ]
    return "\n".join(rows)


def _physics_template(
    t: RegionTrack,
    work: Workload,
    *,
    role: RuntimeRole = "main",
) -> dict[str, object]:
    """Leave every unobserved measurement and unmodeled pipe explicitly unset."""
    return {
        "schema": "mindie-kernel-physics/1", "run": None, "source_sha256": None,
        "regions": [{
            "role": role, "phase": work.phase, "region": t.region, "bucket": work.tokens,
            "scorecard": {
                "l_star_us": t.l_star_us, "projected_us": t.projected_us, "regime": t.gate_targets.regime,
                "cube_floor_us": t.cube_floor_us, "hbm_floor_us": t.hbm_floor_us,
                "vector_floor_us": None, "fixpipe_floor_us": None, "measured_us": None,
                "total_flops": t.total_flops, "compulsory_hbm_bytes": t.compulsory_hbm_bytes,
                "ridge_point_flops_per_byte": t.ridge_point_flops_per_byte,
            },
            "stage_timings_us": [], "total_measured_us": None, "global_barrier_count": None,
            "sublayer_kind": t.gate_targets.sublayer_budget.sublayer_kind,
            "sublayer_dispatches": [],
            "sublayer_cuts": [],
            "microkernel": {"kind": t.gate_targets.microkernel, "benchmark_id": None,
                            "floor_us": None, "measured_us": None},
            "schedules": [asdict(schedule) for schedule in t.schedules],
        }],
    }


_BACKEND_ARTIFACT_PATTERNS: dict[KernelBackend, str] = {
    KernelBackend.DIRECT_ELF: r"^bin/[A-Za-z0-9_-]+\.elf$",
    KernelBackend.SHARED_LIB: r"^lib/[A-Za-z0-9_-]+\.so$",
    KernelBackend.TILELANG: r"^tilelang/[A-Za-z0-9_-]+\.py$",
    KernelBackend.TRITON: r"^triton/[A-Za-z0-9_-]+\.py$",
    KernelBackend.ACLNN: r"^aclnn/[A-Za-z0-9_-]+\.json$",
}


def dropin_manifest_v2(
    plan: ScaffoldPlan,
    *,
    backend: KernelBackend = KernelBackend.DIRECT_ELF,
    purpose: BuildPurpose = BuildPurpose.RELEASE,
) -> dict[str, object]:
    """Canonical multi-backend release manifest schema (`mindie-kernel-dropin/2`).

    Carries explicit `backend` and `purpose='release'` fields at both top-level and
    per-kernel records and rejects non-release diagnostic artifacts from entering a
    serving drop-in manifest (R22 hard cut; supersedes legacy `mindie-kernel-dropin/1`).
    """
    if not isinstance(backend, KernelBackend):
        raise ValueError(f"unsupported drop-in backend: {backend!r}")
    if not isinstance(purpose, BuildPurpose):
        raise ValueError(f"unsupported drop-in build purpose: {purpose!r}")
    if purpose is not BuildPurpose.RELEASE:
        raise ValueError(
            f"non-release build purpose {purpose.value!r} cannot be packaged into a serving drop-in manifest"
        )
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}

    def record(fields: dict[str, object]) -> dict[str, object]:
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    file_pattern = _BACKEND_ARTIFACT_PATTERNS[backend]
    kernels: dict[str, object] = {}
    for t in plan.tracks:
        entry_fields: dict[str, object] = {
            "backend": {"const": backend.value},
            "purpose": {"const": BuildPurpose.RELEASE.value},
            "file": {"type": "string", "pattern": file_pattern},
            "sha256": digest,
            "physics_sha256": digest,
            "schedule_id": {"enum": [s.schedule_id for s in t.schedules]},
            "layers": {"const": list(t.layer_ids)},
        }
        if backend is KernelBackend.DIRECT_ELF:
            entry_fields["abi"] = digest
        kernels[t.region] = record(entry_fields)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{plan.model} {backend.value} release",
        **record({
            "schema": {"const": "mindie-kernel-dropin/2"},
            "backend": {"const": backend.value},
            "purpose": {"const": BuildPurpose.RELEASE.value},
            "model": {"const": plan.model},
            "soc": {"const": plan.sku},
            "scope": {"const": asdict(plan.workload)},
            "calibration_sha256": {"const": plan.peaks.calibration_sha256},
            "checkpoints": {"const": {plan.model: plan.checkpoint}},
            "source_sha256": digest,
            "kernels": record(kernels),
        }),
    }


def _input(path: Path, limit: int) -> tuple[dict[str, object], str]:
    raw = safe_read_bounded(path, root=path.absolute().parent, max_bytes=limit)
    if raw.truncated:
        raise ValueError(f"oversized model input: {path.name}")
    doc = load_json(raw.data, max_bytes=limit)
    if not isinstance(doc, dict) or not doc:
        raise ValueError(f"expected a nonempty JSON object: {path.name}")
    return doc, hashlib.sha256(raw.data).hexdigest()


def _resolve_model_config(path: Path) -> Path:
    if path.is_dir():
        candidate = path / "config.json"
        if not candidate.is_file():
            raise ValueError(f"checkpoint directory missing config.json: {path}")
        return candidate
    return path


def _detect_combined_checkpoint_mtp(config: Mapping[str, object]) -> str | None:
    """Return a diagnostic reason when config embeds MTP/draft metadata alongside main layers."""
    merged: dict[str, object] = dict(config)
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, Mapping):
        merged.update(text_cfg)

    reasons: list[str] = []
    for key in (
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "num_mtp_layers",
        "num_mtp_modules",
        "mtp_transformer_layers",
    ):
        if key in merged:
            val = merged[key]
            if type(val) is int and val > 0:
                reasons.append(f"{key}={val}")
    if "use_mtp" in merged and merged["use_mtp"] is True:
        reasons.append("use_mtp=True")
    if "mtp" in merged and isinstance(merged["mtp"], Mapping) and bool(merged["mtp"]):
        reasons.append("mtp section present")

    raw_layers = merged.get("num_hidden_layers")
    if raw_layers is None:
        raw_layers = merged.get("num_layers")
    if type(raw_layers) is int and raw_layers > 0:
        for schedule_key in ("layer_types", "layer_attention_schedule"):
            raw_sched = merged.get(schedule_key)
            if (
                isinstance(raw_sched, Sequence)
                and not isinstance(raw_sched, (str, bytes))
                and len(raw_sched) > raw_layers
            ):
                reasons.append(f"len({schedule_key})={len(raw_sched)} > num_hidden_layers={raw_layers}")
    return ", ".join(reasons) if reasons else None


def _compile_plan(
    model_config: Path, peaks: SiliconPeaks, quant_desc: Path | None,
    phase: Literal["decode", "prefill"] | None, tokens: int | None, context: int | None,
    *,
    auto_quant_desc: bool = True,
    trace_path: Path | None = None,
    sequences: int | None = None,
    state_dtype: str | None = None,
    state_writes_per_step: int | None = None,
    role: RuntimeRole | None = None,
    runtime_spec: ResolvedRuntimeSpec | None = None,
) -> ScaffoldPlan:
    if runtime_spec is not None:
        conflicts: list[str] = []
        if role is not None and role != runtime_spec.role:
            conflicts.append(f"--role={role!r} vs runtime_spec.role={runtime_spec.role!r}")
        if phase is not None and phase != runtime_spec.phase:
            conflicts.append(f"--phase={phase!r} vs runtime_spec.phase={runtime_spec.phase!r}")
        if tokens is not None and tokens != runtime_spec.tokens:
            conflicts.append(f"--tokens={tokens} vs runtime_spec.tokens={runtime_spec.tokens}")
        if context is not None and context != runtime_spec.context:
            conflicts.append(f"--context={context} vs runtime_spec.context={runtime_spec.context}")
        if sequences is not None and sequences != runtime_spec.num_sequences:
            conflicts.append(f"--sequences={sequences} vs runtime_spec.num_sequences={runtime_spec.num_sequences}")
        if state_dtype is not None:
            norm_flag_dtype = parse_state_dtype(state_dtype).value
            norm_spec_dtype = (
                parse_state_dtype(runtime_spec.state_dtype_override).value
                if runtime_spec.state_dtype_override is not None
                else None
            )
            if norm_flag_dtype != norm_spec_dtype:
                conflicts.append(
                    f"--state-dtype={norm_flag_dtype!r} vs runtime_spec.state_dtype_override={norm_spec_dtype!r}"
                )
        if state_writes_per_step is not None and state_writes_per_step != runtime_spec.state_writes_per_step:
            conflicts.append(
                f"--state-writes-per-step={state_writes_per_step} vs "
                f"runtime_spec.state_writes_per_step={runtime_spec.state_writes_per_step}"
            )
        if conflicts:
            raise ValueError(
                f"explicit scaffold flag(s) contradict --runtime-spec: {'; '.join(conflicts)}"
            )

    resolved_config = _resolve_model_config(model_config)
    config, digest = _input(resolved_config, 16 << 20)
    checkpoint = {"config.json": digest}
    resolved_quant = quant_desc
    quant_source = "explicit" if quant_desc is not None else "none"
    if resolved_quant is None and auto_quant_desc:
        sibling = resolved_config.absolute().parent / "quant_model_description.json"
        if sibling.is_file():
            resolved_quant = sibling
            quant_source = "auto_sibling"
    description: dict[str, object] = {}
    if resolved_quant is not None:
        description, checkpoint["quant_model_description.json"] = _input(resolved_quant, 256 << 20)
    quant_desc_loaded = resolved_quant is not None
    resolved_role: RuntimeRole = (
        role if role is not None else (runtime_spec.role if runtime_spec is not None else "main")
    )
    if resolved_role == "draft":
        mtp_reason = _detect_combined_checkpoint_mtp(config)
        if mtp_reason is None and any(isinstance(k, str) and "mtp." in k for k in description):
            mtp_reason = "quant_model_description contains mtp.* entries"
        if mtp_reason is not None:
            raise ValueError(
                f"combined checkpoint defines main layers plus embedded MTP/draft metadata ({mtp_reason}); "
                "supply a dedicated draft model_config for --role draft instead of relabeling main-model tracks"
            )
    architecture = inspect_model(config, description)
    if runtime_spec is not None and runtime_spec.kv_cache_dtype_override is not None:
        kv_override = _parse_cache_dtype(runtime_spec.kv_cache_dtype_override)
        architecture = replace(
            architecture,
            groups=tuple(
                replace(g, precision=replace(g.precision, kv=kv_override))
                if isinstance(g.shape, Attention)
                else g
                for g in architecture.groups
            ),
        )
    raw_name = resolved_config.absolute().parent.name if resolved_config.name == "config.json" else resolved_config.stem
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-")[:100] or "model"

    resolved_phase: Literal["decode", "prefill"] = (
        phase if phase is not None else (runtime_spec.phase if runtime_spec is not None else "decode")
    )
    explicit_tokens = tokens if tokens is not None else (runtime_spec.tokens if runtime_spec is not None else None)
    explicit_context = context if context is not None else (runtime_spec.context if runtime_spec is not None else None)
    count = explicit_tokens if explicit_tokens is not None else (96 if resolved_phase == "decode" else 12288)
    prefix = explicit_context if explicit_context is not None else (4096 if resolved_phase == "decode" else 0)
    if architecture.max_position_embeddings:
        if explicit_tokens is None and resolved_phase == "prefill":
            count = min(count, architecture.max_position_embeddings - prefix)
        if explicit_context is None and resolved_phase == "decode":
            prefix = min(prefix, architecture.max_position_embeddings - 1)

    seq_override: int | None = sequences
    if seq_override is None and runtime_spec is not None:
        default_seqs = count if resolved_phase == "decode" else 1
        if runtime_spec.num_sequences != default_seqs:
            seq_override = runtime_spec.num_sequences
    raw_state_dtype = (
        state_dtype
        if state_dtype is not None
        else (runtime_spec.state_dtype_override if runtime_spec is not None else None)
    )
    parsed_state_dtype = parse_state_dtype(raw_state_dtype) if raw_state_dtype is not None else None
    resolved_writes = (
        state_writes_per_step
        if state_writes_per_step is not None
        else (runtime_spec.state_writes_per_step if runtime_spec is not None else 1)
    )
    work = Workload(
        resolved_phase,
        count,
        prefix,
        sequences_override=seq_override,
        state_dtype_override=parsed_state_dtype,
        state_writes_per_step=resolved_writes,
    )

    mismatch_warnings: list[str] = []
    if (
        runtime_spec is None
        and explicit_tokens is None
        and resolved_phase == "decode"
        and sequences is not None
        and state_writes_per_step is not None
        and work.max_queries_per_sequence != work.state_writes_per_step
    ):
        mismatch_warnings.append(
            f"Decode --tokens was omitted and defaulted to {count} ({work.max_queries_per_sequence} query rows/seq "
            f"across --sequences={sequences}) while --state-writes-per-step={resolved_writes}; "
            f"pass explicit --tokens {sequences * resolved_writes} or --runtime-spec to match speculative step geometry."
        )
    if not auto_quant_desc and quant_desc is None:
        mismatch_warnings.append(
            "Quantization description disabled (--no-quant-desc): static L* and compulsory HBM bytes fall back "
            "to native checkpoint weights and MUST NOT be subtracted from quantized trace timings."
        )
    if runtime_spec is not None and runtime_spec.quant_desc_loaded and not quant_desc_loaded:
        mismatch_warnings.append(
            "Runtime spec declared quant_desc_loaded=True, but no quant_model_description.json was loaded; "
            "static L* uses checkpoint defaults and must not be subtracted from quantized trace timings."
        )
    if runtime_spec is not None and (runtime_spec.tp > 1 or runtime_spec.dp > 1 or runtime_spec.ep > 1):
        mismatch_warnings.append(
            f"Runtime spec declares parallelism (tp={runtime_spec.tp}, dp={runtime_spec.dp}, ep={runtime_spec.ep}) "
            "while static region_math computes unsharded per-layer TP=EP=PP=1 floors; scale sharded weights/KV "
            "before comparing against multi-die traces."
        )

    plan = build_plan(
        name,
        architecture,
        peaks,
        work,
        checkpoint,
        trace_path=trace_path,
        quant_desc_loaded=quant_desc_loaded,
        role=resolved_role,
        runtime_spec=runtime_spec,
        assumption_mismatch_warnings=mismatch_warnings,
    )
    if quant_source == "auto_sibling":
        plan = replace(
            plan,
            assumptions=(
                *plan.assumptions,
                "Auto-loaded sibling quant_model_description.json from checkpoint directory (pass --no-quant-desc to disable).",
            ),
        )
    return plan


def _paths_overlap(out: Path, protected: Path) -> bool:
    """Return True if output and protected input paths overlap in either direction."""
    pairs = (
        (out.resolve(strict=False), protected.resolve(strict=False)),
        (out.parent.resolve(strict=False) / out.name, protected.parent.resolve(strict=False) / protected.name),
    )
    return any(a.is_relative_to(b) or b.is_relative_to(a) for a, b in pairs)


def _require_ownership_manifest(out: Path) -> None:
    """Require an existing scaffold ownership manifest before --force overwrites a non-empty directory."""
    candidates = [
        p for p in (out / SCAFFOLD_OWNERSHIP_MANIFEST, out / "manifest.json")
        if p.exists() or p.is_symlink()
    ]
    if not candidates:
        raise ValueError(
            f"--force refuses to overwrite non-empty --out without an ownership manifest "
            f"({SCAFFOLD_OWNERSHIP_MANIFEST} or manifest.json with schema {SCAFFOLD_SCHEMA!r})"
        )
    last_err = ""
    for candidate in candidates:
        if candidate.is_symlink() or not candidate.is_file():
            last_err = f"{candidate.name} must be a regular file"
            continue
        try:
            raw = safe_read_bounded(candidate, root=out, max_bytes=64 * 1024)
        except TimeoutError:
            raise
        except OSError as exc:
            raise ValueError(f"unable to read scaffold ownership manifest {candidate.name}: {exc}") from exc
        if raw.truncated:
            last_err = f"{candidate.name} exceeds manifest size limit"
            continue
        try:
            doc = load_json(raw.data, max_bytes=64 * 1024)
        except ValueError as exc:
            raise ValueError(f"invalid JSON in scaffold ownership manifest {candidate.name}: {exc}") from exc
        if isinstance(doc, dict) and doc.get("schema") in {SCAFFOLD_SCHEMA, SCAFFOLD_BATCH_SCHEMA}:
            return
        last_err = f"{candidate.name} does not declare schema {SCAFFOLD_SCHEMA!r}"
    raise ValueError(f"--force refuses to overwrite non-empty --out: {last_err}")


def _write_ownership_manifest(stage: Path, *, mode: Literal["single", "batch"], sku: str) -> None:
    _write_json(stage / SCAFFOLD_OWNERSHIP_MANIFEST, {
        "schema": SCAFFOLD_SCHEMA,
        "owner": "mindie_agent.kernel.scaffold",
        "mode": mode,
        "sku": sku,
    })


def _collect_protected_paths(
    configs: Sequence[Path],
    quant_descs: Sequence[Path | None],
    traces: Sequence[Path | None],
    *,
    auto_quant_desc: bool,
    extra_paths: Sequence[Path | None] = (),
) -> tuple[Path, ...]:
    protected: list[Path] = []
    for cfg in configs:
        protected.append(cfg)
        if cfg.is_dir():
            cfg_file = cfg / "config.json"
            if cfg_file.exists():
                protected.append(cfg_file)
            if auto_quant_desc:
                sibling = cfg / "quant_model_description.json"
                if sibling.exists():
                    protected.append(sibling)
        elif auto_quant_desc:
            sibling = cfg.absolute().parent / "quant_model_description.json"
            if sibling.exists():
                protected.append(sibling)
    for q in quant_descs:
        if q is not None:
            protected.append(q)
    for tr in traces:
        if tr is not None:
            protected.append(tr)
            if tr.is_dir():
                for rel in (
                    Path("kernel_details.csv"),
                    Path("op_summary.csv"),
                    Path("ASCEND_PROFILER_OUTPUT") / "kernel_details.csv",
                    Path("ASCEND_PROFILER_OUTPUT") / "op_summary.csv",
                ):
                    cand = tr / rel
                    if cand.exists():
                        protected.append(cand)
    for extra in extra_paths:
        if extra is not None:
            protected.append(extra)
    return tuple(protected)


@contextmanager
def _output(
    out: Path,
    *,
    force: bool = False,
    protected_paths: Sequence[Path] = (),
) -> Iterator[Path]:
    """Publish atomically, rejecting symlinks, input/output overlaps, and unowned non-empty dirs."""
    if out.is_symlink():
        raise ValueError("--out must not be a symlink")
    for inp in protected_paths:
        if _paths_overlap(out, inp):
            raise ValueError(
                f"--out ({out}) must not overlap with input path ({inp}) in either direction"
            )
    if out.exists() and not out.is_dir():
        raise ValueError("--out must be a new or empty directory")
    non_empty = out.exists() and any(out.iterdir())
    if non_empty and not force:
        raise ValueError("--out must be a new or empty directory (pass --force to overwrite)")
    if non_empty:
        _require_ownership_manifest(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".kernel-") as tmp:
        stage = Path(tmp)
        yield stage
        if out.exists():
            backup = out.parent / f".kernel-prev-{uuid.uuid4().hex}"
            out.replace(backup)
            try:
                stage.replace(out)
            except BaseException:
                backup.replace(out)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            stage.replace(out)


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _render(
    plan: ScaffoldPlan,
    stage: Path,
    out: Path,
    *,
    backend: KernelBackend = KernelBackend.DIRECT_ELF,
) -> ScaffoldResult:
    schema = Path(f"release_{plan.model}_dropin") / "manifest.schema.json"
    (stage / "tracks").mkdir(parents=True)
    (stage / schema.parent).mkdir()
    _write_ownership_manifest(stage, mode="single", sku=plan.sku)
    _write_json(stage / "scaffold_plan.json", asdict(plan))
    _write_json(
        stage / schema,
        dropin_manifest_v2(plan, backend=backend, purpose=BuildPurpose.RELEASE),
    )
    (stage / "tracks" / "CAMPAIGN_PROCEDURE.md").write_text(
        _campaign_procedure_md(plan), encoding="utf-8", newline="\n",
    )
    briefs = []
    plan_role: RuntimeRole = plan.runtime_spec.role if plan.runtime_spec is not None else "main"
    for track in plan.tracks:
        path = Path("tracks") / f"{track.region}_brief.md"
        (stage / path).write_text(_brief(plan, track), encoding="utf-8", newline="\n")
        _write_json(
            stage / "tracks" / f"{track.region}_physics.template.json",
            _physics_template(track, plan.workload, role=plan_role),
        )
        briefs.append(str(out / path))
    if plan.trace is not None:
        (stage / "tracks" / "hotspot_ranking.md").write_text(
            _hotspot_ranking_md(plan), encoding="utf-8", newline="\n",
        )
        unmodeled_set = set(plan.trace.unmodeled_hotspots)
        for hotspot in plan.trace.hotspots:
            if hotspot.unmodeled and hotspot.track_id in unmodeled_set:
                h_path = Path("tracks") / f"{hotspot.track_id}_brief.md"
                (stage / h_path).write_text(_trace_hotspot_brief(plan, hotspot), encoding="utf-8", newline="\n")
                briefs.append(str(out / h_path))
    return ScaffoldResult(plan.model, plan.sku, str(out / "scaffold_plan.json"), tuple(briefs), str(out / schema))


def scaffold(
    model_config: Path, peaks: SiliconPeaks, out: Path, *, quant_desc: Path | None = None,
    phase: Literal["decode", "prefill"] | None = None, tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False, trace_path: Path | None = None,
    sequences: int | None = None, state_dtype: str | None = None,
    state_writes_per_step: int | None = None,
    role: RuntimeRole | None = None,
    runtime_spec: ResolvedRuntimeSpec | None = None,
    runtime_spec_path: Path | None = None,
) -> ScaffoldResult:
    resolved_spec = runtime_spec if runtime_spec is not None else (
        _load_runtime_spec_file(runtime_spec_path) if runtime_spec_path is not None else None
    )
    protected = _collect_protected_paths(
        (model_config,), (quant_desc,), (trace_path,),
        auto_quant_desc=auto_quant_desc, extra_paths=(runtime_spec_path,),
    )
    with _output(out, force=force, protected_paths=protected) as stage:
        return _render(
            _compile_plan(
                model_config, peaks, quant_desc, phase, tokens, context,
                auto_quant_desc=auto_quant_desc, trace_path=trace_path,
                sequences=sequences, state_dtype=state_dtype,
                state_writes_per_step=state_writes_per_step,
                role=role,
                runtime_spec=resolved_spec,
            ),
            stage, out,
        )


def scaffold_batch(
    configs: Sequence[Path], peaks: SiliconPeaks, out: Path, *, descriptions: Sequence[Path] = (),
    phase: Literal["decode", "prefill"] | None = None, tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False, trace_path: Path | None = None,
    trace_paths: Sequence[Path] = (),
    sequences: int | None = None, state_dtype: str | None = None,
    state_writes_per_step: int | None = None,
    role: RuntimeRole | None = None,
    runtime_spec: ResolvedRuntimeSpec | None = None,
    runtime_spec_path: Path | None = None,
) -> ScaffoldBatch | ScaffoldResult:
    """Pair quantization and trace files by checkpoint directory, never by flag order."""
    if trace_path is not None and trace_paths:
        raise ValueError("specify either trace_path or trace_paths, not both")
    if len(configs) == 1 and len(descriptions) <= 1 and len(trace_paths) <= 1:
        single_trace = trace_path if trace_path is not None else (trace_paths[0] if trace_paths else None)
        return scaffold(
            configs[0], peaks, out, quant_desc=descriptions[0] if descriptions else None,
            phase=phase, tokens=tokens, context=context, auto_quant_desc=auto_quant_desc, force=force,
            trace_path=single_trace, sequences=sequences, state_dtype=state_dtype,
            state_writes_per_step=state_writes_per_step,
            role=role,
            runtime_spec=runtime_spec, runtime_spec_path=runtime_spec_path,
        )
    if len(configs) > 1 and trace_path is not None:
        raise ValueError(
            "cannot apply a single --trace to multiple batch checkpoints; "
            "pair per-model traces by checkpoint directory or scaffold each model separately"
        )
    resolved_spec = runtime_spec if runtime_spec is not None else (
        _load_runtime_spec_file(runtime_spec_path) if runtime_spec_path is not None else None
    )
    resolved_configs = [_resolve_model_config(p) for p in configs]
    parents = [p.absolute().parent for p in resolved_configs]
    quant = {p.absolute().parent: p for p in descriptions}
    if (not resolved_configs or len(quant) != len(descriptions) or any(parents.count(k) != 1 for k in quant)):
        raise ValueError("each batch --quant-desc must belong to exactly one model directory")
    traces_by_parent = {p.absolute().parent: p for p in trace_paths}
    if trace_paths and (
        len(traces_by_parent) != len(trace_paths)
        or len(traces_by_parent) != len(resolved_configs)
        or any(parents.count(k) != 1 for k in traces_by_parent)
    ):
        raise ValueError("batch trace_paths must provide one trace per checkpoint directory")
    protected = _collect_protected_paths(
        configs, descriptions, (trace_path, *trace_paths),
        auto_quant_desc=auto_quant_desc, extra_paths=(runtime_spec_path,),
    )
    results = []
    index: dict[str, str] = {}
    with _output(out, force=force, protected_paths=protected) as stage:
        for path, parent in zip(resolved_configs, parents, strict=True):
            plan = _compile_plan(
                path, peaks, quant.get(parent), phase, tokens, context,
                auto_quant_desc=auto_quant_desc, trace_path=traces_by_parent.get(parent),
                sequences=sequences, state_dtype=state_dtype,
                state_writes_per_step=state_writes_per_step,
                role=role,
                runtime_spec=resolved_spec,
            )
            if plan.model in index:
                raise ValueError(f"duplicate batch model name: {plan.model}")
            results.append(_render(plan, stage / plan.model, out / plan.model))
            index[plan.model] = f"{plan.model}/scaffold_plan.json"
        _write_ownership_manifest(stage, mode="batch", sku=peaks.sku)
        _write_json(stage / "scaffold_plan.json", {
            "schema": SCAFFOLD_BATCH_SCHEMA, "sku": peaks.sku, "models": index,
        })
    return ScaffoldBatch(peaks.sku, str(out / "scaffold_plan.json"), tuple(results))
