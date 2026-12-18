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
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.kernel import (
    ABLATION_PIPES,
    MicrokernelKind,
    Regime,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconPeaks,
    SiliconTier,
    StageTiming,
    StrategyKind,
    SublayerBudgetSpec,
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
    FeedForward,
    LayerGroup,
    RegionKind,
    StateAttention,
    WeightType,
    inspect_model,
)
from mindie_agent.kernel.region_math import Workload, WorkTerm, region_terms

DslTier = Literal["direct_elf_c_api", "tilelang_or_triton"]
RecoverableBasis = Literal["observed_pipe_headroom", "heuristic_priority_only"]
SCAFFOLD_SCHEMA = "mindie-kernel-scaffold/1"
SCAFFOLD_BATCH_SCHEMA = "mindie-kernel-scaffold-batch/1"
SCAFFOLD_OWNERSHIP_MANIFEST = ".mindie_scaffold_manifest.json"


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
    """Model-agnostic trace-discovered hotspot family ranked by recoverable latency & kernel share."""

    track_id: str
    family: str
    label: str
    total_us: float
    call_count: int
    mean_us: float
    kernel_time_share_pct: float
    wall_occupancy_pct: float | None
    recoverable_us_est: float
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


def _assets(kind: RegionKind, sku: str) -> tuple[str, ...]:
    assets = [
        "kernel/native/acl_graph_elf_launcher.cpp",
        "kernel/native/cycle_timer.hpp",
        "kernel/target_kit/direct_elf_harness.py",
        "kernel/target_kit/linearity_sweeper.py",
        "kernel/target_kit/stride_diagnostic.py",
    ]
    if sku == "Ascend950DT_9582":
        assets.extend((
            "kernel/native/a5_tile_primitives.hpp",
            "kernel/native/schedule_skeletons.hpp",
        ))
    if kind in (RegionKind.GDN, RegionKind.KDA):
        assets.append("kernel/target_kit/stateful_verify.py")
    return tuple(assets)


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


def _schedules(
    shape: FeedForward | StateAttention | Attention, work: Workload, peaks: SiliconPeaks,
    floor: float, read: float, cube: float, write: float,
) -> tuple[ScheduleCandidate, ...]:
    """Three-stage pipeline fill and drain with reads and writes sharing one HBM bus."""
    if isinstance(shape, Attention):
        extent = work.context + work.tokens // work.sequences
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
            ScheduleStatus.REJECTED, f"{action}. Tile {tile}, {tiles} tiles in {waves} waves.",
        ))
    best = min(range(len(candidates)), key=lambda i: candidates[i].predicted_projected_us)
    return tuple(replace(
        c, status=ScheduleStatus.SELECTED if i == best else ScheduleStatus.REJECTED,
        reason=c.reason + (" Lowest projected time, benchmark first." if i == best
                           else " No projected advantage. Revisit after measuring fill and drain."),
    ) for i, c in enumerate(candidates))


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


def _union_intervals_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0.0
    for lo, hi in ordered[1:]:
        if lo > end:
            total += end - start
            start = lo
        end = max(end, hi)
    return total + (end - start)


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


@dataclass(slots=True)
class _TraceOpAccum:
    calls: int
    dur_us: float
    core_dur: dict[str, float]
    pipe_num: float
    pipe_den: float


def analyze_trace_hotspots(
    trace_path: Path,
    tracks: Sequence[RegionTrack] = (),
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
    family_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)

    intervals: list[tuple[float, float]] = []
    timestamped_rows = 0
    total_rows = 0
    total_kernel_us = 0.0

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
        if not dur_col or not (name_col or type_col):
            raise ValueError(
                f"unsupported Ascend trace CSV columns in {csv_path.name}; "
                "expected Duration(us)/Task Duration(us) and Name/Op Name or Type/OP Type"
            )
        present_pipe_cols = tuple(c for c in _PIPE_RATIO_COLUMNS if c in cols)

        for row in reader:
            dur = _parse_optional_float(row.get(dur_col))
            if dur is None or dur <= 0.0:
                continue
            k_name = (row.get(name_col) or "").strip() if name_col else ""
            k_type = (row.get(type_col) or "").strip() if type_col else ""
            if not k_name and not k_type:
                continue
            core = ((row.get(core_col) or "").strip() if core_col else "") or "UNKNOWN"
            start = _parse_optional_float(row.get(start_col)) if start_col else None
            interval: tuple[float, float] | None = None
            if start is not None and start >= 0.0:
                interval = (start, start + dur)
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
    step_wall_us: float | None = _union_intervals_us(intervals) if complete_timestamps else None
    unsorted_tracks: list[TraceHotspotTrack] = []
    for family, dur in family_dur.items():
        calls = family_calls[family]
        mean_us = dur / calls
        kernel_share = dur / total_kernel_us * 100.0
        wall_occ: float | None = (
            _union_intervals_us(family_intervals[family]) / step_wall_us * 100.0
            if step_wall_us is not None and step_wall_us > 0.0
            else None
        )
        pipe_den = family_pipe_den.get(family, 0.0)
        peak_util = (family_pipe_num[family] / pipe_den) if pipe_den > 0.0 else None
        if peak_util is not None:
            recoverable = dur * max(0.0, 1.0 - peak_util)
            basis: RecoverableBasis = "observed_pipe_headroom"
        else:
            recoverable = dur * (0.50 if mean_us < LAUNCH_CUT_US else 0.30)
            basis = "heuristic_priority_only"

        core_durs = family_core_dur[family]
        dom_core = max(core_durs, key=core_durs.__getitem__)
        dsl_tier, dsl_rationale = _recommend_trace_dsl(family, core_durs)
        matched_region, is_ambiguous = _match_family_to_region(family, tracks)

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
        ))

    def _is_tail_catchall(h: TraceHotspotTrack) -> bool:
        if h.family != "other_vector_memory":
            return False
        top_single_share = (h.top_ops[0].total_us / total_kernel_us * 100.0) if h.top_ops else 0.0
        return not (h.kernel_time_share_pct >= 25.0 or top_single_share >= 5.0)

    ranked = tuple(
        replace(item, rank=idx)
        for idx, item in enumerate(
            sorted(
                unsorted_tracks,
                key=lambda h: (_is_tail_catchall(h), -h.recoverable_us_est, -h.total_us, h.family),
            ),
            start=1,
        )
    )
    unmodeled_ids: list[str] = []
    for item in ranked:
        if not item.unmodeled:
            continue
        if item.family == "other_vector_memory":
            if not _is_tail_catchall(item):
                unmodeled_ids.append(item.track_id)
        elif item.kernel_time_share_pct >= 3.0 or item.recoverable_us_est >= 100.0:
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


def build_plan(
    model: str, architecture: Architecture, peaks: SiliconPeaks, work: Workload, checkpoint: dict[str, str],
    *, trace_path: Path | None = None,
) -> ScaffoldPlan:
    if (architecture.max_position_embeddings and
            work.context + work.tokens // work.sequences > architecture.max_position_embeddings):
        raise ValueError("workload exceeds max_position_embeddings")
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
        trace_summary = analyze_trace_hotspots(trace_path, tracks)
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
                    trace_kernel_time_share_pct=hit.kernel_time_share_pct,
                    trace_wall_occupancy_pct=hit.wall_occupancy_pct,
                    trace_recoverable_us_est=hit.recoverable_us_est,
                    trace_rank=hit.rank,
                ))
            else:
                annotated.append(track)
        tracks = annotated

    assumptions = [
        "Per main text layer, TP=EP=PP=1. Exclude draft and vision. Decode uses one query per sequence. "
        "Prefill uses one causal sequence. Context counts previously cached tokens.",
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
        wall_note = (
            f"{trace_summary.step_wall_us:.1f} us union wall"
            if trace_summary.step_wall_us is not None
            else "union wall unavailable (incomplete timestamps)"
        )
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
        "2. Compare >= 2 distinct schedules mathematically before fusion (admit MegaKernel when recoverable fusion dividend "
        "`(T_best_unfused - T_proj_mega) / T_best_unfused >= 10%`) and lock the recommended DSL tier.",
        "",
        "## Phase 1 — Standalone Microkernel Saturation FIRST",
        "3. Saturate the dominant standalone primitive (Cube MFU >= 80% or HBM Gather/Vector MBU >= 60%) on exact geometry "
        "before cross-op fusion. For small-M tall-K shapes that cannot saturate AIC/AIV cores without splitting K, use a "
        "validated `SplitKReductionSpec` (`split_k_reduction` with explicit `partial_stage` + `reduce_stage` and "
        "`handoff_bytes / stage_hbm_bytes <= 0.05`, waiving only the single reduction barrier).",
        "",
        "## Phase 2 — Pipelined Fusion, 5-PIPE Ablation, PcSourceMapper & Verification",
        f"4. Fuse without serial multi-barrier wrappers. Run **5-PIPE ablation** ({pipe_list}) via "
        "`mindie-agent kernel build --ablate-all` and `mindie-agent kernel diagnose --ablation-json` to isolate pipe stalls, "
        "and use **`PcSourceMapper`** (`mindie-agent kernel diagnose --fault-log`) on any device/AICORE fault.",
        "5. Verify numerical parity (`rel_l2/cosine`, zero NaN/Inf on both baseline and candidate, `checked_outputs >= 1` — "
        "never split kernels for engineering convenience or rigid bit-exact FP reassociation), deterministic eager-vs-graph "
        "replay, sublayer dispatch/cut contract (`Residual_in -> Residual_out`, `standalone_glue_count=0`), and 2D "
        "`(context x batch)` linearity (`>= 0.75` adjacent efficiency along every swept axis, matched baseline, zero fallback).",
        "",
        "## Two-Tier Acceptance (Decoupled Promotion vs Silicon Ceiling)",
        "- **Tier-A Promotion Readiness (`promotion_verdict == PASS`)**: execution identity + >= 4 balanced AB/BA blocks "
        "(speedup >= 1.15x, or strict wall+launch reduction >= 1.02x, order effect <= 10%) + measured numerical parity + "
        "verified eager-vs-graph replay + physically consistent scorecard/sublayer/overlap. Promote and compound verified wins "
        "even when Generation-1 sits below Tier-B (`EVOLVE_HEADROOM`); revert only on failed Promotion Gate.",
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
        rec = t.trace_recoverable_us_est or 0.0
        occ_note = (
            f", {t.trace_wall_occupancy_pct:.2f}% union wall occupancy"
            if t.trace_wall_occupancy_pct is not None
            else ""
        )
        trace_lines.extend((
            "", "## Observed trace telemetry", "",
            f"Rank #{t.trace_rank} in trace: {t.trace_total_us:.2f} µs ({t.trace_kernel_time_share_pct:.2f}% kernel share{occ_note}), "
            f"estimated recoverable headroom {rec:.2f} µs.",
        ))
        if plan.trace and plan.trace.unmodeled_hotspots:
            trace_lines.append(
                f"Also surfaced unmodeled hotspot track(s) from the same trace: "
                f"{', '.join(plan.trace.unmodeled_hotspots)} (see `tracks/hotspot_ranking.md`)."
            )

    rows = [
        f"# {plan.model} / {t.region}", "",
        f"{plan.sku} · {work.phase} · {work.tokens} tokens · {work.context} cached tokens per sequence",
        f"Main layers (zero-based) {', '.join(map(str, t.layer_ids))}. Keep the input layout and precision fixed.",
        f"Recommended DSL tier: `{t.dsl_tier}` — {t.dsl_rationale}.",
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
    rows = [
        f"# {plan.model} / {h.track_id} (Trace-Discovered Hotspot)", "",
        f"{plan.sku} · {work.phase} · {work.tokens} tokens · {work.context} cached tokens per sequence",
        f"Semantic family: **{h.label}** (`{h.family}`) · Priority rank: **#{h.rank}**{ambig_note} · "
        f"Recommended DSL tier: `{h.dsl_tier}` — {h.dsl_rationale}.",
        "", "## Observed trace profile", "",
        f"- Total kernel time: **{h.total_us:.2f} µs** ({h.kernel_time_share_pct:.2f}% kernel share; {occ_str}), "
        f"{h.call_count} calls (mean {h.mean_us:.2f} µs/call).",
        f"- Dominant hardware core: `{h.dominant_core}` (mix: {core_str}); observed peak pipe util: {pipe_str}.",
        f"- Estimated recoverable latency: **{h.recoverable_us_est:.2f} µs** (basis: `{h.recoverable_basis}`).",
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
        "- **Phase 1**: Saturate the dominant standalone primitive (Cube MFU >= 80% or HBM Gather/Vector MBU >= 60%) first.",
        f"- **Phase 2**: Fuse without serial multi-barrier wrappers, run **5-PIPE ablation** ({pipe_list}) and "
        "**`PcSourceMapper`**, and verify via `mindie-universal-bench/1` (`evaluate_universal_bench()`).",
        "",
    ]
    return "\n".join(rows)


def _hotspot_ranking_md(plan: ScaffoldPlan) -> str:
    assert plan.trace is not None
    t = plan.trace
    wall_str = f"{t.step_wall_us:.2f} µs union wall" if t.step_wall_us is not None else "union wall n/a"
    rows = [
        f"# {plan.model} — Trace-Driven Hotspot Ranking", "",
        f"SKU: `{plan.sku}` · Phase: `{plan.workload.phase}` · Trace: `{Path(t.trace_path).name}` "
        f"(sha256 `{t.trace_sha256[:16]}...`, {t.kernel_rows} kernels, "
        f"{t.total_kernel_us:.2f} µs sum / {wall_str}).",
        "",
        "| Rank | Track | Family | Modeled? | Total µs | Kernel Share | Wall Occupancy | Peak Pipe | Recoverable µs | Basis | Recommended DSL | Top Op |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        *(
            f"| {h.rank} | `{h.track_id}` | {h.label} | "
            f"{'config:' + h.matched_config_region if not h.unmodeled else ('AMBIGUOUS' if h.ambiguous else 'UNMODELED')} "
            f"| {h.total_us:.2f} | {h.kernel_time_share_pct:.2f}% | "
            f"{f'{h.wall_occupancy_pct:.2f}%' if h.wall_occupancy_pct is not None else 'n/a'} | "
            f"{f'{h.peak_pipe_util:.1%}' if h.peak_pipe_util is not None else 'n/a'} "
            f"| {h.recoverable_us_est:.2f} | `{h.recoverable_basis}` | `{h.dsl_tier}` | "
            f"{h.top_ops[0].op_type if h.top_ops else 'n/a'} |"
            for h in t.hotspots
        ),
        "",
    ]
    return "\n".join(rows)


def _physics_template(t: RegionTrack, work: Workload) -> dict[str, object]:
    """Leave every unobserved measurement and unmodeled pipe explicitly unset."""
    return {
        "schema": "mindie-kernel-physics/1", "run": None, "source_sha256": None,
        "regions": [{
            "role": "main", "phase": work.phase, "region": t.region, "bucket": work.tokens,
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


def _manifest(plan: ScaffoldPlan) -> dict[str, object]:
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}

    def record(fields: dict[str, object]) -> dict[str, object]:
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    kernels: dict[str, object] = {}
    for t in plan.tracks:
        kernels[t.region] = record({
            "file": {"type": "string", "pattern": r"^bin/[A-Za-z0-9_-]+\.elf$"},
            "abi": digest, "sha256": digest, "physics_sha256": digest,
            "schedule_id": {"enum": [s.schedule_id for s in t.schedules]},
            "layers": {"const": list(t.layer_ids)},
        })
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{plan.model} Direct-ELF release",
        **record({
            "schema": {"const": "mindie-kernel-dropin/1"}, "model": {"const": plan.model},
            "soc": {"const": plan.sku}, "scope": {"const": asdict(plan.workload)},
            "calibration_sha256": {"const": plan.peaks.calibration_sha256},
            "checkpoints": {"const": {plan.model: plan.checkpoint}}, "source_sha256": digest,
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


def _compile_plan(
    model_config: Path, peaks: SiliconPeaks, quant_desc: Path | None,
    phase: Literal["decode", "prefill"], tokens: int | None, context: int | None,
    *, auto_quant_desc: bool = True, trace_path: Path | None = None,
) -> ScaffoldPlan:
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
    architecture = inspect_model(config, description)
    raw_name = resolved_config.absolute().parent.name if resolved_config.name == "config.json" else resolved_config.stem
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-")[:100] or "model"
    count = tokens if tokens is not None else (96 if phase == "decode" else 12288)
    prefix = context if context is not None else (4096 if phase == "decode" else 0)
    if architecture.max_position_embeddings:
        if tokens is None and phase == "prefill":
            count = min(count, architecture.max_position_embeddings - prefix)
        if context is None and phase == "decode":
            prefix = min(prefix, architecture.max_position_embeddings - 1)
    plan = build_plan(name, architecture, peaks, Workload(phase, count, prefix), checkpoint, trace_path=trace_path)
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


def _render(plan: ScaffoldPlan, stage: Path, out: Path) -> ScaffoldResult:
    schema = Path(f"release_{plan.model}_dropin") / "manifest.schema.json"
    (stage / "tracks").mkdir(parents=True)
    (stage / schema.parent).mkdir()
    _write_ownership_manifest(stage, mode="single", sku=plan.sku)
    _write_json(stage / "scaffold_plan.json", asdict(plan))
    _write_json(stage / schema, _manifest(plan))
    (stage / "tracks" / "CAMPAIGN_PROCEDURE.md").write_text(
        _campaign_procedure_md(plan), encoding="utf-8", newline="\n",
    )
    briefs = []
    for track in plan.tracks:
        path = Path("tracks") / f"{track.region}_brief.md"
        (stage / path).write_text(_brief(plan, track), encoding="utf-8", newline="\n")
        _write_json(stage / "tracks" / f"{track.region}_physics.template.json", _physics_template(track, plan.workload))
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
    phase: Literal["decode", "prefill"] = "decode", tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False, trace_path: Path | None = None,
) -> ScaffoldResult:
    protected = _collect_protected_paths(
        (model_config,), (quant_desc,), (trace_path,), auto_quant_desc=auto_quant_desc,
    )
    with _output(out, force=force, protected_paths=protected) as stage:
        return _render(
            _compile_plan(
                model_config, peaks, quant_desc, phase, tokens, context,
                auto_quant_desc=auto_quant_desc, trace_path=trace_path,
            ),
            stage, out,
        )


def scaffold_batch(
    configs: Sequence[Path], peaks: SiliconPeaks, out: Path, *, descriptions: Sequence[Path] = (),
    phase: Literal["decode", "prefill"] = "decode", tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False, trace_path: Path | None = None,
    trace_paths: Sequence[Path] = (),
) -> ScaffoldBatch | ScaffoldResult:
    """Pair quantization and trace files by checkpoint directory, never by flag order."""
    if trace_path is not None and trace_paths:
        raise ValueError("specify either trace_path or trace_paths, not both")
    if len(configs) == 1 and len(descriptions) <= 1 and len(trace_paths) <= 1:
        single_trace = trace_path if trace_path is not None else (trace_paths[0] if trace_paths else None)
        return scaffold(
            configs[0], peaks, out, quant_desc=descriptions[0] if descriptions else None,
            phase=phase, tokens=tokens, context=context, auto_quant_desc=auto_quant_desc, force=force,
            trace_path=single_trace,
        )
    if len(configs) > 1 and trace_path is not None:
        raise ValueError(
            "cannot apply a single --trace to multiple batch checkpoints; "
            "pair per-model traces by checkpoint directory or scaffold each model separately"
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
        configs, descriptions, (trace_path, *trace_paths), auto_quant_desc=auto_quant_desc,
    )
    results = []
    index: dict[str, str] = {}
    with _output(out, force=force, protected_paths=protected) as stage:
        for path, parent in zip(resolved_configs, parents, strict=True):
            plan = _compile_plan(path, peaks, quant.get(parent), phase, tokens, context,
                                 auto_quant_desc=auto_quant_desc, trace_path=traces_by_parent.get(parent))
            if plan.model in index:
                raise ValueError(f"duplicate batch model name: {plan.model}")
            results.append(_render(plan, stage / plan.model, out / plan.model))
            index[plan.model] = f"{plan.model}/scaffold_plan.json"
        _write_ownership_manifest(stage, mode="batch", sku=peaks.sku)
        _write_json(stage / "scaffold_plan.json", {
            "schema": SCAFFOLD_BATCH_SCHEMA, "sku": peaks.sku, "models": index,
        })
    return ScaffoldBatch(peaks.sku, str(out / "scaffold_plan.json"), tuple(results))
