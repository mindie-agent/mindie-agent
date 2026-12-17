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

import hashlib
import json
import math
import re
import shutil
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.kernel import (
    MicrokernelKind,
    Regime,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconPeaks,
    SiliconTier,
    StrategyKind,
    SublayerBudgetSpec,
    sublayer_budget_spec,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.kernel.evaluate import (
    LAUNCH_CUT_US,
    MICROKERNEL_BARS,
    MIN_OVERLAP,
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


@dataclass(frozen=True, slots=True)
class PipelineBudget:
    """Trial ordering at calibrated p50 rates. None of these values are evidence."""
    read_us: float
    cube_us: float
    write_us: float
    ideal_overlap_ratio: float
    wall_limit_for_overlap_us: float
    next_step: Literal["review_fusion_boundary", "review_tile_schedule", "benchmark_tiles"]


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
    targets = GateTargets(gate_regime, metric, round(bar * 100), deadline, micro, MICROKERNEL_BARS[micro], budget)
    serial = read_us + projected_cube + write_us
    ideal = max(read_us + write_us, projected_cube, floor, peaks.mix_launch_us)
    overlap_limit = serial * (1 - targets.min_overlap_ratio)
    pipeline = PipelineBudget(
        read_us, projected_cube, write_us, max(0.0, 1 - ideal / serial), overlap_limit,
        "review_fusion_boundary" if ideal > overlap_limit else
        "review_tile_schedule" if projected > min(overlap_limit, deadline) else "benchmark_tiles",
    )
    attn = group.shape if isinstance(group.shape, Attention) else None
    return RegionTrack(
        name, group.shape.kind, group.layer_ids, group.shape,
        {t.component: t.dtype for t in terms if "." in t.component},
        group.precision.kv if attn else "", group.precision.indexer if attn and attn.budget else "",
        group.precision.fa_quant_type if attn else "", terms, flops, traffic, ai, ridge,
        min(1.0, ai / ridge), cube, hbm, floor, projected, regime, pipe, targets,
        pipeline, _assets(group.shape.kind, peaks.sku), schedules,
    )


def build_plan(
    model: str, architecture: Architecture, peaks: SiliconPeaks, work: Workload, checkpoint: dict[str, str],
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
        "Benchmark standalone and stage timings before promotion. A projected winner is only a trial order.",
    ]
    if any(g.precision.offsets or g.precision.scale_biases for g in architecture.groups):
        assumptions.append("Dynamic quantization counts declared FP32 offsets and scales. "
                           "TP1 reduces scale_bias partitions to one FP32 value per output before launch.")
    if peaks.sku != "Ascend950DT_9582":
        assumptions.append("A3 requires dequantization of floating 8-bit storage to BF16. "
                           "The lower bound excludes conversion work. Verify a compatible implementation first.")
    return ScaffoldPlan(
        "mindie-kernel-scaffold/1", model, architecture.model_type, architecture.hidden_size,
        architecture.num_hidden_layers, peaks.sku, peaks, work, checkpoint, tuple(assumptions), tuple(tracks),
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


def _brief(plan: ScaffoldPlan, t: RegionTrack) -> str:
    gate = t.gate_targets
    work = plan.workload
    comparator = "<=" if gate.regime is Regime.LAUNCH else ">="
    rows = [
        f"# {plan.model} / {t.region}", "",
        f"{plan.sku} · {work.phase} · {work.tokens} tokens · {work.context} cached tokens per sequence",
        f"Main layers (zero-based) {', '.join(map(str, t.layer_ids))}. Keep the input layout and precision fixed.",
        "", "## Per-layer budget", "",
        f"{t.total_flops:,} useful FLOPs, {t.compulsory_hbm_bytes:,} compulsory HBM bytes. "
        f"AI {t.arithmetic_intensity_flops_per_byte:.3f} FLOP/B, ridge {t.ridge_point_flops_per_byte:.3f}.",
        f"Cube {t.cube_floor_us:.4f} µs, HBM {t.hbm_floor_us:.4f} µs. "
        f"L* {t.l_star_us:.4f} µs ({t.regime}), MFU ceiling {t.theoretical_max_mfu:.2%}.",
        f"At p50 rates, read {t.pipeline.read_us:.4f} µs, Cube {t.pipeline.cube_us:.4f} µs, "
        f"write {t.pipeline.write_us:.4f} µs. With a shared HBM bus and ideal pipelining, "
        f"modeled overlap is at most {t.pipeline.ideal_overlap_ratio:.2%}. "
        f"These three stages need a wall time <= {t.pipeline.wall_limit_for_overlap_us:.4f} µs for "
        f"{gate.min_overlap_ratio:.0%} overlap.",
        f"Schedule archetype: {_schedule_archetype(t.geometry, work)}.",
        _sublayer_budget_note(gate.sublayer_budget),
        "",
        "| Component | Dtype | FLOPs | Read B | Write B |",
        "| --- | --- | ---: | ---: | ---: |",
        *(f"| {w.component} | {w.dtype} | {w.flops} | {w.read_bytes} | {w.write_bytes} |" for w in t.terms),
        "", "## Independent work orders", "",
        "1. Run 3-Way Stride Diagnostic first (Real Framework Stride vs Contiguous vs Sim L*). "
        "If real_stride / contiguous >= 1.25x, emit a paired CoDesignOrder (fix framework KV/tensor layout AND "
        "support native stride in kernel) — never prune a Sim-proven feature solely because the framework rejects it.",
        f"2. Benchmark the standalone {gate.microkernel} at matching geometry. "
        f"Require {'MFU' if gate.microkernel is MicrokernelKind.CUBE else 'MBU'} >= {gate.standalone_min:.0%}.",
        "3. Model >= 2 distinct schedules before fusion (admit MegaKernel when recoverable fusion dividend "
        "(T_best_unfused - T_proj_mega) / T_best_unfused >= 10%). No serial multi-barrier wrappers; zero global "
        "barriers between producer and consumer.",
        "4. Check numerical parity (judge Norm/RoPE/O_proj/ResidualAdd fusions by rel_l2/cosine tolerance + "
        "end-to-end accuracy parity — never split kernels for engineering convenience, small-op reuse, or rigid "
        "bit-exact FP reassociation), replay state, sublayer dispatch/cut contract (`sublayer_dispatches` + "
        "`sublayer_cuts`), and 2D (context x batch) linearity (>= 0.75 adjacent efficiency, zero certified fallback). "
        "Record cycle spans separately from release AB/BA timings.",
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
        rows.extend(("", "**Overlap risk.** All modeled schedules miss the minimum, even without fill and drain. "
                         "Verify omitted stages and the fusion boundary first. " + probe))
    elif t.pipeline.next_step == "review_tile_schedule":
        rows.extend(("", "**Schedule risk.** The fastest trial misses a modeled threshold. "
                         "Measure the last partial wave and tile handoffs before scaling out."))
    rows.extend((
        "", "## Acceptance", "",
        f"DeepSeek strict {gate.regime} requires {gate.metric} {comparator} {gate.required_pct:.2f}% "
        f"and measured time <= {gate.max_measured_us:.4f} µs (plus <= 1.25x projected_us on HBM decode). "
        f"Require overlap_ratio >= {gate.min_overlap_ratio:.2f} and fusion dividend capture >= 65% vs strong unfused.",
        "Reject >1 global barrier with exposed non-dominant share >15% (or any barrier with exposed >25%). "
        f"Enforce `Residual_in -> Residual_out` dispatch contract (`{gate.sublayer_budget.sublayer_kind}`, "
        f"modeled <= {gate.sublayer_budget.max_total}, standalone_glue_count=0, core splits require "
        "global_barrier <= 5% handoff ratio or inter_device_collective). Keep rejected schedules and reasons.",
        f"Copy [the physics template]({t.region}_physics.template.json) to `$PHYSICS`. Fill in the run, source, "
        "standalone benchmark and measurements. Verify the bucket, 2D linearity sweep and schedule decision. "
        "Recompute L*, regime and projection with `mindie-agent sim formula-score` if Fixpipe or Vector changes "
        "the bound. Revert to the baseline on any failed gate.",
        "", "```sh",
        "mindie-agent kernel verify --bundle \"$BUNDLE\" --bench-mode steady --timings \"$TIMINGS\" "
        "--physics \"$PHYSICS\" --json", "```", "",
        "## Packaged target kit & native templates", "",
        "All templates are self-contained inside `mindie_agent/` (compile on target; no binaries bundled).",
        *(f"- `mindie_agent/{path}`" for path in t.shared_assets), "",
    ))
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
    *, auto_quant_desc: bool = True,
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
    plan = build_plan(name, architecture, peaks, Workload(phase, count, prefix), checkpoint)
    if quant_source == "auto_sibling":
        plan = replace(
            plan,
            assumptions=(
                *plan.assumptions,
                "Auto-loaded sibling quant_model_description.json from checkpoint directory (pass --no-quant-desc to disable).",
            ),
        )
    return plan


@contextmanager
def _output(out: Path, *, force: bool = False) -> Iterator[Path]:
    """Publish the entire batch atomically without replacing another worker's files unless --force."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError("--out must be a new or empty directory")
    non_empty = out.exists() and any(out.iterdir())
    if non_empty and not force:
        raise ValueError("--out must be a new or empty directory (pass --force to overwrite)")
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
    _write_json(stage / "scaffold_plan.json", asdict(plan))
    _write_json(stage / schema, _manifest(plan))
    briefs = []
    for track in plan.tracks:
        path = Path("tracks") / f"{track.region}_brief.md"
        (stage / path).write_text(_brief(plan, track), encoding="utf-8", newline="\n")
        _write_json(stage / "tracks" / f"{track.region}_physics.template.json", _physics_template(track, plan.workload))
        briefs.append(str(out / path))
    return ScaffoldResult(plan.model, plan.sku, str(out / "scaffold_plan.json"), tuple(briefs), str(out / schema))


def scaffold(
    model_config: Path, peaks: SiliconPeaks, out: Path, *, quant_desc: Path | None = None,
    phase: Literal["decode", "prefill"] = "decode", tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False,
) -> ScaffoldResult:
    with _output(out, force=force) as stage:
        return _render(
            _compile_plan(model_config, peaks, quant_desc, phase, tokens, context, auto_quant_desc=auto_quant_desc),
            stage, out,
        )


def scaffold_batch(
    configs: Sequence[Path], peaks: SiliconPeaks, out: Path, *, descriptions: Sequence[Path] = (),
    phase: Literal["decode", "prefill"] = "decode", tokens: int | None = None, context: int | None = None,
    auto_quant_desc: bool = True, force: bool = False,
) -> ScaffoldBatch | ScaffoldResult:
    """Pair quantization files by checkpoint directory, never by flag order."""
    if len(configs) == 1 and len(descriptions) <= 1:
        return scaffold(
            configs[0], peaks, out, quant_desc=descriptions[0] if descriptions else None,
            phase=phase, tokens=tokens, context=context, auto_quant_desc=auto_quant_desc, force=force,
        )
    resolved_configs = [_resolve_model_config(p) for p in configs]
    parents = [p.absolute().parent for p in resolved_configs]
    quant = {p.absolute().parent: p for p in descriptions}
    if (not resolved_configs or len(quant) != len(descriptions) or any(parents.count(k) != 1 for k in quant)):
        raise ValueError("each batch --quant-desc must belong to exactly one model directory")
    results = []
    index: dict[str, str] = {}
    with _output(out, force=force) as stage:
        for path, parent in zip(resolved_configs, parents, strict=True):
            plan = _compile_plan(path, peaks, quant.get(parent), phase, tokens, context,
                                 auto_quant_desc=auto_quant_desc)
            if plan.model in index:
                raise ValueError(f"duplicate batch model name: {plan.model}")
            results.append(_render(plan, stage / plan.model, out / plan.model))
            index[plan.model] = f"{plan.model}/scaffold_plan.json"
        _write_json(stage / "scaffold_plan.json", {
            "schema": "mindie-kernel-scaffold-batch/1", "sku": peaks.sku, "models": index,
        })
    return ScaffoldBatch(peaks.sku, str(out / "scaffold_plan.json"), tuple(results))
