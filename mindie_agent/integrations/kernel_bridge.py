# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Target-local artifact intake and lazy bridges into the isolated kernel engine."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, Protocol, TypeAlias, TypeVar, cast

from mindie_agent.contracts.codec import IRCodec, load_json
from mindie_agent.contracts.kernel import (
    CANONICAL_SKUS,
    KERNEL_CODEC,
    BenchMode,
    BiuReport,
    BiuStart,
    BlockKernelDispatch,
    BuildArtifact,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    Capability,
    CollectiveCutCategory,
    CubeRate,
    CutJustification,
    DevicePlan,
    DeviceVerification,
    DispatchRole,
    ElfKind,
    Envelope,
    GateCode,
    KernelBackend,
    KernelCutSpec,
    KernelScope,
    Lane,
    LinearityPoint,
    MatchStatus,
    Memory,
    MicrokernelBenchmark,
    MicrokernelKind,
    MultiRegionTimingRun,
    ParameterABI,
    Peak,
    PhysicsReport,
    PhysicsTarget,
    QualityPair,
    QualityRun,
    RegionSpec,
    ResolvedRuntimeSpec,
    ResourcePlan,
    Role,
    ScheduleCandidate,
    ScheduleStatus,
    ServiceTraceDelta,
    SiliconPeaks,
    SiliconTier,
    StageTiming,
    StrategyKind,
    SublayerKind,
    TargetEnvironmentCapability,
    TimingRun,
    Verdict,
    require_canonical_sku,
    require_sha256,
    resolve_scaffold_sku,
)
from mindie_agent.contracts.reconciliation import ReconciliationScope
from mindie_agent.contracts.sanitizer import (
    ALLOWED_INSTRUMENTATION_DELTA,
    SanitizerCheckEvaluation,
    SanitizerGateSummary,
    SanitizerImageIdentity,
    SanitizerRequiredCheck,
    SanitizerRunReport,
    VerificationScope,
)
from mindie_agent.core.artifacts import RunArtifactRef, VerifiedRunArtifact
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline

_JsonValue: TypeAlias = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]


class _CycleSpan(Protocol):
    @property
    def phase(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def start_tick(self) -> int: ...

    @property
    def end_tick(self) -> int: ...


def silicon_peaks(sku: str) -> SiliconPeaks:
    """Load certified per-die ceilings and measured p50 rates from the sealed Sim table."""
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.primitives import load_primitives

    canonical = resolve_scaffold_sku(sku)
    table = load_primitives(canonical, require_calibrated=True)
    if table.sku != canonical:
        raise ValueError("calibration must be for the requested SKU")
    die = table.provenance.silicon_fingerprint
    cube = table.cell("P06_mmad")
    copy = table.cell("P01_datacopy")
    rates = tuple(
        CubeRate(mode, cube.certified_upper_capacity("cube_only_rate", mode=Slot.of(mode)) * die.aic_count,
                 cube.sim_rate_p50("cube_only_rate", mode=Slot.of(mode)) * die.aic_count)
        for mode in sorted(cube.modes) if cube.mode_status(Slot.of(mode)) == "calibrated"
    )
    return SiliconPeaks(
        canonical, table.envelope_sha256, rates, copy.certified_upper_capacity("hbm_read_bytes_per_s"),
        copy.sim_rate_p50("hbm_read_bytes_per_s"), copy.sim_rate_p50("hbm_write_bytes_per_s"),
        _number(table.cell("P15_rts_stars").parameters["min_kernel_floor_mix_ns"]) / 1000,
        die.aic_count, die.ub_bytes, die.l1_bytes,
    )


@dataclass(frozen=True, slots=True)
class SimFormulaScore:
    """Typed projection of Sim S5 Formula Roofline for kernel/integrations callers."""

    schema: str
    sku: str
    name: str
    regime: str
    dominant_pipe: str
    l_star_us: float
    projected_us: float
    cube_floor_us: float
    hbm_floor_us: float
    vector_floor_us: float
    fixpipe_floor_us: float
    compulsory_hbm_bytes: int
    total_flops: int
    ridge_point_flops_per_byte: float
    verdict: str
    measured_us: float | None = None

    def to_scorecard(self) -> Mapping[str, _JsonValue]:
        data: dict[str, _JsonValue] = {
            "schema": self.schema,
            "sku": self.sku,
            "name": self.name,
            "regime": self.regime,
            "dominant_pipe": self.dominant_pipe,
            "l_star_us": self.l_star_us,
            "projected_us": self.projected_us,
            "cube_floor_us": self.cube_floor_us,
            "hbm_floor_us": self.hbm_floor_us,
            "vector_floor_us": self.vector_floor_us,
            "fixpipe_floor_us": self.fixpipe_floor_us,
            "compulsory_hbm_bytes": self.compulsory_hbm_bytes,
            "total_flops": self.total_flops,
            "ridge_point_flops_per_byte": self.ridge_point_flops_per_byte,
            "verdict": self.verdict,
        }
        if self.measured_us is not None:
            data["measured_us"] = self.measured_us
        return data


def score_region_with_sim(
    *,
    name: str,
    sku: str,
    equations: Sequence[str],
    matrix_flops: Sequence[tuple[str, float]] = (),
    read_bytes: int = 0,
    write_bytes: int = 0,
    vector_ops_fp32: float = 0.0,
    fixpipe_bytes: float = 0.0,
    num_aic_tiles: int = 0,
    num_aiv_tiles: int = 0,
    cross_core_barriers: int = 0,
    load_skew_ratio: float = 1.0,
    measured_us: float | None = None,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
) -> SimFormulaScore:
    """Evaluate a custom kernel or region directly via Sim S5 Formula Roofline (single source of truth)."""
    from mindie_agent.sim.modeling import (
        FormulaKernelSpec,
        FormulaTensorSpec,
        evaluate_formula_kernel,
        score_measured_kernel,
    )
    from mindie_agent.sim.modeling.formula_math import formula_precision
    from mindie_agent.sim.spec.overrides import UNSET

    canonical = resolve_scaffold_sku(sku)
    inputs = (FormulaTensorSpec("compulsory_read", (max(1, int(read_bytes)),), "uint8"),) if read_bytes > 0 else ()
    outputs = (FormulaTensorSpec("compulsory_write", (max(1, int(write_bytes)),), "uint8"),) if write_bytes > 0 else ()
    spec = FormulaKernelSpec(
        name=name,
        equations=tuple(equations),
        inputs=inputs,
        outputs=outputs,
        matrix_flops=tuple((formula_precision(p), float(f)) for p, f in matrix_flops),
        vector_ops_fp32=float(vector_ops_fp32),
        fixpipe_bytes=float(fixpipe_bytes),
        num_aic_tiles=int(num_aic_tiles),
        num_aiv_tiles=int(num_aiv_tiles),
        cross_core_barriers=int(cross_core_barriers),
        load_skew_ratio=float(load_skew_ratio),
    )
    result = evaluate_formula_kernel(spec, canonical)
    card = score_measured_kernel(result, UNSET if measured_us is None else float(measured_us), tier=tier.value)
    return SimFormulaScore(
        schema="mindie-sim.formula-score/1",
        sku=card.sku,
        name=card.name,
        regime=card.regime,
        dominant_pipe=card.dominant_pipe,
        l_star_us=card.l_star_us,
        projected_us=card.projected_us,
        cube_floor_us=card.cube_floor_us,
        hbm_floor_us=card.hbm_floor_us,
        vector_floor_us=card.vector_floor_us,
        fixpipe_floor_us=card.fixpipe_floor_us,
        compulsory_hbm_bytes=card.compulsory_hbm_bytes,
        total_flops=int(card.total_flops),
        ridge_point_flops_per_byte=card.ridge_point_flops_per_byte,
        verdict=card.verdict,
        measured_us=card.measured_us.value if card.measured_us.present else None,
    )


def stage_timings_from_cycle_spans(spans: Iterable[_CycleSpan]) -> tuple[StageTiming, ...]:
    """One launch and rank. Exclude waits, async envelopes and duplicate lane work."""
    from mindie_agent.kernel.evaluate import timed_stage
    from mindie_agent.profiler.analyze.cycle_ring import SYSTEM_CYCLE_HZ

    phases: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for span in spans:
        if span.kind == "work" and span.end_tick != span.start_tick:
            phases[span.phase].append((span.start_tick, span.end_tick))
    if not phases:
        raise ValueError("cycle ring has no measured work")
    origin = min(start for ranges in phases.values() for start, _ in ranges)
    ticks = SYSTEM_CYCLE_HZ / 1e6
    return tuple(
        timed_stage(name, tuple(((lo - origin) / ticks, (hi - origin) / ticks) for lo, hi in ranges))
        for name, ranges in sorted(phases.items())
    )


def _object(value: object, *keys: str) -> dict[str, _JsonValue]:
    if not isinstance(value, dict) or (keys and set(value) != set(keys)):
        raise ValueError(f"expected a JSON object with fields {keys}")
    return value


def _array(value: object) -> list[_JsonValue]:
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")
    return value


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _stages(row: dict[str, _JsonValue], ranks: frozenset[int]) -> tuple[StageTiming, ...]:
    if "cycle_ring" in row:
        from mindie_agent.profiler.analyze.cycle_ring import analyze_cycle_ring, decode_cycle_ring

        ring = decode_cycle_ring(_object(row["cycle_ring"]))
        analysis = analyze_cycle_ring(ring)
        if analysis.rank not in ranks:
            raise ValueError("cycle ring rank outside the device plan")
        if analysis.coverage_scope != "full_kernel_engines":
            raise ValueError("incomplete cycle ring coverage")
        ticks = max(lane.end_tick for lane in ring.lanes) - min(lane.begin_tick for lane in ring.lanes)
        if not math.isclose(ticks * 1e6 / ring.cycle_hz, _number(row["total_measured_us"]), abs_tol=1e6 / ring.cycle_hz):
            raise ValueError("cycle ring window differs from total_measured_us")
        return stage_timings_from_cycle_spans(s for lane in analysis.lanes for s in lane.spans)
    return tuple(
        StageTiming(_text(stage["name"]), _number(stage["stage_us"]))
        for item in _array(row["stage_timings_us"])
        for stage in (_object(item, "name", "stage_us"),)
    )


def _schedule(item: object) -> ScheduleCandidate:
    row = _object(item, "schedule_id", "strategy_kind", "predicted_l_star_us", "predicted_projected_us",
                  "predicted_overlap_ratio", "status", "reason")
    return ScheduleCandidate(
        _text(row["schedule_id"]), StrategyKind(_text(row["strategy_kind"])),
        _number(row["predicted_l_star_us"]), _number(row["predicted_projected_us"]),
        _number(row["predicted_overlap_ratio"]), ScheduleStatus(_text(row["status"])), _text(row["reason"]),
    )


def _physics_reports(
    raw: bytes, run: str, source: str, tier: SiliconTier, min_overlap: float, device: DeviceVerification,
) -> tuple[PhysicsReport, ...]:
    from mindie_agent.kernel.api import evaluate_physics

    doc = _object(load_json(raw, max_bytes=16 << 20), "schema", "run", "source_sha256", "regions")
    if (doc["schema"], doc["run"], doc["source_sha256"]) != ("mindie-kernel-physics/1", run, source):
        raise ValueError("physics schema, run or source differs from the device plan")
    reports = []
    for item in _array(doc["regions"]):
        row = _object(item)
        required = {
            "role", "phase", "region", "bucket", "scorecard", "global_barrier_count",
            "total_measured_us", "microkernel", "schedules",
            "cycle_ring" if "cycle_ring" in row else "stage_timings_us",
        }
        optional = {
            "scope", "has_comm", "unfused_best_us", "projected_mega_us",
            "linearity", "sublayer_kind", "sublayer_dispatches", "sublayer_cuts",
        }
        if not required.issubset(row) or not set(row).issubset(required | optional):
            raise ValueError(f"unexpected physics region fields: {sorted(set(row) - (required | optional))}")
        bucket, barriers = row["bucket"], row["global_barrier_count"]
        if type(bucket) is not int or type(barriers) is not int:
            raise ValueError("integer bucket and global_barrier_count required")
        target = PhysicsTarget(run, Role(_text(row["role"])), _text(row["phase"]), _text(row["region"]), bucket)
        micro = None
        if row["microkernel"] is not None:
            bench = _object(row["microkernel"], "benchmark_id", "kind", "floor_us", "measured_us")
            micro = MicrokernelBenchmark(
                _text(bench["benchmark_id"]), MicrokernelKind(_text(bench["kind"])),
                _number(bench["floor_us"]), _number(bench["measured_us"]),
            )
        scope = KernelScope(_text(row["scope"])) if "scope" in row else KernelScope.MEGAKERNEL
        has_comm = bool(row["has_comm"]) if "has_comm" in row else False
        if "has_comm" in row and not isinstance(row["has_comm"], bool):
            raise ValueError("has_comm must be a boolean")
        unfused_best = _number(row["unfused_best_us"]) if "unfused_best_us" in row and row["unfused_best_us"] is not None else None
        projected_mega = _number(row["projected_mega_us"]) if "projected_mega_us" in row and row["projected_mega_us"] is not None else None
        linearity_points: tuple[LinearityPoint, ...] = ()
        if "linearity" in row and row["linearity"] is not None:
            pts = []
            for pt_raw in _array(row["linearity"]):
                pt = _object(pt_raw)
                if "context" not in pt or "batch" not in pt:
                    raise ValueError("linearity point requires context and batch")
                ctx_val, batch_val = pt["context"], pt["batch"]
                if type(ctx_val) is not int or type(batch_val) is not int:
                    raise ValueError("linearity point requires integer context and batch")
                fell_back_val: bool = False
                if "fell_back" in pt:
                    raw_fb = pt["fell_back"]
                    if not isinstance(raw_fb, bool):
                        raise ValueError("linearity point fell_back must be a boolean")
                    fell_back_val = raw_fb
                variant_val: str = ""
                if "variant" in pt:
                    raw_var = pt["variant"]
                    if not isinstance(raw_var, str):
                        raise ValueError("linearity point variant must be a string")
                    variant_val = raw_var
                pts.append(LinearityPoint(
                    ctx_val, batch_val, _number(pt["measured_us"]),
                    _number(pt["baseline_us"]), _number(pt["floor_us"]),
                    fell_back_val, variant_val,
                ))
            linearity_points = tuple(pts)
        sublayer_kind_val: SublayerKind | None = None
        sublayer_dispatches: tuple[BlockKernelDispatch, ...] = ()
        sublayer_cuts: tuple[KernelCutSpec, ...] = ()
        has_kind = "sublayer_kind" in row and row["sublayer_kind"] is not None
        has_disp = "sublayer_dispatches" in row and row["sublayer_dispatches"] is not None
        has_cuts = "sublayer_cuts" in row and row["sublayer_cuts"] is not None
        if has_kind or has_disp or has_cuts:
            if not (has_kind and has_disp):
                raise ValueError("sublayer_kind and sublayer_dispatches must be provided together")
            raw_kind = _text(row["sublayer_kind"])
            if raw_kind == "token_parallel":
                sublayer_kind_val = "token_parallel"
            elif raw_kind == "sequence_mixing":
                sublayer_kind_val = "sequence_mixing"
            else:
                raise ValueError(f"unsupported sublayer_kind: {raw_kind!r}")
            raw_dispatches = _array(row["sublayer_dispatches"])
            if not raw_dispatches:
                raise ValueError(
                    "sublayer_dispatches must list every kernel launched inside Residual_in -> Residual_out"
                )
            parsed_dispatches: list[BlockKernelDispatch] = []
            for raw_entry in raw_dispatches:
                entry = _object(raw_entry)
                if not {"name", "role"}.issubset(entry) or not set(entry).issubset({"name", "role", "comm_fused"}):
                    raise ValueError("sublayer_dispatches entry requires name, role, and optional comm_fused")
                comm_fused_val = False
                if "comm_fused" in entry and entry["comm_fused"] is not None:
                    raw_cf = entry["comm_fused"]
                    if not isinstance(raw_cf, bool):
                        raise ValueError("comm_fused must be a boolean")
                    comm_fused_val = raw_cf
                parsed_dispatches.append(
                    BlockKernelDispatch(_text(entry["name"]), DispatchRole(_text(entry["role"])), comm_fused_val)
                )
            sublayer_dispatches = tuple(parsed_dispatches)
            if has_cuts:
                parsed_cuts: list[KernelCutSpec] = []
                for raw_cut in _array(row["sublayer_cuts"]):
                    cut_obj = _object(raw_cut)
                    allowed_cut_keys = {
                        "upstream", "downstream", "justification", "handoff_bytes",
                        "stage_hbm_bytes", "reason", "collective_category", "hardware_probe_evidence",
                    }
                    if not {"upstream", "downstream", "justification"}.issubset(cut_obj) or not set(cut_obj).issubset(allowed_cut_keys):
                        raise ValueError("sublayer_cuts entry requires upstream, downstream, justification")
                    raw_just = _text(cut_obj["justification"])
                    just_val: CutJustification
                    if raw_just == "axis_flip":
                        just_val = "axis_flip"
                    elif raw_just == "global_barrier":
                        just_val = "global_barrier"
                    elif raw_just == "inter_device_collective":
                        just_val = "inter_device_collective"
                    elif raw_just == "split_k_reduction":
                        just_val = "split_k_reduction"
                    else:
                        raise ValueError(f"unsupported cut justification: {raw_just!r}")
                    handoff_val = 0
                    if "handoff_bytes" in cut_obj and cut_obj["handoff_bytes"] is not None:
                        raw_hb = cut_obj["handoff_bytes"]
                        if type(raw_hb) is not int:
                            raise ValueError("handoff_bytes must be an integer")
                        handoff_val = raw_hb
                    stage_val = 0
                    if "stage_hbm_bytes" in cut_obj and cut_obj["stage_hbm_bytes"] is not None:
                        raw_sb = cut_obj["stage_hbm_bytes"]
                        if type(raw_sb) is not int:
                            raise ValueError("stage_hbm_bytes must be an integer")
                        stage_val = raw_sb
                    reason_val = ""
                    if "reason" in cut_obj and cut_obj["reason"] is not None:
                        raw_reason = cut_obj["reason"]
                        if not isinstance(raw_reason, str):
                            raise ValueError("cut reason must be a string")
                        reason_val = raw_reason
                    coll_cat_val: CollectiveCutCategory | None = None
                    if "collective_category" in cut_obj and cut_obj["collective_category"] is not None:
                        raw_cat = _text(cut_obj["collective_category"])
                        if raw_cat == "non_matmul_sequence_collective":
                            coll_cat_val = "non_matmul_sequence_collective"
                        elif raw_cat == "hardware_no_device_launch":
                            coll_cat_val = "hardware_no_device_launch"
                        else:
                            raise ValueError(f"unsupported collective_category: {raw_cat!r}")
                    probe_ev_val = ""
                    if "hardware_probe_evidence" in cut_obj and cut_obj["hardware_probe_evidence"] is not None:
                        raw_probe = cut_obj["hardware_probe_evidence"]
                        if not isinstance(raw_probe, str):
                            raise ValueError("hardware_probe_evidence must be a string")
                        probe_ev_val = raw_probe
                    parsed_cuts.append(KernelCutSpec(
                        _text(cut_obj["upstream"]), _text(cut_obj["downstream"]),
                        just_val, handoff_val, stage_val, reason_val, coll_cat_val, probe_ev_val,
                    ))
                sublayer_cuts = tuple(parsed_cuts)
        ranks = frozenset(m.key.worker.rank for m in device.matches if m.key.physics_target == target)
        reports.append(evaluate_physics(
            target, _object(row["scorecard"]), stage_timings_us=_stages(row, ranks),
            global_barrier_count=barriers, total_measured_us=_number(row["total_measured_us"]),
            microkernel=micro, schedules=tuple(_schedule(c) for c in _array(row["schedules"])),
            tier=tier, min_overlap=min_overlap, scope=scope, has_comm=has_comm,
            unfused_best_us=unfused_best, projected_mega_us=projected_mega,
            linearity_points=linearity_points,
            sublayer_kind=sublayer_kind_val,
            sublayer_dispatches=sublayer_dispatches,
            sublayer_cuts=sublayer_cuts,
        ))
    if not reports:
        raise ValueError("empty physics evidence")
    return tuple(reports)


def verify_device_runs(
    artifacts: Sequence[VerifiedRunArtifact], runs: frozenset[str], source_sha256: str,
    *, tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT, min_overlap: float = 0.35,
    expected_ranks: Sequence[int] | None = None,
) -> DeviceVerification:
    from mindie_agent.kernel.attribution import verify_runs

    device = verify_runs(
        artifacts,
        runs,
        source_sha256,
        expected_ranks=frozenset(expected_ranks) if expected_ranks is not None else None,
    )
    physics = tuple(
        report for item in artifacts if item.ref.kind == "device_physics"
        for report in _physics_reports(item.content, _text(item.ref.run_id), source_sha256, tier, min_overlap, device)
    )
    return replace(device, physics=physics)


def read_bundle(directory: Path, *, physics: Path | None = None) -> tuple[VerifiedRunArtifact, ...]:
    """Read a single target run. Persist refs or snapshots with the existing ledger."""
    root = directory.resolve(strict=True)
    files = [
        ("device_plan", root / "plan.json"),
        ("device_build_manifest", root / "build.json"),
        ("device_loads", root / "loads.json"),
        ("device_dispatch", root / "dispatch.json"),
        *(("device_elf", p) for p in sorted(root.glob("*.elf"))),
        *(("device_trace", p) for p in sorted(root.glob("*.csv"))),
    ]
    if physics is not None or (root / "physics.json").exists():
        files.append(("device_physics", physics.absolute() if physics is not None else root / "physics.json"))
    now = datetime.now(UTC).isoformat()
    result = []
    run = ""
    for kind, path in files:
        limit = 256 if kind in {"device_elf", "device_trace"} else 16
        read = safe_read_bounded(path, root=path.parent, max_bytes=limit * 1024 * 1024, compute_sha256=True)
        if read.truncated or read.sha256 is None:
            raise ValueError(f"oversized or unhashed evidence: {kind}")
        if kind == "device_plan":
            plan = KERNEL_CODEC.loads(read.data, expect=DevicePlan)
            if not isinstance(plan, DevicePlan):
                raise ValueError("missing device plan")
            run = plan.expected[0].key.worker.run
        ref = RunArtifactRef(
            kind, f"mindie-{kind}/1", str(path), read.sha256, now, run_id=run,
        )
        result.append(VerifiedRunArtifact(ref, read.data))
    return tuple(result)


def verify_bundle(directory: Path) -> DeviceVerification:
    artifacts = read_bundle(directory)
    plan = KERNEL_CODEC.loads(artifacts[0].content, expect=DevicePlan)
    if not isinstance(plan, DevicePlan):
        raise ValueError("missing device plan")
    return verify_device_runs(artifacts, frozenset({plan.expected[0].key.worker.run}), plan.source_sha256)


_Record = TypeVar("_Record")


def _bounded(path: Path, limit: int = 16 << 20) -> bytes:
    read = safe_read_bounded(path, root=path.absolute().parent, max_bytes=limit)
    if read.truncated:
        raise ValueError(f"oversized kernel input: {path}")
    return read.data


def _contract(path: Path, typ: type[_Record]) -> _Record:
    value = KERNEL_CODEC.loads(_bounded(path), expect=typ)
    if not isinstance(value, typ):
        raise ValueError(f"expected {typ.__name__}")
    return value


def check_sim_regions(
    case: object, request: object, capture: object, specs: Sequence[RegionSpec], *,
    scope: ReconciliationScope, subgraph_ids: tuple[str, ...] = (),
) -> int:
    """Keep private Sim objects on this side of the engine boundary."""
    from mindie_agent.integrations.reconciliation_bridge import compile_expected_step_plan
    from mindie_agent.kernel.api import check_regions
    from mindie_agent.sim.reconciliation.contracts import ProfilerCapture

    if not isinstance(capture, ProfilerCapture):
        raise TypeError("a Sim profiler capture is required")
    plan, _ = compile_expected_step_plan(case, request, capture, scope=scope, subgraph_ids=subgraph_ids)
    return check_regions(plan, specs)


@dataclass(frozen=True, slots=True)
class ImageCheck:
    kind: ElfKind
    machine: int
    load_segments: int
    mix: tuple[str, ...]
    artifact_sha256: str
    abi_checked: bool


@dataclass(frozen=True, slots=True)
class KernelCheck:
    entries: tuple[str, ...]
    abi_sha256: str | None
    peaks: tuple[Peak, ...]
    capability: Capability | None
    image: ImageCheck | None

    @property
    def passed(self) -> bool:
        return self.capability in (None, Capability.SUPPORTED) and all(p.fits for p in self.peaks)


def check_kernel(
    *, elf: Path | None = None, entries: tuple[str, ...] = (), abi: Path | None = None,
    resources: Path | None = None,
) -> KernelCheck:
    """Check a pre-build plan, an already linked image, or both against one ABI."""
    from mindie_agent.kernel.api import check_capacity, check_sync
    from mindie_agent.kernel.build import validate_device_elf, validate_entries

    if not (elf or resources or abi):
        raise ValueError("supply --resources, --abi or --elf")
    descriptor = _contract(abi, ParameterABI) if abi else None
    peaks: tuple[Peak, ...] = ()
    capability = None
    image = None
    if resources:
        plan = _contract(resources, ResourcePlan)
        v = plan.variant
        if descriptor and v.abi != descriptor:
            raise ValueError("plan ABI differs from declared ABI")
        if entries and set(v.entries) != set(entries):
            raise ValueError("plan entries differ from declared entries")
        entries = entries or tuple(dict.fromkeys(v.entries))
        descriptor = v.abi
        check_sync(v.sync)
        peaks = check_capacity(v.buffers, plan.capacities)
        if {p.capacity.memory for p in peaks} != set(Memory):
            raise ValueError("declare UB, L1, L0A, L0B and L0C capacities")
        capability = v.capability
    if elf:
        data = _bounded(elf, 256 << 20)
        info = validate_device_elf(data, entries, descriptor)
        image = ImageCheck(info.kind, info.machine, info.load_segments, validate_entries(info.metadata, entries),
                           hashlib.sha256(data).hexdigest(), descriptor is not None)
    elif entries:
        validate_entries(tuple(".ascend.meta." + e for e in entries), entries)
    return KernelCheck(entries, descriptor.digest if descriptor else None, peaks, capability, image)


@dataclass(frozen=True, slots=True)
class BuildPaths:
    """All file names refer to the build target, even when the coordinator is remote."""
    source: str
    entries: tuple[str, ...]
    abi: str
    sdk: str
    output: str
    mode: BuildMode
    includes: tuple[str, ...] = ()
    macros: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    sku: str = ""
    purpose: BuildPurpose | None = None
    template_version: str = ""
    constexpr_defines: tuple[str, ...] = ()
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    lowering: str = ""


_BUILD_CODEC = IRCodec((BuildPaths,), {})


def _enrich_compile_error(exc: RuntimeError) -> RuntimeError:
    from mindie_agent.kernel.compile_diagnostics import diagnose_compile_log

    report = diagnose_compile_log(str(exc))
    if not report.remediation_hints:
        return exc
    hints = "\n".join(f"  - {hint}" for hint in report.remediation_hints)
    return RuntimeError(f"{exc}\nRemediation hints:\n{hints}")


def explain_build_log(log_path: Path) -> tuple[bool, dict[str, _JsonValue]]:
    """Strictly offline, read-only compile-error explanation for `mindie kernel build --explain-log`."""
    from dataclasses import asdict

    from mindie_agent.kernel.compile_diagnostics import diagnose_compile_log_file

    report = diagnose_compile_log_file(log_path)
    return report.status != "no_known_patterns", {
        "mode": "explain_log",
        "read_only": True,
        "diagnostic_only": True,
        "build_succeeded": False if report.error_count > 0 else None,
        "status": report.status,
        "error_count": report.error_count,
        "failed_stage": report.failed_stage,
        "first_primary_error": report.first_primary_error,
        "exit_code": report.exit_code,
        "variant": report.variant,
        "raw_log_path": report.raw_log_path,
        "raw_log_sha256": report.raw_log_sha256,
        "remediation_hints": list(report.remediation_hints),
        "compile_diagnosis": asdict(report),
    }


def build_kernel(job: BuildPaths, *, stage_name: str = "") -> tuple[BuildArtifact, bool]:
    from mindie_agent.kernel.build import (
        BuildRequest,
        compile_device,
        resolve_executable_sku,
        stage_build,
    )

    resolved_sku = resolve_executable_sku(Path(job.source), job.sku or None)
    request = BuildRequest(
        Path(job.source),
        job.entries,
        _contract(Path(job.abi), ParameterABI),
        job.mode,
        job.sdk,
        tuple(map(Path, job.includes)),
        job.macros,
        job.flags,
        sku=resolved_sku,
        purpose=job.purpose,
        template_version=job.template_version,
        constexpr_defines=job.constexpr_defines,
        backend=job.backend,
        lowering=job.lowering,
    )
    root = Path(job.output)
    try:
        if not stage_name:
            done = compile_device(request, root)
        else:
            if not re.fullmatch(r"\.stage-[0-9a-f]{32}", stage_name):
                raise ValueError("invalid compile stage")
            stage = root / job.mode.value / stage_name
            stage.mkdir(mode=0o700, parents=True, exist_ok=False)
            done = stage_build(request, stage, Deadline.from_timeout(60))
    except RuntimeError as exc:
        enriched = _enrich_compile_error(exc)
        if enriched is not exc:
            raise enriched from exc
        raise
    return done.artifact, done.cache_hit


def finish_stage(job: BuildPaths, stage_name: str, artifact: BuildArtifact, hit: bool) -> bool:
    """Called on the target only after the coordinator confirms terminal drain and release."""
    from mindie_agent.kernel.build import (
        discard_stage,
        publish,
        read_artifact,
        resolve_build_purpose,
    )

    if type(hit) is not bool or not re.fullmatch(r"\.stage-[0-9a-f]{32}", stage_name):
        raise ValueError("invalid compile stage")
    cache = Path(job.output) / job.mode.value
    stage = cache / stage_name
    expected_purpose, _ = resolve_build_purpose(
        job.mode, job.purpose, job.macros, job.flags, job.constexpr_defines
    )
    if (artifact.mode, artifact.purpose, artifact.entries, artifact.abi) != (
        job.mode,
        expected_purpose,
        job.entries,
        _contract(Path(job.abi), ParameterABI),
    ):
        raise ValueError("staged build differs from the requested mode, purpose, entries or ABI")
    if job.sku and artifact.sku != require_canonical_sku(job.sku):
        raise ValueError("staged build SKU differs from requested canonical SKU")
    if hit:
        if read_artifact(cache / artifact.build_key, artifact.build_key) != artifact:
            raise ValueError("cache entry changed before publication")
    else:
        hit = publish(stage, cache, artifact).cache_hit
    if hit:
        discard_stage(stage, cache)
    return hit


_STAGE_PROGRAM = """
import sys
from mindie_agent.integrations.kernel_bridge import _BUILD_CODEC, build_kernel, KERNEL_CODEC
artifact, hit = build_kernel(_BUILD_CODEC.loads(sys.argv[1]), stage_name=sys.argv[2])
print(int(hit), KERNEL_CODEC.dumps(artifact).decode())
"""

_PUBLISH_PROGRAM = """
import json, sys
data = json.load(sys.stdin)
sys.path.insert(0, data['checkout'])
from mindie_agent.integrations.kernel_bridge import _BUILD_CODEC, finish_stage, KERNEL_CODEC
hit = finish_stage(_BUILD_CODEC.loads(data['job']), data['stage'],
                   KERNEL_CODEC.loads(data['artifact']), data['hit'])
print(json.dumps({'hit': hit}))
"""


def build_leased(job: BuildPaths, host: str, checkout: str) -> tuple[BuildArtifact, bool]:
    """Resolve alias[/container] once and pin build and publish to the same endpoint."""
    import uuid
    from dataclasses import replace
    from pathlib import PurePosixPath

    from mindie_agent.coord.api import CompileLeaseSpec, ContainerBinding
    from mindie_agent.coord.compile_lease import dispatch_compile_lease
    from mindie_agent.coord.container_provision import inspect_container
    from mindie_agent.coord.host_queue_client import HostQueueClient
    from mindie_agent.coord.lease_manager import (
        ManagedLeaseReleaseError,
        RemoteManagedJobBridge,
        _confirm_job_cleanup,
    )
    from mindie_agent.coord.machines import load_machines, machine_to_target_spec
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.core.task_target import resolve_task_target
    from mindie_agent.remote.api import RemoteError
    from mindie_agent.remote.ops_exec import run_remote_python_json

    if not all(PurePosixPath(p).is_absolute() and ".." not in PurePosixPath(p).parts
               for p in (job.source, job.output, job.abi, checkout, *job.includes)):
        raise ValueError("leased build paths must be absolute target paths")
    resolved = resolve_task_target(host)
    if not resolved or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9][a-zA-Z0-9_.-]*)?", resolved):
        raise ValueError("expected a registered host alias or alias/container")
    alias, _, container = resolved.partition("/")
    registry = load_machines()
    machine = registry.get(alias)
    if machine is None:
        raise ValueError("missing registered build host")
    if container:
        inspected = inspect_container(machine, container_name=container)
        bound = machine.container
        if (not inspected.running or inspected.container_name != container or
                (bound is not None and bound.name == container and bound.container_id
                 and not inspected.container_id.startswith(bound.container_id))):
            raise ValueError("build container is stopped or has been replaced")
        # This is a per-job snapshot. Do not overwrite the user's default host binding.
        machine = replace(machine, container=ContainerBinding(
            "docker_exec", container, inspected.image, privileged=inspected.privileged,
            container_id=inspected.container_id,
        ))
    endpoint = machine_to_target_spec(machine, use_container=True, cwd=checkout)
    if machine.container is not None and (machine.container.mode != "docker_exec"
                                          or not re.fullmatch(r"[0-9a-f]{64}", endpoint.container_id or "")):
        raise ValueError("leased container build requires a pinned Docker binding")
    client = HostQueueClient(registry=registry)
    bridge = RemoteManagedJobBridge()
    stage = ".stage-" + uuid.uuid4().hex
    description = _BUILD_CODEC.dumps(job).decode()
    spec = CompileLeaseSpec(machine.alias, ("python3", "-c", _STAGE_PROGRAM, description, stage), cwd=checkout)
    result = dispatch_compile_lease(spec, subreaper=bridge, machine=machine, client=client, timeout_ms=90_000)
    try:
        observed = bridge.wait_with_receipt(machine_to_target_spec(machine), result.job_id, timeout_s=105)
    except (TimeoutError, OSError, MindieCoreError, RemoteError, ValueError) as exc:
        raise ManagedLeaseReleaseError(
            result.receipt.lease_id, machine.alias, f"inspect job {result.job_id} and stage {stage}: {exc}",
            receipt=result.receipt, job_id=result.job_id,
        ) from exc
    _confirm_job_cleanup(observed, result.job_id, client, machine, result.receipt)
    if observed.exit_code != 0:
        raise RuntimeError(f"compile failed in {stage}: {observed.stderr[-4096:]}")
    flag, _, manifest = observed.stdout.strip().partition(" ")
    artifact = KERNEL_CODEC.loads(manifest, expect=BuildArtifact)
    if not isinstance(artifact, BuildArtifact) or flag not in ("0", "1"):
        raise ValueError("missing remote build result")
    published = run_remote_python_json(endpoint, _PUBLISH_PROGRAM, {
        "checkout": checkout, "job": description, "stage": stage, "artifact": manifest, "hit": flag == "1",
    })
    if set(published) != {"hit"} or type(published["hit"]) is not bool:
        raise ValueError("invalid remote publication receipt")
    return artifact, published["hit"]


@dataclass(frozen=True, slots=True)
class BoundSanitizerEntryRecord:
    """One authoritative bound per-entry provenance tuple `(variant, entry, worker, run, artifact, abi, expected_calls)`."""

    entry: str
    run_id: str
    worker_id: str
    release_artifact_sha256: str
    abi_sha256: str
    variant: str | None = None
    sku: str | None = None
    sanitizer_artifact_sha256: str | None = None
    authorized_instrumentation_delta: frozenset[str] | None = None
    expected_calls: int | None = None

    def __post_init__(self) -> None:
        if self.expected_calls is not None and (type(self.expected_calls) is not int or self.expected_calls < 1):
            raise ValueError("BoundSanitizerEntryRecord.expected_calls must be None or a positive integer")


@dataclass(frozen=True, slots=True)
class ExpectedSanitizerBinding:
    """Expected release-image provenance and execution anchors for cross-image sanitizer verification."""

    allowed_entries: frozenset[str] = frozenset()
    source_sha256: str | None = None
    headers_sha256: str | None = None
    gen_params_sha256: str | None = None
    abi_sha256: str | None = None
    abi_sha256_by_entry: Mapping[str, frozenset[str]] = field(default_factory=dict)
    release_artifact_sha256: str | None = None
    release_artifact_sha256_by_entry: Mapping[str, frozenset[str]] = field(default_factory=dict)
    sanitizer_artifact_sha256: str | None = None
    sanitizer_artifact_sha256_by_entry: Mapping[str, frozenset[str]] = field(default_factory=dict)
    authorized_instrumentation_delta: frozenset[str] | None = None
    sku: str | None = None
    toolchain: str | None = None
    numeric_layout_policy: str | None = None
    allowed_run_ids: frozenset[str] = frozenset()
    allowed_worker_ids: frozenset[str] = frozenset()
    allowed_case_ids: frozenset[str] = frozenset()
    allowed_variants: frozenset[str] = frozenset()
    expected_calls: int | None = None
    expected_calls_by_entry: Mapping[str, int] = field(default_factory=dict)
    strict_direct_elf: bool = False
    bound_records: tuple[BoundSanitizerEntryRecord, ...] = ()
    enforce_bound_records: bool = False
    binding_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ParsedEntryBinding:
    """One optional sidecar per-entry narrowing record."""

    entry: str
    variant: str | None = None
    run_id: str | None = None
    worker_id: str | None = None
    release_artifact_sha256: str | None = None
    abi_sha256: str | None = None
    sanitizer_artifact_sha256: str | None = None
    authorized_instrumentation_delta: frozenset[str] | None = None
    expected_calls: int | None = None


@dataclass(frozen=True, slots=True)
class _ParsedSanitizerBinding:
    """Typed parsed form of optional `sanitizer_binding.json` or universal-bench binding metadata."""

    source_sha256: str | None = None
    headers_sha256: str | None = None
    gen_params_sha256: str | None = None
    abi_sha256: str | None = None
    release_artifact_sha256: str | None = None
    sanitizer_artifact_sha256: str | None = None
    allowed_sanitizer_artifact_sha256s: frozenset[str] = frozenset()
    authorized_instrumentation_delta: frozenset[str] | None = None
    sanitizer_build_manifest: str | None = None
    sku: str | None = None
    toolchain: str | None = None
    numeric_layout_policy: str | None = None
    allowed_run_ids: frozenset[str] = frozenset()
    allowed_worker_ids: frozenset[str] = frozenset()
    allowed_case_ids: frozenset[str] = frozenset()
    allowed_variants: frozenset[str] = frozenset()
    expected_calls: int | None = None
    expected_calls_by_entry: Mapping[str, int] = field(default_factory=dict)
    required_checks: tuple[SanitizerRequiredCheck, ...] = ()
    entry_bindings: tuple[_ParsedEntryBinding, ...] = ()


def _opt_str_field(raw: Mapping[str, object], key: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"sanitizer binding field {key!r} must be a non-empty string")
    return val.strip()


def _opt_sha_field(raw: Mapping[str, object], key: str) -> str | None:
    val = _opt_str_field(raw, key)
    if val is not None:
        require_sha256(val)
    return val


def _opt_str_set(raw: Mapping[str, object], set_key: str, single_key: str) -> frozenset[str]:
    seq = raw.get(set_key)
    if seq is not None:
        if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
            raise ValueError(f"sanitizer binding field {set_key!r} must be a list of strings")
        items: list[str] = []
        for item in seq:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"sanitizer binding field {set_key!r} entries must be non-empty strings")
            items.append(item.strip())
        return frozenset(items)
    single = _opt_str_field(raw, single_key)
    return frozenset({single}) if single is not None else frozenset()


def _opt_sha_set(raw: Mapping[str, object], set_key: str, single_key: str) -> frozenset[str]:
    values = _opt_str_set(raw, set_key, single_key)
    for sha in values:
        require_sha256(sha)
    return values


def _opt_instrumentation_delta(raw: Mapping[str, object]) -> frozenset[str] | None:
    raw_flags = raw.get("authorized_instrumentation_delta")
    if raw_flags is None:
        raw_flags = raw.get("instrumentation_delta")
    if raw_flags is None:
        return None
    if isinstance(raw_flags, (str, bytes)) or not isinstance(raw_flags, Sequence):
        raise ValueError("sanitizer binding instrumentation_delta must be a JSON list of strings")
    flags: list[str] = []
    for item in raw_flags:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("sanitizer binding instrumentation_delta entries must be non-empty strings")
        flag = item.strip()
        if flag not in ALLOWED_INSTRUMENTATION_DELTA:
            raise ValueError(f"sanitizer binding contains disallowed instrumentation flag {flag!r}")
        flags.append(flag)
    return frozenset(flags)


def _parse_entry_binding_item(item: object) -> _ParsedEntryBinding:
    if not isinstance(item, Mapping):
        raise ValueError("sanitizer binding entry_bindings items must be JSON objects")
    entry_name = _opt_str_field(item, "entry")
    if entry_name is None:
        raise ValueError("sanitizer binding entry_bindings item missing non-empty 'entry'")
    item_calls: int | None = None
    if item.get("expected_calls") is not None:
        raw_ic = item["expected_calls"]
        if type(raw_ic) is not int or raw_ic < 1:
            raise ValueError("entry_bindings expected_calls must be a positive integer")
        item_calls = raw_ic
    return _ParsedEntryBinding(
        entry=entry_name,
        variant=_opt_str_field(item, "variant"),
        run_id=_opt_str_field(item, "run_id"),
        worker_id=_opt_str_field(item, "worker_id"),
        release_artifact_sha256=_opt_sha_field(item, "release_artifact_sha256"),
        abi_sha256=_opt_sha_field(item, "abi_sha256"),
        sanitizer_artifact_sha256=_opt_sha_field(item, "sanitizer_artifact_sha256"),
        authorized_instrumentation_delta=_opt_instrumentation_delta(item),
        expected_calls=item_calls,
    )


def _parse_sanitizer_binding_mapping(raw: Mapping[str, object]) -> _ParsedSanitizerBinding:
    """Parse optional `sanitizer_binding.json` or receipt `sanitizer_binding` metadata."""
    source_sha = _opt_sha_field(raw, "source_sha256")
    headers_sha = _opt_sha_field(raw, "headers_sha256")
    gen_params_sha = _opt_sha_field(raw, "gen_params_sha256")
    abi_sha = _opt_sha_field(raw, "abi_sha256")
    release_sha = _opt_sha_field(raw, "release_artifact_sha256") or _opt_sha_field(raw, "artifact_sha256")
    sanitizer_sha = _opt_sha_field(raw, "sanitizer_artifact_sha256")
    allowed_san_shas = _opt_sha_set(raw, "allowed_sanitizer_artifact_sha256s", "sanitizer_artifact_sha256")
    auth_delta = _opt_instrumentation_delta(raw)
    san_manifest = _opt_str_field(raw, "sanitizer_build_manifest")
    raw_sku = _opt_str_field(raw, "sku")
    sku = resolve_scaffold_sku(raw_sku) if raw_sku is not None else None
    toolchain = _opt_str_field(raw, "toolchain")
    numeric_layout_policy = _opt_str_field(raw, "numeric_layout_policy")

    exp_calls: int | None = None
    if raw.get("expected_calls") is not None:
        raw_exp = raw["expected_calls"]
        if type(raw_exp) is not int or raw_exp < 1:
            raise ValueError("sanitizer binding expected_calls must be a positive integer")
        exp_calls = raw_exp

    calls_map: dict[str, int] = {}
    if raw.get("expected_calls_by_entry") is not None:
        raw_map = raw["expected_calls_by_entry"]
        if not isinstance(raw_map, Mapping):
            raise ValueError("sanitizer binding expected_calls_by_entry must be a JSON object")
        for k, v in raw_map.items():
            if not isinstance(k, str) or not k.strip() or type(v) is not int or v < 1:
                raise ValueError("expected_calls_by_entry must map non-empty entry names to positive integers")
            calls_map[k.strip()] = v

    req_checks: list[SanitizerRequiredCheck] = []
    raw_checks = raw.get("required_checks")
    if raw_checks is None:
        raw_checks = raw.get("required_sanitizer_checks")
    if raw_checks is not None:
        if isinstance(raw_checks, (str, bytes)) or not isinstance(raw_checks, Sequence):
            raise ValueError("sanitizer binding required_checks must be a JSON list")
        for item in raw_checks:
            if isinstance(item, str):
                req_checks.append(SanitizerRequiredCheck.parse_spec(item))
            elif isinstance(item, Mapping):
                req_checks.append(SanitizerRequiredCheck.from_dict(item))
            else:
                raise ValueError("required_checks items must be check objects or VARIANT:ENTRY:BACKEND:TOOL:CASE specs")

    entry_bindings: list[_ParsedEntryBinding] = []
    raw_entries = raw.get("entry_bindings")
    if raw_entries is not None:
        if not isinstance(raw_entries, list):
            raise ValueError("sanitizer binding entry_bindings must be a JSON list")
        entry_bindings = [_parse_entry_binding_item(item) for item in raw_entries]

    # Reject conflicting global vs per-entry vs per-binding expected_calls declarations immediately.
    if exp_calls is not None:
        for entry_name, entry_count in calls_map.items():
            if entry_count != exp_calls:
                raise ValueError(
                    f"conflicting expected_calls in sanitizer_binding: global expected_calls={exp_calls} "
                    f"conflicts with expected_calls_by_entry[{entry_name!r}]={entry_count}"
                )
        for eb in entry_bindings:
            if eb.expected_calls is not None and eb.expected_calls != exp_calls:
                raise ValueError(
                    f"conflicting expected_calls in sanitizer_binding: global expected_calls={exp_calls} "
                    f"conflicts with entry_bindings[{eb.entry!r}].expected_calls={eb.expected_calls}"
                )
    for eb in entry_bindings:
        if eb.expected_calls is not None and eb.entry in calls_map and calls_map[eb.entry] != eb.expected_calls:
            raise ValueError(
                f"conflicting expected_calls in sanitizer_binding: "
                f"expected_calls_by_entry[{eb.entry!r}]={calls_map[eb.entry]} "
                f"conflicts with entry_bindings[{eb.entry!r}].expected_calls={eb.expected_calls}"
            )

    return _ParsedSanitizerBinding(
        source_sha256=source_sha,
        headers_sha256=headers_sha,
        gen_params_sha256=gen_params_sha,
        abi_sha256=abi_sha,
        release_artifact_sha256=release_sha,
        sanitizer_artifact_sha256=sanitizer_sha,
        allowed_sanitizer_artifact_sha256s=allowed_san_shas,
        authorized_instrumentation_delta=auth_delta,
        sanitizer_build_manifest=san_manifest,
        sku=sku,
        toolchain=toolchain,
        numeric_layout_policy=numeric_layout_policy,
        allowed_run_ids=_opt_str_set(raw, "allowed_run_ids", "run_id"),
        allowed_worker_ids=_opt_str_set(raw, "allowed_worker_ids", "worker_id"),
        allowed_case_ids=_opt_str_set(raw, "allowed_case_ids", "case_id"),
        allowed_variants=_opt_str_set(raw, "allowed_variants", "variant"),
        expected_calls=exp_calls,
        expected_calls_by_entry=calls_map,
        required_checks=tuple(req_checks),
        entry_bindings=tuple(entry_bindings),
    )


def _intersect_entry_shas(
    entry: str | None,
    by_entry: Mapping[str, frozenset[str]],
    scalar_sha: str | None,
) -> frozenset[str]:
    """Narrow per-entry digests by an optional scalar digest without ever letting scalar override per-entry."""
    if by_entry:
        entry_set = by_entry[entry] if (entry is not None and entry in by_entry) else frozenset()
        if scalar_sha is not None:
            return entry_set & frozenset({scalar_sha})
        return entry_set
    if scalar_sha is not None:
        return frozenset({scalar_sha})
    return frozenset()


def _record_matches_identity(
    rec: BoundSanitizerEntryRecord,
    ident: SanitizerImageIdentity,
    canonical_ident_sku: str | None,
) -> bool:
    """Return True when one immutable bound entry record matches the report's identity tuple."""
    if (
        rec.entry != ident.entry
        or rec.run_id != ident.run_id
        or rec.worker_id != ident.worker_id
        or rec.abi_sha256 != ident.abi_sha256
    ):
        return False
    if rec.variant is not None and rec.variant != ident.variant:
        return False
    if rec.sku is not None and rec.sku != canonical_ident_sku:
        return False
    if ident.instrumentation_delta:
        if ident.release_artifact_sha256 != rec.release_artifact_sha256:
            return False
        if rec.sanitizer_artifact_sha256 is None or ident.artifact_sha256 != rec.sanitizer_artifact_sha256:
            return False
        if (
            rec.authorized_instrumentation_delta is None
            or not rec.authorized_instrumentation_delta
            or frozenset(ident.instrumentation_delta) != rec.authorized_instrumentation_delta
        ):
            return False
    else:
        if ident.artifact_sha256 != rec.release_artifact_sha256:
            return False
        if ident.release_artifact_sha256 is not None and ident.release_artifact_sha256 != rec.release_artifact_sha256:
            return False
    return True


def _peek_report_identity_for_binding(report_path: Path) -> tuple[SanitizerImageIdentity | None, str | None]:
    """Read only `identity` and `target_kernel` from report JSON before raw-log re-parsing (never trusts verdicts)."""
    path = Path(report_path)
    if not path.is_file():
        return None, None
    bounded = safe_read_bounded(path, root=path.absolute().parent, max_bytes=16 << 20)
    if bounded.truncated:
        return None, None
    doc = json.loads(bounded.data.decode("utf-8"))
    if not isinstance(doc, Mapping):
        return None, None
    raw_target = doc.get("target_kernel")
    target_val = raw_target.strip() if isinstance(raw_target, str) and raw_target.strip() else None
    raw_ident = doc.get("identity")
    ident = SanitizerImageIdentity.from_dict(raw_ident) if isinstance(raw_ident, Mapping) else None
    return ident, target_val


def _resolve_expected_calls_before_reparse(
    ident: SanitizerImageIdentity | None,
    raw_target: str | None,
    binding: ExpectedSanitizerBinding,
) -> tuple[int | None, tuple[str, ...]]:
    """Resolve immutable per-binding expected_calls BEFORE raw-log reparsing and reject conflicting declarations."""
    conflicts: list[str] = []
    if binding.expected_calls is not None:
        for e_name, e_calls in binding.expected_calls_by_entry.items():
            if e_calls != binding.expected_calls:
                conflicts.append(
                    f"conflicting_expected_calls:global={binding.expected_calls},entry[{e_name}]={e_calls}"
                )
        for rec in binding.bound_records:
            if rec.expected_calls is not None and rec.expected_calls != binding.expected_calls:
                conflicts.append(
                    f"conflicting_expected_calls:global={binding.expected_calls},bound[{rec.entry}:{rec.worker_id}]={rec.expected_calls}"
                )
    for rec in binding.bound_records:
        if (
            rec.expected_calls is not None
            and rec.entry in binding.expected_calls_by_entry
            and rec.expected_calls != binding.expected_calls_by_entry[rec.entry]
        ):
            conflicts.append(
                f"conflicting_expected_calls:entry[{rec.entry}]={binding.expected_calls_by_entry[rec.entry]},"
                f"bound[{rec.entry}:{rec.worker_id}]={rec.expected_calls}"
            )

    entry_name = (ident.entry if ident is not None and ident.entry is not None else None) or raw_target
    entry_calls = binding.expected_calls_by_entry.get(entry_name) if entry_name is not None else None

    matched_binding_calls: set[int] = set()
    if ident is not None and binding.bound_records:
        canonical_sku = ident.sku if (ident.sku is not None and ident.sku in CANONICAL_SKUS) else None
        for rec in binding.bound_records:
            if rec.expected_calls is not None and _record_matches_identity(rec, ident, canonical_sku):
                matched_binding_calls.add(rec.expected_calls)
        if len(matched_binding_calls) > 1:
            conflicts.append(f"conflicting_expected_calls:bound_records={sorted(matched_binding_calls)}")

    declared: set[int] = set()
    if binding.expected_calls is not None:
        declared.add(binding.expected_calls)
    if entry_calls is not None:
        declared.add(entry_calls)
    declared.update(matched_binding_calls)
    if len(declared) > 1:
        conflicts.append(f"conflicting_expected_calls:declared={sorted(declared)}")

    resolved_calls: int | None = max(declared) if declared else None
    return resolved_calls, tuple(dict.fromkeys(conflicts))


def _validate_sanitizer_identity(
    reparsed: SanitizerRunReport,
    binding: ExpectedSanitizerBinding,
) -> tuple[bool, tuple[str, ...], str | None]:
    """Validate cross-image provenance between a sanitizer report and its release target.

    Fails closed (`missing_expected_binding_field:<name>`) whenever any mandatory release-side
    binding anchor is absent, and rejects undeclared binary byte differences when
    `instrumentation_delta` is empty.
    """
    ident = reparsed.identity
    if ident is None:
        return False, ("missing_sanitizer_image_identity",), None

    reasons: list[str] = list(binding.binding_conflicts)
    for field_name, field_value in (
        ("variant", ident.variant),
        ("entry", ident.entry),
        ("artifact_sha256", ident.artifact_sha256),
        ("source_sha256", ident.source_sha256),
        ("headers_sha256", ident.headers_sha256),
        ("gen_params_sha256", ident.gen_params_sha256),
        ("abi_sha256", ident.abi_sha256),
        ("sku", ident.sku),
        ("toolchain", ident.toolchain),
        ("numeric_layout_policy", ident.numeric_layout_policy),
        ("case_id", ident.case_id),
        ("worker_id", ident.worker_id),
        ("run_id", ident.run_id),
    ):
        if field_value is None:
            reasons.append(f"missing_identity_field:{field_name}")

    if reparsed.target_kernel is not None and ident.entry is not None and reparsed.target_kernel != ident.entry:
        reasons.append(f"target_kernel_entry_mismatch:target={reparsed.target_kernel},entry={ident.entry}")
    if not binding.allowed_entries:
        reasons.append("missing_expected_binding_field:allowed_entries")
    elif ident.entry is not None and ident.entry not in binding.allowed_entries:
        reasons.append(f"unexpected_entry:{ident.entry}")

    for flag in ident.instrumentation_delta:
        if flag not in ALLOWED_INSTRUMENTATION_DELTA:
            reasons.append(f"disallowed_instrumentation_delta:{flag}")

    allowed_release_shas = _intersect_entry_shas(
        ident.entry,
        binding.release_artifact_sha256_by_entry,
        binding.release_artifact_sha256,
    )
    allowed_sanitizer_shas = _intersect_entry_shas(
        ident.entry,
        binding.sanitizer_artifact_sha256_by_entry,
        binding.sanitizer_artifact_sha256,
    )

    if ident.instrumentation_delta and ident.release_artifact_sha256 is None:
        reasons.append("instrumented_image_missing_release_artifact_sha256")
    if (
        not ident.instrumentation_delta
        and ident.release_artifact_sha256 is not None
        and ident.artifact_sha256 is not None
        and ident.artifact_sha256 != ident.release_artifact_sha256
    ):
        reasons.append(
            f"undeclared_binary_delta_without_instrumentation:"
            f"artifact={ident.artifact_sha256},release={ident.release_artifact_sha256}"
        )

    if not allowed_release_shas:
        reasons.append("missing_expected_binding_field:release_artifact_sha256")
    elif ident.instrumentation_delta:
        if ident.release_artifact_sha256 is not None and ident.release_artifact_sha256 not in allowed_release_shas:
            reasons.append(
                f"release_artifact_sha256_mismatch:expected={sorted(allowed_release_shas)},got={ident.release_artifact_sha256}"
            )
        if not allowed_sanitizer_shas:
            reasons.append("missing_expected_binding_field:sanitizer_artifact_sha256")
        elif ident.artifact_sha256 is not None and ident.artifact_sha256 not in allowed_sanitizer_shas:
            reasons.append(
                f"sanitizer_artifact_sha256_mismatch:expected={sorted(allowed_sanitizer_shas)},got={ident.artifact_sha256}"
            )
        if binding.authorized_instrumentation_delta is not None:
            if frozenset(ident.instrumentation_delta) != binding.authorized_instrumentation_delta:
                reasons.append(
                    f"instrumentation_delta_mismatch:expected={sorted(binding.authorized_instrumentation_delta)},"
                    f"got={sorted(ident.instrumentation_delta)}"
                )
        elif not (binding.enforce_bound_records or binding.bound_records):
            reasons.append("missing_expected_binding_field:authorized_instrumentation_delta")
    else:
        if ident.artifact_sha256 is not None and ident.artifact_sha256 not in allowed_release_shas:
            reasons.append(
                f"undeclared_binary_delta_without_instrumentation:expected={sorted(allowed_release_shas)},got={ident.artifact_sha256}"
            )
        if ident.release_artifact_sha256 is not None and ident.release_artifact_sha256 not in allowed_release_shas:
            reasons.append(
                f"release_artifact_sha256_mismatch:expected={sorted(allowed_release_shas)},got={ident.release_artifact_sha256}"
            )

    if binding.source_sha256 is None:
        reasons.append("missing_expected_binding_field:source_sha256")
    elif ident.source_sha256 is not None and ident.source_sha256 != binding.source_sha256:
        reasons.append(f"source_sha256_mismatch:expected={binding.source_sha256},got={ident.source_sha256}")

    if binding.headers_sha256 is None:
        reasons.append("missing_expected_binding_field:headers_sha256")
    elif ident.headers_sha256 is not None and ident.headers_sha256 != binding.headers_sha256:
        reasons.append(f"headers_sha256_mismatch:expected={binding.headers_sha256},got={ident.headers_sha256}")

    if binding.gen_params_sha256 is None:
        reasons.append("missing_expected_binding_field:gen_params_sha256")
    elif ident.gen_params_sha256 is not None and ident.gen_params_sha256 != binding.gen_params_sha256:
        reasons.append(f"gen_params_sha256_mismatch:expected={binding.gen_params_sha256},got={ident.gen_params_sha256}")

    allowed_abi_shas = _intersect_entry_shas(
        ident.entry,
        binding.abi_sha256_by_entry,
        binding.abi_sha256,
    )
    if not allowed_abi_shas:
        reasons.append("missing_expected_binding_field:abi_sha256")
    elif ident.abi_sha256 is not None and ident.abi_sha256 not in allowed_abi_shas:
        reasons.append(f"abi_sha256_mismatch:expected={sorted(allowed_abi_shas)},got={ident.abi_sha256}")

    canonical_ident_sku: str | None = None
    if ident.sku is not None:
        if ident.sku not in CANONICAL_SKUS:
            reasons.append(f"non_canonical_sku:{ident.sku}")
        else:
            canonical_ident_sku = ident.sku
    if binding.sku is None:
        reasons.append("missing_expected_binding_field:sku")
    elif canonical_ident_sku is not None:
        expected_sku = resolve_scaffold_sku(binding.sku)
        if canonical_ident_sku != expected_sku:
            reasons.append(f"sku_mismatch:expected={expected_sku},got={canonical_ident_sku}")

    if binding.toolchain is None:
        reasons.append("missing_expected_binding_field:toolchain")
    elif ident.toolchain is not None and ident.toolchain != binding.toolchain:
        reasons.append(f"toolchain_mismatch:expected={binding.toolchain},got={ident.toolchain}")

    if binding.numeric_layout_policy is None:
        reasons.append("missing_expected_binding_field:numeric_layout_policy")
    elif ident.numeric_layout_policy is not None and ident.numeric_layout_policy != binding.numeric_layout_policy:
        reasons.append(
            f"numeric_layout_policy_mismatch:expected={binding.numeric_layout_policy},got={ident.numeric_layout_policy}"
        )

    if not binding.allowed_run_ids:
        reasons.append("missing_expected_binding_field:run_id")
    elif ident.run_id is not None and ident.run_id not in binding.allowed_run_ids:
        reasons.append(f"run_id_mismatch:got={ident.run_id}")

    if not binding.allowed_worker_ids:
        reasons.append("missing_expected_binding_field:worker_id")
    elif ident.worker_id is not None and ident.worker_id not in binding.allowed_worker_ids:
        reasons.append(f"worker_id_mismatch:got={ident.worker_id}")

    if not binding.allowed_case_ids:
        reasons.append("missing_expected_binding_field:case_id")
    elif ident.case_id is not None and ident.case_id not in binding.allowed_case_ids:
        reasons.append(f"case_id_mismatch:got={ident.case_id}")

    if not binding.allowed_variants:
        reasons.append("missing_expected_binding_field:variant")
    elif ident.variant is not None and ident.variant not in binding.allowed_variants:
        reasons.append(f"variant_mismatch:got={ident.variant}")

    if binding.enforce_bound_records or binding.bound_records:
        matched_bound = any(
            _record_matches_identity(rec, ident, canonical_ident_sku) for rec in binding.bound_records
        )
        if not matched_bound:
            reasons.append(
                f"bound_entry_record_mismatch:variant={ident.variant},entry={ident.entry},"
                f"worker={ident.worker_id},run={ident.run_id}"
            )

    return not reasons, tuple(dict.fromkeys(reasons)), canonical_ident_sku


def verify_sanitizer_reports(
    report_paths: Sequence[Path],
    *,
    binding: ExpectedSanitizerBinding,
    required_checks: Sequence[SanitizerRequiredCheck] = (),
    require_sanitizer: bool = False,
) -> SanitizerGateSummary:
    """Re-parse raw sanitizer logs in-place, enforce cross-image identity, and evaluate frozen checks."""
    from mindie_agent.debugger.sanitize import load_and_reparse_sanitizer_report
    from mindie_agent.kernel.evaluate import evaluate_sanitizer_gate

    evaluations: list[SanitizerCheckEvaluation] = []
    seen_provenance: dict[tuple[str, str], tuple[str | None, ...]] = {}

    for report_path in report_paths:
        peek_ident, peek_target = _peek_report_identity_for_binding(report_path)
        resolved_expected_calls, call_conflicts = _resolve_expected_calls_before_reparse(
            peek_ident,
            peek_target,
            binding,
        )
        reparsed = load_and_reparse_sanitizer_report(
            report_path,
            strict_direct_elf=binding.strict_direct_elf,
            expected_calls=resolved_expected_calls,
        )

        identity_ok, id_reasons, canonical_sku = _validate_sanitizer_identity(reparsed, binding)
        reasons = list(reparsed.failure_reasons)
        reasons.extend(call_conflicts)
        reasons.extend(id_reasons)
        if reparsed.producer_veto_reasons:
            identity_ok = False
            for veto_reason in reparsed.producer_veto_reasons:
                if veto_reason not in reasons:
                    reasons.append(veto_reason)

        ident = reparsed.identity
        variant_val = (ident.variant if ident and ident.variant else None) or "<missing>"
        entry_val = (ident.entry if ident and ident.entry else None) or reparsed.target_kernel or "<missing>"
        case_val = (ident.case_id if ident and ident.case_id else None) or "<missing>"

        if ident is not None and variant_val != "<missing>" and entry_val != "<missing>":
            provenance_sig = (
                ident.source_sha256,
                ident.headers_sha256,
                ident.gen_params_sha256,
                ident.abi_sha256,
                canonical_sku,
                ident.toolchain,
                ident.numeric_layout_policy,
                ident.release_artifact_sha256 or ident.artifact_sha256,
            )
            prior_sig = seen_provenance.get((variant_val, entry_val))
            if prior_sig is None:
                seen_provenance[(variant_val, entry_val)] = provenance_sig
            elif prior_sig != provenance_sig:
                identity_ok = False
                reasons.append(f"cross_report_identity_drift:{variant_val}:{entry_val}")

        check_obj = SanitizerRequiredCheck(
            variant=variant_val,
            entry=entry_val,
            backend=reparsed.backend,
            tool=reparsed.tool,
            case_id=case_val,
        )
        reparsed_in_place = reparsed.raw_log_path is not None and reparsed.raw_log_sha256 is not None

        if call_conflicts or reparsed.verdict is Verdict.FAIL:
            eval_verdict = Verdict.FAIL
        elif reparsed.verdict is Verdict.TOOL_UNAVAILABLE:
            eval_verdict = Verdict.TOOL_UNAVAILABLE
        elif reparsed.producer_veto_reasons:
            eval_verdict = (
                reparsed.verdict
                if reparsed.verdict in (Verdict.FAIL, Verdict.TOOL_UNAVAILABLE, Verdict.UNCOLLECTED)
                else Verdict.ATTRIBUTION_UNKNOWN
            )
        elif reparsed.verdict is Verdict.UNCOLLECTED and (
            reparsed.timed_out
            or reparsed.output_truncated
            or not reparsed_in_place
            or identity_ok
        ):
            eval_verdict = Verdict.UNCOLLECTED
        elif reparsed.verdict is Verdict.ATTRIBUTION_UNKNOWN or not identity_ok:
            eval_verdict = Verdict.ATTRIBUTION_UNKNOWN
        elif reparsed.verdict is Verdict.UNCOLLECTED:
            eval_verdict = Verdict.UNCOLLECTED
        elif not reparsed_in_place:
            eval_verdict = Verdict.UNCOLLECTED
            reasons.append("raw_log_not_reparsed_in_place")
        elif not reparsed.target_entry_qualified:
            eval_verdict = Verdict.UNCOLLECTED
            reasons.append("target_entry_not_qualified")
        else:
            eval_verdict = Verdict.PASS

        evaluations.append(
            SanitizerCheckEvaluation(
                check=check_obj,
                verdict=eval_verdict,
                report_path=str(report_path),
                raw_log_path=reparsed.raw_log_path,
                raw_log_sha256=reparsed.raw_log_sha256,
                reparsed_in_place=reparsed_in_place,
                starts=reparsed.start_count,
                ends=reparsed.end_count,
                harness_calls=reparsed.harness_calls,
                expected_calls=reparsed.expected_calls,
                verified_hits=reparsed.verified_kernel_hits,
                unfinished_launches=reparsed.unfinished_kernel_launches,
                errors=reparsed.error_count if reparsed_in_place else None,
                dangerous_warnings=reparsed.dangerous_warning_count,
                rc=reparsed.exit_code,
                identity_verified=identity_ok,
                reasons=tuple(dict.fromkeys(reasons)),
            )
        )

    # Freeze required checks from plan/CLI BEFORE evaluating reports; NEVER infer denominator from evidence!
    frozen_required = tuple(required_checks)
    summary = evaluate_sanitizer_gate(frozen_required, evaluations)
    extra_failures = list(summary.failures)
    if not frozen_required:
        if require_sanitizer and not evaluations:
            if "sanitizer_evidence_required_but_none_supplied" not in extra_failures:
                extra_failures.append("sanitizer_evidence_required_but_none_supplied")
        elif "missing_frozen_required_sanitizer_checks" not in extra_failures:
            extra_failures.append("missing_frozen_required_sanitizer_checks")
        summary = replace(summary, failures=tuple(extra_failures))
    return summary


@dataclass(frozen=True, slots=True)
class CaptureCheck:
    status: Literal["clean", "capture_hazard", "insufficient_evidence"]
    operations_checked: int
    unevaluated_transfers: int
    violations: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class KernelVerification:
    run: str
    mode: BenchMode
    loads_verified: bool
    expected: int
    matched: int
    structure: Verdict
    problems: tuple[str, ...]
    performance: Verdict
    quality: Verdict
    quality_pairs: tuple[QualityPair, ...]
    timing: Envelope | None
    sanitizer_verdict: Verdict
    sanitizer_gate: SanitizerGateSummary | None
    capture_guard: CaptureCheck | None
    physics: tuple[PhysicsReport, ...]
    physics_failures: tuple[GateCode, ...]
    requested_scope: tuple[str, ...] = ("structure",)
    achieved_scope: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.structure is Verdict.PASS
            and self.quality is not Verdict.FAIL
            and not self.physics_failures
            and (self.timing is None or self.performance is Verdict.PASS)
            and (self.sanitizer_gate is None or self.sanitizer_gate.verdict is Verdict.PASS)
            and (self.capture_guard is None or self.capture_guard.status == "clean")
        )


def _load_verified_sanitizer_manifest(
    manifest_path: Path,
    expected_source_sha256: str | None,
) -> dict[tuple[str, str], list[tuple[str, frozenset[str], str | None]]]:
    """Load and validate an authoritative `BuildMode.SANITIZER` `BuildManifest` with non-empty purpose flags."""
    san_manifest = KERNEL_CODEC.loads(_bounded(manifest_path), expect=BuildManifest)
    if not isinstance(san_manifest, BuildManifest):
        raise ValueError("sanitizer build manifest must be a BuildManifest")
    if expected_source_sha256 is not None and san_manifest.source_sha256 != expected_source_sha256:
        raise ValueError("sanitizer build manifest source_sha256 differs from device plan")
    by_entry_abi: dict[tuple[str, str], list[tuple[str, frozenset[str], str | None]]] = defaultdict(list)
    for s_art in san_manifest.artifacts:
        if s_art.mode is not BuildMode.SANITIZER or s_art.purpose is not BuildPurpose.SANITIZER:
            raise ValueError("sanitizer build manifest artifacts must declare mode='sanitizer' and purpose='sanitizer'")
        if not s_art.purpose_flags:
            raise ValueError("sanitizer build manifest artifacts must declare non-empty authorized purpose_flags")
        for flag in s_art.purpose_flags:
            if flag not in ALLOWED_INSTRUMENTATION_DELTA:
                raise ValueError(f"sanitizer build manifest contains disallowed purpose_flag {flag!r}")
        s_delta = frozenset(s_art.purpose_flags)
        for entry_name in s_art.entries:
            by_entry_abi[(entry_name, s_art.abi.digest)].append(
                (s_art.artifact_sha256, s_delta, s_art.sku or None)
            )
    return by_entry_abi


def _narrow_bound_records_by_entry_bindings(
    records: Sequence[BoundSanitizerEntryRecord],
    entry_bindings: Sequence[_ParsedEntryBinding],
) -> list[BoundSanitizerEntryRecord]:
    """Intersect authoritative bound records with sidecar `entry_bindings` without ever fabricating SHAs or deltas."""
    entry_narrowed: list[BoundSanitizerEntryRecord] = []
    for eb in entry_bindings:
        for rec in records:
            if rec.entry != eb.entry:
                continue
            if eb.run_id is not None and rec.run_id != eb.run_id:
                continue
            if eb.worker_id is not None and rec.worker_id != eb.worker_id:
                continue
            if eb.release_artifact_sha256 is not None and rec.release_artifact_sha256 != eb.release_artifact_sha256:
                continue
            if eb.abi_sha256 is not None and rec.abi_sha256 != eb.abi_sha256:
                continue
            if eb.sanitizer_artifact_sha256 is not None and rec.sanitizer_artifact_sha256 != eb.sanitizer_artifact_sha256:
                continue
            if (
                eb.authorized_instrumentation_delta is not None
                and rec.authorized_instrumentation_delta != eb.authorized_instrumentation_delta
            ):
                continue
            if (
                rec.expected_calls is not None
                and eb.expected_calls is not None
                and rec.expected_calls != eb.expected_calls
            ):
                continue
            entry_narrowed.append(
                replace(
                    rec,
                    variant=eb.variant if eb.variant is not None else rec.variant,
                    expected_calls=eb.expected_calls if eb.expected_calls is not None else rec.expected_calls,
                )
            )
    return entry_narrowed


def _expected_calls_for_entry(parsed_binding: _ParsedSanitizerBinding, entry: str) -> int | None:
    if entry in parsed_binding.expected_calls_by_entry:
        return parsed_binding.expected_calls_by_entry[entry]
    return parsed_binding.expected_calls


def _filter_bound_records_by_sidecar_sanitizer(
    records: Sequence[BoundSanitizerEntryRecord],
    parsed_binding: _ParsedSanitizerBinding,
) -> list[BoundSanitizerEntryRecord]:
    """Apply sidecar sanitizer SHA/delta narrowing strictly as intersection against verified BuildManifest records."""
    out: list[BoundSanitizerEntryRecord] = []
    for rec in records:
        if (
            parsed_binding.allowed_sanitizer_artifact_sha256s
            and rec.sanitizer_artifact_sha256 is not None
            and rec.sanitizer_artifact_sha256 not in parsed_binding.allowed_sanitizer_artifact_sha256s
        ):
            continue
        if (
            parsed_binding.authorized_instrumentation_delta is not None
            and rec.authorized_instrumentation_delta is not None
            and rec.authorized_instrumentation_delta != parsed_binding.authorized_instrumentation_delta
        ):
            continue
        out.append(rec)
    return out


def verify_kernel(
    bundle: Path,
    mode: BenchMode,
    *,
    timings: Path | None = None,
    quality: Path | None = None,
    sanitizer_reports: Sequence[Path] = (),
    require_sanitizer: bool = False,
    required_sanitizer_checks: Sequence[SanitizerRequiredCheck] = (),
    capture_operations: Path | None = None,
    physics: Path | None = None,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    min_overlap: float = 0.35,
) -> KernelVerification:
    """Project independent runs for the CLI. Never use profile latencies as a speed verdict."""
    from mindie_agent.kernel.evaluate import (
        check_release_timings,
        evaluate_quality,
        evaluate_timing,
    )

    if (mode is BenchMode.PROFILE) != (timings is None):
        raise ValueError("steady and flush require separate --timings. Profile accepts no timings")
    evidence = read_bundle(bundle, physics=physics)
    plan = KERNEL_CODEC.loads(evidence[0].content, expect=DevicePlan)
    if not isinstance(plan, DevicePlan):
        raise ValueError("missing device plan")
    manifest = KERNEL_CODEC.loads(evidence[1].content, expect=BuildManifest)
    if not isinstance(manifest, BuildManifest):
        raise ValueError("missing build manifest")
    non_release_purposes = sorted(
        {art.purpose.value for art in manifest.artifacts if art.purpose is not BuildPurpose.RELEASE}
    )
    if non_release_purposes and (mode is not BenchMode.PROFILE or timings is not None):
        raise ValueError(
            f"diagnostic build purpose(s) {non_release_purposes} cannot count toward release speedup "
            "or serving promotion"
        )
    run_id = plan.expected[0].key.worker.run
    device = verify_device_runs(
        evidence,
        frozenset({run_id}),
        plan.source_sha256,
        tier=tier,
        min_overlap=min_overlap,
    )
    failures = device.physics_failures if mode is not BenchMode.PROFILE or device.physics else ()
    timing = None
    sanitizer_gate: SanitizerGateSummary | None = None
    capture = None
    comparisons: tuple[QualityPair, ...] = ()
    quality_verdict = Verdict.UNCOLLECTED
    if quality is not None:
        rows = _contract(quality, QualityRun)
        if rows.b_prefill.source_sha256 != plan.source_sha256:
            raise ValueError("quality candidate differs from the profiled source")
        comparisons = evaluate_quality(
            rows.a_prefill,
            rows.a_decode,
            rows.b_prefill,
            rows.b_decode,
            rows.b_batch,
            rows.b_single,
            max_kl=rows.max_kl,
            max_logprob_delta=rows.max_logprob_delta,
            a_batch=rows.a_batch,
            a_single=rows.a_single,
        )
        quality_verdict = Verdict.PASS if all(p.verdict is Verdict.PASS for p in comparisons) else Verdict.FAIL
    if timings is not None:
        release = KERNEL_CODEC.loads(_bounded(timings))
        if not isinstance(release, (TimingRun, MultiRegionTimingRun)):
            raise ValueError("expected a TimingRun or MultiRegionTimingRun")
        data = release.overall if isinstance(release, MultiRegionTimingRun) else release
        if data.mode is not mode or data.candidate_source != plan.source_sha256:
            raise ValueError("timing mode or candidate differs from the profiled source")
        if quality is not None and data.baseline_source != rows.a_prefill.source_sha256:
            raise ValueError("timing and quality refer to different baselines")
        timing = evaluate_timing(
            data.pairs,
            data.mode,
            baseline_source=data.baseline_source,
            candidate_source=data.candidate_source,
            min_ratio=data.min_ratio,
            instrumented=data.instrumented,
            blocking=data.blocking,
        )
        check_release_timings(release, device.physics)

    bundle_binding_path = bundle.resolve(strict=True) / "sanitizer_binding.json"
    parsed_binding = _ParsedSanitizerBinding()
    if bundle_binding_path.is_file():
        raw_binding = load_json(_bounded(bundle_binding_path), max_bytes=4 << 20)
        if not isinstance(raw_binding, Mapping):
            raise ValueError("bundle sanitizer_binding.json must be a JSON object")
        parsed_binding = _parse_sanitizer_binding_mapping(raw_binding)

    merged_checks = tuple(dict.fromkeys((*parsed_binding.required_checks, *required_sanitizer_checks)))
    sanitizer_requested = bool(require_sanitizer or sanitizer_reports or merged_checks)
    if sanitizer_requested:
        if parsed_binding.source_sha256 is not None and parsed_binding.source_sha256 != plan.source_sha256:
            raise ValueError("bundle sanitizer_binding.json source_sha256 differs from device plan")

        # 1. Construct authoritative bound per-entry records directly from DevicePlan + BuildManifest.
        artifacts_by_key = {art.build_key: art for art in manifest.artifacts}
        auth_release_records: list[BoundSanitizerEntryRecord] = []
        seen_auth: set[tuple[str, str, str, str, str, str | None]] = set()
        for exp in plan.expected:
            art = artifacts_by_key.get(exp.build_key)
            if art is None or exp.entry not in art.entries:
                continue
            rec_key = (
                exp.entry,
                exp.key.worker.run,
                exp.key.worker.worker_incarnation,
                art.artifact_sha256,
                art.abi.digest,
                art.sku or None,
            )
            if rec_key not in seen_auth:
                seen_auth.add(rec_key)
                auth_release_records.append(
                    BoundSanitizerEntryRecord(
                        entry=exp.entry,
                        run_id=exp.key.worker.run,
                        worker_id=exp.key.worker.worker_incarnation,
                        release_artifact_sha256=art.artifact_sha256,
                        abi_sha256=art.abi.digest,
                        sku=art.sku or None,
                    )
                )

        # 2. Bind verified sanitizer BuildManifest records when present (`bundle/sanitizer_build.json` or manifest path).
        #    NEVER fabricate or cross-multiply sanitizer SHAs or deltas from untrusted sidecars!
        san_build_path: Path | None = None
        if parsed_binding.sanitizer_build_manifest is not None:
            cand_san = Path(parsed_binding.sanitizer_build_manifest)
            san_build_path = cand_san if cand_san.is_absolute() else (bundle.resolve(strict=True) / cand_san)
        else:
            default_san = bundle.resolve(strict=True) / "sanitizer_build.json"
            if default_san.is_file():
                san_build_path = default_san
        san_artifacts_by_entry_abi: dict[tuple[str, str], list[tuple[str, frozenset[str], str | None]]] = (
            _load_verified_sanitizer_manifest(san_build_path, plan.source_sha256)
            if san_build_path is not None
            else {}
        )

        expanded_auth: list[BoundSanitizerEntryRecord] = []
        for rec in auth_release_records:
            pair_key = (rec.entry, rec.abi_sha256)
            if pair_key in san_artifacts_by_entry_abi:
                for s_sha, s_delta, s_sku in san_artifacts_by_entry_abi[pair_key]:
                    if rec.sku is not None and s_sku is not None and rec.sku != s_sku:
                        continue
                    expanded_auth.append(
                        replace(
                            rec,
                            sku=rec.sku or s_sku,
                            sanitizer_artifact_sha256=s_sha,
                            authorized_instrumentation_delta=s_delta,
                        )
                    )
            else:
                expanded_auth.append(rec)

        # 3. Sidecar `sanitizer_binding.json` may ONLY NARROW (intersect!) authoritative plan/build constraints.
        plan_runs = frozenset(r.run_id for r in expanded_auth)
        plan_workers = frozenset(r.worker_id for r in expanded_auth)
        binding_conflicts: list[str] = []

        if parsed_binding.allowed_run_ids:
            effective_runs = plan_runs & parsed_binding.allowed_run_ids
            if not effective_runs:
                binding_conflicts.append("sidecar_run_id_outside_plan")
        else:
            effective_runs = plan_runs

        if parsed_binding.allowed_worker_ids:
            effective_workers = plan_workers & parsed_binding.allowed_worker_ids
            if not effective_workers:
                binding_conflicts.append("sidecar_worker_id_outside_plan")
        else:
            effective_workers = plan_workers

        pre_narrowed: list[BoundSanitizerEntryRecord] = []
        for rec in expanded_auth:
            if rec.run_id not in effective_runs or rec.worker_id not in effective_workers:
                continue
            if parsed_binding.release_artifact_sha256 is not None and rec.release_artifact_sha256 != parsed_binding.release_artifact_sha256:
                continue
            if parsed_binding.abi_sha256 is not None and rec.abi_sha256 != parsed_binding.abi_sha256:
                continue
            if parsed_binding.sku is not None and rec.sku is not None and rec.sku != parsed_binding.sku:
                continue
            rec_calls = _expected_calls_for_entry(parsed_binding, rec.entry)
            pre_narrowed.append(replace(rec, expected_calls=rec_calls))

        narrowed_records = _filter_bound_records_by_sidecar_sanitizer(pre_narrowed, parsed_binding)
        if parsed_binding.entry_bindings:
            narrowed_records = _narrow_bound_records_by_entry_bindings(narrowed_records, parsed_binding.entry_bindings)

        abi_acc: dict[str, set[str]] = defaultdict(set)
        release_sha_acc: dict[str, set[str]] = defaultdict(set)
        san_sha_acc: dict[str, set[str]] = defaultdict(set)
        for rec in narrowed_records:
            abi_acc[rec.entry].add(rec.abi_sha256)
            release_sha_acc[rec.entry].add(rec.release_artifact_sha256)
            if rec.sanitizer_artifact_sha256 is not None:
                san_sha_acc[rec.entry].add(rec.sanitizer_artifact_sha256)
        abi_by_entry = {k: frozenset(v) for k, v in abi_acc.items()}
        release_sha_by_entry = {k: frozenset(v) for k, v in release_sha_acc.items()}
        san_sha_by_entry = {k: frozenset(v) for k, v in san_sha_acc.items()}

        allowed_variants = parsed_binding.allowed_variants
        if not allowed_variants and parsed_binding.entry_bindings:
            eb_vars = frozenset(eb.variant for eb in parsed_binding.entry_bindings if eb.variant is not None)
            if eb_vars:
                allowed_variants = eb_vars

        binding = ExpectedSanitizerBinding(
            allowed_entries=frozenset(r.entry for r in narrowed_records) or frozenset(e.entry for e in plan.expected),
            source_sha256=plan.source_sha256,
            headers_sha256=parsed_binding.headers_sha256,
            gen_params_sha256=parsed_binding.gen_params_sha256,
            abi_sha256=None,
            abi_sha256_by_entry=abi_by_entry,
            release_artifact_sha256=None,
            release_artifact_sha256_by_entry=release_sha_by_entry,
            sanitizer_artifact_sha256=None,
            sanitizer_artifact_sha256_by_entry=san_sha_by_entry,
            authorized_instrumentation_delta=parsed_binding.authorized_instrumentation_delta,
            sku=parsed_binding.sku,
            toolchain=parsed_binding.toolchain,
            numeric_layout_policy=parsed_binding.numeric_layout_policy,
            allowed_run_ids=effective_runs,
            allowed_worker_ids=effective_workers,
            allowed_case_ids=parsed_binding.allowed_case_ids,
            allowed_variants=allowed_variants,
            expected_calls=parsed_binding.expected_calls,
            expected_calls_by_entry=parsed_binding.expected_calls_by_entry,
            strict_direct_elf=True,
            bound_records=tuple(narrowed_records),
            enforce_bound_records=True,
            binding_conflicts=tuple(binding_conflicts),
        )
        sanitizer_gate = verify_sanitizer_reports(
            sanitizer_reports,
            binding=binding,
            required_checks=merged_checks,
            require_sanitizer=True,
        )

    if capture_operations is not None:
        from mindie_agent.debugger.aclgraph import inspect_capture_operations

        guard = inspect_capture_operations(load_json(_bounded(capture_operations), max_bytes=16 << 20))
        capture = CaptureCheck(
            guard.status,
            guard.operations_checked,
            guard.unevaluated_transfers,
            tuple((v.kind, v.detail) for v in guard.violations),
        )
    performance = (Verdict.FAIL if failures else timing.verdict) if timing else Verdict.UNCOLLECTED
    sanitizer_verdict = sanitizer_gate.verdict if sanitizer_gate is not None else Verdict.UNCOLLECTED

    requested_scopes: list[str] = ["structure"]
    achieved_scopes: list[str] = []
    if device.verified:
        achieved_scopes.append("structure")
    if mode is not BenchMode.PROFILE or device.physics:
        requested_scopes.append("physics")
        if device.physics and not failures:
            achieved_scopes.append("physics")
    if timings is not None:
        requested_scopes.append("performance")
        if performance is Verdict.PASS:
            achieved_scopes.append("performance")
    if quality is not None:
        requested_scopes.append("quality")
        if quality_verdict is Verdict.PASS:
            achieved_scopes.append("quality")
    if capture_operations is not None:
        requested_scopes.append("capture_guard")
        if capture is not None and capture.status == "clean":
            achieved_scopes.append("capture_guard")
    if sanitizer_requested:
        requested_scopes.append("sanitizer")
        if sanitizer_verdict is Verdict.PASS:
            achieved_scopes.append("sanitizer")
    scope = VerificationScope(tuple(requested_scopes), tuple(achieved_scopes))

    return KernelVerification(
        run=run_id,
        mode=mode,
        loads_verified=device.loads_verified,
        expected=len(plan.expected),
        matched=sum(m.status is MatchStatus.MATCHED for m in device.matches),
        structure=Verdict.PASS if device.verified else Verdict.FAIL,
        problems=device.problems,
        performance=performance,
        quality=quality_verdict,
        quality_pairs=comparisons,
        timing=timing,
        sanitizer_verdict=sanitizer_verdict,
        sanitizer_gate=sanitizer_gate,
        capture_guard=capture,
        physics=device.physics,
        physics_failures=failures,
        requested_scope=scope.requested_scope,
        achieved_scope=scope.achieved_scope,
    )


def _biu_starts(path: Path, device: int) -> Iterator[BiuStart]:
    """Stream the CANN 9.3 Biu Perf process with exact decimal timestamps."""
    from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events

    processes: set[int] = set()
    selected: set[int] = set()
    threads: dict[int, Lane] = {}
    for row in iter_trace_events(path, max_rows=5_000_000, max_value_bytes=16 << 20, timeout_s=60):
        if "pid" not in row or "ph" not in row or "name" not in row:
            continue
        pid, phase, name = row["pid"], row["ph"], row["name"]
        if phase == "M" and name == "process_name" and row["args"]["name"] == "Biu Perf":
            processes.add(pid)
        if pid not in processes:
            continue
        if phase == "M" and name == "process_labels":
            if row["args"]["labels"] == f"NPU {device}":
                selected.add(pid)
                if len(selected) > 1:
                    raise ValueError("ambiguous Biu Perf processes")
            continue
        if pid not in selected:
            continue
        tid = row["tid"]
        if phase == "M" and name == "thread_name":
            lane = re.fullmatch(r"Group(\d+)-(aic|aiv0|aiv1)", row["args"]["name"])
            if not lane or tid in threads:
                raise ValueError("unknown or ambiguous BIU thread")
            threads[tid] = Lane(int(lane[1]), lane[2])
        if phase == "X":
            channel = threads[tid]
            fields = row["args"]
            if fields["Core Type"] != channel.core or type(fields["Block Id"]) is not int:
                raise ValueError("BIU lane or block differs")
            timestamp = Decimal(row["ts"]) * 1000
            if not timestamp.is_finite() or timestamp != timestamp.to_integral_value() or not 0 <= timestamp < 2**64:
                raise ValueError("invalid BIU timestamp")
            yield BiuStart(channel, fields["Block Id"], name, int(timestamp))


def inspect_biu(
    profile: Path, *, device: int, expected_lanes: tuple[Lane, ...], window_ns: tuple[int, int],
    overlap: bool = False,
) -> BiuReport:
    """Read one PROF_* directory on the trace host. Diagnostic gaps never veto a candidate."""
    from mindie_agent.kernel.evaluate import evaluate_biu
    from mindie_agent.profiler.sources.errors import ProfilerError

    def unknown(reason: str) -> BiuReport:
        return BiuReport(Verdict.ATTRIBUTION_UNKNOWN, reason, window_ns, expected_lanes)

    root = profile / f"device_{device}"
    database = root / "sqlite" / "biu_perf.db"
    if not database.is_file():
        return unknown("missing_db")
    try:
        info = load_json(_bounded(root / f"info.json.{device}"), max_bytes=16 << 20)
        if not isinstance(info, dict) or info["cannVersion"] != "9.3.0":
            return unknown("unsupported_cann_version")
        devices = [d for d in info["DeviceInfo"] if d["id"] == device]
        traces = tuple((profile / "mindstudio_profiler_output").glob("msprof_*.json"))
        if len(devices) != 1 or len(traces) != 1:
            return unknown("missing_or_ambiguous_device_timeline")
        return evaluate_biu(
            database, _biu_starts(traces[0], device), expected_lanes=expected_lanes,
            hwts_frequency_mhz=float(devices[0]["hwts_frequency"]), window_ns=window_ns, overlap=overlap,
        )
    except TimeoutError:
        raise
    except (OSError, KeyError, TypeError, ValueError, InvalidOperation, OverflowError, ProfilerError) as exc:
        return unknown(f"invalid_biu_source:{exc}")


def load_runtime_spec(path: Path) -> ResolvedRuntimeSpec:
    """Load and validate a ``mindie-runtime-spec/1`` JSON document."""
    doc = load_json(_bounded(path, 1 << 20), max_bytes=1 << 20)
    if not isinstance(doc, Mapping):
        raise ValueError("runtime spec must be a JSON object")
    return ResolvedRuntimeSpec.from_mapping(doc)


def verify_universal_bench_file(
    receipt_path: Path,
    *,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    min_overlap: float = 0.35,
    min_speedup: float = 1.15,
    physics_path: Path | None = None,
    quality_path: Path | None = None,
    capture_operations: Path | None = None,
    sanitizer_reports: Sequence[Path] = (),
    require_sanitizer: bool = False,
    required_sanitizer_checks: Sequence[SanitizerRequiredCheck] = (),
    baseline_trace: Path | None = None,
    candidate_trace: Path | None = None,
    target_op_pattern: str | None = None,
    baseline_steps: int | None = None,
    candidate_steps: int | None = None,
    require_service_trace: bool = False,
    candidate_hit_receipt: Path | None = None,
    candidate_artifact_sha256: str | None = None,
    service_run_id: str | None = None,
    service_overlay_sha256: str | None = None,
    expected_ranks: Sequence[int] | None = None,
    require_full_workload_alignment: bool = False,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Evaluate a format-agnostic mindie-universal-bench/1 receipt without requiring ET_EXEC."""
    from dataclasses import asdict

    from mindie_agent.contracts.kernel import PromotionVerdict
    from mindie_agent.kernel.evaluate import evaluate_universal_bench, extract_service_trace_delta

    if (baseline_trace is None) != (candidate_trace is None):
        raise ValueError("--baseline-trace and --candidate-trace must be supplied together")
    if target_op_pattern is not None and baseline_trace is None:
        raise ValueError("--target-op-pattern requires --baseline-trace and --candidate-trace")
    if (baseline_steps is not None or candidate_steps is not None) and baseline_trace is None:
        raise ValueError("--baseline-steps and --candidate-steps require --baseline-trace and --candidate-trace")
    if (
        candidate_hit_receipt is not None
        or candidate_artifact_sha256 is not None
        or service_run_id is not None
        or service_overlay_sha256 is not None
    ) and baseline_trace is None:
        raise ValueError(
            "--candidate-hit-receipt, --artifact-sha256, --service-run-id, and --service-overlay-sha256 "
            "require --baseline-trace and --candidate-trace"
        )
    if (service_run_id is not None or service_overlay_sha256 is not None) and candidate_hit_receipt is None:
        raise ValueError("--service-run-id and --service-overlay-sha256 require --candidate-hit-receipt")

    doc = load_json(_bounded(receipt_path), max_bytes=16 << 20)
    if not isinstance(doc, dict):
        raise ValueError("universal bench receipt must be a JSON object")
    merged = dict(doc)
    if physics_path is not None:
        phys_doc = load_json(_bounded(physics_path), max_bytes=16 << 20)
        if not isinstance(phys_doc, dict):
            raise ValueError("--physics file for universal bench must be a JSON object")
        merged["physics"] = phys_doc
    if quality_path is not None:
        qual_doc = load_json(_bounded(quality_path), max_bytes=16 << 20)
        if not isinstance(qual_doc, dict):
            raise ValueError("--quality file for universal bench must be a JSON object")
        merged["quality_k3"] = qual_doc

    trace_delta: ServiceTraceDelta | None = None
    if baseline_trace is not None and candidate_trace is not None:
        raw_kname = merged.get("kernel_name")
        trace_delta = extract_service_trace_delta(
            baseline_trace,
            candidate_trace,
            target_op_pattern=target_op_pattern,
            baseline_steps=baseline_steps,
            candidate_steps=candidate_steps,
            candidate_hit_receipt=candidate_hit_receipt,
            candidate_kernel_id=raw_kname if isinstance(raw_kname, str) else None,
            candidate_artifact_sha256=candidate_artifact_sha256,
            expected_run_id=service_run_id,
            expected_overlay_sha256=service_overlay_sha256,
            expected_ranks=expected_ranks,
            require_full_workload_alignment=require_full_workload_alignment,
        )

    verdict = evaluate_universal_bench(
        merged,
        tier=tier,
        min_overlap=min_overlap,
        min_speedup=min_speedup,
        service_trace_delta=trace_delta,
        require_service_trace=require_service_trace,
    )
    payload: dict[str, _JsonValue] = asdict(verdict)
    reasons: list[_JsonValue] = list(verdict.promotion_reasons)
    requested_scopes: list[str] = list(verdict.requested_scope)
    achieved_scopes: list[str] = list(verdict.achieved_scope)
    passed = verdict.promotion_verdict is PromotionVerdict.PASS

    if capture_operations is not None:
        from mindie_agent.debugger.aclgraph import inspect_capture_operations

        requested_scopes.append("capture_guard")
        guard = inspect_capture_operations(load_json(_bounded(capture_operations), max_bytes=16 << 20))
        capture = CaptureCheck(
            guard.status,
            guard.operations_checked,
            guard.unevaluated_transfers,
            tuple((v.kind, v.detail) for v in guard.violations),
        )
        payload["capture_guard"] = asdict(capture)
        if capture.status == "clean":
            achieved_scopes.append("capture_guard")
        else:
            passed = False
            payload["promotion_verdict"] = PromotionVerdict.FAIL.value
            payload["graph_replay_verdict"] = Verdict.FAIL.value
            payload["service_trace_verified"] = False
            if "service_trace" in achieved_scopes:
                achieved_scopes.remove("service_trace")
            if trace_delta is not None:
                payload["evaluation_scope"] = "service_trace_failed"
            detail = (
                "; ".join(f"{kind}: {msg}" for kind, msg in capture.violations)
                if capture.violations
                else f"operations_checked={capture.operations_checked}, unevaluated_transfers={capture.unevaluated_transfers}"
            )
            reasons.append(f"aclgraph capture guard {capture.status}: {detail}")
            payload["promotion_reasons"] = list(reasons)

    raw_binding = merged.get("sanitizer_binding")
    parsed_binding = _ParsedSanitizerBinding()
    if raw_binding is not None:
        if not isinstance(raw_binding, Mapping):
            raise ValueError("universal bench sanitizer_binding must be a JSON object")
        parsed_binding = _parse_sanitizer_binding_mapping(raw_binding)
    else:
        fallback_binding = {
            k: merged[k]
            for k in (
                "source_sha256",
                "headers_sha256",
                "gen_params_sha256",
                "abi_sha256",
                "release_artifact_sha256",
                "artifact_sha256",
                "sanitizer_artifact_sha256",
                "allowed_sanitizer_artifact_sha256s",
                "authorized_instrumentation_delta",
                "instrumentation_delta",
                "sku",
                "toolchain",
                "numeric_layout_policy",
                "run_id",
                "worker_id",
                "case_id",
                "variant",
                "expected_calls",
                "required_sanitizer_checks",
            )
            if k in merged and merged[k] is not None
        }
        if fallback_binding:
            parsed_binding = _parse_sanitizer_binding_mapping(fallback_binding)

    merged_checks = tuple(dict.fromkeys((*parsed_binding.required_checks, *required_sanitizer_checks)))
    sanitizer_requested = bool(require_sanitizer or sanitizer_reports or merged_checks)
    if sanitizer_requested:
        requested_scopes.append("sanitizer")
        raw_kname = merged.get("kernel_name")
        allowed_entries = frozenset({raw_kname}) if isinstance(raw_kname, str) and raw_kname.strip() else frozenset()
        receipt_release_sha = parsed_binding.release_artifact_sha256
        if (
            candidate_artifact_sha256 is not None
            and receipt_release_sha is not None
            and candidate_artifact_sha256 != receipt_release_sha
        ):
            raise ValueError("--artifact-sha256 conflicts with receipt sanitizer_binding release_artifact_sha256")
        effective_release_sha = candidate_artifact_sha256 or receipt_release_sha

        if service_run_id is not None:
            auth_runs = frozenset({service_run_id})
            if parsed_binding.allowed_run_ids:
                allowed_runs = auth_runs & parsed_binding.allowed_run_ids
                if not allowed_runs:
                    raise ValueError("--service-run-id conflicts with receipt sanitizer_binding run_id")
            else:
                allowed_runs = auth_runs
        else:
            allowed_runs = parsed_binding.allowed_run_ids

        # Bind verified sanitizer BuildManifest when present (`sanitizer_build_manifest` or sibling `sanitizer_build.json`).
        receipt_dir = receipt_path.resolve(strict=True).parent
        ub_san_manifest_path: Path | None = None
        if parsed_binding.sanitizer_build_manifest is not None:
            cand_ub_san = Path(parsed_binding.sanitizer_build_manifest)
            ub_san_manifest_path = cand_ub_san if cand_ub_san.is_absolute() else (receipt_dir / cand_ub_san)
        else:
            default_ub_san = receipt_dir / "sanitizer_build.json"
            if default_ub_san.is_file():
                ub_san_manifest_path = default_ub_san
        ub_san_by_entry_abi: dict[tuple[str, str], list[tuple[str, frozenset[str], str | None]]] = (
            _load_verified_sanitizer_manifest(ub_san_manifest_path, parsed_binding.source_sha256)
            if ub_san_manifest_path is not None
            else {}
        )

        ub_base_records: list[BoundSanitizerEntryRecord] = []
        if parsed_binding.entry_bindings:
            for eb in parsed_binding.entry_bindings:
                if allowed_entries and eb.entry not in allowed_entries:
                    continue
                if eb.run_id is not None:
                    eb_runs = frozenset({eb.run_id}) & allowed_runs if allowed_runs else frozenset({eb.run_id})
                else:
                    eb_runs = allowed_runs
                if eb.worker_id is not None:
                    eb_workers = (
                        frozenset({eb.worker_id}) & parsed_binding.allowed_worker_ids
                        if parsed_binding.allowed_worker_ids
                        else frozenset({eb.worker_id})
                    )
                else:
                    eb_workers = parsed_binding.allowed_worker_ids
                if eb.release_artifact_sha256 is not None and effective_release_sha is not None and eb.release_artifact_sha256 != effective_release_sha:
                    continue
                rec_rel = eb.release_artifact_sha256 or effective_release_sha
                if eb.abi_sha256 is not None and parsed_binding.abi_sha256 is not None and eb.abi_sha256 != parsed_binding.abi_sha256:
                    continue
                rec_abi = eb.abi_sha256 or parsed_binding.abi_sha256
                if not eb_runs or not eb_workers or rec_rel is None or rec_abi is None:
                    continue
                pair_key = (eb.entry, rec_abi)
                san_matches: list[tuple[str, frozenset[str], str | None]] = []
                if pair_key in ub_san_by_entry_abi:
                    san_matches = ub_san_by_entry_abi[pair_key]
                rec_calls = (
                    eb.expected_calls
                    if eb.expected_calls is not None
                    else _expected_calls_for_entry(parsed_binding, eb.entry)
                )
                for r_id in sorted(eb_runs):
                    for w_id in sorted(eb_workers):
                        if san_matches:
                            for s_sha, s_delta, s_sku in san_matches:
                                if parsed_binding.sku is not None and s_sku is not None and parsed_binding.sku != s_sku:
                                    continue
                                if eb.sanitizer_artifact_sha256 is not None and s_sha != eb.sanitizer_artifact_sha256:
                                    continue
                                if eb.authorized_instrumentation_delta is not None and s_delta != eb.authorized_instrumentation_delta:
                                    continue
                                ub_base_records.append(
                                    BoundSanitizerEntryRecord(
                                        entry=eb.entry,
                                        run_id=r_id,
                                        worker_id=w_id,
                                        release_artifact_sha256=rec_rel,
                                        abi_sha256=rec_abi,
                                        sku=parsed_binding.sku or s_sku,
                                        variant=eb.variant,
                                        sanitizer_artifact_sha256=s_sha,
                                        authorized_instrumentation_delta=s_delta,
                                        expected_calls=rec_calls,
                                    )
                                )
                        elif eb.sanitizer_artifact_sha256 is None and eb.authorized_instrumentation_delta is None:
                            ub_base_records.append(
                                BoundSanitizerEntryRecord(
                                    entry=eb.entry,
                                    run_id=r_id,
                                    worker_id=w_id,
                                    release_artifact_sha256=rec_rel,
                                    abi_sha256=rec_abi,
                                    sku=parsed_binding.sku,
                                    variant=eb.variant,
                                    expected_calls=rec_calls,
                                )
                            )
        elif (
            allowed_entries
            and allowed_runs
            and parsed_binding.allowed_worker_ids
            and effective_release_sha is not None
            and parsed_binding.abi_sha256 is not None
        ):
            for e_name in sorted(allowed_entries):
                e_calls = _expected_calls_for_entry(parsed_binding, e_name)
                pair_key = (e_name, parsed_binding.abi_sha256)
                ub_san_matches: list[tuple[str, frozenset[str], str | None]] = []
                if pair_key in ub_san_by_entry_abi:
                    ub_san_matches = ub_san_by_entry_abi[pair_key]
                for r_id in sorted(allowed_runs):
                    for w_id in sorted(parsed_binding.allowed_worker_ids):
                        if ub_san_matches:
                            for s_sha, s_delta, s_sku in ub_san_matches:
                                if parsed_binding.sku is not None and s_sku is not None and parsed_binding.sku != s_sku:
                                    continue
                                ub_base_records.append(
                                    BoundSanitizerEntryRecord(
                                        entry=e_name,
                                        run_id=r_id,
                                        worker_id=w_id,
                                        release_artifact_sha256=effective_release_sha,
                                        abi_sha256=parsed_binding.abi_sha256,
                                        sku=parsed_binding.sku or s_sku,
                                        sanitizer_artifact_sha256=s_sha,
                                        authorized_instrumentation_delta=s_delta,
                                        expected_calls=e_calls,
                                    )
                                )
                        else:
                            ub_base_records.append(
                                BoundSanitizerEntryRecord(
                                    entry=e_name,
                                    run_id=r_id,
                                    worker_id=w_id,
                                    release_artifact_sha256=effective_release_sha,
                                    abi_sha256=parsed_binding.abi_sha256,
                                    sku=parsed_binding.sku,
                                    expected_calls=e_calls,
                                )
                            )

        ub_bound_records = _filter_bound_records_by_sidecar_sanitizer(ub_base_records, parsed_binding)
        ub_abi_acc: dict[str, set[str]] = defaultdict(set)
        ub_rel_acc: dict[str, set[str]] = defaultdict(set)
        ub_san_acc: dict[str, set[str]] = defaultdict(set)
        for rec in ub_bound_records:
            ub_abi_acc[rec.entry].add(rec.abi_sha256)
            ub_rel_acc[rec.entry].add(rec.release_artifact_sha256)
            if rec.sanitizer_artifact_sha256 is not None:
                ub_san_acc[rec.entry].add(rec.sanitizer_artifact_sha256)
        ub_abi_by_entry = {k: frozenset(v) for k, v in ub_abi_acc.items()}
        ub_rel_by_entry = {k: frozenset(v) for k, v in ub_rel_acc.items()}
        ub_san_by_entry = {k: frozenset(v) for k, v in ub_san_acc.items()}
        ub_allowed_workers = (
            frozenset(r.worker_id for r in ub_bound_records)
            if ub_bound_records
            else parsed_binding.allowed_worker_ids
        )
        ub_allowed_variants = parsed_binding.allowed_variants
        if not ub_allowed_variants and parsed_binding.entry_bindings:
            eb_ub_vars = frozenset(eb.variant for eb in parsed_binding.entry_bindings if eb.variant is not None)
            if eb_ub_vars:
                ub_allowed_variants = eb_ub_vars

        binding = ExpectedSanitizerBinding(
            allowed_entries=frozenset(r.entry for r in ub_bound_records) or allowed_entries,
            source_sha256=parsed_binding.source_sha256,
            headers_sha256=parsed_binding.headers_sha256,
            gen_params_sha256=parsed_binding.gen_params_sha256,
            abi_sha256=None if ub_abi_by_entry else parsed_binding.abi_sha256,
            abi_sha256_by_entry=ub_abi_by_entry,
            release_artifact_sha256=None if ub_rel_by_entry else effective_release_sha,
            release_artifact_sha256_by_entry=ub_rel_by_entry,
            sanitizer_artifact_sha256=None,
            sanitizer_artifact_sha256_by_entry=ub_san_by_entry,
            authorized_instrumentation_delta=parsed_binding.authorized_instrumentation_delta,
            sku=parsed_binding.sku,
            toolchain=parsed_binding.toolchain,
            numeric_layout_policy=parsed_binding.numeric_layout_policy,
            allowed_run_ids=frozenset(r.run_id for r in ub_bound_records) or allowed_runs,
            allowed_worker_ids=ub_allowed_workers,
            allowed_case_ids=parsed_binding.allowed_case_ids,
            allowed_variants=ub_allowed_variants,
            expected_calls=parsed_binding.expected_calls,
            expected_calls_by_entry=parsed_binding.expected_calls_by_entry,
            strict_direct_elf=merged.get("backend") == "direct_elf",
            bound_records=tuple(ub_bound_records),
            enforce_bound_records=bool(ub_bound_records or parsed_binding.entry_bindings),
        )
        sanitizer_gate = verify_sanitizer_reports(
            sanitizer_reports,
            binding=binding,
            required_checks=merged_checks,
            require_sanitizer=True,
        )
        payload["sanitizer_verdict"] = sanitizer_gate.verdict.value
        payload["sanitizer_gate"] = sanitizer_gate.to_dict()
        if sanitizer_gate.verdict is Verdict.PASS:
            achieved_scopes.append("sanitizer")
        else:
            passed = False
            if sanitizer_gate.verdict is Verdict.FAIL:
                payload["promotion_verdict"] = PromotionVerdict.FAIL.value
            elif payload["promotion_verdict"] == PromotionVerdict.PASS.value:
                payload["promotion_verdict"] = PromotionVerdict.UNCOLLECTED.value
            reasons.extend(sanitizer_gate.failures)
            payload["promotion_reasons"] = list(reasons)
    else:
        payload["sanitizer_verdict"] = Verdict.UNCOLLECTED.value
        payload["sanitizer_gate"] = None

    scope = VerificationScope(tuple(requested_scopes), tuple(achieved_scopes))
    payload["requested_scope"] = list(scope.requested_scope)
    payload["achieved_scope"] = list(scope.achieved_scope)
    payload["physics_failures"] = list(reasons)
    return passed, payload


def probe_environment_capabilities(sku: str, *, timeout_s: float = 10.0) -> TargetEnvironmentCapability:
    """Return separated static hardware capabilities and live target software availability."""
    from mindie_agent.kernel.build import probe_target_environment

    return probe_target_environment(require_canonical_sku(sku), timeout_s=timeout_s)


def solve_tile_problem_file(
    problem_path: Path,
    *,
    top_k: int = 5,
    emit_resource_plan: Path | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Run pure-Python offline tile-solve on a `mindie-tile-problem/1` JSON file."""
    from mindie_agent.contracts.kernel import SolveStatus
    from mindie_agent.kernel.tile_solve import (
        load_tile_problem,
        solve_result_to_dict,
        solve_tile_problem,
        write_candidate_resource_plans,
    )

    problem = load_tile_problem(problem_path)
    result = solve_tile_problem(problem, top_k=top_k)
    emitted: tuple[Path, ...] = ()
    if emit_resource_plan is not None and result.candidates:
        emitted = write_candidate_resource_plans(result, emit_resource_plan)
    payload = solve_result_to_dict(result, emitted_resource_plans=emitted)
    return result.status is SolveStatus.SOLVED, payload


def init_kernel_motif(
    motif: str,
    out: Path,
    *,
    sku: str = "Ascend950DT_9582",
    backend: str | None = None,
    force: bool = False,
) -> dict[str, _JsonValue]:
    """Generate a clean-room compilable Ascend kernel starter project on target."""
    from dataclasses import asdict

    from mindie_agent.kernel.motif_generator import generate_motif_project

    canonical_sku = resolve_scaffold_sku(sku)
    result = generate_motif_project(motif, out, sku=canonical_sku, backend=backend, force=force)
    return asdict(result)


def build_shared_or_ablation_kernel(
    *,
    source: Path,
    sdk: str | None,
    output: Path | None,
    mode: BuildMode,
    kind: Literal["elf", "shared"],
    entries: tuple[str, ...],
    abi: Path | None,
    includes: tuple[Path, ...],
    defines: tuple[str, ...],
    flags: tuple[str, ...],
    ablate: tuple[str, ...],
    ablate_all: bool,
    syntax_only: bool,
    sku: str | None = None,
    purpose: BuildPurpose | None = None,
    template_version: str = "",
    constexpr_defines: tuple[str, ...] = (),
    lowering: str = "",
) -> tuple[bool, dict[str, _JsonValue]]:
    """Extended target-local build supporting syntax-only precheck, shared .so, and 5-PIPE ablation."""
    from dataclasses import asdict

    from mindie_agent.kernel.build import (
        BuildRequest,
        PipeAblationKind,
        SharedLibRequest,
        ablation_request,
        build_pipe_ablation_matrix,
        compile_device,
        compile_shared_lib,
        detect_sdk_identity,
        read_sibling_motif_sku,
        resolve_executable_sku,
        syntax_precheck,
    )

    if syntax_only:
        if kind != "elf" or ablate or ablate_all:
            raise ValueError("--syntax-only cannot be combined with --kind shared, --ablate, or --ablate-all")
        if mode is not BuildMode.RELEASE:
            raise ValueError("--syntax-only cannot be combined with --mode sanitizer")
        from mindie_agent.kernel.compile_diagnostics import diagnose_compile_log

        diag = syntax_precheck(source, includes=includes, macros=defines, flags=flags, sku=sku)
        reported_sku = require_canonical_sku(sku) if sku is not None else read_sibling_motif_sku(source)
        has_errors = any(f.severity in {"error", "fatal error"} for f in diag.findings)
        compile_diag = diagnose_compile_log(diag.raw_output)
        return not has_errors, {
            "mode": "syntax_only",
            "sku": reported_sku,
            "cold_ms": diag.cold_ms,
            "warm_ms": diag.warm_ms,
            "error_count": sum(1 for f in diag.findings if f.severity in {"error", "fatal error"}),
            "findings": [asdict(f) for f in diag.findings],
            "remediation_hints": list(compile_diag.remediation_hints),
            "compile_diagnosis": asdict(compile_diag),
        }
    resolved_sku = resolve_executable_sku(source, sku)
    resolved_sdk = sdk or detect_sdk_identity()
    if output is None:
        raise ValueError("--output is required unless --syntax-only is set")
    if kind == "shared":
        if ablate or ablate_all:
            raise ValueError("--kind shared cannot be combined with --ablate or --ablate-all")
        if entries or abi is not None:
            raise ValueError("--kind shared does not take Direct-ELF --entry or --abi flags")
        req = SharedLibRequest(
            source=source,
            sdk=resolved_sdk,
            mode=mode,
            includes=includes,
            macros=defines,
            flags=flags,
            sku=resolved_sku,
            purpose=purpose,
            template_version=template_version,
            constexpr_defines=constexpr_defines,
            lowering=lowering,
        )
        try:
            res = compile_shared_lib(req, output)
        except RuntimeError as exc:
            enriched = _enrich_compile_error(exc)
            if enriched is not exc:
                raise enriched from exc
            raise
        return True, {
            "kind": "shared",
            "build_key": res.artifact.build_key,
            "artifact_sha256": res.artifact.artifact_sha256,
            "sdk": res.artifact.sdk,
            "sku": res.artifact.sku,
            "mode": res.artifact.mode.value,
            "purpose": res.artifact.purpose.value,
            "is_release_eligible": res.artifact.is_release_eligible,
            "shared_lib": str(res.library),
            "manifest": str(res.directory / "manifest.json"),
            "cache_hit": res.cache_hit,
        }
    if not entries or abi is None:
        raise ValueError("Direct-ELF build requires --entry and --abi (or use --kind shared / --syntax-only)")
    is_ablating = bool(ablate or ablate_all)
    if is_ablating:
        if mode is BuildMode.SANITIZER:
            raise ValueError("--ablate/--ablate-all cannot be combined with --mode sanitizer")
        if purpose is not None and purpose is not BuildPurpose.PIPE_DROP:
            raise ValueError(
                f"--ablate/--ablate-all cannot be combined with --purpose {purpose.value!r} "
                "(only 'pipe_drop' or omitted is allowed)"
            )
    abi_obj = _contract(abi, ParameterABI)
    base_req = BuildRequest(
        source=source,
        entries=entries,
        abi=abi_obj,
        mode=mode,
        sdk=resolved_sdk,
        includes=includes,
        macros=defines,
        flags=flags,
        sku=resolved_sku,
        purpose=None if is_ablating else purpose,
        template_version=template_version,
        constexpr_defines=constexpr_defines,
        lowering=lowering,
    )
    ablation_map = {
        "mte2": PipeAblationKind.DROP_MTE2,
        "cube": PipeAblationKind.DROP_CUBE,
        "fixpipe": PipeAblationKind.DROP_FIXPIPE,
        "vec": PipeAblationKind.DROP_VEC,
        "mte3": PipeAblationKind.DROP_MTE3,
    }
    if ablate_all or len(ablate) > 1:
        selected = None if ablate_all else tuple(ablation_map[name] for name in ablate)
        matrix = (
            build_pipe_ablation_matrix(base_req, output)
            if selected is None
            else build_pipe_ablation_matrix(base_req, output, ablations=selected)
        )
        variants_payload: list[_JsonValue] = [
            {
                "ablation": v.ablation.value,
                "macro": v.macro,
                "sku": v.result.artifact.sku,
                "purpose": v.result.artifact.purpose.value,
                "is_release_eligible": v.result.artifact.is_release_eligible,
                "build_key": v.result.artifact.build_key,
                "artifact_sha256": v.result.artifact.artifact_sha256,
                "elf": str(v.result.elf),
                "cache_hit": v.result.cache_hit,
            }
            for v in matrix.variants
        ]
        return True, {
            "kind": "elf_ablation_matrix",
            "sku": resolved_sku,
            "baseline_elf": str(matrix.baseline.result.elf),
            "variants": variants_payload,
        }
    if len(ablate) == 1:
        req_one = ablation_request(base_req, ablation_map[ablate[0]])
        try:
            res_one = compile_device(req_one, output)
        except RuntimeError as exc:
            enriched = _enrich_compile_error(exc)
            if enriched is not exc:
                raise enriched from exc
            raise
        return True, {
            "kind": "elf",
            "ablation": ablate[0],
            "sku": res_one.artifact.sku,
            "purpose": res_one.artifact.purpose.value,
            "is_release_eligible": res_one.artifact.is_release_eligible,
            "build_key": res_one.artifact.build_key,
            "artifact_sha256": res_one.artifact.artifact_sha256,
            "abi_sha256": res_one.artifact.abi.digest,
            "entries": list(res_one.artifact.entries),
            "mode": res_one.artifact.mode.value,
            "elf": str(res_one.elf),
            "manifest": str(res_one.directory / "manifest.json"),
            "cache_hit": res_one.cache_hit,
        }
    try:
        res_elf = compile_device(base_req, output)
    except RuntimeError as exc:
        enriched = _enrich_compile_error(exc)
        if enriched is not exc:
            raise enriched from exc
        raise
    return True, {
        "sku": res_elf.artifact.sku,
        "purpose": res_elf.artifact.purpose.value,
        "is_release_eligible": res_elf.artifact.is_release_eligible,
        "build_key": res_elf.artifact.build_key,
        "artifact_sha256": res_elf.artifact.artifact_sha256,
        "abi_sha256": res_elf.artifact.abi.digest,
        "entries": list(res_elf.artifact.entries),
        "mode": res_elf.artifact.mode.value,
        "elf": str(res_elf.elf),
        "manifest": str(res_elf.directory / "manifest.json"),
        "cache_hit": res_elf.cache_hit,
    }


def run_overlay_cli(
    *,
    base_package: Path | None = None,
    layer_specs: Sequence[str] = (),
    out: Path | None = None,
    force: bool = False,
    verify_receipt: Path | None = None,
    require_kernels: Sequence[str] = (),
    min_hits: int = 1,
    expected_run_id: str | None = None,
    expected_overlay_sha256: str | None = None,
    expected_ranks: Sequence[int] | None = None,
    expected_loaded_sha256: str | None = None,
    require_loaded_sha256: bool = False,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Compose a zero-invasion multi-layer symlink overlay or verify a runtime hit receipt."""
    from dataclasses import asdict

    from mindie_agent.kernel.target_kit.overlay_stacker import (
        OverlayLayerSpec,
        build_symlink_overlay,
        verify_hit_receipt,
    )

    if verify_receipt is not None:
        if not require_kernels:
            raise ValueError("--verify-receipt requires at least one --require-kernel")
        check = verify_hit_receipt(
            verify_receipt,
            require_kernels,
            min_hits=min_hits,
            expected_run_id=expected_run_id,
            expected_overlay_sha256=expected_overlay_sha256,
            expected_ranks=tuple(expected_ranks) if expected_ranks is not None else None,
            expected_loaded_sha256=expected_loaded_sha256,
            require_loaded_sha256=require_loaded_sha256,
        )
        return check.passed, asdict(check)

    if base_package is None or out is None or not layer_specs:
        raise ValueError("overlay composition requires --base-package, --out, and at least one --layer ID:REL=SRC")
    cwd = Path.cwd()
    grouped: dict[str, dict[str, Path]] = {}
    for raw in layer_specs:
        layer_id, sep1, rest = raw.partition(":")
        rel_path, sep2, src_str = rest.partition("=")
        if not sep1 or not sep2 or not layer_id.strip() or not rel_path.strip() or not src_str.strip():
            raise ValueError(f"invalid --layer format {raw!r}; expected LAYER_ID:REL_PATH=SOURCE_FILE")
        raw_src = Path(src_str.strip())
        resolved_src = raw_src.resolve() if raw_src.is_absolute() else (cwd / raw_src).resolve()
        grouped.setdefault(layer_id.strip(), {})[rel_path.strip()] = resolved_src
    pkg_name = base_package.resolve().name
    layers = tuple(
        OverlayLayerSpec(
            layer_id=lid,
            package_name=pkg_name,
            source_root=cwd,
            patched_files=files,
        )
        for lid, files in grouped.items()
    )
    comp = build_symlink_overlay(base_package, layers, out, force=force)
    file_hashes_json: dict[str, _JsonValue] = {k: v for k, v in comp.file_hashes.items()}
    return True, {
        "overlay_root": str(comp.overlay_root),
        "overlay_sha256": comp.overlay_sha256,
        "pythonpath_entry": comp.pythonpath_entry,
        "layers": list(comp.layers),
        "file_hashes": file_hashes_json,
        "manifest_path": str(comp.manifest_path),
        "activation_command": comp.activation_command,
        "rollback_command": comp.rollback_command,
    }


def run_jit_cli(
    *,
    mode: Literal["run_plan", "dry_run", "probe_capabilities"],
    plan_path: Path | None = None,
    out_path: Path | None = None,
    launcher_so: Path | None = None,
    benchmark_samples: int = 1,
    capture_graph: bool = True,
    timeout_s: float | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Bridge `mindie kernel jit` to isolated `kernel/jit_session.py` & `target_kit/jit_runtime.py`."""
    import json
    from dataclasses import asdict

    from mindie_agent.core.io import atomic_write_text
    from mindie_agent.kernel.jit_session import (
        dry_run_jit_session_plan,
        load_jit_session_plan,
        run_jit_session,
    )
    from mindie_agent.kernel.target_kit.jit_runtime import (
        probe_native_launcher_capabilities,
    )

    def _roundtrip_json_dict(raw_mapping: Mapping[str, object]) -> dict[str, _JsonValue]:
        decoded: dict[str, _JsonValue] = json.loads(json.dumps(raw_mapping, sort_keys=True))
        return decoded

    if mode == "probe_capabilities":
        probe = probe_native_launcher_capabilities(launcher_so=launcher_so)
        payload = _roundtrip_json_dict({"schema": "mindie.jit-capability-probe/1", **asdict(probe)})
        if out_path is not None:
            atomic_write_text(out_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            payload["report_path"] = str(out_path)
        return probe.graph_hot_swap_supported, payload

    if plan_path is None:
        raise ValueError("jit requires --plan PATH unless --probe-capabilities is set")
    session_start_ns = time.monotonic_ns()
    plan = load_jit_session_plan(plan_path)
    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"--timeout must be a finite positive number, got {timeout_s!r}")
        plan = replace(plan, max_session_seconds=float(timeout_s))

    if mode == "dry_run":
        dry_raw = dry_run_jit_session_plan(plan)
        dry_payload = _roundtrip_json_dict(dry_raw)
        if out_path is not None:
            atomic_write_text(out_path, json.dumps(dry_payload, indent=2, sort_keys=True) + "\n")
            dry_payload["report_path"] = str(out_path)
        return bool(dry_raw["passed"]), dry_payload

    deadline_ns = session_start_ns + int(plan.max_session_seconds * 1_000_000_000)
    if "deadline_ns" in inspect.signature(run_jit_session).parameters:
        from mindie_agent.contracts.jit import JitSessionPlan, JitSessionReport

        class _DeadlineJitRunner(Protocol):
            def __call__(
                self,
                plan: JitSessionPlan,
                *,
                launcher_so: Path | str | None = None,
                capture_graph: bool = True,
                benchmark_samples: int = 1,
                deadline_ns: int | None = None,
            ) -> JitSessionReport: ...

        deadline_runner = cast(_DeadlineJitRunner, run_jit_session)
        report = deadline_runner(
            plan,
            launcher_so=launcher_so,
            capture_graph=capture_graph,
            benchmark_samples=benchmark_samples,
            deadline_ns=deadline_ns,
        )
    else:
        report = run_jit_session(
            plan,
            launcher_so=launcher_so,
            capture_graph=capture_graph,
            benchmark_samples=benchmark_samples,
        )
    report_payload = _roundtrip_json_dict(asdict(report))
    if out_path is not None:
        atomic_write_text(out_path, json.dumps(report_payload, indent=2, sort_keys=True) + "\n")
        report_payload["report_path"] = str(out_path)
    return report.passed, report_payload


def run_comm_fusion_cli(
    *,
    mode: Literal["probe_capabilities", "dry_run", "verify_overlap", "bench_2die"],
    sku: str | None = None,
    offline: bool = False,
    plan_path: Path | None = None,
    overlap_trace_path: Path | None = None,
    backend: object | None = None,
    low_bit_dtype: str | None = "int8",
    num_chunks: int = 8,
    chunk_rows: int = 128,
    hidden_dim: int = 2048,
    ffn_dim: int = 1024,
    credit_depth: int = 2,
    warmup: int = 2,
    iters: int = 7,
    timeout_s: int = 75,
    out_path: Path | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Bridge `mindie kernel comm-fusion` to isolated `kernel/comm_fusion.py` & `target_kit/comm_fusion_bench.py`."""
    import json

    from mindie_agent.contracts.comm_fusion import (
        FabricBackend,
        loads_comm_fusion_plan,
        loads_overlap_trace_intervals,
    )
    from mindie_agent.core.io import atomic_write_text
    from mindie_agent.kernel.comm_fusion import compute_causal_overlap, dry_run_comm_fusion_plan
    from mindie_agent.kernel.target_kit.comm_fusion_bench import (
        probe_local_fabric_capabilities,
        run_dual_die_comm_fusion_bench,
    )

    def _roundtrip_json_dict(raw_mapping: Mapping[str, object]) -> dict[str, _JsonValue]:
        decoded: dict[str, _JsonValue] = json.loads(json.dumps(raw_mapping, sort_keys=True))
        return decoded

    if mode == "probe_capabilities":
        matrix = probe_local_fabric_capabilities(sku=sku, offline=offline)
        payload = _roundtrip_json_dict(matrix.to_dict())
        if out_path is not None:
            atomic_write_text(out_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            payload["report_path"] = str(out_path)
        passed = True if offline else (matrix.recommended_first_slice_backend is not None)
        return passed, payload

    if mode == "dry_run":
        if plan_path is None:
            raise ValueError("dry_run requires --plan PATH")
        plan = loads_comm_fusion_plan(plan_path.read_text(encoding="utf-8"))
        if sku is not None and plan.sku != sku:
            raise ValueError(
                f"--sku {sku!r} contradicts plan.sku {plan.sku!r} in {plan_path}; "
                "refusing silent SKU override"
            )
        dry_raw = dry_run_comm_fusion_plan(plan)
        dry_payload = _roundtrip_json_dict(dry_raw)
        if out_path is not None:
            atomic_write_text(out_path, json.dumps(dry_payload, indent=2, sort_keys=True) + "\n")
            dry_payload["report_path"] = str(out_path)
        return bool(dry_raw["passed"]), dry_payload

    if mode == "verify_overlap":
        if overlap_trace_path is None:
            raise ValueError("verify_overlap requires --verify-overlap PATH")
        rank, baseline_us, overlapped_us, intervals = loads_overlap_trace_intervals(
            overlap_trace_path.read_text(encoding="utf-8")
        )
        rep = compute_causal_overlap(
            intervals,
            rank=rank,
            baseline_serial_us=baseline_us,
            overlapped_e2e_us=overlapped_us,
        )
        ovl_payload = _roundtrip_json_dict(rep.to_dict())
        if out_path is not None:
            atomic_write_text(out_path, json.dumps(ovl_payload, indent=2, sort_keys=True) + "\n")
            ovl_payload["report_path"] = str(out_path)
        return rep.overlap_milestone_passed, ovl_payload

    resolved_backend = backend if isinstance(backend, FabricBackend) else FabricBackend(str(backend or "HCOMM"))
    prog = run_dual_die_comm_fusion_bench(
        sku=sku,
        backend=resolved_backend,
        num_chunks=num_chunks,
        chunk_rows=chunk_rows,
        hidden_dim=hidden_dim,
        ffn_dim=ffn_dim,
        credit_depth=credit_depth,
        low_bit_dtype=low_bit_dtype,
        warmup=warmup,
        iters=iters,
        timeout_s=timeout_s,
    )
    prog_payload = _roundtrip_json_dict(prog.to_dict())
    if out_path is not None:
        atomic_write_text(out_path, json.dumps(prog_payload, indent=2, sort_keys=True) + "\n")
        prog_payload["report_path"] = str(out_path)
    return prog.passed, prog_payload
