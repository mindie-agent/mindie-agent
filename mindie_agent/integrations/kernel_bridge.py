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
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, Protocol, TypeAlias, TypeVar

from mindie_agent.contracts.codec import IRCodec, load_json
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BenchMode,
    BiuReport,
    BiuStart,
    BlockKernelDispatch,
    BuildArtifact,
    BuildMode,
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
    ResourcePlan,
    Role,
    SanitizerReport,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconPeaks,
    SiliconTier,
    StageTiming,
    StrategyKind,
    SublayerKind,
    TimingRun,
    Verdict,
    resolve_scaffold_sku,
)
from mindie_agent.contracts.reconciliation import ReconciliationScope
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
) -> DeviceVerification:
    from mindie_agent.kernel.attribution import verify_runs

    device = verify_runs(artifacts, runs, source_sha256)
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


_BUILD_CODEC = IRCodec((BuildPaths,), {})


def build_kernel(job: BuildPaths, *, stage_name: str = "") -> tuple[BuildArtifact, bool]:
    from mindie_agent.kernel.build import BuildRequest, compile_device, stage_build

    request = BuildRequest(
        Path(job.source), job.entries, _contract(Path(job.abi), ParameterABI), job.mode, job.sdk,
        tuple(map(Path, job.includes)), job.macros, job.flags,
    )
    root = Path(job.output)
    if not stage_name:
        done = compile_device(request, root)
    else:
        if not re.fullmatch(r"\.stage-[0-9a-f]{32}", stage_name):
            raise ValueError("invalid compile stage")
        stage = root / job.mode.value / stage_name
        stage.mkdir(mode=0o700, parents=True, exist_ok=False)
        done = stage_build(request, stage, Deadline.from_timeout(60))
    return done.artifact, done.cache_hit


def finish_stage(job: BuildPaths, stage_name: str, artifact: BuildArtifact, hit: bool) -> bool:
    """Called on the target only after the coordinator confirms terminal drain and release."""
    from mindie_agent.kernel.build import discard_stage, publish, read_artifact

    if type(hit) is not bool or not re.fullmatch(r"\.stage-[0-9a-f]{32}", stage_name):
        raise ValueError("invalid compile stage")
    cache = Path(job.output) / job.mode.value
    stage = cache / stage_name
    if (artifact.mode, artifact.entries, artifact.abi) != (job.mode, job.entries, _contract(Path(job.abi), ParameterABI)):
        raise ValueError("staged build differs from the requested mode, entries or ABI")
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
class SanitizerInput:
    log: Path
    tool: str
    target: str
    calls: int
    rc: int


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
    sanitizer: SanitizerReport | None
    capture_guard: CaptureCheck | None
    physics: tuple[PhysicsReport, ...]
    physics_failures: tuple[GateCode, ...]

    @property
    def passed(self) -> bool:
        return (
            self.structure is Verdict.PASS and self.quality is not Verdict.FAIL and not self.physics_failures
            and (self.timing is None or self.performance is Verdict.PASS)
            and (self.sanitizer is None or self.sanitizer.verdict is Verdict.PASS)
            and (self.capture_guard is None or self.capture_guard.status == "clean")
        )


def verify_kernel(
    bundle: Path, mode: BenchMode, *, timings: Path | None = None,
    quality: Path | None = None, sanitizer: SanitizerInput | None = None, capture_operations: Path | None = None,
    physics: Path | None = None, tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT, min_overlap: float = 0.35,
) -> KernelVerification:
    """Project independent runs for the CLI. Never use profile latencies as a speed verdict."""
    from mindie_agent.kernel.evaluate import (
        check_release_timings,
        evaluate_quality,
        evaluate_timing,
        parse_sanitizer,
    )

    if (mode is BenchMode.PROFILE) != (timings is None):
        raise ValueError("steady and flush require separate --timings. Profile accepts no timings")
    evidence = read_bundle(bundle, physics=physics)
    plan = KERNEL_CODEC.loads(evidence[0].content, expect=DevicePlan)
    if not isinstance(plan, DevicePlan):
        raise ValueError("missing device plan")
    run_id = plan.expected[0].key.worker.run
    device = verify_device_runs(evidence, frozenset({run_id}), plan.source_sha256,
                                tier=tier, min_overlap=min_overlap)
    failures = device.physics_failures if mode is not BenchMode.PROFILE or device.physics else ()
    timing = None
    safety = None
    capture = None
    comparisons: tuple[QualityPair, ...] = ()
    quality_verdict = Verdict.UNCOLLECTED
    if quality is not None:
        rows = _contract(quality, QualityRun)
        if rows.b_prefill.source_sha256 != plan.source_sha256:
            raise ValueError("quality candidate differs from the profiled source")
        comparisons = evaluate_quality(
            rows.a_prefill, rows.a_decode, rows.b_prefill, rows.b_decode, rows.b_batch, rows.b_single,
            max_kl=rows.max_kl, max_logprob_delta=rows.max_logprob_delta,
            a_batch=rows.a_batch, a_single=rows.a_single,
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
            data.pairs, data.mode, baseline_source=data.baseline_source, candidate_source=data.candidate_source,
            min_ratio=data.min_ratio, instrumented=data.instrumented, blocking=data.blocking,
        )
        check_release_timings(release, device.physics)
    if sanitizer is not None:
        if sanitizer.target not in {e.entry for e in plan.expected}:
            raise ValueError("sanitizer target outside the device plan")
        safety = parse_sanitizer(_bounded(sanitizer.log).decode(), sanitizer.target, sanitizer.calls,
                                 sanitizer.rc, tool=sanitizer.tool)
    if capture_operations is not None:
        from mindie_agent.debugger.aclgraph import inspect_capture_operations

        guard = inspect_capture_operations(load_json(_bounded(capture_operations), max_bytes=16 << 20))
        capture = CaptureCheck(guard.status, guard.operations_checked, guard.unevaluated_transfers,
                               tuple((v.kind, v.detail) for v in guard.violations))
    performance = (Verdict.FAIL if failures else timing.verdict) if timing else Verdict.UNCOLLECTED
    return KernelVerification(
        run_id, mode, device.loads_verified, len(plan.expected),
        sum(m.status is MatchStatus.MATCHED for m in device.matches),
        Verdict.PASS if device.verified else Verdict.FAIL, device.problems,
        performance, quality_verdict, comparisons, timing, safety, capture, device.physics, failures,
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


def verify_universal_bench_file(
    receipt_path: Path,
    *,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    min_overlap: float = 0.35,
    min_speedup: float = 1.15,
    physics_path: Path | None = None,
    quality_path: Path | None = None,
    capture_operations: Path | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Evaluate a format-agnostic mindie-universal-bench/1 receipt without requiring ET_EXEC."""
    from dataclasses import asdict

    from mindie_agent.contracts.kernel import PromotionVerdict
    from mindie_agent.kernel.evaluate import evaluate_universal_bench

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
    verdict = evaluate_universal_bench(
        merged,
        tier=tier,
        min_overlap=min_overlap,
        min_speedup=min_speedup,
    )
    payload: dict[str, _JsonValue] = asdict(verdict)
    reasons: list[_JsonValue] = list(verdict.promotion_reasons)
    passed = verdict.promotion_verdict is PromotionVerdict.PASS
    if capture_operations is not None:
        from mindie_agent.debugger.aclgraph import inspect_capture_operations

        guard = inspect_capture_operations(load_json(_bounded(capture_operations), max_bytes=16 << 20))
        capture = CaptureCheck(
            guard.status,
            guard.operations_checked,
            guard.unevaluated_transfers,
            tuple((v.kind, v.detail) for v in guard.violations),
        )
        payload["capture_guard"] = asdict(capture)
        if capture.status != "clean":
            passed = False
            payload["promotion_verdict"] = PromotionVerdict.FAIL.value
            payload["graph_replay_verdict"] = Verdict.FAIL.value
            detail = (
                "; ".join(f"{kind}: {msg}" for kind, msg in capture.violations)
                if capture.violations
                else f"operations_checked={capture.operations_checked}, unevaluated_transfers={capture.unevaluated_transfers}"
            )
            reasons.append(f"aclgraph capture guard {capture.status}: {detail}")
            payload["promotion_reasons"] = list(reasons)
    payload["physics_failures"] = list(reasons)
    return passed, payload


def diagnose_kernel_artifacts(
    *,
    fault_log: Path | None = None,
    binary: Path | None = None,
    ablation_json: Path | None = None,
    biu_db: Path | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Run white-box hardware diagnostics (PcSourceMapper, 5-PIPE ablation, and/or biu_perf.db)."""
    from dataclasses import asdict

    from mindie_agent.kernel.diagnostics import (
        AblationPipe,
        PipeAblationSample,
        analyze_pipe_ablation,
        diagnose_fault_log,
        parse_biu_perf_db,
    )

    if fault_log is None and ablation_json is None and biu_db is None:
        raise ValueError("specify at least one of --fault-log, --ablation-json, or --biu-db")
    if fault_log is not None and binary is None:
        raise ValueError("--fault-log requires --binary pointing to a device ELF or fat .so")

    payload: dict[str, _JsonValue] = {}
    ok = True
    if fault_log is not None and binary is not None:
        log_text = _bounded(fault_log).decode("utf-8", errors="replace")
        fault_report = diagnose_fault_log(binary, log_text)
        payload["fault_diagnosis"] = asdict(fault_report)
        if fault_report.status not in {"resolved", "partial"}:
            ok = False
    if ablation_json is not None:
        raw_doc = load_json(_bounded(ablation_json), max_bytes=16 << 20)
        if not isinstance(raw_doc, dict) or not isinstance(raw_doc.get("samples"), list):
            raise ValueError("--ablation-json must contain a JSON object with a 'samples' list")
        pipe_map: dict[str, AblationPipe] = {
            "baseline": "baseline",
            "mte2": "mte2",
            "drop_mte2": "mte2",
            "cube": "cube",
            "drop_cube": "cube",
            "fixpipe": "fixpipe",
            "drop_fixpipe": "fixpipe",
            "vec": "vec",
            "drop_vec": "vec",
            "mte3": "mte3",
            "drop_mte3": "mte3",
        }
        parsed_samples: list[PipeAblationSample] = []
        for idx, row in enumerate(raw_doc["samples"]):
            if not isinstance(row, Mapping):
                raise ValueError(f"ablation sample[{idx}] must be a JSON object")
            if "pipe" not in row or not isinstance(row["pipe"], str):
                raise ValueError(f"ablation sample[{idx}] missing string field 'pipe'")
            if "median_us" not in row:
                raise ValueError(f"ablation sample[{idx}] missing numeric field 'median_us'")
            pipe_name = row["pipe"].strip().lower()
            if pipe_name not in pipe_map:
                raise ValueError(
                    f"ablation sample[{idx}] has unknown pipe {row['pipe']!r}; "
                    f"expected one of {sorted(pipe_map)}"
                )
            median_val = _number(row["median_us"])
            series_floats: list[float] = []
            if "samples_us" in row and row["samples_us"] is not None:
                raw_series = row["samples_us"]
                if not isinstance(raw_series, list):
                    raise ValueError(f"ablation sample[{idx}].samples_us must be a JSON list")
                series_floats = [_number(v) for v in raw_series]
            parsed_samples.append(
                PipeAblationSample(
                    pipe=pipe_map[pipe_name],
                    median_us=median_val,
                    samples_us=tuple(series_floats),
                )
            )
        report = analyze_pipe_ablation(
            tuple(parsed_samples),
            active_cores=raw_doc.get("active_cores"),
            total_cores=raw_doc.get("total_cores"),
            l_star_us=raw_doc.get("l_star_us"),
            real_stride_ratio=raw_doc.get("real_stride_ratio"),
            barrier_count=raw_doc.get("barrier_count"),
        )
        payload["pipe_ablation"] = asdict(report)
    if biu_db is not None:
        biu_summary = parse_biu_perf_db(biu_db)
        payload["biu_perf"] = asdict(biu_summary)
        if biu_summary.status != "parsed":
            ok = False
    return ok, payload


def init_kernel_motif(
    motif: str,
    out: Path,
    *,
    sku: str = "Ascend950DT_9582",
    force: bool = False,
) -> dict[str, _JsonValue]:
    """Generate a clean-room compilable Ascend kernel starter project on target."""
    from dataclasses import asdict

    from mindie_agent.kernel.motif_generator import generate_motif_project

    canonical_sku = resolve_scaffold_sku(sku)
    result = generate_motif_project(motif, out, sku=canonical_sku, force=force)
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
        syntax_precheck,
    )

    if syntax_only:
        if kind != "elf" or ablate or ablate_all:
            raise ValueError("--syntax-only cannot be combined with --kind shared, --ablate, or --ablate-all")
        if mode is not BuildMode.RELEASE:
            raise ValueError("--syntax-only cannot be combined with --mode sanitizer")
        diag = syntax_precheck(source, includes=includes, macros=defines, flags=flags)
        has_errors = any(f.severity in {"error", "fatal error"} for f in diag.findings)
        return not has_errors, {
            "mode": "syntax_only",
            "cold_ms": diag.cold_ms,
            "warm_ms": diag.warm_ms,
            "error_count": sum(1 for f in diag.findings if f.severity in {"error", "fatal error"}),
            "findings": [asdict(f) for f in diag.findings],
        }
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
        )
        res = compile_shared_lib(req, output)
        return True, {
            "kind": "shared",
            "build_key": res.artifact.build_key,
            "artifact_sha256": res.artifact.artifact_sha256,
            "sdk": res.artifact.sdk,
            "mode": res.artifact.mode.value,
            "shared_lib": str(res.library),
            "manifest": str(res.directory / "manifest.json"),
            "cache_hit": res.cache_hit,
        }
    if not entries or abi is None:
        raise ValueError("Direct-ELF build requires --entry and --abi (or use --kind shared / --syntax-only)")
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
                "build_key": v.result.artifact.build_key,
                "artifact_sha256": v.result.artifact.artifact_sha256,
                "elf": str(v.result.elf),
                "cache_hit": v.result.cache_hit,
            }
            for v in matrix.variants
        ]
        return True, {
            "kind": "elf_ablation_matrix",
            "baseline_elf": str(matrix.baseline.result.elf),
            "variants": variants_payload,
        }
    if len(ablate) == 1:
        req_one = ablation_request(base_req, ablation_map[ablate[0]])
        res_one = compile_device(req_one, output)
        return True, {
            "kind": "elf",
            "ablation": ablate[0],
            "build_key": res_one.artifact.build_key,
            "artifact_sha256": res_one.artifact.artifact_sha256,
            "abi_sha256": res_one.artifact.abi.digest,
            "entries": list(res_one.artifact.entries),
            "mode": res_one.artifact.mode.value,
            "elf": str(res_one.elf),
            "manifest": str(res_one.directory / "manifest.json"),
            "cache_hit": res_one.cache_hit,
        }
    res_elf = compile_device(base_req, output)
    return True, {
        "build_key": res_elf.artifact.build_key,
        "artifact_sha256": res_elf.artifact.artifact_sha256,
        "abi_sha256": res_elf.artifact.abi.digest,
        "entries": list(res_elf.artifact.entries),
        "mode": res_elf.artifact.mode.value,
        "elf": str(res_elf.elf),
        "manifest": str(res_elf.directory / "manifest.json"),
        "cache_hit": res_elf.cache_hit,
    }


def run_sanitizer_cli(
    *,
    tool: Literal["memcheck", "synccheck", "racecheck"],
    command: tuple[str, ...],
    target_kernel: str | None = None,
    min_hits: int = 1,
    timeout_s: float = 120.0,
    binary: Path | None = None,
    log_dir: Path | None = None,
) -> tuple[bool, dict[str, _JsonValue]]:
    """Run timeout-isolated mssanitizer with anti-false-pass hit verification."""
    from mindie_agent.kernel.target_kit.sanitizer_runner import (
        SanitizerRunConfig,
        run_isolated_sanitizer,
    )

    cleaned = command[1:] if command and command[0] == "--" else command
    if not cleaned:
        raise ValueError("command to run under mssanitizer is required (pass after '--')")
    cfg = SanitizerRunConfig(
        tool=tool,
        command=tuple(cleaned),
        target_kernel=target_kernel,
        min_expected_hits=min_hits,
        timeout_s=timeout_s,
        binary_path=binary,
    )
    report = run_isolated_sanitizer(cfg, log_dir=log_dir)
    return report.passed, report.to_dict()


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
