# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic laws for kernel identity, capture scope, and reconciliation errors."""

from __future__ import annotations

import csv
import string
from collections.abc import Iterator
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import accumulate
from math import fsum, prod
from pathlib import Path
from random import Random
from typing import Literal

import pytest
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.profiler.reconcile.op_align import align_kernels, compare_op
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import CoreType
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    GroupedMatrixParams,
    MatrixKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepCaptureSummary,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SemanticRegion,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.public.errors import CapabilityGap
from mindie_agent.sim.reconciliation import (
    CaptureAccounting,
    ObservedKernel,
    ProfilerCapture,
    reconcile_four_layer,
)
from mindie_agent.sim.reconciliation.contracts import classify_observed_kernel_signature
from mindie_agent.sim.reconciliation.projection import _project_hardware, project_expected_kernel
from tests.property._pbt import for_all

Shape = tuple[int, ...]
Shapes = tuple[Shape, ...]
ShapeOperator = Literal["logits", "grouped", "attention"]
Spelling = Literal["exact", "normalized"]
Phase = Literal["prefill", "decode"]
BucketVector = tuple[int, int, int]
_SHAPE_OPERATORS: tuple[ShapeOperator, ...] = ("logits", "grouped", "attention")
_PROFILE_OPERATORS: tuple[ShapeOperator, ...] = ("grouped", "logits", "attention")
_BUCKET_NAMES = ("cube", "vector", "hbm", "comm", "aicpu", "host")
_REGION_KINDS = {
    "logits": "embedding_logits",
    "matrix": "projection",
    "grouped_gemm": "moe_block",
    "attention": "softmax_attention",
    "norm": "norm_residual",
}


@pytest.fixture
def hardware() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend910_9382", mode="disabled")


@pytest.fixture
def kernel_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The global fixture clears inherited configuration. Put this CSV's host
    # directories beside the evidence so each test owns all paths it can touch.
    for key in (
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
        "XDG_DATA_HOME", "XDG_CACHE_HOME", "MINDIE_CONFIG_HOME", "MINDIE_DATA_HOME",
        "MINDIE_DIAGNOSTICS_ROOT", "REMOTE_DEV_AUTH_DIR", "UV_CACHE_DIR", "TMPDIR",
        "TEMP", "TMP",
    ):
        directory = tmp_path / ({"USERPROFILE": "HOME", "TEMP": "TMPDIR", "TMP": "TMPDIR"}.get(key, key))
        directory.mkdir(exist_ok=True)
        monkeypatch.setenv(key, str(directory))
    return tmp_path / "kernel_details.csv"


@dataclass(frozen=True, slots=True)
class _Geometry:
    rows: int
    width: int
    columns: int
    batch: int = 1


@dataclass(frozen=True, slots=True)
class _Operator:
    symbol: str
    family: str
    spec: MatrixKernelSpec | AttentionKernelSpec | VectorNormKernelSpec
    inputs: Shapes
    output: Shape
    core: CoreType = "AIC"
    bound: BoundType = "aic"


def _operator(kind: ShapeOperator, g: _Geometry, *, phase: Phase = "decode") -> _Operator:
    if kind == "attention":
        query = (g.batch, g.rows, 16, g.width)
        kv = (g.batch, g.columns, 4, g.width)
        spec = AttentionKernelSpec(
            variant="gqa_prefill" if phase == "prefill" else "gqa_decode",
            phase=phase,
            batch_size=g.batch,
            query_tokens=g.batch * g.rows,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=g.width,
            v_head_dim=g.width,
            sequences=((g.rows, g.columns),) * g.batch,
            kv_layout="ND",
        )
        return _Operator("aclnnFusedInferAttentionScoreV2", kind, spec, (query, kv, kv), query, "MIX")
    grouped = None
    weight = (g.width, g.columns)
    if kind == "grouped":
        experts = 4
        counts = tuple(g.rows // experts + int(i < g.rows % experts) for i in range(experts))
        grouped = GroupedMatrixParams(
            group_rows=counts, allocated_rows=g.rows, group_list=tuple(accumulate(counts)),
        )
        weight = (experts, *weight)
    spec = MatrixKernelSpec(
        variant="grouped_gemm" if grouped else "dense_gemm",
        m=g.rows, n=g.columns, k=g.width, layout_b="ND", transpose_b=False, grouped=Slot.of(grouped) if grouped is not None else Slot(),
    )
    symbol = "aclnnGroupedMatmulV4" if grouped else "aclnnMatmul"
    family = "grouped_gemm" if grouped else "logits"
    return _Operator(symbol, family, spec, ((g.rows, g.width), weight), (g.rows, g.columns))


def _layout(name: str, shape: Shape) -> PhysicalTensorLayout:
    size = 2 * prod(shape)
    return PhysicalTensorLayout(name, shape, shape, "ND", DTypeCode.BF16, size, size)


def _physical(op: _Operator, index: int) -> PhysicalKernelOp:
    key = f"{op.family}:{index}"
    return PhysicalKernelOp(
        occurrence_key=(0, 0, 0, key),
        source_logical_ids=(key,),
        family=op.family,
        abi_binding=ResolvedAbiCapability(
            implementation_id=f"native_{op.symbol}",
            aclnn_symbol=op.symbol,
            abi_available=True,
            fallback_reason=Slot(),
            launch_path="aclnn",
            binding_origin="caller",
            comm_quant_mode=Slot(),
            abi_id=op.symbol,
            abi_verification_basis="caller_unverified",
        ),
        inputs=tuple(_layout(f"{key}:input:{i}", shape) for i, shape in enumerate(op.inputs)),
        outputs=(_layout(f"{key}:output", op.output),),
        spec=op.spec,
        workspace_bytes=0,
        hccl_group=Slot.empty(),
        stream_id=0,
        capture_mode="aclgraph_full",
        data_deps=(),
        control_deps=(),
    )


def _evaluated(op: _Operator, physical: PhysicalKernelOp, duration: int, start: int) -> EvaluatedKernelReceipt:
    read = sum(layout.physical_bytes for layout in physical.inputs)
    write = sum(layout.physical_bytes for layout in physical.outputs)
    return EvaluatedKernelReceipt(
        occurrence_key=physical.occurrence_key,
        aclnn_symbol=op.symbol,
        family=op.family,
        stream_id=0,
        core_type=op.core,
        start_us=start,
        duration_us=duration,
        l_star_us=duration / 2,
        gap_vs_l_star_us=duration / 2,
        compute_ops=2 * op.spec.m * op.spec.n * op.spec.k if isinstance(op.spec, MatrixKernelSpec) else 0,
        hbm_read_bytes=read,
        hbm_write_bytes=write,
        hbm_total_bytes=read + write,
        link_bytes=0,
        mfu=0,
        mbu=0,
        link_util=0,
        bound_type=op.bound,
        exposed_us=duration,
        start_ns=start * 1000,
        end_ns=(start + duration) * 1000,
        duration_ns=duration * 1000,
        exposed_ns=duration * 1000,
        implementation_id=physical.abi_binding.implementation_id,
    )


def _shape_text(shapes: Shapes) -> str:
    return ";".join(",".join(map(str, shape)) for shape in shapes)


def _observation(op: _Operator, duration: int, start: int = 0, *, name: str | None = None) -> ObservedKernel:
    label = name or op.symbol
    family, collective = classify_observed_kernel_signature(label, label)
    return ObservedKernel(
        name=label, kernel_type=label, core_type=op.core, start_ns=start * 1000, duration_us=duration,
        input_shapes=op.inputs, family=family, collective_kind=collective,
        input_formats=("ND",) * len(op.inputs), input_dtypes=("bf16",) * len(op.inputs),
        output_shapes=_shape_text((op.output,)), output_formats=("ND",), output_dtypes=("bf16",),
        device_id=0, stream_id=0,
    )


def _step(
    hw: ResolvedHardwareEnv, operators: tuple[_Operator, ...], durations: tuple[int, ...],
) -> tuple[EvaluatedOriginReceipt, PhysicalKernelPlan]:
    physical = tuple(_physical(op, i) for i, op in enumerate(operators))
    regions = tuple(
        SemanticRegion(
            op.occurrence_key[-1], _REGION_KINDS[op.family], "target", 0,
            -1 if op.family == "logits" else 0, (op.occurrence_key[-1],),
        )
        for op in physical
    )
    plan = PhysicalKernelPlan("pbt-graph", hw, "vllm-ascend", "pbt-rewrite", ((0, physical),), regions, ())
    starts = accumulate(durations, initial=0)
    kernels = tuple(
        _evaluated(op, node, duration, start)
        for op, node, duration, start in zip(operators, physical, durations, tuple(starts)[:-1], strict=True)
    )
    span = sum(durations)
    summary = StepSummaryMetrics(
        step_span_us=span, l_star_step_us=span / 2, overlap_efficiency=0, mfu=0, mbu=0, link_util=0,
        effective_tokens_per_step=1, tpot_ms=Metric.unobserved(), ttft_ms=Metric.unobserved(),
        goodput_prefill_tps_per_die=0, goodput_decode_tps_per_die=0, active_span_us=span,
        exposed_cube_us=sum(row.exposed_us for row in kernels if row.bound_type == "aic"),
        exposed_vector_us=sum(row.exposed_us for row in kernels if row.bound_type == "aiv"),
        exposed_hbm_us=sum(row.exposed_us for row in kernels if row.bound_type == "hbm"),
        step_span_ns=span * 1000,
    )
    budget = int(hw.installed_hbm_bytes * hw.usable_hbm_ratio)
    memory = MemoryCapacityReceipt(hw.installed_hbm_bytes, budget, 0, 0, 0, 0, 0, budget, True)
    receipt = EvaluatedOriginReceipt(
        plan.physical_plan_sha256, hw, "model", kernels, memory, summary, Metric.unobserved(), Slot.of(StepCaptureSummary("aclgraph_full")),
    )
    return receipt, plan


def _capture(
    rows: tuple[ObservedKernel, ...], *, digest: str = "1" * 64,
    buckets: tuple[tuple[str, float], ...] = (),
) -> ProfilerCapture:
    # Every generated observation runs on one stream with disjoint intervals.
    wall = (rows[-1].interval_ns[1] - rows[0].start_ns) / 1000
    busy = fsum(row.duration_us for row in rows)
    return ProfilerCapture(
        f"capture://pbt/model/{digest}", digest, "model", 0, "aclgraph_full",
        rows, CaptureAccounting(wall, busy, busy, 0, wall - busy),
        exposed_buckets_us=buckets,
    )


@dataclass(frozen=True, slots=True)
class _ShapeCase:
    predicted: _Geometry
    observed: _Geometry
    pred_us: int
    obs_us: int


_SHAPE_MINIMA: dict[ShapeOperator, _ShapeCase] = {
    "logits": _ShapeCase(_Geometry(1, 1024, 151936), _Geometry(1, 1024, 128), 1216, 25),
    "grouped": _ShapeCase(_Geometry(4, 1024, 2048), _Geometry(4, 1024, 1024), 27, 17),
    "attention": _ShapeCase(_Geometry(1, 64, 128), _Geometry(2, 64, 128), 35, 18),
}


def _geometry(rng: Random, kind: ShapeOperator) -> _Geometry:
    if kind == "attention":
        return _Geometry(rng.choice((1, 2, 4, 8)), rng.choice((64, 128)),
                         rng.choice((128, 256, 512, 1024)), rng.randint(1, 8))
    if kind == "grouped":
        return _Geometry(rng.randint(4, 64), rng.choice((1024, 2048, 4096)), rng.choice((512, 1024, 2048)))
    return _Geometry(rng.randint(1, 32), rng.choice((1024, 2048, 4096)), rng.choice((32000, 128256, 151936)))


def _incompatible_shapes(rng: Random, kind: ShapeOperator) -> _ShapeCase:
    g = _geometry(rng, kind)
    if kind == "attention":
        mismatches = (replace(g, rows=g.rows + 1), replace(g, batch=g.batch + 1),
                      replace(g, columns=g.columns + 64))
    elif kind == "grouped":
        mismatches = (replace(g, width=g.width + 256), replace(g, columns=g.columns + 256))
    else:
        mismatches = (replace(g, columns=rng.choice((128, 256, 512))), replace(g, rows=g.rows + 1),
                      replace(g, width=g.width + 256))
    anchor = _SHAPE_MINIMA[kind]
    return _ShapeCase(g, rng.choice(mismatches), anchor.pred_us + rng.randint(0, 100),
                      anchor.obs_us + rng.randint(0, 12))


@pytest.mark.tier0
@pytest.mark.parametrize("spelling", ("exact", "normalized"))
@pytest.mark.parametrize("kind", _SHAPE_OPERATORS)
def test_incompatible_shapes_reject_symbol_match(
    hardware: ResolvedHardwareEnv, kind: ShapeOperator, spelling: Spelling,
) -> None:
    def shrink(case: _ShapeCase) -> Iterator[_ShapeCase]:
        minimum = _SHAPE_MINIMA[kind]
        if case != minimum:
            yield minimum

    def check(case: _ShapeCase) -> None:
        op = _operator(kind, case.predicted)
        physical = _physical(op, 0)
        pred = _evaluated(op, physical, case.pred_us, 0)
        label = op.symbol if spelling == "exact" else op.symbol.removeprefix("aclnn")
        obs = _observation(_operator(kind, case.observed), case.obs_us, name=label)
        key = physical.occurrence_key
        expected = project_expected_kernel(pred, physical)
        pairs = align_kernels((expected,), (obs,), {key: None})
        if pairs:
            diff = compare_op(expected, obs, "projection", _project_hardware(hardware))
            raise AssertionError(
                f"{spelling} {pred.aclnn_symbol!r} vs {obs.name!r} paired "
                f"{op.inputs} with {obs.input_shapes}, creating {diff.signed_bias_pct:+.2f}% signed bias"
            )

    for_all(
        lambda rng: _incompatible_shapes(rng, kind), check, shrink=shrink, examples=24,
        name=f"incompatible_shapes_reject_symbol_match[{kind}-{spelling}]",
    )


@pytest.mark.tier0
@pytest.mark.parametrize("spelling", ("exact", "normalized"))
def test_compatible_shapes_match_with_zero_residual(hardware: ResolvedHardwareEnv, spelling: Spelling) -> None:
    def check(sample: tuple[ShapeOperator, _Geometry, int]) -> None:
        kind, geometry, duration = sample
        op = _operator(kind, geometry)
        node = _physical(op, 0)
        pred = _evaluated(op, node, duration, 0)
        name = op.symbol if spelling == "exact" else op.symbol.removeprefix("aclnn")
        obs = _observation(op, duration, name=name)
        key = pred.occurrence_key
        expected = project_expected_kernel(pred, node)
        assert align_kernels((expected,), (obs,), {key: None}) == {0: 0}
        pair = compare_op(expected, obs, "projection", _project_hardware(hardware))
        assert pair.match_status == "matched"
        assert pair.abi_diff == () and not pair.fuzzy_match
        assert pair.obs_duration_us == duration
        assert pair.ape_pct == pair.signed_bias_pct == 0.0
        assert pair.ratio_obs_over_pred == 1.0

    def generate(rng: Random) -> tuple[ShapeOperator, _Geometry, int]:
        kind = rng.choice(_SHAPE_OPERATORS)
        return kind, _geometry(rng, kind), rng.randint(12, 500)

    # The default tuple shrinker would drop required, typed fields.
    def shrink(sample: tuple[ShapeOperator, _Geometry, int]) -> Iterator[tuple[ShapeOperator, _Geometry, int]]:
        kind, geometry, duration = sample
        if duration > 12:
            yield kind, geometry, 12
        if geometry != _SHAPE_MINIMA[kind].predicted:
            yield kind, _SHAPE_MINIMA[kind].predicted, duration

    for_all(generate, check, shrink=shrink, examples=24, name=f"compatible_shapes_match_with_zero_residual[{spelling}]")


@dataclass(frozen=True, slots=True)
class _Window:
    rows: tuple[ObservedKernel, ...]
    phase: Phase | None = None
    query_tokens: int | None = None


_CSV_COLUMNS = (
    "Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Input Shapes",
    "Input Data Types", "Input Formats", "Output Shapes", "Output Data Types", "Output Formats",
    "Device_id", "Stream ID", "Task ID",
)


def _write_csv(path: Path, windows: tuple[_Window, ...], *, reverse_windows: bool = False) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        phased = windows[0].phase is not None
        writer.writerow((*_CSV_COLUMNS, "Step ID", "Step Phase", "Query Tokens") if phased else _CSV_COLUMNS)
        order = reversed(tuple(enumerate(windows))) if reverse_windows else enumerate(windows)
        for step, window in order:
            for i, row in enumerate(window.rows):
                fields = (
                    row.name, row.kernel_type, row.core_type, row.start_ns // 1000, row.duration_us,
                    _shape_text(row.input_shapes or ()), ";".join(row.input_dtypes), ";".join(row.input_formats),
                    row.output_shapes, ";".join(row.output_dtypes), ";".join(row.output_formats),
                    row.device_id, row.stream_id, 100 * step + i,
                )
                writer.writerow((*fields, step, window.phase, window.query_tokens) if phased else fields)


def _sequential_rows(
    ops: tuple[_Operator, ...], durations: tuple[int, ...], *, start_us: int = 0,
) -> tuple[ObservedKernel, ...]:
    starts = tuple(accumulate(durations, initial=start_us))[:-1]
    return tuple(_observation(op, dur, start) for op, dur, start in zip(ops, durations, starts, strict=True))


@dataclass(frozen=True, slots=True)
class _MixedCapture:
    decode_steps: int
    batch: int
    hidden: int
    context: int
    decode_us: int
    prefill_multiplier: int
    reverse_csv_windows: bool


_MIN_MIXED = _MixedCapture(2, 1, 1024, 128, 27, 5, False)


def _mixed_capture(rng: Random) -> _MixedCapture:
    return _MixedCapture(
        rng.randint(2, 8), rng.randint(1, 8), rng.choice((1024, 2048, 4096)),
        rng.choice((128, 256, 512)), rng.randint(24, 45), rng.randint(5, 20), rng.choice((False, True)),
    )


def _shrink_mixed(sample: _MixedCapture) -> Iterator[_MixedCapture]:
    if sample != _MIN_MIXED:
        yield _MIN_MIXED


def _phase_operators(case: _MixedCapture, phase: Phase) -> tuple[_Operator, ...]:
    q = case.prefill_multiplier if phase == "prefill" else 1
    rows = case.batch * q
    geometry = {
        "grouped": _Geometry(rows * 4, case.hidden, 1024),
        "logits": _Geometry(rows, case.hidden, 2048),
        "attention": _Geometry(q, 64, case.context, case.batch),
    }
    grouped, dense, attention = (_operator(kind, geometry[kind], phase=phase) for kind in _PROFILE_OPERATORS)
    return grouped, replace(dense, family="matrix"), attention


def _mixed_windows(case: _MixedCapture) -> tuple[_Window, ...]:
    prefill = _phase_operators(case, "prefill")
    decode = _phase_operators(case, "decode")
    base = tuple(case.decode_us + i * 3 for i in range(len(decode)))
    # Keep the prefill kernels within 5x–20x of every corresponding decode occurrence.
    long = tuple(min(20 * us, case.prefill_multiplier * (us + case.decode_steps - 1)) for us in base)
    return (
        _Window(_sequential_rows(prefill, long, start_us=1000), "prefill", case.batch * case.prefill_multiplier),
        *(
            _Window(_sequential_rows(decode, tuple(us + i for us in base), start_us=1000 + (i + 1) * 4000),
                    "decode", case.batch)
            for i in range(case.decode_steps)
        ),
    )


@pytest.mark.tier1
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_mixed_csv_reconciles_only_the_requested_phase(
    kernel_csv: Path, hardware: ResolvedHardwareEnv, phase: Phase,
) -> None:
    def check(sample: _MixedCapture) -> None:
        windows = _mixed_windows(sample)
        _write_csv(kernel_csv, windows, reverse_windows=sample.reverse_csv_windows)
        allowed = {
            tuple(row.duration_us for row in window.rows)
            for window in windows if window.phase == phase
        }
        pred_durations = tuple(int(us) for us in min(allowed))
        receipt, plan = _step(hardware, _phase_operators(sample, phase), pred_durations)
        rows = read_kernel_details(kernel_csv)
        digest = sha256(kernel_csv.read_bytes()).hexdigest()
        report = reconcile_four_layer(receipt, plan, _capture(rows, digest=digest), scope="model", fit_capture_uris=())
        matched = tuple(row for row in report.layer1_ops if row.match_status == "matched")
        times = tuple(row.obs_duration_us for row in matched)
        assert times in allowed, (
            f"{phase} match timings {times} must all come from one {phase} window in {sorted(allowed)}"
        )
        residuals = tuple((row.match_status, row.obs_kernel_name, row.obs_duration_us)
                          for row in report.layer1_ops if row.match_status != "matched")
        assert not residuals, f"reconciliation for {phase} billed rows outside the selected step: {residuals}"
        assert all(not row.abi_diff and not row.fuzzy_match for row in matched)
        observed_wall = report.layer4_host_bubble.obs_wall_span_us
        assert observed_wall == sum(value for value in times if value is not None)
        assert report.overall_step_signed_bias_pct == pytest.approx(
            100 * (sum(pred_durations) - observed_wall) / observed_wall
        )

    for_all(_mixed_capture, check, shrink=_shrink_mixed, examples=16,
            name=f"mixed_csv_reconciles_only_the_requested_phase[{phase}]")


@dataclass(frozen=True, slots=True)
class _BucketCase:
    predicted: BucketVector
    observed: BucketVector


def _bucket_case(rng: Random, *, cancels: bool) -> _BucketCase:
    a, b, c = (rng.randint(30, 180) for _ in range(3))
    if cancels:
        # Move time between two resource buckets while keeping step latency fixed.
        delta = rng.randint((min(a, b) + 2) // 3, min(a, b) - 1)
        if rng.choice((False, True)):
            delta = -delta
        predicted = (a + delta, b - delta, c)
    else:
        predicted = (rng.randint(12, 240), rng.randint(12, 240), rng.randint(12, 240))
    return _BucketCase(predicted, (a, b, c))


@pytest.mark.tier0
@pytest.mark.parametrize("cancels", (False, True), ids=("arbitrary-errors", "opposite-errors"))
def test_bucket_l1_bounds_signed_step_error(hardware: ResolvedHardwareEnv, cancels: bool) -> None:
    def shrink(sample: _BucketCase) -> Iterator[_BucketCase]:
        smaller = _BucketCase((30, 10, 20) if cancels else (30, 20, 40), (20, 20, 20))
        if sample != smaller:
            yield smaller

    def check(sample: _BucketCase) -> None:
        dense = replace(_operator("logits", _Geometry(16, 1024, 1024)), family="matrix")
        vector = _Operator("aclnnRmsNorm", "norm", VectorNormKernelSpec(rows=16, width=1024),
                           ((16, 1024), (1024,)), (16, 1024), "AIV", "aiv")
        memory = replace(_operator("grouped", _Geometry(16, 1024, 512)), bound="hbm")
        ops = (dense, vector, memory)
        receipt, plan = _step(hardware, ops, sample.predicted)
        obs_buckets = dict(zip(_BUCKET_NAMES, (*sample.observed, 0, 0, 0), strict=True))
        capture = _capture(_sequential_rows(ops, sample.observed), buckets=tuple(obs_buckets.items()))
        report = reconcile_four_layer(receipt, plan, capture, scope="model", fit_capture_uris=())

        assert all(row.match_status == "matched" and not row.abi_diff for row in report.layer1_ops)
        assert report.waterfall is not None and report.waterfall.passed
        gates = dict(report.exposed_bucket_gates)
        assert gates.keys() == obs_buckets.keys()
        for bucket in ("comm", "aicpu", "host"):
            assert gates[bucket].measured_mape_pct.value == 0.0
            assert not gates[bucket].status.present
            assert gates[bucket].passed
        observed_wall = sum(sample.observed)
        expected_deltas = tuple(p - o for p, o in zip(sample.predicted, sample.observed, strict=True))
        for bucket, delta in zip(_BUCKET_NAMES[:3], expected_deltas, strict=True):
            assert gates[bucket].measured_mape_pct.value == pytest.approx(100 * abs(delta) / obs_buckets[bucket])
        # Each gate uses its own bucket's denominator. Weight the report's APEs
        # by observed latency before comparing them with the signed step error.
        bucket_l1_pct = fsum(
            gates[bucket].measured_mape_pct.value * us for bucket, us in obs_buckets.items() if us > 0
        ) / observed_wall
        signed_step_pct = report.overall_step_signed_bias_pct
        assert signed_step_pct is not None
        assert signed_step_pct == pytest.approx(100 * sum(expected_deltas) / observed_wall)
        assert bucket_l1_pct == pytest.approx(100 * sum(map(abs, expected_deltas)) / observed_wall)
        assert bucket_l1_pct + 1e-10 >= abs(signed_step_pct)
        if cancels:
            assert signed_step_pct == 0.0 < bucket_l1_pct
            assert not gates["cube"].passed or not gates["vector"].passed
            assert report.accuracy_gate is not None and not report.accuracy_gate.passed

    case_id = "opposite-errors" if cancels else "arbitrary-errors"
    for_all(lambda rng: _bucket_case(rng, cancels=cancels), check, shrink=shrink, examples=28,
            name=f"bucket_l1_bounds_signed_step_error[{case_id}]")


@dataclass(frozen=True, slots=True)
class _SuperKernelCase:
    name: str
    rows: int
    width: int
    duration: int


_MIN_SUPERKERNEL = _SuperKernelCase("sk_fused_mlp", 4, 1024, 27)


def _superkernel_case(rng: Random) -> _SuperKernelCase:
    suffix = "".join(rng.choices(string.ascii_lowercase + string.digits, k=rng.randint(4, 16)))
    return _SuperKernelCase(
        rng.choice(("sk_fused_mlp", "sk_attn_qkv", "sk_368_full_model_start_static_kernel_21", f"sk_{suffix}")),
        rng.randint(4, 32), rng.choice((1024, 2048, 4096)), rng.randint(20, 100),
    )


def _shrink_superkernel(sample: _SuperKernelCase) -> Iterator[_SuperKernelCase]:
    if sample != _MIN_SUPERKERNEL:
        yield _MIN_SUPERKERNEL


@pytest.mark.tier1
@pytest.mark.parametrize("kernel_type", ("SuperKernel", "Matmul"))
def test_superkernel_trace_fails_closed(
    kernel_csv: Path, hardware: ResolvedHardwareEnv, kernel_type: str,
) -> None:
    def check(sample: _SuperKernelCase) -> None:
        op = replace(_operator("logits", _Geometry(sample.rows, sample.width, sample.width)), family="matrix")
        receipt, plan = _step(hardware, (op,), (sample.duration,))
        # Matching input geometry and equal latency make a false zero-error
        # reconciliation possible even if the trace row was only billed as extra.
        sk = replace(_observation(op, sample.duration, name=sample.name), kernel_type=kernel_type)
        _write_csv(kernel_csv, (_Window((sk,)),))
        digest = sha256(kernel_csv.read_bytes()).hexdigest()
        try:
            rows = read_kernel_details(kernel_csv)
            assert rows, f"ingest dropped {sample.name!r} without a CapabilityGap"
            report = reconcile_four_layer(
                receipt, plan, _capture(rows, digest=digest), scope="model", fit_capture_uris=(),
            )
        except CapabilityGap as exc:
            assert exc.kind == "unmodeled_capability"
            assert exc.gap["result_available"] is False
            diagnostic = f"{exc.capability} {exc.code} {exc.message}".casefold()
            assert sample.name in diagnostic or "superkernel" in diagnostic.replace("_", "").replace(" ", "")
            return

        billing = tuple((row.match_status, row.pred_aclnn_symbol, row.obs_kernel_name, row.obs_duration_us)
                        for row in report.layer1_ops)
        raise AssertionError(
            f"{sample.name!r} (Type={kernel_type!r}) must raise CapabilityGap, "
            f"got billable rows {billing} and step APE {report.overall_step_ape_pct!r}"
        )

    for_all(_superkernel_case, check, shrink=_shrink_superkernel, examples=16,
            name=f"superkernel_trace_fails_closed[{kernel_type}]")


@pytest.fixture(scope="session", autouse=True)
def reconciliation_runtime():
    from mindie_agent.integrations.reconciliation_bridge import install_reconciliation_runtime
    from mindie_agent.sim.reconciliation.ruler import use_reconciliation_runtime

    with use_reconciliation_runtime(None):
        install_reconciliation_runtime()
        yield
