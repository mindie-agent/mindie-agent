# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Permanent decode graph ordering, periodic EP latency, and C11 parity laws.

Use the same typed SDK step as the predict-step command. Mode comparisons
hold the catalog model, topology, batch, and context fixed. Large EP steps
use the public deadline so a rejected periodic replay cannot monopolize a
farm worker. The parity test observes the actual engine advance, since the
canonical step projection does not populate its inherited backend fields.
"""
from __future__ import annotations

import signal
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from math import fsum, isfinite
from pathlib import Path
from random import Random
from struct import pack
from time import monotonic
from typing import Literal

import pytest
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub import evaluator
from mindie_agent.sim.hub import spine as spine_mod
from mindie_agent.sim.hub.evaluator import _directed_cuts
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    ResolvedStepEnvironment,
    project_origin_step,
)
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives import band_plan, directed_obligations
from mindie_agent.sim.prediction.collectives.directed_obligations import (
    project_directed_transport_obligations_logical,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.engine import Engine
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.runtime.accel_build import build_accel
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import SimulationDeadlineExceeded
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from tests.property._pbt import for_all, get_examples, get_seed

_Mode = Literal["none", "piecewise", "full_decode_only"]
_Backend = Literal["c", "python"]
_EAGER: _Mode = "none"
_PIECEWISE: _Mode = "piecewise"
_FULL: _Mode = "full_decode_only"
_MODES = (_EAGER, _PIECEWISE, _FULL)
_SKUS = ("Ascend910B4", "Ascend910_9362", "Ascend950DT_9582")
_MODELS = ("llama-3.1-8b", "qwen3-30b-a3b", "deepseek-v2-lite", "qwen3.5-27b")
_FAMILIES = ("dense", "moe", "mla", "gdn")
_BATCHES = (1, 2, 4)
_CONTEXTS = (128, 192, 256, 384)
_STEP_LIMIT_S = 5.0


@dataclass(frozen=True, slots=True)
class Decode:
    model: str
    sku: str
    layers: int
    batch: int
    context: int
    tp: int = 1
    dp: int = 1
    ep: int = 1
    ranks_per_node: int = 8

    def spec(self, mode: _Mode) -> SimulationSpec:
        # BF16 is supported across A2/A3/A5. A fixed one-token decode avoids
        # draft/verify work and comparing different logical batch geometries.
        graph_capture: Literal["eager", "piecewise", "full_decode_only"] = "eager" if mode == "none" else mode
        return SimulationSpec(
            model=self.model,
            hardware=HardwareTarget(
                sku=self.sku,
                num_devices=self.tp * self.dp,
                ranks_per_node=self.ranks_per_node,
            ),
            parallel=ParallelSpec(tp=self.tp, dp=self.dp, ep=self.ep, pp=1),
            env=RuntimeEnv(cann_version="9.3"),
            opt=OptimizationSpec(quant="bf16", graph_capture=graph_capture),
            speculation=SpeculationSpec(proposal_tokens=0),
            workload=WorkloadSpec(
                prompt_tokens=self.context,
                output_tokens=2,
                concurrency=self.batch,
            ),
            expert=ExpertOverrides(layers=self.layers),
            admission_tier="structural_probe",
        )


def _compile_decode(
    sample: Decode, mode: _Mode,
) -> tuple[Case, StepRequest, CanonicalOriginSpine, ResolvedStepEnvironment, LogicalModelGraph, PhysicalKernelPlan]:
    scenario = resolve_scenario(sample.spec(mode), enforce_production_admission=False)
    resolved_step = resolve_step(scenario, DecodeRequest(bs=sample.batch, ctx=sample.context))
    compiled = compile_logical_step(resolved_step)
    bridge = compiled.build_result.bridge
    case = bridge.case
    assert case.model.layers == sample.layers
    parallel = case.runtime.parallel
    assert (parallel.tp, parallel.dp, parallel.ep) == (sample.tp, sample.dp, sample.ep)
    assert parallel.world_size == len(case.machine.dies) == sample.tp * sample.dp
    spine = CanonicalOriginSpine(case, primitive_table=Slot.of(bridge.primitive_table))
    return (
        case,
        bridge.request,
        spine,
        compiled.environment,
        compiled.verified_program.graph,
        compiled.physical_plan,
    )


def _evaluate(sample: Decode, mode: _Mode) -> OriginStepEvaluation:
    case, request, spine, environment, logical_graph, plan = _compile_decode(sample, mode)
    receipt = spine.evaluate(plan, request.scope, reuse_periodic_lowering=True)
    step = project_origin_step(
        case,
        request,
        environment,
        plan,
        receipt,
        primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
        logical_nodes=logical_graph.nodes_by_rank,
    )
    assert isinstance(step, OriginStepEvaluation)
    assert isfinite(step.span_ms) and step.span_ms > 0.0, step.span_ms
    assert len(step.operators) > 1, "ordering and parity require a multi-kernel decode"
    return step


def _dispatch_examples(model: str) -> Callable[[Random], Decode]:
    skus: list[str] = []

    def generate(rng: Random) -> Decode:
        if not skus:
            skus.extend(_SKUS)
            rng.shuffle(skus)
        return Decode(
            model, skus.pop(), rng.randint(1, 2), rng.choice(_BATCHES[:2]), rng.choice(_CONTEXTS),
        )

    return generate


def _ordering_examples(sku: str) -> Callable[[Random], Decode]:
    models: list[str] = []

    def generate(rng: Random) -> Decode:
        if not models:
            models.extend(_MODELS)
            rng.shuffle(models)
        model = models.pop()
        # Include the A2 TP2 MoE configuration, which has collectives on
        # its decode path. Each other family and SKU gets a single-rank case.
        tp = 2 if (model, sku) == (_MODELS[1], _SKUS[0]) else 1
        return Decode(model, sku, 1, rng.choice(_BATCHES[:2]), rng.choice(_CONTEXTS), tp=tp)

    return generate


def _shrink_geometry(sample: Decode) -> Iterator[Decode]:
    """Keep the checkpoint, SKU, and distributed topology of the witness."""
    if sample.layers > 1:
        yield replace(sample, layers=1)
    if sample.batch > _BATCHES[0]:
        yield replace(sample, batch=_BATCHES[0])
    if sample.context > _CONTEXTS[0]:
        yield replace(sample, context=_CONTEXTS[0])


def _mode_spans(spans: tuple[float, float, float]) -> str:
    eager, piecewise, full = spans
    return f"EAGER={eager:.12g} ms, PIECEWISE={piecewise:.12g} ms, FULL_DECODE_ONLY={full:.12g} ms"


@pytest.mark.parametrize("sku", _SKUS, ids=("a2", "a3", "a5"))
@pytest.mark.tier0
def test_graph_mode_ordering(sku: str) -> None:
    def check(sample: Decode) -> None:
        eager = _evaluate(sample, _EAGER)
        piecewise = _evaluate(sample, _PIECEWISE)
        full = _evaluate(sample, _FULL)
        spans = eager.span_ms, piecewise.span_ms, full.span_ms
        assert spans[0] >= spans[1] >= spans[2], _mode_spans(spans)

    # Each farm worker covers one SKU. Together these checks execute the
    # twelve family/SKU combinations and can report failures independently.
    for_all(
        _ordering_examples(sku),
        check,
        examples=get_examples(len(_MODELS)),
        seed=get_seed(),
        name="test_graph_mode_ordering",
        shrink=_shrink_geometry,
    )


@dataclass(frozen=True, slots=True)
class HostDelta:
    step_ms: float
    dispatch_us: float

    def assert_positive(self, layers: int) -> None:
        assert self.step_ms > 0.0, (
            f"{layers}L: EAGER must strictly exceed FULL_DECODE_ONLY; "
            f"latency delta={self.step_ms:.12g} ms, host dispatch delta={self.dispatch_us:.12g} us"
        )
        assert self.dispatch_us > 0.0, (
            f"{layers}L: EAGER must do strictly more host dispatch work; "
            f"latency delta={self.step_ms:.12g} ms, host dispatch delta={self.dispatch_us:.12g} us"
        )


def _eager_delta(sample: Decode) -> HostDelta:
    eager = _evaluate(sample, _EAGER)
    full = _evaluate(sample, _FULL)
    return HostDelta(
        eager.span_ms - full.span_ms,
        eager.evaluated_origin.summary.host_dispatch_work_us
        - full.evaluated_origin.summary.host_dispatch_work_us,
    )


@pytest.mark.parametrize("model", _MODELS, ids=_FAMILIES)
@pytest.mark.tier0
@pytest.mark.case_timeout(30)
def test_eager_host_dispatch_scales_with_layers(model: str) -> None:
    def check(sample: Decode) -> None:
        base = _eager_delta(sample)
        base.assert_positive(sample.layers)

        double = replace(sample, layers=2 * sample.layers)
        deeper = _eager_delta(double)
        assert deeper.step_ms > base.step_ms, (
            f"EAGER minus FULL_DECODE_ONLY latency must increase with depth; "
            f"{sample.layers}L={base.step_ms:.12g} ms, {double.layers}L={deeper.step_ms:.12g} ms"
        )
        assert deeper.dispatch_us > base.dispatch_us, (
            f"eager host dispatch delta must increase with kernel count; "
            f"{sample.layers}L={base.dispatch_us:.12g} us, {double.layers}L={deeper.dispatch_us:.12g} us"
        )

    for_all(
        _dispatch_examples(model),
        check,
        examples=get_examples(6),
        seed=get_seed(),
        name="test_eager_host_dispatch_scales_with_layers",
        shrink=_shrink_geometry,
    )


# Both checkpoints have expert counts divisible by both EP degrees.
# Compose trims or repeats their real layer plans for the depth pairs.
_EP_MODELS = ("qwen3-30b-a3b", "qwen3-235b-a22b")


@dataclass(frozen=True, slots=True)
class ExpertParallelStep:
    base: Decode
    deeper_layers: int
    wider_batch: int


def _ep_minimum(ep: int) -> ExpertParallelStep:
    return ExpertParallelStep(
        Decode(_EP_MODELS[0], _SKUS[1], 48, 1, 128, dp=ep, ep=ep),
        deeper_layers=49,
        wider_batch=2,
    )


def _ep_examples(ep: int) -> Callable[[Random], ExpertParallelStep]:
    first = True

    def generate(rng: Random) -> ExpertParallelStep:
        nonlocal first
        if first:
            # Start with the smallest layer/rank work shape. If it already
            # hits the deadline the engine need not rerun an expensive shrink.
            first = False
            return _ep_minimum(ep)
        layers = rng.randint(48, 60)
        batch = rng.choice(_BATCHES)
        tp = rng.choice((1, 2))
        return ExpertParallelStep(
            Decode(rng.choice(_EP_MODELS), rng.choice(_SKUS[1:]), layers, batch, rng.choice(_CONTEXTS),
                   tp=tp, dp=ep // tp, ep=ep),
            deeper_layers=rng.randint(layers + 1, 61),
            wider_batch=batch * 2,
        )

    return generate


def _shrink_ep(sample: ExpertParallelStep) -> Iterator[ExpertParallelStep]:
    smallest = _ep_minimum(sample.base.ep)
    if sample != smallest:
        yield smallest


@contextmanager
def _step_deadline(deadline: float) -> Iterator[None]:
    """Bound the lowering and receipt phases that precede or follow engine polling."""
    if sys.platform == "win32":
        yield
        return

    def timeout(_signum: int, _frame: object) -> None:
        raise SimulationDeadlineExceeded("decode_step_wall_clock_budget")

    started = monotonic()
    previous_remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    budget = deadline - started
    if budget <= 0.0:
        raise SimulationDeadlineExceeded("decode_step_wall_clock_budget")
    if previous_remaining and previous_remaining <= budget:
        yield
        return

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_remaining:
            signal.setitimer(
                signal.ITIMER_REAL, max(1e-6, previous_remaining - (monotonic() - started)), interval,
            )


def _timed_ep_step(sample: Decode) -> float:
    scenario = resolve_scenario(sample.spec(_FULL), enforce_production_admission=False)
    started = monotonic()
    deadline = started + _STEP_LIMIT_S
    try:
        with _step_deadline(deadline):
            resolved_step = resolve_step(scenario, DecodeRequest(bs=sample.batch, ctx=sample.context))
            compiled = compile_logical_step(resolved_step)
            bridge = compiled.build_result.bridge
            spine = CanonicalOriginSpine(bridge.case, primitive_table=Slot.of(bridge.primitive_table))
            receipt = spine.evaluate(compiled.physical_plan, bridge.request.scope, reuse_periodic_lowering=True)
    except SimulationDeadlineExceeded as exc:
        elapsed = monotonic() - started
        raise AssertionError(
            f"EP{sample.ep} {sample.layers}L B{sample.batch}: "
            f"decode exceeded {_STEP_LIMIT_S:.1f}s (wall={elapsed:.3f}s)"
        ) from exc
    elapsed = monotonic() - started
    assert elapsed < _STEP_LIMIT_S, (
        f"EP{sample.ep} {sample.layers}L B{sample.batch}: {elapsed:.3f}s >= {_STEP_LIMIT_S:.1f}s"
    )
    print(f"EP{sample.ep} {sample.model} {sample.layers}L B{sample.batch}: {elapsed:.9f}s")
    # Make a fast one-rank shortcut or a partial-cohort result fail even
    # when it happens to satisfy the time bound.
    summary = receipt.summary
    assert summary.used_dies == sample.ep, summary
    span_ms = summary.step_span_us / 1000.0
    assert isfinite(span_ms) and span_ms > 0.0, span_ms
    assert len(receipt.kernels) > 1
    return span_ms


@pytest.mark.parametrize("ep", (8, 16), ids=("ep8", "ep16"))
@pytest.mark.tier1
@pytest.mark.case_timeout(45)
def test_periodic_fastpath_latency_and_scaling(ep: int) -> None:
    def check(sample: ExpertParallelStep) -> None:
        base = _timed_ep_step(sample.base)
        deeper = _timed_ep_step(replace(sample.base, layers=sample.deeper_layers))
        wider = _timed_ep_step(replace(sample.base, batch=sample.wider_batch))
        assert deeper >= base, (
            f"EP{ep}: increasing layers lowered decode latency "
            f"({sample.base.layers}L={base:.12g} ms, {sample.deeper_layers}L={deeper:.12g} ms)"
        )
        assert wider >= base, (
            f"EP{ep}: increasing batch lowered decode latency "
            f"(B{sample.base.batch}={base:.12g} ms, B{sample.wider_batch}={wider:.12g} ms)"
        )

    for_all(
        _ep_examples(ep),
        check,
        examples=get_examples(2),
        seed=get_seed(),
        name="test_periodic_fastpath_latency_and_scaling",
        shrink=_shrink_ep,
    )


@pytest.mark.tier0
def test_ep16_periodic_transport_preserves_directed_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = replace(_ep_minimum(16).base, layers=2)
    case, request, spine, environment, logical_graph, plan = _compile_decode(sample, _FULL)
    assert plan.physical_plan_sha256 == plan.realized_execution_sha256
    assert len(plan.physical_plan_sha256) == 64
    reuse = evaluator._replica_replay_sources

    def verify_reuse(*args):
        sources = reuse(*args)
        assert len(sources) == case.runtime.parallel.dp
        assert len(set(sources.values())) == 1
        return sources

    with monkeypatch.context() as reference:
        reference.setattr(evaluator, "_replica_replay_sources", verify_reuse)
        receipt = spine.evaluate(plan, request.scope, reuse_periodic_lowering=True)
        reference.setattr(evaluator, "_replica_replay_sources", lambda *_: {})
        full_replay = spine.evaluate(plan, request.scope, reuse_periodic_lowering=False)
    assert canonical_sha256(receipt) == canonical_sha256(full_replay)
    projections = []
    lowerings = []
    lower_transport = band_plan.build_band_collective_plan_from_reshard

    @wraps(lower_transport)
    def observe_lowering(topology, action, **kwargs):
        lowerings.append(action.op_id)
        return lower_transport(topology, action, **kwargs)

    @wraps(project_directed_transport_obligations_logical)
    def observe(nodes, *, topology, replica=0, source_rank=None, stack="default",
                scope_to_replica=False, bound_plan=None, ep_projections=None):
        projections.extend((replica, node.op_id) for node in nodes)
        return project_directed_transport_obligations_logical(
            nodes, topology=topology, replica=replica, source_rank=source_rank,
            stack=stack, scope_to_replica=scope_to_replica,
            bound_plan=bound_plan, ep_projections=ep_projections,
        )

    directed_obligations._cached_ep_band_groups.cache_clear()
    with monkeypatch.context() as probe:
        probe.setattr(spine_mod, "engine_project_directed_transport_obligations", observe)
        probe.setattr(band_plan, "build_band_collective_plan_from_reshard", observe_lowering)
        step = project_origin_step(
            case,
            request,
            environment,
            plan,
            receipt,
            primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
            logical_nodes=logical_graph.nodes_by_rank,
        )
    nodes_by_rep = dict(logical_graph.nodes_by_rank)
    assert 0 in nodes_by_rep
    assert len(projections) == 4 * len(nodes_by_rep)
    assert len(lowerings) == 2
    rows = {(row.occurrence.replica, row.occurrence.op_id): row for row in step.operators}
    topology = Topology(case.machine, case.runtime.parallel)
    cuts = _directed_cuts(Slot.of(topology), logical_graph.nodes_by_rank, rows)
    for replica in sorted(nodes_by_rep):
        nodes = tuple(
            node for node in nodes_by_rep[replica]
            if node.sharding.wire_bytes.present and node.sharding.wire_bytes.value > 0
        )
        assert len(nodes) == 4
        reference = project_directed_transport_obligations_logical(nodes, topology=topology, replica=replica)
        for node in nodes:
            key = replica, node.op_id
            row = rows[key]
            raw = reference[node.op_id]
            assert len(raw["receipt"]["participants"]) == 16
            assert len(raw["receipt"]["source_resource_demands"]) > 2
            assert row.transport_obligations.present
            assert row.transport_obligations.value == freeze_json(raw["receipt"])
            assert row.reshard_action.present
            assert row.reshard_action.value.op_id == node.op_id
            expected = occurrence_transport_bound_ms(raw)
            assert expected is not None
            _same_float(node.op_id, cuts[key], expected[0] * 1000)


@pytest.fixture
def native_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # tests/conftest.py isolates all host/user paths. Keep the optional
    # compiler's output in this case's tmp_path rather than a farm cache.
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path / "accel-cache"))
    info = build_accel(check_only=True)
    if not (info.get("library_ready") or info.get("toolchain_ready")):
        pytest.skip(f"C11 library and toolchain unavailable: {info.get('reason')}")
    if not info.get("library_ready"):
        info = build_accel()
    assert info["library_ready"], info.get("detail") or info.get("reason")
    monkeypatch.setenv("MINDIE_SIM_ACCEL_READ_ONLY", "1")


@dataclass(frozen=True, slots=True)
class EngineRun:
    backend: str
    requested: str
    native_steps: int
    python_steps: int
    fallback_reason: str | None
    now_ms: float
    serviced: tuple[tuple[str, float], ...]


@pytest.fixture
def engine_runs(monkeypatch: pytest.MonkeyPatch) -> list[EngineRun]:
    """Observe the real advance without replacing work, results, or backend selection."""
    runs: list[EngineRun] = []
    advance = Engine.advance

    @wraps(advance)
    def observe(engine: Engine, *args: object, **kwargs: object):
        completed = advance(engine, *args, **kwargs)
        status = engine.accel_status()
        runs.append(EngineRun(
            status["accel_backend"], status["requested"], status["native_steps"],
            status["python_steps"], status["fallback_reason"], engine.now,
            tuple(sorted(engine.serviced.items())),
        ))
        return completed

    monkeypatch.setattr(Engine, "advance", observe)
    return runs


@dataclass(frozen=True, slots=True)
class ParityStep:
    decode: Decode
    mode: _Mode


def _parity_examples(ranks: int) -> Callable[[Random], ParityStep]:
    models: list[str] = []
    modes: list[_Mode] = []

    def generate(rng: Random) -> ParityStep:
        if not models:
            models.extend(_MODELS[:3])
            rng.shuffle(models)
        if not modes:
            modes.extend(_MODES)
            rng.shuffle(modes)
        model = models.pop()
        # DeepSeek-V2-Lite begins with MLA and a dense FFN. Its one-layer
        # case supports TP but requires the second layer before EP is legal.
        expert_parallel = ranks > 1 and model == _MODELS[1]
        return ParityStep(
            Decode(
                model, rng.choice(_SKUS), 1, rng.choice(_BATCHES[:2]),
                rng.choice(_CONTEXTS), tp=1 if expert_parallel else ranks,
                dp=ranks if expert_parallel else 1, ep=ranks if expert_parallel else 1,
            ),
            modes.pop(),
        )

    return generate


def _shrink_parity(sample: ParityStep) -> Iterator[ParityStep]:
    for decode in _shrink_geometry(sample.decode):
        yield replace(sample, decode=decode)


_OP_TOTALS = ("compute_ops", "vector_ops", "hbm_read_bytes", "hbm_write_bytes", "link_bytes")


def _totals(receipt: EvaluatedOriginReceipt) -> dict[str, float]:
    return {field: fsum(getattr(row, field) for row in receipt.kernels) for field in _OP_TOTALS}


def _same_float(metric: str, python: float, native: float) -> None:
    assert isfinite(python) and isfinite(native), f"{metric}: non-finite result"
    assert pack("!d", python) == pack("!d", native), (
        f"{metric}: Python={float(python).hex()} C11={float(native).hex()}; expected 0 ULP"
    )


def _assert_exact_parity(python: EvaluatedOriginReceipt, native: EvaluatedOriginReceipt) -> None:
    ref, candidate = python.summary, native.summary
    for field in ("step_span_us", "l_star_step_us", "l_star_critical_path_us", "l_star_resource_cut_us"):
        _same_float(field, getattr(ref, field), getattr(candidate, field))

    ref_totals, native_totals = _totals(python), _totals(native)
    assert any(ref_totals.values()), "the decode must have physical operator work"
    for key, amount in ref_totals.items():
        _same_float(f"op_total[{key!r}]", amount, native_totals[key])

    # Check individual occurrences as well as totals so a shared aggregate
    # cannot conceal compensating errors or a reassigned operator.
    ref_ops, native_ops = python.kernels, native.kernels
    assert tuple(op.occurrence_key for op in ref_ops) == tuple(op.occurrence_key for op in native_ops)
    assert len(ref_ops) > 1, "the decode must execute multiple kernels"
    for ref_op, native_op in zip(ref_ops, native_ops, strict=True):
        key = ref_op.occurrence_key
        for field in ("start_us", "duration_us", "l_star_us"):
            _same_float(f"{key!r}.{field}", getattr(ref_op, field), getattr(native_op, field))


@pytest.mark.parametrize("ranks", (1, 2), ids=("single-rank", "multi-rank"))
@pytest.mark.tier1
@pytest.mark.case_timeout(15)
def test_c11_python_exact_decode_parity(
    ranks: int,
    native_engine: None,
    engine_runs: list[EngineRun],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(
        replay: Callable[[], EvaluatedOriginReceipt], backend: _Backend,
    ) -> tuple[EvaluatedOriginReceipt, tuple[EngineRun, ...]]:
        engine_runs.clear()
        with monkeypatch.context() as env:
            env.setenv("MINDIE_SIM_ACCEL", backend)
            receipt = replay()
        assert engine_runs, "decode evaluation did not advance an engine"
        assert all(run.requested == backend for run in engine_runs), engine_runs
        if backend == "c":
            assert any(run.backend == "c_native" and run.native_steps > 0 for run in engine_runs), engine_runs
        else:
            # Explicit Python selection is labelled "python" by the engine.
            assert all(run.backend == "python" and run.native_steps == 0 for run in engine_runs), engine_runs
            assert any(run.python_steps > 0 for run in engine_runs), engine_runs
        return receipt, tuple(engine_runs)

    def check(sample: ParityStep) -> None:
        _, request, spine, _, _, plan = _compile_decode(sample.decode, sample.mode)

        def replay() -> EvaluatedOriginReceipt:
            return spine.evaluate(plan, request.scope, reuse_periodic_lowering=True)

        python, python_runs = run(replay, "python")
        native, native_runs = run(replay, "c")
        _assert_exact_parity(python, native)
        assert len(python_runs) == len(native_runs)
        for index, (ref, candidate) in enumerate(zip(python_runs, native_runs, strict=True)):
            _same_float(f"engine[{index}].now_ms", ref.now_ms, candidate.now_ms)
            ref_work, native_work = dict(ref.serviced), dict(candidate.serviced)
            assert ref_work.keys() == native_work.keys()
            for resource, amount in ref_work.items():
                _same_float(f"engine[{index}].serviced[{resource!r}]", amount, native_work[resource])

    # Twelve examples across the two rank counts, with both model and graph
    # mode coverage in each independent farm worker.
    for_all(
        _parity_examples(ranks),
        check,
        examples=get_examples(6),
        seed=get_seed(),
        name="test_c11_python_exact_decode_parity",
        shrink=_shrink_parity,
    )
