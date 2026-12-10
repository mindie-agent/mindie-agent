# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay Ascend fusion patterns against the production datapaths and engine."""

from collections import Counter
from dataclasses import dataclass, replace

import pytest
from mindie_agent.sim.ir.bindings import DTypeCode, L2AccessIdentity, PortName
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_SHARDING_CONTRACT, OpShardingContract
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.pipeline import PipelineProgram
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.primitives.loader import load_primitives, resolve_dispatch_envelope
from mindie_agent.sim.public.formula_sdk import evaluate_formula_kernel
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.templates.contracts import (
    EdgeRouteBinding,
    FormulaKernelSpec,
    FormulaTensorSpec,
    PipeStageSpec,
    TensorRangeObligation,
)
from mindie_agent.sim.templates.fuse_region import (
    FusedPipelineRecipe,
    ResidentTransfer,
    _build_formula_engine_inputs,
    _extract_hardware_supply,
    _resolve_die_fabric_rate,
    _resolve_formula_work_bytes,
    compile_fuse_region,
    compile_resident_region,
)

pytestmark = pytest.mark.tier0

_SKUS = ("Ascend910_9382", "Ascend950DT_9582")
_PATTERNS = ("AddRmsNormDynamicQuantV2", "MlaPrologV3", "GroupedMatmulSwigluQuantWeightNzV2", "MC2")
_ROWS = 16
_WIDTH = 128
_TILE = (_ROWS, _WIDTH)
_ACT = _ROWS * _WIDTH * 2
_WEIGHT = _WIDTH * _WIDTH * 2
_GAMMA = _WIDTH * 2
_ROPE_TABLE = _WIDTH * 4
_QUANT_OUT = _ROWS * (_WIDTH + 4)
_GEMM_FLOPS = 2 * _ROWS * _WIDTH * _WIDTH
_PIPES = {"cube", "vector", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe", "hbm", "link"}


@dataclass(frozen=True)
class _Region:
    ops: tuple[OpSpec, ...]
    # One private edge per version, with the physical representation at publication.
    edges: tuple[tuple[str, str, int, str], ...]


def _op(name, family, *, after=(), read=0, write=0, flops=0, vector=0, link=0, execution=EMPTY_OP_EXECUTION_CONTRACT, sharding=EMPTY_OP_SHARDING_CONTRACT):
    shape = (*_TILE, _WIDTH) if flops else _TILE
    dtype = "bf16"
    return OpSpec(
        op_id=name, family=family, phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype=dtype, flops=flops, matrix_flops_typed=(DTypeFlops(DTypeCode.BF16, flops),) if flops else (),
        vector_ops=vector, hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write, link_bytes=link,
        deps=after, execution=execution, sharding=sharding,
    )


def _region(name, sku):
    elements = _ROWS * _WIDTH
    if name == "AddRmsNormDynamicQuantV2":
        return _Region((
            _op("add", "add", read=2 * _ACT, write=_ACT, vector=elements),
            _op("norm", "rmsnorm", after=("add",), read=_ACT + _GAMMA, write=_ACT, vector=5 * elements),
            _op("quant", "quantize", after=("norm",), read=_ACT, write=_QUANT_OUT, vector=3 * elements),
        ), (("add", "norm", _ACT, "bf16"), ("norm", "quant", _ACT, "bf16")))

    if name == "MlaPrologV3":
        return _Region((
            _op("norm", "rmsnorm", read=_ACT + _GAMMA, write=_ACT, vector=5 * elements),
            _op("projection", "matmul", after=("norm",), read=_ACT + _WEIGHT, write=_ACT, flops=_GEMM_FLOPS),
            _op("rope", "rotary", after=("projection",), read=_ACT + _ROPE_TABLE, write=_ACT, vector=3 * elements),
        ), (("norm", "projection", _ACT, "bf16"), ("projection", "rope", _ACT, "bf16")))

    grouped_width = 2 * _WIDTH if "Swiglu" in name else _WIDTH
    grouped_output = _ROWS * grouped_width * 2
    grouped_weights = _WIDTH * grouped_width * 2
    gemm = _op("grouped_gemm", "grouped_matmul", read=_ACT + grouped_weights, write=grouped_output,
               flops=2 * _ROWS * grouped_width * _WIDTH)
    gemm_shape = (_ROWS, grouped_width, _WIDTH)
    gemm = replace(gemm, semantic_shape=gemm_shape, local_shape=gemm_shape,
                   padded_shape=gemm_shape, launch_shape=gemm_shape)
    if "Swiglu" in name:
        return _Region((
            gemm,
            _op("swiglu", "swiglu", after=("grouped_gemm",), read=grouped_output, write=_ACT, vector=4 * elements),
            _op("quant", "quantize", after=("swiglu",), read=_ACT, write=_QUANT_OUT, vector=3 * elements),
        ), (("grouped_gemm", "swiglu", grouped_output, "bf16"), ("swiglu", "quant", _ACT, "bf16")))

    revision = "V2" if sku == _SKUS[0] else "V3"
    dispatch, combine = f"MoeDistributeDispatch{revision}", f"MoeDistributeCombine{revision}"
    communication = OpShardingContract(group_axis=Slot.of(AxisName("tp")))
    return _Region((
        _op(dispatch, "alltoall", link=_ACT, sharding=communication),
        replace(gemm, deps=(dispatch,)),
        _op("unpermute", "gather", after=("grouped_gemm",), read=grouped_output, write=_ACT, vector=2 * elements),
        _op(combine, "alltoall", after=("unpermute",), link=_ACT, sharding=communication),
    ), (("grouped_gemm", "unpermute", grouped_output, "bf16"),))


@pytest.fixture(scope="module", params=_SKUS)
def hardware(request):
    case = compose_case("qwen3-8b", request.param, options={"tp": 4, "layers": 1})
    placement = case.machine.validate_placement(case.runtime.parallel)
    die = placement.die_for_rank(placement.stage_ranks(0, 0)[0])
    return request.param, case, die


def _route(datapath, source, target):
    if source.flops:
        return "l0c->ub" if datapath.has_l0c_to_ub else "gm_spill"
    if target.flops:
        return "ub->l1" if datapath.has_ub_to_l1 else "gm_spill"
    return "ub->ub"


def _staged_work(stages):
    out = Counter()
    for stage in stages:
        out.update(stage.work)
    return out


def _ancestor(stages, source, target):
    pending = list(stages[target].after)
    seen = set()
    while pending:
        parent = pending.pop()
        if parent == source:
            return True
        if parent not in seen:
            seen.add(parent)
            pending.extend(stages[parent].after)
    return False


def _elapsed_ms(program, resources, *, pools=None):
    engine = Engine(resources, backend=Slot.of("python"), **({"pools": pools} if pools else {}))
    end = program.start(engine, "audit", engine.submit("ready"))
    engine.advance(until=(end,))
    assert end.time is not None
    assert not engine.allocations
    return end.time


@pytest.mark.parametrize("name", _PATTERNS)
def test_compile_region_replays_each_physical_pipe(hardware, name):
    sku, case, die = hardware
    datapath = datapath_for_die(die)
    region = _region(name, sku)
    ops = {op.op_id: op for op in region.ops}
    reads = {op.op_id: op.mte2_bytes for op in region.ops}
    writes = {op.op_id: op.mte3_bytes for op in region.ops}
    stages, dependencies, routes, edge_bytes = {}, {}, [], {}

    def entry(op):
        return f"{op.op_id}:operands" if op.flops else op.op_id

    for source_id, target_id, size, dtype in region.edges:
        source, target = ops[source_id], ops[target_id]
        reads[target_id] -= size
        writes[source_id] -= size
        view = f"{source_id}:{target_id}"
        edge_bytes[view] = size
        routes.append(EdgeRouteBinding(
            source_id, 0, view, entry(target), "tile_pipelined", _route(datapath, source, target),
            "aic" if source.flops else "aiv", "aic" if target.flops else "aiv", dtype, "RowMajor", 1,
        ))

    def obligation(op_id, count, direction):
        return TensorRangeObligation(0, f"{op_id}:{direction}", 0, ((0, int(count)),), "hbm_cold", "device")

    live_reads, live_writes = {}, {}
    for op in region.ops:
        work = {pipe: amount for pipe, amount in (("cube", op.flops), ("vector", op.vector_ops),
                                                  ("link", op.link_bytes)) if amount}
        data_deps = tuple(edge.src_op for edge in routes if edge.dst_op == entry(op))
        control_deps = tuple(dep for dep in op.deps if dep not in data_deps)
        dependencies[entry(op)] = data_deps
        if op.flops:
            stages[entry(op)] = Stage(
                entry(op), {"mte1": op.mte2_bytes}, after=control_deps, placement={"mte1": (0,)},
            )
            stages[op.op_id] = Stage(op.op_id, work, after=(entry(op),), metadata={"cube_dtype": op.dtype})
            dependencies[op.op_id] = ()
        else:
            stages[op.op_id] = Stage(op.op_id, work, after=control_deps)
        if reads[op.op_id]:
            live_reads[entry(op)] = (obligation(op.op_id, reads[op.op_id], "read"),)
        if writes[op.op_id]:
            live_writes[op.op_id] = (obligation(op.op_id, writes[op.op_id], "write"),)

    rates = {key: value / 1000 for key, value in die.rates}
    if name == "MC2":
        rates["link"] = _resolve_die_fabric_rate(case, region.ops, replica=0)[0] / 1000
    spec, result = compile_fuse_region(
        name, tuple(stages), datapath, dependencies=dependencies, op_stages=stages,
        edge_routes=routes, edge_bytes=edge_bytes, reads_by_op=Slot.of(live_reads), writes_by_op=Slot.of(live_writes),
        backend="dsl_vec" if name == _PATTERNS[0] else "dsl_mix",
    )
    assert spec.feasibility.present
    program = result.program
    assert isinstance(program, KernelProgram)
    stages = {stage.name: stage for stage in program.stages}
    totals = _staged_work(stages.values())

    expected = Counter({
        "vector": sum(op.vector_ops for op in region.ops),
        "mte1": sum(op.mte2_bytes for op in region.ops if op.flops),
        "mte2_aic": sum(reads[op.op_id] for op in region.ops if op.flops),
        "mte2_aiv": sum(reads[op.op_id] for op in region.ops if not op.flops),
        "mte3": sum(writes.values()),
        "link": sum(op.link_bytes for op in region.ops),
    })
    for index, (edge, (_, _, size, _)) in enumerate(zip(routes, region.edges, strict=True)):
        edge_stage = f"p0:t0:edge:{index}"
        source, target = f"p0:t0:{edge.src_op}", f"p0:t0:{edge.dst_op}"
        if edge.route_kind == "gm_spill":
            pipe = "fixpipe" if edge.src_owner_axis == "aic" else "mte3"
            read_pipe = f"mte2_{edge.dst_owner_axis}"
            expected[pipe] += size
            expected[read_pipe] += size
            issue, reload = stages[f"{edge_stage}:write"], stages[f"{edge_stage}:read"]
            assert issue.work[pipe] == size
            assert reload.work[read_pipe] == size
            assert _ancestor(stages, source, issue.name)
            assert _ancestor(stages, issue.name, reload.name)
            assert _ancestor(stages, reload.name, target)
        elif edge.route_kind == "ub->ub":
            assert stages[edge_stage].work == {}
            assert _ancestor(stages, source, target)
        else:
            pipe = "fixpipe" if edge.route_kind == "l0c->ub" else "mte3"
            expected[pipe] += size
            assert stages[edge_stage].work == {pipe: size}
            assert _ancestor(stages, source, edge_stage)
            assert _ancestor(stages, edge_stage, target)

    cube_ms = sum(1000 * op.flops / datapath.cube_peak(op.dtype) for op in region.ops if op.flops)
    expected["cube"] = cube_ms
    expected["hbm"] = totals["hbm"]
    assert expected["hbm"] >= sum(reads.values()) + sum(writes.values()) > 0
    assert {pipe: totals[pipe] for pipe in _PIPES} == pytest.approx({pipe: expected[pipe] for pipe in _PIPES})
    assert {pipe for pipe in totals if totals[pipe]} <= _PIPES | {"l2"}
    for op in region.ops:
        if op.flops:
            operand = stages[f"p0:t0:{entry(op)}"]
            assert operand.placement == {"mte1": (0,)}
            assert _ancestor(stages, operand.name, f"p0:t0:{op.op_id}")
            assert datapath.has_path("l1", "l0a") and datapath.has_path("l1", "l0b")
    if name == "MC2":
        assert _ancestor(stages, f"p0:t0:{region.ops[0].op_id}", "p0:t0:grouped_gemm")
        assert _ancestor(stages, "p0:t0:unpermute", f"p0:t0:{region.ops[-1].op_id}")

    rates["cube"] = 1.0
    resources = [Resource(pipe, rates[pipe], units=die.units(pipe)) for pipe in totals if totals[pipe]]
    duration_ms = _elapsed_ms(program, resources, pools=dict(datapath.buffers))
    l_star_ms = max(totals[res.name] / res.rate for res in resources)
    assert duration_ms >= l_star_ms - 1e-12
    owned_mte1_ms = expected["mte1"] / rates["mte1"] * datapath.aic_count
    assert duration_ms >= owned_mte1_ms - 1e-12


@pytest.mark.parametrize("name", _PATTERNS)
def test_formula_replays_owner_pipes_and_resident_work(hardware, name):
    sku, case, die = hardware
    datapath, rates, peaks, *_ = _extract_hardware_supply(die, calibration_source=SEALED_TILELANG_CALIBRATION)
    region = _region(name, sku)
    ops = {op.op_id: op for op in region.ops}
    saved_reads = Counter()
    saved_writes = 0
    gm_fixpipe = 0
    resident_fixpipe = 0
    for source_id, target_id, size, _ in region.edges:
        source, target = ops[source_id], ops[target_id]
        route = _route(datapath, source, target)
        if route == "gm_spill" and source.flops:
            # The AIC stores its spill on Fixpipe. MTE3 counts AIV writes.
            gm_fixpipe += size
            ops[source_id] = replace(source, mte3_bytes=0, quant=replace(source.quant, fixpipe_bytes=Slot.of(size)))
        elif route != "gm_spill":
            saved_reads[target_id] += size
            saved_writes += size
            if route == "l0c->ub":
                resident_fixpipe += size

    formula = FormulaKernelSpec.from_ops(
        tuple(ops.values()), name=name, saved_read_bytes=sum(saved_reads.values()), saved_write_bytes=saved_writes,
    )
    mte2, mte3, hbm, vector = _resolve_formula_work_bytes(formula)
    fabric_rate, latency = _resolve_die_fabric_rate(case, formula.atomic_ops, replica=0) if formula.link_bytes else (0, 0)
    aic, aiv = datapath.aic_count // 2, datapath.aiv_count // 4
    resources, names, engine_rates, units, work, native, floors, _ = _build_formula_engine_inputs(
        formula, rates, peaks, datapath, mte2=mte2, mte3=mte3, hbm=hbm, vec_ops=vector,
        fabric_rate=fabric_rate, aic_eff=aic, aiv_eff=aiv,
    )
    cube_ops = tuple(op for op in ops.values() if op.flops)
    expected = {
        "cube": sum(op.flops for op in cube_ops),
        "mte1": sum(op.mte2_bytes for op in cube_ops),
        "vector": sum(op.vector_ops for op in ops.values()),
        "mte2_aic": sum(op.mte2_bytes - saved_reads[op.op_id] for op in cube_ops),
        "mte2_aiv": sum(op.mte2_bytes - saved_reads[op.op_id] for op in ops.values() if not op.flops),
        "mte3": mte3,
        "fixpipe": resident_fixpipe + gm_fixpipe,
        "hbm": hbm,
        "link": formula.link_bytes,
    }
    assert native == {role: amount for role, amount in expected.items() if amount}
    assert native.get("mte2_aic", 0) + native.get("mte2_aiv", 0) == mte2
    for role in native.keys() - {"cube", "hbm", "link"}:
        owner, total = (aic, datapath.aic_count) if role in {"mte1", "mte2_aic", "fixpipe"} else (aiv, datapath.aiv_count)
        assert units[role] == owner
        assert engine_rates[names[role]] == pytest.approx(rates[role] * owner / total / 1000)

    stub = _op(name, formula.family, read=mte2, write=mte3)
    context = RecipeContext(
        replace(stub, hbm_bytes=hbm), work, names, engine_rates, max(aic, aiv),
        resource_units=units, native_work=native, setup_ms=latency / 1000,
    )
    recipe = FusedPipelineRecipe(pipe_stages=formula.pipe_stages)
    raw_duration_us = 1000 * _elapsed_ms(recipe.lower(context), resources)
    assert raw_duration_us >= max(floors.values()) - 1e-9

    evaluation = evaluate_formula_kernel(formula, case, active_aic=aic, active_aiv=aiv)
    assert evaluation.sram_verified
    assert evaluation.l_star_us <= evaluation.projected_us
    assert evaluation.l_star_us >= max(floors.values()) - 1e-9


def test_resident_cube_operands_can_make_mte1_the_formula_bound(hardware):
    _, _, die = hardware
    datapath = datapath_for_die(die)
    formula = FormulaKernelSpec(
        "resident_matmul", ("y = matmul(a, b)",),
        inputs=(FormulaTensorSpec("a", _TILE, "bf16", hbm_resident=False),),
        weights=(FormulaTensorSpec("b", (_WIDTH, _WIDTH), "bf16", "weight", hbm_resident=False),),
        matrix_flops=(("bf16", _GEMM_FLOPS),),
    )
    evaluation = evaluate_formula_kernel(formula, die, active_aic=1)
    expected_us = (_ACT + _WEIGHT) / dict(die.rates)["mte1"] * datapath.aic_count * 1e6
    assert evaluation.dominant_pipe == "mte1"
    assert evaluation.mte2_bytes == 0
    assert evaluation.l_star_us == pytest.approx(expected_us)
    assert evaluation.projected_us >= evaluation.l_star_us


def test_formula_uses_declared_mte1_bytes_instead_of_gm_volume(hardware):
    _, _, die = hardware
    datapath = datapath_for_die(die)
    # Reloading L0 from L1 does not imply any additional GM fetches.
    mte1_bytes = 2 * (_ACT + _WEIGHT)
    op = _op("projection", "matmul", read=_ACT + _WEIGHT, flops=_GEMM_FLOPS,
             execution=OpExecutionContract(memory=OpMemoryContract(mte1_bytes=Slot.of(mte1_bytes))))
    spec = FormulaKernelSpec.from_ops((op,), saved_read_bytes=op.mte2_bytes)
    evaluation = evaluate_formula_kernel(spec, die, active_aic=1)
    assert evaluation.mte2_bytes == 0
    assert evaluation.hbm_bytes == 0
    assert evaluation.dominant_pipe == "mte1"
    assert evaluation.l_star_us == pytest.approx(mte1_bytes * datapath.aic_count * 1e6 / dict(die.rates)["mte1"])
    assert evaluation.l_star_us <= evaluation.projected_us


@pytest.mark.parametrize("cube_work", (False, True))
def test_formula_core_budgets_cannot_exceed_physical_supply(hardware, cube_work):
    _, _, die = hardware
    datapath = datapath_for_die(die)
    amount = 100_000_000
    spec = FormulaKernelSpec.from_ops((
        _op("cube", "matmul", flops=amount) if cube_work else _op("vector", "add", vector=amount),
    ))
    full = evaluate_formula_kernel(spec, die)
    overcommitted = evaluate_formula_kernel(
        spec, die, active_aic=datapath.aic_count + 1, active_aiv=datapath.aiv_count + 1,
    )
    assert overcommitted == full


@pytest.mark.parametrize("tiles", (1, 3))
def test_split_loads_conserve_work_handoffs_and_one_fabric_setup(tiles):
    # Use unequal handoffs and independent roots to detect cross-gating or uniform shares.
    load_aic, load_aiv = 8192, 4096
    write = 4096
    amounts = {"mte2_aic": load_aic, "mte2_aiv": load_aiv, "hbm": load_aic + load_aiv + write,
               "cube": 900, "mte1": 450, "vector": 240, "fixpipe": 120, "mte3": write, "link": 600}
    op = _op("split", "mc2_protocol", read=load_aic + load_aiv, write=write)
    rates = dict.fromkeys(amounts, 1000.0)
    resources = [Resource(pipe, rate) for pipe, rate in rates.items()]
    context = RecipeContext(op, amounts, {pipe: pipe for pipe in amounts}, rates, core_count=4)
    recipe = FusedPipelineRecipe(tile_count=tiles, pipe_stages=(
        PipeStageSpec("projection", "cube"),
        PipeStageSpec("normalise", "vector"),
        PipeStageSpec("q", "vector", after=("projection", "normalise"), fixpipe_share=1),
        PipeStageSpec("kv", "vector", after=("projection",), fixpipe_share=3),
        PipeStageSpec("publish", "link", after=("q", "kv")),
    ))
    program = recipe.lower(context)
    if isinstance(program, PipelineProgram):
        assert program.count == tiles
        stage_groups = [program.tile(tile) for tile in range(tiles)]
    else:
        assert tiles == 1
        stage_groups = [program.stages]
    assert _staged_work(stage for group in stage_groups for stage in group) == pytest.approx(amounts)
    for group in stage_groups:
        stages = {stage.name: stage for stage in group}
        assert stages["mte2_aic_load"].work == pytest.approx({"mte2_aic": load_aic / tiles, "hbm": load_aic / tiles})
        assert stages["mte2_aiv_load"].work == pytest.approx({"mte2_aiv": load_aiv / tiles, "hbm": load_aiv / tiles})
        assert stages["projection"].after == ("mte2_aic_load",)
        assert stages["normalise"].after == ("mte2_aiv_load",)
        assert stages["projection"].work["mte1"] == pytest.approx(450 / tiles)
        assert stages["q_fixpipe"].work == pytest.approx({"fixpipe": 30 / tiles})
        assert stages["kv_fixpipe"].work == pytest.approx({"fixpipe": 90 / tiles})
        assert stages["q_fixpipe"].after == stages["kv_fixpipe"].after == ("projection",)
        assert set(stages["q"].after) == {"normalise", "q_fixpipe"}
        assert set(stages["kv"].after) == {"kv_fixpipe", "mte2_aiv_load"}
        assert stages["mte3_store"].work == pytest.approx({"hbm": write / tiles, "mte3": write / tiles})

    elapsed = _elapsed_ms(program, resources)
    assert elapsed >= max(amounts.values()) / 1000
    setup_ms = 0.125
    with_setup = recipe.lower(replace(context, setup_ms=setup_ms))
    assert _elapsed_ms(with_setup, resources) == pytest.approx(elapsed + setup_ms)


@pytest.mark.parametrize(("hbm", "read", "write", "expected_rate"), (
    (3000, 20_000, 1000, 2e9),  # Actual DRAM read:write is 2:1.
    (2000, 20_000, 1000, 3e9),  # MTE2 services cache hits as well as DRAM.
    (2000, 20_000, 1600, 1e9),  # Write-heavy DRAM service.
    (1000, 1000, 0, 4e9),      # Read-only DRAM service.
))
def test_hbm_mode_uses_dram_traffic_mix(hbm, read, write, expected_rate):
    op = replace(_op("mixed", "test", read=read, write=write), hbm_bytes=hbm)
    context = RecipeContext(op, {"hbm": hbm}, {"hbm": "hbm"}, {"hbm": 5e6}, core_count=1, service_modes={
        "hbm_write_dram": ("hbm", 1e9), "hbm_rw21_dram": ("hbm", 2e9), "hbm_rw11_dram": ("hbm", 3e9),
        "mte2_aiv_dram": ("mte2_aiv", 4e9),
    })
    assert FusedPipelineRecipe().bind_context(context).service_rate("hbm") == expected_rate


def test_formula_hbm_floor_excludes_cache_hit_bytes(hardware):
    _, _, die = hardware
    datapath, rates, peaks, *_ = _extract_hardware_supply(die, calibration_source=SEALED_TILELANG_CALIBRATION)
    datapath = replace(datapath, hbm_read_bytes_per_s=Slot.of(2e9), hbm_write_bytes_per_s=Slot.of(4e9), hbm_rw_alpha=0.25)
    op = replace(_op("cached", "copy", read=20_000, write=1000), hbm_bytes=2000)
    spec = FormulaKernelSpec.from_ops((op,))
    *_, floors, _ = _build_formula_engine_inputs(
        spec, rates, peaks, datapath, mte2=op.mte2_bytes, mte3=op.mte3_bytes, hbm=op.hbm_bytes,
        vec_ops=0, fabric_rate=0, aic_eff=datapath.aic_count, aiv_eff=datapath.aiv_count,
    )
    assert floors["hbm"] == pytest.approx(0.5 + 0.25 * 0.25)


@pytest.mark.parametrize("delivery", ("single", "repeated", "tiled"))
def test_serial_region_requires_unique_executed_access(hardware, delivery):
    sku, _, die = hardware
    datapath = datapath_for_die(die)
    envelope = resolve_dispatch_envelope(load_primitives(sku), datapath).value
    size = 512
    identity = L2AccessIdentity(0, PortName("out"), "private", 0, size, version=1, access_kind="write")
    store = DirectionalHbmAccess(0, "write", size, size, 0, size, 128, size, "mte3",
                                 access_identity=Slot.of(identity))
    load = replace(store, direction="read", copy_pipe="mte2_aiv",
                   access_identity=Slot.of(replace(identity, port_name=PortName("in"), access_kind="read")))
    write = LeafStageSpec("store", work=ResourceWorkTerms(hbm_write_bytes=size), hbm_accesses=(store,))
    read = LeafStageSpec("load", work=ResourceWorkTerms(hbm_read_bytes=size), hbm_accesses=(load,))
    vector = LeafStageSpec("vector", work=ResourceWorkTerms(aiv_ops=1000))

    def leaf(name, dma, extra_waves=()):
        key = (0, 0, 0, name)
        lineage = CaptureAndCalibrationLineage(
            key, (name,), "vector", name, name, "AIV", CaptureEligibility(True, "aclgraph_full", "device_kernel"),
            TheoreticalLowerBound(0.0, 0.0, 0.0),
        )
        return LeafExecutionProgram(
            key, "vector", name, "dag", ResourceWorkTerms(
                aiv_ops=1000, hbm_read_bytes=sum(stage.work.hbm_read_bytes for stage in dma),
                hbm_write_bytes=sum(stage.work.hbm_write_bytes for stage in dma),
            ), lineage,
            StreamOverlapContract(0, "aiv"), stages=(*dma, vector), tile_waves=extra_waves,
            memory_delta=MemoryFootprintDelta(ub_peak_bytes=size),
        )

    wave = TileWaveSpec(0, (0,), (WavePhaseSpec("repeat_load", (read,), repeat_count=2),))

    def tiles(stage):
        if delivery != "tiled":
            return (stage,)
        access, = stage.hbm_accesses
        amount = size // 2
        return tuple(replace(
            stage, stage_id=f"{stage.stage_id}:{lo}", hbm_accesses=(replace(
                access, logical_bytes=amount, aligned_bytes=amount, miss_bytes=amount, dram_service_bytes=amount,
                access_identity=Slot.of(replace(access.access_identity.value, range_lo=lo, range_hi=lo + amount)),
            ),),
            work=ResourceWorkTerms(hbm_read_bytes=amount if access.direction == "read" else 0,
                                   hbm_write_bytes=amount if access.direction == "write" else 0),
        ) for lo in (0, amount))

    producer = leaf("producer", tiles(write))
    consumer = leaf("consumer", tiles(read), (wave,) if delivery == "repeated" else ())
    transfers = (ResidentTransfer(0, (1,), "private", size, "bf16"),)
    if delivery == "repeated":
        with pytest.raises(ModelingError, match="fuse_region_private_version_unproven"):
            compile_resident_region(
                datapath, (producer, consumer), transfers,
                envelope=envelope, active_parallelism="single_owner", boundaries=(), layouts=(),
            )
        return
    region = compile_resident_region(
        datapath, (producer, consumer), transfers,
        envelope=envelope, active_parallelism="single_owner", boundaries=(), layouts=(),
    )
    assert region.handoff_ms == (0.0, envelope.aiv_barrier_ms)
    assert region.proof.ub_peak_bytes >= 2 * size
    assert region.proof.eliminated_intermediate_hbm_bytes == 2 * size
    for phase in region.phases:
        assert all(not stage.hbm_accesses and stage.work.total_hbm_bytes == 0 for stage in phase.stages)
        assert phase.total_work.total_hbm_bytes == 0
        assert phase.stages[-1] == vector
