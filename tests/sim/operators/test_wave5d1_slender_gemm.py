# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5D1-W2 dense matrix lowering and authorized training-cell replay."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from statistics import mean
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LowerBoundFloor,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import logical_boundary_sha256
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    executable_port_bindings,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    SemanticWorkItem,
    SubgraphDemandEntry,
    SubgraphDemandLedger,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import _strided_rate
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3 = "Ascend910_9362"
_A3_WIDE = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _op(spec: MatrixKernelSpec, symbol: str = symbols.Matmul, *, capture: Literal["eager", "aclgraph_full"] = "eager") -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "gemm"), ("gemm",), "matrix", abi, (), (), spec, 0, EMPTY_SLOT, 0, capture, (), (),
    )


def _predict(leaf: LeafExecutionProgram, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> float:
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "gemm", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    pred = done.time * 1000
    assert 0 < leaf.lineage.theoretical_bound.l_star_us <= pred
    return pred


@pytest.mark.parametrize("sku", (_A2, _A3, _A3_WIDE, _A5))
@pytest.mark.parametrize(("rows", "layout"), ((1, "ND"), (4, "ND"), (8, "FRACTAL_NZ")))
def test_slender_tiling_and_mm_matmul_parity(sku: str, rows: int, layout: str) -> None:
    hw = resolve_hardware_env(sku)
    programs = []
    for symbol in (symbols.Mm, symbols.Matmul):
        op = _op(MatrixKernelSpec(m=rows, n=512, k=2048, transpose_b=True, layout_b=layout), symbol)
        leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
        tiling = leaf.shipping_tiling.value
        buffer = leaf.double_buffer.value
        assert tiling.tile_m == 16
        assert tiling.layout_b == layout
        assert tiling.active_cores == buffer.active_cores <= buffer.total_cores == hw.microarch.value.aic_count
        assert buffer.buffer_slots == leaf.tile_waves[0].slots_depth == 2
        assert buffer.k_steps_per_tile == -(-op.spec.k // tiling.tile_k)
        assert buffer.first_miss_rtt_ns > 0
        assert leaf.floor.setup_ms * 1e6 >= buffer.first_miss_rtt_ns
        assert any(edge.iteration_lag == buffer.buffer_slots
                   for wave in leaf.tile_waves for phase in wave.phases for edge in phase.sync_edges)
        programs.append((tiling, buffer, _predict(leaf, op, hw)))
    mm, matmul = programs
    assert replace(mm[0], evidence_ref=matmul[0].evidence_ref) == matmul[0]
    assert mm[1:] == matmul[1:]


@pytest.mark.parametrize("sku", (_A2, _A3, _A3_WIDE, _A5))
@pytest.mark.parametrize("symbol", (symbols.Mm, symbols.Matmul))
def test_narrow_slender_uses_steady_state_strip(sku: str, symbol: str) -> None:
    hw = resolve_hardware_env(sku)
    op = _op(MatrixKernelSpec(m=4, n=128, k=2048, transpose_b=True), symbol)
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    assert leaf.execution_kind == "dag"
    assert not leaf.double_buffer.present
    assert leaf.floor == LowerBoundFloor()
    assert [stage.stage_id for stage in leaf.stages] == ["matmul_strip", "fixpipe_setup", "store"]
    strip = leaf.stages[0]
    assert strip.work.mte1_bytes > 0
    assert strip.work.total_aic_flops > 0
    assert {access.operand_port.value for access in strip.hbm_accesses} == {PortName("x"), PortName("weight")}
    assert all(not access.l2_hits_on_copy_pipe for access in strip.hbm_accesses)
    _predict(leaf, op, hw)


@pytest.mark.parametrize("sku", (_A2, _A3, _A3_WIDE, _A5))
def test_read_caps_scale_with_active_owners(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    op = _op(MatrixKernelSpec(m=4, n=4096, k=2048, tile_n=128, tile_k=256, transpose_b=True))
    dram_caps = []
    mte_caps = []
    for cores in (1, 2, 4, hw.microarch.value.aic_count):
        scoped = replace(op, stream_overlap=Slot.of(
            StreamOverlapContract(0, "compute_main", aic_core_partition=tuple(range(cores))),
        ))
        leaf = MATRIX_DESCRIPTOR.kernel.build_program(scoped, hw)
        buffer = leaf.double_buffer.value
        assert buffer.active_cores == cores
        read = next(stage for stage, _ in leaf.stage_runs() if stage.stage_id.startswith("load_operands"))
        rates = {cap.pipe: cap.max_rate * 1000 for cap in read.caps}
        assert rates["hbm_r"] == pytest.approx(buffer.dram_read_cap_bytes_per_s)
        assert rates["mte2_aic"] == pytest.approx(buffer.mte_read_cap_bytes_per_s)
        dram_caps.append(buffer.dram_read_cap_bytes_per_s)
        mte_caps.append(buffer.mte_read_cap_bytes_per_s)
        _predict(leaf, scoped, hw)
    assert 0 < dram_caps[0] < dram_caps[-1] <= hw.microarch.value.hbm_read_gbps * 1e9
    assert dram_caps == sorted(dram_caps)
    assert 0 < mte_caps[0] < mte_caps[-1]
    assert mte_caps == sorted(mte_caps)


@pytest.mark.parametrize("sku", (_A2, _A3, _A3_WIDE, _A5))
def test_strided_cold_rate_clamps_each_row_and_respects_cache_mode(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    surface = hw.primitive_binding.strided_cold_surface
    for point in surface:
        bypass = not point.l2_cached
        assert _strided_rate(hw, point.row_bytes, point.stride_bytes, bypass=bypass) == pytest.approx(point.bps_p50)
        last = max((p for p in surface if (p.row_bytes, p.l2_cached) == (point.row_bytes, point.l2_cached)),
                   key=lambda p: p.stride_bytes)
        assert _strided_rate(hw, point.row_bytes, 10240, bypass=bypass) == pytest.approx(last.bps_p50)
    lo = next(p.bps_p50 for p in surface if p.l2_cached and (p.row_bytes, p.stride_bytes) == (512, 2048))
    hi = next(p.bps_p50 for p in surface if p.l2_cached and (p.row_bytes, p.stride_bytes) == (512, 4096))
    assert _strided_rate(hw, 512, 3072, bypass=False) == pytest.approx((lo + hi) / 2)
    wider = next(p.bps_p50 for p in surface if p.l2_cached and (p.row_bytes, p.stride_bytes) == (1024, 4096))
    assert _strided_rate(hw, 768, 10240, bypass=False) == pytest.approx((hi + wider) / 2)
    assert _strided_rate(hw, 512, 512, bypass=False) is None
    if not any(not p.l2_cached for p in surface):
        assert _strided_rate(hw, 512, 10240, bypass=True) is None


@pytest.mark.parametrize(("sku", "n", "k"), ((_A2, 4096, 1024), (_A3, 5120, 2048), (_A5, 1024, 2048)))
def test_slender_transposed_nd_uses_capacity_fitting_shipping_tiles(sku: str, n: int, k: int) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    op = _op(MatrixKernelSpec(m=4, n=n, k=k, layout_b="ND", transpose_b=True))
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    tile = leaf.shipping_tiling.value
    assert tile.active_cores == arch.aic_count
    assert leaf.memory_delta.l1_peak_bytes <= arch.l1_bytes
    assert leaf.memory_delta.l0a_peak_bytes <= arch.l0a_bytes
    assert leaf.memory_delta.l0b_peak_bytes <= arch.l0b_bytes
    assert leaf.memory_delta.l0c_peak_bytes <= arch.l0c_bytes
    if sku == _A5:
        assert tile.tile_n in (32, 64)
        assert tile.tile_k * 2 >= arch.l2_line_bytes
        assert leaf.floor.setup_ms * 1e6 > leaf.double_buffer.value.first_miss_rtt_ns
    else:
        assert tile.tile_k == 512
        assert leaf.floor.setup_ms == 0
        assert leaf.floor.minimum_ms * 1e6 >= leaf.double_buffer.value.first_miss_rtt_ns
    _predict(leaf, op, hw)


def test_a5_line_aligned_weight_stream_uses_blocked_hbm_and_active_mte2() -> None:
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value
    element_bytes = 2
    k = 2 * arch.l2_line_bytes // element_bytes
    n = arch.l2_bytes // (k * element_bytes) + arch.aic_count
    op = _op(MatrixKernelSpec(m=4, n=n, k=k, layout_b="ND", transpose_b=True))
    blocked_rate = min(arch.hbm_read_gbps * 1e9, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value)
    cold_aic_rate = dict(arch.service_mode_rates_per_s)["mte2_aic_dram"]
    assert blocked_rate > cold_aic_rate
    for owners in (1, arch.aic_count):
        scoped = replace(op, stream_overlap=Slot.of(
            StreamOverlapContract(0, "compute_main", aic_core_partition=tuple(range(owners))),
        ))
        leaf = MATRIX_DESCRIPTOR.kernel.build_program(scoped, hw)
        tile, buffer = leaf.shipping_tiling.value, leaf.double_buffer.value
        assert tile.tile_k < k
        assert tile.tile_k * element_bytes % arch.l2_line_bytes == 0
        assert tile.active_cores == owners
        assert buffer.dram_read_cap_bytes_per_s == pytest.approx(min(blocked_rate, buffer.mte_read_cap_bytes_per_s))
        _predict(leaf, scoped, hw)


@pytest.mark.parametrize("bypass", (False, True))
def test_a3_warm_l2_compulsory_bound(bypass: bool) -> None:
    hw = resolve_hardware_env(_A3)
    arch = hw.microarch.value
    spec = MatrixKernelSpec(m=9, n=163840, k=256, layout_b="ND", transpose_b=True, l2_weight_cache_disable=bypass)
    op = _op(spec, capture="aclgraph_full")
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    bound = leaf.lineage.theoretical_bound
    read_bytes = (spec.m + spec.n) * spec.k * 2
    assert read_bytes < arch.l2_bytes
    l2_upper = max(hw.chip_physical_upper_rate("l2"), dict(arch.service_mode_rates_per_s)["mte2_aic_l2"],
                   arch.chip_pipe_rate("mte2_aic"))
    write_us = spec.m * spec.n * 2 / (arch.hbm_write_gbps * 1000)
    assert bound.hbm_floor_us == pytest.approx(max(read_bytes * 1e6 / l2_upper, write_us))
    assert bound.l_star_us <= 37.50
    _predict(leaf, op, hw)


def _port(name: str, shape: tuple[int, ...], size: int, dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    return TensorPortContract(name, "ND", parse_dtype_code(dtype), shape, shape, size, size)


def test_named_operand_accesses_and_unbound_split_k_scratch() -> None:
    hw = resolve_hardware_env(_A5)
    op = _op(MatrixKernelSpec(m=4, n=256, k=512, split_k=2, has_bias=True, transpose_b=True))
    assert {access.operand_port.value.value for stage, _ in
            MATRIX_DESCRIPTOR.kernel.build_program(op, hw).stage_runs() for access in stage.hbm_accesses
            if access.operand_port.present} == {"x", "weight", "bias", "output"}
    bound = replace(
        op,
        input_ports=(
            _port("hidden", (4, 512), 4096), _port("expert_weight", (256, 512), 262144),
            _port("pertoken_scale", (4,), 16, "fp32"), _port("x2_scale", (256,), 1024, "fp32"),
            _port("bias", (256,), 512),
        ),
        output_ports=(_port("projection", (4, 256), 2048),),
    )
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(bound, hw)
    assert leaf.shipping_tiling.value.split_k == 2
    bound_ports = set()
    scratch = set()
    for stage, _ in leaf.stage_runs():
        for access in stage.hbm_accesses:
            if stage.stage_id in {"write_partials", "reduce_partials"}:
                assert access.operand_port == EMPTY_SLOT
                scratch.add(stage.stage_id)
            else:
                bound_ports.add(access.operand_port.value)
    assert scratch == {"write_partials", "reduce_partials"}
    assert bound_ports == {PortName(port.port_name) for port in (*bound.input_ports, *bound.output_ports)}
    _predict(leaf, bound, hw)


def test_standalone_mx_scale_reads_have_canonical_ports() -> None:
    hw = resolve_hardware_env(_A5)
    op = _op(MatrixKernelSpec(
        m=4, n=256, k=512, dtype_a=DTypeCode.MXFP8, dtype_b=DTypeCode.MXFP8, compute_dtype=DTypeCode.MXFP8,
    ))
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    assert {access.operand_port.value.value for stage, _ in leaf.stage_runs() for access in stage.hbm_accesses} == {
        "x", "weight", "scale_a", "scale_b", "output",
    }
    _predict(leaf, op, hw)


# Authorized 5D1.l1_dev_train_cells_only manifest. Timings are normalized
# medians. The final column records standalone predictions on 5D1-S0.
# A3_CLEAN uses the 9362 hardware profile of the manifest's matching captures.
_TRAIN_CELLS = (
    (74, _A2, 1, 128, 2048, symbols.Mm, "eager", 11.2092, 3.668),
    (324, _A3, 8, 12800, 5120, symbols.Matmul, "aclgraph_full", 114.1142, 91.218),
    (665, _A3_WIDE, 1, 128, 2048, symbols.Mm, "eager", 12.6112, 3.315),
    (62, _A3, 8, 5120, 2048, symbols.Matmul, "aclgraph_full", 19.7493, 22.688),
    (1, _A5, 4, 2048, 512, symbols.Matmul, "aclgraph_full", 3.7484, 1.040),
    (95, _A2, 8, 5120, 6400, symbols.Matmul, "eager", 107.1760, 87.389),
    (325, _A3, 8, 5120, 6400, symbols.Matmul, "aclgraph_full", 61.7523, 45.304),
    (683, _A3_WIDE, 1, 128, 2048, symbols.Mm, "aclgraph_full", 13.6585, 3.315),
    (63, _A3, 8, 12800, 5120, symbols.Matmul, "aclgraph_full", 114.5914, 91.218),
    (2, _A5, 4, 1024, 2048, symbols.Matmul, "aclgraph_full", 4.6486, 1.989),
    (144, _A2, 8, 4096, 1024, symbols.Matmul, "aclgraph_full", 16.8743, 15.356),
    (328, _A3, 8, 2560, 5120, symbols.Matmul, "aclgraph_full", 26.0014, 18.357),
)


@cache
def _replay_context(sku: str) -> tuple[CanonicalOriginSpine, PhysicalKernelPlan]:
    case = compose_case("qwen3-32b", sku, options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    spine, _, _, plan = compile_origin_step(case, StepRequest("decode", admission_mode=_PROBE))
    return spine, plan


def _standalone_plan(context: PhysicalKernelPlan, op: PhysicalKernelOp) -> PhysicalKernelPlan:
    # Keep the spine's sealed placement, primitive supply and runner policy.
    # The calibration boundary has one cold GEMM and no model dependencies.
    envelope = context.execution_envelope.value
    roots = ((0, op.occurrence_key[-1]),)
    spec = op.spec
    assert isinstance(spec, MatrixKernelSpec)
    flops = 2 * spec.m * spec.n * spec.k
    kernels = ((0, (replace(op, declared_work=ResourceWorkTerms(
        aic_flops=(("bf16", flops),),
    )),)),)
    demand = SubgraphDemandLedger.from_entries((SubgraphDemandEntry(
        *op.occurrence_key, "gemm:compute", required_aic_flops=flops,
        semantic_work=(SemanticWorkItem("gemm:matrix_mac:bf16", "matrix_mac", DTypeCode.BF16, flops, ("cube",)),),
    ),))
    graph_sha = logical_boundary_sha256(envelope.logical_graph_payload_sha256, roots)
    envelope = replace(envelope, logical_roots=roots, subgraph_demand_sha256=demand.ledger_sha256,
                       pre_contraction_demand_sha256=demand.ledger_sha256, runner_schedule=replace(
        envelope.runner_schedule, runner_io=False, transfers_by_replica=(),
    )).with_port_bindings(graph_sha, executable_port_bindings(kernels))
    return replace(context, logical_graph_sha256=graph_sha, kernels_by_rank=kernels, semantic_regions=(),
                   subgraph_demand=Slot.of(demand), pre_contraction_demand=Slot.of(demand), structural_aliases=(),
                   persistent_buffers=(), capture_segments=(), capture_declarations=(), directed_wire_cuts_us=(),
                   replay_context=Slot.of(replace(context.replay_context.value, logical_op_ids=roots, runner_io=False)),
                   execution_envelope=Slot.of(envelope))


def test_calib_train_mean_error_converges() -> None:
    before = []
    after = []
    for row, sku, m, n, k, symbol, capture, observed, previous in _TRAIN_CELLS:
        spine, context = _replay_context(sku)
        op = replace(
            _op(MatrixKernelSpec(m=m, n=n, k=k, layout_b="ND", transpose_b=True), symbol, capture=capture),
            input_ports=(_port("x", (m, k), m * k * 2), _port("weight", (n, k), n * k * 2)),
            output_ports=(_port("output", (m, n), m * n * 2),),
        )
        receipt, = spine.evaluate(_standalone_plan(context, op)).kernels
        pred = receipt.duration_us
        assert 0 < receipt.l_star_us <= min(observed, pred), row
        assert receipt.capture_lineage.value.capture.effective_capture_mode == capture
        before.append(abs(previous - observed) / observed)
        after.append(abs(pred - observed) / observed)
    assert mean(after) < mean(before) / 2, list(zip((row[0] for row in _TRAIN_CELLS), after, strict=True))
