# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Traffic conservation, pipelining, and Fixpipe service on matrix leaves."""

from dataclasses import replace
from math import prod

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_origin_step as evaluate_origin_step
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import weight_scale_shape
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _matrix(spec: MatrixKernelSpec) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(
        symbols.Matmul, symbols.Matmul, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    return PhysicalKernelOp(
        (0, 0, 0, "gemm"), ("gemm",), "matrix", binding, (), (), spec,
        0, EMPTY_SLOT, 0, "eager", (), (),
    )


@pytest.mark.parametrize("sku", ("Ascend910_9382", "Ascend910_9362", "Ascend950DT_9582"))
@pytest.mark.parametrize(("m", "n"), ((2048, 25600), (25600, 2048)))
def test_dense_swizzle_reuses_the_large_operand_by_strip(sku: str, m: int, n: int) -> None:
    hw = resolve_hardware_env(sku)
    spec = MatrixKernelSpec(m=m, n=n, k=5120, tile_m=128, tile_n=128, tile_k=128)
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(_matrix(spec), hw)
    compulsory_reads = (m + n) * spec.k * 2
    assert leaf.memory_delta.hbm_read_bytes == compulsory_reads
    assert leaf.memory_delta.l2_hit_bytes > 0


def test_explicit_weight_bypass_only_disables_weight_reuse() -> None:
    hw = resolve_hardware_env("Ascend910_9382")
    spec = MatrixKernelSpec(m=2048, n=25600, k=5120, tile_m=128, tile_n=128, tile_k=128)
    op = _matrix(spec)
    enabled = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    disabled = MATRIX_DESCRIPTOR.kernel.build_program(
        replace(op, spec=replace(spec, l2_weight_cache_disable=True)), hw,
    )
    accesses = [
        stage.hbm_accesses for phase in disabled.tile_waves[0].phases for stage in phase.stages
        if stage.stage_id == "load_operands"
    ]
    assert accesses
    assert all(not a.l2_bypass and b.l2_bypass and b.hit_bytes == 0 for a, b in accesses)
    assert disabled.memory_delta.hbm_read_bytes == (spec.m + spec.n * (spec.m // spec.tile_m)) * spec.k * 2
    assert enabled.lineage.theoretical_bound == disabled.lineage.theoretical_bound


def test_a5_small_matmul_uses_fixpipe_setup_and_l0c_input_service() -> None:
    hw = resolve_hardware_env("Ascend950DT_9582")
    op = _matrix(MatrixKernelSpec(m=4, n=2048, k=512, layout_b="ND"))
    leaf = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    stages = {stage.stage_id: stage for phase in leaf.tile_waves[0].phases for stage in phase.stages}
    assert leaf.lineage.core_type == "AIC"
    assert leaf.total_work.total_aiv_ops == 0
    setup = hw.primitive_band("P03_fixpipe", "setup_ns").value
    assert stages["fixpipe_setup"].latency_ms * 1e6 == pytest.approx(setup)
    owners = len(stages["store"].placement[0].units)
    rate = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic").value
    input_bytes = 16 * 2048 * 4
    store = stages["store"].hbm_accesses[0]
    assert store.logical_bytes == 4 * 2048 * 2
    cap = next(cap for cap in stages["store"].caps if cap.pipe == "fixpipe")
    assert store.aligned_bytes / cap.max_rate == pytest.approx(input_bytes / (rate * owners) * 1000)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "gemm", engine.submit("ready"))
    engine.advance()
    assert leaf.lineage.theoretical_bound.l_star_us <= done.time * 1000


def _qwen_step(sku: str, quant: str, request: StepRequest, *, tp: int = 1) -> tuple[EvaluatedOriginReceipt, int, int]:
    case = compose_case("qwen3-32b", sku, options={"admission_mode": _PROBE, "quant": quant, "tp": tp, "layers": 1})
    spine, _, _, plan = compile_origin_step(case, request)
    return evaluate_origin_step(spine, plan, request, ReplayOptions()), case.model.hidden_size, case.model.intermediate_size // tp


def test_a3_qwen_w8a8_decode_reads_scales_and_reloads_int32_partials() -> None:
    views = tuple(RequestView(f"r{idx}", 4, 1024, True, "decode") for idx in range(4))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=4, context=1024, sequences=4, requests=views, scope="model")
    sku = "Ascend910_9382"
    receipt, width, local_inter = _qwen_step(sku, "w8a8", request, tp=2)
    down = next(row for row in receipt.kernels if row.occurrence_key[2:] == (0, "s0.l0.down"))
    # INT8 activation and weight, per-channel BF16 weight scales, one
    # DRAM burst of token scales and a full INT32 GM handoff on Arch22.
    rows = 4 * 4
    burst = resolve_hardware_env(sku).microarch.value.hbm_burst_granule_bytes
    assert 4 * rows <= burst
    assert down.hbm_read_bytes == (width + rows) * local_inter + 2 * width + burst + rows * width * 4
    assert down.vector_ops == 6 * rows * width
    assert down.l2_hit_bytes > 0 and 0 < down.l_star_us <= down.duration_us


def test_a5_qwen_w8a8_decode_gate_up_dequantizes_bf16_in_ub() -> None:
    views = tuple(RequestView(f"r{idx}", 4, 1024, True, "decode") for idx in range(4))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=4, context=1024, sequences=4, requests=views, scope="model")
    receipt, width, inter = _qwen_step("Ascend950DT_9582", "w8a8", request)
    gate_up = next(row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.gate_up")
    assert gate_up.core_type == "MIX"
    elements = 4 * 4 * 2 * inter
    assert gate_up.vector_ops == 6 * elements
    # Arch35 feeds the dequantizer directly, without a GM partial reload.
    assert 2 * inter * width < gate_up.hbm_read_bytes < 2 * inter * width + 4 * elements
    assert 0 < gate_up.l_star_us <= gate_up.duration_us


@pytest.mark.parametrize("sku", ("Ascend910_9382", "Ascend910_9362"))
def test_arch22_qwen_w8a8_prefill_reuses_l2_weights(sku: str) -> None:
    tokens = 2048
    receipt, width, inter = _qwen_step(sku, "w8a8", StepRequest("prefill", admission_mode=_PROBE, tokens=tokens, scope="model"))
    gate_up = next(row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.gate_up")
    down = next(row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.down")
    for row, n, k in ((gate_up, 2 * inter, width), (down, width, inter)):
        # Eight-bit weights and scales can be read once per model step.
        # A fresh A re-read per stripe and the INT32 handoff remain legal.
        compulsory = n * k + 2 * n + tokens * (k + 4 + 4 * n)
        assert row.hbm_read_bytes >= compulsory
        assert row.l2_hit_bytes >= n * k
        assert row.l2_hit_bytes == row.issued_work.value.l2_bytes
        assert 0 < row.l_star_us <= row.duration_us


def test_arch22_qwen_bf16_prefill_loads_whole_sectors() -> None:
    receipt, width, inter = _qwen_step("Ascend910_9382", "bf16", StepRequest("prefill", admission_mode=_PROBE, tokens=2048, scope="model"))
    gate_up = next(row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.gate_up")
    assert gate_up.hbm_read_bytes == 2 * width * (2048 + 2 * inter)
    assert gate_up.l2_hit_bytes >= 2 * width * 2 * inter
    assert 0 < gate_up.l_star_us <= gate_up.duration_us


@pytest.mark.parametrize(("sku", "symbol"), (
    ("Ascend910_9382", symbols.QuantMatmulV4),
    ("Ascend910_9382", symbols.QuantMatmulV5),
    ("Ascend910B4", symbols.QuantBatchMatmulV3),
))
def test_arch22_int8_weight_bypass_preserves_compulsory_floor(sku: str, symbol: str) -> None:
    hw = resolve_hardware_env(sku)
    spec = MatrixKernelSpec(m=2048, n=51200, k=5120, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
                            compute_dtype=DTypeCode.INT8, transpose_b=True)
    binding = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = replace(_matrix(spec), family="mx_quant_matrix", abi_binding=binding)
    kernel = MX_QUANT_MATRIX_DESCRIPTOR.kernel
    enabled = kernel.build_program(op, hw)
    disabled = kernel.build_program(replace(op, spec=replace(spec, l2_weight_cache_disable=True)), hw)
    assert enabled.tile_waves
    assert enabled.memory_delta.l2_hit_bytes > 0
    assert disabled.tile_waves
    reads = [(stage.hbm_accesses, count) for stage, count in disabled.stage_runs() if stage.stage_id == "gm_read"]
    assert reads
    assert all(not a.l2_bypass and b.l2_bypass and not b.hit_bytes for (a, b), _ in reads)
    assert sum(a.miss_bytes * count for (a, _), count in reads) == spec.m * spec.k
    assert sum(b.miss_bytes * count for (_, b), count in reads) > spec.n * spec.k
    assert enabled.lineage.theoretical_bound == disabled.lineage.theoretical_bound
    arch = hw.microarch.value
    read_us = (spec.m + spec.n) * spec.k / (arch.hbm_read_gbps * 1000)
    write_us = spec.m * spec.n * 2 / (arch.hbm_write_gbps * 1000)
    assert enabled.lineage.theoretical_bound.hbm_floor_us == pytest.approx(
        max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us),
    )


@pytest.mark.parametrize("sku", ("Ascend910_9382", "Ascend950DT_9582"))
def test_int8_weight_bypass_keeps_single_strip_pipelined(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    symbol = symbols.QuantMatmulV4
    spec = MatrixKernelSpec(m=128, n=5120, k=5120, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
                            compute_dtype=DTypeCode.INT8, transpose_b=True)
    binding = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = replace(_matrix(spec), family="mx_quant_matrix", abi_binding=binding)
    durations = []
    for bypass in (False, True):
        kernel = replace(op, spec=replace(spec, l2_weight_cache_disable=bypass))
        leaf = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(kernel, hw)
        assert leaf.tile_waves
        service = dram_service(leaf)
        # A3 publishes INT32 partials in GM before the AIV epilogue. A5
        # transfers them locally. Only the original B reads carry the hint.
        partials = 4 * spec.m * spec.n if hw.soc_arch == "A3" else 0
        assert service.read_bytes == (spec.m + spec.n) * spec.k + partials
        assert service.write_bytes == 2 * spec.m * spec.n + partials
        assert service.bypass_read_bytes == (spec.n * spec.k if bypass else 0)
        assert service.l2_hit_bytes == leaf.memory_delta.l2_hit_bytes == leaf.total_work.l2_bytes > 0
        assert service.copy_pipe_hit_bytes == (service.l2_hit_bytes if hw.soc_arch == "A3" else 0)
        engine = _typed_engine(hw, (kernel,))
        done = lower_leaf_program(leaf, hw).start(engine, "gemm", engine.submit("ready"))
        engine.advance()
        receipt, _ = kernel_roofline(kernel, hw, 0, done.time * 1000, Slot.of(leaf))
        assert receipt.l2_hit_bytes == leaf.memory_delta.l2_hit_bytes
        durations.append(receipt.duration_us)
    assert durations[1] == pytest.approx(durations[0], rel=0.02)


def test_empty_weight_scale_shape_uses_grouped_width() -> None:
    shape = (128, 5120, 5120)
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 128 * 5120 * 2)
    op = LogicalOpNode(
        op_id="gemm",
        semantic_kind="matrix",
        layer_idx=0,
        role="prefill",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="matrix",
        execution=OpExecutionContract(lowering=OpLoweringContract(matrix_groups=Slot.of(3))),
        quant=OpQuantContract(weight_scale_shape=Slot.of(())),
    )
    assert prod(weight_scale_shape(op, shape[1])) == 15_360
    explicit = replace(op, quant=replace(op.quant, weight_scale_shape=Slot.of((3, 256))))
    assert prod(weight_scale_shape(explicit, shape[1])) == 768
