# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent owner enumeration, byte conservation and end-to-end leaf execution."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import cache
from math import ceil, prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
    SCATTER_PA_KV_CACHE,
    SHARDED_QUANT_INDEXER_ABI,
    SHARDED_QUANT_INDEXER_CANN_ALIAS,
)
from mindie_agent.sim.hub.evaluator import (
    _bind_l2_reads,
    _l2_residency_view,
    _residency_access,
    _typed_engine,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode as D
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    LeafKernelSpec,
    MatrixKernelSpec,
    MlaParams,
    MlaPrologParams,
    MxQuantEpilogueParams,
    PagedAttentionParams,
    PoolIndexerParams,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.op_enums import (
    AccessDirection,
    DeviceArch,
    OperandName,
    TransferPipe,
    parse_kernel_family,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    GBSA_ABI,
    qfa_query_scale,
)
from mindie_agent.sim.prediction.operators.attention.tiling import FiaSpan, fia_schedule
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_wave
from mindie_agent.sim.prediction.operators.mla.leaf import (
    MLA_DESCRIPTOR,
    PCP_SPARSE_PREFILL,
    PCP_SPARSE_PREFILL_LEAF,
)
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.paged_mla import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import (
    mla_decode_matrix,
    mla_selection_traffic,
)
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.sparse_indexer.lightning import _qli_ld_histogram
from mindie_agent.sim.prediction.operators.sparse_indexer.scheduling import compression_window
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import LocalOperands, ObservedPort, ObservedStage, live_npu_enabled
from tests.sim.live_npu_arch import require_live_arch

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9362"
_WIDE = "Ascend910_9382"
_MX4 = MatrixKernelSpec(
    variant="mxfp4_gemm", m=16, n=1536, k=5120, layout_b="ND", transpose_b=True,
    dtype_a=D.FP4_E2M1, dtype_b=D.FP4_E2M1, compute_dtype=D.MXFP4,
    activation_scale_format=D.FP8_E8M0, weight_scale_format=D.FP8_E8M0,
)
_MX8 = replace(_MX4, variant="mxfp8_gemm", dtype_a=D.FP8_E4M3, dtype_b=D.FP8_E4M3, compute_dtype=D.MXFP8)


@cache
def _hardware(sku: str) -> ResolvedHardwareEnv:
    return resolve_hardware_env(sku)


def _op(
    desc: LeafKernelDescriptor, spec: LeafKernelSpec, impl: str, symbol: str,
    inputs: tuple[TensorPortContract, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "isolated"), ("isolated",), parse_kernel_family(desc.family_name), abi,
        (), (), spec, 0, EMPTY_SLOT, 0, "aclgraph_full", (), (), input_ports=inputs, output_ports=outputs,
    )


def _run(
    desc: LeafKernelDescriptor, op: PhysicalKernelOp, sku: str = _A5,
) -> tuple[LeafExecutionProgram, float]:
    hw = _hardware(sku)
    program = desc.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw, include_dispatch=False).start(engine, "isolated", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    return program, done.time * 1000


def _mx(spec: MatrixKernelSpec) -> tuple[LeafExecutionProgram, float]:
    return _run(MX_QUANT_MATRIX_DESCRIPTOR, _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, spec.variant, symbols.QuantMatmulV5))


def _stage(program: LeafExecutionProgram, name: str) -> LeafStageSpec:
    return next(stage for stage, _ in program.stage_runs() if stage.stage_id == name)


def _logical(program: LeafExecutionProgram, port: str) -> int:
    return sum(
        a.logical_bytes * count for stage, count in program.stage_runs() for a in stage.hbm_accesses
        if a.operand_port.present and a.operand_port.value.value == port
    )


@pytest.mark.tier0
@pytest.mark.parametrize("cores", [20, 24, 32, 36])
def test_cyclic_matrix_owners_match_direct_fractal_enumeration(cores: int) -> None:
    full = matrix_wave((16,), 4096, 16, 128, cores, 64, 1, a_bits=8, b_bits=8)
    assert full.waves == ceil(32 / cores)
    assert full.cube == full.output == full.operands == 32 / (min(32, cores) * full.waves)
    # Break both periods, use multiple banks, and leave two longer K lanes.
    for rows, cols, msd in [((0, 1, 67, 3105), 4777, False), ((3, 19, 131), 271, True)]:
        actual = matrix_wave(rows, cols, 64, 128, cores, 23, 3, a_bits=8, b_bits=4, msd=msd)
        work = [[0] * cores for _ in range(3)]
        jobs = 0
        for m in rows:
            for i in range(0, m, 64):
                h = 16 * ceil(min(64, m - i) * (2 if msd else 1) / 16)
                for j in range(0, cols, 128):
                    w = 16 * ceil(min(128, cols - j) / 16)
                    for depth in (8, 8, 7):
                        work[0][jobs % cores] += h * w * depth
                        work[1][jobs % cores] += (8 * h + 4 * w) * depth
                        work[2][jobs % cores] += h * w
                        jobs += 1
        expected = tuple(sum(x) / (min(cores, jobs) * max(x)) for x in work)
        assert actual.waves == ceil(jobs / cores)
        assert (actual.cube, actual.operands, actual.output) == pytest.approx(expected)
    with pytest.raises(ModelingError, match="matrix_wave_invalid_geometry"):
        matrix_wave((16,), 128, 16, 128, cores, 1, 2, a_bits=4, b_bits=4)


@pytest.mark.tier0
@pytest.mark.parametrize("sku", [_A3, _WIDE, _A5])
def test_dense_explicit_tiles_pay_for_last_wave_without_inventing_flops(sku: str) -> None:
    cores = _hardware(sku).microarch.value.aic_count
    spec = MatrixKernelSpec(m=32, n=4096, k=1024, layout_b="ND", tile_m=32, tile_n=128, tile_k=128)
    op = _op(MATRIX_DESCRIPTOR, spec, symbols.Matmul, symbols.Matmul)
    program, _ = _run(MATRIX_DESCRIPTOR, op, sku)
    assert program.total_work.total_aic_flops == 2 * 32 * 4096 * 1024
    cap, = _stage(program, "mmad").caps
    assert cap.max_rate == pytest.approx(32 / (cores * ceil(32 / cores)))
    assert program.shipping_tiling.value.split_k == 1


@pytest.mark.tier0
@pytest.mark.parametrize("bind_input", [False, True])
def test_named_dense_weight_replay_leaves_activation_cold(bind_input: bool) -> None:
    hw = _hardware(_A5)
    spec = MatrixKernelSpec(m=1, n=4096, k=4096, layout_b="ND", transpose_b=True)
    shape = spec.n, spec.k
    size = spec.n * spec.k * 2
    weight = TensorPortContract("weight", "ND", D.BF16, shape, shape, size, size,
                                producer_op_id="weight_buffer", producer_port_name="out")
    x = TensorPortContract("x", "ND", D.BF16, (1, spec.k), (1, spec.k), spec.k * 2, spec.k * 2)
    ports = (weight, x) if bind_input else (weight,)
    op = _op(MATRIX_DESCRIPTOR, spec, symbols.Matmul, symbols.Matmul, ports)
    cold, _ = _run(MATRIX_DESCRIPTOR, op)
    assert _logical(cold, "weight") == size
    assert _logical(cold, "x") > 0
    view = _l2_residency_view(hw, (0,), EMPTY_SLOT)
    backing = (0, "0:0:weight_buffer:out")
    _residency_access(view, *backing, size, sector_bytes=hw.microarch.value.l2_sector_bytes, pipe="mte2_aic")
    users = Counter({backing: 1})
    warm = _bind_l2_reads(op, cold, hw, Slot.of(view), users, {})
    assert users[backing] == 0
    assert cold.total_work.hbm_read_bytes - warm.total_work.hbm_read_bytes == size
    assert warm.total_work.hbm_read_bytes == spec.k * 2
    assert warm.total_work.mte2_aic_bytes == cold.total_work.mte2_aic_bytes


@pytest.mark.tier0
@pytest.mark.parametrize("ub", ["x", "weight", "scale_a", "scale_b"])
def test_mx_operand_residency_is_per_plane(ub: str) -> None:
    spec = replace(_MX8, m=16, n=128, k=256, tile_n=128)
    inputs = []
    for name, rows, width in (("x", 16, 256), ("weight", 128, 256), ("scale_a", 16, 8), ("scale_b", 128, 8)):
        shape = rows, width
        dtype = D.FP8_E8M0 if name.startswith("scale_") else D.FP8_E4M3
        inputs.append(TensorPortContract(name, "ND", dtype, shape, shape, rows * width, rows * width,
                                         onchip_ub_resident=name == ub))
    op = _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, spec.variant, symbols.QuantMatmulV5, tuple(inputs))
    program, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, op)
    for p in inputs:
        assert _logical(program, p.port_name) == (0 if p.port_name == ub else p.payload_bytes)
    assert program.total_work.mte1_bytes == (16 + 128) * (256 + 8)
    assert program.total_work.total_aic_flops == 2 * 16 * 128 * 256


@pytest.mark.tier0
@pytest.mark.parametrize(("m", "n"), [(8, 128), (8, 768), (32, 768)])
@pytest.mark.parametrize("ub", ["x", "weight", "both"])
def test_dense_bound_and_transfers_share_residency(m: int, n: int, ub: str) -> None:
    spec = MatrixKernelSpec(m=m, n=n, k=128, layout_b="ND", transpose_b=True)
    inputs = tuple(
        TensorPortContract(name, "ND", D.BF16, (rows, 128), (rows, 128), rows * 256, rows * 256,
                           onchip_ub_resident=ub in (name, LocalOperands.BOTH.value))
        for name, rows in (("weight", n), ("x", m))
    )
    op = _op(MATRIX_DESCRIPTOR, spec, symbols.Matmul, symbols.Matmul, inputs)
    resident, time = _run(MATRIX_DESCRIPTOR, op)
    reordered, _ = _run(MATRIX_DESCRIPTOR, replace(op, input_ports=inputs[::-1]))
    cold, _ = _run(MATRIX_DESCRIPTOR, replace(op, input_ports=tuple(replace(p, onchip_ub_resident=False) for p in inputs)))
    for p in inputs:
        expected = 0 if p.onchip_ub_resident else _logical(cold, p.port_name)
        assert _logical(resident, p.port_name) == _logical(reordered, p.port_name) == expected
    assert resident.lineage.theoretical_bound == reordered.lineage.theoretical_bound
    assert resident.lineage.theoretical_bound.l_star_us <= time
    assert resident.total_work.mte1_bytes == cold.total_work.mte1_bytes > 0
    assert resident.total_work.total_aic_flops == cold.total_work.total_aic_flops > 0
    if ub == LocalOperands.BOTH.value:
        assert resident.total_work.mte2_aic_bytes == resident.total_work.hbm_read_bytes == 0
        assert resident.memory_delta.l2_working_set_bytes == 0


@pytest.mark.tier0
@pytest.mark.parametrize("ub", ["weight", "antiquant_scale", "antiquant_offset", "bias"])
def test_weight_only_auxiliary_planes_keep_separate_residency(ub: str) -> None:
    spec = MatrixKernelSpec(m=32, n=128, k=256, dtype_b=D.INT4, layout_b="ND", transpose_b=True,
                            weight_scale_format=D.FP16, has_bias=True)
    planes = (
        ("bias", D.BF16, 256), ("antiquant_offset", D.FP16, 256),
        ("weight", D.INT4, 16384), ("antiquant_scale", D.FP16, 256),
    )
    inputs = tuple(
        TensorPortContract(name, "ND", dtype, (128, 256) if name == PhysicalPort.WEIGHT.value else (128,),
                           (128, 128) if name == PhysicalPort.WEIGHT.value else (128,), size, size, onchip_ub_resident=ub == name)
        for name, dtype, size in planes
    )
    op = _op(MATRIX_DESCRIPTOR, spec, symbols.WeightQuantBatchMatmulV2, symbols.WeightQuantBatchMatmulV2, inputs)
    program, _ = _run(MATRIX_DESCRIPTOR, op)
    for p in inputs:
        assert _logical(program, p.port_name) == (0 if p.onchip_ub_resident else p.payload_bytes)
    assert _logical(program, "x") == 32 * 256 * 2
    assert program.total_work.mte1_bytes == (32 + 128) * 256 * 2
    assert _stage(program, "decode_weight").work.total_aiv_ops > 0


@pytest.mark.tier0
@pytest.mark.parametrize("sku", [_A3, _WIDE, _A5])
@pytest.mark.parametrize(("n", "k"), [(1536, 5120), (4096, 4096)])
@pytest.mark.parametrize("pinned", [False, True])
def test_dense_k_stream_survives_m_fractals_and_l2_replays(sku: str, n: int, k: int, pinned: bool) -> None:
    tile = 128 if pinned else 0
    spec = MatrixKernelSpec(m=1, n=n, k=k, layout_b="ND", transpose_b=True, tile_m=tile, tile_n=tile, tile_k=tile)
    times = []
    hw = _hardware(sku)
    for m in (1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 384, 385, 512):
        op = _op(MATRIX_DESCRIPTOR, replace(spec, m=m), symbols.Matmul, symbols.Matmul)
        program, us = _run(MATRIX_DESCRIPTOR, op, sku)
        times.append(us)
        if pinned:
            buffer = program.double_buffer.value
            assert buffer.k_steps_per_tile == k // 128
            assert buffer.tile_waves == ceil(ceil(m / 128) * (n // 128) / hw.microarch.value.aic_count)
            assert _logical(program, "weight") == 2 * n * k * ceil(m / 128)
            # Bringing up another M tile cannot lend its spare port to
            # the first owner, even for asymmetric L0A/L0B rates.
            l0 = _stage(program, "load_l0")
            shared = hw.pipe_rate_contract("mte1").value.replay_rate / hw.microarch.value.aic_count
            owner_bytes = (min(ceil(m / 16) * 16, 128) + 128) * 128 * 2
            assert l0.work.mte1_bytes / l0.caps[0].max_rate >= owner_bytes * 1000 / shared * (1 - 1e-14)
            assert _logical(program, "x") == 2 * m * k * (n // 128)
            assert program.total_work.total_aic_flops == 2 * ceil(m / 16) * 16 * n * k
    assert times == pytest.approx(sorted(times), rel=1e-14, abs=0)


@pytest.mark.tier0
def test_mx_resident_bias_preserves_split_reduction() -> None:
    spec = replace(_MX4, has_bias=True)
    size = spec.n * 4
    bias = TensorPortContract("bias", "ND", D.FP32, (spec.n,), (spec.n,), size, size)
    op = _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, spec.variant, symbols.QuantMatmulV5, (bias,))
    cold, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, op)
    local, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, replace(op, input_ports=(replace(bias, onchip_ub_resident=True),)))
    assert _logical(cold, "bias") == size
    assert _logical(local, "bias") == 0
    assert cold.total_work.hbm_read_bytes - local.total_work.hbm_read_bytes == size
    assert cold.total_work.total_aiv_ops == local.total_work.total_aiv_ops > 0


@pytest.mark.tier0
def test_split_k_fills_spare_owners_and_preserves_atomic_and_workspace_paths() -> None:
    atomic, _ = _mx(_MX4)
    explicit, _ = _mx(replace(_MX4, tile_n=128))
    mixed, _ = _mx(replace(_MX4, has_bias=True))
    sk = _hardware(_A5).microarch.value.aic_count // 12
    assert atomic.shipping_tiling.value.split_k == mixed.shipping_tiling.value.split_k == sk > 1
    assert explicit.shipping_tiling.value.split_k == 1
    assert atomic.total_work.total_aic_flops == mixed.total_work.total_aic_flops == explicit.total_work.total_aic_flops
    assert atomic.total_work.total_aiv_ops == atomic.memory_delta.workspace_peak_bytes == 0
    assert _stage(atomic, "split_k_barrier").latency_ms > 0
    elements = _MX4.m * _MX4.n
    assert _stage(atomic, "fixpipe").hbm_accesses[0].logical_bytes == elements * 2 * sk
    assert mixed.memory_delta.workspace_peak_bytes == elements * 4 * sk
    assert _stage(mixed, "reload_partials").hbm_accesses[0].logical_bytes == elements * 4 * sk
    assert mixed.total_work.total_aiv_ops == elements * (sk - 1 + 1 + 1)
    dense = MatrixKernelSpec(m=32, n=1536, k=5120, layout_b="ND")
    large, _ = _run(MATRIX_DESCRIPTOR, _op(MATRIX_DESCRIPTOR, dense, symbols.Matmul, symbols.Matmul), _WIDE)
    assert large.shipping_tiling.value.split_k == 2
    assert large.shipping_tiling.value.active_cores == _hardware(_WIDE).microarch.value.aic_count


@pytest.mark.tier0
@pytest.mark.parametrize("n", (48, 80, 96, 112))
@pytest.mark.parametrize(
    "operand",
    (_MX8, _MX4, replace(_MX4, transpose_b=False)),
    ids=("paired-nd-mxfp8", "paired-nd-mxfp4", "fp4-k-outer-b"),
)
def test_mx_native_width_crops_short_projection_tail(operand: MatrixKernelSpec, n: int) -> None:
    """Gated DeltaNet projections have a short N strip with no explicit tiling."""
    spec = replace(operand, m=16, n=n, k=512)
    program, _ = _mx(spec)
    arch = _hardware(_A5).microarch.value
    # Template capacity is not issued work. The tail here contains whole
    # 16-column fractals, so neither MMAD nor the output includes padding.
    assert program.total_work.total_aic_flops == 2 * spec.m * n * spec.k
    assert program.emitted_ports[0].physical_bytes == spec.m * n * 2
    assert 0 < program.memory_delta.l0c_peak_bytes <= arch.l0c_bytes


@pytest.mark.tier0
def test_mx_tail_preserves_packed_rows_paired_scale_planes_and_issued_k() -> None:
    spec = replace(_MX4, m=3, n=65, k=65, tile_m=16, tile_n=128)
    x = TensorPortContract("x", "ND", D.FP4_E2M1, (3, 65), (3, 33), 99, 99)
    w = TensorPortContract("weight", "ND", D.FP4_E2M1, (65, 65), (65, 33), 2145, 2145)
    op = _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, "mxfp4_gemm", symbols.QuantMatmulV5, (x, w))
    program, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, op)
    assert (_logical(program, "x"), _logical(program, "weight")) == (3 * 33, 65 * 33)
    assert (_logical(program, "scale_a"), _logical(program, "scale_b")) == (3 * 4, 65 * 4)
    assert program.total_work.total_aic_flops == 2 * 16 * 80 * 128
    assert program.total_work.mte1_bytes == (16 + 80) * (64 + 4)
    assert program.memory_delta.l1_peak_bytes == (16 + 80) * (64 + 4)


@pytest.mark.tier0
@pytest.mark.parametrize(("spec", "row_bytes"), [(_MX4, 64), (_MX8, 128)])
def test_both_matrix_descriptors_account_for_native_scale_service_once(
    spec: MatrixKernelSpec, row_bytes: int,
) -> None:
    # Three real M rows and 65 K columns issue M16 and two scale pairs.
    shape = replace(spec, m=3, n=65, k=65, tile_m=16, tile_n=128, tile_k=128)
    dense = replace(shape, variant="dense_gemm")
    ordinary, _ = _run(MATRIX_DESCRIPTOR, _op(MATRIX_DESCRIPTOR, dense, symbols.Matmul, symbols.Matmul))
    quantized, _ = _mx(shape)
    hw = _hardware(_A5)
    arch = hw.microarch.value
    rates = dict(hw.rate_overlay.value.rates)
    data, scales = (16 + 80) * row_bytes, (16 + 80) * 4
    directions = row_bytes * (16 / rates["mte1_l0a"] + 80 / rates["mte1_l0b_transpose"])
    seconds = arch.aic_count * max(directions, data / rates["mte1"]) + scales / (64 * arch.clock_hz)
    for program in (ordinary, quantized):
        assert program.total_work.mte1_bytes == data + scales
        stage, = (s for s, _ in program.stage_runs() if s.work.mte1_bytes)
        rate, = (term.max_rate for term in stage.caps if term.pipe == TransferPipe.MTE1.value)
        assert stage.work.mte1_bytes / rate == pytest.approx(seconds * 1000)


@pytest.mark.tier0
def test_group_scale_offset_is_one_cell_per_bank_channel_and_group() -> None:
    spec = MatrixKernelSpec(
        m=4, n=64, k=288, layout_b="ND", dtype_a=D.INT8, dtype_b=D.INT4, compute_dtype=D.INT8,
        weight_scale_format=D.FP16, mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128)),
    )
    packed = ScalePlane("per_group_fp16", D.FP16, "scale_offset", (64, 3, 2), 64 * 3 * 4, 128)
    w = TensorPortContract("weight", "ND", D.INT4, (64, 288), (64, 144), 9216, 9216, packed)
    offset = TensorPortContract("weight_offset", "ND", D.FP16, (64, 3), (64, 3), 384, 384)
    op = _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, symbols.QuantMatmulV5, symbols.QuantMatmulV5, (w,))
    packed_program, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, op)
    assert _logical(packed_program, "scale_b") == 64 * 3 * 4
    plain = replace(w, scales=replace(packed, packing="", byte_count=384, shape=(64, 3)))
    separate, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, replace(op, input_ports=(plain, offset)))
    assert _logical(separate, "scale_b") == _logical(separate, "weight_offset") == 384
    with pytest.raises(ModelingError, match="matrix_offset_declared_twice"):
        _run(MX_QUANT_MATRIX_DESCRIPTOR, replace(op, input_ports=(w, offset)))
    with pytest.raises(ModelingError, match="matrix_offset_declared_twice"):
        _run(MX_QUANT_MATRIX_DESCRIPTOR, replace(op, input_ports=(w, replace(offset, onchip_ub_resident=True))))


@pytest.mark.tier0
def test_a8w4_moves_scale_through_paired_vector_and_keeps_cast_separate() -> None:
    spec = replace(_MX8, n=256, k=1024, tile_n=128, dtype_b=D.FP4_E2M1, layout_b="NZ")
    program, _ = _mx(spec)
    scales = spec.n * spec.k // 32
    assert _logical(program, "scale_b") == scales
    assert _stage(program, "gm_read").hbm_accesses[-1].copy_pipe == TransferPipe.MTE2_AIV.value
    assert sum(stage.work.total_aiv_ops * reps for stage, reps in program.stage_runs()
               if stage.stage_id.startswith("transpose_weight_scales")) == scales // 2
    assert sum(term.amount for term in program.total_work.extended if term.pipe == TransferPipe.MTE3_UB_L1.value) == spec.n * spec.k + scales


@pytest.mark.tier0
@pytest.mark.parametrize("spec", [_MX4, _MX8])
@pytest.mark.parametrize(("n", "k"), [(1536, 5120), (4096, 4096)])
def test_mx_decode_panel_search_and_repeated_wave_conservation(spec: MatrixKernelSpec, n: int, k: int) -> None:
    times = []
    arch = _hardware(_A5).microarch.value
    for m in [1, 2, 4, 8, *range(16, 257, 16), 4096]:
        program, us = _mx(replace(spec, m=m, n=n, k=k))
        times.append(us)
        assert program.memory_delta.l1_peak_bytes <= arch.l1_bytes
        assert program.memory_delta.l0a_peak_bytes <= arch.l0a_bytes
        assert program.memory_delta.l0b_peak_bytes <= arch.l0b_bytes
        assert program.memory_delta.l0c_peak_bytes <= arch.l0c_bytes
        assert sum(stage.work.total_aic_flops * reps for stage, reps in program.stage_runs()) == 2 * max(m, 16) * n * k
        assert sum(stage.work.mte1_bytes * reps for stage, reps in program.stage_runs()) == program.total_work.mte1_bytes
        assert len(list(program.stage_runs())) <= 24
    # Owner fractions use binary floating point. Equal physical paths
    # can differ by a few ulps after combining service rates.
    assert times == pytest.approx(sorted(times), rel=1e-14, abs=0)


@pytest.mark.tier0
@pytest.mark.parametrize("spec", [_MX4, _MX8])
@pytest.mark.parametrize(("n", "k"), [(1536, 5120), (4096, 4096)])
def test_mx_sector_and_wave_tails_cannot_accelerate_a_full_owner(spec: MatrixKernelSpec, n: int, k: int) -> None:
    # Neighboring strips change both the sector remainder and the ratio
    # of A and B traffic. Their busiest full-width owner is still present.
    times = [_mx(replace(spec, m=m, n=n, k=k))[1]
             for m in (127, 128, 129, 135, 136, 143, 144, 263, 264, 383, 384, 385, 400, 511, 512)]
    assert times == pytest.approx(sorted(times), rel=1e-14, abs=0)


@pytest.mark.tier0
def test_mx_core_partition_and_split_k_tail_use_the_longest_fractal_path() -> None:
    spec = replace(_MX8, m=16, n=256, k=321, split_k=4, tile_n=128, tile_k=64)
    op = _op(MX_QUANT_MATRIX_DESCRIPTOR, spec, "mxfp8_gemm", symbols.QuantMatmulV5)
    stream = StreamOverlapContract(0, "compute_main", aic_core_partition=(0, 2, 4, 6, 8, 10, 12, 14))
    program, _ = _run(MX_QUANT_MATRIX_DESCRIPTOR, replace(op, stream_overlap=Slot.of(stream)))
    assert _stage(program, "mmad").placement[0].units == stream.aic_core_partition
    assert program.total_work.total_aic_flops == 2 * spec.m * spec.n * 384
    cube_cap, = _stage(program, "mmad").caps
    assert cube_cap.max_rate == pytest.approx(8 / _hardware(_A5).microarch.value.aic_count * 6 / 8)
    assert program.double_buffer.value.k_steps_per_tile == 2


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned Ascend die")
def test_live_split_k_dense_and_native_mx_pair_planes() -> None:
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    sku = torch.npu.get_device_name(torch.npu.current_device())
    hw = resolve_hardware_env(sku)
    m, n, k = 16, 1536, 5120
    x = torch.ones((m, k), dtype=torch.bfloat16, device="npu")
    w = torch.ones((n, k), dtype=torch.bfloat16, device="npu")
    expected = torch.full((m, n), k, dtype=torch.bfloat16)
    torch.testing.assert_close(torch.mm(x, w.t()).cpu(), expected, rtol=0, atol=0)
    if hw.soc_arch == DeviceArch.A5.value:
        left, left_scale = npu.npu_dynamic_mx_quant(x, dst_type=npu.float4_e2m1fn_x2, round_mode="round")
        right, right_scale = npu.npu_dynamic_mx_quant(w, dst_type=npu.float4_e2m1fn_x2, round_mode="round")
        assert left_scale.numel() == m * k // 32 and right_scale.numel() == n * k // 32
        y = npu.npu_quant_matmul(
            left, right.t(), right_scale.transpose(0, 1), scale_dtype=npu.float8_e8m0fnu,
            pertoken_scale=left_scale, pertoken_scale_dtype=npu.float8_e8m0fnu, output_dtype=torch.bfloat16,
            x1_dtype=npu.float4_e2m1fn_x2, x2_dtype=npu.float4_e2m1fn_x2, group_sizes=[1, 1, 32],
        )
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)

def _port(name: str, width: int, dtype: D = D.FP8_E4M3, *, size: int = 0) -> TensorPortContract:
    return TensorPortContract(name, "ND", dtype, (width,), (width,), size or width, size or width)


def _qfa(
    sequences: tuple[tuple[int, int], ...], *, heads: int = 8, kv_heads: int = 1, width: int = 128,
    resident: bool = False, splits: int = 1,
) -> LeafExecutionProgram:
    tokens, longest = sum(q for q, _ in sequences), max(q for q, _ in sequences)
    layout, _ = qfa_query_scale(tokens, heads, kv_heads, width, longest)
    spec = AttentionKernelSpec(
        variant="gqa_mxfp8_qfa", phase="prefill" if longest > 1 else "decode", query_tokens=tokens,
        sequences=sequences, num_q_heads=heads, num_kv_heads=kv_heads, batch_size=len(sequences),
        head_dim=width, v_head_dim=width, kv_layout="PA_NZ", kv_dtype=D.FP8_E4M3,
        query_dtype=D.FP8_E4M3, fa_quant_mode="mxfp8_qfa",
        paged=Slot.of(PagedAttentionParams(page_size=512, kv_splits=splits)),
    )
    ports = (
        replace(_port("payload", tokens * heads * width), onchip_ub_resident=resident),
        _port("activation_scales", tokens * heads * 2 * ceil(width / 64), D.FP8_E8M0),
        _port("key", 512 * width), _port("value", 512 * width),
        _port("var", 512 * width // 32, D.UINT8), _port("v_descale", 512 * width // 32, D.FP8_E8M0),
        _port("block_table", 4, D.INT32),
    )
    op = _op(ATTENTION_LEAF_DESCRIPTOR, spec, "qfa_mxfp8_" + layout.lower(), symbols.QuantFlashAttn, ports)
    return _run(ATTENTION_LEAF_DESCRIPTOR, op)[0]


def _check_traffic(program: LeafExecutionProgram) -> None:
    accesses = [(access, count) for stage, count in program.stage_runs() for access in stage.hbm_accesses]
    for access, _ in accesses:
        assert 0 <= access.logical_bytes <= access.aligned_bytes == access.hit_bytes + access.miss_bytes
        assert access.dram_service_bytes >= 0
        if not access.miss_bytes:
            assert not access.dram_service_bytes
    assert sum(a.dram_service_bytes * n for a, n in accesses if a.direction == AccessDirection.READ.value) == pytest.approx(
        program.total_work.hbm_read_bytes)
    assert sum(a.dram_service_bytes * n for a, n in accesses if a.direction == AccessDirection.WRITE.value) == pytest.approx(
        program.total_work.hbm_write_bytes)
    assert sum(a.hit_bytes * n for a, n in accesses) == program.memory_delta.l2_hit_bytes


@pytest.mark.tier0
@pytest.mark.parametrize("length", [1, 31, 32, 33, 64, 65, 511, 512, 513, 1025])
def test_qfa_packet_stripes_and_scale_axes_match_direct_address_enumeration(length: int) -> None:
    program = _qfa(((1, length),))
    _check_traffic(program)
    assert _logical(program, "key") == _logical(program, "value") == length * 128
    assert _logical(program, "var") == length * 4
    assert _logical(program, "v_descale") == ceil(length / 64) * 2 * 128
    assert _logical(program, "block_table") == 4 * ceil(length / 512)
    arch = _hardware(_A5).microarch.value
    # Enumerate individual byte addresses in the three independent PA_NZ
    # views. Distinct pages occupy distinct sectors even for one token.
    data, ks, vs = set(), set(), set()
    for token in range(length):
        page, offset = divmod(token, 512)
        for d in range(128):
            data.add((page, (d // 32 * 512 + offset) * 32 + d % 32))
            ks.add((page, ((offset // 16 * 2 + d // 64) * 16 + offset % 16) * 2 + (d // 32) % 2))
            vs.add((page, ((d // 16 * 8 + offset // 64) * 16 + d % 16) * 2 + (offset // 32) % 2))
    for name, refs in (("key", data), ("value", data), ("var", ks), ("v_descale", vs)):
        amounts = [a for stage, _ in program.stage_runs() for a in stage.hbm_accesses
                   if a.operand_port.present and a.operand_port.value.value == name]
        sector, burst = arch.l2_sector_bytes, arch.hbm_burst_granule_bytes
        assert sum(a.aligned_bytes for a in amounts) == len({(p, b // sector) for p, b in refs}) * sector
        assert sum(a.dram_service_bytes for a in amounts) == len({(p, b // burst) for p, b in refs}) * burst
    qk_flops = 2 * 16 * ceil(length / 16) * 16 * 128
    pv_flops = 2 * 16 * ceil(length / 64) * 64 * 128
    assert program.total_work.total_aic_flops == qk_flops + pv_flops
    assert sum(s.work.total_aiv_ops * n for s, n in program.stage_runs()
               if s.stage_id.startswith("probability_mx_quant")) == 4 * 8 * length


@pytest.mark.tier0
def test_qfa_ping_pong_moves_an_entire_first_page_before_the_single_key_tail() -> None:
    full = _qfa(((1, 512),))
    tail = _qfa(((1, 513),))
    _check_traffic(tail)
    for name in ("key_load", "value_load", "qk", "pv", "probability_mx_quant", "probability_to_l1",
                 "online_softmax", "online_output"):
        a, b = _stage(full, name), _stage(tail, name)
        assert a.work == b.work
        assert a.hbm_accesses == b.hbm_accesses
    assert [a.logical_bytes for a in _stage(tail, "key_load_next").hbm_accesses] == [128, 4]
    assert [a.logical_bytes for a in _stage(tail, "value_load_next").hbm_accesses] == [128, 256]
    assert _stage(tail, "qk_next").work.mte1_bytes == 2 * 16 * 132
    assert _stage(tail, "pv_next").work.total_aic_flops == 2 * 16 * 64 * 128


@pytest.mark.tier0
def test_qfa_tnd_scale_reuse_and_query_residency_are_independent() -> None:
    program = _qfa(((16, 512),), width=96, resident=True)
    _check_traffic(program)
    assert not _logical(program, "payload")
    assert _logical(program, "activation_scales") == 16 * 8 * 4
    for name, expected in (("var", 512 * 4), ("v_descale", 16 * 96)):
        access, = (a for st, _ in program.stage_runs() for a in st.hbm_accesses
                   if a.operand_port.present and a.operand_port.value.value == name)
        assert access.logical_bytes == expected * 8
        assert access.hit_bytes == expected * 7
        assert access.miss_bytes == expected
    assert _stage(program, "qk").work.mte1_bytes == 8 * (16 + 512) * (128 + 4)
    assert _stage(program, "pv").work.mte1_bytes == 8 * (16 + 96) * (512 + 16)
    assert not any(ObservedStage.ANTIQUANT.value in st.stage_id for st, _ in program.stage_runs())


@pytest.mark.tier0
def test_qfa_ragged_split_uses_actual_host_cuts_and_reloads_both_q_planes() -> None:
    # The first core gets (512, 1), then the long row is cut over 19
    # owners (13 double and 6 single blocks), not 16 equal owners.
    program = _qfa(((1, 513), (1, 16384)))
    _check_traffic(program)
    assert len(_stage(program, "qk").placement[0].units) == 20
    assert _logical(program, "payload") == 20 * 8 * 128
    assert _logical(program, "activation_scales") == 20 * 8 * 4
    for name in ("flashdecode_partials_write", "flashdecode_partials_read"):
        assert _stage(program, name).hbm_accesses[0].logical_bytes == 19 * 8 * (128 * 4 + 64)
    assert _stage(program, "flashdecode_sync").latency_ms > 0
    assert _stage(program, "flashdecode_merge").work.total_aiv_ops == 19 * 8 * (2 * 128 + 5)


@pytest.mark.tier0
@pytest.mark.parametrize("heads", [4, 8, 16])
def test_qfa_explicit_splits_use_only_live_tiles_and_one_reduction(heads: int) -> None:
    p = _qfa(((1, 1025),), heads=heads, splits=8)
    _check_traffic(p)
    assert _logical(p, "activation_scales") == 3 * heads * 4
    assert len(_stage(p, "qk").placement[0].units) == 3
    assert _stage(p, "flashdecode_partials_write").hbm_accesses[0].logical_bytes == 3 * heads * (512 + 64)
    cap = next(c.max_rate for c in _stage(p, "qk").caps if c.pipe == TransferPipe.AIC.value)
    assert cap == pytest.approx((512 + 512 + 16) / (512 * _hardware(_A5).microarch.value.aic_count))


@pytest.mark.tier0
@pytest.mark.parametrize("cores", [20, 24, 32, 36])
def test_head_shard_grid_respects_the_last_integer_wave(cores: int) -> None:
    schedule = fia_schedule(((cores + 1, (FiaSpan(1, 0, 513),)),), owners=cores, s2=512, page=128,
                            reduction=64, core_blocks=(), split_limit=1)
    assert schedule.depth == 4 and schedule.page_depth == 10
    assert schedule.qk_lanes == schedule.pv_lanes == schedule.kv_lanes == (cores + 1) / 2
    assert schedule.score_lanes == (cores + 1) / 2  # Odd M issues work on just one vector sub-block.
    assert schedule.partial_rows == 0


@pytest.mark.tier0
def test_antiquant_short_page_never_charges_unused_scale_tail() -> None:
    spec = AttentionKernelSpec(
        sequences=((1, 33),), kv_layout="PA_BSND", kv_dtype=D.MXFP8, num_q_heads=4,
        head_dim=256, v_head_dim=256, paged=Slot.of(PagedAttentionParams(page_size=512)),
    )
    op = _op(ATTENTION_LEAF_DESCRIPTOR, spec, "fused_infer_attention_score", symbols.FusedInferAttentionScore)
    program, _ = _run(ATTENTION_LEAF_DESCRIPTOR, op)
    _check_traffic(program)
    assert _stage(program, "key_scale_load").hbm_accesses[0].logical_bytes == 33 * 8
    assert _stage(program, "key_scale_load").hbm_accesses[0].dram_service_bytes == 512
    assert _stage(program, "key_antiquant").work.total_aiv_ops == 33 * (3 * 256 + 3 * 8)
    with pytest.raises(ModelingError, match="requires_arch35"):
        ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, _hardware(_A3))


@pytest.mark.tier0
def test_mla_short_mx_page_is_not_spread_across_the_full_pages() -> None:
    def run(length: int) -> tuple[LeafExecutionProgram, float]:
        spec = AttentionKernelSpec(
            variant="mla_decode", sequences=((1, length),), num_q_heads=8, kv_layout="PA_BSND",
            kv_dtype=D.MXFP8, mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(page_size=128)),
        )
        return _run(MLA_DESCRIPTOR, _op(MLA_DESCRIPTOR, spec, "mla_decode", symbols.FusedInferAttentionScore))

    full, before = run(128)
    tail, after = run(129)
    assert before < after
    _check_traffic(tail)
    assert _stage(tail, "attention_mx_load").hbm_accesses == _stage(full, "attention_mx_load").hbm_accesses
    assert _stage(tail, "attention_qk").work == _stage(full, "attention_qk").work
    assert [a.logical_bytes for a in _stage(tail, "attention_mx_load_1").hbm_accesses] == [576, 18]
    assert _stage(tail, "attention_qk_1").work.mte1_bytes == 2 * 16 * 576 * 2
    assert _stage(tail, "attention_mx_antiquant_1").work.total_aiv_ops == 3 * (576 + 18)
    assert _stage(tail, "attention_pv_1").work.total_aic_flops == 2 * 16 * 16 * 512


@pytest.mark.tier0
@pytest.mark.parametrize("is_paged", [False, True])
@pytest.mark.parametrize("dtype", [D.MXFP8, D.FP8_E4M3])
def test_shared_latent_mx_scale_reads_and_split_kv_workspace(is_paged: bool, dtype: D) -> None:
    spec = AttentionKernelSpec(
        variant="paged_mla" if is_paged else "mla_decode", sequences=((1, 129),), num_q_heads=8,
        kv_layout="PA_BSND", kv_dtype=dtype, mla=Slot.of(MlaParams(512)),
        paged=Slot.of(PagedAttentionParams(page_size=128, kv_splits=2)),
    )
    desc = PAGED_MLA_LEAF if is_paged else MLA_DESCRIPTOR
    inputs = (
        _port("query", 8 * 576, D.BF16, size=8 * 576 * 2), _port("kv_cache", 129 * 576),
        _port("kv_scale", 256 * 18, D.FP8_E8M0), _port("block_table", 2, D.INT32, size=8),
    )
    op = _op(desc, spec, "paged_mla_attention" if is_paged else "mla_decode", symbols.FusedInferAttentionScore, inputs)
    program, _ = _run(desc, op)
    _check_traffic(program)
    assert _logical(program, "kv_cache") == 129 * 576
    assert _logical(program, "kv_scale") == 129 * 18
    assert _logical(program, "query") == 2 * 8 * 576 * 2
    assert _logical(program, "block_table") == 2 * 4
    dq = _stage(program, "fetch" if is_paged else "attention_mx_antiquant")
    assert dq.work.total_aiv_ops == 3 * 129 * (576 + 18)
    assert len(next(p.units for p in dq.placement if p.pipe == TransferPipe.AIV.value)) == 4
    hw = _hardware(_A5)
    vector_rate = dict(hw.rate_overlay.value.rates)["vector"] / hw.microarch.value.aiv_count / 1000
    assert next(c.max_rate for c in dq.caps if c.pipe == TransferPipe.AIV.value) == pytest.approx(vector_rate * 2 * 129 / 128)
    publish = _stage(program, "publish_kv") if is_paged else dq
    assert publish.work.mte3_bytes == 129 * 576 * 2
    assert program.memory_delta.workspace_peak_bytes == 2 * 8 * (512 + (2 if is_paged else 16)) * 4
    assert program.total_work.total_aic_flops == 2 * 16 * 144 * (576 + 512)
    assert _stage(program, "split_merge" if is_paged else "attention_fd_reduce").work.total_aiv_ops > 0


@pytest.mark.tier0
def test_paged_mx_source_split_core_uses_host_owners_but_respects_a_pinned_single_shard() -> None:
    spec = AttentionKernelSpec(
        variant="paged_mla", sequences=((1, 4096),), num_q_heads=8, kv_layout="PA_BSND",
        kv_dtype=D.MXFP8, mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(page_size=128)),
    )
    op = _op(PAGED_MLA_LEAF, spec, "paged_mla_attention", symbols.FusedInferAttentionScore)
    pinned, single = _run(PAGED_MLA_LEAF, op)
    host = replace(spec, paged=Slot.of(replace(spec.paged.value, source_split_core=True)))
    split, parallel = _run(PAGED_MLA_LEAF, replace(op, spec=host))
    _check_traffic(split)
    assert len(_stage(pinned, "qk").placement[0].units) == 1
    owners = min(4096 // 128, _hardware(_A5).microarch.value.aic_count)
    assert len(_stage(split, "qk").placement[0].units) == owners
    assert pinned.total_work.total_aic_flops == split.total_work.total_aic_flops
    assert split.memory_delta.workspace_peak_bytes == owners * 8 * (512 + 2) * 4
    assert parallel < single


@pytest.mark.tier0
def test_static_fp8_mla_and_paged_qfa_have_distinct_cache_contracts() -> None:
    spec = AttentionKernelSpec(
        variant="paged_mla", sequences=((1, 512),), num_q_heads=4, kv_dtype=D.FP8_E4M3,
        mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(page_size=512)),
    )
    inputs = (_port("kv_cache", 512 * 576), _port("kv_scale", 2, D.FP32, size=8))
    plain, _ = _run(PAGED_MLA_LEAF, _op(
        PAGED_MLA_LEAF, spec, "paged_mla_attention", symbols.FusedInferAttentionScore, inputs,
    ))
    assert _logical(plain, "kv_scale") == 8
    assert _logical(plain, "kv_cache") == 512 * 576
    qfa_spec = replace(spec, kv_layout="PA_NZ", fa_quant_mode="mxfp8_qfa", query_dtype=D.FP8_E4M3)
    ports = (_port("key", 512 * 576), _port("value", 512 * 512),
             _port("k_descale", 512 * 18, D.FP8_E8M0), _port("v_descale", 512 * 16, D.FP8_E8M0))
    qfa, _ = _run(PAGED_MLA_LEAF, _op(PAGED_MLA_LEAF, qfa_spec, "paged_mla_qfa", symbols.QuantFlashAttn, ports))
    assert _logical(qfa, "k_descale") == 512 * 18 and _logical(qfa, "v_descale") == 512 * 16
    assert _logical(qfa, "value") == 512 * 512
    assert _stage(qfa, "probability_mx_quant").work.total_aiv_ops == 4 * 4 * 512
    _check_traffic(qfa)


@pytest.mark.tier0
def test_scatter_writes_only_owned_payloads_and_no_static_v_scale() -> None:
    spec = CacheCommitKernelSpec(
        tokens=1, row_bytes=256, cache_layout="C8_MXFP", source_dtype=D.FP8_E4M3, cache_dtype=D.FP8_E4M3,
    )
    inputs = (_port("key", 128), _port("value", 128), _port("key_cache", 512 * 128),
              _port("value_cache", 512 * 128), _port("slot_mapping", 1, D.INT32, size=4))
    op = _op(SPARSE_INDEXER_LEAF, spec, SCATTER_PA_KV_CACHE, symbols.ScatterPaKvCache, inputs)
    program, _ = _run(SPARSE_INDEXER_LEAF, op)
    _check_traffic(program)
    transfers = _stage(program, "store_index_cache").hbm_accesses
    assert [t.operand_port.value.value for t in transfers] == [PhysicalPort.KEY_CACHE.value, PhysicalPort.VALUE_CACHE.value]
    assert [t.logical_bytes for t in transfers] == [128, 128]
    assert program.total_work.hbm_write_bytes == 2 * _hardware(_A5).microarch.value.hbm_burst_granule_bytes
    assert not program.total_work.total_aiv_ops


@pytest.mark.tier0
def test_cache_quantization_distinguishes_coefficients_from_dynamic_outputs() -> None:
    inputs = tuple(_port(n, d, D.BF16, size=2 * d) for n, d in (
        ("kv", 576), ("gamma", 512), ("cos", 64), ("sin", 64), ("slots", 2), ("kr_cache", 64), ("latent_cache", 512),
    ))
    spec = CacheCommitKernelSpec(
        variant="mla_latent_cache_store", tokens=1, row_bytes=576, cache_dtype=D.FP8_E4M3,
    )
    symbol = symbols.KvRmsNormRopeCacheV2
    coeffs = (_port("k_rope_scale", 1, D.FP32, size=4), _port("c_kv_scale", 1, D.FP32, size=4))
    outputs = (*inputs[-2:], _port("kv_scale", 18, D.FP8_E8M0))
    op = _op(ATTENTION_LEAF_DESCRIPTOR, spec, symbol, symbol, (*inputs, *coeffs), outputs[:2])
    plain, _ = _run(ATTENTION_LEAF_DESCRIPTOR, op)
    assert _logical(plain, "c_kv_scale") == 4 and _logical(plain, "k_rope_scale") == 4
    assert _stage(plain, "quantize_cache").work.total_aiv_ops == 2 * 576
    assert len(_stage(plain, "write_slots").hbm_accesses) == 2
    mx = replace(spec, cache_dtype=D.MXFP8, scale_plane="e8m0_block1x32", scale_bytes_per_token=18)
    block, _ = _run(ATTENTION_LEAF_DESCRIPTOR, replace(op, spec=mx, input_ports=inputs, output_ports=outputs))
    _check_traffic(block)
    assert _logical(block, "kv_scale") == 18 and _logical(block, "latent_cache") == 512
    assert _stage(block, "quantize_cache").work.total_aiv_ops == 4 * 576
    with pytest.raises(ModelingError, match="scale_extent_mismatch"):
        ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(replace(op, spec=replace(mx, scale_bytes_per_token=16)), _hardware(_A5))


@pytest.mark.tier0
def test_mla_decode_mx_emits_scales_for_both_aligned_operands() -> None:
    hw = _hardware(_A5)
    stage = mla_decode_matrix("qk", 5, 65, 65, "mxfp8", hw, (0,))
    assert stage.work.total_aic_flops == 2 * 16 * 80 * 128
    assert stage.work.mte1_bytes == (16 + 80) * (128 + 4)
    fp4 = mla_decode_matrix("pv", 5, 65, 65, "mxfp4", hw, (0,))
    assert fp4.work.total_aic_flops == stage.work.total_aic_flops
    assert fp4.work.mte1_bytes == (16 + 80) * (64 + 4)


@pytest.mark.tier0
def test_mx_weight_prolog_preserves_fp32_per_tile_cache_and_separate_rope() -> None:
    spec = AttentionKernelSpec(
        variant="mla_prolog", num_q_heads=128, query_dtype=D.FP8_E4M3,
        prolog=Slot.of(MlaPrologParams(7168, 1536, 512, 128, 64, weight_quant_mode=3, kv_cache_quant_mode=3)),
    )
    outputs = (_port("kv_cache_out", 512), _port("kr_cache_out", 64, D.BF16, size=128),
               _port("kv_cache_scale", 4, D.FP32, size=16))
    op = _op(MLA_PROLOG_LEAF, spec, symbols.MlaPrologV3, symbols.MlaPrologV3, outputs=outputs)
    program, _ = _run(MLA_PROLOG_LEAF, op)
    assert _logical(program, "kv_cache_out") == 512
    assert _logical(program, "kr_cache_out") == 128
    assert _logical(program, "kv_cache_scale") == 4 * 4
    # The first CQ owner has M16, 64 output channels, and K=7168.
    assert _stage(program, "mm1_cq_mte1:0").work.mte1_bytes == (16 + 64) * (7168 + 7168 // 32)


@pytest.mark.live_npu
@pytest.mark.case_timeout(80)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned Ascend 950")
def test_live_quant_flash_attn_dynamic_qk_and_static_v_scale_planes() -> None:
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    require_live_arch(torch.npu.get_device_name(torch.npu.current_device()), "A5")
    from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

    heads, width, page = 8, 128, 512
    q = torch.ones((1, heads, width), dtype=torch.bfloat16, device="npu")
    k = torch.ones((page, 1, width), dtype=torch.bfloat16, device="npu")
    qq, qs = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
    kk, ks = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    scale = torch.ones((width,), device="npu", dtype=torch.float32)
    vv = torch_npu.npu_quantize(k.reshape(page, width), scale, None, torch.float8_e4m3fn, -1, False)
    key = kk.view(torch.uint8).view(1, 1, page, width // 32, 32).transpose(2, 3).contiguous()
    value = vv.view(torch.uint8).view(1, 1, page, width // 32, 32).transpose(2, 3).contiguous()
    kscale = ks.view(torch.uint8).reshape(1, 1, page // 16, 16, width // 64, 2).transpose(3, 4).contiguous()
    vscale = torch.full((1, 1, width // 16, page // 64, 16, 2), 127, dtype=torch.uint8, device="npu")
    assert kscale.numel() == vscale.numel() == 512 * 128 // 32
    cu = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    used = torch.tensor([page], dtype=torch.int32, device="npu")
    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    metadata = quant_flash_attn_metadata(
        heads, 1, width, 1, cu_seqlens_q=cu, cu_seqlens_kv=None, seqused_q=None, seqused_kv=used,
        max_seqlen_q=1, max_seqlen_kv=-1, mask_mode=0, win_left=-1, win_right=-1,
        layout_q="TND", layout_q_descale="N2TGD", layout_kv="PA_NZ", layout_out="TND",
    )
    output = quant_flash_attn(
        qq, key.view(torch.float8_e4m3fn), value.view(torch.float8_e4m3fn),
        qs.view(torch.float8_e8m0fnu).reshape(1, 1, heads, width // 64, 2),
        kscale.view(torch.float8_e8m0fnu), vscale.view(torch.float8_e8m0fnu), 1,
        block_table=table, p_scale=None, cu_seqlens_q=cu, cu_seqlens_kv=None, seqused_q=None,
        seqused_kv=used, sinks=None, attn_mask=None, metadata=metadata, softmax_scale=width ** -0.5,
        mask_mode=0, win_left=-1, win_right=-1, max_seqlen_q=1, max_seqlen_kv=-1,
        layout_q="TND", layout_q_descale="N2TGD", layout_kv="PA_NZ", layout_out="TND", return_softmax_lse=False,
    )
    actual = output[0] if isinstance(output, tuple) else output
    torch.testing.assert_close(actual.cpu().float().view_as(q.cpu()), q.cpu().float(), atol=0.01, rtol=0)


def _tensor(name: str, shape: tuple[int, ...], dtype: D = D.BF16) -> TensorPortContract:
    size = ceil(prod(shape) * dtype_bytes(dtype))
    return TensorPortContract(name, "ND", dtype, shape, shape, size, size)


def _compress(
    spans: tuple[tuple[int, int], ...], ratio: int, expansion: int, state: int,
) -> LeafExecutionProgram:
    tokens, batch = sum(q for q, _ in spans), len(spans)
    width, hidden = 512, 4096
    spec = SparseIndexerKernelSpec(
        variant="dsa_indexer_prolog", batch_size=batch, query_tokens=tokens, scanned_rows=hidden,
        index_heads=expansion, index_dim=width, compress_ratio=ratio, request_spans=spans,
        query_dtype=D.BF16, cache_dtype=D.BF16, output_dtype=D.BF16,
    )
    weights = expansion * width, hidden
    inputs = (
        _tensor("x", (tokens, hidden)), _tensor("w_kv", weights), _tensor("w_gate", weights),
        _tensor("state_cache", (state, 2 * expansion * width), D.FP32), _tensor("ape", (ratio, expansion * width), D.FP32),
        _tensor("norm_weight", (width,), D.FP32), _tensor("start_pos", (batch,), D.INT32),
        _tensor("cu_seqlens", (batch + 1,), D.INT32), _tensor("state_block_table", (batch, ceil(state / 128)), D.INT32),
    )
    outputs = (_tensor("cmp_kv", (tokens, width)),)
    op = _op(SPARSE_INDEXER_LEAF, spec, symbols.Compressor, symbols.Compressor, inputs, outputs)
    return _run(SPARSE_INDEXER_LEAF, op)[0]


@pytest.mark.tier0
@pytest.mark.parametrize(("spans", "ratio", "expansion", "completed", "history"), [
    (((1, 1),), 4, 2, 0, 0),
    (((1, 4),), 4, 2, 1, 3),
    (((1, 5),), 4, 2, 0, 0),
    (((1, 8),), 4, 2, 1, 7),
    (((5, 8),), 4, 2, 2, 6),
    (((9, 12),), 4, 2, 3, 6),
    (((1, 8), (2, 4), (2, 6)), 4, 2, 2, 9),
    (((1, 127), (1, 128), (1, 256)), 128, 1, 2, 254),
])
def test_compressor_counts_only_completed_blocks_and_consumed_history(
    spans: tuple[tuple[int, int], ...], ratio: int, expansion: int, completed: int, history: int,
) -> None:
    tokens, width = sum(q for q, _ in spans), 512
    program = _compress(spans, ratio, expansion, 1024)
    _check_traffic(program)
    assert program.total_work == _compress(spans, ratio, expansion, 65536).total_work
    assert program.useful_flops.value == ((D.BF16, 4 * tokens * 4096 * expansion * width),)
    ring = _stage(program, "compressor_ring_pool")
    state = [a for a in ring.hbm_accesses if a.operand_port.present and a.operand_port.value.value == ObservedPort.STATE_CACHE.value]
    assert sum(a.logical_bytes for a in state if a.direction == AccessDirection.READ.value) == history * width * 2 * 4
    assert sum(a.logical_bytes for a in state if a.direction == AccessDirection.WRITE.value) == tokens * width * expansion * 2 * 4
    assert _logical(program, "cmp_kv") == completed * width * 2
    assert _logical(program, "norm_weight") == completed * width * 4
    assert sum(a.miss_bytes for s in program.stages for a in s.hbm_accesses
               if a.operand_port.present and a.operand_port.value.value == ObservedPort.NORM_WEIGHT.value) == bool(completed) * width * 4
    assert ring.work.total_aiv_ops >= tokens * expansion * width + completed * width * (7 * ratio * expansion - 3)
    assert bool(completed) == any(stage.stage_id == ObservedStage.COMPRESSOR_NORM_ROPE.value for stage in program.stages)


@pytest.mark.tier0
def test_compressor_history_matches_distinct_reads_of_each_half() -> None:
    for start in range(16):
        for q in range(1, 15):
            spans = ((q, start + q),)
            window = compression_window(
                tokens=q, ratio=4, expansion=2, page=8, batch=1, spans=spans, declared=0, history=EMPTY_SLOT,
            )
            blocks = [i + 1 for i in range(start, start + q) if (i + 1) % 4 == 0]
            left = {i for end in blocks for i in range(max(0, end - 8), end - 4) if i < start}
            right = {i for end in blocks for i in range(end - 4, end) if i < start}
            pages = {i // 8 for i in left | right | set(range(start, start + q))}
            assert (window.completed, window.history, window.pages) == (len(blocks), len(left) + len(right), len(pages))
    with pytest.raises(ValueError, match="compressor_request_span_mismatch"):
        compression_window(tokens=2, ratio=4, expansion=2, page=8, batch=1, spans=((2, 1),), declared=0, history=EMPTY_SLOT)


@pytest.mark.tier0
@pytest.mark.parametrize("sku", [_A3, _A5])
def test_key_pool_only_completes_groups_with_a_full_position_history(sku: str) -> None:
    spec = SparseIndexerKernelSpec(
        variant="dsa_indexer_prolog", query_tokens=5, scanned_rows=128, index_dim=128,
        request_spans=((1, 4), (4, 7)), compress_ratio=4,
    )
    inputs = (
        _tensor("x", (5, 128)), _tensor("state", (2, 4, 256), D.FP32),
        _tensor("key_weight", (128, 128)), _tensor("gate_weight", (128, 128)), _tensor("ape", (4, 128), D.FP32),
    )
    op = _op(SPARSE_INDEXER_LEAF, spec, symbols.KeyPool, symbols.KeyPool, inputs, (_tensor("output", (5, 128)),))
    program, _ = _run(SPARSE_INDEXER_LEAF, op, sku)
    _check_traffic(program)
    assert program.total_work.total_aic_flops == 4 * 16 * 128 * 128
    assert program.useful_flops.value == ((D.BF16, 4 * 5 * 128 * 128),)
    assert program.total_work.total_aiv_ops == 5 * (7 * 128 + 2) + 2 * 128 * (8 * 4 - 3)
    assert _logical(program, "state") == (3 + 3 + 1 + 4) * 256 * 4
    assert _logical(program, "output") == 2 * 128 * 2
    assert _logical(program, "ape") == 2 * 4 * 128 * 4
    with pytest.raises(ValueError, match="key_pool_state_geometry_mismatch"):
        SPARSE_INDEXER_LEAF.kernel.build_program(replace(op, spec=replace(spec, compress_ratio=8)), _hardware(sku))


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "dtype", "scale", "physical"), [
    (_A3, D.INT8, D.FP16, 256), (_A5, D.FP8_E4M3, D.FP32, 257),
])
def test_pool_scale_planes_are_read_once_and_dummy_pool_cannot_win(
    sku: str, dtype: D, scale: D, physical: int,
) -> None:
    pool = PoolIndexerParams(3, 3, (256,), 32, True, 131, False)
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=3, query_tokens=3, scanned_rows=128, index_heads=32,
        index_dim=128, compress_ratio=4, request_spans=((1, 512), (1, 512), (1, 0)), query_dtype=dtype,
        cache_dtype=dtype, pool_indexer=Slot.of(pool), topk_items=32, fused_topk=True,
    )
    width = int(dtype_bytes(scale))
    q, k = _tensor("q", (3, 32, 128), dtype), _tensor("k", (2, 128, 1, 128), dtype)
    aux = (_tensor("q_descale", (3, 32), scale), _tensor("k_descale", (physical,), scale))
    operands = (q, k, _tensor("weights", (3, 32)))
    op = _op(SPARSE_INDEXER_LEAF, spec, symbols.PoolKeyIndexer, symbols.PoolKeyIndexer,
             operands + aux, (_tensor("output", (3, 131), D.INT32),))
    program, _ = _run(SPARSE_INDEXER_LEAF, op, sku)
    _check_traffic(program)
    assert _logical(program, "q_descale") == 3 * 32 * width
    assert _logical(program, "k_descale") == physical * width
    assert _logical(program, "output") == 3 * 131 * 4
    assert program.total_work.mte1_bytes > 0
    assert program.useful_flops.value == ((dtype.value, 2 * 256 * 32 * 128),)
    assert len(_stage(program, "pool_radix_topk").placement[0].units) == 2
    # The bound plane is an alias. UB residency removes its DMA, never its multiply.
    bound = replace(q, scales=ScalePlane("per_head_fp32", scale, "ND", (3, 32), 3 * 32 * width, 0, "q_descale"))
    aliased = replace(op, input_ports=(bound, k, operands[2], *aux))
    assert _run(SPARSE_INDEXER_LEAF, aliased, sku)[0].total_work == program.total_work
    resident = replace(op, input_ports=operands + tuple(replace(p, onchip_ub_resident=True) for p in aux))
    local, _ = _run(SPARSE_INDEXER_LEAF, resident, sku)
    assert local.total_work.total_aiv_ops == program.total_work.total_aiv_ops
    assert local.total_work.hbm_read_bytes < program.total_work.hbm_read_bytes


@pytest.mark.tier0
@pytest.mark.parametrize(("packed", "queries"), [(False, 1), (True, 32), (False, 32)])
def test_triton_pool_score_consumes_one_reduced_query_and_skips_topk(packed: bool, queries: int) -> None:
    rows, cols, dim = queries, 257, 128
    spec = SparseIndexerKernelSpec(
        query_tokens=rows, scanned_rows=cols, index_heads=32, index_dim=dim, cache_dtype=D.BF16,
        compress_ratio=4, request_spans=((rows, 516),), causal=False, page_size=128,
    )
    impl = "_glm5_next_lightning_indexer_score_kernel"
    inputs: tuple[TensorPortContract, ...] = (
        _tensor("qbar", (rows, dim), D.FP32), _tensor("cache", (1, cols, 1, dim) if packed else (3, 128, 1, dim)),
        _tensor("query_ends", (1,), D.INT32), _tensor("pool_lens", (1,), D.INT32), _tensor("positions", (rows,), D.INT64),
    )
    # The host passes the original page table even for PACKED_CACHE.
    inputs += (_tensor("block_table", (1, 3), D.INT32),)
    op = _op(SPARSE_INDEXER_LEAF, spec, impl, impl, inputs, (_tensor("output", (rows, cols), D.FP32),))
    program, _ = _run(SPARSE_INDEXER_LEAF, op)
    _check_traffic(program)
    assert [s.stage_id for s, _ in program.stage_runs()] == [ObservedStage.SCORE_POOLED_KEYS.value, ObservedStage.STORE_POOL_SCORES.value]
    assert program.total_work.total_aic_flops == program.total_work.mte1_bytes == 0
    assert program.total_work.total_aiv_ops >= rows * 2 * 128 * (2 * dim - 1)
    assert _logical(program, "qbar") == rows * dim * 4 * (1 if rows >= 32 else 3)
    assert _logical(program, "cache") == rows * 129 * dim * 2
    assert _logical(program, "block_table") == (0 if packed else rows * 129 * 4)
    assert _logical(program, "output") == rows * cols * 4
    no_table = replace(op, input_ports=inputs[:-1])
    if packed:
        assert _run(SPARSE_INDEXER_LEAF, no_table)[0].total_work == program.total_work
    else:
        with pytest.raises(ValueError, match="triton_pool_score_cache_layout"):
            _run(SPARSE_INDEXER_LEAF, no_table)


@pytest.mark.tier0
def test_triton_pool_score_address_width_and_required_ports() -> None:
    # Exactly 2^31 elements have last offset INT32_MAX. One more page
    # switches to the int64 base path, loading one scalar page ID per tile.
    spec = SparseIndexerKernelSpec(scanned_rows=257, cache_dtype=D.BF16, request_spans=((1, 129),))
    impl = "_glm5_next_lightning_indexer_score_kernel"
    inputs = (
        _tensor("qbar", (1, 128), D.FP32), _tensor("query_ends", (1,), D.INT32),
        _tensor("pool_lens", (1,), D.INT32), _tensor("positions", (1,), D.INT64),
        _tensor("block_table", (1, 3), D.INT32),
    )
    op = _op(SPARSE_INDEXER_LEAF, spec, impl, impl, inputs, (_tensor("output", (1, 257), D.FP32),))
    with pytest.raises(ValueError, match="triton_pool_score_input_contract"):
        _run(SPARSE_INDEXER_LEAF, op)
    for extra, entries in ((0, 129), (1, 2)):
        cache = _tensor("cache", ((1 << 17) + extra, 128, 1, 128))
        bound = replace(op, input_ports=(*inputs, cache))
        program, _ = _run(SPARSE_INDEXER_LEAF, bound)
        assert _logical(program, "block_table") == entries * 4
        assert _logical(program, "cache") == 129 * 128 * 2
        with pytest.raises(ValueError, match="triton_pool_score_requires_fp32_output"):
            _run(SPARSE_INDEXER_LEAF, replace(bound, output_ports=()))


@pytest.mark.tier0
@pytest.mark.parametrize("route", ["plain", "producer", "filtered"])
def test_packed_indexer_routes_preserve_pairs_and_candidate_traffic(route: str) -> None:
    rows, queries, heads = 16384, 6, 32
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=1, query_tokens=queries, scanned_rows=rows,
        index_heads=heads, index_dim=128, query_dtype=D.MXFP4, cache_dtype=D.MXFP4, page_size=128,
        topk_items=512, request_spans=((queries, rows + queries),), fused_topk=True, layout_key="PA_BBND",
        head_weight_dtype=D.FP32,
    )
    inputs = (_tensor("q", (queries * heads, 128), D.FP4_E2M1),
              _tensor("index_scales", (queries * heads, 4), D.FP8_E8M0), _tensor("w", (queries, heads), D.FP32))
    outputs = (_tensor("sparse_indices", (queries, 512), D.INT32),)
    candidate = (_tensor("candidate_block_indices", (queries, 1, 2048), D.INT32),
                 _tensor("candidate_block_length", (queries, 1), D.INT32))
    if route == "filtered":
        impl = PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER
        inputs += (_tensor("folded_cache", (2049, 1, 544), D.UINT8), *candidate)
    else:
        impl = PACKAGED_QUANT_LIGHTNING_INDEXER
        inputs += (_tensor("k", (rows + queries, 128), D.FP4_E2M1), _tensor("k_descale", (rows + queries, 4), D.FP8_E8M0))
        if route == "producer":
            outputs += candidate
    op = _op(SPARSE_INDEXER_LEAF, spec, impl, impl, inputs, outputs)
    program, _ = _run(SPARSE_INDEXER_LEAF, op)
    _check_traffic(program)
    assert program.useful_flops.value == ((D.MXFP4, 2 * queries * rows * heads * 128),)
    if route == "plain":
        assert _stage(program, "quant_score_select").work.total_aic_flops > 0
        return
    assert _stage(program, "packed_score").work.fixpipe_bytes == queries * rows * heads * 2
    assert _stage(program, "packed_radix_select").work.total_aiv_ops > 0
    assert _logical(program, "candidate_block_indices") == queries * 2048 * 4
    assert _logical(program, "candidate_block_length") == queries * 4
    assert _logical(program, "index_scales") == queries * heads * 4
    if route == "producer":
        assert _logical(program, "k") == rows * 64
        assert _logical(program, "k_descale") == rows * 4
    else:
        assert _logical(program, "folded_cache") == queries * rows * 68


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_candidate_gathers_preserve_distinct_query_lists() -> None:
    """Check the per-query gather and shared eight-row blocks on device."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    blocks = torch.tensor([[3, 0], [1, 3]], dtype=torch.int32, device=device)
    slots = (blocks.unsqueeze(-1) * 8 + torch.arange(8, dtype=torch.int32, device=device)).flatten(1)
    cache = torch.arange(32, device=device, dtype=torch.float32).view(4, 8)
    gathered = cache.flatten().index_select(0, slots.flatten()).view(2, 16)
    assert torch.equal(gathered[0, :8], gathered[1, 8:])
    assert gathered.sum(dim=1).cpu().tolist() == [248, 312]


def _mx_index(
    length: int, heads: int = 64, queries: int = 1, topk: int = 512, *, paged: bool = True, page: int = 128,
) -> LeafExecutionProgram:
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", query_tokens=queries, scanned_rows=length, index_heads=heads,
        index_dim=128, page_size=page, topk_items=topk, request_spans=((queries, length),), fused_topk=True,
        query_dtype=D.MXFP4, cache_dtype=D.MXFP4, head_weight_dtype=D.FP32, layout_key="PA_BSND" if paged else "TND",
    )
    inputs: tuple[TensorPortContract, ...] = (
        _tensor("q", (queries, heads, 128), D.MXFP4), _tensor("k", (length, 128), D.MXFP4),
        _tensor("w", (queries, heads), D.FP32), _tensor("q_scale", (queries, heads, 4), D.FP8_E8M0),
        _tensor("k_scale", (length, 4), D.FP8_E8M0),
    )
    if paged:
        inputs += (_tensor("block_table", (ceil(length / max(1, page)),), D.INT32),)
    outputs = (_tensor("indices", (queries, 1, topk), D.INT32),)
    op = _op(SPARSE_INDEXER_LEAF, spec, SHARDED_QUANT_INDEXER_ABI, SHARDED_QUANT_INDEXER_CANN_ALIAS, inputs, outputs)
    return _run(SPARSE_INDEXER_LEAF, op)[0]


@pytest.mark.tier0
@pytest.mark.parametrize("heads", [16, 32, 64])
@pytest.mark.parametrize("queries", [1, 2, 3])
def test_qli_short_page_distinguishes_paired_mmad_from_real_q_and_k_rows(heads: int, queries: int) -> None:
    length, width = 193, 128
    program = _mx_index(length, heads, queries)
    _check_traffic(program)
    score = _stage(program, "quant_score_select")
    m, n = 2 * ceil(queries / 2) * heads, 16 * ceil(length / 16)
    assert program.useful_flops.value == ((D.MXFP4, 2 * sum(length - i for i in range(queries)) * heads * width),)
    assert score.work.total_aic_flops == 2 * m * n * width
    # The resident query is loaded from L1 once per L0B panel.
    assert score.work.mte1_bytes == (m * ceil(length / 128) + n) * (width // 2 + width // 32)
    assert score.work.fixpipe_bytes == m * n * 2
    assert _logical(program, "q") == queries * heads * width // 2
    assert _logical(program, "q_scale") == queries * heads * width // 32
    assert _logical(program, "k_scale") == length * width // 32
    assert _logical(program, "block_table") == 2 * 4
    assert _logical(program, "indices") == queries * 512 * 4
    assert len(next(p.units for p in score.placement if p.pipe == TransferPipe.AIV.value)) == min(queries, 2)
    assert [s.stage_id for s in program.stages] == [ObservedStage.QUANT_SCORE_SELECT.value, ObservedStage.STORE_INDEX_OUTPUT.value]


@pytest.mark.tier0
@pytest.mark.parametrize("topk", [511, 512, 2048])
def test_qli_split_handoff_uses_padded_uint16_scores_and_global_int32_indices(topk: int) -> None:
    program = _mx_index(4096, topk=topk)
    _check_traffic(program)
    score, merge = _stage(program, "quant_score_select"), _stage(program, "merge_index_topk")
    owners = len(next(p.units for p in score.placement if p.pipe == TransferPipe.AIC.value))
    assert owners > 1
    retained = owners * ceil(topk / 16) * 16
    assert [a.logical_bytes for a in merge.hbm_accesses] == [retained * 2, retained * 4]
    assert all(a.direction == AccessDirection.READ.value and a.copy_pipe == TransferPipe.MTE2_AIV.value for a in merge.hbm_accesses)
    assert merge.work.total_aiv_ops >= retained * 2 + topk
    assert 0 < program.memory_delta.ub_peak_bytes <= 248 * 1024
    assert _logical(program, "indices") == topk * 4
    assert program.memory_delta.workspace_peak_bytes >= retained * 6


@pytest.mark.tier0
def test_qli_page_and_histogram_bounds() -> None:
    assert _logical(_mx_index(193, paged=False, page=0), "block_table") == 0
    with pytest.raises(ValueError, match="sparse_indexer_invalid_page_size"):
        _mx_index(193, page=0)
    with pytest.raises(ValueError, match="quant_indexer_split_merge_exceeds_ub"):
        _qli_ld_histogram(2048, 32, 4096)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_indexer_merges_high_scoring_rows_across_panels() -> None:
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    query = torch.ones((1, 64, 128), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, 64), dtype=torch.bfloat16, device=device)
    keys = torch.ones((4096, 1, 128), dtype=torch.bfloat16, device=device)
    keys[1::2] = 2
    indices, *_ = torch_npu.npu_lightning_indexer(
        query, keys, weights, actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32, device=device),
        actual_seq_lengths_key=torch.tensor([4096], dtype=torch.int32, device=device),
        layout_query="TND", layout_key="TND", sparse_count=2048, sparse_mode=0,
    )
    assert torch.equal(indices.flatten().sort().values.cpu(), torch.arange(1, 4096, 2, dtype=torch.int32))


def _gbsa(
    rows: tuple[tuple[int, ...], ...], identities: tuple[tuple[str, int, int], ...] = (),
) -> LeafExecutionProgram:
    count = len(rows)
    params = PagedAttentionParams(selection_lists=rows, selection_identities=identities)
    spec = AttentionKernelSpec(
        batch_size=count, query_tokens=count, num_q_heads=16, num_kv_heads=2, sequences=((1, 8192),) * count,
        kv_layout="PA_BBND", paged=Slot.of(params),
    )
    inputs = (
        _tensor("query", (count, 16, 128)), _tensor("key", (8192, 2, 128)), _tensor("value", (8192, 2, 128)),
        _tensor("sparse_block_idx", (count, max(map(len, rows))), D.INT32), _tensor("block_table", (count, 64), D.INT32),
    )
    op = _op(ATTENTION_LEAF_DESCRIPTOR, spec, GBSA_GQA_IMPLEMENTATION, symbols.BlockSparseAttention, inputs)
    return _run(ATTENTION_LEAF_DESCRIPTOR, replace(op, abi_binding=replace(op.abi_binding, abi_id=GBSA_ABI)))[0]


@pytest.mark.tier0
def test_gbsa_sentinel_identity_and_replay_are_independent() -> None:
    rows = ((0, 1024, -1),) * 2
    shared = _gbsa(rows, (("pool", 0, 1), ("pool", 1, 1)))
    separate = _gbsa(rows, (("pool", 0, -1), ("pool", 1, -1)))
    for program in (shared, separate):
        _check_traffic(program)
        assert _logical(program, "key") == _logical(program, "value") == 4 * 2 * 128 * 2
        assert _logical(program, "sparse_block_idx") == 2 * 3 * 4
        assert _logical(program, "block_table") == 2 * 4
        assert program.useful_flops.value == ((D.BF16, 2 * 4 * 16 * (128 + 128)),)
        # Two KV groups each issue a 16x16 face per nonempty query.
        assert program.total_work.total_aic_flops == 2 * 2 * 2 * 16 * 16 * (128 + 128)
    assert separate.total_work.hbm_read_bytes - shared.total_work.hbm_read_bytes == 2 * 2 * (128 + 128) * 2
    assert shared.memory_delta.l2_hit_bytes == 2 * 2 * (128 + 128) * 2
    assert shared.total_work.mte2_aic_bytes == separate.total_work.mte2_aic_bytes
    masked = _gbsa(((-1, -1),))
    assert _logical(masked, "key") == _logical(masked, "value") == masked.total_work.total_aic_flops == 0
    assert _logical(masked, "sparse_block_idx") == 8
    assert masked.total_work.hbm_write_bytes == 16 * 128 * 2


@pytest.mark.tier0
def test_gbsa_page_lookups_use_physical_addresses_instead_of_selected_length() -> None:
    page = 128 * 2 * 128 * 2
    dense = _gbsa(((0, 512, 1024, -1),))
    scattered = _gbsa(((0, page, 2 * page, -1),))
    assert _logical(dense, "block_table") == 4
    assert _logical(scattered, "block_table") == 3 * 4
    assert dense.total_work.total_aic_flops == scattered.total_work.total_aic_flops


@pytest.mark.tier0
def test_gbsa_ragged_wave_prices_the_busiest_owner_and_publishes_each_pv() -> None:
    rows = ((0,), tuple(i * 1024 for i in range(257)))
    program = _gbsa(rows)
    _check_traffic(program)
    qk, pv = _stage(program, "qk"), _stage(program, "pv")
    active = _hardware(_A5).microarch.value.aic_count
    expected_lanes = 2 * (16 + 272) / 272
    assert next(c.max_rate for c in qk.caps if c.pipe == TransferPipe.AIC.value) * active == pytest.approx(expected_lanes)
    assert pv.work.fixpipe_bytes == 4 * 16 * 128 * 4
    assert _stage(program, "update_output").work.total_aiv_ops == (2 + 2 * 2) * 16 * 128


@pytest.mark.tier0
@pytest.mark.parametrize("packed", [True, False])
def test_mixed_mla_cache_planes_and_cross_core_publication(packed: bool) -> None:
    queries = 64
    params = PagedAttentionParams(
        ori_bank_tokens=128, cmp_bank_tokens=512, cmp_ratio=2, selected_tokens=Slot.of(512),
        is_mqsmla_packed=True, page_counts=(5,) * queries,
    )
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", num_q_heads=64, sequences=((1, 640),) * queries, query_tokens=queries,
        kv_dtype=D.FP8_E4M3, kv_layout="PA_BBND", mla=Slot.of(MlaParams(512)), paged=Slot.of(params),
    )
    inputs = (
        _tensor("query", (queries, 64, 512)), _tensor("ori_kv", (queries, 512), D.FP8_E4M3),
        _tensor("cmp_kv", (queries, 320 if packed else 608), D.UINT8),
        _tensor("sparse_indices", (queries, 512), D.INT32),
    )
    op = _op(PAGED_MLA_LEAF, spec, "cann_mixed_quant_sparse_flash_mla", symbols.MixedQuantSparseFlashMla, inputs)
    program, _ = _run(PAGED_MLA_LEAF, op)
    _check_traffic(program)
    assert _logical(program, "ori_kv") == queries * 128 * (544 if packed else 608)
    assert _logical(program, "cmp_kv") == queries * 512 * (320 if packed else 608)
    assert program.useful_flops.value == ((D.BF16, 2 * queries * 640 * 64 * (512 + 512)),)
    if packed:
        assert program.memory_delta.workspace_peak_bytes == 0
        assert sum(s.work.mte3_bytes * n for s, n in program.stage_runs() if s.stage_id == "publish_kv") == queries * 640 * 512 * 2
    else:
        assert program.memory_delta.workspace_peak_bytes > 0


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_mixed_mla_cache_planes_keep_separate_storage_strides() -> None:
    """Gather the same logical slots from distinct packed cache planes."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    ids = torch.tensor([3, 0, 2], dtype=torch.int32, device=device)
    for payload, scale in ((512, 32), (256, 64)):
        data = torch.zeros((4, payload), dtype=torch.uint8, device=device)
        scales = torch.ones((4, scale), dtype=torch.uint8, device=device)
        cache = torch.cat((data, scales), dim=1)
        slots = cache.index_select(0, ids)
        assert slots.stride(0) == payload + scale
        assert slots.numel() * slots.element_size() == 3 * (payload + scale)
        assert slots.cpu().sum().item() == 3 * scale


def _compressed_attention(
    tokens: int, queries: int = 1, ratio: int = 4, topk: int = 512, splits: int = 1,
) -> LeafExecutionProgram:
    original = min(tokens, 128)
    compressed = min(tokens // ratio, topk) if topk else tokens // ratio
    visible = original + compressed
    params = PagedAttentionParams(
        ori_bank_tokens=128, cmp_bank_tokens=compressed, cmp_ratio=ratio, kv_splits=splits,
        selected_tokens=Slot.of(topk) if topk else EMPTY_SLOT, is_mqsmla_packed=True, page_counts=(ceil(visible / 128),),
    )
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", num_q_heads=16, sequences=((queries, visible),), query_tokens=queries,
        mla=Slot.of(MlaParams(512)), paged=Slot.of(params),
    )
    inputs = (
        _tensor("query", (queries, 16, 512)), _tensor("ori_kv", (original, 512)),
        _tensor("cmp_kv", (max(1, compressed), 512)), _tensor("ori_block_table", (1, 128), D.INT32),
        _tensor("cmp_block_table", (1, 128), D.INT32),
    )
    op = _op(PAGED_MLA_LEAF, spec, "sparse_flash_mla", symbols.SparseFlashMla, inputs)
    return _run(PAGED_MLA_LEAF, op)[0]


@pytest.mark.tier0
@pytest.mark.parametrize(("tokens", "queries", "ratio", "topk"), [
    (3, 1, 4, 512), (4, 1, 4, 512), (8, 8, 4, 512), (63, 7, 4, 512), (128, 1, 4, 512),
    (513, 1, 4, 512), (4096, 1, 4, 512), (127, 1, 128, 0), (128, 1, 128, 0), (2048, 1, 128, 0),
])
def test_compressed_attention_charges_two_bank_tails_but_one_online_state(
    tokens: int, queries: int, ratio: int, topk: int,
) -> None:
    program = _compressed_attention(tokens, queries, ratio, topk)
    _check_traffic(program)
    ends = range(tokens - queries + 1, tokens + 1)
    banks = tuple((min(end, 128), min(end // ratio, topk or end)) for end in ends)
    original = sum(a for a, _ in banks)
    compressed = sum(b for _, b in banks)
    assert _logical(program, "ori_kv") == original * 512 * 2
    assert _logical(program, "cmp_kv") == compressed * 512 * 2
    assert program.useful_flops.value == ((D.BF16, 2 * (original + compressed) * 16 * (512 + 512)),)
    issued = sum(ceil(n / 16) * 16 for pair in banks for n in pair)
    assert program.total_work.total_aic_flops == 2 * issued * 16 * (512 + 512)
    panels = sum(ceil(n / 128) for pair in banks for n in pair)
    assert _stage(program, "update").work.total_aiv_ops == (queries + 2 * (panels - queries)) * 16 * 512
    assert not any(s.stage_id == ObservedStage.SPLIT_MERGE.value for s, _ in program.stage_runs())
    instructions = sum(t.amount for t in program.total_work.extended if t.pipe == TransferPipe.PIPE_S_ISSUE.value)
    assert instructions == (8 * compressed if topk else 0)
    if not topk:
        assert _logical(program, "cmp_block_table") == sum(ceil(n / 128) for _, n in banks) * 4


@pytest.mark.tier0
def test_compressed_split_reduction_has_a_single_fp32_record_per_head_and_partial() -> None:
    program = _compressed_attention(4096, splits=4)
    _check_traffic(program)
    store, reduce = _stage(program, "split_store"), _stage(program, "split_merge")
    size = 4 * 16 * (512 + 2) * 4
    assert [a.logical_bytes for a in store.hbm_accesses] == [size]
    assert [a.logical_bytes for a in reduce.hbm_accesses] == [size]
    assert reduce.work.total_aiv_ops == 16 * (4 - 1) * (8 + 3 * 512)
    assert _logical(program, "query") == 4 * 16 * 512 * 2
    assert program.useful_flops.value == _compressed_attention(4096).useful_flops.value


@pytest.mark.tier0
@pytest.mark.parametrize("rows", [(0, 1024, 2048), (0, -1, 1024), (-1, -1)])
def test_sparse_flash_masked_odd_copy_is_an_l2_replay(rows: tuple[int, ...]) -> None:
    spec = AttentionKernelSpec(
        variant="dsa_sparse_mla", num_q_heads=16, sequences=((1, 1024),), mla=Slot.of(MlaParams(512)),
        paged=Slot.of(PagedAttentionParams(selection_lists=(rows,))),
    )
    inputs = (_tensor("query", (1, 16, 512)), _tensor("kv_cache", (1024, 512)),
              _tensor("sparse_indices", (1, len(rows)), D.INT32))
    symbol = "flash_mla::sparse_prefill_fwd"
    op = _op(PAGED_MLA_LEAF, spec, symbol, symbol, inputs, (_tensor("output", (1, 16, 512)),))
    program, _ = _run(PAGED_MLA_LEAF, op)
    _check_traffic(program)
    valid = sum(i >= 0 for i in rows)
    assert _logical(program, "sparse_indices") == 4 * len(rows)
    assert _logical(program, "kv_cache") == ceil(valid / 2) * 2 * 1024
    assert sum(a.dram_service_bytes * n for s, n in program.stage_runs() for a in s.hbm_accesses
               if a.operand_port.present and a.operand_port.value.value == OperandName.KV_CACHE.value) == valid * 1024
    assert program.total_work.total_aic_flops > 0 if valid else program.total_work.total_aic_flops == 0
    assert program.total_work.hbm_write_bytes == 16 * 512 * 2


@pytest.mark.tier0
@pytest.mark.parametrize("rows", [(0, -1, 1024), (-1, -1, -1)])
def test_sparse_prefill_scans_masked_indices_but_not_page_table_words(rows: tuple[int, ...]) -> None:
    spec = AttentionKernelSpec(
        variant="mla_prefill", phase="prefill", num_q_heads=16, sequences=((1, 1024),),
        mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams(selection_lists=(rows,), block_table=((3, 7),))),
    )
    inputs = (_tensor("query", (1, 16, 512)), _tensor("kv_cache", (1024, 512)),
              _tensor("sparse_indices", (1, len(rows)), D.INT32), _tensor("block_table", (1, 2), D.INT32))
    op = _op(PCP_SPARSE_PREFILL_LEAF, spec, PCP_SPARSE_PREFILL, PCP_SPARSE_PREFILL,
             inputs, (_tensor("output", (1, 16, 512)),))
    program, _ = _run(PCP_SPARSE_PREFILL_LEAF, op)
    _check_traffic(program)
    valid = sum(i >= 0 for i in rows)
    assert _logical(program, "sparse_indices") == len(rows) * 4
    assert _logical(program, "block_table") == 4 * valid
    assert _logical(program, "output") == 16 * 512 * 2
    instructions = sum(t.amount for t in program.total_work.extended if t.pipe == TransferPipe.PIPE_S_ISSUE.value)
    assert instructions == 2 * len(rows) + 6 * valid
    if not valid:
        assert program.total_work.total_aic_flops == 0
        assert _logical(program, "kv_cache") == 0


@pytest.mark.tier0
def test_smla_original_selection_prices_random_paged_lookup_and_validates_geometry() -> None:
    params = PagedAttentionParams(selected_tokens=Slot.of(3), page_touches=(2,))
    spec = AttentionKernelSpec(
        variant="mqsmla_v41", num_q_heads=16, sequences=((1, 1024),), mla=Slot.of(MlaParams(512)), paged=Slot.of(params),
    )
    inputs = (_tensor("query", (1, 16, 512)), _tensor("ori_kv", (1024, 512)),
              _tensor("ori_sparse_indices", (1, 3), D.INT32), _tensor("ori_block_table", (1, 8), D.INT32))
    op = _op(PAGED_MLA_LEAF, spec, "sparse_flash_mla", symbols.SparseFlashMla, inputs)
    program, _ = _run(PAGED_MLA_LEAF, op)
    _check_traffic(program)
    assert _logical(program, "ori_kv") == 3 * 512 * 2
    assert _logical(program, "ori_block_table") == 3 * 4
    assert sum(t.amount for t in program.total_work.extended if t.pipe == TransferPipe.PIPE_S_ISSUE.value) == 8 * 3
    for invalid, reason in (
        (replace(params, page_touches=(1, 2)), "paged_mla_requires_page_touches_per_query"),
        (replace(params, selection_lists=((0,), (0,))), "paged_mla_selection_count_mismatch"),
    ):
        with pytest.raises(ValueError, match=reason):
            PAGED_MLA_LEAF.kernel.build_program(replace(op, spec=replace(spec, paged=Slot.of(invalid))), _hardware(_A5))


@pytest.mark.tier0
def test_paired_sector_traffic_matches_enumeration_with_unaligned_payloads() -> None:
    for width in (258, 386, 512, 576, 1152):
        for address in (0, 16, width, width + 1, 4096):
            sectors = [set(range(pos // 128, ceil((pos + width) / 128))) for pos in (0, address)]
            hits = len(sectors[0] & sectors[1]) * 128
            bursts = sum(ceil(len(s) / 2) for s in (sectors[0], sectors[1] - sectors[0]))
            assert mla_selection_traffic((0, -1, address), width, 128, True, 256) == (
                2 * width, 128 * sum(map(len, sectors)), hits, 256 * bursts,
            )
