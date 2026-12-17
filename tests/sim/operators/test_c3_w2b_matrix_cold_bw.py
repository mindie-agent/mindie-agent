# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2B whitebox physics regression tests for matrix cold-BW, FP8/FP4, L2, and Split-K."""

from __future__ import annotations

from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_fixpipe_terms
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _op(
    family: Literal["matrix", "mx_quant_matrix"],
    impl: str,
    symbol: str,
    spec: MatrixKernelSpec,
    *,
    stream: Slot[StreamOverlapContract] = EMPTY_SLOT,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "gemm"),
        ("gemm",),
        family,
        abi,
        (),
        (),
        spec,
        0,
        EMPTY_SLOT,
        0,
        "eager",
        (),
        (),
        stream_overlap=stream,
    )


def _run(
    sku: str,
    op: PhysicalKernelOp,
) -> tuple[LeafExecutionProgram, float, dict[str, float], ResolvedHardwareEnv]:
    hw = resolve_hardware_env(sku)
    descriptor = MATRIX_DESCRIPTOR if op.family == "matrix" else MX_QUANT_MATRIX_DESCRIPTOR
    leaf = descriptor.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "gemm", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    dur_us = done.time * 1000.0
    assert 0.0 < leaf.lineage.theoretical_bound.l_star_us <= dur_us + 1e-6
    return leaf, dur_us, dict(engine.busy_ms), hw


def _stage_map(leaf: LeafExecutionProgram) -> dict[str, LeafStageSpec]:
    return {stage.stage_id: stage for stage, _ in leaf.stage_runs()}


def test_aic_cold_hbm_bw_throttles_a5_mxfp4_and_a3_partial_core_dense() -> None:
    mx4_spec = MatrixKernelSpec(
        m=1,
        n=7168,
        k=7168,
        dtype_a=DTypeCode.FP4_E2M1,
        dtype_b=DTypeCode.FP4_E2M1,
        compute_dtype=DTypeCode.MXFP4,
        activation_scale_format=DTypeCode.FP8_E8M0,
        weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    leaf, dur_us, _, hw_a5 = _run(
        _A5, _op("mx_quant_matrix", "mxfp4_gemm", symbols.QuantMatmulV5, mx4_spec),
    )
    read_stage = _stage_map(leaf)["gm_read"]
    hbm_cap = next(cap for cap in read_stage.caps if cap.pipe_name == "hbm_r")
    mte2_cap = next(cap for cap in read_stage.caps if cap.pipe_name == "mte2_aic")
    cold_a5_32 = hw_a5.cold_aic_hbm_bw(32).value
    warm_a5_32 = hw_a5.warm_aic_mte2_bw(32).value
    assert hbm_cap.max_rate * 1000.0 == pytest.approx(cold_a5_32)
    assert 0.0 < mte2_cap.max_rate * 1000.0 <= warm_a5_32 + 1.0
    assert dur_us >= leaf.memory_delta.hbm_read_bytes * 1e6 / cold_a5_32

    dense_a5_spec = MatrixKernelSpec(m=64, n=7168, k=7168, transpose_b=True, layout_b="ND")
    dense_a5, _, _, _ = _run(_A5, _op("matrix", symbols.Matmul, symbols.Matmul, dense_a5_spec))
    dense_read = _stage_map(dense_a5)["load_operands"]
    dense_cap = next(cap for cap in dense_read.caps if cap.pipe_name == "hbm_r")
    assert dense_cap.max_rate * 1000.0 <= cold_a5_32 + 1.0

    dense_a3_spec = MatrixKernelSpec(
        m=64, n=512, k=2048, tile_m=64, tile_n=128, tile_k=128, transpose_b=True, layout_b="ND",
    )
    dense_a3, _, _, hw_a3 = _run(
        _A3,
        _op(
            "matrix",
            symbols.Matmul,
            symbols.Matmul,
            dense_a3_spec,
            stream=Slot.of(StreamOverlapContract(0, "compute_main", aic_core_partition=(0, 1, 2, 3))),
        ),
    )
    a3_read = _stage_map(dense_a3)["load_operands"]
    a3_cap = next(cap for cap in a3_read.caps if cap.pipe_name == "hbm_r")
    cold_a3_4 = hw_a3.cold_aic_hbm_bw(4).value
    assert a3_cap.max_rate * 1000.0 <= cold_a3_4 + 1.0


def test_a5_w4a8_mxfp4_unpack_uses_p09_simd_cast_without_double_count() -> None:
    m1_spec = MatrixKernelSpec(
        m=1,
        n=7168,
        k=7168,
        dtype_a=DTypeCode.FP8_E4M3,
        dtype_b=DTypeCode.FP4_E2M1,
        compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP8_E8M0,
        weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    leaf_m1, dur_m1, busy_m1, hw = _run(
        _A5, _op("mx_quant_matrix", symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, m1_spec),
    )
    assert leaf_m1.lineage.core_type == "MIX"
    cast_per_aiv = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv").value
    expected_unpack_us = 7168 * 7168 * 1e6 / (hw.microarch.value.aiv_count * cast_per_aiv)
    # TransMxScaleNdToDnVf also gathers one B16 lane per pair of B scales.
    scale_pairs = 7168 * (7168 // 64)
    transpose_us = scale_pairs / (dict(hw.vector_peaks_tflops)["fp16"] * 1e6)
    assert busy_m1["vector"] * 1000.0 == pytest.approx(expected_unpack_us + transpose_us, rel=0.02)
    assert dur_m1 < 15.0

    read_stage = _stage_map(leaf_m1)["gm_read"]
    hbm_cap = next(cap for cap in read_stage.caps if cap.pipe_name == "hbm_r")
    aiv_dram = dict(hw.microarch.value.service_mode_rates_per_s)["mte2_aiv_dram"]
    assert hbm_cap.max_rate * 1000.0 == pytest.approx(aiv_dram)

    m4096_spec = MatrixKernelSpec(
        m=4096,
        n=7168,
        k=7168,
        dtype_a=DTypeCode.FP8_E4M3,
        dtype_b=DTypeCode.FP4_E2M1,
        compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP8_E8M0,
        weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    leaf_m4096, dur_m4096, _, _ = _run(
        _A5, _op("mx_quant_matrix", symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, m4096_spec),
    )
    assert dur_m4096 < 1.25 * leaf_m4096.lineage.theoretical_bound.l_star_us


def test_a5_dense_fp8_128x128_pipelines_k_groups_at_full_32b_fixpipe_rate() -> None:
    hw = resolve_hardware_env(_A5)
    arch = hw.microarch.value
    narrow_cap, _ = matrix_fixpipe_terms(hw, arch, 32, in_bytes=65536, out_bytes=65536, local=False)
    local_cap, _ = matrix_fixpipe_terms(hw, arch, 32, in_bytes=65536, out_bytes=65536, local=True)
    assert local_cap.max_rate > 1.8 * narrow_cap.max_rate
    assert local_cap.max_rate * 1000.0 == pytest.approx(arch.chip_pipe_rate("fixpipe"))

    fp8_spec = MatrixKernelSpec(
        m=4096,
        n=7168,
        k=7168,
        dtype_a=DTypeCode.FP8_E4M3,
        dtype_b=DTypeCode.FP8_E4M3,
        compute_dtype=DTypeCode.FP8_E4M3,
        activation_scale_format=DTypeCode.FP32,
        weight_scale_format=DTypeCode.FP32,
        transpose_b=True,
        mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128, activation_scale_group_size=128)),
    )
    leaf, dur_us, busy, _ = _run(
        _A5, _op("mx_quant_matrix", symbols.QuantBatchMatmulV3, symbols.QuantBatchMatmulV3, fp8_spec),
    )
    assert leaf.total_work.fixpipe_bytes == 4 * 4096 * 7168 * (7168 // 128)
    ping_pong, k_tail = leaf.tile_waves[0].phases
    ping_ids = [stage.stage_id for stage in ping_pong.stages]
    tail_ids = [stage.stage_id for stage in k_tail.stages]
    assert {"fixpipe", "handoff_to_aiv", "epilogue"} <= set(ping_ids)
    assert "gm_write" not in ping_ids and tail_ids[-1] == "gm_write"
    assert busy["fixpipe"] * 1000.0 == pytest.approx(leaf.lineage.theoretical_bound.l_star_us, rel=0.01)
    assert dur_us < 1.15 * leaf.lineage.theoretical_bound.l_star_us


def test_non_deepgemm_mxfp8_l2_avoids_32x_cliff_and_fake_99pct_hit() -> None:
    def mx8_op(m: int, n: int) -> PhysicalKernelOp:
        return _op(
            "mx_quant_matrix",
            "mxfp8_gemm",
            symbols.QuantMatmulV5,
            MatrixKernelSpec(
                m=m,
                n=n,
                k=7168,
                dtype_a=DTypeCode.FP8_E4M3,
                dtype_b=DTypeCode.FP8_E4M3,
                compute_dtype=DTypeCode.MXFP8,
                activation_scale_format=DTypeCode.FP8_E8M0,
                weight_scale_format=DTypeCode.FP8_E8M0,
                transpose_b=True,
            ),
        )

    leaf_16k, _, _, _ = _run(_A5, mx8_op(4096, 16384))
    leaf_20k, _, _, _ = _run(_A5, mx8_op(4096, 20480))
    assert leaf_20k.memory_delta.hbm_read_bytes < 1.5 * leaf_16k.memory_delta.hbm_read_bytes

    leaf_large, _, _, _ = _run(_A5, mx8_op(16384, 16384))
    a_plus_b = 2 * (16384 * 7168 + 16384 * (7168 // 32))
    assert leaf_large.memory_delta.l2_working_set_bytes >= a_plus_b
    assert leaf_large.memory_delta.hbm_read_bytes >= 3 * a_plus_b


def test_dense_bias_keeps_auto_tile_and_split_k_has_sync_placement_and_panel_k() -> None:
    no_bias, dur_no_bias, _, _ = _run(
        _A5,
        _op("matrix", symbols.Matmul, symbols.Matmul, MatrixKernelSpec(m=16, n=7168, k=7168, transpose_b=True, layout_b="ND")),
    )
    with_bias, dur_bias, _, _ = _run(
        _A5,
        _op(
            "matrix",
            symbols.Matmul,
            symbols.Matmul,
            MatrixKernelSpec(m=16, n=7168, k=7168, has_bias=True, transpose_b=True, layout_b="ND"),
        ),
    )
    assert with_bias.shipping_tiling.value.tile_k == no_bias.shipping_tiling.value.tile_k == 256
    assert dur_bias == pytest.approx(dur_no_bias, rel=0.05)

    # Unbiased A5 BF16 Split-K accumulates directly into GM via AIC Fixpipe atomic add (zero AIV stages).
    split_leaf, _, _, hw_a5 = _run(
        _A5,
        _op("matrix", symbols.Matmul, symbols.Matmul, MatrixKernelSpec(m=1, n=192, k=7168, transpose_b=True, layout_b="ND")),
    )
    tiling = split_leaf.shipping_tiling.value
    assert tiling.split_k > 1
    assert tiling.active_cores == 32
    assert tiling.tile_k >= 128
    assert split_leaf.lineage.core_type == "AIC"
    stages = _stage_map(split_leaf)
    expected_sync_ns = hw_a5.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value
    assert stages["split_k_barrier"].latency_ms * 1e6 == pytest.approx(expected_sync_ns)
    assert "reduce_partials" not in stages
    atomic_store_pipes = {pl.pipe: pl.units for pl in stages["store"].placement}
    assert atomic_store_pipes == {"fixpipe": tuple(range(32))}

    # Biased A5 BF16 Split-K routes through MIX AIV partial reduction and MTE3 store.
    biased_split, _, _, _ = _run(
        _A5,
        _op(
            "matrix",
            symbols.Matmul,
            symbols.Matmul,
            MatrixKernelSpec(m=1, n=192, k=7168, has_bias=True, transpose_b=True, layout_b="ND"),
        ),
    )
    biased_tiling = biased_split.shipping_tiling.value
    assert biased_tiling.split_k > 1
    assert biased_tiling.active_cores == 32
    assert biased_tiling.tile_k >= 128
    assert biased_split.lineage.core_type == "MIX"
    biased_stages = _stage_map(biased_split)
    assert biased_stages["split_k_barrier"].latency_ms * 1e6 == pytest.approx(expected_sync_ns)
    reduce_pipes = {pl.pipe: pl.units for pl in biased_stages["reduce_partials"].placement}
    assert set(reduce_pipes) == {"aiv", "mte2_aiv"}
    assert 0 < len(reduce_pipes["aiv"]) < hw_a5.microarch.value.aiv_count
    store_pipes = {pl.pipe: pl.units for pl in biased_stages["store"].placement}
    assert store_pipes == {"mte3": reduce_pipes["aiv"]}

    for narrow_n in (576, 1536):
        narrow_leaf, _, _, _ = _run(
            _A5,
            _op("matrix", symbols.Matmul, symbols.Matmul, MatrixKernelSpec(m=1, n=narrow_n, k=7168, transpose_b=True, layout_b="ND")),
        )
        assert narrow_leaf.shipping_tiling.value.active_cores == 32

    a3_nt, dur_a3_nt, _, _ = _run(
        _A3,
        _op("matrix", symbols.Matmul, symbols.Matmul, MatrixKernelSpec(m=1, n=576, k=7168, transpose_b=True, layout_b="ND")),
    )
    assert a3_nt.shipping_tiling.value.split_k > 1
    assert a3_nt.shipping_tiling.value.active_cores == 20
    assert dur_a3_nt < 12.0
