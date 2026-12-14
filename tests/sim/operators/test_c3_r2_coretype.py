# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock core-type tests for Fixpipe atomic-add Split-K vs genuine MIX paths."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B2"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DTYPE_BYTES = {DTypeCode.BF16: 2, DTypeCode.FP16: 2, DTypeCode.FP32: 4}


def _align(value: int, unit: int) -> int:
    return (value + unit - 1) // unit * unit


def _op(
    family: Literal["matrix", "mx_quant_matrix"],
    symbol: str,
    spec: MatrixKernelSpec,
    *,
    impl: str | None = None,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl or symbol, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "gemm"), ("gemm",), family, abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _run(
    sku: str, op: PhysicalKernelOp,
) -> tuple[LeafExecutionProgram, float, ResolvedHardwareEnv]:
    hw = resolve_hardware_env(sku)
    descriptor = MATRIX_DESCRIPTOR if op.family == "matrix" else MX_QUANT_MATRIX_DESCRIPTOR
    leaf = descriptor.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "gemm", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    dur_us = done.time * 1000.0
    assert 0.0 < leaf.lineage.theoretical_bound.l_star_us <= dur_us + 1e-6
    return leaf, dur_us, hw


def _stage_map(leaf: LeafExecutionProgram) -> dict[str, LeafStageSpec]:
    return {stage.stage_id: stage for stage, _ in leaf.stage_runs()}


def _eval_rank0(raw: dict[str, object]) -> dict[str, tuple[str, str]]:
    spine = CanonicalOriginSpine(parse_case(raw))
    req = StepRequest("decode", tokens=1, context=128, sequences=1, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req, environment=spine.resolve_environment(req))
    plan = spine.compile_physical_plan(inv.program, inv)
    kmap = {k.occurrence_key: k for k in plan.kernels_by_rank[0][1]}
    return {
        k.occurrence_key[-1]: (
            r.core_type,
            r.capture_lineage.value.capture.effective_capture_mode if r.capture_lineage.present else k.capture_mode,
        )
        for r in spine.evaluate(plan).kernels
        if (k := kmap.get(r.occurrence_key)) is not None
    }


@pytest.mark.parametrize("sku", [_A2, _A3])
@pytest.mark.parametrize("dtype", [DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32])
@pytest.mark.parametrize("symbol", [symbols.Matmul, symbols.Mm])
def test_arch22_matmul_split_k_bf16_fp16_fp32_routes_fixpipe_atomic_aic(
    sku: str, dtype: DTypeCode, symbol: str,
) -> None:
    n_dim, k_dim = (64, 8192) if dtype is DTypeCode.FP32 else (192, 7168)
    spec = MatrixKernelSpec(
        m=1, n=n_dim, k=k_dim, dtype_a=dtype, dtype_b=dtype,
        compute_dtype=dtype, output_dtype=dtype, transpose_b=True, layout_b="ND",
    )
    leaf, _, hw = _run(sku, _op("matrix", symbol, spec))
    splits = leaf.shipping_tiling.value.split_k
    assert splits > 1
    assert leaf.core_type == "AIC"
    assert leaf.lineage.core_type == "AIC"
    assert leaf.total_work.total_aiv_ops == 0
    assert leaf.total_work.mte2_aiv_bytes == 0
    assert leaf.total_work.mte3_bytes == 0
    assert leaf.memory_delta.workspace_peak_bytes == 0

    stages = _stage_map(leaf)
    assert "reduce_partials" not in stages
    assert "write_partials" not in stages
    assert {"split_k_barrier", "fixpipe_setup", "store"} <= set(stages)
    assert {pl.pipe for pl in stages["store"].placement} == {"fixpipe"}

    burst = hw.microarch.value.hbm_burst_granule_bytes
    expected_write = _align(spec.m * spec.n * _DTYPE_BYTES[dtype], burst) * splits
    assert leaf.total_work.hbm_write_bytes == expected_write
    assert leaf.total_work.fixpipe_bytes == expected_write

    expected_sync_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value
    assert stages["split_k_barrier"].latency_ms * 1e6 == pytest.approx(expected_sync_ns)
    atomic_band = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s")
    if atomic_band.found and atomic_band.value > 0:
        hbm_w_cap = next(cap for cap in stages["store"].caps if cap.pipe_name == "hbm_w")
        assert hbm_w_cap.max_rate * 1000.0 <= atomic_band.value + 1.0


@pytest.mark.parametrize("dtype", [DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32])
def test_arch35_matmul_v3_split_k_bf16_fp16_fp32_routes_fixpipe_atomic_aic(dtype: DTypeCode) -> None:
    spec = MatrixKernelSpec(
        m=1, n=192, k=7168, dtype_a=dtype, dtype_b=dtype,
        compute_dtype=dtype, output_dtype=dtype, transpose_b=True, layout_b="ND",
    )
    leaf, _, hw = _run(_A5, _op("matrix", symbols.Matmul, spec))
    splits = leaf.shipping_tiling.value.split_k
    assert splits > 1
    assert leaf.core_type == "AIC"
    assert leaf.lineage.core_type == "AIC"
    assert leaf.total_work.total_aiv_ops == 0
    assert leaf.total_work.mte2_aiv_bytes == 0
    assert leaf.total_work.mte3_bytes == 0
    assert leaf.memory_delta.workspace_peak_bytes == 0

    stages = _stage_map(leaf)
    assert "reduce_partials" not in stages
    assert "write_partials" not in stages
    assert {pl.pipe for pl in stages["store"].placement} == {"fixpipe"}

    expected_sync_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value
    assert expected_sync_ns > 0
    assert stages["split_k_barrier"].latency_ms * 1e6 == pytest.approx(expected_sync_ns)
    atomic_bw = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value
    hbm_w_cap = next(cap for cap in stages["store"].caps if cap.pipe_name == "hbm_w")
    assert hbm_w_cap.max_rate * 1000.0 <= atomic_bw + 1.0

    burst = hw.microarch.value.hbm_burst_granule_bytes
    expected_write = _align(spec.m * spec.n * _DTYPE_BYTES[dtype], burst) * splits
    assert leaf.total_work.hbm_write_bytes == expected_write

    # A5 unaligned N (< 32-element Fixpipe alignment) preserves the 25%/80% Fixpipe cap penalty.
    aligned_leaf, _, _ = _run(_A5, _op("matrix", symbols.Matmul, replace(spec, n=32, k=4096, split_k=4)))
    unaligned_leaf, _, _ = _run(_A5, _op("matrix", symbols.Matmul, replace(spec, n=16, k=4096, split_k=4)))
    aligned_fp = next(c for c in _stage_map(aligned_leaf)["store"].caps if c.pipe_name == "fixpipe")
    unaligned_fp = next(c for c in _stage_map(unaligned_leaf)["store"].caps if c.pipe_name == "fixpipe")
    assert unaligned_fp.max_rate < aligned_fp.max_rate


@pytest.mark.parametrize(
    ("symbol", "spec"),
    [
        (
            symbols.QuantBatchMatmulV3,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
                compute_dtype=DTypeCode.MXFP8, output_dtype=DTypeCode.BF16,
                activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
                transpose_b=True,
            ),
        ),
        (
            symbols.QuantMatmulV5,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
                compute_dtype=DTypeCode.MXFP8, output_dtype=DTypeCode.FP16,
                activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
                transpose_b=True,
            ),
        ),
        (
            symbols.QuantBatchMatmulV3,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1,
                compute_dtype=DTypeCode.MXFP4, output_dtype=DTypeCode.BF16,
                activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
                transpose_b=True,
            ),
        ),
        (
            symbols.QuantBatchMatmulV3,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.FP4_E2M1, dtype_b=DTypeCode.FP4_E2M1,
                compute_dtype=DTypeCode.FP4_E2M1, output_dtype=DTypeCode.BF16,
                activation_scale_pack="nvfp4", weight_scale_pack="nvfp4",
                activation_scale_format=DTypeCode.FP8_E4M3, weight_scale_format=DTypeCode.FP8_E4M3,
                transpose_b=True,
            ),
        ),
        (
            symbols.QuantBatchMatmulV3,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
                compute_dtype=DTypeCode.FP8_E4M3, output_dtype=DTypeCode.BF16,
                weight_scale_format=DTypeCode.FP32, transpose_b=True,
            ),
        ),
        (
            symbols.QuantBatchMatmulV3,
            MatrixKernelSpec(
                m=1, n=256, k=4096, split_k=4,
                dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
                compute_dtype=DTypeCode.INT8, output_dtype=DTypeCode.FP16,
                weight_scale_format=DTypeCode.INT64, transpose_b=True,
            ),
        ),
    ],
)
def test_arch35_quant_batch_matmul_v3_split_k_routes_fixpipe_atomic_aic(
    symbol: str, spec: MatrixKernelSpec,
) -> None:
    leaf, _, hw = _run(_A5, _op("mx_quant_matrix", symbol, spec))
    assert leaf.shipping_tiling.value.split_k == 4
    assert leaf.core_type == "AIC"
    assert leaf.lineage.core_type == "AIC"
    assert leaf.total_work.total_aiv_ops == 0
    assert leaf.total_work.mte2_aiv_bytes == 0
    assert leaf.total_work.mte3_bytes == 0
    assert leaf.memory_delta.workspace_peak_bytes == 0

    stages = _stage_map(leaf)
    assert "epilogue" not in stages
    assert "reload_partials" not in stages
    assert "gm_write" not in stages
    assert {"split_k_barrier", "fixpipe"} <= set(stages)
    assert {pl.pipe for pl in stages["fixpipe"].placement} == {"fixpipe"}
    assert stages["split_k_barrier"].latency_ms > 0.0

    atomic_bw = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value
    hbm_w_cap = next(cap for cap in stages["fixpipe"].caps if cap.pipe_name == "hbm_w")
    assert hbm_w_cap.max_rate * 1000.0 <= atomic_bw + 1.0

    burst = hw.microarch.value.hbm_burst_granule_bytes
    expected_write = _align(spec.m * spec.n * _DTYPE_BYTES[DTypeCode(spec.output_dtype)], burst) * 4
    assert leaf.total_work.hbm_write_bytes == expected_write


def test_genuine_aiv_epilogue_and_mx_unpack_paths_remain_mix() -> None:
    # 1. Biased dense Split-K requires AIV partial reduction + single bias add on both A3 and A5.
    for sku in (_A3, _A5):
        biased_spec = MatrixKernelSpec(m=4, n=256, k=512, split_k=2, has_bias=True, transpose_b=True)
        leaf, _, _ = _run(sku, _op("matrix", symbols.Matmul, biased_spec))
        assert leaf.core_type == "MIX"
        assert leaf.lineage.core_type == "MIX"
        assert leaf.memory_delta.workspace_peak_bytes > 0
        stages = _stage_map(leaf)
        assert {"write_partials", "reduce_partials", "store"} <= set(stages)
        assert {pl.pipe for pl in stages["store"].placement} == {"mte3"}

    # 2. Weight-only antiquant (mixed_b) stays MIX.
    wq_spec = MatrixKernelSpec(m=1, n=2048, k=1024, dtype_b=DTypeCode.INT4, weight_scale_format=DTypeCode.BF16)
    for sku in (_A3, _A5):
        leaf, _, _ = _run(sku, _op("matrix", symbols.WeightQuantBatchMatmulV2, wq_spec))
        assert leaf.core_type == "MIX"
        assert leaf.lineage.core_type == "MIX"

    # 3. Dense Split-K with fused post-op epilogue stays MIX.
    epilogue_dense = MatrixKernelSpec(
        m=1, n=256, k=4096, split_k=2, transpose_b=True,
        mx_quant=Slot.of(MxQuantEpilogueParams(epilogue_activation="swiglu")),
    )
    dense_epi_leaf, _, _ = _run(_A5, _op("matrix", symbols.Matmul, epilogue_dense))
    assert dense_epi_leaf.core_type == "MIX"
    assert dense_epi_leaf.lineage.core_type == "MIX"

    # 4. QuantBatchMatmulV3 genuine MIX paths stay MIX for both split_k=1 and split_k=4.
    mx8_base = MatrixKernelSpec(
        m=1, n=256, k=4096,
        dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
        compute_dtype=DTypeCode.MXFP8, output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        transpose_b=True,
    )
    # Biased MXFP8 Split-K -> MIX with workspace + reload_partials + gm_write.
    biased_mx, _, _ = _run(_A5, _op("mx_quant_matrix", symbols.QuantBatchMatmulV3, replace(mx8_base, split_k=4, has_bias=True)))
    assert biased_mx.core_type == "MIX"
    assert biased_mx.lineage.core_type == "MIX"
    assert biased_mx.memory_delta.workspace_peak_bytes > 0
    assert {"split_k_barrier", "reload_partials", "epilogue", "gm_write"} <= set(_stage_map(biased_mx))

    # MXFP8 x MXFP4 AIV unpack, per-token INT8 dequant, block-128 FP8, and SwiGLU epilogue stay MIX.
    mix_specs = [
        replace(mx8_base, dtype_b=DTypeCode.FP4_E2M1, compute_dtype=DTypeCode.FP8_E4M3),
        MatrixKernelSpec(
            m=1, n=256, k=4096, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
            compute_dtype=DTypeCode.INT8, output_dtype=DTypeCode.BF16,
            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
            transpose_b=True,
        ),
        MatrixKernelSpec(
            m=16, n=256, k=4096, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3,
            compute_dtype=DTypeCode.FP8_E4M3, output_dtype=DTypeCode.BF16,
            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
            mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128, activation_scale_group_size=128)),
            transpose_b=True,
        ),
        replace(mx8_base, mx_quant=Slot.of(MxQuantEpilogueParams(epilogue_activation="swiglu"))),
    ]
    for base_spec in mix_specs:
        for split_k in (1, 4):
            leaf, _, _ = _run(_A5, _op("mx_quant_matrix", symbols.QuantBatchMatmulV3, replace(base_spec, split_k=split_k)))
            assert leaf.core_type == "MIX"
            assert leaf.lineage.core_type == "MIX"
            assert leaf.total_work.total_aiv_ops > 0


@pytest.mark.case_timeout(45)
def test_model_level_w3d_core_type_and_capture_parity() -> None:
    w8 = _eval_rank0(
        compose_case(
            "deepseek-v4.1-flash", _A5, tp=1, dp=4, ep=4, layers=2,
            quant="w8a8_dynamic", graph_capture_mode="full", admission_mode=_PROBE,
        ),
    )
    assert (
        w8["s0.l0.q_a"][0], w8["s0.l1.shared.gate_up"][0], w8["s0.l1.expert_down"][0],
        w8["s0.l0.router"][0], w8["logits"][0],
        w8["embedding"][1], w8["logits"][1], w8["final_norm"][1], w8["s0.l1.engram_host_t0"][1],
    ) == ("MIX", "AIC", "MIX", "MIX", "AIC", "eager", "eager", "aclgraph_full", "aclgraph_full")

    k31 = _eval_rank0(
        compose_case(
            "kimi-k3.1", _A5, tp=2, ep=2, layers=2,
            quant="mxfp8_mxfp4", graph_capture_mode="full", admission_mode=_PROBE,
        ),
    )
    assert (k31["s0.l1.expert_down"][0], k31["s0.l1.router"][0], k31["s0.l0.linear_qkvbfg_a"][0]) == ("MIX", "MIX", "AIC")


@pytest.mark.case_timeout(45)
def test_deepseek_v32_split_k_core_type_parity() -> None:
    # DeepSeek-V3.2 A3 w8a8: BF16 Split-K k_weights_proj (MatMulV2) is pure AIC while quantized projections stay MIX.
    d32_a3 = _eval_rank0(
        compose_case(
            "deepseek-v3.2", _A3, tp=4, ep=4, layers=4,
            quant="w8a8", graph_capture_mode="full",
            mtp_proposal_tokens=1, mtp_acceptance_length=1.0, admission_mode=_PROBE,
        ),
    )
    assert (
        d32_a3["s0.l0.k_weights_proj"][0], d32_a3["s0.l3.expert_down"][0], d32_a3["s0.l3.router"][0],
        d32_a3["embedding"][1], d32_a3["logits"][1], d32_a3["accept"][1],
    ) == ("AIC", "MIX", "AIC", "aclgraph_full", "eager", "eager")

    # DeepSeek-V3.2 A5 bf16: BF16 Split-K projections (MatMulV3) are pure AIC while bf16->fp32 router remains MIX.
    d32_a5 = _eval_rank0(
        compose_case(
            "deepseek-v3.2", _A5, tp=4, ep=4, layers=4,
            quant="bf16", graph_capture_mode="full", admission_mode=_PROBE,
        ),
    )
    assert (d32_a5["s0.l1.qkv_a_proj"][0], d32_a5["s0.l1.k_weights_proj"][0], d32_a5["s0.l3.router"][0]) == (
        "AIC", "AIC", "MIX",
    )
