# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2B MLA prolog physical fixes: A3 NoPE V4, quantized c_q L2 reuse, and cold AIC BW."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import (
    MS_PER_SECOND,
    WEIGHT_QUANT_BF16,
    WEIGHT_QUANT_FP8,
    WEIGHT_QUANT_INT8,
    WEIGHT_QUANT_MXFP8,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_A3_WIDE = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

_DTYPE_BY_QUANT = {
    WEIGHT_QUANT_BF16: DTypeCode.BF16,
    WEIGHT_QUANT_INT8: DTypeCode.INT8,
    WEIGHT_QUANT_MXFP8: DTypeCode.FP8_E4M3,
    WEIGHT_QUANT_FP8: DTypeCode.FP8_E4M3,
}


def _port(name: str, size: int = 256) -> TensorPortContract:
    return TensorPortContract(name, "ND", DTypeCode.BF16, (size // 2,), (size // 2,), size, size)


def _prolog_op(
    *,
    quant: int,
    kv_cache_quant: int = 0,
    tokens: int = 16,
    heads: int = 16,
    nope: int = 128,
    rope: int = 64,
    do_rope: bool = True,
    symbol: str = symbols.MlaPrologV3WeightNz,
    implementation: str | None = None,
    with_ports: bool = True,
) -> PhysicalKernelOp:
    prolog = MlaPrologParams(
        7168, 1536, 512, nope, rope,
        weight_quant_mode=quant, kv_cache_quant_mode=kv_cache_quant,
        query_quant_mode=int(kv_cache_quant == 1), do_rope=do_rope, emit_query_norm_out=True,
    )
    spec = AttentionKernelSpec(
        variant="mla_prolog", phase="decode", query_tokens=tokens, num_q_heads=heads,
        query_dtype=_DTYPE_BY_QUANT[quant], prolog=Slot.of(prolog),
    )
    impl = implementation or (
        "ascend_mla_prolog_v4" if symbol == symbols.MlaPrologV4WeightNz else "ascend_mla_prolog_v3"
    )
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    inputs = (
        tuple(_port(name) for name in (
            "token_x", "weight_dq", "weight_dkv_kr", "weight_uq_qr", "weight_uk",
            "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos", "slot_mapping",
        )) if with_ports else ()
    )
    outputs = (
        tuple(_port(name) for name in (
            "query_out", "query_rope_out", "query_norm_out", "kv_cache_out", "kr_cache_out",
        )) if with_ports else ()
    )
    return PhysicalKernelOp(
        (0, 0, 0, "mla_prolog"), ("mla_prolog",), "mla_prolog", abi, (), (), spec,
        0, EMPTY_SLOT, 0, "eager", (), (), input_ports=inputs, output_ports=outputs,
    )


def _simulate(sku: str, op: PhysicalKernelOp) -> tuple[LeafExecutionProgram, float]:
    hw = resolve_hardware_env(sku)
    program = MLA_PROLOG_LEAF.kernel.build_program(op, hw)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, "mla_prolog", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    assert 0 < program.lineage.theoretical_bound.l_star_us <= done.time * 1000 + 1e-9
    return program, done.time


@pytest.mark.parametrize("sku", (_A3, _A3_WIDE))
@pytest.mark.parametrize(("quant", "kv_quant", "nope", "rope"), (
    (WEIGHT_QUANT_BF16, 0, 128, 64),
    (WEIGHT_QUANT_INT8, 3, 128, 64),
    (WEIGHT_QUANT_INT8, 3, 256, 0),
))
def test_a3_do_rope_false_accepts_v4_weight_nz_and_skips_rope_tables(
    sku: str, quant: int, kv_quant: int, nope: int, rope: int,
) -> None:
    op = _prolog_op(
        quant=quant, kv_cache_quant=kv_quant, tokens=4, heads=16, nope=nope, rope=rope,
        do_rope=False, symbol=symbols.MlaPrologV4WeightNz,
    )
    program, _ = _simulate(sku, op)
    assert program.lineage.capture.graph_capturable is True
    assert program.total_work.total_aic_flops > 0
    assert program.memory_delta.l2_hit_bytes > 0
    read_ports = {
        access.operand_port.value.value
        for stage, _ in program.stage_runs()
        for access in stage.hbm_accesses
        if access.direction == "read" and access.operand_port.present
    }
    assert "rope_sin" not in read_ports and "rope_cos" not in read_ports
    if rope == 0:
        assert not any(stage.stage_id.startswith("query_rope_") for stage, _ in program.stage_runs())


@pytest.mark.parametrize(("quant", "do_rope"), (
    (WEIGHT_QUANT_BF16, True),
    (WEIGHT_QUANT_INT8, True),
    (WEIGHT_QUANT_MXFP8, False),
    (WEIGHT_QUANT_FP8, False),
))
def test_a3_still_rejects_v4_with_do_rope_true_and_fp8_quant_modes(quant: int, do_rope: bool) -> None:
    op = _prolog_op(
        quant=quant, tokens=4, heads=16, do_rope=do_rope, symbol=symbols.MlaPrologV4WeightNz,
    )
    with pytest.raises(ValueError, match="mla_prolog_abi_unsupported_on_arch"):
        MLA_PROLOG_LEAF.kernel.build_program(op, resolve_hardware_env(_A3))


@pytest.mark.parametrize(("sku", "quant", "symbol"), (
    (_A3, WEIGHT_QUANT_INT8, symbols.MlaPrologV3WeightNz),
    (_A3_WIDE, WEIGHT_QUANT_INT8, symbols.MlaPrologV3WeightNz),
    (_A5, WEIGHT_QUANT_INT8, symbols.MlaPrologV3WeightNz),
    (_A5, WEIGHT_QUANT_MXFP8, symbols.MlaPrologV4WeightNz),
    (_A5, WEIGHT_QUANT_FP8, symbols.MlaPrologV4WeightNz),
))
def test_quantized_reuse_cq_hits_l2_and_eliminates_redundant_cq_hbm_reads(
    sku: str, quant: int, symbol: str,
) -> None:
    hw = resolve_hardware_env(sku)
    spilled_hw = replace(hw, microarch=Slot.of(replace(hw.microarch.value, l2_bytes=65536)))
    op = _prolog_op(quant=quant, tokens=128, heads=16, symbol=symbol, with_ports=True)
    geom_op = _prolog_op(quant=quant, tokens=128, heads=16, symbol=symbol, with_ports=False)

    hot, hot_ms = _simulate(sku, op)
    cold = MLA_PROLOG_LEAF.kernel.build_program(op, spilled_hw)
    geom = MLA_PROLOG_LEAF.kernel.build_program(geom_op, hw)

    assert hot_ms > 0
    assert hot.memory_delta.l2_hit_bytes > 0
    assert cold.memory_delta.l2_hit_bytes == 0
    assert hot.memory_delta.l2_hit_bytes == geom.memory_delta.l2_hit_bytes

    saved_bytes = cold.total_work.hbm_read_bytes - hot.total_work.hbm_read_bytes
    assert saved_bytes == hot.memory_delta.l2_hit_bytes
    assert 0.05 <= saved_bytes / cold.total_work.hbm_read_bytes <= 0.15

    # Verify cq_norm scratch and mm3_qc_qr activation hit L2 while weight_uq_qr remains an HBM miss.
    mm3_accesses = [
        access for stage, _ in hot.stage_runs()
        if stage.stage_id.startswith("mm3_qc_qr_mte2_aic:")
        for access in stage.hbm_accesses
    ]
    assert mm3_accesses
    act_accesses = [a for a in mm3_accesses if not a.operand_port.present]
    weight_accesses = [a for a in mm3_accesses if a.operand_port == Slot.of(PortName("weight_uq_qr"))]
    assert act_accesses and all(a.hit_bytes > 0 and a.miss_bytes == 0 and a.dram_service_bytes == 0 for a in act_accesses)
    assert weight_accesses and all(a.hit_bytes == 0 and a.miss_bytes > 0 and a.dram_service_bytes > 0 for a in weight_accesses)

    # Conservation: total HBM read/write and L2 hit/miss match stage DirectionalHbmAccess totals.
    read_sum = sum(
        a.dram_service_bytes * mult for stage, mult in hot.stage_runs()
        for a in stage.hbm_accesses if a.direction == "read"
    )
    hit_sum = sum(a.hit_bytes * mult for stage, mult in hot.stage_runs() for a in stage.hbm_accesses)
    miss_sum = sum(a.miss_bytes * mult for stage, mult in hot.stage_runs() for a in stage.hbm_accesses)
    assert read_sum == hot.total_work.hbm_read_bytes == hot.memory_delta.hbm_read_bytes
    assert hit_sum == hot.total_work.l2_bytes == hot.memory_delta.l2_hit_bytes
    assert miss_sum == hot.memory_delta.l2_miss_bytes


@pytest.mark.parametrize(("sku", "quant", "tokens", "heads", "symbol"), (
    (_A3, WEIGHT_QUANT_INT8, 16, 16, symbols.MlaPrologV3WeightNz),
    (_A5, WEIGHT_QUANT_MXFP8, 16, 128, symbols.MlaPrologV4WeightNz),
    (_A5, WEIGHT_QUANT_MXFP8, 8192, 128, symbols.MlaPrologV4WeightNz),
))
def test_aic_cold_reads_respect_cold_aic_hbm_bw_for_split_n_and_split_m(
    sku: str, quant: int, tokens: int, heads: int, symbol: str,
) -> None:
    hw = resolve_hardware_env(sku)
    op = _prolog_op(quant=quant, tokens=tokens, heads=heads, symbol=symbol)
    program = MLA_PROLOG_LEAF.kernel.build_program(op, hw)

    branches = len(program.branches)
    if tokens >= 8192:
        assert branches == hw.microarch.value.aic_count

    mm4_stages = [
        stage for stage, _ in program.branches[0].tile_waves[0].stage_runs()
        if stage.stage_id.startswith("mm4_w_uk_mte2_aic:") and not stage.stage_id.endswith(":handoff")
    ]
    assert mm4_stages
    active_aics = len(mm4_stages) * branches
    cold_bw = hw.cold_aic_hbm_bw(active_aics).value
    caps = {cap.pipe: cap for cap in mm4_stages[0].caps}
    assert caps["hbm_r"].max_rate == pytest.approx(cold_bw / MS_PER_SECOND)
    assert caps["mte2_aic"].max_rate <= cold_bw / (active_aics * MS_PER_SECOND) + 1e-6

    # Verify sensitivity: halving the sealed cold AIC HBM bandwidth halves the mte2_aic and hbm_r caps.
    binding = hw.primitive_binding
    halved_curve = tuple((n, bw / 2.0) for n, bw in binding.mte2_aic_cold_scaling_bps)
    halved_hw = replace(hw, primitive_binding=replace(binding, mte2_aic_cold_scaling_bps=halved_curve))
    halved_program = MLA_PROLOG_LEAF.kernel.build_program(op, halved_hw)
    halved_stage = next(
        stage for stage, _ in halved_program.branches[0].tile_waves[0].stage_runs()
        if stage.stage_id == mm4_stages[0].stage_id
    )
    halved_caps = {cap.pipe: cap for cap in halved_stage.caps}
    assert halved_caps["hbm_r"].max_rate == pytest.approx(caps["hbm_r"].max_rate / 2.0)
    assert halved_caps["mte2_aic"].max_rate == pytest.approx(caps["mte2_aic"].max_rate / 2.0)
