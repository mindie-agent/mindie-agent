# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline white-box physics tests for WB-11 rotary, QKV rope cache, and MoE routing."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    LeafKernelSpec,
    MoeRoutingKernelSpec,
    MRopeSectionConfig,
    RotaryParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.moe_routing import leaf as moe_leaf
from mindie_agent.sim.prediction.operators.rotary import common as rotary_common
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import dtype_bytes

pytestmark = pytest.mark.tier0
_A3, _A3_9362, _A5 = "Ascend910_9382", "Ascend910_9362", "Ascend950DT_9582"


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    code = parse_dtype_code(dtype)
    size = ceil(prod(shape) * dtype_bytes(code))
    return TensorPortContract(name, "ND", code, shape, shape, size, size)


def _op(
    family: str, impl: str, symbol: str, spec: LeafKernelSpec, *,
    inputs: tuple[TensorPortContract, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "wb11"), ("wb11",), family, abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs,
    )


def _active_cores(program) -> set[int]:
    return {unit for stage in program.stages for p in stage.placement for unit in p.units}


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_rotary_and_mrope_remove_first_issue_double_count(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    inflated = replace(hw.dispatch_envelope.value, aiv_first_issue_ms=0.5, aiv_min_block_floor_ms=0.25)
    hw_inflated = replace(hw, primitive_binding=replace(hw.primitive_binding, dispatch_envelope=Slot.of(inflated)))
    partial_op = _op(
        "rotary", rotary_common.ABI_IMPLEMENTATION, rotary_common.ACLNN_SYMBOL,
        VectorNormKernelSpec(
            variant="inplace_partial_rotary_mul", rows=1, width=32 * 64,
            rotary=Slot.of(RotaryParams(64, 64, 32, 128, coefficient_dtype=DTypeCode.FP32, partial_inplace=True)),
        ),
        inputs=(_port("x", (1, 32, 64)), _port("cos", (1, 64), "fp32"), _port("sin", (1, 64), "fp32")),
        outputs=(_port("y", (1, 32, 64)),),
    )
    mrope_op = _op(
        "rotary", rotary_common.CACHE_ABI, rotary_common.CACHE_ABI,
        VectorNormKernelSpec(
            variant="rotary_embedding", rows=4, width=16 * 128,
            rotary=Slot.of(RotaryParams(128, 128, 16, 128, mrope=Slot.of(MRopeSectionConfig((16, 24, 24))))),
        ),
        inputs=(
            _port("query", (4, 16, 128)), _port("key", (4, 4, 128)),
            _port("positions", (3, 4), "int64"), _port("cos_sin_cache", (128, 128), "bf16"),
        ),
        outputs=(_port("out_q", (4, 16, 128)), _port("out_k", (4, 4, 128))),
    )
    for op in (partial_op, mrope_op):
        base = rotary_common.RotaryPhysics().build_program(op, hw)
        changed = rotary_common.RotaryPhysics().build_program(op, hw_inflated)
        assert base.floor.setup_ms == 0.0 and base.floor.provenance != "p15_dispatch_envelope"
        assert base.floor == changed.floor
        assert [s.latency_ms for s in base.stages] == [s.latency_ms for s in changed.stages]
    vc = [s for s in rotary_common.RotaryPhysics().build_program(mrope_op, hw).stages if s.stage_id.startswith("viewcopy_load_")]
    assert len(vc) == 2 and all(s.latency_ms == 0.0 for s in vc)


@pytest.mark.parametrize(("impl", "symbol", "variant", "partial"), (
    (rotary_common.ABI_IMPLEMENTATION, rotary_common.ACLNN_SYMBOL, "inplace_partial_rotary_mul", True),
    (rotary_common.IMPLEMENTATION, rotary_common.ROTARY_ACLNN_SYMBOL, "rotary_embedding", False),
))
def test_rotary_a3_token_only_vs_a5_head_split_and_fp32_cossin(
    impl: str, symbol: str, variant: str, partial: bool,
) -> None:
    row_dim = 64 if partial else 128
    rotary = Slot.of(RotaryParams(64, 64, 64, 128, coefficient_dtype=DTypeCode.BF16, partial_inplace=partial))
    op_bs1 = _op(
        "rotary", impl, symbol,
        VectorNormKernelSpec(variant=variant, rows=1, width=64 * row_dim, rotary=rotary),
        inputs=(_port("x", (1, 64, row_dim)), _port("cos", (1, 64), "fp32"), _port("sin", (1, 64), "fp32")),
        outputs=(_port("y", (1, 64, row_dim)),),
    )
    for a3_sku in (_A3, _A3_9362):
        prog_a3 = rotary_common.RotaryPhysics().build_program(op_bs1, resolve_hardware_env(a3_sku))
        assert len(_active_cores(prog_a3)) == 1
        coeff_logical = sum(
            a.logical_bytes for s in prog_a3.stages for a in s.hbm_accesses
            if a.operand_port.present and a.operand_port.value.value in {"cos", "sin"}
        )
        assert coeff_logical == 2 * 64 * 4
    assert len(_active_cores(rotary_common.RotaryPhysics().build_program(op_bs1, resolve_hardware_env(_A5)))) == 64

    op_bs64 = replace(
        op_bs1, spec=replace(op_bs1.spec, rows=64),
        input_ports=(_port("x", (64, 64, row_dim)), _port("cos", (64, 64), "fp32"), _port("sin", (64, 64), "fp32")),
        output_ports=(_port("y", (64, 64, row_dim)),),
    )
    assert len(_active_cores(rotary_common.RotaryPhysics().build_program(op_bs64, resolve_hardware_env(_A3)))) == 48


def test_qkv_rmsnorm_rope_cache_a3_mpmd_vs_a5_token_only_and_pa_nz_scatter() -> None:
    spec = VectorNormKernelSpec(
        variant="rotary_embedding", rows=1, width=80 * 128, num_heads=64, head_dim=128,
        rotary=Slot.of(RotaryParams(128, 128, 64, 128, coefficient_dtype=DTypeCode.BF16)),
    )
    op = _op(
        "rotary", "QkvRmsNormRopeCache", "aclnnQkvRmsNormRopeCache", spec,
        inputs=(
            _port("qkv", (1, 80 * 128)), _port("gamma_q", (128,)), _port("gamma_k", (128,)),
            _port("cos", (1, 128)), _port("sin", (1, 128)), _port("index", (1,), "int64"),
        ),
        outputs=(_port("q_out", (1, 64 * 128)), _port("k_cache", (16, 64, 128, 16)), _port("v_cache", (16, 64, 128, 16))),
    )
    assert DefaultLeafFamilyRegistry().lookup(op).family_name == "rotary"
    hw_9362, hw_a3, hw_a5 = resolve_hardware_env(_A3_9362), resolve_hardware_env(_A3), resolve_hardware_env(_A5)
    prog_9362, prog_a3, prog_a5 = (rotary_common.RotaryPhysics().build_program(op, hw) for hw in (hw_9362, hw_a3, hw_a5))
    assert len(_active_cores(prog_9362)) == 39 and len(_active_cores(prog_a3)) == 39
    assert len(_active_cores(prog_a5)) == 1 and prog_a3.floor.setup_ms == prog_a5.floor.setup_ms == 0.0
    op_bs6 = replace(op, spec=replace(spec, rows=6), input_ports=(_port("qkv", (6, 80 * 128)), *op.input_ports[1:]))
    assert len(_active_cores(rotary_common.RotaryPhysics().build_program(op_bs6, hw_a3))) == 48
    assert len(_active_cores(rotary_common.RotaryPhysics().build_program(op_bs6, hw_a5))) == 6

    scatter_stage = next(s for s in prog_a5.stages if s.stage_id == "scatter_pa_nz_kv_cache")
    kv_logical = 2 * 8 * 128 * 2
    assert sum(a.logical_bytes for a in scatter_stage.hbm_accesses) == kv_logical
    assert sum(a.dram_service_bytes for a in scatter_stage.hbm_accesses) == (
        (kv_logical // 32) * max(32, hw_a5.microarch.value.l2_sector_bytes)
    )
    scatter_bw = hw_a5.gather_cold_bw(32, scatter=True).value
    assert next(c.max_rate for c in scatter_stage.caps if c.pipe == "hbm_w") == pytest.approx(
        scatter_bw / (hw_a5.microarch.value.aiv_count * 1000)
    )
    engine = _typed_engine(hw_a5, (op,))
    done = lower_leaf_program(prog_a5, hw_a5).start(engine, "qkv_cache", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time is not None and prog_a5.lineage.theoretical_bound.l_star_us <= done.time * 1000


def test_a5_moe_init_routing_v3_fullload_quant_gate_sync_and_workspace() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    ub_a5 = hw_a5.microarch.value.ub_bytes
    for qm in (moe_leaf.QUANT_MODE_UNQUANT, moe_leaf.QUANT_MODE_STATIC,
               moe_leaf.QUANT_MODE_DYNAMIC, moe_leaf.QUANT_MODE_INT4_DYNAMIC):
        assert moe_leaf.select_moe_init_routing_tiling(
            tokens=1, top_k=8, cols=7168, experts=256, elem_bytes=2,
            arch_family="A5", aiv_core_num=64, total_ub_bytes=ub_a5, quant_mode=qm,
        ).is_fullload is True
    for qm in (moe_leaf.QUANT_MODE_MXFP8_E5M2, moe_leaf.QUANT_MODE_MXFP8_E4M3FN, moe_leaf.QUANT_MODE_HIF8_CAST,
               moe_leaf.QUANT_MODE_HIF8_PERTOKEN, moe_leaf.QUANT_MODE_MXFP4_E2M1, moe_leaf.QUANT_MODE_HIF4):
        dec = moe_leaf.select_moe_init_routing_tiling(
            tokens=1, top_k=8, cols=7168, experts=256, elem_bytes=2,
            arch_family="A5", aiv_core_num=64, total_ub_bytes=ub_a5, quant_mode=qm,
        )
        assert dec.is_fullload is False and dec.emitted_mode == "arch35_vbs_one_core"
    assert moe_leaf.select_moe_init_routing_tiling(
        tokens=1, top_k=8, cols=7168, experts=256, elem_bytes=1,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=ub_a5,
        quant_mode=moe_leaf.QUANT_MODE_UNQUANT, input_dtype="fp8_e4m3fn",
    ).is_fullload is False

    spec_mxfp8 = MoeRoutingKernelSpec(
        variant="moe_init_routing_v3", tokens=1, hidden_size=7168, num_experts=256, top_k=8,
        quant_mode="dynamic_mxfp8", dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP8_E4M3,
    )
    prog = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3, spec_mxfp8), hw_a5)
    barrier_ms = hw_a5.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / 1e6
    ws_sync = next(s for s in prog.stages if s.stage_id == "routing_workspace_sync")
    assert 3 <= round(ws_sync.latency_ms / barrier_ms) <= 4
    assert prog.memory_delta.workspace_peak_bytes >= 20 * 1 * 8
    assert sum(a.logical_bytes for a in ws_sync.hbm_accesses) >= 20 * 1 * 8

    spec_a3 = MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=1, hidden_size=2048, num_experts=64, top_k=8)
    prog_a3 = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3, spec_a3), resolve_hardware_env(_A3))
    assert 8 * 64 in [a.logical_bytes for a in next(s for s in prog_a3.stages if s.stage_id == "store").hbm_accesses]


def test_moe_init_routing_v3_multicore_sort_block0_and_a3_fullload_coutsort() -> None:
    hw_a5, hw_a3 = resolve_hardware_env(_A5), resolve_hardware_env(_A3)
    spec_prefill = MoeRoutingKernelSpec(
        variant="moe_init_routing_v3", tokens=4096, hidden_size=7168, num_experts=256, top_k=8,
        quant_mode="dynamic_mxfp8", dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP8_E4M3,
    )
    prog = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3, spec_prefill), hw_a5)
    sort_stage = next(s for s in prog.stages if s.stage_id == "sort_expert_ids")
    sort_out = next(s for s in prog.stages if s.stage_id == "sort_out_block0")
    ws_sync = next(s for s in prog.stages if s.stage_id == "routing_workspace_sync")
    barrier_ms = hw_a5.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value / 1e6
    assert len(sort_stage.placement[0].units) > 1 and len(sort_out.placement[0].units) == 1
    assert 5 <= round(ws_sync.latency_ms / barrier_ms) <= 7

    a3_fl = moe_leaf.select_moe_init_routing_tiling(
        tokens=1, top_k=8, cols=2048, experts=64, elem_bytes=2,
        arch_family="A3", aiv_core_num=48, total_ub_bytes=hw_a3.microarch.value.ub_bytes,
    )
    assert a3_fl.is_fullload is True and a3_fl.emitted_mode == "arch22_ordinary_fullload"
    a3_cs = moe_leaf.select_moe_init_routing_tiling(
        tokens=960, top_k=8, cols=2048, experts=256, elem_bytes=2,
        arch_family="A3", aiv_core_num=48, total_ub_bytes=hw_a3.microarch.value.ub_bytes,
        expert_start=0, expert_end=32,
    )
    assert a3_cs.counting_sort_mode == "fullload" and a3_cs.sort_core_num == 48


def test_moe_gating_deepseek_group_renorm_sigmoid_and_finalize_ports() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    ds_spec = MoeRoutingKernelSpec(
        variant="moe_gating_topk", tokens=4, num_experts=256, top_k=8,
        group_count=8, group_topk=4, norm_type="sigmoid", has_correction_bias=True, renormalize=True,
    )
    ds_prog = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", "moe_gating_topk", "aclnnMoeGatingTopK", ds_spec), hw_a5)
    assert next(s for s in ds_prog.stages if s.stage_id == "score").work.total_aiv_ops == 4 * (5 * 256)
    ug_prog = moe_leaf.MoeRoutingLeaf().build_program(
        _op("moe_routing", "moe_gating_topk", "aclnnMoeGatingTopK", replace(ds_spec, group_count=1, group_topk=1)), hw_a5,
    )
    assert (
        next(s for s in ds_prog.stages if s.stage_id == "expert_topk").latency_ms
        < next(s for s in ug_prog.stages if s.stage_id == "expert_topk").latency_ms
    )

    sm_renorm = MoeRoutingKernelSpec(
        variant="moe_gating_topk", tokens=4, num_experts=128, top_k=8, norm_type="softmax", renormalize=True,
    )
    p_renorm = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", "moe_gating_topk", "aclnnMoeGatingTopK", sm_renorm), hw_a5)
    p_full = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", "moe_gating_topk", "aclnnMoeGatingTopK", replace(sm_renorm, renormalize=False)), hw_a5)
    order = [s.stage_id for s in p_renorm.stages]
    assert order.index("expert_topk") < order.index("softmax_topk")
    assert (
        next(s for s in p_full.stages if s.stage_id == "score").work.total_aiv_ops
        / next(s for s in p_renorm.stages if s.stage_id == "softmax_topk").work.total_aiv_ops
    ) >= 10.0

    fin_spec = MoeRoutingKernelSpec(variant="moe_unpermute_finalize", tokens=4, hidden_size=256, num_experts=16, top_k=2)
    base_in = (_port("expanded_x", (8, 256)), _port("expanded_row_idx", (8,), "int32"), _port("scales", (4, 2), "fp32"))
    ext_in = (
        *base_in, _port("skip1", (4, 256)), _port("skip2", (4, 256)),
        _port("bias", (16, 256)), _port("expert_idx", (4, 2), "int32"), _port("dequant_scales", (8, 8), "fp32"),
    )
    out = (_port("y", (4, 256)),)
    p_base = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", "moe_unpermute_finalize", "aclnnMoeFinalizeRoutingV2", fin_spec, inputs=base_in, outputs=out), hw_a5)
    p_ext = moe_leaf.MoeRoutingLeaf().build_program(_op("moe_routing", "moe_unpermute_finalize", "aclnnMoeFinalizeRoutingV2", fin_spec, inputs=ext_in, outputs=out), hw_a5)
    assert p_ext.total_work.hbm_read_bytes > p_base.total_work.hbm_read_bytes
    assert p_ext.total_work.total_aiv_ops > p_base.total_work.total_aiv_ops


def test_topk_atomic_histogram_single_logical_payload_at_atomic_rmw_rate() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    spec = MoeRoutingKernelSpec(tokens=2, num_experts=131_072, top_k=1024, dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16)
    op = _op(
        "moe_routing", symbols.Topk, symbols.Topk, spec,
        inputs=(_port("x", (2, 131_072)),),
        outputs=(_port("values", (2, 1024)), _port("indices", (2, 1024), "int64")),
    )
    combine = next(s for s in moe_leaf.MoeRoutingLeaf().build_program(op, hw_a5).stages if s.stage_id == "combine_histograms")
    expected_atomic_bytes = 2 * ceil(131_072 / 7680) * (2 * 256 * 4)
    assert all(a.direction == "write" for a in combine.hbm_accesses)
    assert sum(a.logical_bytes for a in combine.hbm_accesses) == expected_atomic_bytes
    expected_rate = hw_a5.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value / 1000
    assert next(c.max_rate for c in combine.caps if c.pipe == "hbm_w") == pytest.approx(expected_rate)
