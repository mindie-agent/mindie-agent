# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline white-box physics tests for Wave 2B GDN, Qwen4 PLE Conv, and Gemma-4 v_norm."""

from __future__ import annotations

from math import ceil
from typing import Literal

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.qwen4_exp import lower_ple_logical
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import GdnParams, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.linear_attention.leaf import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _gdn_decode_op(
    lengths: tuple[int, ...],
    *,
    symbol: str,
    hv: int = 16,
    hk: int = 8,
    dk: int = 128,
    dv: int = 128,
    use_initial_state: bool = True,
    output_final_state: bool = True,
) -> PhysicalKernelOp:
    spec = RecurrentKernelSpec(
        variant="gdn_decode",
        lengths=lengths,
        gdn_launch_lengths=lengths,
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(
            GdnParams(
                hq=hk, hk=hk, hv=hv, dk=dk, dv=dv,
                use_initial_state=use_initial_state,
                output_final_state=output_final_state,
            )
        ),
    )
    launch: Literal["fla_npu", "aclnn"] = "fla_npu" if symbol == symbols.RecurrentGatedDeltaRuleV2 else "aclnn"
    abi = ResolvedAbiCapability("ascend_gdn_decode", symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "s0.l0.decode_recurrent_scan"), ("s0.l0.decode_recurrent_scan",),
        "linear_attention", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _standalone_op(impl: str, spec: RecurrentKernelSpec) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, impl, True, EMPTY_SLOT, "triton", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, f"s0.l0.{impl}"), (f"s0.l0.{impl}",),
        "linear_attention", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


@pytest.mark.parametrize("symbol", [symbols.RecurrentGatedDeltaRuleV2, symbols.RecurrentGatedDeltaRule])
def test_gdn_decode_wb08_barriers_ub_copy_and_active_core_hbm_scaling(symbol: str) -> None:
    op = _gdn_decode_op((2,), symbol=symbol, hv=16, hk=8, dk=128, dv=128)
    hw_a3 = resolve_hardware_env(_A3)
    hw_a5 = resolve_hardware_env(_A5)
    prog_a3 = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw_a3)
    prog_a5 = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw_a5)

    # 1. A3 11 PipeBarriers (8 update + 3 query_dot) and A5 8 PipeBarriers (6 update + 2 query_dot).
    a3_barrier_ms = hw_a3.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value / 1_000_000
    a3_runs = list(prog_a3.stage_runs())
    a3_updates = [s for s, _ in a3_runs if s.stage_id.endswith(".update")]
    a3_queries = [s for s, _ in a3_runs if s.stage_id.endswith(".query_dot")]
    assert len(a3_updates) == len(a3_queries) >= 2
    assert all(u.latency_ms + q.latency_ms == pytest.approx(11 * a3_barrier_ms) for u, q in zip(a3_updates, a3_queries, strict=True))

    a5_barrier_ms = (1_000_000_000 / hw_a5.microarch.value.clock_hz) / 1_000_000
    a5_runs = list(prog_a5.stage_runs())
    a5_updates = [s for s, _ in a5_runs if s.stage_id.endswith(".update")]
    a5_queries = [s for s, _ in a5_runs if s.stage_id.endswith(".query_dot")]
    assert len(a5_updates) == len(a5_queries) >= 2
    assert all(u.latency_ms + q.latency_ms == pytest.approx(8 * a5_barrier_ms) for u, q in zip(a5_updates, a5_queries, strict=True))

    # 2. A5 emits state_ub_load and state_ub_store (32 KiB per 128x64 tile / 64 KiB per full 128x128 head).
    ub_loads = [s for s, _ in a5_runs if s.stage_id == "state_ub_load"]
    ub_stores = [s for s, _ in a5_runs if s.stage_id.endswith(".state_ub_store")]
    assert ub_loads and ub_stores
    per_head_bytes = 16 * 128 * 128 * 4
    assert sum(t.amount for s in ub_loads for t in s.work.extended if t.pipe == "ub_read_bytes") == per_head_bytes
    assert sum(t.amount for s in ub_stores for t in s.work.extended if t.pipe == "ub_write_bytes") == 2 * per_head_bytes
    total_ext = {t.pipe: t.amount for t in prog_a5.total_work.extended}
    assert total_ext["ub_read_bytes"] == 3 * per_head_bytes
    assert total_ext["ub_write_bytes"] == 3 * per_head_bytes

    # 3. Active-core HBM scaling: B=1, NV=16 occupies 16/64 AIVs on A5 (25%) and 16/48 on A3 (33.3%).
    for hw, prog in ((hw_a3, prog_a3), (hw_a5, prog_a5)):
        arch = hw.microarch.value
        ratio = 16 / arch.aiv_count
        runs = list(prog.stage_runs())
        state_loads = [s for s, _ in runs if s.stage_id == "load_state_tile"]
        checkpoints = [s for s, _ in runs if s.stage_id.endswith(".checkpoint")]
        assert state_loads and checkpoints
        base_r = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
        base_w = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(arch.hbm_write_gbps * 1e9)
        for load in state_loads:
            row = int(load.work.hbm_read_bytes) // len(load.placement[0].units)
            gather = hw.gather_cold_bw(row)
            expected_r = (min(base_r, gather.value) if gather.found else base_r) * ratio / 1000
            hbm_r_cap = next(c.max_rate for c in load.caps if c.pipe == "hbm_r")
            assert hbm_r_cap == pytest.approx(expected_r)
        for ckpt in checkpoints:
            row = int(ckpt.work.hbm_write_bytes) // len(ckpt.placement[0].units)
            scatter = hw.gather_cold_bw(row, scatter=True)
            expected_w = (min(base_w, scatter.value) if scatter.found else base_w) * ratio / 1000
            hbm_w_cap = next(c.max_rate for c in ckpt.caps if c.pipe == "hbm_w")
            assert hbm_w_cap == pytest.approx(expected_w)
        assert lower_leaf_program(prog, hw).program is not None

    # 4. Arch22 RecurrentGatedDeltaRule accounts for CopyInGamaBeta NV amplification.
    if symbol == symbols.RecurrentGatedDeltaRule:
        gb_stages = [s for s, _ in a3_runs if s.stage_id == "gama_beta_load"]
        assert len(gb_stages) == 1
        assert gb_stages[0].work.hbm_read_bytes == 16 * 2 * 16 * (4 + 2)


@pytest.mark.parametrize("sku", [_A3, _A5])
@pytest.mark.parametrize("symbol", [symbols.RecurrentGatedDeltaRuleV2, symbols.RecurrentGatedDeltaRule])
def test_gdn_decode_state_read_1x_and_write_tq_x_on_linear_attention_leaf(sku: str, symbol: str) -> None:
    hw = resolve_hardware_env(sku)
    tq, hv = 4, 16
    state_bytes = hv * 128 * 128 * 4
    op = _gdn_decode_op((tq,), symbol=symbol, hv=hv, hk=8, use_initial_state=False, output_final_state=False)
    prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
    runs = list(prog.stage_runs())
    read_bytes = sum(s.work.hbm_read_bytes * n for s, n in runs if s.stage_id == "load_state_tile")
    write_bytes = sum(s.work.hbm_write_bytes * n for s, n in runs if s.stage_id.endswith(".checkpoint"))
    assert read_bytes == state_bytes
    assert write_bytes == tq * state_bytes


@pytest.mark.parametrize("sku", [_A3, _A5])
def test_fla_prefill_standalone_kernels_placement_fp32_wy_and_1x_h0(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64",
        lengths=(4096,),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(16, 16, 32, 128, 128, chunk_size=64, bt=64)),
    )
    chunks = 4096 // 64
    state_elems = 32 * 128 * 128

    # 1. recompute_w_u_fwd_kernel uses IEEE FP32 Cube (4x slower on A3, 16x on A5 vs BF16).
    wy_prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(_standalone_op("recompute_w_u_fwd_kernel", spec), hw)
    assert wy_prog.total_work.aic_flops[0][0] == "fp32"
    wy_flops = wy_prog.total_work.total_aic_flops
    assert wy_prog.lineage.theoretical_bound.compute_floor_us >= wy_flops / (hw.native_cube_peak_tflops("fp32") * 1e6) - 1e-6

    # 2. chunk_gated_delta_rule_fwd_kernel_h_blockdim64 reads 1x h0 (not 64x!) and writes chunks x BF16 h + 1x FP32 ht.
    h_prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(
        _standalone_op("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", spec), hw,
    )
    h_token_read = 4096 * 32 * (2 * 128 + 128) * 2 + 4096 * 32 * 4
    expected_h_read = state_elems * 4 + h_token_read
    expected_h_write = chunks * state_elems * 2 + state_elems * 4 + 4096 * 32 * 128 * 2
    assert h_prog.total_work.hbm_read_bytes == expected_h_read
    assert h_prog.total_work.hbm_write_bytes == expected_h_write
    assert h_prog.total_work.hbm_read_bytes - h_token_read == state_elems * 4
    assert h_prog.total_work.hbm_read_bytes < chunks * state_elems * 4

    # 3. chunk_fwd_kernel_o reads BF16 h (2B/elem, not FP32 4B/elem).
    o_prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(_standalone_op("chunk_fwd_kernel_o", spec), hw)
    expected_o_read = chunks * state_elems * 2 + 4096 * 32 * (2 * 128 + 128) * 2 + 4096 * 32 * 4
    assert o_prog.total_work.hbm_read_bytes == expected_o_read

    # 4. chunk_scaled_dot_kkt_fwd_kernel reads 1x K (not 2x K).
    kkt_prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(
        _standalone_op("chunk_scaled_dot_kkt_fwd_kernel", spec), hw,
    )
    assert kkt_prog.total_work.hbm_read_bytes == 4096 * 32 * 128 * 2 + 4096 * 32 * (2 + 4)

    # 5. All standalone kernels carry PipePlacement, PipeCapTerms, mte1/fixpipe/mte2_aic, and lower cleanly.
    for prog in (wy_prog, h_prog, o_prog, kkt_prog):
        (stage,) = prog.stages
        assert stage.placement
        assert stage.caps
        assert stage.work.mte1_bytes > 0 and stage.work.fixpipe_bytes > 0 and stage.work.mte2_aic_bytes > 0
        assert lower_leaf_program(prog, hw).program is not None


def test_a3_cann_chunk_gdn_stages_intermediates_through_gm() -> None:
    hw = resolve_hardware_env(_A3)
    spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64",
        lengths=(128,),
        dtype=DTypeCode.BF16,
        state_dtype=DTypeCode.FP32,
        gdn=Slot.of(GdnParams(8, 8, 16, 128, 128, chunk_size=64, bt=64)),
    )
    abi = ResolvedAbiCapability("gdn_prefill_fla_chunk64_external_qk_kv", symbols.ChunkGatedDeltaRule, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = PhysicalKernelOp(
        (0, 0, 0, "s0.l0.gdn_prefill"), ("s0.l0.gdn_prefill",),
        "linear_attention", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )
    prog = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
    stage_ids = {s.stage_id for s, _ in prog.stage_runs()}
    assert {"store_wy", "reload_wy", "store_value_correction", "reload_value_correction"} <= stage_ids
    assert prog.memory_delta.workspace_peak_bytes >= 16 * 64 * (128 + 2 * 128) * 2


@pytest.mark.parametrize("sku", [_A3, _A5])
def test_qwen4_ple_conv_preserves_batch_silu_and_spec_second_writeback_kernel(sku: str) -> None:
    reg = DefaultLeafFamilyRegistry()

    # 1. Decode B=16 preserves lengths=(1,)*16, enables SiLU, and avoids 16x serial batch=1 collapse.
    dec_case = compose_case("qwen3.8-flash-next", sku, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "dp": 1, "ep": 1, "quant": "bf16",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })
    _, dec_env, _, dec_plan = compile_origin_step(
        dec_case, StepRequest("decode", 1, 128, 16, scope="model", admission_mode=_PROBE),
    )
    dec_plan.validate_executable_abis()
    assert dec_plan.verify_work_conservation().value.is_clean
    (dec_conv,) = (k for k in dec_plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l1.ple_short_conv_t0")
    assert isinstance(dec_conv.spec, RecurrentKernelSpec)
    assert dec_conv.spec.lengths == (1,) * 16
    assert dec_conv.spec.causal_conv.value.activation == "silu"
    dec_target = leaf_occurrence(dec_conv, reg)
    dec_prog = reg.lookup(dec_target).kernel.build_program(dec_target, dec_env.hardware)
    dec_conv_runs = [(s, n) for s, n in dec_prog.stage_runs() if s.stage_id == "convolution"]
    assert len(dec_conv_runs) == 1 and dec_conv_runs[0][1] == 1
    assert len(dec_conv_runs[0][0].placement[0].units) >= min(dec_env.hardware.microarch.value.aiv_count, 48)
    expected_alu, expected_sfu = dec_conv.spec.causal_conv.value.rolling_work(16)
    assert expected_sfu == 2 * 16 * dec_conv.spec.causal_conv.value.channels
    assert dec_conv_runs[0][0].work.total_aiv_ops == expected_alu + expected_sfu

    # 2. Speculative decode (B=4, T=4) models _ple_conv_spec_kernel + _ple_conv_spec_writeback_kernel (2 launches).
    spec_case = compose_case("qwen3.8-flash-next", sku, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "dp": 1, "ep": 1, "quant": "bf16",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
        "spec_method": "mtp", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
    })
    _, spec_env, _, spec_plan = compile_origin_step(
        spec_case, StepRequest("decode", 4, 128, 4, scope="model", admission_mode=_PROBE),
    )
    spec_plan.validate_executable_abis()
    assert spec_plan.verify_work_conservation().value.is_clean
    (spec_conv,) = (k for k in spec_plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l1.ple_short_conv_t0")
    assert isinstance(spec_conv.spec, RecurrentKernelSpec)
    assert spec_conv.spec.lengths == (4, 4, 4, 4)
    assert spec_conv.spec.causal_conv.value.activation == "silu"
    assert spec_conv.spec.causal_conv.value.state_history_slots == 6
    spec_target = leaf_occurrence(spec_conv, reg)
    spec_prog = reg.lookup(spec_target).kernel.build_program(spec_target, spec_env.hardware)
    spec_stage_ids = {s.stage_id for s, _ in spec_prog.stage_runs()}
    assert {"spec_writeback_launch", "spec_writeback_read", "state_writeback"} <= spec_stage_ids
    assert spec_prog.floor.minimum_ms == pytest.approx(2 * dec_prog.floor.minimum_ms)
    assert lower_leaf_program(spec_prog, spec_env.hardware).program is not None

    # 3. Prefill multi-request PLE preserves per-request lengths and SiLU activation.
    layer = dec_case.model.layer_plans[dec_case.model.engram.value.tables[0].layer_id]
    views = (RequestView("r0", 64, 0, True, "prefill"), RequestView("r1", 32, 0, True, "prefill"))
    ops, exit_id = lower_ple_logical(
        prefix="ple", plan=layer, stage=0, deps="residual", model=dec_case.model,
        parallel=ParallelSpec(), quant=dec_case.model.quant.value, mode="prefill",
        padded_tokens=96, views=views, runtime=Slot.of(dec_case.runtime),
    )
    conv_node = next(op for op in ops if op.op_id == exit_id)
    conv_spec = conv_node.execution.kernels.value.recurrent.value
    assert conv_spec.lengths == (64, 32)
    assert conv_spec.causal_conv.value.activation == "silu"


@pytest.mark.parametrize(("model", "ep"), [("gemma-4-31b", 1), ("gemma-4-26b-a4b", 4)])
@pytest.mark.parametrize("sku", [_A3, _A5])
def test_gemma4_v_norm_present_ordered_and_zero_dangling_dependencies(model: str, ep: int, sku: str) -> None:
    case = compose_case(model, sku, options={
        "admission_mode": _PROBE, "language_model_only": True,
        "layers": 6, "tp": 4, "ep": ep, "quant": "bf16", "sp": False,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    _, _, _, plan = compile_origin_step(
        case, StepRequest("decode", 1, 128, 2, scope="model", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    kernels = plan.kernels_by_rank[0][1]
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    order = {k.occurrence_key[-1]: idx for idx, k in enumerate(kernels)}
    for layer in range(6):
        v_id = f"s0.l{layer}.v_norm"
        assert v_id in by_id
        assert by_id[v_id].abi_binding.device_kernel_expansion == ("RmsNorm",)
        assert order[f"s0.l{layer}.rope"] < order[v_id] < order[f"s0.l{layer}.kv_cache_store"]
    dangling = [
        (oid, dep)
        for oid, k in by_id.items()
        for dep in k.data_deps
        if dep.endswith(".v_norm") and dep not in by_id
    ]
    assert not dangling
    # Sanity check: each non-shared layer has exactly one v_norm occurrence (never duplicated).
    assert sum(1 for k in kernels if k.occurrence_key[-1].endswith(".v_norm")) == ceil(6)
