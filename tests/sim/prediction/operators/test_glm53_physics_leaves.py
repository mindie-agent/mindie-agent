# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay native decode leaves selected by the catalog and CANN ABI resolver."""

import os
from dataclasses import replace
from importlib import import_module

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.physical_plan import abi_cube_work
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.hyper_connections.leaf import (
    HYPER_CONNECTIONS_DESCRIPTOR,
)
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _decode_kernels(sku, model):
    is_glm = model == "glm-5.3-flash"
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=4),
        parallel=ParallelSpec(
            tp=2,
            dp=2,
            ep=4,
            sp=True if is_glm else UNSET,
            shared_expert_dp=True if is_glm else UNSET,
        ),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin="rc1"),
        opt=OptimizationSpec(
            quant="w8a8_mxfp8" if sku == _A5 else "w8a8",
            kv_cache_dtype="bf16",
            flashcomm1=True if is_glm else UNSET,
            npugraph_ex=True if is_glm else UNSET,
            fused_mc2=3 if (is_glm and sku == _A5) else UNSET,
        ),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=8, ctx=4096))
    plan = admit_and_compile_step(step, evaluate=False).physical_plan
    return plan.hardware_env, plan.kernels_by_rank[0][1]


@pytest.fixture(scope="module", params=(_A3, _A5))
def glm(request):
    return _decode_kernels(request.param, "glm-5.3-flash")


def _program(plan, symbol):
    hw, kernels = plan
    registry = DefaultLeafFamilyRegistry()
    op = leaf_occurrence(next(k for k in kernels if k.abi_binding.aclnn_symbol == symbol), registry)
    leaf = registry.lookup(op).kernel
    return op, leaf.build_program(op, hw)


def test_hc_pre_sinkhorn_twenty(glm):
    hw, _ = glm
    assert symbols.Sigmoid not in HYPER_CONNECTIONS_DESCRIPTOR.owned_implementation_ids
    op, program = _program(glm, "_C_ascend.hc_pre")
    params = op.spec.mhc.value
    assert (params.hc_mult, params.sinkhorn_iters) == (4, 20)
    assert program.floor.minimum_ms == dict(hw.microarch.value.invocation_floors_ms)["cube"]
    stages = [s for s, _ in program.stage_runs() if "sinkhorn" in s.stage_id]
    assert stages and all(s.latency_ms > 0 and s.placement for s in stages)
    fewer = replace(op, spec=replace(op.spec, mhc=Slot.of(replace(params, sinkhorn_iters=1))))
    short = HYPER_CONNECTIONS_DESCRIPTOR.kernel.build_program(fewer, hw)
    assert max(s.latency_ms for s, _ in short.stage_runs() if "sinkhorn" in s.stage_id) < max(s.latency_ms for s in stages)


def test_key_pool_owner_handoff(glm):
    hw, _ = glm
    op, program = _program(glm, symbols.KeyPool)
    stages = {s.stage_id: s for s in program.stages}
    proj = stages["key_gate_projection"]
    assert len(next(p.units for p in proj.placement if p.pipe == "aic")) == 2
    assert stages["projection_ready"].latency_ms == hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / 1e6
    assert proj.work.fixpipe_bytes == 2 * op.spec.query_tokens * op.spec.index_dim * 4
    assert stages["advance_token_ring"].work.total_aiv_ops > 0
    assert program.useful_flops.value == abi_cube_work(op)


def test_pooled_score_radix_and_gather(glm):
    hw, _ = glm
    op, program = _program(glm, symbols.PoolKeyIndexer)
    stages = {s.stage_id: s for s in program.stages}
    assert stages["scan_score_tiles"].work.total_aic_flops > 0
    assert stages["pool_radix_topk"].latency_ms > 0
    assert stages["scores_ready"].latency_ms > 0
    assert any(cap.pipe == "hbm_r" and cap.max_rate > 0 for cap in stages["scan_score_tiles"].caps)
    params = op.spec.pool_indexer.value
    assert program.useful_flops.value[0][1] == params.arithmetic(op.spec.index_heads, op.spec.index_dim)[0]
    for delta in (0, -1):
        width = params.sparse_count + delta
        pool = replace(params, scanned_pools_by_wave=(width,), physical_rows=2, wave_rows=2)
        variant = replace(op, spec=replace(op.spec, pool_indexer=Slot.of(pool), query_tokens=2, scanned_rows=width,
                                           request_spans=((1, width * op.spec.compress_ratio), (1, 0))))
        actual = DefaultLeafFamilyRegistry().lookup(op).kernel.build_program(variant, hw)
        assert any(s.stage_id == "pool_radix_topk" for s in actual.stages) == (delta == 0)


@pytest.fixture(scope="module")
def fused_a5():
    return _decode_kernels(_A5, "glm-5.3-flash")


def test_megamoe3_projection_reads(fused_a5):
    hw, _ = fused_a5
    op, program = _program(fused_a5, symbols.MegaMoe)
    assert op.abi_binding.fused_mc2_mode == 3
    inputs = {port.port_name: port.physical_bytes + port.scale_bytes for port in op.input_ports}
    for prefix, weight in (("gmm1", "weight1"), ("gmm2", "weight2")):
        stages = [s for s in program.stages if s.stage_id.startswith(f"{prefix}_") or s.stage_id == f"shared_{prefix}"]
        assert stages, f"expected wave-split {prefix} stages in {[s.stage_id for s in program.stages]}"
        activation = (("dispatch_received", "shared_activation") if prefix == "gmm1" else
                      ("down_activation", "shared_down_activation"))
        weights = (weight, "shared_" + weight)
        distinct = sum(inputs[key] for key in (*weights, *activation))
        # Arch35 L1 N=256. The activation and its E8M0 plane stream once
        # per N tile, with all subsequent reads served by the shared L2.
        columns = next(port.logical_shape[0] for port in op.input_ports if port.port_name == "shared_" + weight)
        tiles = (columns + 255) // 256
        assert sum(s.work.hbm_read_bytes for s in stages) == distinct
        assert sum(s.work.mte2_aic_bytes for s in stages) == distinct + (tiles - 1) * sum(
            inputs[key] for key in activation
        )
        for stage in stages:
            active = next(len(pl.units) for pl in stage.placement if pl.pipe == "aic")
            assert next(c.max_rate for c in stage.caps if c.pipe == "hbm_r") == hw.cold_aic_hbm_bw(active).value / 1000

    act_stages = [s for s in program.stages if s.stage_id.startswith("act_") or s.stage_id == "shared_act"]
    assert act_stages and sum(s.work.total_aiv_ops for s in act_stages) > 0


def test_sparse_metadata_aicpu(fused_a5):
    hw, _ = fused_a5
    op, program = _program(fused_a5, symbols.SparseFlashMlaMetadata)
    sync = hw.primitive_band("P17_aicpu_metadata_launch", "eager_d2h_sync_ns").value
    assert program.lineage.core_type == "AICPU"
    assert program.total_work.aicpu_ms >= sync / 1e6
    assert program.total_work.hbm_write_bytes == op.output_ports[0].physical_bytes
    assert not program.total_work.total_aiv_ops


def _check_update(plan):
    hw, _ = plan
    op, program = _program(plan, symbols.CausalConv1d)
    assert op.spec.causal_conv.value.mode == "incremental"
    assert program.floor.minimum_ms > 0
    stages = {s.stage_id: s for s, _ in program.stage_runs()}
    assert "update_issue" not in stages
    assert 0 < len(stages["convolution"].placement[0].units) <= hw.microarch.value.aiv_count
    assert stages["read_sequence_metadata"].latency_ms > 0
    assert stages["convolution"].work.total_aiv_ops > 0
    assert stages["state_writeback"].latency_ms > 0


def test_glm_conv_update(glm):
    _check_update(glm)


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_kimi_conv_update(sku):
    _check_update(_decode_kernels(sku, "kimi-k3.1"))


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif("MINDIE_LIVE_NPU" not in os.environ or os.environ["MINDIE_LIVE_NPU"] != "1", reason="requires an assigned live NPU")
def test_native_update_output_and_state():
    torch, _ = require_live_npu()
    update = import_module("fla_npu.ops.ascendc").causal_conv1d_update
    device = torch.device("npu", torch.npu.current_device())
    dim, width = 256, 4
    state = torch.zeros((2, width - 1, dim), device=device, dtype=torch.bfloat16)
    x = torch.ones((1, dim), device=device, dtype=torch.bfloat16)
    weight = torch.ones((width, dim), device=device, dtype=torch.bfloat16)
    slot = torch.tensor([1], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 1], device=device, dtype=torch.int32)
    result = update(x, state, weight, bias=None, activation="silu", conv_state_indices=slot,
                    query_start_loc=offsets, null_block_id=0, out=torch.empty_like(x))
    torch.testing.assert_close(result.cpu(), torch.nn.functional.silu(x.cpu().float()).bfloat16())
    torch.testing.assert_close(state[1, -1].cpu(), x[0].cpu())
