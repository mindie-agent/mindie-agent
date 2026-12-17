# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Packed MLA cache geometry, multi-request ownership and page traffic."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.evaluator import evaluate_physical_plan
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.sharedkv import SHAREDKV_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _ds4_plan(sku: str, *, context: int = 529, batch: int = 2) -> PhysicalKernelPlan:
    spec = SimulationSpec(
        model="deepseek-v4-flash",
        hardware=HardwareTarget(sku=sku, num_devices=1),
        parallel=ParallelSpec(tp=1, dp=1, ep=1),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin="nightly"),
        opt=OptimizationSpec(quant="bf16", graph_capture="full"),
        workload=WorkloadSpec(concurrency=batch, prompt_tokens=context - 1, output_tokens=16),
        expert=ExpertOverrides(layers=5),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=batch, ctx=context - 1))
    plan = admit_and_compile_step(step, evaluate=False).physical_plan
    assert plan.verify_work_conservation().value.is_clean
    receipt = evaluate_physical_plan(plan, scope="model")
    assert receipt.subgraph_conservation.value.is_clean
    return plan


@pytest.fixture(scope="module")
def a3_decode() -> PhysicalKernelPlan:
    return _ds4_plan(_A3)


def _attention(plan: PhysicalKernelPlan) -> tuple[PhysicalKernelOp, ...]:
    return tuple(op for op in plan.kernels_by_rank[0][1] if op.spec.kind == "attention")


def _source_traffic(program: LeafExecutionProgram) -> Counter[str]:
    traffic: Counter[str] = Counter()
    for branch in program.branches:
        for wave in branch.tile_waves:
            for stage, multiplicity in wave.stage_runs():
                for access in stage.hbm_accesses:
                    if access.operand_port.present:
                        traffic[access.operand_port.value.value] += access.logical_bytes * multiplicity
    return traffic


def test_batch_metadata_is_shared_only_across_equivalent_geometry(a3_decode: PhysicalKernelPlan) -> None:
    kernels = a3_decode.kernels_by_rank[0][1]
    metadata = [op for op in kernels if op.abi_binding.implementation_id == "sharedkv_metadata"]
    assert len(metadata) == 3
    for op in metadata:
        assert op.abi_binding.aclnn_symbol == "aclnnSparseAttnSharedkvMetadata"
        assert [(p.port_name, p.logical_shape) for p in op.input_ports] == [
            ("cu_seqlens_q", (3,)), ("seqused_kv", (2,)),
        ]
        (output,) = op.output_ports
        assert (output.port_name, output.logical_shape, output.dtype.value) == ("metadata", (1024,), "int32")
    layers = _attention(a3_decode)
    assert len(layers) == 5
    schedules: list[str] = []
    ratios: list[float] = []
    for op in layers:
        assert op.spec.kind == "attention" and op.spec.variant == "sharedkv"
        assert op.abi_binding.aclnn_symbol == "aclnnSparseAttnSharedkv"
        assert op.spec.sequences == ((1, 529), (1, 529))
        out, lse = op.output_ports
        assert out.logical_shape == (2, 64, 512) and lse.physical_bytes == 0
        assert (lse.logical_shape, lse.dtype.value) == ((0,), "fp32")
        schedules.append(next(p.producer_op_id for p in op.input_ports if p.port_name == "metadata"))
        ratios.append(op.spec.sharedkv.value.cmp_ratio)
    assert ratios == [1, 1, 4, 128, 4]
    assert set(schedules) == {op.occurrence_key[-1] for op in metadata}
    assert schedules[0] == schedules[1] and schedules[2] == schedules[4]
    # The new rows do not carry the earlier pages. At 529 the current
    # compression group is incomplete, but 132 completed rows remain.
    selected = {p.port_name: p for p in layers[2].input_ports}
    assert selected["cmp_kv"].logical_shape == (4, 128, 1, 512)
    assert selected["cmp_sparse_indices"].producer_port_name == "sparse_indices"
    assert selected["cmp_block_table"].logical_shape == (2, 2)
    assert selected["ori_block_table"].logical_shape == (2, 5)
    assert {p.port_name for p in layers[3].input_ports} == set(selected) - {"cmp_sparse_indices"}


def test_native_sharedkv_owner_and_workspace_conservation(a3_decode: PhysicalKernelPlan) -> None:
    hw = a3_decode.hardware_env
    layers = _attention(a3_decode)
    # Host SplitBalanced reserves two ping-pong slots of each intermediate,
    # plus four gathered 512x512 payloads only on indexed SCFA.
    standard = 2 * 64 * 512 * (4 + 2 + 4 + 4)
    gather = 4 * 512 * 512 * 2 + 4 * 128 * 4 * 2
    for index, extra_rows in ((0, 0), (2, 132), (3, 4)):
        program = SHAREDKV_DESCRIPTOR.kernel.build_program(layers[index], hw)
        lower_leaf_program(program, hw)
        assert len(program.branches) == 2
        assert [branch.tile_waves[0].owner_cores for branch in program.branches] == [(0,), (1,)]
        assert program.memory_delta.workspace_peak_bytes == hw.microarch.value.aic_count * (
            standard + (gather if index == 2 else 0)
        )
        assert program.total_work.total_aic_flops == 4 * 2 * 64 * 512 * (128 + (extra_rows + 15) // 16 * 16)
        traffic = _source_traffic(program)
        assert traffic["out"] == 2 * 64 * 512 * 2
        assert traffic["ori_kv"] == 2 * 128 * 512 * 2 * 2
        # [401, 529) straddles two blocks for each QK and PV pass.
        assert traffic["ori_block_table"] == 2 * 2 * 2 * 4
        assert traffic["cmp_sparse_indices"] == (2 * extra_rows * 4 if index == 2 else 0)
        assert traffic["cmp_kv"] == 2 * extra_rows * 512 * 2 * (1 if index == 2 else 2)
        assert traffic["softmax_lse"] == 0


def test_sharedkv_capacity_spill_and_invalid_index_geometry(a3_decode: PhysicalKernelPlan) -> None:
    hw = a3_decode.hardware_env
    op = _attention(a3_decode)[2]
    assert op.spec.kind == "attention"
    hot = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    constrained = replace(hw, microarch=Slot.of(replace(hw.microarch.value, l2_bytes=1024)))
    spilled = SHAREDKV_DESCRIPTOR.kernel.build_program(op, constrained)
    lower_leaf_program(spilled, constrained)
    assert spilled.total_work.total_aic_flops == hot.total_work.total_aic_flops
    assert spilled.memory_delta.workspace_peak_bytes == hot.memory_delta.workspace_peak_bytes
    assert spilled.memory_delta.l2_working_set_bytes == spilled.memory_delta.l2_hit_bytes == 0
    assert spilled.total_work.hbm_read_bytes > hot.total_work.hbm_read_bytes
    assert spilled.total_work.hbm_write_bytes > hot.total_work.hbm_write_bytes
    invalid = replace(op.spec.sharedkv.value, suffix_tokens=256)
    with pytest.raises(ModelingError, match="sharedkv_compressed_rows_mismatch"):
        SHAREDKV_DESCRIPTOR.kernel.build_program(replace(op, spec=replace(op.spec, sharedkv=Slot.of(invalid))), hw)


def test_long_sparse_mask_and_whole_request_assignment() -> None:
    plan = _ds4_plan(_A3, context=4096, batch=24)
    op = _attention(plan)[2]
    hw = plan.hardware_env
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    assert len(program.branches) == min(24, hw.microarch.value.aic_count)
    assert sum(len(branch.tile_waves) for branch in program.branches) == 24
    traffic = _source_traffic(program)
    assert traffic["cmp_sparse_indices"] == 24 * 512 * 4
    assert traffic["cmp_kv"] == 24 * 512 * 512 * 2
    assert traffic["ori_block_table"] == 24 * 2 * 4


def test_a5_does_not_inherit_a3_metadata_or_layout() -> None:
    plan = _ds4_plan(_A5)
    assert {op.abi_binding.implementation_id for op in _attention(plan)} == {"sparse_flash_mla"}
    assert all(op.abi_binding.implementation_id != "sharedkv_metadata" for op in plan.kernels_by_rank[0][1])


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_a3_sharedkv_metadata_and_decode() -> None:
    """Exercise the actual A3 two-op interface on synthetic, uniform attention."""
    _sharedkv_decode(4)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize("ratio", (1, 128))
def test_live_a3_sharedkv_unindexed_decode(ratio: int) -> None:
    _sharedkv_decode(ratio)


def _sharedkv_decode(ratio: int) -> None:
    torch, _ = require_live_npu()
    if normalize_hw_family(torch.npu.get_device_name(0)) != "a3":
        pytest.skip("SharedKV is the A3 branch")
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    metadata_op = torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata
    attention_op = torch.ops._C_ascend.npu_sparse_attn_sharedkv
    device = torch.device("npu", torch.npu.current_device())
    batch, heads, dim, page = 2, 64, 512, 128
    k = 512 if ratio == 4 else 0
    query = torch.zeros((batch, heads, dim), dtype=torch.bfloat16, device=device)
    sinks = torch.zeros(heads, dtype=torch.float32, device=device)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=device)
    for context in (2048, 529):
        valid = min(k, context // ratio) if k else context // ratio if ratio > 1 else 0
        lengths = torch.full((batch,), context, dtype=torch.int32, device=device)
        attrs = {
            "cu_seqlens_q": cu, "seqused_kv": lengths, "cmp_ratio": ratio,
            "ori_mask_mode": 4, "cmp_mask_mode": 3, "ori_win_left": 127, "ori_win_right": 0,
            "layout_q": "TND", "layout_kv": "PA_ND",
        }
        metadata = metadata_op(
            num_heads_q=heads, num_heads_kv=1, head_dim=dim, batch_size=batch,
            max_seqlen_q=1, max_seqlen_kv=context, cmp_topk=k,
            has_ori_kv=True, has_cmp_kv=ratio > 1, **attrs,
        )
        assert tuple(metadata.shape) == (1024,) and metadata.dtype == torch.int32
        orig_pages = (context + page - 1) // page
        comp_pages = (context // ratio + page - 1) // page
        orig = torch.ones((batch * orig_pages, page, 1, dim), dtype=query.dtype, device=device)
        orig_table = torch.arange(batch * orig_pages, dtype=torch.int32, device=device).reshape(batch, -1)
        if ratio > 1:
            attrs["cmp_kv"] = torch.full((batch * comp_pages, page, 1, dim), 2, dtype=query.dtype, device=device)
            attrs["cmp_block_table"] = torch.arange(batch * comp_pages, dtype=torch.int32, device=device).reshape(batch, -1)
        if k:
            indices = torch.full((batch, 1, k), -1, dtype=torch.int32, device=device)
            indices[:, :, :valid] = torch.arange(valid, dtype=torch.int32, device=device)
            attrs["cmp_sparse_indices"] = indices
        out, _ = attention_op(
            query, ori_kv=orig,
            ori_block_table=orig_table, sinks=sinks,
            metadata=metadata, softmax_scale=dim ** -0.5, return_softmax_lse=False, **attrs,
        )
        torch.npu.synchronize()
        # Zero query gives equal scores including the zero sink logit.
        expected = (128 + 2 * valid) / (128 + valid + 1)
        assert out.shape == query.shape and out.dtype == query.dtype
        torch.testing.assert_close(out.float(), torch.full_like(out.float(), expected), rtol=0, atol=0.015625)
