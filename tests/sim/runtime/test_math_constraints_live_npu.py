# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the Wave 5E-Math constraints on an assigned Ascend SKU."""

import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS, SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec, validate_fine_grained_tp_groups
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from scripts.ci.fuzz_sim_conservation import Config
from scripts.ci.sim.math_fuzz_pairs import (
    PairMetrics,
    check_pd_pair,
    check_sparse_pair,
    check_speculative_pair,
    check_zero_leak,
    compare_pair_metrics,
    evaluate_pair_arm,
)

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(60),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_math_constraints_on_live_sku() -> None:
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    lhs = torch.ones((32, 64), device="npu:0", dtype=torch.int8)
    rhs = torch.ones((64, 32), device="npu:0", dtype=torch.int8)
    if callable(quant_matmul := getattr(torch_npu, "npu_quant_matmul", None)):
        scale = torch.ones(32, device="npu:0", dtype=torch.float32)
        token_scale = torch.ones_like(scale)
        multiplied = quant_matmul(lhs, rhs, scale, pertoken_scale=token_scale, output_dtype=torch.bfloat16)
        print(f"{sku}: torch_npu.npu_quant_matmul executed")
    else:
        assert sku.startswith("Ascend910_")
        activation = lhs.to(torch.bfloat16)
        weight = rhs.to(torch.bfloat16)
        scales, _ = torch_npu.npu_dynamic_quant(activation)
        assert scales.dtype == torch.int8 and scales.device.index == 0
        assert (scales == 127).all().item()
        multiplied = (scales.to(torch.bfloat16) / 127) @ weight
        print(f"{sku}: torch_npu.npu_dynamic_quant and NPU matmul executed")
    assert multiplied.device.index == 0 and multiplied.dtype in (torch.bfloat16, torch.float16)
    assert multiplied.numel() * multiplied.element_size() == 32 * 32 * 2
    assert (multiplied == 64).all().item()

    if torch_npu.npu.device_count() >= 2:
        group, = RankLatticeSpec(tp=2, dp=1, pp=1).tp_groups()
        assert group == (0, 1)
        peer = multiplied.to(f"npu:{group[1]}")
        assert peer.device.index == 1 and (peer == 64).all().item()
        reduced = multiplied + (peer * 2).to(f"npu:{group[0]}")
        assert reduced.device.index == 0 and (reduced == 192).all().item()
        torch_npu.npu.synchronize(1)

    lattice = RankLatticeSpec(tp=2, dp=2, pp=2)
    assert lattice.ordered_fiber(("tp", "dp"), {"pp": 0}) == (0, 1, 4, 5)
    with pytest.raises(ModelingError, match="^fine_grained_tp_crosses_pp_stage"):
        validate_fine_grained_tp_groups(RankLatticeSpec(tp=1, dp=2, pp=2), 2)
    quant = QuantFormatSpec(
        "MXFP4", 4, 4, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8, group_shape=(1, 32),
        scale_pack_multiple=2, scale_domain="global_pre_shard", pack_format="MXFP4_E8M0",
    )
    for rows, start, stop, expected in ((1, 32, 96, 4), (6, 0, 65, 24)):
        scale_pairs = (stop + 63) // 64 - start // 64
        scale_box = torch.ones((rows, scale_pairs, 2), device="npu:0", dtype=torch.uint8)
        assert scale_box.device.index == 0 and scale_box.sum().item() == expected
        assert scale_box.numel() * scale_box.element_size() == expected
        assert quant.physical_bytes_for_box(((0, rows), (start, stop)))[1] == expected
    torch_npu.npu.synchronize(0)

    spec = SpeculativeSpec(draft_len=2, accepted_distribution=Slot.of((0.0, 5e-9, 1.0)))
    assert 1.0 <= spec.expected_committed_tokens() <= 3.0

    config = Config("kimi-k3", sku, quant="bf16", layers=2, batch=2, tp=2, dp=1, ep=2)
    clean, poisoned = (evaluate_pair_arm(config, poisoned=flag) for flag in (False, True))
    for step in (clean, poisoned):
        assert step.request.admission_mode is SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
        assert step.physical_plan.hardware_env.canonical_sku == sku
        assert step.physical_plan.feature_plan.value.moe.multistream_overlap_shared_expert is False
        conservation = step.evaluated_origin.subgraph_conservation.value
        assert conservation.is_clean and conservation.checked_entries > 0
        assert not tuple(check_zero_leak(step.physical_plan, step.evaluated_origin))
    assert compare_pair_metrics(
        PairMetrics.from_receipt(clean.evaluated_origin), PairMetrics.from_receipt(poisoned.evaluated_origin),
    ).delta == PairMetrics(0, 0, 0)

    plan = clean.physical_plan
    positive = {
        (item.replica, item.pp_stage, item.die, item.source_id, item.semantic_role)
        for item in plan.subgraph_demand.value.entries if item.required_aic_flops > 0
    }
    kernel = next(
        kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
        if kernel.spec.kind == "matrix" and kernel_work_totals(kernel)[0] > 0
        and (*kernel.subgraph_source_key, f"{kernel.occurrence_key[-1]}:compute") in positive
    )
    erased = replace(kernel, spec=replace(kernel.spec, m=0))
    mutated = replace(plan, kernels_by_rank=tuple(
        (rank, tuple(erased if item.occurrence_key == kernel.occurrence_key else item for item in kernels))
        for rank, kernels in plan.kernels_by_rank
    ))
    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_declared_aic_flops:"):
        mutated.validate_executable_abis()


def test_serving_offload_copy_on_live_npu() -> None:
    import torch
    import torch_npu
    from vllm_ascend.utils import enable_custom_op

    assert torch_npu.npu.device_count() > 0
    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    assert enable_custom_op()

    sizes = torch.tensor((32, 64), dtype=torch.int64)
    expected = torch.arange(96, dtype=torch.uint8)
    source = expected.to("npu:0")
    staging = torch.empty_like(expected, pin_memory=True)
    restored = torch.zeros_like(source)

    def pointers(tensor: torch.Tensor) -> torch.Tensor:
        address = tensor.data_ptr()
        return torch.tensor((address, address + 32), dtype=torch.int64)

    torch.ops._C_ascend.swap_blocks_batch(pointers(source), pointers(staging), sizes, 1)
    torch_npu.npu.synchronize(0)
    assert torch.equal(staging, expected)
    torch.ops._C_ascend.swap_blocks_batch(pointers(staging), pointers(restored), sizes, 0)
    torch_npu.npu.synchronize(0)
    assert torch.equal(restored.cpu(), expected)

    config = Config("qwen3-8b", sku, seq_len=restored.numel() * restored.element_size())
    for check in (check_pd_pair, check_sparse_pair, check_speculative_pair):
        assert not tuple(check(config))
