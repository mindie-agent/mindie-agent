# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capture a bounded A3/A5 Gate-1 witness on the assigned die."""

import os

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
from mindie_agent.profiler.reconcile import read_kernel_details
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from scripts.dev.audit_stage_e_launch_parity import compare_launches, read_device_types
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(85),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_live_layer3_matrix_and_dynamic_quant_launches(tmp_path):
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    from torch_npu.npu.utils import get_cann_version

    sku = torch.npu.get_device_name(torch.npu.current_device())
    assert sku in STAGE_E_ACTIVE_SKUS
    arch = resolve_hardware_env(sku).soc_arch
    cann = get_cann_version()
    registry = resolve_abi_registry()
    matmul, = (row for row in registry.lookup(
        symbols.Matmul, arch, version=Slot.of(cann), dtype_tuple=Slot.of(("bf16", "bf16")), available_only=True,
    ) if ("y:bf16:ND",) in row.allowed_output_tuples)
    quant_expansion = registry.device_kernel_expansion(
        symbols.QuantMatmulV5, arch, version=cann, dtype_tuple=Slot.of(("int8", "int8")),
    )
    dynamic_quant = registry.device_kernel_expansion("torch_npu.npu_dynamic_quant", arch, version=cann)
    assert matmul.device_kernel_expansion and quant_expansion and dynamic_quant, (arch, cann)

    device = torch.device("npu", torch.npu.current_device())
    lhs = torch.ones((32, 64), dtype=torch.bfloat16, device=device)
    rhs = torch.ones((64, 32), dtype=torch.bfloat16, device=device)
    int_lhs, int_rhs = lhs.to(torch.int8), rhs.to(torch.int8)
    fp32_scale = torch.ones(32, dtype=torch.float32, device=device)

    def quant_matmul():
        return torch_npu.npu_quant_matmul(
            int_lhs, int_rhs, fp32_scale, pertoken_scale=fp32_scale, output_dtype=torch.bfloat16,
        )

    torch.mm(lhs, rhs)
    quant_matmul()
    torch_npu.npu_dynamic_quant(lhs)
    torch.npu.synchronize()

    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
        ),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture_profile:
        product = torch.mm(lhs, rhs)
        quant_product = quant_matmul()
        quantized, scale = torch_npu.npu_dynamic_quant(lhs)
        torch.npu.synchronize()
        capture_profile.step()

    assert product[0, 0].item() == lhs.shape[-1]
    torch.testing.assert_close(quant_product, product)
    assert quantized.dtype == torch.int8
    torch.testing.assert_close(quantized.float() * scale[:, None], lhs.float())
    capture, = tmp_path.rglob("kernel_details.csv")
    launches = read_device_types(capture)
    assert launches and all(row.duration_us is not None and row.duration_us > 0 for row in launches)
    omitted = compare_launches(launches[1:], launches)
    assert omitted["absolute_work_error_us"] == launches[0].duration_us
    assert omitted["operator_l1_pct"] is not None and omitted["operator_l1_pct"] > 0
    assert tuple(row.kernel_type for row in read_kernel_details(capture)) == (
        *matmul.device_kernel_expansion, *quant_expansion, *dynamic_quant,
    )
