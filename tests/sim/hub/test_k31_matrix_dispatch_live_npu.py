# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os

import pytest
from mindie_agent.profiler.reconcile import read_kernel_details
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(85),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_k31_source_qualified_matrix_launch(tmp_path):
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    arch = resolve_hardware_env(torch.npu.get_device_name(ordinal)).soc_arch
    device = torch.device("npu", ordinal)
    activation = torch.ones((1, 7168), dtype=torch.bfloat16, device=device)
    weight = torch.ones((64, 7168), dtype=torch.bfloat16, device=device)
    if arch == "A3":
        expected = "MatMulV3"

        def product():
            return torch.mm(activation, weight.t(), out_dtype=torch.float32)

    elif arch == "A5":
        payload, row_scale = torch_npu.npu_dynamic_mx_quant(activation, dst_type=torch.float8_e4m3fn)
        packed_weight, weight_scale = torch_npu.npu_dynamic_mx_quant(
            weight, dst_type=torch_npu.float4_e2m1fn_x2,
        )
        expected = "QuantBatchMatmulV4"

        def product():
            return torch_npu.npu_quant_matmul(
                payload, packed_weight.t(), weight_scale.transpose(0, 1),
                scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale=row_scale,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16,
                x2_dtype=torch_npu.float4_e2m1fn_x2, group_sizes=[0, 0, 32],
            )

    else:
        raise AssertionError(f"Requires an A3 or A5 die, received {arch}")

    product()
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1, aic_metrics=profiler.AiCMetrics.PipeUtilization,
        ),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        result = product()
        torch.npu.synchronize()
        capture.step()

    assert result.shape == (1, 64)
    assert result.isfinite().all().item()
    kernel_details, = tmp_path.rglob("kernel_details.csv")
    assert tuple(row.kernel_type for row in read_kernel_details(kernel_details)) == (expected,)
