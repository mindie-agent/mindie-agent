# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capture RMSNorm and one Q-head projection from each T0 config on one die."""

import os

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
from mindie_agent.profiler.reconcile import read_kernel_details
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(85),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_hotmodels_norm_and_q_projection_launches(tmp_path):
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    from torch_npu.npu.utils import get_cann_version

    ordinal = torch.npu.current_device()
    sku = torch.npu.get_device_name(ordinal)
    assert sku in STAGE_E_ACTIVE_SKUS
    arch = resolve_hardware_env(sku).soc_arch
    cann = get_cann_version()
    registry = resolve_abi_registry()
    norm = registry.device_kernel_expansion("torch_npu.npu_rms_norm", arch, version=cann)
    matmul, = (row for row in registry.lookup(
        symbols.Matmul, arch, version=Slot.of(cann), dtype_tuple=Slot.of(("bf16", "bf16")), available_only=True,
    ) if ("y:bf16:ND",) in row.allowed_output_tuples)
    assert norm and matmul.device_kernel_expansion, (arch, cann)

    device = torch.device("npu", ordinal)
    operands = []
    for family in ("qwen4-moe", "qwen2.5-vl-72b", "qwen3-0.6b", "glm-4.6", "glm-4.7"):
        model = load_model(family)
        attention = next(plan for plan in model.layer_plans if plan.attention == "gqa")
        hidden = model.hidden_size
        epsilon = dict(model.catalog_facts).get("norm_eps") or dict(model.metadata).get("norm_eps", 1e-6)
        operands.append((
            torch.ones((32, hidden), dtype=torch.bfloat16, device=device),
            torch.ones(hidden, dtype=torch.bfloat16, device=device),
            torch.ones((hidden, attention.head_dim), dtype=torch.bfloat16, device=device),
            float(epsilon),
        ))

    def project(activation, gamma, weight, epsilon):
        normalized, _ = torch_npu.npu_rms_norm(activation, gamma, epsilon)
        return torch.mm(normalized, weight)

    for tensors in operands:
        project(*tensors)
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
        outputs = [project(*tensors) for tensors in operands]
        torch.npu.synchronize()
        capture_profile.step()

    for output, (activation, _, weight, _) in zip(outputs, operands, strict=True):
        assert output.device == device and output.dtype == torch.bfloat16
        assert output.shape == (activation.shape[0], weight.shape[1])
        torch.testing.assert_close(output, torch.full_like(output, activation.shape[-1]))
    capture, = tmp_path.rglob("kernel_details.csv")
    expected = (*norm, *matmul.device_kernel_expansion) * len(operands)
    assert tuple(row.kernel_type for row in read_kernel_details(capture)) == expected
