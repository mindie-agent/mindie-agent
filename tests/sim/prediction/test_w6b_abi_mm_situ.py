# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from importlib import import_module

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _compile(model: str, sku: str, options: dict[str, object], *, phase: str = "decode", tokens: int = 1, bs: int = 2):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    req = StepRequest(phase, tokens, 256, (bs,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return dict(plan.kernels_by_rank)[0]


def _expansions(kernels, target: str | None = None) -> list[str]:
    return [
        n for k in kernels
        if target is None or k.family == target or k.occurrence_key[-1].endswith(f".{target}")
        for n in k.abi_binding.device_kernel_expansion
    ]


def test_a3_fp32_matmul_v2_v3_dispatch():
    e64_dec = _compile("minimax-m3", "Ascend910_9362", {"quant": "w8a8", "layers": 4, "n_routed_experts": 64, "tp": 1, "dp": 1, "ep": 1}, bs=8)
    e128_dec = _compile("minimax-m3", "Ascend910_9362", {"quant": "w8a8", "layers": 4, "n_routed_experts": 128, "tp": 1, "dp": 1, "ep": 1}, bs=8)
    e64_pre = _compile("minimax-m3", "Ascend910_9362", {"quant": "w8a8", "layers": 4, "n_routed_experts": 64, "tp": 1, "dp": 1, "ep": 1}, phase="prefill", tokens=2048, bs=1)
    m2_dec = _compile("minimax-m2", "Ascend910_9362", {"quant": "w8a8", "layers": 2, "tp": 1, "dp": 1, "ep": 1}, bs=8)
    dsv41_9382 = _compile("deepseek-v4.1-flash", "Ascend910_9382", {"quant": "w8a8", "layers": 4, "tp": 1, "dp": 1, "ep": 1}, bs=8)
    assert set(_expansions(e64_dec, "router")) == {"MatMulV3"}
    assert set(_expansions(e128_dec, "router")) == {"MatMulV2"}
    assert set(_expansions(e64_pre, "router")) == {"MatMulV2"}
    assert set(_expansions(m2_dec, "router")) == {"MatMulV2"}
    assert set(_expansions(dsv41_9382, "router")) == {"MatMulV3"}
    assert set(_expansions(dsv41_9382, "compress_values")) == {"MatMulV3"}


def test_a3_w4a8_grouped_situ_msd_and_shared_untouched():
    kernels = _compile("kimi-k3", "Ascend910_9362", {"quant": "w4a8", "layers": 2, "ep": 16, "tp": 1, "dp": 16, "num_devices": 16})
    msd = [k for k in kernels if "GroupedMatmulSituQuantMsd" in k.abi_binding.device_kernel_expansion]
    shared_situ = [k for k in kernels if "DequantSituQuant" in k.abi_binding.device_kernel_expansion and ".shared." in k.occurrence_key[-1]]
    assert len(msd) == 1 and msd[0].abi_binding.declared_core_type.value == "MIX"
    lp = msd[0].abi_binding.declared_launch_ports.value
    assert (len(lp.inputs), len(lp.outputs)) == (6, 2) and len(shared_situ) == 1


def test_force_eplb_megamoe_fallback_and_ngp18_preserved():
    opts = {"quant": "w8a8", "layers": 4, "ep": 4, "tp": 4, "dp": 1, "num_devices": 4, "sp": True, "enable_flashcomm1": True, "enable_force_eplb": True, "enable_fused_mc2": 2}
    _compile("deepseek-v3.2", "Ascend910_9362", opts, bs=1)
    kernels = _compile("deepseek-v3.2", "Ascend910_9362", opts, bs=16)
    mm = [k for k in kernels if "MegaMoe" in k.abi_binding.device_kernel_expansion]
    assert len(mm) == 1 and [p.storage_format for p in mm[0].abi_binding.declared_launch_ports.value.inputs] == ["ND"] * 4 + ["FRACTAL_NZ"] * 3
    with pytest.raises(ModelingError, match=r"NGP#18"):
        compose_case("deepseek-v3.2", "Ascend950DT_9582", options={"admission_mode": _PROBE, "quant": "w8a8", "layers": 4, "ep": 16, "tp": 1, "dp": 16, "num_devices": 16, "enable_force_eplb": True, "enable_fused_mc2": 3})


def test_dense_swiglu_unfused_and_a5_w4a4_gmm_swiglu_v2():
    dense = _compile("deepseek-v3.2", "Ascend910_9362", {"quant": "w8a8", "layers": 4, "ep": 1, "tp": 1, "dp": 1})
    dense_ops = _expansions(dense)
    assert "SwiGluQuant" not in dense_ops and "SwiGlu" in dense_ops and "DynamicQuant" in dense_ops
    w4a4 = _compile("glm-5.2", "Ascend950DT_9582", {"quant": "w4a4_mxfp4", "layers": 4, "ep": 8, "tp": 1, "dp": 8, "num_devices": 8})
    fused = [k for k in w4a4 if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion]
    assert len(fused) == 1 and fused[0].outputs[0].dtype.value == "fp4_e2m1"
    assert [p.storage_format for p in fused[0].abi_binding.declared_launch_ports.value.inputs] == ["ND"] * 5


@pytest.mark.live_npu
def test_live_npu_a3_fp32_router_matmul():
    require_live_npu()
    torch = import_module("torch")
    import_module("torch_npu")
    x = torch.randn((8, 6144), dtype=torch.float32, device="npu")
    for cols in (64, 128):
        w = torch.randn((cols, 6144), dtype=torch.float32, device="npu")
        y = torch.matmul(x, w.t())
        torch.npu.synchronize()
        assert tuple(y.shape) == (8, cols) and y.dtype == torch.float32
