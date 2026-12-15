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
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, PrefillRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu

pytestmark = pytest.mark.tier0


def _compile(
    model: str,
    sku: str,
    options: dict[str, object],
    *,
    phase: str = "decode",
    tokens: int = 1,
    bs: int = 2,
) -> tuple[PhysicalKernelOp, ...]:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    num_devices = int(options.get("num_devices", max(tp * dp, ep, 1))) if isinstance(options.get("num_devices"), int) else max(tp * dp, ep, 1)
    sp = options.get("sp")
    layers = options.get("layers")
    n_routed = options.get("n_routed_experts")
    quant = options.get("quant")
    flashcomm1 = options.get("enable_flashcomm1")
    force_eplb = options.get("enable_force_eplb")
    fused_mc2 = options.get("enable_fused_mc2")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=sp if isinstance(sp, bool) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
            force_eplb=force_eplb if isinstance(force_eplb, bool) else UNSET,
            fused_mc2=fused_mc2 if isinstance(fused_mc2, int) else UNSET,
        ),
        expert=ExpertOverrides(
            layers=layers if isinstance(layers, int) else UNSET,
            n_routed_experts=n_routed if isinstance(n_routed, int) else UNSET,
        ),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    total_bs = bs * dp
    req = PrefillRequest(bs=total_bs, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=total_bs, ctx=256)
    comp = compile_logical_step(resolve_step(scenario, req))
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    return dict(comp.physical_plan.kernels_by_rank)[0]


def _expansions(kernels: tuple[PhysicalKernelOp, ...], target: str | None = None) -> list[str]:
    return [
        n for k in kernels
        if target is None or k.family == target or k.occurrence_key[-1].endswith(f".{target}")
        for n in k.abi_binding.device_kernel_expansion
    ]


def test_a3_fp32_matmul_v2_v3_dispatch() -> None:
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


def test_a3_w4a8_grouped_situ_msd_and_shared_untouched() -> None:
    kernels = _compile("kimi-k3", "Ascend910_9362", {"quant": "w4a8", "layers": 2, "ep": 16, "tp": 1, "dp": 16, "num_devices": 16})
    msd = [k for k in kernels if "GroupedMatmulSituQuantMsd" in k.abi_binding.device_kernel_expansion]
    shared_situ = [k for k in kernels if "DequantSituQuant" in k.abi_binding.device_kernel_expansion and ".shared" in k.occurrence_key[-1]]
    assert len(msd) == 1 and msd[0].abi_binding.declared_core_type.value == "MIX"
    lp = msd[0].abi_binding.declared_launch_ports.value
    assert (len(lp.inputs), len(lp.outputs)) == (6, 2) and len(shared_situ) == 1


def test_force_eplb_megamoe_fallback_and_ngp18_preserved() -> None:
    opts: dict[str, object] = {
        "quant": "w8a8", "layers": 4, "ep": 4, "tp": 4, "dp": 1, "num_devices": 4,
        "sp": True, "enable_flashcomm1": True, "enable_force_eplb": True, "enable_fused_mc2": 2,
    }
    _compile("deepseek-v3.2", "Ascend910_9362", opts, bs=1)
    kernels = _compile("deepseek-v3.2", "Ascend910_9362", opts, bs=16)
    mm = [k for k in kernels if "MegaMoe" in k.abi_binding.device_kernel_expansion]
    assert len(mm) == 1 and [p.storage_format for p in mm[0].abi_binding.declared_launch_ports.value.inputs] == ["ND"] * 4 + ["FRACTAL_NZ"] * 3
    with pytest.raises(ModelingError, match=r"NGP#18"):
        resolve_scenario(
            SimulationSpec(
                model="deepseek-v3.2",
                hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
                parallel=ParallelSpec(ep=16, tp=1, dp=16),
                opt=OptimizationSpec(quant="w8a8", fused_mc2=3),
                expert=ExpertOverrides(layers=4),
                admission_tier="structural_probe",
            ),
            enforce_production_admission=False,
        )


def test_dense_swiglu_unfused_and_a5_w4a4_gmm_swiglu_v2() -> None:
    dense = _compile("deepseek-v3.2", "Ascend910_9362", {"quant": "w8a8", "layers": 4, "ep": 1, "tp": 1, "dp": 1})
    dense_ops = _expansions(dense)
    assert "SwiGluQuant" not in dense_ops and "SwiGlu" in dense_ops and "DynamicQuant" in dense_ops
    w4a4 = _compile("glm-5.2", "Ascend950DT_9582", {"quant": "w4a4_mxfp4", "layers": 4, "ep": 8, "tp": 1, "dp": 8, "num_devices": 8})
    fused = [k for k in w4a4 if "GroupedMatmulSwigluQuantV2" in k.abi_binding.device_kernel_expansion]
    assert len(fused) == 1 and fused[0].outputs[0].dtype.value == "fp4_e2m1"
    assert [p.storage_format for p in fused[0].abi_binding.declared_launch_ports.value.inputs] == ["ND"] * 5


@pytest.mark.live_npu
def test_live_npu_a3_fp32_router_matmul() -> None:
    require_live_npu()
    torch = import_module("torch")
    import_module("torch_npu")
    x = torch.randn((8, 6144), dtype=torch.float32, device="npu")
    for cols in (64, 128):
        w = torch.randn((cols, 6144), dtype=torch.float32, device="npu")
        y = torch.matmul(x, w.t())
        torch.npu.synchronize()
        assert tuple(y.shape) == (8, cols) and y.dtype == torch.float32
