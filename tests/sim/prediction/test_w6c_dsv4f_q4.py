# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-6c tests: fused aclnnCompressor owns its pooled-value norm epilogue."""

from __future__ import annotations

import os
from collections import Counter

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_CTX = 4096
_LAYERS = 4
_BATCH = 4


def _compile(model: str, sku: str, options: dict[str, object]) -> tuple[tuple[PhysicalKernelOp, ...], dict[str, object]]:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp, ep, 1)),
        parallel=ParallelSpec(tp=tp, ep=ep),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=_RC1),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
        ),
        expert=ExpertOverrides(layers=_LAYERS),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    comp = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=_BATCH, ctx=_CTX)))
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    lowerings = comp.build_result.deployment.runtime.kernels.get("lowerings", {})
    return dict(comp.physical_plan.kernels_by_rank)[0], dict(lowerings) if isinstance(lowerings, dict) else {}


def _keys(kernels: tuple[PhysicalKernelOp, ...]) -> Counter[str]:
    names = (str(k.occurrence_key[-1]).rsplit(".", 1)[-1] for k in kernels)
    return Counter(name.removeprefix("index_") for name in names)


@pytest.mark.parametrize(("sku", "quant"), [(_A3, "bf16"), (_A3, "w8a8_dynamic"), (_A5, "mxfp8_mxfp4")])
def test_dsv4_flash_fused_compressor_absorbs_norm_into_one_launch(sku: str, quant: str) -> None:
    kernels, _ = _compile("deepseek-v4-flash", sku, {"tp": 4, "ep": 4, "quant": quant, "kv_cache_dtype": "bf16"})
    keys = _keys(kernels)
    syms = Counter(sym for k in kernels for sym in k.abi_binding.device_kernel_expansion)
    # Flash ratios [0, 0, 4, 128] give two KV pools and one ratio-4 index pool.
    compressors = {k.occurrence_key[-1] for k in kernels if k.abi_binding.abi_id == symbols.Compressor}
    assert len(compressors) == syms["Compressor"] == 3
    assert keys["compress_values"] == keys["compress_gates"] == len(compressors)
    # The weighted pool and its RMS norm are both owned by aclnnCompressor.
    assert keys["compress_norm"] == 0
    assert not any(
        k.occurrence_key[-1] not in compressors and k.occurrence_key[-1].endswith("compress_pool")
        for k in kernels
    )


def test_dsv41_gated_ring_compressor_keeps_triton_pool_and_unfused_norm() -> None:
    kernels, _ = _compile("deepseek-v4.1-flash", _A3, {"tp": 4, "ep": 4, "quant": "w8a8_dynamic"})
    keys = _keys(kernels)
    assert not any(k.abi_binding.abi_id == symbols.Compressor for k in kernels)
    assert keys["compress_pool"] > 0 and keys["compress_norm"] == keys["compress_pool"]


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_weighted_pool_norm_epilogue_matches_reference() -> None:
    import torch
    import torch_npu

    assert torch_npu.npu.is_available()
    dev = torch.device("npu", torch.npu.current_device())
    torch.manual_seed(0)
    ratio, width = 4, 512
    kv, score = torch.randn(ratio, width), torch.randn(ratio, width)
    gamma = torch.rand(width, dtype=torch.bfloat16)
    pooled = (torch.softmax(score.to(dev), 0) * kv.to(dev)).sum(0, keepdim=True).bfloat16()
    live = torch_npu.npu_rms_norm(pooled, gamma.to(dev), 1e-6)[0]
    ref_pool = (torch.softmax(score, 0) * kv).sum(0, keepdim=True)
    ref = ref_pool * torch.rsqrt(ref_pool.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()
    torch.testing.assert_close(live.float().cpu(), ref, rtol=5e-2, atol=5e-2)
    kernels, _ = _compile("deepseek-v4-flash", _A3, {"tp": 4, "ep": 4, "quant": "bf16"})
    assert _keys(kernels)["compress_norm"] == 0
