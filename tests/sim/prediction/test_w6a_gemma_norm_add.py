# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock Wave I-6a parity tests for unit-offset QK-norm Adds, DFlash norms, and l0.norm1."""

from __future__ import annotations

import os
from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, VerifyRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"


def _compile(
    model: str, sku: str, quant: str, **extra: object,
) -> tuple[dict[str, PhysicalKernelOp], Counter[str], list[PhysicalKernelOp]]:
    tp = int(extra.get("tp", 4)) if isinstance(extra.get("tp"), int) else 4
    dp = int(extra.get("dp", 1)) if isinstance(extra.get("dp"), int) else 1
    ep = int(extra.get("ep", 1)) if isinstance(extra.get("ep"), int) else 1
    layers = int(extra.get("layers", 4)) if isinstance(extra.get("layers"), int) else 4
    spec_method = extra.get("spec_method")
    proposals = extra.get("mtp_proposal_tokens")
    has_spec = isinstance(spec_method, str) and isinstance(proposals, int) and proposals > 0
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=_RC1),
        opt=OptimizationSpec(quant=quant),
        speculation=SpeculationSpec(
            method=spec_method if has_spec else UNSET,
            proposal_tokens=proposals if has_spec else UNSET,
        ),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = VerifyRequest(bs=1, ctx=512, proposal_tokens=proposals) if has_spec else DecodeRequest(bs=1, ctx=512)
    comp = compile_logical_step(resolve_step(scenario, req))
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    ks = {k.occurrence_key[-1]: k for k in comp.physical_plan.kernels_by_rank[0][1]}
    qk = [k for oid, k in ks.items() if ".rope." in oid and oid.endswith(".gamma_shift")]
    return ks, Counter(s for k in ks.values() for s in k.abi_binding.device_kernel_expansion), qk


@pytest.mark.tier0
def test_unit_offset_fused_qk_gamma_shifts_and_exclusions() -> None:
    _, syms, qk = _compile("step-3.7-flash", _A3, "w8a8_dynamic", ep=4)
    assert len(qk) == 8 and syms["GemmaRmsNorm"] == 9
    assert all(k.abi_binding.device_kernel_expansion == ("Add",) and k.output_ports[0].physical_shape == (128,) for k in qk)
    ks_q36, _, q36 = _compile("qwen3.6-35b-a3b", _A3, "bf16", ep=4)
    assert len(q36) == 2 and all(k.output_ports[0].physical_shape == (256,) for k in q36)
    assert ks_q36["s0.l0.norm1"].abi_binding.device_kernel_expansion == ("GemmaRmsNorm",)
    ks_q24, _, q24 = _compile("qwen3.8-2.4t-a95b", _A3, "w8a8_dynamic", ep=4)
    assert not q24 and ks_q24["s0.l0.norm1"].abi_binding.device_kernel_expansion == ("GemmaRmsNorm",)
    ks_s5, _, q_s5 = _compile("step-5-preview", _A5, "bf16", ep=4)
    assert not q_s5 and "s0.l0.norm1.gamma_shift" not in ks_s5
    ks_q30, _, _ = _compile("qwen3-30b-a3b", _A3, "w8a8_dynamic", ep=4)
    assert not any(oid.endswith(".gamma_shift") for oid in ks_q30)


@pytest.mark.tier0
def test_dflash_standard_norms_and_a5_standalone_unit_offset_decomposition() -> None:
    ks_df, _, _ = _compile("qwen3.6-35b-a3b", _A3, "w8a8_dynamic", ep=4, spec_method="dflash", mtp_proposal_tokens=15)
    assert tuple(ks_df[k].abi_binding.device_kernel_expansion for k in ("draft0.s0.l0.norm1", "draft0.s0.l0.norm2", "draft0.final_norm")) == (("RmsNorm",), ("AddRmsNormBias",), ("AddRmsNormBias",))
    assert not any(oid.startswith("draft0.") and oid.endswith(".gamma_shift") for oid in ks_df)
    ks_a5, syms_a5, _ = _compile("qwen3.8-27b", _A5, "w8a8_mxfp8")
    assert ks_a5["s0.l0.norm1.gamma_shift"].abi_binding.device_kernel_expansion == ("Add",)
    assert ks_a5["s0.l0.norm1"].abi_binding.device_kernel_expansion == ("RmsNorm",) and syms_a5["GemmaRmsNorm"] == 0
    ks_st5, syms_st5, _ = _compile("step-3.5-flash", _A5, "bf16", ep=4)
    assert syms_st5["GemmaRmsNorm"] == 0 and syms_st5["RmsNorm"] == 9 and ks_st5["s0.l0.norm1.gamma_shift"].output_ports[0].physical_shape == (4096,)


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_gemma_rmsnorm_matches_shifted_gamma_rmsnorm() -> None:
    torch, torch_npu = require_live_npu()
    dev = torch.device("npu", torch.npu.current_device())
    x, w = torch.randn((4, 256), dtype=torch.bfloat16, device=dev), torch.randn((256,), dtype=torch.bfloat16, device=dev) * 0.1
    gemma_out, _ = torch_npu.npu_gemma_rms_norm(x, w, epsilon=1e-6)
    shifted_out, _ = torch_npu.npu_rms_norm(x, w + 1.0, epsilon=1e-6)
    torch.npu.synchronize()
    assert torch.allclose(gemma_out.float(), shifted_out.float(), atol=3e-2, rtol=3e-2)
