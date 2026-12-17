# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-2c frontend closures (MiniMax, Qwen3.8, DSV4, grouped int32)."""

import pytest
from mindie_agent.sim.frontend import admit_and_compile_step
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
    WorkloadSpec,
)

_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, options: dict[str, object], *, tokens: int = 1, context: int = 4096, bs: int | tuple[int, ...] = 1):
    del tokens
    tp = int(options.get("tp", 1))
    dp = int(options.get("dp", 1))
    ep = int(options.get("ep", 1))
    num_devices = max(tp * dp, ep, 1)
    providers = options.get("installed_providers")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=options.get("sp", UNSET)),
        env=RuntimeEnv(
            installed_providers=frozenset(providers) if isinstance(providers, (list, tuple, set, frozenset)) else UNSET,
        ),
        opt=OptimizationSpec(
            quant=str(options["quant"]) if "quant" in options else UNSET,
            fused_mc2=int(options["enable_fused_mc2"]) if "enable_fused_mc2" in options else UNSET,
        ),
        workload=WorkloadSpec(concurrency=int(options.get("concurrency", sum(bs) if isinstance(bs, tuple) else bs))),
        expert=ExpertOverrides(layers=int(options["layers"]) if "layers" in options else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    batch = sum(bs) if isinstance(bs, tuple) else bs
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=batch, ctx=context)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {node.op_id: node for _, rank_nodes in compiled.verified_program.graph.nodes_by_rank for node in rank_nodes}
    kernels = {k.occurrence_key[-1]: k for _, rank in compiled.physical_plan.kernels_by_rank for k in rank}
    return compiled, ops, kernels


def test_norm_quant_msa_and_fp4_boundaries_preserve_dense_and_gemma4() -> None:
    _, _, mm_k = _compile("minimax-m3.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert mm_k["s0.l1.norm1"].abi_binding.device_kernel_expansion == ("AddRmsNorm",)
    assert mm_k["s0.l1.qkv_quant"].abi_binding.device_kernel_expansion == ("DynamicQuant",)
    assert mm_k["s0.l1.norm2"].abi_binding.device_kernel_expansion == ("AddRmsNormDynamicQuant",)
    _, _, q_k = _compile("qwen3.8-27b", _A5, {"layers": 4, "quant": "w4a4_mxfp4", "tp": 2, "dp": 2, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert q_k["s0.l1.norm2"].abi_binding.device_kernel_expansion == ("AddRmsNorm",)
    assert q_k["s0.l1.gate_up_quant"].abi_binding.device_kernel_expansion == ("DynamicMxQuant",)
    _, _, g4_k = _compile("gemma-4-26b-a4b", _A5, {"layers": 4, "quant": "mxfp8", "tp": 2, "dp": 2, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert any("RmsNormDynamicMxQuant" in k.abi_binding.device_kernel_expansion for k in g4_k.values())


def test_minimax_a5_mxfp8_megamoe_admits_swigluoai() -> None:
    _, _, kernels = _compile(
        "minimax-m3.1-flash", _A5,
        {"layers": 5, "quant": "mxfp8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2, "enable_fused_mc2": 2, "installed_providers": ["cann_ops_transformer"]},
        bs=(1, 1),
    )
    exps = [sym for k in kernels.values() for sym in k.abi_binding.device_kernel_expansion]
    assert exps.count("MegaMoe") >= 2 and "GroupedMatmul" not in exps and "MoeDistributeDispatchV3" not in exps


def test_dsv4_weighted_pool_omits_post_compressor_rotary_and_keeps_a3_index_scatter() -> None:
    _, ops, kernels = _compile("deepseek-v4-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, context=4096)
    assert not ({"s0.l2.compress_rotary", "s0.l2.index_compress_rotary", "s0.l2.index_key_hadamard"} & set(ops))
    assert kernels["s0.l2.index_cache_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    assert kernels["s0.l2.index_scale_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    _, v41_ops, v41_k = _compile("deepseek-v4.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, context=4096)
    assert v41_k["s0.l2.compress_rotary"].abi_binding.device_kernel_expansion == ("InplacePartialRotaryMul",) and "s0.l2.compress_rotary" in v41_ops
