# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-2b declarative ABI resolution parity checks."""

from collections import Counter

import pytest
from _support.clean_step import build_clean_spec
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import _DECLARED_TRITON_ABIS
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest
from tests.sim.hub._fixtures import compose_hub_case, evaluate_hub_step

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _kernel_symbols(model: str, hw: str, **opts: object) -> Counter[str]:
    spec = build_clean_spec(model, hw, options={"admission_mode": _PROBE, "layers": 4, **opts})
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    # An implicit decode batch is replicated independently on every DP rank.
    plan = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512))).physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return Counter(sym for k in dict(plan.kernels_by_rank)[0] for sym in k.abi_binding.device_kernel_expansion)


def test_a3_qwen4_hc_qsa_indexer_gdn_and_fp32_router_closures() -> None:
    syms = _kernel_symbols("qwen3.8-flash-next", _A3, quant="w8a8", tp=2, ep=2)
    assert syms["TextGatedResidual"] > 0
    assert syms["_hc_combine_final_kernel"] > 0
    assert syms["_store_qsa_rows_kernel"] > 0
    assert syms["LightningIndexerV2"] > 0
    assert syms["_layer_norm_fwd_1pass_kernel_npu"] > 0
    assert syms["layer_norm_gated_fwd_kernel"] == 0
    assert syms["MatMulV3"] > 0


def test_qwen3_next_gdn_prepare_and_norm_without_zero_leaf_aiv() -> None:
    syms = _kernel_symbols("qwen3-next", _A3, quant="bf16", tp=4, ep=4)
    assert syms["fused_qkvzba_split_reshape_cat_kernel"] > 0
    assert syms["_layer_norm_fwd_1pass_kernel_npu"] > 0
    assert syms["MatMulV3"] > 0
    q30 = _kernel_symbols("qwen3-30b-a3b", _A3, quant="w8a8_dynamic", tp=4, ep=4)
    assert q30["MatMulV3"] > 0


def test_kda_norm_and_situ_separate_from_gdn_and_swiglustep() -> None:
    k3 = _kernel_symbols("kimi-k3", _A3, quant="w8a8_dynamic", tp=1, dp=4, ep=4)
    assert k3["layer_norm_gated_fwd_kernel"] > 0
    assert k3["_layer_norm_fwd_1pass_kernel_npu"] == 0
    assert k3["DequantSituQuant"] > 0
    assert k3["_swiglustep_kernel"] == 0
    k31 = _kernel_symbols("kimi-k3.1", _A5, quant="w4a8_mxfp", tp=1, dp=4, ep=4)
    assert k31["layer_norm_gated_fwd_kernel"] > 0


def test_dsv32_c8kv_dsv4_compressor_and_dsv41_flagship_isolation() -> None:
    opts = {"quant": "w8a8_dynamic", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8", "tp": 1, "dp": 4, "ep": 4}
    d32 = _kernel_symbols("deepseek-v3.2", _A3, **opts)
    assert d32["KvQuantSparseFlashAttention"] > 0
    assert d32["InterleaveRope"] > 0
    assert d32["_triton_rope_siso"] > 0
    case = compose_hub_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 4, **opts})
    assert evaluate_hub_step(case, StepRequest("decode", 1, 512, (1,) * 4, scope="model", admission_mode=_PROBE))
    d4 = _kernel_symbols("deepseek-v4-flash", _A3, quant="w4a8_dynamic", tp=1, dp=2, ep=2)
    assert d4["Compressor"] > 0 and d4["Muls"] > 0
    d41 = _kernel_symbols("deepseek-v4.1-flash", _A3, quant="w4a8", tp=1, dp=2, ep=2)
    assert d41["Compressor"] == 0


@pytest.mark.parametrize(("hw", "expected"), [
    (_A3, "split_qkv_rmsnorm_rope_kernel"),
    (_A5, "split_qkv_rmsnorm_rope_simt_kernel"),
])
def test_1d_text_split_qkv_rmsnorm_rope_dispatch(hw: str, expected: str) -> None:
    syms = _kernel_symbols("qwen3-32b", hw, quant="bf16", tp=4, ep=1)
    assert syms[expected] > 0


def test_gemma4_a5_paired_rope_geluv2_topk_div_and_moe_muls_add() -> None:
    syms = _kernel_symbols("gemma-4-26b-a4b", _A5, quant="bf16", tp=4, ep=4)
    assert syms["_triton_rope"] > 0
    assert syms["GeluV2"] > 0 and syms["Gelu"] == 0
    assert syms["TopKV2"] > 0
    assert syms["RealDiv"] > 0
    assert _DECLARED_TRITON_ABIS["moe_muls_add"].symbol == "muls_add_kernel"
