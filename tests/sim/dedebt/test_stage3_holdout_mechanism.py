# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 3 holdout for the pre-allocation W4A8-MXFP4 routed weight check.

The adapter calls validate_weight_shapes before get_weight in both pins.
Only a28bbccfd overrides the empty base method for this MoE scheme.
"""

from __future__ import annotations

import os
from contextlib import nullcontext

import pytest
from _support.clean_step import build_clean_spec
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.frontend.driver import admit_and_compile_step, compile_logical_step
from mindie_agent.sim.hub.lowering.ssa_ops import validate_routed_expert_partition
from mindie_agent.sim.hub.spine import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.stack_rules import ApplicabilityDomain, resolve_stack_policy_bundle
from mindie_agent.sim.spec import DecodeRequest
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.live_npu_arch import require_live_arch

_RC = "v0.34.0rc1@f76408ca"
_NIGHTLY = "nightly-main@a28bbccfd"
_ROUTED = "deepseek-v4.1-flash"
_W4A8 = "w4a8_mxfp4"
_LOADER_ERROR = "w4a8_mxfp4_routed_expert_partition:width=288:group=32:required_multiple=64"


def _scenario(
    pin: str, model: str, quant: str, tp: int, ep: int, *, sku: str = "Ascend950DT_9582",
) -> ResolvedScenario:
    spec = build_clean_spec(
        model, sku, tp=tp, dp=1, ep=ep, pp=1, layers=1,
        quant=quant, kv_cache_dtype="bf16", stack_version=pin, graph_capture_mode="none",
        prompt_tokens=512, output_tokens=32, max_model_len=2048, max_num_seqs=8,
        max_num_batched_tokens=1024, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    return resolve_scenario(spec, enforce_production_admission=False)


@pytest.mark.parametrize(("pin", "error"), [
    (_NIGHTLY, _LOADER_ERROR),
    (_RC, "vector_mx_requires_complete_published_groups"),
])
def test_nine_mx_groups_fail_at_the_pinned_stage(pin: str, error: str) -> None:
    scenario = _scenario(pin, _ROUTED, _W4A8, 8, 1)
    layer = scenario.model_spec.layer_plans[0]
    assert layer.ffn_activation == "silu"
    assert scenario.model_spec.moe_intermediate_size // scenario.parallel.etp == 288
    # RC1 pads the odd weight scale tail. Its later SwiGLU input (2 * 288)
    # still fails the device's 128-element requirement in MX quant mode 2.
    with pytest.raises(ModelingError, match=f"^{error}$"):
        compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512)))


@pytest.mark.parametrize("pin", [_RC, _NIGHTLY])
def test_non_mx_domain_keeps_the_hardware_rejection(pin: str) -> None:
    domain = ApplicabilityDomain(workload_domain="llm", arch_family="A3")
    policy = resolve_stack_policy_bundle("vllm_ascend", pin, domain)
    assert not policy.moe.supports_mxfp_quant
    validate_routed_expert_partition(
        policy, weight_dtype=DTypeCode.FP4_E2M1, activation_dtype=DTypeCode.FP8_E4M3,
        weight_block=(1, 32), intermediate_size_per_partition=288,
    )
    # Reject the unsupported ISA while resolving quantization, before any
    # routed partition validation or kernel compilation can take place.
    with pytest.raises(SimDiagnosticError) as caught:
        _scenario(pin, _ROUTED, _W4A8, 8, 1, sku="Ascend910_9362")
    assert (caught.value.code, caught.value.field_path) == ("SIM_RESOLVE_QUANT_ISA_UNSUPPORTED", "opt.quant")
    assert caught.value.offending_value == _W4A8


@pytest.mark.parametrize(("framework", "pin", "release"), [
    ("vllm_ascend", _RC, "rc1"),
    ("vllm_ascend", "0.19.1rc2.dev@90f2e7b91", "mounted_dev"),
    ("vllm_ascend", "qwen4-35b-a3b@cd01a021", "qwen4_preview"),
    ("raw_eager", _NIGHTLY, "nightly"),
])
def test_other_policies_keep_their_original_loader_scope(framework: str, pin: str, release: str) -> None:
    domain = ApplicabilityDomain(workload_domain="llm", arch_family="A5")
    policy = resolve_stack_policy_bundle(framework, pin, domain)
    assert (policy.framework, policy.release) == (framework, release)
    validate_routed_expert_partition(
        policy, weight_dtype=DTypeCode.FP4_E2M1, activation_dtype=DTypeCode.FP8_E4M3,
        weight_block=(1, 32), intermediate_size_per_partition=288,
    )


def test_loader_scope_is_the_pinned_routed_quant_method() -> None:
    domain = ApplicabilityDomain(workload_domain="llm", arch_family="A5")
    fp4, fp8 = DTypeCode.FP4_E2M1, DTypeCode.FP8_E4M3
    policy = resolve_stack_policy_bundle("vllm_ascend", _NIGHTLY, domain)
    assert policy.release_manifest.head_commit == "a28bbccfd"
    for weight, activation, group in ((fp4, fp4, 32), (fp8, fp8, 32), (fp4, fp8, 16), (fp4, fp8, 64)):
        validate_routed_expert_partition(
            policy, weight_dtype=weight, activation_dtype=activation, weight_block=(1, group),
            intermediate_size_per_partition=288,
        )
    for width, allowed in ((63, False), (64, True), (65, False), (256, True), (288, False), (320, True)):
        error = f"partition:width={width}:group=32:required_multiple=64"
        with nullcontext() if allowed else pytest.raises(ModelingError, match=error):
            validate_routed_expert_partition(
                policy, weight_dtype=fp4, activation_dtype=fp8, weight_block=(1, 32),
                intermediate_size_per_partition=width,
            )


@pytest.mark.parametrize("pin", [_RC, _NIGHTLY])
@pytest.mark.parametrize(("model", "quant", "tp", "ep", "width"), [
    (_ROUTED, _W4A8, 4, 1, 576),
    (_ROUTED, _W4A8, 8, 8, 2304),
    (_ROUTED, "bf16", 8, 1, 288),
    ("qwen3-30b-a3b", _W4A8, 2, 1, 384),
    ("qwen3-30b-a3b", "bf16", 2, 1, 384),
    ("qwen3-8b", _W4A8, 2, 1, 0),
    ("qwen3-8b", "bf16", 2, 1, 0),
])
def test_unchanged_partitions_keep_real_gmm_ports_and_conservation(
    pin: str, model: str, quant: str, tp: int, ep: int, width: int,
) -> None:
    scenario = _scenario(pin, model, quant, tp, ep)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512)))
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    receipt = compiled.evaluated_origin.value
    assert receipt.kernels and receipt.summary.step_span_us > 0
    kernels = plan.kernels_by_rank[0][1]
    grouped = [k for k in kernels if k.abi_binding.aclnn_symbol == symbols.GroupedMatmulV4]
    if not width:
        assert not grouped
        assert any(k.spec.kind == "matrix" for k in kernels)
        return
    assert scenario.model_spec.moe_intermediate_size == width * scenario.parallel.etp
    up, down = grouped
    assert up.output_ports[0].logical_shape[-1] == 2 * width
    payload = down.input_ports[0]
    weight, = (p for p in down.input_ports if p.port_name == "weight")
    assert weight.logical_shape[-1] == payload.logical_shape[-1] == width
    scales = [p for p in down.input_ports if p.port_name == "activation_scales"]
    if quant == _W4A8:
        assert (weight.dtype, payload.dtype) == (DTypeCode.FP4_E2M1, DTypeCode.FP8_E4M3)
        scale, = scales
        assert scale.dtype == DTypeCode.FP8_E8M0
        assert scale.producer_op_id == payload.producer_op_id
        assert scale.logical_shape == (payload.logical_shape[0], width // 64, 2)
    else:
        assert not scales and weight.dtype == payload.dtype == DTypeCode.BF16


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_routed_mx_swiglu_requires_a_whole_pair_of_scale_groups() -> None:
    """Exercise the shared device boundary below the two distinct host policies."""
    torch, _ = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu", ordinal)
    rows = 16
    end = torch.tensor([rows], device=device, dtype=torch.int64)
    quantize = torch.ops._C_ascend.npu_swiglu_group_quant
    # TP=4 leaves 576 channels, 18 scale groups stored in nine pairs.
    x = torch.ones((rows, 2 * 576), device=device, dtype=torch.bfloat16)
    payload, scales, _ = quantize(x, None, end, dst_type=torch.float8_e4m3fn, quant_mode=2)
    torch.npu.synchronize()
    assert (payload.dtype, tuple(payload.shape)) == (torch.float8_e4m3fn, (rows, 576))
    assert (scales.dtype, tuple(scales.shape)) == (torch.float8_e8m0fnu, (rows, 9, 2))
    # TP=8 leaves an odd number of groups. The C++ binding checks before launch.
    with pytest.raises(RuntimeError, match="last dim of x should be divisible by 128"):
        quantize(x[:, :2 * 288].contiguous(), None, end, dst_type=torch.float8_e4m3fn, quant_mode=2)
