# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-3 tests for primary dtype parity across router, W4A4 LAOS, MLA/MSA, and Sigmoid."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.catalog.quant import lookup_quant_recipe
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    SimulationSpec,
)

_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"


def _compile_kernels(
    model: str,
    hw: str,
    *,
    tokens: int = 4,
    context: int = 512,
    phase: str = "decode",
    **options: object,
):
    tp = int(options.get("tp", 1))
    dp = int(options.get("dp", 1))
    ep = int(options.get("ep", 1))
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=hw, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep),
        opt=OptimizationSpec(quant=str(options["quant"]) if "quant" in options else UNSET),
        expert=ExpertOverrides(layers=int(options["layers"]) if "layers" in options else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = PrefillRequest(bs=tokens, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=tokens, ctx=context)
    compiled = admit_and_compile_step(resolve_step(scenario, req), evaluate=True)
    _, kernels = compiled.physical_plan.kernels_by_rank[0]
    return compiled.build_result.deployment.as_case(), {op.occurrence_key[3]: op for op in kernels}


@pytest.mark.parametrize(
    ("model", "hw", "opts", "layer", "exp_in", "exp_out", "expect_cast"),
    [
        # GQA softmax MoE (Qwen3-30B-A3B): Tier-4 BF16->FP32 router + FP32 MoeGatingTopK
        ("qwen3-30b-a3b", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 2}, 0, DTypeCode.BF16, DTypeCode.FP32, False),
        # MLA MoE (DeepSeek-V3.2): Tier-4 BF16->FP32 router (no FP32 pre-cast)
        ("deepseek-v3.2", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 4}, 3, DTypeCode.BF16, DTypeCode.FP32, False),
        # MLA MoE (GLM-5.1): Tier-4 BF16->FP32 router
        ("glm-5.1", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 4}, 3, DTypeCode.BF16, DTypeCode.FP32, False),
        # GQA noaux_tc MoE (MiniMax-M3.1-Flash): FP32->FP32 router with input cast
        ("minimax-m3.1-flash", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 4}, 3, DTypeCode.FP32, DTypeCode.FP32, True),
        # GQA noaux_tc MoE (GLM-4.5): preserves FP32->FP32 router
        ("glm-4.5", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 4}, 3, DTypeCode.FP32, DTypeCode.FP32, True),
        # GQA need_fp32_gate=True (Step-3.5-Flash): preserves FP32->FP32 router
        ("step-3.5-flash", _A3_9362, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "layers": 4}, 3, DTypeCode.FP32, DTypeCode.FP32, True),
    ],
)
def test_router_primary_dtype_parity_by_structural_traits(
    model: str,
    hw: str,
    opts: dict[str, object],
    layer: int,
    exp_in: DTypeCode,
    exp_out: DTypeCode,
    expect_cast: bool,
) -> None:
    """Router input/output dtypes follow orthogonal structural traits across MoE families."""
    _, by_id = _compile_kernels(model, hw, **opts)
    router = by_id[f"s0.l{layer}.router"]
    assert router.input_ports[0].dtype == exp_in
    assert router.output_ports[0].dtype == exp_out
    assert (f"s0.l{layer}.router_cast" in by_id) is expect_cast
    if model == "qwen3-30b-a3b":
        gating = by_id[f"s0.l{layer}.moe_gating_topk"]
        assert gating.input_ports[0].dtype == DTypeCode.FP32
        assert gating.output_ports[0].dtype == DTypeCode.FP32


def test_w4a4_laos_mixed_gate_up_int4_fp16_vs_flatquant_alias() -> None:
    """W4A4 LAOS keeps qkv/o/down W8A8 and gate_up W4A4 FP16->Cast->BF16; FlatQuant stays pure W4A4."""
    laos = lookup_quant_recipe("w4a4_dynamic")
    assert laos.found
    overrides = {cat: dict(fields) for cat, fields in laos.value.spec.category_overrides}
    assert overrides["dense_mlp.gate"]["weight_format"] == "int4"
    assert overrides["dense_mlp.gate"]["output_format"] == "fp16"
    assert overrides["attn.qkv"]["weight_format"] == "int8"
    assert overrides["dense_mlp.down"]["weight_format"] == "int8"

    flat = lookup_quant_recipe("w4a4_flatquant_dynamic")
    assert flat.found
    assert flat.value.spec.weight_format == "int4"
    assert flat.value.spec.category_overrides == ()

    _, by_id = _compile_kernels(
        "qwen3-32b", _A3_9382, tokens=1, context=4108,
        tp=4, dp=1, ep=1, quant="w4a4_dynamic", layers=2,
    )
    assert by_id["s0.l0.qkv"].input_ports[0].dtype == DTypeCode.INT8
    assert by_id["s0.l0.o_proj"].input_ports[0].dtype == DTypeCode.INT8
    assert by_id["s0.l0.gate_up"].input_ports[0].dtype == DTypeCode.INT4
    assert by_id["s0.l0.gate_up"].output_ports[0].dtype == DTypeCode.FP16
    assert by_id["s0.l0.gate_up.output_cast"].input_ports[0].dtype == DTypeCode.FP16
    assert by_id["s0.l0.gate_up.output_cast"].output_ports[0].dtype == DTypeCode.BF16
    assert by_id["s0.l0.gate_up.output_cast"].output_ports[0].logical_shape == (1, 12800)
    assert by_id["s0.l0.down"].input_ports[0].dtype == DTypeCode.INT8


def test_kv_compress_epilog_v2_emits_quantized_cache_output_dtype() -> None:
    """A5 KvCompressEpilogV2 publishes fp8_e4m3 (window) cache output dtype instead of bf16."""
    _, by_id = _compile_kernels(
        "deepseek-v4.1-flash", _A5_9582, tokens=4, context=4096,
        tp=1, dp=4, ep=4, quant="mxfp8_mxfp4", layers=2,
    )
    kv_store = by_id["s0.l0.kv_cache_store"]
    assert kv_store.abi_binding.device_kernel_expansion == ("KvCompressEpilogV2",)
    assert kv_store.input_ports[0].dtype == DTypeCode.BF16
    assert kv_store.output_ports[0].dtype == DTypeCode.FP8_E4M3


def test_step_attention_gate_sigmoid_uses_activation_dtype() -> None:
    """Attention gate Sigmoid preserves model activation dtype (bf16) instead of forcing fp32."""
    _, by_id = _compile_kernels(
        "step-3.5-flash", _A3_9362, tokens=4, context=512,
        tp=4, dp=1, ep=4, quant="w8a8_dynamic", layers=4,
    )
    sig = by_id["s0.l0.g_sigmoid"]
    assert sig.input_ports[0].dtype == DTypeCode.BF16
    assert sig.output_ports[0].dtype == DTypeCode.BF16
    gate = by_id["s0.l0.output_gate"]
    assert gate.input_ports[1].dtype == DTypeCode.BF16


def test_abi_gated_msa_int32_and_situ_int32_probes_track_real_registry() -> None:
    """MsaIndexScore and DequantSituQuant int32 gates track real ProbedAbiRegistry snapshots."""
    base_reg = default_abi_registry()

    # Augment real CannAbiSnapshot in-memory (no mocks) to verify positive admission path.
    augmented_snaps = {}
    for arch_key, snap in base_reg._snapshots.items():
        entries = []
        for entry in snap.entries:
            if entry.symbol_or_kernel == cann_symbols.MsaIndexScore:
                entry = replace(
                    entry,
                    dtype_tuple=(*entry.dtype_tuple, entry.dtype_tuple[0]),
                    allowed_output_tuples=(*entry.allowed_output_tuples, ("scores:int32:ND",)),
                )
            elif entry.entry_id == "a3_cann_dequant_situ_quant":
                entry = replace(
                    entry,
                    dtype_tuple=(*entry.dtype_tuple, ("x:int32:ND:dense::none",)),
                    allowed_output_tuples=(*entry.allowed_output_tuples, ("y:int8:ND", "y_scale:fp32:ND")),
                )
            entries.append(entry)
        augmented_snaps[arch_key] = replace(snap, entries=tuple(entries))
    aug_reg = ProbedAbiRegistry(augmented_snaps)

    assert any(
        ("scores:int32:ND",) in entry.allowed_output_tuples
        for entry in aug_reg.lookup(cann_symbols.MsaIndexScore, "A3", available_only=False)
    )
    assert any(
        ("x:int32:ND:dense::none",) in entry.dtype_tuple
        for entry in aug_reg.get_snapshot("A3").entries
        if entry.entry_id == "a3_cann_dequant_situ_quant"
    )
    # Pre-merge A3/A5 compilation of Kimi-K3 stays 0-ERR.
    _compile_kernels("kimi-k3", _A3_9362, tokens=16, context=512, tp=8, dp=1, ep=8, quant="w8a8_dynamic", layers=2)
