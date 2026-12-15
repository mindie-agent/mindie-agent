# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Campaign I closure live-NPU pack: MindIE-Sim A3 structure plus real torch_npu kernels vs CPU references."""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections import Counter
from importlib.metadata import version
from typing import Any

import pytest
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    StackReleasePin,
)
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(60),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]

_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_Q4 = StackReleasePin.ASCEND_QWEN4_PREVIEW.value
_MOE4 = {"tp": 4, "ep": 4}
_STRUCT: dict[str, tuple[tuple[str, dict[str, Any], frozenset[str]], ...]] = {
    "qwen4": (("qwen4-35b-a3b", {"tp": 2, "ep": 2, "quant": "bf16", "stack_version": _Q4}, frozenset({
        "TextGatedResidual", "_hc_combine_final_kernel", "_pack_qsa_group_indices_kernel", "_store_qsa_rows_kernel",
        "RecurrentGatedDeltaRule"})),),
    "stock_gdn": (
        ("qwen3.8-27b", {"tp": 2, "quant": "bf16"}, frozenset({"RecurrentGatedDeltaRule", "CausalConv1d"})),
        ("qwen3.6-35b-a3b", {"tp": 2, "ep": 2, "quant": "bf16"}, frozenset({"RecurrentGatedDeltaRule", "MoeGatingTopK"})),
    ),
    "minimax": (
        ("minimax-m3.1-flash", {**_MOE4, "quant": "w8a8_dynamic"}, frozenset({"MsaIndexScore", "ClippedSwiglu", "GemmaRmsNorm"})),
        ("minimax-m2.7", {**_MOE4, "quant": "bf16", "enable_fused_mc2": 1}, frozenset({"DispatchFFNCombineBF16", "MoeGatingTopK"})),
    ),
    "stepfun": tuple((m, {**_MOE4, "quant": "w8a8_dynamic"}, frozenset({"GemmaRmsNorm", "GroupedMatmulSwigluQuant", "SwiGlu"}))
                      for m in ("step-3.7-flash", "step-3.5-flash")),
    "gemma4": (
        ("gemma-4-26b-a4b", {"tp": 2, "ep": 2, "quant": "bf16"}, frozenset({"RmsNorm", "TopKV2", "Gelu", "GroupedMatmul"})),
        ("gemma-4-31b", {"tp": 2, "quant": "bf16"}, frozenset({"RmsNorm", "Gelu"})),
    ),
    "w4a4_laos": (("qwen3-32b", {"tp": 4, "quant": "w4a4_dynamic"}, frozenset({"DynamicQuant", "QuantBatchMatmulV3"})),),
    "turboquant_kv": (("deepseek-v3.2", {"tp": 16, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "turboquant_4bit_nc"},
                       frozenset({"KvQuantSparseFlashAttention", "AscendQuantV2"})),),
    "static_w8a8": (("deepseek-v3.2", {"tp": 16, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"},
                     frozenset({"MlaPreprocess", "AscendQuantV2", "QuantBatchMatmulV3"})),),
}


def _live() -> tuple[Any, Any, str, Any]:
    import torch
    import torch_npu

    assert torch_npu.npu.is_available() and torch_npu.npu.device_count() >= 1
    torch_npu.npu.set_device(0)
    sku = str(torch_npu.npu.get_device_name(0)).strip()
    assert sku in STAGE_E_ACTIVE_SKUS and sku.startswith("Ascend910"), sku
    torch.manual_seed(0)
    return torch, torch_npu, sku, torch.device("npu", torch_npu.npu.current_device())


def _structure(model: str, sku: str, opts: dict[str, Any]) -> tuple[Any, Counter[str]]:
    tp = int(opts.get("tp", 1))
    ep = int(opts.get("ep", 1))
    raw_pin = str(opts.get("stack_version", _RC1))
    stack_pin = "rc1" if raw_pin == _RC1 else raw_pin
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=1, ep=ep),
        env=RuntimeEnv(stack_pin=stack_pin),
        opt=OptimizationSpec(
            quant=str(opts["quant"]),
            kv_cache_dtype=str(opts["kv_cache_dtype"]) if "kv_cache_dtype" in opts else UNSET,
            fused_mc2=int(opts["enable_fused_mc2"]) if "enable_fused_mc2" in opts else UNSET,
            graph_capture="full_decode_only",
        ),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=2048)), evaluate=True)
    plan = compiled.physical_plan
    assert plan.hardware_env.canonical_sku == sku
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert compiled.evaluated_origin.present and len(compiled.evaluated_origin.value.kernels) > 0
    return (
        compiled.verified_program.graph,
        Counter(s for k in plan.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion),
    )


def _close(torch: Any, live: Any, ref: Any, tol: float) -> None:
    torch.testing.assert_close(live.float().cpu(), ref.float(), rtol=tol, atol=tol)


def _unpack_int4(torch: Any, packed: Any) -> Any:
    words = packed.cpu().to(torch.int64) & 0xFFFFFFFF
    nib = (words.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 0xF
    return torch.where(nib >= 8, nib - 16, nib).reshape(*packed.shape[:-1], -1)


def _gemma_rms_ref(torch: Any, x: Any, w: Any) -> Any:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())


def _live_qwen4(torch: Any, torch_npu: Any, dev: Any) -> None:
    t, n, d = 4, 4, 256
    x, h_out = torch.randn(t, n, d, dtype=torch.bfloat16), torch.randn(t, d, dtype=torch.bfloat16)
    a = torch.rand(t, n, n)
    h_res, h_post = (a + a.transpose(1, 2)) / 2, torch.rand(t, n)
    hc = torch_npu.npu_mhc_post(x.to(dev), h_res.to(dev), h_out.to(dev), h_post.to(dev))
    ref = torch.einsum("tij,tid->tjd", h_res, x.float()) + h_post.unsqueeze(-1) * h_out.float().unsqueeze(1)
    _close(torch, hc, ref, 5e-2)
    gate, resid = torch.randn(t, d, dtype=torch.bfloat16), torch.randn(t, d, dtype=torch.bfloat16)
    gated = resid.to(dev) + torch.sigmoid(gate.to(dev)) * h_out.to(dev)
    _close(torch, gated, resid.float() + torch.sigmoid(gate.float()) * h_out.float(), 3e-2)
    q, kv, sel = torch.randn(8, 128, dtype=torch.bfloat16), torch.randn(64, 128, dtype=torch.bfloat16), torch.tensor([3, 17, 40, 63])
    attn = torch.softmax((q.to(dev) @ kv.to(dev)[sel.to(dev)].T).float() / 128**0.5, -1) @ kv.to(dev)[sel.to(dev)].float()
    _close(torch, attn, torch.softmax(q.float() @ kv.float()[sel].T / 128**0.5, -1) @ kv.float()[sel], 3e-2)


def _live_stock_gdn(torch: Any, torch_npu: Any, dev: Any) -> None:
    b, h, dk, dv = 4, 2, 128, 128
    q = torch.nn.functional.normalize(torch.randn(b, h, dk), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(b, h, dk), dim=-1).bfloat16()
    v, state = torch.randn(b, h, dv, dtype=torch.bfloat16), (0.1 * torch.randn(b, h, dv, dk)).bfloat16()
    beta, g = torch.sigmoid(torch.randn(b, h)).bfloat16(), -torch.rand(b, h) * 0.5
    live_state = state.to(dev)
    # The pinned FLA overlay exports a B+1 metadata ABI. A bare CANN
    # installation instead consumes B positive lengths through torch_npu.
    if importlib.util.find_spec("fla_npu") is not None:
        assert version("flash-linear-attention-npu-a3") == "26.11.0.dev20261126+7b0b1b7"
        recurrence = importlib.import_module("fla_npu.ops.ascendc").recurrent_gated_delta_rule
        lengths = [0] + [1] * b
    else:
        recurrence = torch_npu.npu_recurrent_gated_delta_rule
        lengths = [1] * b
    out = recurrence(
        q.to(dev), k.to(dev), v.to(dev), live_state, beta=beta.to(dev), scale=dk**-0.5,
        actual_seq_lengths=torch.tensor(lengths, dtype=torch.int32, device=dev),
        ssm_state_indices=torch.arange(b, dtype=torch.int32, device=dev), g=g.to(dev),
    )
    s = state.float() * torch.exp(g).view(b, h, 1, 1)
    delta = (v.float() - torch.einsum("bhvk,bhk->bhv", s, k.float())) * beta.float().unsqueeze(-1)
    s = s + delta.unsqueeze(-1) * k.float().unsqueeze(-2)
    _close(torch, out, torch.einsum("bhvk,bhk->bhv", s, q.float()) * dk**-0.5, 5e-2)
    assert live_state.shape == state.shape and not torch.equal(live_state.cpu(), state)
    _close(torch, live_state, s, 5e-2)
    x, w = torch.randn(4, 512, dtype=torch.bfloat16), 0.1 * torch.randn(512, dtype=torch.bfloat16)
    _close(torch, torch_npu.npu_gemma_rms_norm(x.to(dev), w.to(dev), epsilon=1e-6)[0], _gemma_rms_ref(torch, x, w), 3e-2)


def _live_minimax(torch: Any, torch_npu: Any, dev: Any) -> None:
    x = 4 * torch.randn(8, 512, dtype=torch.bfloat16)
    out = torch_npu.npu_clipped_swiglu(x.to(dev), alpha=1.702, limit=7.0, bias=1.0, interleaved=True)
    glu, lin = x.float()[..., ::2].clamp(max=7.0), x.float()[..., 1::2].clamp(-7.0, 7.0)
    _close(torch, out, glu * torch.sigmoid(1.702 * glu) * (lin + 1.0), 5e-2)
    q, keys, w = torch.randn(4, 64), torch.randn(256, 64), torch.rand(4)
    score = (torch.relu(q.to(dev) @ keys.to(dev).T) * w.to(dev).unsqueeze(-1)).sum(0)
    _close(torch, torch.topk(score, 16).values, torch.topk((torch.relu(q @ keys.T) * w.unsqueeze(-1)).sum(0), 16).values, 2e-2)
    tokens, hidden, experts, top_k = 8, 256, 4, 2
    xt, weights = torch.randn(tokens, hidden, dtype=torch.bfloat16), (0.05 * torch.randn(experts, hidden, hidden)).bfloat16()
    eidx = torch.topk(torch.randn(tokens, experts), top_k).indices.to(torch.int32)
    probs = torch.softmax(torch.randn(tokens, top_k), -1).bfloat16()
    exp_tok, row_idx, counts, _ = torch_npu.npu_moe_init_routing_v2(
        xt.to(dev), eidx.to(dev), active_num=tokens * top_k, expert_capacity=0, expert_num=experts, drop_pad_mode=0,
        expert_tokens_num_type=1, expert_tokens_num_flag=True, quant_mode=-1, active_expert_range=[0, experts], row_idx_type=0,
    )
    (ffn,) = torch_npu.npu_grouped_matmul([exp_tok], [weights.to(dev)], group_list=counts.to(torch.int64),
                                          split_item=3, group_type=0, group_list_type=1)
    moe = torch_npu.npu_moe_token_unpermute(ffn, row_idx, probs=probs.to(dev))
    ref = sum(probs.float()[:, j:j + 1] * torch.einsum("th,thn->tn", xt.float(), weights.float()[eidx[:, j].long()])
              for j in range(top_k))
    _close(torch, moe, ref, 5e-2)


def _live_stepfun(torch: Any, torch_npu: Any, dev: Any) -> None:
    x, w = torch.randn(4, 4096, dtype=torch.bfloat16), 0.1 * torch.randn(4096, dtype=torch.bfloat16)
    _close(torch, torch_npu.npu_gemma_rms_norm(x.to(dev), w.to(dev), epsilon=1e-6)[0], _gemma_rms_ref(torch, x, w), 3e-2)
    gu = torch.randn(4, 2 * 1280, dtype=torch.bfloat16)
    ref = torch.nn.functional.silu(gu.float()[:, :1280]) * gu.float()[:, 1280:]
    _close(torch, torch_npu.npu_swiglu(gu.to(dev), dim=-1), ref, 3e-2)


def _live_gemma4(torch: Any, torch_npu: Any, dev: Any) -> None:
    x, w = torch.randn(4, 2816, dtype=torch.bfloat16), torch.randn(2816, dtype=torch.bfloat16)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    _close(torch, torch_npu.npu_rms_norm(x.to(dev), w.to(dev), epsilon=1e-6)[0], ref, 3e-2)
    logits = torch.randn(4, 128)
    (live_vals, live_ids), (ref_vals, ref_ids) = torch.topk(logits.to(dev), 8), torch.topk(logits, 8)
    _close(torch, live_vals, ref_vals, 0.0)
    assert live_ids.cpu().tolist() == ref_ids.tolist()
    h = torch.randn(4, 2112, dtype=torch.bfloat16)
    _close(torch, torch_npu.npu_gelu(h.to(dev), approximate="tanh"), torch.nn.functional.gelu(h.float(), approximate="tanh"), 3e-2)


def _live_w4a4_laos(torch: Any, torch_npu: Any, dev: Any) -> None:
    x, w = torch.randn(8, 256, dtype=torch.bfloat16), torch.randint(-8, 8, (256, 128), dtype=torch.int32)
    xq, xs = torch_npu.npu_dynamic_quant(x.to(dev), dst_type=torch.quint4x2)
    xi, xs = _unpack_int4(torch, xq), xs.cpu().float()
    assert xi.shape == x.shape and int(xi.abs().max()) <= 8
    assert bool(((xi.float() * xs.unsqueeze(-1) - x.float()).abs() <= xs.unsqueeze(-1) * 0.51 + 1e-2).all())
    w_scale = torch.rand(128) * 0.01 + 0.005
    out = torch_npu.npu_quant_matmul(xq, torch_npu.npu_convert_weight_to_int4pack(w.to(dev)), w_scale.to(dev),
                                     pertoken_scale=xs.to(dev), output_dtype=torch.bfloat16)
    _close(torch, out, (xi.float() @ w.float()) * xs.unsqueeze(-1) * w_scale, 2e-2)


def _live_turboquant_kv(torch: Any, torch_npu: Any, dev: Any) -> None:
    kv = torch.randn(16, 576, dtype=torch.bfloat16)
    scale = (kv.float().abs().amax(0) / 7.0).bfloat16()
    codes8 = torch_npu.npu_quantize(kv.to(dev), scale.to(dev), None, torch.qint8, -1)
    ref = torch.clamp(torch.round(kv.float() / scale.float()), -8, 7)
    assert int((codes8.cpu().float() - ref).abs().max()) <= 1
    packed, row_scale = torch_npu.npu_dynamic_quant(kv.to(dev), dst_type=torch.quint4x2)
    codes, row_scale = _unpack_int4(torch, packed), row_scale.cpu().float().unsqueeze(-1)
    assert packed.dtype == torch.int32 and packed.numel() * 4 == kv.numel() // 2 and codes.shape == kv.shape
    assert int(codes.min()) >= -8 and int(codes.max()) <= 7
    assert bool(((codes.float() * row_scale - kv.float()).abs() <= row_scale * 0.51 + 1e-2).all())


def _live_static_w8a8(torch: Any, torch_npu: Any, dev: Any) -> None:
    x, w = torch.randn(4, 512, dtype=torch.bfloat16), torch.randint(-8, 8, (512, 256), dtype=torch.int8)
    scale, offset = torch.full((512,), 0.05, dtype=torch.bfloat16), torch.zeros(512, dtype=torch.bfloat16)
    xq = torch_npu.npu_quantize(x.to(dev), scale.to(dev), offset.to(dev), torch.qint8, -1)
    ref_q = torch.clamp(torch.round(x.float() / scale.float()), -128, 127)
    assert xq.dtype == torch.int8 and int((xq.cpu().float() - ref_q).abs().max()) <= 1
    deq = (torch.rand(256) * 0.01 + 0.005).bfloat16()
    out = torch_npu.npu_quant_matmul(xq, w.to(dev), deq.to(dev), output_dtype=torch.bfloat16)
    _close(torch, out, (xq.cpu().float() @ w.float()) * deq.float(), 2e-2)


_LIVE = {
    "qwen4": _live_qwen4, "stock_gdn": _live_stock_gdn, "minimax": _live_minimax, "stepfun": _live_stepfun,
    "gemma4": _live_gemma4, "w4a4_laos": _live_w4a4_laos, "turboquant_kv": _live_turboquant_kv, "static_w8a8": _live_static_w8a8,
}


@pytest.mark.parametrize("family", tuple(_STRUCT))
def test_campaign1_closure_structure_and_live_npu_kernels(family: str) -> None:
    torch, torch_npu, sku, dev = _live()
    for model, opts, required in _STRUCT[family]:
        logical_graph, symbols = _structure(model, sku, opts)
        assert required <= set(symbols), f"{model}: missing {sorted(required - set(symbols))}"
        if family == "turboquant_kv":
            cache_abi = logical_graph.checkpoint_quant.cache_state_abi
            assert (cache_abi.main_kv_dtype, cache_abi.fa_quant_mode, symbols["MlaPreprocess"]) == (DTypeCode.INT4, "turboquant_sfa", 0)
    if family == "stock_gdn":
        assert all(p.norm_unit_offset for p in load_model("qwen3.8-27b").layer_plans)
        assert not any(p.norm_unit_offset for p in load_model("qwen4-35b-a3b").layer_plans)
    if family == "minimax":
        with pytest.raises(ModelingError, match="cann_megamoe_fusion"):
            _structure("minimax-m3", sku, {**_MOE4, "quant": "bf16", "enable_fused_mc2": 3})
    _LIVE[family](torch, torch_npu, dev)
    torch_npu.npu.synchronize()
