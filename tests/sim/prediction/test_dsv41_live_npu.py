# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DeepSeek-V4.1 Ascend live-NPU parity tests and TileLang MqsmlaKernel canonicalizer tests."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS, SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_MODEL = "deepseek-v4.1-flash"
_LAYERS = 2
_CONTEXT = 512
_DSPARK_PROPOSALS = 3
_DSPARK_ACCEPTANCE = 2.0
_DSPARK_TOKENS = _DSPARK_PROPOSALS + 1
_HIDDEN_SIZE = 5120
_Q_PROJ_DIM = 1280
_MOE_INTER = 2304
_ROUTED_EXPERTS = 384
_TOP_K = 6
_LOCAL_EXPERTS = 2
_KV_LATENT_DIM = 512
_ROPE_DIM = 64
_CACHE_SLOTS = 8
_GROUP_COUNT = 8
_K_GROUP = 4
_MANGLED_MQSMLA_0 = (
    "_Z30kernel_MqsmlaKernel___call___0"
    "42KernelArgTensor_bfloat16_t_2d_Device_ds_ssS_"
    "37KernelArgTensor_float_2d_Device_ss_ss"
    "43KernelArgTensor_uint8_t_4d_Device_ddss_dsss"
)
_MANGLED_MQSMLA_1 = "_Z31kernel_MqsmlaKernel___call___1242KernelArgTensor_bfloat16_t_2d_Device_ds_ss"
_MANGLED_MQSMLA_BASE = "_Z28kernel_MqsmlaKernel___call__42KernelArgTensor_float_2d"
_MANGLED_METADATA = "_Z23_mqsmla_metadata_kernel19_MqsmlaMetadataArgs_interface"
_MANGLED_GENERIC_META = "_Z15metadata_kernel4Args_interface"
_MANGLED_FA_INFER = "_Z7FAInferIu6__bf16fL6Format0ELS0_0EEvPh"


def _first_kernel(
    plan: PhysicalKernelPlan, device_symbol: str, *, role_suffix: str | None = None,
) -> PhysicalKernelOp:
    matches = [
        kernel for _, rank_kernels in plan.kernels_by_rank for kernel in rank_kernels
        if kernel.abi_binding.device_kernel_expansion == (device_symbol,)
        and (role_suffix is None or str(kernel.occurrence_key[-1]).endswith(role_suffix))
    ]
    assert matches, f"missing {device_symbol} kernel in physical plan"
    return matches[0]


def _compile_and_evaluate(
    sku: str, options: dict[str, Any], required_symbols: set[str],
) -> PhysicalKernelPlan:
    case = api.compose_case(_MODEL, sku, options={"layers": _LAYERS, "admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", 1, _CONTEXT, 1, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.hardware_env.canonical_sku == sku
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation().value
    assert conservation.is_clean and conservation.checked_entries > 0
    receipt = spine.evaluate(plan, request.scope)
    assert receipt.summary.step_span_ns > 0 and len(receipt.kernels) > 0
    observed_symbols = {
        sym for _, rank_kernels in plan.kernels_by_rank
        for kernel in rank_kernels for sym in kernel.abi_binding.device_kernel_expansion
    }
    assert required_symbols <= observed_symbols
    return plan


def _require_live_device() -> tuple[Any, Any, str, Any]:
    import torch
    import torch_npu

    assert torch_npu.npu.is_available() and torch_npu.npu.device_count() >= 1
    torch_npu.npu.set_device(0)
    sku = str(torch_npu.npu.get_device_name(0)).strip()
    assert sku in STAGE_E_ACTIVE_SKUS
    return torch, torch_npu, sku, torch.device("npu", torch_npu.npu.current_device())


def _run_dsv41_core_ops(torch: Any, torch_npu: Any, dev: Any) -> dict[str, Any]:
    x = torch.randn((_DSPARK_TOKENS, _HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
    norm, _ = torch_npu.npu_rms_norm(x, torch.ones((_HIDDEN_SIZE,), dtype=torch.bfloat16, device=dev), epsilon=1e-6)
    qx, act_scale = torch_npu.npu_dynamic_quant(norm)
    q_proj = torch_npu.npu_quant_matmul(
        qx,
        torch.randint(-4, 4, (_HIDDEN_SIZE, _Q_PROJ_DIM), dtype=torch.int8, device=dev),
        torch.ones((_Q_PROJ_DIM,), dtype=torch.bfloat16, device=dev),
        pertoken_scale=act_scale,
        output_dtype=torch.bfloat16,
    )
    dq_out, dq_scale = torch_npu.npu_dequant_swiglu_quant(
        torch.randint(-16, 16, (_DSPARK_TOKENS, 2 * _MOE_INTER), dtype=torch.int32, device=dev),
        weight_scale=torch.ones((2 * _MOE_INTER,), dtype=torch.float32, device=dev),
        activation_scale=act_scale,
        bias=None, quant_scale=None, quant_offset=None, group_index=None, activate_left=True, quant_mode=1,
    )
    routed_rows = _DSPARK_TOKENS * _TOP_K
    (g_out,) = torch_npu.npu_grouped_matmul(
        [torch.randint(-4, 4, (routed_rows, _MOE_INTER), dtype=torch.int8, device=dev)],
        [torch.randint(-4, 4, (_LOCAL_EXPERTS, _MOE_INTER, _HIDDEN_SIZE), dtype=torch.int8, device=dev)],
        scale=[torch.ones((_LOCAL_EXPERTS, _HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)],
        per_token_scale=[torch.ones((routed_rows,), dtype=torch.float32, device=dev)],
        group_list=torch.tensor([routed_rows // _LOCAL_EXPERTS, routed_rows], dtype=torch.int64, device=dev),
        split_item=3, group_type=0, group_list_type=0, output_dtype=torch.bfloat16,
    )
    local_eidx = torch.arange(_TOP_K, dtype=torch.int32, device=dev).remainder(_LOCAL_EXPERTS)
    local_eidx = local_eidx.unsqueeze(0).expand(_DSPARK_TOKENS, _TOP_K).contiguous()
    exp_tok, row_idx, active_cnt, _ = torch_npu.npu_moe_init_routing_v2(
        norm, local_eidx, active_num=routed_rows, expert_capacity=0, expert_num=_LOCAL_EXPERTS,
        drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        quant_mode=-1, active_expert_range=[0, _LOCAL_EXPERTS], row_idx_type=0,
    )
    probs = torch.full((_DSPARK_TOKENS, _TOP_K), 1.0 / _TOP_K, dtype=torch.bfloat16, device=dev)
    unperm = torch_npu.npu_moe_token_unpermute(exp_tok, row_idx, probs=probs)
    return {
        "norm": norm, "qx": qx, "act_scale": act_scale, "q_proj": q_proj,
        "dq_out": dq_out, "dq_scale": dq_scale, "g_out": g_out,
        "active_cnt": active_cnt, "unperm": unperm,
    }


@pytest.mark.tier0
def test_canonicalize_symbol_maps_tilelang_mangled_mqsmla_only() -> None:
    from scripts.dev.audit_stage_e_launch_parity import canonicalize_symbol

    for mangled in (_MANGLED_MQSMLA_0, _MANGLED_MQSMLA_1, _MANGLED_MQSMLA_BASE):
        assert canonicalize_symbol(mangled) == "MqsmlaKernel"
    assert canonicalize_symbol(f"  {_MANGLED_MQSMLA_0}  ") == "MqsmlaKernel"
    unchanged = (
        "MqsmlaKernel", _MANGLED_METADATA, _MANGLED_GENERIC_META, _MANGLED_FA_INFER,
        "kernel_MqsmlaKernelOther", "_Z30kernel_MqsmlaKernelOther___call___0",
        "_Z0kernel_MqsmlaKernel___call___0", f"{_MANGLED_MQSMLA_0}!bad",
        "SparseFlashMla", "SparseFlashMlaVllm", "MatMulV3", "DynamicQuantV2",
    )
    for symbol in unchanged:
        assert canonicalize_symbol(symbol) == symbol


@pytest.mark.tier0
def test_launch_parity_matches_mangled_mqsmla_csv_and_direct_launches(tmp_path: Path) -> None:
    from scripts.dev.audit_stage_e_launch_parity import (
        Launch,
        compare_launches,
        observed_launch,
        read_device_types,
    )

    csv_path = tmp_path / "a5_mqsmla_capture.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("Type", "Stream ID", "Input Shapes", "Input Data Types", "Output Shapes", "Output Data Types", "Duration(us)"))
        writer.writerow(("RmsNorm", "0", "4,5120", "BFLOAT16", "4,5120", "BFLOAT16", "3.1"))
        writer.writerow((_MANGLED_MQSMLA_0, "0", "N/A", "N/A", "N/A", "N/A", "42.5"))
        writer.writerow((_MANGLED_METADATA, "0", "N/A", "N/A", "N/A", "N/A", "2.0"))
        writer.writerow(("MatMulV3", "0", "4,5120;5120,1280", "BFLOAT16;BFLOAT16", "4,1280", "BFLOAT16", "11.0"))

    observed = read_device_types(csv_path)
    assert tuple(row.symbol for row in observed) == ("RmsNorm", "MqsmlaKernel", _MANGLED_METADATA, "MatMulV3")
    assert observed_launch(_MANGLED_MQSMLA_1, "0", None, None, None, None, 10.0).symbol == "MqsmlaKernel"
    csv_cmp = compare_launches(("RmsNorm", "MqsmlaKernel", _MANGLED_METADATA, "MatMulV3"), observed)
    assert csv_cmp["passed"] and csv_cmp["exact_ordered_match"] and csv_cmp["lcs_ratio"] == 1.0
    assert compare_launches(("MqsmlaKernel",), (_MANGLED_MQSMLA_0,))["passed"]
    assert compare_launches((Launch("MqsmlaKernel"),), (Launch(_MANGLED_MQSMLA_1),))["passed"]
    mismatch = compare_launches(("MqsmlaKernel",), (_MANGLED_METADATA,))
    assert not mismatch["passed"] and mismatch["lcs_length"] == 0


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_dsv41_live_npu_operator_kernels_on_a3() -> None:
    torch, torch_npu, _, dev = _require_live_device()
    torch.manual_seed(0)
    core = _run_dsv41_core_ops(torch, torch_npu, dev)

    logits = torch.randn((_DSPARK_TOKENS, _ROUTED_EXPERTS), dtype=torch.float32, device=dev)
    bias = torch.zeros((_ROUTED_EXPERTS,), dtype=torch.float32, device=dev)
    g_weights, g_ids, _ = torch_npu.npu_moe_gating_top_k(
        logits, k=_TOP_K, bias=bias, k_group=_K_GROUP, group_count=_GROUP_COUNT,
        group_select_mode=1, renorm=0, norm_type=1, out_flag=False, routed_scaling_factor=1.0, eps=1e-20,
    )
    q_rope = torch.randn((1, _DSPARK_TOKENS, 1, _ROPE_DIM), dtype=torch.bfloat16, device=dev)
    q_rot = torch_npu.npu_rotary_mul(
        q_rope,
        torch.ones((1, _DSPARK_TOKENS, 1, _ROPE_DIM), dtype=torch.bfloat16, device=dev),
        torch.zeros((1, _DSPARK_TOKENS, 1, _ROPE_DIM), dtype=torch.bfloat16, device=dev),
    )
    cache = torch.zeros((_CACHE_SLOTS, _KV_LATENT_DIM), dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([[1], [3], [5], [7]], dtype=torch.int32, device=dev)
    updates = torch.arange(1, _DSPARK_TOKENS + 1, dtype=torch.bfloat16, device=dev).unsqueeze(1).expand(_DSPARK_TOKENS, _KV_LATENT_DIM).contiguous()
    torch_npu.npu_scatter_nd_update_(cache, slots, updates)
    torch_npu.npu.synchronize()

    routed_rows = _DSPARK_TOKENS * _TOP_K
    assert core["norm"].shape == (_DSPARK_TOKENS, _HIDDEN_SIZE) and core["norm"].dtype == torch.bfloat16
    assert core["qx"].shape == (_DSPARK_TOKENS, _HIDDEN_SIZE) and core["qx"].dtype == torch.int8
    assert core["act_scale"].shape == (_DSPARK_TOKENS,) and core["act_scale"].dtype == torch.float32
    assert core["q_proj"].shape == (_DSPARK_TOKENS, _Q_PROJ_DIM) and core["q_proj"].dtype == torch.bfloat16
    assert core["dq_out"].shape == (_DSPARK_TOKENS, _MOE_INTER) and core["dq_out"].dtype == torch.int8
    assert core["dq_scale"].shape == (_DSPARK_TOKENS,) and core["dq_scale"].dtype == torch.float32
    assert core["g_out"].shape == (routed_rows, _HIDDEN_SIZE) and core["g_out"].dtype == torch.bfloat16
    assert core["active_cnt"].cpu().tolist() == [routed_rows // _LOCAL_EXPERTS, routed_rows // _LOCAL_EXPERTS]
    assert core["unperm"].shape == (_DSPARK_TOKENS, _HIDDEN_SIZE) and core["unperm"].dtype == torch.bfloat16
    assert g_weights.shape == (_DSPARK_TOKENS, _TOP_K) and g_weights.dtype == torch.float32
    assert g_ids.shape == (_DSPARK_TOKENS, _TOP_K) and g_ids.dtype == torch.int32
    assert bool(torch.isfinite(core["q_proj"]).all()) and bool(torch.isfinite(core["g_out"]).all())
    torch.testing.assert_close(core["unperm"], core["norm"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q_rot, q_rope)
    expected_cache = torch.zeros_like(cache)
    expected_cache[1::2] = updates
    torch.testing.assert_close(cache, expected_cache)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_dsv41_live_npu_spine_parity_w8a8_w4a8_and_dspark() -> None:
    torch, torch_npu, sku, dev = _require_live_device()
    dtype_codes = {torch.bfloat16: "bf16", torch.int8: "int8", torch.float32: "fp32", torch.int32: "int32"}

    if sku.startswith("Ascend910"):
        common_a3 = {
            "RmsNorm", "DynamicQuant", "QuantBatchMatmulV3", "GroupedMatmul",
            "MoeGatingTopKHash", "MoeTokenUnpermute", "InplacePartialRotaryMul", "ScatterNdUpdateSk",
        }
        _compile_and_evaluate(sku, {"quant": "w8a8", "enable_mlapo": True, "mix_placement": True}, common_a3 | {"GroupedMatmulSwigluQuant", "DequantSwigluQuant"})
        _compile_and_evaluate(sku, {"quant": "w4a8_dynamic", "enable_mlapo": True, "mix_placement": True}, common_a3 | {"GroupedMatmulSwigluQuantV2"})
        plan = _compile_and_evaluate(
            sku,
            {
                "quant": "w8a8", "spec_method": "dspark",
                "mtp_proposal_tokens": _DSPARK_PROPOSALS, "mtp_acceptance_length": _DSPARK_ACCEPTANCE,
                "enable_mlapo": True, "mix_placement": True,
            },
            common_a3 | {"GroupedMatmulSwigluQuant", "DequantSwigluQuant", "RotaryPositionEmbedding"},
        )
        assert any(k.occurrence_key[-1] == "draft0.embedding" for _, ks in plan.kernels_by_rank for k in ks)
        core = _run_dsv41_core_ops(torch, torch_npu, dev)
        torch_npu.npu.synchronize()
        paired: tuple[tuple[str, str | None, tuple[Any, ...]], ...] = (
            ("RmsNorm", "s0.l0.norm1", (core["norm"],)),
            ("DynamicQuant", None, (core["qx"], core["act_scale"])),
            ("DequantSwigluQuant", None, (core["dq_out"], core["dq_scale"])),
            ("GroupedMatmul", None, (core["g_out"],)),
            ("MoeTokenUnpermute", "s0.l0.unpack", (core["unperm"],)),
        )
    else:
        plan = _compile_and_evaluate(
            sku,
            {
                "tp": 1, "ep": 1, "quant": "w8a8_mxfp8", "kv_cache_dtype": "fp8",
                "indexer_kv_dtype": "fp8", "enable_mlapo": True, "mix_placement": True,
            },
            {
                "RmsNorm", "DynamicMxQuant", "GroupedMatmul", "GroupedMatmulSwigluQuantV2",
                "KvCompressEpilogV2", "MoeGatingTopKHash", "MoeTokenUnpermute", "InplacePartialRotaryMul",
            },
        )
        norm_out, _ = torch_npu.npu_rms_norm(
            torch.randn((1, _KV_LATENT_DIM), dtype=torch.bfloat16, device=dev),
            torch.ones((_KV_LATENT_DIM,), dtype=torch.bfloat16, device=dev),
            epsilon=1e-6,
        )
        unperm_out = torch_npu.npu_moe_token_unpermute(
            torch.randn((_TOP_K, _HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
            torch.arange(_TOP_K, dtype=torch.int32, device=dev),
            probs=torch.full((1, _TOP_K), 1.0 / _TOP_K, dtype=torch.bfloat16, device=dev),
        )
        torch_npu.npu.synchronize()
        paired = (
            ("RmsNorm", "s0.l0.kv_norm", (norm_out,)),
            ("MoeTokenUnpermute", "s0.l0.unpack", (unperm_out,)),
        )

    for symbol, role_suffix, live_outputs in paired:
        kernel = _first_kernel(plan, symbol, role_suffix=role_suffix)
        expected_ports = tuple((p.physical_shape, p.dtype.value) for p in kernel.output_ports)
        actual_ports = tuple((tuple(t.shape), dtype_codes[t.dtype]) for t in live_outputs)
        assert actual_ports == expected_ports, f"{symbol} mismatch: {actual_ports} != {expected_ports}"
