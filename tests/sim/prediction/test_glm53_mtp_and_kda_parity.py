# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for GLM-5.3-Flash quantized MTP, KeyPool reuse, KDA scatter, and MoE scale gather."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.physical_plan import VectorNormKernelSpec
from mindie_agent.sim.schema.stack import ResolvedStackOptions
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import instantiate_runtime_quant_plan

pytestmark = pytest.mark.tier1

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_PROMPT_4K = 4096
_PROMPT_512 = 512
_OUTPUT_TOKENS = 48
_MTP_STEPS = 3
_QUERY_TOKENS_MTP3 = 1 + _MTP_STEPS
_DECODE_BATCH = 4
_ALLGATHER_BATCH = 16
_LAYERS_16 = 16
_LAYERS_8 = 8
_DP_2 = 2
_TP_2 = 2
_EP_4 = 4
_TP_4 = 4
_DP_1 = 1
_MEGAMOE_LEVEL = 3
_EXPECTED_TARGET_MOE_LAYERS_16 = 13
_EXPECTED_TARGET_KDA_LAYERS_16 = 12
_MTP_ACCEPTANCE_LEN = 2.0
_MXFP8_SCALE_GROUPS = 64
_MXFP8_SCALE_PACK = 2
_ALLGATHER_LOCAL_ROWS = _ALLGATHER_BATCH * _EP_4

_ZERO_LOSSY_MARKERS = (
    "eh_norm",
    "cann_keypool_state_gather",
    "cann_keypool_nonempty_inputs",
    "index_topk",
    "recurrent_write_output",
    "sp_residual_concat",
    "final_norm.affine.before.x.0",
    "final_norm.affine.before.residual.0",
)


def _assert_no_elementwise_generic(plan_kernels) -> None:
    generic_hits = [
        kernel.occurrence_key[-1]
        for kernel in plan_kernels
        if isinstance(kernel.spec, VectorNormKernelSpec)
        and kernel.spec.variant == "elementwise_generic"
        and any(marker in kernel.occurrence_key[-1] for marker in _ZERO_LOSSY_MARKERS)
    ]
    assert generic_hits == []


def test_quant_policy_emits_glm53_draft_ports_with_bf16_eh_proj_and_indexer() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_512,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
    })
    full_model = load_model("glm-5.3-flash")
    stack_opts = ResolvedStackOptions("vllm-ascend", "shipping")

    for checkpoint_id, expected_quant in (
        ("Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8", "mx_fp8"),
        ("Eco-Tech/GLM-5.3-Flash-w8a8", "w8a8"),
    ):
        checkpoint = lookup_curated_checkpoint(checkpoint_id).value
        plan = instantiate_runtime_quant_plan(
            full_model, checkpoint, case.machine, case.runtime.parallel, stack_opts,
            role="colocated", phase="decode",
        )
        draft_methods = {
            role: abi.linear_method
            for (scope, _layer_idx, role), abi in plan.port_abis
            if scope == "draft"
        }
        assert draft_methods["eh_proj"] == "dense"
        assert draft_methods["mla.kv_b_proj"] == "dense"
        assert draft_methods["indexer.wk"] == "dense"
        assert draft_methods["indexer.weights_proj"] == "dense"
        assert draft_methods["mlp.gate"] == "dense"
        assert draft_methods["mla.q_a_proj"] == expected_quant
        assert draft_methods["mla.q_b_proj"] == expected_quant
        assert draft_methods["mla.kv_a_proj_with_mqa"] == expected_quant
        assert draft_methods["mla.o_proj"] == expected_quant
        assert draft_methods["mlp.experts.w13"] == expected_quant
        assert draft_methods["mlp.experts.w2"] == expected_quant
        assert draft_methods["mlp.shared_expert.gate_proj"] == expected_quant
        assert draft_methods["mlp.shared_expert.up_proj"] == expected_quant
        assert draft_methods["mlp.shared_expert.down_proj"] == expected_quant

    k31 = load_model("kimi-k3.1")
    k31_ck = lookup_curated_checkpoint("Eco-Tech/Kimi-K3.1-w8a8-mxfp8")
    if k31_ck.present:
        k31_plan = instantiate_runtime_quant_plan(
            k31, k31_ck.value, case.machine, case.runtime.parallel, stack_opts,
            role="colocated", phase="decode",
        )
        k31_draft_methods = {
            role: abi.linear_method
            for (scope, _layer_idx, role), abi in k31_plan.port_abis
            if scope == "draft"
        }
        assert all(method == "dense" for method in k31_draft_methods.values())


# Compiles and evaluates 16L A5 MXFP8 MegaMoe3+MTP3+SP (~16s local / >30s under A3 farm concurrency).
@pytest.mark.case_timeout(90)
def test_glm53_a5_mxfp8_megamoe3_mtp3_sp_fused_eh_norm_and_kpool_reuse() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "enable_fused_mc2": _MEGAMOE_LEVEL,
        "installed_providers": ["cann_ops_transformer"],
    })
    request = StepRequest("decode", _QUERY_TOKENS_MTP3, _PROMPT_4K, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    env = spine.resolve_environment(request)
    inv = spine.resolve_invocation(request, environment=env)
    result = api.evaluate_step(case, request)
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()

    ops_by_id = {op.op_id: op for op in inv.logical_graphs[0]}
    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    _assert_no_elementwise_generic(kernels)

    # 1. Quantized MTP unlocks MegaMoe on ALL target + ALL 3 MTP draft layers, keeping eh_proj/router BF16.
    target_megamoe = [
        k.occurrence_key[-1] for k in kernels
        if not k.occurrence_key[-1].startswith("draft") and k.abi_binding.aclnn_symbol == symbols.MegaMoe
    ]
    draft_megamoe = [
        k.occurrence_key[-1] for k in kernels
        if k.occurrence_key[-1].startswith("draft") and k.abi_binding.aclnn_symbol == symbols.MegaMoe
    ]
    phantom_draft_gmm = [
        k.occurrence_key[-1] for k in kernels
        if k.occurrence_key[-1].startswith("draft") and "GroupedMatmul" in k.abi_binding.aclnn_symbol
    ]
    assert len(target_megamoe) == _EXPECTED_TARGET_MOE_LAYERS_16
    assert len(draft_megamoe) == _MTP_STEPS
    assert phantom_draft_gmm == []
    assert by_name["draft0.features"].abi_binding.aclnn_symbol == symbols.Matmul
    assert by_name["draft0.s0.l0.router"].abi_binding.aclnn_symbol == symbols.Matmul

    # 2. Fused _fused_eh_norm_kernel (no duplicate enorm/hnorm) + complete ports/NativeCallDeclaration + SSA vector.
    for step in range(_MTP_STEPS):
        prefix = f"draft{step}."
        assert prefix + "enorm" not in ops_by_id
        assert prefix + "hnorm" not in ops_by_id
        eh_op = ops_by_id[prefix + "eh_norm"]
        assert eh_op.execution.lowering.native_kind.value.value == "_fused_eh_norm_kernel"
        assert eh_op.execution.lowering.native_call.value.abi_id.value == "_fused_eh_norm_kernel"
        assert tuple(p.port.value for p in eh_op.ports.tensor_inputs) == (
            "pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr",
        )
        assert tuple(p.port.value for p in eh_op.ports.tensor_outputs) == ("out_ptr",)
        eh_kernel = by_name[prefix + "eh_norm"]
        assert isinstance(eh_kernel.spec, VectorNormKernelSpec)
        assert eh_kernel.spec.variant == "ssa"

    # 3. MTP SP sequence: norm1 -> sp_gather -> MLA -> reduce_scatter -> AddRmsNormBias -> MoE -> ConcatD -> Gather(2H) -> Slice x2 -> AddRmsNormBias.
    ordered_draft0 = [k.occurrence_key[-1] for k in kernels if k.occurrence_key[-1].startswith("draft0.")]
    expected_sp_chain = (
        "draft0.eh_norm",
        "draft0.features",
        "draft0.s0.l0.norm1",
        "draft0.s0.l0.attention.sp_gather",
        "draft0.s0.l0.output_reduce.reduce_scatter",
        "draft0.s0.l0.norm2",
        "draft0.sp_residual_concat",
        "draft0.sp_output_gather",
        "draft0.final_norm.affine.before.x.0",
        "draft0.final_norm.affine.before.residual.0",
        "draft0.final_norm",
    )
    positions = [ordered_draft0.index(name) for name in expected_sp_chain]
    assert positions == sorted(positions)
    assert by_name["draft0.s0.l0.norm2"].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
    assert by_name["draft0.sp_residual_concat"].abi_binding.aclnn_symbol == symbols.Cat
    assert by_name["draft0.final_norm.affine.before.x.0"].abi_binding.aclnn_symbol == "aclnnSlice"
    assert by_name["draft0.final_norm.affine.before.residual.0"].abi_binding.aclnn_symbol == "aclnnSlice"
    assert by_name["draft0.final_norm"].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
    assert by_name["draft0.sp_output_gather"].output_ports[0].logical_shape[-1] == 2 * case.model.hidden_size

    # 4. index_share_for_mtp_iteration: draft0 runs KeyPool + cache write + PoolKeyIndexer; draft1 & draft2 skip them.
    assert "draft0.s0.l0.cann_key_pool" in by_name
    assert "draft0.s0.l0.cann_keypool_cache_write" in by_name
    assert "draft0.s0.l0.cann_pool_key_indexer" in by_name
    assert "draft0.s0.l0.index_topk" in by_name
    for reused_step in (1, 2):
        for skipped in (
            "cann_keypool_state_gather",
            "cann_key_pool",
            "cann_keypool_cache_write",
            "cann_keypool_nonempty_inputs",
            "cann_pool_key_indexer",
            "index_topk",
        ):
            assert f"draft{reused_step}.s0.l0.{skipped}" not in by_name


def test_glm53_a3_w8a8_mtp3_quantized_draft_and_non_recoverssm_kda_scatter_update() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend910_9382", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "recover_ssm": False,
    })
    request = StepRequest("decode", _QUERY_TOKENS_MTP3, _PROMPT_4K, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    env = spine.resolve_environment(request)
    inv = spine.resolve_invocation(request, environment=env)
    result = api.evaluate_step(case, request)
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()

    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    _assert_no_elementwise_generic(kernels)

    # Quantized W8A8 MTP on A3 uses GroupedMatmulSwigluQuant, keeping eh_proj BF16.
    assert by_name["draft0.s0.l0.expert_down.quantize"].abi_binding.aclnn_symbol == symbols.GroupedMatmulSwigluQuant
    assert by_name["draft0.features"].abi_binding.aclnn_symbol == symbols.Matmul

    # Non-RecoverSSM speculative decode emits ScatterUpdate (aclnnInplaceIndexCopy) after every KDA RecurrentKda.
    kda_writes = [op for op in inv.logical_graphs[0] if op.op_id.endswith(".recurrent_write_output")]
    assert len(kda_writes) == _EXPECTED_TARGET_KDA_LAYERS_16
    sample = kda_writes[0]
    assert sample.execution.lowering.native_kind.value.value == "ScatterUpdate"
    call = sample.execution.lowering.native_call.value
    assert call.abi_id.value == "aclnnInplaceIndexCopy"
    assert call.native_kinds == ("ScatterUpdate",)
    assert tuple(p.port.value for p in sample.ports.tensor_inputs) == ("var", "indices", "updates")
    assert tuple(p.dtype.value.value for p in sample.ports.tensor_inputs) == ("bf16", "int32", "bf16")
    assert tuple(p.port.value for p in sample.ports.tensor_outputs) == ("var",)
    write_kernel = by_name[sample.op_id]
    assert isinstance(write_kernel.spec, VectorNormKernelSpec)
    assert write_kernel.spec.variant == "ssa"


def test_glm53_pure_decode_kda_write_output_and_tp4_ep4_dp1_mxfp8_scale_gather() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP_1,
        "tp": _TP_4,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
    })
    request = StepRequest("decode", 1, _PROMPT_4K, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    result = api.evaluate_step(case, request)
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    _, kernels = result.physical_plan.kernels_by_rank[0]
    _assert_no_elementwise_generic(kernels)

    pure_writes = [k for k in kernels if k.occurrence_key[-1].endswith(".recurrent_write_output")]
    assert len(pure_writes) == _EXPECTED_TARGET_KDA_LAYERS_16
    assert all(
        k.abi_binding.aclnn_symbol == "_write_output"
        and isinstance(k.spec, VectorNormKernelSpec)
        and k.spec.variant == "ssa"
        for k in pure_writes
    )

    # Task 3: AllGatherTokenPartition preserves 3D MXFP8 (16, 64, 2) -> (64, 64, 2) and 1D W8A8 (16,) -> (64,).
    allgather_mxfp8 = replace(case, runtime=replace(case.runtime, moe_recipe="allgather"))
    req_ag = StepRequest("decode", 1, _PROMPT_4K, _ALLGATHER_BATCH, scope="model", admission_mode=_PROBE)
    spine_ag = CanonicalOriginSpine(allgather_mxfp8)
    inv_ag = spine_ag.resolve_invocation(req_ag, environment=spine_ag.resolve_environment(req_ag))
    scale_gather_mxfp8 = next(op for op in inv_ag.logical_graphs[0] if op.op_id == "s0.l3.moe_scale_gather")
    assert scale_gather_mxfp8.ports.tensor_inputs[0].shape.value == (
        _ALLGATHER_BATCH, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )
    assert scale_gather_mxfp8.ports.tensor_outputs[0].shape.value == (
        _ALLGATHER_LOCAL_ROWS, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )
    assert scale_gather_mxfp8.logical_outputs[0].shape == (
        _ALLGATHER_LOCAL_ROWS, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )

    case_w8a8 = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8",
        "dp": _DP_1,
        "tp": _TP_4,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _ALLGATHER_BATCH,
    })
    allgather_w8a8 = replace(case_w8a8, runtime=replace(case_w8a8.runtime, moe_recipe="allgather"))
    spine_w8 = CanonicalOriginSpine(allgather_w8a8)
    inv_w8 = spine_w8.resolve_invocation(req_ag, environment=spine_w8.resolve_environment(req_ag))
    scale_gather_w8a8 = next(op for op in inv_w8.logical_graphs[0] if op.op_id == "s0.l3.moe_scale_gather")
    assert scale_gather_w8a8.ports.tensor_inputs[0].shape.value == (_ALLGATHER_BATCH,)
    assert scale_gather_w8a8.ports.tensor_outputs[0].shape.value == (_ALLGATHER_LOCAL_ROWS,)


# Compiles and evaluates 16L/8L A5 MXFP8 RecoverSSM+MTP/DSpark (~28s local / >30s under A3 farm concurrency).
@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(
    ("model_id", "spec_method", "layers"),
    [
        pytest.param("glm-5.3-flash", "mtp", _LAYERS_16, id="glm53-flash-mtp"),
        pytest.param("kimi-k3.1", "dspark", _LAYERS_8, id="kimi-k31-dspark"),
    ],
)
def test_recoverssm_verify_and_commit_launch_order_on_glm53_and_k31(
    model_id: str, spec_method: str, layers: int,
) -> None:
    case = api.compose_case(model_id, "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": layers,
        "quant": "w8a8_mxfp8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_512,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": spec_method,
        "mtp_proposal_tokens": _MTP_STEPS,
        "mtp_acceptance_length": _MTP_ACCEPTANCE_LEN,
        "recover_ssm": True,
    })
    request = StepRequest("decode", _QUERY_TOKENS_MTP3, _PROMPT_512, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(request, environment=spine.resolve_environment(request))
    result = api.evaluate_step(case, request)
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()

    ops_by_id = {op.op_id: op for op in inv.logical_graphs[0]}
    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    names = [kernel.occurrence_key[-1] for kernel in kernels]

    # RecoverSSM uses _kda_recoverssm_verify_kernel (never ScatterUpdate) and commits after acceptance.
    assert not any(name.endswith(".recurrent_write_output") for name in names)
    verify_op = ops_by_id["s0.l0.recurrent_scan0"]
    assert verify_op.execution.lowering.native_call.value.abi_id.value == "_kda_recoverssm_verify_kernel"
    assert len(verify_op.ports.tensor_inputs) > 0
    assert len(verify_op.ports.tensor_outputs) > 0
    assert by_name["s0.l0.recurrent_scan0"].abi_binding.aclnn_symbol == "_kda_recoverssm_verify_kernel"

    expected_commit_chain = (
        "s0.l0.recurrent_scan0",
        "accept",
        "s0.kda_prepare_commit_plan",
        "s0.kda_compact_conv_state",
        "s0.recover_ssm_commit",
    )
    commit_positions = [names.index(op_name) for op_name in expected_commit_chain]
    assert commit_positions == sorted(commit_positions)
    assert by_name["s0.kda_prepare_commit_plan"].abi_binding.aclnn_symbol == "_prepare_commit_plan_kernel"

    if spec_method == "dspark":
        assert by_name["draft0.features"].abi_binding.aclnn_symbol == symbols.Matmul
        assert by_name["draft0.s0.l0.mla_prolog_v3"].abi_binding.device_kernel_expansion == ("MlaPrologV3",)
        assert by_name["draft0.s0.l0.output"].abi_binding.aclnn_symbol == symbols.Matmul


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_glm53_clipped_swiglu_and_mtp_plan_on_live_sku() -> None:
    import torch
    import torch_npu
    from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    dev = torch.device("npu:0")
    gate_up = torch.tensor([[10.0, 2.0, -10.0, 3.0]], device=dev, dtype=torch.bfloat16)
    clipped = torch_npu.npu_clipped_swiglu(gate_up, dim=-1, alpha=1.702, limit=7.0, interleaved=False)
    torch_npu.npu.synchronize()
    assert clipped.shape == (1, 2) and clipped.dtype == torch.bfloat16 and torch.isfinite(clipped).all().item()

    case = api.compose_case("glm-5.3-flash", sku, options={
        "admission_mode": _PROBE,
        "layers": 4,
        "quant": "w8a8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_512,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "mtp_acceptance_length": _MTP_ACCEPTANCE_LEN,
    })
    request = StepRequest("decode", _QUERY_TOKENS_MTP3, _PROMPT_512, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    result = api.evaluate_step(case, request)
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    assert result.physical_plan.hardware_env.canonical_sku == sku
    assert result.span_ms > 0.0
    kernels = result.physical_plan.kernels_by_rank[0][1]
    assert any(k.occurrence_key[-1].startswith("draft0.") for k in kernels)
    assert all(k.family != "elementwise_generic" for k in kernels)
