# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.gdn_call_builders import GDN_VERIFY_KERNEL
from mindie_agent.sim.prediction.frontend.gdn_linear_builders import (
    GdnDecodeOptions,
    _gdn_decode_logical,
)
from mindie_agent.sim.prediction.lowering import LogicalBuilder
from mindie_agent.sim.prediction.projections import bind_gdn_projection_quant
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.stack import ResolvedStackOptions
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import instantiate_runtime_quant_plan
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    resolve_recover_ssm_policy,
    validate_recover_ssm_eligibility,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_Q36 = "qwen3.6-35b-a3b"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _case(hardware, model=_Q36, **options):
    return compose_case(model, hardware, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 1, "sp": False,
        "enable_torch_compile": False, **options,
    })


def _compile(case, *, requests=()):
    groups = (1,) * case.runtime.parallel.dp
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest(
        "decode", 1, 256, groups, scope="model", requests=requests, admission_mode=_PROBE,
    ))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.verify_work_conservation().value.is_clean
    return invocation, plan


@pytest.mark.parametrize(("hardware", "method"), [(_A3, "dense"), (_A5, "mx_fp8")])
def test_gdn_packing_uses_checkpoint_operand_roles(hardware, method):
    case = _case(hardware, layers=4)
    if hardware == _A3:
        checkpoint = lookup_curated_checkpoint("Eco-Tech/Qwen3.6-35B-A3B-w8a8").value
    else:
        checkpoint = read_hf_quantization_config(
            {
                "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": [
                    f"model.layers.{layer}.linear_attn.in_proj_{role}"
                    for layer in range(3) for role in ("a", "b")
                ],
            },
            checkpoint_id=_Q36, base_config={"torch_dtype": "bfloat16"},
        )
    plan = instantiate_runtime_quant_plan(
        case.model, checkpoint, case.machine, case.runtime.parallel, ResolvedStackOptions("vllm-ascend", "shipping"),
        role="colocated", phase="decode",
    )
    model = bind_gdn_projection_quant(case.model, plan)
    view = RequestView("req", 1, 32, False, "decode")
    for layer in model.layer_plans[:3]:
        builder = LogicalBuilder("gdn", layer, 0, (view,), model, "decode")
        tensors = LogicalTensorLowering(
            builder.nodes, prefix=builder.prefix, common=builder.common,
            activation_dtype=model.activation_dtype,
        )
        _gdn_decode_logical(
            builder, builder.nodes, tensors, (view,), "hidden", 1, 8192, 16, 32, 128, 128, 1,
            GdnDecodeOptions(1, "analytical"), None,
        )
        for recipe in ("linear_qkvz", "linear_output", "linear_beta_alpha"):
            node = next(op for op in builder.nodes if op.op_id.endswith(f".{recipe}"))
            expected = "dense" if recipe == "linear_beta_alpha" else method
            assert node.quant.linear_method.value == expected
            if expected == "mx_fp8":
                assert (
                    node.quant.input_format.text_or(""), node.quant.weight_format.text_or(""),
                ) == ("fp8_e4m3", "fp8_e4m3")
                assert node.quant.activation_scale_format.text_or("") in {"e8m0", "fp8_e8m0"}
            else:
                assert node.quant.weight_format.text_or("") == "bf16"
    if hardware == _A3:
        abis = dict(plan.port_abis)
        assert abis["target", 3, "q_proj"].input_dtype == "int8"
        assert abis["target", 0, "mlp.experts.w13"].weight_dtype == "int8"


@pytest.mark.parametrize(("implementation", "external"), [("analytical", True), ("arch35_fp32", False)])
def test_decode_only_launches_external_gates_for_preprocessed_kernel_arguments(implementation, external):
    case = _case(_A5, quant="bf16", layers=1)
    (layer,) = case.model.layer_plans
    view = RequestView("req", 1, 32, False, "decode")
    builder = LogicalBuilder("gdn", layer, 0, (view,), case.model, "decode")
    tensors = LogicalTensorLowering(
        builder.nodes, prefix=builder.prefix, common=builder.common,
        activation_dtype=case.model.activation_dtype,
    )
    _gdn_decode_logical(
        builder, builder.nodes, tensors, (view,), "hidden", 1, 8192, 16, 32, 128, 128, 1,
        GdnDecodeOptions(1, implementation), None,
    )
    recipes = {
        op.execution.lowering.implementation.value_or(op.op_id.rsplit(".", 1)[-1])
        for op in builder.nodes
    } | {op.op_id.rsplit(".", 1)[-1] for op in builder.nodes}
    assert ("decode_q_l2norm" in recipes) == ("decode_k_l2norm" in recipes) == external
    assert ("ascend_gdn_decode_gating" in recipes) == external
    assert "linear_output_norm_gate" in recipes
    scan = next(op for op in builder.nodes if op.semantic_kind == "recurrent_vector")
    assert bool(scan.execution.kernels.value.recurrent.value.fused_qk_l2norm_ops) != external


@pytest.mark.parametrize("proposals", [0, 3])
def test_native_gdn_decode_conserves_fused_aiv_work(proposals):
    case = _case(_A5, "qwen3.5-35b-a3b", layers=1, quant="w4a4_mxfp4", recover_ssm=False,
                 spec_method="mtp" if proposals else "none", mtp_proposal_tokens=proposals)
    view = RequestView("req", proposals + 1, 256, bool(proposals), "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=proposals, draft_advanced_tokens=proposals)
    invocation, plan = _compile(case, requests=(view,))
    scan, = (kernel for kernel in plan.kernels_by_rank[0][1]
             if kernel.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert scan.spec.kind == "recurrent"
    assert scan.spec.lengths == (proposals + 1,)
    assert scan.spec.fused_qk_l2norm_ops > 0
    assert scan.spec.fused_gdn_gate_ops > 0
    leaf = CanonicalOriginSpine(case).lower_kernel(scan, invocation.environment.hardware).source
    assert leaf.total_work.total_aiv_ops == scan.spec.gdn_decode_work()


@pytest.mark.parametrize("changes", [
    {"pp": 2}, {"pcp": 2, "cp_plan": "pcp"}, {"cp": Slot.of(2), "tp": 2, "cp_plan": "dcp"}, {"tp": 3}, {},
])
def test_gdn_recoverssm_rejects_invalid_topology_and_rounding(changes):
    case = _case(_A3, quant="bf16")
    with pytest.raises(ModelingError, match="requires_pp1|requires_integral_gqa_tp|stochastic_rounding"):
        validate_recover_ssm_eligibility(
            case.model, recover_ssm_arg=Slot.of(True), track="shipping",
            parallel=replace(case.runtime.parallel, **changes),
            spec_method="mtp", proposal_count=2, stochastic_rounding=not changes,
        )


@pytest.mark.parametrize("revision", [StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY])
@pytest.mark.parametrize(("hardware", "state_dtype", "cache_mode"), [
    (_A3, "fp32", "private"), (_A5, "bf16", "shared"),
])
def test_shipping_gdn_recoverssm_runs_device_verify_and_grouped_commit(revision, hardware, state_dtype, cache_mode):
    model = load_model(_Q36)
    model = replace(model, layer_plans=LayerSequence.from_layers(
        replace(layer, recurrent_state_dtype=state_dtype) if layer.attention == "gdn" else layer
        for layer in model.layer_plans
    ))
    case = _case(hardware, model=model, quant="bf16", mtp_proposal_tokens=2, spec_method="ngram",
                 recover_ssm=True, prefix_cache_mode=cache_mode)
    case = replace(case, runtime=replace(case.runtime, stack_version=revision))
    view = RequestView("req", 3, 256, True, "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=2, draft_advanced_tokens=2)
    invocation, plan = _compile(case, requests=(view,))
    kernels = plan.kernels_by_rank[0][1]
    verify = [kernel for kernel in kernels if kernel.abi_binding.device_kernel_expansion == (GDN_VERIFY_KERNEL,)]
    assert len(verify) == 2
    (commit,) = [kernel for kernel in kernels
                 if kernel.spec.kind == "recurrent" and kernel.spec.variant == "recover_ssm_commit"]
    assert commit.spec.recover_ssm.value.num_layers == 2
    assert commit.spec.state_dtype == state_dtype
    assert commit.spec.recover_ssm.value.align_mode == ("mrv2_aligned" if cache_mode == "shared" else "none")
    assert commit.abi_binding.device_kernel_expansion == (
        "_commit_gdn_state_grouped_kernel" if hardware == _A5 else "_commit_gdn_state_kernel",
    )
    assert set(commit.data_deps) == {kernel.occurrence_key[-1] for kernel in verify}
    assert all("l2norm" not in kernel.occurrence_key[-1] and "delta_gates" not in kernel.occurrence_key[-1]
               for kernel in kernels)
    assert sum(op.execution.recurrent.state_contract.text_or() == "state_publish"
               for op in invocation.logical_graphs[0]) == 2
    assert all(effect[0][1].endswith(".recover_ssm_commit") for effect in invocation.program.graph.state_effects
               if effect[2] == "ssm")


def test_packed_gqa_output_gate_lowers_to_sigmoid_and_mul():
    _, plan = _compile(_case(_A5, layers=4, quant="bf16"))
    gate = [kernel.abi_binding.device_kernel_expansion for kernel in plan.kernels_by_rank[0][1]
            if ".output_gate" in kernel.occurrence_key[-1]]
    assert gate == [("Sigmoid",), ("Mul",)]


@pytest.mark.parametrize(("shared_gate", "fused_level"), [(False, 3), (True, 2)])
def test_a5_megamoe_mxfp4_conserves_pack_quantize_precision(shared_gate, fused_level):
    model = load_model("qwen3.5-122b-a10b")
    model = replace(model, layer_plans=LayerSequence.from_layers(
        replace(layer, shared_expert_gate=shared_gate) for layer in model.layer_plans
    ))
    case = _case(_A5, model=model, layers=1, dp=2, ep=2, concurrency=2,
                 quant="w4a4_mxfp4", enable_fused_mc2=3, installed_providers=["cann_ops_transformer"])
    case = replace(case, runtime=replace(case.runtime, stack_version=StackReleasePin.ASCEND_NIGHTLY))
    _, plan = _compile(case)
    for _, kernels in plan.kernels_by_rank:
        (fused,) = [kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MegaMoe]
        assert fused.spec.kind == "moe_dispatch"
        assert fused.spec.fused_mc2_mode == fused_level
        assert fused.spec.dispatch_dtype in {"fp4_e2m1", "mxfp4"}
        assert any(source.endswith(".pack.quantize") for source in fused.source_logical_ids)


@pytest.mark.live_npu
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_gdn_verify_writes_replay_without_mutating_checkpoint(state_dtype):
    torch, _ = require_live_npu()
    from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

    device = torch.device("npu", torch.npu.current_device())
    steps, width = 2, 128
    qkv = torch.ones((1, steps, 1, width), device=device, dtype=torch.bfloat16)
    gates = torch.zeros((steps, 1), device=device, dtype=torch.bfloat16)
    parameters = torch.zeros((1,), device=device, dtype=torch.float32)
    state = torch.zeros((2, 1, width, width), device=device,
                        dtype=torch.float32 if state_dtype == "float32" else torch.bfloat16)
    replay = torch.zeros((2, 1, steps, 2 * width + 1), device=device, dtype=torch.float32)
    out = gdn_recoverssm_verify(
        parameters, gates, gates, parameters, qkv, qkv, qkv, checkpoint_state=state, replay_cache=replay,
        query_start_loc=torch.tensor([0, steps], device=device, dtype=torch.int32),
        state_indices=torch.tensor([1], device=device, dtype=torch.int32), spec_query_len=steps,
    )
    assert torch.isfinite(out).all().item() and out.abs().sum().item() > 0
    assert replay[1].abs().sum().item() > 0
    assert state.count_nonzero().item() == replay[0].count_nonzero().item() == 0


def test_gdn_int8_projection_preserves_w8a8_dynamic_runtime_weight_scale():
    case = _case(_A5, layers=1, quant="w8a8_dynamic")
    invocation = CanonicalOriginSpine(case).resolve_invocation(StepRequest(
        "decode", 1, 256, 1, scope="model", admission_mode=_PROBE,
    ))
    model = bind_gdn_projection_quant(case.model, invocation.base.runtime_quant_plan.value)
    quant = projection_quant(model.quant.value, model.layer_plans[0]).for_category("gdn.out_proj")
    assert quant.weight_format == "int8"
    assert quant.runtime_weight_scale_format == "bf16"
    assert quant.runtime_weight_scale_bytes == 2


@pytest.mark.parametrize("model", ["qwen3.5-35b-a3b", _Q36, "qwen3.8-flash-next"])
def test_ngram_gdn_recover_ssm_evaluates_the_physical_commit(model):
    case = _case(_A5, model, layers=1, quant="bf16", spec_method="ngram",
                 mtp_proposal_tokens=2, recover_ssm=True)
    view = RequestView("req", 3, 256, True, "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=2, draft_advanced_tokens=2)
    _, plan = _compile(case, requests=(view,))
    receipt = CanonicalOriginSpine(case).evaluate(plan)
    commit, = (kernel for kernel in receipt.kernels if kernel.occurrence_key[-1] == "s0.recover_ssm_commit")
    assert commit.duration_us > 0


def test_replayssm_opt_in_is_disabled_without_proposals():
    case = _case(_A5, layers=1, quant="bf16", recover_ssm=True)
    policy = resolve_recover_ssm_policy(
        case.model, track="shipping", parallel=case.runtime.parallel,
        spec_method="none", proposal_count=0, opt_in_replayssm=True,
    )
    assert not policy.enabled
    assert policy.batched_kernel_launches == 0


@pytest.mark.parametrize(("changes", "reason"), [
    ({"pp": 2}, "requires_pp1_dcp1_pcp1"),
    ({"pcp": 2, "cp_plan": "pcp"}, "requires_pp1_dcp1_pcp1"),
    ({"cp": Slot.of(2), "tp": 2, "cp_plan": "dcp"}, "requires_pp1_dcp1_pcp1"),
    ({}, "incompatible_with_stochastic_rounding"),
])
def test_replayssm_opt_in_with_proposals_rejects_invalid_configuration(changes, reason):
    case = _case(_A5, layers=1, quant="bf16")
    with pytest.raises(ModelingError, match=reason):
        resolve_recover_ssm_policy(
            case.model, track="shipping", parallel=replace(case.runtime.parallel, **changes),
            spec_method="ngram", proposal_count=2, opt_in_replayssm=True, stochastic_rounding=not changes,
        )


def test_a3_and_a5_dflash_gdn_decode_fuse_gating_and_l2norm_with_native_output_norm():
    a3_case = _case(_A3, _Q36, layers=1, quant="bf16")
    a3_inv, a3_plan = _compile(a3_case)
    a3_kernels = a3_plan.kernels_by_rank[0][1]
    a3_syms = {sym for kernel in a3_kernels for sym in kernel.abi_binding.device_kernel_expansion}
    assert "RecurrentGatedDeltaRule" in a3_syms
    assert "l2norm_fwd_kernel2" not in a3_syms
    assert "fused_gdn_gating_kernel" not in a3_syms
    a3_scan, = (kernel for kernel in a3_kernels if kernel.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert a3_scan.spec.fused_qk_l2norm_ops > 0
    assert a3_scan.spec.fused_gdn_gate_ops > 0
    norm_op = next(
        op for op in a3_inv.logical_graphs[0] if op.op_id.endswith(".linear_output_norm_gate")
    )
    assert tuple(kind.value for kind in norm_op.execution.lowering.native_kinds) == (
        "_layer_norm_fwd_1pass_kernel_npu", "FusedRMSNormGated",
    )

    dflash_case = _case(_A5, _Q36, layers=1, quant="w4a8_mxfp", recover_ssm=False,
                        spec_method="dflash", mtp_proposal_tokens=15)
    dflash_view = RequestView("req", 16, 256, True, "decode", state_slot=Slot.of(1),
                              draft_proposal_tokens=15, draft_advanced_tokens=15)
    _, dflash_plan = _compile(dflash_case, requests=(dflash_view,))
    dflash_syms = {
        sym for kernel in dflash_plan.kernels_by_rank[0][1]
        for sym in kernel.abi_binding.device_kernel_expansion
    }
    assert "RecurrentGatedDeltaRule" in dflash_syms
    assert "l2norm_fwd_kernel2" not in dflash_syms
    assert "fused_gdn_gating_kernel" not in dflash_syms


def test_stock_gdn_router_fp32_and_mxfp8_gdn_quant_preserve_qwen4_isolation():
    stock = load_model(_Q36)
    qwen4 = load_model("qwen4-35b-a3b")
    assert stock.layer_plans[0].norm_unit_offset is True
    assert stock.layer_plans[0].router_output_dtype == "fp32"
    assert stock.layer_plans[3].router_output_dtype == "fp32"
    assert qwen4.layer_plans[0].norm_unit_offset is False
    assert qwen4.layer_plans[0].router_output_dtype == "fp32"

    mxfp8_dense = _case(_A5, "qwen3.8-27b", layers=1, quant="w8a8_mxfp8")
    _, mxfp8_plan = _compile(mxfp8_dense)
    gdn_gemms = [
        kernel.abi_binding.device_kernel_expansion
        for kernel in mxfp8_plan.kernels_by_rank[0][1]
        if kernel.occurrence_key[-1] in {"s0.l0.linear_qkvz", "s0.l0.linear_beta_alpha", "s0.l0.linear_output"}
    ]
    assert gdn_gemms == [("QuantBatchMatmulV3",)] * 3

    q4_mxfp8 = projection_quant(mxfp8_dense.model.quant.value, qwen4.layer_plans[0]).for_category("gdn.qkvz")
    assert q4_mxfp8.weight_format == "bf16"
