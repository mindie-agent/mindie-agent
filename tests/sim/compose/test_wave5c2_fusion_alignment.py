# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fusion ABI admission and the resulting executable kernel boundaries."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_BF16_KERNEL,
)
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose.runtime import rebind_sequence_parallel
from mindie_agent.sim.compose.structure_subgraphs import subgraph_contract
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MoeDispatchKernelSpec
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_preprocess_policy import resolve_mla_preprocess_mode
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize("ep", [4, 8])
def test_flashcomm1_tp1_preserves_raw_flag(ep):
    case = compose_case("qwen3-30b-a3b", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 1, "dp": ep, "tp": 1, "ep": ep,
        "num_devices": ep, "quant": "bf16", "enable_flashcomm1": True,
    })
    assert case.runtime.execution_overrides.execution_policy.present
    policy = case.runtime.execution_overrides.execution_policy.value
    assert policy.enable_flashcomm1 == Slot.of(True)
    assert policy.sp == Slot.of(False)
    assert "sequence_parallel" not in rebind_sequence_parallel(case, case.runtime.parallel).runtime.kernels


def test_a3_bf16_mla_prolog_v3_joint_signature():
    assert resolve_mla_preprocess_mode(
        arch="A3", phase="decode", num_tokens=8, input_size=7168, q_lora_rank=1536,
        kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, num_q_heads=128,
        is_strided_kv_cache=True, registry=resolve_abi_registry(),
    ) == "prolog_v3"


@pytest.mark.parametrize(("arch", "dtype", "weight", "scale", "group", "kind"), [
    ("A5", "e4m3fn", "mxfp8", "fp8_e8m0", 32, "GroupedMatmulSwigluQuantV2"),
    ("A5", "fp8", "fp8", "fp8_e8m0", 32, "GroupedMatmulSwigluQuantV2"),
    ("A5", "int8", "int8", "fp32", 0, "GroupedMatmulSwigluQuantV2"),
    ("A5", "int8", "int4", "fp32", 0, None),
    ("A5", "fp8", "fp8", "fp32", 128, None),
    ("A5", "fp8", "fp8", "fp8_e8m0", 64, None),
    ("A3", "int8", "int8", "fp32", 0, "GroupedMatmulSwigluQuant"),
    ("A3", "int8", "int4", "fp32", 0, "GroupedMatmulSwigluQuantV2"),
])
def test_grouped_subgraph_active_precision(arch, dtype, weight, scale, group, kind):
    contract = subgraph_contract({
        "role": "grouped_gate_up_activation_quant",
        "arch_family": arch,
        "tensor_view": {
            "input_dtype": dtype, "weight_dtype": weight, "output_dtype": dtype,
            "input_scale_dtype": scale, "output_scale_dtype": scale,
            "input_scale_group_size": group, "weight_scale_group_size": group,
            "input_width": 512, "intermediate_width": 256, "local_experts": 8,
            "input_layout": "ND", "weight_layout": "FRACTAL_NZ",
        },
    })
    if kind is None:
        assert contract is None
    else:
        assert contract is not None
        assert contract[:3] == ("grouped_mlp_parameters_active", kind, (8, 512, 256))


@pytest.mark.parametrize(("model", "sku", "tp", "dp", "layer", "quant", "scale", "symbol", "device_kernel"), [
    ("deepseek-v3.2", "Ascend950DT_9582", 1, 4, 3, "mxfp8", "fp8_e8m0",
     symbols.GroupedMatmulSwigluQuantWeightNzV2, "GroupedMatmulSwigluQuantV2"),
    ("deepseek-v3.2", "Ascend950DT_9582", 1, 4, 3, "w8a8", "fp32",
     symbols.GroupedMatmulSwigluQuantWeightNzV2, "GroupedMatmulSwigluQuantV2"),
    ("deepseek-v3.2", "Ascend950DT_9582", 1, 4, 3, "fp8", None, None, None),
    ("glm-5.3-flash", "Ascend950DT_9582", 1, 4, 3, "mxfp8", "fp8_e8m0",
     symbols.GroupedMatmulSwigluQuantWeightNzV2, "GroupedMatmulSwigluQuantV2"),
    ("qwen3-30b-a3b", "Ascend910_9382", 2, 1, 0, "w8a8", "fp32",
     symbols.GroupedMatmulSwigluQuant, "GroupedMatmulSwigluQuant"),
])
def test_grouped_swiglu_binds_only_sealed_tuples(model, sku, tp, dp, layer, quant, scale, symbol, device_kernel):
    case = compose_case(model, sku, options={
        "admission_mode": _PROBE,
        "layers": layer + 1, "tp": tp, "dp": dp, "ep": tp * dp, "num_devices": tp * dp,
        "quant": quant, "moe_comm_mode": "mc2",
    })
    result = evaluate_step(case, StepRequest("decode", 1, 256, (4,) * dp, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    assert result.evaluated_origin.summary.step_conservation_err_ns == 0
    plan = result.physical_plan
    plan.validate_executable_abis()
    prefix = f"s0.l{layer}"
    for _, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        gate, activation, quantizer = (f"{prefix}.{suffix}" for suffix in (
            "expert_up", "expert_act", "expert_down.quantize",
        ))
        tail = by_id[quantizer]
        if symbol is None:
            assert by_id[gate].abi_binding.aclnn_symbol == symbols.GroupedMatmulV4
            assert tail.abi_binding.aclnn_symbol != symbols.GroupedMatmulSwigluQuantWeightNzV2
            continue
        assert not {gate, activation} & by_id.keys()
        assert {gate, activation, quantizer} == set(tail.source_logical_ids)
        assert tail.abi_binding.aclnn_symbol == symbol
        assert tail.abi_binding.abi_verification_basis == "verified_shipping"
        assert tail.abi_binding.device_kernel_expansion == (device_kernel,)
        assert isinstance(tail.spec, MatrixKernelSpec) and tail.spec.variant == "grouped_swiglu_quant"
        assert tail.spec.layout_b == "NZ"
        assert {port.port_name: port.dtype for port in tail.output_ports}["activation_scales"] == scale
        down = by_id[f"{prefix}.expert_down"]
        assert down.abi_binding.aclnn_symbol == symbols.GroupedMatmulV4
        assert {port.producer_port_name for port in down.input_ports if port.producer_op_id == quantizer} == {
            "payload", "activation_scales",
        }
        if model == "glm-5.3-flash":
            semantics = tail.semantics.value
            assert isinstance(semantics, NormPointwiseSemantics)
            assert semantics.activation.kind == "clipped_swiglu"
            assert semantics.activation.clamp_limit.value == 10.0


@pytest.mark.parametrize(("sku", "tp", "dp", "enabled"), [
    ("Ascend910_9382", 2, 1, 1),
    ("Ascend910_9362", 1, 2, 1),
    ("Ascend910_9382", 2, 1, 0),
])
def test_a3_bf16_dispatch_ffn_combine(sku, tp, dp, enabled):
    case = compose_case("qwen3-30b-a3b", sku, options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": tp, "dp": dp, "ep": 2, "quant": "bf16", "enable_fused_mc2": enabled,
        "graph_capture_mode": "decode_only_graph_capture", "concurrency": 8,
        "prompt_tokens": 256, "output_tokens": 32,
    })
    result = evaluate_step(case, StepRequest("decode", 1, 256, 8, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    assert result.evaluated_origin.summary.step_conservation_err_ns == 0
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        fused = by_id["s0.l0.unpack"]
        if enabled:
            assert not {"s0.l0." + suffix for suffix in (
                "dispatch", "expert_up", "expert_act", "expert_down", "combine",
            )} & by_id.keys()
            assert fused.abi_binding.aclnn_symbol == DISPATCH_FFN_COMBINE_BF16
            assert fused.abi_binding.device_kernel_expansion == (DISPATCH_FFN_COMBINE_BF16_KERNEL,)
            assert fused.capture_mode == "aclgraph_full"
            assert isinstance(fused.spec, MoeDispatchKernelSpec)
            assert fused.spec.stage == "fused_dispatch_ffn_combine"
            assert fused.spec.dispatch_dtype == fused.spec.combine_dtype == "bf16"
            assert fused.spec.routing.present
        else:
            assert by_id["s0.l0.dispatch"].abi_binding.aclnn_symbol == symbols.MoeDistributeDispatchV2
            assert by_id["s0.l0.expert_up"].abi_binding.aclnn_symbol == symbols.GroupedMatmulV4
            assert fused.abi_binding.aclnn_symbol == symbols.MoeDistributeCombineV2


@pytest.mark.parametrize(("arch", "quant"), [("A3", "bf16"), ("A5", "fp8")])
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_glm_flash_hc_pre_and_post_have_closed_coefficient_ports(arch, quant, phase):
    spine = CanonicalOriginSpine(compose_case("glm-5.3-flash", arch, options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 1, "quant": quant,
    }))
    step = StepRequest(phase, tokens=1 if phase == "decode" else 16,
                       context=128 if phase == "decode" else 0, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    for _, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        for block in ("attention", "ffn"):
            prefix = f"s0.l0.{block}"
            pre, post = by_id[prefix + ".hc_mix"], by_id[prefix + ".hc_post"]
            assert pre.abi_binding.device_kernel_expansion == ("HcPre",)
            assert post.abi_binding.device_kernel_expansion == ("HcPost",)
            assert pre.abi_binding.abi_verification_basis == post.abi_binding.abi_verification_basis == "verified_shipping"
            for suffix in ("hc_values_fp32", "hc_project", "hc_inv_rms", "hc_affine", "hc_sinkhorn"):
                assert prefix + "." + suffix in pre.source_logical_ids
                assert prefix + "." + suffix not in by_id
            assert {(port.port_name, port.producer_port_name) for port in post.input_ports
                    if port.producer_op_id == pre.occurrence_key[-1]} == {("post", "post"), ("comb", "comb")}
    assert spine.evaluate(plan).summary.step_span_ns > 0


@pytest.mark.parametrize(("arch", "resource_fusion"), [("A3", False), ("A5", False)])
def test_glm_flash_keeps_decomposed_hc_when_fusion_is_unselected(arch, resource_fusion):
    spine = CanonicalOriginSpine(compose_case("glm-5.3-flash", arch, options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 1, "quant": "bf16",
    }), resource_fusion=resource_fusion)
    invocation = spine.resolve_invocation(StepRequest("decode", tokens=1, context=128, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    symbols_used = {op.abi_binding.aclnn_symbol for _, kernels in plan.kernels_by_rank for op in kernels}
    assert {"hc_sinkhorn", "_C_ascend.npu_hc_post"} <= symbols_used


@pytest.mark.parametrize("model", ("qwen3-32b", "qwen3-30b-a3b"))
def test_text_rope_retains_verified_abi_while_plain_symbol_is_unprobed(model):
    registry = resolve_abi_registry()
    assert registry.lookup("split_qkv_rmsnorm_rope_kernel", "A5", available_only=True)
    spine = CanonicalOriginSpine(compose_case(model, "Ascend950DT_9582", options={"admission_mode": _PROBE, "layers": 1, "tp": 1}))
    invocation = spine.resolve_invocation(StepRequest("decode", tokens=1, context=128, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    fused = [op for _, kernels in plan.kernels_by_rank for op in kernels
             if op.abi_binding.aclnn_symbol == "split_qkv_rmsnorm_rope_simt_kernel"]
    assert fused
    assert all(op.abi_binding.abi_verification_basis == "verified_shipping" for op in fused)


def test_structure_subgraphs_consumes_logical_op_node_and_preserves_l2_purity() -> None:
    """Lock pure ``LogicalOpNode`` consumption, exact draft scope, and L2 import purity."""
    import ast
    from dataclasses import replace
    from pathlib import Path

    from mindie_agent.sim.compose import structure_subgraphs as ss
    from mindie_agent.sim.ir.op_extended_contracts import RewriteExecutionDeclaration
    from mindie_agent.sim.ir.total_values import Slot

    case = compose_case("deepseek-v3.2", "A5", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "quant": "bf16",
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", tokens=1, context=64, scope="model", admission_mode=_PROBE))
    base_node = invocation.logical_graph.nodes_by_rank[0][1][0]

    model_doc: dict[str, ss._Wire] = {
        "layer_plans": [{"attention": "mla", "ffn": "moe"}],
        "auxiliary": {"mtp": {"layer_plans": [{"attention": "gqa", "ffn": "dense"}]}},
    }
    assert ss.layer_structure(model_doc, 0, op=replace(base_node, role="decode"))["attention_kind"] == "mla"
    assert ss.layer_structure(model_doc, 0, op=replace(base_node, role="draft"))["attention_kind"] == "gqa"
    assert ss.layer_structure(
        model_doc, 0, op=replace(base_node, role="decode", speculative_role=Slot.of("draft_step")),
    )["attention_kind"] == "gqa"
    assert ss.layer_structure(
        model_doc, 0, op=replace(base_node, role="decode", speculative_role=Slot.of("target_verify")),
    )["attention_kind"] == "mla"
    draft_exec = replace(base_node.execution, rewrite=Slot.of(RewriteExecutionDeclaration(model_scope=Slot.of("draft"))))
    assert ss.layer_structure(
        model_doc, 0, op=replace(base_node, role="decode", execution=draft_exec),
    )["attention_kind"] == "gqa"
    assert ss.layer_structure(
        model_doc, 0, op=replace(base_node, role="decode", op_id="draft0.attn"),
    )["attention_kind"] == "gqa"

    assert ss._wire_node_shape({"shape": (8, 512), "local_shape": (1, 1)}) == (8, 512)
    assert ss._wire_node_shape({"logical_outputs": [{"shape": (4, 256)}]}) == (4, 256)
    partial_member: dict[str, ss._Wire] = {
        "contract_scope": {
            "prediction_coverage": {
                "kind": "partial_program",
                "reason": "quantized_epilogue_unmodeled",
                "missing_work": ("packed_int4_output_rescale", "quantization_offset_correction"),
            },
        },
    }
    msd_scope = ss.subgraph_comparison_scope(
        "grouped_gate_up_activation_quant", [partial_member],
        resource={"operator": {"metadata": {"fusion_program_profile": "ascend_w4a8_msd"}}},
    )
    assert isinstance(msd_scope, str)
    legacy_recipe_only = ss.subgraph_comparison_scope(
        "grouped_gate_up_activation_quant", [partial_member],
        resource={"recipe": "ascend_w4a8_msd", "operator": {"metadata": {}}},
    )
    assert isinstance(legacy_recipe_only, dict) and "prediction_coverage" in legacy_recipe_only

    assert ss.__file__ is not None
    src_path = Path(ss.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_prefixes = (
        "mindie_agent.sim.prediction",
        "mindie_agent.sim.hub.spine",
        "mindie_agent.sim.hub.evaluator",
        "mindie_agent.sim.hub.lowering",
        "mindie_agent.sim.export",
        "mindie_agent.sim.observations",
        "mindie_agent.sim.onboarding",
    )
    bad_imports = [
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(forbidden_prefixes)
    ] + [
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names if alias.name.startswith(forbidden_prefixes)
    ]
    bad_recipes = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "recipe"
    ]
    assert bad_imports == []
    assert bad_recipes == []
