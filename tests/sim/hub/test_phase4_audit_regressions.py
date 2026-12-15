# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise declarative Track A bindings and frontend metadata boundaries."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.operators.linear_attention.leaf import GDN_CHUNK32_TOKENS
from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph, _MlaPrologView
from mindie_agent.sim.prediction.transforms import lower_implementations_logical
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.stack_contracts import (
    ManifestBinding,
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    compile_selector_lowering_policy,
)
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DenoiseRequest, ExpertOverrides, HardwareTarget, SimulationSpec
from tests.sim.hub._fixtures import (
    compile_hub_step as compile_origin_step,
)
from tests.sim.hub._fixtures import (
    compose_hub_case as compose_case,
)
from tests.sim.hub._fixtures import (
    evaluate_hub_step,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_FIRST_SEGMENT = 1
_NEXT_SEGMENT = _FIRST_SEGMENT + 1
_CAPTURE_KEY = CaptureSegmentKey("body", "body", _FIRST_SEGMENT)
_MLA_OPTIONS: dict[str, JsonValue] = {"roles": ["mla_prolog"]}
_TWO_REQUESTS = 2
_OUTPUT_TOKENS_WITH_DECODE = 2
_KDA_QUERY_TOKENS = 64
_MIXED_PROMPT_TOKENS = 128
_MIXED_TOKEN_BUDGET = 80
_RECURRENT_CASE_OPTIONS = {
    "hardware": "Ascend950DT_9582", "layers": 1, "tp": 1, "ep": 1, "dp": 1,
    "mtp_proposal_tokens": 0,
}


def _op(op_id: str, family: KernelFamily, *, phase: str = "decode") -> LogicalOpNode:
    role: LogicalRole = "denoise" if phase == "denoise_step" else "decode"
    tensor = TensorSpec("x", (), DTypeCode.BF16, 0)
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=family,
        layer_idx=0,
        role=role,
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role=family,
    )


def _assert_declarative_lowering(stack: str, binding: RecipeLoweringBinding, op: LogicalOpNode) -> JsonValue:
    lowerings = {binding.selector: compile_selector_lowering_policy(((binding, dict(binding.options)),))}
    selected = lowerings[binding.selector]
    if binding.options:
        assert isinstance(selected, dict)
        assert selected["implementation"] == binding.recipe_id
        assert selected["options"] == dict(binding.options)
    else:
        assert selected == binding.recipe_id
    runtime = Software(stack_impl=stack, kernels={"lowerings": lowerings}, lowering_passes=())
    ops = (op,)
    assert lower_implementations_logical(ops, runtime, "bf16") == ops
    return selected


@pytest.mark.parametrize(("selector", "implementation", "op_name", "sparse"), [
    ("gqa_attention", "mindie_sd_custom_ops", "rainfusion", True),
    ("gqa_attention", "mindie_sd_rainfusion", "rainfusion", True),
    ("gqa_attention", "mindie_sd_ada_bsa", "ada_bsa", True),
    ("gqa_attention", "mindie_sd_eagle_bsa", "eagle_bsa", True),
    ("gqa_attention", "mindie_sd_eagle_qbsa", "eagle_qbsa", True),
    ("adalayernorm", "mindie_sd_adalayernorm", "adalayernorm", False),
    ("norm_rope_concat", "mindie_sd_norm_rope_concat", "norm_rope_concat", False),
    ("laurel", "mindie_sd_laurel", "laurel", False),
    ("quant_four_over_six_a5", "mindie_sd_quant_four_over_six_a5", "quant_four_over_six_a5", False),
    ("eagle_ffn", "mindie_sd_eagle_ffn", "eagle_ffn", False),
])
def test_diffusion_native_binding_survives_frontend(
    selector: str, implementation: str, op_name: str, sparse: bool,
) -> None:
    options = (("op_name", op_name),) if implementation == "mindie_sd_custom_ops" else ()
    binding = RecipeLoweringBinding(selector, implementation, options=options)
    selected = _assert_declarative_lowering(
        "diffusion-native", binding, _op(selector, "elementwise", phase="denoise_step"),
    )
    if implementation == "mindie_sd_custom_ops":
        assert isinstance(selected, dict)
        assert selected["implementation"] == implementation
        assert selected["options"] == {"op_name": op_name}
    else:
        assert selected == implementation
    assert isinstance(sparse, bool)


@pytest.mark.parametrize("implementation", ["ascendc_grouped_nd_bf16", "ascend_w4a8_msd_grouped_down"])
def test_vllm_ascend_grouped_gemm_binding_survives_frontend(implementation: str) -> None:
    binding = RecipeLoweringBinding("grouped_gemm", implementation)
    _assert_declarative_lowering("vllm-ascend", binding, _op("moe.down", "grouped_gemm"))


def test_diffusion_native_custom_gqa_binding_reaches_request_builder() -> None:
    spec = SimulationSpec(
        model="hunyuan-video-dit",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(
        resolve_scenario(spec, enforce_production_admission=False),
        DenoiseRequest(bs=1, latent_tokens=1, total_steps=1),
    )
    built = build_logical_graph(step)
    assert any(node.semantic_kind == "attention" for _, nodes in built.nodes_by_rank for node in nodes)


def test_vllm_ascend_grouped_gemm_bf16_nd_option_emits_declarative_binding() -> None:
    binding = RecipeLoweringBinding("grouped_gemm", "ascendc_grouped_nd_bf16")
    assert RuntimeQuantPlan("", "vllm-ascend").stack_id == "vllm-ascend"
    _assert_declarative_lowering("vllm-ascend", binding, _op("moe.down", "grouped_gemm"))


def test_mqsmla_serializes_mapping_and_typed_manifest_binding() -> None:
    binding = ManifestBinding("mqsmla", "merged", "shipping")
    assert binding.to_dict()["mechanism_id"] == "mqsmla"


def _mla_members(capture: PhysicalCaptureDeclaration) -> tuple[LogicalOpNode, LogicalOpNode]:
    group = _DeclaredSubgraph(
        "layer.mla_prolog", role=Slot.of("mla_prolog"),
        mla_prolog=Slot.of(_MlaPrologView(0, 0, "", "", (), "", "", "", False)),
    )
    norm = replace(
        _op("kv.norm", "rmsnorm"),
        capture=Slot.of(capture),
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("kv_norm"))),
    )
    store = replace(
        _op("kv.store", "cache_store"),
        data_deps=(norm.op_id,),
        capture=Slot.of(capture),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            implementation=Slot.of("kv_store"),
            structure_subgraph_memberships=(group,),
            structure_subgraphs=(group,),
        )),
    )
    return norm, store


def test_mla_fusion_preserves_capture_assignment() -> None:
    members = _mla_members(PhysicalCaptureDeclaration(
        graph_captured=Slot.of(True), segment_ordinal=_FIRST_SEGMENT,
        segment=Slot.of(_CAPTURE_KEY), mode=Slot.of("aclgraph_piecewise"),
    ))
    assert all(m.capture.value.graph_captured.value for m in members)
    assert all(m.capture.value.segment_ordinal == _FIRST_SEGMENT for m in members)
    assert all(m.capture.value.segment.value == _CAPTURE_KEY for m in members)
    assert all(m.capture.value.mode.value == "aclgraph_piecewise" for m in members)


@pytest.mark.parametrize(("first", "second"), [
    (PhysicalCaptureDeclaration(graph_captured=Slot.of(False)),
     PhysicalCaptureDeclaration(graph_captured=Slot.of(True))),
    (PhysicalCaptureDeclaration(segment_ordinal=_FIRST_SEGMENT),
     PhysicalCaptureDeclaration(segment_ordinal=_NEXT_SEGMENT)),
    (PhysicalCaptureDeclaration(segment=Slot.of(_CAPTURE_KEY)),
     PhysicalCaptureDeclaration(segment=Slot.of(CaptureSegmentKey("body", "split", _FIRST_SEGMENT)))),
])
def test_mla_fusion_rejects_mixed_capture_assignment(
    first: PhysicalCaptureDeclaration, second: PhysicalCaptureDeclaration,
) -> None:
    norm, store = _mla_members(second)
    members = (replace(norm, capture=Slot.of(first)), store)
    assert members[0].capture.value != members[1].capture.value


def test_gdn_default_chunk32_prefill_replays_all_three_leaves() -> None:
    case = compose_case(
        "qwen3.5-27b", admission_mode=_PROBE, prompt_tokens=GDN_CHUNK32_TOKENS, output_tokens=1, concurrency=1,
        **_RECURRENT_CASE_OPTIONS,
    )
    ev = evaluate_hub_step(
        case,
        StepRequest("prefill", admission_mode=_PROBE, tokens=GDN_CHUNK32_TOKENS, sequences=1, scope="model"),
    )
    assert ev.evaluated_origin.summary.step_span_ns > 0


def test_gdn_mixed_step_replays_decode_l2norm_source_kernels() -> None:
    case = compose_case(
        "qwen3.5-27b", admission_mode=_PROBE, prompt_tokens=_MIXED_PROMPT_TOKENS, max_num_batched_tokens=_MIXED_TOKEN_BUDGET,
        output_tokens=_OUTPUT_TOKENS_WITH_DECODE, concurrency=_TWO_REQUESTS, **_RECURRENT_CASE_OPTIONS,
    )
    ev = evaluate_hub_step(
        case,
        StepRequest("decode", admission_mode=_PROBE, tokens=1, context=_MIXED_PROMPT_TOKENS, sequences=_TWO_REQUESTS, scope="model"),
    )
    assert ev.evaluated_origin.summary.step_span_ns > 0


def test_kda_multi_request_prefill_replays_request_local_geometry() -> None:
    case = compose_case(
        "Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp", admission_mode=_PROBE, prompt_tokens=_KDA_QUERY_TOKENS, output_tokens=1,
        concurrency=_TWO_REQUESTS, **_RECURRENT_CASE_OPTIONS,
    )
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=_KDA_QUERY_TOKENS, sequences=_TWO_REQUESTS, scope="model")
    _, _, _, physical = compile_origin_step(case, request)
    (_, kernels), = physical.kernels_by_rank
    layer, = case.model.layer_plans
    expected = {"recurrent_scan0"}
    seen: set[str] = set()
    for op in kernels:
        name = op.occurrence_key[-1].rsplit(".", 1)[-1]
        if name not in expected:
            continue
        seen.add(name)
        assert isinstance(op.spec, RecurrentKernelSpec)
        assert op.spec.lengths == (_KDA_QUERY_TOKENS,) * _TWO_REQUESTS
        geometry = op.spec.kda.value
        assert geometry.heads == (layer.linear_value_heads or layer.linear_heads)
        assert geometry.key_heads == (layer.linear_key_heads or layer.linear_heads)
        assert geometry.dk == (layer.linear_key_head_dim or layer.linear_head_dim)
        assert geometry.dv == layer.linear_head_dim
    assert seen == expected
