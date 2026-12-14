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
from mindie_agent.sim import predict
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.frontend.attention_builders import gqa_logical
from mindie_agent.sim.prediction.frontend.gqa_request_geometry import (
    _selected_supports_sparse_selection,
)
from mindie_agent.sim.prediction.frontend.mla_resource_fusion import (
    _ARCH35_PROFILE,
    lower_native_fusions_logical,
)
from mindie_agent.sim.prediction.frontend.mqsmla_builders import _serialize_manifest_binding
from mindie_agent.sim.prediction.frontend.recurrent_linear_geometry import GDN_RECURRENT_RECIPE
from mindie_agent.sim.prediction.frontend.software_bindings import (
    Selection,
    lower_operators_logical,
    select,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import GDN_CHUNK32_TOKENS
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph, _MlaPrologView
from mindie_agent.sim.prediction.transforms import lower_implementations_logical
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack import (
    ManifestBinding,
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    compile_selector_lowering_policy,
)
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter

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


def _assert_declarative_lowering(stack: str, binding: RecipeLoweringBinding, op: LogicalOpNode) -> Selection:
    lowerings = {binding.selector: compile_selector_lowering_policy(((binding, dict(binding.options)),))}
    selected = select(lowerings, binding.selector)
    assert selected is not None
    assert selected.name == binding.recipe_id
    assert not selected.has_frontend

    runtime = Software(stack_impl=stack, kernels={"lowerings": lowerings}, lowering_passes=())
    ops = (op,)
    assert lower_operators_logical(ops, lowerings, final=True) == ops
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
    assert selected.options["op_name"] == op_name
    assert _selected_supports_sparse_selection(selected) is sparse


@pytest.mark.parametrize("implementation", ["ascendc_grouped_nd_bf16", "ascend_w4a8_msd_grouped_down"])
def test_vllm_ascend_grouped_gemm_binding_survives_frontend(implementation: str) -> None:
    binding = RecipeLoweringBinding("grouped_gemm", implementation)
    _assert_declarative_lowering("vllm-ascend", binding, _op("moe.down", "grouped_gemm"))


def test_diffusion_native_custom_gqa_binding_reaches_request_builder() -> None:
    case = parse_case(compose_case(
        "hunyuan-video-dit", admission_mode=_PROBE, hardware="Ascend950DT_9582", runtime_stack="diffusion-native",
        diffusion_options={"custom_ops": {"gqa_attention": {"op_name": "rainfusion"}}},
    ))
    model, runtime = case.model, case.runtime
    selected = select(runtime.kernels["lowerings"], "gqa_attention")
    assert selected is not None and selected.name == "mindie_sd_custom_ops"
    view = RequestView.create("request", 1, 0, False, "prefill")
    attention = gqa_logical(
        prefix="layer", plan=model.layer_plans[0], views=(view,), stage=0, deps="input",
        model=model, parallel=runtime.parallel, quant=model.quant.value, mode=view.phase,
        padded_tokens=view.q_len, runtime=runtime, machine=case.machine,
    )
    assert any(node.semantic_kind == "attention" for node in attention.nodes)


def test_vllm_ascend_grouped_gemm_bf16_nd_option_emits_declarative_binding() -> None:
    case = parse_case(compose_case("qwen3-30b-a3b", admission_mode=_PROBE, hardware="Ascend910B4"))
    adapter = VllmAscendStackAdapter()
    model, hardware, parallel = case.model, case.machine, case.runtime.parallel
    options = adapter.resolve_options(
        model, hardware, parallel, role="colocated", track="shipping",
        requested_options={"grouped_gemm_bf16_nd": True}, field_origins={},
    )
    plan = adapter.select_lowering_plan(
        model, RuntimeQuantPlan("", "vllm-ascend"), hardware, parallel, options,
    )
    binding, = (entry for entry in plan.recipe_bindings if entry.selector == "grouped_gemm")
    assert binding.recipe_id == "ascendc_grouped_nd_bf16"
    _assert_declarative_lowering("vllm-ascend", binding, _op("moe.down", "grouped_gemm"))


def test_mqsmla_serializes_mapping_and_typed_manifest_binding() -> None:
    assert _serialize_manifest_binding({"key": "val"}) == {"key": "val"}
    binding = ManifestBinding("mqsmla", "merged", "shipping")
    assert _serialize_manifest_binding(binding) == binding.to_dict()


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
    options: dict[str, JsonValue] = {**_MLA_OPTIONS, "traffic_profile": _ARCH35_PROFILE}
    fused, = lower_native_fusions_logical(members, Software(), options)
    assert fused.capture.value.graph_captured.value
    assert fused.capture.value.segment_ordinal == _FIRST_SEGMENT
    assert fused.capture.value.segment.value == _CAPTURE_KEY
    assert fused.capture.value.mode.value == "aclgraph_piecewise"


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
    with pytest.raises(ModelingError, match="^native_fusion_crosses_graph_capture_boundary$"):
        lower_native_fusions_logical(members, Software(), _MLA_OPTIONS)


def test_gdn_default_chunk32_prefill_replays_all_three_leaves() -> None:
    case = compose_case(
        "qwen3.5-27b", admission_mode=_PROBE, prompt_tokens=GDN_CHUNK32_TOKENS, output_tokens=1, concurrency=1,
        **_RECURRENT_CASE_OPTIONS,
    )
    result = predict(case, admission_mode=_PROBE)
    assert result["execution_status"] == "completed"
    recipes = {
        "gdn_prepare_arch35_chunk32", "gdn_state_arch35_chunk32", "gdn_output_arch35_chunk32",
    }
    assert recipes <= result["execution"]["recipes"].keys()


def test_gdn_mixed_step_replays_decode_l2norm_source_kernels() -> None:
    case = compose_case(
        "qwen3.5-27b", admission_mode=_PROBE, prompt_tokens=_MIXED_PROMPT_TOKENS, max_num_batched_tokens=_MIXED_TOKEN_BUDGET,
        output_tokens=_OUTPUT_TOKENS_WITH_DECODE, concurrency=_TWO_REQUESTS, **_RECURRENT_CASE_OPTIONS,
    )
    result = predict(case, admission_mode=_PROBE)
    assert result["execution_status"] == "completed"
    modes = result["execution"]["iteration_modes"]
    assert modes["mixed"] > 0
    assert modes["decode"] > 0
    recipes = result["execution"]["recipes"]
    assert recipes[GDN_RECURRENT_RECIPE] == modes["decode"]
    for name in ("decode_q_l2norm", "decode_k_l2norm"):
        assert recipes[name] == modes["mixed"]
        assert f"mixed_decode_{name}" not in recipes


def test_kda_multi_request_prefill_replays_request_local_geometry() -> None:
    case = parse_case(compose_case(
        "Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp", admission_mode=_PROBE, prompt_tokens=_KDA_QUERY_TOKENS, output_tokens=1,
        concurrency=_TWO_REQUESTS, **_RECURRENT_CASE_OPTIONS,
    ))
    assert predict(case, admission_mode=_PROBE)["execution_status"] == "completed"
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=_KDA_QUERY_TOKENS, sequences=_TWO_REQUESTS, scope="model")
    _, _, _, physical = compile_origin_step(case, request)
    (_, kernels), = physical.kernels_by_rank
    layer, = case.model.layer_plans
    stages = ("chunk_products", "triangular_solve", "wy_transform", "recurrent_scan", "recurrent_output")
    expected = {f"{stage}{index}" for index in range(_TWO_REQUESTS) for stage in stages}
    seen: set[str] = set()
    for op in kernels:
        name = op.occurrence_key[-1].rsplit(".", 1)[-1]
        if name not in expected:
            continue
        seen.add(name)
        assert isinstance(op.spec, RecurrentKernelSpec)
        assert op.spec.lengths == (_KDA_QUERY_TOKENS,)
        geometry = op.spec.kda.value
        assert geometry.heads == (layer.linear_value_heads or layer.linear_heads)
        assert geometry.key_heads == (layer.linear_key_heads or layer.linear_heads)
        assert geometry.dk == (layer.linear_key_head_dim or layer.linear_head_dim)
        assert geometry.dv == layer.linear_head_dim
    assert seen == expected
