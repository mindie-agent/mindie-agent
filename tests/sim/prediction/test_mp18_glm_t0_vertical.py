# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""GLM checkpoint geometry, operator selection and source-binding regressions."""


import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.weights import _expand_resident_terms, layer_weight_terms, term_bytes
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.op_semantics import LinearSemantics, MoeRoutingSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
    resolve_pred_scenario,
)

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DECODE = StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE)

pytestmark = pytest.mark.tier0


def test_shared_expert_residency_preserves_the_context_mesh():
    model = load_model("glm-5.3-flash")
    layer = next(plan for plan in model.layer_plans if plan.ffn == "moe")
    shared = next(term for term in layer_weight_terms(layer, model) if term.name == "shared_down")
    parallel = ParallelSpec(
        tp=4, ep=4, enable_dsa_cp=True,
        linear_sharding=LinearShardingPlan().with_width("shared_expert", 4),
    )
    ((placed_term, placed),) = _expand_resident_terms(shared, parallel, True)
    assert placed_term.parameter_selector == shared.parameter_selector
    assert placed_term.shard == "replicated"
    assert placed.tp == parallel.tp and placed.cp_plan == parallel.cp_plan
    assert placed.linear_sharding.width("shared_expert") == 1
    quant = model.quant.value
    assert term_bytes(placed_term, quant, placed) == term_bytes(shared, quant, ParallelSpec())
    assert term_bytes(placed_term, quant, placed) > term_bytes(shared, quant, parallel)


def test_pcp_shards_output_and_preserves_the_dcp_mesh():
    model = load_model("glm-5.2")
    terms = {term.name: term for term in layer_weight_terms(model.layer_plans[0], model)}
    parallel = ParallelSpec(tp=4, pcp=2, dcp=4)
    ((output, placed),) = _expand_resident_terms(
        terms["o_proj"], parallel, False, pcp_o_proj_weight_sharding=True,
    )
    assert placed.cp_plan == "pcp_dcp" and placed.tp == parallel.tp
    quant = model.quant.value
    assert term_bytes(output, quant, placed) * parallel.pcp == term_bytes(output, quant, parallel)
    kv_b = terms["kv_b"]
    assert _expand_resident_terms(kv_b, parallel, False, dcp_q_replicate=True) == ((kv_b, parallel),)
    tp_dcp = ParallelSpec(tp=4, dcp=4)
    ((uk, uk_parallel), (uv, uv_parallel)) = _expand_resident_terms(kv_b, tp_dcp, False, dcp_q_replicate=True)
    assert uk.rows == model.layer_plans[0].num_heads * model.layer_plans[0].qk_nope_head_dim
    assert uk.rows + uv.rows == kv_b.rows
    assert uk_parallel.tp == 1 and uv_parallel == tp_dcp


def test_glm_flash_rejects_sequence_parallel_moe_with_pipeline_parallel():
    with pytest.raises((ModelingError, SimDiagnosticError)):
        compose_pred_case("glm-5.3-flash", _A3, options={
            "admission_mode": _PROBE, "layers": 4, "tp": 2, "ep": 2, "pp": 2, "sp": True,
        })


def test_glm_flash_c8_consumes_expanded_pool_selection():
    case = compose_pred_case("glm-5.3-flash", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "quant": "w8a8",
        "kv_cache_dtype": "int8",
    })
    spine, _, graph, plan = compile_pred_step(case, _DECODE)
    layer = next(candidate for candidate in case.model.layer_plans if candidate.index_kpool == 4)
    fmt = cache_format(case.model, "mla_kv", plan=Slot.of(layer), phase="decode")
    assert (fmt.dtype, fmt.group_size, fmt.suffix_elements) == ("int8", 128, 0)
    _, nodes = graph.nodes_by_rank[0]
    (attention,) = (node for node in nodes if node.semantic_kind == "mla")
    assert attention.layer_idx == layer.index
    selector = f"s0.l{layer.index}.index_topk"
    assert selector in attention.data_deps
    kernel, = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == attention.op_id)
    assert kernel.abi_binding.aclnn_symbol == symbols.KvQuantSparseFlashAttentionVllm
    indices, = (port for port in kernel.input_ports if port.port_name == "token_indices")
    # The expanded pool reserves top-k plus the remaining three tokens in a
    # four-token group. Only the 256 context tokens and the query are visible.
    assert indices.producer_op_id == selector
    assert (indices.logical_shape, indices.dtype.value, indices.physical_bytes) == ((1, 2051), "int32", 2051 * 4)
    assert kernel.spec.kind == "attention"
    assert kernel.spec.sequences == ((1, 257),) and kernel.spec.visible_pairs() == 257
    leaf = spine.lower_kernel(kernel, plan.hardware_env).source
    (fetch, repeats), = ((stage, count) for stage, count in leaf.stage_runs() if stage.stage_id == "fetch")
    assert repeats == 1
    # The fetch reads Q in BF16 and one INT32 index per visible token as separate HBM accesses.
    assert {64 * 512 * 2, 257 * 4} <= {a.logical_bytes for a in fetch.hbm_accesses if a.direction == "read"}
    assert any("KvQuantSparseFlashAttentionVllm" in row.device_kernel_expansion
               for row in resolve_abi_registry().lookup(symbols.KvQuantSparseFlashAttentionVllm, "A3"))


@pytest.mark.parametrize("model_key", ["glm-5", "glm-5.2"])
def test_a3_glm_static_w8a8_reads_stack_mlapo_flag(model_key):
    scenario = resolve_pred_scenario(model_key, _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 8, "quant": "w8a8", "mlapo": True,
    })
    assert scenario.moe_comm.mlapo_enabled is True


@pytest.mark.parametrize(("model_key", "dcp"), [("glm-5.2", 2), ("glm-5.3", 4)])
def test_glm_dcp_sparse_attention_consumes_the_index_plane(model_key, dcp):
    case = compose_pred_case(model_key, _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": dcp, "dcp": dcp,
        "quant": "bf16",
    })
    invocation = resolve_pred_invocation(case, _DECODE)
    _, nodes = invocation.logical_graph.nodes_by_rank[0]
    indexer, = (node for node in nodes if node.semantic_kind == "indexer")
    index, = (source.binding for source in indexer.source_bindings if source.binding.plane_kind == "dsa_index")
    assert index.consumer_port.value == "dsa_index"
    attention, = (node for node in nodes if node.semantic_kind == "mla")
    inputs = {g.port.value: g for g in attention.ports.tensor_inputs}
    assert inputs["topk_indices"].producer.value.value == indexer.op_id
    assert inputs["topk_indices"].dtype.value == "int32"
    gather, = (node for node in nodes if node.op_id == inputs["q"].producer.value.value)
    assert gather.semantic_kind == "allgather"
    assert gather.logical_outputs[0].shape[0] == dcp * gather.logical_inputs[0].shape[0]
    assert any(node.semantic_kind == "attention_merge" for node in nodes)


def test_v2_lite_direct_q_binds_the_fused_input_norm() -> None:
    case = compose_pred_case("deepseek-v2-lite", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 2, "quant": "w8a8",
    })
    _, _, graph, plan = compile_pred_step(case, _DECODE)
    assert case.model.layer_plans[0].q_lora_rank == 0
    for rank, nodes in graph.nodes_by_rank:
        by_id = {n.op_id: n for n in nodes}
        kernels = {k.occurrence_key[-1]: k for k in dict(plan.kernels_by_rank)[rank]}
        norm = by_id["s0.l1.norm1"]
        assert norm.semantic_kind == "add_rmsnorm"
        assert kernels[norm.op_id].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
        quant = by_id["s0.l1.qkv_act_quant"]
        assert quant.semantic_kind == "quantize"
        assert quant.data_deps == (norm.op_id,)
        assert kernels[quant.op_id].abi_binding.aclnn_symbol == "aclnnAscendQuantV3"
        assert any(
            src.binding.consumer_role == "input_norm" and src.binding.consumer_port.value == "weight"
            for src in norm.source_bindings
        )
        assert (1, "s0.l0.norm2", "residual") in norm.input_producers
        assert kernels[norm.op_id].input_ports[2].port_name == "gamma"
        for role in ("q_proj", "kv_a"):
            projection, = (
                n for n in nodes if n.layer_idx == norm.layer_idx and n.semantic_kind == "gemm"
                and any(b.binding.consumer_role == role and b.binding.consumer_port.value == "weight"
                        for b in n.source_bindings)
            )
            activation, = (p for p in projection.ports.tensor_inputs if p.port.value == "x")
            assert activation.dtype.value == "int8" and activation.producer_port.value.value == "payload"
            assert activation.producer.value.value == quant.op_id
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean


def test_glm45_admits_qkv_bias_partial_rope_and_sigmoid_router():
    case = compose_pred_case("glm-4.5", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "quant": "bf16",
    })
    spine, _, logical_graph, physical = compile_pred_step(case, _DECODE)
    _, nodes = logical_graph.nodes_by_rank[0]
    by_id = {node.op_id: node for node in nodes}
    qkv = by_id["s0.l0.qkv"]
    assert qkv.logical_attrs.has_bias.value
    assert isinstance(qkv.semantics.value, LinearSemantics) and qkv.semantics.value.has_bias
    operands = {source.binding.consumer_role for source in qkv.source_bindings if source.binding.consumer_port.value == "bias"}
    assert {"q_proj_bias", "k_proj_bias", "v_proj_bias"} <= operands
    layer = case.model.layer_plans[0]
    assert (layer.head_dim, layer.qk_rope_head_dim, layer.qk_nope_head_dim) == (128, 64, 64)
    kernels = {k.occurrence_key[-1]: k for k in physical.kernels_by_rank[0][1]}
    projection = kernels[qkv.op_id]
    assert projection.spec.kind == "matrix" and projection.spec.has_bias
    assert projection.spec.n == (layer.num_heads + 2 * layer.num_kv_heads) * layer.head_dim
    leaf = spine.lower_kernel(projection, physical.hardware_env).source
    assert sum(
        repeats * access.logical_bytes for stage, repeats in leaf.stage_runs() for access in stage.hbm_accesses
        if access.direction == "read" and access.operand_port.present and access.operand_port.value.value == "bias"
    ) == projection.spec.n * 2
    output = kernels["s0.l0.o_proj"]
    assert output.spec.kind == "matrix" and not output.spec.has_bias
    router = by_id["s0.l3.moe_gating_topk"]
    # The frontend declares the routing law. The lowered call owns its algebraic semantics.
    assert router.execution.moe.score_function.value == "sigmoid"
    assert router.execution.moe.routed_scaling_factor.value == 2.5
    semantics = kernels[router.op_id].semantics.value
    assert isinstance(semantics, MoeRoutingSemantics)
    assert semantics.weight_law.law_kind == "expert_logit"
    assert semantics.weight_law.score_fn == "sigmoid"
    assert semantics.weight_law.routed_scaling_factor == 2.5
    assert any(source.binding.consumer_role == "router_correction_bias" for source in router.source_bindings)
    physical.validate_executable_abis()


@pytest.mark.live_npu
@pytest.mark.case_timeout(45)
def test_live_glm45_packed_qkv_bias_and_partial_rope():
    torch, torch_npu = require_live_npu()
    model = load_model("glm-4.5")
    layer = model.layer_plans[0]
    device = torch.device("npu", torch.npu.current_device())
    hidden = torch.zeros((1, model.hidden_size), device=device, dtype=torch.bfloat16)
    width = layer.head_dim
    rot = layer.qk_rope_head_dim
    packed_width = (layer.num_heads + 2 * layer.num_kv_heads) * width
    weight = torch.zeros((packed_width, model.hidden_size), device=device, dtype=hidden.dtype)
    bias = torch.arange(width, device=device, dtype=hidden.dtype).repeat(packed_width // width)
    packed = torch.nn.functional.linear(hidden, weight, bias)
    torch.testing.assert_close(packed[0], bias)
    query = packed[:, :layer.num_heads * width].reshape(1, 1, layer.num_heads, width)
    prefix = query[..., :rot].contiguous()
    cos = torch.zeros((1, 1, 1, rot), device=device, dtype=hidden.dtype)
    sin = torch.ones_like(cos)
    rotated = torch_npu.npu_rotary_mul(prefix, cos, sin)
    half = rot // 2
    expected = torch.cat((-prefix[..., half:], prefix[..., :half]), dim=-1)
    torch.testing.assert_close(rotated, expected)
    torch.testing.assert_close(query[..., rot:], bias.reshape(-1, width)[:layer.num_heads, rot:].reshape(
        1, 1, layer.num_heads, width - rot,
    ))
