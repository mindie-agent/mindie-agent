# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable regressions for the canonical simulator step pipeline."""

from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import AttentionKernelSpec, MatrixKernelSpec, TensorPortContract
from mindie_agent.sim.prediction.api import predict
from mindie_agent.sim.prediction.disaggregated.serving import predict_pd
from mindie_agent.sim.prediction.graph_analysis import graph_costs
from mindie_agent.sim.prediction.operator_analysis import operator_costs, target_graphs
from mindie_agent.sim.prediction.values.rewrite import rewire_value_graph
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView


def _qwen(**kwargs):
    return compose_case("qwen3-32b", "A5", **{"tp": 4, "layers": 1, "prompt_tokens": 128,
                                            "output_tokens": 4, **kwargs})


def _deepseek(**kwargs):
    return compose_case("deepseek-v3.2", "A5", **{"tp": 8, "ep": 8, "layers": 4,
                                                "prompt_tokens": 128, "output_tokens": 4, **kwargs})


def _pd(case):
    return {**case, "pools": {"prefill": {}, "decode": {}},
            "connector": {"bytes_per_s": 12.5e9}}


class _CountingResolver(DefaultAbiCapabilityResolver):
    def __init__(self):
        self.calls = 0

    def resolve_abi(self, **kwargs):
        self.calls += 1
        return super().resolve_abi(**kwargs)


def test_gqa_output_is_shared_by_the_logical_plan_physical_plan_and_receipt():
    case = _qwen()
    request = StepRequest("decode", context=128, scope="model")
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    resolver = _CountingResolver()
    plan = spine.compile_physical_plan(graph, environment.hardware, resolver)
    receipt = spine.evaluate(plan, "model")
    assert plan.logical_graph_sha256 == graph.logical_graph_sha256
    assert receipt.physical_plan_sha256 == plan.physical_plan_sha256
    assert resolver.calls == sum(len(ops) for _, ops in plan.kernels_by_rank)
    assert {row.occurrence_key for row in receipt.kernels} == {
        op.occurrence_key for _, ops in plan.kernels_by_rank for op in ops
    }
    logical = next(op for _, ops in graph.nodes_by_rank for op in ops
                   if op.op_id == "s0.l0.attention")
    physical = next(op for _, ops in plan.kernels_by_rank for op in ops
                    if op.occurrence_key[-1] == logical.op_id)
    evaluated = next(row for row in receipt.kernels if row.occurrence_key == physical.occurrence_key)
    assert logical.logical_outputs[0].shape == physical.outputs[0].logical_shape == (1, 16, 128)
    assert logical.logical_outputs[0].logical_bytes == physical.outputs[0].physical_bytes == 4096
    assert isinstance(physical.spec, AttentionKernelSpec)
    assert physical.spec.sequences == ((1, 129),)
    assert physical.spec.num_q_heads == 16
    assert physical.spec.num_kv_heads == 2
    result_port = physical.output_ports[0]
    assert isinstance(result_port, TensorPortContract)
    assert result_port.logical_shape == (1, 16, 128)
    assert result_port.physical_bytes == 4096
    projection = next(op for _, ops in plan.kernels_by_rank for op in ops
                      if op.occurrence_key[-1] == "s0.l0.output")
    assert isinstance(projection.spec, MatrixKernelSpec)
    assert any(port.producer_op_id == logical.op_id and port.producer_port_name == result_port.port_name
               for port in projection.input_ports)
    assert evaluated.hbm_write_bytes == 4096
    assert evaluated.hbm_total_bytes == evaluated.hbm_read_bytes + evaluated.hbm_write_bytes
    assert receipt.summary.step_span_us > 0
    assert receipt.memory.headroom_bytes == receipt.memory.usable_hbm_budget_bytes - receipt.memory.total_used_bytes


def test_replacement_redirects_positional_and_metadata_only_controls():
    shape = (1, 16)
    source = OpSpec("source", "elementwise", "decode", 0, 0, (), shape, shape, shape, shape,
                    dtype="bf16")
    data_reader = replace(source, op_id="reader", deps=("source",),
                          metadata=(("control_deps", ("other",)),))
    event = replace(source, op_id="event", family="event",
                    metadata=(("event_deps", {"source": "recorded"}),))
    fused = replace(source, op_id="fused")
    _, reader, event = rewire_value_graph(
        (source, data_reader, event), replacements={"source": fused}, aliases={"source": "fused"},
        removed={"source"}, port_map={}, values_by_id={},
    )
    assert reader.deps == ("fused",)
    assert dict(reader.metadata)["control_deps"] == ("other",)
    assert event.deps == ("fused",)
    assert dict(event.metadata)["event_deps"] == {"fused": "recorded"}


def test_colocated_graphs_scope_stack_fusion_to_the_requested_phase():
    case = _deepseek()
    prefill = target_graphs(case, phase="prefill", tokens=128)
    decode = target_graphs(case, phase="decode", tokens=1, context=128)
    assert all(".mla_prolog.native" not in op.op_id for op in prefill[0])
    assert any(".mla_prolog.native" in op.op_id for op in decode[0])


def test_speculative_tail_verifies_one_proposal_without_launching_the_next_draft():
    case = _deepseek(mtp_proposal_tokens=3, mtp_acceptance_length=2.5, output_tokens=2)
    graphs = target_graphs(case, phase="decode", tokens=2, context=128)
    view, = graphs.request_views[0]
    assert (view.q_len, view.draft_proposal_tokens, view.next_draft_proposal_tokens) == (1, 1, 0)
    assert any("accept" in op.op_id for op in graphs[0])
    assert all(not op.op_id.startswith("draft.") for op in graphs[0])
    request = StepRequest("decode", context=128, scope="model", requests=(RequestView(
        "tail", 1, 128, True, "decode", draft_proposal_tokens=1,
        draft_advanced_tokens=1, next_draft_proposal_tokens=0,
    ),))
    spine = CanonicalOriginSpine(case)
    graph = spine.build_logical_graph(request, spine.resolve_environment(request))
    assert graph.speculative.verify_width == 2
    assert graph.speculative.accepted_tokens_expected == 1


def test_operator_pricing_uses_the_graph_recipe_inventory():
    case = _qwen()
    graphs = target_graphs(case, phase="decode", tokens=1, context=128)
    isolated = graph_costs(case, graphs)["isolated"]["operators"]
    operators = operator_costs(case, graphs)["operators"]
    reference = {op["physical_id"]: op["duration_ms"] for op in isolated}
    assert {op["physical_id"]: op["duration_ms"] for op in operators} == pytest.approx(reference)


def test_disabled_va_recommendations_preserve_the_direct_lowering_policy():
    case = _qwen(va_recommended=False)
    request = StepRequest("decode", context=128, scope="model")
    graphs = target_graphs(case, phase=request.phase, tokens=request.tokens, context=request.context)
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    assert all(op.family not in {"add_rmsnorm", "add_rmsnorm_quant"} for op in graphs[0])
    assert all(op.family not in {"add_rmsnorm", "add_rmsnorm_quant"}
               for _, ops in plan.kernels_by_rank for op in ops)


@pytest.mark.parametrize("split", [False, True], ids=["colocated", "pd"])
def test_model_scope_honors_explicit_resource_fusion(split):
    case = _deepseek()
    if split:
        case = _pd(case)
    geometry = {"scope": "model", "phase": "decode", "context": 128}
    fused = predict(case, resource_fusion=True, **geometry)
    unfused = predict(case, resource_fusion=False, **geometry)
    if split:
        fused, unfused = fused["pools"]["decode"], unfused["pools"]["decode"]
    assert unfused["operator_occurrences"] > fused["operator_occurrences"]


def test_pd_and_colocated_use_the_same_serving_inventory_without_a_handoff():
    case = _qwen(output_tokens=1)
    colocated = predict(case, trace_limit=0, event_limit=0)
    pd = predict_pd(_pd(case), trace_limit=0, event_limit=0)
    assert pd["requests"][0]["ttft_ms"] == pytest.approx(colocated["requests"][0]["ttft_ms"])


def test_pd_serving_runs_with_the_decode_prolog_binding():
    result = predict_pd(_pd(_deepseek(output_tokens=2)), trace_limit=0, event_limit=0)
    assert result["status"] == "modeled"
    assert result["metrics"]["output_tokens"] == 2


@pytest.mark.parametrize("model", ["deepseek-v3.2", "qwen3-30b-a3b", "qwen3.5-35b-a3b"])
def test_nonintegral_expert_partition_fails_closed(model):
    with pytest.raises(ModelingError, match="experts_not_divisible_by_ep:.*ep=3"):
        compose_case(model, "A5", tp=3, ep=3, prompt_tokens=128, output_tokens=2)


@pytest.mark.parametrize(("model", "ep", "method", "branch", "checkpoint"), [
    ("qwen3-30b-a3b", 4, "eagle3", "mtp", "angelslim/qwen3-a3b_eagle3"),
    ("qwen3.8-27b", 1, "dflash", "dspark", "z-lab/qwen3.8-27b-dflash2"),
])
def test_compose_attaches_the_selected_companion(model, ep, method, branch, checkpoint):
    case = compose_case(model, "A5", tp=4, ep=ep, prompt_tokens=128, output_tokens=4,
                        mtp_proposal_tokens=2, spec_method=method)
    draft = case["model"]["auxiliary"][branch]
    assert dict(draft["source"])["checkpoint_repo"].lower() == checkpoint


def test_pd_prefill_compiles_the_native_store_and_preserves_the_handoff_dtype():
    case = compose_case("qwen3-32b", "A3", tp=4, layers=1, kv_cache_dtype="int8",
                        role="pd_prefill", prompt_tokens=16, output_tokens=2, ttft_slo_ms=100)
    request = StepRequest("prefill", tokens=16, scope="model")
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    store = next(node for _, nodes in graph.nodes_by_rank for node in nodes
                 if node.semantic_kind == "cache_store")
    kernel = next(op for _, kernels in plan.kernels_by_rank for op in kernels
                  if op.occurrence_key[-1] == store.op_id)
    assert graph.role == "pd_prefill"
    assert dict(store.attrs)["prefill_kv_handoff_dtype"] == "int8"
    assert store.logical_outputs[0].dtype == kernel.outputs[0].dtype == "bf16"


def test_gdn_checkpoint_workspace_uses_resolved_fp32_layout():
    case = compose_case("qwen3.5-27b", "A3", tp=4, layers=4, prompt_tokens=32,
                        output_tokens=2, max_num_seqs=32)
    options = case["runtime"]["metadata"]["single_spine"]["contract_inputs"]["requested_options"]
    options.update(gdn_internal_prefill_checkpoints=True, mamba_cache_mode="align")
    request = StepRequest("prefill", tokens=32, scope="model")
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    assert {buffer.rank for buffer in plan.persistent_buffers} == {0, 1, 2, 3}
    assert {buffer.layout.dtype for buffer in plan.persistent_buffers} == {"fp32"}
    assert {buffer.layout.physical_shape for buffer in plan.persistent_buffers} == {(32, 12, 128, 128)}
    assert {buffer.layout.physical_bytes for buffer in plan.persistent_buffers} == {25_165_824}


def test_new_hub_modules_and_schema_have_no_upward_imports():
    repo = Path(__file__).resolve().parents[2]
    audit = run_path(str(repo / "scripts/ci/check_sim_hub_dag.py"))["audit"]
    report = audit(repo, "hub")
    owned = ("mindie_agent.sim.hub.spine", "mindie_agent.sim.hub.lowering",
             "mindie_agent.sim.hub.graph_rewrite", "mindie_agent.sim.hub.evaluator",
             "mindie_agent.sim.schema.", "mindie_agent.sim.prediction.memory_accounting")
    assert not [edge for edge in report["forbidden_edges"] if edge["src"].startswith(owned)]


def test_evaluator_matches_kernel_precision_cube_peak_not_max_fp4():
    from types import SimpleNamespace

    from mindie_agent.sim.hub.roofline import kernel_receipt
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms

    hw = SimpleNamespace(
        canonical_sku="test_sku",
        cube_peaks_tflops=(("bf16", 1000.0), ("fp8", 2000.0), ("fp4", 4000.0)),
        cube_peak_aliases=(),
        vector_peaks_tflops=(("vector", 100.0),),
        hbm_peak_gbps=1000.0,
        hbm_read_peak_gbps=1000.0,
        hbm_write_peak_gbps=1000.0,
        hbm_duplex_alpha=1.0,
        microarch=None,
        links=(),
    )
    kernel = SimpleNamespace(
        occurrence_key=(0, 0, 0, "mm_bf16"),
        abi_binding=SimpleNamespace(aclnn_symbol="aclnnMatmul", active_feature_flags=frozenset()),
        family="matrix",
        stream_id=0,
        hccl_group=None,
        declared_work=ResourceWorkTerms(aic_flops=(("bf16", 1e12),)),
    )
    receipt = kernel_receipt(kernel, hw, 0.0, 2000.0, None)
    assert receipt.l_star_us == pytest.approx(1000.0, rel=1e-9)
    assert receipt.mfu == pytest.approx(0.5, rel=1e-9)
    assert receipt.bound_type == "aic"


def test_evaluator_uses_a5_fp8_alias_and_rejects_unknown_precision():
    from mindie_agent.sim.hub.roofline import resolve_cube_peak_flops_per_us

    request = StepRequest("decode", context=128)
    hardware = CanonicalOriginSpine(_qwen()).resolve_environment(request).hardware
    peaks = dict(hardware.cube_peaks_tflops)
    fp8_peak = peaks.pop("fp8", None)
    fp8_peak = peaks.get("fp8_e4m3", fp8_peak)
    assert fp8_peak is not None
    assert resolve_cube_peak_flops_per_us(hardware, "fp8") == pytest.approx(fp8_peak * 1_000_000)
    assert resolve_cube_peak_flops_per_us(hardware, "fp8") < resolve_cube_peak_flops_per_us(hardware, "fp4")
    with pytest.raises(ModelingError, match="^cube_peak_precision_unsupported:"):
        resolve_cube_peak_flops_per_us(hardware, "unknown")


def test_canonical_spine_handles_case_without_requested_options():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=2, prompt_tokens=32, output_tokens=2)
    case["runtime"]["metadata"]["single_spine"]["contract_inputs"].pop("requested_options", None)
    request = StepRequest("decode", tokens=1, context=64, sequences=1, scope="model")
    spine = CanonicalOriginSpine(case)
    env = spine.resolve_environment(request)
    assert env.hardware.soc_arch == "A3"
