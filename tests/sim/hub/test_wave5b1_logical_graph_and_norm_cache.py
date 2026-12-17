# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for Wave 5B1 graph contracts and vLLM Ascend ABIs."""

from dataclasses import fields, replace

import pytest
from _support.clean_step import build_clean_spec
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub import spine as spine_module
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import DecodeRequest
from tests.sim.hub._fixtures import compile_hub_step
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_STEP = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")


def _compile(
    model: str, chip: str, request: StepRequest = _STEP,
) -> tuple[CanonicalOriginSpine, LogicalModelGraph, PhysicalKernelPlan]:
    case = compose_case(model, chip, options={"admission_mode": _PROBE, "layers": 1, "tp": 2, "quant": "bf16", "runtime_stack": "vllm_ascend"})
    spine, _, graph, plan = compile_hub_step(case, request)
    return spine, graph, plan


@pytest.fixture
def qwen_step() -> tuple[CanonicalOriginSpine, LogicalModelGraph, PhysicalKernelPlan]:
    return _compile("qwen3-32b", "Ascend950DT_9582")


def test_logical_graph_uses_the_canonical_dataclass(qwen_step) -> None:
    _, graph, plan = qwen_step
    assert not hasattr(spine_module, "_BoundLogicalGraph")
    assert type(graph) is LogicalModelGraph
    assert plan.logical_graph_sha256 == graph.logical_graph_sha256
    for declaration in (LogicalModelGraph, PhysicalKernelPlan):
        assert not any(not field.compare for field in fields(declaration))


def test_logical_graph_keeps_its_own_workload_binding(qwen_step) -> None:
    spine, _, _ = qwen_step
    view = RequestView.create("request-a", 1, _STEP.context, True, "decode", state_version=1)
    first = replace(_STEP, requests=(view,), chunk_id=1, state_version=1, workload_profile_sha256="workload-a")
    second = replace(
        first, requests=(replace(view, request_id="request-b", state_version=2),),
        chunk_id=2, state_version=2, workload_profile_sha256="workload-b",
    )
    environment = spine.resolve_environment(first)
    first_graph_invocation = spine.resolve_invocation(first, environment=environment)
    first_graph = first_graph_invocation.logical_graph
    second_graph_invocation = spine.resolve_invocation(second, environment=environment)
    second_graph = second_graph_invocation.logical_graph
    first_plan = spine.compile_physical_plan(first_graph_invocation.program, first_graph_invocation)
    second_plan = spine.compile_physical_plan(second_graph_invocation.program, second_graph_invocation)
    assert first_plan.workload_binding_sha256 == canonical_sha256(
        (Slot.of(first), tuple(sorted(first_plan.request_views.items())))
    )
    assert first_plan.workload_binding_sha256 != second_plan.workload_binding_sha256
    # KV reads belong to the graph and carry the version of that workload.
    first_state_reads = [
        source.binding for _, nodes in first_graph.nodes_by_rank for node in nodes
        for source in node.source_bindings if source.binding.source_kind == "state_plane"
    ]
    assert first_state_reads
    assert {binding.read_version for binding in first_state_reads} == {first.state_version}
    rebound = tuple((rank, tuple(
        replace(
            node,
            requests=tuple(
                second.requests[0].request_id if req == first.requests[0].request_id else req
                for req in node.requests
            ),
            ports=replace(
                node.ports,
                request_shapes=tuple(
                    replace(shape, request_id=second.requests[0].request_id)
                    if shape.request_id == first.requests[0].request_id else shape
                    for shape in node.ports.request_shapes
                ),
            ),
            source_bindings=tuple(
                replace(source, binding=replace(source.binding, read_version=second.state_version))
                if source.binding.source_kind == "state_plane" else source
                for source in node.source_bindings
            ),
        ) for node in nodes
    )) for rank, nodes in first_graph.nodes_by_rank)
    assert rebound == second_graph.nodes_by_rank
    assert first_graph.logical_graph_sha256 != second_graph.logical_graph_sha256

    repeat = spine.build_logical_graph(first, environment)
    assert repeat.lowering_binding_sha256 == first_graph.lowering_binding_sha256
    assert repeat.logical_graph_sha256 == first_graph.logical_graph_sha256
    for change in (
        replace(first, chunk_id=second.chunk_id),
        replace(first, state_version=second.state_version),
        replace(first, workload_profile_sha256=second.workload_profile_sha256),
        replace(first, requests=second.requests),
    ):
        assert spine.build_logical_graph(change, environment).lowering_binding_sha256 != first_graph.lowering_binding_sha256


@pytest.mark.parametrize(("model", "chip"), (
    ("qwen3-8b", "Ascend950DT_9582"),
    ("qwen3-32b", "Ascend950DT_9582"),
    ("deepseek-v3.2", "Ascend910B4"),
))
def test_vllm_ascend_resolves_norm_and_cache_providers(model: str, chip: str) -> None:
    _, _, plan = _compile(model, chip)
    assert plan.stack_id == "vllm_ascend"
    bindings = [op.abi_binding for _, ops in plan.kernels_by_rank for op in ops if op.family == "add_rmsnorm"]
    assert bindings
    assert {(abi.implementation_id, abi.aclnn_symbol, abi.device_kernel_expansion) for abi in bindings} == {
        ("AddRmsNormBias", "_C_ascend.add_rms_norm_bias", ("AddRmsNormBias",)),
    }
    scatters = [op.abi_binding for _, ops in plan.kernels_by_rank for op in ops
                if op.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_pa_kv_cache"]
    assert scatters
    assert all("ScatterPaKvCache" in abi.device_kernel_expansion for abi in scatters)


def test_plan_rejects_a_dangling_input_before_replay(qwen_step) -> None:
    spine, _, plan = qwen_step
    assert "INV-CONSERVATION-PHANTOM" in (PhysicalKernelPlan.validate_executable_abis.__doc__ or "")
    rank, kernels = plan.kernels_by_rank[0]
    embedding = next(op for op in kernels if op.family == "embedding")
    cache = next(op for op in kernels if op.family == "cache_store")
    norm = next(op for op in kernels if op.family == "rmsnorm")
    assert tuple(port.port_name for port in embedding.input_ports) == ("weight", "token_ids")
    assert tuple(port.port_name for port in cache.input_ports) == ("key", "value", "key_cache", "value_cache", "slot_mapping")

    gamma = next(port for port in norm.input_ports if port.port_name == "gamma")
    assert gamma.producer_op_id in {buffer.buffer_id for buffer in plan.persistent_buffers if buffer.rank == rank}
    plan.validate_executable_abis()
    assert spine.evaluate(plan, _STEP.scope).summary.step_span_us > 0

    phantom = replace(gamma, producer_op_id="missing_gamma_producer")
    broken_norm = replace(norm, input_ports=tuple(phantom if port is gamma else port for port in norm.input_ports))
    broken_plan = replace(plan, kernels_by_rank=(
        (rank, tuple(broken_norm if op is norm else op for op in kernels)), *plan.kernels_by_rank[1:],
    ))
    message = r"dangling_input_port_producer:.*:gamma:missing_gamma_producer"
    with pytest.raises(ModelingError, match=message):
        broken_plan.validate_executable_abis()
    with pytest.raises(ModelingError, match=message):
        spine.evaluate(broken_plan, _STEP.scope)


def test_plan_rejects_an_unbound_embedding_weight(qwen_step) -> None:
    spine, _, plan = qwen_step
    rank, kernels = plan.kernels_by_rank[0]
    embedding = next(op for op in kernels if op.family == "embedding")
    weight = next(port for port in embedding.input_ports if port.port_name == "weight")
    buffer = next(
        buffer for buffer in plan.persistent_buffers
        if buffer.rank == rank and buffer.buffer_id == weight.producer_op_id
    )
    assert buffer.role == "embedding_weight"
    broken_embedding = replace(embedding, input_ports=tuple(
        replace(port, producer_op_id="") if port is weight else port for port in embedding.input_ports
    ))
    broken_plan = replace(
        plan, persistent_buffers=tuple(spec for spec in plan.persistent_buffers if spec is not buffer),
        kernels_by_rank=(
            (rank, tuple(broken_embedding if op is embedding else op for op in kernels)), *plan.kernels_by_rank[1:],
        ),
    )
    message = rf"missing_persistent_input_port_producer:{rank}:{embedding.occurrence_key[-1]}:weight"
    with pytest.raises(ModelingError, match=message):
        broken_plan.validate_executable_abis()
    with pytest.raises(ModelingError, match=message):
        spine.evaluate(broken_plan, _STEP.scope)


def test_body_structure_exports_default_mechanisms(qwen_step) -> None:
    spine, graph, plan = qwen_step
    assert spine.case.runtime.stack_impl
    assert graph.logical_graph_sha256
    assert plan.kernels_by_rank


def test_body_replay_accepts_the_external_analysis_input() -> None:
    spec = build_clean_spec("qwen3-32b", "Ascend950DT_9582", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=_STEP.context))
    compiled = compile_logical_step(step, scope="body")
    plan = compiled.physical_plan
    spine = CanonicalOriginSpine(compiled.build_result.deployment)
    consumers = [op for _, ops in plan.kernels_by_rank for op in ops if "analysis_input" in op.data_deps]
    activations = [port for op in consumers for port in op.input_ports if port.port_name == "activation"]
    assert activations
    assert all(not port.producer_op_id for port in activations)
    assert spine.evaluate(plan, "body").summary.step_span_us > 0
