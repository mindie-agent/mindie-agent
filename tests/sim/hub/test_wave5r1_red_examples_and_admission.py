# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5R1 counterexamples through the source, replay, and publishing entry points."""

from __future__ import annotations

import ast
import json
import struct
from dataclasses import fields, replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import pytest
from mindie_agent.cli import main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import ir
from mindie_agent.sim.catalog import derive_source_ledger
from mindie_agent.sim.catalog.config import entry_value
from mindie_agent.sim.catalog.loading import CONFIG_DIR, load_model
from mindie_agent.sim.catalog.obligation_deriver import ObligationDerivationContext
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.xlsx_summary import (
    TamperedSurfaceProjectionError,
    populate_summary_sheet,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, evaluate_physical_plan
from mindie_agent.sim.ir.ceiling_ir import DagEdge, EventDagSpec
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CATALOG_MODEL_KEYS
from mindie_agent.sim.optimization.ladder import solve_five_level_ladder
from mindie_agent.sim.prediction.runtime.memory_physics import SectorCoverage
from mindie_agent.sim.public import sdk
from mindie_agent.sim.public.reporting import _project_sealed_winner, build_export_bundle
from mindie_agent.sim.rewrite.dual_cert import (
    FeasibleSpaceCoverageWitness,
    GlobalSpaceLowerBound,
    ResourceChoiceProgram,
    _FeasibleSpaceProgram,
    _resource_relaxation_digest,
    check_optimality_certificate,
    solve_dual_lower_bound,
)
from mindie_agent.sim.rewrite.oracle import ScenarioRequest, finalize_plan, prepare_scenario
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import encode_json, plain_json_object
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from scripts.ci.check_sim_wave5r1_gates import SINGLE_RECEIPT, TOTAL_CMP, check_source

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

ROOT = Path(__file__).resolve().parents[3]
DECODE = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=16, scope="model")


@pytest.fixture(scope="module")
def qwen():
    case = sdk.compose_case("qwen3-32b", "A5", options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 2, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    case = replace(case, runtime=replace(case.runtime, gpu_memory_utilization=0.9))
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(DECODE)
    return spine, invocation, spine.compile_physical_plan(invocation.program, invocation)


def _fixture_wire_value(value):
    """Decode the canonical JSON emitted from this trusted fixture in the test."""
    if isinstance(value, list):
        return list(map(_fixture_wire_value, value))
    if not isinstance(value, dict):
        return value
    if "$type" in value:
        module, _, name = value["$type"].rpartition(".")
        cls = getattr(import_module(module), name)
        members = dict(value["fields"])
        return cls(**{field.name: _fixture_wire_value(members[field.name]) for field in fields(cls) if field.init})
    if "$enum" in value:
        module, cls, key = value["$enum"].rsplit(".", 2)
        return getattr(import_module(module), cls)[key]
    if "$tuple" in value:
        return tuple(map(_fixture_wire_value, value["$tuple"]))
    if "$frozenset" in value:
        return frozenset(map(_fixture_wire_value, value["$frozenset"]))
    if "$map" in value:
        return {key: _fixture_wire_value(member) for key, member in value["$map"]}
    if "$slot" in value:
        return Slot.of(_fixture_wire_value(value["v"])) if value["$slot"] else Slot.empty()
    if "$f64" in value:
        return struct.unpack(">d", bytes.fromhex(value["$f64"].removeprefix("0x")))[0]
    if "$fraction" in value:
        return Fraction(*value["$fraction"])
    raise AssertionError(f"unexpected canonical tag: {value.keys()}")


def test_ce1_replay_is_identical_after_ambient_change_and_json_roundtrip(qwen):
    spine, _, plan = qwen
    baseline = spine.evaluate(plan)
    runtime = replace(spine.case.runtime, gpu_memory_utilization=0.5)
    other = CanonicalOriginSpine(replace(spine.case, runtime=runtime))
    wire = encode_json(ir.canonical_json_value(plan))
    decoded = _fixture_wire_value(json.loads(wire))
    assert isinstance(decoded, ir.PhysicalKernelPlan)
    assert encode_json(ir.canonical_json_value(decoded)) == wire
    for replayed in (other.evaluate(plan), evaluate_physical_plan(plan), evaluate_physical_plan(decoded)):
        assert replayed.receipt_sha256 == baseline.receipt_sha256
        assert replayed.physical_plan_sha256 == baseline.physical_plan_sha256 == plan.physical_plan_sha256
    assert decoded.physical_plan_sha256 == plan.physical_plan_sha256


def test_ce2b_logical_admission_rejects_same_dtype_swap_and_dead_node(qwen):
    _, invocation, _ = qwen
    key = ir.TensorSpec("key", (8,), ir.DTypeCode.BF16, 16)
    value = replace(key, name="value")
    key_source = ir.LogicalOpNode("k", "linear", 0, "decode", (), (key,), (), (), "linear")
    value_source = replace(key_source, op_id="v", logical_outputs=(value,))
    sink = ir.LogicalOpNode(
        "consume", "attention", 0, "decode", (key, value), (key,), (), (), "attention",
        input_producers=((0, "k", "key"), (1, "v", "value")),
    )
    cache = replace(
        sink, op_id="cache", semantic_kind="cache_store", logical_outputs=(),
        logical_attrs=LogicalOpAttributes(source_recipe=Slot.of("kv_store"), cache_kind=Slot.of("gqa")),
    )
    transitions = (
        ir.StateTransitionObligation(0, 0, "kv_k", key.logical_bytes, key.logical_bytes, 0, 1),
        ir.StateTransitionObligation(0, 0, "kv_v", value.logical_bytes, value.logical_bytes, 0, 1),
    )
    state_effects = (
        ((0, "cache"), 0, "kv_k", key.logical_bytes, key.logical_bytes, 0, 1),
        ((0, "cache"), 0, "kv_v", value.logical_bytes, value.logical_bytes, 0, 1),
    )
    exit_row = ir.PublishedExitObligation(ir.NodeId("consume"), ir.PortName("key"), ir.DTypeCode.BF16, (8,))
    ledger = replace(
        ir.derive_source_obligation_ledger("kv-example", ir.StepBoundary("decode", 1, 16, 1, "model"), ()),
        state_transitions=transitions, published_exits=(exit_row,),
    )

    def admit(*nodes, **options):
        graph = replace(
            invocation.logical_graph, nodes_by_rank=((0, (*nodes, cache)),), state_effects=state_effects,
            published_outputs=(((0, "consume"), "key", "consume", "key", (8,)),),
        )
        return ir.admit_logical_graph(graph, ledger, **options)

    assert isinstance(admit(key_source, value_source, sink), ir.VerifiedLogicalProgram)
    swapped = replace(sink, input_producers=((0, "v", "value"), (1, "k", "key")))
    assert key.dtype == value.dtype
    with pytest.raises(ModelingError, match="invalid_logical_producer_port"):
        admit(key_source, value_source, swapped)
    key_edge = ir.LogicalPortEdge(ir.NodeId("k"), ir.PortName("key"), ir.NodeId("consume"), ir.PortName("key"), ir.DTypeCode.BF16)
    value_edge = replace(key_edge, producer_op_id=ir.NodeId("v"), producer_port=ir.PortName("value"),
                         consumer_port=ir.PortName("value"))
    assert isinstance(admit(key_source, value_source, sink, port_edges=(key_edge, value_edge)),
                      ir.VerifiedLogicalProgram)
    swapped_edges = (replace(key_edge, consumer_port=value_edge.consumer_port),
                     replace(value_edge, consumer_port=key_edge.consumer_port))
    with pytest.raises(ModelingError, match="invalid_logical_producer_port"):
        admit(key_source, value_source, sink, port_edges=swapped_edges)
    with pytest.raises(ModelingError, match="invalid_logical_producer_port"):
        admit(key_source, value_source, replace(sink, input_producers=()), port_edges=swapped_edges)
    wrong_dtype = replace(sink, logical_inputs=(replace(key, dtype=ir.DTypeCode.FP16), value))
    with pytest.raises(ModelingError, match="logical_port_dtype_mismatch"):
        admit(key_source, value_source, wrong_dtype)
    with pytest.raises(ir.DeadObligationNodeError, match="unused_key"):
        admit(key_source, value_source, sink, replace(key_source, op_id="unused_key"))


@pytest.mark.parametrize(("field", "obligation"), (
    ("state_effects", "state_transitions"), ("published_outputs", "published_exits"),
))
def test_materialized_admission_requires_graph_obligations(qwen, field, obligation):
    _, invocation, _ = qwen
    program = invocation.program
    graph = program.graph
    stripped = replace(graph, **{field: ()})
    assert stripped != graph
    with pytest.raises(ModelingError, match=f"logical_obligation_bijection_mismatch:{obligation}"):
        ir.admit_logical_graph(stripped, program.ledger, materialized_boundary=True)
    ledger = replace(program.ledger, **{obligation: ()})
    with pytest.raises(ModelingError, match=f"logical_obligation_bijection_mismatch:{obligation}"):
        ir.admit_logical_graph(graph, ledger, materialized_boundary=True)


@pytest.mark.parametrize("plane", ("payload", "kv_k", "bias", "scale"))
def test_materialized_admission_requires_the_consumer_source_binding(qwen, plane):
    if plane in {"bias", "scale"}:
        case = sdk.compose_case("deepseek-v3", "A5", options={"admission_mode": _PROBE, "layers": 4, "quant": "fp8"})
        invocation = CanonicalOriginSpine(case).resolve_invocation(DECODE)
    else:
        _, invocation, _ = qwen
    graph = invocation.logical_graph
    replica, nodes = graph.nodes_by_rank[0]
    index, source_index = next(
        (index, source_index) for index, node in enumerate(nodes)
        for source_index, source in enumerate(node.source_bindings)
        if node.layer_idx >= 0 and source.binding.plane_kind == plane
    )
    consumer = nodes[index]
    sources = consumer.source_bindings
    stripped = replace(consumer, source_bindings=(*sources[:source_index], *sources[source_index + 1:]))
    mutated = replace(graph, nodes_by_rank=((replica, (*nodes[:index], stripped, *nodes[index + 1:])),))
    assert mutated.state_effects == graph.state_effects
    assert mutated.published_outputs == graph.published_outputs
    with pytest.raises(ModelingError, match="^logical_obligation_bijection_mismatch:input_bindings$"):
        ir.admit_logical_graph(mutated, invocation.program.ledger, materialized_boundary=True)


def test_source_bindings_round_trip_with_the_logical_graph(qwen):
    _, invocation, _ = qwen
    graph = invocation.logical_graph
    decoded = _fixture_wire_value(json.loads(encode_json(ir.canonical_json_value(graph))))
    assert decoded == graph
    assert ir.admit_logical_graph(decoded, invocation.program.ledger, materialized_boundary=True) == invocation.program


@pytest.mark.parametrize(("model", "phase", "options", "omitted", "error"), (
    pytest.param("qwen3-8b", "decode", {
        "spec_method": "eagle3", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 2.0,
    }, "draft1.", "input_bindings", id="eagle3-draft-call"),
    pytest.param("qwen3-8b", "decode", {
        "spec_method": "eagle3", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 2.0,
    }, "draft0.s0.l0.cache", "state_transitions", id="eagle3-draft-cache-write"),
    pytest.param("qwen3.6-27b", "prefill", {}, "s0.l0.g_cumsum_caller_copy", "published_exits", id="gdn-caller-output"),
))
def test_source_ledger_is_invariant_to_frontend_omission(model, phase, options, omitted, error):
    case = sdk.compose_case(model, "A5", options={"admission_mode": _PROBE, "layers": 2, **options})
    request = DECODE if phase == "decode" else StepRequest("prefill", admission_mode=_PROBE, tokens=32, scope="model")
    invocation = CanonicalOriginSpine(case).resolve_invocation(request)
    complete = invocation.program
    replica, nodes = complete.graph.nodes_by_rank[0]
    removed = {node.op_id: node for node in nodes if node.op_id.startswith(omitted)}
    assert removed
    if phase == "decode":
        assert any(node.semantic_kind == "cache_store" for node in removed.values())
    stripped = replace(
        complete.graph,
        nodes_by_rank=((replica, tuple(
            replace(
                node,
                data_deps=tuple(dep for dep in node.data_deps if dep not in removed),
                control_deps=tuple(dep for dep in node.control_deps if dep not in removed),
                input_producers=tuple(edge for edge in node.input_producers if edge[1] not in removed),
            )
            for node in nodes if node.op_id not in removed
        )),),
        state_effects=tuple(row for row in complete.graph.state_effects if row[0][1] not in removed),
        published_outputs=tuple(row for row in complete.graph.published_outputs if row[0][1] not in removed),
    )
    source_case = invocation.base.case
    source_context = replace(
        ObligationDerivationContext.from_runtime(source_case.runtime),
        folded_mqsmla=invocation.environment.feature_plan.fusions.mqsmla_dsl_544_320,
        sample_prefill_logits=True,
    )
    source_request = replace(
        invocation.base.request.step.value, requests=(),
        requests_by_replica=tuple(sorted(invocation.graphs.request_views.items())),
    )
    ledger = derive_source_ledger(
        source_case.model, invocation.environment.checkpoint_quant, source_context,
        source_request, replace(complete.ledger.boundary, commit_outputs=()),
    )
    assert ledger == complete.ledger
    with pytest.raises(ModelingError, match=f"^logical_obligation_bijection_mismatch:{error}$"):
        ir.admit_logical_graph(stripped, ledger, materialized_boundary=True)


@pytest.mark.parametrize(("model", "method", "layers", "prefill_kv_dtype"), (
    pytest.param("qwen3-8b", "eagle3", 2, "auto", id="qwen3-8b-eagle3-2"),
    pytest.param("deepseek-v3", "mtp", 4, "fp8", id="deepseek-v3-mtp-4"),
))
@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_speculative_cache_and_terminal_payload_are_admitted(model, method, layers, prefill_kv_dtype, phase):
    prefill = phase == "prefill"
    spine = CanonicalOriginSpine(sdk.compose_case(model, "a5", options={
        "admission_mode": _PROBE,
        "layers": layers, "spec_method": method, "kv_cache_dtype": prefill_kv_dtype if prefill else "auto",
        "mtp_proposal_tokens": 2, "mtp_acceptance_length": 2.0,
    }))
    request = StepRequest(phase, admission_mode=_PROBE, tokens=32 if prefill else 1, context=0 if prefill else 32,
                          scope="model", draft_prepare=prefill)
    invocation = spine.resolve_invocation(request)
    graph = invocation.logical_graph
    draft_ids = {node.op_id for _, nodes in graph.nodes_by_rank for node in nodes if node.role == "draft"}
    assert draft_ids
    assert any(key[1] in draft_ids for key, *_ in graph.state_effects)
    port = "draft_ready" if prefill else "proposals"
    assert any(key[1] in draft_ids and output_port == port
               for key, _, _, output_port, _ in graph.published_outputs)
    assert any(exit.exit_port.value == port for exit in invocation.program.ledger.published_exits)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert spine.evaluate(plan).summary.step_span_ns > 0


@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_scheduled_mtp_keeps_draft_cache_versions_and_output(phase):
    prefill = phase == "prefill"
    spine = CanonicalOriginSpine(sdk.compose_case("deepseek-v3", "A5", options={
        "admission_mode": _PROBE,
        "layers": 4, "spec_method": "mtp", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 2.0,
    }))
    view = RequestView.create("scheduled", 32 if prefill else 1, 0 if prefill else 32, True, phase,
                              draft_proposal_tokens=0 if prefill else 2)
    request = StepRequest(phase, admission_mode=_PROBE, tokens=view.q_len, context=view.context, scope="model", draft_prepare=prefill)
    program = spine.resolve_invocation(request, iterations=((0, IterationPlan((view,))),)).program
    effects = tuple((before, after) for key, _, _, _, _, before, after in program.graph.state_effects
                    if key[1].startswith("draft"))
    assert effects == ((0, 1), (1, 2))
    port = "draft_ready" if prefill else "proposals"
    assert any(row.exit_port.value == port for row in program.ledger.published_exits)


@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_gdn_dp4_admits_split_kv_and_caller_outputs(phase):
    spine = CanonicalOriginSpine(sdk.compose_case("qwen3.6-27b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 4, "dp": 4, "tp": 1, "num_devices": 4, "graph_capture_mode": "none",
    }))
    prefill = phase == "prefill"
    request = StepRequest(phase, admission_mode=_PROBE, tokens=32 if prefill else 1, context=0 if prefill else 32,
                          sequences=(2, 2, 2, 2), scope="model")
    invocation = spine.resolve_invocation(request)
    graph = invocation.logical_graph
    assert graph.parallel.dp == 4 and graph.parallel.tp == 1
    replicas = {replica for replica, nodes in graph.nodes_by_rank if nodes}
    assert {(key[0], plane) for key, _, plane, *_ in graph.state_effects if key[1].endswith(".kv_cache_ready")} == {
        (replica, plane) for replica in replicas for plane in ("kv_k", "kv_v")
    }
    assert {key[0] for key, _, _, port, _ in graph.published_outputs if port == "g_cumsum"} == (
        replicas if prefill else set()
    )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert spine.evaluate(plan).summary.step_span_ns > 0


@pytest.mark.parametrize("phase", ("decode", "prefill"))
@pytest.mark.parametrize("kv_dtype", ("auto", "fp8"))
def test_glm_flash_keypool_admits_pooled_index_and_tail(phase, kv_dtype):
    spine = CanonicalOriginSpine(sdk.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": 4, "tp": 1, "quant": "fp8", "kv_cache_dtype": kv_dtype,
    }))
    prefill = phase == "prefill"
    request = StepRequest(phase, admission_mode=_PROBE, tokens=256 if prefill else 1, context=0 if prefill else 512, scope="model")
    invocation = spine.resolve_invocation(request)
    owner = (0, "s0.l3.cann_keypool_cache_write")
    assert {plane for key, _, plane, *_ in invocation.logical_graph.state_effects if key == owner} == {
        "dsa_index", "conv",
    }
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()


def test_local_tp_logits_publishes_restored_vocab():
    spine = CanonicalOriginSpine(sdk.compose_case("qwen3-30b-a3b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 1, "dp": 4, "ep": 4, "graph_capture_mode": "none",
        "linear_sharding": LinearShardingPlan((("logits", 4),)),
    }))
    invocation = spine.resolve_invocation(replace(DECODE, sequences=(1, 1, 1, 1)))
    graph = invocation.logical_graph
    assert {(key, port, shape) for key, _, _, port, shape in graph.published_outputs} == {
        ((replica, "logits"), "logits", (1, spine.case.model.vocab_size)) for replica in range(4)
    }
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()


def test_ce2b_physical_validation_rejects_same_dtype_swap_and_dead_occurrence(qwen):
    from mindie_agent.sim.ir.physical_plan import executable_port_bindings

    _, _, plan = qwen
    rank, kernels = plan.kernels_by_rank[0]
    cache = next(op for op in kernels if op.family == "cache_store")
    key, value = (next(port for port in cache.input_ports if port.port_name == name)
                  for name in ("key_cache", "value_cache"))
    assert key.dtype == value.dtype and key.producer_op_id != value.producer_op_id
    sources = {key.port_name: value, value.port_name: key}
    swapped = replace(cache, input_ports=tuple(
        replace(port, producer_op_id=peer.producer_op_id, producer_port_name=peer.producer_port_name)
        if (peer := sources.get(port.port_name)) is not None else port for port in cache.input_ports
    ))
    mutated = tuple(swapped if op is cache else op for op in kernels)
    dead = replace(cache, occurrence_key=(*cache.occurrence_key[:-1], "unused_cache_store"))
    plan.validate_executable_abis()
    envelope = plan.execution_envelope.value
    for rows, error, message in (
        (mutated, ModelingError, "cache_port_role_mismatch"),
        ((*kernels, dead), ir.DeadObligationNodeError, "unused_cache_store"),
    ):
        tampered = replace(plan, kernels_by_rank=((rank, rows), *plan.kernels_by_rank[1:]))
        forged = envelope.with_port_bindings(plan.logical_graph_sha256, executable_port_bindings(tampered.kernels_by_rank))
        cleared = replace(envelope, logical_admission_sha256="", admitted_occurrences=())
        for modified, rejection, detail in (
            (tampered, error, message),
            (replace(tampered, execution_envelope=Slot.of(forged)), error, message),
            (replace(tampered, execution_envelope=Slot.of(cleared)), ModelingError, "missing_admission_witness"),
        ):
            with pytest.raises(rejection, match=detail):
                modified.validate_executable_abis()
            with pytest.raises(rejection, match=detail):
                evaluate_physical_plan(modified)
    extended = replace(plan, kernels_by_rank=((rank, (*kernels, dead)), *plan.kernels_by_rank[1:]))
    roots = (*envelope.logical_roots, (rank, dead.occurrence_key[-1]))
    forged_roots = replace(envelope, logical_roots=roots).with_port_bindings(
        plan.logical_graph_sha256, executable_port_bindings(extended.kernels_by_rank),
    )
    extended = replace(extended, execution_envelope=Slot.of(forged_roots))
    with pytest.raises(ModelingError, match="physical_plan_invalid_logical_root_commitment"):
        extended.validate_executable_abis()
    with pytest.raises(ModelingError, match="physical_plan_invalid_logical_root_commitment"):
        evaluate_physical_plan(extended)


def global_bound_examples():
    program = ResourceChoiceProgram(1, (0,), (((10,), (6,)),))
    logical_sha = ir.canonical_sha256(("mandatory-task:0",))
    obligations = ("mandatory-task:0",)
    covered = _FeasibleSpaceProgram(
        program.num_resources, program.global_work, program.site_modes, logical_sha, obligations, 6,
        ir.canonical_sha256((logical_sha, obligations, 6, _resource_relaxation_digest(program))),
    )
    dag = EventDagSpec((0,), ())
    optional = EventDagSpec((0, 1000), (DagEdge(0, 1, 0),))
    return program, covered, dag, optional


def assert_global_bound_contracts():
    full, covered, dag, optional = global_bound_examples()
    local, _ = solve_dual_lower_bound(covered, optional, bound_scope="current_op")
    assert local.fixed_plan_bound.value.l_fixed_plan_ns == 1000
    assert not hasattr(local.fixed_plan_bound.value, "l_global_ns")
    assert local.l_global_ns == 0 and not local.global_bound.present
    assert not check_optimality_certificate(covered, optional, replace(local, bound_scope="global_pre_lowering"))
    uncovered, _ = solve_dual_lower_bound(full, optional, bound_scope="global_pre_lowering")
    assert not uncovered.global_bound.present and uncovered.l_global_ns == 0
    global_cert, _ = solve_dual_lower_bound(covered, dag, bound_scope="global_pre_lowering")
    optional_cert, _ = solve_dual_lower_bound(covered, optional, bound_scope="global_pre_lowering")
    bound = global_cert.global_bound.value
    assert isinstance(bound, GlobalSpaceLowerBound)
    assert bound.l_global_ns == bound.l_star_lean_ns == global_cert.l_global_ns == 6
    assert bound.term_witnesses == (FeasibleSpaceCoverageWitness(("mandatory-task:0",), 6),)
    assert optional_cert.global_bound == global_cert.global_bound
    assert check_optimality_certificate(covered, dag, global_cert)
    assert check_optimality_certificate(covered, optional, optional_cert)
    assert not check_optimality_certificate(covered, optional, replace(optional_cert, l_global_ns=1000))
    return bound.l_global_ns


def test_ce3a_ce3b_only_covered_mandatory_work_can_raise_global_bound():
    assert_global_bound_contracts()


def test_ce6_sector_coverage_and_total_comparison():
    overlap = SectorCoverage(intervals=((0, 64), (32, 96)))
    merged = SectorCoverage(intervals=((0, 96),))
    assert overlap == merged and overlap.measure_bytes() == merged.measure_bytes() == 96
    assert not [
        violation for path in (ROOT / "mindie_agent/sim").rglob("*.py")
        for violation in check_source(path.relative_to(ROOT).as_posix(), ast.parse(path.read_bytes()))
        if violation.rule == TOTAL_CMP
    ]


def assert_surface_rejects_tampering(spine, plan, request):
    faster = spine.evaluate(plan, request.scope)
    kernel = plan.kernels_by_rank[0][1][0]
    program = spine.lower_kernel(kernel, plan.hardware_env).source
    delayed = replace(program, floor=replace(program.floor, minimum_ms=2 * faster.summary.step_span_us / 1000))
    slow_plan = replace(plan, sealed_leaf_programs=((kernel.occurrence_key, delayed),))
    slower = spine.evaluate(slow_plan, request.scope)
    assert slower.summary.step_span_ns > faster.summary.step_span_ns > 0
    bundle = _project_sealed_winner(faster, plan, request)
    bundle = replace(bundle, evaluated_origins=(slower, faster))
    kpis = bundle.kpi_receipt.value
    forged = (
        (replace(bundle, kpi_receipt=Slot.of(replace(
            kpis, goodput_cluster_tps=Metric.present(kpis.goodput_cluster_tps.value + 1),
        ))), "goodput_cluster_tps"),
        (replace(bundle, throughput_per_die_tokens_per_s=bundle.throughput_per_die_tokens_per_s + 1),
         "throughput_per_die_tokens_per_s"),
        (replace(bundle, winner_origin_sha256=slower.receipt_sha256), "winner_origin_sha256"),
        (replace(bundle, origin_receipt_sha256=slower.receipt_sha256, winner_origin_sha256=slower.receipt_sha256),
         "origin_receipt_sha256"),
    )
    assert build_export_bundle(bundle) is bundle
    populate_summary_sheet(Worksheet("Summary"), bundle)
    for wrong, field in forged:
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            build_export_bundle(wrong)
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            populate_summary_sheet(Worksheet("Summary"), wrong)
    return faster, slower


def test_ce7a_ce7b_public_report_and_xlsx_reject_tampering(qwen):
    spine, _, plan = qwen
    assert_surface_rejects_tampering(spine, plan, DECODE)


def assert_single_receipt_static():
    paths = (
        "mindie_agent/sim/rewrite/oracle.py", "mindie_agent/sim/optimization/ladder.py",
        "mindie_agent/sim/public/sdk.py", "mindie_agent/sim/cli/commands.py",
    )
    for path in paths:
        assert not [
            item for item in check_source(path, ast.parse((ROOT / path).read_bytes()))
            if item.rule == SINGLE_RECEIPT
        ]


def test_ce8_finalize_ladder_sdk_and_cli_publish_canonical_evidence(qwen, tmp_path, capsys):
    spine, _, _ = qwen
    case = spine.case
    dossier = prepare_scenario(ScenarioRequest(case, DECODE))
    finalized = finalize_plan(dossier.handle, dossier.mainline_plan)
    direct = solve_five_level_ladder(case, DECODE, max_trials=0)
    sdk_report = sdk.optimize_ladder(case, DECODE, max_trials=0)
    evidence = finalized.step_eval.evaluated_origin
    assert isinstance(evidence, EvaluatedOriginReceipt)
    assert finalized.wall_ns == evidence.summary.step_span_ns
    for result in (finalized.step_eval, direct.mainline_eval, sdk_report.mainline_eval):
        assert result.evaluated_origin.receipt_sha256 == evidence.receipt_sha256
        assert result.graph_id == result.physical_plan.physical_plan_sha256 == evidence.physical_plan_sha256
    path = tmp_path / "case.json"
    path.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    assert main(["sim", "optimize", str(path), "--phase", "decode", "--tokens", "1",
                 "--context", str(DECODE.context), "--max-trials", "0", "--force-local",
                 "--admission-mode", _PROBE.value]) == 0
    wire = json.loads(capsys.readouterr().out)
    assert wire["mainline_eval"]["graph_id"] == evidence.physical_plan_sha256
    assert wire["dual_track_bounds"]["t_sim_ns"] == evidence.summary.step_span_ns
    assert_single_receipt_static()


CONFIG_KEYS = tuple(map(str, sorted(CONFIG_DIR.glob("*.json"))))
ADMISSION_KEYS = tuple(dict.fromkeys((*BUILTIN_MODEL_KEYS, *CATALOG_MODEL_KEYS, *CONFIG_KEYS)))


def test_admission_inventory_is_61_builtin_57_catalog_51_configs():
    assert len(set(BUILTIN_MODEL_KEYS)) == 61
    assert len(set(CATALOG_MODEL_KEYS)) == 57
    assert len(set(CONFIG_KEYS)) == 51
    assert set(CATALOG_MODEL_KEYS) <= set(BUILTIN_MODEL_KEYS)


@pytest.mark.parametrize("key", ADMISSION_KEYS, ids=lambda key: Path(key).name)
def test_every_model_derives_a_ledger_and_admits(key):
    model = load_model(key)
    diffusion = entry_value(model.metadata, "dit_config").present
    options = {"layers": 1, "tp": 1, "quant": "bf16", "language_model_only": True, "admission_mode": _PROBE}
    if not diffusion:
        options["runtime_stack"] = "vllm_ascend"
    if model.is_standalone_draft:
        with pytest.raises(ModelingError, match="model_standalone_draft_unsupported"):
            sdk.compose_case(key, "A5", options=options)
        return
    catalog_key = Path(key).name.removesuffix(".json")
    if catalog_key in {
        "bailing-v3", "qwen3-vl-8b", "step-3.5-flash", "step-3.7-flash",
    }:
        reason = "model_shipping_architecture_unmerged" if catalog_key == "bailing-v3" else "model_coverage_incomplete"
        with pytest.raises(ModelingError, match=reason):
            sdk.compose_case(key, "A5", options=options)
        options["runtime_stack"] = "ideal-target"
    case = sdk.compose_case(key, "A5", options=options)
    request = StepRequest("denoise_step", admission_mode=_PROBE, tokens=1, scope="model") if diffusion else DECODE
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(request)
    program = invocation.program
    assert isinstance(program, ir.VerifiedLogicalProgram)
    ledger = program.ledger
    context = ir.StepBoundary(request.phase, request.tokens, request.context, 1, request.scope)
    assert isinstance(ledger, ir.SourceObligationLedger)
    assert ledger.entries and ledger.input_bindings and ledger.published_exits
    assert len(ledger.canonical_sha256) == len(program.witness_sha256) == 64
    assert ledger.boundary == context or ledger.formal_boundary.present
    independently_derived = derive_source_ledger(
        invocation.base.case.model, invocation.environment.checkpoint_quant, case.runtime.parallel, request, context,
    )
    assert independently_derived.entries
    assert ir.admit_logical_graph(program.graph, ledger, materialized_boundary=True) == program
