# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for canonical environment bindings and SLA sizing."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent import sim
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import (
    compile_iteration_step,
    compile_logical_step,
    evaluate_compiled_step,
)
from mindie_agent.sim.hub.lowering import (
    compile_logical_program,
    logical_program_nodes,
    project_logical_nodes,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.conservation import (
    PublishedExitObligation,
    StepBoundary,
    VerifiedLogicalProgram,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import KvPortGeometry, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    ParallelSpec,
    SimulationSpec,
)
from tests.sim.hub._fixtures import (
    compile_hub_step,
)
from tests.sim.hub._fixtures import (
    compose_hub_case as compose_case,
)
from tests.sim.hub._fixtures import (
    evaluate_hub_step as evaluate_step,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_E2E_LAYERS = 2
_E2E_CONTEXT = 16
_SPINE_LOC_BUDGET = 3389
_FORBIDDEN_LEGACY_SPINE_IMPORTS = frozenset({
    "SourceAttentionGraphBuilder",
    "bind_iteration_cache_pool",
    "apply_release_track_isolation",
    "apply_resource_fusion",
})
_REQUIRED_NATIVE_SSA_IMPORTS = frozenset({
    "compile_logical_program",
    "logical_program_nodes",
})

pytestmark = pytest.mark.tier0

_DECODE = StepRequest(admission_mode=_PROBE, phase="decode", tokens=1, context=16, sequences=1, scope="model")


def test_calibration_bundle_is_admitted_for_full_case(tmp_path: Path) -> None:
    case = parse_case(compose_case("qwen3-32b", "a3", admission_mode=_PROBE, tp=1, layers=8))
    manifest = {
        "schema_version": "mindie-calibration-bundle/2",
        "target_stack": {
            "sku": case.machine.sku, "soc_arch": case.machine.arch_family,
            "driver_version": "26.2.rc1", "cann_version": "26.2.rc1",
        },
        "artifacts": [],
    }
    digest = canonical_bundle_sha256(manifest)
    bundle = tmp_path / "calibration_bundle.v2.json"
    bundle.write_text(json.dumps({**manifest, "bundle_sha256": digest}), encoding="utf-8")

    spine = CanonicalOriginSpine(case, calibration_bundle=Slot.of(bundle))
    environment = spine.resolve_environment(_DECODE)
    invocation = spine.resolve_invocation(_DECODE, environment=environment)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    evaluated = spine.evaluate(plan)
    for hardware in (environment.hardware, plan.hardware_env, evaluated.hardware_env):
        receipt = hardware.calibration_receipt.value
        assert receipt.bundle_admitted and receipt.bundle_sha256 == digest
    assert spine.measure_step_span_ms(_DECODE) > 0
    assert not hasattr(spine, "_repeat_samples")


@pytest.mark.parametrize(("dtype", "block_size", "expected"), [
    ("bf16", None, 128),
    ("bf16", 16, 16),
    ("bf16", 256, 256),
    ("mxfp8", None, 512),
    ("mxfp8", 64, 64),
    ("mxfp8", 128, 128),
])
def test_cache_abi_uses_runtime_block_size_or_format_default(
    dtype: str, block_size: int | None, expected: int,
) -> None:
    case = parse_case(compose_case(
        "qwen3-32b", "a5", admission_mode=_PROBE, tp=1, layers=1, kv_cache_dtype=dtype, block_size=block_size,
    ))
    environment = CanonicalOriginSpine(case).resolve_environment(_DECODE)
    cache = environment.checkpoint_quant.cache_state_abi
    assert cache.main_kv_dtype == dtype
    assert cache.kv_block_size_tokens == expected


def test_top_level_sla_sizing_uses_canonical_step_evaluation() -> None:
    case = parse_case(compose_case(
        "qwen3-32b", "a3", admission_mode=_PROBE, tp=1, layers=1, prompt_tokens=16, output_tokens=2,
    ))
    step = evaluate_step(case, _DECODE)
    assert sim.solve_sla_sizing is CanonicalOriginSpine.solve_sla_sizing
    report = CanonicalOriginSpine.solve_sla_sizing(
        case, admission_mode=_PROBE, sla_ms=2 * step.step_time_ms, context=_DECODE.context, max_sequences_per_dp=1,
        output_budget=0, sensitivity="baseline", fast_span_probes=False,
    )
    scenario, = report["scenarios"]
    assert sim.solve_hardware_sla_throughput is sim.solve_sla_sizing
    assert scenario["scenario_id"] == "baseline"
    assert scenario["b_feasible"] == 1
    assert scenario["step_ms_feasible"] == pytest.approx(step.step_time_ms)


def test_native_ssa_admit_and_compile_logical_program_without_opspec() -> None:
    case = parse_case(compose_case("qwen3-32b", "a3", admission_mode=_PROBE, tp=1, layers=1))
    spine = CanonicalOriginSpine(case)
    # The workload is body-scoped. The ledger below selects the two-node subgraph.
    request = StepRequest(admission_mode=_PROBE, phase="decode", tokens=1, context=16, sequences=1, scope="body")
    environment = spine.resolve_environment(request)
    hidden = case.model.hidden_size
    row_bytes = hidden * 2
    tensor_a = TensorSpec("x1", (1, hidden), DTypeCode.BF16, row_bytes)
    tensor_b = TensorSpec("x2", (1, hidden), DTypeCode.BF16, row_bytes)
    added = TensorSpec("output", (1, hidden), DTypeCode.BF16, row_bytes)
    normed = TensorSpec("output", (1, hidden), DTypeCode.BF16, row_bytes)
    add_node = LogicalOpNode(
        "s0.l0.native_add", "add", 0, "decode", (tensor_a, tensor_b), (added,),
        (), (), "add",
    )
    norm_node = LogicalOpNode(
        "s0.l0.native_norm", "rmsnorm", 0, "decode", (added,), (normed,),
        ("s0.l0.native_add",), (), "rmsnorm",
        input_producers=((0, "s0.l0.native_add", "output"),),
        is_component_exit=True,
    )
    exit_obligation = PublishedExitObligation(
        NodeId("replica0.native_norm.exit"), PortName("output"), DTypeCode.BF16, (1, hidden),
    )
    ledger = replace(
        derive_source_obligation_ledger(
            case.model.name, StepBoundary("decode", 1, 16, 1, "subgraph"), (),
        ),
        published_exits=(exit_obligation,),
    )
    program = spine.admit_logical_nodes(
        request, ((0, (add_node, norm_node)),), environment=environment, ledger=Slot.of(ledger),
        published_outputs=(((0, "s0.l0.native_norm"), "output", "replica0.native_norm.exit", "output", (1, hidden)),),
    )
    assert isinstance(program, VerifiedLogicalProgram)
    assert tuple(node.op_id for node in program.graph.nodes_by_rank[0][1]) == (
        "s0.l0.native_add", "s0.l0.native_norm",
    )
    plan = spine.compile_logical_program(program, environment=environment, request=request)
    assert plan.logical_graph_sha256 == program.graph.logical_graph_sha256
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    evaluated = spine.evaluate(plan)
    assert evaluated.summary.step_span_ns > 0
    assert callable(compile_logical_program)
    assert logical_program_nodes(((0, (add_node, norm_node)),)) == ((0, (add_node, norm_node)),)


def test_logical_nodes_derive_closed_enums_and_project_thirteen_ssa_fields() -> None:
    cache = CacheDtypeBinding(
        DTypeCode.BF16, EMPTY_SLOT, Slot.of(DTypeCode.BF16), DTypeCode.FP32, DTypeCode.BF16, False, "PA_BSND", "none",
    )
    t16 = TensorSpec("x", (1, 16), DTypeCode.BF16, 32)
    t1 = TensorSpec("x", (1,), DTypeCode.BF16, 2)
    member = LogicalOpNode(
        op_id="s0.l0.member_add", semantic_kind="add", layer_idx=0, role="decode",
        logical_inputs=(t16,), logical_outputs=(t16,), data_deps=(), control_deps=(), quant_role="add",
        stage=0, requests=("req0",), stream="aux", source_boundary="kernel",
    )
    kv_key = LogicalOpNode(
        op_id="s0.l0.cache_key", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(t16,), logical_outputs=(t16,), data_deps=(), control_deps=(), quant_role="cache_store",
        stage=0, requests=("req0",), stream="main", source_boundary="call",
        ports=OpPortContract(kv_ports=(KvPortGeometry(PortName("key"), 1, 16, DTypeCode.BF16),)),
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("gqa"))),
        contraction_members=(member,),
        speculative_role=Slot.of("target_verify"),
        kv_pointwise_kind=Slot.of("cast_int8"),
    )
    kv_ready = LogicalOpNode(
        op_id="s0.l0.kv_cache_ready", semantic_kind="barrier", layer_idx=0, role="decode",
        logical_inputs=(t1,), logical_outputs=(t1,), data_deps=("s0.l0.cache_key",), control_deps=(), quant_role="barrier",
        stage=0, requests=("req0",),
        logical_attrs=LogicalOpAttributes(barrier_role=Slot.of("kv_cache_ready")),
    )
    conv_pool = LogicalOpNode(
        op_id="s0.l0.pool_conv", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(t16,), logical_outputs=(t16,), data_deps=(), control_deps=(), quant_role="elementwise",
        stage=0, requests=("req0",),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(kernel=Slot.of(SymbolName("_pool_kernel"))),
            pointwise=OpPointwiseContract(norm_type=Slot.of("rmsnorm"), gate_present=Slot.of(True)),
            kernels=Slot.of(KernelExecutionDeclarations()),
        ),
    )
    projected = tuple(project_logical_nodes((kv_key, kv_ready, conv_pool), "decode", cache))
    key_node, ready_node, pool_node = projected
    assert "source_recipe" not in type(key_node.logical_attrs).__slots__
    assert key_node.logical_attrs.cache_store_kind == Slot.of("gqa_key")
    assert key_node.stage == 0
    assert key_node.requests == ("req0",)
    assert key_node.stream == "main"
    assert key_node.source_boundary == "call"
    assert key_node.speculative_role == Slot.of("target_verify")
    assert key_node.kv_pointwise_kind == Slot.of("cast_int8")
    assert len(key_node.contraction_members) == 1
    assert isinstance(key_node.contraction_members[0], LogicalOpNode)
    assert key_node.contraction_members[0].op_id == "s0.l0.member_add"
    assert "source_recipe" not in type(ready_node.logical_attrs).__slots__
    assert ready_node.logical_attrs.barrier_role == Slot.of("kv_cache_ready")
    assert "source_recipe" not in type(pool_node.logical_attrs).__slots__
    assert pool_node.logical_attrs.state_obligation_planes == ("conv",)
    assert pool_node.semantic_kind == "gated_rmsnorm"


def test_frontend_program_logical_to_spine_native_ssa_e2e() -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=ParallelSpec(tp=1),
        expert=ExpertOverrides(layers=_E2E_LAYERS),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=_E2E_CONTEXT))
    compiled = compile_logical_step(step)
    verified = compiled.verified_program
    assert isinstance(verified, VerifiedLogicalProgram)
    assert verified.graph.logical_graph_sha256
    plan = compiled.physical_plan
    # Stage 2B resolves primitive ABIs at lowering. Require a bound launch
    # for each executable source in this unfused model, scoped by rank.
    for rank, nodes in verified.graph.nodes_by_rank:
        kernels = dict(plan.kernels_by_rank)[rank]
        assert all(k.abi_binding.abi_id and k.abi_binding.implementation_id for k in kernels)
        assert {n.op_id for n in nodes} == {src for k in kernels for src in k.source_logical_ids}
    assert plan.logical_graph_sha256 == verified.graph.logical_graph_sha256
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean

    evaluated = evaluate_compiled_step(compiled).evaluated_origin.value
    assert evaluated.summary.step_span_ns > 0

    views = (RequestView(request_id="ssa0", phase="decode", q_len=1, context=_E2E_CONTEXT, samples=True),)
    iter_compiled = compile_iteration_step(step, {0: IterationPlan(requests=views)})
    iter_evaluated = evaluate_compiled_step(iter_compiled).evaluated_origin.value
    assert iter_evaluated.summary.step_span_ns == evaluated.summary.step_span_ns


def test_resolve_invocation_single_replica_iteration_ssa_parity_kda() -> None:
    case = compose_case("glm-5.3-flash", "a3", admission_mode=_PROBE, tp=1, layers=_E2E_LAYERS)
    request = StepRequest(admission_mode=_PROBE, phase="decode", tokens=1, context=_E2E_CONTEXT, sequences=1, scope="model")
    spine, _, _, step_plan = compile_hub_step(case, request)
    step_plan.validate_executable_abis()
    assert step_plan.verify_work_conservation().value.is_clean
    step_receipt = spine.evaluate(step_plan)
    assert step_receipt.summary.step_span_ns > 0


def test_hub_spine_ssa_purity_and_no_legacy_recipe_reads() -> None:
    spine_path = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "hub" / "spine.py"
    source = spine_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(spine_path))
    recipe_reads = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "recipe"
    ]
    assert recipe_reads == []
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names
    }
    assert imported.isdisjoint(_FORBIDDEN_LEGACY_SPINE_IMPORTS)
    assert imported >= _REQUIRED_NATIVE_SSA_IMPORTS
    # Charge the implementation budget to executable source, independent of
    # multiline import formatting and documentation of the typed contracts.
    declarations = {
        line for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        )
        for line in range(node.lineno, (node.end_lineno or node.lineno) + 1)
    }
    implementation = [
        line for number, line in enumerate(source.splitlines(), 1)
        if number not in declarations and line.strip() and not line.lstrip().startswith("#")
    ]
    assert len(implementation) <= _SPINE_LOC_BUDGET
