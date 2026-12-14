# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections.abc import Mapping
from dataclasses import replace
from pickle import dumps, loads
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.xlsx_summary import populate_summary_sheet
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import (
    compile_origin_step,
    evaluate_origin_step,
    project_origin_step,
)
from mindie_agent.sim.public.origin import OriginStepEvaluation, finalize_evaluation
from mindie_agent.sim.public.reporting import (
    TamperedSurfaceProjectionError,
    _attach_serving_plan,
    project_surface_metrics,
    verify_surface_projection,
)
from mindie_agent.sim.schema.report import ServingPlanReceipt
from mindie_agent.sim.schema.step import NS_PER_MS, ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.fixture(scope="module")
def evaluated_steps() -> tuple[OriginStepEvaluation, OriginStepEvaluation]:
    case = parse_case(api.compose_case("qwen3-8b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1}))
    request = StepRequest("decode", admission_mode=_PROBE, context=32, scope="model")
    spine, environment, _, plan = compile_origin_step(case, request)
    fast = evaluate_origin_step(spine, plan, request, ReplayOptions())
    kernel = plan.kernels_by_rank[0][1][0]
    source = spine.lower_kernel(kernel, plan.hardware_env).source
    delayed = replace(source, floor=replace(source.floor, minimum_ms=2 * fast.summary.step_span_ns / NS_PER_MS))
    slow_plan = replace(plan, sealed_leaf_programs=((kernel.occurrence_key, delayed),))
    slow = evaluate_origin_step(spine, slow_plan, request, ReplayOptions())
    assert fast.summary.step_span_ns < slow.summary.step_span_ns
    table = spine.primitive_table.value if spine.primitive_table.present else None
    return (
        project_origin_step(case, request, environment, plan, fast, rewritten=plan, primitive_table=table),
        project_origin_step(case, request, environment, slow_plan, slow, rewritten=slow_plan, primitive_table=table),
    )


def test_surface_rejects_slower_winner_and_altered_goodput(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    receipts = slow.evaluated_origin, fast.evaluated_origin
    metrics = project_surface_metrics(receipts)
    assert metrics == project_surface_metrics(receipts[::-1])
    assert metrics.winner_origin_sha256 == fast.evaluated_origin.receipt_sha256
    assert metrics.step_ms == fast.span_ms
    with pytest.raises(TamperedSurfaceProjectionError, match="winner_origin_sha256"):
        verify_surface_projection(receipts, {"winner_origin_sha256": slow.evaluated_origin.receipt_sha256})
    slow_bundle = api.build_export_bundle(finalize_evaluation(slow.effective_case.value, step_eval=slow))
    plan = ServingPlanReceipt(
        slow.evaluated_origin.receipt_sha256, fast.evaluated_origin.receipt_sha256,
        slow.evaluated_origin.resolved_deployment_sha256, slow.evaluated_origin.workload_binding_sha256,
        slow_bundle.representative_detail_ref.value, slow_bundle.kpi_receipt.value, "mindie sim solve",
    )
    with pytest.raises(TamperedSurfaceProjectionError):
        _attach_serving_plan(slow_bundle, plan, receipts=receipts)

    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    tampered = replace(bundle, kpi_receipt=type(bundle.kpi_receipt).of(
        replace(bundle.kpi_receipt.value, goodput_cluster_tps=Metric.present(3.0)),
    ))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_cluster_tps"):
        populate_summary_sheet(Worksheet("Summary"), tampered)


def test_origin_equality_and_pickle_include_ir(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    assert loads(dumps(fast)) == fast
    first = fast.operators[0]
    assert loads(dumps(first)) == first
    assert replace(fast, physical_plan=slow.physical_plan) != fast
    assert replace(fast, evaluated_origin=slow.evaluated_origin) != fast


def test_surface_rejects_altered_used_die_goodput_and_tpot(evaluated_steps) -> None:
    fast, _ = evaluated_steps
    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    receipts = bundle.evaluated_origins
    kpis = bundle.kpi_receipt.value
    goodput = kpis.goodput_tps_per_used_die.value
    tpot = fast.evaluated_origin.summary.tpot_ms.value
    verify_surface_projection(receipts, {"goodput_tps_per_used_die": goodput, "tpot_p95_ms": tpot})
    for field, value in (("goodput_tps_per_used_die", goodput), ("tpot_p95_ms", tpot)):
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            verify_surface_projection(receipts, {field: value + 1})
    plan = ServingPlanReceipt(
        fast.evaluated_origin.receipt_sha256, "", bundle.resolved_deployment_sha256, bundle.workload_binding_sha256,
        bundle.representative_detail_ref.value, kpis, "mindie sim solve",
    )
    forged_kpis = replace(kpis, goodput_tps_per_used_die=Metric.present(goodput + 1))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_tps_per_used_die"):
        verify_surface_projection(receipts, replace(plan, kpi_receipt=forged_kpis))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_tps_per_used_die"):
        api.build_export_bundle(replace(bundle, kpi_receipt=Slot.of(forged_kpis)))


def test_surface_rejects_altered_prefill_ttft() -> None:
    case = parse_case(api.compose_case("qwen3-8b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1}))
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=32, scope="model")
    spine, environment, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    step = project_origin_step(case, request, environment, plan, receipt, rewritten=plan,
                               primitive_table=spine.primitive_table.value_or(None))
    bundle = api.build_export_bundle(finalize_evaluation(case, step_eval=step))
    ttft = receipt.summary.ttft_ms.value
    kpis = replace(bundle.kpi_receipt.value, ttft_p95_ms=Metric.present(ttft))
    verified = replace(bundle, kpi_receipt=Slot.of(kpis))
    assert api.build_export_bundle(verified) is verified
    serving_plan = ServingPlanReceipt(
        receipt.receipt_sha256, "", bundle.resolved_deployment_sha256, bundle.workload_binding_sha256,
        bundle.representative_detail_ref.value, kpis, "mindie sim solve",
    )
    assert _attach_serving_plan(verified, serving_plan) is verified
    forged_kpis = replace(kpis, ttft_p95_ms=Metric.present(ttft + 1))
    with pytest.raises(TamperedSurfaceProjectionError, match="ttft_p95_ms"):
        _attach_serving_plan(verified, replace(serving_plan, kpi_receipt=forged_kpis))
    tampered = replace(verified, kpi_receipt=Slot.of(forged_kpis))
    with pytest.raises(TamperedSurfaceProjectionError, match="ttft_p95_ms"):
        populate_summary_sheet(Worksheet("Summary"), tampered)


@pytest.mark.parametrize("claim", (
    {"goodput_cluster_tps": 10.0}, {"throughput_per_die_tokens_per_s": 10.0},
    {"step_ms": 10.0}, {"serving_output_tps_per_die": 10.0}, {"winner_origin_sha256": "forged"},
))
def test_surface_claims_require_verified_receipts(claim) -> None:
    with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
        verify_surface_projection((), claim)


def test_report_workbook_and_serving_plan_require_referenced_receipts(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    stripped = replace(bundle, evaluated_origins=())
    winner = fast.evaluated_origin
    plan = ServingPlanReceipt(
        winner.receipt_sha256, "", winner.resolved_deployment_sha256, winner.workload_binding_sha256,
        bundle.representative_detail_ref.value, bundle.kpi_receipt.value, "mindie sim solve",
    )
    for receipts in ((), (slow.evaluated_origin,)):
        with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
            verify_surface_projection(receipts, plan)
    for publish in (api.build_export_bundle, lambda value: populate_summary_sheet(Worksheet("Summary"), value),
                    lambda value: _attach_serving_plan(value, plan)):
        with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
            publish(stripped)


_TestBindingState = Literal[
    "bound_measured",
    "bound_implementation",
    "unbound_formula_projection",
    "unqualified_observation",
]


def _sample_logical_matmul(
    op_id: str,
    *,
    role: StepPhase | Literal["draft", "verify"] = "decode",
    semantic_kind: KernelFamily = "gemm",
    data_deps: tuple[str, ...] = (),
    control_deps: tuple[str, ...] = (),
    binding_state: _TestBindingState | None = None,
    kernel: str = "",
    implementation: str = "",
) -> LogicalOpNode:
    from mindie_agent.sim.ir.bindings import DTypeCode, SymbolName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT

    lowering = OpLoweringContract(
        kernel=Slot.of(SymbolName(kernel)) if kernel else EMPTY_SLOT,
        implementation=Slot.of(implementation) if implementation else EMPTY_SLOT,
        binding_state=Slot.of(binding_state) if binding_state is not None else EMPTY_SLOT,
        resource_work=Slot.of(ResourceWorkTerms(
            aic_flops=(("bf16", 2.0e9),),
            hbm_read_bytes=1.0e6,
            hbm_write_bytes=5.0e5,
            mte2_aiv_bytes=1.0e6,
            mte3_bytes=5.0e5,
        )),
    )
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=semantic_kind,
        layer_idx=0,
        role=role,
        logical_inputs=(
            TensorSpec("x", (64, 128), DTypeCode.BF16, 64 * 128 * 2),
            TensorSpec("w", (128, 256), DTypeCode.BF16, 128 * 256 * 2),
        ),
        logical_outputs=(TensorSpec("y", (64, 256), DTypeCode.BF16, 64 * 256 * 2),),
        data_deps=data_deps,
        control_deps=control_deps,
        quant_role="linear",
        quant=OpQuantContract(
            input_dtype=Slot.of(DTypeCode.BF16),
            weight_dtype=Slot.of(DTypeCode.BF16),
            output_dtype=Slot.of(DTypeCode.BF16),
        ),
        execution=OpExecutionContract(lowering=lowering),
    )


def test_b4_public_api_support_and_operator_replay_ssa(
    evaluated_steps: tuple[OriginStepEvaluation, OriginStepEvaluation],
) -> None:
    from mindie_agent.sim.ir.bindings import SymbolName
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
    from mindie_agent.sim.public.api_support import (
        _build_value,
        _op_sequence,
        _ops,
        _replay_record,
        _structure_wire_node,
    )
    from mindie_agent.sim.public.operator_replay import (
        _is_fused_megamoe_node,
        _node_program_label,
        _uses_leaf_program_node,
    )

    denoise_mul = _sample_logical_matmul("dn_mul", role="denoise", semantic_kind="mul")
    prefill_mul = _sample_logical_matmul("pf_mul", role="prefill", semantic_kind="mul")
    assert _structure_wire_node(denoise_mul).semantic_kind == "elementwise"
    assert _structure_wire_node(prefill_mul).semantic_kind == "mul"
    assert _op_sequence(denoise_mul) == (denoise_mul,)
    assert _ops(denoise_mul) == (denoise_mul,)
    assert _build_value(denoise_mul) == (denoise_mul, {})
    replay_rec = _replay_record(denoise_mul)
    assert isinstance(replay_rec, dict)
    assert replay_rec["op_id"] == "dn_mul"

    from mindie_agent.sim.ir.physical_plan import FUSED_MOE_IMPLEMENTATIONS

    mega_node = replace(
        denoise_mul,
        op_id="moe_fused",
        semantic_kind="megamoe",
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("MegaMoe")))),
    )
    assert _is_fused_megamoe_node(mega_node)
    assert _uses_leaf_program_node(mega_node)
    assert _node_program_label(mega_node) == "MegaMoe"
    fused_impl = sorted(FUSED_MOE_IMPLEMENTATIONS)[0]
    mega_impl = replace(
        denoise_mul,
        op_id="mega_impl",
        semantic_kind="grouped_gemm",
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of(fused_impl))),
    )
    assert _is_fused_megamoe_node(mega_impl)
    assert _uses_leaf_program_node(mega_impl)
    fast, _ = evaluated_steps
    phys_op = fast.physical_plan.kernels_by_rank[0][1][0]
    assert _is_fused_megamoe_node(replace(phys_op, family="megamoe"))


def test_b4_public_reporting_fusion_replaced_ids_ssa(
    evaluated_steps: tuple[OriginStepEvaluation, OriginStepEvaluation],
) -> None:
    from mindie_agent.sim.ir.op_execution_contracts import (
        FusionBoundaryDeclaration,
        OpFusionContract,
    )
    from mindie_agent.sim.public.reporting import _fusion_replaced_ids

    both = replace(
        _sample_logical_matmul("fused_op"),
        execution=OpExecutionContract(
            fusion=OpFusionContract(
                transform_boundary=Slot.of(FusionBoundaryDeclaration(replaced_occurrences=("a", "b"))),
                fusion_boundary=Slot.of(FusionBoundaryDeclaration(replaced_occurrences=("c",))),
            ),
        ),
    )
    assert _fusion_replaced_ids(both) == ("a", "b")
    fusion_only = replace(
        _sample_logical_matmul("fused_only"),
        execution=OpExecutionContract(
            fusion=OpFusionContract(
                fusion_boundary=Slot.of(FusionBoundaryDeclaration(replaced_occurrences=("c", "d"))),
            ),
        ),
    )
    assert _fusion_replaced_ids(fusion_only) == ("c", "d")
    fast, _ = evaluated_steps
    phys_op = fast.physical_plan.kernels_by_rank[0][1][0]
    assert _fusion_replaced_ids(replace(phys_op, source_logical_ids=("x1", "x2"))) == ("x1", "x2")


def test_b4_public_environment_native_logical_op_node(
    evaluated_steps: tuple[OriginStepEvaluation, OriginStepEvaluation],
) -> None:
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.public.environment import ExecutionEnvironment
    from mindie_agent.sim.schema.common import ModelingError

    fast, _ = evaluated_steps
    case = fast.effective_case.value
    env = ExecutionEnvironment.from_hardware(case.machine, runtime=case.runtime)
    node1 = _sample_logical_matmul("ssa_mm1")
    node2 = _sample_logical_matmul("ssa_mm2", data_deps=("ssa_mm1",), control_deps=("ssa_mm1",))
    op_rep = env.operator_report(node1)
    op_sum_ms = op_rep["operator_sum_ms"]
    assert isinstance(op_sum_ms, float)
    assert op_sum_ms > 0.0
    op_rows = op_rep["operators"]
    assert isinstance(op_rows, list)
    first_row = op_rows[0]
    assert isinstance(first_row, Mapping)
    first_row_map: Mapping[str, object] = first_row
    assert first_row_map["physical_id"] == "ssa_mm1"
    first_op = first_row_map["operator"]
    assert isinstance(first_op, Mapping)
    assert first_op["family"] == "gemm"

    graph_rep = env.graph_report((node1, node2))
    graph_dur = graph_rep["duration_ms"]
    assert isinstance(graph_dur, float)
    assert graph_dur > 0.0
    assert graph_rep["operator_occurrences"] == 2

    call_rep = env.call_report((node1, node2), invocations=2, mode="eager")
    assert call_rep["expanded_operators"] == 4
    call_dur = call_rep["duration_ms"]
    assert isinstance(call_dur, float)
    assert call_dur > 0.0

    no_dtype_node = replace(
        node1,
        op_id="no_dt",
        logical_inputs=(),
        logical_outputs=(),
        quant=OpQuantContract(),
        execution=replace(
            node1.execution,
            lowering=replace(node1.execution.lowering, resource_work=EMPTY_SLOT),
        ),
    )
    with pytest.raises(ModelingError, match="standalone_operator_requires_explicit_dtype"):
        env.operator_report(no_dtype_node)


def test_b4_public_formula_sdk_native_logical_op_node(
    evaluated_steps: tuple[OriginStepEvaluation, OriginStepEvaluation],
) -> None:
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms
    from mindie_agent.sim.public.errors import CapabilityGap
    from mindie_agent.sim.public.formula_sdk import (
        BINDING_STATE_BOUND,
        BINDING_STATE_UNBOUND_FORMULA,
        _bind_declared_item,
        _cann_args_from_op,
        _update_declared_deps,
        bind_kernel_implementation,
        enforce_simulation_binding_guard,
    )

    unbound = _sample_logical_matmul("custom_mm", binding_state=BINDING_STATE_UNBOUND_FORMULA)
    with pytest.raises(CapabilityGap, match="unbound_operator_implementation"):
        enforce_simulation_binding_guard(unbound, capability="operator", entry="simulate_operator")

    args = _cann_args_from_op(unbound, symbol="aclnnMm", kind="matrix")
    assert (args["m"], args["n"], args["k"]) == (64, 256, 128)
    assert args["activation_dtype"] == "bf16"
    assert args["weight_dtype"] == "bf16"
    assert args["output_dtype"] == "bf16"

    consumer = replace(
        _sample_logical_matmul("next_mm", data_deps=("custom_mm",), control_deps=("custom_mm",)),
        input_producers=((0, "custom_mm", "y"),),
    )
    rewritten = _update_declared_deps(consumer, remap={"custom_mm": ("impl_mm",)})
    assert isinstance(rewritten, LogicalOpNode)
    assert rewritten.data_deps == ("impl_mm",)
    assert rewritten.control_deps == ("impl_mm",)
    assert rewritten.input_producers == ((0, "impl_mm", "y"),)

    fast, _ = evaluated_steps
    bound_node = _sample_logical_matmul("impl_mm", binding_state=BINDING_STATE_BOUND, kernel="custom_mm")
    ext = bind_kernel_implementation("custom_mm", implementation={"ops": (bound_node,)})
    factory: object = ext.providers[0].factory
    assert callable(factory)
    built = factory(case=fast.effective_case.value, ops=(unbound, consumer))
    assert isinstance(built, Mapping)
    built_ops = built["ops"]
    assert isinstance(built_ops, tuple)
    enforce_simulation_binding_guard(built_ops, capability="graph", entry="simulate_graph")
    first_built, second_built = built_ops[0], built_ops[1]
    assert isinstance(first_built, LogicalOpNode)
    assert isinstance(second_built, LogicalOpNode)
    assert first_built.execution.lowering.binding_state.value == BINDING_STATE_BOUND
    assert second_built.data_deps == ("impl_mm",)

    base_book = CanonicalOriginSpine.replay_recipes(Slot.of(fast.effective_case.value.runtime.kernels))
    assert isinstance(base_book, ExecutionPrograms)
    book = CanonicalOriginSpine.replay_recipes(overrides={"custom_mm": base_book.families["gemm"]})
    bound_node_item = _bind_declared_item(
        unbound, book, kernel_name="custom_mm", slug="custom_mm", abi_signature_id="",
    )
    assert isinstance(bound_node_item, LogicalOpNode)
    assert bound_node_item.execution.lowering.implementation == Slot.of("custom_mm")


def test_b4_public_origin_ssa_metrics_and_topology() -> None:
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.public.origin import (
        _hbm_read_write_l2,
        _node_impl_label,
        _occurrence_topology,
        _resolved_execution_dtype,
    )
    from mindie_agent.sim.schema.step import OperatorSequenceRow, OpOccurrence

    node = _sample_logical_matmul(
        "orig_mm", data_deps=("p_data",), control_deps=("p_ctrl",), implementation="matmul_cube",
    )
    hbm_r, hbm_w, hbm_tot, mte2, mte3, _, _ = _hbm_read_write_l2(node)
    assert (hbm_r, hbm_w, hbm_tot, mte2, mte3) == (1.0e6, 5.0e5, 1.5e6, 1.0e6, 5.0e5)
    assert _node_impl_label(node) == "matmul_cube"
    assert _resolved_execution_dtype(node) == "bf16"

    occ = OpOccurrence(replica=0, stage=0, rank=EMPTY_SLOT, op_id="orig_mm")
    seq_row = OperatorSequenceRow(
        ordinal=0,
        occurrence=occ,
        family="gemm",
        recipe="matmul_cube",
        implementation="matmul_cube",
        stream="compute",
        predecessors=(),
        shape=(64, 256, 128),
        dtype="bf16",
        work=(),
        ready_ms=Metric.present(1.0),
        start_ms=Metric.present(1.0),
        end_ms=Metric.present(2.0),
    )
    topo = _occurrence_topology(seq_row, Slot.of(node), 1000.0, 2000.0)
    assert topo.declared_dependencies == ("p_data", "p_ctrl")

    prorate_node = replace(
        _sample_logical_matmul("prorate_mm"),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            resource_work=Slot.of(ResourceWorkTerms(
                hbm_read_bytes=128.0, hbm_write_bytes=384.0, mte2_aiv_bytes=512.0, mte3_bytes=512.0,
            )),
        )),
    )
    pr_r, pr_w, pr_tot, _, _, _, _ = _hbm_read_write_l2(prorate_node)
    assert (pr_r, pr_w, pr_tot) == (128.0, 384.0, 512.0)


def test_b4_public_ast_ssa_purity_guard() -> None:
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "public"
    targets = (
        "api_support.py", "environment.py", "formula_sdk.py", "operator_replay.py",
        "origin.py", "reporting.py", "structure.py", "workflow_experiments.py",
    )
    allowed_bridge_fns = {
        "_is_fused_megamoe_node",
        "_lift_declared_op",
        "_bridge_node_to_replay_op",
        "_lift_sdk_op",
        "_project_sdk_op",
        "_lift_origin_spec",
        "_timeline_to_raw_records",
        "_apply_display_dtypes",
    }
    total_loc = 0
    violations: list[str] = []
    for name in targets:
        text = (root / name).read_text(encoding="utf-8")
        total_loc += len(text.splitlines())
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "local_shape":
                violations.append(f"{name}:{node.lineno} still reads .local_shape")
        if name in {"structure.py", "workflow_experiments.py"} and "schema.operators" in text:
            violations.append(f"{name} must have zero legacy schema.operators references")
        if name == "reporting.py":
            for stmt in tree.body:
                if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING":
                    continue
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.ImportFrom) and sub.module == "mindie_agent.sim.schema.operators":
                        violations.append(f"reporting.py:{sub.lineno} imports schema.operators at runtime")
        parent_fn: dict[int, str] = {}
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for sub in ast.walk(fn):
                parent_fn[id(sub)] = fn.name
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"recipe", "precision_abi"}:
                if isinstance(node.value, ast.Name) and node.value.id in {"row", "r", "m", "mr", "rep"}:
                    continue
                owner = parent_fn.get(id(node), "<module>")
                if owner not in allowed_bridge_fns:
                    violations.append(f"{name}:{node.lineno} ({owner}) reads .{node.attr} outside bridge")
    assert violations == []
    assert total_loc < 12265, f"public/ total LOC regressed: {total_loc} >= 12265"

