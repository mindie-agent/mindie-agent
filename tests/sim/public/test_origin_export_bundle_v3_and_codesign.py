# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Canonical origin publication and generation-atomic export canaries."""
from __future__ import annotations

import ast
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.contracts.wire import canonical_bytes, read_bench_plan, read_model_structure
from mindie_agent.sim import api, export
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.public_view import ExportContractError
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.pipeline_schedule import KernelPipelineSchedule, PipeSpan, RationalTick
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Metric, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import (
    compile_origin_step,
    evaluate_origin_step,
    project_origin_step,
)
from mindie_agent.sim.public.origin import finalize_evaluation
from mindie_agent.sim.public.reporting import (
    TamperedSurfaceProjectionError,
    _attach_serving_plan,
    _sealed_solution_bundle,
    build_bench_plan,
    build_operator_matrix,
)
from mindie_agent.sim.public.structure import export_structure, export_structure_index
from mindie_agent.sim.reporting import prepare_blind_plan
from mindie_agent.sim.schema.bench_matrix import MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import plan_artifact_set
from mindie_agent.sim.schema.json_codec import json_payload
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.report import (
    EXPORT_BUNDLE_SCHEMA,
    EXPORT_BUNDLE_V3_SCHEMA,
    ServingPlanReceipt,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.step import ReplayOptions, StepEvaluation, StepRequest
from mindie_agent.sim.structure.native_projection import project_native_call_receipt

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def test_bug83_decodes_qwen3_on_9392():
    case = api.compose_case("qwen3-8b", "Ascend910_9392", options={"admission_mode": _PROBE, "tp": 1})
    receipt = api.evaluate_origin(case, request=StepRequest("decode", admission_mode=_PROBE, tokens=1, context=2048))
    bundle = receipt.bundle
    kpi = bundle.kpi_receipt.value
    assert bundle.schema == EXPORT_BUNDLE_V3_SCHEMA
    assert kpi.tpot_mean_ctx_ms.value > 0 and kpi.step_span_ns > 0
    assert bundle.step_span_ns == kpi.step_span_ns
    assert bundle.origin_receipt_sha256 == bundle.winner_origin_sha256
    assert bundle.resident_memory_ledger is not None
    assert kpi.step_span_ns == sum((
        kpi.exposed_cube_ns, kpi.exposed_vector_ns, kpi.exposed_hbm_ns, kpi.exposed_comm_ns,
        kpi.exposed_aicpu_ns, kpi.exposed_host_bubble_ns, kpi.idle_or_wait_ns,
    ))


def test_rank_zero_replay_uses_all_tensor_parallel_dies():
    case = parse_case(api.compose_case(
        "qwen3-8b", "A3", options={"admission_mode": _PROBE, "tp": 4, "dp": 1, "num_devices": 4, "layers": 1, "feature_track": "eager"},
    ))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128)
    spine, environment, _, plan = compile_origin_step(case, request)
    evaluated = evaluate_origin_step(spine, plan, request, ReplayOptions())
    step = project_origin_step(case, request, environment, plan, evaluated, rewritten=plan,
                               primitive_table=spine.primitive_table.value_or(None))
    rank_zero_ops = tuple(row for row in step.operators if row.occurrence.rank.value_or(None) == 0)
    rank_zero_step = StepEvaluation(
        step.graph_id, request, step.tier, step.span_ms, rank_zero_ops, step.pipelines,
        effective_case=step.effective_case, primitive_table=step.primitive_table,
    )
    bundle = finalize_evaluation(case, step_eval=rank_zero_step).bundle
    assert {row.occurrence.rank.value_or(None) for row in bundle.operators} == {0}
    kpi = bundle.kpi_receipt.value
    assert kpi.allocated_dies == kpi.used_dies == 4
    assert kpi.goodput_cluster_tps.value > 0
    assert kpi.goodput_tps_per_used_die.value == kpi.goodput_tps_per_allocated_die.value == kpi.goodput_cluster_tps.value / 4


def test_mr5_publishes_the_evaluated_abi_capture_pipeline_and_host_rows(monkeypatch, tmp_path):
    case = parse_case(api.compose_case("qwen3-8b", "Ascend910_9392", options={"admission_mode": _PROBE, "tp": 1, "layers": 1}))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=2048)
    spine, environment, _, plan = compile_origin_step(case, request)
    evaluated = evaluate_origin_step(spine, plan, request, ReplayOptions())
    index, kernel = next((index, kernel) for index, kernel in enumerate(evaluated.kernels)
                         if kernel.abi_invocation.present and kernel.duration_ns > 0)
    segment = CaptureSegmentKey("test_pool", "test_invocation", 0)
    schedule = KernelPipelineSchedule(kernel.occurrence_key, kernel.duration_ns, (
        PipeSpan("aic_cube", "service", RationalTick(0), RationalTick(kernel.duration_ns)),
    ))
    kernel = replace(kernel, pipeline_schedule=Slot.of(schedule), capture_segment_key=Slot.of(segment))
    host = replace(evaluated.kernels[index + 1], core_type="AICPU", host_submit_ns=20, descriptor_issue_ns=30)
    kernels = list(evaluated.kernels)
    kernels[index:index + 2] = [kernel, host]
    evaluated = replace(evaluated, kernels=tuple(kernels))
    step = project_origin_step(case, request, environment, plan, evaluated, rewritten=plan,
                               primitive_table=spine.primitive_table.value_or(None))
    assert step.operators[index].op_spec.value_or(None) is not None
    assert step.operators[index].pipeline_schedule is schedule
    assert schedule in step.kernel_pipeline_schedules
    assert step.operators[index].capture_segment_id == segment.stable_id
    assert isinstance(step.operators[index].abi_invocation, AbiInvocationSpec)
    host_op = step.operators[index + 1].physical_kernel
    assert project_native_call_receipt(host_op, host)["execution_core"] == "aicpu"
    assert project_native_call_receipt(host_op, replace(host, core_type="LAUNCH"))["execution_core"] == "launch"

    def forbidden(*args, **kwargs):
        raise AssertionError("REQ_SIM_046_LIVE_EVAL_FORBIDDEN")

    monkeypatch.setattr(CanonicalOriginSpine, "evaluate", forbidden)
    span = evaluated.summary.step_span_ns
    floor = round(evaluated.summary.l_star_step_us * 1000)
    ladder = FiveLevelLadderMetrics(
        floor, floor, span, span, span, span, 0, 0, 0, span - floor, 0.0,
        floor, "current_op", floor, floor, span, span, 0,
    )
    receipt = finalize_evaluation(case, request=request, step_eval=step, fold_archetypes=True, five_level_ladder=ladder)
    bundle = api.build_export_bundle(receipt)
    assert bundle.origin_receipt_sha256 == evaluated.receipt_sha256
    assert bundle.workload_binding_sha256 == plan.workload_binding_sha256
    assert bundle.resident_memory_ledger is evaluated.memory.ledger.value
    assert bundle.representative_detail_ref.value_or(None).origin_receipt_sha256 == evaluated.receipt_sha256
    assert bundle.five_level_ladder.value_or(None) is ladder
    assert api.build_export_bundle(bundle) is bundle
    by_op = {row.op_id: row for row in bundle.operators}
    row = by_op[kernel.occurrence_key[-1]]
    assert row.op_spec.value_or(None) is step.operators[index].op_spec.value_or(None)
    assert row.abi_invocation.value is kernel.abi_invocation.value
    assert row.pipeline_schedule.value_or(None) is schedule
    assert row.physical_inputs is step.operators[index].physical_kernel.inputs
    assert row.capture_segment_id == segment.stable_id
    host_row = by_op[host.occurrence_key[-1]]
    assert (host_row.core_type, host_row.host_submit_ns, host_row.descriptor_issue_ns) == ("AICPU", 20, 30)
    assert json_payload(row)["abi_invocation"]["symbol"] == kernel.abi_invocation.value.symbol
    assert json_payload(row)["pipeline_schedule"]["duration_ns"] == kernel.duration_ns

    xlsx = tmp_path / "report.xlsx"
    brief = tmp_path / "agent_brief.json"
    api.export_comparison_xlsx(bundle, xlsx, agent_brief_path=brief)
    with ZipFile(xlsx) as workbook:
        assert workbook.testzip() is None
        assert any(segment.stable_id.encode() in workbook.read(name) for name in workbook.namelist())
    brief_data = json.loads(brief.read_bytes())
    assert brief_data["origin_receipt_sha256"] == evaluated.receipt_sha256
    assert brief_data["run_id"]
    assert brief_data["data_manifest_sha256"]
    html = export_html_workbench(bundle, tmp_path / "report.html").read_text(encoding="utf-8")
    assert kernel.abi_invocation.value.signature_digest() in html
    trace = tmp_path / "trace_view.json"
    summary = api.export_msprof_trace(bundle, trace)
    assert summary.step_span_us == bundle.kpi_receipt.value_or(None).step_span_ns / 1000
    events = json.loads(trace.read_bytes())
    assert any(event.get("name") == "mindie_sim_run_metadata" for event in events)
    assert any(event.get("cat") == "DaVinci Pipe" for event in events)
    assert any(event.get("cat") == "AICPU" for event in events)
    with pytest.raises(ExportContractError, match="EXPORT_STEP_KPI_RECEIPT_REQUIRED"):
        api.export_msprof_trace(replace(bundle, schema=EXPORT_BUNDLE_SCHEMA, kpi_receipt=EMPTY_SLOT), trace)

    bounds = DualTrackBoundSummary(span, floor, floor, floor, span, span)
    ladder_report = SimpleNamespace(ladder=ladder, dual_track_bounds=bounds)
    supplied = api.build_export_bundle(case, step_eval=step, five_level_report=ladder_report,
                                       dual_track_bounds=bounds, t_obs_ns=span + 1)
    assert supplied.five_level_ladder.value_or(None) is ladder
    assert supplied.dual_track_bounds.value_or(None) == replace(bounds, t_obs_ns=Metric.unobserved() if (raw_t_obs_ns := span + 1) is None else Metric.present(raw_t_obs_ns))
    assert "active_mechanisms" in supplied.effective_config["feature_track_report"]
    with pytest.raises(ModelingError, match="export_bundle_requires_evaluated_receipt"):
        api.build_export_bundle(case, request=request)


def test_solution_projects_sealed_winner_with_no_live_spine(monkeypatch, tmp_path):
    case = parse_case(api.compose_case("qwen3-8b", "Ascend910_9392", options={"admission_mode": _PROBE, "tp": 1, "layers": 3}))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=2048, scope="model")
    spine, environment, _, plan = compile_origin_step(case, request)
    evaluated = evaluate_origin_step(spine, plan, request, ReplayOptions())
    step = project_origin_step(case, request, environment, plan, evaluated, rewritten=plan,
                               primitive_table=spine.primitive_table.value_or(None))
    origin = finalize_evaluation(case, step_eval=step)
    bundle = api.build_export_bundle(origin)
    serving = ServingPlanReceipt(
        evaluated.receipt_sha256, "", evaluated.resolved_deployment_sha256, evaluated.workload_binding_sha256,
        bundle.representative_detail_ref.value_or(None), bundle.kpi_receipt.value_or(None), "mindie sim solve",
    )

    def forbidden(*args, **kwargs):
        pytest.fail("sealed winner projection called the spine")

    for method in ("resolve_environment", "build_logical_graph", "compile_physical_plan", "evaluate"):
        monkeypatch.setattr(CanonicalOriginSpine, method, forbidden)
    for source in (origin, bundle, (evaluated, plan)):
        projected = _sealed_solution_bundle({"export_bundle": source, "serving_plan": json_payload(serving)})
        assert projected.origin_receipt_sha256 == evaluated.receipt_sha256
        assert projected.representative_detail_ref.value == serving.representative_detail_ref
        assert projected.kpi_receipt == bundle.kpi_receipt
        assert projected.operators == bundle.operators
    projected = _sealed_solution_bundle({"serving_plan": (evaluated, plan), "step_request": request})
    assert projected.operators == bundle.operators
    assert _sealed_solution_bundle({"export_bundle": bundle, "serving_plan": serving}) is bundle
    serving_wire = project_json(serving)
    assert serving_wire["kpi_receipt"]["serving_output_tps_per_die"] is JsonNull.NULL
    assert _attach_serving_plan(bundle, serving_wire) is bundle
    assert _attach_serving_plan(bundle, serving) is bundle
    with_output = replace(serving, kpi_receipt=replace(
        serving.kpi_receipt,
        serving_output_tps_per_die=Metric.present(37.5),
        input_tps=Metric.unobserved(),
        passing_output_tps_per_allocated_die=Metric.unobserved(),
        serving_window_ns=Metric.unobserved(),
    ))
    with_output_wire = project_json(with_output)
    assert all(with_output_wire["kpi_receipt"][key] is JsonNull.NULL for key in (
        "input_tps", "passing_output_tps_per_allocated_die", "serving_window_ns",
    ))
    for tampered in (with_output, with_output_wire):
        with pytest.raises(TamperedSurfaceProjectionError, match="serving_output_tps_per_die"):
            _attach_serving_plan(bundle, tampered)
    for missing, mismatch in (
        ("winner_origin_sha256", "solution_export_origin_mismatch"),
        ("representative_detail_ref", "solution_export_representative_detail_mismatch"),
    ):
        with pytest.raises(ModelingError, match=mismatch):
            _attach_serving_plan(bundle, {key: value for key, value in serving_wire.items() if key != missing})
    assert {row.layer_label for row in projected.operators if row.archetype_id == "target_arch_0"} == {
        f"Layer {index} [GQA+Dense]" for index in range(3)
    }
    assert all(row.layer_label.startswith(f"Layer {row.layer.value} ") for row in projected.operators if row.layer.present)
    trace = tmp_path / "winner.json"
    api.export_msprof_trace(projected, trace)
    assert trace.is_file()
    with pytest.raises(ModelingError, match="origin_evaluation_plan_mismatch"):
        _sealed_solution_bundle((replace(evaluated, physical_plan_sha256="different"), plan))
    forged_winner = replace(serving, winner_origin_sha256="different")
    for tampered in (forged_winner, project_json(forged_winner)):
        with pytest.raises(TamperedSurfaceProjectionError, match="^solution_export_origin_mismatch$"):
            _sealed_solution_bundle({"export_bundle": bundle, "serving_plan": tampered})


def test_structure_wire_and_index_preserve_denoise_geometry(monkeypatch):
    case = api.compose_case("hunyuan-video-dit", "a5", options={"admission_mode": _PROBE, "layers": 1})
    geometry = {"phase": "denoise_step", "tokens": 32, "admission_mode": _PROBE}

    def forbidden(*args, **kwargs):
        pytest.fail("structure export evaluated the spine")

    monkeypatch.setattr(CanonicalOriginSpine, "evaluate", forbidden)
    payload = export_structure(case, **geometry, native_evidence=True)
    assert read_model_structure(canonical_bytes(payload)).document.project() == payload
    assert payload["execution"]["phase"] == "denoise_step"
    norm_rope = next(node for node in payload["nodes"] if node["op_id"] == "dit.l0.dual.qk_norm_rope")
    assert norm_rope["recipe"] == norm_rope["family"] == "norm_rope_concat"
    assert {"native_calls", "source_calls", "resource_operators", "external_inputs",
            "subgraph_math_by_family"} <= payload.keys()
    assert {"contract", "values", "layer", "deps", "physical_work", "recipe", "operator",
            "implementation", "submodule"} <= payload["nodes"][0].keys()
    index = export_structure_index(case, **geometry)
    assert index["graph_id"] == payload["graph_id"]
    assert index["record_counts"]["nodes"] == len(payload["nodes"])


def test_matrix_projects_embedding_without_cube_telemetry():
    spec = MatrixSpec.create(
        models=("qwen3-8b",), skus=("Ascend910_9392",), phases=("decode",),
        seq_min=2048, seq_max=2048, anchor_ladder=(2048,), auto_physical_cliffs=False,
        parallel_arms=(ParallelArmSpec.create("tp1", dp=1, tp=1, ep=1, pp=1),),
    )
    matrix = build_operator_matrix(spec, admission_mode=_PROBE)
    embedding, = (row for row in matrix.rows if row.family == "embedding")
    assert embedding.hbm_total_bytes > 0
    assert embedding.nominal_theo_us > 0
    assert embedding.cube_flops == embedding.sim_mfu_pct == embedding.arithmetic_intensity == 0
    plan = build_bench_plan(matrix, include_fabric=False)
    first, *rest = plan.cases
    case_with_null = replace(first, timed_boundary={**first.timed_boundary, "optional": [JsonNull.NULL]})
    plan = replace(plan, cases=(case_with_null, *rest))
    blind = prepare_blind_plan(plan, matrix)
    document = read_bench_plan(blind, blind=True).document.project()
    assert document["cases"][0]["timed_boundary"]["optional"] == [None]
    assert "reverse_index" not in document and "training_manifest_sha256" not in document
    assert document["cases"]
    assert all("identities" not in case for case in document["cases"])


@pytest.mark.parametrize("roles", [(), ("report_json", "xlsx_en"), ("report_json", "non_kernel_ledger_json")])
def test_publisher_rejects_role_mismatches(tmp_path, roles):
    out = tmp_path / "report.json"
    plan = plan_artifact_set({"report_json": out}, out_dir=Override.of(tmp_path))

    def render(staging):
        files = {role: staging / role for role in roles}
        for path in files.values():
            path.write_text("{}", encoding="utf-8")
        return files

    with pytest.raises(ValueError, match="ARTIFACT_GENERATION_ROLE_MISMATCH"):
        export.publish_artifact_set(plan, render)
    assert not plan.manifest_pointer_path.exists()


def test_generations_preserve_artifacts_and_pointer_publishes_last(tmp_path, monkeypatch):
    out = tmp_path / "report.json"
    plan = plan_artifact_set({"report_json": out}, out_dir=Override.of(tmp_path))
    business_log = tmp_path / "business.log"
    business_log.write_bytes(b"preserve user data")

    def render(staging):
        artifact = staging / out.name
        artifact.write_bytes(json.dumps({"value": value}).encode())
        return {"report_json": artifact}

    value = 1
    first = export.publish_artifact_set(plan, render)
    first_path = Path(first.generation_dir) / out.name
    assert first_path.parent.parent == tmp_path / ".runs"
    first_content = first_path.read_bytes()
    pointer = plan.manifest_pointer_path
    first_pointer = pointer.read_bytes()
    original_write = export.atomic_write_bytes

    def fail_pointer(path, data, **kwargs):
        if path == pointer:
            raise OSError("injected pointer replacement failure")
        return original_write(path, data, **kwargs)

    value = 2
    with monkeypatch.context() as patch:
        patch.setattr(export, "atomic_write_bytes", fail_pointer)
        partial = export.publish_artifact_set(plan, render)
    assert partial.status == "partial" and partial.failed_roles == ("artifact_manifest",)
    assert pointer.read_bytes() == first_pointer
    assert first_path.read_bytes() == first_content

    value = 3
    latest = export.publish_artifact_set(plan, render)
    manifest = json.loads((tmp_path / json.loads(pointer.read_bytes())["manifest"]).read_bytes())
    assert manifest["run_id"] == latest.run_id
    assert [item["role"] for item in manifest["artifacts"]] == ["report_json"]
    item = manifest["artifacts"][0]
    assert item["sha256"] == sha256(out.read_bytes()).hexdigest()
    assert item["retention_class"] == "user_deliverable_immutable"
    assert first_path.read_bytes() == first_content
    assert business_log.read_bytes() == b"preserve user data"


def test_inode_collision_rejected_before_rendering(tmp_path):
    report = tmp_path / "report.json"
    alias = tmp_path / "brief.json"
    plan = plan_artifact_set({"report_json": report, "agent_brief": alias}, out_dir=Override.of(tmp_path))
    report.write_bytes(b"existing business data")
    alias.hardlink_to(report)
    assert report.samefile(alias)

    def forbidden(_):
        raise AssertionError("colliding paths reached rendering")

    with pytest.raises(ValueError, match="ARTIFACT_PATH_COLLISION"):
        export.publish_artifact_set(plan, forbidden)
    assert report.read_bytes() == alias.read_bytes() == b"existing business data"
    assert not (tmp_path / ".runs").exists()


def test_shard_has_no_legacy_reconciliation_dependencies():
    root = Path(export.__file__).parent.parent
    assert not (root / "export" / "reconcile.py").exists()
    paths = (root / "export" / "__init__.py", root / "public" / "origin.py", root / "public" / "reporting.py")
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in {"reconcile", "mindie_agent.sim.export.reconcile",
                                           "mindie_agent.sim.observations.campaign_reconcile"}
                assert "PENDING_KIND_TO_IMPLEMENT" not in {alias.name for alias in node.names}
