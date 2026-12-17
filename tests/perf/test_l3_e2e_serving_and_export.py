# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L3 serving KPIs, pointwise regression anchors, and receipt-only projections."""

import cProfile
import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.wire import read_bench_plan
from mindie_agent.integrations.context import guard_resource_write
from mindie_agent.sim.agent import predict as agent_predict
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.export import (
    export_comparison_xlsx,
    export_msprof_trace,
    matrix_projection,
    matrix_writer,
)
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx
from mindie_agent.sim.export.xlsx_summary import SUM_KPI_STEP_ROW
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.reporting import prepare_blind_plan, prepare_msprof_trace
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.step import NS_PER_SECOND
from mindie_agent.sim.spec import DecodeRequest
from tests.perf.conftest import DEEPSEEK, GDN, QWEN_DENSE, QWEN_MOE

pytestmark = pytest.mark.tier1

QWEN_DENSE_A3 = replace(QWEN_DENSE, chip="Ascend910_9362")
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SIX_SHEETS = (
    "Summary & Ceiling", "SLA Concurrency Ramp", "Per-Op Trajectory & ABI",
    "Kernel Breakdown & Regions", "HBM & KV Memory", "Pending & Provenance",
)
CLEAN_WORKLOADS = (QWEN_DENSE_A3, QWEN_MOE, DEEPSEEK, GDN)


def _run_projection(perf, name, writer):
    profiler = cProfile.Profile()
    with perf.stage(f"projection/{name}", budget_ms=2500):
        result = profiler.runcall(writer)
        watched = {
            "lower", "run_step", "run_service", "finalize_evaluation", "prepare_origin_reports",
            "prepare_trace", "prepare_blind_plan", "prepare_operator_matrix_export",
            "prepare_comparison_xlsx", "_populate_workbook_sheets", "evaluate_macro_wall_trigger",
            "_build_operator_scaling_curves", "_iter_msprof_trace_json_lines",
        }
        calls = {f"{row.code.co_filename}:{row.code.co_name}": row.callcount
                 for row in profiler.getstats() if not isinstance(row.code, str)
                 and "mindie_agent" in row.code.co_filename
                 and (row.code.co_name in watched or (
                     row.code.co_name == "__init__" and row.code.co_filename.endswith("/runtime/engine.py")))}
        perf.check("export_recompute_calls", 0, sum(calls.values()), culprit=f"serialization: {name}",
                   details=calls)
    return result


def _attach_model_traffic_kpis(bundle, compiled, case, receipt, request):
    phys_by_key = {
        k.occurrence_key: k
        for _, kernels in compiled.physical_plan.kernels_by_rank
        for k in kernels
    }
    logical_by_id = {
        (replica, node.op_id): node
        for replica, nodes in compiled.build_result.nodes_by_rank
        for node in nodes
    }
    enriched_ops = []
    for row, kernel in zip(bundle.operators, receipt.kernels, strict=True):
        phys = phys_by_key.get(kernel.occurrence_key)
        logical = logical_by_id.get((kernel.occurrence_key[0], kernel.occurrence_key[-1]))
        shape = row.shape
        dtype = row.dtype
        is_shipping = row.is_shipping_abi
        if phys is not None:
            abi = phys.abi_binding
            is_shipping = bool(
                abi.abi_available and abi.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
            )
            if phys.output_ports:
                shape = tuple(int(dim) for dim in phys.output_ports[0].logical_shape)
                dtype = phys.output_ports[0].dtype.value
        elif not shape and logical is not None and logical.logical_outputs:
            shape = tuple(int(dim) for dim in logical.logical_outputs[0].shape)
            dtype = logical.logical_outputs[0].dtype.value
        enriched_ops.append(replace(
            row,
            shape=shape,
            dtype=dtype,
            is_shipping_abi=is_shipping,
            abi_invocation=kernel.abi_invocation,
            physical_kernel=Slot.of(phys) if phys is not None else EMPTY_SLOT,
            logical_op=Slot.of(logical) if logical is not None else EMPTY_SLOT,
        ))
    active_weights = int(receipt.memory.weights_bytes)
    seqs = request.sequences if isinstance(request.sequences, int) else sum(request.sequences)
    kv_per_tok = sum(
        2 * max(1, lp.num_kv_heads) * max(1, lp.head_dim) * 2
        for lp in case.model.layer_plans
        if lp.attention in {"gqa", "mha", "mqa"}
    )
    if kv_per_tok == 0:
        kv_per_tok = int(receipt.memory.kv_cache_bytes // max(1, seqs * max(1, request.context + request.tokens)))
    kv_read = seqs * max(0, request.context) * kv_per_tok if request.phase == "decode" else 0
    kv_write = seqs * max(1, request.tokens) * kv_per_tok
    dpath = datapath_for_die(case.machine.dies[0])
    read_rate = float(dpath.require_hbm_read_bytes_per_s())
    write_rate = float(dpath.require_hbm_write_bytes_per_s())
    alpha = float(dpath.hbm_rw_alpha)
    read_s = (active_weights + kv_read) / max(1.0, read_rate)
    write_s = kv_write / max(1.0, write_rate)
    bus_s = max(read_s + alpha * write_s, write_s + alpha * read_s)
    span_ns = receipt.summary.step_span_ns or round(receipt.summary.step_span_us * 1000)
    total_bytes = active_weights + kv_read + kv_write
    model_mbu = 100.0 * bus_s * NS_PER_SECOND / span_ns if bus_s > 0 and span_ns > 0 else 0.0
    eff_peak = total_bytes / bus_s if bus_s > 0 else read_rate
    kpis = replace(
        bundle.kpi_receipt.value,
        active_weight_bytes=Metric.present(active_weights),
        kv_read_bytes=Metric.present(kv_read),
        kv_write_bytes=Metric.present(kv_write),
        model_mbu_pct=Metric.present(model_mbu),
        model_hbm_peak_bytes_per_s=Metric.present(eff_peak),
        model_traffic_ranks=(0,),
        link_util_pct=Metric.present(receipt.summary.link_util * 100.0),
        l_star_attainment_pct=Metric.present(receipt.summary.overlap_efficiency * 100.0),
    )
    return replace(bundle, operators=tuple(enriched_ops), kpi_receipt=Slot.of(kpis))


def _prepare_matrix(workload, bundle, case, request):
    arm = ParallelArmSpec.create(arm_id=f"tp{workload.tp}-ep{workload.ep}", dp=workload.dp,
                                 tp=workload.tp, pp=1, ep=workload.ep, num_devices=Slot.of(workload.tp * workload.dp))
    nominal = HardwareNominalSpec.from_ascend_profile(workload.chip, profiles()[workload.chip])
    spec = MatrixSpec.create(models=(workload.model,), skus=(workload.chip,), phases=(request.phase,),
                             seq_min=workload.seq_len, seq_max=workload.seq_len,
                             anchor_ladder=(workload.seq_len,), auto_physical_cliffs=False, parallel_arms=(arm,))
    rows, reverse, keys, step, dag = matrix_projection.project_matrix_cell(
        bundle, parsed_case=case, topology=Topology(case.machine, case.runtime.parallel), step_req=request,
        cell_id=bundle.case_digest, model_id=workload.model, sku=workload.chip, nominal_spec=nominal,
        phase=request.phase, seq_len=workload.seq_len, cliff_kind="anchor", concurrency=workload.batch,
        arm=arm, arm_display_id=arm.arm_id, stage="before",
    )
    manifest = matrix_projection.finalize_operator_matrix_manifest(
        spec=spec, nominal_specs={workload.chip: nominal}, cliffs=(), hbm_receipts=(), rows=rows,
        step_summaries=(step,), reverse_index=reverse, canonical_keys=keys, step_dags={step.cell_id: dag},
    )
    plans_by_sku = matrix_projection.build_bench_plans_by_sku(manifest, include_fabric=False)
    plans = tuple(
        (f"bench_plan_{sku}.json", prepare_blind_plan(plan, manifest))
        for sku, plan in sorted(plans_by_sku.items())
        if plan.cases
    )
    prepared = matrix_writer.prepare_operator_matrix(manifest, plans=plans)
    return prepared, manifest


def _check_physical_receipt_invariants(perf, receipt, bundle):
    perf.check("bundle_operator_count", len(receipt.kernels), len(bundle.operators),
               culprit="serialization: receipt-to-bundle operator parity")
    perf.check("step_span_positive", 0.0, bundle.step_span_us, relation="gt",
               culprit="decode/critical path")
    perf.check("step_l_star_ns", bundle.step_span_ns, bundle.step_l_star_ns, relation="le",
               culprit="compute: step physical floor")
    for op in bundle.operators:
        perf.check("op_dur_nonneg", 0.0, op.dur_us, relation="ge", culprit=f"op: {op.occurrence.op_id}")


def _verify_xlsx(perf, path, step_us):
    with ZipFile(path) as archive:
        perf.check("ooxml_integrity", None, archive.testzip(), culprit="serialization: XLSX zip CRC")
        metadata = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        perf.check("workbook_sheets", SIX_SHEETS,
                   tuple(sheet.attrib["name"] for sheet in metadata.findall("./x:sheets/x:sheet", NS)),
                   culprit="serialization: xl/workbook.xml")
        summary = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        value = summary.findtext(f".//x:c[@r='B{SUM_KPI_STEP_ROW}']/x:v", namespaces=NS)
        perf.check("workbook_step_ms", step_us / 1000, float(value), relation="close", abs_tol=1e-6,
                   culprit=f"serialization: XLSX Summary!B{SUM_KPI_STEP_ROW}")
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet5.xml"))
        perf.check("memory_rollup_formulas", 0, len(sheet.findall(".//x:f", NS)), relation="gt",
                   culprit="serialization: XLSX HBM & KV Memory")


def _verify_matrix_plan(perf, summary, manifest, bundle, directory):
    perf.check("matrix_step_count", 1, summary.step_count, culprit="serialization: operator-by-case matrix")
    sim_step_us = manifest.step_summaries[0].sim_step_us
    perf.check(
        "matrix_step_us",
        bundle.step_span_us,
        sim_step_us.value if isinstance(sim_step_us, Metric) else sim_step_us,
        relation="close",
        abs_tol=0.001,
        culprit="serialization: operator-by-case step",
    )
    matrix_files = tuple(directory.glob("models/*/Operator_Breakdown.xlsx"))
    perf.check("matrix_workbook_count", 1, len(matrix_files), culprit="serialization: operator-by-case")
    with ZipFile(matrix_files[0]) as matrix:
        perf.check("matrix_ooxml_integrity", None, matrix.testzip(), culprit="serialization: matrix CRC")
    if summary.bench_plan_paths:
        perf.check("blind_plan_count", 1, len(summary.bench_plan_paths), culprit="serialization: matrix plan")
        raw = Path(summary.bench_plan_paths[0]).read_bytes()
        blind = read_bench_plan(raw, blind=True)
        perf.check("blind_plan_schema", "mindie-bench-plan/2", blind.source_schema, culprit="serialization: bench plan")
        by_id = {}
        for row in manifest.rows:
            by_id.setdefault(row.bench_case_id, row)
        for plan_case in json.loads(raw)["cases"]:
            case_id = plan_case["case_id"]
            row = by_id[case_id]
            perf.check("blind_plan_work_hbm_bytes", row.hbm_total_bytes, plan_case["work_hbm_bytes"],
                       culprit=f"serialization: {case_id}/{row.op_id}")
            perf.check("blind_plan_work_link_payload_bytes", row.link_bytes, plan_case["work_link_payload_bytes"],
                       culprit=f"serialization: {case_id}/{row.op_id}")


@pytest.mark.parametrize("workload", CLEAN_WORKLOADS, ids=lambda workload: workload.model)
def test_compute_once_origin_and_six_projections(workload, tmp_path, perf):
    perf.scenario(workload)
    with perf.stage("compose"):
        options = {"exclude_optimizations": ("mla_prolog_fusion",)} if workload == DEEPSEEK else {}
        perf.observe("compose_options", options, culprit="serve stack declaration")
        out = guard_resource_write(tmp_path)
    with perf.stage("decode/evaluate_at_origin", budget_ms=8000):
        case, request, compiled, receipt, raw_bundle = workload.evaluate_step(**options)
        bundle = _attach_model_traffic_kpis(raw_bundle, compiled, case, receipt, request)
        perf.check("origin_graph_identity", compiled.physical_plan.physical_plan_sha256,
                   raw_bundle.graph_id, culprit="serialization: evaluation receipt graph")
        perf.check("origin_step_ns", receipt.summary.step_span_ns, bundle.step_span_ns,
                   culprit="compute: evaluation receipt")
        _check_physical_receipt_invariants(perf, receipt, bundle)
        perf.observe("predicted_stage_breakdown_us", bundle.exposed_breakdown_us,
                     culprit="decode/stage exposed work", details=bundle.bottleneck_mix)
    with perf.stage("decode/prepare_projections", budget_ms=4000):
        xlsx_proj = prepare_comparison_xlsx(
            bundle,
            artifact_names={"workbook": "report.xlsx", "agent_brief": "agent_brief.json"},
        )
        trace_proj = prepare_msprof_trace(bundle)
        prepared, manifest = _prepare_matrix(workload, bundle, case, request)
    workbook = out / "report.xlsx"
    brief_path = out / "agent_brief.json"
    _run_projection(perf, "xlsx-and-brief", lambda: export_comparison_xlsx(
        xlsx_proj, workbook, agent_brief_path=brief_path))
    _verify_xlsx(perf, workbook, bundle.step_span_us)
    brief = brief_path.read_bytes()
    perf.check("brief_bytes", 8192, len(brief), relation="lt", culprit="serialization: agent_brief.json")
    perf.check("brief_step_ms", bundle.step_span_us / 1000,
               json.loads(brief)["kpis"]["step_span_ns"] / 1_000_000, relation="close",
               culprit="serialization: agent_brief.json after step")

    trace = out / "trace_view.json"
    trace_summary = _run_projection(perf, "trace_view", lambda: export_msprof_trace(trace_proj, trace))
    events = json.loads(trace.read_bytes())
    perf.check("trace_event_count", trace_summary.total_events, len(events), culprit="serialization: trace_view.json")
    step = next(event for event in events if event.get("name") in {"mindie_sim_step_receipt", "mindie_sim_run_metadata"})
    perf.check("trace_step_span_ns", bundle.step_span_ns, step["args"]["step_span_ns"], culprit="trace step receipt")
    perf.check("trace_graph_identity", bundle.graph_id, trace_summary.graph_id, culprit="serialization: trace graph")
    output = _run_projection(perf, "html", lambda: export_html_workbench(bundle, out / "report.html"))
    html_text = output.read_text(encoding="utf-8")
    perf.check(
        "html_step_label",
        True,
        str(bundle.step_span_ns) in html_text or f"{bundle.step_span_us / 1000:.2f}" in html_text,
        culprit="serialization: HTML step duration",
    )
    matrix = _run_projection(perf, "operator-by-case-and-blind-plan", lambda: matrix_writer.export_operator_matrix(
        prepared, out / "matrix", emit_bench_plan_dir=out / "plans"))
    _verify_matrix_plan(perf, matrix, manifest, bundle, out / "matrix")


@pytest.mark.parametrize("role", ["colocated", "pd_disaggregated"], ids=["colocated", "pd"])
def test_qwen_serving_requests_and_study_cut(role, perf):
    workload = QWEN_DENSE_A3
    perf.scenario(workload)
    with perf.stage("compose"):
        spec = workload.to_spec(role=role)
    with perf.stage(f"predict/{role}"):
        service = agent_predict(spec, mode="service")
        perf.check("deployment_mode", role, service.deployment_mode, culprit="serving/deployment")
        assert service.prefill_step is not None and service.decode_step is not None
        perf.check("service_phases", ("prefill", "decode"),
                   (service.prefill_step.phase, service.decode_step.phase), culprit="serving/step_binding")
        perf.check("service_ttft_positive", 0.0, service.ttft_ms, relation="gt", culprit="prefill/service")
        perf.check("service_tpot_positive", 0.0, service.tpot_ms, relation="gt", culprit="decode/service")
        perf.check("service_throughput_positive", 0.0, service.throughput_tokens_per_s, relation="gt",
                   culprit="serving/throughput")
    with perf.stage("step/decode"):
        # A standalone decode runs on a concrete pool with the same TP and batch.
        decode_spec = workload.to_spec(role="pd_decode") if role == "pd_disaggregated" else spec
        step_pred = agent_predict(
            decode_spec, request=DecodeRequest(bs=workload.batch, ctx=workload.seq_len), mode="step",
        )
        perf.check("step_span_positive", 0.0, step_pred.span_ms, relation="gt", culprit="step/decode")
        perf.check("service_step_consistency", service.tpot_ms, step_pred.span_ms, relation="close", rel=0.25,
                   culprit="serving/step_consistency")


def test_law5_rotary_and_sparse_remap_builder_identity():
    assert matrix_projection.resolve_builder_strict(
        "elementwise", "v41_partial_rotary", "", ("bf16",),
    ) == ("rotary_embedding", "torch_npu.npu_rotary_mul")
    remap = matrix_projection.resolve_builder_strict(
        "elementwise", "sparse_index_remap", "_remap_sort", ("int32",),
    )
    assert remap == ("vector_pack_indices", "_remap_sort")
    assert matrix_projection.resolve_abi_backend(*remap) == "triton"


def _detached_plan(context: int, *, dp: int = 1):
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.resolve.step import resolve_step_request

    scenario = resolve_scenario(QWEN_DENSE_A3.to_spec(layers=1, tp=1, dp=dp, ep=1))
    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=context))
    plan = admit_and_compile_step(step, evaluate=False).physical_plan
    return plan, resolve_step_request(step)


def test_bundle_replays_a_sealed_plan_without_case():
    from mindie_agent.sim.export.bundle import project_sealed_winner
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.schema.step import OpOccurrence

    plan, request = _detached_plan(128)
    receipt, engine, _ = CanonicalOriginSpine.evaluate_recorded_plan(plan)
    try:
        bundle = project_sealed_winner(receipt, plan, request)
    finally:
        engine.close()
    assert bundle.graph_id == plan.physical_plan_sha256 == receipt.physical_plan_sha256
    assert bundle.winner_origin_sha256 == bundle.origin_receipt_sha256 == receipt.receipt_sha256
    assert bundle.step_span_ns == receipt.summary.step_span_ns > 0
    assert bundle.workload_binding_sha256 == plan.workload_binding_sha256
    assert bundle.context_tokens == 128 and bundle.sequences == 1
    assert bundle.operators
    operators = {op.occurrence_key: op for _, group in plan.kernels_by_rank for op in group}
    for row, kernel in zip(bundle.operators, receipt.kernels, strict=True):
        assert row.occurrence == OpOccurrence.from_rank_key(kernel.occurrence_key)
        assert row.dur_ns == kernel.duration_ns
        assert row.abi_invocation == kernel.abi_invocation
        op = operators[kernel.occurrence_key]
        assert row.physical_kernel.value is op
        expected = (op.output_ports[0].logical_shape, op.output_ports[0].dtype.value) if op.output_ports else ((), "")
        assert (row.shape, row.dtype) == expected
    other, other_request = _detached_plan(256)
    for mismatch in (other_request, replace(request, tokens=2), replace(request, phase="prefill")):
        with pytest.raises(ValueError, match="export_winner_request_geometry_mismatch"):
            project_sealed_winner(receipt, plan, mismatch)
    with pytest.raises(ValueError, match="export_winner_request_scope_or_admission_mismatch"):
        project_sealed_winner(receipt, plan, replace(request, scope="body"))
    with pytest.raises(ValueError, match="export_winner_physical_plan_mismatch"):
        project_sealed_winner(receipt, other, request)
    with pytest.raises(ValueError, match="export_winner_workload_mismatch"):
        project_sealed_winner(replace(receipt, workload_binding_sha256=other.workload_binding_sha256), plan, request)
    with pytest.raises(ValueError, match="export_winner_deployment_mismatch"):
        project_sealed_winner(replace(receipt, resolved_deployment_sha256="0" * 64), plan, request)
    with pytest.raises(ValueError, match="export_winner_missing_occurrence"):
        project_sealed_winner(replace(receipt, kernels=receipt.kernels[1:]), plan, request)
    duplicate = (receipt.kernels[1], *receipt.kernels[1:])
    with pytest.raises(ValueError, match="export_winner_unmatched_occurrence"):
        project_sealed_winner(replace(receipt, kernels=duplicate), plan, request)


def test_detached_export_requires_the_original_replica_assignment():
    from mindie_agent.sim.export.bundle import project_sealed_winner
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    plan, request = _detached_plan(128, dp=2)
    receipt, engine, _ = CanonicalOriginSpine.evaluate_recorded_plan(plan)
    try:
        bundle = project_sealed_winner(receipt, plan, request)
    finally:
        engine.close()
    assert bundle.sequences == 2
    assert request.sequences == (1, 1)
    (left, first), (right, second) = request.requests_by_replica
    swapped = replace(request, requests_by_replica=((left, second), (right, first)))
    with pytest.raises(ValueError, match="export_winner_request_placement_mismatch"):
        project_sealed_winner(receipt, plan, swapped)
    with pytest.raises(ValueError, match="export_winner_replica_counts_mismatch"):
        project_sealed_winner(receipt, plan, replace(request, sequences=(2, 0)))
    changed = (replace(request.requests[0], context=64), *request.requests[1:])
    with pytest.raises(ValueError, match="export_winner_request_views_mismatch"):
        project_sealed_winner(receipt, plan, replace(request, requests=changed))


def test_export_composes_inline_hf_config_without_case():
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.export.bundle import compose_export_case

    config = {
        "model_type": "llama", "torch_dtype": "bfloat16", "num_hidden_layers": 1, "hidden_size": 256, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 512, "vocab_size": 1024,
    }
    record, request = compose_export_case(
        config, QWEN_DENSE_A3.chip, prompt_tokens=32, phase="decode",
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    assert record["model"] == "llama"
    assert record["resolved_digest"]
    assert request.context == 32
