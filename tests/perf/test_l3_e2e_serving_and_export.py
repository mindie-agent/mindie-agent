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
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.contracts.wire import read_bench_plan
from mindie_agent.integrations.context import guard_resource_write
from mindie_agent.sim import api, predict, predict_pd, study
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.export import matrix_projection
from mindie_agent.sim.export.xlsx_summary import SUM_KPI_STEP_ROW
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.public import reporting
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.step import StepRequest
from tests.perf.conftest import DEEPSEEK, KIMI, QWEN_DENSE, QWEN_MOE

pytestmark = pytest.mark.tier1

NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SIX_SHEETS = (
    "Summary & Ceiling", "SLA Concurrency Ramp", "Per-Op Trajectory & ABI",
    "Kernel Breakdown & Regions", "HBM & KV Memory", "Pending & Provenance",
)
# d8d3530 CPU-model anchors for the exact geometry declared by Workload. These
# values measure software drift. L0 and L2 separately preserve silicon provenance.
DECODE_ANCHORS = {
    QWEN_DENSE: (2478.950, {"logits": 983.4476034, "s0.l0.gate_up": 327.8336000,
                            "s0.l0.down": 163.9344485, "s0.l0.qkv": 65.5920485}),
    QWEN_MOE: (1022.794, {"logits": 631.9745747, "s0.l0.expert_up": 32.7228895,
                           "s0.l0.expert_reduce": 19.5897024, "logits_gather": 19.3978278}),
    DEEPSEEK: (3195.880, {"logits": 1039.3296190, "s0.l3.expert_up": 225.6529874,
                          "s0.l3.expert_down": 156.6647573, "s0.l0.gate_up": 132.6443638}),
    KIMI: (1256.872, {"logits": 212.6723613, "s0.l1.expert_up": 200.2448392,
                      "s0.l1.expert_down": 128.1635930, "s0.l0.linear_qkvbfg_a": 117.3595957}),
}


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


def _prepare_matrix(workload, origin, case, request):
    arm = ParallelArmSpec.create(arm_id=f"tp{workload.tp}-ep{workload.ep}", dp=workload.dp,
                          tp=workload.tp, pp=1, ep=workload.ep, num_devices=Slot.of(workload.tp * workload.dp))
    nominal = HardwareNominalSpec.from_ascend_profile(workload.chip, profiles()[workload.chip])
    spec = MatrixSpec.create(models=(workload.model,), skus=(workload.chip,), phases=(request.phase,),
                      seq_min=workload.seq_len, seq_max=workload.seq_len,
                      anchor_ladder=(workload.seq_len,), auto_physical_cliffs=False, parallel_arms=(arm,))
    rows, reverse, keys, step, dag = matrix_projection.project_matrix_cell(
        origin.bundle, parsed_case=case, topology=Topology(case.machine, case.runtime.parallel), step_req=request, cell_id=origin.bundle.case_digest,
        model_id=workload.model, sku=workload.chip, nominal_spec=nominal,
        phase=request.phase, seq_len=workload.seq_len, cliff_kind="anchor", concurrency=workload.batch,
        arm=arm, arm_display_id=arm.arm_id, stage="before",
    )
    manifest = matrix_projection.finalize_operator_matrix_manifest(
        spec=spec, nominal_specs={workload.chip: nominal}, cliffs=(), hbm_receipts=(), rows=rows,
        step_summaries=(step,), reverse_index=reverse, canonical_keys=keys, step_dags={step.cell_id: dag},
    )
    prepared = reporting.prepare_operator_matrix_export(manifest, include_fabric=False, emit_bench_plan=True)
    return prepared, manifest


def _check_pointwise_anchors(perf, bundle, anchors):
    step_us, expected_ops = anchors
    by_op = {row.occurrence.op_id: row for row in bundle.operators}
    deltas = []
    for op_id, expected in expected_ops.items():
        row = by_op[op_id]
        deltas.append({"op_id": op_id, "expected_us": expected, "actual_us": row.dur_us,
                       "delta_pct": (row.dur_us - expected) / expected * 100,
                       "bottleneck": row.dominant_bound, "recipe": row.recipe})
    deltas.sort(key=lambda row: abs(row["delta_pct"]), reverse=True)
    perf.observe("top_operator_deltas", deltas, culprit="decode/lowered operator attribution")
    for row in deltas:
        perf.check("predicted_us", row["expected_us"], row["actual_us"], relation="close", rel=0.005,
                   culprit=f"{row['bottleneck']}: {row['op_id']}/{row['recipe']}", details=deltas)
    perf.check("step_predicted_us", step_us, bundle.step_span_us, relation="close", rel=0.005,
               culprit="decode/critical path", details=deltas)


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
    perf.check("matrix_step_us", bundle.step_span_us, manifest.step_summaries[0].sim_step_us,
               relation="close", abs_tol=0.001, culprit="serialization: operator-by-case step")
    matrix_files = tuple(directory.glob("models/*/Operator_Breakdown.xlsx"))
    perf.check("matrix_workbook_count", 1, len(matrix_files), culprit="serialization: operator-by-case")
    with ZipFile(matrix_files[0]) as matrix:
        perf.check("matrix_ooxml_integrity", None, matrix.testzip(), culprit="serialization: matrix CRC")
    perf.check("blind_plan_count", 1, len(summary.bench_plan_paths), culprit="serialization: matrix plan")
    raw = Path(summary.bench_plan_paths[0]).read_bytes()
    blind = read_bench_plan(raw, blind=True)
    perf.check("blind_plan_schema", "mindie-bench-plan/2", blind.source_schema, culprit="serialization: bench plan")
    # Within this SKU the plan names the first representative of each acquisition key.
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


@pytest.mark.parametrize("workload", tuple(DECODE_ANCHORS), ids=lambda workload: workload.model)
def test_compute_once_origin_and_six_projections(workload, tmp_path, perf):
    perf.scenario(workload)
    with perf.stage("compose"):
        options = {"exclude_optimizations": ("mla_prolog_fusion",)} if workload == DEEPSEEK else {}
        case = workload.compose(**options)
        perf.observe("compose_options", options, culprit="serve stack declaration")
        out = guard_resource_write(tmp_path)
    request = StepRequest("decode", tokens=1, context=workload.seq_len,
                          sequences=workload.batch, scope="model")
    with perf.stage("decode/evaluate_at_origin", budget_ms=8000):
        origin = api.evaluate_origin(case, request=request)
        bundle = api.build_export_bundle(origin)
        perf.check("origin_graph_identity", origin.evaluation.graph_sha256, bundle.graph_id,
                   culprit="serialization: evaluation receipt graph")
        perf.check("origin_step_ns", origin.evaluation.step_metrics.duration_ns, bundle.step_span_ns,
                   culprit="compute: evaluation receipt")
        perf.check("step_l_star_ns", bundle.step_span_ns, bundle.step_l_star_ns, relation="le",
                   culprit="compute: step physical floor")
        _check_pointwise_anchors(perf, bundle, DECODE_ANCHORS[workload])
        perf.observe("predicted_stage_breakdown_us", bundle.exposed_breakdown_us,
                     culprit="decode/stage exposed work", details=bundle.bottleneck_mix)
    with perf.stage("decode/prepare_operator_by_case", budget_ms=4000):
        prepared, manifest = _prepare_matrix(workload, origin, case, request)
    workbook = out / "report.xlsx"
    brief_path = out / "agent_brief.json"
    _run_projection(perf, "xlsx-and-brief", lambda: api.export_comparison_xlsx(
        origin, workbook, agent_brief_path=brief_path))
    _verify_xlsx(perf, workbook, bundle.step_span_us)
    brief = brief_path.read_bytes()
    perf.check("brief_bytes", 8192, len(brief), relation="lt", culprit="serialization: agent_brief.json")
    perf.check("brief_step_ms", bundle.step_span_us / 1000,
               json.loads(brief)["kpis"]["step_span_ns"] / 1_000_000, relation="close",
               culprit="serialization: agent_brief.json after step")

    trace = out / "trace_view.json"
    trace_summary = _run_projection(perf, "trace_view", lambda: api.export_msprof_trace(origin, trace))
    events = json.loads(trace.read_bytes())
    perf.check("trace_event_count", trace_summary.total_events, len(events), culprit="serialization: trace_view.json")
    step = next(event for event in events if event["name"] == "mindie_sim_step_receipt")
    perf.check("trace_step_span_ns", bundle.step_span_ns, step["args"]["step_span_ns"], culprit="trace step receipt")
    perf.check("trace_graph_identity", bundle.graph_id, trace_summary.graph_id, culprit="serialization: trace graph")
    output = _run_projection(perf, "html", lambda: api.export_html_report(origin, out / "report.html"))
    perf.check("html_step_label", True, str(bundle.step_span_us) in output.read_text(encoding="utf-8"),
               culprit="serialization: HTML step duration")
    matrix = _run_projection(perf, "operator-by-case-and-blind-plan", lambda: api.export_operator_matrix(
        prepared, out / "matrix", emit_bench_plan_dir=out / "plans"))
    _verify_matrix_plan(perf, matrix, manifest, bundle, out / "matrix")


@pytest.mark.parametrize("disaggregated", [False, True], ids=["colocated", "pd"])
def test_qwen_serving_requests_and_study_cut(disaggregated, perf):
    workload = QWEN_DENSE
    perf.scenario(workload)
    with perf.stage("compose"):
        case = workload.compose()
        if disaggregated:
            pd = {**case.to_dict(), "pools": {"prefill": {}, "decode": {}},
                  "connector": {"bytes_per_s": 12.5e9}}
    with perf.stage("predict_pd" if disaggregated else "predict"):
        result = (predict_pd(pd, trace_limit=0, event_limit=0) if disaggregated
                  else predict(case, trace_limit=0, event_limit=0))
        perf.check("serving_status", "modeled", result["status"], culprit="serving scheduler")
        metrics = result["metrics"]
        perf.check("served_requests", workload.batch, metrics["served_requests"], culprit="serving scheduler")
        perf.check("output_tokens", workload.batch * 4, metrics["output_tokens"], culprit="decode/token accounting")
        for request in result["requests"]:
            op = request["request_id"]
            perf.check("committed_tokens", 4, request.get("committed_tokens", request["generated_tokens"]),
                       culprit=f"decode/{op}")
            perf.check("ttft_ms", 5.3685530239, request["ttft_ms"], relation="close", rel=0.005,
                       culprit=f"prefill/{op}")
            tpot_ms = 3.0235710044 if disaggregated else 2.9117228977
            perf.check("tpot_ms", tpot_ms, request["tpot_ms"], relation="close", rel=0.005,
                       culprit=f"decode/{op}")
            perf.check("e2e_ms", request["ttft_ms"] + 3 * request["tpot_ms"], request["e2e_ms"],
                       relation="close", culprit=f"serving/{op}")
        if disaggregated:
            execution = result["execution"]
            perf.check("kv_handoffs", workload.batch, execution["handoffs"], culprit="comm: P/D KV handoffs")
            perf.check("kv_handoff_bytes", 0, execution["handoff_bytes"], relation="gt", culprit="comm: P/D KV")
    with perf.stage("study/decode"):
        study_result = study([{"id": workload.model, "case": case}], [
            {"id": "decode", "phase": "decode", "tokens": 1, "context": workload.seq_len,
             "sequences": workload.batch},
        ], level="graph", include_submission=True)
        perf.check("study_status", "completed", study_result["status"], culprit="study graph evaluation")
        point = study_result["evaluations"][0]
        perf.check("study_decode_us", DECODE_ANCHORS[workload][0], point["duration_ms"] * 1000,
                   relation="close", abs_tol=0.001, culprit="study/decode submitted graph")


def test_law5_rotary_and_sparse_remap_builder_identity():
    assert matrix_projection.resolve_builder_strict(
        "elementwise", "v41_partial_rotary", "", ("bf16",),
    ) == ("rotary_embedding", "torch_npu.npu_rotary_mul")
    remap = matrix_projection.resolve_builder_strict(
        "elementwise", "sparse_index_remap", "_remap_sort", ("int32",),
    )
    assert remap == ("vector_pack_indices", "_remap_sort")
    assert matrix_projection.resolve_abi_backend(*remap) == "triton"
