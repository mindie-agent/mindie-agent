# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for read-only simulator projections."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim import api
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.export.matrix_projection import build_bench_plan
from mindie_agent.sim.export.trace_projection import iter_msprof_trace_events
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.structure import export_structure
from mindie_agent.sim.reporting import prepare_blind_plan
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.structure.receipt import export_evaluated_structure
from scripts.ci.check_sim_hub_dag import audit, within
from tests.perf.conftest import QWEN_DENSE
from tests.perf.test_l3_e2e_serving_and_export import _prepare_matrix

ROOT = Path(__file__).resolve().parents[2]
SIM = "mindie_agent.sim"
PROJECTIONS = ("export", "structure", "structure_values", "structure_contracts", "reporting")
ORIGINS = ("origin_receipt", "trace_receipt", "matrix_origin", "projections", "structure_groups", "spine")


@pytest.fixture(scope="module")
def hub():
    return audit(ROOT, "hub")


def test_evaluated_structure_has_no_forbidden_imports_or_cycle(hub):
    module = f"{SIM}.structure.receipt"
    assert not [edge for edge in hub["forbidden_edges"] if edge["src"] == module]
    assert not [cycle for cycle in hub["hub_sccs"] if module in cycle]


def test_owned_hub_edges_are_zero(hub):
    owned = [f"{SIM}.{name}" for name in PROJECTIONS]
    owned.extend(f"{SIM}.prediction.{name}" for name in ORIGINS)
    violations = [
        (edge["rule"], edge["src"], edge["dst"]) for edge in hub["forbidden_edges"]
        if edge["rule"] in {"D1", "D4", "D5"} and any(within(edge["src"], name) for name in owned)
    ]
    assert not violations


def test_projection_and_origin_have_no_hub_cycle(hub):
    owned = [f"{SIM}.{name}" for name in ("export", "structure", "reporting", "prediction.origin_receipt")]
    assert not [
        cycle for cycle in hub["hub_sccs"]
        if any(within(module, name) for module in cycle for name in owned)
    ]


def test_gqa_structure_uses_compiled_output_and_preserves_receipt(monkeypatch):
    case = compose_case("qwen3-32b", "A5", tp=4, layers=1, prompt_tokens=128, output_tokens=4)
    request = StepRequest("decode", context=128, scope="model")
    spine = CanonicalOriginSpine(case)
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    receipt = spine.evaluate(plan, request.scope)
    legacy = export_structure(case, phase="decode", tokens=1, context=128)

    def unexpected_compute(*args, **kwargs):
        pytest.fail("Evaluated structure called the compiler or evaluator")

    monkeypatch.setattr(CanonicalOriginSpine, "compile_physical_plan", unexpected_compute)
    monkeypatch.setattr(CanonicalOriginSpine, "evaluate", unexpected_compute)
    payload = export_evaluated_structure(graph, plan, receipt)
    assert payload["receipt_sha256"] == receipt.receipt_sha256
    assert payload["logical_graph"]["checkpoint_quant"]["cache_state_abi"]["main_kv_dtype"] == (
        graph.checkpoint_quant.cache_state_abi.main_kv_dtype
    )
    assert payload["logical_graph"]["speculative"]["num_speculative_tokens"] == graph.speculative.num_speculative_tokens
    kernels = payload["physical_plan"]["kernels_by_rank"][0][1]
    kernel = next(row for row in kernels if row["occurrence_key"][-1] == "s0.l0.attention")
    operator = next(row for row in legacy["nodes"] if row["op_id"] == "s0.l0.attention")
    value = next(row for row in operator["values"]["outputs"] if row["output"] == "output")
    assert value["shape"] == kernel["outputs"][0]["logical_shape"]
    assert value["storage_bytes"] == kernel["outputs"][0]["physical_bytes"]
    evaluated = next(row for row in payload["evaluation"]["kernels"]
                     if row["occurrence_key"] == kernel["occurrence_key"])
    assert evaluated["hbm_write_bytes"] == kernel["outputs"][0]["physical_bytes"]
    assert kernel["abi_binding"]["upstream_source_ref"] == next(
        op.abi_binding.upstream_source_ref for _, ops in plan.kernels_by_rank for op in ops
        if op.occurrence_key[-1] == "s0.l0.attention"
    )
    json.dumps(payload, allow_nan=False)
    with pytest.raises(ModelingError, match="structure_receipt_identity_mismatch"):
        export_evaluated_structure(graph, plan, replace(receipt, physical_plan_sha256="wrong"))


def test_matrix_and_blind_plan_preserve_origin_hbm_and_link_utilization():
    workload = QWEN_DENSE
    case = workload.compose()
    request = StepRequest("decode", context=workload.seq_len, sequences=workload.batch, scope="model")
    origin = api.evaluate_origin(case, request=request)
    _, manifest = _prepare_matrix(workload, origin, case, request)
    final = {
        (row.op_id, row.occurrence.replica): row
        for row in origin.bundle.operators if row.occurrence is not None
    }
    divergent = 0
    for row in manifest.rows:
        source = final[row.op_id, row.replica]
        assert row.hbm_total_bytes == round(source.hbm_total_bytes)
        assert row.hbm_read_bytes == round(source.hbm_read_bytes)
        assert row.hbm_write_bytes == round(source.hbm_write_bytes)
        divergent += row.hbm_total_bytes != row.hbm_read_bytes + row.hbm_write_bytes
        if source.dominant_bound == "launch_bound":
            assert row.bound_type == "Latency Bound"
    assert divergent
    summary, = manifest.step_summaries
    assert summary.hbm_bus_util_pct == pytest.approx(origin.bundle.network_mbu, abs=0.0005)
    assert summary.step_sim_link_bu_pct == pytest.approx(origin.bundle.network_link_util, abs=0.0005)
    plan = build_bench_plan(manifest, sku=workload.chip, include_fabric=False)
    cases = json.loads(prepare_blind_plan(plan, manifest))["cases"]
    by_id = {}
    for row in manifest.rows:
        by_id.setdefault(row.bench_case_id, row)
    assert all(case["work_hbm_bytes"] == by_id[case["case_id"]].hbm_total_bytes for case in cases)


def test_folded_trace_projects_exact_occurrence_metrics():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=3, prompt_tokens=128, output_tokens=2)
    origin = api.evaluate_origin(case, request=StepRequest("prefill", tokens=128, scope="model"))
    bundle = origin.bundle
    timelines = dict(bundle.per_layer_timings)
    layer = dict(timelines["target", 2])
    bounds = dict(layer["ops_bound"])
    stored = bounds["qkv.quantize"]
    bounds["qkv.quantize"] = replace(stored, l_star_us=0.625, gap_us=0.125, gap_ratio=1.2)
    timings = dict(layer["ops"])
    timings["qkv.quantize"] = (timings["qkv.quantize"][0], 0.75)
    timelines["target", 2] = {**layer, "ops": timings, "ops_bound": bounds}
    bundle = replace(bundle, per_layer_timings=timelines)
    args, = [
        event["args"] for event in iter_msprof_trace_events(bundle)
        if event.get("cat") == "Kernel" and event["name"].endswith("[qkv.quantize]")
        and event["args"]["Layer"].startswith("Layer 2 ")
    ]
    assert args["Sim Pred (us)"] == 0.75
    assert args["L* Physical Lower Bound (us)"] == 0.625
    assert args["Gap vs L* (us)"] == 0.125
    assert args["Physical-Limit Gap Ratio (T_pred / L*)"] == 1.2
    assert origin.bundle.per_layer_timings["target", 2]["ops_bound"]["qkv.quantize"] == stored


def test_feature_report_includes_every_active_contract_binding():
    case = compose_case(
        "qwen3-32b", "A5", tp=2, sp=True, feature_track="proposed",
        prompt_tokens=128, output_tokens=2, layers=1,
    )
    request = StepRequest("decode", context=128, scope="model")
    _, _, lowering = resolve_step_contracts(case, request)
    track = lowering.track_spec
    assert track is not None
    contract_ids = {binding.mechanism_id for binding in track.active_bindings}
    assert "tp_mc2_overlap" in contract_ids
    existing = {"id": "sequence_parallel", "state": "merged", "notes": "existing detail"}
    stale = {"active_mechanisms": [existing], "feature_track": "proposed"}
    case["runtime"]["metadata"]["feature_track_report"] = stale
    bundle = api.build_export_bundle(case, request=request)
    report = bundle.effective_config["feature_track_report"]
    by_id = {entry["id"]: entry for entry in report["active_mechanisms"]}
    assert contract_ids <= by_id.keys()
    assert by_id["tp_mc2_overlap"]["lowering_pass_id"] == "mm_reduce_scatter_fusion"
    assert by_id["tp_mc2_overlap"]["provenance"]["source_sha256"]
    assert by_id["sequence_parallel"] == existing
    assert stale["active_mechanisms"] == [existing]
