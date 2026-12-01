# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression cases for shared rewrite identity, stack pins, and PD sizing."""
from __future__ import annotations

import ast
from dataclasses import replace

import pytest
from mindie_agent.sim import api
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.optimization.ladder import solve_target_step_receipt
from mindie_agent.sim.prediction.spine import default_spine
from mindie_agent.sim.rewrite.oracle import ScenarioRequest, prepare_scenario
from mindie_agent.sim.schema.step import LoweringRequest, StepRequest
from mindie_agent.sim.sweep.pd import (
    _archetype_weighted_step_ms,
    _lower_prepared_step_graphs,
    sweep_pd_disaggregation_ratios,
)
from scripts.ci.check_sim_hub_dag import (
    REPO_ROOT,
    SIM_PATH,
    ancestor_packages,
    extract,
    layer_for,
    module_name,
    tarjan,
    within,
)


def test_rewrite_oracle_shares_step_graph_id_and_semantic_regions():
    case = api.compose_case("qwen3-32b", "a5", options={"layers": 1, "quant": "bf16"})
    step = StepRequest(phase="decode", context=128)
    spine = default_spine()
    sc, qp, lp = resolve_step_contracts(case, step)
    prepared = spine.lower(
        case, LoweringRequest(step=step), scenario_contract=sc,
        runtime_quant_plan=qp, stack_lowering_plan=lp,
    )
    evaluated = api.evaluate_step(case, step)
    dossier = prepare_scenario(ScenarioRequest(case, step), spine=spine)
    scenario = dossier.resolved
    assert scenario.mainline_step.graph.executable == prepared.graph.executable
    assert scenario.mainline_step.graph_id == dossier.mainline_eval.graph_id == evaluated.graph_id
    assert prepared.semantic_regions
    assert scenario.mainline_step.semantic_regions == prepared.semantic_regions
    assert scenario.atomic_step.semantic_regions == scenario.semantic_regions


@pytest.mark.parametrize("caller_origins", [{}, {"lowerings.rmsnorm": "caller"}])
def test_raw_eager_ladder_and_oracle_share_the_caller_pin(caller_origins):
    case = api.compose_case("qwen3-32b", "a5", options={"layers": 1, "quant": "bf16"})
    pin = {"implementation": "mindie_sd_adalayernorm", "options": {"soc_family": "Ascend950"}}
    metadata = dict(case.runtime.metadata)
    metadata["recipe_binding_origins"] = {
        **metadata.get("recipe_binding_origins", {}), **caller_origins,
    }
    kernels = dict(case.runtime.kernels)
    kernels["lowerings"] = {**kernels.get("lowerings", {}), "rmsnorm": pin}
    case = replace(case, runtime=replace(case.runtime, kernels=kernels, metadata=tuple(metadata.items())))
    step = StepRequest(phase="decode", context=128)
    dossier = prepare_scenario(ScenarioRequest(case, step, "raw-eager"))
    ladder = solve_target_step_receipt(case, step, stack_id="raw-eager", stack_track="eager", max_trials=1)
    assert dossier.resolved.atomic_step.case.runtime.kernels["lowerings"]["rmsnorm"] == pin
    assert dossier.resolved.mainline_step.case.runtime.kernels["lowerings"]["rmsnorm"] == pin
    assert ladder.stages[0].step_eval.graph_id == dossier.unmerge_eval.graph_id
    assert ladder.stages[0].step_eval.effective_case.runtime.kernels["lowerings"]["rmsnorm"] == pin
    assert case.runtime.kernels["lowerings"]["rmsnorm"] == pin


def test_pd_cohort_replays_the_deepseek_executable_graph():
    case = api.compose_case("deepseek-v3.2", "a5", options={"layers": 4, "tp": 8, "ep": 8})
    geometry = dict(phase="decode", tokens=1, context=128, sequences=1, scope="model")
    graphs, prepared = _lower_prepared_step_graphs(case, **geometry)
    unfused = prepared.graph.target_graphs[0]
    assert graphs[0] != unfused
    assert any("mla_prolog" in op.op_id for op in graphs[0] if op not in unfused)
    evaluated = api.evaluate_step(case, StepRequest(**geometry))
    assert _archetype_weighted_step_ms(case, **geometry) == pytest.approx(evaluated.span_ms, rel=1e-5)


@pytest.mark.parametrize("boundary", ["prefill_commit", "post_handoff_commit"])
def test_pd_blocking_transfer_uses_the_selected_commit_boundary(boundary):
    options = dict(layers=1, tp=2, prompt_tokens=32, output_tokens=2, quant="bf16", kv_cache_dtype="bf16")
    prefill = api.compose_case("qwen3-32b", "a3", options={**options, "role": "pd_prefill", "ttft_slo_ms": 100})
    decode = api.compose_case("qwen3-32b", "a3", options={**options, "role": "pd_decode", "tpot_slo_ms": 100})
    sweep = dict(total_dies=4, prompt_tokens=32, output_tokens=2, tpot_sla_ms=100, max_sequences_per_dp=1,
                 first_token_boundary=boundary)
    slow = sweep_pd_disaggregation_ratios(prefill, decode, **sweep, ttft_sla_ms=100, kv_transfer_bw_gbps=12.5)
    fast = sweep_pd_disaggregation_ratios(prefill, decode, **sweep, ttft_sla_ms=100, kv_transfer_bw_gbps=25)
    slow_ttft = slow["prefill_instance"]["effective_ttft_ms"]
    fast_ttft = fast["prefill_instance"]["effective_ttft_ms"]
    for result in (slow, fast):
        p = result["prefill_instance"]
        exposed = result["exposed_kv_handoff_ms"]
        assert exposed > 0
        ttft_kv = exposed if boundary == "post_handoff_commit" else 0
        assert p["ttft_kv_handoff_ms"] == pytest.approx(ttft_kv)
        assert p["effective_ttft_ms"] == pytest.approx(p["step_ms"] + ttft_kv)
        assert result["first_decode_itl_ms"] == pytest.approx(result["decode_step_ms"] + exposed - ttft_kv)
        assert result["handoff_tpot_ms"] == pytest.approx(exposed - ttft_kv)
    if boundary == "post_handoff_commit":
        assert slow_ttft > fast_ttft
        gate = (slow_ttft + fast_ttft) / 2
    else:
        assert slow_ttft == fast_ttft
        assert slow["first_decode_itl_ms"] > fast["first_decode_itl_ms"]
        gate = slow_ttft
    for bw, expected in ((12.5, boundary == "prefill_commit"), (25, True)):
        result = sweep_pd_disaggregation_ratios(prefill, decode, **sweep, ttft_sla_ms=gate, kv_transfer_bw_gbps=bw)
        assert result["prefill_instance"]["ttft_sla_ok"] is expected


def test_l5_internal_imports_are_acyclic():
    modules = {module_name(path, REPO_ROOT): path for path in (REPO_ROOT / SIM_PATH).rglob("*.py")}
    l5 = {name: path for name, path in modules.items() if layer_for(path.relative_to(REPO_ROOT / SIM_PATH).as_posix()) == 5}
    packages = {name for name, path in l5.items() if path.name == "__init__.py"}
    graph = {name: set() for name in l5}
    for name, path in l5.items():
        edges, _ = extract(ast.parse(path.read_bytes()), name, path, modules.keys())
        for edge in edges:
            if edge.dst in l5:
                graph[name].add(edge.dst)
            graph[name].update(pkg for pkg in ancestor_packages(edge.dst, packages) if not within(name, pkg))
            if edge.dst == "mindie_agent.sim.prediction.spine":
                assert path.name in {"_spine.py", "verify.py"}
    assert all(len(group) == 1 and group[0] not in graph[group[0]] for group in tarjan(graph))
