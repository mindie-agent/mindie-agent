# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE. See the Mulan PSL v2 for more details.

import ast
from pathlib import Path

import pytest
from mindie_agent.sim import target_operators
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.compose.operator_defaults import (
    _verify_mqsmla_decode_abi,
    mqsmla_abi_admission_reason,
)
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.network.analysis import analyze_network_efficiency
from mindie_agent.sim.prediction.operators.paged_mla.mqsmla import verify_mqsmla_abi
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec
from scripts.ci.check_sim_hub_dag import (
    SIM,
    ancestor_packages,
    audit,
    extract,
    module_name,
    tarjan,
    within,
)

pytestmark = pytest.mark.tier0
_ROOT = Path(__file__).resolve().parents[2]


# This scan parses the entire simulator, unlike the per-package graph checks.
@pytest.mark.case_timeout(30)
def test_cleaned_modules_have_zero_forbidden_edges():
    report = audit(_ROOT, "hub")
    cleaned = (
        "compose.operator_defaults",
        "schema",
        "prediction.program",
        "prediction.network.sla",
        "prediction.network.unmodeled_gate",
        "templates.catlass_catalog",
    )
    assert not report["scan_errors"]
    assert not [
        edge
        for edge in report["forbidden_edges"]
        if any(within(edge["src"], f"{SIM}.{module}") for module in cleaned)
    ]


@pytest.mark.parametrize("package", ["schema", "prediction.program"])
def test_package_induced_graph_has_no_internal_scc(package):
    directory = _ROOT.joinpath(*SIM.split("."), *package.split("."))
    paths = {module_name(path, _ROOT): path for path in directory.rglob("*.py")}
    packages = {name for name, path in paths.items() if path.name == "__init__.py"}
    graph = {name: set() for name in paths}
    for name, path in paths.items():
        edges, _ = extract(ast.parse(path.read_bytes()), name, path, set(paths))
        for edge in edges:
            if edge.dst in paths:
                graph[name].add(edge.dst)
                graph[name].update(
                    package for package in ancestor_packages(edge.dst, packages)
                    if not within(name, package)
                )
    assert not [group for group in tarjan(graph) if len(group) > 1 or group[0] in graph[group[0]]]


@pytest.mark.parametrize(("mode", "heads", "compressed", "topk", "track"), [
    (None, 64, False, 0, "shipping"),
    (None, 64, True, 512, "proposed"),
    (0, 16, False, 0, "shipping"),
    (1, 16, True, 512, "shipping"),
    (2, 8, True, 0, "shipping"),
])
def test_mqsmla_default_probe_matches_the_runtime_abi(mode, heads, compressed, topk, track):
    geometry = {
        "soc_arch": "A5",
        "sku_id": "ascend950dt_9582",
        "quant_mode": mode,
        "heads": heads,
        "compressed_cache": compressed,
        "topk": topk,
        "page_size": 128,
        "pr_track": track,
    }
    default = _verify_mqsmla_decode_abi(**geometry, track_spec=None, manifest_bindings=())
    runtime = verify_mqsmla_abi(**geometry, active_q=1, batch=1, topk_present=bool(topk))
    assert default == runtime


def test_mqsmla_default_rejects_oversized_dsl_pages():
    plan = LayerPlan(index=0, num_heads=64)
    assert mqsmla_abi_admission_reason(arch="a5", tp=1, layer_plans=(plan,), page_size=2048) == (
        "mqsmla_dsl_page_size_exceeds_limit:2048>1024"
    )


def test_composed_pcp_decode_ablation_controls_rank_policy():
    options = dict(hardware="Ascend950DT_9582", tp=2, ep=2, pcp=2, layers=3,
                   feature_track="proposed", _stack_phase="decode")
    enabled = compose_case("deepseek-v4.1-flash", **options)["runtime"]
    excluded = compose_case(
        "deepseek-v4.1-flash", **options, exclude_optimizations=("pcp_decode_request_sharding",),
    )["runtime"]
    assert enabled["metadata"]["pcp_decode_request_sharding"] is True
    assert "pcp_decode_request_sharding" not in excluded["metadata"]
    assert ParallelSpec.from_mapping(enabled["parallel"]).pcp_shard_decode_requests
    assert not ParallelSpec.from_mapping(excluded["parallel"]).pcp_shard_decode_requests


def test_dense_mla_dcp_query_gather_ablation_uses_replicated_q():
    options = dict(hardware="a3", tp=2, dcp=2, layers=1, _stack_phase="decode")
    enabled = decode_case(compose_case("deepseek-v3", **options))
    excluded = decode_case(compose_case(
        "deepseek-v3", **options, exclude_optimizations=("universal_dcp_query_gather",),
    ))
    for case, replicate in ((enabled, False), (excluded, True)):
        ops = target_operators(case, phase="decode", tokens=1, context=256, scope="body")
        assert any(op.op_id.endswith(".dcp_query_allgather") for op in ops) is not replicate
        assert Memory(case).dcp_q_replicate is replicate


def test_efficiency_still_prices_a_composed_case():
    case = compose_case("deepseek-v3.2-prune-3l", hardware="a3", layers=1, feature_track="eager")
    report = analyze_network_efficiency(case, phase="decode", tokens=1, context=16, sequences=1)
    assert report["graph_duration_ms"] > 0
    assert 0 < report["network_mbu"] <= 1


def test_retired_feature_mechanisms_are_absent_from_both_catalogs():
    import json

    from mindie_agent.sim.feature_mechanisms import source_mechanisms

    retired = {
        "add_rmsnorm_quant_materialize_all", "dspark_static_kernel_allowlist",
        "gdn_strided_gate_zero_copy", "in_kernel_gdn_decode_gate",
        "keypool_int8_indexer", "kv_quant_sfa_scale_precompute", "msa_index_score_v2_topk",
        "packed_projection_zero_copy", "qsa_gbsa_prologue_fusion",
        "region_gbsa_qkvg_indexer_fusion", "text_gated_residual_fusion",
    }
    manifest = _ROOT / "mindie_agent/sim/_data/stacks/vllm_ascend.json"
    assert retired.isdisjoint(record["mechanism_id"] for record in json.loads(manifest.read_bytes())["bindings"])
    assert retired.isdisjoint(mechanism.id for mechanism in source_mechanisms())
