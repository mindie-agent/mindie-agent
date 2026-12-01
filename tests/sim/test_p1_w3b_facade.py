# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for the public workflow facade and its CLI routes."""
from __future__ import annotations

import ast
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.catalog.checkpoint_reader import list_curated_checkpoint_ids
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.primitives.loader import default_primitives_dir, load_manifest
from mindie_agent.sim.public import compose_case
from mindie_agent.sim.public.calibration_bundle import load_bound_primitives
from mindie_agent.sim.public.errors import UnmodeledCapabilityError
from mindie_agent.sim.public.workflow_facade import (
    export_one_layer_probe_plan,
    load_calibration_bundle,
    normalize_hardware_probe,
    reconcile_calibration_bundle,
    render_stack_launch_config,
    screen_candidate_public,
    solve_deployment_public,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.common import (
    UnmodeledCapabilityError as SchemaUnmodeledCapabilityError,
)
from mindie_agent.sim.schema.step import StepRequest
from scripts.ci.check_sim_hub_dag import (
    SIM,
    SIM_PATH,
    ancestor_packages,
    audit,
    extract,
    module_name,
    tarjan,
    within,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = list_curated_checkpoint_ids()


def test_facade_size_and_exception_identity():
    facade = ROOT / "mindie_agent" / "sim" / "public" / "workflow_facade.py"
    assert len(facade.read_text(encoding="utf-8").splitlines()) < 900
    assert UnmodeledCapabilityError is SchemaUnmodeledCapabilityError


def test_curated_inventory_size():
    assert len(CHECKPOINTS) == 71


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_curated_checkpoint_composes_with_identity(checkpoint):
    case = compose_case(checkpoint)
    assert dict(case.model.metadata)["checkpoint_repo_id"] == checkpoint


@pytest.mark.parametrize(("alias", "sku", "node_width", "hbm_gib"), [
    ("a5-server-dt", "Ascend950DT_9581", 8, 144),
    ("a5-pod-pr", "Ascend950PR_9579", 64, 128),
    ("a5-server-pr-pcie-16p", "Ascend950PR_9579", 16, 128),
    ("Ascend910_9381", "Ascend910_9381", 8, 64),
    ("Ascend910_9382", "Ascend910_9382", 8, 64),
])
def test_probe_uses_canonical_hardware(alias, sku, node_width, hbm_gib):
    hw = normalize_hardware_probe(alias)
    case = compose_case("qwen3-32b", alias, options={"layers": 1, "num_devices": 16})
    assert hw["sku"] == case.machine.sku == sku
    assert hw["die_count_per_node"] == case.machine.physical_ranks_per_node == node_width
    assert hw["hbm_gib"] == hbm_gib


def test_pd_render_decodes_each_role_independently():
    result = render_stack_launch_config({
        "model": "qwen3-32b", "sku": "a3", "deployment_mode": "pd_disaggregated",
        "prefill_parallel": {"tp": 2, "dp": 1},
        "decode_parallel": {"tp": 4, "dp": 2},
        "prefill_runtime_binding": {"ascend_rt_visible_devices": "0,1", "port": 31000},
        "decode_runtime_binding": {"ascend_rt_visible_devices": "2,3,4,5,6,7,8,9", "port": 31001},
    })
    assert result["codec_verified"]
    for role, tp, dp, port, devices in (
        ("prefill", 2, 1, 31000, "0,1"), ("decode", 4, 2, 31001, "2,3,4,5,6,7,8,9"),
    ):
        script = result["scripts"][role]
        assert f"--tensor-parallel-size {tp}" in script
        assert f"--data-parallel-size {dp}" in script
        assert f"--port {port}" in script
        assert f'ASCEND_RT_VISIBLE_DEVICES="{devices}"' in script
        assert "--deployment-mode pd_disaggregated" not in script


def test_one_layer_summary_declares_probe_scope():
    result = export_one_layer_probe_plan("qwen3-32b", sku="a3", input_len=32, output_len=8)
    assert result["schema"] == "mindie-sim.one-layer-probe-summary/1"
    assert result["timing_free"]
    assert [(row["phase"], row["scope"]) for row in result["cases"]] == [
        ("prefill", "model"), ("decode", "model"),
    ]
    assert all(row["graph_id"] for row in result["cases"])


def test_l0_calibration_normalizes_milliseconds_and_qualifies_rows(tmp_path):
    shard = tmp_path / "observations.jsonl"
    row = {
        "schema": "mindie-bench-observation/2", "duration_ms": 0.020, "baseline_us": 20,
        "qualified": True, "timing_mode": "aclgraph", "boundary": "device_kernel",
    }
    shard.write_text("\n".join(map(json.dumps, [
        row, {**row, "qualified": False}, {**row, "timing_mode": "host_fallback"},
        {**row, "boundary": "host"},
    ])), encoding="utf-8")
    manifest = tmp_path / "calibration_bundle.v1.json"
    manifest.write_text(json.dumps({
        "schema": "mindie-calibration-bundle/1", "target_stack": {"sku": "Ascend910_9392"},
        "empirical_summary": {"l0_families": {"matmul": {"artifact": shard.name}}},
    }), encoding="utf-8")
    alignment = reconcile_calibration_bundle(manifest)["sim_alignment"]
    assert alignment["sample_count"] == 1
    assert alignment["overall_mape_pct"] == 0


def test_unqualified_fabric_is_diagnostic_only():
    sku = "Ascend910_9392"
    bundle = load_calibration_bundle({
        "schema": "mindie-calibration-bundle/1", "target_stack": {"sku": sku},
        "fabric_profile": {"status": "partial", "usable_for_link_override": False,
                           "tiers": {"intra_node": {"beta_ns_per_byte": 0.025}}},
    }, target_sku=sku)
    assert bundle["fabric_profile"] is None
    assert bundle["warnings"] == ["fabric_fit_unqualified"]


def test_primitive_binding_verifies_bundle_members(tmp_path, monkeypatch):
    sku = "Ascend950DT_9582"
    primitives = tmp_path / "primitives"
    primitives.mkdir()
    manifest = load_manifest()
    entry = manifest["tables"][sku]
    manifest["tables"] = {sku: entry}
    manifest_path = primitives / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    table_path = primitives / entry["file"]
    table_path.write_bytes((default_primitives_dir() / entry["file"]).read_bytes())
    bundle = {
        "schema": "mindie-calibration-bundle/1", "target_stack": {"sku": sku},
        "sim_alignment": {"overlay_refs": {"primitives_overlay_dir": "primitives"}},
        "artifacts": [
            {"path": path.relative_to(tmp_path).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in (manifest_path, table_path)
        ],
    }
    encoded = json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    bundle["bundle_sha256"] = sha256(encoded.encode("ascii")).hexdigest()
    bundle_path = tmp_path / "calibration_bundle.v1.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    loaded = load_calibration_bundle(bundle_path, target_sku=sku)
    table = load_bound_primitives(loaded)
    assert table.sku == sku
    case = compose_case("qwen3-8b", sku, options={"layers": 1})
    spine = CanonicalOriginSpine(case, primitive_table=table)
    hardware = spine.resolve_environment(StepRequest("decode", tokens=1, context=64)).hardware
    assert hardware.primitive_binding.mode == "sealed_overlay"
    assert hardware.primitive_binding.manifest_sha256 == bundle["bundle_sha256"]
    assert hardware.primitive_binding.bands == table.binding_bands()

    evaluation_context = CanonicalOriginSpine.EvaluationContext
    create = evaluation_context.create
    sources = []

    def capture_primitive_source(_cls, *args, **kwargs):
        context = create(*args, **kwargs)
        bound_table = context.bindings.primitive_table
        if bound_table is not None:
            sources.append(bound_table.source)
        return context

    with monkeypatch.context() as patch:
        patch.setattr(evaluation_context, "create", classmethod(capture_primitive_source))
        result = solve_deployment_public(
            "qwen3-32b", sku=sku, calibration_bundle=bundle_path, mode="simulation",
            num_devices=1, layers=1, prompt_tokens=32, output_tokens=8,
            tpot_slo_ms=50.0, max_sequences_per_dp=1, pinned_parallel={"tp": 1},
            granted_workers=1,
        )
    assert result["recommended_deployment"]["feasible"]
    assert result["calibration_overlay"]["applied"]
    assert sources and all(source == table.source for source in sources)
    assert CanonicalOriginSpine.primitive_table_for_call() is None

    table_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ModelingError, match="calibration_bundle_member_sha256_mismatch"):
        load_bound_primitives(loaded)
    with pytest.raises(ModelingError, match="calibration_bundle_member_sha256_mismatch"):
        load_calibration_bundle(bundle_path, target_sku=sku)


def test_screen_projects_timing_and_memory_from_model_scope():
    candidate = {
        "model": "qwen3.5-27b", "sku": "a5", "layers": 2, "tp": 2,
        "input_len": 128, "batch_size": 2,
        "extra_knobs": {"mtp_proposal_tokens": 2, "mtp_acceptance_length": 2.0},
    }
    result = screen_candidate_public(candidate, metric_name="tps_per_die", direction="maximize")
    metrics = result["metrics"]
    assert result["hbm_feasible"]
    assert result["predicted_metric"] == pytest.approx(metrics["throughput_tok_s"] / 2, abs=0.0001)
    assert metrics["step_ms"] == pytest.approx(2 * metrics["tpot_ms"], abs=0.00001)


def test_decode_context_parallel_shares_tensor_parallel_dies():
    result = screen_candidate_public({
        "model": "qwen3-32b", "sku": "a3", "layers": 1, "tp": 16, "dcp": 2, "input_len": 32,
    }, metric_name="tps_per_die", direction="maximize")
    assert result["hbm_feasible"]
    assert result["predicted_metric"] == pytest.approx(
        result["metrics"]["throughput_tok_s"] / 16, abs=0.00001,
    )


def test_former_cli_coverage_onboarding_components_are_acyclic():
    report = audit(ROOT, "hub")
    assert not report["scan_errors"]
    components = report["hub_sccs"]
    assert not any(m == f"{SIM}.cli" or m.startswith(f"{SIM}.cli.") for scc in components for m in scc)
    assert not any(m.startswith((f"{SIM}.coverage", f"{SIM}.onboarding")) for scc in components for m in scc)


def test_owned_facade_import_graph_is_acyclic():
    paths = {module_name(path, ROOT): path for path in (ROOT / SIM_PATH).rglob("*.py")}
    packages = {module for module, path in paths.items() if path.name == "__init__.py" and module != SIM}
    prefixes = tuple(f"{SIM}.{name}" for name in ("cli", "public", "coverage", "onboarding"))
    standalone = {SIM, *(f"{SIM}.{name}" for name in ("api", "study", "sku_comparison", "runtime_advisor"))}
    graph = {name: set() for name in paths if name in standalone or name.startswith(prefixes)}
    for name, targets in graph.items():
        path = paths[name]
        imports, _ = extract(ast.parse(path.read_bytes()), name, path, set(paths))
        for edge in imports:
            if edge.dst in graph:
                targets.add(edge.dst)
            if edge.dst in paths:
                targets.update(pkg for pkg in ancestor_packages(edge.dst, packages)
                               if pkg in graph and not within(name, pkg))
    assert all(len(group) == 1 and group[0] not in graph[group[0]] for group in tarjan(graph))


def _sim(*args):
    return run_owned(ProcessSpec((sys.executable, "-m", "mindie_agent", "sim", *args),
                                 Deadline.from_timeout(10), cwd=ROOT))


def test_cli_help_and_quickstart():
    help_result = _sim("--help")
    assert help_result.exit_code == 0, help_result.stderr
    assert b"MindIE-Sim" in help_result.stdout
    result = _sim("quickstart", "--json")
    assert result.exit_code == 0, result.stderr
    assert all(row["cmd"].startswith("mindie sim ") for row in json.loads(result.stdout)["golden_commands"])


@pytest.mark.parametrize(("route", "options"), [
    (("obs", "scoreboard"), {"--inventory", "--captures", "--ledger", "--output"}),
    (("structure",), {"--phase", "--tokens", "--scope"}),
    (("inspect", "structure"), {"--phase", "--tokens", "--scope"}),
    (("compare", "cohorts"), {"--output"}),
    (("obs", "subgraph-parity"), {"--offline-a3", "--offline-a5"}),
    (("obs", "bench-packets"), {"--receipts", "--predictions", "--out"}),
    (("obs", "reconcile-campaign"), {"--campaign", "--integrity-only", "--out"}),
    (("obs", "diff-campaigns"), {"--baseline", "--candidate"}),
])
def test_delegated_cli_schema_uses_leaf_options(route, options):
    result = _sim(*route, "--schema")
    assert result.exit_code == 0, result.stderr
    schema = json.loads(result.stdout)
    assert options <= {row["name"] for row in schema["options"]}
    help_result = _sim(*route, "--help")
    assert help_result.exit_code == 0, help_result.stderr
    flags = {flag for option in schema["options"] for flag in option["flags"] if flag.startswith("--")}
    assert flags == set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", help_result.stdout.decode())) - {"--help"}
