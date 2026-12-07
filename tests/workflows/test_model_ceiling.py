# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for Workflow 3 (`model-ceiling` Phase B): pure-CPU roofline, 4D, Pareto & resume."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    CampaignState,
    WorkflowRunOptions,
    WorkflowType,
)
from mindie_agent.workflows.kernel import CampaignKernel
from mindie_agent.workflows.model_ceiling import (
    CEILING_REPORT_SCHEMA,
    WORKFLOW_TYPE,
    AnalyticalCellOutcome,
    CeilingGridCell,
    CeilingUsageError,
    ResolvedModelTarget,
    build_model_ceiling_campaign_spec,
    render_ceiling_summary_markdown,
    resume_model_ceiling,
    run_model_ceiling,
    validate_ceiling_deployment_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CEILING_PY = REPO_ROOT / "mindie_agent" / "workflows" / "model_ceiling.py"
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"

TINY_SYNTHETIC_MODEL: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 1,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 8192,
    "torch_dtype": "bfloat16",
}


def _cell_errors(kernel: CampaignKernel, campaign_id: str) -> list[tuple[str, str]]:
    units = kernel.inspect(campaign_id, include_attempts=False)["units"]
    return [(unit["last_error_code"], unit["last_error_message"]) for unit in units]


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        st = item.stat()
        mtime = 0 if item.name.endswith("-shm") else st.st_mtime_ns
        snap[str(item.relative_to(root))] = (st.st_size, mtime)
    return snap


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from mindie_agent.core.platform import LocalRamCheckResult
    from mindie_agent.offload import router

    def healthy_ram(*, min_available_bytes):
        return LocalRamCheckResult(True, 48 << 30, min_available_bytes, 64 << 30, "linux")

    monkeypatch.setattr(router, "route_workload", partial(router.route_workload, ram_checker=healthy_ram))
    monkeypatch.setattr(router, "probe_local_environment", lambda **_: router.LocalProbeSnapshot(16, 64, 48))
    iso = tmp_path / "iso"
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "config"),
        ("MINDIE_DATA_HOME", "data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    return iso


@pytest.mark.tier0
def test_model_ceiling_ast_isolation_and_registry() -> None:
    assert WORKFLOW_TYPE is WorkflowType.MODEL_CEILING
    assert CEILING_REPORT_SCHEMA == "mindie-workflow.ceiling-report/1"
    assert DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.MODEL_CEILING)

    source = MODEL_CEILING_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODEL_CEILING_PY))

    forbidden_roots = {"mindie_sim", "mindie_profiler", "torch", "torch_npu", "safetensors", "subprocess"}
    imported_roots: set[str] = set()
    sim_bridge_imported = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
                if alias.name == "mindie_agent.integrations.sim_adapter":
                    sim_bridge_imported = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
            if node.module == "mindie_agent.integrations" and any(a.name == "sim_bridge" for a in node.names):
                sim_bridge_imported = True
            if node.module == "mindie_agent.integrations.sim_adapter":
                sim_bridge_imported = True

    assert imported_roots.isdisjoint(forbidden_roots), (
        f"Forbidden imports in model_ceiling.py: {imported_roots & forbidden_roots}"
    )
    assert sim_bridge_imported, "model_ceiling.py must route sim calls through mindie_agent.integrations.sim_adapter"

@pytest.mark.tier0
def test_domain1_explicit_deployment_mode_and_input_validation(tmp_path: Path) -> None:
    state_dir = tmp_path / "never_created"

    # Domain-1 fail-fast rejects 'auto', empty, None, or invalid mode with exit 2 and 0 writes.
    for bad_mode in ("auto", "", "   ", None, "hybrid"):
        with pytest.raises(CeilingUsageError) as exc_info:
            validate_ceiling_deployment_mode(bad_mode)
        assert exc_info.value.exit_code is ExitCode.USAGE_ERROR
        assert exc_info.value.error_code == "INVALID_DEPLOYMENT_MODE"

    with pytest.raises(CeilingUsageError) as run_exc:
        run_model_ceiling(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode="auto",
            options=WorkflowRunOptions(state_dir=state_dir),
        )
    assert run_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert run_exc.value.error_code == "INVALID_DEPLOYMENT_MODE"
    assert not state_dir.exists()

    # compare_colocated_vs_pd expands cleanly.
    raw, expanded = validate_ceiling_deployment_mode("compare_colocated_vs_pd")
    assert raw == "compare_colocated_vs_pd"
    assert expanded == ("colocated", "pd_disaggregated")

    # Incompatible SLA for prefill-only / decode-only fails closed (exit 2).
    with pytest.raises(CeilingUsageError) as pre_exc:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode="pd_prefill",
            tpot_sla_ms=50.0,
        )
    assert pre_exc.value.error_code == "INVALID_SLA_FOR_MODE"

    with pytest.raises(CeilingUsageError) as dec_exc:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode="pd_decode",
            ttft_sla_ms=1000.0,
        )
    assert dec_exc.value.error_code == "INVALID_SLA_FOR_MODE"

    # Unsupported SKU, bad device count, bad context, bad stack, bad solve mode -> exit 2.
    for bad_kwargs, expected_code in (
        ({"sku": "Ascend310P"}, "UNSUPPORTED_SKU"),
        ({"sku": "Ascend910_9392", "num_devices": 0}, "INVALID_NUM_DEVICES"),
        ({"sku": "Ascend910_9392", "contexts": "bad_ctx"}, "INVALID_CONTEXT"),
        ({"sku": "Ascend910_9392", "stack": "unknown-stack"}, "INVALID_STACK"),
        ({"sku": "Ascend910_9392", "mode": "bogus"}, "INVALID_SOLVE_MODE"),
        ({"sku": "Ascend910_9392", "model": tmp_path / "missing.json"}, "MODEL_PATH_NOT_FOUND"),
    ):
        kw: dict[str, Any] = {"model": TINY_SYNTHETIC_MODEL, **bad_kwargs}
        with pytest.raises(CeilingUsageError) as err_info:
            build_model_ceiling_campaign_spec(**kw)
        assert err_info.value.exit_code is ExitCode.USAGE_ERROR
        assert err_info.value.error_code == expected_code


@pytest.mark.tier1
def test_analytical_mode_projects_real_serving_plan_for_local_checkpoint(
    tmp_path: Path,
) -> None:
    """Exercise the canonical solver through the analytical convenience mode."""
    model_dir = tmp_path / "tiny_ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(TINY_SYNTHETIC_MODEL), encoding="utf-8")

    state_dir = tmp_path / "state"
    out_dir = tmp_path / "out"
    summary = run_model_ceiling(
        model=model_dir,
        sku="Ascend910_9392",
        deployment_mode="colocated",
        num_devices=2,
        contexts="512:64",
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        mode="analytical",
        force_local=True,
        out_dir=out_dir,
        solve_kwargs={"granted_workers": 1, "max_sequences_per_dp": 4},
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-real-sim-1"),
    )

    assert summary.workflow_type is WorkflowType.MODEL_CEILING
    assert summary.state is CampaignState.SUCCEEDED, _cell_errors(CampaignKernel(state_dir), summary.campaign_id)
    assert summary.exit_code is ExitCode.OK
    assert summary.counts["total"] == 1
    assert summary.counts["succeeded"] == 1

    # Verify atomic artifacts in both campaign_dir/artifacts/ and out_dir.
    camp_art_dir = state_dir / "ceil-real-sim-1" / "artifacts"
    for name in ("ceiling_report.v1.json", "ceiling_summary.md", "pareto_frontier.csv"):
        custody = Path(next(artifact.path for artifact in summary.artifacts if artifact.name == name))
        assert custody.is_relative_to(camp_art_dir / "generations")
        assert (camp_art_dir / name).read_bytes() == (out_dir / name).read_bytes() == custody.read_bytes()

    report = json.loads((camp_art_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert report["schema"] == CEILING_REPORT_SCHEMA
    assert report["campaign_id"] == "ceil-real-sim-1"
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["dev_zero_ctx_verified"] is True
    assert report["calibration_overlay"]["applied"] is False
    assert report["model"]["source_kind"] == "local_checkpoint_dir"
    assert len(report["points"]) == 1

    pt = report["points"][0]
    assert pt["sku"] == "Ascend910_9392"
    assert pt["feasible"] is True
    assert pt["is_pareto_optimal"] is True
    assert pt["provenance"] == "sim-builtin-baseline"
    assert pt["serving_plan"]["schema"] == "mindie-sim.serving-plan/2"
    assert pt["serving_plan"]["winner_origin_sha256"]
    assert pt["metrics"]["hbm_used_gib_per_die"] > 0.0
    assert pt["roofline"]["decode"]["realized_ms"] > 0.0
    assert pt["efficiency_4d"]["decode"]["compute_eff"] >= 0.0

    md_bytes = (camp_art_dir / "ceiling_summary.md").read_bytes()
    assert b"\r\n" not in md_bytes
    assert len(md_bytes) < SUMMARY_MAX_BYTES
    md_text = md_bytes.decode("utf-8")
    assert "sim-builtin-baseline" in md_text
    assert "Ascend910_9392" in md_text

    csv_rows = list(csv.DictReader((camp_art_dir / "pareto_frontier.csv").read_text(encoding="utf-8").splitlines()))
    assert len(csv_rows) == 1
    assert csv_rows[0]["is_pareto_optimal"] == "True"
    assert csv_rows[0]["sku"] == "Ascend910_9392"
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.tier1
def test_real_solver_comparison_publishes_both_canonical_verdicts(tmp_path: Path) -> None:
    """The two deployment modes publish the solver verdict and its evidence."""
    model = tmp_path / "config.json"
    model.write_text(
        json.dumps({**TINY_SYNTHETIC_MODEL, "num_hidden_layers": 2}),
        encoding="utf-8", newline="\n",
    )
    out_dir = tmp_path / "pareto_out"
    state_dir = tmp_path / "state"
    summary = run_model_ceiling(
        model=model,
        sku="Ascend910_9392",
        deployment_mode="compare_colocated_vs_pd",
        num_devices=2,
        contexts="128:16",
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        mode="simulation",
        force_local=True,
        auto_calibration=False,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-pareto-1"),
        solve_kwargs={"granted_workers": 1, "max_sequences_per_dp": 4},
    )

    kernel = CampaignKernel(state_dir)
    assert summary.state is CampaignState.SUCCEEDED, _cell_errors(kernel, summary.campaign_id)
    units = kernel.inspect(summary.campaign_id)["units"]
    assert len(units) == 2
    assert {json.loads(unit["params_canonical_json"])["deployment_mode"] for unit in units} == {
        "colocated", "pd_disaggregated",
    }
    assert all(unit["state"] == "SUCCEEDED" for unit in units)
    report = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert len(report["points"]) == 2
    for point in report["points"]:
        if point["feasible"]:
            assert point["serving_plan"]["schema"] == "mindie-sim.serving-plan/2"
            assert point["metrics"]["hbm_used_gib_per_die"] > 0.0
        else:
            assert point["infeasible_receipt"]["reason"]


@pytest.mark.tier1
def test_resume_zero_duplicate_compute_and_local_dir_digest_stability(tmp_path: Path) -> None:
    """Mid-grid failure -> resume_model_ceiling skips SUCCEEDED cells with exact 0 duplicate executions."""
    model_dir = tmp_path / "local_ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(TINY_SYNTHETIC_MODEL), encoding="utf-8")

    exec_counts: dict[tuple[str, int], int] = {}
    should_fail_cell = {"active": True}

    def _flaky_eval(
        cell: CeilingGridCell,
        _model: ResolvedModelTarget,
        _overlay: Mapping[str, Any] | None,
        *,
        allow_cross_sku_overlay: bool,
        solve_kwargs: Mapping[str, Any],
    ) -> AnalyticalCellOutcome:
        del allow_cross_sku_overlay, solve_kwargs
        key = (cell.sku, cell.prompt_tokens)
        exec_counts[key] = exec_counts.get(key, 0) + 1
        if should_fail_cell["active"] and key == ("Ascend950DT_9582", 4096):
            raise TimeoutError("transient CPU offload timeout")
        return AnalyticalCellOutcome(
            feasible=True, provenance="sim-builtin-baseline",
            metrics={
                "ttft_ms": 500.0, "tpot_ms": 20.0, "goodput_output_tps_per_die": 90.0,
                "goodput_prefill_tps_per_die": 1000.0, "max_batch_feasible": 8,
                "hbm_used_gib_per_die": 24.0, "hbm_capacity_gib_per_die": 64.0,
                "hbm_utilization": 0.375, "hbm_usable_gib_per_die": 64.0,
            },
        )

    state_dir = tmp_path / "resume_state"
    out_dir = tmp_path / "resume_out"
    cid = "ceil-resume-zero-dup"

    # Run #1: 2 SKUs x 2 contexts = 4 cells. Cell #2 fails retryably -> stops at max_failures=1.
    s1 = run_model_ceiling(
        model=model_dir,
        skus=["Ascend910_9392", "Ascend950DT_9582"],
        deployment_mode="colocated",
        num_devices=8,
        contexts="4096:1024,8192:1024",
        tpot_sla_ms=50.0,
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid, max_failures=1),
        cell_evaluator=_flaky_eval,
    )
    assert s1.state is CampaignState.PARTIAL
    assert s1.exit_code is ExitCode.DOMAIN_GATE_3
    assert s1.counts["succeeded"] == 2
    assert s1.counts["failed_retryable"] == 1
    assert s1.counts["pending"] == 1
    assert exec_counts[("Ascend910_9392", 4096)] == 1
    assert exec_counts[("Ascend910_9392", 8192)] == 1

    # Run #2: Resume with --retry-failed -> cached cells 0 & 1 MUST NOT re-execute!
    should_fail_cell["active"] = False
    s2 = resume_model_ceiling(
        cid,
        options=WorkflowRunOptions(state_dir=state_dir, retry_failed=True),
        cell_evaluator=_flaky_eval,
    )
    assert s2.state is CampaignState.SUCCEEDED
    assert s2.exit_code is ExitCode.OK
    assert s2.counts["succeeded"] == 4
    # Exact zero duplicate compute on previously succeeded cells!
    assert exec_counts[("Ascend910_9392", 4096)] == 1
    assert exec_counts[("Ascend910_9392", 8192)] == 1
    assert exec_counts[("Ascend950DT_9582", 8192)] == 1

    # Final report aggregates ALL 4 cells (cached + newly computed).
    report = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert len(report["points"]) == 4

    # Run #3: Re-resuming a completed campaign executes ZERO cells.
    snapshot_counts = dict(exec_counts)
    s3 = resume_model_ceiling(
        cid,
        options=WorkflowRunOptions(state_dir=state_dir),
        cell_evaluator=_flaky_eval,
    )
    assert s3.state is CampaignState.SUCCEEDED
    assert exec_counts == snapshot_counts


@pytest.mark.tier1
def test_dry_run_zero_disk_writes_and_cli_backward_compat(tmp_path: Path) -> None:
    """--dry-run performs 0 disk writes before and after a run; cli.py:1579 signature works cleanly."""
    iso_state = tmp_path / "dry_state"
    iso_out = tmp_path / "dry_out"

    # 1. Fresh dry-run creates ZERO files/directories.
    dry_sum = run_model_ceiling(
        model="deepseek-r1",
        sku="Ascend910_9392",
        calibration_bundle=None,
        allow_cross_sku_overlay=False,
        out_dir=iso_out,
        options=WorkflowRunOptions(state_dir=iso_state, campaign_id="ceil-dry-1", dry_run=True),
    )
    assert dry_sum.dry_run is True
    assert dry_sum.exit_code is ExitCode.OK
    assert dry_sum.counts["total"] == 1
    assert dry_sum.counts["would_execute"] == 1
    assert dry_sum.counts["would_skip_cache"] == 0
    assert not iso_state.exists()
    assert not iso_out.exists()

    # 2. Execute via DEFAULT_WORKFLOW_REGISTRY using cli.py:1579-compatible params.
    def _stub_eval(
        _cell: CeilingGridCell,
        _model: ResolvedModelTarget,
        _overlay: Mapping[str, Any] | None,
        *,
        allow_cross_sku_overlay: bool,
        solve_kwargs: Mapping[str, Any],
    ) -> AnalyticalCellOutcome:
        del allow_cross_sku_overlay, solve_kwargs
        return AnalyticalCellOutcome(
            feasible=True, provenance="sim-builtin-baseline",
            metrics={
                "ttft_ms": 200.0, "tpot_ms": 15.0, "goodput_output_tps_per_die": 120.0,
                "goodput_prefill_tps_per_die": 1000.0, "max_batch_feasible": 8,
                "hbm_used_gib_per_die": 24.0, "hbm_capacity_gib_per_die": 64.0,
                "hbm_utilization": 0.375, "hbm_usable_gib_per_die": 64.0,
            },
        )

    runner = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.MODEL_CEILING)
    real_sum = runner(
        WorkflowRunOptions(state_dir=iso_state, campaign_id="ceil-dry-1"),
        {
            "model": "deepseek-r1",
            "sku": "Ascend910_9392",
            "calibration_bundle": None,
            "allow_cross_sku_overlay": False,
            "out_dir": iso_out,
            "cell_evaluator": _stub_eval,
        },
    )
    assert real_sum.state is CampaignState.SUCCEEDED

    # 3. Post-run dry-run previews 100% cache hit with 0 disk mutations.
    before = _snapshot_tree(tmp_path)
    dry_hit = run_model_ceiling(
        model="deepseek-r1",
        sku="Ascend910_9392",
        calibration_bundle=None,
        allow_cross_sku_overlay=False,
        out_dir=iso_out,
        options=WorkflowRunOptions(state_dir=iso_state, campaign_id="ceil-dry-1", dry_run=True),
    )
    assert dry_hit.dry_run is True
    assert dry_hit.counts["would_skip_cache"] == 1
    assert dry_hit.counts["would_execute"] == 0
    assert _snapshot_tree(tmp_path) == before

    # 4. Real workflows/cli.py `_cmd_model_ceiling` dry-run invokes `run_model_ceiling` with 0 writes.
    from mindie_agent.workflows import cli as wf_cli

    cli_state = tmp_path / "cli_never_created"
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = wf_cli.main(
        [
            "model-ceiling",
            "--model",
            "deepseek-r1",
            "--sku",
            "Ascend910_9392",
            "--state-dir",
            str(cli_state),
            "--dry-run",
            "--json",
        ],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0, err_buf.getvalue()
    assert err_buf.getvalue() == ""
    payload = json.loads(out_buf.getvalue().strip())
    assert payload["is_error"] is False
    assert payload["payload"]["dry_run"] is True
    assert payload["payload"]["workflow_type"] == "model-ceiling"
    assert not cli_state.exists()


@pytest.mark.tier1
def test_causal_worker_projects_frozen_inspection_blueprint(tmp_path: Path) -> None:
    """Run the causal worker from a blueprint produced by the real checkpoint inspector."""
    from mindie_agent.workflows.model_advisor import inspect_model_blueprint

    model_dir = tmp_path / "tiny_checkpoint"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(TINY_SYNTHETIC_MODEL), encoding="utf-8")
    blueprint = inspect_model_blueprint(model_dir)
    bp_path = tmp_path / "model_blueprint.v1.json"
    bp_path.write_text(json.dumps(blueprint.to_dict()), encoding="utf-8")
    (model_dir / "config.json").unlink()

    out_dir = tmp_path / "causal_out"
    kernel = CampaignKernel(tmp_path / "causal_state")
    summary = run_model_ceiling(
        kernel=kernel,
        model=bp_path,
        sku="Ascend910_9392",
        deployment_mode="pd_prefill",
        num_devices=2,
        contexts="128:16",
        ttft_sla_ms=1500.0,
        stack="vllm-ascend",
        mode="modeling",
        force_local=True,
        out_dir=out_dir,
        solve_kwargs={"granted_workers": 1, "max_sequences_per_dp": 4},
        options=WorkflowRunOptions(state_dir=tmp_path / "causal_state", campaign_id="ceil-causal-bp"),
    )

    assert summary.exit_code is ExitCode.OK, _cell_errors(kernel, summary.campaign_id)
    report = json.loads((out_dir / "ceiling_report.v1.json").read_bytes())
    assert report["model"]["model_id"] == blueprint.model_id
    assert report["model"]["blueprint_sha256"] == blueprint.blueprint_sha256
    (point,) = report["points"]
    assert point["serving_plan"]["representative_detail_ref"]["role"] == "pd_prefill"
    assert point["metrics"]["tpot_ms"] is None


@pytest.mark.tier0
def test_markdown_summary_strictly_capped_under_64kib() -> None:
    huge_points = [
        {
            "sku": "Ascend950DT_9582",
            "num_devices": 16,
            "deployment_mode": "colocated",
            "context": {"prompt_tokens": 4096 + idx, "output_tokens": 1024},
            "sla": {"ttft_sla_ms": 2000.0, "tpot_sla_ms": 50.0},
            "feasible": True,
            "is_pareto_optimal": idx == 0,
            "parallel": {"colocated": {"tp": 4, "dp": 4, "ep": 1, "pp": 1}},
            "metrics": {
                "ttft_ms": 500.0,
                "tpot_ms": 25.0,
                "goodput_output_tps_per_die": 100.0,
                "hbm_used_gib_per_die": 60.0,
                "hbm_capacity_gib_per_die": 96.0,
            },
            "efficiency_4d": {
                "decode": {
                    "compute_eff": 0.4,
                    "memory_bw_eff": 0.6,
                    "comm_overlap_eff": 0.8,
                    "sched_batch_bubble_eff": 0.9,
                    "primary_bottleneck": "hbm_bandwidth",
                }
            },
            "top_bottleneck_families": [{"family": "matmul", "share_of_step": 0.5}],
        }
        for idx in range(700)
    ]
    md = render_ceiling_summary_markdown(
        {
            "campaign_id": "ceil-big",
            "provenance": "user-calibrated-bundle",
            "confidence_tier": "calibrated",
            "dev_zero_ctx_verified": True,
            "model": {"model_id": "demo-huge"},
            "calibration_overlay": {
                "applied": True,
                "covered_families": ["matmul", "hccl"],
                "baseline_fallback_families": ["mla", "fia"],
                "cross_sku_overlay": False,
            },
            "grid_summary": {"total_cells": 700, "succeeded": 700, "feasible": 700, "infeasible_sla_or_hbm": 0, "failed_terminal": 0},
            "points": huge_points,
        }
    )
    assert len(md.encode("utf-8")) < SUMMARY_MAX_BYTES
    assert "Truncated to stay strictly under 64 KiB" in md
    assert "matmul, hccl" in md
    assert "mla, fia" in md


@pytest.mark.tier1
def test_p1_6_single_role_pd_prefill_and_pd_decode_resume_and_legacy_null_compat(
    tmp_path: Path,
) -> None:
    """P1-6: pd_prefill and pd_decode serialize irrelevant SLA cleanly and resume with 0 duplicates (incl. legacy [null])."""
    import sqlite3

    def _make_counting_eval(counter: list[int]) -> Any:
        def _eval(
            cell: CeilingGridCell,
            _model: ResolvedModelTarget,
            _overlay: Mapping[str, Any] | None,
            *,
            allow_cross_sku_overlay: bool,
            solve_kwargs: Mapping[str, Any],
        ) -> AnalyticalCellOutcome:
            del allow_cross_sku_overlay, solve_kwargs
            counter[0] += 1
            return AnalyticalCellOutcome(
                feasible=True, provenance="sim-builtin-baseline",
                metrics={
                    "ttft_ms": 180.0 if cell.deployment_mode == "pd_prefill" else None,
                    "tpot_ms": 18.0 if cell.deployment_mode == "pd_decode" else None,
                    "goodput_output_tps_per_die": 120.0 if cell.deployment_mode == "pd_decode" else 0.0,
                    "goodput_prefill_tps_per_die": 2400.0 if cell.deployment_mode == "pd_prefill" else 0.0,
                    "max_batch_feasible": 32,
                    "hbm_used_gib_per_die": 24.0, "hbm_capacity_gib_per_die": 64.0,
                    "hbm_utilization": 0.375, "hbm_usable_gib_per_die": 64.0,
                },
                parallel={"tp": 2, "dp": 1, "ep": 1, "pp": 1},
            )

        return _eval

    for mode_name, sla_kw, irrelevant_key in (
        ("pd_prefill", {"ttft_sla_ms": 1500.0}, "tpot_sla_ms"),
        ("pd_decode", {"tpot_sla_ms": 35.0}, "ttft_sla_ms"),
    ):
        state_dir = tmp_path / f"state_{mode_name}"
        out_dir = tmp_path / f"out_{mode_name}"
        cid = f"ceil-p1-6-{mode_name}"
        calls = [0]

        s1 = run_model_ceiling(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode=mode_name,
            num_devices=2,
            contexts="1024:256",
            mode="analytical",
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            cell_evaluator=_make_counting_eval(calls),
            **sla_kw,
        )
        assert s1.state is CampaignState.SUCCEEDED
        assert s1.exit_code is ExitCode.OK
        assert calls[0] == 1

        # 1. Verify persisted spec serializes irrelevant SLA as [] (NOT [null])!
        db_path = state_dir / cid / "campaign.sqlite3"
        conn = sqlite3.connect(str(db_path))
        try:
            spec_raw = json.loads(
                conn.execute("SELECT spec_canonical_json FROM campaigns WHERE campaign_id = ?", (cid,)).fetchone()[0]
            )
            assert spec_raw["metadata"][irrelevant_key] == [], (
                f"{mode_name} should serialize irrelevant {irrelevant_key} as [], got {spec_raw['metadata'][irrelevant_key]!r}"
            )
        finally:
            conn.close()

        # 2. Resume persisted campaign -> 0 INVALID_SLA_FOR_MODE and 0 duplicate cell executions!
        s2 = resume_model_ceiling(
            cid,
            options=WorkflowRunOptions(state_dir=state_dir),
            cell_evaluator=_make_counting_eval(calls),
        )
        assert s2.state is CampaignState.SUCCEEDED
        assert s2.exit_code is ExitCode.OK
        assert calls[0] == 1, f"Expected 0 duplicate cell executions on {mode_name} resume, got {calls[0]}"

        # 3. Simulate legacy RC3B persisted artifact where irrelevant SLA was saved as [null]!
        conn = sqlite3.connect(str(db_path))
        try:
            spec_legacy = json.loads(
                conn.execute("SELECT spec_canonical_json FROM campaigns WHERE campaign_id = ?", (cid,)).fetchone()[0]
            )
            spec_legacy["metadata"][irrelevant_key] = [None]
            legacy = json.dumps(spec_legacy, sort_keys=True, separators=(",", ":"))
            conn.execute(
                "UPDATE campaigns SET spec_canonical_json = ?, spec_sha256 = ? WHERE campaign_id = ?",
                (legacy, hashlib.sha256(legacy.encode()).hexdigest(), cid),
            )
            conn.commit()
        finally:
            conn.close()

        s3 = resume_model_ceiling(
            cid,
            options=WorkflowRunOptions(state_dir=state_dir),
            cell_evaluator=_make_counting_eval(calls),
        )
        assert s3.state is CampaignState.SUCCEEDED
        assert s3.exit_code is ExitCode.OK
        assert calls[0] == 1, f"Expected 0 duplicate cell executions on legacy [null] {mode_name} resume, got {calls[0]}"

    # 4. Explicit incompatible SLA still fails closed with INVALID_SLA_FOR_MODE!
    with pytest.raises(CeilingUsageError) as exc_pre:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode="pd_prefill",
            tpot_sla_ms=50.0,
        )
    assert exc_pre.value.error_code == "INVALID_SLA_FOR_MODE"

    with pytest.raises(CeilingUsageError) as exc_dec:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            deployment_mode="pd_decode",
            ttft_sla_ms=1000.0,
        )
    assert exc_dec.value.error_code == "INVALID_SLA_FOR_MODE"



@pytest.mark.tier1
@pytest.mark.parametrize(
    ("observation", "code"),
    [
        ({}, "INVALID_CEILING_OUTCOME"),
        (
            {"solve": {"feasible": True, "recommended_deployment": {"best_configuration": {
                "b_feasible": 4, "ttft_ms": 80.0, "effective_tpot_ms": 10.0, "prefill_rps_per_die": 4.0,
            }}}},
            "CEILING_METRICS_UNCONFIRMED",
        ),
    ],
)
def test_ceiling_rejects_unconfirmed_evaluator_outcome(tmp_path: Path, observation: dict, code: str) -> None:
    kernel = CampaignKernel(tmp_path / "state")

    def evaluate(_cell, _model, _overlay, **_options):
        return observation

    summary = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL, sku="Ascend910_9392", num_devices=2, contexts="128:16",
        cell_evaluator=evaluate, kernel=kernel,
    )
    assert summary.state is CampaignState.FAILED
    (unit,) = kernel.inspect(summary.campaign_id)["units"]
    assert unit["last_error_code"] == code
    assert not unit["artifacts"]


@pytest.mark.tier1
def test_ceiling_resume_rejects_sealed_spec_missing_device_geometry(tmp_path: Path) -> None:
    from mindie_agent.core.sqlite import SqlitePolicy, open_database
    from mindie_agent.workflows.api import CampaignSpecMismatchError

    kernel = CampaignKernel(tmp_path / "state")
    summary = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL, sku="Ascend910_9392", num_devices=2,
        contexts="128:16", mode="analytical", kernel=kernel,
        solve_kwargs={"granted_workers": 1, "max_sequences_per_dp": 4},
    )
    assert summary.state is CampaignState.SUCCEEDED, _cell_errors(kernel, summary.campaign_id)
    db = open_database(kernel.campaign_dir(summary.campaign_id) / "campaign.sqlite3", policy=SqlitePolicy(create=False))
    try:
        (raw_spec,) = db.execute("SELECT spec_canonical_json FROM campaigns").fetchone()
        spec = json.loads(raw_spec)
        del spec["metadata"]["num_devices"]
        altered = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        db.execute("UPDATE campaigns SET spec_canonical_json = ?, spec_sha256 = ?",
                   (altered, hashlib.sha256(altered.encode()).hexdigest()))
        db.commit()
    finally:
        db.close()
    with pytest.raises(CampaignSpecMismatchError) as rejected:
        resume_model_ceiling(summary.campaign_id, kernel=kernel)
    assert rejected.value.error_code == "CAMPAIGN_SPEC_INTEGRITY_ERROR"


@pytest.mark.tier0
def test_extract_model_blueprint_target_handles_str_sim_input_without_model_id_or_arch_family(
    tmp_path: Path,
) -> None:
    from mindie_agent.workflows.model_ceiling import _extract_model_blueprint_target

    ckpt_dir = tmp_path / "local_ckpt"
    ckpt_dir.mkdir()
    bp_local = {
        "sim_config_projection": {"hf_config": {"model_type": "qwen3"}},
        "weight_accounting": {"total_params": 1_000_000_000},
    }
    target_local = _extract_model_blueprint_target(
        bp_local, source_kind="local_checkpoint_dir", source_ref=str(ckpt_dir),
    )
    assert target_local.sim_input == {"model_type": "qwen3"}
    assert target_local.model_id == "qwen3"
    assert target_local.architecture_family == "qwen3"

    bp_catalog = {
        "sim_config_projection": {"catalog_model": "qwen3-32b"},
        "model_type": "qwen3_dense",
    }
    target_catalog = _extract_model_blueprint_target(
        bp_catalog, source_kind="blueprint_file", source_ref=str(tmp_path / "bp.json"),
    )
    assert target_catalog.sim_input == "qwen3-32b"
    assert target_catalog.model_id == "qwen3_dense"
    assert target_catalog.architecture_family == "qwen3_dense"

    bp_bare = {"sim_config_projection": {"catalog_model": "qwen3-32b"}}
    target_bare = _extract_model_blueprint_target(
        bp_bare, source_kind="blueprint_file", source_ref=str(tmp_path / "bare.json"),
    )
    assert target_bare.sim_input == "qwen3-32b"
    assert target_bare.model_id == "custom:blueprint"
    assert target_bare.architecture_family == "custom"


@pytest.mark.tier1
@pytest.mark.case_timeout(120)
def test_sim_worker_timeout_marks_retryable_and_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-16: SIM_WORKER_TIMEOUT on model-ceiling cell must record failed_retryable and recover via resume."""
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.core.process import ProcessOutcome
    from mindie_agent.workflows import model_ceiling as mc
    from mindie_agent.workflows.cli import main as workflow_cli_main
    from mindie_agent.workflows.kernel import inspect_campaign

    model_dir = tmp_path / "tiny_ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(TINY_SYNTHETIC_MODEL), encoding="utf-8")
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "out"

    real_run_owned = mc.run_owned
    seen_timeouts: list[float] = []

    def _timeout_once(spec, *args, **kwargs):
        seen_timeouts.append(spec.deadline.remaining_s())
        if len(seen_timeouts) <= 2:
            return ProcessOutcome(
                exit_code=-9,
                stdout=b"",
                stderr=b"timed out",
                stdout_truncated=False,
                stderr_truncated=False,
                timed_out=True,
                cancelled=False,
                elapsed_ms=10.0,
                outcome=OutcomeState.FAILED,
            )
        req_file = Path(spec.argv[4])
        assert dict(spec.env_overrides)["TMPDIR"] == str(req_file.parent)
        req_doc = json.loads(req_file.read_text(encoding="utf-8"))
        req_doc.setdefault("call_kwargs", {}).update(
            {"granted_workers": 1, "max_sequences_per_dp": 4}
        )
        req_file.write_text(json.dumps(req_doc), encoding="utf-8")
        return real_run_owned(spec, *args, **kwargs)

    monkeypatch.setattr(mc, "run_owned", _timeout_once)
    out_1, err_1 = io.StringIO(), io.StringIO()
    rc_1 = workflow_cli_main(
        [
            "model-ceiling",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910_9392",
            "--num-devices",
            "2",
            "--contexts",
            "128:16",
            "--ttft-sla-ms",
            "0.001",
            "--tpot-sla-ms",
            "0.001",
            "--solve-mode",
            "simulation",
            "--no-auto-calibration",
            "--force-local",
            "--state-dir",
            str(state_dir),
            "--out",
            str(out_dir),
            "--json",
        ],
        stdout=out_1,
        stderr=err_1,
    )
    assert rc_1 == 3, (
        f"out={out_1.getvalue()} err={err_1.getvalue()} "
        f"units={inspect_campaign(state_dir / json.loads(out_1.getvalue())['payload']['campaign_id'])['units']}"
    )
    doc_1 = json.loads(out_1.getvalue())
    assert doc_1["retryable"] is True
    payload_1 = doc_1["payload"]
    assert payload_1["counts"]["failed_retryable"] == 1
    assert payload_1["counts"]["failed_terminal"] == 0
    cid = payload_1["campaign_id"]

    snap_1 = inspect_campaign(state_dir / cid, include_attempts=False)
    assert len(snap_1["units"]) == 1
    assert snap_1["units"][0]["state"] == "FAILED_RETRYABLE"
    assert snap_1["units"][0]["last_error_code"] == "SIM_WORKER_TIMEOUT"

    monkeypatch.setenv("MINDIE_WORKFLOW_SIM_TIMEOUT_S", "180")
    out_2, err_2 = io.StringIO(), io.StringIO()
    rc_2 = workflow_cli_main(
        [
            "resume",
            cid,
            "--retry-failed",
            "--state-dir",
            str(state_dir),
            "--json",
        ],
        stdout=out_2,
        stderr=err_2,
    )
    assert rc_2 == 3, _cell_errors(CampaignKernel(state_dir), cid)
    doc_2 = json.loads(out_2.getvalue())
    assert doc_2["payload"]["domain_outcome"] == "infeasible"
    assert doc_2["payload"]["domain_verdict"] == "infeasible"
    assert doc_2["payload"]["domain_exit_code"] == 3
    assert doc_2["payload"]["counts"]["succeeded"] == 1
    assert doc_2["payload"]["counts"]["failed_retryable"] == 0
    assert doc_2["payload"]["counts"]["failed_terminal"] == 0
    assert len(seen_timeouts) == 3
    assert seen_timeouts[2] > 120.0
    assert (out_dir / "ceiling_report.v1.json").is_file()
