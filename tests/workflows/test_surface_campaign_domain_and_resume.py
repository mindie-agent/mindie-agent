# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
import sqlite3
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import CampaignState, WorkflowRunOptions
from mindie_agent.workflows.cli import main
from mindie_agent.workflows.kernel import (
    CampaignLedgerSchemaError,
    inspect_campaign,
    list_campaigns,
    status_campaign,
)
from mindie_agent.workflows.model_advisor import AdvisorUsageError, run_model_advisor
from mindie_agent.workflows.model_ceiling import (
    AnalyticalCellOutcome,
    compute_sku_comparison_matrix,
    resume_model_ceiling,
    run_model_ceiling,
)


def _point(cell, _model, _overlay, **_options):
    ttft = {"Ascend910_9382": 25.303058, "Ascend950DT_9582": 7.012255}[cell.sku]
    return AnalyticalCellOutcome(
        feasible=True, infeasible_reason=None, provenance="sim-builtin-baseline",
        metrics={
            "ttft_ms": ttft, "goodput_prefill_tps_per_die": 256000 / ttft,
            "hbm_used_gib_per_die": 8.0, "hbm_usable_gib_per_die": 57.6,
            "hbm_capacity_gib_per_die": 64.0, "max_batch_feasible": 1,
        },
    )


@pytest.mark.tier0
def test_campaign_budget_is_persisted_across_all_surfaces(tmp_path: Path) -> None:
    options = WorkflowRunOptions(state_dir=tmp_path, campaign_id="budget")
    calls = []

    def partial(cell, *args, **kwargs):
        calls.append(cell)
        return {"solve": {"domain_outcome": "partial"}}

    summary = run_model_ceiling(
        model="qwen3-8b", sku="a5", contexts="256:16", num_devices=1,
        deployment_mode="pd_prefill", cell_evaluator=partial, options=options, quiet=True,
    )
    assert len(calls) == 1
    assert summary.state is CampaignState.PARTIAL
    campaign = tmp_path / "budget"
    for view in (
        summary, status_campaign(campaign), list_campaigns(tmp_path)[0],
        resume_model_ceiling("budget", options=options, cell_evaluator=partial, quiet=True),
    ):
        assert view.exit_code == view.domain_exit_code == ExitCode.DOMAIN_GATE_3
        assert view.domain_verdict == "partial"
        assert view.error_code == "SIM_BUDGET_EXHAUSTED"
    snapshot = inspect_campaign(campaign)
    assert snapshot["campaign"]["domain_exit_code"] == 3
    assert snapshot["stages"][0]["state"] == "FAILED_RETRYABLE"
    assert len(snapshot["units"][0]["attempts"]) == len(calls) == 1
    stdout = StringIO()
    assert main(["status", "budget", "--state-dir", str(tmp_path), "--json"], stdout=stdout) == 0
    wire = json.loads(stdout.getvalue())
    assert wire["payload"]["exit_code"] == wire["payload"]["domain_exit_code"] == 3


@pytest.mark.tier0
def test_ceiling_cached_preview_resume_and_artifact_integrity(tmp_path: Path) -> None:
    options = WorkflowRunOptions(state_dir=tmp_path, campaign_id="grid")
    summary = run_model_ceiling(
        model="qwen3-8b", skus=("9382", "a5"), contexts="256:16", num_devices=1,
        deployment_mode="pd_prefill", cell_evaluator=_point, options=options, quiet=True,
    )
    cells = [artifact for artifact in summary.artifacts if artifact.kind == "ceiling_cell"]
    points = [json.loads(Path(artifact.path).read_bytes()) for artifact in cells]
    assert all(point["schema"] == "mindie-workflow.ceiling-cell/1" for point in points)
    assert points[1]["metrics"]["goodput_prefill_tps_per_die"] == pytest.approx(36507.5)
    assert compute_sku_comparison_matrix(points)[0]["goodput_tps_per_die_ratio"] == 3.6084
    preview_options = replace(options, dry_run=True)
    preview = resume_model_ceiling("grid", options=preview_options, quiet=True)
    assert preview.counts["would_execute"] == 0
    assert preview.counts["would_skip_cache"] == 2
    current = resume_model_ceiling("grid", options=options, cell_evaluator=_point, quiet=True)
    assert current.artifacts == summary.artifacts

    corrupted = Path(cells[0].path)
    corrupted.write_text("corrupt", encoding="utf-8")
    preview = resume_model_ceiling("grid", options=preview_options, quiet=True)
    assert preview.counts["would_execute"] == preview.counts["would_skip_cache"] == 1
    assert corrupted.read_text(encoding="utf-8") == "corrupt"
    current = resume_model_ceiling("grid", options=options, cell_evaluator=_point, quiet=True)
    assert current.exit_code is ExitCode.OK
    assert corrupted not in {Path(artifact.path) for artifact in current.artifacts}


@pytest.mark.tier0
@pytest.mark.parametrize("overrides", [
    {"max_model_len": 128, "prompt_tokens": 256, "output_tokens": 16},
    {"quant": "invalid-quant-recipe"},
    {"deployment_mode": "pd_prefill", "tpot_slo_ms": 50},
])
def test_invalid_advisor_ingress_leaves_no_ledger(tmp_path: Path, overrides) -> None:
    root = tmp_path / "campaigns"
    for dry_run in (True, False):
        with pytest.raises(AdvisorUsageError):
            run_model_advisor(
                model="qwen3-8b", sku="a5", options=WorkflowRunOptions(state_dir=root, dry_run=dry_run),
                **overrides,
            )
    assert not root.exists()


@pytest.mark.tier0
def test_incompatible_ledger_fails_closed(tmp_path: Path) -> None:
    campaign = tmp_path / "ledger"
    campaign.mkdir()
    database = campaign / "campaign.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA user_version = 1")
    before = database.read_bytes()
    with pytest.raises(CampaignLedgerSchemaError, match="version 1"):
        status_campaign(campaign)
    assert database.read_bytes() == before


@pytest.mark.tier0
@pytest.mark.parametrize("override", [
    ("--sku", "a3"), ("--model", "qwen3-32b"), ("--quant", "w8a8"),
    ("--ttft-sla-ms", "1"), ("--contexts", "128:16"), ("--deployment-mode", "pd_decode"),
])
def test_ceiling_resume_rejects_explicit_changed_inputs(tmp_path: Path, override: tuple[str, str]) -> None:
    run_model_ceiling(
        model="qwen3-8b", sku="a5", contexts="256:16", num_devices=1, deployment_mode="pd_prefill",
        cell_evaluator=_point, options=WorkflowRunOptions(state_dir=tmp_path, campaign_id="sealed"), quiet=True,
    )
    stdout = StringIO()
    result = main([
        "model-ceiling", "--state-dir", str(tmp_path), "--resume", "sealed", "--dry-run", "--json", *override,
    ], stdout=stdout)
    assert result == 2, stdout.getvalue()
    wire = json.loads(stdout.getvalue())
    assert wire["error_code"] == "CAMPAIGN_SPEC_MISMATCH"
