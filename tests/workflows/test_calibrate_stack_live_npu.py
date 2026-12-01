# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-2 live-NPU gate for Workflow 2 (calibrate-stack S1-S3 on authorized Ascend hosts).

[Role]
  Execute an end-to-end `calibrate-stack --profile quick` sweep against a live
  Ascend NPU host when `MINDIE_LIVE_NPU=1` is explicitly enabled, verifying
  portable user-space bundle publication, SHA-256 verification, zero duplicate
  work on resume, and zero mutations to installed package `_data/`.
[Invariants]
  * Marked `@pytest.mark.live_npu` and skipped unless `MINDIE_LIVE_NPU=1` and
    `torch_npu` is importable on the target host.
  * Never modifies installed package `_data/` or `knowledge/*.json`.
[Timeouts & Locks]
  Bounded quick profile run (< 5 min on live NPU); zero locks held on skip.
[Side-Effect Policy]
  Writes strictly inside pytest tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.io import sha256_file
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import CampaignState, WorkflowRunOptions
from mindie_agent.workflows.kernel import CampaignKernel

pytestmark = pytest.mark.live_npu

REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_live_npu() -> None:
    if os.environ.get("MINDIE_LIVE_NPU", "").strip() != "1":
        pytest.skip("Set MINDIE_LIVE_NPU=1 on an authorized Ascend NPU host to run live_npu tests")
    if importlib.util.find_spec("torch_npu") is None:
        pytest.skip("torch_npu is not installed in this Python environment")


def test_live_npu_calibrate_stack_quick_and_resume(tmp_path: Path) -> None:
    _require_live_npu()

    campaign_id = "live_cal_quick"
    state_dir = tmp_path / "live_campaigns"
    out_dir = tmp_path / "live_bundle"
    immutable_roots = (
        REPO_ROOT / "mindie_agent" / "profiler" / "data",
        REPO_ROOT / "mindie_agent" / "sim" / "_data",
    )

    def snapshot_package_data() -> dict[Path, tuple[int, str]]:
        return {
            path: (path.stat().st_mtime_ns, sha256_file(path))
            for root in immutable_roots
            for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }

    kernel = CampaignKernel(state_dir=state_dir)
    bundle_json = out_dir / "calibration_bundle.v1.json"

    def attempt_ids() -> set[str]:
        inspected = kernel.inspect(campaign_id)
        assert inspected is not None
        return {attempt["attempt_id"] for unit in inspected["units"] for attempt in unit["attempts"]}

    def assert_verified_bundle() -> None:
        manifest = calibrate_stack.load_calibration_bundle(bundle_json)
        assert manifest.phase == "phase_a_empirical"
        assert manifest.privacy_verified is True
        assert manifest.campaign_id == campaign_id
        assert manifest.artifacts
        assert all(artifact.location_type == "local" for artifact in manifest.artifacts)
        receipt_path = kernel.campaign_dir(campaign_id) / "artifacts" / "calibration_bundle_ref.json"
        receipt = json.loads(receipt_path.read_bytes())
        assert Path(receipt["bundle_path"]) == bundle_json
        assert receipt["bundle_file_sha256"] == sha256_file(bundle_json)
        assert (
            receipt["bundle_sha256"]
            == manifest.bundle_sha256
            == canonical_bundle_sha256(json.loads(bundle_json.read_bytes()))
        )

    knowledge_before = snapshot_package_data()
    assert all(any(path.is_relative_to(root) for path in knowledge_before) for root in immutable_roots)

    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend",
        cann="auto",
        sku="auto",
        host="local",
        profile="quick",
        ops=("matmul", "dma"),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=campaign_id),
    )
    assert summary.state is CampaignState.SUCCEEDED, summary
    assert summary.exit_code is ExitCode.OK

    assert_verified_bundle()
    attempts_before = attempt_ids()
    assert attempts_before

    resumed = calibrate_stack.resume_calibrate_stack(
        campaign_id,
        options=WorkflowRunOptions(state_dir=state_dir),
    )
    assert resumed.state is CampaignState.SUCCEEDED, resumed
    assert resumed.exit_code is ExitCode.OK
    assert attempt_ids() == attempts_before
    assert_verified_bundle()
    assert snapshot_package_data() == knowledge_before
