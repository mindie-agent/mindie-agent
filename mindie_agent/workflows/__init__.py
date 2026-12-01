# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layer-3 resumable workflow package: frozen API contracts and unified CampaignKernel.

[Role] Public package facade re-exporting frozen workflow contracts (`api.py`) and
daemonless resumable campaign engine (`kernel.py`).
[Invariants] Zero torch/torch_npu imports; zero disk/network/subprocess side effects on import.
[Timeouts & Locks] Pure re-export module; no locks or timeouts.
[Side-Effect Policy] Strictly read-only import facade.
"""

from __future__ import annotations

from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    AttemptRecord,
    CalibrationBundleManifest,
    CalibrationSimAlignment,
    CalibrationSkuMismatchError,
    CampaignCancelledError,
    CampaignError,
    CampaignLockedError,
    CampaignNotFoundError,
    CampaignReconcileRequiredError,
    CampaignSpec,
    CampaignState,
    CampaignSummary,
    FailureClass,
    ModelBlueprint,
    ReconcileRequest,
    ReconcileResult,
    ReconcileRunningHook,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitExecutor,
    UnitRecord,
    UnitState,
    WorkflowRegistry,
    WorkflowRunner,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import (
    CAMPAIGN_SCHEMA_VERSION,
    CampaignKernel,
    abort_campaign,
    compute_idempotency_key,
    enforce_generation_retention,
    inspect_campaign,
    list_campaigns,
    reconcile_unit,
    recover_receipts_journal,
    request_campaign_abort,
    resolve_campaigns_root,
    status_campaign,
)

__all__ = (
    "CAMPAIGN_SCHEMA_VERSION",
    "DEFAULT_WORKFLOW_REGISTRY",
    "SUMMARY_MAX_BYTES",
    "ArtifactRecord",
    "AttemptRecord",
    "CalibrationBundleManifest",
    "CalibrationSimAlignment",
    "CalibrationSkuMismatchError",
    "CampaignCancelledError",
    "CampaignError",
    "CampaignKernel",
    "CampaignLockedError",
    "CampaignNotFoundError",
    "CampaignReconcileRequiredError",
    "CampaignSpec",
    "CampaignState",
    "CampaignSummary",
    "FailureClass",
    "ModelBlueprint",
    "ReconcileRequest",
    "ReconcileResult",
    "ReconcileRunningHook",
    "StageSpec",
    "UnitContext",
    "UnitExecutionResult",
    "UnitExecutor",
    "UnitRecord",
    "UnitState",
    "WorkUnitSpec",
    "WorkflowRegistry",
    "WorkflowRunOptions",
    "WorkflowRunner",
    "WorkflowType",
    "abort_campaign",
    "compute_idempotency_key",
    "enforce_generation_retention",
    "inspect_campaign",
    "list_campaigns",
    "reconcile_unit",
    "recover_receipts_journal",
    "request_campaign_abort",
    "resolve_campaigns_root",
    "status_campaign",
)
