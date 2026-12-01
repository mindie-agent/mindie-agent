# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend L1-L4 graded knowledge retrieval, distillation, and publish subsystem.

[Role] Thin PEP 562 lazy public export facade preserving strict physical read/write isolation.
[Invariants]
- Top-level import executes zero heavy submodule imports (no query_engine, snapshot, sync,
  publish, distill, git_host, maintenance, state_store, sqlite3, or yaml on bare package import).
- All public exports resolve lazily via PEP 562 __getattr__.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CORPUS_SCHEMA_VERSION": ("mindie_agent.knowledge.api", "CORPUS_SCHEMA_VERSION"),
    "DISTILL_CANDIDATE_SCHEMA": ("mindie_agent.knowledge.api", "DISTILL_CANDIDATE_SCHEMA"),
    "DISTILL_INPUT_V2_SCHEMA": ("mindie_agent.knowledge.api", "DISTILL_INPUT_V2_SCHEMA"),
    "EXPLAIN_RESULT_SCHEMA": ("mindie_agent.knowledge.api", "EXPLAIN_RESULT_SCHEMA"),
    "INDEX_SCHEMA_VERSION": ("mindie_agent.knowledge.api", "INDEX_SCHEMA_VERSION"),
    "QUERY_RESULT_SCHEMA": ("mindie_agent.knowledge.api", "QUERY_RESULT_SCHEMA"),
    "STAGED_CONTRIBUTION_SCHEMA": ("mindie_agent.knowledge.api", "STAGED_CONTRIBUTION_SCHEMA"),
    "UNIT_SCHEMA_VERSION": ("mindie_agent.knowledge.api", "UNIT_SCHEMA_VERSION"),
    "ApplicabilityResult": ("mindie_agent.knowledge.api", "ApplicabilityResult"),
    "ConditionalAvoidEntry": ("mindie_agent.knowledge.api", "ConditionalAvoidEntry"),
    "DistillMaterial": ("mindie_agent.knowledge.api", "DistillMaterial"),
    "DistillProposal": ("mindie_agent.knowledge.api", "DistillProposal"),
    "DistillReceipt": ("mindie_agent.knowledge.api", "DistillReceipt"),
    "GradedUnit": ("mindie_agent.knowledge.api", "GradedUnit"),
    "KbExplainRequest": ("mindie_agent.knowledge.api", "KbExplainRequest"),
    "KbExplainResponse": ("mindie_agent.knowledge.api", "KbExplainResponse"),
    "KbQueryRequest": ("mindie_agent.knowledge.api", "KbQueryRequest"),
    "KbQueryResponse": ("mindie_agent.knowledge.api", "KbQueryResponse"),
    "KnowledgeReadEngine": ("mindie_agent.knowledge.api", "KnowledgeReadEngine"),
    "NavigationCard": ("mindie_agent.knowledge.api", "NavigationCard"),
    "ParsedRef": ("mindie_agent.knowledge.api", "ParsedRef"),
    "PublishIntent": ("mindie_agent.knowledge.api", "PublishIntent"),
    "PublishReceipt": ("mindie_agent.knowledge.api", "PublishReceipt"),
    "QuickDistillInput": ("mindie_agent.knowledge.api", "QuickDistillInput"),
    "RelocatedRef": ("mindie_agent.knowledge.api", "RelocatedRef"),
    "RevisionMismatch": ("mindie_agent.knowledge.api", "RevisionMismatch"),
    "StaleAncestor": ("mindie_agent.knowledge.api", "StaleAncestor"),
    "SyncReceipt": ("mindie_agent.knowledge.api", "SyncReceipt"),
    "UnitBodyView": ("mindie_agent.knowledge.api", "UnitBodyView"),
    "UnitIdentity": ("mindie_agent.knowledge.api", "UnitIdentity"),
    "UnitProvenance": ("mindie_agent.knowledge.api", "UnitProvenance"),
    "UnitTriggers": ("mindie_agent.knowledge.api", "UnitTriggers"),
    "generate_mcp_tool_schemas": ("mindie_agent.knowledge.api", "generate_mcp_tool_schemas"),
    "KnowledgeEngine": ("mindie_agent.knowledge.query_engine", "KnowledgeEngine"),
    "create_read_engine": ("mindie_agent.knowledge.query_engine", "create_read_engine"),
    "SnapshotManager": ("mindie_agent.knowledge.snapshot", "SnapshotManager"),
    "build_snapshot": ("mindie_agent.knowledge.snapshot", "build_snapshot"),
    "resolve_kb_root": ("mindie_agent.knowledge.snapshot", "resolve_kb_root"),
    "write_snapshot": ("mindie_agent.knowledge.snapshot", "write_snapshot"),
    "normalize_node_prefix": ("mindie_agent.knowledge.uri", "normalize_node_prefix"),
    "parse_ref": ("mindie_agent.knowledge.uri", "parse_ref"),
    "KbStateStore": ("mindie_agent.knowledge.state_store", "KbStateStore"),
    "inspect_db_health": ("mindie_agent.knowledge.state_store", "inspect_db_health"),
    "allows_capture": ("mindie_agent.knowledge.distill", "allows_capture"),
    "allows_publication": ("mindie_agent.knowledge.distill", "allows_publication"),
    "run_distill": ("mindie_agent.knowledge.distill", "run_distill"),
    "scaffold_distill_proposal": ("mindie_agent.knowledge.distill", "scaffold_distill_proposal"),
    "run_sync": ("mindie_agent.knowledge.sync", "run_sync"),
    "freeze_batch": ("mindie_agent.knowledge.publish", "freeze_batch"),
    "reconcile_intents": ("mindie_agent.knowledge.publish", "reconcile_intents"),
    "run_publish": ("mindie_agent.knowledge.publish", "run_publish"),
    "GitHostAdapter": ("mindie_agent.knowledge.git_host", "GitHostAdapter"),
    "BareGitPushAdapter": ("mindie_agent.knowledge.git_host", "BareGitPushAdapter"),
    "GitHubAdapter": ("mindie_agent.knowledge.git_host", "GitHubAdapter"),
    "GitCodeAdapter": ("mindie_agent.knowledge.git_host", "GitCodeAdapter"),
    "GitLabGiteaAdapter": ("mindie_agent.knowledge.git_host", "GitLabGiteaAdapter"),
    "build_git_host_adapter": ("mindie_agent.knowledge.git_host", "build_git_host_adapter"),
    "evaluate_retrieval_suite": ("mindie_agent.knowledge.maintenance", "evaluate_retrieval_suite"),
    "run_doctor": ("mindie_agent.knowledge.maintenance", "run_doctor"),
    "run_lint": ("mindie_agent.knowledge.maintenance", "run_lint"),
    "run_publication_check": ("mindie_agent.knowledge.maintenance", "run_publication_check"),
    "run_redact_check": ("mindie_agent.knowledge.maintenance", "run_redact_check"),
    "kb_cli_main": ("mindie_agent.knowledge.cli", "main"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS.keys()))


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
