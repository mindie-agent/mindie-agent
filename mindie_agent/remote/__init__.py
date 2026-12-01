# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Remote SSH/MDRP v2 execution, file ops, patch, search, media, and subreaper job subsystem.

[Role] Lightweight PEP 562 lazy facade for `mindie_agent.remote` consumed by `coord`, `mcp`,
`diagnostics`, `check`, `offload`, and `cli` without eager heavy imports on package load.
[Invariants] Zero disk/network/subprocess side effects on import; strictly acyclic DAG.
[Timeouts & Locks] None.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # remote.api
    "ArtifactEntry": ("mindie_agent.remote.api", "ArtifactEntry"),
    "ArtifactManifest": ("mindie_agent.remote.api", "ArtifactManifest"),
    "AuthError": ("mindie_agent.remote.api", "AuthError"),
    "AuthProfile": ("mindie_agent.remote.api", "AuthProfile"),
    "CommandPolicyError": ("mindie_agent.remote.api", "CommandPolicyError"),
    "CommandPolicyVerdict": ("mindie_agent.remote.api", "CommandPolicyVerdict"),
    "ContainerMode": ("mindie_agent.remote.api", "ContainerMode"),
    "ContainerPinnedError": ("mindie_agent.remote.api", "ContainerPinnedError"),
    "DangerCategory": ("mindie_agent.remote.api", "DangerCategory"),
    "EditHunk": ("mindie_agent.remote.api", "EditHunk"),
    "GrepOutputMode": ("mindie_agent.remote.api", "GrepOutputMode"),
    "ImageRegion": ("mindie_agent.remote.api", "ImageRegion"),
    "JobAction": ("mindie_agent.remote.api", "JobAction"),
    "JobLifecycleState": ("mindie_agent.remote.api", "JobLifecycleState"),
    "JobOutputChunk": ("mindie_agent.remote.api", "JobOutputChunk"),
    "LeaseAttachment": ("mindie_agent.remote.api", "LeaseAttachment"),
    "PathPolicyError": ("mindie_agent.remote.api", "PathPolicyError"),
    "ReadLedgerEntry": ("mindie_agent.remote.api", "ReadLedgerEntry"),
    "RemoteApplyPatchRequest": ("mindie_agent.remote.api", "RemoteApplyPatchRequest"),
    "RemoteBashRequest": ("mindie_agent.remote.api", "RemoteBashRequest"),
    "RemoteEditRequest": ("mindie_agent.remote.api", "RemoteEditRequest"),
    "RemoteError": ("mindie_agent.remote.api", "RemoteError"),
    "RemoteGlobRequest": ("mindie_agent.remote.api", "RemoteGlobRequest"),
    "RemoteGrepRequest": ("mindie_agent.remote.api", "RemoteGrepRequest"),
    "RemoteJobRequest": ("mindie_agent.remote.api", "RemoteJobRequest"),
    "RemoteJobState": ("mindie_agent.remote.api", "RemoteJobState"),
    "RemoteLsRequest": ("mindie_agent.remote.api", "RemoteLsRequest"),
    "RemoteProbeResult": ("mindie_agent.remote.api", "RemoteProbeResult"),
    "RemoteReadRequest": ("mindie_agent.remote.api", "RemoteReadRequest"),
    "RemoteWriteRequest": ("mindie_agent.remote.api", "RemoteWriteRequest"),
    "RpcFrame": ("mindie_agent.remote.api", "RpcFrame"),
    "RpcFrameFlags": ("mindie_agent.remote.api", "RpcFrameFlags"),
    "RpcProtocolError": ("mindie_agent.remote.api", "RpcProtocolError"),
    "RpcResponse": ("mindie_agent.remote.api", "RpcResponse"),
    "RpcStreamType": ("mindie_agent.remote.api", "RpcStreamType"),
    "SshDiagnoseReport": ("mindie_agent.remote.api", "SshDiagnoseReport"),
    "SubreaperExitHook": ("mindie_agent.remote.api", "SubreaperExitHook"),
    "SubreaperStartSpec": ("mindie_agent.remote.api", "SubreaperStartSpec"),
    "TargetResolver": ("mindie_agent.remote.api", "TargetResolver"),
    "TargetSpec": ("mindie_agent.remote.api", "TargetSpec"),
    "UncertainSubmissionError": ("mindie_agent.remote.api", "UncertainSubmissionError"),
    "WriteMode": ("mindie_agent.remote.api", "WriteMode"),
    # remote.artifact_stream
    "ArtifactPullResult": ("mindie_agent.remote.artifact_stream", "ArtifactPullResult"),
    "ArtifactPushResult": ("mindie_agent.remote.artifact_stream", "ArtifactPushResult"),
    "ArtifactStream": ("mindie_agent.remote.artifact_stream", "ArtifactStream"),
    "artifact_manifest": ("mindie_agent.remote.artifact_stream", "artifact_manifest"),
    "artifact_pull": ("mindie_agent.remote.artifact_stream", "artifact_pull"),
    "artifact_push": ("mindie_agent.remote.artifact_stream", "artifact_push"),
    "remote_read_bytes": ("mindie_agent.remote.artifact_stream", "remote_read_bytes"),
    # remote.auth
    "INSTALL_PUBLIC_KEY_SH": ("mindie_agent.remote.auth", "INSTALL_PUBLIC_KEY_SH"),
    "SetupAccessResult": ("mindie_agent.remote.auth", "SetupAccessResult"),
    "askpass_main": ("mindie_agent.remote.auth", "askpass_main"),
    "auth_status": ("mindie_agent.remote.auth", "auth_status"),
    "ensure_key": ("mindie_agent.remote.auth", "ensure_key"),
    "forget_access": ("mindie_agent.remote.auth", "forget_access"),
    "setup_access": ("mindie_agent.remote.auth", "setup_access"),
    # remote.cli
    "cli_run": ("mindie_agent.remote.cli", "run"),
    # remote.command_policy
    "check_command": ("mindie_agent.remote.command_policy", "check_command"),
    "evaluate_command": ("mindie_agent.remote.command_policy", "evaluate_command"),
    "split_shell_commands": ("mindie_agent.remote.command_policy", "split_shell_commands"),
    # remote.media_image
    "ImageMetadata": ("mindie_agent.remote.media_image", "ImageMetadata"),
    "RenderedImage": ("mindie_agent.remote.media_image", "RenderedImage"),
    "inspect_image_bytes": ("mindie_agent.remote.media_image", "inspect_image_bytes"),
    "render_image": ("mindie_agent.remote.media_image", "render_image"),
    "sniff_image_magic": ("mindie_agent.remote.media_image", "sniff_image_magic"),
    # remote.ops_exec
    "REMOTE_ADMIN_ALLOWED_ACTIONS": ("mindie_agent.remote.ops_exec", "REMOTE_ADMIN_ALLOWED_ACTIONS"),
    "diagnose_remote_connection": ("mindie_agent.remote.ops_exec", "diagnose_remote_connection"),
    "dispatch_remote_admin": ("mindie_agent.remote.ops_exec", "dispatch_remote_admin"),
    "go_gated_job": ("mindie_agent.remote.ops_exec", "go_gated_job"),
    "prepare_gated_job": ("mindie_agent.remote.ops_exec", "prepare_gated_job"),
    "remote_bash": ("mindie_agent.remote.ops_exec", "remote_bash"),
    "remote_job": ("mindie_agent.remote.ops_exec", "remote_job"),
    "remote_probe": ("mindie_agent.remote.ops_exec", "remote_probe"),
    "run_remote_python_json": ("mindie_agent.remote.ops_exec", "run_remote_python_json"),
    "stop_remote_job": ("mindie_agent.remote.ops_exec", "stop_remote_job"),
    # remote.ops_files
    "build_head_tail_preview": ("mindie_agent.remote.ops_files", "build_head_tail_preview"),
    "ensure_rpc_pool": ("mindie_agent.remote.ops_files", "ensure_rpc_pool"),
    "fold_repeated_lines": ("mindie_agent.remote.ops_files", "fold_repeated_lines"),
    "get_rpc_worker_source": ("mindie_agent.remote.ops_files", "get_rpc_worker_source"),
    "get_subreaper_daemon_source": ("mindie_agent.remote.ops_files", "get_subreaper_daemon_source"),
    "remote_edit": ("mindie_agent.remote.ops_files", "remote_edit"),
    "remote_ls": ("mindie_agent.remote.ops_files", "remote_ls"),
    "remote_read": ("mindie_agent.remote.ops_files", "remote_read"),
    "remote_write": ("mindie_agent.remote.ops_files", "remote_write"),
    # remote.ops_patch
    "PatchFileOp": ("mindie_agent.remote.ops_patch", "PatchFileOp"),
    "PatchHunk": ("mindie_agent.remote.ops_patch", "PatchHunk"),
    "apply_patch_local": ("mindie_agent.remote.ops_patch", "apply_patch_local"),
    "parse_patch": ("mindie_agent.remote.ops_patch", "parse_patch"),
    "remote_apply_patch": ("mindie_agent.remote.ops_patch", "remote_apply_patch"),
    # remote.ops_search
    "DEFAULT_SENSITIVE_PATTERNS": ("mindie_agent.remote.ops_search", "DEFAULT_SENSITIVE_PATTERNS"),
    "is_sensitive_rel_path": ("mindie_agent.remote.ops_search", "is_sensitive_rel_path"),
    "remote_glob": ("mindie_agent.remote.ops_search", "remote_glob"),
    "remote_grep": ("mindie_agent.remote.ops_search", "remote_grep"),
    # remote.ssh_pool
    "RpcConnection": ("mindie_agent.remote.ssh_pool", "RpcConnection"),
    "RpcConnectionPool": ("mindie_agent.remote.ssh_pool", "RpcConnectionPool"),
    "StreamOutcome": ("mindie_agent.remote.ssh_pool", "StreamOutcome"),
    "build_ssh_argv": ("mindie_agent.remote.ssh_pool", "build_ssh_argv"),
    "diagnose_connection": ("mindie_agent.remote.ssh_pool", "diagnose_connection"),
    "discover_ssh_binary": ("mindie_agent.remote.ssh_pool", "discover_ssh_binary"),
    "get_rpc_pool": ("mindie_agent.remote.ssh_pool", "get_rpc_pool"),
    "resolve_ssh_command_for_machine": ("mindie_agent.remote.ssh_pool", "resolve_ssh_command_for_machine"),
    "run_stream": ("mindie_agent.remote.ssh_pool", "run_stream"),
    # remote.target
    "endpoint_key_for_target": ("mindie_agent.remote.target", "endpoint_key_for_target"),
    "load_machines_doc": ("mindie_agent.remote.target", "load_machines_doc"),
    "register_target_resolver": ("mindie_agent.remote.target", "register_target_resolver"),
    "resolve_target": ("mindie_agent.remote.target", "resolve_target"),
    "update_machine_entry": ("mindie_agent.remote.target", "update_machine_entry"),
    "validate_remote_path": ("mindie_agent.remote.target", "validate_remote_path"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
