#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Backward-compatible CLI facade & orchestrator for the MindIE-Agent v0.2.0 Patrol Engine.

[Invariants]
- Thin entrypoint composing cohesive sibling modules (`core`, `drivers`, `fleet`,
  `cases_minimal`, `cases_system`, `cases_chaos`) with zero legacy stand-ins.
- Every registered case (`M01..M30`, `S01..S20`, `C01..C08`, exact 58 cases) carries a mandatory
  callable physical `oracle_fn` — zero `rc == 0 and bool(out.strip())` empty-shell assertions.
- Mounts the real shipped `plugins/generated/dsh/index.mjs` for DSH (locks `W3-PATROL-001`).
- Supports all 8 hosts via `DriverRegistry` and the locked 3-client fleet (`work-mini`, `4090`,
  `lenovo`) with RAM-guarded 4-wave bucketed scheduling, immediate sandbox cleanup, and
  sanitize-before-slice redaction.
[Timeouts & Locks] Bounded subprocess/RPC timeouts via `core.PatrolScheduler` & `core._run_cmd`.
[Side-Effect Policy] `--list-cases`, `--fleet-plan`, and `--dry-run` perform zero disk/remote
writes; live runs isolate all state into temp/cache sandboxes and remove them in `finally:`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.patrol.cases_chaos import (  # noqa: E402
    CHAOS_CASE_IDS,
    CHAOS_CASE_REGISTRY,
    CHAOS_CASE_SPECS,
    cleanup_chaos_case,
    evaluate_chaos_oracle,
    run_chaos_case,
)
from scripts.patrol.cases_minimal import (  # noqa: E402
    MINIMAL_CASE_IDS,
    MINIMAL_CASE_REGISTRY,
    MINIMAL_CASE_SPECS,
    _run_m01,
    _run_m02,
    _run_m03,
    _run_m04,
    _run_m04_m05,
    _run_m05,
    _run_m06,
    _run_m07,
    _run_m08,
    _run_m09,
    _run_m10,
    _run_m11,
    _run_m12,
    _run_m13,
    _run_m14,
    _run_m15,
    _run_m16,
    _run_m17,
    _run_m18,
    _run_m19,
    _run_m20,
    _run_m21,
    _run_m22,
    _run_m23,
    _run_m24,
    _run_m25,
    _run_m26,
    _run_m27,
    _run_m28,
    _run_m29,
    _run_m30,
    _run_remote_exec,
    run_minimal_case,
)
from scripts.patrol.cases_system import (  # noqa: E402
    SYSTEM_CASE_IDS,
    SYSTEM_CASE_REGISTRY,
    SYSTEM_CASE_SPECS,
    _build_system_prompt,
    collect_system_evidence,
    evaluate_system_oracle,
    run_system_case,
)
from scripts.patrol.core import (  # noqa: E402
    ALL_HOST_IDS,
    CORPORA_BUNDLE_ENTRIES,
    DEFAULT_GROUPS,
    DEFAULT_PER_HOST_SSH_CAP,
    DESTRUCTIVE_COMMANDS,
    FORBIDDEN_SHARED_QUEUE_DIRS,
    GUI_HOST_IDS,
    HEADLESS_HOST_IDS,
    KNOWN_MCP_TOOL_NAMES,
    MIN_AVAILABLE_RAM_BYTES,
    MIN_AVAILABLE_RAM_GIB,
    RSS_WATCHDOG_GIB,
    SCHEMA_VERSION,
    VALID_GROUPS,
    VALID_SUITES,
    WAVE_ORDER,
    AdapterFamily,
    AutomationLayer,
    CaseRegistry,
    CaseResult,
    CaseSpec,
    CaseStatus,
    ConcurrencyClass,
    ConcurrencyPlan,
    DefectRecord,
    GroupId,
    GroupWorkspace,
    HostId,
    McpStdioClient,
    OracleVerdict,
    OsTag,
    PatrolConfig,
    PatrolEnvironment,
    PatrolScheduler,
    RamCircuitBreaker,
    ScheduledPlan,
    ScheduledTask,
    ScheduledWave,
    SuiteId,
    TierId,
    _build_minimal_png_bytes,
    _build_minimal_safetensors,
    _clean_subprocess_env,
    _default_corpora_root,
    _extract_mcp_tools_from_jsonl,
    _extract_tool_text,
    _normalize_mcp_tool_name,
    _resolve_host_binary,
    _run_cmd,
    _snippet,
    _utc_now,
    _win_creationflags,
    build_clean_wheel_from_archive,
    build_oracle_verdict,
    create_offline_corpora_bundle,
    install_wheel_into_clean_venv,
    is_temp_path,
    non_temp_qa_root,
    read_host_memory_bytes,
    resolve_concurrency_plan,
    resolve_git_commit,
    sanitize_text,
    seed_isolated_machines_json,
)
from scripts.patrol.drivers import (  # noqa: E402
    CODEX_LOCKED_EFFORT,
    CODEX_LOCKED_MODEL,
    CODEX_LOCKED_SERVICE_TIER,
    DEEPSEEK_ANTHROPIC_BASE_URL,
    DEEPSEEK_ANTHROPIC_DEFAULT_MODEL,
    DEEPSEEK_OPENAI_BASE_URL,
    DEFAULT_DRIVER_REGISTRY,
    DSH_LOCKED_EFFORT,
    DSH_LOCKED_MODEL,
    DSH_LOCKED_PROVIDER,
    GROUP_PROFILES,
    KIMI_DEFAULT_BASE_URL,
    KIMI_DEFAULT_MODEL,
    OMP_TOOL_TIMEOUT_MS,
    SOCKS_PROXY_ENV_KEYS,
    ClaudeCodeDriver,
    CodexDriver,
    DriverLaunchSpec,
    DriverRegistry,
    DshDriver,
    GuiChallenge,
    GuiManualCheckAdapter,
    HarnessDriver,
    KimiDriver,
    OmpDriver,
    OpencodeDriver,
    assert_model_hard_lock,
    build_codex_command,
    build_dsh_patch_yaml,
    ensure_non_temp_codex_home,
    get_driver,
    resolve_shipped_dsh_index_mjs,
)
from scripts.patrol.fleet import (  # noqa: E402
    DEFAULT_FLEET_NODES,
    VALID_FLEET_ALIASES,
    FleetNodeConfig,
    build_clean_mindie_guard_script,
    build_ephemeral_npu_seed,
    build_fleet_ssh_argv,
    decode_win_ps_utf16le_b64,
    decode_wsl2_b64_payload,
    encode_win_ps_utf16le_b64,
    encode_wsl2_b64_payload,
    get_fleet_node,
    list_fleet_nodes,
    merge_fleet_dashboard,
    render_fleet_markdown,
)

__all__ = (
    "ALL_HOST_IDS",
    "CHAOS_CASE_IDS",
    "CHAOS_CASE_REGISTRY",
    "CHAOS_CASE_SPECS",
    "CODEX_LOCKED_EFFORT",
    "CODEX_LOCKED_MODEL",
    "CODEX_LOCKED_SERVICE_TIER",
    "CORPORA_BUNDLE_ENTRIES",
    "DEEPSEEK_ANTHROPIC_BASE_URL",
    "DEEPSEEK_ANTHROPIC_DEFAULT_MODEL",
    "DEEPSEEK_OPENAI_BASE_URL",
    "DEFAULT_DRIVER_REGISTRY",
    "DEFAULT_FLEET_NODES",
    "DEFAULT_GROUPS",
    "DEFAULT_PER_HOST_SSH_CAP",
    "DESTRUCTIVE_COMMANDS",
    "DSH_LOCKED_EFFORT",
    "DSH_LOCKED_MODEL",
    "DSH_LOCKED_PROVIDER",
    "FORBIDDEN_SHARED_QUEUE_DIRS",
    "GROUP_PROFILES",
    "GUI_HOST_IDS",
    "HEADLESS_HOST_IDS",
    "KIMI_DEFAULT_BASE_URL",
    "KIMI_DEFAULT_MODEL",
    "KNOWN_MCP_TOOL_NAMES",
    "MINIMAL_CASE_IDS",
    "MINIMAL_CASE_REGISTRY",
    "MINIMAL_CASE_SPECS",
    "MIN_AVAILABLE_RAM_BYTES",
    "MIN_AVAILABLE_RAM_GIB",
    "OMP_TOOL_TIMEOUT_MS",
    "RSS_WATCHDOG_GIB",
    "SCHEMA_VERSION",
    "SOCKS_PROXY_ENV_KEYS",
    "SYSTEM_CASE_IDS",
    "SYSTEM_CASE_REGISTRY",
    "SYSTEM_CASE_SPECS",
    "VALID_FLEET_ALIASES",
    "VALID_GROUPS",
    "VALID_SUITES",
    "WAVE_ORDER",
    "AdapterFamily",
    "AutomationLayer",
    "CaseRegistry",
    "CaseResult",
    "CaseSpec",
    "CaseStatus",
    "ClaudeCodeDriver",
    "CodexDriver",
    "ConcurrencyClass",
    "ConcurrencyPlan",
    "DefectRecord",
    "DriverLaunchSpec",
    "DriverRegistry",
    "DshDriver",
    "FleetNodeConfig",
    "GroupId",
    "GroupWorkspace",
    "GuiChallenge",
    "GuiManualCheckAdapter",
    "HarnessDriver",
    "HostId",
    "KimiDriver",
    "McpStdioClient",
    "OmpDriver",
    "OpencodeDriver",
    "OracleVerdict",
    "OsTag",
    "PatrolConfig",
    "PatrolEnvironment",
    "PatrolScheduler",
    "RamCircuitBreaker",
    "ScheduledPlan",
    "ScheduledTask",
    "ScheduledWave",
    "SuiteId",
    "TierId",
    "_build_minimal_png_bytes",
    "_build_minimal_safetensors",
    "_build_system_prompt",
    "_clean_subprocess_env",
    "_default_corpora_root",
    "_extract_mcp_tools_from_jsonl",
    "_extract_tool_text",
    "_normalize_mcp_tool_name",
    "_resolve_host_binary",
    "_run_cmd",
    "_run_m01",
    "_run_m02",
    "_run_m03",
    "_run_m04",
    "_run_m04_m05",
    "_run_m05",
    "_run_m06",
    "_run_m07",
    "_run_m08",
    "_run_m09",
    "_run_m10",
    "_run_m11",
    "_run_m12",
    "_run_m13",
    "_run_m14",
    "_run_m15",
    "_run_m16",
    "_run_m17",
    "_run_m18",
    "_run_m19",
    "_run_m20",
    "_run_m21",
    "_run_m22",
    "_run_m23",
    "_run_m24",
    "_run_m25",
    "_run_m26",
    "_run_m27",
    "_run_m28",
    "_run_m29",
    "_run_m30",
    "_run_remote_exec",
    "_snippet",
    "_utc_now",
    "_win_creationflags",
    "assert_model_hard_lock",
    "build_arg_parser",
    "build_case_registry",
    "build_clean_mindie_guard_script",
    "build_clean_wheel_from_archive",
    "build_codex_command",
    "build_dsh_patch_yaml",
    "build_ephemeral_npu_seed",
    "build_fleet_ssh_argv",
    "build_oracle_verdict",
    "cleanup_chaos_case",
    "cleanup_environment",
    "collect_system_evidence",
    "create_offline_corpora_bundle",
    "decode_win_ps_utf16le_b64",
    "decode_wsl2_b64_payload",
    "encode_win_ps_utf16le_b64",
    "encode_wsl2_b64_payload",
    "ensure_non_temp_codex_home",
    "evaluate_chaos_oracle",
    "evaluate_system_oracle",
    "get_driver",
    "get_fleet_node",
    "install_wheel_into_clean_venv",
    "is_temp_path",
    "list_fleet_nodes",
    "main",
    "merge_fleet_dashboard",
    "non_temp_qa_root",
    "provision_case_workspace",
    "provision_environment",
    "read_host_memory_bytes",
    "render_fleet_markdown",
    "render_markdown_report",
    "resolve_concurrency_plan",
    "resolve_git_commit",
    "resolve_shipped_dsh_index_mjs",
    "run_chaos_case",
    "run_minimal_case",
    "run_patrol",
    "run_system_case",
    "sanitize_text",
    "seed_isolated_machines_json",
)


def build_case_registry() -> CaseRegistry:
    """Build the unified 58-case registry (`M01..M30` + `S01..S20` + `C01..C08`)."""
    registry = CaseRegistry()
    registry.register_many(tuple(MINIMAL_CASE_REGISTRY.values()))
    registry.register_many(tuple(SYSTEM_CASE_REGISTRY.values()))
    registry.register_many(tuple(CHAOS_CASE_REGISTRY.values()))
    return registry


def _build_group_workspace(
    *,
    group: HostId,
    work_dir: Path,
    extracted_src: Path,
    venv_python: Path,
    config_home: Path,
    data_home: Path,
    corpora_root: Path | None,
    host_alias: str,
    container_alias: str | None,
    remote_sandbox: str,
    remote_hq_dir: str,
    run_tag: str,
) -> GroupWorkspace:
    """Provision a driver-backed isolated `GroupWorkspace` for any of the 8 supported hosts."""
    assert remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    driver = DEFAULT_DRIVER_REGISTRY.get(group)
    launch = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=config_home,
        data_home=data_home,
        repo_root=extracted_src,
        prompt="<placeholder>",
        corpora_root=corpora_root,
        run_tag=run_tag,
    )
    codex_prefix: tuple[str, ...] = ()
    dsh_patch_path: Path | None = None
    dsh_host_mjs_path: Path | None = None
    dsh_cli_prefix: tuple[str, ...] = ()

    if group == "codex":
        codex_prefix = tuple(launch.argv[:-1]) if launch.argv else ()
    elif group == "dsh":
        dsh_patch_path = launch.generated_files.get("cordis_patch")
        dsh_host_mjs_path = resolve_shipped_dsh_index_mjs(extracted_src)
        dsh_cli_prefix = tuple(launch.argv[:-1]) if launch.argv else ()

    return GroupWorkspace(
        group=group,
        host_alias=host_alias,
        container_alias=container_alias,
        config_home=config_home,
        data_home=data_home,
        remote_sandbox=remote_sandbox,
        remote_hq_dir=remote_hq_dir,
        codex_cli_prefix=codex_prefix,
        dsh_patch_path=dsh_patch_path,
        dsh_host_mjs_path=dsh_host_mjs_path,
        dsh_cli_prefix=dsh_cli_prefix,
        launch_spec=launch,
    )


def provision_environment(config: PatrolConfig) -> PatrolEnvironment:
    """Build clean wheel + venv, sync offline corpora, seed isolated `machines.json` & host configs."""
    assert_model_hard_lock()
    commit = resolve_git_commit(config.repo_root, config.target_tag)
    run_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    work_dir = Path(tempfile.mkdtemp(prefix=f"mindie-qa-patrol-{run_id}-"))
    corpora_root = _default_corpora_root(config.repo_root, config.corpora_root)

    if config.reuse_venv_python is not None:
        venv_python = config.reuse_venv_python
        venv_cli = venv_python.parent / ("mindie-agent.exe" if sys.platform == "win32" else "mindie-agent")
        extracted_src = config.repo_root
        wheel_path: Path | None = None
    else:
        extracted_src, wheel_path = build_clean_wheel_from_archive(config.repo_root, config.target_tag, work_dir)
        venv_python, venv_cli = install_wheel_into_clean_venv(wheel_path, work_dir / "venv")

    corpora_bundle: Path | None = None
    if corpora_root is not None and corpora_root.is_dir():
        corpora_bundle = create_offline_corpora_bundle(corpora_root, work_dir / "corpora-bundle.tar.gz")

    groups: dict[HostId, GroupWorkspace] = {}
    for group in config.groups:
        cfg_home = work_dir / f"cfg-{group}"
        data_home = work_dir / f"data-{group}"
        cfg_home.mkdir(parents=True, exist_ok=True)
        data_home.mkdir(parents=True, exist_ok=True)

        host_alias = config.host_for(group)
        ctr_alias = config.container_for(group)
        seed_isolated_machines_json(
            cfg_home,
            endpoints_source=config.endpoints_source,
            machines_source=config.machines_source,
            default_alias=host_alias,
        )

        if corpora_bundle is not None:
            sync_env = _clean_subprocess_env(config_home=cfg_home, data_home=data_home, corpora_root=corpora_root)
            rc, _, err, _ = _run_cmd(
                [str(venv_cli), "kb", "sync", "--offline-bundle", str(corpora_bundle)],
                cwd=work_dir,
                env=sync_env,
                timeout_s=120.0,
            )
            if rc != 0:
                raise RuntimeError(f"Offline kb sync failed for {group}: {sanitize_text(err.strip())}")

        remote_sandbox = f"/tmp/mindie-qa-{run_id}-{group}"
        remote_hq_dir = f"{remote_sandbox}/hq"
        groups[group] = _build_group_workspace(
            group=group,
            work_dir=work_dir / f"host-{group}",
            extracted_src=extracted_src,
            venv_python=venv_python,
            config_home=cfg_home,
            data_home=data_home,
            corpora_root=corpora_root,
            host_alias=host_alias,
            container_alias=ctr_alias,
            remote_sandbox=remote_sandbox,
            remote_hq_dir=remote_hq_dir,
            run_tag=f"{run_id}-{group}",
        )

    return PatrolEnvironment(
        run_id=run_id,
        work_dir=work_dir,
        target_tag=config.target_tag,
        target_commit=commit,
        extracted_src=extracted_src,
        wheel_path=wheel_path,
        venv_python=venv_python,
        venv_cli=venv_cli,
        corpora_root=corpora_root,
        corpora_bundle=corpora_bundle,
        groups=groups,
        extra_remote_sandboxes={g: [] for g in config.groups},
    )


def provision_case_workspace(
    env: PatrolEnvironment,
    group: HostId,
    case_id: str,
) -> GroupWorkspace:
    """Create a fully isolated per-case workspace so concurrent cases never clash on state/HQ."""
    base_ws = env.groups[group]
    safe_case = re.sub(r"[^A-Za-z0-9_-]", "", case_id).lower()
    case_root = env.work_dir / "cases" / f"{group}-{safe_case}"
    cfg_home = case_root / "cfg"
    data_home = case_root / "data"
    cfg_home.mkdir(parents=True, exist_ok=True)
    data_home.mkdir(parents=True, exist_ok=True)

    src_machines = base_ws.config_home / "machines.json"
    if src_machines.is_file():
        shutil.copy2(src_machines, cfg_home / "machines.json")

    src_kb = base_ws.data_home / "kb"
    if src_kb.is_dir() and not (data_home / "kb").exists():
        shutil.copytree(src_kb, data_home / "kb")

    remote_sandbox = f"/tmp/mindie-qa-{env.run_id}-{group}-{safe_case}"
    remote_hq_dir = f"{remote_sandbox}/hq"
    assert remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    env.extra_remote_sandboxes.setdefault(group, []).append(remote_sandbox)

    return _build_group_workspace(
        group=group,
        work_dir=case_root,
        extracted_src=env.extracted_src,
        venv_python=env.venv_python,
        config_home=cfg_home,
        data_home=data_home,
        corpora_root=env.corpora_root,
        host_alias=base_ws.host_alias,
        container_alias=base_ws.container_alias,
        remote_sandbox=remote_sandbox,
        remote_hq_dir=remote_hq_dir,
        run_tag=f"{env.run_id}-{group}-{safe_case}",
    )


def cleanup_environment(env: PatrolEnvironment, *, keep_local_temp: bool = False) -> bool:
    """Clean up all remote `/tmp/mindie-qa-<run>-*` sandboxes, driver cleanup paths & local temp."""
    all_clean = True
    for group, ws in env.groups.items():
        sandboxes = [ws.remote_sandbox, *env.extra_remote_sandboxes.get(group, ())]
        valid_paths = sorted({p for p in sandboxes if p.startswith("/tmp/mindie-qa-")})
        if valid_paths:
            sub_env = _clean_subprocess_env(
                config_home=ws.config_home,
                data_home=ws.data_home,
                corpora_root=env.corpora_root,
                strip_host_vars=(group == "dsh"),
            )
            targets = [ws.host_alias]
            if ws.container_alias:
                targets.append(ws.container_alias)
            rm_cmd = "rm -rf " + " ".join(valid_paths)
            for target in targets:
                rc, _, _, _ = _run_cmd(
                    [str(env.venv_cli), "remote", "bash", "--target", target, "--command", rm_cmd],
                    cwd=env.work_dir,
                    env=sub_env,
                    timeout_s=30.0,
                )
                if rc != 0:
                    all_clean = False
        if not keep_local_temp and ws.launch_spec is not None:
            for cpath in getattr(ws.launch_spec, "cleanup_paths", ()):
                path_obj = Path(cpath)
                if path_obj.exists():
                    shutil.rmtree(path_obj, ignore_errors=True)
    if env.owns_work_dir and not keep_local_temp and env.work_dir.exists():
        shutil.rmtree(env.work_dir, ignore_errors=True)
    return all_clean


def _selected_cases(
    suite: SuiteId,
    case_filter: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    wanted = {c.upper() for c in case_filter}
    mins = MINIMAL_CASE_IDS if suite in ("minimal", "all") else ()
    syss = SYSTEM_CASE_IDS if suite in ("system", "all") else ()
    chaos = CHAOS_CASE_IDS if suite in ("chaos", "all") else ()
    if wanted:
        mins = tuple(c for c in mins if c in wanted)
        syss = tuple(c for c in syss if c in wanted)
        chaos = tuple(c for c in chaos if c in wanted)
    return mins, syss, chaos


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a concise sanitized Markdown battle report from structured JSON report."""
    conc = report.get("concurrency_plan", {})
    lines: list[str] = [
        f"# MindIE-Agent Live Patrol Report (`{report['target_tag']}`)",
        "",
        f"- **Schema Version**: `{report.get('schema_version', SCHEMA_VERSION)}`",
        f"- **Target Commit**: `{report['target_commit']}`",
        f"- **Suite**: `{report['suite']}` | **Dry Run**: `{report['dry_run']}`",
        f"- **Groups**: `{', '.join(report['groups'])}`",
        (
            f"- **RAM-Guarded Concurrency**: `mode={conc.get('mode', 'auto')}`, "
            f"`max_total={conc.get('max_total_workers', 1)}`, `per_group={conc.get('per_group_workers', 1)}`, "
            f"`host_ram={conc.get('host_total_ram_gib', 0)} GiB`, `min_avail_guard={conc.get('min_avail_ram_gib', 1.5)} GiB`"
        ),
        f"- **Timestamp (UTC)**: `{report['started_at']}` -> `{report['finished_at']}`",
        "",
        "## Group Summary",
        "",
        "| Group | Minimal (M01..M30) | System (S01..S20) | Chaos (C01..C08) | P0 | P1 | P2 | Cleanup Verified |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for grp_report in report.get("group_reports", {}).values():
        s = grp_report["summary"]
        lines.append(
            f"| `{grp_report['group']}` | {s['minimal_passed']}/{s['minimal_total']} "
            f"| {s['system_passed']}/{s['system_total']} "
            f"| {s.get('chaos_passed', 0)}/{s.get('chaos_total', 0)} "
            f"| {s['p0']} | {s['p1']} | {s['p2']} | `{grp_report['cleanup_verified']}` |"
        )
    lines.append("")
    for grp_key, grp_report in report.get("group_reports", {}).items():
        lines.extend([f"## Group `{grp_key}` (`{grp_report['group']}`)", ""])
        lines.extend(["| Case | Status | Mode | Duration (ms) | Evidence |", "| --- | --- | --- | ---: | --- |"])
        for entry in (
            *grp_report.get("minimal_cases", ()),
            *grp_report.get("system_cases", ()),
            *grp_report.get("chaos_cases", ()),
        ):
            ev = sanitize_text(str(entry["evidence_summary"])).replace("|", "\\|").replace("\n", " ")[:140]
            lines.append(
                f"| `{entry['case_id']}` | **{entry['status']}** | `{entry['execution_mode']}` "
                f"| {entry['duration_ms']:.1f} | {ev} |"
            )
        lines.append("")
    return sanitize_text("\n".join(lines) + "\n")


def _dry_run_prefix(
    group: HostId,
    *,
    plan_dir: Path,
    venv_py: Path,
    cfg_home: Path,
    data_home: Path,
    corpora_root: Path | None,
) -> tuple[str, ...]:
    if group == "codex":
        return build_codex_command(
            work_dir=plan_dir,
            venv_python=venv_py,
            config_home=cfg_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
    if group == "dsh":
        return (
            _resolve_host_binary("dsh"),
            "--profile",
            "headless",
            "--patch",
            str(plan_dir / "cordis.patch.yml"),
            "--json",
        )
    if group == "cc":
        return (
            _resolve_host_binary("claude"),
            "--bare",
            "-p",
            "--output-format",
            "json",
            "--strict-mcp-config",
        )
    if group == "oc":
        return (
            _resolve_host_binary("opencode"),
            "run",
            "--standalone",
            "--auto",
            "--archived",
            "--format",
            "json",
        )
    if group == "kimi":
        return (_resolve_host_binary("kimi"), "-p", "--auto", "--output-format", "stream-json")
    if group == "omp":
        return (
            _resolve_host_binary("omp"),
            "-p",
            "--mode=json",
            "--auto-approve",
            "--approval-mode=yolo",
            "--no-session",
        )
    return (f"gui-l3-manual-{group}",)


def _write_reports(report: Mapping[str, Any], config: PatrolConfig) -> None:
    if config.out_json is not None:
        config.out_json.parent.mkdir(parents=True, exist_ok=True)
        config.out_json.write_text(
            sanitize_text(json.dumps(report, indent=2, ensure_ascii=False)) + "\n",
            encoding="utf-8",
        )
    if config.out_md is not None:
        config.out_md.parent.mkdir(parents=True, exist_ok=True)
        config.out_md.write_text(render_markdown_report(report), encoding="utf-8")


def _record_defect_if_failed(
    *,
    res: CaseResult,
    group: HostId,
    group_label: str,
    spec: CaseSpec,
    defect_seq: int,
    defects: list[dict[str, Any]],
) -> tuple[CaseResult, int]:
    if res.status != "FAIL":
        return res, defect_seq
    did = f"PATROL-{group.upper()}-{spec.id}-{defect_seq:02d}"
    severity = (
        res.oracle_verdict.defect_severity
        if res.oracle_verdict is not None and res.oracle_verdict.defect_severity is not None
        else "P1"
    )
    suspected = (
        res.oracle_verdict.suspected_module
        if res.oracle_verdict is not None and res.oracle_verdict.suspected_module
        else spec.domain
    )
    defects.append(
        DefectRecord(
            id=did,
            severity=severity,
            case_id=spec.id,
            host_group=group_label,
            exact_command=res.exact_command,
            observed_output=res.evidence_summary,
            expected=f"{spec.id} ({spec.title}) passes all physical oracle checks",
            suspected_module=suspected,
        ).to_dict()
    )
    return dataclasses.replace(res, defect_ids=(did,)), defect_seq + 1


def run_patrol(config: PatrolConfig) -> dict[str, Any]:
    """[Cohesive-Pipeline] Execute dry-run plan or 4-wave RAM-guarded live patrol and emit report."""
    assert_model_hard_lock()
    started_at = _utc_now()
    mins, syss, chaos = _selected_cases(config.suite, config.case_filter)
    commit = resolve_git_commit(config.repo_root, config.target_tag)
    plan = resolve_concurrency_plan(config.concurrency, group_count=len(config.groups))
    registry = build_case_registry()

    if config.dry_run:
        plan_dir = Path("/tmp/mindie-qa-dry-run")
        corpora_root = _default_corpora_root(config.repo_root, config.corpora_root)
        group_reports: dict[str, Any] = {}
        for group in config.groups:
            profile = GROUP_PROFILES[group]
            cfg_home = plan_dir / f"cfg-{group}"
            data_home = plan_dir / f"data-{group}"
            venv_py = plan_dir / "venv" / "bin" / "python"
            host_alias = config.host_for(group)
            ctr_alias = config.container_for(group)
            prefix = _dry_run_prefix(
                group,
                plan_dir=plan_dir,
                venv_py=venv_py,
                cfg_home=cfg_home,
                data_home=data_home,
                corpora_root=corpora_root,
            )
            min_entries = [
                CaseResult(
                    case_id=cid,
                    status="DRY_RUN",
                    execution_mode="dry_run",
                    duration_ms=0.0,
                    exact_command=f"planned {cid} for {group} on {host_alias} (sandbox=/tmp/mindie-qa-<run>-{group}-{cid.lower()})",
                    mcp_tools_called=(),
                    evidence_summary="dry-run only; per-case isolated cfg/data/hq; physical oracle required; zero side effects",
                ).to_dict()
                for cid in mins
            ]
            sys_entries = [
                CaseResult(
                    case_id=cid,
                    status="DRY_RUN",
                    execution_mode=f"dry_run_{group}",
                    duration_ms=0.0,
                    exact_command=" ".join(prefix) + f' "<{cid} prompt>"',
                    mcp_tools_called=(),
                    evidence_summary="dry-run only; per-case isolated cfg/data/hq; physical oracle required; zero side effects",
                ).to_dict()
                for cid in syss
            ]
            chaos_entries = [
                CaseResult(
                    case_id=cid,
                    status="DRY_RUN",
                    execution_mode=f"dry_run_chaos_{group}",
                    duration_ms=0.0,
                    exact_command=f"planned chaos {cid} for {group} on {host_alias} (isolated sandbox + cleanup)",
                    mcp_tools_called=(),
                    evidence_summary="dry-run only; destructive-isolated wave; physical oracle + cleanup required",
                ).to_dict()
                for cid in chaos
            ]
            group_reports[group] = {
                "group": profile["group_label"],
                "target_tag": config.target_tag,
                "target_commit": commit,
                "model_config": dict(profile["model_config"]),
                "remote_targets": {"host_alias": host_alias, "container_alias": ctr_alias},
                "isolated_hq_dir_template": f"/tmp/mindie-qa-<run>-{group}-<case>/hq",
                "cli_prefix": list(prefix),
                "minimal_cases": min_entries,
                "system_cases": sys_entries,
                "chaos_cases": chaos_entries,
                "defects": [],
                "cleanup_verified": True,
                "summary": {
                    "minimal_passed": 0,
                    "minimal_total": len(min_entries),
                    "system_passed": 0,
                    "system_total": len(sys_entries),
                    "chaos_passed": 0,
                    "chaos_total": len(chaos_entries),
                    "p0": 0,
                    "p1": 0,
                    "p2": 0,
                },
            }
        report = {
            "schema_version": SCHEMA_VERSION,
            "target_tag": config.target_tag,
            "target_commit": commit,
            "suite": config.suite,
            "groups": list(config.groups),
            "dry_run": True,
            "concurrency_plan": plan.to_dict(),
            "started_at": started_at,
            "finished_at": _utc_now(),
            "corpora_root_detected": corpora_root is not None,
            "group_reports": group_reports,
        }
        _write_reports(report, config)
        return report

    env = provision_environment(config)
    scheduler = PatrolScheduler(
        max_total_workers=plan.max_total_workers,
        per_driver_workers=plan.per_group_workers,
        per_host_ssh_cap=DEFAULT_PER_HOST_SSH_CAP,
    )
    group_reports = {}
    cleanup_ok = False
    try:
        tasks: list[ScheduledTask] = []
        for group in config.groups:
            host_alias = env.groups[group].host_alias
            for cid in (*mins, *syss, *chaos):
                spec = registry[cid]
                tasks.append(
                    ScheduledTask(
                        spec=spec,
                        host_id=group,
                        ascend_host=host_alias if spec.requires_npu else "",
                        payload=(spec.tier, group, cid),
                    )
                )

        def _execute_scheduled(task: ScheduledTask) -> tuple[TierId, HostId, str, CaseResult]:
            tier, grp, cid = cast(tuple[TierId, HostId, str], task.payload)
            case_ws = provision_case_workspace(env, grp, cid)
            try:
                if tier == "minimal":
                    res = run_minimal_case(
                        env,
                        grp,
                        cid,
                        secondary_probe_host=config.secondary_probe_host,
                        workspace=case_ws,
                    )
                elif tier == "system":
                    res = run_system_case(env, grp, cid, workspace=case_ws)
                else:
                    res = run_chaos_case(env, grp, cid, workspace=case_ws)
            finally:
                if not config.keep_temp and case_ws.launch_spec is not None:
                    for cpath in getattr(case_ws.launch_spec, "cleanup_paths", ()):
                        path_obj = Path(cpath)
                        if path_obj.exists():
                            shutil.rmtree(path_obj, ignore_errors=True)
            return tier, grp, cid, res

        completed = scheduler.run_bucketed(tasks, _execute_scheduled)
        result_map: dict[tuple[TierId, HostId, str], CaseResult] = {
            (tier, grp, cid): res for tier, grp, cid, res in completed
        }

        for group in config.groups:
            ws = env.groups[group]
            profile = GROUP_PROFILES[group]
            group_label = str(profile["group_label"])
            min_results: list[dict[str, Any]] = []
            sys_results: list[dict[str, Any]] = []
            chaos_results: list[dict[str, Any]] = []
            defects: list[dict[str, Any]] = []
            defect_seq = 1
            for cid in mins:
                res, defect_seq = _record_defect_if_failed(
                    res=result_map[("minimal", group, cid)],
                    group=group,
                    group_label=group_label,
                    spec=registry[cid],
                    defect_seq=defect_seq,
                    defects=defects,
                )
                min_results.append(res.to_dict())
            for cid in syss:
                res, defect_seq = _record_defect_if_failed(
                    res=result_map[("system", group, cid)],
                    group=group,
                    group_label=group_label,
                    spec=registry[cid],
                    defect_seq=defect_seq,
                    defects=defects,
                )
                sys_results.append(res.to_dict())
            for cid in chaos:
                res, defect_seq = _record_defect_if_failed(
                    res=result_map[("chaos", group, cid)],
                    group=group,
                    group_label=group_label,
                    spec=registry[cid],
                    defect_seq=defect_seq,
                    defects=defects,
                )
                chaos_results.append(res.to_dict())
            group_reports[group] = {
                "group": group_label,
                "target_tag": config.target_tag,
                "target_commit": env.target_commit,
                "model_config": dict(profile["model_config"]),
                "remote_targets": {"host_alias": ws.host_alias, "container_alias": ws.container_alias},
                "minimal_cases": min_results,
                "system_cases": sys_results,
                "chaos_cases": chaos_results,
                "defects": defects,
                "cleanup_verified": False,
                "summary": {
                    "minimal_passed": sum(1 for r in min_results if r["status"] == "PASS"),
                    "minimal_total": len(min_results),
                    "system_passed": sum(1 for r in sys_results if r["status"] == "PASS"),
                    "system_total": len(sys_results),
                    "chaos_passed": sum(1 for r in chaos_results if r["status"] == "PASS"),
                    "chaos_total": len(chaos_results),
                    "p0": sum(1 for d in defects if d["severity"] == "P0"),
                    "p1": sum(1 for d in defects if d["severity"] == "P1"),
                    "p2": sum(1 for d in defects if d["severity"] == "P2"),
                },
            }
    finally:
        cleanup_ok = cleanup_environment(env, keep_local_temp=config.keep_temp)
        for grp in group_reports.values():
            grp["cleanup_verified"] = cleanup_ok

    report = {
        "schema_version": SCHEMA_VERSION,
        "target_tag": config.target_tag,
        "target_commit": env.target_commit,
        "suite": config.suite,
        "groups": list(config.groups),
        "dry_run": False,
        "concurrency_plan": {**plan.to_dict(), "ram_pause_events": scheduler.breaker.pause_events},
        "started_at": started_at,
        "finished_at": _utc_now(),
        "cleanup_verified": cleanup_ok,
        "group_reports": group_reports,
    }
    _write_reports(report, config)
    return report


def _parse_groups_arg(raw: str) -> tuple[HostId, ...]:
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError(f"--groups must be a comma-separated subset of {sorted(VALID_GROUPS)}")
    expanded: list[HostId] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok == "all":
            candidates: Sequence[HostId] = ALL_HOST_IDS
        elif tok == "headless":
            candidates = HEADLESS_HOST_IDS
        elif tok in VALID_GROUPS:
            candidates = (cast(HostId, tok),)
        else:
            raise ValueError(
                f"Unknown host group {tok!r}; expected subset of {sorted(VALID_GROUPS)}, 'all', or 'headless'"
            )
        for cand in candidates:
            if cand not in seen:
                seen.add(cand)
                expanded.append(cand)
    return tuple(expanded)


def _emit_list_cases() -> int:
    registry = build_case_registry()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "total_cases": len(registry),
        "hosts": list(ALL_HOST_IDS),
        "fleet_nodes": list(VALID_FLEET_ALIASES),
        "minimal": [
            {
                "id": s.id,
                "domain": s.domain,
                "title": s.title,
                "requires_npu": s.requires_npu,
                "concurrency_class": s.concurrency_class,
                "automation_layer": s.automation_layer,
                "srs_ids": list(s.srs_ids),
            }
            for s in registry.by_tier("minimal")
        ],
        "system": [
            {
                "id": s.id,
                "domain": s.domain,
                "title": s.title,
                "requires_npu": s.requires_npu,
                "concurrency_class": s.concurrency_class,
                "automation_layer": s.automation_layer,
                "srs_ids": list(s.srs_ids),
            }
            for s in registry.by_tier("system")
        ],
        "chaos": [
            {
                "id": s.id,
                "domain": s.domain,
                "title": s.title,
                "requires_npu": s.requires_npu,
                "concurrency_class": s.concurrency_class,
                "automation_layer": s.automation_layer,
                "srs_ids": list(s.srs_ids),
            }
            for s in registry.by_tier("chaos")
        ],
    }
    sys.stdout.write(sanitize_text(json.dumps(payload, indent=2, ensure_ascii=False)) + "\n")
    return 0


def _emit_fleet_plan() -> int:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "fleet_nodes": [
            {
                "alias": node.alias,
                "os_tag": node.os_tag,
                "transport": node.transport,
                "wsl_distro": node.wsl_distro,
                "max_headless_workers": node.max_headless_workers,
                "max_minimal_workers": node.max_minimal_workers,
                "preserve_clean_mindie_dir": node.preserve_clean_mindie_dir,
                "assigned_hosts": list(node.assigned_hosts),
            }
            for node in list_fleet_nodes()
        ],
    }
    sys.stdout.write(sanitize_text(json.dumps(payload, indent=2, ensure_ascii=False)) + "\n")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MindIE-Agent v0.2.0 modular live patrol engine (8 hosts, 58 physical-oracle cases, 3-client fleet)."
    )
    parser.add_argument("--list-cases", action="store_true", help="List all 58 registered cases as JSON and exit 0.")
    parser.add_argument("--fleet-plan", action="store_true", help="Print the locked 3-client fleet plan as JSON and exit 0.")
    parser.add_argument("--target-tag", default="HEAD", help="Git tag/ref to archive and wheel-build.")
    parser.add_argument(
        "--groups",
        default="codex,dsh",
        help="Comma-separated host groups (codex,dsh,cc,oc,kimi,omp,agy,wb), 'headless', or 'all'.",
    )
    parser.add_argument("--suite", default="all", choices=sorted(VALID_SUITES), help="Test suite scope.")
    parser.add_argument(
        "--concurrency",
        default="auto",
        help="RAM-guarded parallel worker budget ('auto' or positive integer; default: auto).",
    )
    parser.add_argument("--remote-host", default=None, help="Primary Ascend host alias (no raw IPs).")
    parser.add_argument("--remote-container", default=None, help="Optional Ascend container alias.")
    parser.add_argument("--dsh-remote-host", default=None, help="Optional separate host alias for DSH group.")
    parser.add_argument("--dsh-remote-container", default=None, help="Optional separate container alias for DSH.")
    parser.add_argument("--secondary-probe-host", default=None, help="Optional idle A2 read-only probe alias.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Git repository root containing target tag.",
    )
    parser.add_argument("--corpora-root", type=Path, default=None, help="Path to mindie-corpora checkout.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON battle report path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown battle report path.")
    parser.add_argument("--case", action="append", default=[], help="Optional repeatable case ID filter (e.g. M01).")
    parser.add_argument("--dry-run", action="store_true", help="Plan only; zero host/remote writes or builds.")
    parser.add_argument("--keep-temp", action="store_true", help="Retain local temp dir after run for debugging.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    ns = parser.parse_args(argv)
    if ns.list_cases:
        return _emit_list_cases()
    if ns.fleet_plan:
        return _emit_fleet_plan()
    if not ns.remote_host:
        parser.error("--remote-host is required unless --list-cases or --fleet-plan is specified")
    try:
        groups_tuple = _parse_groups_arg(ns.groups)
    except ValueError as exc:
        parser.error(str(exc))
    if ns.concurrency.strip().lower() != "auto":
        try:
            if int(ns.concurrency) < 1:
                raise ValueError
        except ValueError:
            parser.error("--concurrency must be 'auto' or an integer >= 1")
    cfg = PatrolConfig(
        target_tag=ns.target_tag,
        groups=groups_tuple,
        suite=cast(SuiteId, ns.suite),
        remote_host=ns.remote_host,
        remote_container=ns.remote_container,
        dsh_remote_host=ns.dsh_remote_host,
        dsh_remote_container=ns.dsh_remote_container,
        secondary_probe_host=ns.secondary_probe_host,
        repo_root=ns.repo_root.resolve(),
        corpora_root=ns.corpora_root.resolve() if ns.corpora_root else None,
        out_json=ns.out.resolve() if ns.out else None,
        out_md=ns.md_out.resolve() if ns.md_out else None,
        dry_run=bool(ns.dry_run),
        keep_temp=bool(ns.keep_temp),
        concurrency=str(ns.concurrency),
        case_filter=tuple(ns.case),
    )
    report = run_patrol(cfg)
    summary_line = {
        "schema_version": report["schema_version"],
        "target_tag": report["target_tag"],
        "target_commit": report["target_commit"][:12],
        "suite": report["suite"],
        "dry_run": report["dry_run"],
        "concurrency_plan": report["concurrency_plan"],
        "groups": {k: v["summary"] for k, v in report["group_reports"].items()},
    }
    sys.stdout.write(sanitize_text(json.dumps(summary_line, ensure_ascii=False)) + "\n")
    if cfg.dry_run:
        return 0
    any_fail = any(
        (v["summary"]["minimal_passed"] < v["summary"]["minimal_total"])
        or (v["summary"]["system_passed"] < v["summary"]["system_total"])
        or (v["summary"].get("chaos_passed", 0) < v["summary"].get("chaos_total", 0))
        for v in report["group_reports"].values()
    )
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
