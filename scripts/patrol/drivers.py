# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""8-host patrol launch drivers, locked model routing, and OMP/GUI verification gates.

[Role] Provide the `HarnessDriver` Protocol, immutable `DriverLaunchSpec` / `GuiChallenge`
DTOs, `GROUP_PROFILES` metadata for all 8 MindIE-Agent hosts (`codex`, `dsh`, `cc`, `oc`,
`kimi`, `omp`, `agy`, `wb`), 7 concrete drivers (6 headless L1 CLIs + L3 GUI manual-check
adapter), `DriverRegistry`, and `DEFAULT_DRIVER_REGISTRY`.
[Invariants]
- Codex hard-locks Magpie (`home/codex/gpt-6.2-sol`, `xhigh`, `priority`) and rejects any
  OS temp path for `CODEX_HOME` (must live under `.cache/mindie-qa-runs/`).
- DSH mounts the real shipped `plugins/generated/dsh/index.mjs` via Cordis `--patch` YAML
  (disabling `llm-deepseek-account`, `mindie-agent-skill`, `mindie-agent-host`) and strips
  `ALL_PROXY` / `all_proxy` plus ambient `CLAUDE_*` / `CODEX_*`.
- Kimi routes strictly to the Kimi For Coding API (`https://api.kimi.com/coding/v1`,
  `kimi-for-coding`), isolates both `KIMI_CODE_HOME` and `KIMI_HOME`, and never touches
  DeepSeek, Moonshot, or user `~/.kimi/installed.json`.
- Claude Code routes to DeepSeek Anthropic-compat (`https://api.deepseek.com/anthropic`),
  OpenCode and OMP route to DeepSeek V4.1 OpenAI-compat (`https://api.deepseek.com/v1`),
  OMP enforces `timeout=660000`, `omp 19.3.0` top-level flags, Win11 `BUN_INSTALL`, and G1-G4.
- L3 GUI hosts (`agy`, `wb`) require physical 16-byte hex nonce + SHA-256 ack verification.
[Timeouts & Locks] Pure launch-spec generation and static gate checks (<5ms, zero locks).
[Side-Effect Policy] Writes only isolated per-run host config files inside `work_dir`
(plus non-temp `CODEX_HOME` directory under `.cache/mindie-qa-runs/`); never mutates user
host configs or global state.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from .core import (
    ALL_HOST_IDS,
    GUI_HOST_IDS,
    HEADLESS_HOST_IDS,
    AdapterFamily,
    AutomationLayer,
    HostId,
    OracleVerdict,
    _extract_mcp_tools_from_jsonl,
    _resolve_host_binary,
    is_temp_path,
    non_temp_qa_root,
    sanitize_text,
)

__all__ = (
    "CODEX_LOCKED_EFFORT",
    "CODEX_LOCKED_MODEL",
    "CODEX_LOCKED_SERVICE_TIER",
    "DEEPSEEK_ANTHROPIC_BASE_URL",
    "DEEPSEEK_ANTHROPIC_DEFAULT_MODEL",
    "DEEPSEEK_OPENAI_BASE_URL",
    "DEFAULT_DRIVER_REGISTRY",
    "DSH_LOCKED_EFFORT",
    "DSH_LOCKED_MODEL",
    "DSH_LOCKED_PROVIDER",
    "GROUP_PROFILES",
    "KIMI_DEFAULT_BASE_URL",
    "KIMI_DEFAULT_MODEL",
    "OMP_TOOL_TIMEOUT_MS",
    "SOCKS_PROXY_ENV_KEYS",
    "ClaudeCodeDriver",
    "CodexDriver",
    "DriverLaunchSpec",
    "DriverRegistry",
    "DshDriver",
    "GuiChallenge",
    "GuiManualCheckAdapter",
    "HarnessDriver",
    "KimiDriver",
    "OmpDriver",
    "OpencodeDriver",
    "assert_model_hard_lock",
    "build_codex_command",
    "build_dsh_patch_yaml",
    "ensure_non_temp_codex_home",
    "get_driver",
    "resolve_shipped_dsh_index_mjs",
)

# ---------------------------------------------------------------------------
# Locked Model Routing & 8-Host Profile Constants
# ---------------------------------------------------------------------------

CODEX_LOCKED_MODEL: str = "home/codex/gpt-6.2-sol"
CODEX_LOCKED_EFFORT: str = "xhigh"
CODEX_LOCKED_SERVICE_TIER: str = "priority"

DSH_LOCKED_PROVIDER: str = "deepseek-official"
DSH_LOCKED_MODEL: str = "deepseek-flash"
DSH_LOCKED_EFFORT: str = "max"

DEEPSEEK_OPENAI_BASE_URL: str = "https://api.deepseek.com"
DEEPSEEK_ANTHROPIC_BASE_URL: str = "https://api.deepseek.com/anthropic"
DEEPSEEK_ANTHROPIC_DEFAULT_MODEL: str = "claude-sonnet-4-5"

KIMI_DEFAULT_BASE_URL: str = "https://api.kimi.com/coding/v1"
KIMI_DEFAULT_MODEL: str = "kimi-for-coding"

OMP_TOOL_TIMEOUT_MS: int = 660_000
SOCKS_PROXY_ENV_KEYS: tuple[str, ...] = ("ALL_PROXY", "all_proxy")

_HEX_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_OMP_SKIP_DIRS: frozenset[str] = frozenset({"node_modules", "dist", ".git", "__pycache__"})
_OMP_SOURCE_SUFFIXES: frozenset[str] = frozenset({".ts", ".mjs", ".js"})
_OMP_BARE_PY_SPAWN_RE = re.compile(
    r"""\b(?:spawn|spawnSync|execFile|execFileSync|exec|execSync)\s*\([^)]*['"]python3?(?:\.exe)?['"]"""
)
_OMP_SHELL_PY_RE = re.compile(r"""\b(?:exec|execSync)\s*\([^)]*\bpython3\b""")

GROUP_PROFILES: Mapping[HostId, Mapping[str, Any]] = {
    "codex": {
        "group_label": "codex-magpie-6.2-sol-xhigh-fast",
        "host_flag": "codex",
        "adapter_family": "codex",
        "automation_layer": "L1",
        "max_schema_bytes": 5_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_exec_command",
        "job_tool": "remote_write_stdin",
        "read_tool": "remote_read",
        "write_tool": "remote_write",
        "edit_tool": "remote_edit",
        "apply_patch_tool": "remote_apply_patch",
        "glob_tool": "remote_glob",
        "grep_tool": "remote_grep",
        "ls_tool": "remote_ls",
        "model_config": {
            "model": CODEX_LOCKED_MODEL,
            "reasoning_effort": CODEX_LOCKED_EFFORT,
            "service_tier": CODEX_LOCKED_SERVICE_TIER,
        },
    },
    "dsh": {
        "group_label": "dsh-dsv4.1-max",
        "host_flag": "dsh",
        "adapter_family": "canonical",
        "automation_layer": "L1",
        "max_schema_bytes": 6_000,
        "expected_tool_count": 11,
        "exec_tool": "remote_bash",
        "job_tool": "remote_job",
        "read_tool": "remote_read",
        "write_tool": "remote_write",
        "edit_tool": "remote_edit",
        "apply_patch_tool": "remote_apply_patch",
        "glob_tool": "remote_glob",
        "grep_tool": "remote_grep",
        "ls_tool": "remote_ls",
        "model_config": {
            "provider": DSH_LOCKED_PROVIDER,
            "model": DSH_LOCKED_MODEL,
            "reasoningEffort": DSH_LOCKED_EFFORT,
            "base_url": DEEPSEEK_OPENAI_BASE_URL,
        },
    },
    "cc": {
        "group_label": "cc-dsv4.1-anthropic-compat",
        "host_flag": "cc",
        "adapter_family": "claude_wb",
        "automation_layer": "L1",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_Bash",
        "job_tool": "remote_Task",
        "read_tool": "remote_Read",
        "write_tool": "remote_Write",
        "edit_tool": "remote_Edit",
        "apply_patch_tool": "remote_ApplyPatch",
        "glob_tool": "remote_Glob",
        "grep_tool": "remote_Grep",
        "ls_tool": "remote_Ls",
        "model_config": {
            "provider": "deepseek-anthropic",
            "base_url": DEEPSEEK_ANTHROPIC_BASE_URL,
            "model": DEEPSEEK_ANTHROPIC_DEFAULT_MODEL,
        },
    },
    "oc": {
        "group_label": "oc-dsv4.1-openai-compat",
        "host_flag": "oc",
        "adapter_family": "canonical",
        "automation_layer": "L1",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_bash",
        "job_tool": "remote_job",
        "read_tool": "remote_read",
        "write_tool": "remote_write",
        "edit_tool": "remote_edit",
        "apply_patch_tool": "remote_apply_patch",
        "glob_tool": "remote_glob",
        "grep_tool": "remote_grep",
        "ls_tool": "remote_ls",
        "model_config": {
            "provider": "deepseek",
            "base_url": f"{DEEPSEEK_OPENAI_BASE_URL}/v1",
            "model": f"deepseek/{DSH_LOCKED_MODEL}",
        },
    },
    "kimi": {
        "group_label": "kimi-coding-api",
        "host_flag": "kimi",
        "adapter_family": "kimi",
        "automation_layer": "L1",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_Bash",
        "job_tool": "remote_Task",
        "read_tool": "remote_Read",
        "write_tool": "remote_Write",
        "edit_tool": "remote_Edit",
        "apply_patch_tool": "remote_ApplyPatch",
        "glob_tool": "remote_Glob",
        "grep_tool": "remote_Grep",
        "ls_tool": "remote_Ls",
        "model_config": {
            "provider": "kimi-for-coding",
            "base_url": KIMI_DEFAULT_BASE_URL,
            "model": KIMI_DEFAULT_MODEL,
        },
    },
    "omp": {
        "group_label": "omp-dsv4.1-openai-compat",
        "host_flag": "omp",
        "adapter_family": "canonical",
        "automation_layer": "L1",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_bash",
        "job_tool": "remote_job",
        "read_tool": "remote_read",
        "write_tool": "remote_write",
        "edit_tool": "remote_edit",
        "apply_patch_tool": "remote_apply_patch",
        "glob_tool": "remote_glob",
        "grep_tool": "remote_grep",
        "ls_tool": "remote_ls",
        "model_config": {
            "provider": "deepseek",
            "base_url": f"{DEEPSEEK_OPENAI_BASE_URL}/v1",
            "model": f"deepseek/{DSH_LOCKED_MODEL}",
            "tool_timeout_ms": OMP_TOOL_TIMEOUT_MS,
        },
    },
    "agy": {
        "group_label": "agy-gui-l3-manual",
        "host_flag": "agy",
        "adapter_family": "agy",
        "automation_layer": "L3",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_run_command",
        "job_tool": "remote_manage_task",
        "read_tool": "remote_read_file",
        "write_tool": "remote_write_file",
        "edit_tool": "remote_edit_file",
        "apply_patch_tool": "remote_apply_patch",
        "glob_tool": "remote_find_by_name",
        "grep_tool": "remote_grep_search",
        "ls_tool": "remote_list_dir",
        "model_config": {
            "automation_layer": "L3",
            "mode": "gui_manual_nonce_ack",
        },
    },
    "wb": {
        "group_label": "wb-gui-l3-manual",
        "host_flag": "wb",
        "adapter_family": "claude_wb",
        "automation_layer": "L3",
        "max_schema_bytes": 6_500,
        "expected_tool_count": 11,
        "exec_tool": "remote_Bash",
        "job_tool": "remote_Task",
        "read_tool": "remote_Read",
        "write_tool": "remote_Write",
        "edit_tool": "remote_Edit",
        "apply_patch_tool": "remote_ApplyPatch",
        "glob_tool": "remote_Glob",
        "grep_tool": "remote_Grep",
        "ls_tool": "remote_Ls",
        "model_config": {
            "automation_layer": "L3",
            "mode": "gui_manual_nonce_ack",
        },
    },
}


# ---------------------------------------------------------------------------
# Frozen DTOs & Standalone Helper Functions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriverLaunchSpec:
    """Immutable launch specification returned by a host driver."""

    argv: tuple[str, ...]
    env_overrides: Mapping[str, str]
    env_removals: tuple[str, ...] = ()
    cwd: Path = Path(".")
    cleanup_paths: tuple[Path, ...] = ()
    generated_files: Mapping[str, Path] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GuiChallenge:
    """Physical L3 nonce + SHA-256 verification challenge for GUI hosts (`agy`, `wb`)."""

    host_id: Literal["agy", "wb"]
    nonce: str
    expected_sha256: str
    remote_nonce_path: str
    remote_ack_path: str
    gui_prompt: str


def _normalize_openai_v1_url(raw_url: str | None) -> str:
    cleaned = (raw_url or f"{DEEPSEEK_OPENAI_BASE_URL}/v1").strip().rstrip("/")
    if not cleaned:
        return f"{DEEPSEEK_OPENAI_BASE_URL}/v1"
    return cleaned if cleaned.endswith("/v1") else f"{cleaned}/v1"


def _base_mindie_env(
    *,
    config_home: Path,
    data_home: Path,
    corpora_root: Path | None,
) -> dict[str, str]:
    env: dict[str, str] = {
        "MINDIE_CONFIG_HOME": str(config_home),
        "MINDIE_DATA_HOME": str(data_home),
        "MINDIE_DIAGNOSTICS_ROOT": str(data_home / "diagnostics"),
        "MINDIE_DISABLE_UPDATE_CHECK": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GCM_INTERACTIVE": "never",
    }
    if corpora_root is not None:
        env["MINDIE_KB_FEEDS_ROOT"] = str(corpora_root)
    return env


def ensure_non_temp_codex_home(path: Path) -> Path:
    """Reject any OS temp path for `CODEX_HOME` and return the validated `Path`."""
    candidate = Path(path)
    posix = candidate.as_posix()
    resolved_posix = candidate.resolve(strict=False).as_posix()
    temp_root = Path(tempfile.gettempdir()).resolve(strict=False).as_posix().rstrip("/")
    in_system_temp = bool(
        temp_root and (resolved_posix == temp_root or resolved_posix.startswith(temp_root + "/"))
    )
    if (
        is_temp_path(candidate)
        or posix == "/tmp"
        or posix.startswith(("/tmp/", "/private/tmp/"))
        or resolved_posix == "/tmp"
        or resolved_posix.startswith(("/tmp/", "/private/tmp/"))
        or "/var/folders/" in posix
        or "/var/folders/" in resolved_posix
        or in_system_temp
    ):
        raise ValueError(
            f"CODEX_HOME must reside outside OS temp directories: {sanitize_text(str(candidate))}"
        )
    return candidate


def resolve_shipped_dsh_index_mjs(repo_root: Path) -> Path:
    """Return the resolved path to the shipped `plugins/generated/dsh/index.mjs` artifact."""
    shipped = (Path(repo_root) / "plugins" / "generated" / "dsh" / "index.mjs").resolve()
    if not shipped.is_file():
        raise FileNotFoundError(
            f"Shipped DSH plugin index.mjs not found at {sanitize_text(str(shipped))}"
        )
    return shipped


def assert_model_hard_lock() -> None:
    """Verify locked model routing for Magpie Codex, DSH, and Kimi defaults."""
    codex_cfg = GROUP_PROFILES["codex"]["model_config"]
    codex_model = str(codex_cfg.get("model", ""))
    if codex_model != CODEX_LOCKED_MODEL or not codex_model.startswith("home/codex/"):
        raise RuntimeError(f"Magpie Model Hard Lock violation: {codex_model!r}")
    if (
        codex_cfg.get("reasoning_effort") != CODEX_LOCKED_EFFORT
        or codex_cfg.get("service_tier") != CODEX_LOCKED_SERVICE_TIER
    ):
        raise RuntimeError(f"Codex effort/tier hard lock violation: {codex_cfg!r}")

    dsh_cfg = GROUP_PROFILES["dsh"]["model_config"]
    if (
        dsh_cfg.get("provider") != DSH_LOCKED_PROVIDER
        or dsh_cfg.get("model") != DSH_LOCKED_MODEL
        or dsh_cfg.get("reasoningEffort") != DSH_LOCKED_EFFORT
    ):
        raise RuntimeError(f"DSH model hard lock violation: {dsh_cfg!r}")

    kimi_url_lower = KIMI_DEFAULT_BASE_URL.lower()
    kimi_cfg = GROUP_PROFILES["kimi"]["model_config"]
    kimi_cfg_url = str(kimi_cfg.get("base_url", ""))
    if (
        KIMI_DEFAULT_BASE_URL != "https://api.kimi.com/coding/v1"
        or KIMI_DEFAULT_MODEL != "kimi-for-coding"
        or "api.deepseek." in kimi_url_lower
        or "api.moonshot." in kimi_url_lower
        or kimi_cfg_url != KIMI_DEFAULT_BASE_URL
        or kimi_cfg.get("model") != KIMI_DEFAULT_MODEL
    ):
        raise RuntimeError(
            f"Kimi default routing hard lock violation: url={kimi_cfg_url!r} model={kimi_cfg.get('model')!r}"
        )


def build_codex_command(
    *,
    work_dir: Path,
    venv_python: Path,
    config_home: Path,
    data_home: Path,
    corpora_root: Path | None,
    codex_bin: str | None = None,
    prompt: str | None = None,
) -> tuple[str, ...]:
    """Build isolated `codex exec` command enforcing the Magpie model hard lock."""
    assert_model_hard_lock()
    binary = codex_bin or _resolve_host_binary("codex")
    env_parts = [
        f"MINDIE_DATA_HOME={json.dumps(str(data_home))}",
        f"MINDIE_CONFIG_HOME={json.dumps(str(config_home))}",
        'MINDIE_DISABLE_UPDATE_CHECK="1"',
    ]
    if corpora_root is not None:
        env_parts.append(f"MINDIE_KB_FEEDS_ROOT={json.dumps(str(corpora_root))}")
    env_table = "{" + ",".join(env_parts) + "}"
    cmd: list[str] = [
        binary,
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "-C",
        str(work_dir),
        "-c",
        f"model={json.dumps(CODEX_LOCKED_MODEL)}",
        "-c",
        f"model_reasoning_effort={json.dumps(CODEX_LOCKED_EFFORT)}",
        "-c",
        f"service_tier={json.dumps(CODEX_LOCKED_SERVICE_TIER)}",
        "-c",
        'plugins."mindie-agent@mindie-agent".enabled=false',
        "-c",
        f"mcp_servers.mindie-agent.command={json.dumps(str(venv_python))}",
        "-c",
        'mcp_servers.mindie-agent.args=["-B","-X","utf8","-m","mindie_agent.mcp","--host","codex"]',
        "-c",
        f"mcp_servers.mindie-agent.env={env_table}",
    ]
    if prompt is not None:
        cmd.append(prompt)
    return tuple(cmd)


def _normalize_dsh_base_url(raw_url: str | None) -> str:
    url = (raw_url or DEEPSEEK_ANTHROPIC_BASE_URL).strip() or DEEPSEEK_ANTHROPIC_BASE_URL
    if url.rstrip("/") == DEEPSEEK_OPENAI_BASE_URL:
        return DEEPSEEK_ANTHROPIC_BASE_URL
    return url


def build_dsh_patch_yaml(
    *,
    skills_dir: Path,
    host_mjs_path: Path,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
) -> str:
    """Build Cordis array-schema `--patch` YAML mounting the shipped DSH `index.mjs`."""
    assert_model_hard_lock()
    mjs_uri = Path(host_mjs_path).resolve(strict=False).as_uri()
    base_url = _normalize_dsh_base_url(llm_base_url)
    model = (llm_model or DSH_LOCKED_MODEL).strip() or DSH_LOCKED_MODEL
    return (
        "- id: llm-deepseek-account\n"
        "  disabled: true\n"
        "\n"
        "- id: llm-deepseek\n"
        "  config:\n"
        f"    baseURL: {json.dumps(base_url)}\n"
        "    apiKeyEnv: DEEPSEEK_API_KEY\n"
        "\n"
        "- id: agent-default-model\n"
        '  name: "@deepseek-ai/dsh-agent-default-model"\n'
        "  config:\n"
        f"    provider: {DSH_LOCKED_PROVIDER}\n"
        f"    model: {json.dumps(model)}\n"
        f"    reasoningEffort: {DSH_LOCKED_EFFORT}\n"
        "\n"
        "- id: mindie-agent-skill\n"
        "  disabled: true\n"
        "\n"
        "- id: mindie-agent-host\n"
        "  disabled: true\n"
        "\n"
        "- insert:\n"
        "    - id: mindie-v020-qa-skill\n"
        '      name: "@deepseek-ai/dsh-skill-filesystem"\n'
        "      config:\n"
        "        providerName: mindie-v020\n"
        "        includeDefaultRoots: false\n"
        "        watch: false\n"
        "        customSkillDirs:\n"
        f"          - {json.dumps(str(skills_dir))}\n"
        "\n"
        "    - id: mindie-v020-qa-mcp\n"
        f"      name: {json.dumps(mjs_uri)}\n"
        "      inject:\n"
        "        - agents\n"
        "      config:\n"
        "        mcpPluginUrl: !!js >-\n"
        "          process.getBuiltinModule('node:url').pathToFileURL("
        "process.getBuiltinModule('node:module').createRequire(baseUrl)"
        ".resolve('@deepseek-ai/dsh-mcp-client')).href\n"
    )


# ---------------------------------------------------------------------------
# HarnessDriver Protocol & 7 Concrete Driver Classes (8 Hosts)
# ---------------------------------------------------------------------------


@runtime_checkable
class HarnessDriver(Protocol):
    """Uniform launch & metadata contract implemented by all 8 host drivers."""

    host_id: HostId
    adapter_family: AdapterFamily
    automation_layer: AutomationLayer
    max_schema_bytes: int
    expected_tool_count: int

    @property
    def model_config(self) -> Mapping[str, Any]: ...

    @property
    def profile(self) -> Mapping[str, Any]: ...

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec: ...

    def parse_mcp_tools(self, stdout: str) -> tuple[str, ...]: ...


class _BaseHostDriver:
    """Shared read-only metadata accessors and JSONL MCP tool parser for host drivers."""

    host_id: HostId
    adapter_family: AdapterFamily
    automation_layer: AutomationLayer
    max_schema_bytes: int
    expected_tool_count: int = 11

    @property
    def profile(self) -> Mapping[str, Any]:
        return GROUP_PROFILES[self.host_id]

    @property
    def model_config(self) -> Mapping[str, Any]:
        return dict(GROUP_PROFILES[self.host_id]["model_config"])

    def parse_mcp_tools(self, stdout: str) -> tuple[str, ...]:
        return _extract_mcp_tools_from_jsonl(stdout)


class CodexDriver(_BaseHostDriver):
    """Headless L1 driver for Codex CLI locked to Magpie (`home/codex/gpt-6.2-sol`)."""

    host_id: HostId = "codex"
    adapter_family: AdapterFamily = "codex"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 5_500

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del env, platform
        assert_model_hard_lock()
        raw_tag = (run_tag or f"codex-{work_dir.name}-{secrets.token_hex(4)}").strip()
        safe_tag = _SAFE_TAG_RE.sub("-", raw_tag).strip("-") or f"codex-{secrets.token_hex(4)}"
        qa_root = non_temp_qa_root(safe_tag, repo_root=repo_root)
        codex_home = ensure_non_temp_codex_home(qa_root / "hosts" / "codex")

        prefix = build_codex_command(
            work_dir=work_dir,
            venv_python=venv_python,
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
            codex_bin=host_bin,
            prompt=None,
        )
        argv = (*prefix, *extra_flags, prompt)
        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides["CODEX_HOME"] = str(codex_home)
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=("PYTHONPATH",),
            cwd=work_dir,
            cleanup_paths=(codex_home, qa_root),
            generated_files={},
        )


class DshDriver(_BaseHostDriver):
    """Headless L1 driver for DSH mounting shipped `plugins/generated/dsh/index.mjs`."""

    host_id: HostId = "dsh"
    adapter_family: AdapterFamily = "canonical"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 6_000

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del venv_python, run_tag, platform
        assert_model_hard_lock()
        active_env = os.environ if env is None else env
        host_mjs_path = resolve_shipped_dsh_index_mjs(repo_root)

        shipped_skills = (Path(repo_root) / "plugins" / "generated" / "dsh" / "skills").resolve()
        dsh_dir = work_dir / "hosts" / "dsh"
        dsh_config_dir = dsh_dir / "config"
        dsh_dir.mkdir(parents=True, exist_ok=True)
        dsh_config_dir.mkdir(parents=True, exist_ok=True)
        skills_dir = shipped_skills if shipped_skills.is_dir() else (dsh_dir / "skills")
        if not skills_dir.exists():
            skills_dir.mkdir(parents=True, exist_ok=True)

        llm_api_key = active_env.get("MINDIE_QA_LLM_API_KEY") or active_env.get(
            "DEEPSEEK_API_KEY", ""
        )
        llm_base_url = _normalize_dsh_base_url(active_env.get("MINDIE_QA_LLM_BASE_URL"))
        llm_model = (
            active_env.get("MINDIE_QA_LLM_MODEL") or DSH_LOCKED_MODEL
        ).strip() or DSH_LOCKED_MODEL

        patch_yml = dsh_dir / "cordis.patch.yml"
        patch_yml.write_text(
            build_dsh_patch_yaml(
                skills_dir=skills_dir,
                host_mjs_path=host_mjs_path,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
            ),
            encoding="utf-8",
        )

        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides.update(
            {
                "DEEPSEEK_API_KEY": llm_api_key,
                "MINDIE_QA_LLM_BASE_URL": llm_base_url,
                "MINDIE_QA_LLM_MODEL": llm_model,
                "DSH_HOME": str(dsh_dir),
                "DSH_CONFIG_DIR": str(dsh_config_dir),
                "DSH_PROFILE": "headless",
                "DSH_PERMISSION_MODE": "danger-full-access",
                "DSH_TELEMETRY_MODE": "DISABLED",
            }
        )
        for key in active_env:
            if key.startswith(("CLAUDE_", "CODEX_")):
                env_overrides[key] = ""

        dsh_bin = host_bin or _resolve_host_binary("dsh")
        argv = (
            dsh_bin,
            "--profile",
            "headless",
            "--patch",
            str(patch_yml),
            "--json",
            *extra_flags,
            prompt,
        )
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=SOCKS_PROXY_ENV_KEYS,
            cwd=work_dir,
            cleanup_paths=(dsh_dir,),
            generated_files={"cordis_patch": patch_yml},
        )


class ClaudeCodeDriver(_BaseHostDriver):
    """Headless L1 driver for Claude Code routed to DeepSeek Anthropic-compat."""

    host_id: HostId = "cc"
    adapter_family: AdapterFamily = "claude_wb"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 6_500

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del run_tag, platform
        active_env = os.environ if env is None else env
        anthropic_base_url = (
            active_env.get("MINDIE_QA_LLM_ANTHROPIC_BASE_URL")
            or active_env.get("ANTHROPIC_BASE_URL")
            or DEEPSEEK_ANTHROPIC_BASE_URL
        ).strip() or DEEPSEEK_ANTHROPIC_BASE_URL
        anthropic_api_key = active_env.get("MINDIE_QA_LLM_API_KEY", "")
        anthropic_model = (
            active_env.get("MINDIE_QA_LLM_ANTHROPIC_MODEL") or DEEPSEEK_ANTHROPIC_DEFAULT_MODEL
        ).strip() or DEEPSEEK_ANTHROPIC_DEFAULT_MODEL

        claude_dir = work_dir / "hosts" / "claude"
        claude_dir.mkdir(parents=True, exist_ok=True)
        mcp_env = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        mcp_json = claude_dir / "mcp.json"
        mcp_payload = {
            "mcpServers": {
                "mindie-agent": {
                    "command": str(venv_python),
                    "args": ["-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", "cc"],
                    "timeout": OMP_TOOL_TIMEOUT_MS,
                    "env": mcp_env,
                }
            }
        }
        mcp_json.write_text(json.dumps(mcp_payload, indent=2) + "\n", encoding="utf-8")

        plugin_dir = (Path(repo_root) / "plugins" / "generated" / "cc").resolve()
        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides.update(
            {
                "ANTHROPIC_BASE_URL": anthropic_base_url,
                "ANTHROPIC_API_KEY": anthropic_api_key,
                "CLAUDE_CONFIG_DIR": str(claude_dir),
            }
        )

        claude_bin = host_bin or _resolve_host_binary("claude")
        argv = (
            claude_bin,
            "--bare",
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--dangerously-skip-permissions",
            "--mcp-config",
            str(mcp_json),
            "--strict-mcp-config",
            "--plugin-dir",
            str(plugin_dir),
            "--model",
            anthropic_model,
            *extra_flags,
            prompt,
        )
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=("PYTHONPATH",),
            cwd=work_dir,
            cleanup_paths=(claude_dir,),
            generated_files={"mcp_json": mcp_json},
        )


class OpencodeDriver(_BaseHostDriver):
    """Headless L1 driver for OpenCode using DeepSeek V4.1 OpenAI-compat + XDG isolation."""

    host_id: HostId = "oc"
    adapter_family: AdapterFamily = "canonical"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 6_500

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del repo_root, run_tag, platform
        active_env = os.environ if env is None else env
        api_key = active_env.get("MINDIE_QA_LLM_API_KEY") or active_env.get("DEEPSEEK_API_KEY", "")
        base_url = _normalize_openai_v1_url(active_env.get("MINDIE_QA_LLM_BASE_URL"))
        model = (
            active_env.get("MINDIE_QA_LLM_MODEL") or DSH_LOCKED_MODEL
        ).strip() or DSH_LOCKED_MODEL

        oc_root = work_dir / "hosts" / "opencode"
        oc_config_dir = oc_root / "config"
        xdg_config_home = oc_root / "xdg-config"
        xdg_data_home = oc_root / "xdg-data"
        xdg_cache_home = oc_root / "xdg-cache"
        xdg_state_home = oc_root / "xdg-state"
        for directory in (
            oc_config_dir,
            xdg_config_home,
            xdg_data_home,
            xdg_cache_home,
            xdg_state_home,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        mcp_env = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        opencode_json = oc_config_dir / "opencode.json"
        opencode_cfg: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"deepseek/{model}",
            "provider": {
                "deepseek": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "DeepSeek",
                    "options": {
                        "baseURL": base_url,
                        "apiKey": "{env:DEEPSEEK_API_KEY}",
                    },
                    "models": {
                        model: {"name": model},
                    },
                }
            },
            "mcp": {
                "mindie-agent": {
                    "type": "local",
                    "command": [
                        str(venv_python),
                        "-B",
                        "-X",
                        "utf8",
                        "-m",
                        "mindie_agent.mcp",
                        "--host",
                        "oc",
                    ],
                    "enabled": True,
                    "timeout": OMP_TOOL_TIMEOUT_MS,
                    "environment": mcp_env,
                }
            },
        }
        opencode_json.write_text(json.dumps(opencode_cfg, indent=2) + "\n", encoding="utf-8")

        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides.update(
            {
                "OPENCODE_CONFIG_DIR": str(oc_config_dir),
                "XDG_CONFIG_HOME": str(xdg_config_home),
                "XDG_DATA_HOME": str(xdg_data_home),
                "XDG_CACHE_HOME": str(xdg_cache_home),
                "XDG_STATE_HOME": str(xdg_state_home),
                "DEEPSEEK_API_KEY": api_key,
            }
        )

        opencode_bin = host_bin or _resolve_host_binary("opencode")
        argv = (
            opencode_bin,
            "run",
            "--standalone",
            "--auto",
            "--archived",
            "--format",
            "json",
            "-m",
            f"deepseek/{model}",
            *extra_flags,
            prompt,
        )
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=("PYTHONPATH",),
            cwd=work_dir,
            cleanup_paths=(oc_root,),
            generated_files={"opencode_json": opencode_json},
        )


class KimiDriver(_BaseHostDriver):
    """Headless L1 driver for Kimi CLI locked strictly to the Kimi For Coding API."""

    host_id: HostId = "kimi"
    adapter_family: AdapterFamily = "kimi"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 6_500

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del run_tag, platform
        assert_model_hard_lock()
        active_env = os.environ if env is None else env
        kimi_api_key = active_env.get("MINDIE_QA_KIMI_API_KEY") or active_env.get(
            "KIMI_API_KEY", ""
        )
        kimi_base_url = (
            active_env.get("MINDIE_QA_KIMI_BASE_URL") or KIMI_DEFAULT_BASE_URL
        ).strip() or KIMI_DEFAULT_BASE_URL
        kimi_model = (
            active_env.get("MINDIE_QA_KIMI_MODEL") or KIMI_DEFAULT_MODEL
        ).strip() or KIMI_DEFAULT_MODEL

        lower_url = kimi_base_url.lower()
        if "api.deepseek." in lower_url or "api.moonshot." in lower_url:
            raise ValueError(
                f"KimiDriver forbids DeepSeek/Moonshot endpoints: {sanitize_text(kimi_base_url)}"
            )

        hosts_dir = work_dir / "hosts"
        kimi_code_home = hosts_dir / "kimi-code"
        kimi_home = hosts_dir / "kimi"
        kimi_share_dir = hosts_dir / "kimi-share"
        for directory in (kimi_code_home, kimi_home, kimi_share_dir):
            directory.mkdir(parents=True, exist_ok=True)

        config_toml = kimi_code_home / "config.toml"
        config_toml.write_text(
            f"default_model = {json.dumps(kimi_model)}\n"
            "\n"
            "[providers.kimi-for-coding]\n"
            'type = "kimi"\n'
            f"base_url = {json.dumps(kimi_base_url)}\n"
            'api_key_env = "KIMI_API_KEY"\n'
            "\n"
            f"[models.{json.dumps(kimi_model)}]\n"
            'provider = "kimi-for-coding"\n'
            f"model = {json.dumps(kimi_model)}\n"
            "max_context_size = 262144\n",
            encoding="utf-8",
        )

        mcp_env = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        mcp_json = kimi_code_home / "mcp.json"
        mcp_payload = {
            "mcpServers": {
                "mindie-agent": {
                    "command": str(venv_python),
                    "args": ["-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", "kimi"],
                    "toolTimeoutMs": OMP_TOOL_TIMEOUT_MS,
                    "env": mcp_env,
                }
            }
        }
        mcp_json.write_text(json.dumps(mcp_payload, indent=2) + "\n", encoding="utf-8")

        skills_dir = (Path(repo_root) / "plugins" / "generated" / "kimi" / "skills").resolve()
        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides.update(
            {
                "KIMI_CODE_HOME": str(kimi_code_home),
                "KIMI_HOME": str(kimi_home),
                "KIMI_SHARE_DIR": str(kimi_share_dir),
                "MINDIE_QA_KIMI_API_KEY": kimi_api_key,
                "KIMI_API_KEY": kimi_api_key,
                "MINDIE_QA_KIMI_BASE_URL": kimi_base_url,
                "MINDIE_QA_KIMI_MODEL": kimi_model,
            }
        )

        kimi_bin = host_bin or _resolve_host_binary("kimi")
        argv = (
            kimi_bin,
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "-m",
            kimi_model,
            "--skills-dir",
            str(skills_dir),
            *extra_flags,
        )
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=(
                "PYTHONPATH",
                "MINDIE_QA_LLM_BASE_URL",
                "MINDIE_QA_LLM_API_KEY",
                "MINDIE_QA_LLM_MODEL",
            ),
            cwd=work_dir,
            cleanup_paths=(kimi_code_home, kimi_home, kimi_share_dir),
            generated_files={"config_toml": config_toml, "mcp_json": mcp_json},
        )


class OmpDriver(_BaseHostDriver):
    """Headless L1 driver for `omp 19.3.0` with DeepSeek V4.1 compat, Win11 BUN_INSTALL & G1-G4."""

    host_id: HostId = "omp"
    adapter_family: AdapterFamily = "canonical"
    automation_layer: AutomationLayer = "L1"
    max_schema_bytes: int = 6_500

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
        max_time: int = 180,
    ) -> DriverLaunchSpec:
        del run_tag
        active_env = os.environ if env is None else env
        target_platform = sys.platform if platform is None else platform
        api_key = active_env.get("MINDIE_QA_LLM_API_KEY") or active_env.get("DEEPSEEK_API_KEY", "")
        base_url = _normalize_openai_v1_url(active_env.get("MINDIE_QA_LLM_BASE_URL"))
        model = (
            active_env.get("MINDIE_QA_LLM_MODEL") or DSH_LOCKED_MODEL
        ).strip() or DSH_LOCKED_MODEL

        omp_home = work_dir / "hosts" / "omp"
        pi_agent_dir = omp_home / "agent"
        session_dir = omp_home / "sessions"
        for directory in (omp_home, pi_agent_dir, session_dir):
            directory.mkdir(parents=True, exist_ok=True)

        mcp_env = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        mcp_json = omp_home / ".mcp.json"
        mcp_payload = {
            "mcpServers": {
                "mindie-agent": {
                    "command": str(venv_python),
                    "args": ["-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", "omp"],
                    "timeout": OMP_TOOL_TIMEOUT_MS,
                    "env": mcp_env,
                }
            }
        }
        mcp_json.write_text(json.dumps(mcp_payload, indent=2) + "\n", encoding="utf-8")

        overlay_text = (
            "provider:\n"
            "  deepseek:\n"
            "    api: openai-completions\n"
            f"    baseUrl: {json.dumps(base_url)}\n"
            "    apiKeyEnv: DEEPSEEK_API_KEY\n"
            "    models:\n"
            f"      - id: {json.dumps(model)}\n"
            f"defaultModel: {json.dumps(f'deepseek/{model}')}\n"
            f"mcpConfig: {json.dumps(str(mcp_json))}\n"
        )
        overlay_yml = omp_home / "overlay.yml"
        models_yml = pi_agent_dir / "models.yml"
        overlay_yml.write_text(overlay_text, encoding="utf-8")
        models_yml.write_text(overlay_text, encoding="utf-8")

        plugin_dir = (Path(repo_root) / "plugins" / "generated" / "omp").resolve()
        env_flags_raw = active_env.get("MINDIE_QA_OMP_FLAGS", "").strip()
        env_flags: tuple[str, ...] = tuple(shlex.split(env_flags_raw)) if env_flags_raw else ()
        combined_extra: tuple[str, ...] = (*env_flags, *extra_flags)

        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides.update(
            {
                "OMP_HOME": str(omp_home),
                "PI_CODING_AGENT_DIR": str(pi_agent_dir),
                "DEEPSEEK_API_KEY": api_key,
                "MINDIE_QA_LLM_BASE_URL": base_url,
                "MINDIE_QA_LLM_MODEL": model,
            }
        )
        if target_platform == "win32":
            existing_bun = active_env.get("BUN_INSTALL", "").strip()
            if existing_bun:
                env_overrides["BUN_INSTALL"] = existing_bun
            else:
                userprofile = active_env.get("USERPROFILE", "").strip()
                if userprofile:
                    env_overrides["BUN_INSTALL"] = userprofile.rstrip("\\/") + "\\.bun"

        omp_bin = host_bin or _resolve_host_binary("omp")
        argv = (
            omp_bin,
            "-p",
            "--mode=json",
            "--auto-approve",
            "--approval-mode=yolo",
            f"--model=deepseek/{model}",
            "--no-session",
            f"--session-dir={session_dir}",
            f"--config={overlay_yml}",
            "--plugin-dir",
            str(plugin_dir),
            "--no-lsp",
            "--no-pty",
            f"--max-time={int(max_time)}",
            *combined_extra,
            prompt,
        )
        return DriverLaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            env_removals=("PYTHONPATH",),
            cwd=work_dir,
            cleanup_paths=(omp_home,),
            generated_files={
                "mcp_json": mcp_json,
                "overlay_yml": overlay_yml,
                "models_yml": models_yml,
            },
        )

    @staticmethod
    def _find_workspace_deps(pkg_doc: Mapping[str, Any]) -> list[str]:
        hits: list[str] = []
        for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
            deps = pkg_doc.get(section)
            if not isinstance(deps, dict):
                continue
            for dep_name, version_spec in deps.items():
                if isinstance(version_spec, str) and version_spec.strip().startswith("workspace:"):
                    hits.append(f"{section}:{dep_name}")
        return sorted(hits)

    def verify_omp_gates(
        self,
        plugin_dir: Path,
        mcp_json_path: Path | None = None,
    ) -> OracleVerdict:
        """Enforce OMP G1-G4 gates on `package.json`, `.mcp.json`, and JS/TS plugin sources."""
        root = Path(plugin_dir)
        checks_passed: list[str] = []
        checks_failed: list[str] = []

        # Gate 1/4: package.json must exist and never contain `workspace:*` dependencies.
        pkg_path = root / "package.json"
        if not pkg_path.is_file():
            checks_failed.append("omp_package_json_missing")
        else:
            try:
                pkg_doc = json.loads(pkg_path.read_text(encoding="utf-8"))
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError):
                checks_failed.append("omp_package_json_unreadable")
            else:
                if not isinstance(pkg_doc, dict):
                    checks_failed.append("omp_package_json_not_object")
                else:
                    workspace_hits = self._find_workspace_deps(pkg_doc)
                    if workspace_hits:
                        checks_failed.append(
                            f"omp_package_json_workspace_protocol:{','.join(workspace_hits)}"
                        )
                    else:
                        checks_passed.append("omp_package_json_no_workspace_protocol")

        # Gate 2: .mcp.json must parse as JSON and lock mcpServers["mindie-agent"]["timeout"] == 660000.
        target_mcp = Path(mcp_json_path) if mcp_json_path is not None else (root / ".mcp.json")
        if not target_mcp.is_file():
            checks_failed.append("omp_mcp_json_missing")
        else:
            try:
                mcp_doc = json.loads(target_mcp.read_text(encoding="utf-8"))
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError):
                checks_failed.append("omp_mcp_json_unreadable")
            else:
                servers = mcp_doc.get("mcpServers") if isinstance(mcp_doc, dict) else None
                srv = servers.get("mindie-agent") if isinstance(servers, dict) else None
                timeout_val = srv.get("timeout") if isinstance(srv, dict) else None
                if (
                    isinstance(timeout_val, int)
                    and not isinstance(timeout_val, bool)
                    and timeout_val == OMP_TOOL_TIMEOUT_MS
                ):
                    checks_passed.append("omp_mcp_json_timeout_660000")
                else:
                    checks_failed.append("omp_mcp_json_timeout_invalid")

        # Gate 3: zero hooks.json in OMP plugin tree.
        if (root / "hooks.json").exists():
            checks_failed.append("omp_forbidden_hooks_json")
        else:
            checks_passed.append("omp_no_hooks_json")

        # Gate 1/3: JS/TS source scan rejects os.execve, bun:sqlite, unhidden bare python3 spawns.
        source_violations: list[str] = []
        if root.is_dir():
            for src_path in sorted(root.rglob("*")):
                rel_parts = src_path.relative_to(root).parts
                if any(part in _OMP_SKIP_DIRS for part in rel_parts):
                    continue
                if (
                    not src_path.is_file()
                    or src_path.is_symlink()
                    or src_path.suffix.lower() not in _OMP_SOURCE_SUFFIXES
                ):
                    continue
                rel = src_path.relative_to(root).as_posix()
                try:
                    text = src_path.read_text(encoding="utf-8", errors="replace")
                except TimeoutError:
                    raise
                except OSError:
                    source_violations.append(f"unreadable:{rel}")
                    continue
                if "os.execve" in text:
                    source_violations.append(f"os_execve:{rel}")
                if "bun:sqlite" in text:
                    source_violations.append(f"bun_sqlite:{rel}")
                if _OMP_SHELL_PY_RE.search(text) or (
                    _OMP_BARE_PY_SPAWN_RE.search(text) and "windowsHide" not in text
                ):
                    source_violations.append(f"unhidden_bare_python3_spawn:{rel}")

        if source_violations:
            checks_failed.extend(f"omp_source_violation:{item}" for item in source_violations)
        else:
            checks_passed.append("omp_source_scan_clean")

        return OracleVerdict(
            passed=(not checks_failed and bool(checks_passed)),
            checks_passed=tuple(checks_passed),
            checks_failed=tuple(checks_failed),
        )


class GuiManualCheckAdapter(_BaseHostDriver):
    """L3 manual GUI verification adapter for `agy` and `wb` with strict nonce + SHA-256 ack."""

    automation_layer: AutomationLayer = "L3"
    max_schema_bytes: int = 6_500

    def __init__(self, host_id: Literal["agy", "wb"]) -> None:
        if host_id not in ("agy", "wb"):
            raise ValueError(
                f"GuiManualCheckAdapter supports only 'agy' or 'wb', got {host_id!r}"
            )
        self.host_id: HostId = host_id
        self.adapter_family: AdapterFamily = "agy" if host_id == "agy" else "claude_wb"
        self._config_env_key: str = "AGY_CONFIG_DIR" if host_id == "agy" else "WORKBUDDY_HOME"

    def generate_challenge(
        self,
        *,
        remote_sandbox: str = "/tmp/mindie-qa-gui",
    ) -> GuiChallenge:
        """Create a fresh 16-byte hex nonce + SHA-256 physical challenge for GUI verification."""
        nonce = secrets.token_hex(16)
        expected_sha256 = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
        sandbox = remote_sandbox.rstrip("/") or "/tmp/mindie-qa-gui"
        remote_nonce_path = f"{sandbox}/{self.host_id}_nonce_{nonce[:8]}.txt"
        remote_ack_path = f"{sandbox}/{self.host_id}_ack_{nonce[:8]}.txt"
        profile = GROUP_PROFILES[self.host_id]
        read_tool = str(profile["read_tool"])
        write_tool = str(profile["write_tool"])
        gui_prompt = (
            f"MindIE-Agent L3 GUI check ({self.host_id}): "
            f"1) Call `{read_tool}` to read `{remote_nonce_path}`. "
            f"2) Call `{write_tool}` to write that exact 32-char hex nonce to `{remote_ack_path}`. "
            "Do not fabricate or verbally confirm without completing the remote file write."
        )
        gui_host: Literal["agy", "wb"] = "agy" if self.host_id == "agy" else "wb"
        return GuiChallenge(
            host_id=gui_host,
            nonce=nonce,
            expected_sha256=expected_sha256,
            remote_nonce_path=remote_nonce_path,
            remote_ack_path=remote_ack_path,
            gui_prompt=gui_prompt,
        )

    def verify_nonce_ack(
        self,
        nonce: str,
        ack_content: bytes | str | None,
        *,
        surface_precheck_ok: bool,
    ) -> OracleVerdict:
        """Strictly verify L3 surface precheck + physical nonce equality + SHA-256 parity."""
        checks_passed: list[str] = []
        checks_failed: list[str] = []

        if surface_precheck_ok is True:
            checks_passed.append("gui_surface_precheck_ok")
        else:
            checks_failed.append("gui_surface_precheck_failed")

        nonce_valid = isinstance(nonce, str) and _HEX_NONCE_RE.fullmatch(nonce) is not None
        if nonce_valid:
            checks_passed.append("gui_nonce_format_valid")
        else:
            checks_failed.append("gui_nonce_format_invalid")

        if ack_content is None:
            checks_failed.append("gui_ack_missing")
        else:
            decoded: str | None
            if isinstance(ack_content, bytes):
                try:
                    decoded = ack_content.decode("utf-8")
                except UnicodeDecodeError:
                    decoded = None
            elif isinstance(ack_content, str):
                decoded = ack_content
            else:
                decoded = None

            if decoded is None:
                checks_failed.append("gui_ack_invalid_utf8")
            else:
                ack_text = decoded.strip()
                if nonce_valid and ack_text == nonce:
                    checks_passed.append("gui_ack_nonce_exact_match")
                else:
                    checks_failed.append("gui_ack_nonce_mismatch")

                if nonce_valid:
                    expected_sha = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
                    actual_sha = hashlib.sha256(ack_text.encode("utf-8")).hexdigest()
                    if actual_sha == expected_sha:
                        checks_passed.append("gui_ack_sha256_verified")
                    else:
                        checks_failed.append("gui_ack_sha256_mismatch")

        return OracleVerdict(
            passed=(not checks_failed and bool(checks_passed)),
            checks_passed=tuple(checks_passed),
            checks_failed=tuple(checks_failed),
        )

    def prepare_launch(
        self,
        *,
        work_dir: Path,
        venv_python: Path,
        config_home: Path,
        data_home: Path,
        repo_root: Path,
        prompt: str,
        corpora_root: Path | None = None,
        run_tag: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_flags: Sequence[str] = (),
        platform: str | None = None,
        host_bin: str | None = None,
    ) -> DriverLaunchSpec:
        del venv_python, repo_root, run_tag, env, extra_flags, platform, host_bin
        gui_dir = work_dir / "hosts" / self.host_id
        gui_dir.mkdir(parents=True, exist_ok=True)
        challenge = self.generate_challenge()
        challenge_json = gui_dir / "gui_challenge.json"
        challenge_json.write_text(
            json.dumps(
                {
                    "host_id": challenge.host_id,
                    "automation_layer": self.automation_layer,
                    "nonce": challenge.nonce,
                    "expected_sha256": challenge.expected_sha256,
                    "remote_nonce_path": challenge.remote_nonce_path,
                    "remote_ack_path": challenge.remote_ack_path,
                    "gui_prompt": prompt or challenge.gui_prompt,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        env_overrides = _base_mindie_env(
            config_home=config_home,
            data_home=data_home,
            corpora_root=corpora_root,
        )
        env_overrides[self._config_env_key] = str(gui_dir)
        return DriverLaunchSpec(
            argv=(),
            env_overrides=env_overrides,
            env_removals=("PYTHONPATH",),
            cwd=work_dir,
            cleanup_paths=(gui_dir,),
            generated_files={"gui_challenge": challenge_json},
        )


# ---------------------------------------------------------------------------
# DriverRegistry & Default 8-Host Registry
# ---------------------------------------------------------------------------


class DriverRegistry:
    """Registry holding all configured host patrol drivers keyed by canonical `HostId`."""

    def __init__(self, drivers: Sequence[HarnessDriver] | Mapping[HostId, HarnessDriver]) -> None:
        ordered: dict[HostId, HarnessDriver] = {}
        if isinstance(drivers, Mapping):
            for host_id, driver in drivers.items():
                ordered[host_id] = driver
        else:
            for driver in drivers:
                ordered[driver.host_id] = driver
        self._drivers: dict[HostId, HarnessDriver] = ordered

    @property
    def host_ids(self) -> tuple[HostId, ...]:
        return tuple(self._drivers.keys())

    def get(self, host_id: str) -> HarnessDriver:
        key = host_id.strip().lower()
        if key not in self._drivers:
            raise KeyError(f"Unknown host driver: {host_id!r}")
        return self._drivers[key]  # type: ignore[index]

    def keys(self) -> tuple[HostId, ...]:
        return self.host_ids

    def __getitem__(self, host_id: str) -> HarnessDriver:
        return self.get(host_id)

    def __contains__(self, host_id: object) -> bool:
        return isinstance(host_id, str) and host_id.strip().lower() in self._drivers

    def __iter__(self) -> Iterator[HostId]:
        return iter(self._drivers)

    def __len__(self) -> int:
        return len(self._drivers)

    def list_drivers(self) -> tuple[HarnessDriver, ...]:
        return tuple(self._drivers.values())

    def headless_drivers(self) -> tuple[HarnessDriver, ...]:
        return tuple(self._drivers[h] for h in HEADLESS_HOST_IDS if h in self._drivers)

    def gui_drivers(self) -> tuple[HarnessDriver, ...]:
        return tuple(self._drivers[h] for h in GUI_HOST_IDS if h in self._drivers)


DEFAULT_DRIVER_REGISTRY: DriverRegistry = DriverRegistry(
    (
        CodexDriver(),
        DshDriver(),
        ClaudeCodeDriver(),
        OpencodeDriver(),
        KimiDriver(),
        OmpDriver(),
        GuiManualCheckAdapter("agy"),
        GuiManualCheckAdapter("wb"),
    )
)

if set(DEFAULT_DRIVER_REGISTRY.host_ids) != set(ALL_HOST_IDS):
    raise RuntimeError(
        "DEFAULT_DRIVER_REGISTRY host mismatch: "
        f"{DEFAULT_DRIVER_REGISTRY.host_ids!r} != {ALL_HOST_IDS!r}"
    )


def get_driver(host_id: str) -> HarnessDriver:
    """Lookup a registered host driver by canonical host ID (`codex`..`wb`)."""
    return DEFAULT_DRIVER_REGISTRY.get(host_id)
