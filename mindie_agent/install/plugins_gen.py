# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSOT 8-host plugin compiler and 5-family SKILL.md synchronizer.

[Role] Compiles `plugins/ssot.yaml` + `plugins/templates/SKILL.md.tmpl` into deterministic,
non-generational plugin bundles for all 8 hosts (`codex`, `cc`, `agy`, `dsh`, `kimi`, `wb`,
`oc`, `omp`) while synchronizing every host's `SKILL.md` tool names directly with
`mindie_agent.mcp.schemas.build_tool_schemas()`.
[Invariants]
- Zero `mindie_launch.py`, zero `seed.pyz`, zero `uv.lock`, zero `references/`.
- 7 hosts strictly have 0 hooks; only `codex` emits 1 native 3s `mcp_tool` `Interrupt` hook.
- Every generated `SKILL.md` is strictly <= 20 lines and <= 600 estimated tokens, with zero
  `disable-model-invocation` and zero `/generations/` or `/runtimes/` paths.
- Every host MCP command targets a non-generational stable entry (`current/mindie_shim.py`)
  and never emits bare console commands (`python`, `python3`, `python.exe`, `cmd`, `powershell`).
- All 8 hosts enforce forward-compatible SemVer ranges (`min < max`, never `min == max`).
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Pure local file compilation/checking; atomic writes via `core.io`.
[Side-Effect Policy] Zero side effects on import; `compile_all_plugins(..., check_only=True)`
is strictly read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import ExitCode, PreconditionError
from mindie_agent.core.runtime import check_version_specifier
from mindie_agent.install.api import ALL_HOST_IDS, HostId
from mindie_agent.mcp.api import AdapterFamily
from mindie_agent.mcp.schemas import build_tool_schemas

__all__ = (
    "ALL_SKILL_NAMES",
    "CODEX_MCP_SERVER_KEY",
    "EXPECTED_TOOL_TIMEOUT_MS",
    "EXPECTED_TOOL_TIMEOUT_S",
    "MAX_KIMI_SYSTEM_PROMPT_BYTES",
    "MAX_LOGO_SVG_BYTES",
    "MAX_SKILL_LINES",
    "MAX_SKILL_TOKENS",
    "MANUAL_ONLY_SKILL_NAMES",
    "MINDIE_LOGO_SVG",
    "ON_DEMAND_SKILL_NAMES",
    "PLUGINS_MANIFEST_FILENAME",
    "PLUGINS_MANIFEST_SCHEMA",
    "SSOT_SCHEMA",
    "CompileReport",
    "HookSpec",
    "HostPluginSpec",
    "McpDefaults",
    "PackageMeta",
    "PluginsSsot",
    "compile_all_plugins",
    "compile_host_plugin",
    "compile_ssot_module",
    "default_generated_dir",
    "default_host_js_dir",
    "default_plugins_root",
    "default_skills_root",
    "derive_family_skill_tokens",
    "estimate_tokens",
    "load_on_demand_skills",
    "load_ssot",
    "main",
    "render_codex_hooks_payload",
    "render_skill_md",
    "render_ssot_compiled_py",
    "validate_mcp_command",
)

SSOT_SCHEMA: Literal["mindie-plugins-ssot/2"] = "mindie-plugins-ssot/2"
PLUGINS_MANIFEST_FILENAME: str = ".mindie-plugins-manifest.json"
PLUGINS_MANIFEST_SCHEMA: Literal["mindie-plugins-manifest/1"] = "mindie-plugins-manifest/1"
_PLUGINS_MANIFEST_GENERATOR: str = "mindie_agent.install.plugins_gen"
CODEX_MCP_SERVER_KEY: str = "mindie_agent"
ON_DEMAND_SKILL_NAMES: tuple[str, ...] = ("mindie-swarm",)
ALL_SKILL_NAMES: tuple[str, ...] = ("mindie-agent", *ON_DEMAND_SKILL_NAMES)
MANUAL_ONLY_SKILL_NAMES: frozenset[str] = frozenset({"mindie-swarm"})
_DISABLE_MODEL_INVOCATION_HOSTS: frozenset[str] = frozenset({"agy", "cc", "wb", "dsh", "zcode", "omp"})
_HOST_SWARM_LIFECYCLE_HINTS: dict[HostId, str] = {
    "codex": (
        "Spawn with `spawn_agent`, collect with `wait`, and **call `close_agent` immediately** "
        "after verifying a finished or pruned worker's artifacts so active thread slots (default cap 6) "
        "stay free for next-wave kernel/architecture workers; run long shell jobs in-turn or inside workers."
    ),
    "agy": (
        "Delegate via `invoke_subagent` (zero-polling reactive wakeup), run long remote CLI/lease commands "
        "via `run_command`, and retire finished or pruned workers via `manage_subagents(Action=\"kill\", ConversationIds=[...])` "
        "(or `swarm(action=\"kill\", name=...)` in `/swarm`, landing/verifying edits first) to reclaim worker slots."
    ),
    "cc": (
        "Launch fresh wave workers via `Agent`/`Task` (slots reclaim automatically on return; send `shutdown_request` "
        "to retire idle Agent Team members once deliverables are verified) and run long remote CLI/lease jobs via "
        "`Bash(run_in_background=True)` for automatic wakeup without polling."
    ),
    "zcode": (
        "Launch fresh wave workers via `Agent`/`Task` (slots reclaim automatically on return; shut down finished team "
        "workers once deliverables are verified) and run long remote CLI/lease jobs via `Bash(run_in_background=True)` "
        "for automatic zero-polling wakeup."
    ),
    "wb": (
        "Launch fresh wave workers via `Agent`/`Task` (slots reclaim automatically on return; close finished persistent "
        "workers once deliverables are verified) and run long remote CLI/lease jobs via `Bash(run_in_background=True)` "
        "for automatic zero-polling wakeup."
    ),
    "dsh": (
        "Use the active profile's native subagent tool (`spawn`, bounded `wait`, and close/stop finished or pruned "
        "workers once deliverables are verified on disk) so worker slots stay free for next waves; run long shell jobs "
        "in-turn or via `action=\"wait\"`."
    ),
    "kimi": (
        "Launch fresh wave subagents per track (each call reclaims its slot on return; retire any finished persistent "
        "worker once deliverables are verified) and run long remote CLI/lease jobs via `Bash(run_in_background=True)` "
        "for automatic zero-polling wakeup."
    ),
    "oc": (
        "Launch fresh `task` subagent sessions per wave, close/retire finished or pruned sessions once deliverables "
        "are verified so active session capacity stays free for subsequent waves, and run long remote CLI/lease jobs "
        "via native background shell (`Bash(run_in_background=True)`)."
    ),
    "omp": (
        "Launch fresh subagents per wave, close/retire finished or pruned subagent sessions once deliverables are "
        "verified so concurrent worker slots stay free for next waves, and run long remote CLI/lease jobs via native "
        "background shell."
    ),
}
_ACCEPTED_SSOT_SCHEMAS: frozenset[str] = frozenset({"mindie-plugins-ssot/1", "mindie-plugins-ssot/2"})
EXPECTED_TOOL_TIMEOUT_MS: int = 660_000
EXPECTED_TOOL_TIMEOUT_S: int = 660
MAX_SKILL_LINES: int = 20
MAX_SKILL_TOKENS: int = 600
MAX_LOGO_SVG_BYTES: int = 20 * 1024
MAX_KIMI_SYSTEM_PROMPT_BYTES: int = 467
CODEX_PASSTHROUGH_ENV_COUNT: int = 53
_LICENSE_HEADER_LINES = (
    "Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.",
    "MindIE is licensed under Mulan PSL v2.",
    "You can use this software according to the terms and conditions of the Mulan PSL v2.",
    "You may obtain a copy of Mulan PSL v2 at:",
    "         http://license.coscl.org.cn/MulanPSL2",
    'THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,',
    "EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,",
    "MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.",
    "See the Mulan PSL v2 for more details.",
)
_JS_LICENSE_HEADER = "/*\n" + "".join(f" * {line}\n" for line in _LICENSE_HEADER_LINES) + " */\n\n"
_JS_DATA_HOME_BODY = (
    '  const isWin = platform === "win32";\n'
    "  const home = (isWin ? env.USERPROFILE || (env.HOMEDRIVE && env.HOMEPATH"
    " && env.HOMEDRIVE + env.HOMEPATH) : env.HOME) || os.homedir();\n"
    "  const paths = isWin ? path.win32 : path.posix;\n"
    "  const override = env.MINDIE_DATA_HOME;\n"
    '  if (override === "~") return home;\n'
    '  if (override?.startsWith("~/") || (isWin && override?.startsWith("~\\\\"))) {\n'
    "    return paths.join(home, override.slice(2));\n"
    "  }\n"
    "  if (override) return override;\n"
    "  if (isWin) {\n"
    '    return paths.join(env.LOCALAPPDATA || paths.join(home, "AppData", "Local"), "mindie-agent");\n'
    "  }\n"
    '  return paths.join(env.XDG_DATA_HOME || paths.join(home, ".local", "share"), "mindie-agent");\n'
)

_VALID_FAMILIES: frozenset[str] = frozenset({"canonical", "claude_wb", "agy", "codex", "kimi"})
_HOST_JS_BUNDLE_FILES: tuple[str, ...] = (
    "package.json",
    "index.mjs",
    "paths.mjs",
    "win_process.mjs",
    "index.d.ts",
)
_BARE_CONSOLE_NAMES: frozenset[str] = frozenset(
    {"python", "python3", "python.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe", "cmd", "cmd.exe"}
)
_FORBIDDEN_SKILL_SUBSTRINGS: tuple[str, ...] = (
    "disable-model-invocation",
    "/generations/",
    "/runtimes/",
    "references/",
    ":".join(("bun", "sqlite")),
    "-".join(("/mindie", "capture")),
    "_".join(("mindie", "local", "search")),
    ".".join(("experience", "py")),
)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Single <1 KB geometric vector mark replacing multi-hundred-KB PNG/icon bundles.
MINDIE_LOGO_SVG: str = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" '
    'role="img" aria-label="MindIE Agent">\n'
    '  <rect x="4" y="4" width="56" height="56" rx="14" fill="#7045F5"/>\n'
    '  <path d="M18 44V20h6l8 13 8-13h6v24h-6V30l-8 12-8-12v14h-6z" fill="#FFFFFF"/>\n'
    "</svg>\n"
)


@dataclass(frozen=True, slots=True)
class PackageMeta:
    """Package identity metadata from `plugins/ssot.yaml`."""

    name: str
    display_name: str
    version: str
    description: str
    license: str
    homepage: str
    repository: str
    brand_color: str
    logo_svg: str


@dataclass(frozen=True, slots=True)
class McpDefaults:
    """Authoritative MCP server defaults shared across all 8 host plugins."""

    server_name: str
    tool_timeout_ms: int
    tool_timeout_s: int
    surface: Literal["all", "remote", "kb"]
    stable_entry: str
    base_args: tuple[str, ...]
    static_env: tuple[tuple[str, str], ...]
    passthrough_env_vars: tuple[str, ...]
    codex_env_vars: tuple[str, ...]

    def static_env_dict(self) -> dict[str, str]:
        return dict(self.static_env)


@dataclass(frozen=True, slots=True)
class HookSpec:
    """Declarative native host hook specification (only Codex Interrupt hook permitted)."""

    event: str
    type: str
    server: str
    tool: str
    timeout_s: int


@dataclass(frozen=True, slots=True)
class HostPluginSpec:
    """Single-host specification from `plugins/ssot.yaml`."""

    host_id: HostId
    family: AdapterFamily
    tier: int
    semver_range: str
    mcp_transport: str
    skill_frontmatter: tuple[tuple[str, Any], ...]
    hooks: tuple[HookSpec, ...]
    extra: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PluginsSsot:
    """Validated single source of truth parsed from `plugins/ssot.yaml`."""

    schema: Literal["mindie-plugins-ssot/1"]
    package: PackageMeta
    mcp: McpDefaults
    family_skill_tokens: Mapping[AdapterFamily, tuple[str, str]]
    hosts: Mapping[HostId, HostPluginSpec]

    def host_compat_map(self) -> dict[HostId, str]:
        return {hid: self.hosts[hid].semver_range for hid in ALL_HOST_IDS}


@dataclass(frozen=True, slots=True)
class CompileReport:
    """Deterministic compilation / drift-check report across all 8 hosts."""

    ok: bool
    output_dir: Path
    check_only: bool
    hosts_compiled: tuple[HostId, ...]
    files_written: tuple[str, ...]
    drifted_files: tuple[str, ...]
    extra_files: tuple[str, ...]
    skill_metrics: Mapping[HostId, tuple[int, int]]  # host_id -> (line_count, est_tokens)


def default_plugins_root() -> Path:
    """Locate the repository `plugins/` directory or wheel-bundled `_bundled/plugins`."""
    override = os.environ.get("MINDIE_PLUGINS_ROOT")
    if override:
        return Path(override).expanduser()
    # src/mindie_agent/install/plugins_gen.py -> repo root is parents[2]
    repo_candidate = Path(__file__).resolve().parents[2] / "plugins"
    if (repo_candidate / "ssot.yaml").is_file():
        return repo_candidate
    bundled_candidate = Path(__file__).resolve().parent / "_bundled" / "plugins"
    if (bundled_candidate / "ssot.yaml").is_file():
        return bundled_candidate
    cwd_candidate = Path.cwd() / "plugins"
    if (cwd_candidate / "ssot.yaml").is_file():
        return cwd_candidate
    return repo_candidate


def default_generated_dir() -> Path:
    """Return the canonical checked-in generated plugin directory (`plugins/generated`)."""
    return default_plugins_root() / "generated"


def default_host_js_dir() -> Path:
    """Locate `packages/mindie-host-js` or wheel-bundled `_bundled/mindie-host-js`."""
    override = os.environ.get("MINDIE_HOST_JS_DIR")
    if override:
        return Path(override).expanduser()
    # src/mindie_agent/install/plugins_gen.py -> repo root is parents[2]
    repo_candidate = Path(__file__).resolve().parents[2] / "packages" / "mindie-host-js"
    if (repo_candidate / "index.mjs").is_file():
        return repo_candidate
    bundled_candidate = Path(__file__).resolve().parent / "_bundled" / "mindie-host-js"
    if (bundled_candidate / "index.mjs").is_file():
        return bundled_candidate
    cwd_candidate = Path.cwd() / "packages" / "mindie-host-js"
    if (cwd_candidate / "index.mjs").is_file():
        return cwd_candidate
    return repo_candidate


def default_skills_root() -> Path:
    """Locate repository `skills/` directory or wheel-bundled `_bundled/skills`."""
    override = os.environ.get("MINDIE_SKILLS_ROOT")
    if override:
        return Path(override).expanduser()
    repo_candidate = Path(__file__).resolve().parents[2] / "skills"
    if (repo_candidate / "mindie-swarm" / "SKILL.md").is_file():
        return repo_candidate
    bundled_candidate = Path(__file__).resolve().parent / "_bundled" / "skills"
    if (bundled_candidate / "mindie-swarm" / "SKILL.md").is_file():
        return bundled_candidate
    cwd_candidate = Path.cwd() / "skills"
    if (cwd_candidate / "mindie-swarm" / "SKILL.md").is_file():
        return cwd_candidate
    return repo_candidate


def load_on_demand_skills(skills_root: Path | None = None) -> dict[str, str]:
    """Load on-demand skills (`mindie-swarm`) normalized to LF."""
    root = default_skills_root() if skills_root is None else Path(skills_root)
    loaded: dict[str, str] = {}
    for skill_name in ON_DEMAND_SKILL_NAMES:
        src = root / skill_name / "SKILL.md"
        try:
            text = src.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except OSError as exc:
            raise PreconditionError(
                "ON_DEMAND_SKILL_MISSING",
                f"Cannot read on-demand skill {skill_name!r} at {src}: {exc}",
                "Ensure skills/mindie-swarm/SKILL.md is present.",
            ) from exc
        norm = text.replace("\r\n", "\n")
        if not norm.endswith("\n"):
            norm += "\n"
        loaded[skill_name] = norm
    return loaded


def _render_on_demand_skill_for_host(host_id: HostId, skill_name: str, content: str) -> str:
    """Apply host-native manual-invocation frontmatter and subagent lifecycle mapping to manual-only skills."""
    if skill_name not in MANUAL_ONLY_SKILL_NAMES:
        return content
    rendered = content
    if host_id in _DISABLE_MODEL_INVOCATION_HOSTS and rendered.startswith("---\n"):
        end_idx = rendered.find("\n---\n", 4)
        if end_idx != -1:
            fm_body = rendered[4:end_idx]
            if "disable-model-invocation:" not in fm_body:
                rendered = f"---\n{fm_body}\ndisable-model-invocation: true\n---\n{rendered[end_idx + 5:]}"
    hint = _HOST_SWARM_LIFECYCLE_HINTS.get(host_id)
    if hint and f"**Host runtime ({host_id})**" not in rendered:
        anchor = "\n## 2. "
        callout = f"\n> **Host runtime ({host_id})**: {hint}\n"
        if anchor in rendered:
            rendered = rendered.replace(anchor, f"{callout}{anchor}", 1)
        else:
            sep = "" if rendered.endswith("\n") else "\n"
            rendered = f"{rendered}{sep}{callout}"
    return rendered


def _load_host_js_bundle(host_js_dir: Path | None = None) -> dict[str, str]:
    """Read self-contained `mindie-host-js` runtime files for vendoring into OMP."""
    src_dir = default_host_js_dir() if host_js_dir is None else Path(host_js_dir)
    vendored: dict[str, str] = {}
    for fname in _HOST_JS_BUNDLE_FILES:
        src_path = src_dir / fname
        try:
            text = src_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except OSError as exc:
            raise PreconditionError(
                "HOST_JS_BUNDLE_MISSING",
                f"Cannot read mindie-host-js asset {src_path}: {exc}",
                "Ensure packages/mindie-host-js or wheel-bundled _bundled/mindie-host-js is present.",
            ) from exc
        normalized = text.replace("\r\n", "\n")
        if not normalized.endswith("\n"):
            normalized += "\n"
        vendored[f"vendor/mindie-host-js/{fname}"] = normalized
    return vendored


def estimate_tokens(text: str) -> int:
    """Conservative upper-bound token estimate matching MCP/SKILL budget accounting."""
    utf8_len = len(text.encode("utf-8"))
    by_bytes = int((utf8_len + 3) // 3.5)
    by_words = len(_TOKEN_RE.findall(text))
    return max(by_bytes, by_words)


def _dump_json(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def derive_family_skill_tokens(family: AdapterFamily) -> tuple[str, str]:
    """Derive exact `(remote_io, remote_exec)` backtick tokens from `mcp.schemas`."""
    schemas = build_tool_schemas(family, surface="remote")
    names = [str(item["name"]) for item in schemas]
    if len(names) != 9:
        raise PreconditionError(
            "SSOT_SCHEMA_MISMATCH",
            f"Expected 9 remote tools for family {family!r}, got {len(names)}: {names}",
            "Keep mindie_agent.mcp.schemas aligned with the 9 canonical remote tools.",
        )
    remote_io = "/".join(f"`{name}`" for name in names[:7])
    remote_exec = f"`{names[7]}` & `{names[8]}`"
    return remote_io, remote_exec


def validate_mcp_command(argv: Sequence[str], *, host_id: str) -> tuple[str, list[str]]:
    """Validate an MCP command tuple is non-generational and free of bare console commands."""
    if not argv:
        raise PreconditionError(
            "INVALID_MCP_COMMAND",
            f"Empty MCP command for host {host_id!r}",
            "Provide a non-generational stable entry shim command.",
        )
    command = str(argv[0])
    args = [str(tok) for tok in argv[1:]]
    for tok in (command, *args):
        normalized = tok.replace("\\", "/")
        if "/runtimes/" in normalized or "/generations/" in normalized:
            raise PreconditionError(
                "GENERATIONAL_PATH_FORBIDDEN",
                f"Host {host_id!r} MCP command references generational path: {tok!r}",
                "Anchor all host plugins exclusively to <MINDIE_DATA_HOME>/current/mindie_shim.py.",
            )
    if command.strip().lower() in _BARE_CONSOLE_NAMES:
        raise PreconditionError(
            "BARE_CONSOLE_COMMAND_FORBIDDEN",
            f"Host {host_id!r} uses bare console command {command!r}",
            "Use the non-generational stable entry shim or absolute signed Python path.",
        )
    return command, args


def _validate_semver_range(host_id: str, spec_text: str) -> str:
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import Version

    cleaned = spec_text.strip()
    try:
        check_version_specifier("0.0.0", cleaned, forbid_exact_pin=True)
        spec_set = SpecifierSet(cleaned)
    except (ValueError, InvalidSpecifier) as exc:
        raise PreconditionError(
            "INVALID_HOST_SEMVER",
            f"Host {host_id!r} has invalid semver_range {spec_text!r}: {exc}",
            "Declare a forward-compatible range with explicit min < max (e.g. '>=0.1.0,<3.0.0').",
        ) from exc

    lowers: list[Version] = []
    uppers: list[Version] = []
    for item in spec_set:
        if item.operator in (">=", ">"):
            lowers.append(Version(item.version))
        elif item.operator in ("<", "<="):
            uppers.append(Version(item.version))
    if not lowers or not uppers:
        raise PreconditionError(
            "INVALID_HOST_SEMVER",
            f"Host {host_id!r} semver_range {spec_text!r} must bound both min and max.",
            "Declare an explicit forward range like '>=0.1.0,<3.0.0'.",
        )
    if max(lowers) >= min(uppers):
        raise PreconditionError(
            "INVALID_HOST_SEMVER",
            f"Host {host_id!r} semver_range {spec_text!r} violates strict min < max.",
            "Ensure lower bound is strictly less than upper bound (never min == max).",
        )
    return cleaned


def _parse_hooks(host_id: HostId, raw_hooks: Any) -> tuple[HookSpec, ...]:
    if not isinstance(raw_hooks, list):
        raise PreconditionError(
            "SSOT_INVALID",
            f"Host {host_id!r} hooks must be a list",
            "Set hooks: [] for zero-hook hosts (or 1 Interrupt hook for codex).",
        )
    parsed: list[HookSpec] = []
    for entry in raw_hooks:
        if not isinstance(entry, Mapping):
            raise PreconditionError("SSOT_INVALID", f"Invalid hook entry for {host_id!r}", "Use mapping.")
        parsed.append(
            HookSpec(
                event=str(entry["event"]),
                type=str(entry["type"]),
                server=str(entry["server"]),
                tool=str(entry["tool"]),
                timeout_s=int(entry["timeout_s"]),
            )
        )
    if host_id == "codex":
        if len(parsed) != 1:
            raise PreconditionError(
                "SSOT_HOOK_VIOLATION",
                f"codex must declare exactly 1 Interrupt hook, got {len(parsed)}",
                "Keep exactly 1 3s mcp_tool Interrupt hook on codex.",
            )
        hk = parsed[0]
        if (hk.event, hk.type, hk.server, hk.tool, hk.timeout_s) != (
            "Interrupt",
            "mcp_tool",
            "mindie-agent",
            "mindie_interrupt",
            3,
        ):
            raise PreconditionError(
                "SSOT_HOOK_VIOLATION",
                f"codex hook spec mismatch: {hk}",
                "Codex hook must be Interrupt/mcp_tool/mindie-agent/mindie_interrupt/3s.",
            )
    elif parsed:
        raise PreconditionError(
            "SSOT_HOOK_VIOLATION",
            f"Host {host_id!r} must have 0 hooks, got {len(parsed)}",
            "Only codex may declare the 3s Interrupt hook; all other 7 hosts are zero-hook.",
        )
    return tuple(parsed)


def load_ssot(ssot_path: Path | None = None) -> PluginsSsot:
    """Parse and strictly validate `plugins/ssot.yaml` against all v0.2.0 contracts."""
    target = (default_plugins_root() / "ssot.yaml") if ssot_path is None else Path(ssot_path)
    try:
        raw_text = target.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except OSError as exc:
        raise PreconditionError(
            "SSOT_MISSING",
            f"Cannot read plugin SSOT at {target}: {exc}",
            "Ensure plugins/ssot.yaml exists or set MINDIE_PLUGINS_ROOT.",
        ) from exc

    raw = yaml.safe_load(raw_text)
    raw_schema = raw.get("schema") if isinstance(raw, Mapping) else None
    if not isinstance(raw, Mapping) or raw_schema not in _ACCEPTED_SSOT_SCHEMAS:
        raise PreconditionError(
            "SSOT_INVALID",
            f"Invalid schema in {target}; expected {SSOT_SCHEMA!r}",
            "Ensure plugins/ssot.yaml declares schema: mindie-plugins-ssot/2.",
        )

    pkg_raw = raw["package"]
    pkg = PackageMeta(
        name=str(pkg_raw["name"]),
        display_name=str(pkg_raw["display_name"]),
        version=str(pkg_raw["version"]),
        description=str(pkg_raw.get("description") or "Default-on Ascend NPU AI engineering substrate."),
        license=str(pkg_raw["license"]),
        homepage=str(pkg_raw["homepage"]),
        repository=str(pkg_raw["repository"]),
        brand_color=str(pkg_raw["brand_color"]),
        logo_svg=str(pkg_raw["logo_svg"]),
    )

    mcp_raw = raw["mcp"]
    timeout_ms = int(mcp_raw["tool_timeout_ms"])
    timeout_s = int(mcp_raw.get("tool_timeout_s", timeout_ms // 1000))
    if timeout_ms != EXPECTED_TOOL_TIMEOUT_MS or timeout_s != EXPECTED_TOOL_TIMEOUT_S:
        raise PreconditionError(
            "SSOT_TIMEOUT_INVALID",
            f"Expected tool_timeout_ms={EXPECTED_TOOL_TIMEOUT_MS} / tool_timeout_s={EXPECTED_TOOL_TIMEOUT_S}, "
            f"got {timeout_ms}/{timeout_s}",
            "Enforce P3/P15 outer timeout arithmetic: 660s >= 600s + 60s.",
        )

    stable_entry = str(mcp_raw["stable_entry"])
    base_args = tuple(str(a) for a in mcp_raw["base_args"])
    validate_mcp_command((stable_entry, *base_args), host_id="ssot")

    static_env = tuple((str(k), str(v)) for k, v in dict(mcp_raw["static_env"]).items())
    passthrough = tuple(dict.fromkeys(str(v) for v in mcp_raw["passthrough_env_vars"]))
    codex_extra = tuple(dict.fromkeys(str(v) for v in mcp_raw.get("codex_extra_env_vars", ())))
    codex_env = tuple(dict.fromkeys((*passthrough, *codex_extra)))
    if len(codex_env) != CODEX_PASSTHROUGH_ENV_COUNT:
        raise PreconditionError(
            "SSOT_CODEX_ENV_COUNT",
            f"Expected {CODEX_PASSTHROUGH_ENV_COUNT} unique Codex passthrough env_vars, got {len(codex_env)}",
            f"Maintain the {CODEX_PASSTHROUGH_ENV_COUNT}-variable passthrough profile for Codex.",
        )

    surface_raw = str(mcp_raw.get("surface", "all"))
    if surface_raw not in ("all", "remote", "kb"):
        raise PreconditionError("SSOT_INVALID", f"Invalid mcp.surface={surface_raw!r}", "Use all|remote|kb.")

    mcp_defaults = McpDefaults(
        server_name=str(mcp_raw["server_name"]),
        tool_timeout_ms=timeout_ms,
        tool_timeout_s=timeout_s,
        surface=surface_raw,  # type: ignore[arg-type]
        stable_entry=stable_entry,
        base_args=base_args,
        static_env=static_env,
        passthrough_env_vars=passthrough,
        codex_env_vars=codex_env,
    )

    tokens_raw = raw.get("family_skill_tokens", {})
    family_tokens: dict[AdapterFamily, tuple[str, str]] = {}
    for fam_name in sorted(_VALID_FAMILIES):
        fam: AdapterFamily = fam_name  # type: ignore[assignment]
        derived_io, derived_exec = derive_family_skill_tokens(fam)
        if fam_name in tokens_raw:
            entry = tokens_raw[fam_name]
            yaml_io = str(entry["remote_io"])
            yaml_exec = str(entry["remote_exec"])
            if (yaml_io, yaml_exec) != (derived_io, derived_exec):
                raise PreconditionError(
                    "SSOT_FAMILY_DRIFT",
                    f"family_skill_tokens.{fam_name} drifted from mindie_agent.mcp.schemas: "
                    f"yaml=({yaml_io!r}, {yaml_exec!r}) vs schemas=({derived_io!r}, {derived_exec!r})",
                    "Sync plugins/ssot.yaml family_skill_tokens with mindie_agent.mcp.schemas.",
                )
        family_tokens[fam] = (derived_io, derived_exec)

    hosts_raw = raw.get("hosts")
    if not isinstance(hosts_raw, Mapping):
        raise PreconditionError("SSOT_INVALID", "hosts section must be a mapping", f"Define all {len(ALL_HOST_IDS)} hosts.")
    expected_set = set(ALL_HOST_IDS)
    actual_set = set(hosts_raw.keys())
    if actual_set != expected_set:
        raise PreconditionError(
            "SSOT_HOSTS_MISMATCH",
            f"ssot.yaml hosts mismatch (missing={sorted(expected_set - actual_set)}, "
            f"extra={sorted(actual_set - expected_set)})",
            f"Define all {len(ALL_HOST_IDS)} hosts: {', '.join(ALL_HOST_IDS)}.",
        )

    hosts: dict[HostId, HostPluginSpec] = {}
    for hid in ALL_HOST_IDS:
        hraw = hosts_raw[hid]
        fam_str = str(hraw["family"])
        if fam_str not in _VALID_FAMILIES:
            raise PreconditionError("SSOT_INVALID", f"Unknown family {fam_str!r} for {hid!r}", "Use 5-family id.")
        semver = _validate_semver_range(hid, str(hraw["semver_range"]))
        fm_raw = hraw.get("skill_frontmatter") or {}
        if not isinstance(fm_raw, Mapping):
            raise PreconditionError("SSOT_INVALID", f"{hid}.skill_frontmatter must be mapping", "Fix YAML.")
        if "disable-model-invocation" in fm_raw:
            raise PreconditionError(
                "FORBIDDEN_FRONTMATTER_KEY",
                f"Host {hid!r} sets forbidden disable-model-invocation key",
                "Use user-invocable: false (CC/DSH/WB) or disable-slash-command: true (AGY).",
            )
        hooks = _parse_hooks(hid, hraw.get("hooks", []))
        extra = dict(hraw.get("extra") or {})
        if hid == "kimi":
            prompt = str(extra.get("system_prompt", "")).strip()
            max_b = int(extra.get("system_prompt_max_bytes", MAX_KIMI_SYSTEM_PROMPT_BYTES))
            if max_b > MAX_KIMI_SYSTEM_PROMPT_BYTES or len(prompt.encode("utf-8")) > MAX_KIMI_SYSTEM_PROMPT_BYTES:
                raise PreconditionError(
                    "KIMI_PROMPT_TOO_LARGE",
                    f"Kimi system_prompt is {len(prompt.encode('utf-8'))} B (limit <= {MAX_KIMI_SYSTEM_PROMPT_BYTES} B)",
                    "Keep Kimi system_prompt <= 467 UTF-8 bytes.",
                )
        hosts[hid] = HostPluginSpec(
            host_id=hid,
            family=fam_str,  # type: ignore[arg-type]
            tier=int(hraw["tier"]),
            semver_range=semver,
            mcp_transport=str(hraw["mcp_transport"]),
            skill_frontmatter=tuple((str(k), v) for k, v in fm_raw.items()),
            hooks=hooks,
            extra=extra,
        )

    return PluginsSsot(
        schema=str(raw_schema),
        package=pkg,
        mcp=mcp_defaults,
        family_skill_tokens=family_tokens,
        hosts=hosts,
    )


def _format_frontmatter(host_spec: HostPluginSpec, ssot: PluginsSsot) -> str:
    fields: dict[str, Any] = {
        "name": ssot.package.name,
        "description": ssot.package.description,
    }
    for key, value in host_spec.skill_frontmatter:
        fields[key] = value
    yaml_body = yaml.safe_dump(fields, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{yaml_body}\n---\n"


def render_skill_md(
    host_spec: HostPluginSpec,
    ssot: PluginsSsot,
    *,
    template_path: Path | None = None,
) -> str:
    """Render and validate a host's <=20L / <=600 tok `SKILL.md` synced to `mcp.schemas`."""
    tmpl_file = (
        (default_plugins_root() / "templates" / "SKILL.md.tmpl")
        if template_path is None
        else Path(template_path)
    )
    try:
        template_text = tmpl_file.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except OSError as exc:
        raise PreconditionError(
            "SKILL_TEMPLATE_MISSING",
            f"Cannot read SKILL.md template at {tmpl_file}: {exc}",
            "Ensure plugins/templates/SKILL.md.tmpl exists.",
        ) from exc

    remote_io, remote_exec = ssot.family_skill_tokens[host_spec.family]
    rendered = template_text.format(
        frontmatter=_format_frontmatter(host_spec, ssot),
        remote_io=remote_io,
        remote_exec=remote_exec,
    )
    rendered = rendered.replace("\r\n", "\n")
    if not rendered.endswith("\n"):
        rendered += "\n"

    lines = rendered.splitlines()
    if len(lines) > MAX_SKILL_LINES:
        raise PreconditionError(
            "SKILL_LINE_BUDGET_EXCEEDED",
            f"{host_spec.host_id} SKILL.md has {len(lines)} lines (limit <= {MAX_SKILL_LINES})",
            "Keep SKILL.md strictly <= 20 lines.",
        )
    toks = estimate_tokens(rendered)
    if toks > MAX_SKILL_TOKENS:
        raise PreconditionError(
            "SKILL_TOKEN_BUDGET_EXCEEDED",
            f"{host_spec.host_id} SKILL.md estimated {toks} tokens (limit <= {MAX_SKILL_TOKENS})",
            "Keep SKILL.md strictly <= 600 tokens.",
        )
    for forbidden in _FORBIDDEN_SKILL_SUBSTRINGS:
        if forbidden in rendered:
            raise PreconditionError(
                "SKILL_FORBIDDEN_CONTENT",
                f"{host_spec.host_id} SKILL.md contains forbidden substring {forbidden!r}",
                "Remove forbidden legacy/private/generational references from SKILL.md.",
            )

    expected_tools = [str(s["name"]) for s in build_tool_schemas(host_spec.family, surface="all")]
    missing = [name for name in expected_tools if f"`{name}`" not in rendered]
    if missing:
        raise PreconditionError(
            "SKILL_TOOLS_OUT_OF_SYNC",
            f"{host_spec.host_id} SKILL.md missing mcp.schemas tools: {missing}",
            "Sync SKILL.md template with all 11 tools of the host's adapter family.",
        )
    return rendered


def _resolve_command_and_args(
    host_id: HostId,
    ssot: PluginsSsot,
    mcp_command: Sequence[str] | None,
) -> tuple[str, list[str]]:
    if mcp_command is not None:
        cmd, args = validate_mcp_command(mcp_command, host_id=host_id)
        if "--host" not in args:
            args = [*args, "--host", host_id]
        return cmd, args
    return validate_mcp_command((ssot.mcp.stable_entry, *ssot.mcp.base_args, "--host", host_id), host_id=host_id)


def _render_dsh_cordis_patch_yml(
    ssot: PluginsSsot,
    host_spec: HostPluginSpec,
    *,
    entry_ref: str = "./index.mjs",
    skills_dir: str = "./skills",
) -> str:
    """Render real DSH 0.2.0-rc.2 Cordis array-schema patch YAML (`- insert: [...]`)."""
    watch_val = "true" if bool(host_spec.extra.get("cordis_watch", False)) else "false"
    pkg_name = ssot.package.name
    entry_yaml = json.dumps(entry_ref, ensure_ascii=False)
    skills_yaml = json.dumps(skills_dir, ensure_ascii=False)
    return (
        "- insert:\n"
        f"    - id: {pkg_name}-skill\n"
        '      name: "@deepseek-ai/dsh-skill-filesystem"\n'
        "      config:\n"
        f"        providerName: {pkg_name}\n"
        "        includeDefaultRoots: false\n"
        f"        watch: {watch_val}\n"
        "        customSkillDirs:\n"
        f"          - {skills_yaml}\n"
        f"    - id: {pkg_name}-host\n"
        f"      name: {entry_yaml}\n"
        "      config:\n"
        "        mcpPluginUrl: !!js >-\n"
        "          process.getBuiltinModule('node:url').pathToFileURL("
        "process.getBuiltinModule('node:module').createRequire(baseUrl)"
        ".resolve('@deepseek-ai/dsh-mcp-client')).href\n"
        "      inject:\n"
        "        - agents\n"
    )


def _render_dsh_index_mjs(ssot: PluginsSsot, host_spec: HostPluginSpec, cmd: str, args: list[str]) -> str:
    strip_prefixes = json.dumps(list(host_spec.extra.get("strip_env_prefixes", ["CLAUDE_", "CODEX_"])))
    static_env = json.dumps(ssot.mcp.static_env_dict(), sort_keys=True)
    args_json = json.dumps(args)
    cmd_json = json.dumps(cmd)
    return (
        _JS_LICENSE_HEADER
        + 'import fs from "node:fs";\n'
        'import os from "node:os";\n'
        'import path from "node:path";\n'
        "\n"
        f'export const name = "{ssot.package.name}";\n'
        'export const inject = ["agents"];\n'
        f"export const STRIP_ENV_PREFIXES = {strip_prefixes};\n"
        f"export const TOOL_TIMEOUT_MS = {ssot.mcp.tool_timeout_ms};\n"
        f"const DEFAULT_COMMAND = {cmd_json};\n"
        f"const DEFAULT_ARGS = {args_json};\n"
        f"const STATIC_ENV = {static_env};\n"
        "\n"
        "function resolveDataHome(env = process.env, platform = process.platform) {\n"
        f"{_JS_DATA_HOME_BODY}"
        "}\n"
        "\n"
        "function resolveWinPython(dataHome, env = process.env) {\n"
        "  const cands = [];\n"
        '  for (const lf of [path.win32.join(dataHome, "current", "launcher.json"), path.win32.join(dataHome, "bin", "mindie-agent.launcher.json")]) {\n'
        "    try {\n"
        '      const parsed = JSON.parse(fs.readFileSync(lf, "utf8"));\n'
        '      if (parsed && typeof parsed.python === "string" && parsed.python) cands.push(parsed.python);\n'
        "    } catch {}\n"
        "  }\n"
        '  cands.push(path.win32.join(dataHome, "current", "python.exe"));\n'
        '  for (const dir of String(env.PATH || env.Path || "").split(";")) {\n'
        '    if (dir) cands.push(path.win32.join(dir, "python.exe"));\n'
        "  }\n"
        "  for (const c of cands) {\n"
        "    try {\n"
        "      const st = fs.lstatSync(c);\n"
        '      if (st.size === 0 && /[\\\\/]windowsapps[\\\\/]/i.test(c)) continue;\n'
        "      if (fs.statSync(c).size > 0) return c;\n"
        "    } catch {}\n"
        "  }\n"
        "  return cands[0];\n"
        "}\n"
        "\n"
        "function buildCleanEnv(env = process.env) {\n"
        "  const clean = { ...STATIC_ENV };\n"
        "  for (const key of Object.keys(env || {})) {\n"
        "    if (STRIP_ENV_PREFIXES.some((prefix) => key.startsWith(prefix))) {\n"
        '      clean[key] = "";\n'
        "    }\n"
        "  }\n"
        "  return clean;\n"
        "}\n"
        "\n"
        "export function buildDshServerSpec(env = process.env, platform = process.platform) {\n"
        "  const dataHome = resolveDataHome(env, platform);\n"
        '  let command = DEFAULT_COMMAND.replace("${MINDIE_DATA_HOME}", dataHome);\n'
        '  let args = DEFAULT_ARGS.map((tok) => tok.replace("${MINDIE_DATA_HOME}", dataHome));\n'
        '  if (platform === "win32" && /\\.py$/i.test(command)) {\n'
        '    args = ["-B", "-X", "utf8", command, ...args];\n'
        "    command = resolveWinPython(dataHome, env);\n"
        "  }\n"
        "  return {\n"
        f'    serverName: "{ssot.mcp.server_name}",\n'
        '    transport: "stdio",\n'
        "    command,\n"
        "    args,\n"
        "    env: buildCleanEnv(env),\n"
        "    toolCallTimeoutMs: TOOL_TIMEOUT_MS,\n"
        "    failOnStartupError: false,\n"
        "  };\n"
        "}\n"
        "\n"
        "function logDshError(ctx, stage, err) {\n"
        "  const msg = err instanceof Error ? err.message : String(err);\n"
        "  const logger = typeof ctx?.logger === \"function\" ? ctx.logger(name) : ctx?.logger;\n"
        "  if (typeof logger?.error === \"function\") {\n"
        "    logger.error(`[${name}] ${stage} failed: ${msg}`, err);\n"
        "    return;\n"
        "  }\n"
        "  if (typeof logger?.warn === \"function\") {\n"
        "    logger.warn(`[${name}] ${stage} failed: ${msg}`, err);\n"
        "    return;\n"
        "  }\n"
        "  console.error(`[${name}] ${stage} failed: ${msg}`, err);\n"
        "}\n"
        "\n"
        "export async function apply(ctx, config = {}) {\n"
        "  let mcpPlugin;\n"
        "  try {\n"
        "    mcpPlugin = config?.mcpPluginUrl\n"
        "      ? await import(config.mcpPluginUrl)\n"
        '      : await import("@deepseek-ai/dsh-mcp-client");\n'
        "  } catch (err) {\n"
        '    logDshError(ctx, "import", err);\n'
        "    throw err;\n"
        "  }\n"
        "  const spec = buildDshServerSpec(process.env, process.platform);\n"
        "  const mounted = new Map();\n"
        "  const attach = async (agent) => {\n"
        "    const sessionId = agent?.session?.id;\n"
        '    if (!sessionId || mounted.has(sessionId) || typeof agent?.ctx?.plugin !== "function") return;\n'
        "    const fiber = await agent.ctx.plugin(mcpPlugin, spec);\n"
        "    mounted.set(sessionId, fiber);\n"
        '    if (typeof fiber?.await === "function") await fiber.await();\n'
        "  };\n"
        "  const detach = async (agent) => {\n"
        "    const sessionId = agent?.session?.id;\n"
        "    const fiber = mounted.get(sessionId);\n"
        "    if (!fiber) return;\n"
        "    mounted.delete(sessionId);\n"
        "    await fiber?.dispose?.();\n"
        "  };\n"
        '  const existing = typeof ctx?.agents?.list === "function" ? ctx.agents.list() : [];\n'
        "  for (const agent of existing) {\n"
        "    try {\n"
        "      await attach(agent);\n"
        "    } catch (err) {\n"
        '      logDshError(ctx, "attach", err);\n'
        "      throw err;\n"
        "    }\n"
        "  }\n"
        '  if (typeof ctx?.on === "function") {\n'
        '    ctx.on("agent/created", ({ agent }) => {\n'
        '      return attach(agent).catch((err) => { logDshError(ctx, "attach", err); });\n'
        "    });\n"
        '    ctx.on("agent/disposed", ({ agent }) => {\n'
        '      detach(agent).catch((err) => { logDshError(ctx, "detach", err); });\n'
        "    });\n"
        "  }\n"
        '  if (typeof ctx?.effect === "function") {\n'
        "    ctx.effect(() => async () => {\n"
        "      for (const [sessionId, fiber] of mounted) {\n"
        "        mounted.delete(sessionId);\n"
        "        try {\n"
        "          await fiber?.dispose?.();\n"
        "        } catch (err) {\n"
        '          logDshError(ctx, "dispose", err);\n'
        "        }\n"
        "      }\n"
        "    });\n"
        "  }\n"
        "}\n"
        "\n"
        "export default { name, inject, apply, buildDshServerSpec };\n"
    )


def _render_oc_index_mjs(ssot: PluginsSsot, cmd: str, args: list[str]) -> str:
    static_env = json.dumps(ssot.mcp.static_env_dict(), sort_keys=True)
    args_json = json.dumps(args)
    cmd_json = json.dumps(cmd)
    return (
        _JS_LICENSE_HEADER
        + 'import { lstatSync, readFileSync, statSync } from "node:fs";\n'
        'import os from "node:os";\n'
        'import path from "node:path";\n'
        'import { fileURLToPath } from "node:url";\n'
        "\n"
        'const __dirname = path.dirname(fileURLToPath(import.meta.url));\n'
        'const DEFAULT_SKILL_PATH = path.join(__dirname, "skills", "mindie-agent", "SKILL.md");\n'
        f"const DEFAULT_COMMAND = {cmd_json};\n"
        f"const DEFAULT_ARGS = {args_json};\n"
        f"const STATIC_ENV = {static_env};\n"
        f"export const TOOL_TIMEOUT_MS = {ssot.mcp.tool_timeout_ms};\n"
        "\n"
        "let _cachedPath = null;\n"
        "let _cachedMtimeMs = -1;\n"
        'let _cachedSkill = "";\n'
        "\n"
        "export function readSkillCached(skillPath = DEFAULT_SKILL_PATH) {\n"
        "  try {\n"
        "    const mtimeMs = statSync(skillPath).mtimeMs;\n"
        "    if (_cachedPath === skillPath && _cachedMtimeMs === mtimeMs) {\n"
        "      return _cachedSkill;\n"
        "    }\n"
        '    _cachedSkill = readFileSync(skillPath, "utf8");\n'
        "    _cachedPath = skillPath;\n"
        "    _cachedMtimeMs = mtimeMs;\n"
        "    return _cachedSkill;\n"
        "  } catch {\n"
        "    return _cachedPath === skillPath ? _cachedSkill : \"\";\n"
        "  }\n"
        "}\n"
        "\n"
        "export function resolveDataHome(env = process.env, platform = process.platform) {\n"
        f"{_JS_DATA_HOME_BODY}"
        "}\n"
        "\n"
        "function resolveWinPython(dataHome, env = process.env) {\n"
        "  const cands = [];\n"
        '  for (const lf of [path.win32.join(dataHome, "current", "launcher.json"), path.win32.join(dataHome, "bin", "mindie-agent.launcher.json")]) {\n'
        "    try {\n"
        '      const parsed = JSON.parse(readFileSync(lf, "utf8"));\n'
        '      if (parsed && typeof parsed.python === "string" && parsed.python) cands.push(parsed.python);\n'
        "    } catch {}\n"
        "  }\n"
        '  cands.push(path.win32.join(dataHome, "current", "python.exe"));\n'
        '  for (const dir of String(env.PATH || env.Path || "").split(";")) {\n'
        '    if (dir) cands.push(path.win32.join(dir, "python.exe"));\n'
        "  }\n"
        "  for (const c of cands) {\n"
        "    try {\n"
        "      const st = lstatSync(c);\n"
        '      if (st.size === 0 && /[\\\\/]windowsapps[\\\\/]/i.test(c)) continue;\n'
        "      if (statSync(c).size > 0) return c;\n"
        "    } catch {}\n"
        "  }\n"
        "  return cands[0];\n"
        "}\n"
        "\n"
        "export function buildMcpServerConfig(env = process.env, platform = process.platform) {\n"
        "  const dataHome = resolveDataHome(env, platform);\n"
        '  let command = DEFAULT_COMMAND.replace("${MINDIE_DATA_HOME}", dataHome);\n'
        '  let args = DEFAULT_ARGS.map((tok) => tok.replace("${MINDIE_DATA_HOME}", dataHome));\n'
        '  if (platform === "win32" && /\\.py$/i.test(command)) {\n'
        '    args = ["-B", "-X", "utf8", command, ...args];\n'
        "    command = resolveWinPython(dataHome, env);\n"
        "  }\n"
        "  return {\n"
        "    command,\n"
        "    args,\n"
        "    timeout: TOOL_TIMEOUT_MS,\n"
        "    env: { ...STATIC_ENV },\n"
        "  };\n"
        "}\n"
        "\n"
        "export function buildV2McpServerConfig(env = process.env, platform = process.platform) {\n"
        "  const cfg = buildMcpServerConfig(env, platform);\n"
        "  return {\n"
        '    type: "local",\n'
        "    command: [cfg.command, ...cfg.args],\n"
        "    enabled: true,\n"
        "    timeout: { startup: cfg.timeout, catalog: cfg.timeout, execution: cfg.timeout },\n"
        "    environment: cfg.env,\n"
        "  };\n"
        "}\n"
        "\n"
        "export const Plugin = Object.freeze({\n"
        "  define(spec) {\n"
        "    return Object.freeze({ ...spec });\n"
        "  },\n"
        "});\n"
        "\n"
        "function applyOpenCodeV2Setup(ctx, opts, skillPath) {\n"
        "  const srv = buildV2McpServerConfig(opts.env, opts.platform);\n"
        '  if (ctx?.mcp && typeof ctx.mcp.transform === "function") {\n'
        "    ctx.mcp.transform((editor) => {\n"
        '      if (editor && typeof editor.set === "function") {\n'
        f'        editor.set("{ssot.mcp.server_name}", srv);\n'
        "      }\n"
        "    });\n"
        "  }\n"
        '  if (ctx?.editor && typeof ctx.editor.set === "function") {\n'
        f'    ctx.editor.set("mcp.servers.{ssot.mcp.server_name}", srv);\n'
        "    const skill = readSkillCached(skillPath);\n"
        "    if (skill) {\n"
        f'      ctx.editor.set("skills.{ssot.package.name}", skill);\n'
        "    }\n"
        "  }\n"
        "}\n"
        "\n"
        "export function defineOpenCodeV2Plugin(pluginApi = Plugin, opts = {}) {\n"
        "  const skillPath = opts.skillPath || DEFAULT_SKILL_PATH;\n"
        '  const api = opts?.Plugin && typeof opts.Plugin.define === "function" ? opts.Plugin : pluginApi;\n'
        "  return api.define({\n"
        f'    id: "{ssot.package.name}",\n'
        f'    name: "{ssot.package.name}",\n'
        "    apiVersion: 2,\n"
        "    hooksCount: 0,\n"
        "    setup(ctx) {\n"
        "      applyOpenCodeV2Setup(ctx, opts, skillPath);\n"
        "    },\n"
        "  });\n"
        "}\n"
        "\n"
        "export function createOpenCodeV2Plugin(opts = {}) {\n"
        "  return defineOpenCodeV2Plugin(Plugin, opts);\n"
        "}\n"
        "\n"
        "export function createOpenCodePlugin(opts = {}) {\n"
        "  return defineOpenCodeV2Plugin(Plugin, opts);\n"
        "}\n"
        "\n"
        "export const pluginV2 = defineOpenCodeV2Plugin(Plugin);\n"
        "export default pluginV2;\n"
    )


def _render_omp_mcp_entry_mjs() -> str:
    return (
        _JS_LICENSE_HEADER
        + 'import { resolveStableEntry, spawnWindowless } from "../vendor/mindie-host-js/index.mjs";\n'
        "\n"
        "const entry = resolveStableEntry({ env: process.env, platform: process.platform });\n"
        'const child = spawnWindowless(entry.command, [...entry.args, "mcp", "serve", ...process.argv.slice(2)], {\n'
        "  env: process.env,\n"
        "  platform: process.platform,\n"
        '  stdio: "inherit",\n'
        "  onError: (err) => {\n"
        '    process.stderr.write(JSON.stringify({ schema: "mindie-startup-error/1", error_code: "RUNTIME_MISSING", message: String(err) }) + "\\n");\n'
        "    process.exit(10);\n"
        "  },\n"
        "});\n"
        'child.on("exit", (code) => process.exit(code ?? 1));\n'
    )


def _render_omp_index_ts(ssot: PluginsSsot) -> str:
    return (
        _JS_LICENSE_HEADER
        + "import {\n"
        "  filterFakeBinaries,\n"
        "  maybeTriggerAsyncUpdate,\n"
        "  normalizeWinPath,\n"
        "  resolveDataDirs,\n"
        "  spawnWindowless,\n"
        '} from "./vendor/mindie-host-js/index.mjs";\n'
        "\n"
        "export const MINDIE_OMP_PLUGIN = {\n"
        f'  name: "{ssot.package.name}",\n'
        f'  version: "{ssot.package.version}",\n'
        f'  serverName: "{ssot.mcp.server_name}",\n'
        f"  toolTimeoutMs: {ssot.mcp.tool_timeout_ms},\n"
        "  hooksCount: 0,\n"
        "} as const;\n"
        "\n"
        "export function resolveOmpRuntime(\n"
        "  env: Record<string, string | undefined> = process.env,\n"
        "  platform: NodeJS.Platform = process.platform,\n"
        ") {\n"
        "  const dirs = resolveDataDirs(env, platform);\n"
        "  const validBins = filterFakeBinaries([dirs.stablePython], platform);\n"
        "  return {\n"
        "    dataHome: normalizeWinPath(dirs.dataHome, platform),\n"
        "    configHome: normalizeWinPath(dirs.configHome, platform),\n"
        "    stablePython: normalizeWinPath(validBins[0] ?? dirs.stablePython, platform),\n"
        "  };\n"
        "}\n"
        "\n"
        "export function launchOmpHelper(\n"
        "  args: readonly string[],\n"
        "  env: Record<string, string | undefined> = process.env,\n"
        "  platform: NodeJS.Platform = process.platform,\n"
        ") {\n"
        "  const runtime = resolveOmpRuntime(env, platform);\n"
        "  return spawnWindowless(runtime.stablePython, args, {\n"
        "    env,\n"
        "    platform,\n"
        "    background: true,\n"
        '    stdio: "ignore",\n'
        "  });\n"
        "}\n"
        "\n"
        "export function activate(hasActiveWork?: () => boolean) {\n"
        "  return maybeTriggerAsyncUpdate({\n"
        "    platform: process.platform,\n"
        "    hasActiveWork,\n"
        "  });\n"
        "}\n"
        "\n"
        "export default { metadata: MINDIE_OMP_PLUGIN, resolveOmpRuntime, launchOmpHelper, activate };\n"
    )


def _compile_wb_bundle(
    ssot: PluginsSsot,
    host_spec: HostPluginSpec,
    cmd: str,
    args: list[str],
    skill_md: str,
    env: dict[str, str],
    on_demand_skills: Mapping[str, str],
) -> dict[str, str]:
    """Single-source writer for all WB multi-path manifests guaranteeing 100% consistency."""
    skill_rel_dirs = [f"./skills/{name}" for name in ALL_SKILL_NAMES]
    server_entry: dict[str, Any] = {
        "command": cmd,
        "args": list(args),
        "timeout": ssot.mcp.tool_timeout_ms,
        "env": dict(env),
        "envVars": list(ssot.mcp.passthrough_env_vars),
    }
    mcp_doc = {"mcpServers": {ssot.mcp.server_name: server_entry}}
    mcp_text = _dump_json(mcp_doc)

    visible_in = list(host_spec.extra.get("visible_in", ["internal", "iOA", "cloudhosted", "selfhosted"]))
    min_ver = str(host_spec.extra.get("min_workbuddy_version", "5.0.0"))
    plugin_doc: dict[str, Any] = {
        "name": ssot.package.name,
        "displayName": ssot.package.display_name,
        "version": ssot.package.version,
        "description": ssot.package.description,
        "license": ssot.package.license,
        "homepage": ssot.package.homepage,
        "repository": ssot.package.repository,
        "minWorkBuddyVersion": min_ver,
        "visibleIn": visible_in,
        "icon": "assets/logo.svg",
        "skills": skill_rel_dirs,
        "mcpServers": {ssot.mcp.server_name: server_entry},
        "hooks": [],
    }
    plugin_text = _dump_json(plugin_doc)

    marketplace_doc = {
        "name": "mindie-agent-marketplace",
        "owner": {"name": "MindIE Agent"},
        "plugins": [
            {
                "name": ssot.package.name,
                "description": ssot.package.description,
                "source": "./plugins/mindie-agent",
                "version": ssot.package.version,
            }
        ],
    }

    bundle: dict[str, str] = {
        ".codebuddy-plugin/marketplace.json": _dump_json(marketplace_doc),
        "plugins/mindie-agent/plugin.json": plugin_text,
        "plugins/mindie-agent/.workbuddy-plugin/plugin.json": plugin_text,
        "plugins/mindie-agent/.codebuddy-plugin/plugin.json": plugin_text,
        "plugins/mindie-agent/.mcp.json": mcp_text,
        "plugins/mindie-agent/mcp.json": mcp_text,
        "plugins/mindie-agent/skills/mindie-agent/SKILL.md": skill_md,
        "plugins/mindie-agent/assets/logo.svg": MINDIE_LOGO_SVG,
    }
    for sname, scontent in on_demand_skills.items():
        bundle[f"plugins/mindie-agent/skills/{sname}/SKILL.md"] = scontent
    return bundle


def render_codex_hooks_payload(hook: HookSpec) -> dict[str, Any]:
    """Render Codex native event-keyed matcher-group `hooks.json` payload."""
    server_key = CODEX_MCP_SERVER_KEY if hook.server in ("mindie-agent", CODEX_MCP_SERVER_KEY) else hook.server
    return {
        "hooks": {
            hook.event: [
                {
                    "hooks": [
                        {
                            "type": hook.type,
                            "server": server_key,
                            "tool": hook.tool,
                            "arguments": {"turn_id": "${turn_id}"},
                            "timeout": hook.timeout_s,
                        }
                    ]
                }
            ]
        }
    }


def compile_host_plugin(
    host_id: HostId,
    *,
    ssot: PluginsSsot | None = None,
    mcp_command: Sequence[str] | None = None,
    env_overrides: Mapping[str, str] | None = None,
    template_path: Path | None = None,
) -> dict[str, str]:
    """Compile a single host's deterministic `{relative_posix_path: text}` artifact map."""
    cfg = load_ssot() if ssot is None else ssot
    host_spec = cfg.hosts[host_id]
    cmd, args = _resolve_command_and_args(host_id, cfg, mcp_command)
    env = cfg.mcp.static_env_dict()
    if env_overrides:
        env.update({str(k): str(v) for k, v in env_overrides.items()})

    skill_md = render_skill_md(host_spec, cfg, template_path=template_path)
    on_demand_skills = {
        sname: _render_on_demand_skill_for_host(host_id, sname, scontent)
        for sname, scontent in load_on_demand_skills().items()
    }
    skill_rel_dirs = [f"./skills/{name}" for name in ALL_SKILL_NAMES]
    if len(MINDIE_LOGO_SVG.encode("utf-8")) >= MAX_LOGO_SVG_BYTES:
        raise PreconditionError("LOGO_TOO_LARGE", "Embedded SVG logo exceeds 20 KB.", "Shrink SVG.")

    if host_id == "codex":
        hk = host_spec.hooks[0]
        openai_yaml = yaml.safe_dump(
            {
                "interface": {
                    "display_name": cfg.package.display_name,
                    "short_description": cfg.package.description,
                    "brand_color": cfg.package.brand_color,
                    "default_prompt": "Use MindIE Agent MCP and CLI tools for Ascend NPU tasks.",
                    "icon_small": "../../assets/mindie-agent-logo.svg",
                },
                "policy": {"allow_implicit_invocation": True},
            },
            sort_keys=False,
            allow_unicode=True,
        )
        bundle = {
            ".agents/plugins/marketplace.json": _dump_json(
                {
                    "name": "mindie-agent-marketplace",
                    "version": cfg.package.version,
                    "plugins": [
                        {
                            "name": cfg.package.name,
                            "version": cfg.package.version,
                            "source": "./plugins/mindie-agent",
                        }
                    ],
                }
            ),
            "plugins/mindie-agent/.codex-plugin/plugin.json": _dump_json(
                {
                    "name": cfg.package.name,
                    "displayName": cfg.package.display_name,
                    "version": cfg.package.version,
                    "description": cfg.package.description,
                    "license": cfg.package.license,
                    "homepage": cfg.package.homepage,
                    "repository": cfg.package.repository,
                    "icon": "assets/mindie-agent-logo.svg",
                    "mcpServers": "./.mcp.json",
                    "hooks": "./hooks.json",
                    "skills": skill_rel_dirs,
                }
            ),
            "plugins/mindie-agent/.mcp.json": _dump_json(
                {
                    "mcpServers": {
                        CODEX_MCP_SERVER_KEY: {
                            "command": cmd,
                            "args": args,
                            "timeout": cfg.mcp.tool_timeout_s,
                            "env": env,
                            "env_vars": list(cfg.mcp.codex_env_vars),
                        }
                    }
                }
            ),
            "plugins/mindie-agent/hooks.json": _dump_json(render_codex_hooks_payload(hk)),
            "plugins/mindie-agent/skills/mindie-agent/SKILL.md": skill_md,
            "plugins/mindie-agent/skills/mindie-agent/agents/openai.yaml": openai_yaml,
            "plugins/mindie-agent/assets/mindie-agent-logo.svg": MINDIE_LOGO_SVG,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"plugins/mindie-agent/skills/{sname}/SKILL.md"] = scontent
            if sname in MANUAL_ONLY_SKILL_NAMES:
                bundle[f"plugins/mindie-agent/skills/{sname}/agents/openai.yaml"] = yaml.safe_dump(
                    {
                        "interface": {
                            "display_name": "MindIE Swarm",
                            "short_description": "Manual-invocation autonomous multi-agent Ascend optimization swarm.",
                            "brand_color": cfg.package.brand_color,
                            "default_prompt": "Run a MindIE Swarm optimization campaign on the target Ascend host.",
                            "icon_small": "../../assets/mindie-agent-logo.svg",
                        },
                        "policy": {"allow_implicit_invocation": False},
                    },
                    sort_keys=False,
                    allow_unicode=True,
                )
        return bundle

    if host_id == "cc":
        bundle = {
            ".claude-plugin/marketplace.json": _dump_json(
                {
                    "name": "mindie-agent-marketplace",
                    "owner": {"name": "Ascend MindIE"},
                    "version": cfg.package.version,
                    "plugins": [{"name": cfg.package.name, "version": cfg.package.version, "source": "."}],
                }
            ),
            ".claude-plugin/plugin.json": _dump_json(
                {
                    "name": cfg.package.name,
                    "displayName": cfg.package.display_name,
                    "version": cfg.package.version,
                    "description": cfg.package.description,
                    "license": cfg.package.license,
                    "homepage": cfg.package.homepage,
                    "repository": cfg.package.repository,
                    "author": {"name": "Ascend MindIE"},
                    "mcpServers": "./.mcp.json",
                    "skills": skill_rel_dirs,
                }
            ),
            ".mcp.json": _dump_json(
                {
                    "mcpServers": {
                        cfg.mcp.server_name: {
                            "command": cmd,
                            "args": args,
                            "timeout": cfg.mcp.tool_timeout_ms,
                            "env": env,
                            "envVars": list(cfg.mcp.passthrough_env_vars),
                        }
                    }
                }
            ),
            "skills/mindie-agent/SKILL.md": skill_md,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "agy":
        agy_env = {
            **env,
            "UV_NATIVE_TLS": "true",
            "UV_SYSTEM_CERTS": "true",
        }
        bundle = {
            "plugins/mindie-agent/plugin.json": _dump_json(
                {
                    "name": cfg.package.name,
                    "version": cfg.package.version,
                    "description": cfg.package.description,
                    "logo": "assets/logo.svg",
                    "author": {"name": "Ascend MindIE"},
                    "homepage": cfg.package.homepage,
                    "repository": cfg.package.repository,
                }
            ),
            "plugins/mindie-agent/mcp_config.json": _dump_json(
                {
                    "mcpServers": {
                        cfg.mcp.server_name: {
                            "command": cmd,
                            "args": args,
                            "timeoutSeconds": cfg.mcp.tool_timeout_ms // 1000,
                            "env": agy_env,
                        }
                    }
                }
            ),
            "plugins/mindie-agent/skills/mindie-agent/SKILL.md": skill_md,
            "plugins/mindie-agent/assets/logo.svg": MINDIE_LOGO_SVG,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"plugins/mindie-agent/skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "dsh":
        cordis_patch = _render_dsh_cordis_patch_yml(cfg, host_spec)
        bundle = {
            "package.json": _dump_json(
                {
                    "name": "@mindie-agent/dsh-plugin",
                    "version": cfg.package.version,
                    "type": "module",
                    "main": "./index.mjs",
                    "license": cfg.package.license,
                }
            ),
            "cordis.patch.yml": cordis_patch,
            "index.mjs": _render_dsh_index_mjs(cfg, host_spec, cmd, args),
            "skills/mindie-agent/SKILL.md": skill_md,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "kimi":
        sys_prompt = str(host_spec.extra["system_prompt"]).strip()
        bundle = {
            "kimi.plugin.json": _dump_json(
                {
                    "name": cfg.package.name,
                    "displayName": cfg.package.display_name,
                    "version": cfg.package.version,
                    "description": cfg.package.description,
                    "license": cfg.package.license,
                    "systemPrompt": sys_prompt,
                    "skills": [f"skills/{name}" for name in ALL_SKILL_NAMES],
                    "hooks": [],
                    "mcpServers": {
                        cfg.mcp.server_name: {
                            "command": cmd,
                            "args": args,
                            "toolTimeoutMs": cfg.mcp.tool_timeout_ms,
                            "env": env,
                        }
                    },
                }
            ),
            "skills/mindie-agent/SKILL.md": skill_md,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "wb":
        return _compile_wb_bundle(cfg, host_spec, cmd, args, skill_md, env, on_demand_skills)

    if host_id == "oc":
        bundle = {
            "package.json": _dump_json(
                {
                    "name": "@mindie-agent/oc-plugin",
                    "version": cfg.package.version,
                    "type": "module",
                    "main": "./index.mjs",
                    "exports": {".": "./index.mjs"},
                    "license": cfg.package.license,
                    "engines": {"node": ">=18.0.0"},
                }
            ),
            "index.mjs": _render_oc_index_mjs(cfg, cmd, args),
            "skills/mindie-agent/SKILL.md": skill_md,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "omp":
        ext_entry = str(host_spec.extra.get("omp_extensions_entry", "./index.ts"))
        if mcp_command is None:
            omp_cmd = "bun"
            omp_args = ["run", "${OMP_PLUGIN_ROOT}/bin/mindie-mcp-entry.mjs", "--host", "omp"]
        else:
            omp_cmd = cmd
            omp_args = args
        bundle = {
            "package.json": _dump_json(
                {
                    "name": "@mindie-agent/omp-plugin",
                    "version": cfg.package.version,
                    "type": "module",
                    "main": ext_entry,
                    "license": cfg.package.license,
                    "omp": {"extensions": [ext_entry]},
                }
            ),
            ".mcp.json": _dump_json(
                {
                    "mcpServers": {
                        cfg.mcp.server_name: {
                            "command": omp_cmd,
                            "args": omp_args,
                            "timeout": cfg.mcp.tool_timeout_ms,
                            "env": env,
                            "envVars": list(cfg.mcp.passthrough_env_vars),
                        }
                    }
                }
            ),
            "bin/mindie-mcp-entry.mjs": _render_omp_mcp_entry_mjs(),
            "index.ts": _render_omp_index_ts(cfg),
            "skills/mindie-agent/SKILL.md": skill_md,
            **_load_host_js_bundle(),
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    if host_id == "zcode":
        bundle = {
            ".zcode-plugin/plugin.json": _dump_json(
                {
                    "name": cfg.package.name,
                    "version": cfg.package.version,
                    "description": cfg.package.description,
                    "license": cfg.package.license,
                    "author": {"name": cfg.package.display_name},
                    "skills": "./skills",
                    "mcpServers": "./.mcp.json",
                }
            ),
            ".mcp.json": _dump_json(
                {
                    "mcpServers": {
                        cfg.mcp.server_name: {
                            "type": "stdio",
                            "command": cmd,
                            "args": args,
                            "env": env,
                            "enabled": True,
                            "timeoutMs": cfg.mcp.tool_timeout_ms,
                        }
                    }
                }
            ),
            "skills/mindie-agent/SKILL.md": skill_md,
        }
        for sname, scontent in on_demand_skills.items():
            bundle[f"skills/{sname}/SKILL.md"] = scontent
        return bundle

    raise PreconditionError("UNKNOWN_HOST", f"Unsupported host_id: {host_id!r}", "Use ALL_HOST_IDS.")


def render_ssot_compiled_py(ssot: PluginsSsot) -> str:
    """Render zero-YAML, zero-dataclass plain MappingProxyType/tuple `_ssot_compiled.py` (UG-02)."""
    lines: list[str] = [
        *(f"# {line}" for line in _LICENSE_HEADER_LINES),
        "",
        '"""Auto-generated from plugins/ssot.yaml (UG-02: plain MappingProxyType/tuple, ZERO dataclasses)."""',
        "",
        "from __future__ import annotations",
        "",
        "import os",
        "from collections.abc import Mapping",
        "from types import MappingProxyType",
        "",
        f"SSOT_SCHEMA: str = {ssot.schema!r}",
        f"PACKAGE_VERSION: str = {ssot.package.version!r}",
        f"TOOL_TIMEOUT_MS: int = {ssot.mcp.tool_timeout_ms}",
        f"TOOL_TIMEOUT_S: int = {ssot.mcp.tool_timeout_s}",
        f"PASSTHROUGH_ENV_VARS: tuple[str, ...] = {ssot.mcp.passthrough_env_vars!r}",
        f"CODEX_ENV_VARS: tuple[str, ...] = {ssot.mcp.codex_env_vars!r}",
        "HOST_PROFILES: MappingProxyType[str, MappingProxyType[str, object]] = MappingProxyType(",
        "    {",
    ]
    for hid in ALL_HOST_IDS:
        spec = ssot.hosts[hid]
        ex = spec.extra
        bins = tuple(str(x) for x in ex.get("binary_names", (hid,)))
        env_vars = tuple(str(x) for x in ex.get("config_env_vars", ()))
        rel_posix = tuple(str(x) for x in ex.get("default_config_rel_posix", (f".{hid}",)))
        rel_win = tuple(str(x) for x in ex.get("default_config_rel_win", (f".{hid}",)))
        if hid == "kimi":
            # The input SSOT lists both current and historical Kimi homes.
            rel_posix, rel_win = rel_posix[:1], rel_win[:1]
        lines.extend(
            [
                f"        {hid!r}: MappingProxyType(",
                "            {",
                f"                'host_id': {hid!r},",
                f"                'family': {spec.family!r},",
                f"                'tier': {spec.tier!r},",
                f"                'semver_range': {spec.semver_range!r},",
                f"                'mcp_transport': {spec.mcp_transport!r},",
                f"                'hooks_count': {len(spec.hooks)!r},",
                f"                'binary_names': {bins!r},",
                f"                'config_env_vars': {env_vars!r},",
                f"                'default_config_rel_posix': {rel_posix!r},",
                f"                'default_config_rel_win': {rel_win!r},",
                f"                'win_uses_appdata': {bool(ex.get('win_uses_appdata', False))!r},",
                f"                'posix_uses_xdg_config': {bool(ex.get('posix_uses_xdg_config', False))!r},",
                "            }",
                "        ),",
            ]
        )
    lines.extend(
        [
            "    }",
            ")",
            "",
            "",
            "def host_binary_names(host_id: str) -> tuple[str, ...]:",
            '    """Return canonical executable names for a host from SSOT."""',
            "    prof = HOST_PROFILES[host_id]",
            "    raw = prof['binary_names']",
            "    return tuple(str(x) for x in raw) if isinstance(raw, tuple) else (host_id,)",
            "",
            "",
            "def resolve_host_config_dir(",
            "    host_id: str,",
            "    *,",
            "    home: str | None = None,",
            "    platform_name: str | None = None,",
            "    env: Mapping[str, str] | None = None,",
            ") -> str:",
            '    """Single SSOT host config-directory resolver shared by detect, dry-run, apply, and doctor."""',
            "    prof = HOST_PROFILES[host_id]",
            "    env_map = os.environ if env is None else env",
            "    env_vars = prof['config_env_vars']",
            "    if isinstance(env_vars, tuple):",
            "        for var in env_vars:",
            "            val = env_map.get(str(var), '').strip()",
            "            if val:",
            "                return os.path.expanduser(val)",
            "    base_home = os.path.expanduser('~') if home is None else home",
            "    is_win = (platform_name == 'win32') if platform_name is not None else (os.name == 'nt')",
            "    if is_win:",
            "        rel_win = prof['default_config_rel_win']",
            "        parts = tuple(str(x) for x in rel_win) if isinstance(rel_win, tuple) else (f'.{host_id}',)",
            "        if host_id == 'oc':",
            "            xdg = env_map.get('XDG_CONFIG_HOME', '').strip()",
            "            if xdg:",
            "                return os.path.join(os.path.expanduser(xdg), parts[-1])",
            "        if bool(prof['win_uses_appdata']):",
            "            appdata = env_map.get('APPDATA', '').strip() or os.path.join(base_home, 'AppData', 'Roaming')",
            "            return os.path.join(appdata, *parts)",
            "        return os.path.join(base_home, *parts)",
            "    rel_posix = prof['default_config_rel_posix']",
            "    parts = tuple(str(x) for x in rel_posix) if isinstance(rel_posix, tuple) else (f'.{host_id}',)",
            "    if bool(prof['posix_uses_xdg_config']):",
            "        xdg = env_map.get('XDG_CONFIG_HOME', '').strip()",
            "        if xdg:",
            "            return os.path.join(os.path.expanduser(xdg), parts[-1])",
            "        return os.path.join(base_home, *parts)",
            "    return os.path.join(base_home, *parts)",
            "",
        ]
    )
    return "\n".join(lines)


def compile_ssot_module(
    *,
    ssot_path: Path | None = None,
    target_path: Path | None = None,
    check_only: bool = False,
) -> bool:
    'Compile or drift-check `mindie_agent/install/_ssot_compiled.py`.'
    cfg = load_ssot(ssot_path)
    dest = (Path(__file__).resolve().parent / "_ssot_compiled.py") if target_path is None else Path(target_path)
    expected = render_ssot_compiled_py(cfg)
    current = dest.read_text(encoding="utf-8") if dest.is_file() else None
    if current == expected:
        return True
    if check_only:
        return False
    atomic_write_text(dest, expected)
    return True


def _validate_manifest_rel_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw or "\\" in raw or raw.startswith("/"):
        raise ValueError(f"Invalid manifest relative path: {raw!r}")
    rel = PurePosixPath(raw)
    if rel.is_absolute() or ".." in rel.parts or "." in rel.parts or ":" in rel.parts[0]:
        raise ValueError(f"Unsafe manifest relative path: {raw!r}")
    norm = rel.as_posix()
    if norm != raw or norm == PLUGINS_MANIFEST_FILENAME:
        raise ValueError(f"Non-canonical manifest relative path: {raw!r}")
    return norm


def _load_plugins_manifest_files(out_root: Path) -> set[str]:
    manifest_path = out_root / PLUGINS_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(
            f"Refusing to compile into non-empty unowned directory {out_root.resolve()!r}: "
            f"missing {PLUGINS_MANIFEST_FILENAME}."
        )
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {PLUGINS_MANIFEST_FILENAME} in {out_root.resolve()!r}: {exc}") from exc
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != PLUGINS_MANIFEST_SCHEMA
        or doc.get("generator") != _PLUGINS_MANIFEST_GENERATOR
        or not isinstance(doc.get("files"), list)
    ):
        raise ValueError(
            f"Refusing to compile into directory {out_root.resolve()!r}: "
            f"unrecognized {PLUGINS_MANIFEST_FILENAME} schema."
        )
    return {_validate_manifest_rel_path(item) for item in doc["files"]}


def compile_all_plugins(
    output_dir: Path | None = None,
    *,
    ssot_path: Path | None = None,
    template_path: Path | None = None,
    check_only: bool = False,
) -> CompileReport:
    """Compile (or drift-check) deterministic plugin artifacts for all 8 hosts."""
    cfg = load_ssot(ssot_path)
    out_root = default_generated_dir() if output_dir is None else Path(output_dir)
    prior_owned: set[str] = set()
    resolved_out = out_root.resolve()
    if not check_only:
        if any((resolved_out / marker).exists() for marker in (".git", "pyproject.toml", "mindie_agent")):
            raise ValueError(
                f"Refusing to overwrite repository root {resolved_out!r} as compile_all_plugins "
                "output_dir; pass output_dir=None (defaults to plugins/generated) or an explicit "
                "generated output directory."
            )
        if out_root.is_symlink() or (out_root.exists() and not out_root.is_dir()):
            raise ValueError(f"Refusing to compile into non-directory output_dir {out_root!r}.")
        if out_root.is_dir() and any(out_root.iterdir()):
            prior_owned = _load_plugins_manifest_files(out_root)

    expected_bundles: dict[str, str] = {}
    skill_metrics: dict[HostId, tuple[int, int]] = {}
    for hid in ALL_HOST_IDS:
        bundle = compile_host_plugin(hid, ssot=cfg, template_path=template_path)
        for rel_path, content in sorted(bundle.items()):
            full_rel = f"{hid}/{rel_path}"
            expected_bundles[full_rel] = content
            if rel_path.endswith("skills/mindie-agent/SKILL.md"):
                skill_metrics[hid] = (len(content.splitlines()), estimate_tokens(content))

    manifest_content = _dump_json(
        {
            "schema": PLUGINS_MANIFEST_SCHEMA,
            "generator": _PLUGINS_MANIFEST_GENERATOR,
            "ssot_schema": cfg.schema,
            "hosts": list(ALL_HOST_IDS),
            "files": sorted(expected_bundles.keys()),
        }
    )
    expected: dict[str, str] = {**expected_bundles, PLUGINS_MANIFEST_FILENAME: manifest_content}

    existing_rel: set[str] = set()
    if out_root.is_dir():
        for path in sorted(out_root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                existing_rel.add(path.relative_to(out_root).as_posix())

    drifted: list[str] = []
    written: list[str] = []
    extra = sorted(existing_rel - set(expected.keys()))

    for rel_key, content in sorted(expected_bundles.items()):
        target = out_root / rel_key
        current: str | None = None
        if target.is_file():
            try:
                current = target.read_bytes().decode("utf-8")
            except TimeoutError:
                raise
            except (OSError, UnicodeDecodeError):
                current = None
        if current != content:
            drifted.append(rel_key)
            if not check_only:
                atomic_write_text(target, content)
                written.append(rel_key)

    stale_owned = sorted(prior_owned - set(expected_bundles.keys()))
    if not check_only and stale_owned:
        for rel_stale in stale_owned:
            stale_path = out_root / rel_stale
            if stale_path.is_symlink():
                continue
            try:
                resolved_stale = stale_path.resolve()
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("stale_plugin_path_resolve_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
            if not resolved_stale.is_relative_to(resolved_out) or resolved_stale == resolved_out:
                continue
            try:
                stale_path.unlink(missing_ok=True)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("stale_plugin_unlink_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
            parent = stale_path.parent
            while parent != out_root and parent.is_relative_to(out_root):
                try:
                    parent.rmdir()
                except TimeoutError:
                    raise
                except OSError:
                    break
                parent = parent.parent

    manifest_target = out_root / PLUGINS_MANIFEST_FILENAME
    current_manifest: str | None = None
    if manifest_target.is_file() and not manifest_target.is_symlink():
        try:
            current_manifest = manifest_target.read_bytes().decode("utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError):
            current_manifest = None
    if current_manifest != manifest_content:
        drifted.append(PLUGINS_MANIFEST_FILENAME)
        if not check_only:
            atomic_write_text(manifest_target, manifest_content)
            written.append(PLUGINS_MANIFEST_FILENAME)

    ok = (len(drifted) == 0 and len(extra) == 0) if check_only else True
    return CompileReport(
        ok=ok,
        output_dir=out_root,
        check_only=check_only,
        hosts_compiled=ALL_HOST_IDS,
        files_written=tuple(written),
        drifted_files=tuple(drifted),
        extra_files=tuple(extra),
        skill_metrics=skill_metrics,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for compiling or verifying `plugins/generated/`."""
    parser = argparse.ArgumentParser(
        prog="mindie_agent.install.plugins_gen",
        description="Compile or drift-check 8-host SSOT plugins from plugins/ssot.yaml.",
    )
    parser.add_argument("--ssot", type=Path, default=None, help="Path to plugins/ssot.yaml.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: plugins/generated).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify zero drift without writing files.")
    mode.add_argument("--write", action="store_false", dest="check", help="Write generated files (default).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = compile_all_plugins(
        output_dir=args.output,
        ssot_path=args.ssot,
        check_only=args.check,
    )
    if args.as_json:
        payload = {
            "ok": report.ok,
            "output_dir": str(report.output_dir),
            "check_only": report.check_only,
            "hosts": list(report.hosts_compiled),
            "files_written": list(report.files_written),
            "drifted_files": list(report.drifted_files),
            "extra_files": list(report.extra_files),
            "skill_metrics": {
                hid: {"lines": lines, "tokens": toks}
                for hid, (lines, toks) in report.skill_metrics.items()
            },
        }
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        mode = "CHECK" if report.check_only else "COMPILE"
        status = "OK" if report.ok else "DRIFT"
        sys.stdout.write(
            f"plugins_gen [{mode}] {status}: {len(report.hosts_compiled)} hosts -> {report.output_dir}\n"
        )
        for hid, (lines, toks) in report.skill_metrics.items():
            sys.stdout.write(f"  {hid:6s}: SKILL.md {lines}L / ~{toks} tok\n")
        if report.drifted_files and report.check_only:
            sys.stdout.write(f"  drifted: {', '.join(report.drifted_files)}\n")
        if report.extra_files and report.check_only:
            sys.stdout.write(f"  extra: {', '.join(report.extra_files)}\n")
    return int(ExitCode.OK if report.ok else ExitCode.RUNTIME_ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
