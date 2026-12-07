# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Offline user identity resolution chain and container/lease owner slug normalization.

[Invariants]
- 100% offline: never makes network requests and never invokes `git rev-parse`.
- Resolution precedence: explicit override -> MINDIE_USER -> ~/.mindie/config.json ->
  global gitconfig ([user] name) -> getpass.getuser() -> deterministic fallback.
- Normalized slugs are safe lowercase ASCII identifiers for container names and HostQueue owners.
[Timeouts & Locks] Pure local file reads (<1ms); holds no locks.
[Side-Effect Policy] Strictly read-only; creates no files or directories.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.api import resolve_config_home
from mindie_agent.core.observability import record_degraded

__all__ = (
    "IdentityInfo",
    "IdentitySource",
    "default_container_name",
    "normalize_owner_slug",
    "resolve_identity",
    "resolve_owner",
)

IdentitySource = Literal["explicit", "env", "config", "git", "getuser", "fallback"]

_SLUG_INVALID_RE = re.compile(r"[^a-z0-9_-]+")
_SLUG_DASH_RUN_RE = re.compile(r"-{2,}")
_GIT_SECTION_RE = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]\s*$")
_GIT_KV_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=\s*(.*?)\s*$")


@dataclass(frozen=True, slots=True)
class IdentityInfo:
    """Resolved offline operator identity with provenance source."""

    raw: str
    slug: str
    source: IdentitySource


def normalize_owner_slug(raw: str, *, max_len: int = 32) -> str:
    """Normalize arbitrary user/owner text into a safe lowercase ASCII slug."""
    if max_len < 4:
        raise ValueError(f"max_len must be >= 4, got {max_len}")
    cleaned = raw.strip().lower()
    slug = _SLUG_INVALID_RE.sub("-", cleaned)
    slug = _SLUG_DASH_RUN_RE.sub("-", slug).strip("-_")
    if not slug or not slug[0].isalnum():
        digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
        slug = f"u-{digest}"
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-_")
        if not slug:
            digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
            slug = f"u-{digest}"
    return slug


def _read_config_user(config_home: Path) -> str | None:
    config_path = config_home / "config.json"
    if not config_path.exists():
        return None
    raw_text = config_path.read_text(encoding="utf-8-sig")
    try:
        payload = json.loads(raw_text)
    except ValueError as exc:
        record_degraded("owner_config_invalid", type(exc).__name__)
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("user", "owner", "mindie_user"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _parse_gitconfig_user_name(path: Path) -> str | None:
    if not path.exists():
        return None
    content = path.read_text(encoding="utf-8-sig", errors="replace")

    in_user_section = False
    found: str | None = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        sec_match = _GIT_SECTION_RE.match(line)
        if sec_match:
            section_name = sec_match.group(1).strip().lower()
            in_user_section = section_name == "user"
            continue
        if not in_user_section:
            continue
        kv_match = _GIT_KV_RE.match(line)
        if not kv_match:
            continue
        key = kv_match.group(1).strip().lower()
        if key != "name":
            continue
        value = kv_match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1].strip()
        else:
            for comment_char in ("#", ";"):
                idx = value.find(comment_char)
                if idx >= 0:
                    value = value[:idx].strip()
        if value:
            found = value
    return found


def _read_global_git_user(env: Mapping[str, str]) -> str | None:
    candidates: list[Path] = []
    explicit_cfg = env.get("GIT_CONFIG_GLOBAL", "").strip()
    if explicit_cfg:
        candidates.append(Path(explicit_cfg).expanduser())
    else:
        home_raw = env.get("HOME") or env.get("USERPROFILE")
        home_dir = Path(home_raw).expanduser() if home_raw else Path.home()
        candidates.append(home_dir / ".gitconfig")
        xdg_cfg = env.get("XDG_CONFIG_HOME", "").strip()
        if xdg_cfg:
            candidates.append(Path(xdg_cfg).expanduser() / "git" / "config")
        else:
            candidates.append(home_dir / ".config" / "git" / "config")

    for cfg_path in candidates:
        name = _parse_gitconfig_user_name(cfg_path)
        if name:
            return name
    return None


def _resolve_os_user(env: Mapping[str, str]) -> str | None:
    if env is os.environ:
        try:
            name = getpass.getuser()
            if name and name.strip():
                return name.strip()
        except TimeoutError:
            raise
        except (KeyError, OSError) as exc:
            record_degraded("os_user_lookup_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    for key in ("USER", "LOGNAME", "USERNAME"):
        val = env.get(key, "").strip()
        if val:
            return val
    try:
        name = getpass.getuser()
        if name and name.strip():
            return name.strip()
    except TimeoutError:
        raise
    except (KeyError, OSError) as exc:
        record_degraded("os_user_lookup_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None
    return None


def resolve_identity(
    override: str | None = None,
    *,
    config_home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> IdentityInfo:
    """Resolve operator identity offline via override -> MINDIE_USER -> config -> git -> getuser."""
    active_env = os.environ if env is None else env

    if override is not None and override.strip():
        raw = override.strip()
        return IdentityInfo(raw=raw, slug=normalize_owner_slug(raw), source="explicit")

    env_user = active_env.get("MINDIE_USER", "").strip()
    if env_user:
        return IdentityInfo(raw=env_user, slug=normalize_owner_slug(env_user), source="env")

    cfg_dir = config_home if config_home is not None else resolve_config_home()
    cfg_user = _read_config_user(cfg_dir)
    if cfg_user:
        return IdentityInfo(raw=cfg_user, slug=normalize_owner_slug(cfg_user), source="config")

    git_user = _read_global_git_user(active_env)
    if git_user:
        return IdentityInfo(raw=git_user, slug=normalize_owner_slug(git_user), source="git")

    os_user = _resolve_os_user(active_env)
    if os_user:
        return IdentityInfo(raw=os_user, slug=normalize_owner_slug(os_user), source="getuser")

    return IdentityInfo(raw="user", slug="user", source="fallback")


def resolve_owner(
    override: str | None = None,
    *,
    config_home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve and return the normalized owner slug."""
    return resolve_identity(override, config_home=config_home, env=env).slug


def default_container_name(
    owner: str | None = None,
    *,
    config_home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the canonical default container name `mindie-<owner_slug>`."""
    slug = resolve_owner(owner, config_home=config_home, env=env)
    return f"mindie-{slug}"
