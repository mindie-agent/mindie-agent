# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Pytest fixtures & opt-in gating for permanent cross-generation live patrol tests.

[Invariants]
- Live patrol tests (`live_host` / `live_npu`) under `tests/live_patrol/` auto-skip unless
  `--run-live` is passed OR `MINDIE_LIVE_PATROL=1` is set in the environment, keeping default
  offline `pytest -q` 100% green, fast (<1s), and side-effect-free while still running pure
  offline `@pytest.mark.tier0` patrol runner unit tests.
- Reads target aliases and paths strictly from `MINDIE_PATROL_*` env vars and reads
  `~/.mindie/endpoints.json` strictly read-only; never mutates user host configs.
- Guarantees remote `/tmp/mindie-qa-*` and local temp cleanup in `finally:` teardown.
[Timeouts & Locks] Bounded per-case timeouts delegated to `scripts/patrol/run_live_patrol.py`.
[Side-Effect Policy] Zero host or remote side effects when skipped; isolated temp dir only when live.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER_PATH = _REPO_ROOT / "scripts" / "patrol" / "run_live_patrol.py"
_ORIG_ENV: dict[str, str] = dict(os.environ)
_ORIG_HOME: Path = Path.home()

ALL_HOST_IDS: tuple[str, ...] = ("codex", "dsh", "cc", "oc", "kimi", "omp", "agy", "wb")
HEADLESS_HOST_IDS: tuple[str, ...] = ("codex", "dsh", "cc", "oc", "kimi", "omp")
DEFAULT_HOST_IDS: tuple[str, ...] = ("codex", "dsh")
_ALL_HOST_ID_SET: frozenset[str] = frozenset(ALL_HOST_IDS)


def _ensure_repo_root_on_sys_path() -> None:
    repo_root_str = str(_REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


def load_patrol_module(name: str) -> ModuleType:
    """Import `scripts.patrol.<name>` with `_REPO_ROOT` ensured on `sys.path`."""
    clean = name.strip()
    if clean.startswith("scripts.patrol."):
        clean = clean.removeprefix("scripts.patrol.")
    if not clean or not all(part.isidentifier() for part in clean.split(".")):
        raise ValueError(f"Invalid patrol module name: {name!r}")
    _ensure_repo_root_on_sys_path()
    return importlib.import_module(f"scripts.patrol.{clean}")


def load_patrol_runner() -> ModuleType:
    """Load `scripts/patrol/run_live_patrol.py` without requiring a scripts package __init__."""
    mod_name = "mindie_live_patrol_runner"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    _ensure_repo_root_on_sys_path()
    spec = importlib.util.spec_from_file_location(mod_name, _RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load patrol runner from {_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def resolve_patrol_groups(raw_groups: str | None) -> tuple[str, ...]:
    """Parse `MINDIE_PATROL_GROUPS` for all 8 hosts plus `all`/`headless` aliases."""
    if raw_groups is None or not raw_groups.strip():
        return DEFAULT_HOST_IDS
    resolved: list[str] = []
    seen: set[str] = set()
    for raw_token in raw_groups.split(","):
        token = raw_token.strip().lower()
        if not token:
            continue
        if token == "all":
            candidates: tuple[str, ...] = ALL_HOST_IDS
        elif token == "headless":
            candidates = HEADLESS_HOST_IDS
        elif token in _ALL_HOST_ID_SET:
            candidates = (token,)
        else:
            continue
        for host_id in candidates:
            if host_id not in seen:
                seen.add(host_id)
                resolved.append(host_id)
    return tuple(resolved) if resolved else DEFAULT_HOST_IDS


@dataclass(frozen=True, slots=True)
class PatrolSettings:
    """Resolved environment-driven configuration for live patrol pytest runs."""

    target_tag: str
    groups: tuple[str, ...]
    host_alias: str
    container_alias: str | None
    dsh_host_alias: str | None
    dsh_container_alias: str | None
    secondary_probe_host: str | None
    venv_python: Path | None
    corpora_root: Path | None
    endpoints_source: Path
    machines_source: Path


def _live_patrol_enabled(config: pytest.Config) -> bool:
    if bool(config.getoption("--run-live", default=False)):
        return True
    return _ORIG_ENV.get("MINDIE_LIVE_PATROL", "").strip() == "1"


def pytest_addoption(parser: pytest.Parser) -> None:
    with contextlib.suppress(ValueError):
        parser.addoption(
            "--run-live",
            action="store_true",
            default=False,
            help="Enable real-host & live Ascend NPU patrol tests under tests/live_patrol/.",
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _live_patrol_enabled(config):
        return
    skip_marker = pytest.mark.skip(
        reason="Live patrol skipped by default; pass --run-live or set MINDIE_LIVE_PATROL=1."
    )
    patrol_dir = Path(__file__).resolve().parent
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if patrol_dir in item_path.parents or item_path.parent == patrol_dir:
            if (
                item.get_closest_marker("tier0") is not None
                and item.get_closest_marker("live_host") is None
                and item.get_closest_marker("live_npu") is None
            ):
                continue
            item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def patrol_runner() -> ModuleType:
    """Return the loaded `scripts/patrol/run_live_patrol.py` module."""
    return load_patrol_runner()


@pytest.fixture(scope="session")
def patrol_settings() -> PatrolSettings:
    """Resolve live patrol targets from `MINDIE_PATROL_*` environment variables."""
    groups = resolve_patrol_groups(_ORIG_ENV.get("MINDIE_PATROL_GROUPS"))
    venv_raw = _ORIG_ENV.get("MINDIE_PATROL_VENV", "").strip()
    venv_py: Path | None = None
    if venv_raw:
        candidate = Path(venv_raw)
        if candidate.is_dir():
            venv_py = candidate / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        else:
            venv_py = candidate
    corpora_raw = _ORIG_ENV.get("MINDIE_PATROL_CORPORA", "").strip()
    corpora_path = Path(corpora_raw) if corpora_raw else None
    ctr_raw = _ORIG_ENV.get("MINDIE_PATROL_CONTAINER", "").strip() or None
    dsh_host_raw = _ORIG_ENV.get("MINDIE_PATROL_DSH_HOST", "").strip() or None
    dsh_ctr_raw = _ORIG_ENV.get("MINDIE_PATROL_DSH_CONTAINER", "").strip() or None
    sec_host_raw = _ORIG_ENV.get("MINDIE_PATROL_SECONDARY_HOST", "").strip() or None
    return PatrolSettings(
        target_tag=_ORIG_ENV.get("MINDIE_PATROL_TAG", "HEAD").strip() or "HEAD",
        groups=groups,
        host_alias=_ORIG_ENV.get("MINDIE_PATROL_HOST", "ascend-a3-host").strip() or "ascend-a3-host",
        container_alias=ctr_raw,
        dsh_host_alias=dsh_host_raw,
        dsh_container_alias=dsh_ctr_raw,
        secondary_probe_host=sec_host_raw,
        venv_python=venv_py,
        corpora_root=corpora_path,
        endpoints_source=_ORIG_HOME / ".mindie" / "endpoints.json",
        machines_source=_ORIG_HOME / ".mindie" / "machines.json",
    )


@pytest.fixture(scope="session")
def patrol_env(
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
) -> Iterator[object]:
    """Provision an isolated wheel venv + offline corpora + host configs with guaranteed cleanup."""
    cfg = patrol_runner.PatrolConfig(
        target_tag=patrol_settings.target_tag,
        groups=patrol_settings.groups,
        suite="all",
        remote_host=patrol_settings.host_alias,
        remote_container=patrol_settings.container_alias,
        dsh_remote_host=patrol_settings.dsh_host_alias,
        dsh_remote_container=patrol_settings.dsh_container_alias,
        secondary_probe_host=patrol_settings.secondary_probe_host,
        repo_root=_REPO_ROOT,
        corpora_root=patrol_settings.corpora_root,
        reuse_venv_python=patrol_settings.venv_python,
        endpoints_source=patrol_settings.endpoints_source,
        machines_source=patrol_settings.machines_source,
    )
    env = patrol_runner.provision_environment(cfg)
    try:
        yield env
    finally:
        patrol_runner.cleanup_environment(env, keep_local_temp=False)
