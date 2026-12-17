# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Global test isolation & control-plane invariant guards (Wave 0 baseline)."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from mindie_agent.install._ssot_compiled import HOST_PROFILES

DEFAULT_TIER_TIMEOUT_S: dict[str, float] = {
    "live_npu": 120.0,
    "live_host": 120.0,
    "archive_integration": 90.0,
    "subgraph_guards": 45.0,
    "perf_heavy": 60.0,
    "tier0": 15.0,
    "default": 30.0,
}
_CASE_TIMEOUT_ENV = pytest.StashKey[str]()
_HOST_CONFIG_ENV_KEYS = frozenset(
    key for profile in HOST_PROFILES.values() for key in profile["config_env_vars"]
)
_ISOLATED_ENV_PREFIXES = ("XDG_", "MINDIE_", "REMOTE_DEV_")
_PBT_CONTROL_KEYS = frozenset({"MINDIE_PBT_SEED", "MINDIE_PBT_EXAMPLES"})
ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "MINDIE_CONFIG_HOME",
    "MINDIE_DATA_HOME",
    "MINDIE_DIAGNOSTICS_ROOT",
    "REMOTE_DEV_AUTH_DIR",
    "UV_CACHE_DIR",
    "TMPDIR",
)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("mindie-timeout", "per-case performance regression timeout guard")
    group.addoption(
        "--case-timeout",
        action="store",
        type=float,
        default=None,
        help="Override default per-case wall-clock timeout in seconds (0 disables).",
    )
    group.addoption(
        "--no-case-timeout",
        action="store_true",
        default=False,
        help="Disable per-case wall-clock timeout enforcement.",
    )
    # xdist workers parse options before nested conftests are discovered for tests/.
    group = parser.getgroup("perf-regression")
    group.addoption("--perf-events", type=Path, help="Write structured per-test performance events.")
    group.addoption("--strict-cli-budget", action="store_true", default=True,
                    help="Enforce the 150 ms CLI gates (always enabled).")
    group = parser.getgroup("sharding")
    group.addoption(
        "--shard-index", action="store", type=int, default=0,
        help="0-based shard index for deterministic CI sharding (default: 0)",
    )
    group.addoption(
        "--num-shards", action="store", type=int, default=1,
        help="Total number of deterministic CI shards (default: 1)",
    )
    camp = parser.getgroup("campaign")
    camp.addoption(
        "--campaign-manifest", action="append", default=[],
        help="Path(s) to mindie-bench-campaign/1 JSON manifest(s) to reconcile",
    )
    camp.addoption(
        "--campaign-dir", action="append", default=[],
        help="Directory(ies) recursively searched for campaign_manifest.json / *.campaign.json",
    )
    camp.addoption(
        "--campaign-sku", action="store", default=None,
        help="Optional SKU filter for dynamically mounted campaigns",
    )
    camp.addoption(
        "--campaign-cann-version", action="store", default=None,
        help="Optional CANN version filter for dynamically mounted campaigns",
    )
    camp.addoption(
        "--campaign-va-commit", action="store", default=None,
        help="Optional vllm-ascend commit prefix filter for dynamically mounted campaigns",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_CASE_TIMEOUT_ENV] = os.environ.get("MINDIE_PYTEST_CASE_TIMEOUT", "").strip()


def resolve_case_timeout_seconds(item: pytest.Item) -> float | None:
    """Resolve the active wall-clock timeout budget for one pytest item."""
    if item.config.getoption("--no-case-timeout", default=False):
        return None
    cli_val = item.config.getoption("--case-timeout", default=None)
    env_raw = item.config.stash[_CASE_TIMEOUT_ENV]
    if cli_val == 0 or (cli_val is None and env_raw == "0"):
        return None
    mark = item.get_closest_marker("case_timeout")
    if mark is not None:
        budget = float(mark.kwargs["seconds"] if "seconds" in mark.kwargs else mark.args[0])
        return budget if budget > 0 else None
    if cli_val is not None:
        return float(cli_val) if cli_val > 0 else None
    if env_raw:
        env_val = float(env_raw)
        return env_val if env_val > 0 else None
    for marker_name in ("live_npu", "live_host", "archive_integration"):
        if item.get_closest_marker(marker_name) is not None:
            return DEFAULT_TIER_TIMEOUT_S[marker_name]
    rel = item.nodeid.replace("\\", "/")
    if rel.startswith("tests/subgraph_guards/"):
        return DEFAULT_TIER_TIMEOUT_S["subgraph_guards"]
    if rel.startswith(("tests/perf/test_l3_", "tests/perf/test_l4_")):
        return DEFAULT_TIER_TIMEOUT_S["perf_heavy"]
    if (
        item.get_closest_marker("tier0") is not None
        or rel.startswith(("tests/perf/test_l0_", "tests/core/"))
    ):
        return DEFAULT_TIER_TIMEOUT_S["tier0"]
    return DEFAULT_TIER_TIMEOUT_S["default"]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Fail fast when a single test case exceeds its wall-clock budget (perf regression guard)."""
    budget = resolve_case_timeout_seconds(item)
    if (
        budget is None
        or sys.platform == "win32"
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return
    started = time.monotonic()

    def _on_timeout(_signum: int, _frame: object) -> None:
        elapsed = time.monotonic() - started
        raise TimeoutError(
            f"PERF_TIMEOUT_REGRESSION: {item.nodeid} exceeded {budget:.2f}s case timeout "
            f"budget (elapsed={elapsed:.2f}s). Add @pytest.mark.case_timeout(N) only if "
            f"justified, or fix the performance regression."
        )

    previous_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)

@pytest.fixture(autouse=True)
def _guard_no_torch_npu(request: pytest.FixtureRequest) -> Iterator[None]:
    """用例后置守卫 2：非 live_npu 控制面测试严禁真实导入 torch_npu（在 monkeypatch 回滚后检查）。"""
    yield
    if "live_npu" not in request.keywords:
        assert "torch_npu" not in sys.modules, "Control-plane test must never import torch_npu!"


@pytest.fixture(autouse=True)
def isolate_host_environment(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """隔离所有宿主机用户配置、缓存与临时目录，防止测试污染宿主机或相互串味。"""
    iso_root = tmp_path_factory.mktemp("iso_env")
    home = iso_root / "home"
    appdata = iso_root / "appdata"
    localappdata = iso_root / "localappdata"
    xdg_cfg = iso_root / "xdg_config"
    xdg_data = iso_root / "xdg_data"
    xdg_cache = iso_root / "xdg_cache"
    mindie_cfg = home / ".mindie"
    mindie_data = xdg_data / "mindie-agent"
    mindie_diag = mindie_data / "diagnostics"
    remote_auth = mindie_cfg / "ssh"
    uv_cache = mindie_data / "uv-cache"
    case_tmp = iso_root / "case_tmp"

    for d in (home, appdata, localappdata, xdg_cfg, xdg_data, xdg_cache, case_tmp):
        d.mkdir(parents=True, exist_ok=True)
    # 注意：故意不预创建 mindie_cfg / mindie_data / mindie_diag，以验证 doctor/create=False 零副作用

    env_map = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "APPDATA": str(appdata),
        "LOCALAPPDATA": str(localappdata),
        "XDG_CONFIG_HOME": str(xdg_cfg),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_CACHE_HOME": str(xdg_cache),
        "MINDIE_CONFIG_HOME": str(mindie_cfg),
        "MINDIE_DATA_HOME": str(mindie_data),
        "MINDIE_DIAGNOSTICS_ROOT": str(mindie_diag),
        "REMOTE_DEV_AUTH_DIR": str(remote_auth),
        "UV_CACHE_DIR": str(uv_cache),
        "TMPDIR": str(case_tmp),
        "TEMP": str(case_tmp),
        "TMP": str(case_tmp),
        "MINDIE_DISABLE_FSYNC": "1",
    }
    property_test = request.node.path.is_relative_to(Path(__file__).parent / "property")
    live_test = any(request.node.get_closest_marker(mark) is not None for mark in ("live_npu", "live_host"))
    if live_test:
        env_map["TORCHINDUCTOR_CACHE_DIR"] = str(xdg_cache / "torchinductor")
        env_map["TRITON_CACHE_DIR"] = str(xdg_cache / "triton")
    for key in tuple(os.environ):
        if (property_test and key in _PBT_CONTROL_KEYS) or (live_test and key.startswith("MINDIE_LIVE_")):
            continue
        if key in _HOST_CONFIG_ENV_KEYS or key == "SSH_CONFIG_FILE" or key.startswith(_ISOLATED_ENV_PREFIXES):
            monkeypatch.delenv(key)
    for k, v in env_map.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(tempfile, "tempdir", None)

    yield iso_root

    # 用例后置守卫 1：$TMPDIR 零手动临时文件残留（P8）
    leaked = list(case_tmp.iterdir())
    assert not leaked, f"Leaked files in isolated TMPDIR after test: {[p.name for p in leaked]}"
