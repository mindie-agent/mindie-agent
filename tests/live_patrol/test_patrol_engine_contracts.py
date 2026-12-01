# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline Tier 0 TRUE-RED contract tests for the modular v0.2.0 Patrol Engine (`scripts/patrol/`).

[Role] Lock every architectural contract of the modular patrol engine (`core`, `drivers`,
`cases_minimal`, `cases_system`, `cases_chaos`, `fleet`, and `run_live_patrol` CLI) completely
offline: zero empty-shell oracles (BLOCKER-02), exact 58-case registry (30M+20S+8C), strict
4-wave scheduler ordering & per-host SSH cap, the shipped DSH plugin (W3-PATROL-001), all 8 host
drivers with locked backend routing & isolation, 3-client fleet orchestrator (strictly excluding
`home-mini`), and CLI `--list-cases` / 6-group `--dry-run` entrypoints.
[Invariants]
- Every test is marked `@pytest.mark.tier0` (<2s total, zero network, zero host config mutation).
- Zero `torch`/`torch_npu` imports, zero `$TMPDIR` leftovers, zero real IPv4/keys/secrets.
- `home-mini` appears ONLY in negative assertions confirming its complete absence from fleet.
[Timeouts & Locks] Pure in-memory / local tmp_path unit checks (<2s total).
[Side-Effect Policy] Strictly isolated to pytest `tmp_path` (with `finally:` cleanup for any
non-temp `.cache/mindie-qa-runs/` directory created by `CodexDriver.prepare_launch`).
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VALID_CONCURRENCY_CLASSES: tuple[str, ...] = (
    "parallel-safe",
    "npu-leased",
    "destructive-isolated",
    "host-exclusive",
)
_EMPTY_HAPPY_EVIDENCE: dict[str, Any] = {
    "rc": 0,
    "stdout": "All done cleanly!",
    "stderr": "",
    "mcp_tools": (),
    "artifacts": {},
    "sqlite_checks": {},
    "process_checks": {},
    "privacy_checks": {},
    "extra": {},
}
_EXPECTED_8_HOSTS: frozenset[str] = frozenset(
    {"codex", "dsh", "cc", "oc", "kimi", "omp", "agy", "wb"}
)
_EXPECTED_6_HEADLESS_GROUPS: frozenset[str] = frozenset(
    {"codex", "dsh", "cc", "oc", "kimi", "omp"}
)
_EXPECTED_58_CASE_IDS: tuple[str, ...] = (
    *(f"M{i:02d}" for i in range(1, 31)),
    *(f"S{i:02d}" for i in range(1, 21)),
    *(f"C{i:02d}" for i in range(1, 9)),
)


def _import_patrol(submod: str) -> ModuleType:
    """Import `scripts.patrol.<submod>` with `_REPO_ROOT` guaranteed on `sys.path`."""
    repo_str = str(_REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return importlib.import_module(f"scripts.patrol.{submod}")


def _make_launch_dirs(tmp_path: Path, host_id: str) -> tuple[Path, Path, Path, Path]:
    work_dir = tmp_path / f"launch_{host_id}"
    cfg_home = work_dir / "cfg"
    data_home = work_dir / "data"
    venv_python = work_dir / "venv" / "bin" / "python"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_home.mkdir(parents=True, exist_ok=True)
    data_home.mkdir(parents=True, exist_ok=True)
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    return work_dir, venv_python, cfg_home, data_home


def _collect_strings_recursive(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        out.add(obj)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _collect_strings_recursive(k, out)
            _collect_strings_recursive(v, out)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_strings_recursive(item, out)


# ---------------------------------------------------------------------------
# 1. Zero Empty-Shell Oracles (BLOCKER-02)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_case_spec_rejects_missing_or_non_callable_oracle_fn() -> None:
    """BLOCKER-02: `CaseSpec` MUST reject `oracle_fn=None` or any non-callable `oracle_fn`."""
    core = _import_patrol("core")
    cases_minimal = _import_patrol("cases_minimal")
    registry = cases_minimal.MINIMAL_CASE_REGISTRY
    sample_spec = next(iter(registry.values())) if isinstance(registry, Mapping) else registry[0]

    for bad_oracle in (None, "not-callable", 12345):
        with pytest.raises((TypeError, ValueError)):
            if dataclasses.is_dataclass(sample_spec):
                dataclasses.replace(sample_spec, oracle_fn=bad_oracle)
            else:
                core.CaseSpec(
                    case_id="X01",
                    suite="minimal",
                    domain="mcp",
                    title="invalid oracle",
                    srs_ids=("SRS-TEST-01",),
                    concurrency_class="parallel-safe",
                    timeout_s=10.0,
                    runner_fn=lambda *_a, **_kw: None,
                    oracle_fn=bad_oracle,
                )


@pytest.mark.tier0
def test_oracle_verdict_rejects_vacuous_and_contradictory_pass() -> None:
    """BLOCKER-02: `OracleVerdict` rejects vacuous pass and pass with non-empty `checks_failed`."""
    core = _import_patrol("core")

    with pytest.raises((TypeError, ValueError)):
        core.OracleVerdict(passed=True, checks_passed=(), checks_failed=())

    with pytest.raises((TypeError, ValueError)):
        core.OracleVerdict(
            passed=True,
            checks_passed=("artifact_present",),
            checks_failed=("sqlite_row_missing",),
        )

    valid_pass = core.OracleVerdict(
        passed=True,
        checks_passed=("artifact_present",),
        checks_failed=(),
    )
    assert valid_pass.passed is True

    valid_fail = core.OracleVerdict(
        passed=False,
        checks_passed=(),
        checks_failed=("artifact_missing",),
    )
    assert valid_fail.passed is False


@pytest.mark.tier0
def test_all_20_system_case_oracles_reject_happy_text_empty_evidence() -> None:
    """BLOCKER-02: Every S01..S20 oracle MUST fail on rc=0 + happy prose with zero real evidence."""
    core = _import_patrol("core")
    cases_system = _import_patrol("cases_system")
    expected_ids = tuple(f"S{i:02d}" for i in range(1, 21))
    registry = cases_system.SYSTEM_CASE_REGISTRY
    assert set(registry.keys()) == set(expected_ids)

    for cid in expected_ids:
        spec = registry[cid]
        verdict = spec.oracle_fn(dict(_EMPTY_HAPPY_EVIDENCE))
        assert isinstance(verdict, core.OracleVerdict), f"{cid} did not return OracleVerdict"
        assert verdict.passed is False, f"{cid} vacuously passed on empty happy-text evidence!"
        assert len(verdict.checks_failed) > 0, f"{cid} returned empty checks_failed on failure!"


@pytest.mark.tier0
def test_run_system_case_rejects_happy_text_without_artifacts(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """BLOCKER-02: `run_system_case` MUST return FAIL on `(0, 'All done cleanly!', '', 10.0)` with 0 artifacts."""
    work_dir = tmp_path / "sys_empty_shell"
    cfg_dir = work_dir / "codex_cfg"
    data_dir = work_dir / "codex_data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    ws = patrol_runner.GroupWorkspace(
        group="codex",
        config_home=cfg_dir,
        data_home=data_dir,
        host_alias="a3-test-host",
        container_alias="a3-test-host/exp_ctr",
        remote_sandbox="/tmp/mindie-qa-unit-codex",
        remote_hq_dir="/tmp/mindie-qa-unit-codex/hq",
        codex_cli_prefix=(sys.executable, "-c", "print('All done cleanly!')"),
        dsh_cli_prefix=("dsh", "headless"),
    )
    env = patrol_runner.PatrolEnvironment(
        run_id="unit-empty-shell",
        work_dir=work_dir,
        target_tag="HEAD",
        target_commit="0" * 40,
        extracted_src=_REPO_ROOT,
        wheel_path=None,
        venv_python=Path("/fake/venv/bin/python"),
        venv_cli=Path("/fake/venv/bin/mindie-agent"),
        corpora_root=None,
        corpora_bundle=None,
        groups={"codex": ws},
        owns_work_dir=False,
    )

    for cid in ("S01", "S02", "S03", "S04", "S05", "S06"):
        result = patrol_runner.run_system_case(env, "codex", cid)
        assert result.status == "FAIL", (
            f"BLOCKER-02 violation: run_system_case({cid}) returned {result.status!r} on happy text with 0 artifacts!"
        )
        log = work_dir / "codex_logs" / f"{cid}.jsonl"
        assert log.read_text(encoding="utf-8").strip() == "All done cleanly!"


@pytest.mark.tier0
def test_all_8_chaos_case_oracles_reject_happy_text_empty_evidence() -> None:
    """BLOCKER-02: Every C01..C08 chaos oracle MUST fail on empty/happy-text-only evidence."""
    core = _import_patrol("core")
    cases_chaos = _import_patrol("cases_chaos")
    expected_ids = tuple(f"C{i:02d}" for i in range(1, 9))
    registry = cases_chaos.CHAOS_CASE_REGISTRY
    assert set(registry.keys()) == set(expected_ids)

    for cid in expected_ids:
        spec = registry[cid]
        verdict = spec.oracle_fn(dict(_EMPTY_HAPPY_EVIDENCE))
        assert isinstance(verdict, core.OracleVerdict), f"{cid} did not return OracleVerdict"
        assert verdict.passed is False, f"{cid} vacuously passed on empty happy-text evidence!"
        assert len(verdict.checks_failed) > 0, f"{cid} returned empty checks_failed on failure!"


# ---------------------------------------------------------------------------
# 2. Complete Case Registry (30 + 20 + 8 = 58 Cases) & Scheduler Waves
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_case_id_constants_cover_exact_58_cases() -> None:
    """Suite ID constants enumerate exact M01..M30 (30), S01..S20 (20), and C01..C08 (8)."""
    cases_minimal = _import_patrol("cases_minimal")
    cases_system = _import_patrol("cases_system")
    cases_chaos = _import_patrol("cases_chaos")

    expected_minimal = tuple(f"M{i:02d}" for i in range(1, 31))
    expected_system = tuple(f"S{i:02d}" for i in range(1, 21))
    expected_chaos = tuple(f"C{i:02d}" for i in range(1, 9))
    actual_minimal = cases_minimal.MINIMAL_CASE_IDS
    actual_system = cases_system.SYSTEM_CASE_IDS
    actual_chaos = cases_chaos.CHAOS_CASE_IDS
    assert actual_minimal == expected_minimal
    assert actual_system == expected_system
    assert actual_chaos == expected_chaos


@pytest.mark.tier0
def test_build_case_registry_has_58_valid_unique_specs(
    patrol_runner: ModuleType,
) -> None:
    """`patrol_runner.build_case_registry()` yields exact 58 unique specs with valid metadata."""
    registry = patrol_runner.build_case_registry()
    specs = tuple(registry.values()) if isinstance(registry, Mapping) else tuple(registry)
    assert len(specs) == 58

    seen_ids: list[str] = []
    for spec in specs:
        cid = getattr(spec, "case_id", getattr(spec, "id", None))
        assert isinstance(cid, str) and cid, f"Spec missing string case_id: {spec!r}"
        seen_ids.append(cid)
        assert callable(spec.runner_fn), f"{cid}: runner_fn must be callable"
        assert callable(spec.oracle_fn), f"{cid}: oracle_fn must be callable"
        assert spec.srs_ids and all(isinstance(s, str) and s.strip() for s in spec.srs_ids), (
            f"{cid}: srs_ids must be non-empty strings"
        )
        assert spec.concurrency_class in _VALID_CONCURRENCY_CLASSES, (
            f"{cid}: invalid concurrency_class {spec.concurrency_class!r}"
        )
        assert isinstance(spec.timeout_s, (int, float)) and spec.timeout_s > 0, (
            f"{cid}: timeout_s must be > 0, got {spec.timeout_s!r}"
        )

    assert len(set(seen_ids)) == 58
    assert set(seen_ids) == set(_EXPECTED_58_CASE_IDS)


@pytest.mark.tier0
def test_patrol_scheduler_orders_four_waves_and_caps_per_host_ssh(
    patrol_runner: ModuleType,
) -> None:
    """`PatrolScheduler.schedule_plan` orders 4 waves strictly and caps per-Ascend-host SSH <= 3."""
    core = _import_patrol("core")
    registry = patrol_runner.build_case_registry()
    specs = list(registry.values()) if isinstance(registry, Mapping) else list(registry)
    # Reverse input order to verify scheduler actually sorts into canonical waves.
    specs_reversed = list(reversed(specs))

    scheduler = core.PatrolScheduler()
    plan = scheduler.schedule_plan(specs_reversed)

    if hasattr(plan, "waves"):
        waves = plan.waves
    elif isinstance(plan, Mapping) and "waves" in plan:
        waves = plan["waves"]
    else:
        waves = plan

    rank_map = {name: idx for idx, name in enumerate(_VALID_CONCURRENCY_CLASSES)}
    seen_wave_classes: list[str] = []
    scheduled_ids: list[str] = []

    for wave in waves:
        if hasattr(wave, "cases"):
            wave_cases = tuple(wave.cases)
        elif hasattr(wave, "specs"):
            wave_cases = tuple(wave.specs)
        elif isinstance(wave, tuple) and len(wave) == 2 and isinstance(wave[0], str):
            wave_cases = tuple(wave[1])
        elif isinstance(wave, Mapping) and "cases" in wave:
            wave_cases = tuple(wave["cases"])
        else:
            wave_cases = tuple(wave)

        if not wave_cases:
            continue

        if hasattr(wave, "concurrency_class"):
            wave_cls = str(wave.concurrency_class)
        elif isinstance(wave, tuple) and len(wave) == 2 and isinstance(wave[0], str):
            wave_cls = wave[0]
        elif isinstance(wave, Mapping) and "concurrency_class" in wave:
            wave_cls = str(wave["concurrency_class"])
        else:
            wave_cls = str(wave_cases[0].concurrency_class)

        assert wave_cls in rank_map
        seen_wave_classes.append(wave_cls)
        for item in wave_cases:
            assert item.concurrency_class == wave_cls
            scheduled_ids.append(getattr(item, "case_id", getattr(item, "id", "")))

    assert len(scheduled_ids) == 58 and set(scheduled_ids) == set(_EXPECTED_58_CASE_IDS)
    wave_ranks = [rank_map[c] for c in seen_wave_classes]
    assert wave_ranks == sorted(wave_ranks), f"Waves out of order: {seen_wave_classes}"
    assert len(set(wave_ranks)) == len(wave_ranks), f"Duplicate wave classes: {seen_wave_classes}"
    # Every concurrency class present in the 58 cases follows strict canonical order.
    present_classes = {s.concurrency_class for s in specs}
    expected_wave_seq = [c for c in _VALID_CONCURRENCY_CLASSES if c in present_classes]
    assert seen_wave_classes == expected_wave_seq

    ssh_cap: int | None = None
    for obj in (plan, scheduler, core):
        for attr in (
            "per_host_ssh_cap",
            "max_ssh_per_host",
            "ssh_cap_per_host",
            "max_per_host_ssh",
            "DEFAULT_PER_HOST_SSH_CAP",
            "DEFAULT_MAX_SSH_PER_HOST",
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                ssh_cap = val
                break
        if ssh_cap is not None:
            break
    assert ssh_cap is not None and 1 <= ssh_cap <= 3, (
        f"PatrolScheduler must default per-Ascend-host SSH cap to 1..3, got {ssh_cap!r}"
    )


# ---------------------------------------------------------------------------
# 3. Zero DSH Stand-In (W3-PATROL-001 Lock)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_dsh_driver_mounts_shipped_index_mjs_disables_account_and_strips_all_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DshDriver mounts real shipped `plugins/generated/dsh/index.mjs`, disables account, strips proxy."""
    drivers = _import_patrol("drivers")
    monkeypatch.setenv("MINDIE_QA_LLM_API_KEY", "sk-dsv41-synthetic-dsh")
    monkeypatch.setenv("MINDIE_QA_LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("MINDIE_QA_LLM_MODEL", "deepseek-reasoner")

    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("dsh")
    assert isinstance(driver, drivers.DshDriver)

    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "dsh")
    plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="dsh contract smoke prompt",
        corpora_root=None,
    )

    assert plan.env_overrides.get("DEEPSEEK_API_KEY") == "sk-dsv41-synthetic-dsh"
    assert "ALL_PROXY" in plan.env_removals
    assert "all_proxy" in plan.env_removals
    assert "--patch" in plan.argv

    patch_path = Path(plan.argv[plan.argv.index("--patch") + 1])
    assert patch_path.is_file(), f"DshDriver did not write cordis patch file at {patch_path}"
    patch_text = patch_path.read_text(encoding="utf-8")
    assert re.search(
        r"name:\s*['\"]?file://[^\s'\"]*/plugins/generated/dsh/index\.mjs['\"]?",
        patch_text,
    ), f"cordis.patch.yml must mount shipped plugins/generated/dsh/index.mjs URI:\n{patch_text}"

    # Verify YAML structure disables llm-deepseek-account.
    sanitized_yaml = re.sub(r"!!js\s+>-?\n(?:\s+.*\n)*", "''\n", patch_text)
    entries = yaml.safe_load(sanitized_yaml)
    assert isinstance(entries, list)
    disabled_ids = {
        str(item.get("id"))
        for item in entries
        if isinstance(item, Mapping) and item.get("disabled") is True
    }
    assert "llm-deepseek-account" in disabled_ids, (
        f"DshDriver cordis.patch.yml must disable 'llm-deepseek-account'; disabled={disabled_ids}"
    )


# ---------------------------------------------------------------------------
# 4. All 8 Hosts in DriverRegistry & Locked Backend Model Routing & Isolation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_driver_registry_registers_exact_8_hosts() -> None:
    """`drivers.DEFAULT_DRIVER_REGISTRY` registers exact 8 hosts with canonical driver classes."""
    drivers = _import_patrol("drivers")
    reg = drivers.DEFAULT_DRIVER_REGISTRY
    assert isinstance(reg, drivers.DriverRegistry)

    if hasattr(reg, "host_ids"):
        registered = set(reg.host_ids)
    elif hasattr(reg, "keys"):
        registered = set(reg.keys())
    else:
        registered = set(reg)
    assert registered == _EXPECTED_8_HOSTS

    expected_types = {
        "codex": drivers.CodexDriver,
        "dsh": drivers.DshDriver,
        "cc": drivers.ClaudeCodeDriver,
        "oc": drivers.OpencodeDriver,
        "kimi": drivers.KimiDriver,
        "omp": drivers.OmpDriver,
        "agy": drivers.GuiManualCheckAdapter,
        "wb": drivers.GuiManualCheckAdapter,
    }
    for host_id, expected_cls in expected_types.items():
        driver = reg.get(host_id)
        assert isinstance(driver, expected_cls), (
            f"Host {host_id!r} expected {expected_cls.__name__}, got {type(driver).__name__}"
        )


@pytest.mark.tier0
def test_codex_driver_magpie_lock_and_non_temp_codex_home(
    tmp_path: Path,
) -> None:
    """CodexDriver enforces Magpie model lock and places `CODEX_HOME` under `.cache/mindie-qa-runs/`."""
    drivers = _import_patrol("drivers")
    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("codex")
    assert isinstance(driver, drivers.CodexDriver)

    assert driver.model_config["model"] == "home/codex/gpt-6.2-sol"
    assert driver.model_config["reasoning_effort"] == "xhigh"
    assert driver.model_config["service_tier"] == "priority"

    for forbidden_path in (
        Path("/tmp/bad-codex"),
        Path("/private/tmp/bad-codex"),
        Path("/var/folders/xx/yy/T/bad"),
    ):
        with pytest.raises(ValueError):
            drivers.ensure_non_temp_codex_home(forbidden_path)

    core = _import_patrol("core")
    effective_repo = _REPO_ROOT if not core.is_temp_path(_REPO_ROOT) else Path("/var/mindie-patrol-repo")
    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "codex")
    codex_home: Path | None = None
    try:
        plan = driver.prepare_launch(
            work_dir=work_dir,
            venv_python=venv_python,
            config_home=cfg_home,
            data_home=data_home,
            repo_root=effective_repo,
            prompt="codex contract smoke prompt",
            corpora_root=None,
        )
        assert "CODEX_HOME" in plan.env_overrides
        codex_home = Path(plan.env_overrides["CODEX_HOME"])
        posix = codex_home.as_posix()
        assert not posix.startswith(("/tmp/", "/private/tmp/")), f"CODEX_HOME in /tmp: {posix}"
        assert "/var/folders/" not in posix and "/T/" not in posix, f"CODEX_HOME in temp: {posix}"
        assert ".cache/mindie-qa-runs/" in posix, (
            f"CODEX_HOME must live under .cache/mindie-qa-runs/, got {posix}"
        )
        drivers.ensure_non_temp_codex_home(codex_home)
    finally:
        if codex_home is not None and codex_home.exists() and codex_home.is_relative_to(_REPO_ROOT / ".cache"):
            shutil.rmtree(codex_home, ignore_errors=True)
            for parent in (_REPO_ROOT / ".cache" / "mindie-qa-runs", _REPO_ROOT / ".cache"):
                if parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()


@pytest.mark.tier0
def test_kimi_driver_uses_kimi_api_and_isolates_both_homes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KimiDriver routes strictly to Kimi API (never DeepSeek), sets KIMI_CODE_HOME + KIMI_HOME & --mcp-config-file."""
    drivers = _import_patrol("drivers")
    # Default Kimi endpoint & model MUST follow Swarm 4 live-verified Kimi For Coding API.
    monkeypatch.delenv("MINDIE_QA_KIMI_BASE_URL", raising=False)
    monkeypatch.delenv("MINDIE_QA_KIMI_MODEL", raising=False)
    assert drivers.KIMI_DEFAULT_BASE_URL == "https://api.kimi.com/coding/v1"
    assert drivers.KIMI_DEFAULT_MODEL == "kimi-for-coding"
    assert "api.moonshot." not in drivers.KIMI_DEFAULT_BASE_URL

    monkeypatch.setenv("MINDIE_QA_KIMI_API_KEY", "sk-kimi-synthetic-test")
    monkeypatch.setenv("MINDIE_QA_KIMI_BASE_URL", "https://api.kimi.com/coding/v1")
    monkeypatch.setenv("MINDIE_QA_KIMI_MODEL", "k3.1-pro")
    monkeypatch.setenv("MINDIE_QA_LLM_BASE_URL", "https://api.deepseek.com/v1")

    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("kimi")
    assert isinstance(driver, drivers.KimiDriver)

    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "kimi")
    plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="kimi contract smoke prompt",
        corpora_root=None,
    )

    assert "KIMI_CODE_HOME" in plan.env_overrides
    assert "KIMI_HOME" in plan.env_overrides
    assert Path(plan.env_overrides["KIMI_CODE_HOME"]).is_relative_to(work_dir)
    assert Path(plan.env_overrides["KIMI_HOME"]).is_relative_to(work_dir)
    # Kimi CLI 2.x reads <KIMI_CODE_HOME>/mcp.json directly (dropped --mcp-config-file)
    # and forbids combining -p/--prompt with --auto/-y.
    assert "--mcp-config-file" not in plan.argv
    assert "--auto" not in plan.argv
    mcp_cfg = Path(plan.env_overrides["KIMI_CODE_HOME"]) / "mcp.json"
    assert mcp_cfg.is_file()
    json.loads(mcp_cfg.read_text(encoding="utf-8"))

    # Never touch user ~/.kimi/installed.json.
    assert not (Path(os.environ["HOME"]) / ".kimi" / "installed.json").exists()

    # Backend MUST be Kimi For Coding API and NEVER api.deepseek.com or api.moonshot.*.
    config_blobs = [
        json.dumps(dict(plan.env_overrides)),
        " ".join(plan.argv),
        json.dumps(dict(driver.model_config)),
    ]
    for cfg_file in work_dir.rglob("*"):
        if cfg_file.is_file() and cfg_file.suffix in (".json", ".toml", ".yml", ".yaml"):
            config_blobs.append(cfg_file.read_text(encoding="utf-8", errors="replace"))
    combined = "\n".join(config_blobs)
    assert "api.deepseek.com" not in combined
    assert "api.moonshot." not in combined
    assert "sk-kimi-synthetic-test" in combined
    assert "https://api.kimi.com/coding/v1" in combined
    assert "k3.1-pro" in combined


@pytest.mark.tier0
def test_claude_code_driver_deepseek_anthropic_compat_and_bare_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ClaudeCodeDriver routes to DeepSeek Anthropic-compat endpoint with bare JSON flags & isolated config."""
    drivers = _import_patrol("drivers")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("MINDIE_QA_LLM_ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv("MINDIE_QA_LLM_API_KEY", "sk-dsv41-cc-synthetic")

    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("cc")
    assert isinstance(driver, drivers.ClaudeCodeDriver)

    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "cc")
    plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="cc contract smoke prompt",
        corpora_root=None,
    )

    assert plan.env_overrides.get("ANTHROPIC_BASE_URL") == "https://api.deepseek.com/anthropic"
    assert (
        plan.env_overrides.get("ANTHROPIC_API_KEY") == "sk-dsv41-cc-synthetic"
        or plan.env_overrides.get("ANTHROPIC_AUTH_TOKEN") == "sk-dsv41-cc-synthetic"
    )
    assert "CLAUDE_CONFIG_DIR" in plan.env_overrides
    assert Path(plan.env_overrides["CLAUDE_CONFIG_DIR"]).is_relative_to(work_dir)

    argv = list(plan.argv)
    assert "--bare" in argv
    assert "-p" in argv
    assert "--output-format" in argv
    assert argv[argv.index("--output-format") + 1] == "json"
    assert "--strict-mcp-config" in argv


@pytest.mark.tier0
def test_opencode_driver_deepseek_openai_compat_and_dual_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpencodeDriver uses DeepSeek V4.1 OpenAI-compat flags and isolates OPENCODE_CONFIG_DIR + XDG_DATA_HOME."""
    drivers = _import_patrol("drivers")
    monkeypatch.setenv("MINDIE_QA_LLM_API_KEY", "sk-dsv41-oc-synthetic")
    monkeypatch.setenv("MINDIE_QA_LLM_BASE_URL", "https://api.deepseek.com/v1")

    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("oc")
    assert isinstance(driver, drivers.OpencodeDriver)

    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "oc")
    plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="oc contract smoke prompt",
        corpora_root=None,
    )

    argv = list(plan.argv)
    assert "--standalone" in argv
    assert "--auto" in argv
    assert "--archived" in argv
    assert "--format" in argv
    assert argv[argv.index("--format") + 1] == "json"

    assert "OPENCODE_CONFIG_DIR" in plan.env_overrides
    assert "XDG_DATA_HOME" in plan.env_overrides
    assert Path(plan.env_overrides["OPENCODE_CONFIG_DIR"]).is_relative_to(work_dir)
    assert Path(plan.env_overrides["XDG_DATA_HOME"]).is_relative_to(work_dir)

    combined = "\n".join(
        [
            json.dumps(dict(driver.model_config)),
            json.dumps(dict(plan.env_overrides)),
            *(
                p.read_text(encoding="utf-8", errors="replace")
                for p in work_dir.rglob("*")
                if p.is_file() and p.suffix in (".json", ".toml", ".yml", ".yaml")
            ),
        ]
    ).lower()
    assert "deepseek" in combined


@pytest.mark.tier0
def test_omp_driver_isolation_mcp_timeout_extra_flags_and_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OmpDriver isolates OMP_HOME, writes `.mcp.json` (timeout=660000), takes extra flags & enforces gates."""
    core = _import_patrol("core")
    drivers = _import_patrol("drivers")
    monkeypatch.setenv("MINDIE_QA_LLM_API_KEY", "sk-test-omp-synthetic")
    monkeypatch.setenv("MINDIE_QA_LLM_BASE_URL", "https://api.deepseek.com/v1")

    driver = drivers.DEFAULT_DRIVER_REGISTRY.get("omp")
    assert isinstance(driver, drivers.OmpDriver)

    work_dir, venv_python, cfg_home, data_home = _make_launch_dirs(tmp_path, "omp")
    plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="omp contract smoke prompt",
        corpora_root=None,
        extra_flags=("--print", "--no-color"),
    )

    assert "OMP_HOME" in plan.env_overrides
    assert "PI_CODING_AGENT_DIR" in plan.env_overrides
    omp_home = Path(plan.env_overrides["OMP_HOME"])
    assert omp_home.is_relative_to(work_dir)
    assert Path(plan.env_overrides["PI_CODING_AGENT_DIR"]).is_relative_to(work_dir)

    # Swarm 4 empirical omp 19.3.0 top-level flags (no `run`/`exec` subcommand).
    argv_list = list(plan.argv)
    assert len(argv_list) >= 2 and argv_list[1] not in ("run", "exec")
    assert ("-p" in argv_list) or ("--print" in argv_list)
    assert "--mode=json" in argv_list
    assert "--auto-approve" in argv_list
    assert "--approval-mode=yolo" in argv_list
    assert "--no-session" in argv_list
    assert "--no-lsp" in argv_list
    assert "--no-pty" in argv_list
    assert any(tok.startswith("--model=deepseek/") for tok in argv_list)
    assert "--print" in plan.argv and "--no-color" in plan.argv

    # Win11 BUN_INSTALL preservation when USERPROFILE is isolated.
    win_plan = driver.prepare_launch(
        work_dir=work_dir,
        venv_python=venv_python,
        config_home=cfg_home,
        data_home=data_home,
        repo_root=_REPO_ROOT,
        prompt="omp win11 bun_install check",
        corpora_root=None,
        env={
            "MINDIE_QA_LLM_API_KEY": "sk-test-omp-synthetic",
            "USERPROFILE": r"C:\Users\testuser",
        },
        platform="win32",
    )
    assert win_plan.env_overrides.get("BUN_INSTALL") == r"C:\Users\testuser\.bun"

    mcp_file = omp_home / ".mcp.json"
    (server_name, server), = json.loads(mcp_file.read_bytes())["mcpServers"].items()
    assert server_name == "mindie-agent"
    assert server["timeout"] == 660000
    assert server["command"] == str(venv_python)
    assert server["args"] == ["-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", "omp"]
    assert server["env"]["MINDIE_CONFIG_HOME"] == str(cfg_home)
    assert server["env"]["MINDIE_DATA_HOME"] == str(data_home)
    assert driver.model_config["provider"] == "deepseek"

    # verify_omp_gates rejects `workspace:*` in package.json.
    bad_ws = tmp_path / "omp_bad_workspace"
    bad_ws.mkdir()
    (bad_ws / "package.json").write_text(
        json.dumps({"name": "@mindie-agent/omp-plugin", "dependencies": {"mindie-host-js": "workspace:*"}}),
        encoding="utf-8",
    )
    (bad_ws / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"mindie-agent": {"command": "python3", "timeout": 660000}}}),
        encoding="utf-8",
    )
    v_ws = driver.verify_omp_gates(bad_ws)
    assert isinstance(v_ws, core.OracleVerdict)
    assert v_ws.passed is False and len(v_ws.checks_failed) > 0

    # verify_omp_gates rejects missing or wrong timeout != 660000 in .mcp.json.
    bad_timeout = tmp_path / "omp_bad_timeout"
    bad_timeout.mkdir()
    (bad_timeout / "package.json").write_text(
        json.dumps({"name": "@mindie-agent/omp-plugin", "dependencies": {"mindie-host-js": "0.2.0"}}),
        encoding="utf-8",
    )
    (bad_timeout / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"mindie-agent": {"command": "python3"}}}),
        encoding="utf-8",
    )
    v_to = driver.verify_omp_gates(bad_timeout)
    assert isinstance(v_to, core.OracleVerdict)
    assert v_to.passed is False and len(v_to.checks_failed) > 0

    # verify_omp_gates passes clean package.json + timeout: 660000.
    good_dir = tmp_path / "omp_good"
    good_dir.mkdir()
    (good_dir / "package.json").write_text(
        json.dumps({"name": "@mindie-agent/omp-plugin", "dependencies": {"mindie-host-js": "0.2.0"}}),
        encoding="utf-8",
    )
    (good_dir / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"mindie-agent": {"command": "python3", "timeout": 660000}}}),
        encoding="utf-8",
    )
    v_ok = driver.verify_omp_gates(good_dir)
    assert isinstance(v_ok, core.OracleVerdict)
    assert v_ok.passed is True and not v_ok.checks_failed


@pytest.mark.tier0
def test_gui_manual_check_adapter_l3_nonce_and_sha256_strict_ack() -> None:
    """GuiManualCheckAdapter (`agy` & `wb`) enforces L3 16-byte hex nonce + SHA-256 + strict ack."""
    core = _import_patrol("core")
    drivers = _import_patrol("drivers")

    for host_id in ("agy", "wb"):
        adapter = drivers.DEFAULT_DRIVER_REGISTRY.get(host_id)
        assert isinstance(adapter, drivers.GuiManualCheckAdapter)
        assert adapter.automation_layer == "L3"

        ch1 = adapter.generate_challenge()
        ch2 = adapter.generate_challenge()
        nonce = ch1.nonce
        assert isinstance(nonce, str) and len(nonce) == 32
        assert re.fullmatch(r"[0-9a-f]{32}", nonce) is not None
        assert ch1.nonce != ch2.nonce
        expected_sha = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
        assert ch1.expected_sha256 == expected_sha

        v_none = adapter.verify_nonce_ack(nonce, None, surface_precheck_ok=True)
        assert isinstance(v_none, core.OracleVerdict) and v_none.passed is False

        v_wrong = adapter.verify_nonce_ack(nonce, "wrong-nonce", surface_precheck_ok=True)
        assert isinstance(v_wrong, core.OracleVerdict) and v_wrong.passed is False

        v_no_precheck = adapter.verify_nonce_ack(nonce, nonce, surface_precheck_ok=False)
        assert isinstance(v_no_precheck, core.OracleVerdict) and v_no_precheck.passed is False

        v_ok = adapter.verify_nonce_ack(nonce, nonce, surface_precheck_ok=True)
        assert isinstance(v_ok, core.OracleVerdict) and v_ok.passed is True


# ---------------------------------------------------------------------------
# 5. 3-Client Fleet Orchestrator (`fleet.py`) — STRICTLY NO `home-mini`!
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_fleet_nodes_strictly_exclude_home_mini_and_enforce_concurrency_bounds() -> None:
    """Fleet registers exact 3 clients (`work-mini`, `4090`, `lenovo`) with zero `home-mini`."""
    fleet = _import_patrol("fleet")

    assert set(fleet.DEFAULT_FLEET_NODES.keys()) == {"work-mini", "4090", "lenovo"}
    assert "home-mini" not in fleet.DEFAULT_FLEET_NODES
    assert "home-mini" not in fleet.VALID_FLEET_ALIASES
    with pytest.raises((KeyError, ValueError)):
        fleet.get_fleet_node("home-mini")

    work_mini = fleet.get_fleet_node("work-mini")
    node_4090 = fleet.get_fleet_node("4090")
    node_lenovo = fleet.get_fleet_node("lenovo")
    assert 1 <= work_mini.max_headless_workers <= 2
    assert 6 <= node_4090.max_headless_workers <= 8
    assert 1 <= node_lenovo.max_headless_workers <= 2
    assert node_lenovo.preserve_clean_mindie_dir is True


@pytest.mark.tier0
def test_fleet_4090_wsl2_b64_transport_roundtrip() -> None:
    """Fleet `4090` node uses `ssh_wsl2_b64` (`Ubuntu-24.04`) with lossless base64 script roundtrip."""
    fleet = _import_patrol("fleet")
    node_4090 = fleet.get_fleet_node("4090")

    assert node_4090.transport == "ssh_wsl2_b64"
    assert node_4090.wsl_distro == "Ubuntu-24.04"

    tricky_script = (
        "set -euo pipefail\n"
        "VAR='single \"quoted\" $HOME $(uname -s)'\n"
        'printf "%s\\n" "$VAR" "line2"\n'
    )
    encoded = fleet.encode_wsl2_b64_payload(tricky_script)
    assert fleet.decode_wsl2_b64_payload(encoded) == tricky_script

    argv = list(fleet.build_fleet_ssh_argv(node_4090, tricky_script))
    assert argv[0] == "ssh"
    assert "-F" in argv
    assert "4090" in argv
    (payload,) = re.findall(
        r'^wsl -d Ubuntu-24\.04 -e bash -c "echo ([A-Za-z0-9+/=]+) \| base64 -d \| bash"$',
        argv[-1],
    )
    assert fleet.decode_wsl2_b64_payload(payload) == f"{fleet.WSL2_ENV_BOOTSTRAP}\n{tricky_script}"


@pytest.mark.tier0
def test_fleet_lenovo_win_ps_encoded_command_utf8_and_cjk() -> None:
    """Fleet `lenovo` node uses `ssh_win_ps_enc` with UTF-16LE `-EncodedCommand`, UTF-8 header & CJK."""
    fleet = _import_patrol("fleet")
    node_lenovo = fleet.get_fleet_node("lenovo")

    assert node_lenovo.transport == "ssh_win_ps_enc"
    cjk_script = 'Write-Output "昇腾 A3 测试 🚀"'
    argv = list(fleet.build_fleet_ssh_argv(node_lenovo, cjk_script))
    assert argv[0] == "ssh"
    assert "lenovo" in argv

    remote_args = argv[-1].split()
    assert remote_args[:-1] == [
        "powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-EncodedCommand",
    ]
    decoded = base64.b64decode(remote_args[-1], validate=True).decode("utf-16-le")
    assert decoded == f"{fleet.WIN_UTF8_HEADER}\n{fleet.WIN_ENV_BOOTSTRAP}\n{cjk_script}"


@pytest.mark.tier0
def test_fleet_merge_dashboard_schema_v2_and_zero_secret_leakage() -> None:
    """`merge_fleet_dashboard` emits `mindie-live-patrol/2` and redacts IPv4, PEM keys & API secrets."""
    synthetic_api_key = "sk-" + "secret123"

    fleet = _import_patrol("fleet")
    synthetic_pem = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "SYNTHETIC_PEM_BODY_NOT_A_REAL_KEY\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )
    node_reports: dict[str, dict[str, Any]] = {
        "work-mini": {
            "schema_version": "mindie-live-patrol/2",
            "node": "work-mini",
            "summary": {"passed": 58, "total": 58},
            "notes": f"host 198.51.100.99 leaked {synthetic_pem} api_key={synthetic_api_key}",
        },
        "4090": {
            "schema_version": "mindie-live-patrol/2",
            "node": "4090",
            "summary": {"passed": 58, "total": 58},
            "notes": "endpoint=198.51.100.99 ok",
        },
        "lenovo": {
            "schema_version": "mindie-live-patrol/2",
            "node": "lenovo",
            "summary": {"passed": 58, "total": 58},
            "notes": f"api_key={synthetic_api_key} clean",
        },
    }

    merged = fleet.merge_fleet_dashboard(node_reports)
    if isinstance(merged, tuple) and len(merged) == 2:
        dash_dict, dash_md = merged
    elif isinstance(merged, Mapping):
        dash_dict = dict(merged)
        dash_md = (
            str(dash_dict["markdown"])
            if "markdown" in dash_dict
            else str(fleet.render_fleet_markdown(dash_dict))
        )
    else:
        raw_report = merged.report if hasattr(merged, "report") else merged.data
        dash_dict = dict(raw_report)
        dash_md = str(merged.markdown)

    assert dash_dict["schema_version"] == "mindie-live-patrol/2"
    assert isinstance(dash_md, str) and dash_md.strip()

    dumped_json = json.dumps(dash_dict, ensure_ascii=False)
    for surface_name, text in (("json", dumped_json), ("markdown", dash_md)):
        assert "198.51.100.99" not in text, f"IPv4 leaked in {surface_name}"
        assert "SYNTHETIC_PEM_BODY" not in text, f"PEM leaked in {surface_name}"
        assert "PRIVATE KEY-----" not in text, f"PEM header leaked in {surface_name}"
        assert synthetic_api_key not in text, f"API key leaked in {surface_name}"
        assert "<IP>" in text, f"Expected sanitized <IP> marker in {surface_name}"
        assert "home-mini" not in text, f"Forbidden node 'home-mini' appeared in {surface_name}"


# ---------------------------------------------------------------------------
# 6. CLI Entrypoints (`--list-cases` & `--dry-run`)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_cli_list_cases_emits_all_58_case_ids(
    patrol_runner: ModuleType,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`patrol_runner.main(['--list-cases'])` exits 0 and emits JSON containing all 58 case IDs."""
    rc = patrol_runner.main(["--list-cases"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)

    tokens: set[str] = set()
    _collect_strings_recursive(payload, tokens)
    found_case_ids = {t for t in tokens if re.fullmatch(r"[MSC]\d{2}", t)}
    assert found_case_ids == set(_EXPECTED_58_CASE_IDS)


@pytest.mark.tier0
def test_cli_dry_run_all_6_headless_groups_58_cases_each(
    patrol_runner: ModuleType,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """`--dry-run` with all 6 headless groups exits 0 and plans 58 cases (30M+20S+8C) per group."""
    import subprocess
    repo_arg: list[str] = []
    if not (_REPO_ROOT / ".git").exists():
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        (repo_root / "corpora").mkdir()
        subprocess.run(["git", "-C", str(repo_root), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo_root), "config", "user.email", "ci@example.org"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "config", "user.name", "CI"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "commit", "--allow-empty", "-m", "init"], check=True, capture_output=True)
        repo_arg = ["--repo-root", str(repo_root)]
    rc = patrol_runner.main(
        [
            "--remote-host",
            "ascend-a3-host",
            "--groups",
            "codex,dsh,cc,oc,kimi,omp",
            "--suite",
            "all",
            "--dry-run",
            *repo_arg,
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip()
    summary = json.loads(out)
    assert summary["dry_run"] is True
    assert set(summary["groups"].keys()) == _EXPECTED_6_HEADLESS_GROUPS
    for grp in _EXPECTED_6_HEADLESS_GROUPS:
        grp_sum = summary["groups"][grp]
        assert grp_sum["minimal_total"] == 30
        assert grp_sum["system_total"] == 20
        assert grp_sum["chaos_total"] == 8
