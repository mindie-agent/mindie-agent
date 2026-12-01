# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict zero-disk-write observability tests for `mindie_agent.workflows.cli`."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.workflows.api import (
    CampaignSpec,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_SUBCOMMANDS: tuple[str, ...] = (
    "profile-capture",
    "calibrate-stack",
    "model-advisor",
    "model-ceiling",
    "status",
    "list",
    "inspect",
    "resume",
    "reconcile",
    "abort",
)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    """Return relative-path -> (size, mtime_ns) snapshot for strict zero-write assertions.

    Excludes mtime jitter on SQLite's transient `-shm` mmap index (touched by macOS libsqlite3
    read-mark locks under mode=ro) while asserting exact file-set and byte-size equality.
    """
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        st = item.stat()
        mtime = 0 if item.name.endswith("-shm") else st.st_mtime_ns
        snap[str(item.relative_to(root))] = (st.st_size, mtime)
    return snap


def _isolated_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    iso = tmp_path / "iso_root"
    env = {"MINDIE_OFFLINE": "1", "MINDIE_DISABLE_UPDATE_CHECK": "1"}
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "config"),
        ("MINDIE_DATA_HOME", "data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ):
        env[key] = str(iso / sub)
    return env, iso


def _apply_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
    for key in tuple(os.environ):
        if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")) and key not in env:
            monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    from mindie_agent.workflows import cli as wf_cli

    out = io.StringIO()
    err = io.StringIO()
    rc = wf_cli.main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.tier0
@pytest.mark.case_timeout(45)
def test_readonly_schema_help_and_dry_run_create_zero_files_on_missing_data_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, iso = _isolated_env(tmp_path)
    _apply_env(monkeypatch, env)
    missing_state = iso / "never_created_state"
    missing_out = iso / "never_created_out.json"

    invocations: list[tuple[list[str], ExitCode]] = [
        (["--help"], ExitCode.OK),
        (["--schema"], ExitCode.OK),
        (["list", "--json"], ExitCode.OK),
        (["list", "--state-dir", str(missing_state), "--json"], ExitCode.OK),
        (["status", "missing-id", "--json"], ExitCode.USAGE_ERROR),
        (["status", "missing-id", "--state-dir", str(missing_state), "--json"], ExitCode.USAGE_ERROR),
        (["inspect", "missing-id", "--json"], ExitCode.USAGE_ERROR),
        (["inspect", "missing-id", "--state-dir", str(missing_state), "--json"], ExitCode.USAGE_ERROR),
        (
            [
                "model-ceiling",
                "--model",
                "deepseek-r1",
                "--sku",
                "Ascend910_9392",
                "--analytical-preview",
                "--dry-run",
                "--state-dir",
                str(missing_state),
                "--out",
                str(missing_out),
                "--json",
            ],
            ExitCode.OK,
        ),
        (
            [
                "profile-capture",
                "--mode",
                "msprof",
                "--command",
                "python3 infer.py",
                "--dry-run",
                "--state-dir",
                str(missing_state),
                "--json",
            ],
            ExitCode.OK,
        ),
        (
            ["calibrate-stack", "--profile", "quick", "--dry-run", "--state-dir", str(missing_state), "--json"],
            ExitCode.OK,
        ),
        (
            ["model-advisor", "--model", "deepseek-r1", "--dry-run", "--state-dir", str(missing_state), "--json"],
            ExitCode.OK,
        ),
    ]
    for subcmd in ALL_SUBCOMMANDS:
        invocations.append(([subcmd, "--schema"], ExitCode.OK))
        invocations.append(([subcmd, "--help"], ExitCode.OK))

    for argv, expected_rc in invocations:
        rc, out, err = _run_cli(argv)
        assert rc == expected_rc, f"{argv} returned unexpected rc={rc} out={out!r} err={err!r}"
        if "--json" in argv:
            assert err == ""
            result = json.loads(out)
            assert result["schema"] == "mindie.result/1"
            assert result["spill"] is None
            if expected_rc == ExitCode.USAGE_ERROR:
                assert result["error_code"] == "CAMPAIGN_NOT_FOUND"
            if "--dry-run" in argv:
                assert result["payload"]["dry_run"] is True
        assert _snapshot_tree(iso) == {}, (
            f"Read-only/dry-run command {argv} performed unexpected disk writes: {_snapshot_tree(iso)}"
        )


@pytest.mark.tier1
def test_readonly_observability_zero_writes_on_populated_campaign_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, iso = _isolated_env(tmp_path)
    _apply_env(monkeypatch, env)
    state_dir = iso / "data" / "campaigns"

    # Seed a rich campaign with multiple units and moderately large summaries (to also verify zero spills).
    units = tuple(
        WorkUnitSpec(
            unit_id=f"u_{idx:02d}",
            stage_id="S1_RUN" if idx < 5 else "S2_POST",
            unit_order=idx,
            params={"batch": idx + 1, "note": "x" * 200},
        )
        for idx in range(10)
    )
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-zero-write",
        stages=(
            StageSpec(stage_id="S1_RUN", stage_order=0),
            StageSpec(stage_id="S2_POST", stage_order=1, depends_on=("S1_RUN",)),
        ),
        units=units,
    )

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        p = ctx.work_dir / f"{ctx.unit_spec.unit_id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, json.dumps({"unit": ctx.unit_spec.unit_id, "blob": "y" * 1024}))
        art = ctx.register_artifact(name=f"art_{ctx.unit_spec.unit_id}", path=p, kind="trace_summary")
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={"unit": ctx.unit_spec.unit_id, "detail": "z" * 1800},
        )

    CampaignKernel(state_dir=state_dir).run(spec, _exec, install_signal_handlers=False)
    before = _snapshot_tree(iso)
    assert before, "Expected seeded campaign files in snapshot"

    for argv in (
        ["list", "--json"],
        ["list", "--state-dir", str(state_dir), "--workflow-type", "profile-capture", "--json"],
        ["list", "--state-dir", str(state_dir)],
        ["status", "camp-zero-write", "--json"],
        ["status", "camp-zero-write", "--state-dir", str(state_dir)],
        ["inspect", "camp-zero-write", "--json"],
        ["inspect", "camp-zero-write", "--unit", "u_03", "--json"],
        ["inspect", "camp-zero-write", "--state-dir", str(state_dir)],
        ["model-ceiling", "--model", "deepseek-r1", "--sku", "Ascend910_9392", "--analytical-preview", "--dry-run", "--json"],
    ):
        rc, out, err = _run_cli(argv)
        assert rc == 0, f"{argv} failed: rc={rc} err={err!r}"
        if "--json" in argv:
            assert err == ""
            parsed = json.loads(out.strip())
            assert parsed["schema"] == "mindie.result/1"
            assert parsed["spill"] is None
        after = _snapshot_tree(iso)
        assert after == before, f"Command {argv} mutated filesystem: diff={set(after.items()) ^ set(before.items())}"


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("argv", "expected_rc"),
    [
        (["--help"], ExitCode.OK),
        (["--schema"], ExitCode.OK),
        (["list", "--json"], ExitCode.OK),
        (["status", "nonexistent", "--json"], ExitCode.USAGE_ERROR),
        (["inspect", "nonexistent", "--json"], ExitCode.USAGE_ERROR),
        (
            ["model-ceiling", "--model", "deepseek-r1", "--sku", "Ascend910_9392", "--analytical-preview", "--dry-run", "--json"],
            ExitCode.OK,
        ),
    ],
)
def test_subprocess_cold_readonly_zero_writes_and_zero_torch(
    argv: list[str], expected_rc: ExitCode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, iso = _isolated_env(tmp_path)
    _apply_env(monkeypatch, env)
    script = (
        "import sys; "
        "from mindie_agent.workflows import cli; "
        f"rc = cli.main({argv!r}); "
        "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules; "
        "raise SystemExit(rc)"
    )
    proc = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-I", "-B", "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); {script}"),
            deadline=Deadline.from_timeout(30),
            cwd=REPO_ROOT,
        )
    )
    assert proc.exit_code == expected_rc, (
        f"{argv} failed: rc={proc.exit_code} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    if "--json" in argv:
        assert proc.stderr == b""
        result = json.loads(proc.stdout)
        assert result["schema"] == "mindie.result/1"
        assert result["spill"] is None
        if expected_rc == ExitCode.USAGE_ERROR:
            assert result["error_code"] == "CAMPAIGN_NOT_FOUND"
    assert _snapshot_tree(iso) == {}, f"Subprocess {argv} performed unexpected disk writes: {_snapshot_tree(iso)}"
