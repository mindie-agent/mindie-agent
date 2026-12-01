# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Phase A end-to-end integration tests via top-level `mindie_agent.cli.main(['workflow', ...])`."""

from __future__ import annotations

import json
import os
import re
import signal
import struct
import subprocess
import sys
import textwrap
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CampaignSpec,
    CampaignState,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel, inspect_campaign

REPO_ROOT = Path(__file__).resolve().parents[2]

CANONICAL_15_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "outcome",
        "op_id",
        "submission",
        "is_error",
        "exit_code",
        "payload",
        "spill",
        "error_code",
        "message",
        "remediation",
        "input_repair",
        "reportable",
        "receipt_unconfirmed",
        "receipt_warning",
    }
)


def _isolated_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    iso = tmp_path / "iso_e2e"
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(iso / "home"),
        "USERPROFILE": str(iso / "home"),
        "APPDATA": str(iso / "appdata"),
        "LOCALAPPDATA": str(iso / "localappdata"),
        "XDG_CONFIG_HOME": str(iso / "xdg_cfg"),
        "XDG_DATA_HOME": str(iso / "xdg_data"),
        "XDG_CACHE_HOME": str(iso / "xdg_cache"),
        "MINDIE_CONFIG_HOME": str(iso / "mindie_cfg"),
        "MINDIE_DATA_HOME": str(iso / "mindie_data"),
        "MINDIE_DIAGNOSTICS_ROOT": str(iso / "mindie_diag"),
        "REMOTE_DEV_AUTH_DIR": str(iso / "auth"),
        "UV_CACHE_DIR": str(iso / "uv_cache"),
        "TMPDIR": str(iso / "tmp"),
        "MINDIE_OFFLINE": "1",
        "MINDIE_DISABLE_UPDATE_CHECK": "1",
    }
    return env, iso


def _apply_isolated_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
    for key, val in env.items():
        if key not in ("PATH", "PYTHONPATH"):
            monkeypatch.setenv(key, val)
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        mtime = 0 if p.name.endswith("-shm") else st.st_mtime_ns
        snap[p.relative_to(root).as_posix()] = (st.st_size, mtime)
    return snap


def _parse_single_result(stdout: str, stderr: str) -> dict[str, Any]:
    assert stderr == "", f"Expected empty stderr on --json output, got: {stderr!r}"
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single JSON line on stdout, got: {stdout!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "mindie.result/1"
    assert set(doc.keys()) >= CANONICAL_15_KEYS
    return doc


def _write_safetensors_shard(
    path: Path,
    tensors: dict[str, tuple[str, list[int], int]],
) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes = hbytes.ljust((len(hbytes) + 7) // 8 * 8, b" ")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * offset))


def _make_synthetic_safetensors_dir(base: Path) -> Path:
    model_dir = base / "synthetic_qwen_bf16"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "qwen2",
        "hidden_size": 2048,
        "intermediate_size": 5504,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "model.embed_tokens.weight": ("BF16", [8, 4], 64),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [8, 4], 64),
        "model.layers.0.self_attn.k_proj.weight": ("BF16", [4, 8], 64),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [4, 8], 64),
        "lm_head.weight": ("BF16", [8, 4], 64),
    }
    _write_safetensors_shard(model_dir / shard_name, tensors)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: shard_name for name in tensors}}),
        encoding="utf-8",
    )
    return model_dir


def _run_zero_write_spy_subprocess(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    probe_code = "\n".join(
        [
            "import importlib, sys",
            "m = importlib.import_module('mindie_agent.cli.main')",
            "real_import = importlib.import_module",
            "ring_configured = []",
            "def _spy_import(name, package=None):",
            "    mod = real_import(name, package)",
            "    if name == 'mindie_agent.diagnostics.ring':",
            "        orig = mod.configure",
            "        def _rec(*a, **kw):",
            "            ring_configured.append(True)",
            "            return orig(*a, **kw)",
            "        mod.configure = _rec",
            "    return mod",
            "m.importlib.import_module = _spy_import",
            f"rc = m.main({argv!r})",
            "assert not ring_configured, 'diagnostics.ring.configure() unexpectedly called'",
            "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules",
            "raise SystemExit(rc)",
        ]
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


@pytest.mark.tier1
def test_e2e_workflow_readonly_and_schema_zero_writes_via_top_level_cli(
    tmp_path: Path,
) -> None:
    """`workflow --schema`, `list`, `status`, and `inspect` write 0 bytes and skip ring.configure()."""
    env, iso = _isolated_env(tmp_path)

    # 1. Missing state-dir: --schema & list write 0 bytes and skip ring.configure().
    proc_schema = _run_zero_write_spy_subprocess(["workflow", "--schema"], env)
    assert proc_schema.returncode == 0, proc_schema.stderr
    assert proc_schema.stderr == ""
    schema_doc = json.loads(proc_schema.stdout)
    assert schema_doc["schema"] == "mindie-cli-schema/1"
    assert _snapshot_tree(iso) == {}

    proc_list_empty = _run_zero_write_spy_subprocess(["workflow", "list", "--json"], env)
    assert proc_list_empty.returncode == 0, proc_list_empty.stderr
    list_doc = _parse_single_result(proc_list_empty.stdout, proc_list_empty.stderr)
    assert list_doc["payload"]["total"] == 0
    assert list_doc["payload"]["campaigns"] == []
    assert _snapshot_tree(iso) == {}

    # 2. Populated campaign: list / status / inspect write 0 bytes and skip ring.configure().
    state_dir = iso / "mindie_data" / "campaigns"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-e2e-ro",
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"idx": 1}),),
    )

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        out = ctx.work_dir / "u1.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('{"ok":true}\n', encoding="utf-8")
        art = ctx.register_artifact(name="u1_out", path=out, kind="unit_output")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,), summary={"ok": True})

    CampaignKernel(state_dir=state_dir).run(spec, _exec, install_signal_handlers=False)
    before = _snapshot_tree(iso)
    assert before

    for argv in (
        ["workflow", "list", "--json"],
        ["workflow", "status", "camp-e2e-ro", "--json"],
        ["workflow", "inspect", "camp-e2e-ro", "--json"],
    ):
        proc = _run_zero_write_spy_subprocess(argv, env)
        assert proc.returncode == 0, f"{argv} failed: rc={proc.returncode} err={proc.stderr!r}"
        doc = _parse_single_result(proc.stdout, proc.stderr)
        assert doc["outcome"] == "succeeded"
        assert doc["spill"] is None
        after = _snapshot_tree(iso)
        assert after == before, f"{argv} mutated disk: {set(after.items()) ^ set(before.items())}"


@pytest.mark.tier1
def test_e2e_workflow_model_advisor_and_zero_duplicate_resume_via_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`workflow model-advisor` creates blueprint + <64KiB report; `workflow resume` does 0 duplicate work."""
    env, iso = _isolated_env(tmp_path)
    _apply_isolated_env(monkeypatch, env)

    model_dir = _make_synthetic_safetensors_dir(tmp_path)
    state_dir = iso / "advisor_state"
    out_dir = iso / "advisor_out"

    rc1 = cli_main(
        [
            "workflow",
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910B4-1",
            "--analytical-only",
            "--state-dir",
            str(state_dir),
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    cap1 = capsys.readouterr()
    assert rc1 == 0, f"stderr={cap1.err!r} stdout={cap1.out!r}"
    doc1 = _parse_single_result(cap1.out, cap1.err)
    assert doc1["outcome"] == "succeeded"
    payload1 = doc1["payload"]
    assert payload1["state"] == CampaignState.SUCCEEDED.value
    campaign_id = str(payload1["campaign_id"])
    assert campaign_id

    bp_file = out_dir / "model_blueprint.v1.json"
    report_file = out_dir / "advisor_report.v1.json"
    assert bp_file.is_file(), "Expected model_blueprint.v1.json to be created"
    assert report_file.is_file(), "Expected advisor_report.v1.json to be created"
    bp_doc = json.loads(bp_file.read_text(encoding="utf-8"))
    assert bp_doc["schema_version"] == "mindie-model-blueprint/1"
    assert bp_doc["source"]["inspection_mode"] == "safetensors_headers"
    assert bp_doc["source"]["shard_count"] == 1
    assert bp_doc["source"]["tensor_count"] == 5
    assert bp_doc["weight_accounting"]["total_bytes"] == 320
    report_bytes = report_file.read_bytes()
    assert len(report_bytes) < SUMMARY_MAX_BYTES, (
        f"advisor_report.v1.json exceeded 64 KiB: {len(report_bytes)} bytes"
    )
    report_doc = json.loads(report_bytes.decode("utf-8"))
    assert report_doc["schema"] == "mindie-model-advisor-report/1"

    campaign_dir = state_dir / campaign_id
    before_inspect = inspect_campaign(campaign_dir, include_attempts=True)
    assert before_inspect["campaign"]["state"] == CampaignState.SUCCEEDED.value
    assert {unit["unit_id"]: unit["attempt_count"] for unit in before_inspect["units"]} == {
        "u_inspect_blueprint": 1,
        "u_hbm_and_rank": 1,
        "u_launch_sheets": 1,
    }

    # The checkpoint config remains valid, while the original shard is offline.
    (shard,) = model_dir.glob("*.safetensors")
    shard.rename(tmp_path / shard.name)

    rc2 = cli_main(
        [
            "workflow",
            "resume",
            campaign_id,
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    cap2 = capsys.readouterr()
    assert rc2 == 0, f"stderr={cap2.err!r} stdout={cap2.out!r}"
    doc2 = _parse_single_result(cap2.out, cap2.err)
    assert doc2["outcome"] == "succeeded"
    assert doc2["payload"]["state"] == CampaignState.SUCCEEDED.value
    after_inspect = inspect_campaign(campaign_dir, include_attempts=True)
    assert after_inspect["campaign"]["state"] == CampaignState.SUCCEEDED.value
    assert after_inspect["units"] == before_inspect["units"]
    assert report_file.read_bytes() == report_bytes


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("argv", "expected_wf"),
    [
        (["workflow", "calibrate-stack", "--profile", "quick", "--dry-run", "--json"], "calibrate-stack"),
        (
            [
                "workflow",
                "profile-capture",
                "--mode",
                "msprof",
                "--command",
                "python3 infer.py",
                "--dry-run",
                "--json",
            ],
            "profile-capture",
        ),
    ],
)
def test_e2e_workflow_calibrate_and_profile_capture_dry_run_zero_writes(
    argv: list[str],
    expected_wf: str,
    tmp_path: Path,
) -> None:
    """`calibrate-stack --dry-run` and `profile-capture --dry-run` write 0 bytes via top-level CLI."""
    env, iso = _isolated_env(tmp_path)
    proc = _run_zero_write_spy_subprocess(argv, env)
    assert proc.returncode == 0, f"{argv} failed: rc={proc.returncode} err={proc.stderr!r}"
    doc = _parse_single_result(proc.stdout, proc.stderr)
    assert doc["outcome"] == "succeeded"
    assert doc["payload"]["workflow_type"] == expected_wf
    assert doc["payload"]["dry_run"] is True
    assert _snapshot_tree(iso) == {}, f"{argv} wrote to disk on --dry-run: {_snapshot_tree(iso)}"


@pytest.mark.tier1
def test_e2e_workflow_model_ceiling_fail_closed_and_analytical_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`workflow model-ceiling` fails closed with exit 10; `--analytical-preview` emits roofline provenance."""
    env, iso = _isolated_env(tmp_path)
    _apply_isolated_env(monkeypatch, env)
    monkeypatch.setitem(sys.modules, "mindie_agent.workflows.model_ceiling", None)

    rc_fail = cli_main(["workflow", "model-ceiling", "--model", "deepseek-r1", "--json"])
    cap_fail = capsys.readouterr()
    assert rc_fail == int(ExitCode.PRECONDITION_DENIED)
    doc_fail = _parse_single_result(cap_fail.out, cap_fail.err)
    assert doc_fail["outcome"] == "failed"
    assert doc_fail["is_error"] is True
    assert doc_fail["exit_code"] == int(ExitCode.PRECONDITION_DENIED)
    assert doc_fail["error_code"] == "SIM_ENGINE_UNAVAILABLE"

    # Analytical preview with --dry-run -> provenance="analytical-roofline" and 0 disk writes.
    proc_dry = _run_zero_write_spy_subprocess(
        ["workflow", "model-ceiling", "--model", "deepseek-r1", "--analytical-preview", "--dry-run", "--json"],
        env,
    )
    assert proc_dry.returncode == 0, proc_dry.stderr
    doc_dry = _parse_single_result(proc_dry.stdout, proc_dry.stderr)
    assert doc_dry["outcome"] == "succeeded"
    assert doc_dry["payload"]["provenance"] == "analytical-roofline"
    assert doc_dry["payload"]["causal_simulation"] is False
    assert doc_dry["payload"]["dev_zero_ctx_verified"] is True
    assert _snapshot_tree(iso) == {}

    # Analytical preview non-dry-run via top-level CLI.
    rc_prev = cli_main(
        [
            "workflow",
            "model-ceiling",
            "--model",
            "deepseek-r1",
            "--analytical-preview",
            "--state-dir",
            str(iso / "ceiling_state"),
            "--json",
        ]
    )
    cap_prev = capsys.readouterr()
    assert rc_prev == 0, f"stderr={cap_prev.err!r} stdout={cap_prev.out!r}"
    doc_prev = _parse_single_result(cap_prev.out, cap_prev.err)
    assert doc_prev["outcome"] == "succeeded"
    assert doc_prev["payload"]["provenance"] == "analytical-roofline"


def _sigkill_cli_worker_script() -> str:
    return textwrap.dedent(
        """
        import json
        import os
        import sys
        import time
        from pathlib import Path

        from mindie_agent.cli.main import main as cli_main
        from mindie_agent.workflows.api import (
            DEFAULT_WORKFLOW_REGISTRY,
            CampaignSpec,
            UnitContext,
            UnitExecutionResult,
            UnitState,
            WorkflowRunOptions,
            WorkflowType,
            WorkUnitSpec,
        )
        from mindie_agent.workflows.kernel import CampaignKernel

        state_dir = Path(sys.argv[1])
        campaign_id = sys.argv[2]
        mode = sys.argv[3]  # "crash_u3" | "resume_cli" | "crash_u3_external" | "resume_cli_external" | "resume_cli_external_retry"
        counter_log = Path(sys.argv[4])
        ready_marker = Path(sys.argv[5])

        units = tuple(
            WorkUnitSpec(
                unit_id=f"u{i}",
                stage_id="S1_RUN",
                unit_order=i - 1,
                params={"idx": i},
            )
            for i in range(1, 7)
        )
        spec = CampaignSpec(
            workflow_type=WorkflowType.MODEL_CEILING,
            campaign_id=campaign_id,
            env_fingerprint_id="env-e2e-sigkill-cli-00112233",
            units=units,
        )

        is_external = mode in ("crash_u3_external", "resume_cli_external", "resume_cli_external_retry")

        def execute(ctx: UnitContext) -> UnitExecutionResult:
            uid = ctx.unit_spec.unit_id
            with counter_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{uid}\\n")
                fh.flush()
                os.fsync(fh.fileno())

            if is_external:
                ctx.register_pre_dispatch(
                    remote_job_id=f"job-{uid}-a{ctx.attempt_no}",
                    remote_host="atlas-a3-node01",
                    metadata={"uid": uid, "mode": mode, "endpoint": "http://192.0.2.1:8000"},
                )

            if uid == "u3" and mode in ("crash_u3", "crash_u3_external"):
                tmp_file = ctx.work_dir / "u3_partial.tmp"
                tmp_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file.write_text("partial-inflight-bytes", encoding="utf-8")
                ready_marker.write_text(str(os.getpid()), encoding="utf-8")
                time.sleep(30.0)

            out_file = ctx.work_dir / f"{uid}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps({"unit": uid, "ok": True}), encoding="utf-8")
            art = ctx.register_artifact(name=f"{uid}_out", path=out_file, kind="unit_output")
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=(art,),
                summary={"unit": uid},
                remote_job_id=f"job-{uid}-a{ctx.attempt_no}" if is_external else None,
            )

        if mode in ("crash_u3", "crash_u3_external"):
            kernel = CampaignKernel(state_dir=state_dir)
            opts = WorkflowRunOptions(state_dir=state_dir, campaign_id=campaign_id, resume=False)
            summary = kernel.run(spec, execute, options=opts, install_signal_handlers=True)
            sys.exit(int(summary.exit_code))

        # Resume path strictly through top-level `mindie_agent.cli.main(["workflow", "resume", ...])`.
        # Pin model_ceiling unavailable so this Phase A synthetic-kernel test exercises DEFAULT_WORKFLOW_REGISTRY.
        sys.modules["mindie_agent.workflows.model_ceiling"] = None  # type: ignore[assignment]
        DEFAULT_WORKFLOW_REGISTRY.register(
            WorkflowType.MODEL_CEILING,
            lambda opts, _params: CampaignKernel(state_dir=opts.state_dir).run(
                spec,
                execute,
                options=opts,
                install_signal_handlers=True,
            ),
        )
        resume_argv = [
            "workflow",
            "resume",
            campaign_id,
            "--state-dir",
            str(state_dir),
            "--json",
        ]
        if mode == "resume_cli_external_retry":
            resume_argv.insert(-1, "--retry-failed")
        rc = cli_main(resume_argv)
        sys.exit(int(rc))
        """
    )


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal.SIGKILL test")
def test_e2e_real_os_sigkill_mid_campaign_resume_via_cli_entrypoint(tmp_path: Path) -> None:
    """Real OS SIGKILL during u3 -> `cli.main(['workflow', 'resume', ...])` gives exact u1..u6 counts."""
    env, _iso = _isolated_env(tmp_path)
    state_dir = tmp_path / "sigkill_cli_state"
    campaign_id = "camp-e2e-sigkill-cli"
    counter_log = tmp_path / "exec_counts.log"
    ready_marker = tmp_path / "u3_ready.flag"
    script_path = tmp_path / "sigkill_cli_worker.py"
    script_path.write_text(_sigkill_cli_worker_script(), encoding="utf-8")

    proc1 = subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(script_path),
            str(state_dir),
            campaign_id,
            "crash_u3",
            str(counter_log),
            str(ready_marker),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            if proc1.poll() is not None:
                out1, err1 = proc1.communicate(timeout=5)
                raise AssertionError(
                    f"Worker exited prematurely rc={proc1.returncode}: out={out1!r} err={err1!r}"
                )
            time.sleep(0.05)
        assert ready_marker.exists(), "Timed out waiting for worker to enter u3"
        os.kill(proc1.pid, signal.SIGKILL)
        rc1 = proc1.wait(timeout=10)
        assert rc1 == -signal.SIGKILL
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # Resume exclusively through `mindie_agent.cli.main(["workflow", "resume", <id>, "--state-dir", ..., "--json"])`.
    proc2 = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume_cli",
            str(counter_log),
            str(ready_marker),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == 0, f"stderr={proc2.stderr!r} stdout={proc2.stdout!r}"
    doc = _parse_single_result(proc2.stdout, proc2.stderr)
    assert doc["outcome"] == "succeeded"
    assert doc["payload"]["state"] == CampaignState.SUCCEEDED.value
    assert doc["payload"]["exit_code"] == 0

    executed = [ln.strip() for ln in counter_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dict(Counter(executed)) == {"u1": 1, "u2": 1, "u3": 2, "u4": 1, "u5": 1, "u6": 1}

    cdir = state_dir / campaign_id
    quarantined = list((cdir / "quarantine").glob("*u3_partial.tmp*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "partial-inflight-bytes"
    assert list((cdir / "artifacts").rglob("*.tmp")) == []


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal.SIGKILL test")
def test_e2e_real_os_sigkill_external_inflight_reconciles_honestly_via_cli(tmp_path: Path) -> None:
    """WFA P1-1 E2E: SIGKILL on external in_flight unit halts resume with exit 11 until CLI `reconcile`."""
    env, _iso = _isolated_env(tmp_path)
    state_dir = tmp_path / "sigkill_cli_ext_state"
    campaign_id = "camp-e2e-sigkill-ext"
    counter_log = tmp_path / "exec_counts_ext.log"
    ready_marker = tmp_path / "u3_ext_ready.flag"
    script_path = tmp_path / "sigkill_cli_ext_worker.py"
    script_path.write_text(_sigkill_cli_worker_script(), encoding="utf-8")

    proc1 = subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(script_path),
            str(state_dir),
            campaign_id,
            "crash_u3_external",
            str(counter_log),
            str(ready_marker),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            if proc1.poll() is not None:
                out1, err1 = proc1.communicate(timeout=5)
                raise AssertionError(f"Worker exited prematurely rc={proc1.returncode}: out={out1!r} err={err1!r}")
            time.sleep(0.05)
        assert ready_marker.exists()
        os.kill(proc1.pid, signal.SIGKILL)
        assert proc1.wait(timeout=10) == -signal.SIGKILL
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # First CLI resume MUST refuse blind re-dispatch of u3 (exit 11 NEEDS_RECONCILE, u3 count == 1).
    proc2 = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume_cli_external",
            str(counter_log),
            str(ready_marker),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == int(ExitCode.UNCERTAIN), f"stderr={proc2.stderr!r} stdout={proc2.stdout!r}"
    doc2 = _parse_single_result(proc2.stdout, proc2.stderr)
    assert doc2["outcome"] == "unknown"
    assert doc2["payload"]["state"] == CampaignState.NEEDS_RECONCILE.value
    assert doc2["payload"]["unknown_unit_ids"] == ["u3"]
    executed_1 = [ln.strip() for ln in counter_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dict(Counter(executed_1)) == {"u1": 1, "u2": 1, "u3": 1}

    # Reconcile via top-level CLI, then resume with --retry-failed completes cleanly!
    rec_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; from mindie_agent.cli.main import main; "
                f"sys.exit(main(['workflow', 'reconcile', {campaign_id!r}, '--unit', 'u3', "
                "'--resolved', 'retryable', '--evidence', 'verified remote window closed', "
                f"'--state-dir', {str(state_dir)!r}, '--json']))"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert rec_proc.returncode == 0, f"stderr={rec_proc.stderr!r} stdout={rec_proc.stdout!r}"
    rec_doc = _parse_single_result(rec_proc.stdout, rec_proc.stderr)
    assert rec_doc["payload"]["resolved_state"] == UnitState.FAILED_RETRYABLE.value

    proc3 = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume_cli_external_retry",
            str(counter_log),
            str(ready_marker),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc3.returncode == 0, f"stderr={proc3.stderr!r} stdout={proc3.stdout!r}"
    doc3 = _parse_single_result(proc3.stdout, proc3.stderr)
    assert doc3["outcome"] == "succeeded"
    assert doc3["payload"]["state"] == CampaignState.SUCCEEDED.value
    executed_2 = [ln.strip() for ln in counter_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dict(Counter(executed_2)) == {"u1": 1, "u2": 1, "u3": 2, "u4": 1, "u5": 1, "u6": 1}


@pytest.mark.tier0
def test_e2e_packaging_wheel_includes_workflows_skill_excludes_agents_and_mindie_alias() -> None:
    """Verify hatchling wheel includes `mindie-workflows/SKILL.md`, excludes `AGENTS.md`, and exposes `mindie` alias."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts.get("mindie-agent") == "mindie_agent.cli:main"
    assert scripts.get("mindie") == "mindie_agent.cli:main"

    dep_names = {
        re.split(r"[<>=!~;\s\[]", dep.strip(), maxsplit=1)[0]
        for dep in pyproject["project"]["dependencies"]
    }
    assert dep_names == {"PyYAML", "packaging"}

    wheel_cfg = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "**/AGENTS.md" in wheel_cfg.get("exclude", [])
    force_include = wheel_cfg.get("force-include", {})
    assert (
        force_include.get("skills/mindie-workflows/SKILL.md")
        == "mindie_agent/install/_bundled/skills/mindie-workflows/SKILL.md"
    )

    from hatchling.builders.wheel import WheelBuilder

    builder = WheelBuilder(str(REPO_ROOT))
    dist_paths = {item.distribution_path for item in builder.recurse_included_files()}
    assert "mindie_agent/install/_bundled/skills/mindie-workflows/SKILL.md" in dist_paths
    agents_hits = [p for p in dist_paths if Path(p).name == "AGENTS.md"]
    assert agents_hits == [], f"AGENTS.md leaked into wheel recurse files: {agents_hits}"

    tmpl_text = (REPO_ROOT / "plugins" / "templates" / "SKILL.md.tmpl").read_text(encoding="utf-8")
    assert "{{sim,profiler}}" in tmpl_text
    assert "{{exp,workflow}}" in tmpl_text
    assert "mindie-workflows" in tmpl_text
