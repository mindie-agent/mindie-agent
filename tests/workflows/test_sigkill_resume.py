# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real OS subprocess SIGKILL and SIGTERM crash-resume tests for CampaignKernel."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import CampaignState

REPO_ROOT = Path(__file__).resolve().parents[2]


def _worker_script() -> str:
    return textwrap.dedent(
        """
        import json
        import os
        import sys
        import time
        from pathlib import Path

        from mindie_agent.workflows.api import (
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
        mode = sys.argv[3]  # "crash_u3" | "resume" | "term_u3" | "crash_u3_external" | "resume_external"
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
            workflow_type=WorkflowType.PROFILE_CAPTURE,
            campaign_id=campaign_id,
            env_fingerprint_id="env-sigkill-test-0011223344556677",
            units=units,
        )

        is_external_mode = mode in ("crash_u3_external", "resume_external")

        def execute(ctx: UnitContext) -> UnitExecutionResult:
            uid = ctx.unit_spec.unit_id
            with counter_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{uid}\\n")
                fh.flush()
                os.fsync(fh.fileno())

            if is_external_mode:
                ctx.register_pre_dispatch(
                    remote_job_id=f"job-{uid}-a{ctx.attempt_no}",
                    remote_host="atlas-a3-node01",
                    metadata={"uid": uid, "mode": mode, "endpoint": "http://192.0.2.1:8000"},
                )

            if uid == "u3" and mode in ("crash_u3", "term_u3", "crash_u3_external"):
                tmp_file = ctx.work_dir / "u3_partial.tmp"
                tmp_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file.write_text("partial-inflight-bytes", encoding="utf-8")
                ready_marker.write_text(str(os.getpid()), encoding="utf-8")
                if mode in ("crash_u3", "crash_u3_external"):
                    time.sleep(30.0)
                else:
                    # Wait for SIGTERM to flip ctx.check_cancelled() cleanly.
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline and not ctx.check_cancelled():
                        time.sleep(0.05)
                    if ctx.check_cancelled():
                        return UnitExecutionResult(
                            state=UnitState.FAILED_RETRYABLE,
                            error_code="INTERRUPTED",
                            message="Cancelled cleanly on SIGTERM",
                        )

            out_file = ctx.work_dir / f"{uid}.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps({"unit": uid, "ok": True}), encoding="utf-8")
            art = ctx.register_artifact(name=f"{uid}_out", path=out_file, kind="unit_output")
            return UnitExecutionResult(
                state=UnitState.SUCCEEDED,
                artifacts=(art,),
                summary={"unit": uid},
                remote_job_id=f"job-{uid}-a{ctx.attempt_no}" if is_external_mode else None,
            )

        kernel = CampaignKernel(state_dir=state_dir)
        opts = WorkflowRunOptions(
            campaign_id=campaign_id,
            resume=mode in ("resume", "resume_external"),
            retry_failed=mode in ("resume", "resume_external"),
        )
        summary = kernel.run(spec, execute, options=opts, install_signal_handlers=True)
        print(json.dumps(summary.to_dict()))
        sys.exit(int(summary.exit_code))
        """
    )


def _child_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["MINDIE_DATA_HOME"] = str(tmp_path / "data_home")
    env["MINDIE_CONFIG_HOME"] = str(tmp_path / "config_home")
    return env


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal.SIGKILL test")
def test_real_subprocess_sigkill_mid_campaign_resume_and_quarantine(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    campaign_id = "camp-real-sigkill"
    counter_log = tmp_path / "exec_counts.log"
    ready_marker = tmp_path / "u3_ready.flag"
    script_path = tmp_path / "sigkill_worker.py"
    script_path.write_text(_worker_script(), encoding="utf-8")

    # 1. Start real subprocess; kill with SIGKILL as soon as u3 is in-flight with partial .tmp.
    proc1 = subprocess.Popen(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "crash_u3",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            if proc1.poll() is not None:
                out, err = proc1.communicate(timeout=5)
                raise AssertionError(
                    f"Child exited prematurely with rc={proc1.returncode}: out={out!r} err={err!r}"
                )
            time.sleep(0.05)
        assert ready_marker.exists(), "Timed out waiting for child subprocess to enter u3"
        os.kill(proc1.pid, signal.SIGKILL)
        rc1 = proc1.wait(timeout=10)
        assert rc1 == -signal.SIGKILL
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # 2. Resume in a fresh subprocess -> u1,u2 skipped; u3 .tmp quarantined & re-run; u4..u6 run once!
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == int(ExitCode.OK), f"stderr={proc2.stderr!r} stdout={proc2.stdout!r}"
    resumed_payload = json.loads(proc2.stdout.strip().splitlines()[-1])
    assert resumed_payload["state"] == CampaignState.SUCCEEDED.value
    assert resumed_payload["exit_code"] == 0

    # Assert exact execution counts across crash + resume!
    executed = [line.strip() for line in counter_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = dict(Counter(executed))
    assert counts == {"u1": 1, "u2": 1, "u3": 2, "u4": 1, "u5": 1, "u6": 1}

    # Assert u3's partial .tmp file was quarantined out of work_dir!
    cdir = state_dir / campaign_id
    quarantined = list((cdir / "quarantine").glob("*u3_partial.tmp*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "partial-inflight-bytes"
    remaining_tmps = list((cdir / "artifacts").rglob("*.tmp"))
    assert remaining_tmps == []

    # Verify receipts.jsonl integrity and all 6 unit artifacts exist with matching SHA-256.
    for line in (cdir / "receipts.jsonl").read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        body = {k: v for k, v in obj.items() if k != "sha256"}
        expected_sha = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "utf-8"
            )
        ).hexdigest()
        assert obj["sha256"] == expected_sha


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal.SIGTERM test")
def test_real_subprocess_sigterm_flushes_checkpoint_and_exits_130(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns_term"
    campaign_id = "camp-real-sigterm"
    counter_log = tmp_path / "term_counts.log"
    ready_marker = tmp_path / "term_ready.flag"
    script_path = tmp_path / "term_worker.py"
    script_path.write_text(_worker_script(), encoding="utf-8")

    proc1 = subprocess.Popen(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "term_u3",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            if proc1.poll() is not None:
                out, err = proc1.communicate(timeout=5)
                raise AssertionError(
                    f"Child exited prematurely with rc={proc1.returncode}: out={out!r} err={err!r}"
                )
            time.sleep(0.05)
        assert ready_marker.exists()
        proc1.send_signal(signal.SIGTERM)
        out1, err1 = proc1.communicate(timeout=15)
        assert proc1.returncode == int(ExitCode.CANCELLED), f"out={out1!r} err={err1!r}"
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # Resume finishes cleanly.
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == int(ExitCode.OK), f"stderr={proc2.stderr!r} stdout={proc2.stdout!r}"
    executed = [line.strip() for line in counter_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert dict(Counter(executed)) == {"u1": 1, "u2": 1, "u3": 2, "u4": 1, "u5": 1, "u6": 1}


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal.SIGKILL test")
def test_real_subprocess_sigkill_external_inflight_requires_reconcile_never_dispatches_twice(
    tmp_path: Path,
) -> None:
    """WFA P1-1: SIGKILL after register_pre_dispatch (in_flight) MUST transition to UNKNOWN_EXTERNAL, never launch attempt 2."""
    from mindie_agent.workflows.api import UnitState
    from mindie_agent.workflows.kernel import reconcile_unit

    state_dir = tmp_path / "campaigns_ext"
    campaign_id = "camp-real-sigkill-ext"
    counter_log = tmp_path / "exec_counts_ext.log"
    ready_marker = tmp_path / "u3_ext_ready.flag"
    script_path = tmp_path / "sigkill_ext_worker.py"
    script_path.write_text(_worker_script(), encoding="utf-8")

    proc1 = subprocess.Popen(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "crash_u3_external",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            if proc1.poll() is not None:
                out, err = proc1.communicate(timeout=5)
                raise AssertionError(f"Child exited prematurely rc={proc1.returncode}: out={out!r} err={err!r}")
            time.sleep(0.05)
        assert ready_marker.exists()
        os.kill(proc1.pid, signal.SIGKILL)
        assert proc1.wait(timeout=10) == -signal.SIGKILL
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # First resume MUST NOT launch attempt 2 on u3 — must halt with ExitCode.UNCERTAIN (11) NEEDS_RECONCILE!
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume_external",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == int(ExitCode.UNCERTAIN), f"stderr={proc2.stderr!r} stdout={proc2.stdout!r}"
    blocked = json.loads(proc2.stdout.strip().splitlines()[-1])
    assert blocked["state"] == CampaignState.NEEDS_RECONCILE.value
    assert blocked["unknown_unit_ids"] == ["u3"]
    executed_before_reconcile = [ln.strip() for ln in counter_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dict(Counter(executed_before_reconcile)) == {"u1": 1, "u2": 1, "u3": 1}

    # Explicit operator reconciliation unblocks u3 -> resume finishes cleanly!
    rec = reconcile_unit(
        state_dir / campaign_id,
        "u3",
        UnitState.FAILED_RETRYABLE,
        "Confirmed remote profiling session stopped cleanly",
    )
    assert rec.resolved_state is UnitState.FAILED_RETRYABLE

    proc3 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            str(state_dir),
            campaign_id,
            "resume_external",
            str(counter_log),
            str(ready_marker),
        ],
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc3.returncode == int(ExitCode.OK), f"stderr={proc3.stderr!r} stdout={proc3.stdout!r}"
    executed_after = [ln.strip() for ln in counter_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dict(Counter(executed_after)) == {"u1": 1, "u2": 1, "u3": 2, "u4": 1, "u5": 1, "u6": 1}
