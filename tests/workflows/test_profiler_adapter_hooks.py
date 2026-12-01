# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise profiler capture, HTTP lifecycle, and in-place analysis hooks."""

from __future__ import annotations

import http.server
import json
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, TimeoutBudgetError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.profiler_adapter import (
    build_capture_command,
    compute_workflow_env_fingerprint,
    run_http_profile_window,
    run_inplace_profile_analysis,
)
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.offload.router import RemoteHostCandidate

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_SFA_CSV = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service" / "kernel_details.csv"


class _StubProfileServer:
    """Real local loopback HTTP server simulating /start_profile and /stop_profile endpoints."""

    def __init__(
        self,
        *,
        start_status: int = 200,
        stop_status: int = 200,
        start_delay_s: float = 0.0,
        stop_delay_s: float = 0.0,
    ) -> None:
        self.start_status = start_status
        self.stop_status = stop_status
        self.start_delay_s = start_delay_s
        self.stop_delay_s = stop_delay_s
        self.requests: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        self._release = threading.Event()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    _ = self.rfile.read(length)
                with parent._lock:
                    parent.requests.append(("POST", self.path))
                if self.path.endswith("/start_profile"):
                    delay_s = parent.start_delay_s
                    status = parent.start_status
                    body = json.dumps({"action": "start_profile", "ok": status == 200}).encode("utf-8")
                elif self.path.endswith("/stop_profile"):
                    delay_s = parent.stop_delay_s
                    status = parent.stop_status
                    body = json.dumps({"action": "stop_profile", "ok": status == 200}).encode("utf-8")
                else:
                    delay_s = 0.0
                    status = 404
                    body = b'{"error":"not_found"}'
                if delay_s > 0 and parent._release.wait(timeout=delay_s):
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _StubProfileServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._release.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.mark.tier1
def test_profiler_adapter_keeps_engine_imports_lazy() -> None:
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable, "-I", "-B", "-c",
                "import json, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "import mindie_agent.integrations.profiler_adapter\n"
                "print(json.dumps(sorted(sys.modules)))\n",
            ),
            deadline=Deadline.from_timeout(12),
        )
    )
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode("utf-8", errors="replace")
    assert proc.exit_code == ExitCode.OK
    loaded = json.loads(proc.stdout)
    assert "mindie_agent.integrations.profiler_adapter" in loaded
    for package in ("mindie_agent.profiler", "mindie_agent.sim", "torch", "torch_npu"):
        assert not any(name == package or name.startswith(f"{package}.") for name in loaded)


@pytest.mark.tier1
def test_run_http_profile_window_happy_unknown_and_invalid_injection(tmp_path: Path) -> None:
    """Verify run_http_profile_window full lifecycle, UNKNOWN_EXTERNAL fail-closed, and invalid config."""
    receipt_ok = tmp_path / "window_ok.json"
    workload_called: list[dict[str, Any]] = []

    def _workload(ctx_map: dict[str, Any]) -> dict[str, Any]:
        workload_called.append(dict(ctx_map))
        time.sleep(0.01)
        return {"requests_sent": 8}

    with _StubProfileServer(start_status=200, stop_status=200) as srv:
        res = run_http_profile_window(
            srv.base_url,
            profile_dir=tmp_path / "trace_out",
            execution_id="win-ok-01",
            receipt_path=receipt_ok,
            timeout_s=5.0,
            workload_fn=_workload,
        )
        assert res["status"] == "completed"
        assert res["outcome"] == OutcomeState.SUCCEEDED.value
        assert res["unknown_external"] is False
        assert res["reconcile_required"] is False
        assert res["start_receipt"].outcome is OutcomeState.SUCCEEDED
        assert res["stop_receipt"].outcome is OutcomeState.SUCCEEDED
        assert res["workload_result"] == {"requests_sent": 8}
        assert float(res["request_wall_ms"]) >= 0.0
        assert len(workload_called) == 1
        assert receipt_ok.is_file()
        persisted = json.loads(receipt_ok.read_text(encoding="utf-8"))
        assert persisted["state"] == "closed"
        assert srv.requests == [("POST", "/start_profile"), ("POST", "/stop_profile")]

    # Post-dispatch timeout on stop -> UNKNOWN_EXTERNAL with reconcile_hint + persisted unknown receipt.
    receipt_unk = tmp_path / "window_unk.json"
    with _StubProfileServer(start_status=200, stop_delay_s=2.0) as slow_srv:
        res_unk = run_http_profile_window(
            slow_srv.base_url,
            profile_dir=tmp_path / "trace_unk",
            execution_id="win-unk-01",
            receipt_path=receipt_unk,
            timeout_s=5.0,
            export_timeout_s=0.15,
        )
        assert res_unk["status"] == "unknown"
        assert res_unk["outcome"] == OutcomeState.UNKNOWN.value
        assert res_unk["unknown_external"] is True
        assert res_unk["reconcile_required"] is True
        assert res_unk["phase"] == "stop_profile"
        assert isinstance(res_unk["reconcile_hint"], dict)
        assert res_unk["reconcile_hint"]["endpoint"] == slow_srv.base_url
        assert len([r for r in slow_srv.requests if r[1].endswith("/stop_profile")]) == 1

        # Re-invoking with the same receipt file MUST refuse further sends until reconciled.
        res_blocked = run_http_profile_window(
            slow_srv.base_url,
            profile_dir=tmp_path / "trace_unk",
            execution_id="win-unk-01",
            receipt_path=receipt_unk,
            timeout_s=5.0,
        )
        assert res_blocked["status"] == "failed"
        assert res_blocked["error_code"] == "NEEDS_RECONCILIATION"
        assert len(slow_srv.requests) == 2  # Still only the original start + stop!

    # Invalid profiler_config_json fails before any network call.
    with _StubProfileServer() as unused_srv:
        res_bad = run_http_profile_window(
            unused_srv.base_url,
            profile_dir=tmp_path / "trace_bad",
            profiler_config_json="{invalid-json",
            timeout_s=5.0,
        )
        assert res_bad["status"] == "failed"
        assert res_bad["unknown_external"] is False
        assert unused_srv.requests == []


@pytest.mark.tier0
def test_build_capture_command_all_5_modes_and_env_fingerprint(tmp_path: Path) -> None:
    """Verify build_capture_command covers all 5 capture modes + timeout invariant + env fingerprint."""
    out_dir = tmp_path / "cap_out"

    # 1. msprof (and offline_msprof alias)
    plan_msprof = build_capture_command(
        "offline_msprof",
        output_dir=out_dir,
        command=["python3", "bench.py", "--batch", "8"],
        devices=[0, 1],
        msprof_options={"aic_metrics": "PipeUtilization", "task_time": "l1", "export_db": True},
    )
    assert plan_msprof["mode"] == "msprof"
    assert plan_msprof["argv"][0] == "msprof"
    assert any(tok.startswith("--output=") for tok in plan_msprof["argv"])
    assert any(tok.startswith("--application=") for tok in plan_msprof["argv"])
    assert plan_msprof["export_argv"] is not None
    assert plan_msprof["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"

    with pytest.raises(ValueError, match="command"):
        build_capture_command("msprof", output_dir=out_dir, command=None)

    # 2. framework_torch_npu (step containment plan from mindie_profiler.capture.framework_capture)
    plan_fw = build_capture_command(
        "framework_torch_npu",
        output_dir=out_dir,
        command=["python3", "train_step.py"],
        framework_options={"start_step": 3, "end_step": 7},
    )
    assert plan_fw["mode"] == "framework_torch_npu"
    assert plan_fw["plan"]["inequality"]["satisfied"] is True
    assert plan_fw["plan"]["capture"]["captured_step_ids"] == [3, 4, 5, 6]
    assert plan_fw["env"]["MINDIE_PROFILE_START_STEP"] == "3"
    assert plan_fw["env"]["MINDIE_PROFILE_END_STEP"] == "7"

    # 3 & 4. cann9_mspti_fast & cann9_aclprof_deep + timeout budget enforcement
    plan_fast = build_capture_command(
        "cann9_mspti_fast",
        output_dir=out_dir,
        command=["python3", "serve.py"],
        cards=4,
        native_cann9_options={"min_warmup_steps": 5, "max_cv_pct": 12.0},
    )
    assert plan_fast["mode"] == "cann9_mspti_fast"
    assert "--gear" in plan_fast["argv"] and "fast" in plan_fast["argv"]
    assert "--" in plan_fast["argv"]

    plan_deep = build_capture_command(
        "cann9_aclprof_deep",
        output_dir=out_dir,
        native_cann9_options={"attach_session_id": "sess_a3_01"},
    )
    assert plan_deep["mode"] == "cann9_aclprof_deep"
    assert "--gear" in plan_deep["argv"] and "deep" in plan_deep["argv"]
    assert "--attach" in plan_deep["argv"] and "sess_a3_01" in plan_deep["argv"]

    with pytest.raises(TimeoutBudgetError):
        build_capture_command(
            "cann9_mspti_fast",
            output_dir=out_dir,
            command=["python3", "serve.py"],
            timeouts={"warmup_s": 120.0, "capture_s": 60.0, "export_s": 90.0, "cleanup_grace_s": 10.0, "outer_timeout_s": 100.0},
        )

    # 5. online_http
    plan_http = build_capture_command(
        "online_http",
        output_dir=out_dir,
        endpoint="http://127.0.0.1:8000",
    )
    assert plan_http["mode"] == "online_http"
    assert plan_http["transport"] == "http"
    assert plan_http["endpoint"] == "http://127.0.0.1:8000"

    with pytest.raises(ValueError, match="endpoint"):
        build_capture_command("online_http", output_dir=out_dir, endpoint="ftp://bad")

    # Shared S-ENV-1 env_fingerprint_id
    fp1 = compute_workflow_env_fingerprint(sku="Ascend910_9392", cann_version="9.1.0")
    fp2 = compute_workflow_env_fingerprint(sku="Ascend910_9392", cann_version="9.1.0")
    assert fp1["env_fingerprint_id"] == fp2["env_fingerprint_id"]
    assert fp1["env_fingerprint_id"].startswith("env-")


@pytest.mark.tier1
def test_run_inplace_profile_analysis_local_and_remote_zero_raw_pull(tmp_path: Path) -> None:
    local_res = run_inplace_profile_analysis(
        FIXTURE_SFA_CSV,
        host="local",
        full_range=True,
        auto_step=False,
        source="csv",
        top_n=6,
    )
    assert local_res["schema"] == "mindie-profile-analysis-rollup/1"
    assert local_res["ok"] is True
    assert local_res["zero_raw_pull"] is True
    assert local_res["location"] == "local"
    assert "decomposition" in local_res
    assert isinstance(local_res["anomalies"], list)
    assert local_res["top_kernels"][0]["name"] == "KvQuantSparseFlashAttention"

    trace = tmp_path / "remote trace.csv"
    atomic_write_text(
        trace,
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "0,MatMulV3,MatMulV3,AI_CORE,1000000,65000\n"
        "0,NonZero,NonZero,AI_CPU,1095000,5000\n",
    )
    worker_sizes: list[int] = []

    def remote_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        assert host == "asc-a3-01"
        tokens = shlex.split(cmd)
        interpreter = tokens.index("python3")
        env_overrides = tuple((key, value) for key, _, value in (
            token.partition("=") for token in tokens[:interpreter]
        ))
        assert dict(env_overrides)["MINDIE_PROFILER_READONLY_SQLITE"] == "1"
        argv = tokens[interpreter + 1 :]
        assert argv[:4] == ["-m", "mindie_agent.profiler", "analyze", "--rollup"]
        assert argv[argv.index("--root") + 1] == str(trace)
        assert "--full-range" in argv
        worker = run_owned(
            ProcessSpec(
                argv=(sys.executable, "-B", *argv),
                deadline=Deadline.from_timeout(min(timeout_s, 12)),
                cwd=Path(cwd) if cwd is not None else REPO_ROOT,
                env_overrides=env_overrides,
            )
        )
        assert worker.outcome is OutcomeState.SUCCEEDED, worker.stderr.decode("utf-8", errors="replace")
        assert worker.exit_code == ExitCode.OK
        assert not worker.stdout_truncated
        worker_sizes.append(len(worker.stdout))
        return RemoteExecResult(True, worker.exit_code, worker.stdout.decode(), worker.stderr.decode())

    rem_res = run_inplace_profile_analysis(
        trace,
        host="asc-a3-01",
        full_range=True,
        source="csv",
        top_n=8,
        machines=[RemoteHostCandidate("asc-a3-01", "asc-a3-01", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0)],
        remote_runner=remote_runner,
    )
    assert len(worker_sizes) == 1
    assert 0 < worker_sizes[0] <= 4096
    assert rem_res["schema"] == "mindie-profile-analysis-rollup/1"
    assert rem_res["ok"] is True
    assert rem_res["zero_raw_pull"] is True
    assert rem_res["location"] == "remote"
    assert rem_res["host"] == "asc-a3-01"
    assert rem_res["explicit_window"] == "--full-range"
    assert rem_res["top_kernels"][0]["name"] == "MatMulV3"
    anomaly_codes = {a["code"] for a in rem_res["anomalies"]}
    assert "high_host_bubble" in anomaly_codes
    assert "aicpu_fallback" in anomaly_codes
    assert rem_res["decomposition"]["bubble_pct"] == pytest.approx(30.0, abs=0.5)
    assert rem_res["decomposition"]["aicpu_pct"] == pytest.approx(5.0, abs=0.5)
