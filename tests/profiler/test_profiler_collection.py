# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Boundary tests for explicit profile-window control.

The HTTP server is a real loopback ``ThreadingHTTPServer``; no service is
started and no Ascend hardware or collection backend is mocked.
"""

from __future__ import annotations

import json
import socket
import socketserver
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from mindie_agent.profiler import ProfilerError, ProfilerUsageError, capture_decode_requests
from mindie_agent.profiler.__main__ import main
from mindie_agent.profiler.capture.collect import (
    ProfileController,
    ProfileWindowInjection,
    check_profile_window,
    load_receipt,
    post_profile_action,
    profile_window_from_serve_args,
)


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        self.server.requests.append({
            "method": "POST",
            "path": urllib.parse.urlsplit(self.path).path,
            "body": body,
            "content_type": self.headers.get("Content-Type"),
        })
        self.server.arrived.set()
        if self.server.delay:
            time.sleep(self.server.delay)
        payload = self.server.payload
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_args: object) -> None:
        pass


class _LoopbackHTTPServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


@pytest.fixture
def control_server():
    server = _LoopbackHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.requests = []
    server.arrived = threading.Event()
    server.payload = b'{"status":"ok"}'
    server.status = 200
    server.delay = 0.0
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _endpoint(server: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_port}"


def test_stream_driven_capture_waits_for_progress_on_every_request(control_server, tmp_path):
    root = tmp_path / "wave"
    with capture_decode_requests(root, expected_requests=2, endpoint=_endpoint(control_server),
                                 profile_dir="./profile", max_iterations=8) as chunk:
        for key in ("early", "early", "late", "late"):
            chunk(key, 2)
        assert not control_server.arrived.is_set()
        chunk("early", 2)
        assert control_server.arrived.wait(3)
        for key in ("late", "early", "late"):
            chunk(key, 2)
    start, stop = control_server.requests
    assert json.loads(start["body"]) == {"max_iterations": 8, "delay_iterations": 0}
    assert stop["path"] == "/stop_profile" and not stop["body"]
    assert "early" not in (root / "profile-requests.json").read_text()
    assert sum(n for row in json.loads((root / "profile-requests.json").read_text())
               for _, n in row["chunks"]) == 16
    assert load_receipt(root / "control.json")["state"] == "closed"


def test_stream_failure_closes_only_an_acknowledged_capture(control_server, tmp_path):
    options = dict(expected_requests=1, endpoint=_endpoint(control_server), profile_dir="./profile", max_iterations=8)
    with pytest.raises(ProfilerUsageError, match="max_iterations"), capture_decode_requests(
        tmp_path / "unbounded", **dict(options, max_iterations=None),
    ):
        pytest.fail("a missing cap must never open a streaming capture")
    with pytest.raises(ProfilerUsageError), capture_decode_requests(tmp_path / "idle", **options) as chunk:
        chunk("first")
    assert not control_server.requests
    with pytest.raises(RuntimeError, match="stream aborted"), capture_decode_requests(tmp_path / "abort", **options) as chunk:
        chunk("first")
        chunk("first")
        assert control_server.arrived.wait(3)
        raise RuntimeError("stream aborted")
    assert [item["path"] for item in control_server.requests] == ["/start_profile", "/stop_profile"]
    assert not (tmp_path / "abort" / "profile-requests.json").exists()
    control_server.arrived.clear()
    control_server.status = 400
    with pytest.raises(ProfilerError, match="start_profile failed"), capture_decode_requests(
        tmp_path / "reject", **options,
    ) as chunk:
        chunk("first")
        chunk("first")
        assert control_server.arrived.wait(3)
    assert [item["path"] for item in control_server.requests[2:]] == ["/start_profile"]


@pytest.mark.parametrize("stateful", [False, True])
def test_vllm_start_limits_reach_wire_and_receipt(control_server, tmp_path, capsys, stateful):
    receipt = tmp_path / "control.json"
    args = ["--endpoint", _endpoint(control_server)] + (["--receipt", str(receipt)] if stateful else [])
    limits = {"delay_iterations": 0, "max_iterations": 12}
    start = ["capture", "http", "start", *args, "--delay-iterations", "0", "--max-iterations", "12"]
    assert main([*start, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["requested_iterations"] == limits
    assert not control_server.requests and not receipt.exists()
    assert main(start) == 0
    assert json.loads(capsys.readouterr().out)["requested_iterations"] == limits
    assert main(["capture", "http", "stop", *args]) == 0
    assert "requested_iterations" not in json.loads(capsys.readouterr().out)
    first, last = control_server.requests
    assert first["path"] == "/start_profile" and json.loads(first["body"]) == limits
    assert last["path"] == "/stop_profile" and last["body"] == b""
    assert receipt.exists() is stateful
    saved = load_receipt(receipt)["actions"][0]["requested_iterations"] if stateful else None
    assert saved == (limits if stateful else None)


@pytest.mark.parametrize(("action", "flag", "value"), [
    ("start", "--delay-iterations", "-1"), ("start", "--max-iterations", "0"), ("stop", "--max-iterations", "1"),
])
def test_invalid_iteration_limits_never_dispatch(control_server, tmp_path, action, flag, value):
    receipt = tmp_path / "control.json"
    assert main(["capture", "http", action, "--endpoint", _endpoint(control_server),
                 "--receipt", str(receipt), flag, value]) == 2
    assert not control_server.requests and not receipt.exists()


@pytest.mark.parametrize("declaration", [{"ok": False}, {"success": False}, {"status": " FaIlEd "}, {"status": "ERROR"}])
def test_http_200_failure_redacts_body_in_stdout_and_receipt(control_server, tmp_path, capsys, declaration):
    control_server.payload = json.dumps({
        **declaration,
        "token": "audit-token",
        "nested": [{"api_key": "a", "authorization": "Bearer audit-bearer"}],
        "detail": "password=audit-password",
    }).encode()
    output = tmp_path / "http.json"
    assert main(["capture", "http", "start", "--endpoint", _endpoint(control_server), "--output", str(output)]) == 1
    receipts = [json.loads(capsys.readouterr().out), json.loads(output.read_text())]
    for receipt in receipts:
        assert receipt["status"] == "failed"
        assert receipt["http_status"] == 200
        assert receipt["request_dispatched"] is True
        assert receipt["error_reason"] == "http_body_failure:start_profile response declared failure"
        body = json.loads(receipt["body_excerpt"])
        for key, value in declaration.items():
            assert body[key] == value
        assert body["token"] == "[REDACTED:SECRET]"
        assert body["nested"] == [{"api_key": "[REDACTED:SECRET]", "authorization": "[REDACTED:SECRET]"}]
        assert body["detail"] == "password=[REDACTED:SECRET]"
    assert len(control_server.requests) == 1


def test_post_profile_action_redacts_camel_case_credentials(control_server):
    credentials = dict.fromkeys(
        ("accessToken", "authToken", "refreshToken", "clientSecret", "apiSecret", "idToken", "sessionToken"),
        "audit-secret",
    )
    control_server.payload = json.dumps({
        "ok": True, "nested": [credentials], "detail": "accessToken=audit-detail",
        "tokenizer": "vocab.json", "max_tokens": 32,
    }).encode()
    result = post_profile_action(_endpoint(control_server), "start_profile", execution_id="exec-1")
    assert result["status"] == "ok"
    assert "audit-" not in json.dumps(result)
    assert json.loads(result["body"]) == {
        "ok": True, "nested": [dict.fromkeys(credentials, "[REDACTED:SECRET]")],
        "detail": "accessToken=[REDACTED:SECRET]", "tokenizer": "vocab.json", "max_tokens": 32,
    }


@pytest.mark.parametrize("declaration", [{"OK": False}, {"Success": False}, {"STATUS": " Error "}, {"status": "FAILED"}])
def test_post_profile_action_rejects_bounded_failure_prefix(control_server, declaration):
    control_server.payload = json.dumps({**declaration, "accessToken": "audit-secret" * 200}).encode()
    result = post_profile_action(
        _endpoint(control_server), "start_profile", execution_id="exec-1", max_response_bytes=128,
    )
    assert result["http_status"] == 200
    assert result["status"] == "failed"
    assert result["external_effect"] == "rejected"
    assert result["error"]["code"] == "http_body_failure"
    assert result["body_truncated"] is True
    assert result["body"] == ""
    assert "audit-secret" not in json.dumps(result)


def _injection(server: ThreadingHTTPServer, **overrides: object) -> ProfileWindowInjection:
    values: dict[str, object] = {
        "enabled": True,
        "framework": "vllm",
        "profiler": "torch",
        "profile_dir": "./vllm_profile",
        "endpoint": _endpoint(server),
        "execution_id": "exec-1",
        "api_server_count": 1,
        "source": "serve_args",
    }
    values.update(overrides)
    return ProfileWindowInjection(**values)


def test_start_stop_post_explicit_endpoints_and_persist_receipt(control_server, tmp_path: Path):
    receipt = tmp_path / "window.json"
    controller = ProfileController(_injection(control_server), timeout=2.0, receipt_path=receipt)
    assert control_server.requests == []
    assert controller.state == "closed"

    started = controller.start()
    assert started["status"] == "ok"
    assert started["http_status"] == 200
    assert started["sent"] is True
    assert started["external_effect"] == "acknowledged"
    assert started["reconcile"] is None
    assert controller.state == "open"

    stopped = controller.stop()
    assert stopped["status"] == "ok"
    assert stopped["action"] == "stop_profile"
    assert controller.state == "closed"

    assert [(item["path"], item["method"]) for item in control_server.requests] == [
        ("/start_profile", "POST"),
        ("/stop_profile", "POST"),
    ]
    assert all(item["content_type"] == "application/json" for item in control_server.requests)
    assert all(item["body"] == b"" for item in control_server.requests)

    on_disk = load_receipt(receipt)
    assert on_disk["schema_version"] == "mindie-profiler-window/1"
    assert on_disk["state"] == "closed"
    assert on_disk["pending_unknown"] is None
    assert len(on_disk["actions"]) == 2
    assert on_disk["window_check"]["ok"] is True


def test_receipt_resume_preserves_open_state_and_reconciles(control_server, tmp_path: Path):
    receipt = tmp_path / "window.json"
    first = ProfileController(_injection(control_server), timeout=2.0, receipt_path=receipt)
    assert first.start()["status"] == "ok"
    resumed = ProfileController.from_receipt(receipt, timeout=2.0)
    assert resumed.state == "open"
    assert resumed.window.execution_id == "exec-1"
    assert resumed.stop()["status"] == "ok"
    assert len(control_server.requests) == 2


def test_timeout_is_unknown_keeps_identity_and_blocks_blind_retry(control_server, tmp_path: Path):
    control_server.delay = 0.5
    controller = ProfileController(
        _injection(control_server), timeout=0.05, receipt_path=tmp_path / "window.json"
    )
    started = controller.start()
    assert started["status"] == "unknown"
    assert started["sent"] is True
    assert started["external_effect"] == "unknown"
    assert started["error"]["code"] == "request_timeout"
    identity = started["reconcile"]
    assert identity["request_id"] == started["request_id"]
    assert identity["action"] == "start_profile"
    assert identity["execution_id"] == "exec-1"
    assert identity["endpoint"] == _endpoint(control_server)
    assert controller.state == "unknown"
    assert len(control_server.requests) == 1
    pending = load_receipt(tmp_path / "window.json")
    assert pending["state"] == "unknown"
    assert pending["pending_unknown"]["request_id"] == started["request_id"]

    blocked = controller.start()
    assert blocked["status"] == "failed"
    assert blocked["sent"] is False
    assert blocked["error"]["code"] == "needs_reconciliation"
    assert blocked["pending_request_id"] == started["request_id"]
    assert len(control_server.requests) == 1

    blocked_stop = controller.stop()
    assert blocked_stop["status"] == "failed"
    assert blocked_stop["error"]["code"] == "needs_reconciliation"
    assert len(control_server.requests) == 1

    control_server.delay = 0.0
    resolved = controller.reconcile("open", evidence="trace directory for the execution appeared")
    assert resolved["status"] == "ok"
    assert resolved["resolved_state"] == "open"
    assert controller.pending_unknown is None
    assert controller.state == "open"

    stopped = controller.stop()
    assert stopped["status"] == "ok"
    assert len(control_server.requests) == 2


def test_http_rejection_is_failed_and_never_opens_window(control_server):
    control_server.status = 503
    controller = ProfileController(_injection(control_server), timeout=2.0)
    started = controller.start()
    assert started["status"] == "failed"
    assert started["http_status"] == 503
    assert started["sent"] is True
    assert started["external_effect"] == "rejected"
    assert started["reconcile"] is None
    assert started["error"]["code"] == "http_rejected"
    assert controller.state == "closed"

    stopped = controller.stop()
    assert stopped["status"] == "failed"
    assert stopped["sent"] is False
    assert stopped["error"]["code"] == "window_not_open"
    assert len(control_server.requests) == 1


def test_unavailable_endpoint_is_failed_before_send():
    # Reserve the port without listening so another process cannot take it.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        injection = ProfileWindowInjection(
            enabled=True,
            framework="vllm",
            profiler="torch",
            profile_dir="./vllm_profile",
            endpoint=f"http://127.0.0.1:{port}",
            execution_id="exec-refused",
            source="serve_args",
        )
        controller = ProfileController(injection, timeout=0.5)
        result = controller.start()
    assert result["status"] == "failed"
    assert result["sent"] is False
    assert result["external_effect"] == "none"
    # Winsock may exhaust the connect budget before returning refusal. Both
    # outcomes prove that no profiling request reached an external service.
    assert result["error"]["code"] in {"connect_failed", "connect_timeout"}


def test_missing_framework_injection_never_contacts_endpoint(control_server):
    controller = ProfileController(_injection(control_server, enabled=False), timeout=2.0)
    assert controller.ready is False
    result = controller.start()
    assert result["status"] == "failed"
    assert result["sent"] is False
    assert result["error"]["code"] == "profile_window_unavailable"
    assert control_server.requests == []

    check = check_profile_window(_injection(control_server, profile_dir=""))
    assert check["ok"] is False
    assert {item["code"] for item in check["issues"]} >= {"profile_dir_missing"}


def test_stop_requires_a_window_this_controller_opened(control_server):
    controller = ProfileController(_injection(control_server), timeout=2.0)
    result = controller.stop()
    assert result["status"] == "failed"
    assert result["error"]["code"] == "window_not_open"
    assert control_server.requests == []


def test_framework_injection_is_derived_from_serve_args_and_environment(monkeypatch):
    endpoint = "http://127.0.0.1:9999"
    config = json.dumps({"profiler": "torch", "torch_profiler_dir": "./traces"})
    injection = profile_window_from_serve_args(
        ["--profiler-config", config, "--api-server-count", "2"],
        endpoint=endpoint,
        execution_id="exec-args",
    )
    assert injection.enabled is True
    assert injection.profile_dir == "./traces"
    assert injection.api_server_count == 2
    assert injection.source == "serve_args"
    check = check_profile_window(injection)
    assert check["ok"] is True
    assert {item["code"] for item in check["warnings"]} == {"multi_api_server_routing"}

    text_config = json.dumps({"profiler": "torch", "torch_profiler_dir": "./traces", "export_type": "text"})
    text_injection = profile_window_from_serve_args(
        ["--profiler-config", text_config], endpoint=endpoint, execution_id="exec-text"
    )
    assert text_injection.export_type == "text"
    assert "db_export_not_declared" in {item["code"] for item in check_profile_window(text_injection)["warnings"]}

    invalid = profile_window_from_serve_args(
        ["--profiler-config", "{"], endpoint=endpoint, execution_id="exec-bad"
    )
    assert invalid.enabled is False
    assert invalid.source == "serve_args_invalid"

    monkeypatch.setenv("VLLM_TORCH_PROFILER_DIR", "/tmp/injected")
    from_env = profile_window_from_serve_args([], endpoint=endpoint, execution_id="exec-env")
    assert from_env.enabled is True
    assert from_env.profile_dir == "/tmp/injected"
    assert from_env.source == "environment"

    absent = profile_window_from_serve_args([], endpoint=endpoint, execution_id="exec-none", environ={})
    assert absent.enabled is False
    assert check_profile_window(absent)["issues"][0]["code"] == "window_not_enabled"


def test_xllm_profile_window_detection_from_serve_args_and_mspti_env():
    endpoint = "http://127.0.0.1:9999"
    xllm_env = {
        "USE_MSPTI": "1",
        "LLM_MSTX_RANGE": "forward_step",
        "XLLM_PROFILER_DIR": "/tmp/xllm_mspti_traces",
    }
    inj = profile_window_from_serve_args(
        ["xllm", "--model", "/models/DeepSeek-R1"],
        endpoint=endpoint,
        execution_id="exec-xllm",
        environ=xllm_env,
    )
    assert inj.enabled is True
    assert inj.framework == "xllm"
    assert inj.profiler == "mspti"
    assert inj.profile_dir == "/tmp/xllm_mspti_traces"
    assert inj.export_type == "db"
    assert check_profile_window(inj)["ok"] is True

    # Non-executable path arguments like --model /data/xllm do not hijack vLLM commands
    vllm_with_xllm_path = profile_window_from_serve_args(
        ["vllm", "serve", "--model", "/data/xllm", "--profiler-config", '{"profiler":"torch","torch_profiler_dir":"./vllm_prof"}'],
        endpoint=endpoint,
        execution_id="exec-vllm-path",
        environ={},
    )
    assert vllm_with_xllm_path.framework == "vllm"
    assert vllm_with_xllm_path.enabled is True
    assert vllm_with_xllm_path.profile_dir == "./vllm_prof"


