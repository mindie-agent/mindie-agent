# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MCP sim workflow transport, admission, progress and artifact contracts."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import socket
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.mcp import server as mcp
from mindie_agent.mcp.api import SurfaceMode

pytestmark = pytest.mark.tier1


def _call(
    subcommand: str, *,
    request_id: str | int = 1, token: str | int | None = None, **params: Any,
) -> dict[str, Any]:
    call = {
        "name": "mindie_workflow",
        "arguments": {"action": "start", "workflow": "sim", "params": {"subcommand": subcommand, **params}},
    }
    if token is not None:
        call["_meta"] = {"progressToken": token}
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": call}


def _roundtrip(
    request: dict[str, Any], data_home: Path, *, framing: mcp.FramingMode = "jsonl",
    surface: SurfaceMode = "workflow",
) -> list[dict[str, Any]]:
    raw = _encode_request(request, framing)
    out = io.BytesIO()
    assert mcp.create_server(
        cli_host="codex", surface=surface, data_home=data_home, in_stream=io.BytesIO(raw),
        out_stream=out, enable_update_check=False, eof_drain_s=20,
    ).serve() == 0
    out.seek(0)
    frames = []
    while out.tell() < len(out.getbuffer()):
        frames.append(_read_frame(out, framing))
    if request.get("method") == "tools/call":
        assert all(len(frame) <= 8_192 for frame in frames if "id" in json.loads(frame))
    return [json.loads(frame) for frame in frames]


def _encode_request(request: dict[str, Any], framing: mcp.FramingMode) -> bytes:
    payload = json.dumps(request).encode()
    if framing == "jsonl":
        return payload + b"\n"
    return f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload


def _read_frame(stream: BinaryIO, framing: mcp.FramingMode) -> bytes:
    line = stream.readline()
    assert line, "MCP closed stdout before delivering a reply"
    if framing == "jsonl":
        assert line.endswith(b"\n")
        return line.rstrip(b"\n")
    name, value = line.split(b":", 1)
    assert name == b"Content-Length" and stream.readline() == b"\r\n"
    size = int(value)
    frame = stream.read(size)
    assert len(frame) == size
    return frame


def _result(messages: list[dict[str, Any]], *, is_error: bool = False) -> dict[str, Any]:
    result = messages[-1]["result"]
    assert result["isError"] is is_error, result
    return json.loads(result["content"][0]["text"])


def _publish(data_home: Path, content: bytes) -> tuple[Path, dict[str, Any]]:
    generation = data_home / "sim" / ".runs" / "test-run"
    generation.mkdir(parents=True)
    descriptor = {
        "role": "trace_view", "rel_path": "trace_view.json", "artifact_id": "artifact://test-run/trace_view",
        "bytes_written": len(content), "sha256": hashlib.sha256(content).hexdigest(),
    }
    (generation / descriptor["rel_path"]).write_bytes(content)
    _manifest(generation, descriptor)
    return generation, descriptor


def _manifest(generation: Path, descriptor: dict[str, Any]) -> None:
    (generation / "artifact_manifest.json").write_text(
        json.dumps({"schema": "mindie-sim.artifact-set/1", "run_id": generation.name, "artifacts": [descriptor]}),
        encoding="utf-8",
    )


def _read_request(descriptor: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return _call("read_artifact", **{
        "artifact_id": descriptor["artifact_id"], "expected_sha256": descriptor["sha256"], **overrides,
    })


def _read_result(
    data_home: Path, descriptor: dict[str, Any], *, framing: mcp.FramingMode = "jsonl",
) -> bytes:
    restored = bytearray()
    total = descriptor["bytes_written"]
    while len(restored) < total:
        request = _read_request(descriptor, offset=len(restored))
        piece = _result(_roundtrip(request, data_home, framing=framing))
        assert piece["artifact_id"] == descriptor["artifact_id"]
        assert piece["sha256"] == descriptor["sha256"] and piece["total_bytes"] == total
        assert piece["offset"] == len(restored) and piece["encoding"] == "base64"
        data = base64.b64decode(piece["data"], validate=True)
        assert 0 < len(data) == piece["length"] <= 4096
        restored.extend(data)
        assert piece["next_offset"] == len(restored) <= total
        assert piece["eof"] is (len(restored) == total)
    assert len(restored) == total and hashlib.sha256(restored).hexdigest() == descriptor["sha256"]
    return bytes(restored)


def test_schema_and_cold_native_catalog_call(tmp_path: Path) -> None:
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    tools = _roundtrip(request, tmp_path, surface="workflow")[0]["result"]["tools"]
    assert len(json.dumps({"tools": tools}, separators=(",", ":")).encode()) <= 450
    assert len(tools) == 1
    schema = tools[0]["inputSchema"]
    assert schema["required"] == ["action"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"action", "workflow", "campaign_id", "params"}
    assert schema["properties"]["workflow"]["enum"][-1] == "sim"
    assert len(_roundtrip(request, tmp_path, surface="all")[0]["result"]["tools"]) == 11

    # Call the installed CLI route through a fresh server without initialize, _meta or a campaign.
    reply = _result(_roundtrip(_call("catalog", hardware=True), tmp_path))
    assert reply["subcommand"] == "catalog" and reply["exit_code"] == 0
    assert reply.get("hardware") or reply.get("payload", {}).get("hardware") or reply.get("artifact")
    assert not (tmp_path / "campaigns").exists()
    assert _result(_roundtrip(_call("catalog"), tmp_path, surface="all"), is_error=True)["error_code"] == "unknown_tool"


@pytest.mark.parametrize(("subcommand", "params"), [
    ("size-xpyd", {"num_devices": 8}),
    ("compare-launch", {"baseline": "serve.sh"}),
])
def test_removed_sim_commands_are_unadvertised_and_rejected(
    tmp_path: Path, subcommand: str, params: dict[str, Any],
) -> None:
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    tool, = _roundtrip(request, tmp_path)[0]["result"]["tools"]
    assert subcommand not in mcp._SIM_POSITIONALS
    assert subcommand not in json.dumps(tool)

    reply = _result(_roundtrip(_call(subcommand, **params), tmp_path), is_error=True)
    assert reply["error_code"] == "invalid_argument"
    assert reply["message"] == "Select a supported sim params.subcommand."


def test_stdio_dispatch_records_operational_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostics = tmp_path / "diagnostics"
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diagnostics))
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")

    def serve(*requests: dict[str, Any]) -> dict[int, dict[str, Any]]:
        replies = {}
        with closing(spawn_owned(SpawnSpec(
            (sys.executable, "-B", "-m", "mindie_agent", "mcp", "--host", "codex", "--surface", "workflow"),
        ))) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            for request in requests:
                proc.stdin.write(json.dumps(request).encode() + b"\n")
                proc.stdin.flush()
                frame = json.loads(proc.stdout.readline())
                assert frame["id"] == request["id"]
                replies[frame["id"]] = frame["result"]
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0
        return replies

    read = _call("read_artifact", request_id=2, artifact_id="artifact://missing/trace_view", expected_sha256="0" * 64)
    serve({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, read)
    assert not diagnostics.exists()

    results = serve(_call("catalog", name="qwen3-32b"), _call("predict", request_id=2))
    assert not results[1]["isError"] and results[2]["isError"]
    slow = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "mindie_agent", "diag", "slow", "--surface", "mcp", "--threshold-ms", "0", "--json"),
        Deadline.from_timeout(10),
    ))
    assert slow.exit_code == 0, slow.stderr.decode()
    items = json.loads(slow.stdout)["items"]
    assert len(items) == 2
    assert {item["outcome"] for item in items} == {"succeeded", "failed"}
    for item in items:
        assert item["surface"] == "mcp" and item["command_or_tool"] == "mindie_workflow"
        assert item["slow_threshold_ms"] > 0
        assert 0 < item["phase_timings_ms"]["dispatch"] <= item["total_ms"]


@pytest.mark.parametrize(
    ("subcommand", "params", "error_code"),
    [
        ("catalog", {"name": "qwen3-32b"}, None),
        ("predict", {"model": "qwen3-32b", "hardware": "a5", "layers": 2, "bs": 1, "ctx": 128}, None),
        ("explain", {"model": "qwen3-32b", "hardware": "a5", "layers": 2, "bs": 1, "ctx": 128}, None),
        ("compare", {"model": "qwen3-32b", "hardware": "a5", "layers": 2, "bs": 1, "ctx": 128, "arm": ["eager:opt.graph_capture=eager"]}, None),
        ("calibrate", {"sku": "Ascend950DT_9582"}, None),
        ("predict", {}, "INVALID_ARGUMENTS"),
        ("compare", {"model": "qwen3-32b", "hardware": "a5"}, "INVALID_ARGUMENTS"),
        ("reconcile", {"model": "qwen3-32b", "hardware": "a5"}, "INVALID_ARGUMENTS"),
    ],
)
def test_command_dispatch(
    tmp_path: Path, subcommand: str, params: dict[str, Any], error_code: str | None,
) -> None:
    reply = _result(_roundtrip(_call(subcommand, **params), tmp_path), is_error=error_code is not None)
    assert reply["subcommand"] == subcommand
    if error_code is not None:
        assert reply["exit_code"] == 2
        assert reply["error_code"] == error_code
    else:
        assert reply["exit_code"] == 0
        if reply.get("truncated"):
            restored = json.loads(_read_result(tmp_path, reply["artifact"]))
            assert restored["exit_code"] == 0
            payload = restored["payload"]
        else:
            payload = reply["payload"]
        if subcommand == "catalog":
            assert payload["name"] == "qwen3-32b" and payload["layers"] == 64
        elif subcommand == "predict":
            assert payload["schema"] == "mindie-sim.predict-step/2" and payload["span_ns"] > 0
        elif subcommand == "explain":
            assert payload["schema"] == "mindie-sim.explain/2" and payload["prediction"]["span_ns"] > 0
        elif subcommand == "compare":
            assert payload["schema"] == "mindie-sim.compare/2" and len(payload["arms"]) == 1
        elif subcommand == "calibrate":
            assert payload["schema"] == "mindie-sim.calibrate-status/2"
    assert not (tmp_path / "campaigns").exists()


@pytest.mark.parametrize("framing", ["jsonl", "content-length"])
def test_bounded_range_reads_and_opaque_spill(
    tmp_path: Path, framing: mcp.FramingMode,
) -> None:
    request_id = "\x01" * 256
    frames = _roundtrip(
        _call("catalog", models=True, hardware=True, presets=True, quant=True, request_id=request_id),
        tmp_path,
        framing=framing,
    )
    assert frames[-1]["id"] == request_id
    reply = _result(frames)
    assert reply["subcommand"] == "catalog" and reply["exit_code"] == 0 and reply["truncated"]
    descriptor = reply["artifact"]
    assert set(descriptor) == {"artifact_id", "role", "sha256", "bytes_written"}
    assert descriptor["artifact_id"].startswith("artifact://")
    restored = _read_result(tmp_path, descriptor, framing=framing)
    stored, = (tmp_path / "sim" / ".runs").glob("*/result.json")
    assert restored == stored.read_bytes()
    restored_doc = json.loads(restored)
    payload = restored_doc["payload"]
    if restored_doc.get("spill"):
        spill_path = Path(restored_doc["spill"]["path"])
        payload = json.loads(spill_path.read_bytes())
    assert any(entry["sku"] == "Ascend950DT_9582" for entry in payload["hardware"])


def test_artifact_range_and_integrity(tmp_path: Path) -> None:
    content = bytes(range(256)) * 40
    generation, descriptor = _publish(tmp_path, content)
    offset = 3991
    piece = _result(_roundtrip(_read_request(descriptor, offset=offset, length=4096), tmp_path))
    assert base64.b64decode(piece["data"]) == content[offset:offset + 4096]
    assert piece["next_offset"] == offset + 4096
    eof = _result(_roundtrip(_read_request(descriptor, offset=len(content)), tmp_path))
    assert eof["eof"] and eof["length"] == 0
    for params, code in [
        ({"offset": len(content) + 1}, "invalid_artifact_range"),
        ({"offset": True}, "invalid_artifact_range"),
        ({"length": 4097}, "invalid_artifact_range"),
        ({"length": 0}, "invalid_artifact_range"),
        ({"expected_sha256": None}, "invalid_argument"),
        ({"expected_sha256": "0" * 64}, "artifact_digest_mismatch"),
    ]:
        rejected = _result(_roundtrip(_read_request(descriptor, **params), tmp_path), is_error=True)
        assert rejected["error_code"] == code and "data" not in rejected
    (generation / descriptor["rel_path"]).write_bytes(content[:-1] + b"x")
    rejected = _result(_roundtrip(_read_request(descriptor, length=1), tmp_path), is_error=True)
    assert rejected["error_code"] == "artifact_digest_mismatch"
    assert "data" not in rejected


def test_oversized_artifact_reply_requires_smaller_range(tmp_path: Path) -> None:
    _, descriptor = _publish(tmp_path, b"x" * 4096)
    # A lone surrogate forces ASCII serialization, escaping every astral character in the ID.
    request_id = "\ud800" + "\U0001f680" * 255
    frames = _roundtrip(_read_request(descriptor, request_id=request_id), tmp_path)
    assert frames[-1]["id"] == request_id
    rejected = _result(frames, is_error=True)
    assert rejected["error_code"] == "invalid_artifact_range"
    assert "data" not in rejected
    piece = _result(_roundtrip(_read_request(descriptor, length=1, request_id=request_id), tmp_path))
    assert base64.b64decode(piece["data"]) == b"x"


def test_request_id_is_bounded_before_sim_dispatch(tmp_path: Path) -> None:
    frames = _roundtrip(_call("catalog", request_id=1 << 64), tmp_path)
    assert frames == [{"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request id"}}]
    assert mcp._valid_request_id(-(2**64 - 1))
    assert not mcp._valid_request_id(10**3000)


def test_sim_reply_bound_preserves_jsonrpc_error(tmp_path: Path) -> None:
    frame = mcp._jsonrpc_error(1, -32603, "x" * mcp._SIM_REPLY_MAX_BYTES)
    assert mcp._bounded_sim_message(frame, tmp_path, allow_spill=False, read_artifact=True) == frame


def test_reads_root_manifest_without_a_self_descriptor(tmp_path: Path) -> None:
    generation, descriptor = _publish(tmp_path, b"trace bytes")
    manifest = (generation / "artifact_manifest.json").read_bytes()
    request = _read_request(
        descriptor, artifact_id="artifact://test-run/artifact_manifest",
        expected_sha256=hashlib.sha256(manifest).hexdigest(),
    )
    result = _result(_roundtrip(request, tmp_path))
    assert result["eof"] and base64.b64decode(result["data"]) == manifest


@pytest.mark.parametrize("uri", [
    "../outside", "artifact://../trace_view", "artifact://test-run/../trace_view",
    "artifact://test-run/%2e%2e", "artifact://test-run\\escape/trace_view",
    "artifact://test-run/trace_view?path=/elsewhere", "artifact://test-run/trace_view#fragment",
])
def test_rejects_nonopaque_handles(tmp_path: Path, uri: str) -> None:
    rejected = _result(_roundtrip(_call("read_artifact", artifact_id=uri, expected_sha256="0" * 64), tmp_path),
                       is_error=True)
    assert rejected["error_code"] == "invalid_artifact_id"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("relative", ["../../../outside.json", "/outside.json", "C:/outside.json", "dir\\secret"])
def test_manifest_cannot_escape_its_generation(tmp_path: Path, relative: str) -> None:
    generation, descriptor = _publish(tmp_path, b"private")
    (tmp_path / "outside.json").write_bytes(b"private")
    _manifest(generation, {**descriptor, "rel_path": relative})
    rejected = _result(_roundtrip(_read_request(descriptor), tmp_path), is_error=True)
    assert rejected["error_code"] == "artifact_not_readable"


@pytest.mark.parametrize("component", ["sim", ".runs", "test-run", "nested", "artifact_manifest.json", "trace_view.json"])
def test_rejects_symlinks_at_every_level(tmp_path: Path, component: str) -> None:
    data_home = tmp_path / "store"
    generation, descriptor = _publish(data_home, b"private")
    if component == "nested":
        nested = generation / component
        nested.mkdir()
        (generation / "trace_view.json").rename(nested / "trace_view.json")
        _manifest(generation, {**descriptor, "rel_path": "nested/trace_view.json"})
    path = next(p for p in data_home.rglob("*") if p.name == component)
    outside = tmp_path / "elsewhere"
    path.rename(outside)
    try:
        path.symlink_to(outside, target_is_directory=outside.is_dir())
    except TimeoutError:
        raise
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable")
    rejected = _result(_roundtrip(_read_request(descriptor), data_home), is_error=True)
    assert rejected["error_code"] == "artifact_not_readable"
    assert "data" not in rejected


def test_sim_child_uses_explicit_data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "ambient"))
    result = _result(_roundtrip(
        _call("catalog", models=True, hardware=True, presets=True, quant=True),
        Path("explicit"),
    ))
    assert result["exit_code"] == 0
    assert (tmp_path / "explicit" / "sim" / ".runs").is_dir()
    assert not (tmp_path / "ambient" / "spills").exists()
    assert not (tmp_path / "ambient" / "sim").exists()


def test_sim_watchdog_allows_partial_budget_receipt(tmp_path: Path) -> None:
    budget_s = 0.000001
    result = _result(_roundtrip(_call(
        "sweep", model="qwen3-32b", hardware="a5", layers=2, ctx=128,
        batch_grid="1,2,4,8", budget_s=budget_s, stdout_only=True,
    ), tmp_path), is_error=True)
    assert result["exit_code"] == 3 and result["error_code"] == "SIM_BUDGET_EXHAUSTED"
    receipt = result["payload"]["coverage_receipt"]
    assert receipt["status"] == "partial_budget_exceeded" and receipt["budget_exceeded"] is True
    assert receipt["budget_s"] == budget_s and receipt["elapsed_s"] >= budget_s
    assert receipt["completed_candidates"] < receipt["total_candidates"]


@pytest.mark.parametrize("params", [
    {"budget_s": 0}, {"budget_s": -1}, {"budget_s": float("inf")}, {"budget_s": float("nan")},
    {"budget_s": True}, {"budget_s": "5"}, {"budget_s": None}, {"allow_slow_local": "true"},
    {"budget_s": 610.1}, {"budget_s": 900},
])
def test_invalid_safety_controls_stop_before_spawn(tmp_path: Path, params: dict[str, Any]) -> None:
    result = _result(_roundtrip(_call("sweep", **params), tmp_path), is_error=True)
    assert result["error_code"] == "invalid_argument"
    assert f"params.{next(iter(params))}" in result["message"]
    assert "subcommand" not in result and "exit_code" not in result
    assert not (tmp_path / "sim").exists()


def test_heartbeat_parser_recovers_after_bad_stderr_lines() -> None:
    heartbeat = {
        "schema": "mindie-sim-heartbeat/1", "stage": "sweep:search", "completed": 2, "total": 12,
        "elapsed_s": 5.1, "eta_s": 12, "active_workers": 2, "rss_mb": 123,
        "c11_active": True, "heartbeat_ts": 1796154200.5,
    }
    final_heartbeat = {**heartbeat, "stage": "", "total": None, "elapsed_s": 10.2}
    stderr = b"\n".join((
        b"diagnostic", b"x" * 5000, b'{"schema":',
        json.dumps({**heartbeat, "stage": "unsupported stage"}).encode(),
        json.dumps({**heartbeat, "unexpected": "discarded"}).encode(),
        json.dumps(final_heartbeat).encode(), b"",
    ))
    notifications: list[dict[str, Any]] = []
    consume = mcp._SimHeartbeatLines(notifications.append)
    writer, reader = socket.socketpair()
    with writer, reader:
        writer.sendall(stderr)
        writer.shutdown(socket.SHUT_WR)
        for chunk in iter(lambda: reader.recv(17), b""):
            consume(chunk)
    assert notifications == [heartbeat, final_heartbeat]
