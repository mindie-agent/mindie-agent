# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json

import pytest
from mindie_agent.cli import main

pytestmark = pytest.mark.tier0

_CSV = (
    "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
    "0,MatMul,MatMul,AI_CORE,100,100\n"
)


def test_flat_inventory_keeps_rank_file_identity(tmp_path, capsys):
    capture = tmp_path / "capture"
    capture.mkdir()
    names = ["kernel_details_rank2.csv", "kernel_details_rank10.csv"]
    for name in names:
        (capture / name).write_text(_CSV, encoding="utf-8")

    assert main(["profiler", "inventory", "--root", str(tmp_path)]) == 0
    rows = json.loads(capsys.readouterr().out)["ranks"]
    assert [(row["rank_id"], row["rank_index"]) for row in rows] == [("rank_2", 2), ("rank_10", 10)]
    assert [row["files"][0]["basename"] for row in rows] == names
    assert [row["csv_selection_status"] for row in rows] == ["selected", "selected"]


@pytest.mark.parametrize("option, value", [
    ("--shim-lru-max", "0"), ("--shim-lru-max", "9"),
    ("--max-cv-pct", "0"), ("--max-cv-pct", "100"),
])
def test_capture_rejects_out_of_bounds_limits(option, value, capsys):
    assert main(["profiler", "capture", "--dry-run", option, value, "--", "/usr/bin/true"]) == 2
    assert capsys.readouterr().out == ""


def test_fast_plan_reserves_explicit_export_budget(capsys):
    assert main([
        "profiler", "capture", "--gear", "fast", "--dry-run", "--export-timeout-s", "90",
        "--outer-timeout-s", "280", "--shim-lru-max", "8", "--max-cv-pct", "99.5", "--", "/usr/bin/true",
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["executed"] is False
    assert plan["shim_lru_max"] == 8
    assert plan["max_cv_pct"] == 99.5
    assert plan["timeouts"] == {
        "warmup_timeout_s": 120.0, "capture_timeout_s": 60.0, "export_timeout_s": 90.0,
        "cleanup_grace_s": 10.0, "outer_timeout_s": 280.0,
    }


def test_shim_and_acceptance_schemas_are_reachable(capsys):
    assert main(["profiler", "build-shim", "--check", "--schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["command"] == "mindie profiler build-shim"
    assert {"--check", "--schema", "--json"} <= {item["name"] for item in schema["options"]}

    assert main(["profiler", "bench", "acceptance", "--schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["command"] == "mindie profiler bench acceptance"


def test_explicit_step_comparison_binds_scene_and_rejects_different_durations(tmp_path, capsys):
    csv = tmp_path / "kernel_details_rank0.csv"
    csv.write_text(_CSV, encoding="utf-8")
    scene_file = tmp_path / "scene.json"
    scene = {
        "framework": "vllm-ascend", "phase": "decode", "runtime": "9.2.1", "device": "Ascend910B4",
        "model": "qwen3-8b", "shape": {"tokens": 1}, "dtype": "bf16", "input_signature": "same-work",
    }
    scene_file.write_text(json.dumps(scene), encoding="utf-8")
    baseline, candidate = tmp_path / "baseline.json", tmp_path / "candidate.json"
    for output, end in ((baseline, 1100), (candidate, 2100)):
        assert main([
            "profiler", "analyze", "--root", str(csv), "--step-window", f"8=100:{end}",
            "--scene-file", str(scene_file), "--output", str(output),
        ]) == 0
        capsys.readouterr()
    saved_scene = json.loads(baseline.read_text(encoding="utf-8"))["scene"]
    assert {key: saved_scene[key] for key in scene} == scene

    assert main(["profiler", "compare", str(baseline), str(baseline)]) == 0
    assert json.loads(capsys.readouterr().out)["comparable"] is True
    assert main(["profiler", "compare", str(baseline), str(candidate)]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["comparable"] is False
    reason = report["first_reason"]
    assert reason["code"] == "explicit_window_duration_mismatch"
    assert reason["details"] == {
        "step": 8, "rank_id": "rank_0", "baseline_ns": 1_000_000, "candidate_ns": 2_000_000,
    }


def test_simulated_trace_lineage_survives_analysis_and_blocks_export(tmp_path, capsys):
    trace = tmp_path / "trace_view.json"
    trace.write_text(json.dumps({
        "traceEvents": [{"ph": "X", "cat": "kernel", "name": "aicore", "ts": 100, "dur": 1}],
        "simulated": True, "clock_domain": "camodel_simulated",
    }), encoding="utf-8")
    summary = tmp_path / "analysis.json"
    assert main([
        "profiler", "analyze", "--root", str(trace), "--source", "trace", "--window", "99:102",
        "--output", str(summary),
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    report = json.loads(summary.read_text(encoding="utf-8"))
    for document in (receipt, report):
        assert document["simulated"] is True
        assert document["qualification"] == "research_only"
        assert document["evidence"]["clock_domain"] == "camodel_simulated"
    assert report["top_hotspot_kernels"][0]["simulated_device_ms_total"] == 0.001
    for source in (trace, summary):
        assert main(["profiler", "export-sim-case", str(source)]) == 2
        assert "simulated trace cannot be exported as measured hardware evidence" in capsys.readouterr().err


def test_post_profile_action_distinguishes_oversized_ok_from_truncated_tcp():
    import socket
    import threading

    from mindie_agent.profiler.capture.collect import post_profile_action

    def _serve_once(raw_reply: bytes) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _worker():
            try:
                conn, _ = srv.accept()
                conn.recv(4096)
                conn.sendall(raw_reply)
                conn.close()
            finally:
                srv.close()

        threading.Thread(target=_worker, daemon=True).start()
        return port

    # 1. Valid oversized 200 OK body exceeding max_response_bytes stays acknowledged
    big_body = b"x" * 2048
    ok_port = _serve_once(
        f"HTTP/1.1 200 OK\r\nContent-Length: {len(big_body)}\r\nConnection: close\r\n\r\n".encode()
        + big_body
    )
    ok_res = post_profile_action(
        f"http://127.0.0.1:{ok_port}/start",
        action="start_profile",
        execution_id="exec-oversized-trunc-test",
        timeout=5.0,
        max_response_bytes=128,
    )
    assert ok_res["status"] == "ok"
    assert ok_res["http_status"] == 200
    assert ok_res["body_truncated"] is True
    assert ok_res["external_effect"] == "acknowledged"

    # 2. Genuinely truncated TCP body (Content-Length: 50, only 10 bytes sent) -> unknown
    trunc_port = _serve_once(
        b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\nConnection: close\r\n\r\n0123456789"
    )
    trunc_res = post_profile_action(
        f"http://127.0.0.1:{trunc_port}/start",
        action="start_profile",
        execution_id="exec-oversized-trunc-test",
        timeout=5.0,
        max_response_bytes=128,
    )
    assert trunc_res["status"] == "unknown"
    assert trunc_res["external_effect"] == "unknown"
