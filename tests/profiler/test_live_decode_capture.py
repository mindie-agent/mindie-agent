# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the public streaming trigger against a warmed, dedicated vLLM-Ascend service."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import Request

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.net import build_outbound_opener
from mindie_agent.profiler import capture_decode_requests, inventory_phases
from mindie_agent.profiler.capture.collect import load_receipt
from mindie_agent.profiler.sources.request_timings import read_request_overlap


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1"
    or not all(os.environ.get(f"MINDIE_LIVE_DECODE_{key}") for key in ("URL", "MODEL", "DIR")),
    reason="Set MINDIE_LIVE_NPU=1 and MINDIE_LIVE_DECODE_{URL,MODEL,DIR} for a dedicated warmed server",
)
def test_live_decode_capture_after_stream_progress(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Run on the service host in a lease. The optional raw mode defers parsing until release."""
    from tests.conftest import record_live_npu_case_evidence

    endpoint = os.environ["MINDIE_LIVE_DECODE_URL"].rstrip("/")
    model = os.environ["MINDIE_LIVE_DECODE_MODEL"]
    profile = os.environ["MINDIE_LIVE_DECODE_DIR"]
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    root = Path(profile)

    cli_plan = tmp_path / "capture_http_plan.json"
    rc_cli = cli_main(
        [
            "profiler",
            "capture",
            "http",
            "start",
            "--endpoint",
            endpoint,
            "--delay-iterations",
            "1",
            "--max-iterations",
            "6",
            "--profile-dir",
            str(root),
            "--dry-run",
            "--output",
            str(cli_plan),
        ]
    )
    assert rc_cli == 0
    cli_doc = json.loads(cli_plan.read_text(encoding="utf-8"))
    assert cli_doc["status"] == "dry_run" and cli_doc["action"] == "start"

    before = set(root.rglob("*_ascend_pt"))
    timings = tmp_path / "timings"
    sync = Barrier(2)
    with capture_decode_requests(
        timings, expected_requests=2, endpoint=endpoint, profile_dir=root, max_iterations=6,
        delay_iterations=1, timeout_s=30,
    ) as on_chunk:
        def stream(number: int) -> int:
            http_req = Request(endpoint + "/v1/completions", data=json.dumps({
                "model": model, "prompt": f"Count upwards from {number}.", "max_tokens": 96,
                "stream": True, "return_token_ids": True, "ignore_eos": True, "temperature": 0,
            }).encode(), headers={"Content-Type": "application/json"})
            opener = build_outbound_opener(url=http_req.full_url, allow_loopback_http=True)
            sync.wait(timeout=10)
            tokens = 0
            with opener.open(http_req, timeout=45) as response:
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line.removeprefix(b"data:").strip()
                    if data == b"[DONE]":
                        return tokens
                    event = json.loads(data)
                    assert not event.get("error")
                    for choice in event["choices"]:
                        if ids := choice.get("token_ids"):
                            tokens += len(ids)
                            on_chunk(event["id"], token_count=len(ids))
            pytest.fail("incomplete completion stream")

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(stream, (10, 50))) == [96, 96]
    assert load_receipt(timings / "control.json")["state"] == "closed"
    overlap = read_request_overlap(timings)
    assert overlap.requests == 2 and overlap.wave_output_tokens == 192
    assert overlap.client.delivered_tokens is not None and 0 < overlap.client.delivered_tokens < 192
    new = set(root.rglob("*_ascend_pt")) - before
    assert new, "no new Ascend trace under MINDIE_LIVE_DECODE_DIR"
    for rank in new:
        if os.environ.get("MINDIE_LIVE_DECODE_DEFERRED") == "1":
            assert any(rank.glob("PROF_*/device_*/data/*"))
            assert not list(rank.rglob("ascend_pytorch_profiler*.db"))
        else:
            result = inventory_phases(rank, decode_requests=timings)
            intervals = result["ranks"][0]["intervals"]
            assert any(row["steady_decode_candidate"] for row in intervals)
            assert not any(row["workload"] in {"prefill", "mixed_pd"} for row in intervals)
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="msprof",
        graph_captured=True,
        cli_invoked=True,
    )
