# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import pytest
from mindie_agent.coord.cli import _emit_result
from mindie_agent.core.cli_kit import (
    AGENT_TEXT_MAX_BYTES,
    SPILL_TTL_S,
    bound_agent_text_output,
    emit_error_result,
    emit_tool_result,
    fold_head_tail_text,
    sweep_spill_dir,
)
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.result import ToolResult
from mindie_agent.mcp.router import MCPRouter
from mindie_agent.mcp.server import create_server
from mindie_agent.remote.ops_files import build_head_tail_preview

pytestmark = pytest.mark.tier0
LARGE_TEXT = "BEGIN\n" + "中🔧" * 12_000 + "\nEND"


def test_fold_counts_utf8_bytes_and_reuses_remote_preview() -> None:
    text = "A中🔧end"
    preview, truncated, omitted = fold_head_tail_text(text, head_bytes=3, tail_bytes=5)
    assert truncated and omitted == 7
    assert preview.splitlines() == ["A", "... (7 bytes omitted) ...", "end"]
    assert build_head_tail_preview(text, head_bytes=3, tail_bytes=5) == (preview, True, 7)
    assert fold_head_tail_text(text, head_bytes=0, tail_bytes=0)[2] == len(text.encode("utf-8"))
    assert fold_head_tail_text(text, head_bytes=4, tail_bytes=7) == (text, False, 0)


def test_internal_spill_persists_exact_utf8_and_sweeps_only_ephemeral(tmp_path: Path) -> None:
    bounded = bound_agent_text_output(LARGE_TEXT, max_bytes=511, op_id="output/α", data_home=tmp_path)
    assert bounded.truncated and bounded.ephemeral_spill and bounded.full_output_path
    spill = Path(bounded.full_output_path)
    assert spill.parent == tmp_path / "spills"
    original = LARGE_TEXT.encode("utf-8")
    assert spill.read_bytes() == original
    assert bounded.spill and bounded.spill.sha256 == hashlib.sha256(original).hexdigest()
    assert len(bounded.text.encode("utf-8")) <= 511
    assert bounded.text.startswith("BEGIN\n") and bounded.text.endswith("\nEND")
    assert "\ufffd" not in bounded.text
    marker = f"\n... [omitted {bounded.omitted_bytes} bytes · full output saved to {spill} (ephemeral)] ...\n"
    head, tail = bounded.text.split(marker)
    assert bounded.omitted_bytes == len(original) - len((head + tail).encode("utf-8"))
    assert len(head.encode("utf-8")) < len(tail.encode("utf-8"))

    runtime = tmp_path / "campaign.json"
    runtime.write_text("campaign", encoding="utf-8")
    report = spill.parent / "business-report.json"
    report.write_text("report", encoding="utf-8")
    log = spill.parent / "stdout.log"
    log.write_text("runtime log", encoding="utf-8")
    stale = time.time() - SPILL_TTL_S - 10
    for path in (spill, runtime, report, log):
        os.utime(path, (stale, stale))
    assert sweep_spill_dir(data_home=tmp_path) == 1
    assert not spill.exists()
    assert runtime.read_text(encoding="utf-8") == "campaign"
    assert report.read_text(encoding="utf-8") == "report"
    assert log.read_text(encoding="utf-8") == "runtime log"


def test_business_and_read_only_bypass_disk_even_with_an_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "reports" / "capture.json"
    artifact.parent.mkdir()
    content = b'{"status":"complete"}'
    artifact.write_bytes(content)
    storage = tmp_path / "state"
    business = bound_agent_text_output(LARGE_TEXT, artifact_path=artifact, data_home=storage)
    assert business.full_output_path == str(artifact) and business.ephemeral_spill is False
    assert f"{artifact} (retained)" in business.text
    public_payload = json.dumps({"payload": {"summary_path": str(artifact), "log": LARGE_TEXT}}, ensure_ascii=False)
    assert bound_agent_text_output(public_payload, data_home=storage).full_output_path == str(artifact)
    # Even when read_only=True (0 disk writes), an existing Tier-B business artifact path is preserved!
    read_only_biz = bound_agent_text_output(LARGE_TEXT, artifact_path=artifact, read_only=True, data_home=storage)
    assert read_only_biz.truncated and read_only_biz.full_output_path == str(artifact) and read_only_biz.ephemeral_spill is False
    assert f"{artifact} (retained)" in read_only_biz.text
    # Pure read_only=True with no existing artifact folds purely in memory (0 disk writes, full_output_path=None).
    read_only = bound_agent_text_output(LARGE_TEXT, read_only=True, data_home=storage)
    assert read_only.truncated and read_only.full_output_path is None and read_only.ephemeral_spill is False
    assert read_only.text.startswith("BEGIN") and read_only.text.endswith("END")

    exact = "中" * (AGENT_TEXT_MAX_BYTES // 3)
    small = bound_agent_text_output(exact, data_home=storage)
    assert small.text is exact
    assert not small.truncated and small.full_output_path is None
    assert not any(storage.rglob("*"))
    assert set(tmp_path.rglob("*")) == {artifact.parent, artifact}
    assert artifact.read_bytes() == content


def _mcp_tool_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: dict, *, tool: str = "remote_bash",
) -> dict:
    monkeypatch.setattr(MCPRouter, "call_tool", lambda *args, **kwargs: response)
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool}}
    out = io.BytesIO()
    server = create_server(
        cli_host="dsh", surface="all", data_home=tmp_path, enable_update_check=False,
        in_stream=io.BytesIO(json.dumps(req).encode("utf-8") + b"\n"), out_stream=out,
    )
    assert server.serve() == 0
    return json.loads(out.getvalue())["result"]


@pytest.mark.parametrize("is_error", [False, True])
def test_mcp_generic_text_spill_and_verbatim_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_error: bool,
) -> None:
    exact = "中" * (AGENT_TEXT_MAX_BYTES // 3)
    content = [{"type": "text", "text": exact}]
    response = {"content": content, "isError": is_error}
    assert _mcp_tool_result(tmp_path, monkeypatch, response) == response
    assert not (tmp_path / "spills").exists()

    content[0]["text"] = LARGE_TEXT
    result = _mcp_tool_result(tmp_path, monkeypatch, response)
    assert result["isError"] is is_error and result["ephemeral_spill"] is True
    assert Path(result["full_output_path"]).read_bytes() == LARGE_TEXT.encode("utf-8")
    preview = result["content"][0]["text"]
    assert len(preview.encode("utf-8")) <= AGENT_TEXT_MAX_BYTES
    assert preview.startswith("BEGIN") and preview.endswith("END") and "(ephemeral)" in preview


@pytest.mark.parametrize("tool", ["remote_bash", "remote_read"])
def test_mcp_structured_error_with_existing_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str,
) -> None:
    artifact = tmp_path / "existing.json"
    artifact.write_text("original", encoding="utf-8")
    body = {"status": "failed", "error_code": "DEMO", "message": LARGE_TEXT, "summary": {"ok": False},
            "details": {"artifact_path": str(artifact)}}
    response = {"content": [{"type": "text", "text": json.dumps(body, ensure_ascii=False)}], "isError": True}
    result = _mcp_tool_result(tmp_path, monkeypatch, response, tool=tool)
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert len(text.encode("utf-8")) <= AGENT_TEXT_MAX_BYTES
    summary = json.loads(text)
    assert summary["status"] == "failed" and summary["error_code"] == "DEMO"
    assert summary["summary"] == {"ok": False}
    assert summary["message"].startswith("BEGIN") and summary["message"].endswith("END")
    assert summary["truncated"] and summary["continuation_hint"]
    assert summary["full_output_path"] == str(artifact)
    assert summary["ephemeral_spill"] is False and "spill" not in summary
    assert artifact.read_text(encoding="utf-8") == "original"
    assert not (tmp_path / "spills").exists()


def test_mcp_bounds_combined_text_and_preserves_other_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "stdout.log"
    image = {"type": "image", "data": "aW1hZ2U=", "mimeType": "image/png"}
    text = "中" * 5000
    receipt = json.dumps({"artifact_path": str(artifact)})
    response = {"isError": False, "content": [
        {"type": "text", "text": text}, image, {"type": "text", "text": text + "\n" + receipt},
    ]}
    response["content"][-1]["artifact_path"] = str(artifact)
    result = _mcp_tool_result(tmp_path, monkeypatch, response)
    assert result["content"][1:] == [image]
    assert result["full_output_path"] == str(artifact) and result["ephemeral_spill"] is False
    assert result["content"][0]["text"].endswith(receipt)
    assert len(result["content"][0]["text"].encode("utf-8")) <= AGENT_TEXT_MAX_BYTES
    assert not (tmp_path / "spills").exists()


def test_cli_oversized_error_preserves_envelope_and_spills_full_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    out, err = io.StringIO(), io.StringIO()
    assert emit_error_result(RuntimeError(LARGE_TEXT), as_json=True, stdout=out, stderr=err) == 1
    summary = json.loads(out.getvalue())
    assert summary["is_error"] and summary["error_code"] == "RuntimeError" and not err.getvalue()
    assert summary["ephemeral_spill"] is True and summary["truncated"] is True
    path = Path(summary["full_output_path"])
    assert path == Path(summary["spill"]["path"])
    assert json.loads(path.read_text(encoding="utf-8"))["message"] == LARGE_TEXT
    assert summary["message"].startswith("BEGIN") and summary["message"].endswith("END")


def test_cli_and_coord_keep_the_runtime_artifact_path(tmp_path: Path) -> None:
    artifact = tmp_path / "study.json"
    artifact.write_text("study", encoding="utf-8")
    payload = {"artifact_path": str(artifact), "data": LARGE_TEXT}
    result = ToolResult(outcome=OutcomeState.SUCCEEDED, op_id="study", payload=payload)
    cli_out, coord_out = io.StringIO(), io.StringIO()
    assert emit_tool_result(result, as_json=True, stdout=cli_out, data_home=tmp_path) == 0
    _emit_result(payload, as_json=True, human_text="", stdout=coord_out, data_home=tmp_path)
    for output in (cli_out, coord_out):
        summary = json.loads(output.getvalue())
        assert summary["truncated"] and summary["full_output_path"] == str(artifact)
        assert summary["ephemeral_spill"] is False and summary.get("spill") is None
    assert list(tmp_path.iterdir()) == [artifact]
    assert artifact.read_text(encoding="utf-8") == "study"
