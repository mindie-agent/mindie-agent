# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P1-5 (multiline PEM stream redaction before clipping)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from mindie_agent.debugger.cli import cmd_triage
from mindie_agent.debugger.triage import (
    build_remote_triage_script,
    triage_ascend_plog,
    triage_bounded_stream,
    triage_stream,
)
from tests.debugger import run_remote_script

_PEM_BODY_SECRETS: tuple[str, ...] = (
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine01SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine02SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine03SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine04SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine05SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine06SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine07SecretDoNotLeak",
    "MIIEpAIBAAKCAQEASyntheticPemBodyLine08SecretDoNotLeak",
)


def _build_pem_followed_by_fault_lines(repeat: int = 1) -> list[str]:
    lines: list[str] = []
    for idx in range(repeat):
        lines.append("-----BEGIN RSA PRIVATE KEY-----")
        lines.extend(_PEM_BODY_SECRETS)
        lines.append("-----END RSA PRIVATE KEY-----")
        lines.append(
            f"2026-11-29 12:00:{idx % 60:02d}.123 [ERROR] [rank_id: {idx % 8}] "
            f"RTS 507015 AICORE_ERROR MTE2 on step {idx} " + ("pad_diag_" * 14)
        )
    return lines


@pytest.mark.tier1
def test_t1p_multiline_pem_body_never_leaks_in_bounded_stream_file_stdout_or_spill(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H1H2 P1-5: PEM body lines MUST be redacted via PemStreamState BEFORE 5-line excerpt clipping."""
    data_home = tmp_path / "data"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))

    # 1. triage_bounded_stream (exact Codex repro: BEGIN falls outside 5-line excerpt!)
    text_single = "\n".join(_build_pem_followed_by_fault_lines(repeat=1)) + "\n"
    rep_bounded = triage_bounded_stream(io.StringIO(text_single))
    assert rep_bounded.status == "diagnosed"
    assert rep_bounded.top_events
    excerpt_blob = "\n".join(rep_bounded.top_events[0].context_excerpt)
    for body_secret in _PEM_BODY_SECRETS:
        assert body_secret not in excerpt_blob, f"triage_bounded_stream leaked PEM body: {body_secret}"
        assert body_secret not in rep_bounded.top_events[0].summary
    assert "[REDACTED:PEM_KEY]" in excerpt_blob

    # 2. triage_stream (splitlines without trailing newlines)
    rep_stream = triage_stream(text_single.splitlines())
    assert rep_stream.status == "diagnosed"
    stream_blob = json.dumps(
        [(e.summary, e.context_excerpt) for e in rep_stream.top_events]
    )
    for body_secret in _PEM_BODY_SECRETS:
        assert body_secret not in stream_blob

    # 3. Unclosed PEM block containing a fault token inside body MUST NOT match or leak!
    unclosed_text = "\n".join(
        [
            "-----BEGIN PRIVATE KEY-----",
            *_PEM_BODY_SECRETS,
            "MIIESecretBodyWithFake507015AICORE_ERROR",
        ]
    ) + "\n"
    rep_unclosed = triage_bounded_stream(io.StringIO(unclosed_text))
    assert rep_unclosed.status == "no_fault_found"
    assert not rep_unclosed.top_events

    # 4. File triage + CLI cmd_triage --json triggering >16 KiB spill file: ZERO leaks in stdout OR spill!
    log_file = tmp_path / "pem_fault_plog.log"
    log_file.write_text("\n".join(_build_pem_followed_by_fault_lines(repeat=28)) + "\n", encoding="utf-8")

    rep_file = triage_ascend_plog(files=[log_file])
    assert rep_file.status == "diagnosed"
    file_blob = json.dumps([(e.summary, e.context_excerpt) for e in rep_file.top_events])
    for body_secret in _PEM_BODY_SECRETS:
        assert body_secret not in file_blob

    rc = cmd_triage(["--file", str(log_file), "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    env = json.loads(captured.out)
    assert env["spill"] is not None, "Expected >16 KiB output to spill"
    spill_text = Path(env["spill"]["path"]).read_text(encoding="utf-8")
    for label, blob in (("stdout", captured.out), ("spill", spill_text)):
        for body_secret in _PEM_BODY_SECRETS:
            assert body_secret not in blob, f"CLI {label} leaked PEM body: {body_secret}"

    # 5. Remote triage script ALSO strips multiline PEM body before 5-line excerpt clipping!
    remote_script = build_remote_triage_script()
    out = run_remote_script(remote_script, {"path": str(log_file)})
    assert out.exit_code == 0
    remote_stdout = out.stdout.decode("utf-8")
    for body_secret in _PEM_BODY_SECRETS:
        assert body_secret not in remote_stdout, f"Remote triage script leaked PEM body: {body_secret}"


@pytest.mark.tier0
def test_t1p_trailing_hyphen_line_not_corrupted_across_lines() -> None:
    """Lines ending with '-' outside a PEM block must not bleed into the next line via carry_tail."""
    lines = [
        "2026-11-29 12:00:00 [INFO] pre-fault line ending with hyphen-",
        "2026-11-29 12:00:01 [ERROR] [rank_id: 0] RTS 507015 AICORE_ERROR MTE2",
    ]
    rep = triage_stream(lines)
    assert rep.status == "diagnosed"
    ev = rep.top_events[0]
    assert ev.context_excerpt[0].endswith("hyphen-")
    assert ev.context_excerpt[1].startswith("2026-11-29 12:00:01")
