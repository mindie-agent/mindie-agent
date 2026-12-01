# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

'RT2 closure CLI contract tests for `mindie_agent.profiler.cli` (RT-P2-007/009/010/016/020/021/023).'

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mindie_agent.profiler.__main__ import main

_FORBIDDEN_BRANDING: tuple[str, ...] = (
    "mindie-profiler",
    "python -m mindie_profiler",
    "python3 -m mindie_profiler",
)


def _assert_no_legacy_branding(text: str, *, context: str) -> None:
    lowered = text.lower()
    for forbidden in _FORBIDDEN_BRANDING:
        assert forbidden not in lowered, f"Legacy branding {forbidden!r} leaked in {context}: {text!r}"


def _minimal_summary(*, phase: str, input_signature: str) -> dict[str, Any]:
    return {
        "schema_version": "mindie-profile-summary/1",
        "source_identity": {
            "source_kind": "db",
            "parser_version": "0.5.18",
            "sources": [],
        },
        "scene": {
            "framework": "vllm-ascend",
            "phase": phase,
            "tp": 4,
            "dp": 1,
            "graph_mode": "piecewise_graph",
            "clock_domain": "aligned_syscnt",
            "input_signature": input_signature,
            "runtime": {"soc": "Ascend910B4", "framework": {"torch_npu": "2.10.0"}},
            "device": {"card": 0, "host": "asc-rt2"},
            "model": "qwen3-32b",
            "shape": [8, 1024],
            "dtype": "bf16",
        },
        "accounting": {
            "ranks": {
                "rank_0": {
                    "windows": [
                        {
                            "step": 1,
                            "start_ns": 0,
                            "end_ns": 10_000_000,
                            "wall_ms": 10.0,
                            "busy_union_ms": 8.0,
                            "host_gap_ms": 2.0,
                            "comm_exposed_ms": 0.0,
                        }
                    ]
                }
            }
        },
        "window_accounting": [
            {
                "rank_id": "rank_0",
                "window_start_ns": 0,
                "window_end_ns": 10_000_000,
                "window_duration_ns": 10_000_000,
            }
        ],
        "findings": [],
    }


@pytest.mark.tier0
@pytest.mark.parametrize("subcmd", ("doctor", "version"))
def test_rt2_cli_doctor_and_version_reject_unknown_flags(
    subcmd: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT-P2-007: `doctor` and `version` reject unknown flags with exit code 2 and clean branding."""
    rc = main([subcmd, "--definitely-unknown-rt2-flag"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "unrecognized arguments" in cap.err
    _assert_no_legacy_branding(cap.out + cap.err, context=f"{subcmd} unknown flag")

    assert main([subcmd, "--json"]) == 0
    ok_out = capsys.readouterr().out
    assert json.loads(ok_out)


@pytest.mark.tier0
@pytest.mark.parametrize("rule", ("diagnose", "sq-budget", "launch-floor", "superkernel"))
def test_rt2_cli_aclgraph_zero_arg_rejected_rc2(
    rule: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT-P2-023: Zero-arg `aclgraph {diagnose,sq-budget,launch-floor,superkernel}` exits 2."""
    rc = main(["aclgraph", rule])
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.err.strip()
    _assert_no_legacy_branding(cap.out + cap.err, context=f"aclgraph {rule} zero-arg")


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("argv", "expected_rule"),
    [
        (["aclgraph", "diagnose", "--op-count", "120", "--eager-ms", "10.0", "--replay-ms", "5.0"], "diagnose"),
        (["aclgraph", "sq-budget", "--op-count", "512"], "sq-budget"),
        (["aclgraph", "launch-floor", "--mode", "full"], "launch-floor"),
        (["aclgraph", "superkernel", "--static-decode"], "superkernel"),
    ],
)
def test_rt2_cli_aclgraph_explicit_flags_still_succeed(
    argv: list[str],
    expected_rule: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicitly parameterized aclgraph subcommands continue to succeed with compact JSON."""
    rc = main(argv)
    out = capsys.readouterr().out.strip()
    assert rc == 0
    assert len(out.encode("utf-8")) <= 250
    doc = json.loads(out)
    assert doc["ok"] == 1
    assert doc["r"] == expected_rule


@pytest.mark.tier0
def test_rt2_cli_capture_dry_run_offline_and_documented(capsys: pytest.CaptureFixture[str]) -> None:
    """RT-P2-009: `capture --dry-run` is documented in `--help` and validates locally without SSH/lease."""
    with pytest.raises(SystemExit) as exc:
        main(["capture", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--dry-run" in help_text
    _assert_no_legacy_branding(help_text, context="capture --help")

    rc = main(["capture", "--dry-run", "--gear", "fast", "--", "echo", "hello"])
    cap = capsys.readouterr()
    assert rc == 0
    payload = json.loads(cap.out)
    assert payload["ok"] is True
    assert payload["status"] == "dry_run"
    assert payload["dry_run"] is True
    assert payload["executed"] is False
    assert payload["remote_python_check_skipped"] is True
    assert payload["command"] == ["echo", "hello"]

    # Budget invariant violation is still rejected even in dry-run mode.
    rc_bad = main(["capture", "--dry-run", "--outer-timeout-s", "5"])
    cap_bad = capsys.readouterr()
    assert rc_bad == 2
    _assert_no_legacy_branding(cap_bad.out + cap_bad.err, context="capture --dry-run bad timeout")

    # Conflicting --prepare-session with command tail is rejected in dry-run mode.
    rc_conflict = main(["capture", "--dry-run", "--prepare-session", "sess-1", "--", "echo", "hi"])
    capsys.readouterr()
    assert rc_conflict == 2


@pytest.mark.tier0
def test_rt2_cli_compare_rc3_incomparable_and_branding(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT-P2-016/020: Direct CLI `compare` returns rc=3 for incomparable profiles and uses clean branding."""
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    out_path = tmp_path / "cmp.json"
    base_path.write_text(json.dumps(_minimal_summary(phase="decode", input_signature="sig-a")), encoding="utf-8")
    cand_path.write_text(json.dumps(_minimal_summary(phase="prefill", input_signature="sig-b")), encoding="utf-8")

    rc = main(
        [
            "compare",
            "--baseline-summary",
            str(base_path),
            "--candidate-summary",
            str(cand_path),
            "--output",
            str(out_path),
        ]
    )
    cap = capsys.readouterr()
    assert rc == 3
    receipt = json.loads(out_path.read_text(encoding="utf-8"))
    assert receipt["comparable"] is False
    assert receipt["status"] == "not_comparable"
    _assert_no_legacy_branding(cap.out + cap.err, context="compare rc=3")

    rc_missing = main(["compare"])
    cap_missing = capsys.readouterr()
    assert rc_missing == 2
    assert "mindie profiler compare" in cap_missing.err
    _assert_no_legacy_branding(cap_missing.out + cap_missing.err, context="compare missing args")


@pytest.mark.tier0
@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["doctor", "--help"],
        ["version", "--help"],
        ["aclgraph", "--help"],
        ["aclgraph", "diagnose", "--help"],
        ["aclgraph", "sq-budget", "--help"],
        ["aclgraph", "superkernel", "--help"],
        ["aclgraph", "launch-floor", "--help"],
        ["capture", "--help"],
        ["capture", "http", "--help"],
        ["compare", "--help"],
        ["memory", "--help"],
        ["memory", "weights", "--help"],
        ["memory", "attribute", "--help"],
        ["memory", "forensics", "--help"],
        ["memory", "compare", "--help"],
        ["kernels", "--help"],
        ["research", "--help"],
    ],
)
def test_rt2_cli_help_zero_legacy_branding(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    'RT-P2-020: Help outputs across `mindie_agent.profiler.cli` never emit `mindie-profiler` or `python -m mindie_profiler`.'
    try:
        rc = main(argv)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 0
    cap = capsys.readouterr()
    assert rc == 0
    _assert_no_legacy_branding(cap.out + cap.err, context=f"help {' '.join(argv)}")


@pytest.mark.tier0
@pytest.mark.parametrize(
    "argv",
    [
        ["not-a-real-cmd"],
        ["aclgraph", "not-a-real-rule"],
        ["aclgraph", "--tool", "aclgraph_launch_floor", "--args-json", "{}"],
        ["memory", "not-a-real-action"],
        ["research", "not-a-real-tool"],
    ],
)
def test_rt2_cli_error_text_zero_legacy_branding(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    'RT-P2-020: Error messages across `mindie_agent.profiler.cli` never leak legacy branding.'
    rc = main(argv)
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.err.strip()
    _assert_no_legacy_branding(cap.out + cap.err, context=f"error {' '.join(argv)}")
