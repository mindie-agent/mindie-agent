# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Client timestamps, real Ascend kernel sequences and the public decode analysis paths."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler import ProfilerUsageError, inventory_phases, record_decode_requests
from mindie_agent.profiler.cli.workflow_analysis import bounded_analysis_json
from mindie_agent.profiler.compare.compare import compare_profiles
from mindie_agent.profiler.sources.request_timings import read_request_overlap

_SOURCE = Path(__file__).parent / "fixtures/trace_structure/speculative/kernel_details.csv"
_ORIGIN = 1_800_000_000_000_000_000
_PERIOD = 60_000_000


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    """Replay a captured three-layer backbone followed by a captured one-layer draft."""
    with _SOURCE.open() as stream:
        rows = list(csv.DictReader(stream))
    with (tmp_path / "kernel_details.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for i in range(7):
            for group, shift in ((rows[8:16], 0), (rows[:4], _PERIOD // 2)):
                for row in group:
                    offset_us = Decimal(row["Start Time(us)"]) - Decimal(group[0]["Start Time(us)"])
                    start_ns = _ORIGIN + i * _PERIOD + shift + int(offset_us * 1000)
                    writer.writerow({**row, "Start Time(us)": str(Decimal(start_ns) / 1000)})
    requests = [
        {"response_id": "a", "first_ns": 100, "last_ns": 600_000_000, "usage_tokens": 2,
         "chunks": [[100, 1], [600_000_000, 1]], "token_ids": [11, 13]},
        {"response_id": "b", "first_ns": 8_000_000, "last_ns": 400_000_000, "usage_tokens": 5},
    ]
    clocks = [
        {"lo_mono_ns": t - 1, "realtime_ns": _ORIGIN + t, "hi_mono_ns": t + 2}
        for t in (10, 620_000_000)
    ]
    (tmp_path / "profile-requests.json").write_text(json.dumps(requests))
    (tmp_path / "clock-pairs.json").write_text(json.dumps(clocks))
    return tmp_path


def _run(path: Path, *options: str) -> int:
    return main(["profiler", "analyze", "--root", str(path), "--decode-requests", str(path), *options])


def _phase_db(capture: Path, db: Path) -> list[tuple[int, int, tuple[str, ...]]]:
    events = []
    with (capture / "kernel_details.csv").open() as source, closing(open_database(db)) as con, con:
        con.executescript("""
            CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE TASK(globalTaskId, startNs, endNs, deviceId, streamId);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId, name, opType, inputShapes,
                inputDataTypes, inputFormats, outputShapes, outputDataTypes, outputFormats);
            CREATE TABLE TASK_PMU_INFO(unrelated);
        """)
        fields = ("Name", "Type", "Input Shapes", "Input Data Types", "Input Formats",
                  "Output Shapes", "Output Data Types", "Output Formats")
        for key, row in enumerate(csv.DictReader(source), 1):
            lo = int(Decimal(row["Start Time(us)"]) * 1000)
            duration = int(Decimal(row["Duration(us)"]) * 1000)
            values = [row[name].strip('"') for name in fields]
            events.append((lo, duration, (values[0], *values[2:5])))
            con.execute("INSERT INTO TASK VALUES (?,?,?,?,?)", (key, lo, lo + duration, 0, row["Stream ID"]))
            # One string ID per event, including repeated names. Descriptors remain inline.
            con.execute("INSERT INTO STRING_IDS VALUES (?,?)", (key, values[0]))
            con.execute("INSERT INTO COMPUTE_TASK_INFO VALUES (?,?,?,?,?,?,?,?,?)", (key, key, *values[1:]))
    return events


def test_same_logit_count_does_not_merge_different_embedding_shapes(capture: Path) -> None:
    db = capture / "msprof_rank0.db"
    _phase_db(capture, db)
    # Last prompt projects the same number of logits as the following generation.
    # Keep the real draft embeddings intact.
    with closing(open_database(db)) as con, con:
        con.execute("UPDATE COMPUTE_TASK_INFO SET inputShapes='32320,7168;13000;1', "
                    "outputShapes='13000,7168' WHERE globalTaskId=1")
    report = inventory_phases(db)
    first, rest = report["ranks"][0]["intervals"]
    assert first["lm_head_rows"] == rest["lm_head_rows"]
    assert (first["embedding_rows"], first["load"]) == (13000, "transition")
    assert (rest["embedding_rows"], rest["count"], rest["load"]) == (10, 6, "stable")
    window = report["variant_window"]
    assert window["start_ns"] == rest["start_ns"] == _ORIGIN + _PERIOD
    assert window["workload"] == "unknown" and not window["steady_decode_candidate"]
    assert report["top_variants"] and "decode_hint" not in report
    assert not any("13000" in item["input_shapes"] for item in report["top_variants"])


def test_phase_preview_returns_whole_device_variants_for_dispatch(
    capture: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, report = capture / "msprof_rank0.db", capture / "phases.json"
    events = _phase_db(capture, db)
    cmd = ["profiler", "inventory", "--root", str(db), "--phases", "--decode-requests", str(capture)]
    assert main([*cmd, "--output", str(report), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)["payload"]
    window = summary["variant_window"]
    assert window["workload"] == "decode" and window["steady_decode_candidate"]
    steady, = (row for row in summary["phase_preview"] if row["start_ns"] == window["start_ns"])
    assert window["rank_id"] == steady["rank_id"] and window["end_ns"] == steady["end_ns"]
    assert steady["inside_request_overlap"] and steady["steady_decode_candidate"]
    expected, calls = Counter(), Counter()
    for start, ns, signature in events:
        if steady["start_ns"] <= start and start + ns <= steady["end_ns"]:
            expected[signature] += ns
            calls[signature] += 1
    preview = summary["top_variants"]
    assert len(preview) == min(8, len(expected))
    assert max(x["call_count"] for x in preview) > 1
    assert [x["total_ms"] for x in preview] == [ns / 1e6 for _, ns in expected.most_common(8)]
    for row in preview:
        key_fields = ("kernel_name", "input_shapes", "input_dtypes", "input_formats")
        signature = tuple(row[k] for k in key_fields)
        assert row["call_count"] == calls[signature] and row["total_ms"] == expected[signature] / 1e6
    raw = json.loads(report.read_bytes())
    assert raw["top_variants"] == preview and raw["variant_window"] == window
    assert raw["repeated_sequences"] == summary["repeated_sequences"]
    assert all(window["start_ns"] <= seq["first_start_ns"] < seq["first_end_ns"] <= window["end_ns"]
               for seq in raw["repeated_sequences"])
    monkeypatch.setenv("MINDIE_PROFILER_MAX_RETURN_BYTES", "2048")
    assert main([*cmd, "--output", str(capture / "smaller.json")]) == 0
    text = capsys.readouterr().out
    small = json.loads(text)
    assert len(text.encode()) <= 2048 and small["variant_window"] == window
    assert small["top_variants"] and small["top_variants"] == preview[:len(small["top_variants"])]


def _client_log(path: Path, groups: int = 2) -> list[dict]:
    rows = [{"kind": "warm", "group": 0, "error": "excluded"}]
    for group in range(groups):
        for index, (length, chunks) in enumerate((
            (8, [[10, 1], [20, 1], [24, 2], [33, 1]]),
            (16, [[20, 2], [25, 1], [30, 2]]),
        )):
            rows.append({
                "response_id": f"private-{group}-{index}", "text": "private answer",
                "kind": "load", "group": group, "prompt_tokens": length,
                "first_ns": chunks[0][0], "last_ns": chunks[-1][0], "chunks": chunks,
                "usage_tokens": 5, "token_ids": list(range(5)),
            })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def test_inventory_counts_only_chunks_after_all_streams_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    log, output = tmp_path / "requests.jsonl", tmp_path / "waves.json"
    _client_log(log, 40)
    monkeypatch.setenv("MINDIE_PROFILER_MAX_RETURN_BYTES", "2048")
    cmd = ["profiler", "inventory", "--root", str(log), "--request-kind", "load"]
    assert main([*cmd, "--output", str(output)]) == 0
    raw = capsys.readouterr().out
    preview = json.loads(raw)
    full = json.loads(output.read_bytes())
    assert "private" not in raw and "private" not in output.read_text()
    assert len(raw.encode()) <= 2048 and 0 < len(preview["waves"]) < len(full["waves"]) == 40
    assert preview["wave_count"] == 40 and preview["requests_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert preview["matched_load"] and preview["median_tokens_per_s"] == 500_000_000
    assert preview["service_metrics"] == {
        "common_tok_s": 500_000_000, "e2e_tok_s": None, "p95_ttft_ms": None, "p95_tpot_ms": 23 / 4 / 1e6,
    }
    assert preview["compare_hint"]["missing_fields"] == ["finish_reason", "key", "prompt_sha256"]
    assert preview["waves"][0] == {
        "group": 0, "requests": 2, "overlap_ns": 10, "delivered_tokens": 5, "tokens_per_s": 500_000_000,
        "delivered_chunks": 3, "tokens_per_chunk": 5 / 3, "chunks_per_s": 300_000_000,
        "lengths": [{"input": 8, "output": 5, "requests": 1}, {"input": 16, "output": 5, "requests": 1}],
    }


def test_inventory_does_not_pool_different_client_loads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "requests.jsonl"
    records = _client_log(log)
    records[-1]["prompt_tokens"] += 1
    log.write_text("".join(json.dumps(record) + "\n" for record in records))
    cmd = ["profiler", "inventory", "--root", str(log), "--request-kind", "load", "--json"]
    assert main(cmd) == 0
    data = json.loads(capsys.readouterr().out)["payload"]
    assert not data["matched_load"] and data["median_tokens_per_s"] is None and data["wave_count"] == 2
    assert all(value is None for value in data["service_metrics"].values())


@pytest.mark.parametrize(("field", "value"), [
    ("response_id", "private-0-0"), ("usage_tokens", 7), ("error", "failed"), ("chunks", None),
    ("group", True), ("prompt_tokens", -1), ("first_ns", 40),
])
def test_inventory_rejects_incomplete_client_waves(tmp_path: Path, field: str, value: object) -> None:
    log = tmp_path / "requests.jsonl"
    records = _client_log(log, 1)
    records[-1][field] = value
    log.write_text("".join(json.dumps(record) + "\n" for record in records))
    before = log.read_bytes()
    cmd = ["profiler", "inventory", "--root", str(log), "--request-kind", "load"]
    assert main(cmd) == 2
    assert main([*cmd, "--phases"]) == 2
    assert main([*cmd, "--output", str(log)]) == 2
    assert log.read_bytes() == before


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _paired_logs(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    a, b = tmp_path / "before.jsonl", tmp_path / "after.jsonl"
    rows = _client_log(a)[1:]
    for i, row in enumerate(rows):
        key = f"private-{i}"
        row.update(key=key, prompt_sha256=hashlib.sha256(key.encode()).hexdigest(), finish_reason="length")
    rows.append({**rows[0], "kind": "qa", "key": "private-guard", "text": "Answer\n", "finish_reason": "stop"})
    _write_rows(a, rows)
    for row in rows:
        row["response_id"] += "-replayed"
    _write_rows(b, rows[::-1])
    return a, b, rows


def test_request_commands_accept_only_the_conventional_log_in_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    a, b, _ = _paired_logs(tmp_path)
    inventory = ["profiler", "inventory", "--root", str(tmp_path), "--request-kind", "load"]
    assert main(inventory) == 2
    error = capsys.readouterr()
    assert "requests.jsonl" in error.out + error.err
    log = b.rename(tmp_path / "requests.jsonl")
    original = log.read_bytes()
    assert main(inventory) == 0
    assert json.loads(capsys.readouterr().out)["requests_sha256"] == hashlib.sha256(original).hexdigest()
    compare = ["profiler", "compare", str(a), str(tmp_path), "--request-kind", "load"]
    assert main(compare) == 0
    assert json.loads(capsys.readouterr().out)["observed_ratio"] == 1
    for cmd in (inventory, compare):
        assert main([*cmd, "--output", str(log)]) == 2
        assert log.read_bytes() == original


def test_inventory_reports_comparison_inputs_over_all_selected_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    cmd = ["profiler", "inventory", "--root", str(b), "--request-kind", "load", "--json"]
    assert main(cmd) == 0
    hint = json.loads(capsys.readouterr().out)["payload"]["compare_hint"]
    assert hint["missing_fields"] == []
    assert main(["profiler", "compare", str(a), str(b), "--request-kind", "load"]) == 0
    assert json.loads(capsys.readouterr().out)["observed_ratio"] == 1
    del rows[-2]["prompt_sha256"]
    del rows[-1]["token_ids"]  # Unselected QA does not affect the load.
    _write_rows(b, rows)
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["payload"]["compare_hint"]["missing_fields"] == ["prompt_sha256"]


def test_compare_requests_retains_timing_across_output_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b, rows = _paired_logs(tmp_path)
    out = tmp_path / "report.json"
    cmd = ["profiler", "compare", str(a), str(b), "--request-kind", "load", "--guard-kind", "qa"]
    assert main(cmd) == 0
    same = json.loads(capsys.readouterr().out)
    assert same["status"] == "comparable" and same["matched_outputs"] and same["observed_ratio"] == 1.0
    assert same["accuracy"] == "not_assessed" and "candidate_correct" not in same["guard"]
    assert same["baseline_metrics"] == same["candidate_metrics"] == {
        "common_tok_s": 500_000_000, "e2e_tok_s": None, "p95_ttft_ms": None, "p95_tpot_ms": 23 / 4 / 1e6,
    }
    rows[2]["token_ids"][3] = 999999
    for row in rows[:-1]:
        row["first_ns"] *= 2
        row["last_ns"] *= 2
        row["chunks"] = [[2 * t, n] for t, n in row["chunks"]]
    _write_rows(b, rows[::-1])
    assert main([*cmd, "--output", str(out)]) == 0
    raw = capsys.readouterr().out
    result = json.loads(raw)
    assert result["status"] == "comparable_with_limitations" and result["accuracy"] == "review_required"
    assert result["matched_load"] and result["baseline_requests"] == result["candidate_requests"] == 4
    assert result["observed_ratio"] == 0.5 and result["baseline_tokens_per_s"] == 500_000_000
    assert result["output_mismatches"] == 1 and not result["matched_outputs"]
    assert result["first_output_difference"] == {"group": 1, "request_index": 2, "token_index": 3}
    assert result["guard"]["matched_outputs"] and "baseline" not in result
    full = json.loads(out.read_bytes())
    assert full["baseline"]["requests_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    assert full["candidate"]["wave_count"] == 2
    for secret in ("private", "999999", "Answer", rows[0]["prompt_sha256"]):
        assert secret not in raw + out.read_text()


@pytest.mark.parametrize("missing", ["start_ns", "end_ns"])
def test_compare_client_reports_service_metrics_for_complete_clocks_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str,
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    timed = []
    for i in range(20):
        group = i // 10
        start = 1 + group * 200_000_000
        first = start + (i + 1) * 1_000_000
        last = first + (21 + i) * 1_000_000
        timed.append({
            **rows[0], "key": f"key-{i}", "response_id": f"response-{i}", "group": group,
            "start_ns": start, "first_ns": first, "last_ns": last, "end_ns": last + 2_000_000,
            "chunks": [[first, 2], [last, 3]],
        })
    # The untimed guard lacks start/end timestamps and has a different latency.
    _write_rows(a, [*timed, rows[-1]])
    del timed[0][missing]
    _write_rows(b, [*timed[::-1], rows[-1]])
    out = tmp_path / "compare.json"
    assert main(["profiler", "compare", str(a), str(b), "--request-kind", "load",
                 "--guard-kind", "qa", "--output", str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["baseline_metrics"] == {
        "common_tok_s": receipt["baseline_tokens_per_s"], "e2e_tok_s": 100 * 1e9 / 104_000_000,
        "p95_ttft_ms": 19, "p95_tpot_ms": 39 / 4,
    }
    assert receipt["candidate_metrics"] == {
        "common_tok_s": receipt["candidate_tokens_per_s"], "e2e_tok_s": None,
        "p95_ttft_ms": None if missing == "start_ns" else 19, "p95_tpot_ms": 39 / 4,
    }
    assert receipt["observed_ratio"] == 1.0
    assert json.loads(out.read_bytes())["baseline_metrics"] == receipt["baseline_metrics"]


@pytest.mark.parametrize(("clock", "value"), [("start_ns", 10), ("end_ns", 32), ("start_ns", True)])
def test_compare_client_rejects_inverted_request_clocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clock: str, value: object,
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    rows[0][clock] = value
    _write_rows(b, rows)
    assert main(["profiler", "compare", str(a), str(b), "--request-kind", "load"]) == 2
    capsys.readouterr()
    # Inventory still needs only the chunk clock.
    assert main(["profiler", "inventory", "--root", str(b), "--request-kind", "load"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["median_tokens_per_s"] == 500_000_000
    assert "service_metrics" not in data
    assert clock in data["service_metrics_error"]


def test_compare_guard_scores_equal_wrong_answers_against_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    ref = tmp_path / "labels.jsonl"
    label = {"key": rows[-1]["key"], "prompt_sha256": rows[-1]["prompt_sha256"], "answer": "Other"}
    _write_rows(ref, [label])
    cmd = ["profiler", "compare", str(a), str(b), "--request-kind", "load", "--guard-kind", "qa",
           "--guard-reference", str(ref)]
    for path in (a, b, ref):
        original = path.read_bytes()
        assert main([*cmd, "--output", str(path)]) == 2 and path.read_bytes() == original
    assert main(cmd) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["guard"]["matched_outputs"] and result["guard"]["both_wrong"] == result["guard"]["same_wrong"] == 1
    assert result["accuracy"] == "review_required"
    rows[-1]["text"] = "Other\n"
    _write_rows(b, rows)
    assert main(cmd) == 0
    guard = json.loads(capsys.readouterr().out)["guard"]
    assert guard["baseline_correct"] == 0 and guard["candidate_correct"] == 1 and guard["both_wrong"] == 0
    for invalid in ([], [label, label], [{**label, "prompt_sha256": "a" * 64}]):
        _write_rows(ref, invalid)
        assert main(cmd) == 2


def test_guard_logs_replace_inline_checks_without_changing_rates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    first, second, labels = (tmp_path / name for name in ("first.jsonl", "second.jsonl", "labels.jsonl"))
    check = {key: value for key, value in rows[-1].items() if key not in {"chunks", "first_ns", "last_ns"}}
    _write_rows(first, [check])
    _write_rows(second, [{**check, "text": "Incorrect", "token_ids": [1], "usage_tokens": 1}])
    _write_rows(labels, [{"key": check["key"], "prompt_sha256": check["prompt_sha256"], "answer": "Answer"}])
    compare = ["profiler", "compare", str(a), str(b), "--request-kind", "load"]
    inline = [*compare, "--guard-kind", "qa", "--guard-reference", str(labels)]
    assert main(inline) == 0
    control = json.loads(capsys.readouterr().out)
    assert control["guard"]["lost"] == 0
    standalone = ["--guard-logs", str(first), str(second)]
    result = tmp_path / "report.json"
    assert main([*inline, *standalone, "--output", str(result)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["guard"] == json.loads(result.read_bytes())["guard"]
    for key in ("baseline_metrics", "candidate_metrics", "observed_ratio"):
        assert receipt[key] == control[key]
    guard = receipt["guard"]
    assert guard["baseline_log_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert guard["candidate_log_sha256"] == hashlib.sha256(second.read_bytes()).hexdigest()
    assert guard["lost"] == 1 and guard["lost_label_lines"] == [1] and guard["candidate_correct"] == 0
    assert receipt["accuracy"] == "review_required" and "Incorrect" not in result.read_text()
    for path in (first, second):
        original = path.read_bytes()
        assert main([*inline, *standalone, "--output", str(path)]) == 2 and path.read_bytes() == original
    assert main([*compare, *standalone]) == 2
    assert main(["profiler", "compare", str(a), str(b), *standalone]) == 2
    assert main([*inline, "--guard-logs", str(first), str(first)]) == 2
    assert main([*inline, "--guard-logs", str(a), str(second)]) == 2
    _write_rows(second, [{**check, "kind": "different"}])
    assert main([*inline, *standalone]) == 2


def test_guard_equal_scores_can_hide_losses(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b, rows = _paired_logs(tmp_path)
    checks = [
        {**rows[-1], "key": f"private-qa-{i}", "response_id": f"id-{i}", "text": "X" if i % 2 else "Y"}
        for i in range(36)
    ]
    _write_rows(a, [*rows[:-1], *checks])
    _write_rows(b, [*rows[:-1], *({**r, "text": "Y" if r["text"] == "X" else "X"} for r in reversed(checks))])
    ref = tmp_path / "labels.jsonl"
    _write_rows(ref, [{"key": r["key"], "prompt_sha256": r["prompt_sha256"], "answer": "X"} for r in checks])
    ref.write_bytes(b"\n" + ref.read_bytes())
    assert main(["profiler", "compare", str(a), str(b), "--request-kind", "load",
                 "--guard-kind", "qa", "--guard-reference", str(ref)]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)
    assert "private-qa" not in output and result["accuracy"] == "review_required"
    guard = result["guard"]
    assert guard["baseline_correct"] == guard["candidate_correct"] == guard["lost"] == guard["gained"] == 18
    assert guard["lost_label_lines"] == list(range(3, 35, 2))
    assert guard["gained_label_lines"] == list(range(2, 34, 2))


def test_guard_completion_log_is_not_a_label_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b, rows = _paired_logs(tmp_path)
    ref = tmp_path / "other-qa.jsonl"
    _write_rows(ref, [{**rows[-1], "prompt_sha256": "a" * 64, "text": "private completion"}])
    cmd = ["profiler", "compare", str(a), str(b), "--request-kind", "load", "--guard-kind", "qa"]
    assert main([*cmd, "--guard-reference", str(ref)]) == 2
    error = capsys.readouterr().err
    assert "omit --guard-reference" in error and "private completion" not in error
    assert main(cmd) == 0
    guard = json.loads(capsys.readouterr().out)["guard"]
    assert guard["matched_outputs"] and "candidate_correct" not in guard


@pytest.mark.parametrize("field", ["key", "prompt_sha256", "prompt_tokens", "output_length"])
def test_compare_requests_rejects_unmatched_workloads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str,
) -> None:
    a, b, rows = _paired_logs(tmp_path)
    if field == "output_length":
        rows[0].update(usage_tokens=6, token_ids=list(range(6)))
        rows[0]["chunks"][-1][1] += 1
    elif field == "prompt_tokens":
        # Same aggregate length distribution, different input per key.
        rows[0][field], rows[1][field] = rows[1][field], rows[0][field]
    else:
        rows[0][field] = "a" * 64
    _write_rows(b, rows)
    assert main(["profiler", "compare", str(a), str(b), "--request-kind", "load"]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not_comparable" and not result["matched_load"] and result["observed_ratio"] is None
    if field == "output_length":
        assert result["first_output_difference"]["token_index"] == 5


@pytest.mark.parametrize(("field", "value"), [
    ("key", "private-1"), ("token_ids", [0, 1, 2, False, 4]), ("echoed_prompt_sha256", "a" * 64),
    ("finish_reason", "error"), ("prompt_sha256", None), ("usage_tokens", None), ("usage_tokens", 99),
])
def test_compare_requests_rejects_incomplete_or_ambiguous_evidence(tmp_path: Path, field: str, value: object) -> None:
    a, b, rows = _paired_logs(tmp_path)
    rows[0][field] = value
    _write_rows(b, rows)
    cmd = ["profiler", "compare", str(a), str(b), "--request-kind", "load"]
    assert main(cmd) == 2
    assert main([*cmd, "--full-range"]) == 2
    assert main([*cmd, "--guard-kind", "load"]) == 2


@pytest.mark.parametrize("entry", ["profile-requests.json", "clock-pairs.json"])
def test_decode_timing_pair_can_be_named_by_either_file(
    capture: Path, capsys: pytest.CaptureFixture[str], entry: str,
) -> None:
    cmd = ["profiler", "analyze", "--root", str(capture), "--decode-requests", str(capture / entry)]
    assert main([*cmd, "--output", str(capture / "analysis.json")]) == 0
    assert json.loads(capsys.readouterr().out)["decode"]["request_count"] == 2
    for name in ("profile-requests.json", "clock-pairs.json"):
        original = (capture / name).read_bytes()
        assert main([*cmd, "--output", str(capture / name)]) == 2
        assert (capture / name).read_bytes() == original
    wrong = capture / "requests.jsonl"
    _client_log(wrong)
    assert main([*cmd[:-1], str(wrong)]) == 2
    error = capsys.readouterr()
    assert "--request-kind" in error.err + error.out


def test_profiled_client_delivery_uses_the_client_window_and_matches_log_inventory(
    capture: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = capture / "profile-requests.json"
    rows = json.loads(path.read_bytes())
    rows[1]["chunks"] = [[8_000_000, 1], [24_000_000, 2], [400_000_000, 2]]
    path.write_text(json.dumps(rows))
    assert _run(capture, "--output", str(capture / "analysis.json")) == 0
    decode = json.loads(capsys.readouterr().out)["decode"]
    client = decode["client_overlap"]
    assert client["use"] == "profiled_diagnostic_only"
    assert client["overlap_ns"] == 392_000_000
    assert client["delivered_tokens"] == 4 and client["delivered_chunks"] == 2
    assert client["tokens_per_s"] == pytest.approx(4 / 0.392)
    assert decode["wave_output_tokens"] == 7 and decode["span_ms"] == 300
    assert decode["span_basis"] == "complete_device_intervals"
    _write_rows(capture / "requests.jsonl", [dict(row, kind="mixed", group=0, prompt_tokens=8) for row in rows])
    assert main(["profiler", "inventory", "--root", str(capture), "--request-kind", "mixed"]) == 0
    wave = json.loads(capsys.readouterr().out)
    assert wave["basis"] == client["basis"]
    for field in ("delivered_tokens", "delivered_chunks", "overlap_ns", "tokens_per_s"):
        assert client[field] == wave["waves"][0][field]


@pytest.mark.parametrize("group", ["kernel", "variant"])
def test_measured_cycles_reconcile_before_preview(capture: Path, capsys: pytest.CaptureFixture[str], group: str) -> None:
    output = capture / "report.json"
    assert _run(capture, "--hash", "--group-by", group, "--top", "3", "--output", str(output)) == 0
    wire = capsys.readouterr().out
    receipt = json.loads(wire)
    assert len(wire.encode()) <= 4096 and receipt["steady_steps"] == []
    assert receipt["profile_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert receipt["window"]["selection_basis"] == "request_overlap"
    assert receipt["window"]["step_source"] == "inferred_forwards"
    assert receipt["window"]["clipped_event_count"] == 0
    assert [item["forward_count"] for item in receipt["components"]] == [5, 5]
    report = json.loads(output.read_bytes())
    decode = receipt["decode"]
    assert decode == report["decode"]
    assert decode["request_count"] == 2 and decode["wave_output_tokens"] == 7
    assert decode["client_overlap"]["tokens_per_s"] is None
    assert decode["client_overlap"]["delivered_tokens"] is None
    assert (decode["overlap_start_ns"], decode["overlap_end_ns"]) == (_ORIGIN + 8_000_001, _ORIGIN + 399_999_998)
    assert (decode["lm_head_rows"], decode["draft_lm_head_rows"]) == (10, [5])
    assert decode["interval_count"] == 5 and decode["section_intervals"] == [2, 2, 1]
    assert decode["median_interval_ms"] == 60 and decode["span_ms"] == 300
    assert decode["event_count"] == 60 and decode["hotspots_checked"] == 3
    starts = [_ORIGIN + i * _PERIOD for i in range(1, 7)]
    provenance = report["window_provenance"]
    assert provenance["primary_starts_ns"] == starts
    assert provenance["requests_sha256"] == hashlib.sha256((capture / "profile-requests.json").read_bytes()).hexdigest()
    assert provenance["clocks_sha256"] == hashlib.sha256((capture / "clock-pairs.json").read_bytes()).hexdigest()
    assert [(w["window_start_ns"], w["window_end_ns"]) for w in report["window_accounting"]] == [
        (starts[0], starts[2]), (starts[2], starts[4]), (starts[4], starts[5]),
    ]
    for item in report["top_hotspot_kernels"]:
        parts = item["decode_sections"]
        assert len(parts) == 3
        assert sum(part["call_count"] for part in parts) == item["call_count"]
        assert sum(part["duration_ns"] for part in parts) / 1_000_000 == item["measured_device_ms_total"]
        assert len({part["ms_per_interval"] for part in parts}) == 1
        if group == "kernel":
            variants = item["variant_inputs"]
            assert variants and sum(v["call_count"] for v in variants) == item["call_count"]
            for i, section in enumerate(parts):
                for field in ("call_count", "duration_ns"):
                    assert sum(v["decode_sections"][i][field] for v in variants) == section[field]
    assert len(receipt["top_kernels"][0]["section_ms_per_interval"]) == 3
    for preview, kernel in zip(receipt["top_kernels"], report["top_hotspot_kernels"], strict=False):
        if group == "variant":
            assert "leading_variant" not in preview
            continue
        choices = kernel["variant_inputs"]
        assert preview["variant_count"] == len(choices)
        leading = preview["leading_variant"]
        source = choices[leading["index"]]
        assert source["measured_device_ms_total"] == max(row["measured_device_ms_total"] for row in choices)
        for field in ("input_shapes", "input_dtypes", "input_formats", "call_count", "measured_device_ms_total"):
            assert leading[field] == source[field]


def test_receipt_keeps_every_leading_variant_that_fits(capture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = capture / "profile.json"
    assert _run(capture, "--group-by", "kernel", "--output", str(report)) == 0
    first = json.loads(capsys.readouterr().out)["top_kernels"][0]
    rows = [dict(first, name=f"测试变体 {i}") for i in range(8)]
    fields = ("top_kernels",)
    exact = bounded_analysis_json({"top_kernels": rows[:3]}, 4096, preview_fields=fields)
    payload = {"top_kernels": rows}
    encoded = bounded_analysis_json(payload, len(exact.encode()), preview_fields=fields)
    assert encoded == exact and json.loads(encoded) == payload
    assert len(payload["top_kernels"]) == 3 and len(rows) == 8


def test_decode_worker_can_start_from_one_claim(capture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = capture / "summary.json"
    assert _run(capture, "--hash", "--group-by", "kernel", "--output", str(report)) == 0
    receipt = capture / "receipt.json"
    receipt.write_text(capsys.readouterr().out)
    baseline = "sha256:" + hashlib.sha256(_SOURCE.read_bytes()).hexdigest()
    ledger = str(capture / "tasks.sqlite3")

    def run(*args: str) -> dict:
        assert main(["exp", *args, "--ledger", ledger, "--campaign", "wave", "--json"]) == 0
        return json.loads(capsys.readouterr().out)["payload"]

    run("init", "--goal", "decode", "--max-runs", "2", "--max-card-seconds", "60")
    args = ("task", "plan", "--from-analysis", str(receipt), "--baseline", baseline)
    preview = run(*args)
    first_kernel = next(i for i, p in enumerate(preview["points"], 1) if p["kind"] == "kernel")
    plan = run(*args, "--pick", str(first_kernel), "--enqueue")
    claim = run("task", "next", "--plan", plan["plan_id"], "--owner", "worker")
    assert claim["state"] == "claimed"
    brief = claim["task"]["brief"]
    assert str(report) in brief and "[2, 2, 1] primary intervals" in brief
    assert "variant_inputs[" in brief and "Mean us/call" in brief
    data = json.loads(report.read_text())
    top = data["top_hotspot_kernels"][0]
    for v in sorted(top["variant_inputs"], key=lambda x: -x["measured_device_ms_total"])[:2]:
        for key in ("input_shapes", "input_dtypes", "input_formats"):
            assert v[key].strip('"') in brief
        assert str([s["call_count"] for s in v["decode_sections"]]) in brief
    top["variant_inputs"][0]["decode_sections"][0]["call_count"] += 1
    report.write_text(json.dumps(data))
    assert main(["exp", "task", "plan", "--profile", str(report), "--baseline", baseline, "--json"]) != 0
    assert "variant section totals" in capsys.readouterr().out


def test_diagnostic_comparison_counts_observations_once(capture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = capture / "decode.json"
    assert _run(capture, "--output", str(path), "--framework", "vllm-ascend", "--phase", "decode") == 0
    capsys.readouterr()
    report = json.loads(path.read_text())
    strict = compare_profiles(report, report, require_binding=False, require_input_identity=False)
    assert not strict["comparable"]
    assert "request_overlap_unpaired" in {item["code"] for item in strict["reasons"]}
    quick = compare_profiles(report, report, diff_mode="quick", require_binding=False, require_input_identity=False)
    assert quick["status"] == "diagnostic_only" and not quick["comparable"]
    assert quick["observed_quantities"]["baseline"]["device_window_span_ms"] == {"p50": 60.0, "sample_count": 5}


def test_rollup_never_calls_section_or_forward_time_a_step(capture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(capture) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["window_count"] == 3
    assert summary["decomposition"]["step_ms"] is None
    assert summary["decomposition"]["interval_ms"] == 60.0
    assert summary["decode"]["hotspots_checked"] > 0 and summary["decode"]["interval_count"] == 5
    assert "high_device_uncovered" in {row["code"] for row in summary["anomalies"]}


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("first_ns", False, "integer"),
    ("first_ns", 400_000_000, "first_ns"),
    ("response_id", "a", "unique"),
    ("error", "failed", "successful"),
    ("chunks", [[8_000_000, 1], [400_000_000, 1]], "counts disagree"),
    ("chunks", [[8_000_001, 1], [400_000_000, 4]], "bounds disagree"),
    ("token_ids", [11], "counts disagree"),
])
def test_inconsistent_stream_records(capture: Path, field: str, value: object, reason: str) -> None:
    path = capture / "profile-requests.json"
    rows = json.loads(path.read_bytes())
    rows[1][field] = value
    path.write_text(json.dumps(rows))
    with pytest.raises(ProfilerUsageError, match=reason):
        read_request_overlap(capture)


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("lo_mono_ns", 10**10, "ordered"),
    ("hi_mono_ns", 600_000_000, "ordered"),
    ("realtime_ns", 0, "increasing"),
    ("realtime_ns", _ORIGIN + 2_000_000_000, "No common"),
])
def test_clock_uncertainty(capture: Path, field: str, value: int, reason: str) -> None:
    path = capture / "clock-pairs.json"
    rows = json.loads(path.read_bytes())
    rows[-1][field] = value
    path.write_text(json.dumps(rows))
    with pytest.raises(ProfilerUsageError, match=reason):
        read_request_overlap(capture)


@pytest.mark.parametrize("flags", [("--window", "1:2"), ("--auto-step",), ("--full-range",)])
def test_conflicting_selectors_never_analyze_full_range(
    capture: Path, flags: tuple[str, ...], capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(capture, *flags) == 2
    result = capsys.readouterr()
    assert "--decode-requests" in result.out + result.err


def test_request_lifetime_does_not_replace_token_arrivals(capture: Path) -> None:
    path = capture / "profile-requests.json"
    requests = json.loads(path.read_bytes())
    requests[0]["first_ns"] -= 1
    path.write_text(json.dumps(requests))
    with pytest.raises(ProfilerUsageError, match="record_decode_requests.*without --decode-requests"):
        read_request_overlap(capture)


def test_missing_clock_or_wrong_epoch_is_actionable(capture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = capture / "clock-pairs.json"
    rows = json.loads(path.read_bytes())
    path.unlink()
    assert _run(capture) == 2
    result = capsys.readouterr()
    assert "clock-pairs.json" in result.err + result.out
    path.write_text(json.dumps(rows[:1]))
    with pytest.raises(ProfilerUsageError, match="before and after"):
        read_request_overlap(capture)
    for row in rows:
        row["realtime_ns"] -= _ORIGIN
    path.write_text(json.dumps(rows))
    assert _run(capture) == 2
    result = capsys.readouterr()
    assert "trace clock" in result.err + result.out


def test_capture_optional_token_counts_are_per_arrival_and_anonymized(tmp_path: Path) -> None:
    root = tmp_path / "timed"
    with record_decode_requests(root, expected_requests=2) as chunk:
        chunk("private-1", 1)
        chunk("private-2", 2)
        chunk("private-1", 3)
        chunk("private-2", 4)
        chunk("private-1", 5)
    data = (root / "profile-requests.json").read_text()
    assert "private" not in data
    rows = json.loads(data)
    assert [[n for _, n in row["chunks"]] for row in rows] == [[1, 3, 5], [2, 4]]
    assert rows[0]["first_ns"] == rows[0]["chunks"][0][0]
    assert rows[0]["last_ns"] == rows[0]["chunks"][-1][0]


@pytest.mark.parametrize("tokens", [0, -1, True, None])
def test_capture_rejects_incomplete_or_invalid_counts(tmp_path: Path, tokens: int | None) -> None:
    root = tmp_path / "timed"
    with pytest.raises(ProfilerUsageError, match="token_count"), record_decode_requests(
        root, expected_requests=1,
    ) as chunk:
        chunk("first", 1)
        chunk("first", tokens)
    assert not (root / "profile-requests.json").exists()


def test_record_only_stream_bounds_and_clock_pairs(tmp_path: Path) -> None:
    root = tmp_path / "timings"
    barrier = Barrier(2)
    with record_decode_requests(root, expected_requests=2) as on_chunk:
        def client(stream: str) -> None:
            on_chunk(stream)
            barrier.wait(timeout=5)
            on_chunk(stream)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(client, ["stream-one", "stream-two"]))
    records = (root / "profile-requests.json").read_text()
    assert "stream-" not in records
    assert all(set(row) == {"response_id", "first_ns", "last_ns"} for row in json.loads(records))
    overlap = read_request_overlap(root)
    assert overlap.requests == 2 and overlap.end_ns > overlap.start_ns and overlap.wave_output_tokens is None
    with pytest.raises(FileExistsError), record_decode_requests(root, expected_requests=2):
        pytest.fail("Existing records must not be replaced")


def test_wake_controller_when_all_clients_are_streaming(tmp_path: Path) -> None:
    ready = Event()
    with record_decode_requests(tmp_path / "clients", expected_requests=2, ready=ready) as on_chunk:
        for stream in ("first", "first", "second", "first"):
            on_chunk(stream)
            assert not ready.is_set()
        on_chunk("second")
        assert ready.is_set()
    with pytest.raises(ProfilerUsageError, match="fresh unset event"), record_decode_requests(
        tmp_path / "second", expected_requests=2, ready=ready,
    ):
        pytest.fail("a previous wave must not trigger capture")


def test_unfinished_wave_publishes_no_timings(tmp_path: Path) -> None:
    root = tmp_path / "timings"
    with pytest.raises(ProfilerUsageError, match="Each expected stream"), record_decode_requests(
        root, expected_requests=2,
    ) as on_chunk:
        on_chunk("only one")
    assert not list(root.glob("*.json"))
