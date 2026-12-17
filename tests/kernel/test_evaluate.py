# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Independent raw tool, numerical, state, quality and timing gates."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import BenchMode, BiuStart, Lane, LogitRows, TimingPair, Verdict
from mindie_agent.core.sqlite import open_database
from mindie_agent.integrations.kernel_bridge import inspect_biu
from mindie_agent.kernel.evaluate import (
    AsyncReplay,
    ReplaySample,
    StateSnapshot,
    evaluate_async,
    evaluate_biu,
    evaluate_numeric,
    evaluate_quality,
    evaluate_replay,
    evaluate_state,
    evaluate_timing,
    parse_sanitizer,
)

from .records import SOURCE, digest

LOG = """[mssanitizer] Start memcheck sanitizer on kernel probe
[mssanitizer] Sanitizer finished on kernel probe. No error detected.
direct-elf kernel=probe calls=1
"""


def test_sanitizer_requires_observed_call_and_complete_correct_markers():
    assert parse_sanitizer(LOG, "probe", 1, 0).verdict is Verdict.PASS
    miss = parse_sanitizer("direct-elf kernel=probe calls=1", "probe", 1, 0)
    assert miss.verdict is Verdict.FAIL and miss.errors is None and miss.starts == 0
    assert parse_sanitizer("", "probe", 1, None).verdict is Verdict.TOOL_UNAVAILABLE
    assert parse_sanitizer(LOG, "probe", 1, None).verdict is Verdict.UNCOLLECTED
    for log in (LOG.replace("No error", "1 error"), LOG.replace("calls=1", "calls=0"),
                LOG.replace("on kernel probe", "on kernel other"), LOG.splitlines()[0], LOG + LOG,
                LOG.replace("Start memcheck", "Start racecheck"), LOG.replace("No error detected.", "...")):
        assert parse_sanitizer(log, "probe", 1, 0).verdict is Verdict.FAIL
    assert parse_sanitizer(LOG, "probe", 1, 86).verdict is Verdict.FAIL
    assert parse_sanitizer(LOG, "probe", 2, 0).verdict is Verdict.FAIL
    assert parse_sanitizer(LOG, "probe", 1, 0, tool="synccheck").verdict is Verdict.FAIL


def test_replay_separates_repeatability_reference_interchange_and_streams():
    samples = [ReplaySample(digest(b), b, b, b) for b in (b"A", b"B") * 5]
    result = evaluate_replay(samples)
    assert result.repeatability is result.eager_vs_graph is result.expected_per_input is Verdict.PASS
    bad = evaluate_replay([replace(s, expected=b"other") for s in samples])
    assert bad.repeatability is bad.eager_vs_graph is Verdict.PASS and bad.expected_per_input is Verdict.FAIL
    bad = evaluate_replay([replace(samples[0], graph=b"X"), *samples[1:]])
    assert bad.repeatability is bad.eager_vs_graph is bad.expected_per_input is Verdict.FAIL
    single = ReplaySample(digest(b"C"), b"C", b"C", b"C")
    partial = evaluate_replay([*samples, single])
    assert partial.repeatability is Verdict.UNCOLLECTED and partial.expected_per_input is Verdict.PASS
    assert evaluate_replay([replace(samples[0], graph=b"X"), *samples[1:], single]).repeatability is Verdict.FAIL
    for sequence in (samples[:9], samples[:1] * 10):
        with pytest.raises(ValueError):
            evaluate_replay(sequence)
    rows = [AsyncReplay(s, (1, 2), 1, 2, 3, s.graph) for s in samples]
    rows[0] = replace(rows[0], consumed=b"stale", addresses=(1, 4))
    handoff = evaluate_async(rows, captured=(1, 2), rebound=4, rebound_observed=b"A",
                             original_expected=b"A", rebound_expected=b"B")
    assert handoff.fixed_addresses is handoff.multistream_handoff is Verdict.FAIL
    assert handoff.rebinding_negative is Verdict.PASS


def test_numeric_formula_worst_row_finite_and_exact_discrete_state():
    score = evaluate_numeric(((1.0,), (2.0,)), ((1.0,), (4.0,)), max_abs=2, relative_l2=1)
    assert score.sum_sq_diff_over_sum_sq == pytest.approx(4/22)
    assert score.relative_l2 == pytest.approx(2 / 5**0.5)
    assert score.max_abs == 2 and score.worst_row == 1 and score.nonfinite == 0
    same = ((1e250, -1e250),)
    assert evaluate_numeric(same, same, max_abs=0, relative_l2=0).verdict is Verdict.PASS
    poison = evaluate_numeric(same, ((float("nan"), float("inf")),), max_abs=0, relative_l2=0)
    assert poison.verdict is Verdict.FAIL and poison.max_abs is None and poison.nonfinite == 2
    zero = ((0.0,),)
    equal = evaluate_numeric(zero, zero, max_abs=0, relative_l2=0)
    assert equal.verdict is Verdict.PASS and equal.max_abs == 0
    assert equal.sum_sq_diff_over_sum_sq is equal.relative_l2 is None
    assert evaluate_numeric(zero, ((1.0,),), max_abs=2, relative_l2=2).verdict is Verdict.FAIL
    before = StateSnapshot((b"old", b"protected"), (12, 3), ())
    after = StateSnapshot((b"new", b"protected"), (13, 3), (0,))
    assert evaluate_state(before, after, after) is Verdict.PASS
    for changed in (replace(after, versions=(12, 3)), replace(after, writes=(0, 1)),
                    replace(after, values=(b"new", b"changed"))):
        assert evaluate_state(before, after, changed) is Verdict.FAIL
    with pytest.raises(ValueError, match="unselected"):
        evaluate_state(before, replace(after, versions=(13, 4)), after)


def test_consistent_but_wrong_candidate_requires_cross_arm_logits():
    a = LogitRows(digest(b"A"), digest(b"prefix"), digest(b"cache"), (1, 2), (8, 11),
                  ((0.0, 1.0, 2.0), (2.0, 1.0, 0.0)), True)
    b = replace(a, source_sha256=SOURCE, logits=(a.logits[0], (0.0, 1.0, 2.0)))
    batch = replace(b, logits=a.logits)
    results = evaluate_quality(a, a, b, b, batch, b, a_batch=a, a_single=a, max_kl=0.01, max_logprob_delta=0.1)
    assert [r.verdict for r in results] == [Verdict.PASS, Verdict.PASS, Verdict.FAIL, Verdict.FAIL,
                                             Verdict.FAIL, Verdict.PASS]
    assert results[2].top1_flips == 1 and results[2].worst_position == 11
    with pytest.raises(ValueError, match="same-source"):
        evaluate_quality(a, a, a, a, a, a, max_kl=1, max_logprob_delta=1)
    for other in (replace(b, teacher_tokens=(2, 1)), replace(b, positions=(8, 12)),
                  replace(b, cache_sha256=SOURCE), replace(b, prefix_sha256=SOURCE)):
        with pytest.raises(ValueError):
            evaluate_quality(a, a, b, b, other, b, max_kl=1, max_logprob_delta=1)
    bad = replace(b, target_hit=False)
    assert evaluate_quality(a, a, b, b, bad, b, max_kl=1, max_logprob_delta=1)[4].verdict is Verdict.FAIL
    poison = replace(b, logits=(b.logits[0], (0.0, 1.0, float("nan"))))
    assert evaluate_quality(a, a, b, poison, b, b, max_kl=1, max_logprob_delta=1)[1].max_kl is None


def test_steady_and_post_flush_cannot_mix_profile_or_mismatched_states():
    ab = TimingPair("AB", 12.0, 10.0, SOURCE, SOURCE)
    ba = replace(ab, order="BA", candidate_us=9.0)
    control = digest(b"control")

    def evaluate(pairs, mode=BenchMode.STEADY, source=control, **kwargs):
        return evaluate_timing(pairs, mode, baseline_source=source, candidate_source=SOURCE, min_ratio=1.2, **kwargs)

    result = evaluate((ab, ba))
    assert result.verdict is Verdict.PASS and result.slowest_pair == 0 and result.candidate_median_us == 9.5
    flushed = tuple(replace(p, flush_rc=(0, 0)) for p in (ab, ba))
    assert evaluate(flushed, BenchMode.FLUSH).verdict is Verdict.PASS
    for pairs, mode in (((ab, ab), BenchMode.STEADY), ((ab, ba), BenchMode.PROFILE),
                        ((ab, replace(ba, candidate_state_sha256=digest(b"other"))), BenchMode.STEADY),
                        (flushed, BenchMode.STEADY), ((ab, ba), BenchMode.FLUSH),
                        ((flushed[0], replace(flushed[1], flush_rc=(1, 0))), BenchMode.FLUSH)):
        with pytest.raises(ValueError):
            evaluate(pairs, mode)
    for invalid in ({"blocking": True}, {"instrumented": True}, {"source": SOURCE}):
        with pytest.raises(ValueError):
            evaluate((ab, ba), **invalid)


AIC, AIV = Lane(0, "aic"), Lane(0, "aiv0")
WINDOW = (1_797_429_112_894_634_779, 1_797_429_112_894_634_879)


def _db(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = open_database(path)
    assert db is not None
    with closing(db):
        db.execute("CREATE TABLE BiuInstrStatus(group_id,core_type,block_id,instruction,timestamp,duration,checkpoint_info)")
        db.executemany("INSERT INTO BiuInstrStatus VALUES(?,?,?,?,?,?,?)", rows)
        db.commit()


def test_biu_empty_partial_aic_missing_or_misaligned_is_unknown(tmp_path: Path):
    path = tmp_path / "biu_perf.db"
    start = WINDOW[0]
    events = (BiuStart(AIC, 2, "CUBE", start-20), BiuStart(AIC, 2, "CUBE", start+5))

    def report(markers=events, **kwargs):
        return evaluate_biu(path, markers, expected_lanes=(AIC, AIV), hwts_frequency_mhz=1000,
                            window_ns=WINDOW, **kwargs)

    assert report().reason == "missing_db"
    _db(path, [(0, "aic", 2, "CUBE", 100, 50, None), (0, "aic", 2, "CUBE", 125, 40, None)])
    assert report(()).reason == "empty_capture" and not report(()).samples
    assert report(overlap=True).reason == "ambiguous_overlapping_tasks"
    assert report((events[0], replace(events[-1], start_ns=start+30))).reason == "unaligned_clock_domain"
    assert report((events[0], replace(events[-1], pipe="FIXP"))).reason.startswith("misaligned")
    partial = report()
    assert partial.verdict is Verdict.ATTRIBUTION_UNKNOWN and partial.reason == "partial_channels"
    assert partial.sampled_lanes == (AIC,) and partial.blocks == (2,) and partial.clipped == 1
    assert len(partial.samples) == 1 and partial.samples[0].sampled_fraction == pytest.approx(0.45)


def test_biu_timeline_keeps_epoch_precision_uses_ticks_even_when_json_duration_zero(tmp_path: Path):
    device = tmp_path / "device_1"
    _db(device / "sqlite/biu_perf.db", [(0, "aic", 2, "CUBE", 1000, 25, None)])
    info = device / "info.json.1"
    info.write_text(json.dumps({"cannVersion": "9.3.0", "DeviceInfo": [{"id": 1, "hwts_frequency": "500"}]}))
    output = tmp_path / "mindstudio_profiler_output"
    output.mkdir()
    timeline = output / "msprof_capture.json"
    timeline.write_text(json.dumps([
        {"name": "process_name", "pid": 9, "ph": "M", "args": {"name": "Biu Perf"}},
        {"name": "process_labels", "pid": 9, "ph": "M", "args": {"labels": "NPU 1"}},
        {"name": "thread_name", "pid": 9, "tid": 17, "ph": "M", "args": {"name": "Group0-aic"}},
        {"name": "CUBE", "pid": 9, "tid": 17, "ph": "X", "ts": "1797429112894634.779", "dur": 0,
         "args": {"Core Type": "aic", "Block Id": 2}},
    ]))
    result = inspect_biu(tmp_path, device=1, expected_lanes=(AIC,), window_ns=WINDOW)
    assert result.verdict is Verdict.PASS and result.samples[0].busy_ns == 50
    timeline.write_text("[]")
    assert inspect_biu(tmp_path, device=1, expected_lanes=(AIC,), window_ns=WINDOW).reason == "empty_capture"
    info.write_text('{"cannVersion":"unknown"}')
    assert inspect_biu(tmp_path, device=1, expected_lanes=(AIC,), window_ns=WINDOW).reason == "unsupported_cann_version"
