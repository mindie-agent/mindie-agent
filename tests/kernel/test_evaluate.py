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
from mindie_agent.contracts.kernel import (
    BenchMode,
    BiuStart,
    GateCode,
    KernelBackend,
    Lane,
    LogitRows,
    PromotionVerdict,
    SiliconCeilingVerdict,
    TimingPair,
    Verdict,
)
from mindie_agent.core.sqlite import open_database
from mindie_agent.debugger.sanitize import parse_direct_elf_sanitizer_log as parse_sanitizer
from mindie_agent.integrations.kernel_bridge import inspect_biu
from mindie_agent.kernel.evaluate import (
    UNIVERSAL_BENCH_SCHEMA,
    AsyncReplay,
    ReplaySample,
    StateSnapshot,
    evaluate_async,
    evaluate_biu,
    evaluate_numeric,
    evaluate_quality,
    evaluate_replay,
    evaluate_sanitizer_gate,
    evaluate_silicon_decoupled,
    evaluate_state,
    evaluate_timing,
    evaluate_universal_bench,
    extract_service_trace_delta,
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
    with pytest.raises(ValueError):
        parse_sanitizer(LOG, "probe", 0, 0)

    # P0-11: Any hazard diagnostic dominates a clean finish summary + rc=0 + valid call marker.
    oob_masked = (
        "[mssanitizer] Start memcheck sanitizer on kernel probe\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in probe\n"
        "[mssanitizer] Sanitizer finished on kernel probe. No error detected.\n"
        "direct-elf kernel=probe calls=1\n"
    )
    oob_rep = parse_sanitizer(oob_masked, "probe", 1, 0)
    assert oob_rep.verdict is Verdict.FAIL and oob_rep.errors is not None and oob_rep.errors >= 1

    race_warn = (
        "[mssanitizer] Start racecheck sanitizer on kernel probe\n"
        "====== WARNING: RAW hazard detected at 0x100 on UB\n"
        "[mssanitizer] Sanitizer finished on kernel probe. No error detected.\n"
        "direct-elf kernel=probe calls=1\n"
    )
    assert parse_sanitizer(race_warn, "probe", 1, 0, tool="racecheck").verdict is Verdict.FAIL

    sync_warn = (
        "[mssanitizer] Start synccheck sanitizer on kernel probe\n"
        "WARNING: synccheck hazard missing pipe_barrier\n"
        "[mssanitizer] Sanitizer finished on kernel probe. No error detected.\n"
        "direct-elf kernel=probe calls=1\n"
    )
    assert parse_sanitizer(sync_warn, "probe", 1, 0, tool="synccheck").verdict is Verdict.FAIL

    # P0-11: Completed call followed by unfinished Start (pending_starts > 0) MUST fail.
    dangling_start = LOG + "[mssanitizer] Start memcheck sanitizer on kernel probe\n"
    assert parse_sanitizer(dangling_start, "probe", 1, 0).verdict is Verdict.FAIL

    # Typed pure sanitizer gate evaluates frozen required checks without raw-log parsing.
    from mindie_agent.contracts.sanitizer import SanitizerCheckEvaluation, SanitizerRequiredCheck

    req_mem = SanitizerRequiredCheck("v1", "probe", "mssanitizer", "memcheck", "case0")
    req_sync = SanitizerRequiredCheck("v1", "probe", "mssanitizer", "synccheck", "case0")
    ev_mem_ok = SanitizerCheckEvaluation(
        check=req_mem,
        verdict=Verdict.PASS,
        report_path="mem.json",
        raw_log_path="mem.log",
        raw_log_sha256="a" * 64,
        reparsed_in_place=True,
        starts=1,
        ends=1,
        harness_calls=1,
        expected_calls=1,
        verified_hits=1,
        unfinished_launches=0,
        errors=0,
        dangerous_warnings=0,
        rc=0,
        identity_verified=True,
    )
    partial_gate = evaluate_sanitizer_gate((req_mem, req_sync), (ev_mem_ok,))
    assert partial_gate.verdict is Verdict.UNCOLLECTED and partial_gate.missing_checks == (req_sync,)
    ev_sync_ok = replace(ev_mem_ok, check=req_sync, report_path="sync.json", raw_log_path="sync.log")
    pass_gate = evaluate_sanitizer_gate((req_mem, req_sync), (ev_mem_ok, ev_sync_ok))
    assert pass_gate.verdict is Verdict.PASS and pass_gate.missing_checks == ()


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


def _balanced_pairs(base_us: float, cand_us: float, count: int = 4) -> list[dict[str, object]]:
    return [
        {"order": "AB" if i % 2 == 0 else "BA", "baseline_us": base_us, "candidate_us": cand_us}
        for i in range(count)
    ]


def _verified_parity(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "passed": True,
        "relative_l2": 2e-4,
        "max_abs": 1e-3,
        "cosine": 0.999999,
        "nonfinite_count": 0,
        "baseline_nonfinite_count": 0,
        "checked_outputs": 1,
    }
    base.update(overrides)
    return base


def _verified_replay(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "passed": True,
        "eager_vs_graph_max_abs": 0.0,
        "eager_vs_graph_rel_l2": 0.0,
        "replays": 10,
        "nonfinite": 0,
    }
    base.update(overrides)
    return base


def test_decoupled_silicon_and_universal_bench_real_combat_cases():
    # Combat Case 1: v7 q4PrefillHCD (3.29x @ 39% MFU) -> promotion=PASS, silicon=EVOLVE_HEADROOM (NOT killed!).
    hcd_scorecard = {
        "l_star_us": 118.56, "projected_us": 135.0,
        "cube_floor_us": 118.56, "hbm_floor_us": 24.0, "vector_floor_us": 0.0, "fixpipe_floor_us": 0.0,
        "measured_us": 304.0, "total_flops": 28_454_400_000, "compulsory_hbm_bytes": 96_000_000,
        "ridge_point_flops_per_byte": 60.0, "regime": "compute_bound",
    }
    decoupled = evaluate_silicon_decoupled(hcd_scorecard, speedup_x=3.29, parity_passed=True)
    assert decoupled.promotion_verdict is PromotionVerdict.PASS
    assert decoupled.silicon_verdict is SiliconCeilingVerdict.EVOLVE_HEADROOM
    assert decoupled.silicon.code is GateCode.SILICON
    assert decoupled.silicon.mfu == pytest.approx(0.39)
    assert decoupled.remaining_gap_us == pytest.approx(304.0 - 118.56)

    # P1-12: Physically impossible scorecard (measured_us < L* / 1.02) blocks promotion even in decoupled mode.
    ftl_decoupled = evaluate_silicon_decoupled(dict(hcd_scorecard, measured_us=50.0), speedup_x=6.0, parity_passed=True)
    assert ftl_decoupled.promotion_verdict is PromotionVerdict.FAIL
    assert ftl_decoupled.silicon_verdict is SiliconCeilingVerdict.FAIL

    hcd_receipt = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "q4PrefillHCD",
        "region": "residual_hc_norm",
        "backend": "shared_lib",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {
            "pairs": [
                {"order": "AB", "baseline_us": 1002.0, "candidate_us": 304.5},
                {"order": "BA", "baseline_us": 998.0, "candidate_us": 303.5},
                {"order": "AB", "baseline_us": 1001.0, "candidate_us": 304.2},
                {"order": "BA", "baseline_us": 999.0, "candidate_us": 303.8},
            ],
        },
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
        "linearity": [
            {"context": 4096, "batch": 16, "measured_us": 152.0, "baseline_us": 500.0, "floor_us": 59.28},
            {"context": 16384, "batch": 16, "measured_us": 304.0, "baseline_us": 1000.0, "floor_us": 118.56},
        ],
        "scorecard": hcd_scorecard,
    }
    hcd_verdict = evaluate_universal_bench(hcd_receipt)
    assert hcd_verdict.backend is KernelBackend.SHARED_LIB and hcd_verdict.et_exec_required is False
    assert hcd_verdict.promotion_verdict is PromotionVerdict.PASS
    assert hcd_verdict.silicon_verdict is SiliconCeilingVerdict.EVOLVE_HEADROOM
    assert hcd_verdict.speedup_x == pytest.approx(1000.0 / 304.0, rel=1e-4)
    assert hcd_verdict.headroom_x == pytest.approx(304.0 / 118.56)
    assert hcd_verdict.remaining_gap_us == pytest.approx(304.0 - 118.56)
    assert hcd_verdict.silicon is not None and hcd_verdict.silicon.code is GateCode.SILICON

    # Combat Case 2: v6 k6-moe-glue Triton (3.14x, ZERO ET_EXEC/ParameterABI/ResourcePlan!) -> promotion=PASS!
    triton_receipt = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "k6_moe_glue_triton",
        "region": "moe_routing_quant_glue",
        "backend": "triton",
        "build_purpose": "release",
        "kernel_identity": "triton:k6_moe_glue_v6",
        "timing": {
            "pairs": [
                {"order": "AB", "baseline_us": 952.0, "candidate_us": 303.0},
                {"order": "BA", "baseline_us": 948.0, "candidate_us": 302.0},
                {"order": "AB", "baseline_us": 951.0, "candidate_us": 302.5},
                {"order": "BA", "baseline_us": 949.0, "candidate_us": 302.5},
            ],
            "launch_count_before": 4,
            "launch_count_after": 1,
        },
        "parity": _verified_parity(max_abs=2e-4, relative_l2=5e-5),
        "graph_replay": _verified_replay(),
    }
    triton_verdict = evaluate_universal_bench(triton_receipt)
    assert triton_verdict.backend is KernelBackend.TRITON and triton_verdict.et_exec_required is False
    assert triton_verdict.promotion_verdict is PromotionVerdict.PASS
    assert triton_verdict.silicon_verdict is SiliconCeilingVerdict.UNCOLLECTED
    assert triton_verdict.speedup_x == pytest.approx(950.0 / 302.5, rel=1e-4)
    assert (triton_verdict.launch_count_before, triton_verdict.launch_count_after) == (4, 1)

    # TileLang & aclnn launch+wall reduction (1.08x with 4->1 launches) also promotes cleanly when verified.
    for backend_name in ("tilelang", "aclnn"):
        launch_win = evaluate_universal_bench({
            "schema": UNIVERSAL_BENCH_SCHEMA,
            "kernel_name": f"fused_norm_{backend_name}",
            "backend": backend_name,
            "build_purpose": "release",
            "source_sha256": SOURCE,
            "timing": {
                "pairs": _balanced_pairs(108.0, 100.0, 4),
                "launch_count_before": 4,
                "launch_count_after": 1,
            },
            "parity": _verified_parity(),
            "graph_replay": _verified_replay(),
        })
        assert launch_win.promotion_verdict is PromotionVerdict.PASS and launch_win.et_exec_required is False

    # Combat Case 3: Wave-1 moe.asc 7-barrier serial 0.57x -> promotion=FAIL AND silicon=FAIL!
    wave1_receipt = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "moe_wave1_serial",
        "region": "moe",
        "backend": "direct_elf",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "timing": {"pairs": _balanced_pairs(1738.5, 3050.0, 4)},
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
        "scorecard": {
            "l_star_us": 802.15, "projected_us": 900.0,
            "cube_floor_us": 120.0, "hbm_floor_us": 802.15, "vector_floor_us": 0.0, "fixpipe_floor_us": 0.0,
            "measured_us": 3050.0, "total_flops": 20_000_000_000, "compulsory_hbm_bytes": 3_208_600_000,
            "ridge_point_flops_per_byte": 60.0, "regime": "hbm_bound",
        },
        "overlap": {
            "stage_timings_us": [
                {"name": f"s{i}", "stage_us": t}
                for i, t in enumerate((107, 222, 29, 143, 352, 1967.5, 22.5, 210))
            ],
            "global_barrier_count": 7,
            "total_measured_us": 3050.0,
        },
    }
    wave1_verdict = evaluate_universal_bench(wave1_receipt)
    assert wave1_verdict.promotion_verdict is PromotionVerdict.FAIL
    assert wave1_verdict.silicon_verdict is SiliconCeilingVerdict.FAIL
    assert wave1_verdict.overlap is not None and wave1_verdict.overlap.code is GateCode.SERIAL
    assert wave1_verdict.silicon is not None and wave1_verdict.silicon.code is GateCode.SILICON

    # Converged kernel meets BOTH Tier-A and Tier-B -> promotion=PASS, silicon=CONVERGED.
    converged_card = dict(hcd_scorecard, l_star_us=90.0, cube_floor_us=90.0, measured_us=100.0)
    conv = evaluate_universal_bench({
        "schema": UNIVERSAL_BENCH_SCHEMA, "kernel_name": "q4_hc_wave2", "backend": "direct_elf",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "timing": {"pairs": _balanced_pairs(300.0, 100.0, 4)},
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
        "scorecard": converged_card,
    })
    assert conv.promotion_verdict is PromotionVerdict.PASS and conv.silicon_verdict is SiliconCeilingVerdict.CONVERGED

    with pytest.raises(ValueError, match="unsupported universal bench schema"):
        evaluate_universal_bench({"schema": "wrong/1"})


def test_universal_bench_blocks_self_certified_promotion_and_physical_contradictions():
    # P0-02 exact counterexample: bare scalar timing + bare boolean parity -> UNCOLLECTED (never PASS!).
    spoof = evaluate_universal_bench({
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "unverified_kernel",
        "backend": "direct_elf",
        "build_purpose": "release",
        "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
        "parity": {"passed": True},
    })
    assert spoof.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert spoof.parity_verdict is Verdict.UNCOLLECTED
    assert spoof.graph_replay_verdict is Verdict.UNCOLLECTED

    base_valid: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "verified_op",
        "backend": "triton",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {"pairs": _balanced_pairs(200.0, 100.0, 4)},
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }
    assert evaluate_universal_bench(base_valid).promotion_verdict is PromotionVerdict.PASS

    # Missing execution identity -> UNCOLLECTED.
    no_id = {k: v for k, v in base_valid.items() if k != "artifact_sha256"}
    assert evaluate_universal_bench(no_id).promotion_verdict is PromotionVerdict.UNCOLLECTED

    # Bare scalar timing or only 2 AB/BA blocks -> UNCOLLECTED; unbalanced blocks -> FAIL.
    assert evaluate_universal_bench(
        {**base_valid, "timing": {"baseline_us": 200.0, "candidate_us": 100.0}},
    ).promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert evaluate_universal_bench(
        {**base_valid, "timing": {"pairs": _balanced_pairs(200.0, 100.0, 2)}},
    ).promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert evaluate_universal_bench(
        {**base_valid, "timing": {"pairs": [*_balanced_pairs(200.0, 100.0, 4), {"order": "AB", "baseline_us": 200.0, "candidate_us": 100.0}]}},
    ).promotion_verdict is PromotionVerdict.FAIL
    # Declared blocks=6 with 1 AB block -> FAIL.
    assert evaluate_universal_bench(
        {**base_valid, "blocks": 6, "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
         "block_timings": [{"order": "AB", "mode": "cold_l2", "baseline_us": 200.0, "candidate_us": 100.0}]},
    ).promotion_verdict is PromotionVerdict.FAIL

    # Parity recomputation: bare boolean -> UNCOLLECTED; threshold violation / baseline NaN / 0 outputs -> FAIL.
    assert evaluate_universal_bench({**base_valid, "parity": {"passed": True}}).promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert evaluate_universal_bench(
        {**base_valid, "parity": _verified_parity(relative_l2=0.05)},
    ).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "parity": _verified_parity(cosine=0.99)},
    ).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "parity": _verified_parity(nonfinite_count=1)},
    ).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "parity": _verified_parity(baseline_nonfinite_count=2)},
    ).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "parity": _verified_parity(checked_outputs=0)},
    ).promotion_verdict is PromotionVerdict.FAIL

    # Graph replay: missing or bare boolean -> UNCOLLECTED; wrong output / <2 replays / nonfinite -> FAIL.
    assert evaluate_universal_bench({k: v for k, v in base_valid.items() if k != "graph_replay"}).promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert evaluate_universal_bench({**base_valid, "graph_replay": {"passed": True}}).promotion_verdict is PromotionVerdict.UNCOLLECTED
    wrong_graph = evaluate_universal_bench({**base_valid, "graph_replay": _verified_replay(eager_vs_graph_max_abs=1.5)})
    assert wrong_graph.promotion_verdict is PromotionVerdict.FAIL and wrong_graph.graph_replay_verdict is Verdict.FAIL
    assert evaluate_universal_bench({**base_valid, "graph_replay": _verified_replay(eager_vs_graph_rel_l2=0.05)}).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench({**base_valid, "graph_replay": _verified_replay(replays=1)}).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench({**base_valid, "graph_replay": _verified_replay(nonfinite=1)}).promotion_verdict is PromotionVerdict.FAIL

    # Cold-L2 coverage: claimed without achieved_cold_l2 -> UNCOLLECTED; achieved_cold_l2=False -> FAIL.
    assert evaluate_universal_bench({k: v for k, v in base_valid.items() if k != "achieved_cold_l2"}).promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert evaluate_universal_bench({**base_valid, "achieved_cold_l2": False}).promotion_verdict is PromotionVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "cold_l2": False, "achieved_cold_l2": False}, require_cold_l2=True,
    ).promotion_verdict is PromotionVerdict.FAIL

    # P1-12: Aligned ratio-of-medians speedup and order-effect denominator (median of all ratios).
    biased = evaluate_universal_bench({
        **base_valid,
        "timing": {
            "pairs": [
                {"order": "AB", "baseline_us": 200.0, "candidate_us": 100.0},
                {"order": "BA", "baseline_us": 150.0, "candidate_us": 100.0},
                {"order": "AB", "baseline_us": 200.0, "candidate_us": 100.0},
                {"order": "BA", "baseline_us": 150.0, "candidate_us": 100.0},
            ],
        },
    })
    assert biased.promotion_verdict is PromotionVerdict.FAIL
    assert biased.order_effect_pct == pytest.approx(abs(2.0 - 1.5) / 1.75 * 100.0)

    # P1-12: Physical contradictions (scorecard L* violation, timing mismatch, sublayer failure) block PASS!
    bad_lstar_card = {
        "l_star_us": 150.0, "projected_us": 160.0,
        "cube_floor_us": 150.0, "hbm_floor_us": 20.0, "vector_floor_us": 0.0, "fixpipe_floor_us": 0.0,
        "measured_us": 100.0, "total_flops": 30_000_000_000, "compulsory_hbm_bytes": 96_000_000,
        "ridge_point_flops_per_byte": 60.0, "regime": "compute_bound",
    }
    bad_lstar = evaluate_universal_bench({**base_valid, "scorecard": bad_lstar_card})
    assert bad_lstar.promotion_verdict is PromotionVerdict.FAIL and bad_lstar.silicon_verdict is SiliconCeilingVerdict.FAIL

    mismatched_card = dict(bad_lstar_card, l_star_us=50.0, cube_floor_us=50.0, projected_us=60.0, measured_us=250.0)
    mismatch_res = evaluate_universal_bench({**base_valid, "scorecard": mismatched_card})
    assert mismatch_res.promotion_verdict is PromotionVerdict.FAIL and mismatch_res.silicon_verdict is SiliconCeilingVerdict.FAIL

    bad_sublayer = evaluate_universal_bench({
        **base_valid,
        "sublayer": {
            "sublayer_kind": "token_parallel",
            "dispatches": [
                {"name": "core_op", "role": "core"},
                {"name": "rogue_glue", "role": "glue"},
            ],
        },
    })
    assert bad_sublayer.promotion_verdict is PromotionVerdict.FAIL and bad_sublayer.silicon_verdict is SiliconCeilingVerdict.FAIL
    assert evaluate_universal_bench(
        {**base_valid, "graph_replay": _verified_replay(eager_vs_graph_cosine=0.95)},
    ).promotion_verdict is PromotionVerdict.FAIL

    # ACLGraph integration health: hand-filled host gaps without provenance fail closed;
    # coverage drop, dropped buckets, or host-gap inflation past device savings -> FAIL.
    acl_hand_filled = evaluate_universal_bench({
        **base_valid,
        "graph_replay": _verified_replay(
            baseline_captured_ratio=1.0,
            candidate_captured_ratio=1.0,
            baseline_captured_buckets=[64, 128, 6144],
            candidate_captured_buckets=[64, 128, 6144],
            baseline_host_gap_us=3990.0,
            candidate_host_gap_us=4100.0,
            device_savings_us=45300.0,
        ),
    })
    assert acl_hand_filled.promotion_verdict is PromotionVerdict.FAIL
    assert any("hand_filled_host_gap_rejected" in r for r in acl_hand_filled.promotion_reasons)

    acl_clean = evaluate_universal_bench({
        **base_valid,
        "graph_replay": _verified_replay(
            baseline_captured_ratio=1.0,
            candidate_captured_ratio=1.0,
            baseline_captured_buckets=[64, 128, 6144],
            candidate_captured_buckets=[64, 128, 6144],
            baseline_host_gap_us=3990.0,
            candidate_host_gap_us=4100.0,
            device_savings_us=45300.0,
            host_gap_provenance={
                "source": "measured_trace_timestamps",
                "baseline_trace_sha256": "1" * 64,
                "candidate_trace_sha256": "2" * 64,
                "baseline_span_us": 53990.0,
                "baseline_kernel_union_us": 50000.0,
                "candidate_span_us": 8800.0,
                "candidate_kernel_union_us": 4700.0,
            },
        ),
    })
    assert acl_clean.promotion_verdict is PromotionVerdict.PASS and acl_clean.graph_replay_verdict is Verdict.PASS

    acl_cov_drop = evaluate_universal_bench({
        **base_valid,
        "graph_replay": _verified_replay(baseline_captured_ratio=1.0, candidate_captured_ratio=0.6),
    })
    assert acl_cov_drop.promotion_verdict is PromotionVerdict.FAIL and acl_cov_drop.graph_replay_verdict is Verdict.FAIL
    assert any("capture coverage regressed" in r for r in acl_cov_drop.promotion_reasons)

    acl_bkt_drop = evaluate_universal_bench({
        **base_valid,
        "graph_replay": _verified_replay(
            baseline_captured_buckets=[64, 128, 6144],
            candidate_captured_buckets=[64, 128],
        ),
    })
    assert acl_bkt_drop.promotion_verdict is PromotionVerdict.FAIL and acl_bkt_drop.graph_replay_verdict is Verdict.FAIL
    assert any("6144" in r for r in acl_bkt_drop.promotion_reasons)

    acl_host_gap = evaluate_universal_bench({
        **base_valid,
        "graph_replay": _verified_replay(
            baseline_host_gap_us=3990.0,
            candidate_host_gap_us=188360.0,
            device_savings_us=45300.0,
        ),
    })
    assert acl_host_gap.promotion_verdict is PromotionVerdict.FAIL and acl_host_gap.graph_replay_verdict is Verdict.FAIL
    assert any("host-side dispatch gap expanded" in r for r in acl_host_gap.promotion_reasons)

    for bad_pair in (
        {"baseline_captured_ratio": 1.0},
        {"baseline_captured_buckets": [64]},
        {"baseline_host_gap_us": 100.0},
    ):
        with pytest.raises(ValueError, match="supplied together"):
            evaluate_universal_bench({**base_valid, "graph_replay": _verified_replay(**bad_pair)})

    # Direct round-trip from direct_elf_harness.UniversalBenchReceipt.to_dict().
    from mindie_agent.kernel.target_kit.direct_elf_harness import (
        BenchBlockSample,
        UniversalBenchReceipt,
    )

    harness_receipt = UniversalBenchReceipt(
        schema=UNIVERSAL_BENCH_SCHEMA,
        name="triton_fused_op",
        passed=True,
        failure_reasons=(),
        blocks=4,
        replays_per_block=20,
        use_npu_graph=True,
        cold_l2=True,
        cold_l2_strategy="cold_ring+aclrtDeviceL2CacheFlush",
        baseline_cold_us=200.0,
        candidate_cold_us=100.0,
        speedup_cold_x=2.0,
        baseline_warm_us=100.0,
        candidate_warm_us=50.0,
        speedup_warm_x=2.0,
        baseline_median_us=200.0,
        candidate_median_us=100.0,
        speedup_x=2.0,
        ab_block_ratios=(2.0, 2.0),
        ba_block_ratios=(2.0, 2.0),
        order_effect_pct=0.0,
        block_timings=(
            BenchBlockSample(0, "AB", "cold_l2", 200.0, 100.0, 2.0),
            BenchBlockSample(1, "BA", "cold_l2", 200.0, 100.0, 2.0),
            BenchBlockSample(2, "AB", "cold_l2", 200.0, 100.0, 2.0),
            BenchBlockSample(3, "BA", "cold_l2", 200.0, 100.0, 2.0),
        ),
        l_star_us=60.0,
        compulsory_hbm_bytes=128_000_000,
        total_flops=0,
        achieved_hbm_gbps=1280.0,
        mbu=0.32,
        achieved_tflops=None,
        mfu=None,
        poison_check_passed=True,
        parity_checked=True,
        parity_passed=True,
        rel_l2=1e-4,
        cosine=0.999999,
        max_abs=1e-3,
        nan_or_inf_count=0,
        graph_replay_checked=True,
        graph_replay_deterministic=True,
        eager_vs_graph_max_abs=0.0,
        device_name="Ascend950DT_9582",
        backend="triton",
        achieved_cold_l2=True,
        graph_replay_passed=True,
        eager_vs_graph_rel_l2=0.0,
        eager_vs_graph_cosine=1.0,
        checked_outputs=1,
        graph_replay_checks=10,
        graph_replay_nonfinite=0,
        build_purpose="release",
    )
    rt = evaluate_universal_bench(harness_receipt.to_dict(), require_cold_l2=True)
    assert rt.promotion_verdict is PromotionVerdict.PASS and rt.speedup_x == pytest.approx(2.0)
    assert rt.evaluation_scope == "unit_op_only" and rt.service_trace_verified is False


def _write_trace_csv(
    path: Path,
    rows: list[tuple[str, str, float, float]] | list[tuple[str, str, float, float, str]],
    *,
    op_summary_format: bool = False,
    omit_start_col: bool = False,
    include_step_col: bool = False,
    default_step_id: str = "1",
    step_phase: str | None = None,
    step_phases: list[str] | None = None,
    query_tokens: list[str] | None = None,
    device_ids: list[str] | None = None,
) -> Path:
    base_cols = (
        ["Op Name", "OP Type", *([] if omit_start_col else ["Task Start Time(us)"]), "Task Duration(us)"]
        if op_summary_format
        else ["Name", "Type", *([] if omit_start_col else ["Start Time(us)"]), "Duration(us)"]
    )
    if include_step_col:
        base_cols.append("Step ID")
    if step_phase is not None or step_phases is not None:
        base_cols.append("Step Phase")
    if query_tokens is not None:
        base_cols.append("Query Tokens")
    if device_ids is not None:
        base_cols.append("Device_id")
    lines = [",".join(base_cols) + "\n"]
    for idx, row in enumerate(rows):
        name, op_type, start_us, dur_us = row[0], row[1], row[2], row[3]
        step_val = row[4] if len(row) == 5 else default_step_id
        cells = [name, op_type]
        if not omit_start_col:
            cells.append(f"{start_us:.3f}\t")
        cells.append(f"{dur_us:.3f}")
        if include_step_col:
            cells.append(step_val)
        if step_phases is not None:
            cells.append(step_phases[idx])
        elif step_phase is not None:
            cells.append(step_phase)
        if query_tokens is not None:
            cells.append(query_tokens[idx])
        if device_ids is not None:
            cells.append(device_ids[idx])
        lines.append(",".join(cells) + "\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_p04_service_trace_delta_v9_v10_genuine_win_and_scope_separation(tmp_path: Path) -> None:
    """P0.4: Auto-extracted ServiceTraceDelta catches v9 gap expansion, v10 launch explosion, and separates Gate-1/Gate-2."""
    unit_receipt: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "hc_fused_pre_post",
        "region": "residual_hc_norm",
        "backend": "shared_lib",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {
            "pairs": _balanced_pairs(300.0, 100.0, 4),
            "launch_count_before": 4,
            "launch_count_after": 1,
        },
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }

    # 1. Single-op receipt without service traces explicitly reports unit_op_only and service_trace_verified=False.
    unit_v = evaluate_universal_bench(unit_receipt)
    assert unit_v.promotion_verdict is PromotionVerdict.PASS
    assert unit_v.evaluation_scope == "unit_op_only"
    assert unit_v.service_trace_verified is False
    assert unit_v.service_trace_delta is None
    assert unit_v.numerical_policy_note is not None and "separate from end-to-end" in unit_v.numerical_policy_note

    # Requiring service trace without supplying traces yields UNCOLLECTED (never pretends to be service-verified).
    req_v = evaluate_universal_bench(unit_receipt, require_service_trace=True)
    assert req_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert req_v.evaluation_scope == "unit_op_only" and req_v.service_trace_verified is False

    # 2. v9 combat regression: uncovered gap expands 3.99 ms -> 188.36 ms, eating -62.54 ms device savings -> FAIL!
    # Baseline: kernel union = 200,000 us, uncovered gap = 3,990 us -> span = 203,990 us.
    # Candidate: kernel union = 137,460 us (+62,540 us device savings), uncovered gap = 188,360 us -> span = 325,820 us!
    epoch = 1792733126700000.0
    v9_base = _write_trace_csv(
        tmp_path / "v9_base.csv",
        [
            ("aclnnTextGatedResidual_0", "TextGatedResidual", epoch + 0.0, 100_000.0),
            ("aclnnGroupedMatmul_0", "GroupedMatmul", epoch + 103_990.0, 100_000.0),
        ],
        include_step_col=True,
    )
    v9_cand = _write_trace_csv(
        tmp_path / "v9_cand.csv",
        [
            ("hc_fused_pre_post_0", "HcFused", epoch + 0.0, 37_460.0),
            ("aclnnGroupedMatmul_0", "GroupedMatmul", epoch + 37_460.0 + 188_360.0, 100_000.0),
        ],
        include_step_col=True,
    )
    v9_delta = extract_service_trace_delta(v9_base, v9_cand, target_op_pattern=r"hc_fused")
    assert v9_delta.baseline_host_gap_us == pytest.approx(3990.0)
    assert v9_delta.candidate_host_gap_us == pytest.approx(188360.0)
    assert v9_delta.host_gap_delta_us == pytest.approx(184370.0)
    assert v9_delta.device_savings_us == pytest.approx(62540.0)
    assert v9_delta.net_wall_delta_us == pytest.approx(184370.0 - 62540.0)
    assert v9_delta.target_branch_hits == 1
    assert v9_delta.window_matched is True and v9_delta.comparison_basis == "per_step_matched"
    v9_verdict = evaluate_universal_bench(unit_receipt, service_trace_delta=v9_delta)
    assert v9_verdict.promotion_verdict is PromotionVerdict.FAIL
    assert v9_verdict.graph_replay_verdict is Verdict.PASS
    assert v9_verdict.evaluation_scope == "service_trace_failed"
    assert v9_verdict.service_trace_verified is False
    assert any("uncovered inter-kernel gap expanded" in r for r in v9_verdict.promotion_reasons)

    # 3. v10 hc_pf2 combat regression: +237 launches (100 -> 337) + uncovered gap eating device savings -> FAIL!
    v10_base_rows = [(f"aclnnTextGatedResidual_{i}", "TextGatedResidual", epoch + i * 102.0, 100.0) for i in range(100)]
    # 100 kernels x 100 us = 10,000 us device, 99 gaps x 2 us = 198 us gap -> span = 10,198 us.
    v10_cand_rows = [(f"hc_pf2_frag_{i}", "HcPf2Frag", epoch + i * 31.0, 28.0) for i in range(337)]
    # 337 kernels x 28 us = 9,436 us device (+564 us device savings), 336 gaps x 3 us = 1,008 us (+810 us gap) -> span = 10,444 us (+246 us regression!).
    v10_base = _write_trace_csv(tmp_path / "v10_base.csv", v10_base_rows, op_summary_format=True, include_step_col=True)
    v10_cand = _write_trace_csv(tmp_path / "v10_cand.csv", v10_cand_rows, op_summary_format=True, include_step_col=True)
    v10_delta = extract_service_trace_delta(v10_base, v10_cand, target_op_pattern=r"hc_pf2")
    assert (v10_delta.launch_count_before, v10_delta.launch_count_after) == (100, 337)
    assert v10_delta.device_savings_us == pytest.approx(564.0)
    assert v10_delta.host_gap_delta_us == pytest.approx(810.0)
    assert v10_delta.net_wall_delta_us == pytest.approx(246.0)
    assert v10_delta.target_branch_hits == 337
    v10_verdict = evaluate_universal_bench(unit_receipt, service_trace_delta=v10_delta)
    assert v10_verdict.promotion_verdict is PromotionVerdict.FAIL
    assert v10_verdict.graph_replay_verdict is Verdict.PASS
    assert v10_verdict.evaluation_scope == "service_trace_failed"
    # Gate-1 launch counts stay immutable; Gate-2 launch counts live on service_trace_delta.
    assert (v10_verdict.launch_count_before, v10_verdict.launch_count_after) == (4, 1)
    assert v10_verdict.service_trace_delta is not None
    assert (v10_verdict.service_trace_delta.launch_count_before, v10_verdict.service_trace_delta.launch_count_after) == (100, 337)
    assert v10_verdict.service_trace_verified is False
    assert any("launch_delta=+237" in r for r in v10_verdict.promotion_reasons)

    # 4. Genuine net win: regex alone is discovery-only (never certifies service_trace_verified);
    # with verified runtime_exec KernelHitTracker carrying real loaded_artifact_sha256 -> PASS!
    win_cand_rows = [(f"hc_fused_pre_post_{i}", "HcFused", epoch + i * 181.0, 180.0) for i in range(50)]
    # 50 kernels x 180 us = 9,000 us device (+1,000 us device savings), 49 gaps x 1 us = 49 us (-149 us gap) -> span = 9,049 us (-1,149 us net wall saved!).
    win_cand = _write_trace_csv(tmp_path / "win_cand.csv", win_cand_rows, op_summary_format=True, include_step_col=True)
    regex_only_delta = extract_service_trace_delta(v10_base, win_cand, target_op_pattern=r"hc_fused_pre_post")
    assert regex_only_delta.service_execution_attributed is False
    assert regex_only_delta.attribution_mode == "regex_discovery_only"
    regex_only_verdict = evaluate_universal_bench(unit_receipt, service_trace_delta=regex_only_delta, require_service_trace=True)
    assert regex_only_verdict.service_trace_verified is False

    win_hit_path = tmp_path / "win_hits.json"
    from mindie_agent.kernel.target_kit.overlay_stacker import KernelHitTracker

    win_tracker = KernelHitTracker(register_atexit=False, run_id="win-run-1", worker_rank=0)
    win_tracker.record(
        "hc_fused_pre_post",
        shape=(128, 2048),
        backend="shared_lib",
        phase="runtime_exec",
        loaded_artifact_sha256=SOURCE,
    )
    win_tracker.write_receipt(win_hit_path)
    win_delta = extract_service_trace_delta(
        v10_base,
        win_cand,
        target_op_pattern=r"hc_fused_pre_post",
        candidate_hit_receipt=win_hit_path,
        candidate_kernel_id="hc_fused_pre_post",
        candidate_artifact_sha256=SOURCE,
        expected_run_id="win-run-1",
    )
    assert win_delta.device_savings_us == pytest.approx(1000.0)
    assert win_delta.net_wall_delta_us == pytest.approx(-1149.0)
    assert win_delta.target_branch_hits == 50
    assert win_delta.window_matched is True and win_delta.comparison_basis == "per_step_matched"
    assert win_delta.service_execution_attributed is True
    assert win_delta.attribution_mode == "verified_loaded_sha_receipt"
    win_verdict = evaluate_universal_bench(unit_receipt, service_trace_delta=win_delta, require_service_trace=True)
    assert win_verdict.promotion_verdict is PromotionVerdict.PASS
    assert win_verdict.graph_replay_verdict is Verdict.PASS
    assert win_verdict.evaluation_scope == "service_trace_verified"
    assert win_verdict.service_trace_verified is True
    assert win_verdict.measured_boundary == "service_step_trace"
    assert (win_verdict.launch_count_before, win_verdict.launch_count_after) == (4, 1)
    assert win_verdict.service_trace_delta is not None
    assert (win_verdict.service_trace_delta.launch_count_before, win_verdict.service_trace_delta.launch_count_after) == (100, 50)

    # 5. Candidate trace with 0 hits matching target_op_pattern fails closed.
    zero_hit_delta = extract_service_trace_delta(v10_base, win_cand, target_op_pattern=r"nonexistent_custom_op")
    assert zero_hit_delta.target_branch_hits == 0
    zero_hit_v = evaluate_universal_bench(unit_receipt, service_trace_delta=zero_hit_delta)
    assert zero_hit_v.promotion_verdict is PromotionVerdict.FAIL
    assert zero_hit_v.evaluation_scope == "service_trace_failed"
    assert zero_hit_v.service_trace_verified is False
    assert any("0 hits matching target_op_pattern" in r for r in zero_hit_v.promotion_reasons)

    # 6. Missing or incomplete timestamps fail closed (never fabricate zero uncovered gap!).
    no_ts_csv = _write_trace_csv(tmp_path / "no_ts.csv", [("op_a", "OpA", 0.0, 100.0)], omit_start_col=True)
    with pytest.raises(ValueError, match="missing Start Time"):
        extract_service_trace_delta(v10_base, no_ts_csv)

    partial_ts_csv = tmp_path / "partial_ts.csv"
    partial_ts_csv.write_text(
        "Name,Type,Start Time(us),Duration(us)\n"
        "op_a,OpA,0.0,100.0\n"
        "op_b,OpB,,50.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete or negative start timestamp"):
        extract_service_trace_delta(v10_base, partial_ts_csv)


def test_p01_p02_service_trace_unequal_steps_and_bypasses_rejected(tmp_path: Path) -> None:
    """P0-1 & P0-2: Unequal step counts, same-CSV bypass, omitted target_op_pattern, and Gate-1 contamination fail closed."""
    unit_receipt: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "hc_fused_pre_post",
        "region": "residual_hc_norm",
        "backend": "shared_lib",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {
            "pairs": _balanced_pairs(300.0, 100.0, 4),
            "launch_count_before": 4,
            "launch_count_after": 1,
        },
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }

    # P0-1a: Baseline has 2 steps @ 100 us each (200 us raw total), Candidate has 1 step @ 150 us (50% per-step regression!).
    base_2step = _write_trace_csv(
        tmp_path / "base_2step.csv",
        [
            ("stock_op_0", "StockOp", 0.0, 100.0, "1"),
            ("stock_op_1", "StockOp", 100.0, 100.0, "2"),
        ],
        include_step_col=True,
    )
    cand_1step_regress = _write_trace_csv(
        tmp_path / "cand_1step_regress.csv",
        [
            ("hc_fused_0", "HcFused", 0.0, 150.0, "1"),
        ],
        include_step_col=True,
    )
    unequal_delta = extract_service_trace_delta(base_2step, cand_1step_regress, target_op_pattern=r"hc_fused")
    assert (unequal_delta.baseline_steps, unequal_delta.candidate_steps) == (2, 1)
    assert unequal_delta.baseline_span_us == pytest.approx(100.0)
    assert unequal_delta.candidate_span_us == pytest.approx(150.0)
    assert unequal_delta.net_wall_delta_us == pytest.approx(50.0)
    assert unequal_delta.window_matched is False
    assert unequal_delta.comparison_basis == "per_step_unmatched"
    unequal_v = evaluate_universal_bench(unit_receipt, service_trace_delta=unequal_delta, require_service_trace=True)
    assert unequal_v.promotion_verdict is PromotionVerdict.FAIL
    assert unequal_v.evaluation_scope == "service_trace_failed"
    assert unequal_v.service_trace_verified is False

    # P0-1b: Unequal step counts WITHOUT per-step regression (2 steps @ 100 us vs 1 step @ 90 us) -> UNCOLLECTED (not verified).
    cand_1step_fast = _write_trace_csv(
        tmp_path / "cand_1step_fast.csv",
        [("hc_fused_0", "HcFused", 0.0, 90.0, "1")],
        include_step_col=True,
    )
    unmatched_fast = extract_service_trace_delta(base_2step, cand_1step_fast, target_op_pattern=r"hc_fused")
    assert unmatched_fast.window_matched is False and unmatched_fast.net_wall_delta_us == pytest.approx(-10.0)
    unmatched_v = evaluate_universal_bench(unit_receipt, service_trace_delta=unmatched_fast, require_service_trace=True)
    assert unmatched_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert unmatched_v.evaluation_scope == "service_trace_failed"
    assert unmatched_v.service_trace_verified is False

    # P0-1c: Traces without Step ID column: raw unverified window refuses service_trace_verified=True; explicit step counts normalize!
    raw_base_2step = _write_trace_csv(
        tmp_path / "raw_base_2step.csv",
        [("stock_op_0", "StockOp", 0.0, 100.0), ("stock_op_1", "StockOp", 100.0, 100.0)],
    )
    raw_cand_1step = _write_trace_csv(
        tmp_path / "raw_cand_1step.csv",
        [("hc_fused_0", "HcFused", 0.0, 150.0)],
    )
    raw_unverified = extract_service_trace_delta(raw_base_2step, raw_cand_1step, target_op_pattern=r"hc_fused")
    assert raw_unverified.window_matched is False and raw_unverified.comparison_basis == "unverified_raw_window"
    raw_v = evaluate_universal_bench(unit_receipt, service_trace_delta=raw_unverified, require_service_trace=True)
    assert raw_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert raw_v.service_trace_verified is False and raw_v.evaluation_scope == "service_trace_failed"

    explicit_norm = extract_service_trace_delta(
        raw_base_2step, raw_cand_1step, target_op_pattern=r"hc_fused", baseline_steps=2, candidate_steps=1,
    )
    assert explicit_norm.baseline_span_us == pytest.approx(100.0)
    assert explicit_norm.candidate_span_us == pytest.approx(150.0)
    assert explicit_norm.net_wall_delta_us == pytest.approx(50.0)
    assert explicit_norm.window_matched is False and explicit_norm.comparison_basis == "explicit_step_unmatched"
    explicit_v = evaluate_universal_bench(unit_receipt, service_trace_delta=explicit_norm, require_service_trace=True)
    assert explicit_v.promotion_verdict is PromotionVerdict.FAIL and explicit_v.service_trace_verified is False

    # P0-1d: Step ID present in only one trace OR multi-device CSV fails closed with ValueError; phase mismatch refuses verification.
    with pytest.raises(ValueError, match="schema mismatch"):
        extract_service_trace_delta(base_2step, raw_cand_1step, target_op_pattern=r"hc_fused")
    multi_dev = _write_trace_csv(
        tmp_path / "multi_dev.csv",
        [("op0", "Op", 0.0, 50.0, "1"), ("op1", "Op", 50.0, 50.0, "1")],
        include_step_col=True,
        device_ids=["0", "1"],
    )
    with pytest.raises(ValueError, match="multiple devices"):
        extract_service_trace_delta(multi_dev, cand_1step_fast, target_op_pattern=r"hc_fused")
    prefill_csv = _write_trace_csv(
        tmp_path / "prefill.csv",
        [("stock_op_0", "StockOp", 0.0, 200.0, "1")],
        include_step_col=True,
        step_phase="prefill",
    )
    decode_csv = _write_trace_csv(
        tmp_path / "decode.csv",
        [("hc_fused_0", "HcFused", 0.0, 100.0, "1")],
        include_step_col=True,
        step_phase="decode",
    )
    phase_delta = extract_service_trace_delta(prefill_csv, decode_csv, target_op_pattern=r"hc_fused")
    assert phase_delta.window_matched is False and phase_delta.window_mismatch_reason is not None
    assert "step phase mismatch" in phase_delta.window_mismatch_reason

    # P0-2 Bypass #1a: Supplying the SAME CSV twice fails with service_trace_identical_baseline_and_candidate.
    same_delta = extract_service_trace_delta(cand_1step_fast, cand_1step_fast, target_op_pattern=r"hc_fused")
    same_v = evaluate_universal_bench(unit_receipt, service_trace_delta=same_delta, require_service_trace=True)
    assert same_v.promotion_verdict is PromotionVerdict.FAIL
    assert same_v.evaluation_scope == "service_trace_failed"
    assert same_v.service_trace_verified is False
    assert any("service_trace_identical_baseline_and_candidate" in r for r in same_v.promotion_reasons)

    # P0-2 Bypass #1b: Omitting target_op_pattern on distinct winning traces cannot earn service_trace_verified=True.
    base_1step = _write_trace_csv(
        tmp_path / "base_1step.csv",
        [("stock_op_0", "StockOp", 0.0, 120.0, "1"), ("stock_op_1", "StockOp", 125.0, 80.0, "1")],
        include_step_col=True,
    )
    no_pat_delta = extract_service_trace_delta(base_1step, cand_1step_fast)
    no_pat_v = evaluate_universal_bench(unit_receipt, service_trace_delta=no_pat_delta, require_service_trace=True)
    assert no_pat_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert no_pat_v.evaluation_scope == "service_trace_failed"
    assert no_pat_v.service_trace_verified is False
    assert any("target_op_pattern" in r for r in no_pat_v.promotion_reasons)

    # P0-2 Bypass #2a: Local 1.03x receipt with unchanged Gate-1 launches (4->4) CANNOT be rescued by Gate-2 launch reduction!
    win_delta = extract_service_trace_delta(base_1step, cand_1step_fast, target_op_pattern=r"hc_fused")
    assert win_delta.launch_count_before == 2 and win_delta.launch_count_after == 1
    weak_local_receipt = {
        **unit_receipt,
        "timing": {
            "pairs": _balanced_pairs(103.0, 100.0, 4),
            "launch_count_before": 4,
            "launch_count_after": 4,
        },
    }
    weak_v = evaluate_universal_bench(weak_local_receipt, service_trace_delta=win_delta, require_service_trace=True)
    assert weak_v.promotion_verdict is PromotionVerdict.FAIL
    assert (weak_v.launch_count_before, weak_v.launch_count_after) == (4, 4)
    assert weak_v.service_trace_verified is False
    assert weak_v.evaluation_scope == "service_trace_failed"
    assert any("below promotion bar" in r for r in weak_v.promotion_reasons)

    # P0-2 Bypass #2b: Existing Gate-1 graph_replay host-gap failure MUST NOT be overwritten by a passing Gate-2 trace!
    bad_replay_receipt = {
        **unit_receipt,
        "graph_replay": _verified_replay(
            baseline_host_gap_us=3990.0,
            candidate_host_gap_us=188360.0,
            device_savings_us=45300.0,
        ),
    }
    bad_replay_v = evaluate_universal_bench(bad_replay_receipt, service_trace_delta=win_delta, require_service_trace=True)
    assert bad_replay_v.promotion_verdict is PromotionVerdict.FAIL
    assert bad_replay_v.graph_replay_verdict is Verdict.FAIL
    assert bad_replay_v.service_trace_verified is False
    assert bad_replay_v.evaluation_scope == "service_trace_failed"
    assert any("host-side dispatch gap expanded" in r for r in bad_replay_v.promotion_reasons)

    # P0-2 Bypass #3: Failed Gate-1 parity cannot coexist with service_trace_verified=True.
    bad_parity_receipt = {
        **unit_receipt,
        "parity": _verified_parity(relative_l2=0.5),
    }
    bad_parity_v = evaluate_universal_bench(bad_parity_receipt, service_trace_delta=win_delta, require_service_trace=True)
    assert bad_parity_v.promotion_verdict is PromotionVerdict.FAIL
    assert bad_parity_v.parity_verdict is Verdict.FAIL
    assert bad_parity_v.service_trace_verified is False
    assert bad_parity_v.evaluation_scope == "service_trace_failed"


def test_r2_p01_p02_workload_multiset_explicit_steps_and_binary_attribution(tmp_path: Path) -> None:
    """Round-2 P0-1 & P0-2: Workload multiset regression, unverified explicit steps, and unchanged-baseline bypasses."""
    from mindie_agent.kernel.target_kit.overlay_stacker import KernelHitTracker

    unit_receipt: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "hc_fused_pre_post",
        "region": "residual_hc_norm",
        "backend": "shared_lib",
        "build_purpose": "release",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {
            "pairs": _balanced_pairs(300.0, 100.0, 4),
            "launch_count_before": 4,
            "launch_count_after": 1,
        },
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }

    # P0-1a (Exact Astra repro): 3 decode steps with identical token sets {1, 128} but shifted multiplicities!
    # Baseline: [128, 128, 1] -> durations [100, 100, 10] (mean 70 us)
    # Candidate: [128, 1, 1]  -> durations [110, 11, 11]  (mean 44 us, 10% regression on BOTH buckets!)
    base_multiset = _write_trace_csv(
        tmp_path / "base_multiset.csv",
        [
            ("stock_op_0", "StockOp", 0.0, 100.0, "1"),
            ("stock_op_1", "StockOp", 200.0, 100.0, "2"),
            ("stock_op_2", "StockOp", 400.0, 10.0, "3"),
        ],
        include_step_col=True,
        step_phase="decode",
        query_tokens=["128", "128", "1"],
    )
    cand_multiset_regress = _write_trace_csv(
        tmp_path / "cand_multiset_regress.csv",
        [
            ("hc_fused_pre_post_0", "HcFused", 0.0, 110.0, "1"),
            ("hc_fused_pre_post_1", "HcFused", 200.0, 11.0, "2"),
            ("hc_fused_pre_post_2", "HcFused", 400.0, 11.0, "3"),
        ],
        include_step_col=True,
        step_phase="decode",
        query_tokens=["128", "1", "1"],
    )
    ms_delta = extract_service_trace_delta(base_multiset, cand_multiset_regress, target_op_pattern=r"hc_fused")
    assert (ms_delta.baseline_steps, ms_delta.candidate_steps) == (3, 3)
    assert ms_delta.window_matched is False
    assert ms_delta.comparison_basis == "per_step_unmatched"
    assert ms_delta.window_mismatch_reason is not None
    assert "step_workload_distribution_mismatch" in ms_delta.window_mismatch_reason
    ms_v = evaluate_universal_bench(unit_receipt, service_trace_delta=ms_delta, require_service_trace=True)
    assert ms_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert ms_v.service_trace_verified is False
    assert ms_v.evaluation_scope == "service_trace_failed"

    # P0-1b: Matching multiset [128, 128, 1] in both traces + verified runtime hit receipt with loaded SHA passes cleanly!
    cand_multiset_ok = _write_trace_csv(
        tmp_path / "cand_multiset_ok.csv",
        [
            ("hc_fused_pre_post_0", "HcFused", 0.0, 90.0, "1"),
            ("hc_fused_pre_post_1", "HcFused", 200.0, 90.0, "2"),
            ("hc_fused_pre_post_2", "HcFused", 400.0, 9.0, "3"),
        ],
        include_step_col=True,
        step_phase="decode",
        query_tokens=["128", "128", "1"],
    )
    ms_hit_path = tmp_path / "ms_ok_hits.json"
    ms_tracker = KernelHitTracker(register_atexit=False, run_id="ms-ok-run", worker_rank=0)
    ms_tracker.record(
        "hc_fused_pre_post",
        shape=(128, 2048),
        backend="shared_lib",
        phase="runtime_exec",
        loaded_artifact_sha256=SOURCE,
    )
    ms_tracker.write_receipt(ms_hit_path)
    ms_ok_delta = extract_service_trace_delta(
        base_multiset,
        cand_multiset_ok,
        target_op_pattern=r"hc_fused",
        candidate_hit_receipt=ms_hit_path,
        candidate_kernel_id="hc_fused_pre_post",
        candidate_artifact_sha256=SOURCE,
        expected_run_id="ms-ok-run",
    )
    assert ms_ok_delta.window_matched is True
    assert ms_ok_delta.comparison_basis == "per_step_matched"
    assert ms_ok_delta.baseline_target_branch_hits == 0 and ms_ok_delta.target_branch_hits == 3
    assert ms_ok_delta.service_execution_attributed is True
    ms_ok_v = evaluate_universal_bench(unit_receipt, service_trace_delta=ms_ok_delta, require_service_trace=True)
    assert ms_ok_v.promotion_verdict is PromotionVerdict.PASS
    assert ms_ok_v.service_trace_verified is True
    assert ms_ok_v.evaluation_scope == "service_trace_verified"

    # P0-1c: Explicit equal step counts on raw CSVs lacking Step ID NEVER certify service_trace_verified=True!
    raw_base = _write_trace_csv(tmp_path / "raw_eq_base.csv", [("stock_op_0", "StockOp", 0.0, 120.0)])
    raw_cand = _write_trace_csv(tmp_path / "raw_eq_cand.csv", [("hc_fused_pre_post_0", "HcFused", 0.0, 80.0)])
    explicit_eq = extract_service_trace_delta(
        raw_base, raw_cand, target_op_pattern=r"hc_fused", baseline_steps=1, candidate_steps=1,
    )
    assert explicit_eq.window_matched is False
    assert explicit_eq.comparison_basis == "explicit_step_unverified"
    assert explicit_eq.window_mismatch_reason is not None
    assert "explicit_step_boundaries_unverified" in explicit_eq.window_mismatch_reason
    explicit_eq_v = evaluate_universal_bench(unit_receipt, service_trace_delta=explicit_eq, require_service_trace=True)
    assert explicit_eq_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert explicit_eq_v.service_trace_verified is False
    assert explicit_eq_v.evaluation_scope == "service_trace_failed"

    # P0-2a (Exact Astra repro): Unchanged baseline captured twice with different timestamps + stock op GroupedMatmul!
    base_cap1 = _write_trace_csv(
        tmp_path / "unchanged_base_1.csv",
        [
            ("aclnnTextGatedResidual_0", "TextGatedResidual", 1000.0, 100.0, "1"),
            ("aclnnGroupedMatmul_0", "GroupedMatmul", 1105.0, 200.0, "1"),
        ],
        include_step_col=True,
    )
    base_cap2 = _write_trace_csv(
        tmp_path / "unchanged_base_2.csv",
        [
            ("aclnnTextGatedResidual_0", "TextGatedResidual", 5000.0, 100.0, "1"),
            ("aclnnGroupedMatmul_0", "GroupedMatmul", 5105.0, 200.0, "1"),
        ],
        include_step_col=True,
    )
    unchanged_delta = extract_service_trace_delta(base_cap1, base_cap2, target_op_pattern="GroupedMatmul")
    assert unchanged_delta.baseline_trace_sha256 != unchanged_delta.candidate_trace_sha256
    assert unchanged_delta.baseline_target_branch_hits == 1
    assert unchanged_delta.target_branch_hits == 1
    assert unchanged_delta.net_wall_delta_us == pytest.approx(0.0)
    assert unchanged_delta.service_execution_attributed is False
    unchanged_v = evaluate_universal_bench(
        unit_receipt, service_trace_delta=unchanged_delta, require_service_trace=True,
    )
    assert unchanged_v.promotion_verdict is PromotionVerdict.UNCOLLECTED
    assert unchanged_v.service_trace_verified is False
    assert unchanged_v.evaluation_scope == "service_trace_failed"
    assert any("service_trace_unattributed_candidate_execution" in r for r in unchanged_v.promotion_reasons)

    # P0-2b: Explicit KernelHitTracker runtime_exec receipt binds an in-place stock-op name cleanly;
    # capture-only receipts and mismatched artifact SHA-256 fail closed!
    hit_path = tmp_path / "svc_hits.json"
    tracker = KernelHitTracker(register_atexit=False, run_id="svc-r2-run", worker_rank=0)
    tracker.record(
        "hc_fused_pre_post",
        shape=(128, 2048),
        backend="shared_lib",
        phase="runtime_exec",
        loaded_artifact_sha256=SOURCE,
    )
    tracker.write_receipt(hit_path)

    cand_inplace_win = _write_trace_csv(
        tmp_path / "cand_inplace_win.csv",
        [
            ("aclnnTextGatedResidual_0", "TextGatedResidual", 5000.0, 60.0, "1"),
            ("aclnnGroupedMatmul_0", "GroupedMatmul", 5065.0, 200.0, "1"),
        ],
        include_step_col=True,
    )
    receipt_delta = extract_service_trace_delta(
        base_cap1,
        cand_inplace_win,
        target_op_pattern="GroupedMatmul",
        candidate_hit_receipt=hit_path,
        candidate_kernel_id="hc_fused_pre_post",
        expected_run_id="svc-r2-run",
    )
    assert receipt_delta.baseline_target_branch_hits == 1 and receipt_delta.target_branch_hits == 1
    assert receipt_delta.service_execution_attributed is True
    assert receipt_delta.verified_execution_run_id == "svc-r2-run"
    assert receipt_delta.candidate_artifact_sha256 == SOURCE
    receipt_v = evaluate_universal_bench(unit_receipt, service_trace_delta=receipt_delta, require_service_trace=True)
    assert receipt_v.promotion_verdict is PromotionVerdict.PASS
    assert receipt_v.service_trace_verified is True
    assert receipt_v.evaluation_scope == "service_trace_verified"

    # Capture-only hit receipt MUST fail closed.
    cap_hit_path = tmp_path / "svc_hits_cap_only.json"
    cap_tracker = KernelHitTracker(register_atexit=False, run_id="svc-r2-cap", worker_rank=0)
    cap_tracker.record("hc_fused_pre_post", shape=(128, 2048), backend="shared_lib", in_graph_capture=True)
    cap_tracker.write_receipt(cap_hit_path)
    cap_delta = extract_service_trace_delta(
        base_cap1,
        cand_inplace_win,
        target_op_pattern="GroupedMatmul",
        candidate_hit_receipt=cap_hit_path,
        candidate_kernel_id="hc_fused_pre_post",
    )
    assert cap_delta.service_execution_attributed is False
    cap_v = evaluate_universal_bench(unit_receipt, service_trace_delta=cap_delta, require_service_trace=True)
    assert cap_v.promotion_verdict is PromotionVerdict.FAIL
    assert cap_v.service_trace_verified is False
    assert cap_v.evaluation_scope == "service_trace_failed"
    assert any("service_trace_unattributed_candidate_execution" in r for r in cap_v.promotion_reasons)

    # Mismatched candidate artifact SHA-256 against Gate-1 receipt MUST fail closed.
    wrong_sha_path = tmp_path / "svc_hits_wrong_sha.json"
    wrong_tracker = KernelHitTracker(register_atexit=False, run_id="svc-r2-run", worker_rank=0)
    wrong_tracker.record(
        "hc_fused_pre_post",
        shape=(128, 2048),
        backend="shared_lib",
        phase="runtime_exec",
        loaded_artifact_sha256="f" * 64,
    )
    wrong_tracker.write_receipt(wrong_sha_path)
    wrong_sha_delta = extract_service_trace_delta(
        base_cap1,
        cand_inplace_win,
        target_op_pattern="GroupedMatmul",
        candidate_hit_receipt=wrong_sha_path,
        candidate_kernel_id="hc_fused_pre_post",
    )
    wrong_sha_v = evaluate_universal_bench(
        unit_receipt, service_trace_delta=wrong_sha_delta, require_service_trace=True,
    )
    assert wrong_sha_v.promotion_verdict is PromotionVerdict.FAIL
    assert wrong_sha_v.service_trace_verified is False
    assert wrong_sha_v.evaluation_scope == "service_trace_failed"
    assert any("service_trace_artifact_sha256_mismatch" in r for r in wrong_sha_v.promotion_reasons)


def test_r21_no_cross_kernel_sha_borrowing_and_legitimate_multi_image_worker(tmp_path: Path) -> None:
    """R21: Never borrow loaded SHA from another kernel or top-level worker field; support legitimate multi-image workers."""
    import json

    from mindie_agent.kernel.target_kit.overlay_stacker import (
        HIT_RECEIPT_SCHEMA,
        KernelHitTracker,
        verify_hit_receipt,
    )

    sha_a = "1" * 64
    sha_b = "2" * 64

    # 1. Cross-kernel SHA borrowing veto: kernel_a has sha_a, target kernel_b has runtime_exec hits WITHOUT its own SHA,
    #    and top-level loaded_artifact_sha256 is set to sha_a. MUST FAIL CLOSED for kernel_b!
    borrow_path = tmp_path / "borrow_hits.json"
    borrow_payload = {
        "schema": HIT_RECEIPT_SCHEMA,
        "run_id": "r21-borrow-run",
        "worker_rank": 0,
        "worker_incarnation": "pid:1001",
        "pid": 1001,
        "loaded_artifact_sha256": sha_a,
        "loaded_artifact_sha256s": [sha_a],
        "kernels": {
            "other_kernel_a": {
                "hits": 5,
                "runtime_exec_hits": 5,
                "graph_capture_hits": 0,
                "backends": ["direct_elf"],
                "entries": ["other_entry_a"],
                "loaded_artifact_sha256": sha_a,
                "loaded_artifact_sha256s": [sha_a],
                "buckets": [64],
                "dispatch_slices": [
                    {
                        "entry": "other_entry_a",
                        "bucket": 64,
                        "loaded_artifact_sha256": sha_a,
                        "hits": 5,
                        "runtime_exec_hits": 5,
                        "graph_capture_hits": 0,
                    },
                ],
            },
            "target_kernel_b": {
                "hits": 4,
                "runtime_exec_hits": 4,
                "graph_capture_hits": 0,
                "backends": ["direct_elf"],
                "entries": ["target_entry_b"],
                "buckets": [64],
                # Intentionally omitted loaded_artifact_sha256 / loaded_artifact_sha256s
            },
        },
    }
    borrow_path.write_text(json.dumps(borrow_payload), encoding="utf-8")

    borrow_check = verify_hit_receipt(
        borrow_path,
        required_kernels=("target_kernel_b",),
        expected_run_id="r21-borrow-run",
        expected_loaded_sha256=sha_a,
        require_loaded_sha256=True,
    )
    assert borrow_check.passed is False
    assert borrow_check.per_kernel_loaded_sha256s.get("target_kernel_b") == ()
    assert borrow_check.error is not None and "missing measured loaded_artifact_sha256" in borrow_check.error
    assert any(
        da.kernel_id == "other_kernel_a" and da.loaded_artifact_sha256s == (sha_a,)
        for da in borrow_check.dispatch_attributions
    )
    assert any(
        da.kernel_id == "target_kernel_b" and da.loaded_artifact_sha256s == () and da.unattributed_runtime_exec_hits == 4
        for da in borrow_check.dispatch_attributions
    )

    # Same borrowing attempt through extract_service_trace_delta MUST NOT certify service execution!
    base_csv = _write_trace_csv(
        tmp_path / "r21_base.csv",
        [("stock_op_0", "StockOp", 0.0, 200.0, "1")],
        include_step_col=True,
    )
    cand_csv = _write_trace_csv(
        tmp_path / "r21_cand.csv",
        [("target_kernel_b_0", "TargetB", 0.0, 100.0, "1")],
        include_step_col=True,
    )
    borrow_delta = extract_service_trace_delta(
        base_csv,
        cand_csv,
        target_op_pattern="target_kernel_b",
        candidate_hit_receipt=borrow_path,
        candidate_kernel_id="target_kernel_b",
        candidate_artifact_sha256=sha_a,
        expected_run_id="r21-borrow-run",
    )
    assert borrow_delta.service_execution_attributed is False

    # 2. Partially unattributed dispatch slice veto: 1 hit with sha_b + 1 runtime_exec hit with NO SHA -> FAIL CLOSED!
    partial_path = tmp_path / "partial_unattributed.json"
    partial_tracker = KernelHitTracker(
        register_atexit=False,
        run_id="r21-partial-run",
        worker_rank=0,
        worker_incarnation="pid:1002",
    )
    partial_tracker.record(
        "target_kernel_b",
        shape=(128, 2048),
        backend="direct_elf",
        phase="runtime_exec",
        entry="target_entry_b",
        bucket=64,
        loaded_artifact_sha256=sha_b,
    )
    partial_tracker.record(
        "target_kernel_b",
        shape=(128, 2048),
        backend="direct_elf",
        phase="runtime_exec",
        entry="target_entry_b",
        bucket=64,
        loaded_artifact_sha256=None,
    )
    partial_tracker.write_receipt(partial_path)
    partial_check = verify_hit_receipt(
        partial_path,
        required_kernels=("target_kernel_b",),
        expected_run_id="r21-partial-run",
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert partial_check.passed is False
    assert partial_check.error is not None and "unattributed runtime dispatches" in partial_check.error

    # 3. Legitimate multi-image worker across 2 ranks: kernel_a uses sha_a, target kernel_b uses sha_b -> PASS!
    multi_dir = tmp_path / "multi_image_hits"
    multi_dir.mkdir()
    for rank in (0, 1):
        tr = KernelHitTracker(
            register_atexit=False,
            run_id="r21-multi-run",
            worker_rank=rank,
            worker_incarnation=f"worker-r{rank}-inc1",
        )
        tr.record(
            "other_kernel_a",
            shape=(64, 1024),
            backend="direct_elf",
            phase="runtime_exec",
            entry="other_entry_a",
            bucket=64,
            loaded_artifact_sha256=sha_a,
        )
        tr.record(
            "target_kernel_b",
            shape=(128, 2048),
            backend="direct_elf",
            phase="runtime_exec",
            entry="target_entry_b",
            bucket=64,
            loaded_artifact_sha256=sha_b,
        )
        tr.write_receipt(multi_dir)

    multi_check = verify_hit_receipt(
        multi_dir,
        required_kernels=("target_kernel_b",),
        expected_run_id="r21-multi-run",
        expected_ranks=(0, 1),
        expected_entry="target_entry_b",
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert multi_check.passed is True, multi_check.error
    assert multi_check.per_kernel_loaded_sha256s["target_kernel_b"] == (sha_b,)
    assert multi_check.observed_loaded_sha256s == (sha_b,)
    assert multi_check.per_rank_kernel_loaded_sha256s[0]["target_kernel_b"] == (sha_b,)
    assert multi_check.per_rank_kernel_loaded_sha256s[1]["target_kernel_b"] == (sha_b,)
    assert any(
        da.kernel_id == "target_kernel_b"
        and da.physical_entry == "target_entry_b"
        and da.rank == 1
        and da.worker_incarnation == "worker-r1-inc1"
        and da.bucket == 64
        and da.loaded_artifact_sha256s == (sha_b,)
        for da in multi_check.dispatch_attributions
    )
    assert any(
        da.kernel_id == "other_kernel_a"
        and da.physical_entry == "other_entry_a"
        and da.rank == 0
        and da.loaded_artifact_sha256s == (sha_a,)
        for da in multi_check.dispatch_attributions
    )

    multi_delta = extract_service_trace_delta(
        base_csv,
        cand_csv,
        target_op_pattern="target_kernel_b",
        candidate_hit_receipt=multi_dir,
        candidate_kernel_id="target_kernel_b",
        candidate_artifact_sha256=sha_b,
        expected_run_id="r21-multi-run",
        expected_ranks=(0, 1),
    )
    assert multi_delta.service_execution_attributed is True
    assert multi_delta.candidate_artifact_sha256 == sha_b

    unit_b: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "target_kernel_b",
        "region": "residual_hc_norm",
        "backend": "direct_elf",
        "build_purpose": "release",
        "artifact_sha256": sha_b,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {"pairs": _balanced_pairs(300.0, 100.0, 4)},
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }
    multi_v = evaluate_universal_bench(unit_b, service_trace_delta=multi_delta, require_service_trace=True)
    assert multi_v.promotion_verdict is PromotionVerdict.PASS
    assert multi_v.service_trace_verified is True


def test_r22_evaluate_universal_bench_hard_cut_missing_purpose() -> None:
    """R22: Missing, empty, invalid, or diagnostic build_purpose MUST fail closed as non-release."""
    base_doc: dict[str, object] = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "r22_target_op",
        "region": "residual_hc_norm",
        "backend": "direct_elf",
        "artifact_sha256": SOURCE,
        "cold_l2": True,
        "achieved_cold_l2": True,
        "timing": {"pairs": _balanced_pairs(300.0, 100.0, 4)},
        "parity": _verified_parity(),
        "graph_replay": _verified_replay(),
    }
    # Missing build_purpose -> FAIL (never eligible for release!)
    missing_v = evaluate_universal_bench(base_doc)
    assert missing_v.promotion_verdict is PromotionVerdict.FAIL
    assert any("build_purpose" in r for r in missing_v.promotion_reasons)

    # Empty / whitespace / None / unknown / diagnostic -> ALL FAIL
    for bad_val in ("", "   ", None, "unknown", "debug_trace", "pipe_drop", "sanitizer", "cycle_trace"):
        bad_v = evaluate_universal_bench({**base_doc, "build_purpose": bad_val})
        assert bad_v.promotion_verdict is PromotionVerdict.FAIL, f"expected FAIL for build_purpose={bad_val!r}"

    # Unrecognized build_purpose string fails closed with ValueError
    with pytest.raises(ValueError, match="BuildPurpose"):
        evaluate_universal_bench({**base_doc, "build_purpose": "prod"})

    # Explicit release -> PASS
    ok_v = evaluate_universal_bench({**base_doc, "build_purpose": "release"})
    assert ok_v.promotion_verdict is PromotionVerdict.PASS


@pytest.mark.tier0
def test_r2_08_exact_hit_reconciliation_and_per_rank_entry_veto(tmp_path: Path) -> None:
    """R2-08: Exact runtime_exec_hits == attributed + unattributed reconciliation & per-rank expected_entry enforcement."""
    import json

    from mindie_agent.kernel.target_kit.overlay_stacker import (
        HIT_RECEIPT_SCHEMA,
        KernelHitTracker,
        verify_hit_receipt,
    )

    sha_b = "b" * 64

    # 1. Exact Codex repro: kernel claims runtime_exec_hits=10 with ONLY 1 attributed dispatch slice and 0 unattributed!
    partial_slices_path = tmp_path / "r2_08_partial_slices.json"
    partial_slices_path.write_text(
        json.dumps(
            {
                "schema": HIT_RECEIPT_SCHEMA,
                "run_id": "r2-08-repro",
                "worker_rank": 0,
                "worker_incarnation": "wk-r0-inc1",
                "pid": 2001,
                "loaded_artifact_sha256": sha_b,
                "loaded_artifact_sha256s": [sha_b],
                "kernels": {
                    "target_kernel": {
                        "hits": 10,
                        "runtime_exec_hits": 10,
                        "graph_capture_hits": 0,
                        "unattributed_runtime_exec_hits": 0,
                        "backends": ["direct_elf"],
                        "entries": ["target_entry"],
                        "loaded_artifact_sha256": sha_b,
                        "loaded_artifact_sha256s": [sha_b],
                        "buckets": [64],
                        "dispatch_slices": [
                            {
                                "entry": "target_entry",
                                "bucket": 64,
                                "loaded_artifact_sha256": sha_b,
                                "hits": 1,
                                "runtime_exec_hits": 1,
                                "attributed_runtime_exec_hits": 1,
                                "unattributed_runtime_exec_hits": 0,
                                "graph_capture_hits": 0,
                            },
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    chk_partial = verify_hit_receipt(
        partial_slices_path,
        required_kernels=("target_kernel",),
        expected_run_id="r2-08-repro",
        expected_ranks=(0,),
        expected_entry="target_entry",
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert chk_partial.passed is False
    assert chk_partial.error is not None and "reconciliation" in chk_partial.error

    # 2. Missing dispatch_slices with aggregate SHA and runtime_exec_hits > 0 MUST fail closed!
    no_slices_path = tmp_path / "r2_08_missing_slices.json"
    no_slices_path.write_text(
        json.dumps(
            {
                "schema": HIT_RECEIPT_SCHEMA,
                "run_id": "r2-08-noslice",
                "worker_rank": 0,
                "worker_incarnation": "wk-r0-inc1",
                "pid": 2002,
                "kernels": {
                    "target_kernel": {
                        "hits": 5,
                        "runtime_exec_hits": 5,
                        "graph_capture_hits": 0,
                        "unattributed_runtime_exec_hits": 0,
                        "backends": ["direct_elf"],
                        "entries": ["target_entry"],
                        "loaded_artifact_sha256s": [sha_b],
                        "buckets": [64],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    chk_noslice = verify_hit_receipt(
        no_slices_path,
        required_kernels=("target_kernel",),
        expected_run_id="r2-08-noslice",
        expected_ranks=(0,),
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert chk_noslice.passed is False
    assert chk_noslice.error is not None and "dispatch_slices" in chk_noslice.error

    # 3. Mismatched total hits != runtime_exec_hits + graph_capture_hits MUST fail closed!
    bad_sum_path = tmp_path / "r2_08_bad_sum.json"
    bad_sum_path.write_text(
        json.dumps(
            {
                "schema": HIT_RECEIPT_SCHEMA,
                "run_id": "r2-08-badsum",
                "worker_rank": 0,
                "worker_incarnation": "wk-r0-inc1",
                "pid": 2003,
                "kernels": {
                    "target_kernel": {
                        "hits": 8,
                        "runtime_exec_hits": 5,
                        "graph_capture_hits": 1,
                        "attributed_runtime_exec_hits": 5,
                        "unattributed_runtime_exec_hits": 0,
                        "loaded_artifact_sha256s": [sha_b],
                        "entries": ["target_entry"],
                        "dispatch_slices": [
                            {
                                "entry": "target_entry",
                                "bucket": 64,
                                "loaded_artifact_sha256": sha_b,
                                "hits": 6,
                                "runtime_exec_hits": 5,
                                "attributed_runtime_exec_hits": 5,
                                "unattributed_runtime_exec_hits": 0,
                                "graph_capture_hits": 1,
                            },
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    chk_badsum = verify_hit_receipt(
        bad_sum_path,
        required_kernels=("target_kernel",),
        expected_run_id="r2-08-badsum",
        expected_ranks=(0,),
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert chk_badsum.passed is False
    assert chk_badsum.error is not None and "reconciliation" in chk_badsum.error

    # 4. Per-rank expected_entry enforcement: rank 0 has target_entry, rank 1 has other_entry -> MUST FAIL CLOSED!
    cross_rank_dir = tmp_path / "r2_08_cross_rank_entry"
    cross_rank_dir.mkdir()
    tr0 = KernelHitTracker(register_atexit=False, run_id="r2-08-rank", worker_rank=0, worker_incarnation="wk-0")
    tr0.record(
        "target_kernel",
        shape=(64, 128),
        backend="direct_elf",
        phase="runtime_exec",
        entry="target_entry",
        bucket=64,
        loaded_artifact_sha256=sha_b,
    )
    tr0.write_receipt(cross_rank_dir)

    tr1 = KernelHitTracker(register_atexit=False, run_id="r2-08-rank", worker_rank=1, worker_incarnation="wk-1")
    tr1.record(
        "target_kernel",
        shape=(64, 128),
        backend="direct_elf",
        phase="runtime_exec",
        entry="other_entry_only",
        bucket=64,
        loaded_artifact_sha256=sha_b,
    )
    tr1.write_receipt(cross_rank_dir)

    chk_cross = verify_hit_receipt(
        cross_rank_dir,
        required_kernels=("target_kernel",),
        expected_run_id="r2-08-rank",
        expected_ranks=(0, 1),
        expected_entry="target_entry",
        expected_loaded_sha256=sha_b,
        require_loaded_sha256=True,
    )
    assert chk_cross.passed is False
    assert chk_cross.error is not None and "rank 1" in chk_cross.error and "target_entry" in chk_cross.error


@pytest.mark.tier0
def test_r2_09_build_artifact_default_purpose_unknown_and_ineligible() -> None:
    """R2-09: BuildArtifact omitting purpose defaults to BuildPurpose.UNKNOWN and is NEVER release-eligible."""
    from mindie_agent.contracts.codec import CodecError
    from mindie_agent.contracts.kernel import (
        KERNEL_CODEC,
        BuildArtifact,
        BuildMode,
        BuildPurpose,
        validate_build_purpose_and_defines,
    )

    from .records import ABI, elf

    art_default = BuildArtifact(digest(b"bk-default"), digest(elf(11)), ("probe",), ABI, BuildMode.RELEASE)
    assert art_default.purpose is BuildPurpose.UNKNOWN
    assert art_default.is_release_eligible is False

    # Wire JSON with explicit 'unknown' purpose round-trips as BuildPurpose.UNKNOWN (ineligible!).
    decoded_unknown = KERNEL_CODEC.loads(KERNEL_CODEC.dumps(art_default), expect=BuildArtifact)
    assert decoded_unknown.purpose is BuildPurpose.UNKNOWN
    assert decoded_unknown.is_release_eligible is False

    # Truncated/legacy wire JSON omitting 'purpose' fails closed under strict IRCodec schema validation.
    encoded_legacy = json.loads(KERNEL_CODEC.dumps(art_default))
    encoded_legacy.pop("purpose", None)
    with pytest.raises(CodecError, match="record_fields"):
        KERNEL_CODEC.loads(json.dumps(encoded_legacy).encode("utf-8"), expect=BuildArtifact)

    # Build requests must never admit BuildPurpose.UNKNOWN.
    with pytest.raises(ValueError, match="UNKNOWN"):
        validate_build_purpose_and_defines(BuildPurpose.UNKNOWN, ())

    # Only explicit BuildPurpose.RELEASE + BuildMode.RELEASE is release-eligible!
    art_release = BuildArtifact(
        digest(b"bk-release"),
        digest(elf(11)),
        ("probe",),
        ABI,
        BuildMode.RELEASE,
        purpose=BuildPurpose.RELEASE,
    )
    assert art_release.purpose is BuildPurpose.RELEASE
    assert art_release.is_release_eligible is True
