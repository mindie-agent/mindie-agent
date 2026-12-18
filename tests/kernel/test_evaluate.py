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
    evaluate_silicon_decoupled,
    evaluate_state,
    evaluate_timing,
    evaluate_universal_bench,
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

    # ACLGraph integration health: coverage drop, dropped buckets, or host-gap inflation past device savings -> FAIL.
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
    )
    rt = evaluate_universal_bench(harness_receipt.to_dict(), require_cold_l2=True)
    assert rt.promotion_verdict is PromotionVerdict.PASS and rt.speedup_x == pytest.approx(2.0)
