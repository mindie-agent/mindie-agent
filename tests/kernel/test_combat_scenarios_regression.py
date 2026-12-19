# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Permanent offline regression guards for the 10 real Ascend 950DT combat scenarios.

Every test below locks down a real failure mode encountered in live 8-die A5
campaigns (hybrid sparse/linear-attention + MoE + hyper-connection models) so
none of those regressions can ever silently return. Zero mocks, zero torch_npu
imports, 100% model-agnostic verification through the public CLI and APIs.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import (
    CoDesignKind,
    GateCode,
    PromotionVerdict,
    SiliconCeilingVerdict,
)
from mindie_agent.core.outcome import ExitCode
from mindie_agent.debugger.sanitize import parse_mssanitizer_output
from mindie_agent.kernel.compile_diagnostics import diagnose_compile_log
from mindie_agent.kernel.evaluate import evaluate_universal_bench
from mindie_agent.kernel.motif_generator import SUPPORTED_MOTIFS
from mindie_agent.kernel.target_kit.capture_replay import (
    analyze_routing_histogram,
    compare_logits_k3,
    evaluate_prefill_vs_decode_k3_kl,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    BenchBlockSample,
    UniversalBenchReceipt,
)
from mindie_agent.kernel.target_kit.distributed_bench import (
    build_collective_point,
    compare_pre_comm_quantization,
    decompose_comm_compute,
    fit_collective_alpha_beta,
)
from mindie_agent.kernel.target_kit.overlay_stacker import (
    KernelHitTracker,
    OverlayLayerSpec,
    build_symlink_overlay,
    verify_hit_receipt,
)
from mindie_agent.kernel.target_kit.stateful_verify import verify_slot_addressing_64bit
from mindie_agent.kernel.target_kit.stride_diagnostic import (
    StrideBenchmarkInputs,
    run_three_way_stride_diagnostic,
)


def _write_hybrid_mxfp_config(model_dir: Path) -> Path:
    """Write a clean hybrid GDN + sparse-attention + 256E-MoE MXFP config."""
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "max_position_embeddings": 262144,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "index_n_heads": 4,
        "index_head_dim": 128,
        "index_topk": 2048,
        "torch_dtype": "bfloat16",
    }
    cfg_path = model_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    qdesc: dict[str, str] = {
        "model_quant_type": "W4A8_MXFP",
        "kv_cache_type": "C8",
        "fa_quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
    }
    for layer in range(40):
        qdesc[f"model.layers.{layer}.mlp.experts.0.gate_proj.weight"] = "W4A8_MXFP"
        qdesc[f"model.layers.{layer}.mlp.experts.0.up_proj.weight"] = "W4A8_MXFP"
        qdesc[f"model.layers.{layer}.mlp.experts.0.down_proj.weight"] = "W4A8_MXFP"
        qdesc[f"model.layers.{layer}.mlp.shared_expert.gate_proj.weight"] = "W8A8_MXFP8"
        qdesc[f"model.layers.{layer}.mlp.shared_expert.up_proj.weight"] = "W8A8_MXFP8"
        qdesc[f"model.layers.{layer}.mlp.shared_expert.down_proj.weight"] = "W8A8_MXFP8"
    (model_dir / "quant_model_description.json").write_text(json.dumps(qdesc, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def _write_realistic_decode_trace(trace_path: Path) -> Path:
    """Write a realistic Ascend 950DT kernel_details.csv reflecting real decode shares & CANN pipe quirks."""
    headers = [
        "Name", "Type", "Duration(us)", "Start Time(us)",
        "cube_utilization(%)", "aic_mac_ratio", "aic_mte2_ratio", "aiv_vec_ratio", "aiv_mte2_ratio",
    ]
    rows = [
        # Notice CANN active-only cube_utilization=88.3% while true wall-time aic_mac_ratio=0.055!
        ("aclnnTextGatedResidual_TextGatedResidual_mix", "TextGatedResidual", 40.43, 90, 88.3, 0.055, 0.174, 0.223, 0.190),
        ("aclnnMoeInitRoutingV3_MoeInitRoutingV3", "MoeInitRoutingV3", 25.00, 43, 0.0, 0.0, 0.0, 0.224, 0.210),
        ("aclnnDynamicMxQuant_DynamicMxQuant", "DynamicMxQuant", 6.80, 138, 0.0, 0.0, 0.0, 0.180, 0.200),
        ("aclnnSwigluGroupQuant_SwigluGroupQuant", "SwigluGroupQuant", 6.90, 86, 0.0, 0.0, 0.0, 0.195, 0.170),
        ("aclnnGenericBlockSparseAttention", "GenericBlockSparseAttention", 225.23, 13, 62.0, 0.120, 0.686, 0.140, 0.510),
        ("aclnnGroupedMatmulV4_GroupedMatmul", "GroupedMatmul", 38.51, 86, 70.0, 0.080, 0.730, 0.050, 0.120),
        ("aclnnMatmul_MatMulV3", "MatMulV3", 29.39, 107, 81.0, 0.250, 0.780, 0.0, 0.0),
        ("aclnnRecurrentGatedDeltaRule", "RecurrentGatedDeltaRule", 44.64, 30, 0.0, 0.0, 0.0, 0.597, 0.666),
    ]
    with trace_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        t = 1000.0
        for name, op_type, dur, count, cu, mac, cmte2, vec, vmte2 in rows:
            for _ in range(count):
                writer.writerow([name, op_type, f"{dur:.3f}", f"{t:.3f}", cu, mac, cmte2, vec, vmte2])
                t += dur
    return trace_path


def test_combat_01_trace_driven_scaffold_catches_hc_and_glue_with_zero_ftl_gates(capsys, tmp_path: Path) -> None:
    """Scenario 1+10: Real decode_step.csv trace surfaces HC #1 & MoE glue #2 with zero < L* overlap gates."""
    model_dir = tmp_path / "hybrid_35b_mxfp"
    _write_hybrid_mxfp_config(model_dir)
    trace_csv = _write_realistic_decode_trace(tmp_path / "decode_step.csv")
    out_dir = tmp_path / "orders"

    rc = main([
        "kernel", "scaffold",
        "--model-config", str(model_dir),
        "--sku", "A5",
        "--phase", "decode",
        "--tokens", "64",
        "--context", "131072",
        "--trace", str(trace_csv),
        "--out", str(out_dir),
        "--json",
    ])
    assert rc == ExitCode.OK
    payload = json.loads(capsys.readouterr().out)["payload"]
    plan = json.loads(Path(payload["plan"]).read_text(encoding="utf-8"))

    # 1. Zero faster-than-light wall_limit < L* across all modeled tracks.
    for track in plan["tracks"]:
        assert track["pipeline"]["wall_limit_for_overlap_us"] >= track["l_star_us"] - 1e-6

    # 2. Honest critical-path ranking: dominant unmodeled HC surfaces #1 without
    #    demoting busy-but-heavy MoE/QSA kernels via (1 - peak_pipe_util); both
    #    unmodeled HC and MoE routing/quant glue surface with briefs & ranking.
    hotspots = plan["trace_tracks"]
    assert hotspots[0]["track_id"] == "residual_hc_norm"
    hotspot_ids = [item["track_id"] for item in hotspots]
    assert "moe_routing_quant_glue" in hotspot_ids
    assert hotspot_ids.index("moe") < hotspot_ids.index("moe_routing_quant_glue")
    assert plan["trace"]["step_wall_span_us"] >= plan["trace"]["kernel_union_us"] - 1e-6
    assert (out_dir / "tracks" / "residual_hc_norm_brief.md").is_file()
    assert (out_dir / "tracks" / "moe_routing_quant_glue_brief.md").is_file()
    assert (out_dir / "tracks" / "hotspot_ranking.md").is_file()

    # 3. No brief may demand overlap >= 35% on one-sided decode tracks or 'Revert to the baseline on any failed gate'.
    for brief_path in (out_dir / "tracks").glob("*_brief.md"):
        text = brief_path.read_text(encoding="utf-8")
        assert "Revert to the baseline on any failed gate" not in text
        assert "Phase 1" in text and "Phase 2" in text
    for track in plan["tracks"]:
        text = (out_dir / "tracks" / f"{track['region']}_brief.md").read_text(encoding="utf-8")
        if track["pipeline"]["overlap_waived"]:
            assert "waived" in text.lower()
        else:
            match_l = re.search(r"L\* ([0-9.]+) µs", text)
            match_w = re.search(r"wall time <= ([0-9.]+) µs", text)
            assert match_l is not None and match_w is not None
            assert float(match_w.group(1)) >= float(match_l.group(1)) - 1e-3


def test_combat_02_universal_bench_decouples_v7_hc_v6_triton_wave1_serial_and_splitk(capsys, tmp_path: Path) -> None:
    """Scenario 2+5: Universal bench promotes v7 3.29x HC & v6 3.14x Triton, rejects stubs/Wave-1 serial, allows validated Split-K."""
    # 0. P0-02 negative counterexample: self-certified bare stub MUST return UNCOLLECTED
    bare_stub = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "self_certified_stub",
        "backend": "direct_elf",
        "build_purpose": "release",
        "timing": {"baseline_us": 200.0, "candidate_us": 100.0},
        "parity": {"passed": True},
    }
    v_stub = evaluate_universal_bench(bare_stub)
    assert v_stub.promotion_verdict is PromotionVerdict.UNCOLLECTED

    # A. v7 HC (3.29x local @ 39% MFU, shared_lib) -> Promotion PASS, Silicon EVOLVE_HEADROOM
    hc_doc = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "prefill_hc_fused",
        "backend": "shared_lib",
        "build_purpose": "release",
        "region": "residual_hc_norm",
        "artifact_sha256": "b" * 64,
        "timing": {
            "baseline_us": 979.0,
            "candidate_us": 298.0,
            "order_effect_pct": 0.8,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "blocks": [
                {"order": "AB", "baseline_us": 978.0, "candidate_us": 298.0},
                {"order": "BA", "baseline_us": 980.0, "candidate_us": 298.0},
                {"order": "AB", "baseline_us": 979.0, "candidate_us": 297.5},
                {"order": "BA", "baseline_us": 979.0, "candidate_us": 298.5},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 1.1e-4,
            "cosine": 0.99999976,
            "max_abs": 0.008,
            "nonfinite": 0,
            "baseline_nonfinite": 0,
            "checked_outputs": 1,
        },
        "graph_replay": {
            "passed": True,
            "deterministic": True,
            "replays": 10,
            "nonfinite": 0,
            "eager_vs_graph_max_abs": 0.0,
            "eager_vs_graph_rel_l2": 0.0,
            "eager_vs_graph_cosine": 1.0,
        },
        "scorecard": {
            "l_star_us": 116.2,
            "projected_us": 135.0,
            "regime": "compute_bound",
            "cube_floor_us": 116.2,
            "hbm_floor_us": 45.0,
            "vector_floor_us": 0.0,
            "fixpipe_floor_us": 0.0,
            "measured_us": 298.0,
            "total_flops": 100_520_000_000,
            "compulsory_hbm_bytes": 171_630_000,
            "ridge_point_flops_per_byte": 212.4,
        },
    }
    hc_path = tmp_path / "v7_hc.json"
    hc_path.write_text(json.dumps(hc_doc), encoding="utf-8")
    assert main(["kernel", "verify", "--universal-bench", str(hc_path), "--json"]) == ExitCode.OK
    hc_res = json.loads(capsys.readouterr().out)["payload"]
    assert hc_res["promotion_verdict"] == PromotionVerdict.PASS.value
    assert hc_res["silicon_verdict"] == SiliconCeilingVerdict.EVOLVE_HEADROOM.value
    assert hc_res["et_exec_required"] is False

    # B. v6 k6-moe-glue (Triton 3.14x, 4->1 launches) emitted by UniversalBenchReceipt.to_dict() directly
    triton_receipt = UniversalBenchReceipt(
        schema="mindie-universal-bench/1",
        name="moe_unpermute_gate_add",
        passed=True,
        failure_reasons=(),
        blocks=6,
        replays_per_block=20,
        use_npu_graph=True,
        cold_l2=True,
        cold_l2_strategy="cold_ring+aclrtDeviceL2CacheFlush",
        baseline_cold_us=14.5,
        candidate_cold_us=4.6,
        speedup_cold_x=3.152,
        baseline_warm_us=12.0,
        candidate_warm_us=3.9,
        speedup_warm_x=3.077,
        baseline_median_us=14.5,
        candidate_median_us=4.6,
        speedup_x=3.152,
        ab_block_ratios=(3.14, 3.16, 3.15),
        ba_block_ratios=(3.13, 3.15, 3.17),
        order_effect_pct=0.32,
        block_timings=(
            BenchBlockSample(0, "AB", "cold_l2", 14.5, 4.6, 3.152),
            BenchBlockSample(1, "BA", "cold_l2", 14.5, 4.6, 3.152),
            BenchBlockSample(2, "AB", "cold_l2", 14.4, 4.6, 3.130),
            BenchBlockSample(3, "BA", "cold_l2", 14.6, 4.6, 3.174),
            BenchBlockSample(4, "AB", "cold_l2", 14.5, 4.6, 3.152),
            BenchBlockSample(5, "BA", "cold_l2", 14.5, 4.6, 3.152),
        ),
        l_star_us=2.1,
        compulsory_hbm_bytes=8_000_000,
        total_flops=0,
        achieved_hbm_gbps=1739.1,
        mbu=0.456,
        achieved_tflops=None,
        mfu=None,
        poison_check_passed=True,
        parity_checked=True,
        parity_passed=True,
        rel_l2=3.2e-3,
        cosine=0.999995,
        max_abs=0.015,
        nan_or_inf_count=0,
        graph_replay_checked=True,
        graph_replay_deterministic=True,
        eager_vs_graph_max_abs=0.0,
        device_name="Ascend950DT_9582",
        backend="triton",
        region="moe_routing_quant_glue",
        achieved_cold_l2=True,
        graph_replay_passed=True,
        eager_vs_graph_rel_l2=0.0,
        eager_vs_graph_cosine=1.0,
        kernel_identity="triton:moe_unpermute_gate_add@" + "c" * 16,
        checked_outputs=1,
        graph_replay_checks=10,
        build_purpose="release",
    )
    v_triton = evaluate_universal_bench(triton_receipt.to_dict())
    assert v_triton.promotion_verdict is PromotionVerdict.PASS
    assert v_triton.et_exec_required is False

    # C. Wave-1 7-barrier serial MoE (0.57x slower than stock) -> FAIL both tiers
    serial_doc = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "wave1_moe_serial",
        "backend": "direct_elf",
        "build_purpose": "release",
        "artifact_sha256": "d" * 64,
        "timing": {
            "baseline_us": 1750.0,
            "candidate_us": 3050.0,
            "order_effect_pct": 1.0,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "blocks": [
                {"order": "AB", "baseline_us": 1750.0, "candidate_us": 3050.0},
                {"order": "BA", "baseline_us": 1750.0, "candidate_us": 3050.0},
                {"order": "AB", "baseline_us": 1750.0, "candidate_us": 3050.0},
                {"order": "BA", "baseline_us": 1750.0, "candidate_us": 3050.0},
            ],
        },
        "parity": {"passed": True, "relative_l2": 1e-4, "cosine": 0.999999, "max_abs": 0.001, "nonfinite": 0, "baseline_nonfinite": 0, "checked_outputs": 1},
        "graph_replay": {"passed": True, "deterministic": True, "replays": 10, "nonfinite": 0, "eager_vs_graph_max_abs": 0.0, "eager_vs_graph_rel_l2": 0.0, "eager_vs_graph_cosine": 1.0},
        "overlap": {
            "stage_timings_us": [
                {"name": "router_sort", "stage_us": 1085.5},
                {"name": "gmm", "stage_us": 1967.5},
            ],
            "global_barrier_count": 7,
            "total_measured_us": 3050.0,
        },
    }
    v_serial = evaluate_universal_bench(serial_doc)
    assert v_serial.promotion_verdict is PromotionVerdict.FAIL
    assert v_serial.silicon_verdict is SiliconCeilingVerdict.FAIL

    # D. Controlled Split-K exception (explicit partial_stage + reduce_stage, <= 5% HBM handoff)
    splitk_doc = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "hc_splitk_fused",
        "backend": "direct_elf",
        "build_purpose": "release",
        "artifact_sha256": "e" * 64,
        "timing": {
            "baseline_us": 46.2,
            "candidate_us": 24.0,
            "order_effect_pct": 0.5,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "blocks": [
                {"order": "AB", "baseline_us": 46.2, "candidate_us": 24.0},
                {"order": "BA", "baseline_us": 46.2, "candidate_us": 24.0},
                {"order": "AB", "baseline_us": 46.2, "candidate_us": 24.0},
                {"order": "BA", "baseline_us": 46.2, "candidate_us": 24.0},
            ],
        },
        "parity": {"passed": True, "relative_l2": 1e-4, "cosine": 0.999999, "max_abs": 0.002, "nonfinite": 0, "baseline_nonfinite": 0, "checked_outputs": 1},
        "graph_replay": {"passed": True, "deterministic": True, "replays": 10, "nonfinite": 0, "eager_vs_graph_max_abs": 0.0, "eager_vs_graph_rel_l2": 0.0, "eager_vs_graph_cosine": 1.0},
        "overlap": {
            "stage_timings_us": [
                {"name": "gemm_splitk_partial", "stage_us": 20.0},
                {"name": "gemm_splitk_reduce", "stage_us": 4.0},
            ],
            "global_barrier_count": 1,
            "total_measured_us": 24.0,
            "split_k_reduction": True,
            "split_k_partial_stage": "gemm_splitk_partial",
            "split_k_reduce_stage": "gemm_splitk_reduce",
            "handoff_bytes": 262_144,
            "stage_hbm_bytes": 16_777_216,
        },
    }
    v_splitk = evaluate_universal_bench(splitk_doc)
    assert v_splitk.promotion_verdict is PromotionVerdict.PASS
    assert v_splitk.overlap is not None and v_splitk.overlap.split_k_exception_used is True


def test_combat_03_interleaved_131072_kv_stride_triggers_codesign_order() -> None:
    """Scenario 3: Exact Ascend 950DT [4096, 2, 128, 256] BF16 8.01x stride cliff emits CoDesignOrder."""
    diag = run_three_way_stride_diagnostic(
        StrideBenchmarkInputs(
            region="qsa_kv_131072",
            real_stride_us=370.18,
            contiguous_us=46.22,
            l_star_us=35.19,
        )
    )
    assert diag.code is GateCode.STRIDE_LAYOUT
    assert diag.layout_penalty_x > 8.0
    assert diag.codesign_order is not None
    assert diag.codesign_order.kind is CoDesignKind.FRAMEWORK_LAYOUT


def test_combat_04_compile_diagnostics_and_biu_gate_catch_real_issues(tmp_path: Path) -> None:
    """Scenario 4: Offline compile-log diagnostics & Direct-ELF BIU evaluator catch real A5 issues."""
    from mindie_agent.contracts.kernel import BiuStart, Lane, Verdict
    from mindie_agent.kernel.evaluate import evaluate_biu

    comp = diagnose_compile_log(
        "/work/gdn.asc:18:5: error: unknown type name 'CastTrait'\n"
        "/work/gdn.asc:31:27: error: reinterpret_cast from '__gm__ uint8_t *' to 'const uint16_t *' is not allowed\n"
    )
    assert comp.status == "diagnosed" and comp.error_count == 2 and comp.diagnostic_only is True
    assert {f.code for f in comp.findings} == {
        "A5_REGBASE_MISSING_MICROAPI_NAMESPACE",
        "A5_ADDRESS_SPACE_CAST_MISMATCH",
    }

    # Real CANN 9.3 BiuInstrStatus schema via kernel.evaluate.evaluate_biu
    db_path = tmp_path / "biu_perf.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE BiuInstrStatus ("
        "group_id INTEGER, core_type TEXT, block_id INTEGER, instruction TEXT, "
        "timestamp INTEGER, duration INTEGER, checkpoint_info INTEGER)"
    )
    conn.executemany(
        "INSERT INTO BiuInstrStatus VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (0, "aic", 0, "MTE2", 1000, 4000, 0),
            (0, "aic", 0, "CUBE", 1200, 400, 0),
            (0, "aic", 0, "FIXP", 5000, 2000, 0),
        ],
    )
    conn.commit()
    conn.close()
    lane = Lane(0, "aic")
    biu = evaluate_biu(
        db_path,
        (BiuStart(lane, 0, "MTE2", 1000), BiuStart(lane, 0, "CUBE", 1200), BiuStart(lane, 0, "FIXP", 5000)),
        expected_lanes=(lane,),
        hwts_frequency_mhz=1000.0,
        window_ns=(0, 10000),
    )
    assert biu.verdict is Verdict.ATTRIBUTION_UNKNOWN
    assert biu.reason == "misaligned_block_pipe_or_checkpoint"


def test_combat_05_mssanitizer_blocks_silent_rc0_42_oob_and_zero_hits() -> None:
    """Scenario 5: CANN 9.3.0 default rc=0 with OOB/race errors or 0 verified hits is strictly rejected."""
    # Exact qsa trap: exit_code=0 yet raw log has illegal write + pc current 0xb4
    oob_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel qsa_sparse_kernel\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in qsa_sparse_kernel\n"
        "======    code in pc current 0xb4 (serialNo:13)\n"
        "[mssanitizer] Sanitizer finished on kernel qsa_sparse_kernel. See all detected errors above.\n"
    )
    rep_oob = parse_mssanitizer_output(oob_log, tool="memcheck", target_kernel="qsa_sparse_kernel", exit_code=0)
    assert rep_oob.passed is False
    assert "silent_rc0_hazard_detected" in rep_oob.failure_reasons
    assert rep_oob.findings[0].pc_hex == "0xb4"

    # Silent bypass: exit_code=0 with 0 kernel hits
    rep_zero = parse_mssanitizer_output("all done\n", tool="memcheck", target_kernel="qsa_sparse_kernel", exit_code=0)
    assert rep_zero.passed is False
    assert "zero_or_insufficient_kernel_hits" in rep_zero.failure_reasons


def test_combat_06_moe_concentrated_routing_and_k3_kl_catch_scale_drift() -> None:
    """Scenario 6+7: Zipf routing flags 3x HBM overestimation; k3 KL catches 1.25x scale bug when cosine=1.0."""
    # Concentrated top-8/256 routing (~32 hot experts vs ~251 uniform expected)
    concentrated = [[(t + k) % 32 for k in range(8)] for t in range(128)]
    hist = analyze_routing_histogram(concentrated, num_experts=256)
    assert hist.routing_regime == "highly_concentrated"
    assert hist.active_experts == 32
    assert hist.hbm_traffic_warning is not None and "overestimates" in hist.hbm_traffic_warning

    # Scale bug (1.25x logits): cosine == 1.0 and top1 == 1.0, yet k3 KL catches it instantly!
    base_logits = [[3.0, 1.0, -0.5, -2.0], [0.2, 2.5, -1.0, 0.0]]
    scaled_logits = [[v * 1.25 for v in row] for row in base_logits]
    k3 = compare_logits_k3(base_logits, scaled_logits, k3_kl_tol=1e-2)
    assert k3.cosine == pytest.approx(1.0, abs=1e-6)
    assert k3.top1_agreement == pytest.approx(1.0)
    assert k3.passed is False and k3.k3_kl_mean > 0.01

    # Clean small BF16-level rounding passes Prefill-vs-Decode self-consistent k3 KL
    near_logits = [[v + 0.002 for v in row] for row in base_logits]
    pvd = evaluate_prefill_vs_decode_k3_kl([base_logits], [near_logits], k3_kl_tol=1e-3)
    assert pvd.passed is True


def test_combat_07_multi_layer_overlay_composition_conflict_and_hit_receipt(tmp_path: Path) -> None:
    """Scenario 8a: Compound multi-kernel overlays compose cleanly, reject file conflicts, and catch silent bypass."""
    base_pkg = tmp_path / "vllm_ascend"
    (base_pkg / "attn").mkdir(parents=True)
    (base_pkg / "moe").mkdir(parents=True)
    (base_pkg / "__init__.py").write_text("", encoding="utf-8")
    (base_pkg / "attn" / "qsa.py").write_text("IMPL = 'stock'\n", encoding="utf-8")
    (base_pkg / "moe" / "glue.py").write_text("IMPL = 'stock'\n", encoding="utf-8")

    p_qsa = tmp_path / "qsa_pack4.py"
    p_qsa.write_text("IMPL = 'pack4'\n", encoding="utf-8")
    p_moe = tmp_path / "moe_k6.py"
    p_moe.write_text("IMPL = 'k6_triton'\n", encoding="utf-8")
    p_qsa2 = tmp_path / "qsa_conflict.py"
    p_qsa2.write_text("IMPL = 'conflict'\n", encoding="utf-8")

    # Compose two orthogonal tracks cleanly
    comp = build_symlink_overlay(
        base_pkg,
        (
            OverlayLayerSpec("qsa_pack4", "vllm_ascend", base_pkg, {"attn/qsa.py": p_qsa}),
            OverlayLayerSpec("k6_moe", "vllm_ascend", base_pkg, {"moe/glue.py": p_moe}),
        ),
        tmp_path / "composed_overlay",
    )
    assert comp.layers == ("qsa_pack4", "k6_moe")

    # Conflicting patches on the same file fail loudly naming both layers
    with pytest.raises(ValueError, match="qsa_pack4.*qsa_v2|qsa_v2.*qsa_pack4"):
        build_symlink_overlay(
            base_pkg,
            (
                OverlayLayerSpec("qsa_pack4", "vllm_ascend", base_pkg, {"attn/qsa.py": p_qsa}),
                OverlayLayerSpec("qsa_v2", "vllm_ascend", base_pkg, {"attn/qsa.py": p_qsa2}),
            ),
            tmp_path / "conflict_overlay",
        )

    # Hit receipt catches BOTH capture-only bypass (P1-22) and missing stacked kernel!
    receipt_cap_path = tmp_path / "hits_cap.json"
    tracker_cap = KernelHitTracker(register_atexit=False)
    tracker_cap.record("qsa_pack4", shape=(64, 128, 256), backend="shared_lib", in_graph_capture=True)
    tracker_cap.write_receipt(receipt_cap_path)
    check_cap = verify_hit_receipt(receipt_cap_path, ("qsa_pack4",))
    assert check_cap.passed is False and check_cap.missing_kernels == ("qsa_pack4",)

    receipt_path = tmp_path / "hits.json"
    tracker = KernelHitTracker(register_atexit=False)
    tracker.record("qsa_pack4", shape=(64, 128, 256), backend="shared_lib", phase="runtime_exec")
    tracker.write_receipt(receipt_path)
    check = verify_hit_receipt(receipt_path, ("qsa_pack4", "k6_moe"))
    assert check.passed is False and check.missing_kernels == ("k6_moe",)


def test_combat_08_ep_allgather_explosion_and_prequant_decomposition() -> None:
    """Scenario 9: Real 2-die Ascend 950DT HCCL numbers fit alpha~47us, 1.93x prequant, and AllGather row explosion."""
    from mindie_agent.kernel.target_kit.distributed_bench import collective_payload_bytes_per_rank

    bf16_pts = (
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 32, 2048, "bf16"), dtype="bf16", worst_rank_us=58.0, mean_rank_us=57.8),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 128, 2048, "bf16"), dtype="bf16", worst_rank_us=59.5, mean_rank_us=59.3),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 512, 2048, "bf16"), dtype="bf16", worst_rank_us=68.0, mean_rank_us=67.8),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 4608, 2048, "bf16"), dtype="bf16", worst_rank_us=415.31, mean_rank_us=414.9),
    )
    int8_pts = (
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 32, 2048, "int8"), dtype="int8", worst_rank_us=58.5, mean_rank_us=58.2),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 128, 2048, "int8"), dtype="int8", worst_rank_us=59.0, mean_rank_us=58.8),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 512, 2048, "int8"), dtype="int8", worst_rank_us=64.0, mean_rank_us=63.8),
        build_collective_point(op="allgather", world_size=2, payload_bytes_per_rank=collective_payload_bytes_per_rank("allgather", 2, 4608, 2048, "int8"), dtype="int8", worst_rank_us=215.51, mean_rank_us=215.0),
    )
    fit = fit_collective_alpha_beta(bf16_pts)
    assert 35.0 <= fit.fixed_launch_us <= 65.0
    assert fit.effective_busbw_gbps > 40.0 and fit.r_squared > 0.98

    preq = compare_pre_comm_quantization((bf16_pts[-1], int8_pts[-1]))
    assert preq and preq[0].speedup_x > 1.85

    decomp = decompose_comm_compute(
        world_size=2,
        rows_per_rank=4608,
        hidden_dim=2048,
        isolated_comm_us=415.31,
        isolated_compute_us=50.91,
        overlapped_us=415.97,
        collective_op="allgather",
    )
    assert decomp.diagnosis == "ALLGATHER_ROW_AMPLIFICATION_TRY_PREQUANT_OR_ALLTOALL"
    assert decomp.overlap_ratio > 0.95


def test_combat_09_gdn_64bit_high_slot_and_all_4_motifs_generate_cleanly(capsys, tmp_path: Path) -> None:
    """Scenario 6b+8b: Exact [4089, 32, 128, 128] BF16 GDN pool flags >2^31B & rejects slot 4089; all 4 motifs init cleanly."""
    slot_bytes = 32 * 128 * 128 * 2  # 1 MiB per slot
    alloc_bytes = 4089 * slot_bytes  # 4,287,627,264 B
    checks = verify_slot_addressing_64bit(
        (3, 2047, 2048, 4088, 4089),
        stride_bytes=slot_bytes,
        payload_bytes=slot_bytes,
        allocation_bytes=alloc_bytes,
        element_bytes=2,
    )
    assert checks[2].slot == 2048 and checks[2].crosses_int32_bytes is True and checks[2].in_bounds is True
    assert checks[3].slot == 4088 and checks[3].in_bounds is True
    assert checks[4].slot == 4089 and checks[4].in_bounds is False

    for motif in SUPPORTED_MOTIFS:
        out_dir = tmp_path / f"m_{motif}"
        rc = main(["kernel", "init", "--motif", motif, "--sku", "A5", "--out", str(out_dir), "--json"])
        assert rc == ExitCode.OK
        out = json.loads(capsys.readouterr().out)["payload"]
        assert out["motif"] == motif


def test_combat_10_astra_p0_and_p1_negative_counterexamples(tmp_path: Path) -> None:
    """Permanent negative guards for every Astra review P0/P1 evidence-integrity loophole."""
    from mindie_agent.contracts.kernel import LinearityPoint, StageTiming, Verdict
    from mindie_agent.debugger.exception_dump import extract_fault_pcs
    from mindie_agent.debugger.sanitize import parse_direct_elf_sanitizer_log
    from mindie_agent.kernel.evaluate import evaluate_linearity, evaluate_overlap

    # 1. P0-01: overlay inside base_package is rejected (cannot destroy deployment)
    base_pkg = tmp_path / "site_pkg"
    (base_pkg / "attention").mkdir(parents=True)
    (base_pkg / "__init__.py").write_text("", encoding="utf-8")
    patch_file = tmp_path / "p.py"
    patch_file.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap|inside|enclose"):
        build_symlink_overlay(
            base_pkg,
            (OverlayLayerSpec("l1", "site_pkg", tmp_path, {"attention/k.py": patch_file}),),
            base_pkg / "attention",
            force=True,
        )

    # 2. P0-11: min_expected_hits=0, unfinished sanitizer launches, and bundle hazard-dominates-summary
    with pytest.raises(ValueError, match="min_expected_hits"):
        parse_mssanitizer_output("clean\n", tool="memcheck", exit_code=0, min_expected_hits=0)

    unfinished_log = (
        "[mssanitizer] Start memcheck sanitizer on kernel k_target\n"
        "[mssanitizer] Sanitizer finished on kernel k_target.\n"
        "[mssanitizer] Start memcheck sanitizer on kernel k_target\n"
    )
    rep_unfin = parse_mssanitizer_output(unfinished_log, tool="memcheck", target_kernel="k_target", exit_code=0)
    assert rep_unfin.passed is False and "unfinished_target_kernel_launches" in rep_unfin.failure_reasons

    bundle_oob_log = (
        "direct-elf kernel=k_target calls=1\n"
        "[mssanitizer] Start memcheck sanitizer on kernel k_target\n"
        "====== ERROR: illegal write of size 256\n"
        "======    at 0x1201a5a00200 on GM in k_target\n"
        "======    code in pc current 0xb4 (serialNo:13)\n"
        "[mssanitizer] Sanitizer finished on kernel k_target. No error detected.\n"
    )
    bundle_san = parse_direct_elf_sanitizer_log(bundle_oob_log, "k_target", 1, 0, tool="memcheck")
    assert bundle_san.verdict is Verdict.FAIL and bundle_san.errors is not None and bundle_san.errors >= 1

    # 3. P1-18: GM address is NEVER mistaken for a PC while pc current 0xb4 is preserved
    pcs = extract_fault_pcs(bundle_oob_log)
    assert [p.pc_hex for p in pcs] == ["0xb4"]

    # 4. P1-11: Diagonal 2D linearity grid (0 neighbor comparisons) MUST FAIL
    diag_gate = evaluate_linearity(
        (
            LinearityPoint(1024, 32, 10.0, 20.0, 5.0),
            LinearityPoint(2048, 64, 20.0, 40.0, 10.0),
        )
    )
    assert diag_gate.code is not GateCode.PASS and diag_gate.worst_neighbor_ratio == 0.0

    # 5. P1-09: Shared HBM read+write bus floor (50 + 50 us = 100 us) does NOT demand 65.65 us
    hbm_ovl = evaluate_overlap(
        (
            StageTiming("hbm_read", 50.0),
            StageTiming("hbm_write", 50.0),
            StageTiming("cube", 1.0),
        ),
        global_barrier_count=0,
        total_measured_us=100.0,
        fused=True,
        l_star_us=100.0,
    )
    assert hbm_ovl.code is GateCode.PASS and hbm_ovl.overlap_waived is True

    # 6. P1-17: Duplicate expert IDs within a token row are rejected
    with pytest.raises(ValueError, match="duplicate"):
        analyze_routing_histogram([[1, 1, 2, 3]], num_experts=16)

    # 7. P1-27 & P2-05: FP8 proxy allreduce rejected; mismatched rank count rejected
    with pytest.raises(ValueError, match="proxy|reduction|allreduce"):
        build_collective_point(
            op="allreduce", world_size=2, payload_bytes_per_rank=4096, dtype="fp8_e4m3",
            worst_rank_us=50.0, mean_rank_us=50.0,
        )
    with pytest.raises(ValueError, match="rank_times_us"):
        build_collective_point(
            op="allgather", world_size=4, payload_bytes_per_rank=4096, dtype="bf16",
            worst_rank_us=50.0, mean_rank_us=50.0, rank_times_us=(50.0, 49.0),
        )

    # Offline suite remains 100% torch/torch_npu-free.
    assert "torch" not in sys.modules and "torch_npu" not in sys.modules
