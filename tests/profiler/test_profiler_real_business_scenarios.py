# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real anonymized A3/A5 LLM business-scenario contracts calling mindie_agent.profiler directly.

Covers dense GQA (>1,024 rows), DeepSeek MLA/MoE/Indexer + sim-case export,
and A5 KDA/GDN hybrid + multi-rank HCCL analyze/compare CLI workflows.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.cli import main as cli_main
from mindie_agent.profiler.cli.workflow_analysis import (
    MAX_ANALYSIS_RETURN_BYTES,
    ROLLUP_PREVIEWS,
    bounded_analysis_json,
    summarize_profiler_report_to_rollup,
)
from mindie_agent.profiler.compare.compare import compare_profiles
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import export_sim_case

_CSV_HEADER = [
    "Name",
    "Type",
    "Accelerator Core",
    "Start Time(us)",
    "Duration(us)",
    "Wait Time(us)",
    "Block Dim",
    "Input Shapes",
    "Input Data Types",
    "Output Shapes",
]


_EXPORT_RUNTIME = {
    "max_num_seqs": 8, "max_num_batched_tokens": 4096, "max_model_len": 8192,
    "kv_block_size": 128, "enable_chunked_prefill": True,
}


def _write_kernel_csv(path: Path, rows: list[tuple[str, str, str, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_CSV_HEADER)
        for name, op_type, core, start_us, dur_us in rows:
            geometry = {
                "aclnnEmbedding": ("128,32;1", "DT_BF16;DT_INT32", "1,32"),
                "LogitsProjection": ("1,32;32,128", "DT_BF16;DT_BF16", "1,128"),
            }
            writer.writerow([name, op_type, core, f"{start_us:.3f}", f"{dur_us:.3f}", "0.000", "24",
                             *geometry.get(name, ("", "", ""))])


@pytest.mark.tier1
def test_real_a3_dense_gqa_multi_step_trace_end_to_end(tmp_path: Path) -> None:
    """Real A3 Qwen3-8B/32B W8A8 dense GQA cadence (>1,024 rows) yields >=98% classification, layer_count=36, <=4KB rollup."""
    layer_ops = [
        ("aclnnRmsNorm_RmsNormAiCore_RmsNorm", "RmsNorm", "AI_VECTOR_CORE", 4.1),
        ("aclnnDynamicQuantV2_DynamicQuant_DynamicQuant", "DynamicQuant", "AI_VECTOR_CORE", 3.2),
        ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 16.5),
        ("split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_kernel", "AI_VECTOR_CORE", 5.4),
        ("ScatterPaKvCache", "ScatterPaKvCache", "AI_VECTOR_CORE", 3.8),
        ("aclnnFusedInferAttentionScore_FusedInferAttentionScore", "FusedInferAttentionScore", "AI_CORE", 24.0),
        ("TensorMove", "TensorMove", "AI_VECTOR_CORE", 1.9),
        ("aclnnMatmul_MatMulCommon_MatMulV2", "MatMulV2", "AI_CORE", 14.0),
        ("hcom_allReduce_", "hcom_allReduce_", "COMMUNICATION", 22.0),
        ("aclnnAddRmsNormDynamicQuantV2_AddRmsNormDynamicQuantAiCore_AddRmsNormDynamicQuant", "AddRmsNormDynamicQuant", "AI_VECTOR_CORE", 4.6),
        ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 19.2),
        ("SwiGlu", "SwiGlu", "AI_VECTOR_CORE", 3.9),
        ("aclnnDynamicQuantV2_DynamicQuant_DynamicQuant", "DynamicQuant", "AI_VECTOR_CORE", 3.0),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 15.8),
        ("hcom_allReduce_", "hcom_allReduce_", "COMMUNICATION", 22.0),
    ]
    rows: list[tuple[str, str, str, float, float]] = []
    t_us = 1_000_000.0
    for _step in range(4):
        rows.append(("aclnnEmbedding", "Embedding", "AI_VECTOR_CORE", t_us, 2.0))
        t_us += 3.0
        for _layer in range(36):
            for name, op_type, core, dur in layer_ops:
                rows.append((name, op_type, core, t_us, dur))
                t_us += dur + 1.0
        rows.append(("LogitsProjection", "MatMulV2", "AI_CORE", t_us, 2.0))
        t_us += 1_503.0
        for idx in range(4):
            rows.append((f"GatherLogits_{idx}", "GatherV2", "AI_VECTOR_CORE", t_us, 4.5))
            t_us += 5.5
        t_us += 1_500.0

    assert len(rows) > 1024
    csv_path = tmp_path / "a3_dense_gqa" / "kernel_details.csv"
    _write_kernel_csv(csv_path, rows)

    report = analyze_profile(csv_path, full_range=True)
    ms = report["model_structure"]
    assert ms["layer_count"] == 36
    assert report["layer_count"] == 36
    assert report["complete_forward_count"] == 4
    assert report["step_count"] == 4
    assert report["step_source"] == "inferred_forwards"
    assert report["unsliceable_reason"] is None
    assert ms["classified_pct"] >= 98.0
    assert ms["blocks"]["Attention"] > 0.0
    assert ms["blocks"]["FFN"] > 0.0
    assert ms["blocks"]["Norm"] > 0.0
    assert ms["blocks"]["Copy_Layout"] > 0.0
    assert ms["blocks"]["Comm"] > 0.0

    rollup = summarize_profiler_report_to_rollup(report, trace_dir=str(csv_path.parent), host="a3-host", location="local", top_n=8)
    encoded = bounded_analysis_json(rollup, MAX_ANALYSIS_RETURN_BYTES, preview_fields=ROLLUP_PREVIEWS)
    assert len(encoded.encode("utf-8")) <= MAX_ANALYSIS_RETURN_BYTES


@pytest.mark.tier1
def test_real_a3_deepseek_mla_moe_indexer_and_sim_export(tmp_path: Path) -> None:
    """Real A3/A5 DeepSeek MLA + Indexer + SparseFA + MoE trace classifies cleanly and exports valid sim case."""
    layer_ops = [
        ("MlaPreprocess", "MlaPreprocess", "AI_VECTOR_CORE", 6.2),
        ("aclnnMatmul_MatMulCommon_MatMulV2", "MatMulV2", "AI_CORE", 11.4),
        ("_triton_rope_siso", "_triton_rope_siso", "AI_VECTOR_CORE", 5.8),
        ("LightningIndexer", "LightningIndexer", "AI_CORE", 16.0),
        ("SparseFlashAttention", "SparseFlashAttention", "AI_CORE", 28.5),
        ("TransposeBatchMatMul", "TransposeBatchMatMul", "AI_CORE", 4.1),
        ("aclnnAscendQuantV3_AscendQuantV2Aicore_AscendQuantV2", "AscendQuantV2", "AI_VECTOR_CORE", 2.9),
        ("aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 14.3),
        ("hcom_alltoall_AicpuKernel_612_0_1", "hcom_alltoall_AicpuKernel", "COMMUNICATION", 25.0),
        ("aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul", "GroupedMatmul", "MIX_AIC", 34.0),
        ("SwiGlu", "SwiGlu", "AI_VECTOR_CORE", 4.4),
        ("DynamicMxQuant", "DynamicMxQuant", "AI_VECTOR_CORE", 3.6),
        ("aclnnMm_MatMulV3Common_MatMulV3", "Mm", "AI_CORE", 13.0),
        ("hcom_allReduce_AicpuKernel_909_0_1", "hcom_allReduce_AicpuKernel", "COMMUNICATION", 19.5),
    ]
    rows: list[tuple[str, str, str, float, float]] = []
    t_us = 2_000_000.0
    steps = []
    for step in range(2):
        beginning = t_us
        rows.append(("aclnnEmbedding", "Embedding", "AI_VECTOR_CORE", t_us, 2.0))
        t_us += 3.0
        for _layer in range(6):
            for name, op_type, core, dur in layer_ops:
                rows.append((name, op_type, core, t_us, dur))
                t_us += dur + 1.0
        rows.append(("LogitsProjection", "MatMulV2", "AI_CORE", t_us, 2.0))
        steps.append(f"{step},{t_us + 2.0 - beginning:.3f},{beginning:.3f}\n")
        t_us += 1_503.0

    csv_path = tmp_path / "a3_mla_moe" / "kernel_details.csv"
    _write_kernel_csv(csv_path, rows)

    full_report = analyze_profile(csv_path, full_range=True)
    ms = full_report["model_structure"]
    assert ms["classified_pct"] > 99.5
    assert ms["layer_count"] == 6
    assert full_report["complete_forward_count"] == 2
    assert full_report["step_count"] == 2
    assert full_report["step_source"] == "inferred_forwards"
    assert full_report["unsliceable_reason"] is None
    assert ms["blocks"]["Attention"] > 0.0
    assert ms["blocks"]["FFN"] > 0.0
    assert ms["blocks"]["Copy_Layout"] > 0.0
    assert ms["blocks"]["Comm"] > 0.0

    csv_path.with_name("step_trace_time.csv").write_text(
        "Step,Stage(us),start_us\n" + "".join(steps), encoding="utf-8",
    )
    auto_report = analyze_profile(csv_path, auto_step=True)
    assert auto_report["step_count"] == 2
    assert auto_report["step_source"] == "native_marker"
    from mindie_agent.profiler.sources.events import ProfilerUsageError
    with use_sim_export_services(_sim_export_services()):
        with pytest.raises(ProfilerUsageError, match="sim_case_incomplete"):
            export_sim_case(csv_path)
        sim_case = export_sim_case(
            csv_path, chip="Ascend910_9382", model="deepseek-v3.2", tp=1, dp=1, ep=1,
            pp=1, cp=1, pcp=1, batch_size=1, seq_len=128, decode_steps=16, prefix_len=0,
            phase="decode", graph_mode="eager", runtime_overrides=_EXPORT_RUNTIME,
        )
    obs_profile = sim_case["runtime"]["metadata"]["observed_profile"]
    csv_obs = obs_profile.get("csv_observed") or obs_profile
    assert csv_obs["device_activity_sum_ms"] == pytest.approx(auto_report["window_accounting"][0]["device_activity_sum_ms"], rel=1e-4)
    assert csv_obs["device_busy_union_ms"] > 0.0


@pytest.mark.tier1
def test_real_a5_kda_gdn_hybrid_multi_rank_hccl_compare_and_cli(tmp_path: Path) -> None:
    """Real A5 KDA/GDN hybrid multi-rank traces exercise analyze, compare, and CLI subcommands directly."""
    def make_rank_rows(comm_dur: float) -> list[tuple[str, str, str, float, float]]:
        ops = [
            ("aclnnRmsNorm", "RmsNorm", "AI_VECTOR_CORE", 4.0),
            ("aclnnRecurrentKda_RecurrentKda_RecurrentKda", "RecurrentKda", "AI_VECTOR_CORE", 36.5),
            ("aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule", "RecurrentGatedDeltaRule", "AI_VECTOR_CORE", 14.1),
            ("fused_recurrent_gated_delta_rule_fwd_kernel", "fused_recurrent_gated_delta_rule_fwd_kernel", "AI_VECTOR_CORE", 16.5),
            ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 18.0),
            ("hcom_allReduce_AicpuKernel_909_0_1", "hcom_allReduce_AicpuKernel", "COMMUNICATION", comm_dur),
            ("aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul", "GroupedMatmul", "MIX_AIC", 28.0),
            ("DynamicMxQuant", "DynamicMxQuant", "AI_VECTOR_CORE", 3.5),
        ]
        out: list[tuple[str, str, str, float, float]] = []
        t_us = 3_000_000.0
        for _step in range(3):
            for _layer in range(4):
                for name, op_type, core, dur in ops:
                    out.append((name, op_type, core, t_us, dur))
                    t_us += dur + 1.0
            t_us += 1_500.0
        return out

    scene = {
        "model": "a5_kda_gdn_hybrid",
        "chip": "Ascend950DT_9582",
        "framework": "vllm_ascend",
        "phase": "decode",
        "runtime": "vllm_ascend_aclgraph",
        "device": "Ascend950DT_9582",
        "shape": "B=8,S=1024",
        "dtype": "bf16",
        "parallel": "tp2",
        "batch_size": 8,
        "seq_len": 1024,
        "clock_domain": "host_ns",
        "input_signature": {"batch_size": 8, "seq_len": 1024},
    }
    base_dir = tmp_path / "baseline"
    cand_dir = tmp_path / "candidate"
    for directory, durations in ((base_dir, (20.0, 85.0)), (cand_dir, (18.0, 45.0))):
        for rank, duration in enumerate(durations):
            rows = make_rank_rows(duration)
            path = directory / f"rank_{rank}" / "kernel_details.csv"
            _write_kernel_csv(path, rows)
            steps = []
            for step, offset in enumerate(range(0, len(rows), 32)):
                start = rows[offset][3]
                end = rows[offset + 31][3] + rows[offset + 31][4]
                steps.append(f"{step},{end - start:.3f},{start:.3f}\n")
            path.with_name("step_trace_time.csv").write_text("Step,Stage(us),start_us\n" + "".join(steps), encoding="utf-8")
    (base_dir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    (cand_dir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")

    base_rep = analyze_profile(base_dir, auto_step=True, scene=scene)
    assert base_rep["model_structure"]["classified_pct"] == pytest.approx(100.0, abs=1e-4)
    assert base_rep["model_structure"]["blocks"]["Attention"] > 0.0
    assert base_rep["model_structure"]["blocks"]["FFN"] > 0.0
    assert base_rep["step_accounting"]["slowest_rank"]["rank_index"] == 1
    assert base_rep["step_accounting"]["slowest_rank"]["dominant_excess_block"] == "Comm"

    cand_rep = analyze_profile(cand_dir, auto_step=True, scene=scene)
    comp = compare_profiles(base_rep, cand_rep)
    assert comp["comparable"] is True

    # Verify CLI analyze + compare entrypoints work end-to-end without helper wrappers.
    base_json = tmp_path / "base_report.json"
    cand_json = tmp_path / "cand_report.json"
    cmp_json = tmp_path / "cmp_report.json"
    out, err = io.StringIO(), io.StringIO()
    assert cli_main.run_cli(["analyze", "--root", str(base_dir), "--auto-step", "--framework", "vllm_ascend", "--phase", "decode", "--output", str(base_json)], stdout=out, stderr=err) == 0, err.getvalue()
    assert cli_main.run_cli(["analyze", "--root", str(cand_dir), "--auto-step", "--framework", "vllm_ascend", "--phase", "decode", "--output", str(cand_json)], stdout=out, stderr=err) == 0, err.getvalue()
    assert cli_main.run_cli(["compare", "--baseline-root", str(base_dir), "--candidate-root", str(cand_dir), "--auto-step", "--baseline-scene-file", str(base_dir / "scene.json"), "--candidate-scene-file", str(cand_dir / "scene.json"), "--output", str(cmp_json)], stdout=out, stderr=err) == 0, err.getvalue()
    loaded_cmp = json.loads(cmp_json.read_text(encoding="utf-8"))
    assert loaded_cmp["comparable"] is True


@pytest.mark.tier1
def test_harvested_a3_bugs_gdn_gating_analysis_db_cadence_and_native_abi(tmp_path: Path) -> None:
    """Covers the 4 production profiler bugs caught by 17 harvested A3 Kimi-K3/GDN/Qwen3.6 captures."""
    import sqlite3

    from mindie_agent.profiler.analyze.classify import classify_event
    from mindie_agent.profiler.analyze.inventory import inventory_profile
    from mindie_agent.profiler.analyze.segment import discover_rank_sources
    from mindie_agent.profiler.sim_export.sim_bridge import export_native_observations
    from mindie_agent.profiler.sim_export.sim_native_bridge import _t12_invocation_from_request

    # Bug #1: fused_gdn_gating_kernel & FusedKdaGating must classify as Attention, never MoE.
    assert classify_event(name="fused_gdn_gating_kernel", op_type="fused_gdn_gating_kernel").block == "Attention"
    assert classify_event(name="FusedKdaGating", op_type="FusedKdaGating").block == "Attention"
    assert classify_event(name="MoeGatingTopKSoftmax", op_type="MoeGatingTopKSoftmax").block == "MoE"

    # Build a capture dir mirroring harvested A3 layout: analysis.db + blank-step step_trace_time.csv
    # + profiler_metadata.json + kernel_details.csv without Output Data Types column.
    raw = tmp_path / "k3_gdn_capture" / "raw"
    raw.mkdir(parents=True)
    db_path = raw / "analysis.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE StepTraceTime(deviceId INTEGER, step INTEGER, computing REAL)")
    con.execute("INSERT INTO StepTraceTime VALUES (0, NULL, 464808.0)")
    con.commit()
    con.close()
    (raw / "step_trace_time.csv").write_text(
        "Device_id,Step,Computing,Stage\n0,,464801.8,1021381.5\n",
        encoding="utf-8",
    )
    (raw / "profiler_metadata.json").write_text(
        json.dumps({
            "ENV_VARIABLES": {"HCCL_ALGO": "ring"},
            "parallel_group_info": {
                "g_tp": {"group_name": "tp", "global_ranks": [0, 1, 2, 3]},
                "g_ep": {"group_name": "ep", "global_ranks": [0, 1, 2, 3, 4, 5, 6, 7]},
            },
        }),
        encoding="utf-8",
    )

    # Bug #3: 5 inference steps with ~200us intra-step sync bubbles and 20ms inter-step gaps.
    csv_path = raw / "kernel_details.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Input Shapes", "Input Data Types", "Output Shapes"])
        t_us = 5_000_000.0
        for _step in range(5):
            for idx in range(6):
                writer.writerow(["aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", f"{t_us:.3f}", "25.000", '"1800,2048;6144,2048"', "DT_BF16;DT_BF16", '"1800,6144"'])
                t_us += 30.0
                writer.writerow(["fused_gdn_gating_kernel", "fused_gdn_gating_kernel", "AI_VECTOR_CORE", f"{t_us:.3f}", "12.000", '"1800,32"', "DT_BF16", '"1800,32"'])
                t_us += 15.0 + (220.0 if idx % 2 == 0 else 5.0)
            t_us += 22_000.0

    # Bug #4: directory inventory discovers analysis.db; --source auto stays on CSV; --source db selects analysis.db.
    inv = inventory_profile(raw)
    assert any(p.endswith("analysis.db") for p in inv["ranks"][0]["db_candidates"])
    auto_src = discover_rank_sources(raw, source="auto")
    assert auto_src[0].kind == "csv"
    db_src = discover_rank_sources(raw, source="db")
    assert db_src[0].kind == "db" and db_src[0].db_path.endswith("analysis.db")

    # The CANN summary carries metrics but neither timestamps nor scheduler IDs.
    rep = analyze_profile(raw, source="csv", auto_step=True)
    assert len(rep["window_accounting"]) == 1
    assert rep["step_count"] == 0
    assert rep["unsliceable_reason"] == "no_complete_layer"
    assert rep["degraded"] is True
    assert any(item["code"] == "auto_step_unscoped_full_range" for item in rep["degradation_reasons"])
    assert rep["window_provenance"]["selection_basis"] == "full_range"
    assert len(rep["window_provenance"]["missing_forward_ranks"]) == 1
    assert any(item["code"] == "step_trace_summary_only" for item in rep["limitations"])
    assert rep["model_structure"]["blocks"]["Attention"] > 0.0

    # Bug #2a: profiler_metadata.json supplies parallel tp=4/ep=8 and --model-config works via diagnostic export.
    cfg_path = tmp_path / "model_config.json"
    cfg_path.write_text(json.dumps({"model_type": "qwen3_moe", "torch_dtype": "bfloat16", "hidden_size": 2048, "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 4, "intermediate_size": 6144, "moe_intermediate_size": 768, "num_experts": 64, "num_experts_per_tok": 8, "vocab_size": 151936, "max_position_embeddings": 32768}), encoding="utf-8")
    with use_sim_export_services(_sim_export_services()):
        case = export_sim_case(
            raw, chip="a3", model_config=cfg_path, dp=2, cp=1, pcp=1, pp=1,
            batch_size=2, seq_len=128, decode_steps=16, prefix_len=0, phase="decode",
            graph_mode="eager", runtime_overrides=_EXPORT_RUNTIME,
        )
    expected_axes = {"tp": 4, "dp": 2, "ep": 8, "pp": 1, "cp": 1, "pcp": 1}
    assert {axis: case["runtime"]["parallel"][axis] for axis in expected_axes} == expected_axes

    # Bug #2b: MatMulV3 / SwiGlu / FusedInferAttentionScore without Output Data Types resolve cleanly to T12 invocations.
    from mindie_agent.profiler.sim_export.sim_native_bridge import (
        native_prediction_requests,
        predict_native_requests,
    )
    native_obs = export_native_observations(csv_path, hardware="a3", max_events=64)
    reqs_doc = native_prediction_requests(native_obs)
    reqs = reqs_doc["requests"]
    matmul_req = next(r for r in reqs if (r.get("boundary") or {}).get("native_operator") == "MatMulV3")
    inv_res, gap, _ = _t12_invocation_from_request(matmul_req)
    assert gap is None and inv_res is not None
    assert inv_res["tensors"]["out"]["dtype"] == "bf16"
    with use_sim_export_services(_sim_export_services()):
        preds = predict_native_requests(reqs_doc, hardware="a3", execute=False)
    matmul_pred = next(p for p in preds["predictions"] if (p.get("boundary") or {}).get("native_operator") == "MatMulV3")
    assert matmul_pred["status"] == "modeled_work_only"
    assert matmul_pred["duration_ms"] is None


@pytest.mark.tier1
def test_spurious_two_repeat_micro_motif_never_fabricates_layer_count_and_mul_classifies(tmp_path: Path) -> None:
    """Real K3/GDN 2-repeat micro-setup (~44us) must not report layer_count=2; standalone aclnnMul classifies."""
    csv_path = tmp_path / "kernel_details.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim"])
        t = 1000.0
        for _ in range(2):
            for op in ("aclnnSub_SubAiCore_Sub", "aclnnArange_ArangeAiCore_Range", "aclnnInplaceFillScalar_FillAiCore_Fill", "aclnnRmsNorm"):
                writer.writerow([op, op, "AI_VECTOR_CORE", f"{t:.3f}", "5.000", "0.0", "24"])
                t += 11.0
        for _ in range(6):
            writer.writerow(["aclnnMul_MulAiCore_Mul", "Mul", "AI_VECTOR_CORE", f"{t:.3f}", "8.000", "0.0", "24"])
            t += 10.0

    rep = analyze_profile(csv_path, full_range=True)
    assert rep["model_structure"]["layer_count"] is None
    assert rep["model_structure"]["classified_pct"] > 50.0


@pytest.mark.tier1
def test_gate25p_redteam_veto_regressions(tmp_path: Path) -> None:
    """Covers all 5 VETO-1..5 counterexamples from Gate #25-P."""
    from mindie_agent.profiler.analyze.classify import (
        classify_event,
        operator_family,
    )
    from mindie_agent.profiler.analyze.inventory import inventory_profile
    from mindie_agent.profiler.analyze.segment import discover_rank_sources
    from mindie_agent.profiler.sim_export.sim_native_bridge import _t12_invocation_from_request
    from mindie_agent.profiler.sources.events import ProfilerSchemaError
    from mindie_agent.profiler.sources.sources_csv import CsvSource, _fast_us_to_ns, probe_csv

    # VETO-1: ".", unicode digits, negative Duration(us) with End Time(us), sub-ns "0.0001"
    assert _fast_us_to_ns(".") is None
    assert _fast_us_to_ns("²") is None
    bad_csv = tmp_path / "bad_dur.csv"
    bad_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),End Time(us)\n"
        "op1,MatMulV3,AI_CORE,100.0,-5.0,150.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ProfilerSchemaError):
        list(CsvSource(probe_csv(bad_csv), rank_id="0", rank_index=0).iter_events(strict=True))
    subns_csv = tmp_path / "subns.csv"
    subns_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "op1,MatMulV3,AI_CORE,100.0,0.0001\n",
        encoding="utf-8",
    )
    with pytest.raises(ProfilerSchemaError):
        list(CsvSource(probe_csv(subns_csv), rank_id="0", rank_index=0).iter_events(strict=True, include_zero_duration=True))

    # VETO-2: square [2048,2048]x[6144,2048]->[2048,6144], FIA softmax_lse fp32, V5 not aliased to V4, GroupedMatmul fp32 scale
    sq_req = {
        "request_id": "req:sq-mm",
        "boundary": {"kind": "kernel", "native_operator": "MatMulV3"},
        "abi": {
            "entry": "aclnnMatmul",
            "inputs": [{"shape": [2048, 2048], "dtype": "bf16", "layout": "ND"}, {"shape": [6144, 2048], "dtype": "bf16", "layout": "ND"}],
            "outputs": [{"shape": [2048, 6144], "dtype": None, "layout": "ND"}],
            "attrs": {},
        },
        "conditions": {"hardware": "a3", "phase": "prefill"},
    }
    inv_sq, gap_sq, _ = _t12_invocation_from_request(sq_req)
    assert gap_sq is None and inv_sq is not None
    assert inv_sq["attrs"]["transpose_x2"] is True
    assert "transpose_x1" not in inv_sq["attrs"]

    fia_req = {
        "request_id": "req:fia",
        "boundary": {"kind": "kernel", "native_operator": "FusedInferAttentionScore"},
        "abi": {
            "entry": "aclnnFusedInferAttentionScoreV2",
            "inputs": [
                {"shape": [1, 32, 16, 128], "dtype": "bf16", "layout": "ND"},
                {"shape": [1, 32, 8, 128], "dtype": "bf16", "layout": "ND"},
                {"shape": [1, 32, 8, 128], "dtype": "bf16", "layout": "ND"},
            ],
            "outputs": [
                {"shape": [1, 32, 16, 128], "dtype": None, "layout": "ND"},
                {"shape": [1, 16, 32, 1], "dtype": None, "layout": "ND"},
            ],
            "attrs": {},
        },
        "conditions": {"hardware": "a3", "phase": "prefill"},
    }
    inv_fia, gap_fia, _ = _t12_invocation_from_request(fia_req)
    assert gap_fia is None and inv_fia is not None
    assert inv_fia["tensors"]["attention_out"]["dtype"] == "bf16"
    assert inv_fia["tensors"]["softmax_lse"]["dtype"] == "fp32"

    v5_req = {
        "request_id": "req:v5",
        "boundary": {"kind": "kernel", "native_operator": "GroupedMatmulV5"},
        "abi": {"entry": "GroupedMatmulV5", "inputs": [], "outputs": [], "attrs": {}},
        "conditions": {"hardware": "a3"},
    }
    _, gap_v5, _ = _t12_invocation_from_request(v5_req)
    assert gap_v5 == "t12_invocation_unavailable:operator_not_in_catalogue"

    # VETO-3: 0-byte info.json.0.done alongside profiler_metadata.json does not crash export_sim_case
    cap_dir = tmp_path / "cap_done" / "raw"
    cap_dir.mkdir(parents=True)
    _write_kernel_csv(cap_dir / "kernel_details.csv", [
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 100.0, 20.0),
    ])
    (cap_dir / "info.json.0.done").write_text("", encoding="utf-8")
    (cap_dir / "profiler_metadata.json").write_text(json.dumps({
        "parallel_group_info": {"tp": {"group_name": "tp", "global_ranks": [0, 1]}},
    }), encoding="utf-8")
    with use_sim_export_services(_sim_export_services()):
        case = export_sim_case(
            cap_dir, chip="a3", model="qwen3-32b", dp=1, ep=1, pp=1, cp=1, pcp=1,
            batch_size=1, seq_len=128, decode_steps=16, prefix_len=0, phase="decode",
            graph_mode="eager", runtime_overrides=_EXPORT_RUNTIME,
        )
    assert case["runtime"]["parallel"]["tp"] == 2

    # VETO-4: MoeTopkDataGather stays MoE (not Attention), aclnnMultinomial stays Unclassified (not mul family)
    assert classify_event(name="MoeTopkDataGather", op_type="MoeTopkDataGather").block == "MoE"
    fake_multinomial = type("Ev", (), {"op_type": "Multinomial", "name": "aclnnMultinomial", "task_type": "AI_VECTOR_CORE", "core": "AI_VECTOR_CORE", "table": "kernel_details.csv", "locator": {}})()
    assert operator_family(fake_multinomial) == ""
    assert classify_event(name="aclnnMultinomial", op_type="Multinomial").block == "Unclassified"

    # VETO-5: parent discovery with source="db" finds rank subdirs containing only analysis.db; auto ignores dual analysis*.db when csv present
    parent = tmp_path / "ranks_parent"
    r0 = parent / "rank_0"
    r0.mkdir(parents=True)
    import sqlite3
    con = sqlite3.connect(r0 / "analysis.db")
    con.execute("CREATE TABLE StepTraceTime(deviceId INTEGER, step INTEGER, computing REAL)")
    con.commit()
    con.close()
    assert len(inventory_profile(parent)["ranks"]) == 1
    db_ranks = discover_rank_sources(parent, source="db")
    assert len(db_ranks) == 1 and db_ranks[0].db_path.endswith("analysis.db")
    # Dual analysis sidecars alongside CSV must not fail --source auto
    (r0 / "analysis_extra.db").write_bytes(b"")
    _write_kernel_csv(r0 / "kernel_details.csv", [
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 100.0, 20.0),
    ])
    auto_ranks = discover_rank_sources(parent, source="auto")
    assert len(auto_ranks) == 1 and auto_ranks[0].kind == "csv"


@pytest.mark.tier1
def test_gate25pc_cluster_root_analysis_db_and_w8a8_grouped_matmul(tmp_path: Path) -> None:
    """Cluster root analysis.db coexisting with rank_0/kernel_details.csv resolves CSV under source=auto; W8A8 GroupedMatmulV4 never stamps out as fp32."""
    import sqlite3

    from mindie_agent.profiler.analyze.segment import discover_rank_sources
    from mindie_agent.profiler.sim_export.sim_native_bridge import _t12_invocation_from_request

    cluster = tmp_path / "cluster"
    cluster.mkdir()
    con = sqlite3.connect(cluster / "analysis.db")
    con.execute("CREATE TABLE StepTraceTime(deviceId INTEGER, step INTEGER, computing REAL)")
    con.commit()
    con.close()
    r0 = cluster / "rank_0"
    r0.mkdir()
    _write_kernel_csv(r0 / "kernel_details.csv", [
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 100.0, 20.0),
    ])
    auto_ranks = discover_rank_sources(cluster, source="auto")
    assert len(auto_ranks) == 1 and auto_ranks[0].kind == "csv"
    assert auto_ranks[0].csv_path.endswith("kernel_details.csv")

    gmm_w8a8_req = {
        "request_id": "req:gmm-w8a8",
        "boundary": {"kind": "kernel", "native_operator": "GroupedMatmul"},
        "abi": {
            "entry": "aclnnGroupedMatmulV4",
            "inputs": [
                {"shape": [16, 2048], "dtype": "int8", "layout": "ND"},
                {"shape": [16, 2048, 768], "dtype": "int8", "layout": "ND"},
                {"shape": [768], "dtype": "fp32", "layout": "ND"},
            ],
            "outputs": [{"shape": [16, 768], "dtype": None, "layout": "ND"}],
            "attrs": {},
        },
        "conditions": {"hardware": "a3", "phase": "decode"},
    }
    inv_gmm, gap_gmm, _ = _t12_invocation_from_request(gmm_w8a8_req)
    assert gap_gmm is None and inv_gmm is not None
    out_tensors = [v for v in inv_gmm["tensors"].values() if v.get("role") == "output"]
    assert out_tensors and out_tensors[0]["dtype"] is None
