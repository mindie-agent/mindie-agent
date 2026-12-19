# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end tests for stateless ``mindie sim ceiling``."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as root_cli_main
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.sim.cli import SIM_SUBCOMMANDS, ceiling
from mindie_agent.sim.cli import main as sim_cli_main
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot

pytestmark = pytest.mark.tier1


def _write_tiny_hf_checkpoint(root: Path) -> Path:
    ckpt = root / "tiny_llama"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1024,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    weight_bytes = 2 * 256
    header = json.dumps(
        {
            "model.layers.0.input_layernorm.weight": {
                "dtype": "BF16",
                "shape": [256],
                "data_offsets": [0, weight_bytes],
            }
        }
    ).encode("utf-8")
    (ckpt / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(weight_bytes))
    return ckpt


def _write_sealed_calibration_bundle(path: Path, *, sku: str) -> Path:
    doc = {
        "schema_version": "mindie-calibration-bundle/1",
        "phase": "phase_b_sim_aligned",
        "privacy_verified": True,
        "generated_at_utc": "2026-12-16T00:00:00Z",
        "env_fingerprint_id": f"env-{sku}",
        "target_stack": {
            "sku": sku,
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.1",
            "driver_version": "25.5.0",
        },
        "sim_alignment": {
            "covered_families": ["matmul"],
            "baseline_fallback_families": ["fia"],
            "overlay_refs": {},
        },
        "artifacts": [],
    }
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


@pytest.mark.case_timeout(90)
def test_ceiling_multi_sku_pareto_matrix_4d_and_brief(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert "ceiling" in SIM_SUBCOMMANDS
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    brief_out = tmp_path / "out" / "agent_brief.json"
    rc = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--skus", "Ascend910B4,Ascend910_9392",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--agent-brief-out", str(brief_out),
        "--format", "json",
    ])
    assert rc == 0, capsys.readouterr()
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "mindie-sim.ceiling/2"
    assert doc["deployment_mode"] == "colocated"
    assert doc["skus"] == ["Ascend910B4", "Ascend910_9392"]
    assert doc["total_cells"] == 2
    assert doc["completed_cells"] == 2
    assert doc["feasible_cells"] == 2
    assert len(doc["points"]) == 2
    assert len(doc["pareto_frontier"]) >= 1
    assert len(doc["sku_comparison_matrix"]) >= 1

    feasible_points = [pt for pt in doc["points"] if pt["feasible"]]
    assert any(pt["is_pareto_optimal"] for pt in feasible_points)
    for pt in feasible_points:
        eff = pt["efficiency_4d"]
        assert {"cube_mfu", "vec_mfu", "mbu", "link_util"}.issubset(eff.keys())
        assert "top_families" in eff

    brief = doc["agent_brief"]
    assert brief["schema"] == "mindie-sim.ceiling-brief/2"
    encoded = json.dumps(brief, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(encoded) < 8192
    assert brief_out.is_file()
    assert json.loads(brief_out.read_text(encoding="utf-8")) == brief


@pytest.mark.case_timeout(90)
def test_ceiling_compare_colocated_vs_pd_and_md_render(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    out_md = tmp_path / "ceiling_report.md"
    rc = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "2",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "compare_colocated_vs_pd",
        "--max-num-seqs", "2",
        "--out", str(out_md),
        "--format", "json",
    ])
    assert rc == 0, capsys.readouterr()
    doc = json.loads(capsys.readouterr().out)
    assert doc["total_cells"] == 2
    assert doc["completed_cells"] == 2
    assert doc["feasible_cells"] == 2
    assert len(doc["pd_vs_colocated"]) == 1
    assert out_md.is_file()

    rc_md = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "2",
        "--contexts", "128:16",
        "--deployment-mode", "compare_colocated_vs_pd",
        "--max-num-seqs", "2",
        "--format", "md",
    ])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "# Ceiling Report" in md_out
    assert "## PD vs Colocated" in md_out


@pytest.mark.case_timeout(90)
def test_ceiling_catalog_blueprint_and_root_cli_envelope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    rc_cat = root_cli_main([
        "sim", "ceiling",
        "--model", "qwen3-8b",
        "--hardware", "a5",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--layers", "1",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--json",
    ])
    assert rc_cat == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["outcome"] == "succeeded"
    payload = envelope["payload"]
    assert payload["schema"] == "mindie-sim.ceiling/2"
    assert payload["skus"] == ["Ascend950DT_9582"]
    assert payload["provenance"] == "sim-builtin-baseline"

    # Also consume real `mindie check checkpoint` preflight JSON directly.
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    bp_path = tmp_path / "model_blueprint.v1.json"
    rc_chk = root_cli_main(["check", "checkpoint", str(ckpt), "--json"])
    assert rc_chk == 0
    chk_doc = json.loads(capsys.readouterr().out)
    bp_path.write_text(json.dumps(chk_doc["payload"]), encoding="utf-8")

    rc_bp = sim_cli_main([
        "ceiling",
        "--model", str(bp_path),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--format", "json",
    ])
    assert rc_bp == 0
    bp_doc = json.loads(capsys.readouterr().out)
    assert bp_doc["feasible_cells"] == 1


@pytest.mark.case_timeout(90)
def test_ceiling_fail_closed_auto_mode_and_calibration_sku_custody(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)

    # 1. Explicit deployment mode required (`auto` rejected fail-closed with ExitCode 2).
    rc_auto = sim_cli_main([
        "ceiling", "--model", str(ckpt), "--hardware", "Ascend910B4", "--deployment-mode", "auto",
    ])
    assert rc_auto == 2
    assert "SIM_CLI_INVALID_DEPLOYMENT_MODE" in capsys.readouterr().err

    # 2. Cross-SKU calibration bundle rejected unless --allow-cross-sku-overlay.
    bundle = _write_sealed_calibration_bundle(
        tmp_path / "cal" / "calibration_bundle.v1.json", sku="Ascend910B4",
    )
    rc_mismatch = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910_9392",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--calibration-bundle", str(bundle),
    ])
    assert rc_mismatch == 2
    assert "CALIBRATION_SKU_MISMATCH" in capsys.readouterr().err

    rc_cross = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910_9392",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--calibration-bundle", str(bundle),
        "--allow-cross-sku-overlay",
        "--format", "json",
    ])
    assert rc_cross == 0
    cross_doc = json.loads(capsys.readouterr().out)
    assert cross_doc["provenance"] == "user-calibrated-bundle-cross-sku-warning"
    assert cross_doc["points"][0]["calibration_overlay"]["cross_sku_overlay"] is True

    # 3. Matching SKU bundle admitted cleanly as user-calibrated-bundle.
    rc_match = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--calibration-bundle", str(bundle.parent),
        "--format", "json",
    ])
    assert rc_match == 0
    match_doc = json.loads(capsys.readouterr().out)
    assert match_doc["provenance"] == "user-calibrated-bundle"
    assert match_doc["points"][0]["calibration_overlay"]["applied"] is True


@pytest.mark.case_timeout(90)
def test_ceiling_renders_text_and_stdout_only_performs_zero_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    out_file = tmp_path / "never_written.json"
    brief_file = tmp_path / "never_brief.json"

    rc_json = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--out", str(out_file),
        "--agent-brief-out", str(brief_file),
        "--stdout-only",
        "--format", "json",
    ])
    assert rc_json == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["artifact_availability"] == "not_published_stdout_only"
    assert not out_file.exists()
    assert not brief_file.exists()

    rc_txt = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--format", "text",
    ])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert txt_out.startswith("[SKU:Ascend910B4 |")
    assert "[PARETO]" in txt_out


@pytest.mark.case_timeout(30)
def test_ceiling_parser_exposes_only_consumed_flags_and_slo_aliases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.sim.cli.parser import build_parser, parse_cli_args

    args = parse_cli_args([
        "ceiling", "--model", "qwen3-8b", "--ttft-sla-ms", "1500", "--tpot-sla-ms", "45",
    ])
    assert args.ttft_slo_ms == 1500.0
    assert args.tpot_slo_ms == 45.0

    parser = build_parser()
    for dead_flag in (
        ["--prefix-tokens", "64"],
        ["--spec-method", "mtp"],
        ["--proposal-tokens", "2"],
        ["--tp", "4"],
        ["--dp", "2"],
        ["--ep", "4"],
        ["--graph-capture", "full"],
        ["--fused-mc2", "2"],
        ["--override", "opt.quant=w8a8"],
        ["--concurrency", "8"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["ceiling", "--model", "qwen3-8b", *dead_flag])
        assert exc_info.value.code == 2
        capsys.readouterr()


@pytest.mark.case_timeout(90)
def test_ceiling_auto_discovers_calibrations_and_respects_no_auto_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    data_home = tmp_path / "data_home"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))

    older = data_home / "calibrations" / "older_a2.json"
    newest_nested = data_home / "calibrations" / "a2" / "run_02" / "bundle.json"
    other_sku = data_home / "calibrations" / "a5.json"

    _write_sealed_calibration_bundle(other_sku, sku="Ascend950DT_9582")
    _write_sealed_calibration_bundle(older, sku="Ascend910B4")
    doc_new = {
        "schema_version": "mindie-calibration-bundle/1",
        "phase": "phase_b_sim_aligned",
        "privacy_verified": True,
        "generated_at_utc": "2026-12-16T12:00:00Z",
        "env_fingerprint_id": "env-Ascend910B4",
        "target_stack": {
            "sku": "Ascend910B4",
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.1",
            "driver_version": "25.5.0",
        },
        "sim_alignment": {
            "covered_families": ["matmul"],
            "baseline_fallback_families": ["fia"],
            "overlay_refs": {},
        },
        "artifacts": [],
    }
    doc_new["bundle_sha256"] = canonical_bundle_sha256(doc_new)
    newest_nested.parent.mkdir(parents=True, exist_ok=True)
    newest_nested.write_text(json.dumps(doc_new, indent=2) + "\n", encoding="utf-8")

    rc_auto = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--format", "json",
    ])
    assert rc_auto == 0, capsys.readouterr()
    auto_doc = json.loads(capsys.readouterr().out)
    assert auto_doc["provenance"] == "user-calibrated-bundle"
    assert auto_doc["calibration_overlay"]["applied"] is True
    assert auto_doc["calibration_overlay"]["auto_discovered"] is True
    assert auto_doc["calibration_overlay"]["bundle_path"] == str(newest_nested)

    rc_no_auto = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc_no_auto == 0
    off_doc = json.loads(capsys.readouterr().out)
    assert off_doc["provenance"] == "sim-builtin-baseline"
    assert off_doc["calibration_overlay"]["applied"] is False
    assert off_doc["calibration_overlay"]["auto_discovered"] is False


@pytest.mark.case_timeout(90)
def test_local_checkpoint_auto_resolves_quant_model_description_when_opt_quant_unset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.spec import HardwareTarget, OptimizationSpec, ParallelSpec, SimulationSpec

    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    (ckpt / "quant_model_description.json").write_text(
        json.dumps({
            "model_quant_type": "W8A8_DYNAMIC",
            "kv_cache_type": "C8",
            "model.layers.0.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.layers.0.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
            "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
            "model.layers.0.mlp.gate_proj.weight": "W8A8_DYNAMIC",
        }) + "\n",
        encoding="utf-8",
    )

    # 1. Direct resolve_scenario with unset opt.quant auto-loads quant_model_description.json.
    scen_auto = resolve_scenario(
        SimulationSpec(
            model=str(ckpt),
            hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
            parallel=ParallelSpec(tp=1),
            admission_tier="structural_probe",
        )
    )
    assert scen_auto.quant.quant_method == "w8a8"
    assert scen_auto.quant.kv_cache_dtype == "int8"
    assert scen_auto.model_spec.quant.present and scen_auto.model_spec.quant.value.name == "W8A8_DYNAMIC"
    assert any(n.rule_id == "RESOLVE_ASCEND_QUANT_DESCRIPTION" for n in scen_auto.receipt.normalizations)

    # 2. Explicit opt.quant="bf16" overrides local quant_model_description.json cleanly.
    scen_bf16 = resolve_scenario(
        SimulationSpec(
            model=str(ckpt),
            hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
            parallel=ParallelSpec(tp=1),
            opt=OptimizationSpec(quant="bf16"),
            admission_tier="structural_probe",
        )
    )
    assert scen_bf16.quant.quant_method == "bf16"
    assert scen_bf16.quant.weight_dtype == "bf16"

    # 3. `mindie sim ceiling` succeeds end-to-end on the local quantized checkpoint without --quant.
    rc = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910_9362",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc == 0, capsys.readouterr()
    doc = json.loads(capsys.readouterr().out)
    assert doc["feasible_cells"] == 1
    assert doc["points"][0]["feasible"] is True


def test_typed_frontier_preserves_ties_roles_missing_and_zero_metrics() -> None:
    scenario = ceiling._Scenario(32, 8, Slot.of(20.0), Slot.of(50.0))
    cell = ceiling._CeilingCell("a5", 2, "colocated", scenario)
    absent: Metric[float] = Metric.unobserved()
    zero = Metric.present(0.0)
    metrics = ceiling._Metrics(Metric.present(10.0), absent, zero, zero, absent, absent, Metric.present(1))
    base = ceiling._CeilingPoint(
        cell, "colocated", True, EMPTY_SLOT, ceiling._CalibrationOverlay(cell.sku),
        ceiling._Parallel(), metrics, ceiling._CellMemory(EMPTY_SLOT, True),
        ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "mindie sim ceiling",
    )
    pd = replace(
        base, cell=replace(cell, deployment_mode="pd_disaggregated"), winner_mode="pd_disaggregated",
        pd_analysis=Slot.of(ceiling._PdAnalysis(scenario.ttft_slo_ms)),
    )
    prefill = replace(
        pd, cell=replace(cell, deployment_mode="pd_prefill"), winner_mode="pd_prefill",
        metrics=replace(metrics, goodput_prefill_tps_per_die=Metric.present(100.0)),
    )
    paired, comparisons = ceiling.enrich_pd_vs_colocated_analysis((base, pd, prefill))
    assert len(comparisons) == 1
    assert comparisons[0].ratio.status == "not_applicable"
    assert comparisons[0].colocated.value == 0.0
    assert not pd.pd_analysis.value.comparison.present
    assert paired[1].pd_analysis.value.comparison.value == comparisons[0]
    marked, groups = ceiling.compute_pareto_frontier(paired)
    assert groups[0].indices == (2, 0, 1)
    assert all(point.is_pareto_optimal for point in marked)
    assert all(not point.is_pareto_optimal for point in paired)
    faster = replace(base, cell=replace(cell, sku="a3"), metrics=replace(metrics, goodput_output_tps_per_die=Metric.present(2.0)))
    separate = replace(base, cell=replace(cell, scenario=replace(scenario, ttft_slo_ms=Slot.of(30.0))))
    reranked, groups = ceiling.compute_pareto_frontier((*marked, faster, separate))
    assert tuple(group.indices for group in groups) == ((2, 3), (4,))
    assert not reranked[0].is_pareto_optimal and not reranked[1].is_pareto_optimal
    (comparison,) = ceiling.compute_sku_comparison_matrix(reranked)
    assert comparison.goodput_ratio == zero
    assert comparison.tpot_speedup.status == "unobserved"


def test_resolve_calibrations_shares_verified_manifest_and_rejects_conflicts(tmp_path: Path) -> None:
    bundle = _write_sealed_calibration_bundle(tmp_path / "sealed.json", sku="Ascend910B4")
    skus = ("Ascend910B4", "Ascend950DT_9582")
    calibrations = ceiling._resolve_calibrations(
        str(bundle), skus=skus, allow_cross_sku=True, auto_calibration=False,
    )
    local, cross = (calibrations[sku].overlay for sku in skus)
    assert not local.cross_sku and cross.cross_sku
    assert local.manifest.value is cross.manifest.value
    raw = json.loads(bundle.read_text(encoding="utf-8"))
    for field, bad, code in (
        ("sim_alignment", [], "calibration_bundle_sim_alignment_invalid"),
        ("created_utc", False, "calibration_timestamp_invalid:created_utc"),
        ("schema", "mindie-calibration-bundle/2", "invalid_or_conflicting_manifest_schema"),
    ):
        malformed = {**raw, field: bad}
        malformed["bundle_sha256"] = canonical_bundle_sha256(malformed)
        bundle.write_text(json.dumps(malformed), encoding="utf-8")
        with pytest.raises(ValueError, match=code):
            ceiling._decode_calibration_manifest(bundle, discovery=False)
    raw["bundle_tier"] = "phase_a_empirical"
    raw["bundle_sha256"] = canonical_bundle_sha256(raw)
    bundle.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration_bundle_phase_invalid"):
        ceiling._decode_calibration_manifest(bundle, discovery=False)


def test_typed_brief_trims_highlights_at_the_utf8_byte_limit() -> None:
    scenario = ceiling._Scenario(32, 8, Slot.of(20.0), Slot.of(50.0))
    cell = ceiling._CeilingCell("a3", 1, "colocated", scenario)
    ratio = Metric.present(1.0)
    row = ceiling._SkuComparison(cell, "a5", ratio, ratio, ratio)
    brief = ceiling._AgentBrief("模型", "sim-builtin-baseline", 0, 2, EMPTY_SLOT, 0)
    rows = [row.to_wire()]
    output = brief.to_wire([], rows)
    size = len(json.dumps(output, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    exact = replace(brief, model=brief.model + "x" * (8192 - size))
    assert replace(exact, model=exact.model[:-1]).to_wire([], rows)["sku_comparison_highlights"] == rows
    assert exact.to_wire([], rows)["sku_comparison_highlights"] == []
    assert rows == [row.to_wire()]


def _write_tiny_moe_mxfp_checkpoint(root: Path) -> Path:
    ckpt = root / "tiny_moe_w4a8_mxfp"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "vocab_size": 1024,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ckpt / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "model_quant_type": "W4A8_MXFP",
                "group_size": 32,
                "model.layers.0.self_attn.q_proj.weight": "W8A8_MXFP8",
                "model.layers.0.self_attn.k_proj.weight": "W8A8_MXFP8",
                "model.layers.0.self_attn.v_proj.weight": "W8A8_MXFP8",
                "model.layers.0.self_attn.o_proj.weight": "W8A8_MXFP8",
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
                "model.layers.0.mlp.experts.0.up_proj.weight": "W4A8_MXFP",
                "model.layers.0.mlp.experts.0.down_proj.weight": "W4A8_MXFP",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ckpt


@pytest.mark.case_timeout(90)
def test_ceiling_compare_preserves_valid_colocated_when_pd_cell_raises_modeling_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)

    # 1 die with compare_colocated_vs_pd: colocated succeeds while pd_disaggregated raises a real
    # ModelingError (pd_disaggregated_requires_at_least_two_devices:1). The colocated cell must survive.
    rc = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "compare_colocated_vs_pd",
        "--max-num-seqs", "2",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc == 0, capsys.readouterr()
    doc = json.loads(capsys.readouterr().out)
    assert doc["total_cells"] == 2
    assert doc["completed_cells"] == 2
    assert doc["feasible_cells"] == 1
    assert doc["errored_cells"] == 1
    assert doc["infeasible_cells"] == 0
    assert doc["budget_exhausted_cells"] == 0

    by_mode = {pt["deployment_mode"]: pt for pt in doc["points"]}
    assert by_mode["colocated"]["feasible"] is True
    assert by_mode["colocated"]["status"] == "feasible"
    assert by_mode["colocated"]["is_pareto_optimal"] is True
    assert by_mode["pd_disaggregated"]["feasible"] is False
    assert by_mode["pd_disaggregated"]["status"] == "modeling_error"
    assert by_mode["pd_disaggregated"]["budget_exhausted"] is False
    assert by_mode["pd_disaggregated"]["infeasible_reason"] == (
        "modeling_error:pd_disaggregated_requires_at_least_two_devices:1"
    )

    # Single-cell request failing with ModelingError still raises SIM_CEILING_SOLVE_FAILED (exit 2).
    rc_single = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "pd_disaggregated",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_single == 2
    assert "SIM_CEILING_SOLVE_FAILED" in capsys.readouterr().err

    # Multi-cell grid where ALL cells fail with ModelingError also raises SIM_CEILING_SOLVE_FAILED (exit 2).
    rc_all_err = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--skus", "Ascend910B4,Ascend910_9392",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "pd_disaggregated",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_all_err == 2
    assert "SIM_CEILING_SOLVE_FAILED" in capsys.readouterr().err


@pytest.mark.case_timeout(90)
def test_ceiling_distinguishes_budget_exhausted_infeasible_and_modeling_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _write_tiny_hf_checkpoint(tmp_path)

    # 1. Truly physics/SLO-infeasible cell (impossible 0.0001ms TPOT SLO) reports INFEASIBLE, not budget exhaustion.
    rc_inf = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "0.0001",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc_inf == 0, capsys.readouterr()
    inf_doc = json.loads(capsys.readouterr().out)
    assert inf_doc["feasible_cells"] == 0
    assert inf_doc["infeasible_cells"] == 1
    assert inf_doc["errored_cells"] == 0
    assert inf_doc["budget_exhausted_cells"] == 0
    assert "error_code" not in inf_doc
    assert inf_doc["points"][0]["status"] == "infeasible"
    assert inf_doc["points"][0]["budget_exhausted"] is False

    # 2. Tiny search budget triggers SIM_BUDGET_EXHAUSTED (ExitCode 3) with partial_coverage metadata.
    rc_budget = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16,256:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--budget-s", "0.000001",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc_budget == 3, capsys.readouterr()
    budget_doc = json.loads(capsys.readouterr().out)
    assert budget_doc["error_code"] == "SIM_BUDGET_EXHAUSTED"
    assert budget_doc["domain_outcome"] == "partial"
    assert budget_doc["budget_exceeded"] is True
    assert budget_doc["coverage_receipt"]["status"] == "partial_budget_exceeded"

    # 3. Direct typed report rendering clearly distinguishes all four point states in JSON, text, and Markdown.
    scenario = ceiling._Scenario(128, 16, EMPTY_SLOT, Slot.of(50.0))
    overlay = ceiling._CalibrationOverlay("Ascend950DT_9582")
    absent_f: Metric[float] = Metric.unobserved()
    absent_i: Metric[int] = Metric.unobserved()
    empty_metrics = ceiling._Metrics(absent_f, absent_f, absent_f, absent_f, absent_f, absent_f, absent_i)
    ok_metrics = ceiling._Metrics(
        Metric.present(12.0), Metric.present(8.0), Metric.present(100.0),
        Metric.present(800.0), absent_f, absent_f, Metric.present(4),
    )
    ok_pt = ceiling._CeilingPoint(
        ceiling._CeilingCell("Ascend950DT_9582", 8, "colocated", scenario),
        "colocated", True, EMPTY_SLOT, overlay, ceiling._Parallel(), ok_metrics,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro",
    )
    infeasible_pt = ceiling._CeilingPoint(
        ceiling._CeilingCell("Ascend950DT_9582", 4, "colocated", scenario),
        "colocated", False, Slot.of("tpot_sla"), overlay, ceiling._Parallel(), empty_metrics,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro",
    )
    budget_pt = ceiling._CeilingPoint(
        ceiling._CeilingCell("Ascend950DT_9582", 8, "pd_decode", scenario),
        "pd_decode", False, Slot.of("SIM_BUDGET_EXHAUSTED"), overlay, ceiling._Parallel(), empty_metrics,
        ceiling._CellMemory(EMPTY_SLOT, False), ceiling._Efficiency(EMPTY_SLOT),
        Slot.of(ceiling._PdAnalysis(EMPTY_SLOT)), "repro", budget_exhausted=True,
    )
    err_pt = ceiling._modeling_error_cell_point(
        ceiling._CeilingCell("Ascend950DT_9582", 8, "pd_disaggregated", scenario),
        ceiling._Calibration(overlay),
        ceiling.ModelingError("ep_expert_factorization_invalid:ep=2,expert_tp=1,expert_dp=1,plane=3"),
    )
    report = ceiling._summarize(
        model="test-model",
        requested_mode="compare_colocated_vs_pd",
        solve_mode="modeling",
        skus=("Ascend950DT_9582",),
        calibrations=(ceiling._Calibration(overlay),),
        total_cells=4,
        points=(ok_pt, infeasible_pt, budget_pt, err_pt),
        partial_coverage=Slot.of(ceiling._CeilingCoverageReceipt(4, 4, Slot.of(1.0), 1.0)),
        stdout_only=False,
    )
    wire = report.to_wire()
    assert wire["feasible_cells"] == 1
    assert wire["infeasible_cells"] == 1
    assert wire["budget_exhausted_cells"] == 1
    assert wire["errored_cells"] == 1
    wire_points = wire["points"]
    assert isinstance(wire_points, list)
    assert [pt["status"] for pt in wire_points if isinstance(pt, dict)] == [
        "feasible", "infeasible", "budget_exhausted", "modeling_error",
    ]

    txt = ceiling._render_ceiling_output(report, fmt="text")
    assert "SIM_BUDGET_EXHAUSTED | completed 4/4" in txt
    assert "INFEASIBLE (tpot_sla)" in txt
    assert "SIM_BUDGET_EXHAUSTED (search budget expired before convergence)" in txt
    assert "MODELING_ERROR (modeling_error:ep_expert_factorization_invalid:ep=2,expert_tp=1,expert_dp=1,plane=3)" in txt
    assert "INFEASIBLE (SIM_BUDGET_EXHAUSTED)" not in txt
    assert "INFEASIBLE (modeling_error:" not in txt

    md = ceiling._render_ceiling_output(report, fmt="md")
    assert "| YES |" in md
    assert "| INFEASIBLE (tpot_sla) |" in md
    assert "| SIM_BUDGET_EXHAUSTED |" in md
    assert "| ERROR (modeling_error:ep_expert_factorization_invalid:ep=2,expert_tp=1,expert_dp=1,plane=3) |" in md


def _write_tiny_moe_signed_w4a8_checkpoint(root: Path) -> Path:
    ckpt = root / "tiny_moe_signed_w4a8"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "vocab_size": 1024,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ckpt / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "model_quant_type": "W4A8_DYNAMIC",
                "group_size": 256,
                "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                "model.layers.0.self_attn.k_proj.weight": "W8A8_DYNAMIC",
                "model.layers.0.self_attn.v_proj.weight": "W8A8_DYNAMIC",
                "model.layers.0.self_attn.o_proj.weight": "W8A8_DYNAMIC",
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_DYNAMIC",
                "model.layers.0.mlp.experts.0.up_proj.weight": "W4A8_DYNAMIC",
                "model.layers.0.mlp.experts.0.down_proj.weight": "W4A8_DYNAMIC",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ckpt


@pytest.mark.case_timeout(90)
def test_w4a8_vs_mxfp4_checkpoint_mismatch_diagnostic_and_clean_a5_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.sim.frontend.driver import build_logical_graph
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
    from mindie_agent.sim.prediction.operators.grouped_moe.leaf import _expanded_int4_tiles
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.spec import (
        DecodeRequest,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimDiagnosticError,
        SimulationSpec,
    )

    ckpt = _write_tiny_moe_mxfp_checkpoint(tmp_path)

    # 1. Explicit signed INT4 / non-MXFP overrides AND incompatible all-MXFP4 override against a W4A8_MXFP
    #    checkpoint raise SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH and NEVER equate mxfp4 with w4a8_mxfp.
    for bad_quant in ("w4a8", "w4a8_dynamic", "int4", "w4a16", "w4a4", "w8a8", "mxfp4"):
        with pytest.raises(SimDiagnosticError) as exc_info:
            resolve_scenario(
                SimulationSpec(
                    model=str(ckpt),
                    hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
                    parallel=ParallelSpec(tp=2, dp=1, ep=2),
                    opt=OptimizationSpec(quant=bad_quant),
                    admission_tier="structural_probe",
                )
            )
        err = exc_info.value
        assert err.code == "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH"
        assert "linear=mxfp8, act=mxfp8, expert=mxfp4, scale=fp8_e8m0, group_size=32" in err.reason
        assert err.suggested_fix == "Omit --quant to auto-resolve from checkpoint or pass --quant w4a8_mxfp."
        assert "--quant mxfp4" not in err.suggested_fix
        if bad_quant in ("w4a8", "w4a8_dynamic"):
            assert "group_size=256" in err.reason

    # CLI `predict` and `ceiling` both fail fast with the explicit mismatch diagnostic (exit 2).
    rc_pred_bad = sim_cli_main([
        "predict", "--model", str(ckpt), "--hardware", "a5",
        "--tp", "2", "--dp", "1", "--ep", "2", "--bs", "4", "--ctx", "128",
        "--phase", "decode", "--quant", "w4a8", "--admission-tier", "structural_probe", "--format", "text",
    ])
    assert rc_pred_bad == 2
    pred_err = capsys.readouterr().err
    assert "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH" in pred_err
    assert "group_size=256" in pred_err and "group_size=32" in pred_err
    assert "--quant w4a8_mxfp" in pred_err and "--quant mxfp4" not in pred_err

    rc_ceil_bad = sim_cli_main([
        "ceiling", "--model", str(ckpt), "--hardware", "a5",
        "--devices-grid", "2", "--contexts", "128:16", "--tpot-grid", "50",
        "--deployment-mode", "pd_decode", "--quant", "w4a8", "--no-auto-calibration", "--format", "text",
    ])
    assert rc_ceil_bad == 2
    ceil_err = capsys.readouterr().err
    assert "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH" in ceil_err
    assert "--quant w4a8_mxfp" in ceil_err and "--quant mxfp4" not in ceil_err

    # Curated MXFP checkpoint also rejects signed INT4 aliases and incompatible all-MXFP4 cleanly.
    for bad_curated in ("w4a8", "int4", "w4a16", "mxfp4"):
        with pytest.raises(SimDiagnosticError) as curated_exc:
            resolve_scenario(
                SimulationSpec(
                    model="Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp",
                    hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
                    parallel=ParallelSpec(tp=8, dp=1, ep=8),
                    opt=OptimizationSpec(quant=bad_curated),
                    admission_tier="structural_probe",
                )
            )
        assert curated_exc.value.code == "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH"
        assert curated_exc.value.suggested_fix == (
            "Omit --quant to auto-resolve from checkpoint or pass --quant w4a8_mxfp."
        )

    # 1b. Reverse-direction mismatch: MXFP overrides against signed INT4/W4A8 (and W8A8) checkpoints are rejected.
    signed_ckpt = _write_tiny_moe_signed_w4a8_checkpoint(tmp_path)
    for bad_rev in ("mxfp4", "w4a8_mxfp", "w4a8_mxfp4", "mxfp8", "w8a8_mxfp8", "int4", "w4a16"):
        with pytest.raises(SimDiagnosticError) as rev_exc:
            resolve_scenario(
                SimulationSpec(
                    model=str(signed_ckpt),
                    hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
                    parallel=ParallelSpec(tp=2, dp=1, ep=2),
                    opt=OptimizationSpec(quant=bad_rev),
                    admission_tier="structural_probe",
                )
            )
        assert rev_exc.value.code == "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH"
        assert rev_exc.value.suggested_fix == (
            "Omit --quant to auto-resolve from checkpoint or pass --quant w4a8."
        )

    # Curated signed INT4 checkpoint also rejects MXFP overrides cleanly.
    for bad_rev_curated in ("mxfp4", "w4a8_mxfp"):
        with pytest.raises(SimDiagnosticError) as rev_cur_exc:
            resolve_scenario(
                SimulationSpec(
                    model="Eco-Tech/DeepSeek-V3.2-Exp-w4a8-mtp-QuaRot",
                    hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
                    parallel=ParallelSpec(tp=8, dp=1, ep=8),
                    opt=OptimizationSpec(quant=bad_rev_curated),
                    admission_tier="structural_probe",
                )
            )
        assert rev_cur_exc.value.code == "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH"
        assert "--quant w4a8." in rev_cur_exc.value.suggested_fix

    # Matching signed overrides (--quant omitted vs w4a8 vs w4a8_dynamic) resolve identically on signed checkpoint.
    signed_auto = resolve_scenario(
        SimulationSpec(
            model=str(signed_ckpt),
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
            parallel=ParallelSpec(tp=2, dp=1, ep=2),
            admission_tier="structural_probe",
        )
    )
    for matching_signed in ("w4a8", "w4a8_dynamic"):
        signed_explicit = resolve_scenario(
            SimulationSpec(
                model=str(signed_ckpt),
                hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
                parallel=ParallelSpec(tp=2, dp=1, ep=2),
                opt=OptimizationSpec(quant=matching_signed),
                admission_tier="structural_probe",
            )
        )
        assert signed_explicit.quant == signed_auto.quant
        assert signed_explicit.model_spec.quant == signed_auto.model_spec.quant

    # 2. Omitting --quant and passing exact matching aliases (--quant w4a8_mxfp, w4a8_mxfp4, w4a8-mxfp)
    #    resolve to IDENTICAL precision on A5.
    scen_auto = resolve_scenario(
        SimulationSpec(
            model=str(ckpt),
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
            parallel=ParallelSpec(tp=2, dp=1, ep=2),
            admission_tier="structural_probe",
        )
    )
    assert scen_auto.quant.quant_method == "w4a8_mxfp"
    assert scen_auto.quant.weight_dtype == "fp8_e4m3"
    assert scen_auto.quant.quant_activation_dtype == "fp8_e4m3"
    assert scen_auto.quant.expert_weight_dtype == "mxfp4"
    assert scen_auto.quant.weight_bytes_per_elem == 1.0
    assert scen_auto.quant.expert_weight_bytes_per_elem == pytest.approx(0.53125)
    assert scen_auto.model_spec.quant.present
    assert scen_auto.model_spec.quant.value.expert_block == 32
    assert scen_auto.model_spec.quant.value.scale_format == "fp8_e8m0"

    for exact_alias in ("w4a8_mxfp", "w4a8-mxfp", "w4a8_mxfp4"):
        scen_explicit = resolve_scenario(
            SimulationSpec(
                model=str(ckpt),
                hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
                parallel=ParallelSpec(tp=2, dp=1, ep=2),
                opt=OptimizationSpec(quant=exact_alias),
                admission_tier="structural_probe",
            )
        )
        assert scen_explicit.quant == scen_auto.quant
        assert scen_explicit.model_spec.quant == scen_auto.model_spec.quant

    # Frontend direct mismatch guard also catches int4, w4a16, mxfp4, and reverse MXFP overrides.
    step_auto = resolve_step(scen_auto, DecodeRequest(bs=4, ctx=128))
    for bad_fe_quant in ("w4a8", "int4", "w4a16", "mxfp4"):
        mutated_scen = replace(scen_auto, spec=replace(scen_auto.spec, opt=OptimizationSpec(quant=bad_fe_quant)))
        mutated_step = replace(step_auto, scenario=mutated_scen)
        with pytest.raises(ModelingError, match="quant_checkpoint_mismatch:"):
            build_logical_graph(mutated_step)

    step_signed = resolve_step(signed_auto, DecodeRequest(bs=4, ctx=128))
    for bad_rev_fe in ("mxfp4", "w4a8_mxfp"):
        mutated_signed = replace(signed_auto, spec=replace(signed_auto.spec, opt=OptimizationSpec(quant=bad_rev_fe)))
        mutated_signed_step = replace(step_signed, scenario=mutated_signed)
        with pytest.raises(ModelingError, match="quant_checkpoint_mismatch:"):
            build_logical_graph(mutated_signed_step)

    # 3. Omitting --quant and passing --quant w4a8_mxfp produce identical predict latency on A5.
    spans: list[float] = []
    for opt_quant in (None, "w4a8_mxfp"):
        pred_argv = [
            "predict", "--model", str(ckpt), "--hardware", "a5",
            "--tp", "2", "--dp", "1", "--ep", "2", "--bs", "4", "--ctx", "128",
            "--phase", "decode", "--admission-tier", "structural_probe", "--format", "json",
        ]
        if opt_quant is not None:
            pred_argv += ["--quant", opt_quant]
        rc_ok = sim_cli_main(pred_argv)
        assert rc_ok == 0, capsys.readouterr()
        pred_doc = json.loads(capsys.readouterr().out)
        assert pred_doc["span_ns"] > 0
        spans.append(float(pred_doc["span_ns"]))
    assert spans[0] == spans[1]

    rc_ceil_ok = sim_cli_main([
        "ceiling", "--model", str(ckpt), "--hardware", "a5",
        "--devices-grid", "2", "--contexts", "128:16", "--tpot-grid", "50",
        "--deployment-mode", "pd_decode", "--max-num-seqs", "2",
        "--no-auto-calibration", "--format", "json",
    ])
    assert rc_ceil_ok == 0, capsys.readouterr()
    ceil_doc = json.loads(capsys.readouterr().out)
    assert ceil_doc["feasible_cells"] == 1

    # 4. Real signed INT8xINT4 kernel guard grouped_s8s4_requires_group_256 remains intact.
    bad_s8s4 = MatrixKernelSpec(
        m=16, n=128, k=512,
        dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4,
        output_dtype=DTypeCode.BF16, compute_dtype=DTypeCode.INT8,
    )
    with pytest.raises(ModelingError, match="grouped_s8s4_requires_group_256"):
        _expanded_int4_tiles(bad_s8s4, GroupedMatrixParams(), live=16, a4w4=False, groups=4)


@pytest.mark.case_timeout(90)
def test_ceiling_p1_2_partial_incumbents_pd_recommendation_and_sku_diagnostic_isolation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.core.outcome import ExitCode
    from mindie_agent.sim.solve import solve_deployment_typed

    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    solved_base = solve_deployment_typed(
        str(ckpt),
        "Ascend910B4",
        num_devices=1,
        prompt_tokens=128,
        output_tokens=16,
        tpot_slo_ms=50.0,
        deployment_mode="colocated",
        max_sequences_per_dp=2,
        mode="modeling",
        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    assert solved_base.feasible is True
    assert solved_base.domain_outcome == "ok"

    scenario = ceiling._Scenario(128, 16, EMPTY_SLOT, Slot.of(50.0))
    cell = ceiling._CeilingCell("Ascend910B4", 1, "colocated", scenario)
    overlay = ceiling._CalibrationOverlay("Ascend910B4")
    cal = ceiling._Calibration(overlay)

    # (a) Feasible incumbent with rss_capped OR pending_winner_materialization MUST preserve the incumbent
    #     with explicit partial status and ExitCode.DOMAIN_GATE_3 (3), never complete with exit 0.
    rss_capped_solved = replace(
        solved_base,
        coverage_receipt=replace(solved_base.coverage_receipt, status="rss_capped"),
    )
    pending_mat_solved = replace(solved_base, pending_winner_materialization=1)

    for label, partial_solved, expected_reason in (
        ("rss_capped", rss_capped_solved, "rss_capped"),
        ("pending_winner_materialization", pending_mat_solved, "pending_winner_materialization"),
    ):
        assert partial_solved.feasible is True
        assert partial_solved.domain_outcome == "partial"
        pt = ceiling._project_cell_point(cell, cal, partial_solved)
        assert pt.feasible is True, label
        assert pt.is_partial is True, label
        assert pt.cell_status is ceiling._CellStatus.PARTIAL, label
        assert pt.resolved_domain_outcome == "partial", label
        assert pt.error_code == Slot.of("SIM_BUDGET_EXHAUSTED"), label
        assert pt.metrics.goodput_output_tps_per_die.status == "present", label
        pt_wire = pt.to_wire()
        assert pt_wire["status"] == "partial"
        assert pt_wire["feasible"] is True
        assert pt_wire["partial"] is True
        assert pt_wire["domain_outcome"] == "partial"
        assert pt_wire["error_code"] == "SIM_BUDGET_EXHAUSTED"

        report = ceiling._summarize(
            model=str(ckpt),
            requested_mode="colocated",
            solve_mode="modeling",
            skus=("Ascend910B4",),
            calibrations=(cal,),
            total_cells=1,
            points=(pt,),
            partial_coverage=EMPTY_SLOT,
            stdout_only=False,
        )
        outcome = ceiling._finalize_ceiling_outcome(report, fmt="json")
        assert outcome.exit_code == ExitCode.DOMAIN_GATE_3, label
        assert outcome.domain_error_code == "SIM_BUDGET_EXHAUSTED", label
        assert outcome.payload["domain_outcome"] == "partial"
        assert outcome.payload["error_code"] == "SIM_BUDGET_EXHAUSTED"
        assert outcome.payload["feasible_cells"] == 1
        assert outcome.payload["partial_cells"] == 1

        txt = ceiling._render_ceiling_output(report, fmt="text")
        assert f"PARTIAL ({expected_reason})" in txt
        assert "SIM_BUDGET_EXHAUSTED | completed 1/1" in txt
        md = ceiling._render_ceiling_output(report, fmt="md")
        assert f"| PARTIAL ({expected_reason}) |" in md
        assert "| YES |" not in md

    # (b) pd_recommended MUST NEVER be True when colocated baseline is unresolved (modeling_error,
    #     budget_exhausted, or partial), and MUST be True only when colocated was genuinely solved
    #     (physics-infeasible or lower-goodput complete feasible).
    absent_f: Metric[float] = Metric.unobserved()
    absent_i: Metric[int] = Metric.unobserved()
    empty_m = ceiling._Metrics(absent_f, absent_f, absent_f, absent_f, absent_f, absent_f, absent_i)
    m_low = ceiling._Metrics(
        Metric.present(10.0), Metric.present(8.0), Metric.present(80.0),
        Metric.present(640.0), absent_f, absent_f, Metric.present(4),
    )
    m_high = ceiling._Metrics(
        Metric.present(10.0), Metric.present(8.0), Metric.present(140.0),
        Metric.present(1120.0), absent_f, absent_f, Metric.present(4),
    )
    coloc_cell = ceiling._CeilingCell("Ascend950DT_9582", 8, "colocated", scenario)
    pd_cell = ceiling._CeilingCell("Ascend950DT_9582", 8, "pd_disaggregated", scenario)
    ov_a5 = ceiling._CalibrationOverlay("Ascend950DT_9582")
    cal_a5 = ceiling._Calibration(ov_a5)
    pd_good = ceiling._CeilingPoint(
        pd_cell, "pd_disaggregated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_high,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT),
        Slot.of(ceiling._PdAnalysis(EMPTY_SLOT)), "repro-pd",
    )

    base_modeling_err = ceiling._modeling_error_cell_point(
        coloc_cell, cal_a5, ceiling.ModelingError("colocated_op_unsupported"),
    )
    base_budget = ceiling._CeilingPoint(
        coloc_cell, "colocated", False, Slot.of("SIM_BUDGET_EXHAUSTED"), ov_a5, ceiling._Parallel(), empty_m,
        ceiling._CellMemory(EMPTY_SLOT, False), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-c",
        budget_exhausted=True, partial=True,
    )
    base_partial = ceiling._CeilingPoint(
        coloc_cell, "colocated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_low,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-c",
        partial=True, coverage_status="rss_capped",
    )
    base_infeasible = ceiling._CeilingPoint(
        coloc_cell, "colocated", False, Slot.of("tpot_sla"), ov_a5, ceiling._Parallel(), empty_m,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-c",
    )
    base_feasible_lower = ceiling._CeilingPoint(
        coloc_cell, "colocated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_low,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-c",
    )
    base_feasible_higher = ceiling._CeilingPoint(
        coloc_cell, "colocated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_high,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-c",
    )

    for case_name, base_pt, expected_rec in (
        ("modeling_error_base", base_modeling_err, False),
        ("budget_exhausted_base", base_budget, False),
        ("partial_base", base_partial, False),
        ("physics_infeasible_base", base_infeasible, True),
        ("complete_lower_feasible_base", base_feasible_lower, True),
        ("complete_higher_feasible_base", base_feasible_higher, False),
    ):
        _, comps = ceiling.enrich_pd_vs_colocated_analysis((base_pt, pd_good))
        assert len(comps) == 1, case_name
        assert comps[0].recommended is expected_rec, case_name

    # (c) Multi-SKU A3/A5 grid isolates SKU-specific SIM_RESOLVE_QUANT_ISA_UNSUPPORTED on A3 while
    #     preserving the valid A5 cell; single-SKU A3 and global invalid inputs still fail fast (exit 2).
    rc_grid = sim_cli_main([
        "ceiling",
        "--model", "deepseek-v3",
        "--layers", "1",
        "--skus", "Ascend910_9362,Ascend950DT_9582",
        "--devices-grid", "2",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "pd_decode",
        "--quant", "mxfp8_mxfp4",
        "--max-num-seqs", "2",
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc_grid == 0, capsys.readouterr()
    grid_doc = json.loads(capsys.readouterr().out)
    assert grid_doc["total_cells"] == 2
    assert grid_doc["completed_cells"] == 2
    assert grid_doc["feasible_cells"] == 1
    assert grid_doc["errored_cells"] == 1
    by_sku = {pt["sku"]: pt for pt in grid_doc["points"]}
    assert by_sku["Ascend910_9362"]["feasible"] is False
    assert by_sku["Ascend910_9362"]["status"] == "modeling_error"
    assert by_sku["Ascend910_9362"]["error_code"] == "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"
    assert by_sku["Ascend950DT_9582"]["feasible"] is True
    assert by_sku["Ascend950DT_9582"]["status"] == "feasible"
    assert by_sku["Ascend950DT_9582"]["is_pareto_optimal"] is True

    # Single-SKU A3 with A5-only quant still fails fast with SIM_RESOLVE_QUANT_ISA_UNSUPPORTED (exit 2).
    rc_a3_only = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910_9362",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--quant", "mxfp8_mxfp4",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_a3_only == 2
    assert "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED" in capsys.readouterr().err

    # Multi-SKU A2/A3 where ALL SKUs fail ISA check still fails fast with SIM_RESOLVE_QUANT_ISA_UNSUPPORTED (exit 2).
    rc_all_isa_fail = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--skus", "Ascend910B4,Ascend910_9362",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--quant", "mxfp8_mxfp4",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_all_isa_fail == 2
    assert "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED" in capsys.readouterr().err

    # Global invalid quant preset on A3/A5 grid still fails fast with exit 2 (not isolated per cell).
    rc_global_bad = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--skus", "Ascend910_9362,Ascend950DT_9582",
        "--devices-grid", "1",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--quant", "bogus_quant_recipe",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_global_bad == 2
    assert "SIM_SPEC_INVALID_VALUE" in capsys.readouterr().err

    # Global checkpoint quant mismatch on A3/A5 grid also fails fast with exit 2 (not isolated per cell).
    mxfp_ckpt = _write_tiny_moe_mxfp_checkpoint(tmp_path)
    rc_global_mismatch = sim_cli_main([
        "ceiling",
        "--model", str(mxfp_ckpt),
        "--skus", "Ascend910_9362,Ascend950DT_9582",
        "--devices-grid", "2",
        "--contexts", "128:16",
        "--tpot-grid", "50",
        "--deployment-mode", "pd_decode",
        "--quant", "w4a8",
        "--no-auto-calibration",
        "--format", "text",
    ])
    assert rc_global_mismatch == 2
    assert "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH" in capsys.readouterr().err


def _write_tiny_moe_fp8_linear_mxfp4_expert_checkpoint(root: Path) -> Path:
    ckpt = root / "tiny_moe_fp8_linear_mxfp4_expert"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "vocab_size": 1024,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ckpt / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "model_quant_type": "W4A8_MXFP",
                "model.layers.0.self_attn.q_proj.weight": "FP8_DYNAMIC",
                "model.layers.0.self_attn.k_proj.weight": "FP8_DYNAMIC",
                "model.layers.0.self_attn.v_proj.weight": "FP8_DYNAMIC",
                "model.layers.0.self_attn.o_proj.weight": "FP8_DYNAMIC",
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
                "model.layers.0.mlp.experts.0.up_proj.weight": "W4A8_MXFP",
                "model.layers.0.mlp.experts.0.down_proj.weight": "W4A8_MXFP",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return ckpt


@pytest.mark.case_timeout(90)
def test_p1_1_mixed_fp8_dynamic_linear_mxfp4_expert_rejects_w4a8_mxfp_and_reconciles_recommendations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-1: Independent linear/expert signatures catch scale/group mismatches and never recommend inconsistent presets."""
    from mindie_agent.sim.catalog.quant import lookup_quant_recipe
    from mindie_agent.sim.frontend.driver import build_logical_graph
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.resolve.contracts import QuantRequest
    from mindie_agent.sim.resolve.scenario import detect_checkpoint_quant_mismatch
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.spec import (
        DecodeRequest,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimDiagnosticError,
        SimulationSpec,
    )

    mixed_ckpt = _write_tiny_moe_fp8_linear_mxfp4_expert_checkpoint(tmp_path)

    # 1. FP8_DYNAMIC (FP32 block-128) linears + W4A8_MXFP (E8M0 group-32) experts MUST reject --quant w4a8_mxfp
    #    (and mxfp8_mxfp4, mxfp4, fp8, w4a8) because linear scale/grouping semantics differ, and MUST NOT suggest
    #    --quant w4a8_mxfp or --quant mxfp8_mxfp4 in suggested_fix!
    for bad_quant in ("w4a8_mxfp", "w4a8_mxfp4", "mxfp8_mxfp4", "mxfp4", "fp8", "w4a8"):
        with pytest.raises(SimDiagnosticError) as exc_info:
            resolve_scenario(
                SimulationSpec(
                    model=str(mixed_ckpt),
                    hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
                    parallel=ParallelSpec(tp=2, dp=1, ep=2),
                    opt=OptimizationSpec(quant=bad_quant),
                    admission_tier="structural_probe",
                )
            )
        err = exc_info.value
        assert err.code == "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH", bad_quant
        assert "linear=[weight=fp8_e4m3, act=fp8_e4m3, scale=fp32, group_size=128]" in err.reason, bad_quant
        assert "expert=[weight=mxfp4, act=mxfp8, scale=fp8_e8m0, group_size=32]" in err.reason, bad_quant
        assert err.suggested_fix == "Omit --quant to auto-resolve from checkpoint.", bad_quant

    # 2. Checkpoint auto-resolution (omitting --quant) succeeds cleanly and preserves independent linear/expert methods.
    scen_auto = resolve_scenario(
        SimulationSpec(
            model=str(mixed_ckpt),
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
            parallel=ParallelSpec(tp=2, dp=1, ep=2),
            admission_tier="structural_probe",
        )
    )
    assert scen_auto.model_spec.quant.present
    assert scen_auto.model_spec.quant.value.scale_format == "fp32"
    assert scen_auto.model_spec.quant.value.weight_block == (128, 128)
    assert scen_auto.model_spec.quant.value.for_category("routed_expert").scale_format == "fp8_e8m0"
    assert scen_auto.model_spec.quant.value.for_category("routed_expert").expert_block == 32

    step_auto = resolve_step(scen_auto, DecodeRequest(bs=4, ctx=128))
    built = build_logical_graph(step_auto)
    _, rank0_ops = built.nodes_by_rank[0]
    methods = {op.op_id: op.quant.linear_method.value for op in rank0_ops if op.quant.linear_method.present}
    assert methods["s0.l0.qkv"] == "fp8"
    assert methods["s0.l0.o_proj"] == "fp8"
    assert methods["s0.l0.expert_up"] == "mx_fp4"
    assert methods["s0.l0.expert_down"] == "mx_fp4"

    # Frontend direct mismatch guard also catches --quant w4a8_mxfp and --quant mxfp8_mxfp4 on the mixed checkpoint.
    for bad_fe in ("w4a8_mxfp", "mxfp8_mxfp4"):
        mutated = replace(step_auto, scenario=replace(scen_auto, spec=replace(scen_auto.spec, opt=OptimizationSpec(quant=bad_fe))))
        with pytest.raises(ModelingError, match="quant_checkpoint_mismatch:"):
            build_logical_graph(mutated)

    # CLI predict succeeds without --quant and rejects --quant w4a8_mxfp with exit 2.
    rc_ok = sim_cli_main([
        "predict", "--model", str(mixed_ckpt), "--hardware", "a5",
        "--tp", "2", "--dp", "1", "--ep", "2", "--bs", "4", "--ctx", "128",
        "--phase", "decode", "--admission-tier", "structural_probe", "--format", "json",
    ])
    assert rc_ok == 0, capsys.readouterr()
    assert float(json.loads(capsys.readouterr().out)["span_ns"]) > 0

    rc_bad = sim_cli_main([
        "predict", "--model", str(mixed_ckpt), "--hardware", "a5",
        "--tp", "2", "--dp", "1", "--ep", "2", "--bs", "4", "--ctx", "128",
        "--phase", "decode", "--quant", "w4a8_mxfp", "--admission-tier", "structural_probe", "--format", "text",
    ])
    assert rc_bad == 2
    err_txt = capsys.readouterr().err
    assert "SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH" in err_txt
    assert "group_size=128" in err_txt and "group_size=32" in err_txt

    # 3. Same-scale group_size difference (E8M0 128x128 block-FP8 linears + MXFP4 group-32 experts) rejects w4a8_mxfp.
    e8m0_block128 = QuantSpec(
        name="FP8_DYNAMIC+MXFP4_EXPERTS",
        weight_format="fp8_e4m3",
        activation_format="fp8_e4m3",
        expert_weight_format="mxfp4",
        weight_block=(128, 128),
        expert_block=32,
        scale_format="fp8_e8m0",
        scale_bytes=1.0,
    )
    blk_mm = detect_checkpoint_quant_mismatch(
        QuantRequest.from_options(OptimizationSpec(quant="w4a8_mxfp")), e8m0_block128, "w4a8_mxfp",
    )
    assert blk_mm.present
    assert "group_size=128" in blk_mm.value.reason
    assert blk_mm.value.suggested_fix == "Omit --quant to auto-resolve from checkpoint."

    # 4. Reconciled mxfp4 activation precision:
    #    - All-MXFP4 + FP8-activation checkpoint never recommends inconsistent `--quant mxfp4` while protocol differs.
    #    - W4A4_MXFP4 (FP4 activations) rejects `--quant mxfp4` (FP8 catalog activations) and recommends `--quant w4a4_mxfp4`.
    mxfp4_fp8act_spec = lookup_quant_recipe("mxfp4").value.spec
    mm_mxfp4_vs_w4a8 = detect_checkpoint_quant_mismatch(
        QuantRequest.from_options(OptimizationSpec(quant="w4a8")), mxfp4_fp8act_spec, "w4a8",
    )
    assert mm_mxfp4_vs_w4a8.present
    assert "--quant mxfp4" not in mm_mxfp4_vs_w4a8.value.suggested_fix
    assert mm_mxfp4_vs_w4a8.value.suggested_fix == "Omit --quant to auto-resolve from checkpoint."

    w4a4_mxfp4_spec = lookup_quant_recipe("w4a4_mxfp4").value.spec
    mm_mxfp4_on_w4a4 = detect_checkpoint_quant_mismatch(
        QuantRequest.from_options(OptimizationSpec(quant="mxfp4")), w4a4_mxfp4_spec, "mxfp4",
    )
    assert mm_mxfp4_on_w4a4.present
    assert mm_mxfp4_on_w4a4.value.suggested_fix == (
        "Omit --quant to auto-resolve from checkpoint or pass --quant w4a4_mxfp4."
    )


@pytest.mark.case_timeout(90)
def test_p1_2_partial_pd_incumbent_not_recommended_and_standalone_agent_brief_marks_partial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-2: Partial rss_capped PD incumbent (110) vs completed colocated (100) must NOT set pd_recommended or unqualified best_recommendation."""
    from mindie_agent.core.outcome import ExitCode

    scenario = ceiling._Scenario(128, 16, EMPTY_SLOT, Slot.of(50.0))
    ov_a5 = ceiling._CalibrationOverlay("Ascend950DT_9582")
    cal_a5 = ceiling._Calibration(ov_a5)
    absent_f: Metric[float] = Metric.unobserved()
    absent_i: Metric[int] = Metric.unobserved()
    empty_m = ceiling._Metrics(absent_f, absent_f, absent_f, absent_f, absent_f, absent_f, absent_i)
    m_coloc_100 = ceiling._Metrics(
        Metric.present(12.0), Metric.present(8.0), Metric.present(100.0),
        Metric.present(800.0), absent_f, absent_f, Metric.present(4),
    )
    m_pd_110 = ceiling._Metrics(
        Metric.present(10.0), Metric.present(7.5), Metric.present(110.0),
        Metric.present(880.0), absent_f, absent_f, Metric.present(4),
    )

    coloc_cell = ceiling._CeilingCell("Ascend950DT_9582", 8, "colocated", scenario)
    pd_cell = ceiling._CeilingCell("Ascend950DT_9582", 8, "pd_disaggregated", scenario)
    coloc_done = ceiling._CeilingPoint(
        coloc_cell, "colocated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_coloc_100,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-coloc",
    )
    coloc_infeasible = ceiling._CeilingPoint(
        coloc_cell, "colocated", False, Slot.of("tpot_sla"), ov_a5, ceiling._Parallel(), empty_m,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT), EMPTY_SLOT, "repro-coloc-inf",
    )
    pd_rss_capped = ceiling._CeilingPoint(
        pd_cell, "pd_disaggregated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_pd_110,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT),
        Slot.of(ceiling._PdAnalysis(EMPTY_SLOT)), "repro-pd-partial",
        partial=True, error_code=Slot.of("SIM_BUDGET_EXHAUSTED"), coverage_status="rss_capped",
    )
    pd_pending_mat = ceiling._CeilingPoint(
        pd_cell, "pd_disaggregated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_pd_110,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT),
        Slot.of(ceiling._PdAnalysis(EMPTY_SLOT)), "repro-pd-pending",
        partial=True, error_code=Slot.of("SIM_BUDGET_EXHAUSTED"),
        coverage_status="complete", pending_winner_materialization=1,
    )
    pd_done = ceiling._CeilingPoint(
        pd_cell, "pd_disaggregated", True, EMPTY_SLOT, ov_a5, ceiling._Parallel(), m_pd_110,
        ceiling._CellMemory(EMPTY_SLOT, True), ceiling._Efficiency(EMPTY_SLOT),
        Slot.of(ceiling._PdAnalysis(EMPTY_SLOT)), "repro-pd-done",
    )

    # 1. Partial PD candidate (rss_capped or pending_winner_materialization) MUST NEVER set pd_recommended=True,
    #    even when beating completed colocated (110 vs 100) or when colocated is physics-infeasible!
    for label, base_pt, pd_pt, expected_rec in (
        ("completed_coloc_vs_rss_capped_pd", coloc_done, pd_rss_capped, False),
        ("infeasible_coloc_vs_rss_capped_pd", coloc_infeasible, pd_rss_capped, False),
        ("completed_coloc_vs_pending_mat_pd", coloc_done, pd_pending_mat, False),
        ("completed_coloc_vs_completed_pd", coloc_done, pd_done, True),
    ):
        _, comps = ceiling.enrich_pd_vs_colocated_analysis((base_pt, pd_pt))
        assert len(comps) == 1, label
        assert comps[0].recommended is expected_rec, label

    # 2. Full report + standalone agent_brief for completed colocated (100) + rss_capped PD incumbent (110):
    #    - ExitCode.DOMAIN_GATE_3 (3)
    #    - pd_recommended is False
    #    - standalone agent_brief sets best_recommendation=None and exports partial_incumbent with explicit partial metadata!
    partial_report = ceiling._summarize(
        model="test-model",
        requested_mode="compare_colocated_vs_pd",
        solve_mode="modeling",
        skus=("Ascend950DT_9582",),
        calibrations=(cal_a5,),
        total_cells=2,
        points=(coloc_done, pd_rss_capped),
        partial_coverage=EMPTY_SLOT,
        stdout_only=False,
    )
    partial_outcome = ceiling._finalize_ceiling_outcome(partial_report, fmt="json")
    assert partial_outcome.exit_code == ExitCode.DOMAIN_GATE_3
    pd_rows = partial_outcome.payload["pd_vs_colocated"]
    assert isinstance(pd_rows, list) and len(pd_rows) == 1
    assert isinstance(pd_rows[0], dict) and pd_rows[0]["pd_recommended"] is False

    brief = partial_outcome.payload["agent_brief"]
    assert isinstance(brief, dict)
    assert brief["best_recommendation"] is None
    assert brief["partial"] is True
    assert brief["domain_outcome"] == "partial"
    assert brief["recommendation_status"] == "partial_unconverged"
    assert brief["coverage_status"] == "rss_capped"
    assert brief["error_code"] == "SIM_BUDGET_EXHAUSTED"
    assert brief["partial_cells"] == 1
    incumbent = brief["partial_incumbent"]
    assert isinstance(incumbent, dict)
    assert incumbent["deployment_mode"] == "pd_disaggregated"
    assert incumbent["status"] == "partial"
    assert incumbent["partial"] is True
    assert incumbent["coverage_status"] == "rss_capped"
    assert incumbent["pending_winner_materialization"] == 0
    assert incumbent["error_code"] == "SIM_BUDGET_EXHAUSTED"
    assert incumbent["goodput_output_tps_per_die"] == 110.0
    brief_pd = brief["pd_vs_colocated_highlights"]
    assert isinstance(brief_pd, list) and len(brief_pd) == 1
    assert isinstance(brief_pd[0], dict) and brief_pd[0]["pd_recommended"] is False

    # 3. Converged pair emits resolved best_recommendation, partial=False, partial_incumbent=None, pd_recommended=True.
    done_report = ceiling._summarize(
        model="test-model",
        requested_mode="compare_colocated_vs_pd",
        solve_mode="modeling",
        skus=("Ascend950DT_9582",),
        calibrations=(cal_a5,),
        total_cells=2,
        points=(coloc_done, pd_done),
        partial_coverage=EMPTY_SLOT,
        stdout_only=False,
    )
    done_outcome = ceiling._finalize_ceiling_outcome(done_report, fmt="json")
    assert done_outcome.exit_code == ExitCode.OK
    done_brief = done_outcome.payload["agent_brief"]
    assert isinstance(done_brief, dict)
    assert done_brief["partial"] is False
    assert done_brief["domain_outcome"] == "ok"
    assert done_brief["recommendation_status"] == "resolved"
    assert done_brief["partial_incumbent"] is None
    assert isinstance(done_brief["best_recommendation"], dict)
    assert done_brief["best_recommendation"]["deployment_mode"] == "pd_disaggregated"
    done_pd = done_brief["pd_vs_colocated_highlights"]
    assert isinstance(done_pd, list) and isinstance(done_pd[0], dict) and done_pd[0]["pd_recommended"] is True

    # 4. Standalone --agent-brief-out file written during a budget-exhausted CLI run also exposes partial metadata.
    ckpt = _write_tiny_hf_checkpoint(tmp_path)
    brief_file = tmp_path / "partial_agent_brief.json"
    rc_part = sim_cli_main([
        "ceiling",
        "--model", str(ckpt),
        "--hardware", "Ascend910B4",
        "--devices-grid", "1",
        "--contexts", "128:16,256:16",
        "--tpot-grid", "50",
        "--deployment-mode", "colocated",
        "--max-num-seqs", "2",
        "--budget-s", "0.000001",
        "--agent-brief-out", str(brief_file),
        "--no-auto-calibration",
        "--format", "json",
    ])
    assert rc_part == 3, capsys.readouterr()
    capsys.readouterr()
    exported_brief = json.loads(brief_file.read_text(encoding="utf-8"))
    assert exported_brief["best_recommendation"] is None
    assert exported_brief["partial"] is True
    assert exported_brief["domain_outcome"] == "partial"
    assert exported_brief["recommendation_status"] == "partial_unconverged"
    assert exported_brief["error_code"] == "SIM_BUDGET_EXHAUSTED"
