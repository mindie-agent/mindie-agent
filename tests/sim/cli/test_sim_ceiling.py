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
