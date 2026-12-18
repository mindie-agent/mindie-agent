# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline work orders from the packaged HF configs, real calibrations and ModelSlim fields."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import (
    ABLATION_PIPES,
    CANONICAL_SKUS,
    SCAFFOLD_SKUS,
    GateCode,
    Regime,
    ScheduleStatus,
    StrategyKind,
    resolve_scaffold_sku,
    resolve_sku_profile,
)
from mindie_agent.core.outcome import ExitCode
from mindie_agent.integrations.kernel_bridge import silicon_peaks
from mindie_agent.kernel.evaluate import ONE_SIDED_OVERLAP_CEILING, evaluate_schedules
from mindie_agent.kernel.model_config import Attention, FeedForward, RegionKind, inspect_model
from mindie_agent.kernel.region_math import Workload
from mindie_agent.kernel.scaffold import (
    SCAFFOLD_OWNERSHIP_MANIFEST,
    analyze_trace_hotspots,
    build_plan,
    scaffold,
    scaffold_batch,
)

from .records import SOURCE, run

CONFIGS = Path(__file__).resolve().parents[2] / "mindie_agent/sim/_data/model_configs"
A5 = "Ascend950DT_9582"


def _config(name: str) -> dict:
    return json.loads((CONFIGS / f"{name}.json").read_bytes())


@pytest.mark.parametrize(("name", "layers"), (
    ("qwen4-35b-a3b", {"moe": 40, "gdn": 30, "qsa": 10}),
    ("qwen3.8-27b", {"dense": 64, "gdn": 48, "full_attention": 16}),
    ("qwen3-30b-a3b", {"moe": 48, "full_attention": 48}),
    ("qwen3-32b", {"dense": 64, "full_attention": 64}),
    ("deepseek-v3", {"moe": 58, "dense": 3, "mla": 61}),
    ("deepseek-v4.1-flash", {"moe": 40, "mla": 2, "sparse_mla": 38}),
    ("kimi-k3.1", {"moe": 92, "dense": 1, "kda": 69, "sparse_mla": 24}),
    ("minimax-m3", {"moe": 57, "dense": 3, "full_attention": 3, "sparse_attention": 57}),
    ("glm-5.3-flash", {"moe": 42, "dense": 3, "kda": 34, "sparse_mla": 11}),
))
def test_layer_partitions_use_geometry_and_ownership(name, layers):
    cfg = _config(name)
    architecture = inspect_model(cfg, {})
    assert Counter(g.shape.kind for g in architecture.groups for _ in g.layer_ids) == layers
    # No model-name switches, including for nested multimodal text configurations.
    assert inspect_model(dict(cfg, model_type="example"), {}).groups == architecture.groups


@pytest.mark.parametrize("sku", SCAFFOLD_SKUS)
def test_calibrated_plans_for_all_packaged_configs_and_both_phases(sku):
    peaks = silicon_peaks(sku)
    assert peaks.sku == sku and len(peaks.calibration_sha256) == 64
    assert peaks.hbm_bytes_per_s == (4e12 if sku == A5 else 1.6e12)
    assert peaks.aic_count == {A5: 32, "Ascend910_9362": 20, "Ascend910_9382": 24}[sku]
    assert 0 < peaks.measured_read_bytes_per_s <= peaks.hbm_bytes_per_s
    assert 0 < peaks.measured_write_bytes_per_s <= peaks.hbm_bytes_per_s
    assert all(0 < r.measured_flops_per_s <= r.peak_flops_per_s for r in peaks.cube)
    paths = sorted(CONFIGS.glob("*.json"))
    assert len(paths) >= 51
    for path in paths:
        config = inspect_model(json.loads(path.read_bytes()), {})
        for ffn in (True, False):
            ids = [i for g in config.groups if isinstance(g.shape, FeedForward) == ffn for i in g.layer_ids]
            assert sorted(ids) == list(range(config.num_hidden_layers)), path
        for work in (Workload("decode", 96, 1024), Workload("prefill", 128, 0)):
            plan = build_plan(path.stem, config, peaks, work, {})
            assert len({t.region for t in plan.tracks}) == len(config.groups)
            for t in plan.tracks:
                assert t.total_flops == sum(term.flops for term in t.terms) > 0
                assert t.compulsory_hbm_bytes == sum(w.read_bytes + w.write_bytes for w in t.terms) > 0
                assert t.hbm_floor_us == pytest.approx(t.compulsory_hbm_bytes * 1e6 / peaks.hbm_bytes_per_s)
                assert t.l_star_us == max(t.cube_floor_us, t.hbm_floor_us) > 0
                assert t.projected_us >= t.l_star_us
                assert t.arithmetic_intensity_flops_per_byte == t.total_flops / t.compulsory_hbm_bytes
                assert t.theoretical_max_mfu == pytest.approx(min(1, t.cube_floor_us / t.hbm_floor_us))
                assert (t.regime == Regime.COMPUTE) == (t.cube_floor_us >= t.hbm_floor_us)
                pipes = t.pipeline
                serial = pipes.read_us + pipes.cube_us + pipes.write_us
                assert pipes.wall_limit_for_overlap_us >= t.l_star_us - 1e-9
                if pipes.ideal_overlap_ratio < ONE_SIDED_OVERLAP_CEILING:
                    assert pipes.overlap_waived and t.gate_targets.overlap_waived
                    assert t.gate_targets.min_overlap_ratio == 0.0
                    assert pipes.wall_limit_for_overlap_us == pytest.approx(serial)
                elif pipes.ideal_overlap_ratio < 0.35:
                    assert not pipes.overlap_waived and not t.gate_targets.overlap_waived
                    assert t.gate_targets.min_overlap_ratio == pytest.approx(0.50 * pipes.ideal_overlap_ratio)
                    assert pipes.wall_limit_for_overlap_us == pytest.approx(
                        serial * (1.0 - t.gate_targets.min_overlap_ratio)
                    )
                else:
                    assert not pipes.overlap_waived and not t.gate_targets.overlap_waived
                    assert t.gate_targets.min_overlap_ratio == 0.35
                    assert pipes.wall_limit_for_overlap_us == pytest.approx(serial * 0.65)
                assert t.dsl_tier in ("direct_elf_c_api", "tilelang_or_triton") and t.dsl_rationale
                assert t.gate_targets.producer_consumer_global_barriers == 0
                budget = t.gate_targets.sublayer_budget
                assert budget.boundary == "residual_to_residual" and budget.max_standalone_glue == 0
                assert budget.max_global_barrier_handoff_ratio == 0.05
                if isinstance(t.geometry, FeedForward):
                    assert budget.sublayer_kind == "token_parallel"
                    assert (budget.max_prolog, budget.modeled_cores, budget.max_postlog, budget.max_residual, budget.max_total) == (0, 1, 0, 1, 2)
                else:
                    expected_cores = 2 if isinstance(t.geometry, Attention) and t.geometry.budget > 0 else 1
                    assert budget.sublayer_kind == "sequence_mixing"
                    assert (budget.max_prolog, budget.modeled_cores, budget.max_postlog, budget.max_residual) == (1, expected_cores, 1, 1)
                    assert budget.max_total == 3 + expected_cores
                expected_pct = (
                    125 if t.l_star_us < 15 else
                    85 if t.regime == Regime.COMPUTE else
                    70 if t.compulsory_hbm_bytes >= 120_000_000 else 60
                )
                assert t.gate_targets.required_pct == expected_pct
                assert t.gate_targets.standalone_min == (0.80 if t.regime == Regime.COMPUTE else 0.60)
                assert len({s.strategy_kind for s in t.schedules}) >= 3
                assert evaluate_schedules(t.schedules).code is GateCode.PASS
                assert all(s.strategy_kind != StrategyKind.SERIAL and s.predicted_l_star_us == t.l_star_us
                           for s in t.schedules)
                best, = [s for s in t.schedules if s.status == ScheduleStatus.SELECTED]
                assert t.projected_us == best.predicted_projected_us == min(
                    s.predicted_projected_us for s in t.schedules
                )
                assert best.predicted_overlap_ratio <= pipes.ideal_overlap_ratio + 1e-12
                if pipes.next_step == "benchmark_tiles":
                    assert t.projected_us <= min(pipes.wall_limit_for_overlap_us, t.gate_targets.max_measured_us)
                elif pipes.next_step == "review_fusion_boundary":
                    assert not pipes.overlap_waived and pipes.ideal_overlap_ratio < t.gate_targets.min_overlap_ratio
                else:
                    assert pipes.next_step == "review_tile_schedule"
                    assert t.projected_us > min(pipes.wall_limit_for_overlap_us, t.gate_targets.max_measured_us)
                assert ("kernel/native/a5_tile_primitives.hpp" in t.shared_assets) == (sku == A5)


def _qwen4_quant(*, mxfp: bool) -> dict:
    """A representative expert and every distinct module for each main layer."""
    expert, shared, kv, index = (
        ("W4A8_MXFP", "W8A8_MXFP8", "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL", "QK_FP8_DYNAMIC") if mxfp else
        ("W4A8_DYNAMIC", "W8A8_DYNAMIC", "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL", "QK_INT8_DYNAMIC")
    )
    desc = {"model_quant_type": expert if mxfp else shared, "group_size": 32 if mxfp else 0,
            "fa_quant_type": "FAKQuant", "model.mtp.layers.0.mlp.gate.weight": "FLOAT"}
    for i in range(40):
        prefix = f"model.language_model.layers.{i}."
        for proj in ("gate_proj", "up_proj", "down_proj"):
            desc[prefix + f"mlp.experts.0.{proj}.weight"] = expert
            desc[prefix + f"mlp.shared_expert.{proj}.weight"] = shared
            if not mxfp:
                desc[prefix + f"mlp.experts.0.{proj}.weight_offset"] = expert
                desc[prefix + f"mlp.experts.0.{proj}.scale_bias"] = expert
                desc[prefix + f"mlp.shared_expert.{proj}.weight_offset"] = shared
        desc[prefix + "mlp.gate.weight"] = desc[prefix + "mlp.shared_expert_gate.weight"] = "FLOAT"
        if i % 4 == 3:
            desc[prefix + "self_attn.quant_type"] = kv
            desc[prefix + "self_attn.indexer.quant_type"] = index
            for key in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
                desc[prefix + f"self_attn.{key}.weight"] = shared
                if not mxfp:
                    desc[prefix + f"self_attn.{key}.weight_offset"] = shared
        else:
            for key in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                desc[prefix + f"linear_attn.{key}.weight"] = shared if key in ("in_proj_qkv", "in_proj_z") else "FLOAT"
    return desc


@pytest.mark.parametrize("mxfp", [True, False])
def test_qwen4_cli_outputs_complete_independent_work_orders(tmp_path, capsys, mxfp):
    model = "Qwen4-35B-A3B-w4a8c8" + ("-mxfp" if mxfp else "")
    folder = tmp_path / model
    folder.mkdir()
    config = folder / "config.json"
    config.write_bytes((CONFIGS / "qwen4-35b-a3b.json").read_bytes())
    quant = folder / "quant_model_description.json"
    quant.write_text(json.dumps(_qwen4_quant(mxfp=mxfp)))
    out = tmp_path / "orders"
    out.mkdir()
    cmd = ["kernel", "scaffold", "--model-config", str(config), "--quant-desc", str(quant),
           "--sku", A5, "--out", str(out), "--json"]
    assert main(cmd) == ExitCode.OK
    receipt = json.loads(capsys.readouterr().out)["payload"]
    assert receipt["plan"] == str(out / "scaffold_plan.json")
    plan = json.loads(Path(receipt["plan"]).read_bytes())
    assert plan["schema"] == "mindie-kernel-scaffold/1" and plan["model"] == model
    assert plan["workload"] == {"phase": "decode", "tokens": 96, "context": 4096}
    assert plan["checkpoint"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (config, quant)}
    tracks = {t["region"]: t for t in plan["tracks"]}
    assert set(tracks) == {"moe", "gdn", "qsa"}
    moe, gdn, qsa = tracks["moe"], tracks["gdn"], tracks["qsa"]
    assert "kernel/target_kit/stateful_verify.py" in gdn["shared_assets"]
    assert "kernel/target_kit/stride_diagnostic.py" in qsa["shared_assets"]
    assert qsa["layer_ids"] == list(range(3, 40, 4))
    expert = "W4A8_MXFP" if mxfp else "W4A8_DYNAMIC"
    shared = "W8A8_MXFP8" if mxfp else "W8A8_DYNAMIC"
    assert moe["weight_dtypes"]["routed.down_proj"] == expert
    assert moe["weight_dtypes"]["shared.gate_proj"] == shared
    assert gdn["weight_dtypes"]["linear.in_proj_qkv"] == shared
    assert gdn["weight_dtypes"]["linear.out_proj"] == "BF16"
    assert qsa["weight_dtypes"]["attention.gate_proj"] == shared
    assert qsa["fa_quant_type"] == "FAKQuant"
    assert qsa["kv_dtype"] == ("QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL" if mxfp else "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL")
    assert qsa["indexer_dtype"] == ("QK_FP8_DYNAMIC" if mxfp else "QK_INT8_DYNAMIC")
    assert moe["total_flops"] == 2 * 96 * 2048 * (256 + 3 * 512 * (8 + 1) + 1)
    assert moe["gate_targets"]["metric"] == "mbu"
    moe_bar = 0.70 if moe["compulsory_hbm_bytes"] >= 120_000_000 else 0.60
    assert moe["gate_targets"]["max_measured_us"] == pytest.approx(min(moe["l_star_us"] / moe_bar, moe["projected_us"] * 1.25))
    if mxfp:
        # Two 16-bit activation streams, router, 256 touched experts and one shared expert with E8M0 scales.
        assert moe["compulsory_hbm_bytes"] == (
            2 * 96 * 2048 * 2 + 2 * 2048 * 257 + 3 * 2048 * 512 // 32 * (17 * 256 + 33)
        )
        terms = {w["component"]: w for w in qsa["terms"]}
        assert terms["kv_cache"]["read_bytes"] == 96 * 2048 * 2 * (256 + 8 + 256)
        assert terms["kv_cache"]["write_bytes"] == 96 * 2 * (256 + 8 + 256)
        assert terms["value_channel_scales"]["read_bytes"] == 512
        assert terms["query_key"]["dtype"] == "W8A8_MXFP8"
        assert terms["probability_value"]["dtype"] == "BF16"
        assert terms["index_scores"]["dtype"] == "FP8_DYNAMIC"
    else:
        terms = {w["component"]: w for w in moe["terms"]}
        assert terms["routed.up_proj"]["read_bytes"] == 256 * 512 * (1024 + 3 * 4)
        assert terms["routed.down_proj"]["read_bytes"] == 256 * 2048 * (256 + 3 * 4)
        assert terms["shared.up_proj"]["read_bytes"] == 512 * (2048 + 2 * 4)
        gated_q = {"attention.q_proj", "attention.gate_proj"}
        assert sum(w["read_bytes"] for w in qsa["terms"] if w["component"] in gated_q) == 8192 * (2048 + 8)
        assert next(w for w in qsa["terms"] if w["component"] == "value_channel_scales")["read_bytes"] == 512 * 4
        assert any("scale_bias" in note for note in plan["assumptions"])
    assert {Path(p).name for p in receipt["briefs"]} == {f"{kind}_brief.md" for kind in tracks}
    assert (out / SCAFFOLD_OWNERSHIP_MANIFEST).is_file()
    procedure_path = out / "tracks" / "CAMPAIGN_PROCEDURE.md"
    assert procedure_path.is_file()
    procedure_text = procedure_path.read_text()
    for pipe_name in ABLATION_PIPES:
        assert f"`{pipe_name}`" in procedure_text
    assert "MTE1" not in procedure_text and "Fixpipe+MTE3" not in procedure_text
    for path in receipt["briefs"]:
        brief = Path(path).read_text()
        name = Path(path).stem.removesuffix("_brief")
        track_doc = tracks[name]
        assert "No serial multi-barrier" in brief and "mindie-agent kernel verify" in brief
        assert "CAMPAIGN_PROCEDURE.md" in brief
        assert "mindie_agent/kernel/native/cycle_timer.hpp" in brief
        assert "Phase 0" in brief and "Phase 1" in brief and "Phase 2" in brief
        assert "5-PIPE ablation" in brief and "PcSourceMapper" in brief
        assert "MTE1" not in brief and "Fixpipe+MTE3" not in brief
        for pipe_name in ABLATION_PIPES:
            assert f"`{pipe_name}`" in brief
        assert "Tier-A Promotion Readiness" in brief and "EVOLVE_HEADROOM" in brief
        assert "mindie-universal-bench/1" in brief and "Recommended DSL tier:" in brief
        assert "Revert to the baseline on any failed gate" not in brief
        if track_doc["pipeline"]["overlap_waived"]:
            assert "overlap floor is waived" in brief
            assert "Require overlap_ratio >= 0.35" not in brief
        else:
            assert f"overlap_ratio >= {track_doc['gate_targets']['min_overlap_ratio']:.2f}" in brief
        assert "CoDesignOrder" in brief and "3-Way Stride Diagnostic" in brief
        assert "Residual_in -> Residual_out" in brief and "rel_l2/cosine" in brief and "standalone_glue_count=0" in brief
        template = Path(path).with_name(name + "_physics.template.json")
        assert template.name in brief
        region, = json.loads(template.read_bytes())["regions"]
        assert region["schedules"] == tracks[name]["schedules"]
        assert region["sublayer_kind"] == ("token_parallel" if name == "moe" else "sequence_mixing")
        assert region["sublayer_dispatches"] == [] and region["sublayer_cuts"] == []
        assert region["scorecard"]["measured_us"] is region["global_barrier_count"] is None
        assert region["scorecard"]["fixpipe_floor_us"] is region["scorecard"]["vector_floor_us"] is None
        assert region["microkernel"]["measured_us"] is None and region["stage_timings_us"] == []
    schema_path = out / f"release_{model}_dropin" / "manifest.schema.json"
    assert receipt["manifest_schema"] == str(schema_path)
    schema = json.loads(schema_path.read_bytes())
    assert schema["additionalProperties"] is False
    assert schema["properties"]["soc"]["const"] == A5
    kernels = schema["properties"]["kernels"]
    assert set(kernels["required"]) == set(tracks)
    assert kernels["properties"]["qsa"]["properties"]["layers"]["const"] == qsa["layer_ids"]
    assert all(p.suffix in {".md", ".json"} for p in out.rglob("*") if p.is_file())
    assert main(cmd) == ExitCode.USAGE_ERROR
    assert "new or empty" in capsys.readouterr().out
    assert json.loads(schema_path.read_bytes()) == schema


def test_template_cannot_promote_a_prediction_and_roundtrips_with_measurements(tmp_path, capsys):
    out = tmp_path / "work"
    scaffold(CONFIGS / "qwen4-35b-a3b.json", silicon_peaks(A5), out)
    case = run()
    expected = tuple(replace(e, key=replace(e.key, region="moe")) for e in case.plan.expected)
    windows = tuple(replace(w, key=replace(w.key, region="moe")) for w in case.log.windows)
    folder = replace(case, plan=replace(case.plan, expected=expected),
                     log=replace(case.log, windows=windows)).write(tmp_path / "bundle")
    args = ["kernel", "verify", "--bundle", str(folder), "--json"]
    dest = folder / "physics.json"
    data = json.loads((out / "tracks/moe_physics.template.json").read_bytes())
    data.update(run="candidate", source_sha256=SOURCE)
    dest.write_text(json.dumps(data))
    assert main(args) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
    row, = data["regions"]
    total = row["scorecard"]["l_star_us"] * 1.1
    row["scorecard"].update(fixpipe_floor_us=1, vector_floor_us=2, measured_us=total)
    row["microkernel"].update(benchmark_id="gather-96", floor_us=60, measured_us=90)
    row.update(global_barrier_count=0, total_measured_us=total,
               stage_timings_us=[{"name": "gather", "stage_us": 0.85 * total},
                                 {"name": "compute", "stage_us": 0.75 * total}])
    dest.write_text(json.dumps(data))
    # Leaving scaffolded sublayer_dispatches empty is rejected before promotion.
    assert main(args) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
    row["sublayer_dispatches"] = [
        {"name": "megamoe", "role": "core"},
        {"name": "standalone_quant", "role": "glue"},
    ]
    dest.write_text(json.dumps(data))
    assert main(args) == ExitCode.DOMAIN_GATE_3
    assert json.loads(capsys.readouterr().out)["payload"]["physics_failures"] == [GateCode.DISPATCH_BUDGET]
    row["sublayer_dispatches"] = [
        {"name": "megamoe", "role": "core"},
        {"name": "residual_add_prenorm", "role": "residual"},
    ]
    dest.write_text(json.dumps(data))
    assert main(args) == ExitCode.OK
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["physics_failures"] == []
    assert payload["performance"] == "uncollected"
    assert payload["physics"][0]["silicon"]["mbu"] == pytest.approx(1 / 1.1)
    assert payload["physics"][0]["sublayer_dispatch"]["code"] == GateCode.PASS


def test_causal_gqa_and_dense_math_and_short_context_defaults(tmp_path):
    config = tmp_path / "example.json"
    config.write_text(json.dumps({
        "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64, "max_position_embeddings": 16,
        "num_attention_heads": 4, "num_key_value_heads": 2, "torch_dtype": "bfloat16",
    }))
    peaks = silicon_peaks(A5)
    result = scaffold(config, peaks, tmp_path / "decode")
    assert json.loads(Path(result.plan).read_bytes())["workload"] == {"phase": "decode", "context": 15, "tokens": 96}
    prefill = scaffold(config, peaks, tmp_path / "prefill", phase="prefill", context=4)
    plan = json.loads(Path(prefill.plan).read_bytes())
    assert plan["workload"] == {"phase": "prefill", "context": 4, "tokens": 12}
    dense, attn = plan["tracks"]
    assert dense["total_flops"] == 2 * 12 * 3 * 32 * 64
    assert dense["compulsory_hbm_bytes"] == 2 * (3 * 32 * 64 + 2 * 12 * 32)
    projections = 32 * (32 + 32 + 16 + 16)
    assert attn["total_flops"] == 2 * (12 * projections + 4 * (8 + 8) * sum(range(5, 17)))
    assert attn["compulsory_hbm_bytes"] == 2 * (projections + 2 * 12 * 32 + (4 + 12) * 2 * (8 + 8))
    assert attn["gate_targets"]["metric"] == "vs_projected_ratio"
    assert attn["gate_targets"]["max_measured_us"] == pytest.approx(1.25 * attn["projected_us"])
    assert math.isfinite(attn["projected_us"])
    with pytest.raises(ValueError, match="max_position_embeddings"):
        scaffold(config, peaks, tmp_path / "invalid", phase="prefill", context=4, tokens=13)
    assert not (tmp_path / "invalid").exists()


def test_scaffold_cli_ergonomics_sku_aliases_dir_auto_quant_and_force(tmp_path: Path, capsys):
    folder = tmp_path / "Qwen4-35B-A3B-w4a8c8-mxfp"
    folder.mkdir()
    (folder / "config.json").write_bytes((CONFIGS / "qwen4-35b-a3b.json").read_bytes())
    (folder / "quant_model_description.json").write_text(json.dumps(_qwen4_quant(mxfp=True)))
    out = tmp_path / "orders"

    # Accept checkpoint directory, auto-load sibling quant_model_description.json, and accept --sku A5 alias.
    assert main(["kernel", "scaffold", "--model-config", str(folder), "--sku", "a5", "--out", str(out), "--json"]) == ExitCode.OK
    receipt = json.loads(capsys.readouterr().out)["payload"]
    assert receipt["sku"] == A5
    plan = json.loads(Path(receipt["plan"]).read_bytes())
    assert "quant_model_description.json" in plan["checkpoint"]
    assert any("Auto-loaded sibling quant_model_description.json" in note for note in plan["assumptions"])
    tracks = {t["region"]: t for t in plan["tracks"]}
    assert tracks["moe"]["weight_dtypes"]["routed.down_proj"] == "W4A8_MXFP"

    # Existing non-empty --out rejects without --force, and succeeds atomically with --force + --sku Ascend950DT.
    assert main(["kernel", "scaffold", "--model-config", str(folder), "--sku", "Ascend950DT", "--out", str(out), "--json"]) == ExitCode.USAGE_ERROR
    assert "--force" in capsys.readouterr().out
    assert main(["kernel", "scaffold", "--model-config", str(folder), "--sku", "Ascend950DT",
                 "--no-quant-desc", "--force", "--out", str(out), "--json"]) == ExitCode.OK
    plan_bf16 = json.loads(Path(json.loads(capsys.readouterr().out)["payload"]["plan"]).read_bytes())
    assert "quant_model_description.json" not in plan_bf16["checkpoint"]

    # Case-insensitive A3 alias resolves to Ascend910_9382.
    out_a3 = tmp_path / "orders_a3"
    assert main(["kernel", "scaffold", "--model-config", str(folder), "--sku", "A3", "--out", str(out_a3), "--json"]) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["payload"]["sku"] == "Ascend910_9382"


def test_active_expert_floor_and_recurrent_state_io():
    config = inspect_model(_config("qwen4-35b-a3b"), {})
    peaks = silicon_peaks(A5)
    for work in (Workload("decode", 2, 4096), Workload("prefill", 12288, 0)):
        plan = build_plan("example", config, peaks, work, {})
        moe, gdn, _ = plan.tracks
        weights = {row.component: row for row in moe.terms}
        assert weights["routed.up_proj"].read_bytes == min(work.tokens * 8, 256) * 2048 * 512 * 2
        state, = [w for w in gdn.terms if w.component == "recurrent_state"]
        assert state.flops == 6 * work.tokens * 32 * 128 * 128
        assert state.write_bytes == work.sequences * 32 * 128 * 128 * 4
        assert state.read_bytes == (state.write_bytes if work.context else 0)
        if work.phase == "prefill":
            assert moe.gate_targets.metric == "mfu"
            assert moe.gate_targets.required_pct == 85
            assert moe.gate_targets.max_measured_us == pytest.approx(moe.l_star_us / 0.85)


def test_kv_sharing_and_index_reuse_are_separate_from_window_io():
    cfg = _config("deepseek-v4.1-flash")
    plan = build_plan("example", inspect_model(cfg, {}), silicon_peaks(A5), Workload("decode", 1, 1025), {})
    layers = {i: {w.component: w for w in t.terms}
              for t in plan.tracks if t.kind != RegionKind.MOE for i in t.layer_ids}
    assert len(layers) == 40
    text = cfg["text_config"]
    assert {i for i, terms in layers.items() if "index_scores" in terms} == set(text["index_source_layer_ids"])
    assert {i for i, terms in layers.items() if "attention.indexer.k_proj" in terms} == set(text["kv_source_layer_ids"])
    assert layers[0]["kv_cache"].read_bytes == 127 * 512 * 2
    assert layers[2]["kv_cache"].read_bytes == (127 + 512) * 512 * 2
    assert layers[2]["kv_cache"].write_bytes == 2 * 512 * 2
    assert layers[3]["kv_cache"].write_bytes == 512 * 2
    assert layers[24]["index_cache"].write_bytes == 0
    assert layers[24]["index_cache"].read_bytes == 1026 * 128 * 2


@pytest.mark.parametrize(("prefix", "tokens"), [(0, 9), (2046, 12), (4098, 17), (4099, 1)])
def test_qsa_selects_complete_groups_and_retains_causal_tail(prefix, tokens):
    model = inspect_model(_config("qwen4-35b-a3b"), _qwen4_quant(mxfp=True))
    work = Workload("prefill", tokens, prefix)
    plan = build_plan("example", model, silicon_peaks(A5), work, {})
    qsa, = [t for t in plan.tracks if t.kind == RegionKind.QSA]
    terms = {t.component: t for t in qsa.terms}
    lengths = range(prefix + 1, prefix + tokens + 1)
    selected = sum(4 * min(512, n // 4) + n % 4 for n in lengths)
    assert terms["query_key"].flops == terms["probability_value"].flops == 2 * 16 * 256 * selected
    first = prefix + 1
    prior = 4 * min(512, first // 4) + first % 4 - 1
    assert terms["kv_cache"].read_bytes == prior * 2 * (256 + 8 + 256)
    assert terms["index_scores"].flops == 2 * 4 * 128 * sum(n // 4 for n in lengths)
    assert terms["index_cache"].write_bytes == ((prefix + tokens) // 4 - prefix // 4) * (128 + 4)


def test_heterogeneous_quantization_preserves_float_layers_and_rejects_conflicts():
    desc = _qwen4_quant(mxfp=True)
    key = "model.language_model.layers.0.mlp.experts.0.up_proj.weight"
    desc[key] = "FLOAT"
    model = inspect_model(_config("qwen4-35b-a3b"), desc)
    tracks = [g for g in model.groups if g.shape.kind == RegionKind.MOE]
    assert [len(g.layer_ids) for g in tracks] == [1, 39]
    assert tracks[0].precision.weight("routed.up_proj") == "BF16"
    assert tracks[1].precision.weight("routed.up_proj") == "W4A8_MXFP"
    desc[key.replace(".experts.0.", ".experts.1.")] = "W4A8_MXFP"
    with pytest.raises(ValueError, match="mixed expert"):
        inspect_model(_config("qwen4-35b-a3b"), desc)


def test_packed_weights_and_quantization_operands_match_explicit_projections():
    config = _config("qwen4-35b-a3b")
    packed, split = {}, {}
    for layer, src, dst, dtype in (
        (0, "mlp.experts.0.gate_up_proj", ("mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"), "W4A8_DYNAMIC"),
        (0, "mlp.experts.0.w2", ("mlp.experts.0.down_proj",), "W4A8_DYNAMIC"),
        (0, "mlp.shared_experts.w1", ("mlp.shared_expert.gate_proj",), "W8A8_DYNAMIC"),
        (0, "mlp.shared_experts.w3", ("mlp.shared_expert.up_proj",), "W8A8_DYNAMIC"),
        (0, "mlp.router", ("mlp.gate",), "W8A8_DYNAMIC"),
        (0, "linear_attn.in_proj_qkvz", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), "W8A8_DYNAMIC"),
        (0, "linear_attn.in_proj_ba", ("linear_attn.in_proj_b", "linear_attn.in_proj_a"), "W8A8_DYNAMIC"),
        (3, "attention.qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "W8A8_DYNAMIC"),
    ):
        for suffix in ("weight", "weight_offset", "scale_bias"):
            packed[f"model.layers.{layer}.{src}.{suffix}"] = dtype
            for name in dst:
                split[f"model.layers.{layer}.{name}.{suffix}"] = dtype
    actual = inspect_model(config, packed)
    assert actual == inspect_model(config, split)
    orders = build_plan("packed", actual, silicon_peaks(A5), Workload("decode", 96, 1024), {})
    moe, = [t for t in orders.tracks if t.kind == RegionKind.MOE and 0 in t.layer_ids]
    assert moe.weight_dtypes["router.gate"] == "W8A8_DYNAMIC"
    assert set(moe.weight_dtypes[k] for k in moe.weight_dtypes if k.startswith("routed.")) == {"W4A8_DYNAMIC"}
    packed["model.layers.3.self_attn.k_proj.weight"] = "FLOAT"
    with pytest.raises(ValueError, match="conflicting projection"):
        inspect_model(config, packed)


def test_explicit_state_and_sparse_types_take_precedence_over_global_defaults():
    cfg = _config("qwen4-35b-a3b")["text_config"]
    cfg.update(layer_types=["gdn", "kda", "qsa", "gqa"] * 10, linear_attn_config={"num_heads": 16})
    data = inspect_model(cfg, {"model.layers.1.self_attn.qkv_proj.weight": "W8A8_MXFP8"})
    kinds = {i: g for g in data.groups if g.shape.kind != RegionKind.MOE for i in g.layer_ids}
    assert [kinds[i].shape.kind for i in range(4)] == ["gdn", "kda", "qsa", "full_attention"]
    assert kinds[1].precision.weight("linear.k_proj") == "W8A8_MXFP8"
    with pytest.raises(ValueError, match="index budget"):
        inspect_model(dict(cfg, indexer_budget=0), {})
    with pytest.raises(ValueError, match="KV rank"):
        inspect_model(dict(cfg, layer_types=["mla"] * 40), {})


def test_weight_only_compression_does_not_imply_an_eight_bit_activation():
    model = inspect_model(_config("kimi-k3.1"), {})
    moe, = [g for g in model.groups if g.shape.kind == RegionKind.MOE]
    assert moe.precision.weight("routed.up_proj") == "W4A16_MXFP4"
    assert moe.precision.weight("shared.up_proj") == "BF16"
    assert moe.precision.group_size == 32


@pytest.mark.parametrize("invalid", (
    {"num_hidden_layers": True}, {"hidden_size": 0}, {"layer_types": ["unknown"]},
    {"num_experts_per_tok": 257}, {"num_key_value_heads": 5}, {"dtype": "W4A8_MXFP"},
    {"quantization_config": {"quant_method": "unknown"}}, {"linear_value_head_dim": -1}, {"indexer_budget": 2047},
))
def test_reject_unknown_geometry_and_precision(invalid):
    config = _config("qwen4-35b-a3b")
    config["text_config"].update(invalid)
    with pytest.raises(ValueError):
        inspect_model(config, {})


@pytest.mark.parametrize("contents", ["[]", "{}", "{", '{"hidden_size":0,"hidden_size":128}'])
def test_cli_rejects_bad_config_without_output(tmp_path, capsys, contents):
    config, out = tmp_path / "config.json", tmp_path / "work"
    config.write_text(contents)
    assert main(["kernel", "scaffold", "--json", "--model-config", str(config), "--out", str(out),
                 "--sku", A5]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
    assert not out.exists()


def test_batch_cli_binds_quant_to_its_checkpoint_and_publishes_atomically(tmp_path, capsys):
    folder = tmp_path / "example-mxfp"
    folder.mkdir()
    config = folder / "config.json"
    config.write_bytes((CONFIGS / "qwen4-35b-a3b.json").read_bytes())
    quant = folder / "quant_model_description.json"
    quant.write_text(json.dumps(_qwen4_quant(mxfp=True)))
    out = tmp_path / "batch"
    args = ["kernel", "scaffold", "--json", "--sku", A5, "--phase", "prefill", "--tokens", "4096",
            "--out", str(out), "--model-config", str(CONFIGS / "deepseek-v4.1-flash.json"),
            "--model-config", str(config), "--model-config", str(CONFIGS / "kimi-k3.1.json")]
    for invalid in (["--model-config", str(config)], ["--model-config", str(tmp_path / "missing.json")],
                    ["--quant-desc", str(tmp_path / "quant.json")]):
        assert main([*args, *invalid]) == ExitCode.USAGE_ERROR
        assert json.loads(capsys.readouterr().out)["error_code"] == "KERNEL_INVALID_INPUT"
        assert not out.exists() and not list(tmp_path.glob(".kernel-*"))
    assert main([*args, "--quant-desc", str(quant)]) == ExitCode.OK
    batch = json.loads(capsys.readouterr().out)["payload"]
    index = json.loads(Path(batch["index"]).read_bytes())
    assert index["schema"] == "mindie-kernel-scaffold-batch/1"
    assert list(index["models"]) == ["deepseek-v4.1-flash", "example-mxfp", "kimi-k3.1"]
    for receipt in batch["models"]:
        name = receipt["model"]
        path = out / index["models"][name]
        assert path == Path(receipt["plan"])
        plan = json.loads(path.read_bytes())
        assert plan["model"] == name and plan["workload"] == {"phase": "prefill", "tokens": 4096, "context": 0}
        assert ("quant_model_description.json" in plan["checkpoint"]) == (name == "example-mxfp")
        assert all(Path(p).is_file() for p in receipt["briefs"])


def test_one_sided_decode_and_prefill_never_demand_wall_time_below_l_star(tmp_path: Path):
    folder = tmp_path / "Qwen4-MXFP"
    folder.mkdir()
    config = folder / "config.json"
    config.write_bytes((CONFIGS / "qwen4-35b-a3b.json").read_bytes())
    quant = folder / "quant_model_description.json"
    quant.write_text(json.dumps(_qwen4_quant(mxfp=True)))
    peaks = silicon_peaks(A5)

    for phase, tokens, ctx in (("decode", 64, 131072), ("prefill", 6554, 0)):
        out = tmp_path / f"orders_{phase}"
        result = scaffold(config, peaks, out, quant_desc=quant, phase=phase, tokens=tokens, context=ctx)
        plan = json.loads(Path(result.plan).read_bytes())
        for track in plan["tracks"]:
            pipe = track["pipeline"]
            gate = track["gate_targets"]
            assert pipe["wall_limit_for_overlap_us"] >= track["l_star_us"] - 1e-9
            brief = (out / "tracks" / f"{track['region']}_brief.md").read_text()
            if pipe["ideal_overlap_ratio"] < ONE_SIDED_OVERLAP_CEILING:
                assert pipe["overlap_waived"] is True and gate["min_overlap_ratio"] == 0.0
                assert "Require overlap_ratio >= 0.35" not in brief
                assert "**Overlap risk.**" not in brief
            else:
                assert gate["min_overlap_ratio"] <= 0.50 * pipe["ideal_overlap_ratio"] + 1e-12 or pipe["ideal_overlap_ratio"] >= 0.35
                assert f"wall time <= {pipe['wall_limit_for_overlap_us']:.4f}" in brief


def test_trace_driven_hotspot_discovery_with_packaged_fixtures_and_unmodeled_tracks(tmp_path: Path):
    fixtures = Path(__file__).resolve().parents[1] / "profiler/fixtures/kernel_inventory"
    # Real packaged A3 kernel_details.csv (Name/Duration(us)) and A5 op_summary.csv (Op Name/Task Duration(us)).
    a3_summary = analyze_trace_hotspots(fixtures / "a3_kernel_details.csv")
    assert a3_summary.kernel_rows > 0 and a3_summary.total_kernel_us > 0
    a3_by_family = {h.family: h for h in a3_summary.hotspots}
    assert "collectives" in a3_by_family and a3_by_family["collectives"].kernel_time_share_pct > 45.0
    assert a3_summary.timestamp_coverage_complete is True and a3_summary.step_wall_us is not None
    assert a3_by_family["collectives"].wall_occupancy_pct is not None
    assert a3_by_family["collectives"].dsl_tier == "direct_elf_c_api"
    assert "collectives" in a3_summary.unmodeled_hotspots

    a5_summary = analyze_trace_hotspots(fixtures / "a5_op_summary.csv")
    assert a5_summary.kernel_rows > 0 and a5_summary.total_kernel_us > 0
    assert a5_summary.hotspots[0].dsl_tier == "tilelang_or_triton"

    # Synthetic realistic Ascend kernel_details.csv covering all major semantic families (zero model hardcoding).
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),aic_mac_ratio,aic_mte2_ratio,aiv_vec_ratio,aiv_mte2_ratio,cube_utilization(%)\n"
        "aclnnTextGatedResidual_TextGatedResidual,TextGatedResidual,MIX_AIC,100.0\t,3200.0,0.06,0.18,0.06,0.09,88.0\n"
        "aclnnMoeInitRoutingV3,MoeInitRoutingV3,MIX_AIV,3300.0\t,900.0,0.0,0.0,0.19,0.06,0.0\n"
        "DynamicMxQuant,DynamicMxQuant,MIX_AIV,4200.0\t,700.0,0.0,0.0,0.08,0.24,0.0\n"
        "SwigluGroupQuant,SwigluGroupQuant,AI_VECTOR_CORE,4900.0\t,450.0,0.0,0.0,0.15,0.24,0.0\n"
        "aclnnGroupedMatmulWeightNz,GroupedMatmul,MIX_AIC,5350.0\t,3300.0,0.33,0.73,0.44,0.38,93.0\n"
        "aclnnGenericBlockSparseAttention,GenericBlockSparseAttention,MIX_AIC,8650.0\t,1500.0,0.06,0.78,0.04,0.12,86.0\n"
        "aclnnRecurrentGatedDeltaRuleV2,RecurrentGatedDeltaRule,AI_VECTOR_CORE,10150.0\t,950.0,0.0,0.0,0.85,0.16,0.0\n"
        "hcom_allReduce_,HcomAllReduce,MIX_AIC,11100.0\t,2500.0,0.0,0.20,0.0,0.10,0.0\n",
        encoding="utf-8",
    )
    out = tmp_path / "trace_orders"
    res = scaffold(CONFIGS / "qwen4-35b-a3b.json", silicon_peaks(A5), out,
                   phase="decode", tokens=64, context=4096, trace_path=csv_path)
    plan = json.loads(Path(res.plan).read_bytes())
    assert plan["trace"]["kernel_rows"] == 8
    unmodeled = set(plan["trace"]["unmodeled_hotspots"])
    assert {"residual_hc_norm", "moe_routing_quant_glue", "collectives"} <= unmodeled
    brief_names = {Path(p).name for p in res.briefs}
    assert {"moe_brief.md", "gdn_brief.md", "qsa_brief.md",
            "residual_hc_norm_brief.md", "moe_routing_quant_glue_brief.md", "collectives_brief.md"} <= brief_names
    assert (out / "tracks" / "hotspot_ranking.md").is_file()
    hotspots_by_id = {h["track_id"]: h for h in plan["trace_tracks"]}
    # cube_utilization(%) = 88% must NOT mask low wall-time pipe duty cycle (18%) on TextGatedResidual!
    assert hotspots_by_id["residual_hc_norm"]["peak_pipe_util"] == pytest.approx(0.18)
    assert hotspots_by_id["residual_hc_norm"]["dsl_tier"] == "direct_elf_c_api"
    assert hotspots_by_id["moe_routing_quant_glue"]["dsl_tier"] == "tilelang_or_triton"
    assert hotspots_by_id["collectives"]["dsl_tier"] == "direct_elf_c_api"
    assert hotspots_by_id["gdn"]["dsl_tier"] == "tilelang_or_triton"
    # High-recoverable unmodeled tracks rank ahead of saturated config tracks.
    assert hotspots_by_id["residual_hc_norm"]["rank"] < hotspots_by_id["moe"]["rank"]
    assert hotspots_by_id["moe_routing_quant_glue"]["rank"] < hotspots_by_id["moe"]["rank"]

    hc_brief = (out / "tracks" / "residual_hc_norm_brief.md").read_text()
    assert "TextGatedResidual" in hc_brief and "Phase 0" in hc_brief and "5-PIPE ablation" in hc_brief
    assert "CAMPAIGN_PROCEDURE.md" in hc_brief and "MTE1" not in hc_brief and "Fixpipe+MTE3" not in hc_brief
    assert "mindie-universal-bench/1" in hc_brief

    with pytest.raises(ValueError, match="does not exist"):
        analyze_trace_hotspots(tmp_path / "missing.csv")
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("Name,Type,Duration(us)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no positive-duration"):
        analyze_trace_hotspots(empty_csv)


def test_safe_force_overwrite_rejects_overlap_symlinks_and_unowned_dirs(tmp_path: Path) -> None:
    # P0-01: Safe --force overwrite guards.
    peaks = silicon_peaks(A5)
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()
    cfg_path = model_dir / "config.json"
    cfg_path.write_bytes((CONFIGS / "qwen4-35b-a3b.json").read_bytes())
    trace_dir = tmp_path / "trace_dir"
    trace_dir.mkdir()
    trace_csv = trace_dir / "kernel_details.csv"
    trace_csv.write_text("Name,Type,Duration(us)\naclnnMatmul,MatMulV3,10.0\n", encoding="utf-8")

    # Reject overlapping output in BOTH directions (out == input, out inside input dir, input inside out).
    for bad_out in (model_dir, model_dir / "orders", tmp_path):
        with pytest.raises(ValueError, match="overlap"):
            scaffold(model_dir, peaks, bad_out, force=True)
    for bad_out in (trace_dir, trace_dir / "orders", tmp_path):
        with pytest.raises(ValueError, match="overlap"):
            scaffold(cfg_path, peaks, bad_out, force=True, trace_path=trace_dir)

    # Reject symlink --out (live and dangling).
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    live_link = tmp_path / "live_link"
    live_link.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        scaffold(cfg_path, peaks, live_link, force=True)
    dangling_link = tmp_path / "dangling_link"
    dangling_link.symlink_to(tmp_path / "nonexistent")
    with pytest.raises(ValueError, match="symlink"):
        scaffold(cfg_path, peaks, dangling_link, force=True)

    # Reject --force on arbitrary non-empty directory without scaffold ownership manifest!
    unowned = tmp_path / "user_workspace"
    unowned.mkdir()
    precious = unowned / "important.txt"
    precious.write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="ownership manifest"):
        scaffold(cfg_path, peaks, unowned, force=True)
    assert precious.read_text(encoding="utf-8") == "do not delete"

    # Fake manifest.json with wrong schema is also rejected.
    (unowned / "manifest.json").write_text(json.dumps({"schema": "other-tool/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        scaffold(cfg_path, peaks, unowned, force=True)
    assert precious.read_text(encoding="utf-8") == "do not delete"

    # Valid scaffold ownership manifest (manifest.json with schema mindie-kernel-scaffold/1) permits --force.
    (unowned / "manifest.json").write_text(json.dumps({"schema": "mindie-kernel-scaffold/1"}), encoding="utf-8")
    res = scaffold(cfg_path, peaks, unowned, force=True)
    assert Path(res.plan).is_file() and (unowned / SCAFFOLD_OWNERSHIP_MANIFEST).is_file()


def test_canonical_sku_registry_and_trace_attribution_and_telemetry_honesty(tmp_path: Path) -> None:
    # P1-01: Single canonical SKU registry resolves all A5/A3 aliases cleanly to calibrated Sim primitives.
    for raw_sku in ("A5", "Ascend950DT", "Ascend950DT_9582", "A3", "Ascend910_9382", "Ascend910_9362", "Ascend910_9392", "Ascend910C"):
        canonical = resolve_scaffold_sku(raw_sku)
        assert canonical in CANONICAL_SKUS
        profile = resolve_sku_profile(raw_sku)
        peaks = silicon_peaks(canonical)
        assert peaks.sku == profile.sku
        assert peaks.aic_count == profile.aic_count
        assert peaks.ub_bytes == profile.ub_bytes
        assert peaks.l1_bytes == profile.l1_bytes
        assert peaks.hbm_bytes_per_s == pytest.approx(profile.hbm_peak_bytes_per_s)

    # P1-13: LinearAttention / chunk_gated / conv1d_update classify as recurrence BEFORE attention.
    rec_csv = tmp_path / "recurrence.csv"
    rec_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),aiv_vec_ratio\n"
        "aclnnLinearAttention_fwd,LinearAttention,AI_VECTOR_CORE,0.0,100.0,0.50\n"
        "chunk_gated_delta_rule_kernel,ChunkGatedDelta,AI_VECTOR_CORE,100.0,80.0,0.40\n"
        "conv1d_update_fwd,Conv1dUpdate,AI_VECTOR_CORE,180.0,20.0,0.30\n",
        encoding="utf-8",
    )
    rec_summary = analyze_trace_hotspots(rec_csv)
    assert [h.family for h in rec_summary.hotspots] == ["recurrence"]

    # P1-13: Multi-geometry attention model (deepseek-v4.1-flash: mla + sparse_mla) leaves attention ambiguous.
    attn_csv = tmp_path / "attn.csv"
    attn_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),aic_mte2_ratio\n"
        "aclnnFlashAttentionScore,FlashAttentionScore,MIX_AIC,0.0,400.0,0.50\n",
        encoding="utf-8",
    )
    ds_plan = build_plan(
        "deepseek-v4.1-flash",
        inspect_model(_config("deepseek-v4.1-flash"), {}),
        silicon_peaks(A5),
        Workload("decode", 64, 4096),
        {},
        trace_path=attn_csv,
    )
    assert ds_plan.trace is not None
    attn_hot = ds_plan.trace.hotspots[0]
    assert attn_hot.family == "attention" and attn_hot.matched_config_region == "" and attn_hot.ambiguous is True
    assert all(t.trace_total_us is None for t in ds_plan.tracks if t.region in {"mla", "sparse_mla"})

    # P1-13: Batch scaffolding refuses to apply one --trace blindly to multiple checkpoints.
    with pytest.raises(ValueError, match="single --trace"):
        scaffold_batch(
            (CONFIGS / "qwen4-35b-a3b.json", CONFIGS / "deepseek-v4.1-flash.json"),
            silicon_peaks(A5),
            tmp_path / "batch_out",
            trace_path=attn_csv,
        )

    # P1-14: Separate kernel_time_share_pct vs wall_occupancy_pct, require 100% timestamps, remove 0.90 clamp.
    concurrent_csv = tmp_path / "concurrent.csv"
    concurrent_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),aic_mte2_ratio\n"
        "hcom_allReduce,HcomAllReduce,MIX_AIC,0.0,100.0,1.0\n"
        "aclnnGroupedMatmul,GroupedMatmul,MIX_AIC,0.0,100.0,0.96\n",
        encoding="utf-8",
    )
    conc = analyze_trace_hotspots(concurrent_csv)
    assert conc.timestamp_coverage_complete is True and conc.step_wall_us == pytest.approx(100.0)
    by_fam = {h.family: h for h in conc.hotspots}
    assert by_fam["collectives"].kernel_time_share_pct == pytest.approx(50.0)
    assert by_fam["collectives"].wall_occupancy_pct == pytest.approx(100.0)
    assert by_fam["collectives"].recoverable_us_est == pytest.approx(0.0)
    assert by_fam["collectives"].recoverable_basis == "observed_pipe_headroom"
    assert by_fam["moe_gemm"].kernel_time_share_pct == pytest.approx(50.0)
    assert by_fam["moe_gemm"].wall_occupancy_pct == pytest.approx(100.0)
    assert by_fam["moe_gemm"].recoverable_us_est == pytest.approx(4.0)

    # Missing timestamps on any row -> step_wall_us=None, wall_occupancy_pct=None; missing pipe cols -> heuristic_priority_only.
    partial_ts_csv = tmp_path / "partial_ts.csv"
    partial_ts_csv.write_text(
        "Name,Type,Start Time(us),Duration(us)\n"
        "hcom_allReduce,HcomAllReduce,0.0,100.0\n"
        "aclnnGroupedMatmul,GroupedMatmul,,100.0\n",
        encoding="utf-8",
    )
    partial = analyze_trace_hotspots(partial_ts_csv)
    assert partial.timestamp_coverage_complete is False and partial.step_wall_us is None
    assert all(h.wall_occupancy_pct is None for h in partial.hotspots)
    assert all(h.recoverable_basis == "heuristic_priority_only" for h in partial.hotspots)
