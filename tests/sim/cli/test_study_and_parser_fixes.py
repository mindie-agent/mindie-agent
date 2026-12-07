# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json

import pytest
from mindie_agent.cli import main
from mindie_agent.contracts.ascend_identity import resolve_ascend_sku
from mindie_agent.sim.catalog.draft_spec import normalize_speculative_method
from mindie_agent.sim.cli import commands
from mindie_agent.sim.cli.parser import build_parser
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.ir.total_values import Slot


@pytest.mark.tier0
@pytest.mark.parametrize("manifest", [{}, [], {"candidates": [{}], "probes": [None]}])
def test_study_rejects_bad_manifest_as_usage_error(tmp_path, capsys, manifest):
    path = tmp_path / "study.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["sim", "study", str(path), "--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == 2
    assert result["error_code"] == "INVALID_ARGUMENTS"
    assert result["payload"]["domain_outcome"] == "usage_error"


@pytest.mark.tier0
@pytest.mark.parametrize(("spelling", "canonical"), [
    ("qwen3_5_mtp", "mtp"), ("deepseek_mtp", "mtp"), ("dflash_2", "dflash2"), ("ngram", "ngram"),
])
def test_report_parser_leaves_method_spelling_to_canonical_normalizer(spelling, canonical):
    args = build_parser().parse_args(["report", "--spec-method", spelling])
    assert args.spec_method == spelling
    assert normalize_speculative_method(args.spec_method) == Slot.of(canonical)


@pytest.mark.tier0
def test_matrix_plan_only_bypasses_simulation_admission(monkeypatch):
    seen = []

    def run_matrix(args):
        seen.append(args.allow_slow_local)
        return {"plan_only": args.plan_only}

    monkeypatch.setattr(commands, "run_matrix_command", run_matrix)
    parser = build_parser()
    for flags in (["--plan-only"], []):
        args = parser.parse_args(["matrix", "--models", "qwen3-8b", *flags])
        assert commands.dispatch(args) == {"plan_only": bool(flags)}
    assert seen == [True, False]


@pytest.mark.tier0
def test_ad006_quickstart_pod_aliases_resolve_to_144_gib():
    aliases = commands.dispatch(build_parser().parse_args(["quickstart", "--json"]))["hardware_aliases"]
    assert "950dt-144g-pod" not in aliases["a5"]
    assert aliases["a5"].startswith("Ascend950DT_9582 (")
    assert aliases["a5-pod"].startswith("Ascend950DT_9581 (")
    assert "950dt-144g-pod" in aliases["a5-pod"]
    sku, preset = resolve_ascend_sku("950dt-144g-pod")
    assert sku == "Ascend950DT_9581"
    assert preset == "a5_pod"
    case = compose_case("qwen3-8b", "a5-pod", layers=1, tp=1, dp=1, ep=1)
    assert case["machine"]["device"]["memory_bytes"] == 144 * 2**30


@pytest.mark.tier1
def test_ad004_inspect_final_norm_uses_both_final_layer_residual_edges(tmp_path):
    case = compose_case("qwen3-8b", "a3", tp=1, dp=1, ep=1, layers=3,
                        prompt_tokens=32, output_tokens=4, concurrency=1, max_model_len=128)
    case["runtime"]["homogeneous_graph_reuse"] = "off"
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    output = tmp_path / "inspect.json"
    assert main(["sim", "inspect", str(path), "--output", str(output), "--json"]) == 0
    rows = json.loads(output.read_text(encoding="utf-8"))["operators"]
    final_norm = next(op for op in rows if op["op_id"] == "final_norm")
    assert final_norm["deps"] == ["s0.l2.down", "s0.l2.norm2"]
    assert final_norm["execution"]["fusion"]["fusion_semantic_ids"] == ["s0.l2.ffn.residual", "final_norm"]
