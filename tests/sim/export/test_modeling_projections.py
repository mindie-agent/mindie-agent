# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check all output formats against one independently executed structural probe."""

import json
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.export import (
    build_modeling_agent_brief,
    encode_agent_brief,
    modeling_payload,
    render_modeling_html,
    render_modeling_workbook,
)
from mindie_agent.sim.modeling import ModelingReport
from mindie_agent.sim.public import sdk
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def report() -> ModelingReport:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = sdk.compose_case("qwen3-32b", "A5", options={
        "admission_mode": mode, "layers": 1, "tp": 1, "quant": "bf16",
        "graph_capture_mode": "none", "runtime_stack": "vllm_ascend",
    })
    request = StepRequest("decode", admission_mode=mode, tokens=1, context=16, scope="model")
    return sdk.evaluate_modeling(case, request, search=True, max_trials=1)


def test_modeling_json_and_agent_budget(report: ModelingReport) -> None:
    raw = json.loads(json.dumps(modeling_payload(report), allow_nan=False))
    compressed = encode_agent_brief(build_modeling_agent_brief(report))
    assert len(compressed) <= 8192
    brief = json.loads(compressed)
    for projection in (raw, brief):
        assert projection["schema"] == "mindie-sim.modeling/1"
        assert projection["physical_plan_sha256"] == report.physical_plan_sha256
        assert projection["origin_receipt_sha256"] == report.origin_receipt_sha256
        assert projection["primitive_table_sha256"] == report.primitive_table_sha256
        assert sum(projection["attribution"]["by_resource_ns"].values()) == report.t_sim_ns
        assert sum(projection["bounds"]["gaps"].values()) == report.t_sim_ns - report.bounds.l_hw_global_ns
        assert projection["fusion_candidates"] == report.fusion_candidates
        assert projection["fusion_evaluated"] == report.fusion_evaluated
        assert projection["optimization_evaluated"] == report.optimization_evaluated
        assert projection["opportunity_count"] == len(report.fusion_opportunities) + len(report.optimization_opportunities)
        ranked = projection["tiered_optimization_ladder"]["independent_replays"]
        assert {"codesign_opportunities", "kernel_actions"} <= projection.keys()
        assert len(ranked) == len(projection["codesign_opportunities"])
        assert all(row["before_ns"] - row["after_ns"] == row["delta_ns"] > 0 for row in ranked)
        assert [row["delta_ns"] for row in ranked] == sorted((row["delta_ns"] for row in ranked), reverse=True)
    assert "resources" not in brief["bounds"]
    assert len(raw["bounds"]["resources"]) == len(report.bounds.resources)
    assert raw["bounds"]["farkas"]["lambda_num"] == list(report.bounds.farkas.lambda_num)
    assert raw["bounds"]["critical_task_ids"] == list(report.bounds.critical_task_ids)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_modeling_workbook_and_html(report: ModelingReport, lang: str) -> None:
    data = render_modeling_workbook(report, lang=lang)
    assert data == render_modeling_workbook(report, lang=lang)
    with ZipFile(BytesIO(data)) as archive:
        assert archive.testzip() is None
        strings = [
            node.text for node in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).iterfind(".//{*}t")
        ]
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        assert workbook.find(".//{*}sheet").get("name") == ("执行和下界" if lang == "zh" else "Execution and bounds")

        def cells(sheet: int) -> dict[str, str]:
            document = ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{sheet}.xml"))
            result = {}
            for cell in document.iterfind(".//{*}c"):
                value = cell.findtext("{*}v")
                if value:
                    result[cell.attrib["r"]] = strings[int(value)] if cell.get("t") == "s" else value
            return result

        overview, resources = cells(1), cells(2)
        assert [int(overview[f"{col}3"]) for col in "ABC"] == [
            report.t_sim_ns, report.bounds.l_hw_global_ns, report.bounds.l_arch_practical_ns,
        ]
        assert sum(int(overview[f"{col}7"]) for col in "ABCD") == report.bounds.gaps.total_ns
        assert resources["B1"] == report.primitive_table_sha256
        assert resources["B2"] == report.physical_plan_sha256
        assert resources["B3"] == report.origin_receipt_sha256
        for row, (bound, witness) in enumerate(
            zip(report.bounds.resources, report.bounds.farkas.lambda_num, strict=True), 6,
        ):
            assert resources[f"A{row}"] == bound.row_name
            assert resources[f"B{row}"] == bound.capacity_source
            assert [int(resources[f"{col}{row}"]) for col in "CDEF"] == [
                bound.hardware_ns, bound.installed_ns, witness, report.bounds.farkas.scale_d,
            ]
    html = render_modeling_html(report, lang=lang)
    assert ("执行和下界" if lang == "zh" else "Execution and bounds") in html
    assert f"{report.t_sim_ns:,}" in html and f"{report.bounds.l_hw_global_ns:,}" in html
    assert report.origin_receipt_sha256 in html
    assert "<script" not in html and "https://" not in html


def test_origin_plugin_and_workbook_actions_share_one_replay() -> None:
    from mindie_agent.sim.export.action_plan import build_comparison_plan
    from mindie_agent.sim.export.agent_brief import build_agent_brief_v2

    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = sdk.compose_case("qwen3-32b", "A5", options={
        "admission_mode": mode, "layers": 1, "tp": 1, "quant": "bf16",
        "graph_capture_mode": "none", "runtime_stack": "vllm_ascend",
    })
    request = StepRequest("decode", admission_mode=mode, tokens=1, context=16, scope="model")
    bundle = sdk.evaluate_origin(case, request=request, apply_target_envelope=True, target_max_trials=1).bundle
    report = bundle.modeling_report.value
    assert report.optimization_opportunities
    actions = build_comparison_plan(bundle, None)
    brief = build_agent_brief_v2(bundle, comparison_plan=actions)
    raw = json.loads(encode_agent_brief(brief))
    assert raw["modeling"]["origin_receipt_sha256"] == bundle.origin_receipt_sha256
    assert raw["modeling"]["physical_plan_sha256"] == bundle.graph_id
    direct = modeling_payload(report, opportunity_limit=3)
    for section in ("codesign_opportunities", "tiered_optimization_ladder", "kernel_actions"):
        assert raw[section] == direct[section]
    assert {row["card_id"] for row in raw["kernel_actions"]} <= {card.card_id for card in actions.pending_items}
