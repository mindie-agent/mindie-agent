# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU-only smoke coverage for simulator production entry points."""

import json
import math
from zipfile import ZipFile

import pytest
from mindie_agent.cli import main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.api import compose_case, evaluate_origin, export_comparison_xlsx
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.prediction.operators.triton import (
    TritonKernel,
    evaluate_triton_program,
    profile_triton_kernel,
)
from mindie_agent.sim.prediction.operators.triton.profiles import RopeGeometry
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_PROMPT_TOKENS = 32
_OUTPUT_TOKENS = 4
_CASE_OPTIONS = {
    "deployment": "colocated", "layers": 1, "tp": 1, "dp": 1, "ep": 1,
    "prompt_tokens": _PROMPT_TOKENS, "output_tokens": _OUTPUT_TOKENS, "concurrency": 1,
}


@pytest.mark.tier1
@pytest.mark.parametrize(("model", "sku", "phase", "expected_op", "proposals"), [
    ("qwen3-8b", "a2", "decode", "s0.l0.qkv", 0),
    ("deepseek-v3", "a3", "decode", "s0.l0.latent_attention0", 0),
    ("qwen3.5-27b", "a5", "prefill", "s0.l0.gdn_state", 0),
    ("qwen3.5-35b-a3b", "a5", "decode", "s0.l0.expert_up", 1),
])
def test_catalog_origin_and_report_exports(model, sku, phase, expected_op, proposals, tmp_path):
    options = {**_CASE_OPTIONS, "mtp_proposal_tokens": proposals}
    if proposals:
        options.update(spec_method="mtp", mtp_acceptance_length=1.5)
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    request = StepRequest(
        phase, admission_mode=_PROBE, tokens=_PROMPT_TOKENS if phase == "prefill" else 1 + proposals,
        context=0 if phase == "prefill" else _PROMPT_TOKENS, scope="model",
    )
    origin = evaluate_origin(case, request=request, target_synthesis=False)
    bundle = origin.bundle
    assert expected_op in {op.op_id for op in bundle.operators}
    for metric in (bundle.step_span_us, bundle.throughput_tokens_per_s, bundle.memory_ledger.max_stage_hbm_bytes):
        assert math.isfinite(metric) and metric > 0
    if proposals:
        assert any(op.capture_segment_id for op in bundle.operators)
        assert bundle.spec_method == "MTP" and bundle.spec_proposals == proposals
        assert bundle.total_draft_layers > 0
        assert any(op.op_id.startswith("draft0.") for op in bundle.operators)
        workbook, brief = tmp_path / "report.xlsx", tmp_path / "brief.json"
        summary = export_comparison_xlsx(origin, workbook, agent_brief_path=brief)
        assert summary.operator_rows > 0
        with ZipFile(workbook) as archive:
            assert "xl/workbook.xml" in archive.namelist()
            assert archive.testzip() is None
        payload = json.loads(brief.read_text(encoding="utf-8"))
        assert payload["origin_receipt_sha256"] == bundle.origin_receipt_sha256
        assert payload["kpis"]


@pytest.mark.tier0
@pytest.mark.parametrize("sku", ["a2", "a3", "a5"])
def test_triton_rope_estimation(sku):
    hardware = resolve_hardware_env(sku)
    kernel = profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(1, 3, 1, 64, 64)).program
    program = evaluate_triton_program(kernel, hardware)
    engine = _typed_engine(hardware, ())
    complete = lower_leaf_program(program, hardware).start(engine, "rope", engine.submit("ready"))
    engine.advance(until=(complete,))
    assert complete.time is not None and math.isfinite(complete.time) and complete.time > 0
    assert program.total_work.total_hbm_bytes > 0


@pytest.mark.tier1
def test_sim_cli_compose_and_predict(tmp_path, capsys):
    path = tmp_path / "case.json"
    assert main([
        "sim", "compose", "--model", "qwen3-8b", "--hardware", "a3", "--layers", "1",
        "--admission-mode", _PROBE.value,
        "--tp", "1", "--dp", "1", "--ep", "1", "--concurrency", "1", "--mtp-tokens", "0",
        "--prompt-tokens", str(_PROMPT_TOKENS), "--output-tokens", str(_OUTPUT_TOKENS), "--output", str(path),
    ]) == 0
    capsys.readouterr()
    assert main([
        "sim", "predict", "step", str(path), "--view", "step", "--phase", "decode", "--scope", "model",
        "--admission-mode", _PROBE.value,
        "--tokens", "1", "--context", str(_PROMPT_TOKENS), "--sequences", "1", "--json",
    ]) == 0
    span_ms = json.loads(capsys.readouterr().out)["payload"]["span_ms"]
    assert math.isfinite(span_ms) and span_ms > 0
