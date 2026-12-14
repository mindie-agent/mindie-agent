# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Solve SLA and delivery receipts retain their original measurement boundaries."""
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.public.reporting import build_operator_matrix, solve_deployment
from mindie_agent.sim.schema.bench_matrix import MatrixSpec, ParallelArmSpec

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


# Use the smallest complete dense deployment. A sub-millisecond TTFT
# deliberately isolates one failing dimension from a feasible decode SLA.
@pytest.mark.case_timeout(90)
def test_ttft_failure_retains_passing_decode_dimension():
    result = solve_deployment(
        "qwen3-0.6b", "a3", admission_mode=_PROBE, num_devices=1, deployment_mode="colocated", quant="w8a8",
        prompt_tokens=256, output_tokens=64, ttft_slo_ms=0.1, tpot_slo_ms=50,
        max_sequences_per_dp=1, jobs=1, budget_s=45,
    )
    assert result["error_code"] == "SIM_INFEASIBLE_SLA"
    assert result["deployment_outcome"]["limiting_constraint"] == "ttft_sla"
    ttft, tpot = result["sla_dimensions"]
    assert ttft["status"] == "FAIL" and ttft["observed"] > 0.1
    assert tpot["status"] == "PASS" and 0 < tpot["observed"] < 50


@pytest.mark.case_timeout(90)
def test_single_token_output_goodput_matches_workbook(tmp_path):
    workbook = tmp_path / "solve.xlsx"
    result = solve_deployment(
        "qwen3-0.6b", "a5", admission_mode=_PROBE, num_devices=1, deployment_mode="colocated", quant="w8a8",
        prompt_tokens=256, output_tokens=1, ttft_slo_ms=2000, tpot_slo_ms=50,
        max_sequences_per_dp=1, jobs=1, budget_s=45, xlsx_path=workbook,
    )
    assert result["domain_outcome"] == "ok"
    assert result["sla_dimensions"][1]["applicable"] is False
    assert result["capacity_ledger"]["free_hbm_headroom_gib"] > 0
    assert result["capacity_ledger"]["max_seqs_per_dp_vram"] > 1
    assert result["input_tps"] == pytest.approx(result["serving_output_tps_per_die"] * 256)
    ttft_ms = result["sla_dimensions"][0]["observed"]
    assert result["serving_output_tps_per_die"] == pytest.approx(1000.0 / ttft_ms, rel=1e-3)
    assert result["iso_sla_comparison"]["status"] == "unavailable"
    with ZipFile(workbook) as archive:
        values = "".join(archive.read(name).decode() for name in archive.namelist()
                         if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"))
    assert str(round(result["serving_output_tps_per_die"], 3)) in values or str(result["serving_output_tps_per_die"]) in values


def test_matrix_auto_max_retains_identity_and_sealed_traffic():
    spec = MatrixSpec.create(
        models=("qwen3-8b",), skus=("a5",), phases=("decode",), seq_min=128, seq_max=128,
        concurrencies=("auto_max",), parallel_arms=(ParallelArmSpec.create("single"),),
        auto_physical_cliffs=False,
    )
    manifest = build_operator_matrix(spec, layers=1, admission_mode=_PROBE)
    cell, = manifest.cell_dispositions
    step, = manifest.step_summaries
    assert cell.requested_concurrency == "auto_max"
    assert cell.resolved_concurrency.value == step.concurrency == 16
    kv_bytes_per_token = 2 * 8 * 128 * 2  # K/V × KV heads × head dimension × BF16 bytes
    assert step.kv_read_bytes == 16 * 128 * kv_bytes_per_token
    assert step.new_kv_write_bytes == 16 * kv_bytes_per_token
    model_bytes = step.active_weight_bytes + step.kv_read_bytes + step.new_kv_write_bytes
    seconds = step.sim_step_us.value / 1_000_000
    assert step.model_mbu_pct == pytest.approx(100 * model_bytes / (step.model_hbm_peak_bytes_per_s.value * seconds))
