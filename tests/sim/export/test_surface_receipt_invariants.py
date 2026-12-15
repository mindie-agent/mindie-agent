# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Surface SLA, delivery, and matrix receipts retain their original measurement boundaries."""
from __future__ import annotations

import json
from dataclasses import replace
from zipfile import ZipFile

import pytest
from _helpers import evaluate_clean_step
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.export import matrix_projection as matrix_origin
from mindie_agent.sim.export.agent_brief import build_agent_brief_v2, encode_agent_brief
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.surface_validation import validate_export_bundle
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.schema.bench_matrix import (
    HardwareNominalSpec,
    MatrixCellDisposition,
    MatrixSpec,
    ParallelArmSpec,
)
from mindie_agent.sim.schema.report import NS_PER_MS, SlaDimensionReceipt

pytestmark = pytest.mark.tier0


@pytest.mark.case_timeout(90)
def test_ttft_failure_retains_passing_decode_dimension(tmp_path) -> None:
    prefill = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend910_9362",
        phase="prefill",
        layers=1,
        tp=1,
        quant="bf16",
        prompt_tokens=256,
        output_tokens=64,
        concurrency=1,
        ttft_slo_ms=0.1,
        tpot_slo_ms=50.0,
        enrich=True,
    )
    decode = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend910_9362",
        phase="decode",
        layers=1,
        tp=1,
        quant="bf16",
        prompt_tokens=256,
        output_tokens=64,
        concurrency=1,
        ttft_slo_ms=0.1,
        tpot_slo_ms=50.0,
        enrich=True,
    )
    ttft_obs = prefill.evaluated_origin.summary.step_span_ns / NS_PER_MS
    tpot_obs = decode.evaluated_origin.summary.step_span_ns / NS_PER_MS
    assert ttft_obs > 0.1
    assert 0.0 < tpot_obs < 50.0

    ttft_dim = SlaDimensionReceipt(
        metric="ttft_ms",
        quantile=0.99,
        context_basis="context",
        delivery_boundary="prefill_commit",
        rv="step_latency",
        target=Slot.of(0.1),
        observed=Metric.present(ttft_obs),
        status="FAIL",
        sample_count=1,
        effective_sample_count=1.0,
        ci_halfwidth_ms=Metric.unobserved(),
        tail_status="certified",
        evidence_ref=prefill.evaluated_origin.receipt_sha256,
    )
    tpot_dim = SlaDimensionReceipt(
        metric="tpot_ms",
        quantile=0.99,
        context_basis="context",
        delivery_boundary="device_commit",
        rv="step_latency",
        target=Slot.of(50.0),
        observed=Metric.present(tpot_obs),
        status="PASS",
        sample_count=1,
        effective_sample_count=1.0,
        ci_halfwidth_ms=Metric.unobserved(),
        tail_status="certified",
        evidence_ref=decode.evaluated_origin.receipt_sha256,
    )
    kpis = replace(
        decode.bundle.kpi_receipt.value,
        sla_dimensions=(ttft_dim, tpot_dim),
        sla_verdict="FAIL",
        tail_status="certified",
        sla_metric=Slot.of("ttft_ms"),
        sla_target_ms=Slot.of(0.1),
    )
    sealed = validate_export_bundle(replace(
        decode.bundle,
        kpi_receipt=Slot.of(kpis),
        delivery=replace(decode.bundle.delivery, sla_verdict="FAIL") if decode.bundle.delivery is not None else None,
    ))
    brief = json.loads(encode_agent_brief(build_agent_brief_v2(sealed)))
    assert brief["kpis"]["sla_verdict"] == "FAIL"
    ttft_out, tpot_out = brief["kpis"]["sla_dimensions"]
    assert ttft_out["status"] == "FAIL" and ttft_out["observed"] == pytest.approx(ttft_obs)
    assert tpot_out["status"] == "PASS" and 0.0 < tpot_out["observed"] < 50.0
    html = export_html_workbench(sealed, tmp_path / "sla_fail.html").read_text(encoding="utf-8")
    assert "FAIL" in html and "PASS" in html and "TTFT" in html and "TPOT" in html


@pytest.mark.case_timeout(90)
def test_single_token_output_goodput_matches_workbook(tmp_path) -> None:
    workbook = tmp_path / "solve.xlsx"
    res = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend950DT_9582",
        phase="prefill",
        layers=1,
        tp=1,
        quant="bf16",
        prompt_tokens=256,
        output_tokens=1,
        concurrency=1,
        enrich=True,
    )
    bundle = validate_export_bundle(res.bundle)
    assert bundle.delivery is not None
    assert bundle.delivery.hbm_feasible is True
    assert bundle.delivery.service_window_scope == "one_token_completion"
    assert bundle.memory_ledger.stage_budgets[0].headroom_bytes > 0
    assert bundle.kpi_receipt.value.tpot_mean_ctx_ms.status == "not_applicable"
    serving_tps = bundle.delivery.serving_output_tps_per_die.value
    input_tps = bundle.delivery.input_tps.value
    assert input_tps == pytest.approx(serving_tps * 256.0)
    ttft_ms = bundle.kpi_receipt.value.step_span_ns / NS_PER_MS
    assert serving_tps == pytest.approx(1000.0 / ttft_ms, rel=1e-3)

    export_bilingual_workbooks(bundle, workbook, lang="en")
    with ZipFile(workbook) as archive:
        values = "".join(
            archive.read(name).decode()
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
    assert str(round(serving_tps, 3)) in values or str(serving_tps) in values


def test_matrix_auto_max_retains_identity_and_sealed_traffic() -> None:
    sku = "Ascend950DT_9582"
    arm = ParallelArmSpec.create("single")
    res = evaluate_clean_step(
        "qwen3-8b",
        sku,
        phase="decode",
        layers=1,
        tp=1,
        quant="bf16",
        prompt_tokens=128,
        output_tokens=16,
        concurrency=16,
        enrich=True,
    )
    nominal = HardwareNominalSpec.from_ascend_profile(sku, profiles()[sku])
    rows, reverse, keys, step, dag = matrix_origin.project_matrix_cell(
        res.bundle,
        parsed_case=res.case,
        topology=Topology(res.case.machine, res.case.runtime.parallel),
        step_req=res.request,
        cell_id=res.bundle.case_digest,
        model_id="qwen3-8b",
        sku=sku,
        nominal_spec=nominal,
        phase="decode",
        seq_len=128,
        cliff_kind="anchor",
        concurrency=16,
        arm=arm,
        arm_display_id=arm.arm_id,
        stage="before",
    )
    spec = MatrixSpec.create(
        models=("qwen3-8b",),
        skus=(sku,),
        phases=("decode",),
        seq_min=128,
        seq_max=128,
        concurrencies=("auto_max",),
        parallel_arms=(arm,),
        auto_physical_cliffs=False,
    )
    disposition = MatrixCellDisposition(
        cell_id=step.cell_id,
        model_id="qwen3-8b",
        sku=sku,
        phase="decode",
        seq_len=128,
        requested_concurrency="auto_max",
        parallel_arm=arm.arm_id,
        stage="before",
        disposition="evaluated",
        reason="",
        resolved_concurrency=Slot.of(16),
    )
    manifest = matrix_origin.finalize_operator_matrix_manifest(
        spec=spec,
        nominal_specs={sku: nominal},
        cliffs=(),
        hbm_receipts=(),
        rows=rows,
        step_summaries=(step,),
        reverse_index=reverse,
        canonical_keys=keys,
        step_dags={step.cell_id: dag},
        cell_dispositions=(disposition,),
    )
    cell, = manifest.cell_dispositions
    step_out, = manifest.step_summaries
    assert cell.requested_concurrency == "auto_max"
    assert cell.resolved_concurrency.value == step_out.concurrency == 16
    kv_bytes_per_token = 2 * 8 * 128 * 2  # K/V x KV heads x head dimension x BF16 bytes
    assert step_out.kv_read_bytes == 16 * 128 * kv_bytes_per_token
    assert step_out.new_kv_write_bytes == 16 * kv_bytes_per_token
    model_bytes = step_out.active_weight_bytes + step_out.kv_read_bytes + step_out.new_kv_write_bytes
    seconds = step_out.sim_step_us.value / 1_000_000
    assert step_out.model_mbu_pct == pytest.approx(
        100 * model_bytes / (step_out.model_hbm_peak_bytes_per_s.value * seconds)
    )
