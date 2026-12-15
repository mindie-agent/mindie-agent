# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real kernel_details.csv loading, plan-to-trace diffing, and 1-screen explain tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.sim.agent import explain, predict
from mindie_agent.sim.explain import (
    ONE_SCREEN_MAX_LINES,
    CausalExplainMapBuilder,
    KernelTraceEntry,
    explain_against_trace,
    kernel_trace_from_plan,
    load_kernel_details_csv,
)
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "reconciliation" / "fixtures"
_REAL_PREFILL_CSV = _FIXTURE_DIR / "real_pf_prefill_only.csv"
_REAL_EP_CSV = _FIXTURE_DIR / "real_ep_dsv32_3l.csv"


def test_load_real_ascend_kernel_details_csv_parses_shapes_dtypes_and_timings() -> None:
    """Parse real msprof kernel_details.csv with triple-quoted shapes and DT_* dtypes."""
    entries = load_kernel_details_csv(_REAL_PREFILL_CSV)
    assert len(entries) >= 50
    rmsnorm = next(e for e in entries if e.symbol == "RmsNorm")
    assert rmsnorm.stream_id == 61
    assert rmsnorm.duration_ns == 6887
    assert rmsnorm.input_shapes == ((967, 2560), (2560,))
    assert rmsnorm.output_shapes == ((967, 2560), (967, 1))
    assert rmsnorm.dtypes == ("bf16", "bf16")

    matmul = next(e for e in entries if "MatMulV3" in e.symbol)
    assert matmul.input_shapes == ((967, 2560), (6144, 2560))
    assert matmul.output_shapes == ((967, 6144),)
    assert matmul.duration_ns == 82175

    limited = load_kernel_details_csv(_REAL_EP_CSV, device_id=0, limit=10)
    assert len(limited) == 10
    assert all(e.stream_id == 47 for e in limited)

    with pytest.raises(FileNotFoundError, match="kernel_details_csv_not_found"):
        load_kernel_details_csv(_FIXTURE_DIR / "does_not_exist.csv")


def test_explain_against_trace_csv_with_real_plan_and_root_cause_attribution() -> None:
    """Compare a real compiled PhysicalKernelPlan against real kernel_details.csv and trace causes."""
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=ParallelSpec(tp=2),
        opt=OptimizationSpec(quant="bf16"),
        env=RuntimeEnv(stack="vllm-ascend"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    pred = predict(spec, request=DecodeRequest(bs=1, ctx=128))
    assert pred.physical_plan is not None
    assert pred.explain_map is not None

    plan_entries = kernel_trace_from_plan(pred.physical_plan, pred.evaluated_origin)
    assert len(plan_entries) >= 10
    assert all(e.duration_ns is not None and e.duration_ns >= 0 for e in plan_entries)

    # Exact self-match on real plan entries.
    self_diff = explain_against_trace(pred.physical_plan, plan_entries, explain_map=pred.explain_map, receipt=pred.evaluated_origin)
    assert self_diff.exact_order_match is True
    assert self_diff.first_divergence_index is None

    # Diff real plan directly against real on-disk kernel_details.csv through explain().
    for fmt in ("text", "md", "json"):
        report = explain(pred, against_trace=_REAL_PREFILL_CSV, fmt=fmt)
        assert report.trace_diff is not None
        assert report.trace_diff.exact_order_match is False
        assert report.trace_diff.first_divergence_index == 0
        assert report.trace_diff.observed_count >= 50
        if fmt == "json":
            parsed = json.loads(report.rendered)
            assert parsed["header"]["sku"] == "Ascend950DT_9582"
            assert parsed["trace_diff"]["exact_order_match"] is False
        else:
            lines = report.rendered.splitlines()
            assert len(lines) <= ONE_SCREEN_MAX_LINES
            assert "SKU:Ascend950DT_9582" in lines[0]


def test_signature_mismatch_after_earlier_extra_kernel_uses_observed_index() -> None:
    """An extra kernel before an aligned signature mismatch must not mis-index observed entries."""
    emap = (
        CausalExplainMapBuilder(total_step_ns=100_000)
        .add_spec_field("opt.quant", label="quant")
        .add_policy_decision("rule:gemm_dtype", from_spec_fields=("opt.quant",))
        .add_logical_op("op:qkv", from_decisions=("rule:gemm_dtype",))
        .add_physical_kernel("k:qkv", symbol="MatMulV3", duration_ns=80_000, from_logical_ops=("op:qkv",))
        .build()
    )
    k0 = KernelTraceEntry("k:norm", "RmsNorm", stream_id=0, dtypes=("bf16",))
    k1 = KernelTraceEntry("k:qkv", "MatMulV3", stream_id=0, dtypes=("bf16",))
    obs_extra = KernelTraceEntry("obs:cast", "Cast", stream_id=0)
    obs_qkv_bad = KernelTraceEntry("obs:qkv", "MatMulV3", stream_id=1, dtypes=("fp16",))

    diff = explain_against_trace((k0, k1), (k0, obs_extra, obs_qkv_bad), explain_map=emap)
    assert diff.exact_order_match is False
    assert diff.first_divergence_kind == "extra_kernel"
    assert len(diff.signature_mismatches) == 1
    sm = diff.signature_mismatches[0]
    assert sm.index == 1
    assert sm.observed_index == 2
    assert sm.mismatch_fields == ("stream_id", "dtypes")
    assert sm.root_spec_fields == ("opt.quant",)
    assert sm.root_policy_decisions == ("rule:gemm_dtype",)
