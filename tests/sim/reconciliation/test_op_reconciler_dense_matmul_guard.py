# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense MatMul alignment requires compatible geometry and model structure."""

from dataclasses import replace
from math import prod
from pathlib import Path

import pytest
from mindie_agent.profiler.reconcile.engine import (
    reconcile_four_layer as engine_reconcile_four_layer,
)
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.profiler.reconcile.op_align import align_kernels
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SemanticRegion,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.reconciliation import (
    CaptureAccounting,
    ObservedKernel,
    ProfilerCapture,
    ReconciliationReport,
    project_expected_step_plan,
    project_observed_step_bundle,
)
from mindie_agent.sim.reconciliation.contracts import classify_observed_kernel_signature
from mindie_agent.sim.reconciliation.projection import project_expected_kernel

pytestmark = pytest.mark.tier0

Shape = tuple[int, ...]
Prediction = tuple[EvaluatedKernelReceipt, PhysicalKernelOp]
_DENSE = MatrixKernelSpec(m=1, k=5120, n=17408, layout_b="ND", transpose_b=False)
_ROUTER = replace(_DENSE, n=128)
_GROUPED = replace(_DENSE, variant="grouped_gemm", n=1536, grouped=Slot.of(GroupedMatrixParams()))


def _layout(name: str, shape: Shape) -> PhysicalTensorLayout:
    size = 2 * prod(shape)
    return PhysicalTensorLayout(name, shape, shape, "ND", DTypeCode.BF16, size, size)


def _prediction(
    spec: MatrixKernelSpec, *, op_id: str = "layer.0.gate_up", family: str = "matrix",
    symbol: str = "MatMulV3", expansion: tuple[str, ...] = (), start_ns: int = 0,
) -> Prediction:
    key = (0, 0, 0, op_id)
    abi = ResolvedAbiCapability(
        family, symbol, True, EMPTY_SLOT, "aclnn", "auto_default", EMPTY_SLOT,
        device_kernel_expansion=expansion,
    )
    inputs = (_layout("activation", (spec.m, spec.k)), _layout("weight", (spec.k, spec.n)))
    op = PhysicalKernelOp(key, (op_id,), family, abi, inputs, (), spec, 0, EMPTY_SLOT, 0, "eager", (), ())
    duration_us = 3.8
    duration_ns = round(duration_us * 1000)
    kernel = EvaluatedKernelReceipt(
        occurrence_key=key, aclnn_symbol=symbol, family=family, stream_id=0, core_type="AIC",
        start_us=start_ns / 1000, duration_us=duration_us, l_star_us=1, gap_vs_l_star_us=2.8,
        compute_ops=2 * spec.m * spec.k * spec.n, hbm_read_bytes=0, hbm_write_bytes=0,
        hbm_total_bytes=0, link_bytes=0, mfu=0, mbu=0, link_util=0, bound_type="aic",
        start_ns=start_ns, end_ns=start_ns + duration_ns, duration_ns=duration_ns,
    )
    return kernel, op


def _observed(
    symbol: str, shapes: tuple[Shape, ...] | None, formats: tuple[str, ...] = (),
    dtypes: tuple[str, ...] = (), *, start_ns: int = 0, duration_us: float = 111,
) -> ObservedKernel:
    family, collective = classify_observed_kernel_signature(symbol, symbol)
    return ObservedKernel(
        symbol, symbol, "AIC", start_ns, duration_us, input_shapes=shapes, family=family,
        collective_kind=collective, input_formats=formats, input_dtypes=dtypes,
    )


def _align(prediction: Prediction, *observed: ObservedKernel) -> dict[int, int]:
    kernel, op = prediction
    key = op.occurrence_key
    return align_kernels((project_expected_kernel(kernel, op),), observed, {key: None})


def _report(prediction: tuple[Prediction, ...], *observed: ObservedKernel) -> ReconciliationReport:
    hw = resolve_hardware_env("Ascend910_9382", mode="disabled")
    kernels = tuple(kernel for kernel, _ in prediction)
    ops = tuple(op for _, op in prediction)
    region = SemanticRegion("ffn", "linear_projection", "target", 0, 0, tuple(op.occurrence_key[-1] for op in ops))
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((0, ops),), (region,), ())
    duration_ns = kernels[-1].end_ns
    summary = StepSummaryMetrics(
        step_span_us=duration_ns / 1000, l_star_step_us=1, overlap_efficiency=0, mfu=0, mbu=0, link_util=0,
        effective_tokens_per_step=1, tpot_ms=Metric.unobserved(), ttft_ms=Metric.unobserved(),
        goodput_prefill_tps_per_die=0, goodput_decode_tps_per_die=0,
        exposed_cube_us=duration_ns / 1000, step_span_ns=duration_ns,
    )
    budget = int(hw.installed_hbm_bytes * hw.usable_hbm_ratio)
    receipt = EvaluatedOriginReceipt(
        plan.physical_plan_sha256, hw, "model", kernels,
        MemoryCapacityReceipt(hw.installed_hbm_bytes, budget, 0, 0, 0, 0, 0, budget, True),
        summary, Metric.unobserved(),
    )
    capture = ProfilerCapture("capture://test/matmul", "1" * 64, "model", 0, "eager", observed,
                              CaptureAccounting(0, 0, 0, 0, 0))
    expected = project_expected_step_plan(receipt, plan, rank=capture.rank, scope="model", fit_capture_uris=())
    observed_bundle = project_observed_step_bundle(capture)
    return engine_reconcile_four_layer(expected, observed_bundle, scope="model")


@pytest.mark.parametrize(("pred_symbol", "obs_symbol", "expansion"), (
    ("MatMulV3", "MatMulV3", ()),
    ("aclnnMm", "Mm", ()),
    ("aclnnMm", "MatMulV3", ("MatMulV3",)),
    ("aclnnMm", "MatMulV3", ()),
), ids=("exact-symbol", "normalized-symbol", "abi-expansion", "family"))
def test_dense_ffn_never_binds_moe_router_in_any_matching_phase(
    pred_symbol: str, obs_symbol: str, expansion: tuple[str, ...],
) -> None:
    prediction = _prediction(_ROUTER, op_id="layer.0.router", symbol=pred_symbol, expansion=expansion)
    dense = _observed(obs_symbol, ((1, 5120), (5120, 17408)))
    grouped = _observed("GroupedMatmulV4", None, start_ns=200_000)
    assert _align(prediction, dense, grouped) == {}
    router = replace(dense, input_shapes=((1, 5120), (5120, 128)))
    assert _align(prediction, router, grouped) == {0: 0}


@pytest.mark.parametrize("shapes", (
    ((1, 4096), (4096, 17408)),
    ((1, 5120), (5120, 17536)),
    ((488, 5120), (5120, 128)),
), ids=("wrong-k", "wrong-n", "router-n-mismatch"))
def test_dense_projection_rejects_each_wrong_axis(shapes: tuple[Shape, ...]) -> None:
    prediction = _prediction(_DENSE)
    observed = _observed("MatMulV3", shapes)
    assert _align(prediction, observed) == {}
    report = _report((prediction,), observed)
    assert tuple(row.match_status for row in report.layer1_ops) == ("missing_in_silicon", "extra_in_silicon")


def test_dense_projection_accepts_runtime_token_count_variance_with_exact_kn() -> None:
    # Real serving prefill captures can run M=488 for a 512-token declared prompt;
    # immutable weight geometry (K, N) still uniquely identifies the projection.
    spec = replace(_DENSE, m=512, k=5120, n=10240, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8)
    row = _observed(
        "aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3",
        ((488, 5120), (320, 320, 16, 32), (10240,), (488,)),
        ("ND", "FRACTAL_NZ", "ND", "ND"),
        ("INT8", "INT8", "DT_BF16", "FLOAT"),
    )
    assert _align(_prediction(spec, symbol="aclnnQuantMatmulV5"), row) == {0: 0}


@pytest.mark.parametrize(("spec", "symbol", "shapes", "formats", "dtypes"), (
    (_DENSE, "MatMulV3", ((1, 5120), (5120, 17408)), ("ND", "ND"), ()),
    (_DENSE, "aclnnMatmul", ((1, 5120), (17408, 5120)), ("ND", "ND"), ()),
    (replace(_DENSE, k=65, n=129), "MatMulV3", ((1, 65), (9, 5, 16, 16)), ("ND", "FRACTAL_NZ"), ()),
    (replace(_DENSE, k=65, n=129), "MatMulV3", ((1, 65), (5, 9, 16, 16)), ("ND", "NZ"), ()),
    (replace(_DENSE, m=6), "aclnnMm", ((2, 3, 5120), (5120, 17408)), ("ND", "ND"), ()),
    (replace(_DENSE, m=6, k=65, n=129), "MatMulV3",
     ((2, 5, 1, 16, 16), (5, 5, 16, 32)), ("FRACTAL_NZ", "FRACTAL_NZ"), ()),
    (replace(_DENSE, padded_m=16), "MatMulV3", ((16, 5120), (5120, 17408)), ("ND", "ND"), ()),
    (replace(_DENSE, m=6, transpose_a=True), "aclnnMatmul", ((5120, 6), (5120, 17408)), ("ND", "ND"), ()),
    (replace(_DENSE, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8), "QuantBatchMatmulV3",
     ((1, 5120), (544, 320, 16, 32), (1, 17408), (), (17408,)),
     ("ND", "FRACTAL_NZ", "ND", "NULL", "ND"), ("INT8", "INT8", "FLOAT", "DT_UNDEFINED", "INT32")),
    (replace(_DENSE, dtype_b=DTypeCode.INT4), "WeightQuantBatchMatmulV2",
     ((1, 5120), (5120, 2176), (20, 17408), (17408,)), ("ND", "ND", "ND", "ND"), ("DT_BF16", "INT32")),
    (replace(_DENSE, dtype_a=DTypeCode.INT4, dtype_b=DTypeCode.INT4), "QuantBatchMatmulV3",
     ((1, 640), (17408, 640)), ("ND", "ND"), ("INT32", "DT_INT32")),
    (replace(_DENSE, dtype_b=DTypeCode.MXFP4), "WeightQuantBatchMatmulV2",
     ((1, 5120), (17408, 2560), (17408,)), ("ND", "ND", "ND"), ("BF16", "UINT8")),
    (replace(_DENSE, dtype_b=DTypeCode.INT4), "WeightQuantBatchMatmulV2",
     ((1, 5120), (272, 320, 16, 8)), ("ND", "FRACTAL_NZ"), ("BF16", "INT32")),
), ids=("nd", "transposed-nd", "padded-nz", "transposed-nz", "batched-activation", "batched-nz",
        "padded-m", "transposed-activation", "quant-auxiliaries", "int4-packed-n", "int4-packed-k",
        "mxfp4-packed-k", "int4-packed-nz"))
def test_valid_dense_matrix_geometry(
    spec: MatrixKernelSpec, symbol: str, shapes: tuple[Shape, ...], formats: tuple[str, ...], dtypes: tuple[str, ...],
) -> None:
    row = _observed(symbol, shapes, formats, dtypes)
    assert _align(_prediction(spec, symbol=symbol), row) == {0: 0}
    # A recognized matrix family must accept the same geometry even if ABI aliases differ.
    alias = "aclnnMm" if symbol != "aclnnMm" else "MatMulV3"
    assert _align(_prediction(spec, symbol=alias), row) == {0: 0}


def test_explicit_physical_input_layout_is_accepted() -> None:
    pred, op = _prediction(_DENSE)
    weight = replace(op.inputs[1], physical_shape=(5120, 17472))
    physical = replace(op, inputs=(op.inputs[0], weight))
    row = _observed("MatMulV3", ((1, 5120), weight.physical_shape), ("ND", "ND"))
    assert _align((pred, physical), row) == {0: 0}


def test_packing_requires_compatible_dtype_evidence() -> None:
    row = _observed("MatMulV3", ((1, 5120), (5120, 2176)), ("ND", "ND"), ("BF16", "INT32"))
    assert _align(_prediction(_DENSE), row) == {}
    assert _align(_prediction(replace(_DENSE, dtype_b=DTypeCode.INT4)), replace(row, input_dtypes=("BF16", "INT4"))) == {}


def test_profiled_int8_nz_matmul_matches() -> None:
    path = Path(__file__).with_name("fixtures") / "real_c4_w8a8c8_tp4_piecewise.csv"
    observed = next(
        row for row in read_kernel_details(path, rank_csvs=())
        if row.kernel_type == "QuantBatchMatmulV3" and row.input_shapes
        and row.input_shapes[:2] == ((4, 5120), (80, 320, 16, 32))
    )
    spec = MatrixKernelSpec(m=4, k=5120, n=2560, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8)
    assert _align(_prediction(spec, symbol=observed.name), observed) == {0: 0}


@pytest.mark.parametrize("shapes", (None, (), ((1, 5120),), ((1, 5120), ()), ((1, 5120), (0, 5120))))
def test_missing_matrix_telemetry_does_not_reject_valid_alignment(shapes: tuple[Shape, ...] | None) -> None:
    row = _observed("MatMulV3", shapes)
    assert _align(_prediction(_DENSE), row) == {0: 0}
    assert _align(_prediction(_DENSE, symbol="aclnnMm"), row) == {0: 0}
    router = _prediction(_ROUTER, op_id="layer.0.router", family="router")
    marker = _observed("MoeGatingTopKSoftmax", None, start_ns=200_000)
    assert _align(router, row, marker) == {0: 0}


def test_optional_matrix_scale_cannot_supply_missing_weight_geometry() -> None:
    row = _observed("WeightQuantBatchMatmulV2", ((1, 5120), (), (40, 17408)))
    assert _align(_prediction(_DENSE, symbol=row.name), row) == {0: 0}


@pytest.mark.parametrize("marker", (
    "GroupedMatmulV4", "MoeGatingTopKSoftmax", "MoeInitRoutingV3",
    "MoeTokenUnpermute", "Dispatch", "Combine",
))
def test_native_moe_markers_allow_router_with_missing_shapes(marker: str) -> None:
    router = _prediction(_ROUTER, op_id="layer.0.router", family="router")
    matrix = _observed("MatMulV3", None)
    assert _align(router, matrix) == {}
    assert _align(router, matrix, _observed(marker, None, start_ns=200_000)) == {0: 0}


@pytest.mark.parametrize("observed_shapes", (None, ((1, 5120), (5120, 17408))))
def test_moe_prediction_against_dense_capture_reports_structure_mismatch(
    observed_shapes: tuple[Shape, ...] | None,
) -> None:
    router = _prediction(_ROUTER, op_id="layer.0.router", family="moe_routing")
    grouped = _prediction(
        _GROUPED, op_id="layer.0.expert_up", family="grouped_gemm", symbol="GroupedMatmulV4", start_ns=3800,
    )
    report = _report((router, grouped), _observed("MatMulV3", observed_shapes))
    assert "dense_moe_structural_mismatch:predicted_moe_observed_dense" in report.regression_flags
    assert tuple(row.match_status for row in report.layer1_ops) == (
        "missing_in_silicon", "missing_in_silicon", "extra_in_silicon",
    )
    assert report.overall_op_mape_pct is None
    assert report.overall_step_ape_pct is None
    assert report.accuracy_gate is not None and not report.accuracy_gate.passed


def test_dense_prediction_against_moe_capture_reports_structure_mismatch() -> None:
    router = _observed("MatMulV3", None)
    grouped = _observed("GroupedMatmulV4", ((1, 5120), (128, 5120, 1536)), start_ns=200_000)
    report = _report((_prediction(_DENSE),), router, grouped)
    assert "dense_moe_structural_mismatch:predicted_dense_observed_moe" in report.regression_flags
    assert tuple(row.match_status for row in report.layer1_ops) == (
        "missing_in_silicon", "extra_in_silicon", "extra_in_silicon",
    )
    assert report.overall_op_mape_pct is None
    assert report.overall_step_ape_pct is None
    assert report.accuracy_gate is not None and not report.accuracy_gate.passed
