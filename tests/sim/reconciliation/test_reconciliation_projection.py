# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the read-only projection from Sim evidence to shared value records."""

from dataclasses import asdict, replace
from pathlib import Path
from traceback import walk_tb
from typing import Literal, cast

import pytest
from mindie_agent.contracts.capture_evidence import CaptureEvidence
from mindie_agent.contracts.reconciliation import (
    ClockIntervalSample,
    ExpectedAttentionGeometry,
    ExpectedCollectiveGeometry,
    ExpectedMatrixGeometry,
    ExpectedRegionSpec,
    ExpectedStepSummary,
    ExpectedTensorLayout,
    ObservedCapturePair,
    ObservedKernelPMU,
    ObservedKernelRecord,
    ObservedNonKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    ObservedTraceStep,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DTypeCode,
    FabricTier,
    LinkCalibrationOverlay,
    ObservedClockSpec,
    PrimitiveTableBinding,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    canonical_sha256,
)
from mindie_agent.sim.ir.feature_plan import FeatureExecutionReceipt, StepPhase
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    GroupedMatrixParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    MlaParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    NonKernelRecord,
    NonKernelRecordLedger,
    ReceiptScope,
    StepCaptureSummary,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SemanticRegion,
)
from mindie_agent.sim.ir.pipeline_schedule import (
    KernelMicroarchTelemetry,
    KernelPipelineSchedule,
    PipeName,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.reconciliation import (
    CaptureAccounting,
    CapturePair,
    ClockSample,
    KernelPMU,
    ObservedKernel,
    ProfilerCapture,
    StepSelection,
    project_expected_step_plan,
    project_observed_capture_pair,
    project_observed_step_bundle,
)
from mindie_agent.sim.reconciliation.campaign_integrity import nominal_spec_for_sku
from mindie_agent.sim.reconciliation.contracts import CampaignIntegrityError, TraceStep
from mindie_agent.sim.reconciliation.ruler import compile_reconciliation_step
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

Prediction = tuple[EvaluatedOriginReceipt, PhysicalKernelPlan]


def _op(
    name: str, spec: LeafKernelSpec, *, family: str, rank: int = 2, source: str | None = None,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(
        "test_kernel", f"aclnn_{name}", True, Slot(), "aclnn", "caller", Slot(),
        device_kernel_expansion=(f"device_{name}",),
    )
    layout = PhysicalTensorLayout("activation", (3, 32), (1, 2, 16, 16), "NZ", DTypeCode.BF16, 192, 1024)
    return PhysicalKernelOp(
        (rank, 0, 0, name), (source or name,), family, abi, (layout,), (), spec,
        0, Slot(), 0, "eager", (), (),
    )


def _row(op: PhysicalKernelOp, start_us: float) -> EvaluatedKernelReceipt:
    start_ns = round(start_us * 1000)
    return EvaluatedKernelReceipt(
        occurrence_key=op.occurrence_key, aclnn_symbol=op.abi_binding.aclnn_symbol, family=op.family,
        stream_id=op.stream_id, core_type="AIC", start_us=start_us, duration_us=3.875, l_star_us=2.125,
        gap_vs_l_star_us=1.75, compute_ops=4096, hbm_read_bytes=200, hbm_write_bytes=100,
        hbm_total_bytes=300, link_bytes=0, mfu=0.3, mbu=0.4, link_util=0, bound_type="aic",
        start_ns=start_ns, end_ns=start_ns + 3875, duration_ns=3875, traffic_basis="executed_leaf",
    )


@pytest.fixture
def prediction() -> Prediction:
    sku = "Ascend910_9362"
    arch = DieMicroarchSpec(
        12, 24, 1.5e9, 512, 128, 128, 256, 512, 1024, nominal_clock_hz=1.4e9,
        hbm_read_gbps=1200, hbm_write_gbps=800, hbm_rw_alpha=0.25,
    )
    hw = ResolvedHardwareEnv(
        sku, "A3", 2, 4096, 0.75, (), (), 1500,
        tuple(
            LinkCalibrationOverlay(tier, bw, 1.0, True, "base_profile")
            for tier, bw in (
                ("d2d_inter_node", 0), ("d2d_intra_node", 24), ("d2d_inter_node", 50),
                ("d2d_intra_node", 99), ("d2d_inter_node", 75), ("d2d_inter_pod", -1),
            )
        ),
        PrimitiveTableBinding("disabled", sku, "", (), ()), microarch=Slot.of(arch),
        observed_clock=Slot.of(ObservedClockSpec(1400, 1350, 1325, "measured_probe")),
    )
    dense_spec = MatrixKernelSpec(m=3, n=64, k=32, padded_m=16, dtype_b=DTypeCode.INT8, transpose_a=True)
    dense = _op("dense", dense_spec, family="matrix", source="linear")
    grouped = _op(
        "moe", replace(dense_spec, variant="grouped_gemm"),
        family="grouped_gemm",
    )
    gqa = _op(
        "gqa", AttentionKernelSpec(
            variant="gqa_prefill", phase="prefill", query_tokens=8, num_q_heads=16, num_kv_heads=4, head_dim=96,
        ), family="attention",
    )
    mla = _op(
        "mla", AttentionKernelSpec(
            variant="mla_decode", phase="decode", query_tokens=2, num_q_heads=32, head_dim=192,
            mla=Slot.of(MlaParams(kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64)),
        ), family="mla",
    )
    collective = replace(
        _op("collective", CollectiveKernelSpec(collective="alltoall", comm_axis="ep"), family="collective"),
        hccl_group=Slot.of(HcclCommGroup("ep", (2, 3, 4, 5), "HCCS", fabric_tier="d2d_intra_8p")),
    )
    embedding = _op("embedding", dense_spec, family="embedding")
    peer = _op("peer", dense_spec, family="matrix", rank=3)
    regions = (
        SemanticRegion("ffn", "linear_projection", "target", 0, 0, ("linear", "moe")),
        SemanticRegion("attn", "latent_attention", "target", 0, 0, ("gqa", "mla")),
        SemanticRegion("comm", "reshard_collective", "target", 0, 0, ("collective",)),
        SemanticRegion("embed", "embedding_table", "target", 0, -1, ("embedding",)),
    )
    ops = (dense, grouped, gqa, mla, collective, embedding)
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((2, ops), (3, (peer,))), regions, ())
    rows = tuple(_row(op, 4.0 * index) for index, op in enumerate(ops))
    comm = replace(rows[4], core_type="HCCL", bound_type="link", link_bytes=1024, fabric_tier="d2d_intra_node")
    summary = StepSummaryMetrics(
        26.5, 10, 0.7, 0.4, 0.3, 0.2, 8, Metric.unobserved(), Metric.unobserved(), 0, 100,
        step_span_ns=26_500, idle_or_wait_ns=4500, host_dispatch_work_us=3.25,
        exposed_host_bubble_us=2, exposed_cube_us=8, exposed_vector_us=4, exposed_hbm_us=3,
        exposed_comm_us=4, exposed_aicpu_us=1,
    )
    receipt = EvaluatedOriginReceipt(
        plan.physical_plan_sha256, hw, "model", (comm, _row(peer, 1.0), rows[2], rows[3], rows[1], rows[5], rows[0]),
        MemoryCapacityReceipt(4096, 3072, 0, 0, 0, 0, 0, 3072, True), summary, Metric.unobserved(),
        step_capture_summary=Slot.of(StepCaptureSummary(capture_mode="aclgraph_piecewise")),
    )
    return receipt, plan


def test_expected_step_projects_evaluated_values_and_geometry(prediction: Prediction) -> None:
    receipt, plan = prediction
    fit_uris = ("capture://example/fit-a", "capture://example/fit-b")
    projected = project_expected_step_plan(receipt, plan, rank=2, scope="model", fit_capture_uris=fit_uris)

    assert projected.receipt_sha256 == receipt.receipt_sha256
    assert projected.physical_plan_sha256 == plan.physical_plan_sha256
    assert (projected.rank, projected.scope, projected.phase, projected.capture_mode) == (
        2, "model", "mixed", "aclgraph_piecewise",
    )
    assert projected.fit_capture_uris == fit_uris
    assert projected.subgraph_ids == ()
    assert projected.summary == ExpectedStepSummary(26.5, 26_500, 4500, 0, 3.25, 2, 8, 4, 3, 4, 1)
    assert projected.regions == (
        ExpectedRegionSpec("ffn", "linear_projection", 0, 0, ("linear", "moe")),
        ExpectedRegionSpec("attn", "latent_attention", 0, 0, ("gqa", "mla")),
        ExpectedRegionSpec("comm", "reshard_collective", 0, 0, ("collective",)),
        ExpectedRegionSpec("embed", "embedding_table", 0, -1, ("embedding",)),
    )
    dense, moe, gqa, mla, comm, embedding = projected.kernels
    assert [row.occurrence_key[-1] for row in projected.kernels] == ["dense", "moe", "gqa", "mla", "collective", "embedding"]
    originals = {row.occurrence_key: asdict(row) for row in receipt.kernels}
    for row in projected.kernels:
        original = originals[row.occurrence_key]
        assert {key: value for key, value in asdict(row).items() if key in original} == {
            key: original[key] for key in (
                "occurrence_key", "aclnn_symbol", "family", "core_type", "start_us", "duration_us",
                "l_star_us", "start_ns", "end_ns", "duration_ns", "mfu", "mbu", "bound_type",
                "hbm_read_bytes", "hbm_write_bytes", "link_bytes", "fabric_tier", "traffic_basis",
            )
        } | {"stream_id": -1}
    assert dense.matrix == ExpectedMatrixGeometry("dense_gemm", 3, 64, 32, 16, "bf16", "int8", True, False)
    assert moe.matrix == ExpectedMatrixGeometry("grouped_gemm", 3, 64, 32, 16, "bf16", "int8", True, True)
    assert (dense.spec_kind, dense.source_logical_ids, dense.device_kernel_expansion) == (
        "matrix", ("linear",), ("device_dense",),
    )
    assert dense.inputs == (ExpectedTensorLayout((3, 32), (1, 2, 16, 16), "NZ", "bf16"),)
    assert gqa.attention == ExpectedAttentionGeometry("gqa_prefill", "prefill", 8, 16, 4, 96)
    assert mla.attention == ExpectedAttentionGeometry("mla_decode", "decode", 2, 32, 1, 192, 512, 128, 64)
    assert comm.collective == ExpectedCollectiveGeometry("alltoall", "ep", "d2d_intra_8p", 4)
    assert embedding.collective is None
    assert dense.attention is gqa.matrix is comm.matrix is comm.attention is None


def test_matrix_group_slot_is_recognized_independently_of_variant(prediction: Prediction) -> None:
    receipt, plan = prediction
    row = receipt.kernels[-1]
    spec = MatrixKernelSpec(variant="mxfp8_gemm", grouped=Slot.of(GroupedMatrixParams()))
    op = _op("dense", spec, family="matrix")
    plan = replace(plan, kernels_by_rank=((2, (op,)),))
    receipt = replace(receipt, kernels=(row,), physical_plan_sha256=plan.physical_plan_sha256)
    kernel, = project_expected_step_plan(receipt, plan, rank=2, scope="model").kernels
    assert kernel.matrix is not None and kernel.matrix.is_grouped


@pytest.mark.parametrize(
    ("spec", "group_tier", "is_hccl", "link_bytes", "expected"),
    (
        (MatrixKernelSpec(), "infer", True, 0, ExpectedCollectiveGeometry("aclnn_dense", "", "d2d_intra_node", 2)),
        (MatrixKernelSpec(), "d2d_inter_node", False, 256,
         ExpectedCollectiveGeometry("aclnn_dense", "", "d2d_inter_node", 2)),
        (MatrixKernelSpec(), "infer", False, 0, None),
        (MatrixKernelSpec(), None, True, 256, None),
        (CollectiveKernelSpec(), None, False, 0, ExpectedCollectiveGeometry("allreduce", "tp", "d2d_intra_node", 0)),
    ),
)
def test_collective_geometry_uses_spec_and_resolved_group(
    prediction: Prediction, spec: LeafKernelSpec, group_tier: FabricTier | Literal["infer"] | None,
    is_hccl: bool, link_bytes: int, expected: ExpectedCollectiveGeometry | None,
) -> None:
    receipt, plan = prediction
    op = _op("dense", spec, family="matrix")
    if group_tier is not None:
        op = replace(op, hccl_group=Slot.of(HcclCommGroup("tp", (2, 3), "HCCS", fabric_tier=group_tier)))
    plan = replace(plan, kernels_by_rank=((2, (op,)),))
    row = replace(receipt.kernels[-1], core_type="HCCL" if is_hccl else "AIC",
                  link_bytes=link_bytes, fabric_tier="d2d_intra_node")
    receipt = replace(receipt, kernels=(row,), physical_plan_sha256=plan.physical_plan_sha256)
    kernel, = project_expected_step_plan(receipt, plan, rank=2, scope="model").kernels
    assert kernel.collective == expected


@pytest.mark.parametrize(
    ("bound", "expected"), (("aic", 1.0), ("aiv", 1.0), ("l2", 1.0), ("hbm", 0.0), ("link", 0.0), ("launch", 0.0)),
)
@pytest.mark.parametrize("pipe_busy_ns", (None, (), (("aic_cube", 0), ("sdma", -3))))
def test_clock_sensitivity_falls_back_to_bound_type(
    prediction: Prediction, bound: BoundType, expected: float, pipe_busy_ns: tuple[tuple[PipeName, int], ...] | None,
) -> None:
    receipt, plan = prediction
    row = receipt.kernels[-1]
    schedule = Slot() if pipe_busy_ns is None else Slot.of(
        KernelPipelineSchedule(row.occurrence_key, row.duration_ns, (), pipe_busy_ns=pipe_busy_ns),
    )
    receipt = replace(receipt, kernels=(replace(row, bound_type=bound, pipeline_schedule=schedule),))
    kernel, = project_expected_step_plan(receipt, plan, rank=2, scope="model").kernels
    assert (kernel.clock_sensitive_ratio, kernel.dominant_pipe) == (expected, bound)
    assert (kernel.pred_block_num, kernel.pred_mix_block_num) == (None, None)


@pytest.mark.parametrize("pipe", ("aic_mte2", "aiv_mte2", "aiv_mte3"))
def test_hbm_backpressure_is_invariant_to_aicore_clock(prediction: Prediction, pipe: PipeName) -> None:
    receipt, plan = prediction
    row = receipt.kernels[-1]
    schedule = KernelPipelineSchedule(row.occurrence_key, row.duration_ns, (), pipe_busy_ns=((pipe, row.duration_ns),))
    receipt = replace(receipt, kernels=(replace(row, bound_type="hbm", pipeline_schedule=Slot.of(schedule)),))
    kernel, = project_expected_step_plan(receipt, plan, rank=2, scope="model").kernels
    assert (kernel.clock_sensitive_ratio, kernel.dominant_pipe) == (0.0, pipe)


@pytest.mark.parametrize(("blocks", "expected"), (((12, 24), (12, 24)), ((0, 4), (None, 4)), ((0, 0), (None, None))))
def test_pipe_busy_time_and_block_telemetry(
    prediction: Prediction, blocks: tuple[int, int], expected: tuple[int | None, int | None],
) -> None:
    receipt, plan = prediction
    row = receipt.kernels[-1]
    # Include a physical HBM pipe label alongside the leaf pipeline's compute labels.
    hbm = cast(PipeName, "hbm")
    schedule = KernelPipelineSchedule(
        row.occurrence_key, row.duration_ns, (),
        pipe_busy_ns=(("aic_cube", 300), (hbm, 700), ("aiv_vec", 500), ("sdma", 0), ("aic_scalar", -10)),
    )
    receipt = replace(receipt, kernels=(replace(
        row, pipeline_schedule=Slot.of(schedule),
        microarch=Slot.of(KernelMicroarchTelemetry(block_dim=blocks[0], mix_block_dim=blocks[1])),
    ),))
    kernel, = project_expected_step_plan(receipt, plan, rank=2, scope="model").kernels
    assert kernel.clock_sensitive_ratio == pytest.approx(800 / 1500)
    assert kernel.dominant_pipe == "hbm"
    assert (kernel.pred_block_num, kernel.pred_mix_block_num) == expected


@pytest.mark.parametrize(
    ("scope", "subgraph_ids", "kernel_names"),
    (("body", (), ("dense", "moe", "gqa", "mla", "collective")), ("subgraph", ("ffn",), ("dense", "moe"))),
)
def test_scoped_projection_requires_receipt_for_whole_selected_scope(
    prediction: Prediction, scope: ReceiptScope, subgraph_ids: tuple[str, ...], kernel_names: tuple[str, ...],
) -> None:
    receipt, plan = prediction
    rank_rows = tuple(row for row in receipt.kernels if row.occurrence_key[0] == 2)
    with pytest.raises(ValueError, match="^reconciliation_scoped_host_metrics_unavailable$"):
        project_expected_step_plan(replace(receipt, scope=scope, kernels=rank_rows), plan,
                                   rank=2, scope=scope, subgraph_ids=subgraph_ids)
    scoped_rows = tuple(row for row in rank_rows if row.occurrence_key[-1] in kernel_names)
    scoped = replace(receipt, scope=scope, kernels=scoped_rows, step_capture_summary=Slot())
    projected = project_expected_step_plan(scoped, plan, rank=2, scope=scope, subgraph_ids=subgraph_ids)
    assert projected.scope == scope
    assert projected.subgraph_ids == subgraph_ids
    assert tuple(row.occurrence_key[-1] for row in projected.kernels) == kernel_names
    assert projected.summary.host_dispatch_work_us == scoped.summary.host_dispatch_work_us
    assert projected.capture_mode is None
    assert projected.phase == "mixed"
    with pytest.raises(ValueError, match="^reconciliation_scoped_host_metrics_unavailable$"):
        project_expected_step_plan(replace(scoped, kernels=(*scoped_rows, receipt.kernels[1])), plan,
                                   rank=2, scope=scope, subgraph_ids=subgraph_ids)


@pytest.mark.parametrize(
    ("receipt_scope", "scope", "subgraph_ids", "rank", "error"),
    (
        ("model", "model", (), 99, "reconciliation_unknown_rank:99"),
        ("model", "body", (), 2, "reconciliation_scope_mismatch"),
        ("model", "invalid", (), 2, "reconciliation_scope_mismatch"),
        ("model", "model", ("ffn",), 2, "reconciliation_subgraph_ids_mismatch"),
        ("subgraph", "subgraph", (), 2, "reconciliation_subgraph_ids_mismatch"),
        ("subgraph", "subgraph", ("missing",), 2, "reconciliation_unknown_subgraph_id"),
    ),
)
def test_invalid_scope_rank_and_subgraph(
    prediction: Prediction, receipt_scope: ReceiptScope, scope: ReceiptScope,
    subgraph_ids: tuple[str, ...], rank: int, error: str,
) -> None:
    receipt, plan = prediction
    with pytest.raises(ValueError, match=f"^{error}$"):
        project_expected_step_plan(replace(receipt, scope=receipt_scope), plan,
                                   rank=rank, scope=scope, subgraph_ids=subgraph_ids)


def test_plan_digest_and_hardware_must_both_match(prediction: Prediction) -> None:
    receipt, plan = prediction
    for invalid in (
        replace(receipt, physical_plan_sha256="different"),
        replace(receipt, hardware_env=replace(receipt.hardware_env, canonical_sku="different")),
    ):
        with pytest.raises(ValueError, match="^reconciliation_receipt_plan_mismatch$"):
            project_expected_step_plan(invalid, plan, rank=2, scope="model")


@pytest.mark.parametrize("phase", ["prefill", "denoise", "text_encode", "vae_decode", "vision_encode"])
def test_expected_phase_uses_receipt(prediction: Prediction, phase: StepPhase) -> None:
    receipt, plan = prediction
    feature = FeatureExecutionReceipt("feature", "stack", "shipping", phase, "colocated", ())
    receipt = replace(receipt, feature_receipt=Slot.of(feature))
    assert project_expected_step_plan(receipt, plan, rank=2, scope="model").phase == phase


def test_expected_phase_rejects_unsupported_phase(prediction: Prediction) -> None:
    receipt, plan = prediction
    feature = FeatureExecutionReceipt("feature", "stack", "shipping", cast(StepPhase, "unknown_phase"), "colocated", ())
    receipt = replace(receipt, feature_receipt=Slot.of(feature))
    with pytest.raises(ValueError, match="^reconciliation_unsupported_phase:unknown_phase$"):
        project_expected_step_plan(receipt, plan, rank=2, scope="model")


def _with_hardware(prediction: Prediction, hw: ResolvedHardwareEnv) -> Prediction:
    receipt, plan = prediction
    plan = replace(plan, hardware_env=hw)
    return replace(receipt, hardware_env=hw, physical_plan_sha256=plan.physical_plan_sha256), plan


def test_hardware_preserves_factory_nominal_and_first_positive_bandwidths(prediction: Prediction) -> None:
    receipt, plan = prediction
    hw = project_expected_step_plan(receipt, plan, rank=2, scope="model").hardware
    assert (hw.sku_id, hw.hardware_env_sha256) == ("Ascend910_9362", canonical_sha256(receipt.hardware_env))
    assert (hw.aic_count, hw.aiv_count) == (12, 24)
    assert (hw.nominal_clock_mhz, hw.calibration_clock_mhz, hw.observed_clock_mhz) == (1500, 1350, 1325)
    assert (hw.hbm_read_gbps, hw.hbm_write_gbps, hw.hbm_rw_alpha) == (1200, 800, 0.25)
    assert hw.link_bw_gbps_by_tier == (("d2d_intra_node", 24), ("d2d_inter_node", 50))


def test_microarch_nominal_clock_and_invalid_directional_bus(prediction: Prediction) -> None:
    hw = prediction[0].hardware_env
    turning = replace(hw.microarch.value, hbm_rw_alpha=1.25)
    receipt, plan = _with_hardware(prediction, replace(hw, microarch=Slot.of(turning)))
    assert project_expected_step_plan(receipt, plan, rank=2, scope="model").hardware.hbm_rw_alpha == 1.25
    for arch in (
        replace(hw.microarch.value, hbm_read_gbps=0),
        replace(hw.microarch.value, hbm_write_gbps=-1),
        replace(hw.microarch.value, hbm_rw_alpha=2.01),
    ):
        receipt, plan = _with_hardware(prediction, replace(hw, observed_clock=Slot(), microarch=Slot.of(arch)))
        projected = project_expected_step_plan(receipt, plan, rank=2, scope="model").hardware
        assert (projected.nominal_clock_mhz, projected.calibration_clock_mhz, projected.observed_clock_mhz) == (
            1500, 1400, None,
        )
        assert projected.hbm_read_gbps is projected.hbm_write_gbps is projected.hbm_rw_alpha is None


def test_missing_clock_uses_nominal_profile_and_unknown_sku_fails_closed(prediction: Prediction) -> None:
    hw = replace(prediction[0].hardware_env, microarch=Slot(), observed_clock=Slot())
    receipt, plan = _with_hardware(prediction, hw)
    projected = project_expected_step_plan(receipt, plan, rank=2, scope="model").hardware
    assert (projected.aic_count, projected.aiv_count) == (0, 0)
    assert projected.nominal_clock_mhz == 1500
    assert projected.calibration_clock_mhz == nominal_spec_for_sku(hw.canonical_sku).nominal_clock_mhz
    assert projected.observed_clock_mhz is None
    assert projected.hbm_read_gbps is projected.hbm_write_gbps is projected.hbm_rw_alpha is None

    receipt, plan = _with_hardware(prediction, replace(hw, canonical_sku="unknown-projection-sku"))
    with pytest.raises(CampaignIntegrityError, match="^unknown_sku_for_nominal_spec:unknown-projection-sku$"):
        project_expected_step_plan(receipt, plan, rank=2, scope="model")


@pytest.fixture
def capture() -> ProfilerCapture:
    digest = "a" * 64
    kernel = ObservedKernel(
        name="hcom_allReduce", kernel_type="allreduce_type", core_type="HCCL", start_ns=4500, duration_us=2.1,
        wait_us=0.17, input_shapes=((3, 32),), family="custom_collective", wire_bytes=1536,
        payload_bytes=768, collective_kind="allreduce", fabric_tier="d2d_intra_8p", group_size=4,
        rank_durations_us=(2.1, 2.2), region_id="comm",
        pmu=KernelPMU(12, 24, 345, 1.1, 987, 2.2, (("mac_ratio", "57.2"),), "MIX"),
        input_dtypes=("bf16",), input_formats=("NZ",), output_shapes="3,32",
        output_dtypes=("fp16",), output_formats=("ND",), device_id=7, stream_id=8, task_id=9, event_gen=10,
        parent_edge_id="edge", capture_window_id="window", source_filename="rank2.csv", source_row_index=13,
        step=TraceStep("iteration.3", "decode", 6, (1000, 8000), complete=False, inferred=True),
        duration_ns=2057, payload_is_shard=True, rank_csv_evidence=True, supporting_capture_sha256s=("b" * 64,),
        graph_model_id="graph-17",
    )
    other = ObservedKernel("unclassified", "custom", None, 1000, 0.5)
    accounting = CaptureAccounting(7.0, 4.5, 5.6, 0.7, 2.5, 0.3, 0.4, 0.11, 0.2, 0.22, (("HCCL", 2.1),))
    records = (
        NonKernelRecord("event_wait", "wait", "window", 2, 7, 8, 11, 10, "edge", 4499, 0, "ambiguous"),
        NonKernelRecord("sdma", "copy", "window", 2, 7, 9, 12, 13, "copy-edge", 2000, 32, "unmatched"),
    )
    return ProfilerCapture(
        f"capture://example/subgraph/{digest}", digest, "subgraph", 2, "aclgraph_full", (kernel, other),
        accounting, "driver-v1", ("comm", "ffn"), (ClockSample(9000, 1310), ClockSample(1000, 1270)),
        NonKernelRecordLedger(records), 800, (("comm", 2.1), ("host", 0.4)),
    )


def test_inv_obs_invariance_for_nominal_indexer(capture: ProfilerCapture) -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend910B4", num_devices=2),
        parallel=ParallelSpec(tp=2, dcp=2),
        opt=OptimizationSpec(quant="bf16", sfa_dcp_sharded_indexer=True),
        env=RuntimeEnv(stack="vllm_ascend"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    request = StepRequest("decode", tokens=1, context=128, sequences=1, scope="model")
    compiler_codes = {
        CanonicalOriginSpine.compile_physical_plan.__code__,
        CanonicalOriginSpine.compile_logical_program.__code__,
    }

    def nominal_outcome(
        kernels: tuple[ObservedKernel, ...],
    ) -> tuple[LogicalModelGraph, tuple[str, str, str]]:
        observed = replace(capture, scope="model", rank=0, kernels=kernels)
        try:
            plan, receipt, _ = compile_reconciliation_step(case, request, observed)
        except UnmodeledCapabilityError as exc:
            assert exc.code in {"caller_abi_unavailable", "executable_abi_unavailable"}
            # A2 can reject ABI admission after the nominal logical graph is built.
            compiler_frame, = (
                frame for frame, _ in walk_tb(exc.__traceback__) if frame.f_code in compiler_codes
            )
            graph: object = compiler_frame.f_locals["program"].graph
            assert isinstance(graph, LogicalModelGraph)
            return graph, ("rejected", exc.code, exc.message)
        return CanonicalOriginSpine(case).resolve_invocation(request).logical_graph, ("evaluated", plan.physical_plan_sha256, receipt.receipt_sha256)

    index_select = ObservedKernel("aclnnIndexSelect", "IndexSelect", "AIV", 0, 10.0)
    empty, empty_outcome = nominal_outcome(())
    selected, selected_outcome = nominal_outcome((index_select,))
    remapped, remapped_outcome = nominal_outcome((replace(index_select, name="_remap_sort"),))
    assert empty_outcome == selected_outcome == remapped_outcome
    assert empty.nodes_by_rank
    assert empty.nodes_by_rank == selected.nodes_by_rank == remapped.nodes_by_rank


def test_observed_bundle_round_trips_every_record(capture: ProfilerCapture) -> None:
    selection = StepSelection(
        "selected", "query_token_mismatch", 0, 3, (13, 4), 1000, 8000, 2, (1, 3), 8, 0.006,
        0.004, 0.002, 0.001, 0.0003, 0.0004, 2, 6,
    )
    evidence = CaptureEvidence(Path("evidence"), "capture-17", clock_mhz=1270, devices=(7,))
    projected = project_observed_step_bundle(capture, step_selection=selection, capture_evidence=evidence)

    assert type(projected) is ObservedStepBundle
    assert type(projected.accounting) is ObservedStepAccounting
    assert type(projected.step_selection) is ObservedStepSelection
    assert all(type(sample) is ClockIntervalSample for sample in projected.clock_samples)
    assert all(type(record) is ObservedNonKernelRecord for record in projected.non_kernel_records)
    first, second = projected.kernels
    assert type(first) is type(second) is ObservedKernelRecord
    assert type(first.pmu) is ObservedKernelPMU
    assert type(first.step) is ObservedTraceStep
    assert second.pmu is second.step is None
    assert first.interval_ns == capture.kernels[0].interval_ns
    assert second.interval_ns == capture.kernels[1].interval_ns
    assert projected.capture_evidence is evidence

    fields = asdict(projected)
    assert fields.pop("step_selection") == asdict(selection)
    assert fields.pop("capture_evidence") == asdict(evidence)
    assert fields.pop("qwen4_exp_sync") is None
    assert fields.pop("non_kernel_records") == tuple(map(asdict, capture.non_kernel_ledger.records))
    source_fields = asdict(capture)
    source_fields.pop("non_kernel_ledger")
    assert fields == source_fields


@pytest.mark.parametrize("phase", ["denoise", "text_encode", "vae_decode", "vision_encode"])
def test_observed_bundle_preserves_dit_and_vlm_phases(capture: ProfilerCapture, phase: StepPhase) -> None:
    row = replace(capture.kernels[0], step=TraceStep("step.1", phase))
    projected = project_observed_step_bundle(replace(capture, kernels=(row,)))
    assert projected.kernels[0].step == ObservedTraceStep("step.1", phase)


def test_observed_bundle_rejects_unsupported_phase(capture: ProfilerCapture) -> None:
    row = replace(capture.kernels[0], step=TraceStep("step.1", cast(StepPhase, "unknown_phase")))
    with pytest.raises(ValueError, match="^reconciliation_unsupported_phase:unknown_phase$"):
        project_observed_step_bundle(replace(capture, kernels=(row,)))


def test_capture_pair_preserves_both_captures_and_predicted_times(capture: ProfilerCapture) -> None:
    eager = replace(capture, capture_mode="eager", trace_origin_ns=None)
    pair = CapturePair(eager, capture, 16.25, 9.125)
    projected = project_observed_capture_pair(pair)
    assert projected == ObservedCapturePair(
        project_observed_step_bundle(eager), project_observed_step_bundle(capture), 16.25, 9.125,
    )
    assert projected.eager.capture_mode == "eager"
    assert projected.aclgraph.capture_mode == "aclgraph_full"
    assert projected.eager.trace_origin_ns is None
    assert projected.eager.step_selection is projected.aclgraph.step_selection is None
    assert projected.eager.capture_evidence is projected.aclgraph.capture_evidence is None
