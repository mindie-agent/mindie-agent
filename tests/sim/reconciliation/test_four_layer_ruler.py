# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


from dataclasses import replace

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepCaptureSummary,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    SemanticRegion,
)
from mindie_agent.sim.reconciliation import (
    CaptureAccounting,
    ObservedKernel,
    ProfilerCapture,
    reconcile_four_layer,
)
from mindie_agent.sim.reconciliation.ingest import (
    decode_accounting,
    normalize_observation_row_us,
    read_kernel_details,
)


@pytest.fixture
def inputs():
    hw = resolve_hardware_env("Ascend910_9382", mode="disabled")
    aiv = (0, 0, 0, "norm")
    hccl = (0, 0, 0, "comm")
    abi = ResolvedAbiCapability("native", "aclnnRmsNorm", True, None, "aclnn", "auto_default", None)
    group = HcclCommGroup("tp", (0, 1), "HCCS", fabric_tier="d2d_intra_node")
    norm = PhysicalKernelOp(aiv, ("norm",), "norm", abi, (), (), VectorNormKernelSpec(), 0, None, 0,
                            "aclgraph_full", (), ())
    comm = replace(norm, occurrence_key=hccl, source_logical_ids=("comm",), family="allreduce",
                   abi_binding=replace(abi, aclnn_symbol="hcom_allReduce"), hccl_group=group,
                   spec=CollectiveKernelSpec(collective="allreduce", payload_bytes=1000))
    regions = (SemanticRegion("norm", "norm_residual", "target", 0, 0, ("norm",)),
               SemanticRegion("comm", "reshard_collective", "target", 0, 0, ("comm",)))
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((0, (norm, comm)),), regions, ())
    kernels = (
        EvaluatedKernelReceipt(aiv, abi.aclnn_symbol, "norm", 0, "AIV", 0, 10, 4, 6, 0, 0, 0, 0, 0, 0, 0, 0, "aiv"),
        EvaluatedKernelReceipt(hccl, "hcom_allReduce", "allreduce", 0, "HCCL", 5, 10, 1, 9, 0, 0, 0, 0,
                               1000, 0, 0, 0, "link", fabric_tier="d2d_intra_node"),
    )
    receipt = EvaluatedOriginReceipt(plan.physical_plan_sha256, hw, "model", kernels,
                                     MemoryCapacityReceipt(0, 0, 0, 0, 0, 0, 0, 0, True),
                                     StepSummaryMetrics(20, 1, 0, 0, 0, 0, 0, None, None, 0, 0,
                                                        host_dispatch_work_us=8, exposed_host_bubble_us=5),
                                     None, StepCaptureSummary("aclgraph_full"))
    observed = (ObservedKernel("norm", "aclnnRmsNorm", "AIV", 0, 10, 1),
                ObservedKernel("hcom_allReduce", "HcomAllReduce", "HCCL", 5000, 10, 1,
                               payload_bytes=1000, rank_durations_us=(8, 10, 12)))
    digest = "1" * 64
    capture = ProfilerCapture(f"capture://test/model/{digest}", digest, "model", 0, "aclgraph_full", observed,
                              CaptureAccounting(20, 15, 20, 5, 5), "26.2.rc1")
    return receipt, plan, capture


def test_identity_and_perturbed_capture(inputs):
    receipt, plan, capture = inputs
    report = reconcile_four_layer(receipt, plan, capture, scope="model", fit_capture_uris=())
    assert report.receipt_sha256 == receipt.receipt_sha256
    assert report.overall_step_ape_pct == report.overall_op_mape_pct == 0
    assert all(row.subtotal_ape_pct == 0 for row in report.layer2_regions)
    assert report.layer3_comms[0].wire_bytes_ratio == 1
    assert report.layer3_comms[0].rank_straggler_ratio == pytest.approx(1.2)
    assert report.layer4_host_bubble.pred_host_dispatch_work_us == 8
    assert report.layer4_host_bubble.pred_exposed_host_bubble_us == 5
    assert report.regression_flags == ()
    changed = (replace(capture.kernels[0], duration_us=15, wait_us=285),
               replace(capture.kernels[1], payload_bytes=1200, wait_us=285),
               ObservedKernel("aclnnDynamicQuantV2", "quant", "AIV", 9000, 1, region_id="norm"))
    capture = replace(capture, kernels=changed, accounting=replace(capture.accounting, exposed_comm_us=0))
    report = reconcile_four_layer(receipt, plan, capture, scope="model", fit_capture_uris=(capture.capture_uri,))
    assert report.layer1_ops[0].ratio_obs_over_pred == 1.5
    assert report.layer2_regions[0].extra_obs_kernels == ("aclnnDynamicQuantV2",)
    assert {"collective_wire_bytes_mismatch", "collective_overlap_mismatch", "driver_wait_bias_detected",
            "fit_evaluation_lineage_overlap"} <= set(report.regression_flags)


def test_explicit_scope(inputs):
    receipt, plan, capture = inputs
    with pytest.raises(ValueError, match="scope_mismatch"):
        reconcile_four_layer(receipt, plan, capture, scope="body", fit_capture_uris=())
    capture = replace(capture, scope="subgraph", subgraph_ids=("norm",), kernels=capture.kernels[:1],
                      accounting=CaptureAccounting(10, 10, 10, 0, 0))
    report = reconcile_four_layer(replace(receipt, scope="subgraph"), plan, capture,
                                  scope="subgraph", subgraph_ids=("norm",), fit_capture_uris=())
    assert len(report.layer1_ops) == 1
    assert report.overall_step_ape_pct == 0


def test_profiler_ingest(tmp_path):
    row = dict(schema_version="mindie-bench-observation/2", qualified=True, duration_ms=1.703,
               boundary="device_kernel", timing_mode="device_event")
    assert normalize_observation_row_us(row, expected_boundary="device_kernel") == pytest.approx(1703)
    assert normalize_observation_row_us({**row, "timing_mode": "host_fallback"}, expected_boundary="device_kernel") is None
    assert normalize_observation_row_us({**row, "qualified": False}, expected_boundary="device_kernel") is None
    assert normalize_observation_row_us(row, expected_boundary="device_step") is None
    accounting = decode_accounting(dict(observed_event_span_ms=1.703, device_busy_union_ms=1.5,
                                        device_activity_sum_ms=2, exposed_comm_ms=0.02, device_uncovered_ms=0.203))
    assert accounting.wall_span_us == pytest.approx(1703)
    csv = tmp_path / "kernel_details.csv"
    csv.write_text('Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us),Input Shapes\n'
                   'norm,aclnnRmsNorm,AI_VECTOR_CORE,1796049885638112.030\t,7.8,284,"""16,25600;25600,5120"""\n')
    event, = read_kernel_details(csv)
    assert (event.core_type, event.start_ns, event.duration_us, event.wait_us, event.input_shapes) == (
        "AIV", 1796049885638112030, 7.8, 284, ((16, 25600), (25600, 5120)),
    )
