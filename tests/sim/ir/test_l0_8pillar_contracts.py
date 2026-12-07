# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the reconciled Sim L0 contracts and their shared boundaries."""

import json
from dataclasses import fields, replace
from hashlib import sha256
from typing import get_args

import pytest
from mindie_agent.contracts.calibration_custody import (
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
    check_driver_quarantine,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import cann_version_in_window, parse_cann_version
from mindie_agent.sim.hub.hardware_env import _ascend_hardware, resolve_hardware_env
from mindie_agent.sim.ir import (
    AbiEntryRecord,
    CacheTransferContract,
    CannAbiSnapshot,
    CaptureEligibility,
    CommFabricTopology,
    DispatchEnvelopeSpec,
    FabricTierSpec,
    FirstTokenCommitBoundary,
    GraphCaptureFeatureConfig,
    LinkCalibrationOverlay,
    ObservedClockSpec,
    ParallelTopology,
    PersistentBufferBudget,
    PostLoadWeightABI,
    RuntimeEnvSemantics,
    Slot,
    SpeculativeMethod,
    SpeculativeRecurrentFeatureConfig,
    SpeculativeStepContract,
    StepCaptureSummary,
    StepSummaryMetrics,
    StorageFormat,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.runtime.primitive_program import invocation_dispatch_ms
from mindie_agent.sim.primitives.loader import CalibratedDispatchEnvelope, load_primitives
from mindie_agent.sim.public.calibration_bundle import load_calibration_bundle
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import _prefill_step_token_budget, resolve_prefix_split

pytestmark = pytest.mark.tier0


def test_cann_timeline_orders_rc_and_ga_across_version_eras():
    versions = [parse_cann_version(tag) for tag in ("8.5.RC1", "8.5", "9.3.0", "26.2.RC1", "26.2.0")]
    assert sorted(reversed(versions)) == versions
    assert [version.timeline_rank for version in versions] == [850, 850, 930, 2620, 2621]
    assert cann_version_in_window(versions[3], "9.3", "26.2.rc1")
    assert not cann_version_in_window("26.2", "9.3", "26.2.rc1")
    entry = AbiEntryRecord("row", "abi", "symbol", Slot.of(versions[2]), Slot.of(versions[3]))
    assert CannAbiSnapshot(versions[3], "A3", frozenset({"symbol"}), "probe", entries=(entry,)).entries == (entry,)
    with pytest.raises(ValueError, match="invalid_cann_version"):
        parse_cann_version("driver-26.2")


def test_dispatch_fields_keep_loader_positional_constructor_and_distinct_costs():
    base = (48, 24, True, 0.001, 0.002, 0.003, 0.004, 0.005, 0.00001, 0.006, 0.007)
    envelope = CalibratedDispatchEnvelope(*base, "sku", "sha", host_submit_ms=0.00717625,
                                          host_submit_burst_ms=0.00851055, npugraph_issue_ms=0.00092358)
    assert envelope.stars_queue_depth == 64
    assert envelope.npugraph_issue_ms < envelope.host_submit_ms < envelope.host_submit_burst_ms
    assert envelope.issue_interval_ms == base[3]
    assert envelope.stream_event_ms == base[7]
    assert all(item.kw_only for item in fields(DispatchEnvelopeSpec)[11:])


def test_vector_work_requires_positive_typed_rate_or_declared_alias():
    work = ResourceWorkTerms(aiv_ops_by_dtype=(("bf16", 4e6), ("fp32", 1e6), ("int8", 0)))
    assert work.vector_time_us({"bf16": 2.0, "fp32": 1.0}) == 3.0
    assert work.vector_time_us({"fp16": 4.0, "fp32": 1.0}, aliases=(("bf16", "fp16"),)) == 2.0
    for peaks in ({"vector": 4.0}, {"bf16": 0.0}, {"bf16": float("nan")}):
        with pytest.raises(ModelingError, match="vector_precision_rate_required:bf16"):
            work.vector_time_us(peaks)
    assert ResourceWorkTerms(aiv_ops=2e6).vector_time_us({"vector": 4.0}) == 0.5


def test_calibrated_dispatch_failure_reports_each_missing_base_metric():
    sku = "Ascend950DT_9582"
    table = load_primitives(sku)
    p13, p15 = "P13_crosscore_sync", "P15_rts_stars"
    cells = dict(table.primitives)
    for primitive, metric in ((p13, "mode0_aiv_barrier_ns"), (p15, "issue_interval_ns")):
        cell = cells[primitive]
        cells[primitive] = replace(cell, metrics={name: band for name, band in cell.metrics.items() if name != metric})
    with pytest.raises(ModelingError, match=r"dispatch_envelope_metrics_required:.*issue_interval_ns.*mode0_aiv_barrier_ns"):
        resolve_hardware_env(sku, primitive_table=Slot.of(replace(table, primitives=cells)))


@pytest.mark.parametrize(("field", "metric"), [
    ("aic_barrier_ms", "mode0_aic_barrier_ns"),
    ("stream_event_ms", "stream_event_ns"),
    ("aicpu_launch_floor_ms", "aicpu_base_ns"),
    ("graph_task_update_ms", "graph_task_update_ns"),
    ("min_kernel_floor_ms", "min_kernel_floor_ns"),
])
def test_dispatch_costs_are_required_when_the_plan_uses_them(field, metric):
    sku = "Ascend950DT_9582"
    table = load_primitives(sku)
    if field == "stream_event_ms":
        primitive = "P16_multistream_core_control"
        cell = table.cell(primitive)
        cell = replace(cell, status="unmeasured", metrics={name: band for name, band in cell.metrics.items()
                                                           if name != metric})
        table = replace(table, primitives={**table.primitives, primitive: cell})
    env = resolve_hardware_env(sku, primitive_table=Slot.of(table))
    assert env.dispatch_envelope.value.issue_interval_ms > 0
    assert getattr(env.dispatch_envelope.value, field) == 0
    with pytest.raises(ModelingError, match=f"dispatch_envelope_metrics_required:.*{metric}"):
        resolve_hardware_env(sku, primitive_table=Slot.of(table), required_dispatch_costs=(field,))
    with pytest.raises(ModelingError, match=f"dispatch_envelope_metrics_required:.*{metric}"):
        resolve_hardware_env(sku, mode="disabled", required_dispatch_costs=(field,))


def test_dispatch_values_are_independent_and_aicpu_sync_needs_positive_floor():
    env = resolve_hardware_env("Ascend950DT_9582")
    envelope = env.dispatch_envelope.value
    assert envelope.aic_barrier_ms == 0
    assert envelope.aiv_barrier_ms > 0
    assert envelope.aiv_first_issue_ms != envelope.issue_interval_ms
    unsealed_first_issue = resolve_hardware_env("Ascend910B4").dispatch_envelope.value
    assert unsealed_first_issue.aiv_first_issue_ms == 0
    assert unsealed_first_issue.aiv_full_die_floor_ms == unsealed_first_issue.issue_interval_ms
    capture = CaptureEligibility(False, "eager", "aicpu_host_sync")
    for candidate in (None, envelope, replace(envelope, aicpu_launch_floor_ms=float("inf"))):
        hw = replace(env, primitive_binding=replace(env.primitive_binding, dispatch_envelope=Slot.of(candidate) if candidate is not None else Slot()))
        with pytest.raises(ModelingError, match="aicpu_host_sync_dispatch_cost_required"):
            invocation_dispatch_ms(hw, capture)
    hw = replace(env, primitive_binding=replace(
        env.primitive_binding, dispatch_envelope=Slot.of(replace(envelope, aicpu_launch_floor_ms=0.003)),
    ))
    assert invocation_dispatch_ms(hw, capture) == 0.003
    with pytest.raises(ModelingError, match="graph_task_update_ns"):
        invocation_dispatch_ms(
            env, CaptureEligibility(True, "aclgraph_full", "aclgraph_replay", requires_mutable_task_update=True),
        )


def test_collective_alignment_uses_complete_storage_blocks():
    machine = _ascend_hardware("Ascend950DT_9582", None)
    topo = Topology(machine, ParallelSpec(tp=4))
    group = (0, 1, 2, 3)
    lowered = lower_collective("allreduce", group, topo, 17 * 5, dtype="mxfp4", collective_algorithm="ring")
    amounts = [transfer.payload_bytes for phase in lowered.phases for transfer in phase.transfers]
    assert set(amounts) == {17.0, 34.0}
    assert sum(amounts) == 2 * (len(group) - 1) * 17 * 5
    for dtype, size in (("mxfp4", 33), ("mxfp8", 32), ("int4", 1.5), ("bf16", 3)):
        with pytest.raises(ModelingError, match="collective_payload_requires_whole_storage_blocks"):
            lower_collective("allreduce", group, topo, size, dtype=dtype)
    with pytest.raises(ModelingError, match="unsupported_dtype"):
        lower_collective("allreduce", group, topo, 32, dtype="mx_unknown")
    with pytest.raises(ModelingError, match="collective_dtype_or_byte_message_required"):
        lower_collective({"collective": "allreduce"}, group, topo, 32)
    raw = lower_collective({"collective": "allreduce", "message_unit": "bytes"}, group, topo, 33)
    assert raw.total_payload_bytes > 0


def test_native_physical_fabric_limits_and_clock_provenance():
    d2d = FabricTierSpec("d2d_intra_package", "package", "SIO", "per_pair", 270, 126.7, 1,
                         rails=2, switch_capacity_gbps=Slot.of(400))
    host = FabricTierSpec("host_h2d", "host", "PCIE_GEN5", "per_port", 32, 25, 1, node_rc_ceiling_gbps=Slot.of(60))
    fabric = CommFabricTopology(2, 8, Slot(), (d2d, host))
    assert fabric.resolve_tier_for_group(2, spans_packages=False, spans_nodes=False, spans_pods=False) == d2d
    assert d2d.aggregate_physical_peak_gbps(2) == 400
    assert fabric.host_channel_service_gbps("h2d", 4) == 15
    overlay = LinkCalibrationOverlay.from_fabric_tier(d2d)
    assert (overlay.physical_peak_gbps, overlay.bw_gbps, overlay.rails) == (270, 126.7, 2)
    assert ObservedClockSpec(1800, 1600, 1200).ratio_vs_calibration == 0.75
    with pytest.raises(ValueError, match="positive_int"):
        ObservedClockSpec(1800, 1600.0, 1200)


def test_workload_split_topology_and_speculative_tail():
    assert resolve_prefix_split(2048, 2048) == (2047, 1)
    assert resolve_prefix_split(2048, -1) == (0, 2048)
    assert _prefill_step_token_budget(1024, Slot.of(128)) == 128
    assert _prefill_step_token_budget(1024, Slot.of(0)) == 1024
    assert _prefill_step_token_budget(1024) == 1024
    topology = ParallelTopology(4, 2, 2, 2, False, pcp=2, external_dp=3, pp_layer_partition=(32, 29))
    assert topology.world_size == 96
    assert topology.pp_layer_partition == (32, 29)
    assert get_args(FirstTokenCommitBoundary) == ("prefill_commit", "post_handoff_commit")
    assert CacheTransferContract("kv", "gqa_kv", "prefill_to_decode", "bf16", "bf16", "ND", "ND",
                                 (0,), (1,), (), 0, 0, 0, "HCCS").is_blocking_ttft is False
    step = SpeculativeStepContract("dflash2", "target_verify", 1, 2, 2, 2, 0, next_draft_proposal_tokens=0)
    assert (step.verify_width, step.accepted_draft_tokens_expected, step.committed_tokens_expected) == (2, 1, 2)
    assert "dflash2" in get_args(SpeculativeMethod)
    assert SpeculativeRecurrentFeatureConfig(method="dflash2").method == step.method
    with pytest.raises(ValueError, match="spec_next_draft_proposal_out_of_bounds"):
        replace(step, next_draft_proposal_tokens=2)


def test_capture_metrics_and_resident_bytes_are_independent():
    config = GraphCaptureFeatureConfig(capture_mode="DECODE_ONLY_GRAPH_CAPTURE", decode_capture_request_sizes=(2, 4),
                                       piecewise_capture_buckets=(8, 16))
    assert config.step_uses_graph_replay("decode") and not config.step_uses_graph_replay("prefill")
    assert config.decode_capture_request_sizes == (2, 4)
    capture = CaptureEligibility(True, "aclgraph_full", "aclgraph_replay", requires_mutable_task_update=True)
    assert capture.requires_mutable_task_update
    summary = StepSummaryMetrics(20, 15, 0.75, 0.5, 0.5, 0, 2, Metric.present(0.01), Metric.unobserved(), 0, 100,
                                 host_dispatch_work_us=5, exposed_host_bubble_us=1)
    assert summary.host_dispatch_work_us == 5 and summary.exposed_host_bubble_us == 1
    assert StepCaptureSummary("aclgraph_full", Slot.of(4), 2).mutable_task_updates == 2
    runtime = RuntimeEnvSemantics(parse_cann_version("26.2.rc1"), hccl_buffsize_mib=1024, hccl_buffsize_ep_mib=Slot.of(2048))
    assert runtime.effective_buffsize_bytes("ep") == 2 * runtime.effective_buffsize_bytes("pp") == 2 << 30
    assert PersistentBufferBudget(hccl_comm_buffer_bytes=32, allocator_fragmentation_bytes=8).total_bytes == 40
    assert "INT4PACK" in get_args(StorageFormat)
    weight = PostLoadWeightABI("attn.qkv", "w4a8", "int4_pack", "INT4PACK", scale_group_size=32,
                               scale_elem_bytes=1, scale_pair_padded=True)
    assert weight.physical_matrix_bytes(2, 96, 4) == (96, 0, 8)


def test_calibration_custody_checks_seal_and_environment(tmp_path):
    member = tmp_path / "fabric.json"
    fabric = {
        "status": "calibrated", "usable_for_link_override": True, "env_fingerprint_id": "probe",
        "tiers": {"d2d_intra_node": {"operations": {"allreduce": {"qualified": True, "timing_mode": "eager"}}}},
    }
    doc = {
        "schema_version": "mindie-calibration-bundle/2", "env_fingerprint_id": "probe",
        "target_stack": {"sku": "9382", "soc_arch": "A3", "driver_version": "26.2.rc1", "cann_version": "26.2.rc1"},
        "sim_alignment": {"overlay_refs": {"fabric_profile": member.name}},
    }
    bundle = tmp_path / "bundle.json"

    def seal() -> None:
        contents = json.dumps(fabric).encode()
        member.write_bytes(contents)
        doc["artifacts"] = [{"path": member.name, "sha256": sha256(contents).hexdigest()}]
        doc["bundle_sha256"] = canonical_bundle_sha256(doc)
        bundle.write_text(json.dumps(doc), encoding="utf-8")

    seal()
    receipt = verify_calibration_bundle(bundle)
    assert receipt.bundle_sha256 == doc["bundle_sha256"] and receipt.fabric_profile_path == member
    assert receipt.verified_members[0].role == "fabric_profile"
    applied = load_calibration_bundle(bundle)
    assert applied["bundle_sha256"] == receipt.bundle_sha256
    assert applied["fabric_profile"] == fabric
    member.write_bytes(b"changed")
    with pytest.raises(ValueError, match="member_sha256_mismatch"):
        verify_calibration_bundle(bundle)
    fabric["env_fingerprint_id"] = "other"
    seal()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(bundle)
    with pytest.raises(ValueError, match="CALIBRATION_FIREWALL_BLACKBOX_REJECTED"):
        assert_no_blackbox_luts({"nested": [[{"operator_scales": {"op": 1.2}}]]})
    with pytest.raises(ValueError, match="CALIBRATION_DRIVER_QUARANTINED"):
        check_driver_quarantine("A3", "V100R001C10SPC009B220")


def test_inline_calibration_is_diagnostic_without_verified_members(tmp_path):
    document = {
        "schema": "mindie-calibration-bundle/1", "target_stack": {"sku": "Ascend910_9382"},
        "fabric_profile": {"status": "calibrated", "usable_for_link_override": True},
    }
    unsealed = load_calibration_bundle(document, target_sku="Ascend910_9382")
    assert unsealed["provenance"] == "user-calibration-diagnostic"
    assert unsealed["fabric_profile"] is None and unsealed["bundle_sha256"] is None
    assert unsealed["raw_bundle"]["fabric_profile"] == document["fabric_profile"]
    assert unsealed["warnings"] == ["fabric_fit_diagnostic_only"]
    path = tmp_path / "bundle.json"
    document["artifacts"] = []
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ModelingError, match="calibration_bundle_sha256_required"):
        load_calibration_bundle(path)
    document["bundle_sha256"] = canonical_bundle_sha256(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    assert load_calibration_bundle(path)["fabric_profile"] is None
