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
    SpeculativeMethod,
    SpeculativeRecurrentFeatureConfig,
    SpeculativeStepContract,
    StepCaptureSummary,
    StepSummaryMetrics,
    StorageFormat,
)
from mindie_agent.sim.primitives.loader import CalibratedDispatchEnvelope
from mindie_agent.sim.schema.workload import _prefill_step_token_budget, resolve_prefix_split

pytestmark = pytest.mark.tier0


def test_cann_timeline_orders_rc_and_ga_across_version_eras():
    versions = [parse_cann_version(tag) for tag in ("8.5.RC1", "8.5", "9.3.0", "26.2.RC1", "26.2.0")]
    assert sorted(reversed(versions)) == versions
    assert [version.timeline_rank for version in versions] == [850, 850, 930, 2620, 2621]
    assert cann_version_in_window(versions[3], "9.3", "26.2.rc1")
    assert not cann_version_in_window("26.2", "9.3", "26.2.rc1")
    entry = AbiEntryRecord("row", "abi", "symbol", versions[2], versions[3])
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


def test_native_physical_fabric_limits_and_clock_provenance():
    d2d = FabricTierSpec("d2d_intra_package", "package", "SIO", "per_pair", 270, 126.7, 1,
                         rails=2, switch_capacity_gbps=400)
    host = FabricTierSpec("host_h2d", "host", "PCIE_GEN5", "per_port", 32, 25, 1, node_rc_ceiling_gbps=60)
    fabric = CommFabricTopology(2, 8, None, (d2d, host))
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
    assert _prefill_step_token_budget(1024, 128) == 128
    assert _prefill_step_token_budget(1024, 0) == 1024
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
    config = GraphCaptureFeatureConfig(capture_mode="FULL_DECODE_ONLY", decode_capture_request_sizes=(2, 4),
                                       piecewise_capture_buckets=(8, 16))
    assert config.step_uses_graph_replay("decode") and not config.step_uses_graph_replay("prefill")
    assert config.decode_capture_request_sizes == (2, 4)
    capture = CaptureEligibility(True, "aclgraph_full", "aclgraph_replay", requires_mutable_task_update=True)
    assert capture.requires_mutable_task_update
    summary = StepSummaryMetrics(20, 15, 0.75, 0.5, 0.5, 0, 2, 0.01, None, 0, 100,
                                 host_dispatch_work_us=5, exposed_host_bubble_us=1)
    assert summary.host_dispatch_work_us == 5 and summary.exposed_host_bubble_us == 1
    assert StepCaptureSummary("aclgraph_full", 4, 2).mutable_task_updates == 2
    runtime = RuntimeEnvSemantics(parse_cann_version("26.2.rc1"), hccl_buffsize_mib=1024, hccl_buffsize_ep_mib=2048)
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
