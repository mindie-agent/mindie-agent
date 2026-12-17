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
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.calibration_custody import (
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import cann_version_in_window, parse_cann_version
from mindie_agent.sim.hub.hardware_env import _ascend_hardware, resolve_hardware_env
from mindie_agent.sim.hub.roofline import kernel_receipt
from mindie_agent.sim.ir import (
    AbiEntryRecord,
    ActivationScalarSpec,
    AicpuCommKernelSpec,
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    CacheDtypeBinding,
    CacheTransferContract,
    CannAbiSnapshot,
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CollectiveKernelSpec,
    CommFabricTopology,
    CommIntent,
    DieMicroarchSpec,
    DiffusionKernelSpec,
    DiffusionSparseAttnParams,
    DispatchEnvelopeSpec,
    FabricPortKey,
    FabricTierSpec,
    FirstTokenCommitBoundary,
    GdnParams,
    GraphCaptureFeatureConfig,
    GroupedMatrixParams,
    HyperConnKernelSpec,
    KdaParams,
    LayerQuantBinding,
    LeafExecutionProgram,
    LeafStageSpec,
    LinkCalibrationOverlay,
    LogicalPortEdge,
    MambaCacheDtype,
    MatrixKernelSpec,
    MlaParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    MRopeSectionConfig,
    MxQuantEpilogueParams,
    NativePeerProtocolSpec,
    ObservedClockSpec,
    ParallelTopology,
    PersistentBufferBudget,
    PhysicalRouteKey,
    PhysicalStorageFormat,
    PhysicalTensorLayout,
    PipePlacement,
    PostLoadWeightABI,
    RecoverSsmParams,
    RecurrentKernelSpec,
    RecurrentStateTransfer,
    ResolvedAbiCapability,
    RotaryParams,
    RuntimeEnvSemantics,
    ScalePlane,
    SparseIndexerKernelSpec,
    SpeculativeMethod,
    SpeculativeRecurrentFeatureConfig,
    SpeculativeStepContract,
    StatePlaneResidency,
    StepCaptureSummary,
    StepSummaryMetrics,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
    TensorSpec,
    TheoreticalLowerBound,
    TritonProgramSpec,
    TritonProgramWork,
    VectorNormKernelSpec,
    WeightFormat,
    parse_dtype_code,
    parse_mamba_cache_dtype,
    parse_optional_dtype_code,
    parse_physical_storage_format,
    parse_weight_format,
)
from mindie_agent.sim.ir.affine_legalize import (
    AffinePortRealization,
    BitAffineLayout,
    ConsumerPortContract,
    MaterializeGlueOpWitness,
)
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, canonical_json_value
from mindie_agent.sim.ir.cache_abi import CachePlaneABI, CacheStateABI, KvChannelQuantization
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec, TransformSpec
from mindie_agent.sim.ir.logical_graph import routed_activation_dtype
from mindie_agent.sim.ir.op_contracts import FusedExpertTransportGeometry
from mindie_agent.sim.ir.op_domain_contracts import MoeTransportGeometry
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalPortBinding,
    StructuralAliasWitness,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    PrecisionTransition,
    SemanticWorkCapacity,
    SemanticWorkItem,
    SubgraphDemandCoverage,
    SubgraphDemandEntry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.operators.mla.leaf import MLA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.recurrent.leaf import RECURRENT_DESCRIPTOR, RecurrentLeaf
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.primitive_program import invocation_dispatch_ms
from mindie_agent.sim.primitives.loader import CalibratedDispatchEnvelope, load_primitives
from mindie_agent.sim.primitives.schema import execution_band_mode
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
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
    sync = cells[p13]
    cells[p13] = replace(sync, metrics={name: band for name, band in sync.metrics.items() if name != "mode0_aiv_barrier_ns"})
    with pytest.raises(ModelingError, match=r"^dispatch_envelope_metrics_required:P13_crosscore_sync:mode0_aiv_barrier_ns$"):
        resolve_hardware_env(sku, primitive_table=Slot.of(replace(table, primitives=cells)))
    stars = table.primitives[p15]
    mode = execution_band_mode("eager", 2)
    modes = {**stars.modes, mode: {"status": "unsupported"}}
    cells = {**table.primitives, p15: replace(stars, modes=modes)}
    with pytest.raises(ModelingError, match=rf"^dispatch_envelope_execution_band_required:{sku}:{mode}:issue_interval_ns$"):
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
    calibrated = {"stream_event_ms": "P16_multistream_core_control",
                  "aicpu_launch_floor_ms": "P17_aicpu_metadata_launch"}
    if field in calibrated:
        primitive = calibrated[field]
        cell = table.cell(primitive)
        sealed = resolve_hardware_env(sku, primitive_table=Slot.of(table), required_dispatch_costs=(field,))
        assert getattr(sealed.dispatch_envelope.value, field) == pytest.approx(cell.metrics[metric].p50.value / 1e6)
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
    expected = load_primitives("Ascend950DT_9582").cell("P17_aicpu_metadata_launch").metrics["aicpu_base_ns"]
    assert invocation_dispatch_ms(env, capture) == pytest.approx(expected.p50.value / 1e6)
    for candidate in (None, replace(envelope, aicpu_launch_floor_ms=0.0), replace(envelope, aicpu_launch_floor_ms=float("inf"))):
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
    assert CacheTransferContract("kv", "gqa_kv", "prefill_to_decode", DTypeCode.BF16, DTypeCode.BF16, "ND", "ND",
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
    assert json.loads(receipt.fabric_profile_path.read_text(encoding="utf-8")) == fabric
    member.write_bytes(b"changed")
    with pytest.raises(ValueError, match="member_sha256_mismatch"):
        verify_calibration_bundle(bundle)
    fabric["env_fingerprint_id"] = "other"
    seal()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(bundle)
    with pytest.raises(ValueError, match="CALIBRATION_FIREWALL_BLACKBOX_REJECTED"):
        assert_no_blackbox_luts({"nested": [[{"operator_scales": {"op": 1.2}}]]})
    fabric.update(env_fingerprint_id="probe", driver_version="26.1.1")
    seal()
    with pytest.raises(ValueError, match="CALIBRATION_ENVIRONMENT_CHANGED"):
        verify_calibration_bundle(bundle)
    doc["target_stack"]["driver_version"] = fabric["driver_version"]
    seal()
    assert verify_calibration_bundle(bundle).driver_version == "26.1.1"


def test_inline_calibration_requires_sealed_bundle_digest(tmp_path):
    document = {
        "schema_version": "mindie-calibration-bundle/2",
        "env_fingerprint_id": "probe",
        "target_stack": {
            "sku": "Ascend910_9382",
            "soc_arch": "A3",
            "driver_version": "26.2.rc1",
            "cann_version": "26.2.rc1",
        },
        "fabric_profile": {"status": "calibrated", "usable_for_link_override": True},
        "artifacts": [],
    }
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="bundle_sha256"):
        verify_calibration_bundle(path)
    document["bundle_sha256"] = canonical_bundle_sha256(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    verified = verify_calibration_bundle(path)
    assert verified.bundle_sha256 == document["bundle_sha256"]
    assert verified.fabric_profile_path is None


def test_flattened_ir_contracts_have_zero_concrete_subclassing():
    for cls in (
        LayerQuantBinding,
        ActivationScalarSpec,
        FusedExpertTransportGeometry,
        RotaryParams,
        MRopeSectionConfig,
        RecurrentKernelSpec,
        RecurrentStateTransfer,
        RecurrentLeaf,
        VectorNormKernelSpec,
        TritonProgramSpec,
    ):
        assert cls.__bases__ == (object,)

    plain_q = LayerQuantBinding(0, "bf16", "bf16", "int8", "bf16", DTypeCode.BF16, "stack_default")
    mixed_q = LayerQuantBinding(
        0, "bf16", "bf16", "int8", "bf16", DTypeCode.BF16, "stack_default",
        routed_activation_dtype=Slot.of(DTypeCode.INT8),
    )
    assert routed_activation_dtype(plain_q) is DTypeCode.BF16
    assert routed_activation_dtype(mixed_q) is DTypeCode.INT8

    situ_base = ActivationScalarSpec("situ", beta=1.5)
    situ_clip = ActivationScalarSpec("situ", beta=1.5, linear_beta=Slot.of(2.0))
    assert situ_base.operations_per_element() == 9
    assert situ_clip.operations_per_element() == 12
    with pytest.raises(ModelingError, match="activation_operations_per_element_unsupported:silu"):
        ActivationScalarSpec("silu").operations_per_element()

    fused_geo = FusedExpertTransportGeometry(
        base=MoeTransportGeometry(logical_rows=Slot.of(4), width=Slot.of(16)),
        intermediate=32, shared_intermediate=8, routed_rows=4.0,
    )
    assert fused_geo.projection_flops(16, ungated=False, mode_one=False) == 2 * 16 * (4.0 * 96 + 4 * 8 * 3)
    wire = canonical_json_value(fused_geo)
    assert isinstance(wire, dict) and any(entry[0] == "base" for entry in wire["fields"])

    mrope = RotaryParams(128, 128, 4, 128, mrope=Slot.of(MRopeSectionConfig((16, 24, 24))))
    assert mrope.section_widths() == (16, 24, 24)
    with pytest.raises(ValueError, match="rotary_invalid_mrope_sections"):
        RotaryParams(128, 128, 4, 128, mrope=Slot.of(MRopeSectionConfig((16, 16, 16))))

    transfer = RecurrentStateTransfer(
        PhysicalRouteKey(0, 1, "hccs", "p0", "tx"),
        FabricPortKey(0, "hccs", "p0", "tx"),
        4096,
    )
    rec = RecurrentKernelSpec(state_transfers=Slot.of((transfer,)))
    assert rec.state_transfers.value == (transfer,)
    assert isinstance(RECURRENT_DESCRIPTOR.kernel, RecurrentLeaf)

    prog = TritonProgramSpec("_write_output", 2, TritonProgramWork(vector_ops=16))
    vec = VectorNormKernelSpec(rows=2, width=16, triton_program=Slot.of(prog))
    assert vec.triton_program.value == prog


def test_leaf_program_derives_core_type_and_roofline_uses_stage_role():
    hw = resolve_hardware_env("Ascend950DT_9582")
    occ = (0, 0, 0, "probe")
    stream = StreamOverlapContract(0, "compute_main")
    lineage = CaptureAndCalibrationLineage(
        occ, ("probe",), "vector", "probe", "probe", "AIV",
        CaptureEligibility(True, "eager", "device_kernel"),
        TheoreticalLowerBound(0.0, 0.0, 0.0, l_star_us=0.0),
    )

    def program(work: ResourceWorkTerms, stages: tuple[LeafStageSpec, ...] = ()) -> LeafExecutionProgram:
        return LeafExecutionProgram(occ, "vector", "probe", "dag", work, lineage, stream, stages=stages)

    assert program(ResourceWorkTerms()).core_type == "LAUNCH"
    assert program(ResourceWorkTerms(aicpu_ms=0.1, hccl_bytes=64)).core_type == "AICPU"
    assert program(ResourceWorkTerms(aic_flops=(("bf16", 1024.0),))).core_type == "AIC"
    assert program(ResourceWorkTerms(aic_flops=(("bf16", 1024.0),), aiv_ops=64.0)).core_type == "MIX"
    assert program(ResourceWorkTerms(aiv_ops=64.0)).core_type == "AIV"
    assert program(
        ResourceWorkTerms(hccl_bytes=1024.0, aiv_ops=64.0),
        (LeafStageSpec("wire", ResourceWorkTerms(hccl_bytes=1024.0)),),
    ).core_type == "HCCL"
    assert program(
        ResourceWorkTerms(hccl_bytes=1024.0, mte2_aiv_bytes=1024.0),
        (LeafStageSpec("aiv_wire", ResourceWorkTerms(hccl_bytes=1024.0, mte2_aiv_bytes=1024.0)),),
    ).core_type == "AIV"

    abi = ResolvedAbiCapability("probe", "probe", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = PhysicalKernelOp(
        occ, ("probe",), "vector", abi, (), (), VectorNormKernelSpec(rows=1, width=16),
        0, EMPTY_SLOT, 0, "eager", (), (),
    )
    launch_stage = LeafStageSpec("opaque_stage_a", latency_ms=0.01, keep_empty=True, stage_role="launch")
    work_stage = LeafStageSpec("launch_misleading_name", latency_ms=0.01, keep_empty=True, stage_role="work")
    fixpipe_stage = LeafStageSpec("opaque_stage_b", latency_ms=0.01, keep_empty=True, stage_role="fixpipe_setup")

    r_launch = kernel_receipt(op, hw, 0.0, 10.0, Slot.of(program(ResourceWorkTerms(), (launch_stage,))))
    r_work = kernel_receipt(op, hw, 0.0, 10.0, Slot.of(program(ResourceWorkTerms(), (work_stage,))))
    r_fixpipe = kernel_receipt(op, hw, 0.0, 10.0, Slot.of(program(ResourceWorkTerms(), (fixpipe_stage,))))
    assert r_launch.bound_type == "launch"
    assert r_work.bound_type == "aiv"
    assert r_fixpipe.bound_type == "aic"
    assert r_fixpipe.core_type == "AIC"

    # Audit regression 1: MLA fixpipe_setup carries explicit stage_role="fixpipe_setup".
    mla_abi = ResolvedAbiCapability(
        "mla_prefill", cann_symbols.FusedInferAttentionScore, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    mla_spec = AttentionKernelSpec(
        variant="mla_prefill", phase="prefill", query_tokens=2, num_q_heads=8, sequences=((2, 130),),
        mla=Slot.of(MlaParams(512, absorbed=False)),
    )
    mla_op = PhysicalKernelOp(occ, ("probe",), "mla", mla_abi, (), (), mla_spec, 0, EMPTY_SLOT, 0, "eager", (), ())
    mla_program = MLA_DESCRIPTOR.kernel.build_program(mla_op, hw)
    fixpipe_stages = [stage for stage, _ in mla_program.stage_runs() if stage.stage_id == "fixpipe_setup"]
    assert fixpipe_stages and all(stage.stage_role == "fixpipe_setup" for stage in fixpipe_stages)

    # Audit regression 2: moe_transport HCCL exchanges & native_peer stay HCCL (while collectives AIV stays AIV).
    moe_dag = LeafExecutionProgram(
        occ, "moe_transport", "moe_transport_alltoall", "dag",
        ResourceWorkTerms(hccl_bytes=4096.0, mte2_aiv_bytes=4096.0, mte3_bytes=4096.0), lineage, stream,
        stages=(
            LeafStageSpec("dispatch_ready", latency_ms=0.1, stage_role="launch"),
            LeafStageSpec("dispatch", ResourceWorkTerms(hccl_bytes=4096.0, mte2_aiv_bytes=4096.0, mte3_bytes=4096.0)),
        ),
    )
    assert moe_dag.core_type == "HCCL"
    native_peer = NativePeerProtocolSpec("urma_peer", (0, 1), 0, 512, 1, 0.01, 0, 0, False)
    moe_native = LeafExecutionProgram(
        occ, "moe_transport", "ep_alltoall_dispatch", "native_peer",
        ResourceWorkTerms(hccl_bytes=4096.0, mte2_aiv_bytes=4096.0), lineage, stream,
        stages=(
            LeafStageSpec("peer_routes_ready", latency_ms=0.1, keep_empty=True, stage_role="launch"),
            LeafStageSpec("issue_done", ResourceWorkTerms(mte2_aiv_bytes=4096.0)),
        ),
        native_peer=Slot.of(native_peer),
    )
    assert moe_native.core_type == "HCCL"
    collectives_aiv = LeafExecutionProgram(
        occ, "collectives", "allreduce", "dag",
        ResourceWorkTerms(hccl_bytes=4096.0, mte2_aiv_bytes=4096.0, mte3_bytes=4096.0), lineage, stream,
        stages=(LeafStageSpec("aiv_reduce", ResourceWorkTerms(hccl_bytes=4096.0, mte2_aiv_bytes=4096.0)),),
    )
    assert collectives_aiv.core_type == "AIV"

    # Audit regression 3: gbsa_metadata (stage_role="aicpu") and explicit aicpu PipePlacement derive AICPU.
    gbsa_abi = ResolvedAbiCapability("gbsa_metadata", "gbsa_metadata", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    gbsa_op = PhysicalKernelOp(
        occ, ("probe",), "vector", gbsa_abi, (), (),
        VectorNormKernelSpec(variant="attention_metadata", rows=4, width=16),
        0, EMPTY_SLOT, 0, "eager", (), (),
    )
    gbsa_program = VECTOR_DESCRIPTOR.kernel.build_program(gbsa_op, hw)
    assert gbsa_program.core_type == "AICPU"
    assert any(stage.stage_role == "aicpu" for stage, _ in gbsa_program.stage_runs())
    placed_aicpu = program(
        ResourceWorkTerms(),
        (LeafStageSpec("aicpu_placed", placement=(PipePlacement("aicpu", (0,)),), keep_empty=True),),
    )
    assert placed_aicpu.core_type == "AICPU"


def test_dtype_code_parsers_weight_formats_and_zero_raw_str_smuggling():
    """B3b1 strict parsers + zero raw-str smuggling on the 21 migrated IR fields."""
    assert DTypeCode.HF32 == "hf32"
    assert parse_dtype_code("  BFloat16 ") is DTypeCode.BF16
    assert parse_dtype_code("float16") is DTypeCode.FP16
    assert parse_dtype_code("float32") is DTypeCode.FP32
    assert parse_dtype_code("fp8") is DTypeCode.FP8_E4M3
    assert parse_dtype_code("fp8_e4m3fn") is DTypeCode.FP8_E4M3
    assert parse_dtype_code("e8m0") is DTypeCode.FP8_E8M0
    assert parse_dtype_code("ue8m0") is DTypeCode.FP8_E8M0
    assert parse_dtype_code("fp4") is DTypeCode.FP4_E2M1
    assert parse_dtype_code("fp4_e2m1") is DTypeCode.FP4_E2M1
    assert parse_dtype_code("mx_fp4") is DTypeCode.MXFP4
    assert parse_dtype_code("mxfp4_e2m1") is DTypeCode.MXFP4
    assert parse_dtype_code("hf32") is DTypeCode.HF32
    assert parse_dtype_code(DTypeCode.HF32) is DTypeCode.HF32
    for bad_token in ("", "unknown_dtype", "turboquant_4bit_nc"):
        with pytest.raises(ModelingError, match="invalid_dtype_code"):
            parse_dtype_code(bad_token)

    assert parse_optional_dtype_code("") == ""
    assert parse_optional_dtype_code("   ") == ""
    assert parse_optional_dtype_code("e8m0") is DTypeCode.FP8_E8M0
    with pytest.raises(ModelingError, match="invalid_dtype_code"):
        parse_optional_dtype_code("not_a_dtype")

    assert parse_weight_format("int4_pack") == "int4_pack"
    assert parse_weight_format("W4A8-ModelSlim") == "w4a8_modelslim"
    assert parse_weight_format("fp8_block128") == "fp8_block128"
    assert parse_weight_format("nvfp4") == "nvfp4"
    assert parse_weight_format("w8a8_dynamic") == "w8a8_dynamic"
    assert parse_weight_format(DTypeCode.BF16) == "bf16"
    assert "int4_pack" in get_args(WeightFormat)
    with pytest.raises(ModelingError, match="invalid_weight_format"):
        parse_weight_format("mystery_weight")

    assert parse_mamba_cache_dtype("BFloat16") == "bf16"
    assert parse_mamba_cache_dtype("") == "auto"
    assert set(get_args(MambaCacheDtype)) == {"auto", "bf16", "fp16", "fp32"}
    with pytest.raises(ModelingError, match="invalid_mamba_cache_dtype"):
        parse_mamba_cache_dtype("int8")

    # Zero raw-str smuggling in __post_init__ across all 5 IR files
    with pytest.raises(ModelingError, match="native_matrix_dtypes_require_dtype_code"):
        DieMicroarchSpec(1, 2, 1e9, 1, 1, 1, 1, 1, 1, native_matrix_dtypes=("bf16",))  # raw str rejected
    with pytest.raises(ModelingError, match="cache_main_kv_dtype_requires_dtype_code"):
        CacheDtypeBinding("bf16", EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")
    with pytest.raises(ModelingError, match="cache_prefill_kv_handoff_dtype_requires_dtype_code"):
        CacheDtypeBinding(DTypeCode.BF16, Slot.of(DTypeCode.INT8.value), EMPTY_SLOT, "", "", False, "ND", "none")
    with pytest.raises(ModelingError, match="cache_index_cache_dtype_requires_dtype_code"):
        CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, Slot.of(DTypeCode.INT8.value), "", "", False, "ND", "none")
    with pytest.raises(ModelingError, match="cache_mamba_ssm_state_dtype_requires_optional_dtype_code"):
        CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "fp32", "", False, "ND", "none")
    with pytest.raises(ModelingError, match="cache_mamba_conv_state_dtype_requires_optional_dtype_code"):
        CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "bf16", False, "ND", "none")
    with pytest.raises(ModelingError, match="cache_index_scale_dtype_requires_dtype_code"):
        CacheDtypeBinding(
            DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none",
            index_scale_dtype=Slot.of(DTypeCode.FP32.value),
        )
    with pytest.raises(ModelingError, match="invalid_post_load_source_format"):
        PostLoadWeightABI("attn.qkv", "not_a_weight", "bf16", "ND")
    with pytest.raises(ModelingError, match="invalid_post_load_resident_format"):
        PostLoadWeightABI("attn.qkv", "bf16", "not_a_weight", "ND")
    with pytest.raises(ModelingError, match="layer_quant_activation_dtype_requires_dtype_code"):
        LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", "bf16", "stack_default")
    with pytest.raises(ModelingError, match="layer_quant_routed_activation_dtype_requires_dtype_code"):
        LayerQuantBinding(
            0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default",
            routed_activation_dtype=Slot.of(DTypeCode.INT8.value),
        )
    with pytest.raises(ModelingError, match="kv_quant_compute_dtype_requires_dtype_code"):
        KvChannelQuantization((4, 64), "bf16")
    with pytest.raises(ModelingError, match="cache_plane_dtype_requires_dtype_code"):
        CachePlaneABI("k", "payload", ("t",), (4,), (4,), "bf16")
    with pytest.raises(ModelingError, match="cache_plane_scale_dtype_requires_optional_dtype_code"):
        CachePlaneABI("k", "payload", ("t",), (4,), (4,), DTypeCode.FP8_E4M3, scale_dtype="e8m0")
    with pytest.raises(ModelingError, match="cache_plane_offset_dtype_requires_optional_dtype_code"):
        CachePlaneABI("k", "payload", ("t",), (4,), (4,), DTypeCode.INT8, offset_dtype="int8")
    with pytest.raises(ModelingError, match="cache_plane_suffix_dtype_requires_optional_dtype_code"):
        CachePlaneABI("k", "payload", ("t",), (4,), (4,), DTypeCode.INT8, suffix_dtype="bf16")
    valid_plane = CachePlaneABI("k", "payload", ("t",), (4,), (4,), DTypeCode.BF16)
    with pytest.raises(ModelingError, match="cache_state_record_dtype_requires_optional_dtype_code"):
        CacheStateABI("target", 0, "kv_k", "l0.k", (valid_plane,), record_dtype="bf16")
    with pytest.raises(ModelingError, match="invalid_mamba_cache_dtype"):
        SpeculativeRecurrentFeatureConfig(mamba_cache_dtype="int8")
    with pytest.raises(ModelingError, match="invalid_mamba_ssm_cache_dtype"):
        SpeculativeRecurrentFeatureConfig(mamba_ssm_cache_dtype="int8")
    with pytest.raises(ModelingError, match="state_plane_dtype_requires_dtype_code"):
        StatePlaneResidency("gqa_kv", "bf16", 64, 64)
    with pytest.raises(ModelingError, match="operand_activation_output_dtypes_require_dtype_code"):
        OperandExecutionDeclaration(activation_output_dtypes=Slot.of(("int8", "fp32")))


def test_b3b2_plan_and_graph_dtype_fields_reject_raw_str_smuggling():
    """B3b2 strict parsers + zero raw-str smuggling across all 9 migrated IR fields."""
    assert parse_physical_storage_format("ND") == "ND"
    assert parse_physical_storage_format("  fractal_nz ") == "FRACTAL_NZ"
    assert parse_physical_storage_format("PA_NZ_SCALE") == "PA_NZ_SCALE"
    assert parse_physical_storage_format("packed_row") == "packed_row"
    assert parse_physical_storage_format("strided") == "strided"
    assert parse_physical_storage_format("contiguous") == "ND"
    assert parse_physical_storage_format("TN") == "ND"
    assert "PA_NZ_SCALE" in get_args(get_args(PhysicalStorageFormat)[1])
    with pytest.raises(ModelingError, match="invalid_physical_storage_format"):
        parse_physical_storage_format("unknown_layout")

    assert TransformSpec().transform_dtype is DTypeCode.BF16
    assert QuantFormatSpec("BF16", 16, 16).scale_dtype == "none"

    with pytest.raises(ModelingError, match="transform_dtype_requires_dtype_code"):
        TransformSpec(transform_dtype="BF16")
    with pytest.raises(ModelingError, match="quant_format_scale_dtype_requires_dtype_code"):
        QuantFormatSpec("MXFP4", 4, 8, scale_dtype="E8M0")
    with pytest.raises(ModelingError, match="tensor_spec_dtype_requires_dtype_code"):
        TensorSpec("hidden", (4, 16), "bf16", 128)
    with pytest.raises(ModelingError, match="logical_port_edge_dtype_requires_dtype_code"):
        LogicalPortEdge(NodeId("a"), PortName("x"), NodeId("b"), PortName("x"), "bf16")
    with pytest.raises(ModelingError, match="invalid_physical_storage_format"):
        PhysicalTensorLayout("x", (4,), (4,), "BAD_FMT", DTypeCode.BF16, 8, 8)
    with pytest.raises(ModelingError, match="physical_tensor_layout_dtype_requires_dtype_code"):
        PhysicalTensorLayout("x", (4,), (4,), "ND", "bf16", 8, 8)
    abi = ResolvedAbiCapability("vec", "aclnnAdd", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    with pytest.raises(ModelingError, match="fused_expert_compute_dtypes_requires_optional_dtype_code"):
        PhysicalKernelOp(
            (0, 0, 0, "moe"), ("moe",), "moe_dispatch", abi, (), (),
            VectorNormKernelSpec(variant="pointwise_alu"), 0, EMPTY_SLOT, 0, "eager", (), (),
            fused_expert_compute_dtypes=("bf16", ""),
        )
    with pytest.raises(ModelingError, match="invalid_vector_norm_variant"):
        VectorNormKernelSpec(variant="elementwise_generic")  # type: ignore[arg-type]
    with pytest.raises(ModelingError, match="physical_port_binding_dtype_requires_dtype_code"):
        PhysicalPortBinding("x", "prod", "out", "bf16")
    with pytest.raises(ModelingError, match="structural_alias_witness_dtype_requires_dtype_code"):
        StructuralAliasWitness((0, 0, 0, "a"), (0, 0, 0, "p"), "out", "in", 16, (), "bf16", (8,))


def test_b3b3_affine_conservation_and_tensor_dtype_fields_reject_raw_str_smuggling():
    """B3b3 zero raw-str smuggling across all 12 migrated affine/conservation/tensor fields."""
    with pytest.raises(ModelingError, match="bit_affine_layout_dtype_requires_dtype_code"):
        BitAffineLayout("buf", 64, 16, 0, (4,), (16,), 16, "bf16")
    with pytest.raises(ModelingError, match="affine_port_realization_required_dtype_requires_optional_dtype_code"):
        AffinePortRealization("x", required_dtype="bf16")
    assert AffinePortRealization("x", required_dtype="").required_dtype == ""
    assert AffinePortRealization("x", required_dtype=DTypeCode.BF16).required_dtype is DTypeCode.BF16
    with pytest.raises(ModelingError, match="consumer_port_contract_required_dtype_requires_dtype_code"):
        ConsumerPortContract("c", "x", "BF16", 16)
    with pytest.raises(ModelingError, match="materialize_glue_op_witness_src_dtype_requires_dtype_code"):
        MaterializeGlueOpWitness("Cast", "bf16", DTypeCode.FP32, "cast")
    with pytest.raises(ModelingError, match="materialize_glue_op_witness_dst_dtype_requires_dtype_code"):
        MaterializeGlueOpWitness("Cast", DTypeCode.BF16, "FP32", "cast")

    with pytest.raises(ModelingError, match="semantic_work_item_dtype_requires_dtype_code"):
        SemanticWorkItem("w0", "matrix_mac", "MXFP4", 64)
    with pytest.raises(ModelingError, match="precision_transition_src_dtype_requires_dtype_code"):
        PrecisionTransition("BF16", DTypeCode.MXFP4)
    with pytest.raises(ModelingError, match="precision_transition_dst_dtype_requires_dtype_code"):
        PrecisionTransition(DTypeCode.BF16, "MXFP4")
    with pytest.raises(ModelingError, match="subgraph_demand_entry_payload_dtype_requires_optional_dtype_code"):
        SubgraphDemandEntry(0, 0, 0, "src", "role", payload_dtype="bf16")
    assert SubgraphDemandEntry(0, 0, 0, "src", "role", payload_dtype="").payload_dtype == ""
    assert SubgraphDemandEntry(0, 0, 0, "src", "role", payload_dtype=DTypeCode.BF16).payload_dtype is DTypeCode.BF16
    with pytest.raises(ModelingError, match="semantic_work_capacity_dtype_requires_dtype_code"):
        SemanticWorkCapacity("matrix_mac", "bf16", 64)
    with pytest.raises(ModelingError, match="subgraph_demand_coverage_payload_dtype_requires_optional_dtype_code"):
        SubgraphDemandCoverage("src", "role", payload_dtype="bf16")
    assert SubgraphDemandCoverage("src", "role", payload_dtype="").payload_dtype == ""
    assert SubgraphDemandCoverage("src", "role", payload_dtype=DTypeCode.FP8_E4M3).payload_dtype is DTypeCode.FP8_E4M3

    layout = TensorLayout.contiguous((4, 8))
    with pytest.raises(ModelingError, match="tensor_value_dtype_requires_dtype_code"):
        TensorValue("p", "bf16", layout)
    tv = TensorValue("p", DTypeCode.BF16, layout)
    assert tv.dtype is DTypeCode.BF16
    assert tv.to_dict()["dtype"] is DTypeCode.BF16


def test_b3b4_leaf_linkage_dtype_fields_reject_raw_str_smuggling():
    """B3b4 zero raw-str smuggling across all 5 migrated leaf_linkage fields."""
    with pytest.raises(ModelingError, match="scale_plane_dtype_requires_optional_dtype_code"):
        ScalePlane("e8m0_block1x32", "e8m0", "", (2, 1), 2, 32)
    assert ScalePlane("none", "", "", (), 0, 0).dtype == ""
    assert ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "", (2, 1), 2, 32).dtype is DTypeCode.FP8_E8M0

    with pytest.raises(ModelingError, match="comm_intent_payload_dtype_requires_dtype_code"):
        CommIntent("all_to_all", "ep", "ep", (0, 1), 0, "int8")
    assert CommIntent("all_to_all", "ep", "ep", (0, 1), 0, DTypeCode.INT8).payload_dtype is DTypeCode.INT8

    with pytest.raises(ModelingError, match="tensor_port_contract_dtype_requires_dtype_code"):
        TensorPortContract("x", "ND", "bf16", (2, 4), (2, 4), 16, 16)
    port = TensorPortContract(
        "x", "ND", DTypeCode.FP8_E4M3, (2, 32), (2, 32), 64, 64,
        scales=ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "", (2, 1), 2, 32),
    )
    assert port.dtype is DTypeCode.FP8_E4M3
    assert port.scale_dtype is DTypeCode.FP8_E8M0

    with pytest.raises(ModelingError, match="cache_transfer_prefill_dtype_requires_dtype_code"):
        CacheTransferContract("kv", "gqa_kv", "prefill_to_decode", "bf16", DTypeCode.FP8_E4M3, "ND", "ND",
                              (0,), (1,), (), 0, 0, 0, "HCCS")
    with pytest.raises(ModelingError, match="cache_transfer_decode_dtype_requires_dtype_code"):
        CacheTransferContract("kv", "gqa_kv", "prefill_to_decode", DTypeCode.BF16, "fp8_e4m3", "ND", "ND",
                              (0,), (1,), (), 0, 0, 0, "HCCS")
    transfer = CacheTransferContract(
        "kv", "gqa_kv", "prefill_to_decode", DTypeCode.BF16, DTypeCode.FP8_E4M3, "ND", "ND",
        (0,), (1,), (), 0, 0, 0, "HCCS",
    )
    assert transfer.prefill_dtype is DTypeCode.BF16
    assert transfer.decode_dtype is DTypeCode.FP8_E4M3


def test_b3c1_matrix_attention_indexer_dtype_fields_reject_raw_str_smuggling():
    """B3c1 zero raw-str smuggling across all 17 migrated Matrix/Attention/SparseIndexer fields."""
    with pytest.raises(ModelingError, match="grouped_matrix_shared_compute_dtype_requires_optional_dtype_code"):
        GroupedMatrixParams(shared_compute_dtype="bf16")
    with pytest.raises(ModelingError, match="grouped_matrix_shared_weight_dtype_requires_optional_dtype_code"):
        GroupedMatrixParams(shared_weight_dtype="int8")
    grouped = GroupedMatrixParams(shared_compute_dtype=DTypeCode.BF16, shared_weight_dtype=DTypeCode.INT8)
    assert grouped.shared_compute_dtype is DTypeCode.BF16
    assert grouped.shared_weight_dtype is DTypeCode.INT8
    assert GroupedMatrixParams().shared_compute_dtype == ""
    assert GroupedMatrixParams().shared_weight_dtype == ""

    with pytest.raises(ModelingError, match="mx_quant_epilogue_quant_dtype_requires_optional_dtype_code"):
        MxQuantEpilogueParams(epilogue_quant_dtype="mxfp8")
    with pytest.raises(ModelingError, match="mx_quant_weight_scale_dtype_requires_optional_dtype_code"):
        MxQuantEpilogueParams(weight_scale_dtype="e8m0")
    mx = MxQuantEpilogueParams(epilogue_quant_dtype=DTypeCode.MXFP8, weight_scale_dtype=DTypeCode.FP8_E8M0)
    assert mx.epilogue_quant_dtype is DTypeCode.MXFP8
    assert mx.weight_scale_dtype is DTypeCode.FP8_E8M0
    assert MxQuantEpilogueParams().epilogue_quant_dtype == ""
    assert MxQuantEpilogueParams().weight_scale_dtype == ""

    for field_name, bad_val in (
        ("dtype_a", "bf16"),
        ("dtype_b", "fp8_e4m3"),
        ("compute_dtype", "bf16"),
        ("output_dtype", "bf16"),
    ):
        with pytest.raises(ModelingError, match=f"matrix_{field_name}_requires_dtype_code"):
            MatrixKernelSpec(**{field_name: bad_val})
    for field_name, bad_val in (
        ("activation_scale_format", "fp8_e8m0"),
        ("weight_scale_format", "fp32"),
    ):
        with pytest.raises(ModelingError, match=f"matrix_{field_name}_requires_optional_dtype_code"):
            MatrixKernelSpec(**{field_name: bad_val})
    matrix = MatrixKernelSpec(
        dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP4_E2M1,
        compute_dtype=DTypeCode.FP4_E2M1, output_dtype=DTypeCode.BF16,
        activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
    )
    assert (matrix.dtype_a, matrix.dtype_b, matrix.compute_dtype, matrix.output_dtype) == (
        DTypeCode.FP8_E4M3, DTypeCode.FP4_E2M1, DTypeCode.FP4_E2M1, DTypeCode.BF16,
    )
    assert matrix.activation_scale_format is DTypeCode.FP8_E8M0
    assert matrix.weight_scale_format is DTypeCode.FP8_E8M0
    assert MatrixKernelSpec().activation_scale_format == ""
    assert MatrixKernelSpec().weight_scale_format == ""

    for field_name, bad_val in (("kv_dtype", "int8"), ("query_dtype", "bf16"), ("output_dtype", "bf16")):
        with pytest.raises(ModelingError, match=f"attention_{field_name}_requires_dtype_code"):
            AttentionKernelSpec(**{field_name: bad_val})
    attn = AttentionKernelSpec(kv_dtype=DTypeCode.INT8, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16)
    assert (attn.kv_dtype, attn.query_dtype, attn.output_dtype) == (DTypeCode.INT8, DTypeCode.BF16, DTypeCode.BF16)

    for field_name, bad_val in (
        ("query_dtype", "bf16"),
        ("cache_dtype", "int8"),
        ("head_weight_dtype", "fp16"),
        ("output_dtype", "int32"),
    ):
        with pytest.raises(ModelingError, match=f"sparse_indexer_{field_name}_requires_dtype_code"):
            SparseIndexerKernelSpec(**{field_name: bad_val})
    indexer = SparseIndexerKernelSpec(
        query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8,
        head_weight_dtype=DTypeCode.FP16, output_dtype=DTypeCode.INT32,
    )
    assert (indexer.query_dtype, indexer.cache_dtype, indexer.head_weight_dtype, indexer.output_dtype) == (
        DTypeCode.INT8, DTypeCode.INT8, DTypeCode.FP16, DTypeCode.INT32,
    )


def test_b3c2_final_leaf_specs_dtype_fields_reject_raw_str_smuggling():
    """B3c2 zero raw-str smuggling across all final 30 migrated leaf_specs fields (AG022 == 0)."""
    for field_name, bad_val in (
        ("stored_chunk_state_dtype", "fp32"),
        ("gate_dtype", "fp32"),
        ("beta_dtype", "bf16"),
    ):
        with pytest.raises(ModelingError, match=f"gdn_{field_name}_requires_dtype_code"):
            GdnParams(8, 8, 8, 64, 64, **{field_name: bad_val})
    gdn = GdnParams(
        8, 8, 8, 64, 64,
        stored_chunk_state_dtype=DTypeCode.FP32, gate_dtype=DTypeCode.FP32, beta_dtype=DTypeCode.BF16,
    )
    assert (gdn.stored_chunk_state_dtype, gdn.gate_dtype, gdn.beta_dtype) == (
        DTypeCode.FP32, DTypeCode.FP32, DTypeCode.BF16,
    )

    for field_name, bad_val in (("gate_dtype", "fp32"), ("beta_dtype", "fp32")):
        with pytest.raises(ModelingError, match=f"kda_{field_name}_requires_dtype_code"):
            KdaParams(8, 8, 64, 64, **{field_name: bad_val})
    kda = KdaParams(8, 8, 64, 64, gate_dtype=DTypeCode.FP32, beta_dtype=DTypeCode.BF16)
    assert (kda.gate_dtype, kda.beta_dtype) == (DTypeCode.FP32, DTypeCode.BF16)

    for field_name, bad_val in (("record_dtype", "bf16"), ("kg_dtype", "fp32")):
        with pytest.raises(ModelingError, match=f"recover_ssm_{field_name}_requires_dtype_code"):
            RecoverSsmParams(4, **{field_name: bad_val})
    recover = RecoverSsmParams(4, record_dtype=DTypeCode.FP16, kg_dtype=DTypeCode.FP32)
    assert (recover.record_dtype, recover.kg_dtype) == (DTypeCode.FP16, DTypeCode.FP32)

    for field_name, bad_val in (("dtype", "bf16"), ("state_dtype", "fp32")):
        with pytest.raises(ModelingError, match=f"recurrent_{field_name}_requires_dtype_code"):
            RecurrentKernelSpec(**{field_name: bad_val})
    recurrent = RecurrentKernelSpec(dtype=DTypeCode.BF16, state_dtype=DTypeCode.FP32)
    assert (recurrent.dtype, recurrent.state_dtype) == (DTypeCode.BF16, DTypeCode.FP32)

    for field_name, bad_val in (("dtype", "bf16"), ("output_dtype", "fp8_e4m3")):
        with pytest.raises(ModelingError, match=f"moe_routing_{field_name}_requires_dtype_code"):
            MoeRoutingKernelSpec(**{field_name: bad_val})
    routing = MoeRoutingKernelSpec(dtype=DTypeCode.FP32, output_dtype=DTypeCode.BF16)
    assert (routing.dtype, routing.output_dtype) == (DTypeCode.FP32, DTypeCode.BF16)

    for field_name, bad_val in (("dtype", "bf16"), ("dispatch_dtype", "bf16"), ("combine_dtype", "bfloat16")):
        with pytest.raises(ModelingError, match=f"moe_dispatch_{field_name}_requires_dtype_code"):
            MoeDispatchKernelSpec(**{field_name: bad_val})
    dispatch = MoeDispatchKernelSpec(
        dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.FP8_E4M3, combine_dtype=DTypeCode.BF16,
    )
    assert (dispatch.dtype, dispatch.dispatch_dtype, dispatch.combine_dtype) == (
        DTypeCode.BF16, DTypeCode.FP8_E4M3, DTypeCode.BF16,
    )

    with pytest.raises(ModelingError, match="collective_dtype_requires_dtype_code"):
        CollectiveKernelSpec(dtype="bf16")
    assert CollectiveKernelSpec(dtype=DTypeCode.FP16).dtype is DTypeCode.FP16

    with pytest.raises(ModelingError, match="aicpu_comm_dtype_requires_dtype_code"):
        AicpuCommKernelSpec(dtype="bf16")
    assert AicpuCommKernelSpec(dtype=DTypeCode.FP32).dtype is DTypeCode.FP32

    with pytest.raises(ModelingError, match="rotary_coefficient_dtype_requires_dtype_code"):
        RotaryParams(64, 64, 8, 128, coefficient_dtype="fp32")
    assert RotaryParams(64, 64, 8, 128, coefficient_dtype=DTypeCode.BF16).coefficient_dtype is DTypeCode.BF16

    for field_name, bad_val in (
        ("input_dtype", "bf16"),
        ("output_dtype", "bf16"),
        ("compute_dtype", "float32"),
    ):
        with pytest.raises(ModelingError, match=f"vector_norm_{field_name}_requires_dtype_code"):
            VectorNormKernelSpec(**{field_name: bad_val})
    for field_name, bad_val in (
        ("decay_input_dtype", "bf16"),
        ("beta_input_dtype", "bf16"),
        ("beta_output_dtype", "bf16"),
    ):
        with pytest.raises(ModelingError, match=f"vector_norm_{field_name}_requires_optional_dtype_code"):
            VectorNormKernelSpec(**{field_name: bad_val})
    vec = VectorNormKernelSpec(
        input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.BF16, compute_dtype=DTypeCode.FP32,
        decay_input_dtype=DTypeCode.BF16, beta_input_dtype=DTypeCode.FP32, beta_output_dtype=DTypeCode.BF16,
    )
    assert (vec.input_dtype, vec.output_dtype, vec.compute_dtype) == (
        DTypeCode.FP32, DTypeCode.BF16, DTypeCode.FP32,
    )
    assert (vec.decay_input_dtype, vec.beta_input_dtype, vec.beta_output_dtype) == (
        DTypeCode.BF16, DTypeCode.FP32, DTypeCode.BF16,
    )
    default_vec = VectorNormKernelSpec()
    assert (default_vec.decay_input_dtype, default_vec.beta_input_dtype, default_vec.beta_output_dtype) == ("", "", "")

    for field_name, bad_val in (("source_dtype", "bf16"), ("cache_dtype", "fp8_e4m3")):
        with pytest.raises(ModelingError, match=f"cache_commit_{field_name}_requires_dtype_code"):
            CacheCommitKernelSpec(**{field_name: bad_val})
    commit = CacheCommitKernelSpec(source_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.FP8_E4M3)
    assert (commit.source_dtype, commit.cache_dtype) == (DTypeCode.BF16, DTypeCode.FP8_E4M3)

    with pytest.raises(ModelingError, match="hyper_conn_dtype_requires_dtype_code"):
        HyperConnKernelSpec(dtype="bf16")
    assert HyperConnKernelSpec(dtype=DTypeCode.FP32).dtype is DTypeCode.FP32

    for field_name, bad_val in (("q_dtype", "bf16"), ("kv_dtype", "fp8_e4m3")):
        with pytest.raises(ModelingError, match=f"diffusion_sparse_attn_{field_name}_requires_dtype_code"):
            DiffusionSparseAttnParams(1, 8, 128, 64, 64, 16, 16, 0.5, **{field_name: bad_val})
    dsa = DiffusionSparseAttnParams(
        1, 8, 128, 64, 64, 16, 16, 0.5, q_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.FP8_E4M3,
    )
    assert (dsa.q_dtype, dsa.kv_dtype) == (DTypeCode.BF16, DTypeCode.FP8_E4M3)

    for field_name, bad_val in (("dtype", "fp8_e4m3fn"), ("output_dtype", "bf16")):
        with pytest.raises(ModelingError, match=f"diffusion_{field_name}_requires_dtype_code"):
            DiffusionKernelSpec(**{field_name: bad_val})
    diff = DiffusionKernelSpec(dtype=DTypeCode.FP8_E4M3, output_dtype=DTypeCode.BF16)
    assert (diff.dtype, diff.output_dtype) == (DTypeCode.FP8_E4M3, DTypeCode.BF16)


def test_routing_realization_five_way_conservation_and_explicit_modes() -> None:
    from mindie_agent.sim.hub.lowering.specs_matrix_attn import matrix_spec, routing_link
    from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_domain_contracts import ExpertAssignmentLedger
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpMoeContract
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.prediction.sharding.routing import (
        continuous_balanced_ledger,
        expert_assignment_ledger,
    )

    ledger = continuous_balanced_ledger(16, 4, 8, (1, 1, 1, 0), allocated_by_rank=(1, 1, 1, 1))
    dedup_rows, dedup_red = ledger.deduplicated_peer_traffic()
    peer_total = sum(sum(r) for r in ledger.peer_assignments)
    dedup_total = sum(sum(r) for r in dedup_rows)
    tail_contract = RoutingRealizationContract(
        contract_id="0:0:decode:continuous_balanced_ep:4",
        routing_policy="balanced",
        ep_world_size=4,
        num_logical_experts=16,
        num_physical_experts=16,
        redundant_slots=0,
        top_k=8,
        global_routed_tokens=24,
        local_input_tokens=1,
        local_received_tokens=6,
        per_expert_token_counts=ledger.rank_expert_rows[0],
        active_experts_per_rank=4,
        mean_rank_received_tokens=6.0,
        max_rank_received_tokens=6,
        straggler_skew_ratio=1.0,
        straggler_rank_token_counts=ledger.rank_expert_rows[0],
        valid_tokens=3,
        uniform_source_assignments=(8, 8, 8, 0),
        peer_assignment_rows=ledger.peer_assignments,
        deduplicated_peer_rows=dedup_rows,
        deduplicated_combine_reductions=dedup_red,
        source_valid_tokens=(1, 1, 1, 0),
        source_allocated_tokens=(1, 1, 1, 1),
        allocation_basis="continuous_balanced_cursor",
        valid_slots=24,
        source_valid_slots=(8, 8, 8, 0),
        capacity_slots=32,
        source_allocated_slots=(8, 8, 8, 8),
        padded_transport_slots=32,
        duplicate_send_slots=peer_total - dedup_total,
        dropped_routed_tokens=0,
        realization_mode="exact_routing",
        applicability_scope="balanced_expert_ledger",
    )
    assert tail_contract.valid_slots == 24
    assert tail_contract.capacity_slots == 32
    assert tail_contract.padded_transport_slots == 32
    assert tail_contract.duplicate_send_slots == peer_total - dedup_total
    assert tail_contract.dropped_routed_tokens == 0

    drop_pad_contract = RoutingRealizationContract(
        contract_id="0:0:decode:drop_pad:4",
        routing_policy="balanced",
        ep_world_size=4,
        num_logical_experts=16,
        num_physical_experts=16,
        redundant_slots=0,
        top_k=8,
        global_routed_tokens=20,
        local_input_tokens=1,
        local_received_tokens=5,
        per_expert_token_counts=(2, 1, 1, 1),
        active_experts_per_rank=4,
        mean_rank_received_tokens=5.0,
        max_rank_received_tokens=5,
        straggler_skew_ratio=1.0,
        straggler_rank_token_counts=(2, 1, 1, 1),
        dispatch_capacity_rows=5,
        drop_pad_mode="drop_pad",
        valid_tokens=3,
        uniform_source_assignments=(7, 7, 6, 0),
        source_valid_tokens=(1, 1, 1, 0),
        source_allocated_tokens=(1, 1, 1, 1),
        allocation_basis="probabilistic_ep_estimate",
        valid_slots=24,
        source_valid_slots=(8, 8, 8, 0),
        capacity_slots=20,
        padded_transport_slots=32,
        dropped_routed_tokens=4,
        realization_mode="probabilistic_estimate",
        applicability_scope="probabilistic_straggler_ep_bound",
    )
    assert drop_pad_contract.valid_slots - drop_pad_contract.dropped_routed_tokens == 20

    with pytest.raises(ValueError, match="routing_global_valid_slots_conservation_mismatch"):
        replace(tail_contract, peer_assignment_rows=(), uniform_source_assignments=(), deduplicated_peer_rows=(), duplicate_send_slots=0, valid_slots=0, global_routed_tokens=32)
    with pytest.raises(ValueError, match="routing_uniform_assignments_source_valid_mismatch"):
        replace(
            tail_contract,
            peer_assignment_rows=(),
            deduplicated_peer_rows=(),
            duplicate_send_slots=0,
            uniform_source_assignments=(6, 6, 6, 6),
        )
    with pytest.raises(ValueError, match="routing_dropless_cannot_drop_tokens"):
        replace(tail_contract, dropped_routed_tokens=1)
    with pytest.raises(ValueError, match="routing_capacity_below_valid_slots"):
        replace(tail_contract, source_allocated_slots=(), capacity_slots=16)
    with pytest.raises(ValueError, match="routing_padded_transport_below_valid_slots"):
        replace(tail_contract, padded_transport_slots=16)
    with pytest.raises(ValueError, match="routing_duplicate_send_slots_mismatch"):
        replace(tail_contract, duplicate_send_slots=tail_contract.duplicate_send_slots + 1)
    with pytest.raises(ValueError, match="routing_probabilistic_cannot_carry_exact_peer_matrix"):
        replace(tail_contract, realization_mode="probabilistic_estimate", allocation_basis="probabilistic_ep_estimate")
    with pytest.raises(ValueError, match="routing_exact_mode_probabilistic_basis_mismatch"):
        replace(tail_contract, peer_assignment_rows=(), deduplicated_peer_rows=(), duplicate_send_slots=0, allocation_basis="probabilistic_ep_estimate")

    # Fail-closed routing_link & matrix_spec checks (no silent clear or lossy rebuild).
    x = TensorSpec("x", (6, 64), DTypeCode.BF16, 6 * 64 * 2)
    y = TensorSpec("y", (6, 64), DTypeCode.BF16, 6 * 64 * 2)
    assign_ledger = expert_assignment_ledger(ledger).value
    bad_assign_ledger = ExpertAssignmentLedger(
        basis=assign_ledger.basis,
        global_tokens=assign_ledger.global_tokens,
        global_expert_rows=(2, 2, 2, 2) + assign_ledger.global_expert_rows[4:],
        local_expert_rows=(2, 2, 2, 2),
        rank_assignment_rows=(8, 6, 6, 6),
        expert_placement=assign_ledger.expert_placement,
        communication_assumption=assign_ledger.communication_assumption,
    )
    mismatch_node = LogicalOpNode(
        op_id="s0.l0.expert_up",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(x,),
        logical_outputs=(y,),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        execution=OpExecutionContract(
            matrix=Slot.of(MatrixExecutionDeclaration(variant=Slot.of("grouped_gemm"))),
            moe=OpMoeContract(
                routing_realization=Slot.of(tail_contract),
                assignment_ledger=Slot.of(bad_assign_ledger),
            ),
        ),
    )
    with pytest.raises(ValueError, match="routing_realization_assignment_ledger_mismatch"):
        routing_link(mismatch_node, ParallelTopology(tp=4, dp=1, ep=4, pp=1, sp=False), EMPTY_SLOT, grouped_matrix=True)

    grp_mismatch_node = LogicalOpNode(
        op_id="s0.l0.expert_up",
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(x,),
        logical_outputs=(y,),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        execution=OpExecutionContract(
            matrix=Slot.of(MatrixExecutionDeclaration(
                variant=Slot.of("grouped_gemm"),
                expert_rows=Slot.of((2, 2, 2, 0)),
            )),
            moe=OpMoeContract(routing_realization=Slot.of(tail_contract)),
        ),
    )
    with pytest.raises(ValueError, match="routing_realization_group_rows_mismatch"):
        matrix_spec(grp_mismatch_node, "bf16", Slot.of(tail_contract), "grouped_gemm")
