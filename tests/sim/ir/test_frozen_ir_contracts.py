# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from inspect import signature
from typing import get_args, get_type_hints

import pytest
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.cann_op_taxonomy import CANN_OP_FAMILIES, classify_cann_op
from mindie_agent.contracts.ir.capability import (
    CapabilityGap,
    FrameworkCapabilityGap,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.types import MeshAxis, MeshAxisName, Phase
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.algebraic_traits import OpRef, PortRef
from mindie_agent.sim.ir.bindings import DTypeCode, FabricPortKey, PhysicalRouteKey
from mindie_agent.sim.ir.bindings import MeshAxis as BindingMeshAxis
from mindie_agent.sim.ir.cache_abi import (
    CacheDtypeBinding,
    CachePlaneABI,
    CacheStateABI,
    CacheStorageBinding,
    StateEffect,
)
from mindie_agent.sim.ir.ceiling_ir import DualBoundCertificate, FarkasCertificate
from mindie_agent.sim.ir.domain_types import AxisName, ShapeDimExtent, ShapeSignatureBucket
from mindie_agent.sim.ir.feature_plan import (
    CaptureBoundaryPolicy,
    CaptureBucketSet,
    CaptureSegmentKey,
    CoreCaptureMode,
    EngineFeatureEssenceIR,
    SpeculativeExecutionPolicy,
)
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    MeshAxisSpec,
    MeshTopology,
    QuantFormatSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.ir.memory_ledger import L2ResidencyState, L2SectorEntry
from mindie_agent.sim.ir.origin_receipt import StepStreamSyncEdge, StepSummaryMetrics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.pipeline_schedule import RationalTick
from mindie_agent.sim.ir.step_plan import StepPlan
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.ir.workload_distribution import (
    SessionTurnTemplate,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay

pytestmark = pytest.mark.tier0


def test_contract_homes_and_binding_types():
    assert BindingMeshAxis is MeshAxis
    assert tuple(axis.value for axis in MeshAxis) == get_args(MeshAxisName)
    assert FrameworkCapabilityGap is CapabilityGap
    assert CacheStorageBinding is CacheDtypeBinding
    assert CacheStateABI is not CacheDtypeBinding


@pytest.mark.parametrize("mode", get_args(CoreCaptureMode))
def test_all_capture_modes_are_legal_in_every_phase(mode):
    modes = tuple((phase, mode) for phase in get_args(Phase))
    bucket = CaptureBucketSet("vlm", "tokens", shape_signature_buckets=(ShapeSignatureBucket((ShapeDimExtent(AxisName("height"), 256),
                                                     ShapeDimExtent(AxisName("width"), 512))),))
    policy = CaptureBoundaryPolicy(mode, modes, (bucket,))
    assert policy.mode_by_phase == modes
    assert policy.bucket_sets == (bucket,)


def test_capture_duplicate_phase_and_speculative_bucket_validation():
    with pytest.raises(ValueError, match="duplicate Phase"):
        CaptureBoundaryPolicy(mode_by_phase=(("decode", "full"), ("decode", "mixed")))
    spec = SpeculativeExecutionPolicy(
        "mtp", num_speculative_tokens=3, verify_tree_non_root_nodes=14, acceptance_mode="uniform_geometric",
    )
    assert (spec.verify_query_tokens, spec.max_commit_depth) == (15, 4)
    with pytest.raises(ValueError, match="multiples of verify_query_tokens"):
        EngineFeatureEssenceIR(
            capture=CaptureBoundaryPolicy(bucket_sets=(CaptureBucketSet("verify", "verify_slots", (16,)),)),
            speculative=spec,
        )


def test_wire_dtos_preserve_integer_and_causal_identity():
    tick = RationalTick(60, 24)
    assert (tick.num_ns, tick.den) == (5, 2)
    with pytest.raises(FrozenInstanceError):
        tick.den = 3
    assert StepPlan("plan", 2, 1, ("die:0:aic_cube",), 1).schema_version == "sim.step_plan/1"
    key = CaptureSegmentKey("pool", "invocation_17", 2)
    edge = StepStreamSyncEdge(12, "Barrier", 0, "aic", (0, 1, 2, "aic"), 100, 1, "aiv", (1, 1, 2, "aiv"), 110, Slot.of(key))
    assert edge.capture_segment_id == "pool#invocation_17:2"
    assert PortRef(OpRef("result_of", "rewrite", "out"), "value", 1).op.kind == "result_of"
    cert = DualBoundCertificate(FarkasCertificate(3, (1,), (2,), 10), (42,), 7, 9)
    assert get_type_hints(DualBoundCertificate)["l_star_lean_ns"] is int
    assert cert.farkas.lambda_num == (1,)


def test_binding_distinguishes_flow_identity_and_shared_port():
    route = PhysicalRouteKey(0, 1, "roce", "port0")
    assert route != PhysicalRouteKey(0, 2, "roce", "port0")
    assert FabricPortKey("nic_port", 0, route.port_or_rail_id, "tx").engine_resource_name == "nic_port:0:port0:tx"
    assert ResolvedDeploymentBinding("sha", "sim_core", "rev", "diffusion", "A5", (), ()).schema_version == (
        "mindie.deployment-binding/1"
    )


def test_cache_state_effect_and_snapshot_are_frozen_records():
    plane = CachePlaneABI("k", "payload", ("token", "head"), (4, 8), (4, 8), DTypeCode.BF16)
    abi = CacheStateABI("target", 0, "kv_k", "layer.k", (plane,), kv_block_size=128, kernel_block_size=32)
    assert not abi.pool_region.present
    assert not abi.kv_pool_num_blocks.present
    assert abi.total_plane_bytes() == 64
    assert abi.expand_manager_blocks((2,)) == (8, 9, 10, 11)
    assert StateEffect("layer.k", "commit", Slot.of(2), "accepted", "request").version.value == 2
    with pytest.raises(ValueError, match="requires non-None version"):
        StateEffect("layer.k", "rollback")
    entry = L2SectorEntry("allocation:0", True, 512)
    state = L2ResidencyState(1024, 512, dirty_resident_bytes=512, sector_lru_snapshot=(entry,))
    assert state.sector_lru_snapshot == (entry,)
    assert state.resident_bytes == 512


def test_sharding_reads_legacy_positional_fields_and_exact_ragged_packets():
    source = TensorShardingSpec(
        "activation", (9, 64), (AxisPartition("dim0", "tp", 8, per_rank_extents=(2, 1, 1, 1, 1, 1, 1, 1)),),
        tuple(range(8)),
    )
    target = TensorShardingSpec("activation", (9, 64), (), tuple(range(8)))
    action = derive_reshard(source, target, elem_bytes=Slot.of(Fraction(1)))
    assert action.kind == "allgather"
    assert signature(TensorShardingSpec).parameters["mesh_axes"].kind.name == "KEYWORD_ONLY"
    assert ReshardAction("allgather", "tp", 8, 448, True, "gather").directional_bytes_per_rank == 448
    assert sum(t.wire_bytes for t in action.steps[0].directed_transfers if t.dst_rank == 0) == 448
    assert action.steps[0].max_rank_wire_bytes == 896
    assert action.steps[0].total_wire_bytes == 4032


def test_multi_axis_reshard_chooses_minimum_cost_order():
    ranks = tuple(range(8))
    mesh = MeshTopology(
        (MeshAxisSpec("pcp", 2), MeshAxisSpec("tp", 4)), 8,
        axis_bandwidth_gbps=(("pcp", 1000.0), ("tp", 10.0)),
    )
    shard = TensorShardingSpec("h", (8, 64), (AxisPartition(0, "pcp", 2), AxisPartition(1, "tp", 4)), ranks)
    full = TensorShardingSpec("h", (8, 64), (), ranks)
    action = derive_reshard(shard, full, mesh=Slot.of(mesh) if mesh is not None else Slot(), elem_bits=Slot.of(16))
    assert action.supported
    assert [step.mesh_axis for step in action.steps] == ["tp", "pcp"]
    assert action.total_wire_bytes_per_rank == 896
    assert derive_reshard(shard, full, mesh=Slot.of(mesh) if mesh is not None else Slot(), elem_bits=Slot.of(16), max_hops=1).status == "unsupported"


def test_reshard_resolves_partial_sum_before_pipeline_send():
    source = TensorShardingSpec("h", (4, 8), (AxisPartition(-1, "tp", 2, is_partial_sum=True),))
    target = TensorShardingSpec("h", (4, 8), ())
    action = derive_reshard(source, target, elem_bits=Slot.of(4), pp_stage_delta=1)
    assert [step.collective for step in action.steps] == ["allreduce", "p2p"]
    assert action.steps[0].resolves_partial_sum
    assert action.steps[1].max_rank_wire_bytes == 16
    assert derive_reshard(source, target, elem_bits=Slot.of(4), pp_stage_delta=1, max_hops=1).status == "unsupported"
    assert derive_reshard(source, target).status == "unknown_symbolic"


def test_quant_format_counts_group_scales_for_all_leading_dims():
    fmt = QuantFormatSpec("MXFP4", 4, 8, scale_elem_bits=8, group_shape=(1, 32), scale_pack_multiple=2)
    assert fmt.physical_bytes((2, 3, 65)) == (195, 24, 0)


def test_variable_length_workload_conserves_probability_mass():
    turn = SessionTurnTemplate(0, 128, 16)
    bucket = WorkloadQuantileBucket("short", 1.0, (turn,))
    assert WorkloadDistributionSpec(buckets=(bucket,)).buckets[0].session_turns[0].shared_prefix_group == ""
    with pytest.raises(ValueError, match="sum_to_one"):
        WorkloadDistributionSpec(buckets=(bucket, bucket))


@pytest.mark.parametrize(("name", "kernel_type", "family"), [
    ("AivKernel", "hcom_receive__412", "HCCL_Comm"),
    ("hcom_allReduce_AicpuKernel_1", "AI_CPU", "HCCL_AICPU_Sched"),
    ("Memcpy", "SDMA", "SDMA"),
    ("aclnnSwiGlu", "", "GEMM_FFN"),
    ("aclnnGroupedMatmul", "", "MoE_GMM"),
    ("HcclMoeDistributeDispatch", "", "MoE_MC2"),
    ("aclnnFlatQuantV2", "", "Norm_Quant"),
    ("_prepare_gdn_kernel", "", "Attention_MLA_LinearAttn"),
])
def test_cann_taxonomy_routes_known_operations(name, kernel_type, family):
    assert len(CANN_OP_FAMILIES) == 11
    result = classify_cann_op(name, kernel_type)
    assert (result.family, result.status) == (family, "classified")


def test_cann_taxonomy_retains_unknown_abi():
    result = classify_cann_op("uncatalogued_device_op")
    assert (result.family, result.status) == (None, "unknown_abi")



def test_strided_local_tp_gather_uses_only_missing_pcp_local_ranges():
    ranks = tuple(range(64))
    mesh = MeshTopology(
        (MeshAxisSpec("pcp", 4), MeshAxisSpec("tp", 16), MeshAxisSpec("local_tp", 8, stride=2, parent=Slot.of("tp"))),
        64,
    )
    pcp = AxisPartition(0, "pcp", 4)
    source = TensorShardingSpec("h", (4096, 7168), (pcp, AxisPartition(1, "tp", 16)), ranks)
    target = TensorShardingSpec("h", (4096, 7168), (pcp, AxisPartition(1, "local_tp", 8)), ranks)
    action = derive_reshard(source, target, mesh=Slot.of(mesh) if mesh is not None else Slot(), elem_bits=Slot.of(16), max_hops=1)
    assert action.kind == "allgather"
    assert action.total_wire_bytes_per_rank == 917_504
    assert all(transfer.src_rank ^ transfer.dst_rank == 1 for transfer in action.steps[0].directed_transfers)


def test_l2_rate_prefers_calibrated_overlay_and_primitive():
    hw = resolve_hardware_env("Ascend950DT_9582")
    assert replace(hw, rate_overlay=Slot()).l2_service_bytes_per_s == hw.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s").value_or(None)
    overlay = CalibratedRateOverlay("Ascend950DT_9582", "9.3.0", "overlay", rates=(("l2", 4e12),))
    assert replace(hw, rate_overlay=Slot.of(overlay) if overlay is not None else Slot()).l2_service_bytes_per_s == 4e12


def test_physical_plan_seals_resolved_deployment_and_scheduling():
    hw = resolve_hardware_env("Ascend950DT_9582")
    plan = PhysicalKernelPlan("logical", hw, "sim_core", "rewrite", (), (), ())
    resolved = replace(
        plan, resolved_deployment_sha256="binding",
        resolved_scheduling=(hw.dispatch_envelope.value_or(None), CaptureBoundaryPolicy("full")),
    )
    assert resolved.physical_plan_sha256 != plan.physical_plan_sha256
    assert replace(resolved, resolved_scheduling=(hw.dispatch_envelope.value_or(None), CaptureBoundaryPolicy("eager"))).physical_plan_sha256 != (
        resolved.physical_plan_sha256
    )


def test_step_summary_conserves_aicpu_host_and_idle_ns():
    summary = StepSummaryMetrics(
        1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, Metric.unobserved(), Metric.unobserved(), 0.0, 0.0,
        exposed_cube_us=0.6, exposed_aicpu_us=0.2, exposed_host_bubble_us=0.1, idle_or_wait_ns=100,
        step_span_ns=1000,
    )
    assert summary.step_conservation_err_ns == 0
    with pytest.raises(ValueError, match="does_not_conserve_span"):
        replace(summary, idle_or_wait_ns=200)


def test_abi_family_survives_unseen_exact_abi():
    spec = AbiInvocationSpec("", "aclnnFlatQuantV2", "unknown", "unknown", "captured_csv", "unknown_abi", (), (), ())
    assert spec.cann_op_family == "Norm_Quant"
    assert spec.to_compact_dict()["status"] == "unknown_abi"
