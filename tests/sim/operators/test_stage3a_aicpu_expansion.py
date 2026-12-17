# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Stage 3a AICPU companion & A5 executor-substituted expansion."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_invocation import L1BackendKind
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.frontend import compile_logical_step
from mindie_agent.sim.frontend.spmd import plan_spmd_sharding
from mindie_agent.sim.hub.evaluator import _l1_backend_overheads
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering import companion_parent_id
from mindie_agent.sim.hub.lowering.seal import kernel_companions
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    HcclOpExpansionMode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    RoutingRealizationContract,
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
    TensorPortContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, StageRole
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec,
    CollectiveKernelSpec,
    MoeDispatchKernelSpec,
)
from mindie_agent.sim.ir.op_enums import CollectiveAlgorithm, KernelFamily
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives import CollectiveLeaf
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    A5_AICPU_LAUNCH_COMPANION_KERNEL,
    AIV_MAX_CCL_LOOP_NUM,
    AIV_NON_AR_MAX_PER_RANK_BYTES,
    CCU_NON_AR_MAX_TOTAL_BYTES,
    CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES,
    DEFAULT_HCCL_BUFFSIZE_BYTES,
    WireCollectiveKind,
    compute_aicpu_launch_ms,
    resolve_aicpu_kernel_expansion,
    resolve_effective_hccl_expansion_mode,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_transport import MoeTransportLeaf
from mindie_agent.sim.reconciliation.projection import project_expected_step_plan
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
)
from tests.sim._support.modes import AttentionComm, ObservedKernel, ObservedOp, PhysicalTier

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"

_COLLECTIVE_ABI: dict[WireCollectiveKind, tuple[str, str, str, str]] = {
    "allreduce": ("allreduce", "HcclAllReduce", "hcom_allReduce_", "hcom_allReduce_AicpuKernel"),
    "allgather": ("allgather", "HcclAllGather", "hcom_allGather_", "hcom_allGather_AicpuKernel"),
    "reduce_scatter": ("reduce_scatter", "HcclReduceScatter", "hcom_reduceScatter_", "hcom_reduceScatter_AicpuKernel"),
    "alltoall": ("alltoall", "HcclAlltoAll", "hcom_alltoall_", "hcom_alltoall_AicpuKernel"),
    "alltoallv": ("alltoallv", "HcclAlltoAllV", "hcom_alltoallv_", "hcom_alltoallv_AicpuKernel"),
    "send": ("hcom_send_", "HcclSend", "hcom_send_", "hcom_send_AicpuKernel"),
    "recv": ("hcom_receive_", "HcclRecv", "hcom_receive_", "hcom_receive_AicpuKernel"),
    "broadcast": ("HcclBroadcast", "HcclBroadcast", "hcom_broadcast_", "hcom_broadcast_AicpuKernel"),
}
_A3_COMPANIONS: dict[WireCollectiveKind, str] = {
    "allreduce": "allreduceAicpuKernel",
    "allgather": "allgatherAicpuKernel",
    "reduce_scatter": "reduce_scatterAicpuKernel",
    "alltoall": "alltoallAicpuKernel",
    "alltoallv": "alltoallvAicpuKernel",
    "send": "sendAicpuKernel",
    "recv": "receiveAicpuKernel",
    "broadcast": "broadcastAicpuKernel",
}


def _group(hw: ResolvedHardwareEnv, ranks: tuple[int, ...], tier_name: str = "d2d_intra_node") -> HcclCommGroup:
    tier = hw.fabric.value.tier(tier_name).value
    transport: Literal["RoCE", "HCCS"] = "RoCE" if tier_name in {PhysicalTier.D2D_INTER_NODE.value, PhysicalTier.D2D_INTER_POD.value} else "HCCS"
    return HcclCommGroup(
        f"g:{tier_name}",
        ranks,
        transport,
        fabric_tier=tier.tier,
        link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    )


def _make_collective_op(
    hw: ResolvedHardwareEnv,
    collective: WireCollectiveKind,
    *,
    mode: HcclOpExpansionMode | None = None,
    ranks: tuple[int, ...] = (0, 1, 2, 3),
    tier_name: str = "d2d_intra_node",
    payload_bytes: int = 65_536,
    dtype: DTypeCode = DTypeCode.BF16,
    reduction_op_kind: Literal["auto", "none", "sum", "prod", "min", "max", "avg"] = "sum",
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "aclgraph_full",
    launch_path: Literal["hccl", "aclnn"] = "hccl",
    family: KernelFamily = "collectives",
    comm_axis: Literal["tp", "pp", "ep"] = "tp",
    spec_collective_override: WireCollectiveKind | None = None,
    inputs: tuple[PhysicalTensorLayout, ...] = (),
    outputs: tuple[PhysicalTensorLayout, ...] = (),
    payload_matrix_bytes: tuple[tuple[float, ...], ...] = (),
) -> PhysicalKernelOp:
    if collective in {"send", "recv"} and len(ranks) != 2:
        ranks = (0, 1)
    if collective == "alltoallv" and not payload_matrix_bytes:
        shard = float(max(2, payload_bytes // len(ranks)))
        payload_matrix_bytes = tuple(
            tuple(shard for _ in range(len(ranks)))
            for _ in range(len(ranks))
        )
    impl_id, symbol, primary_exp, _ = _COLLECTIVE_ABI[collective]
    group = _group(hw, ranks, tier_name)
    abi = ResolvedAbiCapability(
        impl_id,
        symbol,
        True,
        EMPTY_SLOT,
        launch_path,
        "caller",
        EMPTY_SLOT,
        hccl_expansion_mode=Slot.of(mode) if mode is not None else EMPTY_SLOT,
        device_kernel_expansion=(primary_exp,),
    )
    spec = CollectiveKernelSpec(
        collective=spec_collective_override or collective,
        comm_axis=comm_axis,
        payload_bytes=payload_bytes,
        dtype=dtype,
        reduction_op_kind=reduction_op_kind if collective in {"allreduce", "reduce_scatter"} else "auto",
        payload_matrix_bytes=payload_matrix_bytes,
    )
    return PhysicalKernelOp(
        (0, 0, ranks[0], f"op_{collective}"),
        (f"op_{collective}",),
        family,
        abi,
        inputs,
        outputs,
        spec,
        0,
        Slot.of(group),
        0,
        capture_mode,
        ("prev_op",),
        ("ctrl_op",),
    )


def test_selector_engine_payload_and_p2p_bounds_a5_and_a3_a2() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    route4_a5 = resolve_fabric_route(hw_a5, _group(hw_a5, (0, 1, 2, 3)), local_die=0)
    route128_a5 = resolve_fabric_route(hw_a5, _group(hw_a5, tuple(range(128)), "d2d_superpod"), local_die=0)

    # A5 selector scopes the AG/RS size guard to non-mesh communication.
    dcp_alltoall_3mib = 3 * 1024 * 1024
    for mode in ("CCU_MS", "CCU_SCHED"):
        for collective in ("allgather", "reduce_scatter"):
            op = _make_collective_op(hw_a5, collective, mode=mode)
            cap = CCU_NON_AR_MAX_TOTAL_BYTES // (4 if collective == "allgather" else 1)
            for levels, payload, expected in (
                (1, cap + 16, mode.lower()), (2, cap, mode.lower()), (2, cap + 16, "aicpu_sdma"),
            ):
                assert resolve_hccl_executor(
                    op, hw_a5, route4_a5, collective=collective, payload_bytes=payload, dtype="bf16",
                    topo_level_count=levels,
                ) == expected
        op_a2a = _make_collective_op(hw_a5, "alltoall", mode=mode)
        assert resolve_hccl_executor(op_a2a, hw_a5, route4_a5, collective="alltoall",
                                     payload_bytes=dcp_alltoall_3mib, dtype="bf16") == "ccu_sched"

    # A5 CCU_SCHED AllReduce caps input size at P² MiB for this mesh.
    sched_limit = len(route4_a5.ranks) ** 2 * 1024**2
    op_ar_sched = _make_collective_op(hw_a5, "allreduce", mode="CCU_SCHED")
    assert resolve_hccl_executor(op_ar_sched, hw_a5, route4_a5, collective="allreduce", payload_bytes=sched_limit, dtype="bf16") == "ccu_sched"
    assert resolve_hccl_executor(op_ar_sched, hw_a5, route4_a5, collective="allreduce", payload_bytes=sched_limit + 16, dtype="bf16") == "aicpu_sdma"
    assert resolve_hccl_executor(op_ar_sched, hw_a5, route4_a5, collective="allreduce", payload_bytes=sched_limit, dtype="bf16", ubx_clos_mesh_aligned=True) == "ccu_sched"
    assert resolve_hccl_executor(op_ar_sched, hw_a5, route4_a5, collective="allreduce", payload_bytes=sched_limit + 16, dtype="bf16", ubx_clos_mesh_aligned=True) == "aicpu_sdma"
    op_ar_ms_128 = _make_collective_op(hw_a5, "allreduce", mode="CCU_MS", ranks=tuple(range(128)), tier_name="d2d_superpod")
    assert resolve_hccl_executor(op_ar_ms_128, hw_a5, route128_a5, collective="allreduce", payload_bytes=CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES, dtype="bf16") == "ccu_ms"
    assert resolve_hccl_executor(op_ar_ms_128, hw_a5, route128_a5, collective="allreduce", payload_bytes=CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES + 16, dtype="bf16") == "aicpu_sdma"

    # A3 / A2 AIV bounds: AG/RS/AlltoAllV > 512 KiB/rank and non-rollback send/recv -> AICPU_TS;
    # AlltoAll uses ccl_buf * AIV_MAX_CCL_LOOP_NUM (3 MiB dcp_output_alltoall stays AIV).
    for sku in (_A3, _A2):
        hw = resolve_hardware_env(sku)
        route4 = resolve_fabric_route(hw, _group(hw, (0, 1, 2, 3)), local_die=0)
        route2 = resolve_fabric_route(hw, _group(hw, (0, 1)), local_die=0)
        op_ag = _make_collective_op(hw, "allgather", mode="AIV")
        assert resolve_hccl_executor(op_ag, hw, route4, collective="allgather", payload_bytes=AIV_NON_AR_MAX_PER_RANK_BYTES, dtype="bf16") == "aiv"
        assert resolve_hccl_executor(op_ag, hw, route4, collective="allgather", payload_bytes=AIV_NON_AR_MAX_PER_RANK_BYTES + 2, dtype="bf16") == "aicpu_sdma"
        for coll in ("reduce_scatter", "alltoallv"):
            op_c = _make_collective_op(hw, coll, mode="AIV")
            cap = AIV_NON_AR_MAX_PER_RANK_BYTES * 4
            assert resolve_hccl_executor(op_c, hw, route4, collective=coll, payload_bytes=cap, dtype="bf16") == "aiv"
            assert resolve_hccl_executor(op_c, hw, route4, collective=coll, payload_bytes=cap + 16, dtype="bf16") == "aicpu_sdma"
        op_a2a = _make_collective_op(hw, "alltoall", mode="AIV")
        ccl_buf = hw.runtime_env.value.effective_buffsize_bytes("tp") if hw.runtime_env.present else DEFAULT_HCCL_BUFFSIZE_BYTES
        a2a_aiv_cap = ccl_buf * AIV_MAX_CCL_LOOP_NUM
        assert resolve_hccl_executor(op_a2a, hw, route4, collective="alltoall", payload_bytes=dcp_alltoall_3mib, dtype="bf16") == "aiv"
        assert resolve_hccl_executor(op_a2a, hw, route4, collective="alltoall", payload_bytes=a2a_aiv_cap, dtype="bf16") == "aiv"
        assert resolve_hccl_executor(op_a2a, hw, route4, collective="alltoall", payload_bytes=a2a_aiv_cap + 16, dtype="bf16") == "aicpu_sdma"
        hw_ep_small = replace(
            hw,
            runtime_env=Slot.of(replace(hw.runtime_env.value, hccl_buffsize_ep_mib=Slot.of(1))),
        )
        op_a2a_ep = _make_collective_op(hw_ep_small, "alltoall", mode="AIV", comm_axis="ep")
        ep_a2a_cap = (1024 * 1024) * AIV_MAX_CCL_LOOP_NUM
        assert resolve_hccl_executor(op_a2a_ep, hw_ep_small, route4, collective="alltoall", payload_bytes=ep_a2a_cap, dtype="bf16") == "aiv"
        assert resolve_hccl_executor(op_a2a_ep, hw_ep_small, route4, collective="alltoall", payload_bytes=ep_a2a_cap + 16, dtype="bf16") == "aicpu_sdma"
        hw_no_rt = replace(hw, runtime_env=EMPTY_SLOT)
        default_a2a_cap = DEFAULT_HCCL_BUFFSIZE_BYTES * AIV_MAX_CCL_LOOP_NUM
        assert resolve_hccl_executor(op_a2a, hw_no_rt, route4, collective="alltoall", payload_bytes=default_a2a_cap, dtype="bf16") == "aiv"
        assert resolve_hccl_executor(op_a2a, hw_no_rt, route4, collective="alltoall", payload_bytes=default_a2a_cap + 16, dtype="bf16") == "aicpu_sdma"
        for p2p in ("send", "recv"):
            op_p2p = _make_collective_op(hw, p2p, mode="AIV", ranks=(0, 1))
            assert resolve_hccl_executor(op_p2p, hw, route2, collective=p2p, payload_bytes=4096, dtype="bf16") == "aicpu_sdma"
            assert resolve_hccl_executor(op_p2p, hw, route2, collective=p2p, payload_bytes=4096, dtype="bf16", pcie_mix_big_clos=True) == "aiv"

    # Effective mode resolution precedence: op ABI > runtime_env > SoC default.
    for sku, expected_default in ((_A5, "CCU_MS"), (_A3, "AI_CPU"), (_A2, "HOST")):
        hw = resolve_hardware_env(sku)
        op_no_mode = _make_collective_op(hw, "allreduce", mode=None)
        hw_no_rt = replace(hw, runtime_env=EMPTY_SLOT)
        assert resolve_effective_hccl_expansion_mode(op_no_mode, hw_no_rt) == expected_default
        assert resolve_effective_hccl_expansion_mode(_make_collective_op(hw, "allreduce", mode="HOST"), hw) == "HOST"


def test_aicpu_kernel_expansion_trigger_matrix_across_archs_modes_and_collectives() -> None:
    hw_a5 = resolve_hardware_env(_A5)
    hw_a3 = resolve_hardware_env(_A3)
    hw_a2 = resolve_hardware_env(_A2)

    # 1. A5 AI_CPU emits HcclLaunchAicpuKernel + substituted hcom_<op>_AicpuKernel across all 8 collectives.
    for coll, (_, _, _, expected_sub) in _COLLECTIVE_ABI.items():
        plan = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, coll, mode="AI_CPU"), hw_a5)
        assert (plan.substitute_primary_kernel, plan.companion_kernel) == (expected_sub, A5_AICPU_LAUNCH_COMPANION_KERNEL)

    # CCU_SCHED retains 1D mesh AG/RS while RoCE and PROD need AICPU_TS.
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "allreduce", mode="CCU_SCHED", payload_bytes=65_536), hw_a5).companion_kernel == ""
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "allgather", mode="CCU_SCHED", payload_bytes=128 * 1024), hw_a5).companion_kernel == ""
    large_ag_a5 = _make_collective_op(
        hw_a5, "allgather", mode="CCU_SCHED", payload_bytes=3 * 1_239_040,
        inputs=(PhysicalTensorLayout("in", (16, 38720), (16, 38720), "ND", DTypeCode.BF16, 1_239_040, 1_239_040),),
        outputs=(PhysicalTensorLayout("out", (16, 154880), (16, 154880), "ND", DTypeCode.BF16, 4_956_160, 4_956_160),),
    )
    plan_large_ag = resolve_aicpu_kernel_expansion(large_ag_a5, hw_a5)
    assert (plan_large_ag.executor, plan_large_ag.companion_kernel) == ("ccu_sched", "")
    plan_large_rs = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "reduce_scatter", mode="CCU_SCHED", payload_bytes=4 * 1024 * 1024), hw_a5)
    assert (plan_large_rs.executor, plan_large_rs.companion_kernel) == ("ccu_sched", "")
    plan_prod = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "allreduce", mode="CCU_MS", reduction_op_kind="prod"), hw_a5)
    assert (plan_prod.substitute_primary_kernel, plan_prod.companion_kernel) == ("hcom_allReduce_AicpuKernel", A5_AICPU_LAUNCH_COMPANION_KERNEL)
    plan_roce = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "allreduce", mode="CCU_MS", ranks=(0, 8), tier_name="d2d_inter_node"), hw_a5)
    assert (plan_roce.executor, plan_roce.substitute_primary_kernel, plan_roce.companion_kernel) == ("aicpu_rdma", "hcom_allReduce_AicpuKernel", A5_AICPU_LAUNCH_COMPANION_KERNEL)

    # 3. A3 AI_CPU preserves primary hcom_<op>_ and emits <op>AicpuKernel across all 8 collectives.
    for coll, expected_comp in _A3_COMPANIONS.items():
        plan = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, coll, mode="AI_CPU"), hw_a3)
        assert (plan.substitute_primary_kernel, plan.companion_kernel) == ("", expected_comp)

    # 4. A3 AIV: exact 512 KiB shard (2 MiB gathered across 4 ranks) stays AIV; >512 KiB shard & PP2 send/recv -> AICPU_TS.
    a3_ag_at_cap = _make_collective_op(hw_a3, "allgather", mode="AIV", payload_bytes=4 * AIV_NON_AR_MAX_PER_RANK_BYTES)
    assert resolve_aicpu_kernel_expansion(a3_ag_at_cap, hw_a3).companion_kernel == ""
    a3_ag_over_cap = _make_collective_op(hw_a3, "allgather", mode="AIV", payload_bytes=4 * (AIV_NON_AR_MAX_PER_RANK_BYTES + 2))
    plan_a3_big_ag = resolve_aicpu_kernel_expansion(a3_ag_over_cap, hw_a3)
    assert (plan_a3_big_ag.substitute_primary_kernel, plan_a3_big_ag.companion_kernel) == ("", "allgatherAicpuKernel")
    a3_ag_layout_at_cap = _make_collective_op(
        hw_a3, "allgather", mode="AIV", payload_bytes=AIV_NON_AR_MAX_PER_RANK_BYTES,
        inputs=(PhysicalTensorLayout("in", (256, 1024), (256, 1024), "ND", DTypeCode.BF16, AIV_NON_AR_MAX_PER_RANK_BYTES, AIV_NON_AR_MAX_PER_RANK_BYTES),),
        outputs=(PhysicalTensorLayout("out", (1024, 1024), (1024, 1024), "ND", DTypeCode.BF16, 4 * AIV_NON_AR_MAX_PER_RANK_BYTES, 4 * AIV_NON_AR_MAX_PER_RANK_BYTES),),
    )
    assert resolve_aicpu_kernel_expansion(a3_ag_layout_at_cap, hw_a3).companion_kernel == ""
    pp_send_a3 = _make_collective_op(hw_a3, "send", mode="AIV", ranks=(0, 1), family="pp_p2p", comm_axis="pp", spec_collective_override="direct_peer")
    assert resolve_aicpu_kernel_expansion(pp_send_a3, hw_a3).companion_kernel == "sendAicpuKernel"
    pp_recv_a5 = _make_collective_op(hw_a5, "recv", mode="CCU_SCHED", ranks=(0, 1), family="pp_p2p", comm_axis="pp", spec_collective_override="direct_peer")
    plan_pp_recv_a5 = resolve_aicpu_kernel_expansion(pp_recv_a5, hw_a5)
    assert (plan_pp_recv_a5.substitute_primary_kernel, plan_pp_recv_a5.companion_kernel) == ("hcom_receive_AicpuKernel", A5_AICPU_LAUNCH_COMPANION_KERNEL)

    # 4b. 3 MiB AlltoAll stays on AIV (A3) / CCU_SCHED (A5) with zero AICPU companion;
    #     genuine AIV overflow above ccl_buf * AIV_MAX_CCL_LOOP_NUM still emits alltoallAicpuKernel.
    dcp_3mib = 3 * 1024 * 1024
    plan_a3_a2a_3mib = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, "alltoall", mode="AIV", payload_bytes=dcp_3mib), hw_a3)
    assert (plan_a3_a2a_3mib.executor, plan_a3_a2a_3mib.substitute_primary_kernel, plan_a3_a2a_3mib.companion_kernel) == ("aiv", "", "")
    a3_a2a_cap = hw_a3.runtime_env.value.effective_buffsize_bytes("tp") * AIV_MAX_CCL_LOOP_NUM
    plan_a3_a2a_over = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, "alltoall", mode="AIV", payload_bytes=a3_a2a_cap + 16), hw_a3)
    assert (plan_a3_a2a_over.executor, plan_a3_a2a_over.substitute_primary_kernel, plan_a3_a2a_over.companion_kernel) == ("aicpu_sdma", "", "alltoallAicpuKernel")
    for mode_a5 in ("CCU_MS", "CCU_SCHED"):
        plan_a5_a2a_3mib = resolve_aicpu_kernel_expansion(_make_collective_op(hw_a5, "alltoall", mode=mode_a5, payload_bytes=dcp_3mib), hw_a5)
        assert (plan_a5_a2a_3mib.executor, plan_a5_a2a_3mib.substitute_primary_kernel, plan_a5_a2a_3mib.companion_kernel) == ("ccu_sched", "", "")

    # 5. HOST / HOST_TS / SDMA / A2+AI_CPU+allreduce / non-HCCL / direct_peer / single-rank NEVER emit companions.
    for hw in (hw_a5, hw_a3, hw_a2):
        for mode in ("HOST", "HOST_TS", "SDMA"):
            assert resolve_aicpu_kernel_expansion(_make_collective_op(hw, "allreduce", mode=mode), hw).companion_kernel == ""
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a2, "allreduce", mode="AI_CPU"), hw_a2).companion_kernel == ""
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a2, "allgather", mode="AI_CPU"), hw_a2).companion_kernel == "allgatherAicpuKernel"
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, "allreduce", mode="AI_CPU", launch_path="aclnn"), hw_a3).companion_kernel == ""
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, "allreduce", mode="AI_CPU", ranks=(0,)), hw_a3).companion_kernel == ""
    assert resolve_aicpu_kernel_expansion(_make_collective_op(hw_a3, "send", mode="AI_CPU", spec_collective_override="direct_peer", comm_axis="tp"), hw_a3).companion_kernel == ""


@pytest.mark.parametrize("sku", (_A3, _A5))
@pytest.mark.parametrize("capture_mode", ("eager", "aclgraph_piecewise", "aclgraph_full"))
@pytest.mark.parametrize(
    "collective",
    ("allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "send", "recv", "broadcast"),
)
def test_zero_double_charging_and_exact_aicpu_ms_conservation_equivalence(
    sku: str,
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"],
    collective: WireCollectiveKind,
) -> None:
    hw = resolve_hardware_env(sku)
    floor_ms = hw.primitive_band("P17_aicpu_metadata_launch", "aicpu_base_ns").value / 1e6
    op = _make_collective_op(hw, collective, mode="AI_CPU", capture_mode=capture_mode, payload_bytes=262_144)

    leaf = CollectiveLeaf()
    solo_prog = leaf.build_program(op, hw)
    emitted = tuple(kernel_companions(op, hw, uses_1d_text_rope=True))
    assert len(emitted) == 2
    companion, primary = emitted

    assert companion.family == "aicpu_comm"
    assert isinstance(companion.spec, AicpuCommKernelSpec)
    assert companion.spec.transfers == ()
    assert companion.source_logical_ids == ()
    assert companion_parent_id(companion) == op.occurrence_key[-1]
    assert isinstance(primary.spec, CollectiveKernelSpec)
    assert primary.spec.aicpu_launch_externalized is True
    assert companion.occurrence_key[-1] in primary.control_deps

    if hw.soc_arch == "A5":
        assert companion.abi_binding.device_kernel_expansion == (A5_AICPU_LAUNCH_COMPANION_KERNEL,)
        assert primary.abi_binding.device_kernel_expansion == (_COLLECTIVE_ABI[collective][3],)
    else:
        assert companion.abi_binding.device_kernel_expansion == (_A3_COMPANIONS[collective],)
        assert primary.abi_binding.device_kernel_expansion == (_COLLECTIVE_ABI[collective][2],)

    comp_prog = leaf.build_program(companion, hw)
    prim_prog = leaf.build_program(primary, hw)

    # Zero double-charging on primary; exact aicpu_ms conservation on companion.
    assert prim_prog.total_work.aicpu_ms == 0.0
    assert all(stage.stage_id not in ("aicpu_launch", "aicpu_p2p_launch") for stage in prim_prog.stages)
    assert comp_prog.total_work.aicpu_ms == pytest.approx(solo_prog.total_work.aicpu_ms)
    assert comp_prog.total_work.hccl_bytes == 0.0
    assert prim_prog.total_work.hccl_bytes == solo_prog.total_work.hccl_bytes
    assert prim_prog.lineage.theoretical_bound.link_floor_us == pytest.approx(solo_prog.lineage.theoretical_bound.link_floor_us)

    # Captured uses floor only; eager & piecewise add positive unfold event overhead.
    if capture_mode == "aclgraph_full":
        assert comp_prog.total_work.aicpu_ms == pytest.approx(floor_ms)
    else:
        assert comp_prog.total_work.aicpu_ms > floor_ms
        assert compute_aicpu_launch_ms(floor_ms, True, 4, 6, 1, 1.0) == pytest.approx(floor_ms)
        assert compute_aicpu_launch_ms(floor_ms, False, 4, 6, 1, 1.0) == pytest.approx(floor_ms + 0.011)


def test_e2e_compiled_plans_a5_and_a3_companions_evaluator_floor_and_projection() -> None:
    # 1. A5 TP4 EP4 CCU_SCHED: small decode AllReduce stays on CCU with zero companion;
    #    large prefill AllReduce (> P^2 MiB = 16 MiB) substitutes primary to hcom_allReduce_AicpuKernel
    #    + emits HcclLaunchAicpuKernel companion, and projection strips the companion.
    a5_spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku=_A5, num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4, sp=False),
        env=RuntimeEnv(hccl_op_expansion_mode="CCU_SCHED"),
        opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    a5_scen = resolve_scenario(a5_spec, enforce_production_admission=False)
    comp_a5_small = compile_logical_step(resolve_step(a5_scen, DecodeRequest(bs=16, ctx=512)))
    plan_a5_small = comp_a5_small.physical_plan
    assert plan_a5_small.verify_work_conservation().value.is_clean is True
    r0_a5_small = {op.occurrence_key[-1]: op for op in dict(plan_a5_small.kernels_by_rank)[0]}
    assert "s0.l0.attn_allreduce.aicpu_comm" not in r0_a5_small
    assert r0_a5_small["s0.l0.attn_allreduce"].abi_binding.device_kernel_expansion == ("hcom_allReduce_",)
    assert isinstance(r0_a5_small["s0.l0.attn_allreduce"].spec, CollectiveKernelSpec)
    assert not r0_a5_small["s0.l0.attn_allreduce"].spec.aicpu_launch_externalized
    graph_a5_small = comp_a5_small.build_result
    spine_a5_small = CanonicalOriginSpine(
        graph_a5_small.deployment, primitive_table=Slot.of(deployment_primitives(graph_a5_small.step.scenario)), resource_fusion=False,
    )
    receipt_a5_small = spine_a5_small.evaluate(plan_a5_small, "model")
    assert all(row.occurrence_key[-1] != "s0.l0.attn_allreduce.aicpu_comm" for row in receipt_a5_small.kernels)
    proj_a5_small = project_expected_step_plan(receipt_a5_small, plan_a5_small, rank=0, scope="model")
    assert next(k for k in proj_a5_small.kernels if k.occurrence_key[-1] == "s0.l0.attn_allreduce").device_kernel_expansion == ("hcom_allReduce_",)

    comp_a5_large = compile_logical_step(resolve_step(a5_scen, PrefillRequest(bs=1, prompt_len=2048)))
    plan_a5_large = comp_a5_large.physical_plan
    assert plan_a5_large.verify_work_conservation().value.is_clean is True
    r0_a5_large = {op.occurrence_key[-1]: op for op in dict(plan_a5_large.kernels_by_rank)[0]}
    assert r0_a5_large["s0.l0.attn_allreduce.aicpu_comm"].abi_binding.device_kernel_expansion == (A5_AICPU_LAUNCH_COMPANION_KERNEL,)
    assert r0_a5_large["s0.l0.attn_allreduce"].abi_binding.device_kernel_expansion == ("hcom_allReduce_AicpuKernel",)
    assert isinstance(r0_a5_large["s0.l0.attn_allreduce"].spec, CollectiveKernelSpec)
    assert r0_a5_large["s0.l0.attn_allreduce"].spec.payload_bytes > 4 * 4 * 1024 * 1024
    assert r0_a5_large["s0.l0.attn_allreduce"].spec.aicpu_launch_externalized is True
    graph_a5_large = comp_a5_large.build_result
    spine_a5_large = CanonicalOriginSpine(
        graph_a5_large.deployment, primitive_table=Slot.of(deployment_primitives(graph_a5_large.step.scenario)), resource_fusion=False,
    )
    receipt_a5_large = spine_a5_large.evaluate(plan_a5_large, "model")
    assert next(row for row in receipt_a5_large.kernels if row.occurrence_key == (0, 0, 0, "s0.l0.attn_allreduce.aicpu_comm")).duration_us > 0.0
    proj_a5_large = project_expected_step_plan(receipt_a5_large, plan_a5_large, rank=0, scope="model")
    assert all(k.occurrence_key[-1] != "s0.l0.attn_allreduce.aicpu_comm" for k in proj_a5_large.kernels)
    assert next(k for k in proj_a5_large.kernels if k.occurrence_key[-1] == "s0.l0.attn_allreduce").device_kernel_expansion == ("hcom_allReduce_AicpuKernel",)

    # 2. A3 TP4 EP4: AI_CPU emits allreduceAicpuKernel while preserving hcom_allReduce_;
    #    AIV keeps small AllReduce with zero companion; projection strips companion.
    a3_aicpu_spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku=_A3, num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4, sp=False),
        env=RuntimeEnv(hccl_op_expansion_mode="AI_CPU"),
        opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    comp_a3_aicpu = compile_logical_step(
        resolve_step(resolve_scenario(a3_aicpu_spec, enforce_production_admission=False), DecodeRequest(bs=16, ctx=512)),
    )
    plan_a3 = comp_a3_aicpu.physical_plan
    assert plan_a3.verify_work_conservation().value.is_clean is True
    r0_a3 = {op.occurrence_key[-1]: op for op in dict(plan_a3.kernels_by_rank)[0]}
    assert r0_a3["s0.l0.attn_allreduce.aicpu_comm"].abi_binding.device_kernel_expansion == ("allreduceAicpuKernel",)
    assert r0_a3["s0.l0.attn_allreduce"].abi_binding.device_kernel_expansion == ("hcom_allReduce_",)
    graph_a3 = comp_a3_aicpu.build_result
    spine_a3 = CanonicalOriginSpine(
        graph_a3.deployment, primitive_table=Slot.of(deployment_primitives(graph_a3.step.scenario)), resource_fusion=False,
    )
    receipt_a3 = spine_a3.evaluate(plan_a3, "model")
    assert next(row for row in receipt_a3.kernels if row.occurrence_key == (0, 0, 0, "s0.l0.attn_allreduce.aicpu_comm")).duration_us > 0.0
    projected_a3 = project_expected_step_plan(receipt_a3, plan_a3, rank=0, scope="model")
    assert all(k.occurrence_key[-1] != "s0.l0.attn_allreduce.aicpu_comm" for k in projected_a3.kernels)

    a3_aiv_spec = replace(a3_aicpu_spec, env=RuntimeEnv(hccl_op_expansion_mode="AIV"))
    comp_a3_aiv = compile_logical_step(
        resolve_step(resolve_scenario(a3_aiv_spec, enforce_production_admission=False), DecodeRequest(bs=16, ctx=512)),
    )
    r0_a3_aiv = {op.occurrence_key[-1]: op for op in dict(comp_a3_aiv.physical_plan.kernels_by_rank)[0]}
    assert "s0.l0.attn_allreduce.aicpu_comm" not in r0_a3_aiv

    _assert_pp_companion_projection()
    _assert_dcp_device_expansion()


def _assert_pp_companion_projection() -> None:
    # 3. A3 & A5 PP2: s0_to_s1.pp_send_mb0_s0_to_s1 triggers sendAicpuKernel (A3) and HcclLaunchAicpuKernel + hcom_send_AicpuKernel (A5).
    pp_op_id = "s0_to_s1.pp_send_mb0_s0_to_s1"
    for sku, exp_comp, exp_prim in (
        (_A3, "sendAicpuKernel", "hcom_send_"),
        (_A5, A5_AICPU_LAUNCH_COMPANION_KERNEL, "hcom_send_AicpuKernel"),
    ):
        pp_spec = SimulationSpec(
            model="qwen3-8b",
            hardware=HardwareTarget(sku=sku, num_devices=2),
            parallel=ParallelSpec(pp=2, tp=1),
            opt=OptimizationSpec(quant="bf16"),
            expert=ExpertOverrides(layers=2),
            admission_tier="structural_probe",
        )
        pp_comp = compile_logical_step(
            resolve_step(resolve_scenario(pp_spec, enforce_production_admission=False), DecodeRequest(bs=4, ctx=128)),
        )
        pp_plan = pp_comp.physical_plan
        assert pp_plan.verify_work_conservation().value.is_clean is True
        r0 = {op.occurrence_key[-1]: op for op in dict(pp_plan.kernels_by_rank)[0]}
        assert r0[f"{pp_op_id}.aicpu_comm"].abi_binding.device_kernel_expansion == (exp_comp,)
        assert r0[pp_op_id].abi_binding.device_kernel_expansion == (exp_prim,)
        pp_graph = pp_comp.build_result
        pp_spine = CanonicalOriginSpine(
            pp_graph.deployment, primitive_table=Slot.of(deployment_primitives(pp_graph.step.scenario)), resource_fusion=False,
        )
        pp_receipt = pp_spine.evaluate(pp_plan, "model")
        assert pp_receipt.summary.step_span_ns > 0
        pp_projected = project_expected_step_plan(pp_receipt, pp_plan, rank=0, scope="model")
        assert all(k.occurrence_key[-1] != f"{pp_op_id}.aicpu_comm" for k in pp_projected.kernels)


def _assert_dcp_device_expansion() -> None:
    # 4. A3 (AIV) & A5 (CCU_MS / CCU_SCHED) DeepSeek-V3.2 DCP4 BS24: ~3 MiB dcp_output_alltoall stays
    #    on AIV / CCU with primary hcom_alltoall_ and zero phantom AICPU companion.
    dcp_leaf = CollectiveLeaf()
    dcp_payload_bytes = 24 * 128 * 512 * 2  # BS=24 * 128 heads * 512 kv_lora_rank * bf16 = 3 MiB
    dcp_cases: tuple[tuple[str, HcclOpExpansionMode, str], ...] = (
        (_A3, "AIV", "aiv"),
        (_A5, "CCU_MS", "ccu_sched"),
        (_A5, "CCU_SCHED", "ccu_sched"),
    )
    for sku, mode_override, expected_exec in dcp_cases:
        dcp_spec = SimulationSpec(
            model="deepseek-v3.2",
            hardware=HardwareTarget(sku=sku, num_devices=4),
            parallel=ParallelSpec(tp=4, dcp=4),
            env=RuntimeEnv(
                stack="vllm_ascend",
                hccl_op_expansion_mode=mode_override if mode_override != "CCU_MS" else UNSET,
            ),
            opt=OptimizationSpec(quant="bf16"),
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        )
        dcp_step = resolve_step(
            resolve_scenario(dcp_spec, enforce_production_admission=False),
            DecodeRequest(bs=24, ctx=4096),
        )
        spmd = plan_spmd_sharding(dcp_step)
        assert spmd.cp_plan.dcp_active is True
        assert spmd.cp_plan.output_exchange_kind == "alltoall"
        dcp_hw = resolve_hardware_env(sku)
        dcp_hw = replace(
            dcp_hw,
            runtime_env=Slot.of(replace(dcp_hw.runtime_env.value, hccl_op_expansion_mode=mode_override)),
        )
        a2a_op = _make_collective_op(dcp_hw, "alltoall", mode=mode_override, ranks=(0, 1, 2, 3), payload_bytes=dcp_payload_bytes)
        assert tuple(kernel_companions(a2a_op, dcp_hw, uses_1d_text_rope=True)) == (a2a_op,)
        a2a_exp = resolve_aicpu_kernel_expansion(a2a_op, dcp_hw)
        assert (a2a_exp.executor, a2a_exp.substitute_primary_kernel, a2a_exp.companion_kernel) == (expected_exec, "", "")
        a2a_prog = dcp_leaf.build_program(a2a_op, dcp_hw)
        assert a2a_prog.total_work.aicpu_ms == 0.0
        assert all(stage.stage_id != "aicpu_launch" for stage in a2a_prog.stages)


def test_b1_allgather_shard_not_wire_inflated_in_tp_mc2_and_moe_transport() -> None:
    # 8-rank 128 KiB per-rank shard -> 1 MiB total (<= 2 MiB CCU cap, 128 KiB <= 512 KiB AIV cap).
    # Passing (R - 1) * shard = 896 KiB would falsely inflate total to 7 MiB and trigger aicpu_sdma.
    ranks8 = tuple(range(8))
    modes: tuple[tuple[str, HcclOpExpansionMode], ...] = ((_A5, "CCU_SCHED"), (_A3, "AIV"))
    for sku, mode in modes:
        hw = resolve_hardware_env(sku)
        group = _group(hw, ranks8)

        # 1. tp_mc2 AllGatherMatmulV2: x1=(16, 4096) bf16 -> 128 KiB shard, y=(128, 1024).
        x1_shape, x2_shape, y_shape = (16, 4096), (4096, 1024), (128, 1024)
        tp_spec = MoeDispatchKernelSpec(
            variant="mc2_all_gather_matmul", stage="mc2_gemm", tokens=x1_shape[0], hidden_size=y_shape[1],
            dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
            internal_chunks=2, independent_buffers=True,
        )
        tp_abi = ResolvedAbiCapability(
            "mc2_all_gather_matmul", cann_symbols.AllGatherMatmulV2, True, EMPTY_SLOT, "aclnn", "caller",
            EMPTY_SLOT, hccl_expansion_mode=Slot.of(mode),
        )
        tp_op = PhysicalKernelOp(
            (0, 0, 0, "agm_8p"), ("agm_8p",), "mc2_protocol", tp_abi, (), (), tp_spec, 0,
            Slot.of(group), 0, "eager", (), (),
            input_ports=(
                TensorPortContract("x1", "ND", DTypeCode.BF16, x1_shape, x1_shape, 2 * prod(x1_shape), 2 * prod(x1_shape)),
                TensorPortContract("x2", "ND", DTypeCode.BF16, x2_shape, x2_shape, 2 * prod(x2_shape), 2 * prod(x2_shape)),
            ),
            output_ports=(
                TensorPortContract("y", "ND", DTypeCode.BF16, y_shape, y_shape, 2 * prod(y_shape), 2 * prod(y_shape)),
            ),
            capture_eligibility=Slot.of(CaptureEligibility(False, "eager", "device_kernel")),
        )
        tp_prog = MC2_LEAF_DESCRIPTOR.kernel.build_program(tp_op, hw)
        assert tp_prog.total_work.aicpu_ms == 0.0
        assert all(stage.stage_id != "aicpu_launch" for stage in tp_prog.stages)

        # 2. moe_transport moe_allgather_dispatch: tokens=16, hidden=4096 bf16 -> 128 KiB per-rank shard.
        ag_spec = MoeDispatchKernelSpec(
            variant="moe_allgather_dispatch", stage="dispatch", tokens=16, hidden_size=4096,
            dtype=DTypeCode.BF16, dispatch_dtype=DTypeCode.BF16, combine_dtype=DTypeCode.BF16,
        )
        ag_abi = ResolvedAbiCapability(
            "moe_transport_allgather", "HcclAllGather", True, EMPTY_SLOT, "hccl", "caller",
            EMPTY_SLOT, hccl_expansion_mode=Slot.of(mode),
        )
        ag_op = PhysicalKernelOp(
            (0, 0, 0, "moe_ag_8p"), ("moe_ag_8p",), "moe_transport", ag_abi, (), (), ag_spec, 0,
            Slot.of(group), 0, "eager", (), (),
        )
        ag_prog = MoeTransportLeaf().build_program(ag_op, hw)
        assert all("aicpu" not in stage.stage_id for stage in ag_prog.stages)
        if mode == "CCU_SCHED":
            assert any("ccu_postsync" in stage.stage_id for stage in ag_prog.stages)
        else:
            assert any(stage.stage_id == "moe_allgather_dispatch_ready" for stage in ag_prog.stages)
            assert all("wire_startup" not in stage.stage_id for stage in ag_prog.stages)

        # 3. moe_transport expert_counts_allgather: 32768 experts * 4 B = 128 KiB shard (1 MiB total on 8P).
        routing = RoutingRealizationContract(
            "c3a", "balanced", 8, 32_768, 32_768, 0, 1, 1, 1, 1, (1,) + (0,) * 4095, 1, 1.0, 1, 1.0,
            ordered_routes=(TokenRouteWitness(0, 0, 0, 1, 0, 0),),
        )
        a2av_spec = MoeDispatchKernelSpec(
            variant="moe_alltoallv", stage="dispatch", tokens=1, hidden_size=128,
            routing=Slot.of(routing),
        )
        a2av_abi = ResolvedAbiCapability(
            "moe_transport_alltoallv", "HcclAlltoAllV", True, EMPTY_SLOT, "hccl", "caller",
            EMPTY_SLOT, hccl_expansion_mode=Slot.of(mode),
        )
        a2av_op = PhysicalKernelOp(
            (0, 0, 0, "moe_a2av_counts"), ("moe_a2av_counts",), "moe_transport", a2av_abi, (), (), a2av_spec, 0,
            Slot.of(group), 0, "eager", (), (),
        )
        a2av_prog = MoeTransportLeaf().build_program(a2av_op, hw)
        hist_stages = [s for s in a2av_prog.stages if s.stage_id.startswith("expert_counts_allgather")]
        assert hist_stages and all("aicpu" not in s.stage_id for s in hist_stages)


def test_b2_companion_no_comm_fabric_offload_and_single_wait_event_edge() -> None:
    hw = resolve_hardware_env(_A5)
    wait_ev = StreamWaitHandle("ev_prod", 1, "comm_hccl_tp_sp")
    sig_ev = StreamEventHandle("ev_comm", "op_allreduce", 1, "comm_hccl_tp_sp")
    overlap = StreamOverlapContract(1, "comm_hccl_tp_sp", wait_events=(wait_ev,), signal_events=(sig_ev,))

    base_op = _make_collective_op(hw, "allreduce", mode="AI_CPU", capture_mode="eager", ranks=(0, 1))
    op = replace(
        base_op,
        abi_binding=replace(base_op.abi_binding, l1_backend=L1BackendKind.COMM_FABRIC_OFFLOAD),
        stream_id=1,
        data_deps=("prod_op",),
        control_deps=(),
        stream_overlap=Slot.of(overlap),
    )
    companion, primary = tuple(kernel_companions(op, hw, uses_1d_text_rope=True))

    # 1. Zero COMM_FABRIC_OFFLOAD double-charging on zero-transfer schedule companion.
    assert companion.abi_binding.l1_backend == L1BackendKind.CANN_ACLNN
    assert _l1_backend_overheads(companion, hw.dispatch_envelope) == (0.0, 0.0, 0.0)
    forced_offload = replace(companion, abi_binding=replace(companion.abi_binding, l1_backend=L1BackendKind.COMM_FABRIC_OFFLOAD))
    assert _l1_backend_overheads(forced_offload, hw.dispatch_envelope) == (0.0, 0.0, 0.0)
    _, primary_launch_ms, primary_sync_ms = _l1_backend_overheads(primary, hw.dispatch_envelope)
    assert primary_launch_ms > 0.0 and primary_sync_ms > 0.0

    # 2. wait_events move exclusively onto companion; signal_events remain exclusively on primary.
    assert companion.stream_overlap.value.wait_events == (wait_ev,)
    assert companion.stream_overlap.value.signal_events == ()
    assert primary.stream_overlap.value.wait_events == ()
    assert primary.stream_overlap.value.signal_events == (sig_ev,)

    # 3. End-to-end real multi-stream DeepSeek-V3.2 eager AI_CPU plan:
    #    all companions use CANN_ACLNN (never COMM_FABRIC_OFFLOAD) and signal_events stay exclusively
    #    on the primary collective (zero duplicate StepStreamSyncEdge emitted from the companion).
    ds_spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku=_A3, num_devices=2),
        parallel=ParallelSpec(tp=2, ep=2, sp=False),
        env=RuntimeEnv(hccl_op_expansion_mode="AI_CPU"),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager", multistream_shared_expert=True),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    ds_comp = compile_logical_step(
        resolve_step(resolve_scenario(ds_spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=128)),
    )
    ds_plan = ds_comp.physical_plan
    assert ds_plan.verify_work_conservation().value.is_clean is True
    ds_graph = ds_comp.build_result
    ds_spine = CanonicalOriginSpine(
        ds_graph.deployment, primitive_table=Slot.of(deployment_primitives(ds_graph.step.scenario)), resource_fusion=False,
    )
    ds_receipt = ds_spine.evaluate(ds_plan, "model")
    r0 = {kernel.occurrence_key[-1]: kernel for kernel in dict(ds_plan.kernels_by_rank)[0]}
    companions = [kernel for kernel in r0.values() if kernel.occurrence_key[-1].endswith(".aicpu_comm")]
    assert len(companions) == 11
    assert all(kernel.abi_binding.l1_backend == L1BackendKind.CANN_ACLNN for kernel in companions)
    shared_comp = r0["s0.l3.shared.allreduce.aicpu_comm"]
    shared_prim = r0["s0.l3.shared.allreduce"]
    assert not (shared_comp.stream_overlap.present and shared_comp.stream_overlap.value.signal_events)
    assert shared_prim.stream_overlap.present and len(shared_prim.stream_overlap.value.signal_events) == 1
    comp_src_edges = [edge for edge in ds_receipt.stream_sync_edges if edge.src_occurrence_key[-1] == shared_comp.occurrence_key[-1]]
    prim_src_edges = [edge for edge in ds_receipt.stream_sync_edges if edge.src_occurrence_key[-1] == shared_prim.occurrence_key[-1]]
    assert comp_src_edges == []
    assert len(prim_src_edges) == 1
    assert prim_src_edges[0].dst_occurrence_key[-1] == "s0.l3.join"


def test_b3_alltoallv_matrix_precedence_cross_rank_and_diagonal_only() -> None:
    # 1. Ragged alltoallv: rank 0 (payload=1.5 MiB) and rank 1 (payload=100 KiB) share the same
    #    matrix ((0, 1.5 MiB), (100 KiB, 0)) -> BOTH ranks resolve identical max-row bound (> 1 MiB AIV cap).
    ragged_matrix = ((0.0, 1_500_000.0), (100_000.0, 0.0))
    hw_a3 = resolve_hardware_env(_A3)
    base_r0 = _make_collective_op(
        hw_a3, "alltoallv", mode="AIV", ranks=(0, 1), payload_bytes=1_500_000,
        payload_matrix_bytes=ragged_matrix,
    )
    assert isinstance(base_r0.spec, CollectiveKernelSpec)
    base_r1 = replace(
        base_r0,
        occurrence_key=(0, 0, 1, "op_alltoallv"),
        spec=replace(base_r0.spec, payload_bytes=100_000),
    )
    plan_r0 = resolve_aicpu_kernel_expansion(base_r0, hw_a3)
    plan_r1 = resolve_aicpu_kernel_expansion(base_r1, hw_a3)
    assert plan_r0.executor == plan_r1.executor == "aicpu_sdma"
    assert plan_r0.companion_kernel == plan_r1.companion_kernel == "alltoallvAicpuKernel"
    leaf = CollectiveLeaf()
    prog_r0 = leaf.build_program(base_r0, hw_a3)
    prog_r1 = leaf.build_program(base_r1, hw_a3)
    assert any(s.stage_id == "aicpu_launch" for s in prog_r0.stages)
    assert any(s.stage_id == "aicpu_launch" for s in prog_r1.stages)

    # 2. Diagonal-only matrix (zero off-diagonal wire traffic) must NOT emit a phantom companion.
    diag_matrix = ((4096.0, 0.0), (0.0, 4096.0))
    for sku in (_A3, _A5):
        hw = resolve_hardware_env(sku)
        diag_op = _make_collective_op(
            hw, "alltoallv", mode="AI_CPU", ranks=(0, 1), payload_bytes=4096,
            payload_matrix_bytes=diag_matrix,
        )
        diag_plan = resolve_aicpu_kernel_expansion(diag_op, hw)
        assert (diag_plan.substitute_primary_kernel, diag_plan.companion_kernel) == ("", "")
        assert tuple(kernel_companions(diag_op, hw, uses_1d_text_rope=True)) == (diag_op,)
        assert leaf.build_program(diag_op, hw).total_work.aicpu_ms == 0.0

        # With remote_signal_enabled=True, wire round exists -> companion IS emitted.
        assert isinstance(diag_op.spec, CollectiveKernelSpec)
        sig_op = replace(diag_op, spec=replace(diag_op.spec, remote_signal_enabled=True))
        sig_plan = resolve_aicpu_kernel_expansion(sig_op, hw)
        assert sig_plan.companion_kernel != ""


def _arrival_delays(program: LeafExecutionProgram) -> tuple[float, ...]:
    wire = [stage for stage in program.stages if stage.stage_role is StageRole.WIRE_EXCHANGE]
    arrival = [stage for stage in program.stages if stage.stage_role is StageRole.PEER_ARRIVAL]
    assert len(wire) == len(arrival) > 0
    edges = {(edge.src_stage, edge.dst_stage) for edge in program.sync_edges}
    for transfer, received in zip(wire, arrival, strict=True):
        assert transfer.latency_ms == 0
        assert (transfer.stage_id, received.stage_id) in edges
        assert all(dst == received.stage_id for src, dst in edges if src == transfer.stage_id)
        assert received.latency_ms > 0
        assert not received.deliveries and not received.work.extended
    return tuple(stage.latency_ms * 1000 for stage in arrival)


@pytest.mark.parametrize("ranks", [(0, 1, 2, 3), (0, 2, 1, 3), tuple(range(8)), (0, 2, 4, 6)])
def test_a3_recursive_doubling_routes_each_xor_peer(ranks: tuple[int, ...]) -> None:
    hw = resolve_hardware_env(_A3)
    op = _make_collective_op(hw, "allreduce", mode="AI_CPU", ranks=ranks)
    assert isinstance(op.spec, CollectiveKernelSpec)
    program = CollectiveLeaf().build_program(op, hw)
    wire = [stage for stage in program.stages if stage.stage_role is StageRole.WIRE_EXCHANGE]
    assert len(wire) == len(ranks).bit_length() - 1
    assert program.total_work.hccl_bytes == op.spec.payload_bytes * len(wire)
    package = hw.fabric.value.dies_per_package
    expected = []
    for step, exchange in enumerate(wire):
        peer = ranks[1 << step]
        local = ranks[0] // package == peer // package
        tier = "d2d_intra_package" if local else "d2d_intra_node"
        ports = {t.fabric.value.port.resource_kind for t in exchange.work.extended if t.fabric.present}
        assert ports == {"sio_link" if local else "hccs_port"}
        expected.append(resolve_fabric_route(hw, _group(hw, ranks, tier), local_die=ranks[0]).physical_hop_us)
    assert _arrival_delays(program) == pytest.approx(expected)


@pytest.mark.parametrize("ranks", [(0, 1, 2, 3), (0, 2, 1, 3), (0, 2, 4, 6)])
def test_explicit_halving_doubling_reverses_physical_hops(ranks: tuple[int, ...]) -> None:
    hw = resolve_hardware_env(_A3)
    op = _make_collective_op(hw, "allreduce", mode="AI_CPU", ranks=ranks)
    assert isinstance(op.spec, CollectiveKernelSpec)
    program = CollectiveLeaf().build_program(replace(op, spec=replace(op.spec, algorithm="hd")), hw)
    package = hw.fabric.value.dies_per_package
    expected = []
    for index in (2, 1, 1, 2):
        tier = "d2d_intra_package" if ranks[index] // package == ranks[0] // package else "d2d_intra_node"
        expected.append(resolve_fabric_route(hw, _group(hw, ranks, tier), local_die=ranks[0]).physical_hop_us)
    assert _arrival_delays(program) == pytest.approx(expected)
    assert program.total_work.hccl_bytes == 2 * (len(ranks) - 1) * op.spec.payload_bytes // len(ranks)


@pytest.mark.parametrize("count", [4, 8])
@pytest.mark.parametrize("algorithm", ["ring", "fullmesh"])
def test_hccl_allreduce_traffic_and_causal_rounds(count: int, algorithm: Literal["ring", "fullmesh"]) -> None:
    hw = resolve_hardware_env(_A5)
    payload = 1024 * 1024
    op = _make_collective_op(hw, "allreduce", mode="AI_CPU", ranks=tuple(range(count)), payload_bytes=payload)
    assert isinstance(op.spec, CollectiveKernelSpec)
    program = CollectiveLeaf().build_program(replace(op, spec=replace(op.spec, algorithm=algorithm)), hw)
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=0)
    steps = 2 * (count - 1) if algorithm == CollectiveAlgorithm.RING.value else 2
    assert program.total_work.hccl_bytes == 2 * (count - 1) * payload // count
    assert _arrival_delays(program) == pytest.approx([route.physical_hop_us] * steps)
    assert sum(s.stage_role is StageRole.WIRE_STARTUP for s in program.stages) == 1
    assert sum(s.stage_role is StageRole.WIRE_LAUNCH for s in program.stages) == 1


@pytest.mark.parametrize("collective", ["send", "recv"])
def test_pp_slices_wait_for_last_byte_before_reusing_the_slot(collective: Literal["send", "recv"]) -> None:
    hw = resolve_hardware_env(_A5)
    op = _make_collective_op(hw, collective, mode="AI_CPU", ranks=(0, 1), comm_axis="pp")
    assert isinstance(op.spec, CollectiveKernelSpec)
    spec = replace(op.spec, chunk_bytes=op.spec.payload_bytes // 2)
    program = CollectiveLeaf().build_program(replace(op, spec=spec), hw)
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=0)
    assert _arrival_delays(program) == pytest.approx([route.physical_hop_us] * 2)
    assert program.total_work.hccl_bytes == spec.payload_bytes
    counter = "hccl_tx_bytes" if collective == ObservedOp.SEND.value else "hccl_rx_bytes"
    assert {term.counter_id for s in program.stages for term in s.deliveries} == {counter}
    order = [s.stage_id for s in program.stages]
    arrivals = [s.stage_id for s in program.stages if s.stage_role is StageRole.PEER_ARRIVAL]
    for i, arrival in enumerate(arrivals):
        assert order.index(f"wait_receive_slot.{i}") < order.index(arrival) < order.index(f"wait_data_ready.{i}")
    assert order.index("signal_slot_consumed.0") < order.index("wait_receive_slot.1")


@pytest.mark.parametrize("sku", [_A3, _A5])
@pytest.mark.parametrize("tp", [4, 8])
def test_pp_stage_gather_consumes_only_arrived_tp_fragments(sku: str, tp: int) -> None:
    # worker.py passes one sharded tensor per TP lane to the next stage.
    # The default frontend represents the shared wire once, then gathers
    # the missing lanes on the receiving stage.
    batch = 2
    spec = SimulationSpec(
        model="qwen3-32b", hardware=HardwareTarget(sku=sku, num_devices=2 * tp),
        parallel=ParallelSpec(tp=tp, pp=2, pp_layer_partition=(1, 1)),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly" if sku == _A5 else "rc1"),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=batch, ctx=256)))
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    stages = dict(plan.kernels_by_rank)
    send, = (op for op in stages[0] if op.abi_binding.aclnn_symbol == ObservedKernel.SEND.value)
    gather, = (
        op for op in stages[tp]
        if op.abi_binding.aclnn_symbol == ObservedKernel.ALL_GATHER.value and send.occurrence_key[-1] in op.data_deps
    )
    fragment = batch * scenario.model_spec.hidden_size * 2 // tp
    assert isinstance(send.spec, CollectiveKernelSpec) and send.spec.payload_bytes == fragment
    assert isinstance(gather.spec, CollectiveKernelSpec) and gather.spec.payload_bytes == (tp - 1) * fragment
    wire = CollectiveLeaf().build_program(send, plan.hardware_env)
    route = resolve_fabric_route(plan.hardware_env, send.hccl_group.value, local_die=0)
    assert wire.total_work.hccl_bytes == fragment
    assert _arrival_delays(wire) == pytest.approx([route.physical_hop_us])
    spine = CanonicalOriginSpine(
        compiled.build_result.deployment, primitive_table=Slot.of(deployment_primitives(scenario)), resource_fusion=False,
    )
    times = {op.occurrence_key: op for op in spine.evaluate(plan, "model").kernels}
    assert times[gather.occurrence_key].start_ns >= times[send.occurrence_key].end_ns > 0


def test_a5_default_emits_one_descriptor_companion_for_tp_allreduce() -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2", hardware=HardwareTarget(sku=_A5, num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4, sp=False), opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    plan = compile_logical_step(resolve_step(resolve_scenario(spec), DecodeRequest(bs=4, ctx=512))).physical_plan
    assert plan.verify_work_conservation().value.is_clean
    ops = dict(plan.kernels_by_rank)[0]
    ar = next(op for op in ops if op.occurrence_key[-1] == AttentionComm.REDUCE.value)
    companions = [op for op in ops if op.occurrence_key[-1] == AttentionComm.AICPU.value]
    assert len(companions) == 1 and companions[0].occurrence_key[-1] in ar.control_deps
    assert ar.abi_binding.device_kernel_expansion == (ObservedKernel.ALL_REDUCE_AICPU.value,)
    assert companions[0].abi_binding.device_kernel_expansion == (A5_AICPU_LAUNCH_COMPANION_KERNEL,)
    assert isinstance(ar.spec, CollectiveKernelSpec) and ar.spec.aicpu_launch_externalized
    assert CollectiveLeaf().build_program(ar, plan.hardware_env).total_work.aicpu_ms == 0
    assert CollectiveLeaf().build_program(companions[0], plan.hardware_env).total_work.aicpu_ms > 0
