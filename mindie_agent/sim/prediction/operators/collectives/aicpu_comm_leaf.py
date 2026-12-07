# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical AICPU supervision of an already-realized HCCL invocation."""

from dataclasses import dataclass

from mindie_agent.sim.ir import FabricPortKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DeliveryTerm,
    FabricPipeWork,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec as AicpuCommKernelSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommTransfer as AicpuCommTransfer,
)
from mindie_agent.sim.ir.leaf_specs import (
    DirectedWireTransfer as DirectedWireTransfer,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError

_IMPLEMENTATION_ID = "aicpu_comm_companion"
_EXPANSION_MODES = {
    "A2": frozenset({"HOST", "HOST_TS", "AI_CPU", "AIV"}),
    "A3": frozenset({"AI_CPU", "AIV", "HOST"}),
    "A5": frozenset({"CCU_SCHED", "AIV", "AI_CPU", "HOST"}),
}
_RDMA_TIERS = frozenset({"d2d_inter_node", "d2d_inter_pod"})


def _wire_stage(index: int, transfer: AicpuCommTransfer, mode: str, die: int) -> LeafStageSpec:
    direction = transfer.direction_on(die)
    if transfer.route.fabric_tier in _RDMA_TIERS or transfer.port.resource_kind == "nic_port":
        executor = "rdma"
    else:
        executor = "aiv" if mode == "AIV" else "sdma"
    amount = transfer.byte_count
    work = ResourceWorkTerms(
        mte2_aiv_bytes=amount if executor == "aiv" and direction == "tx" else 0,
        mte3_bytes=amount if executor == "aiv" and direction == "rx" else 0,
        extended=(FabricPipeWork("hccl_tx" if direction == "tx" else "hccl_rx", amount, "bytes", transfer.port),),
    )
    return LeafStageSpec(
        f"wire_exec.{executor}.{index}", work, coupled=executor == "aiv",
        deliveries=(DeliveryTerm(f"hccl_{direction}_bytes", amount),),
    )


@dataclass(frozen=True, slots=True)
class AicpuCommCompanionLeaf:
    """Emit one expansion, parallel wire work, and teardown with explicit publication events."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        spec = op.spec
        if abi.implementation_id != _IMPLEMENTATION_ID or not isinstance(spec, AicpuCommKernelSpec):
            raise ModelingError(f"aicpu_comm_spec_required:{op.occurrence_key}")
        expansion = abi.hccl_expansion_mode
        mode = expansion.value if expansion.present else None
        if mode is None and hw.runtime_env.present:
            mode = hw.runtime_env.value.hccl_op_expansion_mode
        if mode is None or mode not in _EXPANSION_MODES[hw.soc_arch]:
            raise ModelingError(f"hccl_op_expansion_mode_invalid:{hw.soc_arch}:{mode}")
        if hw.soc_arch == "A2" and mode == "AI_CPU" and spec.collective == "allreduce":
            raise ModelingError("aicpu_comm_expansion_unsupported:A2:AI_CPU:allreduce")

        # The sealed dispatch envelope carries the P17 aicpu_base_ns bound in ms.
        envelope = hw.dispatch_envelope
        expansion_ms = envelope.value.aicpu_launch_floor_ms if envelope.present else 0.0
        die = op.occurrence_key[2]
        wire = tuple(_wire_stage(i, transfer, mode, die) for i, transfer in enumerate(spec.transfers))
        stages = (
            LeafStageSpec("comm_ready", keep_empty=True),
            LeafStageSpec("expand_descriptors", ResourceWorkTerms(aicpu_ms=expansion_ms), keep_empty=True),
            LeafStageSpec("expand_ready", keep_empty=True),
            *wire,
            LeafStageSpec("wire_done", keep_empty=True),
            # With no teardown service bound, preserve its causal stage at zero time.
            LeafStageSpec("supervisor_teardown", ResourceWorkTerms(aicpu_ms=0.0), keep_empty=True),
            LeafStageSpec("comm_done", keep_empty=True),
        )
        edges: tuple[SyncEdge, ...] = (
            SyncEdge("comm_ready", "expand_descriptors", "control"),
            SyncEdge("expand_descriptors", "expand_ready", "control"),
            *(SyncEdge("expand_ready", stage.stage_id, "control") for stage in wire),
            *(SyncEdge(stage.stage_id, "wire_done", "control") for stage in wire),
            *((SyncEdge("expand_ready", "wire_done", "control"),) if not wire else ()),
            SyncEdge("wire_done", "supervisor_teardown", "control"),
            SyncEdge("supervisor_teardown", "comm_done", "control"),
        )
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "hccl_collective_call",
        ))
        launch_us = expansion_ms * 1_000
        port_bytes: dict[tuple[FabricPortKey, str], int] = {}
        tier_name: str
        for tr in spec.transfers:
            route_tier = tr.route.fabric_tier
            pkey = (tr.port, route_tier)
            port_bytes[pkey] = port_bytes.get(pkey, 0) + int(tr.byte_count)
        link_floor_us = 0.0
        fabric = hw.fabric
        for (_port, tier_name), nbytes in port_bytes.items():
            if nbytes <= 0:
                continue
            bw_gbps = 0.0
            if fabric.present:
                for cand in (tier_name, tier_name.lower(), tier_name.upper()):
                    tier_spec = next((item for item in fabric.value.tiers if item.tier == cand), None)
                    if tier_spec is not None and tier_spec.physical_peak_gbps > 0:
                        bw_gbps = float(tier_spec.physical_peak_gbps)
                        break
            if bw_gbps <= 0.0 and hw.links:
                tier_key = tier_name.lower()
                for link in hw.links:
                    link_tier = link.fabric_tier.lower()
                    link_bw = link.physical_peak_gbps or link.bw_gbps
                    if link_tier == tier_key and link_bw > 0:
                        bw_gbps = link_bw
                        break
            if bw_gbps > 0.0:
                link_floor_us = max(link_floor_us, nbytes / (bw_gbps * 1_000.0))
        l_star_us = max(link_floor_us, launch_us)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, "AICPU", capture,
            TheoreticalLowerBound(0.0, 0.0, link_floor_us, launch_us, l_star_us=l_star_us),
            primitive_manifest_sha256=hw.primitive_binding.manifest_sha256,
            upstream_source_ref=abi.upstream_source_ref,
        )
        send, recv = (
            sum(term.amount for stage in wire for term in stage.deliveries if term.counter_id == counter)
            for counter in ("hccl_tx_bytes", "hccl_rx_bytes")
        )
        total = ResourceWorkTerms(
            aicpu_ms=expansion_ms, hccl_bytes=max(send, recv),
            mte2_aiv_bytes=sum(stage.work.mte2_aiv_bytes for stage in wire),
            mte3_bytes=sum(stage.work.mte3_bytes for stage in wire),
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_tp_sp")),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            floor=LowerBoundFloor(dispatch_floor_ms=expansion_ms, provenance="hardware_invocation"),
        )


AICPU_COMM_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "aicpu_comm", frozenset({"aicpu_comm"}), frozenset({_IMPLEMENTATION_ID}), AicpuCommCompanionLeaf(),
)
