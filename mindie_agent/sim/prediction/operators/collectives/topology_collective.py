# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Topology collective physical recipe.

[Role] Lower a routed collective into pack, directed peer phases, reduction and
  unpack phases on the shared link and memory resources, consuming Wave 0b-1's
  dual physical/service transport receipt without mutating physical ceilings.
[Invariants] Per-rank wire work comes from the topology plan; this recipe never
  re-applies a bus factor or mutates physical link ceilings (L*). A topology-
  declared direct mesh is consumed as its physical plan: ReduceScatter then
  AllGather for AllReduce, one peer phase for ReduceScatter/AllGather, each
  issuing P/W per directed peer concurrently with matched per-hop service caps.
  Non-mesh collectives retain the ring/NHR/hardware-scheduled phase split and
  rely on Engine hop overlap + dependencies with zero artificial serialization.
[Timeouts & Locks] Bounded phase count; no I/O or locks.
[Side-Effect Policy] Submits only to the caller's virtual Engine.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.sim.prediction.collectives.ring_pairwise import _joint_complete, _ready_by_rank
from mindie_agent.sim.prediction.physical_recipe_base import (
    IO_HBM_CATEGORY,
    Phase,
    build_plan,
    io_weight,
    phased_program,
)
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="hicann/hccl",
        revision="c2d6790464654ccf58aca39448de4b65fdc7b184",
        relative_path="src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_mesh_1D_two_shot.cc",
        source_sha256="00a81cd91df30b50132b5eb22328d7c468a16a185432d8649c76ad8e14434784",
    ),
    SourceRef(
        repository="hicann/hccl",
        revision="c2d6790464654ccf58aca39448de4b65fdc7b184",
        relative_path="src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_mesh_1D.cc",
        source_sha256="1bb66446b852ee0b121d01521302e4d0719af821e49866fc14d98d581fbdb69e",
    ),
)

HALF_SHARE = 0.5
MESH_ALGORITHM = "direct_mesh"
ALLREDUCE_FAMILIES = frozenset({
    "allreduce", "all_reduce", "tp_allreduce", "tp_all_reduce",
    "hcclallreduce", "hccl_allreduce",
})
REDUCE_SCATTER_FAMILIES = frozenset({
    "reduce_scatter", "reducescatter", "tp_reduce_scatter",
    "sp_reduce_scatter", "hcclreducescatter", "hccl_reduce_scatter",
})
_COLLECTIVE_FAMILY_ALIASES = {
    "all_reduce": "allreduce",
    "tp_allreduce": "allreduce",
    "tp_all_reduce": "allreduce",
    "hcclallreduce": "allreduce",
    "hccl_allreduce": "allreduce",
    "reducescatter": "reduce_scatter",
    "tp_reduce_scatter": "reduce_scatter",
    "sp_reduce_scatter": "reduce_scatter",
    "hcclreducescatter": "reduce_scatter",
    "hccl_reduce_scatter": "reduce_scatter",
    "all_gather": "allgather",
    "tp_allgather": "allgather",
    "sp_allgather": "allgather",
    "hcclallgather": "allgather",
    "hccl_allgather": "allgather",
    "engram_broadcast": "allgather",
    "all_to_all": "alltoall",
    "hcclalltoall": "alltoall",
    "all_to_all_v": "alltoallv",
    "hcclalltoallv": "alltoallv",
    "pp_p2p": "p2p",
    "p2p_send_recv": "p2p",
    "hcom_send": "p2p",
    "hcclsendrecv": "p2p",
    "send_recv": "p2p",
}


def _normalize_collective_family(op) -> str:
    """Resolve canonical collective family from op metadata or family."""
    meta = dict(getattr(op, "metadata", ()) or ()) if op is not None else {}
    raw = str(meta.get("collective") or getattr(op, "family", "") or "").strip().lower()
    return _COLLECTIVE_FAMILY_ALIASES.get(raw, raw)


def service_caps_from_transport_receipt(receipt: Mapping | None) -> dict[str, float]:
    """Extract per-resource service caps strictly below physical ceilings from a receipt."""
    if not isinstance(receipt, Mapping):
        return {}
    resources = receipt.get("resources")
    if not isinstance(resources, Mapping):
        return {}
    caps: dict[str, float] = {}
    for res_name, entry in resources.items():
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("kind") or "") == "switch":
            continue
        phys = float(
            entry.get("physical_capacity_bytes_per_ms", 0.0)
            or entry.get("capacity_bytes_per_ms", 0.0)
            or 0.0
        )
        svc = float(entry.get("service_capacity_bytes_per_ms", 0.0) or 0.0)
        if svc > 0.0 and (phys <= 0.0 or svc < phys):
            caps[str(res_name)] = svc
    return caps


def _mesh_hop_service_caps(
    topology, hop, link_name: str, *, collective: str, group_ranks: tuple[int, ...],
) -> dict[str, float]:
    """Resolve matched per-hop service rate caps for one direct-mesh hop."""
    rate_fn = getattr(topology, "matched_hop_service_rate_bytes_per_ms", None)
    if rate_fn is None or not link_name:
        return {}
    scope = topology.scope_for_group(group_ranks) if hasattr(topology, "scope_for_group") else ""
    svc_rate, flow_cap = rate_fn(
        link_name,
        collective=collective,
        group=group_ranks,
        algorithm=MESH_ALGORITHM,
        scope=scope,
    )
    eff_rate = float(svc_rate or 0.0)
    if flow_cap is not None and float(flow_cap) > 0.0:
        eff_rate = min(eff_rate, float(flow_cap)) if eff_rate > 0.0 else float(flow_cap)
    if eff_rate <= 0.0:
        return {}
    return {
        str(res_name): eff_rate
        for res_name in hop.demand
        if ":switch:" not in str(res_name) and not str(res_name).startswith("switch:")
    }


@dataclass(frozen=True)
class _ServiceCappedMeshPhase:
    """Direct-mesh phase executor applying matched hop service caps without mutating L*."""

    plan: object
    phase_name: str
    collective: str

    def _start_group_phase(self, group, engine, name: str, ready_by_rank, *, owner: str = ""):
        phase = group.phase(self.phase_name)
        initial = _ready_by_rank(phase.ranks, ready_by_rank)
        if not phase.payload_bytes or len(phase.ranks) <= 1:
            return initial
        gate = engine.submit(
            f"{name}:startup",
            after=tuple(dict.fromkeys(initial.values())),
            latency=float(phase.startup_ms),
            owner=owner,
            metadata={
                "transport_schedule": MESH_ALGORITHM,
                "phase": phase.phase,
                "directed_peer_phase": True,
            },
        )
        received = {rank: [] for rank in phase.ranks}
        for route in phase.routed_messages():
            source, destination = route.flow.source, route.flow.destination
            prefix = f"{name}:rank{source}:peer{destination}"
            previous = engine.submit(
                prefix + ":ready",
                after=(gate,),
                owner=owner,
                metadata={
                    "source_rank": source,
                    "destination_rank": destination,
                    "transport_schedule": MESH_ALGORITHM,
                    "phase": phase.phase,
                },
            )
            route_entries = phase.topology.route(source, destination)
            for hop_index, hop in enumerate(route.hops):
                link_name = route_entries[hop_index][0] if hop_index < len(route_entries) else ""
                hop_caps = _mesh_hop_service_caps(
                    phase.topology,
                    hop,
                    link_name,
                    collective=self.collective,
                    group_ranks=tuple(phase.ranks),
                )
                service = engine.submit(
                    f"{prefix}:hop{hop_index}:service",
                    hop.demand,
                    after=(previous,),
                    caps=hop_caps,
                    owner=owner,
                    coupled=True,
                )
                previous = engine.submit(
                    f"{prefix}:hop{hop_index}:arrival",
                    after=(service,),
                    latency=hop.latency_ms,
                    owner=owner,
                )
            received[source].append(previous)
            received[destination].append(previous)
        return {
            rank: (
                engine.submit(f"{name}:rank{rank}:complete", after=tuple(parts), owner=owner)
                if parts else initial[rank]
            )
            for rank, parts in received.items()
        }

    def start(self, engine, name: str, ready, *, owner: str = ""):
        parts = []
        for index, group in enumerate(self.plan.groups):
            if len(group.ranks) <= 1:
                continue
            group_events = self._start_group_phase(
                group,
                engine,
                f"{name}:group{index}",
                {rank: ready for rank in group.ranks},
                owner=owner,
            )
            parts.append(_joint_complete(
                engine, f"{name}:group{index}", group_events.values(), ready, owner,
            ))
        if not parts:
            return ready
        return engine.submit(f"{name}:complete", after=tuple(parts), owner=owner)


def _apply_service_caps_to_program(program: KernelProgram, caps: Mapping[str, float]) -> KernelProgram:
    """Attach per-resource service caps strictly to link stages without mutating L* rates."""
    if not caps:
        return program
    updated: list[Stage] = []
    for stage in program.stages:
        if stage.program is not None and isinstance(stage.program, KernelProgram):
            updated.append(replace(stage, program=_apply_service_caps_to_program(stage.program, caps)))
            continue
        stage_caps = dict(stage.caps)
        changed = False
        for res_name in stage.work:
            cap_val = caps.get(res_name)
            if cap_val is not None and cap_val > 0.0:
                existing = stage_caps.get(res_name)
                if existing is None or cap_val < existing:
                    stage_caps[res_name] = cap_val
                    changed = True
        updated.append(replace(stage, caps=stage_caps) if changed else stage)
    return replace(program, stages=tuple(updated))


def _resolve_context_service_caps(context, family: str) -> dict[str, float]:
    """Resolve service-rate caps from an attached transport receipt when non-band fallback runs."""
    receipt = None
    sid = getattr(context, "service_identity", None)
    if isinstance(sid, Mapping):
        receipt = sid.get("transport_receipt")
    if receipt is None:
        tid = getattr(context, "transport_identity", None)
        if isinstance(tid, Mapping):
            receipt = tid.get("transport_receipt") or (tid if "resources" in tid else None)
    caps = service_caps_from_transport_receipt(receipt)
    if caps:
        return caps
    del family
    return {}


def _pack_phase(read_share):
    return Phase("pack", {IO_HBM_CATEGORY: read_share, "mte2": 1.0})


def _unpack_phase(write_share, after):
    return Phase("unpack_store", {
        IO_HBM_CATEGORY: write_share,
        "mte3": 1.0,
    }, after=after)


def _mesh_phases(context, phases):
    """Physical phase weights around the plan-owned peer transports."""
    read_share = io_weight(context, "hbm_read")
    write_share = io_weight(context, "hbm_write")
    result = [_pack_phase(read_share)]
    reduce_phase = (
        "reduce_scatter" if "reduce_scatter" in phases
        else (phases[-1] if phases else None)
    )
    for name in phases:
        weights = {"vector": 1.0} if name == reduce_phase else {}
        result.append(Phase(name, weights, after=(result[(-1)].name,)))
    result.append(_unpack_phase(write_share, after=(result[(-1)].name,)))
    return tuple(result)


@dataclass(frozen=True)
class TopologyCollectiveRecipe:
    """Class E: direct-mesh or hierarchical collective phase plan."""

    traffic_rewrite_capable: bool = True
    #: The topology may declare a direct full-mesh plan for this invocation.
    mesh_capable: bool = True

    def build(self, op, geometry):
        return build_plan(self, op, geometry)

    def lower(self, context):
        from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan

        binding = context.collective_plan
        family = _normalize_collective_family(getattr(context, "op", None))
        if getattr(binding, "algorithm", None) == MESH_ALGORITHM:
            return _lower_mesh(context, binding(), collective=family)
        read_share = io_weight(context, "hbm_read")
        write_share = io_weight(context, "hbm_write")
        if family in ALLREDUCE_FAMILIES:
            phases = (
                _pack_phase(read_share),
                Phase("reduce_scatter_net", {"link": HALF_SHARE},
                      after=("pack",)),
                Phase("reduce_scatter", {"vector": 1.0},
                      after=("reduce_scatter_net",)),
                Phase("all_gather", {"link": HALF_SHARE},
                      after=("reduce_scatter",)),
                _unpack_phase(write_share, after=("all_gather",)),
            )
            base = _with_setup(context, phases)
        elif family in REDUCE_SCATTER_FAMILIES:
            phases = (
                _pack_phase(read_share),
                Phase("reduce_scatter", {"link": 1.0},
                      after=("pack",)),
                Phase("reduce", {"vector": 1.0},
                      after=("reduce_scatter",)),
                _unpack_phase(write_share, after=("reduce",)),
            )
            base = _with_setup(context, phases)
        else:
            phases = (
                _pack_phase(read_share),
                Phase("peer_exchange", {"link": 1.0},
                      after=("pack",)),
                _unpack_phase(write_share, after=("peer_exchange",)),
            )
            base = _with_setup(context, phases)
        bound_plan = getattr(binding, "plan", None)
        if isinstance(bound_plan, BandCollectivePlan):
            return bound_plan.lower_with_local_work(context, base)
        return _apply_service_caps_to_program(base, _resolve_context_service_caps(context, family))


def _lower_mesh(context, plan, *, collective: str = ""):
    """Submit the selected plan's dependent phases with matched service caps."""
    plan.validate_path_model("direct")
    resolved_collective = collective or str(getattr(plan, "family", "") or "allreduce")
    # The plan owns all link work. Keep only local packaging/reduction work in
    # the stages that wrap the physical peer programs, so no byte is counted
    # twice and physical L* ceilings stay untouched.
    link_names = frozenset(plan.wire_by_resource())
    work = {name: value for name, value in dict(context.work).items()
            if name not in link_names}
    phases = _mesh_phases(context, tuple(plan.phase_names))
    base = phased_program(replace(context, work=work), phases)
    stages = []
    for stage in base.stages:
        if stage.name in plan.phase_names:
            # A dependent phase is a real program boundary: its startup and
            # every directed peer message come from the topology plan, and
            # local reduction work runs strictly after peer transfer arrival.
            plan.phase_program(stage.name)
            capped_phase = _ServiceCappedMeshPhase(
                plan=plan, phase_name=stage.name, collective=resolved_collective,
            )
            if stage.work:
                net_name = f"{stage.name}:network"
                stages.append(Stage(
                    net_name, after=stage.after,
                    program=capped_phase,
                    keep_empty=True,
                ))
                stages.append(replace(stage, after=(net_name,), keep_empty=True))
            else:
                stages.append(replace(
                    stage, program=capped_phase,
                    keep_empty=True,
                ))
        else:
            stages.append(stage)
    return KernelProgram(tuple(stages), minimum_ms=context.minimum_ms)


def _with_setup(context, phases):
    # The setup stage is part of the invocation, so the outer program owns the
    # inclusive floor. Keep the nested body floor-free: charging it again after
    # setup would add setup_ms to the declared completion response.
    program = phased_program(
        context, phases, minimum_ms=0.0 if context.setup_ms > 0.0 else None)
    if context.setup_ms > 0.0:
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("body", after=("setup",), program=program),
        ), minimum_ms=context.minimum_ms)
    return program

