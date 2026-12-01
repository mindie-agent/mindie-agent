# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Piecewise HCCL protocol-band selection and collective phase lowering.

[Role] Select protocol bands and lower collective executors onto physical links.
[Invariants] Band selection is unique. Preserve API byte conventions, self
  copies and algorithm-specific wire work. Each hop follows its predecessor
  and shares the declared receive credit pool.
[Timeouts & Locks] Bounded group/chunk loops and in-memory band lookup.
[Side-Effect Policy] Pure planning plus task/pool submission on caller Engines.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from mindie_agent.sim.backends.ascend import A5_POD_RANKS_PER_NODE
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec

from ..engine import Allocation, Resource
from .ports import (
    LoweredHop as LoweredHop,
)
from .ports import (
    PairKey,
    PortKey,
    SwitchKey,
    die_injection_resource_name,
    sdma_flow_resource_name,
)
from .transport import chunk_count, chunk_size_at

MS_PER_S = 1000.0
SMALL_BAND_UPPER_EXCLUSIVE = 65537
MID_BAND_UPPER_EXCLUSIVE = 2097152
TWO_RANKS = 2
HIERARCHICAL_2D_MIN_RANKS = 4
KIB = 1024
MIB = KIB ** 2
K8_RANKS = 8
A3_NODE_RANKS = 2 * K8_RANKS
A2_SMALL_COUNT_BYTES = 16 * MIB
A3_AIV_NODE_BYTES = 512 * KIB
A3_AIV_POD_BYTES = 8 * MIB
A3_RS_MESH_BYTES = 512 * KIB
A3_RS_LARGE_MESH_BYTES = 1 * MIB
A5_CCU_ONE_SHOT_SHARD_BYTES = 16 * KIB
A5_AICPU_ONE_SHOT_BYTES = 8 * MIB


@dataclass(frozen=True)
class NhrRound:
    """Single power-of-two cyclic NHR exchange round for one rank."""

    send_to: int
    receive_from: int
    send_slices: tuple[int, ...]
    receive_slices: tuple[int, ...]


def nhr_rounds(ranks: int, rank: int, kind: str) -> tuple[NhrRound, ...]:
    """Power-of-two cyclic NHR schedule (AR:640-729, AG:422-453, RS:447-499)."""
    count = (ranks - 1).bit_length()
    result = []
    for index in range(count):
        bit = index if kind == "reduce_scatter" else count - 1 - index
        distance = 1 << bit
        width = ranks // (2 * distance)
        send = (rank - distance if kind == "reduce_scatter" else rank + distance) % ranks
        receive = (rank + distance if kind == "reduce_scatter" else rank - distance) % ranks
        tx = send if kind == "reduce_scatter" else rank
        rx = rank if kind == "reduce_scatter" else receive
        result.append(NhrRound(
            send, receive,
            tuple((tx - i * 2 * distance) % ranks for i in range(width)),
            tuple((rx - i * 2 * distance) % ranks for i in range(width)),
        ))
    return tuple(result)
A5_AICPU_ALLREDUCE_CHUNK_BYTES = 16 * MIB
A5_AICPU_RS_CHUNK_BYTES = 32 * MIB
HIERARCHICAL_2D_MAX_SLICES = 8
MAX_COLLECTIVE_PHASES = 64
HIERARCHICAL_2D_SLICE_BYTES = 16 * MIB
HCCL_DEFAULT_BUFFSIZE_BYTES = 200 * MIB
SCRATCH_STAGING_HBM_PASSES = 4  # Pack (R+W) + unpack (R+W) through HCCL scratch buffer.
LOCAL_REDUCE_HBM_PASSES = 3  # Two operand reads + one reduced result write per binary add.
P18_ALLREDUCE_EMBEDDED_HBM_PER_WIRE = 1.5  # 2-rank AllReduce embeds 3*(N/2) HBM per 1*N wire.
DOUBLE_BUFFER_CREDIT_FRAMES = 2
_HCOMM_EXPANSIONS = {
    "aiv": "aiv", "ccu_ms": "ccu_ms", "ccu_sched": "ccu_sched",
    "ai_cpu": "aicpu", "aicpu": "aicpu", "aicpu_ts": "aicpu", "nhr": "nhr",
}
_PROCESS_ADVISORY_EXPANSIONS = frozenset({"aiv", "ccu_ms", "ccu_sched"})
# UB mesh spans the A5 Pod node scope (ascend.json group_max=64); a5_server ranks_per_node=8 still bounds it.
_PHYSICAL_BAND_LIMITS = {"hccs_k8": K8_RANKS, "ub_mesh": A5_POD_RANKS_PER_NODE, "hccs_sw": A3_NODE_RANKS, "sio": TWO_RANKS}
_MESH_ALGORITHMS = frozenset({
    "direct", "direct_mesh", "pairwise", "mesh", "small_count_mesh", "one_shot_mesh",
    "two_shot_mesh", "chunked_two_shot_mesh", "chunked_mesh",
})
_CONCURRENT_MESH_ALGORITHMS = _MESH_ALGORITHMS - frozenset({"pairwise"})
_HCOMM_REFINABLE_ALGORITHMS = frozenset({
    "ring", "mesh", "double_ring", "hierarchical_2d", "direct_mesh",
})
SUPPORTED_COLLECTIVES = frozenset({
    "allreduce", "reduce_scatter", "allgather", "alltoall", "alltoallv",
})
SUPPORTED_BAND_ALGORITHMS = frozenset({
    "ring", "double_ring", "nhr", "halving_doubling", "recursive_halving_doubling", "tree", "hierarchical_2d",
}) | _MESH_ALGORITHMS


EVALUATED_TRANSPORT_RECEIPT_SCHEMA = "mindie-sim.evaluated-transport-receipt/1"


def _classify_transport_resource_kind(resource_name: str) -> str:
    """Classify a physical transport Engine resource row into its canonical kind."""
    if ":pair" in resource_name or resource_name.startswith("pair:"):
        return "pair"
    if ":ub_inj:" in resource_name or resource_name.startswith("ub_inj:"):
        return "die_injection"
    if ":sdma_flow:" in resource_name or resource_name.startswith("sdma_flow:"):
        return "sdma_flow"
    if (":switch_plane" in resource_name or ":switch:" in resource_name
            or resource_name.startswith("switch:")):
        return "switch"
    if ":tx:port" in resource_name or (
        (":port:" in resource_name or resource_name.startswith("port:"))
        and resource_name.endswith(":tx")
    ):
        return "tx_port"
    if ":rx:port" in resource_name or (
        (":port:" in resource_name or resource_name.startswith("port:"))
        and resource_name.endswith(":rx")
    ):
        return "rx_port"
    if ":port" in resource_name or resource_name.startswith("port:"):
        return "port"
    return "link"


@dataclass(frozen=True, slots=True)
class LoweredTransfer:
    """One framed directed transfer within a lowered collective phase."""

    phase_name: str
    round_index: int
    source: int
    destination: int
    payload_bytes: float
    frames: int
    wire_bytes: float
    hops: tuple[LoweredHop, ...]
    slice_index: int = 0
    flow_cap_bytes_per_ms: float | None = None
    lane_index: int = 0

    @property
    def pair_keys(self) -> tuple[PairKey, ...]:
        return tuple(hop.pair_key for hop in self.hops)

    @property
    def port_keys(self) -> tuple[PortKey, ...]:
        keys: list[PortKey] = []
        for hop in self.hops:
            keys.append(hop.tx_port)
            keys.append(hop.rx_port)
        return tuple(keys)

    @property
    def switch_keys(self) -> tuple[SwitchKey, ...]:
        return tuple(hop.switch_key for hop in self.hops if hop.switch_key is not None)

    @property
    def scopes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(hop.scope for hop in self.hops if hop.scope))

    @property
    def rails(self) -> tuple[int | str, ...]:
        return tuple(dict.fromkeys(hop.rail for hop in self.hops))

    @property
    def resources(self) -> tuple[str, ...]:
        seen: list[str] = []
        for hop in self.hops:
            for res in hop.resources:
                if res not in seen:
                    seen.append(res)
        return tuple(seen)

    @property
    def propagation_ms(self) -> float:
        return sum(hop.propagation_ms for hop in self.hops)


@dataclass(frozen=True, slots=True)
class LoweredPhase:
    """One causal phase (e.g. ``reduce_scatter``, ``all_gather``, ``direct``)."""

    name: str
    rounds: int
    transfers: tuple[LoweredTransfer, ...]
    startup_us: float
    pipelined_slices: bool = False


@dataclass(frozen=True, slots=True)
class LoweredCollective:
    """Complete physical collective lowering with framing, hops, and port keys."""

    collective: str
    group: tuple[int, ...]
    band: CollectiveBandSpec
    communicator_id: str
    coset_id: str
    api_bytes_per_rank: float
    rendezvous_required: bool
    phases: tuple[LoweredPhase, ...]
    total_payload_bytes: float
    total_wire_bytes: float
    per_rank_payload_bytes: tuple[tuple[int, float], ...]
    self_copy_bytes_by_rank: tuple[tuple[int, float], ...]
    collective_startup_us: float
    uses_calibrated_startup: bool = False
    die_injection_ceiling_bytes_per_ms: float | None = None
    local_hbm_bytes_per_rank: float = 0.0
    namespace: str = ""
    group_axis: str = ""
    group_size: int = 0
    buffsize_bytes: int | None = None

    def __post_init__(self) -> None:
        if len(self.phases) > MAX_COLLECTIVE_PHASES:
            raise ModelingError("collective_lowering_unbounded")

    @property
    def physical_link_floor_us(self) -> float:
        """Maximum directed wire demand divided by its physical resource peak."""
        wire_by_resource: dict[str, float] = {}
        peaks: dict[str, float] = {}
        for phase in self.phases:
            for transfer in phase.transfers:
                for hop in transfer.hops:
                    for resource, peak in self._hop_physical_capacities(hop).items():
                        wire_by_resource[resource] = wire_by_resource.get(resource, 0.0) + transfer.wire_bytes
                        peaks[resource] = max(peak, peaks.get(resource, 0.0))
        return max((wire / peaks[resource] for resource, wire in wire_by_resource.items()), default=0.0) * MS_PER_S

    def _hop_physical_capacities(self, hop: LoweredHop) -> dict[str, float]:
        capacities = dict(hop.resource_capacities)
        if self.die_injection_ceiling_bytes_per_ms is not None:
            for rank, direction in ((hop.source, "tx"), (hop.destination, "rx")):
                name = die_injection_resource_name(rank, direction, namespace=self.namespace)
                capacities.setdefault(name, self.die_injection_ceiling_bytes_per_ms)
        return capacities

    @property
    def resolved_group_size(self) -> int:
        return self.group_size if self.group_size > 0 else len(self.group)

    @property
    def pair_keys(self) -> frozenset[PairKey]:
        return frozenset(
            hop.pair_key
            for phase in self.phases
            for transfer in phase.transfers
            for hop in transfer.hops
        )

    @property
    def port_keys(self) -> frozenset[PortKey]:
        return frozenset(
            key
            for phase in self.phases
            for transfer in phase.transfers
            for key in transfer.port_keys
        )

    @property
    def switch_keys(self) -> frozenset[SwitchKey]:
        return frozenset(
            hop.switch_key
            for phase in self.phases
            for transfer in phase.transfers
            for hop in transfer.hops
            if hop.switch_key is not None
        )

    def directed_obligations(
        self, *, source_ranks: Sequence[int] | frozenset[int] | None = None,
    ) -> dict[str, object]:
        """[Cohesive-Pipeline] Publish directed pair, port, die, rail, switch, and resource obligations."""
        src_filter = (
            None if source_ranks is None
            else frozenset(int(r) for r in source_ranks)
        )
        pair_wire: dict[PairKey, float] = {}
        pair_payload: dict[PairKey, float] = {}
        port_wire: dict[PortKey, float] = {}
        port_payload: dict[PortKey, float] = {}
        die_wire: dict[tuple[int, str], float] = {}
        die_payload: dict[tuple[int, str], float] = {}
        die_rail_wire: dict[tuple[int, str, str, int | str], float] = {}
        die_rail_payload: dict[tuple[int, str, str, int | str], float] = {}
        switch_wire: dict[SwitchKey, float] = {}
        switch_payload: dict[SwitchKey, float] = {}
        resources: dict[str, dict[str, object]] = {}
        src_resources: dict[tuple[int, str], dict[str, object]] = {}
        source_transfers: dict[int, dict[str, object]] = {}
        source_dies: dict[tuple[int, int, str], dict[str, object]] = {}
        scopes_seen: list[str] = []
        rails_seen: list[int | str] = []
        total_payload = 0.0
        total_wire = 0.0

        for phase in self.phases:
            for transfer in phase.transfers:
                if src_filter is not None and transfer.source not in src_filter:
                    continue
                if transfer.source == transfer.destination:
                    raise ModelingError(f"lowered_transfer_self_send:{transfer.source}")
                src_rank = int(transfer.source)
                p_b = float(transfer.payload_bytes)
                w_b = float(transfer.wire_bytes)
                total_payload += p_b
                total_wire += w_b
                st_row = source_transfers.get(src_rank)
                if st_row is None:
                    source_transfers[src_rank] = {
                        "source_rank": src_rank,
                        "payload_bytes": p_b,
                        "wire_bytes": w_b,
                        "transfers": 1,
                    }
                else:
                    st_row["payload_bytes"] = float(st_row["payload_bytes"]) + p_b
                    st_row["wire_bytes"] = float(st_row["wire_bytes"]) + w_b
                    st_row["transfers"] = int(st_row["transfers"]) + 1
                for hop in transfer.hops:
                    if hop.source == hop.destination:
                        raise ModelingError(f"lowered_hop_self_send:{hop.source}")
                    if hop.scope and hop.scope not in scopes_seen:
                        scopes_seen.append(hop.scope)
                    if hop.rail not in rails_seen:
                        rails_seen.append(hop.rail)
                    pair_wire[hop.pair_key] = pair_wire.get(hop.pair_key, 0.0) + w_b
                    pair_payload[hop.pair_key] = pair_payload.get(hop.pair_key, 0.0) + p_b
                    for pkey in (hop.tx_port, hop.rx_port):
                        port_wire[pkey] = port_wire.get(pkey, 0.0) + w_b
                        port_payload[pkey] = port_payload.get(pkey, 0.0) + p_b
                    for dkey in ((hop.source, "tx"), (hop.destination, "rx")):
                        die_wire[dkey] = die_wire.get(dkey, 0.0) + w_b
                        die_payload[dkey] = die_payload.get(dkey, 0.0) + p_b
                        sdkey = (src_rank, dkey[0], dkey[1])
                        sd_row = source_dies.get(sdkey)
                        if sd_row is None:
                            source_dies[sdkey] = {
                                "source_rank": src_rank,
                                "rank": dkey[0],
                                "direction": dkey[1],
                                "wire_bytes": w_b,
                                "payload_bytes": p_b,
                            }
                        else:
                            sd_row["wire_bytes"] = float(sd_row["wire_bytes"]) + w_b
                            sd_row["payload_bytes"] = float(sd_row["payload_bytes"]) + p_b
                        drkey = (dkey[0], dkey[1], hop.scope, hop.rail)
                        die_rail_wire[drkey] = die_rail_wire.get(drkey, 0.0) + w_b
                        die_rail_payload[drkey] = die_rail_payload.get(drkey, 0.0) + p_b
                    if hop.switch_key is not None:
                        switch_wire[hop.switch_key] = switch_wire.get(hop.switch_key, 0.0) + w_b
                        switch_payload[hop.switch_key] = switch_payload.get(hop.switch_key, 0.0) + p_b
                    cap_map = self._hop_physical_capacities(hop)
                    svc_cap_map = dict(hop.service_resource_capacities)
                    for res_name, cap in cap_map.items():
                        svc_cap = float(svc_cap_map.get(res_name, cap))
                        kind = _classify_transport_resource_kind(res_name)
                        _accumulate_resource_demand(
                            resources,
                            res_name,
                            payload_bytes=p_b,
                            wire_bytes=w_b,
                            frames=transfer.frames,
                            capacity_bytes_per_ms=cap,
                            service_capacity_bytes_per_ms=svc_cap,
                            scope=hop.scope,
                            rail=hop.rail,
                            channel=hop.channel,
                            kind=kind,
                        )
                        _accumulate_resource_demand(
                            src_resources,
                            (src_rank, res_name),
                            payload_bytes=p_b,
                            wire_bytes=w_b,
                            frames=transfer.frames,
                            capacity_bytes_per_ms=cap,
                            service_capacity_bytes_per_ms=svc_cap,
                            scope=hop.scope,
                            rail=hop.rail,
                            channel=hop.channel,
                            kind=kind,
                            extra={"source_rank": src_rank, "resource": res_name},
                        )

        max_svc = max((float(entry["service_ms"]) for entry in resources.values()), default=0.0)
        max_matched_svc = max(
            (float(entry.get("matched_service_ms", entry["service_ms"])) for entry in resources.values()),
            default=0.0,
        )
        self_copies = {
            int(r): float(v)
            for r, v in self.self_copy_bytes_by_rank
            if src_filter is None or int(r) in src_filter
        }
        ordered_group = tuple(int(r) for r in self.group)
        sorted_group = tuple(sorted(ordered_group))
        demand_sources = {rk for rk, _ in src_resources}
        represented_sources = tuple(sorted(
            (set(sorted_group) | demand_sources)
            if src_filter is None
            else ((set(sorted_group) & src_filter) | demand_sources)
        ))
        source_resource_demands = tuple(
            src_resources[key] for key in sorted(src_resources)
        )
        source_transfer_totals = tuple(
            source_transfers[rk] for rk in sorted(source_transfers)
        )
        source_die_totals = tuple(
            source_dies[key] for key in sorted(source_dies)
        )
        return {
            "collective": self.collective,
            "algorithm": str(self.band.algorithm),
            "group_axis": self.group_axis,
            "group_size": self.resolved_group_size,
            "group": ordered_group,
            "groups": (ordered_group,) if ordered_group else (),
            "participants": sorted_group,
            "source_ranks": represented_sources,
            "communicator_id": self.communicator_id,
            "coset_id": self.coset_id,
            "scopes": tuple(scopes_seen),
            "rails": tuple(rails_seen),
            "pair_bytes": pair_wire,
            "pair_payload_bytes": pair_payload,
            "port_bytes": port_wire,
            "port_payload_bytes": port_payload,
            "die_bytes": die_wire,
            "die_payload_bytes": die_payload,
            "die_rail_bytes": die_rail_wire,
            "die_rail_payload_bytes": die_rail_payload,
            "switch_bytes": switch_wire,
            "switch_payload_bytes": switch_payload,
            "resources": resources,
            "source_resource_demands": source_resource_demands,
            "source_transfer_totals": source_transfer_totals,
            "source_die_totals": source_die_totals,
            "max_resource_service_ms": max_svc,
            "max_matched_service_ms": max_matched_svc,
            "total_payload_bytes": total_payload,
            "total_wire_bytes": total_wire,
            "self_copy_bytes_by_rank": self_copies,
        }

    def evaluated_transport_receipt(
        self,
        *,
        op_id: str = "",
        replica: int = 0,
        stage: int = 0,
        family: str = "",
        invocation_id: str | None = None,
        source_ranks: Sequence[int] | frozenset[int] | None = None,
    ) -> dict[str, object]:
        """Publish the canonical JSON-safe evaluated transport receipt for this collective."""
        return publish_evaluated_transport_receipt(
            self,
            op_id=op_id,
            replica=replica,
            stage=stage,
            family=family,
            invocation_id=invocation_id,
            source_ranks=source_ranks,
        )

    def directed_pair_bytes(
        self, *, wire: bool = True, source_ranks: frozenset[int] | None = None,
    ) -> dict[PairKey, float]:
        key = "pair_bytes" if wire else "pair_payload_bytes"
        return self.directed_obligations(source_ranks=source_ranks)[key]  # type: ignore[return-value]

    def directed_port_bytes(
        self, *, wire: bool = True, source_ranks: frozenset[int] | None = None,
    ) -> dict[PortKey, float]:
        key = "port_bytes" if wire else "port_payload_bytes"
        return self.directed_obligations(source_ranks=source_ranks)[key]  # type: ignore[return-value]

    def directed_die_bytes(
        self, *, wire: bool = True, source_ranks: frozenset[int] | None = None,
    ) -> dict[tuple[int, str], float]:
        key = "die_bytes" if wire else "die_payload_bytes"
        return self.directed_obligations(source_ranks=source_ranks)[key]  # type: ignore[return-value]

    def directed_switch_bytes(
        self, *, wire: bool = True, source_ranks: frozenset[int] | None = None,
    ) -> dict[SwitchKey, float]:
        key = "switch_bytes" if wire else "switch_payload_bytes"
        return self.directed_obligations(source_ranks=source_ranks)[key]  # type: ignore[return-value]


def _normalize_receipt_groups(obs: Mapping[str, object]) -> tuple[list[list[int]], list[int]]:
    """Preserve ordered communicator rank groups alongside sorted flat participants."""
    raw_groups = obs.get("groups")
    groups_set: list[tuple[int, ...]] = []
    if isinstance(raw_groups, (list, tuple)) and raw_groups:
        for grp in raw_groups:
            if isinstance(grp, (list, tuple)) and grp:
                norm = tuple(dict.fromkeys(int(r) for r in grp))
                if norm not in groups_set:
                    groups_set.append(norm)
    if not groups_set:
        raw_single = obs.get("group") or obs.get("participants") or obs.get("ranks")
        if isinstance(raw_single, (list, tuple)) and raw_single:
            groups_set.append(tuple(dict.fromkeys(int(r) for r in raw_single)))
    groups_set.sort(key=lambda grp: (min(grp), grp))
    groups = [list(grp) for grp in groups_set]
    participants = sorted({r for grp in groups_set for r in grp})
    return groups, participants


def _build_receipt_invocation_id(
    *,
    op_id: str,
    replica: int,
    stage: int,
    group_axis: str,
    collective: str,
    communicator_id: str,
    coset_id: str,
    groups: Sequence[Sequence[int]],
) -> str:
    """Build deterministic physical invocation identity preserving distinct participant groups."""
    if groups:
        group_sig = ";".join(",".join(str(int(r)) for r in grp) for grp in groups)
        return (
            f"{op_id}|s{stage}|{group_axis}|{collective}|"
            f"{communicator_id}|{coset_id}|g:{group_sig}"
        )
    return f"{op_id}|s{stage}|r{replica}|{group_axis}|{collective}|{communicator_id}|{coset_id}"


def _json_safe_rail(raw_rail: object) -> int | str:
    if isinstance(raw_rail, int) and not isinstance(raw_rail, bool):
        return int(raw_rail)
    return str(raw_rail if raw_rail is not None else 0)


def _accumulate_resource_demand(
    target: dict,
    key,
    *,
    payload_bytes: float,
    wire_bytes: float,
    frames: int,
    capacity_bytes_per_ms: float,
    scope: str,
    rail: int | str,
    channel: str,
    kind: str,
    service_ms: float | None = None,
    service_capacity_bytes_per_ms: float | None = None,
    matched_service_ms: float | None = None,
    extra: Mapping[str, object] | None = None,
) -> None:
    """Accumulate directed wire/payload/frame demand with separated physical ceiling & service rate."""
    eff_cap = float(capacity_bytes_per_ms)
    eff_svc_cap = (
        float(service_capacity_bytes_per_ms)
        if service_capacity_bytes_per_ms is not None and float(service_capacity_bytes_per_ms) > 0.0
        else eff_cap
    )
    item_svc = (
        (wire_bytes / eff_cap)
        if eff_cap > 0.0
        else float(service_ms or 0.0)
    )
    item_matched_svc = (
        float(matched_service_ms)
        if matched_service_ms is not None
        else ((wire_bytes / eff_svc_cap) if eff_svc_cap > 0.0 else item_svc)
    )
    entry = target.get(key)
    if entry is None:
        row: dict[str, object] = dict(extra) if extra is not None else {}
        row.update({
            "bytes": wire_bytes,
            "payload_bytes": payload_bytes,
            "wire_bytes": wire_bytes,
            "frames": int(frames),
            "capacity_bytes_per_ms": eff_cap,
            "physical_capacity_bytes_per_ms": eff_cap,
            "rate_bps": eff_cap * MS_PER_S,
            "physical_rate_bps": eff_cap * MS_PER_S,
            "service_capacity_bytes_per_ms": eff_svc_cap,
            "service_rate_bps": eff_svc_cap * MS_PER_S,
            "service_ms": item_svc,
            "time_ms": item_svc,
            "matched_service_ms": item_matched_svc,
            "scope": scope,
            "rail": _json_safe_rail(rail),
            "channel": channel,
            "kind": kind,
        })
        target[key] = row
        return
    next_wire = float(entry["wire_bytes"]) + wire_bytes
    entry["payload_bytes"] = float(entry["payload_bytes"]) + payload_bytes
    entry["wire_bytes"] = next_wire
    entry["bytes"] = next_wire
    entry["frames"] = int(entry["frames"]) + int(frames)
    merged_cap = max(float(entry["capacity_bytes_per_ms"]), eff_cap)
    next_svc = (
        (next_wire / merged_cap)
        if merged_cap > 0.0
        else float(entry["service_ms"]) + item_svc
    )
    next_matched = float(entry.get("matched_service_ms", entry["service_ms"])) + item_matched_svc
    prev_svc_cap = float(entry.get("service_capacity_bytes_per_ms") or 0.0)
    if (
        prev_svc_cap > 0.0
        and eff_svc_cap == prev_svc_cap
        and matched_service_ms is None
        and math.isclose(next_matched, next_wire / prev_svc_cap, rel_tol=1e-12, abs_tol=1e-12)
    ):
        merged_svc_cap = prev_svc_cap
    elif (prev_svc_cap > 0.0 or eff_svc_cap > 0.0) and next_wire > 0.0 and next_matched > 0.0:
        merged_svc_cap = next_wire / next_matched
    else:
        merged_svc_cap = prev_svc_cap or eff_svc_cap
        if eff_svc_cap > 0.0 and merged_svc_cap > 0.0:
            merged_svc_cap = min(merged_svc_cap, eff_svc_cap)
    entry["capacity_bytes_per_ms"] = merged_cap
    entry["physical_capacity_bytes_per_ms"] = merged_cap
    entry["rate_bps"] = merged_cap * MS_PER_S
    entry["physical_rate_bps"] = merged_cap * MS_PER_S
    entry["service_capacity_bytes_per_ms"] = merged_svc_cap
    entry["service_rate_bps"] = merged_svc_cap * MS_PER_S
    entry["service_ms"] = next_svc
    entry["time_ms"] = next_svc
    entry["matched_service_ms"] = next_matched


def _normalize_source_transfer_totals(
    raw_totals: object,
    *,
    src_filter: frozenset[int] | None = None,
) -> list[dict[str, object]] | None:
    """Normalize per-source transfer wire/payload totals to JSON-safe rows."""
    if raw_totals is None or not isinstance(raw_totals, Sequence) or isinstance(raw_totals, (str, bytes)):
        return None
    merged: dict[int, dict[str, object]] = {}
    for item in raw_totals:
        if not isinstance(item, Mapping) or "source_rank" not in item:
            continue
        src_rk = int(item["source_rank"])
        if src_filter is not None and src_rk not in src_filter:
            continue
        wire_b = float(item.get("wire_bytes", item.get("bytes", 0.0)) or 0.0)
        payload_b = float(item.get("payload_bytes", wire_b) or 0.0)
        transfers = int(item.get("transfers", 1) or 0)
        row = merged.get(src_rk)
        if row is None:
            merged[src_rk] = {
                "source_rank": src_rk,
                "payload_bytes": payload_b,
                "wire_bytes": wire_b,
                "transfers": transfers,
            }
        else:
            row["payload_bytes"] = float(row["payload_bytes"]) + payload_b
            row["wire_bytes"] = float(row["wire_bytes"]) + wire_b
            row["transfers"] = int(row["transfers"]) + transfers
    return [merged[rk] for rk in sorted(merged)]


def _normalize_source_die_totals(
    raw_totals: object,
    *,
    src_filter: frozenset[int] | None = None,
) -> list[dict[str, object]] | None:
    """Normalize per-source, per-die directed wire/payload totals to JSON-safe rows."""
    if raw_totals is None or not isinstance(raw_totals, Sequence) or isinstance(raw_totals, (str, bytes)):
        return None
    merged: dict[tuple[int, int, str], dict[str, object]] = {}
    for item in raw_totals:
        if not isinstance(item, Mapping):
            continue
        if "source_rank" not in item or "rank" not in item or "direction" not in item:
            continue
        src_rk = int(item["source_rank"])
        if src_filter is not None and src_rk not in src_filter:
            continue
        rk = int(item["rank"])
        direction = str(item["direction"])
        wire_b = float(item.get("wire_bytes", item.get("bytes", 0.0)) or 0.0)
        payload_b = float(item.get("payload_bytes", wire_b) or 0.0)
        key = (src_rk, rk, direction)
        row = merged.get(key)
        if row is None:
            merged[key] = {
                "source_rank": src_rk,
                "rank": rk,
                "direction": direction,
                "wire_bytes": wire_b,
                "payload_bytes": payload_b,
            }
        else:
            row["wire_bytes"] = float(row["wire_bytes"]) + wire_b
            row["payload_bytes"] = float(row["payload_bytes"]) + payload_b
    return [merged[key] for key in sorted(merged)]


def _build_receipt_die_totals(
    obs: Mapping[str, object],
    source_die_totals: list[dict[str, object]] | None,
    *,
    src_filter: frozenset[int] | None,
    filtered_by_source_call: bool,
) -> dict[str, dict[str, object]]:
    """Build consistent per-die wire/payload totals across plans, raw dicts, and receipts."""
    die_totals: dict[str, dict[str, object]] = {}
    raw_die_wire = obs.get("die_bytes")
    raw_die_payload = obs.get("die_payload_bytes")
    use_source_dies = source_die_totals is not None and (
        (src_filter is not None and not filtered_by_source_call)
        or not isinstance(raw_die_wire, Mapping)
    )
    if use_source_dies:
        die_agg: dict[tuple[int, str], list[float]] = {}
        for entry in source_die_totals:
            dkey = (int(entry["rank"]), str(entry["direction"]))
            acc = die_agg.get(dkey)
            if acc is None:
                die_agg[dkey] = [float(entry["wire_bytes"]), float(entry["payload_bytes"])]
            else:
                acc[0] += float(entry["wire_bytes"])
                acc[1] += float(entry["payload_bytes"])
        for (rk, direction), (w_val, p_val) in sorted(die_agg.items(), key=lambda kv: str(kv[0])):
            die_totals[f"r{rk}:{direction}"] = {
                "rank": rk,
                "direction": direction,
                "wire_bytes": w_val,
                "payload_bytes": p_val,
            }
        return die_totals
    if isinstance(raw_die_wire, Mapping):
        for dkey, val in sorted(raw_die_wire.items(), key=lambda kv: str(kv[0])):
            if isinstance(dkey, tuple) and len(dkey) == TWO_RANKS:
                rk, direction = int(dkey[0]), str(dkey[1])
                p_val = (
                    float(raw_die_payload.get(dkey, val))
                    if isinstance(raw_die_payload, Mapping) else float(val)
                )
                die_totals[f"r{rk}:{direction}"] = {
                    "rank": rk,
                    "direction": direction,
                    "wire_bytes": float(val),
                    "payload_bytes": p_val,
                }
        return die_totals
    if src_filter is None:
        raw_sd = obs.get("service_demands")
        raw_dt = raw_sd.get("die_totals") if isinstance(raw_sd, Mapping) else None
        if isinstance(raw_dt, Mapping):
            for dt_key in sorted(str(k) for k in raw_dt):
                dt_item = raw_dt[dt_key]
                if isinstance(dt_item, Mapping) and "rank" in dt_item and "direction" in dt_item:
                    w_val = float(dt_item.get("wire_bytes", 0.0) or 0.0)
                    p_val = float(dt_item.get("payload_bytes", w_val) or 0.0)
                    die_totals[dt_key] = {
                        "rank": int(dt_item["rank"]),
                        "direction": str(dt_item["direction"]),
                        "wire_bytes": w_val,
                        "payload_bytes": p_val,
                    }
    return die_totals


def _normalize_source_resource_demands(
    raw_demands: object,
    *,
    src_filter: frozenset[int] | None = None,
) -> list[dict[str, object]] | None:
    """Normalize per-source, per-physical-resource demand entries to JSON-safe rows."""
    if raw_demands is None or not isinstance(raw_demands, Sequence) or isinstance(raw_demands, (str, bytes)):
        return None
    merged: dict[tuple[int, str], dict[str, object]] = {}
    for item in raw_demands:
        if not isinstance(item, Mapping):
            continue
        if "source_rank" not in item or "resource" not in item:
            continue
        src_rk = int(item["source_rank"])
        if src_filter is not None and src_rk not in src_filter:
            continue
        res_name = str(item["resource"])
        wire_b = float(item.get("wire_bytes", item.get("bytes", 0.0)) or 0.0)
        payload_b = float(item.get("payload_bytes", wire_b) or 0.0)
        raw_phys_bps = float(item.get("physical_rate_bps", 0.0) or 0.0)
        cap_bpms = float(
            item.get("physical_capacity_bytes_per_ms", 0.0)
            or (raw_phys_bps / MS_PER_S if raw_phys_bps > 0.0 else 0.0)
            or item.get("capacity_bytes_per_ms", 0.0)
            or item.get("peak_bytes_per_ms", 0.0)
            or 0.0
        )
        rate_bps = float(item.get("rate_bps", 0.0) or (cap_bpms * MS_PER_S))
        if cap_bpms <= 0.0 and rate_bps > 0.0:
            cap_bpms = rate_bps / MS_PER_S
        raw_svc_bps = float(item.get("service_rate_bps", 0.0) or 0.0)
        svc_cap_bpms = float(
            item.get("service_capacity_bytes_per_ms", 0.0)
            or (raw_svc_bps / MS_PER_S if raw_svc_bps > 0.0 else 0.0)
            or cap_bpms
        )
        raw_svc = float(item.get("service_ms", item.get("time_ms", 0.0)) or 0.0)
        raw_matched_obj = item.get("matched_service_ms")
        raw_matched = None if raw_matched_obj is None else float(raw_matched_obj)
        raw_kind = str(item.get("kind") or "")
        kind = (
            _classify_transport_resource_kind(res_name)
            if raw_kind in {"", "port"}
            else raw_kind
        )
        _accumulate_resource_demand(
            merged,
            (src_rk, res_name),
            payload_bytes=payload_b,
            wire_bytes=wire_b,
            frames=int(item.get("frames", 0) or 0),
            capacity_bytes_per_ms=cap_bpms,
            service_capacity_bytes_per_ms=svc_cap_bpms,
            scope=str(item.get("scope") or ""),
            rail=item.get("rail", 0),
            channel=str(item.get("channel") or ""),
            kind=kind,
            service_ms=raw_svc,
            matched_service_ms=raw_matched,
            extra={"source_rank": src_rk, "resource": res_name},
        )
    return [merged[key] for key in sorted(merged)]


def publish_evaluated_transport_receipt(
    source,
    *,
    op_id: str = "",
    replica: int = 0,
    stage: int = 0,
    family: str = "",
    invocation_id: str | None = None,
    group_axis: str = "",
    group_size: int = 0,
    source_ranks: Sequence[int] | frozenset[int] | None = None,
) -> dict[str, object]:
    """[Cohesive-Pipeline] Single canonical JSON-safe evaluated transport receipt publisher.

    Accepts a ``LoweredCollective``, ``BandCollectivePlan``, raw
    ``directed_obligations()`` dict, or wrapper record containing
    ``"obligations"`` / ``"plan"``. Publishes physical invocation identity,
    participant groups, represented ``source_ranks``, transfer-ledger
    ``total_wire_bytes`` (single physical wire volume — never summing
    TX+RX+switch), per-resource directed service demands, and per-source
    per-physical-resource ``source_resource_demands``.
    """
    src_filter = (
        None if source_ranks is None else frozenset(int(r) for r in source_ranks)
    )
    record: Mapping[str, object] = {}
    filtered_by_source_call = False
    if hasattr(source, "directed_obligations") and callable(source.directed_obligations):
        obs: Mapping[str, object] = source.directed_obligations(source_ranks=src_filter)
        filtered_by_source_call = src_filter is not None
    elif isinstance(source, Mapping):
        inner_obs = source.get("obligations")
        inner_plan = source.get("plan")
        if (
            src_filter is not None
            and inner_plan is not None
            and hasattr(inner_plan, "directed_obligations")
        ):
            record = source
            obs = inner_plan.directed_obligations(source_ranks=src_filter)
            filtered_by_source_call = True
        elif isinstance(inner_obs, Mapping):
            record = source
            obs = inner_obs
        elif inner_plan is not None and hasattr(inner_plan, "directed_obligations"):
            record = source
            obs = inner_plan.directed_obligations(source_ranks=src_filter)
            filtered_by_source_call = src_filter is not None
        else:
            record = source
            obs = source
    else:
        raise ModelingError(f"transport_receipt_source_unsupported:{type(source).__name__}")

    resolved_op_id = str(op_id or record.get("op_id") or obs.get("op_id") or "")
    resolved_replica = int(replica if replica != 0 else (record.get("replica", 0) or 0))
    resolved_stage = int(stage if stage != 0 else (record.get("stage", 0) or 0))
    resolved_coll = str(obs.get("collective") or record.get("family") or family or "")
    resolved_family = str(family or record.get("family") or resolved_coll)
    resolved_algo = str(obs.get("algorithm") or record.get("algorithm") or "")
    resolved_axis = str(group_axis or record.get("group_axis") or obs.get("group_axis") or "")
    groups, participants = _normalize_receipt_groups(obs)
    resolved_size = int(
        group_size
        or record.get("group_size")
        or obs.get("group_size")
        or (max((len(g) for g in groups), default=0))
    )
    resolved_comm = str(obs.get("communicator_id") or record.get("communicator_id") or resolved_op_id)
    resolved_coset = str(obs.get("coset_id") or record.get("coset_id") or "")
    resolved_inv = (
        str(invocation_id)
        if invocation_id
        else str(record.get("invocation_id") or obs.get("invocation_id") or _build_receipt_invocation_id(
            op_id=resolved_op_id,
            replica=resolved_replica,
            stage=resolved_stage,
            group_axis=resolved_axis,
            collective=resolved_coll,
            communicator_id=resolved_comm,
            coset_id=resolved_coset,
            groups=groups,
        ))
    )

    source_resource_demands = _normalize_source_resource_demands(
        obs.get("source_resource_demands"),
        src_filter=None if filtered_by_source_call else src_filter,
    )
    source_transfer_totals = _normalize_source_transfer_totals(
        obs.get("source_transfer_totals"),
        src_filter=None if filtered_by_source_call else src_filter,
    )
    source_die_totals = _normalize_source_die_totals(
        obs.get("source_die_totals"),
        src_filter=None if filtered_by_source_call else src_filter,
    )
    refiltered_raw = (
        src_filter is not None
        and not filtered_by_source_call
        and source_resource_demands is not None
    )
    if refiltered_raw:
        rebuilt_resources: dict[str, dict[str, object]] = {}
        for entry in source_resource_demands:
            _accumulate_resource_demand(
                rebuilt_resources,
                str(entry["resource"]),
                payload_bytes=float(entry["payload_bytes"]),
                wire_bytes=float(entry["wire_bytes"]),
                frames=int(entry["frames"]),
                capacity_bytes_per_ms=float(entry["capacity_bytes_per_ms"]),
                service_capacity_bytes_per_ms=float(entry.get("service_capacity_bytes_per_ms", entry["capacity_bytes_per_ms"])),
                scope=str(entry["scope"]),
                rail=entry["rail"],
                channel=str(entry["channel"]),
                kind=str(entry["kind"]),
                service_ms=float(entry["service_ms"]),
                matched_service_ms=float(entry.get("matched_service_ms", entry["service_ms"])),
            )
        raw_resources: object = rebuilt_resources
    else:
        raw_resources = obs.get("resources")

    resources: dict[str, dict[str, object]] = {}
    tx_ports: dict[str, dict[str, object]] = {}
    rx_ports: dict[str, dict[str, object]] = {}
    switches: dict[str, dict[str, object]] = {}
    pairs: dict[str, dict[str, object]] = {}
    dies: dict[str, dict[str, object]] = {}
    links: dict[str, dict[str, object]] = {}
    bound_ms = 0.0
    service_bound_ms = 0.0
    dominant_resource: str | None = None

    if isinstance(raw_resources, Mapping):
        for res_name in sorted(str(k) for k in raw_resources):
            item = raw_resources[res_name]
            if not isinstance(item, Mapping):
                continue
            wire_b = float(item.get("wire_bytes", item.get("bytes", 0.0)) or 0.0)
            payload_b = float(item.get("payload_bytes", wire_b) or 0.0)
            raw_phys_bps = float(item.get("physical_rate_bps", 0.0) or 0.0)
            cap_bpms = float(
                item.get("physical_capacity_bytes_per_ms", 0.0)
                or (raw_phys_bps / MS_PER_S if raw_phys_bps > 0.0 else 0.0)
                or item.get("capacity_bytes_per_ms", 0.0)
                or item.get("peak_bytes_per_ms", 0.0)
                or 0.0
            )
            rate_bps = float(item.get("rate_bps", 0.0) or (cap_bpms * MS_PER_S))
            if cap_bpms <= 0.0 and rate_bps > 0.0:
                cap_bpms = rate_bps / MS_PER_S
            phys_rate_bps = cap_bpms * MS_PER_S if cap_bpms > 0.0 else rate_bps
            raw_svc_bps = float(item.get("service_rate_bps", 0.0) or 0.0)
            svc_cap_bpms = float(
                item.get("service_capacity_bytes_per_ms", 0.0)
                or (raw_svc_bps / MS_PER_S if raw_svc_bps > 0.0 else 0.0)
                or cap_bpms
            )
            svc_rate_bps = svc_cap_bpms * MS_PER_S if svc_cap_bpms > 0.0 else phys_rate_bps
            svc_ms = (
                (wire_b / cap_bpms)
                if cap_bpms > 0.0
                else float(item.get("service_ms", item.get("time_ms", 0.0)) or 0.0)
            )
            raw_matched_item = item.get("matched_service_ms")
            matched_svc_ms = (
                float(raw_matched_item)
                if raw_matched_item is not None
                else ((wire_b / svc_cap_bpms) if svc_cap_bpms > 0.0 else svc_ms)
            )
            raw_kind = str(item.get("kind") or "")
            kind = (
                _classify_transport_resource_kind(res_name)
                if raw_kind in {"", "port"}
                else raw_kind
            )
            row: dict[str, object] = {
                "bytes": wire_b,
                "payload_bytes": payload_b,
                "wire_bytes": wire_b,
                "frames": int(item.get("frames", 0) or 0),
                "capacity_bytes_per_ms": cap_bpms,
                "physical_capacity_bytes_per_ms": cap_bpms,
                "rate_bps": phys_rate_bps,
                "physical_rate_bps": phys_rate_bps,
                "service_capacity_bytes_per_ms": svc_cap_bpms,
                "service_rate_bps": svc_rate_bps,
                "service_ms": svc_ms,
                "time_ms": svc_ms,
                "matched_service_ms": matched_svc_ms,
                "scope": str(item.get("scope") or ""),
                "rail": _json_safe_rail(item.get("rail", 0)),
                "channel": str(item.get("channel") or ""),
                "kind": kind,
            }
            resources[res_name] = row
            if kind == "tx_port":
                tx_ports[res_name] = row
            elif kind == "rx_port":
                rx_ports[res_name] = row
            elif kind == "switch":
                switches[res_name] = row
            elif kind == "pair":
                pairs[res_name] = row
            elif kind in {"die_injection", "sdma_flow"}:
                dies[res_name] = row
            else:
                links[res_name] = row
            if svc_ms > bound_ms or (dominant_resource is None and wire_b > 0.0):
                bound_ms = svc_ms
                dominant_resource = res_name
            if matched_svc_ms > service_bound_ms:
                service_bound_ms = matched_svc_ms

    if not resources and not refiltered_raw:
        bound_ms = float(obs.get("bound_ms", obs.get("max_resource_service_ms", 0.0)) or 0.0)
        service_bound_ms = float(obs.get("service_bound_ms", obs.get("max_matched_service_ms", bound_ms)) or 0.0)

    raw_src_ranks = obs.get("source_ranks")
    if isinstance(raw_src_ranks, (list, tuple, set, frozenset)):
        resolved_source_ranks = sorted({int(r) for r in raw_src_ranks})
    elif source_resource_demands:
        resolved_source_ranks = sorted({int(e["source_rank"]) for e in source_resource_demands})
    else:
        resolved_source_ranks = list(participants)
    if src_filter is not None:
        resolved_source_ranks = [r for r in resolved_source_ranks if r in src_filter]

    die_totals = _build_receipt_die_totals(
        obs,
        source_die_totals,
        src_filter=src_filter,
        filtered_by_source_call=filtered_by_source_call,
    )

    total_payload = float(obs.get("total_payload_bytes", 0.0) or 0.0)
    total_wire = float(obs.get("total_wire_bytes", 0.0) or 0.0)
    if refiltered_raw and set(resolved_source_ranks) < set(participants):
        if source_transfer_totals is not None:
            total_payload = math.fsum(float(e["payload_bytes"]) for e in source_transfer_totals)
            total_wire = math.fsum(float(e["wire_bytes"]) for e in source_transfer_totals)
        elif not source_resource_demands:
            total_payload = 0.0
            total_wire = 0.0
        else:
            # Deduplicate one transfer's TX-port/pair/switch projections per (source, scope, rail, channel)
            # while never dropping pair-only channels alongside TX-port channels.
            by_bucket: dict[tuple[int, str, int | str, str], dict[str, list[dict[str, object]]]] = {}
            for entry in source_resource_demands:
                bkey = (
                    int(entry["source_rank"]),
                    str(entry["scope"]),
                    entry["rail"],
                    str(entry["channel"]),
                )
                by_bucket.setdefault(bkey, {}).setdefault(str(entry["kind"]), []).append(entry)
            payload_terms: list[float] = []
            wire_terms: list[float] = []
            for kinds_map in by_bucket.values():
                chosen = (
                    kinds_map.get("tx_port")
                    or kinds_map.get("pair")
                    or kinds_map.get("switch")
                    or kinds_map.get("link")
                    or ()
                )
                for item in chosen:
                    payload_terms.append(float(item["payload_bytes"]))
                    wire_terms.append(float(item["wire_bytes"]))
            total_payload = math.fsum(payload_terms)
            total_wire = math.fsum(wire_terms)
    scopes = [str(s) for s in (obs.get("scopes") or ())]
    rails = [_json_safe_rail(r) for r in (obs.get("rails") or ())]

    receipt: dict[str, object] = {
        "schema": EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
        "op_id": resolved_op_id,
        "replica": resolved_replica,
        "stage": resolved_stage,
        "invocation_id": resolved_inv,
        "family": resolved_family,
        "collective": resolved_coll,
        "algorithm": resolved_algo,
        "communicator_id": resolved_comm,
        "coset_id": resolved_coset,
        "group_axis": resolved_axis,
        "group_size": resolved_size,
        "groups": groups,
        "participants": participants,
        "source_ranks": resolved_source_ranks,
        "scopes": scopes,
        "rails": rails,
        "total_payload_bytes": total_payload,
        "total_wire_bytes": total_wire,
        "bound_ms": bound_ms,
        "max_resource_service_ms": bound_ms,
        "service_bound_ms": service_bound_ms,
        "dominant_resource": dominant_resource,
        "resources": resources,
        "service_demands": {
            "tx_ports": tx_ports,
            "rx_ports": rx_ports,
            "switches": switches,
            "pairs": pairs,
            "dies": dies,
            "links": links,
            "die_totals": die_totals,
        },
    }
    if source_resource_demands is not None or not resources:
        receipt["source_resource_demands"] = (
            source_resource_demands if source_resource_demands is not None else []
        )
    if source_transfer_totals is not None:
        receipt["source_transfer_totals"] = source_transfer_totals
    if source_die_totals is not None:
        receipt["source_die_totals"] = source_die_totals
    return receipt


def _normalize_collective_name(call) -> str:
    if isinstance(call, str):
        name = call.strip().lower()
    elif isinstance(call, Mapping):
        name = str(call.get("collective") or call.get("family") or "").strip().lower()
    else:
        meta = dict(getattr(call, "metadata", ()) or ())
        name = str(meta.get("collective") or getattr(call, "family", "")).strip().lower()
    aliases = {
        "all_reduce": "allreduce",
        "hcclallreduce": "allreduce",
        "all_gather": "allgather",
        "hcclallgather": "allgather",
        "reducescatter": "reduce_scatter",
        "hcclreducescatter": "reduce_scatter",
        "all_to_all": "alltoall",
        "hcclalltoall": "alltoall",
        "all_to_all_v": "alltoallv",
        "hcclalltoallv": "alltoallv",
    }
    name = aliases.get(name, name)
    if name not in SUPPORTED_COLLECTIVES:
        raise ModelingError(f"collective_protocol_call_unsupported:{name}")
    return name


def _normalize_group(actual_group: Sequence[int]) -> tuple[int, ...]:
    group = tuple(int(rank) for rank in actual_group)
    if not group or len(set(group)) != len(group):
        raise ModelingError("collective_protocol_group_invalid")
    return group


def _infer_group_scope(group: tuple[int, ...], topology) -> str:
    if len(group) <= 1:
        return "package"
    if hasattr(topology, "scope_for_group"):
        return topology.scope_for_group(group)
    nodes = {topology.location(rank)["node"] for rank in group}
    if len(nodes) > 1:
        return "cross_node"
    pkgs = {(topology.location(rank)["node"], topology.location(rank)["package"])
            for rank in group}
    return "package" if len(pkgs) == 1 else "node"


def _link_bands(topology, link) -> tuple[CollectiveBandSpec, ...]:
    if hasattr(topology, "link_protocol_bands"):
        return tuple(topology.link_protocol_bands(link.name))
    return tuple(getattr(link, "protocol_bands", ()))


def _candidate_bands(
    group: tuple[int, ...],
    topology,
    scope: str,
    *,
    rail_id: int | str | None = None,
) -> tuple[CollectiveBandSpec, ...]:
    collected: list[CollectiveBandSpec] = []
    seen_ids: set[int] = set()
    if len(group) >= TWO_RANKS:
        for index in range(len(group)):
            src = group[index]
            dst = group[(index + 1) % len(group)]
            if src == dst:
                continue
            try:
                path = (
                    topology.route(src, dst, rail_id=rail_id)
                    if rail_id is not None else topology.route(src, dst)
                )
            except ValueError:
                continue
            for link_name, _, _ in path:
                link = topology.links.get(link_name)
                if link is None:
                    continue
                for band in _link_bands(topology, link):
                    if id(band) not in seen_ids:
                        seen_ids.add(id(band))
                        collected.append(band)
    if not collected:
        for link in topology.links.values():
            if topology.link_scope(link.name) != scope and scope != "any":
                continue
            if (
                rail_id is not None
                and hasattr(topology, "link_rail")
                and topology.link_rail(link.name) != rail_id
            ):
                continue
            for band in _link_bands(topology, link):
                if id(band) not in seen_ids:
                    seen_ids.add(id(band))
                    collected.append(band)
    return tuple(collected)


def _package_partition(group: tuple[int, ...], topology) -> tuple[tuple[int, ...], ...]:
    """Partition ``group`` into equal-sized multi-die packages if uniform."""
    if not hasattr(topology, "_package_key") or len(group) < TWO_RANKS * TWO_RANKS:
        return ()
    by_pkg: dict[tuple[int, int], list[int]] = {}
    for rank in group:
        by_pkg.setdefault(topology._package_key(rank), []).append(rank)
    if len(by_pkg) < TWO_RANKS:
        return ()
    sizes = {len(members) for members in by_pkg.values()}
    if len(sizes) != 1 or next(iter(sizes)) < TWO_RANKS:
        return ()
    return tuple(tuple(members) for members in by_pkg.values())


def _hcomm_algorithm(fabric, collective, ranks, size, expansion, *, is_multi_package=False):
    """Select the modeled HCOMM Op-Base SUM paths from the vol. 8 source revision."""
    if fabric == "hccs_k8" and expansion in (None, "aiv"):
        if collective == "allreduce":
            return "small_count_mesh" if size < A2_SMALL_COUNT_BYTES else "mesh"
        if collective in {"allgather", "reduce_scatter"}:
            return "mesh"
        if collective == "alltoall":
            return "direct_mesh"
    if fabric in {"hccs_sw", "hccs_optical"}:
        if expansion == "nhr":
            return "nhr"
        if expansion is None and is_multi_package and collective in {"allreduce", "allgather", "reduce_scatter"}:
            if collective == "allgather" and ranks >= HIERARCHICAL_2D_MIN_RANKS:
                return "hierarchical_2d"
            logical_size = size * float(ranks) if collective == "allgather" else size
            if logical_size >= MID_BAND_UPPER_EXCLUSIVE:
                return "double_ring"
            if collective == "allreduce":
                return "one_shot_mesh"
            if collective == "reduce_scatter":
                return "mesh"
            if collective == "allgather":
                return "hierarchical_2d"
        if collective in {"alltoall", "alltoallv"} and (
            expansion is None or (fabric == "hccs_optical" and expansion == "aiv")
        ):
            return "direct_mesh"
        if collective == "allreduce" and expansion in (None, "aiv", "aicpu"):
            aiv = size <= A3_AIV_NODE_BYTES if ranks <= K8_RANKS else size < A3_AIV_POD_BYTES
            if aiv and expansion != "aicpu":
                return "one_shot_mesh"
            return "mesh" if ranks & (ranks - 1) else "nhr"
        if fabric == "hccs_sw" and collective == "reduce_scatter" and expansion in (None, "aicpu"):
            if size <= A3_RS_MESH_BYTES:
                return "mesh"
            if size <= A3_RS_LARGE_MESH_BYTES:
                return "chunked_mesh"
            return "ring"
        if fabric == "hccs_optical" and collective in {"allgather", "reduce_scatter"} and expansion == "aiv":
            return "mesh"
    if fabric in {"ub_mesh", "ub_superpod"}:
        if collective == "allreduce":
            if expansion in (None, "ccu_ms"):
                return "one_shot_mesh" if size <= ranks * A5_CCU_ONE_SHOT_SHARD_BYTES else "mesh"
            if expansion == "ccu_sched":
                return "mesh"
            if expansion == "aicpu":
                if size <= A5_AICPU_ONE_SHOT_BYTES:
                    return "one_shot_mesh"
                if size * K8_RANKS > A5_AICPU_ALLREDUCE_CHUNK_BYTES * ranks ** 2:
                    return "chunked_two_shot_mesh"
                return "two_shot_mesh"
        if collective in {"allgather", "reduce_scatter"} and expansion in (None, "ccu_ms", "ccu_sched"):
            return "mesh"
        if collective in {"alltoall", "alltoallv"} and expansion in (None, "ccu_ms", "ccu_sched"):
            return "direct_mesh"
        if collective == "reduce_scatter" and expansion == "aicpu":
            return ("chunked_mesh" if size * K8_RANKS ** 2 > A5_AICPU_RS_CHUNK_BYTES * ranks ** 2
                    else "mesh")
    return None


def _match_candidate_bands(
    candidates: tuple[CollectiveBandSpec, ...],
    *,
    collective: str,
    group_len: int,
    payload: float,
    stack_key: str,
    scope: str,
    exp_key: str | None,
    is_multi_pkg: bool,
) -> tuple[list[tuple[tuple[int, int, int, int], CollectiveBandSpec]], int | None]:
    matches: list[tuple[tuple[int, int, int, int], CollectiveBandSpec]] = []
    physical_limit = None
    for band in candidates:
        if band.collective not in (collective, "all"):
            continue
        if band.stack_id not in (stack_key, "default"):
            continue
        if band.topology_scope not in (scope, "any"):
            continue
        if not band.matches_payload(payload):
            continue
        fabric = band.protocol.rsplit("_", 1)[0]
        algorithm = None
        if (
            band.algorithm in _HCOMM_REFINABLE_ALGORITHMS
            and (band.collective == "all" or exp_key in _HCOMM_EXPANSIONS)
            and (exp_key in (None, "concurrent") or exp_key in _HCOMM_EXPANSIONS)
        ):
            spec_exp = None if exp_key == "concurrent" else _HCOMM_EXPANSIONS.get(exp_key)
            algorithm = _hcomm_algorithm(
                fabric, collective, group_len, payload, spec_exp,
                is_multi_package=is_multi_pkg,
            )
        if (algorithm or band.algorithm) == "hierarchical_2d" and not is_multi_pkg:
            algorithm = "double_ring"
        explicit_executor = exp_key in _HCOMM_EXPANSIONS and algorithm is not None
        band_exp_matches = (
            exp_key is None
            or band.expansion_mode in (exp_key, "*")
            or explicit_executor
        )
        if not band_exp_matches:
            continue
        limit = _PHYSICAL_BAND_LIMITS.get(fabric)
        if limit is not None and group_len > limit:
            physical_limit = limit
            continue
        group_max = min(band.group_max, limit) if limit is not None else band.group_max
        if not band.group_min <= group_len <= group_max:
            continue
        specificity = (
            1 if band.collective == collective else 0,
            1 if band.stack_id == stack_key else 0,
            1 if band.topology_scope == scope else 0,
            1 if (exp_key is not None and band.expansion_mode == exp_key) else 0,
        )
        if group_max != band.group_max or algorithm is not None:
            band = replace(band, group_max=group_max, algorithm=algorithm or band.algorithm,
                           expansion_mode=exp_key if explicit_executor else band.expansion_mode)
        matches.append((specificity, band))
    return matches, physical_limit


def _apply_collective_algorithm(
    band: CollectiveBandSpec, collective_algorithm: str | None,
) -> CollectiveBandSpec:
    """Apply an explicit supported collective algorithm override to a selected band."""
    if collective_algorithm is None:
        return band
    algo_key = str(collective_algorithm).strip().lower()
    if not algo_key:
        return band
    if algo_key not in SUPPORTED_BAND_ALGORITHMS:
        raise ModelingError(f"collective_band_algorithm_unsupported:{collective_algorithm}")
    if algo_key == str(band.algorithm).strip().lower():
        return band
    return replace(band, algorithm=algo_key)


def select_band(
    call,
    actual_group: Sequence[int],
    topology,
    api_bytes_per_rank: int | float,
    stack: str = "default",
    *,
    expansion_mode: str | None = None,
    rail_id: int | str | None = None,
    collective_algorithm: str | None = None,
) -> CollectiveBandSpec:
    """Select the unique matching ``CollectiveBandSpec`` for a collective call."""
    collective = _normalize_collective_name(call)
    group = _normalize_group(actual_group)
    if (isinstance(api_bytes_per_rank, bool)
            or not isinstance(api_bytes_per_rank, (int, float))
            or not math.isfinite(float(api_bytes_per_rank))
            or float(api_bytes_per_rank) < 0):
        raise ModelingError(f"collective_api_bytes_invalid:{api_bytes_per_rank}")
    payload = float(api_bytes_per_rank)
    stack_key = str(stack or "default").strip() or "default"
    if expansion_mode is None and topology.runtime_env is not None:
        expansion_mode = topology.runtime_env.hccl_op_expansion_mode
    exp_key = (None if expansion_mode is None
               else str(expansion_mode).strip().lower() or None)
    scope = _infer_group_scope(group, topology)
    candidates = _candidate_bands(group, topology, scope, rail_id=rail_id)
    is_multi_pkg = bool(_package_partition(group, topology))

    matches, physical_limit = _match_candidate_bands(
        candidates, collective=collective, group_len=len(group), payload=payload,
        stack_key=stack_key, scope=scope, exp_key=exp_key, is_multi_pkg=is_multi_pkg,
    )
    if not matches and exp_key in _PROCESS_ADVISORY_EXPANSIONS:
        advisory_candidates = tuple(
            band for band in candidates if band.expansion_mode not in _PROCESS_ADVISORY_EXPANSIONS
        )
        matches, physical_limit = _match_candidate_bands(
            advisory_candidates, collective=collective, group_len=len(group), payload=payload,
            stack_key=stack_key, scope=scope, exp_key=None, is_multi_pkg=is_multi_pkg,
        )

    if not matches:
        if physical_limit is not None:
            raise ModelingError(f"collective_band_group_exceeds_physical_topology:{len(group)}>{physical_limit}")
        raise ModelingError(
            f"collective_band_missing:{collective}:scope={scope}:"
            f"group={len(group)}:bytes={int(payload)}:stack={stack_key}"
            + (f":expansion={exp_key}" if exp_key else "")
            + (f":rail={rail_id}" if rail_id is not None else "")
        )
    best_rank = max(score for score, _ in matches)
    winners = [band for score, band in matches if score == best_rank]
    unique_winners = list(dict.fromkeys(winners))
    if len(unique_winners) > 1:
        raise ModelingError(
            f"collective_band_ambiguous:{collective}:scope={scope}:"
            f"bytes={int(payload)}:count={len(unique_winners)}"
        )
    return _apply_collective_algorithm(unique_winners[0], collective_algorithm)


def frame_wire_bytes(
    payload_bytes: int | float, band: CollectiveBandSpec
) -> tuple[int, int | float]:
    """Compute ``(frame_count, wire_bytes)`` under ``band`` MTU + framing policy."""
    is_exact_int = type(payload_bytes) is int
    if is_exact_int:
        if payload_bytes <= 0:
            return 0, 0
        exact: int | None = payload_bytes
        payload = float(payload_bytes)
    else:
        payload = float(payload_bytes)
        if payload <= 0.0:
            return 0, 0.0
        exact = int(payload) if payload.is_integer() else None
    pbf = int(band.payload_bytes_per_frame)
    wbf = int(band.wire_bytes_per_frame)
    if exact is not None:
        frames = (exact + pbf - 1) // pbf
    else:
        frames = max(1, math.ceil(payload / float(pbf) - 1e-12))
    policy = getattr(band, "short_final_frame_policy", "exact_plus_header")
    if policy == "pad_full_frame":
        total = frames * wbf
        return frames, total if is_exact_int else float(total)
    if policy != "exact_plus_header":
        raise ModelingError(f"collective_band_short_final_frame_policy_invalid:{policy}")
    header_per_frame = max(0, wbf - pbf)
    if exact is not None:
        total = exact + frames * header_per_frame
        return frames, total if is_exact_int else float(total)
    return frames, float(payload + frames * header_per_frame)


def _validate_nonneg_int_seq(seq: Sequence[int], size: int, label: str) -> tuple[int, ...]:
    if len(seq) != size:
        raise ModelingError(f"alltoallv_{label}_length_invalid:{len(seq)}!={size}")
    parsed: list[int] = []
    for val in seq:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ModelingError(f"alltoallv_{label}_entry_invalid:{val}")
        parsed.append(val)
    return tuple(parsed)


def _validate_alltoallv_inputs(
    peer_matrix: Sequence[Sequence[int]] | None,
    size: int,
    api_bytes: float,
    send_splits: Sequence[int] | None,
    recv_splits: Sequence[int] | None,
) -> tuple[tuple[int, ...], ...]:
    if peer_matrix is None:
        raise ModelingError("alltoallv_requires_explicit_integer_peer_matrix")
    if len(peer_matrix) != size:
        raise ModelingError(f"alltoallv_peer_matrix_shape_invalid:{len(peer_matrix)}!={size}")
    rows: list[tuple[int, ...]] = []
    for row_index, row in enumerate(peer_matrix):
        if len(row) != size:
            raise ModelingError(f"alltoallv_peer_matrix_row_invalid:{row_index}:{len(row)}!={size}")
        parsed_row: list[int] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ModelingError(f"alltoallv_peer_matrix_entry_invalid:{value}")
            parsed_row.append(value)
        rows.append(tuple(parsed_row))
    matrix = tuple(rows)
    row_sums = tuple(sum(row) for row in matrix)
    col_sums = tuple(sum(matrix[r][c] for r in range(size)) for c in range(size))
    if send_splits is not None:
        declared_send = _validate_nonneg_int_seq(send_splits, size, "send_splits")
        if row_sums != declared_send:
            raise ModelingError(f"alltoallv_send_splits_mismatch:{row_sums}!={declared_send}")
    if recv_splits is not None:
        declared_recv = _validate_nonneg_int_seq(recv_splits, size, "recv_splits")
        if col_sums != declared_recv:
            raise ModelingError(f"alltoallv_recv_splits_mismatch:{col_sums}!={declared_recv}")
    total_matrix = sum(row_sums)
    if api_bytes == 0.0 and total_matrix > 0:
        raise ModelingError(f"alltoallv_api_bytes_zero_with_nonzero_matrix:{total_matrix}")
    if api_bytes > 0.0 and total_matrix == 0:
        raise ModelingError(f"alltoallv_api_bytes_nonzero_with_zero_matrix:{api_bytes}")
    if total_matrix > 0 and send_splits is not None:
        mean_send = total_matrix / float(size)
        valid_api = (
            math.isclose(api_bytes, float(max(row_sums)), rel_tol=1e-9, abs_tol=1e-6)
            or math.isclose(api_bytes, mean_send, rel_tol=1e-9, abs_tol=1e-6)
            or math.isclose(api_bytes, float(total_matrix), rel_tol=1e-9, abs_tol=1e-6)
        )
        if not valid_api:
            raise ModelingError(f"alltoallv_api_bytes_splits_mismatch:{api_bytes}")
    return matrix


def _resolve_element_bytes(call, dtype: str | None = None) -> int:
    """Resolve positive integer element width for shard alignment (default 1 B)."""
    raw_dtype = dtype
    if not raw_dtype:
        if isinstance(call, Mapping):
            raw_dtype = call.get("dtype")
        elif not isinstance(call, str):
            raw_dtype = getattr(call, "dtype", None)
            if not raw_dtype:
                meta = dict(getattr(call, "metadata", ()) or ())
                raw_dtype = meta.get("dtype") or meta.get("payload_dtype")
    if not raw_dtype:
        return 1
    try:
        width = float(dtype_bytes(str(raw_dtype)))
    except ModelingError:
        return 1
    return int(width) if width >= 1.0 and width.is_integer() else 1


def _build_transfer(
    phase_name: str, round_index: int, source: int, destination: int,
    payload_bytes: int | float, band: CollectiveBandSpec, topology,
    *, slice_index: int = 0, lane_index: int = 0, rail_id: int | str | None = None,
) -> LoweredTransfer:
    if int(source) == int(destination):
        raise ModelingError(f"lowered_transfer_self_send:{source}")
    frames, wire_bytes = frame_wire_bytes(payload_bytes, band)
    path = (
        topology.route(source, destination, rail_id=rail_id)
        if rail_id is not None else topology.route(source, destination)
    )
    hops = tuple(topology.lowered_hop(link, src, dst) for link, src, dst in path)
    flow_caps = [hop.flow_cap_bytes_per_ms for hop in hops if hop.flow_cap_bytes_per_ms is not None]
    return LoweredTransfer(
        phase_name=phase_name, round_index=round_index,
        source=int(source), destination=int(destination),
        payload_bytes=float(payload_bytes), frames=frames,
        wire_bytes=float(wire_bytes), hops=hops,
        slice_index=int(slice_index),
        flow_cap_bytes_per_ms=min(flow_caps) if flow_caps else None,
        lane_index=int(lane_index),
    )


def _subgroup_mesh_transfers(
    phase_name: str, subgroups: Sequence[tuple[int, ...]],
    shards_by_group: Sequence[tuple[float, ...]],
    band: CollectiveBandSpec, topology, per_rank_payload: dict[int, float],
    *, slice_index: int, by_destination: bool, rail_id: int | str | None = None,
) -> list[LoweredTransfer]:
    out: list[LoweredTransfer] = []
    for sub, sub_shards in zip(subgroups, shards_by_group):
        for s_idx, src in enumerate(sub):
            for d_idx, dst in enumerate(sub):
                if src == dst:
                    continue
                amount = sub_shards[d_idx if by_destination else s_idx]
                if amount <= 0.0:
                    continue
                per_rank_payload[src] += amount
                out.append(_build_transfer(
                    phase_name, 0, src, dst, amount, band, topology,
                    slice_index=slice_index, rail_id=rail_id,
                ))
    return out


def _lower_hierarchical_2d(
    collective: str, group: tuple[int, ...], api_bytes: float,
    shards: tuple[float, ...],
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *, element_bytes: int = 1, rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    """Lower 2-level intra-package SIO + inter-package HCCS_SW pipelined hierarchy."""
    pkgs = _package_partition(group, topology)
    if not pkgs:
        return ()
    n_pkg, n_die = len(pkgs), len(pkgs[0])
    inter_groups = tuple(tuple(pkg[slot] for pkg in pkgs) for slot in range(n_die))
    shard_by_rank = {rank: float(shards[idx]) for idx, rank in enumerate(group)}
    logical_bytes = math.fsum(shard_by_rank.values())
    if logical_bytes <= 0.0:
        logical_bytes = api_bytes * float(len(group)) if collective == "allgather" else api_bytes
    n_slices = min(
        HIERARCHICAL_2D_MAX_SLICES,
        max(1, math.ceil(logical_bytes / float(HIERARCHICAL_2D_SLICE_BYTES))),
    )
    rank_slices: list[list[tuple[float, ...]]] = []
    for pkg in pkgs:
        pkg_rank_slices: list[tuple[float, ...]] = []
        for rank in pkg:
            r_bytes = _snap_integral_bytes(shard_by_rank[rank])
            r_q = (
                int(element_bytes)
                if element_bytes > 1 and r_bytes.is_integer() and int(r_bytes) % int(element_bytes) == 0
                else 1
            )
            pkg_rank_slices.append(_integer_shards(r_bytes, n_slices, quantum=r_q))
        rank_slices.append(pkg_rank_slices)
    if collective == "allreduce":
        stage_names = ("intra_rs", "inter_rs", "inter_ag", "intra_ag")
    elif collective == "allgather":
        stage_names = ("intra_ag", "inter_ag")
    else:
        stage_names = ("inter_rs", "intra_rs")
    stage_transfers: dict[str, list[LoweredTransfer]] = {name: [] for name in stage_names}
    for s_idx in range(n_slices):
        by_pkg = tuple(
            tuple(rank_slices[p][slot][s_idx] for slot in range(n_die))
            for p in range(n_pkg)
        )
        if not any(amt > 0.0 for pkg_row in by_pkg for amt in pkg_row):
            continue
        if collective == "allreduce":
            slot_totals = tuple(
                math.fsum(by_pkg[p][slot] for p in range(n_pkg))
                for slot in range(n_die)
            )
            leaf_by_slot = tuple(
                tuple(by_pkg[p][slot] for p in range(n_pkg))
                for slot in range(n_die)
            )
            specs = (
                ("intra_rs", pkgs, (slot_totals,) * n_pkg, True),
                ("inter_rs", inter_groups, leaf_by_slot, True),
                ("inter_ag", inter_groups, leaf_by_slot, False),
                ("intra_ag", pkgs, (slot_totals,) * n_pkg, False),
            )
        elif collective == "allgather":
            pkg_totals = tuple(math.fsum(pkg_row) for pkg_row in by_pkg)
            specs = (
                ("intra_ag", pkgs, by_pkg, False),
                ("inter_ag", inter_groups, (pkg_totals,) * n_die, False),
            )
        else:
            pkg_totals = tuple(math.fsum(pkg_row) for pkg_row in by_pkg)
            specs = (
                ("inter_rs", inter_groups, (pkg_totals,) * n_die, True),
                ("intra_rs", pkgs, by_pkg, True),
            )
        for s_name, subgroups, group_shards, by_dst in specs:
            stage_transfers[s_name].extend(_subgroup_mesh_transfers(
                s_name, subgroups, group_shards, band, topology, per_rank_payload,
                slice_index=s_idx, by_destination=by_dst, rail_id=rail_id,
            ))
    return tuple(
        LoweredPhase(
            s_name, 1, _fold_interior_slices(stage_transfers[s_name], n_slices), phase_startup,
            pipelined_slices=n_slices > 1,
        )
        for s_name in stage_names
    )


def _fold_interior_slices(transfers: Sequence[LoweredTransfer], count: int) -> tuple[LoweredTransfer, ...]:
    if count <= 4:
        return tuple(transfers)
    prolog: list[LoweredTransfer] = []
    steady: dict[tuple[int, int], LoweredTransfer] = {}
    epilog: list[LoweredTransfer] = []
    for transfer in transfers:
        if transfer.slice_index == 0:
            prolog.append(transfer)
        elif transfer.slice_index == count - 1:
            epilog.append(transfer)
        else:
            key = transfer.source, transfer.destination
            first = steady.get(key)
            steady[key] = replace(transfer, slice_index=1) if first is None else replace(
                first,
                payload_bytes=first.payload_bytes + transfer.payload_bytes,
                wire_bytes=first.wire_bytes + transfer.wire_bytes,
                frames=first.frames + transfer.frames,
            )
    return (*prolog, *steady.values(), *epilog)


def _snap_integral_bytes(value: float) -> float:
    nearest = round(value)
    if math.isclose(value, nearest, rel_tol=1e-12, abs_tol=1e-9):
        return float(nearest)
    return float(value)


def _integer_shards(total_bytes: float, parts: int, *, quantum: int = 1) -> tuple[float, ...]:
    """Partition ``total_bytes`` into exact integer ``quantum``-byte shards when integral."""
    snapped = _snap_integral_bytes(total_bytes)
    if snapped.is_integer():
        total_int = int(snapped)
        step = int(quantum) if quantum > 1 and total_int % int(quantum) == 0 else 1
        base, rem = divmod(total_int // step, parts)
        return tuple(float((base + (1 if idx < rem else 0)) * step) for idx in range(parts))
    even = total_bytes / float(parts)
    return (even,) * parts


def _lower_mesh(
    collective: str, group: tuple[int, ...], api_bytes: float,
    shards: tuple[float, ...], alg: str, phase_names: tuple[str, ...],
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *, element_bytes: int = 1, rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    count = len(group)
    single_exchange = collective == "allreduce" and (
        alg in {"one_shot_mesh", "small_count_mesh"} or (alg == "direct" and count == TWO_RANKS)
    )
    if single_exchange:
        phase_names = ("direct" if alg == "direct" else "all_exchange",)
    phases = []
    for pname in phase_names:
        rounds = count - 1 if pname == "reduce_scatter" and alg.startswith("chunked_") else 1
        transfers: list[LoweredTransfer] = []
        for s_idx, src in enumerate(group):
            for d_idx, dst in enumerate(group):
                if src == dst:
                    continue
                if single_exchange:
                    total_amt = api_bytes
                elif collective == "allgather":
                    total_amt = shards[s_idx]
                elif pname == "reduce_scatter":
                    total_amt = shards[d_idx]
                else:
                    total_amt = shards[s_idx]
                if total_amt <= 0.0:
                    continue
                step_amounts = (
                    _integer_shards(total_amt, rounds, quantum=element_bytes)
                    if rounds > 1 else (total_amt,)
                )
                for step, amount in enumerate(step_amounts):
                    if amount <= 0.0:
                        continue
                    per_rank_payload[src] += amount
                    transfers.append(_build_transfer(
                        pname, step, src, dst, amount, band, topology, rail_id=rail_id,
                    ))
        phases.append(LoweredPhase(pname, rounds, tuple(transfers), phase_startup))
    return tuple(phases)


def _lower_halving_doubling(
    collective: str, group: tuple[int, ...], api_bytes: float,
    shards: tuple[float, ...], phase_names: tuple[str, ...],
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *, rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    count = len(group)
    if count & (count - 1):
        raise ModelingError(f"collective_halving_doubling_requires_power_of_two_ranks:{count}")
    rounds = max(1, (count - 1).bit_length())
    phases = []
    for pname in phase_names:
        transfers: list[LoweredTransfer] = []
        for r_idx in range(rounds):
            stride = 1 << r_idx
            rs_mask = (1 << (r_idx + 1)) - 1
            for idx, src in enumerate(group):
                peer_idx = idx ^ stride
                dst = group[peer_idx]
                if collective == "allgather":
                    block_bits = idx >> r_idx
                    chunk = math.fsum(
                        shards[k] for k in range(count) if (k >> r_idx) == block_bits
                    )
                elif pname == "reduce_scatter":
                    target_bits = peer_idx & rs_mask
                    chunk = math.fsum(
                        shards[k] for k in range(count) if (k & rs_mask) == target_bits
                    )
                else:
                    block_bits = idx >> r_idx
                    chunk = math.fsum(
                        shards[k] for k in range(count) if (k >> r_idx) == block_bits
                    )
                if chunk <= 0.0:
                    continue
                per_rank_payload[src] += chunk
                transfers.append(_build_transfer(
                    pname, r_idx, src, dst, chunk, band, topology, rail_id=rail_id,
                ))
        phases.append(LoweredPhase(pname, rounds, tuple(transfers), phase_startup))
    return tuple(phases)


def _lower_tree(
    collective: str, group: tuple[int, ...], api_bytes: float,
    shards: tuple[float, ...],
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *, rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    count = len(group)
    rounds = max(1, math.ceil(math.log2(count)))
    if collective == "allreduce":
        phase_names = ("reduce_up", "broadcast_down")
    elif collective == "allgather":
        phase_names = ("gather_up", "broadcast_down")
    elif collective == "reduce_scatter":
        phase_names = ("reduce_up", "scatter_down")
    else:
        raise ModelingError(f"collective_band_algorithm_unsupported:tree:{collective}")
    phases = []
    for pname in phase_names:
        transfers = []
        top_down = pname in {"broadcast_down", "scatter_down"}
        for r_idx in range(rounds):
            stride = 1 << (rounds - 1 - r_idx) if top_down else (1 << r_idx)
            for idx in range(0, count, stride * TWO_RANKS):
                partner = idx + stride
                if partner >= count:
                    continue
                src, dst = (group[idx], group[partner]) if top_down else (group[partner], group[idx])
                subtree = min(stride, count - partner)
                if collective == "allgather":
                    chunk = (
                        math.fsum(shards)
                        if top_down
                        else math.fsum(shards[partner:partner + subtree])
                    )
                elif collective == "reduce_scatter":
                    chunk = (
                        math.fsum(shards[partner:partner + subtree])
                        if top_down
                        else api_bytes
                    )
                else:
                    chunk = api_bytes
                if chunk <= 0.0:
                    continue
                per_rank_payload[src] += chunk
                transfers.append(_build_transfer(
                    pname, r_idx, src, dst, chunk, band, topology, rail_id=rail_id,
                ))
        phases.append(LoweredPhase(pname, rounds, tuple(transfers), phase_startup))
    return tuple(phases)


def _lower_ring(
    collective: str, group: tuple[int, ...], api_bytes: float,
    shards: tuple[float, ...], phase_names: tuple[str, ...],
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *, rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    del collective, api_bytes
    count = len(group)
    rounds = count - 1
    phases = []
    for pname in phase_names:
        transfers: list[LoweredTransfer] = []
        for r_idx in range(rounds):
            for idx, src in enumerate(group):
                dst = group[(idx + 1) % count]
                owner_idx = (
                    (idx - 1 - r_idx) % count
                    if pname == "reduce_scatter"
                    else (idx - r_idx) % count
                )
                amount = shards[owner_idx]
                if amount <= 0.0:
                    continue
                per_rank_payload[src] += amount
                transfers.append(_build_transfer(
                    pname, r_idx, src, dst, amount, band, topology, rail_id=rail_id,
                ))
        phases.append(LoweredPhase(pname, rounds, tuple(transfers), phase_startup))
    return tuple(phases)


def _lower_double_ring(
    group: tuple[int, ...],
    shards: tuple[float, ...],
    phase_names: tuple[str, ...],
    band: CollectiveBandSpec,
    topology,
    phase_startup: float,
    per_rank_payload: dict[int, float],
    *,
    element_bytes: int = 1,
    rail_id: int | str | None = None,
) -> tuple[LoweredPhase, ...]:
    """Lower bidirectional owner-indexed ring preserving shard ownership across lanes."""
    count = len(group)
    pkgs = _package_partition(group, topology)
    ring_order = tuple(rank for pkg in pkgs for rank in pkg) if pkgs else group
    shard_by_rank = {rank: float(shards[i]) for i, rank in enumerate(group)}
    ordered_shards = tuple(shard_by_rank[rank] for rank in ring_order)
    rounds = count - 1
    split_shards = tuple(
        _integer_shards(s, TWO_RANKS, quantum=element_bytes) for s in ordered_shards
    )
    cw_shards = tuple(pair[0] for pair in split_shards)
    ccw_shards = tuple(pair[1] for pair in split_shards)
    phases = []
    for pname in phase_names:
        transfers: list[LoweredTransfer] = []
        for r_idx in range(rounds):
            for idx, src in enumerate(ring_order):
                cw_dst = ring_order[(idx + 1) % count]
                ccw_dst = ring_order[(idx - 1) % count]
                if pname == "reduce_scatter":
                    cw_owner = (idx - 1 - r_idx) % count
                    ccw_owner = (idx + 1 + r_idx) % count
                else:
                    cw_owner = (idx - r_idx) % count
                    ccw_owner = (idx + r_idx) % count
                cw_amt = cw_shards[cw_owner]
                ccw_amt = ccw_shards[ccw_owner]
                if cw_amt > 0.0:
                    per_rank_payload[src] += cw_amt
                    transfers.append(_build_transfer(
                        pname, r_idx, src, cw_dst, cw_amt, band, topology,
                        lane_index=0, rail_id=rail_id,
                    ))
                if ccw_amt > 0.0:
                    per_rank_payload[src] += ccw_amt
                    transfers.append(_build_transfer(
                        pname, r_idx, src, ccw_dst, ccw_amt, band, topology,
                        lane_index=1, rail_id=rail_id,
                    ))
        phases.append(LoweredPhase(pname, rounds, tuple(transfers), phase_startup))
    return tuple(phases)


def _lower_ring_or_alg(
    collective: str, group: tuple[int, ...], api_bytes: float,
    band: CollectiveBandSpec, topology, phase_startup: float,
    per_rank_payload: dict[int, float],
    *,
    element_bytes: int = 1,
    rail_id: int | str | None = None,
    explicit_shards: tuple[float, ...] | None = None,
) -> tuple[LoweredPhase, ...]:
    count = len(group)
    alg = str(band.algorithm).strip().lower()
    if alg not in SUPPORTED_BAND_ALGORITHMS:
        raise ModelingError(f"collective_band_algorithm_unsupported:{band.algorithm}")
    phase_names = ("reduce_scatter", "all_gather") if collective == "allreduce" else (collective,)
    if explicit_shards is not None and len(explicit_shards) == count:
        shards = explicit_shards
    else:
        shards = (
            (api_bytes,) * count
            if collective == "allgather"
            else _integer_shards(api_bytes, count, quantum=element_bytes)
        )
    if alg == "hierarchical_2d":
        hier_phases = _lower_hierarchical_2d(
            collective, group, api_bytes, shards, band, topology, phase_startup, per_rank_payload,
            element_bytes=element_bytes, rail_id=rail_id,
        )
        if hier_phases:
            return hier_phases
    if alg in _MESH_ALGORITHMS:
        return _lower_mesh(
            collective, group, api_bytes, shards, alg, phase_names,
            band, topology, phase_startup, per_rank_payload,
            element_bytes=element_bytes, rail_id=rail_id,
        )
    if alg == "nhr":
        if count & (count - 1):
            raise ModelingError("collective_nhr_requires_power_of_two_ranks")
        phases = []
        for pname in phase_names:
            transfers = []
            for index, src in enumerate(group):
                for step, exchange in enumerate(nhr_rounds(count, index, pname)):
                    amount = math.fsum(shards[s] for s in exchange.send_slices)
                    if amount <= 0.0:
                        continue
                    per_rank_payload[src] += amount
                    transfers.append(_build_transfer(
                        pname, step, src, group[exchange.send_to], amount,
                        band, topology, rail_id=rail_id,
                    ))
            phases.append(LoweredPhase(pname, (count - 1).bit_length(), tuple(transfers), phase_startup))
        return tuple(phases)
    if alg in {"halving_doubling", "recursive_halving_doubling"}:
        return _lower_halving_doubling(
            collective, group, api_bytes, shards, phase_names,
            band, topology, phase_startup, per_rank_payload, rail_id=rail_id,
        )
    if alg == "tree":
        return _lower_tree(
            collective, group, api_bytes, shards, band, topology, phase_startup,
            per_rank_payload, rail_id=rail_id,
        )
    if alg == "double_ring":
        return _lower_double_ring(
            group, shards, phase_names, band, topology, phase_startup, per_rank_payload,
            element_bytes=element_bytes, rail_id=rail_id,
        )
    return _lower_ring(
        collective, group, api_bytes, shards, phase_names,
        band, topology, phase_startup, per_rank_payload,
        rail_id=rail_id,
    )


def _resolve_collective_startup_and_hbm(
    collective: str,
    group: tuple[int, ...],
    topology,
    band: CollectiveBandSpec,
    phases: tuple[LoweredPhase, ...],
    api_bytes: float,
    stack: str,
    base_startup_us: float,
    buffsize_bytes: int,
) -> tuple[float, bool, tuple[LoweredPhase, ...], float | None, float]:
    """Resolve calibrated collective startup, UB ceiling, and unabsorbed local HBM bytes."""
    count = len(group)
    matched_p18 = (
        float(topology.p18_matched_startup_us(collective, group, stack=stack))
        if hasattr(topology, "p18_matched_startup_us") else 0.0
    )
    matched_p19 = (
        float(topology.p19_matched_duplex_startup_us(collective, group, stack=stack))
        if hasattr(topology, "p19_matched_duplex_startup_us") else 0.0
    )
    total_rounds = max(1, sum(phase.rounds for phase in phases))
    dev_step = (
        float(topology.collective_device_step_us(
            collective, group, alpha_us=float(band.startup_us), stack=stack,
            phase_count=max(1, len(phases)), total_rounds=total_rounds,
            startup_scope=str(getattr(band, "startup_scope", "step") or "step"),
        ))
        if hasattr(topology, "collective_device_step_us") else 0.0
    )
    collective_startup = base_startup_us
    uses_calibrated_startup = False
    if matched_p18 > 0.0:
        collective_startup = matched_p18
        uses_calibrated_startup = True
    elif matched_p19 > 0.0:
        collective_startup = matched_p19
        uses_calibrated_startup = True
    elif dev_step > 0.0:
        eager_host_us = (
            float(topology.collective_eager_host_sync_us(group, phase_count=max(1, len(phases))))
            if stack == "eager" and hasattr(topology, "collective_eager_host_sync_us")
            else 0.0
        )
        collective_startup = dev_step + eager_host_us
        uses_calibrated_startup = True
    elif not getattr(topology, "_has_primitive_table", False) and hasattr(topology, "declared_device_startup_us"):
        declared_us = float(topology.declared_device_startup_us(collective, group))
        if declared_us > 0.0:
            collective_startup = declared_us
            uses_calibrated_startup = True
    if uses_calibrated_startup and phases:
        phases = tuple(replace(phase, startup_us=0.0) for phase in phases)

    fabric = band.protocol.rsplit("_", 1)[0]
    die_inj_ceil = None
    scope = _infer_group_scope(group, topology)
    if hasattr(topology, "p18_allreduce_rate_applies"):
        has_p18_ar = bool(
            topology.p18_allreduce_rate_applies(
                collective, group, algorithm=str(band.algorithm), scope=scope,
            )
        )
    else:
        has_p18_ar = bool(
            hasattr(topology, "has_calibrated_p18_allreduce_rate")
            and topology.has_calibrated_p18_allreduce_rate()
        )
    local_hbm_bytes = 0.0
    if api_bytes > 0.0 and count >= TWO_RANKS:
        if collective in {"reduce_scatter", "allreduce"} and has_p18_ar:
            # Ring/mesh ReduceScatter executes (W-1) binary adds on N/W shards = 3*(W-1)/W * N HBM.
            # Subtract the 1.5 HBM/wire already embedded in 2-rank P18 AllReduce on the bottleneck fabric.
            total_reduce_hbm = float(LOCAL_REDUCE_HBM_PASSES) * float(count - 1) / float(count) * api_bytes
            bottleneck_wire = float(count - 1) / float(count) * api_bytes
            if collective == "allreduce":
                bottleneck_wire *= float(TWO_RANKS)
            if band.algorithm == "double_ring":
                bottleneck_wire /= float(TWO_RANKS)
            local_hbm_bytes = max(
                0.0,
                total_reduce_hbm - P18_ALLREDUCE_EMBEDDED_HBM_PER_WIRE * bottleneck_wire,
            )
        elif (
            collective == "alltoall"
            and fabric == "hccs_k8"
            and api_bytes <= buffsize_bytes
        ):
            local_hbm_bytes = float(SCRATCH_STAGING_HBM_PASSES) * api_bytes
    return collective_startup, uses_calibrated_startup, phases, die_inj_ceil, local_hbm_bytes


def _bind_hop_service(hop: LoweredHop, service_rate: float, flow_cap: float | None) -> LoweredHop:
    effective_flow = hop.flow_cap_bytes_per_ms
    if flow_cap is not None:
        effective_flow = min(effective_flow, flow_cap) if effective_flow is not None else flow_cap
    capacities = tuple(
        (resource, min(capacity, service_rate) if service_rate > 0 and
         _classify_transport_resource_kind(resource) != "switch" else capacity)
        for resource, capacity in hop.service_resource_capacities
    )
    return replace(hop, flow_cap_bytes_per_ms=effective_flow, service_resource_capacities=capacities)


def _apply_matched_service_rates(
    collective: str,
    group: tuple[int, ...],
    band: CollectiveBandSpec,
    phases: tuple[LoweredPhase, ...],
    topology,
) -> tuple[LoweredPhase, ...]:
    """Bind matched per-hop service rates & Engine flow caps separate from physical ceilings."""
    if not phases:
        return phases
    scope = _infer_group_scope(group, topology)
    alg = str(band.algorithm).strip().lower()
    rates = {
        name: topology.matched_hop_service_rate_bytes_per_ms(
            name, collective=collective, group=group, algorithm=alg, scope=scope,
        )
        for name in {hop.link_name for phase in phases for transfer in phase.transfers for hop in transfer.hops}
    }
    bound_hops: dict[tuple[str, int, int], LoweredHop] = {}
    updated_phases: list[LoweredPhase] = []
    for phase in phases:
        updated_transfers: list[LoweredTransfer] = []
        for transfer in phase.transfers:
            new_hops: list[LoweredHop] = []
            flow_caps: list[float] = []
            for hop in transfer.hops:
                key = hop.link_name, hop.source, hop.destination
                bound = bound_hops.get(key)
                if bound is None:
                    bound = _bind_hop_service(hop, *rates[hop.link_name])
                    bound_hops[key] = bound
                new_hops.append(bound)
                if bound.flow_cap_bytes_per_ms is not None:
                    flow_caps.append(bound.flow_cap_bytes_per_ms)
            updated_transfers.append(replace(
                transfer,
                hops=tuple(new_hops),
                flow_cap_bytes_per_ms=min(flow_caps) if flow_caps else transfer.flow_cap_bytes_per_ms,
            ))
        updated_phases.append(replace(phase, transfers=tuple(updated_transfers)))
    return tuple(updated_phases)


def _validate_allreduce_conservation(
    group: tuple[int, ...],
    api_bytes: float,
    band: CollectiveBandSpec,
    per_rank_payload: Mapping[int, float],
    element_bytes: int,
    *,
    explicit_shards: tuple[float, ...] | None = None,
) -> None:
    if not (
        band.algorithm in _MESH_ALGORITHMS
        or band.algorithm in {"ring", "double_ring", "nhr", "hierarchical_2d"}
    ):
        return
    count = len(group)
    one_shot = band.algorithm in {"one_shot_mesh", "small_count_mesh"}
    total_tensor = (
        math.fsum(explicit_shards)
        if explicit_shards is not None and not one_shot
        else api_bytes
    )
    expected_total = count * (count - 1) * total_tensor * (1 if one_shot else 2 / count)
    if not math.isclose(
        math.fsum(per_rank_payload.values()), expected_total, rel_tol=1e-12, abs_tol=1e-9
    ):
        raise ModelingError("ring_allreduce_payload_conservation_failed:group")
    if explicit_shards is not None and not one_shot:
        if max(explicit_shards) - min(explicit_shards) > 1e-12:
            return
    else:
        snapped_api = _snap_integral_bytes(api_bytes)
        eff_elem = (
            element_bytes
            if element_bytes > 1 and snapped_api.is_integer() and int(snapped_api) % element_bytes == 0
            else 1
        )
        if not (one_shot or not snapped_api.is_integer() or int(snapped_api) % (count * eff_elem) == 0):
            return
    expected = expected_total / count
    for rank in group:
        if not math.isclose(per_rank_payload[rank], expected, rel_tol=1e-12, abs_tol=1e-9):
            raise ModelingError(f"ring_allreduce_payload_conservation_failed:{rank}")


def lower_collective(
    call,
    actual_group: Sequence[int],
    topology,
    api_bytes_per_rank: int | float,
    *,
    stack: str = "default",
    expansion_mode: str | None = None,
    band_override: CollectiveBandSpec | None = None,
    peer_matrix: Sequence[Sequence[int]] | None = None,
    send_splits: Sequence[int] | None = None,
    recv_splits: Sequence[int] | None = None,
    communicator_id: str = "",
    coset_id: str = "",
    dtype: str | None = None,
    group_axis: str = "",
    rail_id: int | str | None = None,
    collective_algorithm: str | None = None,
    explicit_shards: Sequence[int | float] | None = None,
    buffsize_bytes: int | None = None,
) -> LoweredCollective:
    """Lower a collective call into framed physical phases, hops, and port keys."""
    collective = _normalize_collective_name(call)
    group = _normalize_group(actual_group)
    count = len(group)
    element_bytes = _resolve_element_bytes(call, dtype=dtype)
    if (isinstance(api_bytes_per_rank, bool)
            or not isinstance(api_bytes_per_rank, (int, float))
            or not math.isfinite(float(api_bytes_per_rank))
            or float(api_bytes_per_rank) < 0):
        raise ModelingError(f"collective_api_bytes_invalid:{api_bytes_per_rank}")
    api_bytes = float(api_bytes_per_rank)
    norm_shards: tuple[float, ...] | None = (
        tuple(float(s) for s in explicit_shards)
        if explicit_shards is not None and len(explicit_shards) == count
        else None
    )

    if buffsize_bytes is None and topology.runtime_env is not None:
        buffsize_bytes = topology.runtime_env.effective_buffsize_bytes(group_axis)
    if buffsize_bytes is not None and buffsize_bytes <= 0:
        raise ModelingError("collective_buffsize_requires_positive_bytes")

    matrix: tuple[tuple[int, ...], ...] | None = None
    band_payload = api_bytes
    if collective == "alltoallv":
        matrix = _validate_alltoallv_inputs(
            peer_matrix, count, api_bytes, send_splits, recv_splits
        )
        row_sums = tuple(sum(row) for row in matrix)
        band_payload = float(max(row_sums)) if sum(row_sums) > 0 else 0.0

    if band_override is not None:
        band = _apply_collective_algorithm(band_override, collective_algorithm)
    else:
        band = select_band(
            collective, group, topology, band_payload,
            stack="default" if stack == "eager" else stack,
            expansion_mode=expansion_mode,
            rail_id=rail_id,
            collective_algorithm=collective_algorithm,
        )
    collective_startup = band.startup_us if band.startup_scope == "collective" else 0.0
    phase_startup = band.startup_us if band.startup_scope == "phase" else 0.0
    self_copies: dict[int, float] = {rank: 0.0 for rank in group}
    per_rank_payload: dict[int, float] = {rank: 0.0 for rank in group}

    if collective == "alltoallv":
        assert matrix is not None
        transfers: list[LoweredTransfer] = []
        concurrent = band.algorithm in _CONCURRENT_MESH_ALGORITHMS
        for s_idx, src in enumerate(group):
            self_copies[src] = float(matrix[s_idx][s_idx])
            for step in range(count - 1):
                d_idx = (s_idx + step + 1) % count
                amount = matrix[s_idx][d_idx]
                if amount == 0:
                    continue
                dst = group[d_idx]
                per_rank_payload[src] += float(amount)
                r_idx = 0 if concurrent else step
                transfers.append(_build_transfer(
                    "alltoallv", r_idx, src, dst, amount, band, topology, rail_id=rail_id,
                ))
        rounds = 1 if concurrent else max(count - 1, 1)
        phases = (LoweredPhase("alltoallv", rounds, tuple(transfers), phase_startup),) if transfers else ()
    elif (api_bytes == 0.0 and (norm_shards is None or math.fsum(norm_shards) == 0.0)) or count <= 1:
        phases = ()
    elif collective in {"allreduce", "reduce_scatter", "allgather"}:
        phases = _lower_ring_or_alg(
            collective, group, api_bytes, band, topology, phase_startup, per_rank_payload,
            element_bytes=element_bytes, rail_id=rail_id, explicit_shards=norm_shards,
        )
        if collective == "allreduce":
            _validate_allreduce_conservation(
                group, api_bytes, band, per_rank_payload, element_bytes,
                explicit_shards=norm_shards,
            )
    else:
        # Balanced or exact-shard AllToAll: split per-rank buffer across peers (self kept local).
        per_peer = api_bytes / float(count)
        transfers = []
        concurrent = band.algorithm in _CONCURRENT_MESH_ALGORITHMS
        for s_idx, src in enumerate(group):
            self_copies[src] = norm_shards[s_idx] if norm_shards is not None else per_peer
            for step in range(count - 1):
                d_idx = (s_idx + step + 1) % count
                amt = norm_shards[d_idx] if norm_shards is not None else per_peer
                if amt <= 0.0:
                    continue
                dst = group[d_idx]
                per_rank_payload[src] += amt
                r_idx = 0 if concurrent else step
                transfers.append(_build_transfer(
                    "alltoall", r_idx, src, dst, amt, band, topology, rail_id=rail_id,
                ))
        rounds = 1 if concurrent else (count - 1)
        phases = (LoweredPhase("alltoall", rounds, tuple(transfers), phase_startup),) if transfers else ()

    phases = _apply_matched_service_rates(collective, group, band, phases, topology)
    (
        collective_startup,
        uses_calibrated_startup,
        phases,
        die_inj_ceil,
        local_hbm_bytes,
    ) = _resolve_collective_startup_and_hbm(
        collective, group, topology, band, phases, api_bytes, stack, collective_startup,
        buffsize_bytes if buffsize_bytes is not None else HCCL_DEFAULT_BUFFSIZE_BYTES,
    )
    total_payload = sum(per_rank_payload.values())
    total_wire = sum(t.wire_bytes for phase in phases for t in phase.transfers)
    return LoweredCollective(
        collective=collective, group=group, band=band,
        communicator_id=str(communicator_id), coset_id=str(coset_id),
        api_bytes_per_rank=api_bytes, rendezvous_required=True,
        phases=phases, total_payload_bytes=total_payload, total_wire_bytes=total_wire,
        per_rank_payload_bytes=tuple((r, per_rank_payload[r]) for r in group),
        self_copy_bytes_by_rank=tuple((r, self_copies[r]) for r in group),
        collective_startup_us=collective_startup,
        uses_calibrated_startup=uses_calibrated_startup,
        die_injection_ceiling_bytes_per_ms=die_inj_ceil,
        local_hbm_bytes_per_rank=local_hbm_bytes,
        namespace=str(getattr(topology, "namespace", "") or ""),
        group_axis=str(group_axis or ""),
        group_size=count,
        buffsize_bytes=buffsize_bytes,
    )


def _fallback_direct_band(
    collective: str,
    group: tuple[int, ...],
    topology,
    sample_edges: Sequence[tuple[int, int]],
    *,
    stack: str = "default",
    algorithm: str = "direct_mesh",
    rail_id: int | str | None = None,
) -> CollectiveBandSpec:
    """Derive a zero-invented-overhead ``CollectiveBandSpec`` from traversed link framing."""
    scope = _infer_group_scope(group, topology)
    valid_scope = scope if scope in {"package", "node", "cross_node"} else "any"
    pbf = KIB
    wbf = KIB
    channel = "fabric"
    startup_us = 0.0
    for src, dst in sample_edges:
        if src == dst:
            continue
        try:
            path = (
                topology.route(src, dst, rail_id=rail_id)
                if rail_id is not None else topology.route(src, dst)
            )
        except ValueError:
            continue
        if path:
            link = topology.links.get(path[0][0])
            if link is not None:
                channel = str(getattr(link, "channel", "") or "fabric")
                tx_b = getattr(link, "transaction_bytes", None)
                if tx_b is not None and int(tx_b) > 0:
                    pbf = int(tx_b)
                    wbf = pbf + max(0, int(getattr(link, "protocol_overhead_bytes", 0) or 0))
                startup_us = max(0.0, float(getattr(link, "latency_us", 0.0) or 0.0))
                break
    return CollectiveBandSpec(
        collective=str(collective or "all").strip().lower() or "all",
        stack_id=str(stack or "default").strip() or "default",
        topology_scope=valid_scope,
        group_min=1,
        group_max=max(len(group), TWO_RANKS),
        expansion_mode="*",
        payload_min_inclusive=0,
        payload_max_exclusive=None,
        algorithm=algorithm,
        protocol=f"{channel}_direct",
        startup_scope="hop" if startup_us > 0.0 else "collective",
        startup_us=startup_us,
        payload_bytes_per_frame=pbf,
        wire_bytes_per_frame=wbf,
        credit_bytes=0,
        evidence_id="topology_link_direct",
    )


def lower_directed_transfers(
    collective: str,
    group: Sequence[int],
    topology,
    directed_edges: Sequence[tuple[int, int, int | float]],
    *,
    group_axis: str = "",
    stack: str = "default",
    band_override: CollectiveBandSpec | None = None,
    communicator_id: str = "",
    coset_id: str = "",
    rail_id: int | str | None = None,
    phase_name: str = "",
    algorithm: str = "direct_mesh",
) -> LoweredCollective:
    """Lower explicit directed ``(src, dst, payload_bytes)`` transfers onto physical hops.

    Diagonal entries (``src == dst``) are accounted strictly as ``self_copy_bytes_by_rank``
    and never enter physical pair, port, die, or switch obligations.
    """
    norm_group = _normalize_group(group)
    norm_coll = str(collective or "p2p").strip().lower() or "p2p"
    self_copies: dict[int, float] = {rank: 0.0 for rank in norm_group}
    per_rank_payload: dict[int, float] = {rank: 0.0 for rank in norm_group}
    remote_edges: list[tuple[int, int, float]] = []
    for raw_src, raw_dst, raw_bytes in directed_edges:
        src, dst = int(raw_src), int(raw_dst)
        amount = float(raw_bytes)
        if not math.isfinite(amount) or amount < 0.0:
            raise ModelingError(f"directed_transfer_bytes_invalid:{raw_bytes}")
        if amount == 0.0:
            continue
        if src == dst:
            self_copies[src] = self_copies.get(src, 0.0) + amount
            continue
        remote_edges.append((src, dst, amount))
    band = band_override if band_override is not None else _fallback_direct_band(
        norm_coll, norm_group, topology,
        [(s, d) for s, d, _ in remote_edges],
        stack=stack, algorithm=algorithm, rail_id=rail_id,
    )
    p_name = str(phase_name or norm_coll)
    transfers: list[LoweredTransfer] = []
    for src, dst, amount in remote_edges:
        per_rank_payload[src] = per_rank_payload.get(src, 0.0) + amount
        transfers.append(_build_transfer(
            p_name, 0, src, dst, amount, band, topology, rail_id=rail_id,
        ))
    phase_startup = band.startup_us if band.startup_scope == "phase" else 0.0
    coll_startup = band.startup_us if band.startup_scope == "collective" else 0.0
    phases = (LoweredPhase(p_name, 1, tuple(transfers), phase_startup),) if transfers else ()
    phases = _apply_matched_service_rates(norm_coll, norm_group, band, phases, topology)
    uses_cal_startup = False
    if (
        norm_coll == "p2p"
        and band_override is None
        and phases
        and hasattr(topology, "declared_device_startup_us")
    ):
        declared_p2p = float(topology.declared_device_startup_us("p2p", norm_group))
        if declared_p2p > 0.0:
            coll_startup = declared_p2p
            uses_cal_startup = True
            phases = tuple(replace(ph, startup_us=0.0) for ph in phases)
    api_bytes = max(per_rank_payload.values(), default=0.0)
    total_payload = math.fsum(per_rank_payload.values())
    total_wire = math.fsum(t.wire_bytes for t in transfers)
    return LoweredCollective(
        collective=norm_coll,
        group=norm_group,
        band=band,
        communicator_id=str(communicator_id),
        coset_id=str(coset_id),
        api_bytes_per_rank=api_bytes,
        rendezvous_required=norm_coll != "p2p",
        phases=phases,
        total_payload_bytes=total_payload,
        total_wire_bytes=total_wire,
        per_rank_payload_bytes=tuple((r, per_rank_payload.get(r, 0.0)) for r in norm_group),
        self_copy_bytes_by_rank=tuple((r, self_copies.get(r, 0.0)) for r in norm_group),
        collective_startup_us=coll_startup,
        uses_calibrated_startup=uses_cal_startup,
        die_injection_ceiling_bytes_per_ms=None,
        local_hbm_bytes_per_rank=0.0,
        namespace=str(getattr(topology, "namespace", "") or ""),
        group_axis=str(group_axis or ""),
        group_size=len(norm_group),
    )


_BITS_PER_BYTE = 8


def _resolve_reshard_lowering_payload(
    action, kind: str, group_size: int, directional_bytes: int,
) -> tuple[float, tuple[float, ...] | None]:
    """Resolve exact API tensor payload and integral partition shards from ``ReshardAction``."""
    raw_shards = tuple(getattr(action, "partition_shards", ()) or ())
    if len(raw_shards) == group_size and any(int(s) > 0 for s in raw_shards):
        shards_f = tuple(float(s) for s in raw_shards)
        if kind == "allgather":
            api_b = (
                float(raw_shards[0])
                if len(set(raw_shards)) == 1
                else float(max(raw_shards))
            )
            return api_b, shards_f
        return float(sum(raw_shards)), shards_f

    packed = getattr(action, "packed_bytes", None)
    if packed is not None:
        return float(packed), None

    p_elems = getattr(action, "payload_elements", None)
    e_bits = getattr(action, "element_bits", None)
    if p_elems is not None and e_bits is not None and group_size > 1:
        quot, rem = divmod(int(p_elems), group_size)
        shards_i = tuple(
            ((quot + (1 if idx < rem else 0)) * int(e_bits) + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
            if (quot + (1 if idx < rem else 0)) > 0 else 0
            for idx in range(group_size)
        )
        shards_f = tuple(float(s) for s in shards_i)
        if kind == "allgather":
            api_b = float(shards_i[0]) if len(set(shards_i)) == 1 else float(max(shards_i))
            return api_b, shards_f
        return float(sum(shards_i)), shards_f

    if directional_bytes <= 0 or group_size <= 1:
        return 0.0, None
    vol = float(directional_bytes)
    if kind == "allreduce":
        return _snap_integral_bytes(vol * float(group_size) / float(TWO_RANKS * (group_size - 1))), None
    if kind in {"reduce_scatter", "alltoall"}:
        return _snap_integral_bytes(vol * float(group_size) / float(group_size - 1)), None
    if kind == "allgather":
        return _snap_integral_bytes(vol / float(group_size - 1)), None
    return vol, None


def _attach_action_local_copies(
    lowered: LoweredCollective,
    group: tuple[int, ...],
    local_copies: tuple[int, ...],
    *,
    owner_group: tuple[int, ...] = (),
    extra_local_by_owner: Mapping[int, float] | None = None,
) -> LoweredCollective:
    """Attach exact local-copy bytes keyed by physical owner rank when not already populated."""
    if any(val > 0.0 for _, val in lowered.self_copy_bytes_by_rank):
        return lowered
    owner_map: dict[int, float] = {}
    if len(local_copies) == len(group):
        owners = owner_group if len(owner_group) == len(local_copies) else group
        for rk, val in zip(owners, local_copies):
            owner_map[int(rk)] = owner_map.get(int(rk), 0.0) + float(val)
    if extra_local_by_owner:
        for rk, val in extra_local_by_owner.items():
            owner_map[int(rk)] = owner_map.get(int(rk), 0.0) + float(val)
    if not owner_map:
        return lowered
    return replace(
        lowered,
        self_copy_bytes_by_rank=tuple(
            (rk, float(owner_map.get(int(rk), 0.0))) for rk in group
        ),
    )


def lower_reshard_action(
    action,
    actual_group: Sequence[int],
    topology,
    *,
    stack: str = "default",
    expansion_mode: str | None = None,
    dtype: str | None = None,
    communicator_id: str = "",
    coset_id: str = "",
    collective_algorithm: str | None = None,
) -> LoweredCollective:
    """[Cohesive-Pipeline] Lower one L0 ``ReshardAction`` into physical ``LoweredCollective`` obligations."""
    group = _normalize_group(actual_group)
    count = len(group)
    kind = str(getattr(action, "kind", "none") or "none").strip().lower()
    axis = str(getattr(action, "axis", "") or "")
    rail_id = getattr(action, "transport_rail_id", None)
    comm_id = str(communicator_id or getattr(action, "op_id", "") or "")
    dir_bytes = int(getattr(action, "directional_bytes_per_rank", 0) or 0)
    raw_action_ranks = tuple(int(r) for r in (getattr(action, "group_ranks", ()) or ()))
    owner_group = raw_action_ranks if len(raw_action_ranks) == count else group
    raw_explicit_edges = tuple(getattr(action, "directed_peer_bytes", ()) or ())
    peer_mat = tuple(getattr(action, "peer_matrix_bytes", ()) or ())
    local_copies = tuple(int(v) for v in (getattr(action, "local_copy_bytes", ()) or ()))
    has_peer_mat = len(peer_mat) == count
    extra_local_by_owner: dict[int, float] = {}
    explicit_edges_list: list[tuple[int, int, int]] = []
    for raw_s, raw_d, raw_n in raw_explicit_edges:
        s_owner, d_owner, n_val = int(raw_s), int(raw_d), int(raw_n)
        if n_val <= 0:
            continue
        if s_owner == d_owner:
            extra_local_by_owner[s_owner] = extra_local_by_owner.get(s_owner, 0.0) + float(n_val)
        else:
            explicit_edges_list.append((s_owner, d_owner, n_val))
    explicit_edges = tuple(explicit_edges_list)
    if not raw_explicit_edges and has_peer_mat:
        mat_edges: list[tuple[int, int, int]] = []
        for s_idx in range(count):
            src_owner = owner_group[s_idx]
            for d_idx in range(count):
                val = int(peer_mat[s_idx][d_idx])
                if val <= 0:
                    continue
                dst_owner = owner_group[d_idx]
                if src_owner == dst_owner:
                    if not local_copies:
                        extra_local_by_owner[src_owner] = (
                            extra_local_by_owner.get(src_owner, 0.0) + float(val)
                        )
                else:
                    mat_edges.append((src_owner, dst_owner, val))
        explicit_edges = tuple(mat_edges)
    has_exact_shards = any(int(s) > 0 for s in (getattr(action, "partition_shards", ()) or ()))

    lowered: LoweredCollective | None = None
    if (
        kind in {"none", "local_slice"}
        or count <= 1
        or (has_peer_mat and not explicit_edges)
        or (dir_bytes <= 0 and not explicit_edges and not has_exact_shards)
    ):
        lowered = lower_directed_transfers(
            kind, group, topology, (),
            group_axis=axis, stack=stack, communicator_id=comm_id,
            coset_id=coset_id, rail_id=rail_id,
        )
    elif kind == "p2p":
        p2p_bytes = getattr(action, "packed_bytes", None)
        eff_p2p = int(p2p_bytes) if p2p_bytes is not None else dir_bytes
        edges = explicit_edges or ((group[0], group[1], eff_p2p),)
        lowered = lower_directed_transfers(
            "p2p", group, topology, edges,
            group_axis=axis or "pp", stack=stack, communicator_id=comm_id,
            coset_id=coset_id, rail_id=rail_id, phase_name="p2p",
        )
    elif explicit_edges:
        rank_to_idx = {rk: idx for idx, rk in enumerate(group)}
        if all(s in rank_to_idx and d in rank_to_idx for s, d, _ in explicit_edges):
            matrix_rows = [[0] * count for _ in range(count)]
            for s, d, nbytes in explicit_edges:
                matrix_rows[rank_to_idx[s]][rank_to_idx[d]] += int(nbytes)
            matrix = tuple(tuple(row) for row in matrix_rows)
            send_splits = tuple(sum(row) for row in matrix)
            recv_splits = tuple(sum(matrix[r][c] for r in range(count)) for c in range(count))
            api_b = float(max(send_splits)) if send_splits else 0.0
            try:
                lowered = lower_collective(
                    "alltoallv", group, topology, api_b,
                    stack=stack, expansion_mode=expansion_mode,
                    peer_matrix=matrix, send_splits=send_splits, recv_splits=recv_splits,
                    communicator_id=comm_id, coset_id=coset_id, dtype=dtype,
                    group_axis=axis, rail_id=rail_id,
                    collective_algorithm=collective_algorithm,
                )
            except ModelingError as exc:
                if not str(exc).startswith("collective_band_missing"):
                    raise
        if lowered is None:
            lowered = lower_directed_transfers(
                "alltoallv" if kind in {"alltoall", "alltoallv"} else kind,
                group, topology, explicit_edges,
                group_axis=axis, stack=stack, communicator_id=comm_id,
                coset_id=coset_id, rail_id=rail_id,
                algorithm=collective_algorithm or "direct_mesh",
            )
    else:
        api_bytes, explicit_shards = _resolve_reshard_lowering_payload(
            action, kind, count, dir_bytes,
        )
        coll_name = "alltoall" if kind == "alltoallv" else kind
        if coll_name in SUPPORTED_COLLECTIVES:
            try:
                lowered = lower_collective(
                    coll_name, group, topology, api_bytes,
                    stack=stack, expansion_mode=expansion_mode,
                    communicator_id=comm_id, coset_id=coset_id, dtype=dtype,
                    group_axis=axis, rail_id=rail_id,
                    collective_algorithm=collective_algorithm,
                    explicit_shards=explicit_shards,
                )
            except ModelingError as exc:
                if not str(exc).startswith("collective_band_missing"):
                    raise
        if lowered is None and coll_name == "alltoall":
            if explicit_shards is not None:
                edges_fb = [
                    (group[s_idx], group[d_idx], explicit_shards[d_idx])
                    for s_idx in range(count)
                    for d_idx in range(count)
                    if s_idx != d_idx and explicit_shards[d_idx] > 0.0
                ]
            else:
                per_peer = float(dir_bytes) / float(count - 1)
                edges_fb = [(src, dst, per_peer) for src in group for dst in group if src != dst]
            lowered = lower_directed_transfers(
                "alltoall", group, topology, edges_fb,
                group_axis=axis, stack=stack, communicator_id=comm_id,
                coset_id=coset_id, rail_id=rail_id,
                algorithm=collective_algorithm or "direct_mesh",
            )
        elif lowered is None:
            fallback_algo = str(collective_algorithm).strip().lower() if collective_algorithm else "ring"
            if fallback_algo not in SUPPORTED_BAND_ALGORITHMS:
                raise ModelingError(f"collective_band_algorithm_unsupported:{collective_algorithm}")
            fallback_band = _fallback_direct_band(
                coll_name, group, topology,
                [(group[i], group[(i + 1) % count]) for i in range(count)],
                stack=stack, algorithm=fallback_algo, rail_id=rail_id,
            )
            lowered = lower_collective(
                coll_name, group, topology, api_bytes,
                stack=stack, band_override=fallback_band,
                communicator_id=comm_id, coset_id=coset_id, dtype=dtype,
                group_axis=axis, rail_id=rail_id,
                collective_algorithm=collective_algorithm,
                explicit_shards=explicit_shards,
            )
    return _attach_action_local_copies(
        lowered,
        group,
        local_copies,
        owner_group=owner_group,
        extra_local_by_owner=extra_local_by_owner or None,
    )


def _effective_hop_flow_cap(transfer: LoweredTransfer, hop: LoweredHop, has_per_hop_caps: bool) -> float | None:
    if hop.flow_cap_bytes_per_ms is not None:
        return float(hop.flow_cap_bytes_per_ms)
    if not has_per_hop_caps and transfer.flow_cap_bytes_per_ms is not None:
        return float(transfer.flow_cap_bytes_per_ms)
    return None


def _credit_runs(wire_bytes: float, slice_cap: float | None) -> tuple[tuple[float, int], ...]:
    """Keep the boundary chunks and fold the uniform interior into one run."""
    count = chunk_count(wire_bytes, slice_cap)
    if count <= 4:
        return tuple((chunk_size_at(wire_bytes, slice_cap, idx), 1) for idx in range(count))
    first = chunk_size_at(wire_bytes, slice_cap, 0)
    tail = chunk_size_at(wire_bytes, slice_cap, count - 1)
    return (first, 1), (first, count - 2), (tail, 1)


def _submit_transfer_chunks(
    engine,
    prefix: str,
    transfer: LoweredTransfer,
    gate,
    *,
    band: CollectiveBandSpec,
    credit_cap: float,
    pool_name: str | None,
    hop_startup_ms: float,
    uses_calibrated_startup: bool,
    ub_tx_res: Mapping[int, str],
    ub_rx_res: Mapping[int, str],
    flow_tx_res: Mapping[int, str],
    flow_rx_res: Mapping[int, str],
    owner: str,
) -> tuple[list, list]:
    pipelined_credit = bool(
        uses_calibrated_startup
        and credit_cap > 0.0
        and credit_cap >= float(DOUBLE_BUFFER_CREDIT_FRAMES * band.wire_bytes_per_frame)
    )
    slice_cap = None
    if 0.0 < credit_cap < transfer.wire_bytes:
        slice_cap = credit_cap / DOUBLE_BUFFER_CREDIT_FRAMES if pipelined_credit else credit_cap
    chunks = _credit_runs(transfer.wire_bytes, slice_cap)
    has_per_hop_caps = any(h.flow_cap_bytes_per_ms is not None for h in transfer.hops)
    hop0_svcs = []
    done = []
    for c_idx, (chunk_wire, repeat_count) in enumerate(chunks):
        alloc = (
            Allocation(f"{prefix}:c{c_idx}:cr", pool_name, min(chunk_wire, credit_cap), (0,))
            if pool_name is not None and chunk_wire > 0.0
            else None
        )
        hop_cursor = gate
        first_hop_svc = gate
        wire_work = chunk_wire * repeat_count
        for h_idx, hop in enumerate(transfer.hops):
            demand = {res: wire_work for res in hop.resources}
            tx_inj = ub_tx_res.get(hop.source)
            rx_inj = ub_rx_res.get(hop.destination)
            if tx_inj is not None:
                demand[tx_inj] = wire_work
            if rx_inj is not None:
                demand[rx_inj] = wire_work
            hop_cap = _effective_hop_flow_cap(transfer, hop, has_per_hop_caps)
            if hop_cap is not None:
                sdma_ms = wire_work / hop_cap
                sdma_tx = flow_tx_res.get(hop.source)
                sdma_rx = flow_rx_res.get(hop.destination)
                if sdma_tx is not None:
                    demand[sdma_tx] = sdma_ms
                if sdma_rx is not None:
                    demand[sdma_rx] = sdma_ms
            svc = engine.submit(
                f"{prefix}:c{c_idx}:h{h_idx}:svc",
                demand,
                after=(hop_cursor,),
                acquire=(alloc,) if (h_idx == 0 and alloc is not None) else (),
                owner=owner,
                coupled=len(demand) > 1,
            )
            if h_idx == 0:
                first_hop_svc = svc
            is_last = h_idx == len(transfer.hops) - 1
            if uses_calibrated_startup:
                hop_lat_ms = hop.switch_propagation_ms
            elif band.startup_us > 0.0:
                charge_startup = not pipelined_credit or c_idx == 0
                hop_lat_ms = (hop_startup_ms if charge_startup else 0.0) + hop.switch_propagation_ms
            else:
                hop_lat_ms = hop.propagation_ms
            hop_cursor = engine.submit(
                f"{prefix}:c{c_idx}:h{h_idx}:arr",
                after=(svc,),
                latency=hop_lat_ms * math.ceil(repeat_count / (2 if pipelined_credit else 1)),
                free=(alloc,) if (is_last and alloc is not None) else (),
                owner=owner,
            )
        hop0_svcs.append(first_hop_svc)
        done.append(hop_cursor)
    return hop0_svcs, done


def _prepare_collective_resources(
    engine, name: str, lowered: LoweredCollective, credit_cap: float
) -> tuple[dict[tuple[int, int] | int, str], dict[int, str], dict[int, str], dict[int, str], dict[int, str]]:
    credit_pools: dict[tuple[int, int] | int, str] = {}
    new_pools: dict[str, float] = {}
    flow_tx_res: dict[int, str] = {}
    flow_rx_res: dict[int, str] = {}
    new_resources: list[Resource] = []
    added_resources: set[str] = set()
    ns = str(getattr(lowered, "namespace", "") or "")
    for phase in lowered.phases:
        for transfer in phase.transfers:
            if credit_cap > 0.0:
                if lowered.uses_calibrated_startup:
                    key: tuple[int, int] | int = (transfer.source, transfer.destination)
                    pool_name = f"{name}:credit:r{transfer.source}to{transfer.destination}"
                else:
                    key = transfer.destination
                    pool_name = f"{name}:credit:r{transfer.destination}"
                if key not in credit_pools:
                    credit_pools[key] = pool_name
                    if pool_name not in engine.pools:
                        new_pools[pool_name] = credit_cap
            has_per_hop_caps = any(h.flow_cap_bytes_per_ms is not None for h in transfer.hops)
            for hop in transfer.hops:
                if _effective_hop_flow_cap(transfer, hop, has_per_hop_caps) is None:
                    continue
                if hop.source not in flow_tx_res:
                    tx_name = sdma_flow_resource_name(hop.source, "tx", namespace=ns)
                    flow_tx_res[hop.source] = tx_name
                    if tx_name not in engine.resources and tx_name not in added_resources:
                        added_resources.add(tx_name)
                        new_resources.append(Resource(tx_name, 1.0, "ms"))
                if hop.destination not in flow_rx_res:
                    rx_name = sdma_flow_resource_name(hop.destination, "rx", namespace=ns)
                    flow_rx_res[hop.destination] = rx_name
                    if rx_name not in engine.resources and rx_name not in added_resources:
                        added_resources.add(rx_name)
                        new_resources.append(Resource(rx_name, 1.0, "ms"))
    ub_tx_res: dict[int, str] = {}
    ub_rx_res: dict[int, str] = {}
    if lowered.die_injection_ceiling_bytes_per_ms is not None:
        ceil = float(lowered.die_injection_ceiling_bytes_per_ms)
        inj_ranks = set(lowered.group)
        for phase in lowered.phases:
            for transfer in phase.transfers:
                for hop in transfer.hops:
                    inj_ranks.add(int(hop.source))
                    inj_ranks.add(int(hop.destination))
        for rank in sorted(inj_ranks):
            tx_name = die_injection_resource_name(rank, "tx", namespace=ns)
            rx_name = die_injection_resource_name(rank, "rx", namespace=ns)
            ub_tx_res[rank] = tx_name
            ub_rx_res[rank] = rx_name
            if tx_name not in engine.resources and tx_name not in added_resources:
                added_resources.add(tx_name)
                new_resources.append(Resource(tx_name, ceil, "bytes"))
            if rx_name not in engine.resources and rx_name not in added_resources:
                added_resources.add(rx_name)
                new_resources.append(Resource(rx_name, ceil, "bytes"))
    if new_resources or new_pools:
        engine.extend(tuple(new_resources), pools=new_pools or None)
    return credit_pools, ub_tx_res, ub_rx_res, flow_tx_res, flow_rx_res


def _submit_ring_phases(
    engine,
    name: str,
    lowered: LoweredCollective,
    rendezvous,
    *,
    credit_cap: float,
    credit_pools: Mapping[tuple[int, int] | int, str],
    hop_startup_ms: float,
    ub_tx_res: Mapping[int, str],
    ub_rx_res: Mapping[int, str],
    flow_tx_res: Mapping[int, str],
    flow_rx_res: Mapping[int, str],
    owner: str,
) -> dict[int, object]:
    """Schedule ring/double-ring rounds with rank-local send/predecessor causality."""
    is_double_ring = str(lowered.band.algorithm).strip().lower() == "double_ring"
    last_send: dict[tuple[int, int], object] = {}
    last_recv: dict[tuple[int, int], object] = {}
    phase_default = rendezvous
    for p_idx, phase in enumerate(lowered.phases):
        if phase.startup_us > 0.0:
            startup_ms = phase.startup_us / MS_PER_S
            phase_default = engine.submit(
                f"{name}:p{p_idx}:{phase.name}:start",
                after=(phase_default,),
                latency=startup_ms,
                owner=owner,
            )
            for key in sorted(set(last_send) | set(last_recv)):
                deps = tuple(dict.fromkeys(
                    ev for ev in (last_send.get(key), last_recv.get(key)) if ev is not None
                )) or (rendezvous,)
                p_start = engine.submit(
                    f"{name}:p{p_idx}:r{key[0]}:l{key[1]}:start",
                    after=deps,
                    latency=startup_ms,
                    owner=owner,
                )
                last_send[key] = p_start
                last_recv[key] = p_start
        by_round: dict[int, list[LoweredTransfer]] = {}
        for transfer in phase.transfers:
            by_round.setdefault(transfer.round_index, []).append(transfer)
        for round_index in sorted(by_round):
            prev_send, prev_recv = dict(last_send), dict(last_recv)
            next_send: dict[tuple[int, int], list] = {}
            next_recv: dict[tuple[int, int], list] = {}
            for t_idx, transfer in enumerate(by_round[round_index]):
                lane = transfer.lane_index if is_double_ring else 0
                s_key = (transfer.source, lane)
                d_key = (transfer.destination, lane)
                s_dep = prev_send.get(s_key, phase_default)
                r_dep = prev_recv.get(s_key, phase_default)
                t_gate = (
                    s_dep if s_dep is r_dep
                    else engine.submit(
                        f"{name}:p{p_idx}:r{round_index}:t{t_idx}:gate",
                        after=(s_dep, r_dep),
                        owner=owner,
                    )
                )
                pool_key = (
                    (transfer.source, transfer.destination)
                    if lowered.uses_calibrated_startup else transfer.destination
                )
                hop0_svcs, arrivals = _submit_transfer_chunks(
                    engine, f"{name}:p{p_idx}:r{round_index}:t{t_idx}", transfer, t_gate,
                    band=lowered.band, credit_cap=credit_cap,
                    pool_name=credit_pools.get(pool_key),
                    hop_startup_ms=hop_startup_ms,
                    uses_calibrated_startup=lowered.uses_calibrated_startup,
                    ub_tx_res=ub_tx_res, ub_rx_res=ub_rx_res,
                    flow_tx_res=flow_tx_res, flow_rx_res=flow_rx_res, owner=owner,
                )
                next_send.setdefault(s_key, []).extend(hop0_svcs)
                next_recv.setdefault(d_key, []).extend(arrivals)
            for key, evs in next_send.items():
                prior = (prev_send[key],) if key in prev_send else ()
                send_deps = tuple(dict.fromkeys((*prior, *evs)))
                last_send[key] = (
                    send_deps[0] if len(send_deps) == 1
                    else engine.submit(
                        f"{name}:p{p_idx}:r{round_index}:s{key[0]}_l{key[1]}",
                        after=send_deps,
                        owner=owner,
                    )
                )
            for key, evs in next_recv.items():
                prior = (prev_recv[key],) if key in prev_recv else ()
                recv_deps = tuple(dict.fromkeys((*prior, *evs)))
                last_recv[key] = (
                    recv_deps[0] if len(recv_deps) == 1
                    else engine.submit(
                        f"{name}:p{p_idx}:r{round_index}:d{key[0]}_l{key[1]}",
                        after=recv_deps,
                        owner=owner,
                    )
                )
    rank_done: dict[int, object] = {}
    for rank in lowered.group:
        deps = tuple(dict.fromkeys(
            ev for mapping in (last_send, last_recv)
            for (r, _lane), ev in mapping.items()
            if r == rank
        )) or (phase_default,)
        rank_done[rank] = (
            deps[0] if len(deps) == 1
            else engine.submit(f"{name}:r{rank}:complete", after=deps, owner=owner)
        )
    return rank_done


def submit_lowered_collective(
    engine,
    name: str,
    lowered: LoweredCollective,
    ready_by_rank: Mapping[int, object],
    *,
    owner: str = "",
):
    """Submit a ``LoweredCollective`` onto ``engine`` with per-hop & credit physics."""
    required = set(lowered.group)
    if set(ready_by_rank) != required:
        raise ModelingError("lowered_collective_ready_coverage_mismatch")
    rendezvous = engine.submit(
        f"{name}:rendezvous",
        after=tuple(ready_by_rank[r] for r in lowered.group),
        latency=lowered.collective_startup_us / MS_PER_S,
        owner=owner,
    )
    if not lowered.phases:
        return {rank: rendezvous for rank in lowered.group}

    hop_startup_ms = (
        0.0
        if lowered.uses_calibrated_startup
        else (lowered.band.startup_us / MS_PER_S if lowered.band.startup_scope == "hop" else 0.0)
    )
    credit_cap = float(lowered.band.credit_bytes or 0)
    if lowered.buffsize_bytes is not None:
        credit_cap = min(credit_cap, lowered.buffsize_bytes) if credit_cap else float(lowered.buffsize_bytes)
    credit_pools, ub_tx_res, ub_rx_res, flow_tx_res, flow_rx_res = _prepare_collective_resources(
        engine, name, lowered, credit_cap
    )

    if all(phase.pipelined_slices for phase in lowered.phases):
        slice_ids = sorted({t.slice_index for phase in lowered.phases for t in phase.transfers})
        slice_cursor = {s_idx: rendezvous for s_idx in slice_ids}
        for p_idx, phase in enumerate(lowered.phases):
            by_slice: dict[int, list[LoweredTransfer]] = {}
            for transfer in phase.transfers:
                by_slice.setdefault(transfer.slice_index, []).append(transfer)
            active_slices = [s_idx for s_idx in slice_ids if by_slice.get(s_idx)]
            if not active_slices:
                continue
            first_cursor = slice_cursor[active_slices[0]]
            phase_start = (
                engine.submit(
                    f"{name}:p{p_idx}:{phase.name}:start",
                    after=(first_cursor,),
                    latency=phase.startup_us / MS_PER_S,
                    owner=owner,
                )
                if phase.startup_us > 0.0
                else None
            )
            for s_idx in active_slices:
                s_transfers = by_slice[s_idx]
                upstream = slice_cursor[s_idx]
                if phase_start is None:
                    s_gate = upstream
                elif upstream is first_cursor:
                    s_gate = phase_start
                else:
                    s_gate = engine.submit(
                        f"{name}:p{p_idx}:{phase.name}:s{s_idx}:gate",
                        after=(upstream, phase_start),
                        owner=owner,
                    )
                s_done = []
                for t_idx, transfer in enumerate(s_transfers):
                    pool_key = (
                        (transfer.source, transfer.destination)
                        if lowered.uses_calibrated_startup else transfer.destination
                    )
                    _, arrivals = _submit_transfer_chunks(
                        engine, f"{name}:p{p_idx}:s{s_idx}:t{t_idx}", transfer, s_gate,
                        band=lowered.band, credit_cap=credit_cap,
                        pool_name=credit_pools.get(pool_key),
                        hop_startup_ms=hop_startup_ms,
                        uses_calibrated_startup=lowered.uses_calibrated_startup,
                        ub_tx_res=ub_tx_res, ub_rx_res=ub_rx_res,
                        flow_tx_res=flow_tx_res, flow_rx_res=flow_rx_res, owner=owner,
                    )
                    s_done.extend(arrivals)
                slice_cursor[s_idx] = engine.submit(
                    f"{name}:p{p_idx}:s{s_idx}:done",
                    after=tuple(s_done),
                    owner=owner,
                )
        complete = engine.submit(f"{name}:complete", after=tuple(slice_cursor.values()), owner=owner)
        return {rank: complete for rank in lowered.group}

    if str(lowered.band.algorithm).strip().lower() in {"ring", "double_ring", "pairwise"}:
        return _submit_ring_phases(
            engine, name, lowered, rendezvous,
            credit_cap=credit_cap, credit_pools=credit_pools,
            hop_startup_ms=hop_startup_ms,
            ub_tx_res=ub_tx_res, ub_rx_res=ub_rx_res,
            flow_tx_res=flow_tx_res, flow_rx_res=flow_rx_res,
            owner=owner,
        )

    cursor = rendezvous
    for p_idx, phase in enumerate(lowered.phases):
        phase_gate = (
            engine.submit(
                f"{name}:p{p_idx}:{phase.name}:start",
                after=(cursor,),
                latency=phase.startup_us / MS_PER_S,
                owner=owner,
            )
            if phase.startup_us > 0.0
            else cursor
        )
        by_round: dict[int, list[LoweredTransfer]] = {}
        for transfer in phase.transfers:
            by_round.setdefault(transfer.round_index, []).append(transfer)
        round_gate = phase_gate
        for round_index in sorted(by_round):
            round_done = []
            for t_idx, transfer in enumerate(by_round[round_index]):
                pool_key = (
                    (transfer.source, transfer.destination)
                    if lowered.uses_calibrated_startup else transfer.destination
                )
                _, arrivals = _submit_transfer_chunks(
                    engine, f"{name}:p{p_idx}:r{round_index}:t{t_idx}", transfer, round_gate,
                    band=lowered.band, credit_cap=credit_cap,
                    pool_name=credit_pools.get(pool_key),
                    hop_startup_ms=hop_startup_ms,
                    uses_calibrated_startup=lowered.uses_calibrated_startup,
                    ub_tx_res=ub_tx_res, ub_rx_res=ub_rx_res,
                    flow_tx_res=flow_tx_res, flow_rx_res=flow_rx_res, owner=owner,
                )
                round_done.extend(arrivals)
            round_gate = engine.submit(
                f"{name}:p{p_idx}:r{round_index}:done",
                after=tuple(round_done),
                owner=owner,
            )
        cursor = round_gate

    complete = engine.submit(f"{name}:complete", after=(cursor,), owner=owner)
    return {rank: complete for rank in lowered.group}
