# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified band-selected collective plan for Engine execution and accounting.

[Role]
  Bridge piecewise ``CollectiveBandSpec`` lowering (``protocol.py``) with
  production ``Execution`` / ``Topology`` so every band-declared collective
  builds ONE ``BandCollectivePlan`` driving both Engine submission and wire
  accounting (zero split-brain between ``joint_plan`` and ``accounting``).

[Invariants]
  * ``start`` / ``start_participants`` execute the exact ``LoweredCollective``
    (including declared ``band.algorithm``, ``band.startup_us`` per
    ``startup_scope``, ``band.credit_bytes``, and per-hop pipelining).
  * ``accounting`` derives ``wire_by_resource``, ``useful_by_resource``,
    ``transaction_frames``, and ``setup_ms`` directly from the same lowered
    transfers—never re-routing independently.
  * Preserves ``validate_path_model`` and ``ranks``/``groups`` interfaces
    expected by ``RingCollective``, ``PairwiseCollective``, and cohort launch.

[Timeouts & Locks]
  Pure in-memory lowering/accounting and Engine task submission; no I/O.

[Side-Effect Policy]
  Submits tasks/pools only to the caller-supplied Engine.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec, api_bytes_from_link_volume
from mindie_agent.sim.schema.operators import OpSpec, Work
from mindie_agent.sim.schema.parallel import ReshardAction

from ..communication import CommunicationWork
from .peer_traffic import PeerTraffic
from .ports import LoweredHop, PairKey, PortKey, SwitchKey, die_injection_resource_name
from .protocol import (
    EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
    MS_PER_S,
    LoweredCollective,
    LoweredPhase,
    _accumulate_resource_demand,
    _CollectiveTopology,
    _EvaluatedReceipt,
    _json_safe_rail,
    _ResourceRow,
    _unique,
    lower_collective,
    publish_evaluated_transport_receipt,
    submit_lowered_collective,
)
from .ring_pairwise import _joint_complete, _ready_by_rank
from .transport import CollectiveTopologySpec, TopologySource

if TYPE_CHECKING:
    from ..engine import Engine, Event
    from ..program.stages import KernelProgram, Stage
    from ..runtime.stage import Program, ProgramRuntime

_ObligationValue: TypeAlias = (
    str | int | float | tuple[int, ...] | tuple[str | int, ...] | tuple[tuple[int, ...], ...]
    | dict[PairKey, float] | dict[PortKey, float] | dict[SwitchKey, float]
    | dict[tuple[int, str], float] | dict[tuple[int, str, str, int | str], float]
    | dict[int, float] | dict[str, _ResourceRow] | tuple[_ResourceRow, ...]
)
_BandPlanKey: TypeAlias = tuple[str, tuple[tuple[
    tuple[int, ...], CollectiveBandSpec, float, float, float, float,
    tuple[tuple[str, int, tuple[int, ...]], ...],
], ...]]
_ObligationKey = TypeVar("_ObligationKey")


class _LocalWorkContext(Protocol):
    @property
    def op(self) -> OpSpec | None: ...

    @property
    def resource_names(self) -> Mapping[str, str]: ...

    @property
    def minimum_ms(self) -> float: ...

    def bind(self, work: Work, /) -> Mapping[str, float]: ...


class _BandTopology(TopologySource, _CollectiveTopology, Protocol):
    pass


class _ReshardTopology(TopologySource, Protocol):
    def directed_obligations_for_reshard(
        self, action: ReshardAction, *, replica: int = 0, stage: int = 0,
        stack: str = "default", expansion_mode: str | None = None, dtype: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None, collective_algorithm: str | None = None,
    ) -> tuple[LoweredCollective, ...]: ...


TWO_PHASES = 2
_POST_NETWORK_STAGE_NAMES = frozenset({
    "reduce_scatter", "all_gather", "peer_exchange", "unpack_store",
})
_BAND_FAMILY_ALIASES = MappingProxyType({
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
})


def _unwrap_collective_stages(stages_in: tuple[Stage, ...]) -> tuple[Stage, ...]:
    from ..program.stages import KernelProgram

    if (len(stages_in) == TWO_PHASES
            and stages_in[0].name == "setup"
            and stages_in[1].program.present
            and isinstance(stages_in[1].program.value, KernelProgram)):
        return stages_in[1].program.value.stages
    return stages_in


def _strip_stage_links(
    stg: Stage, after: tuple[str, ...], link_names: frozenset[str], *, exclude_band_plan: bool = False,
) -> Stage | None:
    if exclude_band_plan and (
        stg.program.present and isinstance(stg.program.value, BandCollectivePlan) or stg.name == "band_collective:local_hbm"
    ):
        return None
    local_work = {k: v for k, v in stg.work.items() if k not in link_names}
    local_caps = {k: v for k, v in stg.caps.items() if k not in link_names}
    local_place = {k: v for k, v in stg.placement.items() if k not in link_names}
    local_units = {k: v for k, v in stg.work_units.items() if k not in link_names}
    local_widened = tuple(k for k in stg.cohort_widened if k not in link_names)
    local_members = {k: v for k, v in stg.cohort_members.items() if k not in link_names}
    local_deliv = tuple((k, v) for k, v in stg.deliveries if k not in link_names)
    has_prog = (
        stg.program.present and not isinstance(stg.program.value, BandCollectivePlan)
        if exclude_band_plan else stg.program.present
    )
    has_local = bool(
        local_work or stg.metadata or local_deliv or stg.acquire
        or stg.free or stg.latency > 0.0 or has_prog or stg.fragment.present
    )
    if not has_local:
        return None
    return replace(
        stg,
        work=local_work,
        caps=local_caps,
        placement=local_place,
        work_units=local_units,
        cohort_widened=local_widened,
        cohort_members=local_members,
        deliveries=local_deliv,
        coupled=stg.coupled and bool(local_work),
        after=after,
        keep_empty=True,
    )


def _remap_stage_after(
    raw: tuple[str, ...], inherited: dict[str, tuple[str, ...]], valid: set[str]
) -> tuple[str, ...]:
    deps: list[str] = []
    for dep in raw:
        for target in inherited.get(dep, (dep,)):
            if target in valid and target not in deps:
                deps.append(target)
    return tuple(deps)


def _partition_pre_post_stages(stages_in: Sequence[Stage], link_names: frozenset[str]) -> tuple[list[Stage], list[Stage]]:
    """Split stages into pre-network vs link-coupled/post-network stages."""
    pre_stages = []
    post_stages = []
    post_names: set[str] = set()
    for stg in stages_in:
        is_post = (
            stg.program.present and isinstance(stg.program.value, BandCollectivePlan)
            or stg.name == "band_collective:local_hbm"
            or stg.name in _POST_NETWORK_STAGE_NAMES
            or bool(set(stg.work) & link_names)
            or any(dep in post_names for dep in stg.after)
        )
        if is_post:
            post_names.add(stg.name)
            post_stages.append(stg)
        else:
            pre_stages.append(stg)
    return pre_stages, post_stages


def _with_recomputed_phases(
    lowered: LoweredCollective, phases: Sequence[LoweredPhase], *, collective_startup_us: float | None = None,
) -> LoweredCollective:
    """Replace phases on ``lowered`` and recompute wire/payload totals."""
    per_rank = {rank: 0.0 for rank in lowered.group}
    total_wire = 0.0
    for phase in phases:
        for transfer in phase.transfers:
            if transfer.source in per_rank:
                per_rank[transfer.source] += transfer.payload_bytes
            total_wire += transfer.wire_bytes
    return replace(
        lowered,
        phases=tuple(phases),
        total_payload_bytes=math.fsum(per_rank.values()),
        total_wire_bytes=total_wire,
        per_rank_payload_bytes=tuple((r, per_rank[r]) for r in lowered.group),
        collective_startup_us=lowered.collective_startup_us if collective_startup_us is None else collective_startup_us,
    )


def _phase_slice_plan(plan: BandCollectivePlan, phase_index: int) -> BandCollectivePlan:
    """Slice one phase out of a multi-phase plan, charging collective startup once."""
    sliced_groups = tuple(
        replace(
            group,
            lowered=_with_recomputed_phases(
                group.lowered,
                (group.lowered.phases[phase_index],),
                collective_startup_us=(
                    group.lowered.collective_startup_us if phase_index == 0 else 0.0
                ),
            ),
        )
        for group in plan.groups
    )
    return replace(plan, groups=sliced_groups)


def _integer_peer_row(raw_row: Sequence[float], row_idx: int) -> tuple[int, ...]:
    """Apportion non-negative peer cells to integers conserving exact row sum."""
    n_ranks = len(raw_row)
    result = [0] * n_ranks
    diag = int(round(raw_row[row_idx])) if n_ranks else 0
    if n_ranks:
        result[row_idx] = diag
    off_cols = [c for c in range(n_ranks) if c != row_idx]
    if not off_cols:
        return tuple(result)
    off_vals = [float(raw_row[c]) for c in off_cols]
    target = int(round(math.fsum(off_vals)))
    floors = [int(math.floor(v)) for v in off_vals]
    rem = target - sum(floors)
    for c, base_val in zip(off_cols, floors, strict=True):
        result[c] = base_val
    if rem > 0:
        def remainder_order(index: int) -> tuple[float, int]:
            return -(off_vals[index] - floors[index]), (off_cols[index] - row_idx) % n_ranks

        order = sorted(range(len(off_cols)), key=remainder_order)
        for i in order[:rem]:
            result[off_cols[i]] += 1
    return tuple(result)


def _merge_demands(target: dict[_ObligationKey, float], values: Mapping[_ObligationKey, float]) -> None:
    for key, amount in values.items():
        target[key] = target.get(key, 0.0) + amount


def _hop_accounting_resources(
    hop: LoweredHop,
    namespace: str,
    inj_ceiling: float | None,
    extra_rates: dict[str, float],
) -> tuple[str, ...]:
    """Return simultaneous byte-denominated resources occupied by one lowered hop."""
    if inj_ceiling is None:
        return hop.resources
    out = list(hop.resources)
    ceil = float(inj_ceiling)
    tx_name = die_injection_resource_name(hop.source, "tx", namespace=namespace)
    if tx_name not in out:
        out.append(tx_name)
    extra_rates[tx_name] = ceil
    rx_name = die_injection_resource_name(hop.destination, "rx", namespace=namespace)
    if rx_name not in out:
        out.append(rx_name)
    extra_rates[rx_name] = ceil
    return tuple(out)


@dataclass(frozen=True)
class BandCollectiveGroup:
    """One physical group inside a ``BandCollectivePlan``."""

    ranks: tuple[int, ...]
    lowered: LoweredCollective

    @property
    def rounds(self) -> int:
        return sum(phase.rounds for phase in self.lowered.phases)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        return submit_lowered_collective(
            engine, name, self.lowered, ready_by_rank, owner=owner
        )


@dataclass(frozen=True)
class _BandCollectivePlanFields:
    family: str
    groups: tuple[BandCollectiveGroup, ...]
    topology: CollectiveTopologySpec = field(repr=False)
    group_axis: str = ""
    group_size: int = 0


@dataclass(frozen=True, init=False)
class BandCollectivePlan(_BandCollectivePlanFields):
    """Single band-selected collective plan owning both execution & accounting."""

    def __init__(
        self, family: str, groups: tuple[BandCollectiveGroup, ...],
        topology: CollectiveTopologySpec | TopologySource, group_axis: str = "", group_size: int = 0,
    ) -> None:
        _BandCollectivePlanFields.__init__(
            self, family, groups, CollectiveTopologySpec.snapshot(topology), group_axis, group_size,
        )

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups for rank in group.ranks}))

    @property
    def resolved_group_size(self) -> int:
        if self.group_size > 0:
            return self.group_size
        return max((len(group.ranks) for group in self.groups), default=0)

    def directed_obligations(self, *, source_ranks: Iterable[int] | None = None) -> dict[str, _ObligationValue]:
        """[Cohesive-Pipeline] Aggregate directed pair, port, die, rail, switch, and resource obligations."""
        sources = (
            None if source_ranks is None
            else frozenset(int(rank) for rank in source_ranks)
        )
        if sources is not None and set(self.ranks) <= sources:
            sources = None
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
        resources: dict[str, _ResourceRow] = {}
        src_resources: dict[tuple[int, str], _ResourceRow] = {}
        source_transfers: dict[int, _ResourceRow] = {}
        source_dies: dict[tuple[int, int, str], _ResourceRow] = {}
        represented_sources: set[int] = set()
        self_copies: dict[int, float] = {}
        scopes_seen: list[str] = []
        rails_seen: list[int | str] = []
        total_payload = 0.0
        total_wire = 0.0
        resolved_axis = self.group_axis

        for group in self.groups:
            obs = group.lowered.directed_obligations(source_ranks=sources)
            if not resolved_axis and obs["group_axis"]:
                resolved_axis = str(obs["group_axis"])
            represented_sources.update(int(r) for r in (obs.get("source_ranks") or ()))
            total_payload += float(obs["total_payload_bytes"])
            total_wire += float(obs["total_wire_bytes"])
            for st in obs.get("source_transfer_totals") or ():
                src_rk = int(st["source_rank"])
                row = source_transfers.get(src_rk)
                if row is None:
                    source_transfers[src_rk] = {
                        "source_rank": src_rk,
                        "payload_bytes": float(st["payload_bytes"]),
                        "wire_bytes": float(st["wire_bytes"]),
                        "transfers": int(st.get("transfers", 1) or 0),
                    }
                else:
                    row["payload_bytes"] = float(row["payload_bytes"]) + float(st["payload_bytes"])
                    row["wire_bytes"] = float(row["wire_bytes"]) + float(st["wire_bytes"])
                    row["transfers"] = int(row["transfers"]) + int(st.get("transfers", 1) or 0)
            for sd in obs.get("source_die_totals") or ():
                sd_key = (int(sd["source_rank"]), int(sd["rank"]), str(sd["direction"]))
                sd_row = source_dies.get(sd_key)
                if sd_row is None:
                    source_dies[sd_key] = {
                        "source_rank": sd_key[0],
                        "rank": sd_key[1],
                        "direction": sd_key[2],
                        "wire_bytes": float(sd["wire_bytes"]),
                        "payload_bytes": float(sd["payload_bytes"]),
                    }
                else:
                    sd_row["wire_bytes"] = float(sd_row["wire_bytes"]) + float(sd["wire_bytes"])
                    sd_row["payload_bytes"] = float(sd_row["payload_bytes"]) + float(sd["payload_bytes"])
            for scope in obs["scopes"]:
                if scope not in scopes_seen:
                    scopes_seen.append(scope)
            for rail in obs["rails"]:
                if rail not in rails_seen:
                    rails_seen.append(rail)
            _merge_demands(pair_wire, obs["pair_bytes"])
            _merge_demands(pair_payload, obs["pair_payload_bytes"])
            _merge_demands(port_wire, obs["port_bytes"])
            _merge_demands(port_payload, obs["port_payload_bytes"])
            _merge_demands(die_wire, obs["die_bytes"])
            _merge_demands(die_payload, obs["die_payload_bytes"])
            _merge_demands(die_rail_wire, obs["die_rail_bytes"])
            _merge_demands(die_rail_payload, obs["die_rail_payload_bytes"])
            _merge_demands(switch_wire, obs["switch_bytes"])
            _merge_demands(switch_payload, obs["switch_payload_bytes"])
            _merge_demands(self_copies, obs["self_copy_bytes_by_rank"])
            for res_name, item in obs["resources"].items():
                _accumulate_resource_demand(
                    resources,
                    res_name,
                    payload_bytes=float(item["payload_bytes"]),
                    wire_bytes=float(item["wire_bytes"]),
                    frames=int(item["frames"]),
                    capacity_bytes_per_ms=float(item["capacity_bytes_per_ms"]),
                    service_capacity_bytes_per_ms=float(
                        item.get("service_capacity_bytes_per_ms", item["capacity_bytes_per_ms"])
                    ),
                    scope=str(item["scope"]),
                    rail=_json_safe_rail(item["rail"]),
                    channel=str(item["channel"]),
                    kind=str(item["kind"]),
                    service_ms=float(item.get("service_ms", 0.0) or 0.0),
                    matched_service_ms=float(
                        item.get("matched_service_ms", item.get("service_ms", 0.0)) or 0.0
                    ),
                )
            for entry in obs.get("source_resource_demands") or ():
                src_rk = int(entry["source_rank"])
                res_name = str(entry["resource"])
                _accumulate_resource_demand(
                    src_resources,
                    (src_rk, res_name),
                    payload_bytes=float(entry["payload_bytes"]),
                    wire_bytes=float(entry["wire_bytes"]),
                    frames=int(entry["frames"]),
                    capacity_bytes_per_ms=float(entry["capacity_bytes_per_ms"]),
                    service_capacity_bytes_per_ms=float(
                        entry.get("service_capacity_bytes_per_ms", entry["capacity_bytes_per_ms"])
                    ),
                    scope=str(entry["scope"]),
                    rail=_json_safe_rail(entry["rail"]),
                    channel=str(entry["channel"]),
                    kind=str(entry["kind"]),
                    service_ms=float(entry.get("service_ms", 0.0) or 0.0),
                    matched_service_ms=float(
                        entry.get("matched_service_ms", entry.get("service_ms", 0.0)) or 0.0
                    ),
                    extra={"source_rank": src_rk, "resource": res_name},
                )

        max_svc = max((float(item["service_ms"]) for item in resources.values()), default=0.0)
        max_matched_svc = max(
            (float(item.get("matched_service_ms", item["service_ms"])) for item in resources.values()),
            default=0.0,
        )
        algos = _unique(str(g.lowered.band.algorithm) for g in self.groups if g.lowered.band.algorithm)
        comm_ids = _unique(str(g.lowered.communicator_id) for g in self.groups if g.lowered.communicator_id)
        coset_ids = _unique(str(g.lowered.coset_id) for g in self.groups if g.lowered.coset_id)
        ordered_groups = tuple(tuple(int(r) for r in group.ranks) for group in self.groups)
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
            "collective": self.family,
            "algorithm": algos[0] if len(algos) == 1 else ",".join(algos),
            "communicator_id": comm_ids[0] if len(comm_ids) == 1 else ",".join(comm_ids),
            "coset_id": coset_ids[0] if len(coset_ids) == 1 else ",".join(coset_ids),
            "group_axis": resolved_axis,
            "group_size": self.resolved_group_size,
            "groups": ordered_groups,
            "participants": self.ranks,
            "ranks": self.ranks,
            "source_ranks": tuple(sorted(represented_sources)),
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
    ) -> _EvaluatedReceipt:
        """Publish the canonical JSON-safe evaluated transport receipt for this plan."""
        return publish_evaluated_transport_receipt(
            self,
            op_id=op_id,
            replica=replica,
            stage=stage,
            family=family or self.family,
            invocation_id=invocation_id,
            group_axis=self.group_axis,
            group_size=self.resolved_group_size,
            source_ranks=source_ranks,
        )

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner
        )
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        _ready_by_rank(self.ranks, ready_by_rank)
        events: dict[int, Event] = {}
        for index, group in enumerate(self.groups):
            part = group.start_participants(
                engine,
                f"{name}:group{index}",
                {rank: ready_by_rank[rank] for rank in group.ranks},
                owner=owner,
            )
            overlap = set(events) & set(part)
            if overlap:
                raise ModelingError(
                    "band_collective_rank_accounted_twice:"
                    + ",".join(map(str, sorted(overlap)))
                )
            events.update(part)
        if set(events) != set(self.ranks):
            raise ModelingError("band_collective_group_completion_missing")
        return events

    def validate_path_model(self, path_model: str) -> None:
        if path_model not in {"direct", "store_forward"}:
            raise ModelingError(f"band_collective_path_model_unsupported:{path_model}")
        if path_model == "direct":
            for group in self.groups:
                for phase in group.lowered.phases:
                    for transfer in phase.transfers:
                        if len(transfer.hops) != 1:
                            raise ModelingError(
                                "ring_collective_multihop_requires_store_forward_declaration"
                            )

    def register_die_injection_resources(self, engine: Engine) -> None:
        """Ensure ``engine`` owns declared ``ub_inj:*`` rows for hops whose links exist."""
        from ..engine import Resource

        new_res = []
        seen: set[str] = set()
        for group in self.groups:
            lowered = group.lowered
            ceil = lowered.die_injection_ceiling_bytes_per_ms
            if ceil is None:
                continue
            ns = lowered.namespace
            hops = (
                hop
                for phase in lowered.phases
                for transfer in phase.transfers
                for hop in transfer.hops
            )
            for hop in hops:
                link_resources = {
                    res for res in hop.resources
                    if not (res.startswith("ub_inj:") or ":ub_inj:" in res)
                }
                if not link_resources.issubset(engine.resources):
                    continue
                for rank, direction in ((hop.source, "tx"), (hop.destination, "rx")):
                    rname = die_injection_resource_name(rank, direction, namespace=ns)
                    if rname not in engine.resources and rname not in seen:
                        seen.add(rname)
                        new_res.append(Resource(rname, float(ceil), "bytes"))
        if new_res:
            engine.extend(tuple(new_res))

    def accounting(self, *, source_ranks: Iterable[int] | None = None) -> CommunicationWork:
        """Derive wire, useful, framing, and setup accounting from this plan."""
        sources = (
            None if source_ranks is None
            else frozenset(int(rank) for rank in source_ranks)
        )
        if sources is not None and set(self.ranks) <= sources:
            sources = None
        useful_by_rank: dict[int, float] = {}
        useful_by_res: dict[str, float] = {}
        wire_by_res: dict[str, float] = {}
        transactions: dict[str, int] = {}
        transaction_frames: dict[str, tuple[int, int]] = {}
        extra_rates: dict[str, float] = {}
        message_count = 0
        routed_useful = 0.0
        physical_wire = 0.0
        setup_ms = 0.0
        max_path_latency = 0.0

        for group in self.groups:
            lowered = group.lowered
            band = lowered.band
            ns = lowered.namespace
            inj_ceil = lowered.die_injection_ceiling_bytes_per_ms
            frame_pair = (
                int(band.payload_bytes_per_frame),
                int(band.wire_bytes_per_frame),
            )
            hop_startup_ms = (
                0.0
                if lowered.uses_calibrated_startup
                else (band.startup_us / MS_PER_S if band.startup_scope == "hop" else 0.0)
            )
            group_setup = lowered.collective_startup_us / MS_PER_S
            group_matched = sources is None
            for phase in lowered.phases:
                round_latencies: dict[int, float] = {}
                phase_matched = sources is None
                for transfer in phase.transfers:
                    if sources is not None and transfer.source not in sources:
                        continue
                    group_matched = True
                    phase_matched = True
                    message_count += 1
                    useful_by_rank[transfer.source] = (
                        useful_by_rank.get(transfer.source, 0.0)
                        + transfer.payload_bytes
                    )
                    path_lat = 0.0
                    for hop in transfer.hops:
                        routed_useful += transfer.payload_bytes
                        physical_wire += transfer.wire_bytes
                        hop_resources = _hop_accounting_resources(
                            hop, ns, inj_ceil, extra_rates,
                        )
                        for res in hop_resources:
                            useful_by_res[res] = (
                                useful_by_res.get(res, 0.0) + transfer.payload_bytes
                            )
                            wire_by_res[res] = (
                                wire_by_res.get(res, 0.0) + transfer.wire_bytes
                            )
                            transactions[res] = (
                                transactions.get(res, 0) + transfer.frames
                            )
                            transaction_frames[res] = frame_pair
                        if lowered.uses_calibrated_startup:
                            hop_lat = hop.switch_propagation_ms
                        elif band.startup_us > 0.0:
                            hop_lat = hop_startup_ms + hop.switch_propagation_ms
                        else:
                            hop_lat = hop.propagation_ms
                        path_lat += hop_lat
                    max_path_latency = max(max_path_latency, path_lat)
                    round_latency = round_latencies.get(transfer.round_index)
                    if round_latency is None or path_lat > round_latency:
                        round_latencies[transfer.round_index] = path_lat
                if phase_matched:
                    group_setup += phase.startup_us / MS_PER_S
                    group_setup += sum(round_latencies.values())
            if group_matched:
                setup_ms = max(setup_ms, group_setup)

        work = CommunicationWork(
            useful_by_rank,
            useful_by_res,
            wire_by_res,
            transactions,
            transaction_frames,
            message_count,
            setup_ms,
            routed_useful,
            physical_wire,
            max_path_latency,
        )
        return self.topology._work_with_capacity(
            work, extra_rates=extra_rates or None,
        )

    def cache_key(self) -> _BandPlanKey:
        """Return a stable structural key for Execution program caching."""
        return (
            self.family,
            tuple(
                (group.ranks, group.lowered.band, group.lowered.api_bytes_per_rank,
                 group.lowered.total_wire_bytes, group.lowered.collective_startup_us,
                 group.lowered.local_hbm_bytes_per_rank,
                 tuple(
                     (p.name, len(p.transfers), tuple(sorted({t.source for t in p.transfers})))
                     for p in group.lowered.phases
                 ))
                for group in self.groups
            ),
        )

    def scoped_to_ranks(
        self,
        local_ranks: frozenset[int],
        *,
        available_resources: Collection[str],
    ) -> BandCollectivePlan | None:
        """Retain local-rank/relay transfers and member HBM staging on an isolated engine."""
        scoped_groups: list[BandCollectiveGroup] = []
        for group in self.groups:
            has_member = bool(set(group.ranks) & local_ranks)
            lowered = group.lowered
            scoped_phases = []
            for phase in lowered.phases:
                kept_transfers = []
                for transfer in phase.transfers:
                    endpoint_local = (
                        transfer.source in local_ranks
                        or transfer.destination in local_ranks
                    )
                    kept_hops = []
                    for hop in transfer.hops:
                        if not (
                            endpoint_local
                            or hop.source in local_ranks
                            or hop.destination in local_ranks
                        ):
                            continue
                        res = tuple(r for r in hop.resources if r in available_resources)
                        if res:
                            kept_hops.append(replace(hop, resources=res))
                    if kept_hops:
                        orig_has_per_hop = any(
                            h.flow_cap_bytes_per_ms is not None for h in transfer.hops
                        )
                        kept_caps = [
                            h.flow_cap_bytes_per_ms for h in kept_hops
                            if h.flow_cap_bytes_per_ms is not None
                        ]
                        kept_cap = (
                            min(kept_caps) if kept_caps
                            else (None if orig_has_per_hop else transfer.flow_cap_bytes_per_ms)
                        )
                        kept_transfers.append(replace(
                            transfer,
                            hops=tuple(kept_hops),
                            flow_cap_bytes_per_ms=kept_cap,
                        ))
                scoped_phases.append(replace(phase, transfers=tuple(kept_transfers)))
            if not has_member and not any(p.transfers for p in scoped_phases):
                continue
            scoped_lowered = _with_recomputed_phases(lowered, scoped_phases)
            if not has_member:
                scoped_lowered = replace(scoped_lowered, local_hbm_bytes_per_rank=0.0)
            scoped_groups.append(replace(group, lowered=scoped_lowered))
        if not scoped_groups:
            return None
        return replace(self, groups=tuple(scoped_groups))

    def _append_local_hbm(self, context: _LocalWorkContext, out: list[Stage], after: tuple[str, ...]) -> tuple[str, ...]:
        from ..program.stages import Stage

        local_hbm = max(
            (float(g.lowered.local_hbm_bytes_per_rank) for g in self.groups),
            default=0.0,
        )
        op_hbm = context.op.hbm_bytes if context.op is not None else 0.0
        if local_hbm > 0.0 and op_hbm <= 0.0 and "hbm" in context.resource_names:
            hbm_stage_name = "band_collective:local_hbm"
            out.append(Stage(
                hbm_stage_name,
                work=context.bind(Work(resources={"hbm": local_hbm})),
                after=after,
            ))
            return (hbm_stage_name,)
        return after

    def _can_interleave_two_phase_ar(self, post_stages: Sequence[Stage], link_names: frozenset[str]) -> bool:
        if not self.groups:
            return False
        if not all(
            len(g.lowered.phases) == TWO_PHASES
            and not any(p.pipelined_slices for p in g.lowered.phases)
            and g.lowered.phases[0].name == "reduce_scatter"
            and g.lowered.phases[1].name == "all_gather"
            for g in self.groups
        ):
            return False
        return any(
            stg.name == "reduce_scatter"
            and _strip_stage_links(stg, (), link_names) is not None
            for stg in post_stages
        )

    def lower_with_local_work(self, context: _LocalWorkContext, base_program: Program) -> Program:
        """Wrap this lowered collective plan inside causally ordered local stages."""
        from ..program.stages import KernelProgram, Stage

        # Typed leaves own their transport and stream linkage. Only the legacy
        # stage DAG has standalone link stages that can be replaced by this plan.
        if not isinstance(base_program, KernelProgram) or any(
            stg.program.present and isinstance(stg.program.value, BandCollectivePlan) for stg in base_program.stages
        ):
            return base_program
        link_names = frozenset(self.accounting().wire_by_resource)
        stages_in = _unwrap_collective_stages(base_program.stages)
        pre_stages, post_stages = _partition_pre_post_stages(stages_in, link_names)
        mid_stages = [s for s in post_stages if s.name != "unpack_store"]
        unpack_stages = [s for s in post_stages if s.name == "unpack_store"]

        out: list[Stage] = []
        valid: set[str] = set()
        inherited: dict[str, tuple[str, ...]] = {}
        consumed_by_downstream: set[str] = set()
        for stg in pre_stages:
            eff_after = _remap_stage_after(stg.after, inherited, valid)
            kept = _strip_stage_links(stg, eff_after, link_names)
            if kept is None:
                inherited[stg.name] = eff_after
                continue
            out.append(kept)
            valid.add(kept.name)
            consumed_by_downstream.update(eff_after)

        pre_terminals = tuple(s.name for s in out if s.name not in consumed_by_downstream)
        reserved = valid | {s.name for s in post_stages}
        if self._can_interleave_two_phase_ar(mid_stages, link_names):
            rs_net = "band_collective:rs_net"
            ag_net = "band_collective:ag_net"
            rs_idx = next(i for i, s in enumerate(mid_stages) if s.name == "reduce_scatter")
            out.append(Stage(
                rs_net, after=pre_terminals, program=Slot.of(_phase_slice_plan(self, 0)), keep_empty=True,
            ))
            rs_valid: set[str] = {rs_net}
            rs_inherited: dict[str, tuple[str, ...]] = {}
            rs_consumed: set[str] = set()
            rs_added: list[str] = []
            for stg in mid_stages[:rs_idx + 1]:
                internal = _remap_stage_after(stg.after, rs_inherited, rs_valid)
                eff_after = internal or (rs_net,)
                kept = _strip_stage_links(stg, eff_after, link_names)
                if kept is None:
                    rs_inherited[stg.name] = eff_after
                    continue
                out.append(kept)
                rs_valid.add(kept.name)
                rs_consumed.update(eff_after)
                rs_added.append(kept.name)
            rs_terminals = tuple(name for name in rs_added if name not in rs_consumed) or (rs_net,)
            out.append(Stage(
                ag_net, after=rs_terminals, program=Slot.of(_phase_slice_plan(self, 1)), keep_empty=True,
            ))
            net_root = ag_net
            remaining_mid = mid_stages[rs_idx + 1:]
        else:
            plan_name = "band_collective" if "band_collective" not in reserved else "band_collective:plan"
            out.append(Stage(plan_name, after=pre_terminals, program=Slot.of(self), keep_empty=True))
            net_root = plan_name
            remaining_mid = mid_stages

        post_valid: set[str] = {net_root}
        post_inherited: dict[str, tuple[str, ...]] = {}
        post_consumed: set[str] = set()
        mid_added: list[str] = []
        for stg in remaining_mid:
            internal = _remap_stage_after(stg.after, post_inherited, post_valid)
            eff_after = internal or (net_root,)
            kept = _strip_stage_links(stg, eff_after, link_names)
            if kept is None:
                post_inherited[stg.name] = eff_after
                continue
            out.append(kept)
            post_valid.add(kept.name)
            post_consumed.update(eff_after)
            mid_added.append(kept.name)

        mid_terminals = tuple(name for name in mid_added if name not in post_consumed) or (net_root,)
        hbm_roots = self._append_local_hbm(context, out, mid_terminals)
        post_valid.update(hbm_roots)
        for stg in unpack_stages:
            internal = _remap_stage_after(stg.after, post_inherited, post_valid)
            eff_after = _unique((*hbm_roots, *internal))
            kept = _strip_stage_links(stg, eff_after, link_names)
            if kept is None:
                post_inherited[stg.name] = eff_after
                continue
            out.append(kept)
            post_valid.add(kept.name)

        return KernelProgram(tuple(out), minimum_ms=context.minimum_ms)

    def split_local_programs(
        self, context: _LocalWorkContext, base_program: KernelProgram, *, extra_link_names: frozenset[str] = frozenset(),
    ) -> tuple[KernelProgram | None, KernelProgram | None]:
        """Split a collective program into link-stripped ``(pre_program, post_program)``.

        Used by cohort-wide scheduling so each replica executes its local pack
        stages before ONE shared ``BandCollectivePlan`` network submission and
        runs its local reduction/HBM/unpack stages strictly after rank arrivals.
        """
        from ..program.stages import KernelProgram

        link_names = frozenset(self.accounting().wire_by_resource) | frozenset(extra_link_names)
        stages_in = _unwrap_collective_stages(base_program.stages)
        pre_stages, post_stages = _partition_pre_post_stages(stages_in, link_names)
        mid_stages = [s for s in post_stages if s.name != "unpack_store"]
        unpack_stages = [s for s in post_stages if s.name == "unpack_store"]

        pre_out = []
        pre_valid: set[str] = set()
        pre_inherited: dict[str, tuple[str, ...]] = {}
        for stg in pre_stages:
            eff_after = _remap_stage_after(stg.after, pre_inherited, pre_valid)
            kept = _strip_stage_links(stg, eff_after, link_names, exclude_band_plan=True)
            if kept is None:
                pre_inherited[stg.name] = eff_after
                continue
            pre_out.append(kept)
            pre_valid.add(kept.name)

        post_out = []
        post_valid: set[str] = set()
        post_inherited: dict[str, tuple[str, ...]] = {}
        post_consumed: set[str] = set()
        mid_added: list[str] = []
        for stg in mid_stages:
            eff_after = _remap_stage_after(stg.after, post_inherited, post_valid)
            kept = _strip_stage_links(stg, eff_after, link_names, exclude_band_plan=True)
            if kept is None:
                post_inherited[stg.name] = eff_after
                continue
            post_out.append(kept)
            post_valid.add(kept.name)
            post_consumed.update(eff_after)
            mid_added.append(kept.name)

        mid_terminals = tuple(name for name in mid_added if name not in post_consumed)
        hbm_roots = self._append_local_hbm(context, post_out, mid_terminals)
        post_valid.update(hbm_roots)
        for stg in unpack_stages:
            internal = _remap_stage_after(stg.after, post_inherited, post_valid)
            eff_after = _unique((*hbm_roots, *internal))
            kept = _strip_stage_links(stg, eff_after, link_names, exclude_band_plan=True)
            if kept is None:
                post_inherited[stg.name] = eff_after
                continue
            post_out.append(kept)
            post_valid.add(kept.name)

        pre_prog = KernelProgram(tuple(pre_out), minimum_ms=0.0) if pre_out else None
        post_prog = KernelProgram(tuple(post_out), minimum_ms=0.0) if post_out else None
        return pre_prog, post_prog


def build_band_collective_plan(
    topology: _BandTopology,
    family: str,
    unique_groups: tuple[tuple[int, ...], ...],
    volume_by_rank: Mapping[int, float],
    *,
    peer: PeerTraffic | None = None,
    stack: str = "default",
    expansion_mode: str | None = None,
    dtype: str | None = None,
    rail_id: int | str | None = None,
    collective_algorithm: str | None = None,
    group_axis: str = "",
    communicator_id: str = "",
    api_override: Slot[float] = EMPTY_SLOT,
    local_copy_bytes: Slot[float] = EMPTY_SLOT,
    local_copy_by_rank: Slot[tuple[int, ...]] = EMPTY_SLOT,
) -> BandCollectivePlan:
    """Lower all groups in a cohort through ``lower_collective`` into one plan."""
    raw_family = family.strip().lower()
    norm_family = _BAND_FAMILY_ALIASES.get(raw_family, raw_family)
    resolved_algo = collective_algorithm.strip() if collective_algorithm else None
    if local_copy_bytes.present:
        local = local_copy_bytes.value
        if not math.isfinite(local) or local < 0 or local != int(local):
            raise ModelingError(f"alltoallv_local_copy_bytes_invalid:{local}")
        local_copy = int(local)
    else:
        local_copy = None
    resolved_size = max((len(ranks) for ranks in unique_groups), default=0)
    groups: list[BandCollectiveGroup] = []
    for idx, ranks in enumerate(unique_groups):
        n_ranks = len(ranks)
        group_peer = peer
        if norm_family == "alltoallv" or group_peer is not None:
            if group_peer is None:
                raise ModelingError("pairwise_collective_alltoallv_requires_explicit_peer_matrix")
            if group_peer.direction == "transpose":
                fwd_peer = group_peer.transposed()
                fwd_matrix = tuple(
                    _integer_peer_row(
                        tuple(fwd_peer.payload(r, c) for c in range(n_ranks)), r
                    )
                    for r in range(n_ranks)
                )
                matrix = tuple(
                    tuple(fwd_matrix[c][r] for c in range(n_ranks))
                    for r in range(n_ranks)
                )
            else:
                matrix = tuple(
                    _integer_peer_row(
                        tuple(group_peer.payload(r, c) for c in range(n_ranks)), r
                    )
                    for r in range(n_ranks)
                )
            local_diag = (
                local_copy_by_rank.value if local_copy_by_rank.present
                else (local_copy,) * n_ranks if local_copy is not None else None
            )
            if local_diag is not None:
                if len(local_diag) != n_ranks:
                    raise ModelingError(f"alltoallv_local_copy_bytes_shape_invalid:{n_ranks}")
                if any(type(amount) is not int or amount < 0 for amount in local_diag):
                    raise ModelingError("alltoallv_local_copy_bytes_invalid")
                matrix = tuple(
                    tuple(
                        local_diag[r] if r == c else matrix[r][c]
                        for c in range(n_ranks)
                    )
                    for r in range(n_ranks)
                )
            send_splits = tuple(sum(row) for row in matrix)
            recv_splits = tuple(
                sum(matrix[r][c] for r in range(n_ranks))
                for c in range(n_ranks)
            )
            api_bytes = float(max(send_splits)) if send_splits else 0.0
            lowered = lower_collective(
                "alltoallv", ranks, topology, api_bytes,
                stack=stack, expansion_mode=expansion_mode,
                peer_matrix=matrix, send_splits=send_splits, recv_splits=recv_splits,
                communicator_id=communicator_id,
                coset_id=f"g{idx}",
                dtype=dtype,
                group_axis=group_axis,
                rail_id=rail_id,
                collective_algorithm=resolved_algo,
            )
        else:
            volumes = {rank: volume_by_rank[rank] for rank in ranks}
            if len(set(volumes.values())) > 1:
                if norm_family != "alltoall":
                    raise ModelingError("ring_collective_requires_equal_per_rank_volume")
                matrix = tuple(
                    _integer_peer_row(
                        tuple(
                            0.0 if r_i == c_i else volumes[ranks[r_i]] / float(n_ranks - 1)
                            for c_i in range(n_ranks)
                        ),
                        r_i,
                    )
                    for r_i in range(n_ranks)
                )
                send_splits = tuple(sum(row) for row in matrix)
                recv_splits = tuple(
                    sum(matrix[r_i][c_i] for r_i in range(n_ranks))
                    for c_i in range(n_ranks)
                )
                api_bytes = float(max(send_splits)) if send_splits else 0.0
                lowered = lower_collective(
                    "alltoallv", ranks, topology, api_bytes,
                    stack=stack, expansion_mode=expansion_mode,
                    peer_matrix=matrix, send_splits=send_splits, recv_splits=recv_splits,
                    communicator_id=communicator_id,
                    coset_id=f"g{idx}",
                    dtype=dtype,
                    group_axis=group_axis,
                    rail_id=rail_id,
                    collective_algorithm=resolved_algo,
                )
            else:
                vol = next(iter(volumes.values()), 0.0)
                api_bytes = api_bytes_from_link_volume(norm_family, n_ranks, vol, api_override)
                lowered = lower_collective(
                    norm_family, ranks, topology, api_bytes,
                    stack=stack, expansion_mode=expansion_mode,
                    communicator_id=communicator_id,
                    coset_id=f"g{idx}",
                    dtype=dtype,
                    group_axis=group_axis,
                    rail_id=rail_id,
                    collective_algorithm=resolved_algo,
                )
        groups.append(BandCollectiveGroup(ranks=ranks, lowered=lowered))
    return BandCollectivePlan(
        family=norm_family,
        groups=tuple(groups),
        topology=topology,
        group_axis=group_axis,
        group_size=resolved_size,
    )


def build_band_collective_plan_from_reshard(
    topology: _ReshardTopology,
    action: ReshardAction,
    *,
    replica: int = 0,
    stage: int = 0,
    stack: str = "default",
    expansion_mode: str | None = None,
    dtype: str | None = None,
    metadata: Mapping[str, JsonValue] | None = None,
    collective_algorithm: str | None = None,
) -> BandCollectivePlan | None:
    """Lower an L0 ``ReshardAction`` directly into a ``BandCollectivePlan``."""
    raw_algo = (
        collective_algorithm
        if collective_algorithm is not None
        else ((metadata or {}).get("collective_algorithm") if metadata else None)
    )
    resolved_algo = str(raw_algo).strip() if raw_algo else None
    lowered_list = topology.directed_obligations_for_reshard(
        action,
        replica=replica,
        stage=stage,
        stack=stack,
        expansion_mode=expansion_mode,
        dtype=dtype,
        metadata=metadata,
        collective_algorithm=resolved_algo,
    )
    if not lowered_list:
        return None
    groups = tuple(
        BandCollectiveGroup(ranks=item.group, lowered=item)
        for item in lowered_list
    )
    return BandCollectivePlan(
        family=str(lowered_list[0].collective),
        groups=groups,
        topology=topology,
        group_axis=action.axis,
        group_size=max((len(item.group) for item in lowered_list), default=0),
    )


__all__ = (
    "BandCollectiveGroup",
    "BandCollectivePlan",
    "EVALUATED_TRANSPORT_RECEIPT_SCHEMA",
    "api_bytes_from_link_volume",
    "build_band_collective_plan",
    "build_band_collective_plan_from_reshard",
    "publish_evaluated_transport_receipt",
)
