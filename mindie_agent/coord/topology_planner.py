# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Pure in-memory generic Ascend topology planner and fail-closed placement filter.

[Invariants]
- Zero hardcoded site-specific card-count policies; supports any legal N >= 1 across A2/A3/A5/310P.
- Strictly preserves A3 (910C) dual-Die sibling pairs (2k, 2k+1) under `same_npu_dual_die` and
  prefers intact pairs under `intra_node_hccs`, `disaggregated_pd_pair`, and `multi_node_roce`.
- Fail-closed placement filtering rejects unobserved VRAM (`vram_free_observed=False`), probe errors,
  and insufficient HBM/CPU/RAM with structured per-host shortfall reasons.
- `validate_user_env` rejects overrides of RESERVED_ENV_KEYS / RESERVED_ENV_PREFIXES with ValueError.
[Timeouts & Locks] Pure O(hosts * dies) in-memory computation (<1ms); zero I/O or locks.
[Side-Effect Policy] Pure module; never touches filesystem, network, or subprocesses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.ascend_topology import (
    is_a3_dual_die_aligned,
    is_contiguous,
    is_contiguous_pow2,
    partition_a3_siblings,
)
from mindie_agent.contracts.ascend_topology import (
    is_power_of_two as is_power_of_two,
)
from mindie_agent.coord.api import (
    CapacityRecommendation,
    ChipFamily,
    FleetProbeSnapshot,
    GangLeaseSpec,
    HostProbeResult,
    MachineRecord,
    NpuDeviceState,
    TopologyStrategy,
)
from mindie_agent.coord.api import (
    validate_user_env as validate_user_env,
)

__all__ = (
    "HostShortfall",
    "PlacementConstraints",
    "PlannedNode",
    "TopologyPlan",
    "TopologyPlanError",
    "filter_eligible_hosts",
    "is_power_of_two",
    "plan_gang",
    "plan_topology",
    "recommend_topology_capacity",
    "select_devices_for_host",
    "validate_user_env",
)

NodeRole = Literal["worker", "prefill", "decode"]

class TopologyPlanError(ValueError):
    """Raised when topology arguments are invalid or cluster capacity cannot satisfy constraints."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        is_usage_error: bool = False,
        shortfalls: tuple[HostShortfall, ...] = (),
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.is_usage_error = is_usage_error
        self.shortfalls = shortfalls


@dataclass(frozen=True, slots=True)
class PlacementConstraints:
    """Fail-closed lightweight placement constraints (zero RuntimePool/npu-top coupling)."""

    chip_family: ChipFamily | None = None
    per_die_hbm_mb: int = 0
    min_hbm_mb: int = 0
    min_cpu_cores: int | None = None
    min_memory_mb: int | None = None
    require_observed: bool = True
    allow_shared: bool = False

    @property
    def effective_hbm_mb(self) -> int:
        return max(0, int(self.per_die_hbm_mb), int(self.min_hbm_mb))


@dataclass(frozen=True, slots=True)
class HostShortfall:
    """Structured explanation for why a host was disqualified or fell short."""

    alias: str
    canonical_host_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class PlannedNode:
    """Deterministic per-node device allocation produced by topology planning."""

    alias: str
    ssh_host: str
    ssh_port: int
    canonical_host_id: str
    chip_family: ChipFamily
    role: NodeRole
    node_rank: int
    allowed_phy_ids: tuple[int, ...]
    ascend_rt_visible_devices: str
    min_free_hbm_mb: int
    is_dual_die_aligned: bool
    is_contiguous_pow2: bool

    @property
    def nproc_per_node(self) -> int:
        return len(self.allowed_phy_ids)


@dataclass(frozen=True, slots=True)
class TopologyPlan:
    """Complete deterministic multi- or single-node placement plan."""

    strategy: TopologyStrategy
    total_count: int
    nodes: tuple[PlannedNode, ...]
    symmetric: bool
    shortfalls: tuple[HostShortfall, ...] = ()


@dataclass(frozen=True, slots=True)
class _EligibleHost:
    host: HostProbeResult
    ssh_host: str
    ssh_port: int
    chip_family: ChipFamily
    devices: tuple[NpuDeviceState, ...]


def _split_canonical_host_id(canonical_host_id: str) -> tuple[str, int]:
    """Parse `host:port` canonical_host_id into (host, port)."""
    raw = canonical_host_id.strip()
    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        if port_part.isdigit():
            return (host_part, int(port_part))
    return (raw, 22)


def _device_ineligible_reason(
    dev: NpuDeviceState,
    constraints: PlacementConstraints,
) -> str | None:
    """Return structured shortfall reason if a single NPU die fails fail-closed admission."""
    if dev.hbm_probe_error is not None:
        return f"hbm_probe_error={dev.hbm_probe_error} on phy_id={dev.phy_id}"
    if constraints.require_observed and not dev.vram_free_observed:
        return f"vram_free_observed=False on phy_id={dev.phy_id}"
    if not dev.is_healthy:
        return f"health={dev.health} on phy_id={dev.phy_id}"
    req_hbm = constraints.effective_hbm_mb
    if constraints.allow_shared:
        if not dev.can_admit_shared(req_hbm):
            return f"hbm_free_mb={dev.hbm_free_mb} < per_die_hbm_mb={req_hbm} on phy_id={dev.phy_id}"
    else:
        if dev.busy_exclusive:
            return f"busy_exclusive=True on phy_id={dev.phy_id}"
        if req_hbm > 0 and dev.hbm_free_mb < req_hbm:
            return f"hbm_free_mb={dev.hbm_free_mb} < per_die_hbm_mb={req_hbm} on phy_id={dev.phy_id}"
    return None


def filter_eligible_hosts(
    snapshot: FleetProbeSnapshot,
    constraints: PlacementConstraints,
    *,
    allowed_aliases: Sequence[str] | None = None,
    machines: Mapping[str, MachineRecord] | None = None,
) -> tuple[tuple[_EligibleHost, ...], tuple[HostShortfall, ...]]:
    """Apply fail-closed host-level and per-die placement constraints."""
    alias_filter = {a.strip() for a in allowed_aliases if a.strip()} if allowed_aliases else None
    eligible: list[_EligibleHost] = []
    shortfalls: list[HostShortfall] = []

    for host in snapshot.hosts:
        if alias_filter is not None and host.alias not in alias_filter:
            continue
        if not host.reachable:
            err = host.error_code or host.error_message or "unreachable"
            shortfalls.append(
                HostShortfall(host.alias, host.canonical_host_id, f"host_unreachable: {err}")
            )
            continue

        hw = host.hardware
        if constraints.require_observed and hw is None:
            shortfalls.append(
                HostShortfall(host.alias, host.canonical_host_id, "hardware_unobserved")
            )
            continue

        chip_family: ChipFamily = hw.machine_type if hw is not None else "unknown"
        if (
            constraints.chip_family is not None
            and constraints.chip_family != "unknown"
            and chip_family != constraints.chip_family
        ):
            shortfalls.append(
                HostShortfall(
                    host.alias,
                    host.canonical_host_id,
                    f"chip_family={chip_family} != required={constraints.chip_family}",
                )
            )
            continue

        if constraints.min_cpu_cores is not None:
            if hw is None or hw.cpu_cores is None:
                shortfalls.append(
                    HostShortfall(host.alias, host.canonical_host_id, "cpu_cores_unobserved")
                )
                continue
            if hw.cpu_cores < constraints.min_cpu_cores:
                shortfalls.append(
                    HostShortfall(
                        host.alias,
                        host.canonical_host_id,
                        f"cpu_cores={hw.cpu_cores} < min_cpu_cores={constraints.min_cpu_cores}",
                    )
                )
                continue

        if constraints.min_memory_mb is not None:
            if hw is None or hw.memory_avail_mb is None:
                shortfalls.append(
                    HostShortfall(host.alias, host.canonical_host_id, "memory_avail_mb_unobserved")
                )
                continue
            if hw.memory_avail_mb < constraints.min_memory_mb:
                shortfalls.append(
                    HostShortfall(
                        host.alias,
                        host.canonical_host_id,
                        (
                            f"memory_avail_mb={hw.memory_avail_mb} "
                            f"< min_memory_mb={constraints.min_memory_mb}"
                        ),
                    )
                )
                continue

        if not host.devices:
            shortfalls.append(HostShortfall(host.alias, host.canonical_host_id, "no_npu_devices"))
            continue

        passing: list[NpuDeviceState] = []
        dev_reasons: list[str] = []
        for dev in sorted(host.devices, key=lambda d: d.phy_id):
            reason = _device_ineligible_reason(dev, constraints)
            if reason is None:
                passing.append(dev)
            else:
                dev_reasons.append(reason)

        if not passing:
            shortfalls.append(
                HostShortfall(
                    host.alias,
                    host.canonical_host_id,
                    dev_reasons[0] if dev_reasons else "no_eligible_devices",
                )
            )
            continue

        rec = machines.get(host.alias) if machines is not None else None
        if rec is not None:
            ssh_host, ssh_port = rec.ssh_host, rec.ssh_port
        else:
            ssh_host, ssh_port = _split_canonical_host_id(host.canonical_host_id)

        eligible.append(
            _EligibleHost(
                host=host,
                ssh_host=ssh_host,
                ssh_port=ssh_port,
                chip_family=chip_family,
                devices=tuple(passing),
            )
        )

    return (tuple(eligible), tuple(shortfalls))


def _extract_a3_sibling_pairs(
    devices: Sequence[NpuDeviceState],
) -> tuple[tuple[tuple[NpuDeviceState, NpuDeviceState], ...], tuple[NpuDeviceState, ...]]:
    """Partition A3 eligible dies into complete sibling pairs (2k, 2k+1) and unpaired singles."""
    by_phy = {device.phy_id: device for device in devices}
    pairs, singles = partition_a3_siblings(by_phy)
    return tuple((by_phy[a], by_phy[b]) for a, b in pairs), tuple(by_phy[p] for p in singles)


def _select_best_pair_window(
    pairs: Sequence[tuple[NpuDeviceState, NpuDeviceState]],
    pair_count: int,
) -> tuple[NpuDeviceState, ...]:
    """Select `pair_count` intact A3 sibling pairs optimizing power-of-2 alignment & contiguity."""
    if pair_count <= 0:
        return ()
    if len(pairs) < pair_count:
        return ()

    best_key: tuple[int, int, int, int, tuple[int, ...]] | None = None
    best_devs: tuple[NpuDeviceState, ...] = ()

    for start in range(len(pairs) - pair_count + 1):
        window = pairs[start : start + pair_count]
        flat = tuple(dev for pair in window for dev in pair)
        phy_ids = tuple(dev.phy_id for dev in flat)
        pow2_aligned = int(is_contiguous_pow2(phy_ids))
        contiguous = int(is_contiguous(phy_ids))
        span = phy_ids[-1] - phy_ids[0]
        min_hbm = min(dev.hbm_free_mb for dev in flat)
        # Higher key is better; break ties by lower phy_id for determinism.
        key = (pow2_aligned, contiguous, -span, min_hbm, tuple(-p for p in phy_ids))
        if best_key is None or key > best_key:
            best_key = key
            best_devs = flat
    return best_devs


def _select_best_generic_window(
    devices: Sequence[NpuDeviceState],
    count: int,
) -> tuple[NpuDeviceState, ...]:
    """Select `count` devices on a single host optimizing pow2 alignment, contiguity, and HBM."""
    ordered = sorted(devices, key=lambda d: d.phy_id)
    if count <= 0 or len(ordered) < count:
        return ()

    best_key: tuple[int, int, int, int, tuple[int, ...]] | None = None
    best_devs: tuple[NpuDeviceState, ...] = ()
    for start in range(len(ordered) - count + 1):
        window = tuple(ordered[start : start + count])
        phy_ids = tuple(dev.phy_id for dev in window)
        pow2_aligned = int(is_contiguous_pow2(phy_ids))
        contiguous = int(is_contiguous(phy_ids))
        span = phy_ids[-1] - phy_ids[0]
        min_hbm = min(dev.hbm_free_mb for dev in window)
        key = (pow2_aligned, contiguous, -span, min_hbm, tuple(-p for p in phy_ids))
        if best_key is None or key > best_key:
            best_key = key
            best_devs = window
    return best_devs


def _select_devices_in_pool(
    devices: Sequence[NpuDeviceState],
    count: int,
    chip_family: ChipFamily,
) -> tuple[NpuDeviceState, ...] | None:
    if count <= 0 or len(devices) < count:
        return None

    if chip_family == "A3":
        pairs, singles = _extract_a3_sibling_pairs(devices)
        max_pairs = min(len(pairs), count // 2)
        chosen_list: list[NpuDeviceState] = []
        if max_pairs > 0:
            chosen_list.extend(_select_best_pair_window(pairs, max_pairs))
        remaining_need = count - len(chosen_list)
        if remaining_need > 0:
            used_ids = {d.phy_id for d in chosen_list}
            # Prefer unpaired singles first so we avoid breaking another intact A3 pair.
            leftover_singles = [d for d in singles if d.phy_id not in used_ids]
            leftover_others = [
                d
                for d in sorted(devices, key=lambda item: item.phy_id)
                if d.phy_id not in used_ids and d.phy_id not in {s.phy_id for s in leftover_singles}
            ]
            pool = leftover_singles + leftover_others
            if len(pool) < remaining_need:
                return None
            # Pick remaining dies closest to already chosen dies, breaking ties by higher HBM.
            anchor = chosen_list[-1].phy_id if chosen_list else -1
            if len(leftover_singles) >= remaining_need:
                extras = sorted(
                    leftover_singles,
                    key=lambda d: (
                        abs(d.phy_id - anchor) if anchor >= 0 else d.phy_id,
                        -d.hbm_free_mb,
                        d.phy_id,
                    ),
                )[:remaining_need]
            else:
                extras = list(leftover_singles)
                still_need = remaining_need - len(extras)
                extras.extend(
                    sorted(
                        leftover_others,
                        key=lambda d: (
                            abs(d.phy_id - anchor) if anchor >= 0 else d.phy_id,
                            -d.hbm_free_mb,
                            d.phy_id,
                        ),
                    )[:still_need]
                )
            chosen_list.extend(extras)
        ordered = tuple(sorted(chosen_list, key=lambda d: d.phy_id))
        return ordered if len(ordered) == count else None

    chosen = _select_best_generic_window(devices, count)
    return chosen if len(chosen) == count else None


def select_devices_for_host(
    devices: Sequence[NpuDeviceState],
    count: int,
    chip_family: ChipFamily,
    *,
    require_dual_die_pairs: bool = False,
) -> tuple[NpuDeviceState, ...] | None:
    """Choose `count` devices on a single host prioritizing health tier OK > Warning > Alarm."""
    if count <= 0 or len(devices) < count:
        return None

    if require_dual_die_pairs:
        if chip_family != "A3" or count % 2 != 0:
            return None
        pairs, _ = _extract_a3_sibling_pairs(devices)
        pair_needed = count // 2
        if len(pairs) < pair_needed:
            return None
        chosen_pairs: list[NpuDeviceState] = []
        for tier in (0, 1, 2):
            rem_pairs = pair_needed - (len(chosen_pairs) // 2)
            if rem_pairs <= 0:
                break
            tier_pairs = [pr for pr in pairs if max(pr[0].health_tier, pr[1].health_tier) == tier]
            if not tier_pairs:
                continue
            if len(tier_pairs) <= rem_pairs:
                chosen_pairs.extend(d for pr in tier_pairs for d in pr)
            else:
                chosen_pairs.extend(_select_best_pair_window(tier_pairs, rem_pairs))
        ordered_pairs = tuple(sorted(chosen_pairs, key=lambda d: d.phy_id))
        return ordered_pairs if len(ordered_pairs) == count else None

    chosen_devs: list[NpuDeviceState] = []
    for tier in (0, 1, 2):
        rem = count - len(chosen_devs)
        if rem <= 0:
            break
        tier_devs = [d for d in devices if d.health_tier == tier]
        if not tier_devs:
            continue
        if len(tier_devs) <= rem:
            chosen_devs.extend(tier_devs)
        else:
            picked = _select_devices_in_pool(tier_devs, rem, chip_family)
            if picked is None:
                return None
            chosen_devs.extend(picked)
    ordered = tuple(sorted(chosen_devs, key=lambda d: d.phy_id))
    return ordered if len(ordered) == count else None


def _build_planned_node(
    eh: _EligibleHost,
    chosen: Sequence[NpuDeviceState],
    *,
    role: NodeRole,
    node_rank: int,
) -> PlannedNode:
    ordered = tuple(sorted(chosen, key=lambda d: d.phy_id))
    phy_ids = tuple(d.phy_id for d in ordered)
    min_hbm = min((d.hbm_free_mb for d in ordered), default=0)
    return PlannedNode(
        alias=eh.host.alias,
        ssh_host=eh.ssh_host,
        ssh_port=eh.ssh_port,
        canonical_host_id=eh.host.canonical_host_id,
        chip_family=eh.chip_family,
        role=role,
        node_rank=node_rank,
        allowed_phy_ids=phy_ids,
        ascend_rt_visible_devices=",".join(str(p) for p in phy_ids),
        min_free_hbm_mb=min_hbm,
        is_dual_die_aligned=eh.chip_family != "A3" or is_a3_dual_die_aligned(phy_ids),
        is_contiguous_pow2=is_contiguous_pow2(phy_ids),
    )


def _rank_single_host_candidates(
    eligible: Sequence[_EligibleHost],
    count: int,
    *,
    require_dual_die_pairs: bool,
    role: NodeRole = "worker",
) -> tuple[list[tuple[_EligibleHost, PlannedNode]], list[HostShortfall]]:
    candidates: list[tuple[_EligibleHost, PlannedNode]] = []
    extra_shortfalls: list[HostShortfall] = []
    for eh in eligible:
        if require_dual_die_pairs and eh.chip_family != "A3":
            extra_shortfalls.append(
                HostShortfall(
                    eh.host.alias,
                    eh.host.canonical_host_id,
                    f"same_npu_dual_die requires A3 chip_family (found {eh.chip_family})",
                )
            )
            continue
        chosen = select_devices_for_host(
            eh.devices,
            count,
            eh.chip_family,
            require_dual_die_pairs=require_dual_die_pairs,
        )
        if chosen is None:
            reason = (
                f"insufficient intact A3 dual-Die sibling pairs for count={count}"
                if require_dual_die_pairs
                else f"eligible_devices={len(eh.devices)} < requested_count={count}"
            )
            extra_shortfalls.append(HostShortfall(eh.host.alias, eh.host.canonical_host_id, reason))
            continue
        node = _build_planned_node(eh, chosen, role=role, node_rank=0)
        candidates.append((eh, node))

    candidates.sort(
        key=lambda item: (
            -int(item[1].is_dual_die_aligned),
            -int(item[1].is_contiguous_pow2),
            -int(is_contiguous(item[1].allowed_phy_ids)),
            (
                item[1].allowed_phy_ids[-1] - item[1].allowed_phy_ids[0]
                if item[1].allowed_phy_ids
                else 0
            ),
            -item[1].min_free_hbm_mb,
            item[0].host.canonical_host_id,
        )
    )
    return (candidates, extra_shortfalls)


def _plan_multi_node_waterfill(
    eligible: Sequence[_EligibleHost],
    total_count: int,
    *,
    role: NodeRole = "worker",
    rank_offset: int = 0,
) -> tuple[tuple[PlannedNode, ...], bool] | None:
    """Allocate `total_count` across hosts via symmetric RoCE split or descending water-fill."""
    ordered = sorted(
        eligible,
        key=lambda eh: (-len(eh.devices), eh.host.canonical_host_id),
    )
    if not ordered or sum(len(eh.devices) for eh in ordered) < total_count:
        return None

    # Prefer symmetric nproc_per_node across hosts when feasible (torchrun / HCCL friendly).
    max_k = min(len(ordered), total_count)
    # Try using all eligible hosts first when evenly divisible, then descending k >= 2, then k=1.
    for k in range(max_k, 0, -1):
        if total_count % k != 0:
            continue
        per_node = total_count // k
        subset = ordered[:k]
        if all(len(eh.devices) >= per_node for eh in subset):
            planned: list[PlannedNode] = []
            ok = True
            for idx, eh in enumerate(subset):
                chosen = select_devices_for_host(eh.devices, per_node, eh.chip_family)
                if chosen is None:
                    ok = False
                    break
                planned.append(
                    _build_planned_node(eh, chosen, role=role, node_rank=rank_offset + idx)
                )
            if ok:
                return (tuple(planned), True)

    # Asymmetric greedy water-fill in descending available-device order (canonical_host_id tie-break).
    remaining = total_count
    planned_asym: list[PlannedNode] = []
    for eh in ordered:
        if remaining <= 0:
            break
        take = min(len(eh.devices), remaining)
        chosen = select_devices_for_host(eh.devices, take, eh.chip_family)
        if chosen is None:
            continue
        planned_asym.append(
            _build_planned_node(eh, chosen, role=role, node_rank=rank_offset + len(planned_asym))
        )
        remaining -= len(chosen)

    if remaining != 0:
        return None
    counts = {n.nproc_per_node for n in planned_asym}
    return (tuple(planned_asym), len(counts) == 1)


def _plan_pd_same_host(
    eligible: Sequence[_EligibleHost],
    prefill_count: int,
    decode_count: int,
) -> tuple[PlannedNode, PlannedNode] | None:
    """Attempt disjoint prefill + decode allocation on a single low-latency host."""
    total_need = prefill_count + decode_count
    candidates, _ = _rank_single_host_candidates(
        eligible, total_need, require_dual_die_pairs=False
    )
    for eh, _ in candidates:
        p_devs = select_devices_for_host(eh.devices, prefill_count, eh.chip_family)
        if p_devs is None:
            continue
        p_ids = {d.phy_id for d in p_devs}
        rem_devs = tuple(d for d in eh.devices if d.phy_id not in p_ids)
        d_devs = select_devices_for_host(rem_devs, decode_count, eh.chip_family)
        if d_devs is None:
            continue
        p_node = _build_planned_node(eh, p_devs, role="prefill", node_rank=0)
        d_node = _build_planned_node(eh, d_devs, role="decode", node_rank=1)
        return (p_node, d_node)
    return None


def _plan_pd_distinct_hosts(
    eligible: Sequence[_EligibleHost],
    prefill_count: int,
    decode_count: int,
) -> tuple[PlannedNode, ...] | None:
    """Allocate disjoint prefill and decode node groups across distinct hosts."""
    if len(eligible) < 2:
        return None

    # Try single-node prefill + single-node decode on two distinct hosts (check both orders).
    for first_role, first_cnt, second_role, second_cnt in (
        ("prefill", prefill_count, "decode", decode_count),
        ("decode", decode_count, "prefill", prefill_count),
    ):
        first_cands, _ = _rank_single_host_candidates(
            eligible, first_cnt, require_dual_die_pairs=False, role=first_role
        )
        for first_eh, first_node in first_cands:
            rem_hosts = [
                eh
                for eh in eligible
                if eh.host.canonical_host_id != first_eh.host.canonical_host_id
            ]
            second_cands, _ = _rank_single_host_candidates(
                rem_hosts, second_cnt, require_dual_die_pairs=False, role=second_role
            )
            if second_cands:
                _, second_node = second_cands[0]
                if first_role == "prefill":
                    p_node, d_node = first_node, second_node
                else:
                    p_node, d_node = second_node, first_node
                p_ranked = PlannedNode(
                    alias=p_node.alias,
                    ssh_host=p_node.ssh_host,
                    ssh_port=p_node.ssh_port,
                    canonical_host_id=p_node.canonical_host_id,
                    chip_family=p_node.chip_family,
                    role="prefill",
                    node_rank=0,
                    allowed_phy_ids=p_node.allowed_phy_ids,
                    ascend_rt_visible_devices=p_node.ascend_rt_visible_devices,
                    min_free_hbm_mb=p_node.min_free_hbm_mb,
                    is_dual_die_aligned=p_node.is_dual_die_aligned,
                    is_contiguous_pow2=p_node.is_contiguous_pow2,
                )
                d_ranked = PlannedNode(
                    alias=d_node.alias,
                    ssh_host=d_node.ssh_host,
                    ssh_port=d_node.ssh_port,
                    canonical_host_id=d_node.canonical_host_id,
                    chip_family=d_node.chip_family,
                    role="decode",
                    node_rank=1,
                    allowed_phy_ids=d_node.allowed_phy_ids,
                    ascend_rt_visible_devices=d_node.ascend_rt_visible_devices,
                    min_free_hbm_mb=d_node.min_free_hbm_mb,
                    is_dual_die_aligned=d_node.is_dual_die_aligned,
                    is_contiguous_pow2=d_node.is_contiguous_pow2,
                )
                return (p_ranked, d_ranked)

    # Multi-host group split when prefill_count or decode_count exceeds single-node capacity.
    ordered = sorted(eligible, key=lambda eh: (-len(eh.devices), eh.host.canonical_host_id))
    if sum(len(eh.devices) for eh in ordered) < prefill_count + decode_count:
        return None
    for split_idx in range(1, len(ordered)):
        p_pool = ordered[:split_idx]
        d_pool = ordered[split_idx:]
        p_res = _plan_multi_node_waterfill(p_pool, prefill_count, role="prefill", rank_offset=0)
        if p_res is None:
            continue
        p_nodes, _ = p_res
        d_res = _plan_multi_node_waterfill(
            d_pool, decode_count, role="decode", rank_offset=len(p_nodes)
        )
        if d_res is not None:
            d_nodes, _ = d_res
            return p_nodes + d_nodes
    return None


def plan_topology(
    snapshot: FleetProbeSnapshot,
    *,
    strategy: TopologyStrategy,
    total_count: int | None = None,
    prefill_count: int = 0,
    decode_count: int = 0,
    constraints: PlacementConstraints | None = None,
    allowed_aliases: Sequence[str] | None = None,
    machines: Mapping[str, MachineRecord] | None = None,
    prefer_multi_host_pd: bool = False,
) -> TopologyPlan:
    """[Cohesive-Pipeline] Compute a deterministic generic topology placement plan from a FleetProbeSnapshot."""
    valid_strategies = {
        "same_npu_dual_die",
        "intra_node_hccs",
        "disaggregated_pd_pair",
        "multi_node_roce",
    }
    if strategy not in valid_strategies:
        raise TopologyPlanError(
            "invalid_topology_strategy",
            f"Unsupported topology strategy {strategy!r}; expected one of {sorted(valid_strategies)}.",
            is_usage_error=True,
        )

    eff_constraints = constraints if constraints is not None else PlacementConstraints()

    if strategy == "same_npu_dual_die":
        resolved_total = 0 if total_count is None else total_count
        if resolved_total <= 0 or resolved_total % 2 != 0:
            raise TopologyPlanError(
                "invalid_dual_die_count",
                f"same_npu_dual_die requires an even positive count (got {resolved_total}).",
                is_usage_error=True,
            )
    elif strategy == "disaggregated_pd_pair":
        if prefill_count <= 0 or decode_count <= 0:
            raise TopologyPlanError(
                "invalid_pd_counts",
                (
                    "disaggregated_pd_pair requires prefill_count >= 1 and decode_count >= 1 "
                    f"(got prefill={prefill_count}, decode={decode_count})."
                ),
                is_usage_error=True,
            )
        if total_count is not None and total_count > 0 and total_count != prefill_count + decode_count:
            raise TopologyPlanError(
                "invalid_pd_total_count",
                (
                    f"total_count={total_count} does not equal "
                    f"prefill_count({prefill_count}) + decode_count({decode_count})."
                ),
                is_usage_error=True,
            )
        resolved_total = prefill_count + decode_count
    else:
        resolved_total = 1 if total_count is None else total_count
        if resolved_total <= 0:
            raise TopologyPlanError(
                "invalid_device_count",
                f"{strategy} requires total_count >= 1 (got {resolved_total}).",
                is_usage_error=True,
            )

    eligible, shortfalls = filter_eligible_hosts(
        snapshot,
        eff_constraints,
        allowed_aliases=allowed_aliases,
        machines=machines,
    )
    all_shortfalls = list(shortfalls)

    if not eligible:
        raise TopologyPlanError(
            "resource_unavailable",
            f"No eligible hosts found for strategy={strategy!r} count={resolved_total}.",
            is_usage_error=False,
            shortfalls=tuple(all_shortfalls),
        )

    if strategy in ("same_npu_dual_die", "intra_node_hccs"):
        require_pairs = strategy == "same_npu_dual_die"
        candidates, extra_sf = _rank_single_host_candidates(
            eligible,
            resolved_total,
            require_dual_die_pairs=require_pairs,
            role="worker",
        )
        all_shortfalls.extend(extra_sf)
        if not candidates:
            raise TopologyPlanError(
                "resource_unavailable",
                f"No single host can satisfy strategy={strategy!r} count={resolved_total}.",
                is_usage_error=False,
                shortfalls=tuple(all_shortfalls),
            )
        _, best_node = candidates[0]
        return TopologyPlan(
            strategy=strategy,
            total_count=resolved_total,
            nodes=(best_node,),
            symmetric=True,
            shortfalls=tuple(all_shortfalls),
        )

    if strategy == "disaggregated_pd_pair":
        nodes_pd: tuple[PlannedNode, ...] | None = None
        if prefer_multi_host_pd:
            nodes_pd = _plan_pd_distinct_hosts(eligible, prefill_count, decode_count)
            if nodes_pd is None:
                nodes_pd = _plan_pd_same_host(eligible, prefill_count, decode_count)
        else:
            nodes_pd = _plan_pd_same_host(eligible, prefill_count, decode_count)
            if nodes_pd is None:
                nodes_pd = _plan_pd_distinct_hosts(eligible, prefill_count, decode_count)

        if nodes_pd is None:
            for eh in eligible:
                all_shortfalls.append(
                    HostShortfall(
                        eh.host.alias,
                        eh.host.canonical_host_id,
                        (
                            f"eligible_devices={len(eh.devices)} insufficient for PD "
                            f"(prefill={prefill_count}, decode={decode_count})"
                        ),
                    )
                )
            raise TopologyPlanError(
                "resource_unavailable",
                (
                    f"Cannot place disaggregated PD pair (prefill={prefill_count}, "
                    f"decode={decode_count}) across eligible hosts."
                ),
                is_usage_error=False,
                shortfalls=tuple(all_shortfalls),
            )
        counts = {n.nproc_per_node for n in nodes_pd}
        return TopologyPlan(
            strategy=strategy,
            total_count=resolved_total,
            nodes=nodes_pd,
            symmetric=len(counts) == 1,
            shortfalls=tuple(all_shortfalls),
        )

    # strategy == "multi_node_roce"
    distinct_families = tuple(dict.fromkeys(eh.chip_family for eh in eligible))
    has_known_family = any(fam != "unknown" for fam in distinct_families)
    if allowed_aliases and has_known_family and len(distinct_families) > 1:
        fam_label = ", ".join(sorted(distinct_families))
        for eh in eligible:
            all_shortfalls.append(
                HostShortfall(
                    eh.host.alias,
                    eh.host.canonical_host_id,
                    f"heterogeneous_chip_family={eh.chip_family} (mixed {fam_label})",
                )
            )
        raise TopologyPlanError(
            "heterogeneous_chip_family",
            (
                "multi_node_roce gang requires a homogeneous chip_family across all hosts "
                f"(found {fam_label})."
            ),
            is_usage_error=True,
            shortfalls=tuple(all_shortfalls),
        )
    if has_known_family and len(distinct_families) > 1:
        wf = None
        ranked_families = sorted(
            distinct_families,
            key=lambda fam: (
                fam == "unknown",
                -sum(len(eh.devices) for eh in eligible if eh.chip_family == fam),
                distinct_families.index(fam),
            ),
        )
        for fam in ranked_families:
            fam_hosts = [eh for eh in eligible if eh.chip_family == fam]
            cand = _plan_multi_node_waterfill(fam_hosts, resolved_total, role="worker", rank_offset=0)
            if cand is not None:
                wf = cand
                break
        if wf is None and sum(len(eh.devices) for eh in eligible) >= resolved_total:
            fam_label = ", ".join(sorted(distinct_families))
            raise TopologyPlanError(
                "heterogeneous_chip_family",
                (
                    f"No single homogeneous chip_family ({fam_label}) has "
                    f"multi_node_roce capacity for total_count={resolved_total}."
                ),
                is_usage_error=False,
                shortfalls=tuple(all_shortfalls),
            )
    else:
        wf = _plan_multi_node_waterfill(eligible, resolved_total, role="worker", rank_offset=0)
    if wf is None:
        total_avail = sum(len(eh.devices) for eh in eligible)
        for eh in eligible:
            all_shortfalls.append(
                HostShortfall(
                    eh.host.alias,
                    eh.host.canonical_host_id,
                    f"eligible_devices={len(eh.devices)} (fleet_total={total_avail} < {resolved_total})",
                )
            )
        raise TopologyPlanError(
            "resource_unavailable",
            (
                f"Fleet capacity ({total_avail} eligible dies) is insufficient for "
                f"multi_node_roce total_count={resolved_total}."
            ),
            is_usage_error=False,
            shortfalls=tuple(all_shortfalls),
        )
    roce_nodes, symmetric = wf
    return TopologyPlan(
        strategy=strategy,
        total_count=resolved_total,
        nodes=roce_nodes,
        symmetric=symmetric,
        shortfalls=tuple(all_shortfalls),
    )


def plan_gang(
    snapshot: FleetProbeSnapshot,
    spec: GangLeaseSpec,
    *,
    machines: Mapping[str, MachineRecord] | None = None,
    chip_family: ChipFamily | None = None,
) -> TopologyPlan:
    """Convenience entry point bridging GangLeaseSpec directly to `plan_topology`."""
    constraints = PlacementConstraints(
        chip_family=chip_family,
        per_die_hbm_mb=spec.per_die_hbm_mb,
        min_cpu_cores=spec.min_cpu_cores,
        min_memory_mb=spec.min_memory_mb,
        require_observed=True,
        allow_shared=False,
    )
    allowed = spec.hosts if spec.hosts else None
    prefer_multi_pd = len(spec.hosts) >= 2
    return plan_topology(
        snapshot,
        strategy=spec.topology,
        total_count=spec.total_count,
        prefill_count=spec.prefill_count,
        decode_count=spec.decode_count,
        constraints=constraints,
        allowed_aliases=allowed,
        machines=machines,
        prefer_multi_host_pd=prefer_multi_pd,
    )


def recommend_topology_capacity(
    snapshot: FleetProbeSnapshot,
    *,
    count: int = 1,
    chip_family: ChipFamily | None = None,
    min_hbm_mb: int = 0,
    strategy: TopologyStrategy = "intra_node_hccs",
) -> tuple[CapacityRecommendation, ...]:
    """Produce per-host CapacityRecommendation list aligned with topology strategy constraints."""
    constraints = PlacementConstraints(
        chip_family=chip_family,
        min_hbm_mb=min_hbm_mb,
        require_observed=True,
        allow_shared=False,
    )
    eligible, shortfalls = filter_eligible_hosts(snapshot, constraints)
    require_pairs = strategy == "same_npu_dual_die"
    candidates, extra_sf = _rank_single_host_candidates(
        eligible, count, require_dual_die_pairs=require_pairs
    )

    recs: list[CapacityRecommendation] = []
    for _, node in candidates:
        score = (
            (100.0 if node.is_dual_die_aligned else 0.0)
            + (50.0 if node.is_contiguous_pow2 else 0.0)
            + (20.0 if is_contiguous(node.allowed_phy_ids) else 0.0)
            + min(30.0, node.min_free_hbm_mb / 4096.0)
        )
        recs.append(
            CapacityRecommendation(
                alias=node.alias,
                canonical_host_id=node.canonical_host_id,
                chip_family=node.chip_family,
                recommended_phy_ids=node.allowed_phy_ids,
                ascend_rt_visible_devices=node.ascend_rt_visible_devices,
                min_free_hbm_mb=node.min_free_hbm_mb,
                is_contiguous_pow2=node.is_contiguous_pow2,
                is_dual_die_aligned=node.is_dual_die_aligned,
                score=round(score, 2),
                shortfall_reason=None,
            )
        )

    for sf in (*shortfalls, *extra_sf):
        host_map = {h.alias: h for h in snapshot.hosts}
        hp = host_map.get(sf.alias)
        fam: ChipFamily = (
            hp.hardware.machine_type if (hp is not None and hp.hardware is not None) else "unknown"
        )
        recs.append(
            CapacityRecommendation(
                alias=sf.alias,
                canonical_host_id=sf.canonical_host_id,
                chip_family=fam,
                recommended_phy_ids=(),
                ascend_rt_visible_devices="",
                min_free_hbm_mb=0,
                is_contiguous_pow2=False,
                is_dual_die_aligned=False,
                score=0.0,
                shortfall_reason=sf.reason,
            )
        )
    return tuple(recs)
