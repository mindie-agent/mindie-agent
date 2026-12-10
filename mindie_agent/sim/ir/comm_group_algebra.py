# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Mixed-radix world ranks and ordered collective groups."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import gcd

from .bindings import CanonicalValueEncoder, ModelingError
from .total_values import JsonObject

CANONICAL_RANK_GRID_ORDER = ("tp", "pcp", "pp", "dp")
_GRID_AXES = frozenset(CANONICAL_RANK_GRID_ORDER)
_Groups = tuple[tuple[int, ...], ...]


def map_groups_to_physical(
    groups: Sequence[Sequence[int]], logical_to_physical: Sequence[int],
) -> _Groups:
    """Project each referenced logical rank while preserving group and lane order."""
    mapped: list[tuple[int, ...]] = []
    for group in groups:
        ranks: list[int] = []
        for rank in group:
            if type(rank) is not int or not 0 <= rank < len(logical_to_physical):
                raise ModelingError(f"logical_rank_unmapped:{rank}")
            ranks.append(logical_to_physical[rank])
        mapped.append(tuple(ranks))
    return tuple(mapped)


def _map_if_present(groups: _Groups, logical_to_physical: Sequence[int] | None) -> _Groups:
    return groups if logical_to_physical is None else map_groups_to_physical(groups, logical_to_physical)


def dcp_axis_factors(dcp: int, *, pcp: int, tp: int) -> tuple[int, int, int]:
    """Factor DCP into PCP, TP and DP widths in that order."""
    pcp_span = gcd(dcp, pcp)
    tp_span = gcd(dcp // pcp_span, tp)
    return pcp_span, tp_span, dcp // (pcp_span * tp_span)


def _try_ep_axis_factors(ep: int, *, ep_tp: int, dp: int, pcp: int) -> tuple[int, int, int] | None:
    if min(ep, ep_tp, dp, pcp) < 1:
        return None
    spans_pcp = ep > dp * ep_tp
    if not spans_pcp and ep <= ep_tp:
        return None if ep_tp % ep else (1, 1, ep)

    local_width = ep_tp * pcp if spans_pcp else ep_tp
    if max(ep, local_width) % min(ep, local_width):
        return None
    dp_span = max(1, ep // local_width)
    ep_local = ep // dp_span
    tp_span = gcd(ep_local, ep_tp)
    pcp_span = ep_local // tp_span
    if dp_span * pcp_span * tp_span != ep or dp % dp_span or pcp % pcp_span:
        return None
    return dp_span, pcp_span, tp_span


def _ep_axis_factors(ep: int, *, ep_tp: int, dp: int, pcp: int) -> tuple[int, int, int]:
    factors = _try_ep_axis_factors(ep, ep_tp=ep_tp, dp=dp, pcp=pcp)
    if factors is None:
        raise ModelingError(f"ep_factorization_invalid:ep={ep}:ep_tp={ep_tp}:dp={dp}:pcp={pcp}")
    return factors


def force_eplb_communicator_eligible(
    *, tp: int, dp: int, pcp: int, ep: int, dcp: int, expert_tp: int = 1,
) -> bool:
    """Check implicit stage-local EP and DCP partitions without enumerating ranks."""
    if min(tp, dp, pcp, dcp, expert_tp) < 1 or ep < 2 or tp % expert_tp:
        return False
    if max(dcp, ep * expert_tp) > tp * pcp * dp:
        return False
    _, _, dcp_dp_span = dcp_axis_factors(dcp, pcp=pcp, tp=tp)
    if dp % dcp_dp_span:
        return False
    return _try_ep_axis_factors(ep, ep_tp=tp // expert_tp, dp=dp, pcp=pcp) is not None


@dataclass(frozen=True, slots=True)
class RankLatticeSpec:
    """Rank axes in fastest-to-slowest order, with external DP outermost."""

    tp: int
    dp: int
    pp: int
    pcp: int = 1
    dcp: int = 1
    ep: int = 1
    expert_tp: int = 1
    external_dp: int = 1
    rank_grid_order: tuple[str, ...] = CANONICAL_RANK_GRID_ORDER

    def __post_init__(self) -> None:
        for axis, width in (
            *self._widths().items(), ("dcp", self.dcp), ("ep", self.ep), ("expert_tp", self.expert_tp),
        ):
            if type(width) is not int or width < 1:
                raise ModelingError(f"rank_lattice_width_invalid:{axis}={width}")
        if len(self.rank_grid_order) != len(_GRID_AXES) or set(self.rank_grid_order) != _GRID_AXES:
            raise ModelingError("rank_grid_order_invalid")
        if self.tp % self.expert_tp:
            raise ModelingError(f"expert_tp_not_divisor_of_tp:{self.expert_tp}!|{self.tp}")

    @property
    def world_size(self) -> int:
        return self.external_dp * self.dp * self.pp * self.pcp * self.tp

    def _widths(self) -> dict[str, int]:
        return {"tp": self.tp, "pcp": self.pcp, "pp": self.pp, "dp": self.dp, "external_dp": self.external_dp}

    def _axes(self) -> tuple[str, ...]:
        return (*self.rank_grid_order, "external_dp")

    def coord_to_logical_rank(self, coord: Mapping[str, int]) -> int:
        widths = self._widths()
        if coord.keys() != widths.keys():
            raise ModelingError(f"rank_coordinates_invalid:{tuple(coord)}")
        rank = 0
        for axis in reversed(self._axes()):
            index, width = coord[axis], widths[axis]
            if type(index) is not int or not 0 <= index < width:
                raise ModelingError(f"rank_coordinate_out_of_bounds:{axis}={index}")
            rank = rank * width + index
        return rank

    def logical_rank_to_coord(self, rank: int) -> dict[str, int]:
        if type(rank) is not int or not 0 <= rank < self.world_size:
            raise ModelingError(f"logical_rank_out_of_bounds:{rank}")
        widths = self._widths()
        coord: dict[str, int] = {}
        for axis in self._axes():
            rank, coord[axis] = divmod(rank, widths[axis])
        return coord

    def _fiber_axes(self, varying_axes: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        varying = frozenset(varying_axes)
        axes = self._axes()[::-1]
        if len(varying) != len(varying_axes) or not varying.issubset(axes):
            raise ModelingError(f"rank_fiber_axes_invalid:{varying_axes}")
        return tuple(axis for axis in axes if axis in varying), tuple(axis for axis in axes if axis not in varying)

    def _fiber(
        self, axes: tuple[str, ...], fixed: Mapping[str, int], widths: Mapping[str, int],
    ) -> tuple[int, ...]:
        return tuple(
            self.coord_to_logical_rank({**fixed, **dict(zip(axes, indices, strict=True))})
            for indices in product(*(range(widths[axis]) for axis in axes))
        )

    def ordered_fiber(self, varying_axes: tuple[str, ...], fixed_coords: Mapping[str, int]) -> tuple[int, ...]:
        """Return a fiber in logical rank order, allowing singleton fixed axes to be omitted."""
        varying, fixed = self._fiber_axes(varying_axes)
        widths = self._widths()
        missing = set(fixed) - fixed_coords.keys()
        fixed_axes: set[str] = set(fixed)
        if fixed_coords.keys() - fixed_axes or any(widths[axis] != 1 for axis in missing):
            raise ModelingError(f"rank_fiber_fixed_coordinates_invalid:{tuple(fixed_coords)}")
        coords = {**dict.fromkeys(missing, 0), **fixed_coords}
        return self._fiber(varying, coords, widths)

    def partition_fibers(self, varying_axes: tuple[str, ...]) -> _Groups:
        varying, fixed = self._fiber_axes(varying_axes)
        widths = self._widths()
        return tuple(
            self._fiber(varying, dict(zip(fixed, indices, strict=True)), widths)
            for indices in product(*(range(widths[axis]) for axis in fixed))
        )

    def tp_groups(self, logical_to_physical: Sequence[int] | None = None) -> _Groups:
        return _map_if_present(self.partition_fibers(("tp",)), logical_to_physical)

    def pcp_groups(self, logical_to_physical: Sequence[int] | None = None) -> _Groups:
        return _map_if_present(self.partition_fibers(("pcp",)), logical_to_physical)

    def pp_groups(self, logical_to_physical: Sequence[int] | None = None) -> _Groups:
        return _map_if_present(self.partition_fibers(("pp",)), logical_to_physical)

    def dp_groups(self, logical_to_physical: Sequence[int] | None = None) -> _Groups:
        return _map_if_present(self.partition_fibers(("dp",)), logical_to_physical)

    def _stage_coords(self, replica: int, stage: int) -> dict[str, int]:
        if type(replica) is not int or type(stage) is not int or not (
            0 <= replica < self.external_dp * self.dp and 0 <= stage < self.pp
        ):
            raise ModelingError(f"placement_coordinate_unknown:{replica}:{stage}")
        external, dp_index = divmod(replica, self.dp)
        return {"external_dp": external, "dp": dp_index, "pp": stage}

    def stage_rank(self, replica: int, stage: int, lane: int) -> int:
        """Resolve a replica-stage lane, with TP fastest in lane numbering."""
        fixed = self._stage_coords(replica, stage)
        if type(lane) is not int or not 0 <= lane < self.tp * self.pcp:
            raise ModelingError(f"placement_lane_unknown:{lane}")
        if self.rank_grid_order == CANONICAL_RANK_GRID_ORDER:
            return (replica * self.pp + stage) * self.tp * self.pcp + lane
        pcp_lane, tp_lane = divmod(lane, self.tp)
        return self.coord_to_logical_rank({**fixed, "pcp": pcp_lane, "tp": tp_lane})

    def stage_ranks(
        self, replica: int, stage: int = 0, logical_to_physical: Sequence[int] | None = None,
    ) -> tuple[int, ...]:
        """Return a replica's stage in local lane order."""
        width = self.tp * self.pcp
        if self.rank_grid_order == CANONICAL_RANK_GRID_ORDER:
            start = self.stage_rank(replica, stage, 0)
            ranks = tuple(range(start, start + width))
        else:
            ranks = tuple(self.stage_rank(replica, stage, lane) for lane in range(width))
        return _map_if_present((ranks,), logical_to_physical)[0]

    def dcp_lane(self, replica: int, pcp_lane: int, tp_lane: int) -> int:
        pcp_span, tp_span, dp_span = dcp_axis_factors(self.dcp, pcp=self.pcp, tp=self.tp)
        if dp_span > 1:
            return ((replica % self.dp % dp_span) * pcp_span + pcp_lane % pcp_span) * tp_span + tp_lane % tp_span
        return (tp_lane % tp_span) * pcp_span + pcp_lane % pcp_span

    def dcp_groups(self, logical_to_physical: Sequence[int] | None = None) -> _Groups:
        pcp_span, tp_span, dp_span = dcp_axis_factors(self.dcp, pcp=self.pcp, tp=self.tp)
        if self.dp % dp_span:
            raise ModelingError(f"dcp_not_divisor_of_stage:{self.dcp}!|{self.dp * self.pcp * self.tp}")
        groups: dict[tuple[int, int, int, int, int], list[tuple[int, int]]] = {}
        for rank in range(self.world_size):
            coord = self.logical_rank_to_coord(rank)
            dp_index, pcp_lane, tp_lane = coord["dp"], coord["pcp"], coord["tp"]
            block = (coord["external_dp"], coord["pp"], dp_index // dp_span)
            if dp_span > 1:
                key = (*block, pcp_lane // pcp_span, tp_lane // tp_span)
            else:
                key = (*block, tp_lane // tp_span, pcp_lane // pcp_span)
            groups.setdefault(key, []).append((self.dcp_lane(dp_index, pcp_lane, tp_lane), rank))
        ordered = tuple(tuple(rank for _, rank in sorted(groups[key])) for key in sorted(groups))
        return _map_if_present(ordered, logical_to_physical)

    def ep_group_coords(self, replica: int, stage: int, lane: int) -> tuple[tuple[int, int, int], ...]:
        """Resolve one implicit EP group in replica, stage and local-lane coordinates."""
        self.stage_rank(replica, stage, lane)
        dp_span, pcp_span, tp_span = _ep_axis_factors(
            self.ep, ep_tp=self.tp // self.expert_tp, dp=self.dp, pcp=self.pcp,
        )
        if dp_span == pcp_span == 1:
            start = lane // self.ep * self.ep
            return tuple((replica, stage, offset) for offset in range(start, start + self.ep))

        copy, tp_lane = divmod(lane, self.tp)
        first_replica = replica - (replica % self.dp) % dp_span
        first_copy = copy // pcp_span * pcp_span
        first_tp = tp_lane // tp_span * tp_span
        return tuple(
            (rep, stage, copy_index * self.tp + tp_index)
            for rep in range(first_replica, first_replica + dp_span)
            for copy_index in range(first_copy, first_copy + pcp_span)
            for tp_index in range(first_tp, first_tp + tp_span)
        )

    def _ep_positions(self, rank_table: Sequence[Sequence[int]]) -> dict[int, int]:
        positions: dict[int, int] = {}
        if not rank_table:
            raise ModelingError("rank_table_invalid")
        for group in rank_table:
            if len(group) != self.ep:
                raise ModelingError(f"rank_table_ep_membership_mismatch:{len(group)}!={self.ep}")
            for position, rank in enumerate(group):
                if type(rank) is not int or rank < 0 or rank in positions:
                    raise ModelingError(f"rank_table_rank_invalid_or_duplicate:{rank}")
                positions[rank] = position
        return positions

    def ep_groups(
        self, logical_to_physical: Sequence[int] | None = None,
        *, rank_table: Sequence[Sequence[int]] | None = None,
    ) -> _Groups:
        if rank_table is not None:
            positions = self._ep_positions(rank_table)
            owners: dict[int, tuple[int, int]] = {}
            for stage in range(self.pp):
                for replica in range(self.external_dp * self.dp):
                    ranks = self.stage_ranks(replica, stage, logical_to_physical)
                    owners.update(dict.fromkeys(ranks, (replica // self.dp, stage)))
            if positions.keys() - owners.keys():
                raise ModelingError("rank_table_member_outside_placement")
            if owners.keys() - positions.keys():
                for stage in range(self.pp):
                    for replica in range(self.external_dp * self.dp):
                        self._require_explicit_tp_coverage(
                            self.stage_ranks(replica, stage, logical_to_physical), positions, stage,
                        )
            if any(len({owners[rank] for rank in group}) != 1 for group in rank_table):
                raise ModelingError("rank_table_crosses_pipeline_or_replica")
            return tuple(tuple(group) for group in rank_table)

        pending = set(range(self.world_size))
        groups: list[tuple[int, ...]] = []
        for rank in range(self.world_size):
            if rank not in pending:
                continue
            coord = self.logical_rank_to_coord(rank)
            replica = coord["external_dp"] * self.dp + coord["dp"]
            lane = coord["pcp"] * self.tp + coord["tp"]
            group = tuple(
                self.stage_rank(rep, stage, local)
                for rep, stage, local in self.ep_group_coords(replica, coord["pp"], lane)
            )
            pending.difference_update(group)
            groups.append(group)
        return _map_if_present(tuple(groups), logical_to_physical)

    def _require_explicit_tp_coverage(
        self, ranks: tuple[int, ...], positions: Mapping[int, int], stage: int,
    ) -> None:
        for start in range(0, len(ranks), self.tp):
            missing = tuple(rank for rank in ranks[start:start + self.tp] if rank not in positions)
            if missing:
                raise ModelingError(f"expert_tp_rank_table_incomplete:stage={stage}:missing={missing}")

    def _expert_tp_groups_for_stage(
        self, ranks: tuple[int, ...], stage: int, positions: Mapping[int, int] | None,
    ) -> _Groups:
        if positions is not None:
            self._require_explicit_tp_coverage(ranks, positions, stage)
        if self.expert_tp == 1:
            return tuple((rank,) for rank in ranks)
        if positions is None:
            stride = self.tp // self.expert_tp
            return tuple(
                group
                for base in range(0, len(ranks), self.tp)
                for offset in range(stride)
                if (group := ranks[base + offset:base + self.tp:stride])
            )
        groups: list[tuple[int, ...]] = []
        for base in range(0, len(ranks), self.tp):
            by_pos: dict[int, list[int]] = {}
            for rank in ranks[base:base + self.tp]:
                by_pos.setdefault(positions[rank], []).append(rank)
            if any(len(members) != self.expert_tp for members in by_pos.values()):
                raise ModelingError("rank_table_expert_tp_width_mismatch")
            groups.extend(tuple(members) for members in by_pos.values())
        return tuple(groups)

    def expert_tp_groups_for_stage(
        self, ranks: tuple[int, ...], stage: int, *, rank_table: Sequence[Sequence[int]] | None = None,
    ) -> _Groups:
        """Group a stage whose ranks are already expressed in the rank table's namespace."""
        if not ranks:
            raise ModelingError(f"expert_tp_stage_has_no_ranks:{stage}")
        positions = None if rank_table is None else self._ep_positions(rank_table)
        return self._expert_tp_groups_for_stage(ranks, stage, positions)

    def expert_tp_groups(
        self, logical_to_physical: Sequence[int] | None = None,
        *, rank_table: Sequence[Sequence[int]] | None = None,
    ) -> _Groups:
        positions = None if rank_table is None else self._ep_positions(rank_table)
        return tuple(
            group
            for replica in range(self.external_dp * self.dp)
            for stage in range(self.pp)
            for group in self._expert_tp_groups_for_stage(
                self.stage_ranks(replica, stage, logical_to_physical), stage, positions,
            )
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "tp": encode(self.tp),
            "dp": encode(self.dp),
            "pp": encode(self.pp),
            "pcp": encode(self.pcp),
            "dcp": encode(self.dcp),
            "ep": encode(self.ep),
            "expert_tp": encode(self.expert_tp),
            "external_dp": encode(self.external_dp),
            "rank_grid_order": encode(self.rank_grid_order),
        }


def validate_fine_grained_tp_groups(
    lattice: RankLatticeSpec, fine_grained_tp: int, *, logical_to_physical: Sequence[int] | None = None,
) -> _Groups:
    """Admit upstream ``reshape(P, D, T)`` groups only for matching stage fibers."""
    width = fine_grained_tp
    plane = lattice.dp * lattice.tp
    if type(width) is not int or width < 1:
        raise ModelingError(f"fine_grained_tp_width_invalid:{width}")
    if width == 1:
        return _map_if_present(tuple((rank,) for rank in range(lattice.world_size)), logical_to_physical)
    if lattice.external_dp * lattice.pcp != 1:
        raise ModelingError(
            f"fine_grained_tp_unsupported_external_dp_or_pcp:X={lattice.external_dp}:C={lattice.pcp}"
        )
    if plane % width:
        raise ModelingError(f"fine_grained_tp_not_divisor_of_stage:{width}!|{plane}")
    _require_matching_stage_fibers(lattice, width, plane)
    if lattice.rank_grid_order != CANONICAL_RANK_GRID_ORDER:
        canonical = replace(lattice, rank_grid_order=CANONICAL_RANK_GRID_ORDER)
        _require_matching_stage_fibers(canonical, width, plane)
    groups = tuple(tuple(range(start, start + width)) for start in range(0, lattice.world_size, width))
    return _map_if_present(groups, logical_to_physical)


def rank_lattice(
    tp: int, dp: int, pp: int, pcp: int, dcp: int, ep: int, expert_tp: int, external_dp: int,
    rank_grid_order: tuple[str, ...] = CANONICAL_RANK_GRID_ORDER,
) -> RankLatticeSpec:
    return RankLatticeSpec(tp, dp, pp, pcp, dcp, ep, expert_tp, external_dp, rank_grid_order)


def _require_matching_stage_fibers(lattice: RankLatticeSpec, width: int, plane: int) -> None:
    for stage, fiber in enumerate(lattice.partition_fibers(("tp", "dp"))):
        for offset in range(0, plane, width):
            start = stage * plane + offset
            upstream = tuple(range(start, start + width))
            expected = fiber[offset:offset + width]
            if upstream != expected:
                raise ModelingError(
                    f"fine_grained_tp_crosses_pp_stage:stage={stage}:upstream={upstream}:expected={expected}"
                )
