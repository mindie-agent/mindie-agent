# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Expert group boundaries and directional row ownership in a MegaMoe ring.

[Role] Transcribe the arch35/arch22 grouping contracts for the MC2 DAG.
[Invariants] Conserve each peer and every bank, including a bank crossing waves.
[Timeouts & Locks] Pure integer arithmetic on rank-local rows.
[Side-Effect Policy] Return immutable wave specifications only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from typing import Final

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    MC2_MEGAMOE_RING_DEPTH,
    DirectedPeerFlow,
)
from mindie_agent.sim.schema.common import ModelingError

from .row_layout import row_format

# mega_moe_gm_layout.h::CalcMemoryMGroupsPerWave and
# mega_moe_kernel_a3.hpp::PERMUTE_CHUNK_SIZE.
MEGAMOE_L1_TILE_M: Final[int] = 256
MEGAMOE_L1_TILE_N: Final[int] = 256
_GMM1_WAVE_GROUP_FACTOR: Final[int] = 4
_A3_PERMUTE_CHUNK_ROWS: Final[int] = 1024
# mega_moe_wave_a8w8.h:23 and mega_moe_wave_a8w4.h:444. The lower
# A8W4 threshold belongs exclusively to a tuned NZ shared-expert ring.
# Routed-only calls do not activate the tuned shared-expert ring.
_GMM2_LAG_MIN_TOKENS: Final[int] = 4096
PACKED_FP4 = frozenset({"mxfp4", "fp4_e2m1"})


@dataclass(frozen=True, slots=True)
class ExpertWave:
    """One entry per M tile. A whole bank is both new and single-tile."""

    rows: tuple[int, ...]
    cold_banks: int
    whole_banks: int

    @property
    def count(self) -> int:
        return sum(self.rows)


def wave_groups(
    spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> tuple[tuple[ExpertWave, ...], int, int]:
    """Apply PlanNextExpertTokenRangeInWave in local expert order."""
    routing = spec.routing.value
    counts = routing.per_expert_token_counts
    total = routing.local_received_tokens
    if any(size < 0 for size in counts):
        raise ModelingError("mc2_negative_expert_count")
    groups = sum(ceil(rows / MEGAMOE_L1_TILE_M) for rows in counts)
    a5 = hw.soc_arch == "A5"
    if a5:
        cores = hw.microarch.value.aic_count
        per_wave = max(ceil(_GMM1_WAVE_GROUP_FACTOR * cores / ceil(2 * spec.intermediate_size / MEGAMOE_L1_TILE_N)),
                       ceil(cores / ceil(spec.hidden_size / MEGAMOE_L1_TILE_N)))
        requested = max(1, spec.internal_chunks)
    else:
        per_wave = max(1, groups)
        requested = max(1, ceil(spec.tokens / _A3_PERMUTE_CHUNK_ROWS), spec.internal_chunks)
    # An explicit chunk can split an expert but cannot enlarge the ring.
    # A rank serving no experts still participates in the wire exchange.
    chunks = min(requested, total) if requested > ceil(groups / per_wave) else 1
    by_wave: list[ExpertWave] = []
    expert = offset = 0
    for chunk in range(chunks):
        row_budget = total // chunks + int(chunk < total % chunks)
        while row_budget:
            tiles: list[int] = []
            cold = whole = 0
            while row_budget and len(tiles) < per_wave:
                size = counts[expert]
                if size:
                    piece = min(MEGAMOE_L1_TILE_M, size - offset, row_budget)
                    cold += int(offset == 0)
                    whole += int(piece == size)
                    tiles.append(piece)
                    offset += piece
                    row_budget -= piece
                if offset == size:
                    expert += 1
                    offset = 0
            by_wave.append(ExpertWave(tuple(tiles), cold, whole))
    if not total:
        by_wave.append(ExpertWave((), 0, 0))
    if sum(wave.count for wave in by_wave) != total:
        raise ModelingError("mc2_wave_row_total_mismatch")
    if not a5:
        return tuple(by_wave), 1, 0
    # Lag uses the source token count before fan-out. A4W4 always
    # consumes GMM2 immediately, including for long prefill requests.
    lag = row_format(spec.dispatch_dtype) not in PACKED_FP4 and spec.tokens >= _GMM2_LAG_MIN_TOKENS
    return tuple(by_wave), MC2_MEGAMOE_RING_DEPTH, int(lag)


def split_counts(total: int, weights: Sequence[int]) -> tuple[int, ...]:
    """Partition integral records by cumulative wave boundaries."""
    volume = sum(weights)
    if not volume:
        return (total,) + (0,) * (len(weights) - 1)
    out: list[int] = []
    prefix = consumed = 0
    for weight in weights:
        prefix += weight
        boundary = total * prefix // volume
        out.append(boundary - consumed)
        consumed = boundary
    return tuple(out)


def _shares_by_peer(counts: tuple[int, ...], weights: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Assign each wave its quota from unscheduled peer counts.

    A peer matrix gives the totals, not an observed token-to-expert
    permutation. Interleave the remaining peers proportionally and assign
    integer remainders once across the wave, including many one-row peers.
    """
    remaining = counts
    result = []
    for amount in split_counts(sum(counts), weights):
        shares = split_counts(amount, remaining)
        result.append(shares)
        remaining = tuple(n - k for n, k in zip(remaining, shares, strict=True))
    return tuple(result)


def split_peer_flows(
    flows: tuple[DirectedPeerFlow, ...], weights: Sequence[int], row_bytes: int,
) -> tuple[tuple[DirectedPeerFlow, ...], ...]:
    """Keep each full token and its scale plane in a single wave.

    Analytic traffic matrices may also carry a fractional expected row.
    Only this residual is apportioned in bytes. No issued row is split.
    """
    if not flows:
        return ((),) * len(weights)
    rows = _shares_by_peer(tuple(f.byte_count // row_bytes for f in flows), weights)
    tails = _shares_by_peer(tuple(f.byte_count % row_bytes for f in flows), weights)
    return tuple(tuple(
        DirectedPeerFlow(f.peer_rank_index, amount, f.explicit_port)
        for f, n, rem in zip(flows, counts, residuals, strict=True)
        if (amount := n * row_bytes + rem)
    ) for counts, residuals in zip(rows, tails, strict=True))
