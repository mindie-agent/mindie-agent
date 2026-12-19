# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical memory-access declarations, sector coverage, and HBM bus terms."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from threading import local
from types import MappingProxyType
from typing import Literal, NamedTuple, TypedDict

from mindie_agent.contracts.ir.hardware import MAX_HBM_RW_ALPHA
from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.hbm import hbm_linear_alpha, hbm_row_times
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import MemoryAccessSpec

from ._periodic_stream import (
    _BISECT_OVERLAP_RATIO as _BISECT_OVERLAP_RATIO,
)
from ._periodic_stream import (
    _MAX_EXPLICIT_SECTOR_INTERVALS as _MAX_EXPLICIT_SECTOR_INTERVALS,
)
from ._periodic_stream import (
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    PeriodicSectorRun,
    _measure_periodic_combo,
    _merge_canonical_pairs,
    _overlap_canonical_intervals,
)
from ._periodic_stream import (
    _align_up as _align_up,
)
from ._periodic_stream import (
    _ceil_div as _ceil_div,
)
from ._periodic_stream import (
    _intersect_byte_intervals as _intersect_byte_intervals,
)
from ._periodic_stream import (
    _measure_byte_intervals as _measure_byte_intervals,
)
from ._periodic_stream import (
    _merge_byte_intervals as _merge_byte_intervals,
)
from ._periodic_stream import (
    _run_is_sector_contiguous as _run_is_sector_contiguous,
)
from ._periodic_stream import (
    _subtract_byte_intervals as _subtract_byte_intervals,
)
from .stage import Stage

DEFAULT_ALIGN_BYTES = 32
DEFAULT_L2_GRANULE_BYTES = 128
BINARY64_EXACT_INT_LIMIT = 1 << 53
_SECTOR_INTERVAL_CACHE_LIMIT = 4096
HBM_DIR_READ = 0
HBM_DIR_WRITE = 1
VALID_COPY_PIPES = frozenset({"mte2_aic", "mte2_aiv", "mte3", "fixpipe"})
VALID_VISIBILITY_SCOPES = frozenset({"owner", "die", "device", "host"})
CachePolicy = Literal["normal", "last_use", "disable", "persistent", "streaming"]
_L2_CACHE_DISABLE: CachePolicy = "disable"
CACHE_POLICY_NORMAL: CachePolicy = "normal"
CACHE_POLICY_LAST_USE: CachePolicy = "last_use"
CACHE_POLICY_DISABLE: CachePolicy = _L2_CACHE_DISABLE
CACHE_POLICY_PERSISTENT: CachePolicy = "persistent"
CACHE_POLICY_STREAMING: CachePolicy = "streaming"
VALID_CACHE_POLICIES: frozenset[CachePolicy] = frozenset({
    CACHE_POLICY_NORMAL, CACHE_POLICY_LAST_USE, CACHE_POLICY_DISABLE, CACHE_POLICY_PERSISTENT, CACHE_POLICY_STREAMING,
})


@dataclass(frozen=True, slots=True)
class ReuseKey:
    """Unique L2 reuse stream identity on a single physical die."""

    die: int
    backing_allocation: str
    tensor_version: int
    reuse_stream: str = "main"

    def __post_init__(self) -> None:
        if type(self.die) is not int or self.die < 0:
            raise ModelingError(f"reuse_key_die_invalid:{self.die!r}")
        if not isinstance(self.backing_allocation, str) or not self.backing_allocation:
            raise ModelingError("reuse_key_backing_required")
        if type(self.tensor_version) is not int or self.tensor_version < 0:
            raise ModelingError(f"reuse_key_version_invalid:{self.tensor_version!r}")
        if not isinstance(self.reuse_stream, str) or not self.reuse_stream:
            raise ModelingError("reuse_key_stream_required")


@dataclass(frozen=True, slots=True)
class VisibilityContract:
    """Producer-consumer visibility and writeback boundary for one memory access."""

    producer_event: str = ""
    scope: Literal["owner", "die", "device", "host"] = "die"
    live_out: bool = False
    private_workspace: bool = False
    proven_alias: bool = False

    def __post_init__(self) -> None:
        if self.scope not in VALID_VISIBILITY_SCOPES:
            raise ModelingError(f"visibility_scope_invalid:{self.scope!r}")


@dataclass(frozen=True, slots=True)
class BurstTurnRule:
    """Mutually exclusive row/stride burst turnaround penalty domain."""

    min_row_bytes: int
    max_row_bytes: Slot[int]
    min_stride_bytes: int
    max_stride_bytes: Slot[int]
    penalty_bytes: float
    evidence_id: str = ""

    def __post_init__(self) -> None:
        if self.min_row_bytes < 0 or self.min_stride_bytes < 0:
            raise ModelingError("burst_turn_rule_domain_negative")
        if self.max_row_bytes.present and self.max_row_bytes.value <= self.min_row_bytes:
            raise ModelingError("burst_turn_rule_row_bounds_invalid")
        if self.max_stride_bytes.present and self.max_stride_bytes.value <= self.min_stride_bytes:
            raise ModelingError("burst_turn_rule_stride_bounds_invalid")
        if not math.isfinite(self.penalty_bytes) or self.penalty_bytes < 0.0:
            raise ModelingError(f"burst_turn_penalty_invalid:{self.penalty_bytes!r}")

    def matches(self, row_bytes: int, stride_bytes: int) -> bool:
        if row_bytes < self.min_row_bytes:
            return False
        if self.max_row_bytes.present and row_bytes >= self.max_row_bytes.value:
            return False
        if stride_bytes < self.min_stride_bytes:
            return False
        return not (self.max_stride_bytes.present and stride_bytes >= self.max_stride_bytes.value)


def burst_turnaround_efficiency(
    row_bytes: int,
    stride_bytes: int,
    rules: Sequence[BurstTurnRule] = (),
) -> float:
    """Return ``eta(r, s) = r / (r + P_turn(s))`` in ``(0, 1]``."""
    if row_bytes <= 0:
        return 1.0
    penalty = 0.0
    matched = 0
    for rule in rules:
        if rule.matches(row_bytes, stride_bytes):
            penalty = float(rule.penalty_bytes)
            matched += 1
    if matched > 1:
        raise ModelingError(f"burst_turn_rules_overlapping:{row_bytes}:{stride_bytes}")
    if penalty <= 0.0:
        return 1.0
    return float(row_bytes) / (float(row_bytes) + penalty)


@dataclass(frozen=True, slots=True)
class _SectorCoverageFields:
    intervals: tuple[tuple[int, int], ...]
    periodic: tuple[PeriodicSectorRun, ...]
    scale_intervals: tuple[tuple[int, int], ...]
    covered_bytes: int


@dataclass(frozen=True, slots=True, init=False)
class SectorCoverage(_SectorCoverageFields):
    """Exact payload and scale coverage with INV-TOTAL-STRUCTURAL-EQ."""

    def __init__(
        self, intervals: tuple[tuple[int, int], ...] = (),
        periodic: tuple[PeriodicSectorRun, ...] = (),
        scale_intervals: tuple[tuple[int, int], ...] = (),
    ) -> None:
        intervals = _merge_byte_intervals(intervals)
        scale_intervals = _merge_byte_intervals(scale_intervals)
        payload = (
            _measure_periodic_combo(periodic, (), intersect=False, extra_left_ivs=intervals)
            if periodic else _measure_byte_intervals(intervals)
        )
        _SectorCoverageFields.__init__(
            self, intervals, periodic, scale_intervals, payload + _measure_byte_intervals(scale_intervals),
        )

    @property
    def empty(self) -> bool:
        return not self.intervals and not self.periodic and not self.scale_intervals

    def measure_bytes(self) -> int:
        return self.covered_bytes

    def overlap_bytes(self, other: SectorCoverage) -> int:
        if self.empty or other.empty:
            return 0
        scale_overlap = _overlap_canonical_intervals(self.scale_intervals, other.scale_intervals)
        if not self.periodic and not other.periodic:
            return _overlap_canonical_intervals(self.intervals, other.intervals) + scale_overlap
        return _measure_periodic_combo(
            self.periodic, other.periodic, intersect=True,
            extra_left_ivs=self.intervals, extra_right_ivs=other.intervals,
        ) + scale_overlap

    def union(self, other: SectorCoverage) -> SectorCoverage:
        if self.empty:
            return other
        if other.empty:
            return self
        periodic = (
            self.periodic if not other.periodic
            else other.periodic if not self.periodic
            else tuple(dict.fromkeys((run.canonical() for run in (*self.periodic, *other.periodic)), False))
        )
        return SectorCoverage(
            intervals=_merge_canonical_pairs(self.intervals, other.intervals),
            periodic=periodic,
            scale_intervals=_merge_canonical_pairs(self.scale_intervals, other.scale_intervals),
        )


EMPTY_COVERAGE = SectorCoverage()


@_bounded_lru_cache(maxsize=_SECTOR_INTERVAL_CACHE_LIMIT)
def _single_sector_span(start: int, end: int) -> SectorCoverage:
    """Share immutable aligned spans without retaining a transfer or its allocation."""
    return SectorCoverage(((start, end),))


@dataclass(frozen=True, slots=True)
class _AddressRunFields:
    runs: tuple[AddressRun, ...]
    alignment_bytes: int
    scale_bytes: int
    sector_bytes: Slot[int]
    expanded_queries: bool
    l2_line_bytes: Slot[int]
    l2_sector_bytes: Slot[int]
    hbm_burst_granule_bytes: int
    hbm_scatter_row_open_bytes: int
    scale_base_byte: Slot[int]


@dataclass(frozen=True, slots=True, init=False)
class AddressRunPlan(_AddressRunFields):
    """Explicit physical runs, layout alignment, and scale metadata for one access."""

    def __init__(
        self, runs: tuple[AddressRun, ...] = (), alignment_bytes: int = DEFAULT_ALIGN_BYTES,
        scale_bytes: int = 0, sector_bytes: Slot[int] = EMPTY_SLOT, expanded_queries: bool = True,
        l2_line_bytes: Slot[int] = EMPTY_SLOT, l2_sector_bytes: Slot[int] = EMPTY_SLOT,
        hbm_burst_granule_bytes: int = 0, hbm_scatter_row_open_bytes: int = 0,
        scale_base_byte: Slot[int] = EMPTY_SLOT,
    ) -> None:
        resolved_sector = (
            sector_bytes.value_or(l2_sector_bytes.value_or(DEFAULT_SECTOR_BYTES))
        )
        if (alignment_bytes < 1 or resolved_sector < 1 or scale_bytes < 0
                or any(g.present and g.value < 1 for g in (l2_line_bytes, l2_sector_bytes))
                or min(hbm_burst_granule_bytes, hbm_scatter_row_open_bytes) < 0
                or (scale_base_byte.present and scale_base_byte.value < 0)):
            raise ModelingError("address_run_plan_invalid_parameters")
        _AddressRunFields.__init__(
            self, runs, alignment_bytes, scale_bytes, sector_bytes, expanded_queries,
            l2_line_bytes, l2_sector_bytes, hbm_burst_granule_bytes, hbm_scatter_row_open_bytes,
            scale_base_byte,
        )

    def _resolved_sector_bytes(self) -> int:
        return self.sector_bytes.value_or(self.l2_sector_bytes.value_or(DEFAULT_SECTOR_BYTES))

    def scale_span(self) -> Slot[tuple[int, int]]:
        """Logical half-open byte interval on the disjoint scale plane, when present."""
        if self.scale_bytes <= 0:
            return EMPTY_SLOT
        active = [run for run in self.runs if run.rows > 0 and run.row_bytes > 0]
        if not active:
            return EMPTY_SLOT
        if self.scale_base_byte.present:
            scale_lo = self.scale_base_byte.value
        else:
            min_base = min(run.base_byte for run in active)
            if min_base == 0:
                scale_lo = 0
            else:
                max_end = max(
                    run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
                    for run in active
                )
                payload_span = max_end - min_base
                scale_lo = (min_base * self.scale_bytes) // payload_span if payload_span > 0 else 0
        return Slot.of((scale_lo, scale_lo + self.scale_bytes))

    def scale_sector_intervals(self, sector_bytes: Slot[int] = EMPTY_SLOT) -> tuple[tuple[int, int], ...]:
        """Sector-rounded interval on the disjoint scale plane."""
        span = self.scale_span()
        if not span.present:
            return ()
        sec = sector_bytes.value if sector_bytes.present else self._resolved_sector_bytes()
        lo, hi = span.value
        return (((lo // sec) * sec, _align_up(hi, sec)),)

    def aligned_copy_bytes(self) -> int:
        """Exact owner-pipe layout transfer bytes (A_f), deduplicating proven aliases."""
        if not self.scale_bytes and len(self.runs) == 1 and self.runs[0].rows == 1:
            return _align_up(self.runs[0].row_bytes, self.alignment_bytes)
        seen_aliases: set[str] = set()
        total = 0
        for run in self.runs:
            if run.rows == 0 or run.row_bytes == 0:
                continue
            if run.proven_alias_group.present:
                if run.proven_alias_group.value in seen_aliases:
                    continue
                seen_aliases.add(run.proven_alias_group.value)
                rows_eff = 1 if run.stride_bytes == 0 else run.rows
            else:
                rows_eff = run.rows
            total += (_align_up(rows_eff * run.row_bytes, self.alignment_bytes) if run.stride_bytes == run.row_bytes
                      else rows_eff * _align_up(run.row_bytes, self.alignment_bytes))
        return total + (_align_up(self.scale_bytes, self.alignment_bytes) if total > 0 and self.scale_bytes else 0)

    def dram_sector_and_service(self, burst_rules: Sequence[BurstTurnRule] = ()) -> tuple[int, float]:
        """Exact integer 32 B sector bytes and burst-adjusted DRAM service bytes (D_f)."""
        ordered = _canonical_dram_runs(self, burst_rules)
        covered = EMPTY_COVERAGE
        sector_total, service_total = 0, 0.0
        single_run = len(ordered) == 1
        sec = self._resolved_sector_bytes()
        for run in ordered:
            if single_run:
                sec_bytes = run.sector_union_bytes(sec)
            else:
                run_cov = AddressRunPlan((run,), alignment_bytes=self.alignment_bytes, sector_bytes=Slot.of(sec)).sector_coverage()
                sec_bytes = max(0, run_cov.measure_bytes() - run_cov.overlap_bytes(covered))
                covered = covered.union(run_cov)
            if sec_bytes > 0:
                sector_total += sec_bytes
                service_total += _burst_service_bytes(self, sec_bytes, run, burst_rules)
        if sector_total > 0 and self.scale_bytes > 0:
            scale_sec = _measure_byte_intervals(self.scale_sector_intervals(Slot.of(sec)))
            sector_total += scale_sec
            service_total += float(scale_sec)
        return sector_total, service_total

    def sector_intervals(self) -> tuple[tuple[int, int], ...]:
        """Return canonical disjoint ``[lo, hi)`` sector-aligned byte intervals."""
        return _cached_sector_intervals(self.runs, self._resolved_sector_bytes())

    def periodic_sector_runs(self) -> tuple[PeriodicSectorRun, ...]:
        """Return exact compact periodic descriptors for gapped runs with ``rows > 4096``."""
        sec = self._resolved_sector_bytes()
        runs = (
            PeriodicSectorRun(run.base_byte, run.rows, run.row_bytes, run.stride_bytes, sec).canonical()
            for run in self.runs
            if run.rows > _MAX_EXPLICIT_SECTOR_INTERVALS and run.row_bytes > 0 and not _run_is_sector_contiguous(run, sec)
        )
        return tuple(dict.fromkeys(runs, False))

    def sector_coverage(self) -> SectorCoverage:
        """Exact sector coverage retaining periodic strided sets and disjoint scale sectors."""
        if not self.scale_bytes and len(self.runs) == 1:
            run = self.runs[0]
            if not run.rows or not run.row_bytes:
                return EMPTY_COVERAGE
            if run.rows == 1:
                sec = self._resolved_sector_bytes()
                return _single_sector_span(
                    run.base_byte // sec * sec, _align_up(run.base_byte + run.row_bytes, sec),
                )
        return SectorCoverage(
            intervals=self.sector_intervals(),
            periodic=self.periodic_sector_runs(),
            scale_intervals=self.scale_sector_intervals(),
        )


class _SectorIntervalCache(local):
    def __init__(self) -> None:
        self.intervals: OrderedDict[tuple[tuple[AddressRun, ...], int], tuple[tuple[int, int], ...]] = OrderedDict()


_SECTOR_INTERVAL_CACHE = _SectorIntervalCache()


def _cached_sector_intervals(
    runs: tuple[AddressRun, ...], sec: int,
) -> tuple[tuple[int, int], ...]:
    cache = _SECTOR_INTERVAL_CACHE.intervals
    key = (runs, sec)
    intervals = cache.get(key)
    if intervals is not None:
        cache.move_to_end(key)
        return intervals
    intervals = _sector_intervals(runs, sec)
    cache[key] = intervals
    if len(cache) > _SECTOR_INTERVAL_CACHE_LIMIT:
        cache.popitem(last=False)
    return intervals


def _sector_intervals(
    runs: tuple[AddressRun, ...], sec: int,
) -> tuple[tuple[int, int], ...]:
    if len(runs) == 1:
        run = runs[0]
        if run.rows == 0 or run.row_bytes == 0:
            return ()
        s0 = (run.base_byte // sec) * sec
        if _run_is_sector_contiguous(run, sec):
            end = (
                run.base_byte + run.row_bytes
                if (run.rows == 1 or run.stride_bytes == 0)
                else run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
            )
            return ((s0, _align_up(end, sec)),)
        if run.rows <= _MAX_EXPLICIT_SECTOR_INTERVALS:
            base, stride, width, rows = run.base_byte, run.stride_bytes, run.row_bytes, run.rows
            # Strictly positive stride larger than aligned row width+sector guarantees
            # sorted, pairwise-disjoint sector intervals with no merge pass needed.
            if stride >= ((width + sec - 1) // sec + 1) * sec:
                if base % sec == 0 and stride % sec == 0:
                    w_aligned = ((width + sec - 1) // sec) * sec
                    return tuple((addr, addr + w_aligned) for addr in range(base, base + rows * stride, stride))
                return tuple(
                    (((addr := base + step * stride) // sec) * sec, _align_up(addr + width, sec))
                    for step in range(rows)
                )
    ivs: list[tuple[int, int]] = []
    for run in runs:
        if run.rows == 0 or run.row_bytes == 0:
            continue
        s0 = (run.base_byte // sec) * sec
        if _run_is_sector_contiguous(run, sec):
            end = run.base_byte + run.row_bytes if (run.rows == 1 or run.stride_bytes == 0) else run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
            ivs.append((s0, _align_up(end, sec)))
        elif run.rows <= _MAX_EXPLICIT_SECTOR_INTERVALS:
            for step in range(run.rows):
                addr = run.base_byte + step * run.stride_bytes
                ivs.append(((addr // sec) * sec, _align_up(addr + run.row_bytes, sec)))
    return _merge_byte_intervals(ivs)


@dataclass(frozen=True, slots=True)
class MemoryAccessPattern:
    """Declarative physical memory access passed to ``RecipeContext.bind_access``."""

    tensor_id: str
    version: int
    die: int
    owner: int
    direction: Literal["read", "write"]
    pipe: Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"]
    logical_bytes: int
    runs: AddressRunPlan
    reuse_key: Slot[ReuseKey] = EMPTY_SLOT
    reuse_distance_bytes: Slot[int] = EMPTY_SLOT
    visibility: VisibilityContract = field(default_factory=VisibilityContract)
    cache_policy: CachePolicy = CACHE_POLICY_NORMAL
    blocking: bool = True
    embedded_rtt_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.tensor_id:
            raise ModelingError("memory_access_tensor_id_required")
        if type(self.version) is not int or self.version < 0:
            raise ModelingError(f"memory_access_version_invalid:{self.version!r}")
        if type(self.die) is not int or self.die < 0:
            raise ModelingError(f"memory_access_die_invalid:{self.die!r}")
        if type(self.owner) is not int or self.owner < 0:
            raise ModelingError(f"memory_access_owner_invalid:{self.owner!r}")
        if self.direction not in {"read", "write"}:
            raise ModelingError(f"memory_access_direction_invalid:{self.direction!r}")
        if self.pipe not in VALID_COPY_PIPES:
            raise ModelingError(f"memory_access_pipe_invalid:{self.pipe!r}")
        if type(self.logical_bytes) is not int or self.logical_bytes < 0:
            raise ModelingError(f"memory_access_logical_bytes_invalid:{self.logical_bytes!r}")
        if self.reuse_distance_bytes.present and (
            type(self.reuse_distance_bytes.value) is not int or self.reuse_distance_bytes.value < 0
        ):
            raise ModelingError(f"memory_access_reuse_distance_invalid:{self.reuse_distance_bytes!r}")
        if self.cache_policy not in VALID_CACHE_POLICIES:
            raise ModelingError(f"memory_access_cache_policy_invalid:{self.cache_policy!r}")
        if not isinstance(self.blocking, bool):
            raise ModelingError(f"memory_access_blocking_invalid:{self.blocking!r}")
        if (isinstance(self.embedded_rtt_ms, bool)
                or not math.isfinite(self.embedded_rtt_ms)
                or self.embedded_rtt_ms < 0.0):
            raise ModelingError(f"memory_access_embedded_rtt_invalid:{self.embedded_rtt_ms!r}")


@dataclass(frozen=True, slots=True)
class ByteLedger:
    """Three-ledger byte conservation audit record for one bound access."""

    logical_tensor_bytes: int
    aligned_transfer_bytes: int
    dram_bus_transaction_bytes: float
    l2_hit_bytes: int
    dram_miss_copy_bytes: int
    dram_sector_bytes: int

    @property
    def dram_service_bytes(self) -> float:
        return self.dram_bus_transaction_bytes

    def __post_init__(self) -> None:
        for field_name, val in (
            ("logical_tensor_bytes", self.logical_tensor_bytes),
            ("aligned_transfer_bytes", self.aligned_transfer_bytes),
            ("l2_hit_bytes", self.l2_hit_bytes),
            ("dram_miss_copy_bytes", self.dram_miss_copy_bytes),
            ("dram_sector_bytes", self.dram_sector_bytes),
        ):
            if type(val) is not int or val < 0:
                raise ModelingError(f"byte_ledger_{field_name}_invalid:{val!r}")
        if self.l2_hit_bytes + self.dram_miss_copy_bytes != self.aligned_transfer_bytes:
            raise ModelingError("byte_ledger_copy_conservation_violated")
        if not math.isfinite(self.dram_bus_transaction_bytes) or self.dram_bus_transaction_bytes < 0.0:
            raise ModelingError("byte_ledger_dram_service_invalid")
        if self.dram_miss_copy_bytes == 0 and (
            self.dram_sector_bytes != 0 or self.dram_bus_transaction_bytes != 0.0
        ):
            raise ModelingError("byte_ledger_zero_miss_requires_zero_dram")


@dataclass(frozen=True, slots=True)
class ConstraintTerm:
    """One normalized row constraint ``ms_per_progress`` for a single flow."""

    row_id: str
    ms_per_progress: float

    def __post_init__(self) -> None:
        if not self.row_id:
            raise ModelingError("constraint_term_row_required")
        if not math.isfinite(self.ms_per_progress) or self.ms_per_progress < 0.0:
            raise ModelingError(f"constraint_term_invalid:{self.row_id}:{self.ms_per_progress!r}")


@dataclass(frozen=True, slots=True)
class CounterTerm:
    """One unique directional delivery counter entry per unit progress."""

    counter_id: str
    work_per_progress: float

    def __post_init__(self) -> None:
        if not self.counter_id:
            raise ModelingError("counter_term_id_required")
        if not math.isfinite(self.work_per_progress) or self.work_per_progress < 0.0:
            raise ModelingError(f"counter_term_invalid:{self.counter_id}:{self.work_per_progress!r}")


def _align_interval_native(lo: int, hi: int, native_sec: int, target_sec: int) -> tuple[int, int]:
    if lo < 0 or hi < lo:
        raise ModelingError(f"sector_interval_invalid:{lo}:{hi}")
    if hi == lo or target_sec % native_sec == 0:
        return lo, hi
    return (lo // native_sec) * native_sec, _align_up(hi, native_sec)


def _align_run_native(run: AddressRun, native_sec: int, target_sec: int) -> tuple[AddressRun, ...]:
    if run.rows == 0 or run.row_bytes == 0:
        return ()
    if target_sec % native_sec == 0:
        return (run,)
    if run.rows == 1 or run.stride_bytes <= max(native_sec, run.row_bytes):
        end_byte = run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
        lo = (run.base_byte // native_sec) * native_sec
        hi = _align_up(end_byte, native_sec)
        return (AddressRun(lo, 1, hi - lo, hi - lo),)
    phase_rows = native_sec // math.gcd(native_sec, run.stride_bytes)
    phase_stride = phase_rows * run.stride_bytes
    aligned: list[AddressRun] = []
    for phase in range(min(phase_rows, run.rows)):
        addr = run.base_byte + phase * run.stride_bytes
        lo = (addr // native_sec) * native_sec
        hi = _align_up(addr + run.row_bytes, native_sec)
        count = (run.rows - 1 - phase) // phase_rows + 1
        aligned.append(AddressRun(lo, count, hi - lo, phase_stride))
    return tuple(aligned)


def _coverage_from_geometry(
    ranges: Sequence[tuple[int, int]],
    address_runs: Sequence[AddressRun],
    scale_intervals: Sequence[tuple[int, int]],
    sector_bytes: int,
) -> SectorCoverage:
    """Build exact canonical ``SectorCoverage`` from byte ranges, runs, and scale intervals."""
    sec = sector_bytes
    ivs = _merge_byte_intervals(
        ((int(lo) // sec) * sec, _align_up(int(hi), sec)) for lo, hi in ranges if int(hi) > int(lo)
    )
    scale_ivs = _merge_byte_intervals(
        ((int(lo) // sec) * sec, _align_up(int(hi), sec)) for lo, hi in scale_intervals if int(hi) > int(lo)
    )
    cov = SectorCoverage(intervals=ivs, scale_intervals=scale_ivs)
    if address_runs:
        run_cov = AddressRunPlan(tuple(address_runs), sector_bytes=Slot.of(sec)).sector_coverage()
        cov = cov.union(run_cov)
    return cov


def _resector_coverage(
    cov: SectorCoverage,
    sector_bytes: int,
    *,
    native_sector: int,
) -> SectorCoverage:
    """Re-round an existing ``SectorCoverage`` to ``sector_bytes`` preserving native sector spans."""
    if cov.empty:
        return cov
    base_native = native_sector
    if base_native < 1 or sector_bytes < 1:
        raise ModelingError(f"sector_bytes_invalid:{base_native}:{sector_bytes}")
    intervals = tuple(
        _align_interval_native(int(lo), int(hi), base_native, sector_bytes)
        for lo, hi in cov.intervals
    )
    scale_intervals = tuple(
        _align_interval_native(int(lo), int(hi), base_native, sector_bytes)
        for lo, hi in cov.scale_intervals
    )
    runs: list[AddressRun] = []
    for pr in cov.periodic:
        pr_sec = int(pr.sector_bytes)
        if pr_sec < 1:
            raise ModelingError(f"sector_bytes_invalid:{pr_sec}")
        runs.extend(
            _align_run_native(
                AddressRun(pr.base_byte, pr.rows, pr.row_bytes, pr.stride_bytes),
                pr_sec,
                sector_bytes,
            )
        )
    return _coverage_from_geometry(intervals, tuple(runs), scale_intervals, sector_bytes)


@dataclass(frozen=True, slots=True)
class DirectionalAccessRecord:
    """Directional sector-level access identity preserved from binding through admission."""

    direction: Literal["read", "write"]
    die: int
    allocation_id: str
    tensor_version: int
    sector_bytes: int = DEFAULT_SECTOR_BYTES
    ranges: tuple[tuple[int, int], ...] = ()
    address_runs: tuple[AddressRun, ...] = ()
    sector_coverage: Slot[SectorCoverage] = EMPTY_SLOT
    missed_coverage: Slot[SectorCoverage] = EMPTY_SLOT
    scale_intervals: tuple[tuple[int, int], ...] = ()
    dram_miss_bytes: int = 0
    dram_sector_bytes: int = 0
    l2_hit_bytes: int = 0
    writeback: bool = False

    def __post_init__(self) -> None:
        if self.direction not in {"read", "write"}:
            raise ModelingError(f"directional_access_direction_invalid:{self.direction!r}")
        if type(self.die) is not int or self.die < 0:
            raise ModelingError(f"directional_access_die_invalid:{self.die!r}")
        if not isinstance(self.allocation_id, str) or not self.allocation_id:
            raise ModelingError("directional_access_allocation_required")
        if type(self.tensor_version) is not int or self.tensor_version < 0:
            raise ModelingError(f"directional_access_version_invalid:{self.tensor_version!r}")
        if type(self.sector_bytes) is not int or self.sector_bytes < 1:
            raise ModelingError(f"directional_access_sector_bytes_invalid:{self.sector_bytes!r}")

    @property
    def identity(self) -> tuple[int, str, int]:
        """Canonical ``(die, allocation_id, tensor_version)`` backing key."""
        return (self.die, self.allocation_id, self.tensor_version)

    @property
    def directional_identity(self) -> tuple[Literal["read", "write"], int, str, int]:
        return self.direction, *self.identity

    def resolved_coverage(self, *, use_missed: bool = False) -> SectorCoverage:
        """Return exact ``SectorCoverage`` for either full access or HBM-missed subset."""
        if use_missed and self.missed_coverage.present:
            return self.missed_coverage.value
        if self.sector_coverage.present:
            return self.sector_coverage.value
        return _coverage_from_geometry(
            self.ranges, self.address_runs, self.scale_intervals, self.sector_bytes,
        )

    def coverage_at_sector(self, sector_bytes: Slot[int], *, use_missed: bool = False) -> SectorCoverage:
        coverage = self.resolved_coverage(use_missed=use_missed)
        return _sector_aligned_coverage(coverage, self.sector_bytes, sector_bytes)


def directional_access_record_for(
    pattern: MemoryAccessPattern,
    ledger: ByteLedger,
    *,
    coverage: Slot[SectorCoverage] = EMPTY_SLOT,
    missed_coverage: Slot[SectorCoverage] = EMPTY_SLOT,
    writeback: bool = False,
) -> DirectionalAccessRecord:
    """Construct the canonical ``DirectionalAccessRecord`` for one bound access."""
    key = pattern.reuse_key
    die, alloc_id, ver = (
        (key.value.die, key.value.backing_allocation, key.value.tensor_version)
        if key.present
        else (pattern.die, pattern.tensor_id, pattern.version)
    )
    sec = pattern.runs._resolved_sector_bytes()
    cov = coverage.value if coverage.present else pattern.runs.sector_coverage()
    periodic_runs = tuple(
        AddressRun(pr.base_byte, pr.rows, pr.row_bytes, pr.stride_bytes)
        for pr in cov.periodic
    )
    return DirectionalAccessRecord(
        direction=pattern.direction,
        die=die,
        allocation_id=alloc_id,
        tensor_version=ver,
        sector_bytes=sec,
        ranges=cov.intervals,
        address_runs=periodic_runs,
        sector_coverage=Slot.of(cov),
        missed_coverage=missed_coverage,
        scale_intervals=cov.scale_intervals,
        dram_miss_bytes=ledger.dram_miss_copy_bytes,
        dram_sector_bytes=ledger.dram_sector_bytes,
        l2_hit_bytes=ledger.l2_hit_bytes,
        writeback=writeback,
    )


class DirectionalAccessFields(TypedDict, total=False):
    direction: str
    die: int
    allocation_id: str
    backing_allocation: str
    tensor_version: int
    sector_bytes: int
    sector_coverage: SectorCoverage
    missed_coverage: SectorCoverage
    ranges: Sequence[tuple[int, int]]
    address_runs: Sequence[AddressRun]
    scale_intervals: Sequence[tuple[int, int]]


def _record_coverage_at_sector(
    record: DirectionalAccessRecord | DirectionalAccessFields,
    sector_bytes: Slot[int], *, use_missed: bool = False,
) -> SectorCoverage:
    if isinstance(record, DirectionalAccessRecord):
        return record.coverage_at_sector(sector_bytes, use_missed=use_missed)
    declared_sector = record.get("sector_bytes")
    rec_sec = sector_bytes.value_or(DEFAULT_SECTOR_BYTES) if declared_sector is None else int(declared_sector)
    if rec_sec < 1:
        raise ModelingError(f"directional_access_sector_bytes_invalid:{rec_sec!r}")
    supplied = record.get("missed_coverage") if use_missed else None
    if supplied is None:
        supplied = record.get("sector_coverage")
    cov = supplied if isinstance(supplied, SectorCoverage) else _coverage_from_geometry(
        record.get("ranges") or (), record.get("address_runs") or (),
        record.get("scale_intervals") or (), rec_sec,
    )
    return _sector_aligned_coverage(cov, rec_sec, sector_bytes)


def _sector_aligned_coverage(cov: SectorCoverage, rec_sec: int, sector_bytes: Slot[int]) -> SectorCoverage:
    target_sec = sector_bytes.value_or(rec_sec)
    if target_sec < 1:
        raise ModelingError(f"directional_hbm_union_sector_invalid:{target_sec!r}")
    if cov.empty:
        return cov
    if (
        target_sec == rec_sec
        and all(pr.sector_bytes == target_sec for pr in cov.periodic)
        and all(lo % target_sec == hi % target_sec == 0
                for intervals in (cov.intervals, cov.scale_intervals) for lo, hi in intervals)
    ):
        return cov
    return _resector_coverage(cov, target_sec, native_sector=rec_sec)


def measure_directional_hbm_union(
    records: Sequence[DirectionalAccessRecord | DirectionalAccessFields | BoundAccess],
    *,
    sector_bytes: Slot[int] = EMPTY_SLOT,
    use_missed_coverage: bool = False,
) -> dict[int, tuple[int, int]]:
    """Return exact per-die ``(read_bytes, write_bytes)`` compulsory HBM sector unions."""
    if sector_bytes.present and (type(sector_bytes.value) is not int or sector_bytes.value < 1):
        raise ModelingError(f"directional_hbm_union_sector_invalid:{sector_bytes.value!r}")
    unions: dict[tuple[str, int, str, int], SectorCoverage] = {}
    direction: str
    rec: DirectionalAccessRecord | DirectionalAccessFields
    for item in records:
        if isinstance(item, BoundAccess):
            if not item.access_record.present:
                continue
            rec = item.access_record.value
        else:
            rec = item
        if isinstance(rec, DirectionalAccessRecord):
            direction, die, alloc, ver = rec.directional_identity
        else:
            direction = str(rec.get("direction") or "").strip().lower()
            die = int(rec.get("die") or 0)
            alloc = str(rec.get("allocation_id") or rec.get("backing_allocation") or "")
            ver = int(rec.get("tensor_version") or 0)
        if direction not in {"read", "write"}:
            raise ModelingError(f"directional_access_direction_invalid:{direction!r}")
        cov = _record_coverage_at_sector(rec, sector_bytes, use_missed=use_missed_coverage)
        if cov.empty:
            continue
        key = (direction, die, alloc, ver)
        prev = unions.get(key)
        unions[key] = cov if prev is None else prev.union(cov)
    totals: dict[int, list[int]] = {}
    for (direction, die, _, _), cov in unions.items():
        pair = totals.setdefault(die, [0, 0])
        pair[HBM_DIR_READ if direction == "read" else HBM_DIR_WRITE] += cov.measure_bytes()
    return {die: (pair[0], pair[1]) for die, pair in totals.items()}


class StageLimit(NamedTuple):
    """Aggregate service constraint for all the ports of one lowered stage."""

    source: str
    gate: str


class AccessBinding(NamedTuple):
    """Physical rates and rows needed to bind a transfer at admission."""

    bus: HbmBusSpec
    hit_rate: float
    miss_rate: float
    l2_rate: float
    pipe_row: str
    l2_row: str
    burst_rules: tuple[BurstTurnRule, ...]
    nominal_rate: float


@dataclass(frozen=True, slots=True)
class BoundAccess:
    """Lowered physical constraints, directional deliveries, and 3-ledger audit."""

    ledger: ByteLedger
    constraints: tuple[ConstraintTerm, ...]
    deliveries: tuple[CounterTerm, ...]
    after: Sequence[str] = ()
    owner: int = 0
    pipe_row_id: str = ""
    l2_row_id: str = ""
    row_rates: Mapping[str, float] = field(default_factory=dict)
    bind_config: Slot[AccessBinding] = EMPTY_SLOT
    access_record: Slot[DirectionalAccessRecord] = EMPTY_SLOT
    copy_units: tuple[int, ...] = ()
    caps: Mapping[str, float] = field(default_factory=dict)
    stage_limits: tuple[StageLimit, ...] = ()

    def stage_placement(self) -> dict[str, tuple[int, ...]]:
        """Place positive copy work on the selected units."""
        if not self.pipe_row_id:
            return {}
        if any(t.row_id == self.pipe_row_id and t.ms_per_progress > 0.0 for t in self.constraints):
            return {self.pipe_row_id: self.copy_units or (self.owner,)}
        return {}

    def stage_work(
        self, *, resource_rates: Mapping[str, float] = MappingProxyType({}),
    ) -> dict[str, float]:
        """Return Engine-native work without double-dividing byte-rate pipes."""
        work: dict[str, float] = {}
        for term in self.constraints:
            if term.ms_per_progress <= 0.0:
                continue
            rate = (
                resource_rates[term.row_id]
                if term.row_id in resource_rates
                else self.row_rates.get(term.row_id)
            )
            # Preserve ledger bytes when the native and bound row use the
            # same unit rate. Scaled progress and mixed hit/miss service
            # still require conversion to the requested resource's units.
            if rate is None:
                amt = term.ms_per_progress
            elif self.bind_config.present and term.row_id == self.l2_row_id and rate == self.bind_config.value.l2_rate:
                amt = float(self.ledger.l2_hit_bytes)
            elif (self.bind_config.present and term.row_id == self.pipe_row_id
                  and (not self.ledger.l2_hit_bytes or rate == self.bind_config.value.hit_rate)
                  and (not self.ledger.dram_miss_copy_bytes or rate == self.bind_config.value.miss_rate)):
                amt = float(self.ledger.aligned_transfer_bytes)
            else:
                amt = term.ms_per_progress * rate
            if term.row_id in work:
                work[term.row_id] += amt
            else:
                work[term.row_id] = amt
        # Resolve after L2 admission. A hit must not reserve any fraction
        # of the stage's HBM cap or strand bandwidth on a shorter sibling.
        for source, limit in self.stage_limits:
            if source in work:
                work[limit] = work[source] / self.caps[source]
        return work

    def to_stage(
        self,
        name: str,
        *,
        after: Sequence[str] = (),
        resource_rates: Mapping[str, float] = MappingProxyType({}),
    ) -> Stage:
        """Build a coupled owner-pinned ``Stage`` for this bound access."""
        deps = tuple(dict.fromkeys((*self.after, *after), False))
        work = self.stage_work(resource_rates=resource_rates)
        delivs = tuple((c.counter_id, c.work_per_progress) for c in self.deliveries if c.work_per_progress > 0.0)
        return Stage(
            name, work=work, after=deps,
            placement=self.stage_placement(), coupled=bool(work), caps=self.caps,
            deliveries=delivs,
        )


@dataclass(frozen=True, slots=True)
class _HbmBusFields:

    die: int
    read_bytes_per_ms: float
    write_bytes_per_ms: float
    alpha_rw: float
    row_r: str = ""
    row_w: str = ""
    ctr_r: str = ""
    ctr_w: str = ""
    memory_access: Slot[MemoryAccessSpec] = field(default=EMPTY_SLOT, repr=False, kw_only=True)
    cold_read_rtt_ms: float = field(default=0.0, kw_only=True)
    embedded_read_rtt_ms: float = field(default=0.0, kw_only=True)

@dataclass(frozen=True, slots=True, init=False)
class HbmBusSpec(_HbmBusFields):
    """Per-die directional 2-row HBM controller specification."""

    def __init__(
        self, die: int, read_bytes_per_ms: float, write_bytes_per_ms: float, alpha_rw: float,
        row_r: str = "", row_w: str = "", ctr_r: str = "", ctr_w: str = "", *,
        memory_access: Slot[MemoryAccessSpec] = EMPTY_SLOT, cold_read_rtt_ms: float = 0.0,
        embedded_read_rtt_ms: float = 0.0,
    ) -> None:
        _HbmBusFields.__init__(
            self, die, read_bytes_per_ms, write_bytes_per_ms, alpha_rw,
            row_r or f"hbm_bus_r@d{die}", row_w or f"hbm_bus_w@d{die}",
            ctr_r or f"hbm_read@d{die}", ctr_w or f"hbm_write@d{die}",
            memory_access=memory_access, cold_read_rtt_ms=cold_read_rtt_ms,
            embedded_read_rtt_ms=embedded_read_rtt_ms,
        )
        self._validate()

    def _validate(self) -> None:
        if type(self.die) is not int or self.die < 0:
            raise ModelingError(f"hbm_bus_die_invalid:{self.die!r}")
        if not math.isfinite(self.read_bytes_per_ms) or self.read_bytes_per_ms <= 0.0:
            raise ModelingError(f"hbm_bus_read_rate_invalid:{self.read_bytes_per_ms!r}")
        if not math.isfinite(self.write_bytes_per_ms) or self.write_bytes_per_ms <= 0.0:
            raise ModelingError(f"hbm_bus_write_rate_invalid:{self.write_bytes_per_ms!r}")
        if isinstance(self.alpha_rw, bool) or not 0.0 <= self.alpha_rw <= MAX_HBM_RW_ALPHA:
            raise ModelingError(f"hbm_bus_alpha_invalid:{self.alpha_rw!r}")
        if (isinstance(self.cold_read_rtt_ms, bool)
                or not math.isfinite(self.cold_read_rtt_ms)
                or self.cold_read_rtt_ms < 0.0):
            raise ModelingError(f"hbm_bus_cold_read_rtt_invalid:{self.cold_read_rtt_ms!r}")
        if (isinstance(self.embedded_read_rtt_ms, bool)
                or not math.isfinite(self.embedded_read_rtt_ms)
                or self.embedded_read_rtt_ms < 0.0):
            raise ModelingError(f"hbm_bus_embedded_read_rtt_invalid:{self.embedded_read_rtt_ms!r}")

    def service_rows(self, read_bytes: float, write_bytes: float) -> tuple[float, float]:
        """Controller row times for one simultaneous request on this die."""
        return hbm_row_times(
            read_bytes / self.read_bytes_per_ms, write_bytes / self.write_bytes_per_ms, self.alpha_rw,
        )

    def terms_for(
        self, direction: Literal["read", "write"], dram_service_bytes: float
    ) -> tuple[ConstraintTerm, ConstraintTerm]:
        """Emit the directional 2-row constraint pair ``(row_r, row_w)``."""
        if dram_service_bytes <= 0.0:
            return (
                ConstraintTerm(self.row_r, 0.0),
                ConstraintTerm(self.row_w, 0.0),
            )
        linear = hbm_linear_alpha(self.alpha_rw)
        if direction == "read":
            t_ms = dram_service_bytes / self.read_bytes_per_ms
            return (
                ConstraintTerm(self.row_r, t_ms),
                ConstraintTerm(self.row_w, linear * t_ms),
            )
        t_ms = dram_service_bytes / self.write_bytes_per_ms
        return (
            ConstraintTerm(self.row_r, linear * t_ms),
            ConstraintTerm(self.row_w, t_ms),
        )


def _plan_sector_bytes(plan: AddressRunPlan) -> int:
    return plan._resolved_sector_bytes()


def _burst_service_bytes(plan: AddressRunPlan, sectors: int, run: AddressRun, rules: Sequence[BurstTurnRule],
                        *, width: Slot[int] = EMPTY_SLOT, stride: Slot[int] = EMPTY_SLOT) -> float:
    granule = 0.0
    if run.layout in {"scatter", "scattered", "gather", "indexed"}:
        granule = float(plan.hbm_scatter_row_open_bytes)
    if run.stride_bytes > run.row_bytes:
        granule = max(granule, float(plan.hbm_burst_granule_bytes))
    if rules:
        w = width.value_or(run.row_bytes)
        s = stride.value_or(run.stride_bytes)
        eff = burst_turnaround_efficiency(w, s, rules)
        if granule <= 0.0:
            return sectors / eff
        if eff < 1.0:
            granule = max(granule, w / eff)
    if granule <= run.row_bytes:
        return float(sectors)
    # Sector fills may already pay for part or all of the service granule.
    wire = run.sector_union_bytes(_plan_sector_bytes(plan))
    rows = run.rows if run.stride_bytes else 1
    return sectors * max(1.0, rows * granule / wire)


def _canonical_dram_runs(
    plan: AddressRunPlan, burst_rules: Sequence[BurstTurnRule] = (),
) -> tuple[AddressRun, ...]:
    """Return deduplicated active runs in canonical burst-cost order independent of input order."""
    nonempty = [run for run in plan.runs if run.rows > 0 and run.row_bytes > 0]
    if len(nonempty) <= 1:
        return tuple(nonempty)
    # Deduplicate proven alias groups deterministically before cost ordering.
    def order(run: AddressRun) -> tuple[int, int, int, int, str, str]:
        return (run.base_byte, run.rows, run.row_bytes, run.stride_bytes, run.layout,
                run.proven_alias_group.value_or(""))

    nonempty.sort(key=order)
    deduped: list[AddressRun] = []
    seen_aliases: set[str] = set()
    for run in nonempty:
        if run.proven_alias_group.present:
            if run.proven_alias_group.value in seen_aliases:
                continue
            seen_aliases.add(run.proven_alias_group.value)
        deduped.append(run)
    if len(deduped) <= 1:
        return tuple(deduped)

    sec = _plan_sector_bytes(plan)

    def _order_key(run: AddressRun) -> tuple[float, int, int, int, int, int, str]:
        wire = run.sector_union_bytes(sec)
        svc = _burst_service_bytes(plan, wire, run, burst_rules) if wire > 0 else 0.0
        ratio = (svc / float(wire)) if wire > 0 else 1.0
        return (ratio, -wire, run.base_byte, run.rows, run.row_bytes, run.stride_bytes, run.layout)

    deduped.sort(key=_order_key)
    return tuple(deduped)


__all__ = [
    "AddressRun",
    "AddressRunPlan",
    "BINARY64_EXACT_INT_LIMIT",
    "BoundAccess",
    "BurstTurnRule",
    "ByteLedger",
    "CachePolicy",
    "ConstraintTerm",
    "CounterTerm",
    "DirectionalAccessRecord",
    "HbmBusSpec",
    "MemoryAccessPattern",
    "PeriodicSectorRun",
    "ReuseKey",
    "SectorCoverage",
    "VisibilityContract",
    "CACHE_POLICY_DISABLE",
    "CACHE_POLICY_LAST_USE",
    "CACHE_POLICY_NORMAL",
    "CACHE_POLICY_PERSISTENT",
    "CACHE_POLICY_STREAMING",
    "VALID_CACHE_POLICIES",
    "_L2_CACHE_DISABLE",
    "DEFAULT_ALIGN_BYTES",
    "DEFAULT_L2_GRANULE_BYTES",
    "DEFAULT_SECTOR_BYTES",
    "HBM_DIR_READ",
    "HBM_DIR_WRITE",
    "burst_turnaround_efficiency",
    "directional_access_record_for",
    "measure_directional_hbm_union",
]
