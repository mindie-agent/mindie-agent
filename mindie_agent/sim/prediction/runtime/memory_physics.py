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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from .l2_residency import (
        AdmissionMemoryView,
        DirtyWriteback,
        bind_memory_access,
        cache_policy_for_arch,
    )

from ._periodic_stream import (
    _BISECT_OVERLAP_RATIO as _BISECT_OVERLAP_RATIO,
)
from ._periodic_stream import (
    _MAX_EXPLICIT_SECTOR_INTERVALS,
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    PeriodicSectorRun,
    _align_up,
    _measure_byte_intervals,
    _measure_periodic_combo,
    _merge_byte_intervals,
    _merge_canonical_pairs,
    _overlap_canonical_intervals,
    _run_is_sector_contiguous,
)
from ._periodic_stream import (
    _ceil_div as _ceil_div,
)
from ._periodic_stream import (
    _intersect_byte_intervals as _intersect_byte_intervals,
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
CachePolicy = Literal["normal", "last_use", "disable", "persistent"]
_L2_CACHE_DISABLE: CachePolicy = "disable"
CACHE_POLICY_NORMAL: CachePolicy = "normal"
CACHE_POLICY_LAST_USE: CachePolicy = "last_use"
CACHE_POLICY_DISABLE: CachePolicy = _L2_CACHE_DISABLE
CACHE_POLICY_PERSISTENT: CachePolicy = "persistent"
VALID_CACHE_POLICIES: frozenset[CachePolicy] = frozenset({
    CACHE_POLICY_NORMAL, CACHE_POLICY_LAST_USE, CACHE_POLICY_DISABLE, CACHE_POLICY_PERSISTENT,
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

    producer_event: str | None = None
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
    max_row_bytes: int | None
    min_stride_bytes: int
    max_stride_bytes: int | None
    penalty_bytes: float
    evidence_id: str = ""

    def __post_init__(self) -> None:
        if self.min_row_bytes < 0 or self.min_stride_bytes < 0:
            raise ModelingError("burst_turn_rule_domain_negative")
        if self.max_row_bytes is not None and self.max_row_bytes <= self.min_row_bytes:
            raise ModelingError("burst_turn_rule_row_bounds_invalid")
        if self.max_stride_bytes is not None and self.max_stride_bytes <= self.min_stride_bytes:
            raise ModelingError("burst_turn_rule_stride_bounds_invalid")
        if not math.isfinite(self.penalty_bytes) or self.penalty_bytes < 0.0:
            raise ModelingError(f"burst_turn_penalty_invalid:{self.penalty_bytes!r}")

    def matches(self, row_bytes: int, stride_bytes: int) -> bool:
        if row_bytes < self.min_row_bytes:
            return False
        if self.max_row_bytes is not None and row_bytes >= self.max_row_bytes:
            return False
        if stride_bytes < self.min_stride_bytes:
            return False
        return not (self.max_stride_bytes is not None and stride_bytes >= self.max_stride_bytes)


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
class SectorCoverage:
    """Exact sector coverage combining explicit intervals, periodic runs, and disjoint scale sectors."""

    intervals: tuple[tuple[int, int], ...] = ()
    periodic: tuple[PeriodicSectorRun, ...] = ()
    scale_intervals: tuple[tuple[int, int], ...] = ()
    _canonical: bool = field(default=False, repr=False, compare=False)
    _bytes: int | None = field(default=None, repr=False, compare=False)

    @property
    def empty(self) -> bool:
        return not self.intervals and not self.periodic and not self.scale_intervals

    def measure_bytes(self) -> int:
        if self._bytes is not None:
            return self._bytes
        if not self.periodic:
            payload = (
                _measure_byte_intervals(self.intervals) if self._canonical
                else _measure_byte_intervals(_merge_byte_intervals(self.intervals))
            )
        else:
            payload = _measure_periodic_combo(self.periodic, (), intersect=False, extra_left_ivs=self.intervals)
        scale = (
            _measure_byte_intervals(self.scale_intervals) if self._canonical
            else _measure_byte_intervals(_merge_byte_intervals(self.scale_intervals))
        )
        val = payload + scale
        object.__setattr__(self, "_bytes", val)
        return val

    def overlap_bytes(self, other: SectorCoverage) -> int:
        if self.empty or other.empty:
            return 0
        scale_ov = 0
        if self.scale_intervals and other.scale_intervals:
            ls = self.scale_intervals if self._canonical else _merge_byte_intervals(self.scale_intervals)
            rs = other.scale_intervals if other._canonical else _merge_byte_intervals(other.scale_intervals)
            scale_ov = _overlap_canonical_intervals(ls, rs)
        if not self.periodic and not other.periodic:
            if not self.intervals or not other.intervals:
                return scale_ov
            left = self.intervals if self._canonical else _merge_byte_intervals(self.intervals)
            right = other.intervals if other._canonical else _merge_byte_intervals(other.intervals)
            return _overlap_canonical_intervals(left, right) + scale_ov
        return _measure_periodic_combo(
            self.periodic, other.periodic, intersect=True,
            extra_left_ivs=self.intervals, extra_right_ivs=other.intervals,
        ) + scale_ov

    def union(self, other: SectorCoverage) -> SectorCoverage:
        if self.empty:
            return other
        if other.empty:
            return self
        if self._canonical and other._canonical:
            ivs = _merge_canonical_pairs(self.intervals, other.intervals)
            scale_ivs = _merge_canonical_pairs(self.scale_intervals, other.scale_intervals)
        else:
            ivs = _merge_byte_intervals((*self.intervals, *other.intervals))
            scale_ivs = _merge_byte_intervals((*self.scale_intervals, *other.scale_intervals))
        per = (
            self.periodic if not other.periodic
            else other.periodic if not self.periodic
            else tuple(dict.fromkeys(r.canonical() for r in (*self.periodic, *other.periodic)))
        )
        return SectorCoverage(
            intervals=ivs, periodic=per,
            scale_intervals=scale_ivs,
            _canonical=True,
        )


@dataclass(frozen=True, slots=True)
class AddressRunPlan:
    """Explicit physical runs, layout alignment, and scale metadata for one access."""

    runs: tuple[AddressRun, ...] = ()
    alignment_bytes: int = DEFAULT_ALIGN_BYTES
    scale_bytes: int = 0
    sector_bytes: int | None = None
    expanded_queries: bool = True
    l2_line_bytes: int | None = None
    l2_sector_bytes: int | None = None
    hbm_burst_granule_bytes: int = 0
    hbm_scatter_row_open_bytes: int = 0
    scale_base_byte: int | None = None
    _default_sector: bool = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_default_sector", self.sector_bytes is None)
        resolved_sector = (
            (self.l2_sector_bytes or DEFAULT_SECTOR_BYTES)
            if self.sector_bytes is None else self.sector_bytes
        )
        if self.sector_bytes is None:
            object.__setattr__(self, "sector_bytes", resolved_sector)
        if (self.alignment_bytes < 1 or resolved_sector < 1 or self.scale_bytes < 0
                or any(g is not None and g < 1 for g in (self.l2_line_bytes, self.l2_sector_bytes))
                or min(self.hbm_burst_granule_bytes, self.hbm_scatter_row_open_bytes) < 0
                or (self.scale_base_byte is not None and self.scale_base_byte < 0)):
            raise ModelingError("address_run_plan_invalid_parameters")

    def _resolved_sector_bytes(self) -> int:
        sec = self.sector_bytes
        if sec is None:
            raise ModelingError("address_run_plan_sector_bytes_unset")
        return sec

    def scale_span(self) -> tuple[int, int] | None:
        """Logical half-open byte interval on the disjoint scale plane, or ``None``."""
        if self.scale_bytes <= 0:
            return None
        active = [run for run in self.runs if run.rows > 0 and run.row_bytes > 0]
        if not active:
            return None
        if self.scale_base_byte is not None:
            scale_lo = self.scale_base_byte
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
        return scale_lo, scale_lo + self.scale_bytes

    def scale_sector_intervals(self, sector_bytes: int | None = None) -> tuple[tuple[int, int], ...]:
        """Sector-rounded interval on the disjoint scale plane."""
        span = self.scale_span()
        if span is None:
            return ()
        sec = self._resolved_sector_bytes() if sector_bytes is None else sector_bytes
        lo, hi = span
        return (((lo // sec) * sec, _align_up(hi, sec)),)

    def aligned_copy_bytes(self) -> int:
        """Exact owner-pipe layout transfer bytes (A_f), deduplicating proven aliases."""
        seen_aliases: set[str] = set()
        total = 0
        for run in self.runs:
            if run.rows == 0 or run.row_bytes == 0:
                continue
            if run.proven_alias_group is not None:
                if run.proven_alias_group in seen_aliases:
                    continue
                seen_aliases.add(run.proven_alias_group)
                rows_eff = 1 if run.stride_bytes == 0 else run.rows
            else:
                rows_eff = run.rows
            total += (_align_up(rows_eff * run.row_bytes, self.alignment_bytes) if run.stride_bytes == run.row_bytes
                      else rows_eff * _align_up(run.row_bytes, self.alignment_bytes))
        return total + (_align_up(self.scale_bytes, self.alignment_bytes) if total > 0 and self.scale_bytes else 0)

    def dram_sector_and_service(self, burst_rules: Sequence[BurstTurnRule] = ()) -> tuple[int, float]:
        """Exact integer 32 B sector bytes and burst-adjusted DRAM service bytes (D_f)."""
        ordered = _canonical_dram_runs(self, burst_rules)
        covered = SectorCoverage()
        sector_total, service_total = 0, 0.0
        single_run = len(ordered) == 1
        sec = self._resolved_sector_bytes()
        for run in ordered:
            if single_run:
                sec_bytes = run.sector_union_bytes(sec)
            else:
                run_cov = AddressRunPlan((run,), alignment_bytes=self.alignment_bytes, sector_bytes=sec).sector_coverage()
                sec_bytes = max(0, run_cov.measure_bytes() - run_cov.overlap_bytes(covered))
                covered = covered.union(run_cov)
            if sec_bytes > 0:
                sector_total += sec_bytes
                service_total += _burst_service_bytes(self, sec_bytes, run, burst_rules)
        if sector_total > 0 and self.scale_bytes > 0:
            scale_sec = _measure_byte_intervals(self.scale_sector_intervals(sec))
            sector_total += scale_sec
            service_total += float(scale_sec)
        return sector_total, service_total

    def sector_intervals(self) -> tuple[tuple[int, int], ...]:
        """Return canonical disjoint ``[lo, hi)`` sector-aligned byte intervals."""
        return _cached_sector_intervals(self.runs, self._resolved_sector_bytes())

    def periodic_sector_runs(self) -> tuple[PeriodicSectorRun, ...]:
        """Return exact compact periodic descriptors for gapped runs with ``rows > 4096``."""
        sec = self._resolved_sector_bytes()
        return tuple(dict.fromkeys(
            PeriodicSectorRun(run.base_byte, run.rows, run.row_bytes, run.stride_bytes, sec).canonical()
            for run in self.runs
            if run.rows > _MAX_EXPLICIT_SECTOR_INTERVALS and run.row_bytes > 0 and not _run_is_sector_contiguous(run, sec)
        ))

    def sector_coverage(self) -> SectorCoverage:
        """Exact sector coverage retaining periodic strided sets and disjoint scale sectors."""
        sec = self._resolved_sector_bytes()
        scale_ivs = self.scale_sector_intervals(sec)
        scale_sec = _measure_byte_intervals(scale_ivs)
        known_bytes = (
            self.runs[0].sector_union_bytes(sec) + scale_sec
            if len(self.runs) == 1 else None
        )
        return SectorCoverage(
            intervals=self.sector_intervals(),
            periodic=self.periodic_sector_runs(),
            scale_intervals=scale_ivs,
            _canonical=True,
            _bytes=known_bytes,
        )


@lru_cache(maxsize=_SECTOR_INTERVAL_CACHE_LIMIT)
def _cached_sector_intervals(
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
    reuse_key: ReuseKey | None = None
    reuse_distance_bytes: int | None = None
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
        if self.reuse_distance_bytes is not None and (
            type(self.reuse_distance_bytes) is not int or self.reuse_distance_bytes < 0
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
        for field_name in (
            "logical_tensor_bytes", "aligned_transfer_bytes",
            "l2_hit_bytes", "dram_miss_copy_bytes", "dram_sector_bytes",
        ):
            val = getattr(self, field_name)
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


def _rec_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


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
    cov = SectorCoverage(intervals=ivs, scale_intervals=scale_ivs, _canonical=True)
    if address_runs:
        run_cov = AddressRunPlan(tuple(address_runs), sector_bytes=sec).sector_coverage()
        cov = cov.union(run_cov)
    return cov


def _resector_coverage(
    cov: SectorCoverage,
    sector_bytes: int,
    *,
    native_sector: int | None = None,
) -> SectorCoverage:
    """Re-round an existing ``SectorCoverage`` to ``sector_bytes`` preserving native sector spans."""
    if cov.empty:
        return cov
    base_native = sector_bytes if native_sector is None else native_sector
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
    sector_coverage: SectorCoverage | None = None
    missed_coverage: SectorCoverage | None = None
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

    def resolved_coverage(self, *, use_missed: bool = False) -> SectorCoverage:
        """Return exact ``SectorCoverage`` for either full access or HBM-missed subset."""
        if use_missed and self.missed_coverage is not None:
            return self.missed_coverage
        if self.sector_coverage is not None:
            return self.sector_coverage
        return _coverage_from_geometry(
            self.ranges, self.address_runs, self.scale_intervals, self.sector_bytes,
        )


def directional_access_record_for(
    pattern: MemoryAccessPattern,
    ledger: ByteLedger,
    *,
    coverage: SectorCoverage | None = None,
    missed_coverage: SectorCoverage | None = None,
    writeback: bool = False,
) -> DirectionalAccessRecord:
    """Construct the canonical ``DirectionalAccessRecord`` for one bound access."""
    key = pattern.reuse_key
    die, alloc_id, ver = (
        (key.die, key.backing_allocation, key.tensor_version)
        if key is not None
        else (pattern.die, pattern.tensor_id, pattern.version)
    )
    sec = pattern.runs._resolved_sector_bytes()
    cov = pattern.runs.sector_coverage() if coverage is None else coverage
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
        sector_coverage=cov,
        missed_coverage=missed_coverage,
        scale_intervals=cov.scale_intervals,
        dram_miss_bytes=ledger.dram_miss_copy_bytes,
        dram_sector_bytes=ledger.dram_sector_bytes,
        l2_hit_bytes=ledger.l2_hit_bytes,
        writeback=writeback,
    )


def _record_coverage_at_sector(
    record: Any, sector_bytes: int | None, *, use_missed: bool = False,
) -> SectorCoverage:
    raw_rec_sec = _rec_field(record, "sector_bytes", None)
    rec_sec = (
        (DEFAULT_SECTOR_BYTES if sector_bytes is None else sector_bytes)
        if raw_rec_sec is None
        else int(raw_rec_sec)
    )
    if rec_sec < 1:
        raise ModelingError(f"directional_access_sector_bytes_invalid:{rec_sec!r}")
    target_sec = rec_sec if sector_bytes is None else sector_bytes
    if target_sec < 1:
        raise ModelingError(f"directional_hbm_union_sector_invalid:{target_sec!r}")
    if isinstance(record, DirectionalAccessRecord):
        cov = record.resolved_coverage(use_missed=use_missed)
    else:
        raw_cov = _rec_field(record, "missed_coverage", None) if use_missed else None
        if raw_cov is None:
            raw_cov = _rec_field(record, "sector_coverage", None)
        if isinstance(raw_cov, SectorCoverage):
            cov = raw_cov
        else:
            cov = _coverage_from_geometry(
                tuple(_rec_field(record, "ranges", ()) or ()),
                tuple(_rec_field(record, "address_runs", ()) or ()),
                tuple(_rec_field(record, "scale_intervals", ()) or ()),
                rec_sec,
            )
    if cov.empty:
        return cov
    if (
        target_sec == rec_sec
        and cov._canonical
        and all(pr.sector_bytes == target_sec for pr in cov.periodic)
    ):
        return cov
    return _resector_coverage(cov, target_sec, native_sector=rec_sec)


def measure_directional_hbm_union(
    records: Sequence[Any],
    *,
    sector_bytes: int | None = None,
    use_missed_coverage: bool = False,
) -> dict[int, tuple[int, int]]:
    """Return exact per-die ``(read_bytes, write_bytes)`` compulsory HBM sector unions."""
    if sector_bytes is not None and (type(sector_bytes) is not int or sector_bytes < 1):
        raise ModelingError(f"directional_hbm_union_sector_invalid:{sector_bytes!r}")
    unions: dict[tuple[str, int, str, int], SectorCoverage] = {}
    for item in records:
        rec = item.access_record if isinstance(item, BoundAccess) else item
        if rec is None:
            continue
        direction = str(_rec_field(rec, "direction", "") or "").strip().lower()
        if direction not in {"read", "write"}:
            raise ModelingError(f"directional_access_direction_invalid:{direction!r}")
        cov = _record_coverage_at_sector(rec, sector_bytes, use_missed=use_missed_coverage)
        if cov.empty:
            continue
        die = int(_rec_field(rec, "die", 0) or 0)
        alloc = str(
            _rec_field(rec, "allocation_id", "")
            or _rec_field(rec, "backing_allocation", "")
            or ""
        )
        ver = int(_rec_field(rec, "tensor_version", 0) or 0)
        key = (direction, die, alloc, ver)
        prev = unions.get(key)
        unions[key] = cov if prev is None else prev.union(cov)
    totals: dict[int, list[int]] = {}
    for (direction, die, _, _), cov in unions.items():
        pair = totals.setdefault(die, [0, 0])
        pair[HBM_DIR_READ if direction == "read" else HBM_DIR_WRITE] += cov.measure_bytes()
    return {die: (pair[0], pair[1]) for die, pair in totals.items()}


@dataclass(frozen=True, slots=True)
class BoundAccess:
    """Lowered physical constraints, directional deliveries, and 3-ledger audit."""

    ledger: ByteLedger
    constraints: tuple[ConstraintTerm, ...]
    deliveries: tuple[CounterTerm, ...]
    after: tuple[str, ...] = ()
    owner: int = 0
    pipe_row_id: str = ""
    l2_row_id: str = ""
    row_rates: Mapping[str, float] = field(default_factory=dict)
    bind_config: tuple[Any, ...] | None = None
    access_record: DirectionalAccessRecord | None = None

    def stage_placement(self) -> dict[str, tuple[int, ...]]:
        """Pin the copy pipe to ``owner`` when it carries positive work."""
        if not self.pipe_row_id:
            return {}
        if any(t.row_id == self.pipe_row_id and t.ms_per_progress > 0.0 for t in self.constraints):
            return {self.pipe_row_id: (self.owner,)}
        return {}

    def stage_work(
        self, *, resource_rates: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Return Engine-native work without double-dividing byte-rate pipes."""
        work: dict[str, float] = {}
        for term in self.constraints:
            if term.ms_per_progress <= 0.0:
                continue
            rate = (
                resource_rates[term.row_id]
                if resource_rates is not None and term.row_id in resource_rates
                else self.row_rates.get(term.row_id)
            )
            amt = term.ms_per_progress * float(rate) if rate is not None else term.ms_per_progress
            work[term.row_id] = work.get(term.row_id, 0.0) + amt
        return work

    def to_stage(
        self,
        name: str,
        *,
        after: Sequence[str] = (),
        resource_rates: Mapping[str, float] | None = None,
    ) -> Stage:
        """Build a coupled owner-pinned ``Stage`` for this bound access."""
        deps = tuple(dict.fromkeys((*self.after, *after)))
        work = self.stage_work(resource_rates=resource_rates)
        delivs = tuple((c.counter_id, c.work_per_progress) for c in self.deliveries if c.work_per_progress > 0.0)
        return Stage(
            name, work=work, after=deps,
            placement=self.stage_placement(), coupled=bool(work),
            deliveries=delivs,
        )


@dataclass(frozen=True, slots=True)
class HbmBusSpec:
    """Per-die directional 2-row HBM controller specification."""

    die: int
    read_bytes_per_ms: float
    write_bytes_per_ms: float
    alpha_rw: float
    row_r: str = ""
    row_w: str = ""
    ctr_r: str = ""
    ctr_w: str = ""
    memory_access: Any = field(default=None, compare=False, repr=False, kw_only=True)
    cold_read_rtt_ms: float = field(default=0.0, kw_only=True)
    embedded_read_rtt_ms: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.die) is not int or self.die < 0:
            raise ModelingError(f"hbm_bus_die_invalid:{self.die!r}")
        if not math.isfinite(self.read_bytes_per_ms) or self.read_bytes_per_ms <= 0.0:
            raise ModelingError(f"hbm_bus_read_rate_invalid:{self.read_bytes_per_ms!r}")
        if not math.isfinite(self.write_bytes_per_ms) or self.write_bytes_per_ms <= 0.0:
            raise ModelingError(f"hbm_bus_write_rate_invalid:{self.write_bytes_per_ms!r}")
        if not math.isfinite(self.alpha_rw) or not (0.0 <= self.alpha_rw <= 1.0):
            raise ModelingError(f"hbm_bus_alpha_invalid:{self.alpha_rw!r}")
        if (isinstance(self.cold_read_rtt_ms, bool)
                or not math.isfinite(self.cold_read_rtt_ms)
                or self.cold_read_rtt_ms < 0.0):
            raise ModelingError(f"hbm_bus_cold_read_rtt_invalid:{self.cold_read_rtt_ms!r}")
        if (isinstance(self.embedded_read_rtt_ms, bool)
                or not math.isfinite(self.embedded_read_rtt_ms)
                or self.embedded_read_rtt_ms < 0.0):
            raise ModelingError(f"hbm_bus_embedded_read_rtt_invalid:{self.embedded_read_rtt_ms!r}")
        if not self.row_r:
            object.__setattr__(self, "row_r", f"hbm_bus_r@d{self.die}")
        if not self.row_w:
            object.__setattr__(self, "row_w", f"hbm_bus_w@d{self.die}")
        if not self.ctr_r:
            object.__setattr__(self, "ctr_r", f"hbm_read@d{self.die}")
        if not self.ctr_w:
            object.__setattr__(self, "ctr_w", f"hbm_write@d{self.die}")

    def terms_for(
        self, direction: Literal["read", "write"], dram_service_bytes: float
    ) -> tuple[ConstraintTerm, ConstraintTerm]:
        """Emit the directional 2-row constraint pair ``(row_r, row_w)``."""
        if dram_service_bytes <= 0.0:
            return (
                ConstraintTerm(self.row_r, 0.0),
                ConstraintTerm(self.row_w, 0.0),
            )
        if direction == "read":
            t_ms = dram_service_bytes / self.read_bytes_per_ms
            return (
                ConstraintTerm(self.row_r, t_ms),
                ConstraintTerm(self.row_w, self.alpha_rw * t_ms),
            )
        t_ms = dram_service_bytes / self.write_bytes_per_ms
        return (
            ConstraintTerm(self.row_r, self.alpha_rw * t_ms),
            ConstraintTerm(self.row_w, t_ms),
        )


def _plan_sector_bytes(plan: AddressRunPlan) -> int:
    sec = plan.sector_bytes
    if sec is None:
        raise ModelingError("address_run_plan_sector_bytes_unset")
    return sec


def _burst_service_bytes(plan: AddressRunPlan, sectors: int, run: AddressRun, rules: Sequence[BurstTurnRule],
                        *, width: int | None = None, stride: int | None = None) -> float:
    granule = 0.0
    if run.layout in {"scatter", "scattered", "gather", "indexed"}:
        granule = float(plan.hbm_scatter_row_open_bytes)
    if run.stride_bytes > run.row_bytes:
        granule = max(granule, float(plan.hbm_burst_granule_bytes))
    if rules:
        w = run.row_bytes if width is None else width
        s = run.stride_bytes if stride is None else stride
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
    nonempty.sort(
        key=lambda r: (
            r.base_byte, r.rows, r.row_bytes, r.stride_bytes, r.layout,
            r.proven_alias_group or "",
        )
    )
    deduped: list[AddressRun] = []
    seen_aliases: set[str] = set()
    for run in nonempty:
        if run.proven_alias_group is not None:
            if run.proven_alias_group in seen_aliases:
                continue
            seen_aliases.add(run.proven_alias_group)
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
    "AdmissionMemoryView",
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
    "DirtyWriteback",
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
    "VALID_CACHE_POLICIES",
    "_L2_CACHE_DISABLE",
    "DEFAULT_ALIGN_BYTES",
    "DEFAULT_L2_GRANULE_BYTES",
    "DEFAULT_SECTOR_BYTES",
    "HBM_DIR_READ",
    "HBM_DIR_WRITE",
    "bind_memory_access",
    "burst_turnaround_efficiency",
    "cache_policy_for_arch",
    "directional_access_record_for",
    "measure_directional_hbm_union",
]


def __getattr__(name: str):
    if name in {"AdmissionMemoryView", "DirtyWriteback", "bind_memory_access", "cache_policy_for_arch"}:
        from .l2_residency import (
            AdmissionMemoryView,
            DirtyWriteback,
            bind_memory_access,
            cache_policy_for_arch,
        )

        return {
            "AdmissionMemoryView": AdmissionMemoryView,
            "DirtyWriteback": DirtyWriteback,
            "bind_memory_access": bind_memory_access,
            "cache_policy_for_arch": cache_policy_for_arch,
        }[name]
    raise AttributeError(name)
