# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Whole-step compulsory HBM sectors and direct-MAC reload certificates.

[Role] Bound cut traffic and expose direction choices for excess service.
[Invariants] Union compulsory sectors by version. Share reload bounds by maximum.
[Timeouts & Locks] Logarithmic inversion and bounded sector-union storage, with no locks.
[Side-Effect Policy] Pure integer and rational calculations.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from fractions import Fraction
from heapq import merge
from math import gcd, isqrt, lcm
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    DirectionalAccessFields,
    DirectionalAccessRecord,
    SectorCoverage,
)
from mindie_agent.sim.templates.contracts import (
    BilinearContractionSpec,
    FusedRegionSummary,
    TensorRangeObligation,
    compose_step_obligations,
)

if TYPE_CHECKING:
    from typing_extensions import TypeIs

SECTOR_BYTES = 32
BITS_PER_BYTE = 8
MAX_EXPLICIT_STRIDED_ROWS = 4096
MAX_PERIODIC_LCM = 65536
MAX_PERIODIC_SPANS = 65536
MAX_EXPLICIT_EPOCH_ACCOUNTS = 65536
BILINEAR_PRODUCT_FACTOR = 4
RANK_ONE_KINDS = frozenset({
    "gdn", "kda", "linear_attention", "mamba", "gla", "deltanet", "lightning", "retnet",
})

__all__ = (
    "SECTOR_BYTES", "BITS_PER_BYTE", "MAX_EXPLICIT_STRIDED_ROWS", "EpochAccount",
    "verify_epoch_trace", "CompulsoryHbmCut", "PebbleReloadResult", "SurplusCouplingSite",
    "SurplusCouplingMode", "SurplusResourceCharge",
    "compute_compulsory_hbm_cut", "extract_directional_access_records",
    "direct_mac_pebble_reload_bound", "build_surplus_coupling_sites",
)


@dataclass(frozen=True, slots=True)
class EpochAccount:
    complete_pairs: int
    split_out_pairs: int
    epoch_pair_cap: int


def verify_epoch_trace(trace: tuple[EpochAccount, ...], total_pairs: int) -> bool:
    for epoch in trace:
        accounted = epoch.complete_pairs + epoch.split_out_pairs
        if accounted > epoch.epoch_pair_cap:
            return False
        total_pairs -= accounted
    return total_pairs <= 0


@dataclass(frozen=True, slots=True)
class CompulsoryHbmCut:
    die: int
    read_bytes: int
    write_bytes: int
    read_keys_count: int
    write_keys_count: int


@dataclass(frozen=True, slots=True)
class PebbleReloadResult:
    contraction_id: str
    die: int
    eligible: bool
    reason: str
    total_pairs: int
    min_io_bits: int
    min_io_bytes: int
    epochs: int
    epoch_accounts: tuple[EpochAccount, ...]


@dataclass(frozen=True, slots=True)
class SurplusResourceCharge:
    resource: str
    bytes: Fraction


@dataclass(frozen=True, slots=True)
class SurplusCouplingMode:
    direction: Literal["read", "write"]
    charges: tuple[SurplusResourceCharge, ...]


@dataclass(frozen=True, slots=True)
class SurplusCouplingSite:
    die: int
    surplus_bytes: int
    read_only: bool
    alpha_rw: Fraction
    modes: tuple[SurplusCouplingMode, ...]


_T = TypeVar("_T")
_Intervals: TypeAlias = Iterable[tuple[int, int]]
_NO_INTERVALS: _Intervals = ()


class _AddressGeometry(Protocol):
    @property
    def base_byte(self) -> int: ...

    @property
    def rows(self) -> int: ...

    @property
    def row_bytes(self) -> int: ...

    @property
    def stride_bytes(self) -> int: ...


@runtime_checkable
class _AddressRunConverter(Protocol):
    def to_address_run(self) -> AddressRun: ...


class _CoverageRun(_AddressGeometry, Protocol):
    @property
    def sector_bytes(self) -> int | None: ...


_NO_PERIODIC_RUNS: Iterable[_CoverageRun] = ()


class _Coverage(Protocol):
    @property
    def empty(self) -> bool: ...

    @property
    def intervals(self) -> _Intervals: ...

    @property
    def periodic(self) -> Iterable[_CoverageRun]: ...

    @property
    def scale_intervals(self) -> _Intervals: ...


class _DirectionalGeometry(Protocol):
    @property
    def direction(self) -> str: ...

    @property
    def die(self) -> int: ...

    @property
    def allocation_id(self) -> str: ...

    @property
    def backing_allocation(self) -> str: ...

    @property
    def tensor_version(self) -> int: ...

    @property
    def sector_bytes(self) -> int: ...

    @property
    def ranges(self) -> _Intervals: ...

    @property
    def scale_intervals(self) -> _Intervals: ...

    @property
    def address_runs(self) -> Iterable[_AddressGeometry]: ...

    @property
    def missed_coverage(self) -> _Coverage | None: ...

    @property
    def sector_coverage(self) -> _Coverage | None: ...


@runtime_checkable
class _HasDirection(Protocol):
    @property
    def direction(self) -> str: ...


_DirectionalRecord: TypeAlias = DirectionalAccessRecord | DirectionalAccessFields | _DirectionalGeometry


@runtime_checkable
class _AccessWrapper(Protocol):
    @property
    def access_record(self) -> _DirectionalRecord | None: ...


@runtime_checkable
class _DirectionalView(Protocol):
    def directional_access_records(self) -> Iterable[_DirectionalRecord | BoundAccess] | None: ...


def _field_or(read: Callable[[], _T], default: _T) -> _T:
    # Legacy record objects can omit fields that canonical records always carry.
    with suppress(AttributeError):
        return read()
    return default


def _has_direction(value: _T) -> TypeGuard[_DirectionalGeometry]:
    return isinstance(value, _HasDirection)


_AccessRecordInput: TypeAlias = _DirectionalRecord | BoundAccess | _AccessWrapper | None


def _is_record_mapping(
    value: _AccessRecordInput | Iterable[_AccessRecordInput],
) -> TypeIs[DirectionalAccessFields]:
    return isinstance(value, Mapping)


def _is_record_source(value: _T) -> TypeGuard[Mapping[str, Iterable[_DirectionalRecord | BoundAccess] | DirectionalAccessFields]]:
    return isinstance(value, Mapping)


def _is_record_iterable(value: _T) -> TypeGuard[Iterable[_DirectionalRecord | BoundAccess]]:
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes))


def _merged_spans(spans: Iterable[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    start = end = 0
    for lo, hi in spans:
        if lo > end:
            if end > start:
                yield start, end
            start, end = lo, hi
        elif hi > end:
            end = hi
    if end > start:
        yield start, end


def _run_spans(run: AddressRun, sector: int) -> Iterator[tuple[int, int]]:
    end_offset = run.row_bytes + sector - 1
    stop = run.base_byte + run.rows * run.stride_bytes
    return ((lo // sector, (lo + end_offset) // sector)
            for lo in range(run.base_byte, stop, run.stride_bytes))


@dataclass(slots=True)
class _SectorSet:
    intervals: set[tuple[int, int]] = field(default_factory=set)
    strided: set[AddressRun] = field(default_factory=set)

    def add_interval(self, lo: int, hi: int, sector: int) -> None:
        if lo < 0 or hi < lo:
            raise ValueError("invalid tensor byte range")
        if hi > lo:
            self.intervals.add((lo // sector, (hi + sector - 1) // sector))

    def add_address_runs(self, address_runs: Iterable[AddressRun], sector: int) -> None:
        for run in address_runs:
            if run.rows == 0 or run.row_bytes == 0:
                continue
            if run.rows == 1 or run.stride_bytes <= max(sector, run.row_bytes):
                end_byte = run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
                self.add_interval(run.base_byte, end_byte, sector)
            else:
                self.strided.add(run)

    def add_coverage(self, coverage: _Coverage, sector: int, *, rec_sector: int | None = None) -> None:
        native_sector = sector if rec_sector is None else rec_sector
        for lo, hi in _field_or(lambda: coverage.intervals, _NO_INTERVALS) or ():
            alo, ahi = _align_interval_for_sector(int(lo), int(hi), native_sector, sector)
            self.add_interval(alo, ahi, sector)
        periodic = _field_or(lambda: coverage.periodic, _NO_PERIODIC_RUNS) or ()
        if periodic:
            for prun in periodic:
                raw_sector = None
                with suppress(AttributeError):
                    raw_sector = prun.sector_bytes
                prun_sector = native_sector if raw_sector is None else int(raw_sector)
                if prun_sector < 1:
                    raise ValueError("sector size must be positive")
                self.add_address_runs(
                    _align_run_for_sector(_to_address_run(prun), prun_sector, sector),
                    sector,
                )

    def add(self, obligation: TensorRangeObligation, sector: int) -> None:
        for lo, hi in obligation.ranges:
            self.add_interval(lo, hi, sector)
        self.add_address_runs(obligation.address_runs, sector)

    def measure(self, sector: int) -> int:
        intervals = list(self.intervals)
        periodic = set()
        for run in self.strided:
            # Every row in a phase has the same byte offset within its first sector.
            phase_rows = sector // gcd(run.stride_bytes, sector)
            step = phase_rows * run.stride_bytes // sector
            for phase in range(min(phase_rows, run.rows)):
                base = run.base_byte + phase * run.stride_bytes
                rows = (run.rows - 1 - phase) // phase_rows + 1
                lo = base // sector
                hi = (base + run.row_bytes + sector - 1) // sector
                if rows == 1 or hi - lo >= step:
                    intervals.append((lo, hi + (rows - 1) * step))
                else:
                    periodic.add((lo, hi - lo, step, rows))

        if not periodic:
            return sector * sum(hi - lo for lo, hi in _merged_spans(sorted(intervals)))
        if len(periodic) == 1:
            start, width, step, rows = next(iter(periodic))

            def run_prefix(address: int) -> int:
                completed, tail = divmod(max(0, address - start), step)
                return min(completed, rows) * width + (min(tail, width) if completed < rows else 0)

            return sector * (width * rows + sum(
                hi - lo - (run_prefix(hi) - run_prefix(lo))
                for lo, hi in _merged_spans(sorted(intervals))
            ))
        steps = {step for _, _, step, _ in periodic}
        period = 1
        for step in steps:
            period = lcm(period, step)
            if period > MAX_PERIODIC_LCM and len(steps) > 1:
                break
        else:
            # Quotient spans pay for allocation and sorting, so use them when they compress the rows.
            span_limit = min(MAX_PERIODIC_SPANS, sum(run.rows for run in self.strided) // 2)
            if sum(width * min(period // step, rows) for _, width, step, rows in periodic) <= span_limit:
                return sector * self._measure_periodic(sorted(intervals), periodic, period)
        # A large common period can cost more than merging the sorted runs directly.
        runs = (_run_spans(run, sector) for run in self.strided)
        return sector * sum(hi - lo for lo, hi in _merged_spans(merge(sorted(self.intervals), *runs)))

    @staticmethod
    def _measure_periodic(
        intervals: _Intervals, periodic: Iterable[tuple[int, int, int, int]], period: int,
    ) -> int:
        by_res: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for start, width, step, rows in periodic:
            cycle = period // step
            for row in range(min(cycle, rows)):
                count = (rows - 1 - row) // cycle + 1
                first = start + row * step
                for address in range(first, first + width):
                    quotient, residue = divmod(address, period)
                    by_res[residue].append((quotient, quotient + count))
        # Include all explicit sectors, then reconcile only occupied residues.
        total = 0
        for lo, hi in _merged_spans(intervals):
            total += hi - lo
            if hi - lo < len(by_res):
                for address in range(lo, hi):
                    quotient, residue = divmod(address, period)
                    if residue in by_res:
                        by_res[residue].append((quotient, quotient + 1))
                        total -= 1
            else:
                for residue, spans in by_res.items():
                    q_lo = (lo - residue + period - 1) // period
                    q_hi = (hi - residue + period - 1) // period
                    if q_hi > q_lo:
                        spans.append((q_lo, q_hi))
                        total -= q_hi - q_lo
        return total + sum(hi - lo for spans in by_res.values()
                           for lo, hi in _merged_spans(sorted(spans)))


def measure_logical_bytes(obligations: Sequence[TensorRangeObligation]) -> int:
    coverage: dict[tuple[int, str, int], _SectorSet] = defaultdict(_SectorSet)
    for item in obligations:
        coverage[item.die, item.allocation_id, item.tensor_version].add(item, 1)
    return sum(spans.measure(1) for spans in coverage.values())


def _bound_directional_record(item: BoundAccess) -> DirectionalAccessRecord | None:
    return item.access_record.value if item.access_record.present else None


def _unwrap_directional_record(item: _AccessRecordInput) -> _DirectionalRecord | None:
    """Unwrap a bound access, directional record, or legacy mapping."""
    if isinstance(item, BoundAccess):
        return _bound_directional_record(item)
    return _unwrap_legacy_directional_record(item)


def _unwrap_legacy_directional_record(
    item: _DirectionalRecord | _AccessWrapper | None,
) -> _DirectionalRecord | None:
    if item is None:
        return None
    if isinstance(item, _AccessWrapper):
        inner = item.access_record
        if inner is not None:
            return inner
    if _is_record_mapping(item):
        return item if "direction" in item else None
    if isinstance(item, DirectionalAccessRecord) or _has_direction(item):
        return item
    return None


def extract_directional_access_records(source: _T) -> tuple[_DirectionalRecord, ...]:
    """Collect directional records from a metadata record, bound accesses, or an admission view."""
    if source is None:
        return ()
    records: list[_DirectionalRecord] = []
    if isinstance(source, _DirectionalView) and callable(source.directional_access_records):
        for rec in source.directional_access_records() or ():
            unwrapped = _unwrap_directional_record(rec)
            if unwrapped is not None:
                records.append(unwrapped)
        return tuple(records)
    if _is_record_source(source):
        for key in ("directional_hbm_accesses", "directional_access_records", "bound_accesses"):
            raw = source.get(key)
            if raw is None:
                continue
            if _is_record_mapping(raw):
                unwrapped = _unwrap_directional_record(raw)
                if unwrapped is not None:
                    records.append(unwrapped)
                continue
            for item in raw:
                unwrapped = _unwrap_directional_record(item)
                if unwrapped is not None:
                    records.append(unwrapped)
        return tuple(records)
    if _is_record_iterable(source):
        for item in source:
            unwrapped = _unwrap_directional_record(item)
            if unwrapped is not None:
                records.append(unwrapped)
    return tuple(records)


def _to_address_run(run: _AddressGeometry) -> AddressRun:
    if isinstance(run, AddressRun):
        return run
    if isinstance(run, _AddressRunConverter) and callable(run.to_address_run):
        return run.to_address_run()
    return AddressRun(
        int(run.base_byte), int(run.rows), int(run.row_bytes), int(run.stride_bytes),
    )


def _align_interval_for_sector(lo: int, hi: int, rec_sector: int, out_sector: int) -> tuple[int, int]:
    if lo < 0 or hi < lo:
        raise ValueError("invalid tensor byte range")
    if hi == lo or out_sector % rec_sector == 0:
        return lo, hi
    return (lo // rec_sector) * rec_sector, ((hi + rec_sector - 1) // rec_sector) * rec_sector


def _align_run_for_sector(run: AddressRun, rec_sector: int, out_sector: int) -> Iterator[AddressRun]:
    if run.rows == 0 or run.row_bytes == 0:
        return
    if out_sector % rec_sector == 0:
        yield run
        return
    if run.rows == 1 or run.stride_bytes <= max(rec_sector, run.row_bytes):
        end_byte = run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes
        lo = (run.base_byte // rec_sector) * rec_sector
        hi = ((end_byte + rec_sector - 1) // rec_sector) * rec_sector
        yield AddressRun(lo, 1, hi - lo, hi - lo)
        return
    phase_rows = rec_sector // gcd(rec_sector, run.stride_bytes)
    phase_stride = phase_rows * run.stride_bytes
    for phase in range(min(phase_rows, run.rows)):
        addr = run.base_byte + phase * run.stride_bytes
        lo = (addr // rec_sector) * rec_sector
        hi = ((addr + run.row_bytes + rec_sector - 1) // rec_sector) * rec_sector
        count = (run.rows - 1 - phase) // phase_rows + 1
        yield AddressRun(lo, count, hi - lo, phase_stride)


def _align_raw_intervals(
    raw_intervals: Iterable[tuple[int, int]], sector: int,
) -> tuple[tuple[int, int], ...]:
    aligned: list[tuple[int, int]] = []
    for lo, hi in raw_intervals:
        ilo, ihi = int(lo), int(hi)
        if ilo < 0 or ihi < ilo:
            raise ValueError("invalid tensor byte range")
        if ihi > ilo:
            aligned.append(((ilo // sector) * sector, ((ihi + sector - 1) // sector) * sector))
    return tuple(aligned)


def _coverage_from_record_geometry(
    record: DirectionalAccessFields | _DirectionalGeometry, rec_sector: int,
) -> SectorCoverage:
    ranges: _Intervals
    scales: _Intervals
    if _is_record_mapping(record):
        ranges = record.get("ranges", ())
        scales = record.get("scale_intervals", ())
        address_runs: Iterable[_AddressGeometry] = record.get("address_runs", ())
    else:
        ranges = _field_or(lambda: record.ranges, _NO_INTERVALS)
        scales = _field_or(lambda: record.scale_intervals, _NO_INTERVALS)
        address_runs = _field_or(lambda: record.address_runs, ())
    ivs = _align_raw_intervals(ranges or (), rec_sector)
    scale_ivs = _align_raw_intervals(scales or (), rec_sector)
    runs = tuple(_to_address_run(run) for run in (address_runs or ()))
    cov = SectorCoverage(intervals=ivs, scale_intervals=scale_ivs)
    if runs:
        cov = cov.union(AddressRunPlan(runs, sector_bytes=Slot.of(rec_sector)).sector_coverage())
    return cov


def _resolve_record_coverage(
    record: _DirectionalRecord, rec_sector: int, *, use_missed_coverage: bool,
) -> _Coverage:
    if isinstance(record, DirectionalAccessRecord):
        return record.resolved_coverage(use_missed=use_missed_coverage)
    if _is_record_mapping(record):
        coverage: _Coverage | None = record.get("missed_coverage") if use_missed_coverage else None
        if coverage is None:
            coverage = record.get("sector_coverage")
    else:
        coverage = _field_or(lambda: record.missed_coverage, None) if use_missed_coverage else None
        if coverage is None:
            coverage = _field_or(lambda: record.sector_coverage, None)
    if coverage is not None:
        return coverage
    return _coverage_from_record_geometry(record, rec_sector)


def _canonical_placement(record: DirectionalAccessRecord, default_sector: int) -> tuple[int, str, int, int]:
    return (
        int(record.die or 0), str(record.allocation_id), int(record.tensor_version or 0),
        int(record.sector_bytes or default_sector),
    )


def _legacy_placement(record: _DirectionalGeometry, default_sector: int) -> tuple[int, str, int, int]:
    return (
        int(_field_or(lambda: record.die, 0) or 0),
        str(_field_or(lambda: record.allocation_id, "")
            or _field_or(lambda: record.backing_allocation, "") or ""),
        int(_field_or(lambda: record.tensor_version, 0) or 0),
        int(_field_or(lambda: record.sector_bytes, default_sector) or default_sector),
    )


def _add_directional_record(
    target_payload: dict[tuple[int, str, int], _SectorSet],
    target_scale: dict[tuple[int, str, int], _SectorSet],
    record: _DirectionalRecord,
    default_sector: int,
    *,
    use_missed_coverage: bool = False,
) -> None:
    if isinstance(record, DirectionalAccessRecord):
        die, alloc, version, rec_sector = _canonical_placement(record, default_sector)
    elif _is_record_mapping(record):
        die = int(record.get("die", 0) or 0)
        declared_allocation = record.get("allocation_id")
        alloc = str(declared_allocation or record.get("backing_allocation") or "")
        version = int(record.get("tensor_version", 0) or 0)
        rec_sector = int(record.get("sector_bytes", default_sector) or default_sector)
    else:
        die, alloc, version, rec_sector = _legacy_placement(record, default_sector)
    if rec_sector < 1:
        raise ValueError("sector size must be positive")
    coverage = _resolve_record_coverage(
        record, rec_sector, use_missed_coverage=use_missed_coverage,
    )
    if _field_or(lambda: coverage.empty, False):
        return
    key = (die, alloc, version)
    intervals = _field_or(lambda: coverage.intervals, _NO_INTERVALS) or ()
    periodic = _field_or(lambda: coverage.periodic, _NO_PERIODIC_RUNS) or ()
    if intervals or periodic:
        target_payload[key].add_coverage(coverage, default_sector, rec_sector=rec_sector)
    for lo, hi in _field_or(lambda: coverage.scale_intervals, _NO_INTERVALS) or ():
        alo, ahi = _align_interval_for_sector(int(lo), int(hi), rec_sector, default_sector)
        target_scale[key].add_interval(alo, ahi, default_sector)


def _record_direction(record: _DirectionalRecord) -> str:
    declared = record.get("direction", "") if _is_record_mapping(record) else _field_or(lambda: record.direction, "")
    return str(declared or "").strip().lower()


def _compute_compulsory_hbm_cut_and_reads(
    summaries: Sequence[FusedRegionSummary] = (),
    *,
    sector_bytes: int = SECTOR_BYTES,
    access_records: Sequence[_DirectionalRecord | BoundAccess | _AccessWrapper] = (),
    use_missed_coverage: bool = False,
) -> tuple[
    dict[int, CompulsoryHbmCut],
    dict[tuple[int, str, int], _SectorSet],
    dict[tuple[int, str, int], int],
]:
    if sector_bytes < 1:
        raise ValueError("sector size must be positive")
    reads: dict[tuple[int, str, int], _SectorSet] = defaultdict(_SectorSet)
    writes: dict[tuple[int, str, int], _SectorSet] = defaultdict(_SectorSet)
    read_scales: dict[tuple[int, str, int], _SectorSet] = defaultdict(_SectorSet)
    write_scales: dict[tuple[int, str, int], _SectorSet] = defaultdict(_SectorSet)
    if summaries:
        read_obligations, write_obligations = compose_step_obligations(summaries)
        for item in read_obligations:
            reads[(item.die, item.allocation_id, item.tensor_version)].add(item, sector_bytes)
        for item in write_obligations:
            writes[(item.die, item.allocation_id, item.tensor_version)].add(item, sector_bytes)
    for raw_rec in access_records:
        rec = _unwrap_directional_record(raw_rec)
        if rec is None:
            continue
        direction = _record_direction(rec)
        if direction == "read":
            _add_directional_record(reads, read_scales, rec, sector_bytes, use_missed_coverage=use_missed_coverage)
        elif direction == "write":
            _add_directional_record(writes, write_scales, rec, sector_bytes, use_missed_coverage=use_missed_coverage)

    totals: dict[int, CompulsoryHbmCut] = {}
    read_payload_bytes: dict[tuple[int, str, int], int] = {}
    for key in set(reads) | set(read_scales):
        die = key[0]
        cut = totals.get(die, CompulsoryHbmCut(die, 0, 0, 0, 0))
        if key in reads:
            payload_b = reads[key].measure(sector_bytes)
            read_payload_bytes[key] = payload_b
        else:
            payload_b = 0
        scale_b = read_scales[key].measure(sector_bytes) if key in read_scales else 0
        if payload_b + scale_b > 0:
            totals[die] = replace(
                cut,
                read_bytes=cut.read_bytes + payload_b + scale_b,
                read_keys_count=cut.read_keys_count + 1,
            )
    for key in set(writes) | set(write_scales):
        die = key[0]
        cut = totals.get(die, CompulsoryHbmCut(die, 0, 0, 0, 0))
        payload_b = writes[key].measure(sector_bytes) if key in writes else 0
        scale_b = write_scales[key].measure(sector_bytes) if key in write_scales else 0
        if payload_b + scale_b > 0:
            totals[die] = replace(
                cut,
                write_bytes=cut.write_bytes + payload_b + scale_b,
                write_keys_count=cut.write_keys_count + 1,
            )
    return totals, dict(reads), read_payload_bytes


def compute_compulsory_hbm_cut(
    summaries: Sequence[FusedRegionSummary] = (),
    *,
    sector_bytes: int = SECTOR_BYTES,
    access_records: Sequence[_DirectionalRecord | BoundAccess | _AccessWrapper] = (),
    use_missed_coverage: bool = False,
) -> dict[int, CompulsoryHbmCut]:
    totals, _, _ = _compute_compulsory_hbm_cut_and_reads(
        summaries,
        sector_bytes=sector_bytes,
        access_records=access_records,
        use_missed_coverage=use_missed_coverage,
    )
    return totals


def _full_epoch(capacity: int, resident: int, denom: int, bits_acc: int) -> EpochAccount:
    # Between survivor-floor jumps the completed-pair term increases. At jump
    # boundaries the survivor term is integral and convexity applies before flooring.
    budget = 2 * capacity
    first_jump = budget % bits_acc
    last_jump = budget - ((capacity + bits_acc - 1) // bits_acc) * bits_acc
    loads = (0, capacity, first_jump, last_jump)

    def account(load: int) -> EpochAccount:
        complete = (resident + load) ** 2 // denom
        split = (budget - load) // bits_acc
        return EpochAccount(complete, split, complete + split)

    def pair_cap(epoch: EpochAccount) -> int:
        return epoch.epoch_pair_cap

    return max((account(load) for load in loads if 0 <= load <= capacity), key=pair_cap)


def direct_mac_pebble_reload_bound(spec: BilinearContractionSpec) -> PebbleReloadResult:
    pairs = spec.m * spec.n
    if not (spec.distinct_operands and spec.address_injective_across_k):
        return PebbleReloadResult(spec.contraction_id, spec.die, False,
                                  "operand_address_multiplicity_unproved", max(0, pairs), 0, 0, 0, ())
    reasons = (
        (spec.crosses_cut, "boundary_crossing_unproved"),
        (spec.pair_injective and spec.kind.lower() not in RANK_ONE_KINDS, "pair_injectivity_unproved"),
        (spec.direct_mac_no_recomp, "direct_mac_without_recomputation_unproved"),
        (spec.m >= 0 and spec.n >= 0 and min(spec.k_red, spec.bits_a, spec.bits_b,
         spec.bits_acc, spec.pool_capacity_bytes) > 0, "invalid_contraction_geometry"),
    )
    for eligible, reason in reasons:
        if not eligible:
            return PebbleReloadResult(spec.contraction_id, spec.die, False, reason,
                                      max(0, pairs), 0, 0, 0, ())

    capacity = BITS_PER_BYTE * spec.pool_capacity_bytes
    denom = BILINEAR_PRODUCT_FACTOR * spec.k_red**2 * spec.bits_a * spec.bits_b
    entry = 0 if spec.cold_entry else capacity
    target_square = pairs * denom
    root = isqrt(target_square)
    threshold = root + (root * root < target_square)
    io = max(0, threshold - entry)
    epochs = 1
    trace: tuple[EpochAccount, ...]
    if io <= capacity:
        complete = (entry + io) ** 2 // denom
        trace = (EpochAccount(complete, 0, complete),)
    else:
        first = _full_epoch(capacity, entry, denom, spec.bits_acc)
        interior = _full_epoch(capacity, capacity, denom, spec.bits_acc)

        def envelope(io_bits: int) -> int:
            full, offset = divmod(io_bits - 1, capacity)
            final = (capacity + offset + 1) ** 2 // denom
            return first.epoch_pair_cap + (full - 1) * interior.epoch_pair_cap + final

        lo, hi = capacity, io
        if interior.epoch_pair_cap == 0 and envelope(hi) < pairs:
            # No finite I/O budget can realize this geometry under the hypotheses.
            return PebbleReloadResult(spec.contraction_id, spec.die, False,
                                      "epoch_capacity_cannot_cover_pairs", pairs, 0, 0, 0, ())
        while envelope(hi) < pairs:
            hi *= 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if envelope(mid) >= pairs:
                hi = mid
            else:
                lo = mid
        io = hi
        full, offset = divmod(io - 1, capacity)
        complete = (capacity + offset + 1) ** 2 // denom
        epochs = full + 1
        repeats = full - 1
        middle: tuple[EpochAccount, ...]
        if epochs > MAX_EXPLICIT_EPOCH_ACCOUNTS:
            # Lean checks additive accounts. Fold a repeated interior run into
            # its exact sum so witness size stays bounded for extreme geometry.
            middle = (EpochAccount(interior.complete_pairs * repeats,
                                   interior.split_out_pairs * repeats,
                                   interior.epoch_pair_cap * repeats),)
        else:
            middle = (interior,) * repeats
        trace = (first, *middle, EpochAccount(complete, 0, complete))
    assert verify_epoch_trace(trace, pairs)
    return PebbleReloadResult(spec.contraction_id, spec.die, True, "eligible",
                              pairs, io, io // BITS_PER_BYTE, epochs, trace)


def build_surplus_coupling_sites(
    cuts: Mapping[int, CompulsoryHbmCut], reload_results: Sequence[PebbleReloadResult], *,
    alpha_rw: Fraction = Fraction(1, 1), write_free_by_die: Mapping[int, bool] | Iterable[tuple[int, bool]] = (),
) -> tuple[SurplusCouplingSite, ...]:
    if not 0 <= alpha_rw <= 1:
        raise ValueError("read/write cross-charge must be in [0, 1]")
    upper_reads = dict(write_free_by_die)
    bounds: dict[int, int] = defaultdict(int)
    for result in reload_results:
        if result.eligible:
            bounds[result.die] = max(bounds[result.die], result.min_io_bytes)

    sites = []
    for die, bound in sorted(bounds.items()):
        cut = cuts.get(die, CompulsoryHbmCut(die, 0, 0, 0, 0))
        surplus = max(0, bound - cut.read_bytes - cut.write_bytes)
        if surplus == 0:
            continue
        read = f"hbm_bus_r@d{die}"
        write = f"hbm_bus_w@d{die}"
        size = Fraction(surplus)
        modes = [SurplusCouplingMode("read", (
            SurplusResourceCharge(read, size),
            SurplusResourceCharge(write, alpha_rw * size),
            SurplusResourceCharge(f"mte2_total@d{die}", size),
        ))]
        read_only = upper_reads.get(die, False)
        if not read_only:
            modes.append(SurplusCouplingMode("write", (
                SurplusResourceCharge(read, alpha_rw * size),
                SurplusResourceCharge(write, size),
                SurplusResourceCharge(f"write_total@d{die}", size),
            )))
        sites.append(SurplusCouplingSite(die, surplus, read_only, alpha_rw, tuple(modes)))
    return tuple(sites)
