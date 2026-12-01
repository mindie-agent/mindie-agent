# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cache path geometry, policy and access accounting.

[Role] Declare transaction geometry and describe or journal resolved physical work.
[Invariants] Payload, resident line ranges and next-level work are tracked separately.
[Timeouts & Locks] Records are bounded by the current access's normalized ranges.
[Side-Effect Policy] Updates the caller's per-access journal when recording progress.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from mindie_agent.sim.ir import CacheStateABI
from mindie_agent.sim.ir.leaf_linkage import StatePlaneKind
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .geometry import CacheAccessGeometry, byte_spans_of_line_spans, range_count, subtract_spans

# granular (npu_arch_3510.md:28); no cache hit/miss policy is claimed by it.
A5_LINE_BYTES = 128
# A5 GM copy / UB transaction granule already used by the existing binder.
A5_TRANSFER_BYTES = 32


def cache_access_geometry(
    abi: CacheStateABI, plane: StatePlaneKind, *, rows: int, width: int, offset_bytes: int = 0,
) -> CacheAccessGeometry:
    """Describe rows in a resolved cache plane, including physical page length."""
    dtype = {
        "index_k": abi.index_cache_dtype or abi.main_kv_dtype,
        "ssm_state": abi.mamba_ssm_state_dtype,
        "conv_state": abi.mamba_conv_state_dtype,
    }.get(plane, abi.main_kv_dtype)
    if plane == "mla_latent" and abi.packed_row_bytes_override:
        row_bytes = abi.packed_row_bytes_override
    elif plane == "gqa_kv" and abi.fa_quant_mode == "mxfp8_qfa":
        row_bytes = width
    else:
        row_bytes = int(width * dtype_bytes(dtype))
    if plane == "index_k" and abi.index_scale_dtype is not None:
        row_bytes += int(dtype_bytes(abi.index_scale_dtype))
    return CacheAccessGeometry(
        offset_bytes=offset_bytes, rows=rows, row_bytes=row_bytes,
        page_bytes=abi.kv_block_size_tokens * row_bytes,
    )


def _align_up(value: int, base: int) -> int:
    return (value + base - 1) // base * base


@dataclass(frozen=True)
class CacheGeometry:
    """One declarative cache level between GM requests and next-level lines.

    ``capacity_bytes`` is the competition scope shared by every identity.
    ``line_bytes`` is the next-level transaction width. ``transfer_bytes`` is
    the GM/on-chip copy granule. ``staging_lines`` bounds in-flight occupancy;
    an access never creates one object per byte or per payload line.
    """

    capacity_bytes: int = 0
    line_bytes: int = A5_LINE_BYTES
    transfer_bytes: int = A5_TRANSFER_BYTES
    staging_lines: int = 1

    def __post_init__(self):
        for name in ("capacity_bytes", "line_bytes", "transfer_bytes", "staging_lines"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ModelingError(f"cache_geometry_requires_integer:{name}")
        if self.capacity_bytes < 0:
            raise ModelingError("cache_geometry_capacity_must_be_nonnegative")
        if self.line_bytes < 1 or self.transfer_bytes < 1 or self.staging_lines < 1:
            raise ModelingError("cache_geometry_granules_must_be_positive")

    @property
    def capacity_lines(self) -> int:
        return self.capacity_bytes // self.line_bytes


@dataclass(frozen=True)
class CachePolicy:
    """Access behavior declared by the selected implementation path."""

    bypass: bool = False
    # A cold path has no reusable identity. It never looks up, fills or
    # evicts; state remains untouched even when a long-lived state is passed.
    cold: bool = False
    write_policy: str = "write_through"
    ready_ms: float = 0.0

    def __post_init__(self):
        if type(self.bypass) is not bool or type(self.cold) is not bool:
            raise ModelingError("cache_policy_bypass_and_cold_must_be_boolean")
        if self.write_policy not in {"write_through", "write_back"}:
            raise ModelingError("cache_policy_unknown_write_policy")
        if not isinstance(self.ready_ms, (int, float)) or isinstance(self.ready_ms, bool):
            raise ModelingError("cache_policy_ready_must_be_numeric")
        if not (self.ready_ms >= 0.0):
            raise ModelingError("cache_policy_ready_must_be_nonnegative")


@dataclass(frozen=True)
class CacheAccessResult:
    """Physical quantities resolved for one access against current state."""

    identity: str
    mode: str
    logical_bytes: int
    gm_bytes: int
    onchip_bytes: int
    staging_bytes: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    hbm_read_lines: int
    hbm_write_lines: int
    cache_read_bytes: int
    fill_bytes: int
    evicted_bytes: int
    writeback_bytes: int
    # New bytes written through now because they were not retained. Dirty
    # writebacks remain separate; hbm_write_bytes == direct + writeback.
    direct_write_bytes: int
    hit_lines: int
    miss_lines: int
    resident_bytes: int
    bypassed: bool
    cold_path: bool
    ready_ms: float
    line_bytes: int = A5_LINE_BYTES

    @property
    def hbm_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes

    @property
    def transactions(self) -> int:
        return self.hbm_read_lines + self.hbm_write_lines

    def to_dict(self) -> dict:
        return {
            "identity": self.identity, "mode": self.mode,
            "logical_bytes": self.logical_bytes, "gm_bytes": self.gm_bytes,
            "onchip_bytes": self.onchip_bytes, "staging_bytes": self.staging_bytes,
            "hbm_read_bytes": self.hbm_read_bytes,
            "hbm_write_bytes": self.hbm_write_bytes,
            "hbm_bytes": self.hbm_bytes,
            "hbm_read_lines": self.hbm_read_lines,
            "hbm_write_lines": self.hbm_write_lines,
            "cache_read_bytes": self.cache_read_bytes,
            "fill_bytes": self.fill_bytes, "evicted_bytes": self.evicted_bytes,
            "writeback_bytes": self.writeback_bytes,
            "direct_write_bytes": self.direct_write_bytes,
            "hit_lines": self.hit_lines, "miss_lines": self.miss_lines,
            "resident_bytes": self.resident_bytes, "bypassed": self.bypassed,
            "cold_path": self.cold_path,
            "ready_ms": self.ready_ms,
            "transactions": self.transactions,
        }


def _byte_spans_of_lines(ranges, line):
    return byte_spans_of_line_spans(ranges, line)


@dataclass
class CacheAccessJournal:
    """One access's physical responsibility and its real terminal history.

    Prepared capacity, actual issued stages, publication and retirement live in
    this single record.  A failed issuance therefore cannot silently free a
    reservation or staging slot: the journal still says which work was already
    submitted and whether its physical effect was published.
    """

    identity: str
    holder: int | None = None
    target_lines: int = 0
    reserved_bytes: int = 0
    dirty_lines: int = 0
    dirty_bytes: int = 0
    drain_bytes: int = 0
    direct_bytes: int = 0
    staged_bytes: int = 0
    issued: list = field(default_factory=list)
    published: bool = False
    drained: bool = False
    retired: bool = False
    failure: str = ""

    def note_issue(self, label: str, resource: str | None, amount: float) -> None:
        self.issued.append((label, resource, float(amount)))

    def note_publish(self) -> None:
        self.published = True

    def note_drain(self) -> None:
        self.drained = True

    def note_retire(self) -> None:
        self.retired = True

    def snapshot(self) -> dict:
        return {
            "identity": self.identity, "holder": self.holder,
            "target_lines": self.target_lines,
            "reserved_bytes": self.reserved_bytes,
            "dirty_lines": self.dirty_lines, "dirty_bytes": self.dirty_bytes,
            "drain_bytes": self.drain_bytes,
            "direct_bytes": self.direct_bytes,
            "staged_bytes": self.staged_bytes,
            "issued": [list(item) for item in self.issued],
            "published": self.published, "drained": self.drained,
            "retired": self.retired, "failure": self.failure,
        }


@dataclass
class _Resident:
    lines: int
    # Counts remain the compatibility view. Ranges are actual resident/dirty
    # lines; byte ranges distinguish a resident line from a valid byte span.
    dirty_lines: int = 0
    ranges: tuple = ()
    dirty_ranges: tuple = ()
    valid_bytes: tuple = ()
    dirty_bytes_ranges: tuple = ()


class _ReservationState(Protocol):
    @property
    def geometry(self) -> CacheGeometry: ...

    _reserved_bytes: int
    _resident_bytes: int
    _version: int
    _resident: dict[str, _Resident]

    def _touch(self, identity: str) -> None: ...
    def _account(self, result: CacheAccessResult) -> None: ...
    def _release(self, holder: int) -> None: ...
    def _restore_resident_snapshots(self, restorations: list[tuple[int, str, _Resident]]) -> None: ...


@dataclass(eq=False)
class CacheAccessReservation:
    """Lines/victims held by one in-flight access; publish installs the target."""

    state: _ReservationState
    identity: str
    target_lines: int
    dirty_lines: int
    target_ranges: tuple
    dirty_ranges: tuple
    target_valid_bytes: tuple
    target_dirty_bytes: tuple
    existing_ranges: tuple
    existing_dirty: tuple
    existing_valid: tuple
    existing_dirty_bytes: tuple
    victims: tuple
    result: CacheAccessResult
    bypassed: bool
    holder: int | None = None
    claimed: tuple = ()
    published: bool = False
    finished: bool = False
    # Stable last-use ticket and lines moved from resident to the reversible
    # reservation (clean bypass write).
    existing_recency: int = -1
    existing_reserved_lines: int = 0
    # Dirty victim/preflush bytes that must reach HBM before this target may
    # occupy the same physical slot. The sync adapter and an executable drain
    # stage both close this explicitly.
    drain_bytes: int = 0
    drain_completed: bool = True
    preflushed_ranges: tuple = ()
    journal: CacheAccessJournal | None = None

    def __post_init__(self):
        if self.journal is None:
            line = self.state.geometry.line_bytes
            self.journal = CacheAccessJournal(
                identity=self.identity, holder=self.holder,
                target_lines=self.target_lines,
                reserved_bytes=(self.target_lines * line
                                + self.existing_reserved_lines * line),
                dirty_lines=self.dirty_lines,
                dirty_bytes=range_count(self.target_dirty_bytes),
                drain_bytes=self.drain_bytes,
                direct_bytes=self.result.direct_write_bytes,
                staged_bytes=self.result.staging_bytes)

    @property
    def held_identities(self):
        """Identities claimed by this reservation (zero-byte holds none)."""
        return self.claimed

    def note_issue(self, label: str, resource: str | None,
                   amount: float) -> None:
        self.journal.note_issue(label, resource, amount)

    def mark_drained(self) -> None:
        """Mark the victim/preflush physical handoff as really completed."""
        if not self.drain_completed:
            self.drain_completed = True
            self.journal.note_drain()

    def fail(self, error: Exception) -> None:
        self.journal.failure = f"{type(error).__name__}:{error}"

    def publish(self) -> None:
        if self.finished:
            raise ModelingError("cache_reservation_already_finished")
        if self.published:
            raise ModelingError("cache_reservation_already_published")
        if not self.drain_completed:
            raise ModelingError("cache_reservation_drain_incomplete")
        line = self.state.geometry.line_bytes
        if self.bypassed:
            if self.existing_reserved_lines:
                self.state._reserved_bytes -= (
                    self.existing_reserved_lines * line)
                self.state._version += 1
            self.published = True
            self.journal.reserved_bytes = 0
            self.journal.note_publish()
            return
        if not self.target_lines:
            self.published = True
            self.journal.reserved_bytes = 0
            self.journal.note_publish()
            return
        self.state._reserved_bytes -= self.target_lines * line
        self.state._resident_bytes += self.target_lines * line
        self.state._resident[self.identity] = _Resident(
            self.target_lines, self.dirty_lines, self.target_ranges,
            self.dirty_ranges, self.target_valid_bytes, self.target_dirty_bytes)
        self.state._touch(self.identity)
        self.state._version += 1
        self.published = True
        self.journal.reserved_bytes = 0
        self.journal.note_publish()

    def finish(self) -> None:
        if self.finished:
            raise ModelingError("cache_reservation_already_finished")
        if not self.published:
            raise ModelingError("cache_reservation_finished_before_publish")
        self.state._account(self.result)
        if self.holder is not None:
            self.state._release(self.holder)
        self.state._version += 1
        self.finished = True
        self.journal.note_retire()

    def cancel(self) -> None:
        if self.published or self.finished:
            raise ModelingError("cache_reservation_already_published")
        line = self.state.geometry.line_bytes
        if self.target_lines:
            self.state._reserved_bytes -= self.target_lines * line
        if self.existing_reserved_lines:
            self.state._reserved_bytes -= self.existing_reserved_lines * line
        restorations = []
        if self.existing_ranges:
            # Only the dirty lines that actually drained during preflush are
            # durable in HBM; untouched dirty lines and target-overlapped dirty
            # lines whose direct write never ran remain dirty on rollback.
            if self.drain_completed and self.preflushed_ranges:
                dirty_ranges = subtract_spans(
                    self.existing_dirty, self.preflushed_ranges)
                preflushed_bytes = _byte_spans_of_lines(
                    self.preflushed_ranges, line)
                dirty_bytes = subtract_spans(
                    self.existing_dirty_bytes, preflushed_bytes)
            else:
                dirty_ranges = self.existing_dirty
                dirty_bytes = self.existing_dirty_bytes
            restorations.append((
                self.existing_recency, self.identity,
                _Resident(range_count(self.existing_ranges),
                          range_count(dirty_ranges),
                          self.existing_ranges, dirty_ranges,
                          self.existing_valid, dirty_bytes)))
        if not (self.drain_completed and self.drain_bytes):
            restorations.extend(
                (recency, key, snapshot)
                for key, recency, snapshot, _updated, _drop, _dirty
                in self.victims)
        self.state._restore_resident_snapshots(restorations)
        if self.holder is not None:
            self.state._release(self.holder)
        self.state._version += 1
        self.finished = True
        self.journal.reserved_bytes = 0
        self.journal.note_retire()
