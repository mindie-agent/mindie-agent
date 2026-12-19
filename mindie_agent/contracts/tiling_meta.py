# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib contracts for device-side tiling metadata, OR status reduction,
sparse snapshot FIRST/REUSE, Split-KV, and full layer overhead accounting.

[Role]
  Define immutable data structures governing:
  * Fixed/dynamic ACLGraph tiling metadata ABI v2 separation.
  * Per-lane exclusive status slots and deterministic OR error reduction.
  * Full accounting of metadata production, zeroing, status reduction, and
    reorder overhead in ``BlockKernelDispatch``, ``RegionSpec.launch_budget``,
    and full layer timing.
  * Paired sparse gather, ``FIRST / REUSE`` snapshot keys with content/scale
    generation invalidation, and stateful shadow write-set commits.

[Invariants]
  * Pure Python stdlib + relative ``contracts`` imports only.
  * Zero I/O or subprocess side effects.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

from .kernel import DispatchRole, MatchStatus, SublayerDispatchGate

TILING_OVERHEAD_SCHEMA = "mindie-tiling-overhead-report/1"
SPARSE_SNAPSHOT_SCHEMA = "mindie-sparse-snapshot-key/1"
PER_LANE_STATUS_SCHEMA = "mindie-per-lane-status/1"

OverheadKind = Literal[
    "metadata_produce",
    "zeroing",
    "status_reduce",
    "reorder",
    "split_kv_reduce",
    "sparse_snapshot",
]

_VALID_OVERHEAD_KINDS: frozenset[str] = frozenset(
    {
        "metadata_produce",
        "zeroing",
        "status_reduce",
        "reorder",
        "split_kv_reduce",
        "sparse_snapshot",
    }
)


def _require_nonempty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_nonneg_int(value: object, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")
    return value


def _require_nonneg_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite non-negative float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class OverheadDispatchAccounting:
    """Explicit accounting of one metadata/zeroing/reduction/reorder overhead step."""

    kind: OverheadKind
    dispatch_name: str
    role: DispatchRole
    physical_launches: int
    measured_us: float
    fused_into_kernel: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _VALID_OVERHEAD_KINDS:
            raise ValueError(f"unsupported overhead kind: {self.kind!r}")
        _require_nonempty(self.dispatch_name, "dispatch_name")
        if not isinstance(self.role, DispatchRole):
            raise ValueError("role must be a DispatchRole")
        _require_nonneg_int(self.physical_launches, "physical_launches")
        _require_nonneg_float(self.measured_us, "measured_us")
        if not isinstance(self.fused_into_kernel, str):
            raise ValueError("fused_into_kernel must be a string")
        if self.physical_launches == 0 and not self.fused_into_kernel.strip():
            raise ValueError(
                "physical_launches == 0 is only valid when fused_into_kernel names the host dispatch"
            )


@dataclass(frozen=True, slots=True)
class LayerOverheadBudgetReport:
    """Full-layer dispatch, launch-budget, and timing accounting report."""

    region_id: str
    launch_budget: int
    observed_physical_launches: int
    launch_status: MatchStatus
    core_us: float
    overhead_us: float
    total_layer_us: float
    overhead_items: tuple[OverheadDispatchAccounting, ...]
    sublayer_gate: SublayerDispatchGate
    passed: bool
    failure_reasons: tuple[str, ...]
    schema: str = TILING_OVERHEAD_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != TILING_OVERHEAD_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_nonempty(self.region_id, "region_id")
        _require_nonneg_int(self.launch_budget, "launch_budget")
        _require_nonneg_int(self.observed_physical_launches, "observed_physical_launches")
        _require_nonneg_float(self.core_us, "core_us")
        _require_nonneg_float(self.overhead_us, "overhead_us")
        _require_nonneg_float(self.total_layer_us, "total_layer_us")
        if type(self.passed) is not bool:
            raise ValueError("passed must be a boolean")


@dataclass(frozen=True, slots=True)
class PairedGatherEntryContract:
    """One paired sparse gather entry preserving dual valid bits and logical order."""

    phys_page_0: int
    phys_page_1: int
    valid_0: bool
    valid_1: bool
    logical_order: int

    def __post_init__(self) -> None:
        if type(self.phys_page_0) is not int or type(self.phys_page_1) is not int:
            raise ValueError("physical page IDs must be integers")
        if type(self.valid_0) is not bool or type(self.valid_1) is not bool:
            raise ValueError("valid_0 and valid_1 must be booleans")
        _require_nonneg_int(self.logical_order, "logical_order")


@dataclass(frozen=True, slots=True)
class PairedGatherValidation:
    """Verification summary for a paired sparse gather descriptor list."""

    ok: bool
    valid_entry_count: int
    physical_bytes_loaded: int
    logical_math_entries: int
    logical_order_preserved: bool
    invalid_page_errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SparseSnapshotKeyContract:
    """Authoritative FIRST / REUSE sparse snapshot key; mutating content/scale invalidates."""

    request_or_prefix_id: str
    seq_generation: int
    page_table_digest: str
    kv_content_generation: int
    scale_generation: int
    selection_order_digest: str
    effective_len: int
    layout: str
    dtype: str
    device_id: int
    slot_id: int
    schema: str = SPARSE_SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SPARSE_SNAPSHOT_SCHEMA:
            raise ValueError(f"unexpected schema {self.schema!r}")
        _require_nonempty(self.request_or_prefix_id, "request_or_prefix_id")
        _require_nonempty(self.page_table_digest, "page_table_digest")
        _require_nonempty(self.selection_order_digest, "selection_order_digest")
        _require_nonempty(self.layout, "layout")
        _require_nonempty(self.dtype, "dtype")
        for name, val in (
            ("seq_generation", self.seq_generation),
            ("kv_content_generation", self.kv_content_generation),
            ("scale_generation", self.scale_generation),
            ("effective_len", self.effective_len),
            ("device_id", self.device_id),
            ("slot_id", self.slot_id),
        ):
            _require_nonneg_int(val, name)

    @property
    def digest(self) -> str:
        raw = (
            f"{self.schema}|{self.request_or_prefix_id}|{self.seq_generation}|"
            f"{self.page_table_digest}|{self.kv_content_generation}|{self.scale_generation}|"
            f"{self.selection_order_digest}|{self.effective_len}|{self.layout}|"
            f"{self.dtype}|{self.device_id}|{self.slot_id}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SparseReuseDecision:
    """Decision gate for enabling FIRST / REUSE sparse snapshots."""

    enabled: bool
    t_first_us: float
    t_reuse_us: float
    t_direct_us: float
    reuse_count: int
    amortized_snapshot_us: float
    direct_total_us: float
    net_saved_us: float
    reason: str

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        _require_nonempty(self.reason, "reason")


@dataclass(frozen=True, slots=True)
class PerLaneStatusSlotRecord:
    """Host-side decoded view of one 32B-aligned per-lane device status slot."""

    lane_id: int
    err_mask: int
    first_error_pos: int
    completed_epoch: int
    valid_flag: bool

    def __post_init__(self) -> None:
        _require_nonneg_int(self.lane_id, "lane_id")
        _require_nonneg_int(self.err_mask, "err_mask")
        _require_nonneg_int(self.first_error_pos, "first_error_pos")
        _require_nonneg_int(self.completed_epoch, "completed_epoch")
        if type(self.valid_flag) is not bool:
            raise ValueError("valid_flag must be a boolean")


@dataclass(frozen=True, slots=True)
class PerLaneStatusReport:
    """Post-replay same-generation per-lane OR reduction report."""

    expected_epoch: int
    allocation_ptr: int
    allocation_gen: int
    lanes_checked: int
    or_err_mask: int
    decoded_flags: tuple[str, ...]
    first_error_lane: int | None
    epoch_mismatch_lanes: tuple[int, ...]
    passed: bool
    reason: str
    schema: str = PER_LANE_STATUS_SCHEMA


@dataclass(frozen=True, slots=True)
class StatefulShadowCommitReport:
    """All-or-nothing batch commit report for stateful shadow write-set operations."""

    region_id: str
    batch_size: int
    or_err_mask: int
    all_slots_valid: bool
    committed: bool
    committed_slots: tuple[int, ...]
    aborted_reason: str = ""


__all__ = (
    "PER_LANE_STATUS_SCHEMA",
    "SPARSE_SNAPSHOT_SCHEMA",
    "TILING_OVERHEAD_SCHEMA",
    "LayerOverheadBudgetReport",
    "OverheadDispatchAccounting",
    "OverheadKind",
    "PairedGatherEntryContract",
    "PairedGatherValidation",
    "PerLaneStatusReport",
    "PerLaneStatusSlotRecord",
    "SparseReuseDecision",
    "SparseSnapshotKeyContract",
    "StatefulShadowCommitReport",
)
