# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Logical, GM, on-chip and HBM access resolution with explicit cache state.

[Role] Turn an ordered sequence of data-identity accesses into physical path
  work: logical payload, on-chip copy service, staging occupancy, cache fill,
  eviction/writeback and next-level line transactions.
[Invariants] Logical bytes are not HBM bytes. A hit removes only the next-level
  fill for the retained lines; on-chip service, staging occupancy and a declared
  ready delay remain. Bypass never fills or evicts. A written line that cannot
  be retained is materialized in the same access. A dirty line is written back
  at most once, on eviction, invalidation or explicit flush. HBM write work
  always satisfies direct_write + writeback; residency is reported per identity
  and never added to a capacity allocation here. Every non-empty access is held
  by one reservation; zero-byte accesses hold nothing.
[Timeouts & Locks] O(resident identities) per access, no I/O, threads or locks.
[Side-Effect Policy] Mutates only the CacheState owned by the caller. Program
  submission uses the caller's Engine and transient staging allocations only;
  retained residency is reported, never reserved here.
"""
from __future__ import annotations as annotations

from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace

from mindie_agent.sim.schema.common import ModelingError as ModelingError

from ..cache_path.geometry import (
    CacheAccessGeometry,
    TransactionSummary,
)
from ..cache_path.geometry import (
    Span as Span,
)
from ..cache_path.geometry import (
    byte_spans_of_line_spans as byte_spans_of_line_spans,
)
from ..cache_path.geometry import (
    drop_last_spans as drop_last_spans,
)
from ..cache_path.geometry import (
    full_line_spans as full_line_spans,
)
from ..cache_path.geometry import (
    intersect_spans as intersect_spans,
)
from ..cache_path.geometry import (
    lines_of_byte_spans as lines_of_byte_spans,
)
from ..cache_path.geometry import (
    normalize_spans as normalize_spans,
)
from ..cache_path.geometry import (
    range_count as range_count,
)
from ..cache_path.geometry import (
    subtract_spans as subtract_spans,
)
from ..cache_path.geometry import (
    take_first_spans as take_first_spans,
)
from ..cache_path.geometry import (
    union_spans as union_spans,
)
from ..engine import Allocation as Allocation
from ..engine import Engine as Engine
from ..engine import Event as Event
from ..program.stages import KernelProgram as KernelProgram
from ..program.stages import Stage as Stage
from ..runtime.credit_transfer import FiniteTransfer as FiniteTransfer
from .contracts import (
    A5_LINE_BYTES,
    A5_TRANSFER_BYTES,
    CacheAccessReservation,
    CacheAccessResult,
    CacheGeometry,
    CachePolicy,
    CheckpointReplay,
    LinearVerification,
    ReplayCheckpoint,
    SpeculativeSlot,
    SpeculativeSlotRef,
    SpeculativeTreeCommit,
    SpeculativeTreeCommitResult,
    SpeculativeTreeScope,
)
from .contracts import (
    CacheAccessJournal as CacheAccessJournal,
)
from .contracts import (
    _align_up as _align_up,
)
from .contracts import (
    _byte_spans_of_lines as _byte_spans_of_lines,
)
from .contracts import _Resident as _Resident
from .programs import (
    AccessSummary,
    CacheAccessProgram,
    CacheStage,
    CacheTransfer,
    cache_work_stages,
)
from .residency import CacheState, CacheWriteback, commit_speculative_tree

__all__ = [
    "A5_LINE_BYTES", "A5_TRANSFER_BYTES", "AccessSummary",
    "CacheAccessGeometry", "CacheAccessProgram", "CacheAccessReservation",
    "CacheAccessResult", "CacheGeometry", "CachePolicy", "CacheStage",
    "CacheState", "CacheTransfer", "cache_work_stages",
    "CacheWriteback", "CheckpointReplay", "LinearVerification", "ReplayCheckpoint",
    "SpeculativeSlot", "SpeculativeSlotRef", "SpeculativeTreeCommit", "SpeculativeTreeCommitResult",
    "SpeculativeTreeScope", "TransactionSummary", "commit_speculative_tree",
]
