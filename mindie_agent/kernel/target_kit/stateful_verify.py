# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Generic stateful recurrence/cache verification: 64-bit slots, sentinels, and speculative rollback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mindie_agent.contracts.kernel import UINT64_MAX, Verdict
from mindie_agent.kernel.evaluate import StateSnapshot, evaluate_state


@dataclass(frozen=True, slots=True)
class SlotBoundaryCheck:
    slot: int
    byte_offset: int
    last_byte_exclusive: int
    crosses_int32_bytes: bool
    crosses_int32_elements: bool
    in_bounds: bool


def verify_slot_addressing_64bit(
    slots: Sequence[int],
    *,
    stride_bytes: int,
    payload_bytes: int,
    allocation_bytes: int,
    element_bytes: int = 2,
    base_offset: int = 0,
) -> tuple[SlotBoundaryCheck, ...]:
    """Check widened 64-bit byte/element ranges to expose signed-32 wrap and narrow store bugs."""
    if any(type(v) is not int or v < 0 for v in (stride_bytes, payload_bytes, allocation_bytes, element_bytes, base_offset)):
        raise ValueError("non-negative integer geometry required")
    if payload_bytes == 0 or element_bytes == 0:
        raise ValueError("positive payload_bytes and element_bytes required")
    results: list[SlotBoundaryCheck] = []
    int32_limit = 1 << 31
    for slot in slots:
        if type(slot) is not int or slot < 0:
            raise ValueError(f"invalid slot index {slot!r}")
        start = base_offset + slot * stride_bytes
        end = start + payload_bytes
        in_bounds = end <= allocation_bytes and end <= UINT64_MAX
        results.append(SlotBoundaryCheck(
            slot=slot,
            byte_offset=start,
            last_byte_exclusive=end,
            crosses_int32_bytes=end > int32_limit,
            crosses_int32_elements=(end // element_bytes) > int32_limit,
            in_bounds=in_bounds,
        ))
    return tuple(results)


@dataclass(frozen=True, slots=True)
class SpeculativeStepCase:
    """One forked speculative acceptance/rollback branch against identical initial snapshot."""

    accepted_drafts: int
    before: StateSnapshot
    expected_after: StateSnapshot
    observed_after: StateSnapshot
    expected_next_output: bytes
    observed_next_output: bytes


@dataclass(frozen=True, slots=True)
class StatefulParityReport:
    verdict: Verdict
    outcomes_checked: int
    failed_outcomes: tuple[int, ...]
    next_output_mismatches: tuple[int, ...]


def verify_speculative_state_outcomes(cases: Sequence[SpeculativeStepCase]) -> StatefulParityReport:
    """Verify state parity, untouched foreign sentinels, and next-step output across all accept outcomes."""
    if not cases:
        raise ValueError("at least one speculative outcome case is required")
    failed: list[int] = []
    output_bad: list[int] = []
    for case in cases:
        if type(case.accepted_drafts) is not int or case.accepted_drafts < 0:
            raise ValueError("accepted_drafts must be a non-negative integer")
        state_verdict = evaluate_state(case.before, case.expected_after, case.observed_after)
        if state_verdict is not Verdict.PASS:
            failed.append(case.accepted_drafts)
        if case.observed_next_output != case.expected_next_output:
            output_bad.append(case.accepted_drafts)
    ok = not failed and not output_bad
    return StatefulParityReport(
        verdict=Verdict.PASS if ok else Verdict.FAIL,
        outcomes_checked=len(cases),
        failed_outcomes=tuple(failed),
        next_output_mismatches=tuple(output_bad),
    )
