# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Commit conservation and checkpoint replay controls from Wave 5C2 §6.3."""

from dataclasses import replace

import pytest
from mindie_agent.sim.prediction.cache_execution import CacheExecution
from mindie_agent.sim.prediction.cache_path import (
    CacheAccessGeometry,
    CheckpointReplay,
    LinearVerification,
    ReplayCheckpoint,
    SpeculativeSlot,
    SpeculativeSlotRef,
    SpeculativeTreeCommit,
    SpeculativeTreeScope,
)
from mindie_agent.sim.schema.common import ModelingError

_SCOPE = SpeculativeTreeScope(0, 0, 0)
_ROOT_A = SpeculativeSlot(_SCOPE, SpeculativeSlotRef(10, 1, 7))
_ROOT_B = SpeculativeSlot(_SCOPE, SpeculativeSlotRef(11, 1, 7))
_CHILD = SpeculativeSlot(_SCOPE, SpeculativeSlotRef(12, 1, 8), _ROOT_B.ref)
_OTHER_REQUEST = SpeculativeSlot(SpeculativeTreeScope(99, 0, 0), SpeculativeSlotRef(53, 4, 7))
_OTHER_PLANE = SpeculativeSlot(SpeculativeTreeScope(0, 2, 0), SpeculativeSlotRef(54, 5, 7))
_SLOT55 = SpeculativeSlot(SpeculativeTreeScope(99, 2, 0), SpeculativeSlotRef(55, 6, 7))
_OTHER_TREE = SpeculativeSlot(SpeculativeTreeScope(0, 0, 8), SpeculativeSlotRef(56, 7, 7))
_FOREST = (_ROOT_A, _OTHER_REQUEST, _SLOT55, _ROOT_B, _OTHER_TREE, _CHILD, _OTHER_PLANE)


def test_active_commit_preserves_anchor_path_and_foreign_slots() -> None:
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (_ROOT_B.ref, _CHILD.ref), (_ROOT_A.ref,))
    result = CacheExecution.commit_speculative_tree(_FOREST, commit)

    assert result.gather_indices == (1, 2)
    assert result.selected == (_ROOT_B, _CHILD)
    assert result.retired == (_ROOT_A,)
    assert result.live == (_OTHER_REQUEST, _SLOT55, _ROOT_B, _OTHER_TREE, _CHILD, _OTHER_PLANE)
    assert all(slot is original for slot, original in zip(result.live, _FOREST[1:], strict=True))


def test_empty_active_commit_is_rejected() -> None:
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (), (_ROOT_A.ref, _ROOT_B.ref, _CHILD.ref))
    with pytest.raises(ModelingError, match="empty_active_commit_rejected"):
        CacheExecution.commit_speculative_tree(_FOREST, commit)


def test_explicit_retirement_retires_only_the_scoped_tree() -> None:
    commit = SpeculativeTreeCommit(_SCOPE, "retireTree", ())
    result = CacheExecution.commit_speculative_tree(_FOREST, commit)
    assert result.selected == result.gather_indices == ()
    assert result.retired == (_ROOT_A, _ROOT_B, _CHILD)
    foreign = (_OTHER_REQUEST, _SLOT55, _OTHER_TREE, _OTHER_PLANE)
    assert result.live == foreign
    assert all(slot is original for slot, original in zip(result.live, foreign, strict=True))
    with pytest.raises(ModelingError, match="retire_tree_requires_empty_path"):
        CacheExecution.commit_speculative_tree(_FOREST, replace(commit, path=(_ROOT_B.ref,)))


@pytest.mark.parametrize("rest", [
    (_SLOT55.ref,), (_ROOT_A.ref, _OTHER_TREE.ref), (), (_ROOT_B.ref,),
])
def test_rest_must_be_the_exact_scoped_complement(rest: tuple[SpeculativeSlotRef, ...]) -> None:
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (_ROOT_B.ref, _CHILD.ref), rest)
    with pytest.raises(ModelingError, match="rest_not_scoped_complement"):
        CacheExecution.commit_speculative_tree(_FOREST, commit)


@pytest.mark.parametrize("parent", [
    _ROOT_A.ref, replace(_ROOT_B.ref, incarnation=0), replace(_ROOT_B.ref, version=6),
])
def test_parent_resolution_uses_slot_incarnation_and_version(parent: SpeculativeSlotRef) -> None:
    child = replace(_CHILD, parent=parent)
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (_ROOT_B.ref, child.ref))
    with pytest.raises(ModelingError, match="parent_mismatch"):
        CacheExecution.commit_speculative_tree((_ROOT_A, _ROOT_B, child), commit)


@pytest.mark.parametrize("path, error", [
    ((_ROOT_A.ref, _CHILD.ref), "parent_mismatch"),
    ((_CHILD.ref,), "parent_mismatch"),
    ((_ROOT_B.ref, _ROOT_B.ref), "path_duplicate"),
    ((_ROOT_B.ref, _OTHER_TREE.ref), "slot_not_live_in_scope"),
    ((_ROOT_B.ref, replace(_CHILD.ref, incarnation=0)), "slot_not_live_in_scope"),
])
def test_invalid_selected_paths(path: tuple[SpeculativeSlotRef, ...], error: str) -> None:
    with pytest.raises(ModelingError, match=error):
        CacheExecution.commit_speculative_tree(_FOREST, SpeculativeTreeCommit(_SCOPE, "activeCommit", path))


def test_live_slot_ids_are_globally_unique_across_scopes() -> None:
    duplicate = replace(_OTHER_TREE, ref=replace(_ROOT_B.ref, incarnation=2))
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (_ROOT_B.ref,))
    with pytest.raises(ModelingError, match="live_slot_id_not_unique"):
        CacheExecution.commit_speculative_tree((*_FOREST, duplicate), commit)


def test_branch_gather_uses_physical_order_within_the_scope() -> None:
    refs = tuple(SpeculativeSlotRef(i, 1, i) for i in range(5))
    anchor, a, b, a1, b1 = (
        SpeculativeSlot(_SCOPE, ref, parent)
        for ref, parent in zip(refs, (None, refs[0], refs[0], refs[1], refs[2]), strict=True)
    )
    live = (anchor, _OTHER_TREE, a, b, _SLOT55, a1, b1)
    commit = SpeculativeTreeCommit(_SCOPE, "activeCommit", (anchor.ref, b.ref, b1.ref))
    result = CacheExecution.commit_speculative_tree(live, commit)
    assert result.gather_indices == (0, 2, 4)
    assert result.selected == (anchor, b, b1)
    assert result.retired == (a, a1)
    assert result.live == (anchor, _OTHER_TREE, b, _SLOT55, b1)
    with pytest.raises(ModelingError, match="parent_mismatch"):
        CacheExecution.commit_speculative_tree(live, replace(commit, path=refs[:3]))


@pytest.mark.parametrize("proposals, accepted, expected", [
    pytest.param(3, 1, (3, 4, 1, 2), id="spec3_acc2"),
    pytest.param(7, 3, (7, 8, 3, 4), id="spec7_acc4"),
])
def test_linear_width_and_advance(proposals: int, accepted: int, expected: tuple[int, ...]) -> None:
    row = LinearVerification(proposals, accepted, anchor_position=24)
    assert (row.proposals, row.width, row.accepted_proposals, row.advance) == expected
    assert row.next_anchor_position == 24 + row.advance
    assert replace(row, eos=True).next_anchor_position is None
    inactive = LinearVerification(0, 0, active=False)
    assert (inactive.width, inactive.advance, inactive.next_anchor_position) == (0, 0, None)
    with pytest.raises(ModelingError, match="acceptance_out_of_bounds"):
        replace(row, accepted_proposals=proposals + 1)


def test_checkpoint_replay_bytes_and_order() -> None:
    state = CacheAccessGeometry(offset_bytes=64, rows=2, row_bytes=30, stride_bytes=32, page_bytes=256)
    convolution = CacheAccessGeometry(offset_bytes=128, row_bytes=32, page_bytes=256)
    checkpoint = ReplayCheckpoint(9, "bf16", state, convolution)
    gdn = CheckpointReplay("gdn", checkpoint, 27, 2, 3, 5, 4, 2)
    kda = CheckpointReplay("kda", checkpoint, 27, 2, 3, 5, 8, 4)

    assert (gdn.record_index, kda.record_index) == (9, 27)
    assert gdn.record_bytes == 4 * 2 * (5 + 3 + 1)
    assert (gdn.write_bytes, gdn.replay_bytes, tuple(gdn.replay_order)) == (288, 144, (0, 1))
    assert kda.record_bytes == 2 * (4 * 5 + 2 * 3 * 2)
    assert (kda.write_bytes, kda.replay_bytes, tuple(kda.replay_order)) == (512, 256, (3, 2, 1, 0))
    assert replace(kda, activation_bytes=4).record_bytes == 2 * (4 * 5 + 2 * 3 * 4)
    assert kda.checkpoint is checkpoint and gdn.checkpoint is checkpoint
    assert checkpoint.state_dtype == "bf16"
    assert checkpoint.state is state and checkpoint.convolution is convolution
    # An order-sensitive recurrence distinguishes the numerical replay order.
    total = 0
    for i in kda.replay_order:
        total = total * 10 + i + 1
    assert total == 4321

    rejected = replace(kda, accepted_tokens=0)
    assert (rejected.write_bytes, rejected.replay_bytes, tuple(rejected.replay_order)) == (512, 0, ())
    with pytest.raises(ModelingError, match="acceptance_out_of_bounds"):
        replace(kda, accepted_tokens=9)


def test_checkpoint_requires_valid_geometry_within_the_shared_page() -> None:
    crossing = CacheAccessGeometry(offset_bytes=240, row_bytes=32, page_bytes=256)
    with pytest.raises(ModelingError, match="checkpoint_outside_page"):
        ReplayCheckpoint(9, "bf16", crossing)

    with pytest.raises(ModelingError, match="checkpoint_invalid"):
        ReplayCheckpoint(9, "bf16", 32)
