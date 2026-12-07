# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections import UserDict
from dataclasses import FrozenInstanceError, fields

import pytest
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.engine_periodic import (
    CanonicalState,
    Cursor,
    CycleDetector,
    IntervalDelta,
    PeriodicContractError,
    SettledFrontier,
    StateInterner,
    TemplateRef,
    WindowTile,
    metrics,
    reset_state_caches,
    structural_difference,
    structural_equal,
)

pytestmark = pytest.mark.tier0


@pytest.fixture(autouse=True)
def reset_periodic_caches():
    reset_state_caches()
    yield
    reset_state_caches()


def test_engine_frontier_reuses_static_template() -> None:
    engine = Engine((Resource("cube", 1.0),), backend=Slot.of("python"))
    try:
        engine.submit("compute", {"cube": 4.0}, caps={"cube": 1.0}, placement={"cube": (0,)})
        epoch = engine._memory_epoch()
        normalized = engine._periodic_state(epoch)
        first = SettledFrontier(0, epoch, normalized, (), 1)
        second = SettledFrontier(0, epoch, engine._periodic_state(epoch), (), 1)
        assert first.state_form == second.state_form == "engine"
        left, right = first.canonical_state, second.canonical_state
        assert left is not None and right is not None
        assert left.template is right.template
        assert left.dynamic == right.dynamic
        assert left.retained_bytes > 0
        assert left.version < right.version
        assert first == second
        assert hash(first) == hash(second)
        assert [item.name for item in fields(first)] == [
            "now", "epoch", "normalized_state", "cursors", "sequence",
        ]
        assert metrics()["canonical_frames"] == 2
        assert metrics()["template_hits"] == 1
    finally:
        engine.close()


def test_detector_requires_two_periods_and_returns_bounded_correspondence() -> None:
    detector = CycleDetector()
    amounts = {"cube": 2.0}
    interval = IntervalDelta(
        2.0, {3: (1, 1)}, 2, amounts, {"cube": 1.0}, 1,
        {("scratch", 0): 8.0}, 1, False, allocation_grants=1,
        deliveries_by_counter={"output": 4.0}, hbm_accounting={"write": 8.0},
        clock_steps=(1.0, 1.0),
    )
    amounts["cube"] = 999.0
    state = (["same"],)
    initial = SettledFrontier(0.0, "epoch", state, (Cursor(3, 0, 10, 1, 0, (0,)),), 0)
    assert initial.state_form == "raw"
    assert detector.observe(initial, None, stop_at=10.0) is None
    state[0].append("changed after capture")
    middle = SettledFrontier(2.0, "epoch", (["same"],), (Cursor(3, 0, 10, 2, 1, (0,)),), 2)
    assert detector.observe(middle, interval, stop_at=10.0) is None
    last = SettledFrontier(4.0, "epoch", (["same"],), (Cursor(3, 0, 10, 3, 2, (0,)),), 4)
    skip = detector.observe(last, interval, stop_at=10.0)
    assert skip is not None
    assert skip.cycles == 2
    assert skip.correspondence.run(3).next_issue_after == 5
    assert skip.correspondence.window == (WindowTile(3, 2, 4),)
    assert skip.correspondence.event_sequence_offset == 4
    assert skip.correspondence.tile_offset_by_run == {3: 2}
    total = skip.total_delta()
    assert total.dt == 4.0
    assert total.issued_retired_by_run == {3: (2, 2)}
    assert total.service_by_resource == {"cube": 4.0}
    assert total.busy_by_resource == {"cube": 2.0}
    assert total.deliveries_by_counter == {"output": 8.0}
    assert total.hbm_accounting == {"write": 16.0}
    assert total.per_unit_peaks == {("scratch", 0): 8.0}
    assert detector.stats()["skipped_cycles"] == 2


def test_interner_checks_collisions_and_evicts_generations() -> None:
    interner = StateInterner(limit=2)
    raw = ([True],)
    first = interner.intern(raw, generation="one", fingerprint=7)
    raw[0].append(False)
    assert interner.intern(([True],), generation="one", fingerprint=7) is first
    second = interner.intern(([1],), generation="one", fingerprint=7)
    assert first.template != second.template
    assert interner.stats()["templates"] == 2

    canonical = CanonicalState(first, ({"residue": [1]},))
    owned = SettledFrontier(0.0, "one", canonical, (), 0)
    assert owned.state_form == "canonical"
    assert owned.canonical_state is canonical
    with pytest.raises(FrozenInstanceError):
        owned.now = 1.0
    interner.intern(([True],), generation="two", fingerprint=7)
    assert interner.stats()["evictions"] == 2
    assert interner.stats()["templates"] == 1
    with pytest.raises(PeriodicContractError, match="periodic_canonical_generation_mismatch"):
        SettledFrontier(0.0, "two", canonical, (), 0)


def test_snapshot_keeps_container_types_and_rejects_invalid_evidence() -> None:
    assert structural_equal(UserDict({"a": [1], "b": {2}}), UserDict({"b": {2}, "a": [1]}))
    assert not structural_equal(UserDict({"a": [1]}), {"a": [1]})
    assert not structural_equal(-0.0, 0.0)
    assert structural_difference({"a": [1]}, {"a": [True]}) == "state['a'][0]:type:int!=bool"
    with pytest.raises(PeriodicContractError, match="periodic_state_nan"):
        structural_equal((float("nan"),), ())
    with pytest.raises(PeriodicContractError, match="periodic_template_snapshot_invalid"):
        TemplateRef.from_validated(1, "epoch", 0, ("int", True), "", 1)
    with pytest.raises(PeriodicContractError, match="periodic_duplicate_run_id"):
        cursor = Cursor(3, 0, 4, 1, 0, (0,))
        SettledFrontier(0.0, "epoch", (), (cursor, cursor), 0)
