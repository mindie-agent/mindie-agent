# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural equality of exact sector coverage."""

import pytest
from mindie_agent.sim.prediction.runtime.l2_residency import _cov_overlap
from mindie_agent.sim.prediction.runtime.memory_physics import PeriodicSectorRun, SectorCoverage

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(("lo", "hi", "payload"), ((0, 8, 0), (4, 12, 4), (8, 16, 8), (12, 14, 2), (16, 20, 0)))
def test_contiguous_fill_overlap_keeps_scale_and_payload_separate(lo: int, hi: int, payload: int) -> None:
    request = SectorCoverage(((8, 16),), scale_intervals=((0, 8),))
    filling = SectorCoverage(((lo, hi),), scale_intervals=((4, 12),))
    assert _cov_overlap(request, filling) == _cov_overlap(filling, request) == payload + 4


def test_equal_coverage_canonicalizes_payload_and_scale_intervals() -> None:
    fragmented = SectorCoverage(
        intervals=((4, 12), (0, 8), (4, 12), (12, 12)),
        scale_intervals=((24, 28), (20, 24), (20, 28)),
    )
    merged = SectorCoverage(intervals=((0, 12),), scale_intervals=((20, 28),))

    assert fragmented == merged
    assert hash(fragmented) == hash(merged)
    assert fragmented.covered_bytes == merged.covered_bytes == 20
    assert fragmented.measure_bytes() == merged.measure_bytes() == 20
    assert fragmented.overlap_bytes(merged) == 20
    assert fragmented.union(merged) == merged


def test_coverage_measures_periodic_payload_and_explicit_intervals_once() -> None:
    periodic = (PeriodicSectorRun(0, 3, 4, 8, 4),)
    fragmented = SectorCoverage(((10, 14), (4, 10)), periodic, ((0, 4),))
    merged = SectorCoverage(((4, 14),), periodic, ((0, 4),))

    assert fragmented == merged
    assert hash(fragmented) == hash(merged)
    assert fragmented.covered_bytes == merged.measure_bytes() == 22
    assert fragmented.overlap_bytes(merged) == 22
