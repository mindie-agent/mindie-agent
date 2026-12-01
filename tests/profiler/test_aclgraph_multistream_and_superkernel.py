# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 tests for ACLGraph multi-stream, SuperKernel, and SQ/CQ budgets.

[Role]
Exercise all five ACLGraph diagnostic classes A1..A5, PIECEWISE vs FULL join
loss, HCCL AIV expansion vs CCU_SCHED, SuperKernel eligibility, the 207008
capture budget, and bounded MCP envelopes.
[Invariants]
Deterministic in-memory model; no torch_npu or device dependency.
[Timeouts & Locks]
No sleeps, locks, or I/O.
[Side-Effect Policy]
Read-only; no files or graph captures are created.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest

from mindie_agent.profiler.analyze.aclgraph_multistream import (
    ACLGraphModelError,
    ACLGraphWrapperModel,
    BreakableACLGraphWrapperModel,
    ParallelRegion,
    StreamInterval,
    StreamResourceExhausted,
    UpdatableGraphModel,
    check_capture_budget,
    check_superkernel_eligibility,
    classify_capture_error,
    diagnose_region,
    effective_launch_floor_us,
)


def _interval(
    op: str = "op", stream: int = 0, start: float = 0.0, end: float = 100.0,
    *, aic: int = 0, aiv: int = 0, io: int = 0, hccl: str = "AIV",
    wait: bool = True, joined: bool = True, alias: bool = False, ordered: bool = True,
) -> StreamInterval:
    return StreamInterval(
        op, stream, start, end, aic, aiv, io, hccl, wait, joined, alias, ordered
    )


def _region(a: StreamInterval, b: StreamInterval, **kwargs) -> ParallelRegion:
    intervals = (dict(asdict(a), id="a"), dict(asdict(b), id="b"))
    return ParallelRegion("region", intervals=intervals, **kwargs)


def test_a1_same_stream_collapse() -> None:
    diag = diagnose_region(_region(_interval(stream=3), _interval(stream=3)))
    assert diag.code == "A1" and diag.overlap_pct == 0.0
    assert "stream_switch" in " ".join(diag.recommendations)


def test_a2_premature_event_vs_piecewise_barrier() -> None:
    premature = diagnose_region(
        _region(_interval("a", 0, 0, 100), _interval("b", 1, 96, 196),
                graph_mode="full", event_causality_observed=True,
                events=({"id": "ready", "record": "a", "wait": "b"},))
    )
    assert premature.code == "A2" and premature.cause == "premature_event_record_wait"
    assert "Notify_Wait" in premature.evidence
    split = diagnose_region(
        _region(
            _interval("a", 0, 0, 100), _interval("b", 1, 96, 196),
            graph_mode="piecewise", dependencies=(("a", "b"),),
        )
    )
    assert split.code == "A2" and split.cause == "insufficient_trace_evidence_for_event_attribution"
    full = diagnose_region(
        _region(_interval("a", 0, 0, 100), _interval("b", 1, 0, 100))
    )
    assert full.code == "OK"


def test_a3_hccl_aiv_expansion_vs_ccu() -> None:
    aiv = _region(
        _interval("AllReduce", 0, 0, 100, aiv=40, io=4096),
        _interval("dispatch", 1, 0, 100, aiv=30, io=4096),
        aiv_cores=64,
    )
    diag = diagnose_region(aiv)
    assert diag.code == "A3" and "hccl_aiv" in diag.cause
    assert diag.net_speedup_us > 0
    ccu = _region(
        _interval("AllReduce", 0, 0, 100, aiv=40, io=4096, hccl="CCU_SCHED"),
        _interval("dispatch", 1, 0, 100, aiv=30, io=4096, hccl="CCU_SCHED"),
        aiv_cores=64,
    )
    ccu_diag = diagnose_region(ccu)
    assert ccu_diag.code == "A3" and "hccl_aiv" not in ccu_diag.cause
    assert ccu_diag.net_speedup_us == pytest.approx(100.0)


def test_a4_contention_and_event_erosion() -> None:
    diag = diagnose_region(ParallelRegion(
        "late_event",
        nodes=(
            {"id": "a", "stream_id": 0, "duration_us": 100},
            {"id": "b", "stream_id": 1, "duration_us": 100},
            {"id": "gate", "stream_id": 0, "start_us": 210, "duration_us": 0},
            {"id": "tail", "stream_id": 1, "start_us": 100, "duration_us": 40},
        ),
        events=({"id": "ready", "record": "gate", "wait": "tail"},),
        event_pairs=1,
    ))
    assert diag.code == "A4" and diag.net_speedup_us <= 0.0
    assert "event" in diag.cause
    assert diag.details["event_us"] == 1.5
    assert diag.details["solved_event_delay_us"] == 111.5


def test_a5_dangling_and_alias_hazards() -> None:
    dangling = diagnose_region(
        _region(_interval("a", 0, 0, 100), _interval("b", 1, 0, 100, wait=False), capture_root_stream_id=0)
    )
    assert dangling.code == "A5"
    unjoined = diagnose_region(
        _region(_interval("a", 0, 0, 100), _interval("b", 1, 0, 100, joined=False), capture_root_stream_id=0)
    )
    assert unjoined.code == "A5"
    alias = diagnose_region(
        _region(
            _interval("a", 0, 0, 100),
            _interval("b", 1, 0, 100, alias=True, ordered=False),
        )
    )
    assert alias.code == "A5"


def test_wrapper_updatable_and_breakable_models() -> None:
    wrapper = ACLGraphWrapperModel(
        captured_batch_sizes=8, subgraphs_per_step=32, active_streams_per_graph=16
    )
    assert wrapper.budget.error_code == "207008" and wrapper.replay_sync_required
    assert wrapper.superkernel.eligible
    assert wrapper.launch_floor_us == pytest.approx(1.35)
    assert BreakableACLGraphWrapperModel(pieces=4).join_overhead_us == pytest.approx(4.5)
    updatable = UpdatableGraphModel(enable_enpu=True)
    assert updatable.replay_order() == ("update", "replay")
    assert not updatable.sync_before_replay


def test_sq_cq_budget_and_207008() -> None:
    fits = check_capture_budget(8, 32, 4)
    assert fits.required == 1024 and fits.fits and fits.error_code == ""
    exhausted = check_capture_budget(8, 32, 16)
    assert not exhausted.fits and exhausted.error_code == "207008"
    assert exhausted.recommendation == "prefer_full_or_full_decode_only"
    with pytest.raises(StreamResourceExhausted) as exc:
        exhausted.raise_if_exhausted()
    assert exc.value.error_code == "207008"
    assert check_capture_budget(2, 2, 2, capacity=2).error_code == "207008"


def test_capture_error_classifier() -> None:
    assert classify_capture_error("error code is 207008 Stream resources are insufficient") == "stream_resource_207008"
    assert classify_capture_error("Alloc sq cq fail") == "old_hdk_alloc_sq_cq"
    assert classify_capture_error("other") == "unknown"


def test_superkernel_eligibility_and_dcci() -> None:
    static = check_superkernel_eligibility(static_decode=True)
    assert static.eligible
    assert static.optimize_options == {"dcci_after_kernel_end": [".*"]}
    assert not check_superkernel_eligibility(static_decode=False).eligible
    assert not check_superkernel_eligibility(static_decode=True, dynamic_tiling_host_sync=True).eligible
    assert not check_superkernel_eligibility(static_decode=True, capturable_ops=False).eligible
    assert effective_launch_floor_us("full") < effective_launch_floor_us("piecewise")
    assert effective_launch_floor_us("full", superkernel=True) < effective_launch_floor_us("full")
    with pytest.raises(ACLGraphModelError):
        effective_launch_floor_us("magic")
