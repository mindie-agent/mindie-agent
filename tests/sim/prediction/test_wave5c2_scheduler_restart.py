# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Restart checks using the production scheduler, conductor and finite pipeline."""

from dataclasses import replace

import pytest
from mindie_agent.sim import parse_case
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.engine import Allocation, Engine, Resource
from mindie_agent.sim.prediction.program.pipeline import PipelinePhase, PipelineTemplate
from mindie_agent.sim.prediction.runtime.stage import Stage
from mindie_agent.sim.prediction.scheduler import Scheduler
from mindie_agent.sim.prediction.scheduling import (
    FragmentConductor,
    FragmentContractError,
    ProgramFragment,
    RestartBindings,
    RestartCheckpoint,
    RestartEvent,
    RestartFragment,
    RestartRun,
    RestartSeed,
    RestartTemplate,
)
from mindie_agent.sim.schema.operators import AllocationEffect, StateEffect, WorkItem, WorkSet
from mindie_agent.sim.schema.subgraphs import EventPortSpec, PortSet
from tests.sim.hub._fixtures import compose_hub_case

pytestmark = pytest.mark.tier0


def _seed(finish, *, requests=False):
    def initialize(rng):
        engine = Engine(
            [Resource("dma", 1, "bytes", policy="fifo"), Resource("read", 1), Resource("write", 1)],
            pools={"scratch": 2, "hbm": 128}, trace_limit=128, backend=Slot.of("python"),
        )
        memory = scheduler = None
        if requests:
            case = parse_case(compose_hub_case(
                "qwen3-32b", "Ascend950DT_9582", tp=1, layers=1,
                prompt_tokens=3, output_tokens=3, concurrency=2,
            ))
            reqs = list(case.workload.requests)
            ranks = rng.sample(range(len(reqs)), len(reqs))
            tie_order = {req.request_id: rank for req, rank in zip(reqs, ranks, strict=True)}
            memory = Memory(case)
            scheduler = Scheduler(case, reqs, memory, order=lambda state: (
                not state.started, state.request.arrival_ms, tie_order[state.request.request_id],
            ))
        conductor = FragmentConductor(engine, state={"kv": 0}, memory=memory, detail=True)
        ready = engine.submit("entry")
        dma = ProgramFragment(
            "dma-copy",
            work=WorkSet((WorkItem("dma", finish, "bytes"),)),
            allocations=(
                AllocationEffect.acquire("bounce", "hbm", 128, lifetime="program"),
                AllocationEffect.release("bounce", "hbm", 128, lifetime="program"),
            ),
            ports=PortSet(event_out=(EventPortSpec("dma-complete", "out", "complete"),)),
            state_effects=(
                StateEffect("kv", "read", Slot.of(0)),
                StateEffect("kv", "write", Slot.of(1)),
                StateEffect("kv", "commit", Slot.of(1)),
            ),
        )
        slot = Allocation("tile-buffer", "scratch", 1)
        tile = (
            Stage("read", {"read": 1.0}, previous_lags=(("write", 2),), acquire=(slot,)),
            Stage("write", {"write": 2.0}, after=("read",), free=(slot,)),
        )
        template = PipelineTemplate(
            0, 2, (PipelinePhase("steady", tile, 6),),
            bindings=({"name": slot.name, "scope": "slot"},),
        )
        return RestartBindings(
            conductor, scheduler, fragments=(RestartFragment("copy", dma),),
            templates=(RestartTemplate("lagged", template),), events=(RestartEvent("entry", ready),),
        )

    return RestartSeed(f"dma-{finish}-requests-{requests}", 113, initialize)


def _checkpoint(run):
    return RestartCheckpoint.from_json(run.checkpoint().to_json())


def test_restart_preserves_suffix_after_short_first_window():
    seed = _seed(20, requests=True)
    continuous = RestartRun(seed)
    continuous.execute(["submit", "dma", "copy", ["entry"]])
    continuous.execute(["boundary", "grant", "dma", "grant", "bounce"])
    continuous.execute(["boundary", "release", "dma", "release", "bounce"])
    continuous.execute(["template", "tiles", "lagged", "entry", False])
    plan = continuous.execute(["schedule", 0, False])
    request = plan.requests[0].request_id
    assert continuous.execute(["hold", request, "dma-reader", "dma"]) is True
    assert isinstance(continuous.execute(["draw", 1000]), int)
    continuous.execute(["advance", 1, ["tiles"], False, None])
    checkpoint = _checkpoint(continuous)
    restarted = RestartRun.restore(seed, checkpoint)

    def finish(run):
        engine = run.bindings.conductor.engine
        scheduler = run.bindings.scheduler
        assert scheduler.memory.pending_async_consumers(0, request) == ("dma-reader",)
        assert scheduler.memory.granted[0][0] == 128
        assert not run.event("dma").done
        assert run.event("grant").time == 0
        task_start = len(engine.trace)
        alloc_start = len(engine.allocation_trace)
        run.execute(["commit", 1, {request: 1}])
        advance = run.execute(["advance", None, ["dma", "release", "tiles"], False, None])
        assert run.execute(["release", request, "dma-reader"]) is True
        assert scheduler.memory.granted[0][0] == 0
        next_plan = run.execute(["schedule", 20, False])
        draw = run.execute(["draw", 1000])
        run.execute(["commit", 21])
        allocs = list(engine.allocation_trace)[alloc_start:]
        assert any(
            before["time"] == after["time"]
            and before["action"] == "release" and after["action"] == "acquire"
            and before["name"] == after["name"]
            for before, after in zip(allocs, allocs[1:], strict=False)
        )
        return (
            tuple((event.sequence, event.name, event.time) for event in advance),
            list(engine.trace)[task_start:], allocs, next_plan, draw,
            scheduler.restart_state(), run.bindings.conductor.summary(), run.checkpoint(),
        )

    assert finish(restarted) == finish(continuous)


@pytest.mark.parametrize("finish", [20, 23])
def test_restart_distinguishes_in_flight_dma_completion(finish):
    seed = _seed(finish)
    continuous = RestartRun(seed)
    continuous.execute(["submit", "dma", "copy", ["entry"]])
    continuous.execute(["advance", 7, ["dma"], False, None])
    restarted = RestartRun.restore(seed, _checkpoint(continuous))
    assert not restarted.event("dma").done
    assert restarted.bindings.conductor.engine.now == 7
    for run in (continuous, restarted):
        run.execute(["advance", None, ["dma"], False, None])
        assert run.event("dma").time == finish
        assert run.bindings.conductor.state.committed_version("kv") == Slot.of(1)
        assert run.bindings.conductor.state.committed_version("missing") == EMPTY_SLOT
    assert restarted.checkpoint() == continuous.checkpoint()


def test_restart_rejects_lossy_state_even_when_the_journal_is_resealed():
    seed = _seed(23)
    run = RestartRun(seed)
    run.execute(["submit", "dma", "copy", ["entry"]])
    run.execute(["advance", 7, ["dma"], False, None])
    checkpoint = _checkpoint(run)
    with pytest.raises(FragmentContractError, match="checksum_mismatch"):
        RestartRun.restore(seed, replace(checkpoint, journal=checkpoint.journal[:-1]))
    lossy = RestartCheckpoint.seal(
        checkpoint.seed_id, checkpoint.random_seed, checkpoint.random_state, checkpoint.initial, checkpoint.frontier,
        checkpoint.journal[:-1],
    )
    with pytest.raises(FragmentContractError, match="frontier_mismatch"):
        RestartRun.restore(seed, lossy)
