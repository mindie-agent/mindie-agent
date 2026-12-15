# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-die KV offload accounting and completion for Wave 5C2."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TypedDict, cast

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import HOST_DRAM, SSD_NVME, DTypeCode, StoragePoolId
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import MemoryAccessDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.api import ExecutionBindings, run_cohort, select_execution_programs
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.offload.policy import (
    OffloadPolicy,
    _submit_tier_transfer,
    offload_resources,
)
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.scheduler import Scheduler
from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.runtime_contracts import Case, RuntimeOffloadSpec
from tests.sim.hub._fixtures import compose_hub_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def tp2_case() -> Case:
    return compose_hub_case("qwen3-8b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 32, "output_tokens": 2, "concurrency": 1,
        "tp": 2, "num_devices": 2,
    })


class _TraceEvent(TypedDict):
    task: str
    end_ms: float
    serviced: dict[str, float]


def _lower_kv_iteration(plan, model, runtime, _machine, **_kwargs) -> LogicalIterationWork:
    layer = model.layer_plans[0]
    kv_heads_local = max(1, layer.num_kv_heads // max(1, runtime.parallel.tp))
    row_bytes = kv_heads_local * layer.head_dim * 2 * int(dtype_bytes(model.activation_dtype))
    is_prefill = any(v.phase == "prefill" for v in plan.requests)
    tokens = sum(v.q_len for v in plan.requests)
    ctx_tokens = sum(v.context for v in plan.requests)
    reqs = tuple(v.request_id for v in plan.requests)
    tensor = TensorSpec("kv", (max(tokens, 1),), DTypeCode.BF16, max(tokens, 1) * 2)
    if is_prefill:
        kv_bytes = float(tokens * row_bytes)
        nodes: tuple[LogicalOpNode, ...] = (LogicalOpNode(
            op_id="s0.l0.kv_store", semantic_kind="cache_store", layer_idx=0, role="prefill",
            logical_inputs=(tensor,), logical_outputs=(tensor,), data_deps=(), control_deps=(),
            quant_role="none", stage=0, requests=reqs,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(hbm_write_bytes=kv_bytes))),
                memory=OpMemoryContract(memory_accesses=(MemoryAccessDeclaration("kv", "write", kv_bytes, residency=Slot.of("cache")),)),
            ),
        ),)
    else:
        read_bytes = float(ctx_tokens * row_bytes)
        write_bytes = float(tokens * row_bytes)
        nodes = (
            LogicalOpNode(
                op_id="s0.l0.attn", semantic_kind="cache_store", layer_idx=0, role="decode",
                logical_inputs=(tensor,), logical_outputs=(tensor,), data_deps=(), control_deps=(),
                quant_role="none", stage=0, requests=reqs,
                execution=OpExecutionContract(
                    lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(hbm_read_bytes=read_bytes))),
                    memory=OpMemoryContract(memory_accesses=(MemoryAccessDeclaration("kv", "read", read_bytes, residency=Slot.of("cache")),)),
                ),
            ),
            LogicalOpNode(
                op_id="s0.l0.kv_store", semantic_kind="cache_store", layer_idx=0, role="decode",
                logical_inputs=(tensor,), logical_outputs=(tensor,), data_deps=("s0.l0.attn",), control_deps=(),
                quant_role="none", stage=0, requests=reqs,
                execution=OpExecutionContract(
                    lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(hbm_write_bytes=write_bytes))),
                    memory=OpMemoryContract(memory_accesses=(MemoryAccessDeclaration("kv", "write", write_bytes, residency=Slot.of("cache")),)),
                ),
            ),
        )
    return LogicalIterationWork(
        nodes, plan, 1, tokens, tokens, EMPTY_SLOT, "prefill" if is_prefill else "decode", "clean_sheet",
    )


@pytest.mark.parametrize("tier", ("ddr", "ssd"))
def test_service_bills_each_tp_die_on_every_kv_offload_hop(tp2_case: Case, tier: str) -> None:
    offload_spec = RuntimeOffloadSpec(
        kvc_ddr_ratio=1.0 if tier == "ddr" else 0.0,
        kvc_ssd_ratio=1.0 if tier == "ssd" else 0.0,
        ssd_bw_gbps=Slot.of(8.0) if tier == "ssd" else EMPTY_SLOT,
    )
    runtime = replace(
        tp2_case.runtime,
        execution_overrides=replace(tp2_case.runtime.execution_overrides, offload=Slot.of(offload_spec)),
    )
    case = replace(tp2_case, runtime=runtime)
    memory = Memory(case)
    schedulers = [Scheduler(case, case.workload.requests, memory, replica=0)]
    programs = LeafReplayPrograms(select_execution_programs(case.runtime.kernels), case)
    bindings = ExecutionBindings.create(case, programs)
    cost = CostModel(case, hardware=bindings.hardware, primitive_table=bindings.primitive_table)
    execution = DeclaredGraphReplay(
        case, cost, ledger=cost.ledger, trace_limit=2048,
        include_serving_io=True, include_submission=False,
        memory_policy=memory.policy, memory=memory, bindings=bindings,
    )
    execution._compact_step = False
    execution.engine._compact_step = False
    run = run_cohort(case, execution, schedulers, memory, _lower_kv_iteration, admit_iteration=None)
    assert run["stop_reason"] == "drained"
    events = cast(Sequence[_TraceEvent], execution.engine.trace)

    for stem, device_direction, ssd_direction in (
        (f"r0:i0:s0.l0:kv_writeback_{tier}", "d2h", "h2d"),
        (f"r0:i1:s0.l0:kv_offload_{tier}:v1", "h2d", "d2h"),
    ):
        copies = {row["task"]: row for row in events if row["task"].startswith(stem)}
        assert len(copies) == sum(row["task"].startswith(stem) for row in events)
        hops = [(device_direction, f"offload_ddr_{device_direction}@r0:s0")]
        if tier == "ssd":
            hops.append((ssd_direction, "offload_ssd@r0:s0"))
        for direction, endpoint in hops:
            rc = f"host_rc:n0:rc0:{direction}"
            rc_bytes = []
            for rank in (0, 1):
                host_solo = f"host_solo:{direction}:d{rank}"
                serviced, = (
                    row["serviced"] for row in copies.values() if host_solo in row["serviced"]
                )
                endpoint_row = f"{endpoint}:d{rank}" if direction == device_direction else endpoint
                assert serviced[host_solo] == pytest.approx(65_536)
                assert serviced[endpoint_row] == pytest.approx(65_536)
                rc_bytes.append(serviced[rc])
            assert sum(rc_bytes) == pytest.approx(131_072)

        publication = copies.pop(f"{stem}:publish")
        if tier == "ssd":
            assert sum(task.endswith(":release") for task in copies) == 2
        assert publication["end_ms"] == max(row["end_ms"] for row in copies.values())

    if tier == "ssd":
        engine_summary = cast(Mapping[str, Mapping[str, float]], execution.engine.summary())
        assert {pool: size for pool, size in engine_summary["live_allocated"].items()
                if pool.startswith("offload_bounce:")} == {"offload_bounce:host_dram:n0": 0}


@dataclass(frozen=True, slots=True)
class _Execution:
    case: Case
    engine: Engine
    offload_policy: OffloadPolicy
    stage_dies: Mapping[tuple[int, int], tuple[Device, ...]]
    stage_names: Mapping[tuple[int, int], Mapping[str, str]]
    namespace: str = ""


@pytest.mark.parametrize("tier", (HOST_DRAM, SSD_NVME))
@pytest.mark.parametrize(("stage_ranks", "rank", "billed_rank"), (
    ((1, 0), 0, 0),
    ((1,), None, 1),
    ((), None, None),
))
def test_single_die_paths_keep_their_existing_completion(
    tp2_case: Case, tier: StoragePoolId, stage_ranks: tuple[int, ...],
    rank: int | None, billed_rank: int | None,
) -> None:
    policy = OffloadPolicy(
        kvc_ddr_ratio=float(tier == HOST_DRAM), kvc_ssd_ratio=float(tier == SSD_NVME),
        ddr_bw_gbps=32.0, ssd_bw_gbps=8.0,
    )
    engine = Engine((*offload_resources(policy, "", 1, 1), Resource("hbm", 32e6, "bytes")))
    dies = tuple(tp2_case.machine.dies[index] for index in stage_ranks)
    execution = _Execution(tp2_case, engine, policy, {(0, 0): dies}, {(0, 0): {"hbm": "hbm"}})
    ready = engine.submit("ready")
    done = _submit_tier_transfer(execution, "copy", 0, 0, rank, 4096, tier, "h2d", (ready,))
    engine.advance(until=(done,))

    assert done.done
    assert done.name == ("copy:publish" if tier == SSD_NVME else "copy")
    assert engine.serviced["hbm"] == pytest.approx(4096)
    assert {row: amount for row, amount in engine.serviced.items() if row.startswith("host_solo:h2d:")} == (
        {} if billed_rank is None else {f"host_solo:h2d:d{billed_rank}": pytest.approx(4096)}
    )
    ddr = "offload_ddr_h2d@r0:s0"
    if len(dies) > 1:
        ddr += f":d{billed_rank}"
    assert engine.serviced[ddr] == pytest.approx(4096)
