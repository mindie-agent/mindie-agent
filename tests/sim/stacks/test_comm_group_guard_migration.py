# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the communicator guards through catalog composition and physical lowering."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.lowering import _communication_group
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.comm_group_algebra import map_groups_to_physical
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.sharding.local_tp import (
    validate_local_projection_tp,
    vocab_tp_width,
)
from mindie_agent.sim.prediction.sharding.routing import ledger, select
from mindie_agent.sim.schema.case import ScopedTpOverride
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _hardware(ranks: tuple[int, ...]) -> Hardware:
    return Hardware(
        "physical rank inventory",
        tuple(Device(rank, 1024, (("bf16", 1.0),), ()) for rank in ranks),
        ranks_per_node=len(ranks),
    )


def test_kimi_a5_force_eplb_passes_resolution_and_routing_with_dcp() -> None:
    case = api.compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "tp": 2, "dp": 1, "ep": 2, "dcp": 2, "sp": False,
        "enable_force_eplb": True, "concurrency": 4, "prompt_tokens": 256, "output_tokens": 8,
    })
    request = StepRequest("decode", 1, 256, 4, admission_mode=_PROBE, scope="model")
    env = CanonicalOriginSpine(case).resolve_environment(request)
    assert env.feature_plan.moe.force_eplb_mode == "mc2_tp"
    assert case.runtime.parallel.dcp == 2
    layer = next(layer for layer in case.model.layer_plans if layer.ffn == "moe")
    rows = select(case.runtime, layer, tokens=4, valid_tokens=3, global_tokens=4,
                  token_shards=1, valid_source_tokens=None, replica=0)
    assert rows is not None
    assert (rows.caller_mode, rows.transport) == ("mc2_tp", "mc2")
    assert rows.valid_tokens_per_rank == (2, 1)
    assert sum(rows.expert_rows) == 3 * layer.top_k
    invalid_runtime = replace(case.runtime, parallel=ParallelSpec(tp=2, ep=2, dcp=Slot.of(3)))
    with pytest.raises(ModelingError, match="source_force_eplb_dcp_incompatible"):
        select(invalid_runtime, layer, tokens=4, valid_tokens=3, global_tokens=4,
               token_shards=1, valid_source_tokens=None, replica=0)


@pytest.mark.parametrize(("parallel", "reason"), [
    (ParallelSpec(dp=2, pp=2), r"fine_grained_tp_crosses_pp_stage:stage=0:upstream=\(0, 1\):expected=\(0, 2\)"),
    (ParallelSpec(dp=2, external_dp=2), "fine_grained_tp_unsupported_external_dp_or_pcp:X=2:C=1"),
    (ParallelSpec(dp=2, pcp=2), "fine_grained_tp_unsupported_external_dp_or_pcp:X=1:C=2"),
])
def test_local_tp_fails_closed_with_implicit_or_explicit_groups(parallel: ParallelSpec, reason: str) -> None:
    topology = Topology(_hardware((40, 10, 30, 20)), parallel)
    sharding = OpShardingContract(local_tp_width=Slot.of(2))
    for declaration in (sharding, replace(sharding, group_ranks=(40, 10))):
        with pytest.raises(ModelingError, match=reason):
            topology.groups("local_tp", 0, 0, sharding=declaration)


def test_pd_decode_admits_all_seven_scoped_tp_options() -> None:
    scoped = dict.fromkeys(
        ("shared_expert_tp", "qkv_iproj_tp", "g_proj_tp", "oproj_tp", "mlp_tp", "lmhead_tp", "embedding_tp"), 2,
    )
    case = api.compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE, "role": "pd_decode", "layers": 4,
        "tp": 1, "pcp": 1, "dcp": 1, "pp": 1, "dp": 4, "ep": 4, "quant": "fp8",
        "graph_capture_mode": "decode_only_graph_capture", "max_num_seqs": 8,
        "max_num_batched_tokens": 8, "scoped_tp_config": scoped,
        "concurrency": 8, "prompt_tokens": 256, "output_tokens": 8,
    })
    assert case.runtime.sharding_overrides.scoped_tp_config == Slot.of(
        ScopedTpOverride(
            o_proj_tp_size=2,
            mlp_tp_size=2,
            lmhead_tp_size=2,
            embed_tp_size=2,
            qkv_iproj_tp_size=2,
            g_proj_tp_size=2,
            shared_expert_tp_size=2,
        ),
    )
    parallel = case.runtime.parallel
    assert parallel.linear_sharding.to_dict() == dict.fromkeys(
        ("shared_expert", "linear_attention", "attention_input", "attention_output", "dense_mlp", "logits"), 2,
    )
    assert vocab_tp_width(case.runtime, scope="embedding") == vocab_tp_width(case.runtime) == 2
    validate_local_projection_tp(case)
    request = StepRequest("decode", 1, 256, 8, admission_mode=_PROBE, scope="model")
    CanonicalOriginSpine(case).resolve_environment(request)
    topology = Topology(case.machine, parallel)
    assert topology.groups("local_tp", 1, 0, sharding=OpShardingContract(local_tp_width=Slot.of(2))) == ((0, 1),)
    assert topology.groups("local_tp", 3, 0, sharding=OpShardingContract(local_tp_width=Slot.of(2))) == ((2, 3),)


def test_local_tp_keeps_node_local_groups_in_physical_order() -> None:
    hardware = _hardware((40, 10, 30, 20))
    hardware = replace(hardware, ranks_per_node=2, dies=tuple(
        replace(device, node=index // 2) for index, device in enumerate(hardware.dies)
    ))
    topology = Topology(hardware, ParallelSpec(dp=4))
    sharding = OpShardingContract(local_tp_width=Slot.of(2))
    assert topology.groups("local_tp", 1, 0, sharding=sharding) == ((40, 10),)
    assert topology.groups("local_tp", 3, 0, sharding=sharding) == ((30, 20),)


@pytest.mark.parametrize("physical", [tuple(range(8)), (50, 10, 60, 20, 70, 30, 80, 40)])
def test_topology_projects_canonical_stage_fibers_and_collectives(physical: tuple[int, ...]) -> None:
    parallel = ParallelSpec(tp=2, dp=2, pp=2, ep=4, dcp=Slot.of(4))
    lattice = parallel.rank_lattice
    topology = Topology(_hardware(physical), parallel)
    logical = lattice.ordered_fiber(("tp", "dp"), {"pp": 0})
    assert logical == (0, 1, 4, 5)
    stage = topology.ranks(0, 0) + topology.ranks(1, 0)
    assert (stage,) == map_groups_to_physical((logical,), physical)
    for axis, groups in (
        ("tp", lattice.tp_groups()), ("dp", lattice.dp_groups()), ("pp", lattice.pp_groups()),
        ("ep", lattice.ep_groups()), ("dcp", lattice.dcp_groups()),
    ):
        expected = tuple(group for group in map_groups_to_physical(groups, physical) if set(group) & set(stage[2:]))
        assert topology.groups(axis, 1, 0) == expected


def test_communication_group_uses_executing_rank_and_rejects_unmatched_owner() -> None:
    case = api.compose_case("qwen3-30b-a3b", _A5, options={
        "admission_mode": _PROBE, "tp": 2, "dp": 2, "ep": 4, "layers": 1,
    })
    request = StepRequest("decode", 1, 256, 4, admission_mode=_PROBE, scope="model")
    hw = CanonicalOriginSpine(case).resolve_environment(request).hardware
    topology = Topology(case.machine, case.runtime.parallel)
    op = LogicalOpNode(
        "dp_gather", "allgather", 0, "decode", (), (), (), (), "allgather",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("dp")), wire_bytes=Slot.of(128.0)),
    )
    assert _communication_group(topology, 0, op, hw, owner_rank=1).value.ranks == (1, 3)
    with pytest.raises(ModelingError, match="communication_group_owner_missing:dp_gather:dp:rank=9"):
        _communication_group(topology, 0, op, hw, owner_rank=9)
    explicit = replace(op, sharding=replace(op.sharding, group_ranks=(0, 2)))
    with pytest.raises(ModelingError, match="communication_group_owner_missing:dp_gather:dp:rank=1"):
        _communication_group(topology, 0, explicit, hw, owner_rank=1)


@pytest.mark.parametrize(("experts", "top_k", "valid_rows"), [(7, 2, 4), (8, 9, 4), (8, 2, 5)])
def test_force_eplb_keeps_bank_top_k_and_prefix_guards(experts: int, top_k: int, valid_rows: int) -> None:
    with pytest.raises(ModelingError, match="source_force_eplb_requires_divisible_banks_and_bounded_valid_prefix"):
        ledger(experts, 2, top_k, 2, valid_rows)
