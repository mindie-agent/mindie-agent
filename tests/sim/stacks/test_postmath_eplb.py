# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Force-EPLB qualification for ordered stage-local EP and DCP groups."""

import pytest
from mindie_agent.contracts.ir.capability import QualificationContext
from mindie_agent.sim.hub.feature_resolver import resolve_force_eplb_mode
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    ForceEplbMode,
    SequenceParallelPolicy,
)
from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger
from mindie_agent.sim.prediction.sharding.routing import select
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.stacks.vllm_ascend import capability_catalog

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    "arch,sp,tp,dp,ep,dcp,pcp,moe,expert_tp,expected",
    [
        pytest.param("A3", False, 1, 1, 4, 1, 4, True, 1, "dp_ep", id="a3-pcp-only"),
        pytest.param("A3", False, 2, 2, 8, 1, 2, True, 1, "dp_ep", id="a3-ep-across-pcp"),
        pytest.param("A5", False, 2, 2, 8, 1, 2, True, 1, "dp_ep", id="a5-ep-across-pcp"),
        pytest.param("A3", False, 2, 2, 8, 2, 2, True, 1, "dp_ep", id="a3-dcp-across-pcp"),
        pytest.param("A5", False, 2, 2, 8, 2, 2, True, 1, "dp_ep", id="a5-dcp-across-pcp"),
        pytest.param("A3", False, 2, 2, 8, 4, 2, True, 1, "dp_ep", id="dcp-factors-pcp-and-tp"),
        pytest.param("A5", True, 2, 2, 8, 8, 2, True, 1, "sp_mc2", id="dcp-factors-all-stage-axes"),
        pytest.param("A5", True, 2, 2, 8, 2, 2, True, 1, "sp_mc2", id="a5-sp-precedence"),
        pytest.param("a5", False, 4, 1, 4, 2, 2, True, 1, "mc2_tp", id="a5-tp-only-with-pcp"),
        pytest.param("A5", False, 1, 1, 2, 1, 2, True, 1, "dp_ep", id="a5-pcp-only"),
        pytest.param("A2", False, 1, 4, 4, 1, 1, True, 1, "dp_ep", id="a2-dp-ep"),
        pytest.param("A2", False, 1, 4, 4, 1, 2, True, 1, "off", id="a2-rejects-pcp"),
        pytest.param("A2", True, 1, 4, 4, 1, 1, True, 1, "off", id="a2-rejects-sp"),
        pytest.param("A5", False, 2, 3, 8, 1, 4, True, 1, "dp_ep", id="stage-width-24-tiles"),
        pytest.param("A5", False, 2, 2, 8, 1, 6, True, 1, "off", id="stage-width-24-misaligned"),
        pytest.param("A3", False, 4, 3, 3, 1, 2, True, 1, "off", id="ep-crosses-tp-boundary"),
        pytest.param("A3", False, 2, 2, 8, 3, 2, True, 1, "off", id="dcp-residual-does-not-tile-dp"),
        pytest.param("A5", False, 2, 2, 8, 9, 2, True, 1, "off", id="dcp-exceeds-stage"),
        pytest.param("A5", False, 2, 2, 6, 1, 2, True, 1, "off", id="ep-does-not-tile-stage"),
        pytest.param("A3", False, 4, 2, 2, 1, 2, True, 2, "dp_ep", id="a3-expert-tp-subgroups"),
        pytest.param("A5", False, 4, 2, 2, 1, 2, True, 2, "off", id="a5-tp-must-divide-ep"),
        pytest.param("A5", False, 4, 2, 8, 1, 2, True, 2, "dp_ep", id="expert-tp-with-pcp"),
        pytest.param("A5", False, 4, 2, 8, 1, 2, True, 4, "off", id="expert-tp-reduces-ep-domain"),
        pytest.param("A3", False, 2, 2, 8, 1, 2, False, 1, "off", id="dense-model"),
    ],
)
def test_force_eplb_qualification_agrees(
    arch: str, sp: bool, tp: int, dp: int, ep: int, dcp: int, pcp: int, moe: bool,
    expert_tp: int, expected: ForceEplbMode,
) -> None:
    catalog_mode = capability_catalog.force_eplb_mode(
        arch, moe=moe, sp=sp, tp=tp, dp=dp, ep=ep, dcp=dcp, pcp=pcp, expert_tp=expert_tp,
    )
    if expected == "off":
        assert not catalog_mode.present
        with pytest.raises(
            ModelingError,
            match=rf"^force_eplb_requires_compatible_communicator:{arch}:.*:pcp={pcp}$",
        ):
            resolve_force_eplb_mode(
                arch=arch, has_moe=moe, sp_enabled=sp, tp=tp, dp=dp, ep=ep, dcp=dcp, pcp=pcp,
                expert_tp=expert_tp,
            )
    else:
        assert catalog_mode.present
        assert catalog_mode.value == resolve_force_eplb_mode(
            arch=arch, has_moe=moe, sp_enabled=sp, tp=tp, dp=dp, ep=ep, dcp=dcp, pcp=pcp,
            expert_tp=expert_tp,
        ) == expected

    policy = EngineFeatureEssenceIR(
        sequence_parallel=SequenceParallelPolicy(enabled=sp, pcp_degree=pcp, dcp_degree=dcp),
    )
    context = QualificationContext(
        stack_id="vllm_ascend", stack_revision="shipping", track="shipping", phase="decode",
        role="colocated", hw_arch=arch,
        mesh_axis_sizes=(("tp", tp), ("dp", dp), ("ep", ep), ("dcp", dcp), ("pcp", pcp), ("expert_tp", expert_tp)),
        model_facts=(("is_moe", moe), ("has_mla", True), ("force_eplb", True)),
    )
    qualified = capability_catalog.qualify_policy(policy, context)
    assert any(gap.gap_id == "MX-11" for gap in qualified.gaps) is (expected == "off")
    if expected != "off" and dcp <= tp:
        assert qualified.eligible_for_shipping


@pytest.mark.parametrize(("tp", "dp", "ep", "pcp", "dcp"), [(1, 1, 4, 4, 1), (2, 2, 8, 2, 8)])
def test_force_eplb_selects_pcp_group_source_rows(tp: int, dp: int, ep: int, pcp: int, dcp: int) -> None:
    parallel = ParallelSpec(tp=tp, dp=dp, ep=ep, pcp=pcp, dcp=dcp)
    runtime = Software(
        parallel=parallel, routing={"policy": "balanced"},
        kernels={
            "force_eplb_source": {"kind": "ascend_dp_ep", "global_bs": 0},
            "native_moe_protocol": {"kind": "arch22_v2_caller"},
        },
    )
    group = parallel.ep_group_coords(0)
    allocated = tuple(lane + replica + 2 for replica, _, lane in group)
    valid = tuple(rows - 1 for rows in allocated)
    source = RankLedger(allocated[0], allocated[0], valid, allocated, 0, ())
    routing = select(
        runtime, LayerPlan(0, ffn="moe", num_experts=2 * ep, top_k=2),
        tokens=allocated[0], valid_tokens=valid[0], global_tokens=sum(valid),
        token_shards=1, valid_source_tokens=None, replica=0, source_geometry=source,
    )
    assert routing is not None
    assert routing.caller_mode == "dp_ep" and routing.transport == "mc2"
    assert routing.valid_global_tokens == sum(valid)
    assert tuple(row.allocated_rows for row in routing.sources) == allocated


@pytest.mark.parametrize(
    "dcp,first_dcp_group",
    [(2, (0, 2)), (4, (0, 2, 1, 3)), (8, (0, 1, 2, 3, 8, 9, 10, 11))],
)
def test_ordered_ep_and_dcp_groups_are_stage_local(dcp: int, first_dcp_group: tuple[int, ...]) -> None:
    lattice = RankLatticeSpec(tp=2, dp=2, pp=2, pcp=2, ep=8, dcp=dcp, external_dp=2)
    ep_groups = lattice.ep_groups()
    assert ep_groups == (
        (0, 1, 2, 3, 8, 9, 10, 11),
        (4, 5, 6, 7, 12, 13, 14, 15),
        (16, 17, 18, 19, 24, 25, 26, 27),
        (20, 21, 22, 23, 28, 29, 30, 31),
    )
    dcp_groups = lattice.dcp_groups()
    assert dcp_groups[0] == first_dcp_group
    assert sorted(rank for group in dcp_groups for rank in group) == list(range(lattice.world_size))
    assert all(len(group) == dcp and any(set(group) <= set(ep_group) for ep_group in ep_groups) for group in dcp_groups)
