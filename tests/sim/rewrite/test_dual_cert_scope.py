# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import fields, replace

import pytest
from mindie_agent.sim.ir import Slot, canonical_sha256
from mindie_agent.sim.rewrite.dual_cert import (
    DagEdge,
    EventDagSpec,
    FeasibleSpaceCoverageWitness,
    FixedPlanLowerBound,
    GlobalSpaceLowerBound,
    ResourceChoiceProgram,
    _FeasibleSpaceProgram,
    _resource_relaxation_digest,
    check_optimality_certificate,
    solve_dual_lower_bound,
)
from mindie_agent.sim.schema.common import ModelingError


def test_local_bound_cannot_be_relabelled_global() -> None:
    program = ResourceChoiceProgram(1, (0,), (((10,),),))
    dag = EventDagSpec((0,), ())
    local, _ = solve_dual_lower_bound(program, dag)
    assert local.l_global_ns == 0 and not local.global_bound.present
    assert local.fixed_plan_bound.value.l_fixed_plan_ns == 10
    assert "l_global_ns" not in {field.name for field in fields(FixedPlanLowerBound)}
    assert check_optimality_certificate(program, dag, local)
    assert not check_optimality_certificate(program, dag, replace(local, bound_scope="global_pre_lowering"))


def test_optional_successor_is_only_a_fixed_plan_bound() -> None:
    choices = ResourceChoiceProgram(1, (0,), (((10,), (6,)),))
    with_optional_successor = EventDagSpec((6, 100), (DagEdge(0, 1, 0),))
    local, _ = solve_dual_lower_bound(choices, with_optional_successor)
    global_cert, _ = solve_dual_lower_bound(choices, with_optional_successor, bound_scope="global_pre_lowering")
    assert local.fixed_plan_bound.value.l_fixed_plan_ns == 106
    assert global_cert.l_global_ns <= 6
    assert check_optimality_certificate(choices, with_optional_successor, global_cert)
    assert not check_optimality_certificate(
        choices, with_optional_successor, replace(global_cert, l_global_ns=106, l_star_lean_ns=106),
    )


@pytest.mark.parametrize(("obligation_ids", "work"), (((), 0), ((), 1), (("task",), 0)))
def test_empty_feasible_space_coverage_is_rejected(obligation_ids, work) -> None:
    with pytest.raises(ModelingError, match="invalid_feasible_space_coverage_witness"):
        FeasibleSpaceCoverageWitness(obligation_ids, work)


@pytest.mark.parametrize("forged_ns", (10, 1000))
def test_forged_global_bound_exceeds_feasible_mode(forged_ns) -> None:
    choices = ResourceChoiceProgram(1, (0,), (((10,), (6,)),))
    ids, work = ("task",), 6
    logical_sha = canonical_sha256(ids)
    program = _FeasibleSpaceProgram(
        choices.num_resources, choices.global_work, choices.site_modes, logical_sha, ids, work,
        canonical_sha256((logical_sha, ids, work, _resource_relaxation_digest(choices))),
    )
    dag = EventDagSpec((0,), ())
    cert, _ = solve_dual_lower_bound(program, dag, bound_scope="global_pre_lowering")
    assert cert.l_global_ns == 6 and check_optimality_certificate(program, dag, cert)
    forged_bound = GlobalSpaceLowerBound(logical_sha, forged_ns, forged_ns, cert.global_bound.value.term_witnesses)
    forged = replace(cert, global_bound=Slot.of(forged_bound), l_global_ns=forged_ns, l_star_lean_ns=forged_ns)
    assert not check_optimality_certificate(program, dag, forged)
    inflated_dual = replace(cert.farkas, lower_bound_ns=forged_ns, mu_num=(forged_ns * cert.farkas.scale_d,))
    assert not check_optimality_certificate(program, dag, replace(forged, farkas=inflated_dual))
