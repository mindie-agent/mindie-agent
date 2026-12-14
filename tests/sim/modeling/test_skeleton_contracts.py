# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared certificate identity, exact LP arithmetic, and independent path checking."""

from dataclasses import replace
from fractions import Fraction

import pytest
from mindie_agent.sim import modeling
from mindie_agent.sim.ir import modeling_contracts
from mindie_agent.sim.ir.ceiling_ir import DagEdge, EventDagSpec
from mindie_agent.sim.ir.modeling_contracts import MegaKernelFeasibilityProof


def test_unique_contract_owners() -> None:
    assert modeling.MegaKernelFeasibilityProof is MegaKernelFeasibilityProof
    assert modeling.ModelingReport is modeling_contracts.ModelingReport
    assert modeling.BoundSummary is modeling_contracts.BoundSummary


def test_fractional_lp_and_tamper_rejection() -> None:
    # The two prices meet at 5 * p = 8 * (1 - p), irrespective of binary rounding.
    program = modeling.ResourceChoiceProgram(2, (0, 0), (((5, 0), (0, 8)),))
    cert, report = modeling.solve_farkas_dual(program)
    assert report.weights == (Fraction(8, 13), Fraction(5, 13))
    assert report.lp_optimum_ns == Fraction(40, 13)
    assert cert.lower_bound_ns == 3
    assert modeling.check_farkas_dual(program, cert)
    assert not modeling.check_farkas_dual(program, replace(cert, lower_bound_ns=4))
    assert not modeling.check_farkas_dual(program, replace(cert, lambda_num=(0, 0)))
    assert not modeling.check_farkas_dual(program, replace(cert, mu_num=(41,)))


def test_independent_components_and_nonnegative_shift() -> None:
    # The negative base term requires an auxiliary zero row in the shifted master.
    program = modeling.ResourceChoiceProgram(
        5, (-1, 0, 0, 0, 1), (((8, 0, 0, 0, 0), (0, 8, 0, 0, 0)), ((0, 0, 2, 0, 0), (0, 0, 0, 2, 0))),
    )
    cert, report = modeling.solve_farkas_dual(program)
    assert report.lp_optimum_ns == Fraction(7, 2)
    assert cert.lower_bound_ns == 3
    assert modeling.check_farkas_dual(program, cert)
    with pytest.raises(ValueError, match="dimensions"):
        modeling.solve_farkas_dual(replace(program, num_resources=4))


def test_checked_dag_does_not_splice_disconnected_components() -> None:
    dag = EventDagSpec((1, 2, 3, 4), (DagEdge(0, 2, 3), DagEdge(1, 3, 0)))
    assert modeling.solve_checked_critical_path(dag) == ((0,), 2, 7)
    assert modeling.eval_checked_path(dag, (0, 1), 3) is None
    with pytest.raises(ValueError, match="cyclic"):
        modeling.solve_checked_critical_path(replace(dag, edges=(*dag.edges, DagEdge(2, 0, 0))))


def test_integer_witness_above_binary_float_precision() -> None:
    size = 2 ** 65 + 1
    program = modeling.ResourceChoiceProgram(2, (0, 0), (((size, 0), (0, size + 1)),))
    certificate, report = modeling.solve_farkas_dual(program)
    assert report.lp_optimum_ns == Fraction(size * (size + 1), 2 * size + 1)
    assert certificate.lower_bound_ns == size * (size + 1) // (2 * size + 1)
    assert not modeling.check_farkas_dual(program, replace(certificate, scale_d=True))
    assert not modeling.check_farkas_dual(program, replace(certificate, lower_bound_ns=True))
    assert not modeling.check_farkas_dual(replace(program, global_work=(True, 0)), certificate)
    with pytest.raises(ValueError, match="dimensions"):
        modeling.solve_farkas_dual(replace(program, num_resources=True))
    with pytest.raises(ValueError, match="invalid event DAG edge"):
        modeling.solve_checked_critical_path(EventDagSpec((1, 2), (DagEdge(0, True, 1),)))
