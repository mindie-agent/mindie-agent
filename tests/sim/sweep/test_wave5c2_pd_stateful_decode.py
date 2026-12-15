# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify exact decode trajectories and resource sums at each prefix."""

from dataclasses import dataclass, replace
from fractions import Fraction

import pytest
from _support.clean_step import compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import ResourceKey
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.sweep.pd import (
    _AffineIncrement,
    _certified_decode_blocks,
    _DecodeRegime,
    _DecodeTransition,
    _sum_decode_prefix,
    solve_optimal_deployment,
    sweep_pd_disaggregation_ratios,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

PROMPT = 512
HBM = ResourceKey("hbm")
CUBE = ResourceKey("cube")
REGIME = _DecodeRegime(0, 0, 0, 0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class _ResidentState:
    cached: bool = True
    context: int = PROMPT
    version: int = 0
    proposals: int = 1
    releases: int = 0
    clock: Fraction = Fraction(0)


def _linear_step(state: _ResidentState, context: int) -> _DecodeTransition[_ResidentState]:
    assert context == state.context
    elapsed = Fraction(context, 8)
    return _DecodeTransition(
        replace(state, context=context + 1, version=state.version + 1, clock=state.clock + elapsed),
        REGIME, ((HBM, Fraction(context)), (CUBE, Fraction(2))), elapsed,
    )


@pytest.mark.parametrize(("output", "expected"), [(0, 0), (1, 0), (128, 73025), (512, 391937)])
def test_exact_context_sum_and_every_prefix(output: int, expected: int) -> None:
    initial = _ResidentState()
    blocks = tuple(_certified_decode_blocks(initial, PROMPT, output, _linear_step))
    assert len(blocks) == int(output > 1)
    assert sum(dict(block.prefix(block.count).work)[HBM] for block in blocks) == expected
    if not blocks:
        return

    block, = blocks
    assert block.start_context == PROMPT
    assert block.count == output - 1
    block.certify(initial, _linear_step)
    for count in range(output):
        context_sum = sum(range(PROMPT, PROMPT + count))
        elapsed = Fraction(context_sum, 8)
        result = block.prefix(count)
        assert result.work == ((HBM, context_sum), (CUBE, 2 * count))
        assert result.elapsed == elapsed
        assert result.state == _ResidentState(
            context=PROMPT + count, version=count, clock=elapsed,
        )
    if output == 128:
        assert expected != PROMPT + (output - 2) * (PROMPT + output - 2) == 80900


def _residency_step(state: _ResidentState, context: int) -> _DecodeTransition[_ResidentState]:
    elapsed = Fraction(10 if context == PROMPT else 1 if state.cached else 4)
    return _DecodeTransition(
        replace(state, version=state.version + 1, context=context + 1, clock=state.clock + elapsed),
        REGIME, ((HBM, elapsed), (CUBE, Fraction(1))), elapsed,
    )


@pytest.mark.parametrize(("cached", "expected"), [(True, 11), (False, 14)])
def test_equal_first_step_different_resident_totals(cached: bool, expected: int) -> None:
    initial = _ResidentState(cached=cached)
    block, = _certified_decode_blocks(initial, PROMPT, 3, _residency_step)
    assert block.prefix(1).elapsed == 10
    assert block.elapsed.slope == expected - 20
    result = block.prefix(2)
    assert result.elapsed == expected
    assert dict(result.work)[HBM] == expected
    assert result.state == replace(initial, version=2, context=PROMPT + 2, clock=Fraction(expected))


@pytest.mark.parametrize("boundary", ["cache", "geometry", "tiles", "allocation", "clocks", "release", "commit"])
def test_split_at_breakpoint_even_when_work_and_time_stay_affine(boundary: str) -> None:
    breakpoint = PROMPT + 3

    def step(state: _ResidentState, context: int) -> _DecodeTransition[_ResidentState]:
        sample = _linear_step(state, context)
        return replace(sample, regime=replace(REGIME, **{boundary: int(context >= breakpoint)}))

    initial = _ResidentState()
    left, right = _certified_decode_blocks(initial, PROMPT, 7, step)
    assert (left.count, right.count, right.start_context) == (3, 3, breakpoint)
    left.certify(initial, step)
    right.certify(left.prefix(left.count).state, step)
    assert right.prefix(right.count).state.version == 6
    crossing, = _certified_decode_blocks(initial, PROMPT, 7, _linear_step)
    with pytest.raises(ModelingError, match=f"pd_decode_block_mismatch:{breakpoint}"):
        crossing.certify(initial, step)


def test_split_on_nonaffine_demand_and_conserve_all_prefixes() -> None:
    def step(state: _ResidentState, context: int) -> _DecodeTransition[_ResidentState]:
        index = context - PROMPT
        elapsed = Fraction(3 - index if index < 4 else index)
        return _DecodeTransition(
            replace(state, context=context + 1, version=state.version + 1, proposals=index % 2,
                    releases=state.releases + int(index >= 4), clock=state.clock + elapsed),
            REGIME, ((HBM, elapsed), (CUBE, Fraction(index))), elapsed,
        )

    initial = state = _ResidentState()
    blocks = tuple(_certified_decode_blocks(initial, PROMPT, 9, step))
    assert [block.count for block in blocks] == [4, 4]
    assert [(block.elapsed.first, block.elapsed.slope) for block in blocks] == [(3, -1), (4, 1)]
    hbm = cube = elapsed = Fraction(0)
    for block in blocks:
        block.certify(state, step)
        entry_hbm, entry_cube, entry_elapsed = hbm, cube, elapsed
        for offset in range(block.count):
            transition = step(state, block.start_context + offset)
            state = transition.state
            hbm += dict(transition.work)[HBM]
            cube += dict(transition.work)[CUBE]
            elapsed += transition.elapsed
            prefix = block.prefix(offset + 1)
            assert prefix.state == state
            assert dict(prefix.work) == {HBM: hbm - entry_hbm, CUBE: cube - entry_cube}
            assert prefix.elapsed == elapsed - entry_elapsed
    assert (hbm, cube, elapsed) == (28, 28, 28)
    assert _sum_decode_prefix(initial, blocks, 8) == (state, ((HBM, hbm), (CUBE, cube)), elapsed)
    partial_state, partial_work, partial_time = _sum_decode_prefix(initial, blocks, 5)
    assert (partial_state.version, partial_work, partial_time) == (5, ((HBM, 10), (CUBE, 10)), 10)
    with pytest.raises(ModelingError, match="pd_decode_prefix_out_of_range"):
        _sum_decode_prefix(initial, blocks, 9)
    assert state == _ResidentState(context=520, version=8, releases=4, clock=Fraction(28))


@pytest.mark.parametrize("mutation", ["endpoint_repetition", "resident_state", "omitted_work", "final_state"])
def test_certificate_rejects_mutated_law_or_trajectory(mutation: str) -> None:
    initial = _ResidentState()
    block, = _certified_decode_blocks(initial, PROMPT, 128, _linear_step)

    if mutation == "endpoint_repetition":
        tail = _AffineIncrement(Fraction(PROMPT + block.count - 1), Fraction(0))
        block = replace(block, work=((HBM, tail), block.work[1]))
    elif mutation == "resident_state":
        block = replace(block, states=(block.states[0], replace(block.states[1], cached=False), *block.states[2:]))
    elif mutation == "omitted_work":
        block = replace(block, work=block.work[:1])
    else:
        block = replace(block, states=(*block.states[:-1], replace(block.states[-1], version=0)))

    with pytest.raises(ModelingError, match="pd_decode_block_mismatch"):
        block.certify(initial, _linear_step)


@pytest.mark.parametrize("invalid", ["work", "time", "duplicate_resource"])
def test_reject_invalid_realized_increment(invalid: str) -> None:
    def step(state: _ResidentState, context: int) -> _DecodeTransition[_ResidentState]:
        sample = _linear_step(state, context)
        if invalid == "work":
            return replace(sample, work=((HBM, Fraction(-1)),))
        if invalid == "time":
            return replace(sample, elapsed=Fraction(-1))
        return replace(sample, work=sample.work + sample.work[:1])

    with pytest.raises(ModelingError, match="pd_decode_invalid_increment"):
        tuple(_certified_decode_blocks(_ResidentState(), PROMPT, 2, step))


@pytest.mark.case_timeout(120)
def test_public_sweep_drains_long_decode_on_shared_engine() -> None:
    output = 128
    case = compose_clean_case("qwen3-8b", "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": PROMPT, "output_tokens": output,
    })
    report = sweep_pd_disaggregation_ratios(
        case, case, admission_mode=_PROBE, total_dies=2, prompt_tokens=PROMPT, output_tokens=output,
        ttft_sla_ms=100, tpot_sla_ms=100,
    )
    row, = report["ratios"]
    assert row["feasible"], row.get("infeasible_reason")
    assert row["decode_replay_basis"] == "shared_engine"
    assert row["replay_completed_output_tokens"] == output
    assert row["replay_completed_requests"] == 1
    assert row["first_decode_itl_ms"] > 0
    assert row["effective_tpot_ms"] > 0


def test_auto_dcp_preserves_legal_candidate_and_accounts_for_stack_rejection() -> None:
    report = solve_optimal_deployment(
        "qwen3-32b", "Ascend910_9392", num_devices=2, deployment_mode="pd_decode",
        quant="bf16", layers=1, raw_eager=True, prompt_tokens=8, output_tokens=2,
        tpot_sla_ms=1000, max_sequences_per_dp=1, granted_workers=1,
        pinned_parallel={"tp": 2, "dp": 1, "ep": 1, "pp": 1}, admission_mode=_PROBE,
    )
    coverage = report["search_coverage"]
    assert coverage["total_candidates"] == 2
    assert coverage["static_rejected"] == coverage["exact_evaluated"] == 1
    assert coverage["unresolved_candidates"] == 0
    assert report["best_configuration"]["parallel"]["cp"] == 1
    assert {row["parallel"]["cp"]: row["feasible"] for row in report["candidates"]} == {1: True, 2: False}
    rejected, = (row for row in report["candidates"] if not row["feasible"])
    assert "dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp" in rejected["infeasible_reason"]


@pytest.mark.parametrize("axis", ["dcp", "cp"])
@pytest.mark.parametrize("role", ["colocated", "pd_prefill", "pd_decode"])
def test_explicit_dcp_pin_propagates_the_backend_rejection(role: str, axis: str) -> None:
    with pytest.raises(ModelingError, match="dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"):
        solve_optimal_deployment(
            "qwen3-32b", "Ascend910_9392", num_devices=2, deployment_mode=role,
            quant="bf16", layers=1, raw_eager=True, prompt_tokens=8, output_tokens=2,
            ttft_sla_ms=None if role == "pd_decode" else 2000,
            tpot_sla_ms=None if role == "pd_prefill" else 1000,
            max_sequences_per_dp=1, granted_workers=1, admission_mode=_PROBE,
            pinned_parallel={"tp": 2, "dp": 1, "ep": 1, "pp": 1, axis: 2},
        )


def test_explicit_decode_axis_overrides_an_automatic_common_width() -> None:
    with pytest.raises(ModelingError, match="dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"):
        solve_optimal_deployment(
            "qwen3-32b", "Ascend910_9392", num_devices=2, deployment_mode="pd_decode",
            quant="bf16", layers=1, raw_eager=True, prompt_tokens=8, output_tokens=2,
            tpot_sla_ms=1000, max_sequences_per_dp=1, granted_workers=1, admission_mode=_PROBE,
            pinned_parallel={"tp": 2}, pinned_decode_parallel={"tp": 2, "dcp": 2},
        )
