# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Targeted B2 cache tests for ``assemble_multi_step_repeat``."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.frontend import assemble_multi_step_repeat
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RequestView,
    RuntimeEnv,
    SimulationSpec,
)

_HIDDEN_SIZE = 1024
_INTERMEDIATE_SIZE = 2048
_NUM_LAYERS = 4
_NUM_HEADS = 8
_NUM_KV_HEADS = 2
_HEAD_DIM = 128
_VOCAB_SIZE = 32000

_DP_TWO = 2
_PP_TWO = 2
_BATCH_THREE = 3
_BATCH_FOUR = 4
_Q_A_0 = 128
_Q_A_1 = 32
_Q_B_0 = 144
_Q_B_1 = 16
_Q_PAD_LEN = 160
_CTX_DEF = 128
_CTX_ALT = 32
_STATE_GEN_TWO = 2
_STATE_VER_ONE = 1
_STATE_VER_TWO = 2
_THREE_STEPS = 3

_INLINE_QWEN3_4L = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "torch_dtype": "bfloat16",
    "hidden_size": _HIDDEN_SIZE,
    "intermediate_size": _INTERMEDIATE_SIZE,
    "num_hidden_layers": _NUM_LAYERS,
    "num_attention_heads": _NUM_HEADS,
    "num_key_value_heads": _NUM_KV_HEADS,
    "head_dim": _HEAD_DIM,
    "vocab_size": _VOCAB_SIZE,
}


def _make_scenario(*, pp: int = 1, dp: int = 1):
    spec = SimulationSpec(
        model="qwen3_b2_assemble",
        hardware=HardwareTarget(sku="Ascend910B4", num_devices=pp * dp),
        parallel=ParallelSpec(tp=1, dp=dp, pp=pp),
        env=RuntimeEnv(stack="vllm_ascend"),
        opt=OptimizationSpec(graph_capture="full"),
    ).with_model(_INLINE_QWEN3_4L)
    return resolve_scenario(spec)


def _assert_entry_matches_cold(warm_entry, cold_entry) -> None:
    assert warm_entry.step == cold_entry.step
    assert warm_entry.step.step_identity == cold_entry.step.step_identity
    assert warm_entry.build_result.step == cold_entry.build_result.step
    assert warm_entry.build_result.request == cold_entry.build_result.request
    assert dict(warm_entry.build_result.request.requests_by_replica) == dict(cold_entry.build_result.request.requests_by_replica)
    assert len(warm_entry.build_result.nodes_by_rank) == len(cold_entry.build_result.nodes_by_rank)


@pytest.mark.parametrize("pp", [1, _PP_TWO])
def test_assemble_multi_step_repeat_ab_ba_aba_bab_aaa_matches_cold(pp: int) -> None:
    """Warm memo hits in ``assemble_multi_step_repeat`` match cold compilation across orderings."""
    sc = _make_scenario(pp=pp, dp=1)
    step_a = resolve_step(
        sc,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("a0", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("a1", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    step_b = resolve_step(
        sc,
        DecodeRequest(
            bs=2,
            ctx=_Q_B_0,
            request_views=(
                RequestView.create("b0", _Q_B_0, _Q_B_0, True, "decode"),
                RequestView.create("b1", _Q_B_1, _Q_B_1, True, "decode"),
            ),
        ),
    )
    cold_a = assemble_multi_step_repeat([step_a]).entries[0]
    cold_b = assemble_multi_step_repeat([step_b]).entries[0]

    for seq in (
        (step_a, step_b),
        (step_b, step_a),
        (step_a, step_b, step_a),
        (step_b, step_a, step_b),
        (step_a, step_a, step_a),
    ):
        plan = assemble_multi_step_repeat(seq)
        for idx, step in enumerate(seq):
            cold = cold_a if step == step_a else cold_b
            _assert_entry_matches_cold(plan.entries[idx], cold)

    plan_aaa = assemble_multi_step_repeat([step_a, step_a, step_a])
    assert plan_aaa.unique_built_steps == 1
    assert plan_aaa.total_effective_steps == _THREE_STEPS


def test_assemble_multi_step_repeat_isolates_id_rewrite_dp_swap_padding_and_state() -> None:
    """Equivalent total/max tokens never collide across DP placement, padding, or state generation."""
    sc_dp2 = _make_scenario(pp=1, dp=_DP_TWO)
    base_views = tuple(
        RequestView.create(rid, _Q_A_1, _CTX_DEF, True, "decode")
        for rid in ("a", "b", "c", "d")
    )
    rewritten_views = tuple(
        RequestView.create(rid, _Q_A_1, _CTX_DEF, True, "decode")
        for rid in ("r0_a", "r1_b", "r1_c", "r0_d")
    )
    step_plain = resolve_step(sc_dp2, DecodeRequest(bs=_BATCH_FOUR, ctx=_CTX_DEF, request_views=base_views))
    step_rewritten = resolve_step(sc_dp2, DecodeRequest(bs=_BATCH_FOUR, ctx=_CTX_DEF, request_views=rewritten_views))

    dp_swap_0 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_x", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_y", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    dp_swap_1 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r1_x", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r0_y", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    pad_0 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_THREE,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_x", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_y", _Q_A_1, _CTX_ALT, True, "decode"),
                RequestView.create("r1_p", _Q_B_1, 0, False, "decode", padding=True),
            ),
        ),
    )
    pad_1 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_THREE,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_x", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_y", _Q_A_1, _CTX_ALT, True, "decode"),
                RequestView.create("r0_p", _Q_B_1, 0, False, "decode", padding=True),
            ),
        ),
    )
    pq_160 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_x", _Q_A_0, _CTX_DEF, True, "decode", padded_q_len=_Q_PAD_LEN),
                RequestView.create("r1_y", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    gen_2 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_x", _Q_A_0, _CTX_DEF, True, "decode", state_generation=_STATE_GEN_TWO),
                RequestView.create("r1_y", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    ver_1 = resolve_step(sc_dp2, DecodeRequest(bs=2, ctx=_CTX_DEF, request_views=dp_swap_0.request_views), state_version=_STATE_VER_ONE)
    ver_2 = resolve_step(sc_dp2, DecodeRequest(bs=2, ctx=_CTX_DEF, request_views=dp_swap_0.request_views), state_version=_STATE_VER_TWO)

    variants = (step_plain, step_rewritten, dp_swap_0, dp_swap_1, pad_0, pad_1, pq_160, gen_2, ver_1, ver_2)
    plan = assemble_multi_step_repeat(variants)
    assert plan.unique_built_steps == len(variants)
    for idx, step in enumerate(variants):
        cold = assemble_multi_step_repeat([step]).entries[0]
        _assert_entry_matches_cold(plan.entries[idx], cold)

    # Identical step identity with distinct wrapper request scalar still rebinds exact step object
    alt_wrapper = resolve_step(
        sc_dp2,
        replace(step_rewritten.request, ctx=_CTX_ALT),
    )
    rebind_plan = assemble_multi_step_repeat([step_rewritten, alt_wrapper])
    assert rebind_plan.entries[0].build_result.step is step_rewritten
    assert rebind_plan.entries[1].build_result.step is alt_wrapper
