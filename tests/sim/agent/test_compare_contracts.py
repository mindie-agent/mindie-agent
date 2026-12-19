# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Targeted B2 cache isolation contracts for ``FrontendCounterfactualEvaluator``."""
from __future__ import annotations

import pytest
from mindie_agent.sim.agent import FrontendCounterfactualEvaluator, baseline_context_from_step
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
        model="qwen3_b2_compare",
        hardware=HardwareTarget(sku="Ascend910B4", num_devices=pp * dp),
        parallel=ParallelSpec(tp=1, dp=dp, pp=pp),
        env=RuntimeEnv(stack="vllm_ascend"),
        opt=OptimizationSpec(graph_capture="full"),
    ).with_model(_INLINE_QWEN3_4L)
    return resolve_scenario(spec)


def _assert_matches_cold(warm_evaluator: FrontendCounterfactualEvaluator, step) -> None:
    cold_compiled, cold_exec = FrontendCounterfactualEvaluator()._base_pair(step)
    warm_compiled, warm_exec = warm_evaluator._base_pair(step)
    assert warm_compiled.realized_execution_sha256 == cold_compiled.realized_execution_sha256
    assert warm_exec == cold_exec
    assert warm_compiled.build_result.step == step
    assert warm_compiled.build_result.step.step_identity == step.step_identity
    assert warm_compiled.build_result.request == cold_compiled.build_result.request


@pytest.mark.parametrize("pp", [1, _PP_TWO])
def test_compare_base_cache_cold_warm_parity_across_orderings(pp: int) -> None:
    """``_base_pair`` warm hits match cold baseline compilation across ``AB/BA/ABA/BAB/AAA``."""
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
    for seq in (
        (step_a, step_b),
        (step_b, step_a),
        (step_a, step_b, step_a),
        (step_b, step_a, step_b),
        (step_a, step_a, step_a),
    ):
        evaluator = FrontendCounterfactualEvaluator()
        for step in seq:
            _assert_matches_cold(evaluator, step)

    base_a = baseline_context_from_step(step_a)
    base_b = baseline_context_from_step(step_b)
    assert base_a.resolved_digest == step_a.resolved_digest
    assert base_b.resolved_digest == step_b.resolved_digest
    assert base_a.resolved_digest != base_b.resolved_digest


@pytest.mark.case_timeout(60)
@pytest.mark.usefixtures("compile_worker_gc")
def test_compare_base_cache_separates_id_dp_swap_padding_and_state_generations() -> None:
    """``_base_pair`` isolates ID rewrites, DP placement, padding, ``padded_q_len``, and state versions."""
    sc_dp2 = _make_scenario(pp=1, dp=_DP_TWO)
    plain = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_FOUR,
            ctx=_CTX_DEF,
            request_views=tuple(
                RequestView.create(rid, _Q_A_1, _CTX_DEF, True, "decode")
                for rid in ("a", "b", "c", "d")
            ),
        ),
    )
    rewritten = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_FOUR,
            ctx=_CTX_DEF,
            request_views=tuple(
                RequestView.create(rid, _Q_A_1, _CTX_DEF, True, "decode")
                for rid in ("r0_a", "r1_b", "r1_c", "r0_d")
            ),
        ),
    )
    dp_swap_0 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_a", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_b", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    dp_swap_1 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r1_a", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r0_b", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    pad_1 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_THREE,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_a", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_b", _Q_A_1, _CTX_ALT, True, "decode"),
                RequestView.create("r1_p", _Q_B_1, 0, False, "decode", padding=True),
            ),
        ),
    )
    pad_0 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_THREE,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_a", _Q_A_0, _CTX_DEF, True, "decode"),
                RequestView.create("r1_b", _Q_A_1, _CTX_ALT, True, "decode"),
                RequestView.create("r0_p", _Q_B_1, 0, False, "decode", padding=True),
            ),
        ),
    )
    pq_widened = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_a", _Q_A_0, _CTX_DEF, True, "decode", padded_q_len=_Q_PAD_LEN),
                RequestView.create("r1_b", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    gen_two = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEF,
            request_views=(
                RequestView.create("r0_a", _Q_A_0, _CTX_DEF, True, "decode", state_generation=_STATE_GEN_TWO),
                RequestView.create("r1_b", _Q_A_1, _CTX_ALT, True, "decode"),
            ),
        ),
    )
    ver_one = resolve_step(sc_dp2, DecodeRequest(bs=2, ctx=_CTX_DEF, request_views=dp_swap_0.request_views), state_version=_STATE_VER_ONE)
    ver_two = resolve_step(sc_dp2, DecodeRequest(bs=2, ctx=_CTX_DEF, request_views=dp_swap_0.request_views), state_version=_STATE_VER_TWO)

    evaluator = FrontendCounterfactualEvaluator()
    steps = (plain, rewritten, dp_swap_0, dp_swap_1, pad_1, pad_0, pq_widened, gen_two, ver_one, ver_two)
    for step in steps:
        _assert_matches_cold(evaluator, step)

    assert len(evaluator._base_cache) == len(steps)
