# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit contracts for B2 first-class ``StepIdentity`` and boundary DP placement."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.resolve import deployment as static_resolution
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.step import StepIdentity, resolve_step_request
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RequestView,
    RuntimeEnv,
    SimulationSpec,
    VerifyRequest,
)

_NUM_DEVICES_DP2 = 2
_HIDDEN_SIZE = 1024
_INTERMEDIATE_SIZE = 2048
_NUM_LAYERS = 4
_NUM_HEADS = 8
_NUM_KV_HEADS = 2
_HEAD_DIM = 128
_VOCAB_SIZE = 32000

_Q_HIGH = 128
_Q_LOW = 32
_Q_MID_A = 144
_Q_MID_B = 16
_Q_PAD = 160
_CTX_DEFAULT = 128
_CTX_LOW = 32
_CTX_HIGH = 256
_BATCH_FOUR = 4
_PROPOSAL_SHORT = 3
_PROPOSAL_LONG = 5
_STATE_GEN_TWO = 2
_STATE_VER_ONE = 1
_STATE_VER_TWO = 2

_SIX_DISTINCT = 6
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


def _scenario(*, dp: int = 1, graph_capture: str = "full"):
    spec = SimulationSpec(
        model="qwen3_b2_unit",
        hardware=HardwareTarget(sku="Ascend910B4", num_devices=dp),
        parallel=ParallelSpec(tp=1, dp=dp, pp=1),
        env=RuntimeEnv(stack="vllm_ascend"),
        opt=OptimizationSpec(graph_capture=graph_capture),
    ).with_model(_INLINE_QWEN3_4L)
    return resolve_scenario(spec)


def test_boundary_only_replica_parsing_and_no_deployment_guessing() -> None:
    """``r{replica}_`` prefixes resolve once at the step boundary; bridge never re-guesses."""
    assert not hasattr(static_resolution, "_parse_view_replica")
    assert not hasattr(static_resolution, "_distribute_requests_by_replica")

    sc_dp2 = _scenario(dp=_NUM_DEVICES_DP2)
    plain_views = tuple(
        RequestView.create(rid, _Q_LOW, _CTX_DEFAULT, False, "prefill")
        for rid in ("a", "b", "c", "d")
    )
    prefixed_views = tuple(
        RequestView.create(rid, _Q_LOW, _CTX_DEFAULT, False, "prefill")
        for rid in ("r0_a", "r1_b", "r1_c", "r0_d")
    )

    step_plain = resolve_step(sc_dp2, PrefillRequest(bs=_BATCH_FOUR, prompt_len=_Q_LOW, request_views=plain_views))
    step_prefixed = resolve_step(
        sc_dp2,
        PrefillRequest(bs=_BATCH_FOUR, prompt_len=_Q_LOW, request_views=prefixed_views),
    )

    assert [v.request_id for v in step_plain.requests_by_replica[0][1]] == ["a", "c"]
    assert [v.request_id for v in step_plain.requests_by_replica[1][1]] == ["b", "d"]
    assert [v.request_id for v in step_prefixed.requests_by_replica[0][1]] == ["r0_a", "r0_d"]
    assert [v.request_id for v in step_prefixed.requests_by_replica[1][1]] == ["r1_b", "r1_c"]
    assert step_plain.resolved_digest != step_prefixed.resolved_digest
    assert step_plain.step_identity != step_prefixed.step_identity

    step_request = resolve_step_request(step_prefixed)
    assert [v.request_id for v in dict(step_request.requests_by_replica)[0]] == ["r0_a", "r0_d"]
    assert [v.request_id for v in dict(step_request.requests_by_replica)[1]] == ["r1_b", "r1_c"]
    assert step_request.workload_profile_sha256 == step_prefixed.resolved_digest

    with pytest.raises(ModelingError, match="resolved_step_missing_explicit_dp_placement"):
        resolve_step_request(replace(step_prefixed, requests_by_replica=()))


def test_step_identity_tracks_all_first_class_step_facts() -> None:
    """Every B2 dimension changes ``StepIdentity`` and ``resolved_digest``."""
    sc_dp1 = _scenario(dp=1)
    sc_dp2 = _scenario(dp=_NUM_DEVICES_DP2)
    sc_eager = _scenario(dp=1, graph_capture="eager")

    # 1. Ordered requests with identical sum and max differ in DP=1
    step_ab = resolve_step(
        sc_dp1,
        PrefillRequest(
            bs=2,
            prompt_len=_Q_HIGH,
            request_views=(
                RequestView.create("req_a", _Q_HIGH, 0, False, "prefill"),
                RequestView.create("req_b", _Q_LOW, 0, False, "prefill"),
            ),
        ),
    )
    step_ba = resolve_step(
        sc_dp1,
        PrefillRequest(
            bs=2,
            prompt_len=_Q_HIGH,
            request_views=(
                RequestView.create("req_b", _Q_LOW, 0, False, "prefill"),
                RequestView.create("req_a", _Q_HIGH, 0, False, "prefill"),
            ),
        ),
    )
    assert isinstance(step_ab.step_identity, StepIdentity)
    assert step_ab.step_identity != step_ba.step_identity
    assert step_ab.resolved_digest != step_ba.resolved_digest

    # 2. Identical total/max tokens with swapped DP placement differ in per-rank vectors & identity
    dp_r0_heavy = resolve_step(
        sc_dp2,
        PrefillRequest(
            bs=2,
            prompt_len=_Q_HIGH,
            request_views=(
                RequestView.create("r0_a", _Q_HIGH, 0, False, "prefill"),
                RequestView.create("r1_b", _Q_LOW, 0, False, "prefill"),
            ),
        ),
    )
    dp_r1_heavy = resolve_step(
        sc_dp2,
        PrefillRequest(
            bs=2,
            prompt_len=_Q_HIGH,
            request_views=(
                RequestView.create("r1_a", _Q_HIGH, 0, False, "prefill"),
                RequestView.create("r0_b", _Q_LOW, 0, False, "prefill"),
            ),
        ),
    )
    assert dp_r0_heavy.per_rank_valid_tokens == (_Q_HIGH, _Q_LOW)
    assert dp_r1_heavy.per_rank_valid_tokens == (_Q_LOW, _Q_HIGH)
    assert dp_r0_heavy.step_identity != dp_r1_heavy.step_identity
    assert dp_r0_heavy.resolved_digest != dp_r1_heavy.resolved_digest

    # 3. Padding flag placement and padded_q_len distinguish valid vs allocated rows per rank
    pad_r1 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_FOUR,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("r0_a", _Q_HIGH, _CTX_DEFAULT, True, "decode"),
                RequestView.create("r1_b", _Q_LOW, _CTX_DEFAULT, True, "decode"),
                RequestView.create("r1_p", _Q_MID_B, 0, False, "decode", padding=True),
            ),
        ),
    )
    pad_r0 = resolve_step(
        sc_dp2,
        DecodeRequest(
            bs=_BATCH_FOUR,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("r0_a", _Q_HIGH, _CTX_DEFAULT, True, "decode"),
                RequestView.create("r1_b", _Q_LOW, _CTX_DEFAULT, True, "decode"),
                RequestView.create("r0_p", _Q_MID_B, 0, False, "decode", padding=True),
            ),
        ),
    )
    assert pad_r1.active_tokens == _Q_HIGH + _Q_LOW
    assert pad_r0.active_tokens == _Q_HIGH + _Q_LOW
    assert pad_r1.per_rank_valid_tokens == (_Q_HIGH, _Q_LOW)
    assert pad_r1.per_rank_allocated_tokens == (_Q_HIGH, _Q_LOW + _Q_MID_B)
    assert pad_r0.per_rank_allocated_tokens == (_Q_HIGH + _Q_MID_B, _Q_LOW)
    assert pad_r1.step_identity != pad_r0.step_identity
    assert pad_r1.resolved_digest != pad_r0.resolved_digest

    pq_base = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_DEFAULT, True, "decode", padded_q_len=_Q_HIGH),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
    )
    pq_widened = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_DEFAULT, True, "decode", padded_q_len=_Q_PAD),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
    )
    assert pq_base.per_rank_valid_tokens == (_Q_HIGH + _Q_LOW,)
    assert pq_widened.per_rank_valid_tokens == (_Q_HIGH + _Q_LOW,)
    assert pq_base.per_rank_allocated_tokens == (_Q_HIGH + _Q_LOW,)
    assert pq_widened.per_rank_allocated_tokens == (_Q_PAD + _Q_LOW,)
    assert pq_base.step_identity != pq_widened.step_identity
    assert pq_base.resolved_digest != pq_widened.resolved_digest

    # 4. Context, state_generation, state_version, speculation verify width, and capture mode
    ctx_changed = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_HIGH,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_HIGH, True, "decode", padded_q_len=_Q_HIGH),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
    )
    gen_changed = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create(
                    "x0",
                    _Q_HIGH,
                    _CTX_DEFAULT,
                    True,
                    "decode",
                    padded_q_len=_Q_HIGH,
                    state_generation=_STATE_GEN_TWO,
                ),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
    )
    ver_one = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_DEFAULT, True, "decode", padded_q_len=_Q_HIGH),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
        state_version=_STATE_VER_ONE,
    )
    ver_two = resolve_step(
        sc_dp1,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_DEFAULT, True, "decode", padded_q_len=_Q_HIGH),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
        state_version=_STATE_VER_TWO,
    )
    eager_step = resolve_step(
        sc_eager,
        DecodeRequest(
            bs=2,
            ctx=_CTX_DEFAULT,
            request_views=(
                RequestView.create("x0", _Q_HIGH, _CTX_DEFAULT, True, "decode", padded_q_len=_Q_HIGH),
                RequestView.create("x1", _Q_LOW, _CTX_LOW, True, "decode", padded_q_len=_Q_LOW),
            ),
        ),
    )
    spec_short = resolve_step(sc_dp1, VerifyRequest(bs=2, ctx=_CTX_DEFAULT, proposal_tokens=_PROPOSAL_SHORT))
    spec_long = resolve_step(sc_dp1, VerifyRequest(bs=2, ctx=_CTX_DEFAULT, proposal_tokens=_PROPOSAL_LONG))

    distinct_digests = {
        pq_base.resolved_digest,
        ctx_changed.resolved_digest,
        gen_changed.resolved_digest,
        ver_one.resolved_digest,
        ver_two.resolved_digest,
        eager_step.resolved_digest,
    }
    assert len(distinct_digests) == _SIX_DISTINCT
    assert spec_short.step_identity != spec_long.step_identity
    assert spec_short.resolved_digest != spec_long.resolved_digest
    assert canonical_sha256((pq_base.step_identity,)) != canonical_sha256((gen_changed.step_identity,))
    assert len({pq_base.step_identity.identity_sha256, gen_changed.step_identity.identity_sha256}) == 2
