# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent shape ledgers for the cold-L2 Ascend 950DT audit.

DeepSeek timings and dimensions: https://github.com/deepseek-ai/DeepGEMM-Ascend
README (fd5d22d), CANN 9.20. Qwen4 timings come from Track 2/4 and
the v3 paired 32-request indexer replay. They enter scoring only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import ceil
from random import Random

import pytest
from mindie_agent.sim.api import (
    ContractionStage,
    FormulaKernelSpec,
    FormulaStage,
    FormulaTensorSpec,
    RooflineScorecard,
    VectorStage,
    evaluate_formula_kernel,
    score_measured_kernel,
)
from mindie_agent.sim.ir.bindings import ModelingError

pytestmark = pytest.mark.tier0
_SKU = "Ascend950DT_9582"
Tensor = FormulaTensorSpec


def _dense(m: int, n: int, k: int, activation: str, weight: str) -> FormulaKernelSpec:
    return FormulaKernelSpec.from_math(
        f"{activation} x {weight} {m}x{n}x{k}",
        inputs=(Tensor("x", (m, k), activation),),
        weights=(Tensor("w", (n, k), weight),),
        outputs=(Tensor("y", (m, n), "bf16"),),
        stages=(ContractionStage(("x", "w"), "y", "mk,nk->mn", tile_m=128, tile_n=128),),
    )


def _hc_prenorm() -> FormulaKernelSpec:
    m, n, k = 8192, 24, 28672
    return FormulaKernelSpec.from_math(
        "HC prenorm",
        inputs=(Tensor("x", (m, k), "bf16"),),
        weights=(Tensor("w", (n, k), "fp32"),),
        outputs=(Tensor("projection", (m, n), "fp32"), Tensor("norm2", (m,), "fp32")),
        intermediates=(Tensor("square", (m, k), "fp32"),),
        stages=(
            ContractionStage(("x", "w"), "projection", "mk,nk->mn", precision="hf32"),
            VectorStage("elementwise", ("x", "x"), "square"),
            VectorStage("reduce_sum", ("square",), "norm2"),
        ),
    )


def _mqa(dtype: str = "mxfp8") -> FormulaKernelSpec:
    queries, keys, heads, dim = 4096, 8192, 32, 128
    # Query i attends to keys [0, keys-queries+i). ReLU is a FIX epilogue.
    return FormulaKernelSpec.from_math(
        f"MQA prefill {dtype}", inputs=(Tensor("q", (queries, heads, dim), dtype),
                               Tensor("kv", (keys, dim), dtype)),
        weights=(Tensor("gate", (queries, 1, heads), "bf16"),),
        intermediates=(Tensor("scores", (queries, keys, heads), "bf16"),),
        outputs=(Tensor("logits", (queries, keys), "bf16"),),
        stages=(
            ContractionStage(("q", "kv"), "scores", "qhd,kd->qkh", causal="exclusive", epilogue="relu"),
            VectorStage("reduce_sum", ("scores", "gate"), "logits"),
        ),
    )


def _uniform_routes(tokens: int, experts: int, selected: int, ep: int) -> tuple[int, ...]:
    """Reproducible sampling without replacement. Preserve exactly T * selected assignments per rank."""
    rng = Random(0)
    counts = [0] * (experts // ep)
    for _ in range(tokens):
        # Independent permutations per EP peer. Every rank owns experts // EP weights.
        for expert in rng.sample(range(len(counts)), selected):
            counts[expert] += 1
    return tuple(counts)


def _moe(tokens: int, experts: int, *, hidden: int = 7168, ff: int = 3072) -> FormulaKernelSpec:
    ep, top_k = 8, 6
    local = experts // ep
    rows = tokens * top_k
    # A saturated, balanced expert sweep and an explicit finite-sample decode
    # routing hypothesis. Timings never enter either distribution.
    routes = ((rows // local,) * local if rows % local == 0 and rows // local >= 128
              else _uniform_routes(tokens, experts, top_k, ep))
    return FormulaKernelSpec.from_math(
        f"MegaMoE {experts}E/EP{ep} H={hidden} T={tokens}",
        inputs=(Tensor("routed", (rows, hidden), "mxfp8"), Tensor("shared", (tokens, hidden), "mxfp8")),
        weights=(
            Tensor("up", (local, 2 * ff, hidden), "mxfp4"), Tensor("down", (local, hidden, ff), "mxfp4"),
            Tensor("shared_up", (2 * ff, hidden), "mxfp8"), Tensor("shared_down", (hidden, ff), "mxfp8"),
        ),
        intermediates=(
            Tensor("gate_up", (rows, 2 * ff), "bf16"), Tensor("activated", (rows, ff), "bf16"),
            Tensor("quantized", (rows, ff), "mxfp8"), Tensor("s_gate_up", (tokens, 2 * ff), "bf16"),
            Tensor("s_activated", (tokens, ff), "bf16"), Tensor("s_quantized", (tokens, ff), "mxfp8"),
        ),
        outputs=(Tensor("routed_out", (rows, hidden), "bf16"), Tensor("shared_out", (tokens, hidden), "bf16")),
        stages=(
            ContractionStage(("routed", "up"), "gate_up", "mk,enk->mn", tile_m=128, tile_n=128,
                             expert_token_distribution=routes),
            VectorStage("silu_mul", ("gate_up",), "activated"),
            VectorStage("quantize_mxfp8", ("activated",), "quantized"),
            ContractionStage(("quantized", "down"), "routed_out", "mk,enk->mn", tile_m=128, tile_n=128,
                             expert_token_distribution=routes),
            ContractionStage(("shared", "shared_up"), "s_gate_up", "mk,nk->mn", tile_m=128, tile_n=128),
            VectorStage("silu_mul", ("s_gate_up",), "s_activated"),
            VectorStage("quantize_mxfp8", ("s_activated",), "s_quantized"),
            ContractionStage(("s_quantized", "shared_down"), "shared_out", "mk,nk->mn", tile_m=128, tile_n=128),
        ),
        cross_core_barriers=2,
        # Remote FP8 dispatch and BF16 return, averaged across peers on the EP fabric.
        link_bytes=(ep - 1) / ep * rows * hidden * (1 + 2), link_tier="d2d_superpod",
    )


def _qwen_moe(active: int, tokens: int = 96) -> FormulaKernelSpec:
    """Per-die routed + shared branch, with an explicit GM boundary for post-weighted combine."""
    hidden, ff, expert_count, top_k = 2048, 512, 256, 8
    rows = tokens * top_k
    routes = tuple(rows // active + int(e < rows % active) for e in range(active))
    # The GM fan-out presents gathered quantized rows. The producer writes
    # one BF16 result per route and the ordered combine rereads that buffer.
    return FormulaKernelSpec.from_math(
        f"Qwen4 d{tokens} {active} active",
        inputs=(
            Tensor("x", (tokens, hidden), "bf16"), Tensor("dispatch", (rows, hidden), "mxfp8"),
            Tensor("combine_in", (tokens, top_k, hidden), "bf16", port="routes", version=1),
            Tensor("coeff", (tokens, top_k, 1), "fp32"),
        ),
        weights=(
            Tensor("router", (expert_count, hidden), "bf16"), Tensor("gate", (1, hidden), "bf16"),
            Tensor("w1", (expert_count, 2 * ff, hidden), "mxfp4"),
            Tensor("w2", (expert_count, hidden, ff), "mxfp4"),
            Tensor("s1", (2 * ff, hidden), "bf16"), Tensor("s2", (hidden, ff), "bf16"),
        ),
        outputs=(
            Tensor("prob", (tokens, top_k), "fp32"), Tensor("y", (tokens, hidden), "bf16"),
            Tensor("routed", (rows, hidden), "bf16", port="routes"),
        ),
        intermediates=(
            Tensor("logits", (tokens, expert_count), "fp32"), Tensor("soft", (tokens, expert_count), "fp32"),
            Tensor("up", (rows, 2 * ff), "bf16"), Tensor("mid", (rows, ff), "bf16"),
            Tensor("q", (rows, ff), "mxfp8"), Tensor("s_gate", (tokens, 1), "bf16"),
            Tensor("s_up", (tokens, 2 * ff), "bf16"), Tensor("s_mid", (tokens, ff), "bf16"),
            Tensor("shared", (tokens, hidden), "bf16"), Tensor("combined", (tokens, hidden), "fp32"),
        ),
        stages=(
            ContractionStage(("x", "router"), "logits", "mk,nk->mn"),
            VectorStage("softmax", ("logits",), "soft"), VectorStage("topk", ("soft",), "prob"),
            ContractionStage(("dispatch", "w1"), "up", "mk,enk->mn", expert_token_distribution=routes),
            VectorStage("silu_mul", ("up",), "mid"), VectorStage("quantize_mxfp8", ("mid",), "q"),
            ContractionStage(("q", "w2"), "routed", "mk,enk->mn", expert_token_distribution=routes),
            ContractionStage(("x", "gate"), "s_gate", "mk,nk->mn"),
            ContractionStage(("x", "s1"), "s_up", "mk,nk->mn"),
            VectorStage("silu_mul", ("s_up",), "s_mid"),
            ContractionStage(("s_mid", "s2"), "shared", "mk,nk->mn"),
            VectorStage("reduce_sum", ("combine_in", "coeff"), "combined", axis=1),
            VectorStage("elementwise", ("shared", "s_gate", "combined"), "y", ops_per_element=2),
        ),
        cross_core_barriers=2,
    )


def _gdn() -> FormulaKernelSpec:
    batch, key_heads, value_heads, dim = 96, 16, 32, 128
    groups = value_heads // key_heads
    base = (batch, key_heads, groups)
    state = (*base, dim, dim)
    row = (*base, dim, 1)
    return FormulaKernelSpec.from_math(
        "Qwen4 GDN state",
        inputs=(
            Tensor("state", state, "bf16"), Tensor("decay", (*base, 1, 1), "fp32"),
            Tensor("k", (batch, key_heads, 1, 1, dim), "bf16"), Tensor("v", row, "bf16"),
            Tensor("beta", (*base, 1, 1), "fp32"), Tensor("q", (batch, key_heads, 1, 1, dim), "bf16"),
        ),
        intermediates=(
            Tensor("decayed", state, "fp32"), Tensor("pred", row, "fp32"), Tensor("delta", row, "fp32"),
        ),
        outputs=(Tensor("updated", state, "bf16"), Tensor("y", row, "bf16")),
        stages=(
            VectorStage("elementwise", ("state", "decay"), "decayed"),
            VectorStage("reduce_sum", ("decayed", "k"), "pred"),
            VectorStage("elementwise", ("v", "pred", "beta"), "delta", ops_per_element=2),
            VectorStage("elementwise", ("decayed", "k", "delta"), "updated", ops_per_element=2),
            VectorStage("reduce_sum", ("updated", "q"), "y"),
        ),
    )


@dataclass(frozen=True, slots=True)
class _Case:
    spec: FormulaKernelSpec
    measured_us: float
    saturated: bool = False


def audit_cases() -> tuple[_Case, ...]:
    return (
        _Case(_dense(4096, 7168, 16384, "mxfp4", "mxfp4"), 565.6, True),
        _Case(_dense(4096, 7168, 16384, "mxfp8", "mxfp4"), 1117.8, True),
        _Case(_dense(4096, 7168, 16384, "mxfp8", "mxfp8"), 1117.6, True),
        _Case(_dense(4096, 7168, 16384, "bf16", "bf16"), 2229.9, True),
        _Case(_moe(16384, 384), 17904.2, True),
        _Case(_hc_prenorm(), 136.7, True),
        _Case(_dense(128, 7168, 16384, "mxfp8", "mxfp8"), 54.8),
        _Case(_dense(128, 2112, 7168, "mxfp8", "mxfp8"), 15.0),
        _Case(_mqa(), 302.6),
        _Case(_moe(64, 96), 222.2),
        _Case(_qwen_moe(43), 80.5),
        _Case(_gdn(), 134.5),
    )


def _measure(spec: FormulaKernelSpec, duration: float) -> RooflineScorecard:
    return score_measured_kernel(evaluate_formula_kernel(spec, _SKU), duration)


@pytest.mark.parametrize("case", audit_cases(), ids=lambda c: c.spec.name)
def test_audit_physics(case: _Case) -> None:
    card = _measure(case.spec, case.measured_us)
    print("S5_OFFLINE", json.dumps(card.to_dict(), allow_nan=False, sort_keys=True))
    assert card.physics_consistent.value
    assert card.l_star_us <= case.measured_us * 1.02
    assert card.projected_us >= card.l_star_us > 0
    assert card.l_star_us == max(
        card.hbm_floor_us, card.cube_floor_us, card.vector_floor_us, card.fixpipe_floor_us,
        card.mte2_floor_us, card.mte3_floor_us, card.l2_floor_us, card.link_floor_us,
    )


@pytest.mark.parametrize("case", [case for case in audit_cases() if case.saturated], ids=lambda c: c.spec.name)
def test_saturated_accuracy(case: _Case) -> None:
    card = _measure(case.spec, case.measured_us)
    assert abs(card.projected_us / case.measured_us - 1) < 0.02


def test_valid_causal_rows_and_fix_epilogue_share_the_shallow_contraction_cut() -> None:
    spec = _mqa()
    pairs = sum(range(8192 - 4096, 8192))
    assert spec.fixpipe_bytes == pairs * 32 * 2
    assert spec.vector_ops_fp32 == pairs * (32 + 31)
    assert spec.matrix_flops == (("mxfp8", 2 * pairs * 32 * 128),)
    card = _measure(spec, 302.6)
    assert card.dominant_pipe == "fixpipe" and card.regime == "fixpipe_bound"
    assert card.l_star_us == card.fixpipe_floor_us <= 302.6
    assert card.verdict == "pass"


@pytest.mark.parametrize(("spec", "real"), (
    (_dense(128, 2112, 7168, "mxfp8", "mxfp8"), 15.0),
    (_dense(128, 7168, 16384, "mxfp8", "mxfp8"), 54.8),
    (_moe(64, 96), 222.2),
))
def test_cold_ramp_and_short_decode_projection(spec: FormulaKernelSpec, real: float) -> None:
    card = _measure(spec, real)
    assert 0.70 <= card.projected_us / real <= 1.30
    assert card.projected_hbm_us > card.hbm_floor_us
    assert card.aic_wave_ratio == pytest.approx(ceil(spec.num_aic_tiles / 32) * 32 / spec.num_aic_tiles)


def test_short_decode_load_skew_and_barriers() -> None:
    spec = _moe(64, 96)
    card = _measure(spec, 222.2)
    assert spec.cross_core_barriers == 2
    assert card.load_skew_ratio > 1 and card.barrier_us > 0
    assert card.l_star_us == pytest.approx(137.7, rel=0.05)


def test_read_dominated_hc_prenorm_does_not_pay_mixed_bandwidth_for_the_entire_input() -> None:
    card = _measure(_hc_prenorm(), 136.7)
    assert card.dominant_pipe == "hbm"
    assert card.read_bytes == 28672 * (8192 * 2 + 24 * 4)
    assert card.write_bytes == 8192 * (24 + 1) * 4
    assert card.hbm_read_us < card.l_star_us <= 136.7
    assert card.hbm_read_us > 0.99 * card.l_star_us


def test_qwen_d96_uses_integer_experts_and_exposes_real_headroom() -> None:
    # 43.4 distinct experts is a population mean. Mix neighboring integer ledgers.
    results = [evaluate_formula_kernel(_qwen_moe(n), _SKU) for n in (43, 44)]
    slow = [score_measured_kernel(result, 80.5) for result in results]
    fast = [score_measured_kernel(result, 35.0) for result in results]
    assert all(card.regime == "hbm_bound" for card in (*slow, *fast))
    assert all(card.verdict == "fail_below_bar" and card.observed_metric_name == "mbu" for card in slow)
    assert all(card.verdict == "pass" for card in fast)
    mean_floor = 0.6 * slow[0].l_star_us + 0.4 * slow[1].l_star_us
    assert mean_floor / 80.5 == pytest.approx(0.298, abs=0.01)
    assert 80.5 / mean_floor == pytest.approx(3.35, rel=0.04)
    assert mean_floor / 35 == pytest.approx(0.68, abs=0.02)


def _unseen(capacity: int) -> FormulaKernelSpec:
    shape = (257, 97)
    stages: tuple[FormulaStage, ...] = (
        VectorStage("rmsnorm", ("x",), "normalized"),
        VectorStage("quantize_mxfp4", ("normalized",), "packed"),
        ContractionStage(("packed", "w"), "y", "mk,nk->mn"),
    )
    return FormulaKernelSpec.from_math(
        "new normalized MX projection", inputs=(Tensor("x", shape, "bf16"),),
        weights=(Tensor("w", (71, 97), "mxfp4"),), outputs=(Tensor("y", (257, 71), "bf16"),),
        intermediates=(Tensor("normalized", shape, "fp32"), Tensor("packed", shape, "mxfp4")),
        stages=stages, sram_verified=False, die_sram_capacity_bytes=capacity,
    )


def test_unseen_fused_and_spilled_intermediates_charge_the_actual_mx_tail() -> None:
    working_set = 257 * (97 * 4 + 4 * 17)
    fused, spilled = _unseen(working_set), _unseen(working_set - 1)
    assert not any(t.hbm_resident for t in fused.intermediates)
    assert all(t.hbm_resident for t in spilled.intermediates)
    assert fused.sram_bytes_required == working_set
    fast, slow = (evaluate_formula_kernel(spec, _SKU) for spec in (fused, spilled))
    assert fast.read_bytes == 257 * 97 * 2 + 71 * 4 * 17
    assert fast.write_bytes == 257 * 71 * 2
    assert slow.spill_bytes == slow.read_bytes - fast.read_bytes == slow.write_bytes - fast.write_bytes == working_set
    assert "SRAM overflow" in slow.diagnostics[0] and "packed" in slow.diagnostics[0]
    assert fast.abi_signature_id != slow.abi_signature_id
    with pytest.raises(ModelingError, match="sram_overflow"):
        evaluate_formula_kernel(replace(spilled, spill_on_sram_overflow=False), _SKU)


def _grouped(groups: int, rows: int, n: int, k: int) -> FormulaKernelSpec:
    return FormulaKernelSpec.from_math(
        f"M-grouped {groups}x{rows}x{n}x{k}",
        inputs=(Tensor("x", (groups, rows, k), "mxfp8"),),
        weights=(Tensor("w", (groups, n, k), "mxfp4"),),
        outputs=(Tensor("y", (groups, rows, n), "bf16"),),
        stages=(ContractionStage(("x", "w"), "y", "emk,enk->emn", active_groups=groups,
                                 tile_m=128, tile_n=128),),
    )


def _mqa_decode(dtype: str) -> FormulaKernelSpec:
    # The paged test samples 3..7 query rows per request. Use the mean
    # geometry for both formats, with a single KV read per request.
    batch, queries, keys, heads, width = 256, 5, 8192, 32, 128
    return FormulaKernelSpec.from_math(
        f"paged MQA decode {dtype}",
        inputs=(Tensor("q", (batch, queries, heads, width), dtype), Tensor("kv", (batch, keys, width), dtype)),
        weights=(Tensor("weight", (batch, queries, 1, heads), "bf16"),),
        intermediates=(Tensor("scores", (batch, queries, keys, heads), "bf16"),),
        outputs=(Tensor("logits", (batch, queries, keys), "bf16"),),
        stages=(ContractionStage(("q", "kv"), "scores", "bqhd,bkd->bqkh", epilogue="relu"),
                VectorStage("reduce_sum", ("scores", "weight"), "logits")),
    )


def _qsa_li(context: int) -> FormulaKernelSpec:
    # Matched Qwen4 indexer replay. Each request reuses its own BF16
    # compressed keys over three queries. The selection work is an explicit
    # tournament-tree hypothesis, not a claim about the vendor implementation.
    batch, rows, heads, width, top_k = 32, 3, 4, 128, 512
    groups = context // 4
    return FormulaKernelSpec.from_math(
        f"Qwen4 QSA indexer {batch}x{rows} context {context}",
        inputs=(Tensor("q", (batch, rows, heads, width), "bf16"),
                Tensor("k", (batch, groups, width), "bf16")),
        weights=(Tensor("weight", (batch, rows, 1, heads), "fp32"),),
        intermediates=(Tensor("products", (batch, rows, groups, heads), "fp32"),
                       Tensor("scores", (batch, rows, groups), "fp32")),
        outputs=(Tensor("indices", (batch, rows, top_k), "int32"),),
        stages=(
            ContractionStage(("q", "k"), "products", "bqhd,bkd->bqkh", epilogue="relu"),
            VectorStage("reduce_sum", ("products", "weight"), "scores"),
            VectorStage("topk", ("scores",), "indices", topk_method="tournament"),
        ),
    )


def _additional_cases() -> tuple[_Case, ...]:
    # Remaining published FP8 inference and M-grouped geometries. Only the
    # named audit subset above is subject to the saturated accuracy bar.
    return (
        _Case(_dense(128, 576, 7168, "mxfp8", "mxfp8"), 10.1),
        _Case(_dense(128, 24576, 1536, "mxfp8", "mxfp8"), 20.6),
        _Case(_dense(128, 32768, 512, "mxfp8", "mxfp8"), 10.4),
        _Case(_dense(128, 4096, 7168, "mxfp8", "mxfp8"), 19.0),
        _Case(_dense(128, 7168, 2048, "mxfp8", "mxfp8"), 10.1),
        _Case(_dense(4096, 2112, 7168, "mxfp8", "mxfp8"), 156.9),
        _Case(_dense(4096, 576, 7168, "mxfp8", "mxfp8"), 54.6),
        _Case(_dense(4096, 24576, 1536, "mxfp8", "mxfp8"), 362.2),
        _Case(_dense(4096, 32768, 512, "mxfp8", "mxfp8"), 164.3),
        _Case(_dense(4096, 4096, 7168, "mxfp8", "mxfp8"), 282.9),
        _Case(_dense(4096, 7168, 2048, "mxfp8", "mxfp8"), 143.4),
        _Case(_grouped(4, 8192, 6144, 7168), 3722.4),
        _Case(_grouped(4, 8192, 7168, 3072), 1778.0),
        _Case(_grouped(4, 8192, 4096, 4096), 1356.1),
        _Case(_grouped(4, 8192, 4096, 2048), 680.6),
        _Case(_grouped(8, 4096, 6144, 7168), 3689.4),
        _Case(_grouped(8, 4096, 7168, 3072), 1778.9),
        _Case(_grouped(8, 4096, 4096, 4096), 1356.5),
        _Case(_grouped(8, 4096, 4096, 2048), 681.0),
        _Case(_mqa("mxfp4"), 277.4),
        _Case(_mqa_decode("mxfp8"), 150.9),
        _Case(_mqa_decode("mxfp4"), 124.2),
        _Case(_moe(64, 96, hidden=5120, ff=2304), 138.7),
        _Case(_moe(256, 96, hidden=5120, ff=2304), 225.5),
        _Case(_moe(4096, 384, hidden=5120, ff=2304), 2567.7),
        _Case(_moe(16384, 384, hidden=5120, ff=2304), 9768.6),
        _Case(_moe(256, 96), 359.2),
        _Case(_moe(4096, 384), 4600.7),
        _Case(_qsa_li(16384), 23.614),
        _Case(_qsa_li(131072), 176.872),
    )


@pytest.mark.parametrize("case", _additional_cases(), ids=lambda c: c.spec.name)
def test_extended_unseen_cases(case: _Case) -> None:
    card = _measure(case.spec, case.measured_us)
    print("S5_EXTENDED", json.dumps(card.to_dict(), allow_nan=False, sort_keys=True))
    assert 0 < card.l_star_us <= case.measured_us * 1.02 and card.physics_consistent.value
    assert card.projected_us >= card.l_star_us
    assert card.compulsory_hbm_bytes > 0 and card.mbu.value > 0


def test_evidence_free_d192_remains_unmeasured_across_route_counts() -> None:
    # No paired d192 duration or active expert count was supplied.
    cards = [score_measured_kernel(evaluate_formula_kernel(_qwen_moe(active, tokens=192), _SKU))
             for active in (43, 86, 256)]
    assert all(c.verdict == "unmeasured" and c.regime == "hbm_bound" for c in cards)
    assert cards[0].read_bytes < cards[1].read_bytes < cards[2].read_bytes
    assert len({card.cube_flops for card in cards}) == 1
    assert cards[0].l_star_us < cards[1].l_star_us < cards[2].l_star_us
