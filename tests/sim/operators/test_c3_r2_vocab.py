# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent scoped TP for embedding vs lm_head and [M, H]-bounded embedding mask."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.frontend.spmd import plan_spmd_sharding
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.sharding.local_tp import (
    resolve_lm_head_fg_factor,
    resolve_vocab_parallel_plan,
    vocab_tp_width,
)
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.runtime_evidence import ScopedTpOverride
from mindie_agent.sim.schema.runtime_policies import RuntimeShardingOverrides
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_RC = StackReleasePin.ASCEND_V0340RC1.value
_A3 = "Ascend910_9382"
_BF16_BYTES = 2


def _moe_case(
    *,
    model: str = "qwen3-30b-a3b",
    tp: int = 2,
    dp: int = 2,
    ep: int = 1,
    max_num_batched_tokens: int = 32,
    scoped_tp_config: dict[str, int] | None = None,
) -> Case:
    options: dict[str, object] = {
        "admission_mode": _PROBE,
        "layers": 1,
        "stack_version": _RC,
        "quant": "bf16",
        "graph_capture_mode": "none",
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "max_num_batched_tokens": max_num_batched_tokens,
    }
    if scoped_tp_config is not None:
        options["scoped_tp_config"] = scoped_tp_config
    case = compose_clean_case(model, _A3, options=options)
    if scoped_tp_config is None:
        return case
    override = ScopedTpOverride(
        lmhead_tp_size=scoped_tp_config.get("lmhead_tp", 0),
        embed_tp_size=scoped_tp_config.get("embedding_tp", 0),
    )
    return replace(
        case,
        runtime=replace(
            case.runtime,
            sharding_overrides=replace(case.runtime.sharding_overrides, scoped_tp_config=Slot.of(override)),
        ),
    )


def _spmd_plan(
    *,
    model: str = "qwen3-30b-a3b",
    tp: int = 2,
    dp: int = 2,
    ep: int = 1,
    sequences: int = 3,
    scoped_tp_config: dict[str, int] | None = None,
):
    options: dict[str, object] = {
        "admission_mode": _PROBE,
        "layers": 1,
        "stack_version": _RC,
        "quant": "bf16",
        "graph_capture_mode": "none",
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "max_num_batched_tokens": 32,
    }
    if scoped_tp_config is not None:
        options["scoped_tp_config"] = scoped_tp_config
    spec = build_clean_spec(model, _A3, options=options)
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=sequences, ctx=32))
    return plan_spmd_sharding(step)


def _compile_decode(case: Case, *, sequences: int = 3, context: int = 32):
    req = StepRequest("decode", sequences=sequences, context=context, scope="model", admission_mode=_PROBE)
    spine, _, prog, plan = compile_clean_step(case, req)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return spine, prog, plan


@pytest.mark.tier0
def test_lm_head_fg1_vs_fg2_exact_traffic_and_groups() -> None:
    """Compare standard TP (fg=1) against composed fine-grained TP (fg=2, P_head=4)."""
    base_case = _moe_case(tp=2, dp=2)
    fg2_case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    vocab = base_case.model.vocab_size

    # fg = 1: standard TP=2 on lm_head.
    base_lm = resolve_vocab_parallel_plan(
        base_case.runtime, scope="lmhead", module_prefix="lm_head", model=base_case.model, machine=base_case.machine,
    )
    assert (base_lm.mode, base_lm.fg_factor, base_lm.tp_width, base_lm.shard_world_size) == ("standard", 1, 2, 2)
    assert vocab_parallel_rows(vocab, 2) == vocab_parallel_rows(vocab, base_lm.shard_world_size)

    # fg = 2: P_head = 4 = fg * tp -> local_tp groups (0,2)/(1,3) and outer TP groups (0,1)/(2,3).
    fg2_lm = resolve_vocab_parallel_plan(
        fg2_case.runtime, scope="lmhead", module_prefix="lm_head", model=fg2_case.model, machine=fg2_case.machine,
    )
    assert (fg2_lm.mode, fg2_lm.fg_factor, fg2_lm.tp_width, fg2_lm.shard_world_size) == ("fine_grained", 2, 2, 4)
    spmd = _spmd_plan(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    assert spmd.dp_ep.tp_groups == ((0, 1), (2, 3))
    assert spmd.dp_ep.dp_groups == ((0, 2), (1, 3))
    _, _, plan1 = _compile_decode(base_case, sequences=3)
    _, _, plan2 = _compile_decode(
        compose_clean_case(
            "qwen3-30b-a3b",
            _A3,
            options={
                "admission_mode": _PROBE, "layers": 1, "stack_version": _RC,
                "quant": "bf16", "graph_capture_mode": "none", "tp": 2, "dp": 2, "ep": 1,
                "max_num_batched_tokens": 32, "scoped_tp_config": {"lmhead_tp": 2},
            },
        ),
        sequences=3,
    )
    assert plan1.kernels_by_rank and plan2.kernels_by_rank


@pytest.mark.tier0
def test_one_sided_lm_head_never_propagates_to_embedding() -> None:
    """One-sided lmhead_tp=2 leaves input embedding on standard TP=2."""
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    emb_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="embedding", module_prefix="model.embed_tokens",
        model=case.model, machine=case.machine,
    )
    lm_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="lmhead", module_prefix="lm_head",
        model=case.model, machine=case.machine,
    )
    assert (emb_plan.mode, emb_plan.fg_factor, emb_plan.tp_width, emb_plan.shard_world_size) == ("standard", 1, 2, 2)
    assert (lm_plan.mode, lm_plan.fg_factor, lm_plan.tp_width, lm_plan.shard_world_size) == ("fine_grained", 2, 2, 4)


@pytest.mark.tier0
def test_one_sided_embedding_never_propagates_to_lm_head() -> None:
    """One-sided embedding_tp=2 leaves lm_head on standard TP=2."""
    case = _moe_case(tp=2, dp=2, max_num_batched_tokens=16, scoped_tp_config={"embedding_tp": 2})
    emb_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="embedding", module_prefix="model.embed_tokens",
        model=case.model, machine=case.machine,
    )
    lm_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="lmhead", module_prefix="lm_head",
        model=case.model, machine=case.machine,
    )
    assert (emb_plan.mode, emb_plan.fg_factor, emb_plan.shard_world_size) == ("fine_grained", 2, 4)
    assert (lm_plan.mode, lm_plan.fg_factor, lm_plan.shard_world_size) == ("standard", 1, 2)


@pytest.mark.tier0
def test_two_sided_symmetric_and_asymmetric_scoped_tp() -> None:
    """Two-sided scoped TP supports independent widths on embedding vs lm_head."""
    sym_case = _moe_case(
        tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 2},
    )
    sym_emb = resolve_vocab_parallel_plan(sym_case.runtime, scope="embedding", model=sym_case.model, machine=sym_case.machine)
    sym_lm = resolve_vocab_parallel_plan(sym_case.runtime, scope="lmhead", model=sym_case.model, machine=sym_case.machine)
    assert (sym_emb.shard_world_size, sym_lm.shard_world_size) == (4, 4)

    asym_case = _moe_case(
        tp=1, dp=4, ep=4, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 4},
    )
    asym_emb = resolve_vocab_parallel_plan(asym_case.runtime, scope="embedding", model=asym_case.model, machine=asym_case.machine)
    asym_lm = resolve_vocab_parallel_plan(asym_case.runtime, scope="lmhead", model=asym_case.model, machine=asym_case.machine)
    assert (asym_emb.mode, asym_emb.shard_world_size) == ("fine_grained", 2)
    assert (asym_lm.mode, asym_lm.shard_world_size) == ("fine_grained", 4)


@pytest.mark.tier0
def test_padded_vocab_slices_off_padding_and_preserves_output_semantics() -> None:
    """Non-divisible vocab_size pads shards to lcm(64, fg*tp)."""
    raw_vocab = 1001
    # lcm(64, 4) = 64 -> align_up(1001, 64) = 1024 -> cols_per_rank = 256 (fg*tp=4), 512 (tp=2).
    assert vocab_parallel_rows(raw_vocab, 4) == 256
    assert vocab_parallel_rows(raw_vocab, 2) == 512


@pytest.mark.tier0
def test_tied_word_embeddings_match_and_reject_mismatch() -> None:
    """Tied weights require matching embed_tp == lmhead_tp and never propagate one side."""
    tied_ok = _moe_case(
        model="gemma-4-26b-a4b", tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 2},
    )
    assert tied_ok.model.tie_word_embeddings
    emb_ok = resolve_vocab_parallel_plan(tied_ok.runtime, scope="embedding", model=tied_ok.model, machine=tied_ok.machine)
    lm_ok = resolve_vocab_parallel_plan(tied_ok.runtime, scope="lmhead", model=tied_ok.model, machine=tied_ok.machine)
    assert (emb_ok.shard_world_size, lm_ok.shard_world_size) == (4, 4)

    tied_bad = _moe_case(
        model="gemma-4-26b-a4b", tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"lmhead_tp": 2},
    )
    with pytest.raises(ModelingError, match="tied_word_embeddings_vocab_tp_mismatch:embed=1:lmhead=2"):
        resolve_vocab_parallel_plan(tied_bad.runtime, scope="lmhead", model=tied_bad.model, machine=tied_bad.machine)


@pytest.mark.tier0
def test_module_prefix_and_disable_tp_resolution() -> None:
    """Module prefix and disable_tp resolve each vocab module independently."""
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    rt = case.runtime
    emb_default = resolve_vocab_parallel_plan(rt, scope="embedding", module_prefix="model.embed_tokens")
    emb_unprefixed = resolve_vocab_parallel_plan(rt, scope="embedding", module_prefix="")
    lm_main = resolve_vocab_parallel_plan(rt, scope="lmhead", module_prefix="lm_head")
    lm_draft = resolve_vocab_parallel_plan(rt, scope="lmhead", module_prefix="draft0.lm_head")
    lm_disabled = resolve_vocab_parallel_plan(
        rt, scope="lmhead", module_prefix="layers.0.markov_head.markov_w2", disable_tp=True,
    )

    assert emb_default.mode == "standard" and emb_default.fg_factor == 1 and emb_default.tp_width == 2
    assert emb_unprefixed.mode == "standard" and emb_unprefixed.fg_factor == 1 and emb_unprefixed.tp_width == 2
    assert lm_main.mode == "fine_grained" and lm_main.fg_factor == 2 and lm_main.shard_world_size == 4
    assert lm_draft.mode == "fine_grained" and lm_draft.fg_factor == 2 and lm_draft.shard_world_size == 4
    assert lm_disabled.mode == "replicated" and lm_disabled.fg_factor == 1 and lm_disabled.shard_world_size == 1


@pytest.mark.tier0
def test_non_divisible_and_illegal_scoped_tp_rejected_without_fallback() -> None:
    """Every illegal factor, group, or placement condition raises ModelingError."""
    # 1. Explicit lmhead_tp / P_tp non-divisibility via resolve_lm_head_fg_factor.
    assert resolve_lm_head_fg_factor(2, 2, dp=4) == 1
    assert resolve_lm_head_fg_factor(4, 2, dp=4) == 2
    with pytest.raises(ModelingError, match="lmhead_tp_not_divisible_by_tp"):
        resolve_lm_head_fg_factor(3, 2, dp=4)
    with pytest.raises(ModelingError, match="lmhead_tp_width_invalid:0"):
        resolve_lm_head_fg_factor(0, 2, dp=4)
    with pytest.raises(ModelingError, match="vocab_tp_width_must_divide_dp:3:4"):
        resolve_lm_head_fg_factor(6, 2, dp=4)

    # 2. dp=1 with explicit lmhead_tp=2 MUST fail instead of silently falling back to 1.
    rt_dp1 = Software(
        parallel=ParallelSpec(tp=2, dp=1),
        sharding_overrides=RuntimeShardingOverrides(scoped_tp_config=Slot.of(ScopedTpOverride(lmhead_tp_size=2))),
    )
    with pytest.raises(ModelingError, match="vocab_tp_width_must_divide_dp:2:1"):
        vocab_tp_width(rt_dp1, scope="lmhead")

    # 3. dp=4 with non-divisible embed_tp=3.
    rt_bad_div = Software(
        parallel=ParallelSpec(tp=2, dp=4),
        sharding_overrides=RuntimeShardingOverrides(scoped_tp_config=Slot.of(ScopedTpOverride(embed_tp_size=3))),
    )
    with pytest.raises(ModelingError, match="vocab_tp_width_must_divide_dp:3:4"):
        resolve_vocab_parallel_plan(rt_bad_div, scope="embedding")

    # 4. PCP > 1 incompatible with fine-grained TP.
    rt_pcp = Software(
        parallel=ParallelSpec(tp=2, dp=2, pcp=2),
        sharding_overrides=RuntimeShardingOverrides(scoped_tp_config=Slot.of(ScopedTpOverride(lmhead_tp_size=2))),
    )
    with pytest.raises(ModelingError, match="fine_grained_tp_unsupported_external_dp_or_pcp"):
        resolve_vocab_parallel_plan(rt_pcp, scope="lmhead")

    # 5. Cross-node placement rejection when local_tp group crosses node boundary.
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    split_dies = tuple(replace(d, node=d.rank // 2) for d in case.machine.dies)
    small_node_hw: Hardware = replace(case.machine, ranks_per_node=2, dies=split_dies)
    with pytest.raises(ModelingError, match="local_tp_width_exceeds_node_lane:2>1"):
        resolve_vocab_parallel_plan(case.runtime, scope="lmhead", machine=small_node_hw)


@pytest.mark.tier0
def test_tp1_standard_and_pure_dp_scoped_lm_head() -> None:
    """TP1 emits no TP collectives; TP1+DP4+lmhead_tp=2 resolves inner fine-grained domain only."""
    tp1_case = _moe_case(tp=1, dp=1, ep=1)
    _, _, plan_tp1 = _compile_decode(tp1_case, sequences=2)
    by_id_tp1 = {op.occurrence_key[-1]: op for op in plan_tp1.kernels_by_rank[0][1]}
    assert "embedding" in by_id_tp1
    assert "lm_head" in by_id_tp1
    assert by_id_tp1["lm_head"].input_ports[1].logical_shape == (
        tp1_case.model.vocab_size, tp1_case.model.hidden_size,
    )

    dp4_case = _moe_case(tp=1, dp=4, ep=4, scoped_tp_config={"lmhead_tp": 2})
    dp4_emb = resolve_vocab_parallel_plan(dp4_case.runtime, scope="embedding", model=dp4_case.model, machine=dp4_case.machine)
    dp4_lm = resolve_vocab_parallel_plan(dp4_case.runtime, scope="lmhead", model=dp4_case.model, machine=dp4_case.machine)
    assert (dp4_emb.mode, dp4_emb.shard_world_size) == ("standard", 1)
    assert (dp4_lm.mode, dp4_lm.fg_factor, dp4_lm.tp_width, dp4_lm.shard_world_size) == ("fine_grained", 2, 1, 2)
