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
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import AxisName, DTypeCode, ModelingError
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.collective_builders import (
    standard_vocab_embedding_logical,
    vocab_collective_logical,
    vocab_embedding_logical,
    vocab_mask_embedding_logical,
)
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.sharding.local_tp import (
    lower_local_projection_tp_cohort_logical,
    resolve_lm_head_fg_factor,
    resolve_vocab_parallel_plan,
    vocab_tp_width,
)
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import RuntimeShardingOverrides, ScopedTpOverride, Software
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.parallel import LinearShardingPlan, ParallelSpec
from mindie_agent.sim.schema.step import StepRequest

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
) -> object:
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
    return compose_case(model, _A3, options=options)


def _compile_decode(case: object, *, sequences: int = 3, context: int = 32) -> tuple[object, object, object]:
    spine = CanonicalOriginSpine(case)  # type: ignore[arg-type]
    req = StepRequest("decode", sequences=sequences, context=context, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return spine, inv, plan


@pytest.mark.tier0
def test_lm_head_fg1_vs_fg2_exact_traffic_and_groups() -> None:
    """Compare standard TP (fg=1) against composed fine-grained TP (fg=2, P_head=4)."""
    rows = 3
    base_case = _moe_case(tp=2, dp=2)
    fg2_case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    vocab = base_case.model.vocab_size  # type: ignore[attr-defined]
    hidden = base_case.model.hidden_size  # type: ignore[attr-defined]

    # fg = 1: standard TP=2 on lm_head -> logits -> logits_gather only, no inner A2A.
    _, inv1, plan1 = _compile_decode(base_case, sequences=rows)
    cols_fg1 = vocab_parallel_rows(vocab, 2)
    for rank, kernels in plan1.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert "logits_hidden_gather" not in by_id
        assert "logits_vocab_gather" not in by_id
        assert by_id["logits"].input_ports[0].logical_shape == (rows, hidden)
        assert by_id["logits"].input_ports[1].logical_shape == (cols_fg1, hidden)
        ag1 = by_id["logits_gather"]
        assert ag1.input_ports[0].logical_shape == (rows, cols_fg1)
        assert ag1.output_ports[0].logical_shape == (rows, 2 * cols_fg1)
        expected_tp_group = (0, 1) if rank < 2 else (2, 3)
        assert ag1.hccl_group.value.ranks == expected_tp_group
    lg1 = {n.op_id: n for n in inv1.logical_graph.nodes_by_rank[0][1]}
    assert lg1["logits_gather"].sharding.wire_bytes.value == float(rows * cols_fg1 * _BF16_BYTES)

    # fg = 2: P_head = 4 = fg * tp -> hidden AG (0,2)/(1,3) -> logits [M*2, V_pad/4] -> inner A2A -> outer TP AG.
    spine2, inv2, plan2 = _compile_decode(fg2_case, sequences=rows)
    cols_fg2 = vocab_parallel_rows(vocab, 4)
    tp_shard = 2 * cols_fg2
    eff_vocab = 4 * cols_fg2
    expected_a2a_wire = float((2 - 1) * rows * cols_fg2 * _BF16_BYTES)
    expected_ag_wire = float((2 - 1) * rows * tp_shard * _BF16_BYTES)

    for rank, kernels in plan2.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        gh = by_id["logits_hidden_gather"]
        lm = by_id["logits"]
        a2a = by_id["logits_vocab_gather"]
        ag = by_id["logits_gather"]
        local_group = (0, 2) if rank % 2 == 0 else (1, 3)
        tp_group = (0, 1) if rank < 2 else (2, 3)

        assert gh.abi_binding.device_kernel_expansion == ("hcom_allGather_",)
        assert gh.hccl_group.value.ranks == local_group
        assert gh.input_ports[0].logical_shape == (rows, hidden)
        assert gh.output_ports[0].logical_shape == (rows * 2, hidden)

        assert lm.input_ports[0].producer_op_id == "logits_hidden_gather"
        assert lm.input_ports[0].logical_shape == (rows * 2, hidden)
        assert lm.input_ports[1].logical_shape == (cols_fg2, hidden)
        assert lm.output_ports[0].logical_shape == (rows * 2, cols_fg2)

        assert a2a.abi_binding.device_kernel_expansion == ("hcom_alltoall_",)
        assert a2a.hccl_group.value.ranks == local_group
        assert a2a.input_ports[0].producer_op_id == "logits"
        assert a2a.input_ports[0].logical_shape == (rows * 2, cols_fg2)
        assert a2a.output_ports[0].logical_shape == (rows, tp_shard)

        assert ag.abi_binding.device_kernel_expansion == ("hcom_allGather_",)
        assert ag.hccl_group.value.ranks == tp_group
        assert ag.input_ports[0].producer_op_id == "logits_vocab_gather"
        assert ag.input_ports[0].logical_shape == (rows, tp_shard)
        assert ag.output_ports[0].logical_shape == (rows, eff_vocab)
        assert spine2.lower_kernel(a2a, plan2.hardware_env).source.stages
        assert spine2.lower_kernel(ag, plan2.hardware_env).source.stages

    for _, nodes in inv2.logical_graph.nodes_by_rank:
        lg = {n.op_id: n for n in nodes}
        assert lg["logits_vocab_gather"].sharding.wire_bytes.value == expected_a2a_wire
        assert lg["logits_gather"].sharding.wire_bytes.value == expected_ag_wire
        assert lg["logits_gather"].logical_outputs[0].shape == (rows, vocab)


@pytest.mark.tier0
def test_one_sided_lm_head_never_propagates_to_embedding() -> None:
    """One-sided lmhead_tp=2 leaves input embedding on standard TP=2 with [M, H] mask."""
    rows = 3
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    vocab = case.model.vocab_size  # type: ignore[attr-defined]
    hidden = case.model.hidden_size  # type: ignore[attr-defined]

    emb_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="embedding", module_prefix="model.embed_tokens",  # type: ignore[attr-defined]
        model=case.model, machine=case.machine,  # type: ignore[attr-defined]
    )
    lm_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="lmhead", module_prefix="lm_head",  # type: ignore[attr-defined]
        model=case.model, machine=case.machine,  # type: ignore[attr-defined]
    )
    assert (emb_plan.mode, emb_plan.fg_factor, emb_plan.tp_width, emb_plan.shard_world_size) == ("standard", 1, 2, 2)
    assert (lm_plan.mode, lm_plan.fg_factor, lm_plan.tp_width, lm_plan.shard_world_size) == ("fine_grained", 2, 2, 4)

    _, inv, plan = _compile_decode(case, sequences=rows)
    for _, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert "embedding_vocab_gather" not in by_id
        assert "embedding_vocab_scatter" not in by_id
        emb = by_id["embedding"]
        mask = by_id["embedding.mask"]
        ar = by_id["embedding_allreduce"]
        assert emb.input_ports[0].logical_shape == (vocab_parallel_rows(vocab, 2), hidden)
        assert emb.output_ports[0].logical_shape == (rows, hidden)
        assert mask.abi_binding.aclnn_symbol == symbols.InplaceMaskedFillScalar
        assert mask.input_ports[0].logical_shape == (rows, hidden)
        assert mask.input_ports[1].logical_shape == (rows, 1)
        assert mask.output_ports[0].logical_shape == (rows, hidden)
        assert ar.input_ports[0].producer_op_id == "embedding.mask"
        assert "logits_vocab_gather" in by_id and "logits_gather" in by_id

    lg = {n.op_id: n for n in inv.logical_graph.nodes_by_rank[0][1]}
    assert lg["embedding"].execution.token_work.vocab_size.value == vocab
    assert lg["embedding"].execution.token_work.vocab_cols_per_rank.value == vocab_parallel_rows(vocab, 2)


@pytest.mark.tier0
def test_one_sided_embedding_never_propagates_to_lm_head() -> None:
    """One-sided embedding_tp=2 leaves lm_head on standard TP=2 (no inner A2A)."""
    rows = 3
    case = _moe_case(tp=2, dp=2, max_num_batched_tokens=16, scoped_tp_config={"embedding_tp": 2})
    vocab = case.model.vocab_size  # type: ignore[attr-defined]
    hidden = case.model.hidden_size  # type: ignore[attr-defined]

    emb_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="embedding", module_prefix="model.embed_tokens",  # type: ignore[attr-defined]
        model=case.model, machine=case.machine,  # type: ignore[attr-defined]
    )
    lm_plan = resolve_vocab_parallel_plan(
        case.runtime, scope="lmhead", module_prefix="lm_head",  # type: ignore[attr-defined]
        model=case.model, machine=case.machine,  # type: ignore[attr-defined]
    )
    assert (emb_plan.mode, emb_plan.fg_factor, emb_plan.shard_world_size) == ("fine_grained", 2, 4)
    assert (lm_plan.mode, lm_plan.fg_factor, lm_plan.shard_world_size) == ("standard", 1, 2)

    _, _, plan = _compile_decode(case, sequences=rows)
    for rank, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert "embedding_vocab_gather" in by_id and "embedding_vocab_scatter" in by_id
        assert by_id["embedding"].input_ports[0].logical_shape == (vocab_parallel_rows(vocab, 4), hidden)
        assert by_id["embedding.mask"].input_ports[0].logical_shape == (32, hidden)
        assert by_id["embedding.mask"].input_ports[1].logical_shape == (32, 1)
        assert "logits_hidden_gather" not in by_id
        assert "logits_vocab_gather" not in by_id
        assert by_id["logits"].input_ports[0].logical_shape == (rows, hidden)
        assert by_id["logits"].input_ports[1].logical_shape == (vocab_parallel_rows(vocab, 2), hidden)
        expected_tp_group = (0, 1) if rank < 2 else (2, 3)
        assert by_id["logits_gather"].hccl_group.value.ranks == expected_tp_group


@pytest.mark.tier0
def test_two_sided_symmetric_and_asymmetric_scoped_tp() -> None:
    """Two-sided scoped TP supports independent widths on embedding vs lm_head."""
    # Symmetric two-sided with TP=2, DP=2: embedding_tp=2, lmhead_tp=2 -> both P_shard=4.
    sym_case = _moe_case(
        tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 2},
    )
    _, _, sym_plan = _compile_decode(sym_case, sequences=2)
    vocab = sym_case.model.vocab_size  # type: ignore[attr-defined]
    hidden = sym_case.model.hidden_size  # type: ignore[attr-defined]
    for _, kernels in sym_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert by_id["embedding"].input_ports[0].logical_shape == (vocab_parallel_rows(vocab, 4), hidden)
        assert by_id["logits"].input_ports[1].logical_shape == (vocab_parallel_rows(vocab, 4), hidden)
        assert "embedding_vocab_gather" in by_id and "embedding_allreduce" in by_id
        assert "logits_vocab_gather" in by_id and "logits_gather" in by_id

    # Asymmetric two-sided with TP=1, DP=4: embedding_tp=2, lmhead_tp=4.
    asym_case = _moe_case(
        tp=1, dp=4, ep=4, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 4},
    )
    _, _, asym_plan = _compile_decode(asym_case, sequences=2)
    for rank, kernels in asym_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert by_id["embedding"].input_ports[0].logical_shape == (vocab_parallel_rows(vocab, 2), hidden)
        assert by_id["logits"].input_ports[1].logical_shape == (vocab_parallel_rows(vocab, 4), hidden)
        emb_group = (0, 1) if rank < 2 else (2, 3)
        assert by_id["embedding_vocab_gather"].hccl_group.value.ranks == emb_group
        assert by_id["logits_vocab_gather"].hccl_group.value.ranks == (0, 1, 2, 3)
        assert "embedding_allreduce" not in by_id
        assert "logits_gather" not in by_id


@pytest.mark.tier0
def test_padded_vocab_slices_off_padding_and_preserves_output_semantics() -> None:
    """Non-divisible vocab_size pads shards to lcm(64, fg*tp) and slices output to [M, V]."""
    rows, raw_vocab = 3, 1001
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    pad_model = replace(case.model, vocab_size=raw_vocab)  # type: ignore[attr-defined]
    fe = Frontend()
    lm_nodes, last_id = fe.logits_logical(
        pad_model, case.runtime, (), "final_norm",  # type: ignore[attr-defined]
        prefix="", mode="decode", stage=0, input_tokens=rows,
        selected_logit_rows=rows, normalized=True, sample=True,
        vocab_padding_size=64, machine=case.machine,  # type: ignore[attr-defined]
    )
    by_id = {n.op_id: n for n in lm_nodes}
    assert last_id == "sample"
    # lcm(64, 4) = 64 -> align_up(1001, 64) = 1024 -> cols_per_rank = 256, tp_shard = 512.
    assert by_id["logits"].logical_outputs[0].shape == (rows * 2, 256)
    assert by_id["logits"].execution.token_work.vocab_size.value == raw_vocab
    assert by_id["logits"].execution.token_work.vocab_padded_size.value == 1024
    assert by_id["logits"].execution.token_work.vocab_cols_per_rank.value == 256

    a2a = by_id["logits_vocab_gather"]
    ag = by_id["logits_gather"]
    assert a2a.logical_inputs[0].shape == (rows * 2, 256)
    assert a2a.logical_outputs[0].shape == (rows, 512)
    assert a2a.sharding.wire_bytes.value == float((2 - 1) * rows * 256 * _BF16_BYTES)

    assert ag.logical_inputs[0].shape == (rows, 512)
    assert ag.logical_outputs[0].shape == (rows, raw_vocab)
    assert ag.ports.tensor_outputs[0].shape.value == (rows, raw_vocab)
    assert ag.ports.tensor_outputs[0].layout.value.storage_shape.value == (rows, 1024)
    assert ag.sharding.wire_bytes.value == float((2 - 1) * rows * 512 * _BF16_BYTES)
    assert by_id["sample"].logical_inputs[0].shape == (rows, raw_vocab)

    # Embedding shard description also carries padded vocab metadata without leaking [V, H] to mask.
    emb_nodes = standard_vocab_embedding_logical(
        deps=(), requests=("r0",), phase="decode", dtype="bf16",
        tp=2, rows=rows, hidden=pad_model.hidden_size,
        vocab_size=raw_vocab, vocab_padding_size=64,
    )
    emb_by_id = {n.op_id: n for n in emb_nodes}
    assert emb_by_id["embedding"].execution.token_work.vocab_size.value == raw_vocab
    assert emb_by_id["embedding"].execution.token_work.vocab_padded_size.value == 1024
    assert emb_by_id["embedding"].execution.token_work.vocab_cols_per_rank.value == 512
    assert emb_by_id["embedding.mask"].logical_outputs[0].shape == (rows, pad_model.hidden_size)


@pytest.mark.tier0
def test_tied_word_embeddings_match_and_reject_mismatch() -> None:
    """Tied weights require matching embed_tp == lmhead_tp and never propagate one side."""
    tied_ok = _moe_case(
        model="gemma-4-26b-a4b", tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"embedding_tp": 2, "lmhead_tp": 2},
    )
    assert tied_ok.model.tie_word_embeddings  # type: ignore[attr-defined]
    _, _, plan = _compile_decode(tied_ok, sequences=2)
    vocab = tied_ok.model.vocab_size  # type: ignore[attr-defined]
    hidden = tied_ok.model.hidden_size  # type: ignore[attr-defined]
    expected_shard = vocab_parallel_rows(vocab, 4)
    for _, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert by_id["embedding"].input_ports[0].logical_shape == (expected_shard, hidden)
        assert by_id["logits"].input_ports[1].logical_shape == (expected_shard, hidden)

    tied_bad = _moe_case(
        model="gemma-4-26b-a4b", tp=2, dp=2, max_num_batched_tokens=16,
        scoped_tp_config={"lmhead_tp": 2},
    )
    with pytest.raises(ModelingError, match="tied_word_embeddings_vocab_tp_mismatch:embed=1:lmhead=2"):
        CanonicalOriginSpine(tied_bad).resolve_invocation(  # type: ignore[arg-type]
            StepRequest("decode", sequences=2, context=32, scope="model", admission_mode=_PROBE),
        )


@pytest.mark.tier0
def test_module_prefix_and_disable_tp_resolution() -> None:
    """Module prefix and disable_tp resolve each vocab module independently."""
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    rt = case.runtime  # type: ignore[attr-defined]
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

    # Frontend.logits_logical with disable_tp=True emits unsharded logits (no collectives).
    fe = Frontend()
    nodes, _ = fe.logits_logical(
        case.model, rt, (), "final_norm",  # type: ignore[attr-defined]
        prefix="aux.", mode="decode", stage=0, input_tokens=2, selected_logit_rows=2,
        normalized=True, sample=False, disable_tp=True, machine=case.machine,  # type: ignore[attr-defined]
    )
    by_id = {n.op_id: n for n in nodes}
    assert tuple(by_id) == ("aux.logits",)
    assert by_id["aux.logits"].logical_outputs[0].shape == (2, case.model.vocab_size)  # type: ignore[attr-defined]


@pytest.mark.tier0
def test_non_divisible_and_illegal_scoped_tp_rejected_without_fallback() -> None:
    """Every illegal factor, group, placement, or capacity condition raises ModelingError."""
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
    split_dies = tuple(replace(d, node=d.rank // 2) for d in case.machine.dies)  # type: ignore[attr-defined]
    small_node_hw: Hardware = replace(
        case.machine, ranks_per_node=2, dies=split_dies,  # type: ignore[attr-defined]
    )
    with pytest.raises(ModelingError, match="local_tp_width_exceeds_node_lane:2>1"):
        resolve_vocab_parallel_plan(case.runtime, scope="lmhead", machine=small_node_hw)  # type: ignore[attr-defined]

    # 6. Capacity overflow on lm_head and embedding.
    cap_case = _moe_case(tp=2, dp=2, max_num_batched_tokens=2, scoped_tp_config={"lmhead_tp": 2})
    fe = Frontend()
    with pytest.raises(ModelingError, match="lmhead_tp_rows_exceed_capacity:3>2"):
        fe.logits_logical(
            cap_case.model, cap_case.runtime, (), "final_norm",  # type: ignore[attr-defined]
            prefix="", mode="decode", stage=0, input_tokens=3, selected_logit_rows=3,
            normalized=True, sample=False, machine=cap_case.machine,  # type: ignore[attr-defined]
        )

    emb_cap_case = _moe_case(tp=2, dp=2, max_num_batched_tokens=2, scoped_tp_config={"embedding_tp": 2})
    with pytest.raises(ModelingError, match="vocab_embedding_tokens_exceed_capacity:3>2"):
        CanonicalOriginSpine(emb_cap_case).resolve_invocation(  # type: ignore[arg-type]
            StepRequest("decode", sequences=3, context=32, scope="model", admission_mode=_PROBE),
        )


@pytest.mark.tier0
def test_tp1_standard_and_pure_dp_scoped_lm_head() -> None:
    """TP1 emits no TP collectives; TP1+DP4+lmhead_tp=2 emits inner A2A only (no outer TP AG)."""
    tp1_case = _moe_case(tp=1, dp=1, ep=1)
    _, _, plan_tp1 = _compile_decode(tp1_case, sequences=2)
    by_id_tp1 = {op.occurrence_key[-1]: op for op in plan_tp1.kernels_by_rank[0][1]}
    assert "embedding" in by_id_tp1
    assert "embedding.mask" not in by_id_tp1
    assert "embedding_allreduce" not in by_id_tp1
    assert "logits_hidden_gather" not in by_id_tp1
    assert "logits_vocab_gather" not in by_id_tp1
    assert "logits_gather" not in by_id_tp1
    assert by_id_tp1["logits"].input_ports[1].logical_shape == (
        tp1_case.model.vocab_size, tp1_case.model.hidden_size,  # type: ignore[attr-defined]
    )

    dp4_case = _moe_case(tp=1, dp=4, ep=4, scoped_tp_config={"lmhead_tp": 2})
    _, inv_dp4, plan_dp4 = _compile_decode(dp4_case, sequences=3)
    vocab = dp4_case.model.vocab_size  # type: ignore[attr-defined]
    cols = vocab_parallel_rows(vocab, 2)
    for rank, kernels in plan_dp4.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        assert "embedding.mask" not in by_id
        assert "embedding_allreduce" not in by_id
        assert "logits_gather" not in by_id
        a2a = by_id["logits_vocab_gather"]
        group = (0, 1) if rank < 2 else (2, 3)
        assert a2a.hccl_group.value.ranks == group
        assert a2a.input_ports[0].logical_shape == (6, cols)
        assert a2a.output_ports[0].logical_shape == (3, 2 * cols)
    lg_dp4 = {n.op_id: n for n in inv_dp4.logical_graph.nodes_by_rank[0][1]}
    assert lg_dp4["logits_vocab_gather"].sharding.wire_bytes.value == float(3 * cols * _BF16_BYTES)


@pytest.mark.tier0
def test_embedding_mask_strictly_bounded_to_mh_no_full_vocab_masked_fill() -> None:
    """MaskedFill never operates on [V, H] or [V_shard, H] full weight height."""
    rows = 4
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    vocab = case.model.vocab_size  # type: ignore[attr-defined]
    hidden = case.model.hidden_size  # type: ignore[attr-defined]
    full_weight_bytes = vocab * hidden * _BF16_BYTES
    shard_weight_bytes = vocab_parallel_rows(vocab, 2) * hidden * _BF16_BYTES

    _, _, plan = _compile_decode(case, sequences=rows)
    for _, kernels in plan.kernels_by_rank:
        masked_ops = [op for op in kernels if op.abi_binding.aclnn_symbol == symbols.InplaceMaskedFillScalar]
        assert len(masked_ops) == 1
        masked = masked_ops[0]
        payload, mask_port, scalar = masked.input_ports
        assert payload.logical_shape == masked.output_ports[0].logical_shape == (rows, hidden)
        assert mask_port.dtype == DTypeCode.BOOL and mask_port.logical_shape == (rows, 1)
        assert scalar.logical_shape == ()
        assert payload.payload_bytes == rows * hidden * _BF16_BYTES
        assert payload.payload_bytes < shard_weight_bytes < full_weight_bytes

    # Token-exchange embedding also binds MaskedFill strictly to [padded_rows * fg, H], never [V, H].
    exch_nodes = vocab_embedding_logical(
        deps=(), requests=("r0",), phase="decode", dtype="bf16",
        ranks=2, rows=rows, padded_rows=8, hidden=hidden, stride=2,
        vocab_size=vocab, vocab_padding_size=64,
    )
    exch_by_id = {n.op_id: n for n in exch_nodes}
    assert exch_by_id["embedding"].execution.token_work.vocab_size.value == vocab
    assert exch_by_id["embedding"].execution.token_work.vocab_cols_per_rank.value == vocab_parallel_rows(vocab, 4)
    assert exch_by_id["embedding.mask"].logical_outputs[0].shape == (16, hidden)
    assert exch_by_id["embedding.mask"].ports.tensor_inputs[0].shape.value == (16, hidden)
    assert exch_by_id["embedding.mask"].ports.tensor_inputs[1].shape.value == (16, 1)
    assert exch_by_id["embedding.mask"].logical_outputs[0].logical_bytes == 16 * hidden * _BF16_BYTES

    # Malformed embedding node without output shape must raise rather than falling back to inputs.
    bad_emb = LogicalOpNode(
        "embedding", "embedding", -1, "decode",
        (TensorSpec("weight", (vocab, hidden), DTypeCode.BF16, full_weight_bytes),),
        (), (), (), "embedding", ports=OpPortContract(), execution=OpExecutionContract(),
    )
    with pytest.raises(ModelingError, match="vocab_mask_requires_embedding_output_shape"):
        vocab_mask_embedding_logical(bad_emb)

    # Invalid collective geometry/group contracts raise explicitly.
    with pytest.raises(ModelingError, match="vocab_collective_requires_group_size_gt_1"):
        vocab_collective_logical(
            op_id="bad_coll", deps=(), stage=0, requests=(), phase="decode",
            dtype="bf16", ranks=1, rows=2, width=64, family="alltoall", stride=1,
        )


@pytest.mark.tier0
def test_cohort_alignment_and_ssa_rewrite_preserve_composed_a2a_and_outer_tp_ag() -> None:
    """Unequal DP peer rows and PerLinearShardingPolicy rewrite both emit inner A2A -> outer TP AG."""
    case = _moe_case(tp=2, dp=2, scoped_tp_config={"lmhead_tp": 2})
    spine = CanonicalOriginSpine(case)  # type: ignore[arg-type]
    inv3 = spine.resolve_invocation(StepRequest("decode", sequences=3, context=32, scope="model", admission_mode=_PROBE))
    inv1 = spine.resolve_invocation(StepRequest("decode", sequences=1, context=32, scope="model", admission_mode=_PROBE))

    aligned = lower_local_projection_tp_cohort_logical(
        {0: inv3.logical_graph.nodes_by_rank[0][1], 1: inv1.logical_graph.nodes_by_rank[0][1]},
        model=case.model, runtime=case.runtime, machine=case.machine,  # type: ignore[attr-defined]
    )
    r0 = {n.op_id: n for n in aligned[0]}
    r1 = {n.op_id: n for n in aligned[1]}
    cols = vocab_parallel_rows(case.model.vocab_size, 4)  # type: ignore[attr-defined]
    assert r0["logits"].logical_outputs[0].shape == (6, cols)
    assert r1["logits_hidden_pad"].logical_outputs[0].shape == (3, case.model.hidden_size)  # type: ignore[attr-defined]
    assert r1["logits"].logical_outputs[0].shape == (6, cols)
    assert r1["logits_vocab_gather"].logical_outputs[0].shape == (3, 2 * cols)
    assert r1["logits_gather"].logical_outputs[0].shape == (1, case.model.vocab_size)  # type: ignore[attr-defined]
    assert r1["logits_gather"].ports.tensor_outputs[0].layout.value.storage_shape.value == (3, 4 * cols)
    assert r1["logits_vocab_gather"].sharding.wire_bytes.value == float(3 * cols * _BF16_BYTES)
    assert r1["logits_gather"].sharding.wire_bytes.value == float(3 * 2 * cols * _BF16_BYTES)

    # SSA LinearShardingPlan rewrite path on standard TP=2, DP=2 base graph.
    base_case = _moe_case(tp=2, dp=2)
    base_spine = CanonicalOriginSpine(base_case)  # type: ignore[arg-type]
    base_inv = base_spine.resolve_invocation(
        StepRequest("decode", sequences=3, context=32, scope="model", admission_mode=_PROBE),
    )
    base_g = base_inv.logical_graph.nodes_by_rank[0][1]
    ls_rt = replace(
        base_case.runtime,  # type: ignore[attr-defined]
        parallel=replace(
            base_case.runtime.parallel,  # type: ignore[attr-defined]
            linear_sharding=LinearShardingPlan((("logits", 2),)),
        ),
    )
    rewritten = lower_local_projection_tp_cohort_logical(
        {0: base_g, 1: base_g}, model=base_case.model, runtime=ls_rt,  # type: ignore[attr-defined]
        machine=base_case.machine,  # type: ignore[attr-defined]
    )
    rw = {n.op_id: n for n in rewritten[0]}
    assert rw["logits:local_tp:gemm"].logical_outputs[0].shape == (6, cols)
    assert rw["logits"].semantic_kind == "alltoall"
    assert rw["logits"].sharding.group_axis.value == AxisName("local_tp")
    assert rw["logits"].logical_outputs[0].shape == (3, 2 * cols)
    assert rw["logits"].sharding.wire_bytes.value == float(3 * cols * _BF16_BYTES)
    assert rw["logits_gather"].semantic_kind == "allgather"
    assert rw["logits_gather"].sharding.group_axis.value == AxisName("tp")
    assert rw["logits_gather"].data_deps == ("logits",)
    assert rw["logits_gather"].logical_outputs[0].shape == (3, base_case.model.vocab_size)  # type: ignore[attr-defined]
    assert rw["logits_gather"].sharding.wire_bytes.value == float(3 * 2 * cols * _BF16_BYTES)
