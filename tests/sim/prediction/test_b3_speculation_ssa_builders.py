# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-2 speculation.py native SSA builders."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent import sim
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpShardingContract,
    PortBindingRecord,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import RequestTokenCount
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import speculation
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9362"
_SPECULATION_PATH = (
    Path(__file__).resolve().parents[3]
    / "mindie_agent"
    / "sim"
    / "prediction"
    / "frontend"
    / "speculation.py"
)
_BASELINE_LOC = 3385
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op",
    "comm_op",
    "gemm_op",
    "vector_op",
    "cache_store_op",
})
_FORBIDDEN_LEGACY_KWARGS = frozenset({
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "input_shape",
    "output_shape",
    "tail_shape",
    "flops",
    "vector_ops",
    "hbm_bytes",
    "mte2_bytes",
    "mte3_bytes",
    "link_bytes",
    "recipe",
})
_EXPECTED_PUBLIC_LOGICAL_BUILDERS = (
    "tag_draft_nodes_logical",
    "build_draft_features_logical",
    "build_dspark_shared_kv_layers_logical",
    "build_dspark_context_prefix_logical",
    "reconcile_dspark_context_kv_c8_logical",
    "build_draft_candidate_scatter_logical",
    "build_block_scorer_logical",
    "build_dspark_proposal_head_logical",
    "build_ar_sample_tail_logical",
    "build_draft_proposal_transfer_logical",
    "build_draft_embedding_logical",
    "build_keypool_state_carry_logical",
    "wire_keypool_state_carry_logical",
    "build_fused_eh_norm_logical",
    "rewrite_mtp_sp_exit_logical",
)

_REDUCED_LAYERS = 4
_PROMPT_TOKENS = 64
_OUTPUT_TOKENS = 32
_ROWS_4 = 4
_ROWS_8 = 8
_LOCAL_ROWS_4 = 4
_GLOBAL_ROWS_8 = 8
_TRIM_ROWS_6 = 6
_HIDDEN_4096 = 4096
_TP_4 = 4
_PP_2 = 2
_K_STEPS_3 = 3
_K_STEPS_7 = 7
_DRAFT_VOCAB_SMALL = 32000
_TOTAL_PROPOSALS_5 = 5
_PROPOSAL_A_2 = 2
_PROPOSAL_B_3 = 3
_EXPECTED_SLICE_COUNT = 2
_EXPECTED_EH_INPUTS = 5
_EXPECTED_REWRITTEN_NODES = 5


def _compose(model: str, **options: object):
    defaults: dict[str, object] = {
        "layers": _REDUCED_LAYERS,
        "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": 1,
        "quant": "bf16",
        "va_recommended": False,
        "graph_capture_mode": "none",
        "admission_mode": _PROBE,
    }
    return sim.parse_case(sim.compose_case(model, _A3_SKU, **(defaults | options)))


def _draft_model_for(case, draft: DraftSpec, kind: str, *, external_context: bool) -> ModelSpec:
    plans = draft_layer_plans(case.model, kind)
    draft_model, _ = speculation._build_draft_model(
        case.model, draft, plans, case.runtime, case.machine, external_context=external_context,
    )
    return draft_model


def test_b3_speculation_ast_locks_and_net_loc_reduction() -> None:
    """speculation.py reduces LOC below 3385, has 0 legacy bridge calls, and keeps pure *_logical cores."""
    source = _SPECULATION_PATH.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) <= _BASELINE_LOC, f"speculation.py grew past {_BASELINE_LOC} LOC ({len(lines)})"

    tree = ast.parse(source, filename="speculation.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
            raise AssertionError(f"speculation.py:{node.lineno} still calls legacy bridge {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
            raise AssertionError(f"speculation.py:{node.lineno} still references legacy bridge {node.id}")
        if isinstance(node, ast.Call):
            callee = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            assert callee not in _FORBIDDEN_OP_BUILDERS, f"speculation.py:{node.lineno} calls {callee}"

    logical_fns = {
        fn.name: fn
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical")
    }
    exported = vars(speculation)
    for name in _EXPECTED_PUBLIC_LOGICAL_BUILDERS:
        assert name in logical_fns, f"missing public SSA core {name}"
        assert name in exported

    for fn_name, fn in logical_fns.items():
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                raise AssertionError(f"speculation.py:{sub.lineno} ({fn_name}) accesses .recipe")
            if isinstance(sub, ast.Call):
                for kw in sub.keywords:
                    if kw.arg in _FORBIDDEN_LEGACY_KWARGS:
                        raise AssertionError(
                            f"speculation.py:{sub.lineno} ({fn_name}) passes legacy kwarg {kw.arg}"
                        )


def test_b3_speculation_draft_features_and_eh_norm_logical() -> None:
    """build_draft_features_logical covers standard, TP gather, PP transfer, normalized_concat, and dual_normalized."""
    case = _compose("deepseek-v3.2", tp=_TP_4, pp=_PP_2, spec_method="mtp", mtp_proposal_tokens=1)
    draft = case.model.auxiliary.value.mtp.value
    draft_model = _draft_model_for(case, draft, "mtp", external_context=False)
    reqs = ("req0",)

    # Standard MTP with TP=4 and cross-stage PP transfer from layer 0 (stage 0 -> stage 1).
    cross_draft = replace(draft, target_layer_ids=(0,))
    nodes, ready = speculation.build_draft_features_logical(
        case.model, cross_draft, draft_model, draft_model, case.runtime,
        previous="target.ready", prefix="draft0.", stage=1, requests=reqs,
        rows=_ROWS_4, feature_rows=_ROWS_4, tp=_TP_4, phase="draft",
    )
    assert all(isinstance(n, LogicalOpNode) for n in nodes)
    by_id = {n.op_id: n for n in nodes}
    xfer = by_id["draft0.features_from0"]
    assert xfer.semantic_kind == "pp_p2p"
    assert xfer.quant_role == "collective"
    assert xfer.sharding.source_stage == Slot.of(0)
    assert xfer.sharding.destination_stage == Slot.of(1)
    assert "draft0.features" in by_id
    if "draft0.features_gather" in by_id:
        gather = by_id["draft0.features_gather"]
        assert gather.semantic_kind == "allgather"
        assert gather.quant_role == "collective"
        assert gather.sharding.group_axis == Slot.of(AxisName("tp"))
        assert ready == gather.op_id
    else:
        assert ready == "draft0.features"

    # normalized_concat emits pure SSA fused eh_norm + feature gemm.
    norm_draft = replace(draft, input_mode="normalized_concat")
    norm_nodes, _ = speculation.build_draft_features_logical(
        case.model, norm_draft, draft_model, draft_model, case.runtime,
        previous=("draft0.embedding", "target.hidden"), prefix="draft0.", stage=0,
        requests=reqs, rows=_ROWS_4, feature_rows=_ROWS_4, tp=1, phase="draft",
    )
    eh_node = norm_nodes[0]
    assert eh_node.op_id == "draft0.eh_norm"
    assert eh_node.semantic_kind == "rmsnorm"
    assert eh_node.semantics.present and isinstance(eh_node.semantics.value, VectorSemantics)
    assert len(eh_node.ports.tensor_inputs) == _EXPECTED_EH_INPUTS
    assert eh_node.execution.lowering.native_kind == Slot.of(SymbolName("_fused_eh_norm_kernel"))
    assert eh_node.op_id in norm_nodes[1].data_deps

    # Direct build_fused_eh_norm_logical emits complete pure SSA fused EH-norm contract.
    (direct_eh,) = speculation.build_fused_eh_norm_logical(
        op_id="draft0.eh_norm", deps=("draft0.embedding", "target.hidden"), stage=0,
        requests=reqs, rows=_ROWS_4, hidden_size=draft.hidden_size, dtype=draft.activation_dtype, phase="draft",
    )
    assert isinstance(direct_eh, LogicalOpNode)
    assert direct_eh.op_id == "draft0.eh_norm"
    assert direct_eh.semantic_kind == "rmsnorm"
    assert direct_eh.data_deps == ("draft0.embedding", "target.hidden")
    assert direct_eh.execution.lowering.native_kind == Slot.of(SymbolName("_fused_eh_norm_kernel"))
    assert direct_eh.logical_outputs[0].shape == (_ROWS_4, 2 * draft.hidden_size)
    assert len(direct_eh.ports.tensor_inputs) == _EXPECTED_EH_INPUTS
    assert direct_eh.role == "draft" and direct_eh.stage == 0

    # dual_normalized emits 2x (rmsnorm + gemm) + residual add.
    dual_draft = replace(draft, input_mode="dual_normalized")
    dual_nodes, dual_ready = speculation.build_draft_features_logical(
        case.model, dual_draft, draft_model, draft_model, case.runtime,
        previous="draft0.embedding", prefix="draft0.", stage=0, requests=reqs,
        rows=_ROWS_4, feature_rows=_ROWS_4, tp=1, phase="draft",
    )
    assert [n.op_id for n in dual_nodes] == [
        "draft0.embedding_norm",
        "draft0.embedding_projection",
        "draft0.target_hidden_norm",
        "draft0.target_hidden_projection",
        "draft0.features",
    ]
    assert dual_ready == "draft0.features"
    assert dual_nodes[-1].semantic_kind == "add"


def test_b3_speculation_dspark_context_kv_and_c8_reconcile_logical() -> None:
    """DSpark prefix, shared KV layers, and C8 reconciliation operate purely on SSA LogicalOpNodes."""
    case = api.compose_case("deepseek-v4.1-flash", _A3_SKU, options={
        "layers": _REDUCED_LAYERS, "prompt_tokens": _PROMPT_TOKENS, "output_tokens": _OUTPUT_TOKENS,
        "quant": "w8a8", "tp": 1, "dp": 1, "ep": 1, "spec_method": "dspark",
        "mtp_proposal_tokens": _K_STEPS_7, "mtp_acceptance_length": 4.0, "admission_mode": _PROBE,
    })
    draft = case.model.auxiliary.value.dspark.value
    draft_model = _draft_model_for(case, draft, "dspark", external_context=True)
    reqs = ("req0",)

    prefix_nodes, norm_ready = speculation.build_dspark_context_prefix_logical(
        case.model, draft, draft_model, case.runtime, previous="target.ready",
        prefix="draft0.", stage=0, requests=reqs, feature_rows=_ROWS_8, phase="draft",
    )
    assert norm_ready == "draft0.main_norm"
    main_norm = prefix_nodes[-1]
    assert main_norm.semantic_kind == "rmsnorm"
    assert main_norm.logical_outputs[0].name == "norm"

    kv_nodes, kv_ready = speculation.build_dspark_shared_kv_layers_logical(
        case.model, draft, draft_model, case.runtime, ctx_ready=norm_ready,
        prefix="draft0.", stage=0, requests=reqs, feature_rows=_ROWS_8,
        phase="draft", slot_mapping_none=False,
    )
    wkv = kv_nodes[0]
    assert wkv.op_id == "draft0.context_wkv_proj"
    assert wkv.semantic_kind == "gemm"
    assert wkv.execution.speculation.draft_layers == Slot.of(int(draft.layers))
    assert wkv.execution.lowering.context_projection_mode == Slot.of("draft_shared")
    stores = [n for n in kv_nodes if n.op_id.endswith(".context_kv_store")]
    assert len(stores) == int(draft.layers)
    assert all(s.execution.memory.physical_row_bytes.present for s in stores)
    assert kv_ready == stores[-1].op_id

    wkv_only, wkv_ready = speculation.build_dspark_shared_kv_layers_logical(
        case.model, draft, draft_model, case.runtime, ctx_ready=norm_ready,
        prefix="draft0.", stage=0, requests=reqs, feature_rows=_ROWS_8,
        phase="draft", slot_mapping_none=True,
    )
    assert len(wkv_only) == 1 and wkv_ready == wkv.op_id

    # C8 reconciliation updates .mla_prolog_v3 and .kv_scatter on int8 A3 draft cache model.
    c8_case = api.compose_case("kimi-k3.1", _A3_SKU, options={
        "layers": _REDUCED_LAYERS, "prompt_tokens": _PROMPT_TOKENS, "output_tokens": _OUTPUT_TOKENS,
        "quant": "w8a8", "tp": 1, "dp": 1, "ep": 1, "spec_method": "dspark",
        "mtp_proposal_tokens": _K_STEPS_7, "mtp_acceptance_length": 4.0, "admission_mode": _PROBE,
    })
    c8_draft = c8_case.model.auxiliary.value.dspark.value
    c8_runtime = replace(
        c8_case.runtime,
        speculative_input=replace(c8_case.runtime.speculative_input, latent_moe_dspark_c8_mla=True),
    )
    c8_draft_model = _draft_model_for(replace(c8_case, runtime=c8_runtime), c8_draft, "dspark", external_context=True)
    kv_width = int(c8_draft.kv_lora_rank + c8_draft.qk_rope_head_dim)
    bf16_bytes = int(dtype_bytes("bf16"))
    x_bytes = _ROWS_4 * c8_draft.hidden_size * bf16_bytes
    prolog = LogicalOpNode(
        op_id="draft0.l0.mla_prolog_v3", semantic_kind="mla_prolog", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("x", (_ROWS_4, c8_draft.hidden_size), DTypeCode.BF16, x_bytes),),
        logical_outputs=(TensorSpec("kv", (_ROWS_4, kv_width), DTypeCode.BF16, _ROWS_4 * kv_width * bf16_bytes),),
        data_deps=("draft0.main_norm",), control_deps=(), quant_role="linear",
    )
    scatter = LogicalOpNode(
        op_id="draft0.l0.kv_scatter", semantic_kind="cache_store", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("kv", (_ROWS_4, kv_width), DTypeCode.BF16, _ROWS_4 * kv_width * bf16_bytes),),
        logical_outputs=(TensorSpec("kv_cache", (_ROWS_4, kv_width), DTypeCode.BF16, _ROWS_4 * kv_width * bf16_bytes),),
        data_deps=(prolog.op_id,), control_deps=(), quant_role="vector",
    )
    reconciled = speculation.reconcile_dspark_context_kv_c8_logical(
        (main_norm, prolog, scatter), draft=c8_draft, draft_model=c8_draft_model,
        rank_rows_by_layer=(_ROWS_4,) * int(c8_draft.layers),
    )
    assert reconciled[0] is main_norm
    assert reconciled[1].quant.kv_cache_dtype == Slot.of(DTypeCode.INT8)
    assert reconciled[1].execution.memory.kv_row_bytes.present
    assert reconciled[2].logical_outputs[0].dtype == DTypeCode.INT8
    assert reconciled[2].sharding.rank_owned_rows == Slot.of(_ROWS_4)
    c8_row_bytes = int(reconciled[2].execution.memory.kv_row_bytes.value)
    assert reconciled[2].logical_outputs[0].logical_bytes == _ROWS_4 * c8_row_bytes


def test_b3_speculation_dspark_markov_and_dflash2_scorer_logical() -> None:
    """Markov head preserves Wave B1 markov_bias Add native_kind; DFlash2 block scorer emits full SSA chain."""
    # 1. DSpark Markov head (deepseek-v4.1-flash has markov_rank=256).
    dspark_case = _compose(
        "deepseek-v4.1-flash", spec_method="dspark", mtp_proposal_tokens=_K_STEPS_3,
        mtp_acceptance_length=2.0,
    )
    dspark_draft = replace(
        dspark_case.model.auxiliary.value.dspark.value,
        vocab_size=_DRAFT_VOCAB_SMALL,
        confidence_executes=True,
    )
    dspark_dm = _draft_model_for(dspark_case, dspark_draft, "dspark", external_context=True)
    prob_rt = replace(
        dspark_case.runtime,
        speculative_input=replace(
            dspark_case.runtime.speculative_input,
            draft_sample_method="probabilistic",
        ),
    )
    views = (RequestView.create("req0", _K_STEPS_3, _PROMPT_TOKENS, True, "decode", draft_proposal_tokens=_K_STEPS_3),)
    head_nodes, tail_id = speculation.build_dspark_proposal_head_logical(
        dspark_case.model, dspark_draft, dspark_dm, prob_rt, views,
        body_ready="draft0.body", logits_ready="draft0.logits", base_rows=_K_STEPS_3,
        k_steps=_K_STEPS_3, spec_method="dspark", prefix="draft0.", stage=0, requests=("req0",),
    )
    by_id = {n.op_id: n for n in head_nodes}
    assert tail_id == f"draft0.sample_{_K_STEPS_3 - 1}"
    lookup0 = by_id["draft0.markov_lookup_0"]
    gemm0 = by_id["draft0.markov_gemm_0"]
    bias0 = by_id["draft0.markov_bias_0"]
    d2t0 = by_id["draft0.d2t_scatter_0"]
    conf0 = by_id["draft0.confidence_0"]
    sample0 = by_id["draft0.sample_0"]
    assert lookup0.execution.token_work.embedding_role == Slot.of("markov")
    assert lookup0.sharding.replicated == Slot.of(True)
    assert gemm0.semantic_kind == "logits"
    assert gemm0.sharding.replicated == Slot.of(True)
    # Wave B1 lock: markov_bias MUST retain explicit native_kind = SymbolName("Add").
    assert bias0.execution.lowering.native_kind == Slot.of(SymbolName("Add"))
    assert d2t0.execution.speculation.draft_vocab_size == Slot.of(_DRAFT_VOCAB_SMALL)
    assert conf0.semantic_kind == "confidence"
    assert sample0.execution.speculation.consumes_rng == Slot.of(True)

    # 2. DFlash2 block scorer (qwen3.8-27b has scorer_variant="dflash2").
    df2_case = _compose(
        "qwen3.8-27b", spec_method="dflash2", mtp_proposal_tokens=_K_STEPS_7, mtp_acceptance_length=4.0,
    )
    df2_draft = df2_case.model.auxiliary.value.dspark.value
    df2_dm = _draft_model_for(df2_case, df2_draft, "dspark", external_context=True)
    scorer_nodes, scorer_tail = speculation.build_block_scorer_logical(
        df2_draft, df2_dm, body_ready="draft0.body", logits_ready="draft0.logits",
        rows=_K_STEPS_7, steps=_K_STEPS_7, probabilistic=True,
        prefix="draft0.", stage=0, requests=("req0",), phase="draft",
    )
    assert [n.op_id for n in scorer_nodes] == [
        "draft0.candidate_topk",
        "draft0.selector_hidden_projection",
        "draft0.selector_scores",
        "draft0.selector_walk",
        "draft0.logits_scatter",
    ]
    assert scorer_tail == "draft0.logits_scatter"
    topk, hidden, scores, walk, scatter = scorer_nodes
    assert topk.ports.primary_output == Slot.of(PortName("indices"))
    assert hidden.sharding.replicated == Slot.of(True)
    assert scores.ports.input_bindings.present
    assert walk.execution.lowering.native_kind == Slot.of(SymbolName("_selector_walk_kernel_ascend"))
    assert walk.execution.speculation.draft_proposal_tokens == Slot.of(_K_STEPS_7)
    assert walk.execution.speculation.consumes_rng == Slot.of(True)
    assert tuple(o.port.value for o in walk.ports.tensor_outputs) == ("tokens", "realized_scores")
    assert scatter.ports.tensor_outputs[0].producer == Slot.of(NodeId(walk.op_id))

    # 3. Direct build_draft_candidate_scatter_logical & greedy DFlash2 (no scatter).
    greedy_nodes, greedy_tail = speculation.build_block_scorer_logical(
        df2_draft, df2_dm, body_ready="draft0.body", logits_ready="draft0.logits",
        rows=_K_STEPS_7, steps=_K_STEPS_7, probabilistic=False,
        prefix="draft0.", stage=0, requests=("req0",), phase="draft",
    )
    assert greedy_tail == "draft0.selector_walk"
    assert len(greedy_nodes) == len(scorer_nodes) - 1
    (direct_scatter,) = speculation.build_draft_candidate_scatter_logical(
        "draft0.", "draft0.sample", rows=_K_STEPS_7, width=df2_draft.vocab_size or df2_dm.vocab_size,
        stage=0, requests=("req0",), phase="draft",
    )
    assert direct_scatter.op_id == "draft0.logits_scatter"
    assert direct_scatter.logical_outputs[0].dtype == DTypeCode.FP32


def test_b3_speculation_ar_sample_embedding_transfer_tag_and_keypool_logical() -> None:
    """AR sample tail, draft embedding, PP transfer, tagging, and keypool carry emit pure SSA nodes."""
    # 1. EAGLE3 AR sample tail with draft_vocab < target_vocab.
    eagle_case = _compose("qwen3-8b", spec_method="eagle3", mtp_proposal_tokens=_K_STEPS_3, mtp_acceptance_length=2.0)
    eagle_draft = optional_draft_spec(eagle_case.model, "eagle3")
    assert eagle_draft is not None
    eagle_dm = _draft_model_for(eagle_case, eagle_draft, "eagle3", external_context=False)
    ar_nodes, ar_tail = speculation.build_ar_sample_tail_logical(
        eagle_case.model, eagle_draft, eagle_dm, previous="draft0.logits", prefix="draft0.",
        stage=0, sampled_requests=("req0",), selected_rows=1, phase="draft",
    )
    assert [n.op_id for n in ar_nodes] == ["draft0.d2t_scatter", "draft0.sample"]
    assert ar_tail == "draft0.sample"
    assert ar_nodes[0].execution.speculation.draft_vocab_size == Slot.of(int(eagle_draft.vocab_size))
    assert speculation.build_ar_sample_tail_logical(
        eagle_case.model, eagle_draft, eagle_dm, previous="draft0.logits", prefix="draft0.",
        stage=0, sampled_requests=(), selected_rows=0, phase="draft",
    ) == ((), "draft0.logits")

    # 2. Draft embedding at TP=1 and TP=4.
    emb1_nodes, emb1_ready = speculation.build_draft_embedding_logical(
        eagle_draft, previous="ctx.ready", prefix="draft0.", stage=0, requests=("req0",),
        rows=_ROWS_4, tp=1, phase="draft",
    )
    assert len(emb1_nodes) == 1 and emb1_ready == "draft0.embedding"
    assert emb1_nodes[0].control_deps == ("ctx.ready",)
    assert emb1_nodes[0].ports.control_edges == Slot.of((ControlEdgeRecord(NodeId("ctx.ready")),))
    assert emb1_nodes[0].execution.token_work.embedding_role == Slot.of("vocab")

    emb4_nodes, emb4_ready = speculation.build_draft_embedding_logical(
        eagle_draft, previous="ctx.ready", prefix="draft0.", stage=0, requests=("req0",),
        rows=_ROWS_4, tp=_TP_4, phase="draft",
    )
    assert [n.op_id for n in emb4_nodes] == ["draft0.embedding", "draft0.embedding.mask", "draft0.embedding_allreduce"]
    assert emb4_ready == "draft0.embedding_allreduce"
    assert emb4_nodes[1].data_deps == (emb4_nodes[0].op_id,)
    assert emb4_nodes[1].execution.pointwise.vocab_mask == Slot.of(True)
    assert emb4_nodes[2].data_deps == (emb4_nodes[1].op_id,)
    assert emb4_nodes[2].quant_role == "collective"
    assert emb4_nodes[2].sharding.comm_group_size == Slot.of(_TP_4)

    # 3. PP>1 draft_proposal_transfer + tag_draft_nodes_logical.
    (xfer_node,) = speculation.build_draft_proposal_transfer_logical(
        deps=("draft0.sample",), total_proposals=_TOTAL_PROPOSALS_5, pp=_PP_2,
        requests=("req_b", "req_a"),
        rows_by_request={"req_b": _PROPOSAL_B_3, "req_a": _PROPOSAL_A_2},
    )
    assert xfer_node.op_id == "draft_proposal_transfer"
    assert xfer_node.semantic_kind == "pp_p2p"
    assert xfer_node.quant_role == "collective"
    assert xfer_node.is_component_exit is True
    assert xfer_node.ports.component_exit == Slot.of(True)
    assert xfer_node.sharding.source_stage == Slot.of(1)
    assert xfer_node.sharding.destination_stage == Slot.of(0)
    assert xfer_node.speculative_role == Slot.of("draft_step")
    assert xfer_node.capture.present and xfer_node.capture.value.producer_scope == "draft"
    assert xfer_node.execution.token_work.selected_tokens_by_request == (
        RequestTokenCount("req_a", _PROPOSAL_A_2),
        RequestTokenCount("req_b", _PROPOSAL_B_3),
    )

    tagged = speculation.tag_draft_nodes_logical(emb1_nodes, {"req0": _ROWS_4}, step=2, module_index=Slot.of(1))
    assert tagged[0].capture.value.draft_step == Slot.of(2)
    assert tagged[0].capture.value.spec_module_idx == Slot.of(1)

    # 4. Zero-launch keypool state-carry + wiring onto first attention node per shared layer.
    carries = speculation.build_keypool_state_carry_logical(
        eagle_draft, carry_dep="draft1.features", prefix="draft1.", stage=0,
        shared_kpool_layers=(0,), requests=("req0",), phase="draft",
    )
    assert len(carries) == 1
    assert carries[0].op_id == "draft1.s0.l0.keypool_state_carry"
    assert carries[0].execution.lowering.launch_count == Slot.of(0)
    assert carries[0].ports.materialized == Slot.of(False)
    assert carries[0].logical_outputs[0].shape == (0,)

    attn_bytes = _ROWS_4 * eagle_draft.hidden_size * 2
    attn0 = LogicalOpNode(
        op_id="draft1.s0.l0.attn", semantic_kind="attention", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("q", (_ROWS_4, eagle_draft.hidden_size), DTypeCode.BF16, attn_bytes),),
        logical_outputs=(TensorSpec("o", (_ROWS_4, eagle_draft.hidden_size), DTypeCode.BF16, attn_bytes),),
        data_deps=("draft1.s0.l0.q_proj",), control_deps=(), quant_role="attention",
    )
    attn0_second = replace(attn0, op_id="draft1.s0.l0.attn_extra")
    wired = speculation.wire_keypool_state_carry_logical((attn0, attn0_second), carries)
    assert carries[0].op_id in wired[0].data_deps
    assert carries[0].op_id in wired[0].control_deps
    assert ControlEdgeRecord(NodeId(carries[0].op_id)) in wired[0].ports.control_edges.value
    assert wired[1] is attn0_second


def test_b3_speculation_rewrite_mtp_sp_exit_logical_and_bridge_parity() -> None:
    """rewrite_mtp_sp_exit_logical emits pure SSA ConcatD -> AllGather(2H) -> Slice x2 -> AddRmsNormBias."""
    bf16_bytes = int(dtype_bytes("bf16"))
    local_bytes = _LOCAL_ROWS_4 * _HIDDEN_4096 * bf16_bytes
    global_bytes = _GLOBAL_ROWS_8 * _HIDDEN_4096 * bf16_bytes
    trim_bytes = _TRIM_ROWS_6 * _HIDDEN_4096 * bf16_bytes
    tp = _GLOBAL_ROWS_8 // _LOCAL_ROWS_4
    reqs = ("req0",)

    res_src = LogicalOpNode(
        op_id="draft0.s0.l0.norm2", semantic_kind="add_rmsnorm", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("x", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        logical_outputs=(TensorSpec("output", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        data_deps=("draft0.s0.l0.o_proj",), control_deps=(), quant_role="vector",
        requests=reqs,
    )
    ffn_out = LogicalOpNode(
        op_id="draft0.s0.l0.join", semantic_kind="add", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("x", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        logical_outputs=(TensorSpec("output", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        data_deps=(res_src.op_id,), control_deps=(), quant_role="vector",
        requests=reqs,
    )
    residual = LogicalOpNode(
        op_id="draft0.s0.l0.ffn_residual", semantic_kind="add", layer_idx=0, role="draft",
        logical_inputs=(TensorSpec("x", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        logical_outputs=(TensorSpec("output", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        data_deps=(ffn_out.op_id, res_src.op_id), control_deps=(), quant_role="vector",
        requests=reqs,
        ports=OpPortContract(
            input_bindings=Slot.of((
                PortBindingRecord(NodeId(ffn_out.op_id), PortName("output")),
                PortBindingRecord(NodeId(res_src.op_id), PortName("residual")),
            )),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                structure_block=Slot.of("ffn"),
                structure_role=Slot.of("residual"),
            ),
        ),
    )
    gather = LogicalOpNode(
        op_id="draft0.sp_output_gather", semantic_kind="allgather", layer_idx=-1, role="draft",
        logical_inputs=(TensorSpec("x", (_LOCAL_ROWS_4, _HIDDEN_4096), DTypeCode.BF16, local_bytes),),
        logical_outputs=(TensorSpec("output", (_GLOBAL_ROWS_8, _HIDDEN_4096), DTypeCode.BF16, global_bytes),),
        data_deps=(residual.op_id,), control_deps=(residual.op_id,), quant_role="collective",
        requests=reqs,
        ports=OpPortContract(
            control_edges=Slot.of((ControlEdgeRecord(NodeId(residual.op_id)),)),
            materialization_reason=Slot.of("materialize"),
        ),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")),
            sequence_parallel=Slot.of(SequenceParallelDeclaration(
                enabled=True, axis=Slot.of(AxisName("tp")), degree=Slot.of(tp), gathered=Slot.of(True),
            )),
        ),
    )
    trim = LogicalOpNode(
        op_id="draft0.sp_output_trim", semantic_kind="tensor_view", layer_idx=-1, role="draft",
        logical_inputs=(TensorSpec("x", (_GLOBAL_ROWS_8, _HIDDEN_4096), DTypeCode.BF16, global_bytes),),
        logical_outputs=(TensorSpec("output", (_TRIM_ROWS_6, _HIDDEN_4096), DTypeCode.BF16, trim_bytes),),
        data_deps=(gather.op_id,), control_deps=("draft0.sp_guard",), quant_role="vector",
        requests=reqs,
        ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId("draft0.sp_guard")),))),
    )
    body_nodes = (res_src, ffn_out, residual, gather, trim)
    rewritten, tail_id, normalized = speculation.rewrite_mtp_sp_exit_logical(
        body_nodes, trim.op_id, prefix="draft0.", stage=0, requests=reqs,
        rows=_TRIM_ROWS_6, hidden_size=_HIDDEN_4096, dtype="bf16", phase="draft",
    )
    assert normalized is True
    assert tail_id == "draft0.final_norm"
    assert len(rewritten) == _EXPECTED_REWRITTEN_NODES
    concat_n, gather_n, final_n = rewritten[-3:]
    assert concat_n.op_id == "draft0.sp_residual_concat"
    assert concat_n.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.Cat))
    assert concat_n.logical_outputs[0].shape == (_LOCAL_ROWS_4, 2 * _HIDDEN_4096)
    assert gather_n.op_id == "draft0.sp_output_gather"
    assert gather_n.logical_outputs[0].shape == (_GLOBAL_ROWS_8, 2 * _HIDDEN_4096)
    assert final_n.op_id == "draft0.final_norm"
    assert final_n.semantics.present and isinstance(final_n.semantics.value, NormPointwiseSemantics)
    assert final_n.execution.lowering.native_kind == Slot.of(SymbolName("AddRmsNormBias"))
    assert len(final_n.ports.affine_realizations) == _EXPECTED_SLICE_COUNT
    assert all(r.intent == "slice" for r in final_n.ports.affine_realizations)
    assert tuple(o.name for o in final_n.logical_outputs) == ("norm", "residual", "rstd")
    assert ControlEdgeRecord(NodeId("draft0.sp_guard")) in final_n.ports.control_edges.value
