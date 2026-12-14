# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest
from mindie_agent import sim
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.frontend.speculation import lower_draft_regions_logical
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy, Progress
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    attach_default_speculative_companion,
    resolve_speculative_companion,
)

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_KIMI = "kimi-k3.1"
_KIMI_SWA = "Inferact/Kimi-K3.1-Pro-DSpark"


def _case(model, method, proposals, **options):
    defaults = {
        "tp": 1, "quant": "bf16", "va_recommended": False, "graph_capture_mode": "none",
        "prompt_tokens": 32, "output_tokens": 65, "concurrency": 1,
        "spec_method": method, "mtp_proposal_tokens": proposals,
        "mtp_acceptance_length": (1 + proposals / 2) if proposals else 1,
    }
    return sim.parse_case(sim.compose_case(model, _A3, **(defaults | options)))


def _view(request, proposals, context=4096, *, next_proposals=None):
    width = proposals if next_proposals is None else next_proposals
    return RequestView.create(
        request, 1, context, True, "decode", draft_verify=proposals > 0,
        draft_proposal_tokens=proposals, next_draft_proposal_tokens=Slot.of(width),
    )


def _regions(case, views, *, scope="none"):
    return lower_draft_regions_logical(
        Frontend(), case.model, case.runtime, views, "target_ready",
        machine=case.machine, replay_scope=scope,
    )[0]


def _by_id(regions):
    return {node.op_id: node for region in regions for node in region.nodes}


@pytest.mark.parametrize(
    ("target", "method", "checkpoint", "variant"),
    [
        ("qwen3.6-35b-a3b", "dflash", "rainney/AEON-DFlash-Qwen3.6-35B-A3B", ""),
        ("qwen3.8-27b", "dflash2", "z-lab/Qwen3.8-27B-DFlash2", "dflash2"),
    ],
)
def test_dflash_block_at_seven_proposals(target, method, checkpoint, variant):
    result = resolve_speculative_companion(target, method=Slot.of(method), num_speculative_tokens=Slot.of(7))
    assert (result.spec_method, result.scorer_variant, result.draft_model) == (method, variant, checkpoint)
    case = _case(target, method, 7, layers=4)
    draft = case.model.auxiliary.value.dspark.value
    assert draft.scorer_variant == variant
    spec_in = replace(case.runtime.speculative_input, draft_sample_method="probabilistic")
    case = replace(case, runtime=replace(case.runtime, speculative_input=spec_in))
    regions = _regions(case, (_view("req", 7),))
    assert len(regions) == 1
    by_id = _by_id(regions)
    assert by_id["draft0.embedding"].logical_outputs[0].shape == (8, draft.hidden_size)
    scatter = by_id["draft0.logits_scatter"]
    model_regions, model_ready, _ = lower_draft_regions_logical(
        Frontend(), case.model, case.runtime, (_view("req", 7),), "target_ready",
        machine=case.machine, assembly="model",
    )
    assert _by_id(model_regions)[model_ready].semantic_kind == "logits"
    if variant:
        topk = by_id["draft0.candidate_topk"]
        scores = by_id["draft0.selector_scores"]
        walk = by_id["draft0.selector_walk"]
        assert topk.logical_outputs[0].shape == (7, draft.block_scorer.value.candidate_topk)
        assert topk.op_id in scores.data_deps
        assert scores.op_id in walk.data_deps
        assert walk.execution.speculation.draft_proposal_tokens.value == 7
        assert walk.op_id in scatter.data_deps
    else:
        assert (draft.layers, draft.num_kv_heads, draft.block_size) == (8, 4, 16)
        assert "draft0.selector_walk" not in by_id
        assert "draft0.sample" in scatter.data_deps


def test_eagle3_uses_per_request_widths_and_target_verify_geometry():
    case = _case("qwen3-8b", "eagle3", 3, layers=2)
    assert _regions(case, (_view("none", 3, next_proposals=0),)) == []
    regions = _regions(case, (_view("short", 1), _view("long", 3), _view("none", 0)))
    assert len(regions) == 3
    assert [next(node.requests for node in region.nodes if node.semantic_kind == "logits") for region in regions] == [
        ("short", "long"), ("long",), ("long",),
    ]
    captured = _case("qwen3-8b", "eagle3", 3, layers=2, graph_capture_mode="full")
    regions = _regions(captured, (_view("short", 1), _view("long", 3)), scope="full")
    assert [region.local_tokens for region in regions] == [8, 4, 4]
    assert _regions(captured, (_view("none", 3, next_proposals=0),), scope="full") == []
    widths = []
    for proposals in (0, 1, 3):
        work = Frontend().lower_iteration_logical(
            IterationPlan((_view("verify", proposals),)),
            case.model, case.runtime, case.machine,
        )
        widths.append(next(node.logical_outputs[0].shape[0] for node in work.nodes if node.op_id == "s0.l0.norm1"))
    assert widths == [1, 2, 4]
    policy = DraftPolicy.for_request(case, case.workload.requests[0])
    assert policy.mean is not None and policy.proposal == 3
    progress = Progress(case.workload.requests[0])
    committed = [policy.committed(progress, policy.proposal) for _ in range(32)]
    assert all(1 <= tokens <= policy.proposal + 1 for tokens in committed)
    assert sum(committed) / len(committed) == policy.mean
    step_time = 4.0
    periodic_tpot = step_time * len(committed) / sum(committed)
    assert step_time / (policy.proposal + 1) <= periodic_tpot <= step_time


def test_kimi_swa_checkpoint_round_trip_and_window(tmp_path):
    target = _case(_KIMI, "mtp", 0, layers=13).model
    config = {
        "architectures": ["DSparkDraftModel"],
        "speculators_config": {"algorithm": "dspark"},
        "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
        "block_size": 7,
        "draft_vocab_size": 163840,
        "full_attention_causal": True,
        "sliding_window_non_causal": False,
        "markov_head_type": "vanilla",
        "markov_rank": 512,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "sample_from_anchor": True,
        "transformer_layer_config": {
            "num_hidden_layers": 5, "hidden_size": 7168, "intermediate_size": 14336,
            "num_attention_heads": 96, "num_key_value_heads": 16, "head_dim": 64,
            "sliding_window": 2048, "max_position_embeddings": 1048576,
            "layer_types": ["sliding_attention"] * 5,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def attach(selector):
        return attach_default_speculative_companion(
            target, "dspark", hw_family="a3", tp=4, proposals=3, draft_model=Slot.of(selector),
        )

    local = attach(str(tmp_path)).auxiliary.value.dspark.value
    model = attach(_KIMI_SWA)
    draft = model.auxiliary.value.dspark.value
    assert (local.architecture, draft.architecture) == ("swa", "swa")
    assert (draft.target_layer_ids, draft.aux_hidden_state_layer_ids) == ((8, 9, 10, 11, 12), (9, 10, 11, 12, 13))
    assert (draft.num_heads, draft.num_kv_heads, draft.head_dim, draft.sliding_window) == (96, 16, 64, 2048)
    assert draft.causal and draft.sample_from_anchor.value
    assert draft.enable_confidence_head and draft.confidence_head_with_markov.value
    assert draft.markov_head_type == "vanilla" and draft.markov_rank == 512
    assert parse_model_spec(model.to_dict()).auxiliary.value.dspark.value == draft
    assert attach("Inferact/Kimi-K3-DSpark-Block5").auxiliary.value.dspark.value.num_heads == 64
    preview = attach("Inferact/Kimi-K3.1-Pro-DSpark-preview").auxiliary.value.dspark.value
    assert (preview.attention_kind, preview.num_heads, preview.block_size, preview.markov_rank) == ("mla", 96, 7, 512)

    case = _case(model.to_dict(), "dspark", 3)
    attention_work = []
    for context in (32 * 1024, 128 * 1024):
        by_id = _by_id(_regions(case, (_view("req", 3, context),)))
        indices = by_id["draft0.swa_indices"]
        assert indices.logical_outputs[0].shape == (3, 2048)
        assert indices.execution.attention.context_rows.value == 2048
        assert not indices.execution.attention.noncausal.value
        attention = [node for node in by_id.values() if node.semantic_kind == "attention"]
        assert attention and all(indices.op_id in node.data_deps for node in attention)
        assert all(node.logical_outputs[0].shape == (3, 96, 64) for node in attention)
        assert all(node.execution.attention.context_rows.value == 2048 for node in attention)
        assert all(
            port.shape.value[0] == 2048
            for node in attention
            for port in node.ports.tensor_inputs
            if port.port.value in {"k", "v"}
        )
        attention_work.append([node.execution.lowering.resource_work for node in attention])
        assert by_id["draft0.markov_gemm_0"].logical_attrs.matrix_geometry.value.k == 512
    assert attention_work[0] == attention_work[1]


def test_kimi_mla_flashcomm1_passes_hidden_rows_to_sp():
    # Dense MLA DSpark drafts (Kimi-K3.1) intentionally bypass SP and run full-row TP allreduce.
    kimi_case = _case(
        _KIMI, "dspark", 3, layers=13, tp=4, ep=4, sp=True, enable_flashcomm1=True,
    )
    kimi_by_id = _by_id(_regions(kimi_case, (_view("req", 3),)))
    assert "draft0.sp_shard" not in kimi_by_id
    kimi_embed = kimi_by_id["draft0.query_embedding"]
    assert kimi_embed.semantic_kind == "embedding"
    assert kimi_embed.logical_outputs[0].shape == (3, kimi_case.model.hidden_size)
    kimi_norm = kimi_by_id["draft0.s0.l0.norm1"]
    kimi_norm_inputs = producer_input_values_logical(kimi_norm, {kimi_embed.op_id: produced_values_logical(kimi_embed)})
    assert tuple(kimi_norm_inputs[0]["logical_shape"]) == (3, kimi_case.model.hidden_size)
    assert not any(op_id.endswith(".attention.sp_gather") for op_id in kimi_by_id)
    assert not any(node.semantic_kind == "reduce_scatter" for node in kimi_by_id.values())

    # MoE MLA DSpark drafts (DeepSeek-V4-Flash) keep SP right-padding and sharded hidden-row handoff.
    moe_case = _case(
        "deepseek-v4-flash-0731", "dspark", 3, layers=4, tp=4, ep=4, sp=True, enable_flashcomm1=True,
    )
    by_id = _by_id(_regions(moe_case, (_view("req", 3),)))
    shard = by_id["draft0.sp_shard"]
    prev = by_id[shard.data_deps[0]]
    assert prev.semantic_kind == "allreduce"
    mask = by_id[prev.data_deps[0]]
    assert mask.semantic_kind == "elementwise" and mask.execution.lowering.native_kind.value.value == "MaskedFill"
    embedding = by_id[mask.data_deps[0]]
    assert embedding.semantic_kind == "embedding"
    assert prev.input_producers == ((0, mask.op_id, "output"),)
    assert mask.input_producers == ((0, embedding.op_id, "output"),)
    assert embedding.logical_outputs[0].shape == (3, moe_case.model.hidden_size)
    assert shard.semantic_kind == "pad"
    shard_inputs = producer_input_values_logical(shard, {prev.op_id: produced_values_logical(prev)})
    assert tuple(shard_inputs[0]["logical_shape"]) == embedding.logical_outputs[0].shape
    assert shard.logical_outputs[0].shape == (1, moe_case.model.hidden_size)
    assert by_id["draft0.s0.l0.norm1"].logical_outputs[0].shape == (1, moe_case.model.hidden_size)
    assert any(op_id.endswith(".attention.sp_gather") for op_id in by_id)
    assert any(node.semantic_kind == "reduce_scatter" for node in by_id.values())


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_dspark_swa_indices_saturate_at_window():
    import torch
    import torch_npu
    from vllm_ascend.ops.triton.spec_decode.dspark_swa_indices import (
        build_dspark_swa_indices_triton,
    )

    assert torch_npu.npu.device_count() > 0
    device = torch.device("npu:0")
    window = 2048
    query_rows = 3
    offsets = torch.tensor([0, query_rows, 2 * query_rows], dtype=torch.int32, device=device)
    contexts = (32 * 1024, 128 * 1024)
    lengths = torch.tensor([context + query_rows for context in contexts], dtype=torch.int32, device=device)
    indices, visible = build_dspark_swa_indices_triton(
        offsets, lengths, 2 * query_rows, window + query_rows, window,
    )
    assert visible.cpu().flatten().tolist() == [window + query_rows] * (2 * query_rows)
    assert indices.cpu()[::query_rows, 0, 0].tolist() == [context - window for context in contexts]
