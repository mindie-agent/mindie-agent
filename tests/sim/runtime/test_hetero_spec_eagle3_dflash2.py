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
from _support.clean_step import build_clean_spec, compose_clean_case
from mindie_agent.sim.catalog.companion_drafts import (
    COMPANION_DRAFTS,
    MLA_COMPANION_PROFILES,
    CompanionDraft,
)
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.frontend.driver import build_iteration_graph, build_logical_graph
from mindie_agent.sim.frontend.speculation import build_synthetic_eagle3_gqa_draft
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy, Progress
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import DecodeRequest, VerifyRequest

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_KIMI = "kimi-k3.1"
_KIMI_SWA = "Inferact/Kimi-K3.1-Pro-DSpark"


def _spec(model: str, method: str, proposals: int, **options: object):
    defaults: dict[str, object] = {
        "tp": 1, "quant": "bf16", "va_recommended": False, "graph_capture_mode": "none",
        "prompt_tokens": 32, "output_tokens": 65, "concurrency": 1,
        "spec_method": method, "mtp_proposal_tokens": proposals,
        "mtp_acceptance_length": (1 + proposals / 2) if proposals else 1.0,
    }
    return build_clean_spec(model, _A3, options=(defaults | options))


def _view(request: str, proposals: int, context: int = 4096, *, next_proposals: int | None = None) -> RequestView:
    width = proposals if next_proposals is None else next_proposals
    return RequestView.create(
        request, 1, context, True, "decode", draft_verify=proposals > 0,
        draft_proposal_tokens=proposals, next_draft_proposal_tokens=Slot.of(width),
    )


def _by_id(nodes):
    return {node.op_id: node for node in nodes}


@pytest.mark.parametrize(
    ("target", "method", "checkpoint", "variant"),
    [
        ("qwen3.6-35b-a3b", "dflash", "rainney/aeon-dflash-qwen3.6-35b-a3b", ""),
        ("qwen3.8-27b", "dflash2", "z-lab/qwen3.8-27b-dflash2", "dflash2"),
    ],
)
def test_dflash_block_at_seven_proposals(target: str, method: str, checkpoint: str, variant: str):
    companion = COMPANION_DRAFTS[checkpoint]
    draft = companion.bind(load_model(target), checkpoint)
    assert draft.scorer_variant == variant
    scenario = resolve_scenario(_spec(target, method, 7, layers=4, draft_model=checkpoint))
    assert scenario.speculation.draft_model == checkpoint
    step = resolve_step(scenario, VerifyRequest(bs=1, ctx=4096, proposal_tokens=7, request_views=(_view("req", 7),)))
    built = build_logical_graph(step)
    by_id = _by_id(built.nodes_by_rank[0][1])
    assert "accept" in by_id
    assert draft.uses_block_vocab_embedding
    embedding = by_id["draft0.embedding"]
    assert embedding.semantic_kind == "embedding"
    assert embedding.logical_outputs[0].shape == (8, draft.hidden_size)
    assert embedding.op_id in by_id["draft0.s0.l0.norm1"].data_deps
    assert by_id["draft0.proposals"].logical_outputs[0].shape == (7, draft.vocab_size)
    if variant:
        assert draft.block_scorer.present and draft.block_scorer.value.candidate_topk == 16
        assert len(draft.layer_plans) == 5
    else:
        assert (draft.layers, draft.num_kv_heads, draft.block_size) == (8, 4, 16)
        assert not draft.block_scorer.present


def test_eagle3_uses_per_request_widths_and_target_verify_geometry():
    target_model = load_model("qwen3-8b")
    synth = build_synthetic_eagle3_gqa_draft(target_model, tp=1)
    assert synth.kind == "eagle3" and synth.layers == 1 and synth.is_synthetic
    companion = COMPANION_DRAFTS["angelslim/qwen3-32b_eagle3"].bind(load_model("qwen3-32b"), "angelslim/qwen3-32b_eagle3")
    assert companion.kind == "eagle3" and companion.execution_mode == "eagle3_serial"

    widths = []
    for proposals in (0, 1, 3):
        scenario = resolve_scenario(_spec("deepseek-v3", "mtp" if proposals else "none", proposals, layers=2))
        req = (
            VerifyRequest(bs=1, ctx=4096, proposal_tokens=proposals, request_views=(_view("verify", proposals),))
            if proposals > 0
            else DecodeRequest(bs=1, ctx=4096, request_views=(_view("verify", 0),))
        )
        step = resolve_step(scenario, req)
        built = build_iteration_graph(step, {0: IterationPlan((_view("verify", proposals),))})
        nodes = built.nodes_by_rank[0][1]
        widths.append(next(node.logical_outputs[0].shape[0] for node in nodes if node.op_id == "s0.l0.norm1"))
    assert widths == [1, 2, 4]

    case = compose_clean_case("deepseek-v3", _A3, options={
        "layers": 2, "tp": 1, "quant": "bf16", "graph_capture_mode": "none",
        "prompt_tokens": 32, "output_tokens": 65, "concurrency": 1,
        "spec_method": "mtp", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.5,
    })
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
    target = compose_clean_case(_KIMI, _A3, options={"layers": 13, "quant": "bf16", "graph_capture_mode": "none"}).model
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

    local = CompanionDraft.from_checkpoint_config(json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))).bind(
        target, str(tmp_path),
    )
    draft = COMPANION_DRAFTS[_KIMI_SWA.lower()].bind(target, _KIMI_SWA)
    model = replace(target, auxiliary=Slot.of(replace(target.auxiliary.value, dspark=Slot.of(draft))))
    assert (local.architecture, draft.architecture) == ("swa", "swa")
    assert (draft.target_layer_ids, draft.aux_hidden_state_layer_ids) == ((8, 9, 10, 11, 12), (9, 10, 11, 12, 13))
    assert (draft.num_heads, draft.num_kv_heads, draft.head_dim, draft.sliding_window) == (96, 16, 64, 2048)
    assert draft.causal and draft.sample_from_anchor.value
    assert draft.enable_confidence_head and draft.confidence_head_with_markov.value
    assert draft.markov_head_type == "vanilla" and draft.markov_rank == 512
    assert parse_model_spec(model.to_dict()).auxiliary.value.dspark.value == draft
    preview_base = load_model(_KIMI).auxiliary.value.dspark.value
    preview = MLA_COMPANION_PROFILES["inferact/kimi-k3.1-pro-dspark-preview"].bind(preview_base, target)
    assert (preview.attention_kind, preview.num_heads, preview.block_size, preview.markov_rank) == ("mla", 96, 7, 512)

    scenario = resolve_scenario(_spec(_KIMI, "dspark", 3, layers=13, tp=4, dcp=4, draft_model=_KIMI_SWA))
    for context in (32 * 1024, 128 * 1024):
        step = resolve_step(scenario, VerifyRequest(bs=1, ctx=context, proposal_tokens=3, request_views=(_view("req", 3, context),)))
        by_id = _by_id(build_logical_graph(step).nodes_by_rank[0][1])
        assert "draft0.markov_gemm_0" in by_id
        assert by_id["draft0.proposals"].logical_outputs[0].shape[0] == 1


def test_kimi_mla_flashcomm1_passes_hidden_rows_to_sp():
    kimi_scenario = resolve_scenario(_spec(
        _KIMI, "dspark", 3, layers=13, tp=4, ep=4, sp=True, enable_flashcomm1=True,
    ))
    kimi_step = resolve_step(kimi_scenario, VerifyRequest(bs=1, ctx=4096, proposal_tokens=3, request_views=(_view("req", 3),)))
    kimi_by_id = _by_id(build_logical_graph(kimi_step).nodes_by_rank[0][1])
    assert "draft0.sp_shard" not in kimi_by_id
    kimi_embed = kimi_by_id["draft0.query_embedding"]
    assert kimi_embed.logical_outputs[0].shape == (3, kimi_scenario.model_spec.hidden_size)
    assert "draft0.s0.l0.norm1" in kimi_by_id

    moe_scenario = resolve_scenario(_spec(
        "deepseek-v4-flash-0731", "dspark", 3, layers=4, tp=4, ep=4, sp=True, enable_flashcomm1=True,
    ))
    moe_step = resolve_step(moe_scenario, VerifyRequest(bs=1, ctx=4096, proposal_tokens=3, request_views=(_view("req", 3),)))
    by_id = _by_id(build_logical_graph(moe_step).nodes_by_rank[0][1])
    # DSpark consumes the anchor token plus three query positions on this stack.
    assert by_id["draft0.embedding"].logical_outputs[0].shape == (4, moe_scenario.model_spec.hidden_size)
    assert "draft0.s0.l0.norm1" in by_id
    assert "draft0.proposals" in by_id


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
