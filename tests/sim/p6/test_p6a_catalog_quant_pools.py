# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#     http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Regression coverage for curated checkpoint identity and rank-local pools."""

import pytest
from mindie_agent.sim.catalog.cache_pools import evaluate_hybrid_pool_receipt
from mindie_agent.sim.catalog.context_parallel import pcp_rank_chunk_ranges, split_pcp_pairs
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.media import lower_media
from mindie_agent.sim.catalog.npu_checkpoints import resolve_checkpoint_metadata
from mindie_agent.sim.catalog.weights import body_head_terms
from mindie_agent.sim.ir import PostLoadWeightABI
from mindie_agent.sim.model_catalog import customize_model_spec, load_model
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.stacks.vllm_ascend.checkpoint_registry import lookup_default_checkpoint_repo


def test_curated_checkpoint_identity(tmp_path):
    aliases = (
        "glm-5.2",
        "Eco-Tech/GLM-5.2-w4a8c8",
        "https://modelers.cn/models/eco-tech/glm-5.2-w4a8c8",
    )
    results = [
        resolve_checkpoint_metadata(name, hw_family="a2", cache_dir=tmp_path) for name in aliases
    ]
    first = results[0]
    assert first.quant_spec is not None
    assert (first.quant_spec.kv_dtype, first.quant_spec.index_dtype) == ("bf16", "int8")
    assert all(
        result.repo_id == first.repo_id and result.quant_spec == first.quant_spec
        for result in results
    )
    assert (
        lookup_default_checkpoint_repo("kimi-k2-thinking", "a5")
        == "Eco-Tech/KIMI-k2-Thinking-W8A8-QuaRot"
    )


@pytest.mark.parametrize(
    "name", ["kimi-k3.1", "kimi-k3", "bailing-v3", "longcat-flash-lite", "kimi-k2.5", "kimi-k2.6"]
)
def test_bundled_model_coverage(name):
    assert not dict(load_model(name).metadata)["degraded_submodules"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("tokens", [255, 4096, 32768])
@pytest.mark.parametrize(
    "parallel", [ParallelSpec(pcp=2), ParallelSpec(pp=2), ParallelSpec(tp=2, cp=2, pcp=2)]
)
def test_qsa_pool_accounts_for_context_and_pipeline(parallel, tokens, phase):
    model = customize_model_spec(load_model("qwen3.8-flash-next"), layers=4)
    receipt = evaluate_hybrid_pool_receipt(model, parallel, tokens, phase=phase)
    contract = receipt.contract
    span = contract.normalized_block_size * parallel.cp * parallel.pcp
    assert receipt.qsa_blocks_per_request == (tokens + span - 1) // span
    assert all(
        total >= logical
        for total, logical in zip(
            receipt.total_pool_bytes_by_stage,
            receipt.subsumed_logical_bytes_by_stage,
            strict=True,
        )
    )
    if parallel.pp == 2:
        assert contract.qsa_slot_counts == (0, 1)
        assert contract.local_slot_counts == (2, 1)
        assert 0 < contract.stage_main_page_bytes[0] < contract.stage_main_page_bytes[1]
        assert receipt.slab_bytes_by_stage[0] > 0


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("tokens", [255, 4096, 32768])
def test_aliased_window_pool_partitions_dcp_pages(tokens, phase):
    model = load_model("deepseek-v4-flash-0731")
    base = evaluate_hybrid_pool_receipt(model, ParallelSpec(pcp=2), tokens, phase=phase)
    sharded = evaluate_hybrid_pool_receipt(model, ParallelSpec(pcp=2, cp=2), tokens, phase=phase)
    assert 0 < sharded.total_pool_bytes_by_stage[0] <= base.total_pool_bytes_by_stage[0]
    assert sharded.total_pool_bytes_by_stage[0] >= sharded.subsumed_logical_bytes_by_stage[0]


def test_short_pcp_dcp_queries_are_replicated():
    assert split_pcp_pairs(9, 0, 2).per_rank_tokens == (3, 6)
    assert split_pcp_pairs(9, 0, 2, dcp=8).per_rank_tokens == (9, 9)
    assert pcp_rank_chunk_ranges(9, 2, 0, dcp=8) == ((0, 9),)


def test_fractal_nz_keeps_payload_and_counts_padding():
    nd = PostLoadWeightABI("attn", "bf16", "bf16", "ND")
    nz = PostLoadWeightABI("attn", "bf16", "bf16", "FRACTAL_NZ", nz_m_align=16, nz_k_align=16)
    assert nd.physical_matrix_bytes(17, 19, 16) == (646, 0, 0)
    assert nz.physical_matrix_bytes(17, 19, 16) == (646, 1402, 0)


def test_eplb_stores_the_first_logical_experts_as_replicas():
    model = load_model("qwen3-30b-a3b")
    layer = next(layer for layer in model.layer_plans if layer.num_experts == 128)
    slots = expert_slot_plan(model, layer, ParallelSpec(ep=4, redundant_experts_per_rank=1))
    assert slots.redundant_expert_ids_by_rank == ((), (), (), (0, 1, 2, 3))
    assert slots.replica_rank(1, source_ep_rank=0, token_row=0) == 3
    assert slots.replica_rank(1, source_ep_rank=0, token_row=1) == 0


def test_kimi_device_pixel_normalization_precedes_patch_embedding():
    model = load_model("kimi-k3")
    runtime = Software(metadata=(("mm_device_do_normalize", True),))
    media = lower_media(
        model=model,
        runtime=runtime,
        parallel=ParallelSpec(),
        quant=model.quant,
        mode="prefill",
        views=(),
        media_tokens_override=64,
    )
    lut, patch = media.ops[:2]
    assert patch.deps == (lut.op_id,)
    assert lut.mte2_bytes == 150528 + 512
    assert lut.mte3_bytes == 301056


def test_v41_collapse_has_no_learned_output_projection():
    names = {term.name for term in body_head_terms(load_model("deepseek-v4.1-flash"))}
    assert "lm_head" in names
    assert not names.intersection({"hc_head_fn", "hc_head_scale", "hc_head_base"})
