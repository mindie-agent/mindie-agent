# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verified external checkpoint geometry for vLLM-Ascend companions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec


@dataclass(frozen=True, slots=True)
class DFlashScorer:
    variant: Literal["dflash2", "lilicorr"]
    candidate_topk: int
    rank: int
    layers: int
    heads: int = 0
    conv_group_size: int = 0
    conv_kernel_size: int = 0


@dataclass(frozen=True, slots=True)
class CompanionDraft:
    kind: Literal["eagle3", "dflash"]
    layers: int
    hidden_size: int
    intermediate_size: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    target_layers: tuple[int, ...] = ()
    window: int = 0
    block_size: int = 1
    causal: bool = True
    scorer: DFlashScorer | None = None

    def bind(self, target: ModelSpec, checkpoint: str) -> DraftSpec:
        eagle = self.kind == "eagle3"
        layers = tuple(
            LayerPlan(
                index=index, native_layer_id=index, scope="draft",
                attention="gqa", architecture="gqa", ffn="dense",
                num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.head_dim,
                intermediate_size=self.intermediate_size, qk_norm=not eagle,
                kv_cache_elements=2 * self.kv_heads * self.head_dim,
                kv_owner_layer_id=index, window=self.window,
            )
            for index in range(self.layers)
        )
        return DraftSpec(
            kind=self.kind, layers=self.layers, hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.head_dim,
            q_width=self.heads * self.head_dim, kv_width=self.kv_heads * self.head_dim,
            qk_norm=not eagle, vocab_size=self.vocab_size, sliding_window=self.window,
            block_size=self.block_size, noncausal_query_block=not self.causal,
            target_layer_ids=self.target_layers or (2, target.layers // 2, target.layers - 3),
            max_position_embeddings=self.max_position_embeddings,
            target_shared_embedding=True, target_shared_lm_head=not eagle,
            output_head_owned=eagle, output_head_count=int(eagle), base_logits=True,
            independent_context=True, execution_mode="eagle3_serial" if eagle else "block_dspark",
            context_projection_mode="none" if eagle else "per_layer_qkv",
            layer_plans=layers,
            source=(("checkpoint_repo", checkpoint),),
        )


# Shapes are from the companions' config.json files.
COMPANION_DRAFTS = {
    "angelslim/qwen3-a3b_eagle3": CompanionDraft(
        "eagle3", 1, 2048, 6144, 32, 4, 128, 32000, 40960,
    ),
    "z-lab/qwen3.8-27b-dflash2": CompanionDraft(
        "dflash", 5, 5120, 17408, 32, 8, 128, 248320, 262144,
        (5, 19, 33, 47, 61), 2048, 8, False,
        DFlashScorer("dflash2", 16, 256, 1, conv_group_size=16, conv_kernel_size=2),
    ),
    "niannianxu/qwen3.8-27b-lilicorr-block8-epoch0": CompanionDraft(
        "dflash", 5, 5120, 17408, 20, 4, 256, 248320, 262144,
        (3, 11, 19, 27, 35, 43, 51, 59), 2048, 8, True,
        DFlashScorer("lilicorr", 8, 1024, 2, heads=8),
    ),
}
