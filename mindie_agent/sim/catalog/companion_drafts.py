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

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.sim.catalog.draft import draft_companion_fields, draft_config_bool
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonValue,
    wire_array,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DFlashScorer as DFlashScorer
from mindie_agent.sim.schema.model_types import DraftSpec

# Default EAGLE3 feature taps include the third-from-last target layer.
_DEFAULT_FEATURE_TAIL_OFFSET = 3
_CHECKPOINT_ALGORITHMS = {
    "DFlashDraftModel": "dflash",
    "DFlash2DraftModel": "dflash2",
    "DSparkDraftModel": "dspark",
}


def _clamp_target_taps(taps: tuple[int, ...], layers: int) -> tuple[int, ...]:
    if layers < 1:
        raise ModelingError("draft_target_layers_missing")
    if len(taps) <= layers and any(tap >= layers for tap in taps):
        taps = tuple(min(tap, layers - len(taps) + index) for index, tap in enumerate(taps))
    return tuple(max(0, min(tap, layers - 1)) for tap in taps)


@dataclass(frozen=True, slots=True)
class MlaCompanionProfile:
    heads: int
    block_size: int
    markov_rank: int
    feature_taps: tuple[int, ...]

    def bind(self, draft: DraftSpec, target: ModelSpec) -> DraftSpec:
        return replace(
            draft, num_heads=self.heads, q_width=self.heads * draft.head_dim,
            block_size=self.block_size, markov_rank=self.markov_rank,
            confidence_input_width=draft.hidden_size + self.markov_rank,
            markov_head_type="vanilla", confidence_head_with_markov=Slot.of(True),
            sample_from_anchor=Slot.of(True),
            target_layer_ids=_clamp_target_taps(self.feature_taps, target.layers),
        )


MLA_COMPANION_PROFILES = {
    "inferact/kimi-k3.1-pro-dspark-preview": MlaCompanionProfile(96, 7, 512, (75, 79, 83, 87, 91)),
}


@dataclass(frozen=True, slots=True)
class CompanionDraft:
    kind: Literal["eagle3", "dflash", "dspark"]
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
    scorer: Slot[DFlashScorer] = EMPTY_SLOT
    architecture: str = "gqa"
    full_attention_layers: tuple[int, ...] = ()
    sample_from_anchor: Slot[bool] = EMPTY_SLOT
    markov_rank: int = 0
    markov_head_type: str = ""
    enable_confidence_head: bool = False
    confidence_head_with_markov: Slot[bool] = EMPTY_SLOT
    aux_hidden_state_layer_ids: tuple[int, ...] = ()
    sliding_window_non_causal: bool = False
    separate_window_mask: bool = False
    target_hidden_size: int = 0

    @classmethod
    def from_checkpoint_config(cls, raw: Mapping[str, JsonValue]) -> CompanionDraft:
        raw_fields = tuple(raw.items())
        spec = wire_mapping(declared_field(raw_fields, "speculators_config").value_or({}),
                            "draft_speculators_config_invalid")
        dflash = wire_mapping(declared_field(raw_fields, "dflash_config").value_or({}),
                              "draft_dflash_config_invalid")
        transformer = wire_mapping(declared_field(raw_fields, "transformer_layer_config").value_or({}),
                                   "draft_transformer_layer_config_invalid")
        config = {**transformer, **spec, **dflash, **raw}
        fields = tuple(config.items())
        architectures = wire_array(declared_field(fields, "architectures").value_or([]),
                                   "draft_checkpoint_architectures_invalid")
        declared_algorithm = next(
            (_CHECKPOINT_ALGORITHMS[name] for name in architectures
             if isinstance(name, str) and name in _CHECKPOINT_ALGORITHMS),
            config["algorithm"] if "algorithm" in config else config.get("speculators_model_type"),
        )
        if declared_algorithm not in ("dspark", "dflash", "dflash2", "eagle3"):
            raise ModelingError("draft_checkpoint_algorithm_unsupported")
        method = str(declared_algorithm)
        extra = draft_companion_fields(config)

        def integer(key: str, default: JsonValue = JsonNull.NULL) -> int:
            return wire_integer(declared_field(fields, key).value_or(default), f"draft_checkpoint_{key}_invalid")

        def boolean(key: str, default: bool) -> bool:
            return draft_config_bool(declared_field(fields, key).value_or(default), f"draft_checkpoint_{key}_invalid")

        is_dspark = method == "dspark"
        raw_window = declared_field(fields, "sliding_window").value_or(JsonNull.NULL)
        window = 0 if raw_window is JsonNull.NULL else integer("sliding_window")
        if is_dspark and not window:
            raise ModelingError("draft_checkpoint_requires_swa_geometry")
        scorer = (
            Slot.of(DFlashScorer(
                "dflash2", integer("selector_top_k"), integer("selector_rank"), 1,
                conv_group_size=integer("conv_group_size", 0), conv_kernel_size=integer("conv_kernel_size", 0),
            ))
            if method == "dflash2" else EMPTY_SLOT
        )
        layer_types = wire_array(declared_field(fields, "layer_types").value_or([]), "draft_layer_types_invalid")
        full_layers = tuple(index for index, kind in enumerate(layer_types) if kind == "full_attention")
        causal = boolean("causal", boolean("full_attention_causal", method not in {"dflash", "dflash2"}))
        separate_window_mask = "sliding_window_non_causal" in config or (
            "layer_types" in config and "causal" not in config
        )
        target_layers = tuple(
            wire_integer(value, "draft_target_layer_id_invalid")
            for value in wire_array(declared_field(fields, "target_layer_ids").value_or([]),
                                    "draft_target_layer_ids_invalid")
        )
        return cls(
            "dspark" if is_dspark else "eagle3" if method == "eagle3" else "dflash",
            integer("num_hidden_layers"), integer("hidden_size"), integer("intermediate_size"),
            integer("num_attention_heads"), integer("num_key_value_heads"), integer("head_dim"),
            integer("draft_vocab_size") if "draft_vocab_size" in config else integer("vocab_size"),
            integer("max_position_embeddings", 0),
            target_layers=target_layers, window=window, block_size=integer("block_size", 1),
            causal=causal,
            scorer=scorer, architecture="swa" if is_dspark else "gqa", full_attention_layers=full_layers,
            sample_from_anchor=extra["sample_from_anchor"],
            markov_rank=integer("markov_rank", 0),
            markov_head_type=extra.get("markov_head_type") or "",
            enable_confidence_head=boolean("enable_confidence_head", False),
            confidence_head_with_markov=extra["confidence_head_with_markov"],
            aux_hidden_state_layer_ids=extra.get("aux_hidden_state_layer_ids") or (),
            sliding_window_non_causal=bool(extra.get("sliding_window_non_causal")),
            separate_window_mask=separate_window_mask,
            target_hidden_size=extra.get("target_hidden_size") or 0,
        )

    def bind(self, target: ModelSpec, checkpoint: str) -> DraftSpec:
        eagle = self.kind == "eagle3"
        tap_ids = self.aux_hidden_state_layer_ids
        target_layers = (
            tuple(tap - 1 for tap in tap_ids) if tap_ids else self.target_layers
        ) or (2, target.layers // 2, target.layers - _DEFAULT_FEATURE_TAIL_OFFSET)
        target_layers = _clamp_target_taps(target_layers, target.layers)
        layers = tuple(
            LayerPlan(
                index=index, native_layer_id=index, scope="draft",
                attention="gqa", architecture=self.architecture, ffn="dense",
                num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.head_dim,
                intermediate_size=self.intermediate_size, qk_norm=not eagle,
                kv_cache_elements=2 * self.kv_heads * self.head_dim,
                kv_owner_layer_id=index, window=0 if index in self.full_attention_layers else self.window,
                noncausal_attention=(
                    self.sliding_window_non_causal
                    if self.separate_window_mask and self.window and index not in self.full_attention_layers
                    else not self.causal
                ),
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
            target_layer_ids=target_layers,
            aux_hidden_state_layer_ids=tuple(tap + 1 for tap in target_layers) if tap_ids else (),
            max_position_embeddings=self.max_position_embeddings,
            target_shared_embedding=True, target_shared_lm_head=not eagle,
            output_head_owned=eagle, output_head_count=int(eagle), base_logits=True,
            independent_context=True, execution_mode="eagle3_serial" if eagle else "block_dspark",
            context_projection_mode=(
                "none" if eagle else ("fused_kv_bank" if self.kind == "dspark" else "per_layer_qkv")
            ),
            layer_plans=layers, block_scorer=self.scorer,
            architecture=self.architecture, sliding_window_non_causal=self.sliding_window_non_causal,
            dcp_sharded=self.kind != "dspark",
            sample_from_anchor=self.sample_from_anchor, markov_rank=self.markov_rank,
            markov_head_type=self.markov_head_type, confidence_enabled=self.enable_confidence_head,
            confidence_head_with_markov=self.confidence_head_with_markov,
            checkpoint_repo=checkpoint,
            target_hidden_size=self.target_hidden_size,
            source=(("checkpoint_repo", checkpoint),),
        )


# Shapes are from the companions' config.json files.
COMPANION_DRAFTS = {
    "inferact/kimi-k3.1-pro-dspark": CompanionDraft(
        "dspark", 5, 7168, 14336, 96, 16, 64, 163840, 1048576,
        window=2048, block_size=7, architecture="swa",
        markov_rank=512, markov_head_type="vanilla", enable_confidence_head=True,
        confidence_head_with_markov=Slot.of(True), sample_from_anchor=Slot.of(True),
        aux_hidden_state_layer_ids=(76, 80, 84, 88, 92),
    ),
    "z-lab/qwen3.6-35b-a3b-dflash": CompanionDraft(
        "dflash", 6, 2048, 6144, 32, 8, 128, 248320, 262144,
        (1, 6, 11, 16, 22, 27, 32, 37), 4096, 16, False,
        full_attention_layers=(5,), separate_window_mask=True,
    ),
    "rainney/aeon-dflash-qwen3.6-35b-a3b": CompanionDraft(
        "dflash", 8, 2048, 6144, 32, 4, 128, 248320, 262144,
        (1, 10, 19, 28, 37), block_size=16, causal=False,
    ),
    "angelslim/qwen3-14b_eagle3": CompanionDraft(
        "eagle3", 1, 5120, 17408, 40, 8, 128, 32000, 40960,
    ),
    "angelslim/qwen3-32b_eagle3": CompanionDraft(
        "eagle3", 1, 5120, 25600, 64, 8, 80, 32000, 40960,
    ),
    "angelslim/qwen3-a3b_eagle3": CompanionDraft(
        "eagle3", 1, 2048, 6144, 32, 4, 128, 32000, 40960,
    ),
    "yuhuili/eagle3-llama3.1-instruct-8b": CompanionDraft(
        "eagle3", 1, 4096, 14336, 32, 8, 128, 32000, 2048,
    ),
    "yuhuili/eagle3-llama3.3-instruct-70b": CompanionDraft(
        "eagle3", 1, 6144, 16384, 48, 8, 128, 32000, 2048,
    ),
    "inferact/minimax-m3-eagle3-gqa": CompanionDraft(
        "eagle3", 1, 6144, 18432, 64, 4, 128, 200064, 1048576,
    ),
    "z-lab/qwen3.8-27b-dflash2": CompanionDraft(
        "dflash", 5, 5120, 17408, 32, 8, 128, 248320, 262144,
        (5, 19, 33, 47, 61), 2048, 8, False,
        Slot.of(DFlashScorer("dflash2", 16, 256, 1, conv_group_size=16, conv_kernel_size=2)),
    ),
    "niannianxu/qwen3.8-27b-lilicorr-block8-epoch0": CompanionDraft(
        "dflash", 5, 5120, 17408, 20, 4, 256, 248320, 262144,
        (3, 11, 19, 27, 35, 43, 51, 59), 2048, 8, True,
        Slot.of(DFlashScorer("lilicorr", 8, 1024, 2, heads=8)),
    ),
}
