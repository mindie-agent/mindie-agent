# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MiniMax checkpoint MTP declarations and M3 / M3.1-Flash auxiliary specs.

[Role]
  Construct serial NextN modules or the DSpark block drafter from MiniMax-M3
  HuggingFace configs while keeping ``model.layers`` equal to the body layer count.

[Invariants]
  * Every MiniMax-M3 draft layer is a dense non-sparse GQA block
    (``ffn="dense"``, ``indexer=False``) using ``dense_intermediate_size`` and
    preserving the checkpoint's ``swigluoai`` clamping scalars and ``qk_norm``.
  * Explicit DSpark geometry selects one non-causal query block pass.
    Serial MTP selects one NextN module per proposal.
  * Optional ``DraftSpec`` context-preparation flags are passed directly to
    frozen ``DraftSpec`` fields.

[Timeouts & Locks]
  Pure in-memory dataclass construction bounded by ``num_mtp_modules``; no I/O,
  network, subprocess, or locks.

[Side-Effect Policy]
  Side-effect free; returns new immutable ``AuxiliarySpec`` / ``DraftSpec``
  objects without mutating input mappings.
"""
from __future__ import annotations

from collections.abc import Mapping

from mindie_agent.sim.catalog.config import _bool, _float, _int, _required_int, config_sequence
from mindie_agent.sim.catalog.draft_spec import parse_draft_max_position_embeddings
from mindie_agent.sim.catalog.hf_config import declared_partial_rotary, rotary_dimensions
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, wire_integer
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, merge_source

KV_CACHE_PLANES = 2
UNOWNED_LAYER_ID = -1
DENSE_CANDIDATE_BLOCK = 1
SINGLE_PROPOSAL_BLOCK = 1
DEFAULT_SWIGLU_OAI_ALPHA = 1.702
DEFAULT_SWIGLU_OAI_BETA = 1.0
MINIMAX_DSPARK_PP_CAPABILITY = (1, 2, 4, 8, 16)

MINIMAX_DSPARK_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/minimax_m3/minimax_m3_dspark.py",
    source_sha256="124448ab8840d1c07636b65d89b344e0a280fff1ef3d3782e58c407313d18b32",
).to_dict()


def minimax_checkpoint_mtp(c: Mapping[str, JsonValue]) -> JsonObject:
    """Retain the appended modules skipped by the pinned vLLM target loader."""
    modules = _int(c, "num_mtp_modules")
    depth = _int(c, "mtp_transformer_layers", SINGLE_PROPOSAL_BLOCK)
    enabled = _bool(c, "use_mtp", modules > 0)
    if modules < 0 or depth < 0 or (enabled and (modules == 0 or depth == 0)):
        raise ModelingError("model_config_minimax_mtp_geometry_invalid")
    return {"enabled": enabled, "modules": modules, "transformer_layers_per_module": depth}


def build_minimax_auxiliary(
    c: Mapping[str, JsonValue], *, body_layers: int,
) -> Slot[AuxiliarySpec]:
    """Build the MiniMax auxiliary from its checkpoint module declarations.

    [Cohesive-Pipeline] Keep draft geometry and execution policy coupled.
    """
    raw_dspark = c.get("dspark_config")
    dspark_cfg: Mapping[str, JsonValue] = raw_dspark if isinstance(raw_dspark, dict) else {}
    mtp_modules = _int(c, "num_mtp_modules")
    nextn_layers = _int(c, "num_nextn_predict_layers")
    cfg_layers = _int(dspark_cfg, "num_hidden_layers") or _int(c, "dspark_num_hidden_layers")
    cfg_block = _int(dspark_cfg, "dspark_block_size") or _int(c, "dspark_block_size")
    is_parallel_dspark = bool(dspark_cfg or cfg_layers > 0 or cfg_block > SINGLE_PROPOSAL_BLOCK)
    layers = cfg_layers or mtp_modules or nextn_layers
    if layers <= 0:
        return EMPTY_SLOT

    hidden = _required_int(c, "hidden_size")
    heads = _required_int(c, "num_attention_heads")
    kv_heads = _required_int(c, "num_key_value_heads")
    head_dim = _required_int(c, "head_dim")
    vocab = _required_int(c, "vocab_size")
    dense_i = (
        _int(dspark_cfg, "dspark_ffn_hidden_size")
        or _int(c, "dspark_ffn_hidden_size")
        or _int(c, "dense_intermediate_size")
        or _int(c, "intermediate_size")
    )
    if dense_i <= 0:
        raise ModelingError("model_config_minimax_draft_intermediate_missing")

    qk_norm = bool(c.get("use_qk_norm", True))
    gate = bool(c.get("attention_output_gate", False))
    rope_dim, nope_dim = rotary_dimensions(head_dim, declared_partial_rotary(c))
    activation = str(c.get("hidden_act", "silu"))
    if activation == "swigluoai":
        oai_limit = _float(c, "swiglu_limit") or 0.0
        if oai_limit <= 0.0:
            raise ModelingError("model_config_minimax_swigluoai_limit_missing")
        oai_alpha = _float(c, "swiglu_alpha") or DEFAULT_SWIGLU_OAI_ALPHA
        oai_beta = _float(c, "swiglu_beta") or DEFAULT_SWIGLU_OAI_BETA
    else:
        oai_limit = oai_alpha = oai_beta = 0.0
    shared_limit = _float(c, "swiglu_limits_shared") or oai_limit

    raw_targets = (
        dspark_cfg.get("dspark_target_layer_ids", [])
        or dspark_cfg.get("target_layer_ids", [])
        or c.get("dspark_target_layer_ids", [])
    )
    targets = (
        tuple(wire_integer(v, "dspark_target_layer_ids")
              for v in config_sequence(raw_targets, "dspark_target_layer_ids"))
        if isinstance(raw_targets, (list, tuple)) and raw_targets
        else (max(0, int(body_layers) - 1),)
    )
    sliding_window = _int(dspark_cfg, "sliding_window") or _int(c, "dspark_sliding_window")
    markov_rank = (
        _int(dspark_cfg, "dspark_markov_rank")
        or _int(dspark_cfg, "markov_rank")
        or _int(c, "dspark_markov_rank")
    )
    confidence_enabled = bool(
        dspark_cfg.get("enable_confidence_head", c.get("enable_confidence_head", False))
    )
    confidence_with_markov = bool(
        dspark_cfg.get(
            "confidence_head_with_markov",
            c.get("confidence_head_with_markov", markov_rank > 0),
        )
    )
    confidence_input_width = (
        hidden + markov_rank
        if (confidence_enabled and confidence_with_markov)
        else 0
    )
    kv_elements = KV_CACHE_PLANES * kv_heads * head_dim
    draft_plans = tuple(
        LayerPlan(
            index=index,
            native_layer_id=int(body_layers) + index,
            attention="gqa",
            architecture="gqa",
            ffn="dense",
            window=sliding_window,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=dense_i,
            qk_norm=qk_norm,
            q_output_gate=gate,
            qk_rope_head_dim=rope_dim,
            qk_nope_head_dim=nope_dim,
            ffn_activation=activation,
            swiglu_limit=oai_limit,
            swiglu_shared_limit=shared_limit,
            swiglu_alpha=oai_alpha,
            swiglu_beta=oai_beta,
            noncausal_attention=is_parallel_dspark,
            indexer=False,
            indexer_type="none",
            owns_index_k=False,
            index_k_owner_layer_id=UNOWNED_LAYER_ID,
            owns_topk=False,
            topk_owner_layer_id=UNOWNED_LAYER_ID,
            candidate_block_size=DENSE_CANDIDATE_BLOCK,
            kv_cache_elements=kv_elements,
            kv_owner_layer_id=index,
            owns_long_kv=True,
            scope="draft",
        )
        for index in range(layers)
    )
    block_tokens = (
        cfg_block
        if cfg_block > 0
        else (mtp_modules if is_parallel_dspark else SINGLE_PROPOSAL_BLOCK)
    )
    spec = DraftSpec(
        kind="dspark" if is_parallel_dspark else "mtp",
        layers=layers,
        hidden_size=hidden,
        intermediate_size=dense_i,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        q_width=heads * head_dim,
        kv_width=kv_heads * head_dim,
        attention_kind="gqa",
        kv_cache_elements=kv_elements,
        input_mode="projected_concat",
        weight_category="mtp",
        qk_norm=qk_norm,
        q_output_gate=gate,
        target_layer_ids=targets,
        sliding_window=sliding_window,
        block_size=block_tokens,
        markov_rank=markov_rank,
        confidence_enabled=confidence_enabled,
        confidence_executes=False,
        confidence_input_width=confidence_input_width,
        target_shared_embedding=True,
        target_shared_lm_head=True,
        base_logits=True,
        noncausal_query_block=is_parallel_dspark,
        pp_capability=MINIMAX_DSPARK_PP_CAPABILITY,
        vocab_size=vocab,
        layer_plans=draft_plans,
        max_position_embeddings=parse_draft_max_position_embeddings(c),
        source=merge_source(
            MINIMAX_DSPARK_SOURCE,
            Slot.of({
                "kind": "minimax_m3_dspark",
                "independent_context": "true",
                "context_projection_mode": "per_layer_qkv",
                "dcp_sharded": "false",
            }),
        ) if is_parallel_dspark else (("kind", "minimax_m3_nextn"),),
        execution_mode="block_dspark" if is_parallel_dspark else "cyclic_nextn",
        independent_context=is_parallel_dspark,
        context_projection_mode="per_layer_qkv" if is_parallel_dspark else "none",
        dcp_sharded=False,
    )
    return Slot.of(AuxiliarySpec(
        mtp=Slot.of(spec),
        dspark=Slot.of(spec) if is_parallel_dspark else EMPTY_SLOT,
    ))


__all__ = ["MINIMAX_DSPARK_SOURCE", "build_minimax_auxiliary"]
