# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Semantic matrix roles and local projection dimensions."""
from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, Protocol

from mindie_agent.sim.ir.bindings import OpFamilyId, domain_id_text
from mindie_agent.sim.ir.domain_types import ParameterSelectorId
from mindie_agent.sim.ir.linear_sharding import (
    LinearScope,
    ParameterKind,
    ParameterNodeSelector,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec

ZERO = 0


ONE = 1


ZERO_FLOAT = 0.0


ROLE_ATTENTION_INPUT = "attention_input"


ROLE_ATTENTION_OUTPUT = "attention_output"


ROLE_DENSE_MLP_UP = "dense_mlp_up"


ROLE_DENSE_MLP_DOWN = "dense_mlp_down"


ROLE_SHARED_EXPERT_UP = "shared_expert_up"


ROLE_SHARED_EXPERT_DOWN = "shared_expert_down"


ROLE_LINEAR_INPUT = "linear_input"


ROLE_LINEAR_GATE = "linear_gate"


ROLE_LINEAR_OUTPUT = "linear_output"


ROLE_LOGITS = "logits"


ROLE_DRAFT_LOGITS = "draft_logits"


ROLE_TARGET_HEAD_ALIAS = "target_lm_head_alias"


PARTITION_COLUMN = "column"


PARTITION_ROW = "row"


PARTITION_GROUP_PAIR = "group_pair"


ATTENTION_INPUT_ROLES = frozenset({ROLE_ATTENTION_INPUT})


ATTENTION_ROLES = frozenset({ROLE_ATTENTION_OUTPUT})


DENSE_MLP_ROLES = frozenset({ROLE_DENSE_MLP_UP, ROLE_DENSE_MLP_DOWN})


SHARED_EXPERT_ROLES = frozenset({ROLE_SHARED_EXPERT_UP, ROLE_SHARED_EXPERT_DOWN})


LINEAR_ROLES = frozenset({ROLE_LINEAR_INPUT, ROLE_LINEAR_OUTPUT})


LOCAL_LINEAR_ROLES = frozenset({ROLE_LINEAR_GATE})


LOGIT_ROLES = frozenset({ROLE_LOGITS, ROLE_DRAFT_LOGITS})


SHARDED_ROLES = (
    ATTENTION_INPUT_ROLES
    | ATTENTION_ROLES
    | DENSE_MLP_ROLES
    | SHARED_EXPERT_ROLES
    | LINEAR_ROLES
    | LOCAL_LINEAR_ROLES
    | LOGIT_ROLES
)


REPLICATED_SHARD = "replicated"


_GROUP_PAIR_TERMS = frozenset({"wo_a", "wo_b", "draft_wo_a", "draft_wo_b"})


_ATTENTION_INPUT_TERMS = frozenset({
    "q_a", "q_b", "q_proj", "kv_a", "wkv", "k_proj", "v_proj", "g_proj", "mla_g",
})


_ATTENTION_OUTPUT_TERMS = frozenset({"o_proj", "output", "draft_o"})


_DENSE_MLP_UP_TERMS = frozenset({"dense_gate", "dense_up"})


_DENSE_MLP_DOWN_TERMS = frozenset({"dense_down"})


_SHARED_EXPERT_UP_TERMS = frozenset({"shared_gate", "shared_up"})


_SHARED_EXPERT_DOWN_TERMS = frozenset({"shared_down"})


_LINEAR_INPUT_TERMS = frozenset({
    "kda_q", "kda_k", "kda_v", "kda_b", "kda_f_a", "kda_g_a", "kda_g",
    "gdn_qkvz", "gdn_ba", "linear_qkvbfg_a", "linear_q", "linear_k",
    "linear_v", "linear_beta", "linear_decay_a", "linear_gate_a",
    "linear_gate", "in_proj_qkv", "in_proj_qkvz", "kda_qkv", "kda_qkvz",
})


_LINEAR_GATE_TERMS = frozenset({
    "kda_f_b", "kda_g_b", "linear_decay_b", "linear_gate_b",
})


_LINEAR_OUTPUT_TERMS = frozenset({"kda_o", "gdn_o", "linear_output"})


class LinearRole(StrEnum):
    DENSE = "dense.projection"
    DENSE_GATE = "dense_mlp.gate"
    DENSE_UP = "dense_mlp.up"
    DENSE_DOWN = "dense_mlp.down"
    ROUTED = "moe.expert"
    SHARED = "moe.shared"
    ROUTER = "moe.router"
    LATENT = "moe.latent"
    MLA = "mla.projection"
    GQA = "gqa.projection"
    INDEX = "indexer.projection"
    GDN = "gdn.projection"
    KDA = "kda.projection"
    DIT_MODULATION = "dit.modulation"
    DIT_SELF_ATTENTION = "dit.self_attention"
    DIT_CROSS_ATTENTION = "dit.cross_attention"
    DIT_MLP = "dit.mlp"
    DIT_PATCH = "dit.patch"
    DIT_FINAL = "dit.final"
    VISION_ENCODER = "vision.encoder"
    VISION_PATCH = "vision.patch_embed"
    MULTIMODAL_PROJECTOR = "vision.projector"
    MTP = "draft.projection"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    DRAFT_HEAD = "draft.lm_head"
    HYPER_CONNECTION = "mhc.projection"


_SCOPES: dict[str, LinearScope | Literal["*"]] = {
    "target": "body", "mtp": "draft", "dspark": "draft", "mtp_dspark": "draft",
    "eagle": "draft", "eagle3": "draft", "dflash": "draft", "dflash2": "draft",
    "standalone_draft": "draft", "ngram": "draft", "medusa": "draft",
    "body": "body", "draft": "draft", "vision": "vision",
    "diffusion": "diffusion", "head": "head", "embed": "embed", "engram": "engram", "*": "*",
}


_ATTENTION_PARAMETER_NAMES = {
    "attn.o": "o_proj", "mla.o": "o_proj", "gdn.beta_alpha": "gdn_ba",
    "gdn.qkvz": "gdn_qkvz", "gdn.o": "gdn_o",
}


def parameter_kind(name: str, category: str, shard: str = "") -> ParameterKind:
    if name.endswith("_bias") or category.endswith(".bias"):
        return "bias"
    if category == "norm" or name.endswith("_norm"):
        return "norm"
    if ("embed" in name and "patch" not in name or name == "vision_pos"
            or category in {"engram_table", "target_alias_embedding"}):
        return "embedding"
    if name in {"vision_patch", "patch_embed"} or category.startswith("conv_weight"):
        return "conv"
    if "adaln" in name or "modulation" in name:
        return "modulation"
    if category == "router" or name in {"router", "shared_router"}:
        return "router"
    if shard in {"expert_gate_up", "expert_down", "group_out", "group_in"}:
        return "grouped_linear"
    if category in {"a_log", "dt_bias", "linear_param_bf16", "param_fp32"}:
        return "per_head"
    return "linear"


def _role_from_name_category(name: str, category: str) -> str:
    if name in _GROUP_PAIR_TERMS:
        return ROLE_ATTENTION_OUTPUT
    if name in _ATTENTION_INPUT_TERMS:
        return ROLE_ATTENTION_INPUT
    if name in _ATTENTION_OUTPUT_TERMS:
        return ROLE_ATTENTION_OUTPUT
    if name in _DENSE_MLP_UP_TERMS:
        return ROLE_DENSE_MLP_UP
    if name in _DENSE_MLP_DOWN_TERMS:
        return ROLE_DENSE_MLP_DOWN
    if name in _SHARED_EXPERT_UP_TERMS:
        return ROLE_SHARED_EXPERT_UP
    if name in _SHARED_EXPERT_DOWN_TERMS:
        return ROLE_SHARED_EXPERT_DOWN
    if name in _LINEAR_INPUT_TERMS:
        return ROLE_LINEAR_INPUT
    if name in _LINEAR_GATE_TERMS:
        return ROLE_LINEAR_GATE
    if name in _LINEAR_OUTPUT_TERMS:
        return ROLE_LINEAR_OUTPUT
    if name in {"lm_head", "vocab_logits"}:
        return ROLE_LOGITS
    if name in {"markov_head", "draft_markov_head"}:
        return ROLE_DRAFT_LOGITS
    if name == ROLE_TARGET_HEAD_ALIAS:
        return ROLE_TARGET_HEAD_ALIAS
    return role_from_category(category)


def role_from_category(category: str) -> str:
    """Map a declared quant category to its dense projection role."""
    name = str(category or "").strip().lower()
    if name in {"mla.q_a", "mla.qkv_a", "mla.q_b", "mla.q_proj", "mla.kv_a", "mla.g", "attn.qkv", "attn.gate"}:
        return ROLE_ATTENTION_INPUT
    if name in {"attn.o", "mla.o", "mla.o_a", "mla.o_b"}:
        return ROLE_ATTENTION_OUTPUT
    if name in {
            "kda.q", "kda.k", "kda.v", "kda.b", "kda.f_a", "kda.g_a", "kda.g",
            "gdn.qkvz", "gdn.beta_alpha", "linear.qkvbfg_a"}:
        return ROLE_LINEAR_INPUT
    if name in {"kda.f_b", "kda.g_b", "linear.decay_b", "linear.gate_b"}:
        return ROLE_LINEAR_GATE
    if name in {"kda.o", "gdn.o", "linear.output"}:
        return ROLE_LINEAR_OUTPUT
    if name in {"lm_head", "logits", "vocab_logits"}:
        return ROLE_LOGITS
    if name in {"markov_head", "draft_markov_head"}:
        return ROLE_DRAFT_LOGITS
    return ""


def projection_role(plan: Slot[LayerPlan], term_name: str, *, scope: str = "body", category: str = "") -> str:
    """Identify a semantic weight independently of its storage and transport."""
    name = str(term_name).lower().removesuffix(".weight")
    leaf = name.rsplit(".", 1)[-1].removeprefix("draft_")
    cat = category.lower()
    if scope == "vision" or name.startswith("vision") or cat in {"vision", "projector", "vision_pos"}:
        if "patch" in name and ("embed" in name or leaf == "vision_patch"):
            return LinearRole.VISION_PATCH
        if cat == "projector" or any(key in name for key in ("merger", "aligner", "projector")):
            return LinearRole.MULTIMODAL_PROJECTOR
        return LinearRole.EMBEDDING if leaf in {"pos_embed", "vision_pos"} else LinearRole.VISION_ENCODER
    if scope == "diffusion" or cat == "dit" or name.startswith("dit."):
        if "adaln" in name or "modulation" in name:
            return LinearRole.DIT_MODULATION
        if "cross" in name:
            return LinearRole.DIT_CROSS_ATTENTION
        if "patch" in name or "input_proj" in name:
            return LinearRole.DIT_PATCH
        if any(key in name for key in ("final", "noise_prediction")):
            return LinearRole.DIT_FINAL
        if "attn" in name or "qkv" in name:
            return LinearRole.DIT_SELF_ATTENTION
        return LinearRole.DIT_MLP
    if (leaf in {"lm_head", "vocab_logits", "logits", "markov_head", ROLE_TARGET_HEAD_ALIAS}
            or cat in {"lm_head", "target_alias_lm_head"}):
        return LinearRole.DRAFT_HEAD if scope in {"draft", "dspark", "mtp"} else LinearRole.LM_HEAD
    if parameter_kind(leaf, cat) == "embedding" or scope == "embed":
        return LinearRole.EMBEDDING
    if "index" in leaf or cat.startswith(("indexer", "dsa_index")):
        return LinearRole.INDEX
    if "mhc" in name or leaf.startswith("hc_"):
        return LinearRole.HYPER_CONNECTION
    if "router" in leaf or cat == "router":
        return LinearRole.ROUTER
    if leaf.startswith("shared_") or cat.startswith("shared_expert"):
        return f"{LinearRole.SHARED}.{leaf.removeprefix('shared_')}"
    if leaf.startswith("expert_") or cat.startswith(("expert", "routed_expert")):
        return f"{LinearRole.ROUTED}.{leaf.removeprefix('expert_')}"
    if cat == "latent_moe" or leaf in {"latent_up", "latent_down"}:
        return f"{LinearRole.LATENT}.{leaf.removeprefix('latent_')}"
    if cat.startswith("dense_mlp."):
        return cat
    if cat == "dense_mlp" and leaf in {"gate", "up", "gate_up", "down"}:
        return f"dense_mlp.{leaf}"
    if leaf in {"dense_gate", "dense_up", "dense_down"}:
        return f"dense_mlp.{leaf.removeprefix('dense_')}"
    attention = plan.value.attention if plan.present else ""
    if cat.startswith(("mla.", "mla_")) or leaf in {"q_a", "q_b", "kv_a", "kv_b", "wkv", *_GROUP_PAIR_TERMS}:
        return cat if cat.startswith("mla.") else f"mla.{leaf}"
    if cat.startswith(("gdn.", "kda.")):
        return cat
    if leaf.startswith(("gdn_", "kda_")):
        return leaf.replace("_", ".", 1)
    if leaf in {"qkvzba", "in_proj_qkvz", "in_proj_qkv", "in_proj", "out_proj"} and attention in {"gdn", "kda"}:
        return f"{attention}.{leaf}"
    if cat.startswith("attn.") or leaf in {"qkv", "q_proj", "k_proj", "v_proj", "o_proj", "output"}:
        family = "mla" if attention == "mla" else "gqa"
        return f"{family}.{leaf}"
    if scope in {"draft", "mtp", "dspark"}:
        return f"{LinearRole.MTP}.{leaf}"
    return LinearRole.DENSE


def parameter_node(
    name: str, category: str, *, scope: LinearScope | str = "body",
    block: str = "*", instance: str = "*", shard: str = "", role: str = "",
) -> ParameterNodeSelector:
    declared_scope = _SCOPES.get(scope)
    if declared_scope is None:
        raise ModelingError(f"parameter_selector_invalid_scope:{scope}")
    return ParameterNodeSelector(
        role or projection_role(EMPTY_SLOT, name, scope=declared_scope, category=category),
        scope=declared_scope, block_pattern=block, instance=instance,
        param_kind=parameter_kind(name, category, shard),
        parameter_id=f"{declared_scope}:{instance}:{name}",
    )


_VISION_SEMANTIC_PARAM_NAMES = MappingProxyType({
    "vision_patch_embedding": "vision_patch",
    "vision_position_embedding": "vision_pos",
    "vision_qkv_projection": "vision_qkv",
    "vision_output_projection": "vision_wo",
    "vision_mlp_fc0": "vision_fc0",
    "vision_mlp_fc1": "vision_fc1",
})
_FAMILY_PARAM_TERMS = MappingProxyType({
    "qkv_projection": "qkv",
    "output_projection": "o_proj",
    "gate_up_projection": "gate_up",
    "down_projection": "down",
    "logits": "lm_head",
    "lm_head": "lm_head",
    "embedding": "embedding",
})


def linear_parameter_metadata(
    term_name: str, category: str, *, layer: int, scope: str = "body", family: str = "", instance_tag: str = "",
) -> tuple[tuple[str, str], ...]:
    leaf = term_name
    scope = _SCOPES.get(scope, scope)
    if scope == "body":
        if family in {"logits", "lm_head"}:
            scope, leaf = "head", "lm_head"
        elif family == "embedding":
            scope, leaf = "embed", "embedding"
    if scope == "vision":
        vision_leaf_map = {
            "patch_embed": "vision_patch", "pos_embed": "vision_pos", "qkv": "vision_qkv",
            "wo": "vision_wo", "fc0": "vision_fc0", "fc1": "vision_fc1",
            **_VISION_SEMANTIC_PARAM_NAMES,
        }
        mapped_leaf = vision_leaf_map.get(leaf)
        if mapped_leaf is not None:
            leaf = mapped_leaf
    if category in _ATTENTION_PARAMETER_NAMES and (leaf == "out" or category.startswith("gdn.")):
        leaf = _ATTENTION_PARAMETER_NAMES[category]
    if category.startswith("kda."):
        leaf = "kda_" + category.removeprefix("kda.")
    if category in {"vision", "projector", "dit"}:
        role = projection_role(EMPTY_SLOT, term_name, category=category, scope=scope)
    else:
        role = projection_role(EMPTY_SLOT, leaf, category=category, scope=scope)
    if role.startswith("dense_mlp.") and leaf in {"gate", "up", "gate_up", "down"}:
        leaf = f"dense_{leaf}"
    elif role.startswith("moe.shared.") and leaf in {"gate", "up", "gate_up", "down"}:
        leaf = f"shared_{leaf}"
    instance = "*" if scope in {"head", "embed"} else f"l{layer}"
    if instance_tag:
        instance = instance_tag
    elif scope == "vision" and (role in {LinearRole.VISION_PATCH, LinearRole.EMBEDDING,
                                         LinearRole.MULTIMODAL_PROJECTOR}):
        instance = "*"
    return (("linear_role", role), ("parameter_id", f"{scope}:{instance}:{leaf}"))


def _tagged_parameter_execution(
    term_name: str, family: str, layer: int, *, is_draft: bool, quant: OpQuantContract,
    execution: OpExecutionContract, scope: str = "body", category: str = "",
    op_role: str = "", instance_tag: str = "",
) -> Slot[OpExecutionContract]:
    lowering, token_work = execution.lowering, execution.token_work
    if lowering.linear_role.present and token_work.parameter_id.present:
        return EMPTY_SLOT
    if not category and not quant.packed_weight_bytes.value_or(0) and family not in {"embedding", "logits", "lm_head", "engram_gather"}:
        return EMPTY_SLOT
    if not category and execution.matrix.present:
        category = domain_id_text(execution.matrix.value.quant_category)
    sem_fam = domain_id_text(lowering.semantic_family)
    if is_draft or op_role == "draft":
        scope = "draft"
    elif (
        op_role == "vision_encode" or category in {"vision", "projector", "vision_pos"}
        or family.startswith("vision") or sem_fam.startswith(("vision", "media", "aligner")) or "merger" in sem_fam
    ):
        scope = "vision"
    elif op_role == "denoise" or category == "dit" or sem_fam.startswith("dit"):
        scope = "diffusion"
    sem_leaf_val = _VISION_SEMANTIC_PARAM_NAMES.get(sem_fam)
    sem_leaf = "" if sem_leaf_val is None else sem_leaf_val
    fam_term_val = _FAMILY_PARAM_TERMS.get(family)
    fam_term = family if fam_term_val is None else fam_term_val
    effective_term = term_name or sem_leaf or sem_fam or fam_term
    (_, role), (_, parameter) = linear_parameter_metadata(
        effective_term, category, layer=layer, scope=scope, family=family, instance_tag=instance_tag,
    )
    return Slot.of(replace(
        execution,
        lowering=lowering if lowering.linear_role.present else replace(lowering, linear_role=Slot.of(OpFamilyId(role))),
        token_work=token_work if token_work.parameter_id.present else replace(token_work, parameter_id=Slot.of(ParameterSelectorId(parameter))),
    ))


def _tag_parameter_node(node: LogicalOpNode, *, scope: str = "body", category: str = "") -> LogicalOpNode:
    """Attach semantic linear role and parameter identity directly on a pure SSA node."""
    low, tw, moe = node.execution.lowering, node.execution.token_work, node.execution.moe
    sem_fam = domain_id_text(low.semantic_family)
    lr = domain_id_text(low.linear_role)
    ffn = moe.ffn_role.text_or("")
    emb = tw.embedding_role.text_or("")
    sem_hint_val = _VISION_SEMANTIC_PARAM_NAMES.get(sem_fam)
    sem_hint = "" if sem_hint_val is None else sem_hint_val
    sk_hint_val = _FAMILY_PARAM_TERMS.get(node.semantic_kind)
    sk_hint = "" if sk_hint_val is None else sk_hint_val
    hint = lr or sem_hint or sem_fam or ffn or emb or sk_hint
    inst = "*" if (node.role == "denoise" and node.layer_idx < 0) else ""
    updated = _tagged_parameter_execution(
        hint, node.semantic_kind, node.layer_idx, is_draft=node.role == "draft", quant=node.quant,
        execution=node.execution, scope=scope, category=category, op_role=node.role, instance_tag=inst,
    )
    return replace(node, execution=updated.value) if updated.present else node


tag_parameter_node = _tag_parameter_node


def role_width(role: str, parallel: ParallelSpec) -> int:
    """Resolve the local width that owns ``role``."""
    plan = parallel.linear_sharding
    if role in ATTENTION_INPUT_ROLES:
        return plan.width("attention_input")
    if role in ATTENTION_ROLES:
        return plan.width("attention_output")
    if role in DENSE_MLP_ROLES:
        return plan.width("dense_mlp")
    if role in SHARED_EXPERT_ROLES:
        return plan.width("shared_expert")
    if role in LINEAR_ROLES:
        return plan.width("linear_attention")
    if role in LOGIT_ROLES:
        return plan.width("logits")
    return ONE


def _output_local(logical: int, width: int) -> int:
    """Exact per-rank output-feature extent of one column-sharded matrix.

    A packed input projection splits its declared output features, and the
    weight block scale lives on the (never split) input axis, so the local
    extent is the exact ceiling division - no block-granule padding.
    """
    if width <= ONE:
        return int(logical)
    return (int(logical) + int(width) - ONE) // int(width)


class _WeightPlacement(Protocol):
    def _padded_local(self, logical: int, width: int) -> int: ...

    def _term_role(self) -> str: ...


def _padded_local(logical: int, width: int, term: _WeightPlacement) -> int:
    """Forward the projection placement caller to its weight term."""
    return term._padded_local(logical, width)


def _term_role(term: _WeightPlacement) -> str:
    """Forward the catalog weights caller to its weight term."""
    return term._term_role()
