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

from math import gcd
from typing import Any

from mindie_agent.sim.schema.common import ModelingError, align_up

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


_EMBEDDING_TERMS = frozenset({"embedding", "markov_embed"})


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
    if name in {"mla.q_a", "mla.q_b", "mla.q_proj", "mla.kv_a", "mla.g", "attn.qkv", "attn.gate"}:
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


def projection_role(plan: Any, term_name: str, *, scope: str) -> str:
    """Return the declared placement role of one weight term, or ``""``."""
    del plan
    name = str(term_name)
    if scope and scope not in {"target", "mtp", "dspark", "draft"}:
        raise ModelingError(f"projection_scope_unknown:{scope}")
    if name == "markov_embed" or name in _EMBEDDING_TERMS:
        return ""
    return _role_from_name_category(name, "")


def role_width(role: str, parallel: Any) -> int:
    """Resolve the local width that owns ``role``."""
    if role in ATTENTION_INPUT_ROLES:
        dcp_lin = int(parallel.dcp_linear_tp or ONE)
        return dcp_lin if dcp_lin > ONE else int(parallel.q_proj_tp or ONE)
    if role in ATTENTION_ROLES:
        dcp_lin = int(parallel.dcp_linear_tp or ONE)
        return dcp_lin if dcp_lin > ONE else int(parallel.o_proj_tp or ONE)
    if role in DENSE_MLP_ROLES:
        return int(parallel.mlp_tp or ONE)
    if role in SHARED_EXPERT_ROLES:
        return int(parallel.shared_expert_tp or ONE)
    if role == ROLE_LINEAR_GATE:
        # The low-rank decay/gate matrices are local to the token-owning rank.
        return ONE
    if role in LINEAR_ROLES:
        return int(parallel.linear_proj_tp or ONE)
    if role in LOGIT_ROLES:
        return int(parallel.lm_head_tp or ONE)
    return ONE


def _padding_granule(width: int, term: Any) -> int:
    granule = max(ONE, int(width))
    quant = getattr(term, "quant", None) or getattr(term, "runtime_quant", None)  # ALLOWED_REFLECT: optional term or layer attributes
    block = getattr(quant, "weight_block", (ZERO, ZERO)) if quant is not None else (ZERO, ZERO)  # ALLOWED_REFLECT: optional term or layer attributes
    if block and len(block) > ONE:
        columns = max(ONE, int(block[ONE]))
        granule = int(granule * columns // gcd(granule, columns))
    return granule


def _padded_local(logical: int, width: int, term: Any) -> int:
    if width <= ONE:
        return int(logical)
    local = (int(logical) + width - ONE) // width
    return int(align_up(local, _padding_granule(width, term)))


def _output_local(logical: int, width: int) -> int:
    """Exact per-rank output-feature extent of one column-sharded matrix.

    A packed input projection splits its declared output features, and the
    weight block scale lives on the (never split) input axis, so the local
    extent is the exact ceiling division - no block-granule padding.
    """
    if width <= ONE:
        return int(logical)
    return (int(logical) + int(width) - ONE) // int(width)


def _kv_out_local_rows(term: Any, width: int) -> int:
    """Per-rank KV rows preserving whole KV heads (replicating when heads < width)."""
    units = int(getattr(term, "units", ZERO) or ZERO)  # ALLOWED_REFLECT: optional term or layer attributes
    unit_width = int(getattr(term, "unit_width", ZERO) or ZERO)  # ALLOWED_REFLECT: optional term or layer attributes
    if units <= ZERO or unit_width <= ZERO:
        raise ModelingError(f"catalog_kv_shard_granularity_missing:{term.name}")
    if width <= ONE:
        return int(term.rows)
    local_units = max(ONE, (units + int(width) - ONE) // int(width))
    return local_units * unit_width


def _term_role(term: Any) -> str:
    declared = str(getattr(term, "placement_role", "") or "")  # ALLOWED_REFLECT: optional term or layer attributes
    if declared:
        return declared
    return _role_from_name_category(str(term.name), str(term.category))
