# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared Qwen4 low-rank weights and persistent PLE state."""
from __future__ import annotations

from typing import Any

from mindie_agent.sim.schema.model import LayerPlan, ModelSpec

from .cache_sizes import exact_element_bytes
from .speculative_state import PHASE_DECODE, resolve_speculative_query_tokens
from .weight_terms import WeightTerm, _t

DEFAULT_PLE_CONV_KERNEL = 4


PLE_STORAGE_KIND = "ple_ngram_conv"


def is_ple_engram(engram: Any) -> bool:
    """Structural predicate distinguishing per-layer n-gram conv PLE from shared Engram."""
    if engram is None:
        return False
    src = dict(getattr(engram, "source", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
    return src.get("storage_kind") == PLE_STORAGE_KIND or "ple_conv_kernel_size" in src


def lowrank_hc_head_terms(model: ModelSpec) -> list[WeightTerm]:
    """Low-rank gated hyper-connection collapse head terms for body output."""
    hc = max((p.hc_mult for p in model.layer_plans), default=0)
    lr = max((p.hc_lowrank for p in model.layer_plans), default=0)
    hc_dim = hc * model.hidden_size
    return [
        _t("hc_head_norm", hc_dim, 1, "norm"),
        _t("hc_head_down", lr, hc_dim, "linear_param_bf16"),
        _t("hc_head_up", hc_dim, lr, "linear_param_bf16"),
    ]


def ple_table_terms(model: ModelSpec) -> list[WeightTerm]:
    """TP-sharded per-layer n-gram embedding table weight terms."""
    engram = model.engram
    if engram is None:
        return []
    return [
        WeightTerm(f"ple_table_{table.table_id}", table.rows, table.width, "engram_table", "out_tp", 1)
        for table in engram.tables
    ]


def ple_gate_terms_by_layer(model: ModelSpec) -> dict[int, list[WeightTerm]]:
    """Per-layer PLE projection, norm, and depthwise conv weight terms."""
    engram = model.engram
    if engram is None:
        return {}
    hc = max((p.hc_mult for p in model.layer_plans), default=1)
    h = model.hidden_size
    hc_h = hc * h
    embed = engram.columns_per_table * engram.width
    conv_k = int(dict(engram.source).get("ple_conv_kernel_size", DEFAULT_PLE_CONV_KERNEL))
    by_layer: dict[int, list[WeightTerm]] = {}
    for table in engram.tables:
        by_layer.setdefault(table.layer_id, []).extend([
            _t("ple_kv_proj", hc_h + h, embed, "ple_proj", count=1),
            _t("ple_norm_key", hc_h, 1, "norm", count=1),
            _t("ple_norm_query", hc_h, 1, "norm", count=1),
            _t("ple_norm_conv", hc_h, 1, "norm", count=1),
            _t("ple_conv1d", hc_h, conv_k, "conv_weight_bf16", count=1),
        ])
    return by_layer


def is_qwen4_exp_ple(engram: Any) -> bool:
    """Structural predicate for per-layer n-gram conv PLE (zero model-name checks)."""
    return is_ple_engram(engram)


def lowrank_hc_layer_terms(plan: LayerPlan, model: ModelSpec) -> list[WeightTerm]:
    hc_dim = plan.hc_mult * model.hidden_size
    terms: list[WeightTerm] = []
    for part in ("attn", "ffn"):
        terms.extend([
            _t(f"hc_{part}_norm", hc_dim, 1, "norm"),
            _t(f"hc_{part}_down_inject", plan.hc_lowrank + plan.hc_mult, hc_dim, "linear_param_bf16"),
            _t(f"hc_{part}_up", hc_dim, plan.hc_lowrank, "linear_param_bf16"),
        ])
    return terms


def qsa_indexer_terms(plan: LayerPlan, model: ModelSpec) -> list[WeightTerm]:
    if not getattr(plan, "indexer", False) or plan.index_heads <= 0 or plan.index_dim <= 0:  # ALLOWED_REFLECT: runtime or catalog view
        return []
    return [
        _t("index_qk_proj", (plan.index_heads + 1) * plan.index_dim, model.hidden_size, "indexer"),
        _t("indexer_q_norm", plan.index_dim, 1, "norm"),
        _t("indexer_k_norm", plan.index_dim, 1, "norm"),
    ]


def ple_conv_state_bytes(
    model: Any, runtime: Any = None, *, query_tokens: int | None = None,
) -> float:
    """Structural per-request PLE conv state bytes using ``model.activation_dtype``."""
    engram = getattr(model, "engram", None)  # ALLOWED_REFLECT: runtime or catalog view
    if not is_ple_engram(engram):
        return 0.0
    conv_k = int(dict(engram.source).get("ple_conv_kernel_size", DEFAULT_PLE_CONV_KERNEL))
    conv_state_len = (conv_k - 1) * int(engram.max_ngram)
    if query_tokens is not None:
        num_spec = max(0, int(query_tokens) - 1)
    elif runtime is not None:
        num_spec = max(0, resolve_speculative_query_tokens(runtime, phase=PHASE_DECODE) - 1)
    else:
        num_spec = 0
    hc = max((int(p.hc_mult) for p in model.layer_plans), default=1) or 1
    elem_bytes = exact_element_bytes(1, str(getattr(model, "activation_dtype", "") or ""))  # ALLOWED_REFLECT: runtime or catalog view
    return float((conv_state_len + num_spec) * hc * int(model.hidden_size) * elem_bytes)
