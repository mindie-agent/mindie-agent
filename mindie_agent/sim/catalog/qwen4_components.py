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

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import EngramSpec
from mindie_agent.sim.schema.runtime_contracts import Software

from .cache_sizes import exact_element_bytes
from .speculative_state import PHASE_DECODE, resolve_speculative_query_tokens
from .weight_terms import WeightTerm, _t

DEFAULT_PLE_CONV_KERNEL = 4


PLE_STORAGE_KIND = "ple_ngram_conv"


def is_ple_engram(engram: EngramSpec) -> bool:
    """Structural predicate distinguishing per-layer n-gram conv PLE from shared Engram."""
    storage_kind = next((value for key, value in reversed(engram.source) if key == "storage_kind"), "")
    return storage_kind == PLE_STORAGE_KIND or any(key == "ple_conv_kernel_size" for key, _ in engram.source)


def ple_conv_kernel_size(engram: EngramSpec) -> int:
    for key, value in reversed(engram.source):
        if key == "ple_conv_kernel_size":
            return int(value)
    return DEFAULT_PLE_CONV_KERNEL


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
    if not model.engram.present:
        return []
    engram = model.engram.value
    return [
        WeightTerm(f"ple_table_{table.table_id}", table.rows, table.width, "engram_table", "out_tp", 1)
        for table in engram.tables
    ]


def ple_gate_terms_by_layer(model: ModelSpec) -> dict[int, list[WeightTerm]]:
    """Per-layer PLE projection, norm, and depthwise conv weight terms."""
    if not model.engram.present:
        return {}
    engram = model.engram.value
    hc = max((p.hc_mult for p in model.layer_plans), default=1)
    h = model.hidden_size
    hc_h = hc * h
    embed = engram.columns_per_table * engram.width
    conv_k = ple_conv_kernel_size(engram)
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


def is_qwen4_exp_ple(engram: Slot[EngramSpec]) -> bool:
    """Structural predicate for per-layer n-gram conv PLE (zero model-name checks)."""
    return engram.present and is_ple_engram(engram.value)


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
    if not plan.indexer or plan.index_heads <= 0 or plan.index_dim <= 0:
        return []
    return [
        _t("index_qk_proj", (plan.index_heads + 1) * plan.index_dim, model.hidden_size, "indexer"),
        _t("indexer_q_norm", plan.index_dim, 1, "norm"),
        _t("indexer_k_norm", plan.index_dim, 1, "norm"),
    ]


def ple_conv_state_bytes(
    model: ModelSpec, runtime: Slot[Software] = EMPTY_SLOT, *, query_tokens: Slot[int] = EMPTY_SLOT,
) -> float:
    """Structural per-request PLE conv state bytes using ``model.activation_dtype``."""
    if not is_qwen4_exp_ple(model.engram):
        return 0.0
    engram = model.engram.value
    conv_k = ple_conv_kernel_size(engram)
    conv_state_len = (conv_k - 1) * int(engram.max_ngram)
    if query_tokens.present:
        num_spec = max(0, query_tokens.value - 1)
    elif runtime.present:
        num_spec = max(0, resolve_speculative_query_tokens(runtime.value, phase=PHASE_DECODE) - 1)
    else:
        num_spec = 0
    hc = max((int(p.hc_mult) for p in model.layer_plans), default=1) or 1
    elem_bytes = exact_element_bytes(1, model.activation_dtype)
    return float((conv_state_len + num_spec) * hc * int(model.hidden_size) * elem_bytes)
