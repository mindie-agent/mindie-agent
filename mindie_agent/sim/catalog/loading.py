# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline model loading and normalization shared by the catalog entry points."""
from __future__ import annotations

import difflib
import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec

from .checkpoint_models import CHECKPOINT_MODELS
from .fleet import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
)
from .fleet import (
    CORE_CATALOG_ENTRIES as CATALOG,
)
from .fleet import (
    CORE_MODEL_ALIASES as MODEL_ALIASES,
)
from .specs import build_model_spec

CONFIG_DIR = Path(__file__).resolve().parent.parent / "_data" / "model_configs"

# Raw serving spellings that are not already declared by the fleet registry.
# Kept here so both ``sim`` and ``profiler`` resolve them through one catalog.
MODEL_ALIASES.update({
    "qwen3-30b": "qwen3-30b-a3b",
    "qwen3.8-2.4t": "qwen3.8-2.4t-a95b",
})

_HIGH_PRECISION_NATIVE = frozenset({"fp32", "bf16", "fp16", "hf32"})


def _catalog_key(key: str) -> str:
    """Normalize declared catalog labels while preserving local path spelling."""
    aliases = {**MODEL_ALIASES, **ARCHITECTURE_PRESET_ALIASES}
    if key in aliases:
        return aliases[key]
    normalized = str(key).strip().lower()
    if normalized in aliases:
        return aliases[normalized]
    if normalized in CATALOG or normalized in ARCHITECTURE_PRESET_CATALOG or normalized in CHECKPOINT_MODELS:
        return normalized
    return key


_NATIVE_DTYPE_ALIASES = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}


def _canonical_native_dtype(raw: Any) -> str:
    key = str(raw or "").strip().lower()
    return _NATIVE_DTYPE_ALIASES.get(key, key)


def normalize_model(model: ModelSpec) -> ModelSpec:
    native_fmt = next(
        (canon for fmt in (model.activation_dtype, model.compute_dtype, model.weight_dtype)
         if (canon := _canonical_native_dtype(fmt)) in _HIGH_PRECISION_NATIVE),
        "bf16",
    )
    quant = model.quant or QuantSpec(
        name=model.quantization, weight_format=model.weight_dtype,
        expert_weight_format=model.weight_dtype, activation_format=model.activation_dtype,
        kv_dtype=model.kv_dtype, native_format=native_fmt,
    )
    if model.layer_plans:
        if len(model.layer_plans) != model.layers:
            raise ModelingError("layer_plan_count_differs_from_layers")
        from .paired_sfa import normalize_formats
        return normalize_formats(replace(model, quant=quant))
    dimensions = {
        "num_heads": model.num_heads, "num_kv_heads": model.num_kv_heads or model.num_heads,
        "head_dim": model.head_dim, "intermediate_size": model.intermediate_size,
        "num_experts": model.num_experts, "top_k": model.top_k,
        "moe_intermediate_size": model.moe_intermediate_size,
        "num_shared_experts": model.num_shared_experts,
        "zero_expert_num": int(model.zero_expert_num),
    }
    if model.mla:
        dimensions.update({
            name: getattr(model.mla, name) for name in  # ALLOWED_REFLECT: declared MLA dimensions
            ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
             "o_lora_rank", "o_groups")
        })
        dimensions.update(mla_variant="latent_mla", index_heads=model.mla.index_n_heads,
                          index_dim=model.mla.index_head_dim, index_topk=model.mla.index_topk,
                          indexer=bool(model.mla.index_topk), owns_index_k=bool(model.mla.index_topk),
                          index_query_per_layer=bool(model.mla.index_topk))
        dimensions.update(compress_ratio=model.mla.compress_ratio, window=model.mla.sliding_window,
                          cache_kind="window_compressed" if model.mla.compress_ratio else "dense",
                          compressor_kind="weighted_pool" if model.mla.compress_ratio else "none",
                          compressor_state_rows=model.mla.compress_ratio)
    attention = {"mha": "gqa", "dsa": "mla", "csa": "mla"}.get(model.attention, model.attention)
    plans = tuple(LayerPlan(
        index=index, attention=attention, ffn=model.ffn, architecture=attention,
        kv_owner_layer_id=index, index_k_owner_layer_id=index, owns_long_kv=True, **dimensions,
    ) for index in range(model.layers))
    return replace(model, quant=quant, layer_plans=plans)


def has_builtin_model(key: str) -> bool:
    key = _catalog_key(key)
    return key in CATALOG or key in ARCHITECTURE_PRESET_CATALOG or key in CHECKPOINT_MODELS


@cache
def _load_builtin_model(key: str) -> ModelSpec:
    entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
    if key in CHECKPOINT_MODELS:
        return build_model_spec(key, CHECKPOINT_MODELS[key])
    path = CONFIG_DIR / entries[key]
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"model_config_unreadable:{key}:{type(exc).__name__}") from exc
    return build_model_spec(key, config)


def load_model(key: str, *, config_root: str | Path | None = None) -> ModelSpec:
    key = str(key)
    key = _catalog_key(key)
    entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
    if config_root is None and has_builtin_model(key):
        return _load_builtin_model(key)
    root = Path(config_root) if config_root is not None else CONFIG_DIR
    path = root / entries[key] if key in entries else Path(key).expanduser()
    if path.is_dir():
        path = path / "config.json"
    if key in entries and config_root is not None and not path.is_file():
        fallback = root / Path(entries[key]).name
        if fallback.is_file():
            path = fallback
    if key not in entries and not path.is_file():
        pool = sorted(set(entries) | set(MODEL_ALIASES) | set(ARCHITECTURE_PRESET_ALIASES) | set(CHECKPOINT_MODELS))
        matches = difflib.get_close_matches(key.lower(), pool, n=3, cutoff=0.45) or sorted(CATALOG)[:3]
        raise ModelingError(
            f"model_catalog_unknown:{key} — did you mean {', '.join(matches)}? "
            "Or pass a path to HuggingFace config.json or model directory"
        )
    if path.stat().st_size > 50 * 1024 * 1024:
        raise ModelingError(f"model_config_size_exceeds_metadata_limit:{key}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"model_config_unreadable:{key}:{type(exc).__name__}") from exc
    return build_model_spec(key, config)
