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
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import decode_json_object
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec

from .checkpoint_models import CHECKPOINT_MODELS
from .checkpoint_reader import lookup_curated_checkpoint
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
from .npu_checkpoints import lookup_eco_tech_repo, normalize_model_key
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


def resolve_catalog_alias(key: str) -> str:
    """Return the normalized catalog key or preserve an undeclared spelling."""
    return _catalog_key(key)


_NATIVE_DTYPE_ALIASES = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}


def _canonical_native_dtype(raw: str) -> str:
    key = str(raw or "").strip().lower()
    return _NATIVE_DTYPE_ALIASES.get(key, key)


def normalize_model(model: ModelSpec) -> ModelSpec:
    native_fmt = next(
        (canon for fmt in (model.activation_dtype, model.compute_dtype, model.weight_dtype)
         if (canon := _canonical_native_dtype(fmt)) in _HIGH_PRECISION_NATIVE),
        "bf16",
    )
    quant = model.quant.value if model.quant.present else QuantSpec(
        name=model.quantization, weight_format=model.weight_dtype,
        expert_weight_format=model.weight_dtype, activation_format=model.activation_dtype,
        kv_dtype=model.kv_dtype, native_format=native_fmt,
    )
    if model.layer_plans:
        if len(model.layer_plans) != model.layers:
            raise ModelingError("layer_plan_count_differs_from_layers")
        from .paired_sfa import normalize_formats

        plans = model.layer_plans
        # Ratio-one projection writes long KV without retaining gated-ring state.
        if any(plan.compressor_kind == "gated_ring" and plan.compress_ratio == 1
               and plan.compressor_state_rows for plan in plans):
            plans = LayerSequence.from_layers(
                replace(plan, compressor_state_rows=0)
                if plan.compressor_kind == "gated_ring" and plan.compress_ratio == 1 else plan
                for plan in plans
            )
        return normalize_formats(replace(model, quant=Slot.of(quant), layer_plans=plans))
    attention = {"mha": "gqa", "dsa": "mla", "csa": "mla"}.get(model.attention, model.attention)
    base = LayerPlan(
        index=0, attention=attention, ffn=model.ffn, architecture=attention,
        owns_long_kv=True, num_heads=model.num_heads,
        num_kv_heads=model.num_kv_heads or model.num_heads, head_dim=model.head_dim,
        intermediate_size=model.intermediate_size, num_experts=model.num_experts,
        top_k=model.top_k, moe_intermediate_size=model.moe_intermediate_size,
        num_shared_experts=model.num_shared_experts, zero_expert_num=model.zero_expert_num,
    )
    if model.mla.present:
        mla = model.mla.value
        base = replace(
            base, q_lora_rank=mla.q_lora_rank, kv_lora_rank=mla.kv_lora_rank,
            qk_nope_head_dim=mla.qk_nope_head_dim, qk_rope_head_dim=mla.qk_rope_head_dim,
            v_head_dim=mla.v_head_dim, o_lora_rank=mla.o_lora_rank, o_groups=mla.o_groups,
            mla_variant="latent_mla", index_heads=mla.index_n_heads, index_dim=mla.index_head_dim,
            index_topk=mla.index_topk, indexer=bool(mla.index_topk), owns_index_k=bool(mla.index_topk),
            index_query_per_layer=bool(mla.index_topk), compress_ratio=mla.compress_ratio,
            window=mla.sliding_window, cache_kind="window_compressed" if mla.compress_ratio else "dense",
            compressor_kind="weighted_pool" if mla.compress_ratio else "none",
            compressor_state_rows=mla.compress_ratio,
        )
    plans = LayerSequence.from_layers(
        replace(base, index=index, kv_owner_layer_id=index, index_k_owner_layer_id=index)
        for index in range(model.layers)
    )
    return replace(model, quant=Slot.of(quant), layer_plans=plans)


def has_builtin_model(key: str) -> bool:
    key = _catalog_key(key)
    return key in CATALOG or key in ARCHITECTURE_PRESET_CATALOG or key in CHECKPOINT_MODELS


def _read_builtin_model(key: str) -> ModelSpec:
    entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
    if key in CHECKPOINT_MODELS:
        return build_model_spec(key, CHECKPOINT_MODELS[key])
    path = CONFIG_DIR / entries[key]
    try:
        config = decode_json_object(path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelingError(f"model_config_unreadable:{key}:{type(exc).__name__}") from exc
    return build_model_spec(key, config)


_load_builtin_model: Callable[[str], ModelSpec] = lru_cache(
    len(CATALOG) + len(ARCHITECTURE_PRESET_CATALOG) + len(CHECKPOINT_MODELS),
)(_read_builtin_model)


class ModelCatalogMiss(ModelingError):
    """The requested key has no catalog entry or explicit config path."""


def load_model(key: str, *, config_root: Slot[Path] = EMPTY_SLOT) -> ModelSpec:
    """Load catalog geometry, including structural lookup by a curated repository ID."""
    key = str(key)
    key = _catalog_key(key)
    entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
    if not config_root.present and has_builtin_model(key):
        return _load_builtin_model(key)
    root = config_root.value_or(CONFIG_DIR)
    path = root / entries[key] if key in entries else Path(key).expanduser()
    if path.is_dir():
        path = path / "config.json"
    if key not in entries and not path.is_file():
        curated = lookup_curated_checkpoint(key)
        repo_id = key
        if not curated.present:
            eco_repo = lookup_eco_tech_repo(key)
            if eco_repo.present:
                repo_id = eco_repo.value
                curated = lookup_curated_checkpoint(repo_id)
        if curated.present:
            canonical = normalize_model_key(repo_id)
            if has_builtin_model(canonical):
                return replace(load_model(canonical, config_root=config_root), checkpoint_repo_id=repo_id)
        pool = sorted(set(entries) | set(MODEL_ALIASES) | set(ARCHITECTURE_PRESET_ALIASES) | set(CHECKPOINT_MODELS))
        matches = difflib.get_close_matches(key.lower(), pool, n=3, cutoff=0.45) or sorted(CATALOG)[:3]
        raise ModelCatalogMiss(
            f"model_catalog_unknown:{key} — did you mean {', '.join(matches)}? "
            "Or pass a path to HuggingFace config.json or model directory"
        )
    try:
        if path.stat().st_size > 50 * 1024 * 1024:
            raise ModelingError(f"model_config_size_exceeds_metadata_limit:{key}")
        config = decode_json_object(path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelingError(f"model_config_unreadable:{key}:{type(exc).__name__}") from exc
    return build_model_spec(key, config)



def public_checkpoint_model_name(model: ModelSpec, identity: str) -> str:
    """Name a local configuration using an existing catalog ID or metadata digest."""
    key = resolve_catalog_alias(model.name)
    if has_builtin_model(key):
        return key
    profile = next(
        (value for name, value in reversed(model.catalog_facts) if name == "profile"), "generic",
    )
    if not isinstance(profile, str):
        raise ModelingError("catalog_profile_requires_string")
    family = "checkpoint" if profile == "generic" else profile.removeprefix("standard_")
    return f"{family}-{identity.removeprefix('sha256:')[:12]}"
