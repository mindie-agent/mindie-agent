# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve text-layer geometries and per-module storage from HF and ModelSlim JSON."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

Document = Mapping[str, object]


class WeightType(StrEnum):
    BF16 = "BF16"
    FP16 = "FP16"
    FP32 = "FP32"
    MX4 = "W4A8_MXFP"
    MX8 = "W8A8_MXFP8"
    INT4 = "W4A8_DYNAMIC"
    INT8 = "W8A8_DYNAMIC"
    FP8 = "FP8_DYNAMIC"
    INT4_FLOAT = "W4A16_COMPRESSED"
    MX4_FLOAT = "W4A16_MXFP4"


class CacheType(StrEnum):
    BF16 = "BF16"
    FP16 = "FP16"
    FP32 = "FP32"
    MX8 = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    FP8 = "QK_FP8_DYNAMIC"
    INT8 = "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"
    INDEX_INT8 = "QK_INT8_DYNAMIC"
    FAK = "FAKQuant"
    FA = "FAQuant"
    C8 = "C8"


class RegionKind(StrEnum):
    MOE = "moe"
    DENSE = "dense"
    GDN = "gdn"
    KDA = "kda"
    QSA = "qsa"
    MLA = "mla"
    SPARSE_MLA = "sparse_mla"
    FULL = "full_attention"
    SPARSE = "sparse_attention"
    SLIDING = "sliding_attention"


@dataclass(frozen=True, slots=True)
class FeedForward:
    kind: RegionKind
    width: int
    experts: int
    top_k: int
    shared_width: int
    routed_hidden: int
    shared_gate: bool
    gated: bool


@dataclass(frozen=True, slots=True)
class StateAttention:
    kind: RegionKind
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    convolution: int
    state_dtype: WeightType
    full_rank_gate: bool


@dataclass(frozen=True, slots=True)
class Attention:
    kind: RegionKind
    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    q_rank: int
    kv_rank: int
    rope_dim: int
    out_rank: int
    out_groups: int
    output_gate: bool
    index_heads: int
    index_dim: int
    budget: int
    compression: int
    window: int
    kv_owner: bool
    index_owner: bool


@dataclass(frozen=True, slots=True)
class Precision:
    native: WeightType
    weights: tuple[tuple[str, WeightType], ...]
    kv: CacheType
    indexer: CacheType
    fa_quant_type: str
    group_size: int
    fp8_block: tuple[int, int]
    fp8_scale_bytes: int
    offsets: frozenset[str]
    scale_biases: frozenset[str]

    def storage_module(self, module: str) -> str:
        # Gated GQA can store gate rows, scales and offsets alongside Q.
        if module == "attention.gate_proj" and module not in dict(self.weights):
            return "attention.q_proj"
        return module

    def weight(self, module: str) -> WeightType:
        module = self.storage_module(module)
        values = dict(self.weights)
        if module in values:
            return values[module]
        family = module.partition(".")[0]
        if family in values:
            return values[family]
        return self.native

    def scope(self, *families: str, cache: bool = False) -> Precision:
        def used(name: str) -> bool:
            return name.partition(".")[0] in families

        scoped = replace(self, weights=tuple((k, v) for k, v in self.weights if used(k)),
                         offsets=frozenset(filter(used, self.offsets)),
                         scale_biases=frozenset(filter(used, self.scale_biases)))
        if cache:
            return scoped
        native = CacheType(self.native)
        return replace(scoped, kv=native, indexer=native, fa_quant_type="")


@dataclass(frozen=True, slots=True)
class LayerGroup:
    layer_ids: tuple[int, ...]
    shape: FeedForward | StateAttention | Attention
    precision: Precision


@dataclass(frozen=True, slots=True)
class Architecture:
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    max_position_embeddings: int
    groups: tuple[LayerGroup, ...]


def _section(doc: Document, *names: str) -> Document:
    for name in names:
        if name in doc and doc[name] is not None:
            value = doc[name]
            if not isinstance(value, dict):
                raise ValueError(f"expected object for {name}")
            return value
    return {}


def _int(doc: Document, *names: str, default: int = 0) -> int:
    for name in names:
        if name in doc and doc[name] is not None:
            value = doc[name]
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid integer {name}")
            return value
    return default


def _positive(**values: int) -> None:
    for key, value in values.items():
        if value <= 0:
            raise ValueError(f"missing or non-positive {key}")


def _string(doc: Document, *names: str, default: str = "") -> str:
    for key in names:
        if key in doc and doc[key] is not None:
            value = doc[key]
            if not isinstance(value, str):
                raise ValueError(f"expected string for {key}")
            return value
    return default


def _array(doc: Document, name: str) -> list[object]:
    if name not in doc:
        return []
    value = doc[name]
    if not isinstance(value, list):
        raise ValueError(f"expected array for {name}")
    return value


def _indices(doc: Document, key: str) -> set[int]:
    values = _array(doc, key)
    indices = {x for x in values if type(x) is int and x >= 0}
    if len(indices) != len(values):
        raise ValueError(f"invalid or duplicate {key} indices")
    return indices


def _mask(values: list[object], layers: int) -> set[int]:
    if len(values) != layers or any(type(v) is not int or v not in (0, 1) for v in values):
        raise ValueError("expected a binary mask per layer")
    return {i for i, v in enumerate(values) if v}


def _weight(raw: str, native: WeightType) -> WeightType:
    aliases = {
        "BFLOAT16": "BF16", "FLOAT16": "FP16", "FLOAT32": "FP32", "FLOAT": native.value,
        "NONE": native.value, "W4A8": "W4A8_DYNAMIC", "W8A8": "W8A8_DYNAMIC", "W8A8C8": "W8A8_DYNAMIC",
        "MXFP4": "W4A8_MXFP", "W4A8_MXFP4": "W4A8_MXFP", "MXFP8": "W8A8_MXFP8",
        "W8A8_MXFP": "W8A8_MXFP8", "FP8": "FP8_DYNAMIC", "W8A8_FP8": "FP8_DYNAMIC",
    }
    key = raw.removeprefix("torch.").upper()
    if key in aliases:
        key = aliases[key]
    return WeightType(key)


def _floating(raw: str) -> WeightType:
    dtype = _weight(raw, WeightType.BF16)
    if dtype not in (WeightType.BF16, WeightType.FP16, WeightType.FP32):
        raise ValueError(f"expected a floating activation or state dtype, got {raw}")
    return dtype


def _cache(raw: str) -> CacheType:
    aliases = {
        "BFLOAT16": "BF16", "FLOAT16": "FP16", "FP8": "QK_FP8_DYNAMIC", "FP8_DYNAMIC": "QK_FP8_DYNAMIC",
        "MXFP8": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL", "FAKQUANT": "FAKQuant", "FAQUANT": "FAQuant",
    }
    return CacheType(aliases[raw.upper()] if raw.upper() in aliases else raw.upper())


def _hf_weights(cfg: Document, quant: Document, native: WeightType) -> dict[str, WeightType]:
    method = _string(quant, "quant_method").lower()
    if not method:
        return {}
    if method == "compressed-tensors":
        groups = _section(quant, "config_groups")
        if len(groups) != 1:
            raise ValueError("supply explicit per-module dtypes for multiple compressed tensor groups")
        group = _section(groups, *groups)
        weights = _section(group, "weights")
        if _int(weights, "num_bits") != 4:
            raise ValueError("unsupported compressed weight precision")
        inputs = _section(group, "input_activations")
        if inputs and _int(inputs, "num_bits") != 8:
            raise ValueError("unsupported compressed activation precision")
        if _string(weights, "type") == "float":
            routed = WeightType.MX4 if inputs else WeightType.MX4_FLOAT
        else:
            routed = WeightType.INT4 if inputs else WeightType.INT4_FLOAT
        # An ignore rule is a checkpoint declaration, never execute a regex from a config.
        ignore = _array(quant, "ignore")
        result = {"routed": routed}
        for family, marker in (("shared", "shared_expert"), ("attention", "self_attn"), ("dense", "mlp")):
            if not any(isinstance(pattern, str) and marker in pattern for pattern in ignore):
                result[family] = routed
        return result
    if method not in ("fp8", "deepseek_v4_fp8", "mxfp8", "mxfp4", "quarot_msmodelslim_mxfp8_mxfp4"):
        raise ValueError(f"unsupported HF quantization {method}, supply --quant-desc")
    base = WeightType.FP8 if method in ("fp8", "deepseek_v4_fp8") else WeightType.MX8
    expert = _string(quant, "expert_dtype", default=_string(cfg, "expert_dtype"))
    routed = WeightType.MX4 if expert in ("fp4", "mxfp4") or "mxfp4" in method else base
    if expert and expert not in ("fp4", "mxfp4", "fp8"):
        routed = _weight(expert, native)
    return {"routed": routed, "shared": base, "attention": base, "dense": base}


_LAYERS = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
_FUSED = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}
_FFN_ALIASES = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}


def _modules(key: str, pattern: str) -> tuple[str, ...]:
    """Resolve packed operands identically for weights, offsets and scale biases."""
    parent, _, tail = key.partition(".")
    if parent == "mlp":
        if tail.startswith("experts."):
            family, tail = "routed", tail.rsplit(".", 1)[-1]
        elif tail.startswith(("shared_expert.", "shared_experts.", "share_expert.")):
            family, tail = "shared", tail.rsplit(".", 1)[-1]
        elif tail in ("gate", "router", "shared_expert_gate"):
            return ("router.shared_expert_gate" if tail == "shared_expert_gate" else "router.gate",)
        else:
            family = "dense"
        if tail in _FFN_ALIASES:
            tail = _FFN_ALIASES[tail]
    elif parent in ("linear_attn", "self_attn", "attention", "attn"):
        state = parent == "linear_attn" or pattern in ("linear_attention", "kda", "gdn")
        family = "linear" if state else "attention"
        if state and tail == "o_proj":
            tail = "out_proj"
    else:
        return ()
    if tail in _FUSED:
        return tuple(f"{family}.{proj}" for proj in _FUSED[tail])
    return (f"{family}.{tail}",)


def _precisions(cfg: Document, desc: Document, patterns: tuple[str, ...]) -> tuple[Precision, ...]:
    layers = len(patterns)
    native = _floating(_string(cfg, "dtype", "torch_dtype", default="BF16"))
    quant = _section(cfg, "quantization_config")
    defaults = _hf_weights(cfg, quant, native) if "model_quant_type" not in desc else {}
    if "model_quant_type" in desc:
        tag = _weight(_string(desc, "model_quant_type"), native)
        defaults["routed"] = tag
        if tag in (WeightType.INT8, WeightType.MX8):
            defaults.update(shared=tag, attention=tag, dense=tag, linear=tag)
    fa = _string(desc, "fa_quant_type")
    kv = _string(desc, "kv_cache_type", "kv_quant_type", default=_string(
        quant, "kv_cache_dtype", default=_string(cfg, "kv_cache_dtype", "kv_dtype", default=fa or native.value),
    ))
    index = _string(desc, "indexer_quant_type", default=native.value)
    block = _array(quant, "weight_block_size") or [128, 128]
    if len(block) != 2 or type(block[0]) is not int or type(block[1]) is not int or min(block[0], block[1]) < 1:
        raise ValueError("invalid fp8 weight block")
    scales = 1 if _string(quant, "scale_fmt") in ("ue8m0", "e8m0") else 4
    per_layer: dict[int, dict[str, WeightType]] = defaultdict(dict)
    offsets: dict[int, set[str]] = defaultdict(set)
    biases: dict[int, set[str]] = defaultdict(set)
    caches: dict[int, CacheType] = {}
    indices: dict[int, CacheType] = {}
    for name, raw in desc.items():
        if "mtp." in name or "vision." in name or "visual." in name or "vision_model." in name:
            continue
        match = _LAYERS.search(name)
        if not match:
            continue
        layer, key = int(match[1]), match[2]
        if layer >= layers:
            raise ValueError(f"quantization outside model layers: {layer}")
        if key.endswith(".quant_type") and key.startswith(("self_attn.", "attention.", "attn.")):
            target = indices if ".indexer." in key else caches
            storage = _cache(_string(desc, name))
            if target.setdefault(layer, storage) != storage:
                raise ValueError(f"inconsistent attention cache dtypes at layer {layer}")
        elif key.endswith((".weight_offset", ".scale_bias")):
            modules = _modules(key.rpartition(".")[0], patterns[layer])
            (biases if key.endswith(".scale_bias") else offsets)[layer].update(modules)
        elif key.endswith(".weight") and (modules := _modules(key[:-7], patterns[layer])):
            if not isinstance(raw, str):
                raise ValueError(f"expected dtype for {name}")
            dtype = _weight(raw, native)
            for module in modules:
                if per_layer[layer].setdefault(module, dtype) != dtype:
                    raise ValueError(f"mixed expert or conflicting projection dtypes: {layer} {module}")
    compressed = _section(quant, "config_groups")
    weights = _section(_section(compressed, *compressed), "weights") if len(compressed) == 1 else {}
    group = _int(desc, "group_size", default=_int(weights, "group_size"))
    if group not in (0, 32) and any(
        v in (WeightType.MX4, WeightType.MX8, WeightType.MX4_FLOAT)
        for row in (defaults, *per_layer.values()) for v in row.values()
    ):
        raise ValueError("MXFP weights require groups of 32")
    return tuple(Precision(
        native, tuple(sorted((defaults | per_layer[i]).items())),
        caches[i] if i in caches else _cache(kv), indices[i] if i in indices else _cache(index),
        fa, group, (block[0], block[1]), scales, frozenset(offsets[i]), frozenset(biases[i]),
    ) for i in range(layers))


def _moe_ids(cfg: Document, layers: int) -> set[int]:
    if "moe_layer_list" in cfg:
        ids = _indices(cfg, "moe_layer_list")
    elif "mlp_layer_types" in cfg:
        kinds = _array(cfg, "mlp_layer_types")
        if any(k not in ("dense", "sparse", "moe") for k in kinds):
            raise ValueError("unrecognized MLP layer type")
        ids = _mask([int(k != "dense") for k in kinds], layers)
    elif "moe_layer_freq" in cfg and isinstance(cfg["moe_layer_freq"], list):
        ids = _mask(_array(cfg, "moe_layer_freq"), layers)
    else:
        start = _int(cfg, "first_k_dense_replace", "first_k_dense_layers")
        step = _int(cfg, "moe_layer_freq", "decoder_sparse_step", default=1)
        _positive(moe_layer_freq=step)
        ids = set(range(start + step - 1, layers, step)) - _indices(cfg, "mlp_only_layers")
    if not ids or max(ids) >= layers:
        raise ValueError("invalid MoE layer selection")
    return ids


def _attention_pattern(cfg: Document, layers: int, linear: Document) -> tuple[str, ...]:
    types = _array(cfg, "layer_types") or _array(cfg, "layer_attention_schedule")
    if types:
        allowed = {"full_attention", "linear_attention", "sliding_attention", "deepseek_sparse_attention",
                   "sparse_attention", "kda", "mla", "gdn", "gqa", "qsa", "indexed_attention", "swa",
                   "compressed_sparse_attention", "heavily_compressed_attention"}
        if len(types) == layers + _int(cfg, "num_nextn_predict_layers"):
            types = types[:layers]
        if len(types) != layers or any(not isinstance(t, str) or t not in allowed for t in types):
            raise ValueError("invalid attention layer_types")
        return tuple(str(t) for t in types)
    if "kda_layers" in linear or "full_attn_layers" in linear:
        kda = _indices(linear, "kda_layers")
        full = _indices(linear, "full_attn_layers")
        base = 0 if 0 in kda | full else 1
        all_layers = set(range(base, base + layers))
        if "full_attn_layers" not in linear:
            full = all_layers - kda
        if "kda_layers" not in linear:
            kda = all_layers - full
        if kda & full or kda | full != all_layers:
            raise ValueError("KDA and full attention must partition text layers")
        return tuple("kda" if i + base in kda else "full_attention" for i in range(layers))
    interval = _int(cfg, "full_attention_interval", default=1)
    _positive(full_attention_interval=interval)
    return tuple("linear_attention" if (i + 1) % interval else "full_attention" for i in range(layers))


def _state(cfg: Document, linear: Document, pattern: str) -> StateAttention:
    heads = _int(linear, "num_heads")
    dim = _int(linear, "head_dim")
    kh = _int(cfg, "linear_num_key_heads", default=_int(linear, "num_k_heads", default=heads))
    vh = _int(cfg, "linear_num_value_heads", default=_int(linear, "num_v_heads", default=heads))
    kd = _int(cfg, "linear_key_head_dim", default=_int(linear, "head_k_dim", default=dim))
    vd = _int(cfg, "linear_value_head_dim", default=_int(linear, "head_v_dim", default=dim))
    conv = _int(cfg, "linear_conv_kernel_dim", default=_int(linear, "short_conv_kernel_size", "conv_kernel_size", default=1))
    _positive(key_heads=kh, value_heads=vh, key_dim=kd, value_dim=vd, convolution=conv)
    if vh % kh:
        raise ValueError("linear value heads must divide into key head groups")
    dtype = _floating(_string(cfg, "mamba_ssm_dtype", default="FP32"))
    if pattern == "linear_attention":
        pattern = _string(linear, "variant", default="kda" if linear else "gdn").lower()
    if pattern not in ("kda", "gdn"):
        raise ValueError(f"unsupported linear attention variant {pattern}")
    return StateAttention(RegionKind(pattern), kh, vh, kd, vd, conv, dtype,
                          "use_full_rank_gate" in linear and linear["use_full_rank_gate"] is True)


def _attention(cfg: Document, layer: int, pattern: str, layers: int, hidden: int, ratios: list[object]) -> Attention:
    heads = _int(cfg, "num_attention_heads")
    _positive(num_attention_heads=heads)
    sliding = pattern in ("sliding_attention", "swa")
    kv = _int(cfg, "num_key_value_heads", "num_attention_groups", default=heads)
    dim = _int(cfg, "head_dim", default=hidden // heads if hidden % heads == 0 else 0)
    if not sliding:
        kv = _int(cfg, "num_global_key_value_heads", default=kv)
        dim = _int(cfg, "global_head_dim", default=dim)
    kv_rank = _int(cfg, "kv_lora_rank")
    rope = _int(cfg, "qk_rope_head_dim")
    k_dim = _int(cfg, "qk_nope_head_dim") + rope if kv_rank else dim
    v_dim = _int(cfg, "v_head_dim", default=dim)
    _positive(kv_heads=kv, key_dim=k_dim, value_dim=v_dim)
    if heads % kv:
        raise ValueError("non-integral query heads per KV head")
    out_groups = _int(cfg, "o_groups", default=1)
    if not out_groups or heads % out_groups:
        raise ValueError("invalid output projection groups")
    sparse = _section(cfg, "sparse_attention_config")
    proxy = _section(cfg, "sparse_config")
    dsa = _section(cfg, "dsa_config")
    index_heads = _int(cfg, "index_n_heads", "indexer_n_heads", default=_int(dsa, "index_num_heads"))
    index_dim = _int(cfg, "index_head_dim", "indexer_head_dim", default=_int(dsa, "index_head_dim"))
    budget = _int(cfg, "index_topk", "indexer_budget", default=_int(dsa, "index_topk"))
    compression = _int(cfg, "indexer_compress_ratio", "index_kpool", default=1)
    window = _int(cfg, "sliding_window") if sliding or ratios else 0
    if ratios:
        ratio = ratios[layer]
        if type(ratio) is not int or ratio < 0:
            raise ValueError("invalid layer compression ratio")
        compression = ratio
        if not ratio or (ratio == 128 and "index_source_layer_ids" not in cfg):
            budget = 0
    if "use_sparse_attention" in sparse and sparse["use_sparse_attention"] is True:
        enabled = _mask(_array(sparse, "sparse_attention_freq"), layers)
        if layer in enabled:
            index_heads = _int(sparse, "sparse_num_index_heads")
            index_dim = _int(sparse, "sparse_index_dim")
            budget = _int(sparse, "sparse_topk_blocks") * _int(sparse, "sparse_block_size")
    if "enabled" in proxy and not sliding and proxy["enabled"] is True:
        index_heads = _int(proxy, "sparse_indexer_num_heads")
        index_dim = _int(proxy, "proxy_dim")
        compression = _int(proxy, "region_block_size", default=1)
        budget = _int(proxy, "topk") * compression
    if dsa and "dsa_layers" in dsa:
        indexed = _indices(dsa, "dsa_layers")
        if layer + int(0 not in indexed) not in indexed:
            budget = 0
    if pattern == "mla" and not (kv_rank or ratios):
        raise ValueError("MLA requires a KV rank or compressed cache geometry")
    if pattern in ("qsa", "sparse_attention", "indexed_attention", "deepseek_sparse_attention") and not budget:
        raise ValueError("sparse attention requires an index budget")
    if pattern in ("qsa", "gqa") and (kv_rank or ratios):
        raise ValueError("conflicting GQA and latent cache geometry")
    if pattern == "gqa":
        budget = 0
    grouped = "indexer_budget" in cfg or pattern == "qsa"
    if budget:
        _positive(index_heads=index_heads, index_dim=index_dim, compression=compression)
        if grouped and budget % compression:
            raise ValueError("indexer_budget must contain complete compression groups")
    if kv_rank or ratios:
        kind = RegionKind.SPARSE_MLA if budget else RegionKind.MLA
    elif budget and grouped:
        kind = RegionKind.QSA
    elif budget:
        kind = RegionKind.SPARSE
    else:
        kind = RegionKind.SLIDING if sliding else RegionKind.FULL
    gate = _string(cfg, "output_gate_type").lower() not in ("", "none", "false", "0")
    for key in ("attn_output_gate", "attention_output_gate", "mla_use_output_gate"):
        if key in cfg:
            gate = cfg[key] is True
            break
    return Attention(
        kind, heads, kv, k_dim, v_dim, _int(cfg, "q_lora_rank"), kv_rank, rope, _int(cfg, "o_lora_rank"),
        out_groups, gate, index_heads, index_dim, budget, compression, window,
        bool(compression) and ("kv_source_layer_ids" not in cfg or layer in _indices(cfg, "kv_source_layer_ids")),
        bool(budget) and ("index_source_layer_ids" not in cfg or layer in _indices(cfg, "index_source_layer_ids")),
    )


def inspect_model(config: Document, description: Document) -> Architecture:
    """Group only layers with the same computation, ownership and precision."""
    text = _section(config, "text_config")
    cfg = {**config, **text}
    layers = _int(cfg, "num_hidden_layers", "num_layers")
    hidden = _int(cfg, "hidden_size")
    _positive(num_hidden_layers=layers, hidden_size=hidden)
    if layers > 100_000:
        raise ValueError("excessive layer count")
    experts = _int(cfg, "num_experts", "num_local_experts", "n_routed_experts", "num_routed_experts", "moe_num_experts")
    top = _int(cfg, "num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k_experts", "top_k")
    if experts and not 0 < top <= experts:
        raise ValueError("expected 0 < active experts <= routed experts")
    moe = _moe_ids(cfg, layers) if experts else set()
    width = _int(cfg, "moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
    dense = _int(cfg, "dense_intermediate_size", "intermediate_size", "ffn_hidden_size")
    if len(moe) != layers:
        _positive(dense_intermediate_size=dense)
    shared = _int(cfg, "shared_expert_intermediate_size", "shared_intermediate_size", "share_expert_dim",
                  default=width * _int(cfg, "n_shared_experts", "num_shared_experts"))
    routed = _int(cfg, "routed_expert_hidden_size", "latent_moe_hidden_size", default=hidden)
    linear = _section(cfg, "linear_attn_config", "linear_attention_config")
    patterns = _attention_pattern(cfg, layers, linear)
    ratios = _array(cfg, "compress_ratios")
    if not ratios and any(t in ("compressed_sparse_attention", "heavily_compressed_attention") for t in patterns):
        rates = _section(cfg, "compress_rates")
        shared_cache = "kv_source_layer_ids" in cfg
        defaults = {"swa": 0, "sliding_attention": 0, "compressed_sparse_attention": 1 if shared_cache else 4,
                    "heavily_compressed_attention": 2 if shared_cache else 128}
        if not set(patterns).issubset(defaults):
            raise ValueError("inconsistent compressed attention layer types")
        ratios = [_int(rates, kind, default=defaults[kind]) for kind in patterns]
    if ratios and len(ratios) < layers:
        raise ValueError("missing main layer compression ratios")
    if ratios and "kv_source_layer_ids" in cfg:
        owners = _indices(cfg, "kv_source_layer_ids")
        indices = _indices(cfg, "index_source_layer_ids")
        if not owners or not owners <= indices or any(i >= layers or not ratios[i] for i in indices):
            raise ValueError("invalid compressed KV and index source layers")
        for i, ratio in enumerate(ratios[:layers]):
            if ratio and (i == 0 or ratios[i-1] != ratio) and i not in owners:
                raise ValueError(f"missing compressed KV owner at layer {i}")
    groups: dict[tuple[FeedForward | Attention | StateAttention, Precision], list[int]] = defaultdict(list)
    precisions = _precisions(cfg, description, patterns)
    for i, pattern in enumerate(patterns):
        scope = precisions[i].scope
        if i in moe:
            _positive(moe_intermediate_size=width, routed_hidden_size=routed)
            shape = FeedForward(RegionKind.MOE, width, experts, top, shared, routed,
                                "shared_expert_intermediate_size" in cfg, True)
            groups[shape, scope("router", "routed", "shared")].append(i)
        elif dense:
            gated = _string(cfg, "hidden_act", default="silu") not in ("relu", "gelu")
            groups[FeedForward(RegionKind.DENSE, dense, 0, 0, 0, hidden, False, gated), scope("dense")].append(i)
        if pattern in ("linear_attention", "kda", "gdn"):
            groups[_state(cfg, linear, pattern), scope("linear")].append(i)
        else:
            attn = _attention(cfg, i, pattern, layers, hidden, ratios)
            groups[attn, scope("attention", cache=True)].append(i)
    return Architecture(
        _string(config, "model_type", default="transformer"), hidden, layers, _int(cfg, "max_position_embeddings"),
        tuple(LayerGroup(tuple(ids), shape, precision) for (shape, precision), ids in groups.items()),
    )
