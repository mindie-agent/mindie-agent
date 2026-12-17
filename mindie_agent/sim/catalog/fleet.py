# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fleet model configs and native adapters for multinode/workstream families.

[Role]
  Register the seven fleet checkpoint/config identities and lower Gemma-4,
  MiniMax-M3/M3.1 and Step-5-Preview HF configs into the existing supported
  LayerPlan vocabulary (``gqa``/``gdn``/``mla`` with real windows).

[Invariants]
  * Every body layer is an exact supported attention core; no sparse layer is
    degraded to ``projection_only`` or ``unmodeled``.
  * Declared geometry, not checkpoint names, drives layers, experts, indexers,
    hyper-connections and Engram tables.
  * Optional next-token lists are sliced to body layers; MTP never runs on a
    plain forward. Unmodeled modalities stay explicit coverage gaps.

[Timeouts & Locks]
  Pure mapping arithmetic; no I/O, network, NPU or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation; returns immutable ModelSpec records.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import Literal, TypeAlias

from mindie_agent.sim.catalog.config import (
    _bool,
    _float,
    _int,
    _language_model_only,
    _profile,
    _required_int,
    _with_language_model_scope,
    config_sequence,
    flatten_config,
)
from mindie_agent.sim.catalog.hf_config import native_coverage
from mindie_agent.sim.catalog.model_facts import _model_weight_totals, with_catalog_facts
from mindie_agent.sim.catalog.quant import _quant_bf16
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    canonical_sha256,
    parse_dtype_code,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonValue,
    is_wire_null,
    project_json,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    VisionSpec,
    hydrate_model_cache_policy_bridge,
    hydrate_model_coverage_bridge,
    hydrate_model_lowering_hints_bridge,
    hydrate_model_scalars_bridge,
)

KV_CACHE_PLANES = 2
STANDARD_RMSNORM_OFFSET = 0.0
NORM_WEIGHT_OFFSET = 1.0
GEMMA4_DENSE_LAYER_NORMS = 4
GEMMA4_MOE_LAYER_NORMS = 7
STEP5_NEXTN_BLOCKS = 3
STEP5_PP_CAPABILITY = (1, 2, 4, 8, 16)
STEP5_SUPPORTED_ROUTER_ACTIVATIONS = frozenset({"sigmoid", "softmax"})
DEFAULT_NORM_EPS = 1e-06
#: vLLM's ``swigluoai`` expression uses alpha=1.702, beta=1 unless the
#: checkpoint declares its own scalars (MiniMax M3 declares neither).
SWIGLU_OAI_ALPHA = 1.702
SWIGLU_OAI_BETA = 1.0
_STEP5_NEXTN_BLOCKS = STEP5_NEXTN_BLOCKS

FLEET_CATALOG_ENTRIES: dict[str, str] = {
    key: f"{key}.json" for key in (
        "minimax-m3", "minimax-m3.1-flash", "gemma-4-26b-a4b",
        "gemma-4-31b", "qwen3.6-35b-a3b", "qwen3.8-flash-next",
        "step-5-preview",
    )
}

CORE_CATALOG_ENTRIES: dict[str, str] = {
    "llama-3.1-8b": "llama-3.1-8b.json", "glm-4.5": "glm-4.5.json", "minimax-m2": "minimax-m2.json",
    "glm-4.6": "glm-4.6.json", "glm-4.7": "glm-4.7.json",
    "deepseek-v4-10t": "deepseek-v4-10t.json", "deepseek-v4-flash-0731": "deepseek-v4-flash-0731.json",
    "deepseek-v4-pro-0813": "deepseek-v4-pro-0813.json", "deepseek-v4.1-flash": "deepseek-v4.1-flash.json",
    "deepseek-v2-lite": "deepseek-v2-lite.json", "deepseek-v3.2-prune-3l": "deepseek-v3.2-prune-3l.json",
    "deepseek-v3": "deepseek-v3.json", "deepseek-r1": "deepseek-r1.json", "deepseek-v3.2": "deepseek-v3.2.json",
    "glm-5.3": "glm-5.3.json", "glm-5.3-flash": "glm-5.3-flash.json",
    "glm-5.1": "glm-5.1.json", "glm-5.2": "glm-5.2.json",
    "kimi-k3": "kimi-k3.json", "kimi-k3.1": "kimi-k3.1.json", "kimi-k3-dspark": "kimi-k3-dspark.json",
    "kimi-k3-dspark-block5": "kimi-k3-dspark-block5.json",
    "kimi-k2": "kimi-k2.json", "kimi-k2-thinking": "kimi-k2-thinking.json", "kimi-k2.5": "kimi-k2.5.json",
    "kimi-k2.6": "kimi-k2.6.json",
    "qwen3-30b-a3b": "qwen3-30b-a3b.json", "qwen3-32b": "qwen3-32b.json",
    "qwen2.5-vl-72b": "qwen2.5-vl-72b.json", "qwen3-0.6b": "qwen3-0.6b.json",
    "qwen4-35b-a3b": "qwen4-35b-a3b.json",
    "qwen3-235b-a22b": "qwen3-235b-a22b.json", "qwen3-next-80b-a3b": "qwen3-next-80b-a3b.json",
    "qwen3.5-27b": "qwen3.5-27b.json", "qwen3.5-35b-a3b": "qwen3.5-35b-a3b.json",
    "qwen3.5-122b-a10b": "qwen3.5-122b-a10b.json",
    "qwen3.5-397b-a17b": "qwen3.5-397b-a17b.json", "qwen3.6-27b": "qwen3.6-27b.json",
    "qwen3.8-2.4t-a95b": "qwen3.8-2.4t-a95b.json", "qwen3.8-27b": "qwen3.8-27b.json",
    **FLEET_CATALOG_ENTRIES,
}

ARCHITECTURE_PRESET_CATALOG: dict[str, str] = {
    "longcat-flash-lite": "longcat-flash-lite.json",
    "minimax-m3": "minimax-m3.json",
    "bailing-v3": "bailing-v3.json",
    "qwen3.5-moe": "qwen3.5-moe.json",
    "hunyuan-video-dit": "hunyuan-video-dit.json",
}

ARCHITECTURE_PRESET_ALIASES: dict[str, str] = {
    "LongCat-Flash-Lite": "longcat-flash-lite", "longcat_flash_lite": "longcat-flash-lite",
    "MiniMax-M3": "minimax-m3", "MiniMax-M3-VL": "minimax-m3", "minimax_m3": "minimax-m3",
    "Bailing-V3": "bailing-v3", "Bailing-Moe-V3": "bailing-v3", "bailing_v3": "bailing-v3",
    "Qwen3.5-MoE": "qwen3.5-moe", "Qwen3.5-MoE-A35B": "qwen3.5-moe", "qwen3_5_moe": "qwen3.5-moe",
    "HunyuanVideo": "hunyuan-video-dit", "HunyuanVideo-DiT": "hunyuan-video-dit", "hunyuan_video": "hunyuan-video-dit",
}

FLEET_MODEL_ALIASES: dict[str, str] = {
    # MiniMax-M3 checkpoint and prompt spellings.
    "minimax_m3": "minimax-m3", "MiniMax-M3": "minimax-m3",
    "MiniMax-M3-VL": "minimax-m3", "MiniMax-M3-MXFP8": "minimax-m3",
    "minimax-m3-mxfp8": "minimax-m3", "minimax_m31_flash": "minimax-m3.1-flash",
    "minimax-m3.1": "minimax-m3.1-flash",
    "minimax-m31-flash": "minimax-m3.1-flash", "minimax_m3_1_flash": "minimax-m3.1-flash",
    "MiniMax-M3.1-Flash": "minimax-m3.1-flash", "MiniMax-M3.1-Flash-BF16": "minimax-m3.1-flash",
    "Minimax-M3.1-Flash-w8a8-mxfp8": "minimax-m3.1-flash", "MiniMax-M3.1-Flash-w8a8-mxfp8": "minimax-m3.1-flash",
    "MiniMax-M3.1-Flash-W4A4-MXFP4-CeilX-IterSmooth": "minimax-m3.1-flash",
    "minimax-m31-flash-mxfp8": "minimax-m3.1-flash", "minimax_m3dot1_flash": "minimax-m3.1-flash",
    "minimax_m3dot1_flash_mxfp8": "minimax-m3.1-flash", "minimax_m3dot1_mxfp8": "minimax-m3.1-flash",
    # Gemma-4 26B-A4B and 31B.
    "gemma4_26b_a4b": "gemma-4-26b-a4b", "gemma4-26b-a4b": "gemma-4-26b-a4b",
    "Gemma-4-26B-A4B": "gemma-4-26b-a4b", "gemma-4-26B-A4B-it": "gemma-4-26b-a4b",
    "gemma-4-26B-A4B-it-w4a4-mxfp4": "gemma-4-26b-a4b", "gemma4-26b-a4b-mxfp4": "gemma-4-26b-a4b",
    "gemma4_31b": "gemma-4-31b", "gemma4-31b": "gemma-4-31b",
    "Gemma-4-31B": "gemma-4-31b", "gemma-4-31B-it": "gemma-4-31b",
    "gemma-4-31B-it-w4a4-mxfp4": "gemma-4-31b", "gemma4-31b-mxfp4": "gemma-4-31b",
    # Qwen3.6-35B-A3B hybrid and Qwen3.8-Flash-Next (Qwen4Exp).
    "qwen36_35b_a3b": "qwen3.6-35b-a3b", "qwen3_6_35b_a3b": "qwen3.6-35b-a3b",
    "qwen36-35b-a3b": "qwen3.6-35b-a3b", "Qwen3.6-35B-A3B": "qwen3.6-35b-a3b",
    "Qwen3.6-35B-A3B-w8a8-mxfp8": "qwen3.6-35b-a3b", "Qwen3.6-35B-A3B-w8a8c8-mxfp8": "qwen3.6-35b-a3b",
    "Qwen3.6-35B-A3B-w4a8-mxfp": "qwen3.6-35b-a3b", "qwen36-35b-mxfp8": "qwen3.6-35b-a3b",
    "qwen36-35b-w8a8-mxfp8": "qwen3.6-35b-a3b", "qwen36-35b-w4a8-mxfp": "qwen3.6-35b-a3b",
    "qwen38_flash_next": "qwen3.8-flash-next", "qwen3_8_flash_next": "qwen3.8-flash-next",
    "qwen38-flash-next": "qwen3.8-flash-next", "Qwen3.8-Flash-Next": "qwen3.8-flash-next",
    "Qwen3.8-Flash-Next-w8a8-mxfp8": "qwen3.8-flash-next", "Qwen3.8-Flash-Next-w4a4-mxfp4": "qwen3.8-flash-next",
    "Qwen3.8-Flash-Next-w8a8-mtp": "qwen3.8-flash-next", "Qwen3.8-Flash-Next-w4a8": "qwen3.8-flash-next",
    "Qwen3.8-Flash-Next-w4a8-mxfp": "qwen3.8-flash-next", "qwen3.8-flash-next-w8a8-mtp": "qwen3.8-flash-next",
    "qwen3.8-flash-next-w4a8": "qwen3.8-flash-next", "qwen3.8-flash-next-w4a8-mxfp": "qwen3.8-flash-next",
    "qwen38-flash-next-mxfp8": "qwen3.8-flash-next", "qwen38-flash-next-mxfp4": "qwen3.8-flash-next",
    "qwen3-next": "qwen3-next-80b-a3b", "qwen3.6": "qwen3.6-35b-a3b",
    "qwen3.8-24t": "qwen3.8-2.4t-a95b",
    "qwen4-exp-48l": "qwen3.8-flash-next", "qwen4-exp": "qwen3.8-flash-next",
    "qwen4-exp-flash-next": "qwen3.8-flash-next",
    "qwen4-moe": "qwen4-35b-a3b", "qwen4_moe": "qwen4-35b-a3b",
    "qwen2.5-vl-72b-instruct": "qwen2.5-vl-72b",
    # Step-5-Preview.
    "step5_preview": "step-5-preview", "step5-preview": "step-5-preview",
    "Step-5-Preview": "step-5-preview", "Step-5-Preview-BF16": "step-5-preview",
    "Step-5-Preview-w8a8-mxfp8": "step-5-preview", "step5-preview-mxfp8": "step-5-preview",
    # Existing multinode checkpoint spellings.
    "Qwen3-30B-A3B-MXFP8": "qwen3-30b-a3b", "qwen3-30b-a3b-mxfp8": "qwen3-30b-a3b",
    "Qwen3.6-27B-w8a8-mxfp8": "qwen3.6-27b", "qwen36-27b-mxfp8": "qwen3.6-27b",
    "Qwen3.8-27B-w8a8-mxfp8": "qwen3.8-27b", "Qwen3.8-27B-w8a8-mxfp8-mtp": "qwen3.8-27b",
    "qwen38-27b-bf16": "qwen3.8-27b", "DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash",
    "GLM-5.1-w4a4c8-mxfp4": "glm-5.1", "GLM-5.2-w4a4c8-mxfp4": "glm-5.2",
    "GLM-5.3-W8A8C8-mxfp8": "glm-5.3", "GLM-5.3-w4a4c8-mxfp4": "glm-5.3",
    "GLM-5.3-Flash-w8a8-mxfp8": "glm-5.3-flash", "GLM-5.3-Flash-w4a8-mxfp4": "glm-5.3-flash",
    "Qwen3.5-397B-A17B-w8a8-mxfp8": "qwen3.5-397b-a17b", "Qwen3.5-397B-A17B-w4a4-mxfp4": "qwen3.5-397b-a17b",
}

CORE_MODEL_ALIASES: dict[str, str] = {
    "deepseek-v3.1": "deepseek-v3",
    "Llama-3.1-8B": "llama-3.1-8b", "Meta-Llama-3.1-8B": "llama-3.1-8b",
    "GLM-4.5": "glm-4.5", "MiniMax-M2": "minimax-m2",
    "Qwen3.8-Flash": "qwen3.8-flash-next", "qwen3.8-flash": "qwen3.8-flash-next",
    "deepseek-v4-flash": "deepseek-v4-flash-0731", "deepseek-v4-pro": "deepseek-v4-pro-0813",
    "deepseek-v4.1": "deepseek-v4.1-flash", "qwen3.8": "qwen3.8-27b",
    "DeepSeek-V4-10T": "deepseek-v4-10t", "DeepSeek-V4-Flash-0731": "deepseek-v4-flash-0731",
    "DeepSeek-V4-Pro-0813": "deepseek-v4-pro-0813", "DeepSeek-V4.1-Flash": "deepseek-v4.1-flash",
    "DeepSeek-V2-Lite": "deepseek-v2-lite", "dsv2lite": "deepseek-v2-lite",
    "DeepSeek-V3.2-Prune-3L": "deepseek-v3.2-prune-3l", "dsv32prune_L3": "deepseek-v3.2-prune-3l",
    "deepseek-v3.2-w8a8-pruning": "deepseek-v3.2-prune-3l",
    "DeepSeek-V3": "deepseek-v3", "DeepSeek-V3-0324": "deepseek-v3", "deepseek-v3-0324": "deepseek-v3", "dsv3": "deepseek-v3",
    "DeepSeek-R1": "deepseek-r1", "DeepSeek-R1-0528": "deepseek-r1", "deepseek-r1-0528": "deepseek-r1", "dsr1": "deepseek-r1",
    "DeepSeek-V3.2": "deepseek-v3.2", "DeepSeek-V3.2-Exp": "deepseek-v3.2", "deepseek-v3.2-exp": "deepseek-v3.2", "dsv3.2": "deepseek-v3.2",
    "GLM-5.3": "glm-5.3", "glm5.3": "glm-5.3", "GLM5.3": "glm-5.3", "GLM-5": "glm-5.3", "glm-5": "glm-5.3",
    "GLM-5.3-Flash": "glm-5.3-flash", "glm5.3-flash": "glm-5.3-flash", "glm53-flash": "glm-5.3-flash",
    "GLM-5.3-W4A8": "glm-5.3", "GLM-5.3-W4A8-INT": "glm-5.3", "glm-5.3-w4a8": "glm-5.3",
    "GLM-5.1": "glm-5.1", "glm5.1": "glm-5.1", "GLM5.1": "glm-5.1", "glm51": "glm-5.1",
    "GLM-5.2": "glm-5.2", "glm5.2": "glm-5.2", "GLM5.2": "glm-5.2", "glm52": "glm-5.2",
    "Kimi-K3": "kimi-k3", "Kimi-K3.1": "kimi-k3.1", "kimi_k3_1": "kimi-k3.1", "kimi_k31": "kimi-k3.1",
    "kimi-k31": "kimi-k3.1", "Kimi-K3-DSpark": "kimi-k3-dspark", "Kimi-K3-DSpark-Block5": "kimi-k3-dspark-block5",
    "Kimi-K2": "kimi-k2", "Kimi-K2-Instruct": "kimi-k2", "kimi-k2-instruct": "kimi-k2", "kimi_k2": "kimi-k2",
    "Kimi-K2-Thinking": "kimi-k2-thinking", "kimi-k2-thinking": "kimi-k2-thinking", "kimi_k2_thinking": "kimi-k2-thinking",
    "Kimi-K2.5": "kimi-k2.5", "kimi_k2.5": "kimi-k2.5", "kimi_k25": "kimi-k2.5", "kimi-k25": "kimi-k2.5",
    "Kimi-K2.6": "kimi-k2.6", "kimi_k2.6": "kimi-k2.6", "kimi_k26": "kimi-k2.6", "kimi-k26": "kimi-k2.6",
    "Kimi-K2.6-w4a8": "kimi-k2.6", "Kimi-K2.6_w4a8": "kimi-k2.6",
    "kimi-k2.6-w4a8": "kimi-k2.6", "kimi-k2.6_w4a8": "kimi-k2.6",
    "Qwen3-30B-A3B": "qwen3-30b-a3b", "qwen30ba3b": "qwen3-30b-a3b",
    "Qwen3-32B": "qwen3-32b", "qwen3_32b": "qwen3-32b",
    "Qwen3-235B-A22B": "qwen3-235b-a22b", "qwen3_235b_a22b": "qwen3-235b-a22b", "qwen3-235b": "qwen3-235b-a22b",
    "Qwen3-Next-80B-A3B": "qwen3-next-80b-a3b", "Qwen3-Next-80B-A3B-Instruct": "qwen3-next-80b-a3b",
    "qwen3-next-80b-a3b-instruct": "qwen3-next-80b-a3b", "qwen3_next_80b_a3b": "qwen3-next-80b-a3b", "qwen3-next-80b": "qwen3-next-80b-a3b",
    "Qwen3.5-27B": "qwen3.5-27b", "qwen35_27b": "qwen3.5-27b",
    "Qwen3.8-2.4T-A95B": "qwen3.8-2.4t-a95b", "Qwen3.8-27B": "qwen3.8-27b",
    "Qwen3.6-27B": "qwen3.6-27b", "qwen3.6-27b": "qwen3.6-27b",
    "Qwen3.5-35B-A3B": "qwen3.5-35b-a3b", "qwen3.5-35b-a3b": "qwen3.5-35b-a3b", "qwen3_5_moe_a3b": "qwen3.5-35b-a3b",
    "Qwen3.5-397B-A17B": "qwen3.5-397b-a17b", "qwen3_5_397b_a17b": "qwen3.5-397b-a17b", "qwen3.5-397b": "qwen3.5-397b-a17b",
    "Qwen3.5-122B-A10B": "qwen3.5-122b-a10b", "qwen3_5_122b_a10b": "qwen3.5-122b-a10b",
    "qwen35_122b_a10b": "qwen3.5-122b-a10b", "qwen35-122b-a10b": "qwen3.5-122b-a10b",
    "qwen3.5-122b": "qwen3.5-122b-a10b", "Qwen3.5-122B-A10B-w8a8-mtp": "qwen3.5-122b-a10b",
    "qwen3.5-122b-a10b-w8a8-mtp": "qwen3.5-122b-a10b",
    **FLEET_MODEL_ALIASES,
}


class _AttentionKind(StrEnum):
    MLA = "mla"
    GQA = "gqa"
    GDN = "gdn"
    KDA = "kda"


class _FfnKind(StrEnum):
    DENSE = "dense"
    MOE = "moe"


class _IndexerKind(StrEnum):
    NONE = "none"
    C4 = "c4"
    FULL = "full"
    SHARED = "shared"


class _LayerKind(StrEnum):
    FULL = "full_attention"
    SLIDING = "sliding_attention"


class _RopeType(StrEnum):
    DEFAULT = "default"
    PROPORTIONAL = "proportional"


class _Activation(StrEnum):
    SILU = "silu"
    GELU = "gelu"
    SWIGLU = "swiglu"
    SWIGLU_OAI = "swigluoai"


def _layers(c: Mapping[str, JsonValue], family: str) -> tuple[_LayerKind, ...]:
    try:
        return tuple(_LayerKind(str(item)) for item in _sequence(c, "layer_types"))
    except ValueError as exc:
        raise ModelingError(f"model_config_{family}_layer_types_invalid") from exc


def _section(c: Mapping[str, JsonValue], key: str) -> Mapping[str, JsonValue]:
    if key not in c or is_wire_null(c[key]):
        return {}
    return wire_mapping(c[key], f"model_config_invalid_section:{key}")


def _sequence(c: Mapping[str, JsonValue], key: str) -> Sequence[JsonValue]:
    return config_sequence(c[key], key) if key in c else ()


def _text(c: Mapping[str, JsonValue], key: str, default: str = "") -> str:
    if key not in c or is_wire_null(c[key]):
        return default
    value = c[key]
    if not isinstance(value, str):
        raise ModelingError(f"model_config_invalid_string:{key}")
    return value


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[str(value)] = result.get(str(value), 0) + 1
    return result


def _facts(family: str, config: Mapping[str, JsonValue], c: Mapping[str, JsonValue],
           plans: list[LayerPlan], **extra: JsonValue) -> list[tuple[str, JsonValue]]:
    facts: list[tuple[str, JsonValue]] = [
        ("profile", family), ("model_type", _text(c, "model_type")),
        ("architectures", [str(v) for v in _sequence(config, "architectures")]),
        ("body_layers", len(plans)),
        ("norm_eps", _float(c, "rms_norm_eps", 1e-6) or 1e-6),
        ("attention_types", project_json(_counts(p.architecture for p in plans))),
        ("ffn_types", project_json(_counts(p.ffn for p in plans))),
        ("mla_layers", sum(p.attention == _AttentionKind.MLA for p in plans)),
        ("gqa_layers", sum(p.attention == _AttentionKind.GQA for p in plans)),
        ("gdn_layers", sum(p.attention == _AttentionKind.GDN for p in plans)),
        ("kda_layers", sum(p.attention == _AttentionKind.KDA for p in plans)),
        ("dense_layers", sum(p.ffn == _FfnKind.DENSE for p in plans)),
        ("moe_layers", sum(p.ffn == _FfnKind.MOE for p in plans)),
        ("indexer_layers", sum(p.indexer for p in plans)),
        ("indexer_full_layers", sum(p.indexer and p.indexer_type == _IndexerKind.FULL for p in plans)),
        ("hyper_connections", any(p.hyper_connections for p in plans)),
        ("hc_mult", max((p.hc_mult for p in plans), default=0)),
        ("sliding_window", max((p.window for p in plans), default=0)),
        ("num_nextn_predict_layers", _int(c, "num_nextn_predict_layers")),
        ("source_scope", "structural_config_no_latency_labels"),
    ]
    facts.append(("hc_lowrank", max((p.hc_lowrank for p in plans), default=0)))
    if _bool(c, "fp32_residual_connection", False):
        facts.append(("fp32_residual_connection", True))
    if _text(c, "norm_dtype") and parse_dtype_code(_text(c, "norm_dtype")) is DTypeCode.FP32:
        facts.append(("norm_dtype", "fp32"))
    facts.extend(extra.items())
    return facts


def _finish(model: ModelSpec, facts: Sequence[tuple[str, JsonValue]]) -> ModelSpec:
    from mindie_agent.sim.catalog.weights import cache_row_bytes_by_layer
    model = with_catalog_facts(model, facts)
    params, weights, draft_params, draft_weights = _model_weight_totals(model)
    model = with_catalog_facts(model, list(model.catalog_facts) + [
        ("parameter_count_body", params), ("resident_weight_bytes_body", weights),
        ("parameter_count_optional_draft", draft_params),
        ("optional_draft_weight_bytes", draft_weights),
        ("cache_row_bytes_by_layer", project_json(cache_row_bytes_by_layer(model))),
    ])
    return model


def _model(key: str, family: str, config: Mapping[str, JsonValue], c: Mapping[str, JsonValue],
           plans: list[LayerPlan], *, attention: str, ffn: str, heads: int,
           kv_heads: int, head_dim: int, hidden: int, intermediate: int,
           vocab: int, experts: int = 0, top_k: int = 0, moe_i: int = 0,
           shared: int = 0, facts: Sequence[tuple[str, JsonValue]] = (),
           gaps: tuple[str, ...] = (), vision: Slot[VisionSpec] = EMPTY_SLOT,
           auxiliary: Slot[AuxiliarySpec] = EMPTY_SLOT) -> ModelSpec:
    quant = _quant_bf16(c, name=f"bf16_{family}")
    coverage_entries = native_coverage(config, list(gaps), plans=plans, quant=quant)
    (
        m_repo, m_src_type, m_domain, m_use_cla, m_lm_only, m_ckpt_quant, m_max_pos, m_mrope,
    ) = hydrate_model_scalars_bridge(coverage_entries)
    typed_coverage = hydrate_model_coverage_bridge(coverage_entries)
    typed_cache_policy = hydrate_model_cache_policy_bridge(coverage_entries)
    typed_lowering_hints = hydrate_model_lowering_hints_bridge(coverage_entries)
    model_facts = facts or _facts(family, config, c, plans)
    model = ModelSpec(
        name=key, layers=len(plans), body_layers=len(plans),
        hidden_size=hidden, num_heads=heads, num_kv_heads=kv_heads,
        head_dim=head_dim, intermediate_size=intermediate, vocab_size=vocab,
        attention=attention, ffn=ffn, activation_dtype=quant.activation_format,
        weight_dtype=quant.weight_format, kv_dtype=quant.kv_dtype,
        compute_dtype=quant.native_format, quantization=quant.name,
        norm_eps=_float(c, "rms_norm_eps", DEFAULT_NORM_EPS) or DEFAULT_NORM_EPS,
        num_experts=experts, top_k=top_k, moe_intermediate_size=moe_i,
        num_shared_experts=shared, quant=Slot.of(quant), vision=vision,
        tie_word_embeddings=_bool(c, "tie_word_embeddings", False),
        layer_plans=tuple(plans), auxiliary=auxiliary,
        state_bytes_per_request=float(sum(p.state_bytes_total for p in plans)),
        catalog_facts=tuple(sorted(model_facts)),
        checkpoint_repo_id=m_repo,
        source_model_type=m_src_type,
        domain=m_domain,
        use_cla=m_use_cla,
        language_model_only=m_lm_only,
        checkpoint_quant_declared=m_ckpt_quant,
        max_position_embeddings=m_max_pos,
        mrope_section=m_mrope,
        coverage=typed_coverage,
        cache_policy=typed_cache_policy,
        lowering_hints=typed_lowering_hints,
    )
    return model


def _gemma4(key: str, config: Mapping[str, JsonValue]) -> ModelSpec:
    c, _, vision_raw = flatten_config(config)
    layers = _required_int(c, "num_hidden_layers")
    hidden = _required_int(c, "hidden_size")
    heads = _required_int(c, "num_attention_heads")
    vocab = _required_int(c, "vocab_size")
    head_dim = _int(c, "head_dim") or hidden // heads
    global_head_dim = _int(c, "global_head_dim") or 512
    kv_heads = _int(c, "num_key_value_heads") or heads
    global_kv_heads = _int(c, "num_global_key_value_heads") or kv_heads
    intermediate = (_int(c, "intermediate_size") or _int(c, "shared_expert_intermediate_size")
                    or _int(c, "moe_intermediate_size") or 1)
    kinds = _layers(c, "gemma4")
    if len(kinds) != layers:
        raise ModelingError("model_config_gemma4_layer_types_invalid")
    k_eq_v = _bool(c, "attention_k_eq_v", False)
    k_layers = tuple(i for i, kind in enumerate(kinds) if kind is _LayerKind.FULL)
    schedule = tuple("global" if kind is _LayerKind.FULL else "local" for kind in kinds)
    window = _int(c, "sliding_window") or 1024
    ple = bool(_int(c, "hidden_size_per_layer_input"))
    ple_width = _int(c, "hidden_size_per_layer_input") or _int(c, "ple_width") or hidden
    # Real Gemma4 configs declare ``enable_moe_block`` + ``num_experts``; older
    # HF-shaped callers (profiler <= 0.5.11) declare only a routed-expert count.
    declared_experts = (_int(c, "num_experts") or _int(c, "n_routed_experts")
                        or _int(c, "num_routed_experts") or _int(c, "num_local_experts"))
    moe = _bool(c, "enable_moe_block", bool(declared_experts))
    experts = declared_experts if moe else 0
    top_k = (_int(c, "top_k_experts") or _int(c, "num_experts_per_tok")) if moe else 0
    moe_i = _int(c, "moe_intermediate_size") if moe else 0
    shared = (_int(c, "n_shared_experts") or _int(c, "num_shared_experts") or 1) if moe else 0
    shared_i = (_int(c, "shared_expert_intermediate_size") or intermediate) if moe else 0
    kv_shared = max(0, _int(c, "num_kv_shared_layers"))
    first_shared = max(0, layers - kv_shared)
    donor_by_kind: dict[str, int] = {}
    for donor_idx in range(first_shared):
        donor_by_kind[kinds[donor_idx]] = donor_idx
    from mindie_agent.sim.catalog.hf_config import rotary_dimensions
    rope_params = _section(c, "rope_parameters")
    double_wide_mlp = _bool(c, "use_double_wide_mlp", False)
    plans = []
    for index, kind in enumerate(kinds[:layers]):
        full = kind is _LayerKind.FULL
        layer_kv = global_kv_heads if full else kv_heads
        layer_hd = global_head_dim if full else head_dim
        rope_cfg = _section(rope_params, kind)
        partial_factor = _float(rope_cfg, "partial_rotary_factor", 1.0)
        if partial_factor is None or not 0.0 < partial_factor <= 1.0:
            raise ModelingError(f"gemma4_partial_rotary_factor_invalid:{kind}:{partial_factor}")
        # AscendGemma4RotaryEmbedding pads inverse frequencies with zeros.
        # The identity pairs still occupy lanes of the full-width table.
        proportional = _RopeType(_text(rope_cfg, "rope_type", _RopeType.DEFAULT)) is _RopeType.PROPORTIONAL
        rope_dim, nope_dim = rotary_dimensions(layer_hd, 1.0 if proportional else partial_factor)
        shares_kv = index >= first_shared and kind in donor_by_kind
        kv_owner = donor_by_kind[kind] if shares_kv else index
        # Two cache planes are retained on KV-owning layers even when V=v_norm(K).
        factor = KV_CACHE_PLANES
        double_wide = bool(double_wide_mlp and shares_kv)
        mlp_scale = 2 if double_wide else 1
        # Native Gemma-4 (vllm gemma4.py:619) always doubles config.intermediate_size
        # on KV-sharing layers for its dense / parallel shared MLP branch.
        shared_layer_i = (
            (intermediate * mlp_scale if intermediate > 0 else shared_i * mlp_scale)
            if (moe and double_wide)
            else shared_i
        )
        plans.append(LayerPlan(
            index=index, attention="gqa", architecture="gemma4",
            ffn="moe" if moe else "dense",
            window=0 if full else window,
            num_heads=heads, num_kv_heads=layer_kv, head_dim=layer_hd,
            qk_rope_head_dim=rope_dim, qk_nope_head_dim=nope_dim,
            intermediate_size=0 if moe else intermediate * mlp_scale,
            num_experts=experts,
            top_k=top_k, moe_intermediate_size=moe_i,
            num_shared_experts=shared,
            shared_intermediate_size=shared_layer_i, qk_norm=True,
            ffn_activation="gelu",
            kv_cache_elements=0 if shares_kv else factor * layer_kv * layer_hd,
            kv_owner_layer_id=kv_owner, owns_long_kv=not shares_kv,
            k_eq_v=bool(full and k_eq_v),
            has_sandwich_norm=True,
            native_layer_id=index, scope="body",
        ))
    norms_per_layer = GEMMA4_MOE_LAYER_NORMS if moe else GEMMA4_DENSE_LAYER_NORMS
    gemma_facts: JsonObject = {
        "gemma4": 1, "gemma4_ple": int(ple), "gemma4_ple_layers": [],
        "gemma4_ple_width": ple_width, "gemma4_ple_tables": 1,
        "gemma4_ple_gated": True,
        "gemma4_ple_vocab": _int(c, "vocab_size_per_layer_input") or vocab,
        "gemma4_k_eq_v_all": 0,
        "gemma4_k_eq_v_layers": list(k_layers),
        "gemma4_v_norm": 1,
        "gemma4_layer_scalar": 1,
        "gemma4_norms_per_layer": norms_per_layer,
        "gemma4_num_kv_shared_layers": kv_shared,
        "norm_weight_offset": STANDARD_RMSNORM_OFFSET,
        "normalization": {
            "norm_weight_offset": STANDARD_RMSNORM_OFFSET,
            "v_norm": True,
            "layer_scalar": True,
            "norms_per_layer": norms_per_layer,
        },
        "attention_schedule": list(schedule),
    }
    gaps = ("vision_encoder_and_projector:language_backbone_only",) if vision_raw else ()
    facts = _facts("gemma4", config, c, plans) + list(gemma_facts.items())
    return _model(
        key, "gemma4", config, c, plans, attention="gqa",
        ffn="moe" if moe else "dense", heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, hidden=hidden, intermediate=intermediate,
        vocab=vocab, experts=experts, top_k=top_k, moe_i=moe_i,
        shared=shared, facts=facts, gaps=gaps,
    )


def _minimax_m3(key: str, config: Mapping[str, JsonValue]) -> ModelSpec:
    c, _, vision_raw = flatten_config(config)
    layers = _required_int(c, "num_hidden_layers")
    hidden = _required_int(c, "hidden_size")
    heads = _required_int(c, "num_attention_heads")
    kv_heads = _required_int(c, "num_key_value_heads")
    head_dim = _required_int(c, "head_dim")
    vocab = _required_int(c, "vocab_size")
    experts = _int(c, "num_local_experts") or _int(c, "num_experts")
    top_k = _int(c, "num_experts_per_tok")
    dense_i = _int(c, "dense_intermediate_size") or _int(c, "intermediate_size")
    moe_i = _int(c, "moe_intermediate_size") or _int(c, "intermediate_size")
    shared = _int(c, "n_shared_experts") or _int(c, "num_shared_experts")
    shared_i = _int(c, "shared_intermediate_size") or moe_i
    if "moe_layer_freq" not in c or is_wire_null(c["moe_layer_freq"]):
        moe_flags = [True] * layers
    elif isinstance(c["moe_layer_freq"], (list, tuple)):
        freq = [wire_integer(v, "moe_layer_freq") for v in _sequence(c, "moe_layer_freq")][:layers]
        freq += [0] * (layers - len(freq))
        moe_flags = [bool(v) for v in freq]
    else:
        step = wire_integer(c["moe_layer_freq"], "moe_layer_freq")
        moe_flags = [step > 0 and index % step == 0 for index in range(layers)]
    sparse = _section(c, "sparse_attention_config")
    sparse_on = _bool(sparse, "use_sparse_attention", False)
    has_sparse_freq = "sparse_attention_freq" in sparse and not is_wire_null(sparse["sparse_attention_freq"])
    sparse_freq = [wire_integer(v, "sparse_attention_freq") for v in _sequence(sparse, "sparse_attention_freq")]
    start = _int(sparse, "sparse_layers_start", layers)
    block = _int(sparse, "sparse_block_size")
    topk_blocks = _int(sparse, "sparse_topk_blocks")
    index_heads = _int(sparse, "sparse_num_index_heads")
    index_dim = _int(sparse, "sparse_index_dim")
    qk_norm = _bool(c, "use_qk_norm", True)
    gate = _bool(c, "attention_output_gate", False)
    from mindie_agent.sim.catalog.hf_config import declared_partial_rotary, rotary_dimensions
    rope_dim, nope_dim = rotary_dimensions(head_dim, declared_partial_rotary(c))
    activation = _Activation(_text(c, "hidden_act", _Activation.SILU))
    if activation is _Activation.SWIGLU_OAI:
        oai_limit = _float(c, "swiglu_limit") or 0
        if oai_limit <= 0:
            raise ModelingError("model_config_minimax_swigluoai_limit_missing")
        oai_alpha = _float(c, "swiglu_alpha") or SWIGLU_OAI_ALPHA
        oai_beta = _float(c, "swiglu_beta") or SWIGLU_OAI_BETA
    else:
        oai_limit = oai_alpha = oai_beta = 0
    shared_limit = _float(c, "swiglu_limits_shared") or oai_limit
    use_routing_bias = _bool(c, "use_routing_bias", False)
    routed_scale = _float(c, "routed_scaling_factor") or 1.0
    plans = []
    for index in range(layers):
        moe = moe_flags[index]
        active = sparse_on and (
            (index < len(sparse_freq) and bool(sparse_freq[index]))
            if has_sparse_freq else (index >= start)
        )
        if active and min(block, topk_blocks, index_heads, index_dim) <= 0:
            raise ModelingError(f"model_config_minimax_sparse_dims_missing:{index}")
        noaux = bool(moe and use_routing_bias)
        plans.append(LayerPlan(
            index=index, attention="gqa", architecture="gqa",
            ffn="moe" if moe else "dense", num_heads=heads,
            num_kv_heads=kv_heads, head_dim=head_dim,
            intermediate_size=0 if moe else dense_i,
            num_experts=experts if moe else 0,
            top_k=top_k if moe else 0,
            moe_intermediate_size=moe_i if moe else 0,
            num_shared_experts=shared if moe else 0,
            shared_intermediate_size=shared_i if moe else 0,
            router_input_size=hidden if moe else 0,
            router_mode=_text(c, "scoring_func", "softmax"),
            router_output_dtype="fp32" if moe else "",
            router_norm_topk=moe,
            router_noaux_tc=noaux,
            router_groups=1 if noaux else 0,
            router_group_topk=1 if noaux else 0,
            routed_scaling_factor=routed_scale,
            qk_norm=qk_norm, q_output_gate=gate,
            qk_rope_head_dim=rope_dim, qk_nope_head_dim=nope_dim,
            ffn_activation=activation,
            swiglu_limit=oai_limit, swiglu_shared_limit=shared_limit,
            swiglu_alpha=oai_alpha, swiglu_beta=oai_beta,
            indexer=active, indexer_type="full" if active else "none",
            owns_index_k=active,
            index_k_owner_layer_id=index if active else (-1),
            owns_topk=active,
            topk_owner_layer_id=index if active else (-1),
            index_heads=index_heads if active else 0,
            index_dim=index_dim if active else 0,
            index_topk=topk_blocks * block if active else 0,
            candidate_block_size=block if active else 1,
            candidate_topk_blocks=topk_blocks if active else 0,
            kv_cache_elements=KV_CACHE_PLANES * kv_heads * head_dim,
            kv_owner_layer_id=index, owns_long_kv=True,
            native_layer_id=index, scope="body",
        ))
    from mindie_agent.sim.catalog.minimax_draft import build_minimax_auxiliary
    gemma_norm = _bool(c, "use_gemma_norm", False)
    offset = NORM_WEIGHT_OFFSET if gemma_norm else STANDARD_RMSNORM_OFFSET
    minimax_extra: JsonObject = {
        "norm_weight_offset": offset,
        "num_mtp_modules": _int(c, "num_mtp_modules"),
    }
    if gemma_norm:
        minimax_extra["normalization"] = {
            "norm_weight_offset": float(_bool(c, "zero_centered", True)),
            "norm_multiply_before_output_cast": True,
        }
    facts = _facts("minimax_m3", config, c, plans, **minimax_extra)
    auxiliary = build_minimax_auxiliary(c, body_layers=layers)
    gaps = ("vision_encoder_and_projector:language_backbone_only",) if vision_raw else ()
    return _model(
        key, "minimax_m3", config, c, plans, attention="gqa", ffn="moe",
        heads=heads, kv_heads=kv_heads, head_dim=head_dim, hidden=hidden,
        intermediate=dense_i, vocab=vocab, experts=experts, top_k=top_k,
        moe_i=moe_i, shared=shared, facts=facts, gaps=gaps,
        auxiliary=auxiliary,
    )


def _step5(key: str, config: Mapping[str, JsonValue]) -> ModelSpec:
    c, _, vision_raw = flatten_config(config)
    layers = _required_int(c, "num_hidden_layers")
    nextn = _int(c, "num_nextn_predict_layers")
    for name in ("layer_types", "rope_theta", "partial_rotary_factors",
                 "swiglu_limits", "swiglu_limits_shared"):
        value = c.get(name)
        if isinstance(value, (list, tuple)) and len(value) not in {layers, layers + nextn}:
            raise ModelingError(f"model_config_step5_layer_array_length_mismatch:{name}")
    kinds = _layers(c, "step5")
    if len(kinds) < layers:
        raise ModelingError("model_config_step5_layer_types_invalid")
    if any(k is not _LayerKind.SLIDING for k in kinds[layers:]):
        raise ModelingError("model_config_step5_draft_layer_types_invalid")
    hidden = _required_int(c, "hidden_size")
    heads = _required_int(c, "num_attention_heads")
    kv_heads = _int(c, "num_attention_groups") or _int(c, "num_key_value_heads") or heads
    head_dim = _required_int(c, "head_dim")
    vocab = _required_int(c, "vocab_size")
    window = _int(c, "sliding_window") or 512
    experts = (_int(c, "moe_num_experts") or _int(c, "n_routed_experts")
               or _int(c, "num_routed_experts") or _int(c, "num_experts"))
    top_k = _int(c, "moe_top_k") or _int(c, "num_experts_per_tok")
    moe_i = _int(c, "moe_intermediate_size")
    shared_i = _int(c, "share_expert_dim") or _int(c, "shared_expert_intermediate_size") or moe_i
    listed = None
    if "moe_layer_list" in c and not is_wire_null(c["moe_layer_list"]):
        listed = tuple(wire_integer(v, "moe_layer_list") for v in _sequence(c, "moe_layer_list"))
    enumerated = None
    if "moe_layers_enum" in c and not is_wire_null(c["moe_layers_enum"]):
        enum = c["moe_layers_enum"]
        if not isinstance(enum, str):
            raise ModelingError("model_config_step5_moe_schedule_invalid")
        try:
            enumerated = tuple(int(v) for v in enum.split(",") if v.strip())
        except ValueError as exc:
            raise ModelingError("model_config_step5_moe_schedule_invalid") from exc
    if listed is not None and enumerated is not None and listed != enumerated:
        raise ModelingError("model_config_step5_moe_schedules_disagree")
    moe_indices = listed if listed is not None else enumerated or ()
    if any(not 0 <= i < layers for i in moe_indices) or any(a >= b for a, b in pairwise(moe_indices)):
        raise ModelingError("model_config_step5_moe_schedule_invalid")
    first_dense = _int(c, "first_k_dense_replace")
    if not 0 <= first_dense <= layers or (moe_indices and moe_indices[0] < first_dense):
        raise ModelingError("model_config_step5_dense_prefix_invalid")
    moe_set = set(moe_indices)
    if _bool(c, "use_moe", False) and not moe_set:
        raise ModelingError("model_config_step5_moe_schedule_missing")
    if not moe_set and "use_moe" not in c and experts > 0:
        # Older HF-shaped callers (profiler <= 0.5.11) declare a routed-expert
        # count without a schedule: every layer is MoE, as before 0.9.11.
        moe_set = set(range(first_dense, layers))
    if _int(c, "intermediate_size") or len(moe_set) < layers:
        intermediate = _required_int(c, "intermediate_size")
    else:
        intermediate = shared_i or moe_i
    sparse = _section(c, "sparse_config")
    sparse_on = _bool(sparse, "enabled", False)
    apply_types = (
        {_LayerKind(str(v)) for v in _sequence(sparse, "apply_to_layer_types")} or {_LayerKind.FULL}
        if sparse_on else set()
    )
    idx_heads = _int(sparse, "sparse_indexer_num_heads")
    idx_dim = _int(sparse, "proxy_dim")
    topk_regions = _int(sparse, "topk")
    block = max(1, _int(sparse, "region_block_size", 1))
    if sparse_on and min(idx_heads, idx_dim, topk_regions) <= 0:
        raise ModelingError("model_config_step5_sparse_dims_missing")
    gate = _bool(c, "use_head_wise_attn_gate", False)
    plans = []
    from mindie_agent.sim.catalog.hf_config import declared_partial_rotary, rotary_dimensions

    limits = _sequence(c, "swiglu_limits")
    shared_limits = _sequence(c, "swiglu_limits_shared")

    def step5_activation(index: int) -> tuple[int, int, float, float, float]:
        """Exact rotated width and clamped-SiLU scalars for body/draft layer."""
        factor = declared_partial_rotary(c, index)
        rope_dim, nope_dim = rotary_dimensions(head_dim, factor)
        limit = wire_number(limits[index], "swiglu_limits") if limits else 0.0
        shared_limit = wire_number(shared_limits[index], "swiglu_limits_shared") if shared_limits else limit
        return rope_dim, nope_dim, limit, shared_limit, factor

    sliding = _section(c, "attention_other_setting")
    sliding_heads = _int(sliding, "num_attention_heads", heads)
    need_fp32_gate = _bool(c, "need_fp32_gate", False)
    use_router_bias = _bool(c, "use_moe_router_bias", False)
    norm_topk = bool(c["norm_expert_weight"]) if "norm_expert_weight" in c else False
    routed_scale = _float(c, "moe_router_scaling_factor") or 1.0
    if "moe_router_activation" in c and not is_wire_null(c["moe_router_activation"]):
        router_mode = str(c["moe_router_activation"]).strip().lower()
        if router_mode not in STEP5_SUPPORTED_ROUTER_ACTIVATIONS:
            raise ModelingError(f"model_config_step5_router_activation_unsupported:{c['moe_router_activation']!r}")
    else:
        router_mode = "sigmoid"
    for index, kind in enumerate(kinds[:layers]):
        full = kind is _LayerKind.FULL
        moe = index in moe_set
        sparse_layer = bool(sparse_on and kind in apply_types)
        rope_dim, nope_dim, limit, shared_limit, factor = step5_activation(index)
        plans.append(LayerPlan(
            index=index, attention="gqa", architecture="gqa",
            ffn="moe" if moe else "dense",
            window=0 if full else window,
            num_heads=heads if full else sliding_heads, num_kv_heads=kv_heads, head_dim=head_dim,
            qk_norm=True,
            qk_rope_head_dim=rope_dim, qk_nope_head_dim=nope_dim,
            intermediate_size=0 if moe else intermediate,
            num_experts=experts if moe else 0,
            top_k=top_k if moe else 0,
            moe_intermediate_size=moe_i if moe else 0,
            num_shared_experts=1 if moe else 0,
            shared_intermediate_size=shared_i if moe else 0,
            router_input_size=hidden if moe else 0,
            router_mode=router_mode,
            router_dtype="fp32" if (moe and need_fp32_gate) else "",
            router_output_dtype="fp32" if (moe and need_fp32_gate) else "",
            router_noaux_tc=bool(moe and use_router_bias),
            router_norm_topk=bool(moe and norm_topk),
            routed_scaling_factor=routed_scale,
            q_output_gate_kind="headwise" if gate else "none",
            q_gate_projection="separate" if gate else "packed_q",
            ffn_activation="silu",
            swiglu_limit=limit, swiglu_shared_limit=shared_limit,
            indexer=sparse_layer,
            indexer_type="full" if sparse_layer else "none",
            indexer_kind="region_csa" if sparse_layer else "",
            owns_index_k=sparse_layer,
            index_k_owner_layer_id=index if sparse_layer else (-1),
            owns_topk=sparse_layer,
            topk_owner_layer_id=index if sparse_layer else (-1),
            index_heads=idx_heads if sparse_layer else 0,
            index_dim=idx_dim if sparse_layer else 0,
            index_topk=topk_regions * block if sparse_layer else 0,
            index_kpool=block if sparse_layer else 1,
            index_kpool_compress=bool(sparse_layer and block > 1),
            candidate_block_size=block if sparse_layer else 1,
            candidate_topk_blocks=topk_regions if sparse_layer else 0,
            kv_cache_elements=KV_CACHE_PLANES * kv_heads * head_dim,
            kv_owner_layer_id=index, owns_long_kv=True,
            native_layer_id=index, scope="body",
        ))
    gaps = []
    if vision_raw:
        gaps.append("vision_encoder_and_projector:language_backbone_only")
    fp32_residual = bool(c["fp32_residual_connection"]) if "fp32_residual_connection" in c else False
    zero_centered = bool(c["zero_centered"]) if "zero_centered" in c else True
    step5_facts = _facts(
        str(c["model_type"]), config, c, plans,
        supports_torch_compile=False,
        need_fp32_gate=need_fp32_gate,
        norm_weight_offset=NORM_WEIGHT_OFFSET,
        normalization={
            "norm_weight_offset": float(zero_centered),
            "norm_multiply_before_output_cast": True,
            "fp32_residual": fp32_residual,
            "standalone_gemma_rmsnorm": bool(zero_centered and not fp32_residual),
        },
    )
    auxiliary = _step5_auxiliary(
        c, plans, hidden=hidden, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, intermediate=intermediate, vocab=vocab,
        window=window, gate=gate)
    return _model(
        key, str(c["model_type"]), config, c, plans, attention="gqa", ffn="moe",
        heads=heads, kv_heads=kv_heads, head_dim=head_dim, hidden=hidden,
        intermediate=intermediate, vocab=vocab, experts=experts,
        top_k=top_k, moe_i=moe_i, shared=1, gaps=tuple(gaps), facts=step5_facts,
        auxiliary=auxiliary,
    )


def _step5_rotary_width(c: Mapping[str, JsonValue], position: int, head_dim: int) -> int:
    """Exact rotated prefix of one body/NextN layer from its declared factor."""
    from mindie_agent.sim.catalog.hf_config import declared_partial_rotary, rotary_dimensions
    return rotary_dimensions(head_dim, declared_partial_rotary(c, position))[0]


def _step5_draft_scalar(c: Mapping[str, JsonValue], name: str, base: int, index: int) -> float:
    """Per-layer NextN scalar from the untruncated body+draft schedule."""
    values = c.get(name)
    position = int(base) + int(index)
    if isinstance(values, (list, tuple)) and position < len(values):
        return wire_number(config_sequence(values, name)[position], name)
    return 0.0


def _step5_auxiliary(c: Mapping[str, JsonValue], plans: Sequence[LayerPlan], *, hidden: int, heads: int, kv_heads: int,
                     head_dim: int, intermediate: int, vocab: int,
                     window: int, gate: bool) -> Slot[AuxiliarySpec]:
    """Declare the native Step-5 NextN blocks from the untruncated schedules.

    Native checkpoint ids ``92..94`` are the three NextN modules.  Each owns a
    dense FFN, a sliding window of 512, its own ``enorm``/``hnorm``/
    ``eh_proj[H, 2H]``/``output_norm`` and its own head; one embedding is
    shared by the three proposals.  ``cyclic_nextn`` executes proposal ``i``
    with block ``i % 3``.
    """
    from mindie_agent.sim.catalog.draft_spec import parse_draft_max_position_embeddings
    from mindie_agent.sim.schema.model_types import DraftSpec
    nextn = _int(c, "num_nextn_predict_layers")
    if nextn <= 0:
        return EMPTY_SLOT
    if nextn != _STEP5_NEXTN_BLOCKS:
        raise ModelingError(f"model_config_step5_nextn_blocks_invalid:{nextn}")
    native_base = int(len(plans))
    targets = tuple(wire_integer(v, "dspark_target_layer_ids") for v in _sequence(c, "dspark_target_layer_ids"))
    draft_plans = tuple(
        LayerPlan(
            index=index, native_layer_id=native_base + index,
            attention="gqa", architecture="gqa", ffn="dense",
            window=window,
            num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            intermediate_size=intermediate,
            q_output_gate_kind="headwise" if gate else "none",
            q_gate_projection="separate" if gate else "packed_q",
            ffn_activation="silu",
            qk_rope_head_dim=_step5_rotary_width(c, native_base + index, head_dim),
            qk_nope_head_dim=head_dim - _step5_rotary_width(
                c, native_base + index, head_dim),
            swiglu_limit=_step5_draft_scalar(c, "swiglu_limits", native_base, index),
            swiglu_shared_limit=_step5_draft_scalar(
                c, "swiglu_limits_shared", native_base, index),
            scope="draft",
            kv_cache_elements=KV_CACHE_PLANES * kv_heads * head_dim,
            kv_owner_layer_id=index, owns_long_kv=True,
        )
        for index in range(nextn)
    )
    spec = DraftSpec(
        kind="mtp", layers=nextn, hidden_size=hidden,
        intermediate_size=intermediate,
        num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
        q_width=heads * head_dim, kv_width=kv_heads * head_dim,
        attention_kind="gqa", q_output_gate=bool(gate),
        num_experts=0, top_k=0, expert_intermediate_size=0,
        target_layer_ids=targets or tuple(range(nextn)),
        sliding_window=window, block_size=1,
        target_shared_embedding=False, target_shared_lm_head=False,
        input_mode="normalized_concat", execution_mode="cyclic_nextn",
        embedding_owned=True, embedding_count=1,
        output_head_owned=True, output_head_count=nextn,
        vocab_size=vocab, pp_capability=STEP5_PP_CAPABILITY,
        layer_plans=draft_plans,
        max_position_embeddings=parse_draft_max_position_embeddings(c),
        source=(("kind", "native_step_nextn"),),
        notes=(f"native NextN ids {native_base}..{native_base + nextn - 1}",),
    )
    return Slot.of(AuxiliarySpec(mtp=Slot.of(spec)))


class _FleetProfile(StrEnum):
    PER_LAYER_EMBEDDING = "gemma4"
    HYBRID_SPARSE_ATTENTION = "minimax_m3"
    ATTENTION_RESIDUAL = "step5"


_FLEET_BUILDERS: dict[_FleetProfile, Callable[[str, Mapping[str, JsonValue]], ModelSpec]] = {
    _FleetProfile.PER_LAYER_EMBEDDING: _gemma4,
    _FleetProfile.HYBRID_SPARSE_ATTENTION: _minimax_m3,
    _FleetProfile.ATTENTION_RESIDUAL: _step5,
}


def build_fleet_model(
    key: str, config: Mapping[str, JsonValue], family: str = "", *,
    language_model_only: bool = False,
) -> ModelSpec:
    """Lower a fleet HF config through its declared architecture adapter."""
    c, _, _ = flatten_config(config)
    profile = _profile(config, c)
    if family and family != profile:
        raise ModelingError(f"model_catalog_profile_mismatch:{family}:{profile}")
    try:
        structural_profile = _FleetProfile(profile)
    except ValueError as exc:
        raise ModelingError(f"model_catalog_profile_unsupported:{profile}") from exc
    builder = _FLEET_BUILDERS[structural_profile]
    model = builder(key, config)
    scoped = _with_language_model_scope(model, _language_model_only(config, language_model_only))
    return _finish(scoped, scoped.catalog_facts)


# INV-REDUCED-HOMOMORPHISM. Vertices are typed at the joint layer-motif abstraction.
StageTaggedMotif: TypeAlias = tuple[int, str]
_Port = Literal["entry", "attention", "ffn", "exit"]
_Vertex: TypeAlias = tuple[StageTaggedMotif, _Port]
_Endpoint: TypeAlias = tuple[int, _Port]
_Edge: TypeAlias = tuple[_Endpoint, _Endpoint]
_MOTIF_PORTS: tuple[_Port, ...] = ("entry", "attention", "ffn", "exit")


@dataclass(frozen=True, slots=True)
class CatalogTile:
    tile_id: int
    vertex: _Vertex

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"tile_id": encode(self.tile_id), "vertex": encode(self.vertex)}


@dataclass(frozen=True, slots=True)
class CatalogReductionInventory:
    vertices: tuple[_Endpoint, ...]
    edges: tuple[_Edge, ...]
    tiles: tuple[CatalogTile, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"vertices": encode(self.vertices), "edges": encode(self.edges), "tiles": encode(self.tiles)}

    def verify(self, retained: tuple[tuple[int, StageTaggedMotif], ...]) -> None:
        expected = catalog_reduction_inventory(retained)
        endpoints = set(self.vertices)
        if any(src not in endpoints or dst not in endpoints for src, dst in self.edges):
            raise ModelingError("catalog_reduction_missing_seam_endpoint")
        if Counter(self.vertices) != Counter(expected.vertices):
            raise ModelingError("catalog_reduction_vertex_inventory_mismatch")
        if Counter(self.edges) != Counter(expected.edges):
            raise ModelingError("catalog_reduction_edge_inventory_mismatch")
        logical = Counter(tile.vertex for tile in expected.tiles)
        physical = Counter(tile.vertex for tile in self.tiles)
        if len({tile.tile_id for tile in self.tiles}) != len(self.tiles):
            raise ModelingError("catalog_reduction_duplicate_tile")
        if logical.keys() != physical.keys() or any(physical[key] < count for key, count in logical.items()):
            raise ModelingError("catalog_reduction_tile_projection_mismatch")


def catalog_reduction_inventory(word: tuple[tuple[int, StageTaggedMotif], ...]) -> CatalogReductionInventory:
    """Emit the stage-tagged motif ports and the seams in execution order."""
    vertices = tuple((index, port) for index, _ in word for port in _MOTIF_PORTS)
    edges = tuple(((index, a), (index, b)) for index, _ in word for a, b in pairwise(_MOTIF_PORTS))
    seams: tuple[_Edge, ...] = tuple(
        ((left, "exit"), (right, "entry")) for (left, _), (right, _) in pairwise(word)
    )
    projections = tuple((motif, port) for _, motif in word for port in _MOTIF_PORTS)
    return CatalogReductionInventory(vertices, edges + seams, tuple(
        CatalogTile(tile, vertex) for tile, vertex in enumerate(projections)
    ))


@dataclass(frozen=True, slots=True)
class CatalogReductionReceipt:
    retained_indices: tuple[int, ...]
    full_word: tuple[StageTaggedMotif, ...]
    retained_word: tuple[StageTaggedMotif, ...]
    full_repetitions: tuple[tuple[StageTaggedMotif, int], ...]
    certificate_sha256: str


def catalog_layer_motif_digest(plan: LayerPlan, model: ModelSpec) -> str:
    """INV-REDUCED-HOMOMORPHISM: bind source parameters and state ownership to a joint motif."""
    from .parameter_obligations import catalog_layer_owners
    from .weight_layer_terms import catalog_layer_weight_digest

    # A self-owner is local to a motif. Shared owners keep their checkpoint identity.
    kv, index_k, topk, candidate, index_source = (
        -2 if owner == plan.index else owner for owner in catalog_layer_owners(plan)
    )
    normalized = replace(
        plan, index=0, native_layer_id=-1, kv_owner_layer_id=kv, index_k_owner_layer_id=index_k,
        topk_owner_layer_id=topk, candidate_source_layer_id=candidate, index_source_layer_id=index_source,
    )
    return canonical_sha256((normalized, catalog_layer_weight_digest(plan, model)))


def _catalog_stage_tags(counts: tuple[int, ...], layers: int) -> tuple[int, ...]:
    if not counts or min(counts) <= 0 or sum(counts) != layers:
        raise ModelingError("catalog_reduction_invalid_stage_partition")
    return tuple(stage for stage, count in enumerate(counts) for _ in range(count))


def catalog_stage_word(model: ModelSpec, stage_layers: tuple[int, ...]) -> tuple[StageTaggedMotif, ...]:
    stages = _catalog_stage_tags(stage_layers, len(model.layer_plans))
    return tuple((stage, catalog_layer_motif_digest(layer, model))
                 for stage, layer in zip(stages, model.layer_plans, strict=True))


def _bind_reduced_word(
    model: ModelSpec, retained_indices: tuple[int, ...], full_stage_layers: tuple[int, ...],
    retained_stage_layers: tuple[int, ...], inventory: CatalogReductionInventory,
) -> tuple[tuple[StageTaggedMotif, ...], tuple[StageTaggedMotif, ...]]:
    from .parameter_obligations import catalog_layer_owners

    plans = model.layer_plans
    if len(plans) != model.layers or any(plan.index != i for i, plan in enumerate(plans)):
        raise ModelingError("catalog_reduction_invalid_full_layer_inventory")
    if (not retained_indices or retained_indices[0] < 0 or retained_indices[-1] >= len(plans)
            or any(a >= b for a, b in pairwise(retained_indices))):
        raise ModelingError("catalog_reduction_invalid_occurrence_map")
    selected = frozenset(retained_indices)
    dense_prefix = next((i for i, layer in enumerate(plans) if layer.ffn != _FfnKind.DENSE), len(plans))
    if not selected.issuperset(range(dense_prefix if dense_prefix < len(plans) else 0)):
        raise ModelingError("catalog_reduction_incomplete_dense_prefix")
    full = catalog_stage_word(model, full_stage_layers)
    stages = _catalog_stage_tags(retained_stage_layers, len(retained_indices))
    retained = tuple((stage, full[i][1]) for i, stage in zip(retained_indices, stages, strict=True))
    if any(full[i] != motif for i, motif in zip(retained_indices, retained, strict=True)):
        raise ModelingError("catalog_reduction_occurrence_changes_stage")
    if set(full) != set(retained) or set(pairwise(full)) != set(pairwise(retained)):
        raise ModelingError("catalog_reduction_tagged_motif_or_seam_mismatch")
    for stage in range(len(full_stage_layers)):
        full_local = [motif for motif in full if motif[0] == stage]
        retained_local = [motif for motif in retained if motif[0] == stage]
        if (full_local[0], full_local[-1]) != (retained_local[0], retained_local[-1]):
            raise ModelingError(f"catalog_reduction_stage_boundary_mismatch:{stage}")
    for i in retained_indices:
        if any(owner >= 0 and owner not in selected for owner in catalog_layer_owners(plans[i])):
            raise ModelingError(f"catalog_reduction_shared_owner_missing:{i}")
    inventory.verify(tuple(zip(retained_indices, retained, strict=True)))
    return full, retained


__all__ = ["FLEET_CATALOG_ENTRIES", "FLEET_MODEL_ALIASES", "build_fleet_model"]
