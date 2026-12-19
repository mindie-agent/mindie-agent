# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Streaming, runtime-agnostic on-disk checkpoint quantization reader.

[Role] Stream local ModelSlim ``quant_model_description*.json`` files (including
  ``> 50 MiB`` descriptors), parse HF ``config.json["quantization_config"]``
  metadata (``mxfp8``, ``fp8``, ``compressed-tensors``, ``awq``, ``gptq``,
  ``quark``) and pure native checkpoints into lossless L0 ``CheckpointQuantMap``
  records, and load the packaged 71+ curated checkpoint dataset read-only.
[Invariants] Strictly runtime-agnostic (zero inference-engine references);
  bounded O(unique patterns) streaming memory via a chunked JSON decoder; unknown non-empty quant tags raise ``ModelingError`` and never
  degrade to ``FLOAT``; reads perform zero network I/O and zero
  cache writes; provenance never leaks host home directories.
[Timeouts & Locks] Pure local/packaged reads and in-memory parsing; no network
  calls, subprocesses, or locks.
[Side-Effect Policy] Strictly read-only over local files and package data;
  never creates or mutates files on disk.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from itertools import product
from math import prod
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, Literal, Protocol, overload

from mindie_agent.core.safetensors_header import (
    SafetensorsHeaderInfo,
    TensorMeta,
)
from mindie_agent.core.safetensors_header import (
    read_safetensors_header as _read_safetensors_header,
)
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.conservation import (
    SafetensorsTensorName,
    SourceObligationEntry,
    SourceObligationLedger,
    StepBoundary,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import (
    CHECKPOINT_QUANT_MAP_SCHEMA,
    AuxiliaryParamObligation,
    CacheQuantProvenance,
    CacheQuantRule,
    CacheQuantScope,
    CheckpointFormat,
    CheckpointOrigin,
    CheckpointProvenance,
    CheckpointQuantMap,
    LayerQuantException,
    ModelScope,
    TensorPresenceDomain,
    TensorQuantRule,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue, freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    decode_json_object,
    is_wire_null,
    normalize_json,
    normalize_json_object,
    parse_json,
    plain_json_object,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model_types import (
    MX_SCALE_GROUP_SIZE,
    QuantSpec,
    category_overrides_from_mapping,
    layer_overrides_from_mapping,
    merge_source,
)
from mindie_agent.sim.schema.model_types import EngramStorageMode as EngramStorageMode

from .checkpoint_models import CHECKPOINT_MODELS

CURATED_CHECKPOINTS_SCHEMA = "mindie-sim.curated-checkpoints/1"
CURATED_DATA_REL_DIR = "data"
CURATED_DATA_FILENAME = "curated_checkpoints.json"
_MODEL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "_data" / "model_configs"
_SHARED_MODEL_CONFIGS = MappingProxyType({"deepseek-v3.1": "deepseek-v3.json"})

DEFAULT_STREAM_CHUNK_BYTES = 65536
MAX_SINGLE_MEMBER_CHARS = 16 * 1024 * 1024
MAX_CONFIG_FILE_BYTES = 16 * 1024 * 1024
QUANT_MAP_CACHE_MAXSIZE = 64

MXFP_GROUP_SIZE = 32
MXFP_SCALE_PACK = 2
MXFP_SCALE_BYTES = 1.0
FP8_DEFAULT_BLOCK_SIZE = 128
AWQ_DEFAULT_GROUP_SIZE = 128
GPTQ_DEFAULT_GROUP_SIZE = 128
AWQ_DEFAULT_BITS = 4
GPTQ_DEFAULT_BITS = 4
INT8_BITS = 8
INT4_BITS = 4
FP32_SCALE_BYTES = 4.0
BF16_SCALE_BYTES = 2.0

_ABS_HOME_PREFIX_RE = re.compile(r"^(?:/(?:Users|home|root)/|[A-Za-z]:\\Users\\)")
_EXPERT_INDEX_RE = re.compile(r"(\.experts\.)(\d+)(\.)")
_LAYER_INDEX_RE = re.compile(
    r"(^|\.)(layers|mtp|blocks|resblocks|proj|deepstack_merger_list)\.(?P<idx>\d+)(?=\.|$)"
)
_SHARD_TOKEN_RE = re.compile(r"(?<=\.)shard_(?:\d+|\*)(?=\.|$)")
_NUMERIC_SEGMENT_RE = re.compile(r"(?<=\.)\d+(?=\.)")

_TOP_LEVEL_META_KEYS = frozenset({
    "version", "model_quant_type", "kv_cache_type", "kv_quant_type",
    "fa_quant_type", "indexer_quant_type", "group_size", "is_rot_used",
    "metadata", "optional", "quant_method", "format", "w_bit", "a_bit",
})
_AUX_PARAM_SUFFIXES = frozenset({
    "bias", "weight_scale", "weight_offset", "scale_bias",
    "input_scale", "input_offset", "deq_scale", "quant_bias", "scale_inv",
})
_KV_AUX_SUFFIXES = frozenset({"kv_cache_scale", "kv_cache_offset"})
_FA_AUX_SUFFIXES = frozenset({
    "fa_q.scale", "fa_q.offset", "fa_k.scale", "fa_k.offset",
    "fa_v.scale", "fa_v.offset",
})

class CheckpointSource(StrEnum):
    MODELSLIM = "modelslim_description"
    HUGGING_FACE = "hf_quantization_config"
    NATIVE = "unquantized_native"
    SYNTHETIC = "explicit_synthetic_preset"


class _OverrideCategory(StrEnum):
    """ModelSlim categories that can require an explicit same-format override."""

    ROUTED_EXPERT = "routed_expert"
    LM_HEAD = "lm_head"
    INDEXER_WK = "indexer.wk"
    INDEXER_WEIGHTS = "indexer.weights"
    INDEXER_WQ = "indexer.wq"
    INDEXER_FP8 = "indexer_fp8"


class _ModelScope(StrEnum):
    TARGET = "target"
    DRAFT = "draft"
    VISION = "vision"
    PROJECTOR = "projector"


class ModelSlimQuantTag(StrEnum):
    """ModelSlim wire vocabulary, before linear-projection aliases are applied."""

    FLOAT = "FLOAT"
    BF16 = "BF16"
    FP16 = "FP16"
    NONE = "NONE"
    W8A8 = "W8A8"
    W8A8_DYNAMIC = "W8A8_DYNAMIC"
    W8A8_MIX = "W8A8_MIX"
    W8A8_MXFP8 = "W8A8_MXFP8"
    W8A8_FP8 = "W8A8_FP8"
    W8A8_INT8 = "W8A8_INT8"
    W8A8_MXFP = "W8A8_MXFP"
    W8A8C8 = "W8A8C8"
    W4A8_DYNAMIC = "W4A8_DYNAMIC"
    W4A8 = "W4A8"
    W4A8_MXFP = "W4A8_MXFP"
    W4A8_MXFP4 = "W4A8_MXFP4"
    W4A8_MXFP4_DYNAMIC = "W4A8_MXFP4_DYNAMIC"
    W4A4_MXFP4 = "W4A4_MXFP4"
    W4A4_MXFP = "W4A4_MXFP"
    W4A4_DYNAMIC = "W4A4_DYNAMIC"
    W4A4 = "W4A4"
    FP8_DYNAMIC = "FP8_DYNAMIC"
    FP8 = "FP8"
    MXFP8 = "MXFP8"
    MXFP8_DYNAMIC = "MXFP8_DYNAMIC"
    MXFP4 = "MXFP4"
    INT8_DYNAMIC = "INT8_DYNAMIC"
    INT8_SYM = "INT8_SYM"
    INT8 = "INT8"
    INT4 = "INT4"
    W4A16_AWQ = "W4A16_AWQ"
    W4A16_GPTQ = "W4A16_GPTQ"
    W8A16_GPTQ = "W8A16_GPTQ"
    W4A16_COMPRESSED = "W4A16_COMPRESSED"
    W4A8_COMPRESSED = "W4A8_COMPRESSED"
    QUARK_FP8 = "QUARK_FP8"
    QUARK_MXFP4 = "QUARK_MXFP4"
    QUARK_INT8 = "QUARK_INT8"
    FAQUANT = "FAQuant"
    FAKQUANT = "FAKQuant"
    C8 = "C8"
    QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    QK_FP8_DYNAMIC = "QK_FP8_DYNAMIC"
    QK_INT8_DYNAMIC = "QK_INT8_DYNAMIC"
    QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL = "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"

    @classmethod
    def decode(cls, raw: str) -> ModelSlimQuantTag:
        try:
            return cls[raw.strip().upper().replace("-", "_")]
        except KeyError as exc:
            raise ModelingError(f"unknown_checkpoint_quant_tag:{raw}") from exc

    @classmethod
    def cache_tag(cls, raw: str) -> ModelSlimQuantTag:
        return cls.decode(raw) if raw else cls.NONE

    @property
    def cache_dtype(self) -> str:
        if self in _FP8_CACHE_TAGS:
            return DTypeCode.FP8_E4M3
        if self in _INT8_CACHE_TAGS:
            return DTypeCode.INT8
        return ""

    @property
    def table_mode(self) -> Slot[EngramStorageMode]:
        match self:
            case ModelSlimQuantTag.INT8_SYM | ModelSlimQuantTag.INT8:
                return Slot.of(EngramStorageMode.DEVICE_INT8_FP32)
            case ModelSlimQuantTag.FLOAT | ModelSlimQuantTag.BF16 | ModelSlimQuantTag.FP16 | ModelSlimQuantTag.NONE:
                return Slot.of(EngramStorageMode.DEVICE_BF16)
        # Generic linear recipes do not describe a table scale plane.
        return EMPTY_SLOT


_MXFP8_CACHE_TAGS = frozenset({
    ModelSlimQuantTag.MXFP8, ModelSlimQuantTag.MXFP8_DYNAMIC, ModelSlimQuantTag.W8A8_MXFP8,
    ModelSlimQuantTag.QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL,
})
_FP8_CACHE_TAGS = _MXFP8_CACHE_TAGS | {
    ModelSlimQuantTag.FP8, ModelSlimQuantTag.FP8_DYNAMIC, ModelSlimQuantTag.QK_FP8_DYNAMIC,
    ModelSlimQuantTag.W8A8_FP8, ModelSlimQuantTag.QUARK_FP8,
}
_INT8_CACHE_TAGS = frozenset({
    ModelSlimQuantTag.INT8, ModelSlimQuantTag.INT8_SYM, ModelSlimQuantTag.INT8_DYNAMIC,
    ModelSlimQuantTag.W8A8_INT8, ModelSlimQuantTag.QUARK_INT8,
    ModelSlimQuantTag.QK_INT8_DYNAMIC, ModelSlimQuantTag.QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL,
})
_KV_ONLY_INT8_TAGS = frozenset({ModelSlimQuantTag.C8, ModelSlimQuantTag.FAQUANT, ModelSlimQuantTag.FAKQUANT})
_CACHE_ONLY_TAGS = frozenset({
    ModelSlimQuantTag.FAQUANT, ModelSlimQuantTag.FAKQUANT, ModelSlimQuantTag.C8,
    ModelSlimQuantTag.QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL, ModelSlimQuantTag.QK_FP8_DYNAMIC,
    ModelSlimQuantTag.QK_INT8_DYNAMIC,
    ModelSlimQuantTag.QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL,
})
KNOWN_MODELSLIM_WEIGHT_TAGS = frozenset(tag.value for tag in ModelSlimQuantTag if tag not in _CACHE_ONLY_TAGS)
KNOWN_MODELSLIM_CACHE_TAGS = frozenset(tag.value for tag in _CACHE_ONLY_TAGS | {
    ModelSlimQuantTag.INT8_DYNAMIC, ModelSlimQuantTag.FP8_DYNAMIC,
    ModelSlimQuantTag.MXFP8_DYNAMIC, ModelSlimQuantTag.INT8_SYM,
})
KNOWN_MODELSLIM_TAGS_UPPER = frozenset(tag.name for tag in ModelSlimQuantTag)

class _HfMethod(StrEnum):
    FP8 = "fp8"
    DEEPSEEK_FP8 = "deepseek_v4_fp8"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    QUAROT = "quarot_msmodelslim_mxfp8_mxfp4"
    COMPRESSED_TENSORS = "compressed-tensors"
    AWQ = "awq"
    GPTQ = "gptq"
    QUARK = "quark"
    ASCEND = "ascend"

    @classmethod
    def decode(cls, raw: str) -> _HfMethod:
        try:
            return cls(raw.strip().lower())
        except ValueError as exc:
            raise ModelingError(f"unknown_checkpoint_quant_tag:{raw or 'missing_quant_method'}") from exc


_SUPPORTED_HF_QUANT_METHODS = frozenset(method.value for method in _HfMethod)


class _CacheProvenance(StrEnum):
    CHECKPOINT = "checkpoint"
    CLI_OVERRIDE = "cli_override"
    STACK_DEFAULT = "stack_default"
    NATIVE = "native"


class _FormatAlias(StrEnum):
    NONE = "none"
    AUTO = "auto"
    FP8 = "fp8"
    FP4 = "fp4"
    E4M3 = "e4m3"
    E4M3_FN = "e4m3fn"
    E5M2 = "e5m2"
    FLOAT8_E4M3 = "float8_e4m3"
    FLOAT8_E4M3_FN = "float8_e4m3fn"
    FLOAT8_E5M2 = "float8_e5m2"
    FP8_E4M3_FN = "fp8_e4m3fn"
    FP8_DYNAMIC = "fp8_dynamic"
    C8 = "c8"
    W8A8C8 = "w8a8c8"


_HF_FP8_FORMATS: Mapping[str, DTypeCode] = {
    _FormatAlias.E4M3: DTypeCode.FP8_E4M3, _FormatAlias.E4M3_FN: DTypeCode.FP8_E4M3,
    _FormatAlias.FLOAT8_E4M3: DTypeCode.FP8_E4M3, _FormatAlias.FLOAT8_E4M3_FN: DTypeCode.FP8_E4M3,
    _FormatAlias.E5M2: DTypeCode.FP8_E5M2, _FormatAlias.FLOAT8_E5M2: DTypeCode.FP8_E5M2,
    DTypeCode.FP8_E4M3: DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2: DTypeCode.FP8_E5M2,
}


class _NumberKind(StrEnum):
    FLOAT = "float"
    INTEGER = "int"


@dataclass(frozen=True, slots=True)
class _CheckpointFields:
    """Decode optional fields of an already normalized HF or ModelSlim record."""

    data: Mapping[str, JsonValue]

    def value(self, key: str, *aliases: str) -> JsonValue:
        for name in (key, *aliases):
            if name in self.data and not is_wire_null(self.data[name]):
                return self.data[name]
        return JsonNull.NULL

    def text(self, key: str, default: str = "", *aliases: str) -> str:
        raw = self.value(key, *aliases)
        if is_wire_null(raw):
            return default
        if not isinstance(raw, str):
            raise ModelingError(f"checkpoint_expected_string:{key}")
        return raw.strip() or default

    def integer(self, key: str, default: int, *aliases: str) -> int:
        raw = self.value(key, *aliases)
        return default if is_wire_null(raw) else wire_integer(raw, f"invalid_{key}")

    def flag(self, key: str, default: bool) -> bool:
        raw = self.value(key)
        if is_wire_null(raw):
            return default
        if not isinstance(raw, bool):
            raise ModelingError(f"checkpoint_expected_boolean:{key}")
        return raw

    def section(self, key: str) -> JsonObject:
        raw = self.value(key)
        return {} if is_wire_null(raw) else wire_mapping(raw, f"hf_{key}_requires_mapping")

    def array(self, key: str, label: str) -> Sequence[JsonValue]:
        raw = self.value(key)
        return () if is_wire_null(raw) else wire_array(raw, label)


@dataclass(frozen=True, slots=True)
class _TagSpec:
    weight_block: tuple[int, int]
    expert_block: int
    scale_format: str
    scale_bytes: float
    activation_group_size: int
    activation_scale_format: str
    activation_scale_pack: int
    is_quantized: bool
    weight_format: str = ""
    activation_format: str = ""
    ledger_format: str = ""
    runtime_weight_scale_format: str = ""
    runtime_weight_scale_bytes: float = 0.0
    runtime_activation_scale_format: str = ""
    runtime_int8_weight_metadata: str = ""

    @overload
    def __getitem__(self, key: Literal["weight_block"]) -> tuple[int, int]: ...
    @overload
    def __getitem__(self, key: Literal["expert_block"]) -> int: ...
    @overload
    def __getitem__(self, key: Literal["is_quantized"]) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["weight_format", "activation_format", "ledger_format", "scale_format"]) -> str: ...

    def __getitem__(self, key: Literal[
        "weight_block", "expert_block", "is_quantized", "weight_format",
        "activation_format", "ledger_format", "scale_format",
    ]) -> str | int | tuple[int, int] | bool:
        match key:
            case "weight_block":
                return self.weight_block
            case "expert_block":
                return self.expert_block
            case "is_quantized":
                return self.is_quantized
            case "weight_format":
                return self.weight_format
            case "activation_format":
                return self.activation_format
            case "ledger_format":
                return self.ledger_format
            case "scale_format":
                return self.scale_format
        raise KeyError(key)


_MX_BASE = _TagSpec(
    weight_block=(1, MXFP_GROUP_SIZE), expert_block=MXFP_GROUP_SIZE,
    scale_format="fp8_e8m0", scale_bytes=MXFP_SCALE_BYTES,
    activation_group_size=MXFP_GROUP_SIZE, activation_scale_format="fp8_e8m0",
    activation_scale_pack=MXFP_SCALE_PACK, is_quantized=True,
)
_INT_BASE = _TagSpec(
    weight_block=(1, 1), expert_block=1, scale_format="fp32", scale_bytes=FP32_SCALE_BYTES,
    activation_group_size=0, activation_scale_format="fp32",
    activation_scale_pack=1, is_quantized=True, runtime_activation_scale_format="fp32",
)
_INT8 = replace(
    _INT_BASE, weight_format="int8", activation_format="int8", ledger_format="W8A8",
    runtime_weight_scale_format="bf16", runtime_weight_scale_bytes=BF16_SCALE_BYTES,
    runtime_int8_weight_metadata="scale_only",
)
_INT4 = replace(
    _INT_BASE, weight_format="int4",
    runtime_weight_scale_format="fp32", runtime_weight_scale_bytes=FP32_SCALE_BYTES,
    runtime_int8_weight_metadata="scale_offset",
)
TAG_SPEC_TABLE = MappingProxyType({
    "W8A8_MXFP8": replace(_MX_BASE, weight_format="fp8_e4m3", activation_format="fp8_e4m3", ledger_format="MXFP8"),
    "W4A8_MXFP": replace(_MX_BASE, weight_format="mxfp4", activation_format="fp8_e4m3", ledger_format="MXFP4"),
    "W4A4_MXFP4": replace(_MX_BASE, weight_format="mxfp4", activation_format="fp4_e2m1", ledger_format="MXFP4"),
    "W8A8_DYNAMIC": _INT8,
    "W8A8": _INT8,
    "W8A8_MIX": _INT8,
    "W4A8_DYNAMIC": replace(_INT4, activation_format="int8", ledger_format="W4A8"),
    "W4A4_DYNAMIC": replace(_INT4, activation_format="int4", ledger_format="W4A4"),
    "FP8_DYNAMIC": _TagSpec(
        weight_format="fp8_e4m3", activation_format="fp8_e4m3", ledger_format="FP8",
        weight_block=(FP8_DEFAULT_BLOCK_SIZE, FP8_DEFAULT_BLOCK_SIZE), expert_block=MXFP_GROUP_SIZE,
        scale_format="fp32", scale_bytes=FP32_SCALE_BYTES, activation_group_size=FP8_DEFAULT_BLOCK_SIZE,
        activation_scale_format="fp32", activation_scale_pack=1, is_quantized=True,
    ),
    "FLOAT": _TagSpec(
        weight_format="bf16", activation_format="bf16", ledger_format="BF16",
        weight_block=(0, 0), expert_block=0, scale_format="none", scale_bytes=0.0,
        activation_group_size=0, activation_scale_format="", activation_scale_pack=1, is_quantized=False,
    ),
})
TAG_ALIASES: Mapping[str, str] = MappingProxyType({
    "W8A8_MXFP8": "W8A8_MXFP8", "MXFP8": "W8A8_MXFP8",
    "W8A8_MXFP": "W8A8_MXFP8", "MXFP8_DYNAMIC": "W8A8_MXFP8",
    "W4A8_MXFP": "W4A8_MXFP", "W4A8_MXFP4": "W4A8_MXFP",
    "MXFP4": "W4A8_MXFP", "W4A8_MXFP4_DYNAMIC": "W4A8_MXFP",
    "W4A4_MXFP4": "W4A4_MXFP4", "W4A4_MXFP": "W4A4_MXFP4",
    "MXFP4_W4A4": "W4A4_MXFP4",
    "W8A8_DYNAMIC": "W8A8_DYNAMIC", "W8A8_INT8": "W8A8_DYNAMIC",
    "W8A8": "W8A8", "W8A8_MIX": "W8A8_MIX", "W8A8C8": "W8A8",
    "INT8": "W8A8", "INT8_DYNAMIC": "W8A8_DYNAMIC", "INT8_SYM": "W8A8_DYNAMIC",
    "W4A8_DYNAMIC": "W4A8_DYNAMIC", "W4A8": "W4A8_DYNAMIC", "INT4": "W4A8_DYNAMIC",
    "W4A4_DYNAMIC": "W4A4_DYNAMIC", "W4A4": "W4A4_DYNAMIC",
    "FP8_DYNAMIC": "FP8_DYNAMIC", "FP8": "FP8_DYNAMIC", "W8A8_FP8": "FP8_DYNAMIC",
    "FLOAT": "FLOAT", "BF16": "FLOAT", "FP16": "FLOAT", "NONE": "FLOAT",
})
STANDARD_UNQUANTIZED_EXCLUSIONS: tuple[str, ...] = (
    "attn_res_proj", "router", "lm_head", "embedding", "norm", "mhc",
    "vision", "projector", "conv_weight_f32", "conv_weight_bf16",
)
_VISION_PREFIXES = (
    "vision_tower.", "vision_model.", "vision.", "model.visual.",
    "model.vision_tower.", "model.vision_model.", "visual.",
)
_PROJECTOR_PREFIXES = (
    "mm_projector.", "multi_modal_projector.", "aligner.",
    "patch_merge_mlp.", "vit_large_projector.",
)
_KDA_EXACT_COMPONENTS = frozenset({
    "f_a_proj", "f_b_proj", "b_proj", "g_a_proj", "g_b_proj",
    "q_conv1d", "k_conv1d", "v_conv1d",
})
_MLA_EXACT_COMPONENTS = frozenset({
    "kv_a_proj_with_mqa", "kv_b_proj", "q_a_proj", "q_b_proj",
})
_NORM_EXACT_COMPONENTS = frozenset({
    "input_layernorm", "post_attention_layernorm", "q_a_layernorm",
    "kv_a_layernorm", "q_norm", "k_norm", "o_norm", "norm", "norm0",
    "norm1", "norm2", "final_layernorm", "q_layernorm", "k_layernorm",
    "self_attention_res_norm", "mlp_res_norm", "output_attn_res_norm",
    "routed_expert_norm", "hc_norm", "post_norm", "norm_conv",
    "norm_key", "norm_query", "enorm", "hnorm", "attn_norm", "ffn_norm",
    "pre_fc_norm_embedding", "pre_fc_norm_hidden",
})
_ATTN_RES_PROJ_COMPONENTS = frozenset({
    "self_attention_res_proj", "mlp_res_proj", "output_attn_res_proj",
})


def _sanitize_checkpoint_id(raw_id: str) -> str:
    text = raw_id.strip()
    if not text:
        return "local://checkpoint"
    if _ABS_HOME_PREFIX_RE.match(text):
        path = Path(text)
        label = path.parent.name if path.is_file() and path.parent.name else path.name
        return f"local://{label or 'checkpoint'}"
    return text


def _sanitize_descriptor_path(path: Path | str) -> str:
    raw = str(path or "").strip()
    if not raw:
        return ""
    if _ABS_HOME_PREFIX_RE.match(raw) or Path(raw).is_absolute():
        return Path(raw).name
    return raw


def _validate_known_tag(raw_tag: str) -> str:
    tag = str(raw_tag or "").strip()
    if not tag:
        return ""
    ModelSlimQuantTag.decode(tag)
    return tag


_CANONICAL_TAGS = MappingProxyType({
    **{tag: ModelSlimQuantTag(tag) for tag in TAG_SPEC_TABLE},
    **{alias: ModelSlimQuantTag(tag) for alias, tag in TAG_ALIASES.items()},
})


def normalize_quant_tag_strict(raw_tag: str) -> ModelSlimQuantTag:
    """Validate and canonicalize a quant tag; unknown non-empty tags raise."""
    if (direct := _CANONICAL_TAGS.get(raw_tag)) is not None:
        return direct
    cleaned = str(raw_tag or "").strip()
    if not cleaned:
        return ModelSlimQuantTag.FLOAT
    canonical = _CANONICAL_TAGS.get(cleaned.upper().replace("-", "_"))
    if canonical is not None:
        return canonical
    raise ModelingError(f"unknown_checkpoint_quant_tag:{cleaned}")


_NATIVE_FLOAT_ALIASES = {
    "bf16": DTypeCode.BF16, "bfloat16": DTypeCode.BF16,
    "fp16": DTypeCode.FP16, "float16": DTypeCode.FP16, "half": DTypeCode.FP16,
    "fp32": DTypeCode.FP32, "float32": DTypeCode.FP32, "float": DTypeCode.FP32,
}


def _extract_native_float_dtype(config: Mapping[str, JsonValue]) -> str:
    root = _CheckpointFields(config)
    text = _CheckpointFields(root.section("text_config"))
    raw = text.text("torch_dtype", "", "dtype") or root.text("torch_dtype", "", "dtype")
    if raw is None or is_wire_null(raw) or not str(raw).strip():
        return ""
    lower = str(raw).strip().lower().removeprefix("torch.")
    if lower in _NATIVE_FLOAT_ALIASES:
        return _NATIVE_FLOAT_ALIASES[lower].value
    return lower


def _require_native_float_dtype(native: str, *, checkpoint_id: str = "") -> str:
    if not native:
        detail = f":{checkpoint_id}" if checkpoint_id else ""
        raise ModelingError(f"checkpoint_native_float_dtype_required{detail}")
    return native


def _infer_scope(tensor_key: str) -> ModelScope:
    lower = tensor_key.lower()
    if lower.startswith("mtp.") or ".mtp." in lower or ".mtp_block." in lower:
        return _ModelScope.DRAFT.value
    if lower.startswith(_VISION_PREFIXES):
        return _ModelScope.VISION.value
    if (
        lower.startswith(_PROJECTOR_PREFIXES)
        or ".merger." in lower
        or ".deepstack_merger_list." in lower
    ):
        return _ModelScope.PROJECTOR.value
    return _ModelScope.TARGET.value


def _split_tensor_suffix(raw_key: str) -> tuple[str, str, bool]:
    """Return ``(module_key, aux_suffix, had_weight_suffix)``."""
    for fa_suf in _FA_AUX_SUFFIXES:
        marker = "." + fa_suf
        if raw_key.endswith(marker):
            return raw_key[: -len(marker)], fa_suf, False
    head, sep, tail = raw_key.rpartition(".")
    if sep:
        if tail == "weight":
            return head, "weight", True
        if tail in _AUX_PARAM_SUFFIXES or tail in _KV_AUX_SUFFIXES:
            return head, tail, False
    return raw_key, "", False


def _extract_pattern_and_coords(module_key: str) -> tuple[str, Slot[int], Slot[int]]:
    """Normalize a tensor module path and extract ``(layer_id, expert_id)``."""
    expert_id: Slot[int] = EMPTY_SLOT
    em = _EXPERT_INDEX_RE.search(module_key)
    cur = module_key
    if em is not None:
        expert_id = Slot.of(int(em.group(2)))
        cur = cur[:em.start(2)] + "*" + cur[em.end(2):]

    layer_id: Slot[int] = EMPTY_SLOT
    lm = _LAYER_INDEX_RE.search(cur)
    if lm is not None:
        layer_id = Slot.of(int(lm.group("idx")))
        cur = cur[: lm.start("idx")] + "*" + cur[lm.end("idx") :]

    cur = _SHARD_TOKEN_RE.sub("*", cur)
    cur = _NUMERIC_SEGMENT_RE.sub("*", cur)
    return cur, layer_id, expert_id


def encode_int_ranges(values: Sequence[int]) -> list[JsonValue]:
    """Losslessly compress sorted non-negative integers into runs ``[lo, hi]``."""
    ordered = sorted(set(int(v) for v in values))
    if not ordered:
        return []
    runs: list[JsonValue] = []
    start = prev = ordered[0]
    for cur in ordered[1:]:
        if cur == prev + 1:
            prev = cur
            continue
        runs.append([start, prev] if prev > start else start)
        start = prev = cur
    runs.append([start, prev] if prev > start else start)
    return runs


def decode_int_ranges(encoded: Sequence[JsonValue]) -> tuple[int, ...]:
    """Expand range-encoded integers back into a sorted tuple."""
    out: list[int] = []
    for item in encoded:
        if isinstance(item, list) and len(item) == 2:
            out.extend(range(wire_integer(item[0], "catalog_numeric_value_invalid"), wire_integer(item[1], "catalog_numeric_value_invalid") + 1))
        else:
            out.append(wire_integer(item, "catalog_numeric_value_invalid"))
    return tuple(out)


class _Digest(Protocol):
    def update(self, data: bytes, /) -> None: ...
    def hexdigest(self) -> str: ...


class _ChunkedJsonScanner:
    """Bounded-memory incremental scanner over a top-level JSON object."""

    def __init__(self, raw_fp: BinaryIO, hasher: _Digest, chunk_size: int) -> None:
        self._fp = raw_fp
        self._hasher = hasher
        self._chunk_size = max(1, int(chunk_size))
        self._decoder = json.JSONDecoder()
        self._utf8 = codecs.getincrementaldecoder("utf-8-sig")()
        self._buf = ""
        self._pos = 0
        self._eof = False

    def _fill(self) -> bool:
        if self._eof:
            return False
        raw = self._fp.read(self._chunk_size)
        if not raw:
            tail = self._utf8.decode(b"", final=True)
            if tail:
                self._buf += tail
            self._eof = True
            return bool(tail)
        self._hasher.update(raw)
        self._buf += self._utf8.decode(raw, final=False)
        return True

    def _skip_ws(self) -> None:
        while True:
            while self._pos < len(self._buf) and self._buf[self._pos] in " \t\r\n":
                self._pos += 1
            if self._pos < len(self._buf):
                return
            self._buf = ""
            self._pos = 0
            if not self._fill():
                return

    def _decode_next(self) -> JsonValue:
        self._skip_ws()
        while True:
            if self._pos >= len(self._buf):
                raise ModelingError("checkpoint_json_unexpected_eof")
            lead = self._buf[self._pos]
            try:
                decoded: tuple[JsonValue, int] = self._decoder.raw_decode(self._buf, self._pos)
                val, end = decoded
            except json.JSONDecodeError as exc:
                decode_error = exc
            else:
                if end - self._pos > MAX_SINGLE_MEMBER_CHARS:
                    raise ModelingError("checkpoint_json_member_too_large")
                if lead not in {'"', "{", "["} and not self._eof and (
                    end == len(self._buf) or self._buf[end] in ".eE"
                ):
                    if len(self._buf) - self._pos > MAX_SINGLE_MEMBER_CHARS:
                        raise ModelingError("checkpoint_json_member_too_large")
                    self._fill()
                    continue
                self._pos = end
                return normalize_json(val)
            if not self._eof:
                if len(self._buf) - self._pos > MAX_SINGLE_MEMBER_CHARS:
                    raise ModelingError("checkpoint_json_member_too_large") from decode_error
                if self._fill():
                    continue
            raise ModelingError(f"checkpoint_json_malformed:{decode_error.msg}") from decode_error

    def iter_items(self) -> Iterator[tuple[str, JsonValue]]:
        self._skip_ws()
        if self._pos >= len(self._buf) or self._buf[self._pos] != "{":
            raise ModelingError("checkpoint_json_requires_object")
        self._pos += 1
        self._skip_ws()
        if self._pos < len(self._buf) and self._buf[self._pos] == "}":
            self._pos += 1
            self._finish()
            return
        while True:
            key = self._decode_next()
            if not isinstance(key, str):
                raise ModelingError("checkpoint_json_key_not_string")
            self._skip_ws()
            if self._pos >= len(self._buf) or self._buf[self._pos] != ":":
                raise ModelingError("checkpoint_json_expected_colon")
            self._pos += 1
            value = self._decode_next()
            yield key, value
            if self._pos >= self._chunk_size:
                self._buf = self._buf[self._pos :]
                self._pos = 0
            self._skip_ws()
            if self._pos >= len(self._buf):
                raise ModelingError("checkpoint_json_unexpected_eof")
            sep = self._buf[self._pos]
            self._pos += 1
            if sep == "}":
                self._finish()
                return
            if sep != ",":
                raise ModelingError(f"checkpoint_json_expected_comma_or_end:{sep!r}")


    def _finish(self) -> None:
        self._skip_ws()
        if self._pos < len(self._buf):
            raise ModelingError("checkpoint_json_trailing_data")


def iter_json_object_items(
    path: Path | str,
    *,
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> tuple[Iterator[tuple[str, JsonValue]], _Digest]:
    """Stream top-level JSON object members from disk with live SHA-256 hashing.

    Exhaust the iterator to validate the complete document and finalize its digest.
    """
    target = Path(path)
    if not target.is_file():
        raise ModelingError(f"checkpoint_file_not_found:{target.name}")
    hasher = hashlib.sha256()

    def _gen() -> Iterator[tuple[str, JsonValue]]:
        try:
            with target.open("rb") as raw_fp:
                yield from _ChunkedJsonScanner(raw_fp, hasher, chunk_size).iter_items()
        except ModelingError:
            raise
        except (RecursionError, ValueError) as exc:
            raise ModelingError(f"checkpoint_json_stream_error:{target.name}:{exc}") from exc
        except TimeoutError:
            raise
        except OSError as exc:
            raise ModelingError(
                f"checkpoint_file_unreadable:{target.name}:{type(exc).__name__}"
            ) from exc

    return _gen(), hasher


def _infer_cache_scale_dtypes(
    kv_tag: str,
    index_tag: str,
    aux_buffers: set[str],
) -> tuple[str, str, str]:
    kv = ModelSlimQuantTag.cache_tag(kv_tag)
    idx = ModelSlimQuantTag.cache_tag(index_tag)
    kv_scale = ""
    if kv in _MXFP8_CACHE_TAGS:
        kv_scale = DTypeCode.FP8_E8M0
    elif kv in _KV_ONLY_INT8_TAGS or kv in {ModelSlimQuantTag.INT8_DYNAMIC, ModelSlimQuantTag.FP8_DYNAMIC}:
        kv_scale = DTypeCode.FP32
    kv_offset = ""
    if aux_buffers.intersection({"kv_cache_offset", "fa_k.offset", "fa_v.offset", "fa_q.offset"}):
        kv_offset = DTypeCode.INT8 if kv in {ModelSlimQuantTag.C8, ModelSlimQuantTag.INT8_DYNAMIC} else DTypeCode.FP32
    idx_scale = ""
    if idx in _MXFP8_CACHE_TAGS:
        idx_scale = DTypeCode.FP8_E8M0
    elif idx in _FP8_CACHE_TAGS:
        idx_scale = DTypeCode.FP32
    elif idx in _INT8_CACHE_TAGS:
        idx_scale = DTypeCode.FP16
    return kv_scale, idx_scale, kv_offset


def _majority_tag(counts: Mapping[str, int]) -> str:
    return min((-count, tag) for tag, count in counts.items())[1]


def _select_dominant_kv_tag(
    layer_kv_tags: Mapping[int, str],
    top_kv: str,
    top_fa: str,
) -> str:
    # FA markers name auxiliary tensors. A homogeneous packet declaration
    # on the attention layers describes the actual cache representation.
    if (layer_kv_tags and set(layer_kv_tags.values()) == {ModelSlimQuantTag.QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL}
            and ModelSlimQuantTag.cache_tag(top_kv or top_fa) in {ModelSlimQuantTag.FAQUANT, ModelSlimQuantTag.FAKQUANT}):
        return ModelSlimQuantTag.QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL.value
    if top_kv or top_fa:
        if top_kv == ModelSlimQuantTag.FAQUANT and top_fa:
            return top_fa
        return top_kv or top_fa
    if layer_kv_tags:
        counts: dict[str, int] = defaultdict(int)
        for tag in layer_kv_tags.values():
            counts[tag] += 1
        dominant = _majority_tag(counts)
        return dominant
    return ""


def _compile_pattern_exceptions(
    scope: ModelScope,
    pattern: str,
    tag_map: Mapping[str, set[tuple[Slot[int], Slot[int]]]],
    exc_tag: str,
    coords: set[tuple[Slot[int], Slot[int]]],
) -> list[LayerQuantException]:
    by_layer_exps: dict[int, set[Slot[int]]] = defaultdict(set)
    for layer, expert in coords:
        if layer.present:
            by_layer_exps[layer.value].add(expert)
    all_layer_exps = {
        lid: {eid for t_coords in tag_map.values() for l2, eid in t_coords if l2.present and l2.value == lid}
        for lid in by_layer_exps
    }
    full_layers = sorted(
        lid for lid, eids in by_layer_exps.items() if eids == all_layer_exps[lid]
    )
    out: list[LayerQuantException] = []
    if full_layers:
        out.append(
            LayerQuantException(
                pattern=pattern,
                scope=scope,
                layer_indices=tuple(full_layers),
                raw_tag=exc_tag,
            )
        )
    full_set = set(full_layers)
    for lid in sorted(by_layer_exps):
        if lid in full_set:
            continue
        spec_exps = tuple(sorted(e.value for e in by_layer_exps[lid] if e.present))
        out.append(
            LayerQuantException(
                pattern=pattern,
                scope=scope,
                layer_indices=(lid,),
                raw_tag=exc_tag,
                expert_indices=spec_exps,
            )
        )
    return out


_PatternCoordinates = set[tuple[Slot[int], Slot[int]]]


def _tag_rank(entry: tuple[str, _PatternCoordinates]) -> tuple[int, bool, str]:
    tag, coords = entry
    return -len(coords), normalize_quant_tag_strict(tag) == ModelSlimQuantTag.FLOAT, tag


def _first_layer(entry: tuple[tuple[int, ...], list[int]]) -> int:
    return entry[1][0]


def _compile_rules_and_exceptions(
    pat_coords: Mapping[tuple[ModelScope, str], Mapping[str, set[tuple[Slot[int], Slot[int]]]]],
) -> tuple[tuple[TensorQuantRule, ...], tuple[LayerQuantException, ...]]:
    rules: list[TensorQuantRule] = []
    exceptions: list[LayerQuantException] = []
    for (scope, pattern), tag_map in sorted(pat_coords.items()):
        experts_by_layer: dict[int, set[int]] = defaultdict(set)
        has_any_expert = False
        for coords in tag_map.values():
            for layer, expert in coords:
                if expert.present:
                    has_any_expert = True
                    if layer.present:
                        experts_by_layer[layer.value].add(expert.value)
        distinct_exp_sets = {frozenset(eids) for eids in experts_by_layer.values()} if has_any_expert else set()
        if len(distinct_exp_sets) > 1:
            overall_top = sorted(
                tag_map.items(),
                key=_tag_rank,
            )[0][0]
            layers_by_eset: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for lid, eids in sorted(experts_by_layer.items()):
                layers_by_eset[tuple(sorted(eids))].append(lid)
            for eset, group_layers in sorted(layers_by_eset.items(), key=_first_layer):
                layer_set = set(group_layers)
                sub_tag_map = {
                    t: {(layer, expert) for layer, expert in coords if layer.present and layer.value in layer_set}
                    for t, coords in tag_map.items()
                }
                sub_tag_map = {t: c for t, c in sub_tag_map.items() if c}
                def sub_rank(
                    entry: tuple[str, _PatternCoordinates], top: str = overall_top,
                ) -> tuple[int, bool, bool, str]:
                    count, floating, tag = _tag_rank(entry)
                    return count, tag != top, floating, tag

                ranked = sorted(sub_tag_map.items(), key=sub_rank)
                presence = TensorPresenceDomain(
                    scope=scope, layer_indices=tuple(group_layers), expert_indices=eset,
                )
                rules.append(TensorQuantRule(pattern=pattern, raw_tag=ranked[0][0], presence=Slot.of(presence)))
                for exc_tag, coords in ranked[1:]:
                    exceptions.extend(
                        _compile_pattern_exceptions(scope, pattern, sub_tag_map, exc_tag, coords)
                    )
            continue

        all_layers = sorted({lid.value for coords in tag_map.values() for lid, _ in coords if lid.present})
        all_experts = sorted({eid.value for coords in tag_map.values() for _, eid in coords if eid.present})
        presence = TensorPresenceDomain(
            scope=scope,
            layer_indices=tuple(all_layers),
            expert_indices=tuple(all_experts),
        )
        ranked = sorted(
            tag_map.items(),
            key=_tag_rank,
        )
        rules.append(TensorQuantRule(pattern=pattern, raw_tag=ranked[0][0], presence=Slot.of(presence)))
        for exc_tag, coords in ranked[1:]:
            exceptions.extend(
                _compile_pattern_exceptions(scope, pattern, tag_map, exc_tag, coords)
            )
    return tuple(rules), tuple(exceptions)


def _compile_auxiliary_obligations(
    aux_param_coords: Mapping[tuple[ModelScope, str, str, str], _PatternCoordinates],
) -> tuple[AuxiliaryParamObligation, ...]:
    obligations: list[AuxiliaryParamObligation] = []
    for (scope, pattern, suffix, tag), coords in sorted(aux_param_coords.items()):
        # An absent expert or layer is a separate coordinate group.
        experts_by_layer: dict[tuple[Slot[int], bool], set[int]] = defaultdict(set)
        for layer, expert in coords:
            experts_by_layer[layer, expert.present].update(expert.entries)
        layers_by_experts: dict[tuple[bool, tuple[int, ...]], list[int]] = defaultdict(list)
        for (layer, _), experts in experts_by_layer.items():
            layers_by_experts[layer.present, tuple(sorted(experts))].extend(layer.entries)
        groups = sorted((tuple(sorted(layers)), indices) for (_, indices), layers in layers_by_experts.items())
        for layers, expert_indices in groups:
            obligations.append(AuxiliaryParamObligation(scope, pattern, suffix, tag, layers, expert_indices))
    return tuple(obligations)


def _build_cache_quant_rule(
    layer_kv_explicit: Mapping[int, str],
    layer_kv_aux: Mapping[int, str],
    layer_idx_explicit: Mapping[int, str],
    top_kv: str,
    top_fa: str,
    top_idx: str,
    aux_buffers: set[str],
    *,
    draft_kv_explicit: Mapping[int, str] = MappingProxyType({}),
    draft_kv_aux: Mapping[int, str] = MappingProxyType({}),
    draft_idx_explicit: Mapping[int, str] = MappingProxyType({}),
) -> CacheQuantRule:
    merged_kv_layers = {**layer_kv_aux, **layer_kv_explicit}
    merged_draft_kv = {**(draft_kv_aux or {}), **(draft_kv_explicit or {})}
    merged_draft_idx = dict(draft_idx_explicit or {})
    kv_tag = _select_dominant_kv_tag(merged_kv_layers, top_kv, top_fa)
    index_tag = (
        top_idx
        if top_idx
        else (
            _majority_tag({tag: sum(value == tag for value in layer_idx_explicit.values())
                           for tag in set(layer_idx_explicit.values())})
            if layer_idx_explicit
            else ""
        )
    )
    kv_scale, idx_scale, kv_offset = _infer_cache_scale_dtypes(kv_tag, index_tag, aux_buffers)
    has_cache = bool(
        kv_tag or index_tag or merged_kv_layers or layer_idx_explicit
        or merged_draft_kv or merged_draft_idx
    )
    return CacheQuantRule(
        kv_tag=kv_tag,
        index_tag=index_tag,
        kv_scale_dtype=kv_scale,
        index_scale_dtype=idx_scale,
        kv_offset_dtype=kv_offset,
        layer_scoped_kv=tuple(sorted(merged_kv_layers.items())),
        layer_scoped_index=tuple(sorted(layer_idx_explicit.items())),
        provenance="checkpoint" if has_cache else "native",
        draft_layer_scoped_kv=tuple(sorted(merged_draft_kv.items())),
        draft_layer_scoped_index=tuple(sorted(merged_draft_idx.items())),
    )


_MODELSLIM_FUSED_WEIGHT_GROUPS: Mapping[str, str] = MappingProxyType({
    "q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj",
    "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj",
    "in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz",
    "in_proj_b": "in_proj_ba", "in_proj_a": "in_proj_ba",
})
_MODELSLIM_INT8_SHARD_TAGS = frozenset({"W8A8", "W8A8_DYNAMIC", "W8A8_MIX"})


def _validate_modelslim_fused_weights(groups: Mapping[str, set[str]]) -> None:
    """Reject incompatible INT8 shards before reducing per-layer tags to defaults."""
    for group, tags in sorted(groups.items()):
        normalized = {normalize_quant_tag_strict(tag) for tag in tags}
        if ((ModelSlimQuantTag.FLOAT in normalized and normalized & _MODELSLIM_INT8_SHARD_TAGS)
                or (ModelSlimQuantTag.W8A8_MIX in normalized and len(normalized) > 1)):
            raise ModelingError(
                f"heterogeneous_modelslim_fused_shard_quantization:{group}:{','.join(sorted(tags))}"
            )


def _reduce_modelslim_stream(
    items: Iterator[tuple[str, JsonValue]],
    *,
    checkpoint_id: str,
    descriptor_path: str = "",
    source_revision: str = "",
    native_float_dtype: str = "",
    hasher: Slot[_Digest] = EMPTY_SLOT,
) -> tuple[CheckpointQuantMap, frozenset[str]]:
    """Stream-reduce ModelSlim key/value pairs into ``(CheckpointQuantMap, non_weight_patterns)``."""
    meta_tags = {"model_quant_type": "", "kv": "", "fa": "", "idx": ""}
    aux_buffers: set[str] = set()
    layer_kv_explicit: dict[int, str] = {}
    layer_kv_aux: dict[int, str] = {}
    layer_idx_explicit: dict[int, str] = {}
    draft_kv_explicit: dict[int, str] = {}
    draft_kv_aux: dict[int, str] = {}
    draft_idx_explicit: dict[int, str] = {}
    pat_coords: dict[tuple[ModelScope, str], dict[str, set[tuple[Slot[int], Slot[int]]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    aux_param_coords: dict[tuple[ModelScope, str, str, str], _PatternCoordinates] = defaultdict(set)
    weight_bearing: set[tuple[ModelScope, str]] = set()
    non_weight_only: set[tuple[ModelScope, str]] = set()
    fused_weight_tags: dict[str, set[str]] = defaultdict(set)

    for raw_k, raw_v in items:
        key = str(raw_k)
        if not isinstance(raw_v, str) or not raw_v.strip():
            continue
        if key in _TOP_LEVEL_META_KEYS:
            val = raw_v.strip()
            if key == "model_quant_type":
                model_tag = ModelSlimQuantTag.decode(val)
                meta_tags["model_quant_type"] = model_tag.value
                if model_tag is ModelSlimQuantTag.W8A8C8:
                    meta_tags["kv"] = meta_tags["kv"] or "C8"
            elif key in {"kv_cache_type", "kv_quant_type"}:
                meta_tags["kv"] = _validate_known_tag(val)
            elif key == "fa_quant_type":
                meta_tags["fa"] = _validate_known_tag(val)
            elif key == "indexer_quant_type":
                meta_tags["idx"] = _validate_known_tag(val)
            continue

        raw_tag = raw_v.strip()
        decoded = ModelSlimQuantTag.decode(raw_tag)
        tag = decoded.value
        if decoded is ModelSlimQuantTag.W8A8C8:
            tag = ModelSlimQuantTag.W8A8.value
            meta_tags["kv"] = meta_tags["kv"] or "C8"
        module_key, suffix, had_weight = _split_tensor_suffix(key)
        scope = _infer_scope(key)
        if suffix and (
            scope == _ModelScope.TARGET.value
            or (suffix not in _KV_AUX_SUFFIXES and suffix not in _FA_AUX_SUFFIXES)
        ):
            aux_buffers.add(suffix)
        norm_pat, layer_id, expert_id = _extract_pattern_and_coords(module_key)

        if suffix in _KV_AUX_SUFFIXES or suffix in _FA_AUX_SUFFIXES:
            aux_param_coords[scope, norm_pat, suffix, raw_tag].add((layer_id, expert_id))
            if scope == _ModelScope.DRAFT.value:
                if layer_id.present:
                    draft_kv_aux[layer_id.value] = tag
                continue
            if scope != _ModelScope.TARGET.value:
                continue
            if layer_id.present:
                layer_kv_aux[layer_id.value] = tag
            else:
                meta_tags["kv"] = meta_tags["kv"] or tag
            continue
        if key.endswith(".indexer.quant_type"):
            if scope == _ModelScope.DRAFT.value:
                if layer_id.present:
                    draft_idx_explicit[layer_id.value] = tag
                continue
            if scope != _ModelScope.TARGET.value:
                continue
            if layer_id.present:
                layer_idx_explicit[layer_id.value] = tag
            else:
                meta_tags["idx"] = meta_tags["idx"] or tag
            continue
        if key.endswith(".self_attn.quant_type") or key.endswith(".attn.quant_type"):
            if scope == _ModelScope.DRAFT.value:
                if layer_id.present:
                    draft_kv_explicit[layer_id.value] = tag
                continue
            if scope != _ModelScope.TARGET.value:
                continue
            if layer_id.present:
                layer_kv_explicit[layer_id.value] = tag
            else:
                meta_tags["kv"] = meta_tags["kv"] or tag
            continue
        if suffix in _AUX_PARAM_SUFFIXES:
            aux_param_coords[scope, norm_pat, suffix, raw_tag].add((layer_id, expert_id))
            continue

        if layer_id.present and scope in {_ModelScope.TARGET, _ModelScope.DRAFT}:
            parent, _, operand = module_key.rpartition(".")
            group = _MODELSLIM_FUSED_WEIGHT_GROUPS.get(operand)
            if (expert_id.present or parent.endswith(".experts")) and operand in {
                "gate_proj", "up_proj", "gate_up_proj", "down_proj",
            }:
                group = "expert_projections"
            if group is not None:
                fused_weight_tags[f"{parent}.{group}"].add(tag)

        pat_key = (scope, norm_pat)
        pat_coords[pat_key][tag].add((layer_id, expert_id))
        (weight_bearing if had_weight else non_weight_only).add(pat_key)

    _validate_modelslim_fused_weights(fused_weight_tags)
    rules, exceptions = _compile_rules_and_exceptions(pat_coords)
    cache_rule = _build_cache_quant_rule(
        layer_kv_explicit, layer_kv_aux, layer_idx_explicit,
        meta_tags["kv"], meta_tags["fa"], meta_tags["idx"], aux_buffers,
        draft_kv_explicit=draft_kv_explicit,
        draft_kv_aux=draft_kv_aux,
        draft_idx_explicit=draft_idx_explicit,
    )
    provenance = CheckpointProvenance(
        checkpoint_id=_sanitize_checkpoint_id(checkpoint_id),
        source_format="modelslim_description",
        source_revision=source_revision,
        source_sha256=hasher.value.hexdigest() if hasher.present else "",
        descriptor_path=_sanitize_descriptor_path(descriptor_path),
        origin="verified_checkpoint_descriptor",
    )
    qmap = CheckpointQuantMap(
        provenance=provenance,
        schema_version=CHECKPOINT_QUANT_MAP_SCHEMA,
        native_float_dtype=native_float_dtype,
        model_quant_type=meta_tags["model_quant_type"],
        rules=rules,
        layer_exceptions=exceptions,
        auxiliary_buffers=tuple(sorted(aux_buffers)),
        cache_rule=cache_rule,
        auxiliary_obligations=_compile_auxiliary_obligations(aux_param_coords),
    )
    non_weight_pats = frozenset(pat for _, pat in (non_weight_only - weight_bearing))
    return qmap, non_weight_pats


def stream_modelslim_description_file(
    path: Path | str,
    *,
    checkpoint_id: str = "",
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    source_revision: str = "",
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> tuple[CheckpointQuantMap, frozenset[str]]:
    """Stream-parse an on-disk ModelSlim JSON file and return ``(qmap, non_weight_patterns)``."""
    target = Path(path)
    items, hasher = iter_json_object_items(
        target, chunk_size=chunk_size,
    )
    cid = checkpoint_id or f"local://{target.parent.name or target.stem}"
    return _reduce_modelslim_stream(
        items,
        checkpoint_id=cid,
        descriptor_path=target.name,
        source_revision=source_revision,
        native_float_dtype=_extract_native_float_dtype(base_config),
        hasher=Slot.of(hasher),
    )


def read_modelslim_description_file(
    path: Path | str,
    *,
    checkpoint_id: str = "",
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    source_revision: str = "",
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> CheckpointQuantMap:
    """Stream-parse an on-disk ModelSlim ``quant_model_description*.json`` file."""
    qmap, _ = stream_modelslim_description_file(
        path,
        checkpoint_id=checkpoint_id,
        base_config=base_config,
        source_revision=source_revision,
        chunk_size=chunk_size,
    )
    return qmap


def read_modelslim_description_mapping(
    desc_mapping: Mapping[str, JsonValue],
    *,
    checkpoint_id: str = "inline://modelslim",
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    source_revision: str = "",
) -> CheckpointQuantMap:
    """Parse a ModelSlim mapping, retaining auxiliary coordinates for INV-PLAN-IDENTITY."""
    desc_mapping = normalize_json_object(desc_mapping, path="quant_model_description_requires_mapping")
    expanded: list[tuple[str, JsonValue]] = []
    for k, v in desc_mapping.items():
        key = str(k)
        upper_key = key.upper().replace("-", "_")
        if isinstance(v, (list, tuple)) and upper_key in KNOWN_MODELSLIM_TAGS_UPPER:
            for pattern in v:
                expanded.append((str(pattern), key))
        else:
            expanded.append((key, v))
    qmap, _ = _reduce_modelslim_stream(
        iter(expanded),
        checkpoint_id=checkpoint_id,
        source_revision=source_revision,
        native_float_dtype=_extract_native_float_dtype(base_config),
    )
    return qmap


def _coordinate_slots(indices: tuple[int, ...]) -> tuple[Slot[int], ...]:
    return tuple(Slot.of(index) for index in indices) if indices else (EMPTY_SLOT,)


def checkpoint_obligation_ledger(
    qmap: CheckpointQuantMap, *, boundary: Slot[StepBoundary] = EMPTY_SLOT,
) -> SourceObligationLedger:
    """Expand source parameter coordinates at the supplied or checkpoint-only boundary."""
    weights: dict[tuple[ModelScope, str, Slot[int], Slot[int]], str] = {}
    rule_experts: dict[tuple[ModelScope, str, Slot[int]], set[Slot[int]]] = defaultdict(set)
    unscoped_presence = TensorPresenceDomain("target")
    for rule in qmap.rules:
        domain = rule.presence.value_or(unscoped_presence)
        for layer, expert in product(_coordinate_slots(domain.layer_indices), _coordinate_slots(domain.expert_indices)):
            weights.setdefault((domain.scope, rule.pattern, layer, expert), rule.raw_tag)
            rule_experts[domain.scope, rule.pattern, layer].add(expert)

    # Apply the checkpoint's highest-priority exception last at each coordinate.
    exceptions = sorted(qmap.layer_exceptions, key=LayerQuantException.specificity, reverse=True)
    for exc in reversed(exceptions):
        for layer in _coordinate_slots(exc.layer_indices):
            key = (exc.scope, exc.pattern, layer)
            experts: Iterable[Slot[int]] = (
                _coordinate_slots(exc.expert_indices) if exc.expert_indices else rule_experts.get(key, {EMPTY_SLOT})
            )
            for expert in experts:
                weights[exc.scope, exc.pattern, layer, expert] = exc.raw_tag

    entries = [
        SourceObligationEntry(scope, layer, expert, pattern, "weight", "weight", tag)
        for (scope, pattern, layer, expert), tag in weights.items()
    ]
    for aux in qmap.auxiliary_obligations:
        for layer, expert in product(_coordinate_slots(aux.layer_indices), _coordinate_slots(aux.expert_indices)):
            entries.append(SourceObligationEntry(
                aux.scope, layer, expert, aux.pattern, aux.suffix,
                "bias" if aux.suffix == "bias" else "scale", aux.raw_tag,
            ))
    return derive_source_obligation_ledger(
        qmap.checkpoint_id, boundary.value_or(StepBoundary("checkpoint", 0, 0, 0, "model")), entries,
    )


def _optional_record(value: JsonValue) -> JsonObject:
    return {} if is_wire_null(value) else wire_mapping(value, "checkpoint_expected_object")


def _has_quant_config(config: Mapping[str, JsonValue]) -> bool:
    root = _CheckpointFields(config)
    return bool(root.section("quantization_config") or _CheckpointFields(root.section("text_config")).section("quantization_config"))


def _hf_ignored_modules(qcfg: Mapping[str, JsonValue]) -> tuple[str, ...]:
    out: list[str] = []
    for field in ("ignored_layers", "modules_to_not_convert", "ignore", "exclude"):
        vals = qcfg.get(field)
        if isinstance(vals, (list, tuple)):
            for item in vals:
                text = str(item).strip()
                if text:
                    out.append(text)
    return tuple(dict.fromkeys(out, True))


def _hf_block_tuple(raw_block: JsonValue, default: tuple[int, int]) -> tuple[int, int]:
    if isinstance(raw_block, (list, tuple)) and len(raw_block) == 2:
        b0, b1 = wire_integer(raw_block[0], "catalog_numeric_value_invalid"), wire_integer(raw_block[1], "catalog_numeric_value_invalid")
        if b0 >= 1 and b1 >= 1:
            return (b0, b1)
    return default


def _hf_scale_dtype(raw_scale: JsonValue, default: str) -> str:
    if is_wire_null(raw_scale):
        return default
    text = str(raw_scale or "").strip().lower()
    if text.startswith("torch."):
        text = text[len("torch."):]
    if not text:
        return default
    if "e8m0" in text:
        return "fp8_e8m0"
    return _NATIVE_FLOAT_ALIASES[text].value if text in _NATIVE_FLOAT_ALIASES else text


def _build_hf_mxfp8_rules(
    qcfg: Mapping[str, JsonValue],
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    fields = _CheckpointFields(qcfg)
    block = _hf_block_tuple(fields.value("weight_block_size"), (1, MXFP_GROUP_SIZE))
    scale = _hf_scale_dtype(fields.value("scale_fmt"), "fp8_e8m0")
    rules = (
        TensorQuantRule(
            pattern="*",
            raw_tag="W8A8_MXFP8",
            weight_dtype="fp8_e4m3",
            activation_dtype="fp8_e4m3",
            scale_dtype=scale,
            group_size=block,
            symmetric=Slot.of(True),
        ),
    )
    return "MXFP8", rules, CacheQuantRule()


def _build_hf_mxfp4_rules(
    qcfg: Mapping[str, JsonValue],
    native: str,
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    fields = _CheckpointFields(qcfg)
    block = _hf_block_tuple(fields.value("weight_block_size"), (1, MXFP_GROUP_SIZE))
    scale = _hf_scale_dtype(fields.value("scale_fmt"), "fp8_e8m0")
    act_raw = fields.text("activation_dtype", "", "act_dtype").lower()
    if _FormatAlias.FP8 in act_raw:
        act_dtype = "fp8_e4m3"
    elif _FormatAlias.FP4 in act_raw:
        act_dtype = "fp4_e2m1"
    else:
        act_dtype = _hf_scale_dtype(act_raw, "") or _require_native_float_dtype(native)
    rules = (
        TensorQuantRule(
            pattern="*",
            raw_tag="W4A8_MXFP",
            weight_dtype="mxfp4",
            activation_dtype=act_dtype,
            scale_dtype=scale,
            group_size=block,
            symmetric=Slot.of(True),
        ),
    )
    return "MXFP4", rules, CacheQuantRule()


def _build_hf_mxfp8_mxfp4_rules(
    qcfg: Mapping[str, JsonValue],
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    raw_block: JsonValue = JsonNull.NULL
    if "weight_block_size" in qcfg:
        raw_block = qcfg["weight_block_size"]
    raw_scale: JsonValue = JsonNull.NULL
    if "scale_fmt" in qcfg:
        raw_scale = qcfg["scale_fmt"]
    block = _hf_block_tuple(raw_block, (1, MXFP_GROUP_SIZE))
    scale = _hf_scale_dtype(raw_scale, "fp8_e8m0")
    rules = (
        TensorQuantRule(
            pattern="*.experts.*",
            raw_tag="W4A8_MXFP",
            weight_dtype="mxfp4",
            activation_dtype="fp8_e4m3",
            scale_dtype=scale,
            group_size=block,
            symmetric=Slot.of(True),
        ),
        TensorQuantRule(
            pattern="*",
            raw_tag="W8A8_MXFP8",
            weight_dtype="fp8_e4m3",
            activation_dtype="fp8_e4m3",
            scale_dtype=scale,
            group_size=block,
            symmetric=Slot.of(True),
        ),
    )
    raw_kv: JsonValue = JsonNull.NULL
    if "kv_cache_dtype" in qcfg:
        raw_kv = qcfg["kv_cache_dtype"]
    kv_norm = "" if raw_kv is None or raw_kv is JsonNull.NULL else _normalize_hf_dtype_token(raw_kv)
    cache_rule = CacheQuantRule()
    if kv_norm and kv_norm not in _NATIVE_FLOAT_ALIASES and kv_norm not in {_FormatAlias.AUTO, _FormatAlias.NONE}:
        if kv_norm in _HF_FP8_FORMATS or kv_norm in {_FormatAlias.FP8, _FormatAlias.FP8_E4M3_FN, _FormatAlias.FP8_DYNAMIC}:
            cache_rule = CacheQuantRule(kv_tag="FP8_DYNAMIC", kv_scale_dtype="fp8_e8m0", provenance="checkpoint")
        elif kv_norm in {DTypeCode.INT8, _FormatAlias.C8, _FormatAlias.W8A8C8}:
            cache_rule = CacheQuantRule(kv_tag="C8", kv_scale_dtype="fp32", provenance="checkpoint")
        else:
            raise ModelingError(f"unknown_checkpoint_quant_tag:kv_cache_dtype:{raw_kv}")
    return "W8A8_MXFP8+W4A8_MXFP", rules, cache_rule


_HF_EXPERT_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "fp4": "mxfp4",
    "mxfp4": "mxfp4",
    "fp4_e2m1": "mxfp4",
    "fp8": "fp8_e4m3",
    "e4m3": "fp8_e4m3",
    "e4m3fn": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "float8_e4m3": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3",
    "e5m2": "fp8_e5m2",
    "fp8_e5m2": "fp8_e5m2",
    "float8_e5m2": "fp8_e5m2",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
})


def _normalize_hf_dtype_token(raw: JsonValue) -> str:
    text = str(raw or "").strip().lower().replace("-", "_")
    if text.startswith("torch."):
        text = text[len("torch."):]
    return text


def _build_hf_fp8_rules(
    qcfg: Mapping[str, JsonValue],
    base_config: Mapping[str, JsonValue],
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    fields = _CheckpointFields(qcfg)
    fmt = _normalize_hf_dtype_token(fields.text("fmt", "e4m3"))
    if fmt not in _HF_FP8_FORMATS:
        raise ModelingError(f"unknown_checkpoint_quant_tag:fp8:{fmt}")
    weight_dtype = _HF_FP8_FORMATS[fmt].value
    block = _hf_block_tuple(
        fields.value("weight_block_size"), (FP8_DEFAULT_BLOCK_SIZE, FP8_DEFAULT_BLOCK_SIZE),
    )
    scale = _hf_scale_dtype(fields.value("scale_fmt"), "fp32")
    expert_raw = _normalize_hf_dtype_token(
        fields.text("expert_dtype") or _CheckpointFields(base_config).text("expert_dtype")
        or ""
    )
    rules: list[TensorQuantRule] = []
    model_qtype = "FP8_DYNAMIC"
    if expert_raw:
        expert_canon = _HF_EXPERT_DTYPE_ALIASES.get(expert_raw)
        if expert_canon is None:
            raise ModelingError(f"unknown_checkpoint_quant_tag:expert_dtype:{expert_raw}")
        if expert_canon == DTypeCode.MXFP4:
            model_qtype = "FP8_DYNAMIC+MXFP4_EXPERTS"
            rules.append(
                TensorQuantRule(
                    pattern="*.experts.*",
                    raw_tag="W4A8_MXFP",
                    weight_dtype="mxfp4",
                    activation_dtype=weight_dtype,
                    scale_dtype="fp8_e8m0",
                    group_size=(1, MXFP_GROUP_SIZE),
                    symmetric=Slot.of(True),
                )
            )
        elif expert_canon in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}:
            model_qtype = f"FP8_DYNAMIC+{expert_canon.upper()}_EXPERTS"
            rules.append(
                TensorQuantRule(
                    pattern="*.experts.*",
                    raw_tag=expert_canon.upper(),
                    weight_dtype=expert_canon,
                    activation_dtype=expert_canon,
                    scale_dtype="none",
                )
            )
        elif expert_canon != weight_dtype:
            model_qtype = f"FP8_DYNAMIC+{expert_canon.upper()}_EXPERTS"
            rules.append(
                TensorQuantRule(
                    pattern="*.experts.*",
                    raw_tag=expert_canon.upper(),
                    weight_dtype=expert_canon,
                    activation_dtype=expert_canon,
                    scale_dtype=scale,
                    group_size=block,
                    symmetric=Slot.of(True),
                )
            )
    rules.append(
        TensorQuantRule(
            pattern="*",
            raw_tag="FP8_DYNAMIC",
            weight_dtype=weight_dtype,
            activation_dtype=weight_dtype,
            scale_dtype=scale,
            group_size=block,
            symmetric=Slot.of(True),
        )
    )
    return model_qtype, tuple(rules), CacheQuantRule()


def _normalize_compressed_tensors_targets(raw_targets: JsonValue) -> tuple[str, ...]:
    if not isinstance(raw_targets, (list, tuple)) or not raw_targets:
        return ("*",)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_targets:
        text = str(item or "").strip()
        if not text:
            continue
        if text.lower() in {"linear", "*"}:
            pat = "*"
        elif text.endswith(".weight"):
            pat = text[:-len(".weight")]
        else:
            pat = text
        if pat not in seen:
            seen.add(pat)
            out.append(pat)
    return tuple(out) if out else ("*",)


def _build_compressed_tensors_group_rules(
    group: Mapping[str, JsonValue],
    *,
    default_fmt: str,
    native: str,
) -> list[TensorQuantRule]:
    fields = _CheckpointFields(group)
    g_fmt = fields.text("format", default_fmt).lower()
    weights = _CheckpointFields(fields.section("weights"))
    acts = _CheckpointFields(fields.section("input_activations"))
    w_bits = weights.integer("num_bits", INT4_BITS if "4" in g_fmt else INT8_BITS)
    w_type = _NumberKind(weights.text("type", _NumberKind.FLOAT if "fp" in g_fmt else _NumberKind.INTEGER).lower())
    gsize = max(1, weights.integer("group_size", MXFP_GROUP_SIZE if "mxfp" in g_fmt else AWQ_DEFAULT_GROUP_SIZE))
    sym = weights.flag("symmetric", True)
    a_bits = acts.integer("num_bits", INT8_BITS)
    a_type = _NumberKind(acts.text("type", _NumberKind.FLOAT).lower())
    int8_acts = a_type is _NumberKind.INTEGER and "num_bits" in acts.data and a_bits == INT8_BITS

    if DTypeCode.MXFP4 in g_fmt or (w_type is _NumberKind.FLOAT and w_bits == INT4_BITS):
        a_dtype = (
            "fp8_e4m3" if acts.data and a_bits == INT8_BITS
            else _require_native_float_dtype(native)
        )
        raw_tag, w_dtype, scale, grp = "W4A8_MXFP", "mxfp4", "fp8_e8m0", (1, gsize)
    elif w_type is _NumberKind.FLOAT and w_bits == INT8_BITS:
        is_fp8_act = not weights.data or (bool(acts.data) and a_type is _NumberKind.FLOAT and a_bits == INT8_BITS)
        raw_tag = "FP8_DYNAMIC" if is_fp8_act else "FP8"
        w_dtype = "fp8_e4m3"
        a_dtype = "fp8_e4m3" if is_fp8_act else _require_native_float_dtype(native)
        scale = "fp8_e8m0" if "mxfp" in g_fmt else "fp32"
        grp = (1, gsize)
    elif w_type is _NumberKind.INTEGER and w_bits == INT4_BITS:
        is_w4a8 = int8_acts
        raw_tag = "W4A8_COMPRESSED" if is_w4a8 else "W4A16_COMPRESSED"
        w_dtype = "int4"
        a_dtype = "int8" if is_w4a8 else _require_native_float_dtype(native)
        scale = _hf_scale_dtype(weights.value("scale_dtype"), "") or _require_native_float_dtype(native)
        grp = (1, gsize)
    elif w_type is _NumberKind.INTEGER and w_bits == INT8_BITS:
        is_w8a8 = int8_acts
        if is_w8a8:
            raw_tag, w_dtype, a_dtype, scale, grp = "W8A8_DYNAMIC", "int8", "int8", "fp32", (1, 1)
        else:
            raw_tag = "W8A16_GPTQ"
            w_dtype = "int8"
            a_dtype = _require_native_float_dtype(native)
            scale = _hf_scale_dtype(weights.value("scale_dtype"), a_dtype)
            grp = (1, gsize)
    else:
        raise ModelingError(f"unknown_checkpoint_quant_tag:compressed-tensors:{w_type}:{w_bits}")

    return [
        TensorQuantRule(
            pattern=pat,
            raw_tag=raw_tag,
            weight_dtype=w_dtype,
            activation_dtype=a_dtype,
            scale_dtype=scale,
            group_size=grp,
            symmetric=Slot.of(sym),
        )
        for pat in _normalize_compressed_tensors_targets(fields.value("targets"))
    ]


def _build_hf_compressed_tensors_rules(
    qcfg: Mapping[str, JsonValue],
    native: str,
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    fields = _CheckpointFields(qcfg)
    fmt = fields.text("format").lower()
    groups = fields.section("config_groups")
    group_values = [wire_mapping(group, "invalid_compressed_tensors_group") for group in groups.values()] or [{}]
    all_rules: list[TensorQuantRule] = []
    for group in group_values:
        all_rules.extend(
            _build_compressed_tensors_group_rules(group, default_fmt=fmt, native=native)
        )
    def rule_order(rule: TensorQuantRule) -> tuple[bool, str, str, str, str, str, tuple[int, ...], bool]:
        return (rule.pattern == "*", rule.pattern, rule.raw_tag, rule.weight_dtype,
                rule.activation_dtype, rule.scale_dtype, rule.group_size, rule.symmetric.value_or(False))

    ordered_rules = tuple(dict.fromkeys(sorted(all_rules, key=rule_order), True))
    default_rule = next((r for r in ordered_rules if r.pattern == "*"), ordered_rules[0])
    mtype = default_rule.raw_tag

    kv_scheme = _CheckpointFields(fields.section("kv_cache_scheme"))
    cache_rule = CacheQuantRule()
    if kv_scheme.data:
        kv_type = _NumberKind(kv_scheme.text("type", _NumberKind.INTEGER).lower())
        kv_bits = kv_scheme.integer("num_bits", INT8_BITS)
        kv_tag = "FP8_DYNAMIC" if kv_type is _NumberKind.FLOAT and kv_bits == INT8_BITS else "C8"
        cache_rule = CacheQuantRule(kv_tag=kv_tag, kv_scale_dtype="fp32", provenance="checkpoint")
    return mtype, ordered_rules, cache_rule


def _build_hf_awq_or_gptq_rules(
    method: _HfMethod, qcfg: Mapping[str, JsonValue], native: str,
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    default_bits = AWQ_DEFAULT_BITS if method is _HfMethod.AWQ else GPTQ_DEFAULT_BITS
    default_group = AWQ_DEFAULT_GROUP_SIZE if method is _HfMethod.AWQ else GPTQ_DEFAULT_GROUP_SIZE
    fields = _CheckpointFields(qcfg)
    bits = fields.integer("bits", default_bits, "w_bit")
    gsize = fields.integer("group_size", default_group, "q_group_size")
    if bits not in {INT4_BITS, INT8_BITS}:
        raise ModelingError(f"unknown_checkpoint_quant_tag:{method}:bits={bits}")
    w_dtype = "int4" if bits == INT4_BITS else "int8"
    a_dtype = _require_native_float_dtype(native)
    sym = not fields.flag("zero_point", True) if method is _HfMethod.AWQ else fields.flag("sym", True)
    raw_tag = f"W{bits}A16_{method.upper()}"
    rule = TensorQuantRule(
        pattern="*",
        raw_tag=raw_tag,
        weight_dtype=w_dtype,
        activation_dtype=a_dtype,
        scale_dtype=a_dtype,
        group_size=(1, max(1, gsize)),
        symmetric=Slot.of(sym),
    )
    return raw_tag, (rule,), CacheQuantRule()


def _build_hf_quark_rules(
    qcfg: Mapping[str, JsonValue], native: str,
) -> tuple[str, tuple[TensorQuantRule, ...], CacheQuantRule]:
    gcfg = _CheckpointFields(_CheckpointFields(qcfg).section("global_quant_config"))
    w_cfg = _CheckpointFields(gcfg.section("weight"))
    a_cfg = _CheckpointFields(gcfg.section("input_tensors"))
    w_raw = w_cfg.text("dtype", "fp8_e4m3").lower()
    a_raw = a_cfg.text("dtype", w_raw).lower()
    gsize = w_cfg.integer("group_size", MXFP_GROUP_SIZE if _FormatAlias.FP4 in w_raw or "mx" in w_raw else FP8_DEFAULT_BLOCK_SIZE)
    sym = w_cfg.flag("symmetric", True)

    if _FormatAlias.FP4 in w_raw:
        w_dtype, scale, tag = "mxfp4", "fp8_e8m0", "QUARK_MXFP4"
        a_dtype = (
            "fp8_e4m3" if _FormatAlias.FP8 in a_raw
            else _hf_scale_dtype(a_cfg.value("dtype"), "") or _require_native_float_dtype(native)
        )
    elif _FormatAlias.FP8 in w_raw:
        raw_scale = w_cfg.value("scale_type", "scale_dtype")
        scale = _hf_scale_dtype(raw_scale, "fp8_e8m0" if ("mx" in w_raw or gsize == MXFP_GROUP_SIZE) else "fp32")
        w_dtype, a_dtype, tag = "fp8_e4m3", "fp8_e4m3", "QUARK_FP8"
    elif DTypeCode.INT8 in w_raw:
        w_dtype, a_dtype, scale, tag = "int8", "int8", "fp32", "QUARK_INT8"
    else:
        raise ModelingError(f"unknown_checkpoint_quant_tag:quark:{w_raw}")

    rule = TensorQuantRule(
        pattern="*", raw_tag=tag, weight_dtype=w_dtype, activation_dtype=a_dtype,
        scale_dtype=scale, group_size=(1, max(1, gsize)), symmetric=Slot.of(sym),
    )
    kv_raw = _CheckpointFields(qcfg).text("kv_cache_dtype").lower()
    cache_rule = CacheQuantRule()
    if kv_raw and kv_raw not in {DTypeCode.BF16, DTypeCode.FP16, _FormatAlias.AUTO, _FormatAlias.NONE}:
        kv_tag = "FP8_DYNAMIC" if _FormatAlias.FP8 in kv_raw else "C8"
        cache_rule = CacheQuantRule(kv_tag=kv_tag, kv_scale_dtype="fp32", provenance="checkpoint")
    return tag, (rule,), cache_rule


def read_hf_quantization_config(
    config_or_qcfg: Mapping[str, JsonValue],
    *,
    checkpoint_id: str,
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    source_revision: str = "",
    source_sha256: str = "",
    descriptor_path: str = "config.json",
) -> CheckpointQuantMap:
    """Parse HF ``config.json`` / ``quantization_config`` into ``CheckpointQuantMap``."""
    root = _CheckpointFields(config_or_qcfg)
    top_quant = root.section("quantization_config")
    nested_quant = _CheckpointFields(root.section("text_config")).section("quantization_config")
    raw_q: Mapping[str, JsonValue]
    if top_quant or nested_quant or "quantization_config" in config_or_qcfg:
        cfg_root, raw_q = config_or_qcfg, top_quant or nested_quant
    elif "quant_method" not in config_or_qcfg and any(
        key in config_or_qcfg for key in (
            "torch_dtype", "dtype", "model_type", "architectures", "hidden_size",
            "text_config", "num_hidden_layers", "vocab_size",
        )
    ):
        cfg_root, raw_q = config_or_qcfg, {}
    else:
        cfg_root, raw_q = base_config, config_or_qcfg
    native = _extract_native_float_dtype(cfg_root)

    if not raw_q:
        provenance = CheckpointProvenance(
            checkpoint_id=_sanitize_checkpoint_id(checkpoint_id),
            source_format="unquantized_native",
            source_revision=source_revision,
            source_sha256=source_sha256,
            descriptor_path=_sanitize_descriptor_path(descriptor_path),
            origin="unquantized_native",
        )
        return CheckpointQuantMap(
            provenance=provenance,
            native_float_dtype=native,
            model_quant_type="FLOAT",
            rules=(
                TensorQuantRule(
                    pattern="*", raw_tag="FLOAT",
                    weight_dtype=native, activation_dtype=native,
                ),
            ),
        )

    effective_qcfg = dict(raw_q)
    if "expert_dtype" not in effective_qcfg:
        config = _CheckpointFields(cfg_root)
        outer_expert = config.text("expert_dtype") or _CheckpointFields(config.section("text_config")).text("expert_dtype")
        if outer_expert:
            effective_qcfg["expert_dtype"] = outer_expert

    fields = _CheckpointFields(effective_qcfg)
    method = _HfMethod.decode(fields.text("quant_method"))
    if method is _HfMethod.MXFP8:
        mtype, rules, cache_rule = _build_hf_mxfp8_rules(effective_qcfg)
    elif method is _HfMethod.MXFP4:
        mtype, rules, cache_rule = _build_hf_mxfp4_rules(effective_qcfg, native)
    elif method in (_HfMethod.FP8, _HfMethod.DEEPSEEK_FP8):
        mtype, rules, cache_rule = _build_hf_fp8_rules(effective_qcfg, cfg_root)
    elif method is _HfMethod.QUAROT:
        mtype, rules, cache_rule = _build_hf_mxfp8_mxfp4_rules(effective_qcfg)
    elif method is _HfMethod.COMPRESSED_TENSORS:
        mtype, rules, cache_rule = _build_hf_compressed_tensors_rules(effective_qcfg, native)
    elif method in (_HfMethod.AWQ, _HfMethod.GPTQ):
        mtype, rules, cache_rule = _build_hf_awq_or_gptq_rules(method, effective_qcfg, native)
    elif method is _HfMethod.QUARK:
        mtype, rules, cache_rule = _build_hf_quark_rules(effective_qcfg, native)
    else:
        ascend_meta_keys = {
            "quant_method", "version", "format", "config_groups",
            "ignore", "modules_to_not_convert", "optional", "group_size", "expert_dtype",
        }
        inline_items = [
            (str(k), v)
            for k, v in effective_qcfg.items()
            if isinstance(v, str) and v.strip() and str(k) not in ascend_meta_keys
        ]
        if any(k not in _TOP_LEVEL_META_KEYS for k, _ in inline_items):
            qmap, _ = _reduce_modelslim_stream(
                iter(inline_items),
                checkpoint_id=checkpoint_id,
                descriptor_path=descriptor_path,
                source_revision=source_revision,
                native_float_dtype=native,
            )
            ignored_inline = _hf_ignored_modules(effective_qcfg)
            return replace(qmap, ignored_modules=ignored_inline) if ignored_inline else qmap
        mtype = fields.text("model_quant_type").upper()
        if not mtype:
            raise ModelingError("checkpoint_quantization_unresolved:ascend_recipe_required")
        _validate_known_tag(mtype)
        spec = TAG_SPEC_TABLE[normalize_quant_tag_strict(mtype)]
        w_dt = spec.weight_format if spec.is_quantized else native
        a_dt = spec.activation_format if spec.is_quantized else native
        s_dt = spec.scale_format if spec.is_quantized else ""
        rules = (
            TensorQuantRule(
                pattern="*",
                raw_tag=mtype,
                weight_dtype=w_dt,
                activation_dtype=a_dt,
                scale_dtype=s_dt,
                group_size=spec.weight_block,
            ),
        )
        cache_rule = _build_cache_quant_rule(
            {}, {}, {}, fields.text("kv_cache_type", "C8" if mtype == ModelSlimQuantTag.W8A8C8 else ""),
            fields.text("fa_quant_type"), fields.text("indexer_quant_type"), set(),
        )

    ignored = _hf_ignored_modules(effective_qcfg)
    sha = source_sha256 or hashlib.sha256(
        json.dumps(plain_json_object(effective_qcfg), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    provenance = CheckpointProvenance(
        checkpoint_id=_sanitize_checkpoint_id(checkpoint_id),
        source_format="hf_quantization_config",
        source_revision=source_revision,
        source_sha256=sha,
        descriptor_path=_sanitize_descriptor_path(descriptor_path),
        origin="hf_config_quantization",
    )
    return CheckpointQuantMap.from_mapping(
        effective_qcfg,
        provenance=provenance,
        native_float_dtype=native,
        model_quant_type=mtype,
        rules=rules,
        ignored_modules=ignored,
        cache_rule=cache_rule,
    )


MIN_PREFIX_CHARS = 8
MIN_PREFIX_USES = 2


def _extract_common_prefixes(patterns: Sequence[str]) -> list[str]:
    counts: dict[str, int] = defaultdict(int)
    for pat in patterns:
        dot = pat.rfind(".")
        if dot >= MIN_PREFIX_CHARS:
            counts[pat[: dot + 1]] += 1
    # Prefer longest prefixes that occur multiple times.
    candidates = [
        pref for pref, cnt in counts.items() if cnt >= MIN_PREFIX_USES
    ]
    return [prefix for _, prefix in sorted((-len(prefix), prefix) for prefix in candidates)]


def _compress_pattern(pat: str, prefixes: Sequence[str]) -> str:
    for idx, pref in enumerate(prefixes):
        if pat.startswith(pref):
            return f"^{idx}/{pat[len(pref):]}"
    return pat


def _expand_pattern(encoded: str, prefixes: Sequence[str]) -> str:
    if encoded.startswith("^"):
        idx_str, _, rest = encoded[1:].partition("/")
        return prefixes[int(idx_str)] + rest
    return encoded


def serialize_curated_entry(
    qmap: CheckpointQuantMap,
    *,
    non_weight_patterns: frozenset[str] = frozenset(),
) -> dict[str, JsonValue]:
    """Serialize one ``CheckpointQuantMap`` into compact lossless JSON record form."""
    entry: dict[str, JsonValue] = {
        "source_format": qmap.source_format,
        "origin": qmap.provenance.origin,
        "source_sha256": qmap.provenance.source_sha256,
        "descriptor_path": qmap.provenance.descriptor_path,
        "native_float_dtype": qmap.native_float_dtype,
        "model_quant_type": qmap.model_quant_type,
    }
    if qmap.provenance.source_revision:
        entry["source_revision"] = qmap.provenance.source_revision
    if qmap.auxiliary_buffers:
        entry["auxiliary_buffers"] = [*qmap.auxiliary_buffers]
    if qmap.auxiliary_obligations:
        entry["auxiliary_obligations"] = [item.to_dict() for item in qmap.auxiliary_obligations]
    if qmap.source_format == CheckpointSource.HUGGING_FACE.value:
        entry["hf_quant_config"] = _unfreeze_json_value(qmap.hf_quant_config)
        cr = qmap.cache_rule
        if (
            cr.scope != _ModelScope.TARGET.value
            or cr.draft_layer_scoped_kv
            or cr.draft_layer_scoped_index
            or cr.layer_scoped_kv
            or cr.layer_scoped_index
        ):
            entry["cache_rule"] = _serialize_curated_cache_rule(cr)
        return entry

    all_pats = [r.pattern for r in qmap.rules] + [e.pattern for e in qmap.layer_exceptions]
    prefixes = _extract_common_prefixes(all_pats)
    if prefixes:
        entry["prefixes"] = [*prefixes]

    grouped: dict[tuple[str, str, str, str], tuple[list[JsonValue], list[JsonValue], list[str], list[str]]] = {}
    for rule in qmap.rules:
        scope = rule.presence.value.scope if rule.presence.present else "target"
        layers = encode_int_ranges(rule.presence.value.layer_indices) if rule.presence.present else []
        experts = encode_int_ranges(rule.presence.value.expert_indices) if rule.presence.present else []
        gkey = (rule.raw_tag, scope, json.dumps(layers, separators=(",", ":")), json.dumps(experts, separators=(",", ":")))
        bucket = grouped.setdefault(gkey, (layers, experts, [], []))
        enc_pat = _compress_pattern(rule.pattern, prefixes)
        if rule.pattern in non_weight_patterns:
            bucket[3].append(enc_pat)
        else:
            bucket[2].append(enc_pat)

    rule_groups: list[JsonValue] = []
    for (raw_tag, group_scope, _, _), (layers, experts, w_pats, nw_pats) in sorted(grouped.items()):
        row: list[JsonValue] = [raw_tag, group_scope, layers, experts, [*sorted(w_pats)]]
        if nw_pats:
            row.append([*sorted(nw_pats)])
        rule_groups.append(row)
    entry["rule_groups"] = rule_groups

    if qmap.layer_exceptions:
        exc_list: list[JsonValue] = []
        for exc in qmap.layer_exceptions:
            row = [
                _compress_pattern(exc.pattern, prefixes),
                exc.scope,
                encode_int_ranges(exc.layer_indices),
                exc.raw_tag,
            ]
            if exc.expert_indices:
                row.append(encode_int_ranges(exc.expert_indices))
            exc_list.append(row)
        entry["layer_exceptions"] = exc_list

    cr = qmap.cache_rule
    if (
        cr.provenance != _CacheProvenance.NATIVE.value or cr.kv_tag or cr.index_tag
        or cr.layer_scoped_kv or cr.layer_scoped_index
        or cr.draft_layer_scoped_kv or cr.draft_layer_scoped_index
        or cr.scope != _ModelScope.TARGET.value
    ):
        entry["cache_rule"] = _serialize_curated_cache_rule(cr)
    return entry


def _serialize_curated_cache_rule(cr: CacheQuantRule) -> dict[str, JsonValue]:
    cache_obj: dict[str, JsonValue] = {"provenance": cr.provenance}
    if cr.scope != _ModelScope.TARGET.value:
        cache_obj["scope"] = cr.scope
    if cr.kv_tag:
        cache_obj["kv_tag"] = cr.kv_tag
    if cr.index_tag:
        cache_obj["index_tag"] = cr.index_tag
    if cr.kv_scale_dtype:
        cache_obj["kv_scale_dtype"] = cr.kv_scale_dtype
    if cr.index_scale_dtype:
        cache_obj["index_scale_dtype"] = cr.index_scale_dtype
    if cr.kv_offset_dtype:
        cache_obj["kv_offset_dtype"] = cr.kv_offset_dtype
    if cr.layer_scoped_kv:
        cache_obj["layer_scoped_kv"] = _encode_layer_tag_map(cr.layer_scoped_kv)
    if cr.layer_scoped_index:
        cache_obj["layer_scoped_index"] = _encode_layer_tag_map(cr.layer_scoped_index)
    if cr.draft_layer_scoped_kv:
        cache_obj["draft_layer_scoped_kv"] = _encode_layer_tag_map(cr.draft_layer_scoped_kv)
    if cr.draft_layer_scoped_index:
        cache_obj["draft_layer_scoped_index"] = _encode_layer_tag_map(cr.draft_layer_scoped_index)
    return cache_obj


def _deserialize_curated_cache_rule(raw_cache: Mapping[str, JsonValue]) -> CacheQuantRule:
    fields = _CheckpointFields(raw_cache)
    return CacheQuantRule(
        kv_tag=fields.text("kv_tag"),
        index_tag=fields.text("index_tag"),
        kv_scale_dtype=fields.text("kv_scale_dtype"),
        index_scale_dtype=fields.text("index_scale_dtype"),
        kv_offset_dtype=fields.text("kv_offset_dtype"),
        layer_scoped_kv=_decode_layer_tag_map(fields.section("layer_scoped_kv")),
        layer_scoped_index=_decode_layer_tag_map(fields.section("layer_scoped_index")),
        provenance=_CACHE_PROVENANCES[fields.text("provenance", "native")],
        scope=_CACHE_SCOPES[fields.text("scope", _ModelScope.TARGET)],
        draft_layer_scoped_kv=_decode_layer_tag_map(fields.section("draft_layer_scoped_kv")),
        draft_layer_scoped_index=_decode_layer_tag_map(fields.section("draft_layer_scoped_index")),
    )


def _encode_layer_tag_map(items: Sequence[tuple[int, str]]) -> JsonObject:
    grouped: dict[str, list[int]] = defaultdict(list)
    for lid, tag in items:
        grouped[tag].append(lid)
    return {tag: encode_int_ranges(lids) for tag, lids in sorted(grouped.items())}


def _decode_layer_tag_map(raw: Mapping[str, JsonValue]) -> tuple[tuple[int, str], ...]:
    pairs: list[tuple[int, str]] = []
    for tag, encoded in raw.items():
        for lid in decode_int_ranges(wire_array(encoded, "curated_int_ranges_invalid")):
            pairs.append((lid, str(tag)))
    return tuple(sorted(pairs))


def _unfreeze_json_value(value: FrozenJsonValue) -> JsonValue:
    if isinstance(value, FrozenJsonMapping):
        return {key: _unfreeze_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {item[0]: _unfreeze_json_value(item[1]) for item in value
                    if isinstance(item, tuple) and isinstance(item[0], str)}
        return [_unfreeze_json_value(item) for item in value]
    return value


_CHECKPOINT_FORMAT_ROWS: tuple[CheckpointFormat, ...] = (
    "modelslim_description", "hf_quantization_config", "unquantized_native", "explicit_synthetic_preset",
)
_ORIGIN_ROWS: tuple[CheckpointOrigin, ...] = (
    "verified_checkpoint_descriptor", "hf_config_quantization", "unquantized_native",
    "explicit_synthetic_preset", "stack_default_quant_projection",
)
_CACHE_PROVENANCE_ROWS: tuple[CacheQuantProvenance, ...] = (
    "checkpoint", "cli_override", "stack_default", "native",
)
_CACHE_SCOPE_ROWS: tuple[CacheQuantScope, ...] = ("target", "draft")
_MODEL_SCOPE_ROWS: tuple[ModelScope, ...] = ("target", "draft", "vision", "projector")
_CHECKPOINT_FORMATS: Mapping[str, CheckpointFormat] = MappingProxyType({value: value for value in _CHECKPOINT_FORMAT_ROWS})
_ORIGINS: Mapping[str, CheckpointOrigin] = MappingProxyType({value: value for value in _ORIGIN_ROWS})
_CACHE_PROVENANCES: Mapping[str, CacheQuantProvenance] = MappingProxyType({value: value for value in _CACHE_PROVENANCE_ROWS})
_CACHE_SCOPES: Mapping[str, CacheQuantScope] = MappingProxyType({value: value for value in _CACHE_SCOPE_ROWS})
_MODEL_SCOPES: Mapping[str, ModelScope] = MappingProxyType({value: value for value in _MODEL_SCOPE_ROWS})


def _rule_scope_and_pattern(rule: TensorQuantRule) -> tuple[str, str]:
    return rule.presence.value.scope if rule.presence.present else "target", rule.pattern


def deserialize_curated_entry(
    checkpoint_id: str, entry: Mapping[str, JsonValue],
) -> tuple[CheckpointQuantMap, frozenset[str]]:
    """Reconstruct an exact ``CheckpointQuantMap`` from one curated JSON entry."""
    fields = _CheckpointFields(entry)
    source_format = _CHECKPOINT_FORMATS[str(entry["source_format"])]
    auxiliary_obligations: list[AuxiliaryParamObligation] = []
    for item in fields.array("auxiliary_obligations", "curated_auxiliary_obligations_invalid"):
        aux_row = wire_mapping(item, "curated_auxiliary_obligation_invalid")
        auxiliary_obligations.append(AuxiliaryParamObligation(
            scope=_MODEL_SCOPES[str(aux_row["scope"])],
            pattern=str(aux_row["pattern"]),
            suffix=str(aux_row["suffix"]),
            raw_tag=str(aux_row["raw_tag"]),
            layer_indices=decode_int_ranges(wire_array(aux_row["layer_indices"], "curated_layers_invalid")),
            expert_indices=decode_int_ranges(wire_array(aux_row["expert_indices"], "curated_experts_invalid")),
        ))
    if source_format == CheckpointSource.HUGGING_FACE.value:
        raw_q = fields.section("hf_quant_config")
        base_cfg: JsonObject = {"torch_dtype": fields.text("native_float_dtype")}
        qmap = read_hf_quantization_config(
            raw_q,
            checkpoint_id=checkpoint_id,
            base_config=base_cfg,
            source_revision=fields.text("source_revision"),
            source_sha256=fields.text("source_sha256"),
            descriptor_path=fields.text("descriptor_path", "config.json"),
        )
        raw_cache_hf = fields.section("cache_rule")
        if raw_cache_hf:
            qmap = replace(qmap, cache_rule=_deserialize_curated_cache_rule(raw_cache_hf))
        if auxiliary_obligations:
            qmap = replace(qmap, auxiliary_obligations=tuple(auxiliary_obligations))
        return qmap, frozenset()

    prefixes = tuple(str(p) for p in fields.array("prefixes", "invalid_prefixes"))
    rules: list[TensorQuantRule] = []
    non_weight: set[str] = set()
    for group in fields.array("rule_groups", "curated_rule_groups_invalid"):
        group_row = wire_array(group, "curated_rule_group_invalid")
        raw_tag, scope, layers_enc, experts_enc, w_pats = group_row[:5]
        nw_pats = group_row[5] if len(group_row) > 5 else []
        validated_tag = _validate_known_tag(str(raw_tag))
        presence = TensorPresenceDomain(
            scope=_MODEL_SCOPES[str(scope)],
            layer_indices=decode_int_ranges(wire_array(layers_enc, "curated_layers_invalid")),
            expert_indices=decode_int_ranges(wire_array(experts_enc, "curated_experts_invalid")),
        )
        for enc_pat in wire_array(w_pats, "curated_weight_patterns_invalid"):
            rules.append(
                TensorQuantRule(
                    pattern=_expand_pattern(str(enc_pat), prefixes),
                    raw_tag=validated_tag,
                    presence=Slot.of(presence),
                )
            )
        for enc_pat in wire_array(nw_pats, "curated_aux_patterns_invalid"):
            full_pat = _expand_pattern(str(enc_pat), prefixes)
            non_weight.add(full_pat)
            rules.append(
                TensorQuantRule(pattern=full_pat, raw_tag=validated_tag, presence=Slot.of(presence))
            )
    for rule in fields.array("rules", "curated_rules_invalid"):
        row = wire_array(rule, "curated_rule_invalid")
        pattern, raw_tag, scope, layers_enc, experts_enc = row[:5]
        full_pat = _expand_pattern(str(pattern), prefixes)
        is_weight = bool(row[5]) if len(row) > 5 else True
        if not is_weight:
            non_weight.add(full_pat)
        rules.append(
            TensorQuantRule(
                pattern=full_pat,
                raw_tag=_validate_known_tag(str(raw_tag)),
                presence=Slot.of(TensorPresenceDomain(
                    scope=_MODEL_SCOPES[str(scope)],
                    layer_indices=decode_int_ranges(wire_array(layers_enc, "curated_layers_invalid")),
                    expert_indices=decode_int_ranges(wire_array(experts_enc, "curated_experts_invalid")),
                )),
            )
        )
    rules.sort(key=_rule_scope_and_pattern)

    exceptions: list[LayerQuantException] = []
    for exc in fields.array("layer_exceptions", "curated_exceptions_invalid"):
        row = wire_array(exc, "curated_exception_invalid")
        pattern, scope, layers_enc, raw_tag = row[:4]
        experts_enc = row[4] if len(row) > 4 else []
        exceptions.append(
            LayerQuantException(
                pattern=_expand_pattern(str(pattern), prefixes),
                scope=_MODEL_SCOPES[str(scope)],
                layer_indices=decode_int_ranges(wire_array(layers_enc, "curated_layers_invalid")),
                raw_tag=_validate_known_tag(str(raw_tag)),
                expert_indices=decode_int_ranges(wire_array(experts_enc, "curated_experts_invalid")),
            )
        )

    raw_cache = fields.section("cache_rule")
    cache_rule = _deserialize_curated_cache_rule(raw_cache)
    origin = _ORIGINS[fields.text("origin", "verified_checkpoint_descriptor")]
    provenance = CheckpointProvenance(
        checkpoint_id=checkpoint_id,
        source_format=source_format,
        source_revision=fields.text("source_revision"),
        source_sha256=fields.text("source_sha256"),
        descriptor_path=fields.text("descriptor_path"),
        origin=origin,
    )
    qmap = CheckpointQuantMap(
        provenance=provenance,
        schema_version=CHECKPOINT_QUANT_MAP_SCHEMA,
        native_float_dtype=fields.text("native_float_dtype"),
        model_quant_type=fields.text("model_quant_type"),
        rules=tuple(rules),
        layer_exceptions=tuple(exceptions),
        auxiliary_buffers=tuple(str(b) for b in fields.array("auxiliary_buffers", "invalid_auxiliary_buffers")),
        cache_rule=cache_rule,
        auxiliary_obligations=tuple(auxiliary_obligations),
    )
    return qmap, frozenset(non_weight)


def _read_curated_checkpoint_data() -> Mapping[str, JsonValue]:
    """Read the packaged checkpoint manifest once for descriptor and identity lookup."""
    data_ref = Path(__file__).resolve().parents[1] / "_data" / "checkpoints" / CURATED_DATA_FILENAME
    raw = decode_json_object(data_ref.read_text(encoding="utf-8"))
    version = _CheckpointFields(raw).text("schema_version")
    if version != CURATED_CHECKPOINTS_SCHEMA:
        raise ModelingError(f"curated_checkpoints_schema_invalid:{version!r}")
    return raw


curated_checkpoint_data: Callable[[], Mapping[str, JsonValue]] = lru_cache(1)(_read_curated_checkpoint_data)


def curated_default_rows() -> Iterator[tuple[str, str, str, str, Mapping[str, JsonValue]]]:
    """Iterate validated model, hardware, checkpoint, preset, and option rows."""
    defaults = wire_mapping(curated_checkpoint_data()["default_checkpoints"], "curated_defaults_invalid")
    for model, hardware_entries in defaults.items():
        for hardware, value in wire_mapping(hardware_entries, "curated_hardware_entries_invalid").items():
            row = wire_array(value, "curated_default_row_invalid")
            if len(row) != 3:
                raise ModelingError("curated_default_row_invalid")
            repo, preset, options = row
            if not isinstance(repo, str) or not isinstance(preset, str):
                raise ModelingError("curated_default_identity_invalid")
            yield model, hardware, repo, preset, wire_mapping(options, "curated_default_options_invalid")


def _resolve_curated_native_dtype(checkpoint_id: str) -> str:
    formats: set[str] = set()
    for model_key, _, repo, _, _ in curated_default_rows():
        if repo.casefold() != checkpoint_id:
            continue
        config_name = _SHARED_MODEL_CONFIGS.get(model_key, f"{model_key}.json")
        path = _MODEL_CONFIG_DIR / config_name
        config = CHECKPOINT_MODELS.get(model_key)
        if path.is_file() or config is None:
            config = _read_bounded_config_json(path)
        dtype = _extract_native_float_dtype(config)
        if dtype:
            formats.add(dtype)
    if len(formats) > 1:
        raise ModelingError(f"checkpoint_native_float_dtype_conflict:{checkpoint_id}:{sorted(formats)}")
    return next(iter(formats), "")


_curated_model_native_dtype: Callable[[str], str] = lru_cache(QUANT_MAP_CACHE_MAXSIZE)(_resolve_curated_native_dtype)


def _read_curated_store() -> tuple[dict[str, CheckpointQuantMap], dict[str, str], dict[str, frozenset[str]]]:
    raw = curated_checkpoint_data()
    by_id: dict[str, CheckpointQuantMap] = {}
    lower_index: dict[str, str] = {}
    non_weights: dict[str, frozenset[str]] = {}
    for repo_id, entry in sorted(wire_mapping(raw["checkpoints"], "curated_checkpoints_invalid").items()):
        qmap, nw = deserialize_curated_entry(repo_id, wire_mapping(entry, "curated_entry_invalid"))
        by_id[repo_id] = qmap
        lower_index[repo_id.lower()] = repo_id
        non_weights[repo_id] = nw
    return by_id, lower_index, non_weights


_load_curated_store: Callable[[], tuple[dict[str, CheckpointQuantMap], dict[str, str], dict[str, frozenset[str]]]] = lru_cache(1)(_read_curated_store)


def list_curated_checkpoint_ids() -> tuple[str, ...]:
    """Return all curated checkpoint repository IDs packaged with the library."""
    by_id, _, _ = _load_curated_store()
    return tuple(sorted(by_id))


def lookup_curated_checkpoint(repo_id: str) -> Slot[CheckpointQuantMap]:
    """Pure read-only lookup of a packaged curated ``CheckpointQuantMap``."""
    text = repo_id.strip()
    if not text:
        return EMPTY_SLOT
    by_id, lower_index, _ = _load_curated_store()
    canonical = lower_index.get(text.lower())
    return Slot.of(by_id[canonical]) if canonical is not None else EMPTY_SLOT


def curated_weight_pattern_map(repo_id: str) -> Slot[dict[str, tuple[str, ...]]]:
    """Return legacy ``{tag: (weight_pattern, ...)}`` view derived from curated data."""
    text = repo_id.strip()
    if not text:
        return EMPTY_SLOT
    by_id, lower_index, non_weights = _load_curated_store()
    canonical = lower_index.get(text.lower())
    if canonical is None:
        return EMPTY_SLOT
    qmap = by_id[canonical]
    if qmap.source_format != CheckpointSource.MODELSLIM.value:
        return EMPTY_SLOT
    nw = non_weights.get(canonical, frozenset())
    grouped: dict[str, list[str]] = defaultdict(list)
    for rule in qmap.rules:
        if rule.pattern in nw:
            continue
        pat = rule.pattern
        if pat.endswith(".ngram_embedding.*"):
            pat = pat[:-1] + "shard_*"
        grouped[rule.raw_tag].append(f"{pat}.weight")
    return Slot.of({tag: tuple(sorted(pats)) for tag, pats in sorted(grouped.items())})


def read_checkpoint_quant_map(
    source: Path | str | Mapping[str, JsonValue],
    *,
    checkpoint_id: str = "",
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> CheckpointQuantMap:
    """Read a local file or directory, packaged curated ID, or mapping.

    Performs ZERO network I/O and ZERO cache writes.
    """
    if not isinstance(source, (Path, str)):
        source = normalize_json_object(source)
        if "quantization_config" in source or "quant_method" in source:
            return read_hf_quantization_config(
                source, checkpoint_id=checkpoint_id or "inline://hf-config",
                base_config=base_config,
            )
        return read_modelslim_description_mapping(
            source, checkpoint_id=checkpoint_id or "inline://modelslim",
            base_config=base_config,
        )

    raw_str = str(source).strip()
    if not raw_str:
        raise ModelingError("checkpoint_source_empty")
    local = Path(source).expanduser() if isinstance(source, Path) else Path(raw_str).expanduser()
    if local.exists():
        return _read_local_checkpoint_path(
            local, checkpoint_id=checkpoint_id, base_config=base_config,
            chunk_size=chunk_size,
        )

    curated = lookup_curated_checkpoint(raw_str)
    if curated.present:
        return curated.value
    raise ModelingError(f"checkpoint_not_found_locally_or_curated:{raw_str}")


def _read_bounded_config_json(path: Path) -> dict[str, JsonValue]:
    if not path.is_file():
        return {}
    if path.stat().st_size > MAX_CONFIG_FILE_BYTES:
        raise ModelingError(f"checkpoint_config_exceeds_limit:{path.name}")
    try:
        parsed = parse_json(path.read_bytes())
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelingError(f"checkpoint_config_unreadable:{path.name}:{type(exc).__name__}") from exc
    return wire_mapping(parsed, f"checkpoint_config_requires_object:{path.name}")


_TENSOR_BIT_WIDTHS = (
    (4, frozenset({"F4", "FP4", "INT4", "UINT4", "I4", "U4", "NF4", "E2M1", "F4_E2M1", "FP4_E2M1",
                   "MXFP4", "MX_FP4", "MXFP4_E2M1", "W4A8", "W4A16", "INT4_WEIGHT"})),
    (6, frozenset({"F6_E2M3", "F6_E3M2"})),
    (8, frozenset({"I8", "U8", "INT8", "UINT8", "BOOL", "BYTE", "W8A8", "FP8", "F8_E4M3",
                   "F8_E5M2", "F8_E8M0", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2FNUZ",
                   "FP8_E4M3", "FP8_E4M3FN", "FP8_E5M2", "FP8_E8M0", "E8M0", "UE8M0",
                   "MXFP8", "MX_FP8", "MXFP8_E4M3", "HIFLOAT8", "HIF8"})),
    (16, frozenset({"I16", "U16", "INT16", "UINT16", "F16", "FP16", "FLOAT16", "BF16", "BFLOAT16"})),
    (32, frozenset({"I32", "U32", "INT32", "UINT32", "F32", "FP32", "FLOAT32", "HF32"})),
    (64, frozenset({"I64", "U64", "INT64", "UINT64", "F64", "FP64", "FLOAT64", "C64"})),
)
SAFETENSORS_BITS_PER_BYTE = 8


class _SafetensorsConservationError(ModelingError):
    """The tensor header and its declared storage span disagree."""


def bits_per_elem(dtype: str) -> int:
    """Return payload bits per element, excluding any separate scale tensor."""
    key = dtype.strip().upper()
    for bits, names in _TENSOR_BIT_WIDTHS:
        if key in names:
            return bits
    raise _SafetensorsConservationError(f"safetensors_unsupported_dtype:{dtype}")


def exact_tensor_bits(shape: tuple[int, ...], dtype: str) -> int:
    """Return the exact number of payload bits before storage byte rounding."""
    if any(type(dim) is not int or dim < 0 for dim in shape):
        raise _SafetensorsConservationError(f"safetensors_invalid_shape:{shape}")
    return bits_per_elem(dtype) * prod(shape)


def validate_safetensors_tensor(tensor: TensorMeta) -> None:
    start, end = tensor.data_offsets
    bits = exact_tensor_bits(tensor.shape, tensor.dtype)
    expected_bytes = (bits + SAFETENSORS_BITS_PER_BYTE - 1) // SAFETENSORS_BITS_PER_BYTE
    if type(start) is not int or type(end) is not int or not 0 <= start <= end or end - start != expected_bytes:
        raise _SafetensorsConservationError(
            f"safetensors_tensor_span_mismatch:{tensor.name}:{tensor.dtype}:{tensor.shape}:"
            f"{tensor.data_offsets}:expected_bits={bits}:expected_bytes={expected_bytes}"
        )


def read_safetensors_header(path: Path | str, *, max_header_bytes: int = 64 * 1024 * 1024) -> SafetensorsHeaderInfo:
    """Read and validate exact tensor spans without reading weight payloads."""
    try:
        header = _read_safetensors_header(path, max_header_bytes=max_header_bytes)
    except ValueError as exc:
        raise ModelingError(f"safetensors_header_invalid:{exc}") from exc
    for tensor in header.tensors:
        validate_safetensors_tensor(tensor)
    return header


class _TablePlane(StrEnum):
    WEIGHT = "weight"
    SCALE = "scale"
    WEIGHT_SCALE = "weight_scale"


@dataclass(frozen=True, slots=True)
class _CheckpointFile:
    """Invalidate cached metadata on replacement, in-place edits or shard-set changes."""

    path: Path
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def identify(cls, path: Path) -> _CheckpointFile:
        path = path.resolve()
        stat = path.stat()
        return cls(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@dataclass(frozen=True, slots=True)
class LocalCheckpointQuant:
    description: Slot[QuantSpec]
    table_mode: Slot[EngramStorageMode]


_SAFETENSORS_TABLE_DTYPES = {
    "I8": DTypeCode.INT8, "F32": DTypeCode.FP32, "F16": DTypeCode.FP16,
    "F8_E4M3": DTypeCode.FP8_E4M3, "F8_E8M0": DTypeCode.FP8_E8M0, "U8": DTypeCode.UINT8,
}


def _table_plane_dtype(tensor: TensorMeta) -> DTypeCode:
    if tensor.dtype in _SAFETENSORS_TABLE_DTYPES:
        return _SAFETENSORS_TABLE_DTYPES[tensor.dtype]
    return parse_dtype_code(tensor.dtype)


def _engram_header_mode(shards: tuple[_CheckpointFile, ...]) -> Slot[EngramStorageMode]:
    """Pair scales by exact module name even when the two planes span different shards."""
    weights: dict[str, TensorMeta] = {}
    scales: dict[str, TensorMeta] = {}
    for shard in shards:
        for tensor in read_safetensors_header(shard.path).tensors:
            module, _, suffix = tensor.name.rpartition(".")
            if not _ENGRAM_TABLE.search(module) or _infer_scope(module) != _ModelScope.TARGET.value:
                continue
            if suffix not in _TABLE_PLANES:
                continue
            plane = _TablePlane(suffix)
            target = weights if plane is _TablePlane.WEIGHT else scales
            if module in target:
                raise ModelingError(f"checkpoint_engram_duplicate_plane:{tensor.name}")
            target[module] = tensor
    if not (weights or scales):
        return EMPTY_SLOT
    weight_types = {_table_plane_dtype(w) for w in weights.values()}
    if weights and not scales and weight_types <= {DTypeCode.BF16, DTypeCode.FP16}:
        return Slot.of(EngramStorageMode.DEVICE_BF16)
    if weights.keys() != scales.keys():
        raise ModelingError("checkpoint_engram_incompatible_weight_scale_planes")
    if weight_types == {DTypeCode.INT8} and all(
        _table_plane_dtype(scale) is DTypeCode.FP32 for scale in scales.values()
    ):
        mode = EngramStorageMode.DEVICE_INT8_FP32
    elif weight_types == {DTypeCode.FP8_E4M3} and all(
        _TablePlane(scale.name.rpartition(".")[2]) is _TablePlane.WEIGHT_SCALE
        and _table_plane_dtype(scale) in {DTypeCode.UINT8, DTypeCode.FP8_E8M0}
        for scale in scales.values()
    ):
        mode = EngramStorageMode.DEVICE_MXFP8_E8M0
    else:
        raise ModelingError("checkpoint_engram_incompatible_weight_scale_planes")
    for name, weight in weights.items():
        # Both encodings store one multiplier per group along the last axis.
        if not weight.shape or not all(weight.shape) or weight.shape[-1] % MX_SCALE_GROUP_SIZE:
            raise ModelingError(f"checkpoint_engram_invalid_group_width:{name}:{weight.shape}")
        expected = (*weight.shape[:-1], weight.shape[-1] // MX_SCALE_GROUP_SIZE)
        if scales[name].shape != expected:
            raise ModelingError(f"checkpoint_engram_scale_shape:{name}:{scales[name].shape}:expected={expected}")
    return Slot.of(mode)


_TABLE_PLANES = frozenset(plane.value for plane in _TablePlane)


def _decode_local_quant(
    descriptor: Slot[_CheckpointFile], shards: tuple[_CheckpointFile, ...], native: str, checkpoint_id: str,
) -> LocalCheckpointQuant:
    description: Slot[QuantSpec] = EMPTY_SLOT
    mode = _engram_header_mode(shards)
    if descriptor.present:
        qmap = read_modelslim_description_file(
            descriptor.value.path, checkpoint_id=checkpoint_id, base_config={"torch_dtype": native},
        )
        projected = quant_spec_from_checkpoint_map(qmap)
        declared = _modelslim_engram_mode(qmap)
        if declared.present:
            if mode.present and mode.value is not declared.value:
                raise ModelingError("checkpoint_engram_descriptor_header_mismatch")
            mode = declared
        if mode.present:
            projected = mode.value.bind(projected)
        description = Slot.of(projected)
    return LocalCheckpointQuant(description, mode)


_read_local_quant: Callable[[Slot[_CheckpointFile], tuple[_CheckpointFile, ...], str, str], LocalCheckpointQuant] = (
    lru_cache(maxsize=QUANT_MAP_CACHE_MAXSIZE)(_decode_local_quant)
)


def read_local_checkpoint_quant(
    root: Path, *, native: str, has_engram: bool,
) -> LocalCheckpointQuant:
    """Bind the descriptor and table headers once per file version, without loading weights."""
    path = root / "quant_model_description.json"
    descriptor = Slot.of(_CheckpointFile.identify(path)) if path.is_file() else EMPTY_SLOT
    shards = tuple(_CheckpointFile.identify(p) for p in sorted(root.glob("*.safetensors"))) if has_engram else ()
    return _read_local_quant(descriptor, shards, native, f"local/{root.name}")


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    """Validated tensor headers for one component checkpoint, in arbitrary shard order."""

    checkpoint_id: str
    tensors: tuple[TensorMeta, ...]
    quant: Slot[QuantSpec] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if not self.checkpoint_id.strip() or not self.tensors:
            raise ModelingError("source_checkpoint_manifest_empty")
        names: set[str] = set()
        for tensor in self.tensors:
            validate_safetensors_tensor(tensor)
            SafetensorsTensorName(tensor.name)
            if tensor.name in names:
                raise ModelingError(f"source_checkpoint_duplicate_tensor:{tensor.name}")
            names.add(tensor.name)


def _tensor_name(tensor: TensorMeta) -> str:
    return tensor.name


def launch_checkpoint_inventory(
    local: Path, *, required_weight_dtypes: tuple[frozenset[str], ...],
) -> tuple[str, str]:
    """Check safetensors inventory and representation without reading weight payloads."""
    root = local if local.is_dir() else local.parent
    indices = sorted(root.glob("*.safetensors.index.json"))
    if not (root / "config.json").is_file() or len(indices) > 1:
        return "checkpoint_inventory_config_or_index_unavailable", ""
    inventory: dict[str, set[str]] = defaultdict(set)
    try:
        if indices:
            weight_map = _CheckpointFields(_read_bounded_config_json(indices[0])).section("weight_map")
            if not weight_map:
                return "checkpoint_inventory_empty_index", ""
            for name, shard in weight_map.items():
                if (
                    not isinstance(shard, str) or not shard.endswith(".safetensors")
                    or any(separator in shard for separator in ("/", "\\", ":"))
                ):
                    return "checkpoint_inventory_shard_name_invalid", ""
                inventory[shard].add(name)
        else:
            shards = tuple(root.glob("*.safetensors"))
            if len(shards) != 1 or re.search(r"-\d+-of-\d+", shards[0].name):
                return "checkpoint_inventory_shards_missing", ""
            inventory[shards[0].name] = set()

        shard_sequence = re.compile(r"^(.*)-(\d+)-of-(\d+)\.safetensors$")
        numbered: dict[tuple[str, int], set[int]] = defaultdict(set)
        for shard in inventory:
            if match := shard_sequence.fullmatch(shard):
                numbered[match[1], int(match[3])].add(int(match[2]))
        for (_, expected_count), shard_numbers in numbered.items():
            if len(shard_numbers) != expected_count or min(shard_numbers) != 1 or max(shard_numbers) != expected_count:
                return "checkpoint_inventory_shards_missing", ""
        digest = hashlib.sha256()
        observed_dtypes: set[str] = set()
        for shard, expected in sorted(inventory.items()):
            header = read_safetensors_header(root / shard)
            tensors = {tensor.name for tensor in header.tensors}
            if not expected.issubset(tensors):
                return "checkpoint_inventory_index_mismatch", ""
            for tensor in header.tensors:
                if tensor.name.endswith(("weight", "weight_packed", "qweight")) and (
                    tensor.data_offsets[1] > tensor.data_offsets[0]
                ):
                    observed_dtypes.add(tensor.dtype)
            for tensor in sorted(header.tensors, key=_tensor_name):
                digest.update(repr(tensor).encode("utf-8"))
    except TimeoutError:
        raise
    except _SafetensorsConservationError:
        raise
    except (ModelingError, OSError, ValueError):
        return "checkpoint_inventory_unreadable", ""
    dtype_matches = all(observed_dtypes & choices for choices in required_weight_dtypes)
    status = "verified" if dtype_matches else "checkpoint_inventory_weight_dtype_mismatch"
    return status, digest.hexdigest()


def _read_local_checkpoint_path(
    local: Path,
    *,
    checkpoint_id: str,
    base_config: Mapping[str, JsonValue],
    chunk_size: int,
) -> CheckpointQuantMap:
    base_dir = local if local.is_dir() else local.parent
    cfg = dict(base_config)
    cfg_path = local if local.is_file() and local.name == "config.json" else base_dir / "config.json"
    if not cfg and cfg_path.is_file():
        cfg = _read_bounded_config_json(cfg_path)

    desc_path: Slot[Path] = EMPTY_SLOT
    if local.is_file() and "quant_model_description" in local.name:
        desc_path = Slot.of(local)
    elif (base_dir / "quant_model_description.json").is_file():
        desc_path = Slot.of(base_dir / "quant_model_description.json")
    else:
        candidates = sorted(base_dir.glob("quant_model_description*.json"))
        if candidates:
            desc_path = Slot.of(candidates[0])

    cid = checkpoint_id or f"local://{base_dir.name or local.stem}"
    if desc_path.present:
        return read_modelslim_description_file(
            desc_path.value, checkpoint_id=cid, base_config=cfg,
            chunk_size=chunk_size,
        )
    has_inline_qcfg = _has_quant_config(cfg)
    qcfg_path: Slot[Path] = EMPTY_SLOT
    if local.is_file() and local.name == "quantize_config.json":
        qcfg_path = Slot.of(local)
    elif not has_inline_qcfg and (base_dir / "quantize_config.json").is_file():
        qcfg_path = Slot.of(base_dir / "quantize_config.json")
    if qcfg_path.present:
        raw_qcfg = _read_bounded_config_json(qcfg_path.value)
        if raw_qcfg:
            qcfg_dict = dict(raw_qcfg)
            if not _CheckpointFields(qcfg_dict).text("quant_method"):
                if any(k in qcfg_dict for k in ("w_bit", "q_group_size", "zero_point")):
                    qcfg_dict["quant_method"] = "awq"
                elif any(k in qcfg_dict for k in ("bits", "group_size", "sym")):
                    qcfg_dict["quant_method"] = "gptq"
            merged_cfg = dict(cfg)
            merged_cfg["quantization_config"] = qcfg_dict
            return read_hf_quantization_config(
                merged_cfg, checkpoint_id=cid, descriptor_path=qcfg_path.value.name,
            )
    if not cfg:
        raise ModelingError(f"checkpoint_config_missing:{local.name}")
    return read_hf_quantization_config(cfg, checkpoint_id=cid, descriptor_path=cfg_path.name)


def resolve_checkpoint_tensor_tag(
    qmap: CheckpointQuantMap,
    tensor_path: str,
    *,
    scope: Slot[ModelScope] = EMPTY_SLOT,
    source_native_layer_id: Slot[int] = EMPTY_SLOT,
    expert_id: Slot[int] = EMPTY_SLOT,
) -> Slot[str]:
    """Resolve one concrete tensor path against ``CheckpointQuantMap``.

    Strips ``.weight`` when present, infers coordinates if omitted, checks
    exact ``CheckpointQuantMap.resolve_raw_tag`` precedence first, and handles
    HF ``quantization_config`` wildcard/expert rules cleanly.
    """
    raw = str(tensor_path or "").strip()
    if not raw:
        return EMPTY_SLOT
    mod_path = raw[:-len(".weight")] if raw.endswith(".weight") else raw
    eff_scope: ModelScope = scope.value_or(_infer_scope(raw))
    _, inferred_layer, inferred_expert = _extract_pattern_and_coords(mod_path)
    layer = source_native_layer_id if source_native_layer_id.present else inferred_layer
    expert = expert_id if expert_id.present else inferred_expert
    direct = qmap.resolve_raw_tag(mod_path, scope=eff_scope, source_native_layer_id=layer, expert_id=expert)
    if direct.found:
        return Slot.of(direct.value)
    if mod_path != raw:
        direct_raw = qmap.resolve_raw_tag(raw, scope=eff_scope, source_native_layer_id=layer, expert_id=expert)
        if direct_raw.found:
            return Slot.of(direct_raw.value)

    if qmap.source_format == CheckpointSource.NATIVE.value:
        return Slot.of("FLOAT")
    if qmap.source_format == CheckpointSource.HUGGING_FACE.value:
        for rule in qmap.rules:
            if rule.pattern.startswith("re:"):
                expr = rule.pattern[len("re:"):]
                if expr and (re.search(expr, mod_path) is not None or re.search(expr, raw) is not None):
                    return Slot.of(rule.raw_tag)
        parts = set(mod_path.lower().split("."))
        if "experts" in parts:
            for rule in qmap.rules:
                if rule.pattern == "*.experts.*":
                    return Slot.of(rule.raw_tag)
        for rule in qmap.rules:
            if rule.pattern == "*":
                return Slot.of(rule.raw_tag)
    return EMPTY_SLOT


_VISION_PARTS = frozenset({"vision_tower", "vision_model", "visual"})
_PROJECTOR_PARTS = frozenset({
    "mm_projector", "multi_modal_projector", "merger", "aligner",
    "patch_merge_mlp", "vit_large_projector", "deepstack_merger_list",
})
_EMBED_PARTS = frozenset({"embed_tokens", "word_embeddings"})
_MHC_PARTS = frozenset({
    "attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer",
    "attn_hc", "ffn_hc",
})
_MHC_PREFIXES = ("hc_attn_", "hc_ffn_", "hc_head_")
_PLE_PARTS = frozenset({"ple", "ple_embedding"})
_PLE_PROJ_LAST = frozenset({"key_proj", "value_proj"})
_PLE_TABLE_PARTS = frozenset({"ngram_embedding", "ple_embedding"})
_CONV_LAST_PARTS = frozenset({"conv1d", "q_conv1d", "k_conv1d", "v_conv1d"})
_ROUTER_LAST_PARTS = frozenset({"shared_expert_gate", "router_bias", "e_score_correction_bias", "gate"})
_LATENT_MOE_LAST = frozenset({"routed_expert_down_proj", "routed_expert_up_proj"})
_SHARED_EXPERT_PARTS = frozenset({"shared_experts", "shared_expert", "share_expert"})
_MOE_EXPERT_LAST_PARTS = frozenset({"gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3"})
_GDN_BETA_ALPHA_LAST = frozenset({"in_proj_a", "in_proj_b", "in_proj_ba"})
_INDEXER_LAST_PARTS = frozenset({"index_q_proj", "index_k_proj", "qkv_indexer_proj"})
_INDEXER_WK_LAST = frozenset({"wk", "index_k_proj"})
_INDEXER_WQ_LAST = frozenset({"wq_b", "index_qk_proj", "index_q_proj", "wq"})
_ATTN_PARENT_PARTS = frozenset({"self_attn", "attn"})
_QKV_LAST_PARTS = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj"})
_MLP_PARENT_PARTS = frozenset({"mlp", "ffn"})
_MLP_GATE_LAST = frozenset({"gate_proj", "w1"})
_MLP_UP_LAST = frozenset({"up_proj", "w3"})
_MLP_DOWN_LAST = frozenset({"down_proj", "w2"})
_EXACT_ATTN_MLP_MAP: Mapping[str, str] = MappingProxyType({
    "kv_b_proj": "mla_absorb",
    "kv_a_proj_with_mqa": "mla.kv_a",
    "wkv": "mla.kv_a",
    "q_a_proj": "mla.q_a",
    "wq_a": "mla.q_a",
    "q_b_proj": "mla.q_b",
    "wq_b": "mla.q_b",
    "wo_b": "mla.o",
    "f_a_proj": "kda.f_a",
    "f_b_proj": "kda.f_b",
    "b_proj": "kda.b",
})

@dataclass(frozen=True, slots=True)
class _CheckpointIdentity:
    """Keep a strong reference while hashing a cached map by identity."""

    identity: int
    value: CheckpointQuantMap

    def __hash__(self) -> int:
        return self.identity


def _infer_arch_flags(patterns: tuple[str, ...]) -> tuple[bool, bool, bool]:
    has_mla = False
    has_kda = False
    has_gdn = False
    for pat in patterns:
        parts = set(str(pat).lower().split("."))
        if parts & _MLA_EXACT_COMPONENTS:
            has_mla = True
        if parts & _KDA_EXACT_COMPONENTS:
            has_kda = True
        if "linear_attn" in parts:
            has_gdn = True
        if has_mla and has_kda and has_gdn:
            break
    return has_mla, has_kda, has_gdn


_infer_arch_flags_cached: Callable[[tuple[str, ...]], tuple[bool, bool, bool]] = lru_cache(QUANT_MAP_CACHE_MAXSIZE)(_infer_arch_flags)


def _cached_checkpoint_arch_flags(checkpoint: _CheckpointIdentity) -> tuple[bool, bool, bool]:
    return _infer_arch_flags_cached(tuple(rule.pattern for rule in checkpoint.value.rules))


_checkpoint_arch_flags: Callable[[_CheckpointIdentity], tuple[bool, bool, bool]] = lru_cache(QUANT_MAP_CACHE_MAXSIZE)(_cached_checkpoint_arch_flags)


def _arch_flags_for_checkpoint_map(qmap: CheckpointQuantMap) -> tuple[bool, bool, bool]:
    """O(1)-amortized MLA / KDA / GDN architecture flags for a frozen CheckpointQuantMap."""
    return _checkpoint_arch_flags(_CheckpointIdentity(id(qmap), qmap))


def infer_arch_flags_from_patterns(patterns: Sequence[str]) -> tuple[bool, bool, bool]:
    """Detect MLA / KDA / GDN architecture presence via exact path components."""
    return _infer_arch_flags_cached(tuple(patterns))


def classify_tensor_categories(
    tensor_name: str, *, has_mla: bool, has_kda: bool,
) -> tuple[str, ...]:
    """Map one tensor key or pattern to canonical simulator categories using exact components."""
    lower = str(tensor_name or "").lower()
    raw_parts = [p for p in lower.split(".") if p and p != "weight"]
    parts = set(raw_parts)
    last = raw_parts[-1] if raw_parts else ""

    if "mtp" in parts or "mtp_block" in parts:
        return ("mtp",)
    if lower.startswith(_VISION_PREFIXES) or not parts.isdisjoint(_VISION_PARTS):
        return ("vision",)
    if not parts.isdisjoint(_PROJECTOR_PARTS):
        return ("projector",)
    if "lm_head" in parts or last == "head":
        return ("lm_head",)
    if not parts.isdisjoint(_EMBED_PARTS) or last == "embed" or ("engram" in parts and "embed" in parts):
        return ("embedding",)
    if last in _ATTN_RES_PROJ_COMPONENTS or last.endswith("_res_proj"):
        return ("attn_res_proj",)
    if not parts.isdisjoint(_MHC_PARTS) or last.startswith(_MHC_PREFIXES):
        return ("mhc",)
    if not parts.isdisjoint(_PLE_PARTS):
        if last in _PLE_PROJ_LAST:
            return ("ple_proj", "ple")
        if not parts.isdisjoint(_PLE_TABLE_PARTS):
            return ("ple_table", "ple")
        return ("ple",)
    if last in _CONV_LAST_PARTS:
        return ("conv_weight_f32",) if has_kda else ("conv_weight_bf16",)
    if last in _NORM_EXACT_COMPONENTS or last.endswith("layernorm") or last.endswith("_norm"):
        return ("norm",)
    if last in _ROUTER_LAST_PARTS or "router" in parts:
        return ("router",)
    if last in _LATENT_MOE_LAST:
        return ("latent_moe",)
    if "experts" in parts:
        return ("routed_expert",)
    if not parts.isdisjoint(_SHARED_EXPERT_PARTS):
        return _classify_ffn_projection(last, "shared_expert") or ("shared_expert",)
    if "moe" in parts and last in _MOE_EXPERT_LAST_PARTS:
        return ("routed_expert",)
    if "linear_attn" in parts:
        if last == "out_proj":
            return ("gdn.o", "gdn")
        if last in _GDN_BETA_ALPHA_LAST:
            return ("gdn.beta_alpha", "gdn")
        return ("gdn.qkvz", "gdn")
    if "indexer" in parts or last in _INDEXER_LAST_PARTS:
        if last == "weights_proj":
            return ("indexer.weights",)
        if last in _INDEXER_WK_LAST:
            return ("indexer.wk",)
        if last in _INDEXER_WQ_LAST:
            return ("indexer_fp8", "indexer.wq")
        return ("indexer",)
    return _classify_attn_mlp_component(raw_parts, parts, last, has_mla=has_mla, has_kda=has_kda)


def _classify_ffn_projection(last: str, parent: str) -> tuple[str, ...]:
    if last in _MLP_GATE_LAST:
        return (f"{parent}.gate",)
    if last in _MLP_UP_LAST:
        return (f"{parent}.up",)
    if last in _MLP_DOWN_LAST:
        return (f"{parent}.down",)
    return (f"{parent}.gate", f"{parent}.up") if last == "gate_up_proj" else ()


def _classify_attn_mlp_component(
    raw_parts: Sequence[str],
    parts: set[str],
    last: str,
    *,
    has_mla: bool,
    has_kda: bool,
) -> tuple[str, ...]:
    del raw_parts
    exact = _EXACT_ATTN_MLP_MAP.get(last)
    if exact is not None:
        return (exact,)
    if last == "g_proj":
        if has_mla and has_kda:
            return ("kda.g", "mla.g")
        return ("kda.g",) if has_kda else ("mla.g",)
    if last == "o_proj" and not parts.isdisjoint(_ATTN_PARENT_PARTS):
        if has_mla and has_kda:
            return ("mla.o", "kda.o")
        if has_mla:
            return ("mla.o",)
        return ("kda.o",) if has_kda else ("attn.o",)
    if last in _QKV_LAST_PARTS and not parts.isdisjoint(_ATTN_PARENT_PARTS):
        if has_kda:
            if last == "qkv_proj":
                return ("kda.q", "kda.k", "kda.v")
            return ("kda.q",) if last == "q_proj" else (("kda.k",) if last == "k_proj" else ("kda.v",))
        return ("attn.qkv",)
    return _classify_ffn_projection(last, "dense_mlp") if not parts.isdisjoint(_MLP_PARENT_PARTS) else ()


def _cache_dtypes_from_rule(cache_rule: CacheQuantRule) -> tuple[str, str, str]:
    kv = ModelSlimQuantTag.cache_tag(cache_rule.kv_tag)
    idx = ModelSlimQuantTag.cache_tag(cache_rule.index_tag)
    kv_dt = DTypeCode.INT8 if kv in _KV_ONLY_INT8_TAGS else kv.cache_dtype
    idx_dt = idx.cache_dtype

    idx_scale = cache_rule.index_scale_dtype
    if not idx_scale:
        if idx_dt in {_FormatAlias.FP8, DTypeCode.FP8_E4M3}:
            idx_scale = "fp8_e8m0"
        elif idx_dt == DTypeCode.INT8:
            idx_scale = "fp16"
        else:
            idx_scale = "none"
    return kv_dt, idx_dt, idx_scale


def _override_fields_for_tag(tag: str, native_format: str) -> dict[str, JsonValue]:
    spec = TAG_SPEC_TABLE[normalize_quant_tag_strict(tag)]
    if not spec.is_quantized:
        return {
            "weight_format": native_format,
            "activation_format": native_format,
        }
    out: JsonObject = {
        "weight_format": spec.weight_format,
        "activation_format": spec.activation_format,
        "weight_block": [*spec.weight_block],
        "expert_block": spec.expert_block,
        "scale_format": spec.scale_format,
        "scale_bytes": spec.scale_bytes,
        "activation_group_size": spec.activation_group_size,
        "activation_scale_format": spec.activation_scale_format,
        "activation_scale_pack": spec.activation_scale_pack,
    }
    for key, value in (
        ("runtime_weight_scale_format", spec.runtime_weight_scale_format),
        ("runtime_weight_scale_bytes", spec.runtime_weight_scale_bytes),
        ("runtime_activation_scale_format", spec.runtime_activation_scale_format),
        ("runtime_int8_weight_metadata", spec.runtime_int8_weight_metadata),
    ):
        if value:
            out[key] = value
    return out


def _pick_dominant_tag(tags: Sequence[str], default: str) -> str:
    counts: dict[str, int] = {}
    for tag in tags:
        norm = normalize_quant_tag_strict(tag)
        if norm != ModelSlimQuantTag.FLOAT:
            counts[norm] = counts.get(norm, 0) + 1
    return max((count, tag) for tag, count in counts.items())[1] if counts else default


_SKIP_OVERRIDE_CATS = frozenset({
    "norm", "router", "lm_head", "embedding", "vision", "projector",
})
_MXFP8_KV_PACKET_TAG = ModelSlimQuantTag.QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL
_LOW_PRECISION_ACTIVATIONS = frozenset({"fp8_e4m3", "fp8_e5m2", "int8", "int4", "fp4_e2m1"})
_FLOAT_DTYPE_TOKENS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})


def _override_fields_for_hf_rule(rule: TensorQuantRule, native: str) -> dict[str, JsonValue]:
    wb = (
        (int(rule.group_size[0]), int(rule.group_size[1]))
        if len(rule.group_size) == 2
        else (1, int(rule.group_size[0]) if rule.group_size else 1)
    )
    w_fmt = rule.weight_dtype or native
    a_fmt = rule.activation_dtype or native
    s_fmt = rule.scale_dtype or (DTypeCode.FP8_E8M0 if w_fmt == DTypeCode.MXFP4 else DTypeCode.FP32)
    s_bytes = float(
        dtype_bytes(DTypeCode.FP8_E4M3 if s_fmt == DTypeCode.FP8_E8M0 else (s_fmt if s_fmt != _FormatAlias.NONE else DTypeCode.FP32))
    )
    act_is_low = a_fmt in _LOW_PRECISION_ACTIVATIONS
    act_group = int(wb[1]) if (act_is_low and w_fmt in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2, DTypeCode.MXFP4}) else 0
    return {
        "weight_format": w_fmt,
        "activation_format": a_fmt,
        "weight_block": [*wb],
        "expert_block": int(wb[1]),
        "scale_format": s_fmt,
        "scale_bytes": s_bytes,
        "activation_group_size": act_group,
        "activation_scale_format": s_fmt if act_is_low else "",
        "activation_scale_pack": MXFP_SCALE_PACK if (act_is_low and s_fmt == DTypeCode.FP8_E8M0) else 1,
        "weight_symmetric": rule.symmetric.value_or(True),
    }


_DENSE_MLP_SUB_CATS: tuple[str, ...] = ("dense_mlp.gate", "dense_mlp.up", "dense_mlp.down")
_SHARED_EXPERT_SUB_CATS: tuple[str, ...] = ("shared_expert.gate", "shared_expert.up", "shared_expert.down")
_FFN_SUB_CAT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dense_mlp", _DENSE_MLP_SUB_CATS), ("shared_expert", _SHARED_EXPERT_SUB_CATS),
)


def _expand_simple_regex_variants(text: str) -> tuple[str, ...]:
    open_idx = text.find("(")
    close_idx = text.find(")", open_idx + 1) if open_idx >= 0 else -1
    if open_idx < 0 or close_idx < 0:
        return (text,)
    prefix, body, suffix = text[:open_idx], text[open_idx + 1:close_idx], text[close_idx + 1:]
    if any(ch in prefix or ch in suffix for ch in "()|") or "(" in body or ")" in body:
        return (text,)
    parts = [part.strip() for part in body.split("|") if part.strip()]
    return tuple(f"{prefix}{part}{suffix}" for part in parts) if parts else (text,)


def _coalesce_dense_mlp_layer_overrides(
    native_layers: dict[str, dict[str, JsonValue]], *, keep_children: bool | frozenset[str] = False,
) -> None:
    """Coalesce identical ``{dense_mlp,shared_expert}.{gate,up,down}`` layer overrides onto parent."""
    for entry in native_layers.values():
        if "category_overrides" not in entry:
            continue
        cat_map = wire_mapping(entry["category_overrides"], "invalid_category_overrides")
        for parent, sub_cats in _FFN_SUB_CAT_GROUPS:
            if not set(sub_cats).issubset(cat_map):
                continue
            first = cat_map[sub_cats[0]]
            if all(cat_map[sub] == first for sub in sub_cats[1:]):
                keep = (parent in keep_children) if isinstance(keep_children, frozenset) else keep_children
                if not keep:
                    for sub in sub_cats:
                        cat_map.pop(sub, None)
                cat_map[parent] = dict(_optional_record(first))


def _classify_hf_target_categories(
    raw_pat: str,
    *,
    has_mla: bool,
    has_kda: bool,
    allow_lm_head: bool = False,
) -> tuple[str, ...]:
    cleaned = str(raw_pat or "").strip()
    is_regex = cleaned.startswith("re:")
    if is_regex:
        cleaned = (
            cleaned[len("re:"):]
            .replace("\\.", ".")
            .replace(".*", ".")
            .strip("^$")
        )
    variants = _expand_simple_regex_variants(cleaned) if is_regex else (cleaned,)
    skip = _SKIP_OVERRIDE_CATS - {"lm_head"} if allow_lm_head else _SKIP_OVERRIDE_CATS
    collected: dict[str, None] = {}
    for variant in variants:
        lower = variant.lower()
        if lower.endswith(".weight"):
            lower = lower[:-len(".weight")]
        raw_parts = [p for p in lower.split(".") if p]
        last = raw_parts[-1] if raw_parts else ""
        if last in {"self_attn", "attention", "attn"}:
            v_cats: tuple[str, ...] = ("mla", "mla_absorb") if has_mla else (("kda",) if has_kda else ("attn",))
        elif last == "linear_attn":
            v_cats = ("gdn",)
        elif last in {"mlp", "ffn"}:
            v_cats = ("dense_mlp", "shared_expert", "routed_expert")
        elif last == "experts":
            v_cats = ("routed_expert",)
        elif last in {"shared_experts", "shared_expert", "share_expert"}:
            v_cats = ("shared_expert",)
        else:
            v_cats = tuple(
                c for c in classify_tensor_categories(variant, has_mla=has_mla, has_kda=has_kda)
                if c not in skip
            )
        for category in v_cats:
            collected[category] = None
    collapsed = list(collected)
    for parent, sub_cats in _FFN_SUB_CAT_GROUPS:
        if all(category in collapsed for category in sub_cats):
            collapsed = [c for c in collapsed if c not in sub_cats]
            if parent not in collapsed:
                collapsed.append(parent)
    return tuple(collapsed)


def _extract_expert_count_hint(base_config: Mapping[str, JsonValue]) -> int:
    for cfg in (base_config, _CheckpointFields(base_config).section("text_config")):
        for key in ("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts"):
            val = cfg.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
    return 0


def _extract_hf_pattern_coords(raw: str) -> tuple[Slot[int], Slot[int]]:
    """Extract literal ``(layer_id, expert_id)`` from a literal or anchored ``re:`` HF pattern."""
    if not raw.startswith("re:"):
        _, lid, eid = _extract_pattern_and_coords(raw)
        return lid, eid
    body = raw[len("re:"):].strip()
    if body.startswith("^"):
        body = body[1:]
    if body.endswith("$"):
        body = body[:-1]
    depth = 0
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "|" and depth == 0:
            return EMPTY_SLOT, EMPTY_SLOT
    _, lid, eid = _extract_pattern_and_coords(body.replace(r"\.", "."))
    return lid, eid


def _apply_ignored_modules_to_overrides(
    ignored_modules: Sequence[str],
    *,
    has_mla: bool,
    has_kda: bool,
    native: str,
    cat_overrides: dict[str, dict[str, JsonValue]],
    native_layers: dict[str, dict[str, JsonValue]],
    extra_exclusions: list[str],
    partial_by_layer_cat: dict[tuple[int, str], dict[int, tuple[tuple[str, FrozenJsonValue], ...]]],
    expert_count_by_layer_cat: dict[tuple[int, str], int],
    expert_count_hint: int = 0,
) -> None:
    float_fields = {"weight_format": native, "activation_format": native}
    float_fkey = _freeze_fields_key(float_fields)
    for mod in ignored_modules:
        if "mtp" in mod.lower():
            extra_exclusions.append("mtp")
        if _infer_scope(mod) != _ModelScope.TARGET.value:
            continue
        lid, eid = _extract_hf_pattern_coords(mod)
        cats = _classify_hf_target_categories(
            mod, has_mla=has_mla, has_kda=has_kda, allow_lm_head=True,
        )
        if "lm_head" in cats:
            cat_overrides.pop("lm_head", None)
            if "lm_head" not in extra_exclusions:
                extra_exclusions.append("lm_head")
            cats = tuple(c for c in cats if c != "lm_head")
        if not cats:
            continue
        if lid.present and eid.present:
            for cat in cats:
                key = (lid.value, cat)
                partial_by_layer_cat[key][eid.value] = float_fkey
                expert_count_by_layer_cat[key] = max(
                    expert_count_by_layer_cat.get(key, 0), expert_count_hint, eid.value + 1,
                )
        elif lid.present:
            entry = native_layers.setdefault(str(lid.value), {"category_overrides": {}})
            cat_map = _optional_record(entry.setdefault("category_overrides", {}))
            for cat in cats:
                cat_map[cat] = dict(float_fields)
        elif not eid.present:
            for cat in cats:
                cat_overrides[cat] = dict(float_fields)


def _hf_layer_and_category_overrides(
    qmap: CheckpointQuantMap,
    *,
    native: str,
    expert_count_hint: int = 0,
) -> tuple[dict[str, dict[str, JsonValue]], dict[str, JsonValue], list[str]]:
    all_pats = tuple(r.pattern for r in qmap.rules) + tuple(qmap.ignored_modules)
    has_mla, has_kda, _ = infer_arch_flags_from_patterns(all_pats)
    cat_overrides: dict[str, dict[str, JsonValue]] = {}
    native_layers: dict[str, dict[str, JsonValue]] = {}
    partial_by_layer_cat: dict[tuple[int, str], dict[int, tuple[tuple[str, FrozenJsonValue], ...]]] = defaultdict(dict)
    expert_count_by_layer_cat: dict[tuple[int, str], int] = {}
    extra_exclusions: list[str] = []

    for rule in qmap.rules:
        if rule.pattern in {"*", "*.experts.*"}:
            continue
        scope = _infer_scope(rule.pattern)
        if scope != _ModelScope.TARGET.value:
            continue
        lid, eid = _extract_hf_pattern_coords(rule.pattern)
        cats = _classify_hf_target_categories(
            rule.pattern, has_mla=has_mla, has_kda=has_kda, allow_lm_head=True,
        )
        if not cats:
            continue
        is_float_rule = (
            str(rule.weight_dtype or "").strip().lower() in _FLOAT_DTYPE_TOKENS
            or rule.raw_tag.strip().upper() == ModelSlimQuantTag.FLOAT
        )
        if "lm_head" in cats and is_float_rule:
            cat_overrides.pop("lm_head", None)
            cats = tuple(c for c in cats if c != "lm_head")
            if not cats:
                continue
        fields = _override_fields_for_hf_rule(rule, native)
        if lid.present and eid.present:
            fkey = _freeze_fields_key(fields)
            for cat in cats:
                key = (lid.value, cat)
                partial_by_layer_cat[key][eid.value] = fkey
                expert_count_by_layer_cat[key] = max(expert_count_by_layer_cat.get(key, 0), expert_count_hint, eid.value + 1)
        elif lid.present:
            entry = native_layers.setdefault(str(lid.value), {"category_overrides": {}})
            for cat in cats:
                _optional_record(entry["category_overrides"])[cat] = dict(fields)
        else:
            for cat in cats:
                cat_overrides[cat] = dict(fields)

    _apply_ignored_modules_to_overrides(
        qmap.ignored_modules,
        has_mla=has_mla,
        has_kda=has_kda,
        native=native,
        cat_overrides=cat_overrides,
        native_layers=native_layers,
        extra_exclusions=extra_exclusions,
        partial_by_layer_cat=partial_by_layer_cat,
        expert_count_by_layer_cat=expert_count_by_layer_cat,
        expert_count_hint=expert_count_hint,
    )
    _attach_partial_expert_overrides(native_layers, partial_by_layer_cat, expert_count_by_layer_cat)
    _coalesce_dense_mlp_layer_overrides(
        native_layers,
        keep_children=frozenset(
            parent for parent, subs in _FFN_SUB_CAT_GROUPS if any(sub in cat_overrides for sub in subs)
        ),
    )
    layer_ov: JsonObject = {"native_layers": {key: value for key, value in native_layers.items()}} if native_layers else {}
    return cat_overrides, layer_ov, extra_exclusions


def _quant_spec_from_hf_map(
    qmap: CheckpointQuantMap,
    *,
    native: str,
    kv_override: str,
    index_override: str,
    checkpoint_url: str,
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    expert_count_hint: Slot[int] = EMPTY_SLOT,
) -> QuantSpec:
    default_rule = next((r for r in qmap.rules if r.pattern == "*"), None)
    expert_rule = next((r for r in qmap.rules if r.pattern == "*.experts.*"), None)
    target_cache_rule = qmap.cache_rule if qmap.cache_rule.scope == _ModelScope.TARGET.value else CacheQuantRule()
    kv_c, idx_c, idx_scale = _cache_dtypes_from_rule(target_cache_rule)
    kv_dtype = kv_override or kv_c or native
    index_dtype = index_override or idx_c or native
    if index_dtype not in {DTypeCode.INT8, _FormatAlias.FP8, DTypeCode.FP8_E4M3}:
        idx_scale = "none"
    elif index_dtype != idx_c or not idx_c or not target_cache_rule.index_scale_dtype:
        idx_scale = DTypeCode.FP8_E8M0 if index_dtype in {_FormatAlias.FP8, DTypeCode.FP8_E4M3} else DTypeCode.FP16

    if default_rule is not None:
        wb = (
            (int(default_rule.group_size[0]), int(default_rule.group_size[1]))
            if len(default_rule.group_size) == 2
            else (1, int(default_rule.group_size[0]) if default_rule.group_size else 1)
        )
        eb = int(expert_rule.group_size[-1]) if (expert_rule is not None and expert_rule.group_size) else int(wb[1])
        w_fmt = default_rule.weight_dtype or native
        a_fmt = default_rule.activation_dtype or native
        e_fmt = (expert_rule.weight_dtype if expert_rule is not None else w_fmt) or native
        s_fmt = default_rule.scale_dtype or (DTypeCode.FP8_E8M0 if w_fmt == DTypeCode.MXFP4 else DTypeCode.FP32)
        s_bytes = float(dtype_bytes(DTypeCode.FP8_E4M3 if s_fmt == DTypeCode.FP8_E8M0 else (s_fmt if s_fmt != _FormatAlias.NONE else DTypeCode.FP32)))
        act_is_low = a_fmt in _LOW_PRECISION_ACTIVATIONS
        act_group = int(wb[1]) if (act_is_low and w_fmt in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2, DTypeCode.MXFP4}) else 0
        act_scale = s_fmt if act_is_low else ""
        act_pack = MXFP_SCALE_PACK if (act_is_low and s_fmt == DTypeCode.FP8_E8M0) else 1
        w_sym = default_rule.symmetric.value_or(True)
    else:
        wb = (0, 0)
        eb = int(expert_rule.group_size[-1]) if (expert_rule is not None and expert_rule.group_size) else MXFP_GROUP_SIZE
        w_fmt = native
        a_fmt = native
        e_fmt = (expert_rule.weight_dtype if expert_rule is not None else native) or native
        s_fmt = "none"
        s_bytes = 0.0
        act_group = 0
        act_scale = ""
        act_pack = 1
        w_sym = True

    eff_expert_hint = (
        _extract_expert_count_hint(base_config)
        if not expert_count_hint.present else expert_count_hint.value
    )
    overrides, layer_overrides, extra_exclusions = _hf_layer_and_category_overrides(
        qmap, native=native, expert_count_hint=eff_expert_hint,
    )
    if expert_rule is not None and "routed_expert" not in overrides:
        exp_w = str(expert_rule.weight_dtype or "").strip().lower()
        if exp_w in _FLOAT_DTYPE_TOKENS:
            overrides["routed_expert"] = {
                "weight_format": expert_rule.weight_dtype,
                "activation_format": expert_rule.activation_dtype or expert_rule.weight_dtype,
            }
        else:
            overrides["routed_expert"] = _override_fields_for_hf_rule(expert_rule, native)

    exclusions = list(STANDARD_UNQUANTIZED_EXCLUSIONS) + extra_exclusions
    if "lm_head" in overrides:
        exclusions = [e for e in exclusions if e != "lm_head"]
    source_meta = {
        "quant_method": qmap.model_quant_type.lower(),
        "checkpoint": qmap.checkpoint_id,
        "ignored_modules": str(len(qmap.ignored_modules)),
        **({"index_dtype_source": "unspecified"} if (not index_override and not idx_c) else {}),
        **({"checkpoint_url": checkpoint_url} if checkpoint_url else {}),
    }
    return QuantSpec(
        name=qmap.model_quant_type or (default_rule.raw_tag if default_rule is not None else native),
        weight_format=w_fmt,
        activation_format=a_fmt,
        expert_weight_format=e_fmt,
        weight_block=wb,
        expert_block=eb,
        scale_format=s_fmt,
        scale_bytes=s_bytes,
        kv_dtype=kv_dtype,
        index_dtype=index_dtype,
        index_scale_dtype=idx_scale,
        exclusions=tuple(dict.fromkeys(exclusions, True)),
        activation_group_size=act_group,
        activation_scale_format=act_scale,
        activation_scale_pack=act_pack,
        category_overrides=category_overrides_from_mapping(overrides),
        layer_quant_overrides=layer_overrides_from_mapping(layer_overrides),
        native_format=native,
        weight_symmetric=w_sym,
        source=merge_source(source_meta),
        notes=(f"parsed from hf quantization_config ({qmap.checkpoint_id}): {qmap.model_quant_type}",),
    )


def _layer_arch_sets(qmap: CheckpointQuantMap) -> tuple[frozenset[int], frozenset[int]]:
    mla_layers: set[int] = set()
    kda_layers: set[int] = set()
    for rule in qmap.rules:
        if not rule.presence.present or rule.presence.value.scope != _ModelScope.TARGET.value or not rule.presence.value.layer_indices:
            continue
        parts = set(str(rule.pattern).lower().split("."))
        if parts & _MLA_EXACT_COMPONENTS:
            mla_layers.update(rule.presence.value.layer_indices)
        if parts & _KDA_EXACT_COMPONENTS:
            kda_layers.update(rule.presence.value.layer_indices)
    return frozenset(mla_layers), frozenset(kda_layers)


def _expert_counts_by_pattern_layer(
    qmap: CheckpointQuantMap,
) -> tuple[dict[tuple[ModelScope, str, int], int], dict[tuple[ModelScope, str], int]]:
    per_layer: dict[tuple[ModelScope, str, int], int] = {}
    fallback: dict[tuple[ModelScope, str], int] = {}
    for rule in qmap.rules:
        pres = rule.presence.value if rule.presence.present else None
        if pres is None or not pres.expert_indices:
            continue
        cnt = max(len(pres.expert_indices), max(pres.expert_indices) + 1)
        pkey = (pres.scope, rule.pattern)
        fallback[pkey] = max(fallback.get(pkey, 0), cnt)
        for lid in pres.layer_indices:
            lkey = (pres.scope, rule.pattern, int(lid))
            per_layer[lkey] = max(per_layer.get(lkey, 0), cnt)
    return per_layer, fallback


def _freeze_fields_key(fields: Mapping[str, JsonValue]) -> tuple[tuple[str, FrozenJsonValue], ...]:
    return tuple((key, freeze_json_pairs(value)) for key, value in sorted(fields.items()))


def _attach_partial_expert_overrides(
    native_layers: dict[str, dict[str, JsonValue]],
    partial_by_layer_cat: Mapping[tuple[int, str], Mapping[int, tuple[tuple[str, FrozenJsonValue], ...]]],
    expert_count_by_layer_cat: Mapping[tuple[int, str], int],
) -> None:
    for (layer_id, cat), exp_map in sorted(partial_by_layer_cat.items()):
        if not exp_map:
            continue
        grouped: dict[tuple[tuple[str, FrozenJsonValue], ...], list[int]] = defaultdict(list)
        for eid, fkey in sorted(exp_map.items()):
            grouped[fkey].append(eid)
        entries: list[JsonValue] = [
            {"expert_indices": [*sorted(eids)],
             "fields": {key: _unfreeze_json_value(value) for key, value in fkey}}
            for _, eids, fkey in sorted((eids[0], eids, fkey) for fkey, eids in grouped.items())
        ]
        count = max(expert_count_by_layer_cat.get((layer_id, cat), 0), max(exp_map) + 1)
        layer_entry = native_layers.setdefault(str(int(layer_id)), {"category_overrides": {}})
        cat_entry = dict(_optional_record(_optional_record(layer_entry["category_overrides"]).get(cat, JsonNull.NULL)))
        cat_entry["expert_quant_count"] = int(count)
        cat_entry["expert_quant_overrides"] = entries
        _optional_record(layer_entry["category_overrides"])[cat] = cat_entry


def _layer_quant_overrides_from_exceptions(
    qmap: CheckpointQuantMap, *, has_mla: bool, has_kda: bool, native: str,
    mla_layers: frozenset[int] = frozenset(), kda_layers: frozenset[int] = frozenset(),
    category_defaults: Mapping[str, str] = MappingProxyType({}),
    keep_dense_mlp_children: bool | frozenset[str] = False,
) -> dict[str, JsonValue]:
    """Project target-scope per-layer and partial-expert exceptions onto ``native_layers``."""
    per_layer_arch = bool(mla_layers or kda_layers)
    per_layer_counts, fallback_counts = _expert_counts_by_pattern_layer(qmap)
    native_layers: dict[str, dict[str, JsonValue]] = {}
    partial_by_layer_cat: dict[tuple[int, str], dict[int, tuple[tuple[str, FrozenJsonValue], ...]]] = defaultdict(dict)
    expert_count_by_layer_cat: dict[tuple[int, str], int] = {}

    if category_defaults:
        full_exc_lookup = {
            (exc.scope, exc.pattern, int(lid)): exc.raw_tag
            for exc in qmap.layer_exceptions
            if exc.scope == _ModelScope.TARGET.value and not exc.expert_indices
            for lid in exc.layer_indices
        }
        seen_coords: set[tuple[str, str, int]] = set()
        layer_cat_tags: dict[tuple[int, str], list[str]] = defaultdict(list)
        cats_memo: dict[tuple[str, bool, bool], tuple[str, ...]] = {}
        for rule in qmap.rules:
            pres = rule.presence.value if rule.presence.present else None
            if pres is None or pres.scope != _ModelScope.TARGET.value or not pres.layer_indices or rule.pattern.endswith(".quant_type"):
                continue
            pat = rule.pattern
            for layer_id in pres.layer_indices:
                coord = (pres.scope, pat, int(layer_id))
                seen_coords.add(coord)
                eff_tag = full_exc_lookup.get(coord, rule.raw_tag)
                l_mla = (layer_id in mla_layers) if per_layer_arch else has_mla
                l_kda = (layer_id in kda_layers) if per_layer_arch else has_kda
                ckey = (pat, l_mla, l_kda)
                cats_t = cats_memo.get(ckey)
                if cats_t is None:
                    cats_t = tuple(
                        cat for cat in classify_tensor_categories(pat, has_mla=l_mla, has_kda=l_kda)
                        if cat not in _SKIP_OVERRIDE_CATS
                    )
                    cats_memo[ckey] = cats_t
                for cat in cats_t:
                    layer_cat_tags[(int(layer_id), cat)].append(eff_tag)
        for coord, exc_tag in full_exc_lookup.items():
            if coord in seen_coords:
                continue
            _, pat, layer_id = coord
            l_mla = (layer_id in mla_layers) if per_layer_arch else has_mla
            l_kda = (layer_id in kda_layers) if per_layer_arch else has_kda
            ckey = (pat, l_mla, l_kda)
            cats_t = cats_memo.get(ckey)
            if cats_t is None:
                cats_t = tuple(
                    cat for cat in classify_tensor_categories(pat, has_mla=l_mla, has_kda=l_kda)
                    if cat not in _SKIP_OVERRIDE_CATS
                )
                cats_memo[ckey] = cats_t
            for cat in cats_t:
                layer_cat_tags[(int(layer_id), cat)].append(exc_tag)
        for (layer_id, cat), tags in sorted(layer_cat_tags.items()):
            layer_tag = _pick_category_majority_tag(tags)
            if category_defaults.get(cat) not in (None, layer_tag):
                entry = native_layers.setdefault(str(int(layer_id)), {"category_overrides": {}})
                _optional_record(entry["category_overrides"])[cat] = _override_fields_for_tag(layer_tag, native)

    if not qmap.layer_exceptions and not native_layers:
        return {}

    for exc in qmap.layer_exceptions:
        if exc.scope != _ModelScope.TARGET.value or not exc.layer_indices:
            continue
        if not exc.expert_indices and category_defaults:
            continue
        fields = _override_fields_for_tag(exc.raw_tag, native)
        fkey = _freeze_fields_key(fields)
        for layer_id in exc.layer_indices:
            l_mla = (layer_id in mla_layers) if per_layer_arch else has_mla
            l_kda = (layer_id in kda_layers) if per_layer_arch else has_kda
            cats = [
                cat for cat in classify_tensor_categories(exc.pattern, has_mla=l_mla, has_kda=l_kda)
                if cat not in _SKIP_OVERRIDE_CATS
            ]
            if not cats:
                continue
            if exc.expert_indices:
                pat_exp_count = per_layer_counts.get(
                    (exc.scope, exc.pattern, int(layer_id)),
                    fallback_counts.get((exc.scope, exc.pattern), 0),
                )
                for cat in cats:
                    key = (int(layer_id), cat)
                    for eid in exc.expert_indices:
                        partial_by_layer_cat[key][int(eid)] = fkey
                    needed = max(pat_exp_count, max(exc.expert_indices) + 1)
                    expert_count_by_layer_cat[key] = max(expert_count_by_layer_cat.get(key, 0), needed)
                continue
            entry = native_layers.setdefault(str(int(layer_id)), {"category_overrides": {}})
            cat_map = _optional_record(entry["category_overrides"])
            for cat in cats:
                cat_map[cat] = dict(fields)

    _attach_partial_expert_overrides(native_layers, partial_by_layer_cat, expert_count_by_layer_cat)
    _coalesce_dense_mlp_layer_overrides(native_layers, keep_children=keep_dense_mlp_children)
    return {"native_layers": {key: value for key, value in native_layers.items()}} if native_layers else {}


def _pick_category_majority_tag(tags: Sequence[str]) -> str:
    if tags and (len(tags) == 1 or tags.count(tags[0]) == len(tags)):
        return normalize_quant_tag_strict(tags[0])
    counts: dict[str, int] = {}
    for tag in tags:
        norm = normalize_quant_tag_strict(tag)
        counts[norm] = counts.get(norm, 0) + 1
    if not counts:
        return "FLOAT"
    return min((-count, tag == ModelSlimQuantTag.FLOAT, tag) for tag, count in counts.items())[2]


_ENGRAM_TABLE = re.compile(r"(?:^|\.)(?:ngram_embedding|ple_embedding)(?:\.(?:shard_\d+|\*|\d+))?$")


def _modelslim_engram_mode(qmap: CheckpointQuantMap) -> Slot[EngramStorageMode]:
    """Table quantization is independent of linear and attention cache defaults."""
    rules: tuple[TensorQuantRule | LayerQuantException, ...] = (*qmap.rules, *qmap.layer_exceptions)
    modes: set[EngramStorageMode] = set()
    for rule in rules:
        table = rule.pattern.removesuffix(".quant_type")
        if not _ENGRAM_TABLE.search(table) or _infer_scope(table) != _ModelScope.TARGET.value:
            continue
        tag = ModelSlimQuantTag.decode(rule.raw_tag)
        if tag is ModelSlimQuantTag.W8A8_MXFP8:
            modes.add(EngramStorageMode.DEVICE_MXFP8_E8M0)
        elif table != rule.pattern and (mode := tag.table_mode).present:
            modes.add(mode.value)
    if len(modes) > 1:
        raise ModelingError("checkpoint_engram_heterogeneous_storage")
    return Slot.of(modes.pop()) if modes else EMPTY_SLOT


def _collect_modelslim_category_tags(
    qmap: CheckpointQuantMap,
    *,
    has_mla: bool,
    has_kda: bool,
    mla_layers: frozenset[int],
    kda_layers: frozenset[int],
) -> dict[str, list[str]]:
    full_exc_lookup: dict[tuple[ModelScope, str, int], str] = {}
    for exc in qmap.layer_exceptions:
        if exc.expert_indices:
            continue
        for lid in exc.layer_indices:
            full_exc_lookup[(exc.scope, exc.pattern, int(lid))] = exc.raw_tag

    per_layer_arch = bool(mla_layers or kda_layers)
    cat_tags: dict[str, list[str]] = defaultdict(list)
    cats_memo: dict[tuple[str, bool, bool], tuple[str, ...]] = {}
    for rule in qmap.rules:
        if rule.pattern.endswith(".quant_type"):
            continue
        pat = rule.pattern
        pres = rule.presence.value if rule.presence.present else None
        if pres is not None and pres.scope == _ModelScope.TARGET.value and pres.layer_indices:
            for lid in pres.layer_indices:
                eff_tag = full_exc_lookup.get((pres.scope, pat, int(lid)), rule.raw_tag)
                l_mla = (lid in mla_layers) if per_layer_arch else has_mla
                l_kda = (lid in kda_layers) if per_layer_arch else has_kda
                ckey = (pat, l_mla, l_kda)
                cats_t = cats_memo.get(ckey)
                if cats_t is None:
                    cats_t = classify_tensor_categories(pat, has_mla=l_mla, has_kda=l_kda)
                    cats_memo[ckey] = cats_t
                for cat in cats_t:
                    cat_tags[cat].append(eff_tag)
            continue
        ckey = (pat, has_mla, has_kda)
        cats_t = cats_memo.get(ckey)
        if cats_t is None:
            cats_t = classify_tensor_categories(pat, has_mla=has_mla, has_kda=has_kda)
            cats_memo[ckey] = cats_t
        for cat in cats_t:
            cat_tags[cat].append(rule.raw_tag)
    return cat_tags


def _project_checkpoint_quant_spec(
    qmap: CheckpointQuantMap,
    native: str,
    expert_count_hint: int,
    kv_dtype_override: str,
    index_dtype_override: str,
    checkpoint_url: str,
) -> QuantSpec:
    """Bounded value-keyed projection over a frozen ``CheckpointQuantMap``.

    [Cohesive-Pipeline] Single-pass projection over checkpoint rules, layer exceptions, and cache tags.
    """
    if qmap.source_format == CheckpointSource.NATIVE.value:
        return QuantSpec(
            name=native, weight_format=native, activation_format=native,
            expert_weight_format=native, kv_dtype=kv_dtype_override or native,
            index_dtype=index_dtype_override or native, index_scale_dtype="none",
            exclusions=(), native_format=native,
            source=merge_source({
                "quantization": "none",
                "checkpoint": qmap.checkpoint_id,
                **({"index_dtype_source": "unspecified"} if not index_dtype_override else {}),
            }),
        )
    if qmap.source_format == CheckpointSource.HUGGING_FACE.value:
        return _quant_spec_from_hf_map(
            qmap, native=native, kv_override=kv_dtype_override,
            index_override=index_dtype_override, checkpoint_url=checkpoint_url,
            expert_count_hint=Slot.of(expert_count_hint),
        )

    has_mla, has_kda, _ = _arch_flags_for_checkpoint_map(qmap)
    mla_layers, kda_layers = _layer_arch_sets(qmap)
    cat_tags = _collect_modelslim_category_tags(
        qmap, has_mla=has_mla, has_kda=has_kda, mla_layers=mla_layers, kda_layers=kda_layers,
    )

    linear_pool = [
        t for c in (
            "attn.qkv", "attn.o", "mla.q_a", "mla.q_b", "mla.kv_a", "mla.o", "kda.q", "kda.k", "kda.v",
            "dense_mlp", *_DENSE_MLP_SUB_CATS, "shared_expert", *_SHARED_EXPERT_SUB_CATS, "latent_moe", "indexer_fp8",
        ) if c in cat_tags for t in cat_tags[c]
    ]
    expert_pool = list(cat_tags[_OverrideCategory.ROUTED_EXPERT]) if _OverrideCategory.ROUTED_EXPERT in cat_tags else []
    linear_tag = _pick_dominant_tag(linear_pool, _pick_dominant_tag(expert_pool, "FLOAT"))
    expert_tag = _pick_dominant_tag(expert_pool, linear_tag)
    lin_spec, exp_spec = TAG_SPEC_TABLE[linear_tag], TAG_SPEC_TABLE[expert_tag]

    exclusions = list(STANDARD_UNQUANTIZED_EXCLUSIONS)
    if "attn_res_proj" in cat_tags and any(
        normalize_quant_tag_strict(t) != ModelSlimQuantTag.FLOAT for t in cat_tags["attn_res_proj"]
    ):
        exclusions = [e for e in exclusions if e != "attn_res_proj"]
    if "lm_head" in cat_tags and _pick_category_majority_tag(cat_tags["lm_head"]) != ModelSlimQuantTag.FLOAT:
        exclusions = [e for e in exclusions if e != "lm_head"]
    for opt in ("mtp", "gdn", "shared_expert", "dense_mlp", "ple", "ple_proj", "ple_table"):
        if (opt not in exclusions and cat_tags.get(opt)
                and all(normalize_quant_tag_strict(t) == ModelSlimQuantTag.FLOAT for t in cat_tags[opt])):
            exclusions.append(opt)
    for parent, sub_cats in _FFN_SUB_CAT_GROUPS:
        all_tags = [t for c in (*sub_cats, parent) if c in cat_tags for t in cat_tags[c]]
        if parent not in exclusions and all_tags and all(normalize_quant_tag_strict(t) == ModelSlimQuantTag.FLOAT for t in all_tags):
            exclusions.append(parent)
    attn_tags = [tag for key in ("attn.qkv", "attn.o") if key in cat_tags for tag in cat_tags[key]]
    if attn_tags and all(normalize_quant_tag_strict(t) == ModelSlimQuantTag.FLOAT for t in attn_tags) and "attn" not in exclusions:
        exclusions.append("attn")

    overrides: dict[str, dict[str, JsonValue]] = {}
    category_defaults: dict[str, str] = {}
    handled_ffn_subs: set[str] = set()
    for parent, sub_cats in _FFN_SUB_CAT_GROUPS:
        sub_targets = {sub: _pick_category_majority_tag(cat_tags[sub]) for sub in sub_cats if cat_tags.get(sub)}
        handled_ffn_subs.update(sub_targets)
        if not sub_targets or parent in exclusions:
            continue
        parent_tag = _pick_category_majority_tag(list(sub_targets.values()))
        category_defaults[parent] = parent_tag
        if parent_tag != linear_tag:
            overrides[parent] = _override_fields_for_tag(parent_tag, native)
        for sub, sub_tag in sub_targets.items():
            category_defaults[sub] = sub_tag
            if all(normalize_quant_tag_strict(t) == ModelSlimQuantTag.FLOAT for t in cat_tags[sub]) and sub not in exclusions:
                exclusions.append(sub)
            if sub_tag != parent_tag:
                overrides[sub] = _override_fields_for_tag(sub_tag, native)
    skip = set(exclusions) | (set(_SKIP_OVERRIDE_CATS) - {"lm_head"}) | handled_ffn_subs
    for cat, tags_here in sorted(cat_tags.items()):
        if cat in skip:
            continue
        target = _pick_category_majority_tag(tags_here)
        category_defaults[cat] = target
        needs_override = (
            target != linear_tag
            or (cat == _OverrideCategory.ROUTED_EXPERT and exp_spec.weight_format in {DTypeCode.MXFP4, DTypeCode.INT4})
            or cat in {
                _OverrideCategory.LM_HEAD, _OverrideCategory.INDEXER_WK, _OverrideCategory.INDEXER_WEIGHTS,
                _OverrideCategory.INDEXER_WQ, _OverrideCategory.INDEXER_FP8,
            }
        )
        if needs_override:
            overrides[cat] = _override_fields_for_tag(target, native)

    target_cache_rule = qmap.cache_rule if qmap.cache_rule.scope == _ModelScope.TARGET.value else CacheQuantRule()
    kv_c, idx_c, idx_scale = _cache_dtypes_from_rule(target_cache_rule)
    kv_dtype = kv_dtype_override or kv_c or native
    index_from_kv = (
        not index_dtype_override and not idx_c and kv_dtype in {DTypeCode.INT8, _FormatAlias.FP8, DTypeCode.FP8_E4M3}
        and ModelSlimQuantTag.cache_tag(target_cache_rule.kv_tag) is not ModelSlimQuantTag.C8
    )
    index_unspecified = (not index_dtype_override and not idx_c and not index_from_kv)
    index_dtype = index_dtype_override or idx_c or (kv_dtype if index_from_kv else native)
    if index_dtype not in {DTypeCode.INT8, _FormatAlias.FP8, DTypeCode.FP8_E4M3}:
        idx_scale = "none"
    elif index_dtype != idx_c or not idx_c or not target_cache_rule.index_scale_dtype:
        idx_scale = DTypeCode.FP8_E8M0 if index_dtype in {_FormatAlias.FP8, DTypeCode.FP8_E4M3} else DTypeCode.FP16

    kv_tag = ModelSlimQuantTag.cache_tag(target_cache_rule.kv_tag)
    scoped_kv_tags = {
        ModelSlimQuantTag.cache_tag(tag) for _, tag in qmap.cache_rule.layer_scoped_kv
    }
    homogeneous_mxfp8_kv = (
        kv_tag is _MXFP8_KV_PACKET_TAG
        and kv_dtype in {_FormatAlias.FP8, DTypeCode.FP8_E4M3}
        and (not scoped_kv_tags or scoped_kv_tags == {_MXFP8_KV_PACKET_TAG})
    )
    kv_cache_tag = _MXFP8_KV_PACKET_TAG if homogeneous_mxfp8_kv else ""
    name = f"{linear_tag}+{expert_tag}" if (expert_tag != linear_tag and expert_tag != ModelSlimQuantTag.FLOAT) else linear_tag
    source_meta = {
        "quant_method": name.lower(),
        "linear_tag": linear_tag,
        "expert_tag": expert_tag,
        "pattern_entries": str(len(qmap.rules)),
        "layer_exceptions": str(len(qmap.layer_exceptions)),
        **({"kv_cache_tag": kv_cache_tag} if kv_cache_tag else {}),
        **({"index_dtype_source": "unspecified"} if index_unspecified else {}),
        **({"checkpoint": qmap.checkpoint_id} if qmap.checkpoint_id else {}),
        **({"checkpoint_url": checkpoint_url} if checkpoint_url else {}),
    }
    layer_overrides = _layer_quant_overrides_from_exceptions(
        qmap, has_mla=has_mla, has_kda=has_kda, native=native,
        mla_layers=mla_layers, kda_layers=kda_layers,
        category_defaults=category_defaults,
        keep_dense_mlp_children=frozenset(
            parent for parent, subs in _FFN_SUB_CAT_GROUPS if any(sub in overrides for sub in subs)
        ),
    )
    if qmap.ignored_modules:
        ign_native = {key: _optional_record(value) for key, value
                      in _CheckpointFields(layer_overrides).section("native_layers").items()}
        ign_partial: dict[tuple[int, str], dict[int, tuple[tuple[str, FrozenJsonValue], ...]]] = defaultdict(dict)
        ign_exp_cnt: dict[tuple[int, str], int] = {}
        ign_exclusions: list[str] = []
        _apply_ignored_modules_to_overrides(
            qmap.ignored_modules,
            has_mla=has_mla,
            has_kda=has_kda,
            native=native,
            cat_overrides=overrides,
            native_layers=ign_native,
            extra_exclusions=ign_exclusions,
            partial_by_layer_cat=ign_partial,
            expert_count_by_layer_cat=ign_exp_cnt,
            expert_count_hint=expert_count_hint,
        )
        _attach_partial_expert_overrides(ign_native, ign_partial, ign_exp_cnt)
        seen_exclusions = set(exclusions)
        for ex in ign_exclusions:
            if ex not in seen_exclusions:
                seen_exclusions.add(ex)
                exclusions.append(ex)
        if ign_native:
            layer_overrides["native_layers"] = {key: value for key, value in ign_native.items()}
    if not kv_dtype_override and target_cache_rule.layer_scoped_kv:
        for lid, ltag in target_cache_rule.layer_scoped_kv:
            l_kv_c, _, _ = _cache_dtypes_from_rule(CacheQuantRule(kv_tag=ltag))
            eff_l_kv = l_kv_c or native
            if eff_l_kv != kv_dtype:
                nl = _optional_record(layer_overrides.setdefault("native_layers", {}))
                _optional_record(nl.setdefault(str(int(lid)), {}))["kv_dtype"] = eff_l_kv
    if not index_dtype_override and target_cache_rule.layer_scoped_index:
        for lid, ltag in target_cache_rule.layer_scoped_index:
            _, l_idx_c, l_idx_scale = _cache_dtypes_from_rule(CacheQuantRule(index_tag=ltag))
            eff_l_idx = l_idx_c or native
            if eff_l_idx != index_dtype:
                nl = _optional_record(layer_overrides.setdefault("native_layers", {}))
                entry = _optional_record(nl.setdefault(str(int(lid)), {}))
                entry["index_dtype"] = eff_l_idx
                entry["index_scale_dtype"] = l_idx_scale if eff_l_idx in {DTypeCode.INT8, _FormatAlias.FP8, DTypeCode.FP8_E4M3} else "none"
    storage = _modelslim_engram_mode(qmap).value_or(EngramStorageMode.DEVICE_BF16)
    return storage.bind(QuantSpec(
        name=name,
        weight_format=lin_spec.weight_format if lin_spec.is_quantized else native,
        activation_format=lin_spec.activation_format if lin_spec.is_quantized else native,
        expert_weight_format=exp_spec.weight_format if exp_spec.is_quantized else native,
        weight_block=lin_spec.weight_block,
        expert_block=exp_spec.expert_block or lin_spec.expert_block or MXFP_GROUP_SIZE,
        scale_format=lin_spec.scale_format,
        scale_bytes=lin_spec.scale_bytes,
        kv_dtype=kv_dtype,
        index_dtype=index_dtype,
        index_scale_dtype=idx_scale,
        exclusions=tuple(exclusions),
        activation_group_size=wire_integer(lin_spec.activation_group_size, "invalid_activation_group_size"),
        activation_scale_format=str(lin_spec.activation_scale_format),
        activation_scale_pack=wire_integer(lin_spec.activation_scale_pack, "invalid_activation_scale_pack"),
        category_overrides=category_overrides_from_mapping(overrides),
        layer_quant_overrides=layer_overrides_from_mapping(layer_overrides),
        native_format=native,
        runtime_weight_scale_format=str(lin_spec.runtime_weight_scale_format),
        runtime_weight_scale_bytes=wire_number(lin_spec.runtime_weight_scale_bytes, "invalid_runtime_weight_scale_bytes"),
        runtime_activation_scale_format=str(lin_spec.runtime_activation_scale_format),
        runtime_int8_weight_metadata=str(lin_spec.runtime_int8_weight_metadata),
        source=merge_source(source_meta),
        notes=(
            f"parsed from checkpoint map ({len(qmap.rules)} rules, "
            f"{len(qmap.layer_exceptions)} layer exceptions): "
            f"linear={linear_tag}, expert={expert_tag}, kv={kv_dtype}",
        ),
    ))


def _cached_checkpoint_quant_spec(
    checkpoint: _CheckpointIdentity, native: str, expert_count_hint: int,
    kv_dtype_override: str, index_dtype_override: str, checkpoint_url: str,
) -> QuantSpec:
    return _project_checkpoint_quant_spec(
        checkpoint.value, native, expert_count_hint, kv_dtype_override, index_dtype_override, checkpoint_url,
    )


_quant_spec_from_checkpoint_map_cached: Callable[[_CheckpointIdentity, str, int, str, str, str], QuantSpec] = (
    lru_cache(QUANT_MAP_CACHE_MAXSIZE)(_cached_checkpoint_quant_spec)
)


# Serving defaults declared by the checkpoint's deployment recipe, keyed by repo.
# GLM5.md uses FP8 KV and index storage with the 950DT W4A4C8 checkpoint.
_REPO_SERVING_KV_DEFAULTS = MappingProxyType({"eco-tech/glm-5.1-w4a4c8-mxfp4": "fp8"})


def quant_spec_from_checkpoint_map(
    qmap: CheckpointQuantMap,
    *,
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    kv_dtype_override: str = "",
    index_dtype_override: str = "",
    checkpoint_url: str = "",
) -> QuantSpec:
    """Project a lossless ``CheckpointQuantMap`` into an effective ``QuantSpec``."""
    if not (kv_dtype_override or qmap.cache_rule.kv_tag or qmap.cache_rule.layer_scoped_kv):
        kv_dtype_override = _REPO_SERVING_KV_DEFAULTS.get(qmap.checkpoint_id.casefold(), "")
    native = _require_native_float_dtype(
        _extract_native_float_dtype(base_config)
        or qmap.native_float_dtype
        or _curated_model_native_dtype(qmap.checkpoint_id.casefold()),
        checkpoint_id=qmap.checkpoint_id,
    )
    expert_count_hint = _extract_expert_count_hint(base_config) if base_config is not None else 0
    return _quant_spec_from_checkpoint_map_cached(
        _CheckpointIdentity(id(qmap), qmap), native, expert_count_hint,
        kv_dtype_override, index_dtype_override, checkpoint_url,
    )


__all__ = (
    "CURATED_CHECKPOINTS_SCHEMA",
    "CheckpointManifest",
    "DEFAULT_STREAM_CHUNK_BYTES",
    "EngramStorageMode",
    "LocalCheckpointQuant",
    "ModelSlimQuantTag",
    "read_local_checkpoint_quant",
    "KNOWN_MODELSLIM_CACHE_TAGS",
    "KNOWN_MODELSLIM_TAGS_UPPER",
    "KNOWN_MODELSLIM_WEIGHT_TAGS",
    "STANDARD_UNQUANTIZED_EXCLUSIONS",
    "TAG_ALIASES",
    "TAG_SPEC_TABLE",
    "bits_per_elem",
    "checkpoint_obligation_ledger",
    "classify_tensor_categories",
    "curated_weight_pattern_map",
    "decode_int_ranges",
    "deserialize_curated_entry",
    "encode_int_ranges",
    "exact_tensor_bits",
    "infer_arch_flags_from_patterns",
    "iter_json_object_items",
    "list_curated_checkpoint_ids",
    "lookup_curated_checkpoint",
    "normalize_quant_tag_strict",
    "quant_spec_from_checkpoint_map",
    "read_checkpoint_quant_map",
    "read_hf_quantization_config",
    "read_modelslim_description_file",
    "read_modelslim_description_mapping",
    "read_safetensors_header",
    "resolve_checkpoint_tensor_tag",
    "serialize_curated_entry",
)
