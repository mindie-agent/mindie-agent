# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""1:1 vLLM-Ascend quantization instantiation, shard packing, and CacheStateABI builder.

[Role] Mirror upstream ``vllm-ascend`` quantization instantiation strictly via
  structural ``ModelSpec`` / ``LayerPlan`` fields and ``CheckpointQuantMap``:
  - strict Homogeneous Shard-Packing Law across all experts,
  - runtime-only ``PreparedWeightSpec`` materializations,
  - exact per-native-layer typed ``CacheStateABI`` for KV, Indexer, and
    recurrent/PLE/Engram state.
[Invariants] Zero per-model-name executable branches (AG014). Zero silent BF16
  or FLOAT fallbacks, zero ``BF16 -> fp16`` coercions, zero expert-0-only
  sampling, zero heterogeneous gate/up ``FLOAT`` downgrades. Unknown non-empty
  checkpoint tags raise ``ModelingError("unknown_checkpoint_quant_tag:...")``.
  A2/A3 never admit MXFP/FP8 weights or FP8 KV cache, and reject INT8 KV on
  window-compressed MLA. Zero imports from ``mindie_sim.export`` or
  ``mindie_sim.compose`` (AG010).
[Timeouts & Locks] Pure in-memory resolution over immutable descriptors; no I/O
  or locks.
[Side-Effect Policy] Returns frozen ``RuntimeQuantPlan`` records; zero input
  mutation.
"""
from __future__ import annotations

import fnmatch
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from threading import Lock
from types import MappingProxyType

from mindie_agent.contracts.stage_e_admission import (
    UNSUPPORTED_EFFECTIVE_QUANT_CLASSES,
    is_supported_effective_quant_class,
)
from mindie_agent.sim.catalog.cache import layer_stage_map
from mindie_agent.sim.catalog.cache_format import (
    EXPONENT_SCALE_TYPES as MQSMLA_EXPONENT_SCALES,
)
from mindie_agent.sim.catalog.cache_format import (
    HEAD_WIDTH as MQSMLA_HEAD_WIDTH,
)
from mindie_agent.sim.catalog.cache_format import (
    MODE_PADDING as MQSMLA_MODE_PADDING,
)
from mindie_agent.sim.catalog.cache_format import (
    NATIVE_GROUP as MQSMLA_NATIVE_GROUP,
)
from mindie_agent.sim.catalog.cache_format import (
    ROPE_WIDTH as MQSMLA_ROPE_WIDTH,
)
from mindie_agent.sim.catalog.cache_format import (
    _resolve_index_cache_format,
    _row_planes_from_format,
    cache_format,
)
from mindie_agent.sim.catalog.cache_pools import (
    REGIME_ALIASED_WINDOW_COMPRESSED,
    resolve_pool_allocator_contract,
)
from mindie_agent.sim.catalog.cache_traits import kv_producer_dtype
from mindie_agent.sim.catalog.context_parallel import dcp_indexer_sharded, layer_dcp_factors
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans as _catalog_draft_layer_plans
from mindie_agent.sim.catalog.draft_spec import (
    draft_compatible_with_spec_method,
    effective_draft_context_cap,
)
from mindie_agent.sim.catalog.hf_config import exact_quant_format
from mindie_agent.sim.catalog.npu_checkpoints import DENSE_C8_NZ_D0, dense_c8_channel_quantization
from mindie_agent.sim.catalog.quant import apply_layer_quant_override, resolve_auto_va_quant
from mindie_agent.sim.catalog.recurrent_cache import (
    gdn_checkpoint_eligible,
    gdn_workspace_shape,
    resolve_recurrent_dtypes,
)
from mindie_agent.sim.catalog.speculative_state import speculative_state_plan
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code, parse_optional_dtype_code
from mindie_agent.sim.ir.domain_types import ResourceKey
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec, StorageLayoutKind
from mindie_agent.sim.ir.op_contracts import WeightQuantContract
from mindie_agent.sim.ir.op_enums import parse_deployment_role, parse_execution_phase
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import (
    QUANT_MAP_INDEX_CACHE_MAX,
    CacheQuantRule,
    CheckpointOrigin,
    CheckpointQuantMap,
    ModelScope,
    QuantRuleIndex,
    TensorQuantRule,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import WireEncoder, is_wire_null, project_json, wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    CacheRegionFormatSpec,
    DraftSpec,
    LayerSequence,
    ModelCachePolicy,
)
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec, local_kv_heads
from mindie_agent.sim.schema.stack import (
    INDEX_KERNEL_BLOCK_ALIGN,
    INDEX_KERNEL_BLOCK_MAX,
    CachePlacementRule,
    CachePlaneABI,
    CacheStateABI,
    PreparedWeightSpec,
    ResolvedStackOptions,
    RuntimeQuantPlan,
    TokenOwnershipAxis,
    resolve_checkpoint_cache_abis,
    validate_index_cache_page_geometry,
)

from ..protocol import stack_partition
from .checkpoint_registry import (
    QUANT_MODEL_PREFIX_MAPPINGS,
    QUANT_MODEL_SUBSTR_MAPPINGS,
    expand_checkpoint_tensor_paths,
)
from .profiles import (
    A2_A3_INT_ONLY_FAMILIES,
    C8_KV_TAGS,
    VLLM_ASCEND_STACK_ID,
    normalize_hw_family,
    resolve_model_type,
)
from .speculative import (
    DEFAULT_MAX_NUM_SEQS,
    ZERO_NEURAL_DRAFT_METHODS,
    RecoverSsmKvTransfer,
    list_speculative_companions,
    resolve_speculative_companion,
    validate_recover_ssm_eligibility,
)

#: Upstream ``packed_modules_mapping`` + ``UPDATED_PACKED_MODULES_MAPPING``.
UPDATED_PACKED_MODULES_MAPPING: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkvz_proj": ("in_proj_qkv", "in_proj_z"),
    "fused_ba_proj": ("in_proj_b", "in_proj_a"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    "in_proj_qkv": ("q_proj", "k_proj", "v_proj"),
    "fused_bfg_proj": ("b_proj", "f_a_proj", "g_proj"),
    "fused_bfg_a_proj": ("b_proj", "f_a_proj", "g_a_proj"),
    "fused_qkvbfg_a_proj": ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"),
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
    "wk_weights_proj": ("wk", "weights_proj"),
    "index_qk_proj": ("index_q_proj", "index_k_proj"),
})

#: Constructor ``quant_config=None`` unquantized modules in ``vllm-ascend``.
CONSTRUCTOR_UNQUANTIZED_ROLES: frozenset[str] = frozenset({
    "rmsnorm",
    "layernorm",
    "input_layernorm",
    "post_attention_layernorm",
    "embed_tokens",
    "vocab_parallel_embedding",
    "lm_head",
    "mlp.gate",
    "gate",
    "self_attention_res_proj",
    "mlp_res_proj",
    "output_attn_res_proj",
    "conv1d",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "hyper_connection.pre_proj",
    "hyper_connection.post_proj",
    "ple.conv1d",
    "engram.embed",
    "mla.kv_b_proj",
    "eh_proj",
})

MXFP_GROUP_SIZE = 32
W4A8_DEFAULT_GROUP_SIZE = 128
FP8_DEFAULT_BLOCK_SIZE = 128
DEFAULT_KV_BLOCK_SIZE = 128
#: Mounted ``vllm_ascend/attention/indexer.py`` (``AscendSFAIndexerBackend``)
#: backend-selected index kernel page size and ``dsa_v1.py`` V1-aligned options.
VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE = 128
VLLM_ASCEND_SFA_KERNEL_BLOCK_SIZE = 128
VLLM_ASCEND_SUPPORTED_INDEX_KERNEL_BLOCK_SIZES: tuple[int, ...] = (16, 32, 64, 128)
DEFAULT_CONV_KERNEL_SIZE = 4

NZ_K_ALIGN = 16
NZ_N_ALIGN = 64
INT4_PACKED_PER_BYTE = 2
SCALE_BYTES_E8M0 = 1
SCALE_BYTES_FP16 = 2
SCALE_BYTES_FP32 = 4

MXFP_KV_SCALE_GROUP_SIZE = 64
MXFP_KV_SCALE_VALUES_PER_GROUP = 2
MXFP_KV_NZ_DIM_FRAG = 32
MXFP_K_SCALE_NZ_TOKEN_FRAG = 16
MXFP_V_SCALE_NZ_DIM_FRAG = 16

W8A16_WEIGHT_BITS = 8
_EXPERT_ID_RE = re.compile(r"\bexperts\.(\d+)\.")

_MXFP8_TAGS = frozenset({"W8A8_MXFP8", "MXFP8", "MX_FP8", "W8A8_MXFP", "MXFP8_DYNAMIC"})
_MXFP4_W4A8_TAGS = frozenset({
    "W4A8_MXFP", "W4A8_MXFP4", "W4A8_MXFP4_DYNAMIC",
    "MXFP4", "MX_FP4", "FP4", "QUARK_MXFP4",
})
_MXFP4_W4A4_TAGS = frozenset({"W4A4_MXFP4", "W4A4_MXFP"})
_FP8_TAGS = frozenset({"FP8", "FP8_DYNAMIC", "W8A8_FP8", "FP8_E4M3", "FP8_E5M2", "QUARK_FP8"})
_W8A8_DYNAMIC_TAGS = frozenset({
    "W8A8_DYNAMIC", "W8A8D", "W8A8_INT8", "INT8_DYNAMIC", "INT8_SYM", "QUARK_INT8",
})
_W8A8_STATIC_TAGS = frozenset({"W8A8", "W8A8_STATIC", "INT8"})
_W8A8_MIX_TAGS = frozenset({"W8A8_MIX", "W8A8_PDMIX"})
_W4A8_TAGS = frozenset({
    "W4A8_DYNAMIC", "W4A8", "W4A8_COMPRESSED", "INT4",
})
_FLATQUANT_TAGS = frozenset({"W4A4_FLATQUANT_DYNAMIC", "FLATQUANT", "ACLNNFLATQUANTV2"})
_W4A4_INT_TAGS = frozenset({"W4A4_DYNAMIC", "W4A4"}) | _FLATQUANT_TAGS
_W8A16_TAGS = frozenset({"W8A16", "W8A16_DYNAMIC", "W8A16_AWQ", "W8A16_GPTQ"})
_W4A16_TAGS = frozenset({
    "W4A16", "W4A16_DYNAMIC", "W4A16_AWQ", "W4A16_GPTQ", "W4A16_COMPRESSED",
})

_MXFP8_KV_TAGS = frozenset({
    "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
    "MXFP8_KV",
    "MXFP8_PER_CHANNEL",
})
_MLA_FP8_KV_TAGS = frozenset({"FP8", "FP8_E4M3", "FP8_DYNAMIC", "MXFP8", "MXFP8_DYNAMIC", "W8A8_MXFP8"})
_NATIVE_KV_TAGS = frozenset({"", "AUTO", "NONE", "FLOAT", "BF16", "BFLOAT16", "FP16", "FLOAT16"})
_TURBOQUANT_KV_DTYPE = "turboquant_4bit_nc"
_TURBOQUANT_V4_ROW_BYTES = 258
_TURBOQUANT_SFA_ROW_BYTES = 386
_AUTO_INDEX_TAGS = frozenset({"", "auto", "none"})
_FP8_INDEX_TAGS = frozenset({"fp8", "fp8_e4m3", "fp8_dynamic", "mxfp8", "mxfp8_dynamic"})
_INT8_INDEX_TAGS = frozenset({"int8", "c8", "int8_dynamic", "int8_sym"})
_FAQUANT_BUFFER_TOKENS = ("fa_q", "fa_k", "fa_v", "faquant", "fakquant")

_FLOAT_DTYPE_CANON: Mapping[str, str] = MappingProxyType({
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float16": "fp16",
    "fp16": "fp16",
    "float32": "fp32",
    "fp32": "fp32",
})

_PROJECTION_PRESET_TAGS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "fp8_experts": ("FLOAT", "FP8_DYNAMIC"),
    "mxfp8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "w8a8_mxfp8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "w8a8_mxfp": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "mxfp8_mxfp4": ("W8A8_MXFP8", "W4A8_MXFP"),
    "mxfp4_routed_only": ("FLOAT", "W4A8_MXFP"),
    "mxfp4_all": ("W4A8_MXFP", "W4A8_MXFP"),
    "mxfp4": ("W4A8_MXFP", "W4A8_MXFP"),
    "w4a8_mxfp": ("W8A8_MXFP8", "W4A8_MXFP"),
    "w4a4_mxfp4": ("W4A4_MXFP4", "W4A4_MXFP4"),
    "w4a4": ("W4A4_FLATQUANT_DYNAMIC", "W4A4_FLATQUANT_DYNAMIC"),
    "w4a4_dynamic": ("W4A4_DYNAMIC", "W4A4_DYNAMIC"),
    "w4a4_flatquant_dynamic": ("W4A4_FLATQUANT_DYNAMIC", "W4A4_FLATQUANT_DYNAMIC"),
    "nvfp4": ("NVFP4", "NVFP4"),
    "fp8": ("FP8_DYNAMIC", "FP8_DYNAMIC"),
    "fp8_dynamic": ("FP8_DYNAMIC", "FP8_DYNAMIC"),
    "w8a8": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "w8a8c8": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "int8": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "w8a8_dynamic": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "w8a8_static": ("W8A8", "W8A8"),
    "w8a8_mix": ("W8A8_MIX", "W8A8_DYNAMIC"),
    "w8a16": ("W8A16", "W8A16"),
    "w4a8": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "w4a8_dynamic": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "bf16": ("FLOAT", "FLOAT"),
    "fp16": ("FLOAT", "FLOAT"),
    "fp32": ("FLOAT", "FLOAT"),
    "none": ("FLOAT", "FLOAT"),
})


def _ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ModelingError(f"invalid_scale_group_extent:{denominator}")
    return max(1, (int(numerator) + int(denominator) - 1) // int(denominator))


def _validate_native_float_dtype(raw: str) -> str:
    norm = str(raw or "").strip().lower()
    canon = _FLOAT_DTYPE_CANON.get(norm)
    if canon is None:
        raise ModelingError(f"native_float_dtype_invalid:{raw!r}")
    return canon


def _normalize_native_float(checkpoint: CheckpointQuantMap, model: ModelSpec) -> str:
    if str(checkpoint.native_float_dtype or "").strip():
        return _validate_native_float_dtype(checkpoint.native_float_dtype)
    for cand in (model.activation_dtype, model.weight_dtype):
        text = str(cand or "").strip().lower()
        if text in _FLOAT_DTYPE_CANON:
            return _FLOAT_DTYPE_CANON[text]
    raise ModelingError(
        f"native_float_dtype_missing:checkpoint={checkpoint.provenance.checkpoint_id}:model={model.name}"
    )


def _normalize_scale_dtype(raw: str, *, default_dtype: str = "fp32") -> tuple[str, int]:
    norm = str(raw or "").strip().lower()
    if not norm:
        norm = default_dtype
    if norm in {"e8m0", "fp8_e8m0"}:
        return "e8m0", SCALE_BYTES_E8M0
    if norm in {"bf16", "bfloat16"}:
        return "bf16", SCALE_BYTES_FP16
    if norm in {"fp16", "float16"}:
        return "fp16", SCALE_BYTES_FP16
    if norm in {"fp32", "float32"}:
        return "fp32", SCALE_BYTES_FP32
    raise ModelingError(f"unknown_cache_scale_dtype:{raw!r}")


def _numeric_option(options: Mapping[str, JsonValue], key: str, default: int) -> int:
    value = options.get(key, JsonNull.NULL)
    return wire_integer(value, key) if value and not is_wire_null(value) else default


def _effective_option_map(options: ResolvedStackOptions) -> JsonObject:
    runtime_cache_keys = {
        "stack_extra_config", "gdn_internal_prefill_checkpoints", "mamba_cache_dtype", "mamba_ssm_cache_dtype",
        "mamba_cache_mode", "enable_prefix_caching", "use_ubatching", "kv_transfer_config",
        "use_eagle_block_drop", "num_hash_lookahead_tokens",
        "fp8_mode", "enable_stochastic_rounding",
    }
    requested_cache = {key: value for key, value in options.requested_mechanisms if key in runtime_cache_keys}
    return {key: project_json(value) for key, value in (*requested_cache.items(), *options.effective_mechanisms)}


def _is_ple_engram(model: ModelSpec, plan: LayerPlan) -> bool:
    if not plan.engram:
        return False
    if int(plan.conv_kernel or 0) > 0:
        return True
    src = model.engram.value.source if model.engram.present else ()
    return any(str(k).startswith("ple_") for k, _ in src)


def _is_window_compressed_mla(plan: LayerPlan) -> bool:
    return bool(
        str(plan.attention or "").lower() == "mla"
        and (
            str(plan.mla_variant or "").lower() == "latent_mqa"
            or (int(plan.window or 0) > 0 and (bool(plan.owns_long_kv) or int(plan.compress_ratio or 1) > 1))
        )
    )


def _guard_a5_only(hw: str, method: str, tag: str) -> None:
    if hw in A2_A3_INT_ONLY_FAMILIES:
        raise ModelingError(
            f"hw_isa_incompatible:{hw}:linear_method={method}:tag={tag}:"
            "A2/A3 supports INT8/INT4 quantization only"
        )


def _w4a8_nz_eligible(*, is_moe: bool, use_nz: bool, k_dim: int, n_dim: int) -> bool:
    if is_moe:
        return True
    if not use_nz:
        return False
    if k_dim > 0 and n_dim > 0:
        return (k_dim % NZ_K_ALIGN == 0) and (n_dim % NZ_N_ALIGN == 0)
    return True


def _dense_float_abi(dtype: str) -> TensorPrecisionABI:
    return TensorPrecisionABI(
        linear_method="dense",
        input_dtype=dtype,
        weight_dtype=dtype,
        output_dtype=dtype,
        compute_dtype=dtype,
        accum_dtype="fp32",
        weight_layout="ND",
    )


def _resolve_a5_fp_tag_to_abi(
    tag: str, *, hw: str, nat: str, use_nz: bool = False, group_size: Slot[tuple[int, ...]],
) -> Slot[TensorPrecisionABI]:
    if tag == "NVFP4":
        _guard_a5_only(hw, "nvfp4", tag)
        if group_size.present and group_size.value != (1, 16):
            raise ModelingError("nvfp4_requires_group_16")
        return Slot.of(TensorPrecisionABI(
            linear_method="none", input_dtype="fp4_e2m1", weight_dtype="fp4_e2m1",
            output_dtype=nat, compute_dtype="fp4_e2m1", weight_block=(1, 16),
            weight_scale_dtype="fp8_e4m3", weight_scale_bytes=1, act_group_size=16,
            act_scale_dtype="fp8_e4m3", weight_quant=WeightQuantContract(second_level_scale_bits=Slot.of(32)),
        ))
    if tag in _MXFP8_TAGS:
        _guard_a5_only(hw, "mx_fp8", tag)
        blk = group_size.value_or((1, MXFP_GROUP_SIZE))
        return Slot.of(TensorPrecisionABI(
            linear_method="mx_fp8",
            input_dtype="fp8_e4m3",
            weight_dtype="fp8_e4m3",
            output_dtype=nat,
            compute_dtype="fp8_e4m3",
            accum_dtype="fp32",
            weight_layout="FRACTAL_NZ" if use_nz else "ND",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=SCALE_BYTES_E8M0,
            act_group_size=MXFP_GROUP_SIZE,
            act_scale_dtype="e8m0",
            act_scale_pack="paired_e8m0",
        ))
    if tag in _MXFP4_W4A8_TAGS or tag in _MXFP4_W4A4_TAGS:
        _guard_a5_only(hw, "mx_fp4", tag)
        blk = group_size.value_or((1, MXFP_GROUP_SIZE))
        in_dtype = "fp4_e2m1" if tag in _MXFP4_W4A4_TAGS else "fp8_e4m3"
        return Slot.of(TensorPrecisionABI(
            linear_method="mx_fp4",
            input_dtype=in_dtype,
            weight_dtype="fp4_e2m1",
            output_dtype=nat,
            compute_dtype="fp4_e2m1",
            accum_dtype="fp32",
            weight_layout="ND",
            weight_block=blk,
            weight_scale_dtype="e8m0",
            weight_scale_bytes=SCALE_BYTES_E8M0,
            weight_quant=WeightQuantContract(packed_fp4_per_byte=Slot.of(INT4_PACKED_PER_BYTE)),
            act_group_size=MXFP_GROUP_SIZE,
            act_scale_dtype="e8m0",
            act_scale_pack="paired_e8m0",
        ))
    if tag in _FP8_TAGS:
        _guard_a5_only(hw, "fp8", tag)
        blk = group_size.value_or((FP8_DEFAULT_BLOCK_SIZE, FP8_DEFAULT_BLOCK_SIZE))
        fp8_dt = "fp8_e5m2" if tag == "FP8_E5M2" else "fp8_e4m3"
        return Slot.of(TensorPrecisionABI(
            linear_method="fp8",
            input_dtype=fp8_dt,
            weight_dtype=fp8_dt,
            output_dtype=nat,
            compute_dtype=fp8_dt,
            accum_dtype="fp32",
            weight_layout="ND",
            weight_block=blk,
            weight_scale_dtype="fp32",
            weight_scale_bytes=SCALE_BYTES_FP32,
            act_group_size=FP8_DEFAULT_BLOCK_SIZE,
            act_scale_dtype="fp32",
        ))
    return EMPTY_SLOT


def _resolve_int_tag_to_abi(
    tag: str,
    *,
    nat: str,
    phase: str,
    role: str,
    is_moe: bool,
    use_nz: bool,
    k_dim: int,
    n_dim: int,
    group_size: Slot[tuple[int, ...]],
) -> Slot[TensorPrecisionABI]:
    if tag in _W8A8_DYNAMIC_TAGS or tag in _W8A8_STATIC_TAGS or tag in _W8A8_MIX_TAGS:
        if tag in _W8A8_MIX_TAGS:
            dyn = role.strip().lower() != "pd_decode"
            weight_quant = WeightQuantContract(
                dynamic_act=Slot.of(dyn),
                quant_mode=Slot.of("pdmix_prefill_dynamic" if dyn else "pdmix_decode_static"),
            )
        elif tag in _W8A8_STATIC_TAGS:
            weight_quant = WeightQuantContract(dynamic_act=Slot.of(False), quant_mode=Slot.of("static"))
        else:
            weight_quant = WeightQuantContract(dynamic_act=Slot.of(True))
        return Slot.of(TensorPrecisionABI(
            linear_method="w8a8",
            input_dtype="int8",
            weight_dtype="int8",
            output_dtype=nat,
            compute_dtype="int8",
            accum_dtype="int32",
            weight_layout="FRACTAL_NZ" if use_nz else "ND",
            weight_scale_dtype="fp32",
            weight_scale_bytes=SCALE_BYTES_FP32,
            weight_quant=weight_quant,
            act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token" if weight_quant.dynamic_act.value_or(True) else "static_per_tensor",
        ))
    if tag in _W4A4_INT_TAGS:
        blk = group_size.value_or((1, W4A8_DEFAULT_GROUP_SIZE))
        return Slot.of(TensorPrecisionABI(
            linear_method="w4a4_laos",
            input_dtype="int4",
            weight_dtype="int4",
            output_dtype=nat,
            compute_dtype="int4",
            accum_dtype="int32",
            weight_layout="ND",
            weight_block=blk,
            weight_scale_dtype="fp32",
            weight_scale_bytes=SCALE_BYTES_FP32,
            weight_quant=WeightQuantContract(
                packed_int4_per_byte=Slot.of(INT4_PACKED_PER_BYTE), dynamic_act=Slot.of(True),
            ),
            act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token",
        ))
    if tag in _W4A8_TAGS:
        nz_active = _w4a8_nz_eligible(is_moe=is_moe, use_nz=use_nz, k_dim=k_dim, n_dim=n_dim)
        blk = group_size.value_or((1, W4A8_DEFAULT_GROUP_SIZE))
        return Slot.of(TensorPrecisionABI(
            linear_method="w4a8",
            input_dtype="int8",
            weight_dtype="int4",
            output_dtype=nat,
            compute_dtype="int4",
            accum_dtype="int32",
            weight_layout="FRACTAL_NZ" if nz_active else "ND",
            weight_block=blk,
            weight_scale_dtype="fp32",
            weight_scale_bytes=SCALE_BYTES_FP32,
            weight_quant=WeightQuantContract(
                packed_int4_per_byte=Slot.of(INT4_PACKED_PER_BYTE), msd_scale_bias=Slot.of(True),
            ),
            act_scale_dtype="fp32",
        ))
    if tag in _W8A16_TAGS:
        return Slot.of(TensorPrecisionABI(
            linear_method="w8a16",
            input_dtype=nat,
            weight_dtype="int8",
            output_dtype=nat,
            compute_dtype=nat,
            accum_dtype="fp32",
            weight_layout="FRACTAL_NZ" if use_nz else "ND",
            weight_scale_dtype=nat,
            weight_scale_bytes=SCALE_BYTES_FP16,
            weight_quant=WeightQuantContract(weight_only_bits=Slot.of(W8A16_WEIGHT_BITS)),
            weight_offset_dtype=nat,
        ))
    if tag in _W4A16_TAGS:
        blk = group_size.value_or((1, W4A8_DEFAULT_GROUP_SIZE))
        return Slot.of(TensorPrecisionABI(
            linear_method="w4a16",
            input_dtype=nat,
            weight_dtype="int4",
            output_dtype=nat,
            compute_dtype=nat,
            accum_dtype="fp32",
            weight_layout="FRACTAL_NZ" if use_nz else "ND",
            weight_block=blk,
            weight_scale_dtype=nat,
            weight_scale_bytes=SCALE_BYTES_FP16,
            weight_quant=WeightQuantContract(packed_int4_per_byte=Slot.of(INT4_PACKED_PER_BYTE)),
            weight_offset_dtype=nat,
        ))
    return EMPTY_SLOT


def map_quant_prefix(model_type: str, tensor_path: str) -> tuple[str, ...]:
    """Generate checkpoint lookup candidates via declarative ``checkpoint_registry`` tables."""
    return expand_checkpoint_tensor_paths(tensor_path, model_type)


def _apply_typed_rule_overrides(
    abi: TensorPrecisionABI, matched_rule: Slot[TensorQuantRule],
) -> TensorPrecisionABI:
    """Honor explicit typed weight/activation/scale dtypes declared on a ``TensorQuantRule``."""
    if not matched_rule.present:
        return abi
    rule = matched_rule.value
    w_dt = str(rule.weight_dtype or "").strip().lower()
    a_dt = str(rule.activation_dtype or "").strip().lower()
    if abi.linear_method == "fp8":
        if w_dt in {"fp8_e4m3", "fp8_e5m2"}:
            in_dt = a_dt if a_dt in {"fp8_e4m3", "fp8_e5m2"} else w_dt
            abi = replace(abi, weight_dtype=w_dt, input_dtype=in_dt, compute_dtype=w_dt)
        elif a_dt in {"fp8_e4m3", "fp8_e5m2"}:
            abi = replace(abi, input_dtype=a_dt)
    elif abi.linear_method in {"mx_fp4", "mx_fp8"} and a_dt in {"fp4_e2m1", "mxfp4", "fp8_e4m3", "fp8_e5m2"}:
        in_dt = "fp4_e2m1" if a_dt == "mxfp4" else a_dt
        abi = replace(abi, input_dtype=in_dt)
    sc_raw = str(rule.scale_dtype or "").strip().lower()
    if sc_raw and sc_raw != "none" and abi.weight_scale_dtype:
        sc_dt, sc_bytes = _normalize_scale_dtype(sc_raw, default_dtype=abi.weight_scale_dtype)
        abi = replace(abi, weight_scale_dtype=sc_dt, weight_scale_bytes=sc_bytes)
    return abi


@dataclass(frozen=True, slots=True)
class ExactTensorPrecisionABI(TensorPrecisionABI):
    quant_format: Slot[QuantFormatSpec] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {**TensorPrecisionABI.wire_fields(self, encode), "quant_format": encode(self.quant_format)}


def _attach_exact_format(abi: TensorPrecisionABI, tag: str) -> TensorPrecisionABI:
    matched = exact_quant_format(tag)
    if not matched.found:
        return abi
    if len(abi.weight_block) != 2:
        raise ModelingError(f"quant_format_group_shape_invalid:{abi.weight_block!r}")
    layout: StorageLayoutKind
    match abi.weight_layout:
        case "ND" | "FRACTAL_NZ" | "FRACTAL_ZN" as declared:
            layout = declared
        case _:
            raise ModelingError(f"quant_format_layout_invalid:{abi.weight_layout!r}")
    fmt = replace(matched.value, group_shape=(abi.weight_block[0], abi.weight_block[1]), storage_layout=layout)
    return ExactTensorPrecisionABI(
        linear_method=abi.linear_method, input_dtype=abi.input_dtype, weight_dtype=abi.weight_dtype,
        output_dtype=abi.output_dtype, compute_dtype=abi.compute_dtype, accum_dtype=abi.accum_dtype,
        weight_layout=abi.weight_layout, weight_block=abi.weight_block, weight_scale_dtype=abi.weight_scale_dtype,
        weight_scale_bytes=abi.weight_scale_bytes,
        weight_quant=replace(
            abi.weight_quant,
            quant_format_id=Slot.of(ResourceKey(fmt.format_id)),
            pack_format=Slot.of(fmt.pack_format),
            transform_bytes=Slot.of(fmt.transform.transform_bytes_per_role),
        ),
        act_group_size=abi.act_group_size, act_scale_dtype=abi.act_scale_dtype, act_scale_pack=abi.act_scale_pack,
        explicit_cast_on_entry=abi.explicit_cast_on_entry, explicit_cast_on_exit=abi.explicit_cast_on_exit,
        activation_quant_mode=abi.activation_quant_mode, weight_offset_dtype=abi.weight_offset_dtype,
        quant_format=Slot.of(fmt),
    )


def resolve_raw_tag_to_abi(
    raw_tag: str,
    *,
    hw_family: str,
    native_float_dtype: str = "",
    phase: str = "decode",
    role: str = "colocated",
    is_moe: bool = False,
    use_nz: bool = False,
    k_dim: int = 0,
    n_dim: int = 0,
    group_size: Slot[tuple[int, ...]] = EMPTY_SLOT,
    rule: Slot[TensorQuantRule] = EMPTY_SLOT,
) -> TensorPrecisionABI:
    """Resolve one raw checkpoint quantization tag into a strict ``TensorPrecisionABI``."""
    tag = raw_tag.strip().upper()
    _validate_effective_quant_class(tag)
    hw = normalize_hw_family(hw_family)

    # Explicit floating-point tags are preserved verbatim (never coerced to native_float_dtype).
    if tag in {"BF16", "BFLOAT16"}:
        return _dense_float_abi("bf16")
    if tag in {"FP16", "FLOAT16"}:
        return _dense_float_abi("fp16")
    if tag in {"FP32", "FLOAT32"}:
        return _dense_float_abi("fp32")

    nat = _validate_native_float_dtype(native_float_dtype)
    if tag in {"", "NONE", "FLOAT"}:
        return _dense_float_abi(nat)

    a5_abi = _resolve_a5_fp_tag_to_abi(tag, hw=hw, nat=nat, use_nz=use_nz, group_size=group_size)
    if a5_abi.present:
        resolved = a5_abi.value if tag == "NVFP4" else _apply_typed_rule_overrides(a5_abi.value, rule)
        return _attach_exact_format(resolved, tag)

    int_abi = _resolve_int_tag_to_abi(
        tag, nat=nat, phase=phase, role=role, is_moe=is_moe,
        use_nz=use_nz, k_dim=k_dim, n_dim=n_dim, group_size=group_size,
    )
    if int_abi.present:
        return _attach_exact_format(_apply_typed_rule_overrides(int_abi.value, rule), tag)

    raise ModelingError(f"unknown_checkpoint_quant_tag:{raw_tag}")


def _validate_effective_quant_class(name: str) -> None:
    label = name.strip().casefold().replace("-", "_")
    if not is_supported_effective_quant_class(label) and (
        label in UNSUPPORTED_EFFECTIVE_QUANT_CLASSES or label.startswith("w4a16") or label.endswith("_proxy")
    ):
        raise ModelingError(f"model_effective_quant_unsupported:{label}")


def _hf_quant_tag_for_role(
    hf_cfg: Mapping[str, JsonValue], *, is_routed_expert: bool,
) -> Slot[tuple[str, Slot[tuple[int, ...]]]]:
    method = str(hf_cfg.get("quant_method") or "").strip().lower()
    scale_fmt = str(hf_cfg.get("scale_fmt") or "").strip().lower()
    fmt = str(hf_cfg.get("fmt") or "").strip().lower()
    expert_dtype = str(hf_cfg.get("expert_dtype") or "").strip().lower()
    raw_block = hf_cfg.get("weight_block_size")
    blk: Slot[tuple[int, ...]] = EMPTY_SLOT
    if isinstance(raw_block, list) and raw_block and all(isinstance(x, int) and x > 0 for x in raw_block):
        blk = Slot.of(tuple(x for x in raw_block if isinstance(x, int)))

    algorithm = str(hf_cfg.get("quant_algo") or hf_cfg.get("quant_type") or method).strip().upper()
    if algorithm == "NVFP4" or (is_routed_expert and expert_dtype == "nvfp4"):
        return Slot.of(("NVFP4", blk if algorithm == "NVFP4" and blk.present else Slot.of((1, 16))))
    if algorithm in _FLATQUANT_TAGS or algorithm == "W4A4":
        return Slot.of(("W4A4_FLATQUANT_DYNAMIC", blk))
    if method == "quarot_msmodelslim_mxfp8_mxfp4":
        mx_tag = "W4A8_MXFP" if is_routed_expert else "W8A8_MXFP8"
        return Slot.of((mx_tag, blk if blk.present else Slot.of((1, MXFP_GROUP_SIZE))))
    if is_routed_expert and expert_dtype in {"fp4", "mxfp4"}:
        return Slot.of(("W4A8_MXFP", Slot.of((1, MXFP_GROUP_SIZE))))
    if method in {"mxfp8", "mx_fp8"}:
        return Slot.of(("W8A8_MXFP8", blk if blk.present else Slot.of((1, MXFP_GROUP_SIZE))))
    if method in {"mxfp4", "mx_fp4"}:
        return Slot.of(("W4A8_MXFP", blk if blk.present else Slot.of((1, MXFP_GROUP_SIZE))))
    is_fp8_method = method == "fp8" or method.endswith("_fp8")
    if is_fp8_method and scale_fmt == "ue8m0":
        return Slot.of(("W8A8_MXFP8", blk if blk.present else Slot.of((1, MXFP_GROUP_SIZE))))
    if is_fp8_method:
        fp8_tag = "FP8_E5M2" if fmt == "e5m2" else "FP8_DYNAMIC"
        return Slot.of((fp8_tag, blk if blk.present else Slot.of((FP8_DEFAULT_BLOCK_SIZE, FP8_DEFAULT_BLOCK_SIZE))))
    if method in {"w8a8", "w8a8_dynamic"}:
        return Slot.of(("W8A8_DYNAMIC", blk))
    if method in {"w8a16", "w8a16_dynamic"}:
        return Slot.of(("W8A16", blk))
    if method == "w4a4_dynamic":
        return Slot.of(("W4A4_DYNAMIC", blk))
    if method in {"w4a8", "w4a8_dynamic"}:
        return Slot.of((("W4A8_DYNAMIC" if is_routed_expert else "W8A8_DYNAMIC"), blk))
    return EMPTY_SLOT


def _project_blind_box_tag(
    projection_preset: str, *, role_name: str, is_routed_expert: bool,
) -> str:
    if role_name in CONSTRUCTOR_UNQUANTIZED_ROLES:
        return "FLOAT"
    norm = str(projection_preset or "").strip().lower()
    if not norm or norm in {"none", "bf16", "fp16", "float"}:
        return "FLOAT"
    pair = _PROJECTION_PRESET_TAGS.get(norm)
    if pair is None:
        raise ModelingError(f"unknown_target_quant_projection:{projection_preset}")
    return pair[1] if is_routed_expert else pair[0]


def _substitute_expert_paths(candidate_paths: Sequence[str], expert_id: Slot[int]) -> tuple[str, ...]:
    if not expert_id.present or expert_id.value == 0:
        return tuple(candidate_paths)
    tok = f".experts.{expert_id.value}."
    return tuple(p.replace(".experts.0.", tok) if ".experts.0." in p else p for p in candidate_paths)


_EXPERT_FULL_ENUM_LIMIT = 16


def _expert_ids_in_path(path: str) -> tuple[str, ...]:
    return tuple(match.group(1) for match in _EXPERT_ID_RE.finditer(path))


def _expert_boundary_ids(checkpoint: CheckpointQuantMap, num_experts: int) -> tuple[int, ...]:
    """Collect every expert ID that can differ across rules/exceptions/ignores plus endpoints."""
    count = max(1, int(num_experts or 1))
    if count <= 1:
        return (0,)
    expert_rules = [r for r in checkpoint.rules if ".experts." in r.pattern]
    presence_domains = [
        tuple(sorted(set(r.presence.value.expert_indices)))
        for r in expert_rules
        if r.presence.present and r.presence.value.expert_indices
    ]
    has_unconstrained_expert_rule = any(
        not r.presence.present or not r.presence.value.expert_indices for r in expert_rules
    )
    eff_count = count
    if (
        presence_domains
        and len(set(presence_domains)) == 1
        and not has_unconstrained_expert_rule
    ):
        dom = presence_domains[0]
        if dom[0] == 0 and dom[-1] == len(dom) - 1 and 0 < len(dom) < count:
            has_beyond = any(
                int(m) >= len(dom)
                for src in (*checkpoint.ignored_modules, *(e.pattern for e in checkpoint.layer_exceptions))
                for m in _expert_ids_in_path(src)
            ) or any(
                val >= len(dom)
                for exc in checkpoint.layer_exceptions
                for val in exc.expert_indices
            )
            if not has_beyond:
                eff_count = len(dom)
    if eff_count <= _EXPERT_FULL_ENUM_LIMIT:
        return tuple(range(eff_count))
    ids: set[int] = {0, 1, eff_count - 1}
    for exc in checkpoint.layer_exceptions:
        for m in _expert_ids_in_path(exc.pattern):
            val = int(m)
            if 0 <= val < eff_count:
                ids.add(val)
        for val in exc.expert_indices:
            if 0 <= val < eff_count:
                ids.add(val)
    for entry in checkpoint.ignored_modules:
        for m in _expert_ids_in_path(entry):
            val = int(m)
            if 0 <= val < eff_count:
                ids.add(val)
    for rule in checkpoint.rules:
        for m in _expert_ids_in_path(rule.pattern):
            val = int(m)
            if 0 <= val < eff_count:
                ids.add(val)
        pres = rule.presence.value if rule.presence.present else None
        if pres is not None and pres.expert_indices:
            present = frozenset(v for v in pres.expert_indices if 0 <= v < eff_count)
            if present and len(present) < eff_count:
                ids.add(min(present))
                ids.add(max(present))
                for missing in range(eff_count):
                    if missing not in present:
                        ids.add(missing)
                        break
    return tuple(sorted(ids))


def _lookup_modelslim_tag(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int] = EMPTY_SLOT,
) -> Slot[str]:
    paths = _substitute_expert_paths(candidate_paths, expert_id)
    for path in paths:
        mapped = map_quant_prefix(model_type, path)
        for lid in layer_ids:
            for cand in mapped:
                tag = checkpoint.resolve_raw_tag(
                    cand, scope=scope, source_native_layer_id=Slot.of(lid), expert_id=expert_id,
                )
                if tag.found:
                    return Slot.of(tag.value)
    return EMPTY_SLOT


def _lookup_exception_or_ignored(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int] = EMPTY_SLOT,
) -> Slot[str]:
    paths = _substitute_expert_paths(candidate_paths, expert_id)
    for path in paths:
        mapped = map_quant_prefix(model_type, path)
        for lid in layer_ids:
            for cand in mapped:
                tag = checkpoint.resolve_exception_or_ignored(
                    cand, scope=scope, source_native_layer_id=Slot.of(lid), expert_id=expert_id,
                )
                if tag.found:
                    return Slot.of(tag.value)
    return EMPTY_SLOT


_RankedRule = tuple[int, TensorQuantRule]
_RuleMatcher = Callable[[ModelScope, Slot[int], Slot[int]], _RankedRule | None]
_HF_EDGE_GLOB_CACHE: OrderedDict[QuantRuleIndex, tuple[tuple[str, _RuleMatcher], ...]] = OrderedDict()
_HF_EDGE_GLOB_CACHE_LOCK = Lock()


def _indexed_pattern_matcher(index: QuantRuleIndex, pattern: str) -> _RuleMatcher | None:
    bucket = index.rules_exact.get(pattern)
    if bucket is not None:
        return bucket.match
    parts = pattern.split(".")
    positions = tuple(i for i, part in enumerate(parts) if part != "*")
    for mask, fields in index.rules_wc.get(len(parts)) or ():
        if mask == positions:
            bucket = fields.get(tuple(parts[i] for i in positions))
            return bucket.match if bucket is not None else None
    return None


def _hf_edge_globs(index: QuantRuleIndex) -> tuple[tuple[str, _RuleMatcher], ...]:
    cached = _HF_EDGE_GLOB_CACHE.get(index)
    if cached is not None:
        return cached
    # HF edge globs may span dots. Keep their existing rank and presence buckets.
    buckets = (
        *index.rules_exact.values(),
        *(bucket for masks in index.rules_wc.values() for _, fields in masks for bucket in fields.values()),
    )
    globs: tuple[tuple[str, _RuleMatcher], ...] = tuple(
        (pattern, bucket.match)
        for bucket in buckets
        if (pattern := bucket.first[1].pattern) != "*" and (pattern.startswith("*") or pattern.endswith("*"))
    )
    with _HF_EDGE_GLOB_CACHE_LOCK:
        globs = _HF_EDGE_GLOB_CACHE.setdefault(index, globs)
        if len(_HF_EDGE_GLOB_CACHE) > QUANT_MAP_INDEX_CACHE_MAX:
            _HF_EDGE_GLOB_CACHE.popitem(last=False)
    return globs


def _hf_candidate_rule(index: QuantRuleIndex, path: str, scope: ModelScope,
                       layer: Slot[int], expert: Slot[int]) -> Slot[TensorQuantRule]:
    hit = index.resolve_rule(path, scope=scope, source_native_layer_id=layer, expert_id=expert)
    rule = hit.value if hit.found and hit.value.pattern != "*" else None
    globs = _hf_edge_globs(index)
    if not globs and (not hit.found or rule is not None):
        return Slot.of(rule) if rule is not None else EMPTY_SLOT
    # A one-segment path can match the global rule ahead of an exact rule.
    pattern = rule.pattern if rule is not None else path if hit.found else ""
    matcher = _indexed_pattern_matcher(index, pattern) if pattern and pattern != "*" else None
    best = matcher(scope, layer, expert) if matcher is not None else None
    for glob, matcher in globs:
        if fnmatch.fnmatchcase(path, glob):
            match = matcher(scope, layer, expert)
            if match is not None and (best is None or match[0] < best[0]):
                best = match
    return Slot.of(best[1]) if best is not None else EMPTY_SLOT


def _lookup_non_wildcard_rule(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int] = EMPTY_SLOT,
) -> Slot[TensorQuantRule]:
    index = checkpoint.rule_index
    paths = _substitute_expert_paths(candidate_paths, expert_id)
    for path in paths:
        mapped = map_quant_prefix(model_type, path)
        for lid in layer_ids:
            for cand in mapped:
                rule = _hf_candidate_rule(index, cand, scope, Slot.of(lid), expert_id)
                if rule.present:
                    return rule
    return EMPTY_SLOT


def _lookup_hf_rule_tag(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int] = EMPTY_SLOT,
) -> Slot[TensorQuantRule]:
    specific = _lookup_non_wildcard_rule(
        checkpoint, model_type=model_type, candidate_paths=candidate_paths,
        scope=scope, layer_ids=layer_ids, expert_id=expert_id,
    )
    if specific.present:
        return specific
    matcher = _indexed_pattern_matcher(checkpoint.rule_index, "*")
    if matcher is None:
        return EMPTY_SLOT
    best: _RankedRule | None = None
    for lid in layer_ids:
        match = matcher(scope, Slot.of(lid), expert_id)
        if match is not None and (best is None or match[0] < best[0]):
            best = match
    return Slot.of(best[1]) if best is not None else EMPTY_SLOT


def _lookup_modelslim_w13_tag(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int],
) -> Slot[str]:
    """Resolve ``mlp.experts.w13`` and fail closed if gate/up tags are heterogeneous."""
    gate_paths = [p for p in candidate_paths if any(tok in p for tok in ("gate_proj", "gate_up_proj", ".w1.", "w13"))]
    up_paths = [p for p in candidate_paths if any(tok in p for tok in ("up_proj", ".w3."))]
    gate_tag = _lookup_modelslim_tag(
        checkpoint, model_type=model_type, candidate_paths=gate_paths or candidate_paths,
        scope=scope, layer_ids=layer_ids, expert_id=expert_id,
    )
    up_tag = (
        _lookup_modelslim_tag(
            checkpoint, model_type=model_type, candidate_paths=up_paths,
            scope=scope, layer_ids=layer_ids, expert_id=expert_id,
        )
        if up_paths else EMPTY_SLOT
    )
    if gate_tag.present and up_tag.present and gate_tag.value.upper() != up_tag.value.upper():
        raise ModelingError(
            f"heterogeneous_expert_gate_up_quantization:scope={scope}:layers={tuple(layer_ids)}:"
            f"expert={(expert_id.value if expert_id.present else None)}:gate={gate_tag.value}:up={up_tag.value}"
        )
    return gate_tag if gate_tag.present else up_tag


def _rule_signature(matched_rule: Slot[TensorQuantRule]) -> tuple[str, tuple[int, ...], str, str, str]:
    if not matched_rule.present:
        return ("", (), "", "", "")
    rule = matched_rule.value
    return (
        rule.raw_tag.upper(),
        rule.group_size,
        rule.weight_dtype,
        rule.activation_dtype,
        rule.scale_dtype,
    )


def _lookup_non_wildcard_w13_rule(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    expert_id: Slot[int],
) -> Slot[TensorQuantRule]:
    """Resolve HF ``mlp.experts.w13`` specific rule and fail closed on gate/up mismatch."""
    gate_paths = [p for p in candidate_paths if any(tok in p for tok in ("gate_proj", "gate_up_proj", ".w1.", "w13"))]
    up_paths = [p for p in candidate_paths if any(tok in p for tok in ("up_proj", ".w3."))]
    gate_rule = _lookup_non_wildcard_rule(
        checkpoint, model_type=model_type, candidate_paths=gate_paths or candidate_paths,
        scope=scope, layer_ids=layer_ids, expert_id=expert_id,
    )
    up_rule = (
        _lookup_non_wildcard_rule(
            checkpoint, model_type=model_type, candidate_paths=up_paths,
            scope=scope, layer_ids=layer_ids, expert_id=expert_id,
        )
        if up_paths else EMPTY_SLOT
    )
    if gate_rule.present and up_rule.present and _rule_signature(gate_rule) != _rule_signature(up_rule):
        raise ModelingError(
            f"heterogeneous_expert_gate_up_quantization:scope={scope}:layers={tuple(layer_ids)}:"
            f"expert={(expert_id.value if expert_id.present else None)}:gate={gate_rule.value.raw_tag}:up={up_rule.value.raw_tag}"
        )
    return gate_rule if gate_rule.present else up_rule


def _quant_block(block: tuple[int, ...]) -> Slot[tuple[int, ...]]:
    return Slot.of(block) if block else EMPTY_SLOT


def _resolve_single_expert_role_tag(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    role_name: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    is_routed_expert: bool,
    expert_id: Slot[int],
    target_quant_projection: str,
    hf_cfg: Mapping[str, JsonValue],
) -> tuple[str, Slot[tuple[int, ...]], bool, Slot[TensorQuantRule]]:
    if checkpoint.source_format == "modelslim_description":
        if role_name == "mlp.experts.w13":
            explicit = _lookup_modelslim_w13_tag(
                checkpoint, model_type=model_type, candidate_paths=candidate_paths,
                scope=scope, layer_ids=layer_ids, expert_id=expert_id,
            )
        else:
            explicit = _lookup_modelslim_tag(
                checkpoint, model_type=model_type, candidate_paths=candidate_paths,
                scope=scope, layer_ids=layer_ids, expert_id=expert_id,
            )
        return explicit.value_or("FLOAT"), EMPTY_SLOT, False, EMPTY_SLOT

    exc_or_ignored = _lookup_exception_or_ignored(
        checkpoint, model_type=model_type, candidate_paths=candidate_paths,
        scope=scope, layer_ids=layer_ids, expert_id=expert_id,
    )
    if exc_or_ignored.present:
        return exc_or_ignored.value, EMPTY_SLOT, False, EMPTY_SLOT

    if role_name in CONSTRUCTOR_UNQUANTIZED_ROLES:
        return "FLOAT", EMPTY_SLOT, False, EMPTY_SLOT

    if checkpoint.source_format == "hf_quantization_config":
        if role_name == "mlp.experts.w13":
            specific_rule = _lookup_non_wildcard_w13_rule(
                checkpoint, model_type=model_type, candidate_paths=candidate_paths,
                scope=scope, layer_ids=layer_ids, expert_id=expert_id,
            )
        else:
            specific_rule = _lookup_non_wildcard_rule(
                checkpoint, model_type=model_type, candidate_paths=candidate_paths,
                scope=scope, layer_ids=layer_ids, expert_id=expert_id,
            )
        if specific_rule.present:
            rule = specific_rule.value
            return rule.raw_tag, _quant_block(rule.group_size), False, specific_rule
        wildcard_rule = _lookup_hf_rule_tag(
            checkpoint, model_type=model_type, candidate_paths=candidate_paths,
            scope=scope, layer_ids=layer_ids, expert_id=expert_id,
        )
        if hf_cfg:
            hf_hit = _hf_quant_tag_for_role(hf_cfg, is_routed_expert=is_routed_expert)
            if hf_hit.present:
                hit_tag, hit_block = hf_hit.value
                if hit_tag in _MXFP8_TAGS or hit_tag in _MXFP4_W4A8_TAGS:
                    mx_rule = (
                        Slot.of(replace(wildcard_rule.value, weight_dtype="", scale_dtype=""))
                        if (wildcard_rule.present and wildcard_rule.value.activation_dtype.strip())
                        else EMPTY_SLOT
                    )
                    return hit_tag, hit_block, False, mx_rule
                return hit_tag, hit_block, False, wildcard_rule
        if wildcard_rule.present:
            rule = wildcard_rule.value
            return rule.raw_tag, _quant_block(rule.group_size), False, wildcard_rule
        if hf_cfg and str(hf_cfg.get("quant_method") or "").strip().lower() == "ascend":
            raise ModelingError(
                f"unresolved_ascend_hf_quant_role:scope={scope}:layers={tuple(layer_ids)}:role={role_name}"
            )
        return "FLOAT", EMPTY_SLOT, False, EMPTY_SLOT

    if checkpoint.source_format == "unquantized_native":
        if target_quant_projection:
            proj_tag = _project_blind_box_tag(
                target_quant_projection, role_name=role_name, is_routed_expert=is_routed_expert,
            )
            return proj_tag, EMPTY_SLOT, (proj_tag != "FLOAT"), EMPTY_SLOT
        return "FLOAT", EMPTY_SLOT, False, EMPTY_SLOT

    if checkpoint.source_format == "explicit_synthetic_preset" and checkpoint.model_quant_type:
        proj_tag = _project_blind_box_tag(
            checkpoint.model_quant_type, role_name=role_name, is_routed_expert=is_routed_expert,
        )
        return proj_tag, EMPTY_SLOT, False, EMPTY_SLOT

    return "FLOAT", EMPTY_SLOT, False, EMPTY_SLOT


def _resolve_role_tag(
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    role_name: str,
    candidate_paths: Sequence[str],
    scope: ModelScope,
    layer_ids: Sequence[int],
    is_routed_expert: bool,
    expert_ids: Sequence[int],
    target_quant_projection: str,
    hf_cfg: Mapping[str, JsonValue],
) -> tuple[str, Slot[tuple[int, ...]], bool, Slot[TensorQuantRule]]:
    """Return ``(raw_tag, group_size, used_projection, rule)`` enforcing per-expert homogeneity."""
    if not is_routed_expert:
        return _resolve_single_expert_role_tag(
            checkpoint, model_type=model_type, role_name=role_name,
            candidate_paths=candidate_paths, scope=scope, layer_ids=layer_ids,
            is_routed_expert=False, expert_id=EMPTY_SLOT,
            target_quant_projection=target_quant_projection, hf_cfg=hf_cfg,
        )
    check_ids = tuple(expert_ids) if expert_ids else (0,)
    first = _resolve_single_expert_role_tag(
        checkpoint, model_type=model_type, role_name=role_name,
        candidate_paths=candidate_paths, scope=scope, layer_ids=layer_ids,
        is_routed_expert=True, expert_id=Slot.of(check_ids[0]),
        target_quant_projection=target_quant_projection, hf_cfg=hf_cfg,
    )
    first_key = (
        first[0].upper(),
        first[1],
        first[3].value.weight_dtype if first[3].present else "",
        first[3].value.activation_dtype if first[3].present else "",
        first[3].value.scale_dtype if first[3].present else "",
    )
    for eid in check_ids[1:]:
        cur = _resolve_single_expert_role_tag(
            checkpoint, model_type=model_type, role_name=role_name,
            candidate_paths=candidate_paths, scope=scope, layer_ids=layer_ids,
            is_routed_expert=True, expert_id=Slot.of(eid),
            target_quant_projection=target_quant_projection, hf_cfg=hf_cfg,
        )
        cur_key = (
            cur[0].upper(),
            cur[1],
            cur[3].value.weight_dtype if cur[3].present else "",
            cur[3].value.activation_dtype if cur[3].present else "",
            cur[3].value.scale_dtype if cur[3].present else "",
        )
        if cur_key != first_key:
            raise ModelingError(
                f"heterogeneous_expert_quantization:scope={scope}:layers={tuple(layer_ids)}:"
                f"role={role_name}:expert_{check_ids[0]}={first[0]}:expert_{eid}={cur[0]}"
            )
    return first


def _layer_role_descriptors(
    plan: LayerPlan, *, model: ModelSpec, checkpoint_format: str = "",
) -> tuple[list[tuple[str, tuple[str, ...], bool]], list[tuple[str, tuple[str, ...]]]]:
    """Return structural ``(role_specs, candidate_pack_groups)`` for one target layer.

    [Cohesive-Pipeline] Single-pass layer role and candidate pack-group enumeration across attention/FFN architectures.
    """
    idx = int(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index)
    attn = str(plan.attention or model.attention).lower()
    roles: list[tuple[str, tuple[str, ...], bool]] = []
    packs: list[tuple[str, tuple[str, ...]]] = []

    if attn == "kda":
        prefix_a, prefix_b = f"model.layers.{idx}.self_attn", f"model.layers.{idx}.linear_attn"
        if int(plan.gate_rank or 0) > 0:
            for r in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj", "o_proj"):
                roles.append((r, (f"{prefix_b}.{r}.weight", f"{prefix_a}.{r}.weight"), False))
            packs.append(("fused_qkvbfg_a_proj", ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")))
        else:
            for r in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "f_b_proj", "g_proj", "o_proj"):
                roles.append((r, (f"{prefix_a}.{r}.weight", f"{prefix_b}.{r}.weight"), False))
            packs.append(("in_proj_qkv", ("q_proj", "k_proj", "v_proj")))
            packs.append(("fused_bfg_proj", ("b_proj", "f_a_proj", "g_proj")))
        roles.append(("conv1d", (f"{prefix_a}.conv1d.weight", f"{prefix_b}.conv1d.weight"), False))
    elif attn == "gdn":
        prefix = f"model.layers.{idx}.linear_attn"
        for r in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            roles.append((f"linear_attn.{r}", (f"{prefix}.{r}.weight",), False))
        roles.append(("conv1d", (f"{prefix}.conv1d.weight",), False))
        packs.append(("fused_qkvz_proj", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")))
        packs.append(("fused_ba_proj", ("linear_attn.in_proj_b", "linear_attn.in_proj_a")))
    elif attn == "mla":
        prefix = f"model.layers.{idx}.self_attn"
        attn_short = f"layers.{idx}.attn"
        mla_alt: dict[str, tuple[str, ...]] = {
            "q_a_proj": (f"{attn_short}.wq_a.weight",),
            "q_b_proj": (f"{attn_short}.wq_b.weight",),
            "kv_a_proj_with_mqa": (f"{attn_short}.wkv.weight",),
            "kv_b_proj": (),
            "o_proj": (f"{attn_short}.wo_a.weight", f"{attn_short}.wo_b.weight"),
        }
        for r in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
            roles.append((f"mla.{r}", (f"{prefix}.{r}.weight", *mla_alt[r]), False))
        if plan.mla_output_gate:
            roles.append(("mla.g_proj", (f"{prefix}.g_proj.weight",), False))
        packs.append(("fused_qkv_a_proj", ("mla.q_a_proj", "mla.kv_a_proj_with_mqa")))
        if plan.indexer:
            idx_p, idx_short = f"{prefix}.indexer", f"{attn_short}.indexer"
            roles.append(("indexer.wk", (f"{idx_p}.wk.weight", f"{idx_short}.wk.weight"), False))
            roles.append(("indexer.weights_proj", (f"{idx_p}.weights_proj.weight", f"{idx_short}.weights_proj.weight"), False))
            packs.append(("wk_weights_proj", ("indexer.wk", "indexer.weights_proj")))
    else:
        prefix = f"model.layers.{idx}.self_attn"
        for r in ("q_proj", "k_proj", "v_proj", "o_proj"):
            roles.append((r, (f"{prefix}.{r}.weight",), False))
        packs.append(("qkv_proj", ("q_proj", "k_proj", "v_proj")))
        if plan.indexer:
            for r in ("index_q_proj", "index_k_proj"):
                roles.append((
                    r,
                    (
                        f"{prefix}.{r}.weight",
                        f"{prefix}.indexer.{r}.weight",
                        f"{prefix}.indexer.index_qk_proj.weight",
                        f"{prefix}.index_qk_proj.weight",
                    ),
                    False,
                ))
            packs.append(("index_qk_proj", ("index_q_proj", "index_k_proj")))

    if int(plan.residual_block_size or 0) > 0:
        roles.append(("self_attention_res_proj", (f"model.layers.{idx}.self_attention_res_proj.weight",), False))
        roles.append(("mlp_res_proj", (f"model.layers.{idx}.mlp_res_proj.weight",), False))
    if plan.hyper_connections or int(plan.hc_mult or 1) > 1:
        roles.append(("hyper_connection.pre_proj", (f"model.layers.{idx}.hyper_connection.pre_proj.weight",), False))
        roles.append(("hyper_connection.post_proj", (f"model.layers.{idx}.hyper_connection.post_proj.weight",), False))
    if _is_ple_engram(model, plan):
        roles.append(("ple.embed_proj", (f"model.layers.{idx}.ple.embed_proj.weight",), False))
        roles.append(("ple.key_proj", (f"model.layers.{idx}.ple.key_proj.weight",), False))
        roles.append(("ple.value_proj", (f"model.layers.{idx}.ple.value_proj.weight",), False))
        roles.append(("ple.conv1d", (f"model.layers.{idx}.ple.conv1d.weight",), False))

    mlp_p, bsm_p = f"model.layers.{idx}.mlp", f"model.layers.{idx}.block_sparse_moe"
    moe_p, ffn_p = f"model.layers.{idx}.moe", f"layers.{idx}.ffn"
    if str(plan.ffn).lower() == "moe":
        if int(plan.expert_latent_size or 0) > 0:
            roles.append((
                "mlp.latent_moe",
                (
                    f"{mlp_p}.latent_proj.weight",
                    f"{mlp_p}.latent_moe.weight",
                    f"{bsm_p}.routed_expert_down_proj.weight",
                    f"{bsm_p}.routed_expert_up_proj.weight",
                ),
                False,
            ))
        roles.append((
            "mlp.gate",
            (
                f"{mlp_p}.gate.weight",
                f"{bsm_p}.gate.weight",
                f"{moe_p}.gate.weight",
                f"{ffn_p}.gate.weight",
                f"model.layers.{idx}.router.proj.weight",
            ),
            False,
        ))
        roles.append((
            "mlp.experts.w13",
            (
                f"{mlp_p}.experts.0.gate_proj.weight",
                f"{mlp_p}.experts.0.up_proj.weight",
                f"{mlp_p}.experts.w13.weight",
                f"{mlp_p}.experts.gate_up_proj.weight",
                f"{bsm_p}.experts.0.w1.weight",
                f"{bsm_p}.experts.0.w3.weight",
                f"{moe_p}.experts.w13_weight",
                f"{ffn_p}.experts.0.w1.weight",
                f"{ffn_p}.experts.0.w3.weight",
                f"{moe_p}.gate_proj.weight",
                f"{moe_p}.up_proj.weight",
                f"model.layers.{idx}.experts.0.gate_proj.weight",
                f"model.layers.{idx}.experts.0.up_proj.weight",
            ),
            True,
        ))
        roles.append((
            "mlp.experts.w2",
            (
                f"{mlp_p}.experts.0.down_proj.weight",
                f"{mlp_p}.experts.w2.weight",
                f"{mlp_p}.experts.down_proj.weight",
                f"{bsm_p}.experts.0.w2.weight",
                f"{moe_p}.experts.w2_weight",
                f"{ffn_p}.experts.0.w2.weight",
                f"{moe_p}.down_proj.weight",
                f"model.layers.{idx}.experts.0.down_proj.weight",
            ),
            True,
        ))
        if int(plan.num_shared_experts or 0) > 0 or int(model.num_shared_experts or 0) > 0:
            se_p = f"model.layers.{idx}.share_expert"
            parallel_mlp = checkpoint_format == "modelslim_description"
            roles.append((
                "mlp.shared_expert.gate_proj",
                (
                    f"{mlp_p}.shared_experts.gate_proj.weight",
                    f"{mlp_p}.shared_expert.gate_proj.weight",
                    f"{bsm_p}.shared_experts.gate_proj.weight",
                    f"{se_p}.gate_proj.weight",
                    f"{ffn_p}.shared_experts.w1.weight",
                    *((f"{mlp_p}.gate_proj.weight",) if parallel_mlp else ()),
                ),
                False,
            ))
            roles.append((
                "mlp.shared_expert.up_proj",
                (
                    f"{mlp_p}.shared_experts.up_proj.weight",
                    f"{mlp_p}.shared_expert.up_proj.weight",
                    f"{bsm_p}.shared_experts.up_proj.weight",
                    f"{se_p}.up_proj.weight",
                    f"{ffn_p}.shared_experts.w3.weight",
                    *((f"{mlp_p}.up_proj.weight",) if parallel_mlp else ()),
                ),
                False,
            ))
            roles.append((
                "mlp.shared_expert.down_proj",
                (
                    f"{mlp_p}.shared_experts.down_proj.weight",
                    f"{mlp_p}.shared_expert.down_proj.weight",
                    f"{bsm_p}.shared_experts.down_proj.weight",
                    f"{se_p}.down_proj.weight",
                    f"{ffn_p}.shared_experts.w2.weight",
                    *((f"{mlp_p}.down_proj.weight",) if parallel_mlp else ()),
                ),
                False,
            ))
            packs.append(("shared_expert.gate_up_proj", ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")))
    else:
        packed = (f"{mlp_p}.gate_up_proj.weight",) if checkpoint_format != "modelslim_description" else ()
        roles.append(("mlp.gate_proj", (f"{mlp_p}.gate_proj.weight", *packed), False))
        roles.append(("mlp.up_proj", (f"{mlp_p}.up_proj.weight", *packed), False))
        roles.append(("mlp.down_proj", (f"{mlp_p}.down_proj.weight",), False))
        packs.append(("gate_up_proj", ("mlp.gate_proj", "mlp.up_proj")))

    return roles, packs


_MODELSLIM_PACKED_OPERANDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "qkv_proj": ("qkv_proj",),
    "gate_up_proj": ("gate_up_proj",),
    "shared_expert.gate_up_proj": ("gate_up_proj",),
    "fused_qkvz_proj": ("in_proj_qkvz", "fused_qkvz_proj"),
    "fused_ba_proj": ("in_proj_ba", "fused_ba_proj"),
})


def _modelslim_packed_operand_tags(
    checkpoint: CheckpointQuantMap, *, model_type: str, layer_ids: tuple[int, ...],
    role_paths: Mapping[str, tuple[str, ...]], packs: Sequence[tuple[str, tuple[str, ...]]],
) -> dict[str, str]:
    """Use a checkpoint's packed tensor only when it owns every shard in the group."""
    resolved: dict[str, str] = {}
    for pack_name, shards in packs:
        aliases = _MODELSLIM_PACKED_OPERANDS.get(pack_name)
        if aliases is None:
            continue
        candidates: tuple[str, ...] = tuple(dict.fromkeys((
            f"{path.rsplit('.', 2)[0]}.{alias}.weight"
            for path in role_paths[shards[0]]
            for alias in aliases
        ), False))
        packed = _lookup_modelslim_tag(
            checkpoint, model_type=model_type, candidate_paths=candidates,
            scope="target", layer_ids=layer_ids,
        )
        if not packed.present:
            continue
        if any(_lookup_modelslim_tag(
            checkpoint, model_type=model_type, candidate_paths=role_paths[shard],
            scope="target", layer_ids=layer_ids,
        ).present for shard in shards):
            continue
        resolved.update(dict.fromkeys(shards, packed.value))
    return resolved


def _apply_homogeneous_packs(
    *,
    scope: str,
    native_layer: int,
    layer_abis: Mapping[str, TensorPrecisionABI],
    candidate_packs: Sequence[tuple[str, tuple[str, ...]]],
) -> list[tuple[str, tuple[str, ...], str]]:
    """Enforce Homogeneous Shard-Packing Law: pack iff every shard has identical ABI."""
    packed: list[tuple[str, tuple[str, ...], str]] = []
    for pack_name, shards in candidate_packs:
        if not all(role in layer_abis for role in shards):
            continue
        sigs = {layer_abis[role].abi_signature for role in shards}
        if len(sigs) == 1:
            packed.append((f"{scope}.L{native_layer}.{pack_name}", tuple(shards), next(iter(sigs))))
        elif pack_name == "fused_qkvbfg_a_proj":
            for sub_name, sub_shards in (
                ("in_proj_qkv", ("q_proj", "k_proj", "v_proj")),
                ("fused_bfg_a_proj", ("b_proj", "f_a_proj", "g_a_proj")),
            ):
                if all(r in layer_abis for r in sub_shards):
                    sub_sigs = {layer_abis[r].abi_signature for r in sub_shards}
                    if len(sub_sigs) == 1:
                        packed.append((f"{scope}.L{native_layer}.{sub_name}", sub_shards, next(iter(sub_sigs))))
    return packed


def _resolve_draft_ports(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    *,
    model_type: str,
    hw: str,
    native_float: str,
    phase: str,
    role: str,
    use_nz: bool,
    expert_ids: Sequence[int],
    target_quant_projection: str,
    hf_cfg: Mapping[str, JsonValue],
) -> tuple[list[tuple[tuple[str, int, str], TensorPrecisionABI]], bool]:
    """Resolve optional draft (MTP / DSpark) ports structurally."""
    aux = model.auxiliary.value if model.auxiliary.present else None
    if aux is None or (not aux.mtp.present and not aux.dspark.present):
        return [], False
    draft_spec = aux.mtp.value if aux.mtp.present else aux.dspark.value
    draft_layers = max(1, draft_spec.layers)
    start_id = int(model.body_layers or model.layers)
    has_moe_draft = bool(model.num_experts > 0 and aux.mtp.present)
    is_independent_draft = bool(draft_spec.independent_context)
    is_mla_draft = str(draft_spec.attention_kind).lower() == "mla"
    has_shared_expert = bool(draft_spec.num_shared_experts > 0 and aux.mtp.present)
    has_indexer = any(p.indexer for p in draft_spec.layer_plans)
    has_kpool_indexer = any(p.index_kpool_compress for p in draft_spec.layer_plans)
    has_bf16_eh_proj = bool(
        aux.mtp.present and draft_spec.input_mode == "normalized_concat"
    )
    draft_is_ple = any(_is_ple_engram(model, p) for p in model.layer_plans)
    suppress_projection = draft_is_ple or is_independent_draft
    ports: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
    used_proj = False

    no_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    no_rule: Slot[TensorQuantRule] = EMPTY_SLOT
    for local_idx in range(draft_layers):
        offset_id = start_id + local_idx
        layer_ids = (local_idx, offset_id)
        role_defs: list[tuple[str, tuple[str, ...], bool]] = []
        if is_mla_draft:
            for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
                role_defs.append((
                    f"mla.{proj}",
                    (
                        f"mtp.layers.{local_idx}.self_attn.{proj}.weight",
                        f"mtp.layers.{offset_id}.self_attn.{proj}.weight",
                        f"model.layers.{offset_id}.self_attn.{proj}.weight",
                    ),
                    False,
                ))
            role_defs.append((
                "self_attn.o_proj",
                (
                    f"mtp.layers.{local_idx}.self_attn.o_proj.weight",
                    f"mtp.layers.{offset_id}.self_attn.o_proj.weight",
                    f"model.layers.{offset_id}.self_attn.o_proj.weight",
                ),
                False,
            ))
        else:
            role_defs.extend([
                ("self_attn.q_proj", (f"mtp.layers.{local_idx}.self_attn.q_proj.weight", f"mtp.layers.{offset_id}.self_attn.q_proj.weight", f"model.layers.{offset_id}.self_attn.q_proj.weight"), False),
                ("self_attn.o_proj", (f"mtp.layers.{local_idx}.self_attn.o_proj.weight", f"mtp.layers.{offset_id}.self_attn.o_proj.weight", f"model.layers.{offset_id}.self_attn.o_proj.weight"), False),
            ])
        if has_bf16_eh_proj:
            role_defs.append((
                "eh_proj",
                (
                    f"mtp.layers.{local_idx}.eh_proj.weight",
                    f"mtp.layers.{offset_id}.eh_proj.weight",
                    f"model.layers.{offset_id}.eh_proj.weight",
                ),
                False,
            ))
        if has_indexer:
            for idx_proj in ("wk", "weights_proj"):
                role_defs.append((
                    f"indexer.{idx_proj}",
                    (
                        f"mtp.layers.{local_idx}.self_attn.indexer.{idx_proj}.weight",
                        f"mtp.layers.{offset_id}.self_attn.indexer.{idx_proj}.weight",
                        f"model.layers.{offset_id}.self_attn.indexer.{idx_proj}.weight",
                    ),
                    False,
                ))
        if has_moe_draft:
            role_defs.extend([
                (
                    "mlp.gate",
                    (
                        f"mtp.layers.{local_idx}.mlp.gate.weight",
                        f"mtp.layers.{offset_id}.mlp.gate.weight",
                        f"model.layers.{offset_id}.mlp.gate.weight",
                    ),
                    False,
                ),
                (
                    "mlp.experts.w13",
                    (
                        f"mtp.layers.{local_idx}.mlp.experts.0.gate_proj.weight",
                        f"mtp.layers.{local_idx}.mlp.experts.0.up_proj.weight",
                        f"mtp.layers.{offset_id}.mlp.experts.0.gate_proj.weight",
                        f"mtp.layers.{offset_id}.mlp.experts.0.up_proj.weight",
                        f"mtp.layers.{local_idx}.mlp.experts.w13.weight",
                        f"mtp.{local_idx}.ffn.experts.0.w1.weight",
                        f"mtp.{local_idx}.ffn.experts.0.w3.weight",
                        f"model.layers.{offset_id}.mlp.experts.0.gate_proj.weight",
                        f"model.layers.{offset_id}.mlp.experts.0.up_proj.weight",
                    ),
                    True,
                ),
                (
                    "mlp.experts.w2",
                    (
                        f"mtp.layers.{local_idx}.mlp.experts.0.down_proj.weight",
                        f"mtp.layers.{offset_id}.mlp.experts.0.down_proj.weight",
                        f"mtp.layers.{local_idx}.mlp.experts.w2.weight",
                        f"mtp.{local_idx}.ffn.experts.0.w2.weight",
                        f"model.layers.{offset_id}.mlp.experts.0.down_proj.weight",
                    ),
                    True,
                ),
            ])
            if has_shared_expert:
                for sh_proj in ("gate_proj", "up_proj", "down_proj"):
                    role_defs.append((
                        f"mlp.shared_expert.{sh_proj}",
                        (
                            f"mtp.layers.{local_idx}.mlp.shared_experts.{sh_proj}.weight",
                            f"mtp.layers.{offset_id}.mlp.shared_experts.{sh_proj}.weight",
                            f"model.layers.{offset_id}.mlp.shared_experts.{sh_proj}.weight",
                        ),
                        False,
                    ))
        else:
            role_defs.append(("mlp.down_proj", (f"mtp.layers.{local_idx}.mlp.down_proj.weight", f"dspark.layers.{local_idx}.mlp.down_proj.weight"), False))

        for role_name, cands, is_expert in role_defs:
            if (
                checkpoint.source_format != "modelslim_description"
                and (
                    is_independent_draft
                    or (has_kpool_indexer and role_name in {"indexer.wk", "indexer.weights_proj"})
                )
            ):
                tag, blk, did_proj, matched_rule = "FLOAT", no_block, False, no_rule
            elif checkpoint.source_format == "modelslim_description":
                check_ids = tuple(Slot.of(eid) for eid in expert_ids) if is_expert else (EMPTY_SLOT,)
                found_tags: list[str] = []
                for eid in check_ids:
                    if role_name == "mlp.experts.w13":
                        explicit = _lookup_modelslim_w13_tag(
                            checkpoint, model_type=model_type, candidate_paths=cands,
                            scope="draft", layer_ids=layer_ids, expert_id=eid,
                        )
                        if not explicit.present:
                            explicit = _lookup_modelslim_w13_tag(
                                checkpoint, model_type=model_type, candidate_paths=cands,
                                scope="target", layer_ids=(offset_id,), expert_id=eid,
                            )
                    else:
                        explicit = _lookup_modelslim_tag(
                            checkpoint, model_type=model_type, candidate_paths=cands,
                            scope="draft", layer_ids=layer_ids, expert_id=eid,
                        )
                        if not explicit.present:
                            explicit = _lookup_modelslim_tag(
                                checkpoint, model_type=model_type, candidate_paths=cands,
                                scope="target", layer_ids=(offset_id,), expert_id=eid,
                            )
                    found_tags.append(explicit.value_or("FLOAT"))
                if len({t.upper() for t in found_tags}) > 1:
                    raise ModelingError(
                        f"heterogeneous_draft_expert_quantization:layer={local_idx}:role={role_name}:tags={sorted(set(found_tags))}"
                    )
                tag, blk, did_proj, matched_rule = found_tags[0], no_block, False, no_rule
            else:
                tag, blk, did_proj, matched_rule = _resolve_role_tag(
                    checkpoint,
                    model_type=model_type,
                    role_name=role_name,
                    candidate_paths=cands,
                    scope="draft",
                    layer_ids=layer_ids,
                    is_routed_expert=is_expert,
                    expert_ids=expert_ids,
                    target_quant_projection="" if suppress_projection else target_quant_projection,
                    hf_cfg={} if suppress_projection else hf_cfg,
                )
            used_proj = used_proj or did_proj
            abi = resolve_raw_tag_to_abi(
                tag, hw_family=hw, native_float_dtype=native_float,
                phase=phase, role=role, is_moe=is_expert, use_nz=use_nz,
                group_size=blk, rule=matched_rule,
            )
            ports.append((("draft", local_idx, role_name), abi))
    return ports, used_proj


def _detect_kv_mode(
    checkpoint: CheckpointQuantMap,
    *,
    hw: str,
    native_float: str,
    effective_opts: Mapping[str, JsonValue],
    is_mla: bool,
    is_window_compressed_mla: bool = False,
    kv_tag_override: Slot[str] = EMPTY_SLOT,
) -> tuple[str, str, bool, list[tuple[str, str, str]]]:
    """Resolve effective KV cache mode, scale dtype, FAQuant active flag, and dispositions."""
    disps: list[tuple[str, str, str]] = []
    explicit_kv = bool(effective_opts.get("kv_cache_dtype_explicit", False))
    opt_kv_raw = str(effective_opts.get("kv_cache_dtype") or "").strip().upper()
    use_explicit_kv = explicit_kv and bool(opt_kv_raw) and opt_kv_raw not in {"AUTO", "NONE"}
    if kv_tag_override.present:
        raw_source = kv_tag_override.value
    elif use_explicit_kv:
        raw_source = opt_kv_raw
    else:
        ckpt_kv = checkpoint.cache_rule.kv_tag if checkpoint.cache_rule.scope == "target" else ""
        raw_source = ckpt_kv or opt_kv_raw
    raw_kv = (raw_source or opt_kv_raw).strip().upper()
    if raw_kv == _TURBOQUANT_KV_DTYPE.upper():
        if not is_mla:
            raise ModelingError("turboquant_requires_latent_attention")
        return _TURBOQUANT_KV_DTYPE, "", False, disps
    aux_low = " ".join(checkpoint.auxiliary_buffers).lower()
    has_faquant = (
        ("FAQUANT" in raw_kv)
        or ("FAKQUANT" in raw_kv)
        or ((not use_explicit_kv) and any(tok in aux_low for tok in _FAQUANT_BUFFER_TOKENS))
    )
    is_mxfp_gqa = (not is_mla) and (
        (raw_kv in _MXFP8_KV_TAGS)
        or ("v_cache_scale" in aux_low and "mxfp" in raw_kv.lower())
    )

    if is_mxfp_gqa and has_faquant:
        has_faquant = False
        disps.append(("fa_quant", "downgraded", "mxfp8_kv_cache_supersedes_faquant"))

    if is_mxfp_gqa:
        if hw in A2_A3_INT_ONLY_FAMILIES:
            raise ModelingError(f"hw_isa_incompatible:{hw}:kv_cache=QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL")
        return "qk_mxfp8_dynamic_v_mxfp8_per_channel", "e8m0", False, disps

    if raw_kv in _MLA_FP8_KV_TAGS:
        if hw in A2_A3_INT_ONLY_FAMILIES:
            raise ModelingError(f"hw_isa_incompatible:{hw}:kv_cache={raw_kv}:A2/A3_requires_bf16_or_c8")
        if raw_kv in {"MXFP8", "MXFP8_DYNAMIC", "W8A8_MXFP8"}:
            scale_dtype = "e8m0"
        else:
            raw_scale = str(checkpoint.cache_rule.kv_scale_dtype or "").strip().lower()
            if raw_scale in {"e8m0", "fp8_e8m0"}:
                scale_dtype = "fp32"
            else:
                scale_dtype, _ = _normalize_scale_dtype(checkpoint.cache_rule.kv_scale_dtype, default_dtype="fp32")
        return "fp8_e4m3", scale_dtype, has_faquant, disps

    if raw_kv.lower() in C8_KV_TAGS:
        if is_window_compressed_mla and hw in A2_A3_INT_ONLY_FAMILIES:
            raise ModelingError(
                f"kv_cache_int8_unsupported_on_window_compressed_mla:{hw}:kv_cache={raw_kv}"
            )
        raw_scale = str(checkpoint.cache_rule.kv_scale_dtype or "").strip().lower()
        if raw_scale in {"e8m0", "fp8_e8m0"}:
            scale_dtype = "fp32"
        else:
            scale_dtype, _ = _normalize_scale_dtype(checkpoint.cache_rule.kv_scale_dtype, default_dtype="fp32")
        return "int8", scale_dtype, has_faquant, disps

    if raw_kv in _NATIVE_KV_TAGS:
        if raw_kv in {"BF16", "BFLOAT16"}:
            return "bf16", "", has_faquant, disps
        if raw_kv in {"FP16", "FLOAT16"}:
            return "fp16", "", has_faquant, disps
        return native_float, "", has_faquant, disps

    raise ModelingError(f"unknown_kv_cache_dtype:{raw_kv}")


def _resolve_index_dtype(
    raw_tag: str,
    *,
    hw: str,
    native_float: str,
) -> str:
    text = raw_tag.strip().lower()
    if text in _AUTO_INDEX_TAGS or text == "float":
        return native_float
    if text in _FP8_INDEX_TAGS:
        if hw in A2_A3_INT_ONLY_FAMILIES:
            raise ModelingError(f"hw_isa_incompatible:{hw}:indexer_kv_dtype={text}")
        return "fp8_e4m3"
    if text in _INT8_INDEX_TAGS:
        return "int8"
    if text in _FLOAT_DTYPE_CANON:
        return _FLOAT_DTYPE_CANON[text]
    raise ModelingError(f"unknown_indexer_kv_dtype:{raw_tag!r}")


def _materialize_plane_bytes(planes: tuple[CachePlaneABI, ...]) -> tuple[CachePlaneABI, ...]:
    return tuple(
        plane if plane.bytes_per_unit > 0 else replace(plane, bytes_per_unit=plane.exact_bytes())
        for plane in planes
    )


def _append_mxfp_page_padding(planes: tuple[CachePlaneABI, ...]) -> tuple[CachePlaneABI, ...]:
    materialized = _materialize_plane_bytes(planes)
    payload_bytes = sum(p.bytes_per_unit for p in materialized)
    pitch = max(payload_bytes, max((p.page_pitch for p in materialized), default=payload_bytes))
    pad_bytes = pitch - payload_bytes
    pad_plane = CachePlaneABI(
        plane_id="page_padding",
        plane_kind="padding",
        logical_axes=("pad_byte",),
        logical_shape=(pad_bytes,),
        physical_shape=(pad_bytes,),
        dtype=DTypeCode.UINT8,
        layout="PA_NZ",
        offset_in_page=payload_bytes,
        alignment=1,
        page_pitch=pitch,
        allocation_frequency="page",
        write_trigger="page_assign",
        bytes_per_unit=pad_bytes,
    )
    return materialized + (pad_plane,)


def _build_unaligned_mxfp_gqa_planes(
    *,
    local_heads: int,
    head_dim: int,
    v_head_dim: int,
    kv_block_size: int,
) -> tuple[CachePlaneABI, ...]:
    """PA_NZ MXFP8 GQA planes when ``kv_block_size`` is smaller than 64 tokens."""
    k_phys = (local_heads, _ceil_div(head_dim, MXFP_KV_NZ_DIM_FRAG), kv_block_size, MXFP_KV_NZ_DIM_FRAG)
    k_bytes = math.prod(k_phys)
    ks_groups = _ceil_div(head_dim, MXFP_GROUP_SIZE)
    ks_phys = (
        local_heads,
        _ceil_div(kv_block_size, MXFP_K_SCALE_NZ_TOKEN_FRAG),
        _ceil_div(head_dim, MXFP_KV_SCALE_GROUP_SIZE),
        MXFP_K_SCALE_NZ_TOKEN_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )
    ks_bytes = math.prod(ks_phys)
    v_phys = (local_heads, _ceil_div(v_head_dim, MXFP_KV_NZ_DIM_FRAG), kv_block_size, MXFP_KV_NZ_DIM_FRAG)
    v_bytes = math.prod(v_phys)
    vs_groups = _ceil_div(kv_block_size, MXFP_GROUP_SIZE)
    vs_phys = (
        local_heads,
        _ceil_div(v_head_dim, MXFP_V_SCALE_NZ_DIM_FRAG),
        _ceil_div(kv_block_size, MXFP_KV_SCALE_GROUP_SIZE),
        MXFP_V_SCALE_NZ_DIM_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )
    vs_bytes = math.prod(vs_phys)
    pitch = k_bytes + ks_bytes + v_bytes + vs_bytes
    planes = (
        CachePlaneABI(
            plane_id="k_payload", plane_kind="payload",
            logical_axes=("head", "token", "dim"), logical_shape=(local_heads, kv_block_size, head_dim),
            physical_shape=k_phys, dtype=DTypeCode.FP8_E4M3, layout="PA_NZ", offset_in_page=0,
            alignment=MXFP_KV_NZ_DIM_FRAG, page_pitch=pitch,
            allocation_frequency="page", write_trigger="append", bytes_per_unit=k_bytes,
        ),
        CachePlaneABI(
            plane_id="k_scale", plane_kind="scale",
            logical_axes=("head", "token", "group"), logical_shape=(local_heads, kv_block_size, ks_groups),
            physical_shape=ks_phys, dtype=DTypeCode.FP8_E8M0, layout="PA_NZ",
            group_axes=(2,), group_extents=(MXFP_GROUP_SIZE,), scale_dtype=DTypeCode.FP8_E8M0,
            offset_in_page=k_bytes, alignment=MXFP_K_SCALE_NZ_TOKEN_FRAG, page_pitch=pitch,
            allocation_frequency="page", write_trigger="append", bytes_per_unit=ks_bytes,
        ),
        CachePlaneABI(
            plane_id="v_payload", plane_kind="payload",
            logical_axes=("head", "token", "dim"), logical_shape=(local_heads, kv_block_size, v_head_dim),
            physical_shape=v_phys, dtype=DTypeCode.FP8_E4M3, layout="PA_NZ", offset_in_page=k_bytes + ks_bytes,
            alignment=MXFP_KV_NZ_DIM_FRAG, page_pitch=pitch,
            allocation_frequency="page", write_trigger="append", bytes_per_unit=v_bytes,
        ),
        CachePlaneABI(
            plane_id="v_scale", plane_kind="scale",
            logical_axes=("head", "dim", "block_group"), logical_shape=(local_heads, v_head_dim, vs_groups),
            physical_shape=vs_phys, dtype=DTypeCode.FP8_E8M0, layout="PA_NZ",
            group_axes=(1,), group_extents=(MXFP_GROUP_SIZE,), scale_dtype=DTypeCode.FP8_E8M0,
            offset_in_page=k_bytes + ks_bytes + v_bytes, alignment=MXFP_V_SCALE_NZ_DIM_FRAG,
            page_pitch=pitch, allocation_frequency="page", write_trigger="page_reassign",
            bytes_per_unit=vs_bytes,
        ),
    )
    return _append_mxfp_page_padding(planes)


def _mqsmla_stack_planes(plan: LayerPlan, scale_dtype: str) -> Slot[tuple[CachePlaneABI, ...]]:
    """Canonical 608/584 B MQSMLA row planes for window/compressed FP8 MLA layers."""
    if (
        int(plan.cache_row_elements) != MQSMLA_HEAD_WIDTH
        or int(plan.qk_rope_head_dim) != MQSMLA_ROPE_WIDTH
    ):
        return EMPTY_SLOT
    norm_scale = str(scale_dtype or "").strip().lower()
    if norm_scale in MQSMLA_EXPONENT_SCALES:
        mode = "uint8"
        out_scale = DTypeCode.FP8_E8M0 if norm_scale in {"e8m0", "fp8_e8m0"} else DTypeCode.UINT8
    elif norm_scale == "bf16":
        mode = "bf16"
        out_scale = DTypeCode.BF16
    else:
        return EMPTY_SLOT
    nope = MQSMLA_HEAD_WIDTH - MQSMLA_ROPE_WIDTH
    rope_b = MQSMLA_ROPE_WIDTH * int(dtype_bytes("bf16"))
    scale_groups = nope // MQSMLA_NATIVE_GROUP
    scale_b = scale_groups * int(dtype_bytes(out_scale.value))
    pad_b = MQSMLA_MODE_PADDING[mode]
    data_b = nope + rope_b
    pitch = data_b + scale_b + pad_b
    return Slot.of((
        CachePlaneABI(
            plane_id="mla_latent", plane_kind="payload",
            logical_axes=("tokens", "dim"), logical_shape=(1, nope), physical_shape=(1, nope),
            dtype=DTypeCode.FP8_E4M3, layout="packed_row", group_axes=(1,), group_extents=(MQSMLA_NATIVE_GROUP,),
            scale_dtype=out_scale, suffix_shape=(MQSMLA_ROPE_WIDTH,), suffix_dtype=DTypeCode.BF16,
            offset_in_page=0, alignment=1, page_pitch=pitch,
            allocation_frequency="token", write_trigger="append", bytes_per_unit=nope,
        ),
        CachePlaneABI(
            plane_id="mla_rotary", plane_kind="suffix",
            logical_axes=("tokens", "dim"), logical_shape=(1, MQSMLA_ROPE_WIDTH),
            physical_shape=(1, MQSMLA_ROPE_WIDTH), dtype=DTypeCode.BF16, layout="ND",
            offset_in_page=nope, alignment=1, page_pitch=pitch,
            allocation_frequency="token", write_trigger="append", bytes_per_unit=rope_b,
        ),
        CachePlaneABI(
            plane_id="mla_latent_scale", plane_kind="scale",
            logical_axes=("tokens", "scale_groups"), logical_shape=(1, scale_groups),
            physical_shape=(1, scale_groups), dtype=out_scale, layout="ND",
            group_axes=(1,), group_extents=(MQSMLA_NATIVE_GROUP,),
            offset_in_page=data_b, alignment=1, page_pitch=pitch,
            allocation_frequency="token", write_trigger="append", bytes_per_unit=scale_b,
        ),
        CachePlaneABI(
            plane_id="mla_padding", plane_kind="padding",
            logical_axes=("padding_bytes",), logical_shape=(pad_b,), physical_shape=(pad_b,),
            dtype=DTypeCode.UINT8, layout="ND", offset_in_page=data_b + scale_b, alignment=1,
            page_pitch=pitch, allocation_frequency="token", write_trigger="append",
            bytes_per_unit=pad_b,
        ),
    ))


def _apply_speculative_recurrent_overlay(
    model: ModelSpec,
    plan: LayerPlan,
    abi: CacheStateABI,
    *,
    parallel: ParallelSpec,
    checkpoint_digest: str,
    speculative_k: int,
    recoverssm_active: bool,
) -> CacheStateABI:
    """Apply vLLM-Ascend speculative rollback/replay residency onto delegated recurrent ABI."""
    if speculative_k <= 0 and not recoverssm_active:
        return replace(abi, planes=_materialize_plane_bytes(abi.planes), checkpoint_digest=checkpoint_digest)
    rollback_slots = max(0, int(speculative_k))
    spec_plan = speculative_state_plan(
        Slot.of(model), plan, parallel,
        query_tokens=max(1, 1 + rollback_slots),
        recover_ssm=recoverssm_active,
        capacity_padded=False,
    )
    rec_plane, conv_plane = abi.planes[0], abi.planes[1]
    paired = plan.attention == "kda" and model.cache_policy.cache_allocator == "paired_sfa"
    compact_conv = paired and recoverssm_active
    rec_bytes = rec_plane.exact_bytes() if paired else round(spec_plan.recurrent_bytes)
    conv_bytes = conv_plane.exact_bytes() if compact_conv else round(spec_plan.conv_bytes)
    if rec_bytes <= 0 or conv_bytes <= 0:
        raise ModelingError(
            f"recurrent_state_plan_empty:layer={abi.native_layer}:attn={plan.attention}:"
            f"rec_bytes={rec_bytes}:conv_bytes={conv_bytes}"
        )
    conv_total_slots = max(1, abi.history_slots) + (0 if compact_conv else rollback_slots)
    planes: list[CachePlaneABI] = [
        replace(
            rec_plane,
            write_trigger="accepted_commit" if recoverssm_active else "append",
            bytes_per_unit=rec_bytes,
        ),
        replace(
            conv_plane,
            logical_shape=(conv_plane.logical_shape[0], conv_total_slots),
            physical_shape=(conv_plane.physical_shape[0], conv_total_slots),
            offset_in_page=rec_bytes,
            bytes_per_unit=conv_bytes,
        ),
    ]
    replay_bytes = int(round(spec_plan.replay_bytes))
    if replay_bytes > 0:
        q_slots = max(1, int(spec_plan.query_tokens))
        planes.append(CachePlaneABI(
            plane_id="replay_records",
            plane_kind="payload",
            logical_axes=("verify_slot", "record_byte"),
            logical_shape=(q_slots, max(1, replay_bytes // q_slots)),
            physical_shape=(q_slots, max(1, replay_bytes // q_slots)),
            dtype=DTypeCode.UINT8,
            layout="ND",
            offset_in_page=0 if paired else rec_bytes + conv_bytes,
            allocation_frequency="request_slot",
            write_trigger="verify",
            bytes_per_unit=replay_bytes,
        ))
    return replace(
        abi,
        planes=tuple(planes),
        checkpoint_digest=checkpoint_digest,
        rollback_slots=rollback_slots,
        checkpoint_slots=1 if recoverssm_active else 0,
        record_shape=rec_plane.logical_shape if recoverssm_active else (),
        record_dtype=rec_plane.dtype if recoverssm_active else "",
    )


def resolve_vllm_ascend_index_kernel_block_size(
    model: ModelSpec,
    *,
    kv_block_size: int,
    explicit_kernel_block_size: Slot[int] = EMPTY_SLOT,
    require_v1_bounds: bool = True,
) -> int:
    """Select and validate the vLLM-Ascend index kernel page size separately from manager blocks."""
    has_indexer = any(bool(p.indexer or p.owns_index_k) for p in model.layer_plans)
    if not has_indexer:
        return int(kv_block_size)
    mgr = int(kv_block_size)
    if explicit_kernel_block_size.present:
        kblock = explicit_kernel_block_size.value
        validate_index_cache_page_geometry(mgr, kblock, require_v1_bounds=require_v1_bounds)
        return kblock
    is_paired_sfa = model.cache_policy.cache_allocator == "paired_sfa"
    if is_paired_sfa:
        kblock = VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE
        validate_index_cache_page_geometry(mgr, kblock, require_v1_bounds=require_v1_bounds)
        return kblock
    if mgr in VLLM_ASCEND_SUPPORTED_INDEX_KERNEL_BLOCK_SIZES:
        validate_index_cache_page_geometry(mgr, mgr, require_v1_bounds=require_v1_bounds)
        return mgr
    for cand in reversed(VLLM_ASCEND_SUPPORTED_INDEX_KERNEL_BLOCK_SIZES):
        if mgr >= cand and mgr % cand == 0:
            validate_index_cache_page_geometry(mgr, cand, require_v1_bounds=require_v1_bounds)
            return cand
    if INDEX_KERNEL_BLOCK_ALIGN <= mgr <= INDEX_KERNEL_BLOCK_MAX and mgr % INDEX_KERNEL_BLOCK_ALIGN == 0:
        return mgr
    validate_index_cache_page_geometry(
        mgr, VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE, require_v1_bounds=require_v1_bounds,
    )
    return VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE


def _has_region_declaration(
    cache_policy: ModelCachePolicy, region: str, *, plan: LayerPlan, phase: str,
) -> bool:
    keys = (f"{region}:{phase}", region) if phase else (region,)
    for layer_entry in cache_policy.layer_cache_representations:
        if layer_entry.layer_index == plan.index:
            if any(spec.region_key in keys for spec in layer_entry.regions):
                return True
            break
    return any(spec.region_key in keys for spec in cache_policy.cache_representations)


def _apply_vllm_index_overlay(
    abi: CacheStateABI,
    *,
    model: ModelSpec,
    plan: LayerPlan,
    native_float: str,
    checkpoint_digest: str,
    placement: CachePlacementRule,
    kv_block_size: int = DEFAULT_KV_BLOCK_SIZE,
    kernel_block_size: Slot[int] = EMPTY_SLOT,
    phase: str = "decode",
    scale_dtype: str,
) -> CacheStateABI:
    """Apply explicit ``cache_representations``, E8M0 scale groups, and exact KPool ``index_tail``."""
    cache_policy = model.cache_policy
    if _has_region_declaration(cache_policy, "index_k", plan=plan, phase=phase):
        resolved_format = _resolve_index_cache_format(model, plan, phase=phase)
        if not resolved_format.present:
            raise ModelingError(f"index_cache_format_missing:{plan.index}")
        planes = list(_row_planes_from_format(
            resolved_format.value,
            int(plan.index_dim),
            prefix=f"l{abi.native_layer}.index_k",
            block_size=kv_block_size,
        ))
    else:
        scale_code = parse_optional_dtype_code(scale_dtype)
        planes = list(_materialize_plane_bytes(tuple(
            replace(plane, dtype=scale_code, bytes_per_unit=0)
            if plane.plane_kind == "scale" and isinstance(scale_code, DTypeCode) and plane.dtype != scale_code else plane
            for plane in abi.planes if plane.plane_kind != "scale" or isinstance(scale_code, DTypeCode)
        )))
    idx_dim = int(plan.index_dim or planes[0].logical_shape[-1])
    for i, plane in enumerate(planes):
        if plane.plane_kind == "scale" and plane.dtype == DTypeCode.FP8_E8M0:
            groups = _ceil_div(idx_dim, MXFP_GROUP_SIZE)
            target_shape = (1, groups) if len(plane.logical_axes) == 2 else (groups,)
            if plane.logical_shape != target_shape:
                planes[i] = replace(
                    plane,
                    logical_shape=target_shape,
                    physical_shape=target_shape,
                    group_axes=(len(target_shape) - 1,),
                    group_extents=(MXFP_GROUP_SIZE,),
                    bytes_per_unit=groups,
                )
    pool = max(1, int(abi.pooling_ratio))
    tail_slots = 0
    if pool > 1:
        planes = [replace(p, allocation_frequency="token_group") for p in planes]
        if str(plan.attention or "").lower() == "gqa":
            tail_slots = 2 * pool
            tail_bytes = tail_slots * idx_dim * int(dtype_bytes(native_float))
            tail_plane = CachePlaneABI(
                plane_id="index_tail",
                plane_kind="suffix",
                logical_axes=("tail_slot", "index_dim"),
                logical_shape=(tail_slots, idx_dim),
                physical_shape=(tail_slots, idx_dim),
                dtype=parse_dtype_code(native_float),
                layout="ND",
                allocation_frequency="request_slot",
                write_trigger="append",
                bytes_per_unit=tail_bytes,
            )
        else:
            caller = cache_policy.native_keypool_caller
            raw_cap = caller.value.tail_capacity if (caller.present and caller.value.tail_capacity > 0) else pool
            tail_slots = max(1, int(raw_cap))
            tail_bytes = tail_slots * 2 * idx_dim * SCALE_BYTES_FP32
            tail_plane = CachePlaneABI(
                plane_id="index_tail",
                plane_kind="suffix",
                logical_axes=("tail_slot", "vector", "index_dim"),
                logical_shape=(tail_slots, 2, idx_dim),
                physical_shape=(tail_slots, 2, idx_dim),
                dtype=DTypeCode.FP32,
                layout="ND",
                allocation_frequency="request_slot",
                write_trigger="append",
                bytes_per_unit=tail_bytes,
            )
        planes.append(tail_plane)
    eff_kernel_block = kernel_block_size.value_or(abi.effective_kernel_block_size)
    return replace(
        abi,
        planes=tuple(planes),
        checkpoint_digest=checkpoint_digest,
        recipe_abi_id=f"index_k_{planes[0].dtype}_pool{pool}",
        kernel_block_size=eff_kernel_block,
        tail_slots=tail_slots,
        placement=placement,
    )


def _schema_kv_tag(
    kv_mode: str,
    kv_scale_dtype: str,
    *,
    is_mla: bool,
    has_faquant: bool,
    native_float: str,
) -> str:
    if kv_mode == _TURBOQUANT_KV_DTYPE:
        if not is_mla:
            raise ModelingError("turboquant_requires_latent_attention")
        # The packed row replaces the generic latent planes after placement.
        return "FLOAT"
    if kv_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel":
        return "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    if kv_mode == "fp8_e4m3":
        return "MXFP8" if kv_scale_dtype in {"e8m0", DTypeCode.FP8_E8M0} else "FP8_E4M3"
    if kv_mode == "int8":
        if is_mla:
            return "INT8_DYNAMIC"
        return "FAQUANT" if has_faquant else "C8"
    if kv_mode == "fp32" or kv_mode == native_float:
        return "FLOAT"
    return kv_mode.upper()


def _resolve_layer_index_scale_dtype(
    raw_tag: str, *, resolved_dtype: str, default_scale: str,
) -> str:
    if resolved_dtype not in {"int8", "fp8_e4m3"}:
        return ""
    if resolved_dtype == "fp8_e4m3" and "MXFP8" in raw_tag.strip().upper():
        return "e8m0"
    scale = default_scale.strip().lower()
    if scale in {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"}:
        return _normalize_scale_dtype(scale)[0]
    if resolved_dtype == "int8":
        return "fp16"
    return "fp32"


def _schema_index_tag(index_dtype: str, index_scale_dtype: str, *, native_float: str) -> str:
    if index_dtype == "fp8_e4m3":
        return "MXFP8" if index_scale_dtype in {"e8m0", DTypeCode.FP8_E8M0} else "FP8_E4M3"
    if index_dtype == "int8":
        return "INT8"
    if index_dtype == native_float:
        return "FLOAT"
    return index_dtype.upper()


def _build_engram_or_ple_abi(
    model: ModelSpec,
    plan: LayerPlan,
    *,
    native_layer: int,
    native_float: str,
    engram_offload: bool,
    checkpoint_digest: str,
    phase: str,
    role: str,
    speculative_k: int = 0,
) -> CacheStateABI:
    if _is_ple_engram(model, plan):
        engram = model.engram
        source = dict(engram.value.source) if engram.present else {}
        ple_conv_k = wire_integer(source.get("ple_conv_kernel_size", DEFAULT_CONV_KERNEL_SIZE), "ple_conv_kernel_size")
        max_ngram = max(1, engram.value.max_ngram) if engram.present else 1
        ple_hist = max(1, (ple_conv_k - 1) * max_ngram) + max(0, speculative_k)
        hc_mult = max((layer.hc_mult or 1 for layer in model.layer_plans), default=1)
        ple_dim = int(model.hidden_size)
        return CacheStateABI(
            scope="target",
            native_layer=native_layer,
            component_role="ple_conv_state",
            producer_key=f"target.l{native_layer}.ple_conv_state",
            planes=(CachePlaneABI(
                plane_id="ple_conv_state",
                plane_kind="payload",
                logical_axes=("history_slot", "hc_mult", "ple_dim"),
                logical_shape=(ple_hist, hc_mult, ple_dim),
                physical_shape=(ple_hist, hc_mult, ple_dim),
                dtype=parse_dtype_code(native_float),
                layout="ND",
                allocation_frequency="request_slot",
                write_trigger="append",
                bytes_per_unit=ple_hist * hc_mult * ple_dim * int(dtype_bytes(native_float)),
            ),),
            phase=parse_execution_phase(phase),
            deployment_role=parse_deployment_role(role),
            checkpoint_digest=checkpoint_digest,
            recipe_abi_id="ple_conv_state",
            history_slots=ple_hist,
            placement=CachePlacementRule(token_ownership_axis="none", memory_tier="hbm"),
        )
    if not model.engram.present:
        raise ModelingError(f"engram_table_spec_missing:layer={native_layer}")
    engram_spec = model.engram.value
    matched_tables = tuple(table for table in engram_spec.tables if table.layer_id == native_layer)
    if not matched_tables:
        raise ModelingError(f"engram_table_spec_missing:layer={native_layer}")
    table_slots = sum(table.rows for table in matched_tables)
    table_dim = matched_tables[0].width
    row_b = engram_spec.row_bytes or (table_dim * int(dtype_bytes(native_float)))
    storage_mode = (engram_spec.storage_mode or "device_bf16").lower()
    table_dtype = "fp8_e4m3" if "fp8" in storage_mode else ("int8" if "int8" in storage_mode else native_float)
    total_bytes = int(round(float(table_slots) * row_b))
    return CacheStateABI(
        scope="target",
        native_layer=native_layer,
        component_role="engram_table",
        producer_key=f"target.l{native_layer}.engram_table",
        planes=(CachePlaneABI(
            plane_id="engram_table",
            plane_kind="payload",
            logical_axes=("slot", "embed_dim"),
            logical_shape=(table_slots, table_dim),
            physical_shape=(table_slots, table_dim),
            dtype=parse_dtype_code(table_dtype),
            layout="ND",
            allocation_frequency="checkpoint",
            write_trigger="load",
            bytes_per_unit=total_bytes,
        ),),
        phase=parse_execution_phase(phase),
        deployment_role=parse_deployment_role(role),
        checkpoint_digest=checkpoint_digest,
        recipe_abi_id="engram_host_or_hbm_table",
        placement=CachePlacementRule(
            token_ownership_axis="none",
            memory_tier="dram" if engram_offload else "hbm",
        ),
    )


def _collect_delegated_cache_rules(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    *,
    hw: str,
    native_float: str,
    effective_opts: Mapping[str, JsonValue],
    role: str,
    kv_block_size: int,
    kv_mode: str,
    kv_scale_dtype: str,
    has_faquant: bool,
    default_idx_dtype: str,
    index_scale_dtype: str,
    disps: list[tuple[str, str, str]],
) -> tuple[
    CacheQuantRule,
    dict[int, tuple[str, str, bool]],
    dict[int, str],
    set[int],
    dict[int, LayerPlan],
    str,
    bool,
    bool,
]:
    plans = model.layer_plans
    has_mla = any(str(p.attention).lower() == "mla" for p in plans)
    explicit_kv = bool(effective_opts.get("kv_cache_dtype_explicit", False))
    opt_kv_raw = str(effective_opts.get("kv_cache_dtype") or "").strip().upper()
    use_explicit_kv = explicit_kv and bool(opt_kv_raw) and opt_kv_raw not in {"AUTO", "NONE"}
    explicit_idx = bool(effective_opts.get("indexer_kv_dtype_explicit", False))
    opt_idx_raw = str(effective_opts.get("indexer_kv_dtype") or "").strip().lower()
    use_explicit_idx = explicit_idx and opt_idx_raw not in _AUTO_INDEX_TAGS
    has_layer_kv = (
        checkpoint.cache_rule.scope == "target"
        and bool(checkpoint.cache_rule.layer_scoped_kv)
        and not use_explicit_kv
    )
    scoped_index_tags = (
        dict(checkpoint.cache_rule.layer_scoped_index)
        if checkpoint.cache_rule.scope == "target" and not use_explicit_idx else {}
    )
    any_faquant = has_faquant
    any_mxfp_gqa = (kv_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel")
    layer_kv_tags: list[tuple[int, str]] = []
    layer_idx_tags: list[tuple[int, str]] = []
    layer_idx_scales: dict[int, str] = {}
    layer_kv_meta: dict[int, tuple[str, str, bool]] = {}
    unaligned_mxfp_layers: set[int] = set()
    plan_by_native: dict[int, LayerPlan] = {}
    eff_kv_scale = "" if kv_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel" else kv_scale_dtype

    for p in plans:
        n_id = p.native_layer_id if p.native_layer_id >= 0 else p.index
        plan_by_native[n_id] = p
        attn = str(p.attention or model.attention).lower()
        l_mode, l_scale, l_faq = kv_mode, kv_scale_dtype, has_faquant
        if has_layer_kv and attn not in {"kda", "gdn"}:
            l_mode, l_scale, l_faq, l_disps = _detect_kv_mode(
                checkpoint, hw=hw, native_float=native_float, effective_opts=effective_opts,
                is_mla=(attn == "mla"), is_window_compressed_mla=_is_window_compressed_mla(p),
                kv_tag_override=Slot.of(checkpoint.cache_rule.kv_tag_for_layer(Slot.of(n_id))),
            )
            for item in l_disps:
                if item not in disps:
                    disps.append(item)
            any_faquant = any_faquant or l_faq
            any_mxfp_gqa = any_mxfp_gqa or (l_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel")
            if not eff_kv_scale and l_scale and l_mode != "qk_mxfp8_dynamic_v_mxfp8_per_channel":
                eff_kv_scale = l_scale
        if attn not in {"kda", "gdn"} and p.cache_kind != "none":
            if attn == "gqa" and l_mode == "int8" and role in {"pd_disaggregated", "pd_prefill", "pd_decode"}:
                raise ModelingError("MooncakeConnector does not support C8 KV cache quantization on GQA models")
            producer_dtype = kv_producer_dtype(l_mode, native_float, is_mla=attn == "mla", role=role)
            if producer_dtype != l_mode:
                l_mode = producer_dtype
                disps.append((
                    "kv_cache_c8_producer",
                    "downgraded",
                    f"scope=target:layer={n_id}:kv_c8_producer_role_keeps_native_{native_float}",
                ))
            layer_kv_meta[n_id] = (l_mode, l_scale, l_faq)
            h_dim = int(p.head_dim or model.head_dim)
            v_dim = int(p.v_head_dim or h_dim)
            if (
                attn != "mla"
                and l_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel"
                and (
                    kv_block_size % MXFP_KV_SCALE_GROUP_SIZE != 0
                    or h_dim % MXFP_KV_SCALE_GROUP_SIZE != 0
                    or v_dim % MXFP_KV_NZ_DIM_FRAG != 0
                )
            ):
                unaligned_mxfp_layers.add(n_id)
                layer_kv_tags.append((n_id, "FLOAT"))
            else:
                layer_kv_tags.append((
                    n_id,
                    _schema_kv_tag(l_mode, l_scale, is_mla=(attn == "mla"), has_faquant=l_faq, native_float=native_float),
                ))
        if (p.indexer or p.owns_index_k) and (
            p.owns_index_k or p.index_k_owner_layer_id < 0 or p.index_k_owner_layer_id == p.index
        ):
            raw_l_idx = scoped_index_tags.get(n_id)
            l_idx_scale = index_scale_dtype
            layer_scale = ""
            if raw_l_idx is None and not use_explicit_idx and model.quant.present:
                base_quant = model.quant.value
                layer_quant = apply_layer_quant_override(base_quant, p)
                if (layer_quant.index_dtype, layer_quant.index_scale_dtype) != (
                    base_quant.index_dtype, base_quant.index_scale_dtype,
                ):
                    raw_l_idx = layer_quant.index_dtype
                    layer_scale = layer_quant.index_scale_dtype
            l_idx = default_idx_dtype
            if raw_l_idx is not None:
                l_idx = _resolve_index_dtype(raw_l_idx, hw=hw, native_float=native_float)
                inherited_scale = l_idx_scale if l_idx == default_idx_dtype else ""
                l_idx_scale = _resolve_layer_index_scale_dtype(
                    raw_l_idx, resolved_dtype=l_idx, default_scale=layer_scale or inherited_scale,
                )
            layer_idx_tags.append((n_id, _schema_index_tag(l_idx, l_idx_scale, native_float=native_float)))
            layer_idx_scales[n_id] = l_idx_scale

    rule = CacheQuantRule(
        kv_tag=_schema_kv_tag(kv_mode, eff_kv_scale, is_mla=has_mla, has_faquant=has_faquant, native_float=native_float),
        index_tag=_schema_index_tag(default_idx_dtype, index_scale_dtype, native_float=native_float),
        kv_scale_dtype=eff_kv_scale,
        index_scale_dtype=index_scale_dtype,
        kv_offset_dtype=checkpoint.cache_rule.kv_offset_dtype,
        layer_scoped_kv=tuple(layer_kv_tags),
        layer_scoped_index=tuple(layer_idx_tags),
        provenance=checkpoint.cache_rule.provenance,
    )
    return rule, layer_kv_meta, layer_idx_scales, unaligned_mxfp_layers, plan_by_native, eff_kv_scale, any_faquant, any_mxfp_gqa


def _cache_placement_for_layer(
    model: ModelSpec,
    plan: LayerPlan,
    parallel: ParallelSpec,
    *,
    stage: int,
    base: CachePlacementRule,
) -> CachePlacementRule:
    is_mla_p = str(plan.attention or model.attention).lower() == "mla"
    _, tp_gather, _ = layer_dcp_factors(plan, parallel)
    pcp = max(1, int(parallel.pcp or 1))
    cp_shard = max(1, tp_gather * pcp)
    ranks = tuple(range(cp_shard)) if cp_shard > 1 else ()
    if is_mla_p:
        tok_ax: TokenOwnershipAxis = "dcp_head" if parallel.cp > 1 else ("cp_striped" if pcp > 1 else "replicated")
        return CachePlacementRule(
            pp_stage=stage,
            rank_ids=ranks,
            token_ownership_axis=tok_ax,
            replication_factor=max(1, parallel.tp // max(1, tp_gather)),
        )
    kv_heads = max(1, int(plan.num_kv_heads or plan.num_heads or model.num_kv_heads or model.num_heads or 1))
    raw_rep = max(1, parallel.tp // kv_heads)
    tok_ax = "dcp_head" if tp_gather > 1 else ("cp_striped" if pcp > 1 else base.token_ownership_axis)
    return replace(
        base,
        pp_stage=stage,
        rank_ids=ranks,
        token_ownership_axis=tok_ax,
        replication_factor=max(1, raw_rep // max(1, tp_gather)),
    )


def _index_placement_for_layer(
    model: ModelSpec,
    parallel: ParallelSpec,
    *,
    stage: int,
) -> CachePlacementRule:
    """Resolve index-K placement using ``dcp_indexer_sharded`` and shared 1-head replication."""
    idx_sharded = bool(parallel.cp > 1 and dcp_indexer_sharded(model))
    idx_dcp = min(max(1, parallel.tp), max(1, parallel.cp)) if idx_sharded else 1
    pcp = max(1, int(parallel.pcp or 1))
    cp_shard = max(1, idx_dcp * pcp)
    tok_ax: TokenOwnershipAxis = "dcp_head" if idx_dcp > 1 else ("cp_striped" if pcp > 1 else "replicated")
    return CachePlacementRule(
        pp_stage=stage,
        rank_ids=tuple(range(cp_shard)) if cp_shard > 1 else (),
        token_ownership_axis=tok_ax,
        replication_factor=max(1, parallel.tp // idx_dcp),
    )


def _finalize_kv_cache_abi(
    abi: CacheStateABI,
    model: ModelSpec,
    plan: LayerPlan,
    *,
    parallel: ParallelSpec,
    cache_policy: ModelCachePolicy,
    stage: int,
    kv_block_size: int,
    phase: str,
    native_float: str,
    ckpt_digest: str,
    eff_kv_scale: str,
    l_mode: str,
    l_scale: str,
    l_faq: bool,
    unaligned_mxfp: bool,
    cache_tag: str = "",
    draft_cap: Slot[int] = EMPTY_SLOT,
) -> CacheStateABI:
    is_mla = str(plan.attention or model.attention).lower() == "mla"
    comp_ratio = 1 if abi.component_role == "window_kv" else abi.compression_ratio
    place = _cache_placement_for_layer(model, plan, parallel, stage=stage, base=abi.placement)
    channel_quant = (
        dense_c8_channel_quantization(
            plan, cache_tag, native_float,
            local_kv_heads(plan.num_kv_heads or model.num_kv_heads, parallel.tp), kv_block_size,
        )
        if l_mode == "int8" and not l_faq else EMPTY_SLOT
    )
    planes: tuple[CachePlaneABI, ...]
    if l_mode == _TURBOQUANT_KV_DTYPE:
        v4 = plan.mla_variant == "latent_mqa"
        row_bytes = _TURBOQUANT_V4_ROW_BYTES if v4 else _TURBOQUANT_SFA_ROW_BYTES
        recipe = "turboquant_v4" if v4 else "turboquant_sfa"
        planes = (CachePlaneABI(
            plane_id="turboquant_packet", plane_kind="payload", logical_axes=("byte",),
            logical_shape=(row_bytes,), physical_shape=(row_bytes,), dtype=DTypeCode.UINT8,
            layout="ND", allocation_frequency="token", write_trigger="append",
            bytes_per_unit=row_bytes,
        ),)
    elif unaligned_mxfp:
        n_kv = int(plan.num_kv_heads or model.num_kv_heads or model.num_heads)
        h_dim = int(plan.head_dim or model.head_dim)
        v_dim = int(plan.v_head_dim or h_dim)
        planes = _build_unaligned_mxfp_gqa_planes(
            local_heads=local_kv_heads(n_kv, parallel.tp), head_dim=h_dim,
            v_head_dim=v_dim, kv_block_size=kv_block_size,
        )
        recipe = "qk_mxfp8_dynamic_v_mxfp8_per_channel"
    elif (not is_mla) and l_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel":
        planes = _append_mxfp_page_padding(abi.planes)
        recipe = "qk_mxfp8_dynamic_v_mxfp8_per_channel"
    elif channel_quant.present:
        quant_by_plane = dict(zip(("k_payload", "v_payload"), channel_quant.value, strict=True))
        planes = _materialize_plane_bytes(tuple(
            replace(
                plane, layout="PA_NZ",
                physical_shape=(binding.parameter_shape[0], binding.parameter_shape[1] // DENSE_C8_NZ_D0,
                                kv_block_size, DENSE_C8_NZ_D0),
                scale_dtype=binding.compute_dtype, offset_dtype=binding.compute_dtype,
                channel_quantization=Slot.of(binding),
            ) if (binding := quant_by_plane.get(plane.plane_id)) is not None else plane
            for plane in abi.planes
        ))
        recipe = channel_quant.value[0].recipe
    else:
        region = (
            "window" if abi.component_role == "window_kv"
            else ("compressed_kv" if abi.component_role == "compressed_kv" else "mla_kv")
        )
        has_region_decl = is_mla and _has_region_declaration(cache_policy, region, plan=plan, phase=phase)
        if has_region_decl:
            planes = _row_planes_from_format(
                cache_format(model, region, plan=Slot.of(plan), phase=phase),
                int(plan.cache_row_elements),
                prefix=f"{abi.scope}.l{abi.native_layer}.{region}",
                block_size=kv_block_size,
            )
            p_dt = planes[0].dtype
            s_dt = next((pl.dtype for pl in planes if pl.plane_kind == "scale"), native_float)
            recipe = f"mla_{p_dt}_{s_dt}"
        else:
            mqsmla = (
                _mqsmla_stack_planes(plan, l_scale)
                if (is_mla and abi.component_role in {"window_kv", "compressed_kv"} and l_mode == "fp8_e4m3")
                else EMPTY_SLOT
            )
            if mqsmla.present:
                planes = mqsmla.value
            else:
                planes = _materialize_plane_bytes(abi.planes)
                if l_scale and l_scale != eff_kv_scale:
                    l_scale_code = parse_dtype_code(l_scale)
                    planes = tuple(
                        replace(
                            pl, dtype=l_scale_code, scale_dtype=l_scale_code,
                            bytes_per_unit=replace(pl, dtype=l_scale_code).exact_bytes(),
                        )
                        if pl.plane_kind == "scale" else pl
                        for pl in planes
                    )
            recipe = (
                f"mla_{l_mode}_{l_scale or native_float}" if is_mla
                else ("gqa_faquant" if l_faq else f"gqa_{l_mode}")
            )
    cp_interleave = kv_block_size if len(place.rank_ids) > 1 else abi.cp_interleave_size
    return replace(
        abi, planes=planes, checkpoint_digest=ckpt_digest, recipe_abi_id=recipe,
        compression_ratio=comp_ratio, placement=place, cp_interleave_size=cp_interleave,
        draft_context_cap=draft_cap if draft_cap.present else abi.draft_context_cap,
    )


def _build_compressor_state_abis(
    plans: Sequence[LayerPlan],
    *,
    stage_for: Callable[[LayerPlan], int],
    ckpt_digest: str,
    role: str,
    phase: str,
) -> list[CacheStateABI]:
    """Emit FP32 ``compressor_state`` / ``index_compressor_state`` ABIs matching ``catalog.cache``."""
    out: list[CacheStateABI] = []
    for p in plans:
        n_id = p.native_layer_id if p.native_layer_id >= 0 else p.index
        rows = int(p.compressor_state_rows or 0)
        if rows <= 0:
            continue
        stage = stage_for(p)
        width = max(1, int(p.compressor_width or 1))
        if p.owns_long_kv:
            h_dim = int(p.head_dim or 1)
            shape = (rows, 2, width, h_dim)
            n_bytes = math.prod(shape) * SCALE_BYTES_FP32
            out.append(CacheStateABI(
                scope="target", native_layer=n_id, component_role="compressor_state",
                producer_key=f"target.l{n_id}.compressor_state",
                planes=(CachePlaneABI(
                    plane_id="compressor_state", plane_kind="payload",
                    logical_axes=("state_row", "kv", "width", "dim"),
                    logical_shape=shape, physical_shape=shape, dtype=DTypeCode.FP32, layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=n_bytes,
                ),),
                phase=parse_execution_phase(phase), deployment_role=parse_deployment_role(role), checkpoint_digest=ckpt_digest,
                recipe_abi_id="compressor_state_fp32",
                placement=CachePlacementRule(pp_stage=stage, token_ownership_axis="replicated"),
            ))
        if p.owns_index_k and p.index_input == "hidden" and p.compress_ratio > 0:
            idx_dim = int(p.index_dim or 1)
            shape = (rows, 2, width, idx_dim)
            n_bytes = math.prod(shape) * SCALE_BYTES_FP32
            out.append(CacheStateABI(
                scope="target", native_layer=n_id, component_role="compressor_state",
                producer_key=f"target.l{n_id}.index_compressor_state",
                planes=(CachePlaneABI(
                    plane_id="index_compressor_state", plane_kind="payload",
                    logical_axes=("state_row", "kv", "width", "dim"),
                    logical_shape=shape, physical_shape=shape, dtype=DTypeCode.FP32, layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=n_bytes,
                ),),
                phase=parse_execution_phase(phase), deployment_role=parse_deployment_role(role), checkpoint_digest=ckpt_digest,
                recipe_abi_id="index_compressor_state_fp32",
                placement=CachePlacementRule(pp_stage=stage, token_ownership_axis="replicated"),
            ))
    return out


def _apply_aliased_window_backing_tags(
    model: ModelSpec,
    parallel: ParallelSpec,
    *,
    stage_map: Sequence[int],
    kv_block_size: int,
    draft_kind: str,
    speculative_k: int,
    kv_abis: list[CacheStateABI],
    idx_abis: list[CacheStateABI],
    rec_abis: list[CacheStateABI],
) -> None:
    """Stamp ``page_group`` / ``overlay_region`` / ``alias_of`` matching ``cache_pools`` backings."""
    contract = resolve_pool_allocator_contract(
        model, parallel, block_size=Slot.of(kv_block_size),
        draft_kind=Slot.of(draft_kind) if speculative_k > 0 and draft_kind else EMPTY_SLOT,
        query_tokens=Slot.of(1 + max(0, speculative_k)),
    )
    if contract.pool_regime != REGIME_ALIASED_WINDOW_COMPRESSED:
        return
    pp = max(1, int(parallel.pp))
    last_stage = pp - 1
    owner_pg: dict[int, tuple[str, str]] = {}
    win_alias: dict[int, tuple[str, str]] = {}
    draft_alias: dict[int, tuple[str, str]] = {}
    def layer_index(plan: LayerPlan) -> int:
        return plan.index

    for st in range(pp):
        st_plans = [p for p in model.layer_plans if (stage_map[p.index] if p.index < len(stage_map) else last_stage) == st]
        owners = sorted((p for p in st_plans if p.owns_long_kv), key=layer_index)
        swas = sorted((p for p in st_plans if int(p.window or 0) > 0), key=layer_index)
        if not owners:
            continue
        n_back = len(owners)
        for slot_idx, own in enumerate(owners):
            o_nid = own.native_layer_id if own.native_layer_id >= 0 else own.index
            pg = f"s{st}.alias_backing_{slot_idx}"
            o_key = f"target.l{o_nid}.compressed_kv"
            owner_pg[o_nid] = (pg, o_key)
            for sp in swas[slot_idx::n_back]:
                s_nid = sp.native_layer_id if sp.native_layer_id >= 0 else sp.index
                win_alias[s_nid] = (pg, o_key)
            if st == last_stage:
                draft_alias[slot_idx] = (pg, o_key)
    for i, a in enumerate(kv_abis):
        if a.scope == "target" and a.component_role == "compressed_kv" and a.native_layer in owner_pg:
            pg, _ = owner_pg[a.native_layer]
            kv_abis[i] = replace(a, page_group=pg, overlay_region="compressed_kv")
        elif a.scope == "target" and a.component_role == "window_kv" and a.native_layer in win_alias:
            pg, o_key = win_alias[a.native_layer]
            kv_abis[i] = replace(a, page_group=pg, overlay_region="window_kv", alias_of=o_key)
        elif a.scope == "draft" and a.component_role == "window_kv" and a.native_layer in draft_alias:
            pg, o_key = draft_alias[a.native_layer]
            kv_abis[i] = replace(a, page_group=pg, overlay_region="draft_window_kv", alias_of=o_key)
    for i, a in enumerate(idx_abis):
        if a.scope == "target" and a.native_layer in owner_pg:
            pg, _ = owner_pg[a.native_layer]
            idx_abis[i] = replace(a, page_group=pg, overlay_region="index_k")
    for i, a in enumerate(rec_abis):
        if a.scope == "target" and a.component_role == "compressor_state" and a.native_layer in owner_pg:
            pg, _ = owner_pg[a.native_layer]
            rec_abis[i] = replace(a, page_group=pg, overlay_region="compressor_state")


def _is_dspark_c8_mla_active(
    *,
    draft_kind: str,
    draft_spec: DraftSpec,
    hw: str,
    effective_opts: Mapping[str, JsonValue],
) -> bool:
    """True when 5-layer MLA DSpark C8 KV cache is active via track/mechanism options."""
    if hw not in {"a3", "a5"} or draft_kind != "dspark":
        return False
    if draft_spec.attention_kind.strip().lower() != "mla":
        return False
    if draft_spec.kv_dtype.strip():
        return False
    raw_excluded = effective_opts.get("exclude_optimizations")
    excluded = {str(item).strip() for item in raw_excluded} if isinstance(raw_excluded, list) else set()
    if "latent_moe_dspark_c8_mla" in excluded or "dspark_mla_c8_quant_mla" in excluded:
        return False
    if effective_opts.get("latent_moe_dspark_c8_mla") is not None:
        return bool(effective_opts.get("latent_moe_dspark_c8_mla"))
    return bool(effective_opts.get("include_proposed_pr", False))


def _resolve_draft_kv_tag(
    model: ModelSpec,
    *,
    draft_kind: str,
    draft_spec: DraftSpec,
    hw: str,
    parallel: ParallelSpec,
    kv_mode: str,
    speculative_k: int,
    checkpoint: CheckpointQuantMap,
    effective_opts: Mapping[str, JsonValue],
) -> str:
    """Resolve draft-specific KV dtype override before inheriting target cache rules."""
    method = str(effective_opts.get("spec_method") or draft_kind)
    if not draft_compatible_with_spec_method(draft_spec, method):
        raise ModelingError(f"draft_structure_incompatible_for_speculative_method:{method}:{draft_spec.kind}")
    dspark_c8 = _is_dspark_c8_mla_active(
        draft_kind=draft_kind, draft_spec=draft_spec, hw=hw, effective_opts=effective_opts,
    )
    companion_kv = ""
    if any(row.method == method for row in list_speculative_companions(model.name)):
        companion = resolve_speculative_companion(
            model.name, target_tp=parallel.tp, target_kv_dtype=kv_mode, hw_family=hw,
            method=Slot.of(method), num_speculative_tokens=Slot.of(speculative_k), dspark_c8_mla=dspark_c8,
        )
        companion_kv = companion.draft_kv_cache_dtype
    if companion_kv:
        return companion_kv.upper()
    if dspark_c8:
        return "FP8_E4M3" if hw == "a5" else "INT8"
    if draft_spec.kv_dtype.strip():
        return draft_spec.kv_dtype.strip().upper()
    if bool(effective_opts.get("kv_cache_dtype_explicit", False)):
        opt_kv = str(effective_opts.get("kv_cache_dtype") or "").strip().upper()
        if opt_kv and opt_kv not in {"AUTO", "NONE"}:
            return opt_kv
    return checkpoint.cache_rule.kv_tag or kv_mode.upper()


_draft_layer_plans: Callable[[ModelSpec, str], tuple[LayerPlan, ...]] = _catalog_draft_layer_plans


def _append_draft_cache_abis(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    *,
    hw: str,
    delegated_rule: CacheQuantRule,
    parallel: ParallelSpec,
    effective_opts: Mapping[str, JsonValue],
    cache_policy: ModelCachePolicy,
    last_stage: int,
    kv_block_size: int,
    index_kernel_block_size: Slot[int] = EMPTY_SLOT,
    role: str,
    phase: str,
    native_float: str,
    ckpt_digest: str,
    kv_mode: str,
    eff_kv_scale: str,
    has_faquant: bool,
    speculative_k: int,
    recoverssm_active: bool,
    disps: list[tuple[str, str, str]],
    kv_abis: list[CacheStateABI],
    idx_abis: list[CacheStateABI],
    rec_abis: list[CacheStateABI],
) -> str:
    """Append active neural speculative draft (MTP / DSpark) cache ABIs on the final PP stage.

    [Cohesive-Pipeline] Single-pass speculative draft KV, indexer, and recurrent cache ABI emission.
    """
    spec_method = str(effective_opts.get("spec_method") or "").strip().lower()
    aux = model.auxiliary.value if model.auxiliary.present else None
    if speculative_k <= 0 or aux is None or spec_method in ZERO_NEURAL_DRAFT_METHODS:
        return ""
    draft_kind = (
        "dspark" if (spec_method in {"dspark", "dflash"} and aux.dspark.present)
        else ("mtp" if aux.mtp.present else ("dspark" if aux.dspark.present else ""))
    )
    d_plans = _draft_layer_plans(model, draft_kind) if draft_kind else ()
    if not d_plans:
        return draft_kind
    draft_spec = optional_draft_spec(model, draft_kind)
    raw_dml = _numeric_option(effective_opts, "draft_max_model_len", 0)
    cap_hint: tuple[tuple[str, JsonValue], ...] = (("draft_max_model_len", raw_dml),) if raw_dml > 0 else ()
    d_cap_val = effective_draft_context_cap(draft_spec, cap_hint)
    d_cap = Slot.of(d_cap_val) if d_cap_val > 0 else EMPTY_SLOT

    explicit_kv = bool(effective_opts.get("kv_cache_dtype_explicit", False))
    opt_kv_raw = str(effective_opts.get("kv_cache_dtype") or "").strip().upper()
    use_explicit_kv = explicit_kv and bool(opt_kv_raw) and opt_kv_raw not in {"AUTO", "NONE"}
    explicit_idx = bool(effective_opts.get("indexer_kv_dtype_explicit", False))
    opt_idx_raw = str(effective_opts.get("indexer_kv_dtype") or "").strip().lower()
    use_explicit_idx = explicit_idx and opt_idx_raw not in _AUTO_INDEX_TAGS
    draft_scoped_kv = (
        {
            **(dict(checkpoint.cache_rule.layer_scoped_kv) if checkpoint.cache_rule.scope == "draft" else {}),
            **dict(checkpoint.cache_rule.draft_layer_scoped_kv),
        }
        if not use_explicit_kv else {}
    )
    draft_scoped_idx = (
        {
            **(dict(checkpoint.cache_rule.layer_scoped_index) if checkpoint.cache_rule.scope == "draft" else {}),
            **dict(checkpoint.cache_rule.draft_layer_scoped_index),
        }
        if not use_explicit_idx else {}
    )
    d_tag_override = _resolve_draft_kv_tag(
        model, draft_kind=draft_kind, draft_spec=draft_spec, hw=hw,
        parallel=parallel, kv_mode=kv_mode, speculative_k=speculative_k,
        checkpoint=checkpoint, effective_opts=effective_opts,
    )
    d_has_mla = any(str(p.attention or model.attention).lower() == "mla" for p in d_plans)
    d_has_unscoped_wc_mla = any(
        _is_window_compressed_mla(p)
        and (p.native_layer_id if p.native_layer_id >= 0 else p.index) not in draft_scoped_kv
        and p.index not in draft_scoped_kv
        for p in d_plans
    )
    d_kv_mode, d_kv_scale, d_has_faq, _ = _detect_kv_mode(
        checkpoint, hw=hw, native_float=native_float, effective_opts=effective_opts,
        is_mla=d_has_mla, is_window_compressed_mla=d_has_unscoped_wc_mla,
        kv_tag_override=Slot.of(d_tag_override),
    )
    d_eff_scale = "" if d_kv_mode == "qk_mxfp8_dynamic_v_mxfp8_per_channel" else d_kv_scale
    d_layer_tags: list[tuple[int, str]] = []
    d_layer_meta: dict[int, tuple[str, str, bool]] = {}
    d_unaligned: set[int] = set()
    d_idx_tags: list[tuple[int, str]] = []
    d_idx_scales: dict[int, str] = {}
    draft_index_tag = delegated_rule.index_tag
    draft_index_scale = delegated_rule.index_scale_dtype
    draft_index_dtype = _resolve_index_dtype(draft_index_tag, hw=hw, native_float=native_float)
    if checkpoint.cache_rule.scope == "draft" and checkpoint.cache_rule.index_tag and not use_explicit_idx:
        raw_tag = checkpoint.cache_rule.index_tag
        selected_dtype = _resolve_index_dtype(raw_tag, hw=hw, native_float=native_float)
        inherited = draft_index_scale if draft_index_dtype == selected_dtype else ""
        scale = checkpoint.cache_rule.index_scale_dtype.strip().lower()
        draft_index_scale = _resolve_layer_index_scale_dtype(
            raw_tag, resolved_dtype=selected_dtype, default_scale=inherited if scale in {"", "none"} else scale,
        )
        draft_index_dtype = selected_dtype
        draft_index_tag = _schema_index_tag(draft_index_dtype, draft_index_scale, native_float=native_float)
    for p in d_plans:
        dn = p.native_layer_id if p.native_layer_id >= 0 else p.index
        d_is_mla = str(p.attention or model.attention).lower() == "mla"
        dm, ds, df = d_kv_mode, d_eff_scale, d_has_faq
        scoped_tag = draft_scoped_kv.get(dn, draft_scoped_kv.get(p.index))
        if scoped_tag is not None:
            dm, raw_ds, df, _ = _detect_kv_mode(
                checkpoint, hw=hw, native_float=native_float, effective_opts=effective_opts,
                is_mla=d_is_mla, is_window_compressed_mla=_is_window_compressed_mla(p),
                kv_tag_override=Slot.of(scoped_tag),
            )
            ds = "" if dm == "qk_mxfp8_dynamic_v_mxfp8_per_channel" else raw_ds
        if (not d_is_mla) and dm == "int8" and str(role).lower() == "pd_prefill":
            dm = native_float
            disps.append(("kv_cache_c8_producer", "downgraded", f"scope=draft:layer={dn}:kv_c8_producer_role_keeps_native_{native_float}"))
        d_layer_meta[dn] = (dm, ds, df)
        h_dim = int(p.head_dim or model.head_dim)
        v_dim = int(p.v_head_dim or h_dim)
        if (not d_is_mla) and dm == "qk_mxfp8_dynamic_v_mxfp8_per_channel" and (
            kv_block_size % MXFP_KV_SCALE_GROUP_SIZE != 0 or h_dim % MXFP_KV_SCALE_GROUP_SIZE != 0 or v_dim % MXFP_KV_NZ_DIM_FRAG != 0
        ):
            d_unaligned.add(dn)
            d_layer_tags.append((dn, "FLOAT"))
        else:
            d_layer_tags.append((dn, _schema_kv_tag(dm, ds, is_mla=d_is_mla, has_faquant=df, native_float=native_float)))
        if (p.indexer or p.owns_index_k) and (
            p.owns_index_k or p.index_k_owner_layer_id < 0 or p.index_k_owner_layer_id == p.index
        ):
            scoped_idx_tag = draft_scoped_idx.get(dn, draft_scoped_idx.get(p.index))
            if scoped_idx_tag is not None:
                d_idx_dt = _resolve_index_dtype(
                    scoped_idx_tag, hw=hw, native_float=native_float,
                )
                d_idx_scale = _resolve_layer_index_scale_dtype(
                    scoped_idx_tag, resolved_dtype=d_idx_dt,
                    default_scale=draft_index_scale if d_idx_dt == draft_index_dtype else "",
                )
                d_idx_tags.append((
                    dn, _schema_index_tag(d_idx_dt, d_idx_scale, native_float=native_float),
                ))
                d_idx_scales[dn] = d_idx_scale
    draft_rule = replace(
        delegated_rule,
        scope="draft",
        kv_tag=_schema_kv_tag(d_kv_mode, d_eff_scale, is_mla=d_has_mla, has_faquant=d_has_faq, native_float=native_float),
        kv_scale_dtype=d_eff_scale,
        index_tag=draft_index_tag,
        index_scale_dtype=draft_index_scale,
        layer_scoped_kv=tuple(d_layer_tags),
        layer_scoped_index=tuple(d_idx_tags),
        draft_layer_scoped_kv=(),
        draft_layer_scoped_index=(),
    )
    d_raw_kv, d_raw_idx, d_raw_rec = resolve_checkpoint_cache_abis(
        d_plans, replace(checkpoint, cache_rule=draft_rule), parallel, native_float,
        role=role, phase=phase, kv_block_size=kv_block_size,
        index_kernel_block_size=index_kernel_block_size,
        kda_parallel_axis="tp_x_pcp", stage=Slot.of(last_stage),
    )
    dspark_c8_nz_a5 = (
        hw == "a5"
        and _is_dspark_c8_mla_active(
            draft_kind=draft_kind, draft_spec=draft_spec, hw=hw, effective_opts=effective_opts,
        )
    )
    draft_kv_differs = d_kv_mode != kv_mode or draft_spec.independent_context
    if dspark_c8_nz_a5:
        draft_cache_policy = replace(
            cache_policy,
            cache_representations=(CacheRegionFormatSpec(region_key="mla_kv", dtype="fp8_e4m3"),),
        )
        draft_model_for_abi = replace(model, cache_policy=draft_cache_policy)
    elif draft_kv_differs:
        draft_cache_policy = replace(
            cache_policy,
            cache_representations=(),
            layer_cache_representations=(),
        )
        draft_model_for_abi = replace(model, cache_policy=draft_cache_policy)
    else:
        draft_cache_policy = cache_policy
        draft_model_for_abi = model
    d_plan_by_native = {(p.native_layer_id if p.native_layer_id >= 0 else p.index): p for p in d_plans}
    for d_abi in d_raw_kv:
        d_plan = d_plan_by_native[d_abi.native_layer]
        dm, ds, df = d_layer_meta.get(d_abi.native_layer, (d_kv_mode, d_eff_scale, d_has_faq))
        kv_abis.append(_finalize_kv_cache_abi(
            d_abi, draft_model_for_abi, d_plan, parallel=parallel, cache_policy=draft_cache_policy, stage=last_stage,
            kv_block_size=kv_block_size, phase=phase, native_float=native_float,
            ckpt_digest=ckpt_digest, eff_kv_scale=d_eff_scale,
            l_mode=dm, l_scale=ds, l_faq=df,
            unaligned_mxfp=(d_abi.native_layer in d_unaligned), draft_cap=d_cap,
        ))
    for d_abi in d_raw_idx:
        d_plan = d_plan_by_native[d_abi.native_layer]
        idx_place = _index_placement_for_layer(model, parallel, stage=last_stage)
        layer_scale = d_idx_scales.get(d_abi.native_layer)
        idx_abis.append(replace(
            _apply_vllm_index_overlay(
                d_abi, model=model, plan=d_plan, native_float=native_float,
                checkpoint_digest=ckpt_digest, placement=idx_place,
                kv_block_size=kv_block_size,
                kernel_block_size=index_kernel_block_size,
                phase=phase,
                scale_dtype=draft_index_scale if layer_scale is None else layer_scale,
            ),
            cp_interleave_size=(kv_block_size if len(idx_place.rank_ids) > 1 else d_abi.cp_interleave_size),
            draft_context_cap=d_cap,
        ))
    for d_abi in d_raw_rec:
        d_plan = d_plan_by_native[d_abi.native_layer]
        d_rec = _apply_speculative_recurrent_overlay(
            model, d_plan, d_abi,
            parallel=parallel, checkpoint_digest=ckpt_digest,
            speculative_k=speculative_k, recoverssm_active=recoverssm_active,
        )
        rec_abis.append(replace(
            d_rec, placement=replace(d_rec.placement, pp_stage=last_stage), draft_context_cap=d_cap,
        ))
    return draft_kind


def _recurrent_plans(
    plans: tuple[LayerPlan, ...], options: Mapping[str, JsonValue],
) -> tuple[LayerPlan, ...]:
    cache = str(options.get("mamba_cache_dtype") or "auto").strip().lower()
    ssm = str(options.get("mamba_ssm_cache_dtype") or "auto").strip().lower()
    if cache == ssm == "auto":
        return plans
    overrides = {}
    for plan in plans:
        if plan.recurrent_state_elements:
            state_dtype, conv_dtype = resolve_recurrent_dtypes(
                Slot.of(plan), mamba_cache_dtype=cache, mamba_ssm_cache_dtype=ssm,
            )
            overrides[plan.index] = replace(
                plan, recurrent_state_dtype=state_dtype, conv_state_dtype=conv_dtype,
            )
    return tuple(overrides.get(plan.index, plan) for plan in plans)


def _gdn_checkpoint_workspaces(
    plans: tuple[LayerPlan, ...], stage_map: tuple[int, ...], parallel: ParallelSpec, *,
    native_float: str, role: str, phase: str, options: Mapping[str, JsonValue], checkpoint_digest: str,
) -> tuple[CacheStateABI, ...]:
    raw_additional = options.get("stack_extra_config")
    additional = raw_additional if isinstance(raw_additional, dict) else {}
    enabled = options.get("gdn_internal_prefill_checkpoints", additional.get("gdn_internal_prefill_checkpoints", False))
    if not enabled or role == "pd_decode":
        return ()
    mode = str(options.get("mamba_cache_mode") or (
        "align" if options.get("enable_prefix_caching") else "none"
    ))
    legacy_block_drop = bool(options.get("use_eagle_block_drop")) and not options.get("num_hash_lookahead_tokens")
    workspaces: dict[tuple[int, tuple[int, int, int, int]], CacheStateABI] = {}
    for plan in plans:
        if not gdn_checkpoint_eligible(
            plan, model_dtype=native_float, mamba_cache_mode=mode, parallel=parallel,
            use_ubatching=bool(options.get("use_ubatching")),
            has_kv_transfer=role != "colocated" or bool(options.get("kv_transfer_config")),
            legacy_eagle_block_drop=legacy_block_drop,
        ):
            continue
        stage = stage_map[plan.index]
        shape = gdn_workspace_shape(plan, parallel, _numeric_option(options, "max_num_seqs", DEFAULT_MAX_NUM_SEQS))
        workspaces.setdefault((stage, shape), CacheStateABI(
            scope="target", native_layer=plan.native_layer_id if plan.native_layer_id >= 0 else plan.index,
            component_role="transient_state",
            producer_key=f"target.pp{stage}.gdn_prefill_checkpoint.{shape[1]}x{shape[2]}x{shape[3]}",
            planes=(CachePlaneABI(
                plane_id="gdn_prefill_checkpoint_workspace", plane_kind="payload",
                logical_axes=("request", "head", "v_dim", "k_dim"),
                logical_shape=shape, physical_shape=shape, dtype=DTypeCode.FP32, layout="ND",
                allocation_frequency="layer", write_trigger="load", bytes_per_unit=math.prod(shape) * 4,
            ),),
            phase=parse_execution_phase(phase), deployment_role=parse_deployment_role(role), checkpoint_digest=checkpoint_digest,
            placement=CachePlacementRule(pp_stage=stage, state_shard_axis="tp"),
        ))
    return tuple(workspaces.values())


def build_cache_state_abis(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    *,
    hw: str,
    model_type: str = "",
    parallel: ParallelSpec,
    effective_opts: Mapping[str, JsonValue],
    role: str,
    phase: str,
    speculative_k: int,
    recoverssm_active: bool,
) -> tuple[
    tuple[CacheStateABI, ...],
    tuple[CacheStateABI, ...],
    tuple[CacheStateABI, ...],
    tuple[tuple[str, str, str], ...],
    bool,
    bool,
]:
    """[Cohesive-Pipeline] Resolve cache policies and their per-owner storage ABIs."""
    del model_type
    plans = _recurrent_plans(tuple(model.layer_plans), effective_opts)
    native_float = _normalize_native_float(checkpoint, model)
    scoped_kv_layers = (
        {int(lid) for lid, _ in checkpoint.cache_rule.layer_scoped_kv}
        if checkpoint.cache_rule.scope == "target"
        else set()
    )
    has_mla = any(str(p.attention).lower() == "mla" for p in plans)
    has_unscoped_wc_mla = any(
        _is_window_compressed_mla(p)
        and (p.native_layer_id if p.native_layer_id >= 0 else p.index) not in scoped_kv_layers
        for p in plans
    )
    kv_mode, kv_scale_dtype, has_faquant, disps = _detect_kv_mode(
        checkpoint, hw=hw, native_float=native_float, effective_opts=effective_opts,
        is_mla=has_mla, is_window_compressed_mla=has_unscoped_wc_mla,
    )
    kv_block_size = _numeric_option(effective_opts, "kv_block_size", DEFAULT_KV_BLOCK_SIZE)
    raw_idx_kblock = effective_opts.get("index_kernel_block_size", JsonNull.NULL)
    idx_kernel_block = resolve_vllm_ascend_index_kernel_block_size(
        model,
        kv_block_size=kv_block_size,
        explicit_kernel_block_size=Slot.of(wire_integer(raw_idx_kblock, "index_kernel_block_size")) if not is_wire_null(raw_idx_kblock) else EMPTY_SLOT,
    )
    ckpt_digest = checkpoint.digest()
    engram_offload = bool(effective_opts.get("engram_cpu_offload", False))
    explicit_idx = bool(effective_opts.get("indexer_kv_dtype_explicit", False))
    opt_idx_val = str(effective_opts.get("indexer_kv_dtype") or "").strip().lower()
    ckpt_idx = checkpoint.cache_rule.index_tag if checkpoint.cache_rule.scope == "target" else ""
    model_quant = model.quant.value if model.quant.present else None
    idx_source = ckpt_idx
    if opt_idx_val not in _AUTO_INDEX_TAGS and (explicit_idx or not ckpt_idx):
        idx_source = opt_idx_val
    elif not ckpt_idx and model_quant is not None:
        idx_source = model_quant.index_dtype
    default_idx_dtype = _resolve_index_dtype(idx_source, hw=hw, native_float=native_float)
    raw_index_scale = ""
    if checkpoint.cache_rule.scope == "target" and (not ckpt_idx or idx_source.strip().lower() == ckpt_idx.strip().lower()):
        raw_index_scale = checkpoint.cache_rule.index_scale_dtype
    if not raw_index_scale and model_quant is not None and model_quant.index_dtype == default_idx_dtype:
        raw_index_scale = model_quant.index_scale_dtype
    index_scale_dtype = _resolve_layer_index_scale_dtype(
        idx_source, resolved_dtype=default_idx_dtype, default_scale=raw_index_scale,
    )
    (
        delegated_rule, layer_kv_meta, layer_idx_scales, unaligned_mxfp_layers, plan_by_native,
        eff_kv_scale, any_faquant, any_mxfp_gqa,
    ) = _collect_delegated_cache_rules(
        model, checkpoint, hw=hw, native_float=native_float, effective_opts=effective_opts,
        role=role, kv_block_size=kv_block_size, kv_mode=kv_mode, kv_scale_dtype=kv_scale_dtype,
        has_faquant=has_faquant, default_idx_dtype=default_idx_dtype,
        index_scale_dtype=index_scale_dtype, disps=disps,
    )
    raw_kv, raw_idx, raw_rec = resolve_checkpoint_cache_abis(
        plans, replace(checkpoint, cache_rule=delegated_rule), parallel, native_float,
        role=role, phase=phase, kv_block_size=kv_block_size,
        index_kernel_block_size=Slot.of(idx_kernel_block), kda_parallel_axis="tp_x_pcp",
    )
    pp_part = stack_partition(effective_opts.get("pp_layer_partition", JsonNull.NULL))
    stage_map = layer_stage_map(model, parallel, pp_part.value_or(()))
    last_stage = max(0, int(parallel.pp) - 1)
    cache_policy = model.cache_policy

    def _stage_for(plan: LayerPlan) -> int:
        return stage_map[plan.index] if 0 <= int(plan.index) < len(stage_map) else last_stage

    cache_rule = checkpoint.cache_rule
    kv_abis: list[CacheStateABI] = []
    for abi in raw_kv:
        l_mode, l_scale, l_faq = layer_kv_meta.get(abi.native_layer, (kv_mode, eff_kv_scale, has_faquant))
        plan = plan_by_native[abi.native_layer]
        finalized = _finalize_kv_cache_abi(
            abi, model, plan, parallel=parallel, cache_policy=cache_policy, stage=_stage_for(plan),
            kv_block_size=kv_block_size, phase=phase, native_float=native_float,
            ckpt_digest=ckpt_digest, eff_kv_scale=eff_kv_scale,
            l_mode=l_mode, l_scale=l_scale, l_faq=l_faq,
            unaligned_mxfp=(abi.native_layer in unaligned_mxfp_layers),
            cache_tag=cache_rule.kv_tag_for_layer(Slot.of(abi.native_layer)) if cache_rule.scope == "target" else "",
        )
        if abi.component_role == "mla_latent" and cache_policy.cache_allocator == "paired_sfa":
            finalized = replace(finalized, kernel_block_size=VLLM_ASCEND_SFA_KERNEL_BLOCK_SIZE)
        kv_abis.append(finalized)
    idx_abis: list[CacheStateABI] = []
    for abi in raw_idx:
        plan = plan_by_native[abi.native_layer]
        idx_place = _index_placement_for_layer(model, parallel, stage=_stage_for(plan))
        layer_scale = layer_idx_scales.get(abi.native_layer)
        idx_abis.append(replace(
            _apply_vllm_index_overlay(
                abi, model=model, plan=plan, native_float=native_float,
                checkpoint_digest=ckpt_digest, placement=idx_place,
                kv_block_size=kv_block_size,
                kernel_block_size=Slot.of(idx_kernel_block),
                phase=phase,
                scale_dtype=index_scale_dtype if layer_scale is None else layer_scale,
            ),
            cp_interleave_size=(kv_block_size if len(idx_place.rank_ids) > 1 else abi.cp_interleave_size),
        ))
    rec_abis: list[CacheStateABI] = []
    for abi in raw_rec:
        plan = plan_by_native[abi.native_layer]
        rec_abi = _apply_speculative_recurrent_overlay(
            model, plan, abi,
            parallel=parallel, checkpoint_digest=ckpt_digest,
            speculative_k=speculative_k, recoverssm_active=recoverssm_active,
        )
        rec_abis.append(replace(rec_abi, placement=replace(rec_abi.placement, pp_stage=_stage_for(plan))))
    rec_abis.extend(_gdn_checkpoint_workspaces(
        plans, stage_map, parallel, native_float=native_float, role=role, phase=phase,
        options=effective_opts, checkpoint_digest=ckpt_digest,
    ))
    rec_abis.extend(_build_compressor_state_abis(plans, stage_for=_stage_for, ckpt_digest=ckpt_digest, role=role, phase=phase))
    for p in plans:
        if p.engram:
            n_id = p.native_layer_id if p.native_layer_id >= 0 else p.index
            engram_abi = _build_engram_or_ple_abi(
                model, p, native_layer=n_id, native_float=native_float,
                engram_offload=engram_offload, checkpoint_digest=ckpt_digest,
                phase=phase, role=role, speculative_k=speculative_k,
            )
            rec_abis.append(replace(engram_abi, placement=replace(engram_abi.placement, pp_stage=_stage_for(p))))

    draft_kind = _append_draft_cache_abis(
        model, checkpoint, hw=hw, delegated_rule=delegated_rule, parallel=parallel,
        effective_opts=effective_opts, cache_policy=cache_policy, last_stage=last_stage,
        kv_block_size=kv_block_size, index_kernel_block_size=Slot.of(idx_kernel_block),
        role=role, phase=phase, native_float=native_float,
        ckpt_digest=ckpt_digest, kv_mode=kv_mode, eff_kv_scale=eff_kv_scale,
        has_faquant=has_faquant, speculative_k=speculative_k, recoverssm_active=recoverssm_active,
        disps=disps, kv_abis=kv_abis, idx_abis=idx_abis, rec_abis=rec_abis,
    )
    _apply_aliased_window_backing_tags(
        model, parallel, stage_map=stage_map, kv_block_size=kv_block_size,
        draft_kind=draft_kind, speculative_k=speculative_k,
        kv_abis=kv_abis, idx_abis=idx_abis, rec_abis=rec_abis,
    )
    return tuple(kv_abis), tuple(idx_abis), tuple(rec_abis), tuple(disps), any_faquant, any_mxfp_gqa


def _build_prepared_weights(
    model: ModelSpec,
    *,
    parallel: ParallelSpec,
    port_abis: Sequence[tuple[tuple[str, int, str], TensorPrecisionABI]],
    has_faquant: bool,
    is_mxfp_gqa: bool,
) -> tuple[PreparedWeightSpec, ...]:
    """Emit runtime-only ``PreparedWeightSpec`` allocations structurally."""
    prepared: list[PreparedWeightSpec] = []
    plans = model.layer_plans

    kda_plans = [
        p for p in plans
        if str(p.attention).lower() == "kda" and int(p.gate_rank or 0) <= 0 and bool(p.packed_input_projection)
    ]
    if kda_plans:
        kda_layers = tuple(p.native_layer_id if p.native_layer_id >= 0 else p.index for p in kda_plans)
        lin_heads = int(kda_plans[0].linear_heads or model.num_heads)
        lin_dim = int(kda_plans[0].linear_head_dim or model.head_dim)
        local_proj = max(1, (lin_heads * lin_dim) // max(1, parallel.tp))
        prepared.append(PreparedWeightSpec(
            allocation_id="kda.prepared_f_matmul",
            source_tensors=("f_a_proj.weight", "f_b_proj.weight"),
            transform="matmul_f_b_f_a_bf16",
            scope="target",
            layer_indices=kda_layers,
            local_shape=(local_proj, int(model.hidden_size)),
            dtype="bf16",
            layout="ND",
            retains_source_tensors=True,
            lifetime="persistent",
        ))

    w4a8_layers = sorted({
        coord[1] for coord, abi in port_abis
        if coord[0] == "target" and abi.linear_method == "w4a8"
    })
    if w4a8_layers:
        n_experts_local = max(1, _ceil_div(int(model.num_experts or 1), max(1, parallel.ep)))
        moe_inter = int(model.moe_intermediate_size or model.intermediate_size)
        moe_inter_local = max(1, _ceil_div(moe_inter, max(1, int(parallel.etp or 1))))
        w4a8_out_channels = 2 * moe_inter_local + int(model.hidden_size)
        prepared.append(PreparedWeightSpec(
            allocation_id="w4a8.post_load_int64_scale_and_bias",
            source_tensors=("weight_scale", "weight_scale_second"),
            transform="w4a8_msd_pack_int64_scale_and_fp32_bias",
            scope="target",
            layer_indices=tuple(w4a8_layers),
            local_shape=(n_experts_local, w4a8_out_channels),
            dtype="int64",
            layout="ND",
            extra_metadata_bytes=n_experts_local * w4a8_out_channels * SCALE_BYTES_FP32,
            retains_source_tensors=True,
            lifetime="persistent",
        ))

    gqa_layers = tuple(
        p.native_layer_id if p.native_layer_id >= 0 else p.index
        for p in plans if str(p.attention).lower() not in {"kda", "gdn", "mla"}
    )
    if has_faquant and gqa_layers:
        l_kv = local_kv_heads(int(model.num_kv_heads or model.num_heads), parallel.tp)
        h_dim = int(model.head_dim)
        for name, xform in (
            ("faquant.fak_descale_float", "faquant_derive_fak_descale_float"),
            ("faquant.fak_descale_reciprocal", "faquant_derive_fak_descale_reciprocal"),
            ("faquant.quant_kscale", "faquant_derive_quant_kscale"),
        ):
            prepared.append(PreparedWeightSpec(
                allocation_id=name,
                source_tensors=("fa_k_scale", "fa_q_scale", "fa_v_scale"),
                transform=xform,
                scope="target",
                layer_indices=gqa_layers,
                local_shape=(l_kv, h_dim),
                dtype="fp32",
                layout="ND",
                retains_source_tensors=True,
                lifetime="persistent",
            ))

    if is_mxfp_gqa and gqa_layers:
        l_kv = local_kv_heads(int(model.num_kv_heads or model.num_heads), parallel.tp)
        h_dim = int(model.head_dim)
        prepared.append(PreparedWeightSpec(
            allocation_id="mxfp_c8.v_cache_scale_float_reciprocal",
            source_tensors=("v_cache_scale",),
            transform="reciprocal_fp32_from_v_cache_scale",
            scope="target",
            layer_indices=gqa_layers,
            local_shape=(l_kv, _ceil_div(h_dim, MXFP_GROUP_SIZE)),
            dtype="fp32",
            layout="ND",
            retains_source_tensors=True,
            lifetime="persistent",
        ))

    return tuple(prepared)


def _resolve_port_abis_and_packs(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    *,
    hw: str,
    model_type: str,
    native_float: str,
    use_nz: bool,
    target_proj: str,
    phase: str,
    role: str,
    native_fp8: bool,
) -> tuple[
    tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...],
    tuple[tuple[str, tuple[str, ...], str], ...],
    bool,
]:
    """Resolve port ABIs & homogeneous packs purely structurally (zero global mutable cache)."""
    hf_cfg = {key: project_json(value) for key, value in checkpoint.hf_quant_config}
    expert_ids = _expert_boundary_ids(checkpoint, int(model.num_experts or 0))
    port_abis: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
    packed_groups: list[tuple[str, tuple[str, ...], str]] = []
    used_projection = False

    for top_role, top_paths in (
        ("embed_tokens", ("model.embed_tokens.weight",)),
        ("lm_head", ("lm_head.weight", "language_model.lm_head.weight")),
    ):
        tag, blk, did_proj, matched_rule = _resolve_role_tag(
            checkpoint, model_type=model_type, role_name=top_role, candidate_paths=top_paths,
            scope="target", layer_ids=(0,), is_routed_expert=False, expert_ids=expert_ids,
            target_quant_projection=target_proj, hf_cfg=hf_cfg,
        )
        used_projection = used_projection or did_proj
        port_abis.append((("target", 0, top_role), resolve_raw_tag_to_abi(
            tag, hw_family=hw, native_float_dtype=native_float, phase=phase, role=role,
            use_nz=use_nz, group_size=blk, rule=matched_rule,
        )))

    if any(int(p.residual_block_size or 0) > 0 for p in model.layer_plans):
        port_abis.append((
            ("target", 0, "output_attn_res_proj"),
            resolve_raw_tag_to_abi("FLOAT", hw_family=hw, native_float_dtype=native_float, phase=phase, role=role),
        ))

    static_sparse_mla_roles = (
        frozenset({"mla.q_a_proj", "mla.kv_a_proj_with_mqa", "mla.q_b_proj", "mla.o_proj"})
        if (hw == "a3" and checkpoint.source_format == "explicit_synthetic_preset"
            and str(checkpoint.model_quant_type or "").strip().lower() in {"w8a8", "w8a8_dynamic", "w8a8c8"}
            and any(str(p.attention).lower() == "mla" and p.mla_variant == "latent_mla"
                    and p.cache_kind == "dense" and p.mla_do_rope and int(p.q_lora_rank or 0) > 0
                    and bool(p.indexer) for p in model.layer_plans))
        else frozenset()
    )

    for plan in model.layer_plans:
        native_layer = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
        layer_ids = (native_layer,)
        role_specs, candidate_packs = _layer_role_descriptors(
            plan, model=model, checkpoint_format=checkpoint.source_format,
        )
        packed_operand_tags = (
            _modelslim_packed_operand_tags(
                checkpoint, model_type=model_type, layer_ids=layer_ids,
                role_paths={name: paths for name, paths, _ in role_specs}, packs=candidate_packs,
            )
            if checkpoint.source_format == "modelslim_description" else {}
        )
        layer_abi_map: dict[str, TensorPrecisionABI] = {}
        for role_name, cands, is_expert in role_specs:
            if role_name in packed_operand_tags:
                tag, blk, did_proj, matched_rule = packed_operand_tags[role_name], EMPTY_SLOT, False, EMPTY_SLOT
            else:
                tag, blk, did_proj, matched_rule = _resolve_role_tag(
                    checkpoint, model_type=model_type, role_name=role_name, candidate_paths=cands,
                    scope="target", layer_ids=layer_ids, is_routed_expert=is_expert, expert_ids=expert_ids,
                    target_quant_projection=target_proj, hf_cfg=hf_cfg,
                )
            used_projection = used_projection or did_proj
            if (hw == "a5" and not native_fp8 and checkpoint.source_format == "hf_quantization_config"
                    and role_name.startswith("linear_attn.") and tag in _FP8_TAGS):
                tag, blk, matched_rule = "W8A8_MXFP8", EMPTY_SLOT, EMPTY_SLOT
            elif role_name in static_sparse_mla_roles and tag in _W8A8_DYNAMIC_TAGS:
                tag = "W8A8"
            abi = resolve_raw_tag_to_abi(
                tag, hw_family=hw, native_float_dtype=native_float, phase=phase, role=role,
                is_moe=is_expert, use_nz=use_nz, k_dim=int(model.hidden_size),
                n_dim=int(model.moe_intermediate_size if is_expert else model.intermediate_size),
                group_size=blk, rule=matched_rule,
            )
            layer_abi_map[role_name] = abi
            port_abis.append((("target", native_layer, role_name), abi))

        packed_groups.extend(_apply_homogeneous_packs(
            scope="target", native_layer=native_layer, layer_abis=layer_abi_map,
            candidate_packs=candidate_packs,
        ))

    draft_ports, draft_proj = _resolve_draft_ports(
        model, checkpoint, model_type=model_type, hw=hw, native_float=native_float,
        phase=phase, role=role, use_nz=use_nz, expert_ids=expert_ids,
        target_quant_projection=target_proj, hf_cfg=hf_cfg,
    )
    port_abis.extend(draft_ports)
    used_projection = used_projection or draft_proj
    return tuple(port_abis), tuple(packed_groups), used_projection


def parse_recover_ssm_kv_transfer(raw: JsonValue | None) -> Slot[RecoverSsmKvTransfer]:
    """Parse declared ``kv_transfer_config`` into a typed RecoverSSM connector slot."""
    if not isinstance(raw, Mapping) or not raw:
        return EMPTY_SLOT
    connector = str(raw.get("kv_connector") or raw.get("connector") or "").strip()
    role = str(raw.get("kv_role") or raw.get("role") or "").strip()
    if not connector and not role:
        return EMPTY_SLOT
    return Slot.of(RecoverSsmKvTransfer(connector=connector, role=role))


def instantiate_runtime_quant_plan(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    hardware: Hardware,
    parallel: ParallelSpec,
    options: ResolvedStackOptions,
    *,
    role: str,
    phase: str,
) -> RuntimeQuantPlan:
    """Instantiate exact ``RuntimeQuantPlan`` purely from structural model/checkpoint specs."""
    hw = normalize_hw_family(hardware)
    model_type = resolve_model_type(model)
    native_float = _normalize_native_float(checkpoint, model)
    eff_opts = _effective_option_map(options)
    extra = eff_opts.get("stack_extra_config")
    additional = extra if isinstance(extra, dict) else {}
    spec_k = options.speculative.value.draft_len if options.speculative.present else _numeric_option(eff_opts, "speculative_k", 0)
    recoverssm_active = bool(eff_opts.get("recoverssm_enabled"))
    if recoverssm_active and any(layer.attention == "gdn" for layer in model.layer_plans):
        cache_mode = eff_opts.get("mamba_cache_mode")
        validate_recover_ssm_eligibility(
            replace(model, layer_plans=LayerSequence.from_layers(_recurrent_plans(tuple(model.layer_plans), eff_opts))),
            recover_ssm_arg=Slot.of(True), track=options.track, parallel=parallel,
            spec_method=str(eff_opts.get("spec_method") or ""), proposal_count=spec_k,
            enable_prefix_caching=bool(eff_opts.get("enable_prefix_caching")),
            mamba_cache_mode=Slot.of(cache_mode) if isinstance(cache_mode, str) else EMPTY_SLOT,
            kv_transfer_config=parse_recover_ssm_kv_transfer(eff_opts.get("kv_transfer_config")),
            stochastic_rounding=bool(eff_opts.get("enable_stochastic_rounding") or additional.get("enable_stochastic_rounding")),
        )
    use_nz = bool(eff_opts.get("enable_weight_nz_layout", hw in A2_A3_INT_ONLY_FAMILIES))
    target_proj = str(eff_opts.get("target_quant_projection") or "").strip()
    if target_proj.lower() in {"auto", "auto_va"}:
        target_proj, kv_dtype, _ = resolve_auto_va_quant(model, hw)
        if not eff_opts.get("kv_cache_dtype"):
            eff_opts["kv_cache_dtype"] = kv_dtype
    _validate_effective_quant_class(target_proj)
    _validate_effective_quant_class(checkpoint.model_quant_type)

    port_abis, packed_groups, used_projection = _resolve_port_abis_and_packs(
        model, checkpoint, hw=hw, model_type=model_type,
        native_float=native_float, use_nz=use_nz, target_proj=target_proj,
        phase=phase, role=role, native_fp8=(eff_opts.get("fp8_mode") or additional.get("fp8_mode")) == "native",
    )

    kv_abis, idx_abis, rec_abis, cache_disps, has_faquant, is_mxfp_gqa = build_cache_state_abis(
        model, checkpoint, hw=hw, parallel=parallel,
        effective_opts=eff_opts, role=role, phase=phase,
        speculative_k=spec_k, recoverssm_active=recoverssm_active,
    )
    prepared = _build_prepared_weights(
        model, parallel=parallel, port_abis=port_abis,
        has_faquant=has_faquant, is_mxfp_gqa=is_mxfp_gqa,
    )

    provenance: CheckpointOrigin = (
        "stack_default_quant_projection"
        if (checkpoint.source_format == "unquantized_native" and used_projection)
        else checkpoint.provenance.origin
    )
    dispositions = list(cache_disps)
    if provenance == "stack_default_quant_projection":
        dispositions.append((
            "blind_box_quant_projection",
            "applied",
            f"projected={target_proj}:quant_config_none_preserved",
        ))

    return RuntimeQuantPlan(
        stack_id=VLLM_ASCEND_STACK_ID,
        checkpoint_digest=checkpoint.digest(),
        provenance=provenance,
        port_abis=port_abis,
        packed_groups=packed_groups,
        prepared_weights=prepared,
        kv_cache_abi=kv_abis,
        index_cache_abi=idx_abis,
        recurrent_state_abi=rec_abis,
        dispositions=tuple(dispositions),
    )


__all__ = (
    "CONSTRUCTOR_UNQUANTIZED_ROLES",
    "DEFAULT_KV_BLOCK_SIZE",
    "MXFP_GROUP_SIZE",
    "QUANT_MODEL_PREFIX_MAPPINGS",
    "QUANT_MODEL_SUBSTR_MAPPINGS",
    "UPDATED_PACKED_MODULES_MAPPING",
    "build_cache_state_abis",
    "instantiate_runtime_quant_plan",
    "map_quant_prefix",
    "parse_recover_ssm_kv_transfer",
    "resolve_raw_tag_to_abi",
)
