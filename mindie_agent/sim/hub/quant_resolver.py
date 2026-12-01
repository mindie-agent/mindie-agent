# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve checkpoint precision and the cache contract consumed by Sim lowering."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil
from typing import Literal

from mindie_agent.sim.catalog.cache_traits import kv_producer_dtype
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.loading import normalize_model
from mindie_agent.sim.catalog.npu_checkpoints import (
    DEFAULT_NPU_CHECKPOINTS,
    lookup_registered_checkpoint,
    normalize_hw_family,
    normalize_model_key,
)
from mindie_agent.sim.catalog.quant import apply_layer_quant_override, quant_preset
from mindie_agent.sim.catalog.recurrent_cache import (
    gdn_checkpoint_eligible,
    resolve_recurrent_dtypes,
)
from mindie_agent.sim.ir import (
    CacheStateABI,
    LayerQuantBinding,
    PostLoadWeightABI,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    ResolvedWeightQuant,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.schema.common import ModelingError, _normalize_dtype
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

_DEFAULT_PARALLEL = ParallelSpec()

QuantOrigin = Literal["curated_checkpoint", "hf_config", "runtime_override", "stack_default"]


def _checkpoint_quant(
    model_id: str, hw: str, checkpoint_id: str | None,
) -> tuple[str | None, QuantSpec | None]:
    if checkpoint_id is None:
        checkpoint = DEFAULT_NPU_CHECKPOINTS.get((model_id, hw))
    else:
        checkpoint = lookup_registered_checkpoint(checkpoint_id, hw)
    if checkpoint is not None:
        return checkpoint.repo_id, checkpoint.build_quant_spec()
    if checkpoint_id is not None and (curated := lookup_curated_checkpoint(checkpoint_id)) is not None:
        return curated.checkpoint_id, quant_spec_from_checkpoint_map(curated)
    return None, None


def _post_load_weight(
    category: str, source: QuantSpec, quant: QuantSpec, family: str,
) -> PostLoadWeightABI:
    resident = quant.format_for(category)
    layout = PostLoadWeightABI(category, source.source_format_for(category), resident, "ND")
    spec = quant.for_category(category)
    if category == "engram_table":
        mode = spec.engram_table_mode
        return replace(
            layout, host_offloaded=mode == "host_fp8_e8m0",
            scale_group_size=0 if mode == "device_bf16" else 32,
            scale_elem_bytes={"device_bf16": 0, "device_int8_fp32": 4}.get(mode, 1),
        )
    mx8 = resident in {"fp8", "fp8_e4m3", "mxfp8"} and spec.execution_weight_scale_format() in {
        "e8m0", "fp8_e8m0", "ue8m0",
    }
    mx = mx8 or resident in {"mxfp8", "mxfp4"}
    if mx8:
        layout = replace(layout, resident_format="mxfp8")
    int4 = resident in {"int4", "w4a8", "w4a16"}
    int8 = resident in {"int8", "w8a8"}
    if int4:
        layout = replace(layout, resident_format="int4_pack", storage_format="INT4PACK")
        if spec.activation_format == "int8":
            layout = replace(layout, aux_bytes_per_out_channel=16)
    elif int8:
        static = "static" in spec.name.lower()
        layout = replace(
            layout, resident_format="int8", aux_bytes_per_out_channel=14 if static else 8,
            aux_bytes_per_in_channel=6 if static else 0, aux_bytes_fixed_per_tensor=3 if static else 0,
        )
    if mx or int4 or resident in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        group = spec.expert_block if category == "routed_expert" else spec.weight_block[1]
        layout = replace(
            layout, scale_group_size=32 if mx else group,
            scale_elem_bytes=1 if mx else int(spec.execution_weight_scale_bytes()) if group else 0,
            scale_pair_padded=mx,
        )
    if family in {"a2", "a3"} or (family == "a5" and mx):
        align = 64 if int4 or resident == "mxfp4" else 32 if int8 or mx or resident.startswith("fp8") else (
            8 if resident in {"fp32", "float32"} else 16
        )
        layout = replace(layout, storage_format="FRACTAL_NZ", nz_m_align=16, nz_k_align=align)
    return layout


def _layer_binding(
    plan: LayerPlan, quant: QuantSpec, source: QuantSpec, origin: QuantOrigin, family: str,
) -> LayerQuantBinding:
    layer = apply_layer_quant_override(quant, plan)
    qkv, out = {
        "mla": ("mla", "mla.o"),
        "kda": ("kda.q", "kda.o"),
        "gdn": ("gdn", "gdn.o"),
    }.get(plan.attention, ("attn.qkv", "attn.o"))
    return LayerQuantBinding(
        layer_idx=plan.index,
        attn_qkv_weight=layer.format_for(qkv),
        attn_o_weight=layer.format_for(out),
        ffn_routed_weight=layer.format_for("routed_expert"),
        ffn_shared_weight=layer.format_for("shared_expert"),
        activation_dtype=layer.for_category(qkv).activation_format,
        quant_origin=origin,
        post_load_weight_abi=_post_load_weight(qkv, apply_layer_quant_override(source, plan), layer, family),
    )


def _cache_abi(
    model: ModelSpec, quant: QuantSpec, baseline: QuantSpec, *,
    family: str, kv_dtype: str | None, index_dtype: str | None, role: str,
    mamba_cache_dtype: str, mamba_ssm_cache_dtype: str,
    gdn_checkpoint: bool, mamba_cache_mode: str, parallel: ParallelSpec,
    use_ubatching: bool, has_kv_transfer: bool, legacy_eagle_block_drop: bool,
    feature_plan: ResolvedFeaturePlan | None, weight_quant: ResolvedWeightQuant,
    kv_block_size_tokens: int | None, fa_quant_layer_indices: tuple[int, ...] | None,
) -> CacheStateABI:
    raw_kv = (kv_dtype or "").strip().lower()
    auto_kv = raw_kv in {"", "none", "auto"}
    kv = quant.kv_dtype or baseline.kv_dtype if auto_kv else raw_kv
    kv = {"c8": "int8", "bfloat16": "bf16", "float16": "fp16", "fp8": "fp8_e4m3",
          "mx_fp8": "mxfp8", "mxfp8_e4m3": "mxfp8"}.get(kv, kv)
    turbo = kv == "turboquant_4bit_nc"
    if not turbo:
        kv = _normalize_dtype(kv, "invalid_kv_cache_dtype")
    if auto_kv and dict(quant.source).get("kv_cache_tag") == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL":
        kv = "mxfp8"
    has_mla = any(plan.attention == "mla" for plan in model.layer_plans)
    native = quant.native_format
    producer_dtype = kv_producer_dtype(kv, native, is_mla=has_mla, role=role)
    producer = producer_dtype != kv
    recurrent = next((plan for plan in model.layer_plans if plan.recurrent_state_elements), None)
    ssm, conv = resolve_recurrent_dtypes(
        recurrent, mamba_cache_dtype=mamba_cache_dtype, mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )
    raw_index = (index_dtype or "").strip().lower()
    has_index_override = raw_index not in {"", "none", "auto"}
    index = None
    if has_index_override or any(plan.indexer for plan in model.layer_plans):
        index = raw_index if has_index_override else quant.index_dtype or baseline.index_dtype
        if not index or index == "auto" or (
            not has_index_override and weight_quant.curated_checkpoint_id is None
            and (dict(quant.source).get("index_dtype_source") == "unspecified"
                 or (quant is model.quant and index == "int8" and family == "a5"))
        ):
            index = "fp8" if family == "a5" else "int8"
        index = _normalize_dtype(index, "invalid_index_cache_dtype")
    fp8 = kv in {"fp8_e4m3", "fp8_e5m2"}
    mxfp = kv == "mxfp8"
    compressed_latent = any(
        plan.attention == "mla" and plan.mla_variant == "latent_mqa"
        for plan in model.layer_plans
    )
    layout = "PACKED_LATENT" if has_mla else "ND"
    mode = "none"
    packed = 0
    if turbo:
        layout, mode, packed = ("TURBOQUANT_V4", "turboquant_v4", 258) if compressed_latent else (
            "TURBOQUANT_SFA", "turboquant_sfa", 386,
        )
    elif mxfp:
        layout, mode = "C8_MXFP", "mxfp8_qfa"
    elif fp8:
        mode, packed = "fp8", 608 if compressed_latent else 0
    elif kv == "int8" and not producer:
        mode = "int8_c8"
    if feature_plan is not None and feature_plan.serving.enable_kv_nz and layout == "ND":
        layout = "NZ"
    fa_layers = ()
    if mode == "int8_c8" and (not has_mla or family == "a5" or role == "pd_decode"):
        scope = frozenset(fa_quant_layer_indices) if fa_quant_layer_indices is not None else None
        fa_layers = tuple(
            plan.index for plan in model.layer_plans
            if plan.attention not in {"gdn", "kda"} and plan.cache_kind != "none"
            and (scope is None or plan.index in scope)
            and (not auto_kv or apply_layer_quant_override(quant, plan).kv_dtype in {"int8", "c8"})
        )
    local_heads = max(1, ceil((model.num_kv_heads or model.num_heads) / parallel.tp))
    static_scale_bytes = 0
    if mxfp and not has_mla:
        static_scale_bytes = 8 * local_heads * ceil(model.head_dim / 32)
    elif fa_layers:
        static_scale_bytes = 8 * (max(plan.kv_lora_rank + plan.qk_rope_head_dim for plan in model.layer_plans if plan.attention == "mla")
                                  if has_mla else local_heads * model.head_dim)
    proposals = feature_plan.speculative.num_speculative_tokens if feature_plan is not None else 0
    pool_ratio = max((plan.index_kpool for plan in model.layer_plans if plan.index_kpool > 1), default=0)
    owners = ()
    residency = "hbm" if model.engram is not None else "none"
    if feature_plan is not None:
        if "enable_kvpp" in feature_plan.enabled_feature_ids and (group := parallel.tp * parallel.pcp) > 1:
            layers = len(model.layer_plans)
            owners = tuple(min(group - 1, number * group // layers) for number in range(layers))
        offload = feature_plan.serving.offload_policy
        if model.engram is not None and offload.engram_cpu_offload:
            residency = "host_pinned" if offload.engram_transfer_mode == "pinned_staging" else "host_uva"
    return CacheStateABI(
        main_kv_dtype=producer_dtype,
        prefill_kv_handoff_dtype=kv if producer else None,
        index_cache_dtype=index,
        mamba_ssm_state_dtype=ssm,
        mamba_conv_state_dtype=conv,
        gdn_prefill_checkpoint_enabled=gdn_checkpoint and any(
            gdn_checkpoint_eligible(
                plan, model_dtype=native, mamba_cache_mode=mamba_cache_mode,
                parallel=parallel, use_ubatching=use_ubatching,
                has_kv_transfer=has_kv_transfer or role != "colocated",
                legacy_eagle_block_drop=legacy_eagle_block_drop,
            )
            for plan in model.layer_plans
        ),
        kv_layout=layout,
        fa_quant_mode=mode,
        kv_block_size_tokens=kv_block_size_tokens if kv_block_size_tokens is not None else (512 if mxfp else 128),
        index_scale_dtype="fp32" if index in {"fp8", "fp8_e4m3", "fp8_e5m2"} else "fp16" if index == "int8" else None,
        fa_quant_layer_indices=fa_layers,
        packed_row_bytes_override=packed,
        kpool_tail_rows=pool_ratio + proposals if pool_ratio else 0,
        static_kv_scale_bytes_per_layer=static_scale_bytes,
        kvpp_layer_owner_rank=owners,
        kvpp_scratch_slots_per_rank=2 if owners else 0,
        engram_residency=residency,
    )


def _quant_inputs(
    model: ModelSpec, family: str, model_id: str | None, checkpoint_id: str | None,
    hf_config: Mapping[str, object] | None, runtime_quant: QuantSpec | str | None,
    stack_default: QuantSpec | str | None,
) -> tuple[str, str | None, QuantSpec, QuantSpec, QuantOrigin]:
    identity = model_id or model.name
    canonical = normalize_model_key(identity)
    if checkpoint_id is None and "/" in identity:
        checkpoint_id = identity
    curated_id, curated = _checkpoint_quant(canonical, family, checkpoint_id)
    source = curated
    if source is None and hf_config is not None:
        checkpoint = read_hf_quantization_config(hf_config, checkpoint_id=identity, base_config=hf_config)
        source = quant_spec_from_checkpoint_map(checkpoint, base_config=hf_config)
    if runtime_quant is not None:
        quant = quant_preset(runtime_quant, model=model) if isinstance(runtime_quant, str) else runtime_quant
        return canonical, curated_id, quant, source or model.quant, "runtime_override"
    if source is not None:
        return canonical, curated_id, source, source, "curated_checkpoint" if curated is not None else "hf_config"
    default = quant_preset(stack_default, model=model) if isinstance(stack_default, str) else stack_default
    return canonical, curated_id, default or model.quant, model.quant, "stack_default"


def _weight_binding(
    model: ModelSpec, family: str, canonical: str, curated_id: str | None,
    quant: QuantSpec, source: QuantSpec, origin: QuantOrigin,
) -> ResolvedWeightQuant:
    role = "engram_table" if model.engram is not None else "routed_expert" if model.num_experts else "attn.qkv"
    return ResolvedWeightQuant(
        canonical, curated_id,
        tuple(_layer_binding(plan, quant, source, origin, family) for plan in model.layer_plans),
        _post_load_weight(role, source, quant, family),
    )


def resolve_checkpoint_weight_quant(
    model: ModelSpec, *, hw: ResolvedHardwareEnv | None = None, hw_family: str | None = None,
    model_id: str | None = None, checkpoint_id: str | None = None, hf_config: Mapping[str, object] | None = None,
    runtime_quant: QuantSpec | str | None = None, stack_default: QuantSpec | str | None = None,
) -> ResolvedWeightQuant:
    """Resolve checkpoint identity and post-load weight facts before feature selection."""
    model = normalize_model(model)
    family = normalize_hw_family(hw.soc_arch if hw is not None else hw_family or "")
    return _weight_binding(model, family, *_quant_inputs(model, family, model_id, checkpoint_id,
                                                        hf_config, runtime_quant, stack_default))


def resolve_cache_state_abi(
    model: ModelSpec, *, weight_quant: ResolvedWeightQuant, feature_plan: ResolvedFeaturePlan | None = None,
    hw: ResolvedHardwareEnv | None = None, hw_family: str | None = None, cache_quant: QuantSpec | None = None,
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated",
    kv_cache_dtype: str | None = None, index_cache_dtype: str | None = None,
    mamba_cache_dtype: str = "auto", mamba_ssm_cache_dtype: str = "auto", mamba_cache_mode: str = "none",
    gdn_internal_prefill_checkpoints: bool = False, parallel: ParallelSpec = _DEFAULT_PARALLEL,
    use_ubatching: bool = False, has_kv_transfer: bool = False, legacy_eagle_block_drop: bool = False,
    kv_block_size_tokens: int | None = None, fa_quant_layer_indices: tuple[int, ...] | None = None,
) -> CacheStateABI:
    """Bind cache planes after the runtime has selected its serving features."""
    model = normalize_model(model)
    family = normalize_hw_family(hw.soc_arch if hw is not None else hw_family or "")
    _, curated = _checkpoint_quant(weight_quant.model_id, family, weight_quant.curated_checkpoint_id)
    baseline = curated or model.quant
    if feature_plan is not None:
        role = feature_plan.role
        spec = feature_plan.speculative
        mamba_cache_dtype = spec.mamba_cache_dtype
        mamba_ssm_cache_dtype = spec.mamba_ssm_cache_dtype
        mamba_cache_mode = spec.mamba_cache_mode
        gdn_internal_prefill_checkpoints = spec.gdn_internal_prefill_checkpoints
        use_ubatching = feature_plan.serving.use_ubatching
        has_kv_transfer = feature_plan.serving.kv_transfer_connector != "none"
        legacy_eagle_block_drop = spec.use_eagle_block_drop and not spec.num_hash_lookahead_tokens
    if kv_block_size_tokens is not None and kv_block_size_tokens <= 0:
        raise ModelingError("kv_block_size_tokens_must_be_positive")
    return _cache_abi(
        model, cache_quant or baseline, baseline, family=family, kv_dtype=kv_cache_dtype,
        index_dtype=index_cache_dtype, role=role, mamba_cache_dtype=mamba_cache_dtype,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype, gdn_checkpoint=gdn_internal_prefill_checkpoints,
        mamba_cache_mode=mamba_cache_mode, parallel=parallel, use_ubatching=use_ubatching,
        has_kv_transfer=has_kv_transfer, legacy_eagle_block_drop=legacy_eagle_block_drop,
        feature_plan=feature_plan, weight_quant=weight_quant, kv_block_size_tokens=kv_block_size_tokens,
        fa_quant_layer_indices=fa_quant_layer_indices,
    )


def resolve_checkpoint_quant(
    model: ModelSpec,
    *,
    hw_family: str | None = None,
    hw: ResolvedHardwareEnv | None = None,
    feature_plan: ResolvedFeaturePlan | None = None,
    model_id: str | None = None,
    checkpoint_id: str | None = None,
    hf_config: Mapping[str, object] | None = None,
    runtime_quant: QuantSpec | str | None = None,
    stack_default: QuantSpec | str | None = None,
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated",
    kv_cache_dtype: str | None = None,
    index_cache_dtype: str | None = None,
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_cache_mode: str = "none",
    gdn_internal_prefill_checkpoints: bool = False,
    parallel: ParallelSpec = _DEFAULT_PARALLEL,
    use_ubatching: bool = False,
    has_kv_transfer: bool = False,
    legacy_eagle_block_drop: bool = False,
    kv_block_size_tokens: int | None = None,
    fa_quant_layer_indices: tuple[int, ...] | None = None,
) -> ResolvedCheckpointQuant:
    """Resolve runtime pins, curated checkpoint, HF config, then stack defaults.

    The selected checkpoint identity survives a runtime precision override.
    The resolver consumes in-memory HF config and packaged checkpoint descriptors.
    """
    model = normalize_model(model)
    family = normalize_hw_family(hw.soc_arch if hw is not None else hw_family or "")
    inputs = _quant_inputs(model, family, model_id, checkpoint_id, hf_config, runtime_quant, stack_default)
    weights = _weight_binding(model, family, *inputs)
    cache = resolve_cache_state_abi(
        model, weight_quant=weights, feature_plan=feature_plan, hw_family=family, cache_quant=inputs[2],
        kv_cache_dtype=kv_cache_dtype, index_cache_dtype=index_cache_dtype, role=role,
        mamba_cache_dtype=mamba_cache_dtype, mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        mamba_cache_mode=mamba_cache_mode, gdn_internal_prefill_checkpoints=gdn_internal_prefill_checkpoints,
        parallel=parallel, use_ubatching=use_ubatching, has_kv_transfer=has_kv_transfer,
        legacy_eagle_block_drop=legacy_eagle_block_drop, kv_block_size_tokens=kv_block_size_tokens,
        fa_quant_layer_indices=fa_quant_layer_indices,
    )
    post_load = weights.post_load_weight_abi
    if post_load is not None and post_load.role == "engram_table" and feature_plan is not None:
        post_load = replace(post_load, host_offloaded=cache.engram_residency in {"host_uva", "host_pinned"})
    return ResolvedCheckpointQuant(weights.model_id, weights.curated_checkpoint_id, weights.layer_bindings, cache, post_load)
