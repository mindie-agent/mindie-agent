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
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil
from typing import Literal

from mindie_agent.contracts.stage_e_admission import (
    UNSUPPORTED_EFFECTIVE_QUANT_CLASSES,
    StackReleasePin,
    is_supported_effective_quant_class,
)
from mindie_agent.sim.catalog.cache_traits import kv_producer_dtype
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
    read_hf_quantization_config,
)
from mindie_agent.sim.catalog.hf_config import (
    ExactQuantSpec,
    canonical_kv_dtype,
    exact_quant_format,
    exact_quant_preset,
    resolve_quant,
)
from mindie_agent.sim.catalog.loading import normalize_model
from mindie_agent.sim.catalog.npu_checkpoints import (
    DEFAULT_NPU_CHECKPOINTS,
    declared_kv_quant_tag,
    dense_c8_channel_quantization,
    lookup_registered_checkpoint,
    normalize_hw_family,
    normalize_model_key,
)
from mindie_agent.sim.catalog.quant import apply_layer_quant_override, resolve_auto_va_quant
from mindie_agent.sim.catalog.recurrent_cache import (
    gdn_checkpoint_eligible,
    resolve_recurrent_dtypes,
)
from mindie_agent.sim.ir import (
    CacheDtypeBinding,
    DTypeCode,
    LayerQuantBinding,
    PostLoadWeightABI,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    ResolvedWeightQuant,
    parse_dtype_code,
    parse_optional_dtype_code,
    parse_weight_format,
)
from mindie_agent.sim.ir.bindings import CachePoolRegion, CanonicalValueEncoder, canonical_sha256
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, _normalize_dtype
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import MX_SCALE_GROUP_SIZE, EngramStorageMode, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

_DEFAULT_PARALLEL = ParallelSpec()

QuantOrigin = Literal["curated_checkpoint", "hf_config", "runtime_override", "stack_default"]


@dataclass(frozen=True, slots=True)
class ExactPostLoadWeightABI(PostLoadWeightABI):
    quant_format: Slot[QuantFormatSpec] = EMPTY_SLOT
    expert_overrides_sha256: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = PostLoadWeightABI.canonical_fields(self, encode)
        fields["quant_format"] = encode(self.quant_format)
        fields["expert_overrides_sha256"] = encode(self.expert_overrides_sha256)
        return fields

    def physical_matrix_bytes(self, rows: int, cols: int, elem_bits: int) -> tuple[int, int, int]:
        payload, padding, aux = PostLoadWeightABI.physical_matrix_bytes(self, rows, cols, elem_bits)
        if self.quant_format.present and rows > 0 and cols > 0:
            _, scales, transforms = self.quant_format.value.physical_bytes((rows, cols))
            aux = scales + transforms
        return payload, padding, aux


@dataclass(frozen=True, slots=True)
class _CheckpointQuant:
    checkpoint_id: str
    quant: QuantSpec


def _checkpoint_quant(
    model_id: str, hw: str, checkpoint_id: Slot[str],
) -> Slot[_CheckpointQuant]:
    if checkpoint_id.present:
        checkpoint = lookup_registered_checkpoint(checkpoint_id.value, hw)
    else:
        default = DEFAULT_NPU_CHECKPOINTS.get((model_id, hw))
        checkpoint = Slot.of(default) if default is not None else Slot()
    if checkpoint.present:
        spec = checkpoint.value
        return Slot.of(_CheckpointQuant(spec.repo_id, spec.build_quant_spec()))
    if checkpoint_id.present and (curated := lookup_curated_checkpoint(checkpoint_id.value)).present:
        return Slot.of(_CheckpointQuant(curated.value.checkpoint_id, quant_spec_from_checkpoint_map(curated.value)))
    return Slot()


class _WeightRole(StrEnum):
    ENGRAM = "engram_table"


def _post_load_weight(
    category: str, source: QuantSpec, quant: QuantSpec, family: str,
) -> PostLoadWeightABI:
    resident = parse_weight_format(quant.format_for(category))
    layout = PostLoadWeightABI(category, parse_weight_format(source.source_format_for(category)), resident, "ND")
    spec = quant.for_category(category)
    if category == _WeightRole.ENGRAM:
        mode = EngramStorageMode(spec.engram_table_mode)
        return replace(
            layout, host_offloaded=mode is EngramStorageMode.HOST_FP8_E8M0,
            scale_group_size=MX_SCALE_GROUP_SIZE if mode.scale_bytes else 0,
            scale_elem_bytes=mode.scale_bytes,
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
    exact = spec.format_spec if isinstance(spec, ExactQuantSpec) else None
    if exact is None:
        match = exact_quant_format(spec.name)
        exact = match.value if match.found else None
    if exact is not None and (exact.kv_cache_applicable or resident in {"bf16", "fp16", "fp32"}):
        exact = None
    expert_digest = canonical_sha256((quant.expert_quant_count, quant.expert_quant_overrides)) if (
        category == "routed_expert" and quant.expert_quant_overrides
    ) else ""
    if exact is not None or expert_digest:
        if exact is not None:
            exact = replace(exact, storage_layout=layout.storage_format if layout.storage_format != "INT4PACK" else "ND")
            layout = replace(layout, scale_group_size=exact.group_shape[1], scale_elem_bytes=exact.scale_elem_bits // 8,
                             scale_pair_padded=exact.scale_pack_multiple == 2)
        return ExactPostLoadWeightABI(
            role=layout.role, source_format=layout.source_format, resident_format=layout.resident_format,
            storage_format=layout.storage_format, nz_m_align=layout.nz_m_align, nz_k_align=layout.nz_k_align,
            aux_bytes_per_out_channel=layout.aux_bytes_per_out_channel,
            aux_bytes_per_in_channel=layout.aux_bytes_per_in_channel,
            aux_bytes_fixed_per_tensor=layout.aux_bytes_fixed_per_tensor, scale_group_size=layout.scale_group_size,
            scale_elem_bytes=layout.scale_elem_bytes, scale_pair_padded=layout.scale_pair_padded,
            pdmix_mode=layout.pdmix_mode, host_offloaded=layout.host_offloaded,
            quant_format=Slot.of(exact) if exact is not None else Slot(), expert_overrides_sha256=expert_digest,
        )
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
    qkv_activation = parse_dtype_code(layer.for_category(qkv).activation_format)
    routed_activation = parse_dtype_code(layer.for_category("routed_expert").activation_format)
    post_load = Slot.of(_post_load_weight(qkv, apply_layer_quant_override(source, plan), layer, family))
    args = (
        plan.index, layer.format_for(qkv), layer.format_for(out), layer.format_for("routed_expert"),
        layer.format_for("shared_expert"), qkv_activation, origin, post_load,
    )
    routed_slot = Slot.of(routed_activation) if plan.num_experts and routed_activation != qkv_activation else EMPTY_SLOT
    return LayerQuantBinding(*args, routed_activation_dtype=routed_slot)


def _cache_abi(
    model: ModelSpec, quant: QuantSpec, baseline: QuantSpec, *,
    family: str, kv_dtype: str, index_dtype: str, role: str,
    mamba_cache_dtype: str, mamba_ssm_cache_dtype: str,
    gdn_checkpoint: bool, mamba_cache_mode: str, parallel: ParallelSpec,
    use_ubatching: bool, has_kv_transfer: bool, legacy_eagle_block_drop: bool,
    feature_plan: Slot[ResolvedFeaturePlan], weight_quant: ResolvedWeightQuant,
    kv_block_size_tokens: Slot[int], fa_quant_layer_indices: Slot[tuple[int, ...]],
) -> CacheDtypeBinding:
    raw_kv = canonical_kv_dtype(kv_dtype)
    auto_kv = raw_kv in {"", "none", "auto"}
    kv = canonical_kv_dtype(quant.kv_dtype or baseline.kv_dtype) if auto_kv else raw_kv
    kv = {"c8": "int8", "bfloat16": "bf16", "float16": "fp16", "fp8": "fp8_e4m3",
          "mx_fp8": "mxfp8", "mxfp8_e4m3": "mxfp8"}.get(kv, kv)
    turbo = kv == "turboquant_4bit_nc"
    if not turbo:
        kv = _normalize_dtype(kv, "invalid_kv_cache_dtype")
    if auto_kv and next((value for key, value in reversed(quant.source) if key == "kv_cache_tag"), "") == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL":
        kv = "mxfp8"
    has_mla = any(plan.attention == "mla" for plan in model.layer_plans)
    native = quant.native_format
    producer_dtype = kv_producer_dtype(kv, native, is_mla=has_mla, role=role)
    producer = producer_dtype != kv
    recurrent = next((plan for plan in model.layer_plans if plan.recurrent_state_elements), None)
    ssm, conv = resolve_recurrent_dtypes(
        Slot.of(recurrent) if recurrent is not None else Slot(), mamba_cache_dtype=mamba_cache_dtype, mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
    )
    raw_index = index_dtype.strip().lower()
    has_index_override = raw_index not in {"", "none", "auto"}
    index = None
    if has_index_override or any(plan.indexer for plan in model.layer_plans):
        index = raw_index if has_index_override else quant.index_dtype or baseline.index_dtype
        if not index or index == "auto" or (
            not has_index_override and not weight_quant.curated_checkpoint_id.present
            and (next((value for key, value in reversed(quant.source) if key == "index_dtype_source"), "") == "unspecified"
                 or (quant is model.quant.value and index == "int8" and family == "a5"))
        ):
            index = "fp8" if family == "a5" else "int8"
        index = _normalize_dtype(index, "invalid_index_cache_dtype")
    fp8 = kv in {"fp8_e4m3", "fp8_e5m2"}
    mxfp = kv == "mxfp8"
    compressed_latent = any(
        plan.attention == "mla" and plan.mla_variant == "latent_mqa"
        for plan in model.layer_plans
    )
    layout: Literal["ND", "NZ", "PACKED_LATENT", "TURBOQUANT_V4", "TURBOQUANT_SFA", "C8_MXFP"]
    layout = "PACKED_LATENT" if has_mla else "ND"
    mode: Literal["none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"] = "none"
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
    if feature_plan.present and feature_plan.value.serving.enable_kv_nz and layout == "ND":
        layout = "NZ"
    fa_layers: tuple[int, ...] = ()
    if mode == "int8_c8" and (not has_mla or family == "a5" or role == "pd_decode"):
        scope = frozenset(fa_quant_layer_indices.value) if fa_quant_layer_indices.present else frozenset()
        fa_layers = tuple(
            plan.index for plan in model.layer_plans
            if plan.attention not in {"gdn", "kda"} and plan.cache_kind != "none"
            and (not fa_quant_layer_indices.present or plan.index in scope)
            and (not auto_kv or apply_layer_quant_override(quant, plan).kv_dtype in {"int8", "c8"})
        )
    local_heads = max(1, ceil((model.num_kv_heads or model.num_heads) / parallel.tp))
    block_size = kv_block_size_tokens.value_or(512 if mxfp else 128)
    if layout in {"ND", "NZ"} and fa_layers and all(
        dense_c8_channel_quantization(
            plan, declared_kv_quant_tag(quant, plan), model.activation_dtype, local_heads, block_size,
        ) is not None
        for plan in model.layer_plans if plan.index in fa_layers
    ):
        layout = "NZ"
    static_scale_bytes = 0
    if mxfp and not has_mla:
        static_scale_bytes = 8 * local_heads * ceil(model.head_dim / 32)
    elif fa_layers:
        static_scale_bytes = 8 * (max(plan.kv_lora_rank + plan.qk_rope_head_dim for plan in model.layer_plans if plan.attention == "mla")
                                  if has_mla else local_heads * model.head_dim)
    proposals = feature_plan.value.speculative.num_speculative_tokens if feature_plan.present else 0
    pool_ratio = max((plan.index_kpool for plan in model.layer_plans if plan.index_kpool > 1), default=0)
    owners: tuple[int, ...] = ()
    residency: Literal["none", "hbm", "host_pinned", "host_uva"] = "hbm" if model.engram.present else "none"
    if feature_plan.present:
        features = feature_plan.value
        if "enable_kvpp" in features.enabled_feature_ids and (group := parallel.tp * parallel.pcp) > 1:
            layers = len(model.layer_plans)
            owners = tuple(min(group - 1, number * group // layers) for number in range(layers))
        offload = features.serving.offload_policy
        if model.engram.present and offload.engram_cpu_offload:
            residency = "host_pinned" if offload.engram_transfer_mode == "pinned_staging" else "host_uva"
    main_kv_code = DTypeCode.INT4 if turbo else parse_dtype_code(producer_dtype)
    handoff_slot: Slot[DTypeCode] = Slot.of(parse_dtype_code(kv)) if producer else Slot()
    index_code_slot: Slot[DTypeCode] = Slot.of(parse_dtype_code(index)) if index is not None else Slot()
    index_scale_slot: Slot[DTypeCode] = Slot()
    if index_code_slot.present:
        if index_code_slot.value in {DTypeCode.MXFP4, DTypeCode.MXFP8}:
            index_scale_slot = Slot.of(DTypeCode.FP8_E8M0)
        elif index_code_slot.value in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}:
            index_scale_slot = Slot.of(DTypeCode.FP32)
        elif index_code_slot.value == DTypeCode.INT8:
            index_scale_slot = Slot.of(DTypeCode.FP16)
    return CacheDtypeBinding(
        main_kv_dtype=main_kv_code,
        prefill_kv_handoff_dtype=handoff_slot,
        index_cache_dtype=index_code_slot,
        mamba_ssm_state_dtype=parse_optional_dtype_code(ssm),
        mamba_conv_state_dtype=parse_optional_dtype_code(conv),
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
        kv_block_size_tokens=block_size,
        index_scale_dtype=index_scale_slot,
        fa_quant_layer_indices=fa_layers,
        packed_row_bytes_override=packed,
        kpool_tail_rows=pool_ratio + proposals if pool_ratio else 0,
        static_kv_scale_bytes_per_layer=static_scale_bytes,
        kvpp_layer_owner_rank=owners,
        kvpp_scratch_slots_per_rank=2 if owners else 0,
        engram_residency=residency,
    )


def _quant_inputs(
    model: ModelSpec, family: str, model_id: str, checkpoint_id: Slot[str],
    hf_config: Slot[Mapping[str, JsonValue]], runtime_quant: Slot[QuantSpec | str],
    stack_default: Slot[QuantSpec | str], *, shipping: bool,
) -> tuple[str, Slot[str], QuantSpec, QuantSpec, QuantOrigin]:
    identity = model_id or model.name
    canonical = normalize_model_key(identity)
    if not checkpoint_id.present and "/" in identity:
        checkpoint_id = Slot.of(identity)
    curated = _checkpoint_quant(canonical, family, checkpoint_id)
    curated_id: Slot[str] = Slot.of(curated.value.checkpoint_id) if curated.present else Slot()
    source: Slot[QuantSpec] = Slot.of(curated.value.quant) if curated.present else Slot()
    if not source.present and hf_config.present:
        config = hf_config.value
        if checkpoint_id.present:
            repo_id = checkpoint_id.value
            declared_ids = (model_id, config.get("_name_or_path"), model.checkpoint_repo_id)
            if not any(isinstance(value, str) and value.strip().casefold() == repo_id.casefold()
                       for value in declared_ids):
                raise ModelingError(f"checkpoint_quantization_unresolved:{repo_id}:{family}")
        evidence_id = checkpoint_id.value_or(identity)
        try:
            declared, gaps = resolve_quant(config)
            if isinstance(declared, ExactQuantSpec) and declared.format_spec is not None and not gaps:
                source = Slot.of(declared)
            else:
                checkpoint = read_hf_quantization_config(config, checkpoint_id=evidence_id)
                source = Slot.of(quant_spec_from_checkpoint_map(checkpoint, base_config=config))
        except ModelingError as exc:
            raise ModelingError(f"checkpoint_quantization_unresolved:{evidence_id}:{family}:{exc}") from exc
    if checkpoint_id.present and not source.present:
        raise ModelingError(f"checkpoint_quantization_unresolved:{checkpoint_id.value}:{family}")
    baseline = source.value_or(model.quant.value)

    def effective(selection: QuantSpec | str) -> QuantSpec:
        if isinstance(selection, str):
            selector = selection.strip().lower()
            if selector in {"auto", "auto_va"}:
                if source.present:
                    return effective(baseline)
                if shipping and family not in {"a2", "a3", "a5"}:
                    raise ModelingError(f"model_effective_quant_unsupported:{selector}")
                preset, kv_dtype, index_dtype = resolve_auto_va_quant(model, family)
                quant = replace(exact_quant_preset(preset, baseline), kv_dtype=kv_dtype, index_dtype=index_dtype)
            else:
                _validate_effective_quant_class(selector, shipping=shipping)
                quant = exact_quant_preset(selector, baseline)
        else:
            quant = selection
        _validate_effective_quant_class(quant.name, shipping=shipping)
        return quant

    if runtime_quant.present:
        return canonical, curated_id, effective(runtime_quant.value), baseline, "runtime_override"
    if source.present:
        return canonical, curated_id, effective(baseline), baseline, "curated_checkpoint" if curated.present else "hf_config"
    return canonical, curated_id, effective(stack_default.value_or(baseline)), baseline, "stack_default"


def _validate_effective_quant_class(name: str, *, shipping: bool) -> None:
    # Check unsupported classes without treating arbitrary checkpoint labels as selectors.
    label = name.strip().casefold().replace("-", "_")
    if shipping and not is_supported_effective_quant_class(label) and (
        label in UNSUPPORTED_EFFECTIVE_QUANT_CLASSES or label.startswith("w4a16") or label.endswith("_proxy")
    ):
        raise ModelingError(f"model_effective_quant_unsupported:{label}")


def _weight_binding(
    model: ModelSpec, family: str, canonical: str, curated_id: Slot[str],
    quant: QuantSpec, source: QuantSpec, origin: QuantOrigin,
) -> ResolvedWeightQuant:
    role = "engram_table" if model.engram.present else "routed_expert" if model.num_experts else "attn.qkv"
    return ResolvedWeightQuant(
        canonical, curated_id,
        tuple(_layer_binding(plan, quant, source, origin, family) for plan in model.layer_plans),
        Slot.of(_post_load_weight(role, source, quant, family)),
    )


def resolve_checkpoint_weight_quant(
    model: ModelSpec, *, hw: Slot[ResolvedHardwareEnv] = EMPTY_SLOT, hw_family: str = "",
    model_id: str = "", checkpoint_id: Slot[str] = EMPTY_SLOT, hf_config: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    runtime_quant: Slot[QuantSpec | str] = EMPTY_SLOT, stack_default: Slot[QuantSpec | str] = EMPTY_SLOT,
    shipping: bool = True,
) -> ResolvedWeightQuant:
    """Resolve checkpoint identity and post-load weight facts before feature selection."""
    model = normalize_model(model)
    arch = hw.value.soc_arch if hw.present else hw_family
    family = normalize_hw_family(arch)
    return _weight_binding(model, family, *_quant_inputs(
        model, family, model_id, checkpoint_id, hf_config, runtime_quant, stack_default,
        shipping=shipping and arch.casefold() != "target",
    ))


def resolve_cache_state_abi(
    model: ModelSpec, *, weight_quant: ResolvedWeightQuant, feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    hw: Slot[ResolvedHardwareEnv] = EMPTY_SLOT, hw_family: str = "", cache_quant: Slot[QuantSpec] = EMPTY_SLOT,
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated",
    kv_cache_dtype: str = "", index_cache_dtype: str = "",
    mamba_cache_dtype: str = "auto", mamba_ssm_cache_dtype: str = "auto", mamba_cache_mode: str = "none",
    gdn_internal_prefill_checkpoints: bool = False, parallel: ParallelSpec = _DEFAULT_PARALLEL,
    use_ubatching: bool = False, has_kv_transfer: bool = False, legacy_eagle_block_drop: bool = False,
    kv_block_size_tokens: Slot[int] = EMPTY_SLOT, fa_quant_layer_indices: Slot[tuple[int, ...]] = EMPTY_SLOT,
    kv_pool_num_blocks: Slot[int] = EMPTY_SLOT,
    kv_pool_regions: tuple[CachePoolRegion, ...] = (),
) -> CacheDtypeBinding:
    """Bind cache planes after the runtime has selected its serving features."""
    model = normalize_model(model)
    family = normalize_hw_family(hw.value.soc_arch if hw.present else hw_family)
    curated = _checkpoint_quant(weight_quant.model_id, family, weight_quant.curated_checkpoint_id)
    baseline = curated.value.quant if curated.present else model.quant.value
    if feature_plan.present:
        features = feature_plan.value
        if features.role == "pd_disaggregated":
            raise ModelingError("step_concrete_deployment_role_required")
        role = features.role
        spec = features.speculative
        mamba_cache_dtype = spec.mamba_cache_dtype
        mamba_ssm_cache_dtype = spec.mamba_ssm_cache_dtype
        mamba_cache_mode = spec.mamba_cache_mode
        gdn_internal_prefill_checkpoints = spec.gdn_internal_prefill_checkpoints
        use_ubatching = features.serving.use_ubatching
        has_kv_transfer = features.serving.kv_transfer_connector != "none"
        legacy_eagle_block_drop = spec.use_eagle_block_drop and not spec.num_hash_lookahead_tokens
    if kv_block_size_tokens.present and kv_block_size_tokens.value <= 0:
        raise ModelingError("kv_block_size_tokens_must_be_positive")
    cache = _cache_abi(
        model, cache_quant.value_or(baseline), baseline, family=family, kv_dtype=kv_cache_dtype,
        index_dtype=index_cache_dtype, role=role, mamba_cache_dtype=mamba_cache_dtype,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype, gdn_checkpoint=gdn_internal_prefill_checkpoints,
        mamba_cache_mode=mamba_cache_mode, parallel=parallel, use_ubatching=use_ubatching,
        has_kv_transfer=has_kv_transfer, legacy_eagle_block_drop=legacy_eagle_block_drop,
        feature_plan=feature_plan, weight_quant=weight_quant, kv_block_size_tokens=kv_block_size_tokens,
        fa_quant_layer_indices=fa_quant_layer_indices,
    )
    return replace(cache, kv_pool_num_blocks=kv_pool_num_blocks, kv_pool_regions=kv_pool_regions)


def resolve_checkpoint_quant(
    model: ModelSpec,
    *,
    hw_family: str = "",
    hw: Slot[ResolvedHardwareEnv] = EMPTY_SLOT,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    model_id: str = "",
    checkpoint_id: Slot[str] = EMPTY_SLOT,
    hf_config: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    runtime_quant: Slot[QuantSpec | str] = EMPTY_SLOT,
    stack_default: Slot[QuantSpec | str] = EMPTY_SLOT,
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated",
    kv_cache_dtype: str = "",
    index_cache_dtype: str = "",
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_cache_mode: str = "none",
    gdn_internal_prefill_checkpoints: bool = False,
    parallel: ParallelSpec = _DEFAULT_PARALLEL,
    use_ubatching: bool = False,
    has_kv_transfer: bool = False,
    legacy_eagle_block_drop: bool = False,
    kv_block_size_tokens: Slot[int] = EMPTY_SLOT,
    fa_quant_layer_indices: Slot[tuple[int, ...]] = EMPTY_SLOT,
) -> ResolvedCheckpointQuant:
    """Resolve runtime pins, curated checkpoint, HF config, then stack defaults.

    The selected checkpoint identity survives a runtime precision override.
    The resolver consumes in-memory HF config and packaged checkpoint descriptors.
    """
    model = normalize_model(model)
    arch = hw.value.soc_arch if hw.present else hw_family
    family = normalize_hw_family(arch)
    shipping = arch.casefold() != "target" and (
        not feature_plan.present or feature_plan.value.stack_id != StackReleasePin.IDEAL_TARGET.value
    )
    inputs = _quant_inputs(model, family, model_id, checkpoint_id, hf_config, runtime_quant, stack_default, shipping=shipping)
    weights = _weight_binding(model, family, *inputs)
    cache = resolve_cache_state_abi(
        model, weight_quant=weights, feature_plan=feature_plan, hw_family=family, cache_quant=Slot.of(inputs[2]),
        kv_cache_dtype=kv_cache_dtype, index_cache_dtype=index_cache_dtype, role=role,
        mamba_cache_dtype=mamba_cache_dtype, mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        mamba_cache_mode=mamba_cache_mode, gdn_internal_prefill_checkpoints=gdn_internal_prefill_checkpoints,
        parallel=parallel, use_ubatching=use_ubatching, has_kv_transfer=has_kv_transfer,
        legacy_eagle_block_drop=legacy_eagle_block_drop, kv_block_size_tokens=kv_block_size_tokens,
        fa_quant_layer_indices=fa_quant_layer_indices,
    )
    post_load = weights.post_load_weight_abi
    if post_load.present and post_load.value.role == _WeightRole.ENGRAM and feature_plan.present:
        post_load = Slot.of(replace(post_load.value, host_offloaded=cache.engram_residency in {"host_uva", "host_pinned"}))
    return ResolvedCheckpointQuant(weights.model_id, weights.curated_checkpoint_id, weights.layer_bindings, cache, post_load)
