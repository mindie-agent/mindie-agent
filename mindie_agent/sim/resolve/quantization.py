# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Normalize checkpoint precision and bind static cache and weight ABIs.

[Role] Own model and draft quantization, per-port ABIs and prepared weights.
[Invariants] Both input formats share the same tensor and cache layout derivation.
[Timeouts & Locks] No remote calls or waits.
[Side-Effect Policy] Produce immutable values and leave caller-owned inputs untouched.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.catalog.cache_format import resolve_layer_cache_abis
from mindie_agent.sim.catalog.checkpoint_reader import (
    _SUPPORTED_HF_QUANT_METHODS,
    CheckpointSource,
    EngramStorageMode,
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.checkpoint_reader import ModelSlimQuantTag as Tag
from mindie_agent.sim.catalog.companion_drafts import (
    COMPANION_DRAFTS,
    MLA_COMPANION_PROFILES,
    CompanionDraft,
)
from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans, declared_draft_for_method
from mindie_agent.sim.catalog.hf_config import exact_quant_preset
from mindie_agent.sim.catalog.kimi import kimi_dspark_for_checkpoint
from mindie_agent.sim.catalog.loading import normalize_model
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import CachePlaneABI, CacheStateABI
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointOrigin,
    CheckpointProvenance,
    CheckpointQuantMap,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import wire_array
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    CacheRegionFormatSpec,
    NativeKeypoolCallerSpec,
    QuantSpec,
)
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan, resolve_checkpoint_cache_abis
from mindie_agent.sim.schema.stack_quant import (
    PreparedWeightSpec,
    resolve_checkpoint_tensor_abi,
    resolve_synthetic_preset_tag,
)
from mindie_agent.sim.spec.overrides import is_set, resolve_or
from mindie_agent.sim.spec.types import OptimizationSpec

from . import modes
from .contracts import (
    QuantRequest,
    QuantRequestKind,
    SolvedQuantBinding,
    SolvedSpeculationGeometry,
    has_checkpoint_quantization,
    uses_gated_ring_indexer,
    uses_weighted_pool_indexer,
)
from .stack_rules import DEFAULT_INDEX_KERNEL_BLOCK_SIZE, ArchFamilyId, StackProfileRule

_BLOCK_DRAFT_METHODS: Final[frozenset[str]] = frozenset({"dspark", "dflash", "dflash2"})


_UNQUANT_TOKENS: Final[frozenset[str]] = frozenset({"", "none", "auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_QUANT_PRESET_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "hf_fp8_block": "fp8", "fp8_block": "fp8", "fp8_e4m3": "fp8", "fp8_e4m3fn": "fp8",
    "mxfp8_w8a8": "mxfp8", "mxfp8_dynamic": "mxfp8", "modelopt_mxfp8": "mxfp8",
    **dict.fromkeys(("w8a8_dyn", "w8a8_pertoken"), "w8a8_dynamic"),
})
_CHECKPOINT_QUANT_TAG_ALIASES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "HF_FP8_BLOCK": ("FP8_BLOCK", "FP8_BLOCK"), "FP8_E4M3FN": ("FP8_E4M3", "FP8_E4M3"),
    "W8A8_STATIC": ("W8A8", "W8A8"), "W8A8C8": ("W8A8", "W8A8"),
    "W8A8_DYN": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"), "W8A8_PERTOKEN": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "W8A8+W8A8_DYNAMIC": ("W8A8", "W8A8_DYNAMIC"), "W8A8+W4A8_DYNAMIC": ("W8A8", "W4A8_DYNAMIC"),
    "W8A8_DYNAMIC+W4A8_DYNAMIC": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W4A8C8": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"), "MXFP8_W8A8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "MODELOPT_MXFP8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "W8A8_MXFP8+W4A4_MXFP4": ("W8A8_MXFP8", "W4A4_MXFP4"),
    "W8A8_MXFP8+W4A8_MXFP": ("W8A8_MXFP8", "W4A8_MXFP"),
    "FP8_DYNAMIC+MXFP4_EXPERTS": ("FP8_DYNAMIC", "W4A8_MXFP"),
    "HIFP8": ("FP8_DYNAMIC", "FP8_DYNAMIC"), "HIFLOAT8": ("FP8_DYNAMIC", "FP8_DYNAMIC"),
})
_EXTRA_COMPANION_BY_GEOMETRY: Final[Mapping[tuple[str, int], tuple[str, CompanionDraft]]] = MappingProxyType({
    ("eagle3", 3072): (
        "published/eagle3-h3072",
        CompanionDraft("eagle3", 1, 3072, 8192, 24, 8, 128, 32000, 196608, target_layers=(1, 30, 58)),
    ),
})


_POOL_PROJECTION_CATEGORIES: Final[tuple[str, str]] = ("indexer.pool_projection", "indexer.pool_gate")
_FP32_SCALE_BYTES: Final[int] = 4
_KV_CACHE_TAG_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "fp8_e4m3fn": "FP8_E4M3",
    "mx_fp8": "MXFP8",
    "mxfp8_e4m3": "MXFP8",
})
_LINEAR_CACHE_ATTN_KINDS: Final[frozenset[str]] = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})
_CURATED_MATCHABLE_QUANTS = {
    tag.value: tag for tag in (
        Tag.W8A8_DYNAMIC, Tag.W8A8_MXFP8, Tag.MXFP8, Tag.W4A4_MXFP4,
        Tag.MXFP4, Tag.W4A8_DYNAMIC, Tag.W4A8, Tag.W4A8_MXFP,
    )
}
_MIXED_FLOAT_TAGS = frozenset({Tag.W4A8_MXFP, Tag.W8A8_MXFP8, Tag.W4A4_MXFP4})


def _curated_matches_explicit_quant(
    qmap: CheckpointQuantMap,
    requested: Tag,
    *,
    declared_preset: str,
) -> bool:
    # Composite HF method names are not ModelSlim tags. Their curated row
    # must name the preset explicitly before it can select a mixed recipe.
    method = qmap.model_quant_type.strip().upper()
    tags = {Tag.decode(rule.raw_tag) for rule in qmap.rules if rule.raw_tag.strip()}
    tags.discard(Tag.FLOAT)
    if not tags:
        return False
    match requested:
        case Tag.W8A8_DYNAMIC:
            return method == Tag.W8A8_DYNAMIC and tags == {Tag.W8A8_DYNAMIC}
        case Tag.W8A8_MXFP8 | Tag.MXFP8:
            return method == Tag.W8A8_MXFP8 and tags == {Tag.W8A8_MXFP8}
        case Tag.W4A4_MXFP4 | Tag.MXFP4:
            return method == Tag.W4A4_MXFP4 and Tag.W4A4_MXFP4 in tags and tags <= {Tag.W4A4_MXFP4, Tag.W8A8_MXFP8}
        case Tag.W4A8_DYNAMIC | Tag.W4A8:
            return (
                method in {Tag.W4A8_DYNAMIC, Tag.W4A8}
                and Tag.W4A8_DYNAMIC in tags and tags.isdisjoint(_MIXED_FLOAT_TAGS)
            )
        case Tag.W4A8_MXFP:
            return (method == Tag.W4A8_MXFP or declared_preset.upper() == Tag.W4A8_MXFP) and bool(
                tags & (_MIXED_FLOAT_TAGS | {Tag.W4A8_DYNAMIC, Tag.W4A8, Tag.MXFP8, Tag.MXFP4})
            )
    return False


def _match_curated_quant_checkpoint(
    model_name: str,
    raw_q_str: str,
    *,
    hw_family: str,
) -> Slot[CheckpointQuantMap]:
    """Match an explicit quant preset to the model's curated shipping checkpoint when exact."""
    canon_low = model_name.strip().lower()
    raw_key = raw_q_str.strip().upper()
    hw_low = hw_family.strip().lower()
    if not canon_low or raw_key not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    requested = _CURATED_MATCHABLE_QUANTS[raw_key]
    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [row for row in rows if row[0] == hw_low] + [row for row in rows if row[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        candidates: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            if key not in opts:
                continue
            alt_repo = opts[key]
            if isinstance(alt_repo, str) and alt_repo:
                candidates.append((alt_repo, ""))
        if "alternatives" in opts:
            for alt_repo in wire_array(opts["alternatives"], "curated_alternatives_invalid"):
                if isinstance(alt_repo, str) and alt_repo:
                    candidates.append((alt_repo, ""))
        for cand_repo, decl_preset in candidates:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            found = lookup_curated_checkpoint(cand_repo)
            if not found.present:
                continue
            qmap = found.value
            if qmap.source_format == CheckpointSource.NATIVE.value or not (qmap.rules or qmap.layer_exceptions):
                continue
            if qmap.cache_rule.kv_tag or qmap.cache_rule.index_tag:
                continue
            if _curated_matches_explicit_quant(qmap, requested, declared_preset=decl_preset):
                return Slot.of(qmap)
    return EMPTY_SLOT


def _apply_quant_to_model(
    model: ModelSpec, q: SolvedQuantBinding, opt: OptimizationSpec,
    *, arch_family: ArchFamilyId, stack_profile: StackProfileRule,
) -> ModelSpec:
    """Bind the same checkpoint precision for static placement and runtime execution."""
    cur = model.quant.value if model.quant.present else QuantSpec(name="bf16")
    updated_quant = cur
    explicit_float = ""
    request = QuantRequest.from_options(opt)
    if is_set(opt.quant):
        method = q.quant_method.strip().lower()
        if request.kind is QuantRequestKind.FLOAT:
            canon = request.key
            explicit_float = canon
            float_kv = canon if (not is_set(opt.kv_cache_dtype) and cur.kv_dtype == cur.native_format) else cur.kv_dtype
            updated_quant = replace(
                cur, name=canon, weight_format=canon, activation_format=canon,
                expert_weight_format=canon, native_format=canon, kv_dtype=float_kv,
                engram_table_mode=EngramStorageMode.DEVICE_BF16,
            )
        elif request.kind is QuantRequestKind.PRESET and not (
            has_checkpoint_quantization(model)
            and (
                request.selects_checkpoint(model.quantization)
                or method == model.quantization.strip().lower()
                or (model.quant.present and method == model.quant.value.name.strip().lower())
            )
        ):
            curated_match = _match_curated_quant_checkpoint(
                model.name, opt.quant, hw_family=arch_family,
            )
            if curated_match.present:
                preset = quant_spec_from_checkpoint_map(curated_match.value)
            else:
                alias_key = (
                    "mxfp8_mxfp4"
                    if (method in _SUPPORTED_HF_QUANT_METHODS and method.endswith("_fp8"))
                    else _QUANT_PRESET_ALIASES.get(method)
                )
                preset_key = alias_key if alias_key is not None else q.quant_method
                preset = exact_quant_preset(preset_key, cur)
            kv_keep = preset.kv_dtype if preset.kv_dtype != preset.native_format else cur.kv_dtype
            merged_overrides = {
                role: fields
                for role, fields in cur.category_overrides
                if role in {"ple_table", "engram_table"}
            }
            merged_overrides.update(preset.category_overrides)
            updated_quant = replace(
                EngramStorageMode(cur.engram_table_mode).bind(preset),
                kv_dtype=kv_keep,
                index_dtype=cur.index_dtype,
                index_scale_dtype=cur.index_scale_dtype,
                category_overrides=tuple(sorted(merged_overrides.items())),
            )
    # MLA and SFA split the dense kv_b_proj into W_UK_T and W_UV at
    # load time. A generic projection preset must not pack either slice.
    if (
        stack_profile.stack_id == modes.StackFramework.VLLM_ASCEND
        and any(layer.attention == modes.LayerAttention.MLA and layer.mla_variant == modes.MlaVariant.LATENT_MLA for layer in model.layer_plans)
        and "mla_absorb" not in updated_quant.exclusions
        and "mla_absorb" not in dict(updated_quant.category_overrides)
        and updated_quant.format_for("mla_absorb") != model.activation_dtype
    ):
        updated_quant = replace(updated_quant, exclusions=(*updated_quant.exclusions, "mla_absorb"))
    eff_kv = q.kv_cache_dtype
    if eff_kv and eff_kv != updated_quant.kv_dtype:
        updated_source = updated_quant.source
        if eff_kv not in {DTypeCode.MXFP8, modes.CacheFormat.MX_FP8, modes.CacheFormat.MXFP8_E4M3, modes.CacheFormat.FP8, DTypeCode.FP8_E4M3}:
            updated_source = tuple((k, v) for k, v in updated_quant.source if k != "kv_cache_tag")
        updated_quant = replace(updated_quant, kv_dtype=eff_kv, source=updated_source)
    kv_model_updated = bool(updated_quant.kv_dtype) and updated_quant.kv_dtype != model.kv_dtype
    pool_capacity = max((plan.index_kpool for plan in model.layer_plans), default=1)
    has_kpool = pool_capacity > 1
    weighted_pool = uses_weighted_pool_indexer(model)
    packed_indexer = uses_gated_ring_indexer(model) and q.indexer_kv_dtype == DTypeCode.MXFP4
    idx_dtype = q.indexer_kv_dtype if weighted_pool or packed_indexer or is_set(opt.indexer_kv_dtype) else updated_quant.index_dtype
    idx_norm = idx_dtype.strip().lower()
    idx_scale = updated_quant.index_scale_dtype
    if weighted_pool:
        idx_scale = DTypeCode.FP32 if idx_norm == DTypeCode.FP8_E4M3 else DTypeCode.FP16
    if packed_indexer:
        idx_scale = "fp8_e8m0"
    if is_set(opt.indexer_kv_dtype) and idx_norm in {modes.CacheFormat.FP8, DTypeCode.FP8_E4M3} and (
        updated_quant.index_dtype.strip().lower() not in {modes.CacheFormat.FP8, DTypeCode.FP8_E4M3}
        or not idx_scale or idx_scale == modes.ScaleFormat.NONE
    ):
        idx_scale = "fp32"
    if has_kpool:
        if idx_norm in {modes.CacheFormat.FP8, DTypeCode.FP8_E4M3}:
            idx_scale = "fp32"
        elif idx_norm == DTypeCode.INT8:
            idx_scale = "fp16"
        elif idx_norm == DTypeCode.BF16:
            idx_scale = "none"
    elif is_set(opt.indexer_kv_dtype) and idx_norm == DTypeCode.INT8 and (not idx_scale or idx_scale == modes.ScaleFormat.NONE):
        idx_scale = "fp16"
    if idx_dtype != updated_quant.index_dtype or idx_scale != updated_quant.index_scale_dtype:
        updated_quant = replace(updated_quant, index_dtype=idx_dtype, index_scale_dtype=idx_scale)
    cache_policy = model.cache_policy
    if packed_indexer:
        packed = CacheRegionFormatSpec(
            region_key="index_k", dtype="uint8", packed_elements=2, group_size=32, scale_dtype="uint8",
        )
        declared = cache_policy.region_spec("index_k")
        if declared.present and declared.value != packed:
            raise ModelingError("packed_index_cache_conflicts_with_declared_representation")
        cache_policy = cache_policy.with_region(packed)
    track = resolve_or(opt.feature_track, stack_profile.default_feature_track)
    if has_kpool and stack_profile.allows_optional_fusions and track != modes.FeatureTrack.EAGER.value:
        if not cache_policy.native_keypool_caller.present:
            cache_policy = replace(
                cache_policy,
                native_keypool_caller=Slot.of(NativeKeypoolCallerSpec(tail_capacity=pool_capacity, enabled=True)),
            )
        native_fmt = updated_quant.native_format or model.activation_dtype
        explicit = dict(updated_quant.category_overrides)
        additions = tuple(
            (cat, (("activation_format", native_fmt), ("weight_format", native_fmt)))
            for cat in _POOL_PROJECTION_CATEGORIES
            if not any(".".join(cat.split(".")[: idx + 1]) in explicit for idx in range(len(cat.split("."))))
        )
        if additions:
            updated_quant = replace(
                updated_quant,
                category_overrides=tuple(sorted((*updated_quant.category_overrides, *additions))),
            )
    if model.engram.present and model.engram.value.storage_mode != updated_quant.engram_table_mode:
        model = replace(model, engram=Slot.of(replace(
            model.engram.value, storage_mode=EngramStorageMode(updated_quant.engram_table_mode),
        )))
    if request.kind is QuantRequestKind.PRESET:
        # A second resolution pass reads the bound model without the original CLI.
        # Publish the applied recipe and its dense weight dtype as one declaration.
        model = replace(model, quantization=q.quant_method, weight_dtype=updated_quant.weight_format)
    policy_changed = cache_policy != model.cache_policy
    if explicit_float:
        return replace(
            model,
            quantization=explicit_float,
            weight_dtype=explicit_float,
            activation_dtype=explicit_float,
            compute_dtype=explicit_float,
            quant=Slot.of(updated_quant),
            kv_dtype=updated_quant.kv_dtype,
            cache_policy=cache_policy,
        )
    if model.quant.present and updated_quant == cur and not kv_model_updated and not policy_changed:
        return model
    if kv_model_updated:
        return replace(model, quant=Slot.of(updated_quant), kv_dtype=updated_quant.kv_dtype, cache_policy=cache_policy)
    return replace(model, quant=Slot.of(updated_quant), cache_policy=cache_policy)


def _attach_companion_draft(model: ModelSpec, sp: SolvedSpeculationGeometry) -> ModelSpec:
    method = "eagle3" if sp.method == modes.Speculator.EAGLE.value else sp.method
    if method in {modes.Speculator.NONE, modes.Speculator.NGRAM, modes.Speculator.DRAFT_MODEL} or sp.proposal_tokens <= 0:
        return model
    target_kind = "dflash" if method == modes.Speculator.DFLASH2.value else method
    if target_kind not in {modes.Speculator.EAGLE3, modes.Speculator.DFLASH, modes.Speculator.DSPARK}:
        return model
    explicit = sp.draft_model.strip().lower()
    if explicit:
        if explicit in COMPANION_DRAFTS:
            draft_spec = COMPANION_DRAFTS[explicit].bind(model, sp.draft_model)
            aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
            new_aux = replace(aux, dspark=Slot.of(draft_spec)) if method in _BLOCK_DRAFT_METHODS else replace(aux, mtp=Slot.of(draft_spec))
            return replace(model, auxiliary=Slot.of(new_aux))
        if explicit in MLA_COMPANION_PROFILES:
            bound_slot = kimi_dspark_for_checkpoint(model, sp.draft_model)
            if not bound_slot.present or method != modes.Speculator.DSPARK.value:
                raise ModelingError(f"incompatible_mla_companion:{model.name}:{method}:{explicit}")
            # The checkpoint loader has already applied its declared head
            # widths and tap IDs. Declare the new auxiliary blocks once,
            # before deriving weights, state obligations or proposal steps.
            aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
            selected = replace(model, auxiliary=Slot.of(replace(aux, dspark=bound_slot)))
            return declare_native_auxiliary_plans(selected)
    if declared_draft_for_method(model, method).present:
        return model
    if model.auxiliary.present:
        existing = model.auxiliary.value.dspark if method in _BLOCK_DRAFT_METHODS else model.auxiliary.value.mtp
        if existing.present and existing.value.is_synthetic:
            return model
    chosen: tuple[str, CompanionDraft] | None = None
    norm_name = model.name.strip().lower().replace("_", "-")
    repo_matches = [
        repo for repo, comp in COMPANION_DRAFTS.items()
        if comp.kind == target_kind and comp.hidden_size == model.hidden_size
    ]
    if repo_matches:
        def _match_rank(repo: str) -> tuple[int, str]:
            return (0 if norm_name in repo.replace("_", "-") else 1, repo)

        repo_matches.sort(key=_match_rank)
        chosen = (repo_matches[0], COMPANION_DRAFTS[repo_matches[0]])
    elif (geo_match := _EXTRA_COMPANION_BY_GEOMETRY.get((target_kind, model.hidden_size))) is not None:
        chosen = geo_match
    if chosen is None:
        return model
    repo_key, comp = chosen
    draft_spec = comp.bind(model, sp.draft_model or repo_key)
    aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
    new_aux = replace(aux, dspark=Slot.of(draft_spec)) if method in _BLOCK_DRAFT_METHODS else replace(aux, mtp=Slot.of(draft_spec))
    return replace(model, auxiliary=Slot.of(new_aux))


def _require_declared_dtype(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ModelingError(f"missing_declared_{field}")
    return cleaned


def _build_port_abis_for_model(
    model: ModelSpec,
    quant_tag: str,
    dep_role: str,
) -> tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...]:
    qspec = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    native = _require_declared_dtype(qspec.native_format or model.activation_dtype, "native_dtype")
    raw_tag = quant_tag.strip() or qspec.name.strip()
    float_abi = TensorPrecisionABI("dense", native, native, native, native)
    if raw_tag.lower() in _UNQUANT_TOKENS or (qspec.weight_format in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32} and qspec.expert_weight_format in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}):
        dense_abi = float_abi
        routed_abi = float_abi
    else:
        norm_tag = raw_tag.lower().replace("-", "_")
        upper_tag = raw_tag.upper().replace("-", "_")
        alias_pair = (
            ("FP8_DYNAMIC", "W4A8_MXFP")
            if (norm_tag in _SUPPORTED_HF_QUANT_METHODS and norm_tag.endswith("_fp8"))
            else _CHECKPOINT_QUANT_TAG_ALIASES.get(upper_tag)
        )
        if alias_pair is None and "+" in upper_tag:
            lhs, rhs = upper_tag.split("+", 1)
            alias_pair = (lhs, rhs)
        dense_tag = alias_pair[0] if alias_pair is not None else resolve_synthetic_preset_tag(raw_tag, is_routed_expert=False)
        routed_tag = alias_pair[1] if alias_pair is not None else resolve_synthetic_preset_tag(raw_tag, is_routed_expert=True)
        dense_abi = resolve_checkpoint_tensor_abi(dense_tag, native, role=dep_role, is_routed_expert=Slot.of(False))
        routed_abi = resolve_checkpoint_tensor_abi(routed_tag, native, role=dep_role, is_routed_expert=Slot.of(True))

    def _for_cat(cat: str, default_abi: TensorPrecisionABI) -> TensorPrecisionABI:
        if qspec.format_for(cat).strip().lower() in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}:
            return float_abi
        return default_abi

    entries: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
    seen_coords: set[tuple[str, int, str]] = set()

    def _add_entry(coord: tuple[str, int, str], abi: TensorPrecisionABI) -> None:
        if coord not in seen_coords:
            seen_coords.add(coord)
            entries.append((coord, abi))

    for layer in model.layer_plans:
        lid = layer.native_layer_id if layer.native_layer_id >= 0 else layer.index
        if layer.attention == modes.LayerAttention.GDN:
            for proj in ("in_proj_qkv", "in_proj_qkvz", "in_proj_z", "in_proj_ba", "out_proj"):
                _add_entry(("target", lid, f"linear_attn.{proj}"), dense_abi)
        elif layer.attention == modes.LayerAttention.MLA:
            mla_cats = (
                ("q_a_proj", "mla.q_a"),
                ("q_b_proj", "mla.q_b"),
                ("kv_a_proj_with_mqa", "mla.kv_a"),
                ("kv_b_proj", "mla_absorb"),
                ("o_proj", "mla.o"),
            )
            layer_ids = (lid, layer.index) if layer.index != lid else (lid,)
            for proj, cat in mla_cats:
                proj_abi = _for_cat(cat, dense_abi)
                _add_entry(("target", lid, f"self_attn.{proj}"), proj_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, f"mla.{proj}"), proj_abi)
            if layer.mla_output_gate:
                gate_abi = _for_cat("mla.g", dense_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, "mla.g_proj"), gate_abi)
            if layer.indexer:
                wk_abi = _for_cat("indexer.wk", dense_abi)
                wp_abi = _for_cat("indexer.weights", dense_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, "indexer.wk"), wk_abi)
                    _add_entry(("target", target_lid, "indexer.weights_proj"), wp_abi)
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _add_entry(("target", lid, f"self_attn.{proj}"), dense_abi)
        if layer.num_experts > 0:
            _add_entry(("target", lid, "mlp.experts.gate_up_proj"), routed_abi)
            _add_entry(("target", lid, "mlp.experts.down_proj"), routed_abi)
            if layer.num_shared_experts > 0:
                _add_entry(("target", lid, "mlp.shared_experts.gate_up_proj"), _for_cat("shared_expert.gate_up", dense_abi))
                _add_entry(("target", lid, "mlp.shared_experts.down_proj"), _for_cat("shared_expert.down", dense_abi))
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                _add_entry(("target", lid, f"mlp.{proj}"), dense_abi)
    return tuple(entries)


def scenario_checkpoint(model: ModelSpec, q: SolvedQuantBinding, *, has_indexer: bool) -> CheckpointQuantMap:
    model_quant = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    is_unquant = not q.quant_method or q.quant_method in {DTypeCode.BF16, DTypeCode.FP16, modes.Loader.NONE}
    origin: CheckpointOrigin = "unquantized_native" if is_unquant else "explicit_synthetic_preset"
    checkpoint_tag = q.quant_method if q.quant_method else model.weight_dtype
    provenance = CheckpointProvenance(
        checkpoint_id=f"{model.name}:{checkpoint_tag}",
        source_format="unquantized_native" if is_unquant else "explicit_synthetic_preset",
        origin=origin,
    )
    idx_scale = "" if model_quant.index_scale_dtype == modes.ScaleFormat.NONE else model_quant.index_scale_dtype
    cache_rule = CacheQuantRule(
        kv_tag=q.kv_cache_dtype, index_tag=q.indexer_kv_dtype if has_indexer else "",
        index_scale_dtype=idx_scale if has_indexer else "",
        provenance="native" if q.kv_cache_dtype == model_quant.kv_dtype else "cli_override",
    )
    return CheckpointQuantMap(
        provenance=provenance, native_float_dtype=model_quant.native_format or model.activation_dtype,
        model_quant_type=q.quant_method, cache_rule=cache_rule,
    )


def _build_cache_state_abis(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    parallel: SchemaParallelSpec,
    *,
    role: str,
    phase: str,
    kv_block_size: int,
    index_kernel_block_size: int = 0,
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT,
    kda_parallel_axis: Literal["tp", "tp_x_pcp"] = "tp_x_pcp",
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    if model.domain == modes.ModelDomain.DIFFUSION.value or not model.layer_plans:
        return (), (), ()
    rule = checkpoint.cache_rule
    native_float = checkpoint.native_float_dtype or model.activation_dtype
    kv_low = rule.kv_tag.strip().lower()
    if kv_low in {modes.CacheFormat.TURBOQUANT_4BIT_NC, DTypeCode.INT4}:
        return (), (), ()
    kv_alias = _KV_CACHE_TAG_ALIASES.get(kv_low)
    norm_kv = kv_alias if kv_alias is not None else rule.kv_tag
    layer_scoped_kv = list(rule.layer_scoped_kv)
    if norm_kv.strip().lower() in {DTypeCode.INT8, modes.CacheFormat.C8, modes.CacheFormat.KV_C8}:
        existing_lids = {lid for lid, _ in layer_scoped_kv}
        for plan in model.layer_plans:
            if plan.attention == modes.LayerAttention.MLA:
                lid = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
                if lid not in existing_lids:
                    layer_scoped_kv.append((lid, "INT8_DYNAMIC"))
    idx_low = rule.index_tag.strip().lower()
    idx_alias = _KV_CACHE_TAG_ALIASES.get(idx_low)
    norm_idx = idx_alias if idx_alias is not None else rule.index_tag
    # The catalog owns custom region packing. Use the schema only for
    # ownership and placement, as in resolve_layer_cache_abis.
    packed_index = idx_low == DTypeCode.MXFP4 and model.cache_policy.region_spec("index_k").present
    if packed_index:
        norm_idx = "FLOAT"
    if norm_kv.strip().upper() in {Tag.MXFP8, Tag.MXFP8_DYNAMIC, Tag.W8A8_MXFP8}:
        for plan in model.layer_plans:
            if plan.attention not in {modes.LayerAttention.MLA, *_LINEAR_CACHE_ATTN_KINDS} and plan.cache_kind != modes.CacheKind.NONE:
                kd = plan.head_dim or model.head_dim
                vd = plan.v_head_dim or kd
                if kv_block_size % 64 != 0 or kd % 64 != 0 or vd % 32 != 0:
                    return (), (), ()
    delegated_rule = replace(
        rule, kv_tag=norm_kv, index_tag=norm_idx, layer_scoped_kv=tuple(layer_scoped_kv),
    )
    idx_kb_slot = (
        Slot.of(index_kernel_block_size)
        if (index_kernel_block_size > 0 and kv_block_size >= index_kernel_block_size and kv_block_size % index_kernel_block_size == 0)
        else EMPTY_SLOT
    )
    raw_kv, raw_idx, raw_rec = resolve_checkpoint_cache_abis(
        tuple(model.layer_plans), replace(checkpoint, cache_rule=delegated_rule), parallel, native_float,
        role=role, phase=phase, kv_block_size=kv_block_size, index_kernel_block_size=idx_kb_slot,
        kda_parallel_axis=kda_parallel_axis, pp_layer_partition=pp_layer_partition,
    )
    plan_by_native = {
        (plan.native_layer_id if plan.native_layer_id >= 0 else plan.index): plan
        for plan in model.layer_plans
    }
    def paired_mla_abi(abi: CacheStateABI) -> CacheStateABI:
        if abi.component_role != modes.CacheComponent.MLA_LATENT.value or model.cache_policy.cache_allocator != modes.CacheAllocator.PAIRED_SFA.value:
            return abi
        # SFA stores per-token scales after the rotary suffix in the *same*
        # byte row. The generic checkpoint schema describes the components
        # but not the offsets. Reuse the resolved layer's storage declaration.
        planes = abi.planes
        if any(p.plane_kind == modes.CachePlane.SCALE.value and p.allocation_frequency == modes.CacheAllocation.TOKEN.value for p in planes):
            owner = plan_by_native[abi.native_layer]
            packed, = (item for item in resolve_layer_cache_abis(
                model, owner, parallel, scope=abi.scope, phase=phase, deployment_role=role,
            ) if item.component_role == modes.CacheComponent.MLA_LATENT.value)
            payload, = (p for p in packed.planes if p.plane_kind == modes.CachePlane.PAYLOAD.value)
            if (payload.layout != modes.CachePlaneLayout.PACKED_ROW.value
                    or packed.total_plane_bytes(include_padding=False) != abi.total_plane_bytes(include_padding=False)):
                raise ModelingError(f"paired_sfa_cache_row_mismatch:{abi.producer_key}")
            planes = packed.planes
        return replace(abi, planes=planes, kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE)

    kv_abis = tuple(paired_mla_abi(abi) for abi in raw_kv)
    idx_abis: list[CacheStateABI] = []
    for abi in raw_idx:
        if packed_index:
            owner = plan_by_native[abi.native_layer]
            index, = (item for item in resolve_layer_cache_abis(
                model, owner, parallel, scope=abi.scope, phase=phase, deployment_role=role,
            ) if item.component_role == modes.CacheComponent.INDEX_K.value)
            abi = replace(abi, planes=index.planes)
        pool = max(1, abi.pooling_ratio)
        if pool > 1:
            matched_plan = plan_by_native.get(abi.native_layer)
            idx_dim = int((matched_plan.index_dim if matched_plan is not None else 0) or abi.planes[0].logical_shape[-1])
            planes = [replace(p, allocation_frequency="token_group") for p in abi.planes]
            if matched_plan is not None and matched_plan.attention == modes.LayerAttention.GQA:
                tail_slots = 2 * pool
                tail_bytes = tail_slots * idx_dim * int(dtype_bytes(native_float))
                tail_plane = CachePlaneABI(
                    plane_id="index_tail", plane_kind="suffix",
                    logical_axes=("tail_slot", "index_dim"),
                    logical_shape=(tail_slots, idx_dim), physical_shape=(tail_slots, idx_dim),
                    dtype=parse_dtype_code(native_float), layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=tail_bytes,
                )
            else:
                caller = model.cache_policy.native_keypool_caller
                raw_cap = caller.value.tail_capacity if (caller.present and caller.value.tail_capacity > 0) else pool
                tail_slots = max(1, int(raw_cap))
                tail_bytes = tail_slots * 2 * idx_dim * _FP32_SCALE_BYTES
                tail_plane = CachePlaneABI(
                    plane_id="index_tail", plane_kind="suffix",
                    logical_axes=("tail_slot", "vector", "index_dim"),
                    logical_shape=(tail_slots, 2, idx_dim), physical_shape=(tail_slots, 2, idx_dim),
                    dtype=DTypeCode.FP32, layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=tail_bytes,
                )
            planes.append(tail_plane)
            idx_abis.append(replace(abi, planes=tuple(planes), tail_slots=tail_slots))
        else:
            idx_abis.append(abi)
    return kv_abis, tuple(idx_abis), raw_rec


def _build_prepared_weights(
    model: ModelSpec,
    parallel: SchemaParallelSpec,
) -> tuple[PreparedWeightSpec, ...]:
    kda_plans = [
        plan for plan in model.layer_plans
        if plan.attention == modes.LayerAttention.KDA and plan.gate_rank <= 0 and plan.packed_input_projection
    ]
    if not kda_plans:
        return ()
    kda_layers = tuple(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index for plan in kda_plans)
    lin_heads = int(kda_plans[0].linear_heads or model.num_heads)
    lin_dim = int(kda_plans[0].linear_head_dim or model.head_dim)
    local_proj = max(1, (lin_heads * lin_dim) // max(1, parallel.tp))
    return (
        PreparedWeightSpec(
            "kda.prepared_f_matmul",
            ("f_a_proj.weight", "f_b_proj.weight"),
            "matmul_f_b_f_a_bf16",
            "target",
            kda_layers,
            (local_proj, int(model.hidden_size)),
            "bf16",
            "ND",
            retains_source_tensors=True,
            lifetime="persistent",
        ),
    )


def resolve_checkpoint_model(
    model: ModelSpec, q: SolvedQuantBinding, opt: OptimizationSpec,
    *, arch_family: ArchFamilyId, stack_profile: StackProfileRule, speculation: SolvedSpeculationGeometry,
) -> ModelSpec:
    """Bind the base and draft weights to the same normalized precision before ABI resolution."""
    bound = _apply_quant_to_model(model, q, opt, arch_family=arch_family, stack_profile=stack_profile)
    return normalize_model(_attach_companion_draft(bound, speculation))


def case_checkpoint(model: ModelSpec) -> CheckpointQuantMap:
    """Decode only the typed checkpoint facts of a standalone input model."""
    qspec = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    quant_tag = _require_declared_dtype(qspec.name.strip() or model.weight_dtype.strip(), "quant_tag")
    is_unquant = quant_tag.lower() in _UNQUANT_TOKENS
    origin: CheckpointOrigin = "unquantized_native" if is_unquant else "explicit_synthetic_preset"
    has_indexer = any(lp.index_topk > 0 for lp in model.layer_plans)
    kv_tag = _require_declared_dtype(qspec.kv_dtype or model.kv_dtype, "kv_dtype")
    native_dtype = _require_declared_dtype(qspec.native_format or model.activation_dtype, "native_dtype")
    idx_scale = "" if qspec.index_scale_dtype == modes.ScaleFormat.NONE else qspec.index_scale_dtype
    checkpoint = CheckpointQuantMap(
        provenance=CheckpointProvenance(
            checkpoint_id=f"{model.name}:{quant_tag}",
            source_format="unquantized_native" if is_unquant else "explicit_synthetic_preset",
            origin=origin,
        ),
        native_float_dtype=native_dtype, model_quant_type=quant_tag,
        cache_rule=CacheQuantRule(
            kv_tag=kv_tag, index_tag=(qspec.index_dtype or kv_tag) if has_indexer else "",
            index_scale_dtype=idx_scale if has_indexer else "", provenance="native",
        ),
    )
    return checkpoint


def resolve_quant_plan(
    model: ModelSpec, checkpoint: CheckpointQuantMap, runtime: Software, *,
    stack_id: str, role: str, phase: str, index_kernel_block_size: int,
) -> RuntimeQuantPlan:
    """Lower declared cache and weight layouts without reaching into step state."""
    axis: Literal["tp", "tp_x_pcp"] = "tp" if runtime.sharding_overrides.kda_parallel_axis == modes.KdaAxis.TP.value else "tp_x_pcp"
    kv, index, recurrent = _build_cache_state_abis(
        model, checkpoint, runtime.parallel, role=role, phase=phase,
        kv_block_size=runtime.kv_block_size, index_kernel_block_size=index_kernel_block_size,
        pp_layer_partition=runtime.pp_layer_partition, kda_parallel_axis=axis,
    )
    return RuntimeQuantPlan(
        checkpoint_digest=checkpoint.digest(), stack_id=stack_id, provenance=checkpoint.provenance.origin,
        port_abis=_build_port_abis_for_model(model, checkpoint.model_quant_type, role),
        kv_cache_abi=kv, index_cache_abi=index, recurrent_state_abi=recurrent,
        prepared_weights=_build_prepared_weights(model, runtime.parallel),
    )
