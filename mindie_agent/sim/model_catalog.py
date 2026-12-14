# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog loader for the nine se-tools models, measured A5 served checkpoints
and extended architecture presets.

[Role]
  Load the checked-in actual configs and expose independent identities for all
  nine se-tools models plus extended architecture presets (LongCat-Flash-Lite,
  MiniMax-M3, Bailing-V3, Qwen3.5-MoE, HunyuanVideo-DiT).  Validate hybrid
  recurrent (GDN/KDA), cross-layer KV owner sharing, Latent MoE projection
  width, and DiT 3D visual token expansion invariants.

[Invariants]
  * Constants come from config JSON or explicit caller inputs; no model-name
    latency constants and no source-SHA admission gate.
  * ``model.layers`` equals the body-layer count; optional draft/MTP never
    becomes a body layer and never runs on a plain forward.
  * Recurrent/conv state (GDN/KDA/Mamba) is an O(1)-in-seq_len per-sequence
    endpoint; cross-layer KV allocation counts only ``kv_owner_layers``.
  * Missing or invalid dimensions raise ``ModelingError``; zero placeholders are
    not returned for weights.

[Timeouts & Locks]
  Reads local JSON files only; no network, NPU, subprocess or locks.

[Side-Effect Policy]
  No filesystem writes.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeGuard, TypeVar, Unpack

from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.fleet import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
)
from mindie_agent.sim.catalog.fleet import (
    CORE_CATALOG_ENTRIES as CATALOG,
)
from mindie_agent.sim.catalog.fleet import (
    CORE_MODEL_ALIASES as MODEL_ALIASES,
)
from mindie_agent.sim.catalog.loading import (
    CONFIG_DIR,
    load_model,
    normalize_model,
)
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.catalog.specs import build_model_spec as _build_model_spec
from mindie_agent.sim.catalog.weights import (
    _default_slot_plans,
    body_parameter_count,
    body_weight_bytes,
    stage_weight_bytes,
    stage_weight_terms,
    weight_breakdown,
)
from mindie_agent.sim.catalog.weights import (
    sharded_weight_bytes as _sharded,
)
from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object, project_json
from mindie_agent.sim.schema.model import LayerPlan as LayerPlan
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    DraftSpec,
    LayerExpertQuantOverrideEntry,
    LayerSequence,
    ModelLayerQuantOverrideEntry,
    ModelLoweringHints,
    QuantSpec,
    layer_overrides_from_mapping,
)
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue
    from mindie_agent.sim.schema.model_types import (
        AuxiliarySpec,
        EngramSpec,
        ExpertOverrides,
        OverrideFields,
    )

    _LayerQuantValue: TypeAlias = (
        JsonNull | bool | int | float | str | QuantSpec
        | Mapping[str, "_LayerQuantValue"] | Sequence["_LayerQuantValue"]
    )

_RECURRENT_KINDS = {"gdn", "kda", "mamba"}
_TOKEN_KV_KINDS = {"gqa", "mla", "gqa_sparse_indexer"}
_DIT_ACTIVE_CACHE_METHODS = {"teacache", "fbcache", "taylorseer"}
_DIT_ACTIVE_SPARSE_METHODS = {"topk", "svg"}

CATALOG_MODEL_KEYS = tuple({key: None for key in (*CATALOG, *CHECKPOINT_MODELS)})
BUILTIN_MODEL_KEYS = tuple({key: None for key in (*CATALOG_MODEL_KEYS, *ARCHITECTURE_PRESET_CATALOG)})


def build_model_spec(key: str, config: dict[str, JsonValue]) -> ModelSpec:
    return _build_model_spec(key, config)


_T = TypeVar("_T")


class _CacheOnce(Protocol):
    def __call__(self, load: Callable[[], _T], /) -> Callable[[], _T]: ...


_cache_once: _CacheOnce = lru_cache(maxsize=1)


@_cache_once
def qwen3_standalone_draft() -> DraftSpec:
    """Qwen/Qwen3-0.6B, the standalone Qwen3 draft documented by vLLM-Ascend."""
    repo = "Qwen/Qwen3-0.6B"
    max_context = 40960
    draft = _build_model_spec(repo, {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "num_hidden_layers": 28,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": max_context,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "hidden_act": "silu",
        "use_qk_norm": True,
    })
    plans = tuple(replace(plan, scope="draft", native_layer_id=plan.index) for plan in draft.layer_plans)
    return DraftSpec(
        kind="draft_model", layers=draft.layers, hidden_size=draft.hidden_size,
        intermediate_size=draft.intermediate_size, num_heads=draft.num_heads,
        num_kv_heads=draft.num_kv_heads, head_dim=draft.head_dim,
        q_width=draft.num_heads * draft.head_dim, kv_width=draft.num_kv_heads * draft.head_dim,
        kv_cache_elements=plans[0].kv_cache_elements,
        activation_dtype=draft.activation_dtype, qk_norm=True, vocab_size=draft.vocab_size,
        max_position_embeddings=max_context,
        independent_context=True, base_logits=True, input_count=0,
        embedding_owned=True, embedding_count=1, output_head_owned=True,
        layer_plans=plans, source=(("checkpoint_repo", repo),),
    )


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        key = str(value)
        result[key] = result.get(key, 0) + 1
    return result


def _prune_expert_overrides(
    overrides: ExpertOverrides,
    num_experts: int,
) -> ExpertOverrides:
    kept = []
    for indices, fields in overrides:
        filtered = tuple(int(idx) for idx in indices if 0 <= int(idx) < num_experts)
        if filtered:
            kept.append((filtered, fields))
    return tuple(kept)


def _expert_index(value: FrozenJsonValue | _LayerQuantValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"invalid expert index of type {type(value).__name__}")


def _prune_override_fields(fields: OverrideFields, num_experts: int) -> OverrideFields:
    mapping = dict(fields)
    if "expert_quant_overrides" not in mapping and "expert_quant_count" not in mapping:
        return fields
    raw = mapping.get("expert_quant_overrides") or ()
    if not isinstance(raw, tuple):
        raise TypeError("frozen expert overrides must be a tuple")
    pruned: list[FrozenJsonValue] = []
    for entry in raw:
        if not isinstance(entry, tuple):
            raise TypeError("frozen expert override entry must be a tuple")
        indices, entry_fields = entry
        if not isinstance(indices, tuple):
            raise TypeError("frozen expert indices must be a tuple")
        kept = tuple(index for value in indices if 0 <= (index := _expert_index(value)) < num_experts)
        if kept:
            pruned.append((kept, entry_fields))
    if pruned:
        mapping["expert_quant_overrides"] = tuple(pruned)
        mapping["expert_quant_count"] = int(num_experts)
    else:
        mapping.pop("expert_quant_overrides", None)
        mapping.pop("expert_quant_count", None)
    return tuple(sorted(mapping.items()))


def _is_quant_array(value: _LayerQuantValue) -> TypeGuard[Sequence[_LayerQuantValue]]:
    return isinstance(value, (list, tuple))


def _prune_raw_expert_indices(raw: _LayerQuantValue, num_experts: int) -> tuple[int, ...]:
    if not isinstance(raw, (Mapping, str)) and not _is_quant_array(raw):
        raise TypeError("expert indices must be iterable")
    return tuple(index for value in raw if 0 <= (index := _expert_index(value)) < num_experts)


def _prune_raw_expert_overrides(raw: _LayerQuantValue, num_experts: int) -> _LayerQuantValue:
    if isinstance(raw, Mapping):
        return {key: value for key, value in raw.items() if 0 <= int(key) < num_experts}
    if not isinstance(raw, str) and not _is_quant_array(raw):
        raise TypeError("expert overrides must be iterable")
    kept: list[_LayerQuantValue] = []
    for item in raw:
        if isinstance(item, Mapping):
            ids = list(_prune_raw_expert_indices(item.get("expert_indices") or (), num_experts))
            if ids:
                kept.append({**item, "expert_indices": ids})
        elif _is_quant_array(item) and len(item) == 2:
            pair_ids = _prune_raw_expert_indices(item[0], num_experts)
            if pair_ids:
                kept.append((pair_ids, item[1]))
    return kept


def _prune_layer_quant_value(value: _LayerQuantValue, num_experts: int) -> _LayerQuantValue:
    if isinstance(value, QuantSpec):
        return _prune_quant_experts(value, num_experts)
    if isinstance(value, Mapping):
        updated = {key: _prune_layer_quant_value(item, num_experts) for key, item in value.items()}
        if "expert_quant_overrides" in updated or "expert_quant_count" in updated:
            pruned = _prune_raw_expert_overrides(updated.get("expert_quant_overrides") or (), num_experts)
            if pruned:
                updated["expert_quant_overrides"] = pruned
                updated["expert_quant_count"] = int(num_experts)
            else:
                updated.pop("expert_quant_overrides", None)
                updated.pop("expert_quant_count", None)
        return updated
    match value:
        case tuple():
            return tuple(_prune_layer_quant_value(item, num_experts) for item in value)
        case list():
            return [_prune_layer_quant_value(item, num_experts) for item in value]
    return value


def _prune_typed_expert_overrides(
    entries: tuple[LayerExpertQuantOverrideEntry, ...], num_experts: int,
) -> tuple[LayerExpertQuantOverrideEntry, ...]:
    kept: list[LayerExpertQuantOverrideEntry] = []
    for entry in entries:
        ids = tuple(idx for idx in entry.expert_indices if 0 <= idx < num_experts)
        if ids:
            kept.append(replace(entry, expert_indices=ids))
    return tuple(kept)


def _prune_typed_layer_quant_entries(
    entries: tuple[ModelLayerQuantOverrideEntry, ...], num_experts: int,
) -> tuple[ModelLayerQuantOverrideEntry, ...]:
    if not entries:
        return entries
    updated: list[ModelLayerQuantOverrideEntry] = []
    for entry in entries:
        pruned_exp = _prune_typed_expert_overrides(entry.expert_quant_overrides, num_experts)
        pruned_cats = tuple(
            replace(
                cat,
                expert_quant_overrides=(cat_exp := _prune_typed_expert_overrides(cat.expert_quant_overrides, num_experts)),
                expert_quant_count=int(num_experts) if cat_exp else 0,
            )
            for cat in entry.category_overrides
        )
        updated.append(replace(
            entry,
            expert_quant_overrides=pruned_exp,
            expert_quant_count=int(num_experts) if pruned_exp else 0,
            category_overrides=pruned_cats,
        ))
    return tuple(updated)


def _prune_lowering_hints_layer_quant(hints: ModelLoweringHints, num_experts: int) -> ModelLoweringHints:
    if not hints.layer_quant_overrides and not hints.native_layer_quant_overrides:
        return hints
    return replace(
        hints,
        layer_quant_overrides=_prune_typed_layer_quant_entries(hints.layer_quant_overrides, num_experts),
        native_layer_quant_overrides=_prune_typed_layer_quant_entries(hints.native_layer_quant_overrides, num_experts),
    )


def _prune_quant_experts(quant: QuantSpec, num_experts: int) -> QuantSpec:
    """Drop per-expert quant overrides targeting removed experts ``>= num_experts``."""
    from dataclasses import replace

    pruned_top = _prune_expert_overrides(quant.expert_quant_overrides, num_experts)
    top_count = int(num_experts) if pruned_top else 0
    cat_ov = tuple(
        (cat, _prune_override_fields(fields, num_experts))
        for cat, fields in quant.category_overrides
    )
    layer_ov = (
        layer_overrides_from_mapping(normalize_json_object(
            _prune_layer_quant_value(quant.layer_quant_overrides_dict(), num_experts),
        ))
        if quant.layer_quant_overrides
        else ()
    )
    return replace(
        quant,
        expert_quant_overrides=pruned_top,
        expert_quant_count=top_count,
        category_overrides=cat_ov,
        layer_quant_overrides=layer_ov,
    )


def _prune_moe_plan(
    plan: LayerPlan, e: int, k: int, *, moe_intermediate_size: int | None = None,
) -> LayerPlan:
    from dataclasses import replace

    if plan.ffn != "moe" or plan.num_experts <= 0:
        return plan
    rg, rgt = plan.router_groups, plan.router_group_topk
    if rg > 0:
        if e < rg:
            rg, rgt = e, (min(rgt, e) if rgt > 0 else 1)
        if e % rg != 0 or not 1 <= rgt <= rg or (e // rg) * rgt < k:
            rg, rgt = 0, 0
    m_inter = plan.moe_intermediate_size if moe_intermediate_size is None else moe_intermediate_size
    return replace(
        plan, num_experts=e, top_k=k, moe_intermediate_size=m_inter,
        router_groups=rg, router_group_topk=rgt,
    )


class _DraftUpdates(TypedDict, total=False):
    target_layer_ids: tuple[int, ...]
    num_experts: int
    top_k: int
    expert_intermediate_size: int
    layer_plans: LayerSequence[LayerPlan]


def _prune_draft_spec(
    draft_slot: Slot[DraftSpec], *, e: int | None, k: int | None,
    moe_intermediate_size: int | None = None,
    body_layers: int | None = None,
) -> Slot[DraftSpec]:
    from dataclasses import replace

    if not draft_slot.present:
        return EMPTY_SLOT
    draft = draft_slot.value
    updates: _DraftUpdates = {}
    if body_layers is not None:
        t_len = len(draft.target_layer_ids)
        if t_len:
            t_ids = (
                tuple(i for i in draft.target_layer_ids if i < body_layers)
                if max(draft.target_layer_ids) < body_layers
                else tuple(range(max(0, body_layers - t_len), body_layers))
            )
            updates["target_layer_ids"] = t_ids
    if e is not None and k is not None:
        if draft.num_experts > 0:
            updates["num_experts"] = e
            updates["top_k"] = k
            if moe_intermediate_size is not None:
                updates["expert_intermediate_size"] = moe_intermediate_size
        if draft.layer_plans:
            updates["layer_plans"] = LayerSequence.from_layers(
                _prune_moe_plan(p, e, k, moe_intermediate_size=moe_intermediate_size)
                for p in draft.layer_plans
            )
    return Slot.of(replace(draft, **updates)) if updates else draft_slot


def _refresh_catalog_facts(
    spec: ModelSpec, *, source_plans: Sequence[LayerPlan] | None = None,
) -> ModelSpec:
    """Recompute all geometry-dependent ``catalog_facts`` from the final ``ModelSpec``."""
    from mindie_agent.sim.catalog.model_facts import _model_weight_totals, with_catalog_facts
    from mindie_agent.sim.catalog.weights import (
        cache_row_bytes_by_layer,
        external_shared_weight_bytes,
        external_shared_weight_terms,
    )

    plans = spec.layer_plans
    full_plans = tuple(source_plans) if source_plans else plans
    params, weights, draft_p, draft_w = _model_weight_totals(spec)
    row_bytes = cache_row_bytes_by_layer(spec)
    facts = dict(spec.catalog_facts)
    if "full_model_compress_ratios" not in facts:
        facts["full_model_compress_ratios"] = (
            facts["compress_ratios"]
            if "compress_ratios" in facts
            else [int(p.compress_ratio) for p in full_plans]
        )
    if "full_model_attention_types" not in facts:
        facts["full_model_attention_types"] = (
            facts["attention_types"]
            if "attention_types" in facts
            else project_json(_counts(p.architecture or p.attention for p in full_plans))
        )
    facts.update({
        "body_layers": len(plans),
        "parameter_count_body": params,
        "resident_weight_bytes_body": weights,
        "parameter_count_optional_draft": draft_p,
        "optional_draft_weight_bytes": draft_w,
        "cache_row_bytes_by_layer": project_json(row_bytes),
        "attention_types": project_json(_counts(p.architecture or p.attention for p in plans)),
        "ffn_types": project_json(_counts(p.ffn for p in plans)),
        "kv_owner_layers": [int(idx) for idx, b in row_bytes if float(b) > 0.0],
    })
    mtp = spec.auxiliary.value.mtp if spec.auxiliary.present else EMPTY_SLOT
    dspark = spec.auxiliary.value.dspark if spec.auxiliary.present else EMPTY_SLOT
    active_dspark = dspark if dspark.present else mtp
    optional_updates: JsonObject = {
        "mla_layers": sum(1 for p in plans if p.attention == "mla"),
        "gqa_layers": sum(1 for p in plans if p.attention == "gqa"),
        "kda_layers": sum(1 for p in plans if p.attention == "kda"),
        "gdn_layers": sum(1 for p in plans if p.attention == "gdn"),
        "linear_layers": sum(1 for p in plans if p.attention in {"kda", "gdn"}),
        "dense_layers": sum(1 for p in plans if p.ffn == "dense"),
        "moe_layers": sum(1 for p in plans if p.ffn == "moe"),
        "latent_moe_layers": sum(1 for p in plans if p.expert_latent_size > 0),
        "indexer_layers": sum(1 for p in plans if p.indexer),
        "indexer_full_layers": sum(1 for p in plans if p.indexer and p.indexer_type in {"full", "c4"}),
        "indexer_shared_layers": sum(1 for p in plans if p.indexer_type == "shared"),
        "compress_ratios": [int(p.compress_ratio) for p in plans],
        "hc_mult": max((p.hc_mult for p in plans), default=0),
        "hc_lowrank": max((p.hc_lowrank for p in plans), default=0),
        "hc_sinkhorn_iters": max((p.hc_sinkhorn_iters for p in plans), default=0),
        "hyper_connections": any(p.hyper_connections for p in plans),
        "residual_block_size": max((p.residual_block_size for p in plans), default=0),
        "sliding_window": max((p.window for p in plans), default=0),
        "o_groups": max((p.o_groups for p in plans), default=0),
        "o_lora_rank": max((p.o_lora_rank for p in plans), default=0),
        "engram_layer_ids": [t.layer_id for t in (spec.engram.value.tables if spec.engram.present else ())],
        "engram_tables": len(spec.engram.value.tables) if spec.engram.present else 0,
        "state_bytes_per_request_unsharded": spec.state_bytes_per_request,
        "mtp_layers": mtp.value.layers if mtp.present else 0,
        "dspark_layers": dspark.value.layers if dspark.present else 0,
        "dspark_target_layer_ids": (
            [idx for idx in active_dspark.value.target_layer_ids] if active_dspark.present else []
        ),
        "dspark_n_routed_experts": (
            int(active_dspark.value.num_experts) if active_dspark.present else 0
        ),
        "dspark_num_experts_per_tok": (
            int(active_dspark.value.top_k) if active_dspark.present else 0
        ),
        "auxiliary": spec.auxiliary.value.to_dict() if spec.auxiliary.present else JsonNull.NULL,
        "quantization": spec.quant.value.to_dict() if spec.quant.present else JsonNull.NULL,
        "gemma4_k_eq_v_layers": [p.index for p in plans if p.k_eq_v],
        "gemma4_num_kv_shared_layers": sum(
            1 for p in plans if not p.owns_long_kv and p.kv_owner_layer_id != p.index
        ),
        "attention_schedule": ["global" if p.window == 0 else "local" for p in plans],
    }
    for key, value in optional_updates.items():
        if key in facts:
            facts[key] = value
    if "external_shared_parameters" in facts:
        facts["external_shared_parameters"] = sum(
            term.logical_parameters for term in external_shared_weight_terms(spec)
        )
    if "external_shared_weight_bytes" in facts:
        facts["external_shared_weight_bytes"] = external_shared_weight_bytes(spec, ParallelSpec())
    return with_catalog_facts(spec, list(facts.items()))


class _ModelChanges(TypedDict, total=False):
    name: str
    layers: int
    body_layers: int
    layer_plans: LayerSequence[LayerPlan]
    ffn: str
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    quant: Slot[QuantSpec]
    lowering_hints: ModelLoweringHints
    expert_routing: tuple[float, ...]
    expert_routing_source: str
    auxiliary: Slot[AuxiliarySpec]
    engram: Slot[EngramSpec]
    state_bytes_per_request: float


class _ReplaceModel(Protocol):
    def __call__(self, model: ModelSpec, /, **changes: Unpack[_ModelChanges]) -> ModelSpec: ...


# Preserve typed tuples, lowering hints, and quant specs during structural pruning.
_replace_model: _ReplaceModel = replace


def derive_expert_pruned(
    base_key: str | ModelSpec, *, num_experts: int, top_k: int,
    moe_intermediate_size: int | None = None, model_id: str | None = None,
) -> ModelSpec:
    """Immutable per-layer expert-prune of a catalog model."""
    base = base_key if isinstance(base_key, ModelSpec) else load_model(base_key)
    base = normalize_model(base)
    e, k = int(num_experts), int(top_k)
    override_inter = int(moe_intermediate_size) if moe_intermediate_size is not None else None
    if override_inter is not None and override_inter <= 0:
        raise ModelingError(f"derive_expert_pruned_invalid:E={e}:K={k}:inter={override_inter}")
    m_inter = (
        override_inter if override_inter is not None
        else (int(base.moe_intermediate_size)
              or max((int(p.moe_intermediate_size) for p in base.layer_plans if p.ffn == "moe"), default=0))
    )
    if e <= 0 or k <= 0 or k > e or m_inter <= 0:
        raise ModelingError(f"derive_expert_pruned_invalid:E={e}:K={k}:inter={m_inter}")

    plans = tuple(_prune_moe_plan(plan, e, k, moe_intermediate_size=override_inter) for plan in base.layer_plans)
    auxiliary = base.auxiliary
    if auxiliary.present:
        aux = auxiliary.value
        auxiliary = Slot.of(replace(
            aux,
            mtp=_prune_draft_spec(aux.mtp, e=e, k=k, moe_intermediate_size=override_inter),
            dspark=_prune_draft_spec(aux.dspark, e=e, k=k, moe_intermediate_size=override_inter),
        ))
    keep = len(base.expert_routing) == e
    pruned_hints = _prune_lowering_hints_layer_quant(base.lowering_hints, e)
    spec = _replace_model(
        base, name=str(model_id) if model_id is not None else base.name,
        layer_plans=LayerSequence.from_layers(plans), num_experts=e, top_k=k, moe_intermediate_size=m_inter,
        quant=Slot.of(_prune_quant_experts(base.quant.value, e)) if base.quant.present else EMPTY_SLOT,
        lowering_hints=pruned_hints,
        expert_routing=base.expert_routing if keep else (),
        expert_routing_source=base.expert_routing_source if keep else "uniform", auxiliary=auxiliary,
    )
    return _refresh_catalog_facts(spec, source_plans=base.layer_plans)


def _with_ffn_geometry(plan: LayerPlan, donor: LayerPlan) -> LayerPlan:
    """Change the FFN while retaining the layer's attention and state ownership."""
    return replace(
        plan, ffn=donor.ffn, intermediate_size=donor.intermediate_size,
        num_experts=donor.num_experts, top_k=donor.top_k,
        moe_intermediate_size=donor.moe_intermediate_size, num_shared_experts=donor.num_shared_experts,
        shared_intermediate_size=donor.shared_intermediate_size, shared_expert_gate=donor.shared_expert_gate,
        expert_latent_size=donor.expert_latent_size, expert_latent_norm_position=donor.expert_latent_norm_position,
        router_input_size=donor.router_input_size, router_mode=donor.router_mode, router_dtype=donor.router_dtype,
        router_output_dtype=donor.router_output_dtype, router_precast_weight_copy=donor.router_precast_weight_copy,
        router_norm_topk=donor.router_norm_topk, router_groups=donor.router_groups,
        router_group_topk=donor.router_group_topk, router_noaux_tc=donor.router_noaux_tc,
        routed_scaling_factor=donor.routed_scaling_factor, zero_expert_num=donor.zero_expert_num,
        ffn_activation=donor.ffn_activation, swiglu_limit=donor.swiglu_limit,
        swiglu_shared_limit=donor.swiglu_shared_limit, swiglu_alpha=donor.swiglu_alpha, swiglu_beta=donor.swiglu_beta,
        activation_situ_beta=donor.activation_situ_beta, activation_situ_linear_beta=donor.activation_situ_linear_beta,
    )


def _with_dense_prefix(
    plans: list[LayerPlan], source: Sequence[LayerPlan], dense_layers: int,
) -> list[LayerPlan]:
    if type(dense_layers) is not int or not 0 <= dense_layers <= len(plans):
        raise ModelingError(f"customize_model_spec_first_k_dense_replace_invalid:{dense_layers}:layers={len(plans)}")
    dense = next((plan for plan in source if plan.ffn == "dense"), None)
    moe = next((plan for plan in source if plan.ffn == "moe"), None)
    updated = []
    for index, plan in enumerate(plans):
        ffn = "dense" if index < dense_layers else "moe"
        if plan.ffn != ffn:
            donor = dense if ffn == "dense" else moe
            if donor is None:
                raise ModelingError(f"customize_model_spec_missing_ffn_geometry:{ffn}")
            plan = _with_ffn_geometry(plan, donor)
        updated.append(plan)
    return updated


def customize_model_spec(
    model: str | Mapping[str, JsonValue] | ModelSpec, *,
    layers: int | None = None,
    first_k_dense_replace: int | None = None,
    n_routed_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    promote_dense_to_moe: bool = False,
) -> ModelSpec:
    """Deterministically scale the body layer count, dense prefix and MoE geometry."""
    base = (model if isinstance(model, ModelSpec)
            else parse_model_spec(dict(model)) if isinstance(model, Mapping)
            else load_model(str(model)))
    base = normalize_model(base)
    plans = list(base.layer_plans)
    if layers is not None:
        target_l = int(layers)
        if target_l <= 0:
            raise ModelingError(f"customize_model_spec_layers_invalid:{target_l}")
        if target_l <= len(plans):
            plans = plans[:target_l]
        else:
            cycle_pool = [p for p in plans if p.ffn == "moe"] or plans
            while len(plans) < target_l:
                plans.append(cycle_pool[(len(plans) - len(base.layer_plans)) % len(cycle_pool)])
        plans = [
            replace(
                p, index=idx, native_layer_id=idx,
                kv_owner_layer_id=idx if p.kv_owner_layer_id == p.index else (min(p.kv_owner_layer_id, idx) if p.kv_owner_layer_id >= 0 else -1),
                index_k_owner_layer_id=idx if p.index_k_owner_layer_id == p.index else (min(p.index_k_owner_layer_id, idx) if p.index_k_owner_layer_id >= 0 else -1),
                topk_owner_layer_id=idx if p.topk_owner_layer_id == p.index else (min(p.topk_owner_layer_id, idx) if p.topk_owner_layer_id >= 0 else -1),
                candidate_source_layer_id=p.candidate_source_layer_id if p.candidate_source_layer_id < idx else -1,
                index_source_layer_id=idx if p.index_source_layer_id == p.index else (min(p.index_source_layer_id, idx) if p.index_source_layer_id >= 0 else -1),
            )
            for idx, p in enumerate(plans)
        ]

    if first_k_dense_replace is not None:
        plans = _with_dense_prefix(plans, base.layer_plans, first_k_dense_replace)

    e = int(n_routed_experts) if n_routed_experts is not None else int(base.num_experts)
    k = int(num_experts_per_tok) if num_experts_per_tok is not None else int(base.top_k)
    # A runtime MoE override on a dense preset promotes the FFN layers once.
    # An already-MoE model is never re-promoted from its dense prefix.
    promoted = bool(
        promote_dense_to_moe
        and n_routed_experts is not None
        and num_experts_per_tok is not None
        and e > 1 and k > 0
        and first_k_dense_replace is None
        and not any(p.ffn == "moe" for p in plans)
    )
    if promoted:
        if k > e:
            raise ModelingError(f"customize_model_spec_moe_invalid:E={e}:K={k}")
        plans = [
            replace(
                p, ffn="moe", num_experts=e, top_k=k,
                moe_intermediate_size=(
                    p.moe_intermediate_size
                    or base.moe_intermediate_size
                    or p.intermediate_size
                ),
            )
            for p in plans
        ]
    moe_updated = n_routed_experts is not None or num_experts_per_tok is not None
    if moe_updated:
        if e <= 0 or k <= 0 or k > e:
            raise ModelingError(f"customize_model_spec_moe_invalid:E={e}:K={k}")
        plans = [_prune_moe_plan(p, e, k) for p in plans]

    n_l = len(plans)
    auxiliary = base.auxiliary
    if auxiliary.present:
        aux = auxiliary.value
        auxiliary = Slot.of(replace(
            aux,
            mtp=_prune_draft_spec(
                aux.mtp, e=e if moe_updated else None, k=k if moe_updated else None, body_layers=n_l,
            ),
            dspark=_prune_draft_spec(
                aux.dspark, e=e if moe_updated else None, k=k if moe_updated else None, body_layers=n_l,
            ),
        ))
    engram = base.engram
    if engram.present and layers is not None:
        tables = tuple(t for t in engram.value.tables if t.layer_id < n_l)
        engram = Slot.of(replace(engram.value, tables=tables)) if tables else EMPTY_SLOT
        plans = [replace(p, engram=any(t.layer_id == p.index for t in tables)) for p in plans]
    keep_routing = len(base.expert_routing) == e
    has_moe = any(p.ffn == "moe" for p in plans)
    ffn = "moe" if promoted else base.ffn
    if first_k_dense_replace is not None:
        ffn = "moe" if has_moe else "dense"
    quant = base.quant
    if moe_updated and e > 0 and quant.present:
        quant = Slot.of(_prune_quant_experts(quant.value, e))
    hints = _prune_lowering_hints_layer_quant(base.lowering_hints, e) if (moe_updated and e > 0) else base.lowering_hints
    spec = _replace_model(
        base, layers=n_l, body_layers=n_l, layer_plans=LayerSequence.from_layers(plans),
        ffn=ffn,
        moe_intermediate_size=(
            plans[0].moe_intermediate_size
            if promoted else base.moe_intermediate_size
        ),
        num_experts=e if has_moe else 0, top_k=k if has_moe else 0,
        quant=quant,
        lowering_hints=hints,
        expert_routing=base.expert_routing if keep_routing else (),
        expert_routing_source=base.expert_routing_source if keep_routing else "uniform",
        state_bytes_per_request=float(sum(p.state_bytes_total for p in plans)),
        auxiliary=auxiliary, engram=engram,
    )
    return _refresh_catalog_facts(spec, source_plans=base.layer_plans)


_DEFAULT_NODE_RANKS = 1
def sharded_weight_bytes(
    model: ModelSpec, parallel: ParallelSpec, node_ranks: int = _DEFAULT_NODE_RANKS, *,
    include_draft: bool = False, include_engram: bool = True,
) -> float:
    """Largest actual PP-stage per-rank weight footprint."""
    validate_parallel(parallel, model)
    return _sharded(normalize_model(model), parallel, node_ranks, include_draft=include_draft, include_engram=include_engram)


def model_weight_detail(
    model: ModelSpec, parallel: ParallelSpec, node_ranks: int = 1,
) -> dict[str, int | float | list[float] | dict[str, float]]:
    from mindie_agent.sim.catalog.weights import _has_expert_quant_overrides

    normalized = normalize_model(model)
    slot_plans = _default_slot_plans(normalized, parallel)
    ep = max(1, int(parallel.ep or 1))
    if slot_plans.value_or({}) and ep > 1 and _has_expert_quant_overrides(normalized):
        per_rank = [
            stage_weight_bytes(normalized, parallel, node_ranks, slot_plans=slot_plans, ep_rank=Slot.of(rank))
            for rank in range(ep)
        ]
        per_rank_draft = [
            stage_weight_bytes(
                normalized, parallel, node_ranks, include_draft=True, slot_plans=slot_plans, ep_rank=Slot.of(rank),
            )
            for rank in range(ep)
        ]
        n_stages = len(per_rank[0]) if per_rank else 0
        stages = [max(row[idx] for row in per_rank) for idx in range(n_stages)]
        stages_draft = [max(row[idx] for row in per_rank_draft) for idx in range(n_stages)]
        def peak_stage(rank: int) -> float:
            return max(per_rank[rank], default=0.0)

        peak_rank = max(range(ep), key=peak_stage)
        category_bytes = weight_breakdown(
            normalized, parallel, node_ranks, slot_plans=slot_plans, ep_rank=Slot.of(peak_rank),
        )
    else:
        stages = stage_weight_bytes(normalized, parallel, node_ranks, slot_plans=slot_plans)
        stages_draft = stage_weight_bytes(
            normalized, parallel, node_ranks, include_draft=True, slot_plans=slot_plans,
        )
        category_bytes = weight_breakdown(normalized, parallel, node_ranks, slot_plans=slot_plans)
    def stage_bytes(stage: int) -> float:
        return stages[stage]

    return {
        "stage_bytes": stages, "stage_bytes_with_optional_draft": stages_draft,
        "largest_stage_bytes": max(stages) if stages else 0.0,
        "largest_stage_with_draft_bytes": max(stages_draft) if stages_draft else 0.0,
        "largest_stage": max(range(len(stages)), key=stage_bytes) if stages else 0,
        "category_bytes": category_bytes,
        "logical_body_parameters": body_parameter_count(normalized),
        "logical_body_weight_bytes": body_weight_bytes(normalized), "node_ranks": node_ranks,
    }


@_cache_once
def _cached_model_rows() -> tuple[Mapping[str, JsonValue | Sequence[JsonValue]], ...]:
    rows: list[Mapping[str, JsonValue | Sequence[JsonValue]]] = []
    for key in BUILTIN_MODEL_KEYS:
        model = load_model(key)
        facts = dict(model.catalog_facts)
        coverage = model_coverage(model)
        rows.append(MappingProxyType({
            "key": key, "name": model.name, "layers": model.layers, "body_layers": model.body_layers,
            "hidden_size": model.hidden_size, "heads": model.num_heads, "experts": model.num_experts, "top_k": model.top_k,
            "parameter_count": body_parameter_count(normalize_model(model)), "resident_weight_bytes": body_weight_bytes(model),
            "attention_types": facts.get("attention_types", {}), "ffn_types": facts.get("ffn_types", {}),
            "has_optional_draft": model.has_optional_draft, "has_vision": model.vision.present,
            "engram_tables": facts.get("engram_tables", 0), "facts": facts,
            "model_coverage": coverage["model_coverage"],
            "unmodeled_features": coverage["unmodeled_features"],
            "degraded_submodules": coverage["degraded_submodules"],
            "prediction_scope": coverage["prediction_scope"],
        }))
    return tuple(rows)


def list_models() -> list[dict[str, JsonValue | Sequence[JsonValue]]]:
    return [deepcopy(dict(row)) for row in _cached_model_rows()]


__all__ = [
    "CATALOG", "MODEL_ALIASES", "ARCHITECTURE_PRESET_CATALOG", "ARCHITECTURE_PRESET_ALIASES", "CONFIG_DIR", "LayerPlan",
    "normalize_model", "derive_expert_pruned", "customize_model_spec", "load_model", "list_models",
    "sharded_weight_bytes", "model_weight_detail", "stage_weight_terms", "body_weight_bytes", "body_parameter_count",
]
