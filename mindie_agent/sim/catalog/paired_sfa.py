# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Paired latent/indexer/draft cache contracts.

[Role] Decode native sparse plans and quote shared pool pages for serving.
[Invariants] A pool ID reserves every region, including IDs used for states.
  Geometry selects mechanisms; source identities never select performance.
[Timeouts & Locks] Pure O(layers + pipeline stages) arithmetic; no locks.
[Side-Effect Policy] Returns fresh records; no weights, devices or I/O.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.config import (
    _int,
    _required_int,
    config_mapping,
    config_sequence,
)
from mindie_agent.sim.ir.bindings import CachePoolRegion
from mindie_agent.sim.ir.cache_abi import PAIRED_SFA_FLOAT_RECIPE as PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.feature_plan import KdaParallelAxisKind
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    wire_integer,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    CacheRegionFormatSpec,
    DraftSpec,
    LayerCacheRegionEntry,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, RuntimeShardingOverrides, Software
from mindie_agent.sim.schema.stack_contracts import (
    DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    INDEX_KERNEL_BLOCK_ALIGN,
    INDEX_KERNEL_BLOCK_MAX,
    align_manager_block_size,
    expand_manager_block_ids,
    validate_index_cache_page_geometry,
)

from .cache_draft import _draft_is_dcp_sharded, _draft_row_bytes_int
from .cache_format import C8_MLA_SCALE_DTYPE, NOPE_BLOCK_SCALE_DTYPE, cache_format
from .cache_sizes import _ceil_div
from .cache_traits import (
    independent_draft as independent_draft,
)
from .draft_spec import effective_draft_context_cap
from .speculative_state import (
    NON_NEURAL_SPEC_METHODS,
    resolve_speculative_proposals,
    speculative_state_plan,
)

QUANT_GROUP = 128
NOPE_FP8_DTYPES = frozenset({"fp8", "fp8_e4m3"})
_NATIVE_DCP_KV_DTYPES = NOPE_FP8_DTYPES | frozenset({"int8", "c8", "fp8_e4m3fn", "fp8_e5m2"})
SOURCE = MappingProxyType({
    "repository": evidence.ASCEND_CALLER_UPSTREAM.reference,
    "revision": "c3d1d1fc1dbaee5c38c0601d23be99f14129fa46",
    "path": evidence.SOURCE_MODELS_KIMI_K3_PAIRED_SFA_CACHE_PY.reference,
})


@dataclass(frozen=True)
class PairedSfaGroupDescriptor:
    """Explicit group/stage/block-table/overlay binding for paired SFA pools."""

    group_id: int
    stage: int
    block_table_id: str
    overlay_region: str
    auxiliary: bool
    layers: tuple[int, ...]
    tokens_per_page: int
    bytes_per_group_page: int
    resident_tokens: Slot[int]
    recycling_pages: int
    fixed_pages: int
    history_slot_count: int
    recycling_slot_ids: tuple[int, ...]
    draft_cp: int = 1
    index_kernel_block_size: int = 0
    index_pages_per_manager_block: int = 1


def sparse_plans(config: Mapping[str, JsonValue], plans: list[LayerPlan]) -> list[LayerPlan]:
    dsa = config_mapping(config.get("dsa_config", JsonNull.NULL))
    if not dsa:
        return plans
    layers = {wire_integer(value, "dsa_layers") - 1
              for value in config_sequence(dsa.get("dsa_layers", JsonNull.NULL), "dsa_layers")}
    full = {plan.index for plan in plans if plan.attention == "mla"}
    if not layers or not layers <= full:
        raise ModelingError("kimi_dsa_layers_must_be_one_based_full_attention_layers")
    dimensions = {"index_heads": _required_int(dsa, "index_num_heads"),
                  "index_dim": _required_int(dsa, "index_head_dim"),
                  "index_topk": _required_int(dsa, "index_topk")}
    if min(dimensions.values()) <= 0:
        raise ModelingError("kimi_dsa_dimensions_must_be_positive")
    if _int(dsa, "index_topk_freq", 1) != 1:
        raise ModelingError("kimi_dsa_topk_reuse_schedule_not_declared")
    return [replace(plan, architecture="mla_dsa", indexer=True,
                    indexer_type="full", owns_index_k=True, owns_topk=True,
                    index_k_owner_layer_id=plan.index, topk_owner_layer_id=plan.index,
                    index_query_per_layer=True, index_heads=dimensions["index_heads"],
                    index_dim=dimensions["index_dim"], index_topk=dimensions["index_topk"])
            if plan.index in layers else plan for plan in plans]


def execution(model: ModelSpec) -> JsonObject:
    """Read the model's published paired-SFA execution declaration."""
    hint = model.cache_policy.attention_execution
    if not hint.present:
        return {}
    item = hint.value
    out: JsonObject = {
        "dcp_indexer_sharded": item.dcp_indexer_sharded,
        "recurrent_context_sharded": item.recurrent_context_sharded,
    }
    if item.dcp_output_merge:
        out["dcp_output_merge"] = item.dcp_output_merge
    if item.index_rope_dim:
        out["index_rope_dim"] = item.index_rope_dim
    return out


def validate_dcp_cache(model: ModelSpec, dcp: int, kv_dtype: str) -> None:
    """Require native SFA KV for the mixed MX checkpoint."""
    mixed_mx = (model.quant.present and model.quant.value.weight_format in NOPE_FP8_DTYPES
                and model.quant.value.expert_weight_format == "mxfp4")
    if (dcp > 1 and model.cache_policy.cache_allocator == "paired_sfa"
            and any(plan.indexer for plan in model.layer_plans)
            and any(plan.attention == "kda" for plan in model.layer_plans)
            and mixed_mx
            and kv_dtype not in _NATIVE_DCP_KV_DTYPES):
        raise ModelingError(f"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:{kv_dtype}:dcp={dcp}")


def validate_dspark_cache(model: ModelSpec, dcp: int, draft: DraftSpec) -> bool:
    """Require the draft's own block table for a paired-SFA sliding window."""
    sw = (model.cache_policy.cache_allocator == "paired_sfa"
          and draft.attention_kind == "gqa" and draft.sliding_window > 0)
    if sw and (dcp == 1 or draft.dcp_sharded):
        raise ModelingError("paired_sfa_draft_swa_requires_separate_unsharded_cache:dcp>1")
    if sw:
        validate_dcp_cache(model, dcp, model.kv_dtype)
    return sw


def normalize_formats(model: ModelSpec) -> ModelSpec:
    policy = model.cache_policy
    if policy.cache_allocator != "paired_sfa":
        return model
    regions_map: dict[str, CacheRegionFormatSpec] = {
        spec.region_key: spec for spec in policy.cache_representations
    }
    per_layer_map: dict[int, dict[str, CacheRegionFormatSpec]] = {
        entry.layer_index: {spec.region_key: spec for spec in entry.regions}
        for entry in policy.layer_cache_representations
    }
    mla_plans = [plan for plan in model.layer_plans if plan.attention == "mla"]
    sparse_layers = [
        plan for plan in model.layer_plans if plan.indexer or plan.owns_index_k
    ]
    if not mla_plans:
        # A truncated slice (for example Kimi-K3.1 ``layers=2``) may contain
        # only KDA layers: the paired MLA/indexer regions do not exist, so the
        # ordinary per-component allocator owns this model.
        fallback_policy = replace(
            policy,
            declared_cache_allocator="paired_sfa",
            cache_allocator="component",
            cache_allocator_selection="selected_layers_have_no_paired_mla_regions",
        )
        return replace(model, cache_policy=fallback_policy)
    def _layer_regions(layer_idx: int) -> dict[str, CacheRegionFormatSpec]:
        if layer_idx in per_layer_map:
            return per_layer_map[layer_idx]
        return {}

    def _existing_or(layer_idx: int, region_key: str, default_spec: CacheRegionFormatSpec) -> CacheRegionFormatSpec:
        current = _layer_regions(layer_idx)
        if region_key in current:
            return current[region_key]
        return default_spec

    kv_dtype = str(model.quant.value.kv_dtype).strip().lower()
    scale_override = policy.kv_scale_dtype.strip().lower()
    mla_decls: list[tuple[int, CacheRegionFormatSpec]] = []
    if dtype_bytes(kv_dtype) == 1:
        for plan in mla_plans:
            rope = int(plan.qk_rope_head_dim or 0)
            default_scale = NOPE_BLOCK_SCALE_DTYPE if rope == 0 and kv_dtype in NOPE_FP8_DTYPES else C8_MLA_SCALE_DTYPE
            decl = CacheRegionFormatSpec(
                region_key="mla_kv",
                dtype=kv_dtype,
                group_size=QUANT_GROUP,
                scale_dtype=scale_override or default_scale,
                suffix_elements=rope,
                suffix_dtype="bf16",
            )
            mla_decls.append((plan.index, _existing_or(plan.index, "mla_kv", decl)))
        if mla_decls and all(d == mla_decls[0][1] for _, d in mla_decls):
            if "mla_kv" not in regions_map:
                regions_map["mla_kv"] = mla_decls[0][1]
        else:
            for layer_idx, decl in mla_decls:
                layer_regions = _layer_regions(layer_idx)
                if "mla_kv" not in layer_regions:
                    per_layer_map[layer_idx] = {**layer_regions, "mla_kv": decl}
    idx_dtype = str(model.quant.value.index_dtype).strip().lower()
    idx_decls: list[tuple[int, CacheRegionFormatSpec]] = []
    if sparse_layers and dtype_bytes(idx_dtype) == 1:
        idx_scale = (
            model.quant.value.index_scale_dtype
            if model.quant.value.index_scale_dtype not in {"", "none"} else "fp16"
        )
        for plan in sparse_layers:
            idx_decl = CacheRegionFormatSpec(
                region_key="index_k",
                dtype=idx_dtype,
                group_size=int(plan.index_dim),
                scale_dtype=idx_scale,
            )
            idx_decls.append((plan.index, _existing_or(plan.index, "index_k", idx_decl)))
        if idx_decls and all(d == idx_decls[0][1] for _, d in idx_decls):
            if "index_k" not in regions_map:
                regions_map["index_k"] = idx_decls[0][1]
        else:
            for layer_idx, decl in idx_decls:
                layer_regions = _layer_regions(layer_idx)
                if "index_k" not in layer_regions:
                    per_layer_map[layer_idx] = {**layer_regions, "index_k": decl}
    new_regions = tuple(regions_map[key] for key in sorted(regions_map))
    new_layers = tuple(
        LayerCacheRegionEntry(
            layer_index=idx,
            regions=tuple(per_layer_map[idx][key] for key in sorted(per_layer_map[idx])),
        )
        for idx in sorted(per_layer_map)
        if per_layer_map[idx]
    )
    new_policy = replace(
        policy,
        cache_representations=new_regions,
        layer_cache_representations=new_layers,
    )
    return replace(model, cache_policy=new_policy)


def draft_row(model: ModelSpec, draft: DraftSpec, *, tp: int=1) -> int:
    return _draft_row_bytes_int(model, draft, tp=max(1, int(tp)))


def _kda_state_page_bytes(plan: LayerPlan, parallel: ParallelSpec, runtime: Software, spec_slots: int) -> int:
    sp = speculative_state_plan(
        EMPTY_SLOT,
        plan,
        parallel,
        runtime=Slot.of(runtime),
        query_tokens=1 + spec_slots,
        recover_ssm=True,
        capacity_padded=True,
    )
    return int(sp.recurrent_bytes + sp.conv_bytes)


def _paired_sfa_phases(runtime: Software, explicit_phase: str) -> tuple[str, ...]:
    """Resolve active cache-representation phases for paired-SFA page sizing."""
    if explicit_phase and explicit_phase.strip():
        return (explicit_phase.strip().lower(),)
    spine_mode = runtime.spine_contract.value.deployment_mode if runtime.spine_contract.present else ""
    raw_mode = (runtime.stack_context.deployment_role or spine_mode).strip().lower()
    if raw_mode in {"pd_prefill", "prefill", "prefill_only"}:
        return ("prefill",)
    if raw_mode in {"pd_decode", "decode", "decode_only"}:
        return ("decode",)
    return ("prefill", "decode")


def _mla_row_bytes_for_phases(model: ModelSpec, plan: LayerPlan, phases: tuple[str, ...]) -> int:
    return max(
        cache_format(model, "mla_kv", plan=Slot.of(plan), phase=ph).row_bytes(plan.cache_row_elements)
        for ph in phases
    )


def _project_paired_sfa_stage(
    model: ModelSpec,
    runtime: Software,
    p: ParallelSpec,
    *,
    stage: int,
    plans: list[LayerPlan],
    main_page: int,
    block: int,
    slots: int,
    proposals: int,
    query_tokens: int,
    draft: Slot[DraftSpec],
    draft_kind: str,
    draft_cap: int,
    start_group_id: int,
    phases: tuple[str, ...] = ("prefill", "decode"),
    index_kernel_block_size: int = 0,
    index_pages_per_manager_block: int = 1,
) -> tuple[list[JsonObject], list[PairedSfaGroupDescriptor], int]:
    """[Cohesive-Pipeline] Project paired-SFA stage memory, manager blocks, and index kernel pages."""
    from .cache_components import layer_cache_components
    from .cache_index import index_row_bytes

    main = [plan for plan in plans if plan.attention == "mla"]
    recurrent = [plan for plan in plans if plan.attention == "kda"]
    draft_active = (
        draft.present and stage == max(1, int(p.pp)) - 1
        and (proposals > 0 or runtime.dspark.present)
    )
    separate_swa = (draft_active and draft.value.attention_kind == "gqa"
                    and draft.value.sliding_window > 0)
    draft_bytes = (
        block * draft_row(model, draft.value, tp=p.tp) * draft.value.layers
        if draft_active else 0
    )
    draft_sharded = (
        _draft_is_dcp_sharded(
            model, p, draft_kind, dcp=int(p.cp), draft_page=int(draft_bytes),
        )
        if draft_active and not separate_swa else False
    )
    draft_cp = int(p.cp) if draft_sharded else 1
    capped_draft = draft_active and draft_bytes > 0 and 0 < draft_cap < int(runtime.max_model_len)
    split_draft = draft_active and draft_bytes > 0 and (separate_swa or capped_draft or draft_cp != int(p.cp))
    bundled_draft = 0 if split_draft else draft_bytes

    if runtime.recover_ssm:
        membership: JsonObject = {"members": [
            {"layer": plan.index, "component": component}
            for plan in plans
            for component in layer_cache_components(
                model, plan, p, runtime.max_model_len, runtime=Slot.of(runtime),
                query_tokens=Slot.of(query_tokens), capacity_padded=False)
            if component not in {"replay_records", "state_transient"}
        ]}
    else:
        membership = {"layers": [plan.index for plan in plans]}

    group_dicts: list[JsonObject] = []
    descriptors: list[PairedSfaGroupDescriptor] = []
    group_id = start_group_id
    if main:
        state_groups = _ceil_div(len(recurrent), len(main)) if recurrent else 0
        state_width = _ceil_div(len(recurrent), state_groups) if state_groups else 0
        main_slots = max(len(main), state_width)
        index = sum(
            max(index_row_bytes(model, plan.index_dim, plan=Slot.of(plan), phase=ph or "") for ph in phases)
            for plan in main if plan.owns_index_k
        )
        has_index_k = any(plan.owns_index_k for plan in main)
        eff_idx_kblock = (index_kernel_block_size or block) if has_index_k else 0
        eff_idx_pages = (
            index_pages_per_manager_block if (has_index_k and index_kernel_block_size > 0)
            else 1
        )
        index_rows_per_manager_block = (
            eff_idx_pages * eff_idx_kblock if has_index_k else block
        )
        rec_pages = state_groups * slots
        page_bytes = int(
            main_slots * main_page + index_rows_per_manager_block * index + bundled_draft
        )
        group_dicts.append({
            **membership,
            "tokens_per_page": block * int(p.cp),
            "bytes_per_group_page": page_bytes,
            "recycling_pages": rec_pages,
        })
        descriptors.append(PairedSfaGroupDescriptor(
            group_id=group_id,
            stage=stage,
            block_table_id=f"stage{stage}:main_paired",
            overlay_region="mla_kda_overlay" if recurrent else "mla_main",
            auxiliary=False,
            layers=tuple(plan.index for plan in plans),
            tokens_per_page=block * int(p.cp),
            bytes_per_group_page=page_bytes,
            resident_tokens=EMPTY_SLOT,
            recycling_pages=rec_pages,
            fixed_pages=0,
            history_slot_count=main_slots,
            recycling_slot_ids=tuple(range(rec_pages)),
            draft_cp=draft_cp if bundled_draft else 1,
            index_kernel_block_size=eff_idx_kblock,
            index_pages_per_manager_block=eff_idx_pages,
        ))
        group_id += 1
    else:
        rec_pages = slots
        page_bytes = int(len(recurrent) * main_page)
        group_dicts.append({
            **membership,
            "tokens_per_page": block * int(p.cp),
            "bytes_per_group_page": page_bytes,
            "fixed_pages": rec_pages,
            "recycling_pages": 0,
        })
        descriptors.append(PairedSfaGroupDescriptor(
            group_id=group_id,
            stage=stage,
            block_table_id=f"stage{stage}:kda_state_only",
            overlay_region="kda_state_overlay",
            auxiliary=False,
            layers=tuple(plan.index for plan in plans),
            tokens_per_page=block * int(p.cp),
            bytes_per_group_page=page_bytes,
            resident_tokens=EMPTY_SLOT,
            recycling_pages=0,
            fixed_pages=rec_pages,
            history_slot_count=0,
            recycling_slot_ids=tuple(range(rec_pages)),
            draft_cp=1,
        ))
        group_id += 1
        if draft_active and draft_bytes > 0 and not split_draft:
            split_draft = True

    if split_draft:
        aux_entry: JsonObject = {
            "layers": [plans[-1].index],
            "auxiliary": True,
            "tokens_per_page": block * draft_cp,
            "bytes_per_group_page": int(draft_bytes),
            "recycling_pages": 0,
        }
        if capped_draft:
            aux_entry["resident_tokens"] = int(draft_cap)
        group_dicts.append(aux_entry)
        descriptors.append(PairedSfaGroupDescriptor(
            group_id=group_id,
            stage=stage,
            block_table_id=f"stage{stage}:draft_aux",
            overlay_region="draft_dedicated",
            auxiliary=True,
            layers=(plans[-1].index,),
            tokens_per_page=block * draft_cp,
            bytes_per_group_page=int(draft_bytes),
            resident_tokens=Slot.of(draft_cap) if capped_draft else EMPTY_SLOT,
            recycling_pages=0,
            fixed_pages=0,
            history_slot_count=draft.value.layers,
            recycling_slot_ids=(),
            draft_cp=draft_cp,
        ))
        group_id += 1
    return group_dicts, descriptors, group_id


def _paired_sfa_stage_entries(
    case: Case, layer_stage: Mapping[int, int], query_tokens: int, *, phase: str = "",
) -> tuple[tuple[JsonObject, ...], tuple[PairedSfaGroupDescriptor, ...]]:
    """Build global paired-SFA membership once and project onto PP stages."""
    model, runtime = case.model, case.runtime
    if model.cache_policy.cache_allocator != "paired_sfa":
        return (), ()
    from .draft import optional_draft_spec

    p, block = runtime.parallel, int(runtime.kv_block_size)
    spec_in = runtime.speculative_input
    mode = spec_in.mamba_cache_mode or "align"
    if mode not in {"align", "none"}:
        raise ModelingError("paired_sfa_state_cache_mode_not_supported")
    proposals = (
        spec_in.num_speculative_state_blocks.value
        if spec_in.num_speculative_state_blocks.present
        else resolve_speculative_proposals(runtime)
    )
    extra = spec_in.num_prefill_checkpoint_blocks
    if min(proposals, extra) < 0:
        raise ModelingError("paired_sfa_negative_state_slots")
    spec_slots = 0 if runtime.recover_ssm else proposals
    slots = (2 + spec_slots + extra if mode == "align" else 1 + spec_slots)

    all_plans = tuple(model.layer_plans)
    if any(plan.attention not in {"mla", "kda"} for plan in all_plans):
        raise ModelingError("paired_sfa_requires_mla_and_optional_kda_per_stage")
    all_main = [plan for plan in all_plans if plan.attention == "mla"]
    if not all_main:
        raise ModelingError("paired_sfa_requires_mla_and_optional_kda_per_stage")
    mla_indices = {plan.index for plan in all_main}
    for plan in all_plans:
        if plan.owns_index_k and plan.index not in mla_indices:
            raise ModelingError("paired_sfa_index_owner_must_be_mla")
        if plan.index_k_owner_layer_id >= 0 and plan.index_k_owner_layer_id not in mla_indices:
            raise ModelingError("paired_sfa_index_owner_must_be_mla")

    validate_dcp_cache(model, p.cp, model.kv_dtype)
    phases = _paired_sfa_phases(runtime, phase)
    rows = {
        _mla_row_bytes_for_phases(model, plan, phases)
        for plan in all_main
    }
    if len(rows) != 1:
        raise ModelingError("paired_sfa_requires_uniform_main_pages")
    main_page = block * rows.pop()
    has_index_k = any(plan.owns_index_k or plan.indexer for plan in all_main)
    if has_index_k:
        _, idx_kblock, idx_pages_per_mgr = resolve_paired_sfa_index_page_geometry(
            model, Slot.of(runtime), manager_block_size=Slot.of(block),
        )
    else:
        idx_kblock, idx_pages_per_mgr = 0, 1
    required = minimum_block_size(
        model, proposals=spec_slots, runtime=Slot.of(runtime), phases=phases,
        kernel_block_size=Slot.of(idx_kblock) if idx_kblock else EMPTY_SLOT,
    )
    if block < required:
        raise ModelingError("paired_sfa_block_too_small_for_recurrent_page")

    raw_draft_mode = spec_in.draft_mode.strip().lower()
    raw_spec_method = spec_in.spec_method.strip().lower()
    if raw_draft_mode in NON_NEURAL_SPEC_METHODS or raw_spec_method in NON_NEURAL_SPEC_METHODS:
        draft_kind = ""
    else:
        draft_kind = raw_draft_mode or ("dspark" if runtime.dspark.present else "")
    draft = Slot.of(optional_draft_spec(model, draft_kind)) if draft_kind else EMPTY_SLOT
    draft_cap_val = spec_in.draft_max_model_len
    draft_cap = (
        effective_draft_context_cap(
            draft.value, (("draft_max_model_len", draft_cap_val),) if draft_cap_val > 0 else (),
        )
        if draft.present else 0
    )
    if draft.present and validate_dspark_cache(model, p.cp, draft.value):
        draft_cap = min(draft_cap or draft.value.sliding_window, draft.value.sliding_window)

    group_dicts: list[JsonObject] = []
    descriptors: list[PairedSfaGroupDescriptor] = []
    group_id = 0
    for stage in range(max(1, int(p.pp))):
        plans = [plan for plan in all_plans if layer_stage[plan.index] == stage]
        if not plans:
            continue
        stage_groups, stage_descs, group_id = _project_paired_sfa_stage(
            model, runtime, p, stage=stage, plans=plans, main_page=main_page,
            block=block, slots=slots, proposals=proposals,
            query_tokens=query_tokens, draft=draft, draft_kind=draft_kind,
            draft_cap=draft_cap, start_group_id=group_id, phases=phases,
            index_kernel_block_size=idx_kblock,
            index_pages_per_manager_block=idx_pages_per_mgr,
        )
        group_dicts.extend(stage_groups)
        descriptors.extend(stage_descs)
    return tuple(group_dicts), tuple(descriptors)


def page_groups(case: Case, layer_stage: Mapping[int, int], query_tokens: int, *, phase: str = "") -> tuple[JsonObject, ...]:
    """Use ordinary CachePages, with history IDs plus bounded state IDs."""
    groups, _ = _paired_sfa_stage_entries(case, layer_stage, query_tokens, phase=phase)
    return groups


def paired_sfa_group_descriptors(
    case: Case, layer_stage: Mapping[int, int], query_tokens: int, *, phase: str = "",
) -> tuple[PairedSfaGroupDescriptor, ...]:
    """Explicit group, stage, block-table, and overlay descriptors for paired SFA."""
    _, descriptors = _paired_sfa_stage_entries(case, layer_stage, query_tokens, phase=phase)
    return descriptors


def paired_sfa_pool_regions(abis: Sequence[CacheStateABI]) -> tuple[CachePoolRegion, ...]:
    """Lay out the backing slab for each PP stage using paired allocator ownership."""
    main = [abi for abi in abis if abi.scope == "target" and abi.component_role == "mla_latent"]
    index = [abi for abi in abis if abi.scope == "target" and abi.component_role == "index_k"]
    state = [abi for abi in abis if abi.scope == "target" and abi.component_role == "recurrent_state"]
    for owners in (main, index, state):
        owners.sort(key=lambda abi: abi.native_layer)
    draft = [abi for abi in abis if abi.scope == "draft" and abi.kv_block_size > 0]
    if {(abi.native_layer, abi.placement.pp_stage) for abi in main} != {
        (abi.native_layer, abi.placement.pp_stage) for abi in index
    } or not main:
        raise ModelingError("paired_sfa_pool_requires_matching_main_and_index_owners")
    page_sizes = {abi.manager_page_bytes() for abi in main}
    if len(page_sizes) != 1:
        raise ModelingError("paired_sfa_requires_uniform_main_pages")
    main_page = page_sizes.pop()
    if main_page <= 0:
        raise ModelingError("paired_sfa_invalid_main_page_bytes")
    group_count = _ceil_div(len(state), len(main))
    regions: list[CachePoolRegion] = []
    for stage in sorted({abi.placement.pp_stage for abi in abis}):
        stage_main = [abi for abi in main if abi.placement.pp_stage == stage]
        stage_state = [
            [abi for abi in state[start::group_count] if abi.placement.pp_stage == stage]
            for start in range(group_count)
        ]
        slots = max([len(stage_main), *(len(group) for group in stage_state)])
        offset = slots * main_page
        views = [
            (abi.producer_key, slot * main_page, main_page)
            for group in (stage_main, *stage_state)
            for slot, abi in enumerate(group)
        ]
        for abi in (*index, *draft):
            if abi.placement.pp_stage == stage:
                stride = abi.manager_page_bytes()
                if stride <= 0:
                    raise ModelingError(f"paired_sfa_invalid_cache_region_bytes:{abi.producer_key}")
                views.append((abi.producer_key, offset, stride))
                offset += stride
        regions.extend(
            CachePoolRegion(key, f"pp{stage}:kv_pool", start, stride, offset)
            for key, start, stride in views
        )
    return tuple(regions)


BLOCK_ALIGNMENT = 16


def resolve_paired_sfa_index_page_geometry(
    model: ModelSpec,
    runtime: Slot[Software] = EMPTY_SLOT,
    *,
    manager_block_size: Slot[int] = EMPTY_SLOT,
    kernel_block_size: Slot[int] = EMPTY_SLOT,
) -> tuple[int, int, int]:
    """Resolve ``(manager_block_size, kernel_block_size, pages_per_manager_block)`` for paired SFA."""
    del model
    geom = runtime.value.execution_overrides.index_cache_page_geometry if runtime.present else EMPTY_SLOT
    raw_eager = runtime.value.stack_context.raw_eager if runtime.present else False
    mgr = int(
        manager_block_size.value if manager_block_size.present
        else ((runtime.value.kv_block_size if runtime.present else 0)
              or (geom.value.manager_block_size if geom.present else 0))
    )
    if kernel_block_size.present:
        kern = kernel_block_size.value
        require_v1 = True
    elif geom.present and geom.value.default_kernel_block_size:
        kern = geom.value.default_kernel_block_size
        require_v1 = not raw_eager
    elif mgr > 0 and mgr % DEFAULT_INDEX_KERNEL_BLOCK_SIZE == 0:
        kern = DEFAULT_INDEX_KERNEL_BLOCK_SIZE
        require_v1 = True
    elif mgr > 0 and mgr % INDEX_KERNEL_BLOCK_ALIGN == 0 and INDEX_KERNEL_BLOCK_ALIGN <= mgr <= INDEX_KERNEL_BLOCK_MAX:
        kern = mgr
        require_v1 = True
    else:
        kern = DEFAULT_INDEX_KERNEL_BLOCK_SIZE
        require_v1 = not raw_eager
    pages = validate_index_cache_page_geometry(mgr, kern, require_v1_bounds=require_v1)
    return mgr, kern, pages


def expand_index_block_ids(
    manager_block_ids: Sequence[int],
    *,
    manager_block_size: int,
    kernel_block_size: int,
) -> tuple[int, ...]:
    """Expand paired-SFA manager block IDs into physical index kernel-page IDs."""
    return expand_manager_block_ids(
        manager_block_ids,
        manager_block_size=manager_block_size,
        kernel_block_size=kernel_block_size,
    )


def minimum_block_size(
    model: ModelSpec,
    *,
    tp: int = 1,
    proposals: int = 0,
    extra: int = 0,
    pcp: int = 1,
    kda_parallel_axis: str = "",
    kernel_block_size: Slot[int] = EMPTY_SLOT,
    base_block_size: int = 0,
    runtime: Slot[Software] = EMPTY_SLOT,
    phases: tuple[str, ...] = ("prefill", "decode"),
) -> int:
    """Minimum manager ``kv_block_size`` so every KDA state fits one main page.

    When ``kernel_block_size`` is provided, the returned manager block satisfies
    both the recurrent-state minimum (and ``base_block_size``) and exact
    divisibility by ``kernel_block_size``.
    """
    del extra
    if model.cache_policy.cache_allocator != "paired_sfa":
        return 0
    normalized = normalize_formats(model)
    main = [plan for plan in normalized.layer_plans if plan.attention == "mla"]
    recurrent = [plan for plan in normalized.layer_plans if plan.attention == "kda"]
    if not main or not recurrent:
        return 0
    row_bytes = min(_mla_row_bytes_for_phases(normalized, plan, phases) for plan in main)
    if row_bytes <= 0:
        return 0
    axis_raw = kda_parallel_axis.strip().lower()
    axis: KdaParallelAxisKind = (
        "head" if axis_raw == "head"
        else "sequence" if axis_raw == "sequence"
        else "tp" if axis_raw == "tp"
        else "cp" if axis_raw == "cp"
        else "tp_x_pcp" if axis_raw == "tp_x_pcp"
        else ""
    )
    settings = runtime.value_or(Software(
        parallel=ParallelSpec(tp=max(1, tp), pcp=max(1, pcp)),
        sharding_overrides=RuntimeShardingOverrides(kda_parallel_axis=axis),
    ))
    spec_slots = 0 if settings.recover_ssm else max(0, proposals)
    required = max(
        _ceil_div(_kda_state_page_bytes(plan, settings.parallel, settings, spec_slots), row_bytes)
        for plan in recurrent
    )
    raw_min = ((required + BLOCK_ALIGNMENT - 1) // BLOCK_ALIGNMENT) * BLOCK_ALIGNMENT
    if kernel_block_size.present:
        kblock = kernel_block_size.value
        validate_index_cache_page_geometry(kblock, kblock, require_v1_bounds=True)
        return align_manager_block_size(raw_min, kblock, base_block_size=int(base_block_size))
    return max(raw_min, int(base_block_size)) if base_block_size > 0 else raw_min
