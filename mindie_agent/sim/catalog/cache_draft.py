# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Draft KV geometry, placement and active model selection."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from mindie_agent.sim.catalog.config import entry_value
from mindie_agent.sim.catalog.draft import BLOCK_DRAFT_METHODS
from mindie_agent.sim.catalog.speculative_state import _declared_speculative_policy
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, LookupResult, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.parallel import ParallelSpec, local_kv_heads

from .cache_components import (
    _packed_mla_row_bytes,
    layer_cache_components,
    uses_inherited_draft_cache,
)
from .cache_sizes import exact_element_bytes
from .context_parallel import cp_interleave

ONE = 1
ZERO_FLOAT = 0.0
DEFAULT_INTERLEAVE = 128


_TARGET_ONLY_KV_META_KEYS = (
    "kv_cache_tag",
    "kv_cache_type",
    "cache_representations",
    "layer_cache_representations",
    "kv_scale_dtype",
)


def _effective_draft_sequence_tokens(
    model: ModelSpec, draft_kind: str, sequence_tokens: int, runtime: Slot[Software] = EMPTY_SLOT,
) -> int:
    """Clamp draft sequence length by ``effective_draft_context_cap`` at source."""
    from mindie_agent.sim.catalog.draft import optional_draft_spec
    from mindie_agent.sim.catalog.draft_spec import effective_draft_context_cap

    seq = max(0, int(sequence_tokens))
    if not draft_kind or not model.auxiliary.present:
        return seq
    draft = optional_draft_spec(model, draft_kind)
    cap = effective_draft_context_cap(draft, runtime.value.metadata if runtime.present else ())
    return min(seq, cap) if cap > 0 else seq


def _resolve_runtime_arch_family(runtime: Slot[Software]) -> str:
    fields = runtime.value.metadata if runtime.present else ()
    raw_arch = str(entry_value(fields, "arch_family").value_or("") or entry_value(fields, "device_arch").value_or("") or "").strip().lower()
    if raw_arch in {"a3", "a5", "a2"}:
        return raw_arch
    spine = entry_value(fields, "single_spine").value_or(JsonNull.NULL)
    if isinstance(spine, dict):
        sp_arch = str(spine.get("arch_family") or spine.get("hw_family") or "").strip().lower()
        if sp_arch in {"a3", "a5", "a2"}:
            return sp_arch
    return ""


def _draft_c8_mla_override(
    draft: DraftSpec, draft_kind: str, runtime: Slot[Software],
) -> Slot[tuple[str, Slot[JsonObject]]]:
    if not runtime.present or draft_kind != "dspark":
        return EMPTY_SLOT
    if str(draft.attention_kind or "").strip().lower() != "mla":
        return EMPTY_SLOT
    fields = runtime.value.metadata if runtime.present else ()
    if not bool(entry_value(fields, "latent_moe_dspark_c8_mla").value_or(False)) or bool(entry_value(fields, "raw_eager").value_or(False)):
        return EMPTY_SLOT
    if draft.kv_dtype.strip():
        return EMPTY_SLOT
    arch = _resolve_runtime_arch_family(runtime)
    if arch == "a5":
        return Slot.of(("fp8_e4m3", Slot.of({"mla_kv": {"dtype": "fp8_e4m3"}})))
    if arch == "a3":
        return Slot.of(("int8", EMPTY_SLOT))
    return EMPTY_SLOT


def _draft_cache_model(model: ModelSpec, draft_kind: str, runtime: Slot[Software] = EMPTY_SLOT) -> ModelSpec:
    """Model view carrying the draft's own resolved KV quantization contract."""
    from mindie_agent.sim.catalog.draft import draft_quant, optional_draft_spec

    if not draft_kind or not model.auxiliary.present:
        return model
    draft = optional_draft_spec(model, draft_kind)
    dq = draft_quant(model, draft)
    c8_override = _draft_c8_mla_override(draft, draft_kind, runtime)
    if c8_override.present:
        c8_dt, c8_reps = c8_override.value
        dq = replace(dq, kv_dtype=c8_dt)
        fields = tuple((key, value) for key, value in model.metadata if key not in _TARGET_ONLY_KV_META_KEYS)
        if c8_reps.present:
            fields += (("cache_representations", c8_reps.value),)
        return replace(model, quant=Slot.of(dq), kv_dtype=dq.kv_dtype, metadata=fields)
    target_kv = (model.quant.value.kv_dtype if model.quant.present else "")
    differs = dq.kv_dtype != target_kv
    if not draft.independent_context and model.quant.present and dq == model.quant.value and not differs:
        return model
    fields = model.metadata
    if draft.independent_context or differs:
        fields = tuple((key, value) for key, value in fields if key not in _TARGET_ONLY_KV_META_KEYS)
    return replace(model, quant=Slot.of(dq), kv_dtype=dq.kv_dtype, metadata=fields)


def _draft_cache_parallel(
    model: ModelSpec,
    parallel: ParallelSpec,
    draft_kind: str,
    *,
    interleave: int = DEFAULT_INTERLEAVE,
    block_size: int = 0,
) -> ParallelSpec:
    """Resolve draft parallel placement honoring ``draft.dcp_sharded``."""
    from mindie_agent.sim.catalog.draft import optional_draft_spec

    cp = int(parallel.cp or 1)
    if cp <= 1 or not draft_kind or not model.auxiliary.present:
        return parallel
    draft = optional_draft_spec(model, draft_kind)
    if draft.dcp_sharded is False:
        sharded = False
    elif uses_inherited_draft_cache(model, draft_kind):
        sharded = True
    else:
        page_tokens = max(1, int(block_size or interleave))
        row_bytes = _draft_row_bytes_int(
            model, draft, tp=max(1, int(parallel.tp or 1)),
        )
        sharded = _draft_is_dcp_sharded(
            model, parallel, draft_kind, dcp=cp,
            draft_page=page_tokens * row_bytes,
        )
    if sharded:
        return parallel
    pcp = int(parallel.pcp or 1)
    return ParallelSpec(
        dp=parallel.dp, tp=parallel.tp, ep=parallel.ep, pp=parallel.pp, pcp=parallel.pcp,
        cp_plan="pcp" if pcp > 1 else "none", expert_tp=parallel.expert_tp, expert_dp=parallel.expert_dp,
        pcp_lane_policy=parallel.pcp_lane_policy, rank_table=parallel.rank_table,
        redundant_experts_per_rank=parallel.redundant_experts_per_rank,
        external_dp=parallel.external_dp, linear_sharding=parallel.linear_sharding,
    )


def draft_cache_components(
    model: ModelSpec, parallel: ParallelSpec, *, draft_kind: str, sequence_tokens: int,
    runtime: Slot[Software] = EMPTY_SLOT, rank: Slot[int] = EMPTY_SLOT, capacity_padded: bool = True,
    owner_spans: Slot[Sequence[tuple[int, int]]] = EMPTY_SLOT, query_tokens: Slot[int] = EMPTY_SLOT, phase: str = "decode",
) -> Mapping[str, float]:
    """Draft cache components honoring draft quant, context cap, DCP policy, and ``draft_kv``."""
    from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans

    components: dict[str, float] = {}
    page_block = max(
        ONE, int((runtime.value.kv_block_size if runtime.present else DEFAULT_INTERLEAVE) or DEFAULT_INTERLEAVE))
    interleave = max(ONE, int(cp_interleave(runtime))) if runtime.present else page_block
    eff_seq = _effective_draft_sequence_tokens(model, draft_kind, sequence_tokens, runtime)
    draft_model = _draft_cache_model(model, draft_kind, runtime=runtime)
    draft_parallel = _draft_cache_parallel(
        model, parallel, draft_kind, interleave=interleave, block_size=page_block,
    )
    for plan in draft_layer_plans(model, draft_kind):
        values = layer_cache_components(
            draft_model, plan, draft_parallel, eff_seq, capacity_padded=capacity_padded,
            interleave=interleave, block_size=Slot.of(page_block), rank=rank,
            owner_spans=owner_spans, runtime=runtime,
            query_tokens=query_tokens, phase=phase)
        for name, value in values.items():
            components[f"draft.{name}"] = components.get(f"draft.{name}", ZERO_FLOAT) + float(value)
    components["draft_kv"] = float(math.fsum(
        value for name, value in components.items()
        if not name.endswith(("recurrent_state", "conv_state", "replay_records",
                              "state_transient"))))
    components["draft_state"] = float(math.fsum(
        value for name, value in components.items()
        if name.endswith(("recurrent_state", "conv_state", "replay_records",
                          "state_transient"))))
    return components


_NON_NEURAL_DRAFT_MODES = frozenset({"none", "ngram", "ngram_gpu"})


def _active_draft_kind(model: ModelSpec, runtime: Slot[Software]) -> str:
    """Resolve active neural draft kind strictly from SpeculativeExecutionContract / runtime.

    Non-neural methods (``none``, ``ngram``, ``ngram_gpu``) always return ``""``
    so zero neural draft weights or KV cache are allocated.
    """
    if not model.auxiliary.present or not runtime.present:
        return ""
    aux = model.auxiliary.value
    fields = runtime.value.metadata
    contract = entry_value(fields, "speculative_contract")
    if contract.present:
        method, k_val = _declared_speculative_policy(runtime.value)
        if method in _NON_NEURAL_DRAFT_MODES or k_val <= 0:
            return ""
        return "dspark" if method in BLOCK_DRAFT_METHODS else method
    spine = entry_value(fields, "single_spine").value_or(JsonNull.NULL)
    spec_method = str(entry_value(fields, "spec_method").value_or("") or "").strip().lower()
    if not spec_method and isinstance(spine, dict):
        scen = spine.get("scenario_contract")
        if isinstance(scen, dict):
            pol = scen.get("speculative_policy")
            if isinstance(pol, dict):
                spec_method = str(pol.get("spec_method") or "").strip().lower()
    if spec_method in _NON_NEURAL_DRAFT_MODES:
        return ""
    declared_mode = str(entry_value(fields, "draft_mode").value_or("") or "").strip().lower()
    if declared_mode in _NON_NEURAL_DRAFT_MODES:
        return ""
    if runtime.value.dspark.present and (aux.dspark.present or aux.mtp.present):
        return "dspark"
    if declared_mode:
        if declared_mode in {*BLOCK_DRAFT_METHODS, "verify", "draft_verify"}:
            return "dspark" if (aux.dspark.present or (aux.mtp.present and aux.mtp.value.kind in {"mtp_dspark", "dspark"})) else ""
        return declared_mode if aux.mtp.present else ""
    if spec_method:
        if spec_method in BLOCK_DRAFT_METHODS:
            return "dspark" if (aux.dspark.present or (aux.mtp.present and aux.mtp.value.kind in {"mtp_dspark", "dspark"})) else ""
        return spec_method if aux.mtp.present else ""
    return ""


DCP_ACTIVE_PLANS = frozenset({"dcp", "pcp_dcp"})


def _draft_row_bytes_int(model: ModelSpec, draft: DraftSpec, *, tp: int) -> int:
    """Exact integer KV row width for one draft token on one TP rank."""
    from mindie_agent.sim.catalog.draft import draft_quant

    dq = draft_quant(model, draft)
    kv_dtype = str(dq.kv_dtype)
    if str(draft.attention_kind) == "mla":
        latent = int(draft.kv_lora_rank or 0)
        rope = int(draft.qk_rope_head_dim or 0)
        width = int(draft.kv_cache_elements or (latent + rope))
        draft_plans = tuple(draft.layer_plans or ())
        plan = (
            draft_plans[0]
            if draft_plans and draft_plans[0].attention == "mla"
            else LayerPlan(
                index=0, native_layer_id=0, attention="mla", ffn="none",
                kv_lora_rank=latent, qk_rope_head_dim=rope, kv_cache_elements=width,
            )
        )
        target_kv = (model.quant.value.kv_dtype if model.quant.present else "")
        fields = model.metadata
        if draft.independent_context or kv_dtype != target_kv:
            fields = tuple((key, value) for key, value in fields
                           if key not in (*_TARGET_ONLY_KV_META_KEYS, "mqsmla_kv_mode"))
        draft_model = replace(model, quant=Slot.of(dq), kv_dtype=kv_dtype, metadata=fields)
        return _packed_mla_row_bytes(draft_model, plan)
    width = 2 * int(local_kv_heads(int(draft.num_kv_heads), tp)) * int(draft.head_dim)
    return exact_element_bytes(width, kv_dtype)


def _resolve_draft_spec(model: ModelSpec, draft_kind: str) -> LookupResult[DraftSpec]:
    if not draft_kind or not model.auxiliary.present:
        return LookupResult.miss()
    if str(draft_kind).strip().lower() in {"none", "ngram", "ngram_gpu"}:
        return LookupResult.miss()
    from mindie_agent.sim.catalog.draft import optional_draft_spec
    return LookupResult.hit(optional_draft_spec(model, draft_kind))


def _draft_is_dcp_sharded(
    model: ModelSpec, parallel: ParallelSpec, draft_kind: str, *, dcp: int, draft_page: int,
) -> bool:
    """True iff the draft actually shards its KV across DCP ranks."""
    dcp_deg = int(dcp)
    if draft_page <= 0 or dcp_deg <= 1:
        return False
    result = _resolve_draft_spec(model, draft_kind)
    if not result.found or not result.value.dcp_sharded:
        return False
    draft = result.value
    cp_plan = parallel.cp_plan
    if cp_plan not in DCP_ACTIVE_PLANS:
        return False
    kind = str(draft.attention_kind or "")
    if kind == "mla":
        return True
    if kind == "gqa":
        tp = max(1, int(parallel.tp or 1))
        pcp = max(1, int(parallel.pcp or 1))
        if pcp > 1 and dcp_deg != pcp:
            return False
        kv_heads = max(1, int(draft.num_kv_heads or 1))
        if pcp <= 1:
            domain = tp // kv_heads
        elif tp >= kv_heads:
            domain = (tp // kv_heads) * pcp
        else:
            domain = pcp if kv_heads % tp == 0 else 0
        return bool(domain >= dcp_deg and domain % dcp_deg == 0)
    return False
