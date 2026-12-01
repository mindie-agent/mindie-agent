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
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from mindie_agent.sim.schema.parallel import local_kv_heads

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
    model: Any, draft_kind: str, sequence_tokens: int, runtime: Any = None,
) -> int:
    """Clamp draft sequence length by ``effective_draft_context_cap`` at source."""
    from mindie_agent.sim.catalog.draft import optional_draft_spec
    from mindie_agent.sim.catalog.draft_spec import effective_draft_context_cap

    seq = max(0, int(sequence_tokens))
    if not draft_kind or getattr(model, "auxiliary", None) is None:  # ALLOWED_REFLECT: runtime or catalog view
        return seq
    draft = optional_draft_spec(model, draft_kind)
    cap = effective_draft_context_cap(draft, runtime)
    return min(seq, cap) if cap > 0 else seq


def _resolve_runtime_arch_family(runtime: Any) -> str:
    meta = dict(getattr(runtime, "metadata", ()) or ()) if runtime is not None else {}  # ALLOWED_REFLECT: runtime or catalog view
    raw_arch = str(meta.get("arch_family") or meta.get("device_arch") or "").strip().lower()
    if raw_arch in {"a3", "a5", "a2"}:
        return raw_arch
    spine = meta.get("single_spine")
    if isinstance(spine, Mapping):
        sp_arch = str(spine.get("arch_family") or spine.get("hw_family") or "").strip().lower()
        if sp_arch in {"a3", "a5", "a2"}:
            return sp_arch
    return ""


def _draft_c8_mla_override(draft: Any, draft_kind: str, runtime: Any) -> tuple[str, dict[str, Any] | None] | None:
    if runtime is None or draft_kind != "dspark":
        return None
    if str(getattr(draft, "attention_kind", "") or "").strip().lower() != "mla":  # ALLOWED_REFLECT: runtime or catalog view
        return None
    meta = dict(getattr(runtime, "metadata", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
    if not bool(meta.get("latent_moe_dspark_c8_mla", False)) or bool(meta.get("raw_eager", False)):
        return None
    dq_explicit = getattr(draft, "quant", None)  # ALLOWED_REFLECT: runtime or catalog view
    if dq_explicit is not None and str(getattr(dq_explicit, "kv_dtype", "") or "").strip():  # ALLOWED_REFLECT: runtime or catalog view
        return None
    arch = _resolve_runtime_arch_family(runtime)
    if arch == "a5":
        return "fp8_e4m3", {"mla_kv": {"dtype": "fp8_e4m3"}}
    if arch == "a3":
        return "int8", None
    return None


def _draft_cache_model(model: Any, draft_kind: str, runtime: Any = None) -> Any:
    """Model view carrying the draft's own resolved KV quantization contract."""
    from mindie_agent.sim.catalog.draft import draft_quant, optional_draft_spec

    if not draft_kind or getattr(model, "auxiliary", None) is None:  # ALLOWED_REFLECT: runtime or catalog view
        return model
    draft = optional_draft_spec(model, draft_kind)
    dq = draft_quant(model, draft)
    c8_override = _draft_c8_mla_override(draft, draft_kind, runtime)
    if c8_override is not None:
        c8_dt, c8_reps = c8_override
        dq = replace(dq, kv_dtype=c8_dt)
        meta = dict(getattr(model, "metadata", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
        for key in _TARGET_ONLY_KV_META_KEYS:
            meta.pop(key, None)
        if c8_reps is not None:
            meta["cache_representations"] = c8_reps
        return replace(model, quant=dq, kv_dtype=dq.kv_dtype, metadata=tuple(meta.items()))
    target_kv = getattr(getattr(model, "quant", None), "kv_dtype", "")  # ALLOWED_REFLECT: runtime or catalog view
    differs = dq.kv_dtype != target_kv
    if not draft.independent_context and dq == getattr(model, "quant", None) and not differs:  # ALLOWED_REFLECT: runtime or catalog view
        return model
    meta = dict(getattr(model, "metadata", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
    if draft.independent_context or differs:
        for key in _TARGET_ONLY_KV_META_KEYS:
            meta.pop(key, None)
    return replace(model, quant=dq, kv_dtype=dq.kv_dtype, metadata=tuple(meta.items()))


def _draft_cache_parallel(
    model: Any,
    parallel: Any,
    draft_kind: str,
    *,
    interleave: int = DEFAULT_INTERLEAVE,
    block_size: int | None = None,
) -> Any:
    """Resolve draft parallel placement honoring ``draft.dcp_sharded``."""
    from mindie_agent.sim.catalog.draft import optional_draft_spec

    cp = int(getattr(parallel, "cp", 1) or 1)  # ALLOWED_REFLECT: runtime or catalog view
    if cp <= 1 or not draft_kind or getattr(model, "auxiliary", None) is None:  # ALLOWED_REFLECT: runtime or catalog view
        return parallel
    draft = optional_draft_spec(model, draft_kind)
    if getattr(draft, "dcp_sharded", None) is False:  # ALLOWED_REFLECT: runtime or catalog view
        sharded = False
    elif uses_inherited_draft_cache(model, draft_kind):
        sharded = True
    else:
        page_tokens = max(1, int(block_size if block_size is not None else interleave))
        row_bytes = _draft_row_bytes_int(
            model, draft, tp=max(1, int(getattr(parallel, "tp", 1) or 1)),  # ALLOWED_REFLECT: runtime or catalog view
        )
        sharded = _draft_is_dcp_sharded(
            model, parallel, draft_kind, dcp=cp,
            draft_page=page_tokens * row_bytes,
        )
    if sharded:
        return parallel
    pcp = int(getattr(parallel, "pcp", 1) or 1)  # ALLOWED_REFLECT: runtime or catalog view
    return replace(parallel, cp=1, dcp=1, cp_plan="pcp" if pcp > 1 else "none")


def draft_cache_components(
    model: Any, parallel: Any, *, draft_kind: str, sequence_tokens: int,
    runtime: Any = None, rank: int | None = None, capacity_padded: bool = True,
    owner_spans=None, query_tokens: int | None = None, phase: str = "decode",
) -> Mapping[str, float]:
    """Draft cache components honoring draft quant, context cap, DCP policy, and ``draft_kv``."""
    from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans

    components: dict[str, float] = {}
    page_block = max(
        ONE, int(getattr(runtime, "kv_block_size", DEFAULT_INTERLEAVE) or DEFAULT_INTERLEAVE))  # ALLOWED_REFLECT: runtime or catalog view
    interleave = max(ONE, int(cp_interleave(runtime))) if runtime is not None else page_block
    eff_seq = _effective_draft_sequence_tokens(model, draft_kind, sequence_tokens, runtime)
    draft_model = _draft_cache_model(model, draft_kind, runtime=runtime)
    draft_parallel = _draft_cache_parallel(
        model, parallel, draft_kind, interleave=interleave, block_size=page_block,
    )
    for plan in draft_layer_plans(model, draft_kind):
        values = layer_cache_components(
            draft_model, plan, draft_parallel, eff_seq, capacity_padded=capacity_padded,
            interleave=interleave, block_size=page_block, rank=rank, owner_spans=owner_spans,
            runtime=runtime, query_tokens=query_tokens, phase=phase)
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


def _contract_method_and_count(contract: Any) -> tuple[str, int]:
    if isinstance(contract, Mapping):
        return str(contract.get("spec_method", "")).strip().lower(), int(contract.get("num_speculative_tokens") or 0)
    return contract.spec_method.strip().lower(), contract.num_speculative_tokens


def _active_draft_kind(model: Any, runtime: Any) -> str:
    """Resolve active neural draft kind strictly from SpeculativeExecutionContract / runtime.

    Non-neural methods (``none``, ``ngram``, ``ngram_gpu``) always return ``""``
    so zero neural draft weights or KV cache are allocated.
    """
    aux = getattr(model, "auxiliary", None)  # ALLOWED_REFLECT: runtime or catalog view
    if aux is None or runtime is None:
        return ""
    meta = dict(getattr(runtime, "metadata", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
    contract = getattr(runtime, "speculative_contract", None) or meta.get("speculative_contract")  # ALLOWED_REFLECT: runtime or catalog view
    if contract is not None:
        method, k_val = _contract_method_and_count(contract)
        if method in _NON_NEURAL_DRAFT_MODES or k_val <= 0:
            return ""
        return "dspark" if method in {"dspark", "dflash"} else method
    spine = meta.get("single_spine")
    spec_method = str(meta.get("spec_method") or "").strip().lower()
    if not spec_method and isinstance(spine, Mapping):
        scen = spine.get("scenario_contract")
        if isinstance(scen, Mapping):
            pol = scen.get("speculative_policy")
            if isinstance(pol, Mapping):
                spec_method = str(pol.get("spec_method") or "").strip().lower()
    if spec_method in _NON_NEURAL_DRAFT_MODES:
        return ""
    declared_mode = str(meta.get("draft_mode") or "").strip().lower()
    if declared_mode in _NON_NEURAL_DRAFT_MODES:
        return ""
    if getattr(runtime, "dspark", None) is not None and (aux.dspark is not None or aux.mtp is not None):  # ALLOWED_REFLECT: runtime or catalog view
        return "dspark"
    if declared_mode:
        if declared_mode in {"dspark", "dflash", "verify", "draft_verify"}:
            return "dspark" if (aux.dspark is not None or (aux.mtp is not None and aux.mtp.kind in {"mtp_dspark", "dspark"})) else ""
        return declared_mode if aux.mtp is not None else ""
    if spec_method:
        if spec_method in {"dspark", "dflash"}:
            return "dspark" if (aux.dspark is not None or (aux.mtp is not None and aux.mtp.kind in {"mtp_dspark", "dspark"})) else ""
        return spec_method if aux.mtp is not None else ""
    return ""


DCP_ACTIVE_PLANS = frozenset({"dcp", "pcp_dcp"})


def _draft_row_bytes_int(model: Any, draft: Any, *, tp: int) -> int:
    """Exact integer KV row width for one draft token on one TP rank."""
    from dataclasses import is_dataclass
    from dataclasses import replace as _replace
    from types import SimpleNamespace

    from mindie_agent.sim.catalog.draft import draft_quant

    dq = draft_quant(model, draft)
    kv_dtype = str(dq.kv_dtype)
    if str(getattr(draft, "attention_kind", "")) == "mla":  # ALLOWED_REFLECT: runtime or catalog view
        latent = int(getattr(draft, "kv_lora_rank", 0) or 0)  # ALLOWED_REFLECT: runtime or catalog view
        rope = int(getattr(draft, "qk_rope_head_dim", 0) or 0)  # ALLOWED_REFLECT: runtime or catalog view
        width = int(getattr(draft, "kv_cache_elements", 0) or (latent + rope))  # ALLOWED_REFLECT: runtime or catalog view
        draft_plans = tuple(getattr(draft, "layer_plans", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
        plan = (
            draft_plans[0]
            if draft_plans and getattr(draft_plans[0], "attention", "") == "mla"  # ALLOWED_REFLECT: runtime or catalog view
            else SimpleNamespace(
                index=0, native_layer_id=0, attention="mla",
                kv_lora_rank=latent, qk_rope_head_dim=rope, cache_row_elements=width,
            )
        )
        target_kv = getattr(getattr(model, "quant", None), "kv_dtype", "")  # ALLOWED_REFLECT: runtime or catalog view
        meta = dict(getattr(model, "metadata", ()) or ())  # ALLOWED_REFLECT: runtime or catalog view
        if getattr(draft, "independent_context", False) or kv_dtype != target_kv:  # ALLOWED_REFLECT: runtime or catalog view
            for key in (
                "cache_representations", "layer_cache_representations",
                "kv_cache_tag", "kv_cache_type", "kv_scale_dtype", "mqsmla_kv_mode",
            ):
                meta.pop(key, None)
        draft_model = (
            _replace(model, quant=dq, kv_dtype=kv_dtype, metadata=tuple(meta.items()))
            if is_dataclass(model)
            else SimpleNamespace(quant=dq, kv_dtype=kv_dtype, metadata=tuple(meta.items()), layer_plans=(plan,))
        )
        return _packed_mla_row_bytes(draft_model, plan)
    width = 2 * int(local_kv_heads(int(draft.num_kv_heads), tp)) * int(draft.head_dim)
    return exact_element_bytes(width, kv_dtype)


def _resolve_draft_spec(model: Any, draft_kind: str | None) -> Any | None:
    if not draft_kind or getattr(model, "auxiliary", None) is None:  # ALLOWED_REFLECT: runtime or catalog view
        return None
    if str(draft_kind).strip().lower() in {"none", "ngram", "ngram_gpu"}:
        return None
    from mindie_agent.sim.catalog.draft import optional_draft_spec
    return optional_draft_spec(model, draft_kind)


def _draft_is_dcp_sharded(
    model: Any, parallel: Any, draft_kind: str | None, *, dcp: int, draft_page: int,
) -> bool:
    """True iff the draft actually shards its KV across DCP ranks."""
    dcp_deg = int(dcp)
    if draft_page <= 0 or dcp_deg <= 1:
        return False
    draft = _resolve_draft_spec(model, draft_kind)
    if draft is None or not bool(getattr(draft, "dcp_sharded", False)):  # ALLOWED_REFLECT: runtime or catalog view
        return False
    cp_plan = str(getattr(parallel, "cp_plan", "dcp") or "dcp")  # ALLOWED_REFLECT: runtime or catalog view
    if cp_plan not in DCP_ACTIVE_PLANS:
        return False
    kind = str(getattr(draft, "attention_kind", "") or "")  # ALLOWED_REFLECT: runtime or catalog view
    if kind == "mla":
        return True
    if kind == "gqa":
        tp = max(1, int(getattr(parallel, "tp", 1) or 1))  # ALLOWED_REFLECT: runtime or catalog view
        pcp = max(1, int(getattr(parallel, "pcp", 1) or 1))  # ALLOWED_REFLECT: runtime or catalog view
        if pcp > 1 and dcp_deg != pcp:
            return False
        kv_heads = max(1, int(getattr(draft, "num_kv_heads", 1) or 1))  # ALLOWED_REFLECT: runtime or catalog view
        if pcp <= 1:
            domain = tp // kv_heads
        elif tp >= kv_heads:
            domain = (tp // kv_heads) * pcp
        else:
            domain = pcp if kv_heads % tp == 0 else 0
        return bool(domain >= dcp_deg and domain % dcp_deg == 0)
    return False
