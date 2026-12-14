# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Select MLA prolog and attention declarations for a caller."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import DEFAULT_INTERLEAVE
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
    validate_m10_mla_legality,
)
from mindie_agent.sim.prediction.frontend.mla_view_preparation import _is_unabsorbed_mla_prefill
from mindie_agent.sim.prediction.frontend.software_bindings import _OptionField, select
from mindie_agent.sim.prediction.implementation_selection import (
    is_caller_pinned_binding,
)
from mindie_agent.sim.schema.common import ModelingError

from .mla_preprocess_policy import MlaPrologAbiRegistry

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _MixedQuantSupport(Protocol):
        def __call__(
            self, *, views: tuple[RequestView, ...], plan: LayerPlan, parallel: ParallelSpec,
            model: ModelSpec, padded_tokens: int, cores: int | None, topk_present: bool,
            implementation: str, **options: JsonValue,
        ) -> str | None: ...


def _is_kv_consumer(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    kv_slot = runtime.execution_overrides.kv_transfer_config
    if kv_slot.present:
        kv_cfg = kv_slot.value
        if kv_cfg.kv_role:
            return kv_cfg.kv_role == "kv_consumer"
        if kv_cfg.is_kv_consumer.present or kv_cfg.is_kv_producer.present:
            return kv_cfg.is_kv_consumer.value_or(False) and not kv_cfg.is_kv_producer.value_or(False)
    spine = runtime.spine_contract.value if runtime.spine_contract.present else None
    role_val = (
        runtime.stack_context.deployment_role
        or (spine.deployment_mode if spine is not None else "")
        or (spine.eff_role if spine is not None else "")
    )
    return role_val.strip().lower() == "pd_decode"


def _aic_owners(machine: Hardware | None) -> int | None:
    """Declared AIC owner count of the representative shard, or ``None``."""
    dies = tuple((machine.dies if machine is not None else ()) or ())
    return min(die.compute_units for die in dies) if dies else None


def _compressor_native_fusion_active(
    runtime: Software | None, machine: Hardware | None, *,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> bool:
    """Require shipping ABI support for a selected fused compressor."""
    if shipping_available is None or runtime is None or not native_fusion_active(runtime, machine):
        return False
    if select(runtime.kernels.get("lowerings", {}), "compressor") is None:
        return False
    arch = _resolve_arch(runtime, machine)
    return bool(arch and shipping_available(cann_symbols.Compressor, arch))


def _has_static_mla_quant(runtime: Software | None) -> bool:
    return runtime is not None and all(
        runtime.tensor_layouts.get(f"static_act_quant.{r}") == "static_per_tensor"
        for r in ("mla.q_a_proj", "mla.kv_a_proj_with_mqa", "mla.q_b_proj")
    )


def _resolve_automatic_mla_preprocess_mode(
    *,
    runtime: Software | None,
    plan: LayerPlan,
    parallel: ParallelSpec | None,
    model: ModelSpec | None,
    quant: QuantSpec | None,
    views: Sequence[RequestView],
    padded_tokens: int,
    machine: Hardware | None,
    eff_dcp: int = 1,
    is_sparse: bool = False,
    abi_registry: MlaPrologAbiRegistry | None = None,
) -> str:
    """Resolve the 5-branch M1 preprocess mode from runtime/plan/model geometry."""
    from mindie_agent.sim.prediction.frontend.mla_preprocess_policy import (
        resolve_mla_preprocess_mode,
    )

    arch = _resolve_arch(runtime, machine)
    phase_str = "prefill" if any(v.phase == "prefill" for v in views) else "decode"
    q_attn = quant.for_category("attention") if quant is not None else quant
    w_dt = str(
        (q_attn.weight_format if q_attn is not None else "")
        or (quant.weight_format if quant is not None else "")
        or ""
    ).strip().lower()
    act_dt = str(
        (model.activation_dtype if model is not None else "")
        or (q_attn.activation_format if q_attn is not None else "")
        or ""
    ).strip().lower()
    if not w_dt:
        w_dt = act_dt
    if (arch == "A3" and is_sparse and quant is not None and (
            _has_static_mla_quant(runtime)
            or all(quant.format_for(r).lower() == "w8a8" for r in ("mla.q_a", "mla.kv_a", "mla.q_b")))):
        w_dt = "w8a8"
    if not act_dt or not w_dt:
        raise ModelingError("mla_preprocess_dtype_missing")
    mlapo_enabled = (
        runtime.execution_overrides.enable_mlapo.value_or(False)
        if runtime is not None else False
    )
    input_size = (model.hidden_size if model is not None else 0) or None
    num_kv_heads = int((plan.num_kv_heads if plan is not None else 1) or 1)
    num_q_heads = int(plan.num_heads or (model.num_heads if model is not None else 0) or 0)
    qk_nope_dim = int((plan.qk_nope_head_dim if plan is not None else 0) or 0)
    is_kv_consumer = _is_kv_consumer(runtime)
    kv_dt = str((quant.kv_dtype if quant is not None else "") or "").lower()
    return resolve_mla_preprocess_mode(
        arch=arch,
        phase=phase_str,
        num_tokens=int(padded_tokens),
        q_lora_rank=int(plan.q_lora_rank or 0),
        kv_lora_rank=int(plan.kv_lora_rank or 0),
        qk_rope_head_dim=int(plan.qk_rope_head_dim or 0),
        has_rope=bool(plan.mla_do_rope),
        is_sparse_sfa=bool(is_sparse),
        is_kv_consumer=is_kv_consumer,
        dcp_size=int(eff_dcp),
        pcp_size=int((parallel.pcp if parallel is not None else 1) or 1),
        enable_mlapo=native_fusion_active(runtime, machine) and mlapo_enabled and kv_dt != "turboquant_4bit_nc",
        enable_mla_prolog=True,
        qkv_a_gate_fused=plan.mla_qkv_a_gate_fused,
        is_w4a8=("w4a8" in w_dt or "int4" in w_dt or "w4a16" in w_dt),
        is_int8_kv=(kv_dt == "int8"),
        has_kv_scale=True,
        is_strided_kv_cache=runtime is not None and runtime.execution_overrides.is_strided_kv_cache,
        is_draft_model=(str(plan.scope) == "draft"),
        act_dtype=act_dt,
        weight_quant=w_dt,
        input_size=input_size,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        qk_nope_head_dim=qk_nope_dim,
        registry=abi_registry,
    )


_VALID_MLA_STACK_TRACKS = frozenset({"eager", "shipping", "proposed", "target"})


def _select_mla_lowerings(
    runtime: Software | None, plan: LayerPlan, parallel: ParallelSpec, model: ModelSpec,
    quant: QuantSpec, views: tuple[RequestView, ...], padded_tokens: int, machine: Hardware | None,
    *, eff_dcp: int = 1, is_sparse: bool = False,
    cp_interleave_size: int = DEFAULT_INTERLEAVE, sharded_indexer: bool = False,
    abi_registry: MlaPrologAbiRegistry | None = None,
) -> tuple[Selection | None, Selection | None, Selection | None, Selection | None, Selection | None]:
    arch = _resolve_arch(runtime, machine)
    lowerings = runtime.kernels.get("lowerings", {}) if runtime else {}
    ctx = runtime.stack_context if runtime is not None else None
    spine = runtime.spine_contract.value if runtime is not None and runtime.spine_contract.present else None
    exec_pol = (
        runtime.execution_overrides.execution_policy.value
        if runtime is not None and runtime.execution_overrides.execution_policy.present else None
    )
    stack_track = (
        (ctx.stack_track if ctx is not None else "")
        or (spine.stack_track if spine is not None else "")
    ).strip().lower()
    if stack_track and stack_track not in _VALID_MLA_STACK_TRACKS:
        raise ModelingError(f"mla_stack_track_invalid:{stack_track}")
    explicit_non_shipping = bool(
        stack_track in {"eager", "target"}
        or (ctx is not None and ctx.va_recommended_explicit.present and ctx.va_recommended_explicit.value is False)
        or (exec_pol is not None and exec_pol.va_recommended.present and exec_pol.va_recommended.value is False)
    )
    shipping_kpool = bool(
        select(lowerings, "pool_key_indexer") is not None
        or (runtime is not None and runtime.stack_context.va_profile_present)
        or (not explicit_non_shipping and stack_track in {"shipping", "proposed"})
    )
    validate_m10_mla_legality(
        plan=plan,
        eff_dcp=eff_dcp,
        arch=arch,
        quant_kv_dtype=quant.kv_dtype,
        cp_interleave_size=cp_interleave_size,
        sharded_indexer=sharded_indexer,
        enforce_shipping_kpool=shipping_kpool,
    )
    prolog = (select(lowerings, "mla_prolog") if runtime else None)
    auto_prolog = not is_caller_pinned_binding(runtime, "lowerings", "mla_prolog")
    auto_lowerings = runtime.execution_overrides.automatic_lowerings if runtime is not None else ()
    if (prolog is not None and auto_prolog and plan.q_lora_rank
            and _is_unabsorbed_mla_prefill(plan, views, is_sparse=is_sparse)
            and not (runtime is not None and runtime.execution_overrides.is_strided_kv_cache)):
        prolog = None
    elif prolog is not None and "mla_prolog" in auto_lowerings:
        if abi_registry is None:
            abi_registry = default_abi_registry()
        mode_resolved = _resolve_automatic_mla_preprocess_mode(
            runtime=runtime, plan=plan, parallel=parallel, model=model, quant=quant,
            views=views, padded_tokens=padded_tokens, machine=machine,
            eff_dcp=eff_dcp, is_sparse=is_sparse, abi_registry=abi_registry,
        )
        # ``prolog_v3`` / ``prolog_v3_learned_rope_tail`` / A3 static W8A8 ``mlapo``
        # use the ``mla_prolog`` builder; ``strided_kv_adapter`` & ``native_decomposed`` do not.
        if mode_resolved == "mlapo" and arch == "A3":
            prolog = replace(prolog, option_fields=(*prolog.option_fields, _OptionField("mlapo", True)))
        elif mode_resolved not in {"prolog_v3", "prolog_v3_learned_rope_tail"}:
            prolog = None
    elif (prolog is not None and auto_prolog and arch == "A3" and is_sparse and plan.mla_do_rope
            and runtime is not None and native_fusion_active(runtime, machine)
            and str(quant.kv_dtype or "").lower() in {"", "bf16", "bfloat16"} and _has_static_mla_quant(runtime)):
        prolog = replace(prolog, option_fields=(*prolog.option_fields, _OptionField("mlapo", True)))
    if prolog:
        if TYPE_CHECKING:
            assert runtime is not None
        if not plan.q_lora_rank:
            raise ModelingError("mla_prolog_v3_direct_q_unsupported")
        prolog.module.validate(plan=plan, parallel=parallel, model=model, quant=quant,
                               lowering_passes=runtime.lowering_passes, arch=arch, **prolog.options)
    partial_rotary = (select(runtime.kernels.get("lowerings", {}), "v41_rotary")
                      if runtime else None)
    if partial_rotary and plan.mla_do_rope:
        partial_rotary.module.validate(plan, fused_prolog=bool(prolog))
    selected = (select(runtime.kernels.get("lowerings", {}), "mla_decode")
                if runtime and any(view.phase == "decode" for view in views) else None)
    paged = (select(runtime.kernels.get("lowerings", {}), "paged_mla_attention")
             if runtime and plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
             and not plan.index_topk and any(view.phase == "decode" for view in views) else None)
    if paged and selected:
        raise ModelingError("paged_mla_and_mla_decode_bind_the_same_core")
    selected = paged or selected
    mixed_quant = (select(runtime.kernels.get("lowerings", {}), "mqsmla_attention")
                   if runtime and plan.mla_variant == "latent_mqa"
                   and plan.cache_kind == "window_compressed"
                   and any(view.phase in {"decode", "draft"} for view in views) else None)
    if mixed_quant and not sum(int(view.q_len) for view in views):
        # ``dsa_v41`` slices to zero actual tokens and skips the attention call
        # on an idle DP replica; no native binding is claimed without rows.
        mixed_quant = None
    if mixed_quant:
        if TYPE_CHECKING:
            assert runtime is not None
        if "mqsmla_attention" not in auto_lowerings:
            mixed_quant.module.validate(
                views=views, plan=plan, parallel=parallel, model=model,
                padded_tokens=padded_tokens, cores=_aic_owners(machine),
                topk_present=bool(plan.index_topk),
                implementation=mixed_quant.name, **mixed_quant.options)
        else:
            unsupported_reason: _MixedQuantSupport = mixed_quant.module.unsupported_reason
            if unsupported_reason(
                    views=views, plan=plan, parallel=parallel, model=model,
                    padded_tokens=padded_tokens, cores=_aic_owners(machine),
                    topk_present=bool(plan.index_topk),
                    implementation=mixed_quant.name, **mixed_quant.options):
                # A default-installed policy must never turn a supported graph into
                # a planner failure; an explicitly requested binding still must.
                mixed_quant = None
    if selected:
        selected.module.validate(
            views=views, plan=plan, parallel=parallel, model=model, quant=quant,
            padded_tokens=padded_tokens, **selected.options)
    return prolog, partial_rotary, paged, selected, mixed_quant
