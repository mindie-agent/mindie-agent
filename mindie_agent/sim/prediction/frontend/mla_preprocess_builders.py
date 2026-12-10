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
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import DEFAULT_INTERLEAVE
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
    validate_m10_mla_legality,
)
from mindie_agent.sim.prediction.frontend.mla_view_preparation import _is_unabsorbed_mla_prefill
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.implementation_selection import (
    is_automatic_lowering,
    is_caller_pinned_binding,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import is_wire_null, normalize_json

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


def _configuration_record(value: JsonValue, name: str) -> JsonObject:
    if is_wire_null(value):
        return {}
    if isinstance(value, dict):
        return value
    normalized = normalize_json(value)
    if isinstance(normalized, dict):
        return normalized
    if isinstance(normalized, list):
        fields: JsonObject = {}
        for pair in normalized:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ModelingError(f"operator_record_expected:{name}")
            fields[pair[0]] = pair[1]
        return fields
    raise ModelingError(f"operator_record_expected:{name}")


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
    entries = runtime.metadata if runtime is not None else ()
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
    if (arch == "A3" and is_sparse and quant is not None
            and all(quant.format_for(role).lower() == "w8a8" for role in ("mla.q_a", "mla.kv_a", "mla.q_b"))):
        w_dt = "w8a8"
    if not act_dt or not w_dt:
        raise ModelingError("mla_preprocess_dtype_missing")
    stack_extra = _configuration_record(
        declared_field(entries, "stack_extra_config").value_or(JsonNull.NULL), "stack_extra_config",
    )
    mlapo_enabled = declared_field(entries, "enable_mlapo").value_or(bool(stack_extra.get("enable_mlapo")))
    raw_input_size = declared_field(entries, "fused_qkv_a_input_size").value_or(JsonNull.NULL)
    if is_wire_null(raw_input_size):
        raw_input_size = 0
    elif not (isinstance(raw_input_size, int)
              or isinstance(raw_input_size, float) and raw_input_size.is_integer()):
        raise ModelingError("operator_integer_expected:fused_qkv_a_input_size")
    input_size = int(raw_input_size) or (model.hidden_size if model is not None else 0) or None
    num_kv_heads = int((plan.num_kv_heads if plan is not None else 1) or 1)
    num_q_heads = int(plan.num_heads or (model.num_heads if model is not None else 0) or 0)
    qk_nope_dim = int((plan.qk_nope_head_dim if plan is not None else 0) or 0)
    kv_consumer = declared_field(entries, "is_kv_consumer").value_or(JsonNull.NULL)
    if not is_wire_null(kv_consumer):
        is_kv_consumer = bool(kv_consumer)
    else:
        kv_cfg = _configuration_record(
            declared_field(entries, "kv_transfer_config").value_or(JsonNull.NULL), "kv_transfer_config",
        )
        has_kv_role = not is_wire_null(kv_cfg.get("kv_role", JsonNull.NULL))
        kv_explicit = (
            has_kv_role
            or "is_kv_consumer" in kv_cfg
            or "is_kv_producer" in kv_cfg
        )
        if kv_explicit:
            kv_role = kv_cfg.get("kv_role", JsonNull.NULL)
            if has_kv_role and not isinstance(kv_role, str):
                raise ModelingError("operator_text_expected:kv_role")
            is_kv_consumer = (
                kv_role == "kv_consumer"
                if has_kv_role
                else bool(kv_cfg.get("is_kv_consumer", False) and not kv_cfg.get("is_kv_producer", False))
            )
        else:
            single_spine = _configuration_record(declared_field(entries, "single_spine").value_or(JsonNull.NULL), "single_spine")
            role_val = (
                declared_field(entries, "deployment_role").value_or("")
                or declared_field(entries, "role").value_or("")
                or single_spine.get("deployment_mode")
                or single_spine.get("role")
                or ""
            )
            is_kv_consumer = str(role_val).strip().lower() == "pd_decode"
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
        enable_mlapo=native_fusion_active(runtime, machine) and bool(mlapo_enabled),
        enable_mla_prolog=True,
        qkv_a_gate_fused=plan.mla_qkv_a_gate_fused,
        is_w4a8=("w4a8" in w_dt or "int4" in w_dt or "w4a16" in w_dt),
        is_int8_kv=(str((quant.kv_dtype if quant is not None else "") or "").lower() == "int8"),
        has_kv_scale=bool(declared_field(entries, "has_kv_scale").value_or(True)),
        is_strided_kv_cache=bool(declared_field(entries, "is_strided_kv_cache").value_or(False)),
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
    entries = runtime.metadata if runtime is not None else ()
    exec_pol = _configuration_record(declared_field(entries, "execution_policy").value_or(JsonNull.NULL), "execution_policy")
    single_spine = _configuration_record(declared_field(entries, "single_spine").value_or(JsonNull.NULL), "single_spine")
    stack_track = str(
        declared_field(entries, "stack_track").value_or("") or single_spine.get("stack_track") or ""
    ).strip().lower()
    if stack_track and stack_track not in _VALID_MLA_STACK_TRACKS:
        raise ModelingError(f"mla_stack_track_invalid:{stack_track}")
    explicit_non_shipping = bool(
        stack_track in {"eager", "target"}
        or declared_field(entries, "va_recommended").value_or(True) is False
        or exec_pol.get("va_recommended") is False
    )
    shipping_kpool = bool(
        select(lowerings, "pool_key_indexer") is not None
        or declared_field(entries, "va_profile").value_or(False)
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
    automatic_lowering: Callable[[tuple[tuple[str, JsonValue], ...], str], bool] = is_automatic_lowering
    if (prolog is not None and auto_prolog and plan.q_lora_rank
            and _is_unabsorbed_mla_prefill(plan, views, is_sparse=is_sparse)
            and not bool(declared_field(entries, "is_strided_kv_cache").value_or(False))):
        prolog = None
    elif prolog is not None and automatic_lowering((runtime.metadata if runtime is not None else ()), "mla_prolog"):
        if abi_registry is None:
            abi_registry = default_abi_registry()
        mode_resolved = _resolve_automatic_mla_preprocess_mode(
            runtime=runtime, plan=plan, parallel=parallel, model=model, quant=quant,
            views=views, padded_tokens=padded_tokens, machine=machine,
            eff_dcp=eff_dcp, is_sparse=is_sparse, abi_registry=abi_registry,
        )
        # Only ``prolog_v3`` / ``prolog_v3_learned_rope_tail`` use ``vllm_ascend_mla_prolog_v3``.
        # ``mlapo``, ``strided_kv_adapter``, and ``native_decomposed`` MUST NOT retain prolog_v3.
        if mode_resolved not in {"prolog_v3", "prolog_v3_learned_rope_tail"}:
            prolog = None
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
        if not automatic_lowering(runtime.metadata, "mqsmla_attention"):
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
