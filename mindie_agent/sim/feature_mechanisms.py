# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Optimization mechanism registry, stack profiles, software stack registry and 4-track waterfall.

[Role] Own optimization mechanism declarations, structural applicability rules,
  and canonical 4-track (eager -> shipping -> proposed -> target) contracts.
[Invariants] Mechanisms apply strictly by model/hardware structural capability,
  never by hardcoded model names (AG014). Zero legacy track wire aliases, zero
  silent ModelingError swallows, zero model-keyed stack defaults.
[Timeouts & Locks] Bounded JSON manifest reads (< 50 MiB); delegates step
  evaluation to canonical Engine; no locks.
[Side-Effect Policy] Pure planning and read-only simulation; returns new frozen
  ``ResolvedBase`` and ``Case`` records."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    SupportsInt,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.catalog.context_parallel import is_v41_replicated_cache_model
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family as _normalize_family_name
from mindie_agent.sim.ir.linear_sharding import MeshTopology, PerLinearShardingPolicy, WidthExpr
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, _text
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.defaults import (
    DEFAULT_WATERFALL_CONTEXT as DEFAULT_WATERFALL_CONTEXT,
)
from mindie_agent.sim.schema.defaults import (
    DEFAULT_WATERFALL_SEQUENCES as DEFAULT_WATERFALL_SEQUENCES,
)
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import parse_json, project_json
from mindie_agent.sim.schema.model import ModelSpec as ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec as QuantSpec
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import (
    ParallelSpec,
    right_padded_sequence_parallel,
    validate_right_padded_sequence_parallel,
)
from mindie_agent.sim.schema.stack_contracts import (
    MANIFEST_BINDING_STATES,
    ManifestBinding,
    StackValue,
    _eval_capability_predicate,
)
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan as RuntimeQuantPlan
from mindie_agent.sim.schema.stack_contracts import WorkloadDomain as WorkloadDomain

if TYPE_CHECKING:
    from mindie_agent.sim.schema.stack_contracts import ManifestBindingState


# These Python payloads also carry tuples, read-only mappings and native None.
_WireValue: TypeAlias = "JsonNull | bool | int | float | str | bytes | Mapping[str, _WireValue] | Sequence[_WireValue] | None"
_WireRecord: TypeAlias = dict[str, _WireValue]
_OptionValue: TypeAlias = "_WireValue | PerLinearShardingPolicy | MeshTopology"
_Item = TypeVar("_Item")


def _is_wire_dict(value: _OptionValue) -> TypeGuard[_WireRecord]:
    return isinstance(value, dict)


def _wire_record(value: _WireValue, *, method: str = "get") -> Mapping[str, _WireValue]:
    if isinstance(value, Mapping):
        return value
    raise AttributeError(f"'{type(value).__name__}' object has no attribute {method!r}")


def _wire_items(value: Iterable[_Item] | JsonNull | int | float | None) -> Iterable[_Item]:
    if isinstance(value, Iterable):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _copy_wire_record(value: _WireValue) -> _WireRecord:
    if isinstance(value, Mapping):
        return dict(value)
    pairs: _WireRecord = {}
    for index, item in enumerate(_wire_items(value)):
        try:
            pair = tuple(_wire_items(item))
        except TypeError:
            raise TypeError(f"cannot convert dictionary update sequence element #{index} to a sequence") from None
        if len(pair) != 2:
            raise ValueError(f"dictionary update sequence element #{index} has length {len(pair)}; 2 is required")
        key, entry = pair
        if not isinstance(key, str):
            raise TypeError(f"wire record key must be a string: {key!r}")
        pairs[key] = entry
    return pairs


def _runtime_metadata(runtime: Mapping[str, _WireValue]) -> _WireRecord:
    return _copy_wire_record(runtime.get("metadata") or ())


def _normalization_facts(facts: Mapping[str, JsonValue]) -> Mapping[str, _WireValue]:
    return _wire_record(facts.get("normalization") or {})


def _wire_int(value: _OptionValue) -> int:
    if isinstance(value, (str, bytes, bytearray, memoryview, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _wire_float(value: _WireValue) -> float:
    if isinstance(value, (str, bytes, bytearray, memoryview, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


MX_SCALE_GROUP_SIZE = 32
MSA_MIN_BLOCK_SIZE = 64
FUSED_MC2_ROUTED_MODE = 2
FUSED_MC2_SHARED_MODE = 3
QSA_MROPE_DECODE_MAX_ROWS = 64
TEXT_GATED_RESIDUAL_MIN_ROWS = 513
QUANTIZED_ALLREDUCE_MAX_WORLD = 8

MXFP_EXPERT_WEIGHT_FORMATS = frozenset({"mxfp4", "mxfp8", "fp4_e2m1"})

PASS_PRIORITY_ORDER: tuple[str, ...] = (
    "activation_quantization",
    "norm_quant",
    "residual_norm",
    "moe_tail_residual",
    "mhc_boundary_pr",
    "mhc_boundary_ideal",
    "indexer_online_topk",
    "qkv_norm_rope",
    "kda_in_kernel_l2norm",
    "gdn_projection_overlap",
    "activation_quant",
    "gmm_swiglu_quant",
    "tp_mc2_overlap",
)


def _append_passes(runtime_dict: _WireRecord, *names: str) -> None:
    current = list(_wire_items(runtime_dict.get("lowering_passes") or ()))
    for name in names:
        if name not in current:
            current.append(name)
    order: Mapping[_WireValue, int] = {name: idx for idx, name in enumerate(PASS_PRIORITY_ORDER)}

    def priority(item: _WireValue) -> int:
        return order.get(item, len(PASS_PRIORITY_ORDER))

    current.sort(key=priority)
    runtime_dict["lowering_passes"] = current


def _set_lowering(runtime_dict: _WireRecord, selector: str, binding: JsonValue) -> None:
    kernels = _copy_wire_record(runtime_dict.get("kernels") or ())
    lowerings = _copy_wire_record(kernels.get("lowerings") or ())
    lowerings.setdefault(selector, binding)
    kernels["lowerings"] = lowerings
    runtime_dict["kernels"] = kernels


def _declare_recipe_intent(runtime: _WireRecord, selector: str, binding: JsonValue) -> None:
    runtime_fields = _runtime_metadata(runtime)
    intents = _copy_wire_record(runtime_fields.get("mechanism_lowering_intents") or ())
    intents.setdefault(selector, binding)
    _update_meta(runtime, mechanism_lowering_intents=intents)


def _set_layout_strided(runtime_dict: _WireRecord, consumer: str, *args: str) -> None:
    layouts = _copy_wire_record(runtime_dict.get("tensor_layouts") or ())
    entry = _copy_wire_record(layouts.get(consumer) or ())
    for arg in args:
        entry.setdefault(arg, "strided")
    layouts[consumer] = entry
    runtime_dict["tensor_layouts"] = layouts


def _has_quant_activations(model: ModelSpec) -> bool:
    return (model.quant.present
            and str(model.quant.value.activation_format) != str(model.activation_dtype))


def _has_quant_moe_activations(model: ModelSpec) -> bool:
    """True when model activations or routed-expert overrides are quantized."""
    if _has_quant_activations(model):
        return True
    if not model.quant.present:
        return False
    q = model.quant.value
    for category, override in (q.category_overrides or ()):
        if "routed_expert" not in str(category):
            continue
        if _is_wire_dict(override):
            act_fmt = str(override.get("activation_format") or "")
            if act_fmt and act_fmt != str(model.activation_dtype):
                return True
    return False


def _apply_mhc_fusion_overlap(rt: _WireRecord, ctx: MechanismContext) -> None:
    existing_raw = list(_wire_items(rt.get("lowering_passes") or ()))
    unbounded = (
        bool(ctx.options.get("unbounded_rows", False))
        or "mhc_boundary_ideal" in existing_raw
    )
    pass_name = "mhc_boundary_ideal" if unbounded else "mhc_boundary_pr"
    # Upgrade PR-bounded pass to ideal pass cleanly and never downgrade ideal -> PR.
    existing = [p for p in existing_raw
                if p not in {"mhc_boundary_pr", "mhc_boundary_ideal"}]
    rt["lowering_passes"] = existing
    _append_passes(rt, pass_name)


SHIPPING_MEGAMOE_SUPPORTED_ACTIVATIONS: frozenset[str] = frozenset({
    "swiglu", "silu", "gelu",
})


def _model_supports_shipping_megamoe_activation(ctx: MechanismContext) -> bool:
    if bool((ctx.options or {}).get("allow_extended_activation_abi", False)):
        return True
    moe_plans = [p for p in ctx.model.layer_plans if p.ffn == "moe"]
    if not moe_plans:
        return False
    return all(
        str(p.ffn_activation or "silu").strip().lower()
        in SHIPPING_MEGAMOE_SUPPORTED_ACTIVATIONS
        and float(p.swiglu_alpha or 1.0) == 1.0
        and float(p.swiglu_beta or 0.0) == 0.0
        for p in moe_plans
    )


def _fused_mc2_disabled(ctx: MechanismContext) -> bool:
    return (ctx.options or {}).get("enable_fused_mc2") == 0


def _fused_mc2_explicitly_disabled(rt: Mapping[str, _WireValue], ctx: MechanismContext) -> bool:
    runtime_fields = _wire_record(rt.get("metadata") or {})
    return runtime_fields.get("fused_dispatch_level") == 0 or _fused_mc2_disabled(ctx)


def _apply_tp_mc2_overlap(rt: _WireRecord, ctx: MechanismContext) -> None:
    if _fused_mc2_explicitly_disabled(rt, ctx):
        return
    _update_meta(rt, tp_mc2_overlap=True)
    if ctx.arch == "a5" and (
        int(ctx.parallel.get("tp", 1) or 1) > 1 or _has_any_local_tp(ctx)
    ):
        _append_passes(rt, "tp_mc2_overlap")


def _apply_shared_expert_overlap(rt: _WireRecord, ctx: MechanismContext) -> None:
    field = "multistream_overlap_shared_expert"
    runtime_fields = _runtime_metadata(rt)
    override: Override[bool] = next((
        Override.of(value) for value in (rt.get(field), runtime_fields.get(field))
        if isinstance(value, bool)
    ), Override())
    excluded = ctx.options.get("exclude_optimizations")
    if isinstance(excluded, Sequence) and "shared_expert_multistream_overlap" in excluded:
        override = Override.of(False)
    if override.specified:
        rt[field] = runtime_fields[field] = override.value
    elif field not in ctx.caller_explicit and "ep" in ctx.parallel and int(ctx.parallel["ep"]) > 1:
        rt[field] = runtime_fields[field] = True
    else:
        return
    rt["metadata"] = runtime_fields


def _is_mxfp_moe(ctx: MechanismContext) -> bool:
    if not ctx.model.quant.present:
        return False
    q = ctx.model.quant.value
    expert_fmt = str(q.expert_weight_format or "").lower()
    weight_fmt = str(q.weight_format or "").lower()
    if expert_fmt in MXFP_EXPERT_WEIGHT_FORMATS or weight_fmt in MXFP_EXPERT_WEIGHT_FORMATS:
        return True
    overrides: Sequence[tuple[str, _WireValue]] = q.category_overrides
    for _, fields in overrides or ():
        if isinstance(fields, str):
            fmt = fields.lower()
        elif isinstance(fields, Mapping):
            fmt = str(_wire_record(fields).get("weight_format") or "").lower()
        elif isinstance(fields, (tuple, list)):
            fmt = str(_copy_wire_record(fields).get("weight_format") or "").lower()
        else:
            fmt = ""
        if fmt in MXFP_EXPERT_WEIGHT_FORMATS:
            return True
    return (
        q.activation_format == "fp8_e4m3"
        and q.activation_group_size == MX_SCALE_GROUP_SIZE
        and q.activation_scale_format in {"fp8_e8m0", "e8m0"}
    )


def _update_meta(rt: _WireRecord, **entries: _WireValue) -> _WireRecord:
    runtime_fields = _runtime_metadata(rt)
    runtime_fields.update(entries)
    rt["metadata"] = runtime_fields
    return runtime_fields


def _has_unit_offset_norm(model: ModelSpec) -> bool:
    normalization = _normalization_facts(dict(model.catalog_facts))
    return bool(normalization.get("norm_weight_offset", 0.0)) or any(
        bool(plan.norm_unit_offset) for plan in model.layer_plans
    )


def is_moe_only_sp_model(model: ModelSpec) -> bool:
    """Return True for pure standard-GQA MoE models whose SP is scoped to MoE only."""
    attns = {plan.attention for plan in model.layer_plans}
    return (
        any(plan.ffn == "moe" for plan in model.layer_plans)
        and attns == {"gqa"}
        and not _has_unit_offset_norm(model)
        and not any(plan.q_output_gate or plan.indexer for plan in model.layer_plans)
    )


def _tp_mc2_structurally_excluded(ctx: MechanismContext) -> bool:
    plans = ctx.model.layer_plans
    if any(plan.attention == "kda" for plan in plans):
        return True
    if any(int(plan.hc_lowrank or 0) > 0 for plan in plans) and any(
        plan.attention == "gdn" for plan in plans
    ):
        return True
    return (
        ctx.arch == "a5"
        and any(plan.ffn == "moe" for plan in plans)
        and not _has_quant_activations(ctx.model)
    )


def _is_nightly_unfused_full_rope_gqa(ctx: MechanismContext) -> bool:
    """NIGHTLY vllm-ascend keeps QK-norm + RoPE unfused on pure full-RoPE GQA."""
    rev = str(
        ctx.options.get("stack_revision") or ctx.options.get("stack_version") or ""
    ).strip().lower()
    if "nightly" not in rev:
        return False
    normalization = _normalization_facts(dict(ctx.model.catalog_facts))
    if normalization.get("v_norm"):
        return False
    plans = ctx.model.layer_plans
    return bool(plans) and all(
        plan.attention == "gqa"
        and plan.qk_norm
        and not plan.v_norm
        and not plan.q_output_gate
        and int(plan.qk_nope_head_dim or 0) == 0
        and int(plan.qk_rope_head_dim or 0) > 0
        for plan in plans
    )


def _apply_torch_compile_support(rt: _WireRecord, ctx: MechanismContext) -> None:
    if "enable_torch_compile" in ctx.caller_explicit:
        return
    rt["enable_torch_compile"] = True
    runtime_fields = _runtime_metadata(rt)
    runtime_fields["enable_torch_compile"] = True
    policy = _copy_wire_record(runtime_fields.get("execution_policy") or ())
    policy["enable_torch_compile"] = True
    runtime_fields["execution_policy"] = policy
    rt["metadata"] = runtime_fields
    if _has_quant_activations(ctx.model):
        if _has_unit_offset_norm(ctx.model):
            _append_passes(rt, "activation_quantization")
        else:
            _append_passes(rt, "activation_quantization", "norm_quant")


def _apply_fp32_residual_norm(rt: _WireRecord, ctx: MechanismContext) -> None:
    if _has_quant_activations(ctx.model):
        _append_passes(rt, "activation_quantization", "norm_quant")
    _append_passes(rt, "residual_norm")


def _apply_gdn_chunk32(rt: _WireRecord, ctx: MechanismContext) -> None:
    tp = int(ctx.parallel.get("tp", 1))
    if not _gdn_composite_supported(ctx.model, tp):
        return
    policy = _copy_wire_record(rt.get("attention_policy") or ())
    policy["recurrent_chunk"] = GDN_CHUNK32_TOKENS
    rt["attention_policy"] = policy
    _set_lowering(rt, "gdn_prefill", "gdn_prefill_arch35")


def _ep_within_ub_domain(ctx: MechanismContext) -> bool:
    ep = int(ctx.parallel.get("ep", 1))
    rpn = _wire_int((ctx.options or {}).get("ranks_per_node", 0) or 0)
    return ep > 1 and (rpn <= 0 or ep <= rpn)


def _cann_megamoe_routed_only(model: ModelSpec) -> bool:
    return any(
        p.ffn == "moe"
        and (
            p.expert_latent_size > 0
            or p.ffn_activation == "situ"
            or bool(p.shared_expert_gate)
            or int(p.num_shared_experts or 0) <= 0
        )
        for p in model.layer_plans
    )


def _has_dspark_mla_draft(model: ModelSpec) -> bool:
    dspark = model.auxiliary.value.dspark if model.auxiliary.present else EMPTY_SLOT
    return dspark.present and str(dspark.value.attention_kind or "").strip().lower() == "mla"


def _apply_cann_megamoe(rt: _WireRecord, ctx: MechanismContext) -> None:
    if ctx.arch.lower() == "a5" or "moe_comm_mode" in ctx.caller_explicit or "enable_fused_mc2" in ctx.caller_explicit:
        return
    if _fused_mc2_explicitly_disabled(rt, ctx):
        return
    if not _model_supports_shipping_megamoe_activation(ctx):
        return
    if not _ep_within_ub_domain(ctx):
        return
    if int(ctx.parallel.get("redundant_experts_per_rank", 0) or 0) > 0:
        return
    routed_only = _cann_megamoe_routed_only(ctx.model)
    default_mode = FUSED_MC2_ROUTED_MODE if routed_only else FUSED_MC2_SHARED_MODE
    raw_level = _wire_int(ctx.options.get("enable_fused_mc2", default_mode))
    level = min(raw_level, FUSED_MC2_ROUTED_MODE) if routed_only else raw_level
    _update_meta(
        rt,
        moe_comm_mode="dynamic",
        moe_mega_moe_supported=1,
        arch_family=ctx.arch.upper(),
        fused_dispatch_level=level,
    )


def _apply_csa2_indexer_epilogue(rt: _WireRecord, _ctx: MechanismContext) -> None:
    _declare_recipe_intent(rt, "compressor", "cann_indexer_compressor")
    _update_meta(rt, csa2_epilogue_engram_overlap=True)


def _apply_latent_moe_dspark_c8(rt: _WireRecord, ctx: MechanismContext) -> None:
    _apply_shared_expert_overlap(rt, ctx)
    _update_meta(rt, latent_moe_dspark_c8_mla=True)






def _has_any_local_tp(ctx: MechanismContext) -> bool:
    policy = ctx.options.get("sharding_policy")
    mesh = ctx.options.get("mesh_topology")
    if isinstance(policy, PerLinearShardingPolicy) and isinstance(mesh, MeshTopology):
        return any(
            (width.resolve(mesh) if isinstance(width, WidthExpr) else width) > 1
            for rule in policy.rules for partition in rule.weight_partitions
            for width in (partition.shard_width,)
        )
    return bool(ParallelSpec.from_mapping(ctx.parallel).linear_sharding.placements)


def _apply_pcp_decode_request_sharding(rt: _WireRecord, ctx: MechanismContext) -> None:
    parallel = _copy_wire_record(rt.get("parallel") or ctx.parallel)
    parallel.setdefault("pcp_lane_policy", "shard_decode_requests")
    rt["parallel"] = parallel
    _update_meta(rt, pcp_decode_request_sharding=True)


def _quantized_allreduce_opted_in(options: Mapping[str, _OptionValue]) -> bool:
    if (
        _is_wire_dict(config := options.get("quantized_all_reduce_config"))
        and "enable" in config
        and str(config["enable"]).strip().lower() in {"false", "0", "no", "off", ""}
    ):
        return False
    return bool(
        options.get("explicit_opt_in")
        or options.get("quantized_allreduce")
        or (_is_wire_dict(config := options.get("quantized_all_reduce_config")) and config.get("enable", False))
    )


def _parallel_cp_mechanisms() -> tuple[OptimizationMechanism, ...]:
    """Generalized Parallelism, Context-Parallel (DCP/PCP), and Local-TP mechanisms."""
    return (
        OptimizationMechanism(
            id="universal_dcp_query_gather", category="context_parallel",
            phases=("decode",),
            summary="Universal Q AllGather across DCP/TP/DP cohort conserving 100% attention FLOPs",
            eligible=lambda ctx: (
                int(ctx.parallel.get("cp", ctx.parallel.get("dcp", 1)) or 1) > 1
                and any(p.attention in {"mla", "gqa"} for p in ctx.model.layer_plans)
            ),
            apply=lambda rt, _ctx: _update_meta(rt, universal_dcp_query_gather=True),
        ),
        OptimizationMechanism(
            id="sfa_dcp_sharded_indexer", category="context_parallel",
            phases=("decode",),
            summary="Optional DCP-sharded LightningIndexer KV cache reducing indexer HBM by 1/dcp",
            eligible=lambda ctx: (
                int(ctx.parallel.get("cp", ctx.parallel.get("dcp", 1)) or 1) > 1
                and any(p.attention == "mla" and p.indexer for p in ctx.model.layer_plans)
            ),
            apply=lambda rt, _ctx: _update_meta(rt, enable_sfa_dcp_sharded_indexer=True),
        ),
        OptimizationMechanism(
            id="local_projection_tp", category="parallelism",
            phases=("prefill", "decode"),
            summary="Composable per-sublayer Local-TP across Q/O/linear/MLP/shared-expert/lm_head",
            eligible=lambda ctx: _has_any_local_tp(ctx),
            apply=lambda rt, _ctx: _update_meta(rt, local_projection_tp_active=True),
        ),
        OptimizationMechanism(
            id="pcp_o_proj_weight_sharding", category="context_parallel",
            phases=("prefill", "decode"),
            summary="Shard o_proj weights across PCP ranks with async weight AllGather on cp_weight_stream",
            eligible=lambda ctx: (
                int(ctx.parallel.get("pcp", 1) or 1) > 1
                and any(p.attention in {"mla", "gqa"} for p in ctx.model.layer_plans)
            ),
            apply=lambda rt, ctx: _update_meta(
                rt,
                pcp_o_proj_weight_sharding_supported=True,
                **({"enable_pcp_o_proj_weight_sharding": True}
                   if ctx.options.get("enable_pcp_o_proj_weight_sharding") else {}),
            ),
        ),
        OptimizationMechanism(
            id="pcp_decode_request_sharding", category="context_parallel",
            phases=("decode",),
            summary="Shard independent decode requests across PCP lanes when DCP=1",
            eligible=lambda ctx: (
                int(ctx.parallel.get("pcp", 1) or 1) > 1
                and int(ctx.parallel.get("cp", ctx.parallel.get("dcp", 1)) or 1) == 1
            ),
            apply=_apply_pcp_decode_request_sharding,
        ),
        OptimizationMechanism(
            id="kda_pcp_head_sharding", category="context_parallel",
            phases=("prefill", "decode"),
            summary="Shard KDA recurrent heads across TP*PCP with prefill sequence-to-head AllGather/Scatter",
            eligible=lambda ctx: (
                int(ctx.parallel.get("pcp", 1) or 1) > 1
                and any(p.attention == "kda" for p in ctx.model.layer_plans)
            ),
            apply=lambda rt, _ctx: _update_meta(rt, kda_pcp_head_sharding=True),
        ),
        OptimizationMechanism(
            id="pcp_w8a8_quantized_allgather", category="context_parallel",
            phases=("prefill", "decode"),
            summary="INT8/FP8 quantized PCP activation AllGather halving inter-rank wire volume",
            eligible=lambda ctx: (
                int(ctx.parallel.get("pcp", 1) or 1) > 1
                and _has_quant_activations(ctx.model)
            ),
            apply=lambda rt, _ctx: _update_meta(rt, pcp_w8a8_quantized_allgather=True),
        ),
        OptimizationMechanism(
            id="quantized_allreduce", category="parallelism",
            phases=("prefill", "decode"),
            summary="Opt-in INT8 quantized TP AllReduce on A2 (BF16, 2<=TP<=8, >=16M elems)",
            eligible=lambda ctx: (
                ctx.arch == "a2"
                and 1 < int(ctx.parallel.get("tp", 1) or 1) <= QUANTIZED_ALLREDUCE_MAX_WORLD
                and str(ctx.model.activation_dtype).strip().lower() in {"bf16", "bfloat16"}
                and _quantized_allreduce_opted_in(ctx.options)
            ),
            apply=lambda rt, _ctx: _update_meta(rt, quantized_allreduce=True),
        ),
        OptimizationMechanism(
            id="dsv41_pcp_c2_ring_gather", category="context_parallel",
            phases=("prefill",),
            summary="V4.1 PCP C2 ring-tail compressor boundary gather and restore unpermute",
            eligible=lambda ctx: (
                int(ctx.parallel.get("pcp", 1) or 1) > 1
                and any(
                    p.cache_kind == "window_compressed" and p.compressor_kind == "gated_ring"
                    for p in ctx.model.layer_plans
                )
            ),
            apply=lambda rt, _ctx: _update_meta(rt, dsv41_pcp_c2_ring_gather=True),
        ),
    )


def _source_attention_and_moe_mechanisms() -> tuple[OptimizationMechanism, ...]:
    """Attention, indexer, recurrent, and MoE mechanisms in registration order."""
    return (
        OptimizationMechanism(
            id="tp_mc2_overlap", category="parallelism", phases=("prefill", "decode"),
            summary="AllGatherMatmulV2 + MatmulReduceScatterV2 overlapping TP collectives with Cube GEMMs",
            eligible=lambda ctx: (
                (int(ctx.parallel.get("tp", 1) or 1) > 1 or _has_any_local_tp(ctx))
                and not _fused_mc2_disabled(ctx)
                and not (
                    _tp_mc2_structurally_excluded(ctx)
                    and "tp_mc2_overlap" not in ctx.caller_explicit
                )
            ),
            apply=_apply_tp_mc2_overlap,
        ),
        OptimizationMechanism(
            id="csa2_indexer_epilogue_fusion", category="attention_fusion",
            phases=("prefill", "decode"),
            summary="Fused CSA2 indexer prologue, MQSMLA epilogue, C1-only DSpark share & Engram overlap",
            eligible=lambda ctx: (
                ctx.arch == "a5"
                and any(
                    p.mla_variant == "latent_mqa" and p.compressor_kind == "gated_ring"
                    for p in ctx.model.layer_plans
                )
            ),
            apply=_apply_csa2_indexer_epilogue,
        ),
        OptimizationMechanism(
            id="mqsmla_dsl_544_320", category="attention_fusion",
            phases=("decode",),
            summary="Non-CANN TileLang DSL MixedQuantSparseFlashMla (544B FP8 + 320B FP4 packed KV) on A5",
            eligible=lambda ctx: (
                ctx.arch == "a5"
                and (
                    any(
                        p.mla_variant == "latent_mqa"
                        and p.cache_kind == "window_compressed"
                        and p.compress_ratio and int(p.compress_ratio) > 0
                        for p in ctx.model.layer_plans
                    )
                    or is_v41_replicated_cache_model(ctx.model)
                )
            ),
            apply=lambda rt, _ctx: _update_meta(rt, mqsmla_dsl_544_320_active=True),
        ),
        OptimizationMechanism(
            id="latent_moe_dspark_c8_mla", category="moe_overlap", phases=("prefill", "decode"),
            summary="5L MLA DSpark C8 QuantFlashMLA + Latent-MoE norm/quant & shared expert overlap",
            eligible=lambda ctx: (
                ctx.arch in {"a3", "a5"}
                and (
                    _has_dspark_mla_draft(ctx.model)
                    or any(p.expert_latent_size > 0 for p in ctx.model.layer_plans)
                )
            ),
            apply=_apply_latent_moe_dspark_c8,
        ),
    )


def source_mechanisms() -> tuple[OptimizationMechanism, ...]:
    """Build the audited mechanism specs in registration order."""
    return (
        OptimizationMechanism(
            id="torch_compile_support", category="compilation", phases=("prefill", "decode"),
            summary="Enable torch.compile / npugraph_ex FX fusion passes on models with do_not_compile=True",
            eligible=lambda ctx: _model_disables_torch_compile(ctx.model),
            apply=_apply_torch_compile_support,
        ),
        OptimizationMechanism(
            id="fp32_residual_norm_fusion", category="norm_fusion", phases=("prefill", "decode"),
            summary="Fuse FP32 residual accumulate + (1+w) RMSNorm + BF16 cast into one AIV kernel",
            eligible=lambda ctx: bool((_normalization_facts(dict(ctx.model.catalog_facts))).get("fp32_residual")),
            apply=_apply_fp32_residual_norm,
        ),
        OptimizationMechanism(
            id="gdn_chunk32_prefill", category="recurrent", phases=("prefill",),
            summary="Arch35 fla-npu Chunk32 GDN prefill composite for Hv/Hk in {1,2,3,4}",
            eligible=lambda ctx: (
                ctx.arch == "a5"
                and _gdn_composite_supported(ctx.model, int(ctx.parallel.get("tp", 1)))
            ),
            apply=_apply_gdn_chunk32,
        ),
        OptimizationMechanism(
            id="cann_megamoe_fusion", category="moe_comm", phases=("prefill", "decode"),
            summary="CANN 9.3 MegaMoE composite Dispatch+GMM1+ActMxQuant+GMM2+[SharedExpert]+Combine",
            eligible=lambda ctx: (
                ctx.arch == "a5"
                and not _fused_mc2_disabled(ctx)
                and _ep_within_ub_domain(ctx)
                and int(ctx.parallel.get("redundant_experts_per_rank", 0) or 0) == 0
                and any(p.ffn == "moe" for p in ctx.model.layer_plans)
                and _is_mxfp_moe(ctx)
                and _model_supports_shipping_megamoe_activation(ctx)
            ),
            apply=_apply_cann_megamoe,
        ),
        *_source_attention_and_moe_mechanisms(),
        OptimizationMechanism(
            id="wy_cube_speculative_verify", category="recurrent", phases=("decode",),
            summary="Algebraic WY AIC-Cube speculative multi-token verification and async RecoverSSM commit overlap",
            eligible=lambda ctx: (
                ctx.arch in {"a3", "a5"}
                and any(p.attention in {"kda", "gdn"} for p in ctx.model.layer_plans)
            ),
            apply=lambda rt, _ctx: _update_meta(
                rt, wy_cube_speculative_verify=True, async_recover_ssm_commit=True,
            ),
        ),
        *_parallel_cp_mechanisms(),
    )


MX_SCALE_PACK_FACTOR = 2
GDN_DEFAULT_CHUNK_SIZE = 64
GDN_CHUNK32_TOKENS = 32
GDN_COMPOSITE_HEAD_WIDTH = 128
GDN_COMPOSITE_HEAD_RATIOS = (1, 2, 3, 4)
MAX_RECURRENT_DECODE_QUERY = 8
SERIAL_CONTEXT_DEGREE = 1


@dataclass(frozen=True)
class MechanismContext:
    model: ModelSpec
    sku: str
    arch: str
    parallel: Mapping[str, int]
    caller_explicit: frozenset[str]
    options: Mapping[str, _OptionValue]


@dataclass(frozen=True)
class OptimizationMechanism:
    """Framework-neutral physical optimization mechanism."""

    id: str
    category: str
    phases: tuple[str, ...]
    summary: str
    eligible: Callable[[MechanismContext], bool]
    apply: Callable[[_WireRecord, MechanismContext], _WireRecord | None]


def _model_disables_torch_compile(model: ModelSpec) -> bool:
    facts = dict(model.catalog_facts)
    return facts.get("supports_torch_compile") is False


def _torch_compile_active(rt: Mapping[str, _WireValue], model: ModelSpec) -> bool:
    if "enable_torch_compile" in rt:
        return bool(rt["enable_torch_compile"])
    runtime_fields = _runtime_metadata(rt)
    if "enable_torch_compile" in runtime_fields:
        return bool(runtime_fields["enable_torch_compile"])
    return not _model_disables_torch_compile(model)


def _request_decode_capture(rt: _WireRecord, ctx: MechanismContext) -> None:
    if "graph_capture_mode" not in ctx.caller_explicit:
        _update_meta(rt, decode_capture_requested=True)


def _apply_sp(rt: _WireRecord, ctx: MechanismContext) -> None:
    if "sp" in ctx.caller_explicit:
        return
    tp = int(ctx.parallel.get("tp", 1))
    ep = int(ctx.parallel.get("ep", 1))
    pp = int(ctx.parallel.get("pp", 1))
    pcp = int(ctx.parallel.get("pcp", 1))
    has_moe_layers = any(p.ffn == "moe" for p in ctx.model.layer_plans)
    dense_sp_requested = bool(
        ctx.options.get("enable_flashcomm1")
        or ctx.options.get("explicit_opt_in")
        or ctx.options.get("phase") == "prefill"
    )
    ep_compatible = (
        (ep >= tp and ep % tp == 0)
        or (ep == 1 and not has_moe_layers and dense_sp_requested)
    )
    if pcp >= 1 and pp >= 1 and tp > 1 and ep_compatible:
        validate_right_padded_sequence_parallel(ctx.model)
        kernels = _copy_wire_record(rt.get("kernels") or ())
        sp_decl: _WireRecord = dict(right_padded_sequence_parallel(enable_expert_parallel=has_moe_layers))
        if is_moe_only_sp_model(ctx.model):
            sp_decl["sp_scope"] = "moe_flashcomm1_only"
        kernels.setdefault("sequence_parallel", sp_decl)
        rt["kernels"] = kernels
        runtime_fields = _runtime_metadata(rt)
        runtime_fields["sp"] = True
        rt["metadata"] = runtime_fields


def _apply_basic_norm_quant(rt: _WireRecord, ctx: MechanismContext) -> None:
    compile_on = _torch_compile_active(rt, ctx.model)
    normalization = _normalization_facts(dict(ctx.model.catalog_facts))
    has_unit_offset = bool(normalization.get("norm_weight_offset", 0.0))
    if _has_quant_activations(ctx.model):
        _append_passes(rt, "activation_quantization")
        if compile_on and not has_unit_offset:
            _append_passes(rt, "norm_quant")
    if not compile_on:
        return
    # ``add_rmsnorm`` is the residual boundary and is independent of qk_norm.
    if ctx.model.activation_dtype == "bf16" and (not has_unit_offset or not _has_quant_activations(ctx.model)):
        _append_passes(rt, "residual_norm")
        if not has_unit_offset:
            _declare_recipe_intent(rt, "add_rmsnorm", "native_residual_norm")
            if ctx.model.quant.present and _has_quant_activations(ctx.model):
                q = ctx.model.quant.value
                is_mx = (q.activation_format == "fp8_e4m3"
                         and q.activation_group_size == MX_SCALE_GROUP_SIZE
                         and q.activation_scale_format == "fp8_e8m0"
                         and q.activation_scale_pack == MX_SCALE_PACK_FACTOR)
                if q.activation_format == "int8" or is_mx:
                    _declare_recipe_intent(rt, "add_rmsnorm_quant", "native_residual_norm")
                if is_mx:
                    _declare_recipe_intent(rt, "rmsnorm_quant", "native_residual_norm")


def _apply_unit_offset_norm(rt: _WireRecord, ctx: MechanismContext) -> None:
    if _has_quant_activations(ctx.model):
        _append_passes(rt, "activation_quantization")
    _append_passes(rt, "residual_norm")


NORM_QUANT_CONSUMER_FAMILIES = (
    "gemm", "qkv_projection", "gate_up_projection", "projection",
    "latent_projection", "router", "index_projection", "logits",
)


def norm_quant_domain() -> _WireRecord:
    """One declared norm+quant fusion domain with a materialized BF16 output."""
    return {
        "consumers": [{"family": fam} for fam in NORM_QUANT_CONSUMER_FAMILIES],
        "external_outputs": "materialize",
    }


def ensure_norm_quant_domain(kernels: _WireRecord) -> _WireRecord:
    """Install the shared norm+quant domain when its pass is declared."""
    domains = _copy_wire_record(kernels.get("fusion_domains") or ())
    domains.setdefault("norm_quant", norm_quant_domain())
    kernels["fusion_domains"] = domains
    return kernels


def _apply_norm_quant_materialize_all(rt: _WireRecord, ctx: MechanismContext) -> None:
    if not _has_quant_activations(ctx.model):
        return
    _append_passes(rt, "activation_quantization", "norm_quant", "residual_norm")
    kernels = ensure_norm_quant_domain(_copy_wire_record(rt.get("kernels") or ()))
    rt["kernels"] = kernels


_MLA_PROLOG_QUERY_LORA_RANKS = frozenset({1536, 2048})
_MLA_PROLOG_KV_LORA_RANK = 512
_MLA_PROLOG_ROPE_HEAD_DIM = 64
_MLA_PROLOG_NOPE_HEAD_DIMS = frozenset({128, 192})
_MLA_PROLOG_BF16_CACHE_DTYPES = frozenset({"bf16", "bfloat16"})
_MLA_PROLOG_PACKED_QUERY_FORMATS = frozenset({"int8", "fp8_e4m3"})
_MLA_PROLOG_PROJECTIONS = ("mla.q_a", "mla.q_b", "mla.kv_a")
_MLA_PROLOG_PACKED_LAYOUT = "packed_int8_bf16_rope_fp32_scale"


def _mla_prolog_indexer_q_category(quant: QuantSpec) -> str:
    declared = dict(quant.category_overrides).keys() | set(quant.exclusions)
    if "indexer.wq" not in declared and "indexer_fp8" in declared:
        return "indexer_fp8"
    return "indexer.wq"


def _mla_prolog_fusion_eligible(ctx: MechanismContext) -> bool:
    """Check structural domain preconditions for fused MLA Prolog (zero ModelingError swallow)."""
    from mindie_agent.sim.catalog.ops import compute_dtype_for
    mla_layers = [p for p in ctx.model.layer_plans if p.attention == "mla" and p.q_lora_rank > 0]
    if not mla_layers or ctx.model.activation_dtype != "bf16":
        return False
    if not ctx.model.quant.present:
        return False
    quant = ctx.model.quant.value
    w_ports = tuple(quant.format_for(port) for port in _MLA_PROLOG_PROJECTIONS)
    act_ports = tuple(compute_dtype_for(quant, port)[1] for port in _MLA_PROLOG_PROJECTIONS)
    if len(set(w_ports)) != 1 or len(set(act_ports)) != 1:
        return False
    proj_w, proj_act = w_ports[0], act_ports[0]
    if proj_w not in {"bf16", "int8", "fp8_e4m3"}:
        return False
    packed = (
        (ctx.arch in {"a3", "a5"} and quant.kv_dtype == "int8")
        or (ctx.arch == "a5" and quant.kv_dtype == "fp8_e4m3")
    )
    if packed and (proj_w != quant.kv_dtype or proj_w not in _MLA_PROLOG_PACKED_QUERY_FORMATS or proj_act != proj_w):
        return False
    if quant.kv_dtype not in _MLA_PROLOG_BF16_CACHE_DTYPES and not packed:
        return False
    pcp = int(ctx.parallel["pcp"]) if "pcp" in ctx.parallel else 1
    for plan in mla_layers:
        if (
            plan.mla_variant != "latent_mla"
            or plan.cache_kind != "dense"
            or plan.qk_rope_head_dim != _MLA_PROLOG_ROPE_HEAD_DIM
            or plan.kv_lora_rank != _MLA_PROLOG_KV_LORA_RANK
            or plan.qk_nope_head_dim not in _MLA_PROLOG_NOPE_HEAD_DIMS
            or (bool(plan.mla_use_nope) and pcp > 1)
            or bool(plan.mla_qkv_a_gate_fused)
            or plan.q_lora_rank not in _MLA_PROLOG_QUERY_LORA_RANKS
        ):
            return False
        if (
            proj_act != ctx.model.activation_dtype
            and (plan.indexer or plan.owns_topk or plan.index_query_per_layer)
            and compute_dtype_for(quant, _mla_prolog_indexer_q_category(quant))[1] != proj_act
        ):
            return False
    return True


def _apply_mla_prolog(rt: _WireRecord, ctx: MechanismContext) -> None:
    """Declare the selected lowering. The program validates its execution operands."""
    options: JsonObject = {}
    quant = ctx.model.quant
    if quant.present and (
        (ctx.arch in {"a3", "a5"} and quant.value.kv_dtype == "int8")
        or (ctx.arch == "a5" and quant.value.kv_dtype == "fp8_e4m3")
    ):
        options["cache_layout"] = _MLA_PROLOG_PACKED_LAYOUT
    _declare_recipe_intent(rt, "mla_prolog", (
        {"implementation": "mla_prolog_v3", "options": options}
        if options else "mla_prolog_v3"))


def _apply_attn_res(rt: _WireRecord, _ctx: MechanismContext) -> None:
    _declare_recipe_intent(rt, "attention_residual", "attention_residual_prefix")


def _apply_recurrent_decode(rt: _WireRecord, ctx: MechanismContext) -> None:
    is_a5 = ctx.arch == "a5"
    cp = int(ctx.parallel.get("cp", ctx.parallel.get("dcp", 1)))
    pcp = int(ctx.parallel.get("pcp", 1))
    from mindie_agent.sim.catalog.paired_sfa import execution
    kda_layers = [p for p in ctx.model.layer_plans if p.attention == "kda"]
    if (kda_layers
            and pcp >= SERIAL_CONTEXT_DEGREE
            and (cp == SERIAL_CONTEXT_DEGREE
                 or execution(ctx.model).get("recurrent_context_sharded") is False)):
        kda_options: JsonObject = {}
        if is_a5:
            bounds = {(slot.value if (slot := plan.kda_gate_lower_bound).present else None) for plan in kda_layers}
            if len(bounds) == 1:
                bound = next(iter(bounds))
                if bound is None or -5.0 <= bound < 0.0:
                    kda_options = {
                        "safe_gate": bound is not None,
                        "use_beta_sigmoid": True,
                        "allow_neg_eigval": False,
                        "gate_dtype": ctx.model.activation_dtype,
                        "beta_dtype": ctx.model.activation_dtype,
                        "has_a_log": True,
                        "has_dt_bias": True,
                    }
        _declare_recipe_intent(rt, "kda", {
            "cases": [{
                "domain": {
                    "phases": ["decode"],
                    "max_query_tokens": {"min": 1, "max": MAX_RECURRENT_DECODE_QUERY},
                },
                "binding": {
                    "implementation": ("recurrent_kda_arch35" if is_a5
                                       else "recurrent_kda_arch22"),
                    "options": kda_options,
                },
            }],
            "otherwise": "analytical",
        })
    if any(p.attention == "gdn" for p in ctx.model.layer_plans) and pcp >= 1:
        opts: JsonObject = {"recurrent_implementation": "arch35_fp32"} if is_a5 else {}
        binding: JsonObject = {"implementation": "recurrent_gdn_decode", "options": opts}
        _declare_recipe_intent(rt, "gdn_decode", {
            "cases": [
                {"domain": {"phases": ["decode"], "min_query_tokens": {"min": 1},
                            "max_query_tokens": {"max": 1}},
                 "binding": binding},
                {"domain": {"phases": ["decode"], "min_query_tokens": {"min": 2},
                            **({"max_query_tokens": {"max": MAX_RECURRENT_DECODE_QUERY}} if is_a5 else {})},
                 "binding": binding},
            ],
            "otherwise": "analytical",
        })


def _gdn_composite_supported(model: ModelSpec, tp: int) -> bool:
    """Both native chunk sizes require the stack wrapper's V128 geometry."""
    plans = tuple(plan for plan in model.layer_plans if plan.attention == "gdn")
    if not plans or model.activation_dtype != "bf16":
        return False
    degree = max(1, tp)
    for plan in plans:
        recurrent_dtype = _text(plan.recurrent_state_dtype, "gdn_recurrent_state_dtype_required").lower()
        keys = -(-(plan.linear_key_heads or plan.linear_heads) // degree)
        values = -(-(plan.linear_value_heads or plan.linear_heads) // degree)
        key_width = plan.linear_key_head_dim or plan.linear_head_dim
        if (
            keys <= 0
            or values not in {keys * ratio for ratio in GDN_COMPOSITE_HEAD_RATIOS}
            or key_width != GDN_COMPOSITE_HEAD_WIDTH
            or plan.linear_head_dim != GDN_COMPOSITE_HEAD_WIDTH
            or plan.conv_state_dtype != "bf16"
            or recurrent_dtype != "fp32"
        ):
            return False
    return True


def _apply_gdn_chunk64(rt: _WireRecord, ctx: MechanismContext) -> None:
    tp = int(ctx.parallel.get("tp", 1))
    policy = _copy_wire_record(rt.get("attention_policy") or ())
    policy.setdefault("recurrent_chunk", GDN_DEFAULT_CHUNK_SIZE)
    rt["attention_policy"] = policy
    if _gdn_composite_supported(ctx.model, tp):
        _set_lowering(rt, "gdn_prefill", "gdn_prefill_arch35")


def _apply_recover_ssm(rt: _WireRecord, ctx: MechanismContext) -> None:
    dcp = ctx.parallel.get("dcp")
    if "recover_ssm" in ctx.caller_explicit or (dcp is not None and dcp > 1):
        return
    runtime_fields = _runtime_metadata(rt)
    if _wire_int(runtime_fields.get("draft_proposal_tokens", 0) or 0) > 0:
        rt["recover_ssm"] = True


def _apply_dynamic_mc2(rt: _WireRecord, ctx: MechanismContext) -> None:
    if "moe_comm_mode" in ctx.caller_explicit:
        return
    if _fused_mc2_explicitly_disabled(rt, ctx):
        return
    if int(ctx.parallel.get("ep", 1)) > 1:
        runtime_fields = _runtime_metadata(rt)
        runtime_fields["moe_comm_mode"] = "dynamic"
        runtime_fields.setdefault("arch_family", ctx.arch.upper())
        rt["metadata"] = runtime_fields


MECHANISM_CATALOG: dict[str, OptimizationMechanism] = {}


def register_optimization_mechanism(spec: OptimizationMechanism) -> OptimizationMechanism:
    """Register or replace a stack-agnostic physical optimization mechanism."""
    if not isinstance(spec, OptimizationMechanism) or not spec.id.strip():
        raise ModelingError("invalid_optimization_mechanism_spec")
    MECHANISM_CATALOG[spec.id] = spec
    return spec


def list_optimization_mechanisms() -> tuple[OptimizationMechanism, ...]:
    return tuple(MECHANISM_CATALOG[key] for key in sorted(MECHANISM_CATALOG))


for _item in (
    OptimizationMechanism(
        id="aclgraph_decode_capture", category="graph_capture", phases=("decode",),
        summary="Full device graph capture & replay eliminating host launch gaps in decode",
        eligible=lambda ctx: ctx.model.layers > 0,
        apply=_request_decode_capture,
    ),
    OptimizationMechanism(
        id="sequence_parallel", category="parallelism", phases=("prefill", "decode"),
        summary="TP sequence-parallel norm/residual/router token sharding (RS + AG)",
        eligible=lambda ctx: int(ctx.parallel.get("tp", 1)) > 1,
        apply=_apply_sp,
    ),
    OptimizationMechanism(
        id="add_rmsnorm_quant_fusion", category="norm_fusion", phases=("prefill", "decode"),
        summary="Fused AddRmsNorm and RmsNormDynamicQuant on standard RMSNorm layers",
        eligible=lambda ctx: ctx.model.layers > 0,
        apply=_apply_basic_norm_quant,
    ),
    OptimizationMechanism(
        id="unit_offset_rmsnorm_fusion", category="norm_fusion", phases=("prefill", "decode"),
        summary="Load-time (1+w) gamma folding enabling AddRmsNorm+Quant on Gemma/Qwen norms",
        eligible=lambda ctx: bool((_normalization_facts(dict(ctx.model.catalog_facts))).get("norm_weight_offset")),
        apply=_apply_unit_offset_norm,
    ),
    OptimizationMechanism(
        id="mla_prolog_fusion", category="attention_fusion", phases=("prefill", "decode"),
        summary="Fused MLA Prolog (q_a/kv_a norm, RoPE, KV cache write)",
        eligible=_mla_prolog_fusion_eligible,
        apply=_apply_mla_prolog,
    ),
    OptimizationMechanism(
        id="attn_res_prefix_fusion", category="residual_fusion", phases=("prefill", "decode"),
        summary="Fused AttentionResidual prefix accumulator (AttnResFwd)",
        eligible=lambda ctx: any(p.residual_block_size > 0 for p in ctx.model.layer_plans),
        apply=_apply_attn_res,
    ),
    OptimizationMechanism(
        id="recurrent_decode_native_kernels", category="recurrent", phases=("decode",),
        summary="Native fused KDA and GDN single/speculative decode recurrence kernels",
        eligible=lambda ctx: any(p.attention in {"kda", "gdn"} for p in ctx.model.layer_plans),
        apply=_apply_recurrent_decode,
    ),
    OptimizationMechanism(
        id="mhc_boundary_fusion_overlap", category="mhc_overlap", phases=("prefill", "decode"),
        summary="Fuse HcPost+HcPreMix+RMSNorm sublayer boundary and overlap HcPre/HC-injection on aux stream",
        eligible=lambda ctx: any(p.hyper_connections or p.hc_lowrank > 0 for p in ctx.model.layer_plans),
        apply=_apply_mhc_fusion_overlap,
    ),
    OptimizationMechanism(
        id="gdn_chunk64_prefill", category="recurrent", phases=("prefill",),
        summary="Fused Chunk64 WY+FWD_H+FWD_O GDN prefill composite kernel",
        # The composite is the arch35 (A5) GDN caller; A2/A3 keep the
        # analytical chunk decomposition because the AIV rate table for that
        # kernel does not exist on those SKUs.
        eligible=lambda ctx: (ctx.arch == "a5"
                              and any(p.attention == "gdn" for p in ctx.model.layer_plans)),
        apply=_apply_gdn_chunk64,
    ),
    OptimizationMechanism(
        id="gdn_projection_multistream_overlap", category="recurrent_overlap", phases=("decode",),
        summary="Auxiliary-stream BA projection overlapped with QKVZ projection in GDN decode",
        eligible=lambda ctx: any(p.attention == "gdn" for p in ctx.model.layer_plans),
        apply=lambda rt, _ctx: _append_passes(rt, "gdn_projection_overlap"),
    ),
    OptimizationMechanism(
        id="kda_in_kernel_l2norm", category="recurrent", phases=("prefill",),
        summary="Fold Q/K L2 normalization into chunk KDA prefill kernel",
        eligible=lambda ctx: any(p.attention == "kda" for p in ctx.model.layer_plans),
        apply=lambda rt, _ctx: _append_passes(rt, "kda_in_kernel_l2norm"),
    ),
    OptimizationMechanism(
        id="fused_recover_ssm", category="speculative_state", phases=("decode",),
        summary="Compact RecoverSSM speculative verification records + Triton accepted-prefix commit",
        eligible=lambda ctx: any(p.attention in {"gdn", "kda"} for p in ctx.model.layer_plans),
        apply=_apply_recover_ssm,
    ),
    OptimizationMechanism(
        id="kda_recoverssm_shipping", category="speculative_state", phases=("decode",),
        summary="Shipping KDA RecoverSSM speculative state verification merged with DSpark (#21549)",
        eligible=lambda ctx: (
            any(p.attention == "kda" for p in ctx.model.layer_plans)
            and int(ctx.parallel.get("pcp", 1)) == 1
        ),
        apply=_apply_recover_ssm,
    ),
    OptimizationMechanism(
        id="qkv_norm_rope_fusion", category="attention_fusion", phases=("prefill", "decode"),
        summary="Fused QKV split + QK RMSNorm + MRoPE single-launch preparation kernel",
        eligible=lambda ctx: (
            any(p.qk_norm for p in ctx.model.layer_plans)
            and not _is_nightly_unfused_full_rope_gqa(ctx)
        ),
        apply=lambda rt, _ctx: _append_passes(rt, "qkv_norm_rope"),
    ),
    OptimizationMechanism(
        id="indexer_online_ub_topk", category="attention_fusion",
        phases=("prefill", "decode"),
        summary="On-chip UB online TopK score reduction eliminating scoreGm HBM round-trip",
        # Analytical ideal only: a native source binary owns its score
        # workspace, so this experiment is never installed by a merged/PR
        # runtime track.
        eligible=lambda ctx: any(p.index_topk > 0 for p in ctx.model.layer_plans),
        apply=lambda rt, _ctx: _append_passes(rt, "indexer_online_topk"),
    ),
    OptimizationMechanism(
        id="activation_quant_fusion", category="ffn_fusion", phases=("prefill", "decode"),
        summary="Fused SwiGLU/SiTU/GeGLU + dynamic activation quantization kernel",
        eligible=lambda ctx: _has_quant_moe_activations(ctx.model),
        apply=lambda rt, _ctx: _append_passes(rt, "activation_quantization", "activation_quant"),
    ),
    OptimizationMechanism(
        id="gmm_swiglu_quant_fusion", category="ffn_fusion", phases=("prefill", "decode"),
        summary="On-chip AIC->UB GroupedMatmul + SwiGLU/SiTU + Quant eliminating gate_up HBM round-trip",
        eligible=lambda ctx: (any(p.ffn == "moe" for p in ctx.model.layer_plans)
                              and _has_quant_moe_activations(ctx.model)),
        apply=lambda rt, _ctx: _append_passes(rt, "activation_quantization", "gmm_swiglu_quant"),
    ),
    OptimizationMechanism(
        id="moe_tail_residual_fusion", category="ffn_fusion", phases=("prefill", "decode"),
        summary="Plain/fused 3-way shared+routed+residual add eliminating ForeachAddList launch",
        eligible=lambda ctx: any(p.ffn == "moe" and p.num_shared_experts > 0 for p in ctx.model.layer_plans),
        apply=lambda rt, _ctx: _append_passes(rt, "moe_tail_residual"),
    ),
    OptimizationMechanism(
        id="shared_expert_multistream_overlap", category="moe_overlap", phases=("prefill", "decode"),
        summary="Dedicated NPU stream overlapping shared-expert GEMMs with routed EP AllToAll/MC2",
        eligible=lambda ctx: any(p.ffn == "moe" and p.num_shared_experts > 0 for p in ctx.model.layer_plans),
        apply=_apply_shared_expert_overlap,
    ),
    OptimizationMechanism(
        id="dynamic_mc2_dispatch", category="moe_comm", phases=("decode",),
        summary="Dynamic token-capacity selection between fused MC2 and AllToAll/AllGather",
        eligible=lambda ctx: (
            any(p.ffn == "moe" for p in ctx.model.layer_plans)
            and not _fused_mc2_disabled(ctx)
        ),
        apply=_apply_dynamic_mc2,
    ),
):
    register_optimization_mechanism(_item)

for _source_item in source_mechanisms():
    register_optimization_mechanism(_source_item)


WATERFALL_SCHEMA = "mindie-sim.feature-waterfall/1"
MONOTONIC_TOLERANCE_MS = 1e-5
MS_PRECISION_DIGITS = 6
PCT_PRECISION_DIGITS = 3
RATIO_PRECISION_DIGITS = 4


def _pct_delta(before_ms: float, after_ms: float) -> float:
    if before_ms <= 0.0:
        return 0.0
    return ((after_ms - before_ms) / before_ms) * 100.0


def _speedup(before_ms: float, after_ms: float) -> float:
    if after_ms <= 0.0:
        return 1.0
    return before_ms / after_ms


def _network(analysis: Mapping[str, _WireValue]) -> dict[str, float]:
    """Nominal network efficiency of one level, never a fitted target."""
    return {
        "mbu": round(_wire_float(analysis["network_mbu"]), RATIO_PRECISION_DIGITS),
        "cube_mfu": round(_wire_float(analysis["network_cube_mfu"]), RATIO_PRECISION_DIGITS),
        "vec_mfu": round(_wire_float(analysis["network_vec_mfu"]), RATIO_PRECISION_DIGITS),
        "link_util": round(_wire_float(analysis["network_link_util"]), RATIO_PRECISION_DIGITS),
        "roofline_efficiency": round(
            _wire_float(analysis["network_roofline_efficiency"]), RATIO_PRECISION_DIGITS),
    }


NS_PER_MS = 1_000_000


def _ms_to_ns(duration_ms: float) -> int:
    return int(round(float(duration_ms) * NS_PER_MS))


class _MeasureTrack(Protocol):
    def __call__(
        self, *, feature_track: str,
        optimizations: tuple[str, ...] = ..., exclude_optimizations: tuple[str, ...] = ...,
    ) -> int: ...


class _SinglePrAblation(TypedDict):
    mechanism_id: str
    ref: _WireValue
    notes: _WireValue
    step_ns: int
    step_ms: float
    delta_vs_shipping_ns: int
    delta_vs_shipping_ms: float
    delta_vs_shipping_pct: float
    speedup_vs_shipping: float


class _LeaveOneOutAblation(TypedDict):
    mechanism_id: str
    ref: _WireValue
    notes: _WireValue
    without_pr_step_ns: int
    without_pr_step_ms: float
    delta_vs_without_pr_ns: int
    delta_vs_without_pr_ms: float
    delta_vs_without_pr_pct: float
    speedup_vs_without_pr: float


class _ProposedWaterfall(TypedDict):
    step_ns: int
    step_ms: float
    operator_sum_ms: float
    hbm_bytes: float
    network: dict[str, float]
    delta_vs_shipping_ns: int
    delta_vs_shipping_ms: float
    delta_vs_shipping_pct: float
    speedup_vs_shipping: float
    active_open_prs: list[_WireRecord]
    single_pr_ablation: list[_SinglePrAblation]
    leave_one_out_ablation: list[_LeaveOneOutAblation]


class _WaterfallPayload(TypedDict):
    eager: _WireRecord
    shipping: _WireRecord
    proposed: _ProposedWaterfall
    target: _WireRecord
    hardware_roofline: _WireRecord


def _report_entries(
    report: Mapping[str, _WireValue], field: str,
) -> Iterable[Mapping[str, _WireValue]]:
    return (_wire_record(entry) for entry in _wire_items(report.get(field, ())))


def _compare_pr_ablations(
    proposed_report: Mapping[str, _WireValue],
    shipping_ns: int,
    proposed_ns: int,
    *,
    measure: _MeasureTrack,
) -> tuple[list[_SinglePrAblation], list[_LeaveOneOutAblation]]:
    shipping_ms = shipping_ns / NS_PER_MS
    proposed_ms = proposed_ns / NS_PER_MS
    pr_ablations: list[_SinglePrAblation] = []
    loo_ablations: list[_LeaveOneOutAblation] = []
    single_cache: dict[str, int] = {}
    loo_cache: dict[str, int] = {}
    for pr_item in _report_entries(proposed_report, "unmerged_pr_mechanisms"):
        mid = str(pr_item["mechanism_id"])
        if mid not in single_cache:
            single_cache[mid] = measure(feature_track="shipping", optimizations=(mid,))
        if mid not in loo_cache:
            loo_cache[mid] = measure(feature_track="proposed", exclude_optimizations=(mid,))
        single_ns = single_cache[mid]
        without_ns = loo_cache[mid]
        single_ms = single_ns / NS_PER_MS
        without_ms = without_ns / NS_PER_MS
        pr_ablations.append({
            "mechanism_id": mid,
            "ref": pr_item.get("ref"),
            "notes": pr_item.get("notes", ""),
            "step_ns": single_ns,
            "step_ms": round(single_ms, MS_PRECISION_DIGITS),
            "delta_vs_shipping_ns": single_ns - shipping_ns,
            "delta_vs_shipping_ms": round((single_ns - shipping_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_shipping_pct": round(_pct_delta(shipping_ms, single_ms), PCT_PRECISION_DIGITS),
            "speedup_vs_shipping": round(_speedup(shipping_ms, single_ms), RATIO_PRECISION_DIGITS),
        })
        loo_ablations.append({
            "mechanism_id": mid,
            "ref": pr_item.get("ref"),
            "notes": pr_item.get("notes", ""),
            "without_pr_step_ns": without_ns,
            "without_pr_step_ms": round(without_ms, MS_PRECISION_DIGITS),
            "delta_vs_without_pr_ns": proposed_ns - without_ns,
            "delta_vs_without_pr_ms": round((proposed_ns - without_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_without_pr_pct": round(_pct_delta(without_ms, proposed_ms), PCT_PRECISION_DIGITS),
            "speedup_vs_without_pr": round(_speedup(without_ms, proposed_ms), RATIO_PRECISION_DIGITS),
        })
    pr_ablations.sort(key=lambda row: row["delta_vs_shipping_ns"])
    loo_ablations.sort(key=lambda row: row["delta_vs_without_pr_ns"])
    return pr_ablations, loo_ablations


def _build_waterfall_payload(
    *,
    analyses: Mapping[str, Mapping[str, _WireValue]],
    reports: Mapping[str, Mapping[str, _WireValue]],
    step_ns: Mapping[str, int],
    roof_ns: int,
    roof_1p0_ms: float,
    pr_ablations: list[_SinglePrAblation],
    loo_ablations: list[_LeaveOneOutAblation],
) -> _WaterfallPayload:
    eager_ns, ship_ns = step_ns["eager"], step_ns["shipping"]
    prop_ns, targ_ns = step_ns["proposed"], step_ns["target"]
    eager_ms, ship_ms = eager_ns / NS_PER_MS, ship_ns / NS_PER_MS
    prop_ms, targ_ms = prop_ns / NS_PER_MS, targ_ns / NS_PER_MS
    return {
        "eager": {
            "step_ns": eager_ns,
            "step_ms": round(eager_ms, MS_PRECISION_DIGITS),
            "operator_sum_ms": round(_wire_float(analyses["eager"]["operator_sum_ms"]), MS_PRECISION_DIGITS),
            "hbm_bytes": _wire_float(analyses["eager"]["total_hbm_bytes"]),
            "network": _network(analyses["eager"]),
            "active_mechanisms": [m["id"] for m in _report_entries(reports["eager"], "active_mechanisms")],
        },
        "shipping": {
            "step_ns": ship_ns,
            "step_ms": round(ship_ms, MS_PRECISION_DIGITS),
            "operator_sum_ms": round(_wire_float(analyses["shipping"]["operator_sum_ms"]), MS_PRECISION_DIGITS),
            "hbm_bytes": _wire_float(analyses["shipping"]["total_hbm_bytes"]),
            "network": _network(analyses["shipping"]),
            "delta_vs_eager_ns": ship_ns - eager_ns,
            "delta_vs_eager_ms": round((ship_ns - eager_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_eager_pct": round(_pct_delta(eager_ms, ship_ms), PCT_PRECISION_DIGITS),
            "speedup_vs_eager": round(_speedup(eager_ms, ship_ms), RATIO_PRECISION_DIGITS),
            "active_mechanisms": [m["id"] for m in _report_entries(reports["shipping"], "active_mechanisms")],
        },
        "proposed": {
            "step_ns": prop_ns,
            "step_ms": round(prop_ms, MS_PRECISION_DIGITS),
            "operator_sum_ms": round(_wire_float(analyses["proposed"]["operator_sum_ms"]), MS_PRECISION_DIGITS),
            "hbm_bytes": _wire_float(analyses["proposed"]["total_hbm_bytes"]),
            "network": _network(analyses["proposed"]),
            "delta_vs_shipping_ns": prop_ns - ship_ns,
            "delta_vs_shipping_ms": round((prop_ns - ship_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_shipping_pct": round(_pct_delta(ship_ms, prop_ms), PCT_PRECISION_DIGITS),
            "speedup_vs_shipping": round(_speedup(ship_ms, prop_ms), RATIO_PRECISION_DIGITS),
            "active_open_prs": [
                {"mechanism_id": m["mechanism_id"], "ref": m.get("ref"), "notes": m.get("notes", "")}
                for m in _report_entries(reports["proposed"], "unmerged_pr_mechanisms")
            ],
            "single_pr_ablation": pr_ablations,
            "leave_one_out_ablation": loo_ablations,
        },
        "target": {
            "step_ns": targ_ns,
            "step_ms": round(targ_ms, MS_PRECISION_DIGITS),
            "operator_sum_ms": round(_wire_float(analyses["target"]["operator_sum_ms"]), MS_PRECISION_DIGITS),
            "hbm_bytes": _wire_float(analyses["target"]["total_hbm_bytes"]),
            "network": _network(analyses["target"]),
            "delta_vs_proposed_ns": targ_ns - prop_ns,
            "delta_vs_proposed_ms": round((targ_ns - prop_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_proposed_pct": round(_pct_delta(prop_ms, targ_ms), PCT_PRECISION_DIGITS),
            "delta_vs_shipping_ns": targ_ns - ship_ns,
            "delta_vs_shipping_ms": round((targ_ns - ship_ns) / NS_PER_MS, MS_PRECISION_DIGITS),
            "delta_vs_shipping_pct": round(_pct_delta(ship_ms, targ_ms), PCT_PRECISION_DIGITS),
            "speedup_vs_shipping": round(_speedup(ship_ms, targ_ms), RATIO_PRECISION_DIGITS),
            "unimplemented_architectural_gaps": list(_wire_items(reports["target"].get("unimplemented_gaps", ()))),
            "active_mechanisms": [m["id"] for m in _report_entries(reports["target"], "active_mechanisms")],
        },
        "hardware_roofline": {
            "physical_ideal_1p0x_ns": roof_ns,
            "physical_ideal_1p0x_ms": round(roof_1p0_ms, MS_PRECISION_DIGITS),
            "remaining_kernel_micro_gap_to_1p0x_ns": max(0, targ_ns - roof_ns),
            "remaining_kernel_micro_gap_to_1p0x_ms": round(max(0.0, (targ_ns - roof_ns) / NS_PER_MS), MS_PRECISION_DIGITS),
        },
    }


_DIFFUSION_ARCH_TOKENS = ("dit", "unet", "diffusion", "hunyuan_video", "wan2", "flux", "sdxl", "sd3")

_MXFP_FORMATS = frozenset({"mxfp8", "mx_fp8", "mxfp4", "mx_fp4", "fp4_e2m1", "fp4"})
_MXFP_SCALE_FORMATS = frozenset({"e8m0", "fp8_e8m0"})
_FP4_W4A8_EXPERT_FORMATS = frozenset({"mxfp4", "mx_fp4", "fp4", "fp4_e2m1", "int4", "w4a8"})
_W4A8_EXPERT_FORMATS = frozenset({"int4", "w4a8"})
_QSA_GROUP_KPOOL_RATIO = 4
_FP8_KV_MODES = frozenset({"fp8", "fp8_e4m3", "mxfp8"})


def normalize_hw_family(hw: Hardware | str) -> str:
    """Resolve hardware object or SKU/family string to ``a2`` / ``a3`` / ``a5`` / ``other``."""
    if isinstance(hw, Hardware):
        probes = (
            hw.arch_family,
            hw.sku,
            hw.name,
            hw.dies[0].arch_family if hw.dies else "",
            hw.dies[0].sku if hw.dies else "",
            hw.dies[0].compute_arch.preset if hw.dies else "",
        )
        raw = " ".join(str(p or "") for p in probes).lower()
    else:
        raw = str(hw or "").strip().lower()
    return _normalize_family_name(raw)


def _is_workload_domain(value: str) -> TypeGuard[WorkloadDomain]:
    return value in {"llm", "vlm", "diffusion", "custom"}


def infer_model_workload_domain(model: ModelSpec) -> WorkloadDomain:
    """Classify ``ModelSpec`` structurally into ``llm`` / ``vlm`` / ``diffusion``."""
    facts = dict(model.catalog_facts)
    explicit_domain = str(model.domain or facts.get("workload_domain") or "").strip().lower()
    if _is_workload_domain(explicit_domain):
        return explicit_domain
    for plan in model.layer_plans:
        arch = str(plan.architecture or "").lower()
        if any(tok in arch for tok in _DIFFUSION_ARCH_TOKENS):
            return "diffusion"
    if model.vision.present or bool(facts.get("vision_present")):
        return "vlm"
    return "llm"

def _quant_capabilities(model: ModelSpec, quant_plan: RuntimeQuantPlan | None) -> dict[str, bool]:
    """Extract weight/activation/KV quantization capability flags structurally."""
    qspec = model.quant
    act_dtype = _text(model.activation_dtype, "model_activation_dtype_required").lower()
    w_fmts: set[str] = set()
    e_fmts: set[str] = set()
    has_quant_act = False
    has_mxfp_scale = False
    if qspec.present:
        quant = qspec.value
        wf = str(quant.weight_format or "").strip().lower()
        ef = str(quant.expert_weight_format or "").strip().lower()
        af = str(quant.activation_format or "").strip().lower()
        sf = str(quant.scale_format or "").strip().lower()
        asf = str(quant.activation_scale_format or "").strip().lower()
        if wf:
            w_fmts.add(wf)
        if ef:
            e_fmts.add(ef)
            w_fmts.add(ef)
        if sf in _MXFP_SCALE_FORMATS or asf in _MXFP_SCALE_FORMATS:
            has_mxfp_scale = True
        if af and af != act_dtype:
            has_quant_act = True
        overrides = ((key, str(value or "").strip().lower())
                     for _, pairs in quant.category_overrides for key, value in pairs)
        for key, value in overrides:
            if key == "activation_format" and value and value != act_dtype:
                has_quant_act = True
            if key in {"scale_format", "activation_scale_format"} and value in _MXFP_SCALE_FORMATS:
                has_mxfp_scale = True
            if key in {"weight_format", "expert_weight_format"} and value:
                w_fmts.add(value)
            if key == "expert_weight_format" and value:
                e_fmts.add(value)
    has_fp8_kv = str((qspec.value.kv_dtype if qspec.present else "") or "").strip().lower() in _FP8_KV_MODES
    has_mxfp_weights = bool(w_fmts & _MXFP_FORMATS) or has_mxfp_scale
    if quant_plan is not None:
        plan_mxfp = False
        for (_sc, _lid, role_name), abi in quant_plan.port_abis or ():
            linear_method: str = abi.linear_method
            lm = str(linear_method or "").lower()
            wd = str(abi.weight_dtype or "").lower()
            wsd = str(abi.weight_scale_dtype or "").lower()
            id_ = str(abi.input_dtype or "").lower()
            if lm in {"mx_fp8", "mx_fp4"} or wd in _MXFP_FORMATS or wsd in _MXFP_SCALE_FORMATS:
                plan_mxfp = True
            if "experts" in str(role_name) and (lm in {"mx_fp4", "w4a8"} or wd in {"fp4_e2m1", "int4"}):
                e_fmts.add(wd or lm)
            if id_ and id_ not in {"bf16", "fp16", "fp32", act_dtype}:
                has_quant_act = True
        has_mxfp_weights = plan_mxfp
        for k_abi in quant_plan.kv_cache_abi or ():
            if any(str(pl.dtype).lower() in _FP8_KV_MODES for pl in k_abi.planes):
                has_fp8_kv = True
    return {
        "has_quant_activation": has_quant_act,
        "has_mxfp_weights": has_mxfp_weights,
        "has_fp4_or_w4a8_experts": bool(e_fmts & _FP4_W4A8_EXPERT_FORMATS),
        "has_w4a8_experts": bool(e_fmts & _W4A8_EXPERT_FORMATS),
        "has_fp8_kv": has_fp8_kv,
    }


def _base_capabilities(
    arch: str, parallel: ParallelSpec | None, speculative_k: int, sp_enabled: bool,
) -> dict[str, bool | int | str]:
    return {
        "arch": normalize_hw_family(arch),
        "workload_domain": "llm",
        "tp": int(parallel.tp) if parallel is not None else 1,
        "ep": int(parallel.ep) if parallel is not None else 1,
        "pp": int(parallel.pp) if parallel is not None else 1,
        "pcp": int(parallel.pcp) if parallel is not None else 1,
        "dcp": int(parallel.cp) if parallel is not None else 1,
        "sp_enabled": bool(sp_enabled),
        "speculative_k": int(speculative_k),
        "has_quant_activation": False,
        "has_mla": False,
        "qk_rope_head_dim": 0,
        "mla_use_nope": False,
        "mla_qkv_a_gate_fused": False,
        "has_attn_res": False,
        "has_mhc_sinkhorn": False,
        "has_low_rank_hc": False,
        "has_unit_offset_rmsnorm": False,
        "has_fp32_residual_norm": False,
        "has_recurrent": False,
        "has_kda": False,
        "has_gdn": False,
        "gdn_hv_hk_ratio": 0,
        "has_moe": False,
        "has_shared_expert": False,
        "has_mxfp_weights": False,
        "has_fp4_or_w4a8_experts": False,
        "has_w4a8_experts": False,
        "ffn_activation": "silu",
        "has_gqa": False,
        "has_mla_indexer": False,
        "has_kpool_indexer": False,
        "has_csa2_compressed_indexer": False,
        "has_qsa_indexed_gbsa": False,
        "has_msa_gbsa": False,
        "has_region_gbsa_indexer": False,
        "has_sfa_packed_fp8_kv": False,
        "supports_torch_compile": True,
        "has_dspark_draft": False,
        "has_dspark_mla_draft": False,
    }


def extract_model_capabilities(
    model: ModelSpec | None,
    *,
    arch: str,
    parallel: ParallelSpec | None = None,
    quant_plan: RuntimeQuantPlan | None = None,
    speculative_k: int = 0,
    sp_enabled: bool = False,
) -> dict[str, bool | int | str]:
    """Derive the structural capabilities used in stack manifest predicates."""
    base = _base_capabilities(arch, parallel, speculative_k, sp_enabled)
    if model is None:
        return base

    plans = tuple(model.layer_plans or ())
    facts = dict(model.catalog_facts)
    q_caps = _quant_capabilities(model, quant_plan)
    mla_plans = [p for p in plans if str(p.attention).lower() == "mla"]
    gdn_plans = [p for p in plans if str(p.attention).lower() == "gdn"]
    kda_plans = [p for p in plans if str(p.attention).lower() == "kda"]
    gqa_plans = [p for p in plans if str(p.attention).lower() not in {"mla", "kda", "gdn"}]
    gdn_ratio = 0
    if gdn_plans:
        p0 = gdn_plans[0]
        hk = int(p0.linear_key_heads or p0.linear_heads or 0)
        hv = int(p0.linear_value_heads or p0.linear_heads or 0)
        gdn_ratio = (hv // hk) if (hk > 0 and hv % hk == 0) else 0

    moe_acts = [str(p.ffn_activation or "silu").lower() for p in plans if p.ffn == "moe"]
    all_acts = [str(p.ffn_activation or "silu").lower() for p in plans]
    ffn_act = moe_acts[0] if moe_acts else (all_acts[0] if all_acts else "silu")
    dspark = model.auxiliary.value.dspark if model.auxiliary.present else EMPTY_SLOT
    if not dspark.present and model.auxiliary.present:
        draft = model.auxiliary.value.mtp
        if draft.present and draft.value.kind == "dspark":
            dspark = draft
    has_mla_idx = any(p.indexer for p in mla_plans)
    normalization = _normalization_facts(facts)
    norm_offset = _wire_float(normalization.get("norm_weight_offset", 0.0) or 0.0)
    base.update({
        "workload_domain": infer_model_workload_domain(model),
        "has_quant_activation": q_caps["has_quant_activation"],
        "has_mla": bool(mla_plans),
        "qk_rope_head_dim": max((int(p.qk_rope_head_dim) for p in mla_plans), default=0),
        "mla_use_nope": bool(mla_plans) and all(bool(p.mla_use_nope) for p in mla_plans),
        "mla_qkv_a_gate_fused": any(bool(p.mla_qkv_a_gate_fused) for p in mla_plans),
        "has_attn_res": any(int(p.residual_block_size) > 0 for p in plans),
        "has_mhc_sinkhorn": any(int(p.hc_mult) > 1 and int(p.hc_sinkhorn_iters) > 0 for p in plans),
        "has_low_rank_hc": any(int(p.hc_mult) > 1 and int(p.hc_lowrank) > 0 for p in plans),
        "has_unit_offset_rmsnorm": any(bool(p.norm_unit_offset) for p in plans) or norm_offset != 0.0,
        "has_fp32_residual_norm": bool(normalization.get("fp32_residual", False)),
        "has_recurrent": bool(kda_plans or gdn_plans),
        "has_kda": bool(kda_plans),
        "has_gdn": bool(gdn_plans),
        "gdn_hv_hk_ratio": gdn_ratio,
        "has_moe": bool(model.num_experts > 0 or any(p.ffn == "moe" for p in plans)),
        "has_shared_expert": bool(
            model.num_shared_experts > 0 or any(int(p.num_shared_experts) > 0 for p in plans)
        ),
        "has_mxfp_weights": q_caps["has_mxfp_weights"],
        "has_fp4_or_w4a8_experts": q_caps["has_fp4_or_w4a8_experts"],
        "has_w4a8_experts": q_caps["has_w4a8_experts"],
        "ffn_activation": ffn_act,
        "has_gqa": bool(gqa_plans),
        "has_mla_indexer": has_mla_idx,
        "has_kpool_indexer": any(p.indexer and int(p.index_kpool) > 1 for p in mla_plans),
        "has_csa2_compressed_indexer": (
            any(
                p.mla_variant == "latent_mqa" and p.cache_kind == "window_compressed" and int(p.compress_ratio) > 0
                for p in mla_plans
            )
            or is_v41_replicated_cache_model(model)
        ),
        "has_qsa_indexed_gbsa": any(
            p.indexer and int(p.index_kpool) == _QSA_GROUP_KPOOL_RATIO and bool(p.q_output_gate)
            for p in gqa_plans
        ),
        "has_msa_gbsa": any(p.indexer and int(p.index_kpool) == 1 for p in gqa_plans),
        "has_region_gbsa_indexer": any(p.indexer and int(p.index_kpool) > _QSA_GROUP_KPOOL_RATIO for p in gqa_plans),
        "has_sfa_packed_fp8_kv": bool(has_mla_idx and q_caps["has_fp8_kv"]),
        "supports_torch_compile": bool(facts.get("supports_torch_compile", True)),
        "has_dspark_draft": dspark.present,
        "has_dspark_mla_draft": dspark.present and str(dspark.value.attention_kind).lower() == "mla",
    })
    return base


# --- RuntimeStackProfile Registry & JSON Manifest Loader --------------------

STACK_MANIFEST_SCHEMA = "mindie-sim.stack-manifest/2"
SUPPORTED_STACK_MANIFEST_SCHEMAS = ("mindie-sim.stack-manifest/1", STACK_MANIFEST_SCHEMA)
_STACK_MANIFEST_DIR = Path(__file__).resolve().parent / "_data" / "stacks"
MAX_MANIFEST_BYTES = 50 * 1024 * 1024

TRACK_ALIASES: dict[str, str] = {
    "eager": "eager",
    "shipping": "shipping",
    "proposed": "proposed",
    "target": "target",
}

_MECHANISM_LOWERING_SELECTORS: dict[str, tuple[str, ...]] = {
    "add_rmsnorm_quant_fusion": (
        "add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant"),
    "mla_prolog_fusion": ("mla_prolog",),
    "attn_res_prefix_fusion": ("attention_residual",),
    "recurrent_decode_native_kernels": ("kda", "gdn_decode"),
    "gdn_chunk64_prefill": ("gdn_prefill",),
    "gdn_chunk32_prefill": ("gdn_prefill",),
    "cann_megamoe_fusion": ("megamoe",),
}
_MECHANISM_LOWERING_PASSES: dict[str, tuple[str, ...]] = {
    "add_rmsnorm_quant_fusion": ("residual_norm",),
    "mhc_boundary_fusion_overlap": ("mhc_boundary_pr", "mhc_boundary_ideal"),
    "gdn_projection_multistream_overlap": ("gdn_projection_overlap",),
    "kda_in_kernel_l2norm": ("kda_in_kernel_l2norm",),
    "qkv_norm_rope_fusion": ("qkv_norm_rope",),
    "indexer_online_ub_topk": ("indexer_online_topk",),
    "activation_quant_fusion": ("activation_quant",),
    "gmm_swiglu_quant_fusion": ("gmm_swiglu_quant",),
    "moe_tail_residual_fusion": ("moe_tail_residual",),
    "tp_mc2_overlap": ("tp_mc2_overlap",),
}


def excluded_lowering_bindings(
    exclude_optimizations: Sequence[str] = (),
) -> tuple[frozenset[str], frozenset[str]]:
    """Resolve excluded mechanism IDs into installed selectors and passes."""
    excluded = frozenset(
        str(value).strip() for value in exclude_optimizations if str(value).strip()
    )
    for mechanism_id in excluded:
        if mechanism_id not in MECHANISM_CATALOG:
            raise ModelingError(f"unknown_optimization_mechanism:{mechanism_id}")
    selectors = frozenset(
        selector for mechanism_id in excluded
        for selector in _MECHANISM_LOWERING_SELECTORS.get(mechanism_id, ())
    )
    passes = frozenset(
        name for mechanism_id in excluded
        for name in _MECHANISM_LOWERING_PASSES.get(mechanism_id, ())
    )
    return selectors, passes


@runtime_checkable
class _BindingEncoder(Protocol):
    def to_dict(self) -> _WireValue: ...


def _binding_payload(binding: ManifestBinding | _WireValue) -> _WireValue:
    if isinstance(binding, _BindingEncoder):
        return binding.to_dict()
    return _copy_wire_record(binding)


@dataclass(frozen=True, slots=True)
class RuntimeStackProfile:
    """Declarative metadata for one serving runtime stack (zero built-in model-name gates)."""

    name: str
    repository: str
    description: str = ""
    bindings: tuple[ManifestBinding, ...] = ()
    supported_models: tuple[str, ...] = ()
    unmerged_pr_models: tuple[str, ...] = ()

    def to_dict(self) -> _WireRecord:
        payload: _WireRecord = {
            "schema": STACK_MANIFEST_SCHEMA,
            "name": self.name,
            "repository": self.repository,
            "description": self.description,
            "bindings": [_binding_payload(b) for b in self.bindings],
        }
        if self.supported_models:
            payload["supported_models"] = list(self.supported_models)
        if self.unmerged_pr_models:
            payload["unmerged_pr_models"] = list(self.unmerged_pr_models)
        return payload


StackMechanismBinding = ManifestBinding


_profile_lookup: Callable[[str], Slot[RuntimeStackProfile]] | None = None
_profile_registration: Callable[[RuntimeStackProfile], RuntimeStackProfile] | None = None
_profile_names: Callable[[], tuple[str, ...]] | None = None
_pending_profiles: dict[str, RuntimeStackProfile] = {}


def bind_runtime_profile_registry(
    lookup: Callable[[str], Slot[RuntimeStackProfile]],
    register: Callable[[RuntimeStackProfile], RuntimeStackProfile],
    names: Callable[[], tuple[str, ...]],
) -> None:
    """Attach the outer registry to the legacy profile accessors."""
    global _profile_lookup, _profile_registration, _profile_names
    _profile_lookup, _profile_registration, _profile_names = lookup, register, names
    for pending in tuple(_pending_profiles.values()):
        register(pending)
    _pending_profiles.clear()


def normalize_feature_track(track: str) -> str:
    key = str(track or "").strip().lower()
    if key not in TRACK_ALIASES:
        raise ModelingError(f"unknown_feature_track:{track}")
    return TRACK_ALIASES[key]


def register_runtime_stack(profile: RuntimeStackProfile) -> RuntimeStackProfile:
    if not isinstance(profile, RuntimeStackProfile) or not profile.name.strip():
        raise ModelingError("invalid_runtime_stack_profile")
    if _profile_registration is None:
        key = profile.name.strip().lower().replace("-", "_")
        _pending_profiles[key] = profile
        return profile
    return _profile_registration(profile)


# Historical spellings of passes on the pinned stack.
_LEGACY_STACK_PASS_IDS = {
    "norm_quant_fusion": "norm_quant",
    "mla_prolog_v3_fusion": "mla_prolog_v3",
    "qkv_norm_rope_triton": "qkv_norm_rope",
    "unit_offset_rmsnorm_prefold": "unit_offset_rmsnorm",
    "fp32_residual_norm_fusion": "fp32_residual_norm",
    "mm_reduce_scatter_fusion": "tp_mc2_overlap",
    "quantized_allreduce_a2": "quantized_allreduce",
}


def canonical_stack_pass_id(pass_id: str) -> str:
    return _LEGACY_STACK_PASS_IDS.get(pass_id, pass_id)


_REGISTERED_STACK_BINDING_PASSES = frozenset({
    "aclgraph_decode_capture", "sequence_parallel_sharding", "attn_res_prefix_fusion",
    "recurrent_decode_native", "kda_recoverssm_verify", "gdn_chunk64_prefill", "gdn_chunk32_prefill",
    "megamoe_shared_mxfp_a5", "megamoe_routed_situ_packed", "megamoe_shared_w4a8_a3",
    "low_rank_hc_aux_overlap", "unlock_torch_compile_fx", "csa2_indexer_qw_prologue",
    "mqsmla_dsl_544_320", "dspark_mla_c8_quant_mla", "universal_dcp_query_gather",
    "local_projection_tp", "pcp_decode_request_sharding", "kda_pcp_head_sharding",
    "csa2_pcp_ring_gather", "sfa_dcp_sharded_indexer", "pcp_o_proj_weight_sharding",
})


def read_stack_manifest(path: Path) -> JsonObject:
    """Read a bounded local JSON manifest without mutating the packaged asset."""
    try:
        if not path.is_file():
            raise ModelingError(f"stack_manifest_not_found:{path}")
        if path.stat().st_size > MAX_MANIFEST_BYTES:
            raise ModelingError(f"stack_manifest_exceeds_50_mib:{path}")
        raw = parse_json(path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except ModelingError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelingError(f"stack_manifest_load_failed:{path.name}:{exc}") from exc
    if not isinstance(raw, dict):
        raise ModelingError(f"stack_manifest_invalid_mapping:{path}")
    return raw


def _manifest_predicates(raw: _WireValue, mechanism_id: str) -> tuple[str, ...]:
    error = f"stack_manifest_capability_predicates_invalid:{mechanism_id}"
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ModelingError(error)
    predicates: list[str] = []
    for predicate in raw:
        if not isinstance(predicate, str) or not predicate.strip():
            raise ModelingError(error)
        predicates.append(predicate.strip())
    return tuple(predicates)


def _is_manifest_binding_state(state: str) -> TypeGuard[ManifestBindingState]:
    return state in MANIFEST_BINDING_STATES


def _project_manifest_options(
    options: Sequence[tuple[str, _WireValue]],
) -> tuple[tuple[str, JsonValue], ...]:
    try:
        return tuple((key, project_json(value)) for key, value in options)
    except ValueError as exc:
        raise ModelingError("manifest_binding_options_invalid") from exc


def load_runtime_stack_manifest(source: str | Path | Mapping[str, _WireValue]) -> RuntimeStackProfile:
    """Load a ``RuntimeStackProfile`` strictly into canonical ``ManifestBinding`` records."""
    from typing import get_args

    from mindie_agent.sim.ir.feature_plan import CanonicalPassId

    canonical_passes: tuple[str, ...] = get_args(CanonicalPassId)
    registered_passes = _REGISTERED_STACK_BINDING_PASSES | frozenset(canonical_passes)
    raw: Mapping[str, _WireValue]
    if isinstance(source, (str, Path)):
        raw = read_stack_manifest(Path(source).expanduser())
    elif isinstance(source, Mapping):
        raw = source
    else:
        raise ModelingError("stack_manifest_requires_path_or_mapping")
    schema = raw.get("schema", STACK_MANIFEST_SCHEMA)
    if schema not in SUPPORTED_STACK_MANIFEST_SCHEMAS:
        raise ModelingError(f"stack_manifest_schema_unsupported:{schema}")
    bindings: list[ManifestBinding] = []
    predicate_capabilities = _base_capabilities("a5", None, 0, False)
    for item in _wire_items(raw.get("bindings") or ()):
        if not isinstance(item, Mapping):
            raise ModelingError("stack_manifest_binding_invalid")
        mid = str(item.get("mechanism_id") or "").strip()
        if mid not in MECHANISM_CATALOG:
            raise ModelingError(f"unknown_optimization_mechanism:{mid}")
        raw_models = tuple(str(m) for m in _wire_items(item.get("models") or ()) if str(m).strip())
        if raw_models:
            raise ModelingError(f"stack_manifest_models_forbidden_ag014:{mid}")
        raw_preds = item.get("capability_predicates") or ()
        cap_preds = _manifest_predicates(raw_preds, mid)
        for predicate in cap_preds:
            _eval_capability_predicate(predicate, predicate_capabilities)
        raw_opts = item.get("options") or {}
        if not isinstance(raw_opts, Mapping):
            raise ModelingError(f"stack_manifest_options_invalid:{mid}")
        options = dict(raw_opts)
        pass_ids = {
            canonical_stack_pass_id(str(raw_id).strip())
            for raw_id in (item.get("lowering_pass_id"), item.get("legacy_lowering_pass_id"),
                           options.pop("canonical_pass_id", None))
            if raw_id and str(raw_id).strip()
        }
        if not pass_ids:
            raise ModelingError(f"stack_manifest_missing_lowering_pass_id:{mid}")
        if len(pass_ids) != 1:
            raise ModelingError(f"stack_manifest_conflicting_lowering_pass_ids:{mid}:{sorted(pass_ids)}")
        lowering_pass_id = pass_ids.pop()
        if lowering_pass_id not in registered_passes:
            raise ModelingError(f"stack_manifest_unregistered_lowering_pass:{mid}:{lowering_pass_id}")
        if schema == STACK_MANIFEST_SCHEMA and (binding_id := str(item.get("binding_id") or "").strip()):
            options["binding_id"] = binding_id
        provenance = item.get("provenance")
        prov_raw = provenance if isinstance(provenance, Mapping) else {}
        source_sha = str(prov_raw.get("source_sha256") or item.get("source_sha256") or "").strip()
        if not source_sha:
            raise ModelingError(f"stack_manifest_missing_source_sha256:{mid}")
        prov = SourceRef(
            repository=str(prov_raw.get("repository") or raw.get("repository") or ""),
            revision=str(prov_raw.get("revision") or raw.get("manifest_revision") or ""),
            relative_path=str(prov_raw.get("relative_path") or "manifest.json"),
            source_sha256=source_sha,
        )
        raw_phase_scope = item.get("phase_scope") or item.get("phases") or ()
        phase_scope: tuple[str, ...]
        if isinstance(raw_phase_scope, str):
            phase_scope = (raw_phase_scope.strip().lower(),) if raw_phase_scope.strip() else ()
        else:
            phase_scope = tuple(str(p).strip().lower() for p in _wire_items(raw_phase_scope) if str(p).strip())
        state = str(item.get("state") or "").strip()
        ref = str(item.get("ref") or "").strip()
        archs = tuple(str(a).strip().lower() for a in _wire_items(item.get("archs") or ()) if str(a).strip())
        option_pairs = tuple(sorted((str(k), v) for k, v in options.items()))
        notes = str(item.get("notes") or "")
        if not _is_manifest_binding_state(state):
            raise ModelingError(f"manifest_binding_state_invalid:{state!r}")
        if not ref:
            raise ModelingError("manifest_binding_ref_required")
        bindings.append(ManifestBinding(
            mechanism_id=mid,
            state=state,
            ref=ref,
            lowering_pass_id=lowering_pass_id,
            provenance=prov,
            models=(),
            archs=archs,
            phase_scope=phase_scope,
            capability_predicates=cap_preds,
            options=_project_manifest_options(option_pairs),
            notes=notes,
        ))
    supported_models = tuple(
        str(m).strip() for m in _wire_items(raw.get("supported_models") or ()) if str(m).strip()
    )
    unmerged_pr_models = tuple(
        str(m).strip() for m in _wire_items(raw.get("unmerged_pr_models") or ()) if str(m).strip()
    )
    return RuntimeStackProfile(
        name=str(raw.get("name") or raw.get("stack_id") or "").strip(),
        repository=str(raw.get("repository") or ""),
        description=str(raw.get("description") or ""),
        bindings=tuple(bindings),
        supported_models=supported_models,
        unmerged_pr_models=unmerged_pr_models,
    )


_packaged_profile_cache: Callable[
    [Callable[[str], RuntimeStackProfile | None]], Callable[[str], RuntimeStackProfile | None],
] = lru_cache(maxsize=32)


@_packaged_profile_cache
def _load_packaged_runtime_stack(stem: str) -> RuntimeStackProfile | None:
    path = _STACK_MANIFEST_DIR / f"{stem}.json"
    if path.is_file():
        return load_runtime_stack_manifest(path)
    return None


def resolve_runtime_stack(
    stack: str | Path | Mapping[str, _WireValue] | RuntimeStackProfile,
) -> RuntimeStackProfile:
    if isinstance(stack, RuntimeStackProfile):
        return stack
    if isinstance(stack, (Mapping, Path)):
        return load_runtime_stack_manifest(stack)
    key = str(stack or "").strip()
    norm = key.lower().replace("-", "_")
    if norm in _pending_profiles:
        return _pending_profiles[norm]
    if _profile_lookup is not None and (profile := _profile_lookup(key)).present:
        return profile.value
    if key and all(char.isalnum() or char in "-_" for char in key):
        packaged = _load_packaged_runtime_stack(norm)
        if packaged is not None:
            return packaged
    candidate = Path(key).expanduser()
    if candidate.is_file():
        return load_runtime_stack_manifest(candidate)
    raise ModelingError(f"unknown_runtime_stack:{stack}")


class _ActiveMechanism(TypedDict):
    id: str
    state: str
    ref: str | None
    options: dict[str, StackValue]
    notes: str
    refs: NotRequired[list[str]]


class _MechanismGap(TypedDict):
    mechanism_id: str
    category: str
    summary: str


class _ResolvedTrack(TypedDict):
    stack: str
    repository: str
    feature_track: str
    arch: str
    active_mechanisms: list[_ActiveMechanism]
    merged_mechanisms: list[JsonObject]
    unmerged_pr_mechanisms: list[JsonObject]
    unimplemented_gaps: list[_MechanismGap]
    explicit_included: list[str]
    explicit_excluded: list[str]


def _collapse_binding_group(
    mid: str, state: str, group: Sequence[ManifestBinding],
) -> _ActiveMechanism:
    merged_options: dict[str, StackValue] = {}
    refs: list[str] = []
    notes: list[str] = []
    for item in group:
        merged_options.update(dict(item.options))
        if item.ref and item.ref not in refs:
            refs.append(item.ref)
        if item.notes and item.notes not in notes:
            notes.append(item.notes)
    primary_ref = refs[0] if len(refs) == 1 else (", ".join(refs) if refs else None)
    entry: _ActiveMechanism = {
        "id": mid,
        "state": state,
        "ref": primary_ref,
        "options": merged_options,
        "notes": "; ".join(notes),
    }
    if len(refs) > 1:
        entry["refs"] = refs
    return entry


def assert_model_supported_by_runtime_stack(
    stack_profile: RuntimeStackProfile,
    *,
    track: str,
    model_key: str,
) -> None:
    """Enforce explicit custom-manifest model support lists on shipping/proposed tracks."""
    canonical_track = normalize_feature_track(track)
    if not (stack_profile.supported_models or stack_profile.unmerged_pr_models):
        return
    model_id = str(model_key or "").strip()
    if canonical_track == "shipping" and model_id not in stack_profile.supported_models:
        raise ModelingError(
            f"model_not_supported_by_runtime_stack:{stack_profile.name}:{model_id}:shipping"
        )
    if (
        canonical_track == "proposed"
        and model_id not in stack_profile.supported_models
        and model_id not in stack_profile.unmerged_pr_models
    ):
        raise ModelingError(
            f"model_not_supported_by_runtime_stack:{stack_profile.name}:{model_id}:proposed"
        )


@runtime_checkable
class _NamedModel(Protocol):
    @property
    def name(self) -> str: ...


def _model_name(model: _NamedModel | Mapping[str, _WireValue]) -> str:
    return model.name if isinstance(model, _NamedModel) else ""


def _manifest_bindings(
    bindings: Iterable[ManifestBinding | _WireValue],
) -> Iterable[ManifestBinding]:
    return (binding for binding in bindings if isinstance(binding, ManifestBinding))


def resolve_stack_track(
    stack_profile: RuntimeStackProfile,
    *,
    track: str,
    model_key: str = "",
    ctx: MechanismContext,
    capabilities: Mapping[str, JsonValue],
    optimizations: Sequence[str] = (),
    exclude_optimizations: Sequence[str] = (),
) -> _ResolvedTrack:
    """Resolve active mechanisms strictly via canonical ``StackTrack`` & structural predicates."""
    canonical_track = normalize_feature_track(track)
    effective_model_key = str(model_key or _model_name(ctx.model) or "").strip()
    assert_model_supported_by_runtime_stack(
        stack_profile, track=canonical_track, model_key=effective_model_key,
    )
    include_ids = tuple(str(x).strip() for x in optimizations if str(x).strip())
    exclude_ids = frozenset(str(x).strip() for x in exclude_optimizations if str(x).strip())
    for mid in (*include_ids, *exclude_ids):
        if mid not in MECHANISM_CATALOG:
            raise ModelingError(f"unknown_optimization_mechanism:{mid}")
    overlap_conflict = set(include_ids) & exclude_ids
    if overlap_conflict:
        raise ModelingError("conflicting_optimization_flags:" + ",".join(sorted(overlap_conflict)))

    phase = str((ctx.options or {}).get("phase") or "").strip().lower() or None
    merged_list: list[ManifestBinding] = []
    pr_list: list[ManifestBinding] = []
    for binding in _manifest_bindings(stack_profile.bindings):
        if not binding.matches("", ctx.arch, phase=Slot.of(phase) if phase is not None else Slot(), capabilities=Slot.of(capabilities)):
            continue
        mech = MECHANISM_CATALOG.get(binding.mechanism_id)
        if mech is None:
            continue
        b_opts = {**dict(ctx.options or {}), **dict(binding.options)}
        b_ctx = MechanismContext(
            model=ctx.model, sku=ctx.sku, arch=ctx.arch, parallel=ctx.parallel,
            caller_explicit=ctx.caller_explicit, options=b_opts,
        )
        if not mech.eligible(b_ctx):
            continue
        if binding.state == "merged":
            merged_list.append(binding)
        elif binding.state == "unmerged_pr":
            pr_list.append(binding)

    grouped_merged: dict[str, list[ManifestBinding]] = {}
    for b in merged_list:
        grouped_merged.setdefault(b.mechanism_id, []).append(b)
    grouped_pr: dict[str, list[ManifestBinding]] = {}
    for b in pr_list:
        grouped_pr.setdefault(b.mechanism_id, []).append(b)

    active_by_id: dict[str, _ActiveMechanism] = {}
    if canonical_track in {"shipping", "proposed", "target"}:
        for mid, group in grouped_merged.items():
            if mid not in exclude_ids:
                active_by_id[mid] = _collapse_binding_group(mid, "merged", group)
    if canonical_track in {"proposed", "target"}:
        for mid, group in grouped_pr.items():
            if mid not in exclude_ids:
                if mid in active_by_id:
                    merged_entry = active_by_id[mid].copy()
                    pr_entry = _collapse_binding_group(mid, "unmerged_pr", group)
                    merged_entry["options"] = {**merged_entry["options"], **pr_entry["options"]}
                    merged_entry["state"] = "unmerged_pr"
                    if pr_entry.get("ref"):
                        merged_entry["ref"] = pr_entry["ref"]
                    active_by_id[mid] = merged_entry
                else:
                    active_by_id[mid] = _collapse_binding_group(mid, "unmerged_pr", group)

    unimplemented_gaps: list[_MechanismGap] = []
    if canonical_track == "target":
        target_opts = {**dict(ctx.options or {}), "allow_extended_activation_abi": True}
        if "enable_fused_mc2" not in ctx.caller_explicit and target_opts.get("enable_fused_mc2") == 0:
            target_opts.pop("enable_fused_mc2", None)
        target_ctx = MechanismContext(
            model=ctx.model, sku=ctx.sku, arch=ctx.arch, parallel=ctx.parallel,
            caller_explicit=ctx.caller_explicit, options=target_opts,
        )
        for mid, mech in MECHANISM_CATALOG.items():
            if mid in exclude_ids:
                continue
            if phase and mech.phases and phase not in mech.phases:
                continue
            if not mech.eligible(target_ctx):
                continue
            target_entry_opts: dict[str, StackValue] = {}
            if mid == "mhc_boundary_fusion_overlap":
                target_entry_opts["unbounded_rows"] = True
            elif mid == "cann_megamoe_fusion":
                target_entry_opts["allow_extended_activation_abi"] = True
            if mid in active_by_id:
                if target_entry_opts:
                    prev = active_by_id[mid]
                    active_by_id[mid] = {
                        **prev,
                        "options": {**prev["options"], **target_entry_opts},
                    }
            else:
                active_by_id[mid] = {
                    "id": mid,
                    "state": "target_gap",
                    "ref": None,
                    "options": target_entry_opts,
                    "notes": "theoretical_target_gap",
                }
                unimplemented_gaps.append({
                    "mechanism_id": mid,
                    "category": mech.category,
                    "summary": mech.summary,
                })

    for mid in include_ids:
        if mid in active_by_id:
            continue
        mech = MECHANISM_CATALOG[mid]
        opt_ctx = MechanismContext(
            model=ctx.model, sku=ctx.sku, arch=ctx.arch, parallel=ctx.parallel,
            caller_explicit=ctx.caller_explicit,
            options={**dict(ctx.options or {}), "explicit_opt_in": True},
        )
        if mech.eligible(opt_ctx):
            active_by_id[mid] = {
                "id": mid,
                "state": "caller_override",
                "ref": None,
                "options": {},
                "notes": "caller_enabled",
            }

    ordered_active = [active_by_id[mid] for mid in MECHANISM_CATALOG if mid in active_by_id]
    return {
        "stack": stack_profile.name,
        "repository": stack_profile.repository,
        "feature_track": canonical_track,
        "arch": ctx.arch,
        "active_mechanisms": ordered_active,
        "merged_mechanisms": [b.to_dict() for b in merged_list],
        "unmerged_pr_mechanisms": [b.to_dict() for b in pr_list],
        "unimplemented_gaps": unimplemented_gaps,
        "explicit_included": list(include_ids),
        "explicit_excluded": sorted(exclude_ids),
    }


_CP_MECHANISM_METADATA = frozenset({
    "dsv41_pcp_c2_ring_gather",
    "kda_pcp_head_sharding",
    "pcp_decode_request_sharding",
    "universal_dcp_query_gather",
})


def _is_active_entry(
    entry: _ActiveMechanism | _WireValue,
) -> TypeGuard[_ActiveMechanism | Mapping[str, _WireValue]]:
    return isinstance(entry, Mapping)


def _active_mechanisms_by_id(
    report: _ResolvedTrack | Mapping[str, _WireValue],
) -> dict[_WireValue, _ActiveMechanism | Mapping[str, _WireValue]]:
    active: dict[_WireValue, _ActiveMechanism | Mapping[str, _WireValue]] = {}
    for entry in _wire_items(report["active_mechanisms"]):
        if not _is_active_entry(entry):
            raise TypeError(f"'{type(entry).__name__}' object is not subscriptable")
        active[entry["id"]] = entry
    return active


def apply_resolved_mechanisms(
    runtime_dict: _WireRecord,
    resolved_track: _ResolvedTrack | Mapping[str, _WireValue],
    base_ctx: MechanismContext,
) -> None:
    """Apply every active mechanism in deterministic catalog order."""
    excluded = tuple(_wire_items(resolved_track.get("explicit_excluded", ())))
    excluded_cp = _CP_MECHANISM_METADATA.intersection(excluded)
    if excluded_cp and (runtime_fields := runtime_dict.get("metadata")):
        runtime_dict["metadata"] = {
            key: value for key, value in _wire_record(runtime_fields, method="items").items() if key not in excluded_cp
        }
    if "universal_dcp_query_gather" in excluded_cp:
        _update_meta(runtime_dict, universal_dcp_query_gather=False)
    is_target = str(resolved_track.get("feature_track") or "").strip().lower() == "target"
    unlock_profile_mc2 = is_target and "enable_fused_mc2" not in base_ctx.caller_explicit
    if unlock_profile_mc2:
        _update_meta(runtime_dict, fused_dispatch_level=None)
    active = _active_mechanisms_by_id(resolved_track)
    for mid, mech in MECHANISM_CATALOG.items():
        entry = active.get(mid)
        if entry is None:
            continue
        opts = {**dict(base_ctx.options or {}), **_copy_wire_record(entry.get("options") or ())}
        opts["exclude_optimizations"] = excluded
        if unlock_profile_mc2 and opts.get("enable_fused_mc2") == 0:
            opts.pop("enable_fused_mc2", None)
        if entry.get("notes") == "caller_enabled":
            opts["explicit_opt_in"] = True
        ctx = MechanismContext(
            model=base_ctx.model,
            sku=base_ctx.sku,
            arch=base_ctx.arch,
            parallel=base_ctx.parallel,
            caller_explicit=base_ctx.caller_explicit,
            options=opts,
        )
        if mech.eligible(ctx):
            mech.apply(runtime_dict, ctx)


# --- Unified Software Stack Registry & Lowering-Base Resolver ---------------


@dataclass(frozen=True, slots=True)
class SoftwareStackSpec:
    """Declarative specification of one registered inference software stack."""

    name: str
    repository: str
    description: str
    profile: RuntimeStackProfile
    sources: tuple[SourceRef, ...] = ()
    default_track: str = "shipping"
    decode_capture_mode: str = "full"


class SoftwareStackRegistry:
    """Registry facade listing registered software stack profiles."""

    def __init__(self, specs: Iterable[SoftwareStackSpec] = (), /) -> None:
        self._specs: dict[str, SoftwareStackSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: SoftwareStackSpec, /) -> SoftwareStackSpec:
        key = spec.name.strip().lower()
        if not key:
            raise ModelingError("software_stack_name_required")
        self._specs[key] = spec
        return spec

    def get(self, name: str, /) -> SoftwareStackSpec:
        key = str(name or "").strip().lower()
        if key in self._specs:
            return self._specs[key]
        profile = resolve_runtime_stack(name)
        if key.replace("-", "_") == "raw_eager":
            return SoftwareStackSpec(
                name=profile.name,
                repository=profile.repository or "eager-baseline",
                description=profile.description,
                profile=profile,
                default_track="eager",
                decode_capture_mode="none",
            )
        return SoftwareStackSpec(
            name=profile.name,
            repository=profile.repository,
            description=profile.description,
            profile=profile,
        )

    def list_stacks(self) -> tuple[str, ...]:
        names = {path.stem for path in _STACK_MANIFEST_DIR.glob("*.json")}
        if _profile_names is not None:
            names.update(_profile_names())
        return tuple(sorted(self._specs.keys() | names))


_default_registry_cache: Callable[
    [Callable[[], SoftwareStackRegistry]], Callable[[], SoftwareStackRegistry],
] = lru_cache(maxsize=1)


@_default_registry_cache
def default_stack_registry() -> SoftwareStackRegistry:
    """Return the legacy facade over the active registry and packaged profiles."""
    return SoftwareStackRegistry()


StackRegistry = SoftwareStackRegistry
