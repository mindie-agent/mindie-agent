# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend runtime profiles, manifest loader, ISA guards, and MC2/MSO policy.

[Role] Own the packaged ``vllm-ascend`` plugin manifest (``manifest.json``),
  10-axis structural capability extraction, strict A2/A3 (INT8/INT4/C8) vs A5
  (MXFP8/MXFP4/FP8) ISA guards, workload-domain classification, structural
  collective policy, and MC2-vs-MSO mutual exclusion.
[Invariants] Strictly LLM/VLM scope (Diffusion/DiT models classify as
  ``"diffusion"`` and are rejected at the plugin boundary). Zero imports from
  ``mindie_sim.export`` or ``mindie_sim.compose`` (AG010). Zero per-model-name
  executable branches (AG014). A2/A3 never admit MXFP/FP8 weights or FP8 KV
  cache. Zero cross-generation checkpoint fallback.
[Timeouts & Locks] Single bounded read (< 50 MiB) of packaged ``manifest.json``
  cached via ``lru_cache``; no network I/O or locks.
[Side-Effect Policy] Read-only over packaged manifest; returns fresh dicts and
  immutable tuples without mutating caller inputs.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.expert_slots import (
    NGP18_REASON,
    a5_w8a8_dynamic_level3,
    megamoe_routed_geometry_supported,
    resolve_moe_route_policy,
)
from mindie_agent.sim.catalog.npu_checkpoints import declared_kv_quant_tag
from mindie_agent.sim.feature_mechanisms import (
    STACK_MANIFEST_SCHEMA as MANIFEST_SCHEMA,
)
from mindie_agent.sim.feature_mechanisms import (
    SUPPORTED_STACK_MANIFEST_SCHEMAS,
    RuntimeStackProfile,
    load_runtime_stack_manifest,
    read_stack_manifest,
)
from mindie_agent.sim.feature_mechanisms import (
    extract_model_capabilities as extract_model_capabilities,
)
from mindie_agent.sim.feature_mechanisms import (
    infer_model_workload_domain as infer_model_workload_domain,
)
from mindie_agent.sim.feature_mechanisms import (
    normalize_hw_family as normalize_hw_family,
)
from mindie_agent.sim.hub.abi_resolver import is_shipping_abi_available
from mindie_agent.sim.hub.feature_resolver import FeatureMechanismResolver
from mindie_agent.sim.hub.hardware_env import decode_hccl_expansion_mode
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)
from mindie_agent.sim.schema.common import ModelingError, capture_keys
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    normalize_json_object,
    wire_array,
    wire_integer,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import (
    CAPTURE_MODE_TO_RUNTIME,
    CaptureBucketRule,
    CaptureMode,
    ManifestBinding,
    RecipeLoweringBinding,
    RuntimeQuantPlan,
    StackTrack,
)

from .checkpoint_registry import (
    DEFAULT_CHECKPOINTS_BY_MODEL_HW,
    QWEN4_EXP_ARCHITECTURES,
    QWEN4_EXP_MODEL_TYPES,
    lookup_default_checkpoint_repo,
    normalize_checkpoint_model_key,
)

VLLM_ASCEND_STACK_ID = "vllm-ascend"
VLLM_ASCEND_REPO = "vllm-project/vllm-ascend"
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "vllm_ascend.json"

FUSED_MC2_DISABLED = 0
FUSED_MC2_DISPATCH_FFN_COMBINE = 1
FUSED_MC2_MEGAMOE_ROUTED = 2
FUSED_MC2_MEGAMOE_SHARED = 3

NO_MTP_PROPOSAL_TOKENS = 0
SINGLE_MTP_PROPOSAL_TOKEN = 1
MTP_STANDARD_PROPOSAL_TOKENS = 3
MTP_DSPARK_PROPOSAL_TOKENS = 5
PAIRED_SFA_DOC_BLOCK_SIZE = 544
COMPRESSED_KV_BLOCK_SIZE = 32
QSA_GROUP_KPOOL_RATIO = 4

A2_A3_INT_ONLY_FAMILIES = frozenset({"a2", "a3"})
A2_A3_ALLOWED_KV_DTYPES = frozenset({"bf16", "fp16", "int8", "c8", "auto", ""})
A5_ONLY_QUANT_TOKENS = ("mxfp", "fp8", "fp4")

_VALID_ROLES = frozenset({"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"})
def hardware_backend_kind(hardware: Hardware) -> str:
    """Classify a ``Hardware`` object into ``ascend`` or ``generic``."""
    if normalize_hw_family(hardware) in {"a2", "a3", "a5"}:
        return "ascend"
    probes = " ".join(
        str(x or "") for x in (
            hardware.arch_family,
            hardware.sku,
            hardware.name,
            hardware.dies[0].arch_family if hardware.dies else "",
            hardware.dies[0].compute_arch.preset if hardware.dies else "",
        )
    ).lower()
    if "ascend" in probes or "npu" in probes or "dav_" in probes:
        return "ascend"
    return "generic"


def normalize_canonical_model(model_or_name: ModelSpec | str) -> str:
    """Delegate pure checkpoint-URL slug normalization to ``checkpoint_registry``."""
    return normalize_checkpoint_model_key(model_or_name)


def resolve_model_type(model: ModelSpec) -> str:
    """Extract declared HF ``model_type`` metadata without model-name heuristics."""
    return (model.fact_model_type or model.source_model_type).strip().lower()


def _model_label(entries: tuple[tuple[str, JsonValue], ...], field: str) -> str:
    result = ""
    for key, value in entries:
        if key == field:
            result = str(value) if value and not is_wire_null(value) else ""
    return result


def default_checkpoint_repo(canonical_model: str, hw_family: str) -> LookupResult[str]:
    """Return exact curated checkpoint repository for ``(canonical_model, hw_family)``."""
    return lookup_default_checkpoint_repo(canonical_model, normalize_hw_family(hw_family))


def validate_vllm_ascend_quant_isa(
    quant_preset_or_tag: str,
    hw_family: str,
    *,
    kv_cache_dtype: str = "bf16",
    strict: bool = False,
) -> tuple[str, ...]:
    """Enforce strict A2/A3 INT-only vs A5 MXFP/FP8 ISA separation."""
    hw = normalize_hw_family(hw_family)
    warnings: list[str] = []
    if hw in A2_A3_INT_ONLY_FAMILIES:
        q_lower = str(quant_preset_or_tag or "").strip().lower()
        kv_lower = str(kv_cache_dtype or "").strip().lower()
        if any(tok in q_lower for tok in A5_ONLY_QUANT_TOKENS):
            msg = (
                f"hw_isa_incompatible:{hw}:weight_quant={quant_preset_or_tag}:"
                "A2/A3 lacks hardware FP8/MXFP; use W8A8_DYNAMIC or W4A8_DYNAMIC"
            )
            if strict:
                raise ModelingError(msg)
            warnings.append(msg)
        if kv_lower and kv_lower not in A2_A3_ALLOWED_KV_DTYPES:
            msg = (
                f"hw_isa_incompatible:{hw}:kv_cache_dtype={kv_cache_dtype}:"
                "A2/A3 supports BF16 or C8 (INT8) KV cache only"
            )
            if strict:
                raise ModelingError(msg)
            warnings.append(msg)
    return tuple(warnings)


_cache_packaged: Callable[
    [Callable[[], tuple[JsonObject, RuntimeStackProfile]]],
    Callable[[], tuple[JsonObject, RuntimeStackProfile]],
] = cache


@_cache_packaged
def _load_packaged_manifest() -> tuple[JsonObject, RuntimeStackProfile]:
    raw = read_stack_manifest(MANIFEST_PATH)
    if raw.get("schema") not in SUPPORTED_STACK_MANIFEST_SCHEMAS or raw.get("stack_id") != VLLM_ASCEND_STACK_ID:
        raise ModelingError("vllm_ascend_manifest_schema_invalid")
    return raw, load_runtime_stack_manifest(raw)


def load_vllm_ascend_manifest() -> JsonObject:
    """Return the validated packaged stack manifest."""
    return _load_packaged_manifest()[0]


def load_manifest_bindings() -> tuple[ManifestBinding, ...]:
    """Return the validated, immutable manifest bindings."""
    return _load_packaged_manifest()[1].bindings


def _load_structural_model(model_or_name: Slot[ModelSpec | str]) -> Slot[ModelSpec]:
    if not model_or_name.present:
        return EMPTY_SLOT
    value = model_or_name.value
    if isinstance(value, ModelSpec):
        return Slot.of(value)
    if value.strip():
        from mindie_agent.sim.catalog.loading import ModelCatalogMiss, load_model

        key = value.strip()
        try:
            return Slot.of(load_model(key))
        except ModelCatalogMiss:
            alias = normalize_checkpoint_model_key(key)
            if alias == key:
                raise
            return Slot.of(load_model(alias))
    return EMPTY_SLOT


def resolve_manifest_bindings(
    track: StackTrack,
    model_or_name: Slot[ModelSpec | str],
    arch: str,
    *,
    phase: Slot[str] = EMPTY_SLOT,
    capabilities: Slot[Mapping[str, bool | int | str]] = EMPTY_SLOT,
    parallel: Slot[ParallelSpec] = EMPTY_SLOT,
    quant_plan: Slot[RuntimeQuantPlan] = EMPTY_SLOT,
    speculative_k: int = 0,
    sp_enabled: bool = False,
) -> tuple[ManifestBinding, ...]:
    """Select active manifest bindings strictly via canonical ``StackTrack`` & structural predicates."""
    if track == "eager":
        return ()
    hw = normalize_hw_family(arch)
    resolved = capabilities.value if capabilities.present else extract_model_capabilities(
        model_slot.value if (model_slot := _load_structural_model(model_or_name)).present else None, arch=hw,
        parallel=parallel.value if parallel.present else None, quant_plan=quant_plan.value if quant_plan.present else None,
        speculative_k=speculative_k, sp_enabled=sp_enabled,
    )
    return FeatureMechanismResolver.select_manifest_bindings(
        load_manifest_bindings(), track=track, arch=hw, phase=phase, capabilities=resolved,
    )


def shipping_collective_policy(
    arch: str,
    *,
    canonical: str = "",
    role: Slot[str] = EMPTY_SLOT,
    model: Slot[ModelSpec] = EMPTY_SLOT,
) -> Slot[JsonObject]:
    """Resolve arch-disjoint shipping collective policy strictly from hardware arch and role."""
    del canonical, model
    arch_norm = normalize_hw_family(arch)
    role_norm = role.value_or("").strip().lower() or "colocated"
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"shipping_collective_policy_invalid_role:{role!r}")
    if arch_norm == "a5":
        return Slot.of({
            "arch": "a5",
            "role": role_norm,
            "process_env_mode": "CCU_SCHED",
            "executor": "ccu_sched",
            "fabric": "ub_direct",
            "oneshot_active": True,
            "provenance": "stack_policy",
        })
    if arch_norm == "a3":
        return Slot.of({
            "arch": "a3",
            "role": role_norm,
            "process_env_mode": "AIV",
            "executor": "aiv",
            "fabric": "hccs_sw",
            "oneshot_active": True,
            "provenance": "stack_policy",
        })
    if arch_norm == "a2":
        return Slot.of({
            "arch": "a2",
            "role": role_norm,
            "process_env_mode": "AIV",
            "executor": "aiv",
            "fabric": "hccs_8p_roce",
            "oneshot_active": True,
            "provenance": "stack_policy",
        })
    return Slot()


def resolve_fused_mc2_and_mso(
    *,
    arch: str,
    model: ModelSpec,
    parallel: ParallelSpec,
    requested_fused_mc2: Slot[int],
    requested_mso: bool,
) -> tuple[int, bool, tuple[tuple[str, str, str], ...]]:
    """Resolve upstream ``enable_fused_mc2`` level vs MSO mutex and ISA legality."""
    hw = normalize_hw_family(arch)
    dispositions: list[tuple[str, str, str]] = []
    has_moe = bool(model.num_experts > 0 or any(p.ffn == "moe" for p in model.layer_plans))
    has_shared = bool(model.num_shared_experts > 0 or any(p.num_shared_experts > 0 for p in model.layer_plans))
    eff_mc2 = FUSED_MC2_DISABLED
    if requested_fused_mc2.present:
        lvl = requested_fused_mc2.value
        if model.quant.present and a5_w8a8_dynamic_level3(hw, lvl, model.quant.value.name):
            raise ModelingError(NGP18_REASON)
        if not has_moe and lvl > FUSED_MC2_DISABLED:
            dispositions.append(("enable_fused_mc2", "rejected", "dense_model_has_no_moe_mc2"))
        elif parallel.ep <= 1 and lvl > FUSED_MC2_DISABLED:
            dispositions.append(("enable_fused_mc2", "downgraded", "mc2_requires_ep_gt_1"))
        elif FUSED_MC2_DISABLED < lvl <= FUSED_MC2_MEGAMOE_SHARED and hw not in {"a3", "a5"}:
            dispositions.append(("enable_fused_mc2", "rejected", f"fused_mc2_requires_a3_or_a5:hw={hw}:level={lvl}"))
        elif lvl in {FUSED_MC2_MEGAMOE_ROUTED, FUSED_MC2_MEGAMOE_SHARED} and not megamoe_routed_geometry_supported(model, parallel.ep):
            dispositions.append(("enable_fused_mc2", "rejected", "MX-05:fused_mc2_arch_mode_or_geometry"))
        elif FUSED_MC2_DISABLED <= lvl <= FUSED_MC2_MEGAMOE_SHARED:
            eff_mc2 = lvl
            dispositions.append(("enable_fused_mc2", "accepted", f"arch={hw}:level={lvl}"))
        else:
            dispositions.append(("enable_fused_mc2", "rejected", f"unsupported_mc2_level:{lvl}"))

    eff_mso = bool(requested_mso)
    if eff_mso and not has_shared:
        eff_mso = False
        dispositions.append(("multistream_overlap_shared_expert", "rejected", "model_has_no_shared_experts"))
    elif eff_mso and eff_mc2 > FUSED_MC2_DISABLED:
        eff_mso = False
        dispositions.append((
            "multistream_overlap_shared_expert",
            "downgraded",
            f"mutex_with_enable_fused_mc2={eff_mc2}",
        ))
    elif eff_mso:
        dispositions.append(("multistream_overlap_shared_expert", "accepted", "aux_stream_shared_expert_overlap"))
    return eff_mc2, eff_mso, tuple(dispositions)


C8_KV_TAGS = frozenset({"int8", "c8", "kv_c8", "int8_dynamic", "int8_sym", "faquant", "fakquant"})


def gqa_c8_quantization(model: ModelSpec, kv_dtype: str, *, explicit: bool) -> bool:
    """Resolve the effective C8 flag for GQA caches before transfer admission."""
    dtype = kv_dtype.strip().lower()
    if explicit and dtype and dtype not in {"auto", "none"}:
        return dtype in C8_KV_TAGS and (
            model.attention == "gqa" or any(layer.attention == "gqa" for layer in model.layer_plans)
        )
    quant = model.quant.value if model.quant.present else None
    fallback = dtype if dtype and dtype not in {"auto", "none"} else quant.kv_dtype if quant else model.kv_dtype
    gqa_layers = (layer for layer in model.layer_plans if layer.attention == "gqa")
    return any(
        ((declared_kv_quant_tag(quant, layer) if quant else "") or fallback).lower() in C8_KV_TAGS
        for layer in gqa_layers
    ) or (not model.layer_plans and model.attention == "gqa" and fallback.lower() in C8_KV_TAGS)


def simulation_config(
    model_or_key: ModelSpec | str,
    sku: str,
    arch: str,
    *,
    role: Slot[str] = EMPTY_SLOT,
    model: Slot[ModelSpec] = EMPTY_SLOT,
    hccl_op_expansion_mode: Slot[str | int] = EMPTY_SLOT,
) -> JsonObject:
    """Derive vLLM-Ascend runtime defaults purely from structural ``ModelSpec``, hardware, and role."""
    if not str(sku or "").strip():
        raise ModelingError("simulation_config_sku_required")
    hw = normalize_hw_family(arch or sku)
    if hw not in {"a2", "a3", "a5"}:
        raise ModelingError(f"simulation_config_unsupported_arch:{arch!r}:{sku!r}")
    role_norm = role.value_or("colocated").strip().lower()
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"simulation_config_invalid_role:{role!r}")

    spec = model if model.present else _load_structural_model(Slot.of(model_or_key))
    caps = extract_model_capabilities(spec.value if spec.present else None, arch=hw)
    coll = shipping_collective_policy(hw, role=Slot.of(role_norm), model=spec)
    coll_obj: JsonObject = dict(coll.value) if coll.present else {}
    if hccl_op_expansion_mode.present:
        raw_exp = hccl_op_expansion_mode.value
        if str(raw_exp).strip().upper() not in {"", "UNSPECIFIED", "0"}:
            mode_val, forced_only = decode_hccl_expansion_mode(raw_exp, hw)
            coll_obj.update(
                process_env_mode=mode_val,
                executor=mode_val.lower(),
                oneshot_active=mode_val in {"AIV", "CCU_SCHED", "CCU_MS"},
                provenance="env_explicit",
                forced_only=forced_only,
            )
    env: JsonObject = {"VLLM_USE_V1": "1"}
    if coll_obj.get("process_env_mode"):
        env["HCCL_OP_EXPANSION_MODE"] = str(coll_obj["process_env_mode"])

    has_latent_mla_rope = bool(
        spec.present and any(
            p.attention == "mla"
            and p.mla_variant == "latent_mla"
            and p.cache_kind == "dense"
            and int(p.qk_rope_head_dim or 0) > 0
            and not bool(p.mla_use_nope)
            for p in spec.value.layer_plans
        )
    )
    mlapo = bool(has_latent_mla_rope and role_norm != "pd_prefill")
    if mlapo:
        env["VLLM_ASCEND_ENABLE_MLAPO"] = "1"

    has_latent_moe = bool(
        spec.present and any(int(p.expert_latent_size or 0) > 0 for p in spec.value.layer_plans)
    )
    tutorial_flags: JsonObject = {}
    if hw == "a5" and caps["has_moe"] and (caps["ffn_activation"] == "situ" or has_latent_moe):
        tutorial_flags["enable_fused_mc2"] = FUSED_MC2_DISABLED
    if hw == "a5" and caps["has_kpool_indexer"]:
        tutorial_flags["kv_cache_dtype"] = "fp8"
        tutorial_flags["indexer_kv_dtype"] = "fp8"
    elif hw in A2_A3_INT_ONLY_FAMILIES and caps["has_kpool_indexer"]:
        tutorial_flags["kv_cache_dtype"] = "int8"
    mso = bool(caps["has_moe"] and caps["has_shared_expert"])
    engram_offload = spec.present and spec.value.engram.present
    allocator = spec.value.cache_policy.cache_allocator if spec.present else ""
    kv_block_size: Slot[int] = EMPTY_SLOT
    if allocator == "paired_sfa":
        kv_block_size = Slot.of(PAIRED_SFA_DOC_BLOCK_SIZE)
    elif hw == "a5" and caps["has_csa2_compressed_indexer"] and not engram_offload:
        kv_block_size = Slot.of(COMPRESSED_KV_BLOCK_SIZE)
    default_quant: Slot[str] = EMPTY_SLOT
    if hw in A2_A3_INT_ONLY_FAMILIES and spec.present and spec.value.quant.present:
        q_fmts = {
            str(spec.value.quant.value.weight_format or "").strip().lower(),
            str(spec.value.quant.value.expert_weight_format or "").strip().lower(),
            str(spec.value.quant.value.name or "").strip().lower(),
        }
        if (
            caps["has_mxfp_weights"]
            or any(any(tok in fmt for tok in A5_ONLY_QUANT_TOKENS) for fmt in q_fmts)
        ):
            default_quant = Slot.of("w4a8" if caps["has_moe"] and caps["has_fp4_or_w4a8_experts"] else "w8a8")
    q_basis = (
        "hardware_isa_int_quant_fallback" if default_quant.present
        else "preserve_caller_no_documented_hardware_quantization"
    )
    return {
        "model": str(spec.value.name) if spec.present else str(model_or_key or ""),
        "sku": str(sku).strip(),
        "hardware_arch": hw,
        "role": role_norm,
        "quant": default_quant.value if default_quant.present else JsonNull.NULL,
        "quantization_basis": q_basis,
        "coverage": "supported_simulation_subset",
        "graph_capture_mode": "full",
        "compilation_config": {"cudagraph_mode": "DECODE_ONLY_GRAPH_CAPTURE"},
        "sp": True,
        "mlapo": mlapo,
        "mtp_proposal_tokens": NO_MTP_PROPOSAL_TOKENS,
        "multistream_overlap_shared_expert": mso,
        "engram_cpu_offload": engram_offload,
        "kv_block_size": kv_block_size.value if kv_block_size.present else JsonNull.NULL,
        "env": env,
        "tutorial_flags": tutorial_flags,
        "mla_prolog_enabled": str(env.get("VLLM_ASCEND_ENABLE_MLAPO", "")).strip().lower()
        not in {"0", "false", "no"},
        "shipping_collective_policy": coll_obj if coll_obj else JsonNull.NULL,
        "source": "structural_vllm_ascend_defaults",
    }


_INT_WEIGHT_FORMATS = frozenset({"int8", "int4"})
_WEIGHT_NZ_ARCHES = frozenset({"a2", "a3"})
_MECHANISM_RECIPES = {
    "cann_indexer_compressor": "ascend_cann_compressor",
    "native_residual_norm": "ascend_native_norm",
    "mla_prolog_v3": "ascend_mla_prolog_v3",
    "attention_residual_prefix": "ascend_attn_res_prefix",
    "recurrent_kda_arch35": "ascend_recurrent_kda_arch35",
    "recurrent_kda_arch22": "ascend_recurrent_kda_arch22",
    "recurrent_gdn_decode": "ascend_gdn_decode",
}


def uses_integer_weights(model_spec: ModelSpec) -> bool:
    """Return True when resident target weights use integer quantization (W8/W4)."""
    if not model_spec.quant.present:
        return False
    quant = model_spec.quant.value
    return (
        quant.weight_format.strip().lower() in _INT_WEIGHT_FORMATS
        or quant.expert_weight_format.strip().lower() in _INT_WEIGHT_FORMATS
    )



def apply_arch_weight_nz_policy(
    additional: JsonObject,
    *,
    arch: str,
    model_spec: ModelSpec,
) -> None:
    """Enable FRACTAL_NZ weight layout only on A2/A3 integer weights; never on A5 MXFP."""
    if arch in _WEIGHT_NZ_ARCHES and uses_integer_weights(model_spec):
        additional.setdefault("enable_weight_nz_layout", True)
    elif arch == "a5":
        additional.pop("enable_weight_nz_layout", None)



def _runtime_record(raw: JsonValue, name: str) -> JsonObject:
    if not raw or is_wire_null(raw):
        return {}
    return normalize_json_object(raw, path=name)


def sync_moe_route_on_runtime(
    runtime_dict: JsonObject,
    *,
    arch: str,
    model_spec: ModelSpec,
    tp: int,
    strict_level3: bool = False,
) -> JsonObject:
    """Enforce upstream MC2 and MSO rules at the runtime wire boundary."""
    properties = _runtime_record(runtime_dict.get("metadata", JsonNull.NULL), "runtime metadata")
    additional = _runtime_record(properties.get("stack_extra_config", JsonNull.NULL), "stack extra config")
    previous = _runtime_record(properties.get("moe_route", JsonNull.NULL), "MoE route")
    requested = additional.get("enable_fused_mc2", JsonNull.NULL)
    if "fused_dispatch_level" in properties:
        dispatch = properties.pop("fused_dispatch_level")
        if not is_wire_null(dispatch):
            requested = dispatch
        elif requested == FUSED_MC2_DISABLED:
            requested = JsonNull.NULL
            additional.pop("enable_fused_mc2", None)
            if previous.get("requested_enable_fused_mc2") == FUSED_MC2_DISABLED:
                previous = {}
    previous_requested = previous.get("requested_enable_fused_mc2", JsonNull.NULL)
    if is_wire_null(requested) and not is_wire_null(previous_requested):
        requested = previous_requested
    mso_field = "multistream_overlap_shared_expert"
    runtime_mso = runtime_dict.get(mso_field)
    property_mso = properties.get(mso_field)
    requested_mso: Override[bool] = next((
        Override.of(value)
        for value in (
            runtime_mso,
            property_mso,
            previous.get("requested_multistream_overlap_shared_expert", JsonNull.NULL),
        )
        if isinstance(value, bool)
    ), Override())
    shared_dp = properties.get("enable_shared_expert_dp", False)
    if isinstance(requested, bool):
        raise ModelingError(f"invalid_enable_fused_mc2:{requested!r}")
    level = EMPTY_SLOT if is_wire_null(requested) else Slot.of(wire_integer(requested, "invalid_enable_fused_mc2"))
    route_arch = normalize_hw_family(arch)
    corrected_mode = level.present and (route_arch, level.value) == ("a5", FUSED_MC2_DISPATCH_FFN_COMBINE)
    rejected_mode = False
    if corrected_mode:
        axes = _runtime_record(runtime_dict["parallel"], "runtime parallel") if "parallel" in runtime_dict else {}
        ep = axes.get("ep")
        rejected_mode = not isinstance(ep, int) or ep <= 1 or not (
            model_spec.num_experts > 0 or any(layer.ffn == "moe" for layer in model_spec.layer_plans)
        )
        # The stack owns hardware eligibility. The catalog resolves model-level fusion constraints.
        route_arch = ""
    route = normalize_json_object(resolve_moe_route_policy(
        arch=route_arch,
        model=model_spec,
        requested_fused_mc2=Slot.of(FUSED_MC2_DISABLED) if rejected_mode else level,
        requested_mso=requested_mso.value_or(False),
        tp=tp,
        enable_shared_expert_dp=bool(shared_dp) and not is_wire_null(shared_dp),
        strict_level3=strict_level3,
    ))
    if rejected_mode:
        route["requested_enable_fused_mc2"] = requested
        route["shared_fusion_disabled_reason"] = "fused_mc2_requires_moe_and_ep_gt_1"
    if (
        not is_wire_null(previous_requested)
        and requested == previous.get("effective_enable_fused_mc2")
        and previous_requested != requested
    ):
        route["requested_enable_fused_mc2"] = previous_requested
        if not route["shared_fusion_disabled_reason"] and previous.get("shared_fusion_disabled_reason"):
            route["shared_fusion_disabled_reason"] = previous["shared_fusion_disabled_reason"]
    effective = route["effective_enable_fused_mc2"]
    if not is_wire_null(effective):
        additional["enable_fused_mc2"] = wire_integer(effective, "invalid_enable_fused_mc2")
    if additional:
        properties["stack_extra_config"] = additional
    else:
        properties.pop("stack_extra_config", None)
    if route["effective_multistream_overlap_shared_expert"]:
        runtime_dict["multistream_overlap_shared_expert"] = True
        properties["multistream_overlap_shared_expert"] = True
    elif requested_mso == Override.of(False) and (runtime_mso is False or property_mso is False):
        runtime_dict["multistream_overlap_shared_expert"] = False
        properties["multistream_overlap_shared_expert"] = False
    else:
        runtime_dict.pop("multistream_overlap_shared_expert", None)
        properties.pop("multistream_overlap_shared_expert", None)
    properties["moe_route"] = route
    runtime_dict["metadata"] = properties
    return route


def project_recipe_binding(binding: RecipeLoweringBinding, runtime_fields: JsonObject) -> bool:
    """Publish runtime-only options for recipes represented by stack flags."""
    if binding.recipe_id == "cann_megamoe_fusion":
        return True
    if binding.recipe_id != "vllm_ascend_mlapo_decode":
        return False
    additional = _runtime_record(runtime_fields.get("stack_extra_config", JsonNull.NULL), "stack extra config")
    additional["enable_mlapo"] = True
    runtime_fields["stack_extra_config"] = additional
    return True


def _bind_mechanism_recipe(intent: JsonValue) -> JsonValue:
    if isinstance(intent, str):
        return _MECHANISM_RECIPES.get(intent, intent)
    rule = _runtime_record(intent, "mechanism recipe")
    if "cases" in rule:
        cases: list[JsonValue] = []
        for raw in wire_array(rule["cases"], "mechanism recipe cases"):
            case = _runtime_record(raw, "mechanism recipe case")
            cases.append({**case, "binding": _bind_mechanism_recipe(case["binding"])})
        return {**rule, "cases": cases}
    return {**rule, "implementation": _bind_mechanism_recipe(rule["implementation"])}


def bind_mechanism_recipes(runtime: JsonObject, intents: Mapping[str, JsonValue], *, arch: str) -> None:
    if not intents:
        return
    kernels = _runtime_record(runtime.get("kernels", JsonNull.NULL), "runtime kernels")
    lowerings = _runtime_record(kernels.get("lowerings", JsonNull.NULL), "runtime kernel lowerings")
    for selector, intent in intents.items():
        if intent == "cann_indexer_compressor" and not is_shipping_abi_available("aclnnCompressor", arch):
            continue
        if selector not in lowerings:
            lowerings[selector] = _bind_mechanism_recipe(intent)
    kernels["lowerings"] = lowerings
    runtime["kernels"] = kernels


def runtime_capture_rule(
    runtime: Mapping[str, JsonValue], mode: CaptureMode, *, decode_requested: bool,
) -> CaptureBucketRule:
    """Decode compilation fields from the runtime wire payload."""
    compilation = _runtime_record(runtime.get("compilation_config", JsonNull.NULL), "compilation config")
    label = str(compilation.get("cudagraph_mode", "")).upper()
    if decode_requested:
        properties = _runtime_record(runtime.get("metadata", JsonNull.NULL), "runtime metadata")
        proposal = properties.get("draft_proposal_tokens", JsonNull.NULL)
        proposals = 0 if is_wire_null(proposal) or not proposal else wire_integer(proposal, "draft proposal tokens")
        resolved_mode: CaptureMode = "full" if label == "FULL" else "decode_only_graph_capture"
        return CaptureBucketRule(
            mode=resolved_mode, full_keys=tuple(capture_keys(wire_integer(runtime["max_num_seqs"], "max num seqs"), proposals)),
            verify_stride=1 + proposals,
        )
    source_modes: dict[tuple[str, str], CaptureMode] = {
        (projected, wire_label): source
        for source, (projected, wire_label) in CAPTURE_MODE_TO_RUNTIME.items()
    }
    full = runtime.get("graph_capture_keys", JsonNull.NULL)
    if not full or is_wire_null(full):
        full = runtime.get("graph_buckets", JsonNull.NULL)
    piecewise = runtime.get("piecewise_capture_keys", JsonNull.NULL)
    return CaptureBucketRule(
        mode=source_modes.get((mode, label), "decode_only_graph_capture" if mode == "full" else mode),
        full_keys=_capture_keys(full),
        piecewise_keys=_capture_keys(piecewise),
    )


_STOCK_QSA_UNSUPPORTED_RELEASES = frozenset({
    StackReleasePin.ASCEND_V0340RC1.value,
    StackReleasePin.ASCEND_NIGHTLY.value,
})
_A3_HIERARCHY_EP_ALIGNMENT = 16
_INT8_KV_DTYPES = frozenset({"int8", "c8"})


def validate_qsa_stack_release(model: ModelSpec, hw: str, stack_revision: str) -> None:
    """Reject QSA-indexed GBSA checkpoints absent from stock RC1/Nightly registries."""
    if stack_revision not in _STOCK_QSA_UNSUPPORTED_RELEASES:
        return
    if not extract_model_capabilities(model, arch=hw).get("has_qsa_indexed_gbsa"):
        return
    facts = dict(model.catalog_facts)
    architectures = facts.get("architectures")
    model_type = facts.get("model_type")
    is_exp = (
        any(name in QWEN4_EXP_ARCHITECTURES for name in architectures)
        if isinstance(architectures, (list, tuple)) and architectures
        else isinstance(model_type, str) and model_type in QWEN4_EXP_MODEL_TYPES
    )
    if not is_exp:
        raise ModelingError(
            f"stack_release_model_architecture_unsupported:{stack_revision}:"
            f"requires={StackReleasePin.ASCEND_QWEN4_PREVIEW.value}"
        )


def validate_a3_colocated_mla_int8_kv(model: ModelSpec, hw: str, role: str, kv_dtype: str) -> None:
    """Reject A3 colocated INT8 KV cache on dense MLA per upstream enable_fa_quant."""
    if normalize_hw_family(hw) != "a3" or role != "colocated" or kv_dtype not in _INT8_KV_DTYPES:
        return
    caps = extract_model_capabilities(model, arch=hw)
    if caps.get("has_mla") and not caps.get("has_mla_indexer"):
        raise ModelingError(
            f"a3_colocated_mla_int8_kv_unsupported:fa_quant_and_mla_prolog_require_pd_decode:{hw}:role={role}"
        )


def validate_mc2_hardware_guards(
    hw: str, parallel: ParallelSpec, *, combine_quant_mode: int, mc2_comm_alg: str,
) -> None:
    """Enforce CANN A3 MC2 combine-quant and 16-aligned hierarchical EP bounds."""
    arch = normalize_hw_family(hw)
    if arch != "a5" and combine_quant_mode != 0:
        raise ModelingError(f"combine_quant_mode_unsupported_arch:{arch}:mode={combine_quant_mode}")
    if (
        arch == "a3"
        and mc2_comm_alg == "hierarchy"
        and (parallel.ep < _A3_HIERARCHY_EP_ALIGNMENT or parallel.ep % _A3_HIERARCHY_EP_ALIGNMENT != 0)
    ):
        raise ModelingError(f"mc2_comm_alg_hierarchy_requires_ep16_aligned:{arch}:ep={parallel.ep}")


def _capture_keys(raw: JsonValue) -> tuple[int, ...]:
    if not raw or is_wire_null(raw):
        return ()
    return tuple(wire_integer(key, "graph capture key") for key in wire_array(raw, "graph capture keys"))


__all__ = [
    "A2_A3_ALLOWED_KV_DTYPES",
    "A2_A3_INT_ONLY_FAMILIES",
    "A5_ONLY_QUANT_TOKENS",
    "DEFAULT_CHECKPOINTS_BY_MODEL_HW",
    "FUSED_MC2_DISABLED",
    "FUSED_MC2_DISPATCH_FFN_COMBINE",
    "FUSED_MC2_MEGAMOE_ROUTED",
    "FUSED_MC2_MEGAMOE_SHARED",
    "MANIFEST_PATH",
    "MANIFEST_SCHEMA",
    "MTP_DSPARK_PROPOSAL_TOKENS",
    "MTP_STANDARD_PROPOSAL_TOKENS",
    "NO_MTP_PROPOSAL_TOKENS",
    "PAIRED_SFA_DOC_BLOCK_SIZE",
    "SINGLE_MTP_PROPOSAL_TOKEN",
    "VLLM_ASCEND_REPO",
    "VLLM_ASCEND_STACK_ID",
    "ManifestBinding",
    "default_checkpoint_repo",
    "extract_model_capabilities",
    "hardware_backend_kind",
    "infer_model_workload_domain",
    "load_manifest_bindings",
    "load_vllm_ascend_manifest",
    "normalize_canonical_model",
    "normalize_hw_family",
    "resolve_fused_mc2_and_mso",
    "resolve_manifest_bindings",
    "resolve_model_type",
    "shipping_collective_policy",
    "simulation_config",
    "validate_a3_colocated_mla_int8_kv",
    "validate_mc2_hardware_guards",
    "validate_qsa_stack_release",
    "validate_vllm_ascend_quant_isa",
]
