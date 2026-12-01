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

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from mindie_agent.sim.feature_mechanisms import (
    STACK_MANIFEST_SCHEMA as MANIFEST_SCHEMA,
)
from mindie_agent.sim.feature_mechanisms import (
    SUPPORTED_STACK_MANIFEST_SCHEMAS,
    load_runtime_stack_manifest,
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
from mindie_agent.sim.hub.feature_resolver import FeatureMechanismResolver
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import ManifestBinding, RuntimeQuantPlan, StackTrack

from .checkpoint_registry import (
    DEFAULT_CHECKPOINTS_BY_MODEL_HW,
    lookup_default_checkpoint_repo,
    normalize_checkpoint_model_key,
)

VLLM_ASCEND_STACK_ID = "vllm-ascend"
VLLM_ASCEND_REPO = "vllm-project/vllm-ascend"
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "vllm_ascend.json"
MAX_MANIFEST_BYTES = 50 * 1024 * 1024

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
    facts = dict(getattr(model, "catalog_facts", ()) or ())
    meta = dict(getattr(model, "metadata", ()) or ())
    return str(
        facts.get("model_type") or meta.get("source_model_type") or meta.get("model_type") or ""
    ).strip().lower()


def default_checkpoint_repo(canonical_model: str, hw_family: str) -> str | None:
    """Return exact curated checkpoint repository for ``(canonical_model, hw_family)``."""
    hw = normalize_hw_family(hw_family)
    if hw not in {"a2", "a3", "a5"}:
        return None
    return lookup_default_checkpoint_repo(canonical_model, hw)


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
        kv_lower = str(kv_cache_dtype or "bf16").strip().lower()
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


@lru_cache(maxsize=1)
def load_vllm_ascend_manifest() -> dict[str, Any]:
    """Load and strictly validate packaged ``vllm-ascend`` plugin ``manifest.json``."""
    if not MANIFEST_PATH.is_file():
        raise ModelingError(f"vllm_ascend_manifest_missing:{MANIFEST_PATH}")
    if MANIFEST_PATH.stat().st_size > MAX_MANIFEST_BYTES:
        raise ModelingError(f"vllm_ascend_manifest_exceeds_50_mib:{MANIFEST_PATH}")
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema") not in SUPPORTED_STACK_MANIFEST_SCHEMAS:
        raise ModelingError("vllm_ascend_manifest_schema_invalid")
    for item in raw.get("bindings") or ():
        mech_id = str(item.get("mechanism_id") or "")
        if item.get("models"):
            raise ModelingError(f"vllm_ascend_manifest_ag014_models_forbidden:{mech_id}")
        if not str(item.get("legacy_lowering_pass_id") or item.get("lowering_pass_id") or "").strip():
            raise ModelingError(f"vllm_ascend_manifest_missing_lowering_pass_id:{mech_id}")
        prov_raw = item.get("provenance") or {}
        if not str(prov_raw.get("source_sha256") or "").strip():
            raise ModelingError(f"vllm_ascend_manifest_missing_source_sha256:{mech_id}")
    return dict(raw)


@lru_cache(maxsize=1)
def load_manifest_bindings() -> tuple[ManifestBinding, ...]:
    """Return immutable ``ManifestBinding`` records from ``manifest.json``."""
    return load_runtime_stack_manifest(load_vllm_ascend_manifest()).bindings


def _load_structural_model_if_str(model_or_name: ModelSpec | str | None) -> ModelSpec | None:
    if isinstance(model_or_name, ModelSpec):
        return model_or_name
    if isinstance(model_or_name, str) and model_or_name.strip():
        from mindie_agent.sim.model_catalog import load_model
        key = normalize_checkpoint_model_key(model_or_name)
        for cand in dict.fromkeys((model_or_name.strip(), key)):
            try:
                return load_model(cand)
            except (KeyError, FileNotFoundError, ModelingError):
                continue
    return None


def resolve_manifest_bindings(
    track: StackTrack,
    model_or_name: ModelSpec | str | None,
    arch: str,
    *,
    phase: str | None = None,
    capabilities: Mapping[str, Any] | None = None,
    parallel: ParallelSpec | None = None,
    quant_plan: RuntimeQuantPlan | None = None,
    speculative_k: int = 0,
    sp_enabled: bool = False,
) -> tuple[ManifestBinding, ...]:
    """Select active manifest bindings strictly via canonical ``StackTrack`` & structural predicates."""
    if track == "eager":
        return ()
    hw = normalize_hw_family(arch)
    if capabilities is None:
        capabilities = extract_model_capabilities(
            _load_structural_model_if_str(model_or_name), arch=hw, parallel=parallel,
            quant_plan=quant_plan, speculative_k=speculative_k, sp_enabled=sp_enabled,
        )
    return FeatureMechanismResolver.select_manifest_bindings(
        load_manifest_bindings(), track=track, arch=hw, phase=phase, capabilities=capabilities,
    )


def shipping_collective_policy(
    arch: str,
    *,
    canonical: str = "",
    role: str | None = None,
    model: ModelSpec | None = None,
) -> dict[str, Any] | None:
    """Resolve arch-disjoint shipping collective policy strictly from hardware arch and role."""
    del canonical, model
    arch_norm = normalize_hw_family(arch)
    role_norm = str(role or "").strip().lower() or "colocated"
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"shipping_collective_policy_invalid_role:{role!r}")
    if arch_norm == "a5":
        env_mode = "CCU_SCHED" if role_norm == "pd_decode" else "CCU_MS"
        return {
            "arch": "a5",
            "role": role_norm,
            "process_env_mode": env_mode,
            "executor": "ccu_ms",
            "fabric": "ub_direct",
            "oneshot_active": True,
        }
    if arch_norm == "a3":
        return {
            "arch": "a3",
            "role": role_norm,
            "process_env_mode": "AIV",
            "executor": "aiv",
            "fabric": "hccs_sw",
            "oneshot_active": True,
        }
    if arch_norm == "a2":
        return {
            "arch": "a2",
            "role": role_norm,
            "process_env_mode": "AIV",
            "executor": "aiv",
            "fabric": "hccs_8p_roce",
            "oneshot_active": True,
        }
    return None


def resolve_fused_mc2_and_mso(
    *,
    arch: str,
    model: ModelSpec,
    parallel: ParallelSpec,
    requested_fused_mc2: int | None,
    requested_mso: bool,
) -> tuple[int, bool, tuple[tuple[str, str, str], ...]]:
    """Resolve upstream ``enable_fused_mc2`` level vs MSO mutex and ISA legality."""
    hw = normalize_hw_family(arch)
    dispositions: list[tuple[str, str, str]] = []
    has_moe = bool(model.num_experts > 0 or any(p.ffn == "moe" for p in model.layer_plans))
    has_shared = bool(model.num_shared_experts > 0 or any(p.num_shared_experts > 0 for p in model.layer_plans))
    has_gated_shared = any(
        p.ffn == "moe" and bool(getattr(p, "shared_expert_gate", False))
        for p in model.layer_plans
    )
    eff_mc2 = FUSED_MC2_DISABLED
    if requested_fused_mc2 is not None:
        lvl = int(requested_fused_mc2)
        if not has_moe and lvl > FUSED_MC2_DISABLED:
            dispositions.append(("enable_fused_mc2", "rejected", "dense_model_has_no_moe_mc2"))
        elif parallel.ep <= 1 and lvl > FUSED_MC2_DISABLED:
            dispositions.append(("enable_fused_mc2", "downgraded", "mc2_requires_ep_gt_1"))
        elif lvl == FUSED_MC2_DISPATCH_FFN_COMBINE and hw != "a3":
            dispositions.append(("enable_fused_mc2", "rejected", f"level_1_dispatch_ffn_combine_a3_only:hw={hw}"))
        elif lvl == FUSED_MC2_MEGAMOE_ROUTED and hw not in {"a3", "a5"}:
            dispositions.append(("enable_fused_mc2", "rejected", f"level_2_megamoe_requires_a3_or_a5:hw={hw}"))
        elif lvl == FUSED_MC2_MEGAMOE_SHARED and hw != "a5":
            dispositions.append(("enable_fused_mc2", "downgraded", f"level_3_megamoe_shared_a5_only:hw={hw}"))
            if hw == "a3" and has_moe and parallel.ep > 1:
                eff_mc2 = FUSED_MC2_MEGAMOE_ROUTED
        elif lvl == FUSED_MC2_MEGAMOE_SHARED and not has_shared:
            eff_mc2 = FUSED_MC2_MEGAMOE_ROUTED
            dispositions.append(("enable_fused_mc2", "downgraded", "level_3_downgraded_no_shared_experts"))
        elif lvl == FUSED_MC2_MEGAMOE_SHARED and has_gated_shared:
            eff_mc2 = FUSED_MC2_MEGAMOE_ROUTED
            dispositions.append(("enable_fused_mc2", "downgraded", "level_3_downgraded_gated_shared_expert"))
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


def simulation_config(
    model_or_key: ModelSpec | str,
    sku: str,
    arch: str,
    *,
    role: str | None = None,
    model: ModelSpec | None = None,
) -> dict[str, Any]:
    """Derive vLLM-Ascend runtime defaults purely from structural ``ModelSpec``, hardware, and role."""
    if not str(sku or "").strip():
        raise ModelingError("simulation_config_sku_required")
    hw = normalize_hw_family(arch or sku)
    if hw not in {"a2", "a3", "a5"}:
        raise ModelingError(f"simulation_config_unsupported_arch:{arch!r}:{sku!r}")
    role_norm = str(role or "colocated").strip().lower()
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"simulation_config_invalid_role:{role!r}")

    spec = model if model is not None else _load_structural_model_if_str(model_or_key)
    caps = extract_model_capabilities(spec, arch=hw)
    coll = shipping_collective_policy(hw, role=role_norm, model=spec)
    env: dict[str, str] = {"VLLM_USE_V1": "1"}
    if coll and coll.get("process_env_mode"):
        env["HCCL_OP_EXPANSION_MODE"] = str(coll["process_env_mode"])

    has_latent_mla_rope = bool(
        spec is not None and any(
            p.attention == "mla"
            and p.mla_variant == "latent_mla"
            and p.cache_kind == "dense"
            and int(p.qk_rope_head_dim or 0) > 0
            and not bool(p.mla_use_nope)
            for p in spec.layer_plans
        )
    )
    mlapo = bool(has_latent_mla_rope and role_norm != "pd_prefill")
    if mlapo:
        env["VLLM_ASCEND_ENABLE_MLAPO"] = "1"

    has_latent_moe = bool(
        spec is not None and any(int(p.expert_latent_size or 0) > 0 for p in spec.layer_plans)
    )
    tutorial_flags: dict[str, Any] = {}
    if hw == "a5" and caps["has_moe"] and (caps["ffn_activation"] == "situ" or has_latent_moe):
        tutorial_flags["enable_fused_mc2"] = FUSED_MC2_DISABLED
    if hw == "a5" and caps["has_kpool_indexer"]:
        tutorial_flags["kv_cache_dtype"] = "fp8"
        tutorial_flags["indexer_kv_dtype"] = "fp8"
    elif hw in A2_A3_INT_ONLY_FAMILIES and caps["has_kpool_indexer"]:
        tutorial_flags["kv_cache_dtype"] = "int8"
    mso = bool(
        caps["has_moe"]
        and caps["has_shared_expert"]
        and int(tutorial_flags.get("enable_fused_mc2") or 0) <= FUSED_MC2_DISABLED
    )
    engram_offload = bool(spec is not None and getattr(spec, "engram", None) is not None)
    spec_meta = dict(getattr(spec, "metadata", ()) or ()) if spec is not None else {}
    if spec_meta.get("cache_allocator") == "paired_sfa":
        kv_block_size: int | None = PAIRED_SFA_DOC_BLOCK_SIZE
    elif hw == "a5" and caps["has_csa2_compressed_indexer"] and not engram_offload:
        kv_block_size = COMPRESSED_KV_BLOCK_SIZE
    else:
        kv_block_size = None
    default_quant: str | None = None
    if hw in A2_A3_INT_ONLY_FAMILIES and spec is not None and spec.quant is not None:
        q_fmts = {
            str(spec.quant.weight_format or "").strip().lower(),
            str(spec.quant.expert_weight_format or "").strip().lower(),
            str(spec.quant.name or "").strip().lower(),
        }
        if (
            caps["has_mxfp_weights"]
            or any(any(tok in fmt for tok in A5_ONLY_QUANT_TOKENS) for fmt in q_fmts)
        ):
            default_quant = "w4a8" if (caps["has_moe"] and caps["has_fp4_or_w4a8_experts"]) else "w8a8"
    q_basis = (
        "hardware_isa_int_quant_fallback" if default_quant is not None
        else "preserve_caller_no_documented_hardware_quantization"
    )
    return {
        "model": str(spec.name) if spec is not None else str(model_or_key or ""),
        "sku": str(sku).strip(),
        "hardware_arch": hw,
        "role": role_norm,
        "quant": default_quant,
        "quantization_basis": q_basis,
        "coverage": "supported_simulation_subset",
        "graph_capture_mode": "full",
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
        "sp": True,
        "mlapo": mlapo,
        "mtp_proposal_tokens": NO_MTP_PROPOSAL_TOKENS,
        "multistream_overlap_shared_expert": mso,
        "engram_cpu_offload": engram_offload,
        "kv_block_size": kv_block_size,
        "env": env,
        "tutorial_flags": tutorial_flags,
        "shipping_collective_policy": coll,
        "source": "structural_vllm_ascend_defaults",
    }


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
    "validate_vllm_ascend_quant_isa",
]
