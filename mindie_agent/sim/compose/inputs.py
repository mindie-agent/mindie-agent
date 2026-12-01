# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware, model, quantization and speculation input resolvers for ``compose``.

[Role]
  Resolve hardware SKU and topology aliases, read bounded local model configs,
  apply quantization and structural overrides, and validate/declare auxiliary
  draft structures before runtime synthesis in ``compose_case``.

[Invariants]
  * Hardware SKUs resolve strictly against registered Ascend or custom
    profiles; unknown identifiers raise ``ModelingError("unknown_hardware_sku:...")``.
  * Local JSON metadata reads are capped at 50 MiB.
  * Direct ``prepare_speculation`` synthesis of a 1-layer EAGLE3/GQA draft
    requires explicit ``allow_synthetic_gqa=True`` and stamps mandatory
    ``is_synthetic=True`` + ``draft_provenance="synthetic_eagle3_gqa"``;
    ``compose_case`` forbids synthetic draft synthesis in simulation mode and
    never silently enables it in modeling mode.

[Timeouts & Locks]
  Bounded local JSON config reads (< 50 MiB); no network, devices, or locks.

[Side-Effect Policy]
  Pure in-memory transformations; never writes to disk or mutates caller mappings.
"""
from __future__ import annotations

import difflib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
)
from mindie_agent.sim.catalog.loading import has_builtin_model
from mindie_agent.sim.catalog.serialization import apply_model_overrides, parse_model_spec
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose.bindings import _arch_key, _ensure_registered_profiles
from mindie_agent.sim.model_catalog import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
    CATALOG,
    CONFIG_DIR,
    MODEL_ALIASES,
    customize_model_spec,
    load_model,
)
from mindie_agent.sim.schema.checkpoint import (
    CheckpointProvenance,
    CheckpointQuantMap,
    LayerQuantException,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, QuantSpec, merge_source
from mindie_agent.sim.schema.stack import WorkloadDomain, WorkUnitKind, resolve_synthetic_preset_tag
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE

MAX_METADATA_MIB = 50
BYTES_PER_KIB = 1024
BYTES_PER_GIB = BYTES_PER_KIB * BYTES_PER_KIB * BYTES_PER_KIB
NEXTN_DEFAULT_HEAD_DIM = 192
from mindie_agent.sim.backends.ascend import (
    A5_DT_96_GIB,
    A5_DT_144_GIB,
    A5_DT_425_AIC_CORES,
    A5_DT_486_AIC_CORES,
    A5_DT_547_AIC_CORES,
    DERIVED_ASCEND_SKUS,
)

PP_CAP_DEFAULT = (1, 2, 4, 8, 16)

HARDWARE_ALIASES: dict[str, str] = {
    "a2": "Ascend910B4", "910b": "Ascend910B4", "910b4": "Ascend910B4",
    "910b4-1": "Ascend910B4-1", "910b4-64g": "Ascend910B4-1",
    "a2-64g": "Ascend910B4-1", "800i-a2-64g": "Ascend910B4-1",
    "910b1": "Ascend910B1", "910b2": "Ascend910B2", "910b3": "Ascend910B3",
    "a3": "Ascend910_9392", "910c": "Ascend910_9392", "910_9392": "Ascend910_9392",
    "910_9362": "Ascend910_9362", "910_9382": "Ascend910_9382",
    "a5": "Ascend950DT_9582", "950": "Ascend950DT_9582",
    "a5-pod": "Ascend950DT_9581", "atlas-950-superpod": "Ascend950DT_9581",
    "950pr_958b": "Ascend950PR_958b", "ascend950pr_958b": "Ascend950PR_958b",
    "800i-a2": "Ascend910B4", "a2-8p": "Ascend910B4",
    "800i-a3": "Ascend910_9392",
    "800i-a3-8p": "Ascend910_9392", "a3-8p": "Ascend910_9392",
    "800i-a3-16p": "Ascend910_9392", "a3-16p": "Ascend910_9392",
    "a3-pod": "Ascend910_9392",
    "950dt-96g": "Ascend950DT_9582", "950dt-96g-pod": "Ascend950DT_9582",
    "a5-96g-pod": "Ascend950DT_9582",
    "950dt-144g": "Ascend950DT_9581", "950dt-144g-pod": "Ascend950DT_9581",
    "a5-144g-pod": "Ascend950DT_9581",
    "a5-pod-dt": "Ascend950DT_9581", "a5-pod-pr": "Ascend950PR_9579",
    "a5-server-dt": "Ascend950DT_9581", "a5-server-pr": "Ascend950PR_9579",
    "a5-server-pr-pcie-16p": "Ascend950PR_9579",
}
HARDWARE_ALIASES.update(dict.fromkeys(
    ("950pr", "ascend950pr", "950pr_a5", "ascend950pr_a5"),
    HARDWARE_ALIASES["a5-server-pr"],
))
HARDWARE_ALIASES.update(dict.fromkeys(
    ("950dt", "950dt_a5", "ascend950dt_a5", "910_9599", "ascend910_9599"),
    HARDWARE_ALIASES["a5"],
))
for _canon_dt, _short_dt in (
    ("Ascend950DT_425_96", "425-96"),
    ("Ascend950DT_486_96", "486-96"),
    ("Ascend950DT_547_96", "547-96"),
    ("Ascend950DT_547_144", "547-144"),
):
    _underscored = _short_dt.replace("-", "_")
    HARDWARE_ALIASES.update(dict.fromkeys(
        (
            _short_dt,
            _underscored,
            f"950dt_{_underscored}",
            f"950dt-{_short_dt}",
            f"ascend950dt_{_underscored}",
            f"ascend950dt-{_short_dt}",
        ),
        _canon_dt,
    ))

HARDWARE_TOPOLOGY_ALIASES: dict[str, tuple[str, str]] = {
    "800i-a2": ("Ascend910B4", "a2_standard"),
    "800i-a2-64g": ("Ascend910B4-1", "a2_standard"),
    "a2-8p": ("Ascend910B4", "a2_standard"),
    "800i-a3": ("Ascend910_9392", "a3_16p"),
    "800i-a3-8p": ("Ascend910_9392", "a3_8p"),
    "a3-8p": ("Ascend910_9392", "a3_8p"),
    "800i-a3-16p": ("Ascend910_9392", "a3_16p"),
    "a3-16p": ("Ascend910_9392", "a3_16p"),
    "a3-pod": ("Ascend910_9392", "a3_superpod"),
    "a5-pod": ("Ascend950DT_9581", "a5_pod"),
    "atlas-950-superpod": ("Ascend950DT_9581", "a5_pod"),
    "950dt-96g-pod": ("Ascend950DT_9582", "a5_pod"),
    "a5-96g-pod": ("Ascend950DT_9582", "a5_pod"),
    "950dt-144g-pod": ("Ascend950DT_9581", "a5_pod"),
    "a5-144g-pod": ("Ascend950DT_9581", "a5_pod"),
    "a5-pod-dt": ("Ascend950DT_9581", "a5_pod"),
    "a5-pod-pr": ("Ascend950PR_9579", "a5_pod"),
    "a5-server-dt": ("Ascend950DT_9581", "a5_server"),
    "a5-server-pr": ("Ascend950PR_9579", "a5_server"),
    "a5-server-pr-pcie-16p": ("Ascend950PR_9579", "a5_pcie_16p"),
}

_QUANT_ALIASES: dict[str, str] = {
    "w8a8_mxfp": "mxfp8",
    "w8a8-mxfp": "mxfp8",
    "w8a8_mxfp8": "mxfp8",
    "w8a8-mxfp8": "mxfp8",
    "c8": "int8",
}

_SUGGESTION_LIMIT = 5
_SUGGESTION_CUTOFF = 0.35
_DIFFUSION_DOMAIN_TOKENS = (
    "dit", "diffusion", "hunyuan_video", "hunyuan-video",
    "wan", "flux", "sd3", "cogvideo", "sora",
)
_DIFFUSION_DOMAIN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"(?:mm|st|u)?dit(?:\d+(?:\.\d+)?)?|pixart(?:[-_]?alpha|[-_]?sigma)?|"
    r"diffusion|unet(?:\d+d)?|hunyuan[-_]?video|wan(?:\d+(?:\.\d+)?)?|"
    r"flux(?:\d+(?:\.\d+)?)?|sd3(?:\.\d+)?|sdxl|cogvideox?|(?:open[-_]?)?sora"
    r")(?:$|[^a-z0-9]|(?:transformer(?:\d+d)?|condition|diffusion|model|pipeline))"
)
_CANONICAL_PROJECTION_PRESETS = frozenset({
    "mxfp8", "mxfp8_mxfp4", "mxfp4_routed_only", "mxfp4_all", "mxfp4",
    "w4a8_mxfp", "w4a4_mxfp4", "fp8", "w8a8", "w8a8_dynamic",
    "w8a8_static", "w8a8_mix", "w4a8", "w4a8_dynamic", "w4a16",
    "bf16", "fp16", "fp32", "none",
})
_MXFP4_FMT_TOKENS = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"})
_FP8_FMT_TOKENS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mx_fp8", "mxfp8_e4m3"})
_MX_SCALE_FMT_TOKENS = frozenset({"fp8_e8m0", "ue8m0", "e8m0"})
_INT4_FMT_TOKENS = frozenset({"int4", "int4_weight", "w4a8", "w4a16"})
_AUTO_VA_QUANT_TOKENS = frozenset({"auto_va", "auto"})
_MX_FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})
_MX_FP4_FORMATS = frozenset({"mxfp4", "fp4", "fp4_e2m1"})
_MX_PROFILE_KEYS = frozenset({"mxfp8", "mxfp4", "mxfp8_mxfp4", "w4a8_mxfp", "w4a4_mxfp4"})
_INT8_PROFILE_KEYS = frozenset({"w8a8", "w8a8_dynamic", "w8a8_int8", "int8"})
_INT4_PROFILE_KEYS = frozenset({"w4a8", "w4a8_dynamic", "w4a8-int8"})


_WEIGHT_FORMAT_KEYS = frozenset({"weight_format", "expert_weight_format"})
_CUSTOM_TEMPLATE_SKU = "CUSTOM_SKU_TEMPLATE"
_CUSTOM_HARDWARE_DECL_KEYS = frozenset({
    "archetype", "hbm_gb", "hbm_bw_gbps", "cube_fp16_tflops", "vector_fp32_tflops",
    "cube_fp8_tflops", "cube_int8_tops", "cube_mxfp4_tflops", "l2_mb", "ub_kb",
    "l1_kb", "aic_count", "aiv_count", "max_dies", "dies_per_package",
})
_FLOAT_CANON_MAP: dict[str, str] = {
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32",
}


def _collect_weight_formats_nested(obj: Any, fmts: set[str]) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if key in _WEIGHT_FORMAT_KEYS and isinstance(value, str) and value.strip():
                fmts.add(value.strip().lower())
            elif isinstance(value, (Mapping, tuple, list)):
                _collect_weight_formats_nested(value, fmts)
        return
    if isinstance(obj, (tuple, list)):
        if (
            len(obj) == 2
            and isinstance(obj[0], str)
            and obj[0] in _WEIGHT_FORMAT_KEYS
            and isinstance(obj[1], str)
            and obj[1].strip()
        ):
            fmts.add(obj[1].strip().lower())
            return
        for item in obj:
            if isinstance(item, (Mapping, tuple, list)):
                _collect_weight_formats_nested(item, fmts)


def _qspec_weight_formats(
    qspec: QuantSpec,
    *,
    model_spec: ModelSpec | None = None,
) -> set[str]:
    if getattr(qspec, "layer_quant_overrides", ()) and model_spec is not None and getattr(model_spec, "layer_plans", ()):
        from mindie_agent.sim.catalog.quant import projection_quant
        fmts: set[str] = set()
        for plan in model_spec.layer_plans:
            layer_q = projection_quant(qspec, plan)
            fmts.add(str(layer_q.weight_format).lower())
            fmts.add(str(layer_q.expert_weight_format).lower())
            _collect_weight_formats_nested(getattr(layer_q, "category_overrides", ()), fmts)
            _collect_weight_formats_nested(getattr(layer_q, "expert_quant_overrides", ()), fmts)
        return fmts
    fmts = {str(qspec.weight_format).lower(), str(qspec.expert_weight_format).lower()}
    _collect_weight_formats_nested(getattr(qspec, "category_overrides", ()), fmts)
    _collect_weight_formats_nested(getattr(qspec, "expert_quant_overrides", ()), fmts)
    if getattr(qspec, "layer_quant_overrides", ()):
        _collect_weight_formats_nested(qspec.layer_quant_overrides_dict(), fmts)
    return fmts


def curated_quant_compatible_with_profile(
    ckpt_qspec: QuantSpec | None,
    profile_quant: str | None,
    *,
    model_spec: ModelSpec | None = None,
    mlapo: bool = False,
) -> bool:
    """Return True when a curated checkpoint matches the profile's precision family."""
    if ckpt_qspec is None or not profile_quant:
        return False
    pq = str(profile_quant).strip().lower()
    if pq == "mxfp4_routed_only":
        return False
    if mlapo and model_spec is not None and any(
        p.attention == "mla" and (p.indexer or p.owns_topk or p.index_query_per_layer)
        for p in model_spec.layer_plans
    ):
        proj_act = str(ckpt_qspec.for_category("mla.q_b").activation_format).strip().lower()
        idx_act = str(ckpt_qspec.for_category("indexer.wq").activation_format).strip().lower()
        native_act = str(model_spec.activation_dtype or "bf16").strip().lower()
        if proj_act != native_act and idx_act != proj_act:
            return False
    fmts = _qspec_weight_formats(ckpt_qspec, model_spec=model_spec)
    has_int = bool(fmts & {"int8", "int4"})
    has_fp8 = bool(fmts & _MX_FP8_FORMATS)
    has_fp4 = bool(fmts & _MX_FP4_FORMATS)
    if pq in _MX_PROFILE_KEYS:
        if has_int or not (has_fp8 or has_fp4):
            return False
        if pq == "mxfp8":
            return has_fp8 and not has_fp4
        return has_fp4
    if pq in _INT8_PROFILE_KEYS:
        return "int8" in fmts and "int4" not in fmts and not (has_fp8 or has_fp4)
    if pq in _INT4_PROFILE_KEYS:
        return "int4" in fmts and not (has_fp8 or has_fp4)
    return False
_CHECKPOINT_NATIVE_QUANT_TOKENS = frozenset({"checkpoint", "native"})
_UNQUANTIZED_QUANT_TOKENS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "none"})
DEFAULT_CONTEXT_TOKENS_FOR_QUANT = 4096


def canonical_quant_preset_key(qspec: QuantSpec | Mapping[str, Any] | None) -> str | None:
    """Derive canonical stack projection preset key from a ``QuantSpec`` or mapping.

    Returns ``None`` for native unquantized float specifications so downstream
    resolvers classify them as ``unquantized_native`` without passing arbitrary
    user/test ``QuantSpec.name`` labels as checkpoint quantization tags.
    """
    if qspec is None:
        return None
    if isinstance(qspec, Mapping):
        raw_name = str(qspec.get("name") or "").strip().lower()
        wf = str(qspec.get("weight_format") or "").strip().lower().replace("-", "_")
        ewf = str(qspec.get("expert_weight_format") or wf).strip().lower().replace("-", "_")
        af = str(qspec.get("activation_format") or "").strip().lower().replace("-", "_")
        sf = str(qspec.get("scale_format") or "").strip().lower().replace("-", "_")
    else:
        raw_name = str(qspec.name or "").strip().lower()
        wf = str(qspec.weight_format or "").strip().lower().replace("-", "_")
        ewf = str(qspec.expert_weight_format or wf).strip().lower().replace("-", "_")
        af = str(qspec.activation_format or "").strip().lower().replace("-", "_")
        sf = str(qspec.scale_format or "").strip().lower().replace("-", "_")
    norm_name = _QUANT_ALIASES.get(raw_name, raw_name)
    unquant_fmts = _UNQUANTIZED_QUANT_TOKENS | {""}
    if wf in unquant_fmts and ewf in unquant_fmts:
        if norm_name in {"w8a8", "w8a8_dynamic", "w8a8_static", "w8a8_mix", "w4a8", "w4a8_dynamic", "w4a16", "fp8", "mxfp8", "mxfp4", "mxfp8_mxfp4", "mxfp4_routed_only", "mxfp4_all"}:
            return norm_name
        return None
    if norm_name in _CANONICAL_PROJECTION_PRESETS and norm_name not in _UNQUANTIZED_QUANT_TOKENS:
        return norm_name
    if ewf in _MXFP4_FMT_TOKENS or wf in _MXFP4_FMT_TOKENS:
        if wf in _MXFP4_FMT_TOKENS:
            return "mxfp4_all" if af in _FP8_FMT_TOKENS else "w4a4_mxfp4"
        if wf in _FP8_FMT_TOKENS:
            return "mxfp8_mxfp4"
        return "mxfp4_routed_only"
    if wf in _FP8_FMT_TOKENS or ewf in _FP8_FMT_TOKENS:
        return "mxfp8" if sf in _MX_SCALE_FMT_TOKENS else "fp8"
    if ewf in _INT4_FMT_TOKENS or wf in _INT4_FMT_TOKENS:
        return "w4a8" if af == "int8" else "w4a16"
    if wf in {"int8", "w8a8"} or ewf in {"int8", "w8a8"} or af == "int8":
        return "w8a8"
    return None


_QUANT_AFFECTING_OVERRIDE_KEYS = frozenset({
    "weight_format", "expert_weight_format", "activation_format",
    "weight_block", "expert_block", "scale_format", "scale_bytes",
    "weight_symmetric", "expert_quant_count", "expert_quant_overrides",
})
_EXPERT_OVERRIDE_CATS = frozenset({"routed_expert", "dspark_routed_expert"})


def _explicit_float_dtype(
    quant: str | Mapping[str, Any] | QuantSpec | None,
    fallback_native: str,
) -> str:
    if isinstance(quant, str):
        return _FLOAT_CANON_MAP.get(quant.strip().lower(), fallback_native)
    if isinstance(quant, QuantSpec):
        wf = str(quant.weight_format or "").strip().lower()
        ewf = str(quant.expert_weight_format or wf).strip().lower()
        unquant = _UNQUANTIZED_QUANT_TOKENS | {""}
        if wf in unquant and ewf in unquant:
            candidates = (quant.weight_format, quant.native_format, quant.activation_format, quant.name)
        else:
            candidates = (quant.native_format, quant.activation_format, quant.weight_format, quant.name)
    elif isinstance(quant, Mapping):
        wf = str(quant.get("weight_format") or "").strip().lower()
        ewf = str(quant.get("expert_weight_format") or wf).strip().lower()
        unquant = _UNQUANTIZED_QUANT_TOKENS | {""}
        if wf in unquant and ewf in unquant:
            candidates = (quant.get("weight_format"), quant.get("native_format"), quant.get("activation_format"), quant.get("name"))
        else:
            candidates = (quant.get("native_format"), quant.get("activation_format"), quant.get("weight_format"), quant.get("name"))
    else:
        return fallback_native
    for raw in candidates:
        mapped = _FLOAT_CANON_MAP.get(str(raw or "").strip().lower())
        if mapped:
            return mapped
    return fallback_native


def _plan_tensor_category_pairs(plan: Any) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    attn = str(getattr(plan, "attention", "gqa") or "gqa").lower()
    if attn == "mla":
        pairs.extend([
            ("model.layers.*.self_attn.q_a_proj.weight", "mla.q_a"),
            ("model.layers.*.self_attn.q_b_proj.weight", "mla.q_b"),
            ("model.layers.*.self_attn.kv_a_proj_with_mqa.weight", "mla.kv_a"),
            ("model.layers.*.self_attn.kv_b_proj.weight", "mla_absorb"),
            ("model.layers.*.self_attn.o_proj.weight", "mla.o"),
        ])
        if getattr(plan, "mla_output_gate", False):
            pairs.append(("model.layers.*.self_attn.g_proj.weight", "mla.g"))
        if getattr(plan, "indexer", False):
            pairs.append(("model.layers.*.self_attn.indexer.wk.weight", "indexer.wk"))
            pairs.append(("model.layers.*.self_attn.indexer.weights_proj.weight", "indexer.weights"))
    elif attn == "gdn":
        pairs.extend([
            ("model.layers.*.linear_attn.in_proj_qkv.weight", "gdn.qkvz"),
            ("model.layers.*.linear_attn.in_proj_z.weight", "gdn.qkvz"),
            ("model.layers.*.linear_attn.in_proj_b.weight", "gdn.beta_alpha"),
            ("model.layers.*.linear_attn.in_proj_a.weight", "gdn.beta_alpha"),
            ("model.layers.*.linear_attn.out_proj.weight", "gdn.o"),
        ])
    elif attn == "kda":
        pairs.extend([
            ("model.layers.*.self_attn.q_proj.weight", "kda.q"),
            ("model.layers.*.self_attn.k_proj.weight", "kda.k"),
            ("model.layers.*.self_attn.v_proj.weight", "kda.v"),
            ("model.layers.*.self_attn.o_proj.weight", "kda.o"),
            ("model.layers.*.self_attn.b_proj.weight", "kda.b"),
            ("model.layers.*.self_attn.f_a_proj.weight", "kda.f_a"),
            ("model.layers.*.self_attn.f_b_proj.weight", "kda.f_b"),
            ("model.layers.*.self_attn.g_a_proj.weight", "kda.g"),
            ("model.layers.*.self_attn.g_b_proj.weight", "kda.g"),
            ("model.layers.*.self_attn.g_proj.weight", "kda.g"),
        ])
    else:
        pairs.extend([
            ("model.layers.*.self_attn.q_proj.weight", "attn.qkv"),
            ("model.layers.*.self_attn.k_proj.weight", "attn.qkv"),
            ("model.layers.*.self_attn.v_proj.weight", "attn.qkv"),
            ("model.layers.*.self_attn.o_proj.weight", "attn.o"),
        ])
        if getattr(plan, "indexer", False):
            pairs.append(("model.layers.*.self_attn.index_q_proj.weight", "indexer.wq"))
            pairs.append(("model.layers.*.self_attn.index_k_proj.weight", "indexer.wk"))
    if int(getattr(plan, "residual_block_size", 0) or 0) > 0:
        pairs.append(("model.layers.*.self_attention_res_proj.weight", "attn_res_proj"))
        pairs.append(("model.layers.*.mlp_res_proj.weight", "attn_res_proj"))
    if str(getattr(plan, "ffn", "dense") or "dense").lower() == "moe":
        if int(getattr(plan, "expert_latent_size", 0) or 0) > 0:
            pairs.append(("model.layers.*.mlp.latent_proj.weight", "latent_moe"))
        pairs.extend([
            ("model.layers.*.mlp.experts.*.gate_proj.weight", "routed_expert"),
            ("model.layers.*.mlp.experts.*.up_proj.weight", "routed_expert"),
            ("model.layers.*.mlp.experts.*.down_proj.weight", "routed_expert"),
        ])
        if int(getattr(plan, "num_shared_experts", 0) or 0) > 0:
            pairs.extend([
                ("model.layers.*.mlp.shared_experts.gate_proj.weight", "shared_expert"),
                ("model.layers.*.mlp.shared_experts.up_proj.weight", "shared_expert"),
                ("model.layers.*.mlp.shared_experts.down_proj.weight", "shared_expert"),
            ])
    else:
        pairs.extend([
            ("model.layers.*.mlp.gate_proj.weight", "dense_mlp.gate"),
            ("model.layers.*.mlp.up_proj.weight", "dense_mlp.up"),
            ("model.layers.*.mlp.down_proj.weight", "dense_mlp.down"),
        ])
    return tuple(pairs)


def _category_touched_by_override(category: str, touched_cats: set[str]) -> bool:
    if category in touched_cats:
        return True
    if category == "mla_absorb" and "mla" in touched_cats:
        return True
    parts = category.split(".")
    for idx in range(1, len(parts)):
        if ".".join(parts[:idx]) in touched_cats:
            return True
    return False


def _override_mapping_affects_quant(fields: Any) -> bool:
    if isinstance(fields, Mapping):
        return bool(set(fields.keys()) & _QUANT_AFFECTING_OVERRIDE_KEYS)
    if isinstance(fields, (tuple, list)):
        return any(
            isinstance(item, (tuple, list)) and len(item) == 2 and str(item[0]) in _QUANT_AFFECTING_OVERRIDE_KEYS
            for item in fields
        )
    return False


def _layer_override_touched_cats(layer_ov: Any) -> tuple[bool, set[str]]:
    if layer_ov is None:
        return False, set()
    if isinstance(layer_ov, QuantSpec):
        return True, {k for k, f in layer_ov.category_overrides if _override_mapping_affects_quant(f)}
    if isinstance(layer_ov, Mapping):
        all_touched = any(k in layer_ov for k in ("weight_format", "expert_weight_format", "activation_format"))
        sub = layer_ov.get("category_overrides")
        cats = (
            {str(k) for k, v in sub.items() if _override_mapping_affects_quant(v)}
            if isinstance(sub, Mapping)
            else set()
        )
        return all_touched, cats
    return False, set()


def _tag_from_classified_quant(
    cat: str,
    layer_q: QuantSpec,
    *,
    eff_native: str,
    classify_fn: Any,
) -> str:
    wtq = classify_fn(cat, layer_q, native_format=eff_native)
    tag = wtq.raw_tag
    if tag == "W8A16":
        return "W8A16_GPTQ"
    if tag == "W8A8_DYNAMIC" and "static" in str(layer_q.name or "").lower():
        return "W8A8_STATIC"
    if tag == "FLOAT" and wtq.weight_format in _FLOAT_CANON_MAP and _FLOAT_CANON_MAP[wtq.weight_format] != eff_native:
        return _FLOAT_CANON_MAP[wtq.weight_format].upper()
    return tag


def _emit_role_exceptions(
    grouped: dict[tuple[str, str, tuple[int, ...]], set[int]],
    *,
    pattern: str,
    cat: str,
    layer_q: QuantSpec,
    lid: int,
    eff_native: str,
    classify_fn: Any,
) -> None:
    if cat in _EXPERT_OVERRIDE_CATS:
        resolved_cat = layer_q.for_category(cat)
        if resolved_cat.expert_quant_overrides:
            for eids, _fields in resolved_cat.expert_quant_overrides:
                exp_q = resolved_cat.for_expert(eids[0])
                exp_tag = _tag_from_classified_quant(cat, exp_q, eff_native=eff_native, classify_fn=classify_fn)
                grouped.setdefault((pattern, exp_tag, tuple(eids)), set()).add(lid)
            return
    tag = _tag_from_classified_quant(cat, layer_q, eff_native=eff_native, classify_fn=classify_fn)
    grouped.setdefault((pattern, tag, ()), set()).add(lid)


_CAUSAL_LM_ARCH_SUFFIXES = ("forcausallm", "lmheadmodel")


def _matches_diffusion_domain(text: str) -> bool:
    norm = str(text or "").strip().lower()
    return bool(norm) and (_DIFFUSION_DOMAIN_RE.search(norm) is not None)


def _declares_causal_lm_architecture(facts: Mapping[str, Any]) -> bool:
    raw_arches = facts.get("architectures")
    if isinstance(raw_arches, str):
        arches = (raw_arches,)
    elif isinstance(raw_arches, (tuple, list)):
        arches = tuple(str(a or "") for a in raw_arches)
    else:
        return False
    return any(arch.strip().lower().endswith(_CAUSAL_LM_ARCH_SUFFIXES) for arch in arches)


def _build_override_layer_exceptions(
    qspec: QuantSpec | None,
    model_spec: ModelSpec | None,
    *,
    eff_native: str,
) -> tuple[LayerQuantException, ...]:
    if qspec is None or model_spec is None or not getattr(model_spec, "layer_plans", ()):
        return ()
    from mindie_agent.sim.catalog.checkpoint_reader import STANDARD_UNQUANTIZED_EXCLUSIONS
    from mindie_agent.sim.catalog.npu_checkpoints import _classify_from_quant_spec
    from mindie_agent.sim.catalog.quant import lookup_layer_quant_override, projection_quant

    preset = canonical_quant_preset_key(qspec)
    base_q = replace(
        qspec,
        category_overrides=(),
        layer_quant_overrides=(),
        expert_quant_overrides=(),
    )
    preset_dense_tag = (
        resolve_synthetic_preset_tag(preset, is_routed_expert=False) if preset else "FLOAT"
    )
    preset_expert_tag = (
        resolve_synthetic_preset_tag(preset, is_routed_expert=True) if preset else "FLOAT"
    )
    actual_dense_tag = _tag_from_classified_quant(
        "attn.qkv", base_q, eff_native=eff_native, classify_fn=_classify_from_quant_spec,
    )
    actual_expert_tag = _tag_from_classified_quant(
        "routed_expert", base_q, eff_native=eff_native, classify_fn=_classify_from_quant_spec,
    )
    dense_mismatch = actual_dense_tag.upper() != preset_dense_tag.upper()
    expert_mismatch = actual_expert_tag.upper() != preset_expert_tag.upper()
    extra_exclusions = {
        str(cat)
        for cat in getattr(qspec, "exclusions", ())
        if str(cat) not in STANDARD_UNQUANTIZED_EXCLUSIONS
        and (
            preset_expert_tag.upper() != "FLOAT"
            if str(cat) in _EXPERT_OVERRIDE_CATS
            else preset_dense_tag.upper() != "FLOAT"
        )
    }
    has_ov = bool(
        getattr(qspec, "category_overrides", ())
        or getattr(qspec, "layer_quant_overrides", ())
        or getattr(qspec, "expert_quant_overrides", ())
        or extra_exclusions
        or dense_mismatch
        or expert_mismatch
    )
    if not has_ov:
        return ()

    global_ov_cats = {
        str(k) for k, f in qspec.category_overrides if _override_mapping_affects_quant(f)
    }
    global_ov_cats.update(extra_exclusions)
    if getattr(qspec, "expert_quant_overrides", ()):
        global_ov_cats.add("routed_expert")
    layer_ov_dict = qspec.layer_quant_overrides_dict() if qspec.layer_quant_overrides else {}
    grouped: dict[tuple[str, str, tuple[int, ...]], set[int]] = {}
    for plan in model_spec.layer_plans:
        layer_ov = lookup_layer_quant_override(layer_ov_dict, plan) if layer_ov_dict else None
        all_touched, layer_cats = _layer_override_touched_cats(layer_ov)
        touched = global_ov_cats | layer_cats
        if not (touched or all_touched or dense_mismatch or expert_mismatch):
            continue
        layer_q = projection_quant(qspec, plan)
        native_id = int(getattr(plan, "native_layer_id", -1))
        lid = native_id if native_id >= 0 else int(plan.index)
        for pattern, cat in _plan_tensor_category_pairs(plan):
            is_dense_role = cat not in _EXPERT_OVERRIDE_CATS
            role_mixed = (
                (dense_mismatch and is_dense_role)
                or (expert_mismatch and not is_dense_role)
            )
            if not (all_touched or _category_touched_by_override(cat, touched) or role_mixed):
                continue
            _emit_role_exceptions(
                grouped,
                pattern=pattern,
                cat=cat,
                layer_q=layer_q,
                lid=lid,
                eff_native=eff_native,
                classify_fn=_classify_from_quant_spec,
            )

    return tuple(
        LayerQuantException(
            pattern=pat,
            scope="target",
            layer_indices=tuple(sorted(lids)),
            raw_tag=tag,
            expert_indices=eids,
        )
        for (pat, tag, eids), lids in sorted(grouped.items())
        if lids
    )


def synthetic_checkpoint_quant_map(
    model_spec: ModelSpec,
    *,
    canon: str,
    native_dtype: str = "bf16",
) -> CheckpointQuantMap:
    """Build an explicit-preset or unquantized ``CheckpointQuantMap`` from ``model_spec.quant``."""
    eff_native = _explicit_float_dtype(model_spec.quant, native_dtype)
    exceptions = _build_override_layer_exceptions(
        model_spec.quant, model_spec, eff_native=eff_native,
    )
    preset = canonical_quant_preset_key(model_spec.quant)
    if preset is None:
        return CheckpointQuantMap(
            provenance=CheckpointProvenance(
                f"native/{canon or model_spec.name}", "unquantized_native", origin="unquantized_native",
            ),
            native_float_dtype=eff_native,
            layer_exceptions=exceptions,
        )
    return CheckpointQuantMap(
        provenance=CheckpointProvenance(
            f"explicit-preset/{preset}", "explicit_synthetic_preset", origin="explicit_synthetic_preset",
        ),
        native_float_dtype=eff_native,
        model_quant_type=preset,
        layer_exceptions=exceptions,
    )


def infer_workload_domain(model_spec: ModelSpec) -> WorkloadDomain:
    """Classify a ``ModelSpec`` structurally into ``llm`` / ``vlm`` / ``diffusion``."""
    meta = dict(getattr(model_spec, "metadata", ()) or ())
    facts = dict(getattr(model_spec, "catalog_facts", ()) or ())
    explicit = str(meta.get("domain") or facts.get("workload_domain") or "").strip().lower()
    if explicit in {"llm", "vlm", "diffusion", "custom"}:
        return explicit  # type: ignore[return-value]
    for plan in model_spec.layer_plans:
        arch = str(getattr(plan, "architecture", "") or "").lower()
        if _matches_diffusion_domain(arch):
            return "diffusion"
    if not _declares_causal_lm_architecture(facts):
        model_type = str(facts.get("model_type") or facts.get("family") or "").strip().lower()
        if _matches_diffusion_domain(model_type):
            return "diffusion"
    if model_spec.vision is not None or bool(facts.get("vision_present")):
        return "vlm"
    return "llm"


def default_work_unit_for_domain(domain: WorkloadDomain) -> WorkUnitKind:
    """Return canonical default work-unit kind for one ``WorkloadDomain``."""
    if domain == "diffusion":
        return "denoise_timestep"
    if domain == "custom":
        return "custom_step"
    return "prefill_decode_step"


def _sku_hbm_gib(sku: str, reg: Mapping[str, Any]) -> int | None:
    entry = reg.get(sku)
    if not isinstance(entry, Mapping):
        return None
    mem = entry.get("memory_bytes")
    if mem is None and isinstance(entry.get("device"), Mapping):
        mem = entry["device"].get("memory_bytes")
    return int(round(float(mem) / BYTES_PER_GIB)) if mem else None


def _format_sku_suggestions(raw: str, reg: Mapping[str, Any]) -> str:
    pool = sorted(set(reg) | set(HARDWARE_ALIASES))
    matches = difflib.get_close_matches(
        str(raw).strip(), pool, n=_SUGGESTION_LIMIT, cutoff=_SUGGESTION_CUTOFF,
    )
    if not matches:
        matches = ["Ascend950DT_9582", "Ascend950DT_9581", "Ascend910_9392", "Ascend910B4", "950dt-96g-pod"]
    parts: list[str] = []
    for item in matches:
        canon = HARDWARE_ALIASES.get(item.lower(), item)
        gib = _sku_hbm_gib(canon, reg)
        preset = HARDWARE_TOPOLOGY_ALIASES.get(item.lower(), ("", ""))[1]
        detail = ", ".join(p for p in (f"{gib}GiB" if gib else "", f"preset={preset}" if preset else "") if p)
        parts.append(f"{item} ({detail})" if detail else item)
    presets = ", ".join(sorted(ASCEND_TOPOLOGY_PRESETS))
    return f"closest valid: {', '.join(parts)}; presets: {presets}"


def _format_model_suggestions(raw: str) -> str:
    pool = sorted(set(CATALOG) | set(MODEL_ALIASES) | set(ARCHITECTURE_PRESET_CATALOG))
    matches = difflib.get_close_matches(
        str(raw).strip().lower(), pool, n=_SUGGESTION_LIMIT, cutoff=_SUGGESTION_CUTOFF,
    ) or sorted(CATALOG)[:_SUGGESTION_LIMIT]
    return f"closest valid: {', '.join(matches)}; or pass a path to HuggingFace config.json or model directory"


def _format_quant_suggestions(raw: str) -> str:
    from mindie_agent.sim.catalog.quant import QUANTIZATION_PRESETS
    pool = sorted(set(QUANTIZATION_PRESETS) | set(_QUANT_ALIASES))
    matches = difflib.get_close_matches(
        str(raw).strip().lower(), pool, n=_SUGGESTION_LIMIT, cutoff=_SUGGESTION_CUTOFF,
    ) or ["bf16", "fp16", "w8a8", "w4a8", "mxfp8", "mxfp4", "fp8"]
    return f"closest valid: {', '.join(matches)}"


def resolve_hardware_sku(hardware: str) -> str:
    """Resolve a hardware alias or exact SKU name against registered profiles."""
    reg = {**_ensure_registered_profiles(), **DERIVED_ASCEND_SKUS}
    if not isinstance(hardware, str) or not hardware.strip():
        raise ModelingError(f"unknown_hardware_sku:{hardware} — {_format_sku_suggestions(str(hardware), reg)}")
    raw = hardware.strip()
    lower = raw.lower()
    if lower in HARDWARE_ALIASES:
        sku = HARDWARE_ALIASES[lower]
        if sku in reg:
            return sku
    if raw in reg:
        return raw
    for registered_sku in reg:
        if registered_sku.lower() == lower:
            return registered_sku
    from mindie_agent.sim.custom_hardware import resolve_custom_hardware_sku
    custom = resolve_custom_hardware_sku(raw)
    if custom is not None:
        return str(custom["sku"])
    raise ModelingError(f"unknown_hardware_sku:{hardware} — {_format_sku_suggestions(raw, reg)}")


def _hardware_backend(sku: str) -> str:
    if sku in _ensure_registered_profiles() or sku in DERIVED_ASCEND_SKUS:
        return "ascend"
    from mindie_agent.sim.custom_hardware import resolve_custom_hardware_sku
    if resolve_custom_hardware_sku(sku) is not None:
        return "custom"
    raise ModelingError(f"unknown_hardware_sku:{sku}")


def _has_custom_hardware_decl_keys(raw: Mapping[str, Any]) -> bool:
    from mindie_agent.sim.custom_hardware import _FIELD_DOCS
    known_custom = (set(_FIELD_DOCS) | set(_CUSTOM_HARDWARE_DECL_KEYS)) - {"sku"}
    return any(k in raw for k in known_custom)


def _resolve_hardware(hardware: str | Mapping[str, Any]) -> tuple[str, str, str]:
    """Return the canonical SKU, vendor adapter and any alias topology preset."""
    if isinstance(hardware, Mapping):
        raw = dict(hardware)
        preset = str(raw.get("topology_preset")) if raw.get("topology_preset") else ""
        has_sku = bool(str(raw.get("sku") or "").strip())
        if not has_sku and "device" not in raw and _has_custom_hardware_decl_keys(raw):
            return _CUSTOM_TEMPLATE_SKU, "custom", preset
        requested = raw.get("sku", "a3")
        lower_req = str(requested).strip().lower()
        if lower_req in HARDWARE_TOPOLOGY_ALIASES:
            sku, alias_preset = HARDWARE_TOPOLOGY_ALIASES[lower_req]
            return sku, _hardware_backend(sku), (preset or alias_preset)
        try:
            sku = resolve_hardware_sku(str(requested))
            return sku, _hardware_backend(sku), preset
        except ModelingError:
            if _has_custom_hardware_decl_keys(raw):
                return str(requested).strip() or "CUSTOM_INLINE_SKU", "custom", preset
            raise
    lower = str(hardware).strip().lower()
    if lower in HARDWARE_TOPOLOGY_ALIASES:
        sku, preset = HARDWARE_TOPOLOGY_ALIASES[lower]
        return sku, _hardware_backend(sku), preset
    sku = resolve_hardware_sku(str(hardware))
    return sku, _hardware_backend(sku), ""


def _read_config_json(path: Path) -> dict[str, Any]:
    target = path / "config.json" if path.is_dir() else path
    if not target.is_file():
        raise ModelingError(f"model_config_not_found:{path}")
    if target.stat().st_size > MAX_METADATA_MIB * BYTES_PER_KIB * BYTES_PER_KIB:
        raise ValueError("metadata_input_exceeds_50_MiB")
    with target.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, Mapping):
        raise ModelingError(f"model_config_invalid_mapping:{path}")
    return dict(data)


def _sync_kv_cache_tag(meta: dict[str, Any], quant_spec: Any) -> None:
    if quant_spec is None:
        return
    src = dict(getattr(quant_spec, "source", ()) or ())
    tag = str(src.get("kv_cache_tag") or "").strip()
    kv_low = str(getattr(quant_spec, "kv_dtype", "") or "").strip().lower()
    if tag and "fp8" in kv_low:
        meta["kv_cache_tag"] = tag
    else:
        meta.pop("kv_cache_tag", None)


def _mapping_declares_hf_quant(raw: Mapping[str, Any]) -> bool:
    if isinstance(raw.get("quantization_config"), Mapping) and raw.get("quantization_config"):
        return True
    text_cfg = raw.get("text_config")
    return isinstance(text_cfg, Mapping) and isinstance(text_cfg.get("quantization_config"), Mapping) and bool(text_cfg.get("quantization_config"))


def _attach_checkpoint_quant(
    spec: ModelSpec,
    quant_spec: Any,
    *,
    repo_id: str = "",
) -> ModelSpec:
    if quant_spec is None and not repo_id:
        return spec
    meta = dict(spec.metadata)
    if repo_id:
        meta["checkpoint_repo_id"] = repo_id
    if quant_spec is not None:
        meta["checkpoint_quant_declared"] = True
        if getattr(quant_spec, "layer_quant_overrides", ()) and "layer_quant_overrides" not in meta:
            meta["layer_quant_overrides"] = quant_spec.layer_quant_overrides_dict()
        _sync_kv_cache_tag(meta, quant_spec)
        return replace(
            spec,
            quant=quant_spec,
            quantization=str(quant_spec.name),
            weight_dtype=str(quant_spec.weight_format),
            kv_dtype=str(quant_spec.kv_dtype),
            metadata=tuple(sorted(meta.items())),
        )
    return replace(spec, metadata=tuple(sorted(meta.items())))


def _read_standalone_quantize_config(base_dir: Path) -> dict[str, Any] | None:
    qcfg_path = base_dir / "quantize_config.json"
    if not qcfg_path.is_file():
        return None
    from mindie_agent.sim.catalog.npu_checkpoints import _standalone_quant_config

    return _standalone_quant_config(_read_config_json(qcfg_path))


def _read_companion_quant_spec(path: Path, raw_config: Mapping[str, Any]) -> Any:
    base_dir = path if path.is_dir() else path.parent
    from mindie_agent.sim.catalog.checkpoint_reader import (
        quant_spec_from_checkpoint_map,
        read_hf_quantization_config,
        read_modelslim_description_file,
    )

    ckpt_id = f"local/{base_dir.name or 'checkpoint'}"
    desc_path = base_dir / "quant_model_description.json"
    if desc_path.is_file():
        qmap = read_modelslim_description_file(
            desc_path,
            checkpoint_id=ckpt_id,
            base_config=raw_config,
        )
        return quant_spec_from_checkpoint_map(qmap, base_config=raw_config)
    if not _mapping_declares_hf_quant(raw_config):
        standalone_q = _read_standalone_quantize_config(base_dir)
        if standalone_q is not None:
            qmap = read_hf_quantization_config(
                standalone_q,
                checkpoint_id=ckpt_id,
                base_config=raw_config or None,
                descriptor_path="quantize_config.json",
            )
            return quant_spec_from_checkpoint_map(qmap, base_config=raw_config or None)
    return None


def _canonical_model_id(model_arg: Any, model_spec: ModelSpec) -> str:
    if isinstance(model_arg, str):
        key = model_arg.strip()
        canon = MODEL_ALIASES.get(key, ARCHITECTURE_PRESET_ALIASES.get(key, key))
        if has_builtin_model(canon):
            return canon
    name_key = str(model_spec.name or "").strip().lower()
    return MODEL_ALIASES.get(name_key, ARCHITECTURE_PRESET_ALIASES.get(name_key, name_key))


def _local_checkpoint_quant_map(
    model_arg: Any,
    model_spec: ModelSpec,
) -> CheckpointQuantMap | None:
    if isinstance(model_arg, Mapping):
        if _mapping_declares_hf_quant(model_arg):
            from mindie_agent.sim.catalog.checkpoint_reader import read_hf_quantization_config
            return read_hf_quantization_config(
                model_arg,
                checkpoint_id=f"inline/{model_spec.name or 'hf-config'}",
            )
        return None
    if not isinstance(model_arg, (Path, str)):
        return None
    candidate = Path(model_arg).expanduser() if isinstance(model_arg, str) else model_arg.expanduser()
    if not candidate.exists():
        return None
    from mindie_agent.sim.catalog.checkpoint_reader import (
        read_hf_quantization_config,
        read_modelslim_description_file,
    )

    base_dir = candidate if candidate.is_dir() else candidate.parent
    cfg_path = base_dir / "config.json" if candidate.is_dir() else candidate
    raw_cfg: Mapping[str, Any] = _read_config_json(cfg_path) if cfg_path.is_file() else {}
    ckpt_id = f"local/{base_dir.name or model_spec.name}"
    desc_path = base_dir / "quant_model_description.json"
    if desc_path.is_file():
        return read_modelslim_description_file(desc_path, checkpoint_id=ckpt_id, base_config=raw_cfg)
    if raw_cfg and _mapping_declares_hf_quant(raw_cfg):
        return read_hf_quantization_config(raw_cfg, checkpoint_id=ckpt_id)
    standalone_q = _read_standalone_quantize_config(base_dir)
    if standalone_q is not None:
        return read_hf_quantization_config(
            standalone_q,
            checkpoint_id=ckpt_id,
            base_config=raw_cfg or None,
            descriptor_path="quantize_config.json",
        )
    if raw_cfg:
        return read_hf_quantization_config(raw_cfg, checkpoint_id=ckpt_id)
    return None


def _explicit_checkpoint_quant_map(
    quant: str | Mapping[str, Any] | QuantSpec,
    *,
    canon: str,
    model_name: str,
    native_dtype: str,
    lookup_curated: Any,
    model_spec: ModelSpec | None = None,
) -> tuple[CheckpointQuantMap, QuantSpec | None, str, str | None, str | None] | None:
    """[Cohesive-Pipeline] Single-pass explicit quant resolver mapping strings, mappings, and QuantSpec to CheckpointQuantMap."""
    if isinstance(quant, str):
        raw_q_str = quant.strip().lower()
        if raw_q_str in _UNQUANTIZED_QUANT_TOKENS:
            dtype_val = _explicit_float_dtype(raw_q_str, "bf16")
            return (
                CheckpointQuantMap(
                    provenance=CheckpointProvenance(
                        f"native/{canon or model_name}", "unquantized_native", origin="unquantized_native",
                    ),
                    native_float_dtype=dtype_val,
                ),
                None, "", None, None,
            )
        if raw_q_str and raw_q_str not in (_AUTO_VA_QUANT_TOKENS | _CHECKPOINT_NATIVE_QUANT_TOKENS):
            norm_key = _QUANT_ALIASES.get(raw_q_str, raw_q_str)
            return (
                CheckpointQuantMap(
                    provenance=CheckpointProvenance(
                        f"explicit-preset/{norm_key}", "explicit_synthetic_preset", origin="explicit_synthetic_preset",
                    ),
                    native_float_dtype=native_dtype,
                    model_quant_type=norm_key,
                ),
                None, "", None, None,
            )
        return None
    if isinstance(quant, QuantSpec):
        ckpt_ref = dict(getattr(quant, "source", ()) or ()).get("checkpoint")
        curated = lookup_curated(str(ckpt_ref)) if ckpt_ref else None
        if curated is not None:
            from mindie_agent.sim.catalog.checkpoint_reader import quant_spec_from_checkpoint_map
            base_cur = quant_spec_from_checkpoint_map(curated)
            if (
                quant.category_overrides != base_cur.category_overrides
                or quant.layer_quant_overrides != base_cur.layer_quant_overrides
            ):
                base_cat = dict(base_cur.category_overrides)
                changed_cats = {
                    k: dict(v) for k, v in quant.category_overrides
                    if base_cat.get(k) != v
                }
                diff_q = replace(
                    quant,
                    category_overrides=changed_cats,
                    layer_quant_overrides=(
                        quant.layer_quant_overrides_dict()
                        if quant.layer_quant_overrides != base_cur.layer_quant_overrides
                        else {}
                    ),
                )
                eff_native = _explicit_float_dtype(quant, curated.native_float_dtype or native_dtype)
                extra_exc = _build_override_layer_exceptions(diff_q, model_spec, eff_native=eff_native)
                if extra_exc:
                    curated = replace(curated, layer_exceptions=(*curated.layer_exceptions, *extra_exc))
            if (
                quant.kv_dtype != base_cur.kv_dtype
                or quant.index_dtype != base_cur.index_dtype
                or quant.index_scale_dtype != base_cur.index_scale_dtype
            ):
                eff_native = _explicit_float_dtype(quant, curated.native_float_dtype or native_dtype)
                cur_rule = curated.cache_rule
                kv_changed = quant.kv_dtype != base_cur.kv_dtype
                idx_changed = quant.index_dtype != base_cur.index_dtype
                kv_raw = str(quant.kv_dtype or "").strip()
                idx_raw = str(quant.index_dtype or "").strip()
                kv_ov = (
                    (eff_native.upper() if kv_raw.lower() in {"", "auto", "none"} else kv_raw.upper())
                    if kv_changed
                    else cur_rule.kv_tag
                )
                idx_ov = (
                    (eff_native.upper() if idx_raw.lower() in {"", "auto", "none"} else idx_raw.upper())
                    if idx_changed
                    else cur_rule.index_tag
                )
                idx_scale_low = str(quant.index_scale_dtype or "").strip().lower()
                idx_scale_ov = (
                    ("" if idx_scale_low in {"", "none"} else idx_scale_low)
                    if quant.index_scale_dtype != base_cur.index_scale_dtype
                    else cur_rule.index_scale_dtype
                )
                curated = replace(
                    curated,
                    cache_rule=replace(
                        cur_rule,
                        kv_tag=kv_ov,
                        index_tag=idx_ov,
                        index_scale_dtype=idx_scale_ov,
                        layer_scoped_kv=() if kv_changed else cur_rule.layer_scoped_kv,
                        layer_scoped_index=() if idx_changed else cur_rule.layer_scoped_index,
                        provenance="cli_override",
                    ),
                )
            return curated, quant, "", None, None
        eff_native = _explicit_float_dtype(quant, native_dtype)
        exceptions = _build_override_layer_exceptions(quant, model_spec, eff_native=eff_native)
        preset = canonical_quant_preset_key(quant)
        if preset is None:
            return (
                CheckpointQuantMap(
                    provenance=CheckpointProvenance(
                        f"native/{canon or model_name}", "unquantized_native", origin="unquantized_native",
                    ),
                    native_float_dtype=eff_native,
                    layer_exceptions=exceptions,
                ),
                quant, "", None, None,
            )
        return (
            CheckpointQuantMap(
                provenance=CheckpointProvenance(
                    f"explicit-preset/{preset}", "explicit_synthetic_preset", origin="explicit_synthetic_preset",
                ),
                native_float_dtype=eff_native,
                model_quant_type=preset,
                layer_exceptions=exceptions,
            ),
            quant, "", None, None,
        )
    if isinstance(quant, Mapping):
        eff_native = _explicit_float_dtype(quant, native_dtype)
        exceptions: tuple[LayerQuantException, ...] = ()
        if model_spec is not None:
            parsed_q = apply_model_overrides(model_spec, {"quant": dict(quant)}).quant
            exceptions = _build_override_layer_exceptions(parsed_q, model_spec, eff_native=eff_native)
        preset = canonical_quant_preset_key(quant)
        if preset is None:
            return (
                CheckpointQuantMap(
                    provenance=CheckpointProvenance(
                        f"native/{canon or model_name}", "unquantized_native", origin="unquantized_native",
                    ),
                    native_float_dtype=eff_native,
                    layer_exceptions=exceptions,
                ),
                None, "", None, None,
            )
        return (
            CheckpointQuantMap(
                provenance=CheckpointProvenance(
                    f"explicit-preset/{preset}", "explicit_synthetic_preset", origin="explicit_synthetic_preset",
                ),
                native_float_dtype=eff_native,
                model_quant_type=preset,
                layer_exceptions=exceptions,
            ),
            None, "", None, None,
        )
    return None


def resolve_checkpoint_quant_map(
    model_arg: Any,
    model_spec: ModelSpec,
    *,
    sku: str,
    hardware_obj: Any,
    adapter: Any,
    quant: str | Mapping[str, Any] | QuantSpec | None,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS_FOR_QUANT,
) -> tuple[CheckpointQuantMap, QuantSpec | None, str, str | None, str | None]:
    """Resolve on-disk ``CheckpointQuantMap`` once without bare-string re-expansion.

    Returns ``(checkpoint_map, resolved_quant_spec, target_quant_projection,
    suggested_kv_dtype, suggested_idx_dtype)``.
    """
    from mindie_agent.sim.catalog.checkpoint_reader import (
        lookup_curated_checkpoint,
        quant_spec_from_checkpoint_map,
    )
    from mindie_agent.sim.catalog.quant import resolve_auto_va_quant

    native_dtype = str(model_spec.weight_dtype or model_spec.activation_dtype or "bf16").strip().lower()
    if native_dtype not in {"bf16", "fp16", "fp32"}:
        native_dtype = "bf16"
    canon = _canonical_model_id(model_arg, model_spec)
    spec_meta = dict(getattr(model_spec, "metadata", ()) or ())
    raw_q_str = quant.strip().lower() if isinstance(quant, str) else ""

    if quant is not None:
        explicit = _explicit_checkpoint_quant_map(
            quant, canon=canon, model_name=model_spec.name,
            native_dtype=native_dtype, lookup_curated=lookup_curated_checkpoint,
            model_spec=model_spec,
        )
        if explicit is not None:
            return explicit

    local_map = _local_checkpoint_quant_map(model_arg, model_spec)
    if local_map is not None:
        if raw_q_str in _AUTO_VA_QUANT_TOKENS and local_map.source_format == "unquantized_native":
            proj, auto_kv, auto_idx = resolve_auto_va_quant(model_spec, sku, context_tokens=int(context_tokens))
            return local_map, None, proj, auto_kv, auto_idx
        qspec = quant_spec_from_checkpoint_map(local_map) if local_map.source_format != "unquantized_native" else None
        return local_map, qspec, "", None, None

    for repo_candidate in (spec_meta.get("checkpoint_repo_id"), model_arg if isinstance(model_arg, str) else None):
        if repo_candidate:
            curated = lookup_curated_checkpoint(str(repo_candidate))
            if curated is not None:
                qspec = quant_spec_from_checkpoint_map(curated) if curated.source_format != "unquantized_native" else None
                return curated, qspec, "", None, None

    if raw_q_str in _AUTO_VA_QUANT_TOKENS:
        default_repo = (
            adapter.default_checkpoint_for(canon, hardware_obj)
            if adapter is not None and hardware_obj is not None else None
        )
        curated = lookup_curated_checkpoint(default_repo) if default_repo else None
        proj, auto_kv, auto_idx = resolve_auto_va_quant(model_spec, sku, context_tokens=int(context_tokens))
        if curated is not None and curated.source_format != "unquantized_native":
            return curated, quant_spec_from_checkpoint_map(curated), "", auto_kv, auto_idx
        unquant = CheckpointQuantMap(
            provenance=CheckpointProvenance(
                f"unquantized/{canon or model_spec.name}", "unquantized_native", origin="unquantized_native",
            ),
            native_float_dtype=native_dtype,
        )
        return unquant, None, proj, auto_kv, auto_idx

    if quant is None and adapter is not None and hardware_obj is not None:
        default_repo = adapter.default_checkpoint_for(canon, hardware_obj)
        curated = lookup_curated_checkpoint(default_repo) if default_repo else None
        if curated is not None and curated.source_format != "unquantized_native":
            return curated, quant_spec_from_checkpoint_map(curated), "", None, None

    return (
        synthetic_checkpoint_quant_map(model_spec, canon=canon, native_dtype=native_dtype),
        None, "", None, None,
    )


def _resolve_checkpoint_model_spec(key: str, *, hw_family: str = "a5") -> ModelSpec | None:
    from mindie_agent.sim.catalog.npu_checkpoints import (
        lookup_eco_tech_repo,
        resolve_checkpoint_metadata,
    )
    is_repo_or_url = (
        lookup_eco_tech_repo(key) is not None
        or "/" in key
        or key.lower().startswith(("http://", "https://"))
    )
    if not is_repo_or_url:
        return None
    meta = resolve_checkpoint_metadata(key, hw_family=hw_family, allow_network=False)
    canon = MODEL_ALIASES.get(
        meta.canonical_model,
        ARCHITECTURE_PRESET_ALIASES.get(meta.canonical_model, meta.canonical_model),
    )
    if has_builtin_model(canon):
        base_spec = load_model(canon)
        return _attach_checkpoint_quant(base_spec, meta.quant_spec, repo_id=meta.repo_id)
    if isinstance(meta.config, Mapping) and meta.config:
        name = str(meta.config.get("name") or meta.canonical_model or meta.repo_id)
        base_spec = build_model_spec(name, meta.config)
        return _attach_checkpoint_quant(base_spec, meta.quant_spec, repo_id=meta.repo_id)
    return None


def _preserve_declared_architectures(spec: ModelSpec, raw: Mapping[str, Any]) -> ModelSpec:
    raw_arches = raw.get("architectures")
    if isinstance(raw_arches, str) and raw_arches.strip():
        arches: tuple[str, ...] = (raw_arches.strip(),)
    elif isinstance(raw_arches, (tuple, list)):
        arches = tuple(str(a).strip() for a in raw_arches if isinstance(a, str) and a.strip())
    else:
        return spec
    if not arches:
        return spec
    facts = dict(spec.catalog_facts)
    if "architectures" in facts:
        return spec
    facts["architectures"] = arches
    return replace(spec, catalog_facts=tuple(sorted(facts.items())))


def _resolve_model_spec(
    model: str | Path | Mapping[str, Any], *, hw_family: str = "a5",
) -> ModelSpec:
    if isinstance(model, Mapping):
        raw = dict(model)
        if "layers" in raw and "hidden_size" in raw and "model_type" not in raw:
            return parse_model_spec(raw)
        name = str(raw.get("name") or raw.get("model_type") or "inline-model")
        spec = _preserve_declared_architectures(build_model_spec(name, raw), raw)
        if _mapping_declares_hf_quant(raw):
            meta = dict(spec.metadata)
            unmodeled = tuple(meta.get("unmodeled_features") or ())
            quant_degraded = any(
                "quantization_" in str(g) or "quant_" in str(g) for g in unmodeled
            )
            if quant_degraded:
                from mindie_agent.sim.catalog.checkpoint_reader import (
                    quant_spec_from_checkpoint_map,
                    read_hf_quantization_config,
                )
                try:
                    qmap = read_hf_quantization_config(raw, checkpoint_id=f"inline/{name}")
                except ModelingError:
                    qmap = None
                if qmap is not None and qmap.source_format != "unquantized_native":
                    qspec = quant_spec_from_checkpoint_map(qmap, base_config=raw)
                    return _attach_checkpoint_quant(spec, qspec)
            meta["checkpoint_quant_declared"] = True
            if spec.quant is not None and getattr(spec.quant, "layer_quant_overrides", ()) and "layer_quant_overrides" not in meta:
                meta["layer_quant_overrides"] = spec.quant.layer_quant_overrides_dict()
            return replace(spec, metadata=tuple(sorted(meta.items())))
        return spec
    if isinstance(model, Path):
        resolved_path = model.expanduser()
        raw = _read_config_json(resolved_path)
        fallback_name = (
            resolved_path.name if resolved_path.is_dir()
            else (resolved_path.parent.name if resolved_path.stem == "config" and resolved_path.parent.name else resolved_path.stem)
        )
        name = str(raw.get("name") or fallback_name)
        if "layers" in raw and "hidden_size" in raw and "model_type" not in raw:
            spec = parse_model_spec(raw)
        else:
            spec = _preserve_declared_architectures(build_model_spec(name, raw), raw)
        qspec = _read_companion_quant_spec(resolved_path, raw)
        return _attach_checkpoint_quant(spec, qspec)
    if not isinstance(model, str) or not model.strip():
        raise ModelingError(f"invalid_model_identifier:{model}")
    key = model.strip()
    canonical = MODEL_ALIASES.get(key, ARCHITECTURE_PRESET_ALIASES.get(key, key))
    if has_builtin_model(canonical):
        return load_model(canonical)
    candidate = Path(key).expanduser()
    if candidate.exists():
        return _resolve_model_spec(candidate, hw_family=hw_family)
    cfg_candidate = CONFIG_DIR / (key if key.endswith(".json") else f"{key}.json")
    if cfg_candidate.is_file():
        return _resolve_model_spec(cfg_candidate, hw_family=hw_family)
    checkpoint_spec = _resolve_checkpoint_model_spec(key, hw_family=hw_family)
    if checkpoint_spec is not None:
        return checkpoint_spec
    try:
        return load_model(key)
    except (KeyError, ValueError, ModelingError) as exc:
        raise ModelingError(f"unknown_model:{key} — {_format_model_suggestions(key)}") from exc


_QUANT_FORMAT_VALUE_KEYS = frozenset({
    "weight_format",
    "activation_format",
    "expert_weight_format",
    "output_format",
    "kv_dtype",
    "index_dtype",
    "scale_format",
    "activation_scale_format",
})


def _as_key_value_pairs(obj: Any) -> tuple[tuple[str, Any], ...] | None:
    if isinstance(obj, Mapping):
        return tuple((str(k), v) for k, v in obj.items())
    if isinstance(obj, (tuple, list)) and obj and all(
        isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], (str, int))
        for item in obj
    ):
        return tuple((str(k), v) for k, v in obj)
    return None


def _collect_category_override_formats(entries: Any, formats: list[str]) -> None:
    pairs = _as_key_value_pairs(entries)
    if pairs is None:
        return
    for _cat, spec in pairs:
        if isinstance(spec, str):
            val = spec.strip().lower()
            if val:
                formats.append(val)
            continue
        sub_pairs = _as_key_value_pairs(spec)
        if sub_pairs is None:
            continue
        for key, val in sub_pairs:
            if key in _QUANT_FORMAT_VALUE_KEYS and isinstance(val, str):
                text = val.strip().lower()
                if text:
                    formats.append(text)


def _collect_layer_override_formats(obj: Any, formats: list[str]) -> None:
    pairs = _as_key_value_pairs(obj)
    if pairs is None:
        if isinstance(obj, str):
            text = obj.strip().lower()
            if text:
                formats.append(text)
        return
    for key, val in pairs:
        if key == "category_overrides":
            _collect_category_override_formats(val, formats)
        elif key in _QUANT_FORMAT_VALUE_KEYS and isinstance(val, str):
            text = val.strip().lower()
            if text:
                formats.append(text)
        elif isinstance(val, (Mapping, tuple, list)):
            _collect_layer_override_formats(val, formats)
        elif isinstance(val, str) and key.isdigit():
            text = val.strip().lower()
            if text:
                formats.append(text)


def _collect_quant_formats(spec: ModelSpec) -> tuple[str, ...]:
    """Collect every declared weight, activation, KV, index, category, and per-layer format."""
    formats: list[str] = []
    q = spec.quant
    if q is not None:
        for attr in (
            "weight_format",
            "activation_format",
            "expert_weight_format",
            "output_format",
            "kv_dtype",
            "index_dtype",
            "scale_format",
            "activation_scale_format",
        ):
            val = str(getattr(q, attr, "") or "").strip().lower()
            if val:
                formats.append(val)
        _collect_category_override_formats(getattr(q, "category_overrides", ()), formats)
        _collect_layer_override_formats(getattr(q, "layer_quant_overrides", ()), formats)
    spec_kv = str(getattr(spec, "kv_dtype", "") or "").strip().lower()
    if spec_kv:
        formats.append(spec_kv)
    return tuple(formats)


def _validate_explicit_quant_for_hardware(
    spec: ModelSpec, machine: Mapping[str, Any], raw_quant: Any,
) -> None:
    if spec.quant is None:
        return
    sku = str(machine.get("sku") or "")
    arch = _arch_key(sku)
    peaks = machine.get("device", {}).get("compute_peaks", {})
    has_fp8 = arch not in {"a2", "a3"} and any(k in peaks for k in ("fp8", "fp8_e4m3"))
    has_fp4 = arch not in {"a2", "a3"} and any(k in peaks for k in ("mxfp4", "fp4"))
    fmts = _collect_quant_formats(spec)
    if not has_fp8 and any("fp8" in fmt for fmt in fmts):
        raise ModelingError(f"quant_unsupported_on_hardware:{sku or arch}:{raw_quant}")
    if not has_fp4 and any(("mxfp4" in fmt or "fp4" in fmt) for fmt in fmts):
        raise ModelingError(f"quant_unsupported_on_hardware:{sku or arch}:{raw_quant}")


def _apply_quant_override(
    model_spec: ModelSpec,
    quant: str | Mapping[str, Any] | QuantSpec | None,
    machine: Mapping[str, Any],
) -> ModelSpec:
    if isinstance(quant, QuantSpec):
        base_quant = getattr(model_spec, "quant", None)
        q_source = dict(getattr(quant, "source", ()) or ())
        idx_unspecified = (
            not str(quant.index_dtype or "").strip()
            or q_source.get("index_dtype_source") == "unspecified"
        )
        if (
            base_quant is not None
            and idx_unspecified
            and str(quant.index_scale_dtype or "none") in {"", "none"}
            and str(base_quant.index_dtype or "bf16") not in {"", "bf16", "fp16"}
        ):
            quant = replace(
                quant,
                index_dtype=str(base_quant.index_dtype),
                index_scale_dtype=str(base_quant.index_scale_dtype),
            )
        meta = dict(model_spec.metadata)
        if getattr(quant, "layer_quant_overrides", ()) and "layer_quant_overrides" not in meta:
            meta["layer_quant_overrides"] = quant.layer_quant_overrides_dict()
        _sync_kv_cache_tag(meta, quant)
        updated = replace(
            model_spec,
            quant=quant,
            quantization=str(quant.name),
            weight_dtype=str(quant.weight_format),
            kv_dtype=str(quant.kv_dtype),
            metadata=tuple(sorted(meta.items())),
        )
        _validate_explicit_quant_for_hardware(updated, machine, quant.name)
        return updated
    if quant is None:
        if model_spec.quant is not None:
            _validate_explicit_quant_for_hardware(model_spec, machine, model_spec.quant.name)
        return model_spec
    if isinstance(quant, str):
        raw_key = quant.strip().lower()
        if raw_key in _CHECKPOINT_NATIVE_QUANT_TOKENS:
            _validate_explicit_quant_for_hardware(model_spec, machine, raw_key)
            return model_spec
        qkey = _QUANT_ALIASES.get(raw_key, raw_key)
        try:
            updated = apply_model_overrides(model_spec, {"quantization": qkey})
        except (ValueError, ModelingError) as exc:
            raise ModelingError(
                f"invalid_quant_override:{quant} — {_format_quant_suggestions(raw_key)}"
            ) from exc
        meta = dict(updated.metadata)
        if "kv_cache_tag" in meta and "fp8" not in str(updated.kv_dtype or "").lower():
            meta.pop("kv_cache_tag", None)
            updated = replace(updated, metadata=tuple(sorted(meta.items())))
        _validate_explicit_quant_for_hardware(updated, machine, quant)
        return updated
    if isinstance(quant, Mapping):
        qdict = dict(quant)
        updated = apply_model_overrides(
            model_spec,
            {"quant": qdict, "kv_dtype": str(qdict.get("kv_dtype", model_spec.kv_dtype))},
        )
        meta = dict(updated.metadata)
        if "kv_cache_tag" in meta and "fp8" not in str(updated.kv_dtype or "").lower():
            meta.pop("kv_cache_tag", None)
            updated = replace(updated, metadata=tuple(sorted(meta.items())))
        _validate_explicit_quant_for_hardware(updated, machine, qdict.get("name", qdict))
        return updated
    raise ModelingError(f"invalid_quant_override:{quant} — {_format_quant_suggestions(str(quant))}")


def _resolve_max_position_embeddings(
    model: str | Path | Mapping[str, Any], model_spec: ModelSpec,
) -> int:
    for src in (
        getattr(model_spec, "max_position_embeddings", 0),
        dict(model_spec.catalog_facts).get("max_position_embeddings", 0),
        dict(model_spec.metadata).get("max_position_embeddings", 0),
    ):
        if src:
            return int(src)
    raw: Mapping[str, Any] | None = model if isinstance(model, Mapping) else None
    if isinstance(model, Path):
        raw = _read_config_json(model)
    elif isinstance(model, str):
        key = model.strip()
        canonical = MODEL_ALIASES.get(key, ARCHITECTURE_PRESET_ALIASES.get(key, key))
        entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
        cfg_path = (CONFIG_DIR / entries[canonical]) if canonical in entries else Path(key)
        if cfg_path.exists():
            raw = _read_config_json(cfg_path)
    if isinstance(raw, Mapping):
        tc = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else {}
        val = raw.get("max_position_embeddings") or tc.get("max_position_embeddings")
        if val:
            return int(val)
    return 0


def _apply_structural_overrides(
    model_spec: ModelSpec, *, layers: int | None, n_routed_experts: int | None,
    num_experts_per_tok: int | None, promote_dense_to_moe: bool = False,
) -> ModelSpec:
    if (layers is None and n_routed_experts is None and num_experts_per_tok is None
            and not promote_dense_to_moe):
        return model_spec
    orig_body = int(model_spec.body_layers or model_spec.layers)
    updated = customize_model_spec(
        model_spec, layers=layers, n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        promote_dense_to_moe=promote_dense_to_moe,
    )
    if layers is not None and int(updated.body_layers or updated.layers) != orig_body:
        facts = dict(updated.catalog_facts)
        if "source_body_layers" not in facts:
            facts["source_body_layers"] = orig_body
            updated = replace(updated, catalog_facts=tuple(sorted(facts.items())))
    return updated


_NON_NEURAL_PREPARE_SPEC_METHODS = frozenset({"none", "ngram", "ngram_gpu"})
_EAGLE3_DEFAULT_LOW_TAP_LAYER = 2
_EAGLE3_DEFAULT_HIGH_TAP_OFFSET = 3
_EAGLE3_MIN_DISTINCT_TAP_LAYERS = 3


def _default_eagle3_aux_layers(num_layers: int) -> tuple[int, ...]:
    """Return upstream interfaces.py:1506 3-tap default clamped to layer count."""
    n = max(1, int(num_layers))
    if n <= _EAGLE3_MIN_DISTINCT_TAP_LAYERS:
        return tuple(range(n))
    raw = (_EAGLE3_DEFAULT_LOW_TAP_LAYER, n // 2, n - _EAGLE3_DEFAULT_HIGH_TAP_OFFSET)
    return tuple(dict.fromkeys(min(n - 1, max(0, idx)) for idx in raw))


def prepare_speculation(
    model: ModelSpec,
    proposals: int,
    *,
    allow_synthetic_gqa: bool = False,
    spec_method: str | None = None,
) -> ModelSpec:
    """Declare a native draft or opt-in synthetic EAGLE3 GQA draft when explicitly allowed."""
    from mindie_agent.sim.catalog.draft_spec import (
        draft_compatible_with_spec_method,
        is_mtp_speculative_method,
        is_supported_speculative_method,
        validate_fia_speculative_tokens,
    )

    aux = model.auxiliary
    if aux is not None:
        attached = tuple(d for d in (aux.mtp, aux.dspark) if d is not None)
        if any(bool(getattr(d, "is_synthetic", False)) for d in attached) and not allow_synthetic_gqa:
            raise ModelingError("synthetic_draft_requires_explicit_allow_synthetic_gqa")
    method = str(spec_method or "").strip().lower() or None
    if method == "medusa":
        raise ModelingError("unsupported_speculative_method_on_ascend_v2:medusa")
    if method is not None and not is_supported_speculative_method(method, allow_none=True):
        raise ModelingError(f"unsupported_speculative_method:{method}")
    if proposals < 0:
        raise ModelingError(f"ascend_fia_speculative_tokens_invalid:{proposals}")
    if proposals > 0:
        validate_fia_speculative_tokens(int(proposals))
    if proposals == 0:
        return model
    if method in _NON_NEURAL_PREPARE_SPEC_METHODS:
        if aux is not None and (aux.mtp is not None or aux.dspark is not None):
            return replace(model, auxiliary=replace(aux, mtp=None, dspark=None))
        return model
    if aux is not None and aux.standalone_draft:
        raise ModelingError("standalone_draft_requires_target_model")
    if aux is not None and (aux.mtp is not None or aux.dspark is not None):
        if method is None:
            return model
        attached_candidates = tuple(d for d in (aux.mtp, aux.dspark) if d is not None)
        if any(draft_compatible_with_spec_method(d, method) for d in attached_candidates):
            return model
        kinds = ",".join(str(d.kind) for d in attached_candidates)
        raise ModelingError(
            f"draft_structure_incompatible_for_speculative_method:{method}:{kinds}"
        )
    if method is None or is_mtp_speculative_method(method):
        model = ensure_native_mla_draft(model, proposals)
        aux = model.auxiliary
        if aux is not None and (aux.mtp is not None or aux.dspark is not None):
            return model
    allow_synth_for_method = method is None or method == "eagle3"
    if not allow_synthetic_gqa or not allow_synth_for_method or model.attention != "gqa":
        if method is not None:
            raise ModelingError(f"draft_structure_required_for_speculative_method:{method}")
        raise ModelingError("draft_structure_required_for_mtp_proposal_tokens")
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans
    gqa_plans = [p for p in model.layer_plans if p.attention == "gqa"]
    full_gqa = [p for p in gqa_plans if p.window <= 0]
    ref = full_gqa[-1] if full_gqa else (gqa_plans[-1] if gqa_plans else None)
    num_heads = int(ref.num_heads) if ref is not None else int(model.num_heads)
    num_kv_heads = int(ref.num_kv_heads) if ref is not None else int(model.num_kv_heads)
    head_dim = int(ref.head_dim) if ref is not None else int(model.head_dim)
    qk_norm = bool(ref.qk_norm) if ref is not None else False
    q_gate = bool(ref.q_output_gate) if ref is not None else False
    kv_elems = (
        int(ref.kv_cache_elements)
        if ref is not None and int(ref.kv_cache_elements) > 0
        else 2 * num_kv_heads * head_dim
    )
    inter = int(
        model.intermediate_size
        or (ref.moe_intermediate_size if ref is not None else 0)
        or model.hidden_size
    )
    draft = DraftSpec(
        kind="eagle3", layers=1, hidden_size=model.hidden_size,
        intermediate_size=inter, num_heads=num_heads,
        num_kv_heads=num_kv_heads, head_dim=head_dim,
        q_width=(2 if q_gate else 1) * num_heads * head_dim,
        kv_width=num_kv_heads * head_dim,
        attention_kind="gqa",
        kv_cache_elements=kv_elems,
        weight_category="mtp",
        qk_norm=qk_norm,
        q_output_gate=q_gate,
        target_layer_ids=_default_eagle3_aux_layers(model.layers),
        target_shared_embedding=True,
        target_shared_lm_head=True,
        base_logits=True,
        vocab_size=model.vocab_size,
        activation_dtype=model.activation_dtype,
        execution_mode="eagle3_serial",
        is_synthetic=True,
        draft_provenance=SYNTHETIC_EAGLE3_GQA_PROVENANCE,
        source=(("kind", "explicit_synthetic_gqa_mtp"),),
    )
    return declare_native_auxiliary_plans(
        replace(model, auxiliary=replace(aux or AuxiliarySpec(), mtp=draft))
    )


def ensure_native_mla_draft(model_spec: ModelSpec, proposals: int) -> ModelSpec:
    """Attach NextN MLA MTP only when the checkpoint declares ``num_nextn_predict_layers > 0``."""
    aux = model_spec.auxiliary
    facts = dict(model_spec.catalog_facts)
    if aux is not None and aux.mtp is not None:
        src_kind = str(dict(getattr(aux.mtp, "source", ()) or ()).get("kind") or "")
        if (
            src_kind.endswith("_nextn_mtp")
            and int(facts.get("num_nextn_predict_layers", 0) or 0) <= 0
        ):
            raise ModelingError("fabricated_mla_nextn_draft_contradicts_checkpoint_zero_nextn")
    needs_draft = aux is None or (aux.mtp is None and aux.dspark is None)
    if proposals <= 0 or not needs_draft:
        return model_spec
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans

    nextn = int(facts.get("num_nextn_predict_layers", 0) or 0)
    mla_plans = [
        p for p in model_spec.layer_plans
        if p.attention == "mla"
        and str(getattr(p, "mla_variant", "latent_mla") or "latent_mla") == "latent_mla"
    ]
    donor = next((p for p in reversed(mla_plans) if p.ffn == "moe"), None)
    if nextn > 0 and donor is not None:
        qk_dim = donor.qk_nope_head_dim + donor.qk_rope_head_dim
        draft = DraftSpec(
            kind="mtp", layers=nextn, hidden_size=model_spec.hidden_size,
            intermediate_size=donor.moe_intermediate_size or model_spec.intermediate_size,
            num_heads=donor.num_heads, num_kv_heads=1,
            head_dim=qk_dim or NEXTN_DEFAULT_HEAD_DIM,
            q_width=donor.num_heads * qk_dim, kv_width=qk_dim,
            attention_kind="mla", mla_variant=donor.mla_variant,
            kv_cache_elements=donor.kv_cache_elements,
            weight_category="mtp", q_lora_rank=donor.q_lora_rank,
            kv_lora_rank=donor.kv_lora_rank,
            qk_nope_head_dim=donor.qk_nope_head_dim,
            qk_rope_head_dim=donor.qk_rope_head_dim,
            v_head_dim=donor.v_head_dim, num_experts=donor.num_experts,
            top_k=donor.top_k,
            expert_intermediate_size=donor.moe_intermediate_size,
            num_shared_experts=donor.num_shared_experts,
            target_shared_embedding=True, target_shared_lm_head=True,
            base_logits=True, pp_capability=PP_CAP_DEFAULT,
            vocab_size=model_spec.vocab_size,
            target_layer_ids=(int(donor.index),),
            mhc_mult=int(donor.hc_mult) if donor.hyper_connections else 0,
            mhc_sinkhorn_iters=int(donor.hc_sinkhorn_iters),
            mhc_lowrank=int(donor.hc_lowrank),
            source=merge_source({"kind": "native_mla_nextn_mtp"}),
        )
        next_aux = replace(aux, mtp=draft) if aux is not None else AuxiliarySpec(mtp=draft)
        return declare_native_auxiliary_plans(replace(model_spec, auxiliary=next_aux))
    return model_spec


def _tier4_router_spec(model_spec: ModelSpec, sku: str, *, raw_eager: bool) -> ModelSpec:
    """A5 production executes FP32 checkpoint routers directly in Tier-4 form."""
    if raw_eager or _arch_key(sku) != "a5":
        return model_spec
    if bool(dict(getattr(model_spec, "catalog_facts", ()) or ()).get("need_fp32_gate", False)):
        return model_spec

    def rewrite(plans):
        return tuple(
            replace(plan, router_dtype="", router_output_dtype="fp32",
                    router_precast_weight_copy=False)
            if plan.router_dtype == "fp32" else plan
            for plan in plans)

    aux = model_spec.auxiliary
    changes = {}
    if aux is not None:
        for name in ("mtp", "dspark"):
            spec = getattr(aux, name)
            if spec is not None and tuple(getattr(spec, "layer_plans", ())):
                changes[name] = replace(spec, layer_plans=rewrite(spec.layer_plans))
    if changes:
        aux = replace(aux, **changes)
    return replace(model_spec, layer_plans=rewrite(model_spec.layer_plans), auxiliary=aux)


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _to_jsonable(value.to_dict())
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value
