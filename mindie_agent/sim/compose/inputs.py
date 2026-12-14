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
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    SupportsInt,
    TypeAlias,
    overload,
    runtime_checkable,
)

from mindie_agent.contracts.stage_e_admission import (
    StackReleasePin,
    is_supported_effective_quant_class,
)
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import (
    ASCEND_TOPOLOGY_PRESETS,
    DERIVED_ASCEND_SKUS,
    _builtin_profile_spec,
    profile_spec,
)
from mindie_agent.sim.backends.ascend import (
    materialize as materialize_ascend,
)
from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
from mindie_agent.sim.catalog.config import (
    _DRAFT_PROFILES,
    _MODEL_PROFILES,
    _UNMERGED_SHIPPING_PROFILES,
    VISION_BACKBONE_ONLY_GAP,
    ImmutableConfigValue,
    _declared_architectures,
    _identity_profile,
    _profile_for_identity,
    _with_language_model_scope,
)
from mindie_agent.sim.catalog.loading import (
    ModelCatalogMiss,
    has_builtin_model,
    resolve_catalog_alias,
)
from mindie_agent.sim.catalog.npu_checkpoints import declared_parent_model
from mindie_agent.sim.catalog.quant import (
    _RECIPE_ALIASES,
    QUANTIZATION_PRESETS,
    lookup_quant_recipe,
    parse_quant_recipe,
)
from mindie_agent.sim.catalog.serialization import apply_model_overrides, parse_model_spec
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose.bindings import _arch_key, _ensure_registered_profiles
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.model_catalog import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
    BUILTIN_MODEL_KEYS,
    CATALOG,
    CONFIG_DIR,
    MODEL_ALIASES,
    customize_model_spec,
    load_model,
)
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointProvenance,
    CheckpointQuantMap,
    LayerQuantException,
)
from mindie_agent.sim.schema.common import ModelingError, _text
from mindie_agent.sim.schema.json_wire import PlainJsonValue, normalize_json_object
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    DraftSpec,
    LayerSequence,
    QuantSpec,
    category_overrides_from_mapping,
    hydrate_model_lowering_hints_bridge,
    merge_source,
)
from mindie_agent.sim.schema.stack import WorkloadDomain, WorkUnitKind, resolve_synthetic_preset_tag
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.npu_checkpoints import WeightTensorQuant
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.stack import RuntimeStackAdapter

_ModelInput: TypeAlias = ModelSpec | str | Path | Mapping[str, JsonValue]
_QuantInput: TypeAlias = str | Mapping[str, JsonValue] | QuantSpec
_QuantOverrideValue: TypeAlias = (
    JsonValue | ImmutableConfigValue | Sequence["_QuantOverrideValue"]
    | Mapping[str, "_QuantOverrideValue"]
)

class _PlanTensorCategoryPairs(Protocol):
    def __call__(
        self, attn: str, *, mla_output_gate: bool, indexer: bool, residual_projection: bool, moe: bool,
        latent_experts: bool, shared_experts: bool,
    ) -> tuple[tuple[str, str], ...]: ...


class _ExpandLayerExceptions(Protocol):
    def __call__(
        self, qspec: QuantSpec, layers: LayerSequence[LayerPlan], *, eff_native: str,
    ) -> tuple[LayerQuantException, ...]: ...


class _LoadCompositionCatalogModel(Protocol):
    def __call__(
        self, key: str, *, language_model_only: bool = False, open_modeling: bool = False,
    ) -> ModelSpec: ...


class _CompositionCache(Protocol):
    @overload
    def __call__(self, function: _PlanTensorCategoryPairs, /) -> _PlanTensorCategoryPairs: ...

    @overload
    def __call__(self, function: _ExpandLayerExceptions, /) -> _ExpandLayerExceptions: ...

    @overload
    def __call__(self, function: _LoadCompositionCatalogModel, /) -> _LoadCompositionCatalogModel: ...


_composition_cache: _CompositionCache = lru_cache(maxsize=32)


class _QuantClassifier(Protocol):
    def __call__(self, role: str, quant: QuantSpec, /, *, native_format: str) -> WeightTensorQuant: ...


@runtime_checkable
class _PositionLimit(Protocol):
    @property
    def max_position_embeddings(self) -> int: ...


_Jsonable: TypeAlias = (
    JsonValue | PlainJsonValue | Mapping[str, "_Jsonable"]
    | Mapping[int, "_Jsonable"] | Sequence["_Jsonable"]
)


MAX_METADATA_MIB = 50
BYTES_PER_KIB = 1024
BYTES_PER_GIB = BYTES_PER_KIB * BYTES_PER_KIB * BYTES_PER_KIB
NEXTN_DEFAULT_HEAD_DIM = 192

PP_CAP_DEFAULT = (1, 2, 4, 8, 16)

_QUANT_ALIASES = MappingProxyType(_RECIPE_ALIASES)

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
    ("950dt", "950dt_a5", "ascend950dt_a5", "9599", "910_9599", "ascend910_9599"),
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
_FLOAT_CANON_MAP: dict[str, str] = {
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32",
}


def _collect_weight_formats_nested(obj: _QuantOverrideValue, fmts: set[str]) -> None:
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
    if qspec.layer_quant_overrides and model_spec is not None and model_spec.layer_plans:
        from mindie_agent.sim.catalog.quant import projection_quant
        fmts: set[str] = set()
        for plan in model_spec.layer_plans:
            layer_q = projection_quant(qspec, plan)
            fmts.add(str(layer_q.weight_format).lower())
            fmts.add(str(layer_q.expert_weight_format).lower())
            _collect_weight_formats_nested(layer_q.category_overrides, fmts)
            _collect_weight_formats_nested(layer_q.expert_quant_overrides, fmts)
        return fmts
    fmts = {str(qspec.weight_format).lower(), str(qspec.expert_weight_format).lower()}
    _collect_weight_formats_nested(qspec.category_overrides, fmts)
    _collect_weight_formats_nested(qspec.expert_quant_overrides, fmts)
    if qspec.layer_quant_overrides:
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
        native_act = _text(model_spec.activation_dtype, "model_activation_dtype_required").lower()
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


def canonical_quant_preset_key(qspec: QuantSpec | Mapping[str, JsonValue] | None) -> str | None:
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
    if raw_name in {"fp8_experts", "w8a8_mix"}:
        return raw_name
    recipe = lookup_quant_recipe(raw_name)
    if recipe.found:
        return recipe.value.projection_preset or None
    unquant_fmts = _UNQUANTIZED_QUANT_TOKENS | {""}
    if wf in unquant_fmts and ewf in unquant_fmts:
        return None
    if ewf in _MXFP4_FMT_TOKENS or wf in _MXFP4_FMT_TOKENS:
        if wf in _MXFP4_FMT_TOKENS:
            return "mxfp4_all" if af in _FP8_FMT_TOKENS else "w4a4_mxfp4"
        if wf in _FP8_FMT_TOKENS:
            return "mxfp8_mxfp4"
        return "mxfp4_routed_only"
    if wf in _FP8_FMT_TOKENS or ewf in _FP8_FMT_TOKENS:
        return "mxfp8" if sf in _MX_SCALE_FMT_TOKENS else "fp8"
    if ewf in _INT4_FMT_TOKENS or wf in _INT4_FMT_TOKENS:
        if af == "int4":
            return "w4a4"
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
    quant: _QuantInput | None,
    fallback_native: str,
) -> str:
    candidates: tuple[JsonValue | None, ...]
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


@_composition_cache
def _plan_tensor_category_pairs(
    attn: str, *, mla_output_gate: bool, indexer: bool, residual_projection: bool, moe: bool,
    latent_experts: bool, shared_experts: bool,
) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    if attn == "mla":
        pairs.extend([
            ("model.layers.*.self_attn.q_a_proj.weight", "mla.q_a"),
            ("model.layers.*.self_attn.q_b_proj.weight", "mla.q_b"),
            ("model.layers.*.self_attn.kv_a_proj_with_mqa.weight", "mla.kv_a"),
            ("model.layers.*.self_attn.kv_b_proj.weight", "mla_absorb"),
            ("model.layers.*.self_attn.o_proj.weight", "mla.o"),
        ])
        if mla_output_gate:
            pairs.append(("model.layers.*.self_attn.g_proj.weight", "mla.g"))
        if indexer:
            pairs.append(("model.layers.*.self_attn.indexer.wk.weight", "indexer.wk"))
            pairs.append(("model.layers.*.self_attn.indexer.weights_proj.weight", "indexer.weights"))
    elif attn == "gdn":
        pairs.extend([
            ("model.layers.*.linear_attn.in_proj_qkv.weight", "gdn.qkv"),
            ("model.layers.*.linear_attn.in_proj_z.weight", "gdn.z"),
            ("model.layers.*.linear_attn.in_proj_b.weight", "gdn.b"),
            ("model.layers.*.linear_attn.in_proj_a.weight", "gdn.a"),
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
        if indexer:
            pairs.append(("model.layers.*.self_attn.index_q_proj.weight", "indexer.wq"))
            pairs.append(("model.layers.*.self_attn.index_k_proj.weight", "indexer.wk"))
    if residual_projection:
        pairs.append(("model.layers.*.self_attention_res_proj.weight", "attn_res_proj"))
        pairs.append(("model.layers.*.mlp_res_proj.weight", "attn_res_proj"))
    if moe:
        if latent_experts:
            pairs.append(("model.layers.*.mlp.latent_proj.weight", "latent_moe"))
        pairs.extend([
            ("model.layers.*.mlp.experts.*.gate_proj.weight", "routed_expert"),
            ("model.layers.*.mlp.experts.*.up_proj.weight", "routed_expert"),
            ("model.layers.*.mlp.experts.*.down_proj.weight", "routed_expert"),
        ])
        if shared_experts:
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
    if category in {"gdn.qkv", "gdn.z"} and "gdn.qkvz" in touched_cats:
        return True
    if category in {"gdn.b", "gdn.a"} and "gdn.beta_alpha" in touched_cats:
        return True
    parts = category.split(".")
    return any(".".join(parts[:idx]) in touched_cats for idx in range(1, len(parts)))


def _override_mapping_affects_quant(fields: _QuantOverrideValue) -> bool:
    if isinstance(fields, Mapping):
        return bool(set(fields.keys()) & _QUANT_AFFECTING_OVERRIDE_KEYS)
    if isinstance(fields, (tuple, list)):
        return any(
            isinstance(item, (tuple, list)) and len(item) == 2 and str(item[0]) in _QUANT_AFFECTING_OVERRIDE_KEYS
            for item in fields
        )
    return False


def _layer_override_touched_cats(layer_ov: JsonValue | QuantSpec | None) -> tuple[bool, set[str]]:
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
    classify_fn: _QuantClassifier,
) -> str:
    pack = {"gdn.qkv": "gdn.qkvz", "gdn.z": "gdn.qkvz", "gdn.b": "gdn.beta_alpha", "gdn.a": "gdn.beta_alpha"}.get(cat)
    if pack and cat not in dict(layer_q.category_overrides) and cat not in layer_q.exclusions:
        cat = pack
    resolved = layer_q.for_category(cat)
    if resolved.format_for(cat) == resolved.activation_format == "int4":
        return "W4A4_FLATQUANT_DYNAMIC"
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
    classify_fn: _QuantClassifier,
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


def _declares_causal_lm_architecture(facts: Mapping[str, JsonValue]) -> bool:
    raw_arches = facts.get("architectures")
    arches: tuple[str, ...]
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
    if qspec is None or model_spec is None or not model_spec.layer_plans:
        return ()
    return _expand_layer_exceptions(qspec, model_spec.layer_plans, eff_native=eff_native)


@_composition_cache
def _expand_layer_exceptions(
    qspec: QuantSpec, layers: LayerSequence[LayerPlan], *, eff_native: str,
) -> tuple[LayerQuantException, ...]:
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
        for cat in qspec.exclusions
        if str(cat) not in STANDARD_UNQUANTIZED_EXCLUSIONS
        and (
            preset_expert_tag.upper() != "FLOAT"
            if str(cat) in _EXPERT_OVERRIDE_CATS
            else preset_dense_tag.upper() != "FLOAT"
        )
    }
    has_ov = bool(
        qspec.category_overrides
        or qspec.layer_quant_overrides
        or qspec.expert_quant_overrides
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
    if qspec.expert_quant_overrides:
        global_ov_cats.add("routed_expert")
    layer_ov_dict = qspec.layer_quant_overrides_dict() if qspec.layer_quant_overrides else {}
    grouped: dict[tuple[str, str, tuple[int, ...]], set[int]] = {}
    for plan in layers:
        layer_ov = lookup_layer_quant_override(layer_ov_dict, plan)
        all_touched, layer_cats = _layer_override_touched_cats(layer_ov.value if layer_ov.found else None)
        touched = global_ov_cats | layer_cats
        if not (touched or all_touched or dense_mismatch or expert_mismatch):
            continue
        layer_q = projection_quant(qspec, plan)
        native_id = int(plan.native_layer_id)
        lid = native_id if native_id >= 0 else int(plan.index)
        for pattern, cat in _plan_tensor_category_pairs(
            plan.attention.lower(), mla_output_gate=plan.mla_output_gate, indexer=plan.indexer,
            residual_projection=plan.residual_block_size > 0, moe=plan.ffn.lower() == "moe",
            latent_experts=plan.expert_latent_size > 0, shared_experts=plan.num_shared_experts > 0,
        ):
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
    quant = model_spec.quant.value if model_spec.quant.present else None
    eff_native = _explicit_float_dtype(quant, native_dtype)
    exceptions = _build_override_layer_exceptions(quant, model_spec, eff_native=eff_native)
    preset = canonical_quant_preset_key(quant)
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


def _opt_str(raw: Mapping[str, JsonValue], key: str) -> str:
    if key in raw:
        return str(raw[key])
    return ""


def infer_workload_domain(model_spec: ModelSpec) -> WorkloadDomain:
    """Classify a ``ModelSpec`` structurally into ``llm`` / ``vlm`` / ``diffusion``."""
    facts = dict(model_spec.catalog_facts or ())
    fact_domain = _opt_str(facts, "workload_domain")
    explicit = (model_spec.domain if model_spec.domain else fact_domain).strip().lower()
    if explicit == "vlm" and model_spec.language_model_only:
        return "llm"
    match explicit:
        case "llm" | "vlm" | "diffusion" | "custom":
            return explicit
    for plan in model_spec.layer_plans:
        arch = str(plan.architecture or "").lower()
        if _matches_diffusion_domain(arch):
            return "diffusion"
    if not _declares_causal_lm_architecture(facts):
        model_type = str(facts.get("model_type") or facts.get("family") or "").strip().lower()
        if _matches_diffusion_domain(model_type):
            return "diffusion"
    if model_spec.language_model_only:
        return "llm"
    if model_spec.vision.present or bool(facts.get("vision_present")):
        return "vlm"
    return "llm"


def default_work_unit_for_domain(domain: WorkloadDomain) -> WorkUnitKind:
    """Return canonical default work-unit kind for one ``WorkloadDomain``."""
    if domain == "diffusion":
        return "denoise_timestep"
    if domain == "custom":
        return "custom_step"
    return "prefill_decode_step"


def _sku_hbm_gib(sku: str, reg: Mapping[str, Mapping[str, JsonValue]]) -> int | None:
    entry = reg.get(sku)
    if not isinstance(entry, Mapping):
        return None
    mem = entry.get("memory_bytes")
    if mem is None:
        device = entry.get("device")
        if isinstance(device, Mapping):
            mem = device.get("memory_bytes")
    if not mem:
        return None
    if not isinstance(mem, (str, SupportsFloat, SupportsIndex)):
        raise TypeError(f"float() argument must be a string or a real number, not '{type(mem).__name__}'")
    return int(round(float(mem) / BYTES_PER_GIB))


def _format_sku_suggestions(raw: str, reg: Mapping[str, Mapping[str, JsonValue]]) -> str:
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
    pool = sorted(set(BUILTIN_MODEL_KEYS) | set(MODEL_ALIASES) | set(ARCHITECTURE_PRESET_ALIASES))
    matches = difflib.get_close_matches(
        str(raw).strip().lower(), pool, n=_SUGGESTION_LIMIT, cutoff=_SUGGESTION_CUTOFF,
    ) or sorted(CATALOG)[:_SUGGESTION_LIMIT]
    return f"closest valid: {', '.join(matches)}; or pass a path to HuggingFace config.json or model directory"


def _format_quant_suggestions(raw: str) -> str:
    pool = sorted(QUANTIZATION_PRESETS)
    matches = difflib.get_close_matches(
        str(raw).strip().lower(), pool, n=_SUGGESTION_LIMIT, cutoff=_SUGGESTION_CUTOFF,
    ) or ["bf16", "fp16", "w8a8", "w4a8", "mxfp8", "mxfp4", "fp8"]
    return f"closest valid: {', '.join(matches)}"


def _registered_skus() -> dict[str, Mapping[str, JsonValue]]:
    profiles = {sku: normalize_json_object(profile) for sku, profile in _ensure_registered_profiles().items()}
    return {
        **profiles,
        **{name: {"memory_bytes": row["memory_bytes"]} for name, row in DERIVED_ASCEND_SKUS.items()},
    }


def resolve_hardware_sku(hardware: str) -> str:
    """Resolve a hardware alias or exact SKU name against registered profiles."""
    if not isinstance(hardware, str) or not hardware.strip():
        reg = _registered_skus()
        raise ModelingError(f"unknown_hardware_sku:{hardware} — {_format_sku_suggestions(str(hardware), reg)}")
    raw = hardware.strip()
    lower = raw.lower()
    sku = HARDWARE_ALIASES.get(lower, raw)
    if sku in DERIVED_ASCEND_SKUS or _builtin_profile_spec(sku).present:
        return sku
    if sku != raw and (raw in DERIVED_ASCEND_SKUS or _builtin_profile_spec(raw).present):
        return raw
    reg = _registered_skus()
    for registered_sku in reg:
        if registered_sku.lower() == lower:
            return registered_sku
    from mindie_agent.sim.custom_hardware import resolve_custom_hardware_sku
    custom = resolve_custom_hardware_sku(raw)
    if custom is not None:
        return str(custom["sku"])
    raise ModelingError(f"unknown_hardware_sku:{hardware} — {_format_sku_suggestions(raw, reg)}")


def _hardware_backend(sku: str) -> str:
    if sku in DERIVED_ASCEND_SKUS or profile_spec(sku).present:
        return "ascend"
    from mindie_agent.sim.custom_hardware import resolve_custom_hardware_sku
    custom = resolve_custom_hardware_sku(sku)
    if custom is not None:
        return "custom"
    raise ModelingError(f"unknown_hardware_sku:{sku}")


def matrix_machine(sku: str, *, packages_per_node: int) -> Hardware:
    """Resolve a one-node fabric probe from the same registered SKU as the matrix."""
    resolved = resolve_hardware_sku(sku)
    profile = profile_spec(resolved)
    if not profile.present:
        raise ModelingError(f"unknown_ascend_sku:{sku}")
    dies = profile.value.get("dies_per_package")
    if type(dies) is not int or dies <= 0 or packages_per_node <= 0:
        raise ModelingError(f"invalid_fabric_geometry:{sku}")
    ranks = packages_per_node * dies
    return parse_hardware(materialize_ascend({"sku": resolved, "num_devices": ranks, "ranks_per_node": ranks}))


def _resolve_hardware(hardware: str | Mapping[str, JsonValue]) -> tuple[str, str, str]:
    """Return the canonical SKU, vendor adapter and any alias topology preset."""
    if isinstance(hardware, Mapping):
        raw = dict(hardware)
        preset = str(raw.get("topology_preset")) if raw.get("topology_preset") else ""
        requested = str(raw.get("sku") or "").strip()
        backend = str(raw.get("backend") or "").strip().lower()
        if backend == "custom":
            return requested or _CUSTOM_TEMPLATE_SKU, "custom", preset
        if not requested:
            raise ModelingError("hardware_sku_required_for_vendor_mapping")
        lower_req = str(requested).strip().lower()
        if lower_req in HARDWARE_TOPOLOGY_ALIASES:
            sku, alias_preset = HARDWARE_TOPOLOGY_ALIASES[lower_req]
            return sku, _hardware_backend(sku), (preset or alias_preset)
        sku = resolve_hardware_sku(requested)
        return sku, _hardware_backend(sku), preset
    lower = str(hardware).strip().lower()
    if lower in HARDWARE_TOPOLOGY_ALIASES:
        sku, preset = HARDWARE_TOPOLOGY_ALIASES[lower]
        return sku, _hardware_backend(sku), preset
    sku = resolve_hardware_sku(str(hardware))
    return sku, _hardware_backend(sku), ""


def _read_config_json(path: Path) -> JsonObject:
    target = path / "config.json" if path.is_dir() else path
    if not target.is_file():
        raise ModelingError(f"model_config_not_found:{path}")
    if target.stat().st_size > MAX_METADATA_MIB * BYTES_PER_KIB * BYTES_PER_KIB:
        raise ValueError("metadata_input_exceeds_50_MiB")
    with target.open(encoding="utf-8") as stream:
        data: JsonValue | None = json.load(stream)
    if not isinstance(data, Mapping):
        raise ModelingError(f"model_config_invalid_mapping:{path}")
    return dict(data)


def _resolved_kv_cache_tag(quant_spec: QuantSpec | None) -> str:
    if quant_spec is None:
        return ""
    src = dict(quant_spec.source or ())
    tag = str(src.get("kv_cache_tag") or "").strip()
    kv_low = str(quant_spec.kv_dtype or "").strip().lower()
    return tag if (tag and "fp8" in kv_low) else ""


def _mapping_declares_hf_quant(raw: Mapping[str, JsonValue]) -> bool:
    text_cfg = raw.get("text_config")
    return raw.get("quantization_config") is not None or (
        isinstance(text_cfg, Mapping) and text_cfg.get("quantization_config") is not None
    )


def _declared_hf_quant(raw: Mapping[str, JsonValue], checkpoint_id: str) -> CheckpointQuantMap:
    from mindie_agent.sim.catalog.checkpoint_reader import read_hf_quantization_config

    try:
        return read_hf_quantization_config(raw, checkpoint_id=checkpoint_id)
    except ModelingError as exc:
        raise ModelingError(f"checkpoint_quantization_invalid:{checkpoint_id}:{exc}") from exc


def _attach_checkpoint_quant(
    spec: ModelSpec,
    quant_spec: QuantSpec | None,
    *,
    repo_id: str = "",
) -> ModelSpec:
    if quant_spec is None and not repo_id:
        return spec
    next_repo = repo_id or spec.checkpoint_repo_id
    if quant_spec is not None:
        next_hints = spec.lowering_hints
        if quant_spec.layer_quant_overrides and not next_hints.layer_quant_overrides:
            layer_q_dict = quant_spec.layer_quant_overrides_dict()
            hydrated_hints = hydrate_model_lowering_hints_bridge((("layer_quant_overrides", layer_q_dict),))
            next_hints = replace(
                next_hints,
                layer_quant_overrides=hydrated_hints.layer_quant_overrides,
                native_layer_quant_overrides=hydrated_hints.native_layer_quant_overrides,
            )
        kv_tag = _resolved_kv_cache_tag(quant_spec)
        next_cache_policy = replace(spec.cache_policy, kv_cache_tag=kv_tag)
        return replace(
            spec,
            quant=Slot.of(quant_spec),
            quantization=str(quant_spec.name),
            weight_dtype=str(quant_spec.weight_format),
            kv_dtype=str(quant_spec.kv_dtype),
            checkpoint_repo_id=next_repo,
            checkpoint_quant_declared=True,
            cache_policy=next_cache_policy,
            lowering_hints=next_hints,
        )
    return replace(spec, checkpoint_repo_id=next_repo)


def _read_standalone_quantize_config(base_dir: Path) -> JsonObject | None:
    from mindie_agent.sim.catalog.npu_checkpoints import (
        _standalone_quant_config,
        _stream_standalone_quant_config,
    )

    path = base_dir / "quantize_config.json"
    raw = _stream_standalone_quant_config(path)
    if not raw.present:
        return None
    config = _standalone_quant_config(raw.value)
    if not config.present:
        raise ModelingError(f"checkpoint_quantization_invalid:{base_dir.name}:{path.name}")
    return config.value


def _read_companion_quant_spec(path: Path, raw_config: Mapping[str, JsonValue]) -> QuantSpec | None:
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
    if _mapping_declares_hf_quant(raw_config):
        qmap = _declared_hf_quant(raw_config, ckpt_id)
        if qmap.source_format != "unquantized_native":
            return quant_spec_from_checkpoint_map(qmap, base_config=raw_config)
    else:
        standalone_q = _read_standalone_quantize_config(base_dir)
        if standalone_q is not None:
            qmap = read_hf_quantization_config(
                standalone_q,
                checkpoint_id=ckpt_id,
                base_config=raw_config or {},
                descriptor_path="quantize_config.json",
            )
            return quant_spec_from_checkpoint_map(qmap, base_config=raw_config or {})
    return None


def _scaled_catalog_source(model: _ModelInput) -> str | None:
    if not isinstance(model, Mapping) or "first_k_dense_replace" not in model or "catalog_key" not in model:
        return None
    source = model["catalog_key"]
    if not isinstance(source, str) or not source.strip():
        raise ModelingError("scaled_catalog_model_key_invalid")
    unknown = set(model) - {"catalog_key", "layers", "first_k_dense_replace"}
    if unknown:
        raise ModelingError(f"scaled_catalog_model_unknown_fields:{','.join(sorted(unknown))}")
    return source


def _canonical_model_id(model_arg: _ModelInput, model_spec: ModelSpec) -> str:
    if isinstance(model_arg, str):
        key = model_arg.strip()
        canon = MODEL_ALIASES.get(key, ARCHITECTURE_PRESET_ALIASES.get(key, key))
        if has_builtin_model(canon):
            return canon
    name_key = str(model_spec.name or "").strip().lower()
    return MODEL_ALIASES.get(name_key, ARCHITECTURE_PRESET_ALIASES.get(name_key, name_key))


def _local_checkpoint_quant_map(
    model_arg: _ModelInput,
    model_spec: ModelSpec,
) -> CheckpointQuantMap | None:
    if isinstance(model_arg, Mapping):
        if _mapping_declares_hf_quant(model_arg):
            return _declared_hf_quant(model_arg, f"inline/{model_spec.name or 'hf-config'}")
        return None
    if isinstance(model_arg, ModelSpec):
        return None
    candidate = Path(model_arg).expanduser()
    if not candidate.exists():
        return None
    from mindie_agent.sim.catalog.checkpoint_reader import (
        read_hf_quantization_config,
        read_modelslim_description_file,
    )

    base_dir = candidate if candidate.is_dir() else candidate.parent
    cfg_path = base_dir / "config.json" if candidate.is_dir() else candidate
    raw_cfg: Mapping[str, JsonValue] = _read_config_json(cfg_path) if cfg_path.is_file() else {}
    ckpt_id = f"local/{base_dir.name or model_spec.name}"
    desc_path = base_dir / "quant_model_description.json"
    if desc_path.is_file():
        return read_modelslim_description_file(desc_path, checkpoint_id=ckpt_id, base_config=raw_cfg)
    if raw_cfg and _mapping_declares_hf_quant(raw_cfg):
        return _declared_hf_quant(raw_cfg, ckpt_id)
    standalone_q = _read_standalone_quantize_config(base_dir)
    if standalone_q is not None:
        return read_hf_quantization_config(
            standalone_q,
            checkpoint_id=ckpt_id,
            base_config=raw_cfg or {},
            descriptor_path="quantize_config.json",
        )
    if raw_cfg:
        return read_hf_quantization_config(raw_cfg, checkpoint_id=ckpt_id)
    return None


_CURATED_MATCHABLE_QUANTS = frozenset({
    "w8a8_dynamic", "w8a8_mxfp8", "mxfp8", "w4a4_mxfp4", "mxfp4", "w4a8_dynamic", "w4a8", "w4a8_mxfp",
})


def _curated_matches_explicit_quant(
    qmap: CheckpointQuantMap,
    raw_q_str: str,
    *,
    declared_preset: str,
) -> bool:
    mqt = qmap.model_quant_type.strip().lower()
    tags = frozenset(
        rule.raw_tag.strip().lower() for rule in qmap.rules if rule.raw_tag.strip().lower() not in {"", "float"}
    )
    if not tags:
        return False
    if raw_q_str == "w8a8_dynamic":
        return mqt == "w8a8_dynamic" and tags <= {"w8a8_dynamic"}
    if raw_q_str in {"w8a8_mxfp8", "mxfp8"}:
        return mqt == "w8a8_mxfp8" and tags <= {"w8a8_mxfp8"}
    if raw_q_str in {"w4a4_mxfp4", "mxfp4"}:
        return mqt == "w4a4_mxfp4" and "w4a4_mxfp4" in tags and tags <= {"w4a4_mxfp4", "w8a8_mxfp8"}
    if raw_q_str in {"w4a8_dynamic", "w4a8"}:
        return (
            mqt in {"w4a8_dynamic", "w4a8"}
            and "w4a8_dynamic" in tags
            and not (tags & {"w4a8_mxfp", "w8a8_mxfp8", "w4a4_mxfp4"})
        )
    if raw_q_str == "w4a8_mxfp":
        return (mqt == "w4a8_mxfp" or declared_preset == "w4a8_mxfp") and any(
            "mxfp" in tag or "w4a8" in tag for tag in tags
        )
    return False


def _match_curated_quant_checkpoint(
    canon: str,
    raw_q_str: str,
    *,
    hw_family: str,
    has_cache_bits: bool,
) -> Slot[CheckpointQuantMap]:
    """Match an explicit quant preset string to the model's curated shipping checkpoint when exact."""
    canon_low = canon.strip().lower()
    raw_low = raw_q_str.strip().lower()
    hw_low = hw_family.strip().lower()
    if has_cache_bits or not canon_low or raw_low not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    from mindie_agent.sim.catalog.checkpoint_reader import (
        curated_default_rows,
        lookup_curated_checkpoint,
    )

    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [row for row in rows if row[0] == hw_low] + [row for row in rows if row[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        candidates: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            alt_repo = opts.get(key)
            if isinstance(alt_repo, str) and alt_repo:
                candidates.append((alt_repo, ""))
        raw_alts = opts.get("alternatives")
        if isinstance(raw_alts, (list, tuple)):
            for alt_repo in raw_alts:
                if isinstance(alt_repo, str) and alt_repo:
                    candidates.append((alt_repo, ""))
        for cand_repo, decl_preset in candidates:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            found = lookup_curated_checkpoint(cand_repo)
            if not found.present:
                continue
            qmap = found.value
            if qmap.source_format == "unquantized_native" or not (qmap.rules or qmap.layer_exceptions):
                continue
            if qmap.cache_rule.kv_tag or qmap.cache_rule.index_tag:
                continue
            if _curated_matches_explicit_quant(qmap, raw_low, declared_preset=decl_preset):
                return Slot.of(qmap)
    return EMPTY_SLOT


def _explicit_checkpoint_quant_map(
    quant: _QuantInput | None,
    *,
    canon: str,
    model_name: str,
    native_dtype: str,
    lookup_curated: Callable[[str], CheckpointQuantMap | None],
    model_spec: ModelSpec | None = None,
    hw_family: str = "",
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
            norm_key = raw_q_str
            exceptions: tuple[LayerQuantException, ...] = ()
            cache_rule = CacheQuantRule()
            if raw_q_str != "fp8_experts":
                try:
                    recipe = parse_quant_recipe(raw_q_str, native_dtype=native_dtype)
                except ValueError as exc:
                    raise ModelingError(
                        f"invalid_quant_override:{quant} — {_format_quant_suggestions(raw_q_str)}"
                    ) from exc
                norm_key = recipe.projection_preset
                if norm_key in {"w4a8", "w8a16"}:
                    exceptions = _build_override_layer_exceptions(recipe.spec, model_spec, eff_native=native_dtype)
                if recipe.cache_bits.present:
                    source = dict(recipe.spec.source)
                    cache_rule = CacheQuantRule(
                        kv_tag=source["kv_cache_tag"], kv_scale_dtype=source["kv_scale_dtype"],
                        kv_offset_dtype=source["kv_offset_dtype"], provenance="cli_override",
                    )
                else:
                    matched_curated = _match_curated_quant_checkpoint(
                        canon, raw_q_str, hw_family=hw_family, has_cache_bits=False,
                    )
                    if matched_curated.present:
                        from mindie_agent.sim.catalog.checkpoint_reader import (
                            quant_spec_from_checkpoint_map,
                        )

                        return (
                            matched_curated.value,
                            quant_spec_from_checkpoint_map(matched_curated.value),
                            "",
                            None,
                            None,
                        )
            return (
                CheckpointQuantMap(
                    provenance=CheckpointProvenance(
                        f"explicit-preset/{raw_q_str}", "explicit_synthetic_preset", origin="explicit_synthetic_preset",
                    ),
                    native_float_dtype=native_dtype,
                    model_quant_type=norm_key, layer_exceptions=exceptions, cache_rule=cache_rule,
                ),
                None, "", None, None,
            )
        return None
    if isinstance(quant, QuantSpec):
        ckpt_ref = next((val for key, val in quant.source if key == "checkpoint"), "")
        curated = lookup_curated(str(ckpt_ref)) if ckpt_ref else None
        if curated is not None:
            from mindie_agent.sim.catalog.checkpoint_reader import quant_spec_from_checkpoint_map
            base_cur = quant_spec_from_checkpoint_map(curated)
            if (
                quant.category_overrides != base_cur.category_overrides
                or quant.layer_quant_overrides != base_cur.layer_quant_overrides
            ):
                base_cat = dict(base_cur.category_overrides)
                changed_cats = tuple(
                    (k, v) for k, v in quant.category_overrides
                    if base_cat.get(k) != v
                )
                diff_q = replace(
                    quant,
                    category_overrides=changed_cats,
                    layer_quant_overrides=(
                        quant.layer_quant_overrides
                        if quant.layer_quant_overrides != base_cur.layer_quant_overrides
                        else ()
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
        exceptions = ()
        if model_spec is not None:
            parsed_q = apply_model_overrides(model_spec, {"quant": dict(quant)}).quant
            exceptions = _build_override_layer_exceptions(
                parsed_q.value if parsed_q.present else None, model_spec, eff_native=eff_native,
            )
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


def _lookup_explicit_curated_checkpoint(repo_id: str) -> CheckpointQuantMap:
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    found = lookup_curated_checkpoint(repo_id)
    # Keep the projector's existing failure when the registry returns a Slot.
    raise AttributeError(
        f"'{type(found).__name__}' object has no attribute 'cache_rule'", name="cache_rule", obj=found,
    )


def resolve_checkpoint_quant_map(
    model_arg: _ModelInput,
    model_spec: ModelSpec,
    *,
    sku: str,
    hardware_obj: Hardware | None,
    adapter: RuntimeStackAdapter | None,
    quant: _QuantInput | None,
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

    if (source := _scaled_catalog_source(model_arg)) is not None:
        model_arg = source
    declared_quant = model_spec.quant
    declared_native = _explicit_float_dtype(declared_quant.value if declared_quant.present else None, "")
    weight_dtype = _FLOAT_CANON_MAP.get(str(model_spec.weight_dtype).strip().lower())
    activation_dtype = _FLOAT_CANON_MAP.get(str(model_spec.activation_dtype).strip().lower())
    native_dtype = weight_dtype or declared_native or activation_dtype
    if not native_dtype:
        raise ModelingError(f"checkpoint_native_float_dtype_required:{model_spec.name}")
    canon = _canonical_model_id(model_arg, model_spec)
    raw_q_str = quant.strip().lower() if isinstance(quant, str) else ""

    if quant is not None:
        explicit = _explicit_checkpoint_quant_map(
            quant, canon=canon, model_name=model_spec.name,
            native_dtype=native_dtype, lookup_curated=_lookup_explicit_curated_checkpoint,
            model_spec=model_spec, hw_family=_arch_key(sku),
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

    repo_id = model_spec.checkpoint_repo_id
    for repo_candidate in (repo_id if repo_id else None, model_arg if isinstance(model_arg, str) else None):
        if repo_candidate:
            match = lookup_curated_checkpoint(str(repo_candidate))
            if match.present:
                curated = match.value
                qspec = quant_spec_from_checkpoint_map(curated) if curated.source_format != "unquantized_native" else None
                return curated, qspec, "", None, None

    if repo_id:
        from mindie_agent.sim.catalog.npu_checkpoints import resolve_checkpoint_metadata

        resolved = resolve_checkpoint_metadata(repo_id, hw_family=_arch_key(sku), allow_network=False)
        if not (resolved.checkpoint_quant_map.present and resolved.quant_spec.present):
            raise ModelingError(f"checkpoint_quantization_unresolved:{repo_id}:{sku}")
        return resolved.checkpoint_quant_map.value, resolved.quant_spec.value, "", None, None

    if raw_q_str in _AUTO_VA_QUANT_TOKENS:
        default_repo = (
            adapter.default_checkpoint_for(canon, hardware_obj)
            if adapter is not None and hardware_obj is not None else EMPTY_SLOT
        )
        match = lookup_curated_checkpoint(default_repo.value) if default_repo.present and default_repo.value else EMPTY_SLOT
        proj, auto_kv, auto_idx = resolve_auto_va_quant(model_spec, sku, context_tokens=int(context_tokens))
        if match.present and match.value.source_format != "unquantized_native":
            return match.value, quant_spec_from_checkpoint_map(match.value), "", auto_kv, auto_idx
        unquant = CheckpointQuantMap(
            provenance=CheckpointProvenance(
                f"unquantized/{canon or model_spec.name}", "unquantized_native", origin="unquantized_native",
            ),
            native_float_dtype=native_dtype,
        )
        return unquant, None, proj, auto_kv, auto_idx

    if quant is None and adapter is not None and hardware_obj is not None:
        default_repo = adapter.default_checkpoint_for(canon, hardware_obj)
        match = lookup_curated_checkpoint(default_repo.value) if default_repo.present and default_repo.value else EMPTY_SLOT
        if match.present and match.value.source_format != "unquantized_native":
            return match.value, quant_spec_from_checkpoint_map(match.value), "", None, None

    return (
        synthetic_checkpoint_quant_map(model_spec, canon=canon, native_dtype=native_dtype),
        None, "", None, None,
    )


def _resolve_checkpoint_model_spec(
    key: str, *, hw_family: str, language_model_only: bool, open_modeling: bool,
) -> ModelSpec | None:
    from mindie_agent.sim.catalog.npu_checkpoints import (
        lookup_eco_tech_repo,
        resolve_checkpoint_metadata,
    )
    is_repo_or_url = (
        lookup_eco_tech_repo(key).present
        or "/" in key
        or key.lower().startswith(("http://", "https://"))
    )
    if not is_repo_or_url:
        return None
    resolved = resolve_checkpoint_metadata(key, hw_family=hw_family, allow_network=False)
    canon = MODEL_ALIASES.get(
        resolved.canonical_model,
        ARCHITECTURE_PRESET_ALIASES.get(resolved.canonical_model, resolved.canonical_model),
    )
    if resolved.config:
        name = str(resolved.config.get("name") or resolved.canonical_model or resolved.repo_id)
        base_spec = _build_composition_model(
            name, resolved.config, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    elif has_builtin_model(canon):
        base_spec = _load_composition_catalog_model(
            canon, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    else:
        return None
    quant_spec = resolved.quant_spec.value if resolved.quant_spec.present else None
    return _attach_checkpoint_quant(base_spec, quant_spec, repo_id=resolved.repo_id)


# Pure speculative-companion and quantization/architecture suffix grammar (zero model names).
_SPECULATIVE_SUFFIXES: tuple[str, ...] = (
    "+eagle3", "-eagle3", "+eagle", "-eagle",
    "+dflash2", "-dflash2", "+dflash", "-dflash",
    "+mtp", "+dspark", "+ngram",
)
_MODEL_QUALIFIER_SUFFIXES: tuple[str, ...] = (
    "-w8a8c8", "-w4a8c8", "-w8a8", "-w4a8", "-w4a4",
    "-mxfp8", "-mxfp4", "-bf16", "-fp16",
    "-moe", "-gdn",
)


def _resolve_companion_base_model(raw_name: str) -> str | None:
    """Resolve a companion-annotated or qualified model identifier to a built-in catalog key structurally."""
    slug = raw_name.strip().casefold()
    if not slug:
        return None
    aliased = resolve_catalog_alias(slug)
    if has_builtin_model(aliased):
        return aliased
    candidate = slug
    for suffix in _SPECULATIVE_SUFFIXES:
        if candidate.endswith(suffix):
            candidate = candidate[: -len(suffix)]
            break
    else:
        return None
    # Peel optional quantization or architecture qualifier suffixes until a built-in catalog key matches.
    while candidate:
        resolved = resolve_catalog_alias(candidate)
        if has_builtin_model(resolved):
            return resolved
        stripped = next(
            (candidate[: -len(q)] for q in _MODEL_QUALIFIER_SUFFIXES if candidate.endswith(q)),
            None,
        )
        if stripped is None:
            return None
        candidate = stripped
    return None


def _hf_config_name(raw: Mapping[str, JsonValue], fallback: str) -> str:
    name = str(raw.get("name") or fallback)
    declared = str(raw.get("name") or raw.get("_name_or_path") or fallback)
    slug = declared.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    resolved = _resolve_companion_base_model(slug)
    return resolved if resolved is not None else name


@_composition_cache
def _load_composition_catalog_model(
    key: str, *, language_model_only: bool = False, open_modeling: bool = False,
) -> ModelSpec:
    if key in CATALOG and declared_parent_model(key).present:
        raw = _read_config_json(CONFIG_DIR / CATALOG[key])
    elif not (language_model_only or open_modeling):
        return load_model(key)
    elif key in CHECKPOINT_MODELS:
        raw = CHECKPOINT_MODELS[key]
    else:
        entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
        raw = _read_config_json(CONFIG_DIR / entries[key])
    return _build_composition_model(
        key, raw, language_model_only=language_model_only, open_modeling=open_modeling,
    )


def _build_composition_model(
    name: str, raw: Mapping[str, JsonValue], *, language_model_only: bool, open_modeling: bool,
) -> ModelSpec:
    # Pruned catalog variants inherit NextN depth when their config omits it.
    parent_key = declared_parent_model(name)
    if parent_key.present and "num_nextn_predict_layers" not in raw:
        parent_facts = dict(load_model(parent_key.value).catalog_facts)
        if "num_nextn_predict_layers" in parent_facts:
            raw = {**raw, "num_nextn_predict_layers": parent_facts["num_nextn_predict_layers"]}
    return build_model_spec(name, raw, language_model_only=language_model_only, open_modeling=open_modeling)


_VISION_ONLY_COVERAGE_GAPS = frozenset({
    VISION_BACKBONE_ONLY_GAP,
    "vision_window_attention:full_attention_proxy",
})


def _omits_vision_backbone(model: ModelSpec) -> bool:
    return VISION_BACKBONE_ONLY_GAP in model.coverage.unmodeled_features


def _has_vision_only_coverage_gap(model: ModelSpec) -> bool:
    return any(item in _VISION_ONLY_COVERAGE_GAPS for item in model.coverage.unmodeled_features)


def validate_plane1_executable_model(
    model: ModelSpec, *, language_model_only: bool = False, has_visual_media: bool = False,
    infer_text_scope: bool = False, effective_quant_class: str | None = None,
) -> None:
    """Validate shipping model structure after effective quantization selection."""
    facts = dict(model.catalog_facts)
    architectures = _declared_architectures(facts.get("architectures"))
    source_type = model.source_model_type
    model_types = _declared_architectures(facts.get("declared_model_types")) + tuple(
        value for value in (facts.get("model_type"), source_type)
        if isinstance(value, str) and value
    )
    declared_profile = facts.get("profile")
    profile = declared_profile if isinstance(declared_profile, str) else ""
    if model.is_standalone_draft or profile in _DRAFT_PROFILES:
        raise ModelingError(f"model_standalone_draft_unsupported:{model.name}")
    if architectures or model_types:
        if not architectures and profile == "diffusion_dit":
            model_types = (*model_types, "dit_video")
        profile = _profile_for_identity(architectures, model_types)
    if profile in _UNMERGED_SHIPPING_PROFILES:
        raise ModelingError(f"model_shipping_architecture_unmerged:{profile}")
    use_cla = facts.get("use_cla") is True or model.use_cla
    active_cla = use_cla and (
        profile == "hunyuan_dense_v1"
        or any(_identity_profile(name) == "hunyuan_dense_v1" for name in (*architectures, *model_types))
    )
    if profile in _DRAFT_PROFILES or active_cla:
        raise ModelingError(f"model_standalone_draft_unsupported:{model.name}")
    language_model_only = language_model_only or model.language_model_only
    if language_model_only and has_visual_media:
        raise ModelingError(f"model_language_only_rejects_visual_media:{model.name}")
    omitted_vision = _omits_vision_backbone(model)
    language_model_only |= infer_text_scope and not has_visual_media and _has_vision_only_coverage_gap(model)
    if not language_model_only and (omitted_vision or (
        (facts.get("vision_declared") or facts.get("vision_present") or has_visual_media
         or model.domain == "vlm")
        and not model.vision.present
    )):
        raise ModelingError(f"model_vision_unmodeled:{model.name}")
    structural = _with_language_model_scope(model, language_model_only) if language_model_only else model
    coverage = structural.coverage.status
    if coverage != "complete":
        raise ModelingError(f"model_coverage_incomplete:{coverage}:{model.name}")
    gap_fields = (
        ("unmodeled_features", structural.coverage.unmodeled_features),
        ("degraded_submodules", structural.coverage.degraded_submodules),
        ("coverage_gaps", structural.coverage.coverage_gaps),
    )
    for field_name, items in gap_fields:
        if items or (field_name in facts and facts[field_name]):
            raise ModelingError(f"model_structure_gap:{field_name}:{model.name}")
    if not isinstance(profile, str) or profile not in _MODEL_PROFILES:
        raise ModelingError(f"model_architecture_unrecognized:{profile or model.name}")
    _validate_plane1_quantization(model, effective_quant_class)


def _validate_plane1_quantization(model: ModelSpec, effective_quant_class: str | None) -> None:
    from mindie_agent.sim.catalog.checkpoint_reader import _SUPPORTED_HF_QUANT_METHODS

    quant = model.quant.value if model.quant.present else None
    methods: list[str] = []
    if model.lowering_hints.quant_method:
        methods.append(model.lowering_hints.quant_method)
    if model.lowering_hints.declared_quant_method:
        methods.append(model.lowering_hints.declared_quant_method)
    if quant is not None:
        source_method = next((val for key, val in quant.source if key == "quant_method"), "")
        if source_method and source_method.casefold() != "float":
            methods.append(source_method)
    for value in methods:
        method = str(value).strip().casefold()
        if (method and method not in _SUPPORTED_HF_QUANT_METHODS - {"awq", "gptq"}
                and not is_supported_effective_quant_class(method)):
            raise ModelingError(f"model_quant_method_unsupported:{method}")
    tags = [model.quantization, *_collect_quant_formats(model)]
    if quant is not None:
        tags.extend((quant.name, model.weight_dtype))
    for tag in tags:
        label = tag.strip().casefold()
        if label.startswith("w4a16") or label.endswith("_proxy") or (
            "+" in label and not is_supported_effective_quant_class(label)
        ):
            raise ModelingError(f"model_effective_quant_unsupported:{label}")
    preset = canonical_quant_preset_key(quant)
    if preset is None:
        weight = quant.weight_format if quant is not None else model.weight_dtype
        if quant is None or _qspec_weight_formats(quant) <= _UNQUANTIZED_QUANT_TOKENS:
            preset = _CANONICAL_NATIVE_QUANT_DTYPES.get(weight) or weight
    selected = effective_quant_class if effective_quant_class is not None else preset
    if selected is None or not is_supported_effective_quant_class(selected):
        raise ModelingError(f"model_effective_quant_unsupported:{selected or model.quantization}")
    if quant is not None and (preset is None or not is_supported_effective_quant_class(preset)):
        raise ModelingError(f"model_effective_quant_unsupported:{preset or quant.name}")


_CANONICAL_NATIVE_QUANT_DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def _scope_resolved_model(model: ModelSpec, language_model_only: bool) -> ModelSpec:
    if not language_model_only or model.language_model_only:
        return model
    from mindie_agent.sim.catalog.model_facts import with_weight_facts

    return with_weight_facts(_with_language_model_scope(model, language_model_only))


def scope_composed_text_model(model: ModelSpec, *, has_declared_workload: bool) -> ModelSpec:
    """Scope explicit text scenarios and catalog probes with vision-only coverage gaps."""
    if (has_declared_workload or has_builtin_model(model.name)) and _has_vision_only_coverage_gap(model):
        return _scope_resolved_model(model, True)
    return model


def _resolve_model_spec(
    model: _ModelInput, *, hw_family: str = "a5", language_model_only: bool = False,
    open_modeling: bool = False, runtime_stack: str | None = None,
) -> ModelSpec:
    open_modeling = open_modeling or runtime_stack == StackReleasePin.IDEAL_TARGET.value
    if isinstance(model, ModelSpec):
        return _scope_resolved_model(model, language_model_only)
    if isinstance(model, Mapping):
        if (source := _scaled_catalog_source(model)) is not None:
            prefix, layers = model["first_k_dense_replace"], model.get("layers")
            if type(prefix) is not int:
                raise ModelingError(f"customize_model_spec_first_k_dense_replace_invalid:{prefix!r}")
            if layers is not None and type(layers) is not int:
                raise ModelingError(f"customize_model_spec_layers_invalid:{layers!r}")
            return _apply_structural_overrides(
                _resolve_model_spec(
                    source, hw_family=hw_family, language_model_only=language_model_only,
                    open_modeling=open_modeling,
                ), layers=layers,
                first_k_dense_replace=prefix, n_routed_experts=None, num_experts_per_tok=None,
            )
        raw = dict(model)
        if ("layers" in raw and "hidden_size" in raw
                and not {"model_type", "architectures", "text_config"} & raw.keys()):
            return _scope_resolved_model(parse_model_spec(raw), language_model_only)
        name = _hf_config_name(raw, str(raw.get("model_type") or "inline-model"))
        spec = _build_composition_model(
            name, raw, language_model_only=language_model_only, open_modeling=open_modeling,
        )
        if _mapping_declares_hf_quant(raw):
            from mindie_agent.sim.catalog.checkpoint_reader import quant_spec_from_checkpoint_map

            qmap = _declared_hf_quant(raw, f"inline/{name}")
            if qmap.source_format != "unquantized_native":
                quant = quant_spec_from_checkpoint_map(qmap, base_config=raw)
                return _attach_checkpoint_quant(spec, quant)
        return spec
    return _resolve_model_location(
        model, hw_family=hw_family, language_model_only=language_model_only, open_modeling=open_modeling,
    )


def _resolve_model_location(
    model: str | Path, *, hw_family: str, language_model_only: bool, open_modeling: bool,
) -> ModelSpec:
    if isinstance(model, Path):
        resolved_path = model.expanduser()
        raw = _read_config_json(resolved_path)
        fallback_name = (
            resolved_path.name if resolved_path.is_dir()
            else (resolved_path.parent.name if resolved_path.stem == "config" and resolved_path.parent.name else resolved_path.stem)
        )
        name = _hf_config_name(raw, fallback_name)
        if ("layers" in raw and "hidden_size" in raw
                and not {"model_type", "architectures", "text_config"} & raw.keys()):
            spec = _scope_resolved_model(parse_model_spec(raw), language_model_only)
        else:
            spec = _build_composition_model(
                name, raw, language_model_only=language_model_only, open_modeling=open_modeling,
            )
        qspec = _read_companion_quant_spec(resolved_path, raw)
        return _attach_checkpoint_quant(spec, qspec)
    if not model.strip():
        raise ModelingError(f"invalid_model_identifier:{model}")
    key = model.strip()
    canonical = resolve_catalog_alias(key)
    if has_builtin_model(canonical):
        return _load_composition_catalog_model(
            canonical, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    candidate = Path(key).expanduser()
    if candidate.exists():
        return _resolve_model_spec(
            candidate, hw_family=hw_family, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    alias = _resolve_companion_base_model(key)
    if alias is not None:
        return _load_composition_catalog_model(
            alias, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    cfg_candidate = CONFIG_DIR / (key if key.endswith(".json") else f"{key}.json")
    if cfg_candidate.is_file():
        return _resolve_model_spec(
            cfg_candidate, hw_family=hw_family, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    checkpoint_spec = _resolve_checkpoint_model_spec(
        key, hw_family=hw_family, language_model_only=language_model_only, open_modeling=open_modeling,
    )
    if checkpoint_spec is not None:
        return checkpoint_spec
    try:
        return _scope_resolved_model(load_model(key), language_model_only)
    except ModelCatalogMiss as exc:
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


def _as_key_value_pairs(obj: _QuantOverrideValue) -> tuple[tuple[str, _QuantOverrideValue], ...] | None:
    if isinstance(obj, Mapping):
        return tuple((str(k), v) for k, v in obj.items())
    if not isinstance(obj, (tuple, list)) or not obj:
        return None
    pairs: list[tuple[str, _QuantOverrideValue]] = []
    for item in obj:
        if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], (str, int)):
            return None
        pairs.append((str(item[0]), item[1]))
    return tuple(pairs)


def _collect_category_override_formats(entries: _QuantOverrideValue, formats: list[str]) -> None:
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
        for key, value in sub_pairs:
            if key in _QUANT_FORMAT_VALUE_KEYS and isinstance(value, str):
                text = value.strip().lower()
                if text:
                    formats.append(text)


def _collect_layer_override_formats(obj: _QuantOverrideValue, formats: list[str]) -> None:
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
    if spec.quant.present:
        q = spec.quant.value
        for fmt in (
            q.weight_format,
            q.activation_format,
            q.expert_weight_format,
            q.output_format,
            q.kv_dtype,
            q.index_dtype,
            q.scale_format,
            q.activation_scale_format,
        ):
            val = str(fmt or "").strip().lower()
            if val:
                formats.append(val)
        _collect_category_override_formats(q.category_overrides, formats)
        _collect_layer_override_formats(q.layer_quant_overrides, formats)
    spec_kv = str(spec.kv_dtype or "").strip().lower()
    if spec_kv:
        formats.append(spec_kv)
    return tuple(formats)


def _validate_explicit_quant_for_hardware(
    spec: ModelSpec, machine: Mapping[str, JsonValue], raw_quant: JsonValue,
) -> None:
    if not spec.quant.present:
        return
    sku = str(machine.get("sku") or "")
    arch = _arch_key(sku)
    device = machine.get("device", {})
    if not isinstance(device, Mapping):
        raise AttributeError(
            f"'{type(device).__name__}' object has no attribute 'get'", name="get", obj=device,
        )
    peaks = device.get("compute_peaks", {})
    has_fp8 = has_fp4 = False
    if arch not in {"a2", "a3"}:
        if not isinstance(peaks, Container):
            raise TypeError(f"argument of type '{type(peaks).__name__}' is not iterable")
        has_fp8 = any(k in peaks for k in ("fp8", "fp8_e4m3"))
        has_fp4 = any(k in peaks for k in ("mxfp4", "fp4"))
    fmts = _collect_quant_formats(spec)
    if not has_fp8 and any("fp8" in fmt for fmt in fmts):
        raise ModelingError(f"quant_unsupported_on_hardware:{sku or arch}:{raw_quant}")
    if not has_fp4 and any(("mxfp4" in fmt or "fp4" in fmt) for fmt in fmts):
        raise ModelingError(f"quant_unsupported_on_hardware:{sku or arch}:{raw_quant}")


def _apply_quant_override(
    model_spec: ModelSpec,
    quant: _QuantInput | None,
    machine: Mapping[str, JsonValue],
) -> ModelSpec:
    if isinstance(quant, QuantSpec):
        base_quant = model_spec.quant.value if model_spec.quant.present else None
        q_source = dict(quant.source or ())
        idx_unspecified = (
            not str(quant.index_dtype or "").strip()
            or q_source.get("index_dtype_source") == "unspecified"
        )
        if (
            base_quant is not None
            and idx_unspecified
            and str(quant.index_scale_dtype or "none") in {"", "none"}
            and base_quant.index_dtype
            and str(base_quant.index_dtype).strip().lower() not in {"", "bf16", "fp16"}
        ):
            quant = replace(
                quant,
                index_dtype=str(base_quant.index_dtype),
                index_scale_dtype=str(base_quant.index_scale_dtype),
            )
        next_hints = model_spec.lowering_hints
        if quant.layer_quant_overrides and not next_hints.layer_quant_overrides:
            layer_q_dict = quant.layer_quant_overrides_dict()
            hydrated_hints = hydrate_model_lowering_hints_bridge((("layer_quant_overrides", layer_q_dict),))
            next_hints = replace(
                next_hints,
                layer_quant_overrides=hydrated_hints.layer_quant_overrides,
                native_layer_quant_overrides=hydrated_hints.native_layer_quant_overrides,
            )
        kv_tag = _resolved_kv_cache_tag(quant)
        next_cache_policy = replace(model_spec.cache_policy, kv_cache_tag=kv_tag)
        updated = replace(
            model_spec,
            quant=Slot.of(quant),
            quantization=str(quant.name),
            weight_dtype=str(quant.weight_format),
            kv_dtype=str(quant.kv_dtype),
            cache_policy=next_cache_policy,
            lowering_hints=next_hints,
        )
        _validate_explicit_quant_for_hardware(updated, machine, quant.name)
        return updated
    if quant is None:
        if model_spec.quant.present:
            _validate_explicit_quant_for_hardware(model_spec, machine, model_spec.quant.value.name)
        return model_spec
    if isinstance(quant, str):
        raw_key = quant.strip().lower()
        if raw_key == "fp8_experts":
            if not any(plan.ffn == "moe" for plan in model_spec.layer_plans):
                raise ModelingError("quantization_fp8_experts_requires_routed_experts")
            from mindie_agent.sim.catalog.checkpoint_reader import FP8_DEFAULT_BLOCK_SIZE
            from mindie_agent.sim.catalog.quant import quant_preset

            base = quant_preset(model_spec.quant.value.native_format)
            block = FP8_DEFAULT_BLOCK_SIZE
            expert_quant = replace(
                base, name=raw_key, expert_weight_format="fp8_e4m3",
                category_overrides=category_overrides_from_mapping({"routed_expert": {
                    "weight_format": "fp8_e4m3", "activation_format": "fp8_e4m3",
                    "weight_block": [block, block], "expert_block": block,
                    "scale_format": "fp32", "scale_bytes": 4.0,
                    "activation_group_size": block, "activation_scale_format": "fp32",
                }}),
            )
            return _apply_quant_override(model_spec, expert_quant, machine)
        if raw_key in _CHECKPOINT_NATIVE_QUANT_TOKENS:
            _validate_explicit_quant_for_hardware(model_spec, machine, raw_key)
            return model_spec
        if raw_key in _CURATED_MATCHABLE_QUANTS and not model_spec.checkpoint_quant_declared:
            sku_hint = str(machine.get("sku") or machine.get("arch") or "")
            hw_fam = _arch_key(sku_hint) if sku_hint else ""
            matched_curated = _match_curated_quant_checkpoint(
                str(model_spec.name), raw_key, hw_family=hw_fam, has_cache_bits=False,
            )
            if matched_curated.present:
                from mindie_agent.sim.catalog.checkpoint_reader import (
                    quant_spec_from_checkpoint_map,
                )

                return _apply_quant_override(
                    model_spec, quant_spec_from_checkpoint_map(matched_curated.value), machine,
                )
        try:
            updated = apply_model_overrides(model_spec, {"quantization": raw_key})
        except (ValueError, ModelingError) as exc:
            raise ModelingError(
                f"invalid_quant_override:{quant} — {_format_quant_suggestions(raw_key)}"
            ) from exc
        if updated.cache_policy.kv_cache_tag and "fp8" not in str(updated.kv_dtype or "").lower():
            next_policy = replace(updated.cache_policy, kv_cache_tag="")
            updated = replace(updated, cache_policy=next_policy)
        _validate_explicit_quant_for_hardware(updated, machine, quant)
        return updated
    if isinstance(quant, Mapping):
        qdict = dict(quant)
        updated = apply_model_overrides(
            model_spec,
            {"quant": qdict, "kv_dtype": str(qdict.get("kv_dtype", model_spec.kv_dtype))},
        )
        if updated.cache_policy.kv_cache_tag and "fp8" not in str(updated.kv_dtype or "").lower():
            next_policy = replace(updated.cache_policy, kv_cache_tag="")
            updated = replace(updated, cache_policy=next_policy)
        _validate_explicit_quant_for_hardware(updated, machine, qdict.get("name", qdict))
        return updated
    raise ModelingError(f"invalid_quant_override:{quant} — {_format_quant_suggestions(str(quant))}")


def _declared_int(value: JsonValue) -> int:
    if isinstance(value, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'"
    )


def _resolve_max_position_embeddings(
    model: str | Path | Mapping[str, JsonValue], model_spec: ModelSpec,
) -> int:
    if model_spec.max_position_embeddings:
        return int(model_spec.max_position_embeddings)
    limits = dict(model_spec.catalog_facts)
    if "max_position_embeddings" in limits and limits["max_position_embeddings"]:
        return _declared_int(limits["max_position_embeddings"])
    if (source := _scaled_catalog_source(model)) is not None:
        model = source
    raw: Mapping[str, JsonValue]
    if isinstance(model, Mapping):
        raw = model
    elif isinstance(model, str):
        key = model.strip()
        canonical = MODEL_ALIASES.get(key, ARCHITECTURE_PRESET_ALIASES.get(key, key))
        entries = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
        cfg_path = (CONFIG_DIR / entries[canonical]) if canonical in entries else Path(key)
        if not cfg_path.exists():
            return 0
        raw = _read_config_json(cfg_path)
    else:
        raw = _read_config_json(model)
    text = raw.get("text_config")
    val = raw.get("max_position_embeddings") or (
        text.get("max_position_embeddings") if isinstance(text, Mapping) else None
    )
    return _declared_int(val) if val else 0


def _apply_structural_overrides(
    model_spec: ModelSpec, *, layers: int | None, n_routed_experts: int | None,
    num_experts_per_tok: int | None, first_k_dense_replace: int | None = None,
    promote_dense_to_moe: bool = False,
) -> ModelSpec:
    if (layers is None and n_routed_experts is None and num_experts_per_tok is None
            and first_k_dense_replace is None and not promote_dense_to_moe):
        return model_spec
    orig_body = int(model_spec.body_layers or model_spec.layers)
    updated = customize_model_spec(
        model_spec, layers=layers, first_k_dense_replace=first_k_dense_replace, n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        promote_dense_to_moe=promote_dense_to_moe,
    )
    if layers is not None and int(updated.body_layers or updated.layers) != orig_body:
        facts = dict(updated.catalog_facts)
        if "source_body_layers" not in facts:
            facts["source_body_layers"] = orig_body
            updated = replace(updated, catalog_facts=tuple(sorted(facts.items())))
    return updated


_EAGLE3_DEFAULT_LOW_TAP_LAYER = 2
_EAGLE3_DEFAULT_HIGH_TAP_OFFSET = 3
_EAGLE3_MIN_DISTINCT_TAP_LAYERS = 3


def _default_eagle3_aux_layers(num_layers: int) -> tuple[int, ...]:
    """Return upstream interfaces.py:1506 3-tap default clamped to layer count."""
    n = max(1, int(num_layers))
    if n <= _EAGLE3_MIN_DISTINCT_TAP_LAYERS:
        return tuple(range(n))
    raw = (_EAGLE3_DEFAULT_LOW_TAP_LAYER, n // 2, n - _EAGLE3_DEFAULT_HIGH_TAP_OFFSET)
    return tuple({min(n - 1, max(0, idx)): None for idx in raw})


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
        normalize_speculative_method,
        validate_fia_speculative_tokens,
    )

    aux = model.auxiliary.value if model.auxiliary.present else None
    if aux is not None:
        attached = tuple(slot.value for slot in (aux.mtp, aux.dspark) if slot.present)
        if any(bool(d.is_synthetic) for d in attached) and not allow_synthetic_gqa:
            raise ModelingError("synthetic_draft_requires_explicit_allow_synthetic_gqa")
    method_slot = normalize_speculative_method("" if spec_method is None else spec_method)
    method = method_slot.value if method_slot.present else None
    if proposals < 0:
        raise ModelingError(f"ascend_fia_speculative_tokens_invalid:{proposals}")
    if proposals > 0:
        validate_fia_speculative_tokens(int(proposals))
    if proposals == 0:
        return model
    if method == "ngram":
        if aux is not None and (aux.mtp.present or aux.dspark.present):
            return replace(model, auxiliary=Slot.of(replace(aux, mtp=EMPTY_SLOT, dspark=EMPTY_SLOT)))
        return model
    if aux is not None and aux.standalone_draft:
        raise ModelingError("standalone_draft_requires_target_model")
    if aux is not None and (aux.mtp.present or aux.dspark.present):
        if method is None:
            return model
        attached_candidates = tuple(slot.value for slot in (aux.mtp, aux.dspark) if slot.present)
        if any(draft_compatible_with_spec_method(d, method) for d in attached_candidates):
            return model
        kinds = ",".join(str(d.kind) for d in attached_candidates)
        raise ModelingError(
            f"draft_structure_incompatible_for_speculative_method:{method}:{kinds}"
        )
    if method is None or method == "mtp":
        model = ensure_native_mla_draft(model, proposals)
        aux = model.auxiliary.value if model.auxiliary.present else None
        if aux is not None and (aux.mtp.present or aux.dspark.present):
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
        replace(model, auxiliary=Slot.of(replace(aux or AuxiliarySpec(), mtp=Slot.of(draft))))
    )


def ensure_native_mla_draft(model_spec: ModelSpec, proposals: int) -> ModelSpec:
    """Attach NextN MLA MTP only when the checkpoint declares ``num_nextn_predict_layers > 0``."""
    aux = model_spec.auxiliary.value if model_spec.auxiliary.present else None
    facts = dict(model_spec.catalog_facts)
    if aux is not None and aux.mtp.present:
        src_kind = next((value for key, value in aux.mtp.value.source if key == "kind"), "")
        if (
            src_kind.endswith("_nextn_mtp")
            and _declared_int(facts.get("num_nextn_predict_layers", 0) or 0) <= 0
        ):
            raise ModelingError("fabricated_mla_nextn_draft_contradicts_checkpoint_zero_nextn")
    needs_draft = aux is None or (not aux.mtp.present and not aux.dspark.present)
    if proposals <= 0 or not needs_draft:
        return model_spec
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans

    nextn = _declared_int(facts.get("num_nextn_predict_layers", 0) or 0)
    mla_plans = [
        p for p in model_spec.layer_plans
        if p.attention == "mla"
        and str(p.mla_variant or "latent_mla") == "latent_mla"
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
        next_aux = replace(aux, mtp=Slot.of(draft)) if aux is not None else AuxiliarySpec(mtp=Slot.of(draft))
        return declare_native_auxiliary_plans(replace(model_spec, auxiliary=Slot.of(next_aux)))
    gqa_plans = [p for p in model_spec.layer_plans if p.attention == "gqa"]
    full_gqa = [p for p in gqa_plans if p.window <= 0]
    gqa_donor = (
        next((p for p in reversed(full_gqa) if p.ffn == "moe"), None)
        or (full_gqa[-1] if full_gqa else None)
        or next((p for p in reversed(gqa_plans) if p.ffn == "moe"), None)
        or (gqa_plans[-1] if gqa_plans else None)
    )
    if nextn > 0 and gqa_donor is not None:
        kv_elems = (
            int(gqa_donor.kv_cache_elements)
            if int(gqa_donor.kv_cache_elements) > 0
            else 2 * int(gqa_donor.num_kv_heads) * int(gqa_donor.head_dim)
        )
        inter = int(
            gqa_donor.moe_intermediate_size
            or gqa_donor.intermediate_size
            or model_spec.intermediate_size
            or model_spec.hidden_size
        )
        draft = DraftSpec(
            kind="mtp", layers=nextn, hidden_size=model_spec.hidden_size,
            intermediate_size=inter, num_heads=int(gqa_donor.num_heads),
            num_kv_heads=int(gqa_donor.num_kv_heads), head_dim=int(gqa_donor.head_dim),
            q_width=(2 if gqa_donor.q_output_gate else 1) * int(gqa_donor.num_heads) * int(gqa_donor.head_dim),
            kv_width=int(gqa_donor.num_kv_heads) * int(gqa_donor.head_dim),
            attention_kind="gqa", kv_cache_elements=kv_elems, weight_category="mtp",
            qk_norm=bool(gqa_donor.qk_norm), q_output_gate=bool(gqa_donor.q_output_gate),
            num_experts=int(gqa_donor.num_experts), top_k=int(gqa_donor.top_k),
            expert_intermediate_size=int(gqa_donor.moe_intermediate_size),
            num_shared_experts=int(gqa_donor.num_shared_experts),
            target_shared_embedding=True, target_shared_lm_head=True,
            base_logits=True, pp_capability=PP_CAP_DEFAULT,
            vocab_size=model_spec.vocab_size, target_layer_ids=(int(gqa_donor.index),),
            source=merge_source({"kind": "native_gqa_nextn_mtp"}),
        )
        next_aux = replace(aux, mtp=Slot.of(draft)) if aux is not None else AuxiliarySpec(mtp=Slot.of(draft))
        return declare_native_auxiliary_plans(replace(model_spec, auxiliary=Slot.of(next_aux)))
    return model_spec


def _tier4_router_spec(model_spec: ModelSpec, sku: str, *, raw_eager: bool) -> ModelSpec:
    """A5 production executes FP32 checkpoint routers directly in Tier-4 form."""
    if raw_eager or _arch_key(sku) != "a5":
        return model_spec
    facts = dict(model_spec.catalog_facts or ())
    if bool(facts.get("need_fp32_gate", False)):
        return model_spec

    def rewrite(plans: LayerSequence[LayerPlan]) -> LayerSequence[LayerPlan]:
        return LayerSequence(tuple(
            replace(plan, router_dtype="", router_output_dtype="fp32",
                    router_precast_weight_copy=False)
            if plan.router_dtype == "fp32" else plan
            for plan in plans))

    def rewrite_draft(draft: Slot[DraftSpec]) -> Slot[DraftSpec]:
        if draft.present and draft.value.layer_plans:
            return Slot.of(replace(draft.value, layer_plans=rewrite(draft.value.layer_plans)))
        return draft

    aux = model_spec.auxiliary.value if model_spec.auxiliary.present else None
    if aux is not None:
        mtp = rewrite_draft(aux.mtp)
        dspark = rewrite_draft(aux.dspark)
        if mtp is not aux.mtp or dspark is not aux.dspark:
            aux = replace(aux, mtp=mtp, dspark=dspark)
    return replace(
        model_spec,
        layer_plans=rewrite(model_spec.layer_plans),
        auxiliary=Slot.of(aux) if aux is not None else EMPTY_SLOT,
    )


def _to_jsonable(value: _Jsonable) -> PlainJsonValue:
    if value is JsonNull.NULL:
        return None
    match value:
        case Mapping():
            return {str(k): _to_jsonable(v) for k, v in value.items()}
        case str():
            return value
        case Sequence():
            return [_to_jsonable(v) for v in value]
        case _:
            return value
